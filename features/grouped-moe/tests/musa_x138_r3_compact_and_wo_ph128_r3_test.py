#!/usr/bin/env python3
"""Wave X138 Adversarial Contract & C++20 Numerical Oracle Suite for R=3 MoE Compact & GDN WO PH128_R3.

Target (strictly read-only audit + live kernel extraction; never modifies production files):
  - features/grouped-moe/src/imma_u4_experts.hpp
  - features/grouped-moe/src/imma_u4_experts.hip
  - features/leapquant-v3/src/gdn_leap.hip

Ordered Requirements (N = 5):
  R1_FAIL_CLOSED_ENV_PARSERS:
     - `HERD_MUSA_MOE_R3_COMPACT` and `HERD_MUSA_GDN_WO_PH128_R3` default to OFF when
       unset, `""`, or `"0"`, enable on `"1"`, and fail-closed `std::abort()` (`rc != 0`
       with env var name in stderr) on illegal values (`"2"`, `"true"`, `"on"`, `"-1"`).
  R2_O24_HYGIENE_AND_LEGACY_INVARIANTS:
     - Standalone `__global__` kernels (`imma_u4_build_compact_dedup_plan_from_ids_r3_kernel`,
       `imma_u4_moe_decode_gu_sk2_r3_compact_v2_256_kernel`,
       `imma_u4_moe_decode_down_fw256_r3_compact_256_kernel`,
       `imma_u4_c64_perhead128_256cta_rN_kernel`) carry `__launch_bounds__`, 0 `atomic*`,
       0 `__shfl*`, 0 `__ballot*`, and no outer tile loop inflation in R=3 GU compact.
     - `HERD_MUSA_GDN_WO_PH128_R2` gate text, `imma_launch_moe_dedup_rN` body, and
       `gdn_leap.hip` remain untouched.
  R3_COMPACT_DEDUP_PLAN_AND_OVERFLOW_ORACLE:
     - Extracted `imma_u4_build_compact_dedup_plan_from_ids_r3_kernel` + GU/DOWN R=3 compact
       kernels (including 256-CTA full-wave + static-Graph overflow tail launch) are 0-ULP
       exact against ground-truth U4 MoE reference across:
         * `u == 0` (all negative / empty eids),
         * `u == 1` (single unique expert across 3 rows + intra-token duplicate eid edge case),
         * `u == 15` (exact 256-CTA full-wave boundary: 1 shared + 15 routed == 16 slots),
         * `u == 16` and `u == 24` (overflow `total_slots > 16`: lossless full coverage, 0 dropped weights).
  R4_PH128_R3_SMEM_2192_AND_ARITHMETIC_ORACLE:
     - Extracted `imma_u4_c64_perhead128_256cta_rN_kernel<3>` satisfies compile-time
       `SMEM == 2192 B` (`sizeof(sm) + sizeof(s_hsc) + sizeof(s_hbi) + sizeof(s_ep) == 2192u`),
       packs within `3 * 4352 = 13,056 B` (`< 13,824 B` Q8_1) with zero buffer overrun, and
       matches the 3-row PerHead128 U4 dot-product oracle (including zero rows & tail `n_out < n_pad`).

Run:
  PYTHONDONTWRITEBYTECODE=1 python3 features/grouped-moe/tests/musa_x138_r3_compact_and_wo_ph128_r3_test.py -v
"""

from __future__ import annotations

import os
import pathlib
import re
from re import compile as rx_compile
from subprocess import PIPE, Popen
import tempfile
import unittest
from typing import Dict, List, Optional, Tuple

ROOT = pathlib.Path(__file__).resolve().parents[3]
EXPERTS_HPP = ROOT / "features" / "grouped-moe" / "src" / "imma_u4_experts.hpp"
EXPERTS_HIP = ROOT / "features" / "grouped-moe" / "src" / "imma_u4_experts.hip"
GDN_LEAP_HIP = ROOT / "features" / "leapquant-v3" / "src" / "gdn_leap.hip"

def exec_cmd(args: List[str], env: Optional[Dict[str, str]] = None) -> Tuple[int, str, str]:
    proc = Popen(args, stdout=PIPE, stderr=PIPE, text=True, env=env)
    out, err = proc.communicate()
    return proc.returncode, out, err

def strip_comments(src: str) -> str:
    out: List[str] = []
    i, n = 0, len(src)
    in_str: Optional[str] = None
    while i < n:
        ch = src[i]
        if in_str is not None:
            out.append(ch)
            if ch == "\\" and i + 1 < n:
                out.append(src[i + 1])
                i += 2
                continue
            if ch == in_str:
                in_str = None
            i += 1
            continue
        if ch in ('"', "'"):
            in_str = ch
            out.append(ch)
            i += 1
            continue
        if ch == "/" and i + 1 < n and src[i + 1] == "/":
            i += 2
            while i < n and src[i] != "\n":
                i += 1
            continue
        if ch == "/" and i + 1 < n and src[i + 1] == "*":
            i += 2
            while i + 1 < n and not (src[i] == "*" and src[i + 1] == "/"):
                if src[i] == "\n":
                    out.append("\n")
                i += 1
            i += 2
            continue
        out.append(ch)
        i += 1
    return "".join(out)

def find_matching(src: str, open_idx: int, open_ch: str = "{", close_ch: str = "}") -> int:
    depth = 0
    i = open_idx
    n = len(src)
    while i < n:
        if src[i] == open_ch:
            depth += 1
        elif src[i] == close_ch:
            depth -= 1
            if depth == 0:
                return i
        i += 1
    return -1

def stmt_start_before(src: str, pos: int) -> int:
    i = pos
    while i > 0 and src[i - 1] not in ";{}":
        i -= 1
    while i < pos and src[i] in " \t\r\n":
        i += 1
    return i

def extract_function_def(clean: str, name: str) -> Optional[Tuple[str, str]]:
    pat = rx_compile(r"\b" + re.escape(name) + r"\s*\(")
    for m in pat.finditer(clean):
        paren = clean.find("(", m.start())
        if paren < 0:
            continue
        pclose = find_matching(clean, paren, "(", ")")
        if pclose < 0:
            continue
        rest = clean[pclose + 1 :]
        if not re.match(r"\s*(?:noexcept\s*)?\{", rest):
            continue
        brace = pclose + 1 + rest.find("{")
        bend = find_matching(clean, brace, "{", "}")
        if bend < 0:
            continue
        st = stmt_start_before(clean, m.start())
        prefix = clean[:st].rstrip()
        if prefix.endswith(">"):
            tpos = prefix.rfind("template")
            if tpos >= 0 and ";" not in prefix[tpos:] and "{" not in prefix[tpos:] and "}" not in prefix[tpos:]:
                st = tpos
        return clean[st : bend + 1], clean[brace : bend + 1]
    return None

def extract_struct_def(clean: str, name: str) -> Optional[str]:
    pat = rx_compile(r"\bstruct\s+(?:alignas\s*\([^)]*\)\s+)?" + re.escape(name) + r"\s*\{")
    m = pat.finditer(clean)
    for hit in m:
        brace = clean.find("{", hit.start())
        bend = find_matching(clean, brace, "{", "}")
        if bend < 0:
            continue
        semi = clean.find(";", bend)
        if semi < 0:
            continue
        return clean[hit.start() : semi + 1]
    return None

_ENV_HARNESS_CPP = r"""
#include <cstdio>
#include <cstdlib>
#include <cstring>

__PARSER_DEFS__

int main(int argc, char** argv) {
    if (argc != 2) return 2;
    if (std::strcmp(argv[1], "moe") == 0) {
        std::printf("VAL=%d\n", imma_musa_moe_r3_compact_enabled() ? 1 : 0);
        return 0;
    }
    if (std::strcmp(argv[1], "wo") == 0) {
        std::printf("VAL=%d\n", imma_musa_gdn_wo_ph128_r3_enabled() ? 1 : 0);
        return 0;
    }
    return 2;
}
"""

_ORACLE_HARNESS_CPP = r"""
#include <ucontext.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <random>
#include <vector>

#define __global__
#define __device__
#define __forceinline__ inline
#define __launch_bounds__(...)
#define __restrict__ __restrict
#define __shared__ static

#define HERD_GLOBAL_PTR(T) T*
#define HERD_AS_GLOBAL(T, ptr) (reinterpret_cast<T*>(const_cast<void*>(static_cast<const void*>(ptr))))
#define HERD_KEEP_REG_1(a) ((void)0)

struct dim3 {
    unsigned x, y, z;
    dim3(unsigned x_ = 1, unsigned y_ = 1, unsigned z_ = 1) : x(x_), y(y_), z(z_) {}
};
struct alignas(16) uint4 { uint32_t x, y, z, w; };
struct alignas(16) float4 { float x, y, z, w; };

static inline uint32_t __dp4a(uint32_t a, uint32_t b, uint32_t c) {
    return c
        + (a & 0xFFu) * (b & 0xFFu)
        + ((a >> 8) & 0xFFu) * ((b >> 8) & 0xFFu)
        + ((a >> 16) & 0xFFu) * ((b >> 16) & 0xFFu)
        + ((a >> 24) & 0xFFu) * ((b >> 24) & 0xFFu);
}

namespace herd::musa_math {
static inline float sigmoidf_fast(float x) {
    return 1.0f / (1.0f + std::exp(-x));
}
static inline float rcpf_fast(float x) {
    return 1.0f / x;
}
} // namespace herd::musa_math

namespace sim {
static constexpr int kMaxThreads = 256;
static constexpr size_t kStackBytes = 32768;
enum class State : uint8_t { kRun, kBarrier, kDone };

struct CtaRuntime {
    ucontext_t main_ctx{};
    ucontext_t fib_ctx[kMaxThreads]{};
    alignas(16) char stacks[kMaxThreads][kStackBytes]{};
    State st[kMaxThreads]{};
    int n_threads = 256;
    int cur_tid = 0;
    std::function<void()> body;
};

static CtaRuntime* g_rt = nullptr;
static dim3 g_threadIdx{0, 0, 0};
static dim3 g_blockIdx{0, 0, 0};
static dim3 g_blockDim{256, 1, 1};
static dim3 g_gridDim{1, 1, 1};

static void fiber_entry(int tid) {
    g_threadIdx = dim3(unsigned(tid), 0, 0);
    g_rt->cur_tid = tid;
    g_rt->body();
    g_rt->st[tid] = State::kDone;
    swapcontext(&g_rt->fib_ctx[tid], &g_rt->main_ctx);
}

static void do_syncthreads() {
    const int tid = g_rt->cur_tid;
    g_rt->st[tid] = State::kBarrier;
    swapcontext(&g_rt->fib_ctx[tid], &g_rt->main_ctx);
}

static void run_cta(dim3 bidx, dim3 gdim, dim3 bdim, std::function<void()> fn) {
    static CtaRuntime rt;
    g_rt = &rt;
    g_blockIdx = bidx;
    g_gridDim = gdim;
    g_blockDim = bdim;
    rt.n_threads = int(bdim.x * bdim.y * bdim.z);
    rt.body = std::move(fn);
    for (int t = 0; t < rt.n_threads; ++t) {
        rt.st[t] = State::kRun;
        getcontext(&rt.fib_ctx[t]);
        rt.fib_ctx[t].uc_stack.ss_sp = rt.stacks[t];
        rt.fib_ctx[t].uc_stack.ss_size = kStackBytes;
        rt.fib_ctx[t].uc_link = &rt.main_ctx;
        makecontext(&rt.fib_ctx[t], reinterpret_cast<void(*)()>(fiber_entry), 1, t);
    }
    while (true) {
        int n_run = 0;
        for (int t = 0; t < rt.n_threads; ++t) {
            if (rt.st[t] == State::kRun) {
                ++n_run;
                g_threadIdx = dim3(unsigned(t), 0, 0);
                rt.cur_tid = t;
                swapcontext(&rt.main_ctx, &rt.fib_ctx[t]);
            }
        }
        int n_bar = 0, n_done = 0;
        for (int t = 0; t < rt.n_threads; ++t) {
            if (rt.st[t] == State::kBarrier) ++n_bar;
            else if (rt.st[t] == State::kDone) ++n_done;
        }
        if (n_done == rt.n_threads) break;
        if (n_bar == rt.n_threads) {
            for (int t = 0; t < rt.n_threads; ++t) rt.st[t] = State::kRun;
            continue;
        }
        if (n_run == 0) {
            std::fprintf(stderr, "CTA_DEADLOCK: bar=%d done=%d/%d at block(%u,%u,%u)\n",
                         n_bar, n_done, rt.n_threads, g_blockIdx.x, g_blockIdx.y, g_blockIdx.z);
            std::exit(2);
        }
    }
}

template <typename Fn>
static void launch_grid(dim3 grid, dim3 block, Fn fn) {
    for (unsigned bz = 0; bz < grid.z; ++bz)
        for (unsigned by = 0; by < grid.y; ++by)
            for (unsigned bx = 0; bx < grid.x; ++bx)
                run_cta(dim3(bx, by, bz), grid, block, fn);
}
} // namespace sim

#define threadIdx (sim::g_threadIdx)
#define blockIdx (sim::g_blockIdx)
#define blockDim (sim::g_blockDim)
#define gridDim (sim::g_gridDim)
#define __syncthreads() sim::do_syncthreads()

__EXTRACTED_KERNELS__

// Host helper to pack Contig64 U4 matrix matching imma_u4_experts layout:
// For [n_out, n_in] with n_out % 64 == 0, n_in % 128 == 0:
// Each 64-row block b64 has (n_in / 128) chunks of 256 uint4:
//   within chunk kt (covering 128 input cols), lane = r64 * 4 + k4 (0..255),
//   where r64 = row % 64, k4 = 0..3.
//   uint4 word w (x,y,z,w -> c=0..3):
//     low nibbles  = cols [kt*128 + c*32 + k4*4 + 0..3]
//     high nibbles = cols [kt*128 + c*32 + 16 + k4*4 + 0..3]
static void pack_u4_contig64(const uint8_t* w_nib, int n_out, int n_in,
                             std::vector<uint4>& out_u4, std::vector<uint32_t>& out_wsum) {
    const int nb64 = n_out / 64;
    const int k128 = n_in / 128;
    out_u4.assign(size_t(nb64) * size_t(k128) * 256u, uint4{0, 0, 0, 0});
    out_wsum.assign(size_t(n_out), 0u);
    for (int r = 0; r < n_out; ++r) {
        uint32_t rsum = 0u;
        for (int c = 0; c < n_in; ++c) rsum += uint32_t(w_nib[size_t(r) * n_in + c] & 0xFu);
        out_wsum[r] = rsum;
    }
    for (int b64 = 0; b64 < nb64; ++b64) {
        for (int kt = 0; kt < k128; ++kt) {
            for (int r64 = 0; r64 < 64; ++r64) {
                const int row = b64 * 64 + r64;
                for (int k4 = 0; k4 < 4; ++k4) {
                    uint32_t words[4] = {0, 0, 0, 0};
                    for (int c = 0; c < 4; ++c) {
                        const int base_col = kt * 128 + c * 32 + k4 * 4;
                        uint32_t lo = 0u, hi = 0u;
                        for (int byte_i = 0; byte_i < 4; ++byte_i) {
                            const uint32_t n_lo = w_nib[size_t(row) * n_in + base_col + byte_i] & 0xFu;
                            const uint32_t n_hi = w_nib[size_t(row) * n_in + base_col + 16 + byte_i] & 0xFu;
                            lo |= (n_lo << (byte_i * 8));
                            hi |= ((n_hi << 4) << (byte_i * 8));
                        }
                        words[c] = lo | hi;
                    }
                    const int lane = r64 * 4 + k4;
                    out_u4[(size_t(b64) * k128 + kt) * 256u + lane] =
                        uint4{words[0], words[1], words[2], words[3]};
                }
            }
        }
    }
}

static bool test_r3_compact_plan_and_kernels() {
    constexpr int n = 3;
    constexpr int rr = 24;
    constexpr int n_embd = 2048;
    constexpr int n_ff = 512;
    constexpr int n_experts = 25;

    std::mt19937 rng(0x138C0DEu);
    std::uniform_int_distribution<int> nib_dist(0, 15);
    std::uniform_int_distribution<int> u8_dist(0, 255);
    std::uniform_real_distribution<float> sc_dist(0.01f, 0.08f);

    // Prepare CompactX for 3 rows x 2048 cols
    alignas(16) uint32_t x_u32[n * 512];
    float x_scales[n];
    uint32_t x_sums[n];
    std::vector<uint8_t> x_raw(n * n_embd);
    for (int r = 0; r < n; ++r) {
        x_scales[r] = sc_dist(rng);
        uint32_t s = 0u;
        for (int c = 0; c < n_embd; ++c) {
            const uint8_t v = uint8_t(u8_dist(rng));
            x_raw[r * n_embd + c] = v;
            s += v;
        }
        x_sums[r] = s;
        for (int w = 0; w < 512; ++w) {
            x_u32[r * 512 + w] =
                uint32_t(x_raw[r * n_embd + w * 4 + 0]) |
                (uint32_t(x_raw[r * n_embd + w * 4 + 1]) << 8) |
                (uint32_t(x_raw[r * n_embd + w * 4 + 2]) << 16) |
                (uint32_t(x_raw[r * n_embd + w * 4 + 3]) << 24);
        }
    }

    // Build compact expert blobs (gate 512x2048, up 512x2048, down 2048x512)
    struct ExpertBlob {
        std::vector<uint8_t> g_nib, u_nib, d_nib;
        std::vector<float> g_sc, u_sc, d_sc;
        std::vector<uint8_t> raw_bytes;
    };
    const size_t gate_bytes = (n_ff / 64) * (n_embd / 128) * 256u * sizeof(uint4); // 8*16*256*16 = 524288
    const size_t up_off = gate_bytes;
    const size_t gu_sc_off = 2 * gate_bytes;
    const size_t gu_su_off = gu_sc_off + 2 * n_ff * sizeof(float);
    const size_t down_off = gu_su_off + 2 * n_ff * sizeof(uint32_t);
    const size_t down_bytes = (n_embd / 64) * (n_ff / 128) * 256u * sizeof(uint4); // 32*4*256*16 = 524288
    const size_t d_sc_off = down_off + down_bytes;
    const size_t d_su_off = d_sc_off + n_embd * sizeof(float);
    const size_t total_exp_bytes = d_su_off + n_embd * sizeof(uint32_t);

    // Note: in routed expert layout, wg_sc is at gu_scales_off, wu_sc is... wait:
    // Let's check kernel: both g_ptr0 + gu_scales_off and u_ptr0 + gu_scales_off!
    // Since g_ptr0 = exp_base + gate_off (0) and u_ptr0 = exp_base + up_off (gate_bytes),
    // if gu_scales_off is relative to g_ptr0/u_ptr0, let's place each matrix's [u4 | scales | wsums]
    // self-contained at gate_off, up_off, down_off so g_ptr0 + mat_sc_off and u_ptr0 + mat_sc_off are exact!
    const size_t gu_mat_sc_off = gate_bytes;
    const size_t gu_mat_su_off = gu_mat_sc_off + n_ff * sizeof(float);
    const size_t single_gu_stride = gu_mat_su_off + n_ff * sizeof(uint32_t);
    const size_t e_gate_off = 0;
    const size_t e_up_off = single_gu_stride;
    const size_t e_down_off = 2 * single_gu_stride;
    const size_t d_mat_sc_off = down_bytes;
    const size_t d_mat_su_off = d_mat_sc_off + n_embd * sizeof(float);
    const size_t single_dn_stride = d_mat_su_off + n_embd * sizeof(uint32_t);
    (void)total_exp_bytes;

    std::vector<ExpertBlob> experts(n_experts + 1); // last one = shared expert
    std::vector<const void*> d_slots(n_experts, nullptr);
    for (int e = 0; e <= n_experts; ++e) {
        auto& eb = experts[e];
        eb.g_nib.resize(size_t(n_ff) * n_embd);
        eb.u_nib.resize(size_t(n_ff) * n_embd);
        eb.d_nib.resize(size_t(n_embd) * n_ff);
        for (auto& v : eb.g_nib) v = uint8_t(nib_dist(rng));
        for (auto& v : eb.u_nib) v = uint8_t(nib_dist(rng));
        for (auto& v : eb.d_nib) v = uint8_t(nib_dist(rng));
        eb.g_sc.resize(n_ff); eb.u_sc.resize(n_ff); eb.d_sc.resize(n_embd);
        for (auto& v : eb.g_sc) v = sc_dist(rng);
        for (auto& v : eb.u_sc) v = sc_dist(rng);
        for (auto& v : eb.d_sc) v = sc_dist(rng);

        std::vector<uint4> gu4, uu4, du4;
        std::vector<uint32_t> gsu, usu, dsu;
        pack_u4_contig64(&eb.g_nib[0], n_ff, n_embd, gu4, gsu);
        pack_u4_contig64(&eb.u_nib[0], n_ff, n_embd, uu4, usu);
        pack_u4_contig64(&eb.d_nib[0], n_embd, n_ff, du4, dsu);

        eb.raw_bytes.assign(2 * single_gu_stride + single_dn_stride, 0);
        std::memcpy(&eb.raw_bytes[e_gate_off], &gu4[0], gate_bytes);
        std::memcpy(&eb.raw_bytes[e_gate_off + gu_mat_sc_off], &eb.g_sc[0], n_ff * sizeof(float));
        std::memcpy(&eb.raw_bytes[e_gate_off + gu_mat_su_off], &gsu[0], n_ff * sizeof(uint32_t));

        std::memcpy(&eb.raw_bytes[e_up_off], &uu4[0], gate_bytes);
        std::memcpy(&eb.raw_bytes[e_up_off + gu_mat_sc_off], &eb.u_sc[0], n_ff * sizeof(float));
        std::memcpy(&eb.raw_bytes[e_up_off + gu_mat_su_off], &usu[0], n_ff * sizeof(uint32_t));

        std::memcpy(&eb.raw_bytes[e_down_off], &du4[0], down_bytes);
        std::memcpy(&eb.raw_bytes[e_down_off + d_mat_sc_off], &eb.d_sc[0], n_embd * sizeof(float));
        std::memcpy(&eb.raw_bytes[e_down_off + d_mat_su_off], &dsu[0], n_embd * sizeof(uint32_t));

        if (e < n_experts) d_slots[e] = &eb.raw_bytes[0];
    }
    const auto& sh_exp = experts[n_experts];

    // 5 adversarial routing scenarios covering u in {0, 1, 15, 16, 24} + intra-token duplicate eids:
    struct Scenario {
        const char* label;
        int expected_active_slots;
        int32_t ids[rr];
    };
    Scenario cases[] = {
        {
            "u0_all_negative",
            0,
            {-1,-1,-1,-1,-1,-1,-1,-1, -1,-1,-1,-1,-1,-1,-1,-1, -1,-1,-1,-1,-1,-1,-1,-1}
        },
        {
            "u1_single_expert_3rows",
            1,
            {5,-1,-1,-1,-1,-1,-1,-1,  5,-1,-1,-1,-1,-1,-1,-1,  5,-1,-1,-1,-1,-1,-1,-1}
        },
        {
            "u1_intra_tok_dup_degenerate",
            2, // slot 0 merges across tok0/1/2 (cnt=3); duplicate slot 1 in tok0 preserved separately (cnt=1) -> 0 dropped slots!
            {7, 7,-1,-1,-1,-1,-1,-1,  7,-1,-1,-1,-1,-1,-1,-1,  7,-1,-1,-1,-1,-1,-1,-1}
        },
        {
            "u15_full_wave_16slots_boundary",
            15, // tok0: 0..7 (8), tok1: 0..3,8..11 (4 new -> 12), tok2: 0,8,12..14,1..3 (3 new -> 15)
            {0,1,2,3,4,5,6,7,  0,1,2,3,8,9,10,11,  0,8,12,13,14,1,2,3}
        },
        {
            "u16_overflow_by_one",
            16, // tok0: 0..7 (8), tok1: 8..15 (8 new -> 16), tok2: 0..7 (0 new -> 16)
            {0,1,2,3,4,5,6,7,  8,9,10,11,12,13,14,15,  0,1,2,3,4,5,6,7}
        },
        {
            "u24_max_disjoint_overflow",
            24, // 24 completely distinct experts -> tests all 9 tail slots [15..23]!
            {0,1,2,3,4,5,6,7,  8,9,10,11,12,13,14,15,  16,17,18,19,20,21,22,23}
        },
    };

    const float clamp_lim = 6.0f;
    const float sh_clamp = 0.0f;
    const float sh_gs = 0.9f, sh_us = 1.1f, sh_ds = 0.85f;

    for (const auto& sc : cases) {
        ImmaCompactDedupPlan plan{};
        std::memset(&plan, 0xA5, sizeof(plan));
        sim::launch_grid(dim3(1, 1, 1), dim3(256, 1, 1), [&]() {
            imma_u4_build_compact_dedup_plan_from_ids_r3_kernel(&sc.ids[0], n, &plan);
        });

        // 1. Audit plan packing, descending LPT order, tail clearing [active..63], and bijection with valid ids:
        int active = 0;
        int covered_mask = 0;
        int total_visits = 0;
        for (int s = 0; s < 64; ++s) {
            if (plan.cnt[s] > 0) {
                if (s != active) {
                    std::fprintf(stderr, "PLAN_GAP [%s] active slot at %d after empty\n", sc.label, s);
                    return false;
                }
                if (s > 0 && plan.cnt[s] > plan.cnt[s - 1]) {
                    std::fprintf(stderr, "PLAN_LPT_ORDER [%s] cnt[%d]=%d > cnt[%d]=%d\n",
                                 sc.label, s, plan.cnt[s], s - 1, plan.cnt[s - 1]);
                    return false;
                }
                for (int k = 0; k < plan.cnt[s]; ++k) {
                    const int da = int((plan.dst_pack[s] >> (k * 8)) & 0xFFu);
                    const int tk = int((plan.tok_pack[s] >> (k * 8)) & 0xFFu);
                    if (da < 0 || da >= rr || tk != (da >> 3) || sc.ids[da] != plan.eid[s]) {
                        std::fprintf(stderr, "PLAN_CORRUPT_PACK [%s] slot=%d k=%d da=%d tk=%d eid=%d\n",
                                     sc.label, s, k, da, tk, plan.eid[s]);
                        return false;
                    }
                    if (covered_mask & (1 << da)) {
                        std::fprintf(stderr, "PLAN_DUPLICATE_VISIT [%s] da=%d visited twice\n", sc.label, da);
                        return false;
                    }
                    covered_mask |= (1 << da);
                    ++total_visits;
                }
                ++active;
            } else {
                if (plan.cnt[s] != 0 || plan.eid[s] != -1 || plan.dst_pack[s] != 0ULL || plan.tok_pack[s] != 0ULL) {
                    std::fprintf(stderr, "PLAN_TAIL_DIRTY [%s] slot=%d not zeroed\n", sc.label, s);
                    return false;
                }
            }
        }
        int want_visits = 0;
        for (int i = 0; i < rr; ++i) if (sc.ids[i] >= 0) ++want_visits;
        if (active != sc.expected_active_slots || total_visits != want_visits) {
            std::fprintf(stderr, "PLAN_COUNT_MISMATCH [%s] active=%d(want %d) visits=%d(want %d)\n",
                         sc.label, active, sc.expected_active_slots, total_visits, want_visits);
            return false;
        }

        // 2. Run GU compact wave 1 (dim3(16, 16), HAS_SHARED=true, slot_base=0) + overflow tail (dim3(16, 9), HAS_SHARED=false, slot_base=15)
        alignas(16) std::vector<float> h_got(rr * n_ff, -999.0f);
        alignas(16) std::vector<float> sh_h_got(n * n_ff, -999.0f);
        sim::launch_grid(dim3(16, 16, 1), dim3(256, 1, 1), [&]() {
            imma_u4_moe_decode_gu_sk2_r3_compact_v2_256_kernel<true>(
                &d_slots[0], &plan, &x_u32[0], &x_scales[0], &x_sums[0], &h_got[0],
                e_gate_off, e_up_off, gu_mat_sc_off, gu_mat_su_off,
                rr, clamp_lim,
                &sh_exp.raw_bytes[e_gate_off], gu_mat_sc_off, gu_mat_su_off,
                &sh_exp.raw_bytes[e_up_off], gu_mat_sc_off, gu_mat_su_off,
                &sh_h_got[0], sh_clamp, sh_gs, sh_us, 0);
        });
        sim::launch_grid(dim3(16, 9, 1), dim3(256, 1, 1), [&]() {
            imma_u4_moe_decode_gu_sk2_r3_compact_v2_256_kernel<false>(
                &d_slots[0], &plan, &x_u32[0], &x_scales[0], &x_sums[0], &h_got[0],
                e_gate_off, e_up_off, gu_mat_sc_off, gu_mat_su_off,
                rr, clamp_lim,
                nullptr, 0, 0, nullptr, 0, 0, nullptr, 0.0f, 1.0f, 1.0f, 15);
        });

        // Verify GU bit-exact (0-ULP) against direct integer dot-product oracle:
        auto eval_gu_ref = [&](const ExpertBlob& eb, int tk, float g_os, float u_os, float clim, float* dst_row) {
            for (int row = 0; row < n_ff; ++row) {
                int32_t dg = 0, du = 0;
                for (int c = 0; c < n_embd; ++c) {
                    const int xv = int(x_raw[tk * n_embd + c]) - 128;
                    const int wg = int(eb.g_nib[size_t(row) * n_embd + c]) - 8;
                    const int wu = int(eb.u_nib[size_t(row) * n_embd + c]) - 8;
                    dg += wg * xv;
                    du += wu * xv;
                }
                float gv = float(dg) * (eb.g_sc[row] * g_os * x_scales[tk]);
                float uv = float(du) * (eb.u_sc[row] * u_os * x_scales[tk]);
                if (clim > 0.0f) {
                    gv = std::min(gv, clim);
                    uv = std::min(std::max(uv, -clim), clim);
                }
                dst_row[row] = (gv * herd::musa_math::sigmoidf_fast(gv)) * uv;
            }
        };

        std::vector<float> ref_row(n_ff);
        for (int r = 0; r < n; ++r) {
            eval_gu_ref(sh_exp, r, sh_gs, sh_us, sh_clamp, &ref_row[0]);
            for (int c = 0; c < n_ff; ++c) {
                if (std::memcmp(&sh_h_got[r * n_ff + c], &ref_row[c], 4) != 0) {
                    std::fprintf(stderr, "SH_GU_0ULP_FAIL [%s] r=%d c=%d got=%g exp=%g\n",
                                 sc.label, r, c, sh_h_got[r * n_ff + c], ref_row[c]);
                    return false;
                }
            }
        }
        for (int a = 0; a < rr; ++a) {
            if (sc.ids[a] < 0) continue;
            eval_gu_ref(experts[sc.ids[a]], a >> 3, 1.0f, 1.0f, clamp_lim, &ref_row[0]);
            for (int c = 0; c < n_ff; ++c) {
                if (std::memcmp(&h_got[a * n_ff + c], &ref_row[c], 4) != 0) {
                    std::fprintf(stderr, "ROUTED_GU_0ULP_FAIL [%s] slot=%d eid=%d c=%d got=%g exp=%g\n",
                                 sc.label, a, sc.ids[a], c, h_got[a * n_ff + c], ref_row[c]);
                    return false;
                }
            }
        }

        // 3. Prequantize h_got + sh_h_got (tot_h = rr + n = 27) and run DOWN compact wave 1 + overflow tail:
        constexpr int tot_h = rr + n;
        alignas(16) uint32_t h_u32_preq[tot_h * 128];
        float h_sc_preq[tot_h];
        uint32_t h_su_preq[tot_h];
        std::vector<uint8_t> h_qraw(tot_h * n_ff, 128u);
        for (int hi = 0; hi < tot_h; ++hi) {
            h_sc_preq[hi] = sc_dist(rng);
            uint32_t s = 0u;
            for (int c = 0; c < n_ff; ++c) {
                const uint8_t qv = uint8_t(u8_dist(rng));
                h_qraw[hi * n_ff + c] = qv;
                s += qv;
            }
            h_su_preq[hi] = s;
            for (int w = 0; w < 128; ++w) {
                h_u32_preq[hi * 128 + w] =
                    uint32_t(h_qraw[hi * n_ff + w * 4 + 0]) |
                    (uint32_t(h_qraw[hi * n_ff + w * 4 + 1]) << 8) |
                    (uint32_t(h_qraw[hi * n_ff + w * 4 + 2]) << 16) |
                    (uint32_t(h_qraw[hi * n_ff + w * 4 + 3]) << 24);
            }
        }

        alignas(16) std::vector<float> d_got(rr * n_embd, -999.0f);
        alignas(16) std::vector<float> sh_d_got(n * n_embd, -999.0f);
        sim::launch_grid(dim3(16, 16, 1), dim3(256, 1, 1), [&]() {
            imma_u4_moe_decode_down_fw256_r3_compact_256_kernel<true>(
                &d_slots[0], &plan, &d_got[0],
                e_down_off, d_mat_sc_off, d_mat_su_off, n_embd, rr,
                &sh_exp.raw_bytes[e_down_off], d_mat_sc_off, d_mat_su_off,
                &sh_d_got[0], sh_ds,
                &h_u32_preq[0], &h_sc_preq[0], &h_su_preq[0], 0);
        });
        sim::launch_grid(dim3(16, 9, 1), dim3(256, 1, 1), [&]() {
            imma_u4_moe_decode_down_fw256_r3_compact_256_kernel<false>(
                &d_slots[0], &plan, &d_got[0],
                e_down_off, d_mat_sc_off, d_mat_su_off, n_embd, rr,
                nullptr, 0, 0, nullptr, 1.0f,
                &h_u32_preq[0], &h_sc_preq[0], &h_su_preq[0], 15);
        });

        auto eval_dn_ref = [&](const ExpertBlob& eb, int h_idx, float d_os, float* dst_row) {
            for (int r0 = 0; r0 < n_embd; ++r0) {
                int32_t dd = 0;
                for (int c = 0; c < n_ff; ++c) {
                    const int hv = int(h_qraw[h_idx * n_ff + c]) - 128;
                    const int wd = int(eb.d_nib[size_t(r0) * n_ff + c]) - 8;
                    dd += wd * hv;
                }
                dst_row[r0] = float(dd) * (eb.d_sc[r0] * d_os * h_sc_preq[h_idx]);
            }
        };

        std::vector<float> ref_drow(n_embd);
        for (int r = 0; r < n; ++r) {
            eval_dn_ref(sh_exp, rr + r, sh_ds, &ref_drow[0]);
            for (int c = 0; c < n_embd; ++c) {
                if (std::memcmp(&sh_d_got[r * n_embd + c], &ref_drow[c], 4) != 0) {
                    std::fprintf(stderr, "SH_DN_0ULP_FAIL [%s] r=%d c=%d got=%g exp=%g\n",
                                 sc.label, r, c, sh_d_got[r * n_embd + c], ref_drow[c]);
                    return false;
                }
            }
        }
        for (int a = 0; a < rr; ++a) {
            if (sc.ids[a] < 0) continue;
            eval_dn_ref(experts[sc.ids[a]], a, 1.0f, &ref_drow[0]);
            for (int c = 0; c < n_embd; ++c) {
                if (std::memcmp(&d_got[a * n_embd + c], &ref_drow[c], 4) != 0) {
                    std::fprintf(stderr, "ROUTED_DN_0ULP_FAIL [%s] slot=%d eid=%d c=%d got=%g exp=%g\n",
                                 sc.label, a, sc.ids[a], c, d_got[a * n_embd + c], ref_drow[c]);
                    return false;
                }
            }
        }
    }
    return true;
}

static bool test_ph128_r3_smem_and_arithmetic() {
    constexpr int n_in = 4096;
    constexpr int rows = 3;
    constexpr size_t kRowBytes = 4352u;
    constexpr size_t kR3Bytes = 3u * kRowBytes; // 13,056 B < 13,824 B Q8_1
    static_assert(kR3Bytes == 13056u && kR3Bytes < 3u * 4608u);

    std::mt19937 rng(0x9128B3u);
    std::uniform_real_distribution<float> x_dist(-3.5f, 3.5f);
    std::uniform_int_distribution<int> nib_dist(0, 15);
    std::uniform_real_distribution<float> sc_dist(0.02f, 0.09f);

    // Row 0: normal mixed floats; Row 1: all zeros (degenerate amax==0); Row 2: large dynamic range + tail heads
    alignas(16) std::vector<float> x_in(rows * n_in, 0.0f);
    for (int c = 0; c < n_in; ++c) {
        x_in[0 * n_in + c] = x_dist(rng);
        x_in[1 * n_in + c] = 0.0f; // zero-row edge case!
        x_in[2 * n_in + c] = ((c / 128) == 7) ? 0.0f : (x_dist(rng) * 4.0f);
    }

    // Scratch with 64-byte canary guards before and after the exact 13,056 B region
    alignas(16) std::vector<uint8_t> guarded_scratch(64 + kR3Bytes + 64, 0xCDu);
    uint8_t* q8_buf = &guarded_scratch[64];
    auto* px_u32 = reinterpret_cast<uint32_t*>(q8_buf);
    auto* px_sc = reinterpret_cast<float*>(q8_buf + size_t(rows) * size_t(n_in));
    auto* px_bi = reinterpret_cast<int32_t*>(q8_buf + size_t(rows) * size_t(n_in) + size_t(rows) * 32u * sizeof(float));

    sim::launch_grid(dim3(32, 3, 1), dim3(128, 1, 1), [&]() {
        imma_pack_fp32_4096_to_ph128_64cta_kernel(&x_in[0], px_u32, px_sc, px_bi);
    });

    for (size_t i = 0; i < 64; ++i) {
        if (guarded_scratch[i] != 0xCDu || guarded_scratch[64 + kR3Bytes + i] != 0xCDu) {
            std::fprintf(stderr, "PH128_R3_CANARY_OVERRUN at byte %zu\n", i);
            return false;
        }
    }

    // Test both exact n_out == n_pad (1024) and ragged logical_n_out < n_pad (1020 < 1024)
    for (int logical_n_out : {1024, 1020}) {
        const int n_pad = 1024;
        std::vector<uint8_t> w_nib(size_t(n_pad) * n_in);
        for (auto& v : w_nib) v = uint8_t(nib_dist(rng));
        std::vector<float> w_sc(n_pad);
        for (auto& v : w_sc) v = sc_dist(rng);

        // Note: perhead128_256cta_rN_kernel uses b8 layout:
        // wp = w_u4 + (b8 >> 3) * (n_in >> 7) * 256 + ((b8 & 7) * 32 + (tid & 31)) + kt * 256
        // which is identical to pack_u4_contig64 (lane = r64 * 4 + k4 = ((b8&7)*8 + row8)*4 + k4 = (b8&7)*32 + (tid&31))!
        std::vector<uint4> w_u4;
        std::vector<uint32_t> w_su_unused;
        pack_u4_contig64(&w_nib[0], n_pad, n_in, w_u4, w_su_unused);

        const float out_scale = 0.75f;
        std::vector<float> y_got(size_t(rows) * logical_n_out, -777.0f);
        sim::launch_grid(dim3(unsigned(n_pad / 8), 1, 1), dim3(256, 1, 1), [&]() {
            imma_u4_c64_perhead128_256cta_rN_kernel<3>(
                &w_u4[0], &w_sc[0], px_u32, px_sc, px_bi, &y_got[0],
                n_in, logical_n_out, rows, out_scale);
        });

        // Also instantiate <2> and <4> to force compile-time static_assert(SMEM == 2192u) across R in {2,3,4}:
        if (false) {
            imma_u4_c64_perhead128_256cta_rN_kernel<2>(nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 4096, 1024, 2, 1.0f);
            imma_u4_c64_perhead128_256cta_rN_kernel<4>(nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 4096, 1024, 4, 1.0f);
        }

        // Exact PerHead128 arithmetic oracle over quantized bytes:
        const uint8_t* q_bytes = reinterpret_cast<const uint8_t*>(px_u32);
        for (int r = 0; r < rows; ++r) {
            for (int mr = 0; mr < logical_n_out; ++mr) {
                double ref_sum = 0.0;
                for (int hb = 0; hb < 32; ++hb) {
                    int32_t seg_dot = 0;
                    for (int j = 0; j < 128; ++j) {
                        const int c = hb * 128 + j;
                        const int xv = int(q_bytes[size_t(r) * n_in + c]) - 128;
                        const int wv = int(w_nib[size_t(mr) * n_in + c]) - 8;
                        seg_dot += wv * xv;
                    }
                    ref_sum += double(seg_dot) * double(px_sc[r * 32 + hb]);
                }
                const float exp_y = float(ref_sum * double(w_sc[mr] * out_scale));
                const float got_y = y_got[size_t(r) * logical_n_out + mr];
                if (r == 1) {
                    // Zero row MUST produce exact 0.0f
                    if (got_y != 0.0f) {
                        std::fprintf(stderr, "PH128_R3_ZERO_ROW_FAIL n_out=%d mr=%d got=%g\n",
                                     logical_n_out, mr, got_y);
                        return false;
                    }
                } else {
                    const float tol = 1e-4f * std::max(1.0f, std::fabs(exp_y));
                    if (!std::isfinite(got_y) || std::fabs(got_y - exp_y) > tol) {
                        std::fprintf(stderr, "PH128_R3_VAL_FAIL n_out=%d r=%d mr=%d got=%g exp=%g\n",
                                     logical_n_out, r, mr, got_y, exp_y);
                        return false;
                    }
                }
            }
        }
    }
    return true;
}

int main() {
    if (!test_r3_compact_plan_and_kernels()) return 1;
    if (!test_ph128_r3_smem_and_arithmetic()) return 1;
    std::printf("X138_R3_MOE_AND_WO_PH128_ORACLE_OK\n");
    return 0;
}
"""

class MusaX138R3CompactAndWoPh128R3Test(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.hpp_raw = EXPERTS_HPP.read_text(encoding="utf-8")
        cls.hip_raw = EXPERTS_HIP.read_text(encoding="utf-8")
        cls.gdn_raw = GDN_LEAP_HIP.read_text(encoding="utf-8")
        cls.hpp_clean = strip_comments(cls.hpp_raw)
        cls.hip_clean = strip_comments(cls.hip_raw)
        cls.gdn_clean = strip_comments(cls.gdn_raw)

    def test_01_r1_fail_closed_env_parsers(self) -> None:
        """R1: Both HERD_MUSA_MOE_R3_COMPACT & HERD_MUSA_GDN_WO_PH128_R3 default OFF and abort on illegal values."""
        f_moe = extract_function_def(self.hip_clean, "imma_musa_moe_r3_compact_enabled")
        f_wo = extract_function_def(self.hip_clean, "imma_musa_gdn_wo_ph128_r3_enabled")
        self.assertIsNotNone(f_moe, "Missing imma_musa_moe_r3_compact_enabled in imma_u4_experts.hip")
        self.assertIsNotNone(f_wo, "Missing imma_musa_gdn_wo_ph128_r3_enabled in imma_u4_experts.hip")

        parser_defs = f"{f_moe[0]}\n\n{f_wo[0]}\n"
        cpp_src = _ENV_HARNESS_CPP.replace("__PARSER_DEFS__", parser_defs)
        with tempfile.TemporaryDirectory() as td:
            src_p = pathlib.Path(td) / "env_check.cpp"
            exe_p = pathlib.Path(td) / "env_check"
            src_p.write_text(cpp_src, encoding="utf-8")
            rc, _, err = exec_cmd(["g++", "-std=c++20", "-O2", "-Wall", "-Wextra", str(src_p), "-o", str(exe_p)])
            self.assertEqual(rc, 0, f"g++ compile failed:\n{err}")

            for mode, env_name in [("moe", "HERD_MUSA_MOE_R3_COMPACT"), ("wo", "HERD_MUSA_GDN_WO_PH128_R3")]:
                for raw_val, want in [(None, "VAL=0"), ("", "VAL=0"), ("0", "VAL=0"), ("1", "VAL=1")]:
                    env = os.environ.copy()
                    env.pop(env_name, None)
                    if raw_val is not None:
                        env[env_name] = raw_val
                    rc, out, err = exec_cmd([str(exe_p), mode], env=env)
                    self.assertEqual(rc, 0, f"{env_name}={raw_val!r} unexpectedly failed: {err}")
                    self.assertIn(want, out, f"{env_name}={raw_val!r} got {out!r}, expected {want}")

                for bad_val in ["2", "true", "on", "-1"]:
                    env = os.environ.copy()
                    env[env_name] = bad_val
                    rc, out, err = exec_cmd([str(exe_p), mode], env=env)
                    self.assertNotEqual(rc, 0, f"{env_name}={bad_val!r} must fail-closed abort, got rc=0 ({out})")
                    self.assertIn(env_name, err, f"{env_name}={bad_val!r} stderr must name {env_name}, got: {err!r}")

    def test_02_r2_o24_hygiene_and_legacy_invariants(self) -> None:
        """R2: Standalone O-24 kernels (0-atomic, 0-shfl, __launch_bounds__) & untouched R2/gdn_leap/dedup_rN."""
        self.assertIn("bool imma_u4_dense_decode_from_ph128_r3(", self.hpp_clean)
        self.assertNotIn("HERD_MUSA_GDN_WO_PH128_R3", self.gdn_clean)
        self.assertNotIn("HERD_MUSA_MOE_R3_COMPACT", self.gdn_clean)

        atomic_rx = rx_compile(r"\batomic\w*")
        shfl_rx = rx_compile(r"\b__shfl\w*")
        ballot_rx = rx_compile(r"\b__ballot\w*")

        for kname in (
            "imma_u4_build_compact_dedup_plan_from_ids_r3_kernel",
            "imma_u4_moe_decode_gu_sk2_r3_compact_v2_256_kernel",
            "imma_u4_moe_decode_down_fw256_r3_compact_256_kernel",
            "imma_u4_c64_perhead128_256cta_rN_kernel",
        ):
            fd = extract_function_def(self.hip_clean, kname)
            self.assertIsNotNone(fd, f"Missing kernel {kname}")
            full_def, body = fd or ("", "")
            header = full_def.split("{", 1)[0]
            self.assertIn("__global__", header, f"{kname} must be standalone __global__")
            self.assertIn("__launch_bounds__", header, f"{kname} missing __launch_bounds__")
            self.assertEqual(len(list(atomic_rx.finditer(body))), 0, f"{kname} has forbidden atomic op")
            self.assertEqual(len(list(shfl_rx.finditer(body))), 0, f"{kname} has forbidden __shfl op")
            self.assertEqual(len(list(ballot_rx.finditer(body))), 0, f"{kname} has forbidden __ballot op")

        # Verify GU R=3 compact kernel has <= 2048 B SMEM static_assert, uint4 load, #pragma unroll 1, no outer tile loop
        gu_def, gu_body = extract_function_def(
            self.hip_clean, "imma_u4_moe_decode_gu_sk2_r3_compact_v2_256_kernel"
        ) or ("", "")
        self.assertIn("<= 2048u", gu_body)
        self.assertIn("uint4", gu_body)
        self.assertIn("#pragma unroll 1", gu_body)
        self.assertEqual(len(list(rx_compile(r"\bfor\s*\(\s*int\s+tile\b").finditer(gu_body))), 0)

        # Verify imma_launch_moe_dedup_rN body was NOT modified to absorb r3_compact
        dedup_rn = extract_function_def(self.hip_clean, "imma_launch_moe_dedup_rN")
        self.assertIsNotNone(dedup_rn)
        self.assertNotIn("r3_compact", (dedup_rn[1] if dedup_rn else ""))

        # Verify HERD_MUSA_GDN_WO_PH128_R2 branch in imma_u4_dense_decode_perhead128 is strictly px.rows <= 2 -> <2>
        ph_disp = extract_function_def(self.hip_clean, "imma_u4_dense_decode_perhead128")
        self.assertIsNotNone(ph_disp)
        ph_body = ph_disp[1] if ph_disp else ""
        self.assertRegex(
            ph_body,
            r"if\s*\(\s*imma_musa_gdn_wo_ph128_r2_enabled\(\)\s*&&\s*px\.rows\s*<=\s*2\s*\)",
        )
        self.assertRegex(
            ph_body,
            r"if\s*\(\s*imma_musa_gdn_wo_ph128_r3_enabled\(\)\s*&&\s*px\.rows\s*==\s*3\s*\)",
        )

    def test_03_r3_r4_cpp20_live_kernels_oracle(self) -> None:
        """R3 & R4: C++20 live extracted kernel simulation for u in {0,1,15,16,24} & PH128<3> SMEM==2192B."""
        plan_struct = extract_struct_def(self.hip_clean, "ImmaCompactDedupPlan")
        self.assertIsNotNone(plan_struct, "Missing struct ImmaCompactDedupPlan")

        parts: List[str] = [plan_struct or ""]
        for kname in (
            "imma_u4_build_compact_dedup_plan_from_ids_r3_kernel",
            "imma_u4_moe_decode_gu_sk2_r3_compact_v2_256_kernel",
            "imma_u4_moe_decode_down_fw256_r3_compact_256_kernel",
            "imma_pack_fp32_4096_to_ph128_64cta_kernel",
            "imma_u4_c64_perhead128_256cta_rN_kernel",
        ):
            fd = extract_function_def(self.hip_clean, kname)
            self.assertIsNotNone(fd, f"Failed to extract {kname}")
            txt = fd[0] if fd else ""
            if kname == "imma_pack_fp32_4096_to_ph128_64cta_kernel":
                txt = rx_compile(r"(?m)^\s*#if\s+defined\(__MUSA_BUILD__\)").sub("#if 1", txt, count=1)
            parts.append(txt)

        cpp_src = _ORACLE_HARNESS_CPP.replace("__EXTRACTED_KERNELS__", "\n\n".join(parts))
        with tempfile.TemporaryDirectory() as td:
            src_p = pathlib.Path(td) / "x138_oracle.cpp"
            exe_p = pathlib.Path(td) / "x138_oracle"
            src_p.write_text(cpp_src, encoding="utf-8")
            rc, _, err = exec_cmd(["g++", "-std=c++20", "-O2", "-Wall", "-Wextra", str(src_p), "-o", str(exe_p)])
            self.assertEqual(rc, 0, f"Failed to compile extracted R=3 kernels:\n{err}")

            rc, out, err = exec_cmd([str(exe_p)])
            self.assertEqual(rc, 0, f"C++20 live kernel oracle failed:\nSTDOUT:\n{out}\nSTDERR:\n{err}")
            self.assertIn("X138_R3_MOE_AND_WO_PH128_ORACLE_OK", out)

if __name__ == "__main__":
    unittest.main()
