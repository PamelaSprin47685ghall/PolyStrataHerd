#!/usr/bin/env python3
"""Wave X31-D independent adversarial TDD QA suite (pure CPU, no source edits, no remote GPU).

Contract under test:
  R1  Static audit on gdn_leap.hip:
        - `musa_fold_sum128_lane` remains intact (exact 8+8 folded tree);
        - `block_sum_128` MUSA branch keeps 0 shfl/ballot/atomic, `__shared__ float s_sum[kHeadDim + 1]`,
          exactly 3 `__syncthreads()`, a 4-load split + `asm volatile("" ::: "memory")` fence inside
          `if (tid < 16)` preserving `((0+16)+(32+48)) + ((64+80)+(96+112))`, and q0/q1/q2/q3 four-part
          split with >=3 `asm volatile("" ::: "memory")` fences inside `if (tid == 0)` preserving the
          16-term tree;
        - `leap_q4_conv_norm_gates_seq_body` loads `const float4 w4 = reinterpret_cast<const float4*>(conv_w)[c];`
          INSIDE the `for (int r = 0; r < cnt; ++r)` loop body (not live across the 3-barrier
          `block_sum_128`), uses `uint32_t` for `conv_dim/d_inner/qg_stride`, and preserves single
          merged `block_sum_128(` call, `#pragma unroll 1`, `rsqrtf_fast`, `kInvSqrtHeadDim`,
          `r == 0 && snap_seq`, `leap_gdn_gate_from`.
  R2  C++20 128-fiber cooperative ucontext UBSan bit-exact oracle:
        - Part A: extracts the REAL MUSA `block_sum_128` (with `__MUSA_BUILD__`), runs 128 lockstep
          fibers over 14 pathological float regimes + a consecutive double-call WAR/RAW check,
          compares each thread's returned bits against an independent exact-tree reference;
        - Part B: extracts the REAL `leap_q4_conv_norm_gates_seq_body`, runs real Qwen4 geometry
          (`n_head=32, k_heads=16, conv_heads=64, conv_dim=8192, qg_stride=12288, first=14, cnt=2`)
          over CCT {rows 1/2} x {SKIP_L2_NORM false/true} x {snap null/non-null} x regimes, compares
          every output float bitwise with an independent sequential pre-X31 reference, and verifies
          sentinel regions outside `[first, first+rows)` remain untouched and outputs are finite.
  R3  >=18 single-fault adversarial mutants on the real source, each killed by its exact rule id.
"""
from __future__ import annotations

import re
import subprocess
import tempfile
import unittest
from pathlib import Path
from typing import List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[3]
GDN_HIP = ROOT / "features/leapquant-v3/src/gdn_leap.hip"

HELPER_NAME = "musa_fold_sum128_lane"
BLOCK_SUM_NAME = "block_sum_128"
BODY_NAME = "leap_q4_conv_norm_gates_seq_body"


# =============================================================================
# Source parsing helpers
# =============================================================================

def strip_comments(src: str) -> str:
    out: List[str] = []
    i = 0
    n = len(src)
    in_str: Optional[str] = None
    while i < n:
        ch = src[i]
        nxt = src[i + 1] if i + 1 < n else ""
        if in_str:
            out.append(ch)
            if ch == "\\" and i + 1 < n:
                out.append(nxt)
                i += 2
                continue
            if ch == in_str:
                in_str = None
            i += 1
            continue
        if ch == "/" and nxt == "/":
            while i < n and src[i] != "\n":
                i += 1
            continue
        if ch == "/" and nxt == "*":
            i += 2
            while i + 1 < n and not (src[i] == "*" and src[i + 1] == "/"):
                i += 1
            i += 2
            continue
        if ch in ('"', "'"):
            in_str = ch
            out.append(ch)
            i += 1
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def match_pair(src: str, open_idx: int, open_ch: str, close_ch: str) -> int:
    depth = 0
    i = open_idx
    n = len(src)
    in_str: Optional[str] = None
    while i < n:
        ch = src[i]
        if in_str:
            if ch == "\\" and i + 1 < n:
                i += 2
                continue
            if ch == in_str:
                in_str = None
            i += 1
            continue
        if ch in ('"', "'"):
            in_str = ch
            i += 1
            continue
        if ch == open_ch:
            depth += 1
        elif ch == close_ch:
            depth -= 1
            if depth == 0:
                return i
        i += 1
    return -1


def find_defs(src: str, name: str) -> List[Tuple[int, str]]:
    clean = strip_comments(src)
    res: List[Tuple[int, str]] = []
    n = len(clean)
    for m in re.finditer(r"\b" + re.escape(name) + r"\s*\(", clean):
        pos = m.start()
        before = clean[:pos].rstrip()
        if before and before[-1] in ("(", "!", "=", ",", "?", "&&", "||", ">", "<"):
            continue
        open_p = m.end() - 1
        close_p = match_pair(clean, open_p, "(", ")")
        if close_p < 0:
            continue
        k = close_p + 1
        open_b = -1
        while k < n and k < close_p + 900:
            ch = clean[k]
            if ch == ";":
                break
            if ch == "{":
                open_b = k
                break
            if ch == "(":
                e = match_pair(clean, k, "(", ")")
                if e < 0:
                    break
                k = e + 1
                continue
            if ch == "}":
                break
            if clean.startswith("<<<", k):
                break
            k += 1
        if open_b >= 0:
            close_b = match_pair(clean, open_b, "{", "}")
            if close_b > open_b:
                res.append((pos, clean[pos:close_b + 1]))
    return res


def extract_template_def(clean: str, name: str) -> Optional[str]:
    defs = find_defs(clean, name)
    if not defs:
        return None
    pos, body = defs[0]
    pre = clean.rfind("template", 0, pos)
    if pre < 0:
        return None
    return clean[pre:pos] + body


def extract_line_fn(clean: str, name: str) -> Optional[str]:
    defs = find_defs(clean, name)
    if not defs:
        return None
    pos, body = defs[0]
    start = clean.rfind("\n", 0, pos) + 1
    return clean[start:pos + len(body)]


# =============================================================================
# R1 static audit
# =============================================================================

def audit_source(src: str) -> List[str]:
    errs: List[str] = []
    clean = strip_comments(src)
    add = errs.append

    # --- 1. musa_fold_sum128_lane stays intact ---
    helper = extract_line_fn(clean, HELPER_NAME)
    if helper is None:
        add("R1_HELPER_MISSING")
    else:
        norm = re.sub(r"\s+", "", helper)
        expected_tree = (
            "return((squares[lane]+squares[lane+16])+"
            "(squares[lane+32]+squares[lane+48]))+"
            "((squares[lane+64]+squares[lane+80])+"
            "(squares[lane+96]+squares[lane+112]));"
        )
        if expected_tree not in norm:
            add("R1_HELPER_MISSING")

    # --- 2. block_sum_128 MUSA branch ---
    bs_defs = find_defs(clean, BLOCK_SUM_NAME)
    if not bs_defs:
        add("R1_BLOCK_SUM_MISSING")
        bs_fn = ""
        musa = ""
    else:
        bs_fn = bs_defs[0][1]
        m_if = re.search(r"#if\s+defined\s*\(\s*__MUSA_BUILD__\s*\)", bs_fn)
        if not m_if:
            add("R1_BLOCK_SUM_MUSA_MISSING")
            musa = ""
        else:
            rest = bs_fn[m_if.end():]
            m_end = re.search(r"^\s*#(?:else|endif)\b", rest, flags=re.M)
            musa = rest[:m_end.start()] if m_end else rest

    if musa:
        if re.search(r"\b__syncthreads\s*\(\s*\)", musa) is None:
            add("R1_BLOCK_SUM_SYNC_COUNT_BAD")
        if len(re.findall(r"\b__syncthreads\s*\(\s*\)", musa)) != 3:
            add("R1_BLOCK_SUM_SYNC_COUNT_BAD")

        if re.search(r"__shfl\w*\s*\(|__ballot_sync|__all_sync|__any_sync|"
                     r"\batomic(?:Add|Max|Min|CAS|Exch|Sub|And|Or|Xor)\s*\(", musa):
            add("R1_BLOCK_SUM_SHFL_ATOMIC_FORBIDDEN")

        if not re.search(
                r"__shared__\s+float\s+s_sum\s*\[\s*kHeadDim\s*\+\s*1\s*\]\s*;", musa):
            add("R1_BLOCK_SUM_SMEM_MISSING")

        # tid < 16 four-load split + fence
        m16 = re.search(r"if\s*\(\s*tid\s*<\s*16\s*\)", musa)
        if m16 is None:
            add("R1_TID16_SPLIT_MISSING")
            add("R1_TID16_FENCE_MISSING")
        else:
            lb = musa.find("{", m16.end())
            rb = match_pair(musa, lb, "{", "}") if lb >= 0 else -1
            b16 = musa[lb:rb + 1] if rb > lb else ""
            if not re.search(r'asm\s+volatile\s*\(\s*""\s*:::\s*"memory"\s*\)', b16):
                add("R1_TID16_FENCE_MISSING")
            for off in (16, 32, 48, 64, 80, 96, 112):
                if not re.search(r"\b" + str(off) + r"\b", b16):
                    add("R1_TID16_SPLIT_MISSING")
                    break

        # tid == 0 q0/q1/q2/q3 split + >=3 fences + explicit 16-term tree
        m0 = re.search(r"if\s*\(\s*tid\s*==\s*0\s*\)", musa)
        if m0 is None:
            add("R1_TID0_TREE_MISSING")
            add("R1_TID0_FENCE_SHORT")
        else:
            lb = musa.find("{", m0.end())
            rb = match_pair(musa, lb, "{", "}") if lb >= 0 else -1
            b0 = musa[lb:rb + 1] if rb > lb else ""
            if len(re.findall(r'asm\s+volatile\s*\(\s*""\s*:::\s*"memory"\s*\)', b0)) < 3:
                add("R1_TID0_FENCE_SHORT")
            missing_idx = False
            for idx in range(16):
                if not re.search(r"\bs_sum\s*\[\s*" + str(idx) + r"\s*\]", b0):
                    missing_idx = True
                    break
            if missing_idx or not re.search(r"\bs_sum\s*\[\s*kHeadDim\s*\]\s*=", b0):
                add("R1_TID0_TREE_MISSING")

    # --- 3. leap_q4_conv_norm_gates_seq_body ---
    body_defs = find_defs(clean, BODY_NAME)
    if not body_defs:
        add("R1_BODY_MISSING")
    else:
        body = body_defs[0][1]
        if not re.search(r"#pragma\s+unroll\s+1\b", body):
            add("R1_BODY_UNROLL1_MISSING")

        # loop span
        lm = re.search(
            r"for\s*\(\s*int\s+r\s*=\s*0\s*;\s*r\s*<\s*cnt\s*;\s*\+\+r\s*\)\s*\{", body)
        if lm is None:
            add("R1_BODY_LOOP_MISSING")
            loop_start, loop_end = -1, -1
        else:
            lb = body.find("{", lm.start())
            rb = match_pair(body, lb, "{", "}")
            loop_start, loop_end = lb, rb

        w4_pat = (
            r"const\s+float4\s+w4\s*=\s*reinterpret_cast\s*<\s*const\s+float4\s*\*\s*>\s*"
            r"\(\s*conv_w\s*\)\s*\[\s*c\s*\]\s*;")
        w4_matches = list(re.finditer(w4_pat, body))
        if not w4_matches:
            add("R1_BODY_FLOAT4_W4_MISSING")
        else:
            pos = w4_matches[0].start()
            if len(w4_matches) != 1 or loop_start < 0 or not (loop_start <= pos <= loop_end):
                add("R1_BODY_W4_OUTSIDE_LOOP")

        for var in ("conv_dim", "d_inner", "qg_stride"):
            if not re.search(r"\buint32_t\s+" + var + r"\b", body):
                add("R1_BODY_UINT32_INDEX_MISSING")
                break
            if re.search(r"\b(?:std::)?size_t\s+" + var + r"\b", body):
                add("R1_BODY_UINT32_INDEX_MISSING")
                break

        n_bs = len(re.findall(r"\bblock_sum_128\s*\(", body))
        if n_bs != 1:
            add("R1_BODY_BLOCK_SUM_COUNT_NOT_1")

        if "rsqrtf_fast" not in body:
            add("R1_BODY_RSQRT_MISSING")
        if "0.08838834764831845f" not in body or "kInvSqrtHeadDim" not in body:
            add("R1_BODY_KINVSQRT_MISSING")
        if not re.search(r"r\s*==\s*0\s*&&\s*snap_seq", body):
            add("R1_BODY_SNAP_GUARD_MISSING")
        if "leap_gdn_gate_from" not in body:
            add("R1_BODY_V_GATE_MISSING")
        if re.search(r"__shfl\w*\s*\(|__ballot_sync|"
                     r"\batomic(?:Add|Max|Min|CAS|Exch|Sub|And|Or|Xor)\s*\(", body):
            add("R1_BODY_SHFL_ATOMIC_FORBIDDEN")

    return errs


# =============================================================================
# C++20 128-fiber cooperative ucontext UBSan oracle
# =============================================================================

CPP_PREFIX = r"""
#define _GNU_SOURCE 1
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <ucontext.h>
#include <vector>

#define __MUSA_BUILD__ 1
#define __device__
#define __forceinline__
#define __restrict__
#define __shared__ static
#define __global__
#define __launch_bounds__(...)

static constexpr int kHeadDim = 128;

struct alignas(16) float4 {
    float x, y, z, w;
};
struct Dim2 { int x; int y; };
static Dim2 blockIdx{0, 0};
struct Dim1 { int x; };
static Dim1 threadIdx{0};

namespace herd { namespace musa_math {
static inline float rsqrtf_fast(float x) { return 1.0f / std::sqrt(x); }
static inline float expf_fast(float x) { return std::exp(x); }
static inline float softplusf_fast(float x) { return (x > 20.0f) ? x : std::log1p(std::exp(x)); }
static inline float sigmoidf_fast(float x) { return 1.0f / (1.0f + std::exp(-x)); }
} }

static inline float dev_sigmoid(float x) { return herd::musa_math::sigmoidf_fast(x); }

static inline void leap_gdn_gate_from(float* alpha_out, float* beta_out,
                                      const float* alpha_in, const float* beta_in,
                                      const float* dt, const float* a,
                                      int h, std::size_t dst_at, std::size_t src_at) {
    const float g = alpha_in[src_at] + dt[h];
    alpha_out[dst_at] = herd::musa_math::expf_fast(herd::musa_math::softplusf_fast(g) * a[h]);
    beta_out[dst_at] = dev_sigmoid(beta_in[src_at]);
}

struct PackedHeadHdr { unsigned magic; int pad0; unsigned pad1; };
struct PackedHead { PackedHeadHdr hdr; float smooth[8][kHeadDim]; float group_scale[8][8]; };
static constexpr unsigned kPackMagic = 0x5a5a1234u;
static constexpr int kPackedHeadFloats = 4;
static constexpr int kGroupsPerRow = 8;
static inline bool zero_slot(const float*) { return false; }
static inline std::uint16_t dev_bits_half(float) { return 0; }

static constexpr int kFiberThreads = 128;
static ucontext_t g_sched_ctx;
static ucontext_t g_fiber_ctx[kFiberThreads];
static char g_fiber_stacks[kFiberThreads][65536];
static bool g_fiber_finished[kFiberThreads];
static bool g_fiber_waiting[kFiberThreads];
static int g_fiber_waiting_count = 0;
static std::function<void()> g_block_fn;

static inline void my_syncthreads() {
    const int tid = threadIdx.x;
    g_fiber_waiting[tid] = true;
    ++g_fiber_waiting_count;
    swapcontext(&g_fiber_ctx[tid], &g_sched_ctx);
}

static void fiber_entry() {
    g_block_fn();
    g_fiber_finished[threadIdx.x] = true;
}

static void run_block(int gx, int gy, const std::function<void()>& fn) {
    blockIdx.x = gx;
    blockIdx.y = gy;
    g_block_fn = fn;
    for (int i = 0; i < kFiberThreads; ++i) {
        g_fiber_finished[i] = false;
        g_fiber_waiting[i] = false;
        getcontext(&g_fiber_ctx[i]);
        g_fiber_ctx[i].uc_stack.ss_sp = g_fiber_stacks[i];
        g_fiber_ctx[i].uc_stack.ss_size = sizeof(g_fiber_stacks[i]);
        g_fiber_ctx[i].uc_link = &g_sched_ctx;
        makecontext(&g_fiber_ctx[i], (void(*)())fiber_entry, 0);
    }
    g_fiber_waiting_count = 0;
    int finished = 0;
    while (finished < kFiberThreads) {
        for (int i = 0; i < kFiberThreads; ++i) {
            if (g_fiber_finished[i] || g_fiber_waiting[i]) continue;
            threadIdx.x = i;
            swapcontext(&g_sched_ctx, &g_fiber_ctx[i]);
            if (g_fiber_finished[i]) ++finished;
        }
        if (finished < kFiberThreads) {
            if (g_fiber_waiting_count != kFiberThreads - finished) {
                std::fprintf(stderr, "FIBER_DEADLOCK waiting=%d finished=%d\n",
                             g_fiber_waiting_count, finished);
                std::abort();
            }
            g_fiber_waiting_count = 0;
            for (int i = 0; i < kFiberThreads; ++i) {
                if (!g_fiber_finished[i]) g_fiber_waiting[i] = false;
            }
        }
    }
}

#define __syncthreads() my_syncthreads()
"""

OLD_REF_BODY = r"""
// Independent sequential pre-X31 reference implementation (not using live block_sum_128).
struct ConvBufs {
    std::vector<float> qkv_gate, beta_alpha, conv_w, dt, a;
    std::vector<float> past, snap, qkv_tmp, alpha_tmp, beta_tmp;
};

template <bool SKIP>
static void old_ref_conv_body_seq(ConvBufs& b, int rows, bool use_snap) {
    const int n_head = 32, k_heads = 16;
    const float eps = 1e-5f;
    const int conv_heads = 2 * k_heads + n_head; // 64
    const int conv_dim = conv_heads * kHeadDim;  // 8192
    const int qg_stride = conv_dim + n_head * kHeadDim; // 12288
    for (int g = 0; g < conv_heads; ++g) {
        const int base_c = g * kHeadDim;
        float s0[kHeadDim], s1[kHeadDim], s2[kHeadDim];
        for (int tid = 0; tid < kHeadDim; ++tid) {
            const int c = base_c + tid;
            s0[tid] = b.past[3 * c + 0];
            s1[tid] = b.past[3 * c + 1];
            s2[tid] = b.past[3 * c + 2];
        }
        for (int r = 0; r < rows; ++r) {
            const std::size_t row = std::size_t(14 + r);
            float act[kHeadDim];
            for (int tid = 0; tid < kHeadDim; ++tid) {
                const int c = base_c + tid;
                const float4 w4 = reinterpret_cast<const float4*>(b.conv_w.data())[c];
                const float x = b.qkv_gate[row * qg_stride + c];
                const float y = s0[tid] * w4.x + s1[tid] * w4.y + s2[tid] * w4.z + x * w4.w;
                act[tid] = y * dev_sigmoid(y);
                s0[tid] = s1[tid];
                s1[tid] = s2[tid];
                s2[tid] = x;
                if (r == 0 && use_snap) {
                    float* ps = b.snap.data() + 3 * c;
                    ps[0] = s0[tid];
                    ps[1] = s1[tid];
                    ps[2] = s2[tid];
                }
            }
            if (g < 2 * k_heads) {
                if constexpr (SKIP) {
                    for (int tid = 0; tid < kHeadDim; ++tid)
                        b.qkv_tmp[row * conv_dim + base_c + tid] = act[tid];
                } else {
                    float sqv[kHeadDim];
                    for (int tid = 0; tid < kHeadDim; ++tid) sqv[tid] = act[tid] * act[tid];
                    for (int tid = 0; tid < 16; ++tid) {
                        sqv[tid] = ((sqv[tid] + sqv[tid + 16]) + (sqv[tid + 32] + sqv[tid + 48])) +
                                   ((sqv[tid + 64] + sqv[tid + 80]) + (sqv[tid + 96] + sqv[tid + 112]));
                    }
                    const float s0q = ((sqv[0] + sqv[1]) + (sqv[2] + sqv[3])) +
                                      ((sqv[4] + sqv[5]) + (sqv[6] + sqv[7]));
                    const float s1q = ((sqv[8] + sqv[9]) + (sqv[10] + sqv[11])) +
                                      ((sqv[12] + sqv[13]) + (sqv[14] + sqv[15]));
                    const float sq = s0q + s1q;
                    for (int tid = 0; tid < kHeadDim; ++tid) {
                        const int c = base_c + tid;
                        float out_v = act[tid] * herd::musa_math::rsqrtf_fast(sq + eps);
                        if (g < k_heads) out_v *= 0.08838834764831845f;
                        b.qkv_tmp[row * conv_dim + c] = out_v;
                    }
                }
            } else {
                for (int tid = 0; tid < kHeadDim; ++tid)
                    b.qkv_tmp[row * conv_dim + base_c + tid] = act[tid];
                const int h = g - 2 * k_heads;
                leap_gdn_gate_from(b.alpha_tmp.data(), b.beta_tmp.data(),
                                   b.beta_alpha.data() + n_head, b.beta_alpha.data(),
                                   b.dt.data(), b.a.data(), h,
                                   row * n_head + h, row * (2 * std::size_t(n_head)) + h);
            }
        }
        for (int tid = 0; tid < kHeadDim; ++tid) {
            const int c = base_c + tid;
            b.past[3 * c + 0] = s0[tid];
            b.past[3 * c + 1] = s1[tid];
            b.past[3 * c + 2] = s2[tid];
        }
    }
}
"""

CPP_MAIN = r"""
static float ref_block_sum_128(const std::vector<float>& v) {
    float s[128];
    for (int i = 0; i < 128; ++i) s[i] = v[i];
    for (int tid = 0; tid < 16; ++tid) {
        s[tid] = ((s[tid] + s[tid + 16]) + (s[tid + 32] + s[tid + 48])) +
                 ((s[tid + 64] + s[tid + 80]) + (s[tid + 96] + s[tid + 112]));
    }
    const float s0 = ((s[0] + s[1]) + (s[2] + s[3])) + ((s[4] + s[5]) + (s[6] + s[7]));
    const float s1 = ((s[8] + s[9]) + (s[10] + s[11])) + ((s[12] + s[13]) + (s[14] + s[15]));
    return s0 + s1;
}

static int run_r2_block_sum_oracle() {
    std::vector<std::vector<float>> cases;
    const char* names[14] = {
        "zeros", "ones", "uniform_1_128", "subnormal_alternating",
        "powers_of_two", "huge_small_alternating", "random_squares",
        "random_signed", "dominant_idx0", "dominant_idx127",
        "cancellation_pattern", "all_negative", "bit_pattern_finite",
        "near_overflow",
    };
    auto push = [&](std::vector<float> v) { cases.push_back(std::move(v)); };
    {
        std::vector<float> v(128, 0.0f); push(v);
    }
    {
        std::vector<float> v(128, 1.0f); push(v);
    }
    {
        std::vector<float> v(128, 1.0f / 128.0f); push(v);
    }
    {
        std::vector<float> v(128);
        for (int i = 0; i < 128; ++i) v[i] = (i & 1) ? -1e-40f : 1e-40f;
        push(v);
    }
    {
        std::vector<float> v(128);
        for (int i = 0; i < 128; ++i) v[i] = std::ldexp(1.0f, (i % 20) - 10);
        push(v);
    }
    {
        std::vector<float> v(128);
        for (int i = 0; i < 128; ++i) {
            const float u = float(int32_t((i * 2654435761u) & 0x7fffffffu)) / 2147483648.0f;
            v[i] = (i & 1) ? (u * 1e6f) : -(u * 1e-3f);
        }
        push(v);
    }
    {
        uint32_t seed = 0x12345678u;
        std::vector<float> v(128);
        for (int i = 0; i < 128; ++i) {
            seed ^= seed << 13; seed ^= seed >> 17; seed ^= seed << 5;
            const float u = float(int32_t(seed)) / 2147483648.0f;
            v[i] = u * u * 4.0f;
        }
        push(v);
    }
    {
        uint32_t seed = 0x87654321u;
        std::vector<float> v(128);
        for (int i = 0; i < 128; ++i) {
            seed ^= seed << 13; seed ^= seed >> 17; seed ^= seed << 5;
            v[i] = float(int32_t(seed)) / 2147483648.0f * 2.5f;
        }
        push(v);
    }
    {
        std::vector<float> v(128, 1.0f); v[0] = 1e7f; push(v);
    }
    {
        std::vector<float> v(128, 1.0f); v[127] = 1e7f; push(v);
    }
    {
        std::vector<float> v(128);
        for (int i = 0; i < 128; ++i) {
            if ((i % 4) == 0) v[i] = 1e6f;
            else if ((i % 4) == 1) v[i] = -1e6f;
            else v[i] = 1e-3f;
        }
        push(v);
    }
    {
        std::vector<float> v(128);
        for (int i = 0; i < 128; ++i) v[i] = -(float(i) * 0.37f + 0.01f);
        push(v);
    }
    {
        std::vector<float> v(128);
        for (int i = 0; i < 128; ++i) {
            const uint32_t bits = 0x3f000000u + uint32_t((i * 0x01010101u) & 0x007fffffu);
            float f;
            std::memcpy(&f, &bits, sizeof(float));
            v[i] = (i & 1) ? -f : f;
        }
        push(v);
    }
    {
        std::vector<float> v(128);
        for (int i = 0; i < 128; ++i) v[i] = (i & 1) ? 1e18f : 1.0f;
        push(v);
    }
    if (cases.size() != 14) {
        std::printf("X31D_INTERNAL_CASE_COUNT_BAD %zu\n", cases.size());
        return 1;
    }

    int checked = 0;
    for (size_t ci = 0; ci < cases.size(); ++ci) {
        const auto& v = cases[ci];
        std::vector<float> got(128, 0.0f);
        run_block(0, 0, [&] {
            const int tid = threadIdx.x;
            got[tid] = block_sum_128(v[tid], nullptr);
        });
        const float ref = ref_block_sum_128(v);
        for (int tid = 0; tid < 128; ++tid) {
            if (std::memcmp(&got[tid], &ref, sizeof(float)) != 0) {
                std::printf("X31D_BLOCKSUM_MISMATCH case=%zu name=%s tid=%d got=%.9g ref=%.9g\n",
                            ci, names[ci], tid, double(got[tid]), double(ref));
                return 1;
            }
        }
        ++checked;
    }

    // Consecutive double call in the same block (WAR/RAW barrier correctness).
    {
        std::vector<float> v1(128), v2(128);
        for (int i = 0; i < 128; ++i) {
            v1[i] = float((i * 37) % 101) * 0.125f;
            v2[i] = -float((i * 53) % 97) * 0.25f;
        }
        std::vector<float> got1(128, 0.0f), got2(128, 0.0f);
        run_block(0, 0, [&] {
            const int tid = threadIdx.x;
            got1[tid] = block_sum_128(v1[tid], nullptr);
            got2[tid] = block_sum_128(v2[tid], nullptr);
        });
        const float r1 = ref_block_sum_128(v1);
        const float r2 = ref_block_sum_128(v2);
        for (int tid = 0; tid < 128; ++tid) {
            if (std::memcmp(&got1[tid], &r1, sizeof(float)) != 0 ||
                std::memcmp(&got2[tid], &r2, sizeof(float)) != 0) {
                std::printf("X31D_BLOCKSUM_DOUBLE_CALL_MISMATCH tid=%d\n", tid);
                return 1;
            }
        }
    }

    std::printf("X31D_BLOCKSUM_OK cases=%d double_call=1\n", checked);
    return 0;
}

struct ConvCase {
    const char* name;
    int rows;
    bool skip;
    bool snap;
    int regime;
};

static inline float next_u(uint32_t& seed) {
    seed ^= seed << 13;
    seed ^= seed >> 17;
    seed ^= seed << 5;
    return float(int32_t(seed)) / 2147483648.0f;
}

static inline float gen_regime_value(uint32_t& seed, int regime) {
    const uint32_t r = seed;
    seed ^= seed << 13;
    seed ^= seed >> 17;
    seed ^= seed << 5;
    const float u = float(int32_t(r)) / 2147483648.0f;
    switch (regime) {
        case 0: return 0.0f;
        case 1: return u * 1e-18f;
        case 2: return u * 2.0f;
        case 3: {
            const uint32_t sel = r % 4u;
            if (sel == 0) return u * 1e4f;
            if (sel == 1) return u * 1e-4f;
            if (sel == 2) return u * 100.0f;
            return -u * 5e3f;
        }
        default: return -std::fabs(u) - 0.01f;
    }
}

static void fill_conv_buffers(ConvBufs& b, const ConvCase& cs, uint32_t seed) {
    const int n_head = 32, k_heads = 16;
    const int conv_heads = 2 * k_heads + n_head; // 64
    const int conv_dim = conv_heads * kHeadDim;  // 8192
    const int qg_stride = conv_dim + n_head * kHeadDim; // 12288
    const int total_rows = 16; // first=14, max cnt=2
    b.qkv_gate.resize(size_t(total_rows) * qg_stride);
    for (auto& x : b.qkv_gate) x = gen_regime_value(seed, cs.regime);
    b.beta_alpha.resize(size_t(total_rows) * 2 * n_head);
    for (auto& x : b.beta_alpha) x = gen_regime_value(seed, cs.regime);
    b.conv_w.resize(size_t(conv_dim) * 4);
    for (auto& x : b.conv_w) {
        if (cs.regime == 0) x = 0.0f;
        else if (cs.regime == 1) x = 1.0f;
        else x = 0.25f + 1.5f * next_u(seed);
    }
    b.dt.resize(n_head);
    b.a.resize(n_head);
    for (int h = 0; h < n_head; ++h) {
        b.dt[h] = gen_regime_value(seed, cs.regime);
        b.a[h] = gen_regime_value(seed, cs.regime) * 0.5f;
    }
    b.past.resize(size_t(conv_dim) * 3);
    for (auto& x : b.past) x = gen_regime_value(seed, cs.regime);
    b.snap.assign(size_t(conv_dim) * 3, -3.25f);
    b.qkv_tmp.assign(size_t(total_rows) * conv_dim, -7.0f);
    b.alpha_tmp.assign(size_t(total_rows) * n_head, -7.0f);
    b.beta_tmp.assign(size_t(total_rows) * n_head, -7.0f);
}

template <bool SKIP>
static void run_live_body(ConvBufs& b, int rows, bool use_snap) {
    const int n_head = 32, k_heads = 16;
    const float eps = 1e-5f;
    const int conv_heads = 2 * k_heads + n_head;
    for (int g = 0; g < conv_heads; ++g) {
        run_block(g, 0, [&] {
            float* snap_p = use_snap ? b.snap.data() : nullptr;
            leap_q4_conv_norm_gates_seq_body<false, SKIP>(
                b.qkv_gate.data(), b.beta_alpha.data(), b.conv_w.data(),
                b.past.data(), snap_p, nullptr,
                14, rows,
                b.qkv_tmp.data(), b.alpha_tmp.data(), b.beta_tmp.data(),
                b.dt.data(), b.a.data(), n_head, k_heads, eps, 0);
        });
    }
}

static int run_r2_conv_oracle() {
    const ConvCase cases[] = {
        {"x31d_r2_norm_snap", 2, false, true, 2},
        {"x31d_r2_norm_nosnap", 2, false, false, 2},
        {"x31d_r1_norm_snap", 1, false, true, 2},
        {"x31d_r1_skip_nosnap", 1, true, false, 2},
        {"x31d_r2_norm_snap_huge", 2, false, true, 3},
        {"x31d_r2_skip_snap_tiny", 2, true, true, 1},
    };
    const int n_head = 32;
    const int conv_dim = 64 * kHeadDim;
    int checked = 0;
    uint32_t seed = 0x51D00001u;
    for (const auto& cs : cases) {
        ConvBufs nb, ob;
        fill_conv_buffers(nb, cs, seed);
        seed = seed * 1664525u + 1013904223u + uint32_t(cs.regime * 97 + cs.rows * 13);
        ob = nb;
        if (cs.skip) {
            if (cs.snap) {
                run_live_body<true>(nb, cs.rows, true);
                old_ref_conv_body_seq<true>(ob, cs.rows, true);
            } else {
                run_live_body<true>(nb, cs.rows, false);
                old_ref_conv_body_seq<true>(ob, cs.rows, false);
            }
        } else {
            if (cs.snap) {
                run_live_body<false>(nb, cs.rows, true);
                old_ref_conv_body_seq<false>(ob, cs.rows, true);
            } else {
                run_live_body<false>(nb, cs.rows, false);
                old_ref_conv_body_seq<false>(ob, cs.rows, false);
            }
        }
        auto check_vec = [&](const char* tag, const std::vector<float>& a,
                             const std::vector<float>& b) -> bool {
            if (a.size() != b.size() ||
                std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) != 0) {
                std::printf("X31D_CONV_MISMATCH case=%s field=%s\n", cs.name, tag);
                return false;
            }
            return true;
        };
        if (!check_vec("past", nb.past, ob.past) ||
            !check_vec("snap", nb.snap, ob.snap) ||
            !check_vec("qkv_tmp", nb.qkv_tmp, ob.qkv_tmp) ||
            !check_vec("alpha", nb.alpha_tmp, ob.alpha_tmp) ||
            !check_vec("beta", nb.beta_tmp, ob.beta_tmp)) {
            return 1;
        }
        if (!cs.snap) {
            for (float v : nb.snap) {
                if (v != -3.25f) {
                    std::printf("X31D_CONV_NOSNAP_MODIFIED case=%s\n", cs.name);
                    return 1;
                }
            }
        }
        // Rows outside [14, 14+rows) must not be touched by qkv_tmp writes.
        for (int r = 0; r < 14; ++r) {
            const float* p = nb.qkv_tmp.data() + size_t(r) * conv_dim;
            for (int c = 0; c < conv_dim; ++c) {
                if (p[c] != -7.0f) {
                    std::printf("X31D_CONV_OUTSIDE_ROW_MODIFIED case=%s row=%d col=%d\n",
                                cs.name, r, c);
                    return 1;
                }
            }
        }
        for (int r = 14; r < 14 + cs.rows; ++r) {
            const float* p = nb.qkv_tmp.data() + size_t(r) * conv_dim;
            for (int c = 0; c < conv_dim; ++c) {
                if (!std::isfinite(p[c])) {
                    std::printf("X31D_CONV_NONFINITE case=%s row=%d col=%d\n",
                                cs.name, r, c);
                    return 1;
                }
            }
        }
        // alpha/beta rows outside [14,14+rows) untouched.
        for (int r = 0; r < 16; ++r) {
            if (r >= 14 && r < 14 + cs.rows) continue;
            for (int h = 0; h < n_head; ++h) {
                const size_t idx = size_t(r) * n_head + h;
                if (nb.alpha_tmp[idx] != -7.0f || nb.beta_tmp[idx] != -7.0f) {
                    std::printf("X31D_CONV_GATE_OUTSIDE_ROW_MODIFIED case=%s row=%d h=%d\n",
                                cs.name, r, h);
                    return 1;
                }
            }
        }
        ++checked;
    }
    std::printf("X31D_CONV_OK cases=%d\n", checked);
    return 0;
}

int main() {
    if (run_r2_block_sum_oracle() != 0) return 1;
    if (run_r2_conv_oracle() != 0) return 1;
    return 0;
}
"""


def build_oracle_cpp(clean_src: str) -> str:
    helper = extract_line_fn(clean_src, HELPER_NAME)
    if not helper:
        raise AssertionError(f"missing {HELPER_NAME} definition in gdn_leap.hip")
    bsum = extract_line_fn(clean_src, BLOCK_SUM_NAME)
    if not bsum:
        raise AssertionError(f"missing {BLOCK_SUM_NAME} definition in gdn_leap.hip")
    body = extract_template_def(clean_src, BODY_NAME)
    if not body:
        raise AssertionError(f"missing {BODY_NAME} definition in gdn_leap.hip")
    return (
        CPP_PREFIX + "\n// === REAL extracted helper ===\n" + helper +
        "\n// === REAL extracted block_sum_128 ===\n" + bsum +
        "\n// === REAL extracted conv body ===\n" + body +
        "\n" + OLD_REF_BODY + "\n" + CPP_MAIN
    )


def compile_and_run_cpp(src: str, tag: str) -> Tuple[Optional[int], str, str]:
    with tempfile.TemporaryDirectory(prefix="herd_x31d_qa_") as td:
        d = Path(td)
        cpp = d / f"{tag}.cpp"
        exe = d / f"{tag}.bin"
        cpp.write_text(src)
        comp = subprocess.run(
            ["g++", "-std=c++20", "-O2", "-ffp-contract=off", "-fsanitize=undefined",
             "-fno-sanitize-recover=all", "-o", str(exe), str(cpp)],
            capture_output=True, text=True, timeout=120,
        )
        if comp.returncode != 0:
            return None, comp.stdout, comp.stderr
        run = subprocess.run([str(exe)], capture_output=True, text=True, timeout=240)
        return run.returncode, run.stdout, run.stderr


# =============================================================================
# Mutation helpers
# =============================================================================

def fn_span(clean: str, name: str) -> Tuple[int, int]:
    defs = find_defs(clean, name)
    if not defs:
        raise AssertionError(f"function {name} not found")
    start, text = defs[0]
    return start, start + len(text)


def mutate_fn(clean: str, name: str, pattern: str, repl: str, flags: int = 0,
              count: int = 1) -> str:
    s, e = fn_span(clean, name)
    seg = clean[s:e]
    new_seg, n = re.subn(pattern, repl, seg, count=count, flags=flags)
    if n < 1 or (count > 0 and n != count):
        raise AssertionError(f"mutate_fn({name}) pattern not matched: {pattern} (n={n})")
    return clean[:s] + new_seg + clean[e:]


def musa_branch_span(clean: str) -> Tuple[int, int]:
    s, e = fn_span(clean, BLOCK_SUM_NAME)
    seg = clean[s:e]
    m = re.search(r"#if\s+defined\s*\(\s*__MUSA_BUILD__\s*\)", seg)
    if not m:
        raise AssertionError("musa branch missing")
    rest = seg[m.end():]
    mm = re.search(r"^\s*#(?:else|endif)\b", rest, flags=re.M)
    end_rel = m.end() + (mm.start() if mm else len(rest))
    return s + m.end(), s + end_rel


def sub_span(seg: str, pattern: str, repl: str, flags: int = 0, count: int = 1) -> str:
    out, n = re.subn(pattern, repl, seg, count=count, flags=flags)
    if n < 1 or (count > 0 and n != count):
        raise AssertionError(f"sub_span pattern not matched: {pattern} (n={n})")
    return out


def tid_span(clean: str, cond: str) -> Tuple[int, int]:
    s, e = musa_branch_span(clean)
    seg = clean[s:e]
    m = re.search(r"if\s*\(\s*" + cond + r"\s*\)", seg)
    if not m:
        raise AssertionError(f"tid condition missing: {cond}")
    lb = seg.find("{", m.end())
    rb = match_pair(seg, lb, "{", "}")
    if rb < 0:
        raise AssertionError("tid block unclosed")
    return s + lb, s + rb + 1


def build_mutants(base: str) -> List[Tuple[str, str, str]]:
    muts: List[Tuple[str, str, str]] = []

    def add(name: str, expected: str, fn) -> None:
        muts.append((name, expected, fn(base)))

    # Helper mutants
    def m_helper_gone(s: str) -> str:
        seg = extract_line_fn(s, HELPER_NAME)
        if not seg:
            raise AssertionError("helper missing")
        pos = s.find(seg)
        return s[:pos] + seg.replace("musa_fold_sum128_lane", "musa_fold_sum128_lane_broken", 1) + s[pos + len(seg):]
    add("M01_HELPER_GONE", "R1_HELPER_MISSING", m_helper_gone)

    add("M02_HELPER_TREE_WRONG", "R1_HELPER_MISSING",
        lambda s: mutate_fn(s, HELPER_NAME, r"\(squares\[lane \+ 32\] \+ squares\[lane \+ 48\]\)",
                            "(squares[lane + 32] + squares[lane + 64])"))

    # block_sum_128 MUSA-branch mutants
    def m_bs_inject(code_line: str) -> callable:
        def fn(s: str) -> str:
            a, b = musa_branch_span(s)
            seg = s[a:b]
            seg = sub_span(seg, r"s_sum\[tid\]\s*=\s*v\s*;",
                           "s_sum[tid] = v; " + code_line + ";")
            return s[:a] + seg + s[b:]
        return fn

    add("M03_BLOCK_SUM_SHFL_INJECT", "R1_BLOCK_SUM_SHFL_ATOMIC_FORBIDDEN",
        m_bs_inject("(void)__shfl_xor_sync(0xffffffffu, v, 1)"))
    add("M04_BLOCK_SUM_ATOMIC_INJECT", "R1_BLOCK_SUM_SHFL_ATOMIC_FORBIDDEN",
        m_bs_inject("atomicAdd(reinterpret_cast<int*>(part), 1)"))
    add("M05_BLOCK_SUM_BALLOT_INJECT", "R1_BLOCK_SUM_SHFL_ATOMIC_FORBIDDEN",
        m_bs_inject("(void)__ballot_sync(0xffffffffu, v == 0.0f)"))

    def m_bs_smem(s: str) -> str:
        a, b = musa_branch_span(s)
        seg = sub_span(s[a:b], r"__shared__\s+float\s+s_sum\s*\[\s*kHeadDim\s*\+\s*1\s*\]\s*;",
                       "__shared__ float s_sum[kHeadDim];")
        return s[:a] + seg + s[b:]
    add("M06_BLOCK_SUM_SMEM_WRONG", "R1_BLOCK_SUM_SMEM_MISSING", m_bs_smem)

    def m_bs_sync_remove(s: str) -> str:
        a, b = musa_branch_span(s)
        seg = sub_span(s[a:b], r"__syncthreads\s*\(\s*\)\s*;", "", count=1)
        return s[:a] + seg + s[b:]
    add("M07_BLOCK_SUM_SYNC_REMOVED", "R1_BLOCK_SUM_SYNC_COUNT_BAD", m_bs_sync_remove)

    def m_bs_sync_add(s: str) -> str:
        a, b = musa_branch_span(s)
        seg = s[a:b]
        # insert an extra syncthreads before return
        seg = sub_span(seg, r"(return\s+s_sum\s*\[\s*kHeadDim\s*\]\s*;)",
                       "__syncthreads(); \\1", flags=0)
        return s[:a] + seg + s[b:]
    add("M08_BLOCK_SUM_SYNC_ADDED", "R1_BLOCK_SUM_SYNC_COUNT_BAD", m_bs_sync_add)

    def m_tid16_fence_gone(s: str) -> str:
        a, b = tid_span(s, r"tid\s*<\s*16")
        seg = s[a:b]
        seg = sub_span(seg, r'asm\s+volatile\s*\(\s*""\s*:::\s*"memory"\s*\)\s*;', "")
        return s[:a] + seg + s[b:]
    add("M09_TID16_FENCE_REMOVED", "R1_TID16_FENCE_MISSING", m_tid16_fence_gone)

    def m_tid16_split_gone(s: str) -> str:
        a, b = tid_span(s, r"tid\s*<\s*16")
        return s[:a] + "{ s_sum[tid] = musa_fold_sum128_lane(s_sum, tid); }" + s[b:]
    add("M10_TID16_SPLIT_REPLACED_BY_HELPER", "R1_TID16_SPLIT_MISSING", m_tid16_split_gone)

    def m_tid0_all_fences_gone(s: str) -> str:
        a, b = tid_span(s, r"tid\s*==\s*0")
        seg = s[a:b]
        new, _ = re.subn(r'asm\s+volatile\s*\(\s*""\s*:::\s*"memory"\s*\)\s*;', "", seg)
        if new == seg:
            raise AssertionError("no fences in tid==0")
        return s[:a] + new + s[b:]
    add("M11_TID0_ALL_FENCES_REMOVED", "R1_TID0_FENCE_SHORT", m_tid0_all_fences_gone)

    def m_tid0_one_fence_gone(s: str) -> str:
        a, b = tid_span(s, r"tid\s*==\s*0")
        seg = s[a:b]
        seg = sub_span(seg, r'asm\s+volatile\s*\(\s*""\s*:::\s*"memory"\s*\)\s*;', "", count=1)
        return s[:a] + seg + s[b:]
    add("M12_TID0_ONE_FENCE_REMOVED", "R1_TID0_FENCE_SHORT", m_tid0_one_fence_gone)

    def m_tid0_loop(s: str) -> str:
        a, b = tid_span(s, r"tid\s*==\s*0")
        body = ("{ float acc = 0.0f; for (int i = 0; i < 16; ++i) acc += s_sum[i]; "
                "s_sum[kHeadDim] = acc; "
                "asm volatile(\"\" ::: \"memory\"); "
                "asm volatile(\"\" ::: \"memory\"); "
                "asm volatile(\"\" ::: \"memory\"); }")
        return s[:a] + body + s[b:]
    add("M13_TID0_SEQUENTIAL_LOOP", "R1_TID0_TREE_MISSING", m_tid0_loop)

    # conv body mutants
    def m_body_w4_outside(s: str) -> str:
        pat = (r"const\s+float4\s+w4\s*=\s*reinterpret_cast\s*<\s*const\s+float4\s*\*\s*>\s*"
               r"\(\s*conv_w\s*\)\s*\[\s*c\s*\]\s*;")
        seg = s
        # remove w4 from inside loop, then insert before loop
        s2 = mutate_fn(s, BODY_NAME, pat + r"\s*", "")
        s2 = mutate_fn(s2, BODY_NAME, r"(__shared__\s+float\s+part\s*\[\s*4\s*\]\s*;)",
                       "\\1\n    const float4 w4 = reinterpret_cast<const float4*>(conv_w)[c];")
        return s2
    add("M14_BODY_W4_OUTSIDE_LOOP", "R1_BODY_W4_OUTSIDE_LOOP", m_body_w4_outside)

    def m_body_w4_missing(s: str) -> str:
        return mutate_fn(
            s, BODY_NAME,
            r"const\s+float4\s+w4\s*=\s*reinterpret_cast\s*<\s*const\s+float4\s*\*\s*>\s*"
            r"\(\s*conv_w\s*\)\s*\[\s*c\s*\]\s*;",
            "float w4_scalar = conv_w[c];")
    add("M15_BODY_W4_MISSING", "R1_BODY_FLOAT4_W4_MISSING", m_body_w4_missing)

    add("M16_BODY_SIZE_T_QGSTRIDE", "R1_BODY_UINT32_INDEX_MISSING",
        lambda s: mutate_fn(s, BODY_NAME,
                            r"const\s+uint32_t\s+qg_stride\s*=\s*conv_dim\s*\+\s*d_inner\s*;",
                            "const std::size_t qg_stride = conv_dim + d_inner;"))
    add("M17_BODY_SIZE_T_CONVDIM", "R1_BODY_UINT32_INDEX_MISSING",
        lambda s: mutate_fn(s, BODY_NAME,
                            r"const\s+uint32_t\s+conv_dim\s*=\s*static_cast<uint32_t>\(conv_heads\)\s*\*\s*static_cast<uint32_t>\(kHeadDim\)\s*;",
                            "const std::size_t conv_dim = static_cast<uint32_t>(conv_heads) * static_cast<uint32_t>(kHeadDim);"))
    add("M18_BODY_UNROLL_GONE", "R1_BODY_UNROLL1_MISSING",
        lambda s: mutate_fn(s, BODY_NAME, r"#pragma\s+unroll\s+1\b", ""))
    add("M19_BODY_DOUBLE_BLOCK_SUM", "R1_BODY_BLOCK_SUM_COUNT_NOT_1",
        lambda s: mutate_fn(s, BODY_NAME,
                            r"(const\s+float\s+sq\s*=\s*block_sum_128\(act \* act, part\);)",
                            "const float sq_dup = block_sum_128(act * act, part); \\1"))
    add("M20_BODY_BLOCK_SUM_GONE", "R1_BODY_BLOCK_SUM_COUNT_NOT_1",
        lambda s: mutate_fn(s, BODY_NAME, r"\bblock_sum_128\s*\(", "disabled_sum128("))
    add("M21_BODY_RSQRT_GONE", "R1_BODY_RSQRT_MISSING",
        lambda s: mutate_fn(s, BODY_NAME, r"herd::musa_math::rsqrtf_fast",
                            "herd::musa_math::sqrtf_fast"))
    add("M22_BODY_SNAP_GUARD_BROKEN", "R1_BODY_SNAP_GUARD_MISSING",
        lambda s: mutate_fn(s, BODY_NAME, r"r\s*==\s*0\s*&&\s*snap_seq",
                            "r == 1 && snap_seq"))
    add("M23_BODY_V_GATE_GONE", "R1_BODY_V_GATE_MISSING",
        lambda s: mutate_fn(s, BODY_NAME, r"\bleap_gdn_gate_from\b", "bad_gdn_gate_from"))
    add("M24_BODY_SHFL_INJECT", "R1_BODY_SHFL_ATOMIC_FORBIDDEN",
        lambda s: mutate_fn(s, BODY_NAME,
                            r"(const\s+float\s+act\s*=\s*y\s*\*\s*dev_sigmoid\(y\)\s*;)",
                            "\\1 (void)__shfl_xor_sync(0xffffffffu, act, 1);"))
    add("M25_BODY_KINVSQRT_BAD", "R1_BODY_KINVSQRT_MISSING",
        lambda s: mutate_fn(s, BODY_NAME, r"0\.08838834764831845f", "0.0883883f"))
    add("M26_BODY_LOOP_GONE", "R1_BODY_LOOP_MISSING",
        lambda s: mutate_fn(s, BODY_NAME, r"for\s*\(\s*int\s+r\s*=\s*0\s*;\s*r\s*<\s*cnt\s*;\s*\+\+r\s*\)",
                            "if (cnt > 0)"))

    return muts


# =============================================================================
# Tests
# =============================================================================

class TestWaveX31dGdnConvBlockSum(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.raw_src = GDN_HIP.read_text()
        cls.clean_src = strip_comments(cls.raw_src)

    def test_r1_static_contract_audit(self) -> None:
        errs = audit_source(self.raw_src)
        self.assertEqual(errs, [], f"R1 static audit violations: {errs}")

    def test_r2_cpp20_128fiber_0ulp_oracle(self) -> None:
        oracle_src = build_oracle_cpp(self.clean_src)
        rc, out, err = compile_and_run_cpp(oracle_src, "x31d_oracle")
        self.assertIsNotNone(rc, f"Oracle compile failed:\nSTDOUT:\n{out}\nSTDERR:\n{err}")
        self.assertEqual(rc, 0,
                         f"Oracle execution failed rc={rc}\nSTDOUT:\n{out}\nSTDERR:\n{err}")
        self.assertIn("X31D_BLOCKSUM_OK",
                      out, f"Missing block_sum oracle PASS marker:\n{out}\n{err}")
        self.assertIn("X31D_CONV_OK",
                      out, f"Missing conv oracle PASS marker:\n{out}\n{err}")
        self.assertNotIn("MISMATCH", out, out)
        self.assertNotIn("DEADLOCK", err, err)

    def test_r3_adversarial_mutants_killed(self) -> None:
        base_errs = audit_source(self.clean_src)
        self.assertEqual(base_errs, [], f"Base source not clean before mutation: {base_errs}")
        mutants = build_mutants(self.clean_src)
        self.assertGreaterEqual(len(mutants), 18, "Must have >=18 single-fault mutants")
        failed: List[str] = []
        for name, expected_rule, msrc in mutants:
            ids = audit_source(msrc)
            if expected_rule not in ids:
                failed.append(f"{name}: expected {expected_rule}, got {ids}")
        self.assertEqual(failed, [], "Mutants not killed by exact rule ids:\n" + "\n".join(failed))
        print(f"R3 mutants killed: {len(mutants)}/{len(mutants)}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
