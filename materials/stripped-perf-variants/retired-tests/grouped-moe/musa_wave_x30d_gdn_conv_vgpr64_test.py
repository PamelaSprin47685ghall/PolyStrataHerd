#!/usr/bin/env python3
"""Wave X30-D independent adversarial TDD QA suite (pure CPU, no source edits, no remote GPU).

Covers GDN `conv_norm_gates_seqs8[_dparity]` merged dual-branch `block_sum_128`,
`__launch_bounds__(kHeadDim, 8)` VGPR<=64 upgrade, and `HERD_MUSA_PROFILE_GDN_STEP` split profiling:
  R1  Static contract audit on gdn_leap.hip:
        - `leap_q4_conv_norm_gates_seq_body` has exactly 1 `block_sum_128(` call (single merged
          `if (g < 2 * k_heads)` branch), `#pragma unroll 1`, float4 `conv_w` load, exact
          `kInvSqrtHeadDim = 0.08838834764831845f` q-only scale, `r == 0 && snap_seq`,
          `leap_gdn_gate_from`, and 0 `__shfl*`/atomic;
        - `leap_q4_conv_norm_gates_seqs8_kernel` and `..._seqs8_dparity_kernel` both declare
          `__launch_bounds__(kHeadDim, 8)` and preserve `seq >= seqs8.n` + d_parity guards;
        - `HERD_MUSA_PROFILE_GDN_STEP` in `leap_q4_gdn_raw_fp16_step_seqs_fused` uses uncaptured
          guard (`cudaStreamIsCapturing == cudaSuccess && cap_st == cudaStreamCaptureStatusNone`)
          before event creation, caps at 34 calls, records/elapsed/destroys events and prints
          `[herd-prof-gdn-step]`.
  R2  C++20 cooperative 128-fiber UBSan 0-ULP oracle:
        extracts the REAL `leap_q4_conv_norm_gates_seq_body` from gdn_leap.hip, runs 128 lockstep
        fibers per CTA (q heads g<k_heads, k heads k_heads<=g<2*k_heads, v heads g>=2*k_heads),
        compares bitwise against an independent pre-X30 dual-branch reference over the CCT table
        {SKIP_L2_NORM x rows 1/2 x snap_seq null/non-null x input regimes zero/tiny/normal/huge_range/
        negative/dominant}.
  R3  d_parity 2-bank & snap_past runtime oracle on the REAL extracted
      `leap_q4_conv_norm_gates_seqs8_dparity_kernel`:
        flip=0/1 rows=1/2, nullptr d_parity, rows==1 never writes alt bank, rows==2 writes post-row0
        snap to alt bank, cur bank holds post-final state, and alpha/beta gate formulas match.
  R4  >=20 single-fault adversarial mutants on the real source, each killed by its exact rule id.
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

BODY_NAME = "leap_q4_conv_norm_gates_seq_body"
K_SEQS8 = "leap_q4_conv_norm_gates_seqs8_kernel"
K_DPARITY = "leap_q4_conv_norm_gates_seqs8_dparity_kernel"
K_STEP_FUSED = "leap_q4_gdn_raw_fp16_step_seqs_fused"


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


def audit_source(src: str) -> List[str]:
    errs: List[str] = []
    clean = strip_comments(src)

    body_defs = find_defs(clean, BODY_NAME)
    if not body_defs:
        errs.append("R1_BODY_MISSING")
        body = ""
    else:
        body = body_defs[0][1]
        n_bs = len(re.findall(r"\bblock_sum_128\s*\(", body))
        if n_bs != 1:
            errs.append("R1_BLOCK_SUM128_COUNT_NOT_1")
        if not re.search(r"#pragma\s+unroll\s+1\b", body):
            errs.append("R1_UNROLL1_MISSING")
        if not re.search(r"for\s*\(\s*int\s+r\s*=\s*0\s*;\s*r\s*<\s*cnt\s*;\s*\+\+r\s*\)", body):
            errs.append("R1_LOOP_MISSING")
        if not re.search(r"reinterpret_cast\s*<\s*const\s+float4\s*\*\s*>\s*\(\s*conv_w\s*\)", body):
            errs.append("R1_FLOAT4_CONVW_MISSING")
        if "0.08838834764831845f" not in body or "kInvSqrtHeadDim" not in body:
            errs.append("R1_KINVSQRT_LITERAL_MISSING")
        if not re.search(r"\bg\s*<\s*k_heads\b", body):
            errs.append("R1_Q_GUARD_MISSING")
        if not re.search(r"\bg\s*<\s*2\s*\*\s*k_heads\b", body):
            errs.append("R1_GUARD_2K_MISSING")
        if not re.search(r"r\s*==\s*0\s*&&\s*snap_seq", body):
            errs.append("R1_SNAP_GUARD_MISSING")
        if not re.search(r"\bleap_gdn_gate_from\b", body):
            errs.append("R1_V_GATE_MISSING")
        if re.search(r"\b__shfl\w*\s*\(|\batomic(?:Add|Max|Min|CAS|Exch|Sub|And|Or|Xor)\s*\(", body):
            errs.append("R1_BODY_SHFL_ATOMIC_FORBIDDEN")

    def kernel_prefix(name: str) -> Optional[str]:
        defs = find_defs(clean, name)
        if not defs:
            return None
        pos = defs[0][0]
        pref = clean[max(0, pos - 500):pos]
        lb = pref.rfind("}")
        if lb >= 0:
            pref = pref[lb + 1:]
        return pref

    for kname, rule in ((K_SEQS8, "R1_SEQS8_LAUNCH_BOUNDS_MISSING"),
                        (K_DPARITY, "R1_SEQS8_DPARITY_LAUNCH_BOUNDS_MISSING")):
        pref = kernel_prefix(kname)
        if pref is None or not re.search(r"__launch_bounds__\s*\(\s*kHeadDim\s*,\s*8\s*\)", pref):
            errs.append(rule)

    for kname, rule in ((K_SEQS8, "R1_SEQS8_SEQ_BOUNDS_MISSING"),
                        (K_DPARITY, "R1_SEQS8_DPARITY_SEQ_BOUNDS_MISSING")):
        defs = find_defs(clean, kname)
        if not defs or not re.search(r"if\s*\(\s*seq\s*>=\s*seqs8\.n\s*\)\s*return\s*;", defs[0][1]):
            errs.append(rule)

    dp_defs = find_defs(clean, K_DPARITY)
    if dp_defs:
        dp = dp_defs[0][1]
        if not re.search(r"rows\s*==\s*2\s*&&\s*alt_past\s*!=\s*nullptr", dp):
            errs.append("R1_DPARITY_ROWS_GUARD_MISSING")
        if not re.search(r"d_parity\s*!=\s*nullptr", dp):
            errs.append("R1_DPARITY_NULL_FLIP_GUARD_MISSING")

    step_defs = find_defs(clean, K_STEP_FUSED)
    if not step_defs:
        errs.append("R1_PROFILE_STEP_FN_MISSING")
    else:
        step = step_defs[0][1]
        if not re.search(r'"HERD_MUSA_PROFILE_GDN_STEP"', step):
            errs.append("R1_PROFILE_STEP_MISSING")
        if not re.search(r'\bgetenv\s*\(\s*"HERD_MUSA_PROFILE_GDN_STEP"\s*\)', step):
            errs.append("R1_PROFILE_ENV_PARSER_MISSING")
        if not (re.search(r"\bcudaStreamIsCapturing\b", step) and
                re.search(r"\bcudaStreamCaptureStatusNone\b", step)):
            errs.append("R1_PROFILE_CAPTURE_GUARD_MISSING")
        elif re.search(r"\bcudaEventCreate\b", step) and \
                step.find("cudaStreamIsCapturing") > step.find("cudaEventCreate"):
            errs.append("R1_PROFILE_CAPTURE_ORDER_BAD")
        if not (re.search(r"\bcudaEventRecord\b", step) and
                re.search(r"\bcudaEventElapsedTime\b", step) and
                re.search(r"\bcudaEventDestroy\b", step)):
            errs.append("R1_PROFILE_EVENTS_MISSING")
        if "[herd-prof-gdn-step]" not in step:
            errs.append("R1_PROFILE_PRINT_MISSING")
        if not re.search(r"<\s*34\b|>=\s*34\b|==\s*34\b", step):
            errs.append("R1_PROFILE_LIMIT_MISSING")
    return errs


# =============================================================================
# R2/R3 C++20 128-fiber cooperative ucontext oracle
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

// Cooperative 128-fiber scheduler emulating one mp_21 128T CTA per run_block().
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

// Exact MUSA mp_21 block_sum_128 fold order (0-ULP reference).
static inline float block_sum_128(float v, float* part) {
    (void)part;
    static float s_sum[kHeadDim + 1];
    const int tid = threadIdx.x;
    s_sum[tid] = v;
    my_syncthreads();
    if (tid < 16) {
        s_sum[tid] = ((s_sum[tid] + s_sum[tid + 16]) + (s_sum[tid + 32] + s_sum[tid + 48])) +
                     ((s_sum[tid + 64] + s_sum[tid + 80]) + (s_sum[tid + 96] + s_sum[tid + 112]));
    }
    my_syncthreads();
    if (tid == 0) {
        const float s0 = ((s_sum[0] + s_sum[1]) + (s_sum[2] + s_sum[3])) +
                         ((s_sum[4] + s_sum[5]) + (s_sum[6] + s_sum[7]));
        const float s1 = ((s_sum[8] + s_sum[9]) + (s_sum[10] + s_sum[11])) +
                         ((s_sum[12] + s_sum[13]) + (s_sum[14] + s_sum[15]));
        s_sum[kHeadDim] = s0 + s1;
    }
    my_syncthreads();
    return s_sum[kHeadDim];
}
"""

OLD_REF_BODY = r"""
// Independent pre-X30 dual-branch reference implementation (old 2-call layout).
template <bool InitSkinny, bool SKIP_L2_NORM = false>
static void old_ref_conv_body(
    const float* __restrict__ qkv_gate,
    const float* __restrict__ beta_alpha,
    const float* __restrict__ conv_w,
    float* __restrict__ past_seq,
    float* __restrict__ snap_seq,
    float* __restrict__ state_seq,
    int first, int cnt,
    float* __restrict__ qkv_tmp,
    float* __restrict__ alpha_tmp,
    float* __restrict__ beta_tmp,
    const float* __restrict__ dt,
    const float* __restrict__ a,
    int n_head, int k_heads, float norm_eps, int rank) {
    (void)InitSkinny; (void)state_seq; (void)rank;
    const int g = blockIdx.x, tid = threadIdx.x;
    const int conv_heads = 2 * k_heads + n_head;
    if (g >= conv_heads) return;
    const std::size_t conv_dim = std::size_t(conv_heads) * kHeadDim;
    const std::size_t d_inner = std::size_t(n_head) * kHeadDim;
    const std::size_t qg_stride = conv_dim + d_inner;
    const int c = g * kHeadDim + tid;
    float* p = past_seq + std::size_t(3) * c;
    const float4 w4 = reinterpret_cast<const float4*>(conv_w)[c];
    float s0 = p[0], s1 = p[1], s2 = p[2];
    static float part[4];
    for (int r = 0; r < cnt; ++r) {
        const std::size_t row = static_cast<std::size_t>(first + r);
        const float x = qkv_gate[row * qg_stride + c];
        const float y = s0 * w4.x + s1 * w4.y + s2 * w4.z + x * w4.w;
        const float act = y * dev_sigmoid(y);
        s0 = s1;
        s1 = s2;
        s2 = x;
        if (r == 0 && snap_seq) {
            float* ps = snap_seq + std::size_t(3) * c;
            ps[0] = s0;
            ps[1] = s1;
            ps[2] = s2;
        }
        if (g < k_heads) {
            if constexpr (SKIP_L2_NORM) {
                qkv_tmp[row * conv_dim + c] = act;
            } else {
                const float sq = block_sum_128(act * act, part);
#if defined(__MUSA_BUILD__)
                constexpr float kInvSqrtHeadDim = 0.08838834764831845f;
                qkv_tmp[row * conv_dim + c] = act * herd::musa_math::rsqrtf_fast(sq + norm_eps) * kInvSqrtHeadDim;
#else
                qkv_tmp[row * conv_dim + c] = act / sqrtf(sq + norm_eps) * (1.0f / sqrtf(float(kHeadDim)));
#endif
            }
        } else if (g < 2 * k_heads) {
            if constexpr (SKIP_L2_NORM) {
                qkv_tmp[row * conv_dim + c] = act;
            } else {
                const float sq = block_sum_128(act * act, part);
#if defined(__MUSA_BUILD__)
                qkv_tmp[row * conv_dim + c] = act * herd::musa_math::rsqrtf_fast(sq + norm_eps);
#else
                qkv_tmp[row * conv_dim + c] = act / sqrtf(sq + norm_eps);
#endif
            }
        } else {
            qkv_tmp[row * conv_dim + c] = act;
            if (tid == 0) {
                const int h = g - 2 * k_heads;
                leap_gdn_gate_from(alpha_tmp, beta_tmp, beta_alpha + n_head, beta_alpha, dt, a, h,
                                   row * n_head + h, row * (2 * std::size_t(n_head)) + h);
            }
        }
    }
    p[0] = s0; p[1] = s1; p[2] = s2;
}
"""

SEQ8_TYPES = r"""
struct SeqBatch8 {
    int n = 0;
    int first0 = 0, first1 = 0, first2 = 0, first3 = 0;
    int first4 = 0, first5 = 0, first6 = 0, first7 = 0;
    int rows0 = 0, rows1 = 0, rows2 = 0, rows3 = 0;
    int rows4 = 0, rows5 = 0, rows6 = 0, rows7 = 0;
    float* state0 = nullptr; float* state1 = nullptr; float* state2 = nullptr; float* state3 = nullptr;
    float* state4 = nullptr; float* state5 = nullptr; float* state6 = nullptr; float* state7 = nullptr;
    float* snap0 = nullptr; float* snap1 = nullptr; float* snap2 = nullptr; float* snap3 = nullptr;
    float* snap4 = nullptr; float* snap5 = nullptr; float* snap6 = nullptr; float* snap7 = nullptr;
};
struct SeqConvBatch8 {
    float* past0 = nullptr; float* past1 = nullptr; float* past2 = nullptr; float* past3 = nullptr;
    float* past4 = nullptr; float* past5 = nullptr; float* past6 = nullptr; float* past7 = nullptr;
    float* snap0 = nullptr; float* snap1 = nullptr; float* snap2 = nullptr; float* snap3 = nullptr;
    float* snap4 = nullptr; float* snap5 = nullptr; float* snap6 = nullptr; float* snap7 = nullptr;
};
static inline int seq8_first(const SeqBatch8& b, int s) {
    switch (s) {
        case 0: return b.first0; case 1: return b.first1; case 2: return b.first2; case 3: return b.first3;
        case 4: return b.first4; case 5: return b.first5; case 6: return b.first6; default: return b.first7;
    }
}
static inline int seq8_rows(const SeqBatch8& b, int s) {
    switch (s) {
        case 0: return b.rows0; case 1: return b.rows1; case 2: return b.rows2; case 3: return b.rows3;
        case 4: return b.rows4; case 5: return b.rows5; case 6: return b.rows6; default: return b.rows7;
    }
}
static inline float* conv8_past(const SeqConvBatch8& b, int s) {
    switch (s) {
        case 0: return b.past0; case 1: return b.past1; case 2: return b.past2; case 3: return b.past3;
        case 4: return b.past4; case 5: return b.past5; case 6: return b.past6; default: return b.past7;
    }
}
static inline float* conv8_snap(const SeqConvBatch8& b, int s) {
    switch (s) {
        case 0: return b.snap0; case 1: return b.snap1; case 2: return b.snap2; case 3: return b.snap3;
        case 4: return b.snap4; case 5: return b.snap5; case 6: return b.snap6; default: return b.snap7;
    }
}
"""

CPP_MAIN = r"""
struct Buffers {
    std::vector<float> qkv_gate, beta_alpha, conv_w, dt, a;
    std::vector<float> past, snap, qkv_tmp, alpha_tmp, beta_tmp;
};

struct CaseSpec {
    const char* name;
    int rows;
    bool skip_norm;
    bool use_snap;
    int regime; // 0 zero, 1 tiny, 2 normal, 3 huge_range, 4 negative, 5 dominant
};

static void fill_buffers(Buffers& b, int rows, const CaseSpec& cs, uint32_t seed) {
    const int k_heads = 2, v_heads = 2;
    const int conv_heads = 2 * k_heads + v_heads; // 6
    const int conv_dim = conv_heads * kHeadDim;   // 768
    const int d_inner = v_heads * kHeadDim;       // 256
    const int qg_stride = conv_dim + d_inner;     // 1024
    auto rnd = [&]() -> uint32_t {
        seed ^= seed << 13; seed ^= seed >> 17; seed ^= seed << 5;
        return seed;
    };
    auto gen_main = [&]() -> float {
        const uint32_t r = rnd();
        if (cs.regime == 0) return 0.0f;
        if (cs.regime == 1) {
            const float mag = (r & 1u) ? 1e-20f : 2e-19f;
            return (float(int32_t(r)) / 2147483648.0f) * mag;
        }
        if (cs.regime == 2) return (float(int32_t(r)) / 2147483648.0f) * 2.5f;
        if (cs.regime == 3) {
            const int sel = int(r % 5u);
            float v = (float(int32_t(r)) / 2147483648.0f);
            if (sel == 0) return v * 1e4f;
            if (sel == 1) return v * 1e-4f;
            if (sel == 2) return v * 1e2f;
            if (sel == 3) return v;
            return -v * 5e3f;
        }
        if (cs.regime == 4) {
            return -std::fabs((float(int32_t(r)) / 2147483648.0f) * 100.0f) - 0.01f;
        }
        const int sel = int(r % 16u);
        if (sel == 0) return 1e3f * ((r & 1u) ? 1.0f : -1.0f);
        return (float(int32_t(r)) / 2147483648.0f) * 1e-3f;
    };
    b.qkv_gate.assign(size_t(rows) * qg_stride, 0.0f);
    for (auto& x : b.qkv_gate) x = gen_main();
    b.beta_alpha.assign(size_t(rows) * 2 * v_heads, 0.0f);
    for (auto& x : b.beta_alpha) x = gen_main();
    b.conv_w.assign(size_t(conv_dim) * 4, 0.0f);
    for (auto& x : b.conv_w) {
        if (cs.regime == 0) x = 0.0f;
        else if (cs.regime == 1) x = 1.0f;
        else x = ((float(int32_t(rnd())) / 2147483648.0f) * 1.5f) + 0.25f;
    }
    b.dt.assign(v_heads, 0.0f);
    b.a.assign(v_heads, 0.0f);
    for (int h = 0; h < v_heads; ++h) {
        b.dt[h] = gen_main();
        b.a[h] = gen_main() * 0.5f;
    }
    b.past.assign(size_t(conv_dim) * 3, 0.0f);
    for (auto& x : b.past) x = gen_main();
    b.snap.assign(size_t(conv_dim) * 3, -3.25f);
    b.qkv_tmp.assign(size_t(rows) * conv_dim, 0.0f);
    b.alpha_tmp.assign(size_t(rows) * v_heads, 0.0f);
    b.beta_tmp.assign(size_t(rows) * v_heads, 0.0f);
}

template <bool NEW_IMPL, bool SKIP>
static void run_body_case(Buffers& b, int rows, bool use_snap) {
    const int k_heads = 2, v_heads = 2;
    const int conv_heads = 2 * k_heads + v_heads;
    const float eps = 1e-5f;
    for (int g = 0; g < conv_heads; ++g) {
        run_block(g, 0, [&] {
            float* snap_p = use_snap ? b.snap.data() : nullptr;
            if constexpr (NEW_IMPL) {
                leap_q4_conv_norm_gates_seq_body<false, SKIP>(
                    b.qkv_gate.data(), b.beta_alpha.data(), b.conv_w.data(),
                    b.past.data(), snap_p, nullptr, 0, rows,
                    b.qkv_tmp.data(), b.alpha_tmp.data(), b.beta_tmp.data(),
                    b.dt.data(), b.a.data(), v_heads, k_heads, eps, 0);
            } else {
                old_ref_conv_body<false, SKIP>(
                    b.qkv_gate.data(), b.beta_alpha.data(), b.conv_w.data(),
                    b.past.data(), snap_p, nullptr, 0, rows,
                    b.qkv_tmp.data(), b.alpha_tmp.data(), b.beta_tmp.data(),
                    b.dt.data(), b.a.data(), v_heads, k_heads, eps, 0);
            }
        });
    }
}

static int run_r2_body_oracle() {
    const int k_heads = 2, v_heads = 2;
    const int conv_heads = 2 * k_heads + v_heads;
    const int conv_dim = conv_heads * kHeadDim;
    const CaseSpec cases[] = {
        {"normal_r2_snap_skip0", 2, false, true, 2},
        {"normal_r2_snap_skip1", 2, true, true, 2},
        {"normal_r1_nosnap_skip0", 1, false, false, 2},
        {"normal_r2_nosnap_skip0", 2, false, false, 2},
        {"zero_r2_snap_skip0", 2, false, true, 0},
        {"tiny_r2_snap_skip0", 2, false, true, 1},
        {"huge_r2_snap_skip0", 2, false, true, 3},
        {"neg_r2_snap_skip0", 2, false, true, 4},
        {"dom_r2_snap_skip0", 2, false, true, 5},
        {"normal_r1_snap_skip0", 1, false, true, 2},
        {"tiny_r1_nosnap_skip1", 1, true, false, 1},
        {"neg_r2_snap_skip1", 2, true, true, 4},
    };
    int case_cnt = 0;
    int head_checks = 0;
    uint32_t seed = 0x12345678u;
    for (const auto& cs : cases) {
        Buffers init;
        fill_buffers(init, cs.rows, cs, seed);
        seed = seed * 1664525u + 1013904223u + uint32_t(cs.regime * 97 + cs.rows * 13);
        Buffers nb = init;
        Buffers ob = init;
        if (cs.skip_norm) {
            if (cs.use_snap) {
                run_body_case<true, true>(nb, cs.rows, true);
                run_body_case<false, true>(ob, cs.rows, true);
            } else {
                run_body_case<true, true>(nb, cs.rows, false);
                run_body_case<false, true>(ob, cs.rows, false);
            }
        } else {
            if (cs.use_snap) {
                run_body_case<true, false>(nb, cs.rows, true);
                run_body_case<false, false>(ob, cs.rows, true);
            } else {
                run_body_case<true, false>(nb, cs.rows, false);
                run_body_case<false, false>(ob, cs.rows, false);
            }
        }
        auto check_vec = [&](const char* tag, const std::vector<float>& a,
                             const std::vector<float>& b) -> bool {
            if (a.size() != b.size() || std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) != 0) {
                std::printf("X30D_BODY_MISMATCH case=%s field=%s\n", cs.name, tag);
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
        if (!cs.use_snap) {
            bool untouched = true;
            for (float v : nb.snap) if (v != -3.25f) { untouched = false; break; }
            if (!untouched) {
                std::printf("X30D_SNAP_NOSNAP_MODIFIED case=%s\n", cs.name);
                return 1;
            }
        }
        for (float v : nb.qkv_tmp) {
            if (!std::isfinite(v)) {
                std::printf("X30D_NONFINITE_OUTPUT case=%s\n", cs.name);
                return 1;
            }
        }
        (void)conv_dim;
        ++case_cnt;
        head_checks += conv_heads;
    }
    std::printf("X30D_BODY_OK cases=%d head_checks=%d\n", case_cnt, head_checks);
    return 0;
}

static int run_r3_dparity_oracle() {
    const int k_heads = 2, v_heads = 2;
    const int conv_heads = 2 * k_heads + v_heads; // 6
    const int conv_dim = conv_heads * kHeadDim;   // 768
    const int d_inner = v_heads * kHeadDim;       // 256
    const int qg_stride = conv_dim + d_inner;     // 1024
    const int n_seq = 2;
    const int total_rows = 3; // seq0 rows=1 first=0; seq1 rows=2 first=1
    const float eps = 1e-5f;
    int checked = 0;
    for (int mode = 0; mode < 3; ++mode) {
        // mode 0: d_parity nullptr (flip=0); mode 1: [0,1]; mode 2: [1,0]
        uint8_t par[2] = {0, 0};
        const uint8_t* dptr = nullptr;
        if (mode == 1) { par[0] = 0; par[1] = 1; dptr = par; }
        if (mode == 2) { par[0] = 1; par[1] = 0; dptr = par; }
        uint32_t seed = 0xBEEF0000u + uint32_t(mode * 131);
        auto nextf = [&]() -> float {
            seed ^= seed << 13; seed ^= seed >> 17; seed ^= seed << 5;
            return (float(int32_t(seed)) / 2147483648.0f) * 2.0f;
        };
        std::vector<std::vector<float>> b0(n_seq), b1(n_seq);
        for (int s = 0; s < n_seq; ++s) {
            b0[s].resize(size_t(conv_dim) * 3);
            b1[s].resize(size_t(conv_dim) * 3);
            for (auto& v : b0[s]) v = nextf();
            for (auto& v : b1[s]) v = nextf();
        }
        const auto b0_init = b0;
        const auto b1_init = b1;
        std::vector<float> qkv_gate(size_t(total_rows) * qg_stride);
        for (auto& v : qkv_gate) v = nextf();
        std::vector<float> beta_alpha(size_t(total_rows) * 2 * v_heads);
        for (auto& v : beta_alpha) v = nextf();
        std::vector<float> conv_w(size_t(conv_dim) * 4);
        for (auto& v : conv_w) v = nextf();
        std::vector<float> dt(v_heads), a(v_heads);
        for (int h = 0; h < v_heads; ++h) { dt[h] = nextf(); a[h] = nextf() * 0.5f; }
        std::vector<float> qkv_tmp(size_t(total_rows) * conv_dim, -7.0f);
        std::vector<float> alpha_tmp(size_t(total_rows) * v_heads, -7.0f);
        std::vector<float> beta_tmp(size_t(total_rows) * v_heads, -7.0f);

        SeqBatch8 sb{};
        sb.n = n_seq;
        sb.first0 = 0; sb.rows0 = 1;
        sb.first1 = 1; sb.rows1 = 2;
        SeqConvBatch8 cb{};
        cb.past0 = b0[0].data(); cb.snap0 = b1[0].data();
        cb.past1 = b0[1].data(); cb.snap1 = b1[1].data();

        for (int seq = 0; seq < n_seq; ++seq) {
            for (int g = 0; g < conv_heads; ++g) {
                run_block(g, seq, [&] {
                    leap_q4_conv_norm_gates_seqs8_dparity_kernel(
                        qkv_gate.data(), beta_alpha.data(), conv_w.data(), cb, sb, dptr,
                        qkv_tmp.data(), alpha_tmp.data(), beta_tmp.data(),
                        dt.data(), a.data(), v_heads, k_heads, eps);
                });
            }
        }

        // Independent 2-bank expectation: flip swaps cur/alt; rows==2 snap goes to alt.
        for (int s = 0; s < n_seq; ++s) {
            const int flip = (dptr != nullptr && dptr[s] != 0) ? 1 : 0;
            const int rows = (s == 0) ? 1 : 2;
            const int first = (s == 0) ? 0 : 1;
            std::vector<float> cur_exp = flip ? b1_init[s] : b0_init[s];
            std::vector<float> alt_exp = flip ? b0_init[s] : b1_init[s];
            std::vector<float> snap_exp = alt_exp;
            for (int c = 0; c < conv_dim; ++c) {
                float s0 = cur_exp[3 * c], s1 = cur_exp[3 * c + 1], s2 = cur_exp[3 * c + 2];
                const float* w = &conv_w[4 * c];
                for (int r = 0; r < rows; ++r) {
                    const size_t row = size_t(first + r);
                    const float x = qkv_gate[row * qg_stride + c];
                    const float y = s0 * w[0] + s1 * w[1] + s2 * w[2] + x * w[3];
                    s0 = s1; s1 = s2; s2 = x;
                    if (r == 0 && rows == 2) {
                        snap_exp[3 * c] = s0;
                        snap_exp[3 * c + 1] = s1;
                        snap_exp[3 * c + 2] = s2;
                    }
                }
                cur_exp[3 * c] = s0;
                cur_exp[3 * c + 1] = s1;
                cur_exp[3 * c + 2] = s2;
            }
            std::vector<float>& cur_act = flip ? b1[s] : b0[s];
            std::vector<float>& alt_act = flip ? b0[s] : b1[s];
            if (std::memcmp(cur_act.data(), cur_exp.data(), cur_exp.size() * sizeof(float)) != 0) {
                std::printf("X30D_DPARITY_CUR_MISMATCH mode=%d seq=%d flip=%d\n", mode, s, flip);
                return 1;
            }
            if (std::memcmp(alt_act.data(), snap_exp.data(), snap_exp.size() * sizeof(float)) != 0) {
                std::printf("X30D_DPARITY_ALT_MISMATCH mode=%d seq=%d flip=%d rows=%d\n",
                            mode, s, flip, rows);
                return 1;
            }
            // Explicit rows==1 alt-untouched invariant (already covered above, re-assert bitwise).
            if (rows == 1 && std::memcmp(alt_act.data(), alt_exp.data(),
                                         alt_exp.size() * sizeof(float)) != 0) {
                std::printf("X30D_DPARITY_ROWS1_ALT_MODIFIED mode=%d seq=%d\n", mode, s);
                return 1;
            }
            // v-head gates alpha/beta (tid==0 writes row*v_heads+h)
            for (int r = 0; r < rows; ++r) {
                const size_t row = size_t(first + r);
                for (int h = 0; h < v_heads; ++h) {
                    const size_t dst = row * v_heads + h;
                    const std::size_t src = row * (2 * std::size_t(v_heads)) + std::size_t(h);
                    const float gval = beta_alpha[v_heads + src] + dt[h];
                    const float exp_alpha = herd::musa_math::expf_fast(
                        herd::musa_math::softplusf_fast(gval) * a[h]);
                    const float exp_beta = dev_sigmoid(beta_alpha[src]);
                    if (std::memcmp(&alpha_tmp[dst], &exp_alpha, sizeof(float)) != 0 ||
                        std::memcmp(&beta_tmp[dst], &exp_beta, sizeof(float)) != 0) {
                        std::printf("X30D_DPARITY_GATE_MISMATCH mode=%d seq=%d row=%zu h=%d\n",
                                    mode, s, row, h);
                        return 1;
                    }
                }
            }
            ++checked;
        }
    }
    std::printf("X30D_DPARITY_OK mode_seq_checks=%d\n", checked);
    return 0;
}

int main() {
    if (run_r2_body_oracle() != 0) return 1;
    if (run_r3_dparity_oracle() != 0) return 1;
    return 0;
}
"""


def build_oracle_cpp(clean_src: str) -> str:
    body = extract_template_def(clean_src, BODY_NAME)
    if not body:
        raise AssertionError(f"missing {BODY_NAME} definition in gdn_leap.hip")
    dpar = find_defs(clean_src, K_DPARITY)
    if not dpar:
        raise AssertionError(f"missing {K_DPARITY} definition in gdn_leap.hip")
    dpar_def = dpar[0][1]
    return (CPP_PREFIX + "\n// === REAL extracted body ===\n" + body + "\n" +
            OLD_REF_BODY + "\n" + SEQ8_TYPES + "\nstatic void " + dpar_def + "\n" + CPP_MAIN)


def compile_and_run_cpp(src: str, tag: str) -> Tuple[Optional[int], str, str]:
    with tempfile.TemporaryDirectory(prefix="herd_x30d_qa_") as td:
        d = Path(td)
        cpp = d / f"{tag}.cpp"
        exe = d / f"{tag}.bin"
        cpp.write_text(src)
        comp = subprocess.run(
            ["g++", "-std=c++20", "-O2", "-ffp-contract=off", "-fsanitize=undefined",
             "-fno-sanitize-recover=all", "-o", str(exe), str(cpp)],
            capture_output=True, text=True, timeout=90,
        )
        if comp.returncode != 0:
            return None, comp.stdout, comp.stderr
        run = subprocess.run([str(exe)], capture_output=True, text=True, timeout=90)
        return run.returncode, run.stdout, run.stderr


# =============================================================================
# R4 mutation helpers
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


def mutate_lb_kernel(clean: str, kernel: str, new_lb_args: str) -> str:
    pat = re.compile(r"__launch_bounds__\s*\(\s*kHeadDim\s*,\s*8\s*\)(\s+" +
                     re.escape(kernel) + r"\s*\()")
    new, n = pat.subn("__launch_bounds__(" + new_lb_args + r")\1", clean, count=1)
    if n != 1:
        raise AssertionError(f"launch_bounds pattern for {kernel} not matched")
    return new


def build_mutants(base: str) -> List[Tuple[str, str, str]]:
    """Return list of (mutant_name, expected_rule_id, mutated_clean_source)."""
    muts: List[Tuple[str, str, str]] = []

    def add(name: str, expected: str, fn) -> None:
        muts.append((name, expected, fn(base)))

    add("M01_DUAL_BLOCK_SUM_RETAINED", "R1_BLOCK_SUM128_COUNT_NOT_1",
        lambda s: mutate_fn(
            s, BODY_NAME,
            r"(if\s*\(\s*g\s*<\s*2\s*\*\s*k_heads\s*\)\s*\{)",
            r"if (g < k_heads) { const float sq_dup = block_sum_128(act * act, part); "
            r"qkv_tmp[row * conv_dim + c] = sq_dup; }\n        \1"))
    add("M02_MISSING_UNROLL1", "R1_UNROLL1_MISSING",
        lambda s: mutate_fn(s, BODY_NAME, r"#pragma\s+unroll\s+1\b", ""))
    add("M03_UNROLL_WRONG", "R1_UNROLL1_MISSING",
        lambda s: mutate_fn(s, BODY_NAME, r"#pragma\s+unroll\s+1\b", "#pragma unroll 4"))
    add("M04_SCALAR_CONVW_LOAD", "R1_FLOAT4_CONVW_MISSING",
        lambda s: mutate_fn(
            s, BODY_NAME,
            r"const\s+float4\s+w4\s*=\s*reinterpret_cast\s*<\s*const\s+float4\s*\*\s*>\s*"
            r"\(\s*conv_w\s*\)\s*\[\s*c\s*\]\s*;",
            "float4 w4 = float4{conv_w[c*4], conv_w[c*4+1], conv_w[c*4+2], conv_w[c*4+3]};"))
    add("M05_WRONG_KINVSQRT_LITERAL", "R1_KINVSQRT_LITERAL_MISSING",
        lambda s: mutate_fn(s, BODY_NAME, r"0\.08838834764831845f", "0.0883883f"))
    add("M06_Q_GUARD_REMOVED", "R1_Q_GUARD_MISSING",
        lambda s: mutate_fn(s, BODY_NAME, r"if\s*\(\s*g\s*<\s*k_heads\s*\)", "if (g < 0)", count=0))
    add("M07_SNAP_GUARD_BROKEN", "R1_SNAP_GUARD_MISSING",
        lambda s: mutate_fn(s, BODY_NAME, r"r\s*==\s*0\s*&&\s*snap_seq", "r == 1 && snap_seq"))
    add("M08_V_GATE_REMOVED", "R1_V_GATE_MISSING",
        lambda s: mutate_fn(s, BODY_NAME, r"\bleap_gdn_gate_from\b", "removed_gdn_gate_from"))
    add("M09_BODY_SHFL_INJECTED", "R1_BODY_SHFL_ATOMIC_FORBIDDEN",
        lambda s: mutate_fn(
            s, BODY_NAME,
            r"(const\s+float\s+act\s*=\s*y\s*\*\s*dev_sigmoid\s*\(\s*y\s*\)\s*;)",
            r"\1 (void)__shfl_xor_sync(0xffffffffu, act, 1);"))
    add("M10_BODY_ATOMIC_INJECTED", "R1_BODY_SHFL_ATOMIC_FORBIDDEN",
        lambda s: mutate_fn(
            s, BODY_NAME,
            r"(const\s+float\s+act\s*=\s*y\s*\*\s*dev_sigmoid\s*\(\s*y\s*\)\s*;)",
            r"\1 (void)atomicAdd(reinterpret_cast<int*>(qkv_tmp), 1);"))
    add("M11_SEQS8_LB_OLD", "R1_SEQS8_LAUNCH_BOUNDS_MISSING",
        lambda s: mutate_lb_kernel(s, K_SEQS8, "kHeadDim"))
    add("M12_SEQS8_DPARITY_LB_WRONG8_4", "R1_SEQS8_DPARITY_LAUNCH_BOUNDS_MISSING",
        lambda s: mutate_lb_kernel(s, K_DPARITY, "kHeadDim, 4"))
    add("M13_SEQS8_LB_256", "R1_SEQS8_LAUNCH_BOUNDS_MISSING",
        lambda s: mutate_lb_kernel(s, K_SEQS8, "256, 8"))
    add("M14_PROFILE_ENV_REMOVED", "R1_PROFILE_STEP_MISSING",
        lambda s: mutate_fn(s, K_STEP_FUSED, r'"HERD_MUSA_PROFILE_GDN_STEP"',
                            '"HERD_MUSA_PROFILE_GDN_STEP_BROKEN"'))
    add("M15_PROFILE_GETENV_WRONG", "R1_PROFILE_ENV_PARSER_MISSING",
        lambda s: mutate_fn(s, K_STEP_FUSED, r'"HERD_MUSA_PROFILE_GDN_STEP"',
                            '"WRONG_PROFILE_ENV"', flags=0))
    add("M16_PROFILE_CAPTURE_GUARD_REMOVED", "R1_PROFILE_CAPTURE_GUARD_MISSING",
        lambda s: mutate_fn(s, K_STEP_FUSED, r"\bcudaStreamIsCapturing\b",
                            "cudaStreamIsCapturing_BROKEN"))
    add("M17_PROFILE_CAPTURE_STATUS_REMOVED", "R1_PROFILE_CAPTURE_GUARD_MISSING",
        lambda s: mutate_fn(s, K_STEP_FUSED, r"\bcudaStreamCaptureStatusNone\b",
                            "cudaStreamCaptureStatusActive", count=0))
    add("M18_PROFILE_EVENT_DESTROY_REMOVED", "R1_PROFILE_EVENTS_MISSING",
        lambda s: mutate_fn(s, K_STEP_FUSED, r"\bcudaEventDestroy\b",
                            "cudaEventLeak", count=0))
    add("M19_PROFILE_PRINT_REMOVED", "R1_PROFILE_PRINT_MISSING",
        lambda s: mutate_fn(s, K_STEP_FUSED, r"\[herd-prof-gdn-step\]",
                            "[herd-prof-gdn-BROKEN]"))
    add("M20_PROFILE_LIMIT_REMOVED", "R1_PROFILE_LIMIT_MISSING",
        lambda s: mutate_fn(s, K_STEP_FUSED, r"<\s*34\b", "< 99999"))
    add("M21_DPARITY_ROWS_GUARD_REMOVED", "R1_DPARITY_ROWS_GUARD_MISSING",
        lambda s: mutate_fn(s, K_DPARITY, r"rows\s*==\s*2\s*&&\s*alt_past\s*!=\s*nullptr",
                            "alt_past != nullptr"))
    add("M22_DPARITY_NULL_FLIP_GUARD_REMOVED", "R1_DPARITY_NULL_FLIP_GUARD_MISSING",
        lambda s: mutate_fn(s, K_DPARITY, r"\(d_parity\s*!=\s*nullptr\s*\)\s*&&\s*",
                            ""))
    add("M23_DPARITY_SEQ_BOUNDS_REMOVED", "R1_SEQS8_DPARITY_SEQ_BOUNDS_MISSING",
        lambda s: mutate_fn(s, K_DPARITY, r"if\s*\(\s*seq\s*>=\s*seqs8\.n\s*\)\s*return\s*;", ""))
    add("M24_SEQS8_SEQ_BOUNDS_REMOVED", "R1_SEQS8_SEQ_BOUNDS_MISSING",
        lambda s: mutate_fn(s, K_SEQS8, r"if\s*\(\s*seq\s*>=\s*seqs8\.n\s*\)\s*return\s*;", ""))
    add("M25_BLOCK_SUM_CALL_REMOVED", "R1_BLOCK_SUM128_COUNT_NOT_1",
        lambda s: mutate_fn(s, BODY_NAME, r"\bblock_sum_128\s*\(", "disabled_sum128("))
    add("M26_GUARD_2K_REMOVED", "R1_GUARD_2K_MISSING",
        lambda s: mutate_fn(s, BODY_NAME, r"g\s*<\s*2\s*\*\s*k_heads", "g < 0"))
    return muts


# =============================================================================
# Test classes
# =============================================================================

class TestWaveX30dGdnConv(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.raw_src = GDN_HIP.read_text()
        cls.clean_src = strip_comments(cls.raw_src)

    def test_r1_static_contract_audit(self) -> None:
        errs = audit_source(self.raw_src)
        self.assertEqual(errs, [], f"R1 static audit violations: {errs}")

    def test_r2_r3_cpp20_128fiber_0ulp_oracle(self) -> None:
        oracle_src = build_oracle_cpp(self.clean_src)
        rc, out, err = compile_and_run_cpp(oracle_src, "x30d_oracle")
        self.assertIsNotNone(rc, f"Oracle compile failed:\nSTDOUT:\n{out}\nSTDERR:\n{err}")
        self.assertEqual(rc, 0,
                         f"Oracle execution failed rc={rc}\nSTDOUT:\n{out}\nSTDERR:\n{err}")
        self.assertIn("X30D_BODY_OK", out, f"Missing body oracle PASS marker:\n{out}\n{err}")
        self.assertIn("X30D_DPARITY_OK", out, f"Missing dparity oracle PASS marker:\n{out}\n{err}")
        self.assertNotIn("MISMATCH", out, out)
        self.assertNotIn("DEADLOCK", err, err)

    def test_r4_adversarial_mutants_killed(self) -> None:
        base_errs = audit_source(self.clean_src)
        self.assertEqual(base_errs, [], f"Base source not clean before mutation: {base_errs}")
        mutants = build_mutants(self.clean_src)
        self.assertGreaterEqual(len(mutants), 20, "Must have >=20 single-fault mutants")
        failed: List[str] = []
        for name, expected_rule, msrc in mutants:
            ids = audit_source(msrc)
            if expected_rule not in ids:
                failed.append(f"{name}: expected {expected_rule}, got {ids}")
        self.assertEqual(failed, [], "Mutants not killed by exact rule ids:\n" + "\n".join(failed))
        print(f"R4 mutants killed: {len(mutants)}/{len(mutants)}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
