#!/usr/bin/env python3
"""Wave X20-E Independent Adversarial QA Suite: FastDF2 topk16 + select low-barrier rewrite.

Ordered Requirement List (N = 4):
  R1_TOPK16_PART_1BARRIER_32WAY_MERGE_AND_X17A_COMPAT
  R2_TOPK16_MERGE_AND_SELECT_16WAY_PARALLEL_CONTRACT
  R3_CPP20_TOPK16_PART_MERGE_AND_SELECT_ORACLE
  R4_ADVERSARIAL_10_SINGLE_FAULT_MUTANTS

Pure CPU (static contract audit + g++ -std=c++20 behavioral oracles).
Never touches remote GPU or implementation files.
"""

from __future__ import annotations

import hashlib
import pathlib
import re
import subprocess
import tempfile
import unittest
from typing import List, Optional, Sequence, Tuple

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
GM_SRC = REPO_ROOT / "features" / "grouped-moe" / "src"
FAST_HIP = GM_SRC / "musa_fast_dflash2.hip"

CACHE_DIR = pathlib.Path(tempfile.gettempdir()) / "herd_qa_wave_x20e_cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Generic source helpers
# ---------------------------------------------------------------------------

def strip_comments(src: str) -> str:
    out: List[str] = []
    i, n = 0, len(src)
    while i < n:
        c = src[i]
        nxt = src[i + 1] if i + 1 < n else ""
        if c == "/" and nxt == "/":
            i += 2
            while i < n and src[i] != "\n":
                i += 1
            continue
        if c == "/" and nxt == "*":
            i += 2
            while i + 1 < n and not (src[i] == "*" and src[i + 1] == "/"):
                if src[i] == "\n":
                    out.append("\n")
                i += 1
            i += 2
            continue
        if c in ('"', "'"):
            q = c
            out.append(c)
            i += 1
            while i < n:
                ch = src[i]
                out.append(ch)
                i += 1
                if ch == "\\" and i < n:
                    out.append(src[i])
                    i += 1
                elif ch == q:
                    break
            continue
        out.append(c)
        i += 1
    return "".join(out)


def find_matching(src: str, open_pos: int, open_ch: str = "{", close_ch: str = "}") -> int:
    depth = 0
    i, n = open_pos, len(src)
    while i < n:
        c = src[i]
        if c in ('"', "'"):
            q = c
            i += 1
            while i < n:
                ch = src[i]
                i += 1
                if ch == "\\" and i < n:
                    i += 1
                elif ch == q:
                    break
            continue
        if c == open_ch:
            depth += 1
        elif c == close_ch:
            depth -= 1
            if depth == 0:
                return i
        i += 1
    return -1


def extract_function(src: str, name: str) -> Optional[str]:
    pat = re.compile(rf"(?<![A-Za-z0-9_]){re.escape(name)}\s*\(")
    for m in pat.finditer(src):
        lp = m.end() - 1
        rp = find_matching(src, lp, "(", ")")
        if rp < 0:
            continue
        tail = src[rp + 1 :]
        mb = re.match(r"\s*(?:noexcept(?:\s*\([^)]*\))?\s*)?(?:const\s*)?\{", tail)
        if not mb:
            continue
        line_start = src.rfind("\n", 0, m.start()) + 1
        prefix = src[line_start : m.start()].strip()
        if re.search(r"\b(?:return|if|else|while|for|switch|case)\b\s*$", prefix):
            continue
        lb = rp + 1 + mb.end() - 1
        rb = find_matching(src, lb, "{", "}")
        if rb < 0:
            continue
        start = line_start
        while start > 0:
            prev_end = start - 1
            prev_nl = src.rfind("\n", 0, prev_end)
            prev_ln = src[prev_nl + 1 : prev_end + 1].strip()
            if any(k in prev_ln for k in ("__global__", "__device__", "__launch_bounds__", "template")):
                start = prev_nl + 1
                continue
            break
        return src[start : rb + 1]
    return None


def find_loop_bodies(fn: str) -> List[str]:
    """Return bodies of braced/unbraced for/while loops inside fn."""
    bodies: List[str] = []
    for m in re.finditer(r"\b(?:for|while)\s*\(", fn):
        lp = m.end() - 1
        rp = find_matching(fn, lp, "(", ")")
        if rp < 0:
            continue
        j = rp + 1
        while j < len(fn) and fn[j].isspace():
            j += 1
        if j < len(fn) and fn[j] == "{":
            rb = find_matching(fn, j, "{", "}")
            if rb > j:
                bodies.append(fn[j + 1 : rb])
    return bodies


def has_loop_syncthreads(fn: str) -> bool:
    for body in find_loop_bodies(fn):
        if re.search(r"\b__syncthreads\s*\(", body):
            return True
    # Single-statement unbraced loop: for (...) __syncthreads();
    if re.search(r"\b(?:for|while)\s*\([^)]*\)\s*__syncthreads\s*\(", fn):
        return True
    return False


def count_syncthreads(fn: str) -> int:
    return len(re.findall(r"\b__syncthreads\s*\(", fn))


_DIM_TABLE = {
    "kFastDf2TopPartThreads": 32,
    "kFastDf2TopBlocks": 64,
    "kFastDf2TopCands": 1024,
    "kTopK": 16,
    "kMaxRows": 8,
    "kMaxDrafts": 7,
    "kRing": 2064,
}


def _eval_dim(expr: str) -> int:
    e = expr.strip()
    for k, v in _DIM_TABLE.items():
        e = re.sub(rf"\b{re.escape(k)}\b", str(v), e)
    if re.fullmatch(r"[0-9+\s*()]+", e):
        try:
            return int(eval(e, {"__builtins__": {}}, {}))  # nosec - digits/operators only
        except Exception:
            pass
    return 32


def smem_bytes(fn: str) -> int:
    total = 0
    for m in re.finditer(r"__shared__\s+([^;]+);", fn):
        decl = m.group(1).strip()
        if "extern" in decl:
            continue
        if "uint8_t" in decl or re.search(r"\b(?:char|bool|unsigned\s+char)\b", decl):
            elem = 1
        elif "uint16_t" in decl or "int16_t" in decl or "short" in decl:
            elem = 2
        elif "double" in decl or "int64" in decl or "uint64" in decl:
            elem = 8
        elif "float4" in decl or "uint4" in decl or "int4" in decl:
            elem = 16
        else:
            elem = 4
        brackets = re.findall(r"\[\s*([^\]]+?)\s*\]", decl)
        if not brackets:
            total += elem
            continue
        prod = 1
        for b in brackets:
            prod *= _eval_dim(b)
        total += prod * elem
    return total


# ---------------------------------------------------------------------------
# R1 static audit: fast_df2_topk16_part_kernel
# ---------------------------------------------------------------------------

def _const_int_value(clean: str, name: str, known: dict) -> Optional[int]:
    m = re.search(rf"\b{re.escape(name)}\s*=\s*([^;]+);", clean)
    if not m:
        return None
    expr = m.group(1).strip()
    for k, v in known.items():
        expr = re.sub(rf"\b{re.escape(k)}\b", str(v), expr)
    if re.fullmatch(r"[0-9+\-*/\s()]+", expr):
        try:
            return int(eval(expr, {"__builtins__": {}}, {}))  # nosec - digits/operators only
        except Exception:
            return None
    return None


def audit_r1(hip_src: str) -> List[Tuple[str, str]]:
    errs: List[Tuple[str, str]] = []
    clean = strip_comments(hip_src)

    known_consts: dict = {"kFastDf2TopBlocks": 64, "kFastDf2TopPartThreads": 32}
    for name, val in (
        ("kFastDf2TopBlocks", 64),
        ("kFastDf2TopPartThreads", 32),
        ("kFastDf2TopCands", 1024),
    ):
        got = _const_int_value(clean, name, known_consts)
        if got != val:
            errs.append(("R1_TOPK16_CONST_MISSING", f"constant `{name}` expected {val}, got {got}"))

    fn = extract_function(clean, "fast_df2_topk16_part_kernel")
    if fn is None:
        errs.append(("R1_TOPK16_PART_MISSING", "fast_df2_topk16_part_kernel not found"))
        return errs

    # --- X17-A / X16-A hot-loop compatibility (must not silently regress the register filter) ---
    if not re.search(
        r"#\s*pragma\s+unroll\s+1\s*\n\s*for\s*\(\s*int\s+j\s*=\s*0\s*;\s*j\s*<\s*16\s*;\s*\+\+j\s*\)",
        fn,
    ):
        errs.append(("R1_TOPK16_X17A_CONTRACT_MISSING", "missing `#pragma unroll 1 for (int j = 0; j < 16; ++j)` insertion loop"))
    norm = re.sub(r"\s+", "", fn)
    if "consider(vals[lane4]" not in norm:
        errs.append(("R1_TOPK16_X17A_CONTRACT_MISSING", "missing float4 single-instance `consider(vals[lane4], ...)` call"))
    if re.search(r"consider\s*\(\s*v4\s*\.", fn):
        errs.append(("R1_TOPK16_X17A_CONTRACT_MISSING", "float4 scan expanded 4x consider(v4.*), breaking x17a contract"))
    for sym in ("thresh_v", "thresh_i", "fast_df2_better_cand"):
        if sym not in fn:
            errs.append(("R1_TOPK16_X17A_CONTRACT_MISSING", f"missing x17a symbol `{sym}`"))

    # --- Tail barrier elimination: <=2 total barriers, none inside any loop ---
    nb = count_syncthreads(fn)
    if nb < 1 or nb > 2:
        errs.append(("R1_TOPK16_BARRIER_LOOP_DETECTED", f"expected 1..2 total __syncthreads() in topk16_part, got {nb}"))
    if has_loop_syncthreads(fn):
        errs.append(("R1_TOPK16_BARRIER_LOOP_DETECTED", "__syncthreads() appears inside a loop in topk16_part"))

    # --- Shared k-way merge state (zero local stack arrays > 8 elems) ---
    if not re.search(r"__shared__\s+(?:uint8_t|unsigned\s+char|char)\s+s_head\s*\[", fn):
        errs.append(("R1_TOPK16_MERGE_SHARED_MISSING", "missing `__shared__ uint8_t s_head[kFastDf2TopPartThreads]`"))
    for lm in re.finditer(r"(?<!__shared__\s)(?:const\s+)?(?:float|int32_t|uint32_t|int|uint8_t)\s+([A-Za-z_]\w*)\s*\[\s*(\d+)\s*\]", fn):
        if int(lm.group(2)) > 8:
            errs.append(("R1_TOPK16_MERGE_SHARED_MISSING", f"large local stack array `{lm.group(0)}` forbidden"))

    # After the final syncthreads the tid==0 k-way merge must use s_head + fast_df2_better_cand.
    sync_pos = [m.start() for m in re.finditer(r"\b__syncthreads\s*\(", fn)]
    if sync_pos:
        tail = fn[sync_pos[-1] :]
        if "s_head" not in tail or "fast_df2_better_cand" not in tail:
            errs.append(("R1_TOPK16_MERGE_SHARED_MISSING", "post-barrier k-way merge missing s_head or fast_df2_better_cand"))
        if not re.search(r"if\s*\(\s*tid\s*==\s*0\s*\)", tail):
            errs.append(("R1_TOPK16_MERGE_SHARED_MISSING", "post-barrier serial 32-way merge must run under `if (tid == 0)`"))

    # --- -INFINITY -> cidx -1 guard ---
    if not re.search(r"==\s*-INFINITY\s*\)\s*\?\s*-1\s*:", fn):
        errs.append(("R1_TOPK16_NEGINF_GUARD_MISSING", "missing `cidx = (val == -INFINITY) ? -1 : token` guard"))

    # --- Forbidden MUSA constructs ---
    if re.search(r"__shfl|atomic", fn):
        errs.append(("R1_TOPK16_SHFL_ATOMIC_FORBIDDEN", "topk16_part must not use __shfl* or atomic*"))

    # --- SMEM budget (old 4484 B; new <=4160 B) ---
    sm = smem_bytes(fn)
    if sm > 4160:
        errs.append(("R1_TOPK16_SMEM_OVER_BUDGET", f"topk16_part SMEM={sm} B > 4160 B"))
    return errs


# ---------------------------------------------------------------------------
# R2 static audit: topk16_merge_kernel + select_kernel
# ---------------------------------------------------------------------------

def _extract_if_block(fn: str, cond_re: str) -> Optional[str]:
    m = re.search(cond_re, fn)
    if not m:
        return None
    j = m.end()
    while j < len(fn) and fn[j].isspace():
        j += 1
    if j < len(fn) and fn[j] == "{":
        rb = find_matching(fn, j, "{", "}")
        return fn[j + 1 : rb] if rb > j else None
    semi = fn.find(";", j)
    return fn[j : semi + 1] if semi >= 0 else None


def audit_r2(hip_src: str) -> List[Tuple[str, str]]:
    errs: List[Tuple[str, str]] = []
    clean = strip_comments(hip_src)

    # ---- topk16 merge kernel ----
    mfn = extract_function(clean, "fast_df2_topk16_merge_kernel")
    if mfn is None:
        errs.append(("R2_MERGE_MISSING", "fast_df2_topk16_merge_kernel not found"))
    else:
        if "fast_df2_better_cand" not in mfn:
            errs.append(("R2_MERGE_TIE_ORDER_MISSING", "merge kernel missing fast_df2_better_cand"))
        if "prev_v" not in mfn or "prev_id" not in mfn:
            errs.append(("R2_MERGE_TIE_ORDER_MISSING", "merge kernel missing prev_v/prev_id tie tracking"))
        if not re.search(r"(?<![<>=!])>\s*prev_id\b", mfn):
            errs.append(("R2_MERGE_TIE_ORDER_MISSING", "merge kernel must preserve `idx > prev_id` strict tie advance"))
        if not re.search(r"==\s*-INFINITY\s*\)\s*\?\s*0\s*:", mfn):
            errs.append(("R2_MERGE_NEGINF_TOK_GUARD_MISSING", "merge kernel missing `(wv == -INFINITY) ? 0 : wi` guard"))

        # No full 8-step tree reduction (st=128..1 / >0)
        st_loops = list(re.finditer(
            r"for\s*\(\s*int\s+st\s*=\s*(\d+)\s*;\s*st\s*(>=|>)\s*(\d+)\s*;\s*st\s*>>=\s*1\s*\)",
            mfn,
        ))
        full_tree = False
        for sm in st_loops:
            op = sm.group(2)
            stop = int(sm.group(3))
            # With st starting at 128: `st > 8` -> 16 winners; `st > 16` -> 32; `st >= 16` -> 16.
            # Anything stopping at <=8 (`st > 4` -> 8 winners, `st > 0` -> 1) is full 8-step regression.
            limit = 8 if op == ">" else 16
            if stop < limit:
                full_tree = True
        if full_tree:
            errs.append(("R2_MERGE_FULL_TREE_REDUCTION", "merge kernel still performs full 8-step tree reduction (must stop at 32 or 16 winners)"))
        if re.search(r"for\s*\(\s*int\s+st\s*=\s*128\s*;\s*st\s*>\s*0\s*;", mfn):
            errs.append(("R2_MERGE_FULL_TREE_REDUCTION", "merge kernel regressed to `st = 128; st > 0` full tree"))

        tid0 = _extract_if_block(mfn, r"if\s*\(\s*tid\s*==\s*0\s*\)")
        if tid0 is None:
            errs.append(("R2_MERGE_SCAN_MISSING", "merge kernel missing `if (tid == 0)` final serial scan"))
        else:
            if not re.search(r"for\s*\(\s*int\s+\w+\s*=\s*(?:1|0)\s*;\s*\w+\s*<\s*(?:16|32|64)\s*;", tid0):
                errs.append(("R2_MERGE_SCAN_MISSING", "tid==0 block missing bounded serial scan over 16..64 reduced winners"))
            if not re.search(r"\b(?:s_red_v|s_red_i|s_win_v|s_win_i|s_best)\b", tid0):
                errs.append(("R2_MERGE_SCAN_MISSING", "tid==0 scan does not read reduced shared arrays"))

    # ---- select kernel ----
    sfn = extract_function(clean, "fast_df2_select_kernel")
    if sfn is None:
        errs.append(("R2_SELECT_MISSING", "fast_df2_select_kernel not found"))
    else:
        if not re.search(r"__launch_bounds__\s*\(\s*256\s*,\s*4\s*\)", sfn):
            errs.append(("R2_SELECT_16WAY_GROUPING_MISSING", "select kernel missing __launch_bounds__(256, 4)"))
        if not re.search(r"if\s*\(\s*rank\s*!=\s*256\s*\)\s*return\s*;", sfn):
            errs.append(("R2_SELECT_16WAY_GROUPING_MISSING", "select kernel missing `if (rank != 256) return;` guard"))
        if re.search(r"__shfl|atomic", sfn):
            errs.append(("R2_SELECT_SHFL_FORBIDDEN", "select kernel must not use __shfl* or atomic*"))

        # 16 candidate groups x 16 lanes: j = tid >> 4, lane = tid & 15, stride-16 dot loop
        has_jgrp = re.search(r"(?:tid\s*>>\s*4|tid\s*/\s*16)", sfn) is not None
        has_lane = re.search(r"(?:tid\s*&\s*15|tid\s*&\s*0x[fF]|tid\s*%\s*16)", sfn) is not None
        has_stride16 = re.search(r"<\s*256\s*;\s*[^)]*\+=\s*16\b", sfn) is not None
        if not (has_jgrp and has_lane and has_stride16):
            errs.append(("R2_SELECT_16WAY_GROUPING_MISSING",
                         "select kernel must implement 16 groups x 16 lanes (tid>>4, tid&15) with stride-16 256-dim accumulation"))

        # Must NOT regress to old serial 16-candidate loop with 256->1 st=128 tree reduction.
        if re.search(r"for\s*\(\s*int\s+st\s*=\s*128\s*;\s*st\s*>\s*0\s*;\s*st\s*>>=\s*1\s*\)", sfn):
            errs.append(("R2_SELECT_SERIAL_REDUCTION_REGRESSION", "select kernel regressed to st=128..1 serial 256->1 tree reduction"))
        if re.search(r"for\s*\(\s*int\s+j\s*=\s*0\s*;\s*j\s*<\s*16\s*;\s*\+\+j\s*\)\s*\{[^}]*succ_cb", sfn, re.S):
            errs.append(("R2_SELECT_SERIAL_REDUCTION_REGRESSION", "select kernel regressed to serial j=0..15 succ_cb dot-product loop"))

        # Softcap preserved
        if not re.search(r"softcap\s*>\s*0\.0f", sfn) or "softcap" not in sfn or "tanhf" not in sfn:
            errs.append(("R2_SELECT_SOFTCAP_MISSING", "select kernel missing softcap > 0.0f / tanhf scaling guard"))

        # Anchor guard: clamp a < 0 || a >= vocab_size to 0
        anchor_guard = (
            re.search(r"if\s*\(\s*a\s*<\s*0\s*\|\|[^;{}]*vocab_size\s*\)\s*\{?\s*a\s*=\s*0\s*;", sfn) is not None
            or re.search(r"if\s*\(\s*[^;{}]*vocab_size[^;{}]*\)\s*\{?\s*a\s*=\s*0\s*;", sfn) is not None
        )
        if "anchor_tok" not in sfn or not anchor_guard:
            errs.append(("R2_SELECT_ANCHOR_GUARD_MISSING", "select kernel missing anchor_tok `<0 || >=vocab_size -> 0` clamp guard"))

        # Valid token bounds guard: single combined `valid = (... >= 0) && (... < vocab_size)` condition.
        norm_s = re.sub(r"\s+", " ", sfn)
        valid_guard = re.search(
            r"(?:const\s+)?bool\s+\w+\s*=\s*\(?[^;]*>=\s*0[^;]*&&[^;]*<[^;]*vocab_size"
            r"|(?:const\s+)?bool\s+\w+\s*=\s*\(?[^;]*<[^;]*vocab_size[^;]*&&[^;]*>=\s*0",
            norm_s,
        )
        if not valid_guard:
            errs.append(("R2_SELECT_BOUNDS_GUARD_MISSING",
                         "select kernel missing token bounds guard (`valid = (tj >= 0) && (tj < vocab_size)`)"))

        if "out_tok[" not in sfn or "out_prob[" not in sfn or "s_prev" not in sfn:
            errs.append(("R2_SELECT_16WAY_GROUPING_MISSING", "select kernel missing out_tok/out_prob/s_prev writes"))

        sm = smem_bytes(sfn)
        if sm > 2560:
            errs.append(("R2_SELECT_SMEM_OVER_BUDGET", f"select kernel SMEM={sm} B > 2560 B"))

    return errs


# ---------------------------------------------------------------------------
# R3 standalone C++20 behavioral oracles
# ---------------------------------------------------------------------------

ORACLE_CPP = r"""
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <vector>

static constexpr int kBlocks = 64;
static constexpr int kThreads = 32;
static constexpr int kCands = kBlocks * 16;

struct alignas(16) float4 { float x, y, z, w; };

static inline bool better_cand(float va, int32_t ia, float vb, int32_t ib) {
    return (va > vb) || (va == vb && ia < ib);
}

// Exact simulation of the contracted 1-barrier 32-way k-way merge part kernel.
static void part_new(const float* logits, int64_t n_vocab,
                     float* cval, int32_t* cidx) {
    const int64_t cs = (n_vocab + kBlocks - 1) / kBlocks;
    for (int blk = 0; blk < kBlocks; ++blk) {
        const int64_t c0 = (int64_t)blk * cs;
        const int64_t c1 = (c0 + cs < n_vocab) ? (c0 + cs) : n_vocab;
        float sv[kThreads][16];
        int32_t si[kThreads][16];
        for (int tid = 0; tid < kThreads; ++tid) {
            for (int j = 0; j < 16; ++j) { sv[tid][j] = -INFINITY; si[tid][j] = 0x7fffffff; }
            float thresh_v = -INFINITY;
            int32_t thresh_i = 0x7fffffff;
            auto consider = [&](float v, int32_t id) {
                if (!better_cand(v, id, thresh_v, thresh_i)) return;
                float cv = v;
                int32_t ci = id;
                #pragma unroll 1
                for (int j = 0; j < 16; ++j) {
                    if (better_cand(cv, ci, sv[tid][j], si[tid][j])) {
                        const float tv = sv[tid][j];
                        const int32_t ti = si[tid][j];
                        sv[tid][j] = cv; si[tid][j] = ci;
                        cv = tv; ci = ti;
                    }
                }
                thresh_v = sv[tid][15];
                thresh_i = si[tid][15];
            };
            if (c0 < c1) {
                const float* lrow = logits;
                const int64_t a0 = (c0 + 3) & ~int64_t(3);
                const int64_t a1 = c1 & ~int64_t(3);
                const bool aligned_row = ((reinterpret_cast<uintptr_t>(lrow) & 15u) == 0u) && (a0 < a1);
                if (aligned_row) {
                    for (int64_t i = c0 + tid; i < a0; i += kThreads) consider(lrow[i], (int32_t)i);
                    const float4* lrow4 = reinterpret_cast<const float4*>(lrow);
                    const int64_t q0 = a0 >> 2;
                    const int64_t q1 = a1 >> 2;
                    for (int64_t q = q0 + tid; q < q1; q += kThreads) {
                        const float4 v4 = lrow4[q];
                        const int32_t base_id = (int32_t)(q << 2);
                        const float vals[4] = {v4.x, v4.y, v4.z, v4.w};
                        #pragma unroll 1
                        for (int lane4 = 0; lane4 < 4; ++lane4) consider(vals[lane4], base_id + lane4);
                    }
                    for (int64_t i = a1 + tid; i < c1; i += kThreads) consider(lrow[i], (int32_t)i);
                } else {
                    for (int64_t i = c0 + tid; i < c1; i += kThreads) consider(lrow[i], (int32_t)i);
                }
            }
        }
        uint8_t s_head[kThreads] = {};
        for (int k = 0; k < 16; ++k) {
            float wv = -INFINITY;
            int32_t wi = 0x7fffffff;
            int win_t = -1;
            for (int t = 0; t < kThreads; ++t) {
                const int hd = int(s_head[t]);
                const float cv = (hd < 16) ? sv[t][hd] : -INFINITY;
                const int32_t ci = (hd < 16) ? si[t][hd] : 0x7fffffff;
                if (better_cand(cv, ci, wv, wi)) { wv = cv; wi = ci; win_t = t; }
            }
            if (win_t >= 0) ++s_head[win_t];
            const size_t o = (size_t)blk * 16u + (size_t)k;
            cval[o] = wv;
            cidx[o] = (wv == -INFINITY) ? -1 : wi;
        }
    }
}

// Exact simulation of the contracted reduced-barrier merge kernel (256->32->tid0 scan).
static void merge_new(const float* cval, const int32_t* cidx, int rows,
                      float* val, int32_t* tok) {
    for (int row = 0; row < rows; ++row) {
        float sv[kCands];
        int32_t si[kCands];
        for (int i = 0; i < kCands; ++i) {
            sv[i] = cval[(size_t)row * (size_t)kCands + (size_t)i];
            si[i] = cidx[(size_t)row * (size_t)kCands + (size_t)i];
        }
        float prev_v = INFINITY;
        int32_t prev_id = -1;
        for (int k = 0; k < 16; ++k) {
            float red_v[256];
            int32_t red_i[256];
            for (int tid = 0; tid < 256; ++tid) {
                float bv = -INFINITY;
                int32_t bi = 0x7fffffff;
                for (int i = tid; i < kCands; i += 256) {
                    const int32_t idx = si[i];
                    if (idx < 0) continue;
                    const float v = sv[i];
                    if (!((v < prev_v) || (v == prev_v && idx > prev_id))) continue;
                    if (better_cand(v, idx, bv, bi)) { bv = v; bi = idx; }
                }
                red_v[tid] = bv;
                red_i[tid] = bi;
            }
            for (int st = 128; st >= 32; st >>= 1) {
                for (int tid = 0; tid < st; ++tid) {
                    if (better_cand(red_v[tid + st], red_i[tid + st], red_v[tid], red_i[tid])) {
                        red_v[tid] = red_v[tid + st];
                        red_i[tid] = red_i[tid + st];
                    }
                }
            }
            float wv = -INFINITY;
            int32_t wi = 0x7fffffff;
            for (int i = 0; i < 32; ++i) {
                if (better_cand(red_v[i], red_i[i], wv, wi)) { wv = red_v[i]; wi = red_i[i]; }
            }
            val[(size_t)row * 16u + (size_t)k] = wv;
            tok[(size_t)row * 16u + (size_t)k] = (wv == -INFINITY) ? 0 : wi;
            prev_v = wv;
            prev_id = wi;
        }
    }
}

static void ref_topk(const float* logits, int64_t n_vocab, float* val, int32_t* tok) {
    std::vector<std::pair<float, int32_t>> cand;
    for (int64_t i = 0; i < n_vocab; ++i) {
        const float v = logits[i];
        if (v == -INFINITY) continue; // kernel maps -INF part winners to cidx=-1 (skipped in merge)
        cand.push_back({v, (int32_t)i});
    }
    const size_t keep = std::min<size_t>(16u, cand.size());
    std::partial_sort(cand.begin(), cand.begin() + keep, cand.end(),
        [](const auto& a, const auto& b) {
            return better_cand(a.first, a.second, b.first, b.second);
        });
    for (int k = 0; k < 16; ++k) {
        if ((size_t)k < keep) { val[k] = cand[k].first; tok[k] = cand[k].second; }
        else { val[k] = -INFINITY; tok[k] = 0; }
    }
}

static bool fbits_equal(float a, float b) {
    uint32_t ua = 0, ub = 0;
    std::memcpy(&ua, &a, sizeof(float));
    std::memcpy(&ub, &b, sizeof(float));
    return ua == ub;
}

static void fill_pattern(std::vector<float>& buf, int64_t n, int pat) {
    for (int64_t i = 0; i < n; ++i) {
        if (pat == 0) {
            buf[i] = (float)(std::sin(double(i) * 0.12345) * 10.0 + std::cos(double(i) * 0.037));
        } else if (pat == 1) {
            // heavy ties, negatives and zeros
            buf[i] = (float)(((int)((i * 37) % 13)) - 6);
        } else if (pat == 2) {
            buf[i] = -INFINITY;
        } else if (pat == 3) {
            if (i % 13 == 0) buf[i] = -INFINITY;
            else if (i % 17 == 0) buf[i] = INFINITY;
            else buf[i] = (i % 2) ? 1.0e30f : ((i % 3) ? -2.5e-30f : -7.0f - (float)(i % 23));
        } else {
            buf[i] = -10.0f;
        }
    }
}

static bool run_topk_cases() {
    struct Case { int64_t n; int pat; int offset; const char* name; };
    const Case cases[] = {
        {17,    1, 0, "n17_ties"},
        {64,    2, 0, "n64_all_neg_inf"},
        {1024,  0, 1, "n1024_random_unaligned"},
        {5000,  1, 1, "n5000_ties_unaligned"},
        {16384, 3, 0, "n16384_mixed_inf_extreme"},
        {16384, 2, 0, "n16384_all_neg_inf"},
        {32768, 4, 0, "n32768_single_thread_top16"},
    };
    for (const auto& tc : cases) {
        std::vector<float> raw((size_t)tc.n + (size_t)tc.offset + 4, 0.0f);
        float* logits = raw.data() + tc.offset;
        fill_pattern(raw, (int64_t)raw.size(), tc.pat);
        if (tc.pat == 4) {
            // n=32768 -> cs=512 -> block0 tid=5 owns indices 5,37,69,...,485 (exactly 16 items).
            for (int m = 0; m < 16; ++m) logits[5 + 32 * m] = 100.0f + (float)(15 - m);
        }
        std::vector<float> cval((size_t)kCands, 0.0f);
        std::vector<int32_t> cidx((size_t)kCands, 0);
        std::vector<float> got_v(16, 0.0f), exp_v(16, 0.0f);
        std::vector<int32_t> got_i(16, 0), exp_i(16, 0);
        part_new(logits, tc.n, cval.data(), cidx.data());
        merge_new(cval.data(), cidx.data(), 1, got_v.data(), got_i.data());
        ref_topk(logits, tc.n, exp_v.data(), exp_i.data());
        for (int k = 0; k < 16; ++k) {
            if (!fbits_equal(got_v[k], exp_v[k]) || got_i[k] != exp_i[k]) {
                std::printf("TOPK_CASE_FAIL %s k=%d got=(%.9g,%d) exp=(%.9g,%d)\n",
                            tc.name, k, got_v[k], got_i[k], exp_v[k], exp_i[k]);
                return false;
            }
        }
    }
    std::printf("TOPK16_ALL_OK\n");
    return true;
}

// ---------------------------------------------------------------------------
// Select kernel oracle: original serial 16-candidate ref vs 16x16 parallel new
// ---------------------------------------------------------------------------

static inline float u16_to_f32(uint16_t h) {
    uint32_t u = (uint32_t)h << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

static inline uint16_t f32_to_u16(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return (uint16_t)(u >> 16);
}

static void select_ref(const float* hp, const float* unary, const int32_t* tok,
                       const uint16_t* pred_cb, const uint16_t* succ_cb,
                       int rank, int rows, int64_t vocab_size,
                       float out_mult, float softcap, int32_t anchor_tok,
                       int32_t* out_tok, float* out_prob) {
    if (rank != 256) return;
    float s_vp[256], s_red[256], s_sc[16];
    int32_t s_prev = anchor_tok;
    if (s_prev < 0 || (int64_t)s_prev >= vocab_size) s_prev = 0;
    for (int i = 0; i < rows; ++i) {
        const int32_t prev = s_prev;
        for (int tid = 0; tid < 256; ++tid) {
            const float pv = u16_to_f32(pred_cb[(size_t)prev * 256u + (size_t)tid]);
            s_vp[tid] = pv * hp[(size_t)i * 256u + (size_t)tid];
        }
        for (int j = 0; j < 16; ++j) {
            const int32_t tj = tok[(size_t)i * 16u + (size_t)j];
            const bool valid = (tj >= 0) && ((int64_t)tj < vocab_size);
            for (int tid = 0; tid < 256; ++tid) {
                float prod = 0.0f;
                if (valid) {
                    const float sv = u16_to_f32(succ_cb[(size_t)tj * 256u + (size_t)tid]);
                    prod = sv * s_vp[tid];
                }
                s_red[tid] = prod;
            }
            for (int st = 128; st > 0; st >>= 1) {
                for (int tid = 0; tid < st; ++tid) s_red[tid] += s_red[tid + st];
            }
            float sc = valid ? (unary[(size_t)i * 16u + (size_t)j] * out_mult + s_red[0]) : -INFINITY;
            if (valid && softcap > 0.0f) sc = softcap * std::tanh(sc / softcap);
            s_sc[j] = sc;
        }
        int bj = 0;
        float bv = s_sc[0];
        for (int j = 1; j < 16; ++j) {
            const int32_t tj = tok[(size_t)i * 16u + (size_t)j];
            const int32_t bj_tok = tok[(size_t)i * 16u + (size_t)bj];
            if (s_sc[j] > bv || (s_sc[j] == bv && tj < bj_tok)) { bv = s_sc[j]; bj = j; }
        }
        float z = 0.0f;
        for (int j = 0; j < 16; ++j) {
            if (s_sc[j] != -INFINITY) z += std::exp(s_sc[j] - bv);
        }
        const int32_t ot = tok[(size_t)i * 16u + (size_t)bj];
        out_tok[i] = ot;
        out_prob[i] = (z > 0.0f) ? (1.0f / z) : 0.0f;
        s_prev = (ot >= 0 && (int64_t)ot < vocab_size) ? ot : 0;
    }
}

static void select_new_16x16(const float* hp, const float* unary, const int32_t* tok,
                             const uint16_t* pred_cb, const uint16_t* succ_cb,
                             int rank, int rows, int64_t vocab_size,
                             float out_mult, float softcap, int32_t anchor_tok,
                             int32_t* out_tok, float* out_prob) {
    if (rank != 256) return;
    float s_vp[256], s_red[256], s_sc[16];
    int32_t s_prev = anchor_tok;
    if (s_prev < 0 || (int64_t)s_prev >= vocab_size) s_prev = 0;
    for (int i = 0; i < rows; ++i) {
        const int32_t prev = s_prev;
        for (int tid = 0; tid < 256; ++tid) {
            const float pv = u16_to_f32(pred_cb[(size_t)prev * 256u + (size_t)tid]);
            s_vp[tid] = pv * hp[(size_t)i * 256u + (size_t)tid];
        }
        for (int tid = 0; tid < 256; ++tid) {
            const int j = tid >> 4;
            const int lane = tid & 15;
            const int32_t tj = tok[(size_t)i * 16u + (size_t)j];
            const bool valid = (tj >= 0) && ((int64_t)tj < vocab_size);
            float sum = 0.0f;
            if (valid) {
                for (int d = lane; d < 256; d += 16) {
                    sum += u16_to_f32(succ_cb[(size_t)tj * 256u + (size_t)d]) * s_vp[d];
                }
            }
            s_red[tid] = sum;
        }
        for (int j = 0; j < 16; ++j) {
            float lane_val[16];
            for (int l = 0; l < 16; ++l) lane_val[l] = s_red[j * 16 + l];
            for (int st = 8; st > 0; st >>= 1) {
                for (int l = 0; l < st; ++l) lane_val[l] += lane_val[l + st];
            }
            const int32_t tj = tok[(size_t)i * 16u + (size_t)j];
            const bool valid = (tj >= 0) && ((int64_t)tj < vocab_size);
            float sc = valid ? (unary[(size_t)i * 16u + (size_t)j] * out_mult + lane_val[0]) : -INFINITY;
            if (valid && softcap > 0.0f) sc = softcap * std::tanh(sc / softcap);
            s_sc[j] = sc;
        }
        int bj = 0;
        float bv = s_sc[0];
        for (int j = 1; j < 16; ++j) {
            const int32_t tj = tok[(size_t)i * 16u + (size_t)j];
            const int32_t bj_tok = tok[(size_t)i * 16u + (size_t)bj];
            if (s_sc[j] > bv || (s_sc[j] == bv && tj < bj_tok)) { bv = s_sc[j]; bj = j; }
        }
        float z = 0.0f;
        for (int j = 0; j < 16; ++j) {
            if (s_sc[j] != -INFINITY) z += std::exp(s_sc[j] - bv);
        }
        const int32_t ot = tok[(size_t)i * 16u + (size_t)bj];
        out_tok[i] = ot;
        out_prob[i] = (z > 0.0f) ? (1.0f / z) : 0.0f;
        s_prev = (ot >= 0 && (int64_t)ot < vocab_size) ? ot : 0;
    }
}

static bool run_select_cases() {
    const int64_t V = 257;
    const int max_rows = 7;
    std::vector<uint16_t> pred_cb((size_t)V * 256u), succ_cb((size_t)V * 256u);
    for (size_t i = 0; i < pred_cb.size(); ++i) {
        pred_cb[i] = f32_to_u16(0.25f + 0.5f * (float)std::sin((double)i * 0.0137));
        succ_cb[i] = f32_to_u16(-0.4f + 0.8f * (float)std::cos((double)i * 0.0173));
    }
    std::vector<float> hp((size_t)max_rows * 256u);
    std::vector<float> unary((size_t)max_rows * 16u);
    for (size_t i = 0; i < hp.size(); ++i) hp[i] = 1.0f + 0.2f * (float)std::sin((double)i * 0.031);
    for (size_t i = 0; i < unary.size(); ++i) unary[i] = 0.1f * (float)std::cos((double)i * 0.071);

    struct RowCase { int rows; float softcap; int32_t anchor; const char* name; };
    const RowCase rcs[] = {
        {1, 0.0f, -5, "r1_soft0_badanchor"},
        {4, 30.0f, 256, "r4_soft30_lasttok"},
        {7, 0.0f, 0, "r7_soft0_anchor0"},
        {7, 30.0f, 100000, "r7_soft30_hugeanchor"},
    };
    for (const auto& rc : rcs) {
        std::vector<int32_t> tok((size_t)max_rows * 16u);
        for (int r = 0; r < max_rows; ++r) {
            for (int j = 0; j < 16; ++j) {
                int32_t v = (r * 31 + j * 17 + 3) % 257;
                if (j == 3) v = -1;
                if (j == 9) v = 257;
                if (j == 12) v = 9999;
                tok[(size_t)r * 16u + (size_t)j] = v;
            }
        }
        std::vector<int32_t> got_t(rc.rows, 999), exp_t(rc.rows, 999);
        std::vector<float> got_p(rc.rows, 999.0f), exp_p(rc.rows, 999.0f);
        select_ref(hp.data(), unary.data(), tok.data(), pred_cb.data(), succ_cb.data(),
                   256, rc.rows, V, 0.75f, rc.softcap, rc.anchor, exp_t.data(), exp_p.data());
        select_new_16x16(hp.data(), unary.data(), tok.data(), pred_cb.data(), succ_cb.data(),
                         256, rc.rows, V, 0.75f, rc.softcap, rc.anchor, got_t.data(), got_p.data());
        for (int r = 0; r < rc.rows; ++r) {
            if (got_t[r] != exp_t[r]) {
                std::printf("SELECT_TOK_FAIL %s row=%d got=%d exp=%d\n", rc.name, r, got_t[r], exp_t[r]);
                return false;
            }
            const float diff = std::fabs(got_p[r] - exp_p[r]);
            if (diff > 1e-5f * std::max(1.0f, std::fabs(exp_p[r]))) {
                std::printf("SELECT_PROB_FAIL %s row=%d got=%.8g exp=%.8g diff=%.3g\n",
                            rc.name, r, got_p[r], exp_p[r], diff);
                return false;
            }
        }
    }

    // Tie-break and all-invalid adversarial case: all succ_cb=0, unary equal -> zero scores.
    std::vector<int32_t> tok_tie((size_t)max_rows * 16u, -1);
    const int32_t row0[16] = {60, 5, 77, 3, 90, 2, -1, 257, 8, 6, 4, 1, 0, 256, 100, 50};
    for (int j = 0; j < 16; ++j) tok_tie[j] = row0[j];
    // Row 1: all invalid.
    for (int j = 0; j < 16; ++j) tok_tie[16 + j] = (j % 2) ? -1 : 1000 + j;
    std::vector<int32_t> got_t(4, 999), exp_t(4, 999);
    std::vector<float> got_p(4, 999.0f), exp_p(4, 999.0f);
    std::vector<uint16_t> zero_cb(pred_cb.size(), 0);
    std::vector<float> zero_unary(4 * 16, 0.5f);
    select_ref(hp.data(), zero_unary.data(), tok_tie.data(), pred_cb.data(), zero_cb.data(),
               256, 4, V, 0.75f, 0.0f, 0, exp_t.data(), exp_p.data());
    select_new_16x16(hp.data(), zero_unary.data(), tok_tie.data(), pred_cb.data(), zero_cb.data(),
                     256, 4, V, 0.75f, 0.0f, 0, got_t.data(), got_p.data());
    for (int r = 0; r < 4; ++r) {
        if (got_t[r] != exp_t[r]) {
            std::printf("SELECT_TIE_FAIL row=%d got=%d exp=%d\n", r, got_t[r], exp_t[r]);
            return false;
        }
        const float diff = std::fabs(got_p[r] - exp_p[r]);
        if (diff > 1e-5f * std::max(1.0f, std::fabs(exp_p[r]))) {
            std::printf("SELECT_TIE_PROB_FAIL row=%d got=%.8g exp=%.8g\n", r, got_p[r], exp_p[r]);
            return false;
        }
    }
    // Explicit expected tie-break row0 (all valid scores equal -> smallest valid token id = 0? row0 includes 0! -> 0)
    // Ensure both equal; and row1 all invalid -> out_tok = tok[16] = -1, prob = 0.0f.
    if (got_t[0] != 0 || got_t[1] != -1 || got_p[1] != 0.0f) {
        std::printf("SELECT_TIE_EXPECT_FAIL got0=%d got1=%d prob1=%.8g\n", got_t[0], got_t[1], got_p[1]);
        return false;
    }

    // rank != 256 early-out must not write outputs.
    std::vector<int32_t> canary_t(3, 777);
    std::vector<float> canary_p(3, 42.0f);
    select_new_16x16(hp.data(), unary.data(), tok_tie.data(), pred_cb.data(), succ_cb.data(),
                     128, 3, V, 0.75f, 0.0f, 0, canary_t.data(), canary_p.data());
    if (canary_t[0] != 777 || canary_p[0] != 42.0f) {
        std::printf("SELECT_RANK_GUARD_FAIL\n");
        return false;
    }
    std::printf("SELECT_ALL_OK\n");
    return true;
}

int main() {
    if (!run_topk_cases()) return 1;
    if (!run_select_cases()) return 1;
    return 0;
}
"""


def compile_oracle() -> pathlib.Path:
    digest = hashlib.sha256(ORACLE_CPP.encode("utf-8")).hexdigest()[:16]
    src_p = CACHE_DIR / f"x20e_oracle_{digest}.cpp"
    bin_p = CACHE_DIR / f"x20e_oracle_{digest}.bin"
    if not bin_p.exists():
        src_p.write_text(ORACLE_CPP, encoding="utf-8")
        res = subprocess.run(
            [
                "g++", "-std=c++20", "-O2",
                "-fsanitize=undefined", "-fno-sanitize-recover=all",
                "-o", str(bin_p), str(src_p),
            ],
            capture_output=True, text=True,
        )
        if res.returncode != 0:
            raise AssertionError(f"g++ compile failed:\n{res.stderr}\n{res.stdout}")
    return bin_p


def run_oracle() -> Tuple[bool, str]:
    try:
        exe = compile_oracle()
    except AssertionError as exc:
        return False, str(exc)
    r = subprocess.run([str(exe)], capture_output=True, text=True, timeout=120)
    if r.returncode != 0 or "TOPK16_ALL_OK" not in r.stdout or "SELECT_ALL_OK" not in r.stdout:
        return False, f"rc={r.returncode}\nstdout={r.stdout}\nstderr={r.stderr}"
    return True, ""


# ---------------------------------------------------------------------------
# R4 adversarial single-fault mutants
# ---------------------------------------------------------------------------

def _replace_in_fn(clean: str, fn_name: str, transform, tag: str) -> str:
    fn = extract_function(clean, fn_name)
    if fn is None:
        raise AssertionError(f"{tag}: target function {fn_name} not found")
    new_fn = transform(fn)
    if new_fn == fn:
        raise AssertionError(f"{tag}: mutation regex failed to match live {fn_name}")
    return clean.replace(fn, new_fn, 1)


def run_mutants(hip_src: str) -> List[str]:
    clean = strip_comments(hip_src)
    fails: List[str] = []

    def expect(name: str, mutated: str, audit_fn, code: str) -> None:
        errs = audit_fn(mutated)
        codes = [c for c, _ in errs]
        if code not in codes:
            fails.append(f"MUTANT SURVIVED {name}: expected {code}, got {codes}")
        elif len(codes) != 1:
            # Multiple codes are acceptable only if all stem from the same fault? Require at least the exact
            # expected code; extra cascading codes indicate the mutation was not single-fault.
            if any(c != code for c in codes):
                fails.append(f"MUTANT MULTI-ERROR {name}: expected only {code}, got {codes}")

    def add_after_body_open(fn: str, snippet: str) -> str:
        i = fn.find("{")
        if i < 0:
            return fn
        return fn[: i + 1] + "\n    " + snippet + fn[i + 1 :]

    # M01: reintroduce __syncthreads() inside a loop in topk16_part -> R1_TOPK16_BARRIER_LOOP_DETECTED
    m01 = _replace_in_fn(
        clean, "fast_df2_topk16_part_kernel",
        lambda fn: add_after_body_open(fn, "for (int _mb_loop = 0; _mb_loop < 1; ++_mb_loop) { __syncthreads(); }"),
        "M01",
    )
    expect("M01_PART_LOOP_BARRIER", m01, audit_r1, "R1_TOPK16_BARRIER_LOOP_DETECTED")

    # M02: remove shared s_head declaration -> R1_TOPK16_MERGE_SHARED_MISSING
    def m02_t(fn: str) -> str:
        nf, n = re.subn(
            r"__shared__\s+(?:uint8_t|unsigned\s+char|char)\s+s_head\s*\[[^\]]*\]\s*;",
            "", fn, count=1,
        )
        return nf if n else fn
    m02 = _replace_in_fn(clean, "fast_df2_topk16_part_kernel", m02_t, "M02")
    expect("M02_PART_NO_SHEAD", m02, audit_r1, "R1_TOPK16_MERGE_SHARED_MISSING")

    # M03: drop -INFINITY -> -1 cidx guard -> R1_TOPK16_NEGINF_GUARD_MISSING
    def m03_t(fn: str) -> str:
        nf, n = re.subn(r"(==\s*-INFINITY\s*\)\s*\?\s*)-1(\s*:)", r"\1wi\2", fn, count=1)
        return nf if n else fn
    m03 = _replace_in_fn(clean, "fast_df2_topk16_part_kernel", m03_t, "M03")
    expect("M03_PART_NEGINF_GUARD", m03, audit_r1, "R1_TOPK16_NEGINF_GUARD_MISSING")

    # M04: SMEM bloat over 4160 B -> R1_TOPK16_SMEM_OVER_BUDGET
    m04 = _replace_in_fn(
        clean, "fast_df2_topk16_part_kernel",
        lambda fn: add_after_body_open(fn, "__shared__ float s_x20_bloat[512];"),
        "M04",
    )
    expect("M04_PART_SMEM_BLOAT", m04, audit_r1, "R1_TOPK16_SMEM_OVER_BUDGET")

    # M05: inject __shfl in part kernel -> R1_TOPK16_SHFL_ATOMIC_FORBIDDEN
    m05 = _replace_in_fn(
        clean, "fast_df2_topk16_part_kernel",
        lambda fn: add_after_body_open(fn, "(void)__shfl_xor_sync(0xffffffffu, 1.0f, 1);"),
        "M05",
    )
    expect("M05_PART_SHFL", m05, audit_r1, "R1_TOPK16_SHFL_ATOMIC_FORBIDDEN")

    # M06: break x17a register threshold filter -> R1_TOPK16_X17A_CONTRACT_MISSING
    def m06_t(fn: str) -> str:
        if "thresh_v" not in fn:
            return fn
        return fn.replace("thresh_v", "bad_thv")
    m06 = _replace_in_fn(clean, "fast_df2_topk16_part_kernel", m06_t, "M06")
    expect("M06_PART_X17A_THRESH", m06, audit_r1, "R1_TOPK16_X17A_CONTRACT_MISSING")

    # M07: merge kernel regresses to full st=128..1 8-step tree -> R2_MERGE_FULL_TREE_REDUCTION
    def m07_t(fn: str) -> str:
        nf, n = re.subn(
            r"for\s*\(\s*int\s+st\s*=\s*128\s*;\s*st\s*(>|>=)\s*\d+\s*;\s*st\s*>>=\s*1\s*\)",
            "for (int st = 128; st > 0; st >>= 1)",
            fn, count=1,
        )
        if not n:
            nf, n = re.subn(
                r"for\s*\(\s*int\s+st\s*=\s*128\s*;\s*st\s*>\s*\d+\s*;",
                "for (int st = 128; st > 0;", fn, count=1,
            )
        return nf if n else fn
    m07 = _replace_in_fn(clean, "fast_df2_topk16_merge_kernel", m07_t, "M07")
    expect("M07_MERGE_FULL_TREE", m07, audit_r2, "R2_MERGE_FULL_TREE_REDUCTION")

    # M08: drop -INFINITY -> 0 tok guard in merge -> R2_MERGE_NEGINF_TOK_GUARD_MISSING
    def m08_t(fn: str) -> str:
        nf, n = re.subn(
            r"\(?\s*\w+\s*==\s*-INFINITY\s*\)?\s*\?\s*0\s*:\s*(\w+)",
            r"\1", fn, count=1,
        )
        return nf if n else fn
    m08 = _replace_in_fn(clean, "fast_df2_topk16_merge_kernel", m08_t, "M08")
    expect("M08_MERGE_NEGINF_TOK", m08, audit_r2, "R2_MERGE_NEGINF_TOK_GUARD_MISSING")

    # M09: break merge strict tie order `idx > prev_id` -> `>=` -> R2_MERGE_TIE_ORDER_MISSING
    def m09_t(fn: str) -> str:
        nf, n = re.subn(r"(?<![<>=!])>\s*prev_id\b", ">= prev_id", fn, count=1)
        return nf if n else fn
    m09 = _replace_in_fn(clean, "fast_df2_topk16_merge_kernel", m09_t, "M09")
    expect("M09_MERGE_TIE_ORDER", m09, audit_r2, "R2_MERGE_TIE_ORDER_MISSING")

    # M10: select kernel regresses to st=128 full tree -> R2_SELECT_SERIAL_REDUCTION_REGRESSION
    def m10_t(fn: str) -> str:
        nf, n = re.subn(
            r"for\s*\(\s*int\s+st\s*=\s*\d+\s*;\s*st\s*>\s*\d+\s*;\s*st\s*>>=\s*1\s*\)",
            "for (int st = 128; st > 0; st >>= 1)",
            fn, count=1,
        )
        return nf if n else fn
    m10 = _replace_in_fn(clean, "fast_df2_select_kernel", m10_t, "M10")
    expect("M10_SELECT_SERIAL_REDUCTION", m10, audit_r2, "R2_SELECT_SERIAL_REDUCTION_REGRESSION")

    # M11: delete softcap scaling -> R2_SELECT_SOFTCAP_MISSING
    def m11_t(fn: str) -> str:
        nf, n = re.subn(r"softcap\s*>\s*0\.0f", "false", fn, count=1)
        return nf if n else fn
    m11 = _replace_in_fn(clean, "fast_df2_select_kernel", m11_t, "M11")
    expect("M11_SELECT_NO_SOFTCAP", m11, audit_r2, "R2_SELECT_SOFTCAP_MISSING")

    # M12: break anchor_tok clamp `a = 0;` -> `a = a;` -> R2_SELECT_ANCHOR_GUARD_MISSING
    def m12_t(fn: str) -> str:
        m = re.search(r"if\s*\([^;{}]*vocab_size[^;{}]*\)\s*\{?\s*a\s*=\s*0\s*;", fn)
        if not m:
            return fn
        seg = m.group(0)
        new_seg = re.sub(r"a\s*=\s*0\s*;", "a = a;", seg, count=1)
        return fn.replace(seg, new_seg, 1)
    m12 = _replace_in_fn(clean, "fast_df2_select_kernel", m12_t, "M12")
    expect("M12_SELECT_NO_ANCHOR_CLAMP", m12, audit_r2, "R2_SELECT_ANCHOR_GUARD_MISSING")

    # M13: inject __shfl in select kernel -> R2_SELECT_SHFL_FORBIDDEN
    m13 = _replace_in_fn(
        clean, "fast_df2_select_kernel",
        lambda fn: add_after_body_open(fn, "(void)__shfl_xor_sync(0xffffffffu, 1.0f, 1);"),
        "M13",
    )
    expect("M13_SELECT_SHFL", m13, audit_r2, "R2_SELECT_SHFL_FORBIDDEN")

    # M14: SMEM bloat over 2560 B in select -> R2_SELECT_SMEM_OVER_BUDGET
    m14 = _replace_in_fn(
        clean, "fast_df2_select_kernel",
        lambda fn: add_after_body_open(fn, "__shared__ float s_x20_bloat[512];"),
        "M14",
    )
    expect("M14_SELECT_SMEM_BLOAT", m14, audit_r2, "R2_SELECT_SMEM_OVER_BUDGET")

    # M15: break token bounds guard `>= 0` -> `>= -2147483648` -> R2_SELECT_BOUNDS_GUARD_MISSING
    def m15_t(fn: str) -> str:
        nf, n = re.subn(
            r"(?<![<>!=])(\w+)\s*>=\s*0(?=[^;]*&&[^;]*vocab_size)",
            r"\1 >= -2147483648", fn, count=1,
        )
        if not n:
            nf, n = re.subn(r"(?<![<>!=])(\w+)\s*>=\s*0\b", r"\1 >= -2147483648", fn, count=1)
        return nf if n else fn
    m15 = _replace_in_fn(clean, "fast_df2_select_kernel", m15_t, "M15")
    expect("M15_SELECT_BOUNDS_GUARD", m15, audit_r2, "R2_SELECT_BOUNDS_GUARD_MISSING")

    # M16: inject atomic in part kernel -> R1_TOPK16_SHFL_ATOMIC_FORBIDDEN
    m16 = _replace_in_fn(
        clean, "fast_df2_topk16_part_kernel",
        lambda fn: add_after_body_open(fn, "atomicAdd(reinterpret_cast<unsigned int*>(0), 1u);"),
        "M16",
    )
    expect("M16_PART_ATOMIC", m16, audit_r1, "R1_TOPK16_SHFL_ATOMIC_FORBIDDEN")

    return fails


class TestWaveX20eFastDf2TopkSelect(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.hip = FAST_HIP.read_text(encoding="utf-8")

    def test_r1_topk16_part_1barrier_32way_merge_and_x17a_compat(self) -> None:
        errs = audit_r1(self.hip)
        self.assertEqual(errs, [], f"R1 failures: {errs}")

    def test_r2_topk16_merge_and_select_16way_parallel_contract(self) -> None:
        errs = audit_r2(self.hip)
        self.assertEqual(errs, [], f"R2 failures: {errs}")

    def test_r3_cpp20_topk16_part_merge_and_select_oracle(self) -> None:
        ok, msg = run_oracle()
        self.assertTrue(ok, f"R3 oracle failed:\n{msg}")

    def test_r4_adversarial_10_single_fault_mutants(self) -> None:
        pre = audit_r1(self.hip) + audit_r2(self.hip)
        self.assertEqual(pre, [], f"R4 precondition failed: live R1/R2 not green: {pre}")
        fails = run_mutants(self.hip)
        self.assertEqual(fails, [], "\n".join(fails))


if __name__ == "__main__":
    unittest.main()
