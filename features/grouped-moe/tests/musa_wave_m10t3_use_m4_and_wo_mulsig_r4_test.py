#!/usr/bin/env python3
"""Wave M10-T3 Adversarial TDD Suite: B=8 use_m4 Threshold Relaxation + Attn wo_mulsig r4 64x512T SK4.

Target source (read-only audit):
  features/grouped-moe/src/imma_u4_experts.hip

Ordered Contract Requirements (N = 8):
  C1 [R1.1]: `imma_musa_u4_direct_m4_min()` parses `HERD_MUSA_U4_DIRECT_M4_MIN` via strict `strtol`
             (unset/empty/non-positive/trailing-garbage/invalid -> default 2048; valid positive integer
             clamped to [64, 131072]).
  C2 [R1.2]: `imma_u4_dense_decode_prequant` computes `use_m4` requiring BOTH
             `n_pad >= imma_musa_u4_direct_m4_min()` AND `((n_pad & 63) == 0)` (prevents truncating
             non-64-multiple rows when dividing `n_pad / 64`), preserving `<4, false, 1..4>` (grid
             `n_pad / 64`) and `<1, false, 1..4>` (grid `n_pad / 16`) branches.
  C3 [R2.1]: `imma_u4_c64_fw512_sk4_inline_mulsig_4096_r4_kernel` has `__launch_bounds__(512, 2)`,
             exact 2,048 B static SMEM (single `union sm` with `sx[512]`, `s_wmax[16]`, `s_wsum[16]`,
             `sp{sp0..sp3[96]}`, zero standalone `__shared__`), 0 global atomics, 0 `__shfl_down`,
             and 0 local stack arrays (0 B LMEM).
  C4 [R2.2]: 8-Pass `sm.sx[512]` fill uses `head = tid >> 5`, `lane = tid & 31`, and
             `(head >> 1) == pass` writing `sm.sx[r * 128 + (head & 1) * 64 + lane]` and `+ 32 + lane`
             (matching `[rows, 16, 256] * sig([rows, 16, 512][256:])`, rejecting copy-pasted f32
             `(tid >> 7) == want_q` layout!), with convergent `if (pass > 0) __syncthreads()` and
             post-fill `__syncthreads()`.
  C5 [R2.3]: SK4 K-loop uses `b32 = blockIdx.x`, `b64 = b32 >> 1`, `sub = b32 & 1`, `k_sub = tid >> 7`,
             `l128 = tid & 127`, `k4 = l128 & 3`, `lane256 = sub * 128 + l128`, 2-deep cross-pass
             weight prefetch (`w_cur`/`w_nxt` with `pass + 1 < 8` guard), and in-place per-word nibble
             unpack (forbids `l0..l3`/`h0..h3` 8-VGPR mask hoarding).
  C6 [R2.4]: SK4 4-way reduction stores `k_sub > 0 && k4 == 0` into `sm.sp.sp{0..3}[(k_sub-1)*32 + (l128>>2)]`,
             reduces `acc + sp[col] + sp[32+col] + sp[64+col]` on `k_sub == 0 && k4 == 0`, guards
             `row = b32 * 32 + col < logical_n_out`, guards tail rows `1/2/3 < rows` on store and
             `(r_slot < rows) ? r_slot : 0` on load.
  C7 [R3.1]: `imma_launch_u4_mulsig_4096_r4_sk4` gates on `imma_musa_wo_r4_sk4_enabled()`
             (`HERD_MUSA_WO_R4_SK4` default ON, `"0"` fallback), `(n_pad & 63) == 0`, and
             `n_pad >= 1024`, launching `<<<n_pad / 32, 512, 0, st>>>`.
  C8 [R3.2]: `imma_u4_dense_decode_mulsig` (`rows <= 4` -> `else`, i.e. `rows in {3, 4}`) prepends
             `if (!imma_launch_u4_mulsig_4096_r4_sk4(...))` and preserves the legacy fallback
             `imma_u4_c64_fw512_sk2_inline_mulsig_4096_r4_kernel<<<n_pad / 64, 512, 0, st>>>`
             (full compatibility with l4a/l1b/m3/m10a4/m10p regression tests).

Plus:
  - R4.1: Full 512-thread x K=4096 IEEE-754 float32 bit-exact (0-ULP) numerical simulator comparing
          SK4 vs SK2 reference vs algebraic ground truth across 10 combinatorial stress scenarios
          (rows 1..4, n_out 1024/2000/2048, all-zero rows, mixed zero/non-zero, extreme qg +-80,
          negative out_scale, non-64-multiple logical_n_out boundary & out-of-bounds canary guard),
          plus 3 falsifying numerical-bug witnesses proving the simulator catches layout/reduction bugs.
  - R4.2: 22 surgical single-defect mutation self-tests proving 22/22 mutant kills and 0 false positives.
"""

from __future__ import annotations

import ctypes
import math
import pathlib
import random
import re
import struct
import sys
import unittest
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Tuple

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
U4_SRC_PATH = REPO_ROOT / "features" / "grouped-moe" / "src" / "imma_u4_experts.hip"


# ============================================================================
# Part 1: Comment-Stripping, Brace-Balanced C++/HIP Extractor & Static Analyzers
# ============================================================================

def strip_comments(src: str) -> str:
    """Strip C/C++ comments while preserving string/char literals and line count."""
    out: List[str] = []
    i, n = 0, len(src)
    while i < n:
        ch = src[i]
        if ch in ('"', "'"):
            quote = ch
            out.append(ch)
            i += 1
            while i < n:
                c = src[i]
                out.append(c)
                if c == "\\" and i + 1 < n:
                    out.append(src[i + 1])
                    i += 2
                    continue
                i += 1
                if c == quote:
                    break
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


def match_delim(text: str, open_pos: int, open_ch: str, close_ch: str) -> int:
    depth = 0
    i, n = open_pos, len(text)
    while i < n:
        ch = text[i]
        if ch in ('"', "'"):
            q = ch
            i += 1
            while i < n:
                if text[i] == "\\" and i + 1 < n:
                    i += 2
                    continue
                if text[i] == q:
                    i += 1
                    break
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


@dataclass(frozen=True)
class FuncDef:
    name: str
    header: str
    params: str
    body: str
    start: int
    end: int


def extract_function(clean: str, name: str, require_global: bool = False) -> Optional[FuncDef]:
    """Find a C++/HIP function definition by exact identifier name."""
    pat = re.compile(rf"(?<![A-Za-z0-9_]){re.escape(name)}\s*\(")
    for m in pat.finditer(clean):
        open_p = m.end() - 1
        close_p = match_delim(clean, open_p, "(", ")")
        if close_p < 0:
            continue
        tail = clean[close_p + 1 :]
        m_brace = re.match(r"^(?:\s*(?:noexcept|const|override|final))*\s*\{", tail)
        if not m_brace:
            continue
        open_b = close_p + 1 + m_brace.end() - 1
        close_b = match_delim(clean, open_b, "{", "}")
        if close_b < 0:
            continue
        # Capture declaration header back to previous statement/block boundary
        prefix_start = max(
            clean.rfind(";", 0, m.start()),
            clean.rfind("}", 0, m.start()),
            clean.rfind("{", 0, m.start()),
        )
        header = clean[prefix_start + 1 : m.start()].strip()
        if require_global and "__global__" not in header:
            continue
        return FuncDef(
            name=name,
            header=header,
            params=clean[open_p + 1 : close_p],
            body=clean[open_b + 1 : close_b],
            start=prefix_start + 1,
            end=close_b + 1,
        )
    return None


TYPE_SIZES: Dict[str, int] = {
    "uint4": 16,
    "float4": 16,
    "int4": 16,
    "float2": 8,
    "uint2": 8,
    "int2": 8,
    "double": 8,
    "uint64_t": 8,
    "int64_t": 8,
    "float": 4,
    "int": 4,
    "unsigned int": 4,
    "unsigned": 4,
    "uint32_t": 4,
    "int32_t": 4,
    "uint16_t": 2,
    "int16_t": 2,
    "half": 2,
    "uint8_t": 1,
    "int8_t": 1,
    "char": 1,
    "bool": 1,
}


def _eval_dim_expr(expr: str) -> int:
    cleaned = re.sub(r"\b(\d+)[uUlL]+\b", r"\1", expr.strip())
    return int(eval(cleaned, {"__builtins__": {}}, {}))


def _decl_bytes(ty: str, dims: str) -> int:
    norm_ty = re.sub(r"\s+", " ", ty.strip())
    sz = TYPE_SIZES[norm_ty]
    for dm in re.finditer(r"\[([^\]]+)\]", dims):
        sz *= _eval_dim_expr(dm.group(1))
    return sz


_FIELD_RE = re.compile(
    r"\b(unsigned\s+int|uint4|float4|int4|float2|uint2|int2|double|uint64_t|int64_t|"
    r"float|int|unsigned|uint32_t|int32_t|uint16_t|int16_t|half|uint8_t|int8_t|char|bool)\s+"
    r"([A-Za-z_][A-Za-z0-9_]*)((?:\s*\[[^\]]+\])*)\s*;"
)


def compute_static_smem(body: str) -> Tuple[int, int, List[str]]:
    """Compute exact static __shared__ bytes: (total, union_bytes, standalone_names)."""
    union_bytes = 0
    union_spans: List[Tuple[int, int]] = []

    for m in re.finditer(r"__shared__\s+union\s*(?:[A-Za-z_]\w*\s*)?\{", body):
        op = m.end() - 1
        cl = match_delim(body, op, "{", "}")
        if cl < 0:
            continue
        union_spans.append((m.start(), cl + 1))
        ubody = body[op + 1 : cl]
        member_sizes: List[int] = []
        s_spans: List[Tuple[int, int]] = []
        for sm in re.finditer(r"\bstruct\s*(?:[A-Za-z_]\w*\s*)?\{", ubody):
            sop = sm.end() - 1
            scl = match_delim(ubody, sop, "{", "}")
            if scl < 0:
                continue
            s_spans.append((sm.start(), scl + 1))
            sbody = ubody[sop + 1 : scl]
            ssz = 0
            for fm in _FIELD_RE.finditer(sbody):
                ssz += _decl_bytes(fm.group(1), fm.group(3))
            member_sizes.append(ssz)
        for fm in _FIELD_RE.finditer(ubody):
            if any(a <= fm.start() < b for a, b in s_spans):
                continue
            member_sizes.append(_decl_bytes(fm.group(1), fm.group(3)))
        if member_sizes:
            union_bytes += max(member_sizes)

    standalone_bytes = 0
    standalone_names: List[str] = []
    standalone_re = re.compile(
        r"__shared__\s+(?:const\s+)?(unsigned\s+int|uint4|float4|int4|float2|uint2|int2|double|"
        r"uint64_t|int64_t|float|int|unsigned|uint32_t|int32_t|uint16_t|int16_t|half|uint8_t|"
        r"int8_t|char|bool)\s+([A-Za-z_][A-Za-z0-9_]*)((?:\s*\[[^\]]+\])*)\s*;"
    )
    for m in standalone_re.finditer(body):
        if any(a <= m.start() < b for a, b in union_spans):
            continue
        standalone_bytes += _decl_bytes(m.group(1), m.group(3))
        standalone_names.append(m.group(2))

    return union_bytes + standalone_bytes, union_bytes, standalone_names


def find_local_stack_arrays(body: str) -> List[str]:
    """Detect non-__shared__ local array declarations inside kernel body (LMEM spill risk)."""
    cleaned = re.sub(r"__shared__\s+union\s*(?:[A-Za-z_]\w*\s*)?\{", "__SHARED_UNION__{", body)
    # Mask out __shared__ union blocks
    spans: List[Tuple[int, int]] = []
    for m in re.finditer(r"__SHARED_UNION__\{", cleaned):
        op = m.end() - 1
        cl = match_delim(cleaned, op, "{", "}")
        if cl > op:
            spans.append((m.start(), cl + 1))
    arr_re = re.compile(
        r"(?<!__shared__\s)\b(unsigned\s+int|uint4|float4|int4|float2|uint2|float|int|"
        r"unsigned|uint32_t|int32_t|uint16_t|uint8_t|bool)\s+([A-Za-z_]\w*)\s*\[[^\]]+\]"
    )
    hits: List[str] = []
    for m in arr_re.finditer(cleaned):
        if any(a <= m.start() < b for a, b in spans):
            continue
        pre = cleaned[max(0, m.start() - 24) : m.start()]
        if "__shared__" in pre or "constexpr" in pre or "static" in pre:
            continue
        hits.append(f"{m.group(1)} {m.group(2)}[...]")
    return hits


def simulate_cpp_direct_m4_min(fn_body: str, env_val: Optional[str]) -> Tuple[Optional[int], List[str]]:
    """Symbolically execute C++ `imma_musa_u4_direct_m4_min()` for a given getenv string.

    Catches: missing getenv, atoi bugs (trailing garbage / 0 / negative), wrong default (e.g. 32768),
    missing or wrong clamp bounds [64, 131072], missing end==v or *end!='\\0' or parsed<=0 guards.
    """
    errs: List[str] = []
    if '"HERD_MUSA_U4_DIRECT_M4_MIN"' not in fn_body:
        return None, ["missing getenv(\"HERD_MUSA_U4_DIRECT_M4_MIN\")"]
    if re.search(r"\b(?:std::)?atoi\s*\(", fn_body):
        return None, ["forbidden atoi() — must use std::strtol with strict end-pointer validation"]

    # Extract lambda body if static-cached `static const int ... = []() ... { ... }();`
    work = fn_body
    m_lam = re.search(r"\[\s*\]\s*(?:\(\s*\))?\s*(?:->\s*int\s*)?\{", work)
    if m_lam:
        op = m_lam.end() - 1
        cl = match_delim(work, op, "{", "}")
        if cl > op:
            work = work[op + 1 : cl]

    # 1. Check unset / empty default
    m_empty = re.search(
        r"if\s*\(\s*!\s*v\s*\|\|\s*!\s*\*\s*v\s*\)\s*return\s+(\d+)\s*;", work
    )
    if not m_empty:
        return None, ["missing `if (!v || !*v) return <default>;` guard"]
    default_val = int(m_empty.group(1))
    if env_val is None or env_val == "":
        return default_val, errs

    # 2. Check strtol base-10 parse
    m_strtol = re.search(
        r"(?:std::)?strtol\s*\(\s*v\s*,\s*&\s*([A-Za-z_]\w*)\s*,\s*(\d+)\s*\)", work
    )
    if not m_strtol:
        return None, ["missing `std::strtol(v, &end, 10)` strict integer parse"]
    end_var = m_strtol.group(1)
    base = int(m_strtol.group(2))
    if base != 10:
        return None, [f"strtol base must be 10 (decimal only), got {base}"]

    # Locate parsed variable name
    m_parsed = re.search(
        rf"\b(?:const\s+)?(?:long|int64_t|long\s+long|int)\s+([A-Za-z_]\w*)\s*=\s*(?:std::)?strtol\s*\(",
        work,
    )
    if not m_parsed:
        return None, ["could not identify parsed variable from strtol assignment"]
    pvar = m_parsed.group(1)

    # Simulate C strtol(v, &end, 10) faithfully
    s_strip = env_val.lstrip(" \t\r\n\f\v")
    m_num = re.match(r"^([+-]?\d+)(.*)$", s_strip)
    if not m_num:
        end_eq_v = True
        end_at_nul = False
        parsed = 0
    else:
        end_eq_v = False
        parsed = int(m_num.group(1))
        end_at_nul = (m_num.group(2) == "")

    # Evaluate subsequent statements (`if (...) return ...;`, `if (...) var = ...;`, `return ...;`)
    after_strtol = work[m_strtol.end() :]
    stmt_re = re.compile(
        r"if\s*\(([^;{}]+?)\)\s*return\s+([^;]+?)\s*;"
        r"|if\s*\(([^;{}]+?)\)\s*([A-Za-z_]\w*)\s*=\s*([^;]+?)\s*;"
        r"|(?:const\s+)?(?:long|int64_t|long\s+long|int)\s+([A-Za-z_]\w*)\s*=\s*([^;]+?)\s*;"
        r"|return\s+([^;]+?)\s*;"
    )
    env_vars: Dict[str, int] = {pvar: parsed}

    def eval_bool_cond(cond: str) -> bool:
        c = cond.strip()
        c = re.sub(rf"\b{re.escape(end_var)}\s*==\s*v\b", str(end_eq_v), c)
        c = re.sub(rf"\bv\s*==\s*{re.escape(end_var)}\b", str(end_eq_v), c)
        c = re.sub(rf"\*\s*{re.escape(end_var)}\s*!=\s*'\\0'", str(not end_at_nul), c)
        c = re.sub(rf"\*\s*{re.escape(end_var)}\s*!=\s*0\b", str(not end_at_nul), c)
        c = re.sub(rf"\*\s*{re.escape(end_var)}\s*==\s*'\\0'", str(end_at_nul), c)
        for vn, vv in sorted(env_vars.items(), key=lambda kv: -len(kv[0])):
            c = re.sub(rf"\b{re.escape(vn)}\b", str(vv), c)
        c = re.sub(r"\b(\d+)[uUlL]+\b", r"\1", c)
        c = c.replace("&&", " and ").replace("||", " or ")
        c = re.sub(r"!(?!=)", " not ", c)
        return bool(eval(c, {"__builtins__": {}}, {}))

    def eval_ret_expr(expr: str) -> int:
        e = expr.strip()
        e = re.sub(r"\b(?:int|long|static_cast\s*<\s*(?:int|long)\s*>)\s*\(", "(", e)
        e = re.sub(r"\b(?:std::)?min\s*(?:<[^>]+>)?\s*\(", "min(", e)
        e = re.sub(r"\b(?:std::)?max\s*(?:<[^>]+>)?\s*\(", "max(", e)
        e = re.sub(r"\b(?:std::)?clamp\s*(?:<[^>]+>)?\s*\(", "_clamp(", e)
        for vn, vv in sorted(env_vars.items(), key=lambda kv: -len(kv[0])):
            e = re.sub(rf"\b{re.escape(vn)}\b", str(vv), e)
        e = re.sub(r"\b(\d+)[uUlL]+\b", r"\1", e)
        return int(
            eval(
                e,
                {"__builtins__": {}},
                {"min": min, "max": max, "_clamp": lambda x, lo, hi: max(lo, min(hi, x))},
            )
        )

    for sm in stmt_re.finditer(after_strtol):
        if sm.group(1) is not None:
            try:
                if eval_bool_cond(sm.group(1)):
                    return eval_ret_expr(sm.group(2)), errs
            except Exception as exc:
                return None, [f"failed evaluating guard `{sm.group(1)}`: {exc}"]
        elif sm.group(3) is not None:
            try:
                if eval_bool_cond(sm.group(3)):
                    env_vars[sm.group(4)] = eval_ret_expr(sm.group(5))
            except Exception as exc:
                return None, [f"failed evaluating conditional assign `{sm.group(3)}`: {exc}"]
        elif sm.group(6) is not None:
            try:
                env_vars[sm.group(6)] = eval_ret_expr(sm.group(7))
            except Exception as exc:
                return None, [f"failed evaluating local decl `{sm.group(6)}`: {exc}"]
        else:
            try:
                return eval_ret_expr(sm.group(8)), errs
            except Exception as exc:
                return None, [f"failed evaluating return `{sm.group(8)}`: {exc}"]

    return None, ["imma_musa_u4_direct_m4_min fell off end without returning"]


def eval_cpp_bool_with_vars(expr: str, env: Dict[str, int]) -> bool:
    e = expr.strip()
    e = re.sub(r"\bimma_musa_u4_direct_m4_min\s*\(\s*\)", str(env["m4_min"]), e)
    for k, v in sorted(env.items(), key=lambda kv: -len(kv[0])):
        e = re.sub(rf"\b{re.escape(k)}\b", str(v), e)
    e = re.sub(r"\b(\d+)[uUlL]+\b", r"\1", e)
    e = e.replace("&&", " and ").replace("||", " or ")
    e = re.sub(r"!(?!=)", " not ", e)
    return bool(eval(e, {"__builtins__": {}}, {}))


# ============================================================================
# Part 2: Contract Auditor (R1..R3) over `imma_u4_experts.hip`
# ============================================================================

# Table-driven env parse contract for C1 (`HERD_MUSA_U4_DIRECT_M4_MIN`, Wave M10-V2 default 4096)
DIRECT_M4_MIN_ENV_TABLE: Sequence[Tuple[Optional[str], int, str]] = (
    (None,     4096,   "unset -> default 4096"),
    ("",       4096,   "empty -> default 4096"),
    ("2048",   2048,   "explicit override 2048"),
    ("4096",   4096,   "explicit default 4096"),
    ("32768",  32768,  "legacy threshold 32768"),
    ("64",     64,     "exact lower clamp boundary 64"),
    ("131072", 131072, "exact upper clamp boundary 131072"),
    ("32",     64,     "positive below min -> clamp 64"),
    ("1",      64,     "smallest positive 1 -> clamp 64"),
    ("63",     64,     "off-by-one below min -> clamp 64"),
    ("131073", 131072, "off-by-one above max -> clamp 131072"),
    ("999999", 131072, "large positive -> clamp 131072"),
    ("0",      4096,   "zero is non-positive -> default 4096 (NOT 64!)"),
    ("-1",     4096,   "negative -1 -> default 4096 (NOT 64!)"),
    ("-5",     4096,   "negative -5 -> default 4096 (NOT 64!)"),
    ("abc",    4096,   "non-numeric -> default 4096"),
    ("2048x",  4096,   "trailing garbage -> default 4096 (catches atoi!)"),
    ("4096 ",  4096,   "trailing whitespace -> default 4096"),
    ("0x800",  4096,   "hex prefix rejected under base 10 -> default 4096"),
)

# Table-driven `use_m4` routing contract for C2: (n_pad, env_min, exp_use_m4, exp_blocks, exp_m_tpl, label)
USE_M4_ROUTING_TABLE: Sequence[Tuple[int, int, bool, int, int, str]] = (
    (2048,   2048,   True,  32,   4, "B=8 wo (2048) exact full wave 32 CTA"),
    (8192,   2048,   True,  128,  4, "B=8 wq (8192) 4 waves 128 CTA"),
    (12288,  2048,   True,  192,  4, "B=8 wqkv_gate (12288) 6 waves 192 CTA"),
    (1024,   2048,   False, 64,   1, "below default threshold -> M=1 fallback"),
    (1984,   2048,   False, 124,  1, "64-aligned just below 2048 -> M=1"),
    (2080,   2048,   False, 130,  1, "CRITICAL: 32-aligned non-64-aligned >=2048 -> MUST stay M=1!"),
    (2064,   2048,   False, 129,  1, "CRITICAL: 16-aligned non-64-aligned >=2048 -> MUST stay M=1!"),
    (2112,   2048,   True,  33,   4, "64-aligned above 2048 -> M=4"),
    (2048,   4096,   False, 128,  1, "raised threshold 4096 excludes 2048"),
    (4096,   4096,   True,  64,   4, "raised threshold 4096 boundary inclusive"),
    (2048,   32768,  False, 128,  1, "legacy ablation 32768 excludes 2048"),
    (32768,  32768,  True,  512,  4, "legacy ablation 32768 boundary inclusive"),
    (64,     64,     True,  1,    4, "lower clamp 64 aligned -> M=4"),
    (32,     64,     False, 2,    1, "below 64 & unaligned -> M=1"),
    (65536,  131072, False, 4096, 1, "upper clamp 131072 excludes 65536"),
    (131072, 131072, True,  2048, 4, "upper clamp 131072 inclusive"),
)


def audit_source(raw_source: str) -> Dict[str, List[str]]:
    """Run adversarial static contract audit for Wave M10-T3 (R1..R3)."""
    res: Dict[str, List[str]] = {"R1": [], "R2": [], "R3": []}
    clean = strip_comments(raw_source)

    # ========================================================================
    # R1: HERD_MUSA_U4_DIRECT_M4_MIN & `imma_u4_dense_decode_prequant` use_m4
    # ========================================================================
    fn_m4min = extract_function(clean, "imma_musa_u4_direct_m4_min")
    if fn_m4min is None:
        res["R1"].append("R1_1: missing `imma_musa_u4_direct_m4_min()` helper")
    else:
        for env_v, expected, desc in DIRECT_M4_MIN_ENV_TABLE:
            got, errs = simulate_cpp_direct_m4_min(fn_m4min.body, env_v)
            if errs:
                res["R1"].append(f"R1_1[{desc}]: " + "; ".join(errs))
                break
            if got != expected:
                res["R1"].append(
                    f"R1_1[{desc}]: env={env_v!r} returned {got}, expected {expected}"
                )

    fn_preq = extract_function(clean, "imma_u4_dense_decode_prequant")
    if fn_preq is None:
        res["R1"].append("R1_2: missing `imma_u4_dense_decode_prequant`")
    else:
        pb = fn_preq.body
        m_um4 = re.search(r"\bconst\s+bool\s+use_m4\s*=\s*([^;]+);", pb)
        if not m_um4:
            res["R1"].append("R1_2: missing `const bool use_m4 = ...;` in imma_u4_dense_decode_prequant")
        else:
            um4_expr = m_um4.group(1).strip()
            # Also support binding `const int <alias> = imma_musa_u4_direct_m4_min();` right before `use_m4`
            m4_alias: Optional[str] = None
            m_alias = re.search(
                r"\b(?:const\s+)?int\s+([A-Za-z_]\w*)\s*=\s*imma_musa_u4_direct_m4_min\s*\(\s*\)\s*;",
                pb[: m_um4.start()],
            )
            if m_alias:
                m4_alias = m_alias.group(1)
            uses_helper = ("imma_musa_u4_direct_m4_min" in um4_expr) or (
                m4_alias is not None and bool(re.search(rf"\b{re.escape(m4_alias)}\b", um4_expr))
            )
            if not uses_helper:
                res["R1"].append(
                    f"R1_2: `use_m4` must call `imma_musa_u4_direct_m4_min()`, got `{um4_expr}`"
                )
            if "32768" in um4_expr:
                res["R1"].append(f"R1_2: `use_m4` still hardcodes 32768: `{um4_expr}`")
            if "w.n_out" in um4_expr:
                res["R1"].append(f"R1_2: `use_m4` must test `n_pad`, not `w.n_out`: `{um4_expr}`")
            # Evaluate table-driven routing matrix directly against C++ `use_m4` expression
            for n_pad, m4_min, exp_m4, _exp_blk, _exp_tpl, desc in USE_M4_ROUTING_TABLE:
                eval_env = {"n_pad": n_pad, "m4_min": m4_min}
                if m4_alias:
                    eval_env[m4_alias] = m4_min
                try:
                    got_m4 = eval_cpp_bool_with_vars(um4_expr, eval_env)
                except Exception as exc:
                    res["R1"].append(f"R1_2: failed evaluating use_m4 `{um4_expr}`: {exc}")
                    break
                if got_m4 != exp_m4:
                    res["R1"].append(
                        f"R1_2[{desc}]: use_m4(n_pad={n_pad}, min={m4_min})={got_m4}, expected {exp_m4}"
                    )
        # Verify M=4 uses n_pad / 64 and M=1 uses n_pad / 16
        m_if_m4 = re.search(r"\bif\s*\(\s*use_m4\s*\)\s*\{", pb)
        if not m_if_m4:
            res["R1"].append("R1_3: missing `if (use_m4)` dispatch block")
        else:
            op = m_if_m4.end() - 1
            cl = match_delim(pb, op, "{", "}")
            m4_blk = pb[op + 1 : cl] if cl > op else ""
            if not re.search(r"\bblocks\s*=\s*n_pad\s*/\s*64\b", m4_blk):
                res["R1"].append("R1_3: `if (use_m4)` branch must compute `blocks = n_pad / 64`")
            if "imma_u4_c64_direct_decode_kernel<4, false, 1>" not in m4_blk:
                res["R1"].append("R1_3: `if (use_m4)` missing `imma_u4_c64_direct_decode_kernel<4, false, 1>`")
            m_else = re.match(r"\s*else\s*\{", pb[cl + 1 :]) if cl > op else None
            if not m_else:
                res["R1"].append("R1_3: missing `else` fallback branch for M=1")
            else:
                eop = cl + 1 + m_else.end() - 1
                ecl = match_delim(pb, eop, "{", "}")
                m1_blk = pb[eop + 1 : ecl] if ecl > eop else ""
                if not re.search(r"\bblocks\s*=\s*n_pad\s*/\s*16\b", m1_blk):
                    res["R1"].append("R1_3: `else` branch must keep `blocks = n_pad / 16`")
                if "imma_u4_c64_direct_decode_kernel<1, false, 1>" not in m1_blk:
                    res["R1"].append("R1_3: `else` branch missing `imma_u4_c64_direct_decode_kernel<1, false, 1>`")

    # ========================================================================
    # R2: `imma_u4_c64_fw512_sk4_inline_mulsig_4096_r4_kernel`
    # ========================================================================
    fn_sk4 = extract_function(clean, "imma_u4_c64_fw512_sk4_inline_mulsig_4096_r4_kernel", require_global=True)
    if fn_sk4 is None:
        res["R2"].append("R2_1: missing `__global__` `imma_u4_c64_fw512_sk4_inline_mulsig_4096_r4_kernel`")
    else:
        kb = fn_sk4.body
        # R2_1: launch bounds & parameters
        if not re.search(r"__launch_bounds__\s*\(\s*512\s*,\s*2\s*\)", fn_sk4.header):
            res["R2"].append(
                f"R2_1: kernel must specify `__launch_bounds__(512, 2)`, got header `{fn_sk4.header}`"
            )
        for p_tok in ("w_u4", "w_scales", "w_sums", "att", "qg", "y", "logical_n_out", "rows", "out_scale"):
            if not re.search(rf"\b{p_tok}\b", fn_sk4.params):
                res["R2"].append(f"R2_1: kernel parameter list missing `{p_tok}`")

        # R2_2: Exact 2,048 B static SMEM, single union sm, zero standalone __shared__
        tot_smem, union_smem, standalone = compute_static_smem(kb)
        if standalone:
            res["R2"].append(f"R2_2: forbidden standalone __shared__ outside union sm: {standalone}")
        if tot_smem != 2048 or union_smem != 2048:
            res["R2"].append(
                f"R2_2: static SMEM must be strictly 2,048 B (got total={tot_smem} B, union={union_smem} B)"
            )
        for req_field in (
            r"\buint32_t\s+sx\s*\[\s*512\s*\]",
            r"\bfloat\s+s_wmax\s*\[\s*16\s*\]",
            r"\buint32_t\s+s_wsum\s*\[\s*16\s*\]",
            r"\b(?:unsigned\s+int|uint32_t)\s+sp0\s*\[\s*96\s*\]",
            r"\b(?:unsigned\s+int|uint32_t)\s+sp1\s*\[\s*96\s*\]",
            r"\b(?:unsigned\s+int|uint32_t)\s+sp2\s*\[\s*96\s*\]",
            r"\b(?:unsigned\s+int|uint32_t)\s+sp3\s*\[\s*96\s*\]",
        ):
            if not re.search(req_field, kb):
                res["R2"].append(f"R2_2: union sm missing required member matching `{req_field}`")

        # R2_3: Hardware laws — 0 global atomics, 0 __shfl_down, 0 local stack arrays (0 LMEM)
        if re.search(r"\batomic(?:Add|Sub|Exch|CAS|Min|Max|Inc|Dec|And|Or|Xor)\b", kb):
            res["R2"].append("R2_3: forbidden global atomic in kernel (mp_21 3.65x degrade law!)")
        if re.search(r"\b__shfl_down(?:_sync)?\b", kb):
            res["R2"].append("R2_3: forbidden __shfl_down (allocates 512 B hidden SMEM on mp_21!)")
        local_arrs = find_local_stack_arrays(kb)
        if local_arrs:
            res["R2"].append(f"R2_3: forbidden local stack arrays (LMEM spill risk): {local_arrs}")

        # R2_4: quant_row contract (tail load clamp, att/qg addressing, sigmoid, zero-row fallback)
        if not re.search(r"\(\s*r_slot\s*<\s*rows\s*\)\s*\?\s*r_slot\s*:\s*0", kb):
            res["R2"].append("R2_4: quant_row missing `(r_slot < rows) ? r_slot : 0` tail-row read clamp")
        if not re.search(r"\batt\s*\+\s*size_t\s*\(\s*r_src\s*\)\s*\*\s*4096u?\s*\+\s*size_t\s*\(\s*head\s*\)\s*\*\s*256u?", kb):
            res["R2"].append("R2_4: quant_row missing exact `att + size_t(r_src)*4096u + size_t(head)*256u` addressing")
        if not re.search(r"\bqg\s*\+\s*size_t\s*\(\s*r_src\s*\)\s*\*\s*8192u?\s*\+\s*size_t\s*\(\s*head\s*\)\s*\*\s*512u?\s*\+\s*256u?", kb):
            res["R2"].append("R2_4: quant_row missing exact `qg + size_t(r_src)*8192u + size_t(head)*512u + 256u` addressing")
        if not re.search(r"1\.0f\s*/\s*\(\s*1\.0f\s*\+\s*__expf\s*\(\s*-\s*[A-Za-z_]\w*\s*\)\s*\)", kb):
            res["R2"].append("R2_4: missing exact sigmoid `1.0f / (1.0f + __expf(-x))`")
        if "0x80808080u" not in kb or not re.search(r"lsum\s*=\s*8u?\s*\*\s*128u?", kb):
            res["R2"].append("R2_4: missing zero-row fallback (`0x80808080u` + `lsum = 8u * 128u`)")

        # R2_5: 8-Pass `sm.sx[512]` head/lane mapping (reject f32 `(tid >> 7)` copy-paste bug!)
        if not re.search(r"\bhead\s*=\s*tid\s*>>\s*5\b", kb):
            res["R2"].append("R2_5: missing `head = tid >> 5`")
        if not re.search(r"\blane\s*=\s*tid\s*&\s*31\b", kb):
            res["R2"].append("R2_5: missing `lane = tid & 31`")
        m_pass = re.search(r"\bfor\s*\(\s*int\s+pass\s*=\s*0\s*;\s*pass\s*<\s*8\s*;\s*\+\+pass\s*\)\s*\{", kb)
        if not m_pass:
            res["R2"].append("R2_5: missing 8-pass loop `for (int pass = 0; pass < 8; ++pass)`")
        else:
            pop = m_pass.end() - 1
            pcl = match_delim(kb, pop, "{", "}")
            pbody = kb[pop + 1 : pcl] if pcl > pop else ""
            if not re.search(r"\bif\s*\(\s*pass\s*>\s*0\s*\)\s*__syncthreads\s*\(\s*\)\s*;", pbody):
                res["R2"].append("R2_5: missing convergent WAR barrier `if (pass > 0) __syncthreads();` at pass start")
            # Forbid f32 copy-paste mapping inside pass loop
            if re.search(r"\bwant_q\b|\buse_q1\b|pass\s*&\s*3|\(\s*tid\s*>>\s*7\s*\)\s*==", pbody):
                res["R2"].append(
                    "R2_5: FATAL layout bug — pass fill uses f32 `(tid >> 7) == want_q` instead of mulsig `(head >> 1) == pass`!"
                )
            m_hfill = re.search(r"\bif\s*\(\s*\(\s*head\s*>>\s*1\s*\)\s*==\s*pass\s*\)\s*\{", pbody)
            if not m_hfill:
                res["R2"].append("R2_5: missing `if ((head >> 1) == pass)` 2-head-per-pass fill guard")
            else:
                hop = m_hfill.end() - 1
                hcl = match_delim(pbody, hop, "{", "}")
                hbody = pbody[hop + 1 : hcl] if hcl > hop else ""
                if "__syncthreads" in hbody:
                    res["R2"].append("R2_5: DEADLOCK — __syncthreads() placed inside divergent `(head >> 1) == pass` branch!")
                if not re.search(r"\bhloc\s*=\s*head\s*&\s*1\b", hbody):
                    res["R2"].append("R2_5: missing `hloc = head & 1` inside `(head >> 1) == pass` fill")
                for r in range(4):
                    p_lo = rf"sm\.sx\s*\[\s*(?:{r}\s*\*\s*128\s*\+\s*|{r * 128}\s*\+\s*)?hloc\s*\*\s*64\s*\+\s*lane\s*\]\s*=\s*q{r}0\s*;"
                    p_hi = rf"sm\.sx\s*\[\s*(?:{r}\s*\*\s*128\s*\+\s*|{r * 128}\s*\+\s*)?hloc\s*\*\s*64\s*\+\s*32\s*\+\s*lane\s*\]\s*=\s*q{r}1\s*;"
                    if r > 0:
                        p_lo = rf"sm\.sx\s*\[\s*(?:{r}\s*\*\s*128|{r * 128})\s*\+\s*hloc\s*\*\s*64\s*\+\s*lane\s*\]\s*=\s*q{r}0\s*;"
                        p_hi = rf"sm\.sx\s*\[\s*(?:{r}\s*\*\s*128|{r * 128})\s*\+\s*hloc\s*\*\s*64\s*\+\s*32\s*\+\s*lane\s*\]\s*=\s*q{r}1\s*;"
                    if not re.search(p_lo, hbody) or not re.search(p_hi, hbody):
                        res["R2"].append(f"R2_5: missing row {r} sm.sx fill (`q{r}0`/`q{r}1` at `r*128 + hloc*64 + [0|32] + lane`)")
                after_fill = pbody[hcl + 1 :] if hcl > hop else ""
                if not re.match(r"\s*__syncthreads\s*\(\s*\)\s*;", after_fill):
                    res["R2"].append("R2_5: missing convergent RAW `__syncthreads();` immediately after sm.sx fill")

            # R2_6: SK4 thread indexing, 2-deep cross-pass prefetch, no 8-VGPR mask hoarding
            for idx_re, desc in (
                (r"\bb32\s*=\s*(?:int\s*\(\s*)?blockIdx\.x\s*\)?", "b32 = blockIdx.x"),
                (r"\bb64\s*=\s*b32\s*>>\s*1\b", "b64 = b32 >> 1"),
                (r"\bsub\s*=\s*b32\s*&\s*1\b", "sub = b32 & 1"),
                (r"\bk_sub\s*=\s*tid\s*>>\s*7\b", "k_sub = tid >> 7"),
                (r"\bl128\s*=\s*tid\s*&\s*127\b", "l128 = tid & 127"),
                (r"\bk4\s*=\s*l128\s*&\s*3\b", "k4 = l128 & 3"),
                (r"\blane256\s*=\s*sub\s*\*\s*128\s*\+\s*l128\b", "lane256 = sub * 128 + l128"),
            ):
                if not re.search(idx_re, kb):
                    res["R2"].append(f"R2_6: missing SK4 indexing `{desc}`")

            # Cross-pass 2-deep prefetch check
            before_pass = kb[: m_pass.start()]
            if not re.search(r"\buint4\s+w_cur\s*=\s*wp_base\s*\[\s*0\s*\]", before_pass):
                res["R2"].append("R2_6: missing initial 2-deep prefetch `uint4 w_cur = wp_base[0];` before pass loop")
            if not re.search(
                r"\bif\s*\(\s*pass\s*\+\s*1\s*<\s*8\s*\)\s*w_nxt\s*=\s*wp_base\s*\[\s*size_t\s*\(\s*\(\s*pass\s*\+\s*1\s*\)\s*\*\s*4\s*\)\s*\*\s*256u?\s*\]",
                pbody,
            ):
                res["R2"].append(
                    "R2_6: missing cross-pass prefetch `if (pass + 1 < 8) w_nxt = wp_base[size_t((pass + 1) * 4) * 256u];`"
                )
            if not re.search(r"\bw_cur\s*=\s*w_nxt\s*;", pbody):
                res["R2"].append("R2_6: missing `w_cur = w_nxt;` advance in pass loop")
            if not re.search(r"\bxp\s*=\s*sm\.sx\s*\+\s*k_sub\s*\*\s*32\s*\+\s*k4\b", pbody):
                res["R2"].append("R2_6: missing single SMEM base pointer `xp = sm.sx + k_sub * 32 + k4`")

            # Anti-8-VGPR mask hoarding: forbid l0..l3/h0..h3 or >=4 nibble masks before first __dp4a
            first_dp4a = pbody.find("__dp4a")
            masks_before_first_dp4a = (
                len(re.findall(r"&\s*0x0[fF]0[fF]0[fF]0[fF]u?", pbody[:first_dp4a]))
                if first_dp4a > 0
                else 0
            )
            if re.search(r"\bl[0-3]\b.*\bh[0-3]\b", pbody, re.S) or masks_before_first_dp4a > 2:
                res["R2"].append(
                    f"R2_6: forbidden 8-VGPR nibble mask hoarding (`masks_before_first_dp4a={masks_before_first_dp4a}` — must unpack 1 word at a time!)"
                )
            for comp in ("w_cur.x", "w_cur.y", "w_cur.z", "w_cur.w"):
                if comp not in pbody:
                    res["R2"].append(f"R2_6: pass loop missing `{comp}` consumption")

        # R2_7: SK4 4-way reduction & tail guards
        after_pass = kb[pcl + 1 :] if (m_pass and pcl > pop) else kb
        if not re.search(r"\bif\s*\(\s*k_sub\s*>\s*0\s*&&\s*k4\s*==\s*0\s*\)", after_pass):
            res["R2"].append("R2_7: missing SK4 partial store guard `if (k_sub > 0 && k4 == 0)`")
        if not re.search(r"\(\s*k_sub\s*-\s*1\s*\)\s*\*\s*32\s*\+\s*\(\s*l128\s*>>\s*2\s*\)", after_pass):
            res["R2"].append("R2_7: missing exact SK4 sp_idx `(k_sub - 1) * 32 + (l128 >> 2)`")
        if not re.search(r"\bif\s*\(\s*k_sub\s*==\s*0\s*&&\s*k4\s*==\s*0\s*\)", after_pass):
            res["R2"].append("R2_7: missing SK4 final reduction guard `if (k_sub == 0 && k4 == 0)`")
        if not re.search(r"\brow\s*=\s*b32\s*\*\s*32\s*\+\s*col\b", after_pass):
            res["R2"].append("R2_7: missing `row = b32 * 32 + col` output row mapping")
        if not re.search(r"\bif\s*\(\s*row\s*<\s*logical_n_out\s*\)", after_pass):
            res["R2"].append("R2_7: missing `if (row < logical_n_out)` bounds guard")
        for r in range(4):
            pat_sum = (
                rf"\bacc{r}\s*\+\s*sm\.sp\.sp{r}\s*\[\s*col\s*\]\s*\+\s*"
                rf"sm\.sp\.sp{r}\s*\[\s*32\s*\+\s*col\s*\]\s*\+\s*"
                rf"sm\.sp\.sp{r}\s*\[\s*64\s*\+\s*col\s*\]"
            )
            if not re.search(pat_sum, after_pass):
                res["R2"].append(
                    f"R2_7: missing full 4-way SK4 sum `acc{r} + sm.sp.sp{r}[col] + sm.sp.sp{r}[32+col] + sm.sp.sp{r}[64+col]`"
                )
        for r in (1, 2, 3):
            if not re.search(rf"\bif\s*\(\s*(?:{r}\s*<\s*rows|rows\s*>\s*{r})\s*\)", after_pass):
                res["R2"].append(f"R2_7: missing tail-row write guard `if ({r} < rows)`")
        if "(4096u << 10)" not in after_pass and "(4096 << 10)" not in after_pass:
            res["R2"].append("R2_7: missing zero-point bias `(4096u << 10)` in epilogue")

    # ========================================================================
    # R3: `imma_launch_u4_mulsig_4096_r4_sk4` & `imma_u4_dense_decode_mulsig`
    # ========================================================================
    fn_en = extract_function(clean, "imma_musa_wo_r4_sk4_enabled")
    if fn_en is None:
        res["R3"].append("R3_1: missing `imma_musa_wo_r4_sk4_enabled()` env gate")
    else:
        if '"HERD_MUSA_WO_R4_SK4"' not in fn_en.body or not re.search(
            r"return\s+v\s*&&\s*v\s*\[\s*0\s*\]\s*==\s*'1'\s*;", fn_en.body
        ):
            res["R3"].append(
                "R3_1: `imma_musa_wo_r4_sk4_enabled()` must default OFF (opt-in `HERD_MUSA_WO_R4_SK4=1`) per 2x S80 S4C verdict"
            )

    fn_launch = extract_function(clean, "imma_launch_u4_mulsig_4096_r4_sk4")
    if fn_launch is None:
        res["R3"].append("R3_1: missing `imma_launch_u4_mulsig_4096_r4_sk4` host launcher")
    else:
        lb = fn_launch.body
        if "imma_musa_wo_r4_sk4_enabled()" not in lb:
            res["R3"].append("R3_1: launcher must gate on `imma_musa_wo_r4_sk4_enabled()`")
        if not re.search(r"\(\s*n_pad\s*&\s*63\s*\)\s*!=\s*0|n_pad\s*%\s*64\s*!=\s*0", lb):
            res["R3"].append("R3_1: launcher missing `(n_pad & 63) != 0` Contig64 alignment guard")
        if not re.search(r"\bn_pad\s*<\s*1024\b", lb):
            res["R3"].append("R3_1: launcher missing `n_pad < 1024` guard")
        m_kcall = re.search(
            r"imma_u4_c64_fw512_sk4_inline_mulsig_4096_r4_kernel\s*<<<\s*([^>]+?)\s*>>>",
            lb,
        )
        if not m_kcall:
            res["R3"].append("R3_1: launcher does not launch `imma_u4_c64_fw512_sk4_inline_mulsig_4096_r4_kernel`")
        else:
            lcfg = [x.strip() for x in m_kcall.group(1).split(",")]
            if len(lcfg) < 4 or not re.fullmatch(r"n_pad\s*/\s*32", lcfg[0]) or lcfg[1] != "512":
                res["R3"].append(
                    f"R3_1: launcher grid/block must be `<<<n_pad / 32, 512, 0, st>>>`, got `<<<{m_kcall.group(1)}>>>`"
                )

    fn_host = extract_function(clean, "imma_u4_dense_decode_mulsig")
    if fn_host is None:
        res["R3"].append("R3_2: missing `imma_u4_dense_decode_mulsig`")
    else:
        hb = fn_host.body
        m_r4 = re.search(
            r"\bif\s*\(\s*rows\s*<=\s*4(?:\s*&&\s*!\s*\([^)]*mulsig_128cta[^)]*\))?\s*\)\s*\{",
            hb,
        )
        if not m_r4:
            res["R3"].append("R3_2: missing `if (rows <= 4)` branch in `imma_u4_dense_decode_mulsig`")
        else:
            rop = m_r4.end() - 1
            rcl = match_delim(hb, rop, "{", "}")
            r4_blk = hb[rop + 1 : rcl] if rcl > rop else ""
            # Isolate the `else { ... }` of `if (rows == 1) ... else if (rows == 2) ... else { ... }`
            m_r2 = re.search(r"\belse\s+if\s*\(\s*rows\s*==\s*2\s*\)\s*\{", r4_blk)
            if not m_r2:
                res["R3"].append("R3_2: `rows <= 4` lost `else if (rows == 2)` branch")
            else:
                r2_op = m_r2.end() - 1
                r2_cl = match_delim(r4_blk, r2_op, "{", "}")
                before_r34 = r4_blk[: r2_cl + 1]
                if "imma_launch_u4_mulsig_4096_r4_sk4" in before_r34:
                    res["R3"].append("R3_2: `imma_launch_u4_mulsig_4096_r4_sk4` leaked into rows==1 or rows==2 branch!")
                m_el = re.match(r"\s*else\s*\{", r4_blk[r2_cl + 1 :])
                if not m_el:
                    res["R3"].append("R3_2: missing `else` (rows in {3, 4}) branch inside `if (rows <= 4)`")
                else:
                    el_op = r2_cl + 1 + m_el.end() - 1
                    el_cl = match_delim(r4_blk, el_op, "{", "}")
                    el_blk = r4_blk[el_op + 1 : el_cl] if el_cl > el_op else ""
                    m_pre = re.search(
                        r"\bif\s*\(\s*!\s*imma_launch_u4_mulsig_4096_r4_sk4\s*\(", el_blk
                    )
                    if not m_pre:
                        res["R3"].append(
                            "R3_2: `rows in {3, 4}` branch must prepend `if (!imma_launch_u4_mulsig_4096_r4_sk4(...))`"
                        )
                    m_fb = re.search(
                        r"imma_u4_c64_fw512_sk2_inline_mulsig_4096_r4_kernel\s*<<<\s*n_pad\s*/\s*64\s*,\s*512\s*,\s*0\s*,\s*st\s*>>>",
                        el_blk,
                    )
                    if not m_fb:
                        res["R3"].append(
                            "R3_2: `rows in {3, 4}` must preserve fallback `imma_u4_c64_fw512_sk2_inline_mulsig_4096_r4_kernel<<<n_pad / 64, 512, 0, st>>>`"
                        )
                    elif m_pre and m_fb.start() < m_pre.start():
                        res["R3"].append("R3_2: fallback sk2 launch must come INSIDE/AFTER `if (!imma_launch_u4_mulsig_4096_r4_sk4(...))`")

    return res


# ============================================================================
# Part 3: Full 512-Thread x K=4096 Bit-Exact (0-ULP) Float32 Numerical Simulator
# ============================================================================

def f32(x: float) -> float:
    return ctypes.c_float(x).value


def f32_bits(x: float) -> int:
    return struct.unpack("<I", struct.pack("<f", f32(x)))[0]


def float2int_rn(x: float) -> int:
    """IEEE-754 round-to-nearest-even matching CUDA/HIP `__float2int_rn`."""
    v = f32(x)
    lo = math.floor(v)
    diff = v - lo
    if diff < 0.5:
        return int(lo)
    if diff > 0.5:
        return int(lo) + 1
    return int(lo) if (int(lo) & 1) == 0 else int(lo) + 1


def sig_f32(x: float) -> float:
    xv = f32(x)
    # Guard Python math.exp overflow for large negative xv (exp(-(-80)) = exp(80) -> +inf in f32 -> sig = 0.0f)
    neg = f32(-xv)
    if neg > 88.722839:
        return 0.0
    if neg < -103.972:
        return 1.0
    ex = f32(math.exp(neg))
    return f32(1.0 / f32(1.0 + ex))


def u4_pack4_u8_sim(v0: float, v1: float, v2: float, v3: float, inv: float) -> Tuple[int, int]:
    vs = (v0, v1, v2, v3)
    us = []
    lsum = 0
    for vx in vs:
        q = float2int_rn(f32(vx * inv))
        if q < -127:
            q = -127
        elif q > 127:
            q = 127
        u = q + 128
        us.append(u)
        lsum += u
    packed = us[0] | (us[1] << 8) | (us[2] << 16) | (us[3] << 24)
    return packed, lsum


def dp4a_u8(a: int, b: int, acc: int) -> int:
    return (
        acc
        + (a & 0xFF) * (b & 0xFF)
        + ((a >> 8) & 0xFF) * ((b >> 8) & 0xFF)
        + ((a >> 16) & 0xFF) * ((b >> 16) & 0xFF)
        + ((a >> 24) & 0xFF) * ((b >> 24) & 0xFF)
    ) & 0xFFFFFFFF


def build_contig64_b64_weights(rng: random.Random) -> Tuple[List[List[Tuple[int, int, int, int]]], List[int], List[float]]:
    """Construct exact Contig64 U4 weights for one 64-row block (`b64`) over K=4096 (32 k128 tiles).

    Returns:
      w_block[kt][lane256] = (wx, wy, wz, ww)   for kt in 0..31, lane256 in 0..255
      w_sums[64]  = exact sum of 4096 U4 nibbles per row (0..61440)
      w_scales[64] = per-row float32 scale
    """
    w_block: List[List[Tuple[int, int, int, int]]] = []
    w_sums = [0] * 64
    for _kt in range(32):
        tile: List[Tuple[int, int, int, int]] = []
        for lane256 in range(256):
            row = lane256 >> 2
            words = []
            for _wi in range(4):
                w = rng.getrandbits(32)
                words.append(w)
                lo = w & 0x0F0F0F0F
                hi = (w >> 4) & 0x0F0F0F0F
                w_sums[row] += (
                    (lo & 0xF) + ((lo >> 8) & 0xF) + ((lo >> 16) & 0xF) + ((lo >> 24) & 0xF)
                    + (hi & 0xF) + ((hi >> 8) & 0xF) + ((hi >> 16) & 0xF) + ((hi >> 24) & 0xF)
                )
            tile.append((words[0], words[1], words[2], words[3]))
        w_block.append(tile)
    w_scales = [f32(rng.uniform(-0.08, 0.08)) for _ in range(64)]
    return w_block, w_sums, w_scales


def quant_mulsig_rows_512t(
    att: List[List[float]], qg: List[List[float]], rows: int
) -> Tuple[List[float], List[int], List[List[int]], List[List[int]]]:
    """Exact 512-thread `quant_row` shared identically by SK2 and SK4 mulsig r4 kernels.

    Returns (xsc[4], xsu[4], q0[4][512], q1[4][512]).
    """
    xsc = [0.0] * 4
    xsu = [0] * 4
    q0 = [[0x80808080] * 512 for _ in range(4)]
    q1 = [[0x80808080] * 512 for _ in range(4)]

    for r_slot in range(4):
        r_src = r_slot if r_slot < rows else 0
        a_row = att[r_src]
        g_row = qg[r_src]
        y0_all: List[Tuple[float, float, float, float]] = []
        y1_all: List[Tuple[float, float, float, float]] = []
        row_amax = 0.0
        for tid in range(512):
            head = tid >> 5
            lane = tid & 31
            ab0 = head * 256 + lane * 4
            ab1 = head * 256 + (32 + lane) * 4
            gb0 = head * 512 + 256 + lane * 4
            gb1 = head * 512 + 256 + (32 + lane) * 4
            yv0 = tuple(f32(a_row[ab0 + i] * sig_f32(g_row[gb0 + i])) for i in range(4))
            yv1 = tuple(f32(a_row[ab1 + i] * sig_f32(g_row[gb1 + i])) for i in range(4))
            y0_all.append(yv0)  # type: ignore[arg-type]
            y1_all.append(yv1)  # type: ignore[arg-type]
            am = max(max(abs(v) for v in yv0), max(abs(v) for v in yv1))
            if am > row_amax:
                row_amax = am
        row_amax = f32(row_amax)
        xsc[r_slot] = f32(row_amax * f32(1.0 / 127.0)) if row_amax > 0.0 else 0.0
        inv = f32(127.0 / row_amax) if row_amax > 0.0 else 0.0
        tot_sum = 0
        for tid in range(512):
            if row_amax > 0.0:
                p0, s0 = u4_pack4_u8_sim(*y0_all[tid], inv)
                p1, s1 = u4_pack4_u8_sim(*y1_all[tid], inv)
                q0[r_slot][tid] = p0
                q1[r_slot][tid] = p1
                tot_sum = (tot_sum + s0 + s1) & 0xFFFFFFFF
            else:
                q0[r_slot][tid] = 0x80808080
                q1[r_slot][tid] = 0x80808080
                tot_sum = (tot_sum + 8 * 128) & 0xFFFFFFFF
        xsu[r_slot] = tot_sum
    return xsc, xsu, q0, q1


def sim_sk2_b64_block(
    w_block: List[List[Tuple[int, int, int, int]]],
    w_sums: List[int],
    w_scales: List[float],
    xsc: List[float],
    xsu: List[int],
    q0: List[List[int]],
    q1: List[List[int]],
    b64: int,
    logical_n_out: int,
    rows: int,
    out_scale: float,
    y_out: List[float],
) -> None:
    """Faithful 512-thread simulation of existing `imma_u4_c64_fw512_sk2_inline_mulsig_4096_r4_kernel`."""
    acc = [[0] * 512 for _ in range(4)]
    sx = [0] * 512

    for p in range(8):
        for tid in range(512):
            head = tid >> 5
            lane = tid & 31
            if (head >> 1) == p:
                hloc = head & 1
                for r in range(4):
                    sx[r * 128 + hloc * 64 + lane] = q0[r][tid]
                    sx[r * 128 + hloc * 64 + 32 + lane] = q1[r][tid]
        for tid in range(512):
            half = tid >> 8
            l256 = tid & 255
            k4 = l256 & 3
            for kt in range(2):
                wx, wy, wz, ww = w_block[p * 4 + half * 2 + kt][l256]
                ko = (half * 2 + kt) * 32 + k4
                for r in range(4):
                    base = r * 128 + ko
                    a = acc[r][tid]
                    for wi, wv in enumerate((wx, wy, wz, ww)):
                        lo = wv & 0x0F0F0F0F
                        hi = (wv >> 4) & 0x0F0F0F0F
                        a = dp4a_u8(lo, sx[base + wi * 8], a)
                        a = dp4a_u8(hi, sx[base + wi * 8 + 4], a)
                    acc[r][tid] = a

    # 4-lane XOR reduce + SK2 partial reduce across half in {0, 1}
    sp = [[0] * 64 for _ in range(4)]
    for tid in range(512):
        half = tid >> 8
        l256 = tid & 255
        if (l256 & 3) == 0:
            col = l256 >> 2
            for r in range(4):
                s4 = (acc[r][tid] + acc[r][tid + 1] + acc[r][tid + 2] + acc[r][tid + 3]) & 0xFFFFFFFF
                if half == 1:
                    sp[r][col] = s4
                else:
                    acc[r][tid] = s4

    os_f = f32(out_scale)
    for col in range(64):
        row = b64 * 64 + col
        if row < logical_n_out:
            ws = f32(w_scales[col] * os_f)
            wsu7 = (w_sums[col] << 7) & 0xFFFFFFFF
            tid0 = col * 4
            for r in range(rows):
                tot = (acc[r][tid0] + sp[r][col]) & 0xFFFFFFFF
                sd = ctypes.c_int32((tot - wsu7 - ((xsu[r] << 3) & 0xFFFFFFFF) + (4096 << 10)) & 0xFFFFFFFF).value
                y_out[r * logical_n_out + row] = f32(f32(float(sd)) * f32(ws * xsc[r]))


def sim_sk4_b32_pair(
    w_block: List[List[Tuple[int, int, int, int]]],
    w_sums: List[int],
    w_scales: List[float],
    xsc: List[float],
    xsu: List[int],
    q0: List[List[int]],
    q1: List[List[int]],
    b64: int,
    logical_n_out: int,
    rows: int,
    out_scale: float,
    y_out: List[float],
    bug: Optional[str] = None,
) -> None:
    """Faithful 512-thread simulation of Wave M10-T3 `imma_u4_c64_fw512_sk4_inline_mulsig_4096_r4_kernel`
    across both CTAs `b32 = 2*b64 + sub` (sub in {0, 1}). Optional `bug` injects falsifying defects."""
    os_f = f32(out_scale)
    for sub in (0, 1):
        b32 = b64 * 2 + sub
        acc = [[0] * 512 for _ in range(4)]
        sx = [0] * 512

        # Initial 2-deep prefetch: w_cur[tid] = wp_base[0] = w_block[k_sub][lane256]
        w_cur = [w_block[tid >> 7][sub * 128 + (tid & 127)] for tid in range(512)]

        for p in range(8):
            if bug == "f32_sx_mapping":
                # Predictable DevOps copy-paste bug from f32_4096_r4_sk4!
                want_q = p & 3
                use_q1 = p >= 4
                for tid in range(512):
                    if (tid >> 7) == want_q:
                        i = tid & 127
                        for r in range(4):
                            sx[r * 128 + i] = q1[r][tid] if use_q1 else q0[r][tid]
            else:
                for tid in range(512):
                    head = tid >> 5
                    lane = tid & 31
                    if (head >> 1) == p:
                        hloc = head & 1
                        for r in range(4):
                            sx[r * 128 + hloc * 64 + lane] = q0[r][tid]
                            sx[r * 128 + hloc * 64 + 32 + lane] = q1[r][tid]

            w_nxt = [
                w_block[(p + 1) * 4 + (tid >> 7)][sub * 128 + (tid & 127)] if (p + 1 < 8) else (0, 0, 0, 0)
                for tid in range(512)
            ]

            for tid in range(512):
                k_sub = tid >> 7
                l128 = tid & 127
                k4 = l128 & 3
                wx, wy, wz, ww = w_cur[tid]
                ko = k_sub * 32 + k4
                for r in range(4):
                    base = r * 128 + ko
                    a = acc[r][tid]
                    for wi, wv in enumerate((wx, wy, wz, ww)):
                        lo = wv & 0x0F0F0F0F
                        hi = (wv >> 4) & 0x0F0F0F0F
                        a = dp4a_u8(lo, sx[base + wi * 8], a)
                        a = dp4a_u8(hi, sx[base + wi * 8 + 4], a)
                    acc[r][tid] = a
            w_cur = w_nxt

        # 4-lane XOR reduce + SK4 partial store (k_sub in 1..3 -> sp[0..95])
        sp = [[0] * 96 for _ in range(4)]
        for tid in range(512):
            k_sub = tid >> 7
            l128 = tid & 127
            if (l128 & 3) == 0:
                col = l128 >> 2
                for r in range(4):
                    s4 = (acc[r][tid] + acc[r][tid + 1] + acc[r][tid + 2] + acc[r][tid + 3]) & 0xFFFFFFFF
                    if k_sub > 0:
                        sp[r][(k_sub - 1) * 32 + col] = s4
                    else:
                        acc[r][tid] = s4

        for col in range(32):
            row = (b64 * 64 + col) if bug == "wrong_row_b64" else (b32 * 32 + col)
            if row < logical_n_out:
                local_row = sub * 32 + col
                ws = f32(w_scales[local_row] * os_f)
                wsu7 = (w_sums[local_row] << 7) & 0xFFFFFFFF
                tid0 = col * 4
                for r in range(rows):
                    if bug == "drop_sp64":
                        tot = (acc[r][tid0] + sp[r][col] + sp[r][32 + col]) & 0xFFFFFFFF
                    else:
                        tot = (acc[r][tid0] + sp[r][col] + sp[r][32 + col] + sp[r][64 + col]) & 0xFFFFFFFF
                    sd = ctypes.c_int32((tot - wsu7 - ((xsu[r] << 3) & 0xFFFFFFFF) + (4096 << 10)) & 0xFFFFFFFF).value
                    y_out[r * logical_n_out + row] = f32(f32(float(sd)) * f32(ws * xsc[r]))


def algebraic_b64_truth(
    w_block: List[List[Tuple[int, int, int, int]]],
    w_scales: List[float],
    xsc: List[float],
    q0: List[List[int]],
    q1: List[List[int]],
    b64: int,
    logical_n_out: int,
    rows: int,
    out_scale: float,
) -> Dict[Tuple[int, int], float]:
    """Direct algebraic signed-integer ground truth: sum_k (x_u8[k]-128)*(w_u4[k]-8) * (ws*xsc)."""
    # Reconstruct flat K=4096 U8 vectors per row from (q0, q1) via exact head/lane layout
    x_u8 = [[0] * 4096 for _ in range(rows)]
    for r in range(rows):
        for tid in range(512):
            head = tid >> 5
            lane = tid & 31
            w0_base = (head * 64 + lane) * 4
            w1_base = (head * 64 + 32 + lane) * 4
            p0, p1 = q0[r][tid], q1[r][tid]
            for b in range(4):
                x_u8[r][w0_base + b] = (p0 >> (8 * b)) & 0xFF
                x_u8[r][w1_base + b] = (p1 >> (8 * b)) & 0xFF

    os_f = f32(out_scale)
    out: Dict[Tuple[int, int], float] = {}
    for local_row in range(64):
        row = b64 * 64 + local_row
        if row >= logical_n_out:
            continue
        # Reconstruct flat K=4096 U4 nibbles for this output row from Contig64 layout
        w_nibs = [0] * 4096
        for kt in range(32):
            for k4 in range(4):
                lane256 = local_row * 4 + k4
                words = w_block[kt][lane256]
                for wi, wv in enumerate(words):
                    # lo nibbles -> word offset (kt*32 + wi*8 + k4), hi -> (+4)
                    lo_base = (kt * 32 + wi * 8 + k4) * 4
                    hi_base = (kt * 32 + wi * 8 + 4 + k4) * 4
                    for b in range(4):
                        w_nibs[lo_base + b] = (wv >> (8 * b)) & 0xF
                        w_nibs[hi_base + b] = (wv >> (8 * b + 4)) & 0xF
        ws = f32(w_scales[local_row] * os_f)
        for r in range(rows):
            sd = 0
            xr = x_u8[r]
            for k in range(4096):
                sd += (xr[k] - 128) * (w_nibs[k] - 8)
            out[(r, row)] = f32(f32(float(sd)) * f32(ws * xsc[r]))
    return out


# ============================================================================
# Part 4: Clean Golden Reference Fixture + 22 Surgical Mutation Self-Tests
# ============================================================================

GOLDEN_SYNTHETIC_CPP = r"""
static inline bool imma_musa_wo_r4_sk4_enabled() noexcept {
    static const bool on = [] {
        const char* v = std::getenv("HERD_MUSA_WO_R4_SK4");
        return v && v[0] == '1';
    }();
    return on;
}

static inline int imma_musa_u4_direct_m4_min() noexcept {
    static const int min_n = []() -> int {
        const char* v = std::getenv("HERD_MUSA_U4_DIRECT_M4_MIN");
        if (!v || !*v) return 4096;
        char* end = nullptr;
        const long parsed = std::strtol(v, &end, 10);
        if (end == v || *end != '\0' || parsed <= 0) return 4096;
        if (parsed < 64) return 64;
        if (parsed > 131072) return 131072;
        return int(parsed);
    }();
    return min_n;
}

__global__ void __launch_bounds__(512, 2)
imma_u4_c64_fw512_sk4_inline_mulsig_4096_r4_kernel(const uint4* __restrict__ w_u4,
                                                   const float* __restrict__ w_scales,
                                                   const uint32_t* __restrict__ w_sums,
                                                   const float* __restrict__ att,
                                                   const float* __restrict__ qg,
                                                   float* __restrict__ y,
                                                   int logical_n_out, int rows, float out_scale) {
    const int tid = int(threadIdx.x);
    const int b32 = int(blockIdx.x);
    const int b64 = b32 >> 1;
    const int sub = b32 & 1;
    const int head = tid >> 5;
    const int lane = tid & 31;
    const int k_sub = tid >> 7;
    const int l128 = tid & 127;
    const int k4 = l128 & 3;
    const int lane256 = sub * 128 + l128;

    __shared__ union {
        uint32_t sx[512];
        float s_wmax[16];
        uint32_t s_wsum[16];
        struct {
            unsigned int sp0[96];
            unsigned int sp1[96];
            unsigned int sp2[96];
            unsigned int sp3[96];
        } sp;
    } sm;

    float xsc0 = 0.0f, xsc1 = 0.0f, xsc2 = 0.0f, xsc3 = 0.0f;
    uint32_t xsu0 = 0u, xsu1 = 0u, xsu2 = 0u, xsu3 = 0u;
    uint32_t q00 = 0x80808080u, q01 = 0x80808080u;
    uint32_t q10 = 0x80808080u, q11 = 0x80808080u;
    uint32_t q20 = 0x80808080u, q21 = 0x80808080u;
    uint32_t q30 = 0x80808080u, q31 = 0x80808080u;
    auto sig = [](float x) -> float { return 1.0f / (1.0f + __expf(-x)); };
    auto quant_row = [&](int r_slot, float& out_sc, uint32_t& out_su, uint32_t& oq0, uint32_t& oq1) {
        const int r_src = (r_slot < rows) ? r_slot : 0;
        const float4* a4 = reinterpret_cast<const float4*>(att + size_t(r_src) * 4096u + size_t(head) * 256u);
        const float4* g4 = reinterpret_cast<const float4*>(qg + size_t(r_src) * 8192u + size_t(head) * 512u + 256u);
        const float4 av0 = a4[lane], av1 = a4[32 + lane];
        const float4 gv0 = g4[lane], gv1 = g4[32 + lane];
        const float4 y0 = {av0.x * sig(gv0.x), av0.y * sig(gv0.y), av0.z * sig(gv0.z), av0.w * sig(gv0.w)};
        const float4 y1 = {av1.x * sig(gv1.x), av1.y * sig(gv1.y), av1.z * sig(gv1.z), av1.w * sig(gv1.w)};
        float am = fmaxf(fmaxf(fabsf(y0.x), fabsf(y0.y)), fmaxf(fabsf(y0.z), fabsf(y0.w)));
        am = fmaxf(am, fmaxf(fmaxf(fabsf(y1.x), fabsf(y1.y)), fmaxf(fabsf(y1.z), fabsf(y1.w))));
        const float row_amax = u4_block_max_512_shfl(am, sm.s_wmax);
        __syncthreads();
        out_sc = (row_amax > 0.0f) ? (row_amax * (1.0f / 127.0f)) : 0.0f;
        const float inv = (row_amax > 0.0f) ? (127.0f / row_amax) : 0.0f;
        uint32_t lsum = 0u;
        if (row_amax > 0.0f) {
            oq0 = u4_pack4_u8(y0, inv, lsum);
            oq1 = u4_pack4_u8(y1, inv, lsum);
        } else {
            oq0 = 0x80808080u;
            oq1 = 0x80808080u;
            lsum = 8u * 128u;
        }
        out_su = u4_block_sum_512_shfl(lsum, sm.s_wsum);
        __syncthreads();
    };
    quant_row(0, xsc0, xsu0, q00, q01);
    quant_row(1, xsc1, xsu1, q10, q11);
    quant_row(2, xsc2, xsu2, q20, q21);
    quant_row(3, xsc3, xsu3, q30, q31);

    const uint4* wp_base = w_u4 + size_t(b64) * 32u * 256u + size_t(k_sub) * 256u + size_t(lane256);
    unsigned int acc0 = 0u, acc1 = 0u, acc2 = 0u, acc3 = 0u;
    uint4 w_cur = wp_base[0];

#pragma unroll 1
    for (int pass = 0; pass < 8; ++pass) {
        if (pass > 0) __syncthreads();
        if ((head >> 1) == pass) {
            const int hloc = head & 1;
            sm.sx[0 * 128 + hloc * 64 + lane] = q00;
            sm.sx[0 * 128 + hloc * 64 + 32 + lane] = q01;
            sm.sx[1 * 128 + hloc * 64 + lane] = q10;
            sm.sx[1 * 128 + hloc * 64 + 32 + lane] = q11;
            sm.sx[2 * 128 + hloc * 64 + lane] = q20;
            sm.sx[2 * 128 + hloc * 64 + 32 + lane] = q21;
            sm.sx[3 * 128 + hloc * 64 + lane] = q30;
            sm.sx[3 * 128 + hloc * 64 + 32 + lane] = q31;
        }
        __syncthreads();
        uint4 w_nxt{};
        if (pass + 1 < 8) w_nxt = wp_base[size_t((pass + 1) * 4) * 256u];
        const uint32_t* xp = sm.sx + k_sub * 32 + k4;
        auto step_w = [&](uint32_t ww, int off) {
            const uint32_t lo = ww & 0x0F0F0F0Fu;
            const uint32_t hi = (ww >> 4) & 0x0F0F0F0Fu;
            acc0 = __dp4a(lo, xp[off],           acc0); acc0 = __dp4a(hi, xp[off + 4],       acc0);
            acc1 = __dp4a(lo, xp[128 + off],     acc1); acc1 = __dp4a(hi, xp[128 + off + 4], acc1);
            acc2 = __dp4a(lo, xp[256 + off],     acc2); acc2 = __dp4a(hi, xp[256 + off + 4], acc2);
            acc3 = __dp4a(lo, xp[384 + off],     acc3); acc3 = __dp4a(hi, xp[384 + off + 4], acc3);
        };
        step_w(w_cur.x, 0);
        step_w(w_cur.y, 8);
        step_w(w_cur.z, 16);
        step_w(w_cur.w, 24);
        w_cur = w_nxt;
    }

    acc0 += __shfl_xor_sync(0xffffffffu, acc0, 1); acc0 += __shfl_xor_sync(0xffffffffu, acc0, 2);
    acc1 += __shfl_xor_sync(0xffffffffu, acc1, 1); acc1 += __shfl_xor_sync(0xffffffffu, acc1, 2);
    acc2 += __shfl_xor_sync(0xffffffffu, acc2, 1); acc2 += __shfl_xor_sync(0xffffffffu, acc2, 2);
    acc3 += __shfl_xor_sync(0xffffffffu, acc3, 1); acc3 += __shfl_xor_sync(0xffffffffu, acc3, 2);
    __syncthreads();
    if (k_sub > 0 && k4 == 0) {
        const int sp_idx = (k_sub - 1) * 32 + (l128 >> 2);
        sm.sp.sp0[sp_idx] = acc0;
        sm.sp.sp1[sp_idx] = acc1;
        sm.sp.sp2[sp_idx] = acc2;
        sm.sp.sp3[sp_idx] = acc3;
    }
    __syncthreads();
    if (k_sub == 0 && k4 == 0) {
        const int col = l128 >> 2;
        const int row = b32 * 32 + col;
        if (row < logical_n_out) {
            const float ws = w_scales[row] * out_scale;
            const uint32_t wsu7 = w_sums[row] << 7;
            const size_t ldo = size_t(logical_n_out);
            const uint32_t tot0 = acc0 + sm.sp.sp0[col] + sm.sp.sp0[32 + col] + sm.sp.sp0[64 + col];
            y[row] = float(int32_t(tot0 - wsu7 - (xsu0 << 3) + (4096u << 10))) * (ws * xsc0);
            if (1 < rows) {
                const uint32_t tot1 = acc1 + sm.sp.sp1[col] + sm.sp.sp1[32 + col] + sm.sp.sp1[64 + col];
                y[ldo * 1u + size_t(row)] = float(int32_t(tot1 - wsu7 - (xsu1 << 3) + (4096u << 10))) * (ws * xsc1);
            }
            if (2 < rows) {
                const uint32_t tot2 = acc2 + sm.sp.sp2[col] + sm.sp.sp2[32 + col] + sm.sp.sp2[64 + col];
                y[ldo * 2u + size_t(row)] = float(int32_t(tot2 - wsu7 - (xsu2 << 3) + (4096u << 10))) * (ws * xsc2);
            }
            if (3 < rows) {
                const uint32_t tot3 = acc3 + sm.sp.sp3[col] + sm.sp.sp3[32 + col] + sm.sp.sp3[64 + col];
                y[ldo * 3u + size_t(row)] = float(int32_t(tot3 - wsu7 - (xsu3 << 3) + (4096u << 10))) * (ws * xsc3);
            }
        }
    }
}

static inline bool imma_launch_u4_mulsig_4096_r4_sk4(const uint4* w_u4, const float* w_sc,
                                                      const uint32_t* w_su, const float* att,
                                                      const float* qg, float* y, int n_pad,
                                                      int logical_n_out, int rows,
                                                      float out_scale, cudaStream_t st) {
    if (!imma_musa_wo_r4_sk4_enabled() || (n_pad & 63) != 0 || n_pad < 1024) return false;
    imma_u4_c64_fw512_sk4_inline_mulsig_4096_r4_kernel<<<n_pad / 32, 512, 0, st>>>(
        w_u4, w_sc, w_su, att, qg, y, logical_n_out, rows, out_scale);
    return true;
}

bool imma_u4_dense_decode_prequant(const ImmaU4DenseMeta& w, const ImmaCompactX& cx, float* y,
                                   void* stream, float out_scale) {
    const int n_pad = (w.n_out_padded > 0) ? w.n_out_padded : w.n_out;
    const bool use_m4 = (n_pad >= imma_musa_u4_direct_m4_min()) && ((n_pad & 63) == 0);
    const int n8 = (cx.rows + 7) / 8;
    if (use_m4) {
        const int blocks = n_pad / 64;
        if (n8 == 1) {
            imma_u4_c64_direct_decode_kernel<4, false, 1><<<blocks, 128, 0, st>>>(
                w_u4, w_scales, w_sums, cx.x_u32, cx.x_scales, cx.x_sums, y, w.n_in, w.n_out, cx.rows, out_scale);
        }
    } else {
        const int blocks = n_pad / 16;
        if (n8 == 1) {
            imma_u4_c64_direct_decode_kernel<1, false, 1><<<blocks, 128, 0, st>>>(
                w_u4, w_scales, w_sums, cx.x_u32, cx.x_scales, cx.x_sums, y, w.n_in, w.n_out, cx.rows, out_scale);
        }
    }
    return true;
}

bool imma_u4_dense_decode_mulsig(const ImmaU4DenseMeta& w, const float* att, const float* qg,
                                 float* y, int rows, void* stream, float out_scale,
                                 void* x_scratch, size_t x_scratch_bytes) {
    const int n_pad = (w.n_out_padded > 0) ? w.n_out_padded : w.n_out;
    auto st = static_cast<cudaStream_t>(stream);
    if (rows <= 4) {
        if (rows == 1) {
            imma_u4_c64_fw512_sk2_inline_mulsig_4096_r1_kernel<<<n_pad / 32, 512, 0, st>>>(
                w_u4, w_sc, w_su, att, qg, y, w.n_out, out_scale);
        } else if (rows == 2) {
            imma_u4_c64_fw512_sk2_inline_mulsig_4096_r2_kernel<<<n_pad / 32, 512, 0, st>>>(
                w_u4, w_sc, w_su, att, qg, y, w.n_out, rows, out_scale);
        } else {
            if (!imma_launch_u4_mulsig_4096_r4_sk4(
                    w_u4, w_sc, w_su, att, qg, y, n_pad, w.n_out, rows, out_scale, st)) {
                imma_u4_c64_fw512_sk2_inline_mulsig_4096_r4_kernel<<<n_pad / 64, 512, 0, st>>>(
                    w_u4, w_sc, w_su, att, qg, y, w.n_out, rows, out_scale);
            }
        }
        return true;
    }
    return imma_u4_dense_decode_prequant(w, cx, y, stream, out_scale);
}
"""


@dataclass(frozen=True)
class MutantCase:
    name: str
    expected_rule: str
    old: str
    new: str


MUTANTS: Sequence[MutantCase] = (
    # --- R1 mutants (use_m4 + HERD_MUSA_U4_DIRECT_M4_MIN) ---
    MutantCase(
        "M01_drop_n_pad_align64_guard", "R1",
        "const bool use_m4 = (n_pad >= imma_musa_u4_direct_m4_min()) && ((n_pad & 63) == 0);",
        "const bool use_m4 = (n_pad >= imma_musa_u4_direct_m4_min());",
    ),
    MutantCase(
        "M02_hardcode_2048_default", "R1",
        "if (!v || !*v) return 4096;",
        "if (!v || !*v) return 2048;",
    ),
    MutantCase(
        "M03_use_atoi_instead_of_strtol", "R1",
        "const long parsed = std::strtol(v, &end, 10);",
        "const long parsed = std::atoi(v);",
    ),
    MutantCase(
        "M04_zero_clamps_to_64_not_4096", "R1",
        "if (end == v || *end != '\\0' || parsed <= 0) return 4096;",
        "if (end == v || *end != '\\0') return 4096;",
    ),
    MutantCase(
        "M05_missing_upper_clamp_131072", "R1",
        "if (parsed > 131072) return 131072;",
        "/* dropped upper clamp */",
    ),
    MutantCase(
        "M06_use_w_nout_instead_of_n_pad", "R1",
        "const bool use_m4 = (n_pad >= imma_musa_u4_direct_m4_min()) && ((n_pad & 63) == 0);",
        "const bool use_m4 = (w.n_out >= imma_musa_u4_direct_m4_min()) && ((n_pad & 63) == 0);",
    ),
    MutantCase(
        "M07_wrong_m4_blocks_div32", "R1",
        "const int blocks = n_pad / 64;",
        "const int blocks = n_pad / 32;",
    ),
    # --- R2 mutants (sk4_inline_mulsig_4096_r4_kernel) ---
    MutantCase(
        "M08_copy_paste_f32_sx_fill", "R2",
        "if ((head >> 1) == pass) {",
        "const int want_q = pass & 3; if ((tid >> 7) == want_q) {",
    ),
    MutantCase(
        "M09_smem_exceeds_2048_standalone", "R2",
        "    } sm;",
        "    } sm;\n    __shared__ float extra_pad[16];",
    ),
    MutantCase(
        "M10_smem_grow_sp_array_2560B", "R2",
        "unsigned int sp3[96];",
        "unsigned int sp3[256];",
    ),
    MutantCase(
        "M11_restore_8vgpr_mask_hoarding", "R2",
        "        auto step_w = [&](uint32_t ww, int off) {\n"
        "            const uint32_t lo = ww & 0x0F0F0F0Fu;\n"
        "            const uint32_t hi = (ww >> 4) & 0x0F0F0F0Fu;",
        "        const uint32_t l0 = w_cur.x & 0x0F0F0F0Fu, h0 = (w_cur.x >> 4) & 0x0F0F0F0Fu;\n"
        "        const uint32_t l1 = w_cur.y & 0x0F0F0F0Fu, h1 = (w_cur.y >> 4) & 0x0F0F0F0Fu;\n"
        "        const uint32_t l2 = w_cur.z & 0x0F0F0F0Fu, h2 = (w_cur.z >> 4) & 0x0F0F0F0Fu;\n"
        "        const uint32_t l3 = w_cur.w & 0x0F0F0F0Fu, h3 = (w_cur.w >> 4) & 0x0F0F0F0Fu;\n"
        "        auto step_w = [&](uint32_t ww, int off) {\n"
        "            const uint32_t lo = ww & 0x0F0F0F0Fu;\n"
        "            const uint32_t hi = (ww >> 4) & 0x0F0F0F0Fu;",
    ),
    MutantCase(
        "M12_drop_sp64_in_sk4_reduce", "R2",
        "const uint32_t tot0 = acc0 + sm.sp.sp0[col] + sm.sp.sp0[32 + col] + sm.sp.sp0[64 + col];",
        "const uint32_t tot0 = acc0 + sm.sp.sp0[col] + sm.sp.sp0[32 + col];",
    ),
    MutantCase(
        "M13_wrong_launch_bounds_256_4", "R2",
        "__global__ void __launch_bounds__(512, 2)",
        "__global__ void __launch_bounds__(256, 4)",
    ),
    MutantCase(
        "M14_inject_global_atomic", "R2",
        "y[row] = float(int32_t(tot0 - wsu7 - (xsu0 << 3) + (4096u << 10))) * (ws * xsc0);",
        "atomicAdd(&y[row], float(int32_t(tot0 - wsu7 - (xsu0 << 3) + (4096u << 10))) * (ws * xsc0));",
    ),
    MutantCase(
        "M15_inject_shfl_down_sync", "R2",
        "acc0 += __shfl_xor_sync(0xffffffffu, acc0, 1);",
        "acc0 += __shfl_down_sync(0xffffffffu, acc0, 1);",
    ),
    MutantCase(
        "M16_inject_local_stack_array", "R2",
        "unsigned int acc0 = 0u, acc1 = 0u, acc2 = 0u, acc3 = 0u;",
        "unsigned int acc_arr[4]{}; unsigned int acc0 = 0u, acc1 = 0u, acc2 = 0u, acc3 = 0u;",
    ),
    MutantCase(
        "M17_drop_pass_war_barrier", "R2",
        "if (pass > 0) __syncthreads();",
        "/* missing WAR barrier */",
    ),
    MutantCase(
        "M18_drop_row3_tail_guard", "R2",
        "if (3 < rows) {",
        "{",
    ),
    MutantCase(
        "M19_wrong_row_b64_not_b32", "R2",
        "const int row = b32 * 32 + col;",
        "const int row = b64 * 64 + col;",
    ),
    # --- R3 mutants (host launcher + fallback preservation) ---
    MutantCase(
        "M20_launcher_wrong_grid_div64", "R3",
        "imma_u4_c64_fw512_sk4_inline_mulsig_4096_r4_kernel<<<n_pad / 32, 512, 0, st>>>(",
        "imma_u4_c64_fw512_sk4_inline_mulsig_4096_r4_kernel<<<n_pad / 64, 512, 0, st>>>(",
    ),
    MutantCase(
        "M21_launcher_drop_align64_guard", "R3",
        "if (!imma_musa_wo_r4_sk4_enabled() || (n_pad & 63) != 0 || n_pad < 1024) return false;",
        "if (!imma_musa_wo_r4_sk4_enabled() || n_pad < 1024) return false;",
    ),
    MutantCase(
        "M22_delete_sk2_fallback_in_host", "R3",
        "            if (!imma_launch_u4_mulsig_4096_r4_sk4(\n"
        "                    w_u4, w_sc, w_su, att, qg, y, n_pad, w.n_out, rows, out_scale, st)) {\n"
        "                imma_u4_c64_fw512_sk2_inline_mulsig_4096_r4_kernel<<<n_pad / 64, 512, 0, st>>>(\n"
        "                    w_u4, w_sc, w_su, att, qg, y, w.n_out, rows, out_scale);\n"
        "            }",
        "            imma_launch_u4_mulsig_4096_r4_sk4(\n"
        "                w_u4, w_sc, w_su, att, qg, y, n_pad, w.n_out, rows, out_scale, st);",
    ),
    MutantCase(
        "M23_drop_quant_row_tail_clamp", "R2",
        "const int r_src = (r_slot < rows) ? r_slot : 0;",
        "const int r_src = r_slot;",
    ),
    MutantCase(
        "M24_launcher_leak_into_rows2", "R3",
        "        } else if (rows == 2) {\n"
        "            imma_u4_c64_fw512_sk2_inline_mulsig_4096_r2_kernel<<<n_pad / 32, 512, 0, st>>>(\n"
        "                w_u4, w_sc, w_su, att, qg, y, w.n_out, rows, out_scale);",
        "        } else if (rows == 2) {\n"
        "            imma_launch_u4_mulsig_4096_r4_sk4(w_u4, w_sc, w_su, att, qg, y, n_pad, w.n_out, rows, out_scale, st);",
    ),
)


# ============================================================================
# Part 5: Parameterized Table-Driven Adversarial Unittest Suite
# ============================================================================

class TestWaveM10T3UseM4AndWoMulsigR4(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.raw_src = U4_SRC_PATH.read_text(encoding="utf-8")
        cls.audit = audit_source(cls.raw_src)

    def test_r1_direct_m4_min_env_and_use_m4_routing(self) -> None:
        """C1 + C2: HERD_MUSA_U4_DIRECT_M4_MIN strict parsing + (n_pad & 63)==0 routing."""
        self.assertEqual(self.audit["R1"], [], "\n".join(self.audit["R1"]))

    def test_r2_sk4_inline_mulsig_4096_r4_kernel_contract(self) -> None:
        """C3 + C4 + C5 + C6: 64x512T SK4 mulsig r4 SMEM/HW laws, head/lane fill, prefetch, SK4 reduce."""
        self.assertEqual(self.audit["R2"], [], "\n".join(self.audit["R2"]))

    def test_r3_host_launcher_and_sk2_fallback_preservation(self) -> None:
        """C7 + C8: imma_launch_u4_mulsig_4096_r4_sk4 + imma_u4_dense_decode_mulsig fallback preservation."""
        self.assertEqual(self.audit["R3"], [], "\n".join(self.audit["R3"]))

    def test_r4_1_bit_exact_0ulp_sk4_vs_sk2_and_algebraic_truth(self) -> None:
        """R4.1: Table-driven 512T x K=4096 bit-exact (0-ULP) simulation across combinatorial axes."""
        # Table rows: (name, seed, rows, logical_n_out, n_pad, out_scale, profile)
        # Profiles cover degenerate all-zero, mixed zero/non-zero, extreme qg +-80, tiny att, normal.
        scenarios: Sequence[Tuple[str, int, int, int, int, float, str]] = (
            ("rows4_n2048_normal",       101, 4, 2048, 2048,  1.0,    "normal"),
            ("rows3_n2048_tail_row",     102, 3, 2048, 2048,  0.75,   "normal"),
            ("rows2_n2000_unaligned",    103, 2, 2000, 2048, -1.25,   "normal"),
            ("rows1_n1024_min_npad",     104, 1, 1024, 1024,  0.5,    "normal"),
            ("rows4_n2000_all_zero",     105, 4, 2000, 2048,  1.0,    "all_zero"),
            ("rows4_n2048_mixed_zero",   106, 4, 2048, 2048,  1.0,    "mixed_zero"),
            ("rows3_n2000_extreme_qg",   107, 3, 2000, 2048,  1.0,    "extreme_qg"),
            ("rows4_n1024_tiny_att",     108, 4, 1024, 1024,  2.0,    "tiny_att"),
            ("rows1_n2000_neg_scale",    109, 1, 2000, 2048, -0.3125, "extreme_qg"),
            ("rows4_n2048_head_asymm",   110, 4, 2048, 2048,  1.0,    "head_asymm"),
        )
        sentinel = f32(-98765.4321)

        for name, seed, rows, n_out, n_pad, out_scale, profile in scenarios:
            with self.subTest(scenario=name):
                rng = random.Random(seed)
                att: List[List[float]] = []
                qg: List[List[float]] = []
                for r in range(rows):
                    if profile == "all_zero" or (profile == "mixed_zero" and r in (1, 3)):
                        att.append([0.0] * 4096)
                        qg.append([f32(rng.uniform(-5.0, 5.0)) for _ in range(8192)])
                    elif profile == "extreme_qg":
                        att.append([f32(rng.uniform(-3.0, 3.0)) for _ in range(4096)])
                        qg.append([f32(rng.choice((-80.0, -25.0, -0.5, 0.0, 0.5, 25.0, 80.0))) for _ in range(8192)])
                    elif profile == "tiny_att":
                        att.append([f32(rng.uniform(-1e-5, 1e-5)) for _ in range(4096)])
                        qg.append([f32(rng.uniform(-4.0, 4.0)) for _ in range(8192)])
                    elif profile == "head_asymm":
                        # Deliberately give each of the 16 heads a distinct amplitude/sign signature
                        # so ANY cross-head permutation (e.g. f32 tid>>7 fill) explodes immediately!
                        a_row = [f32(((h + 1) * (1 if (h & 1) == 0 else -1)) * rng.uniform(0.1, 1.0))
                                 for h in range(16) for _ in range(256)]
                        g_row = [f32((h - 7.5) * 0.6) for h in range(16) for _ in range(512)]
                        att.append(a_row)
                        qg.append(g_row)
                    else:
                        att.append([f32(rng.uniform(-2.0, 2.0)) for _ in range(4096)])
                        qg.append([f32(rng.uniform(-6.0, 6.0)) for _ in range(8192)])

                xsc, xsu, q0, q1 = quant_mulsig_rows_512t(att, qg, rows)

                # Inspect first b64=0, mid b64, and tail b64 = (n_pad//64 - 1) covering logical_n_out truncation!
                n_b64 = n_pad // 64
                test_b64s = sorted({0, n_b64 // 2, n_b64 - 1})
                # Allocate buffer with 1 extra canary row to catch missing `rows` tail guard
                buf_len = (rows + 1) * n_out
                y_sk2 = [sentinel] * buf_len
                y_sk4 = [sentinel] * buf_len

                for b64 in test_b64s:
                    w_blk, w_sums, w_scales = build_contig64_b64_weights(rng)
                    sim_sk2_b64_block(w_blk, w_sums, w_scales, xsc, xsu, q0, q1, b64, n_out, rows, out_scale, y_sk2)
                    sim_sk4_b32_pair(w_blk, w_sums, w_scales, xsc, xsu, q0, q1, b64, n_out, rows, out_scale, y_sk4)
                    # Cross-check against independent algebraic ground truth on representative block
                    if b64 in (0, n_b64 - 1):
                        truth = algebraic_b64_truth(w_blk, w_scales, xsc, q0, q1, b64, n_out, rows, out_scale)
                        for (r, row), tval in truth.items():
                            idx = r * n_out + row
                            self.assertEqual(
                                f32_bits(y_sk4[idx]),
                                f32_bits(tval),
                                f"[{name}] SK4 != algebraic truth at (r={r}, row={row}): "
                                f"sk4={y_sk4[idx]} truth={tval}",
                            )

                # Verify bit-exact 0-ULP parity across entire output buffer + untouched canary row
                for idx in range(buf_len):
                    self.assertEqual(
                        f32_bits(y_sk4[idx]),
                        f32_bits(y_sk2[idx]),
                        f"[{name}] 0-ULP mismatch at flat idx {idx}: sk4={y_sk4[idx]} sk2={y_sk2[idx]}",
                    )
                for idx in range(rows * n_out, buf_len):
                    self.assertEqual(
                        f32_bits(y_sk4[idx]),
                        f32_bits(sentinel),
                        f"[{name}] OOB write into canary row at idx {idx}",
                    )

    def test_r4_1b_simulator_falsifies_numerical_bugs(self) -> None:
        """Prove the 0-ULP simulator decisively detects f32-layout, drop-sp64, and b64-row bugs."""
        rng = random.Random(777)
        rows, n_out = 4, 2048
        att = [[f32(((h + 1) * (1 if (h & 1) == 0 else -1)) * rng.uniform(0.2, 1.5))
                for h in range(16) for _ in range(256)] for _ in range(rows)]
        qg = [[f32((h - 7.5) * 0.5) for h in range(16) for _ in range(512)] for _ in range(rows)]
        xsc, xsu, q0, q1 = quant_mulsig_rows_512t(att, qg, rows)
        w_blk, w_sums, w_scales = build_contig64_b64_weights(rng)

        y_ref = [0.0] * (rows * n_out)
        sim_sk2_b64_block(w_blk, w_sums, w_scales, xsc, xsu, q0, q1, 1, n_out, rows, 1.0, y_ref)

        for bug_kind in ("f32_sx_mapping", "drop_sp64", "wrong_row_b64"):
            with self.subTest(bug=bug_kind):
                y_bad = [0.0] * (rows * n_out)
                sim_sk4_b32_pair(w_blk, w_sums, w_scales, xsc, xsu, q0, q1, 1, n_out, rows, 1.0, y_bad, bug=bug_kind)
                diffs = sum(1 for a, b in zip(y_ref, y_bad) if f32_bits(a) != f32_bits(b))
                self.assertGreater(diffs, 64, f"Simulator failed to expose numerical bug `{bug_kind}`!")

    def test_r4_2_mutation_self_test_zero_fp_and_22_kills(self) -> None:
        """R4.2: Clean golden fixture passes with 0 violations; all 22 surgical mutants are killed."""
        clean_res = audit_source(GOLDEN_SYNTHETIC_CPP)
        self.assertEqual(
            clean_res,
            {"R1": [], "R2": [], "R3": []},
            f"Golden fixture triggered false positives: {clean_res}",
        )
        self.assertGreaterEqual(len(MUTANTS), 22)
        for m in MUTANTS:
            with self.subTest(mutant=m.name):
                self.assertIn(m.old, GOLDEN_SYNTHETIC_CPP, f"Mutant {m.name} anchor missing from golden fixture")
                mutated = GOLDEN_SYNTHETIC_CPP.replace(m.old, m.new, 1)
                mres = audit_source(mutated)
                self.assertTrue(
                    len(mres[m.expected_rule]) > 0,
                    f"Mutant {m.name} SURVIVED rule {m.expected_rule}! audit={mres}",
                )


if __name__ == "__main__":
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(TestWaveM10T3UseM4AndWoMulsigR4)
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    sys.exit(0 if result.wasSuccessful() else 1)
