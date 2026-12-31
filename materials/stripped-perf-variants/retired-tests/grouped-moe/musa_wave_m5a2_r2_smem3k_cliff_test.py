#!/usr/bin/env python3
"""Wave M5-A2 Adversarial TDD & Algorithm-G CCT Suite:
Dual-stream (`r2`) Remaining >3 KiB SMEM Hot Kernels Breaking MTT S80 4-Cluster 3 KiB Occupancy Cliff.

Targets (100% 0-ULP bit-identical / 0-atomic / 0-LMEM / <= 3,072 B static SMEM):
  R1 (`imma_u4_experts.hip`):
     `imma_u4_c64_fw512_sk2_inline_f32_4096_r2_kernel` &
     `imma_u4_c64_fw512_sk2_inline_mulsig_4096_r2_kernel`
       -> 4-Pass `sm.sx[512]` (<= 2,048 B SMEM, down from 4,096 B / ELF 4,628 B),
          0 extra global loads, 0 extra expf, convergent WAR __syncthreads(),
          cross-pass 2-deep prefetch with tail guard, full `4096u << 10` bias.
  R2 (`imma_u4_experts.hip`):
     `imma_u4_moe_decode_gu_sk2_dedup_rN_256_kernel<2>`
       -> Preserve R in {2, 4, 8} & M4-E2 R=4/8 4-row chunking;
          R == 2 (INLINE_TOP8=false) static SMEM <= 2,240 B via Zero-Reload 2-Pass K-Half
          (`sm.sx[512]` + `q0_hi/q1_hi` regs, Pass 0 K[0..1023] -> WAR sync -> Pass 1 K[1024..2047]
          with +8*256u weight offset); sink epilogue pointers/scalars into `if (half == 0 && k4 == 0)`.
  R3 (`imma_u4_experts.hip`):
     `imma_u3_g256_dense_rN_{prequant,argmax,argmax_range}_kernel<2>`
       -> Natural 2-Pass g=0/g=1 + `__shared__ union` (`sx[2*260]` 65-word pad / `sm[64]` /
          `s_wmax[8]` / `s_wsum[8]`) + `sxs[16]` <= 2,304 B (down from 4,552 B);
          keep O-10b 4-step 2-deep prefetch, register `xsc0/xsc1` for INLINE_F32, preserve R == 4;
          mandatory convergent WAR `__syncthreads()` before `emit_row` writes union-aliased `sm[64]`.
  R4 (`imma_repack.hip`):
     `imma_mixed2_u3u8_r2_kernel`
       -> 2-Pass `sx[512]` + `sxs[16]` + union <= 2,240 B (down from 4,192 B),
          add O-10b 4-step cross-step 2-deep prefetch for U3 branch,
          delegate U8 branch (`blk >= nb0`) directly to `exec_c64_fw256_tile_2048_r2_2pass`.
  R5 (Verification):
     - GuardedSMEM + IEEE-754 float32 / uint32 mod-2^32 0-ULP Oracle (20-row Algorithm-G CCT matrix)
     - 9 constructive adversarial counterexamples (CE1..CE9)
     - Closed-loop Meta-QA: 2 distinct Golden C++ styles (0 FP) + 18 single-fault mutants (18/18 killed)
     - Live repository audit (TDD RED before DevOps GREEN; 100% GREEN after).
"""

from __future__ import annotations

import importlib
import math
import os
import re
import struct
import sys
import unittest
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

_schedule = importlib.import_module(".musa_wave_m2_o20_router64_and_o10b_test", __package__) if __package__ else (
    importlib.import_module("musa_wave_m2_o20_router64_and_o10b_test")
)

REPO_ROOT = Path(__file__).resolve().parents[3]
EXPERTS_HIP = REPO_ROOT / "features/grouped-moe/src/imma_u4_experts.hip"
REPACK_HIP = REPO_ROOT / "features/grouped-moe/src/imma_repack.hip"


# ============================================================================
# Part 1: C++/HIP Static Lexical, Preprocessor, SMEM, LMEM & Contract Auditor
# ============================================================================

def strip_comments_and_strings(src: str) -> str:
    """Remove C/C++ comments and string literals while preserving newlines for diagnostics."""
    out: List[str] = []
    i, n = 0, len(src)
    while i < n:
        ch = src[i]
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
        if ch in ('"', "'"):
            q = ch
            out.append(" ")
            i += 1
            while i < n and src[i] != q:
                if src[i] == "\\":
                    i += 2
                else:
                    if src[i] == "\n":
                        out.append("\n")
                    i += 1
            i += 1
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def find_matching_brace(text: str, open_idx: int) -> int:
    depth = 0
    for i in range(open_idx, len(text)):
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
            if depth == 0:
                return i
    return -1


def is_inside_musa_build(clean_src: str, pos: int) -> bool:
    """Nested preprocessor stack check verifying `pos` is guarded by `#if defined(__MUSA_BUILD__)`."""
    stack: List[bool] = []
    musa_re = re.compile(r"\bdefined\s*\(\s*__MUSA_BUILD__\s*\)|\b__MUSA_BUILD__\b")
    for m in re.finditer(r"^[ \t]*#[ \t]*(if|ifdef|ifndef|elif|else|endif)\b([^\n]*)", clean_src[:pos], re.M):
        kind = m.group(1)
        expr = m.group(2)
        if kind in ("if", "ifdef"):
            is_musa = bool(musa_re.search(expr)) and "!" not in expr.split("__MUSA_BUILD__")[0]
            stack.append(is_musa)
        elif kind == "ifndef":
            stack.append(False)
        elif kind == "elif":
            if stack:
                is_musa = bool(musa_re.search(expr)) and "!" not in expr.split("__MUSA_BUILD__")[0]
                stack[-1] = is_musa
        elif kind == "else":
            if stack:
                stack[-1] = False
        elif kind == "endif":
            if stack:
                stack.pop()
    return any(stack)


@dataclass
class FuncInfo:
    name: str
    header: str
    body: str
    start: int
    end: int
    name_pos: int = 0


def extract_function(clean_src: str, name: str) -> Optional[FuncInfo]:
    """Locate a C++/HIP function/kernel definition (skipping forward declarations)."""
    pat = re.compile(rf"\b{re.escape(name)}\s*\(")
    for m in pat.finditer(clean_src):
        # Match balanced parameter list
        p = m.end() - 1
        depth = 0
        end_p = -1
        for i in range(p, len(clean_src)):
            if clean_src[i] == "(":
                depth += 1
            elif clean_src[i] == ")":
                depth -= 1
                if depth == 0:
                    end_p = i
                    break
        if end_p < 0:
            continue
        # Skip trailing qualifiers (noexcept, const, etc.) up to `{` or `;`
        q = end_p + 1
        while q < len(clean_src) and clean_src[q] not in "{;":
            q += 1
        if q >= len(clean_src) or clean_src[q] != "{":
            continue
        end_b = find_matching_brace(clean_src, q)
        if end_b < 0:
            continue
        # Capture header (template / __global__ / __launch_bounds__ preceding name)
        hdr_start = max(0, clean_src.rfind("\n\n", 0, m.start()))
        hdr_start = max(hdr_start, clean_src.rfind("}", 0, m.start()) + 1)
        hdr = clean_src[hdr_start : q].strip()
        # Reject call-sites inside another function (must look like definition header)
        if not re.search(r"(__global__|__device__|void|bool|float|uint32_t|int)\b", hdr):
            continue
        return FuncInfo(
            name=name,
            header=hdr,
            body=clean_src[q + 1 : end_b],
            start=hdr_start,
            end=end_b + 1,
            name_pos=m.start(),
        )
    return None


def strip_shared_aggregate_bodies(body: str) -> str:
    """Replace `__shared__ union/struct { ... } name;` bodies with placeholders so LMEM scan won't false-positive."""
    out: List[str] = []
    pos = 0
    for m in re.finditer(r"\b__shared__\s+(?:union|struct)(?:\s+\w+)?\s*\{", body):
        if m.start() < pos:
            continue
        end_b = find_matching_brace(body, m.end() - 1)
        if end_b < 0:
            continue
        semi = body.find(";", end_b + 1)
        if semi < 0:
            continue
        out.append(body[pos : m.start()])
        out.append(" /*SHARED_AGG*/ ")
        pos = semi + 1
    out.append(body[pos:])
    return "".join(out)


def find_local_stack_arrays(body: str) -> List[str]:
    """Detect non-__shared__ local stack arrays (violating 0 B/thread LMEM law)."""
    masked = strip_shared_aggregate_bodies(body)
    found: List[str] = []
    # Match declarations like `float tmp[8];`, `uint32_t buf[16] = ...;` not preceded by __shared__/static/constexpr
    decl_re = re.compile(
        r"(?:^|[;{}])\s*([^\n;{}]*?)\b"
        r"(?:const\s+)?(?:unsigned\s+int|unsigned|int32_t|uint32_t|uint64_t|int64_t|int16_t|uint16_t|int8_t|uint8_t|float4|float2|float|double|__half2|__half|half|uint4|uint2|int)\s+"
        r"([A-Za-z_]\w*)\s*\[\s*([^\]]+)\s*\]\s*(?:=|;)"
    )
    for m in decl_re.finditer(masked):
        prefix = m.group(1)
        if re.search(r"\b(__shared__|static|extern|typedef|using)\b", prefix):
            continue
        if "*" in prefix:
            continue
        found.append(f"{m.group(2)}[{m.group(3).strip()}]")
    return found


def has_global_atomic(body: str) -> bool:
    return bool(re.search(r"\batomic(?:Add|Sub|Exch|Min|Max|Inc|Dec|CAS|And|Or|Xor)\s*\(", body))


_TYPE_SIZES: Dict[str, int] = {
    "char": 1, "int8_t": 1, "uint8_t": 1, "bool": 1,
    "short": 2, "int16_t": 2, "uint16_t": 2, "__half": 2, "half": 2,
    "int": 4, "unsigned": 4, "unsigned int": 4, "int32_t": 4, "uint32_t": 4, "float": 4, "__half2": 4,
    "int64_t": 8, "uint64_t": 8, "double": 8, "float2": 8, "uint2": 8, "long long": 8,
    "float4": 16, "uint4": 16,
}


def _rewrite_cpp_ternary(expr: str) -> str:
    """Recursively convert balanced C++ `cond ? a : b` expressions to Python `(a if cond else b)`."""
    s = expr.strip()
    # Strip redundant outer parens if they wrap the entire expression
    while s.startswith("(") and s.endswith(")"):
        depth = 0
        wraps = True
        for i, ch in enumerate(s):
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth == 0 and i < len(s) - 1:
                    wraps = False
                    break
        if wraps:
            s = s[1:-1].strip()
        else:
            break
    # Find top-level `?` and matching `:`
    depth = 0
    q_idx = -1
    for i, ch in enumerate(s):
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
        elif depth == 0 and ch == "?":
            q_idx = i
            break
    if q_idx < 0:
        # Rewrite any ternary inside parenthesized sub-expressions
        out: List[str] = []
        i = 0
        while i < len(s):
            if s[i] == "(":
                d = 0
                j = i
                while j < len(s):
                    if s[j] == "(":
                        d += 1
                    elif s[j] == ")":
                        d -= 1
                        if d == 0:
                            break
                    j += 1
                out.append("(" + _rewrite_cpp_ternary(s[i + 1 : j]) + ")")
                i = j + 1
            else:
                out.append(s[i])
                i += 1
        return "".join(out)
    # Match corresponding `:` at top-level ternary nesting 0
    depth = 0
    t_nest = 0
    c_idx = -1
    for i in range(q_idx + 1, len(s)):
        ch = s[i]
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
        elif depth == 0:
            if ch == "?":
                t_nest += 1
            elif ch == ":":
                if t_nest == 0:
                    c_idx = i
                    break
                t_nest -= 1
    if c_idx < 0:
        return s
    cond = _rewrite_cpp_ternary(s[:q_idx])
    t_br = _rewrite_cpp_ternary(s[q_idx + 1 : c_idx])
    f_br = _rewrite_cpp_ternary(s[c_idx + 1 :])
    return f"(({t_br}) if ({cond}) else ({f_br}))"


def eval_int_expr(expr: str, env: Dict[str, int]) -> int:
    """Safely evaluate a C++ constant integer/ternary expression under `env`."""
    s = re.sub(r"\b(\d+)[uUlL]+\b", r"\1", expr.strip())
    s = _rewrite_cpp_ternary(s)
    s = s.replace("&&", " and ").replace("||", " or ").replace("/", "//")
    s = re.sub(r"!(?!=)", " not ", s)
    return int(eval(s, {"__builtins__": {}, "true": True, "false": False}, env))  # noqa: S307


def eval_constexpr_bindings(body: str, base_env: Dict[str, int]) -> Dict[str, int]:
    """Extract `constexpr int kName = ...;` bindings from a function body."""
    env = dict(base_env)
    for m in re.finditer(r"\bconstexpr\s+(?:int|size_t|unsigned)\s+(\w+)\s*=\s*([^;]+);", body):
        name, expr = m.group(1), m.group(2)
        try:
            env[name] = eval_int_expr(expr, env)
        except Exception:
            pass
    return env


def strip_inactive_constexpr_branches(body: str, env: Dict[str, int]) -> str:
    """Prune `if constexpr (<cond>) { ... } else { ... }` branches inactive under `env`."""
    cur = body
    for _ in range(32):
        changed = False
        for m in re.finditer(r"\bif\s+constexpr\s*\(", cur):
            p = m.end() - 1
            depth = 0
            end_p = -1
            for i in range(p, len(cur)):
                if cur[i] == "(":
                    depth += 1
                elif cur[i] == ")":
                    depth -= 1
                    if depth == 0:
                        end_p = i
                        break
            if end_p < 0:
                continue
            cond_txt = cur[p + 1 : end_p]
            # Try evaluating condition under env
            py_cond = cond_txt.replace("&&", " and ").replace("||", " or ")
            py_cond = re.sub(r"!(?!=)", " not ", py_cond)
            try:
                val = bool(eval(py_cond, {"__builtins__": {}, "true": True, "false": False}, env))  # noqa: S307
            except Exception:
                continue
            q = end_p + 1
            while q < len(cur) and cur[q].isspace():
                q += 1
            if q >= len(cur) or cur[q] != "{":
                continue
            end_t = find_matching_brace(cur, q)
            if end_t < 0:
                continue
            true_body = cur[q + 1 : end_t]
            r = end_t + 1
            while r < len(cur) and cur[r].isspace():
                r += 1
            if cur[r : r + 4] == "else" and (r + 4 >= len(cur) or not cur[r + 4].isalnum()):
                e_pos = r + 4
                while e_pos < len(cur) and cur[e_pos].isspace():
                    e_pos += 1
                if e_pos < len(cur) and cur[e_pos] == "{":
                    end_f = find_matching_brace(cur, e_pos)
                    if end_f > 0:
                        false_body = cur[e_pos + 1 : end_f]
                        chosen = true_body if val else false_body
                        cur = cur[: m.start()] + " { " + chosen + " } " + cur[end_f + 1 :]
                        changed = True
                        break
            chosen = true_body if val else ""
            cur = cur[: m.start()] + " { " + chosen + " } " + cur[end_t + 1 :]
            changed = True
            break
        if not changed:
            break
    return cur


def _measure_block_bytes(block: str, is_union: bool, env: Dict[str, int]) -> int:
    """Recursively measure byte size of a C++ struct/union body."""
    sizes: List[int] = []
    pos = 0
    n = len(block)
    while pos < n:
        # Skip whitespace / semicolons
        while pos < n and block[pos] in " \t\r\n;":
            pos += 1
        if pos >= n:
            break
        m_agg = re.match(r"(union|struct)(?:\s+\w+)?\s*\{", block[pos:])
        if m_agg:
            open_b = pos + m_agg.end() - 1
            end_b = find_matching_brace(block, open_b)
            if end_b < 0:
                break
            inner = block[open_b + 1 : end_b]
            sz = _measure_block_bytes(inner, m_agg.group(1) == "union", env)
            semi = block.find(";", end_b + 1)
            if semi < 0:
                semi = n
            # Check optional array dimension on nested agg
            tail = block[end_b + 1 : semi]
            m_arr = re.search(r"\[\s*([^\]]+)\s*\]", tail)
            if m_arr:
                sz *= eval_int_expr(m_arr.group(1), env)
            sizes.append(sz)
            pos = semi + 1
            continue
        semi = block.find(";", pos)
        if semi < 0:
            break
        stmt = block[pos:semi].strip()
        pos = semi + 1
        m_field = re.match(
            r"(?:const\s+)?(unsigned\s+int|long\s+long|unsigned|int32_t|uint32_t|uint64_t|int64_t|"
            r"int16_t|uint16_t|int8_t|uint8_t|float4|float2|float|double|__half2|__half|half|uint4|uint2|int|char|short|bool)\s+"
            r"([A-Za-z_]\w*)(.*)",
            stmt,
        )
        if m_field:
            ty = re.sub(r"\s+", " ", m_field.group(1).strip())
            elem_sz = _TYPE_SIZES.get(ty, 4)
            rest = m_field.group(3)
            # Support multi-dimensional arrays e.g. a[2][64]
            dims = re.findall(r"\[\s*([^\]]+)\s*\]", rest)
            count = 1
            for d in dims:
                count *= eval_int_expr(d, env)
            sizes.append(elem_sz * count)
    if not sizes:
        return 0
    return max(sizes) if is_union else sum(sizes)


def estimate_static_smem_bytes(body: str, template_env: Dict[str, int]) -> Tuple[int, List[Tuple[str, int]]]:
    """Compute exact static `__shared__` bytes for a kernel body instantiated with `template_env`."""
    env = eval_constexpr_bindings(body, template_env)
    pruned = strip_inactive_constexpr_branches(body, env)
    env = eval_constexpr_bindings(pruned, env)

    total = 0
    breakdown: List[Tuple[str, int]] = []
    pos = 0
    # Scan all `__shared__` declarations in pruned body
    while True:
        m = re.search(r"\b__shared__\s+", pruned[pos:])
        if not m:
            break
        start = pos + m.end()
        m_agg = re.match(r"(union|struct)(?:\s+\w+)?\s*\{", pruned[start:])
        if m_agg:
            open_b = start + m_agg.end() - 1
            end_b = find_matching_brace(pruned, open_b)
            if end_b < 0:
                pos = start
                continue
            semi = pruned.find(";", end_b + 1)
            if semi < 0:
                pos = end_b + 1
                continue
            sz = _measure_block_bytes(pruned[open_b + 1 : end_b], m_agg.group(1) == "union", env)
            name = pruned[end_b + 1 : semi].strip() or m_agg.group(1)
            breakdown.append((f"{m_agg.group(1)} {name}", sz))
            total += sz
            pos = semi + 1
        else:
            semi = pruned.find(";", start)
            if semi < 0:
                break
            stmt = pruned[start:semi].strip()
            sz = _measure_block_bytes(stmt + ";", False, env)
            breakdown.append((stmt, sz))
            total += sz
            pos = semi + 1
    return total, breakdown


def extract_loop_block(body: str, header_regex: str) -> Optional[Tuple[int, int, str]]:
    m = re.search(header_regex, body)
    if not m:
        return None
    q = body.find("{", m.end())
    if q < 0:
        return None
    end_b = find_matching_brace(body, q)
    if end_b < 0:
        return None
    return (m.start(), end_b + 1, body[q + 1 : end_b])


# ----------------------------------------------------------------------------
# R1..R4 Live Source Contract Auditors
# ----------------------------------------------------------------------------

def audit_r1_f32_mulsig_4096_r2(experts_src: str) -> List[str]:
    errs: List[str] = []
    clean = strip_comments_and_strings(experts_src)

    for kname, is_mulsig in (
        ("imma_u4_c64_fw512_sk2_inline_f32_4096_r2_kernel", False),
        ("imma_u4_c64_fw512_sk2_inline_mulsig_4096_r2_kernel", True),
    ):
        tag = "MULSIG" if is_mulsig else "F32"
        fn = extract_function(clean, kname)
        if fn is None:
            errs.append(f"R1.1_{tag}_MISSING: `{kname}` not found in imma_u4_experts.hip")
            continue
        if not is_inside_musa_build(clean, fn.name_pos):
            errs.append(f"R1.1_{tag}_MUSA_GUARD: `{kname}` outside `#if defined(__MUSA_BUILD__)`")
        if not re.search(r"__launch_bounds__\s*\(\s*512\b", fn.header):
            errs.append(f"R1.1_{tag}_LAUNCH_BOUNDS: `{kname}` must declare `__launch_bounds__(512, ...)`")
        if has_global_atomic(fn.body):
            errs.append(f"R1.1_{tag}_ATOMIC: `{kname}` violates mp_21 0-atomic law")
        lmem = find_local_stack_arrays(fn.body)
        if lmem:
            errs.append(f"R1.1_{tag}_LMEM: `{kname}` has local stack arrays {lmem}")

        smem_b, brk = estimate_static_smem_bytes(fn.body, {})
        if smem_b > 2048 or smem_b == 0:
            errs.append(
                f"R1.1_{tag}_SMEM_OVER_2048: `{kname}` static SMEM={smem_b} B (must be <= 2048 B; breakdown={brk})"
            )
        if re.search(r"\bsx\s*\[\s*1024\s*\]", fn.body):
            errs.append(f"R1.1_{tag}_SX_1024_FORBIDDEN: `{kname}` still declares `sx[1024]`")

        # R1.2: 4-Pass loop (pass = 0..3) + inner tile loop (kt < 4 for SK2 or kt < 2 for M10-P1 64-CTA SK4)
        pass_loop = extract_loop_block(fn.body, r"\bfor\s*\(\s*int\s+pass\s*=\s*0\s*;\s*pass\s*<\s*4\s*;\s*\+\+pass\s*\)")
        if pass_loop is None:
            errs.append(f"R1.2_{tag}_NO_4PASS_LOOP: `{kname}` missing `for (int pass = 0; pass < 4; ++pass)`")
        else:
            p_start, p_end, p_body = pass_loop
            kt_loop = extract_loop_block(p_body, r"\bfor\s*\(\s*int\s+kt\s*=\s*0\s*;\s*kt\s*<\s*4\s*;\s*\+\+kt\s*\)")
            is_sk4 = False
            if kt_loop is None:
                kt_loop = extract_loop_block(p_body, r"\bfor\s*\(\s*int\s+kt\s*=\s*0\s*;\s*kt\s*<\s*2\s*;\s*\+\+kt\s*\)")
                is_sk4 = kt_loop is not None
            if kt_loop is None:
                errs.append(f"R1.2_{tag}_NO_KT4_LOOP: `{kname}` 4-pass missing inner `kt < 4` (SK2) or `kt < 2` (SK4) loop")
            else:
                kt_s, kt_e, kt_body = kt_loop
                if is_sk4:
                    # Wave M10-P1 64-CTA Split-K=4: ko = (k_sub * 2 + kt) * 32 + k4, row1 at + 256 (either inline or via single-ptr dp_u4_r2)
                    if not re.search(r"\(\s*k_sub\s*\*\s*2\s*\+\s*kt\s*\)\s*\*\s*32\s*\+\s*k4", kt_body):
                        errs.append(f"R1.2_{tag}_BAD_KO: `{kname}` SK4 must use `ko = (k_sub * 2 + kt) * 32 + k4`")
                    if re.search(r"sm\.sx\s*\+\s*512\b", kt_body):
                        errs.append(f"R1.2_{tag}_ROW1_STILL_512: `{kname}` still indexes row1 at `sm.sx + 512` (OOB on sx[512]!)")
                    has_row1_256 = bool(
                        re.search(r"sm\.sx\s*\+\s*256\s*\+\s*ko", kt_body)
                        or (re.search(r"sm\.sx\s*\+\s*ko", kt_body) and re.search(r"\b256\s*\+\s*off\b", fn.body))
                    )
                    if not has_row1_256:
                        errs.append(f"R1.2_{tag}_ROW1_NOT_256: `{kname}` SK4 must index row1 at +256 offset")
                    has_prefetch = bool(re.search(r"\bw_nxt\b", kt_body)) and bool(
                        re.search(r"kt\s*\+\s*1\s*<\s*2", kt_body)
                    )
                    has_tail_guard = bool(re.search(r"pass\s*(?:<\s*3|\+\s*1\s*<\s*4)", kt_body))
                else:
                    # Must index `ko = (half * 4 + kt) * 32 + k4` and row1 at `+ 256` (NOT `+ 512`)
                    if not re.search(r"\(\s*half\s*\*\s*4\s*\+\s*kt\s*\)\s*\*\s*32\s*\+\s*k4", kt_body):
                        errs.append(f"R1.2_{tag}_BAD_KO: `{kname}` must use `ko = (half * 4 + kt) * 32 + k4`")
                    if re.search(r"sm\.sx\s*\+\s*512\b", kt_body):
                        errs.append(f"R1.2_{tag}_ROW1_STILL_512: `{kname}` still indexes row1 at `sm.sx + 512` (OOB on sx[512]!)")
                    if not re.search(r"sm\.sx\s*\+\s*256\s*\+\s*ko", kt_body):
                        errs.append(f"R1.2_{tag}_ROW1_NOT_256: `{kname}` must index row1 at `sm.sx + 256 + ko`")
                    # Check 2-deep prefetch with tail guard inside kt loop (must guard against kt==3 && pass==3 OOB!)
                    has_prefetch = bool(re.search(r"\bw_nxt\b", kt_body)) and bool(
                        re.search(r"kt\s*\+\s*1\s*<\s*4", kt_body)
                    )
                    has_tail_guard = bool(
                        re.search(r"pass\s*(?:<\s*3|\+\s*1\s*<\s*4)", kt_body)
                        or re.search(r"kt\s*\+\s*1\s*<\s*4", kt_body) and not re.search(r"8u?\s*\*\s*256u?", kt_body)
                    )
                if not (has_prefetch and has_tail_guard):
                    errs.append(f"R1.2_{tag}_PREFETCH_OR_TAIL_GUARD: `{kname}` missing 2-deep prefetch or pass<3 tail guard")

                # Convergent WAR __syncthreads() BEFORE & AFTER writing sm.sx inside 4-pass loop!
                pre_kt = p_body[:kt_s]
                post_kt = p_body[kt_e:]
                if "__syncthreads()" not in pre_kt:
                    errs.append(f"R1.2_{tag}_MISSING_LOAD_SYNC: `{kname}` missing `__syncthreads()` after staging `sm.sx`")
                # WAR barrier between passes: either `if (pass > 0) __syncthreads();` before write OR `__syncthreads();` after kt loop
                first_sx_write = pre_kt.find("sm.sx")
                has_pre_war = first_sx_write > 0 and "__syncthreads()" in pre_kt[:first_sx_write]
                has_post_war = "__syncthreads()" in post_kt
                if not (has_pre_war or has_post_war):
                    errs.append(
                        f"R1.2_{tag}_MISSING_PAGE_WAR_SYNC: `{kname}` missing convergent WAR `__syncthreads()` "
                        "between passes before overwriting `sm.sx`!"
                    )

            # Zero global reload inside 4-pass loop!
            if not is_mulsig:
                if re.search(r"\bx4\s*\[|\bx\s*\+", p_body):
                    errs.append(f"R1.3_F32_RELOADS_GLOBAL: `{kname}` reloads global `x` inside 4-pass loop!")
                # Strict (tid >> 8) == (pass & 1) or half == (pass & 1) staging of q00/q01/q10/q11
                has_half_cond = bool(
                    re.search(r"(?:\(\s*tid\s*>>\s*8\s*\)|half)\s*==\s*\(\s*pass\s*&\s*1\s*\)", p_body)
                    or re.search(r"half\s*==\s*half_pass", p_body)
                )
                has_q_sel = ("q01" in p_body and "q00" in p_body and "q11" in p_body and "q10" in p_body)
                if not (has_half_cond and has_q_sel):
                    errs.append(
                        f"R1.3_F32_STAGING_MISMATCH: `{kname}` must stage `q00/q01/q10/q11` via `(tid >> 8) == (pass & 1)`"
                    )
            else:
                if re.search(r"\b(?:a4|g4)\s*\[|__expf\s*\(|expf\s*\(", p_body):
                    errs.append(f"R1.3_MULSIG_RELOAD_OR_EXPF: `{kname}` reloads `att/qg` or recomputes `expf` in 4-pass!")
                if re.search(r"\bhead\s*<\s*8\b|\bhead\s*>=\s*8\b", p_body):
                    errs.append(f"R1.3_MULSIG_STILL_8HEAD: `{kname}` still uses 8-head (`head < 8`) 2-pass indexing!")
                has_head_pass = bool(re.search(r"\(\s*head\s*>>\s*2\s*\)\s*==\s*pass", p_body))
                has_hloc = bool(re.search(r"head\s*&\s*3", p_body))
                if not (has_head_pass and has_hloc):
                    errs.append(f"R1.3_MULSIG_4HEAD_STAGE: `{kname}` must stage 4 heads/pass via `(head >> 2) == pass` & `head & 3`")

            # WAR __syncthreads() between 4-pass loop and sm.sp write
            tail_after_pass = fn.body[p_end:]
            sp_write_pos = tail_after_pass.find("sm.sp")
            if sp_write_pos < 0 or "__syncthreads()" not in tail_after_pass[:sp_write_pos]:
                errs.append(f"R1.2_{tag}_MISSING_SP_WAR_SYNC: `{kname}` missing WAR `__syncthreads()` before writing `sm.sp`")

        # Full 4096 bias check
        if not re.search(r"4096u?\s*<<\s*10", fn.body):
            errs.append(f"R1.3_{tag}_BIAS_MISSING: `{kname}` missing full `4096u << 10` dequant bias!")

    return errs


def audit_r2_gu_sk2_dedup_r2(experts_src: str) -> List[str]:
    errs: List[str] = []
    clean = strip_comments_and_strings(experts_src)
    kname = "imma_u4_moe_decode_gu_sk2_dedup_rN_256_kernel"
    fn = extract_function(clean, kname)
    if fn is None:
        return [f"R2.1_GU_MISSING: `{kname}` not found in imma_u4_experts.hip"]

    if not is_inside_musa_build(clean, fn.name_pos):
        errs.append(f"R2.1_GU_MUSA_GUARD: `{kname}` outside `#if defined(__MUSA_BUILD__)`")
    if has_global_atomic(fn.body):
        errs.append(f"R2.1_GU_ATOMIC: `{kname}` violates mp_21 0-atomic law")
    lmem = find_local_stack_arrays(fn.body)
    if lmem:
        errs.append(f"R2.1_GU_LMEM: `{kname}` has local stack arrays {lmem}")

    # R2.1: Preserve R in {2, 4, 8} & M4-E2 R=4/8 compatibility
    if not re.search(r"static_assert\s*\(\s*R\s*==\s*2\s*\|\|\s*R\s*==\s*4\s*\|\|\s*R\s*==\s*8\s*\)", fn.body):
        errs.append(f"R2.1_GU_COMPAT_R8: `{kname}` must preserve `static_assert(R == 2 || R == 4 || R == 8)`")
    if "0x0706050403020100ULL" not in fn.body or "m_sub" not in fn.body:
        errs.append(f"R2.1_GU_COMPAT_M4E2: `{kname}` broke M4-E2 R=4/8 `0x0706050403020100ULL` or `m_sub` chunking!")

    # Exact static SMEM under R=2, INLINE_TOP8=false MUST be <= 2,240 B (<= 3,072 B cliff!)
    smem_r2, brk_r2 = estimate_static_smem_bytes(fn.body, {"R": 2, "HAS_SHARED": 1, "INLINE_TOP8": 0})
    if smem_r2 > 2240 or smem_r2 == 0:
        errs.append(
            f"R2.1_GU_R2_SMEM_OVER_2240: `{kname}<2,*,false>` static SMEM={smem_r2} B "
            f"(must be <= 2240 B; breakdown={brk_r2})"
        )
    # R=8 must still fit <= 8,704 B
    smem_r8, brk_r8 = estimate_static_smem_bytes(fn.body, {"R": 8, "HAS_SHARED": 1, "INLINE_TOP8": 0})
    if smem_r8 > 8704:
        errs.append(f"R2.1_GU_R8_SMEM_REGRESSION: `{kname}<8,*,false>` static SMEM={smem_r8} B > 8704 B ({brk_r8})")

    # R2.2: Prune body for R == 2, INLINE_TOP8 == false and verify Zero-Reload 2-Pass K-Half!
    env2 = eval_constexpr_bindings(fn.body, {"R": 2, "HAS_SHARED": 1, "INLINE_TOP8": 0})
    b2 = strip_inactive_constexpr_branches(fn.body, env2)
    # This audit covers K-split GU; N18A1 exercises both projection layouts.
    if re.search(r"constexpr int stripes = SPLIT_PROJ \? 8 : 4;", b2):
        b2 = re.sub(r"\bstripes\b", "4", b2)

    # Check q0_hi / q1_hi register staging of K[1024..2047] from x_u32
    has_qhi_decl = bool(re.search(r"\bq0_hi\b", b2) and re.search(r"\bq1_hi\b", b2))
    has_256_load = bool(re.search(r"\[\s*256\s*\+\s*tid\s*\]|\[\s*tid\s*\+\s*256\s*\]", b2))
    if not (has_qhi_decl and has_256_load):
        errs.append(
            f"R2.2_GU_R2_NO_QHI_STAGING: `{kname}<2>` must stage K[1024..2047] into `q0_hi`/`q1_hi` from `x[256 + tid]`"
        )
    # Check 4-tile half split (`half * 4` and Pass 1 `+ 8 * 256u` weight offset)
    has_k4_loops = len(re.findall(r"\bfor\s*\(\s*int\s+k\s*=\s*0\s*;\s*k\s*<\s*4\s*;\s*\+\+k\s*\)", b2)) >= 2 or (
        bool(re.search(r"\bfor\s*\(\s*int\s+pass\s*=\s*0\s*;\s*pass\s*<\s*2\s*;\s*\+\+pass\s*\)", b2))
        and bool(re.search(r"\bfor\s*\(\s*int\s+k\s*=\s*0\s*;\s*k\s*<\s*4\s*;\s*\+\+k\s*\)", b2))
    )
    has_half4 = bool(re.search(r"half\s*\*\s*4", b2))
    has_pass1_weight_off = bool(
        re.search(r"(?:8u?\s*\*\s*256u?|\(\s*8\s*\+\s*k|\(\s*pass\s*\*\s*8|2048u?\b)", b2)
        and re.search(r"(?:wgp|wup)\s*(?:\[|\+=)", b2)
    )
    if not (has_k4_loops and has_half4):
        errs.append(f"R2.2_GU_R2_NO_2PASS_KHALF: `{kname}<2>` missing 2-Pass K-Half (`half * 4` + 2x `k < 4`)")
    if not has_pass1_weight_off:
        errs.append(f"R2.2_GU_R2_PASS1_WRONG_WEIGHT: `{kname}<2>` missing `+ 8 * 256u` Pass 1 weight offset!")

    # Verify sm.sx reload from q0_hi / q1_hi is bracketed by convergent __syncthreads() (before AND after)
    qhi_write = re.search(r"sm\.sx\s*\[\s*tid\s*\]\s*=\s*q0_hi\s*;", b2)
    if qhi_write is None:
        errs.append(f"R2.2_GU_R2_NO_PAGE_SWAP: `{kname}<2>` missing `sm.sx[tid] = q0_hi;` K-Half page swap")
    else:
        pre_swap = b2[max(0, qhi_write.start() - 320) : qhi_write.start()]
        post_swap = b2[qhi_write.end() : min(len(b2), qhi_write.end() + 260)]
        if "__syncthreads()" not in pre_swap or "__syncthreads()" not in post_swap:
            errs.append(
                f"R2.2_GU_R2_SWAP_WAR_SYNC: `{kname}<2>` must bracket `sm.sx[tid] = q0_hi;` with `__syncthreads()` BEFORE & AFTER!"
            )

    # Verify full 2048 bias retained
    if not re.search(r"2048u?\s*<<\s*10", b2):
        errs.append(f"R2.2_GU_R2_BIAS_MISSING: `{kname}<2>` missing `2048u << 10` bias!")

    # Verify WAR sync before writing sm.sp (accepts direct __syncthreads() or 0-shfl u4_reduce4_u32_pair_smem which ends in __syncthreads())
    sp_pos = b2.find("sm.sp")
    pre_sp = b2[max(0, sp_pos - 460) : sp_pos] if sp_pos >= 0 else ""
    if sp_pos < 0 or ("__syncthreads()" not in pre_sp and "u4_reduce4_u32_pair_smem" not in pre_sp):
        errs.append(f"R2.2_GU_R2_SP_WAR_SYNC: `{kname}<2>` missing WAR `__syncthreads()` before `sm.sp` write!")

    # R2.3: Epilogue pointer/scalar sinking into `if (half == 0 && k4 == 0)`
    ep_m = re.search(r"\bif\s*\(\s*half\s*==\s*0\s*&&\s*k4\s*==\s*0\s*\)\s*\{", b2)
    if ep_m is None:
        errs.append(f"R2.3_GU_NO_EPILOGUE: `{kname}` missing `if (half == 0 && k4 == 0)` epilogue")
    else:
        pre_ep = b2[: ep_m.start()]
        ep_end = find_matching_brace(b2, ep_m.end() - 1)
        ep_body = b2[ep_m.end() : ep_end] if ep_end > 0 else ""
        leaked_before_kloop = [
            v for v in ("g_sc_off", "g_su_off", "u_sc_off", "u_su_off", "g_oscale", "u_oscale", "out_base")
            if re.search(rf"\b(?:size_t|float|float\s*\*)\s+[^;]*\b{v}\b\s*=", pre_ep)
        ]
        if leaked_before_kloop:
            errs.append(
                f"R2.3_GU_EPILOGUE_NOT_SUNK: `{kname}` declares epilogue scalars {leaked_before_kloop} "
                "BEFORE K-loop (inflates live VGPRs across loop; sink into `if (half == 0 && k4 == 0)`!)"
            )
        if not (re.search(r"\bsh_g_sc_off\b|\bgu_scales_off\b", ep_body) and re.search(r"\bsh_h_buf\b|\bh_buf\b", ep_body)):
            errs.append(f"R2.3_GU_EPILOGUE_MISSING_SUNK_COMPUTE: `{kname}` epilogue must select scale/wsum/out_base inside `if (half == 0 && k4 == 0)`")

    return errs


def _find_g1_swap_block(s_body: str) -> Optional[str]:
    """Locate the g=0 -> g=1 SMEM page-swap block executed strictly after step==1 (end of g==0, c==1).

    Accepts two mathematically equivalent forms inside `for (int step = 0; step < 4; ++step)`:
      1) `if (step == 1) { ... }`
      2) `if (g == 0) { ... }` nested INSIDE `if (c == 1) { ... }` (provided `g = step >> 1` and `c = step & 1`).
    Rejects `if (g == 0)` placed OUTSIDE `if (c == 1)`, which would overwrite g=0 half-0 during step==0!
    """
    m = re.search(r"\bif\s*\(\s*step\s*==\s*1\s*\)\s*\{", s_body)
    if m is not None:
        end = find_matching_brace(s_body, m.end() - 1)
        return s_body[m.end() : end] if end > 0 else None

    has_gc = bool(
        re.search(r"\bg\s*=\s*step\s*>>\s*1\b", s_body)
        and re.search(r"\bc\s*=\s*step\s*&\s*1\b", s_body)
    )
    if not has_gc:
        return None
    for cm in re.finditer(r"\bif\s*\(\s*c\s*==\s*1\s*\)\s*\{", s_body):
        c_end = find_matching_brace(s_body, cm.end() - 1)
        if c_end < 0:
            continue
        c_blk = s_body[cm.end() : c_end]
        gm = re.search(r"\bif\s*\(\s*g\s*==\s*0\s*\)\s*\{", c_blk)
        if gm is not None:
            g_end = find_matching_brace(c_blk, gm.end() - 1)
            return c_blk[gm.end() : g_end] if g_end > 0 else None
    return None


def audit_r3_u3_rN_smem3k(experts_src: str) -> List[str]:
    errs: List[str] = []
    clean = strip_comments_and_strings(experts_src)

    specs = (
        ("imma_u3_g256_dense_rN_prequant_kernel", False, False, "PREQ"),
        ("imma_u3_g256_dense_rN_argmax_kernel", True, True, "ARGMAX"),
        ("imma_u3_g256_dense_rN_argmax_range_kernel", True, False, "ARGRNG"),
    )
    for kname, has_emit, has_inline_f32, tag in specs:
        fn = extract_function(clean, kname)
        if fn is None:
            errs.append(f"R3.1_{tag}_MISSING: `{kname}` not found in imma_u4_experts.hip")
            continue
        if not is_inside_musa_build(clean, fn.name_pos):
            errs.append(f"R3.1_{tag}_MUSA_GUARD: `{kname}` outside `#if defined(__MUSA_BUILD__)`")
        if has_global_atomic(fn.body):
            errs.append(f"R3.1_{tag}_ATOMIC: `{kname}` violates mp_21 0-atomic law")
        lmem = find_local_stack_arrays(fn.body)
        if lmem:
            errs.append(f"R3.1_{tag}_LMEM: `{kname}` has local stack arrays {lmem}")

        # Audit any called Wave M5-A2 R==2 helpers (`u3_load_prequant_r2_g0`, `u3_quant_f32_r2_g0`) for 0-atomic/0-LMEM/0-hidden-SMEM
        helper_smem = 0
        for hname in ("u3_load_prequant_r2_g0", "u3_quant_f32_r2_g0"):
            if f"{hname}(" in fn.body:
                hfn = extract_function(clean, hname)
                if hfn is not None:
                    if has_global_atomic(hfn.body):
                        errs.append(f"R3.1_{tag}_HELPER_ATOMIC: `{hname}` violates 0-atomic law")
                    hlmem = find_local_stack_arrays(hfn.body)
                    if hlmem:
                        errs.append(f"R3.1_{tag}_HELPER_LMEM: `{hname}` has local stack arrays {hlmem}")
                    h_sm, _ = estimate_static_smem_bytes(hfn.body, {"R": 2})
                    helper_smem += h_sm

        # R3.1: Static SMEM under R==2 (both INLINE_F32=false and true where applicable) <= 2,304 B
        test_envs = (
            [{"R": 2, "INLINE_F32": 0}, {"R": 2, "INLINE_F32": 1}]
            if has_inline_f32
            else [{"R": 2}]
        )
        for env in test_envs:
            smem_b, brk = estimate_static_smem_bytes(fn.body, env)
            total_smem = smem_b + helper_smem
            if total_smem > 2304 or smem_b == 0:
                errs.append(
                    f"R3.1_{tag}_R2_SMEM_OVER_2304 ({env}): `{kname}` static SMEM={total_smem} B "
                    f"(must be <= 2304 B; breakdown={brk}, helper={helper_smem} B)"
                )

        # Must preserve 65-word pad stride for R==2 (260) and padded stride for R==4 (520 or M10-A4 4-pass 132) + R==4 path
        if "260" not in fn.body or ("520" not in fn.body and "132" not in fn.body) or "R >= 4" not in fn.body:
            errs.append(f"R3.1_{tag}_PAD_OR_R4_LOST: `{kname}` must keep 260-word R=2 pad, 132/520-word R=4 pad, and R==4 path")

        # Must use __shared__ union when has_emit or has_inline_f32 (or R==2 sx/sm/s_wmax reuse)
        if (has_emit or has_inline_f32) and not re.search(r"\b__shared__\s+union\b", fn.body):
            errs.append(f"R3.1_{tag}_NO_SMEM_UNION: `{kname}` must union `sx` with `sm`/`s_wmax`/`s_wsum` for <= 2304 B SMEM")

        # R3.2: Prune for R == 2 and verify natural 2-Pass g=0/g=1 + O-10b 4-step 2-deep prefetch
        env2 = {"R": 2, "INLINE_F32": 1} if has_inline_f32 else {"R": 2}
        bindings2 = eval_constexpr_bindings(fn.body, env2)
        b2 = strip_inactive_constexpr_branches(fn.body, bindings2)

        step_loop = extract_loop_block(b2, r"\bfor\s*\(\s*int\s+step\s*=\s*0\s*;\s*step\s*<\s*4\s*;\s*\+\+step\s*\)")
        if step_loop is None:
            errs.append(f"R3.2_{tag}_NO_O10B_LOOP: `{kname}<2>` missing O-10b `for (int step = 0; step < 4; ++step)`")
        else:
            _, s_end, s_body = step_loop
            # O-10b 2-deep prefetch check
            if "u3_stream128_u4_rN" in s_body:
                errs.extend(_schedule.audit_stream_step(experts_src, kname))
            elif not (re.search(r"\bwa\s*=\s*wp\s*\[", b2) and re.search(r"step\s*\+\s*1\s*<\s*4", s_body)):
                errs.append(f"R3.2_{tag}_NO_O10B_PREFETCH: `{kname}<2>` missing O-10b 2-deep `wa` prefetch")
            # 2-Pass page swap at step == 1 (or nested `if (g == 0)` inside `if (c == 1)`) bracketed by __syncthreads()
            sw_blk = _find_g1_swap_block(s_body)
            if sw_blk is None:
                errs.append(
                    f"R3.2_{tag}_NO_G1_SWAP: `{kname}<2>` missing `if (step == 1)` (or `if (c == 1) ... if (g == 0)`) g=0 -> g=1 SMEM page swap!"
                )
            else:
                syncs = [m.start() for m in re.finditer(r"__syncthreads\s*\(\s*\)", sw_blk)]
                sx_writes = [m.start() for m in re.finditer(r"\bsx\s*\[", sw_blk)]
                if len(syncs) < 2 or not sx_writes or not (syncs[0] < sx_writes[0] and sx_writes[-1] < syncs[-1]):
                    errs.append(
                        f"R3.2_{tag}_SWAP_WAR_SYNC: `{kname}<2>` g=0->g=1 swap block must wrap `sx[...]` writes "
                        "with convergent `__syncthreads()` BEFORE and AFTER!"
                    )
            # In R==2 2-pass, `xoff` MUST select `k4 * 65 + c * 32` (never `gidx * 65` or inverted ternary `(R == 2) ? gidx : k4`!)
            if re.search(r"\bxoff\s*=\s*gidx\s*\*\s*65", s_body) or re.search(
                r"\bxoff\s*=\s*\(\s*\(?\s*R\s*==\s*2\s*\)?\s*\?\s*gidx\s*:\s*k4\s*\)\s*\*\s*65", s_body
            ):
                errs.append(
                    f"R3.2_{tag}_XOFF_OOB_GIDX: `{kname}<2>` computes `xoff` with `gidx * 65` under R==2 (OOB on 260-word half-sx!)"
                )
            has_k4_xoff = bool(
                re.search(r"\bk4\s*\*\s*65\s*\+\s*c\s*\*\s*32", s_body)
                or re.search(
                    r"\(\s*\(?\s*R\s*==\s*2\s*\)?\s*\?\s*k4\s*:\s*gidx\s*\)\s*\*\s*65\s*\+\s*c\s*\*\s*32",
                    s_body,
                )
            )
            if not has_k4_xoff:
                errs.append(
                    f"R3.2_{tag}_XOFF_NOT_K4: `{kname}<2>` must compute `xoff = k4 * 65 + c * 32` (or `((R == 2) ? k4 : gidx) * 65 + c * 32`)"
                )
            dp_m = re.search(r"u3_(?:dp12|stream128)_u4_rN\s*<\s*(?:R|2)\s*,\s*([A-Za-z0-9_]+)\s*>", s_body)
            stride_ok = False
            if dp_m is not None:
                s_tok = dp_m.group(1)
                if s_tok == "260":
                    stride_ok = True
                elif s_tok in bindings2 and bindings2[s_tok] == 260:
                    stride_ok = True
            if not stride_ok:
                errs.append(
                    f"R3.2_{tag}_BAD_ROW_STRIDE: `{kname}<2>` must pass RowStride==260 (literal or constexpr evaluating to 260) to the U3 dot schedule"
                )

            # R3.3: Mandatory WAR __syncthreads() after step loop BEFORE `emit_row` writes union-aliased `sm[r]`
            if has_emit:
                post_step = b2[s_end:]
                emit_def = post_step.find("emit_row")
                sm_write = re.search(r"\bsm\s*\[\s*r\s*\]\s*=", post_step)
                if sm_write is None or emit_def < 0:
                    errs.append(f"R3.3_{tag}_MISSING_EMIT: `{kname}` missing `emit_row` / `sm[r]` write")
                else:
                    first_call = re.search(r"\bemit_row\s*\(\s*0\s*,", post_step)
                    lambda_open = post_step.find("{", emit_def)
                    lambda_end = find_matching_brace(post_step, lambda_open) if lambda_open >= 0 else -1
                    outside_lambda = (
                        post_step[:emit_def] + (post_step[lambda_end + 1 : first_call.start()] if (lambda_end > 0 and first_call) else "")
                    )
                    before_k4_in_lambda = ""
                    if lambda_open >= 0 and lambda_end > lambda_open:
                        lbody = post_step[lambda_open + 1 : lambda_end]
                        k4_pos = lbody.find("if (k4 == 0)")
                        if k4_pos > 0:
                            before_k4_in_lambda = lbody[:k4_pos]
                    if "__syncthreads()" not in outside_lambda and "__syncthreads()" not in before_k4_in_lambda:
                        errs.append(
                            f"R3.3_{tag}_EMIT_WAR_SYNC: `{kname}<2>` missing convergent WAR `__syncthreads()` "
                            "between K-loop (`sx` reads) and `emit_row` (`sm[r]` union writes)!"
                        )

        # R3.2 INLINE_F32 register xsc check (no standalone `s_xsc[R]` array for R==2)
        if has_inline_f32:
            if re.search(r"\b__shared__\s+float\s+s_xsc\s*\[", b2):
                errs.append(f"R3.2_{tag}_INLINE_STILL_S_XSC: `{kname}<2,true>` should keep `xsc0/xsc1` in registers (not `__shared__ s_xsc`)")

    return errs


def audit_r4_mixed2_u3u8_r2(repack_src: str) -> List[str]:
    errs: List[str] = []
    clean = strip_comments_and_strings(repack_src)
    kname = "imma_mixed2_u3u8_r2_kernel"
    fn = extract_function(clean, kname)
    if fn is None:
        return [f"R4.1_MIXED_MISSING: `{kname}` not found in imma_repack.hip"]

    if not is_inside_musa_build(clean, fn.name_pos):
        errs.append(f"R4.1_MIXED_MUSA_GUARD: `{kname}` outside `#if defined(__MUSA_BUILD__)`")
    if has_global_atomic(fn.body):
        errs.append(f"R4.1_MIXED_ATOMIC: `{kname}` violates mp_21 0-atomic law")
    lmem = find_local_stack_arrays(fn.body)
    if lmem:
        errs.append(f"R4.1_MIXED_LMEM: `{kname}` has local stack arrays {lmem}")

    # Account for both kernel's own __shared__ AND any called `inline_quant_fp32_2048_g256*` helper's internal __shared__!
    smem_b, brk = estimate_static_smem_bytes(fn.body, {})
    for hcall in re.findall(r"\b(inline_quant_fp32_2048_[A-Za-z0-9_]+)\s*\(", fn.body):
        hfn = extract_function(clean, hcall)
        if hfn is not None:
            h_smem, h_brk = estimate_static_smem_bytes(hfn.body, {})
            smem_b += h_smem
            brk.extend((f"{hcall}::{k}", v) for k, v in h_brk)
            break

    if smem_b > 2240 or smem_b == 0:
        errs.append(
            f"R4.1_MIXED_SMEM_OVER_2240: `{kname}` static SMEM={smem_b} B (must be <= 2240 B; breakdown={brk})"
        )
    if re.search(r"\bsx\s*\[\s*1024\s*\]", fn.body):
        errs.append(f"R4.1_MIXED_SX_1024_FORBIDDEN: `{kname}` still declares `sx[1024]`")

    # R4.1: Must NOT call legacy 1-pass `inline_quant_fp32_2048_g256_to_sx` into `sx + 512`
    if "inline_quant_fp32_2048_g256_to_sx(" in fn.body:
        errs.append(f"R4.1_MIXED_LEGACY_1PASS_QUANT: `{kname}` still calls 1-pass `inline_quant_fp32_2048_g256_to_sx`")

    # R4.2: O-10b 4-step 2-deep prefetch in U3 branch (`blk < nb0`) + g=0->g=1 page swap with WAR sync
    u3_m = re.search(r"\bif\s*\(\s*blk\s*<\s*nb0\s*\)\s*\{", fn.body)
    if u3_m is None:
        errs.append(f"R4.2_MIXED_NO_U3_BRANCH: `{kname}` missing `if (blk < nb0)` U3 branch")
    else:
        u3_end = find_matching_brace(fn.body, u3_m.end() - 1)
        u3_blk = fn.body[u3_m.end() : u3_end] if u3_end > 0 else ""
        step_loop = extract_loop_block(u3_blk, r"\bfor\s*\(\s*int\s+step\s*=\s*0\s*;\s*step\s*<\s*4\s*;\s*\+\+step\s*\)")
        if step_loop is None:
            errs.append(f"R4.2_MIXED_NO_O10B_4STEP: `{kname}` U3 branch missing O-10b `for (int step = 0; step < 4; ++step)`")
        else:
            _, _, s_body = step_loop
            if not (re.search(r"\bwa\s*=\s*wp\s*\[", u3_blk) and re.search(r"step\s*\+\s*1\s*<\s*4", s_body)):
                errs.append(f"R4.2_MIXED_NO_O10B_PREFETCH: `{kname}` U3 branch missing O-10b 2-deep `wa` prefetch!")
            if re.search(r"\bsx\s*\+\s*512\b", s_body) or re.search(r"\bgidx\s*\*\s*64\b", s_body):
                errs.append(f"R4.2_MIXED_ROW1_STILL_512: `{kname}` U3 branch uses `+ 512` or `gidx * 64` (OOB on sx[512]!)")
            sw_blk = _find_g1_swap_block(s_body)
            if sw_blk is None:
                errs.append(
                    f"R4.2_MIXED_NO_G1_SWAP: `{kname}` U3 branch missing `if (step == 1)` (or `if (c == 1) ... if (g == 0)`) g=0 -> g=1 page swap"
                )
            else:
                syncs = [m.start() for m in re.finditer(r"__syncthreads\s*\(\s*\)", sw_blk)]
                sx_w = [m.start() for m in re.finditer(r"\bsx\s*\[", sw_blk)]
                if len(syncs) < 2 or not sx_w or not (syncs[0] < sx_w[0] and sx_w[-1] < syncs[-1]):
                    errs.append(
                        f"R4.2_MIXED_SWAP_WAR_SYNC: `{kname}` g=0->g=1 swap block must bracket `sx[...]` writes with `__syncthreads()` BEFORE & AFTER!"
                    )

        # R4.2: U8 branch (`else if (blk < nb0 + nb1)`) MUST delegate to `exec_c64_fw256_tile_2048_r2_2pass`!
        u8_tail = fn.body[u3_end + 1 :] if u3_end > 0 else ""
        if "exec_c64_fw256_tile_2048_rN<2>" in u8_tail:
            errs.append(
                f"R4.2_MIXED_U8_STILL_RN2: `{kname}` U8 branch still calls `exec_c64_fw256_tile_2048_rN<2>` (requires sx[1024]!)"
            )
        if "exec_c64_fw256_tile_2048_r2_2pass(" not in u8_tail:
            errs.append(
                f"R4.2_MIXED_U8_NO_2PASS_DELEGATE: `{kname}` U8 branch must delegate to `exec_c64_fw256_tile_2048_r2_2pass`"
            )

    return errs


def audit_all_m5a2(experts_src: str, repack_src: str) -> Dict[str, List[str]]:
    return {
        "R1": audit_r1_f32_mulsig_4096_r2(experts_src),
        "R2": audit_r2_gu_sk2_dedup_r2(experts_src),
        "R3": audit_r3_u3_rN_smem3k(experts_src),
        "R4": audit_r4_mixed2_u3u8_r2(repack_src),
    }


# ============================================================================
# Part 2: IEEE-754 Float32 + uint32 Mod-2^32 Bit-Exact Oracle & GuardedSMEM
# ============================================================================

def f32(x: float) -> float:
    return struct.unpack("<f", struct.pack("<f", float(x)))[0]


def f32_bits(x: float) -> int:
    return struct.unpack("<I", struct.pack("<f", float(x)))[0]


def f32_add(a: float, b: float) -> float:
    return f32(f32(a) + f32(b))


def f32_mul(a: float, b: float) -> float:
    return f32(f32(a) * f32(b))


def f32_fma(a: float, b: float, c: float) -> float:
    return f32(math.fma(f32(a), f32(b), f32(c)) if hasattr(math, "fma") else (f32(a) * f32(b) + f32(c)))


def f32_exp(x: float) -> float:
    x = f32(x)
    if x < -88.0:
        return 0.0
    if x > 88.0:
        return f32(math.exp(88.0))
    return f32(math.exp(x))


def f32_sig(x: float) -> float:
    return f32(1.0 / f32(1.0 + f32_exp(f32(-x))))


def f32_to_int_rn(x: float) -> int:
    """Round-to-nearest-even matching CUDA/MUSA `__float2int_rn`."""
    return int(round(f32(x)))


def fp16_round(x: float) -> float:
    return struct.unpack("<e", struct.pack("<e", f32(x)))[0]


def dp4a_u8(a: int, b: int, acc: int) -> int:
    s = acc
    for sh in (0, 8, 16, 24):
        s = (s + (((a >> sh) & 0xFF) * ((b >> sh) & 0xFF))) & 0xFFFFFFFF
    return s


def pack4_u8(vals: Sequence[float], inv: float) -> Tuple[int, int]:
    w = 0
    lsum = 0
    for j in range(4):
        q = max(-127, min(127, f32_to_int_rn(f32_mul(vals[j], inv)))) + 128
        lsum += q
        w |= (q & 0xFF) << (j * 8)
    return w, lsum


def det_vec(seed: int, n: int, mode: str = "normal") -> List[float]:
    if mode == "zero":
        return [0.0] * n
    if mode == "neg_zero":
        return [-0.0] * n
    if mode == "extreme":
        return [f32((1e4 if (i % 13 == 0) else -1e4 if (i % 17 == 0) else ((i * 37 + seed) % 19 - 9) * 0.25)) for i in range(n)]
    out: List[float] = []
    x = (seed * 2654435761 + 1013904223) & 0xFFFFFFFF
    for i in range(n):
        x = (1664525 * x + 1013904223) & 0xFFFFFFFF
        v = ((x >> 8) / float(1 << 24)) * 2.0 - 1.0
        if mode == "hi_spike" and i >= n // 2 and i % 64 == 7:
            v *= 50.0
        elif mode == "lo_spike" and i < n // 2 and i % 64 == 5:
            v *= 50.0
        out.append(f32(v))
    return out


class SmemWarRaceError(RuntimeError):
    """Raised when a warp writes to an SMEM address read in the current epoch without a barrier."""


class GuardedSmem:
    """Epoch-tracked shared memory that strictly detects WAR/RAW hazards across warps."""

    def __init__(self, size_words: int):
        self.size = size_words
        self.data: List[int] = [0] * size_words
        self.epoch = 0
        self.read_epoch: List[int] = [-1] * size_words
        self.write_epoch: List[int] = [-1] * size_words
        self.read_warp: List[int] = [-1] * size_words
        self.write_warp: List[int] = [-1] * size_words

    def sync(self) -> None:
        self.epoch += 1

    def write(self, idx: int, val: int, warp: int) -> None:
        if idx < 0 or idx >= self.size:
            raise IndexError(f"SMEM OOB write idx={idx} size={self.size}")
        if self.read_epoch[idx] == self.epoch and self.read_warp[idx] != warp:
            raise SmemWarRaceError(f"SMEM WAR hazard at idx={idx}: read by warp {self.read_warp[idx]}, overwritten by warp {warp} in epoch {self.epoch}")
        if self.write_epoch[idx] == self.epoch and self.write_warp[idx] != warp:
            raise SmemWarRaceError(f"SMEM WAW hazard at idx={idx}: written by warp {self.write_warp[idx]} & {warp} in epoch {self.epoch}")
        self.data[idx] = val
        self.write_epoch[idx] = self.epoch
        self.write_warp[idx] = warp

    def read(self, idx: int, warp: int) -> int:
        if idx < 0 or idx >= self.size:
            raise IndexError(f"SMEM OOB read idx={idx} size={self.size}")
        if self.write_epoch[idx] == self.epoch and self.write_warp[idx] != warp:
            raise SmemWarRaceError(f"SMEM RAW hazard at idx={idx}: written by warp {self.write_warp[idx]}, read by warp {warp} in epoch {self.epoch}")
        self.read_epoch[idx] = self.epoch
        self.read_warp[idx] = warp
        return self.data[idx]


# --- Model A: f32_4096_r2 & mulsig_4096_r2 (4-Pass sx[512] vs Reference 2-Pass sx[1024]) ---

def sim_fw512_4096_r2(
    rows: int,
    logical_n_out: int,
    is_mulsig: bool,
    mode: str,
    seed: int,
    *,
    four_pass: bool = True,
    fault: Optional[str] = None,
) -> Tuple[List[int], int, int]:
    """Simulate 1 CTA (b64=0, 64 output rows, K=4096 -> 1024 uint32 words) bit-exactly.

    Returns (y_f32_bits_flat, global_x_read_passes, smem_words_used).
    """
    # Build inputs (rows x 4096)
    x_rows: List[List[float]] = []
    if not is_mulsig:
        for r in range(rows):
            x_rows.append(det_vec(seed + r * 31, 4096, mode))
    else:
        for r in range(rows):
            att = det_vec(seed + r * 31, 4096, mode)
            qg = det_vec(seed + r * 31 + 7, 8192, mode)
            y_r = [0.0] * 4096
            for head in range(16):
                for d in range(256):
                    a = att[head * 256 + d]
                    g = qg[head * 512 + 256 + d]
                    y_r[head * 256 + d] = f32_mul(a, f32_sig(g))
            x_rows.append(y_r)

    # Quantize row 0 and row 1 (if rows == 1, row 1 mirrors row 0 as in kernel `r_src = r_slot < rows ? r_slot : 0`)
    # Track per-thread registers q00/q01/q10/q11 across 512 threads!
    q00, q01, q10, q11 = [0] * 512, [0] * 512, [0] * 512, [0] * 512
    xsc = [0.0, 0.0]
    xsu = [0, 0]
    global_passes = 1
    for r_slot in (0, 1):
        vec = x_rows[r_slot if r_slot < rows else 0]
        row_amax = 0.0
        for v in vec:
            av = abs(v)
            if av > row_amax:
                row_amax = av
        xsc[r_slot] = f32_mul(row_amax, f32(1.0 / 127.0)) if row_amax > 0.0 else 0.0
        inv = f32(127.0 / row_amax) if row_amax > 0.0 else 0.0
        su = 0
        for tid in range(512):
            if not is_mulsig:
                v0 = vec[tid * 4 : tid * 4 + 4]
                v1 = vec[(512 + tid) * 4 : (512 + tid) * 4 + 4]
            else:
                head = tid >> 5
                lane = tid & 31
                base = head * 256
                v0 = vec[base + lane * 4 : base + lane * 4 + 4]
                v1 = vec[base + (32 + lane) * 4 : base + (32 + lane) * 4 + 4]
            if row_amax > 0.0:
                w0, s0 = pack4_u8(v0, inv)
                w1, s1 = pack4_u8(v1, inv)
                su += s0 + s1
            else:
                w0, w1 = 0x80808080, 0x80808080
                su += 8 * 128
            if r_slot == 0:
                q00[tid], q01[tid] = w0, w1
            else:
                q10[tid], q11[tid] = w0, w1
        xsu[r_slot] = su & 0xFFFFFFFF

    # Deterministic U4 weights for 64 output rows x 32 k128-tiles x 4 k4 x 4 uint32 words
    rng = (seed * 747796405 + 2891336453) & 0xFFFFFFFF
    w_tiles: List[List[Tuple[int, int, int, int]]] = []  # [32][256] of uint4
    w_sums = [0] * 64
    w_scales = [f32(0.015 + 0.0005 * (r % 11)) for r in range(64)]
    for kt_abs in range(32):
        tile = []
        for l256 in range(256):
            row = l256 >> 2
            ws = []
            for _ in range(4):
                rng = (1664525 * rng + 1013904223) & 0xFFFFFFFF
                w_word = rng
                ws.append(w_word)
                for bsh in (0, 8, 16, 24):
                    byte = (w_word >> bsh) & 0xFF
                    w_sums[row] += (byte & 0xF) + ((byte >> 4) & 0xF)
            tile.append((ws[0], ws[1], ws[2], ws[3]))
        w_tiles.append(tile)

    smem_words = 512 if four_pass else 1024
    sm = GuardedSmem(smem_words)
    acc0 = [0] * 512
    acc1 = [0] * 512

    if not four_pass:
        # Reference 2-pass (sx[1024])
        for p2 in range(2):
            if p2 > 0:
                sm.sync()
            for tid in range(512):
                if not is_mulsig:
                    sm.write(tid, q00[tid] if p2 == 0 else q01[tid], tid >> 5)
                    sm.write(512 + tid, q10[tid] if p2 == 0 else q11[tid], tid >> 5)
                else:
                    head, lane = tid >> 5, tid & 31
                    if (p2 == 0 and head < 8) or (p2 == 1 and head >= 8):
                        hloc = head if p2 == 0 else (head - 8)
                        sm.write(hloc * 64 + lane, q00[tid], tid >> 5)
                        sm.write(hloc * 64 + 32 + lane, q01[tid], tid >> 5)
                        sm.write(512 + hloc * 64 + lane, q10[tid], tid >> 5)
                        sm.write(512 + hloc * 64 + 32 + lane, q11[tid], tid >> 5)
            sm.sync()
            for tid in range(512):
                half, l256 = tid >> 8, tid & 255
                k4 = l256 & 3
                for kt in range(8):
                    w = w_tiles[p2 * 16 + half * 8 + kt][l256]
                    ko = (half * 8 + kt) * 32 + k4
                    for idx_c, cw in enumerate(w):
                        lo = cw & 0x0F0F0F0F
                        hi = (cw >> 4) & 0x0F0F0F0F
                        acc0[tid] = dp4a_u8(lo, sm.read(ko + idx_c * 8, tid >> 5), acc0[tid])
                        acc0[tid] = dp4a_u8(hi, sm.read(ko + idx_c * 8 + 4, tid >> 5), acc0[tid])
                        acc1[tid] = dp4a_u8(lo, sm.read(512 + ko + idx_c * 8, tid >> 5), acc1[tid])
                        acc1[tid] = dp4a_u8(hi, sm.read(512 + ko + idx_c * 8 + 4, tid >> 5), acc1[tid])
    else:
        # Wave M5-A2 4-pass (sx[512])
        for p4 in range(4):
            if p4 > 0 and fault != "no_page_war_sync":
                sm.sync()
            for tid in range(512):
                warp = tid >> 5
                if not is_mulsig:
                    if (tid >> 8) == (p4 & 1):
                        i = tid & 255
                        sm.write(i, q01[tid] if p4 >= 2 else q00[tid], warp)
                        sm.write(256 + i, q11[tid] if p4 >= 2 else q10[tid], warp)
                else:
                    head, lane = tid >> 5, tid & 31
                    if fault == "mulsig_head8":
                        if head < 8:
                            sm.write(head * 64 + lane, q00[tid], warp)
                            sm.write(head * 64 + 32 + lane, q01[tid], warp)
                            sm.write(256 + head * 64 + lane, q10[tid], warp)
                            sm.write(256 + head * 64 + 32 + lane, q11[tid], warp)
                    else:
                        if (head >> 2) == p4:
                            hloc = head & 3
                            sm.write(hloc * 64 + lane, q00[tid], warp)
                            sm.write(hloc * 64 + 32 + lane, q01[tid], warp)
                            sm.write(256 + hloc * 64 + lane, q10[tid], warp)
                            sm.write(256 + hloc * 64 + 32 + lane, q11[tid], warp)
            sm.sync()
            for tid in range(512):
                half, l256 = tid >> 8, tid & 255
                k4 = l256 & 3
                warp = tid >> 5
                for kt in range(4):
                    w = w_tiles[p4 * 8 + half * 4 + kt][l256]
                    ko = (half * 4 + kt) * 32 + k4
                    for idx_c, cw in enumerate(w):
                        lo = cw & 0x0F0F0F0F
                        hi = (cw >> 4) & 0x0F0F0F0F
                        acc0[tid] = dp4a_u8(lo, sm.read(ko + idx_c * 8, warp), acc0[tid])
                        acc0[tid] = dp4a_u8(hi, sm.read(ko + idx_c * 8 + 4, warp), acc0[tid])
                        acc1[tid] = dp4a_u8(lo, sm.read(256 + ko + idx_c * 8, warp), acc1[tid])
                        acc1[tid] = dp4a_u8(hi, sm.read(256 + ko + idx_c * 8 + 4, warp), acc1[tid])

    # Epilogue: 4-lane shuffle + half=0/1 merge via sm.sp (offset 0..127 of sm)
    sm.sync()
    out_scale = f32(0.75)
    y_bits: List[int] = [0] * (rows * logical_n_out)
    for col in range(64):
        if col >= logical_n_out:
            continue
        s0_h0 = sum(acc0[col * 4 + k] for k in range(4)) & 0xFFFFFFFF
        s0_h1 = sum(acc0[256 + col * 4 + k] for k in range(4)) & 0xFFFFFFFF
        s1_h0 = sum(acc1[col * 4 + k] for k in range(4)) & 0xFFFFFFFF
        s1_h1 = sum(acc1[256 + col * 4 + k] for k in range(4)) & 0xFFFFFFFF
        tot0 = (s0_h0 + s0_h1) & 0xFFFFFFFF
        tot1 = (s1_h0 + s1_h1) & 0xFFFFFFFF
        ws = f32_mul(w_scales[col], out_scale)
        wsu7 = (w_sums[col] << 7) & 0xFFFFFFFF
        sd0 = (tot0 - wsu7 - ((xsu[0] << 3) & 0xFFFFFFFF) + (4096 << 10)) & 0xFFFFFFFF
        if sd0 >= 0x80000000:
            sd0 -= 0x100000000
        y_bits[col] = f32_bits(f32_mul(f32(sd0), f32_mul(ws, xsc[0])))
        if rows > 1:
            sd1 = (tot1 - wsu7 - ((xsu[1] << 3) & 0xFFFFFFFF) + (4096 << 10)) & 0xFFFFFFFF
            if sd1 >= 0x80000000:
                sd1 -= 0x100000000
            y_bits[logical_n_out + col] = f32_bits(f32_mul(f32(sd1), f32_mul(ws, xsc[1])))
    return y_bits, global_passes, smem_words * 4


# --- Model B: gu_sk2_dedup_rN_256_kernel<2> (2-Pass K-Half sx[512] vs 1-Pass sx[1024]) ---

def sim_gu_dedup_r2(
    cnt: int,
    clamp_limit: float,
    mode: str,
    seed: int,
    *,
    two_pass: bool = True,
    fault: Optional[str] = None,
) -> Tuple[List[int], int, int]:
    """Simulate 1 CTA (32 output rows, K=2048 -> 512 uint32 words) of gu_sk2_dedup_rN<2>."""
    # Pre-quantized CompactX for 2 tokens (512 uint32 words each)
    x_u32: List[List[int]] = []
    x_sc = [f32(0.03), f32(0.045)]
    x_su = [0, 0]
    for tk in range(2):
        vec = det_vec(seed + tk * 53, 2048, mode)
        amax = max((abs(v) for v in vec), default=0.0)
        x_sc[tk] = f32_mul(amax, f32(1.0 / 127.0)) if amax > 0.0 else 0.0
        inv = f32(127.0 / amax) if amax > 0.0 else 0.0
        row_u = []
        su = 0
        for i in range(512):
            if amax > 0.0:
                w, s = pack4_u8(vec[i * 4 : i * 4 + 4], inv)
                row_u.append(w)
                su += s
            else:
                row_u.append(0x80808080)
                su += 4 * 128
        x_u32.append(row_u)
        x_su[tk] = su & 0xFFFFFFFF

    # Deterministic gate + up weights: 16 k128-tiles x 128 lanes (32 rows x 4 k4)
    rng = (seed * 1103515245 + 12345) & 0xFFFFFFFF
    wg_tiles, wu_tiles = [], []
    wg_sum, wu_sum = [0] * 32, [0] * 32
    wg_sc = [f32(0.02 + 0.001 * (r % 7)) for r in range(32)]
    wu_sc = [f32(0.018 + 0.001 * (r % 9)) for r in range(32)]
    for kt in range(16):
        gt, ut = [], []
        for lt in range(128):
            row = lt >> 2
            gw, uw = [], []
            for _ in range(4):
                rng = (1664525 * rng + 1013904223) & 0xFFFFFFFF
                g_val = rng
                rng = (1664525 * rng + 1013904223) & 0xFFFFFFFF
                u_val = rng
                gw.append(g_val)
                uw.append(u_val)
                for bsh in (0, 8, 16, 24):
                    gb = (g_val >> bsh) & 0xFF
                    ub = (u_val >> bsh) & 0xFF
                    wg_sum[row] += (gb & 0xF) + ((gb >> 4) & 0xF)
                    wu_sum[row] += (ub & 0xF) + ((ub >> 4) & 0xF)
            gt.append((gw[0], gw[1], gw[2], gw[3]))
            ut.append((uw[0], uw[1], uw[2], uw[3]))
        wg_tiles.append(gt)
        wu_tiles.append(ut)

    smem_words = 512 if two_pass else 1024
    sm = GuardedSmem(smem_words)
    ag0, ag1 = [0] * 256, [0] * 256
    au0, au1 = [0] * 256, [0] * 256
    q0_hi, q1_hi = [0] * 256, [0] * 256

    if not two_pass:
        for tid in range(256):
            w = tid >> 5
            sm.write(tid * 2, x_u32[0][tid * 2], w)
            sm.write(tid * 2 + 1, x_u32[0][tid * 2 + 1], w)
            if cnt >= 2:
                sm.write(512 + tid * 2, x_u32[1][tid * 2], w)
                sm.write(512 + tid * 2 + 1, x_u32[1][tid * 2 + 1], w)
        sm.sync()
        for tid in range(256):
            half, lt = tid >> 7, tid & 127
            k4, w = lt & 3, tid >> 5
            kt_beg = half * 8
            for k in range(8):
                ko = (kt_beg + k) * 32 + k4
                g, u = wg_tiles[kt_beg + k][lt], wu_tiles[kt_beg + k][lt]
                for c_i in range(4):
                    glo, ghi = g[c_i] & 0x0F0F0F0F, (g[c_i] >> 4) & 0x0F0F0F0F
                    ulo, uhi = u[c_i] & 0x0F0F0F0F, (u[c_i] >> 4) & 0x0F0F0F0F
                    ag0[tid] = dp4a_u8(glo, sm.read(ko + c_i * 8, w), ag0[tid])
                    ag0[tid] = dp4a_u8(ghi, sm.read(ko + c_i * 8 + 4, w), ag0[tid])
                    au0[tid] = dp4a_u8(ulo, sm.read(ko + c_i * 8, w), au0[tid])
                    au0[tid] = dp4a_u8(uhi, sm.read(ko + c_i * 8 + 4, w), au0[tid])
                    if cnt >= 2:
                        ag1[tid] = dp4a_u8(glo, sm.read(512 + ko + c_i * 8, w), ag1[tid])
                        ag1[tid] = dp4a_u8(ghi, sm.read(512 + ko + c_i * 8 + 4, w), ag1[tid])
                        au1[tid] = dp4a_u8(ulo, sm.read(512 + ko + c_i * 8, w), au1[tid])
                        au1[tid] = dp4a_u8(uhi, sm.read(512 + ko + c_i * 8 + 4, w), au1[tid])
    else:
        # Zero-Reload 2-Pass K-Half
        for tid in range(256):
            w = tid >> 5
            sm.write(tid, x_u32[0][tid], w)
            q0_hi[tid] = x_u32[0][256 + tid]
            if cnt >= 2:
                sm.write(256 + tid, x_u32[1][tid], w)
                q1_hi[tid] = x_u32[1][256 + tid]
        sm.sync()
        for p2 in range(2):
            if p2 == 1:
                sm.sync()
                for tid in range(256):
                    w = tid >> 5
                    sm.write(tid, q0_hi[tid], w)
                    if cnt >= 2:
                        sm.write(256 + tid, q1_hi[tid], w)
                sm.sync()
            for tid in range(256):
                half, lt = tid >> 7, tid & 127
                k4, w = lt & 3, tid >> 5
                kt_base = (half * 8) if fault == "gu_half_kt8" else (half * 4)
                w_off = 0 if (p2 == 1 and fault == "gu_pass1_wrong_w") else (p2 * 8)
                for k in range(4):
                    ko = (kt_base + k) * 32 + k4
                    g = wg_tiles[w_off + kt_base + k][lt]
                    u = wu_tiles[w_off + kt_base + k][lt]
                    for c_i in range(4):
                        glo, ghi = g[c_i] & 0x0F0F0F0F, (g[c_i] >> 4) & 0x0F0F0F0F
                        ulo, uhi = u[c_i] & 0x0F0F0F0F, (u[c_i] >> 4) & 0x0F0F0F0F
                        ag0[tid] = dp4a_u8(glo, sm.read(ko + c_i * 8, w), ag0[tid])
                        ag0[tid] = dp4a_u8(ghi, sm.read(ko + c_i * 8 + 4, w), ag0[tid])
                        au0[tid] = dp4a_u8(ulo, sm.read(ko + c_i * 8, w), au0[tid])
                        au0[tid] = dp4a_u8(uhi, sm.read(ko + c_i * 8 + 4, w), au0[tid])
                        if cnt >= 2:
                            ag1[tid] = dp4a_u8(glo, sm.read(256 + ko + c_i * 8, w), ag1[tid])
                            ag1[tid] = dp4a_u8(ghi, sm.read(256 + ko + c_i * 8 + 4, w), ag1[tid])
                            au1[tid] = dp4a_u8(ulo, sm.read(256 + ko + c_i * 8, w), au1[tid])
                            au1[tid] = dp4a_u8(uhi, sm.read(256 + ko + c_i * 8 + 4, w), au1[tid])

    sm.sync()
    out_bits: List[int] = []
    for slot_i in range(cnt):
        for col in range(32):
            ag_arr = ag0 if slot_i == 0 else ag1
            au_arr = au0 if slot_i == 0 else au1
            dg = (sum(ag_arr[col * 4 + k] for k in range(4)) + sum(ag_arr[128 + col * 4 + k] for k in range(4))) & 0xFFFFFFFF
            du = (sum(au_arr[col * 4 + k] for k in range(4)) + sum(au_arr[128 + col * 4 + k] for k in range(4))) & 0xFFFFFFFF
            sg_i = (dg - ((wg_sum[col] << 7) & 0xFFFFFFFF) - ((x_su[slot_i] << 3) & 0xFFFFFFFF) + (2048 << 10)) & 0xFFFFFFFF
            su_i = (du - ((wu_sum[col] << 7) & 0xFFFFFFFF) - ((x_su[slot_i] << 3) & 0xFFFFFFFF) + (2048 << 10)) & 0xFFFFFFFF
            if sg_i >= 0x80000000:
                sg_i -= 0x100000000
            if su_i >= 0x80000000:
                su_i -= 0x100000000
            gv = f32_mul(f32(sg_i), f32_mul(wg_sc[col], x_sc[slot_i]))
            uv = f32_mul(f32(su_i), f32_mul(wu_sc[col], x_sc[slot_i]))
            if clamp_limit > 0.0:
                gv = min(gv, f32(clamp_limit))
                uv = min(max(uv, f32(-clamp_limit)), f32(clamp_limit))
            val = f32_mul(f32(gv / f32(1.0 + f32_exp(f32(-gv)))), uv)
            out_bits.append(f32_bits(val))
    return out_bits, 1, smem_words * 4 + 16 * 4


# --- Model C: u3_g256_dense_rN_{prequant,argmax,argmax_range}<2> (2-Pass g=0/g=1 vs 1-Pass) ---

def _u3_dp12(w0: int, w1: int, w2: int, sx_read, base_off: int, acc: int) -> int:
    ks = [
        w0 & 0x07070707,
        (w0 >> 3) & 0x07070707,
        ((w0 >> 6) & 0x03030303) | ((w1 << 2) & 0x04040404),
        (w1 >> 1) & 0x07070707,
        (w1 >> 4) & 0x07070707,
        ((w1 >> 7) & 0x01010101) | ((w2 << 1) & 0x06060606),
        (w2 >> 2) & 0x07070707,
        (w2 >> 5) & 0x07070707,
    ]
    for j in range(8):
        acc = dp4a_u8(ks[j], sx_read(base_off + j), acc)
    return acc


def sim_u3_r2_argmax(
    rem: int,
    logical_n_out: int,
    block_start: int,
    inline_f32: bool,
    mode: str,
    seed: int,
    *,
    two_pass: bool = True,
    fault: Optional[str] = None,
) -> Tuple[List[Tuple[int, int, int]], int]:
    """Simulate 1 CTA (local_b=0, glob_b64=block_start, 64 vocab rows) of u3_g256_dense_rN<2>.

    Returns ([(bmax_bits, bidx, bsum_bits) for ri in 0..rem-1], smem_bytes).
    """
    # Build input rows (strictly length `rem` to catch OOB reads when rem==1!)
    x_f32: List[List[float]] = [det_vec(seed + ri * 41, 2048, mode) for ri in range(rem)]
    x_u32: List[List[int]] = []
    x_sc: List[float] = []
    for ri in range(rem):
        amax = max((abs(v) for v in x_f32[ri]), default=0.0)
        sc = f32_mul(amax, f32(1.0 / 127.0)) if amax > 1e-12 else 0.0
        inv = f32(127.0 / amax) if amax > 1e-12 else 0.0
        x_sc.append(sc)
        row_u = []
        for i in range(512):
            if amax > 1e-12:
                w, _ = pack4_u8(x_f32[ri][i * 4 : i * 4 + 4], inv)
                row_u.append(w)
            else:
                row_u.append(0x80808080)
        x_u32.append(row_u)

    # Deterministic U3 weights: 12 uint4/thread for 256 threads + uint2 w_meta[256]
    rng = (seed * 2246822519 + 3266489917) & 0xFFFFFFFF
    wp: List[List[Tuple[int, int, int, int]]] = []  # [12][256]
    for s in range(12):
        row = []
        for tid in range(256):
            ws = []
            for _ in range(4):
                rng = (1664525 * rng + 1013904223) & 0xFFFFFFFF
                ws.append(rng)
            row.append((ws[0], ws[1], ws[2], ws[3]))
        wp.append(row)
    w_meta: List[Tuple[int, int]] = []
    for tid in range(256):
        sc0 = struct.unpack("<H", struct.pack("<e", f32(0.012 + 0.001 * (tid % 5))))[0]
        sc1 = struct.unpack("<H", struct.pack("<e", f32(0.015 + 0.001 * (tid % 7))))[0]
        w_meta.append((sc0 | (900 << 16), sc1 | (880 << 16)))

    row_stride = 260 if two_pass else 520
    sm = GuardedSmem(2 * row_stride)
    sxs = [0] * 16
    q_hi0, q_hi1 = [0] * 256, [0] * 256

    if not two_pass:
        for ri in range(rem):
            for tid in range(256):
                w0 = tid * 2
                pad_off = (w0 >> 6) * 65 + (w0 & 63)
                p0, p1 = x_u32[ri][w0], x_u32[ri][w0 + 1]
                sm.write(ri * 520 + pad_off, p0, tid >> 5)
                sm.write(ri * 520 + pad_off + 1, p1, tid >> 5)
            for gidx in range(8):
                sxs[ri * 8 + gidx] = sum(
                    dp4a_u8(x_u32[ri][gidx * 64 + j], 0x01010101, 0) for j in range(64)
                ) & 0xFFFFFFFF
        sm.sync()
    else:
        # Wave M5-A2 2-Pass g=0/g=1: load/quant g=0 into sx[2*260], hold g=1 in regs q_hi0/q_hi1
        load_rows = 2 if (inline_f32 and fault == "inline_rem_oob") else rem
        for ri in range(load_rows):
            row_u = x_u32[ri]  # raises IndexError if rem==1 and fault=="inline_rem_oob"!
            for tid in range(256):
                pad_lo = (tid >> 6) * 65 + (tid & 63)
                sm.write(ri * 260 + pad_lo, row_u[tid], tid >> 5)
                if ri == 0:
                    q_hi0[tid] = row_u[256 + tid]
                else:
                    q_hi1[tid] = row_u[256 + tid]
            for gidx in range(8):
                if fault == "u3_bad_g1_sxs" and gidx >= 4:
                    sxs[ri * 8 + gidx] = 0
                else:
                    sxs[ri * 8 + gidx] = sum(
                        dp4a_u8(row_u[gidx * 64 + j], 0x01010101, 0) for j in range(64)
                    ) & 0xFFFFFFFF
        sm.sync()

    acc0, acc1 = [0.0] * 256, [0.0] * 256
    a0, a1 = [0] * 256, [0] * 256
    for step in range(4):
        g = step >> 1
        c = step & 1
        for tid in range(256):
            k4 = tid & 3
            warp = tid >> 5
            gidx = g * 4 + k4
            if two_pass and fault != "u3_bad_xoff":
                xoff = k4 * 65 + c * 32
            else:
                xoff = gidx * 65 + c * 32
            wa = wp[step * 3 + 0][tid]
            wbv = wp[step * 3 + 1][tid]
            wcv = wp[step * 3 + 2][tid]
            rd0 = lambda idx, w=warp: sm.read(idx, w)
            rd1 = lambda idx, w=warp: sm.read(row_stride + idx, w)
            for (t0, t1, t2, doff) in (
                (wa[0], wa[1], wa[2], 0),
                (wa[3], wbv[0], wbv[1], 8),
                (wbv[2], wbv[3], wcv[0], 16),
                (wcv[1], wcv[2], wcv[3], 24),
            ):
                a0[tid] = _u3_dp12(t0, t1, t2, rd0, xoff + doff, a0[tid])
                if rem >= 2:
                    a1[tid] = _u3_dp12(t0, t1, t2, rd1, xoff + doff, a1[tid])
            if c == 1:
                m = w_meta[tid][0] if g == 0 else w_meta[tid][1]
                sc = struct.unpack("<e", struct.pack("<H", m & 0xFFFF))[0]
                wsu8 = ((m >> 16) << 8) & 0xFFFFFFFF
                d0 = (((a0[tid] << 1) & 0xFFFFFFFF) - wsu8 - ((sxs[gidx] * 7) & 0xFFFFFFFF) + 256 * 896) & 0xFFFFFFFF
                if d0 >= 0x80000000:
                    d0 -= 0x100000000
                acc0[tid] = f32_fma(f32(d0), f32(sc), acc0[tid])
                if rem >= 2:
                    d1 = (((a1[tid] << 1) & 0xFFFFFFFF) - wsu8 - ((sxs[8 + gidx] * 7) & 0xFFFFFFFF) + 256 * 896) & 0xFFFFFFFF
                    if d1 >= 0x80000000:
                        d1 -= 0x100000000
                    acc1[tid] = f32_fma(f32(d1), f32(sc), acc1[tid])
                a0[tid] = 0
                a1[tid] = 0
        if two_pass and step == 1:
            sm.sync()
            for tid in range(256):
                pad_hi = (tid >> 6) * 65 + (tid & 63)
                sm.write(pad_hi, q_hi0[tid], tid >> 5)
                if rem >= 2:
                    sm.write(260 + pad_hi, q_hi1[tid], tid >> 5)
            sm.sync()

    # Reduce across k4 and emit_row into union-aliased sm[0..63]
    if two_pass and fault != "u3_no_emit_war_sync":
        sm.sync()
    elif not two_pass:
        sm.sync()

    out_scale = f32(0.5)
    results: List[Tuple[int, int, int]] = []
    for ri in range(rem):
        acc_arr = acc0 if ri == 0 else acc1
        sm_vals = [float("-inf")] * 64
        for r in range(64):
            # 4-lane shuffle sum (butterfly 1 then 2)
            p01 = f32_add(acc_arr[r * 4 + 0], acc_arr[r * 4 + 1])
            p23 = f32_add(acc_arr[r * 4 + 2], acc_arr[r * 4 + 3])
            tot = f32_add(p01, p23)
            row_id = block_start * 64 + r
            v = f32_mul(tot, f32_mul(x_sc[ri], out_scale))
            if fault == "u3_no_tail_mask":
                val = v
            else:
                val = v if (row_id < logical_n_out and not math.isnan(v)) else float("-inf")
            # Write into union-aliased sm[r] (tests WAR hazard if sync was omitted!)
            sm.write(r, f32_bits(val), (r * 4) >> 5)
            sm_vals[r] = val
        sm.sync()
        m_val = float("-inf")
        m_idx = logical_n_out
        for r in range(64):
            v = sm_vals[r]
            idx = (block_start * 64 + r) if v > float("-inf") else logical_n_out
            if fault == "u3_bad_tiebreak":
                if v >= m_val:
                    m_val, m_idx = v, idx
            else:
                if v > m_val or (v == m_val and idx < m_idx):
                    m_val, m_idx = v, idx
        esum = f32(0.0)
        if m_val > float("-inf"):
            for r in range(64):
                v = sm_vals[r]
                if v > float("-inf") and v > f32(m_val - f32(20.0)):
                    esum = f32_add(esum, f32_exp(f32(v - m_val)))
        results.append((f32_bits(m_val), m_idx, f32_bits(esum)))
        if ri + 1 < rem:
            sm.sync()

    smem_bytes = (2 * 260 * 4 + 16 * 4) if two_pass else (2 * 520 * 4 + 16 * 4 + 64 * 4 + (8 + 64 if inline_f32 else 0))
    return results, smem_bytes


# --- Model D: imma_mixed2_u3u8_r2 (U3 2-pass + U8 exec_c64_fw256_tile_2048_r2_2pass) ---

def sim_mixed2_u3u8_r2(
    rows: int,
    mode: str,
    seed: int,
    *,
    two_pass: bool = True,
    fault: Optional[str] = None,
) -> Tuple[List[int], List[int], int]:
    """Simulate both U3 (b0, 64 rows) and U8 (b1, 64 rows) outputs of imma_mixed2_u3u8_r2_kernel.

    Returns (y0_u3_bits, y1_u8_bits, smem_bytes).
    """
    x_rows = [det_vec(seed + r * 61, 2048, mode) for r in range(rows)]
    x_u32: List[List[int]] = []
    xsc = [0.0, 0.0]
    xsu = [0, 0]
    sxs = [[0] * 8, [0] * 8]
    for ri in range(2):
        vec = x_rows[ri if ri < rows else 0]
        amax = max((abs(v) for v in vec), default=0.0)
        xsc[ri] = f32_mul(amax, f32(1.0 / 127.0)) if amax > 1e-12 else 0.0
        inv = f32(127.0 / amax) if amax > 1e-12 else 0.0
        row_u = []
        for i in range(512):
            if amax > 1e-12:
                w, _ = pack4_u8(vec[i * 4 : i * 4 + 4], inv)
                row_u.append(w)
            else:
                row_u.append(0x80808080)
        x_u32.append(row_u)
        for gidx in range(8):
            sxs[ri][gidx] = sum(dp4a_u8(row_u[gidx * 64 + j], 0x01010101, 0) for j in range(64)) & 0xFFFFFFFF
        xsu[ri] = sum(sxs[ri]) & 0xFFFFFFFF

    # Deterministic U8 weights (b1): 32 k64-tiles x 256 lanes
    rng = (seed * 374761393 + 668265263) & 0xFFFFFFFF
    w_u8: List[List[Tuple[int, int, int, int]]] = []
    w_u8_sum = [0] * 64
    w_u8_sc = [f32(0.01 + 0.0007 * (r % 13)) for r in range(64)]
    for kt in range(32):
        tile = []
        for tid in range(256):
            row = tid >> 2
            ws = []
            for _ in range(4):
                rng = (1664525 * rng + 1013904223) & 0xFFFFFFFF
                ws.append(rng)
                for bsh in (0, 8, 16, 24):
                    w_u8_sum[row] += (rng >> bsh) & 0xFF
            tile.append((ws[0], ws[1], ws[2], ws[3]))
        w_u8.append(tile)

    # U8 branch execution: compare 1-pass vs 2-pass (`exec_c64_fw256_tile_2048_r2_2pass`)
    sm = GuardedSmem(512 if two_pass else 1024)
    q0_hi, q1_hi = [0] * 256, [0] * 256
    if not two_pass:
        for tid in range(256):
            sm.write(tid * 2, x_u32[0][tid * 2], tid >> 5)
            sm.write(tid * 2 + 1, x_u32[0][tid * 2 + 1], tid >> 5)
            sm.write(512 + tid * 2, x_u32[1][tid * 2], tid >> 5)
            sm.write(512 + tid * 2 + 1, x_u32[1][tid * 2 + 1], tid >> 5)
        sm.sync()
        a0, a1 = [0] * 256, [0] * 256
        for tid in range(256):
            k4 = tid & 3
            for kt in range(32):
                w = w_u8[kt][tid]
                ko = kt * 16 + k4
                for j in range(4):
                    a0[tid] = dp4a_u8(w[j], sm.read(ko + j * 4, tid >> 5), a0[tid])
                    a1[tid] = dp4a_u8(w[j], sm.read(512 + ko + j * 4, tid >> 5), a1[tid])
    else:
        for tid in range(256):
            if fault == "mixed_interleaved_q_layout":
                # BUG: writes tid*2 into sx[tid] and tid*2+1 into q_hi (wrong layout for r2_2pass!)
                sm.write(tid, x_u32[0][tid * 2], tid >> 5)
                q0_hi[tid] = x_u32[0][tid * 2 + 1]
                sm.write(256 + tid, x_u32[1][tid * 2], tid >> 5)
                q1_hi[tid] = x_u32[1][tid * 2 + 1]
            else:
                sm.write(tid, x_u32[0][tid], tid >> 5)
                q0_hi[tid] = x_u32[0][256 + tid]
                sm.write(256 + tid, x_u32[1][tid], tid >> 5)
                q1_hi[tid] = x_u32[1][256 + tid]
        sm.sync()
        a0, a1 = [0] * 256, [0] * 256
        for p2 in range(2):
            if p2 == 1:
                sm.sync()
                for tid in range(256):
                    sm.write(tid, q0_hi[tid], tid >> 5)
                    sm.write(256 + tid, q1_hi[tid], tid >> 5)
                sm.sync()
            for tid in range(256):
                k4 = tid & 3
                for kt in range(16):
                    w = w_u8[p2 * 16 + kt][tid]
                    ko = kt * 16 + k4
                    for j in range(4):
                        a0[tid] = dp4a_u8(w[j], sm.read(ko + j * 4, tid >> 5), a0[tid])
                        a1[tid] = dp4a_u8(w[j], sm.read(256 + ko + j * 4, tid >> 5), a1[tid])

    y1_bits = [0] * (rows * 64)
    for col in range(64):
        d0 = sum(a0[col * 4 + k] for k in range(4)) & 0xFFFFFFFF
        sd0 = (d0 - (((w_u8_sum[col] + xsu[0]) << 7) & 0xFFFFFFFF) + 2048 * 16384) & 0xFFFFFFFF
        if sd0 >= 0x80000000:
            sd0 -= 0x100000000
        y1_bits[col] = f32_bits(f32_mul(f32(sd0), f32_mul(w_u8_sc[col], xsc[0])))
        if rows > 1:
            d1 = sum(a1[col * 4 + k] for k in range(4)) & 0xFFFFFFFF
            sd1 = (d1 - (((w_u8_sum[col] + xsu[1]) << 7) & 0xFFFFFFFF) + 2048 * 16384) & 0xFFFFFFFF
            if sd1 >= 0x80000000:
                sd1 -= 0x100000000
            y1_bits[64 + col] = f32_bits(f32_mul(f32(sd1), f32_mul(w_u8_sc[col], xsc[1])))

    # Also verify U3 branch (reusing sim_u3_r2_argmax math via bit-exact 2-pass)
    u3_res, _ = sim_u3_r2_argmax(rows, 64, 0, False, mode, seed + 5, two_pass=two_pass)
    y0_sig = [r[0] for r in u3_res]
    smem_bytes = (512 * 4 + 16 * 4) if two_pass else (1024 * 4 + 16 * 4 + 32)
    return y0_sig, y1_bits, smem_bytes


# ============================================================================
# Part 3: Two Distinct Golden C++ Styles (0-FP) + 18 Single-Fault Mutants
# ============================================================================

GOLDEN_EXPERTS_STYLE_A = r"""
#if defined(__MUSA_BUILD__)
__global__ void __launch_bounds__(512, 2)
imma_u4_c64_fw512_sk2_inline_f32_4096_r2_kernel(const uint4* __restrict__ w_u4,
                                                const float* __restrict__ w_scales,
                                                const uint32_t* __restrict__ w_sums,
                                                const float* __restrict__ x,
                                                float* __restrict__ y,
                                                int logical_n_out, int rows, float out_scale) {
    const int tid = int(threadIdx.x);
    const int b64 = int(blockIdx.x);
    const int half = tid >> 8;
    const int l256 = tid & 255;
    const int k4 = l256 & 3;
    __shared__ union {
        uint32_t sx[512];
        float s_wmax[16];
        uint32_t s_wsum[16];
        struct { unsigned int sp0[64]; unsigned int sp1[64]; } sp;
    } sm;
    float xsc0 = 0.0f, xsc1 = 0.0f;
    uint32_t xsu0 = 0u, xsu1 = 0u, q00 = 0x80808080u, q01 = 0x80808080u, q10 = 0x80808080u, q11 = 0x80808080u;
    const uint4* wp = w_u4 + size_t(b64) * 32u * 256u + size_t(half * 4) * 256u + size_t(l256);
    unsigned int acc0 = 0u, acc1 = 0u;
    uint4 w_cur = wp[0];
#pragma unroll 1
    for (int pass = 0; pass < 4; ++pass) {
        if (pass > 0) __syncthreads();
        if ((tid >> 8) == (pass & 1)) {
            sm.sx[l256] = (pass >= 2) ? q01 : q00;
            sm.sx[256 + l256] = (pass >= 2) ? q11 : q10;
        }
        __syncthreads();
#pragma unroll 1
        for (int kt = 0; kt < 4; ++kt) {
            uint4 w_nxt{};
            if (kt + 1 < 4) w_nxt = wp[size_t(kt + 1) * 256u];
            else if (pass < 3) w_nxt = wp[8u * 256u];
            const int ko = (half * 4 + kt) * 32 + k4;
            const uint32_t* xp0 = sm.sx + ko;
            const uint32_t* xp1 = sm.sx + 256 + ko;
            acc0 = __dp4a(w_cur.x & 0x0F0F0F0Fu, xp0[0], acc0);
            acc1 = __dp4a(w_cur.x & 0x0F0F0F0Fu, xp1[0], acc1);
            w_cur = w_nxt;
        }
        wp += 8u * 256u;
    }
    __syncthreads();
    if (half == 1 && k4 == 0) { sm.sp.sp0[l256 >> 2] = acc0; sm.sp.sp1[l256 >> 2] = acc1; }
    __syncthreads();
    if (half == 0 && k4 == 0) {
        const int col = l256 >> 2;
        const int row = b64 * 64 + col;
        if (row < logical_n_out) {
            y[row] = float(int32_t((acc0 + sm.sp.sp0[col]) - (w_sums[row] << 7) - (xsu0 << 3) + (4096u << 10))) * (w_scales[row] * out_scale * xsc0);
        }
    }
}

__global__ void __launch_bounds__(512, 2)
imma_u4_c64_fw512_sk2_inline_mulsig_4096_r2_kernel(const uint4* __restrict__ w_u4,
                                                   const float* __restrict__ w_scales,
                                                   const uint32_t* __restrict__ w_sums,
                                                   const float* __restrict__ att,
                                                   const float* __restrict__ qg,
                                                   float* __restrict__ y,
                                                   int logical_n_out, int rows, float out_scale) {
    const int tid = int(threadIdx.x);
    const int b64 = int(blockIdx.x);
    const int head = tid >> 5;
    const int lane = tid & 31;
    const int half = tid >> 8;
    const int l256 = tid & 255;
    const int k4 = l256 & 3;
    __shared__ union {
        uint32_t sx[512];
        float s_wmax[16];
        uint32_t s_wsum[16];
        struct { unsigned int sp0[64]; unsigned int sp1[64]; } sp;
    } sm;
    float xsc0 = 0.0f, xsc1 = 0.0f;
    uint32_t xsu0 = 0u, xsu1 = 0u, q00 = 0x80808080u, q01 = 0x80808080u, q10 = 0x80808080u, q11 = 0x80808080u;
    const uint4* wp = w_u4 + size_t(b64) * 32u * 256u + size_t(half * 4) * 256u + size_t(l256);
    unsigned int acc0 = 0u, acc1 = 0u;
    uint4 w_cur = wp[0];
#pragma unroll 1
    for (int pass = 0; pass < 4; ++pass) {
        if (pass > 0) __syncthreads();
        if ((head >> 2) == pass) {
            const int hloc = head & 3;
            sm.sx[hloc * 64 + lane] = q00;
            sm.sx[hloc * 64 + 32 + lane] = q01;
            sm.sx[256 + hloc * 64 + lane] = q10;
            sm.sx[256 + hloc * 64 + 32 + lane] = q11;
        }
        __syncthreads();
#pragma unroll 1
        for (int kt = 0; kt < 4; ++kt) {
            uint4 w_nxt{};
            if (kt + 1 < 4) w_nxt = wp[size_t(kt + 1) * 256u];
            else if (pass < 3) w_nxt = wp[8u * 256u];
            const int ko = (half * 4 + kt) * 32 + k4;
            const uint32_t* xp0 = sm.sx + ko;
            const uint32_t* xp1 = sm.sx + 256 + ko;
            acc0 = __dp4a(w_cur.x & 0x0F0F0F0Fu, xp0[0], acc0);
            acc1 = __dp4a(w_cur.x & 0x0F0F0F0Fu, xp1[0], acc1);
            w_cur = w_nxt;
        }
        wp += 8u * 256u;
    }
    __syncthreads();
    if (half == 1 && k4 == 0) { sm.sp.sp0[l256 >> 2] = acc0; sm.sp.sp1[l256 >> 2] = acc1; }
    __syncthreads();
    if (half == 0 && k4 == 0) {
        const int col = l256 >> 2;
        const int row = b64 * 64 + col;
        if (row < logical_n_out) {
            y[row] = float(int32_t((acc0 + sm.sp.sp0[col]) - (w_sums[row] << 7) - (xsu0 << 3) + (4096u << 10))) * (w_scales[row] * out_scale * xsc0);
        }
    }
}

template <int R, bool HAS_SHARED, bool INLINE_TOP8>
__global__ void __launch_bounds__(256, R == 2 ? 4 : 3)
imma_u4_moe_decode_gu_sk2_dedup_rN_256_kernel(const void* const* __restrict__ d_slots_layer,
                                              const float* __restrict__ rl, int n_expert,
                                              int32_t* __restrict__ d_ids, float* __restrict__ d_wts,
                                              const uint32_t* __restrict__ x_u32,
                                              const float* __restrict__ x_scales,
                                              const uint32_t* __restrict__ x_sums,
                                              float* __restrict__ h_buf,
                                              size_t gate_off, size_t up_off,
                                              size_t gu_scales_off, size_t gu_wsums_off,
                                              int n, int rr, float clamp_limit,
                                              const uint8_t* __restrict__ sh_gate_base, size_t sh_g_sc_off, size_t sh_g_su_off,
                                              const uint8_t* __restrict__ sh_up_base, size_t sh_u_sc_off, size_t sh_u_su_off,
                                              float* __restrict__ sh_h_buf, float sh_clamp, float sh_g_scale, float sh_u_scale) {
    static_assert(R == 2 || R == 4 || R == 8);
    constexpr int kSubR = (R == 2) ? 2 : 4;
    constexpr int kMaxSlots = R * 8;
    constexpr int kSxWords = (R == 2) ? 512 : (kSubR * 512);
    const int b32 = int(blockIdx.x);
    const int a = int(blockIdx.y);
    const int tid = int(threadIdx.x);
    const bool is_sh = HAS_SHARED && (a == rr);
    __shared__ union {
        uint32_t sx[kSxWords];
        struct { unsigned int sp_g[kSubR * 32]; unsigned int sp_u[kSubR * 32]; } sp;
    } sm;
    __shared__ int32_t s_ti[kMaxSlots];
    if (!is_sh) {
        if (tid < kMaxSlots) s_ti[tid] = (tid < rr) ? d_ids[tid] : -1;
        __syncthreads();
    }
    int cnt = is_sh ? n : 1;
    uint64_t dst_pack = is_sh ? 0x0706050403020100ULL : uint64_t(a);
    uint64_t tok_pack = is_sh ? 0x0706050403020100ULL : uint64_t(a >> 3);
    int eid = is_sh ? 0 : s_ti[a];
    const uint8_t* g_ptr = is_sh ? sh_gate_base : (static_cast<const uint8_t*>(d_slots_layer[eid]) + gate_off);
    const uint8_t* u_ptr = is_sh ? sh_up_base : (static_cast<const uint8_t*>(d_slots_layer[eid]) + up_off);
    const int half = tid >> 7;
    const int lt = tid & 127;
    const int k4 = lt & 3;
    const int b64 = b32 >> 1;
    const int lane_off = (b32 & 1) * 128 + lt;
    if constexpr (R == 2) {
        const uint32_t* x0 = x_u32 + size_t(tok_pack & 0xFFu) * 512u;
        sm.sx[tid] = x0[tid];
        uint32_t q0_hi = x0[256 + tid];
        uint32_t q1_hi = 0u;
        if (cnt >= 2) {
            const uint32_t* x1 = x_u32 + size_t((tok_pack >> 8) & 0xFFu) * 512u;
            sm.sx[256 + tid] = x1[tid];
            q1_hi = x1[256 + tid];
        }
        __syncthreads();
        const int kt_base = half * 4;
        const size_t w_base = size_t(b64) * 16u * 256u + size_t(lane_off) + size_t(kt_base) * 256u;
        const uint4* wgp = reinterpret_cast<const uint4*>(g_ptr) + w_base;
        const uint4* wup = reinterpret_cast<const uint4*>(u_ptr) + w_base;
        unsigned int ag0 = 0u, ag1 = 0u, au0 = 0u, au1 = 0u;
        uint4 g = wgp[0];
        uint4 u = wup[0];
#pragma unroll 1
        for (int k = 0; k < 4; ++k) {
            const int ko = (kt_base + k) * 32 + k4;
            ag0 = __dp4a(g.x & 0x0F0F0F0Fu, sm.sx[ko], ag0);
            if (cnt >= 2) ag1 = __dp4a(g.x & 0x0F0F0F0Fu, sm.sx[256 + ko], ag1);
            g = (k + 1 < 4) ? wgp[size_t(k + 1) * 256u] : wgp[8u * 256u];
            au0 = __dp4a(u.x & 0x0F0F0F0Fu, sm.sx[ko], au0);
            if (cnt >= 2) au1 = __dp4a(u.x & 0x0F0F0F0Fu, sm.sx[256 + ko], au1);
            u = (k + 1 < 4) ? wup[size_t(k + 1) * 256u] : wup[8u * 256u];
        }
        __syncthreads();
        sm.sx[tid] = q0_hi;
        if (cnt >= 2) sm.sx[256 + tid] = q1_hi;
        __syncthreads();
#pragma unroll 1
        for (int k = 0; k < 4; ++k) {
            const int ko = (kt_base + k) * 32 + k4;
            ag0 = __dp4a(g.x & 0x0F0F0F0Fu, sm.sx[ko], ag0);
            if (cnt >= 2) ag1 = __dp4a(g.x & 0x0F0F0F0Fu, sm.sx[256 + ko], ag1);
            if (k + 1 < 4) g = wgp[size_t(8 + k + 1) * 256u];
            au0 = __dp4a(u.x & 0x0F0F0F0Fu, sm.sx[ko], au0);
            if (cnt >= 2) au1 = __dp4a(u.x & 0x0F0F0F0Fu, sm.sx[256 + ko], au1);
            if (k + 1 < 4) u = wup[size_t(8 + k + 1) * 256u];
        }
        __syncthreads();
        if (half == 1 && k4 == 0) {
            const int col = lt >> 2;
            sm.sp.sp_g[col] = ag0; sm.sp.sp_u[col] = au0;
            if (cnt >= 2) { sm.sp.sp_g[32 + col] = ag1; sm.sp.sp_u[32 + col] = au1; }
        }
        __syncthreads();
        if (half == 0 && k4 == 0) {
            const int col = lt >> 2;
            const int row = b32 * 32 + col;
            const size_t g_sc_off = is_sh ? sh_g_sc_off : gu_scales_off;
            const size_t g_su_off = is_sh ? sh_g_su_off : gu_wsums_off;
            const size_t u_sc_off = is_sh ? sh_u_sc_off : gu_scales_off;
            const size_t u_su_off = is_sh ? sh_u_su_off : gu_wsums_off;
            const float g_oscale = is_sh ? sh_g_scale : 1.0f;
            const float u_oscale = is_sh ? sh_u_scale : 1.0f;
            const float cl = is_sh ? sh_clamp : clamp_limit;
            float* out_base = is_sh ? sh_h_buf : h_buf;
            const uint32_t wgs7 = reinterpret_cast<const uint32_t*>(g_ptr + g_su_off)[row] << 7;
            const int32_t sg_i = int32_t((ag0 + sm.sp.sp_g[col]) - wgs7 - (x_sums[0] << 3) + (2048u << 10));
            out_base[row] = float(sg_i) * g_oscale * u_oscale * cl;
        }
    } else {
        for (int off = 0; off < cnt; off += kSubR) {
            const int m_sub = min(kSubR, cnt - off);
            if (m_sub >= 2) sm.sx[512 + tid] = 0u;
            if (off + kSubR < cnt) __syncthreads();
        }
    }
}

template <int R>
__global__ void __launch_bounds__(256, 4)
imma_u3_g256_dense_rN_prequant_kernel(const uint4* __restrict__ w_u4,
                                      const uint2* __restrict__ w_meta,
                                      const uint32_t* __restrict__ x_u32,
                                      const float* __restrict__ x_scales,
                                      float* __restrict__ y,
                                      int logical_n_out, int total_rows, float out_scale) {
    const int tid = int(threadIdx.x);
    const int b64 = int(blockIdx.x);
    const int row_base = int(blockIdx.y) * R;
    const int rem = min(R, total_rows - row_base);
    if (rem <= 0) return;
    const int r = tid >> 2;
    const int k4 = tid & 3;
    constexpr int kSxStride = (R == 2) ? 260 : 520;
    __shared__ uint32_t sx[R * kSxStride];
    __shared__ uint32_t sxs[R * 8];
    const uint4* wp = w_u4 + size_t(b64) * 12u * 256u + size_t(tid);
    const uint2 wm = w_meta[size_t(b64) * 256u + size_t(tid)];
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    uint32_t a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
    if constexpr (R == 2) {
        const int pad_lo = (tid >> 6) * 65 + (tid & 63);
        const uint32_t* xr0 = x_u32 + size_t(row_base) * 512u;
        sx[pad_lo] = xr0[tid];
        const uint32_t q0_hi = xr0[256 + tid];
        uint32_t q1_hi = 0u;
        if (1 < rem) {
            const uint32_t* xr1 = x_u32 + size_t(row_base + 1) * 512u;
            sx[260 + pad_lo] = xr1[tid];
            q1_hi = xr1[256 + tid];
        }
        __syncthreads();
        uint4 wa = wp[0];
#pragma unroll 1
        for (int step = 0; step < 4; ++step) {
            const int g = step >> 1;
            const int c = step & 1;
            const int gidx = g * 4 + k4;
            const int xoff = k4 * 65 + c * 32;
            const uint4* wc = wp + size_t(step * 3) * 256u;
            const uint4 wbv = wc[256u];
            u3_dp12_u4_rN<2, 260>(wa.x, wa.y, wa.z, sx, xoff + 0, rem, a0, a1, a2, a3);
            const uint4 wcv = wc[512u];
            if (step + 1 < 4) wa = wp[size_t((step + 1) * 3) * 256u];
            u3_dp12_u4_rN<2, 260>(wcv.y, wcv.z, wcv.w, sx, xoff + 24, rem, a0, a1, a2, a3);
            if (step == 1) {
                __syncthreads();
                sx[pad_lo] = q0_hi;
                if (1 < rem) sx[260 + pad_lo] = q1_hi;
                __syncthreads();
            }
        }
    } else {
        if constexpr (R >= 4) { u3_dp12_u4_rN<R, 520>(0, 0, 0, sx, 0, rem, a0, a1, a2, a3); }
    }
    if (k4 == 0 && b64 * 64 + r < logical_n_out) y[b64 * 64 + r] = acc0 * (x_scales[row_base] * out_scale);
}

template <int R, bool INLINE_F32 = false>
__global__ void __launch_bounds__(256, R == 4 ? 3 : 4)
imma_u3_g256_dense_rN_argmax_kernel(const uint4* __restrict__ w_u4,
                                    const uint2* __restrict__ w_meta,
                                    const float* __restrict__ x_f32,
                                    const uint32_t* __restrict__ x_u32,
                                    const float* __restrict__ x_scales,
                                    float* __restrict__ bmax,
                                    int32_t* __restrict__ bidx,
                                    float* __restrict__ bsum,
                                    int num_blocks, int logical_n_out,
                                    int total_rows, float out_scale) {
    static_assert(R == 2 || R == 4);
    const int tid = int(threadIdx.x);
    const int b64 = int(blockIdx.x);
    const int row_base = int(blockIdx.y) * R;
    const int rem = min(R, total_rows - row_base);
    if (rem <= 0) return;
    const int r = tid >> 2;
    const int k4 = tid & 3;
    constexpr int kSxStride = (R == 2) ? 260 : 520;
    __shared__ union {
        uint32_t sx[R * kSxStride];
        float sm[64];
        float s_wmax[8];
        uint32_t s_wsum[8];
    } u;
    __shared__ uint32_t sxs[R * 8];
    float xsc0 = 0.0f, xsc1 = 0.0f;
    const uint4* wp = w_u4 + size_t(b64) * 12u * 256u + size_t(tid);
    const uint2 wm = w_meta[size_t(b64) * 256u + size_t(tid)];
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    uint32_t a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
    if constexpr (R == 2) {
        const int pad_lo = (tid >> 6) * 65 + (tid & 63);
        uint32_t q0_hi = 0u, q1_hi = 0u;
        __syncthreads();
        uint4 wa = wp[0];
#pragma unroll 1
        for (int step = 0; step < 4; ++step) {
            const int g = step >> 1;
            const int c = step & 1;
            const int gidx = g * 4 + k4;
            const int xoff = k4 * 65 + c * 32;
            const uint4* wc = wp + size_t(step * 3) * 256u;
            const uint4 wbv = wc[256u];
            u3_dp12_u4_rN<2, 260>(wa.x, wa.y, wa.z, u.sx, xoff + 0, rem, a0, a1, a2, a3);
            const uint4 wcv = wc[512u];
            if (step + 1 < 4) wa = wp[size_t((step + 1) * 3) * 256u];
            u3_dp12_u4_rN<2, 260>(wcv.y, wcv.z, wcv.w, u.sx, xoff + 24, rem, a0, a1, a2, a3);
            if (step == 1) {
                __syncthreads();
                u.sx[pad_lo] = q0_hi;
                if (1 < rem) u.sx[260 + pad_lo] = q1_hi;
                __syncthreads();
            }
        }
    } else {
        if constexpr (R >= 4) { u3_dp12_u4_rN<R, 520>(0, 0, 0, u.sx, 0, rem, a0, a1, a2, a3); }
    }
    __syncthreads();
    auto emit_row = [&](int ri, float acc_v, bool need_end_sync) {
        if (k4 == 0) {
            const float row_xsc = (ri == 0) ? xsc0 : xsc1;
            u.sm[r] = acc_v * (row_xsc * out_scale);
        }
        __syncthreads();
        if (need_end_sync) __syncthreads();
    };
    emit_row(0, acc0, R >= 2 && 1 < rem);
    if constexpr (R >= 2) if (1 < rem) emit_row(1, acc1, R >= 3 && 2 < rem);
}

template <int R>
__global__ void __launch_bounds__(256, R == 4 ? 3 : 4)
imma_u3_g256_dense_rN_argmax_range_kernel(const uint4* __restrict__ w_u4,
                                          const uint2* __restrict__ w_meta,
                                          const uint32_t* __restrict__ x_u32,
                                          const float* __restrict__ x_scales,
                                          float* __restrict__ bmax,
                                          int32_t* __restrict__ bidx,
                                          float* __restrict__ bsum,
                                          int block_start, int num_blocks,
                                          int logical_n_out, int total_rows, float out_scale) {
    static_assert(R == 2 || R == 4);
    const int tid = int(threadIdx.x);
    const int local_b = int(blockIdx.x);
    const int glob_b64 = block_start + local_b;
    const int row_base = int(blockIdx.y) * R;
    const int rem = min(R, total_rows - row_base);
    if (rem <= 0) return;
    const int r = tid >> 2;
    const int k4 = tid & 3;
    constexpr int kSxStride = (R == 2) ? 260 : 520;
    __shared__ union {
        uint32_t sx[R * kSxStride];
        float sm[64];
    } u;
    __shared__ uint32_t sxs[R * 8];
    const uint4* wp = w_u4 + size_t(local_b) * 12u * 256u + size_t(tid);
    const uint2 wm = w_meta[size_t(local_b) * 256u + size_t(tid)];
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    uint32_t a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
    if constexpr (R == 2) {
        const int pad_lo = (tid >> 6) * 65 + (tid & 63);
        uint32_t q0_hi = 0u, q1_hi = 0u;
        __syncthreads();
        uint4 wa = wp[0];
#pragma unroll 1
        for (int step = 0; step < 4; ++step) {
            const int g = step >> 1;
            const int c = step & 1;
            const int gidx = g * 4 + k4;
            const int xoff = k4 * 65 + c * 32;
            const uint4* wc = wp + size_t(step * 3) * 256u;
            const uint4 wbv = wc[256u];
            u3_dp12_u4_rN<2, 260>(wa.x, wa.y, wa.z, u.sx, xoff + 0, rem, a0, a1, a2, a3);
            const uint4 wcv = wc[512u];
            if (step + 1 < 4) wa = wp[size_t((step + 1) * 3) * 256u];
            u3_dp12_u4_rN<2, 260>(wcv.y, wcv.z, wcv.w, u.sx, xoff + 24, rem, a0, a1, a2, a3);
            if (step == 1) {
                __syncthreads();
                u.sx[pad_lo] = q0_hi;
                if (1 < rem) u.sx[260 + pad_lo] = q1_hi;
                __syncthreads();
            }
        }
    } else {
        if constexpr (R >= 4) { u3_dp12_u4_rN<R, 520>(0, 0, 0, u.sx, 0, rem, a0, a1, a2, a3); }
    }
    __syncthreads();
    auto emit_row = [&](int ri, float acc_v, bool need_end_sync) {
        if (k4 == 0) {
            u.sm[r] = acc_v * (x_scales[row_base + ri] * out_scale);
        }
        __syncthreads();
        if (need_end_sync) __syncthreads();
    };
    emit_row(0, acc0, R >= 2 && 1 < rem);
    if constexpr (R >= 2) if (1 < rem) emit_row(1, acc1, R >= 3 && 2 < rem);
}
#endif
"""

GOLDEN_REPACK_STYLE_A = r"""
#if defined(__MUSA_BUILD__)
__device__ __forceinline__ void inline_quant_fp32_2048_g256_r2_half0(
    const float* __restrict__ x, int rows, uint32_t* sx,
    uint32_t* sxs0, uint32_t* sxs1,
    float& xsc0, uint32_t& xsu0, uint32_t& q0_hi,
    float& xsc1, uint32_t& xsu1, uint32_t& q1_hi) {
    __shared__ float s_wmax[8];
    __shared__ uint32_t s_wsum[8];
    sx[threadIdx.x] = 0x80808080u;
    q0_hi = 0x80808080u; q1_hi = 0x80808080u;
    xsc0 = 0.0f; xsu0 = 0u; xsc1 = 0.0f; xsu1 = 0u;
    __syncthreads();
}

__global__ void __launch_bounds__(256, 4)
imma_mixed2_u3u8_r2_kernel(const float* __restrict__ x, int rows,
                           const void* b0, size_t meta0, float* y0, int no0, int nb0, float os0,
                           const void* b1, size_t sc1, size_t ws1, float* y1, int no1, int nb1, float os1) {
    __shared__ uint32_t sx[512];
    __shared__ uint32_t sxs0[8];
    __shared__ uint32_t sxs1[8];
    float xsc0 = 0.0f, xsc1 = 0.0f;
    uint32_t xsu0 = 0u, xsu1 = 0u, q0_hi = 0u, q1_hi = 0u;
    inline_quant_fp32_2048_g256_r2_half0(x, rows, sx, sxs0, sxs1, xsc0, xsu0, q0_hi, xsc1, xsu1, q1_hi);
    const int blk = int(blockIdx.x);
    if (blk < nb0) {
        const int tid = int(threadIdx.x);
        const int r = tid >> 2;
        const int k4 = tid & 3;
        const auto* wb = static_cast<const uint8_t*>(b0);
        const uint4* wp = reinterpret_cast<const uint4*>(wb) + size_t(blk) * 12u * 256u + size_t(tid);
        const uint2 wm = reinterpret_cast<const uint2*>(wb + meta0)[size_t(blk) * 256u + size_t(tid)];
        float acc0 = 0.0f, acc1 = 0.0f;
        uint32_t a0 = 0u, a1 = 0u;
        uint4 wa = wp[0];
#pragma unroll 1
        for (int step = 0; step < 4; ++step) {
            const int g = step >> 1;
            const int c = step & 1;
            const int gidx = g * 4 + k4;
            const uint32_t* xp0 = sx + k4 * 64 + c * 32;
            const uint32_t* xp1 = sx + 256 + k4 * 64 + c * 32;
            const uint4* wc = wp + size_t(step * 3) * 256u;
            const uint4 wbv = wc[256u];
            a0 = u3_dp12_repack(wa.x, wa.y, wa.z, xp0 + 0, a0);
            if (rows > 1) a1 = u3_dp12_repack(wa.x, wa.y, wa.z, xp1 + 0, a1);
            const uint4 wcv = wc[512u];
            if (step + 1 < 4) wa = wp[size_t((step + 1) * 3) * 256u];
            a0 = u3_dp12_repack(wcv.y, wcv.z, wcv.w, xp0 + 24, a0);
            if (rows > 1) a1 = u3_dp12_repack(wcv.y, wcv.z, wcv.w, xp1 + 24, a1);
            if (c == 1) {
                const uint32_t m = (g == 0) ? wm.x : wm.y;
                const float sc = 1.0f;
                const uint32_t wsu8 = (m >> 16) << 8;
                acc0 = fmaf(float(int32_t((a0 << 1) - wsu8 - sxs0[gidx] * 7u + 256u * 896u)), sc, acc0);
                if (rows > 1) acc1 = fmaf(float(int32_t((a1 << 1) - wsu8 - sxs1[gidx] * 7u + 256u * 896u)), sc, acc1);
                a0 = 0u; a1 = 0u;
            }
            if (step == 1) {
                __syncthreads();
                sx[tid] = q0_hi;
                if (rows > 1) sx[256 + tid] = q1_hi;
                __syncthreads();
            }
        }
        if (k4 == 0 && blk * 64 + r < no0) y0[blk * 64 + r] = acc0 * (xsc0 * os0);
    } else if (blk < nb0 + nb1) {
        exec_c64_fw256_tile_2048_r2_2pass(false, b1, sc1, ws1, y1, no1, os1, blk - nb0, rows, sx,
                                          xsc0, xsu0, q0_hi, xsc1, xsu1, q1_hi);
    }
}
#endif
"""

# Golden Style B: Equivalent alternative idiomatic写法 (post-loop WAR sync, 3-phase union in gu_dedup,
# `half == half_pass`, `if (c == 1) { ... if (g == 0) }` swap, `((R == 2) ? k4 : gidx)` + `kRowStride`,
# `s_wmax/s_wsum` unioned inside mixed2_u3u8_r2, `__syncthreads()` inside emit_row)
GOLDEN_EXPERTS_STYLE_B = (
    GOLDEN_EXPERTS_STYLE_A
    .replace(
        "if (pass > 0) __syncthreads();\n        if ((tid >> 8) == (pass & 1)) {",
        "const int half_pass = pass & 1;\n        if (half == half_pass) {",
    )
    .replace(
        "wp += 8u * 256u;\n    }",
        "wp += 8u * 256u;\n        if (pass < 3) __syncthreads();\n    }",
    )
    .replace(
        "    __shared__ union {\n        uint32_t sx[kSxWords];\n        struct { unsigned int sp_g[kSubR * 32]; unsigned int sp_u[kSubR * 32]; } sp;\n    } sm;\n    __shared__ int32_t s_ti[kMaxSlots];",
        "    __shared__ union {\n        int32_t s_ti[kMaxSlots];\n        uint32_t sx[kSxWords];\n        struct { unsigned int sp_g[kSubR * 32]; unsigned int sp_u[kSubR * 32]; } sp;\n    } sm;\n    int32_t* const s_ti = sm.s_ti;",
    )
    .replace(
        "constexpr int kSxStride = (R == 2) ? 260 : 520;",
        "constexpr int kRowStride = (R == 2) ? 260 : 520;",
    )
    .replace("uint32_t sx[R * kSxStride];", "uint32_t sx[R * kRowStride];")
    .replace("const int xoff = k4 * 65 + c * 32;", "const int xoff = ((R == 2) ? k4 : gidx) * 65 + c * 32;")
    .replace("u3_dp12_u4_rN<2, 260>(", "u3_dp12_u4_rN<R, kRowStride>(")
    .replace(
        "            if (step == 1) {\n                __syncthreads();\n                u.sx[pad_lo] = q0_hi;\n                if (1 < rem) u.sx[260 + pad_lo] = q1_hi;\n                __syncthreads();\n            }",
        "            if (c == 1) {\n                if (g == 0) {\n                    __syncthreads();\n                    u.sx[pad_lo] = q0_hi;\n                    if (1 < rem) u.sx[260 + pad_lo] = q1_hi;\n                    __syncthreads();\n                }\n            }",
    )
    .replace(
        "    __syncthreads();\n    auto emit_row = [&](int ri, float acc_v, bool need_end_sync) {\n        if (k4 == 0) {",
        "    auto emit_row = [&](int ri, float acc_v, bool need_end_sync) {\n        __syncthreads();\n        if (k4 == 0) {",
    )
)

GOLDEN_REPACK_STYLE_B = (
    GOLDEN_REPACK_STYLE_A
    .replace(
        "    __shared__ uint32_t sx[512];\n    __shared__ uint32_t sxs0[8];\n    __shared__ uint32_t sxs1[8];",
        "    __shared__ union {\n        uint32_t sx[512];\n        float s_wmax[8];\n        uint32_t s_wsum[8];\n    } sm;\n    uint32_t* const sx = sm.sx;\n    __shared__ uint32_t sxs[16];\n    uint32_t* const sxs0 = sxs;\n    uint32_t* const sxs1 = sxs + 8;",
    )
    .replace(
        "                a0 = 0u; a1 = 0u;\n            }\n            if (step == 1) {\n                __syncthreads();\n                sx[tid] = q0_hi;\n                if (rows > 1) sx[256 + tid] = q1_hi;\n                __syncthreads();\n            }",
        "                a0 = 0u; a1 = 0u;\n                if (g == 0) {\n                    __syncthreads();\n                    sx[tid] = q0_hi;\n                    if (rows > 1) sx[256 + tid] = q1_hi;\n                    __syncthreads();\n                }\n            }",
    )
)


MUTANTS: List[Tuple[str, str, str, str, str, str]] = [
    # (name, base_style, target_file, old_substr, new_substr, expected_err_prefix)
    ("M01_f32_keeps_sx1024", "A", "experts", "uint32_t sx[512];\n        float s_wmax[16];", "uint32_t sx[1024];\n        float s_wmax[16];", "R1.1_F32_SMEM_OVER_2048"),
    ("M02_f32_missing_page_war_sync", "A", "experts", "if (pass > 0) __syncthreads();\n        if ((tid >> 8) == (pass & 1))", "if ((tid >> 8) == (pass & 1))", "R1.2_F32_MISSING_PAGE_WAR_SYNC"),
    ("M03_f32_reloads_global_x", "A", "experts", "sm.sx[l256] = (pass >= 2) ? q01 : q00;", "sm.sx[l256] = uint32_t(x4[l256].x) + ((pass >= 2) ? q01 : q00);", "R1.3_F32_RELOADS_GLOBAL"),
    ("M04_mulsig_head8_bug", "A", "experts", "if ((head >> 2) == pass) {\n            const int hloc = head & 3;", "if (head < 8) {\n            const int hloc = head;", "R1.3_MULSIG_STILL_8HEAD"),
    ("M05_mulsig_bias_removed", "A", "experts", " + (4096u << 10))) * (w_scales[row] * out_scale * xsc0);\n        }\n    }\n}\n\ntemplate <int R, bool HAS_SHARED", " + (2048u << 10))) * (w_scales[row] * out_scale * xsc0);\n        }\n    }\n}\n\ntemplate <int R, bool HAS_SHARED", "R1.3_MULSIG_BIAS_MISSING"),
    ("M06_f32_injects_atomic", "A", "experts", "acc0 = __dp4a(w_cur.x & 0x0F0F0F0Fu, xp0[0], acc0);", "atomicAdd(&acc0, 1u); acc0 = __dp4a(w_cur.x & 0x0F0F0F0Fu, xp0[0], acc0);", "R1.1_F32_ATOMIC"),
    ("M07_f32_injects_lmem", "A", "experts", "unsigned int acc0 = 0u, acc1 = 0u;", "unsigned int acc0 = 0u, acc1 = 0u; float spill[8];", "R1.1_F32_LMEM"),
    ("M08_gu_drops_r8_static_assert", "A", "experts", "static_assert(R == 2 || R == 4 || R == 8);", "static_assert(R == 2 || R == 4);", "R2.1_GU_COMPAT_R8"),
    ("M09_gu_r2_smem_still_4096", "A", "experts", "constexpr int kSxWords = (R == 2) ? 512 : (kSubR * 512);", "constexpr int kSxWords = kSubR * 512;", "R2.1_GU_R2_SMEM_OVER_2240"),
    ("M10_gu_r2_swap_missing_sync", "A", "experts", "__syncthreads();\n        sm.sx[tid] = q0_hi;\n        if (cnt >= 2) sm.sx[256 + tid] = q1_hi;\n        __syncthreads();", "sm.sx[tid] = q0_hi;\n        if (cnt >= 2) sm.sx[256 + tid] = q1_hi;\n        __syncthreads();", "R2.2_GU_R2_SWAP_WAR_SYNC"),
    ("M11_gu_epilogue_not_sunk", "A", "experts", "const int half = tid >> 7;", "const size_t g_sc_off = is_sh ? sh_g_sc_off : gu_scales_off;\n    const int half = tid >> 7;", "R2.3_GU_EPILOGUE_NOT_SUNK"),
    ("M12_u3_argmax_smem_over_2304", "A", "experts", "constexpr int kSxStride = (R == 2) ? 260 : 520;\n    __shared__ union {\n        uint32_t sx[R * kSxStride];\n        float sm[64];\n        float s_wmax[8];", "constexpr int kSxStride = 520;\n    __shared__ union {\n        uint32_t sx[R * kSxStride];\n        float sm[64];\n        float s_wmax[8];", "R3.1_ARGMAX_R2_SMEM_OVER_2304"),
    ("M13_u3_argmax_missing_g1_swap_sync", "A", "experts", "if (step == 1) {\n                __syncthreads();\n                u.sx[pad_lo] = q0_hi;\n                if (1 < rem) u.sx[260 + pad_lo] = q1_hi;\n                __syncthreads();\n            }\n        }\n    } else {\n        if constexpr (R >= 4) { u3_dp12_u4_rN<R, 520>(0, 0, 0, u.sx, 0, rem, a0, a1, a2, a3); }\n    }\n    __syncthreads();\n    auto emit_row = [&](int ri, float acc_v, bool need_end_sync) {\n        if (k4 == 0) {\n            const float row_xsc", "if (step == 1) {\n                u.sx[pad_lo] = q0_hi;\n                if (1 < rem) u.sx[260 + pad_lo] = q1_hi;\n                __syncthreads();\n            }\n        }\n    } else {\n        if constexpr (R >= 4) { u3_dp12_u4_rN<R, 520>(0, 0, 0, u.sx, 0, rem, a0, a1, a2, a3); }\n    }\n    __syncthreads();\n    auto emit_row = [&](int ri, float acc_v, bool need_end_sync) {\n        if (k4 == 0) {\n            const float row_xsc", "R3.2_ARGMAX_SWAP_WAR_SYNC"),
    ("M14_u3_argmax_emit_missing_war_sync", "A", "experts", "    __syncthreads();\n    auto emit_row = [&](int ri, float acc_v, bool need_end_sync) {\n        if (k4 == 0) {\n            const float row_xsc", "    auto emit_row = [&](int ri, float acc_v, bool need_end_sync) {\n        if (k4 == 0) {\n            const float row_xsc", "R3.3_ARGMAX_EMIT_WAR_SYNC"),
    ("M15_u3_preq_xoff_gidx_oob", "A", "experts", "const int xoff = k4 * 65 + c * 32;\n            const uint4* wc = wp + size_t(step * 3) * 256u;\n            const uint4 wbv = wc[256u];\n            u3_dp12_u4_rN<2, 260>(wa.x, wa.y, wa.z, sx,", "const int xoff = gidx * 65 + c * 32;\n            const uint4* wc = wp + size_t(step * 3) * 256u;\n            const uint4 wbv = wc[256u];\n            u3_dp12_u4_rN<2, 260>(wa.x, wa.y, wa.z, sx,", "R3.2_PREQ_XOFF_OOB_GIDX"),
    ("M16_mixed_u3u8_sx1024", "A", "repack", "__shared__ uint32_t sx[512];", "__shared__ uint32_t sx[1024];", "R4.1_MIXED_SMEM_OVER_2240"),
    ("M17_mixed_u3u8_drops_o10b_prefetch", "A", "repack", "if (step + 1 < 4) wa = wp[size_t((step + 1) * 3) * 256u];", "wa = wc[0];", "R4.2_MIXED_NO_O10B_PREFETCH"),
    ("M18_mixed_u3u8_calls_old_rN2", "A", "repack", "exec_c64_fw256_tile_2048_r2_2pass(false, b1, sc1, ws1, y1, no1, os1, blk - nb0, rows, sx,\n                                          xsc0, xsu0, q0_hi, xsc1, xsu1, q1_hi);", "exec_c64_fw256_tile_2048_rN<2>(false, b1, sc1, ws1, y1, no1, os1, blk - nb0, rows, sx, xsc0, xsu0, xsc1, xsu1, 0, 0, 0, 0);", "R4.2_MIXED_U8_STILL_RN2"),
    ("M19_u3_swap_outside_c1_corrupts_step0", "B", "repack", "                a0 = 0u; a1 = 0u;\n                if (g == 0) {\n                    __syncthreads();\n                    sx[tid] = q0_hi;\n                    if (rows > 1) sx[256 + tid] = q1_hi;\n                    __syncthreads();\n                }\n            }", "                a0 = 0u; a1 = 0u;\n            }\n            if (g == 0) {\n                __syncthreads();\n                sx[tid] = q0_hi;\n                if (rows > 1) sx[256 + tid] = q1_hi;\n                __syncthreads();\n            }", "R4.2_MIXED_NO_G1_SWAP"),
    ("M20_u3_xoff_ternary_inverted", "B", "experts", "const int xoff = ((R == 2) ? k4 : gidx) * 65 + c * 32;", "const int xoff = ((R == 2) ? gidx : k4) * 65 + c * 32;", "R3.2_PREQ_XOFF_OOB_GIDX"),
]


# ============================================================================
# Part 4: Unittest Harness (CCT Table + Counterexamples + Meta-QA + Live Repo)
# ============================================================================

class TestWaveM5A2R2Smem3kCliff(unittest.TestCase):
    def test_01_cct_0ulp_oracle_matrix(self) -> None:
        """20-row Algorithm-G Constrained Combinatorial Matrix across all 4 kernel families."""
        # Family A: f32_4096_r2 & mulsig_4096_r2 (6 rows)
        a_cases = [
            # (name, rows, n_out, is_mulsig, mode, seed)
            ("A1_f32_r2_normal",       2, 64, False, "normal",   11),
            ("A2_f32_r1_unaligned",    1, 13, False, "hi_spike", 17),
            ("A3_f32_r2_all_zero",     2, 64, False, "zero",     23),
            ("A4_mulsig_r2_normal",    2, 64, True,  "normal",   29),
            ("A5_mulsig_r2_extreme",   2, 37, True,  "extreme",  31),
            ("A6_mulsig_r1_neg_zero",  1, 64, True,  "neg_zero", 37),
        ]
        for cname, rows, n_out, is_mulsig, mode, seed in a_cases:
            with self.subTest(case=cname):
                ref_bits, _, ref_smem = sim_fw512_4096_r2(rows, n_out, is_mulsig, mode, seed, four_pass=False)
                got_bits, g_passes, got_smem = sim_fw512_4096_r2(rows, n_out, is_mulsig, mode, seed, four_pass=True)
                self.assertEqual(got_bits, ref_bits, f"{cname}: 4-Pass != 2-Pass 0-ULP!")
                self.assertEqual(g_passes, 1, f"{cname}: extra global reload detected")
                self.assertLessEqual(got_smem, 2048, f"{cname}: SMEM {got_smem} > 2048 B")
                self.assertLess(got_smem, ref_smem)

        # Family B: gu_sk2_dedup_rN_256<2> (5 rows)
        b_cases = [
            # (name, cnt, clamp, mode, seed)
            ("B1_gu_r2_cnt2_normal",   2, 0.0, "normal",   41),
            ("B2_gu_r2_cnt1_clamped",  1, 7.0, "extreme",  43),
            ("B3_gu_r2_cnt2_hi_spike", 2, 7.0, "hi_spike", 47),
            ("B4_gu_r2_cnt2_lo_spike", 2, 0.0, "lo_spike", 53),
            ("B5_gu_r2_cnt2_zero",     2, 7.0, "zero",     59),
        ]
        for cname, cnt, cl, mode, seed in b_cases:
            with self.subTest(case=cname):
                ref_bits, _, _ = sim_gu_dedup_r2(cnt, cl, mode, seed, two_pass=False)
                got_bits, g_passes, got_smem = sim_gu_dedup_r2(cnt, cl, mode, seed, two_pass=True)
                self.assertEqual(got_bits, ref_bits, f"{cname}: 2-Pass K-Half != 1-Pass 0-ULP!")
                self.assertEqual(g_passes, 1)
                self.assertLessEqual(got_smem, 2240)

        # Family C: u3_g256_dense_rN_{prequant,argmax,argmax_range}<2> (6 rows)
        c_cases = [
            # (name, rem, logical_n_out, block_start, inline_f32, mode, seed)
            ("C1_u3_r2_preq_full",      2, 64,   0, False, "normal",   61),
            ("C2_u3_r2_inline_f32",     2, 64,   0, True,  "hi_spike", 67),
            ("C3_u3_r1_tail_mask",      1, 19,   0, True,  "lo_spike", 71),
            ("C4_u3_r2_range_offset",   2, 1000, 15, False, "extreme", 73),
            ("C5_u3_r2_zero_tiebreak",  2, 64,   3, False, "zero",     79),
            ("C6_u3_r2_range_partial",  2, 1005, 15, False, "normal",  83),
        ]
        for cname, rem, n_out, bstart, inline_f32, mode, seed in c_cases:
            with self.subTest(case=cname):
                ref_res, ref_smem = sim_u3_r2_argmax(rem, n_out, bstart, inline_f32, mode, seed, two_pass=False)
                got_res, got_smem = sim_u3_r2_argmax(rem, n_out, bstart, inline_f32, mode, seed, two_pass=True)
                self.assertEqual(got_res, ref_res, f"{cname}: 2-Pass U3 != 1-Pass 0-ULP!")
                self.assertLessEqual(got_smem, 2304)
                self.assertLess(got_smem, ref_smem)

        # Family D: imma_mixed2_u3u8_r2 (3 rows)
        d_cases = [
            ("D1_mixed_r2_normal",   2, "normal",   89),
            ("D2_mixed_r1_hi_spike", 1, "hi_spike", 97),
            ("D3_mixed_r2_extreme",  2, "extreme",  101),
        ]
        for cname, rows, mode, seed in d_cases:
            with self.subTest(case=cname):
                ref_u3, ref_u8, ref_smem = sim_mixed2_u3u8_r2(rows, mode, seed, two_pass=False)
                got_u3, got_u8, got_smem = sim_mixed2_u3u8_r2(rows, mode, seed, two_pass=True)
                self.assertEqual(got_u3, ref_u3, f"{cname}: U3 branch != 0-ULP!")
                self.assertEqual(got_u8, ref_u8, f"{cname}: U8 r2_2pass branch != 0-ULP!")
                self.assertLessEqual(got_smem, 2240)
                self.assertLess(got_smem, ref_smem)

    def test_02_adversarial_counterexamples_9x(self) -> None:
        """9 constructive behavioral counterexamples falsifying classic DevOps shortcuts."""
        # CE1: f32_4096_r2 missing inter-pass WAR __syncthreads() -> GuardedSmem WAR hazard!
        with self.assertRaises(SmemWarRaceError):
            sim_fw512_4096_r2(2, 64, False, "normal", 11, four_pass=True, fault="no_page_war_sync")

        # CE2: mulsig_4096_r2 still writing head < 8 into sx[512] -> row1 WAW collision or SMEM OOB!
        with self.assertRaises((SmemWarRaceError, IndexError)):
            sim_fw512_4096_r2(2, 64, True, "normal", 29, four_pass=True, fault="mulsig_head8")

        # CE3: gu_dedup<2> Pass 1 reads kt=0..7 weights instead of +8*256u -> silent numerical divergence!
        ref_b, _, _ = sim_gu_dedup_r2(2, 0.0, "normal", 41, two_pass=False)
        bad_b, _, _ = sim_gu_dedup_r2(2, 0.0, "normal", 41, two_pass=True, fault="gu_pass1_wrong_w")
        self.assertNotEqual(bad_b, ref_b, "CE3 failed to catch Pass 1 wrong weight offset!")

        # CE4: gu_dedup<2> Pass 0 uses half*8 instead of half*4 -> reads row1 / OOB on sx[512]!
        with self.assertRaises(IndexError):
            sim_gu_dedup_r2(2, 0.0, "normal", 41, two_pass=True, fault="gu_half_kt8")

        # CE5: u3_argmax<2> omits WAR __syncthreads() before emit_row writes union-aliased u.sm[r] -> WAR race!
        with self.assertRaises(SmemWarRaceError):
            sim_u3_r2_argmax(2, 64, 0, True, "normal", 67, two_pass=True, fault="u3_no_emit_war_sync")

        # CE6: u3_r2 keeps xoff = gidx * 65 on 260-word half-sx -> OOB on g=1!
        with self.assertRaises(IndexError):
            sim_u3_r2_argmax(2, 64, 0, False, "normal", 61, two_pass=True, fault="u3_bad_xoff")

        # CE7: u3_r2 drops g=1 sxs[4..7] group sums -> numerical divergence!
        ref_c, _ = sim_u3_r2_argmax(2, 64, 0, False, "normal", 61, two_pass=False)
        bad_c, _ = sim_u3_r2_argmax(2, 64, 0, False, "normal", 61, two_pass=True, fault="u3_bad_g1_sxs")
        self.assertNotEqual(bad_c, ref_c, "CE7 failed to catch corrupt g=1 sxs sums!")

        # CE8: u3_argmax<2, INLINE_F32=true> unguarded row1 load when rem == 1 -> global OOB!
        with self.assertRaises(IndexError):
            sim_u3_r2_argmax(1, 64, 0, True, "normal", 71, two_pass=True, fault="inline_rem_oob")

        # CE9: mixed2_u3u8_r2 quantizes tid*2/tid*2+1 (interleaved) then delegates to r2_2pass (linear tid/256+tid)!
        _, ref_u8, _ = sim_mixed2_u3u8_r2(2, "normal", 89, two_pass=False)
        _, bad_u8, _ = sim_mixed2_u3u8_r2(2, "normal", 89, two_pass=True, fault="mixed_interleaved_q_layout")
        self.assertNotEqual(bad_u8, ref_u8, "CE9 failed to catch interleaved vs linear q_hi layout mismatch!")

    def test_03_meta_qa_2_golden_styles_0fp_and_20_mutants_killed(self) -> None:
        """Closed-loop Meta-QA: 0 false positives on 2 Golden styles, 20/20 single-fault mutants killed."""
        for label, exp_src, rep_src in (
            ("GoldenStyleA", GOLDEN_EXPERTS_STYLE_A, GOLDEN_REPACK_STYLE_A),
            ("GoldenStyleB", GOLDEN_EXPERTS_STYLE_B, GOLDEN_REPACK_STYLE_B),
        ):
            res = audit_all_m5a2(exp_src, rep_src)
            flat = [e for errs in res.values() for e in errs]
            self.assertEqual(flat, [], f"{label} produced false positives: {flat}")

        for m_name, base_style, which, old, new, expected_prefix in MUTANTS:
            with self.subTest(mutant=m_name):
                base_exp = GOLDEN_EXPERTS_STYLE_A if base_style == "A" else GOLDEN_EXPERTS_STYLE_B
                base_rep = GOLDEN_REPACK_STYLE_A if base_style == "A" else GOLDEN_REPACK_STYLE_B
                if which == "experts":
                    self.assertIn(old, base_exp, f"{m_name}: target snippet not found in GoldenStyle{base_style}")
                    m_exp = base_exp.replace(old, new, 1)
                    m_rep = base_rep
                else:
                    self.assertIn(old, base_rep, f"{m_name}: target snippet not found in GoldenStyle{base_style}")
                    m_exp = base_exp
                    m_rep = base_rep.replace(old, new, 1)
                res = audit_all_m5a2(m_exp, m_rep)
                flat = [e for errs in res.values() for e in errs]
                self.assertTrue(
                    any(e.startswith(expected_prefix) for e in flat),
                    f"Mutant {m_name} ESCAPED! Expected prefix `{expected_prefix}`, got: {flat}",
                )

    def test_04_live_repo_contract_audit(self) -> None:
        """Live audit of features/grouped-moe/src/{imma_u4_experts.hip, imma_repack.hip}."""
        exp_src = EXPERTS_HIP.read_text(encoding="utf-8")
        rep_src = REPACK_HIP.read_text(encoding="utf-8")
        res = audit_all_m5a2(exp_src, rep_src)
        flat = [e for errs in res.values() for e in errs]
        if flat:
            lines = ["\n=== Wave M5-A2 Live Repo Contract Audit (TDD RED) ==="]
            for grp, errs in res.items():
                status = "PASS" if not errs else f"RED ({len(errs)})"
                lines.append(f"  [{status}] {grp}")
                for e in errs:
                    lines.append(f"       - {e}")
            self.fail("\n".join(lines))


def main() -> int:
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(TestWaveM5A2R2Smem3kCliff)
    runner = unittest.TextTestRunner(verbosity=2)
    res = runner.run(suite)
    return 0 if res.wasSuccessful() else 1


if __name__ == "__main__":
    raise SystemExit(main())
