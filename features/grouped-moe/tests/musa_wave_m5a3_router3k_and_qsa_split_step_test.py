#!/usr/bin/env python3
"""Wave M5-A3 Adversarial TDD & Constrained Combinatorial Test Suite.

Covers two P0 MTT S80 (mp_21) roofline slices:
  R1 — 40-layer `imma_u8_router_shgate_inline_rN_kernel<R=2>` 2-Pass <= 2,176 B SMEM
       (under the 3,072 B 4-Cluster cliff including ~532 B mp_21 metadata) in
       `features/grouped-moe/src/imma_repack.hip`.
  R2 — QSA `ov_musa_qsa_split_step()` env parameterization (`HERD_MUSA_QSA_SPLIT_STEP`)
       activating 0-atomic `QsaFuseMode::kDirectSplit1` across both window (`2..8`)
       and single-token branches of `ov_launch_saw4_hot_tail_musa` in
       `features/turboquant-kv/src/attention_overhaul.hip`.

Pure Python stdlib (zero third-party dependencies). Compatible with both:
  PYTHONDONTWRITEBYTECODE=1 python3 features/grouped-moe/tests/musa_wave_m5a3_router3k_and_qsa_split_step_test.py
  pytest features/grouped-moe/tests/musa_wave_m5a3_router3k_and_qsa_split_step_test.py
"""

from __future__ import annotations

import os
import random
import re
import struct
import sys
import unittest
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[3]
IMMA_REPACK_HIP = REPO_ROOT / "features" / "grouped-moe" / "src" / "imma_repack.hip"
ATTN_OVERHAUL_HIP = REPO_ROOT / "features" / "turboquant-kv" / "src" / "attention_overhaul.hip"

# ============================================================================
# Part 0 — Ordered Requirement Catalog (Algorithm-G Coordinates, N = 8)
# ============================================================================
# Ordered list of requirements used as Constrained Combinatorial Testing (CCT)
# coordinates (error-prone microarchitectural & boundary hazards first):
#   0: R1_SMEM      — R==2 union static SMEM <= 2,176 B (incl. 64 B helper), 0-LMEM, 0-atomic
#   1: R1_XNCACHE   — blk==0 CompactX writes sm.sx[tid], q0_hi, sm.sx[256+tid], q1_hi (guarded)
#   2: R1_WAR_2PASS — 2-Pass SK8 ko folding (&15), xp1 +256, reload pre/post sync, sx->sr WAR sync
#   3: R1_OOB_R4    — rem==1 OOB sentinel preservation + R==4 path preservation + n_expert tail
#   4: R2_ENV_CLAMP — HERD_MUSA_QSA_SPLIT_STEP parse & safe fallback/clamp to [64, 4096]
#   5: R2_DIRECT1   — bound <= split_step routes to 0-atomic kDirectSplit1 (0 done_cnt, 0 merge)
#   6: R2_MULTI     — bound > split_step routes to kFusedMulti (when eligible) or 0-atomic kSplit+merge
#   7: R2_STRIDE    — kSkinnySplits & score_stride cap (including window->single fallback & alloc fail)
ORDERED_REQS = (
    "R1_SMEM",
    "R1_XNCACHE",
    "R1_WAR_2PASS",
    "R1_OOB_R4",
    "R2_ENV_CLAMP",
    "R2_DIRECT1",
    "R2_MULTI",
    "R2_STRIDE",
)

# ============================================================================
# Part 1 — C++/HIP Lexical Helpers & Source-Contract Auditors
# ============================================================================

_SCALAR_TYPE_SIZES: Dict[str, int] = {
    "char": 1,
    "signed char": 1,
    "unsigned char": 1,
    "int8_t": 1,
    "uint8_t": 1,
    "bool": 1,
    "short": 2,
    "unsigned short": 2,
    "int16_t": 2,
    "uint16_t": 2,
    "half": 2,
    "__half": 2,
    "int": 4,
    "unsigned": 4,
    "unsigned int": 4,
    "int32_t": 4,
    "uint32_t": 4,
    "float": 4,
    "half2": 4,
    "__half2": 4,
    "long long": 8,
    "unsigned long long": 8,
    "int64_t": 8,
    "uint64_t": 8,
    "double": 8,
    "float2": 8,
    "uint2": 8,
    "int2": 8,
    "float4": 16,
    "uint4": 16,
    "int4": 16,
}


def strip_cpp_comments_and_strings(src: str, *, keep_strings: bool = True) -> str:
    """Strip C/C++ line & block comments while preserving line structure."""
    out: List[str] = []
    i = 0
    n = len(src)
    while i < n:
        c = src[i]
        if c == "/" and i + 1 < n and src[i + 1] == "/":
            j = src.find("\n", i)
            if j == -1:
                break
            out.append("\n")
            i = j + 1
        elif c == "/" and i + 1 < n and src[i + 1] == "*":
            j = src.find("*/", i + 2)
            if j == -1:
                break
            out.append(" " * src[i : j + 2].count("\n"))
            i = j + 2
        elif c in ('"', "'"):
            q = c
            j = i + 1
            while j < n:
                if src[j] == "\\":
                    j += 2
                    continue
                if src[j] == q:
                    j += 1
                    break
                j += 1
            if keep_strings:
                out.append(src[i:j])
            else:
                out.append(q + q)
            i = j
        else:
            out.append(c)
            i += 1
    return "".join(out)


def find_matching_brace(src: str, open_idx: int) -> int:
    """Return index of '}' matching '{' at open_idx, ignoring comments/strings."""
    depth = 0
    i = open_idx
    n = len(src)
    while i < n:
        c = src[i]
        if c == "/" and i + 1 < n and src[i + 1] == "/":
            nl = src.find("\n", i)
            i = n if nl == -1 else nl + 1
            continue
        if c == "/" and i + 1 < n and src[i + 1] == "*":
            end = src.find("*/", i + 2)
            i = n if end == -1 else end + 2
            continue
        if c in ('"', "'"):
            q = c
            i += 1
            while i < n:
                if src[i] == "\\":
                    i += 2
                    continue
                if src[i] == q:
                    i += 1
                    break
                i += 1
            continue
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                return i
        i += 1
    raise ValueError(f"Unmatched '{{' at offset {open_idx}")


def extract_function(
    src: str, name: str, *, require_global: bool = False
) -> Tuple[str, str, int]:
    """Extract (header, body, def_start_offset) for a C++/HIP function definition."""
    pat = re.compile(rf"\b{re.escape(name)}\s*\(")
    for m in pat.finditer(src):
        pos = m.start()
        # Locate enclosing statement / template header start
        hdr_start = pos
        scan = src.rfind("\n", 0, pos)
        lines_back = 0
        while scan > 0 and lines_back < 10:
            prev_nl = src.rfind("\n", 0, scan)
            line = src[prev_nl + 1 : scan].strip()
            if not line or line.startswith("//") or line.startswith("#") or line.endswith("}") or line.endswith(";"):
                hdr_start = scan + 1
                break
            hdr_start = prev_nl + 1
            scan = prev_nl
            lines_back += 1
        # Match argument list ')'
        i = m.end() - 1
        depth = 0
        n = len(src)
        while i < n:
            if src[i] == "(":
                depth += 1
            elif src[i] == ")":
                depth -= 1
                if depth == 0:
                    break
            i += 1
        if depth != 0:
            continue
        # Skip trailing qualifiers (noexcept, const, -> ret) until '{' or ';'
        j = i + 1
        while j < n and src[j] not in "{;":
            if src[j] == "/" and j + 1 < n and src[j + 1] == "/":
                nl = src.find("\n", j)
                j = n if nl == -1 else nl + 1
                continue
            j += 1
        if j >= n or src[j] != "{":
            continue
        hdr = src[hdr_start : j]
        if require_global and "__global__" not in hdr:
            continue
        end = find_matching_brace(src, j)
        body = src[j + 1 : end]
        return hdr, body, pos
    raise ValueError(f"Function definition `{name}` not found")


def is_inside_musa_guard(src: str, offset: int) -> bool:
    """Nesting-aware check whether `offset` lies in an active `#if defined(__MUSA_BUILD__)` branch."""
    stack: List[Tuple[bool, bool]] = []  # (is_musa_positive, in_else)
    pos = 0
    for line in src[:offset].splitlines(keepends=True):
        s = line.strip()
        if s.startswith("#"):
            if re.match(r"#\s*if\b", s) or re.match(r"#\s*ifdef\b", s) or re.match(r"#\s*ifndef\b", s):
                neg = bool(re.search(r"!\s*defined\s*\(\s*__MUSA_BUILD__\s*\)|#\s*ifndef\s+__MUSA_BUILD__", s))
                pos_m = bool(re.search(r"defined\s*\(\s*__MUSA_BUILD__\s*\)|#\s*ifdef\s+__MUSA_BUILD__", s))
                stack.append((pos_m and not neg, False))
            elif re.match(r"#\s*elif\b", s):
                if stack:
                    neg = bool(re.search(r"!\s*defined\s*\(\s*__MUSA_BUILD__\s*\)", s))
                    pos_m = bool(re.search(r"defined\s*\(\s*__MUSA_BUILD__\s*\)", s))
                    stack[-1] = (pos_m and not neg, False)
            elif re.match(r"#\s*else\b", s):
                if stack:
                    was_pos, _ = stack[-1]
                    stack[-1] = (False if was_pos else False, True)
            elif re.match(r"#\s*endif\b", s):
                if stack:
                    stack.pop()
        pos += len(line)
    return any(is_pos and not in_else for is_pos, in_else in stack)


def extract_balanced_block(body: str, pattern: str, start: int = 0) -> Optional[Tuple[str, int, int]]:
    """Find regex match followed by '{ ... }' and return (inner_body, match_start, close_brace_end)."""
    m = re.search(pattern, body[start:])
    if not m:
        return None
    m_start = start + m.start()
    brace = body.find("{", start + m.end() - 1)
    if brace == -1:
        return None
    end = find_matching_brace(body, brace)
    return body[brace + 1 : end], m_start, end + 1


def extract_if_else_branches(body: str, cond_regex: str, start: int = 0) -> Optional[Tuple[str, str, int, int]]:
    """Extract (then_body, else_body, start, end) for `if (...) { ... } else { ... }`."""
    m = re.search(cond_regex, body[start:])
    if not m:
        return None
    m_start = start + m.start()
    brace = body.find("{", start + m.end())
    if brace == -1:
        return None
    then_end = find_matching_brace(body, brace)
    then_body = body[brace + 1 : then_end]
    rest = body[then_end + 1 :]
    em = re.match(r"\s*else\s*\{", rest)
    if not em:
        return then_body, "", m_start, then_end + 1
    else_open = then_end + 1 + em.end() - 1
    else_end = find_matching_brace(body, else_open)
    else_body = body[else_open + 1 : else_end]
    return then_body, else_body, m_start, else_end + 1


def eval_cpp_int_expr(expr: str, env: Dict[str, int]) -> Optional[int]:
    """Safely evaluate simple C++ constant integer expressions including ternary `? :`."""
    s = expr.strip()
    # Remove integer literal suffixes like 512u, 64UL
    s = re.sub(r"\b(\d+)[uUlL]+\b", r"\1", s)
    # Substitute known constants (longest names first)
    for k in sorted(env.keys(), key=len, reverse=True):
        s = re.sub(rf"\b{re.escape(k)}\b", str(env[k]), s)

    # Convert C++ ternary `cond ? a : b` recursively into Python `((a) if (cond) else (b))`
    def _rewrite_ternary(txt: str) -> str:
        # Handle innermost parenthesized expressions first or top-level `? :`
        txt = txt.strip()
        # Strip redundant outer parens
        while txt.startswith("(") and txt.endswith(")"):
            depth = 0
            balanced = True
            for idx, ch in enumerate(txt):
                if ch == "(":
                    depth += 1
                elif ch == ")":
                    depth -= 1
                    if depth == 0 and idx < len(txt) - 1:
                        balanced = False
                        break
            if balanced:
                txt = txt[1:-1].strip()
            else:
                break
        depth = 0
        q_idx = -1
        c_idx = -1
        q_depth = 0
        for idx, ch in enumerate(txt):
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
            elif depth == 0:
                if ch == "?":
                    if q_idx == -1:
                        q_idx = idx
                    q_depth += 1
                elif ch == ":":
                    q_depth -= 1
                    if q_depth == 0 and q_idx != -1:
                        c_idx = idx
                        break
        if q_idx != -1 and c_idx != -1:
            cond = _rewrite_ternary(txt[:q_idx])
            t_br = _rewrite_ternary(txt[q_idx + 1 : c_idx])
            f_br = _rewrite_ternary(txt[c_idx + 1 :])
            return f"(({t_br}) if ({cond}) else ({f_br}))"
        # Recursively rewrite parenthesized sub-expressions
        out: List[str] = []
        i = 0
        while i < len(txt):
            if txt[i] == "(":
                d = 1
                j = i + 1
                while j < len(txt) and d > 0:
                    if txt[j] == "(":
                        d += 1
                    elif txt[j] == ")":
                        d -= 1
                    j += 1
                inner = _rewrite_ternary(txt[i + 1 : j - 1])
                out.append(f"({inner})")
                i = j
            else:
                out.append(txt[i])
                i += 1
        return "".join(out)

    py_expr = _rewrite_ternary(s)
    py_expr = py_expr.replace("&&", " and ").replace("||", " or ")
    py_expr = re.sub(r"(?<![=!<>])/(?![/=])", "//", py_expr)
    # Whitelist check: only digits, operators, parens, spaces, if/else/and/or
    sanitized = re.sub(r"\b(if|else|and|or)\b", "", py_expr)
    if re.search(r"[^0-9+\-*/%()<>!=&|^~ \t]", sanitized):
        return None
    try:
        val = eval(py_expr, {"__builtins__": {}}, {})
        return int(val)
    except Exception:
        return None


def compute_static_smem_bytes(kbody: str, template_env: Dict[str, int]) -> Tuple[int, List[str]]:
    """Compute exact static `__shared__` byte footprint for a given template instantiation."""
    clean = strip_cpp_comments_and_strings(kbody, keep_strings=False)
    env = dict(template_env)
    # Collect local `constexpr int NAME = EXPR;`
    for m in re.finditer(r"\bconstexpr\s+(?:unsigned\s+)?(?:int|size_t)\s+(\w+)\s*=\s*([^;]+);", clean):
        val = eval_cpp_int_expr(m.group(2), env)
        if val is not None:
            env[m.group(1)] = val

    def _member_bytes(stmt: str) -> int:
        stmt = stmt.strip()
        if not stmt:
            return 0
        # Match: <type> <name>[<dim1>][<dim2>]...
        m = re.match(
            r"^(?:const\s+)?((?:unsigned\s+|signed\s+)?(?:long\s+long|short|char|int|float|double|bool|"
            r"int8_t|uint8_t|int16_t|uint16_t|int32_t|uint32_t|int64_t|uint64_t|"
            r"half|__half|half2|__half2|float2|float4|uint2|uint4|int2|int4))\s+\w+\s*((?:\[[^\]]+\])+)$",
            stmt,
        )
        if m:
            tname = re.sub(r"\s+", " ", m.group(1).strip())
            elem_sz = _SCALAR_TYPE_SIZES.get(tname, 4)
            dims = re.findall(r"\[([^\]]+)\]", m.group(2))
            total = elem_sz
            for d in dims:
                dv = eval_cpp_int_expr(d, env)
                if dv is None:
                    raise ValueError(f"Cannot evaluate SMEM array bound `{d}` in `{stmt}`")
                total *= dv
            return total
        # Scalar member
        m2 = re.match(
            r"^(?:const\s+)?((?:unsigned\s+|signed\s+)?(?:long\s+long|short|char|int|float|double|bool|"
            r"int8_t|uint8_t|int16_t|uint16_t|int32_t|uint32_t|int64_t|uint64_t|"
            r"half|__half|half2|__half2|float2|float4|uint2|uint4|int2|int4))\s+\w+$",
            stmt,
        )
        if m2:
            tname = re.sub(r"\s+", " ", m2.group(1).strip())
            return _SCALAR_TYPE_SIZES.get(tname, 4)
        return 0

    def _agg_bytes(kind: str, inner: str) -> int:
        # Recursively parse nested struct/union blocks and top-level member statements
        sizes: List[int] = []
        i = 0
        n = len(inner)
        buf: List[str] = []
        while i < n:
            m_sub = re.match(r"\s*(union|struct)\b(?:\s+\w+)?\s*\{", inner[i:])
            if m_sub and not "".join(buf).strip():
                open_b = i + m_sub.end() - 1
                close_b = find_matching_brace(inner, open_b)
                sub_sz = _agg_bytes(m_sub.group(1), inner[open_b + 1 : close_b])
                semi = inner.find(";", close_b)
                i = (semi + 1) if semi != -1 else (close_b + 1)
                sizes.append(sub_sz)
                continue
            ch = inner[i]
            if ch == ";":
                st = "".join(buf).strip()
                buf.clear()
                if st:
                    sizes.append(_member_bytes(st))
            else:
                buf.append(ch)
            i += 1
        if not sizes:
            return 0
        return max(sizes) if kind == "union" else sum(sizes)

    total_bytes = 0
    breakdown: List[str] = []
    # Find all `__shared__` declarations (union/struct or direct array/scalar)
    i = 0
    while True:
        m = re.search(r"\b__shared__\b", clean[i:])
        if not m:
            break
        start = i + m.end()
        m_agg = re.match(r"\s*(union|struct)\b(?:\s+\w+)?\s*\{", clean[start:])
        if m_agg:
            open_b = start + m_agg.end() - 1
            close_b = find_matching_brace(clean, open_b)
            sz = _agg_bytes(m_agg.group(1), clean[open_b + 1 : close_b])
            total_bytes += sz
            breakdown.append(f"{m_agg.group(1)}={sz}B")
            semi = clean.find(";", close_b)
            i = (semi + 1) if semi != -1 else (close_b + 1)
        else:
            semi = clean.find(";", start)
            if semi == -1:
                break
            stmt = clean[start:semi].strip()
            sz = _member_bytes(stmt)
            total_bytes += sz
            breakdown.append(f"{stmt}={sz}B")
            i = semi + 1
    return total_bytes, breakdown


def find_non_shared_local_arrays(kbody: str) -> List[str]:
    """Detect non-__shared__ stack/local arrays (0-LMEM rule), safely skipping __shared__ union/struct."""
    clean = strip_cpp_comments_and_strings(kbody, keep_strings=False)
    # Mask out `__shared__ union/struct { ... } ...;` and single-line `__shared__ ...;`
    masked: List[str] = []
    i = 0
    n = len(clean)
    while i < n:
        m = re.search(r"\b__shared__\b", clean[i:])
        if not m:
            masked.append(clean[i:])
            break
        masked.append(clean[i : i + m.start()])
        after = i + m.end()
        m_agg = re.match(r"\s*(union|struct)\b(?:\s+\w+)?\s*\{", clean[after:])
        if m_agg:
            open_b = after + m_agg.end() - 1
            close_b = find_matching_brace(clean, open_b)
            semi = clean.find(";", close_b)
            i = (semi + 1) if semi != -1 else (close_b + 1)
        else:
            semi = clean.find(";", after)
            i = (semi + 1) if semi != -1 else n
    code = "".join(masked)
    decl_pat = re.compile(
        r"\b(?:const\s+)?(?:unsigned\s+|signed\s+)?"
        r"(?:float|double|int|short|char|uint8_t|int8_t|uint16_t|int16_t|uint32_t|int32_t|uint64_t|int64_t|"
        r"half|__half|half2|__half2|float2|float4|uint2|uint4|int2|int4)\s+"
        r"(\w+)\s*\[\s*([^\]]+)\s*\]\s*(?:=|;)"
    )
    hits: List[str] = []
    for m in decl_pat.finditer(code):
        # Skip `static const` / `constexpr` lookup tables if any; stack arrays have neither
        prefix = code[max(0, m.start() - 32) : m.start()]
        if re.search(r"\b(?:constexpr|__constant__)\b", prefix):
            continue
        hits.append(f"{m.group(1)}[{m.group(2).strip()}]")
    return hits


def audit_r1_router_r2_smem3k(repack_src: str) -> List[str]:
    """Adversarial source-contract auditor for R1 (`imma_u8_router_shgate_inline_rN_kernel<R=2>`)."""
    errs: List[str] = []
    try:
        khdr, kbody, kpos = extract_function(
            repack_src, "imma_u8_router_shgate_inline_rN_kernel", require_global=True
        )
    except ValueError as e:
        return [f"R1_KERNEL_MISSING: {e}"]

    clean_body = strip_cpp_comments_and_strings(kbody, keep_strings=True)

    # R1.1 — Guards, launch bounds, 0-atomic, 0-LMEM, static SMEM <= 2,176 B for R == 2
    if not is_inside_musa_guard(repack_src, kpos):
        errs.append("R1_MUSA_GUARD: imma_u8_router_shgate_inline_rN_kernel outside #if defined(__MUSA_BUILD__)")
    if not re.search(r"__launch_bounds__\s*\(\s*256\s*,\s*4\s*\)", khdr):
        errs.append("R1_LAUNCH_BOUNDS: kernel must declare __launch_bounds__(256, 4)")
    if re.search(r"\batomic(?:Add|Sub|CAS|Exch|Min|Max|And|Or|Xor)\b", clean_body):
        errs.append("R1_ZERO_ATOMIC: global/shared atomics forbidden (S80 3.65x degradation law)")
    if re.search(r"__musa_barrier_slc|__threadfence", clean_body):
        errs.append("R1_ZERO_FENCE: cross-CTA barriers/fences forbidden in router kernel")

    lmem = find_non_shared_local_arrays(clean_body)
    if lmem:
        errs.append(f"R1_ZERO_LMEM: non-shared local arrays detected: {lmem}")

    # Compute static SMEM for R == 2 (+64 B for inline_quant_fp32_2048_r2_half0 s_wmax/s_wsum)
    try:
        kern_smem_r2, smem_parts = compute_static_smem_bytes(clean_body, {"R": 2})
    except ValueError as e:
        errs.append(f"R1_SMEM_PARSE_ERR: {e}")
        kern_smem_r2, smem_parts = 99999, []

    uses_r2_half0 = "inline_quant_fp32_2048_r2_half0" in clean_body
    helper_smem_r2 = 64 if uses_r2_half0 else 0
    total_smem_r2 = kern_smem_r2 + helper_smem_r2
    if total_smem_r2 > 2176:
        errs.append(
            f"R1_SMEM_BUDGET: R==2 static SMEM = {total_smem_r2} B "
            f"(kernel={kern_smem_r2} B {smem_parts} + helper={helper_smem_r2} B) > 2,176 B budget"
        )
    if not re.search(r"\b__shared__\s+union\b", clean_body):
        errs.append("R1_SMEM_UNION: sf/sx/sr must be merged in a `__shared__ union` for R==2 <= 3 KiB cliff")

    # R1.1 — Preserve R == 4 path
    if not re.search(r"static_assert\s*\(\s*R\s*==\s*2\s*\|\|\s*R\s*==\s*4\s*\)", clean_body):
        errs.append("R1_PRESERVE_R4: missing static_assert(R == 2 || R == 4)")
    if ("inline_quant_fp32_2048_rN_to_sx" not in clean_body and "inline_quant_fp32_2048_r4_qtr0" not in clean_body) or "acc2" not in clean_body or "acc3" not in clean_body:
        errs.append("R1_PRESERVE_R4: R==4 quantizer or acc2/acc3 path dropped")

    # R1.2 — 2-Pass zero-reload quantizer + g_moe_xn_cache (`xn_u32_out`) consistency
    if not uses_r2_half0:
        errs.append("R1_R2_QUANTIZER: R==2 must call inline_quant_fp32_2048_r2_half0")

    # Locate `blk == 0` sh_gate block and verify trailing __syncthreads() before sm.sx use
    sg_blk = extract_balanced_block(clean_body, r"\bif\s*\(\s*blk\s*==\s*0\s*\)")
    if not sg_blk:
        errs.append("R1_SHGATE_BLK0: missing `if (blk == 0)` sh_gate piggyback block")
    else:
        sg_body, _, sg_end = sg_blk
        last_sg = max((m.end() for m in re.finditer(r"sg_out\s*\[", sg_body)), default=0)
        if "__syncthreads()" not in sg_body[last_sg:]:
            errs.append("R1_UNION_SF_SX_WAR_SYNC: blk==0 must call __syncthreads() after sg_out before sm.sx")
        for ri in (1, 2, 3):
            if not re.search(rf"{ri}\s*<\s*rows[^;\n]*sg_out\s*\[\s*{ri}\s*\]", sg_body):
                errs.append(f"R1_SHGATE_OOB_R{ri}: sg_out[{ri}] must be guarded by `{ri} < rows`")

    # Extract `if (blk == 0 && xn_u32_out)` block
    xc_blk = extract_balanced_block(
        clean_body, r"\bif\s*\(\s*blk\s*==\s*0\s*&&\s*xn_u32_out\s*\)"
    )
    if not xc_blk:
        errs.append("R1_XNCACHE_BLK_MISSING: missing `if (blk == 0 && xn_u32_out)` CompactX writeback")
    else:
        xc_body, xc_start, xc_end = xc_blk
        q_pos = clean_body.find("inline_quant_fp32_2048_r2_half0")
        loop_m = re.search(r"\bfor\s*\(\s*int\s+kt\s*=", clean_body)
        if q_pos != -1 and xc_start < q_pos:
            errs.append("R1_XNCACHE_ORDER: xn_u32_out writeback occurs before inline_quant_fp32_2048_r2_half0")
        if loop_m and xc_end > loop_m.start():
            errs.append("R1_XNCACHE_ORDER: xn_u32_out writeback must finish before K-loop overwrites sm.sx")

        r2_xc = extract_if_else_branches(xc_body, r"\bif\s+constexpr\s*\(\s*R\s*==\s*2\s*\)")
        if not r2_xc:
            errs.append("R1_XNCACHE_R2_BRANCH: missing `if constexpr (R == 2)` branch in xn_u32_out writeback")
        else:
            r2_xc_body, _, _, _ = r2_xc
            # Row 0 low half -> sm.sx[tid] (or sx[tid])
            if not re.search(r"xn_u32_out\s*\[\s*tid\s*\]\s*=\s*(?:sm\.)?sx\s*\[\s*tid\s*\]\s*;", r2_xc_body):
                errs.append("R1_XNCACHE_ROW0_LO: R==2 must write xn_u32_out[tid] = sm.sx[tid]")
            # Row 0 high half -> q0_hi (MUST NOT read sm.sx[256 + tid], which is row 1 low half!)
            if re.search(r"xn_u32_out\s*\[\s*256\s*\+\s*tid\s*\]\s*=\s*(?:sm\.)?sx\b", r2_xc_body):
                errs.append("R1_XNCACHE_ROW0_HI: xn_u32_out[256+tid] reads sm.sx (poisons row0 hi with row1 lo!)")
            elif not re.search(r"xn_u32_out\s*\[\s*256\s*\+\s*tid\s*\]\s*=\s*q0_hi\s*;", r2_xc_body):
                errs.append("R1_XNCACHE_ROW0_HI: R==2 must write xn_u32_out[256 + tid] = q0_hi")
            # Row 1 must be guarded by `1 < rows`
            r1_guard = extract_balanced_block(r2_xc_body, r"\bif\s*\(\s*1\s*<\s*rows\s*\)")
            if not r1_guard:
                errs.append("R1_XNCACHE_ROW1_GUARD: R==2 row1 xn_u32_out writes must be guarded by `if (1 < rows)`")
            else:
                r1_body, _, _ = r1_guard
                if not re.search(
                    r"xn_u32_out\s*\[\s*512\s*\+\s*tid\s*\]\s*=\s*(?:sm\.)?sx\s*\[\s*256\s*\+\s*tid\s*\]\s*;",
                    r1_body,
                ):
                    errs.append("R1_XNCACHE_ROW1_LO: R==2 must write xn_u32_out[512 + tid] = sm.sx[256 + tid]")
                if not re.search(r"xn_u32_out\s*\[\s*768\s*\+\s*tid\s*\]\s*=\s*q1_hi\s*;", r1_body):
                    errs.append("R1_XNCACHE_ROW1_HI: R==2 must write xn_u32_out[768 + tid] = q1_hi")
        # Scale/sum guard for row 1
        if not re.search(r"1\s*<\s*rows[^}]*xn_sc_out\s*\[\s*1\s*\]", xc_body, re.DOTALL):
            errs.append("R1_XNCACHE_SC1_GUARD: xn_sc_out[1] must be guarded by `1 < rows`")
        if not re.search(r"1\s*<\s*rows[^}]*xn_su_out\s*\[\s*1\s*\]", xc_body, re.DOTALL):
            errs.append("R1_XNCACHE_SU1_GUARD: xn_su_out[1] must be guarded by `1 < rows`")

    # R1.3 — 2-Pass SK8 loop, ko folding, xp1 stride +256, prefetch + reload barriers, sx->sr WAR barrier
    loop_blk = extract_balanced_block(
        clean_body, r"\bfor\s*\(\s*int\s+kt\s*=\s*k_sub\s*;\s*kt\s*<\s*32\s*;\s*kt\s*\+=\s*8\s*\)"
    )
    if not loop_blk:
        errs.append("R1_SK8_LOOP_MISSING: missing canonical `for (int kt = k_sub; kt < 32; kt += 8)` loop")
    else:
        loop_body, loop_start, loop_end = loop_blk
        # Must keep #pragma unroll 1 and 2-deep prefetch with (kt + 8 < 32)
        if "#pragma unroll 1" not in clean_body[max(0, loop_start - 40) : loop_start + 5]:
            errs.append("R1_SK8_UNROLL1: missing `#pragma unroll 1` before SK8 loop")
        pf_m = re.search(r"\(\s*kt\s*\+\s*8\s*<\s*32\s*\)\s*\?\s*wp\s*\[", loop_body)
        if not pf_m:
            errs.append("R1_SK8_PREFETCH: missing 2-deep tail-guarded `wp[...]` prefetch `(kt + 8 < 32)`")
        # Zero global reload of xn_f32 inside K-loop
        if re.search(r"\bxn_f32\b", loop_body):
            errs.append("R1_ZERO_GLOBAL_RELOAD: K-loop must NOT reload xn_f32 from global memory")
        # ko must fold kt to [0..15] for R == 2
        if not re.search(r"\bkt\s*(?:&\s*15|%\s*16)\b", loop_body):
            errs.append("R1_2PASS_KO_FOLD: R==2 K-loop must fold `kt` via `(kt & 15)` or `(kt % 16)`")
        # xp1 must use +256 stride for R == 2
        if not re.search(r"xp1\s*=\s*(?:sm\.)?sx\s*\+[^;]*\b256\b", loop_body):
            errs.append("R1_2PASS_XP1_STRIDE: R==2 `xp1` must index `sm.sx + 256 + ko` (not +512)")

        # Pass 0 -> Pass 1 reload block inside `if constexpr (R == 2)`
        r2_reload_outer = extract_balanced_block(loop_body, r"\bif\s+constexpr\s*\(\s*R\s*==\s*2\s*\)")
        if not r2_reload_outer:
            errs.append("R1_2PASS_RELOAD_MISSING: missing `if constexpr (R == 2)` Pass0->Pass1 reload block")
        else:
            r2_rel_body, r2_rel_start, _ = r2_reload_outer
            if pf_m and r2_rel_start < pf_m.end():
                errs.append("R1_2PASS_RELOAD_ORDER: Pass0->Pass1 reload must happen AFTER `wv_nxt` prefetch")
            cond_pat = (
                r"\bif\s*\(\s*(?:"
                r"kt\s*==\s*k_sub\s*\+\s*8|"
                r"k_sub\s*\+\s*8\s*==\s*kt|"
                r"\(\s*kt\s*>>\s*3\s*\)\s*==\s*1|"
                r"kt\s*>=\s*8\s*&&\s*kt\s*<\s*16|"
                r"kt\s*\+\s*8\s*>=\s*16\s*&&\s*kt\s*<\s*16"
                r")\s*\)"
            )
            rel_inner = extract_balanced_block(r2_rel_body, cond_pat)
            if not rel_inner:
                errs.append(
                    "R1_2PASS_RELOAD_COND: missing CTA-uniform Pass0-end reload guard (e.g., `kt == k_sub + 8`)"
                )
            else:
                rel_code, _, _ = rel_inner
                w0_m = re.search(r"(?:sm\.)?sx\s*\[\s*tid\s*\]\s*=\s*q0_hi\s*;", rel_code)
                w1_m = re.search(r"(?:sm\.)?sx\s*\[\s*256\s*\+\s*tid\s*\]\s*=\s*q1_hi\s*;", rel_code)
                if not w0_m:
                    errs.append("R1_2PASS_RELOAD_Q0: Pass0->Pass1 reload missing `sm.sx[tid] = q0_hi;`")
                if not w1_m:
                    errs.append("R1_2PASS_RELOAD_Q1: Pass0->Pass1 reload missing `sm.sx[256 + tid] = q1_hi;`")
                if w0_m and w1_m:
                    first_w = min(w0_m.start(), w1_m.start())
                    last_w = max(w0_m.end(), w1_m.end())
                    if "__syncthreads()" not in rel_code[:first_w]:
                        errs.append(
                            "R1_2PASS_RELOAD_WAR_SYNC: missing convergent __syncthreads() BEFORE overwriting sm.sx"
                        )
                    if "__syncthreads()" not in rel_code[last_w:]:
                        errs.append(
                            "R1_2PASS_RELOAD_RAW_SYNC: missing convergent __syncthreads() AFTER writing q0_hi/q1_hi"
                        )

        # Post-loop convergent WAR barrier BEFORE `if (k4 == 0)` writes union-aliased `sm.sr`
        after_loop = clean_body[loop_end:]
        k4_m = re.search(r"\bif\s*\(\s*k4\s*==\s*0\s*\)", after_loop)
        if not k4_m:
            errs.append("R1_SR_WRITE_MISSING: missing `if (k4 == 0)` sm.sr reduction store")
        else:
            between = after_loop[: k4_m.start()]
            # Must contain a top-level convergent __syncthreads() (not inside any divergent `if`)
            if "__syncthreads()" not in between:
                errs.append(
                    "R1_UNION_SX_SR_WAR_SYNC: missing convergent __syncthreads() between K-loop and union-aliased sm.sr write!"
                )
            else:
                # Verify __syncthreads() is outside any `if (...)` block in `between`
                sync_pos = between.find("__syncthreads()")
                # Check brace depth at sync_pos (ignoring `if constexpr` is fine, any runtime `if` raises depth)
                depth_at_sync = between[:sync_pos].count("{") - between[:sync_pos].count("}")
                if depth_at_sync != 0:
                    errs.append(
                        "R1_UNION_SX_SR_WAR_SYNC: __syncthreads() before sm.sr is inside a nested block (non-convergent!)"
                    )

        # Epilogue OOB guards for rl_out
        if not re.search(r"if\s*\(\s*mr\s*<\s*n_expert\s*\)", after_loop):
            errs.append("R1_EPILOGUE_NEXPERT_GUARD: rl_out store missing `if (mr < n_expert)`")
        if not re.search(r"1\s*<\s*rows[^}]*rl_out\s*\[", after_loop, re.DOTALL):
            errs.append("R1_EPILOGUE_ROW1_GUARD: rl_out row1 store missing `1 < rows` guard")

    return errs


def audit_r2_qsa_split_step(attn_src: str) -> List[str]:
    """Adversarial source-contract auditor for R2 (`ov_musa_qsa_split_step` & dual-branch launch)."""
    errs: List[str] = []

    # R2.1 — Helper `ov_musa_qsa_split_step`
    try:
        _, hbody, hpos = extract_function(attn_src, "ov_musa_qsa_split_step")
    except ValueError as e:
        return [f"R2_HELPER_MISSING: {e}"]

    clean_h = strip_cpp_comments_and_strings(hbody, keep_strings=True)
    if not is_inside_musa_guard(attn_src, hpos):
        errs.append("R2_HELPER_MUSA_GUARD: ov_musa_qsa_split_step outside #if defined(__MUSA_BUILD__)")
    if '"HERD_MUSA_QSA_SPLIT_STEP"' not in clean_h:
        errs.append("R2_ENV_NAME: ov_musa_qsa_split_step must read getenv(\"HERD_MUSA_QSA_SPLIT_STEP\")")

    # Must check null/empty env and return default in [64, 1024]
    def_returns = [
        int(m.group(1))
        for m in re.finditer(r"\breturn\s+(\d+)\s*;", clean_h)
    ]
    # Look for default literal returned when `!v || !*v` (or `!v`)
    if not re.search(r"!\s*\w+\s*(?:\|\|\s*!\s*\*\w+)?", clean_h):
        errs.append("R2_ENV_NULL_GUARD: ov_musa_qsa_split_step must guard null/empty env string")
    has_calc_helper = False
    calc_clean = ""
    try:
        _, cbody, cpos = extract_function(attn_src, "ov_musa_qsa_calc_splits")
        has_calc_helper = True
        calc_clean = strip_cpp_comments_and_strings(cbody, keep_strings=True)
        if not is_inside_musa_guard(attn_src, cpos):
            errs.append("R2_HELPER_MUSA_GUARD: ov_musa_qsa_calc_splits outside #if defined(__MUSA_BUILD__)")
        if not re.search(r"\(\s*bound\s*-\s*1\s*\)\s*/\s*\w+\s*\+\s*1", calc_clean):
            errs.append("R2_CALC_ENV_OVERRIDE: ov_musa_qsa_calc_splits must apply (bound - 1) / env_step + 1 when env_step > 0")
    except ValueError:
        pass
    if not (any(64 <= val <= 1024 for val in def_returns) or (has_calc_helper and 0 in def_returns)):
        errs.append(f"R2_ENV_DEFAULT_RANGE: default split_step must lie in [64, 1024] or 0 adaptive sentinel (found returns={def_returns})")

    # Must use strtol or atoi
    if not re.search(r"\b(?:std::)?(?:strtol|atoi)\s*\(", clean_h):
        errs.append("R2_ENV_PARSER: must parse HERD_MUSA_QSA_SPLIT_STEP via strtol or atoi")

    # Must guard <= 0 (prevent div-by-zero / negative) AND clamp lower bound >= 64
    has_nonpos_guard = bool(
        re.search(r"<=\s*0\b|==\s*0\b.*<\s*0\b|<\s*1\b", clean_h, re.DOTALL)
    )
    has_clamp_64 = bool(
        re.search(r"<\s*64\b|\bclamp\s*\([^,]+,\s*(?:long\s*\()?\s*64\b|\bmax\s*(?:<[^>]+>)?\s*\(\s*(?:long\s*\()?\s*64\b", clean_h)
        or re.search(r"\bmax\s*(?:<[^>]+>)?\s*\([^,]+,\s*(?:long\s*\()?\s*64\b", clean_h)
    )
    if not (has_nonpos_guard and has_clamp_64) and not re.search(
        r"\bclamp\s*\([^,]+,\s*(?:long\s*\()?\s*64\b", clean_h
    ):
        errs.append(
            "R2_ENV_CLAMP_LOWER: must safely handle <=0/invalid inputs AND clamp lower bound >= 64"
        )
    # If using clamp without checking <= 0, verify `strtol` invalid input or `<= 0` fallback exists
    if not has_nonpos_guard and not re.search(r"\bend\s*==\s*\w+", clean_h):
        errs.append("R2_ENV_CLAMP_LOWER: missing non-positive (`<= 0`) or invalid-parse fallback before clamping")

    # Must clamp upper bound <= 4096
    has_clamp_4096 = bool(
        re.search(r">\s*4096\b|\bclamp\s*\([^,]+,[^,]+,\s*(?:long\s*\()?\s*4096\b", clean_h)
        or re.search(r"\bmin\s*(?:<[^>]+>)?\s*\([^)]*\b4096\b", clean_h)
    )
    if not has_clamp_4096:
        errs.append("R2_ENV_CLAMP_UPPER: must clamp upper bound <= 4096")

    # R2.2 — `ov_launch_saw4_hot_tail_musa` dual branches
    try:
        _, lbody, lpos = extract_function(attn_src, "ov_launch_saw4_hot_tail_musa")
    except ValueError as e:
        return errs + [f"R2_LAUNCHER_MISSING: {e}"]

    clean_l = strip_cpp_comments_and_strings(lbody, keep_strings=True)
    if not is_inside_musa_guard(attn_src, lpos):
        errs.append("R2_LAUNCHER_MUSA_GUARD: ov_launch_saw4_hot_tail_musa outside #if defined(__MUSA_BUILD__)")

    step_var_m = re.search(r"\bconst\s+int\s+(\w+)\s*=\s*ov_musa_qsa_split_step\s*\(\s*\)\s*;", clean_l)
    if not step_var_m:
        if "ov_musa_qsa_split_step()" not in clean_l:
            errs.append("R2_LAUNCHER_NO_HELPER_CALL: ov_launch_saw4_hot_tail_musa never calls ov_musa_qsa_split_step()")
            step_expr = r"ov_musa_qsa_split_step\s*\(\s*\)"
        else:
            step_expr = r"ov_musa_qsa_split_step\s*\(\s*\)"
    else:
        step_expr = re.escape(step_var_m.group(1))

    # Extract window branch: `if (tokens >= 2 && tokens <= 8)`
    win_blk = extract_balanced_block(clean_l, r"\bif\s*\(\s*tokens\s*>=\s*2\s*&&\s*tokens\s*<=\s*8\s*\)")
    if not win_blk:
        errs.append("R2_WINDOW_BRANCH_MISSING: missing `if (tokens >= 2 && tokens <= 8)` branch")
    else:
        wbody, _, wend = win_blk
        if re.search(r"\(\s*bound\s*-\s*1\s*\)\s*/\s*64\b", wbody):
            errs.append("R2_WINDOW_SPLIT_STEP: window branch still hardcodes `(bound - 1) / 64`")
        win_uses_step = bool(
            re.search(rf"\(\s*bound\s*-\s*1\s*\)\s*/\s*{step_expr}\s*\+\s*1", wbody)
            or (has_calc_helper and re.search(rf"\bov_musa_qsa_calc_splits\s*\([^)]*\b{step_expr}\b", wbody))
        )
        if not win_uses_step:
            errs.append("R2_WINDOW_SPLIT_STEP: window branch must compute `(bound - 1) / split_step + 1` or call ov_musa_qsa_calc_splits(..., split_step, ...)")
        if "kSkinnySplits" not in wbody or "score_stride / (tokens * kRecord)" not in re.sub(r"\s+", " ", wbody):
            errs.append("R2_WINDOW_CAPS: window branch must keep kSkinnySplits and score_stride/(tokens*kRecord) caps")
        # Check skinny_splits == 1 direct path is 0-atomic (0 done_cnt, 0 merge, passes nullptr)
        w_d1 = extract_if_else_branches(wbody, r"\bif\s*\(\s*skinny_splits\s*==\s*1\s*\)")
        if not w_d1:
            errs.append("R2_WINDOW_DIRECT1_MISSING: window branch missing `if (skinny_splits == 1)` direct path")
        else:
            d1_body, multi_body, _, _ = w_d1
            if "QsaFuseMode::kDirectSplit1" not in d1_body:
                errs.append("R2_WINDOW_DIRECT1_MODE: window splits==1 must launch QsaFuseMode::kDirectSplit1")
            if "ov_musa_qsa_done_cnt" in d1_body:
                errs.append("R2_DIRECT1_ZERO_ATOMIC: window splits==1 MUST NOT call ov_musa_qsa_done_cnt")
            if "ov_saw_skinny_merge_window" in d1_body:
                errs.append("R2_DIRECT1_ZERO_MERGE: window splits==1 MUST NOT launch merge kernel")
            if "nullptr" not in d1_body:
                errs.append("R2_WINDOW_DIRECT1_NULLPTR: window kDirectSplit1 must pass nullptr for done_cnt")
            if "QsaFuseMode::kFusedMulti" not in multi_body or "QsaFuseMode::kSplit" not in multi_body:
                errs.append("R2_WINDOW_MULTI_MODES: window splits>=2 must retain kFusedMulti and kSplit paths")
            if not re.search(r"fuse_on\s*&&\s*skinny_splits\s*<=\s*kMusaQsaFuseMaxSplits", multi_body):
                errs.append("R2_WINDOW_MULTI_GUARD: window splits>=2 must guard done_cnt by fuse_on && <= kMusaQsaFuseMaxSplits")
            if "ov_saw_skinny_merge_window" not in multi_body:
                errs.append("R2_WINDOW_SPLIT_MERGE: window kSplit fallback missing ov_saw_skinny_merge_window")

    # Extract single-token loop branch: `for (int t = 0; t < tokens; ++t)`
    sng_blk = extract_balanced_block(clean_l, r"\bfor\s*\(\s*int\s+t\s*=\s*0\s*;\s*t\s*<\s*tokens\s*;\s*\+\+t\s*\)")
    if not sng_blk:
        errs.append("R2_SINGLE_BRANCH_MISSING: missing `for (int t = 0; t < tokens; ++t)` branch")
    else:
        sbody, _, _ = sng_blk
        if re.search(r"\(\s*bound\s*-\s*1\s*\)\s*/\s*64\b", sbody):
            errs.append("R2_SINGLE_SPLIT_STEP: single branch still hardcodes `(bound - 1) / 64`")
        sng_uses_step = bool(
            re.search(rf"\(\s*bound\s*-\s*1\s*\)\s*/\s*{step_expr}\s*\+\s*1", sbody)
            or (has_calc_helper and re.search(rf"\bov_musa_qsa_calc_splits\s*\([^)]*\b{step_expr}\b", sbody))
        )
        if not sng_uses_step:
            errs.append("R2_SINGLE_SPLIT_STEP: single branch must compute `(bound - 1) / split_step + 1` or call ov_musa_qsa_calc_splits(..., split_step, ...)")
        if "std::max(1," not in re.sub(r"\s+", "", sbody):
            errs.append("R2_SINGLE_MIN1: single branch must keep std::max(1, ...) lower guard")
        s_d1 = extract_if_else_branches(sbody, r"\bif\s*\(\s*skinny_splits\s*==\s*1\s*\)")
        if not s_d1:
            errs.append("R2_SINGLE_DIRECT1_MISSING: single branch missing `if (skinny_splits == 1)` direct path")
        else:
            d1_body, multi_body, _, _ = s_d1
            if "QsaFuseMode::kDirectSplit1" not in d1_body:
                errs.append("R2_SINGLE_DIRECT1_MODE: single splits==1 must launch QsaFuseMode::kDirectSplit1")
            if "ov_musa_qsa_done_cnt" in d1_body:
                errs.append("R2_DIRECT1_ZERO_ATOMIC: single splits==1 MUST NOT call ov_musa_qsa_done_cnt")
            if "ov_saw_skinny_merge" in d1_body:
                errs.append("R2_DIRECT1_ZERO_MERGE: single splits==1 MUST NOT launch merge kernel")
            if "nullptr" not in d1_body:
                errs.append("R2_SINGLE_DIRECT1_NULLPTR: single kDirectSplit1 must pass nullptr for done_cnt")
            if "QsaFuseMode::kFusedMulti" not in multi_body or "QsaFuseMode::kSplit" not in multi_body:
                errs.append("R2_SINGLE_MULTI_MODES: single splits>=2 must retain kFusedMulti and kSplit paths")
            if not re.search(r"fuse_on\s*&&\s*skinny_splits\s*<=\s*kMusaQsaFuseMaxSplits", multi_body):
                errs.append("R2_SINGLE_MULTI_GUARD: single splits>=2 must guard done_cnt by fuse_on && <= kMusaQsaFuseMaxSplits")
            if "ov_saw_skinny_merge<" not in multi_body:
                errs.append("R2_SINGLE_SPLIT_MERGE: single kSplit fallback missing ov_saw_skinny_merge")

    return errs


# ============================================================================
# Part 2 — Bit-Exact IEEE-754 float32 + uint32 Oracle for R1 (1-Pass vs 2-Pass)
# ============================================================================

def f32(x: float) -> float:
    return struct.unpack("<f", struct.pack("<f", x))[0]


def f32_bits(x: float) -> int:
    return struct.unpack("<I", struct.pack("<f", x))[0]


def bits_to_f32(u: int) -> float:
    return struct.unpack("<f", struct.pack("<I", u & 0xFFFFFFFF))[0]


def bf16_to_f32(u16: int) -> float:
    return bits_to_f32((u16 & 0xFFFF) << 16)


def f32_fma(a: float, b: float, c: float) -> float:
    # Python floats are IEEE-754 binary64; exact product + sum of two binary32 inputs
    # rounds identically to binary32 FMA on all normal inputs used here.
    return f32(a * b + c)


def dp4a_u8(w_word: int, x_word: int, acc: int) -> int:
    s = (
        ((w_word & 0xFF) * (x_word & 0xFF))
        + (((w_word >> 8) & 0xFF) * ((x_word >> 8) & 0xFF))
        + (((w_word >> 16) & 0xFF) * ((x_word >> 16) & 0xFF))
        + (((w_word >> 24) & 0xFF) * ((x_word >> 24) & 0xFF))
    )
    return (acc + s) & 0xFFFFFFFF


def pack4_u8(v0: float, v1: float, v2: float, v3: float, inv: float) -> Tuple[int, int]:
    vals = (v0, v1, v2, v3)
    word = 0
    lsum = 0
    for shift, v in enumerate(vals):
        q = max(-127, min(127, int(round(f32(v * inv))))) + 128
        lsum += q
        word |= (q & 0xFF) << (shift * 8)
    return word, lsum


def block_max_256(vals: Sequence[float]) -> float:
    # Exact warp-shuffle tree + 8-warp reduction order
    s_wmax = [0.0] * 8
    for w in range(8):
        m = 0.0
        base = w * 32
        for lane in range(32):
            v = vals[base + lane]
            if v > m:
                m = v
        s_wmax[w] = m
    m_all = s_wmax[0]
    for w in range(1, 8):
        if s_wmax[w] > m_all:
            m_all = s_wmax[w]
    return m_all


def block_sum_u_256(vals: Sequence[int]) -> int:
    return sum(vals) & 0xFFFFFFFF


def block_sum_f_256(vals: Sequence[float], sf_union: List[int]) -> float:
    """Bit-exact 256-thread butterfly warp reduction + 8-warp shared sm.sf reduction."""
    for w in range(8):
        lanes = [vals[w * 32 + l] for l in range(32)]
        for offset in (16, 8, 4, 2, 1):
            lanes = [f32(lanes[l] + lanes[l ^ offset]) for l in range(32)]
        # Write warp sum into union-aliased sm.sf[w] (as raw u32 bits!)
        sf_union[w] = f32_bits(lanes[0])
    # Warp 0 reduces sm.sf[0..7] with butterfly xor 4, 2, 1
    wvals = [bits_to_f32(sf_union[l]) if l < 8 else 0.0 for l in range(32)]
    for offset in (4, 2, 1):
        wvals = [f32(wvals[l] + wvals[l ^ offset]) for l in range(32)]
    return wvals[0]


def quant_row_2048(row_f32: Sequence[float]) -> Tuple[List[int], List[int], float, int]:
    """Exact replica of `inline_quant_fp32_2048_r2_half0` / `rN_to_sx` quant_row."""
    am_per_tid = [0.0] * 256
    for tid in range(256):
        b0 = tid * 4
        b1 = (256 + tid) * 4
        am = max(
            abs(row_f32[b0]), abs(row_f32[b0 + 1]), abs(row_f32[b0 + 2]), abs(row_f32[b0 + 3]),
            abs(row_f32[b1]), abs(row_f32[b1 + 1]), abs(row_f32[b1 + 2]), abs(row_f32[b1 + 3]),
        )
        am_per_tid[tid] = am
    row_amax = block_max_256(am_per_tid)
    out_sc = f32(row_amax * f32(1.0 / 127.0)) if row_amax > 0.0 else 0.0
    inv = f32(127.0 / row_amax) if row_amax > 0.0 else 0.0
    lo_words = [0] * 256
    hi_words = [0] * 256
    lsums = [0] * 256
    for tid in range(256):
        if row_amax > 0.0:
            b0 = tid * 4
            b1 = (256 + tid) * 4
            w0, s0 = pack4_u8(row_f32[b0], row_f32[b0 + 1], row_f32[b0 + 2], row_f32[b0 + 3], inv)
            w1, s1 = pack4_u8(row_f32[b1], row_f32[b1 + 1], row_f32[b1 + 2], row_f32[b1 + 3], inv)
            lo_words[tid] = w0
            hi_words[tid] = w1
            lsums[tid] = (s0 + s1) & 0xFFFFFFFF
        else:
            lo_words[tid] = 0x80808080
            hi_words[tid] = 0x80808080
            lsums[tid] = 8 * 128
    out_su = block_sum_u_256(lsums)
    return lo_words, hi_words, out_sc, out_su


def sim_router_rN_cta(
    *,
    R: int,
    shgate_bf16: bool,
    blk: int,
    rows: int,
    n_expert: int,
    router_scale: float,
    xn_f32_rows: Sequence[Sequence[float]],
    w_shgate_raw: Sequence[int],  # BF16 u16[2048] if shgate_bf16 else f32_bits[2048]
    w64_u32: Sequence[Tuple[int, int, int, int]],  # uint4 array indexed linearly
    w_scales: Sequence[float],
    w_sums: Sequence[int],
    mode: str = "2pass",  # "1pass" | "2pass"
    fault: Optional[str] = None,
) -> Dict[str, List[int]]:
    """Simulate 1 CTA (256 threads) of `imma_u8_router_shgate_inline_rN_kernel` with true union-aliased SMEM.

    Returns bit-exact raw u32 representations for:
      - `sg_out_bits` (length R, unused rows retain CANARY_F32_BITS)
      - `xn_u32_out`  (length R * 512, unused rows retain CANARY_U32)
      - `xn_sc_bits`  (length R, unused rows retain CANARY_F32_BITS)
      - `xn_su_out`   (length R, unused rows retain CANARY_U32)
      - `rl_out_bits` (length R * 8 for experts [blk*8 .. blk*8+7], OOB retain CANARY_F32_BITS)
    """
    CANARY_U32 = 0xDEADBEEF
    CANARY_F32_BITS = 0x7FC01234  # distinct quiet-NaN sentinel

    # True aliased union storage: sm_mem holds uint32 words; sf/sx/sr all start at offset 0!
    sm_words = 512 if (mode == "2pass" and R == 2) else (R * 512)
    sm_mem = [0xCAFEBABE] * sm_words

    sg_out_bits = [CANARY_F32_BITS] * R
    xn_u32_out = [CANARY_U32] * (R * 512)
    xn_sc_bits = [CANARY_F32_BITS] * R
    xn_su_out = [CANARY_U32] * R
    rl_out_bits = [CANARY_F32_BITS] * (R * 8)

    # --- Phase 0: blk == 0 piggybacked sh_gate dot product (uses sm.sf[0..7]) ---
    if blk == 0:
        a = [[0.0] * 256 for _ in range(R)]
        for tid in range(256):
            if shgate_bf16:
                ws = [bf16_to_f32(w_shgate_raw[tid * 8 + j]) for j in range(8)]
                for r in range(R):
                    r_idx = r if r < rows else 0
                    row = xn_f32_rows[r_idx]
                    acc = 0.0
                    base = tid * 8
                    for j in range(8):
                        acc = f32_fma(ws[j], row[base + j], acc)
                    a[r][tid] = acc
            else:
                w_lo = [bits_to_f32(w_shgate_raw[tid * 4 + j]) for j in range(4)]
                w_hi = [bits_to_f32(w_shgate_raw[(256 + tid) * 4 + j]) for j in range(4)]
                for r in range(R):
                    r_idx = r if r < rows else 0
                    row = xn_f32_rows[r_idx]
                    acc = 0.0
                    b0 = tid * 4
                    b1 = (256 + tid) * 4
                    for j in range(4):
                        acc = f32_fma(w_lo[j], row[b0 + j], acc)
                    for j in range(4):
                        acc = f32_fma(w_hi[j], row[b1 + j], acc)
                    a[r][tid] = acc
        for r in range(R):
            tot = block_sum_f_256(a[r], sm_mem)
            if r < rows or (fault == "rem1_oob" and r == 1):
                sg_out_bits[r] = f32_bits(tot)

    # --- Phase 1: Inline quantization into union-aliased sm.sx ---
    xsc = [0.0] * R
    xsu = [0] * R
    q_hi = [[0x80808080] * 256 for _ in range(2)]
    if mode == "2pass" and R == 2:
        for r in range(2):
            r_src = r if r < rows else 0
            lo, hi, sc, su = quant_row_2048(xn_f32_rows[r_src])
            sm_mem[r * 256 : (r + 1) * 256] = lo
            q_hi[r] = hi
            xsc[r] = sc
            xsu[r] = su
    else:
        for r in range(R):
            r_src = r if r < rows else 0
            lo, hi, sc, su = quant_row_2048(xn_f32_rows[r_src])
            sm_mem[r * 512 : r * 512 + 256] = lo
            sm_mem[r * 512 + 256 : (r + 1) * 512] = hi
            xsc[r] = sc
            xsu[r] = su

    # --- Phase 2: blk == 0 CompactX cache writeback (`g_moe_xn_cache`) ---
    if blk == 0:
        if mode == "2pass" and R == 2:
            for tid in range(256):
                xn_u32_out[tid] = sm_mem[tid]
                if fault == "cache_row0_hi_poison":
                    xn_u32_out[256 + tid] = sm_mem[256 + tid]  # BUG: row1 lo instead of q0_hi!
                elif fault == "cache_missing_qhi":
                    pass  # BUG: leaves canary in [256+tid]!
                else:
                    xn_u32_out[256 + tid] = q_hi[0][tid]
                if 1 < rows or fault == "rem1_oob":
                    xn_u32_out[512 + tid] = sm_mem[256 + tid]
                    if fault != "cache_missing_qhi":
                        xn_u32_out[768 + tid] = q_hi[1][tid]
        else:
            for r in range(R):
                if r < rows:
                    for tid in range(256):
                        xn_u32_out[r * 512 + tid] = sm_mem[r * 512 + tid]
                        xn_u32_out[r * 512 + 256 + tid] = sm_mem[r * 512 + 256 + tid]
        for r in range(R):
            if r < rows or (fault == "rem1_oob" and r == 1):
                xn_sc_bits[r] = f32_bits(xsc[r])
                xn_su_out[r] = xsu[r]

    # --- Phase 3: SK8 K-loop (32 lanes x 8 k_sub workers) ---
    b64 = blk >> 3
    sub16 = (blk >> 1) & 3
    sub8 = blk & 1
    wp_base = ((b64 * 32 * 4 + sub16) * 64 + sub8 * 32)
    acc = [[0] * 256 for _ in range(R)]

    def _run_step(tid: int, kt: int) -> None:
        lane32 = tid & 31
        k4 = tid & 3
        wv = w64_u32[wp_base + lane32 + kt * 256]
        if mode == "2pass" and R == 2:
            if fault == "ko_no_mask15":
                ko = kt * 16 + k4
            else:
                ko = (kt & 15) * 16 + k4
            r1_off = 512 if fault == "xp1_stride_512" else 256
            a0 = acc[0][tid]
            a0 = dp4a_u8(wv[0], sm_mem[ko + 0], a0)
            a0 = dp4a_u8(wv[1], sm_mem[ko + 4], a0)
            a0 = dp4a_u8(wv[2], sm_mem[ko + 8], a0)
            a0 = dp4a_u8(wv[3], sm_mem[ko + 12], a0)
            acc[0][tid] = a0
            a1 = acc[1][tid]
            a1 = dp4a_u8(wv[0], sm_mem[r1_off + ko + 0], a1)
            a1 = dp4a_u8(wv[1], sm_mem[r1_off + ko + 4], a1)
            a1 = dp4a_u8(wv[2], sm_mem[r1_off + ko + 8], a1)
            a1 = dp4a_u8(wv[3], sm_mem[r1_off + ko + 12], a1)
            acc[1][tid] = a1
        else:
            ko = kt * 16 + k4
            for r in range(R):
                base = r * 512 + ko
                ar = acc[r][tid]
                ar = dp4a_u8(wv[0], sm_mem[base + 0], ar)
                ar = dp4a_u8(wv[1], sm_mem[base + 4], ar)
                ar = dp4a_u8(wv[2], sm_mem[base + 8], ar)
                ar = dp4a_u8(wv[3], sm_mem[base + 12], ar)
                acc[r][tid] = ar

    if fault == "no_sx_sr_war_sync" and mode == "2pass" and R == 2:
        # Adversarial warp-skew schedule:
        # 1. All 8 warps execute Pass 0 (iters 0, 1) and reload Pass 1 into sm_mem.
        for it in (0, 1):
            for tid in range(256):
                _run_step(tid, (tid >> 5) + it * 8)
        for tid in range(256):
            sm_mem[tid] = q_hi[0][tid]
            if 1 < rows:
                sm_mem[256 + tid] = q_hi[1][tid]
        # 2. Warp 0 (k_sub=0) finishes Pass 1 EARLY and writes sm.sr[0..7, 64..71]
        #    WITHOUT a WAR barrier, clobbering sm.sx[0..7, 64..71]!
        for it in (2, 3):
            for tid in range(32):
                _run_step(tid, (tid >> 5) + it * 8)
        for r in range(2):
            for lane in range(32):
                acc[r][lane] = (acc[r][lane] + acc[r][lane ^ 1]) & 0xFFFFFFFF
            for lane in range(32):
                acc[r][lane] = (acc[r][lane] + acc[r][lane ^ 2]) & 0xFFFFFFFF
            for lane in range(0, 32, 4):
                sm_mem[r * 64 + (lane >> 2)] = acc[r][lane]
        # 3. Warps 1..7 now finish Pass 1 reading clobbered sm_mem[64..71] (kt=20 -> ko=64..79)!
        for it in (2, 3):
            for tid in range(32, 256):
                _run_step(tid, (tid >> 5) + it * 8)
        for r in range(2):
            for w in range(1, 8):
                base = w * 32
                for off in (1, 2):
                    tmp = [(acc[r][base + l] + acc[r][base + (l ^ off)]) & 0xFFFFFFFF for l in range(32)]
                    acc[r][base : base + 32] = tmp
                for l in range(0, 32, 4):
                    sm_mem[r * 64 + w * 8 + (l >> 2)] = acc[r][base + l]
    else:
        for it in range(4):
            for tid in range(256):
                _run_step(tid, (tid >> 5) + it * 8)
            if mode == "2pass" and R == 2 and it == 1:
                # Convergent WAR barrier -> reload Pass 1 -> convergent RAW barrier
                for tid in range(256):
                    sm_mem[tid] = q_hi[0][tid]
                    if 1 < rows:
                        sm_mem[256 + tid] = q_hi[1][tid]

        # Phase 4: shfl_xor(1,2) + convergent WAR barrier + write union-aliased sm.sr
        for r in range(R):
            for w in range(8):
                base = w * 32
                for off in (1, 2):
                    tmp = [(acc[r][base + l] + acc[r][base + (l ^ off)]) & 0xFFFFFFFF for l in range(32)]
                    acc[r][base : base + 32] = tmp
        # Convergent WAR barrier: all warps done reading sm.sx before writing sm.sr
        for r in range(R):
            for tid in range(256):
                if (tid & 3) == 0:
                    k_sub = tid >> 5
                    lane32 = tid & 31
                    idx = k_sub * 8 + (lane32 >> 2)
                    sm_mem[r * 64 + idx] = acc[r][tid]

    # Phase 5: tid < 8 reduces 8 SK8 partials & writes rl_out
    for tid in range(8):
        mr = blk * 8 + tid
        if mr < n_expert:
            ws = f32(w_scales[mr] * router_scale)
            wsu = w_sums[mr]
            for r in range(R):
                if r < rows or (fault == "rem1_oob" and r == 1):
                    d = 0
                    base = r * 64 + tid
                    for k_sub in range(8):
                        d = (d + sm_mem[base + k_sub * 8]) & 0xFFFFFFFF
                    # Signed int32 dequant offset: d - ((wsu + xsu) << 7) + 2048 * 16384
                    raw = (d - (((wsu + xsu[r]) << 7) & 0xFFFFFFFF) + (2048 * 16384)) & 0xFFFFFFFF
                    if raw >= 0x80000000:
                        raw -= 0x100000000
                    val = f32(f32(float(raw)) * f32(ws * xsc[r]))
                    rl_out_bits[r * 8 + tid] = f32_bits(val)

    return {
        "sg_out_bits": sg_out_bits,
        "xn_u32_out": xn_u32_out,
        "xn_sc_bits": xn_sc_bits,
        "xn_su_out": xn_su_out,
        "rl_out_bits": rl_out_bits,
    }


# ============================================================================
# Part 3 — R2 QSA Contract Model & Constrained Combinatorial Testing (CCT)
# ============================================================================

K_SKINNY_SPLITS = 256
K_RECORD = 258
K_MUSA_QSA_FUSE_MAX_SPLITS = 16


def model_qsa_split_step(env_val: Optional[str], *, default: int = 512, fault: Optional[str] = None) -> int:
    """Contract model for `ov_musa_qsa_split_step()` parsing `HERD_MUSA_QSA_SPLIT_STEP`."""
    if env_val is None or env_val == "":
        return default
    s = env_val.lstrip(" \t\n\r\v\f")
    m = re.match(r"^[+-]?\d+", s)
    if not m or m.end() != len(s):
        return default
    parsed = int(m.group(0))
    if fault == "no_zero_clamp":
        return parsed  # Allows 0 -> ZeroDivisionError, negative -> invalid splits!
    if parsed <= 0:
        return default
    if parsed < 64:
        return 64
    if fault == "no_max_clamp":
        return parsed  # Allows 99999 -> long-context parallelism collapse!
    if parsed > 4096:
        return 4096
    return parsed


def model_qsa_launch_signature(
    *,
    tokens: int,
    bound: int,
    env_val: Optional[str],
    fuse_on: bool,
    score_stride: int = 65536,
    done_cnt_alloc_ok: bool = True,
    step_fault: Optional[str] = None,
    hardcode_64: bool = False,
) -> Tuple[int, str, int, str, bool, bool]:
    """Contract outcome signature: (eff_step, branch, skinny_splits, mode, done_cnt_called, merge_launched)."""
    eff_step = 64 if hardcode_64 else model_qsa_split_step(env_val, fault=step_fault)
    if tokens >= 2 and tokens <= 8:
        win_splits = min(K_SKINNY_SPLITS, (bound - 1) // eff_step + 1, score_stride // (tokens * K_RECORD))
        if win_splits >= 1:
            if win_splits == 1:
                return (eff_step, "window", 1, "kDirectSplit1", False, False)
            want_fuse = fuse_on and (win_splits <= K_MUSA_QSA_FUSE_MAX_SPLITS)
            if want_fuse:
                if done_cnt_alloc_ok:
                    return (eff_step, "window", win_splits, "kFusedMulti", True, False)
                return (eff_step, "window", win_splits, "kSplit", True, True)
            return (eff_step, "window", win_splits, "kSplit", False, True)
    # Single-token branch (or window fallback when score_stride < tokens * kRecord)
    sng_splits = max(1, min(K_SKINNY_SPLITS, (bound - 1) // eff_step + 1, score_stride // K_RECORD))
    if sng_splits == 1:
        return (eff_step, "single", 1, "kDirectSplit1", False, False)
    want_fuse = fuse_on and (sng_splits <= K_MUSA_QSA_FUSE_MAX_SPLITS)
    if want_fuse:
        if done_cnt_alloc_ok:
            return (eff_step, "single", sng_splits, "kFusedMulti", True, False)
        return (eff_step, "single", sng_splits, "kSplit", True, True)
    return (eff_step, "single", sng_splits, "kSplit", False, True)


# ============================================================================
# Part 4 — Meta-QA Golden Fixtures (2 Distinct Legal Styles) & 20 Mutations
# ============================================================================

GOLDEN_R1_STYLE_A = r"""
#if defined(__MUSA_BUILD__)
template <bool SHGATE_BF16, int R>
__global__ void __launch_bounds__(256, 4)
imma_u8_router_shgate_inline_rN_kernel(const uint4* __restrict__ w64,
                                       const float* __restrict__ w_scales,
                                       const uint32_t* __restrict__ w_sums,
                                       const void* __restrict__ w_shgate,
                                       const float* __restrict__ xn_f32,
                                       uint32_t* __restrict__ xn_u32_out,
                                       float* __restrict__ xn_sc_out,
                                       uint32_t* __restrict__ xn_su_out,
                                       float* __restrict__ rl_out,
                                       float* __restrict__ sg_out,
                                       float router_scale, int n_expert, int rows) {
    static_assert(R == 2 || R == 4);
    const int blk = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    __shared__ union {
        float sf[8];
        uint32_t sx[(R == 2) ? 512 : (R * 512)];
        unsigned int sr[R * 64];
    } sm;
    if (blk == 0) {
        const float t0 = imma_block_sum_f_256_shfl(0.0f, sm.sf);
        if (tid == 0 && 0 < rows) sg_out[0] = t0;
        __syncthreads();
        const float t1 = imma_block_sum_f_256_shfl(0.0f, sm.sf);
        if (tid == 0 && 1 < rows) sg_out[1] = t1;
        if constexpr (R == 4) {
            __syncthreads();
            if (tid == 0 && 2 < rows) sg_out[2] = t0;
            __syncthreads();
            if (tid == 0 && 3 < rows) sg_out[3] = t1;
        }
        __syncthreads();
    }
    float xsc0 = 0.0f, xsc1 = 0.0f, xsc2 = 0.0f, xsc3 = 0.0f;
    uint32_t xsu0 = 0u, xsu1 = 0u, xsu2 = 0u, xsu3 = 0u;
    uint32_t q0_hi = 0x80808080u, q1_hi = 0x80808080u;
    if constexpr (R == 2) {
        inline_quant_fp32_2048_r2_half0(xn_f32, rows, sm.sx, xsc0, xsu0, q0_hi, xsc1, xsu1, q1_hi);
    } else {
        inline_quant_fp32_2048_rN_to_sx<R>(xn_f32, rows, sm.sx, xsc0, xsu0, xsc1, xsu1, xsc2, xsu2, xsc3, xsu3);
    }
    if (blk == 0 && xn_u32_out) {
        if constexpr (R == 2) {
            xn_u32_out[tid] = sm.sx[tid];
            xn_u32_out[256 + tid] = q0_hi;
            if (1 < rows) {
                xn_u32_out[512 + tid] = sm.sx[256 + tid];
                xn_u32_out[768 + tid] = q1_hi;
            }
        } else {
            xn_u32_out[tid] = sm.sx[tid];
            xn_u32_out[256 + tid] = sm.sx[256 + tid];
        }
        if (tid == 0) {
            xn_sc_out[0] = xsc0; xn_su_out[0] = xsu0;
            if (1 < rows) { xn_sc_out[1] = xsc1; xn_su_out[1] = xsu1; }
        }
    }
    const int k_sub = tid >> 5;
    const int k4 = tid & 3;
    const int lane32 = tid & 31;
    const uint4* wp = w64;
    unsigned int acc0 = 0u, acc1 = 0u, acc2 = 0u, acc3 = 0u;
    uint4 wv = wp[size_t(k_sub) * 256u];
#pragma unroll 1
    for (int kt = k_sub; kt < 32; kt += 8) {
        const uint4 wv_nxt = (kt + 8 < 32) ? wp[size_t(kt + 8) * 256u] : make_uint4(0u, 0u, 0u, 0u);
        const int ko = ((R == 2) ? (kt & 15) : kt) * 16 + k4;
        const uint32_t* xp0 = sm.sx + ko;
        const uint32_t* xp1 = sm.sx + ((R == 2) ? 256 : 512) + ko;
        acc0 = __dp4a(wv.x, xp0[0], acc0);
        acc1 = __dp4a(wv.x, xp1[0], acc1);
        if constexpr (R == 4) { acc2 = __dp4a(wv.x, sm.sx[1024 + ko], acc2); acc3 = __dp4a(wv.x, sm.sx[1536 + ko], acc3); }
        if constexpr (R == 2) {
            if (kt == k_sub + 8) {
                __syncthreads();
                sm.sx[tid] = q0_hi;
                if (1 < rows) sm.sx[256 + tid] = q1_hi;
                __syncthreads();
            }
        }
        wv = wv_nxt;
    }
    __syncthreads();
    if (k4 == 0) {
        const int idx = k_sub * 8 + (lane32 >> 2);
        sm.sr[idx] = acc0;
        sm.sr[64 + idx] = acc1;
    }
    __syncthreads();
    if (tid < 8) {
        const int mr = blk * 8 + tid;
        if (mr < n_expert) {
            rl_out[mr] = 0.0f;
            if (1 < rows) { rl_out[size_t(n_expert) + mr] = 0.0f; }
        }
    }
}
#endif
"""

GOLDEN_R1_STYLE_B = r"""
#ifdef __MUSA_BUILD__
template <bool SHGATE_BF16, int R>
__global__ void __launch_bounds__(256, 4)
imma_u8_router_shgate_inline_rN_kernel(const uint4* __restrict__ w64,
                                       const float* __restrict__ w_scales,
                                       const uint32_t* __restrict__ w_sums,
                                       const void* __restrict__ w_shgate,
                                       const float* __restrict__ xn_f32,
                                       uint32_t* __restrict__ xn_u32_out,
                                       float* __restrict__ xn_sc_out,
                                       uint32_t* __restrict__ xn_su_out,
                                       float* __restrict__ rl_out,
                                       float* __restrict__ sg_out,
                                       float router_scale, int n_expert, int rows) {
    static_assert(R == 2 || R == 4);
    constexpr int kSxWords = (R == 2) ? 512 : (R * 512);
    const int blk = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    __shared__ union SmemBuf {
        float sf[8];
        uint32_t sx[kSxWords];
        unsigned int sr[R * 64];
    } sm;
    if (blk == 0) {
        if (tid == 0 && 0 < rows) sg_out[0] = 0.0f;
        if (tid == 0 && 1 < rows) sg_out[1] = 0.0f;
        if (tid == 0 && 2 < rows) sg_out[2] = 0.0f;
        if (tid == 0 && 3 < rows) sg_out[3] = 0.0f;
        __syncthreads();
    }
    float xsc0 = 0.0f, xsc1 = 0.0f, xsc2 = 0.0f, xsc3 = 0.0f;
    uint32_t xsu0 = 0u, xsu1 = 0u, xsu2 = 0u, xsu3 = 0u;
    uint32_t q0_hi = 0x80808080u, q1_hi = 0x80808080u;
    if constexpr (R == 2) {
        inline_quant_fp32_2048_r2_half0(xn_f32, rows, sm.sx, xsc0, xsu0, q0_hi, xsc1, xsu1, q1_hi);
    } else {
        inline_quant_fp32_2048_rN_to_sx<R>(xn_f32, rows, sm.sx, xsc0, xsu0, xsc1, xsu1, xsc2, xsu2, xsc3, xsu3);
    }
    if (blk == 0 && xn_u32_out) {
        if constexpr (R == 2) {
            xn_u32_out[tid] = sm.sx[tid];
            xn_u32_out[256 + tid] = q0_hi;
            if (1 < rows) {
                xn_u32_out[512 + tid] = sm.sx[256 + tid];
                xn_u32_out[768 + tid] = q1_hi;
            }
        } else {
            xn_u32_out[tid] = sm.sx[tid];
        }
        if (tid == 0) {
            xn_sc_out[0] = xsc0; xn_su_out[0] = xsu0;
            if (1 < rows) { xn_sc_out[1] = xsc1; xn_su_out[1] = xsu1; }
        }
    }
    const int k_sub = tid >> 5;
    const int k4 = tid & 3;
    const uint4* wp = w64;
    unsigned int acc0 = 0u, acc1 = 0u, acc2 = 0u, acc3 = 0u;
    uint4 wv = wp[size_t(k_sub) * 256u];
#pragma unroll 1
    for (int kt = k_sub; kt < 32; kt += 8) {
        const uint4 wv_nxt = (kt + 8 < 32) ? wp[size_t(kt + 8) * 256u] : make_uint4(0u, 0u, 0u, 0u);
        const int ko = ((R == 2) ? (kt % 16) : kt) * 16 + k4;
        const uint32_t* xp0 = sm.sx + ko;
        const uint32_t* xp1 = sm.sx + ((R == 2) ? 256 : 512) + ko;
        acc0 = __dp4a(wv.x, xp0[0], acc0);
        acc1 = __dp4a(wv.x, xp1[0], acc1);
        if constexpr (R == 4) { acc2 += 0; acc3 += 0; }
        if constexpr (R == 2) {
            if ((kt >> 3) == 1) {
                __syncthreads();
                sm.sx[tid] = q0_hi;
                sm.sx[256 + tid] = q1_hi;
                __syncthreads();
            }
        }
        wv = wv_nxt;
    }
    __syncthreads();
    if (k4 == 0) {
        sm.sr[k_sub * 8] = acc0;
        sm.sr[64 + k_sub * 8] = acc1;
    }
    __syncthreads();
    if (tid < 8) {
        const int mr = blk * 8 + tid;
        if (mr < n_expert) {
            rl_out[mr] = 0.0f;
            if (1 < rows) { rl_out[n_expert + mr] = 0.0f; }
        }
    }
}
#endif
"""

GOLDEN_R2_STYLE_A = r"""
#if defined(__MUSA_BUILD__)
static inline int ov_musa_qsa_split_step() {
    static const int step = []() -> int {
        const char* v = std::getenv("HERD_MUSA_QSA_SPLIT_STEP");
        if (!v || !*v) return 512;
        char* end = nullptr;
        const long parsed = std::strtol(v, &end, 10);
        if (end == v || *end != '\0' || parsed <= 0) return 512;
        if (parsed < 64) return 64;
        if (parsed > 4096) return 4096;
        return int(parsed);
    }();
    return step;
}
static void ov_launch_saw4_hot_tail_musa(int tokens, int bound, int score_stride) {
    const int split_step = ov_musa_qsa_split_step();
    const bool fuse_on = ov_musa_qsa_fuse_merge_enabled();
    if (tokens >= 2 && tokens <= 8) {
        const int skinny_splits = std::min({kSkinnySplits, (bound - 1) / split_step + 1,
                                            score_stride / (tokens * kRecord)});
        if (skinny_splits >= 1) {
            if (skinny_splits == 1) {
                ov_saw_skinny_window_hot<QsaFuseMode::kDirectSplit1, false><<<1, 128>>>(nullptr);
            } else {
                uint32_t* done_cnt = (fuse_on && skinny_splits <= kMusaQsaFuseMaxSplits)
                                         ? ov_musa_qsa_done_cnt(tokens, s)
                                         : nullptr;
                if (fuse_on && skinny_splits <= kMusaQsaFuseMaxSplits && done_cnt != nullptr) {
                    ov_saw_skinny_window_hot<QsaFuseMode::kFusedMulti, false><<<1, 128>>>(done_cnt);
                } else {
                    ov_saw_skinny_window_hot<QsaFuseMode::kSplit, false><<<1, 128>>>();
                    ov_saw_skinny_merge_window<1><<<1, 64>>>();
                }
            }
            return;
        }
    }
    for (int t = 0; t < tokens; ++t) {
        const int skinny_splits = std::max(1, std::min({kSkinnySplits, (bound - 1) / split_step + 1,
                                                        score_stride / kRecord}));
        if (skinny_splits == 1) {
            ov_saw_skinny_hot<QsaFuseMode::kDirectSplit1, false><<<1, 128>>>(nullptr);
        } else {
            uint32_t* done_cnt = (fuse_on && skinny_splits <= kMusaQsaFuseMaxSplits)
                                     ? ov_musa_qsa_done_cnt(1, s)
                                     : nullptr;
            if (fuse_on && skinny_splits <= kMusaQsaFuseMaxSplits && done_cnt != nullptr) {
                ov_saw_skinny_hot<QsaFuseMode::kFusedMulti, false><<<1, 128>>>(done_cnt);
            } else {
                ov_saw_skinny_hot<QsaFuseMode::kSplit, false><<<1, 128>>>();
                ov_saw_skinny_merge<1><<<1, 64>>>();
            }
        }
    }
}
#endif
"""

GOLDEN_R2_STYLE_B = r"""
#ifdef __MUSA_BUILD__
static inline int ov_musa_qsa_split_step() {
    const char* s = std::getenv("HERD_MUSA_QSA_SPLIT_STEP");
    if (!s || !*s) return 256;
    const int n = std::atoi(s);
    if (n <= 0) return 256;
    return std::clamp(n, 64, 4096);
}
static void ov_launch_saw4_hot_tail_musa(int tokens, int bound, int score_stride) {
    const int step = ov_musa_qsa_split_step();
    const bool fuse_on = ov_musa_qsa_fuse_merge_enabled();
    if (tokens >= 2 && tokens <= 8) {
        const int skinny_splits = std::min({kSkinnySplits, (bound - 1) / step + 1,
                                            score_stride / (tokens * kRecord)});
        if (skinny_splits >= 1) {
            if (skinny_splits == 1) {
                ov_saw_skinny_window_hot<QsaFuseMode::kDirectSplit1, true><<<1, 128>>>(nullptr);
            } else {
                uint32_t* done_cnt = (fuse_on && skinny_splits <= kMusaQsaFuseMaxSplits)
                                         ? ov_musa_qsa_done_cnt(tokens, s) : nullptr;
                if (fuse_on && skinny_splits <= kMusaQsaFuseMaxSplits && done_cnt != nullptr) {
                    ov_saw_skinny_window_hot<QsaFuseMode::kFusedMulti, true><<<1, 128>>>(done_cnt);
                } else {
                    ov_saw_skinny_window_hot<QsaFuseMode::kSplit, true><<<1, 128>>>();
                    ov_saw_skinny_merge_window<4, 2><<<1, 128>>>();
                }
            }
            return;
        }
    }
    for (int t = 0; t < tokens; ++t) {
        const int skinny_splits = std::max(1, std::min({kSkinnySplits, (bound - 1) / step + 1,
                                                        score_stride / kRecord}));
        if (skinny_splits == 1) {
            ov_saw_skinny_hot<QsaFuseMode::kDirectSplit1, true><<<1, 128>>>(nullptr);
        } else {
            uint32_t* done_cnt = (fuse_on && skinny_splits <= kMusaQsaFuseMaxSplits)
                                     ? ov_musa_qsa_done_cnt(1, s) : nullptr;
            if (fuse_on && skinny_splits <= kMusaQsaFuseMaxSplits && done_cnt != nullptr) {
                ov_saw_skinny_hot<QsaFuseMode::kFusedMulti, true><<<1, 128>>>(done_cnt);
            } else {
                ov_saw_skinny_hot<QsaFuseMode::kSplit, true><<<1, 128>>>();
                ov_saw_skinny_merge<4, 2><<<1, 128>>>();
            }
        }
    }
}
#endif
"""


# ============================================================================
# Part 5 — UnitTest Suite (Compatible with unittest & pytest)
# ============================================================================

class TestWaveM5A3Router3KAndQsaSplitStep(unittest.TestCase):
    # ------------------------------------------------------------------------
    # 1. R1.4 — Bit-Exact 0-ULP Oracle (1-Pass vs 2-Pass) + Sentinel OOB Check
    # ------------------------------------------------------------------------
    def test_r1_bit_exact_0ulp_oracle_and_oob_sentinels(self) -> None:
        rng = random.Random(20260503)

        def make_inputs(pattern: str, R: int, n_expert: int):
            rows_data: List[List[float]] = []
            for r in range(R):
                if pattern == "all_zero":
                    row = [0.0] * 2048
                elif pattern == "row0_zero_row1_peak":
                    row = [0.0] * 2048 if r == 0 else [f32(((-1) ** i) * (0.01 + (i % 17) * 1.37)) for i in range(2048)]
                elif pattern == "half_contrast_neg":
                    # Strongly contrasting K[0..1023] vs K[1024..2047] & row0 vs row1 to amplify any aliasing bug!
                    row = [
                        f32((1.0 if r == 0 else -3.5) * (0.125 + (i % 31) * 0.25))
                        if i < 1024
                        else f32((-7.25 if r == 0 else 2.25) * (0.5 + (i % 19) * 0.4))
                        for i in range(2048)
                    ]
                elif pattern == "extreme_hetero_scale":
                    scale = [1e-4, 1e3, -5e-2, 42.0][r]
                    row = [f32(rng.uniform(-1.0, 1.0) * scale) for _ in range(2048)]
                else:
                    row = [f32(rng.uniform(-2.5, 2.5)) for _ in range(2048)]
                rows_data.append(row)

            # Weight layout: 4 b64 blocks x 32*4*64 = 32768 uint4 entries (covers n_expert <= 256)
            w64_u32 = [
                (
                    rng.getrandbits(32),
                    rng.getrandbits(32),
                    rng.getrandbits(32),
                    rng.getrandbits(32),
                )
                for _ in range(4 * 32 * 4 * 64)
            ]
            w_scales = [f32(rng.uniform(0.005, 0.08)) for _ in range(n_expert)]
            w_sums = [rng.randint(200000, 320000) for _ in range(n_expert)]
            w_sh_bf16 = [rng.randint(0x3800, 0x4200) | (rng.randint(0, 1) << 15) for _ in range(2048)]
            w_sh_f32 = [f32_bits(f32(rng.uniform(-1.5, 1.5))) for _ in range(2048)]
            return rows_data, w64_u32, w_scales, w_sums, w_sh_bf16, w_sh_f32

        # Compact CCT witness table for R1 numerical oracle:
        # (R, rows, shgate_bf16, n_expert, pattern, blks_to_verify, req_subset)
        cases = [
            (2, 2, True,  256, "half_contrast_neg",    (0, 1, 15, 31), ("R1_XNCACHE", "R1_WAR_2PASS")),
            (2, 1, True,  256, "half_contrast_neg",    (0, 17, 31),    ("R1_XNCACHE", "R1_OOB_R4")),
            (2, 2, False, 256, "row0_zero_row1_peak",  (0, 8, 31),     ("R1_XNCACHE", "R1_WAR_2PASS")),
            (2, 2, True,  256, "all_zero",             (0, 3),         ("R1_XNCACHE", "R1_WAR_2PASS")),
            (2, 2, False, 250, "extreme_hetero_scale", (0, 31),        ("R1_WAR_2PASS", "R1_OOB_R4")),
            (2, 1, False, 250, "extreme_hetero_scale", (0, 31),        ("R1_XNCACHE", "R1_OOB_R4")),
            (4, 4, True,  256, "extreme_hetero_scale", (0, 15),        ("R1_OOB_R4",)),
            (4, 3, False, 250, "half_contrast_neg",    (0, 31),        ("R1_OOB_R4",)),
        ]

        CANARY_U32 = 0xDEADBEEF
        CANARY_F32_BITS = 0x7FC01234

        for R, rows, bf16, n_exp, pat, blks, _ in cases:
            rows_data, w64_u32, w_scales, w_sums, w_sh_bf16, w_sh_f32 = make_inputs(pat, R, n_exp)
            w_sh = w_sh_bf16 if bf16 else w_sh_f32
            for blk in blks:
                ref = sim_router_rN_cta(
                    R=R, shgate_bf16=bf16, blk=blk, rows=rows, n_expert=n_exp,
                    router_scale=f32(1.0), xn_f32_rows=rows_data, w_shgate_raw=w_sh,
                    w64_u32=w64_u32, w_scales=w_scales, w_sums=w_sums, mode="1pass",
                )
                dut = sim_router_rN_cta(
                    R=R, shgate_bf16=bf16, blk=blk, rows=rows, n_expert=n_exp,
                    router_scale=f32(1.0), xn_f32_rows=rows_data, w_shgate_raw=w_sh,
                    w64_u32=w64_u32, w_scales=w_scales, w_sums=w_sums,
                    mode="2pass" if R == 2 else "1pass",
                )
                tag = f"R={R},rows={rows},bf16={bf16},n_exp={n_exp},pat={pat},blk={blk}"
                self.assertEqual(dut["sg_out_bits"], ref["sg_out_bits"], f"sg_out 0-ULP mismatch: {tag}")
                self.assertEqual(dut["xn_u32_out"], ref["xn_u32_out"], f"xn_u32_out 0-ULP mismatch: {tag}")
                self.assertEqual(dut["xn_sc_bits"], ref["xn_sc_bits"], f"xn_sc_out 0-ULP mismatch: {tag}")
                self.assertEqual(dut["xn_su_out"], ref["xn_su_out"], f"xn_su_out 0-ULP mismatch: {tag}")
                self.assertEqual(dut["rl_out_bits"], ref["rl_out_bits"], f"rl_out 0-ULP mismatch: {tag}")

                # Explicit OOB sentinel checks for rows < R and mr >= n_expert
                for r in range(rows, R):
                    self.assertEqual(dut["sg_out_bits"][r], CANARY_F32_BITS, f"OOB sg_out[{r}] clobbered: {tag}")
                    self.assertEqual(dut["xn_sc_bits"][r], CANARY_F32_BITS, f"OOB xn_sc[{r}] clobbered: {tag}")
                    self.assertEqual(dut["xn_su_out"][r], CANARY_U32, f"OOB xn_su[{r}] clobbered: {tag}")
                    self.assertTrue(
                        all(w == CANARY_U32 for w in dut["xn_u32_out"][r * 512 : (r + 1) * 512]),
                        f"OOB xn_u32_out row {r} clobbered: {tag}",
                    )
                    self.assertTrue(
                        all(b == CANARY_F32_BITS for b in dut["rl_out_bits"][r * 8 : (r + 1) * 8]),
                        f"OOB rl_out row {r} clobbered: {tag}",
                    )
                for tid in range(8):
                    if blk * 8 + tid >= n_exp:
                        for r in range(R):
                            self.assertEqual(
                                dut["rl_out_bits"][r * 8 + tid], CANARY_F32_BITS,
                                f"OOB mr={blk*8+tid} >= {n_exp} clobbered: {tag}",
                            )

    # ------------------------------------------------------------------------
    # 2. R1 — 6 Falsifying Behavioral Counterexamples (Predictable DevOps Bugs)
    # ------------------------------------------------------------------------
    def test_r1_adversarial_behavioral_counterexamples(self) -> None:
        rng = random.Random(999111)
        # Distinct row0/row1 & low/high K-halves guarantee non-trivial falsification
        rows_data = [
            [f32(0.5 + (i % 13) * 0.2) if i < 1024 else f32(-4.0 - (i % 11) * 0.3) for i in range(2048)],
            [f32(-2.5 - (i % 7) * 0.4) if i < 1024 else f32(3.25 + (i % 5) * 0.5) for i in range(2048)],
        ]
        w64_u32 = [
            (rng.getrandbits(32), rng.getrandbits(32), rng.getrandbits(32), rng.getrandbits(32))
            for _ in range(4 * 32 * 4 * 64)
        ]
        w_scales = [f32(0.03) for _ in range(256)]
        w_sums = [262144 for _ in range(256)]
        w_sh = [rng.randint(0x3C00, 0x4000) for _ in range(2048)]

        ref_r2 = sim_router_rN_cta(
            R=2, shgate_bf16=True, blk=0, rows=2, n_expert=256, router_scale=f32(1.0),
            xn_f32_rows=rows_data, w_shgate_raw=w_sh, w64_u32=w64_u32,
            w_scales=w_scales, w_sums=w_sums, mode="1pass",
        )
        ref_r1 = sim_router_rN_cta(
            R=2, shgate_bf16=True, blk=0, rows=1, n_expert=256, router_scale=f32(1.0),
            xn_f32_rows=rows_data, w_shgate_raw=w_sh, w64_u32=w64_u32,
            w_scales=w_scales, w_sums=w_sums, mode="1pass",
        )

        # CE_R1_1: xn_u32_out[256+tid] mistakenly reads sm.sx[256+tid] (row1 lo) -> poisons g_moe_xn_cache!
        ce1 = sim_router_rN_cta(
            R=2, shgate_bf16=True, blk=0, rows=2, n_expert=256, router_scale=f32(1.0),
            xn_f32_rows=rows_data, w_shgate_raw=w_sh, w64_u32=w64_u32,
            w_scales=w_scales, w_sums=w_sums, mode="2pass", fault="cache_row0_hi_poison",
        )
        self.assertNotEqual(ce1["xn_u32_out"][256:512], ref_r2["xn_u32_out"][256:512])

        # CE_R1_2: Omitting q0_hi/q1_hi stores leaves dead canary in CompactX high halves
        ce2 = sim_router_rN_cta(
            R=2, shgate_bf16=True, blk=0, rows=2, n_expert=256, router_scale=f32(1.0),
            xn_f32_rows=rows_data, w_shgate_raw=w_sh, w64_u32=w64_u32,
            w_scales=w_scales, w_sums=w_sums, mode="2pass", fault="cache_missing_qhi",
        )
        self.assertNotEqual(ce2["xn_u32_out"][256:512], ref_r2["xn_u32_out"][256:512])
        self.assertNotEqual(ce2["xn_u32_out"][768:1024], ref_r2["xn_u32_out"][768:1024])

        # CE_R1_3: Missing (kt & 15) causes out-of-bounds read past sm.sx[512] in Pass 1
        with self.assertRaises(IndexError):
            sim_router_rN_cta(
                R=2, shgate_bf16=True, blk=0, rows=2, n_expert=256, router_scale=f32(1.0),
                xn_f32_rows=rows_data, w_shgate_raw=w_sh, w64_u32=w64_u32,
                w_scales=w_scales, w_sums=w_sums, mode="2pass", fault="ko_no_mask15",
            )

        # CE_R1_4: Legacy xp1 = sm.sx + 512 + ko immediately faults out-of-bounds on 512-word sm.sx
        with self.assertRaises(IndexError):
            sim_router_rN_cta(
                R=2, shgate_bf16=True, blk=0, rows=2, n_expert=256, router_scale=f32(1.0),
                xn_f32_rows=rows_data, w_shgate_raw=w_sh, w64_u32=w64_u32,
                w_scales=w_scales, w_sums=w_sums, mode="2pass", fault="xp1_stride_512",
            )

        # CE_R1_5: Missing convergent WAR __syncthreads() between K-loop and union-aliased sm.sr write
        # Under warp-skew scheduling, warp 0 writes sm.sr[64..71] while warp 4 still reads sm.sx[64..71]!
        ce5 = sim_router_rN_cta(
            R=2, shgate_bf16=True, blk=0, rows=2, n_expert=256, router_scale=f32(1.0),
            xn_f32_rows=rows_data, w_shgate_raw=w_sh, w64_u32=w64_u32,
            w_scales=w_scales, w_sums=w_sums, mode="2pass", fault="no_sx_sr_war_sync",
        )
        self.assertNotEqual(
            ce5["rl_out_bits"], ref_r2["rl_out_bits"],
            "CE_R1_5 MUST prove that omitting sx->sr WAR barrier corrupts rl_out under warp skew!",
        )

        # CE_R1_6: Missing `1 < rows` OOB guard clobbers row-1 global sentinels when rem == 1
        ce6 = sim_router_rN_cta(
            R=2, shgate_bf16=True, blk=0, rows=1, n_expert=256, router_scale=f32(1.0),
            xn_f32_rows=rows_data, w_shgate_raw=w_sh, w64_u32=w64_u32,
            w_scales=w_scales, w_sums=w_sums, mode="2pass", fault="rem1_oob",
        )
        self.assertNotEqual(ce6["sg_out_bits"][1], ref_r1["sg_out_bits"][1])
        self.assertNotEqual(ce6["xn_u32_out"][512:1024], ref_r1["xn_u32_out"][512:1024])
        self.assertNotEqual(ce6["rl_out_bits"][8:16], ref_r1["rl_out_bits"][8:16])

    # ------------------------------------------------------------------------
    # 3. R2.3 — Algorithm-G CCT Combinatorial Matrix & 4 QSA Counterexamples
    # ------------------------------------------------------------------------
    def test_r2_qsa_cct_matrix_and_counterexamples(self) -> None:
        # Full constrained product over key axes:
        # 4 tokens x 8 bounds x 11 env values x 2 fuse_on = 704 feasible rows
        tokens_axis = (1, 2, 4, 8)
        bound_axis = (1, 64, 65, 256, 512, 513, 2048, 8192)
        env_expected_step = {
            None: 512,
            "": 512,
            "64": 64,
            "256": 256,
            "512": 512,
            "0": 512,
            "-5": 512,
            "abc": 512,
            "16": 64,
            "99999": 4096,
            "64abc": 512,
        }
        tested_rows = 0
        unconstrained_stride = 8 * K_SKINNY_SPLITS * K_RECORD
        for tokens in tokens_axis:
            for bound in bound_axis:
                for env_val, exp_step in env_expected_step.items():
                    for fuse_on in (False, True):
                        sig = model_qsa_launch_signature(
                            tokens=tokens,
                            bound=bound,
                            env_val=env_val,
                            fuse_on=fuse_on,
                            score_stride=unconstrained_stride,
                        )
                        eff_step, branch, splits, mode, done_called, merge_launched = sig
                        tested_rows += 1
                        # Derived contract invariants
                        self.assertEqual(eff_step, exp_step)
                        self.assertGreaterEqual(eff_step, 64)
                        self.assertLessEqual(eff_step, 4096)
                        self.assertEqual(branch, "window" if 2 <= tokens <= 8 else "single")
                        exp_splits = min(K_SKINNY_SPLITS, (bound - 1) // exp_step + 1)
                        self.assertEqual(splits, exp_splits)
                        if bound <= exp_step:
                            self.assertEqual(splits, 1)
                            self.assertEqual(mode, "kDirectSplit1")
                            self.assertFalse(done_called, "kDirectSplit1 MUST be 0-atomic (0 done_cnt)")
                            self.assertFalse(merge_launched, "kDirectSplit1 MUST launch 0 merge kernels")
                        else:
                            self.assertGreaterEqual(splits, 2)
                            if fuse_on and splits <= K_MUSA_QSA_FUSE_MAX_SPLITS:
                                self.assertEqual(mode, "kFusedMulti")
                                self.assertTrue(done_called)
                                self.assertFalse(merge_launched)
                            else:
                                self.assertEqual(mode, "kSplit")
                                self.assertFalse(done_called)
                                self.assertTrue(merge_launched)
        self.assertEqual(tested_rows, 704)

        # Distinct targeted witnesses (table-driven outcome signatures) for boundary/fallback interactions:
        # (name, kwargs, expected_signature)
        witness_table = [
            # Graph capture room(2)=256 witness: activates 0-atomic kDirectSplit1 with default step=512!
            (
                "graph_room256_direct1",
                dict(tokens=2, bound=256, env_val=None, fuse_on=False),
                (512, "window", 1, "kDirectSplit1", False, False),
            ),
            # Real 65536-float scratch stride cap: 65536 // (2 * 258) = 127 < 128 splits at bound=8192, step=64
            (
                "stride_65536_caps_128_to_127",
                dict(tokens=2, bound=8192, env_val="64", fuse_on=True, score_stride=65536),
                (64, "window", 127, "kSplit", False, True),
            ),
            # Exact boundary bound == split_step + 1 -> transitions cleanly to splits=2
            (
                "bound_513_fuse_off_ksplit",
                dict(tokens=2, bound=513, env_val="512", fuse_on=False),
                (512, "window", 2, "kSplit", False, True),
            ),
            (
                "bound_513_fuse_on_kfused",
                dict(tokens=2, bound=513, env_val="512", fuse_on=True),
                (512, "window", 2, "kFusedMulti", True, False),
            ),
            # Splits == 17 > kMusaQsaFuseMaxSplits(16) -> must NOT allocate done_cnt, falls back to kSplit+merge
            (
                "splits_gt_fuse_max16",
                dict(tokens=2, bound=512 * 16 + 1, env_val="512", fuse_on=True),
                (512, "window", 17, "kSplit", False, True),
            ),
            # done_cnt allocation failure -> graceful fallback to kSplit + merge (never crashes!)
            (
                "done_cnt_alloc_fail_fallback",
                dict(tokens=2, bound=1024, env_val="512", fuse_on=True, done_cnt_alloc_ok=False),
                (512, "window", 2, "kSplit", True, True),
            ),
            # Tight score_stride caps window splits to 1 -> hits kDirectSplit1 without merge
            (
                "tight_stride_caps_window_to_1",
                dict(tokens=2, bound=2048, env_val="512", fuse_on=True, score_stride=2 * K_RECORD),
                (512, "window", 1, "kDirectSplit1", False, False),
            ),
            # Ultra-tight score_stride < tokens * kRecord -> window skips cleanly to single branch!
            (
                "ultra_tight_stride_window_fallback_single",
                dict(tokens=4, bound=1024, env_val="512", fuse_on=True, score_stride=2 * K_RECORD),
                (512, "single", 2, "kFusedMulti", True, False),
            ),
            # Extreme upper env "99999" clamped to 4096 -> bound=8192 preserves splits=2 parallelism
            (
                "extreme_env_clamped_4096_preserves_splits2",
                dict(tokens=2, bound=8192, env_val="99999", fuse_on=False),
                (4096, "window", 2, "kSplit", False, True),
            ),
        ]
        for name, kw, expected in witness_table:
            self.assertEqual(model_qsa_launch_signature(**kw), expected, f"Witness `{name}` mismatch")

        # 4 Falsifying QSA Behavioral Counterexamples:
        # CE_R2_1: Unclamped "0" triggers ZeroDivisionError!
        with self.assertRaises(ZeroDivisionError):
            model_qsa_launch_signature(tokens=2, bound=256, env_val="0", fuse_on=False, step_fault="no_zero_clamp")

        # CE_R2_2: Unclamped "-5" yields negative splits -> breaks window branch!
        ce_neg = model_qsa_launch_signature(tokens=2, bound=256, env_val="-5", fuse_on=False, step_fault="no_zero_clamp")
        self.assertEqual(ce_neg[1], "single", "CE_R2_2: negative step corrupts window splits and falls out of window!")

        # CE_R2_3: Hardcoded `/ 64` forces bound=256 Graph room into 4 splits + merge kernel!
        ce_64 = model_qsa_launch_signature(tokens=2, bound=256, env_val=None, fuse_on=False, hardcode_64=True)
        self.assertEqual(ce_64, (64, "window", 4, "kSplit", False, True))

        # CE_R2_4: Missing 4096 upper clamp allows "99999" to collapse bound=8192 into splits=1!
        ce_hi = model_qsa_launch_signature(tokens=2, bound=8192, env_val="99999", fuse_on=False, step_fault="no_max_clamp")
        self.assertEqual(ce_hi[2], 1, "CE_R2_4: missing 4096 clamp collapses long-context parallelism to 1 split!")

    # ------------------------------------------------------------------------
    # 4. R2.4 — Closed-Loop Meta-QA: 2 Distinct Goldens (0 FP) + 20 Mutations (100% Kill)
    # ------------------------------------------------------------------------
    def test_meta_qa_goldens_zero_fp_and_20_mutations_100pct_kill(self) -> None:
        # 4.1 — Both distinct legal styles MUST produce 0 errors (0 false positives)
        self.assertEqual(audit_r1_router_r2_smem3k(GOLDEN_R1_STYLE_A), [], "Golden R1 Style A had FP!")
        self.assertEqual(audit_r1_router_r2_smem3k(GOLDEN_R1_STYLE_B), [], "Golden R1 Style B had FP!")
        self.assertEqual(audit_r2_qsa_split_step(GOLDEN_R2_STYLE_A), [], "Golden R2 Style A had FP!")
        self.assertEqual(audit_r2_qsa_split_step(GOLDEN_R2_STYLE_B), [], "Golden R2 Style B had FP!")

        # 4.2 — 14 Single-Point R1 Negative Mutations (every one must be killed with exact tag!)
        r1_mutations: List[Tuple[str, str, str, str]] = [
            (
                "M01_R1_SEPARATE_SMEM_ARRAYS",
                "__shared__ union {\n        float sf[8];\n        uint32_t sx[(R == 2) ? 512 : (R * 512)];\n        unsigned int sr[R * 64];\n    } sm;",
                "__shared__ float sf[8];\n    __shared__ uint32_t sx[R * 512];\n    __shared__ unsigned int sr[R * 64];",
                "R1_SMEM_BUDGET",
            ),
            (
                "M02_R1_R2_SX_STILL_1024",
                "uint32_t sx[(R == 2) ? 512 : (R * 512)];",
                "uint32_t sx[R * 512];",
                "R1_SMEM_BUDGET",
            ),
            (
                "M03_R1_STACK_ARRAY_LMEM",
                "unsigned int acc0 = 0u, acc1 = 0u, acc2 = 0u, acc3 = 0u;",
                "float local_spill[8];\n    unsigned int acc0 = 0u, acc1 = 0u, acc2 = 0u, acc3 = 0u;",
                "R1_ZERO_LMEM",
            ),
            (
                "M04_R1_GLOBAL_ATOMIC",
                "rl_out[mr] = 0.0f;",
                "atomicAdd(&rl_out[mr], 0.0f);",
                "R1_ZERO_ATOMIC",
            ),
            (
                "M05_R1_OUTSIDE_MUSA_GUARD",
                "#if defined(__MUSA_BUILD__)",
                "#if 1",
                "R1_MUSA_GUARD",
            ),
            (
                "M06_R1_CACHE_ROW0_HI_WRONG_SRC",
                "xn_u32_out[256 + tid] = q0_hi;",
                "xn_u32_out[256 + tid] = sm.sx[256 + tid];",
                "R1_XNCACHE_ROW0_HI",
            ),
            (
                "M07_R1_CACHE_ROW1_NO_GUARD",
                "if (1 < rows) {\n                xn_u32_out[512 + tid] = sm.sx[256 + tid];\n                xn_u32_out[768 + tid] = q1_hi;\n            }",
                "xn_u32_out[512 + tid] = sm.sx[256 + tid];\n            xn_u32_out[768 + tid] = q1_hi;",
                "R1_XNCACHE_ROW1_GUARD",
            ),
            (
                "M08_R1_CACHE_ROW1_STRIDE_512",
                "xn_u32_out[512 + tid] = sm.sx[256 + tid];",
                "xn_u32_out[512 + tid] = sm.sx[512 + tid];",
                "R1_XNCACHE_ROW1_LO",
            ),
            (
                "M09_R1_KO_NO_FOLD15",
                "const int ko = ((R == 2) ? (kt & 15) : kt) * 16 + k4;",
                "const int ko = kt * 16 + k4;",
                "R1_2PASS_KO_FOLD",
            ),
            (
                "M10_R1_XP1_NO_STRIDE256",
                "const uint32_t* xp1 = sm.sx + ((R == 2) ? 256 : 512) + ko;",
                "const uint32_t* xp1 = sm.sx + 512 + ko;",
                "R1_2PASS_XP1_STRIDE",
            ),
            (
                "M11_R1_MISSING_RELOAD_PRE_SYNC",
                "if (kt == k_sub + 8) {\n                __syncthreads();\n                sm.sx[tid] = q0_hi;",
                "if (kt == k_sub + 8) {\n                sm.sx[tid] = q0_hi;",
                "R1_2PASS_RELOAD_WAR_SYNC",
            ),
            (
                "M12_R1_MISSING_RELOAD_POST_SYNC",
                "if (1 < rows) sm.sx[256 + tid] = q1_hi;\n                __syncthreads();\n            }",
                "if (1 < rows) sm.sx[256 + tid] = q1_hi;\n            }",
                "R1_2PASS_RELOAD_RAW_SYNC",
            ),
            (
                "M13_R1_MISSING_SX_SR_WAR_SYNC",
                "wv = wv_nxt;\n    }\n    __syncthreads();\n    if (k4 == 0)",
                "wv = wv_nxt;\n    }\n    if (k4 == 0)",
                "R1_UNION_SX_SR_WAR_SYNC",
            ),
            (
                "M14_R1_DROP_R4_PATH",
                "inline_quant_fp32_2048_rN_to_sx<R>(xn_f32, rows, sm.sx, xsc0, xsu0, xsc1, xsu1, xsc2, xsu2, xsc3, xsu3);",
                "/* dropped R4 */",
                "R1_PRESERVE_R4",
            ),
        ]
        for mname, old, new, expected_prefix in r1_mutations:
            self.assertIn(old, GOLDEN_R1_STYLE_A, f"Mutation fixture {mname} anchor missing")
            mutated = GOLDEN_R1_STYLE_A.replace(old, new, 1)
            errs = audit_r1_router_r2_smem3k(mutated)
            self.assertTrue(
                any(e.startswith(expected_prefix) for e in errs),
                f"Mutation {mname} NOT caught with prefix `{expected_prefix}`; got {errs}",
            )

        # 4.3 — 6 Single-Point R2 Negative Mutations (every one must be killed with exact tag!)
        r2_mutations: List[Tuple[str, str, str, str]] = [
            (
                "M15_R2_MISSING_HELPER",
                "static inline int ov_musa_qsa_split_step()",
                "static inline int ov_musa_qsa_unused()",
                "R2_HELPER_MISSING",
            ),
            (
                "M16_R2_NO_ZERO_OR_MIN_CLAMP",
                "if (end == v || *end != '\\0' || parsed <= 0) return 512;\n        if (parsed < 64) return 64;",
                "/* unclamped lower */",
                "R2_ENV_CLAMP_LOWER",
            ),
            (
                "M17_R2_NO_MAX_CLAMP",
                "if (parsed > 4096) return 4096;",
                "/* unclamped upper */",
                "R2_ENV_CLAMP_UPPER",
            ),
            (
                "M18_R2_WINDOW_HARDCODED_64",
                "const int skinny_splits = std::min({kSkinnySplits, (bound - 1) / split_step + 1,",
                "const int skinny_splits = std::min({kSkinnySplits, (bound - 1) / 64 + 1,",
                "R2_WINDOW_SPLIT_STEP",
            ),
            (
                "M19_R2_SINGLE_HARDCODED_64",
                "const int skinny_splits = std::max(1, std::min({kSkinnySplits, (bound - 1) / split_step + 1,",
                "const int skinny_splits = std::max(1, std::min({kSkinnySplits, (bound - 1) / 64 + 1,",
                "R2_SINGLE_SPLIT_STEP",
            ),
            (
                "M20_R2_DIRECT1_CALLS_DONE_CNT",
                "ov_saw_skinny_window_hot<QsaFuseMode::kDirectSplit1, false><<<1, 128>>>(nullptr);",
                "ov_saw_skinny_window_hot<QsaFuseMode::kDirectSplit1, false><<<1, 128>>>(ov_musa_qsa_done_cnt(tokens, s));",
                "R2_DIRECT1_ZERO_ATOMIC",
            ),
        ]
        for mname, old, new, expected_prefix in r2_mutations:
            self.assertIn(old, GOLDEN_R2_STYLE_A, f"Mutation fixture {mname} anchor missing")
            mutated = GOLDEN_R2_STYLE_A.replace(old, new, 1)
            errs = audit_r2_qsa_split_step(mutated)
            self.assertTrue(
                any(e.startswith(expected_prefix) for e in errs),
                f"Mutation {mname} NOT caught with prefix `{expected_prefix}`; got {errs}",
            )

    # ------------------------------------------------------------------------
    # 5. Live Repo Source-Contract Audits (R1 & R2)
    # ------------------------------------------------------------------------
    def test_live_repo_r1_router_r2_smem3k(self) -> None:
        self.assertTrue(IMMA_REPACK_HIP.is_file(), f"Missing {IMMA_REPACK_HIP}")
        src = IMMA_REPACK_HIP.read_text(encoding="utf-8")
        errs = audit_r1_router_r2_smem3k(src)
        self.assertEqual(errs, [], "Live R1 imma_repack.hip defects:\n  - " + "\n  - ".join(errs))

    def test_live_repo_r2_qsa_split_step(self) -> None:
        self.assertTrue(ATTN_OVERHAUL_HIP.is_file(), f"Missing {ATTN_OVERHAUL_HIP}")
        src = ATTN_OVERHAUL_HIP.read_text(encoding="utf-8")
        errs = audit_r2_qsa_split_step(src)
        self.assertEqual(errs, [], "Live R2 attention_overhaul.hip defects:\n  - " + "\n  - ".join(errs))


def main() -> int:
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(TestWaveM5A3Router3KAndQsaSplitStep)
    runner = unittest.TextTestRunner(verbosity=2)
    res = runner.run(suite)
    return 0 if res.wasSuccessful() else 1


if __name__ == "__main__":
    sys.exit(main())
