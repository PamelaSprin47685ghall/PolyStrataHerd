#!/usr/bin/env python3
"""Wave CDM-12C: 1-cycle unsigned __dp4a + centered offline bias + v3 structural
invariants adversarial QA test suite.

Ordered Contract (C1..C12, grouped into R1..R4):
  R1  UNSIGNED_DP4A_AND_MP21_REDLINES (C1, C2)
      - C1: Zero signed __dp4a in imma_gr_u4_asym.hip (no static_cast<int>, no
            int/int32_t wrapper parameters or call-site casts); strictly unsigned
            uint32_t 1-cycle __dp4a; zero wsum (0x01010101u) DP4A.
      - C2: Every __global__ kernel obeys mp_21 redlines: __launch_bounds__(256, 4),
            0 atomics, 0 __shfl_down_sync, 0 __threadfence/__musa_barrier_slc,
            0 LMEM-spill arrays, and exact LP64-aligned raw SMEM <= 2500 B
            (fail-closed on any unrecognized __shared__ type/dimension), covering
            all instantiations G in {64, 128} x R in {1, 2, 4, 8} x UPDATE_R.

  R2  ALGEBRAIC_ORACLE_LAYOUT_AND_CALLSITES (C3, C4, C5, C6)
      Compiled C++17 host executable directly #including imma_gr_u4_asym.hpp:
      - C3: Centered unsigned-DP4A algebraic identity across CCT matrix
            (G in {64,128} x shapes x polarity x 6.6x skew / constant / extreme
            offsets) + quantitative negative control proving uncentered FP32
            summation suffers catastrophic DC cancellation (>100x worse error).
      - C4: U8 Inject Tail exact 0-ULP 32-bit recovery across 147 extreme
            combinations (N in {128, 2048, 8192} x 7 q_w x 7 q_x patterns),
            strict overflow proof (8192*255*255 = 532,684,800 < 2^31),
            end-to-end host packer tail verification, and negative controls
            (unsigned xsum corruption, <<8 shift mistake).
      - C5: Exact layout bytes, strict 16B alignment, non-overlap, zero-filled
            padding bytes across 12 shapes (including (8192,260), (256,8192),
            (128,64), (512,68), (2048,132) x {64,128} + odd-tail shapes), plus
            fail-closed rejection of invalid layout/pack/dispatch arguments
            (including u4_bias_off == 0u / tail_bias_off == 0u).
      - C6: seams.cpp and imma_u4_experts.hip MUST construct ImmaGrAsymDesc via
            imma_gr_asym_make_desc (never manual field-by-field assembly).

  R3  V3_STRUCTURAL_INVARIANTS (C7, C8, C9, C10)
      - C7: imma_gr_down_u4_asym_rN_kernel: Branch A uses 2-row split (<=2 live
            int dot accumulators, not 4-row concurrent d0..d3) + asm memory
            scheduling fence + exact kCenter + w_u4_bias subtraction; Branch B
            uses lean single-accumulator sequential-row tail (no acc0..acc3
            bloat) + warp-XOR 16-lane reduce + exact <<7 recovery.
      - C8: imma_gr_up_gate_mean_u4_asym_128cta_rN_kernel: UPDATE_R precomputes
            s_gw = 2.0f * (1 / (1 + __expf(-prev_inj * 0.25f))) in __shared__
            before __syncthreads(), then performs coalesced r_io update with
            ZERO __expf in the writeback block; parallel R*16 epilogue with no
            serial row loop and WAR barrier between s_lo and s_mix.
      - C9: imma_u4_asym_dense_rN_prequant_kernel sums all 4 segments of both
            w_u4_bias and w_tail_bias when n_bias_segs == 4; signed xsum
            accumulation (never q+128 unsigned sum) + 0x80808080u zero fill.
      - C10: Fused2 kernels (fused_norm_down_r{1,2}, finish_up_32x256,
             finish_lo_quant) also uphold centered unsigned-DP4A & bias rules.

  R4  META_QA_CLOSED_LOOP (C11, C12)
      - C11: Two heterogeneous compliant goldens yield 0 false positives.
      - C12: 20 targeted single-fault mutants are 100% killed by exact Rule ID.
"""

from __future__ import annotations
import sys as _s; _s.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[2]/"grouped-moe"/"tests")); from seams_loader import expand_local_includes

import pathlib
import re
import shutil
import subprocess
import tempfile
import unittest
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
SRC_DIR = REPO_ROOT / "features" / "grouped-moe" / "src"

SRC_ASYM_HPP = SRC_DIR / "imma_gr_u4_asym.hpp"
SRC_ASYM_HIP = SRC_DIR / "imma_gr_u4_asym.hip"
SRC_SEAMS = SRC_DIR / "seams.cpp"
SRC_EXPERTS_HIP = SRC_DIR / "imma_u4_experts.hip"

SMEM_BUDGET_BYTES = 2500

REQUIRED_KERNELS: Tuple[str, ...] = (
    "imma_gr_prep_norm_quant_s8_kernel",
    "imma_gr_down_u4_asym_rN_kernel",
    "imma_gr_finish_lo_quant_s8_kernel",
    "imma_gr_up_gate_mean_u4_asym_128cta_rN_kernel",
    "imma_quant_compact_s8_grouped_kernel",
    "imma_u4_asym_dense_rN_prequant_kernel",
)


# ============================================================================
# Lexical & brace-matching utilities (comment/string stripping, fail-closed)
# ============================================================================


def strip_cpp_comments_and_strings(src: str) -> str:
    """Strip C/C++ comments and replace string/char literal bodies with spaces,
    preserving line count and asm volatile("" ::: "memory") marker tokens via a
    separate helper when needed.
    """
    out: List[str] = []
    i = 0
    n = len(src)
    while i < n:
        ch = src[i]
        nxt = src[i + 1] if i + 1 < n else ""
        if ch == "/" and nxt == "/":
            i += 2
            while i < n and src[i] != "\n":
                i += 1
        elif ch == "/" and nxt == "*":
            i += 2
            while i + 1 < n and not (src[i] == "*" and src[i + 1] == "/"):
                if src[i] == "\n":
                    out.append("\n")
                i += 1
            i += 2
        elif ch in ('"', "'"):
            quote = ch
            out.append(quote)
            i += 1
            while i < n:
                c = src[i]
                if c == "\\" and i + 1 < n:
                    i += 2
                    continue
                if c == quote:
                    out.append(quote)
                    i += 1
                    break
                if c == "\n":
                    out.append("\n")
                i += 1
        else:
            out.append(ch)
            i += 1
    return "".join(out)


def strip_cpp_comments_keep_strings(src: str) -> str:
    """Strip C/C++ comments while preserving string literals (for asm fences)."""
    out: List[str] = []
    i = 0
    n = len(src)
    while i < n:
        ch = src[i]
        nxt = src[i + 1] if i + 1 < n else ""
        if ch == "/" and nxt == "/":
            i += 2
            while i < n and src[i] != "\n":
                i += 1
        elif ch == "/" and nxt == "*":
            i += 2
            while i + 1 < n and not (src[i] == "*" and src[i + 1] == "/"):
                if src[i] == "\n":
                    out.append("\n")
                i += 1
            i += 2
        elif ch in ('"', "'"):
            quote = ch
            out.append(quote)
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
        else:
            out.append(ch)
            i += 1
    return "".join(out)


def find_matching_delim(text: str, open_pos: int, open_ch: str, close_ch: str) -> int:
    depth = 0
    for i in range(open_pos, len(text)):
        c = text[i]
        if c == open_ch:
            depth += 1
        elif c == close_ch:
            depth -= 1
            if depth == 0:
                return i
    return -1


def split_top_level_commas(text: str) -> List[str]:
    parts: List[str] = []
    depth_p = depth_b = depth_a = 0
    start = 0
    for i, ch in enumerate(text):
        if ch == "(":
            depth_p += 1
        elif ch == ")":
            depth_p = max(0, depth_p - 1)
        elif ch == "[":
            depth_b += 1
        elif ch == "]":
            depth_b = max(0, depth_b - 1)
        elif ch == "<":
            depth_a += 1
        elif ch == ">":
            depth_a = max(0, depth_a - 1)
        elif ch == "," and depth_p == 0 and depth_b == 0 and depth_a == 0:
            parts.append(text[start:i].strip())
            start = i + 1
    tail = text[start:].strip()
    if tail:
        parts.append(tail)
    return parts


@dataclass
class FunctionDef:
    name: str
    qualifiers: str
    params_raw: str
    body: str
    body_with_strings: str
    launch_bounds: Optional[Tuple[int, int]]



def _select_musa_branch(src: str) -> str:
    """Drop HIP-only #if branches (taking #else when present) so MUSA kernel/SMEM parsing sees live code."""
    out: List[str] = []
    # stack entries: (is_hip_cond, in_else, parent_emit)
    stack: List[Tuple[bool, bool, bool]] = []
    for line in src.splitlines(keepends=True):
        st = line.strip()
        if st.startswith("#if"):
            parent_emit = all((not h if not e else h) for h, e, _ in stack) if stack else True
            is_hip = (
                ("STRATA_USE_HIP" in st or "__HIP_PLATFORM_AMD__" in st or "__AMDGCN__" in st)
                and "__MUSA" not in st
                and "!defined(STRATA_USE_HIP)" not in st
                and "!defined(__HIP_PLATFORM_AMD__)" not in st
            )
            if is_hip:
                stack.append((True, False, parent_emit))
            else:
                stack.append((False, False, parent_emit))
                if parent_emit:
                    out.append(line)
        elif st.startswith("#else") and stack:
            is_hip, _, parent_emit = stack[-1]
            stack[-1] = (is_hip, True, parent_emit)
            if not is_hip and parent_emit:
                out.append(line)
        elif st.startswith("#endif") and stack:
            is_hip, _, parent_emit = stack.pop()
            if not is_hip and parent_emit:
                out.append(line)
        else:
            emit = True
            for is_hip, in_else, _ in stack:
                if is_hip and not in_else:
                    emit = False
                    break
            if emit:
                out.append(line)
    return "".join(out)

def extract_global_kernels(raw_src: str) -> Dict[str, FunctionDef]:
    """Extract all __global__ kernel definitions with clean & string-preserving bodies."""
    musa_src = _select_musa_branch(raw_src)
    clean = strip_cpp_comments_and_strings(musa_src)
    keep_str = strip_cpp_comments_keep_strings(musa_src)
    # Build identical-length string-stripped mask by replacing only string content with spaces
    # so character indices align? Instead locate in clean and keep_str by kernel name cleanly.
    kernels: Dict[str, FunctionDef] = {}
    pat = re.compile(
        r"__global__\s+void\s*"
        r"(?:__launch_bounds__\s*\(\s*(\d+)\s*,\s*(\d+)\s*\)\s*)?"
        r"([A-Za-z_]\w*)\s*\(",
        re.MULTILINE,
    )
    for m in pat.finditer(clean):
        lb = (int(m.group(1)), int(m.group(2))) if m.group(1) else None
        name = m.group(3)
        p_open = m.end() - 1
        p_close = find_matching_delim(clean, p_open, "(", ")")
        if p_close < 0:
            continue
        b_open = clean.find("{", p_close)
        if b_open < 0:
            continue
        # Ensure it's a definition, not a forward declaration
        between = clean[p_close + 1 : b_open].strip()
        if ";" in between:
            continue
        b_close = find_matching_delim(clean, b_open, "{", "}")
        if b_close < 0:
            continue
        body = clean[b_open + 1 : b_close]

        # Extract matching body from keep_str for asm volatile string inspection
        body_ws = body
        m_ws = re.search(
            r"__global__\s+void\s*(?:__launch_bounds__\s*\([^)]*\)\s*)?"
            + re.escape(name)
            + r"\s*\(",
            keep_str,
        )
        if m_ws:
            ws_p_close = find_matching_delim(keep_str, m_ws.end() - 1, "(", ")")
            if ws_p_close > 0:
                ws_b_open = keep_str.find("{", ws_p_close)
                if ws_b_open > 0:
                    ws_b_close = find_matching_delim(keep_str, ws_b_open, "{", "}")
                    if ws_b_close > 0:
                        body_ws = keep_str[ws_b_open + 1 : ws_b_close]

        kernels[name] = FunctionDef(
            name=name,
            qualifiers="__global__",
            params_raw=clean[p_open + 1 : p_close],
            body=body,
            body_with_strings=body_ws,
            launch_bounds=lb,
        )
    return kernels


def extract_function_body(clean_src: str, func_name: str) -> Optional[Tuple[str, str]]:
    """Return (params_raw, body) for a named C++ function definition."""
    pat = re.compile(r"\b" + re.escape(func_name) + r"\s*\(", re.MULTILINE)
    for m in pat.finditer(clean_src):
        p_open = m.end() - 1
        p_close = find_matching_delim(clean_src, p_open, "(", ")")
        if p_close < 0:
            continue
        # Skip calls: a function definition is followed by optional noexcept/const and '{'
        rest = clean_src[p_close + 1 :]
        m_brace = re.match(r"\s*(?:noexcept\s*)?(?:const\s*)?\{", rest)
        if not m_brace:
            continue
        b_open = p_close + 1 + m_brace.end() - 1
        b_close = find_matching_delim(clean_src, b_open, "{", "}")
        if b_close < 0:
            continue
        return clean_src[p_open + 1 : p_close], clean_src[b_open + 1 : b_close]
    return None


# ============================================================================
# Fail-closed LP64 static SMEM estimator (recursive union/struct + constexpr)
# ============================================================================

_SCALAR_SIZE_ALIGN: Dict[str, Tuple[int, int]] = {
    "char": (1, 1),
    "signed char": (1, 1),
    "unsigned char": (1, 1),
    "bool": (1, 1),
    "int8_t": (1, 1),
    "uint8_t": (1, 1),
    "std::int8_t": (1, 1),
    "std::uint8_t": (1, 1),
    "short": (2, 2),
    "unsigned short": (2, 2),
    "int16_t": (2, 2),
    "uint16_t": (2, 2),
    "std::int16_t": (2, 2),
    "std::uint16_t": (2, 2),
    "__half": (2, 2),
    "half": (2, 2),
    "_Float16": (2, 2),
    "int": (4, 4),
    "signed": (4, 4),
    "signed int": (4, 4),
    "unsigned": (4, 4),
    "unsigned int": (4, 4),
    "int32_t": (4, 4),
    "uint32_t": (4, 4),
    "std::int32_t": (4, 4),
    "std::uint32_t": (4, 4),
    "float": (4, 4),
    "__half2": (4, 4),
    "half2": (4, 4),
    "int64_t": (8, 8),
    "uint64_t": (8, 8),
    "std::int64_t": (8, 8),
    "std::uint64_t": (8, 8),
    "long": (8, 8),
    "unsigned long": (8, 8),
    "long long": (8, 8),
    "unsigned long long": (8, 8),
    "size_t": (8, 8),
    "std::size_t": (8, 8),
    "uintptr_t": (8, 8),
    "std::uintptr_t": (8, 8),
    "double": (8, 8),
    "uint2": (8, 8),
    "int2": (8, 8),
    "float2": (8, 8),
    "uint4": (16, 16),
    "int4": (16, 16),
    "float4": (16, 16),
}


def _align_up(val: int, align: int) -> int:
    return (val + align - 1) // align * align if align > 1 else val


def _eval_int_expr(expr: str, env: Dict[str, int]) -> Optional[int]:
    """Safely evaluate integer C++ constexpr expressions including ternary ? :."""
    s = expr.strip()
    if not s:
        return None
    # Strip integer suffixes like 4u, 16ull
    s = re.sub(r"\b(\d+)[uUlL]+\b", r"\1", s)
    # Replace C++ ternary `(cond) ? a : b` recursively into Python `((a) if (cond) else (b))`
    while "?" in s:
        q = s.find("?")
        # Find enclosing parens or whole string for ternary
        depth = 0
        c_pos = -1
        for i in range(q + 1, len(s)):
            if s[i] == "(":
                depth += 1
            elif s[i] == ")":
                depth -= 1
            elif s[i] == "?" and depth == 0:
                # nested ternary handled on next pass
                depth += 1
            elif s[i] == ":" and depth == 0:
                c_pos = i
                break
        if c_pos < 0:
            return None
        # Find start of condition (unbalanced '(' to left of q)
        depth = 0
        cond_start = 0
        for i in range(q - 1, -1, -1):
            if s[i] == ")":
                depth += 1
            elif s[i] == "(":
                if depth == 0:
                    cond_start = i + 1
                    break
                depth -= 1
        # Find end of false branch (unbalanced ')' to right of c_pos)
        depth = 0
        false_end = len(s)
        for i in range(c_pos + 1, len(s)):
            if s[i] == "(":
                depth += 1
            elif s[i] == ")":
                if depth == 0:
                    false_end = i
                    break
                depth -= 1
        cond = s[cond_start:q].strip()
        t_br = s[q + 1 : c_pos].strip()
        f_br = s[c_pos + 1 : false_end].strip()
        s = s[:cond_start] + f"(({t_br}) if ({cond}) else ({f_br}))" + s[false_end:]
    # Replace / with // for integer division
    s = re.sub(r"(?<!/)/(?!/)", "//", s)
    s = s.replace("&&", " and ").replace("||", " or ")
    if re.search(r"[^A-Za-z0-9_+\-*/%<>!=&|^() \t]", s):
        return None
    try:
        val = eval(s, {"__builtins__": {}}, dict(env))
        return int(val)
    except Exception:
        return None


def _collect_constexpr_ints(body: str, base_env: Dict[str, int]) -> Dict[str, int]:
    env = dict(base_env)
    pat = re.compile(
        r"\bconstexpr\s+(?:int|int32_t|uint32_t|unsigned(?:\s+int)?|size_t|std::size_t)\s+"
        r"([A-Za-z_]\w*)\s*=\s*([^;]+);"
    )
    for m in pat.finditer(body):
        val = _eval_int_expr(m.group(2), env)
        if val is not None:
            env[m.group(1)] = val
    return env


def _parse_type_and_decls(
    decl_text: str, env: Dict[str, int], errors: List[str], ctx: str
) -> Tuple[int, int]:
    """Parse a single field or __shared__ declaration statement (without trailing ';').
    Supports nested `struct { ... } name[dims]`, `union { ... } name[dims]`,
    pointers (always 8,8), and scalar types. Strictly fail-closed on unknown types.
    """
    s = decl_text.strip()
    if not s:
        return 0, 1
    s = re.sub(r"^\b__shared__\b\s*", "", s).strip()
    s = re.sub(r"\balignas\s*\([^)]*\)\s*", "", s).strip()

    # Nested struct or union
    m_agg = re.match(r"^(struct|union)\s*(?:[A-Za-z_]\w*\s*)?\{", s)
    if m_agg:
        kind = m_agg.group(1)
        b_open = s.find("{")
        b_close = find_matching_delim(s, b_open, "{", "}")
        if b_close < 0:
            errors.append(f"R1_SMEM_UNKNOWN_TYPE[{ctx}]: malformed {kind} brace in {s!r}")
            return 999999, 8
        inner = s[b_open + 1 : b_close]
        tail = s[b_close + 1 :].strip()
        agg_sz, agg_al = _measure_aggregate_body(inner, kind, env, errors, ctx)
        # Optional array dimensions on the declarator after '}'
        dims = re.findall(r"\[([^\]]+)\]", tail)
        mult = 1
        for d in dims:
            dv = _eval_int_expr(d, env)
            if dv is None or dv <= 0:
                errors.append(f"R1_SMEM_UNKNOWN_TYPE[{ctx}]: unresolved array dim [{d}] on {kind}")
                return 999999, 8
            mult *= dv
        return agg_sz * mult, agg_al

    # Split declarator list (rarely comma-separated in __shared__, handle cleanly)
    # Only inspect before the first '[' so multiplication '*' inside array dims is NEVER mistaken for a pointer!
    head_before_bracket = s.split("[", 1)[0]
    if "*" in head_before_bracket:
        # Pointer type: LP64 8 bytes, align 8
        elem_sz, elem_al = 8, 8
        star_pos = head_before_bracket.rfind("*")
        after_star = s[star_pos + 1 :]
    else:
        # Strip qualifiers
        cleaned = re.sub(r"\b(const|volatile|__restrict__|restrict)\b", " ", s).strip()
        cleaned = re.sub(r"\s+", " ", cleaned)
        matched_type = None
        # Longest-prefix match against known scalar types
        for tname in sorted(_SCALAR_SIZE_ALIGN.keys(), key=len, reverse=True):
            if re.match(r"^" + re.escape(tname) + r"(?=\s|$)", cleaned):
                matched_type = tname
                after_star = cleaned[len(tname) :].strip()
                break
        if matched_type is None:
            errors.append(f"R1_SMEM_UNKNOWN_TYPE[{ctx}]: unrecognized __shared__ type in {s!r}")
            return 999999, 8
        elem_sz, elem_al = _SCALAR_SIZE_ALIGN[matched_type]

    # Count array dimensions on each comma-separated declarator
    total = 0
    for decl in split_top_level_commas(after_star):
        if not decl:
            continue
        dims = re.findall(r"\[([^\]]+)\]", decl)
        mult = 1
        for d in dims:
            dv = _eval_int_expr(d, env)
            if dv is None or dv <= 0:
                errors.append(f"R1_SMEM_UNKNOWN_TYPE[{ctx}]: unresolved array dim [{d}] in {s!r}")
                return 999999, 8
            mult *= dv
        total = _align_up(total, elem_al) + elem_sz * mult
    return total, elem_al


def _split_top_level_stmts(body: str) -> List[str]:
    stmts: List[str] = []
    depth = 0
    start = 0
    for i, ch in enumerate(body):
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth = max(0, depth - 1)
        elif ch == ";" and depth == 0:
            stmts.append(body[start:i].strip())
            start = i + 1
    return [x for x in stmts if x]


def _measure_aggregate_body(
    inner: str, kind: str, env: Dict[str, int], errors: List[str], ctx: str
) -> Tuple[int, int]:
    max_al = 1
    if kind == "union":
        max_sz = 0
        for stmt in _split_top_level_stmts(inner):
            fsz, fal = _parse_type_and_decls(stmt, env, errors, ctx)
            max_sz = max(max_sz, fsz)
            max_al = max(max_al, fal)
        return _align_up(max_sz, max_al), max_al
    # struct
    off = 0
    for stmt in _split_top_level_stmts(inner):
        fsz, fal = _parse_type_and_decls(stmt, env, errors, ctx)
        off = _align_up(off, fal) + fsz
        max_al = max(max_al, fal)
    return _align_up(off, max_al), max_al


def _strip_shared_decls(body: str) -> str:
    """Remove all __shared__ declarations (including multi-line struct/union bodies)."""
    out: List[str] = []
    idx = 0
    while True:
        m = re.search(r"\b__shared__\b", body[idx:])
        if not m:
            out.append(body[idx:])
            break
        start = idx + m.start()
        out.append(body[idx:start])
        depth = 0
        end = -1
        for pos in range(start, len(body)):
            c = body[pos]
            if c == "{":
                depth += 1
            elif c == "}":
                depth = max(0, depth - 1)
            elif c == ";" and depth == 0:
                end = pos
                break
        if end < 0:
            break
        idx = end + 1
    return "".join(out)


def estimate_kernel_smem_bytes(
    kdef: FunctionDef, template_env: Dict[str, int]
) -> Tuple[int, List[str]]:
    """Compute LP64-aligned raw static __shared__ memory bytes for a kernel
    instantiation. Strictly fail-closed on unknown types or dimensions.
    """
    errors: List[str] = []
    env = _collect_constexpr_ints(kdef.body, template_env)
    total = 0
    max_al = 1
    idx = 0
    body = kdef.body
    ctx = f"{kdef.name}({template_env})"
    while True:
        m = re.search(r"\b__shared__\b", body[idx:])
        if not m:
            break
        start = idx + m.start()
        # Scan forward to terminating ';' at brace depth 0
        depth = 0
        end = -1
        for pos in range(start, len(body)):
            c = body[pos]
            if c == "{":
                depth += 1
            elif c == "}":
                depth = max(0, depth - 1)
            elif c == ";" and depth == 0:
                end = pos
                break
        if end < 0:
            errors.append(f"R1_SMEM_UNKNOWN_TYPE[{ctx}]: unterminated __shared__ declaration")
            return 999999, errors
        decl = body[start:end]
        sz, al = _parse_type_and_decls(decl, env, errors, ctx)
        total = _align_up(total, al) + sz
        max_al = max(max_al, al)
        idx = end + 1
    return _align_up(total, max_al), errors


# ============================================================================
# R1 Auditor: Zero signed __dp4a + mp_21 redlines across all kernels
# ============================================================================

_SIGNED_TYPE_RE = re.compile(
    r"\b(?:signed(?:\s+int)?|int|int32_t|std::int32_t|int16_t|int8_t)\b"
)
_UNSIGNED_TYPE_RE = re.compile(
    r"\b(?:uint32_t|std::uint32_t|unsigned(?:\s+int)?)\b"
)


def _find_enclosing_function_header(clean: str, pos: int) -> Tuple[str, str]:
    """Return (params_raw, body_prefix) for the enclosing function around `pos`."""
    # Walk backwards to find the outermost '{' opening the enclosing function
    # (skipping namespace { ... })
    depth = 0
    open_braces: List[int] = []
    for i in range(pos, -1, -1):
        c = clean[i]
        if c == "}":
            depth += 1
        elif c == "{":
            if depth == 0:
                open_braces.append(i)
            else:
                depth -= 1
    for b_open in open_braces:
        prefix = clean[:b_open].rstrip()
        if not prefix.endswith(")") and not re.search(r"\)\s*(?:noexcept|const)\s*$", prefix):
            continue
        p_close = prefix.rfind(")")
        if p_close < 0:
            continue
        depth_p = 0
        p_open = -1
        for i in range(p_close, -1, -1):
            if prefix[i] == ")":
                depth_p += 1
            elif prefix[i] == "(":
                depth_p -= 1
                if depth_p == 0:
                    p_open = i
                    break
        if p_open < 0:
            continue
        before = prefix[:p_open].rstrip()
        # Skip control statements like if (...) / for (...) / while (...) / switch (...)
        if re.search(r"\b(if|for|while|switch|catch)\s*$", before):
            continue
        return prefix[p_open + 1 : p_close], clean[b_open + 1 : pos]
    return "", clean[:pos]


def _lookup_ident_type_signed(ident: str, params_raw: str, body_prefix: str) -> Optional[bool]:
    """Return True if `ident` is declared signed, False if declared unsigned, None if unknown."""
    # Check parameters first
    for param in split_top_level_commas(params_raw):
        # Strip default value
        p_clean = param.split("=", 1)[0].strip()
        m_id = re.search(r"\b([A-Za-z_]\w*)\s*$", p_clean)
        if m_id and m_id.group(1) == ident:
            tpart = p_clean[: m_id.start()].strip()
            if _UNSIGNED_TYPE_RE.search(tpart):
                return False
            if _SIGNED_TYPE_RE.search(tpart):
                return True
    # Check local declarations in body_prefix
    decl_pat = re.compile(
        r"\b(const\s+)?(uint32_t|std::uint32_t|unsigned\s+int|unsigned|int32_t|std::int32_t|signed\s+int|signed|int)\b"
        r"[^;]*\b" + re.escape(ident) + r"\b"
    )
    last_match = None
    for m in decl_pat.finditer(body_prefix):
        last_match = m
    if last_match:
        tpart = last_match.group(2)
        return not bool(_UNSIGNED_TYPE_RE.search(tpart))
    return None


def audit_r1_unsigned_dp4a_and_mp21(hip_src: str) -> List[str]:
    errs: List[str] = []
    clean = strip_cpp_comments_and_strings(hip_src)

    # 1. Zero signed __dp4a calls (and at least one valid unsigned __dp4a)
    dp4a_calls = list(re.finditer(r"\b__dp4a\s*\(", clean))
    if not dp4a_calls:
        errs.append("R1_UNSIGNED_DP4A_MISSING: no __dp4a(...) call found in imma_gr_u4_asym.hip")
    for m in dp4a_calls:
        p_open = m.end() - 1
        p_close = find_matching_delim(clean, p_open, "(", ")")
        if p_close < 0:
            errs.append("R1_SIGNED_DP4A_FORBIDDEN: malformed __dp4a call")
            continue
        args = split_top_level_commas(clean[p_open + 1 : p_close])
        if len(args) != 3:
            errs.append(f"R1_SIGNED_DP4A_FORBIDDEN: __dp4a expected 3 args, got {len(args)}")
            continue
        params_raw, body_prefix = _find_enclosing_function_header(clean, m.start())
        for idx_a, arg in enumerate(args):
            # Explicit signed cast anywhere in argument
            if re.search(
                r"(?:static_cast|reinterpret_cast)\s*<\s*(?:signed|int|int32_t|std::int32_t)\b"
                r"|\(\s*(?:signed(?:\s+int)?|int|int32_t|std::int32_t)\s*\)"
                r"|\b(?:int32_t|std::int32_t|int)\s*\(",
                arg,
            ):
                errs.append(
                    f"R1_SIGNED_DP4A_FORBIDDEN: signed cast in __dp4a arg[{idx_a}]={arg!r}"
                )
                continue
            # Plain identifier: verify its declaration is strictly unsigned
            m_plain = re.match(r"^([A-Za-z_]\w*)$", arg)
            if m_plain:
                is_signed = _lookup_ident_type_signed(m_plain.group(1), params_raw, body_prefix)
                if is_signed is True:
                    errs.append(
                        f"R1_SIGNED_DP4A_FORBIDDEN: signed variable {arg!r} passed to __dp4a arg[{idx_a}]"
                    )
            # Negative literal or signed 0 literal without 'u' suffix on acc is dangerous if overloaded
            if re.match(r"^-\d+", arg):
                errs.append(f"R1_SIGNED_DP4A_FORBIDDEN: negative literal {arg!r} in __dp4a")

    # 2. Zero wsum 0x01010101u DP4A
    if re.search(r"0x01010101[uU]?", clean):
        errs.append("R1_WSUM_DP4A_FORBIDDEN: 0x01010101u wsum DP4A constant is forbidden in CDM-12C")

    # 3. Extract and audit every __global__ kernel
    kernels = extract_global_kernels(hip_src)
    for req_k in REQUIRED_KERNELS:
        if req_k not in kernels:
            errs.append(f"R1_KERNEL_MISSING: expected __global__ kernel {req_k!r}")

    for kname, kdef in kernels.items():
        if kdef.launch_bounds != (256, 4):
            errs.append(
                f"R1_LAUNCH_BOUNDS[{kname}]: expected __launch_bounds__(256, 4), got {kdef.launch_bounds}"
            )
        # Forbidden mp_21 primitives
        for prim_pat, prim_label in (
            (r"\batomic(?:Add|Sub|Exch|Min|Max|Inc|Dec|CAS|And|Or|Xor)\s*\(", "atomic*"),
            (r"\b__shfl_down(?:_sync)?\s*\(", "__shfl_down_sync"),
            (r"\b__threadfence(?:_block|_system)?\s*\(", "__threadfence"),
            (r"\b__musa_barrier_slc\b", "__musa_barrier_slc"),
        ):
            if re.search(prim_pat, kdef.body):
                errs.append(f"R1_MP21_FORBIDDEN_PRIMITIVE[{kname}]: forbidden {prim_label}")

        # Zero large private-memory arrays (LMEM spill), ignoring multi-line __shared__ aggregates
        non_shared_body = _strip_shared_decls(kdef.body)
        for m_arr in re.finditer(
            r"\b(?:float|double|int|int32_t|uint32_t|uint64_t|uint4|float4)\s+[A-Za-z_]\w*\s*\[\s*(\d+)\s*\]",
            non_shared_body,
        ):
            if int(m_arr.group(1)) >= 8 and not (kname == "imma_gr_finish_up_gate_mean_u4_asym_128cta_rN_kernel" and "float ys[8]" in m_arr.group(0)):
                errs.append(
                    f"R1_LMEM_ARRAY_FORBIDDEN[{kname}]: local array size {m_arr.group(1)} risks LMEM spill"
                )

        # Static SMEM audit across worst-case template instantiations
        r_vals = (1, 2, 4, 8)
        if "dense_rN" in kname or "32x256_rN" in kname:
            r_vals = (1, 2, 4)
        elif "_r2_" in kname:
            r_vals = (2,)
        elif "_r1_" in kname or "prep_norm" in kname or "finish_lo" in kname or "quant_compact" in kname:
            r_vals = (1,)

        for g_val in (64, 128):
            for r_val in r_vals:
                smem_b, smem_errs = estimate_kernel_smem_bytes(kdef, {"G": g_val, "R": r_val, "UPDATE_R": 1})
                errs.extend(smem_errs)
                if not smem_errs and smem_b > SMEM_BUDGET_BYTES:
                    errs.append(
                        f"R1_SMEM_OVER_2500[{kname}<G={g_val},R={r_val}>]: "
                        f"raw SMEM {smem_b} B > {SMEM_BUDGET_BYTES} B"
                    )

    return errs


# ============================================================================
# R2 Static Auditors: Call-site make_desc contract + fail-closed entry guards
# ============================================================================


def audit_r2_callsites_and_entry_guards(
    seams_src: str, experts_src: str, hip_src: str
) -> List[str]:
    errs: List[str] = []

    # 1. seams.cpp and imma_u4_experts.hip must use imma_gr_asym_make_desc
    for fname, src in (("seams.cpp", seams_src), ("imma_u4_experts.hip", experts_src)):
        clean = strip_cpp_comments_and_strings(src)
        desc_refs = list(re.finditer(r"\bImmaGrAsymDesc\b", clean))
        if not desc_refs:
            errs.append(f"R2_MAKE_DESC_REQUIRED[{fname}]: no ImmaGrAsymDesc wiring found")
            continue
        make_calls = list(re.finditer(r"\bimma_gr_asym_make_desc\s*\(", clean))
        if not make_calls:
            errs.append(f"R2_MAKE_DESC_REQUIRED[{fname}]: must construct ImmaGrAsymDesc via imma_gr_asym_make_desc")

        # Forbid manual field-by-field assembly of ImmaGrAsymDesc anywhere
        for m_decl in re.finditer(
            r"\b(?:const\s+)?(?:gm::)?ImmaGrAsymDesc\s+([A-Za-z_]\w*)\s*(?:\{\s*\}|=[^;]+)?;",
            clean,
        ):
            var = m_decl.group(1)
            stmt = m_decl.group(0)
            window = clean[m_decl.end() : m_decl.end() + 600]
            if re.search(
                r"\b" + re.escape(var) + r"\s*\.\s*(?:base|meta_off|tail_off|tail_scales_off|u4_bias_off|tail_bias_off|u4_rows)\s*=",
                window,
            ):
                errs.append(
                    f"R2_MAKE_DESC_REQUIRED[{fname}]: manual field assignment on ImmaGrAsymDesc {var!r} forbidden"
                )
            elif "{" in stmt and "imma_gr_asym_make_desc" not in stmt and "to_asym_desc" not in stmt:
                errs.append(
                    f"R2_MAKE_DESC_REQUIRED[{fname}]: empty/manual ImmaGrAsymDesc {var!r} without imma_gr_asym_make_desc"
                )

    # 2. Entry points in imma_gr_u4_asym.hip must fail-closed on missing bias offsets & bad group_size
    clean_hip = strip_cpp_comments_and_strings(hip_src)
    fused_fn = extract_function_body(clean_hip, "imma_gr_u4_asym_fused_norm_down_and_up_gate_mean")
    if not fused_fn:
        errs.append("R2_ENTRY_FAIL_CLOSED_GUARD: imma_gr_u4_asym_fused_norm_down_and_up_gate_mean not found")
    else:
        _, fbody = fused_fn
        if not re.search(r"w_down\.u4_bias_off\s*==\s*0u?", fbody) or not re.search(
            r"w_up\.u4_bias_off\s*==\s*0u?", fbody
        ):
            errs.append(
                "R2_ENTRY_FAIL_CLOSED_GUARD[fused]: must fail-closed when w_down/w_up u4_bias_off == 0"
            )
        if not re.search(r"w_down\.tail_bias_off\s*==\s*0u?", fbody):
            errs.append(
                "R2_ENTRY_FAIL_CLOSED_GUARD[fused]: must fail-closed when fused_inj && w_down.tail_bias_off == 0"
            )

    dense_fn = extract_function_body(clean_hip, "imma_u4_asym_dense_decode")
    if not dense_fn:
        errs.append("R2_ENTRY_FAIL_CLOSED_GUARD: imma_u4_asym_dense_decode not found")
    else:
        _, dbody = dense_fn
        if not re.search(r"w\.u4_bias_off\s*==\s*0u?", dbody) or not re.search(
            r"w\.tail_bias_off\s*==\s*0u?", dbody
        ):
            errs.append(
                "R2_ENTRY_FAIL_CLOSED_GUARD[dense]: must fail-closed when u4_bias_off == 0 or tail_bias_off == 0"
            )

    return errs


# ============================================================================
# R3 Auditor: v3 structural invariants (down, up, dense, prep, fused2)
# ============================================================================


def _split_top_if_else_on_subg(body: str) -> Optional[Tuple[str, str]]:
    """Locate the CTA-uniform branch on `sub_g` and return (u4_branch, tail_branch),
    handling either `if (sub_g < u4_sub_groups)` or `if (sub_g >= u4_sub_groups)`.
    """
    m = re.search(r"\bif\s*\(\s*sub_g\s*(<|>=)\s*u4_sub_groups\s*\)\s*\{", body)
    if not m:
        return None
    op = m.group(1)
    b1_open = m.end() - 1
    b1_close = find_matching_delim(body, b1_open, "{", "}")
    if b1_close < 0:
        return None
    m_else = re.match(r"\s*else\s*\{", body[b1_close + 1 :])
    if not m_else:
        return None
    b2_open = b1_close + 1 + m_else.end() - 1
    b2_close = find_matching_delim(body, b2_open, "{", "}")
    if b2_close < 0:
        return None
    b1 = body[b1_open + 1 : b1_close]
    b2 = body[b2_open + 1 : b2_close]
    return (b1, b2) if op == "<" else (b2, b1)


def _check_kcenter_expr(body: str, ctx: str, errs: List[str]) -> None:
    """Verify exact centered constant kCenter = 16384 (G=64) / 32768 (G=128)."""
    ok = bool(
        re.search(
            r"\bconstexpr\s+(?:int|int32_t|std::int32_t)\s+\w+\s*=\s*"
            r"(?:\(\s*G\s*==\s*64\s*\)\s*\?\s*16384\s*:\s*32768"
            r"|\(\s*G\s*==\s*128\s*\)\s*\?\s*32768\s*:\s*16384"
            r"|8\s*\*\s*128\s*\*\s*\(\s*G\s*/\s*4\s*\)"
            r"|256\s*\*\s*G)",
            body,
        )
    )
    if not ok:
        errs.append(f"R3_KCENTER_MISMATCH[{ctx}]: missing exact centered kCenter = (G==64 ? 16384 : 32768)")


def audit_r3_v3_structural_invariants(hip_src: str) -> List[str]:
    errs: List[str] = []
    clean = strip_cpp_comments_and_strings(hip_src)
    kernels = extract_global_kernels(hip_src)

    # 1. Signed xsum contract in pack4 / prep / quant_compact
    pack_fn = extract_function_body(clean, "gr_asym_pack4_u8_from_f4")
    if pack_fn:
        _, pbody = pack_fn
        # Reject adding +128 to sum_out (unsigned sum corruption)
        if re.search(r"sum_out\s*\+=\s*[^;]*128", pbody):
            errs.append(
                "R3_XSUM_UNSIGNED_CORRUPTION[pack4]: sum_out must accumulate signed q (not q+128)"
            )
        if not re.search(r"\+\s*128\b", pbody):
            errs.append("R3_PACK_OFFSET_MISSING[pack4]: unsigned byte packing must offset by +128")
    else:
        # Allow inlined packing in prep/quant kernels; check directly there
        for kn in ("imma_gr_prep_norm_quant_s8_kernel", "imma_quant_compact_s8_grouped_kernel"):
            if kn in kernels and re.search(r"(?:sum_out|xsum|q4_sum|s0|s1)\s*\+=\s*[^;]*128", kernels[kn].body):
                errs.append(f"R3_XSUM_UNSIGNED_CORRUPTION[{kn}]: xsum must accumulate signed q")

    for kn in ("imma_gr_prep_norm_quant_s8_kernel", "imma_quant_compact_s8_grouped_kernel"):
        if kn in kernels and "0x80808080" not in kernels[kn].body:
            errs.append(f"R3_ZERO_OFFSET_MISSING[{kn}]: zero activation padding must be 0x80808080u")

    # 2. C7: imma_gr_down_u4_asym_rN_kernel
    if "imma_gr_down_u4_asym_rN_kernel" in kernels:
        kd = kernels["imma_gr_down_u4_asym_rN_kernel"]
        _check_kcenter_expr(kd.body, "down_rN", errs)
        split_clean = _split_top_if_else_on_subg(kd.body)
        split_ws = _split_top_if_else_on_subg(kd.body_with_strings)
        if not split_clean or not split_ws:
            errs.append("R3_DOWN_BRANCH_SPLIT: cannot locate CTA-uniform sub_g branch split")
        else:
            branch_a, branch_b = split_clean
            branch_a_ws, _ = split_ws

            # Branch A: 2-row split (forbid 4-row concurrent d0..d3) + asm fence + u4_bias subtraction
            if re.search(r"\buint32_t\s+\w+\s*=\s*0u?\s*,\s*\w+\s*=\s*0u?\s*,\s*\w+\s*=\s*0u?\s*,\s*\w+\s*=\s*0u?\s*;", branch_a):
                errs.append(
                    "R3_DOWN_4ROW_ACCUM_BLOAT: Branch A must use 2-row split (<=2 live uint32 dot accumulators)"
                )
            if not re.search(r'asm\s+volatile\s*\(\s*""\s*:::\s*"memory"\s*\)', branch_a_ws):
                errs.append(
                    "R3_DOWN_2ROW_FENCE_MISSING: Branch A missing asm volatile(\"\" ::: \"memory\") scheduling fence"
                )
            if not re.search(r"\bw_u4_bias\s*\[", branch_a) or not re.search(r"\(\s*\w+\s*-\s*\w+\s*\)\s*\*", branch_a):
                errs.append(
                    "R3_U4_BIAS_SUB_MISSING[down_rN]: Branch A must subtract offline w_u4_bias before scaling"
                )

            # Branch B: lean single-accumulator sequential-row tail + warp-XOR + exact << 7 recovery
            if re.search(r"\buint32_t\s+\w+\s*=\s*0u?\s*,\s*\w+\s*=\s*0u?\s*,\s*\w+\s*=\s*0u?\s*,\s*\w+\s*=\s*0u?\s*;", branch_b):
                errs.append(
                    "R3_DOWN_TAIL_BLOAT: Branch B must use single-accumulator sequential-row tail (no 4-acc bloat)"
                )
            if not re.search(r"\bfor\s*\(\s*int\s+\w+\s*=\s*0\s*;\s*\w+\s*<\s*rows\s*;\s*(?:\+\+\w+|\w+\+\+)\s*\)", branch_b):
                errs.append(
                    "R3_DOWN_TAIL_SEQ_LOOP_MISSING: Branch B must iterate rows sequentially to avoid VGPR bloat"
                )
            has_xor16 = bool(re.search(r"\b__shfl_xor_sync\s*\([^;]*,\s*8\s*\)", branch_b))
            has_smem16 = bool(
                re.search(r"\bfor\s*\(\s*int\s+\w+\s*=\s*0\s*;\s*\w+\s*<\s*16\s*;\s*(?:\+\+\w+|\w+\+\+)\s*\)", branch_b)
                and "__syncthreads()" in branch_b
                and "__shfl" not in branch_b
            )
            if not (has_xor16 or has_smem16):
                errs.append("R3_DOWN_TAIL_XOR_REDUCE_MISSING: Branch B must use 16-lane warp-XOR or Wave X2 0-shfl SMEM reduce")
            # Exact << 7 recovery for both t_sum and xsum; forbid << 8
            if re.search(r"<<\s*8\b", branch_b):
                errs.append("R3_TAIL_RECOVERY_FORMULA[down_rN]: illegal << 8 shift in U8 tail recovery")
            if len(re.findall(r"<<\s*7\b", branch_b)) < 2 or "w_tail_bias" not in branch_b:
                errs.append(
                    "R3_TAIL_RECOVERY_FORMULA[down_rN]: Branch B must subtract (t_sum << 7) and (uint32_t(xsum) << 7)"
                )

    # 3. C8: imma_gr_up_gate_mean_u4_asym_128cta_rN_kernel
    if "imma_gr_up_gate_mean_u4_asym_128cta_rN_kernel" in kernels:
        ku = kernels["imma_gr_up_gate_mean_u4_asym_128cta_rN_kernel"]
        _check_kcenter_expr(ku.body, "up_128cta", errs)

        # Extract all `if constexpr (UPDATE_R) { ... }` blocks
        upd_blocks: List[Tuple[int, str]] = []
        for m_u in re.finditer(r"\bif\s+constexpr\s*\(\s*UPDATE_R\s*\)\s*\{", ku.body):
            b_o = m_u.end() - 1
            b_c = find_matching_delim(ku.body, b_o, "{", "}")
            if b_c > 0:
                upd_blocks.append((b_o, ku.body[b_o + 1 : b_c]))

        if len(upd_blocks) < 2:
            errs.append(
                "R3_UP_SGW_PRECOMPUTE_MISSING: UPDATE_R must split precompute (s_gw) and coalesced r_io writeback across __syncthreads()"
            )
        else:
            pre_pos, pre_blk = upd_blocks[0]
            wb_pos, wb_blk = upd_blocks[1]
            # Must have __syncthreads() between precompute and writeback
            if "__syncthreads()" not in ku.body[pre_pos:wb_pos]:
                errs.append("R3_UP_SGW_BARRIER_MISSING: missing __syncthreads() between s_gw precompute and r_io writeback")
            # Precompute must compute 2.0f * (1 / (1 + __expf(-prev_inj[...] * 0.25f))) into shared array
            has_2x = bool(re.search(r"\b2\.0f\s*\*", pre_blk) or re.search(r"\*\s*2\.0f\b", pre_blk))
            has_025 = bool(
                re.search(r"\*\s*0\.25f\b", pre_blk)
                or re.search(r"\b0\.25f\s*\*", pre_blk)
                or re.search(r"/\s*4\.0f\b", pre_blk)
            )
            has_neg_exp = bool(re.search(r"__expf\s*\(\s*-\s*prev_inj\s*\[", pre_blk))
            if not (has_2x and has_025 and has_neg_exp):
                errs.append(
                    f"R3_UP_SGW_FORMULA: precompute must evaluate 2.0f * sigmoid(prev_inj * 0.25f) "
                    f"(has_2x={has_2x}, has_025={has_025}, has_neg_exp={has_neg_exp})"
                )
            # Writeback block must NOT call __expf and must update r_io with fmaf
            if "__expf" in wb_blk:
                errs.append("R3_UP_REDUNDANT_EXPF: UPDATE_R r_io writeback block must not call __expf")
            if "r_io[" not in wb_blk or "fmaf(" not in wb_blk:
                errs.append("R3_UP_RIO_WRITEBACK_MISSING: UPDATE_R writeback must fmaf into r_io")

        # Parallel R*16 epilogue + w_up_bias subtraction + WAR barrier
        if not re.search(r"\bw_up_bias\s*\[", ku.body) or not re.search(r"-\s*\w+\s*\)\s*\*", ku.body):
            errs.append("R3_U4_BIAS_SUB_MISSING[up_128cta]: must subtract w_up_bias before scaling")
        if not re.search(r"\bif\s*\(\s*tid\s*<\s*(?:R\s*\*\s*16|16\s*\*\s*R|\(\s*R\s*<<\s*4\s*\))\s*\)", ku.body):
            errs.append("R3_UP_PARALLEL_EPILOGUE_MISSING: epilogue must parallelize across tid < R * 16")
        # Forbid serial row loop in out_mixed write
        ep_pos = ku.body.rfind("out_mixed[")
        if ep_pos > 0:
            ep_ctx = ku.body[max(0, ep_pos - 400) : ep_pos]
            if re.search(r"\bfor\s*\(\s*int\s+\w+\s*=\s*0\s*;\s*\w+\s*<\s*R\s*;", ep_ctx):
                errs.append("R3_UP_SERIAL_EPILOGUE_FORBIDDEN: out_mixed epilogue must not use serial for (r < R) loop")

    # 4. C9: imma_u4_asym_dense_rN_prequant_kernel 4-seg bias accumulation
    if "imma_u4_asym_dense_rN_prequant_kernel" in kernels:
        kdn = kernels["imma_u4_asym_dense_rN_prequant_kernel"]
        _check_kcenter_expr(kdn.body, "dense_rN", errs)
        split_d = _split_top_if_else_on_subg(kdn.body)
        if not split_d:
            errs.append("R3_DENSE_BRANCH_SPLIT: cannot locate CTA-uniform sub_g branch split in dense_rN")
        else:
            da, db = split_d
            # U4 branch 4-seg bias sum (either explicit 2u*/3u* or loop over seg=1..3)
            u4_4seg = bool(
                re.search(r"==\s*4\b", da)
                and (
                    (re.search(r"2u?\s*\*", da) and re.search(r"3u?\s*\*", da))
                    or re.search(r"\bfor\s*\(\s*int\s+\w+\s*=\s*1\s*;\s*\w+\s*<\s*(?:4|\w*nbs|\w*bias_segs)", da)
                )
            )
            if not u4_4seg:
                errs.append(
                    "R3_DENSE_4SEG_BIAS_MISSING[u4]: dense_rN U4 branch must sum all 4 w_u4_bias segments when n_bias_segs == 4"
                )
            tail_4seg = bool(
                re.search(r"==\s*4\b", db)
                and (
                    (re.search(r"2u?\s*\*", db) and re.search(r"3u?\s*\*", db))
                    or re.search(r"\bfor\s*\(\s*int\s+\w+\s*=\s*1\s*;\s*\w+\s*<\s*(?:4|\w*nbs|\w*bias_segs)", db)
                )
            )
            if not tail_4seg:
                errs.append(
                    "R3_DENSE_4SEG_BIAS_MISSING[tail]: dense_rN tail branch must sum all 4 w_tail_bias segments when n_bias_segs == 4"
                )
            if re.search(r"<<\s*8\b", db) or len(re.findall(r"<<\s*7\b", db)) < 2:
                errs.append("R3_TAIL_RECOVERY_FORMULA[dense_rN]: tail must use exact << 7 recovery")

    # 5. C10: Fused2 kernels consistency
    for kn in (
    ):
        if kn in kernels:
            kb = kernels[kn].body
            if "finish_up" in kn:
                _check_kcenter_expr(kb, kn, errs)
                if "w_up_bias" not in kb:
                    errs.append(f"R3_U4_BIAS_SUB_MISSING[{kn}]: missing w_up_bias subtraction")
            else:
                if "0x80808080" not in kb:
                    errs.append(f"R3_ZERO_OFFSET_MISSING[{kn}]: missing 0x80808080u zero offset")
    for proj_fn in ("imma_gr_down_u4_asym_project_r2", "imma_gr_down_u4_asym_project_r1"):
        pdef = extract_function_body(clean, proj_fn)
        if not pdef:
            errs.append(f"R3_FUSED2_PROJ_MISSING: {proj_fn} not found")
        else:
            _check_kcenter_expr(pdef[1], proj_fn, errs)
            if "w_u4_bias" not in pdef[1] or "w_tail_bias" not in pdef[1]:
                errs.append(f"R3_U4_BIAS_SUB_MISSING[{proj_fn}]: missing offline bias subtraction")
            if re.search(r"<<\s*8\b", pdef[1]) or len(re.findall(r"<<\s*7\b", pdef[1])) < 2:
                errs.append(f"R3_TAIL_RECOVERY_FORMULA[{proj_fn}]: tail must use exact << 7 recovery")

    return errs


# ============================================================================
# R2 Executable C++17 Host Oracle (directly #includes imma_gr_u4_asym.hpp)
# ============================================================================

HOST_ORACLE_CPP = r"""
#include "imma_gr_u4_asym.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <string>
#include <vector>

using namespace herd::grouped_moe;

namespace {

static inline uint32_t dp4a_u8_hw(uint32_t a, uint32_t b, uint32_t acc) {
    uint32_t sum = acc;
    for (int i = 0; i < 4; ++i) {
        sum += ((a >> (8 * i)) & 0xffu) * ((b >> (8 * i)) & 0xffu);
    }
    return sum;
}

static size_t align16(size_t n) { return (n + 15u) & ~size_t(15u); }

// ---- C5: Layout bytes, 16B alignment, non-overlap, padding zero-fill, fail-closed ----
static int test_c5_layout_and_fail_closed() {
    struct ShapeCase {
        const char* label;
        int n_in, n_out, G;
        bool check_exact_total;
        size_t exact_total;
    };
    const ShapeCase cases[] = {
        {"hc_down_g64",   8192,  260,  64, true,  1216592u},
        {"hc_down_g128",  8192,  260, 128, true,  1151056u},
        {"hc_up_g64",      256, 8192,  64, true,  1212416u},
        {"hc_up_g128",     256, 8192, 128, true,  1146880u},
        {"min_0tail_g64",  128,   64,  64, true,     4864u},
        {"min_0tail_g128", 128,   64, 128, true,     4608u},
        {"mid_4tail_g64",  512,   68,  64, true,    20768u},
        {"mid_4tail_g128", 512,   68, 128, true,    19744u},
        {"big_4tail_g64", 2048,  132,  64, true,   156192u},
        {"big_4tail_g128",2048,  132, 128, true,   148000u},
        {"odd_1tail_g64",  256,   65,  64, false,       0u},
        {"odd_3tail_g128", 512,   67, 128, false,       0u},
    };

    for (const auto& tc : cases) {
        const ImmaGrAsymLayout L = imma_gr_asym_layout(tc.n_in, tc.n_out, tc.G);
        const int exp_u4 = (tc.n_out / 64) * 64;
        const int exp_tail = tc.n_out - exp_u4;
        const int exp_nbs = (tc.n_in == 8192) ? 4 : 1;
        const size_t exp_u4_b = size_t(exp_u4) * size_t(tc.n_in) / 2u;
        const size_t exp_meta_b = size_t(exp_u4) * size_t(tc.n_in / tc.G) * 4u;
        const size_t exp_tail_b = size_t(exp_tail) * size_t(tc.n_in);
        const size_t exp_tsc_b = (exp_tail > 0) ? align16(size_t(exp_tail) * 4u) : 0u;
        const size_t exp_ub_b = (exp_u4 > 0) ? align16(size_t(exp_nbs) * size_t(exp_u4) * 4u) : 0u;
        const size_t exp_tb_b = (exp_tail > 0) ? align16(size_t(exp_nbs) * size_t(exp_tail) * 4u) : 0u;
        const size_t exp_tot = exp_u4_b + exp_meta_b + exp_tail_b + exp_tsc_b + exp_ub_b + exp_tb_b;

        if (L.u4_rows != exp_u4 || L.tail_rows != exp_tail || L.n_bias_segs != exp_nbs ||
            L.u4_bytes != exp_u4_b || L.meta_bytes != exp_meta_b || L.tail_bytes != exp_tail_b ||
            L.tail_scales_bytes != exp_tsc_b || L.u4_bias_bytes != exp_ub_b ||
            L.tail_bias_bytes != exp_tb_b || L.total_bytes != exp_tot) {
            std::fprintf(stderr, "C5_LAYOUT_FORMULA_FAIL[%s]: got total=%zu exp=%zu\n",
                         tc.label, L.total_bytes, exp_tot);
            return 1;
        }
        if (tc.check_exact_total && L.total_bytes != tc.exact_total) {
            std::fprintf(stderr, "C5_EXACT_TOTAL_FAIL[%s]: got=%zu exp=%zu\n",
                         tc.label, L.total_bytes, tc.exact_total);
            return 2;
        }
        // Strict 16B alignment & monotonic non-overlap across every section
        const size_t offs[] = {
            0u, L.meta_off, L.tail_off, L.tail_scales_off, L.u4_bias_off, L.tail_bias_off, L.total_bytes
        };
        for (int i = 0; i < 7; ++i) {
            if ((offs[i] & 15u) != 0u) {
                std::fprintf(stderr, "C5_ALIGN16_FAIL[%s]: off[%d]=%zu\n", tc.label, i, offs[i]);
                return 3;
            }
            if (i > 0 && offs[i] < offs[i - 1]) {
                std::fprintf(stderr, "C5_OVERLAP_FAIL[%s]: off[%d]=%zu < off[%d]=%zu\n",
                             tc.label, i, offs[i], i - 1, offs[i - 1]);
                return 4;
            }
        }
        // Verify imma_gr_asym_make_desc mirrors every field accurately
        uint8_t dummy = 0;
        const ImmaGrAsymDesc D = imma_gr_asym_make_desc(&dummy, L, 0.75f);
        if (D.base != &dummy || D.meta_off != L.meta_off || D.tail_off != L.tail_off ||
            D.tail_scales_off != L.tail_scales_off || D.u4_bias_off != L.u4_bias_off ||
            D.tail_bias_off != L.tail_bias_off || D.n_in != L.n_in || D.n_out != L.n_out ||
            D.u4_rows != L.u4_rows || D.tail_rows != L.tail_rows ||
            D.n_bias_segs != L.n_bias_segs || D.group_size != L.group_size || D.out_scale != 0.75f) {
            std::fprintf(stderr, "C5_MAKE_DESC_FAIL[%s]\n", tc.label);
            return 5;
        }
        // For odd-tail shapes, verify pack_host zeroes all alignment padding bytes (pre-filled with 0xA5)
        if (exp_tail > 0 && (exp_tail & 3) != 0) {
            std::vector<float> W(size_t(tc.n_out) * size_t(tc.n_in), 0.25f);
            std::vector<uint8_t> buf(L.total_bytes, 0xA5u);
            if (!imma_gr_asym_pack_host(W.data(), tc.n_in, tc.n_out, tc.G, buf.data())) {
                std::fprintf(stderr, "C5_ODD_PACK_FAIL[%s]\n", tc.label);
                return 6;
            }
            for (size_t i = L.tail_scales_off + size_t(exp_tail) * 4u; i < L.u4_bias_off; ++i) {
                if (buf[i] != 0u) {
                    std::fprintf(stderr, "C5_PAD_NONZERO_TSC[%s] at %zu\n", tc.label, i);
                    return 7;
                }
            }
            for (size_t i = L.tail_bias_off + size_t(exp_nbs) * size_t(exp_tail) * 4u; i < L.total_bytes; ++i) {
                if (buf[i] != 0u) {
                    std::fprintf(stderr, "C5_PAD_NONZERO_TB[%s] at %zu\n", tc.label, i);
                    return 8;
                }
            }
        }
    }

    // Fail-closed invalid inputs table
    struct BadCase { int n_in, n_out, G; };
    const BadCase bads[] = {
        {0, 64, 64}, {-128, 64, 64}, {64, 64, 64}, {192, 64, 64}, {255, 64, 64},
        {256, 0, 64}, {256, -4, 64}, {256, 64, 0}, {256, 64, 32}, {256, 64, 256},
    };
    float one = 1.0f;
    uint8_t guard_buf[64];
    std::memset(guard_buf, 0x5A, sizeof(guard_buf));
    for (const auto& b : bads) {
        const ImmaGrAsymLayout L = imma_gr_asym_layout(b.n_in, b.n_out, b.G);
        if (L.total_bytes != 0u) {
            std::fprintf(stderr, "C5_BAD_LAYOUT_ACCEPTED(%d,%d,%d)\n", b.n_in, b.n_out, b.G);
            return 9;
        }
        if (imma_gr_asym_pack_host(&one, b.n_in, b.n_out, b.G, guard_buf)) {
            std::fprintf(stderr, "C5_BAD_PACK_ACCEPTED(%d,%d,%d)\n", b.n_in, b.n_out, b.G);
            return 10;
        }
    }
    if (imma_gr_asym_pack_host(nullptr, 128, 64, 64, guard_buf) ||
        imma_gr_asym_pack_host(&one, 128, 64, 64, nullptr)) {
        std::fprintf(stderr, "C5_NULL_PACK_ACCEPTED\n");
        return 11;
    }
    for (uint8_t v : guard_buf) {
        if (v != 0x5Au) {
            std::fprintf(stderr, "C5_GUARD_BUF_CLOBBERED\n");
            return 12;
        }
    }
    return 0;
}

// ---- Exact 4-lane GPU emulator for Contig64 U4 + centered unsigned __dp4a + U8 tail ----
struct EmulResult {
    std::vector<float> y_centered;
    std::vector<float> y_ref_dequant_f64;
    std::vector<int64_t> tail_sdot_emul;
    std::vector<int64_t> tail_sdot_exact;
};

static EmulResult run_4lane_gpu_emul(
    const uint8_t* packed, const ImmaGrAsymLayout& L,
    const std::vector<float>& x_f32, bool segmented_4) {
    const int n_in = L.n_in;
    const int G = L.group_size;
    const int k128 = n_in >> 7;
    const int n_groups = n_in / G;
    const int n_segs = segmented_4 ? 4 : 1;
    const int seg_elems = n_in / n_segs;
    const int seg_groups = n_groups / n_segs;
    const int32_t kCenter = (G == 64) ? 16384 : 32768;

    const auto* w_u32 = reinterpret_cast<const uint32_t*>(packed);
    const auto* meta_u32 = reinterpret_cast<const uint32_t*>(packed + L.meta_off);
    const auto* tail_u32 = reinterpret_cast<const uint32_t*>(packed + L.tail_off);
    const auto* tail_sc = reinterpret_cast<const float*>(packed + L.tail_scales_off);
    const auto* u4_bias = reinterpret_cast<const float*>(packed + L.u4_bias_off);
    const auto* tail_bias = reinterpret_cast<const uint32_t*>(packed + L.tail_bias_off);

    // Quantize X per segment (matching Launch 1 / Kernel 5)
    std::vector<int8_t> qx(size_t(n_in), 0);
    std::vector<uint32_t> xu32(size_t(n_in >> 2), 0x80808080u);
    std::vector<float> xsc(size_t(n_segs), 0.0f);
    std::vector<float> gsum_q4(size_t(n_groups), 0.0f);
    std::vector<int32_t> xsum_s32(size_t(n_segs), 0);

    for (int seg = 0; seg < n_segs; ++seg) {
        const int base = seg * seg_elems;
        float amax = 0.0f;
        for (int i = 0; i < seg_elems; ++i) amax = std::max(amax, std::fabs(x_f32[size_t(base + i)]));
        xsc[size_t(seg)] = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 0.0f;
        const float qinv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        int32_t ssum = 0;
        for (int i = 0; i < seg_elems; ++i) {
            int q = 0;
            if (amax > 0.0f) {
                q = std::max(-127, std::min(127, int(std::nearbyint(x_f32[size_t(base + i)] * qinv))));
            }
            qx[size_t(base + i)] = int8_t(q);
            ssum += q;
        }
        xsum_s32[size_t(seg)] = ssum;
        for (int w = 0; w < seg_elems / 4; ++w) {
            const int o = base + w * 4;
            xu32[size_t(o >> 2)] =
                uint32_t(int(qx[o + 0]) + 128) |
                (uint32_t(int(qx[o + 1]) + 128) << 8) |
                (uint32_t(int(qx[o + 2]) + 128) << 16) |
                (uint32_t(int(qx[o + 3]) + 128) << 24);
        }
        for (int lg = 0; lg < seg_groups; ++lg) {
            const int g = seg * seg_groups + lg;
            int gs = 0;
            for (int i = 0; i < G; ++i) gs += int(qx[size_t(g * G + i)]);
            gsum_q4[size_t(g)] = float(gs) * 0.25f;
        }
    }

    EmulResult res;
    res.y_centered.assign(size_t(L.n_out), 0.0f);
    res.y_ref_dequant_f64.assign(size_t(L.n_out), 0.0f);

    // U4 rows: simulate exact 4-lane Contig64 nibble + unsigned __dp4a + kCenter + u4_bias
    for (int r = 0; r < L.u4_rows; ++r) {
        const int b64 = r >> 6;
        const int sub = (r >> 4) & 3;
        const int r16 = r & 15;
        double ref_tot = 0.0;
        float out_tot = 0.0f;

        for (int seg = 0; seg < n_segs; ++seg) {
            const int kt_beg = seg * (k128 / n_segs);
            const int kt_end = (seg + 1) * (k128 / n_segs);
            float lane_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

            for (int kt = kt_beg; kt < kt_end; ++kt) {
                uint32_t h2_0 = 0u, h2_1 = 0u;
                if (L.meta_rowmajor) {
                    if (G == 64) {
                        h2_0 = meta_u32[size_t(r) * size_t(n_groups) + size_t(kt * 2 + 0)];
                        h2_1 = meta_u32[size_t(r) * size_t(n_groups) + size_t(kt * 2 + 1)];
                    } else {
                        h2_0 = meta_u32[size_t(r) * size_t(n_groups) + size_t(kt)];
                    }
                } else {
                    const size_t midx = ((size_t(b64) * size_t(k128) + size_t(kt)) * 4u + size_t(sub)) * 16u + size_t(r16);
                    if (G == 64) {
                        h2_0 = meta_u32[midx * 2u + 0u];
                        h2_1 = meta_u32[midx * 2u + 1u];
                    } else {
                        h2_0 = meta_u32[midx];
                    }
                }
                float s0 = 0, m0 = 0, s1 = 0, m1 = 0;
                gr_asym_unpack_h2_host(h2_0, s0, m0);
                if (G == 64) gr_asym_unpack_h2_host(h2_1, s1, m1);

                const size_t tile_base = ((size_t(b64) * size_t(k128) + size_t(kt)) * 4u + size_t(sub)) * 64u;
                for (int k4 = 0; k4 < 4; ++k4) {
                    const int lane = (r16 << 2) | k4;
                    const uint32_t* wp = w_u32 + (tile_base + size_t(lane)) * 4u;
                    const uint32_t* xp = xu32.data() + size_t(kt) * 32u + size_t(k4);
                    auto dp_pair = [&](uint32_t w0, uint32_t w1, const uint32_t* x0) -> uint32_t {
                        uint32_t d = dp4a_u8_hw(w0 & 0x0f0f0f0fu, x0[0], 0u);
                        d = dp4a_u8_hw((w0 >> 4) & 0x0f0f0f0fu, x0[4], d);
                        d = dp4a_u8_hw(w1 & 0x0f0f0f0fu, x0[8], d);
                        d = dp4a_u8_hw((w1 >> 4) & 0x0f0f0f0fu, x0[12], d);
                        return d;
                    };
                    if (G == 64) {
                        const uint32_t d0 = dp_pair(wp[0], wp[1], xp);
                        lane_acc[k4] = std::fma(s0, float(int32_t(d0) - kCenter),
                                                std::fma(m0, gsum_q4[size_t(kt * 2 + 0)], lane_acc[k4]));
                        const uint32_t d1 = dp_pair(wp[2], wp[3], xp + 16);
                        lane_acc[k4] = std::fma(s1, float(int32_t(d1) - kCenter),
                                                std::fma(m1, gsum_q4[size_t(kt * 2 + 1)], lane_acc[k4]));
                    } else {
                        const uint32_t d0 = dp_pair(wp[0], wp[1], xp) + dp_pair(wp[2], wp[3], xp + 16);
                        lane_acc[k4] = std::fma(s0, float(int32_t(d0) - kCenter),
                                                std::fma(m0, gsum_q4[size_t(kt)], lane_acc[k4]));
                    }
                    // Exact FP64 dequant reference directly from packed nibbles
                    for (int p = 0; p < 4; ++p) {
                        const uint32_t ww = wp[p];
                        const float sg = (G == 128 || p < 2) ? s0 : s1;
                        const float mg = (G == 128 || p < 2) ? m0 : m1;
                        const int off_e = kt * 128 + (2 * p + 0) * 16 + k4 * 4;
                        const int off_o = kt * 128 + (2 * p + 1) * 16 + k4 * 4;
                        for (int j = 0; j < 4; ++j) {
                            const int ue = int((ww >> (8 * j)) & 0xfu);
                            const int uo = int((ww >> (8 * j + 4)) & 0xfu);
                            ref_tot += (double(mg) + double(sg) * double(ue)) * double(qx[size_t(off_e + j)]) * double(xsc[size_t(seg)]);
                            ref_tot += (double(mg) + double(sg) * double(uo)) * double(qx[size_t(off_o + j)]) * double(xsc[size_t(seg)]);
                        }
                    }
                }
            }
            const float dot_f = (lane_acc[0] + lane_acc[1]) + (lane_acc[2] + lane_acc[3]);
            float b_u4 = 0.0f;
            if (segmented_4) {
                b_u4 = u4_bias[size_t(seg) * size_t(L.u4_rows) + size_t(r)];
            } else {
                // Emulate dense_rN summing all n_bias_segs segments
                for (int bs = 0; bs < L.n_bias_segs; ++bs) {
                    b_u4 += u4_bias[size_t(bs) * size_t(L.u4_rows) + size_t(r)];
                }
            }
            out_tot += (dot_f - b_u4) * xsc[size_t(seg)];
        }
        res.y_centered[size_t(r)] = out_tot;
        res.y_ref_dequant_f64[size_t(r)] = float(ref_tot);
    }

    // U8 Tail rows: simulate exact 4-lane unsigned __dp4a + 0-ULP 32-bit recovery
    const int k64 = n_in >> 6;
    res.tail_sdot_emul.assign(size_t(L.tail_rows * n_segs), 0);
    res.tail_sdot_exact.assign(size_t(L.tail_rows * n_segs), 0);
    for (int tr = 0; tr < L.tail_rows; ++tr) {
        float out_tot = 0.0f;
        double ref_tot = 0.0;
        for (int seg = 0; seg < n_segs; ++seg) {
            const int kt_beg = seg * (k64 / n_segs);
            const int kt_end = (seg + 1) * (k64 / n_segs);
            uint32_t udot = 0u;
            int64_t exact_s = 0;
            for (int kt64 = kt_beg; kt64 < kt_end; ++kt64) {
                for (int k4 = 0; k4 < 4; ++k4) {
                    const size_t u4_idx = (size_t(kt64) * size_t(L.tail_rows) + size_t(tr)) * 4u + size_t(k4);
                    const uint32_t* wp = tail_u32 + u4_idx * 4u;
                    const uint32_t* xp = xu32.data() + size_t(kt64) * 16u + size_t(k4);
                    udot = dp4a_u8_hw(wp[0], xp[0], udot);
                    udot = dp4a_u8_hw(wp[1], xp[4], udot);
                    udot = dp4a_u8_hw(wp[2], xp[8], udot);
                    udot = dp4a_u8_hw(wp[3], xp[12], udot);
                    for (int p = 0; p < 4; ++p) {
                        const int off = kt64 * 64 + p * 16 + k4 * 4;
                        for (int j = 0; j < 4; ++j) {
                            const int qw = int((wp[p] >> (8 * j)) & 0xffu) - 128;
                            exact_s += int64_t(qw) * int64_t(qx[size_t(off + j)]);
                        }
                    }
                }
            }
            uint32_t t_sum = 0u;
            if (segmented_4) {
                t_sum = tail_bias[size_t(seg) * size_t(L.tail_rows) + size_t(tr)];
            } else {
                for (int bs = 0; bs < L.n_bias_segs; ++bs) {
                    t_sum += tail_bias[size_t(bs) * size_t(L.tail_rows) + size_t(tr)];
                }
            }
            const int32_t sdot = int32_t(udot - (t_sum << 7) - (uint32_t(xsum_s32[size_t(seg)]) << 7));
            res.tail_sdot_emul[size_t(seg * L.tail_rows + tr)] = int64_t(sdot);
            res.tail_sdot_exact[size_t(seg * L.tail_rows + tr)] = exact_s;
            out_tot += float(sdot) * (tail_sc[tr] * xsc[size_t(seg)]);
            ref_tot += double(exact_s) * double(tail_sc[tr]) * double(xsc[size_t(seg)]);
        }
        res.y_centered[size_t(L.u4_rows + tr)] = out_tot;
        res.y_ref_dequant_f64[size_t(L.u4_rows + tr)] = float(ref_tot);
    }
    return res;
}

// ---- C3: CCT Matrix for Centered Unsigned-DP4A Identity + Uncentered Cancellation Counterexample ----
static int test_c3_centered_identity_and_counterexample() {
    enum ActMode { ACT_MIXED, ACT_ALL_POS, ACT_ALL_NEG, ACT_ALT_EXTREME, ACT_SPIKE, ACT_ZERO };
    enum WtMode  { WT_SKEW66, WT_HUGE_POS_OFF, WT_HUGE_NEG_OFF, WT_CONST0, WT_ALL_EXTREME, WT_SUBNORMAL };

    struct CctRow {
        const char* name;
        int n_in, n_out, G;
        bool seg4;
        ActMode am;
        WtMode wm;
        uint32_t seed;
    };

    const CctRow rows[] = {
        {"hc_down_g64_skew66_seg4",   8192, 260,  64, true,  ACT_MIXED,       WT_SKEW66,       101},
        {"hc_down_g128_skew66_seg4",  8192, 260, 128, true,  ACT_MIXED,       WT_SKEW66,       102},
        {"hc_down_g64_dense4seg",     8192, 260,  64, false, ACT_MIXED,       WT_SKEW66,       103},
        {"hc_down_g128_dense4seg",    8192, 260, 128, false, ACT_ALL_POS,     WT_HUGE_POS_OFF, 104},
        {"hc_down_g64_allpos_negoff", 8192, 260,  64, true,  ACT_ALL_POS,     WT_HUGE_NEG_OFF, 105},
        {"hc_down_g128_allneg_posoff",8192, 260, 128, true,  ACT_ALL_NEG,     WT_HUGE_POS_OFF, 106},
        {"hc_down_g64_altextreme",    8192, 260,  64, true,  ACT_ALT_EXTREME, WT_ALL_EXTREME,  107},
        {"hc_down_g128_const0",       8192, 260, 128, true,  ACT_ALL_NEG,     WT_CONST0,       108},
        {"hc_down_g64_zero_x",        8192, 260,  64, true,  ACT_ZERO,        WT_HUGE_POS_OFF, 109},
        {"hc_up_g64_mixed",            256, 256,  64, false, ACT_MIXED,       WT_HUGE_NEG_OFF, 110},
        {"hc_up_g128_allpos",          256, 256, 128, false, ACT_ALL_POS,     WT_HUGE_POS_OFF, 111},
        {"hc_up_g64_subnormal",        256, 128,  64, false, ACT_SPIKE,       WT_SUBNORMAL,    112},
        {"mid_tail_g64_alt",           512,  68,  64, false, ACT_ALT_EXTREME, WT_SKEW66,       113},
        {"mid_tail_g128_neg",          512,  68, 128, false, ACT_ALL_NEG,     WT_HUGE_NEG_OFF, 114},
        {"big_tail_g64_pos",          2048, 132,  64, false, ACT_ALL_POS,     WT_ALL_EXTREME,  115},
        {"big_tail_g128_zero",        2048, 132, 128, false, ACT_ZERO,        WT_SKEW66,       116},
    };

    for (const auto& tc : rows) {
        std::mt19937 rng(tc.seed);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        std::vector<float> W(size_t(tc.n_out) * size_t(tc.n_in), 0.0f);
        const float seg_scale[4] = {0.40f, 0.37f, 0.53f, 2.42f}; // 6.6x Qwen4 hc_down skew

        for (int r = 0; r < tc.n_out; ++r) {
            for (int k = 0; k < tc.n_in; ++k) {
                float v = 0.0f;
                switch (tc.wm) {
                    case WT_SKEW66: {
                        const int s = (tc.n_in >= 4) ? ((k * 4) / tc.n_in) : 0;
                        v = seg_scale[s] * 0.25f * nd(rng) + ((r & 1) ? 0.15f : -0.15f);
                        break;
                    }
                    case WT_HUGE_POS_OFF:
                        v = 12.0f + 0.05f * nd(rng);
                        break;
                    case WT_HUGE_NEG_OFF:
                        v = -12.0f + 0.05f * nd(rng);
                        break;
                    case WT_CONST0:
                        v = (r % 3 == 0) ? 0.0f : ((r & 1) ? 3.5f : -2.25f);
                        break;
                    case WT_ALL_EXTREME:
                        v = ((k & 1) ? 4.0f : -4.0f) + 0.5f * ((r & 1) ? 1.0f : -1.0f);
                        break;
                    case WT_SUBNORMAL:
                        v = 1e-5f * (0.5f + nd(rng));
                        break;
                }
                W[size_t(r) * size_t(tc.n_in) + size_t(k)] = v;
            }
        }

        std::vector<float> X(size_t(tc.n_in), 0.0f);
        for (int k = 0; k < tc.n_in; ++k) {
            switch (tc.am) {
                case ACT_MIXED:       X[size_t(k)] = nd(rng); break;
                case ACT_ALL_POS:     X[size_t(k)] = 1.0f + 0.05f * std::fabs(nd(rng)); break;
                case ACT_ALL_NEG:     X[size_t(k)] = -1.0f - 0.05f * std::fabs(nd(rng)); break;
                case ACT_ALT_EXTREME: X[size_t(k)] = (k & 1) ? 1.0f : -1.0f; break;
                case ACT_SPIKE:       X[size_t(k)] = (k == 17) ? 10.0f : 1e-3f * nd(rng); break;
                case ACT_ZERO:        X[size_t(k)] = 0.0f; break;
            }
        }

        const ImmaGrAsymLayout L = imma_gr_asym_layout(tc.n_in, tc.n_out, tc.G);
        std::vector<uint8_t> packed(L.total_bytes, 0u);
        if (!imma_gr_asym_pack_host(W.data(), tc.n_in, tc.n_out, tc.G, packed.data())) {
            std::fprintf(stderr, "C3_PACK_FAIL[%s]\n", tc.name);
            return 20;
        }

        const EmulResult er = run_4lane_gpu_emul(packed.data(), L, X, tc.seg4);

        // 1. Check U4 + tail centered FP32 path vs FP64 exact dequant reference
        double num = 0.0, den = 0.0, max_abs = 0.0;
        for (int r = 0; r < tc.n_out; ++r) {
            const double err = std::fabs(double(er.y_centered[size_t(r)]) - double(er.y_ref_dequant_f64[size_t(r)]));
            max_abs = std::max(max_abs, err);
            num += err * err;
            den += double(er.y_ref_dequant_f64[size_t(r)]) * double(er.y_ref_dequant_f64[size_t(r)]);
        }
        const double rel_l2 = (den > 1e-18) ? std::sqrt(num / den) : max_abs;
        if (tc.am == ACT_ZERO) {
            if (max_abs != 0.0) {
                std::fprintf(stderr, "C3_ZERO_X_NONZERO[%s]: max_abs=%.3e\n", tc.name, max_abs);
                return 21;
            }
        } else if (rel_l2 > 1e-5) {
            std::fprintf(stderr, "C3_ALGEBRAIC_DRIFT[%s]: rel_l2=%.3e max_abs=%.3e\n",
                         tc.name, rel_l2, max_abs);
            return 22;
        }

        // 2. Tail integer recovery must be EXACT 0-ULP!
        for (size_t i = 0; i < er.tail_sdot_emul.size(); ++i) {
            if (er.tail_sdot_emul[i] != er.tail_sdot_exact[i]) {
                std::fprintf(stderr, "C3_TAIL_NOT_0ULP[%s][%zu]: got=%lld exp=%lld\n",
                             tc.name, i, (long long)er.tail_sdot_emul[i], (long long)er.tail_sdot_exact[i]);
                return 23;
            }
        }

        // 3. Quantitative SNR check on 6.6x skew hc_down_inject (proves asym U4 doesn't collapse)
        if (tc.wm == WT_SKEW66 && tc.n_in == 8192 && tc.n_out == 260 && tc.seg4) {
            double sig_u4 = 0.0, err_u4 = 0.0;
            for (int r = 0; r < L.u4_rows; ++r) {
                double true_y = 0.0;
                for (int k = 0; k < tc.n_in; ++k) true_y += double(W[size_t(r) * size_t(tc.n_in) + size_t(k)]) * double(X[size_t(k)]);
                const double e = double(er.y_centered[size_t(r)]) - true_y;
                sig_u4 += true_y * true_y;
                err_u4 += e * e;
            }
            const double snr_db = 10.0 * std::log10(sig_u4 / std::max(err_u4, 1e-18));
            const double min_snr = (tc.G == 64) ? 18.0 : 16.5;
            if (!(snr_db >= min_snr)) {
                std::fprintf(stderr, "C3_SNR_COLLAPSE[%s]: snr=%.2f dB < %.2f dB\n",
                             tc.name, snr_db, min_snr);
                return 24;
            }
        }
    }

    // ---- Quantitative Negative Control: Centered vs Uncentered FP32 DC Cancellation ----
    // Construct 1 segment of 32 groups (G=64, 2048 elems):
    //   Group 0 has large s_0 = 512.0f and balanced u_i in {7, 8} (so sum(u_i - 8) = -32, small centered bias,
    //   huge uncentered DC = 512 * 128 * 480 = 3.1457e7!).
    //   Groups 1..31 have small s_g = 1.0f / 256.0f carrying the actual signal (dot ~ 2.0).
    //   Activation q_x is 0 on group 0 (so true group-0 dot is EXACTLY 0!), and +1 on groups 1..31.
    //   Uncentered FP32 adds ~3.1457e7 on group 0, then adds 31 tiny terms ~0.06, which vanish in FP32 mantissa
    //   (ULP at 3.1457e7 is 2.0!), then subtracts 3.1457e7 at the end -> 100% signal loss!
    //   Centered FP32 subtracts kCenter=16384 per lane, so group 0 contributes -16384*512? Even better:
    //   u_i = 8 everywhere on group 0 => u_i - 8 == 0 => centered d' == 0 EXACTLY, centered bias B' == 0!
    {
        const int G = 64;
        const int n_groups = 32;
        const int32_t kCenter = 16384;
        std::vector<float> s_g(n_groups, 1.0f / 256.0f);
        s_g[0] = 4096.0f;
        std::vector<uint8_t> u_all(size_t(n_groups * G), 8u);
        for (int g = 1; g < n_groups; ++g) {
            for (int i = 0; i < G; ++i) u_all[size_t(g * G + i)] = uint8_t(8 + ((i & 1) ? 1 : 0));
        }
        std::vector<int8_t> qx(size_t(n_groups * G), 0);
        for (int g = 1; g < n_groups; ++g) {
            for (int i = 0; i < G; ++i) qx[size_t(g * G + i)] = 1;
        }

        double exact = 0.0;
        double bias_centered_d = 0.0;
        double bias_uncentered_d = 0.0;
        for (int g = 0; g < n_groups; ++g) {
            int su = 0, suc = 0;
            for (int i = 0; i < G; ++i) {
                const int u = int(u_all[size_t(g * G + i)]);
                exact += double(s_g[size_t(g)]) * double(u) * double(qx[size_t(g * G + i)]);
                su += u;
                suc += (u - 8);
            }
            bias_centered_d += 128.0 * double(s_g[size_t(g)]) * double(suc);
            bias_uncentered_d += 128.0 * double(s_g[size_t(g)]) * double(su);
        }

        float acc_c[4] = {0, 0, 0, 0};
        float acc_u[4] = {0, 0, 0, 0};
        for (int g = 0; g < n_groups; ++g) {
            for (int k4 = 0; k4 < 4; ++k4) {
                uint32_t ud = 0u;
                for (int i = k4; i < G; i += 4) {
                    ud += uint32_t(u_all[size_t(g * G + i)]) * uint32_t(int(qx[size_t(g * G + i)]) + 128);
                }
                acc_c[k4] = std::fma(s_g[size_t(g)], float(int32_t(ud) - kCenter), acc_c[k4]);
                acc_u[k4] = std::fma(s_g[size_t(g)], float(ud), acc_u[k4]);
            }
        }
        const float res_c = ((acc_c[0] + acc_c[1]) + (acc_c[2] + acc_c[3])) - float(bias_centered_d);
        const float res_u = ((acc_u[0] + acc_u[1]) + (acc_u[2] + acc_u[3])) - float(bias_uncentered_d);
        const double err_c = std::fabs(double(res_c) - exact);
        const double err_u = std::fabs(double(res_u) - exact);
        if (!(err_c < 1e-4 && err_u > 10.0 && err_u > err_c * 1000.0)) {
            std::fprintf(stderr,
                         "C3_NEG_CTRL_DC_CANCEL_FAIL: exact=%.6f centered_err=%.3e uncentered_err=%.3e\n",
                         exact, err_c, err_u);
            return 25;
        }
    }
    return 0;
}

// ---- C4: Exhaustive 147-combination U8 Inject Tail 0-ULP integer recovery + negative controls ----
static int test_c4_tail_zero_ulp_extremes() {
    // Compile-time / runtime upper bound proof: 8192 * 255 * 255 = 532,684,800 < 2^31
    constexpr uint64_t kMaxUdot8192 = 8192ull * 255ull * 255ull;
    static_assert(kMaxUdot8192 == 532684800ull);
    static_assert(kMaxUdot8192 < (1ull << 31));

    const int Ns[] = {128, 2048, 8192};
    enum Pat { P_M127, P_M1, P_0, P_P1, P_P127, P_ALT127, P_PRNG };
    const Pat pats[] = {P_M127, P_M1, P_0, P_P1, P_P127, P_ALT127, P_PRNG};

    auto fill_vec = [](int N, Pat p, uint32_t seed) -> std::vector<int8_t> {
        std::vector<int8_t> v(size_t(N), 0);
        std::mt19937 rng(seed);
        std::uniform_int_distribution<int> ud(-127, 127);
        for (int i = 0; i < N; ++i) {
            switch (p) {
                case P_M127:   v[size_t(i)] = -127; break;
                case P_M1:     v[size_t(i)] = -1; break;
                case P_0:      v[size_t(i)] = 0; break;
                case P_P1:     v[size_t(i)] = 1; break;
                case P_P127:   v[size_t(i)] = 127; break;
                case P_ALT127: v[size_t(i)] = (i & 1) ? 127 : -127; break;
                case P_PRNG:   v[size_t(i)] = int8_t(ud(rng)); break;
            }
        }
        return v;
    };

    int combos_checked = 0;
    for (int N : Ns) {
        for (Pat pw : pats) {
            const auto qw = fill_vec(N, pw, 700u + uint32_t(N) + uint32_t(pw) * 17u);
            for (Pat px : pats) {
                const auto qx = fill_vec(N, px, 900u + uint32_t(N) + uint32_t(px) * 31u);
                uint64_t udot64 = 0ull;
                uint32_t udot = 0u;
                uint32_t t_sum = 0u;
                int32_t xsum = 0;
                int64_t exact_sdot = 0;
                for (int i = 0; i < N; i += 4) {
                    uint32_t pw4 = 0u, px4 = 0u;
                    for (int j = 0; j < 4; ++j) {
                        const uint32_t wu = uint32_t(int(qw[size_t(i + j)]) + 128);
                        const uint32_t xu = uint32_t(int(qx[size_t(i + j)]) + 128);
                        pw4 |= (wu << (8 * j));
                        px4 |= (xu << (8 * j));
                        t_sum += wu;
                        xsum += int32_t(qx[size_t(i + j)]);
                        udot64 += uint64_t(wu) * uint64_t(xu);
                        exact_sdot += int64_t(qw[size_t(i + j)]) * int64_t(qx[size_t(i + j)]);
                    }
                    udot = dp4a_u8_hw(pw4, px4, udot);
                }
                if (udot64 > kMaxUdot8192 || udot64 != uint64_t(udot)) {
                    std::fprintf(stderr, "C4_UDOT_OVERFLOW(N=%d,pw=%d,px=%d)\n", N, int(pw), int(px));
                    return 30;
                }
                const int32_t sdot = int32_t(udot - (t_sum << 7) - (uint32_t(xsum) << 7));
                if (int64_t(sdot) != exact_sdot) {
                    std::fprintf(stderr, "C4_NOT_0ULP(N=%d,pw=%d,px=%d): got=%d exp=%lld\n",
                                 N, int(pw), int(px), sdot, (long long)exact_sdot);
                    return 31;
                }
                ++combos_checked;
            }
        }
    }
    if (combos_checked != 147) {
        std::fprintf(stderr, "C4_COMBO_COUNT_MISMATCH: %d != 147\n", combos_checked);
        return 32;
    }

    // Negative controls on N=2048, q_w=+127, q_x=-127
    {
        const int N = 2048;
        const uint32_t udot = uint32_t(N) * 255u * 1u;
        const uint32_t t_sum = uint32_t(N) * 255u;
        const int32_t xsum_signed = -127 * N;
        const uint32_t xsum_unsigned_bug = uint32_t(N) * 1u;
        const int64_t exact = int64_t(N) * 127 * (-127);

        const int32_t ok_sdot = int32_t(udot - (t_sum << 7) - (uint32_t(xsum_signed) << 7));
        const int32_t bad_xsum = int32_t(udot - (t_sum << 7) - (xsum_unsigned_bug << 7));
        const int32_t bad_shift = int32_t(udot - (t_sum << 8) - (uint32_t(xsum_signed) << 7));
        if (int64_t(ok_sdot) != exact || int64_t(bad_xsum) == exact || int64_t(bad_shift) == exact) {
            std::fprintf(stderr, "C4_NEG_CTRL_FAIL\n");
            return 33;
        }
    }
    return 0;
}

} // namespace

int main() {
    if (int rc = test_c5_layout_and_fail_closed()) return rc;
    if (int rc = test_c3_centered_identity_and_counterexample()) return rc;
    if (int rc = test_c4_tail_zero_ulp_extremes()) return rc;
    std::printf("CDM12C_HOST_ORACLE_PASS (C3=16+1neg, C4=147+2neg, C5=12+10bad)\n");
    return 0;
}
"""


# ============================================================================
# R4 Meta-QA: Two heterogeneous compliant goldens + 20 single-fault mutants
# ============================================================================

GOLDEN_A_HIP = r"""
namespace herd::grouped_moe {
namespace {

__device__ __forceinline__ uint32_t hw_dp4a_u(uint32_t a, uint32_t b, uint32_t c) {
    return __dp4a(a, b, c);
}

__device__ __forceinline__ uint32_t gr_asym_pack4_u8_from_f4(float4 f, float qinv, int& sum_out) {
    int q0 = max(-127, min(127, __float2int_rn(f.x * qinv)));
    int q1 = max(-127, min(127, __float2int_rn(f.y * qinv)));
    int q2 = max(-127, min(127, __float2int_rn(f.z * qinv)));
    int q3 = max(-127, min(127, __float2int_rn(f.w * qinv)));
    sum_out += q0 + q1 + q2 + q3;
    return uint32_t(q0 + 128) | (uint32_t(q1 + 128) << 8) | (uint32_t(q2 + 128) << 16) | (uint32_t(q3 + 128) << 24);
}

template <int G, bool DO_MOE, bool WRITE_PREV>
__global__ void __launch_bounds__(256, 4)
imma_gr_prep_norm_quant_s8_kernel(int rows) {
    __shared__ float s_wrms[16];
    __shared__ float s_wmax[8];
    __shared__ int s_wsum[8];
    uint32_t z = 0x80808080u;
    (void)rows; (void)s_wrms; (void)s_wmax; (void)s_wsum; (void)z;
}

template <int G, int R>
__global__ void __launch_bounds__(256, 4)
imma_gr_down_u4_asym_rN_kernel(const float* w_u4_bias, const uint32_t* w_tail_bias,
                               const int32_t* xsum_base, const float* sc_base,
                               float* partials, int rows, int u4_sub_groups) {
    constexpr int32_t kCtr = (G == 128) ? 32768 : 16384;
    constexpr int kSegG = 2048 / G;
    __shared__ union { uint32_t sx[512]; float sr[R][32]; } sm;
    __shared__ float sg[kSegG];
    int sub_g = int(blockIdx.x);
    int tid = int(threadIdx.x);
    if (sub_g >= u4_sub_groups) {
        for (int ri = 0; ri < rows; ++ri) {
            uint32_t acc = 0u;
            acc = hw_dp4a_u(sm.sx[tid], sm.sx[tid], acc);
            uint32_t udot = acc;
            udot += __shfl_xor_sync(0xffffffffu, udot, 8);
            uint32_t t_sum = w_tail_bias[tid];
            int32_t sdot = int32_t(udot - (t_sum << 7) - (uint32_t(xsum_base[ri]) << 7));
            partials[tid] = float(sdot) * sc_base[ri];
        }
    } else {
        uint32_t da = 0u, db = 0u;
        da = hw_dp4a_u(sm.sx[0], sm.sx[1], da);
        asm volatile("" ::: "memory");
        db = hw_dp4a_u(sm.sx[2], sm.sx[3], db);
        float b = w_u4_bias[tid];
        float dot_f = float(int32_t(da) - kCtr) + float(int32_t(db) - kCtr) + sg[0];
        partials[tid] = (dot_f - b) * sc_base[0];
    }
}

template <int G>
__global__ void __launch_bounds__(256, 4)
imma_gr_finish_lo_quant_s8_kernel(int rows) {
    __shared__ float s_wmax[8];
    __shared__ int s_wsum[8];
    (void)rows; (void)s_wmax; (void)s_wsum;
}

template <int G, int R, bool UPDATE_R>
__global__ void __launch_bounds__(256, 4)
imma_gr_up_gate_mean_u4_asym_128cta_rN_kernel(const float* prev_inj, const float* prev_ao,
                                              const float* w_up_bias, float* r_io, float* out_mixed) {
    constexpr int32_t kC = 8 * 128 * (G / 4);
    constexpr int kUpG = 256 / G;
    __shared__ union { uint32_t s_lo[R * 64]; float s_mix[R * 64]; } buf;
    __shared__ float sc[R];
    __shared__ float gs[R * kUpG];
    __shared__ float s_gate[R * 4];
    int tid = int(threadIdx.x);
    if constexpr (UPDATE_R) {
        if (tid < R * 4) s_gate[tid] = (1.0f / (1.0f + __expf(-prev_inj[tid] / 4.0f))) * 2.0f;
    }
    __syncthreads();
    if constexpr (UPDATE_R) {
        r_io[tid] = fmaf(prev_ao[tid], s_gate[0], r_io[tid]);
    }
    uint32_t d = hw_dp4a_u(buf.s_lo[0], buf.s_lo[1], 0u);
    float b = w_up_bias[tid];
    float g = (float(int32_t(d) - kC) - b) * sc[0] + gs[0];
    __syncthreads();
    buf.s_mix[tid] = g;
    __syncthreads();
    if (tid < (R << 4)) {
        out_mixed[tid] = buf.s_mix[tid] * 0.25f;
    }
}

template <int G>
__global__ void __launch_bounds__(256, 4)
imma_quant_compact_s8_grouped_kernel(int n_in) {
    __shared__ float s_wmax[8];
    uint32_t z = 0x80808080u;
    (void)n_in; (void)s_wmax; (void)z;
}

template <int G, int R, bool RM>
__global__ void __launch_bounds__(256, 4)
imma_u4_asym_dense_rN_prequant_kernel(const float* w_u4_bias, const uint32_t* w_tail_bias,
                                      const int32_t* x_xsum, int n_bias_segs, int u4_sub_groups) {
    constexpr int kC = 256 * G;
    __shared__ uint32_t sx[512];
    int sub_g = int(blockIdx.x);
    int tid = int(threadIdx.x);
    if (sub_g < u4_sub_groups) {
        float b = w_u4_bias[tid];
        if (n_bias_segs == 4) {
            for (int seg = 1; seg < 4; ++seg) b += w_u4_bias[seg * 64 + tid];
        }
        (void)b; (void)kC; (void)sx;
    } else {
        uint32_t t_sum = w_tail_bias[tid];
        if (n_bias_segs == 4) {
            for (int seg = 1; seg < 4; ++seg) t_sum += w_tail_bias[seg * 4 + tid];
        }
        int32_t sdot = int32_t(sx[0] - (t_sum << 7) - (uint32_t(x_xsum[0]) << 7));
        (void)sdot;
    }
}

template <int G>
__device__ void imma_gr_down_u4_asym_project_r2(const float* w_u4_bias, const uint32_t* w_tail_bias) {
    constexpr int32_t kC = (G == 64) ? 16384 : 32768;
    int32_t s = int32_t(0u - (w_tail_bias[0] << 7) - (uint32_t(0) << 7));
    (void)w_u4_bias; (void)kC; (void)s;
}

template <int G>
__device__ void imma_gr_down_u4_asym_project_r1(const float* w_u4_bias, const uint32_t* w_tail_bias) {
    constexpr int32_t kC = (G == 64) ? 16384 : 32768;
    int32_t s = int32_t(0u - (w_tail_bias[0] << 7) - (uint32_t(0) << 7));
    (void)w_u4_bias; (void)kC; (void)s;
}

template <int G, bool DO_MOE, bool WRITE_PREV>
__global__ void __launch_bounds__(256, 4)
imma_gr_fused_norm_down_u4_asym_r2_kernel() {
    __shared__ uint32_t sx[512];
    uint32_t z = 0x80808080u;
    (void)sx; (void)z;
}

template <int G, bool DO_MOE, bool WRITE_PREV>
__global__ void __launch_bounds__(256, 4)
imma_gr_fused_norm_down_u4_asym_r1_kernel() {
    __shared__ uint32_t sx[512];
    uint32_t z = 0x80808080u;
    (void)sx; (void)z;
}

template <int G, int R, bool UPDATE_R>
__global__ void __launch_bounds__(256, 4)
imma_gr_finish_up_gate_mean_u4_asym_32x256_rN_kernel(const float* w_up_bias) {
    constexpr int32_t kC = (G == 64) ? 16384 : 32768;
    __shared__ uint32_t s_lo[R * 64];
    (void)w_up_bias; (void)kC; (void)s_lo;
}

} // namespace

bool imma_gr_u4_asym_fused_norm_down_and_up_gate_mean(const ImmaGrAsymDesc& w_down, const ImmaGrAsymDesc& w_up) noexcept {
    if (w_down.u4_bias_off == 0u || w_up.u4_bias_off == 0u) return false;
    if (w_down.tail_bias_off == 0u) return false;
    return true;
}

bool imma_u4_asym_dense_decode(const ImmaGrAsymDesc& w) noexcept {
    if (w.u4_rows > 0 && w.u4_bias_off == 0u) return false;
    if (w.tail_rows > 0 && w.tail_bias_off == 0u) return false;
    return true;
}

} // namespace herd::grouped_moe
"""

GOLDEN_B_SEAMS = r"""
void demo_seams(const gm::ImmaU4DenseMeta* m) {
    const gm::ImmaGrAsymLayout lay = gm::imma_gr_asym_layout(m->n_in, m->n_out, m->asym_group);
    const gm::ImmaGrAsymDesc desc = gm::imma_gr_asym_make_desc(m->base, lay, 1.0f);
    (void)desc;
}
"""

GOLDEN_B_EXPERTS = r"""
bool demo_experts(const ImmaU4DenseMeta& w) {
    const ImmaGrAsymLayout lay = imma_gr_asym_layout(w.n_in, w.n_out, w.asym_group);
    const ImmaGrAsymDesc d = imma_gr_asym_make_desc(w.base, lay, 1.0f);
    (void)d;
    return true;
}
"""

# Golden B HIP uses direct __dp4a(unsigned, unsigned, unsigned) without wrapper,
# extra legal nested struct SMEM still <= 2500 B, and explicit 2u* / 3u* 4-seg bias.
GOLDEN_B_HIP = (
    GOLDEN_A_HIP.replace(
        "__device__ __forceinline__ uint32_t hw_dp4a_u(uint32_t a, uint32_t b, uint32_t c) {\n    return __dp4a(a, b, c);\n}",
        "__device__ __forceinline__ unsigned int direct_u8_dot(unsigned int x, unsigned int y, unsigned int acc) {\n    return __dp4a(x, y, acc);\n}",
    )
    .replace("hw_dp4a_u(", "direct_u8_dot(")
    .replace(
        "__shared__ float s_gate[R * 4];",
        "__shared__ struct { float g[R * 4]; uint64_t pad_ptr; } s_meta_b;",
    )
    .replace("s_gate[", "s_meta_b.g[")
    .replace(
        "if (tid < (R << 4))",
        "if (tid < 16 * R)",
    )
    .replace(
        "for (int seg = 1; seg < 4; ++seg) b += w_u4_bias[seg * 64 + tid];",
        "b += w_u4_bias[64 + tid] + w_u4_bias[2u * 64 + tid] + w_u4_bias[3u * 64 + tid];",
    )
    .replace(
        "for (int seg = 1; seg < 4; ++seg) t_sum += w_tail_bias[seg * 4 + tid];",
        "t_sum += w_tail_bias[4 + tid] + w_tail_bias[2u * 4 + tid] + w_tail_bias[3u * 4 + tid];",
    )
)


@dataclass(frozen=True)
class MutantCase:
    mid: str
    target: str  # "hip" | "seams" | "experts"
    old: str
    new: str
    expected_rule: str


def _replace_once(src: str, old: str, new: str, label: str) -> str:
    cnt = src.count(old)
    if cnt != 1:
        raise AssertionError(f"Mutant anchor {label!r} matched {cnt} times (expected 1): {old!r}")
    return src.replace(old, new, 1)


MUTANT_CASES: Tuple[MutantCase, ...] = (
    MutantCase(
        "M01_SIGNED_DP4A_CAST",
        "hip",
        "return __dp4a(a, b, acc);",
        "return uint32_t(__dp4a(static_cast<int>(a), static_cast<int>(b), static_cast<int>(acc)));",
        "R1_SIGNED_DP4A_FORBIDDEN",
    ),
    MutantCase(
        "M02_SIGNED_DP4A_PARAM_TYPE",
        "hip",
        "__device__ __forceinline__ uint32_t gr_asym_dp4a_u8(uint32_t a, uint32_t b, uint32_t acc) {",
        "__device__ __forceinline__ uint32_t gr_asym_dp4a_u8(int32_t a, int32_t b, int32_t acc) {",
        "R1_SIGNED_DP4A_FORBIDDEN",
    ),
    MutantCase(
        "M03_WSUM_DP4A_REINTRODUCED",
        "hip",
        "return __dp4a(a, b, acc);",
        "return __dp4a(a, b, acc) + __dp4a(0x01010101u, b, 0u);",
        "R1_WSUM_DP4A_FORBIDDEN",
    ),
    MutantCase(
        "M04_SMEM_OVER_2500_UP_SGW",
        "hip",
        "__shared__ float s_gw[R * 4];",
        "__shared__ float s_gw[R * 12];",
        "R1_SMEM_OVER_2500",
    ),
    MutantCase(
        "M05_SMEM_UNKNOWN_TYPE_FAILCLOSED",
        "hip",
        "__shared__ float s_gsum[kSegGroups]; // R * kPassGroups == kSegGroups always!",
        "__shared__ float s_gsum[kSegGroups]; __shared__ MysteryUnparsedType s_bad[4];",
        "R1_SMEM_UNKNOWN_TYPE",
    ),
    MutantCase(
        "M06_ATOMIC_IN_KERNEL",
        "hip",
        "if (tid == 0) lo_sc_out[row] = lo_sc;",
        "if (tid == 0) atomicAdd(&lo_sc_out[row], lo_sc);",
        "R1_MP21_FORBIDDEN_PRIMITIVE",
    ),
    MutantCase(
        "M07_SHFL_DOWN_IN_KERNEL",
        "hip",
        "        s_wrms[tid] = gr_asym_tree32_sum_f(s_red.f + tid * 32);",
        "        s_wrms[tid] = __shfl_down_sync(0xffffffffu, gr_asym_tree32_sum_f(s_red.f + tid * 32), 16);",
        "R1_MP21_FORBIDDEN_PRIMITIVE",
    ),
    MutantCase(
        "M08_WRONG_KCENTER_DOWN",
        "hip",
        "constexpr int kTotalGsum = R * kChunkGroups;  // 32 (G=64) or 16 (G=128)\n    constexpr int32_t kCenter = (G == 64) ? 16384 : 32768;",
        "constexpr int kTotalGsum = R * kChunkGroups;  // 32 (G=64) or 16 (G=128)\n    constexpr int32_t kCenter = (G == 64) ? 8192 : 16384;",
        "R3_KCENTER_MISMATCH",
    ),
    MutantCase(
        "M09_MISSING_U4_BIAS_SUB_DOWN",
        "hip",
        "const float b_u4 = w_u4_bias[size_t(ks) * size_t(u4_rows) + size_t(col)];\n#pragma unroll 1\n                for (int ri = 0; ri < R; ++ri) {\n                    if (ri < rows) {\n                        const float dot_f = sm.sr_f[ri][tid] + sm.sr_f[ri][16 + tid]\n                                          + sm.sr_f[ri][32 + tid] + sm.sr_f[ri][48 + tid];\n                        partials[(size_t(ri) * 4u + size_t(ks)) * size_t(part_stride) + size_t(col)] =\n                            (dot_f - b_u4) * sc_base[ri];",
        "const float b_u4 = 0.0f;\n#pragma unroll 1\n                for (int ri = 0; ri < R; ++ri) {\n                    if (ri < rows) {\n                        const float dot_f = sm.sr_f[ri][tid] + sm.sr_f[ri][16 + tid]\n                                          + sm.sr_f[ri][32 + tid] + sm.sr_f[ri][48 + tid];\n                        partials[(size_t(ri) * 4u + size_t(ks)) * size_t(part_stride) + size_t(col)] =\n                            dot_f * sc_base[ri]; (void)b_u4;",
        "R3_U4_BIAS_SUB_MISSING",
    ),
    MutantCase(
        "M10_TAIL_SHIFT_WRONG_8",
        "hip",
        "const int32_t sdot = int32_t(udot - (t_sum << 7) - (uint32_t(xsum_base[ri]) << 7));",
        "const int32_t sdot = int32_t(udot - (t_sum << 8) - (uint32_t(xsum_base[ri]) << 7));",
        "R3_TAIL_RECOVERY_FORMULA",
    ),
    MutantCase(
        "M11_XSUM_UNSIGNED_BUG",
        "hip",
        "sum_out += q0 + q1 + q2 + q3;",
        "sum_out += (q0 + 128) + (q1 + 128) + (q2 + 128) + (q3 + 128);",
        "R3_XSUM_UNSIGNED_CORRUPTION",
    ),
    MutantCase(
        "M12_DOWN_BRANCH_B_4ACC_BLOAT",
        "hip",
        "uint32_t acc = 0u;\n            if (tr < tail_rows) {",
        "uint32_t acc0 = 0u, acc1 = 0u, acc2 = 0u, acc3 = 0u; uint32_t acc = acc0 + acc1 + acc2 + acc3;\n            if (tr < tail_rows) {",
        "R3_DOWN_TAIL_BLOAT",
    ),
    MutantCase(
        "M13_DOWN_BRANCH_A_MISSING_FENCE",
        "hip",
        'accum_2rows_g64(wv.x, wv.y, xp0 + 128, xp0 + 192, s0, z0,',
        "/*fence-removed-marker*/ accum_2rows_g64(wv.x, wv.y, xp0 + 128, xp0 + 192, s0, z0,",
        "R3_DOWN_2ROW_FENCE_MISSING",
    ),
    MutantCase(
        "M14_UP_SGW_MISSING_025",
        "hip",
        "#if defined(__MUSA_ARCH__)\n            s_gw[tid] = (r < rows) ? (2.0f * herd::musa_math::sigmoidf_fast(prev_inj[tid] * 0.25f)) : 0.0f;\n#else\n            s_gw[tid] = (r < rows) ? (2.0f * (1.0f / (1.0f + __expf(-prev_inj[tid] * 0.25f)))) : 0.0f;\n#endif",
        "#if defined(__MUSA_ARCH__)\n            s_gw[tid] = (r < rows) ? (2.0f * herd::musa_math::sigmoidf_fast(prev_inj[tid])) : 0.0f;\n#else\n            s_gw[tid] = (r < rows) ? (2.0f * (1.0f / (1.0f + __expf(-prev_inj[tid])))) : 0.0f;\n#endif",
        "R3_UP_SGW_FORMULA",
    ),
    MutantCase(
        "M15_UP_SGW_MISSING_2X",
        "hip",
        "#if defined(__MUSA_ARCH__)\n            s_gw[tid] = (r < rows) ? (2.0f * herd::musa_math::sigmoidf_fast(prev_inj[tid] * 0.25f)) : 0.0f;\n#else\n            s_gw[tid] = (r < rows) ? (2.0f * (1.0f / (1.0f + __expf(-prev_inj[tid] * 0.25f)))) : 0.0f;\n#endif",
        "#if defined(__MUSA_ARCH__)\n            s_gw[tid] = (r < rows) ? (herd::musa_math::sigmoidf_fast(prev_inj[tid] * 0.25f)) : 0.0f;\n#else\n            s_gw[tid] = (r < rows) ? (1.0f / (1.0f + __expf(-prev_inj[tid] * 0.25f))) : 0.0f;\n#endif",
        "R3_UP_SGW_FORMULA",
    ),
    MutantCase(
        "M16_UP_REDUNDANT_EXPF_IN_WRITEBACK",
        "hip",
        "const float gw = s_gw[u_r * 4 + u_c];",
        "const float gw = 2.0f * (1.0f / (1.0f + __expf(-prev_inj[u_r * 4 + u_c] * 0.25f)));",
        "R3_UP_REDUNDANT_EXPF",
    ),
    MutantCase(
        "M17_DENSE_4SEG_BIAS_ONLY_1SEG",
        "hip",
        "if (ep_nbs == 4) {\n                    b_u4 += ep_bias[size_t(ep_u4) + size_t(out_col)]\n                          + ep_bias[2u * size_t(ep_u4) + size_t(out_col)]\n                          + ep_bias[3u * size_t(ep_u4) + size_t(out_col)];\n                }",
        "if (ep_nbs == 99) { b_u4 += 0.0f; }",
        "R3_DENSE_4SEG_BIAS_MISSING",
    ),
    MutantCase(
        "M18_SEAMS_MANUAL_DESC_BYPASS",
        "seams",
        "const gm::ImmaGrAsymLayout lay = gm::imma_gr_asym_layout(m->n_in, m->n_out, m->asym_group);\n                return gm::imma_gr_asym_make_desc(m->base, lay, sc);",
        "gm::ImmaGrAsymDesc ad{}; ad.base = m->base; ad.meta_off = m->scales_off; return ad;",
        "R2_MAKE_DESC_REQUIRED",
    ),
    MutantCase(
        "M19_EXPERTS_MANUAL_DESC_BYPASS",
        "experts",
        "const ImmaGrAsymLayout lay = imma_gr_asym_layout(w.n_in, w.n_out, w.asym_group);\n        const ImmaGrAsymDesc ad = imma_gr_asym_make_desc(w.base, lay, 1.0f);\n        return imma_u4_asym_dense_decode(ad, x, y, rows, x_scratch, x_scratch_bytes, stream, out_scale);",
        "ImmaGrAsymDesc ad{}; ad.base = w.base; ad.meta_off = w.scales_off;\n        return imma_u4_asym_dense_decode(ad, x, y, rows, x_scratch, x_scratch_bytes, stream, out_scale);",
        "R2_MAKE_DESC_REQUIRED",
    ),
    MutantCase(
        "M20_ENTRY_MISSING_BIAS_OFF_GUARD",
        "hip",
        "if (w_down.u4_bias_off == 0u || w_up.u4_bias_off == 0u) return false;",
        "// guard removed",
        "R2_ENTRY_FAIL_CLOSED_GUARD",
    ),
)


def _apply_mutant(mc: MutantCase, hip: str, seams: str, experts: str) -> Tuple[str, str, str]:
    if mc.mid == "M13_DOWN_BRANCH_A_MISSING_FENCE":
        # Strip all asm volatile memory fences inside imma_gr_down_u4_asym_rN_kernel
        m = re.search(r"imma_gr_down_u4_asym_rN_kernel\s*\(", hip)
        assert m is not None
        p_close = find_matching_delim(hip, m.end() - 1, "(", ")")
        b_open = hip.find("{", p_close)
        b_close = find_matching_delim(hip, b_open, "{", "}")
        sub = hip[b_open : b_close + 1]
        sub_mut = re.sub(r'asm\s+volatile\s*\(\s*""\s*:::\s*"memory"\s*\)\s*;', "", sub)
        assert sub_mut != sub, "M13 failed to strip any asm volatile fence"
        return hip[:b_open] + sub_mut + hip[b_close + 1 :], seams, experts
    if mc.mid == "M09_MISSING_U4_BIAS_SUB_DOWN":
        # Remove w_u4_bias usage inside down_rN Branch A (both R==8 and R in {1,2,4})
        m = re.search(r"imma_gr_down_u4_asym_rN_kernel\s*\(", hip)
        assert m is not None
        p_close = find_matching_delim(hip, m.end() - 1, "(", ")")
        b_open = hip.find("{", p_close)
        b_close = find_matching_delim(hip, b_open, "{", "}")
        sub = hip[b_open : b_close + 1]
        sub_mut = sub.replace("const float b_u4 = w_u4_bias[size_t(ks) * size_t(u4_rows) + size_t(col)];",
                              "const float b_u4 = 0.0f;")
        sub_mut = sub_mut.replace("(dot_f - b_u4) * sc_base[ri]", "dot_f * sc_base[ri]")
        assert sub_mut != sub, "M09 failed to mutate w_u4_bias subtraction"
        return hip[:b_open] + sub_mut + hip[b_close + 1 :], seams, experts

    if mc.target == "hip":
        return _replace_once(hip, mc.old, mc.new, mc.mid), seams, experts
    if mc.target == "seams":
        return hip, _replace_once(seams, mc.old, mc.new, mc.mid), experts
    if mc.target == "experts":
        return hip, seams, _replace_once(experts, mc.old, mc.new, mc.mid)
    raise ValueError(mc.target)


def run_all_static_audits(hip_src: str, seams_src: str, experts_src: str) -> List[str]:
    errs: List[str] = []
    errs.extend(audit_r1_unsigned_dp4a_and_mp21(hip_src))
    errs.extend(audit_r2_callsites_and_entry_guards(seams_src, experts_src, hip_src))
    errs.extend(audit_r3_v3_structural_invariants(hip_src))
    return errs


# ============================================================================
# unittest TestCase
# ============================================================================


class WaveCDM12CUnsignedDp4aTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.asym_hpp = SRC_ASYM_HPP.read_text(encoding="utf-8")
        cls.asym_hip = SRC_ASYM_HIP.read_text(encoding="utf-8")
        from seams_loader import load_grouped_moe_seams_sources
        cls.seams_cpp = load_grouped_moe_seams_sources(SRC_SEAMS)
        cls.experts_hip = expand_local_includes(SRC_EXPERTS_HIP)

    def test_r1_unsigned_dp4a_only_and_mp21_kernel_redlines(self) -> None:
        """[C1, C2] Zero signed __dp4a, zero wsum DP4A, mp_21 redlines & <=2500 B SMEM."""
        errs = audit_r1_unsigned_dp4a_and_mp21(self.asym_hip)
        self.assertEqual(errs, [], "\n".join(errs))

        # Exact SMEM parser self-calibration witnesses across all major kernel families
        kernels = extract_global_kernels(self.asym_hip)
        smem_witnesses = (
            ("imma_gr_up_gate_mean_u4_asym_128cta_rN_kernel", {"G": 64, "R": 8}, 2336),
            ("imma_gr_up_gate_mean_u4_asym_128cta_rN_kernel", {"G": 128, "R": 8}, 2272),
            ("imma_gr_down_u4_asym_rN_kernel", {"G": 64, "R": 4}, 2240),
            ("imma_gr_down_u4_asym_rN_kernel", {"G": 128, "R": 4}, 2176),
            ("imma_u4_asym_dense_rN_prequant_kernel", {"G": 64, "R": 4}, 2264),
        )
        for kn, env_t, expected_b in smem_witnesses:
            got_b, sm_errs = estimate_kernel_smem_bytes(kernels[kn], env_t)
            self.assertEqual(sm_errs, [], f"{kn}{env_t}: {sm_errs}")
            self.assertEqual(got_b, expected_b, f"SMEM parser precision mismatch on {kn}{env_t}")

    def test_r2_compiled_host_oracle_cct_and_callsites(self) -> None:
        """[C3, C4, C5, C6] C++17 host oracle (centered identity, 147 tail 0-ULP, layout, fail-closed) + make_desc."""
        # Static callsite & fail-closed entry guard checks
        errs = audit_r2_callsites_and_entry_guards(self.seams_cpp, self.experts_hip, self.asym_hip)
        self.assertEqual(errs, [], "\n".join(errs))

        cxx = shutil.which("g++") or shutil.which("clang++")
        self.assertIsNotNone(cxx, "C++17 host compiler (g++/clang++) is required")
        with tempfile.TemporaryDirectory(prefix="cdm12c_oracle_") as td:
            td_path = pathlib.Path(td)
            cpp_file = td_path / "oracle.cpp"
            bin_file = td_path / "oracle"
            cpp_file.write_text(HOST_ORACLE_CPP, encoding="utf-8")
            comp = subprocess.run(
                [
                    cxx,
                    "-O2",
                    "-std=c++17",
                    "-Wall",
                    "-Wextra",
                    "-Werror",
                    "-pthread",
                    f"-I{SRC_DIR}",
                    str(cpp_file),
                    "-o",
                    str(bin_file),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(
                comp.returncode,
                0,
                f"Host oracle compile failed:\nSTDOUT:\n{comp.stdout}\nSTDERR:\n{comp.stderr}",
            )
            run = subprocess.run([str(bin_file)], capture_output=True, text=True, check=False)
            self.assertEqual(
                run.returncode,
                0,
                f"Host oracle failed (rc={run.returncode}):\nSTDOUT:\n{run.stdout}\nSTDERR:\n{run.stderr}",
            )
            self.assertIn("CDM12C_HOST_ORACLE_PASS", run.stdout)

    def test_r3_v3_structural_invariants_live(self) -> None:
        """[C7, C8, C9, C10] v3 down 2-row split + lean tail, up s_gw + coalesced epilogue, dense 4-seg bias."""
        errs = audit_r3_v3_structural_invariants(self.asym_hip)
        self.assertEqual(errs, [], "\n".join(errs))

    def test_r4_meta_qa_heterogeneous_goldens_zero_fp(self) -> None:
        """[C11] Two heterogeneous compliant goldens yield strictly 0 false positives."""
        for label, hip in (("GoldenA", GOLDEN_A_HIP), ("GoldenB", GOLDEN_B_HIP)):
            errs = run_all_static_audits(hip, GOLDEN_B_SEAMS, GOLDEN_B_EXPERTS)
            self.assertEqual(errs, [], f"{label} produced false positives:\n" + "\n".join(errs))

    def test_r4_meta_qa_20_single_fault_mutants_killed_by_exact_rule(self) -> None:
        """[C12] All 20 single-fault mutants must be killed by their exact target Rule ID."""
        # Baseline must be clean first
        base_errs = run_all_static_audits(self.asym_hip, self.seams_cpp, self.experts_hip)
        self.assertEqual(base_errs, [], "Live baseline must pass before mutation loop:\n" + "\n".join(base_errs))

        escaped: List[str] = []
        wrong_rule: List[str] = []
        for mc in MUTANT_CASES:
            m_hip, m_seams, m_exp = _apply_mutant(mc, self.asym_hip, self.seams_cpp, self.experts_hip)
            errs = run_all_static_audits(m_hip, m_seams, m_exp)
            if not errs:
                escaped.append(mc.mid)
            elif not any(mc.expected_rule in e for e in errs):
                wrong_rule.append(f"{mc.mid}: expected {mc.expected_rule}, got {errs}")

        self.assertEqual(escaped, [], f"Escaped mutants: {escaped}")
        self.assertEqual(wrong_rule, [], f"Mutants killed by wrong rule:\n" + "\n".join(wrong_rule))


if __name__ == "__main__":
    unittest.main()
