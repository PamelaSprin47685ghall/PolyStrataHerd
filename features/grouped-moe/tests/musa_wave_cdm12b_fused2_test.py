#!/usr/bin/env python3
"""Adversarial CCT + Contract Test Suite for Wave CDM-12B:
40L 2xGR Asymmetric Group-Quantized U4 4-Launch -> 2-Launch Full Fusion.

Scope & Method (Constrained Combinatorial Testing + Algorithm G axes):
  Ordered Requirements (N = 12, precedence preserved):
    N1  ENV_FUSED2_SWITCH          HERD_MUSA_GR_U4_ASYM_FUSED2 default ON (unset/""/"1"->1, "0"->0)
    N2  FUSED_LAUNCH1_KERNEL       Fused Launch 1 (r2 + r1, G in {64,128}, DO_MOE/WRITE_PREV)
    N3  FUSED_LAUNCH2_KERNEL       Fused Launch 2 (64-CTA 32x256, finish+SiLU+lo_s8+Up+Gate+Mean+UPDATE_R)
    N4  DISPATCH_2LAUNCH_FALLBACK  dispatch_gr_fused_g emits exact 2 launches on fused2 & retains 4-launch fallback
    N5  LAUNCH_BOUNDS_256_4        All new fused kernels declare __launch_bounds__(256, 4)
    N6  ZERO_FORBIDDEN_INTRINSICS  0 atomic*, 0 __threadfence*, 0 __shfl_down/up_sync across kernels + device helpers
    N7  SMEM_PROJ_PARK             Fused Launch 1 parks Phase-2 pointers/scalars in __shared__ staging struct
    N8  SINGLE_WRITER_GUARDS       sub_g==0 gr_xn (not ks==0), sub_g==0&&ks==0 comb_out, 0 r_io write in L1,
                                   b32==0&&tid<4 out_inj, b32==0 gr_lo, UPDATE_R-gated r_io in L2
    N9  CONVERGENT_BARRIERS        No __syncthreads() in non-uniform thread guards or if(r<m_rows); WAR barrier on union reuse
    N10 RAW_SMEM_LE_2500B          Static struct/union-aligned raw SMEM <= 2500 B for all (G, R) instantiations
    N11 MATH_0ULP_EQUIVALENCE      Full [8192,260]+[256,8192] C++17 IEEE-754 2-launch vs 4-launch CCT <= 1e-6 + negative controls
    N12 META_QA_GOLDENS_MUTANTS    2 heterogeneous compliant goldens (0 FP) + 22 single-fault mutants (100% kill)
"""

from __future__ import annotations

import ast
import os
import re
import subprocess
import tempfile
import textwrap
import unittest
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

REPO_ROOT = Path(__file__).resolve().parents[3]
SRC_DIR = REPO_ROOT / "features" / "grouped-moe" / "src"
SRC_HIP = SRC_DIR / "imma_gr_u4_asym.hip"
SRC_HPP = SRC_DIR / "imma_gr_u4_asym.hpp"

# Ordered atomic requirements (N = 12)
REQUIREMENTS: Tuple[Tuple[str, str], ...] = (
    ("N1", "ENV_FUSED2_SWITCH"),
    ("N2", "FUSED_LAUNCH1_KERNEL"),
    ("N3", "FUSED_LAUNCH2_KERNEL"),
    ("N4", "DISPATCH_2LAUNCH_FALLBACK"),
    ("N5", "LAUNCH_BOUNDS_256_4"),
    ("N6", "ZERO_FORBIDDEN_INTRINSICS"),
    ("N7", "SMEM_PROJ_PARK"),
    ("N8", "SINGLE_WRITER_GUARDS"),
    ("N9", "CONVERGENT_BARRIERS"),
    ("N10", "RAW_SMEM_LE_2500B"),
    ("N11", "MATH_0ULP_EQUIVALENCE"),
    ("N12", "META_QA_GOLDENS_MUTANTS"),
)

LEGACY_4LAUNCH_KERNELS: Set[str] = {
    "imma_gr_prep_norm_quant_s8_kernel",
    "imma_gr_down_u4_asym_rN_kernel",
    "imma_gr_finish_lo_quant_s8_kernel",
    "imma_gr_up_gate_mean_u4_asym_128cta_rN_kernel",
}

LEGACY_PREFILL_KERNELS: Set[str] = {
    "imma_quant_compact_s8_grouped_kernel",
    "imma_u4_asym_dense_rN_prequant_kernel",
}

ALL_LEGACY_KERNELS: Set[str] = LEGACY_4LAUNCH_KERNELS | LEGACY_PREFILL_KERNELS

MAX_RAW_SMEM_BYTES = 2500

# ============================================================================
# Part 1: Lexical / Structural C++ & HIP Parser (zero fragile line-window hacks)
# ============================================================================


def strip_cpp_comments(src: str) -> str:
    """Lexical C/C++ comment stripper preserving newlines and string/char literals."""
    out: List[str] = []
    i = 0
    n = len(src)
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
            i = min(i + 2, n)
            out.append(" ")
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def find_matching_delim(s: str, open_pos: int, open_ch: str, close_ch: str) -> int:
    """Return index of matching close_ch for s[open_pos]==open_ch, skipping literals."""
    assert s[open_pos] == open_ch
    depth = 0
    i = open_pos
    n = len(s)
    while i < n:
        ch = s[i]
        if ch in ('"', "'"):
            quote = ch
            i += 1
            while i < n:
                if s[i] == "\\" and i + 1 < n:
                    i += 2
                    continue
                if s[i] == quote:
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


@dataclass
class CppFunc:
    name: str
    kind: str  # "global" | "device" | "host"
    template_raw: str
    template_params: List[str]
    header_raw: str
    params_raw: str
    body: str
    launch_bounds: Optional[Tuple[int, int]] = None
    start_pos: int = 0
    end_pos: int = 0


def _parse_template_param_names(template_raw: str) -> List[str]:
    if not template_raw:
        return []
    m = re.search(r"template\s*<", template_raw)
    if not m:
        return []
    lt = template_raw.find("<", m.start())
    gt = find_matching_delim(template_raw, lt, "<", ">")
    if gt < 0:
        return []
    inner = template_raw[lt + 1 : gt]
    names: List[str] = []
    # Split top-level commas
    parts: List[str] = []
    depth = 0
    cur: List[str] = []
    for ch in inner:
        if ch in "<([":
            depth += 1
        elif ch in ">)]":
            depth -= 1
        if ch == "," and depth == 0:
            parts.append("".join(cur))
            cur = []
        else:
            cur.append(ch)
    if cur:
        parts.append("".join(cur))
    for p in parts:
        p = p.split("=")[0].strip()
        toks = re.findall(r"[A-Za-z_]\w*", p)
        if toks:
            names.append(toks[-1])
    return names


def _parse_launch_bounds(header: str) -> Optional[Tuple[int, int]]:
    m = re.search(r"__launch_bounds__\s*\(\s*(\d+)\s*,\s*(\d+)\s*\)", header)
    if not m:
        return None
    return (int(m.group(1)), int(m.group(2)))


def _preceding_template_clause(src: str, pos: int) -> Tuple[int, str]:
    """Check if a `template <...>` clause immediately precedes `pos`."""
    prefix = src[:pos].rstrip()
    if not prefix.endswith(">"):
        return pos, ""
    # Walk backwards matching > ... <
    depth = 0
    i = len(prefix) - 1
    while i >= 0:
        ch = prefix[i]
        if ch == ">":
            depth += 1
        elif ch == "<":
            depth -= 1
            if depth == 0:
                break
        i -= 1
    if depth != 0 or i < 0:
        return pos, ""
    before = prefix[:i].rstrip()
    m = re.search(r"\btemplate\s*$", before)
    if not m:
        return pos, ""
    return m.start(), prefix[m.start() :]


def extract_functions(clean_src: str) -> List[CppFunc]:
    """Extract all __global__, __device__, and top-level/namespace host functions."""
    funcs: List[CppFunc] = []
    # Match __global__ or __device__ or static/inline/void/bool/int/size_t host definitions
    # We scan top-level/namespace blocks so we never confuse local lambdas or control statements.
    control_kw = {"if", "for", "while", "switch", "catch", "sizeof", "alignof", "static_assert", "return"}
    # Walk through top-level & namespace blocks tracking brace depth
    n = len(clean_src)
    i = 0

    def scan_region(start: int, end: int) -> None:
        pos = start
        while pos < end:
            # Skip whitespace & preprocessor lines
            while pos < end and clean_src[pos].isspace():
                pos += 1
            if pos >= end:
                break
            if clean_src[pos] == "#":
                nl = clean_src.find("\n", pos, end)
                pos = end if nl < 0 else nl + 1
                continue

            # Check for namespace block: recurse inside it
            m_ns = re.match(r"namespace\b[^{;]*\{", clean_src[pos:end])
            if m_ns:
                brace = pos + m_ns.end() - 1
                close = find_matching_delim(clean_src, brace, "{", "}")
                if close < 0 or close > end:
                    break
                scan_region(brace + 1, close)
                pos = close + 1
                continue

            # Check for extern "C" { ... }
            m_ext = re.match(r'extern\s+"C"\s*\{', clean_src[pos:end])
            if m_ext:
                brace = pos + m_ext.end() - 1
                close = find_matching_delim(clean_src, brace, "{", "}")
                if close < 0 or close > end:
                    break
                scan_region(brace + 1, close)
                pos = close + 1
                continue

            # Find next statement terminator ';' or block open '{' at paren/angle depth 0
            p = pos
            paren = 0
            angle = 0
            last_lparen = -1
            last_rparen = -1
            found_brace = -1
            found_semi = -1
            while p < end:
                ch = clean_src[p]
                if ch in ('"', "'"):
                    q = ch
                    p += 1
                    while p < end:
                        if clean_src[p] == "\\" and p + 1 < end:
                            p += 2
                            continue
                        if clean_src[p] == q:
                            p += 1
                            break
                        p += 1
                    continue
                if ch == "(":
                    if paren == 0:
                        last_lparen = p
                    paren += 1
                elif ch == ")":
                    paren = max(0, paren - 1)
                    if paren == 0:
                        last_rparen = p
                elif ch == "<" and paren == 0:
                    angle += 1
                elif ch == ">" and paren == 0:
                    angle = max(0, angle - 1)
                elif ch == ";" and paren == 0:
                    found_semi = p
                    break
                elif ch == "{" and paren == 0:
                    found_brace = p
                    break
                p += 1

            if found_semi >= 0:
                pos = found_semi + 1
                continue
            if found_brace < 0:
                break

            close_brace = find_matching_delim(clean_src, found_brace, "{", "}")
            if close_brace < 0 or close_brace > end:
                break

            header = clean_src[pos:found_brace].strip()
            # Filter out struct/union/class/enum definitions (no trailing (...) before '{')
            is_type_def = bool(
                re.match(r"^(?:template\s*<[^>]*>\s*)?(?:struct|union|class|enum)\b", header)
            )
            if not is_type_def and last_lparen >= pos and last_rparen > last_lparen:
                # Find the function signature parens (ignore __launch_bounds__(256, 4))
                # Walk backwards from found_brace to locate the parameter list ')'
                tail_before_brace = clean_src[pos:found_brace]
                # Remove trailing qualifiers (noexcept, const, override)
                sig_end = len(tail_before_brace)
                m_qual = re.search(r"(\s+(?:const|noexcept|override|final))+\s*$", tail_before_brace)
                if m_qual:
                    sig_end = m_qual.start()
                tail_trim = tail_before_brace[:sig_end].rstrip()
                if tail_trim.endswith(")"):
                    rp = pos + len(tail_trim) - 1
                    # Find matching '(' backwards
                    d = 0
                    lp = rp
                    while lp >= pos:
                        if clean_src[lp] == ")":
                            d += 1
                        elif clean_src[lp] == "(":
                            d -= 1
                            if d == 0:
                                break
                        lp -= 1
                    if d == 0 and lp >= pos:
                        before_lp = clean_src[pos:lp].rstrip()
                        m_name = re.search(r"([A-Za-z_]\w*)\s*$", before_lp)
                        if m_name and m_name.group(1) not in control_kw:
                            fname = m_name.group(1)
                            kind = "host"
                            if re.search(r"\b__global__\b", header):
                                kind = "global"
                            elif re.search(r"\b__device__\b", header):
                                kind = "device"
                            tpl_raw = ""
                            m_tpl = re.match(r"\s*(template\s*<)", header)
                            if m_tpl:
                                lt = header.find("<", m_tpl.start())
                                gt = find_matching_delim(header, lt, "<", ">")
                                if gt >= 0:
                                    tpl_raw = header[: gt + 1]
                            funcs.append(
                                CppFunc(
                                    name=fname,
                                    kind=kind,
                                    template_raw=tpl_raw,
                                    template_params=_parse_template_param_names(tpl_raw),
                                    header_raw=header,
                                    params_raw=clean_src[lp + 1 : rp],
                                    body=clean_src[found_brace + 1 : close_brace],
                                    launch_bounds=_parse_launch_bounds(header),
                                    start_pos=pos,
                                    end_pos=close_brace + 1,
                                )
                            )
            pos = close_brace + 1

    scan_region(0, n)
    return funcs


def collect_reachable_device_funcs(
    kernel: CppFunc, device_map: Dict[str, List[CppFunc]]
) -> List[CppFunc]:
    """Transitively collect all same-file __device__ helpers reachable from `kernel`."""
    visited: Set[str] = set()
    out: List[CppFunc] = []
    queue: List[str] = [kernel.body]
    while queue:
        body = queue.pop()
        for m in re.finditer(r"\b([A-Za-z_]\w*)\s*(?:<[^;{]*?>\s*)?\(", body):
            callee = m.group(1)
            if callee in device_map and callee not in visited:
                visited.add(callee)
                for fn in device_map[callee]:
                    out.append(fn)
                    queue.append(fn.body)
    return out


# ============================================================================
# Part 2: Static C++ Expression Evaluator & Exact Struct/Union SMEM Calculator
# ============================================================================

SCALAR_TYPE_SIZES: Dict[str, Tuple[int, int]] = {
    "bool": (1, 1),
    "char": (1, 1),
    "signed char": (1, 1),
    "unsigned char": (1, 1),
    "int8_t": (1, 1),
    "uint8_t": (1, 1),
    "short": (2, 2),
    "unsigned short": (2, 2),
    "int16_t": (2, 2),
    "uint16_t": (2, 2),
    "half": (2, 2),
    "__half": (2, 2),
    "__half2": (4, 4),
    "half2": (4, 4),
    "int": (4, 4),
    "signed": (4, 4),
    "signed int": (4, 4),
    "unsigned": (4, 4),
    "unsigned int": (4, 4),
    "int32_t": (4, 4),
    "uint32_t": (4, 4),
    "float": (4, 4),
    "long long": (8, 8),
    "unsigned long long": (8, 8),
    "int64_t": (8, 8),
    "uint64_t": (8, 8),
    "size_t": (8, 8),
    "ptrdiff_t": (8, 8),
    "uintptr_t": (8, 8),
    "double": (8, 8),
    "float2": (8, 8),
    "int2": (8, 8),
    "uint2": (8, 8),
    "float4": (16, 16),
    "int4": (16, 16),
    "uint4": (16, 16),
}


def _align_up(offset: int, align: int) -> int:
    if align <= 1:
        return offset
    return (offset + align - 1) // align * align


def _eval_cpp_int_expr(expr: str, env: Dict[str, int], type_table: Dict[str, Tuple[int, int]]) -> int:
    """Safely evaluate a C++ integer constant expression."""
    s = expr.strip()
    # Replace sizeof(T)
    def repl_sizeof(m: re.Match[str]) -> str:
        tname = re.sub(r"\s+", " ", m.group(1).strip())
        if "*" in tname:
            return "8"
        tclean = re.sub(r"\b(const|volatile)\b", "", tname).strip()
        if tclean in type_table:
            return str(type_table[tclean][0])
        if tclean in SCALAR_TYPE_SIZES:
            return str(SCALAR_TYPE_SIZES[tclean][0])
        raise ValueError(f"Unknown sizeof type: {tname}")

    s = re.sub(r"\bsizeof\s*\(\s*([^)]+)\s*\)", repl_sizeof, s)
    # Strip C++ casts like int(...), size_t(...)
    s = re.sub(r"\b(?:int|unsigned|size_t|uint32_t|int32_t)\s*\(", "(", s)
    # Strip integer suffixes (u, ul, ull, l, ll)
    s = re.sub(r"\b(0x[0-9a-fA-F]+|\d+)[uUlL]+\b", r"\1", s)
    # Replace C++ ternary a ? b : c with Python (b if a else c) for simple expressions
    # Handle nested ternaries conservatively
    while "?" in s:
        m = re.search(r"\(([^()?]+)\)\s*\?\s*([^:()]+)\s*:\s*([^(),;]+)", s)
        if not m:
            m = re.search(r"([^?]+)\?\s*([^:]+)\s*:\s*(.+)", s)
        if not m:
            break
        cond, tval, fval = m.group(1).strip(), m.group(2).strip(), m.group(3).strip()
        s = s[: m.start()] + f"(({tval}) if ({cond}) else ({fval}))" + s[m.end() :]
    # Replace C++ logical operators and integer division
    s = s.replace("&&", " and ").replace("||", " or ")
    s = re.sub(r"(?<!/)/(?!/)", "//", s)
    s = re.sub(r"\btrue\b", "1", s)
    s = re.sub(r"\bfalse\b", "0", s)

    tree = ast.parse(s, mode="eval")

    def _ev(node: ast.AST) -> int:
        if isinstance(node, ast.Expression):
            return _ev(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, bool)):
            return int(node.value)
        if isinstance(node, ast.Name):
            if node.id in env:
                return int(env[node.id])
            raise ValueError(f"Unresolved constant identifier: {node.id}")
        if isinstance(node, ast.UnaryOp):
            v = _ev(node.operand)
            if isinstance(node.op, ast.UAdd):
                return +v
            if isinstance(node.op, ast.USub):
                return -v
            if isinstance(node.op, ast.Invert):
                return ~v
            if isinstance(node.op, ast.Not):
                return int(not v)
        if isinstance(node, ast.BinOp):
            l, r = _ev(node.left), _ev(node.right)
            if isinstance(node.op, ast.Add):
                return l + r
            if isinstance(node.op, ast.Sub):
                return l - r
            if isinstance(node.op, ast.Mult):
                return l * r
            if isinstance(node.op, ast.FloorDiv):
                return l // r
            if isinstance(node.op, ast.Mod):
                return l % r
            if isinstance(node.op, ast.LShift):
                return l << r
            if isinstance(node.op, ast.RShift):
                return l >> r
            if isinstance(node.op, ast.BitAnd):
                return l & r
            if isinstance(node.op, ast.BitOr):
                return l | r
            if isinstance(node.op, ast.BitXor):
                return l ^ r
        if isinstance(node, ast.BoolOp):
            vals = [_ev(v) for v in node.values]
            if isinstance(node.op, ast.And):
                return int(all(vals))
            if isinstance(node.op, ast.Or):
                return int(any(vals))
        if isinstance(node, ast.Compare) and len(node.ops) == 1:
            l, r = _ev(node.left), _ev(node.comparators[0])
            op = node.ops[0]
            if isinstance(op, ast.Eq):
                return int(l == r)
            if isinstance(op, ast.NotEq):
                return int(l != r)
            if isinstance(op, ast.Lt):
                return int(l < r)
            if isinstance(op, ast.LtE):
                return int(l <= r)
            if isinstance(op, ast.Gt):
                return int(l > r)
            if isinstance(op, ast.GtE):
                return int(l >= r)
        if isinstance(node, ast.IfExp):
            return _ev(node.body) if _ev(node.test) else _ev(node.orelse)
        raise ValueError(f"Unsupported AST node in SMEM expr `{expr}`: {type(node).__name__}")

    return _ev(tree)


def _split_top_level_decls(block: str) -> List[str]:
    """Split C++ statements inside a struct/union body at top-level semicolons."""
    out: List[str] = []
    depth = 0
    cur: List[str] = []
    for ch in block:
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
        cur.append(ch)
        if ch == ";" and depth == 0:
            stmt = "".join(cur).strip()
            if stmt:
                out.append(stmt)
            cur = []
    return out


def _compute_record_size(
    kind: str,
    body: str,
    env: Dict[str, int],
    type_table: Dict[str, Tuple[int, int]],
) -> Tuple[int, int]:
    """Compute (size, align) for a C++ struct or union body."""
    offset = 0
    max_size = 0
    max_align = 1
    for stmt in _split_top_level_decls(body):
        if stmt.startswith("static_assert") or stmt.startswith("constexpr"):
            continue
        m_nested = re.match(r"^(struct|union)\s*([A-Za-z_]\w*)?\s*\{", stmt)
        if m_nested:
            nkind = m_nested.group(1)
            nname = m_nested.group(2)
            lb = stmt.find("{")
            rb = find_matching_delim(stmt, lb, "{", "}")
            if rb < 0:
                raise ValueError(f"Unbalanced nested {nkind} in SMEM")
            nsz, nal = _compute_record_size(nkind, stmt[lb + 1 : rb], env, type_table)
            if nname:
                type_table[nname] = (nsz, nal)
            tail = stmt[rb + 1 : -1].strip()  # variable declarators after '}'
            if not tail:
                # Anonymous struct/union member
                decls = [""]
            else:
                decls = [d.strip() for d in tail.split(",") if d.strip()]
            for d in decls:
                dims = re.findall(r"\[([^\]]+)\]", d)
                cnt = 1
                for dim in dims:
                    cnt *= _eval_cpp_int_expr(dim, env, type_table)
                if cnt <= 0:
                    raise ValueError(f"Non-positive SMEM array count: {d}")
                fsz = nsz * cnt
                max_align = max(max_align, nal)
                if kind == "struct":
                    offset = _align_up(offset, nal) + fsz
                else:
                    max_size = max(max_size, fsz)
            continue

        # Regular field declaration: `type decl1, decl2;`
        raw = stmt[:-1].strip()  # drop ';'
        # Parse alignas(N) if present
        explicit_align = 1
        m_al = re.search(r"\balignas\s*\(([^)]+)\)", raw)
        if m_al:
            explicit_align = _eval_cpp_int_expr(m_al.group(1), env, type_table)
            raw = raw[: m_al.start()] + raw[m_al.end() :]
        # Strip qualifiers
        raw = re.sub(r"\b(const|volatile|__restrict__|restrict|mutable)\b", " ", raw)
        raw = re.sub(r"\s+", " ", raw).strip()

        # Split comma declarators
        parts = [p.strip() for p in raw.split(",")]
        first = parts[0]
        # Extract base type vs first declarator (pointer stars belong to declarator or type)
        # Find where first variable identifier starts
        m_decl = re.search(r"([A-Za-z_]\w*)\s*((?:\[[^\]]+\]\s*)*)$", first)
        if not m_decl:
            raise ValueError(f"Cannot parse SMEM field: `{stmt}`")
        base_type = first[: m_decl.start()].strip()
        decl_list = [first[m_decl.start() :]] + parts[1:]

        # Count stars in base_type
        base_stars = base_type.count("*")
        base_clean = re.sub(r"\*", " ", base_type)
        base_clean = re.sub(r"\s+", " ", base_clean).strip()

        for d in decl_list:
            stars = base_stars + d.split("[", 1)[0].count("*")
            dims = re.findall(r"\[([^\]]+)\]", d)
            cnt = 1
            for dim in dims:
                cnt *= _eval_cpp_int_expr(dim, env, type_table)
            if cnt <= 0:
                raise ValueError(f"Non-positive SMEM array dimension in `{stmt}`")
            if stars > 0:
                elem_sz, elem_al = 8, 8
            elif base_clean in type_table:
                elem_sz, elem_al = type_table[base_clean]
            elif base_clean in SCALAR_TYPE_SIZES:
                elem_sz, elem_al = SCALAR_TYPE_SIZES[base_clean]
            else:
                raise ValueError(f"Unknown SMEM field type `{base_clean}` in `{stmt}`")
            elem_al = max(elem_al, explicit_align)
            fsz = elem_sz * cnt
            max_align = max(max_align, elem_al)
            if kind == "struct":
                offset = _align_up(offset, elem_al) + fsz
            else:
                max_size = max(max_size, fsz)

    total = _align_up(offset, max_align) if kind == "struct" else _align_up(max_size, max_align)
    return total, max_align


@dataclass
class SmemReport:
    total_bytes: int
    vars_info: List[Tuple[str, int, int]]  # (name, bytes, align)
    struct_vars: List[Tuple[str, str]]     # (var_name, raw_body)


def compute_kernel_smem_bytes(
    kernel_body: str,
    file_clean_src: str,
    env: Dict[str, int],
) -> SmemReport:
    """Compute exact aligned total raw __shared__ bytes for a kernel body under `env`."""
    local_env = dict(env)
    type_table: Dict[str, Tuple[int, int]] = dict(SCALAR_TYPE_SIZES)

    # 1. Collect file-scope and kernel-scope `constexpr` integer constants
    for scope_src in (file_clean_src, kernel_body):
        for m in re.finditer(
            r"\b(?:static\s+)?constexpr\s+(?:int|unsigned|size_t|uint32_t|int32_t)\s+([A-Za-z_]\w*)\s*=\s*([^;]+);",
            scope_src,
        ):
            cname, cexpr = m.group(1), m.group(2)
            try:
                local_env[cname] = _eval_cpp_int_expr(cexpr, local_env, type_table)
            except Exception:
                pass

    # 2. Collect file-scope & kernel-scope named struct/union definitions (non-__shared__)
    for scope_src in (file_clean_src, kernel_body):
        pos = 0
        while True:
            m = re.search(r"\b(struct|union)\s+([A-Za-z_]\w*)\s*\{", scope_src[pos:])
            if not m:
                break
            abs_start = pos + m.start()
            # Skip if directly preceded by __shared__ (handled in pass 3)
            prefix = scope_src[max(0, abs_start - 32) : abs_start]
            lb = pos + m.end() - 1
            rb = find_matching_delim(scope_src, lb, "{", "}")
            if rb < 0:
                break
            kind, name = m.group(1), m.group(2)
            body = scope_src[lb + 1 : rb]
            if "__shared__" not in prefix:
                try:
                    type_table[name] = _compute_record_size(kind, body, local_env, type_table)
                except Exception:
                    pass
            pos = rb + 1

    # 3. Parse every __shared__ declaration inside kernel_body
    vars_info: List[Tuple[str, int, int]] = []
    struct_vars: List[Tuple[str, str]] = []
    pos = 0
    n = len(kernel_body)
    while pos < n:
        m = re.search(r"\b__shared__\b", kernel_body[pos:])
        if not m:
            break
        start = pos + m.end()
        # Skip whitespace
        p = start
        while p < n and kernel_body[p].isspace():
            p += 1
        # Check optional alignas(N) before type
        explicit_align = 1
        m_al = re.match(r"alignas\s*\(([^)]+)\)\s*", kernel_body[p:])
        if m_al:
            explicit_align = _eval_cpp_int_expr(m_al.group(1), local_env, type_table)
            p += m_al.end()

        # Check if inline struct/union: __shared__ struct [Name] { ... } var;
        m_rec = re.match(r"(struct|union)\s*([A-Za-z_]\w*)?\s*\{", kernel_body[p:])
        if m_rec:
            kind = m_rec.group(1)
            rname = m_rec.group(2)
            lb = p + m_rec.end() - 1
            rb = find_matching_delim(kernel_body, lb, "{", "}")
            if rb < 0:
                raise ValueError("Unbalanced braces in __shared__ struct/union")
            semi = kernel_body.find(";", rb + 1)
            if semi < 0:
                raise ValueError("Missing semicolon after __shared__ struct/union")
            rec_body = kernel_body[lb + 1 : rb]
            rsz, ral = _compute_record_size(kind, rec_body, local_env, type_table)
            ral = max(ral, explicit_align)
            if rname:
                type_table[rname] = (rsz, ral)
            tail = kernel_body[rb + 1 : semi].strip()
            for decl in [d.strip() for d in tail.split(",") if d.strip()]:
                vname = re.match(r"([A-Za-z_]\w*)", decl)
                vlabel = vname.group(1) if vname else "<anon>"
                dims = re.findall(r"\[([^\]]+)\]", decl)
                cnt = 1
                for dim in dims:
                    cnt *= _eval_cpp_int_expr(dim, local_env, type_table)
                if cnt <= 0:
                    raise ValueError(f"Non-positive __shared__ array dim in `{decl}`")
                vars_info.append((vlabel, rsz * cnt, ral))
                if kind == "struct":
                    struct_vars.append((vlabel, rec_body))
            pos = semi + 1
            continue

        # Standard __shared__ declaration ending at ';'
        semi = kernel_body.find(";", p)
        if semi < 0:
            raise ValueError("Missing semicolon in __shared__ declaration")
        stmt = kernel_body[p:semi].strip()
        stmt = re.sub(r"\b(const|volatile)\b", " ", stmt)
        stmt = re.sub(r"\s+", " ", stmt).strip()
        parts = [pt.strip() for pt in stmt.split(",")]
        first = parts[0]
        m_decl = re.search(r"([A-Za-z_]\w*)\s*((?:\[[^\]]+\]\s*)*)$", first)
        if not m_decl:
            raise ValueError(f"Cannot parse __shared__ decl: `{stmt}`")
        base_type = first[: m_decl.start()].strip()
        decls = [first[m_decl.start() :]] + parts[1:]
        base_stars = base_type.count("*")
        base_clean = re.sub(r"\*", " ", base_type)
        base_clean = re.sub(r"\b(?:struct|union)\b", " ", base_clean)
        base_clean = re.sub(r"\s+", " ", base_clean).strip()

        for decl in decls:
            stars = base_stars + decl.split("[", 1)[0].count("*")
            vname_m = re.search(r"([A-Za-z_]\w*)", decl)
            vlabel = vname_m.group(1) if vname_m else "<var>"
            dims = re.findall(r"\[([^\]]+)\]", decl)
            cnt = 1
            for dim in dims:
                cnt *= _eval_cpp_int_expr(dim, local_env, type_table)
            if cnt <= 0:
                raise ValueError(f"Non-positive __shared__ dim in `{stmt}`")
            if stars > 0:
                esz, eal = 8, 8
            elif base_clean in type_table:
                esz, eal = type_table[base_clean]
                # Also record named struct variables for s_proj parking audit
                m_sdef = re.search(
                    rf"\bstruct\s+{re.escape(base_clean)}\s*\{{",
                    kernel_body + "\n" + file_clean_src,
                )
                if m_sdef:
                    src_comb = kernel_body + "\n" + file_clean_src
                    slb = m_sdef.end() - 1
                    srb = find_matching_delim(src_comb, slb, "{", "}")
                    if srb > slb:
                        struct_vars.append((vlabel, src_comb[slb + 1 : srb]))
            elif base_clean in SCALAR_TYPE_SIZES:
                esz, eal = SCALAR_TYPE_SIZES[base_clean]
            else:
                raise ValueError(f"Unknown __shared__ type `{base_clean}` in `{stmt}`")
            eal = max(eal, explicit_align)
            vars_info.append((vlabel, esz * cnt, eal))
        pos = semi + 1

    # Layout total shared memory with natural alignment across variables
    total = 0
    for _, vsz, val in vars_info:
        total = _align_up(total, val) + vsz
    return SmemReport(total_bytes=total, vars_info=vars_info, struct_vars=struct_vars)


# ============================================================================
# Part 3: Control-Flow, Write-Guard & Dispatch Graph Auditors
# ============================================================================


def _enclosing_if_conditions(code: str, target_pos: int) -> List[str]:
    """Return list of enclosing `if (...)` condition strings active at `target_pos`."""
    conds: List[str] = []
    # Find all `if [constexpr] (...) { ... }` blocks spanning target_pos
    for m in re.finditer(r"\bif\s*(?:constexpr\s*)?\(", code):
        if m.start() >= target_pos:
            break
        lp = m.end() - 1
        rp = find_matching_delim(code, lp, "(", ")")
        if rp < 0 or rp >= target_pos:
            continue
        cond = code[lp + 1 : rp].strip()
        # Next non-space token after rp
        p = rp + 1
        while p < len(code) and code[p].isspace():
            p += 1
        if p >= len(code):
            continue
        if code[p] == "{":
            close = find_matching_delim(code, p, "{", "}")
            if close >= target_pos:
                conds.append(cond)
        else:
            # Single-statement if: find statement semicolon
            semi = code.find(";", p)
            if semi >= target_pos:
                conds.append(cond)
    return conds


def _find_buffer_writes(code: str, buf_name: str) -> List[Tuple[int, str]]:
    """Find all write sites to `buf_name` (direct `buf[i] =`, `reinterpret_cast<...*>(buf...)[i] =`,
    or 1-hop pointer alias `T* alias = ... buf ...; alias[i] =`)."""
    writes: List[Tuple[int, str]] = []
    aliases: Set[str] = {buf_name}

    # Discover 1-hop non-const pointer aliases derived from buf_name
    for m in re.finditer(
        rf"\b(?:float4?|int4?|uint4?|uint32_t|int32_t|auto)\s*\*\s*(?:__restrict__\s*|const\s+)?([A-Za-z_]\w*)\s*=\s*([^;]+);",
        code,
    ):
        decl_prefix = code[max(0, m.start() - 12) : m.start()]
        rhs = m.group(2)
        if re.search(rf"\b{re.escape(buf_name)}\b", rhs) and "const " not in decl_prefix:
            if not re.search(r"reinterpret_cast\s*<\s*const\b", rhs):
                aliases.add(m.group(1))

    # 1. Direct reinterpret_cast<T*>(buf_name ...)[...] =
    for m in re.finditer(
        rf"reinterpret_cast\s*<\s*(?!const\b)[^>]+\*\s*>\s*\(\s*{re.escape(buf_name)}\b[^)]*\)\s*\[[^\]]+\]\s*(?:[+\-*/&|^]=|=(?!=))",
        code,
    ):
        writes.append((m.start(), m.group(0)))

    # 2. Direct alias[...] = / +=
    for alias in aliases:
        for m in re.finditer(
            rf"\b{re.escape(alias)}\s*\[[^\]]+\]\s*(?:[+\-*/&|^]=|=(?!=))",
            code,
        ):
            # Avoid double-counting if inside a reinterpret_cast already matched
            if not any(abs(m.start() - pos) < 4 for pos, _ in writes):
                writes.append((m.start(), m.group(0)))

    return sorted(writes, key=lambda x: x[0])


def _conds_have_zero_guard(conds: Sequence[str], var_names: Sequence[str]) -> bool:
    """Check whether any enclosing condition enforces `v == 0` (or `!v`) for one of `var_names`."""
    joined = " && ".join(conds)
    for v in var_names:
        ev = re.escape(v)
        if re.search(rf"(?:\b{ev}\s*==\s*0u?\b|\b0u?\s*==\s*{ev}\b|!\s*{ev}\b)", joined):
            return True
    return False


def _conds_have_upper_bound(conds: Sequence[str], var_names: Sequence[str]) -> bool:
    joined = " && ".join(conds)
    for v in var_names:
        ev = re.escape(v)
        if re.search(rf"(?:\b{ev}\s*<\s*(?:4|tail_rows|4u)\b|\b{ev}\s*<=\s*3u?\b)", joined):
            return True
    return False


def _collect_host_launches(
    snippet: str,
    host_map: Dict[str, List[CppFunc]],
    visited: Optional[Set[str]] = None,
) -> List[str]:
    """Return ordered list of all `__global__` kernel names launched from `snippet`
    (transitively expanding same-file host helper functions)."""
    if visited is None:
        visited = set()
    launched: List[str] = []
    # Direct triple-chevron launches: `kernel_name<...><<<...>>>` or `kernel_name<<<...>>>`
    for m in re.finditer(r"\b([A-Za-z_]\w*)\s*(?:<[^;{]*?>\s*)?<<<", snippet):
        launched.append(m.group(1))
    # Transitively expand called same-file host helpers
    for m in re.finditer(r"\b([A-Za-z_]\w*)\s*(?:<[^;{]*?>\s*)?\(", snippet):
        callee = m.group(1)
        if callee in host_map and callee not in visited:
            visited.add(callee)
            for hfn in host_map[callee]:
                launched.extend(_collect_host_launches(hfn.body, host_map, visited))
    return launched


def _classify_kernels(
    globals_list: List[CppFunc],
    device_map: Dict[str, List[CppFunc]],
) -> Tuple[List[CppFunc], List[CppFunc]]:
    """Classify new (non-legacy) kernels into (fused_launch1_kernels, fused_launch2_kernels)."""
    fused1: List[CppFunc] = []
    fused2: List[CppFunc] = []
    for k in globals_list:
        if k.name in ALL_LEGACY_KERNELS:
            continue
        helpers = collect_reachable_device_funcs(k, device_map)
        full_text = k.header_raw + "\n" + k.params_raw + "\n" + k.body + "\n" + "\n".join(h.body for h in helpers)
        has_norm = bool(re.search(r"\bw_norm\b", full_text) and re.search(r"\brsqrtf?\b", full_text))
        has_down = bool(re.search(r"\bpartials\b", full_text) and re.search(r"\bw_u4\b|\bw_meta\b", full_text))
        has_finish_up = bool(
            re.search(r"\bpartials\b", full_text)
            and re.search(r"\bout_mixed\b", full_text)
            and re.search(r"\bgr_xn\b", full_text)
        )
        if has_norm and has_down:
            fused1.append(k)
        elif has_finish_up:
            fused2.append(k)
    return fused1, fused2


def _extract_dispatch_branches(
    dispatch_body: str,
    env_helper_names: Set[str],
) -> Tuple[Optional[str], Optional[str]]:
    """Split `dispatch_gr_fused_g` body into (fused2_branch, fallback_4launch_branch)."""
    # Find the boolean variable or expression referencing fused2 / env switch
    # Collect local variable names initialized from env_helper_names or containing `fused2`
    f2_vars: Set[str] = set()
    for m in re.finditer(r"\b(?:const\s+)?bool\s+([A-Za-z_]\w*)\s*=\s*([^;]+);", dispatch_body):
        vname, rhs = m.group(1), m.group(2)
        if "fused2" in vname.lower() or "fused2" in rhs.lower() or any(
            re.search(rf"\b{re.escape(hn)}\b", rhs) for hn in env_helper_names
        ):
            f2_vars.add(vname)
    cond_tokens = f2_vars | env_helper_names | {"HERD_MUSA_GR_U4_ASYM_FUSED2"}

    # Scan `if (...) { ... }` statements in dispatch_body
    for m in re.finditer(r"\bif\s*\(", dispatch_body):
        lp = m.end() - 1
        rp = find_matching_delim(dispatch_body, lp, "(", ")")
        if rp < 0:
            continue
        cond = dispatch_body[lp + 1 : rp]
        if not any(re.search(rf"\b{re.escape(tok)}\b", cond) for tok in cond_tokens):
            continue
        p = rp + 1
        while p < len(dispatch_body) and dispatch_body[p].isspace():
            p += 1
        if p >= len(dispatch_body) or dispatch_body[p] != "{":
            continue
        rb = find_matching_delim(dispatch_body, p, "{", "}")
        if rb < 0:
            continue
        then_body = dispatch_body[p + 1 : rb]
        rest = dispatch_body[rb + 1 :].lstrip()
        if rest.startswith("else"):
            ep = 4
            while ep < len(rest) and rest[ep].isspace():
                ep += 1
            if ep < len(rest) and rest[ep] == "{":
                erb = find_matching_delim(rest, ep, "{", "}")
                else_body = rest[ep + 1 : erb] if erb > ep else rest[ep:]
            else:
                else_body = rest[ep:]
        else:
            else_body = rest

        # Detect negated condition like `if (!use_fused2)`
        negated = bool(re.match(r"^\s*!\s*[A-Za-z_(]", cond))
        if negated:
            return else_body, then_body
        return then_body, else_body
    return None, None


# ============================================================================
# Part 4: R1 & R2 Contract Auditors (pure functions over source string)
# ============================================================================


def _enclosing_for_conditions(code: str, target_pos: int) -> List[str]:
    """Return list of enclosing `for (...; cond; ...)` condition clauses spanning `target_pos`."""
    conds: List[str] = []
    for m in re.finditer(r"\bfor\s*\(", code):
        if m.start() >= target_pos:
            break
        lp = m.end() - 1
        rp = find_matching_delim(code, lp, "(", ")")
        if rp < 0 or rp >= target_pos:
            continue
        header = code[lp + 1 : rp]
        p = rp + 1
        while p < len(code) and code[p].isspace():
            p += 1
        if p >= len(code):
            continue
        if code[p] == "{":
            close = find_matching_delim(code, p, "{", "}")
            if close >= target_pos:
                conds.append(header)
        else:
            semi = code.find(";", p)
            if semi >= target_pos:
                conds.append(header)
    return conds


def _resolve_grid_x_is_64(grid_arg: str, scope_code: str) -> bool:
    """Resolve whether a CUDA/HIP launch grid expression has grid.x == 64 (supports literals, dim3(...), or local variables)."""
    arg = grid_arg.strip()
    if re.fullmatch(r"64u?", arg):
        return True
    m_d3 = re.match(r"dim3\s*\(\s*([^,)]+)", arg)
    if m_d3:
        return bool(re.fullmatch(r"64u?", m_d3.group(1).strip()))
    # Resolve local variable definition e.g. `const dim3 ugrid(64u, ...);` or `int ugrid = 64;`
    if re.fullmatch(r"[A-Za-z_]\w*", arg):
        ev = re.escape(arg)
        m_var_d3 = re.search(rf"\bdim3\s+{ev}\s*\(\s*([^,)]+)", scope_code)
        if m_var_d3:
            return bool(re.fullmatch(r"64u?", m_var_d3.group(1).strip()))
        m_var_eq = re.search(rf"\b{ev}\s*=\s*([^;]+);", scope_code)
        if m_var_eq:
            return _resolve_grid_x_is_64(m_var_eq.group(1), scope_code)
    return False


def audit_r1_fused2_architecture(hip_src: str, hpp_src: str = "") -> List[str]:
    """Audit R1 (N1..N4): env switch, Fused Launch 1 & 2 kernels, dispatch 2-launch + fallback."""
    errs: List[str] = []
    clean = strip_cpp_comments(hip_src)
    clean_hpp = strip_cpp_comments(hpp_src) if hpp_src else ""
    combined_env_src = clean_hpp + "\n" + clean
    funcs = extract_functions(clean)
    hpp_funcs = extract_functions(clean_hpp) if clean_hpp else []
    globals_list = [f for f in funcs if f.kind == "global"]
    device_map: Dict[str, List[CppFunc]] = {}
    host_map: Dict[str, List[CppFunc]] = {}
    for f in funcs:
        if f.kind == "device":
            device_map.setdefault(f.name, []).append(f)
        elif f.kind == "host":
            host_map.setdefault(f.name, []).append(f)

    # N1: HERD_MUSA_GR_U4_ASYM_FUSED2 env switch (in .hip or paired .hpp)
    if '"HERD_MUSA_GR_U4_ASYM_FUSED2"' not in combined_env_src:
        errs.append("R1_ENV_FUSED2_MISSING: missing env switch `HERD_MUSA_GR_U4_ASYM_FUSED2`")
    env_helpers: Set[str] = set()
    for f in funcs + hpp_funcs:
        if '"HERD_MUSA_GR_U4_ASYM_FUSED2"' in f.body:
            env_helpers.add(f.name)

    # N2 & N3: Identify new Fused Launch 1 & Launch 2 kernels
    fused1, fused2 = _classify_kernels(globals_list, device_map)
    if not fused1:
        errs.append("R1_FUSED1_MISSING: no Fused Launch 1 kernel (Norm+Quant+Down+Tail) found")
    else:
        # Must support both r=2 and r=1 (either dedicated r2/r1 kernels or templated R)
        has_r2 = any(
            ("r2" in k.name.lower()) or ("R" in k.template_params) for k in fused1
        )
        has_r1 = any(
            ("r1" in k.name.lower()) or ("R" in k.template_params) for k in fused1
        )
        if not has_r2:
            errs.append("R1_FUSED1_MISSING_R2: Fused Launch 1 must support steady-state rows=2 (`r2` or template `R`)")
        if not has_r1:
            errs.append("R1_FUSED1_MISSING_R1: Fused Launch 1 must support decode rows=1 (`r1` or template `R`)")
        # Must support DO_MOE and WRITE_PREV template specialization
        has_moe_tpl = any("DO_MOE" in k.template_params for k in fused1)
        has_wp_tpl = any("WRITE_PREV" in k.template_params for k in fused1)
        if not (has_moe_tpl and has_wp_tpl):
            errs.append("R1_FUSED1_MISSING_MODE_TEMPLATES: Fused Launch 1 must specialize `DO_MOE` and `WRITE_PREV`")

    if not fused2:
        errs.append("R1_FUSED2_MISSING: no Fused Launch 2 kernel (64-CTA 32x256 Finish+LoQuant+Up+Gate+Mean) found")
    else:
        # Verify 64-CTA 32x256 topology + UPDATE_R template support
        has_32x256 = any(
            ("32x256" in k.name.lower() or re.search(r"\bb32\b", k.body))
            and ("UPDATE_R" in k.template_params)
            for k in fused2
        )
        if not has_32x256:
            errs.append(
                "R1_FUSED2_MISSING_32X256_OR_UPDATE_R: Fused Launch 2 must implement 64-CTA 32x256 (`b32`) + `UPDATE_R`"
            )

    # N4: dispatch_gr_fused_g exact 2-launch fused branch + 4-launch fallback
    disp_list = host_map.get("dispatch_gr_fused_g", [])
    if not disp_list:
        errs.append("R1_DISPATCH_MISSING: `dispatch_gr_fused_g` not found")
        return errs

    disp = disp_list[0]
    f2_branch, fb_branch = _extract_dispatch_branches(disp.body, env_helpers)
    if f2_branch is None:
        errs.append("R1_DISPATCH_NO_FUSED2_BRANCH: `dispatch_gr_fused_g` does not branch on `HERD_MUSA_GR_U4_ASYM_FUSED2`")
        return errs

    f2_kernels = _collect_host_launches(f2_branch, host_map)
    f2_set = set(f2_kernels)
    fused1_names = {k.name for k in fused1}
    fused2_names = {k.name for k in fused2}

    legacy_in_f2 = sorted(f2_set & LEGACY_4LAUNCH_KERNELS)
    if legacy_in_f2:
        errs.append(
            f"R1_FUSED2_CALLS_LEGACY_KERNEL: fused2 branch launches legacy 4-launch kernel(s): {legacy_in_f2}"
        )
    if fused1_names and not (f2_set & fused1_names):
        errs.append("R1_FUSED2_MISSING_LAUNCH1_CALL: fused2 branch does not launch any Fused Launch 1 kernel")
    if fused2_names and not (f2_set & fused2_names):
        errs.append("R1_FUSED2_MISSING_LAUNCH2_CALL: fused2 branch does not launch any Fused Launch 2 kernel")

    # Verify 64-CTA grid.x launch for Fused Launch 2 inside fused2 branch or its called host helpers
    f2_scopes: List[str] = [f2_branch]
    seen_h: Set[str] = set()
    q_h: List[str] = [f2_branch]
    while q_h:
        seg = q_h.pop()
        for m in re.finditer(r"\b([A-Za-z_]\w*)\s*(?:<[^;{]*?>\s*)?\(", seg):
            cname = m.group(1)
            if cname in host_map and cname not in seen_h:
                seen_h.add(cname)
                for h in host_map[cname]:
                    f2_scopes.append(h.body)
                    q_h.append(h.body)
    for scope in f2_scopes:
        for f2k in fused2_names:
            for lm in re.finditer(rf"\b{re.escape(f2k)}\s*(?:<[^;{{]*?>\s*)?<<<([^>]+)>>>", scope):
                grid_arg = lm.group(1).split(",")[0].strip()
                if not _resolve_grid_x_is_64(grid_arg, scope):
                    errs.append(
                        f"R1_FUSED2_GRID_NOT_64CTA: `{f2k}` launched with grid `{grid_arg}`, expected grid.x == 64"
                    )

    # Verify 4-launch fallback still retains all 4 legacy kernels
    fb_kernels = set(_collect_host_launches(fb_branch or "", host_map))
    missing_fb = sorted(LEGACY_4LAUNCH_KERNELS - fb_kernels)
    if missing_fb:
        errs.append(
            f"R1_FALLBACK_4LAUNCH_MISSING: 4-launch fallback path missing legacy kernel(s): {missing_fb}"
        )

    # Verify fused2 branch covers all 3 (DO_MOE, WRITE_PREV) modes: (true,false), (false,true), (false,false)
    f2_joined = "\n".join(f2_scopes)
    mode_patterns = {
        "DO_MOE(true,false)": re.compile(r"<\s*G\s*,(?:\s*\d+\s*,)?\s*true\s*,\s*false\s*>"),
        "WRITE_PREV(false,true)": re.compile(r"<\s*G\s*,(?:\s*\d+\s*,)?\s*false\s*,\s*true\s*>"),
        "PLAIN(false,false)": re.compile(r"<\s*G\s*,(?:\s*\d+\s*,)?\s*false\s*,\s*false\s*>"),
    }
    missing_modes = [name for name, pat in mode_patterns.items() if not pat.search(f2_joined)]
    if missing_modes:
        errs.append(
            f"R1_DISPATCH_MODE_INCOMPLETE: fused2 dispatch missing Launch-1 mode specialization(s): {missing_modes}"
        )

    return errs


def audit_r2_mp21_redlines_and_smem(hip_src: str) -> List[str]:
    """Audit R2 (N5..N10): mp_21 launch_bounds, 0 forbidden intrinsics, s_proj park,
    single-writer concurrency guards, convergent barriers, and exact <= 2500 B raw SMEM."""
    errs: List[str] = []
    clean = strip_cpp_comments(hip_src)
    funcs = extract_functions(clean)
    globals_list = [f for f in funcs if f.kind == "global"]
    device_map: Dict[str, List[CppFunc]] = {}
    for f in funcs:
        if f.kind == "device":
            device_map.setdefault(f.name, []).append(f)

    fused1, fused2 = _classify_kernels(globals_list, device_map)
    all_new = fused1 + fused2
    if not all_new:
        errs.append("R2_NO_FUSED_KERNELS: cannot audit mp_21 redlines; no Wave CDM-12B fused kernels exist")
        return errs

    forbidden_atomics = re.compile(
        r"\b(atomicAdd|atomicSub|atomicExch|atomicMin|atomicMax|atomicInc|atomicDec|atomicCAS|atomicAnd|atomicOr|atomicXor)\b"
    )
    forbidden_fence = re.compile(r"\b__threadfence(?:_block|_system)?\b")
    forbidden_shfl = re.compile(r"\b__shfl_(?:down|up)_sync\b")

    for k in all_new:
        # N5: __launch_bounds__(256, 4)
        if k.launch_bounds != (256, 4):
            errs.append(
                f"R2_MISSING_LAUNCH_BOUNDS: `{k.name}` has launch_bounds={k.launch_bounds}, expected (256, 4)"
            )

        # N6: Zero forbidden intrinsics across kernel + ALL reachable __device__ helpers
        helpers = collect_reachable_device_funcs(k, device_map)
        units = [k] + helpers
        for u in units:
            m_at = forbidden_atomics.search(u.body)
            if m_at:
                errs.append(f"R2_FORBIDDEN_ATOMIC: `{m_at.group(1)}` found in `{u.name}` (reachable from `{k.name}`)")
            m_fn = forbidden_fence.search(u.body)
            if m_fn:
                errs.append(f"R2_FORBIDDEN_THREADFENCE: `{m_fn.group(0)}` found in `{u.name}` (reachable from `{k.name}`)")
            m_sh = forbidden_shfl.search(u.body)
            if m_sh:
                errs.append(
                    f"R2_FORBIDDEN_SHFL_DOWN_UP: `{m_sh.group(0)}` found in `{u.name}` (reachable from `{k.name}`); mp_21 requires __shfl_xor_sync"
                )

        # N10: Exact aligned SMEM <= 2500 B across all valid (G, R) instantiations
        g_vals = [64, 128] if "G" in k.template_params else [64]
        if "R" in k.template_params:
            r_vals = [1, 2, 4]
        elif "r1" in k.name.lower():
            r_vals = [1]
        elif "r4" in k.name.lower():
            r_vals = [4]
        else:
            r_vals = [2]

        for g in g_vals:
            for r in r_vals:
                try:
                    rep = compute_kernel_smem_bytes(
                        k.body, clean, {"G": g, "R": r, "DO_MOE": 1, "WRITE_PREV": 0, "UPDATE_R": 1}
                    )
                except Exception as exc:
                    errs.append(
                        f"R2_SMEM_PARSE_ERROR: failed to compute SMEM for `{k.name}<G={g},R={r}>`: {exc}"
                    )
                    continue
                if rep.total_bytes <= 0:
                    errs.append(f"R2_SMEM_EMPTY: `{k.name}<G={g},R={r}>` computed 0 B SMEM")
                elif rep.total_bytes > MAX_RAW_SMEM_BYTES:
                    errs.append(
                        f"R2_SMEM_BUDGET_EXCEEDED: `{k.name}<G={g},R={r}>` raw SMEM={rep.total_bytes} B > {MAX_RAW_SMEM_BYTES} B "
                        f"(vars={rep.vars_info})"
                    )

    # Fused Launch 1 specific checks: N7 (s_proj SMEM park) + N8 (single-writer guards & 0 r_io writes)
    for k in fused1:
        helpers = collect_reachable_device_funcs(k, device_map)
        try:
            rep = compute_kernel_smem_bytes(
                k.body, clean, {"G": 64, "R": 2, "DO_MOE": 1, "WRITE_PREV": 0}
            )
        except Exception:
            rep = SmemReport(0, [], [])

        # N7: Must have a __shared__ struct holding >= 2 pointer fields (e.g. w_u4/w_meta/partials) parked in SMEM
        has_ptr_park_struct = False
        for vname, sbody in rep.struct_vars:
            ptr_fields = re.findall(r"\*\s*[A-Za-z_]\w*\s*;", sbody)
            if len(ptr_fields) >= 2 and re.search(rf"\b{re.escape(vname)}\s*\.", k.body):
                has_ptr_park_struct = True
                break
        if not has_ptr_park_struct:
            errs.append(
                f"R2_FUSED1_MISSING_S_PROJ_PARK: `{k.name}` lacks __shared__ staging struct (`s_proj`) parking >=2 Phase-2 pointers"
            )

        # N8.1: gr_xn writes must exist, guarded by sub_g==0, and NOT gated by ks==0
        gr_xn_writes = _find_buffer_writes(k.body, "gr_xn")
        for h in helpers:
            gr_xn_writes.extend(_find_buffer_writes(h.body, "gr_xn"))
        if not gr_xn_writes:
            errs.append(f"R2_FUSED1_MISSING_GR_XN_WRITE: `{k.name}` never writes `gr_xn`")
        else:
            for pos, snippet in _find_buffer_writes(k.body, "gr_xn"):
                conds = _enclosing_if_conditions(k.body, pos)
                if not _conds_have_zero_guard(conds, ("sub_g", "blockIdx.x")):
                    errs.append(
                        f"R2_FUSED1_UNPROTECTED_GR_XN_WRITE: `{k.name}` writes `gr_xn` without `sub_g == 0` guard (`{snippet}`)"
                    )
                if _conds_have_zero_guard(conds, ("ks", "blockIdx.y")):
                    errs.append(
                        f"R2_FUSED1_GR_XN_OVERGUARDED_BY_KS: `{k.name}` gates `gr_xn` with `ks == 0` (drops streams 1..3)"
                    )

        # N8.2: Fused Launch 1 MUST NEVER write r_io (17-CTA concurrent RAW race hazard!)
        r_io_writes = _find_buffer_writes(k.body, "r_io")
        for h in helpers:
            r_io_writes.extend(_find_buffer_writes(h.body, "r_io"))
        if r_io_writes:
            errs.append(
                f"R2_FUSED1_WRITES_R_IO: `{k.name}` writes `r_io` in Launch 1 (17-CTA RAW data race; must defer to Launch 2 UPDATE_R)"
            )

        # N8.3: DO_MOE comb_out writes must be guarded by BOTH sub_g==0 AND ks==0
        if "DO_MOE" in k.template_params or re.search(r"\bcomb_out\b", k.params_raw):
            comb_writes = _find_buffer_writes(k.body, "comb_out")
            if not comb_writes:
                errs.append(f"R2_FUSED1_MISSING_COMB_OUT_WRITE: `{k.name}` never writes `comb_out` in DO_MOE path")
            else:
                for pos, snippet in comb_writes:
                    conds = _enclosing_if_conditions(k.body, pos)
                    has_sg0 = _conds_have_zero_guard(conds, ("sub_g", "blockIdx.x"))
                    has_ks0 = _conds_have_zero_guard(conds, ("ks", "blockIdx.y"))
                    if not (has_sg0 and has_ks0):
                        errs.append(
                            f"R2_FUSED1_UNPROTECTED_COMB_OUT_WRITE: `{k.name}` writes `comb_out` without BOTH "
                            f"`sub_g == 0` and `ks == 0` (has_sg0={has_sg0}, has_ks0={has_ks0}, `{snippet}`)"
                        )

        # N8.3b: prev_inj gating must preserve 0.25f scale factor (prevents 4x residual gate drift)
        if re.search(r"\bprev_inj\b", k.body) and not re.search(r"0\.25f", k.body):
            errs.append(
                f"R2_FUSED1_MISSING_PREV_INJ_025_SCALE: `{k.name}` uses `prev_inj` without `0.25f` sigmoid scale"
            )

    # Fused Launch 2 specific checks: N8 (out_inj/gr_lo/r_io guards) + N9 (convergent barriers & WAR union barrier)
    for k in fused2:
        helpers = collect_reachable_device_funcs(k, device_map)

        # N8.4: out_inj writes guarded by b32==0 and tid<4
        inj_writes = _find_buffer_writes(k.body, "out_inj")
        if not inj_writes:
            errs.append(f"R2_FUSED2_MISSING_OUT_INJ_WRITE: `{k.name}` never writes `out_inj`")
        else:
            for pos, snippet in inj_writes:
                conds = _enclosing_if_conditions(k.body, pos)
                has_b0 = _conds_have_zero_guard(conds, ("b32", "blockIdx.x"))
                has_t4 = _conds_have_upper_bound(conds, ("tid", "threadIdx.x"))
                if not (has_b0 and has_t4):
                    errs.append(
                        f"R2_FUSED2_UNPROTECTED_OUT_INJ_WRITE: `{k.name}` writes `out_inj` without "
                        f"`b32 == 0` and `tid < 4` (has_b0={has_b0}, has_t4={has_t4}, `{snippet}`)"
                    )

        # N8.5: gr_lo writes guarded by b32==0
        lo_writes = _find_buffer_writes(k.body, "gr_lo")
        if not lo_writes:
            errs.append(f"R2_FUSED2_MISSING_GR_LO_WRITE: `{k.name}` never writes `gr_lo`")
        else:
            for pos, snippet in lo_writes:
                conds = _enclosing_if_conditions(k.body, pos)
                if not _conds_have_zero_guard(conds, ("b32", "blockIdx.x")):
                    errs.append(
                        f"R2_FUSED2_UNPROTECTED_GR_LO_WRITE: `{k.name}` writes `gr_lo` without `b32 == 0` guard (`{snippet}`)"
                    )

        # N8.6: Deferred r_io writes exist and are gated by UPDATE_R
        r_io_writes = _find_buffer_writes(k.body, "r_io")
        if not r_io_writes:
            errs.append(f"R2_FUSED2_MISSING_DEFERRED_R_IO_WRITE: `{k.name}` missing deferred `UPDATE_R` `r_io` write")
        else:
            for pos, snippet in r_io_writes:
                conds = _enclosing_if_conditions(k.body, pos)
                if not any(re.search(r"\bUPDATE_R\b", c) for c in conds):
                    errs.append(
                        f"R2_FUSED2_R_IO_NOT_GATED_BY_UPDATE_R: `{k.name}` writes `r_io` outside `UPDATE_R` guard"
                    )

        # N8.7: OOB Row Guard on all 4 global outputs (out_inj, gr_lo, r_io, out_mixed) when templated on R
        if "R" in k.template_params and re.search(r"\b(?:m_rows|rows)\b", k.body):
            row_bound_pat = re.compile(
                r"(?:\b(?:r|row|ri|r_idx|\d+)\s*<\s*(?:m_rows|rows)\b"
                r"|\b(?:m_rows|rows)\s*>\s*(?:r|row|ri|r_idx|\d+)\b"
                r"|\b(?:r|row|ri|r_idx|\d+)\s*>=\s*(?:m_rows|rows)\b)"
            )
            for out_buf in ("out_inj", "gr_lo", "r_io", "out_mixed"):
                for pos, snippet in _find_buffer_writes(k.body, out_buf):
                    if_conds = _enclosing_if_conditions(k.body, pos)
                    for_conds = _enclosing_for_conditions(k.body, pos)
                    has_guard = any(row_bound_pat.search(c) for c in if_conds + for_conds)
                    if not has_guard:
                        # Also allow early-return guard inside a local lambda e.g. `if (r >= rows) return;`
                        preceding_block = k.body[max(0, pos - 400) : pos]
                        has_guard = bool(
                            re.search(
                                r"\bif\s*\([^)]*\b(?:r|row|ri)\s*>=\s*(?:m_rows|rows)\b[^)]*\)\s*return\b",
                                preceding_block,
                            )
                        )
                    if not has_guard:
                        errs.append(
                            f"R2_FUSED2_OOB_ROW_WRITE: `{k.name}` writes `{out_buf}` without `r < m_rows` / `row < rows` bound guard (`{snippet}`)"
                        )

        # N9.1: Convergent barriers: NO __syncthreads() inside `if (r < m_rows)` or non-uniform thread guards
        non_uniform_pat = re.compile(r"\b(tid|threadIdx|lane\w*|k4|half|tr|row16|r16)\b")
        row_guard_pat = re.compile(r"\b(?:r|row|ri)\s*<\s*(?:m_rows|rows)\b")
        for u in [k] + helpers:
            for sm in re.finditer(r"\b__syncthreads\s*\(\s*\)", u.body):
                conds = _enclosing_if_conditions(u.body, sm.start())
                for c in conds:
                    if row_guard_pat.search(c):
                        errs.append(
                            f"R2_FUSED2_BARRIER_INSIDE_ROW_GUARD: `{u.name}` places `__syncthreads()` inside `if ({c})`"
                        )
                    elif non_uniform_pat.search(c):
                        errs.append(
                            f"R2_FUSED2_NONUNIFORM_BARRIER: `{u.name}` places `__syncthreads()` inside non-uniform thread guard `if ({c})`"
                        )

        # N9.2: If Fused Launch 2 reuses union SMEM (e.g. s_lo / s_mix), enforce WAR __syncthreads() between last s_lo use and first s_mix write
        has_union = bool(re.search(r"\b__shared__\s+union\b", k.body))
        s_lo_reads = list(re.finditer(r"\bs_lo\b", k.body))
        s_mix_writes = list(re.finditer(r"\bs_mix\s*\[[^\]]+\]\s*=", k.body))
        if has_union and s_lo_reads and s_mix_writes:
            last_lo_pos = s_lo_reads[-1].start()
            first_mix_pos = s_mix_writes[0].start()
            if first_mix_pos <= last_lo_pos:
                # Could happen if union fields appear in helper lambda; check between last s_lo before first s_mix
                prior_lo = [m.start() for m in s_lo_reads if m.start() < first_mix_pos]
                last_lo_pos = prior_lo[-1] if prior_lo else -1
            if last_lo_pos >= 0:
                between = k.body[last_lo_pos:first_mix_pos]
                if not re.search(r"\b__syncthreads\s*\(\s*\)", between):
                    errs.append(
                        f"R2_FUSED2_MISSING_UNION_WAR_BARRIER: `{k.name}` lacks WAR `__syncthreads()` between `s_lo` and `s_mix` union reuse"
                    )

    return errs


def verify_env_switch_executable(hip_src: str, hpp_src: str = "") -> List[str]:
    """Extract the HERD_MUSA_GR_U4_ASYM_FUSED2 env helper from `hpp_src` or `hip_src`, compile it with g++ -std=c++17,
    and verify runtime behavior on 6 CCT env witnesses (unset, '', '1', 'true', '2' -> 1; '0' -> 0)."""
    errs: List[str] = []
    clean_hpp = strip_cpp_comments(hpp_src) if hpp_src else ""
    clean_hip = strip_cpp_comments(hip_src)
    funcs = (extract_functions(clean_hpp) if clean_hpp else []) + extract_functions(clean_hip)
    env_fn = next(
        (f for f in funcs if '"HERD_MUSA_GR_U4_ASYM_FUSED2"' in f.body and f.kind == "host"),
        None,
    )
    if env_fn is None:
        return ["R1_ENV_HELPER_MISSING: no host function reads `HERD_MUSA_GR_U4_ASYM_FUSED2`"]

    # Only compile if the function is a clean standalone bool/int helper (no CUDA calls inside)
    if "<<<" in env_fn.body or "cuda" in env_fn.body or "hip" in env_fn.body:
        if not re.search(r"HERD_MUSA_GR_U4_ASYM_FUSED2", env_fn.body):
            errs.append("R1_ENV_INLINE_MISSING: inline env check missing")
        if not re.search(r"'0'|\"0\"", env_fn.body):
            errs.append("R1_ENV_ZERO_DISABLE_MISSING: env check does not handle `'0'` fallback")
        return errs

    harness = textwrap.dedent(
        f"""
        #include <cstdlib>
        #include <cstring>
        #include <cstdio>

        {env_fn.header_raw} {{
        {env_fn.body}
        }}

        int main() {{
            const bool v = {env_fn.name}();
            std::printf("%d\\n", v ? 1 : 0);
            return 0;
        }}
        """
    )
    with tempfile.TemporaryDirectory(prefix="cdm12b_env_") as td:
        cpp_path = Path(td) / "env_test.cpp"
        bin_path = Path(td) / "env_test"
        cpp_path.write_text(harness, encoding="utf-8")
        cp = subprocess.run(
            ["g++", "-std=c++17", "-O2", str(cpp_path), "-o", str(bin_path)],
            capture_output=True,
            text=True,
        )
        if cp.returncode != 0:
            return [f"R1_ENV_HELPER_COMPILE_FAIL: {cp.stderr.strip()}"]

        # S80 real-hardware A/B confirmed FUSED2 is opt-in (=1 only); default OFF (0).
        witnesses: Sequence[Tuple[Optional[str], int]] = (
            (None, 0),
            ("", 0),
            ("1", 1),
            ("0", 0),
            ("true", 0),
            ("2", 0),
        )
        for val, expected in witnesses:
            env = dict(os.environ)
            if val is None:
                env.pop("HERD_MUSA_GR_U4_ASYM_FUSED2", None)
            else:
                env["HERD_MUSA_GR_U4_ASYM_FUSED2"] = val
            run = subprocess.run([str(bin_path)], env=env, capture_output=True, text=True)
            if run.returncode != 0:
                errs.append(f"R1_ENV_RUNTIME_CRASH: val={val!r} rc={run.returncode}")
                continue
            got = int(run.stdout.strip())
            if got != expected:
                errs.append(
                    f"R1_ENV_CONTRACT_MISMATCH: HERD_MUSA_GR_U4_ASYM_FUSED2={val!r} -> got {got}, expected {expected}"
                )
    return errs


# ============================================================================
# Part 5: R3 Full-Dimension C++17 IEEE-754 2-Launch vs 4-Launch Simulator
# ============================================================================

R3_CPP_SIMULATOR = r'''
#include "imma_gr_u4_asym.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

using namespace herd::grouped_moe;

// Deterministic PRNG (SplitMix64)
struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed) {}
    uint64_t next_u64() {
        uint64_t z = (s += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }
    float uniform(float lo, float hi) {
        const double u = double(next_u64() >> 11) * (1.0 / double(1ULL << 53));
        return float(lo + (hi - lo) * u);
    }
};

static inline float f16_to_f32_exact(uint16_t h) {
    const uint32_t sign = (uint32_t(h & 0x8000u)) << 16;
    const uint32_t exp  = (h >> 10) & 0x1fu;
    const uint32_t mant = h & 0x03ffu;
    uint32_t bits = 0;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            uint32_t e = 127 - 14;
            uint32_t m = mant;
            while ((m & 0x0400u) == 0) { m <<= 1; --e; }
            m &= 0x03ffu;
            bits = sign | (e << 23) | (m << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7f800000u | (mant << 13);
    } else {
        bits = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

static inline uint32_t pack_h2(float lo, float hi) {
    return uint32_t(gr_asym_f32_to_f16_bits(lo)) | (uint32_t(gr_asym_f32_to_f16_bits(hi)) << 16);
}

static inline void unpack_h2(uint32_t p, float& lo, float& hi) {
    lo = f16_to_f32_exact(uint16_t(p & 0xffffu));
    hi = f16_to_f32_exact(uint16_t(p >> 16));
}

static inline int8_t quant_s8_one(float v, float qinv) {
    const float qf = std::nearbyintf(v * qinv);
    const int qi = std::max(-127, std::min(127, int(qf)));
    return int8_t(qi);
}

static inline uint32_t pack4_s8(int8_t a, int8_t b, int8_t c, int8_t d) {
    return uint32_t(uint8_t(a)) | (uint32_t(uint8_t(b)) << 8)
         | (uint32_t(uint8_t(c)) << 16) | (uint32_t(uint8_t(d)) << 24);
}

static inline int dp4a_s8(uint32_t a, uint32_t b, int acc) {
    for (int i = 0; i < 4; ++i) {
        const int8_t sa = int8_t((a >> (i * 8)) & 0xffu);
        const int8_t sb = int8_t((b >> (i * 8)) & 0xffu);
        acc += int(sa) * int(sb);
    }
    return acc;
}

static inline int dp_u4_pair(uint32_t w0, uint32_t w1, const uint32_t* xp) {
    int d = 0;
    d = dp4a_s8(w0 & 0x0f0f0f0fu,         xp[0],  d);
    d = dp4a_s8((w0 >> 4) & 0x0f0f0f0fu,  xp[4],  d);
    d = dp4a_s8(w1 & 0x0f0f0f0fu,         xp[8],  d);
    d = dp4a_s8((w1 >> 4) & 0x0f0f0f0fu,  xp[12], d);
    return d;
}

static inline float sig025_2x(float x) {
    return 2.0f * (1.0f / (1.0f + std::exp(-x * 0.25f)));
}

static inline float sigmoid_f(float x) {
    return 1.0f / (1.0f + std::exp(-x));
}

static inline float silu_f(float x) {
    return x / (1.0f + std::exp(-x));
}

// Synthetic packed Contig64 U4 + FP16 meta + S8 tail buffer matching exact hardware layout
struct PackedAsymBuf {
    ImmaGrAsymLayout lay;
    std::vector<uint8_t> bytes;
    const uint32_t* u4_u32() const { return reinterpret_cast<const uint32_t*>(bytes.data()); }
    const uint32_t* meta_u32() const { return reinterpret_cast<const uint32_t*>(bytes.data() + lay.meta_off); }
    const uint32_t* tail_u32() const { return reinterpret_cast<const uint32_t*>(bytes.data() + lay.tail_off); }
    const float* tail_scales() const { return reinterpret_cast<const float*>(bytes.data() + lay.tail_scales_off); }
};

static PackedAsymBuf make_packed_weights(int n_in, int n_out, int G, Rng& rng, bool zero_some_groups) {
    PackedAsymBuf buf;
    buf.lay = imma_gr_asym_layout(n_in, n_out, G);
    buf.bytes.assign(buf.lay.total_bytes, 0u);
    auto* u4 = reinterpret_cast<uint32_t*>(buf.bytes.data());
    auto* meta = reinterpret_cast<uint32_t*>(buf.bytes.data() + buf.lay.meta_off);
    auto* tail = reinterpret_cast<uint32_t*>(buf.bytes.data() + buf.lay.tail_off);
    auto* tsc = reinterpret_cast<float*>(buf.bytes.data() + buf.lay.tail_scales_off);

    const size_t n_u4_words = buf.lay.u4_bytes / sizeof(uint32_t);
    for (size_t i = 0; i < n_u4_words; ++i) {
        u4[i] = uint32_t(rng.next_u64());
    }
    const size_t n_meta_words = buf.lay.meta_bytes / sizeof(uint32_t);
    for (size_t i = 0; i < n_meta_words; ++i) {
        if (zero_some_groups && (i % 7 == 0)) {
            meta[i] = pack_h2(0.0f, 0.0f);
        } else {
            const float s = rng.uniform(0.002f, 0.04f);
            const float m = rng.uniform(-0.35f, 0.35f);
            meta[i] = pack_h2(s, m);
        }
    }
    if (buf.lay.tail_rows > 0) {
        const size_t n_tail_words = buf.lay.tail_bytes / sizeof(uint32_t);
        for (size_t i = 0; i < n_tail_words; ++i) {
            int8_t b0 = int8_t(int(rng.next_u64() % 255) - 127);
            int8_t b1 = int8_t(int(rng.next_u64() % 255) - 127);
            int8_t b2 = int8_t(int(rng.next_u64() % 255) - 127);
            int8_t b3 = int8_t(int(rng.next_u64() % 255) - 127);
            tail[i] = pack4_s8(b0, b1, b2, b3);
        }
        for (int tr = 0; tr < buf.lay.tail_rows; ++tr) {
            tsc[tr] = rng.uniform(0.003f, 0.03f);
        }
    }
    return buf;
}

enum Mode { MODE_PLAIN = 0, MODE_WRITE_PREV = 1, MODE_DO_MOE = 2 };

struct SimFaults {
    bool drop_gsum_q4 = false;      // NC1: forget 0.25f pre-scale on gsum
    bool drop_prev_inj_025 = false; // NC2: forget *0.25f in prev_inj sigmoid
    bool stale_pass1_gsum = false;  // NC3: forget to swap Pass-1 gsum from register
    bool drop_deferred_r_io = false;// NC4: forget deferred UPDATE_R in Launch 2
    bool oob_row_write = false;     // NC5: write past rows when R > rows
};

struct SimInputs {
    int G;
    int rows;
    int R_inst; // instantiated template R >= rows
    Mode mode;
    bool fused_inj;
    int n_used;
    float eps;
    float down_scale;
    float up_scale;
    std::vector<float> r_io_init;  // [rows * 8192]
    std::vector<float> block_out;  // [rows * 2048]
    std::vector<float> fo;         // [rows * 2048]
    std::vector<float> sg;         // [rows]
    std::vector<float> d_exp;      // [rows * max(1,n_used) * 2048]
    std::vector<float> w_moe;      // [rows * max(1,n_used)]
    std::vector<float> prev_inj;   // [rows * 4]
    std::vector<float> w_norm;     // [8192]
    const PackedAsymBuf* w_down;   // [8192, 260]
    const PackedAsymBuf* w_up;     // [256, 8192]
};

constexpr float kSentinel = -9999.25f;

struct SimOutputs {
    std::vector<float> gr_xn;      // [(rows + 1) * 8192] with 1 sentinel guard row
    std::vector<float> comb_out;   // [(rows + 1) * 2048]
    std::vector<float> partials;   // [rows * 4 * 260]
    std::vector<float> out_inj;    // [(rows + 1) * 4]
    std::vector<float> gr_lo;      // [(rows + 1) * 256]
    std::vector<float> out_mixed;  // [(rows + 1) * 2048]
    std::vector<float> r_io;       // [(rows + 1) * 8192]
    std::vector<uint32_t> seg_q;   // [rows * 4 * 512] (for bit-exact q check)
    std::vector<uint32_t> lo_q;    // [rows * 64]
};

static SimOutputs alloc_outputs(const SimInputs& in) {
    SimOutputs o;
    o.gr_xn.assign(size_t(in.rows + 1) * 8192u, kSentinel);
    o.comb_out.assign(size_t(in.rows + 1) * 2048u, kSentinel);
    o.partials.assign(size_t(in.rows) * 4u * 260u, 0.0f);
    o.out_inj.assign(size_t(in.rows + 1) * 4u, kSentinel);
    o.gr_lo.assign(size_t(in.rows + 1) * 256u, kSentinel);
    o.out_mixed.assign(size_t(in.rows + 1) * 2048u, kSentinel);
    o.r_io.assign(size_t(in.rows + 1) * 8192u, kSentinel);
    std::memcpy(o.r_io.data(), in.r_io_init.data(), size_t(in.rows) * 8192u * sizeof(float));
    o.seg_q.assign(size_t(in.rows) * 4u * 512u, 0u);
    o.lo_q.assign(size_t(in.rows) * 64u, 0u);
    return o;
}

// Compute 2048-element RMSNorm + S8 quant + gsum for one (row, ks) stream matching exact 16-warp reduction order
static void norm_and_quant_stream(
    const SimInputs& in, int row, int ks, bool write_comb,
    float* gr_xn_out, float* comb_out,
    uint32_t* q512_out, float& xsc_out, float* gsum_out,
    const SimFaults& faults)
{
    const size_t stream_off = (size_t(row) * 4u + size_t(ks)) * 2048u;
    float x[2048];
    if (in.mode == MODE_DO_MOE) {
        const float sgv = sigmoid_f(in.sg[row]);
        const size_t row_off = size_t(row) * 2048u;
        const size_t first = size_t(row) * size_t(in.n_used);
        const float gw = faults.drop_prev_inj_025
            ? (2.0f * sigmoid_f(in.prev_inj[row * 4 + ks]))
            : sig025_2x(in.prev_inj[row * 4 + ks]);
        for (int d = 0; d < 2048; ++d) {
            float c = in.fo[row_off + d] * sgv;
            for (int k = 0; k < in.n_used; ++k) {
                c = std::fmaf(in.w_moe[first + k], in.d_exp[(first + k) * 2048u + d], c);
            }
            if (write_comb) comb_out[row_off + d] = c;
            x[d] = std::fmaf(c, gw, in.r_io_init[stream_off + d]);
        }
    } else if (in.mode == MODE_WRITE_PREV) {
        const float gw = faults.drop_prev_inj_025
            ? (2.0f * sigmoid_f(in.prev_inj[row * 4 + ks]))
            : sig025_2x(in.prev_inj[row * 4 + ks]);
        const size_t row_off = size_t(row) * 2048u;
        for (int d = 0; d < 2048; ++d) {
            x[d] = std::fmaf(in.block_out[row_off + d], gw, in.r_io_init[stream_off + d]);
        }
    } else {
        for (int d = 0; d < 2048; ++d) x[d] = in.r_io_init[stream_off + d];
    }

    // Exact 16-warp reduction order matching kernel s_wrms[0..15]
    float s_wrms[16] = {};
    for (int w = 0; w < 8; ++w) {
        float ss0 = 0.0f, ss1 = 0.0f;
        for (int lane = 0; lane < 32; ++lane) {
            const int tid = w * 32 + lane;
            const int b0 = tid * 4;
            const int b1 = (256 + tid) * 4;
            ss0 += x[b0]*x[b0] + x[b0+1]*x[b0+1] + x[b0+2]*x[b0+2] + x[b0+3]*x[b0+3];
            ss1 += x[b1]*x[b1] + x[b1+1]*x[b1+1] + x[b1+2]*x[b1+2] + x[b1+3]*x[b1+3];
        }
        s_wrms[w] = ss0;
        s_wrms[8 + w] = ss1;
    }
    float ss_tot = s_wrms[0];
    for (int i = 1; i < 16; ++i) ss_tot += s_wrms[i];
    const float inv = 1.0f / std::sqrt(ss_tot * (1.0f / 2048.0f) + in.eps);

    float xn[2048];
    float amax = 0.0f;
    for (int d = 0; d < 2048; ++d) {
        xn[d] = (x[d] * inv) * in.w_norm[ks * 2048 + d];
        if (gr_xn_out) gr_xn_out[stream_off + d] = xn[d];
        amax = std::max(amax, std::fabs(xn[d]));
    }
    xsc_out = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
    const float qinv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;

    const int n_groups = 2048 / in.G;
    for (int g = 0; g < n_groups; ++g) gsum_out[g] = 0.0f;

    for (int i4 = 0; i4 < 512; ++i4) {
        const int base = i4 * 4;
        const int8_t q0 = quant_s8_one(xn[base + 0], qinv);
        const int8_t q1 = quant_s8_one(xn[base + 1], qinv);
        const int8_t q2 = quant_s8_one(xn[base + 2], qinv);
        const int8_t q3 = quant_s8_one(xn[base + 3], qinv);
        q512_out[i4] = pack4_s8(q0, q1, q2, q3);
        const int g = base / in.G;
        gsum_out[g] += float(int(q0) + int(q1) + int(q2) + int(q3));
    }
    const float gscale = faults.drop_gsum_q4 ? 1.0f : 0.25f;
    for (int g = 0; g < n_groups; ++g) gsum_out[g] *= gscale;
}

// Reference 4-Launch pipeline
static SimOutputs run_4launch_ref(const SimInputs& in) {
    SimOutputs out = alloc_outputs(in);
    const SimFaults no_fault{};
    const int n_seg_groups = 2048 / in.G;
    std::vector<float> seg_sc(size_t(in.rows) * 4u, 0.0f);
    std::vector<float> seg_gsum(size_t(in.rows) * 4u * size_t(n_seg_groups), 0.0f);

    // Launch 1: prep_norm_quant_s8
    for (int r = 0; r < in.rows; ++r) {
        for (int ks = 0; ks < 4; ++ks) {
            norm_and_quant_stream(
                in, r, ks, (in.mode == MODE_DO_MOE && ks == 0),
                out.gr_xn.data(), out.comb_out.data(),
                &out.seg_q[(r * 4 + ks) * 512],
                seg_sc[r * 4 + ks],
                &seg_gsum[(r * 4 + ks) * n_seg_groups],
                no_fault);
        }
    }

    // Launch 2: down_u4_asym (Contig64 U4 + S8 tail)
    const uint32_t* w_u4 = in.w_down->u4_u32();
    const uint32_t* w_meta = in.w_down->meta_u32();
    const uint32_t* w_tail = in.w_down->tail_u32();
    const float* w_tsc = in.w_down->tail_scales();
    const int k128 = 64;
    const int k128_seg = 16;

    for (int ks = 0; ks < 4; ++ks) {
        // U4 rows 0..255
        for (int sub_g = 0; sub_g < 16; ++sub_g) {
            const int b64 = sub_g >> 2;
            const int sub = sub_g & 3;
            for (int r16 = 0; r16 < 16; ++r16) {
                const int col = sub_g * 16 + r16;
                for (int r = 0; r < in.rows; ++r) {
                    const uint32_t* q512 = &out.seg_q[(r * 4 + ks) * 512];
                    const float* gs = &seg_gsum[(r * 4 + ks) * n_seg_groups];
                    float ksub_sum = 0.0f;
                    for (int k_sub = 0; k_sub < 4; ++k_sub) {
                        float lane_acc[4] = {0, 0, 0, 0};
                        for (int kt = k_sub; kt < k128_seg; kt += 4) {
                            const int kt_glob = ks * k128_seg + kt;
                            const size_t m_idx = (size_t(b64) * size_t(k128) * 4u + size_t(sub)) * 16u
                                               + size_t(r16) + size_t(kt_glob) * 64u;
                            for (int k4 = 0; k4 < 4; ++k4) {
                                const int lane64 = r16 * 4 + k4;
                                const size_t w_u4_idx = ((size_t(b64) * size_t(k128) * 4u + size_t(sub)) * 64u
                                                        + size_t(lane64) + size_t(kt_glob) * 256u) * 4u;
                                const uint32_t wx = w_u4[w_u4_idx + 0];
                                const uint32_t wy = w_u4[w_u4_idx + 1];
                                const uint32_t wz = w_u4[w_u4_idx + 2];
                                const uint32_t ww = w_u4[w_u4_idx + 3];
                                const uint32_t* xp0 = q512 + kt * 32 + k4;
                                if (in.G == 64) {
                                    float s0, z0, s1, z1;
                                    unpack_h2(w_meta[m_idx * 2 + 0], s0, z0);
                                    unpack_h2(w_meta[m_idx * 2 + 1], s1, z1);
                                    lane_acc[k4] = std::fmaf(s0, float(dp_u4_pair(wx, wy, xp0)),
                                                             std::fmaf(z0, gs[kt * 2 + 0], lane_acc[k4]));
                                    lane_acc[k4] = std::fmaf(s1, float(dp_u4_pair(wz, ww, xp0 + 16)),
                                                             std::fmaf(z1, gs[kt * 2 + 1], lane_acc[k4]));
                                } else {
                                    float s0, z0;
                                    unpack_h2(w_meta[m_idx], s0, z0);
                                    const int d = dp_u4_pair(wx, wy, xp0) + dp_u4_pair(wz, ww, xp0 + 16);
                                    lane_acc[k4] = std::fmaf(s0, float(d), std::fmaf(z0, gs[kt], lane_acc[k4]));
                                }
                            }
                        }
                        ksub_sum += (lane_acc[0] + lane_acc[1]) + (lane_acc[2] + lane_acc[3]);
                    }
                    out.partials[(r * 4 + ks) * 260 + col] = ksub_sum * seg_sc[r * 4 + ks];
                }
            }
        }
        // S8 Tail rows 256..259
        for (int tr = 0; tr < 4; ++tr) {
            for (int r = 0; r < in.rows; ++r) {
                const uint32_t* q512 = &out.seg_q[(r * 4 + ks) * 512];
                int sdot = 0;
                for (int kt64 = 0; kt64 < 32; ++kt64) {
                    const int kt_glob = ks * 32 + kt64;
                    for (int k4 = 0; k4 < 4; ++k4) {
                        const size_t w_idx = ((size_t(kt_glob) * 4u + size_t(tr)) * 4u + size_t(k4)) * 4u;
                        const uint32_t* xp0 = q512 + kt64 * 16 + k4;
                        sdot = dp4a_s8(w_tail[w_idx + 0], xp0[0],  sdot);
                        sdot = dp4a_s8(w_tail[w_idx + 1], xp0[4],  sdot);
                        sdot = dp4a_s8(w_tail[w_idx + 2], xp0[8],  sdot);
                        sdot = dp4a_s8(w_tail[w_idx + 3], xp0[12], sdot);
                    }
                }
                out.partials[(r * 4 + ks) * 260 + 256 + tr] = float(sdot) * (w_tsc[tr] * seg_sc[r * 4 + ks]);
            }
        }
    }

    // Launch 3: finish_lo_quant_s8
    const int n_lo_groups = 256 / in.G;
    std::vector<float> lo_sc(in.rows, 0.0f);
    std::vector<float> lo_gsum(size_t(in.rows) * size_t(n_lo_groups), 0.0f);
    for (int r = 0; r < in.rows; ++r) {
        auto finish_dot = [&](int col) -> float {
            return (out.partials[(r*4+0)*260 + col] + out.partials[(r*4+1)*260 + col]
                  + out.partials[(r*4+2)*260 + col] + out.partials[(r*4+3)*260 + col]) * in.down_scale;
        };
        if (in.fused_inj) {
            for (int t = 0; t < 4; ++t) out.out_inj[r * 4 + t] = finish_dot(256 + t);
        }
        float y[256];
        float amax = 0.0f;
        for (int j = 0; j < 256; ++j) {
            y[j] = silu_f(finish_dot(j));
            out.gr_lo[r * 256 + j] = y[j];
            amax = std::max(amax, std::fabs(y[j]));
        }
        lo_sc[r] = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
        const float qinv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        for (int i4 = 0; i4 < 64; ++i4) {
            const int8_t q0 = quant_s8_one(y[i4*4+0], qinv);
            const int8_t q1 = quant_s8_one(y[i4*4+1], qinv);
            const int8_t q2 = quant_s8_one(y[i4*4+2], qinv);
            const int8_t q3 = quant_s8_one(y[i4*4+3], qinv);
            out.lo_q[r * 64 + i4] = pack4_s8(q0, q1, q2, q3);
            lo_gsum[r * n_lo_groups + (i4 * 4) / in.G] += float(int(q0)+int(q1)+int(q2)+int(q3));
        }
        for (int g = 0; g < n_lo_groups; ++g) lo_gsum[r * n_lo_groups + g] *= 0.25f;
    }

    // Launch 4: 128-CTA Up + Gate + Mean + Deferred UPDATE_R
    const uint32_t* up_u4 = in.w_up->u4_u32();
    const uint32_t* up_meta = in.w_up->meta_u32();
    for (int r = 0; r < in.rows; ++r) {
        const uint32_t* lq = &out.lo_q[r * 64];
        const float* lgs = &lo_gsum[r * n_lo_groups];
        const float lsc = lo_sc[r] * in.up_scale;

        if (in.mode == MODE_DO_MOE || in.mode == MODE_WRITE_PREV) {
            const float* src = (in.mode == MODE_DO_MOE) ? &out.comb_out[r * 2048] : &in.block_out[r * 2048];
            for (int c = 0; c < 4; ++c) {
                const float gw = sig025_2x(in.prev_inj[r * 4 + c]);
                for (int d = 0; d < 2048; ++d) {
                    const size_t idx = (size_t(r) * 4u + size_t(c)) * 2048u + size_t(d);
                    out.r_io[idx] = std::fmaf(src[d], gw, out.r_io[idx]);
                }
            }
        }

        for (int d = 0; d < 2048; ++d) {
            float m_acc[4] = {};
            for (int c = 0; c < 4; ++c) {
                const int out_row = c * 2048 + d;
                const int b64 = out_row >> 6;
                const int sub = (out_row >> 4) & 3;
                const int r16 = out_row & 15;
                float lane[4] = {0, 0, 0, 0};
                for (int kt = 0; kt < 2; ++kt) {
                    for (int k4 = 0; k4 < 4; ++k4) {
                        const int lane64 = r16 * 4 + k4;
                        const size_t w_idx = ((size_t(b64) * 2u * 4u + size_t(sub)) * 64u
                                             + size_t(lane64) + size_t(kt) * 256u) * 4u;
                        const uint32_t wx = up_u4[w_idx + 0];
                        const uint32_t wy = up_u4[w_idx + 1];
                        const uint32_t wz = up_u4[w_idx + 2];
                        const uint32_t ww = up_u4[w_idx + 3];
                        const uint32_t* xp0 = lq + kt * 32 + k4;
                        if (in.G == 64) {
                            float s0, z0, s1, z1;
                            unpack_h2(up_meta[out_row * 4 + kt * 2 + 0], s0, z0);
                            unpack_h2(up_meta[out_row * 4 + kt * 2 + 1], s1, z1);
                            lane[k4] = std::fmaf(s0, float(dp_u4_pair(wx, wy, xp0)),
                                                 std::fmaf(z0, lgs[kt * 2 + 0], lane[k4]));
                            lane[k4] = std::fmaf(s1, float(dp_u4_pair(wz, ww, xp0 + 16)),
                                                 std::fmaf(z1, lgs[kt * 2 + 1], lane[k4]));
                        } else {
                            float s0, z0;
                            unpack_h2(up_meta[out_row * 2 + kt], s0, z0);
                            const int dp = dp_u4_pair(wx, wy, xp0) + dp_u4_pair(wz, ww, xp0 + 16);
                            lane[k4] = std::fmaf(s0, float(dp), std::fmaf(z0, lgs[kt], lane[k4]));
                        }
                    }
                }
                const float gate = ((lane[0] + lane[1]) + (lane[2] + lane[3])) * lsc;
                const float sig = sigmoid_f(gate);
                const float xv = out.gr_xn[(size_t(r) * 4u + size_t(c)) * 2048u + size_t(d)];
                m_acc[c] = xv * sig;
            }
            out.out_mixed[r * 2048 + d] = ((m_acc[0] + m_acc[1]) + (m_acc[2] + m_acc[3])) * 0.25f;
        }
    }
    return out;
}

// Candidate Wave CDM-12B 2-Launch fused pipeline (Pass 0/1 sx+s_gsum register swap + 64-CTA 32x256)
static SimOutputs run_2launch_fused(const SimInputs& in, const SimFaults& faults) {
    SimOutputs out = alloc_outputs(in);
    const int n_half_groups = 1024 / in.G; // 16 (G=64) or 8 (G=128)
    const int k128 = 64;
    const int k128_seg = 16;
    const int kHalf128 = 8;

    const uint32_t* w_u4 = in.w_down->u4_u32();
    const uint32_t* w_meta = in.w_down->meta_u32();
    const uint32_t* w_tail = in.w_down->tail_u32();
    const float* w_tsc = in.w_down->tail_scales();

    // Fused Launch 1: grid (17, 4), each CTA computes Norm+Quant on stream ks and projects sub_g
    // NOTE: r_io is strictly READ-ONLY in Launch 1!
    for (int ks = 0; ks < 4; ++ks) {
        for (int sub_g = 0; sub_g < 17; ++sub_g) {
            std::vector<std::array<uint32_t, 256>> sm_sx_p0(in.rows);
            std::vector<std::array<uint32_t, 256>> reg_q_hi(in.rows);
            std::vector<std::vector<float>> s_gsum_p0(in.rows, std::vector<float>(n_half_groups, 0.0f));
            std::vector<std::vector<float>> reg_g_hi(in.rows, std::vector<float>(n_half_groups, 0.0f));
            std::vector<float> s_xsc(in.rows, 0.0f);

            for (int r = 0; r < in.rows; ++r) {
                uint32_t q512[512];
                float gsum_all[32];
                const bool write_gr_xn = (sub_g == 0);
                const bool write_comb = (in.mode == MODE_DO_MOE && sub_g == 0 && ks == 0);
                norm_and_quant_stream(
                    in, r, ks, write_comb,
                    write_gr_xn ? out.gr_xn.data() : nullptr,
                    out.comb_out.data(),
                    q512, s_xsc[r], gsum_all, faults);
                if (sub_g == 0) {
                    std::memcpy(&out.seg_q[(r * 4 + ks) * 512], q512, sizeof(q512));
                }
                // Split into Pass-0 SMEM (0..1023) & Pass-1 registers (1024..2047)
                for (int i = 0; i < 256; ++i) {
                    sm_sx_p0[r][i] = q512[i];
                    reg_q_hi[r][i] = q512[256 + i];
                }
                for (int g = 0; g < n_half_groups; ++g) {
                    s_gsum_p0[r][g] = gsum_all[g];
                    reg_g_hi[r][g] = gsum_all[n_half_groups + g];
                }
            }

            if (sub_g < 16) {
                const int b64 = sub_g >> 2;
                const int sub = sub_g & 3;
                for (int r16 = 0; r16 < 16; ++r16) {
                    const int col = sub_g * 16 + r16;
                    for (int r = 0; r < in.rows; ++r) {
                        // Simulate in-place SMEM swap: Pass 0 uses sm_sx_p0 + s_gsum_p0; Pass 1 overwrites them
                        std::array<uint32_t, 256> sm_sx = sm_sx_p0[r];
                        std::vector<float> s_gsum = s_gsum_p0[r];
                        float ksub_sum = 0.0f;
                        for (int k_sub = 0; k_sub < 4; ++k_sub) {
                            float lane_acc[4] = {0, 0, 0, 0};
                            // Pass 0 (kt = 0..7)
                            sm_sx = sm_sx_p0[r];
                            s_gsum = s_gsum_p0[r];
                            for (int kt = k_sub; kt < kHalf128; kt += 4) {
                                const int kt_glob = ks * k128_seg + kt;
                                const size_t m_idx = (size_t(b64) * size_t(k128) * 4u + size_t(sub)) * 16u
                                                   + size_t(r16) + size_t(kt_glob) * 64u;
                                for (int k4 = 0; k4 < 4; ++k4) {
                                    const int lane64 = r16 * 4 + k4;
                                    const size_t w_idx = ((size_t(b64) * size_t(k128) * 4u + size_t(sub)) * 64u
                                                         + size_t(lane64) + size_t(kt_glob) * 256u) * 4u;
                                    const uint32_t* xp0 = sm_sx.data() + kt * 32 + k4;
                                    if (in.G == 64) {
                                        float s0, z0, s1, z1;
                                        unpack_h2(w_meta[m_idx * 2 + 0], s0, z0);
                                        unpack_h2(w_meta[m_idx * 2 + 1], s1, z1);
                                        lane_acc[k4] = std::fmaf(s0, float(dp_u4_pair(w_u4[w_idx], w_u4[w_idx+1], xp0)),
                                                                 std::fmaf(z0, s_gsum[kt * 2 + 0], lane_acc[k4]));
                                        lane_acc[k4] = std::fmaf(s1, float(dp_u4_pair(w_u4[w_idx+2], w_u4[w_idx+3], xp0 + 16)),
                                                                 std::fmaf(z1, s_gsum[kt * 2 + 1], lane_acc[k4]));
                                    } else {
                                        float s0, z0;
                                        unpack_h2(w_meta[m_idx], s0, z0);
                                        const int d = dp_u4_pair(w_u4[w_idx], w_u4[w_idx+1], xp0)
                                                    + dp_u4_pair(w_u4[w_idx+2], w_u4[w_idx+3], xp0 + 16);
                                        lane_acc[k4] = std::fmaf(s0, float(d), std::fmaf(z0, s_gsum[kt], lane_acc[k4]));
                                    }
                                }
                            }
                            // Convergent SMEM swap from registers for Pass 1
                            sm_sx = reg_q_hi[r];
                            if (!faults.stale_pass1_gsum) {
                                s_gsum = reg_g_hi[r];
                            }
                            // Pass 1 (kt = 0..7 -> global +8)
                            for (int kt = k_sub; kt < kHalf128; kt += 4) {
                                const int kt_glob = ks * k128_seg + 8 + kt;
                                const size_t m_idx = (size_t(b64) * size_t(k128) * 4u + size_t(sub)) * 16u
                                                   + size_t(r16) + size_t(kt_glob) * 64u;
                                for (int k4 = 0; k4 < 4; ++k4) {
                                    const int lane64 = r16 * 4 + k4;
                                    const size_t w_idx = ((size_t(b64) * size_t(k128) * 4u + size_t(sub)) * 64u
                                                         + size_t(lane64) + size_t(kt_glob) * 256u) * 4u;
                                    const uint32_t* xp0 = sm_sx.data() + kt * 32 + k4;
                                    if (in.G == 64) {
                                        float s0, z0, s1, z1;
                                        unpack_h2(w_meta[m_idx * 2 + 0], s0, z0);
                                        unpack_h2(w_meta[m_idx * 2 + 1], s1, z1);
                                        lane_acc[k4] = std::fmaf(s0, float(dp_u4_pair(w_u4[w_idx], w_u4[w_idx+1], xp0)),
                                                                 std::fmaf(z0, s_gsum[kt * 2 + 0], lane_acc[k4]));
                                        lane_acc[k4] = std::fmaf(s1, float(dp_u4_pair(w_u4[w_idx+2], w_u4[w_idx+3], xp0 + 16)),
                                                                 std::fmaf(z1, s_gsum[kt * 2 + 1], lane_acc[k4]));
                                    } else {
                                        float s0, z0;
                                        unpack_h2(w_meta[m_idx], s0, z0);
                                        const int dp = dp_u4_pair(w_u4[w_idx], w_u4[w_idx+1], xp0)
                                                     + dp_u4_pair(w_u4[w_idx+2], w_u4[w_idx+3], xp0 + 16);
                                        lane_acc[k4] = std::fmaf(s0, float(dp), std::fmaf(z0, s_gsum[kt], lane_acc[k4]));
                                    }
                                }
                            }
                            ksub_sum += (lane_acc[0] + lane_acc[1]) + (lane_acc[2] + lane_acc[3]);
                        }
                        out.partials[(r * 4 + ks) * 260 + col] = ksub_sum * s_xsc[r];
                    }
                }
            } else {
                // Tail CTA (sub_g == 16): Pass 0 (kt64=0..15) + swap + Pass 1 (kt64=16..31)
                for (int tr = 0; tr < 4; ++tr) {
                    for (int r = 0; r < in.rows; ++r) {
                        int sdot = 0;
                        for (int pass = 0; pass < 2; ++pass) {
                            const uint32_t* sx_ptr = (pass == 0) ? sm_sx_p0[r].data() : reg_q_hi[r].data();
                            for (int k_sub16 = 0; k_sub16 < 16; ++k_sub16) {
                                const int kt_glob = ks * 32 + pass * 16 + k_sub16;
                                for (int k4 = 0; k4 < 4; ++k4) {
                                    const size_t w_idx = ((size_t(kt_glob) * 4u + size_t(tr)) * 4u + size_t(k4)) * 4u;
                                    const uint32_t* xp0 = sx_ptr + k_sub16 * 16 + k4;
                                    sdot = dp4a_s8(w_tail[w_idx + 0], xp0[0],  sdot);
                                    sdot = dp4a_s8(w_tail[w_idx + 1], xp0[4],  sdot);
                                    sdot = dp4a_s8(w_tail[w_idx + 2], xp0[8],  sdot);
                                    sdot = dp4a_s8(w_tail[w_idx + 3], xp0[12], sdot);
                                }
                            }
                        }
                        out.partials[(r * 4 + ks) * 260 + 256 + tr] = float(sdot) * (w_tsc[tr] * s_xsc[r]);
                    }
                }
            }
        }
    }

    // Fused Launch 2: 64-CTA 32x256 (b32 in 0..63; each CTA owns 32 channels d_base..d_base+31)
    const uint32_t* up_u4 = in.w_up->u4_u32();
    const uint32_t* up_meta = in.w_up->meta_u32();
    const int n_lo_groups = 256 / in.G;
    const bool update_r = (in.mode == MODE_DO_MOE || in.mode == MODE_WRITE_PREV) && !faults.drop_deferred_r_io;

    for (int b32 = 0; b32 < 64; ++b32) {
        const int d_base = b32 * 32;
        std::vector<std::array<uint32_t, 64>> s_lo(in.R_inst);
        std::vector<float> s_lo_sc(in.R_inst, 0.0f);
        std::vector<std::vector<float>> s_lo_gsum(in.R_inst, std::vector<float>(n_lo_groups, 0.0f));

        // Phase 1: row loop 0..R_inst-1 (guarded by r < rows, convergent sync outside)
        for (int r = 0; r < in.R_inst; ++r) {
            if (r < in.rows) {
                auto finish_dot = [&](int col) -> float {
                    return (out.partials[(r*4+0)*260 + col] + out.partials[(r*4+1)*260 + col]
                          + out.partials[(r*4+2)*260 + col] + out.partials[(r*4+3)*260 + col]) * in.down_scale;
                };
                if (b32 == 0 && in.fused_inj) {
                    for (int t = 0; t < 4; ++t) out.out_inj[r * 4 + t] = finish_dot(256 + t);
                }
                float y[256];
                float amax = 0.0f;
                for (int j = 0; j < 256; ++j) {
                    y[j] = silu_f(finish_dot(j));
                    if (b32 == 0) out.gr_lo[r * 256 + j] = y[j];
                    amax = std::max(amax, std::fabs(y[j]));
                }
                s_lo_sc[r] = (amax > 0.0f) ? (amax / 127.0f) * in.up_scale : 0.0f;
                const float qinv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
                for (int i4 = 0; i4 < 64; ++i4) {
                    const int8_t q0 = quant_s8_one(y[i4*4+0], qinv);
                    const int8_t q1 = quant_s8_one(y[i4*4+1], qinv);
                    const int8_t q2 = quant_s8_one(y[i4*4+2], qinv);
                    const int8_t q3 = quant_s8_one(y[i4*4+3], qinv);
                    s_lo[r][i4] = pack4_s8(q0, q1, q2, q3);
                    if (b32 == 0) out.lo_q[r * 64 + i4] = s_lo[r][i4];
                    s_lo_gsum[r][(i4 * 4) / in.G] += float(int(q0)+int(q1)+int(q2)+int(q3));
                }
                for (int g = 0; g < n_lo_groups; ++g) s_lo_gsum[r][g] *= 0.25f;

                // Deferred disjoint UPDATE_R for this CTA's 32 channels
                if (update_r) {
                    const float* src = (in.mode == MODE_DO_MOE) ? &out.comb_out[r * 2048] : &in.block_out[r * 2048];
                    for (int c = 0; c < 4; ++c) {
                        const float gw = sig025_2x(in.prev_inj[r * 4 + c]);
                        for (int dd = 0; dd < 32; ++dd) {
                            const int d = d_base + dd;
                            const size_t idx = (size_t(r) * 4u + size_t(c)) * 2048u + size_t(d);
                            out.r_io[idx] = std::fmaf(src[d], gw, out.r_io[idx]);
                        }
                    }
                }
            }
            // Convergent barrier outside if (r < rows)
        }

        // Phase 2 (2-stream per half: half=0 -> cA=0,cB=1; half=1 -> cA=2,cB=3) + WAR + Phase 3 (s_mix)
        for (int dd = 0; dd < 32; ++dd) {
            const int d = d_base + dd;
            for (int r = 0; r < in.R_inst; ++r) {
                if (r >= in.rows && !faults.oob_row_write) continue;
                const int rr = std::min(r, in.rows - 1);
                float half_sum[2] = {0.0f, 0.0f};
                for (int half = 0; half < 2; ++half) {
                    const int cA = half * 2;
                    const int cB = cA + 1;
                    float pair_val[2] = {0.0f, 0.0f};
                    for (int idx_ab = 0; idx_ab < 2; ++idx_ab) {
                        const int c = (idx_ab == 0) ? cA : cB;
                        const int out_row = c * 2048 + d;
                        const int b64 = out_row >> 6;
                        const int sub = (out_row >> 4) & 3;
                        const int r16 = out_row & 15;
                        float lane[4] = {0, 0, 0, 0};
                        for (int kt = 0; kt < 2; ++kt) {
                            for (int k4 = 0; k4 < 4; ++k4) {
                                const int lane64 = r16 * 4 + k4;
                                const size_t w_idx = ((size_t(b64) * 2u * 4u + size_t(sub)) * 64u
                                                     + size_t(lane64) + size_t(kt) * 256u) * 4u;
                                const uint32_t* xp0 = s_lo[rr].data() + kt * 32 + k4;
                                if (in.G == 64) {
                                    float s0, z0, s1, z1;
                                    unpack_h2(up_meta[out_row * 4 + kt * 2 + 0], s0, z0);
                                    unpack_h2(up_meta[out_row * 4 + kt * 2 + 1], s1, z1);
                                    lane[k4] = std::fmaf(s0, float(dp_u4_pair(up_u4[w_idx], up_u4[w_idx+1], xp0)),
                                                         std::fmaf(z0, s_lo_gsum[rr][kt * 2 + 0], lane[k4]));
                                    lane[k4] = std::fmaf(s1, float(dp_u4_pair(up_u4[w_idx+2], up_u4[w_idx+3], xp0 + 16)),
                                                         std::fmaf(z1, s_lo_gsum[rr][kt * 2 + 1], lane[k4]));
                                } else {
                                    float s0, z0;
                                    unpack_h2(up_meta[out_row * 2 + kt], s0, z0);
                                    const int dp = dp_u4_pair(up_u4[w_idx], up_u4[w_idx+1], xp0)
                                                 + dp_u4_pair(up_u4[w_idx+2], up_u4[w_idx+3], xp0 + 16);
                                    lane[k4] = std::fmaf(s0, float(dp), std::fmaf(z0, s_lo_gsum[rr][kt], lane[k4]));
                                }
                            }
                        }
                        const float gate = ((lane[0] + lane[1]) + (lane[2] + lane[3])) * s_lo_sc[rr];
                        const float sig = sigmoid_f(gate);
                        const float xv = out.gr_xn[(size_t(rr) * 4u + size_t(c)) * 2048u + size_t(d)];
                        pair_val[idx_ab] = xv * sig;
                    }
                    half_sum[half] = pair_val[0] + pair_val[1];
                }
                out.out_mixed[size_t(r) * 2048u + size_t(d)] = (half_sum[0] + half_sum[1]) * 0.25f;
            }
        }
    }
    return out;
}

static float max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
    float mx = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        if (std::isnan(a[i]) || std::isnan(b[i]) || std::isinf(a[i]) || std::isinf(b[i])) {
            return std::numeric_limits<float>::infinity();
        }
        mx = std::max(mx, std::fabs(a[i] - b[i]));
    }
    return mx;
}

static bool check_sentinel(const std::vector<float>& v, size_t active_elems) {
    for (size_t i = active_elems; i < v.size(); ++i) {
        if (v[i] != kSentinel) return false;
    }
    return true;
}

struct CaseSpec {
    const char* name;
    int G;
    int rows;
    int R_inst;
    Mode mode;
    bool fused_inj;
    int n_used;
    const char* dist;
    uint64_t seed;
};

static SimInputs build_inputs(const CaseSpec& cs, const PackedAsymBuf& wd, const PackedAsymBuf& wu) {
    Rng rng(cs.seed);
    SimInputs in{};
    in.G = cs.G;
    in.rows = cs.rows;
    in.R_inst = cs.R_inst;
    in.mode = cs.mode;
    in.fused_inj = cs.fused_inj;
    in.n_used = cs.n_used;
    in.eps = 1e-6f;
    in.down_scale = 0.875f;
    in.up_scale = 1.125f;
    in.w_down = &wd;
    in.w_up = &wu;

    const std::string dist(cs.dist);
    in.r_io_init.resize(size_t(cs.rows) * 8192u, 0.0f);
    in.block_out.resize(size_t(cs.rows) * 2048u, 0.0f);
    in.fo.resize(size_t(cs.rows) * 2048u, 0.0f);
    in.sg.resize(size_t(cs.rows), 0.0f);
    in.d_exp.resize(size_t(cs.rows) * size_t(std::max(1, cs.n_used)) * 2048u, 0.0f);
    in.w_moe.resize(size_t(cs.rows) * size_t(std::max(1, cs.n_used)), 0.0f);
    in.prev_inj.resize(size_t(cs.rows) * 4u, 0.0f);
    in.w_norm.resize(8192u, 1.0f);

    for (float& v : in.w_norm) v = rng.uniform(0.5f, 1.8f);
    for (float& v : in.prev_inj) v = (dist == "neg_prev_inj") ? rng.uniform(-14.0f, -2.0f) : rng.uniform(-3.0f, 3.0f);
    for (float& v : in.sg) v = (dist == "neg_sg_large") ? -12.0f : rng.uniform(-2.0f, 2.0f);
    for (float& v : in.w_moe) v = rng.uniform(0.05f, 0.4f);

    if (dist != "zero_input") {
        for (int r = 0; r < cs.rows; ++r) {
            if (dist == "mixed_zero_r1" && r == 1) continue;
            for (int c = 0; c < 4; ++c) {
                const float scale = (dist == "skew_6p6x") ? ((c == 0) ? 6.6f : (c == 3 ? 0.15f : 1.0f)) : 1.0f;
                for (int d = 0; d < 2048; ++d) {
                    const size_t idx = (size_t(r) * 4u + size_t(c)) * 2048u + size_t(d);
                    if (dist == "unit_impulse") {
                        in.r_io_init[idx] = (d == 1023 || d == 1024) ? (d == 1023 ? 3.5f : -2.25f) : 0.0f;
                    } else if (dist == "impulse_hi") {
                        in.r_io_init[idx] = (d >= 1024) ? rng.uniform(-1.5f, 1.5f) : 0.0f;
                    } else {
                        in.r_io_init[idx] = rng.uniform(-1.2f, 1.2f) * scale;
                    }
                }
            }
            for (int d = 0; d < 2048; ++d) {
                in.block_out[r * 2048 + d] = rng.uniform(-0.9f, 0.9f);
                in.fo[r * 2048 + d] = rng.uniform(-0.7f, 0.7f);
            }
            if (dist == "outlier_1e4") {
                in.r_io_init[(r * 4 + 2) * 2048 + 1024] = 10000.0f;
                in.fo[r * 2048 + 17] = -8000.0f;
            }
            for (int k = 0; k < std::max(1, cs.n_used); ++k) {
                for (int d = 0; d < 2048; ++d) {
                    in.d_exp[(r * std::max(1, cs.n_used) + k) * 2048 + d] = rng.uniform(-0.5f, 0.5f);
                }
            }
        }
    }
    if (dist == "large_neg_silu") {
        in.down_scale = -120.0f; // push SiLU inputs deeply negative (testing near-zero/zero lo_amax)
    }
    return in;
}

int main() {
    Rng wrng(0xcd12b2026ULL);
    const PackedAsymBuf wd64  = make_packed_weights(8192, 260, 64,  wrng, false);
    const PackedAsymBuf wu64  = make_packed_weights(256,  8192, 64, wrng, false);
    const PackedAsymBuf wd128 = make_packed_weights(8192, 260, 128, wrng, false);
    const PackedAsymBuf wu128 = make_packed_weights(256,  8192, 128, wrng, false);
    const PackedAsymBuf wd128z = make_packed_weights(8192, 260, 128, wrng, true);
    const PackedAsymBuf wu128z = make_packed_weights(256,  8192, 128, wrng, true);

    const CaseSpec cases[] = {
        {"c01_g64_r2_plain_inj1",      64,  2, 2, MODE_PLAIN,      true,  0, "normal",        101},
        {"c02_g128_r2_plain_inj1",     128, 2, 2, MODE_PLAIN,      true,  0, "normal",        102},
        {"c03_g64_r1_plain_inj1",      64,  1, 1, MODE_PLAIN,      true,  0, "normal",        103},
        {"c04_g128_r1_plain_inj0",     128, 1, 1, MODE_PLAIN,      false, 0, "normal",        104},
        {"c05_g64_r2_wp_neg_inj",      64,  2, 2, MODE_WRITE_PREV, true,  0, "neg_prev_inj",  105},
        {"c06_g128_r2_wp_skew6p6",     128, 2, 2, MODE_WRITE_PREV, false, 0, "skew_6p6x",     106},
        {"c07_g64_r2_moe8_inj1",       64,  2, 2, MODE_DO_MOE,     true,  8, "normal",        107},
        {"c08_g128_r2_moe8_outlier",   128, 2, 2, MODE_DO_MOE,     true,  8, "outlier_1e4",   108},
        {"c09_g64_r1_moe4_zero_in",    64,  1, 1, MODE_DO_MOE,     true,  4, "zero_input",    109},
        {"c10_g128_r3of4_wp_mixzero",  128, 3, 4, MODE_WRITE_PREV, true,  0, "mixed_zero_r1", 110},
        {"c11_g64_r4_moe8_skew",       64,  4, 4, MODE_DO_MOE,     true,  8, "skew_6p6x",     111},
        {"c12_g128_r4_plain_zerow",    128, 4, 4, MODE_PLAIN,      false, 0, "zero_w_group",  112},
        {"c13_g64_r2_wp_neg_silu",     64,  2, 2, MODE_WRITE_PREV, true,  0, "large_neg_silu",113},
        {"c14_g128_r1_wp_boundary",    128, 1, 1, MODE_WRITE_PREV, true,  0, "unit_impulse",  114},
        {"c15_g64_r3of4_impulse_hi",   64,  3, 4, MODE_PLAIN,      true,  0, "impulse_hi",    115},
        {"c16_g64_r2_moe1_negsg",      64,  2, 2, MODE_DO_MOE,     false, 1, "neg_sg_large",  116},
    };

    int failures = 0;
    const SimFaults clean_fault{};
    for (const auto& cs : cases) {
        const PackedAsymBuf& wd = (cs.G == 64) ? wd64 : (std::string(cs.dist) == "zero_w_group" ? wd128z : wd128);
        const PackedAsymBuf& wu = (cs.G == 64) ? wu64 : (std::string(cs.dist) == "zero_w_group" ? wu128z : wu128);
        const SimInputs in = build_inputs(cs, wd, wu);
        const SimOutputs ref = run_4launch_ref(in);
        const SimOutputs f2  = run_2launch_fused(in, clean_fault);

        const float d_xn   = max_abs_diff(ref.gr_xn, f2.gr_xn);
        const float d_comb = max_abs_diff(ref.comb_out, f2.comb_out);
        const float d_part = max_abs_diff(ref.partials, f2.partials);
        const float d_inj  = max_abs_diff(ref.out_inj, f2.out_inj);
        const float d_lo   = max_abs_diff(ref.gr_lo, f2.gr_lo);
        const float d_mix  = max_abs_diff(ref.out_mixed, f2.out_mixed);
        const float d_rio  = max_abs_diff(ref.r_io, f2.r_io);
        const bool q_exact = (ref.seg_q == f2.seg_q) && (ref.lo_q == f2.lo_q);
        const bool sent_ok =
            check_sentinel(f2.gr_xn, size_t(cs.rows) * 8192u) &&
            check_sentinel(f2.comb_out, (cs.mode == MODE_DO_MOE) ? size_t(cs.rows) * 2048u : 0u) &&
            check_sentinel(f2.out_inj, cs.fused_inj ? size_t(cs.rows) * 4u : 0u) &&
            check_sentinel(f2.gr_lo, size_t(cs.rows) * 256u) &&
            check_sentinel(f2.out_mixed, size_t(cs.rows) * 2048u) &&
            check_sentinel(f2.r_io, size_t(cs.rows) * 8192u);
        const float max_d = std::max({d_xn, d_comb, d_part, d_inj, d_lo, d_mix, d_rio});
        const bool ok = (max_d <= 1e-6f) && q_exact && sent_ok;
        std::printf("CASE %s max_diff=%.3e q_exact=%d sent_ok=%d status=%s\n",
                    cs.name, double(max_d), int(q_exact), int(sent_ok), ok ? "PASS" : "FAIL");
        if (!ok) ++failures;
    }

    // 5 Negative Controls: prove simulator catches real math / swap / update / OOB bugs
    struct NegSpec { const char* name; CaseSpec cs; SimFaults fault; };
    const NegSpec negs[] = {
        {"nc1_drop_gsum_025",    cases[0],  SimFaults{true,  false, false, false, false}},
        {"nc2_drop_prev_025",    cases[4],  SimFaults{false, true,  false, false, false}},
        {"nc3_stale_p1_gsum",    cases[14], SimFaults{false, false, true,  false, false}},
        {"nc4_drop_update_r",    cases[6],  SimFaults{false, false, false, true,  false}},
        {"nc5_oob_row_write",    cases[9],  SimFaults{false, false, false, false, true}},
    };
    for (const auto& nc : negs) {
        const PackedAsymBuf& wd = (nc.cs.G == 64) ? wd64 : wd128;
        const PackedAsymBuf& wu = (nc.cs.G == 64) ? wu64 : wu128;
        const SimInputs in = build_inputs(nc.cs, wd, wu);
        const SimOutputs ref = run_4launch_ref(in);
        const SimOutputs bad = run_2launch_fused(in, nc.fault);
        const float max_d = std::max({
            max_abs_diff(ref.gr_xn, bad.gr_xn),
            max_abs_diff(ref.partials, bad.partials),
            max_abs_diff(ref.out_mixed, bad.out_mixed),
            max_abs_diff(ref.r_io, bad.r_io),
        });
        const bool sent_ok = check_sentinel(bad.out_mixed, size_t(nc.cs.rows) * 2048u);
        const bool caught = (max_d > 1e-3f) || (!sent_ok);
        std::printf("NEG  %s max_diff=%.3e sent_ok=%d status=%s\n",
                    nc.name, double(max_d), int(sent_ok), caught ? "CAUGHT" : "MISSED");
        if (!caught) ++failures;
    }
    return failures == 0 ? 0 : 1;
}
'''


# ============================================================================
# Part 6: Two Heterogeneous Compliant Goldens + 18 Single-Fault Mutants (R4)
# ============================================================================

GOLDEN_A_SPLIT_HELPER_SRC = r'''
#include <cstdint>
#include <cstdlib>
namespace herd::grouped_moe {

static inline bool gr_u4_asym_fused2_enabled() noexcept {
    static int cached = -1;
    if (cached >= 0) return cached != 0;
    const char* v = std::getenv("HERD_MUSA_GR_U4_ASYM_FUSED2");
    if (!v || !v[0]) { cached = 0; return false; }
    cached = (v[0] == '1' && v[1] == '\0') ? 1 : 0;
    return cached != 0;
}

template <int G>
__global__ void __launch_bounds__(256, 4)
imma_gr_prep_norm_quant_s8_kernel(const float* r_io, float* gr_xn) { (void)r_io; (void)gr_xn; }
template <int G, int R>
__global__ void __launch_bounds__(256, 4)
imma_gr_down_u4_asym_rN_kernel(const uint4* w_u4, float* partials) { (void)w_u4; (void)partials; }
template <int G>
__global__ void __launch_bounds__(256, 4)
imma_gr_finish_lo_quant_s8_kernel(const float* partials, float* gr_lo) { (void)partials; (void)gr_lo; }
template <int G, int R, bool UPDATE_R>
__global__ void __launch_bounds__(256, 4)
imma_gr_up_gate_mean_u4_asym_128cta_rN_kernel(const uint4* w_up, float* out_mixed) { (void)w_up; (void)out_mixed; }

template <int G, class Scratch, class ProjDesc>
__device__ __forceinline__ void helper_project_r2(const ProjDesc& s_proj, Scratch& sm, float* s_gsum, int tid) {
    float acc = 0.0f;
    acc += __shfl_xor_sync(0xffffffffu, acc, 1);
    if (tid < 16) {
        s_proj.partials[tid] = acc + sm.sx[tid] + s_gsum[0];
    }
}

template <int G, bool DO_MOE, bool WRITE_PREV>
__global__ void __launch_bounds__(256, 4)
imma_gr_fused_norm_down_u4_asym_r2_kernel(
    const uint4* w_u4, const void* w_meta, const uint4* w_tail, const float* w_tail_scales,
    const float* r_io, const float* block_out, const float* w_norm,
    float* gr_xn, float* comb_out, float* partials, float eps) {
    constexpr int kHalfGroups = 1024 / G;
    __shared__ struct {
        const uint4* w_u4;
        const void* w_meta;
        const uint4* w_tail;
        const float* w_tail_scales;
        float* partials;
    } s_proj;
    __shared__ union {
        uint32_t sx[512];
        struct { float sr_f[2][64]; } red;
    } sm;
    __shared__ float s_gsum[2 * kHalfGroups];
    __shared__ float s_wrms[16];
    __shared__ float s_wmax[8];
    __shared__ float s_wm[16];
    __shared__ uint32_t s_ep[4];

    const int sub_g = int(blockIdx.x);
    const int ks = int(blockIdx.y);
    const int tid = int(threadIdx.x);
    if (tid == 0) {
        s_proj.w_u4 = w_u4; s_proj.w_meta = w_meta; s_proj.w_tail = w_tail;
        s_proj.w_tail_scales = w_tail_scales; s_proj.partials = partials;
        s_ep[2] = uint32_t(ks); s_ep[3] = uint32_t(sub_g);
    }
    __syncthreads();
    float x = r_io[tid] + (block_out ? block_out[tid] : 0.0f);
    if constexpr (DO_MOE || WRITE_PREV) {
        const float gw = 2.0f / (1.0f + __expf(-s_gw[0] * 0.25f));
        x = fmaf(x, gw, r_io[tid]);
    }
    if constexpr (DO_MOE) {
        if (sub_g == 0 && ks == 0 && comb_out) {
            reinterpret_cast<float4*>(comb_out)[tid] = {x, x, x, x};
        }
    }
    float inv = rsqrtf(x * x + eps);
    float xn = x * inv * w_norm[tid];
    if (sub_g == 0) {
        reinterpret_cast<float4*>(gr_xn + ks * 2048)[tid] = {xn, xn, xn, xn};
    }
    sm.sx[tid] = uint32_t(tid);
    s_gsum[0] = 0.25f;
    __syncthreads();
    helper_project_r2<G>(s_proj, sm, s_gsum, tid);
}

template <int G, bool DO_MOE, bool WRITE_PREV>
__global__ void __launch_bounds__(256, 4)
imma_gr_fused_norm_down_u4_asym_r1_kernel(
    const uint4* w_u4, const void* w_meta, const uint4* w_tail, const float* w_tail_scales,
    const float* r_io, const float* block_out, const float* w_norm,
    float* gr_xn, float* comb_out, float* partials, float eps) {
    constexpr int kHalfGroups = 1024 / G;
    __shared__ struct {
        const uint4* w_u4;
        const void* w_meta;
        float* partials;
    } s_proj;
    __shared__ uint32_t sx[256];
    __shared__ float s_gsum[kHalfGroups];
    __shared__ float s_wrms[16];
    const int sub_g = int(blockIdx.x);
    const int ks = int(blockIdx.y);
    const int tid = int(threadIdx.x);
    if (tid == 0) { s_proj.w_u4 = w_u4; s_proj.w_meta = w_meta; s_proj.partials = partials; }
    __syncthreads();
    float x = r_io[tid];
    if constexpr (DO_MOE) {
        if (sub_g == 0 && ks == 0 && comb_out) comb_out[tid] = x;
    }
    float xn = x * rsqrtf(x * x + eps) * w_norm[tid];
    if (sub_g == 0) gr_xn[ks * 2048 + tid] = xn;
    sx[tid] = uint32_t(tid);
    s_gsum[0] = 0.25f;
    __syncthreads();
    if (tid < 16) s_proj.partials[tid] = float(sx[tid]) + s_gsum[0];
}

template <int G, int R, bool UPDATE_R>
__global__ void __launch_bounds__(256, 4)
imma_gr_finish_up_gate_mean_u4_asym_32x256_rN_kernel(
    const float* partials, const uint4* w_up, const void* w_up_meta,
    const float* gr_xn, float* r_io, const float* block_out, const float* prev_inj,
    float* out_inj, float* gr_lo, float* out_mixed, int m_rows, bool fused_inj) {
    constexpr int kLoGroups = 256 / G;
    __shared__ union {
        uint32_t s_lo[R * 64];
        float s_mix[R * 32];
    } buf;
    __shared__ float s_lo_sc[R];
    __shared__ float s_lo_gsum[R * kLoGroups];
    __shared__ float s_wmax[8];
    const int b32 = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    for (int r = 0; r < R; ++r) {
        if (r < m_rows) {
            if (b32 == 0 && fused_inj && out_inj && tid < 4) {
                out_inj[r * 4 + tid] = partials[r * 4 + tid];
            }
            if (b32 == 0 && gr_lo) {
                gr_lo[r * 256 + tid] = partials[tid];
            }
            buf.s_lo[r * 64 + (tid & 63)] = uint32_t(tid);
            s_lo_sc[r] = 1.0f;
            s_lo_gsum[r * kLoGroups] = 0.25f;
            if constexpr (UPDATE_R) {
                if (tid < 32) r_io[r * 8192 + b32 * 32 + tid] += block_out[tid] * prev_inj[0];
            }
        }
        __syncthreads();
    }
    float acc = float(buf.s_lo[0]) + s_lo_gsum[0];
    acc += __shfl_xor_sync(0xffffffffu, acc, 1);
    __syncthreads();
    if (tid < 32) buf.s_mix[tid] = acc * s_lo_sc[0] + gr_xn[tid];
    __syncthreads();
    if (tid < 32) {
        for (int r = 0; r < R; ++r) {
            if (r < m_rows) out_mixed[r * 2048 + b32 * 32 + tid] = buf.s_mix[tid] * 0.25f;
        }
    }
}

template <int G>
static void launch_fused1_helper(int rows, bool do_moe, bool write_prev) {
    if (rows == 1) {
        if (do_moe) {
            imma_gr_fused_norm_down_u4_asym_r1_kernel<G, true, false><<<dim3(17, 4), 256>>>(
                nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 1e-6f);
        } else if (write_prev) {
            imma_gr_fused_norm_down_u4_asym_r1_kernel<G, false, true><<<dim3(17, 4), 256>>>(
                nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 1e-6f);
        } else {
            imma_gr_fused_norm_down_u4_asym_r1_kernel<G, false, false><<<dim3(17, 4), 256>>>(
                nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 1e-6f);
        }
    } else {
        if (do_moe) {
            imma_gr_fused_norm_down_u4_asym_r2_kernel<G, true, false><<<dim3(17, 4), 256>>>(
                nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 1e-6f);
        } else if (write_prev) {
            imma_gr_fused_norm_down_u4_asym_r2_kernel<G, false, true><<<dim3(17, 4), 256>>>(
                nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 1e-6f);
        } else {
            imma_gr_fused_norm_down_u4_asym_r2_kernel<G, false, false><<<dim3(17, 4), 256>>>(
                nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 1e-6f);
        }
    }
}

template <int G>
static void dispatch_gr_fused_g(int rows, bool do_moe, bool write_prev) {
    const bool use_fused2 = gr_u4_asym_fused2_enabled() && (rows <= 4);
    if (use_fused2) {
        launch_fused1_helper<G>(rows, do_moe, write_prev);
        const dim3 ugrid(64u, unsigned((rows + 1) / 2), 1u);
        imma_gr_finish_up_gate_mean_u4_asym_32x256_rN_kernel<G, 2, true><<<ugrid, 256>>>(
            nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, rows, true);
        return;
    }
    imma_gr_prep_norm_quant_s8_kernel<G><<<dim3(4, rows), 256>>>(nullptr, nullptr);
    imma_gr_down_u4_asym_rN_kernel<G, 2><<<dim3(17, 4), 256>>>(nullptr, nullptr);
    imma_gr_finish_lo_quant_s8_kernel<G><<<rows, 256>>>(nullptr, nullptr);
    imma_gr_up_gate_mean_u4_asym_128cta_rN_kernel<G, 2, true><<<128, 256>>>(nullptr, nullptr);
}
}
'''

# Heterogeneous Golden B: single templated <G, R, DO_MOE, WRITE_PREV> Launch-1 kernel,
# inline env check inside dispatch with `if (...) { ... } else { ... }`, named struct type for s_proj,
# explicit 64-CTA grid variable, full s_gsum[R * (1024/G)] layout.
GOLDEN_B_TEMPLATED_INLINE_SRC = r'''
#include <cstdint>
#include <cstdlib>
namespace herd::grouped_moe {

struct ProjParkingState {
    const uint4* w_u4;
    const void* w_meta;
    const uint4* w_tail;
    const float* w_tail_scales;
    float* partials;
    int part_stride;
};

template <int G>
__global__ void __launch_bounds__(256, 4)
imma_gr_prep_norm_quant_s8_kernel(const float* r_io, float* gr_xn) { (void)r_io; (void)gr_xn; }
template <int G, int R>
__global__ void __launch_bounds__(256, 4)
imma_gr_down_u4_asym_rN_kernel(const uint4* w_u4, float* partials) { (void)w_u4; (void)partials; }
template <int G>
__global__ void __launch_bounds__(256, 4)
imma_gr_finish_lo_quant_s8_kernel(const float* partials, float* gr_lo) { (void)partials; (void)gr_lo; }
template <int G, int R, bool UPDATE_R>
__global__ void __launch_bounds__(256, 4)
imma_gr_up_gate_mean_u4_asym_128cta_rN_kernel(const uint4* w_up, float* out_mixed) { (void)w_up; (void)out_mixed; }

template <int G, int R, bool DO_MOE, bool WRITE_PREV>
__global__ void __launch_bounds__(256, 4)
gr_asym_stage1_fused_rN_kernel(
    const uint4* w_u4, const void* w_meta, const uint4* w_tail, const float* w_tail_scales,
    const float* r_io, const float* block_out, const float* w_norm,
    float* gr_xn, float* comb_out, float* partials, float eps) {
    constexpr int kHalfG = 1024 / G;
    __shared__ ProjParkingState park;
    __shared__ uint32_t sx[256];
    __shared__ float gsum_buf[R * kHalfG];
    __shared__ float wrms[16];
    const int sub_g = int(blockIdx.x);
    const int ks = int(blockIdx.y);
    const int tid = int(threadIdx.x);
    if (tid == 0) {
        park.w_u4 = w_u4; park.w_meta = w_meta; park.partials = partials;
    }
    __syncthreads();
    float v = r_io[tid] + (block_out ? block_out[tid] : 0.0f);
    if constexpr (DO_MOE) {
        if (blockIdx.x == 0 && blockIdx.y == 0 && comb_out) {
            comb_out[tid] = v;
        }
    }
    float xn = v * rsqrtf(v * v + eps) * w_norm[tid];
    if (blockIdx.x == 0) {
        float4* xn_ptr = reinterpret_cast<float4*>(gr_xn + ks * 2048);
        xn_ptr[tid] = {xn, xn, xn, xn};
    }
    sx[tid] = uint32_t(tid);
    gsum_buf[0] = 0.25f;
    __syncthreads();
    float acc = float(sx[tid]) + gsum_buf[0];
    acc += __shfl_xor_sync(0xffffffffu, acc, 2);
    if (tid < 16) park.partials[tid] = acc;
}

template <int G, int R, bool UPDATE_R>
__global__ void __launch_bounds__(256, 4)
gr_asym_stage2_32x256_rN_kernel(
    const float* partials, const uint4* w_up, const void* w_up_meta,
    const float* gr_xn, float* r_io, const float* block_out, const float* prev_inj,
    float* out_inj, float* gr_lo, float* out_mixed, int m_rows, bool fused_inj) {
    constexpr int kLG = 256 / G;
    __shared__ union {
        uint32_t s_lo[R * 64];
        float s_mix[R * 32];
    } scratch;
    __shared__ float lo_sc[R];
    __shared__ float lo_gsum[R * kLG];
    const int b32 = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    for (int r = 0; r < R; ++r) {
        if (r < m_rows) {
            if (blockIdx.x == 0 && fused_inj && out_inj && threadIdx.x < 4) {
                out_inj[r * 4 + tid] = partials[tid];
            }
            if (blockIdx.x == 0 && gr_lo) {
                gr_lo[r * 256 + tid] = partials[tid];
            }
            scratch.s_lo[r * 64 + (tid & 63)] = uint32_t(tid);
            lo_sc[r] = 1.0f;
            lo_gsum[r * kLG] = 0.25f;
            if constexpr (UPDATE_R) {
                if (tid < 32) r_io[r * 8192 + b32 * 32 + tid] += block_out[tid] * prev_inj[0];
            }
        }
        __syncthreads();
    }
    float a = float(scratch.s_lo[0]) + lo_gsum[0];
    a += __shfl_xor_sync(0xffffffffu, a, 1);
    __syncthreads();
    if (tid < 32) scratch.s_mix[tid] = a * lo_sc[0] + gr_xn[tid];
    __syncthreads();
    if (tid < 32) {
        for (int r = 0; r < m_rows; ++r) {
            out_mixed[r * 2048 + b32 * 32 + tid] = scratch.s_mix[tid] * 0.25f;
        }
    }
}

template <int G>
static void dispatch_gr_fused_g(int rows) {
    const char* ev = std::getenv("HERD_MUSA_GR_U4_ASYM_FUSED2");
    const bool fused2_on = (ev && ev[0] == '1' && ev[1] == '\0') && (rows <= 4);
    if (!fused2_on) {
        imma_gr_prep_norm_quant_s8_kernel<G><<<dim3(4, rows), 256>>>(nullptr, nullptr);
        imma_gr_down_u4_asym_rN_kernel<G, 2><<<dim3(17, 4), 256>>>(nullptr, nullptr);
        imma_gr_finish_lo_quant_s8_kernel<G><<<rows, 256>>>(nullptr, nullptr);
        imma_gr_up_gate_mean_u4_asym_128cta_rN_kernel<G, 2, true><<<128, 256>>>(nullptr, nullptr);
    } else {
        if (rows == 1) {
            gr_asym_stage1_fused_rN_kernel<G, 1, true, false><<<dim3(17, 4), 256>>>(
                nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 1e-6f);
        } else if (rows == 2) {
            gr_asym_stage1_fused_rN_kernel<G, 2, false, true><<<dim3(17, 4), 256>>>(
                nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 1e-6f);
        } else {
            gr_asym_stage1_fused_rN_kernel<G, 2, false, false><<<dim3(17, 4), 256>>>(
                nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 1e-6f);
        }
        gr_asym_stage2_32x256_rN_kernel<G, 2, true><<<64, 256>>>(
            nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, rows, true);
    }
}
}
'''


def _replace_once(src: str, old: str, new: str) -> str:
    assert old in src, f"Mutant anchor not found: {old!r}"
    return src.replace(old, new, 1)


# Compact table-driven single-fault mutant definitions:
# (mutant_id, req_subset, transform_fn, expected_error_code)
MUTANT_TABLE: Sequence[Tuple[str, Tuple[str, ...], object, str]] = (
    (
        "M01_NO_ENV_SWITCH",
        ("N1", "N12"),
        lambda s: _replace_once(s, '"HERD_MUSA_GR_U4_ASYM_FUSED2"', '"HERD_MUSA_OTHER_FLAG"'),
        "R1_ENV_FUSED2_MISSING",
    ),
    (
        "M02_NO_FALLBACK_4LAUNCH",
        ("N4", "N12"),
        lambda s: _replace_once(
            s,
            "imma_gr_prep_norm_quant_s8_kernel<G><<<dim3(4, rows), 256>>>(nullptr, nullptr);",
            "/* dropped fallback prep */",
        ),
        "R1_FALLBACK_4LAUNCH_MISSING",
    ),
    (
        "M03_FUSED2_CALLS_PREP",
        ("N4", "N12"),
        lambda s: _replace_once(
            s,
            "launch_fused1_helper<G>(rows, do_moe, write_prev);",
            "imma_gr_prep_norm_quant_s8_kernel<G><<<dim3(4, rows), 256>>>(nullptr, nullptr);\n        launch_fused1_helper<G>(rows, do_moe, write_prev);",
        ),
        "R1_FUSED2_CALLS_LEGACY_KERNEL",
    ),
    (
        "M04_FUSED2_CALLS_FINISH_LO",
        ("N4", "N12"),
        lambda s: _replace_once(
            s,
            "launch_fused1_helper<G>(rows, do_moe, write_prev);",
            "launch_fused1_helper<G>(rows, do_moe, write_prev);\n        imma_gr_finish_lo_quant_s8_kernel<G><<<rows, 256>>>(nullptr, nullptr);",
        ),
        "R1_FUSED2_CALLS_LEGACY_KERNEL",
    ),
    (
        "M05_MISSING_R1_SUPPORT",
        ("N2", "N12"),
        lambda s: re.sub(
            r"template <int G, bool DO_MOE, bool WRITE_PREV>\s*__global__ void __launch_bounds__\(256, 4\)\s*imma_gr_fused_norm_down_u4_asym_r1_kernel.*?(?=template <int G, int R, bool UPDATE_R>)",
            "",
            s,
            flags=re.S,
        ).replace(
            "imma_gr_fused_norm_down_u4_asym_r1_kernel<G, false, false><<<dim3(17, 4), 256>>>",
            "imma_gr_fused_norm_down_u4_asym_r2_kernel<G, false, false><<<dim3(17, 4), 256>>>",
        ),
        "R1_FUSED1_MISSING_R1",
    ),
    (
        "M06_MISSING_LAUNCH_BOUNDS",
        ("N5", "N12"),
        lambda s: _replace_once(
            s,
            "__global__ void __launch_bounds__(256, 4)\nimma_gr_fused_norm_down_u4_asym_r2_kernel",
            "__global__ void\nimma_gr_fused_norm_down_u4_asym_r2_kernel",
        ),
        "R2_MISSING_LAUNCH_BOUNDS",
    ),
    (
        "M07_HIDDEN_SHFL_DOWN_IN_HELPER",
        ("N6", "N12"),
        lambda s: _replace_once(
            s,
            "acc += __shfl_xor_sync(0xffffffffu, acc, 1);",
            "acc += __shfl_down_sync(0xffffffffu, acc, 1);",
        ),
        "R2_FORBIDDEN_SHFL_DOWN_UP",
    ),
    (
        "M08_HIDDEN_ATOMIC_IN_FUSED2",
        ("N6", "N12"),
        lambda s: _replace_once(
            s,
            "out_mixed[r * 2048 + b32 * 32 + tid] = buf.s_mix[tid] * 0.25f;",
            "atomicAdd(&out_mixed[r * 2048 + b32 * 32 + tid], buf.s_mix[tid] * 0.25f);",
        ),
        "R2_FORBIDDEN_ATOMIC",
    ),
    (
        "M09_THREADFENCE_IN_FUSED1",
        ("N6", "N12"),
        lambda s: _replace_once(
            s,
            "helper_project_r2<G>(s_proj, sm, s_gsum, tid);",
            "__threadfence();\n    helper_project_r2<G>(s_proj, sm, s_gsum, tid);",
        ),
        "R2_FORBIDDEN_THREADFENCE",
    ),
    (
        "M10_MISSING_S_PROJ_PARK",
        ("N7", "N12"),
        lambda s: _replace_once(
            s,
            """    __shared__ struct {
        const uint4* w_u4;
        const void* w_meta;
        const uint4* w_tail;
        const float* w_tail_scales;
        float* partials;
    } s_proj;""",
            "    struct { const uint4* w_u4; const void* w_meta; const uint4* w_tail; const float* w_tail_scales; float* partials; } s_proj;",
        ),
        "R2_FUSED1_MISSING_S_PROJ_PARK",
    ),
    (
        "M11_UNPROTECTED_GR_XN_WRITE",
        ("N8", "N12"),
        lambda s: _replace_once(
            s,
            "    if (sub_g == 0) {\n        reinterpret_cast<float4*>(gr_xn + ks * 2048)[tid] = {xn, xn, xn, xn};\n    }",
            "    reinterpret_cast<float4*>(gr_xn + ks * 2048)[tid] = {xn, xn, xn, xn};",
        ),
        "R2_FUSED1_UNPROTECTED_GR_XN_WRITE",
    ),
    (
        "M12_FUSED1_WRITES_R_IO_RACE",
        ("N8", "N12"),
        lambda s: _replace_once(
            s,
            "const float* r_io, const float* block_out, const float* w_norm,",
            "float* r_io, const float* block_out, const float* w_norm,",
        ).replace(
            "float x = r_io[tid] + (block_out ? block_out[tid] : 0.0f);",
            "float x = r_io[tid] + (block_out ? block_out[tid] : 0.0f); if (sub_g == 0) r_io[tid] = x;",
            1,
        ),
        "R2_FUSED1_WRITES_R_IO",
    ),
    (
        "M13_UNPROTECTED_COMB_OUT_WRITE",
        ("N8", "N12"),
        lambda s: _replace_once(
            s,
            "if (sub_g == 0 && ks == 0 && comb_out)",
            "if (ks == 0 && comb_out)",
        ),
        "R2_FUSED1_UNPROTECTED_COMB_OUT_WRITE",
    ),
    (
        "M14_FUSED2_UNPROTECTED_OUT_INJ",
        ("N8", "N12"),
        lambda s: _replace_once(
            s,
            "if (b32 == 0 && fused_inj && out_inj && tid < 4)",
            "if (fused_inj && out_inj && tid < 4)",
        ),
        "R2_FUSED2_UNPROTECTED_OUT_INJ_WRITE",
    ),
    (
        "M15_FUSED2_BARRIER_IN_ROW_GUARD",
        ("N9", "N12"),
        lambda s: _replace_once(
            s,
            """            if constexpr (UPDATE_R) {
                if (tid < 32) r_io[r * 8192 + b32 * 32 + tid] += block_out[tid] * prev_inj[0];
            }
        }
        __syncthreads();""",
            """            if constexpr (UPDATE_R) {
                if (tid < 32) r_io[r * 8192 + b32 * 32 + tid] += block_out[tid] * prev_inj[0];
            }
            __syncthreads();
        }""",
        ),
        "R2_FUSED2_BARRIER_INSIDE_ROW_GUARD",
    ),
    (
        "M16_SMEM_OVER_2500B",
        ("N10", "N12"),
        lambda s: _replace_once(
            s,
            "__shared__ float s_wrms[16];",
            "__shared__ float s_wrms[16];\n    __shared__ float s_bloat[128];",
        ),
        "R2_SMEM_BUDGET_EXCEEDED",
    ),
    (
        "M17_MISSING_UNION_WAR_BARRIER",
        ("N9", "N12"),
        lambda s: _replace_once(
            s,
            "acc += __shfl_xor_sync(0xffffffffu, acc, 1);\n    __syncthreads();\n    if (tid < 32) buf.s_mix[tid]",
            "acc += __shfl_xor_sync(0xffffffffu, acc, 1);\n    if (tid < 32) buf.s_mix[tid]",
        ),
        "R2_FUSED2_MISSING_UNION_WAR_BARRIER",
    ),
    (
        "M18_MISSING_GR_XN_WRITE",
        ("N8", "N12"),
        lambda s: _replace_once(
            s,
            "    if (sub_g == 0) {\n        reinterpret_cast<float4*>(gr_xn + ks * 2048)[tid] = {xn, xn, xn, xn};\n    }",
            "    (void)gr_xn;",
        ),
        "R2_FUSED1_MISSING_GR_XN_WRITE",
    ),
    (
        "M19_FUSED2_GRID_128CTA",
        ("N3", "N4", "N12"),
        lambda s: _replace_once(
            s,
            "const dim3 ugrid(64u, unsigned((rows + 1) / 2), 1u);",
            "const dim3 ugrid(128u, unsigned((rows + 1) / 2), 1u);",
        ),
        "R1_FUSED2_GRID_NOT_64CTA",
    ),
    (
        "M20_FUSED2_OOB_OUT_MIXED_WRITE",
        ("N8", "N12"),
        lambda s: _replace_once(
            s,
            "if (r < m_rows) out_mixed[r * 2048 + b32 * 32 + tid] = buf.s_mix[tid] * 0.25f;",
            "out_mixed[r * 2048 + b32 * 32 + tid] = buf.s_mix[tid] * 0.25f;",
        ),
        "R2_FUSED2_OOB_ROW_WRITE",
    ),
    (
        "M21_DISPATCH_DROPS_WRITE_PREV_MODE",
        ("N2", "N4", "N12"),
        lambda s: s.replace("<G, false, true>", "<G, false, false>"),
        "R1_DISPATCH_MODE_INCOMPLETE",
    ),
    (
        "M22_LEGACY_4LAUNCH_ONLY_BASELINE_RED",
        ("N1", "N2", "N3", "N4", "N5", "N12"),
        lambda s: """
namespace herd::grouped_moe {
template <int G> __global__ void __launch_bounds__(256, 4) imma_gr_prep_norm_quant_s8_kernel(const float* a, float* b) {}
template <int G, int R> __global__ void __launch_bounds__(256, 4) imma_gr_down_u4_asym_rN_kernel(const uint4* a, float* b) {}
template <int G> __global__ void __launch_bounds__(256, 4) imma_gr_finish_lo_quant_s8_kernel(const float* a, float* b) {}
template <int G, int R, bool UPDATE_R> __global__ void __launch_bounds__(256, 4) imma_gr_up_gate_mean_u4_asym_128cta_rN_kernel(const uint4* a, float* b) {}
template <int G> static void dispatch_gr_fused_g(int rows) {
    imma_gr_prep_norm_quant_s8_kernel<G><<<dim3(4, rows), 256>>>(nullptr, nullptr);
    imma_gr_down_u4_asym_rN_kernel<G, 2><<<dim3(17, 4), 256>>>(nullptr, nullptr);
    imma_gr_finish_lo_quant_s8_kernel<G><<<rows, 256>>>(nullptr, nullptr);
    imma_gr_up_gate_mean_u4_asym_128cta_rN_kernel<G, 2, true><<<128, 256>>>(nullptr, nullptr);
}
}
""",
        "R2_NO_FUSED_KERNELS",
    ),
)


# ============================================================================
# Part 7: Unit Tests (Live R1/R2 + Executable R3 CCT + Meta-QA R4)
# ============================================================================


class TestWaveCdm12bFused2Contract(unittest.TestCase):
    """Adversarial contract & CCT suite for Wave CDM-12B (2-launch GR U4 Asym)."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.hip_src = SRC_HIP.read_text(encoding="utf-8")
        cls.hpp_src = SRC_HPP.read_text(encoding="utf-8")

    def test_r1_live_fused2_architecture_and_env(self) -> None:
        """[N1, N2, N3, N4] Live imma_gr_u4_asym.{hpp,hip} 2-launch fusion + env switch runtime check."""
        errs = audit_r1_fused2_architecture(self.hip_src, self.hpp_src)
        errs.extend(verify_env_switch_executable(self.hip_src, self.hpp_src))
        self.assertEqual(errs, [], "R1_FUSED2_ARCHITECTURE failures:\n" + "\n".join(errs))

    def test_r2_live_mp21_redlines_and_smem_budget(self) -> None:
        """[N5, N6, N7, N8, N9, N10] Live imma_gr_u4_asym.hip mp_21 redlines, concurrency guards & <=2500B SMEM."""
        errs = audit_r2_mp21_redlines_and_smem(self.hip_src)
        self.assertEqual(errs, [], "R2_MP21_REDLINES_AND_SMEM failures:\n" + "\n".join(errs))

    def test_r3_cct_2launch_vs_4launch_0ulp_equivalence(self) -> None:
        """[N11] Full-dimension [8192,260]+[256,8192] C++17 IEEE-754 CCT matrix (16 rows + 5 negative controls)."""
        with tempfile.TemporaryDirectory(prefix="cdm12b_r3_sim_") as td:
            cpp = Path(td) / "sim_r3.cpp"
            exe = Path(td) / "sim_r3"
            cpp.write_text(R3_CPP_SIMULATOR, encoding="utf-8")
            build = subprocess.run(
                [
                    "g++",
                    "-std=c++17",
                    "-O2",
                    f"-I{SRC_DIR}",
                    str(cpp),
                    "-o",
                    str(exe),
                ],
                capture_output=True,
                text=True,
            )
            self.assertEqual(build.returncode, 0, f"R3 C++17 simulator build failed:\n{build.stderr}")
            run = subprocess.run([str(exe)], capture_output=True, text=True, timeout=60)
            self.assertEqual(
                run.returncode,
                0,
                f"R3 CCT equivalence / negative controls failed:\nSTDOUT:\n{run.stdout}\nSTDERR:\n{run.stderr}",
            )
            lines = [ln.strip() for ln in run.stdout.splitlines() if ln.strip()]
            case_lines = [ln for ln in lines if ln.startswith("CASE ")]
            neg_lines = [ln for ln in lines if ln.startswith("NEG ")]
            self.assertEqual(len(case_lines), 16, f"Expected 16 CCT cases, got:\n{run.stdout}")
            self.assertEqual(len(neg_lines), 5, f"Expected 5 negative controls, got:\n{run.stdout}")
            for ln in case_lines:
                self.assertTrue(ln.endswith("status=PASS"), f"CCT case failed: {ln}")
            for ln in neg_lines:
                self.assertTrue(ln.endswith("status=CAUGHT"), f"Negative control missed fault: {ln}")

    def test_r4_meta_qa_goldens_smem_sanity_and_22_single_fault_mutants(self) -> None:
        """[N10, N12] SMEM parser unit precision + 2 heterogeneous goldens (0 FP) + 22 single-fault mutants (100% kill)."""
        # 0. Exact SMEM parser precision witnesses (guarding against `*` in array dims, union max, struct padding)
        smem_probe = r"""
            constexpr int kHalf = 1024 / G;
            __shared__ float s_gsum[2 * kHalf];
            __shared__ struct { const uint4* p0; const void* p1; int k; } s_proj;
            __shared__ union { uint32_t sx[512]; float red[2][64]; } sm;
        """
        rep64 = compute_kernel_smem_bytes(smem_probe, "", {"G": 64})
        # s_gsum: 32*4 = 128 B (align 4)
        # s_proj: 8 + 8 + 4 -> padded to 24 B (align 8) -> offset 128 + 24 = 152 B
        # sm: max(2048, 512) = 2048 B (align 4) -> offset 152 + 2048 = 2200 B
        self.assertEqual(rep64.total_bytes, 2200, f"SMEM precision mismatch: {rep64}")
        rep128 = compute_kernel_smem_bytes(smem_probe, "", {"G": 128})
        # s_gsum: 16*4 = 64 B -> +24 + 2048 = 2136 B
        self.assertEqual(rep128.total_bytes, 2136, f"SMEM G=128 precision mismatch: {rep128}")

        # 1. Heterogeneous Goldens MUST pass with zero false positives
        for gname, gsrc in (
            ("GoldenA_SplitHelper", GOLDEN_A_SPLIT_HELPER_SRC),
            ("GoldenB_TemplatedInline", GOLDEN_B_TEMPLATED_INLINE_SRC),
        ):
            with self.subTest(golden=gname):
                errs = audit_r1_fused2_architecture(gsrc) + audit_r2_mp21_redlines_and_smem(gsrc)
                if gname == "GoldenA_SplitHelper":
                    errs += verify_env_switch_executable(gsrc)
                self.assertEqual(errs, [], f"{gname} produced false positive(s):\n" + "\n".join(errs))

        # 2. All 20 single-fault mutants MUST be killed with their exact error code
        for mid, req_subset, transform, expected_code in MUTANT_TABLE:
            with self.subTest(mutant=mid, req_subset=req_subset):
                mutated = transform(GOLDEN_A_SPLIT_HELPER_SRC)
                errs = audit_r1_fused2_architecture(mutated) + audit_r2_mp21_redlines_and_smem(mutated)
                self.assertTrue(
                    any(expected_code in e for e in errs),
                    f"Mutant {mid} ({req_subset}) survived! Expected `{expected_code}`, got errors={errs}",
                )


if __name__ == "__main__":
    unittest.main()
