#!/usr/bin/env python3
"""Wave M10-M3 Adversarial TDD Suite: U3_g256 Down __restrict__ + Union NoAlias UB Fix.

Root cause proved on 2x MTT S80 (mp_21, mcc -O3) via 2x2 factorial probe:
  Passing two members of the same `union rw { float s_wmax[8]; uint32_t s_wsum[8]; }`
  into `u3_quant_h512_256t(..., float* __restrict__ s_wmax, uint32_t* __restrict__ s_wsum, ...)`
  violates C99 §6.7.3.1 (NoAlias UB). Under `mcc -O3`, loads from `s_wsum[0..7]` reorder
  across the union write and read IEEE-754 float bit-patterns from `s_wmax[0..7]`, blowing
  up `(acc << 1) - (wsum << 8) - shs_k * 7 + 256 * 896` from `+1103.51` to `-377347.06`
  and collapsing 40-layer `HERD_MUSA_U3_EXPERTS=main` decoding into constant token `42140`.

Ordered Contract Requirements (R1..R6) audited on `features/grouped-moe/src/imma_u4_experts.hip`:
  R1  `u3_quant_h512_256t` signature & convergent barriers:
      - Parameters 2 (`s_wmax`) and 3 (`s_wsum`) MUST NOT carry `__restrict__`/`__restrict`/`restrict`
        (parameters 0/1 `h_row_ptr`/`sh` MAY keep `__restrict__`).
      - MUST preserve 3 ordered top-level convergent `__syncthreads()` barriers:
        (a) after `u4_block_max_256_shfl` and before writing `s_wsum`,
        (b) after writing `s_wsum` and before reading `s_wsum[0..7]`,
        (c) after reading `s_wsum[7]` (`out_shs1` assignment) before function exit
        (back-to-back WAR safety + `m10b2b` compatibility).
  R2  `imma_u3_moe_decode_down_fw256_r128_inline_q512_kernel`:
      - Physically separate `s_wmax[8]` (float, 32 B) and `s_wsum[8]` (uint32_t, 32 B)
        with ZERO shared `union` / overlapping byte span / cast alias.
      - Static raw SMEM strictly in [584, 640] B (exact 520 + 32 + 32 = 584 B;
        ELF ~1,116 B << 3,072 B 4-Cluster cliff).
      - `u3_quant_h512_256t` call site dynamically discriminates `pad65` via `!is_sh`
        (or equivalent `is_sh ? false : true`).
  R3  `imma_u3_moe_decode_down_fw256_dedup_rN_inline_q512_kernel`:
      - `sm.w` MUST NOT alias `s_wmax` and `s_wsum` inside any named or anonymous `union`;
        both `HAS_SHARED` (`pad65=false`, stride 128) and Routed (`pad65=true`, stride 130)
        call sites MUST pass disjoint non-overlapping buffers (>= 32 B each).
      - Recursive static raw SMEM (including `sm` + `s_park`) MUST satisfy:
        R=2: 1,144 <= raw <= 1,200 B (ELF +532 <= 1,732 B);
        R=4/8: 2,208 <= raw <= 2,250 B (ELF +532 <= 2,782 B <= 3,072 B 4-Cluster cliff!).
  R4  Whole-file static alias audit:
      - Scan ALL `u3_quant_h512_256t` and `u4_quant_h512_256t` call sites across the file;
        prove every call passes physically disjoint `(sh, s_wmax, s_wsum)` (no same-union
        members, no cast aliases, no local-pointer rebinding aliases).
  R5  Bit-exact Numerical Oracle + Algorithm G CCT + Exact Hardware UB Witnesses:
      - Reproduce hardware `test_u3_split.mu` clean output `1103.51` and exact NoAlias UB
        collapse `-377347.06` (8-warp float-bit corruption) / `-188391` (4-warp corruption)
        plus single-warp `0x40600000` witness and `pad65` stride-mismatch counterexample.
      - Table-driven Constrained Combinatorial Testing across `fw256_r128`, `dedup R in {2,4,8}`,
        U3 routed & U4 shared, `cnt=1..8`, `off=0/4` chunking, zero-row, ties-to-even, dup-eid.
  R6  Closed-loop Meta-QA (2 heterogeneous legal C++ styles -> 0% FP; 22 single-point
      adversarial mutants -> 100% precision kill) + Live Repo Audit.

Run:
  PYTHONDONTWRITEBYTECODE=1 python3 features/grouped-moe/tests/musa_wave_m10m3_u3_down_noalias_test.py -v
"""

from __future__ import annotations

import math
import os
import random
import re
import struct
import unittest
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Set, Tuple

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
U4_HIP_PATH = os.path.join(REPO_ROOT, "features", "grouped-moe", "src", "imma_u4_experts.hip")

ELF_SMEM_CLIFF_B = 3072
MCC_META_OVERHEAD_B = 532


# ============================================================================
# Section 1: C++ Comment Stripper, Function Extractor & SMEM Layout Analyzer
# ============================================================================

def strip_cpp_comments(src: str) -> str:
    """Strip C/C++ `//` and `/* ... */` comments while preserving newlines & string literals."""
    out: List[str] = []
    i = 0
    n = len(src)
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
            quote = c
            out.append(c)
            i += 1
            while i < n:
                ch = src[i]
                out.append(ch)
                i += 1
                if ch == "\\" and i < n:
                    out.append(src[i])
                    i += 1
                elif ch == quote:
                    break
            continue
        out.append(c)
        i += 1
    return "".join(out)


def find_matching_delim(s: str, open_idx: int, open_ch: str = "{", close_ch: str = "}") -> int:
    depth = 0
    for i in range(open_idx, len(s)):
        ch = s[i]
        if ch == open_ch:
            depth += 1
        elif ch == close_ch:
            depth -= 1
            if depth == 0:
                return i
    return -1


def split_top_level_csv(s: str) -> List[str]:
    """Split comma-separated args/params ignoring nested (), [], {}, <>."""
    parts: List[str] = []
    cur: List[str] = []
    p_depth = b_depth = c_depth = a_depth = 0
    i = 0
    n = len(s)
    while i < n:
        ch = s[i]
        nxt = s[i + 1] if i + 1 < n else ""
        if ch == "(":
            p_depth += 1
        elif ch == ")":
            p_depth = max(0, p_depth - 1)
        elif ch == "[":
            b_depth += 1
        elif ch == "]":
            b_depth = max(0, b_depth - 1)
        elif ch == "{":
            c_depth += 1
        elif ch == "}":
            c_depth = max(0, c_depth - 1)
        elif ch == "<" and nxt not in ("<", "="):
            a_depth += 1
        elif ch == ">" and a_depth > 0 and nxt not in (">", "="):
            a_depth -= 1
        elif ch == "," and p_depth == 0 and b_depth == 0 and c_depth == 0 and a_depth == 0:
            parts.append("".join(cur).strip())
            cur = []
            i += 1
            continue
        cur.append(ch)
        i += 1
    tail = "".join(cur).strip()
    if tail:
        parts.append(tail)
    return parts


@dataclass
class ExtractedFunc:
    name: str
    params_raw: str
    params: List[str]
    body: str
    header_start: int
    body_start: int
    body_end: int


def extract_function(clean_code: str, func_name: str) -> Optional[ExtractedFunc]:
    """Extract function definition `(params, body)` skipping forward declarations & calls."""
    # First check all parsed __global__/__device__ definitions (handles __launch_bounds__ cleanly)
    for fn in extract_all_device_global_functions(clean_code):
        if fn.name == func_name:
            return fn
    pat = re.compile(rf"\b{re.escape(func_name)}\s*\(")
    for m in pat.finditer(clean_code):
        prefix = clean_code[max(0, m.start() - 160):m.start()]
        # Strip trailing __launch_bounds__(...) or __attribute__((...)) qualifiers before checking return type
        prefix_clean = re.sub(r"__launch_bounds__\s*\([^;{}]*\)\s*$", "", prefix).rstrip()
        if re.search(r"(\.|->|::|return|=|\(|,|;|\?|:)\s*$", prefix_clean):
            if not re.search(r"\b(?:void|bool|int|float|uint32_t|int32_t|uint64_t|size_t|__forceinline__|__device__|__global__|\*)\s*$", prefix_clean):
                continue
        if not re.search(r"(?:\b(?:void|bool|int|float|double|uint32_t|int32_t|uint64_t|size_t|unsigned|char|short|long|auto)\b|[\*>])\s*$", prefix_clean):
            continue
        lparen = clean_code.find("(", m.start())
        rparen = find_matching_delim(clean_code, lparen, "(", ")")
        if rparen < 0:
            continue
        after = clean_code[rparen + 1:]
        m_brace = re.match(r"^\s*(?:const\s+|noexcept\s*)*\{", after)
        if not m_brace:
            continue
        lbrace = rparen + 1 + m_brace.end() - 1
        rbrace = find_matching_delim(clean_code, lbrace, "{", "}")
        if rbrace < 0:
            continue
        params_raw = clean_code[lparen + 1:rparen]
        body = clean_code[lbrace + 1:rbrace]
        return ExtractedFunc(
            name=func_name,
            params_raw=params_raw,
            params=split_top_level_csv(params_raw),
            body=body,
            header_start=m.start(),
            body_start=lbrace + 1,
            body_end=rbrace,
        )
    return None


def extract_all_device_global_functions(clean_code: str) -> List[ExtractedFunc]:
    """Extract every `__global__` or `__device__` function definition in `clean_code`."""
    funcs: List[ExtractedFunc] = []
    seen_spans: Set[Tuple[int, int]] = set()
    qual_pat = re.compile(r"\b(?:__global__|__device__)\b")
    n = len(clean_code)
    pos = 0
    while pos < n:
        m = qual_pat.search(clean_code, pos)
        if not m:
            break
        # Scan forward up to `{` or `;` to find the function signature.
        scan = m.end()
        # Skip optional `__launch_bounds__(...)`, `__forceinline__`, `__host__`, etc.
        while scan < n:
            if clean_code[scan] == ";":
                pos = scan + 1
                break
            if clean_code[scan] == "{":
                # Find the `(...)` immediately preceding `{`.
                pre = clean_code[m.start():scan].rstrip()
                if pre.endswith("const"):
                    pre = pre[:-5].rstrip()
                if pre.endswith(")"):
                    # Walk backwards from last ')' to find matching '('
                    rp = m.start() + len(pre) - 1
                    depth = 0
                    lp = -1
                    for k in range(rp, m.start() - 1, -1):
                        if clean_code[k] == ")":
                            depth += 1
                        elif clean_code[k] == "(":
                            depth -= 1
                            if depth == 0:
                                lp = k
                                break
                    if lp > m.start():
                        name_m = re.search(r"([A-Za-z_]\w*)\s*$", clean_code[m.start():lp])
                        if name_m and name_m.group(1) not in ("__launch_bounds__", "if", "for", "while", "switch"):
                            rbrace = find_matching_delim(clean_code, scan, "{", "}")
                            if rbrace > scan and (scan + 1, rbrace) not in seen_spans:
                                seen_spans.add((scan + 1, rbrace))
                                params_raw = clean_code[lp + 1:rp]
                                funcs.append(ExtractedFunc(
                                    name=name_m.group(1),
                                    params_raw=params_raw,
                                    params=split_top_level_csv(params_raw),
                                    body=clean_code[scan + 1:rbrace],
                                    header_start=m.start(),
                                    body_start=scan + 1,
                                    body_end=rbrace,
                                ))
                                pos = rbrace + 1
                                break
                pos = scan + 1
                break
            scan += 1
        else:
            break
    return funcs


def find_function_calls(body: str, callee_names: Sequence[str]) -> List[Tuple[str, int, int, List[str]]]:
    """Find all calls `name(arg0, arg1, ...)` in `body`. Returns `(name, start, end, args)`."""
    pat = re.compile(r"\b(" + "|".join(re.escape(x) for x in callee_names) + r")\s*(?:<[^;{}]*?>\s*)?\(")
    calls: List[Tuple[str, int, int, List[str]]] = []
    for m in pat.finditer(body):
        lp = body.find("(", m.start())
        rp = find_matching_delim(body, lp, "(", ")")
        if rp < 0:
            continue
        # Exclude nested lambda/function definitions followed by `{`
        after = body[rp + 1:rp + 20].lstrip()
        if after.startswith("{"):
            continue
        args = split_top_level_csv(body[lp + 1:rp])
        calls.append((m.group(1), m.start(), rp + 1, args))
    return calls


# --- Constant expression evaluator for __shared__ array dimensions ---

SCALAR_SIZES: Dict[str, Tuple[int, int]] = {
    "char": (1, 1), "signed char": (1, 1), "unsigned char": (1, 1),
    "int8_t": (1, 1), "uint8_t": (1, 1), "bool": (1, 1),
    "short": (2, 2), "unsigned short": (2, 2), "int16_t": (2, 2), "uint16_t": (2, 2),
    "__half": (2, 2), "half": (2, 2),
    "int": (4, 4), "signed int": (4, 4), "unsigned": (4, 4), "unsigned int": (4, 4),
    "int32_t": (4, 4), "uint32_t": (4, 4), "float": (4, 4),
    "long": (8, 8), "unsigned long": (8, 8), "long long": (8, 8), "unsigned long long": (8, 8),
    "int64_t": (8, 8), "uint64_t": (8, 8), "size_t": (8, 8), "double": (8, 8),
    "float2": (8, 8), "int2": (8, 8), "uint2": (8, 8),
    "float4": (16, 16), "int4": (16, 16), "uint4": (16, 16),
}


def align_up(offset: int, align: int) -> int:
    return (offset + align - 1) // align * align if align > 1 else offset


def eval_cpp_int_expr(expr: str, env: Dict[str, int]) -> int:
    """Safely evaluate integer constant expressions including C ternary `c ? a : b`."""
    s = expr.strip()
    # Strip integer suffixes like 128u, 4ULL, etc.
    s = re.sub(r"\b(\d+)[uUlL]+\b", r"\1", s)
    # Strip casts like int(...) or size_t(...)
    s = re.sub(r"\b(?:int|unsigned|size_t|int32_t|uint32_t)\s*\(", "(", s)
    # Convert C ternary `cond ? a : b` (innermost first) to Python `(a if cond else b)`
    for _ in range(8):
        if "?" not in s:
            break
        # Handle parenthesized or top-level ternary
        q = s.find("?")
        # Find matching `:` at same paren depth
        depth = 0
        col = -1
        for i in range(q + 1, len(s)):
            if s[i] == "(":
                depth += 1
            elif s[i] == ")":
                depth -= 1
            elif s[i] == ":" and depth == 0:
                col = i
                break
        if col < 0:
            break
        cond = s[:q].strip()
        lhs = s[q + 1:col].strip()
        rhs = s[col + 1:].strip()
        s = f"(({lhs}) if ({cond}) else ({rhs}))"
    # Convert C integer division `/` to `//`
    s = re.sub(r"(?<!/)/(?!/)", "//", s)
    # Convert C `&&` / `||` / `!`
    s = s.replace("&&", " and ").replace("||", " or ")
    s = re.sub(r"!(?!=)", " not ", s)
    return int(eval(s, {"__builtins__": {}}, dict(env)))


def extract_constexpr_env(body: str, base_env: Optional[Dict[str, int]] = None) -> Dict[str, int]:
    env = dict(base_env or {})
    pat = re.compile(
        r"\b(?:constexpr|const)\s+(?:int|unsigned(?:\s+int)?|int32_t|uint32_t|size_t)\s+"
        r"([A-Za-z_]\w*)\s*=\s*([^;]+);"
    )
    for m in pat.finditer(body):
        name, rhs = m.group(1), m.group(2)
        try:
            env[name] = eval_cpp_int_expr(rhs, env)
        except Exception:
            pass
    return env


@dataclass
class FieldSpan:
    root_var: str
    path: str
    offset: int
    size: int
    elem_type: str
    elem_size: int
    union_ancestors: Tuple[str, ...] = ()


@dataclass
class ResolvedArg:
    raw_expr: str
    root_var: Optional[str]
    byte_start: Optional[int]
    byte_end: Optional[int]
    elem_size: int
    base_symbol: str
    had_cast: bool
    union_ancestors: Tuple[str, ...] = ()


class SmemLayoutAnalyzer:
    """Recursive C++ `__shared__` struct/union/array byte-layout & pointer-alias analyzer."""

    def __init__(self, body: str, template_env: Optional[Dict[str, int]] = None):
        self.body = body
        self.env = extract_constexpr_env(body, template_env)
        self.fields: Dict[str, FieldSpan] = {}          # path -> FieldSpan
        self.root_sizes: Dict[str, int] = {}            # root_var -> total bytes
        self.union_groups: Dict[str, Set[str]] = {}     # union_tag -> set of member paths
        self.alias_map: Dict[str, str] = {}             # local ptr var -> rhs expr
        self._uid = 0
        self._parse_shared_decls()
        self._parse_local_pointer_aliases()

    def _next_uid(self) -> str:
        self._uid += 1
        return f"u{self._uid}"

    def _split_statements(self, block: str) -> List[str]:
        stmts: List[str] = []
        cur: List[str] = []
        depth = 0
        for ch in block:
            if ch == "{":
                depth += 1
                cur.append(ch)
            elif ch == "}":
                depth = max(0, depth - 1)
                cur.append(ch)
            elif ch == ";" and depth == 0:
                s = "".join(cur).strip()
                if s:
                    stmts.append(s)
                cur = []
            else:
                cur.append(ch)
        return stmts

    def _parse_dims(self, dim_str: str) -> int:
        total = 1
        for m in re.finditer(r"\[([^\]]+)\]", dim_str):
            total *= eval_cpp_int_expr(m.group(1), self.env)
        return total

    def _parse_aggregate(
        self,
        kind: str,
        inner: str,
        root_var: str,
        prefix: str,
        base_off: int,
        union_ancestors: Tuple[str, ...],
    ) -> Tuple[int, int]:
        """Parse a `struct` or `union` body. Returns `(size, align)`."""
        is_union = (kind == "union")
        my_uid = self._next_uid() if is_union else None
        anc = union_ancestors + ((my_uid,) if my_uid else ())
        if my_uid:
            self.union_groups.setdefault(my_uid, set())

        cur_off = 0
        max_size = 0
        max_align = 1

        for stmt in self._split_statements(inner):
            stmt = stmt.strip()
            if not stmt or stmt.startswith("static_assert") or stmt.startswith("using ") or stmt.startswith("typedef "):
                continue
            m_agg = re.match(r"^(struct|union)\s*(?:([A-Za-z_]\w*)\s*)?\{", stmt)
            if m_agg:
                sub_kind = m_agg.group(1)
                lb = stmt.find("{")
                rb = find_matching_delim(stmt, lb, "{", "}")
                if rb < 0:
                    continue
                sub_inner = stmt[lb + 1:rb]
                tail = stmt[rb + 1:].strip()
                # tail may be empty (anonymous struct/union) or `name` or `name[N]`
                m_var = re.match(r"^([A-Za-z_]\w*)?((?:\s*\[[^\]]+\])*)$", tail)
                var_name = m_var.group(1) if (m_var and m_var.group(1)) else ""
                arr_mult = self._parse_dims(m_var.group(2)) if (m_var and m_var.group(2)) else 1
                # Compute layout at tentative offset 0 first to learn alignment
                sub_prefix = f"{prefix}.{var_name}" if (prefix and var_name) else (var_name or prefix)
                # Peek alignment via dry run on temp copy? Simpler: align=4/8/16 from members; run directly for union (off=0) or adjust for struct.
                # Two-pass: compute size/align at base_off + cur_off (if aligned)
                # Since scalar members inside our kernels have align 1..16, compute align first:
                sub_size, sub_align = self._measure_aggregate(sub_kind, sub_inner)
                field_off = 0 if is_union else align_up(cur_off, sub_align)
                self._parse_aggregate(sub_kind, sub_inner, root_var, sub_prefix, base_off + field_off, anc)
                total_sz = sub_size * arr_mult
                if sub_prefix:
                    span = FieldSpan(root_var, sub_prefix, base_off + field_off, total_sz, sub_kind, sub_size, anc)
                    self.fields[sub_prefix] = span
                    for u in anc:
                        self.union_groups.setdefault(u, set()).add(sub_prefix)
                max_align = max(max_align, sub_align)
                if is_union:
                    max_size = max(max_size, total_sz)
                else:
                    cur_off = field_off + total_sz
            else:
                # Scalar / array declaration(s), possibly comma-separated: `float a[8], b[8]`
                parsed = self._parse_scalar_decl(stmt)
                for typ, esz, ealign, vname, count in parsed:
                    field_off = 0 if is_union else align_up(cur_off, ealign)
                    tot_sz = esz * count
                    fpath = f"{prefix}.{vname}" if prefix else vname
                    span = FieldSpan(root_var, fpath, base_off + field_off, tot_sz, typ, esz, anc)
                    self.fields[fpath] = span
                    for u in anc:
                        self.union_groups.setdefault(u, set()).add(fpath)
                    max_align = max(max_align, ealign)
                    if is_union:
                        max_size = max(max_size, tot_sz)
                    else:
                        cur_off = field_off + tot_sz

        raw_sz = max_size if is_union else cur_off
        return align_up(raw_sz, max_align), max_align

    def _measure_aggregate(self, kind: str, inner: str) -> Tuple[int, int]:
        is_union = (kind == "union")
        cur_off = 0
        max_size = 0
        max_align = 1
        for stmt in self._split_statements(inner):
            stmt = stmt.strip()
            if not stmt or stmt.startswith("static_assert") or stmt.startswith("using ") or stmt.startswith("typedef "):
                continue
            m_agg = re.match(r"^(struct|union)\s*(?:([A-Za-z_]\w*)\s*)?\{", stmt)
            if m_agg:
                lb = stmt.find("{")
                rb = find_matching_delim(stmt, lb, "{", "}")
                if rb < 0:
                    continue
                sub_size, sub_align = self._measure_aggregate(m_agg.group(1), stmt[lb + 1:rb])
                tail = stmt[rb + 1:].strip()
                m_var = re.match(r"^([A-Za-z_]\w*)?((?:\s*\[[^\]]+\])*)$", tail)
                arr_mult = self._parse_dims(m_var.group(2)) if (m_var and m_var.group(2)) else 1
                field_off = 0 if is_union else align_up(cur_off, sub_align)
                max_align = max(max_align, sub_align)
                if is_union:
                    max_size = max(max_size, sub_size * arr_mult)
                else:
                    cur_off = field_off + sub_size * arr_mult
            else:
                for _, esz, ealign, _, count in self._parse_scalar_decl(stmt):
                    field_off = 0 if is_union else align_up(cur_off, ealign)
                    max_align = max(max_align, ealign)
                    if is_union:
                        max_size = max(max_size, esz * count)
                    else:
                        cur_off = field_off + esz * count
        raw_sz = max_size if is_union else cur_off
        return align_up(raw_sz, max_align), max_align

    def _parse_scalar_decl(self, stmt: str) -> List[Tuple[str, int, int, str, int]]:
        s = re.sub(r"\b(?:volatile|mutable|alignas\s*\([^)]*\))\b", "", stmt).strip()
        # Match known multi-word or single-word C++ scalar type prefix
        type_candidates = sorted(SCALAR_SIZES.keys(), key=len, reverse=True)
        matched_type = None
        rest = ""
        for t in type_candidates:
            m = re.match(rf"^{re.escape(t)}\b(.*)$", s)
            if m:
                matched_type = t
                rest = m.group(1).strip()
                break
        if matched_type is None:
            return []
        esz, ealign = SCALAR_SIZES[matched_type]
        results: List[Tuple[str, int, int, str, int]] = []
        for decl in split_top_level_csv(rest):
            # Strip optional initializer `= ...`
            decl_no_init = decl.split("=", 1)[0].strip()
            m_v = re.match(r"^([A-Za-z_]\w*)((?:\s*\[[^\]]+\])*)$", decl_no_init)
            if not m_v:
                continue
            vname = m_v.group(1)
            count = self._parse_dims(m_v.group(2)) if m_v.group(2) else 1
            results.append((matched_type, esz, ealign, vname, count))
        return results

    def _parse_shared_decls(self) -> None:
        pat = re.compile(r"\b__shared__\b")
        pos = 0
        n = len(self.body)
        while pos < n:
            m = pat.search(self.body, pos)
            if not m:
                break
            cur = m.end()
            while cur < n and self.body[cur].isspace():
                cur += 1
            # Optional `alignas(...)`
            m_al = re.match(r"alignas\s*\([^)]*\)\s*", self.body[cur:])
            if m_al:
                cur += m_al.end()
            # Check aggregate `struct`/`union` vs scalar
            m_agg = re.match(r"(struct|union)\s*(?:([A-Za-z_]\w*)\s*)?\{", self.body[cur:])
            if m_agg:
                kind = m_agg.group(1)
                lb = cur + m_agg.end() - 1
                rb = find_matching_delim(self.body, lb, "{", "}")
                if rb < 0:
                    pos = cur + 1
                    continue
                semi = self.body.find(";", rb + 1)
                if semi < 0:
                    pos = rb + 1
                    continue
                inner = self.body[lb + 1:rb]
                tail = self.body[rb + 1:semi].strip()
                m_var = re.match(r"^([A-Za-z_]\w*)?((?:\s*\[[^\]]+\])*)$", tail)
                vname = m_var.group(1) if (m_var and m_var.group(1)) else f"__anon_shared_{self._next_uid()}"
                arr_mult = self._parse_dims(m_var.group(2)) if (m_var and m_var.group(2)) else 1
                prefix = "" if vname.startswith("__anon_shared_") else vname
                sz, _ = self._parse_aggregate(kind, inner, vname, prefix, 0, ())
                tot = sz * arr_mult
                self.root_sizes[vname] = tot
                if prefix:
                    self.fields[prefix] = FieldSpan(vname, prefix, 0, tot, kind, sz, ())
                pos = semi + 1
            else:
                semi = self.body.find(";", cur)
                if semi < 0:
                    break
                decl_str = self.body[cur:semi].strip()
                # Skip `extern __shared__` dynamic shared memory (0 static bytes)
                pre = self.body[max(0, m.start() - 16):m.start()]
                if not re.search(r"\bextern\s+$", pre):
                    for typ, esz, _, vname, count in self._parse_scalar_decl(decl_str):
                        tot = esz * count
                        self.root_sizes[vname] = tot
                        self.fields[vname] = FieldSpan(vname, vname, 0, tot, typ, esz, ())
                pos = semi + 1

    def _parse_local_pointer_aliases(self) -> None:
        """Capture local pointer bindings like `uint32_t* p = reinterpret_cast<uint32_t*>(s_wmax);`."""
        pat = re.compile(
            r"\b(?:const\s+)?(?:auto|float|int|unsigned(?:\s+int)?|int32_t|uint32_t|uint8_t|void)\s*\*\s*"
            r"(?:const\s+|__restrict__\s+|__restrict\s+|restrict\s+)*([A-Za-z_]\w*)\s*=\s*([^;]+);"
        )
        for m in pat.finditer(self.body):
            self.alias_map[m.group(1)] = m.group(2).strip()

    def total_raw_smem_bytes(self) -> int:
        return sum(self.root_sizes.values())

    def _strip_casts_and_wrappers(self, expr: str) -> Tuple[str, bool]:
        s = expr.strip()
        had_cast = False
        changed = True
        while changed:
            changed = False
            # Strip outer balanced parentheses
            if s.startswith("(") and find_matching_delim(s, 0, "(", ")") == len(s) - 1:
                s = s[1:-1].strip()
                changed = True
                continue
            # C++ *_cast<T>(inner)
            m_cpp = re.match(r"^(?:reinterpret_cast|static_cast|const_cast|bit_cast)\s*<[^>]+>\s*\(", s)
            if m_cpp:
                lp = s.find("(", m_cpp.start())
                rp = find_matching_delim(s, lp, "(", ")")
                if rp == len(s) - 1:
                    s = s[lp + 1:rp].strip()
                    had_cast = True
                    changed = True
                    continue
            # C-style pointer cast `(const uint32_t*)inner`
            m_c = re.match(r"^\(\s*(?:const\s+)?[A-Za-z_][\w\s:]*\*\s*(?:const\s*)?\)\s*(.+)$", s)
            if m_c:
                s = m_c.group(1).strip()
                had_cast = True
                changed = True
                continue
            # Leading address-of `&x`
            if s.startswith("&"):
                s = s[1:].strip()
                changed = True
                continue
        return s, had_cast

    def resolve_arg(self, expr: str) -> ResolvedArg:
        """Resolve an argument expression to `(root_var, [byte_start, byte_end))` if possible."""
        cur = expr.strip()
        had_cast = False
        visited: Set[str] = set()
        elem_offset = 0

        for _ in range(10):
            cur, c_flag = self._strip_casts_and_wrappers(cur)
            had_cast = had_cast or c_flag
            # Extract trailing pointer arithmetic `+ offset` at top level (ignoring inner brackets/parens)
            plus_idx = -1
            p_d = b_d = 0
            for i, ch in enumerate(cur):
                if ch == "(":
                    p_d += 1
                elif ch == ")":
                    p_d -= 1
                elif ch == "[":
                    b_d += 1
                elif ch == "]":
                    b_d -= 1
                elif ch == "+" and p_d == 0 and b_d == 0:
                    plus_idx = i
                    break
            if plus_idx > 0:
                lhs = cur[:plus_idx].strip()
                rhs = cur[plus_idx + 1:].strip()
                try:
                    elem_offset += eval_cpp_int_expr(rhs, self.env)
                except Exception:
                    pass  # Symbolic offset (e.g. `mi * 130`): keep base field span
                cur = lhs
                continue
            # Extract trailing `[idx]`
            m_sub = re.match(r"^([A-Za-z_][\w.]*)\s*\[([^\]]+)\]$", cur)
            if m_sub:
                cur = m_sub.group(1)
                try:
                    elem_offset += eval_cpp_int_expr(m_sub.group(2), self.env)
                except Exception:
                    pass
                continue
            # Follow local pointer alias if `cur` is a simple identifier
            if cur in self.alias_map and cur not in visited:
                visited.add(cur)
                cur = self.alias_map[cur]
                continue
            break

        base = cur.strip()
        if base in self.fields:
            sp = self.fields[base]
            byte_off = sp.offset + elem_offset * sp.elem_size
            # Effective remaining span from byte_off inside the field
            rem_end = sp.offset + sp.size
            if byte_off >= rem_end:
                rem_end = byte_off + sp.elem_size
            return ResolvedArg(
                raw_expr=expr,
                root_var=sp.root_var,
                byte_start=byte_off,
                byte_end=rem_end,
                elem_size=sp.elem_size,
                base_symbol=base,
                had_cast=had_cast,
                union_ancestors=sp.union_ancestors,
            )
        return ResolvedArg(
            raw_expr=expr,
            root_var=None,
            byte_start=None,
            byte_end=None,
            elem_size=4,
            base_symbol=base,
            had_cast=had_cast,
            union_ancestors=(),
        )


def args_alias(a: ResolvedArg, b: ResolvedArg) -> Tuple[bool, str]:
    """Return `(True, reason)` if two resolved arguments alias or share a union byte span."""
    if a.root_var is not None and b.root_var is not None:
        if a.root_var == b.root_var and a.byte_start is not None and b.byte_start is not None:
            lo = max(a.byte_start, b.byte_start)
            hi = min(a.byte_end, b.byte_end)
            if lo < hi:
                shared_u = set(a.union_ancestors) & set(b.union_ancestors)
                kind = "shared-union" if shared_u else "overlapping-span"
                return True, (
                    f"{kind} on root `{a.root_var}`: `{a.raw_expr}` [{a.byte_start},{a.byte_end}) "
                    f"overlaps `{b.raw_expr}` [{b.byte_start},{b.byte_end})"
                )
    if a.base_symbol and a.base_symbol == b.base_symbol:
        return True, f"identical base symbol `{a.base_symbol}` (`{a.raw_expr}` vs `{b.raw_expr}`)"
    return False, ""


def find_convergent_top_level_syncs(body: str) -> List[int]:
    """Return char offsets of `__syncthreads()` at convergent top-level block control flow.

    Any `__syncthreads()` placed inside a `{...}` nested block (e.g. `if (...) { ... }`) OR
    as the single statement after `if (...)` / `else` / `for (...)` / `while (...)` is
    rejected as non-top-level / potentially divergent!
    """
    positions: List[int] = []
    # Track brace nesting depth cleanly
    brace_depth = 0
    i = 0
    n = len(body)
    sync_tok = "__syncthreads"
    while i < n:
        ch = body[i]
        if ch == "{":
            brace_depth += 1
            i += 1
            continue
        if ch == "}":
            brace_depth = max(0, brace_depth - 1)
            i += 1
            continue
        if brace_depth == 0 and body.startswith(sync_tok, i):
            prev_ok = (i == 0 or not (body[i - 1].isalnum() or body[i - 1] == "_"))
            m_call = re.match(r"__syncthreads\s*\(\s*\)", body[i:]) if prev_ok else None
            if m_call:
                # Inspect statement prefix back to previous `;` or `}` to catch single-stmt `if (...) __syncthreads();`
                stmt_start = max(body.rfind(";", 0, i), body.rfind("}", 0, i)) + 1
                prefix = body[stmt_start:i].strip()
                if not re.match(r"^(?:if\b|else\b|for\b|while\b)", prefix):
                    positions.append(i)
                i += m_call.end()
                continue
        i += 1
    return positions


# ============================================================================
# Section 2: Rule Auditors (R1..R4)
# ============================================================================

@dataclass
class Violation:
    rule: str
    message: str


def audit_r1_u3_quant(raw_code: str) -> List[Violation]:
    """R1: `u3_quant_h512_256t` no-restrict on s_wmax/s_wsum + 3 convergent barriers."""
    code = strip_cpp_comments(raw_code)
    fn = extract_function(code, "u3_quant_h512_256t")
    if fn is None:
        return [Violation("R1.1", "Function definition `u3_quant_h512_256t` not found")]

    viols: List[Violation] = []
    if len(fn.params) != 9:
        viols.append(Violation("R1.1", f"`u3_quant_h512_256t` expected 9 params, got {len(fn.params)}"))
        return viols

    restrict_re = re.compile(r"\b(?:__restrict__|__restrict|restrict)\b")
    for idx, role in ((2, "s_wmax"), (3, "s_wsum")):
        p = fn.params[idx]
        if restrict_re.search(p):
            viols.append(Violation(
                "R1.2",
                f"`u3_quant_h512_256t` param[{idx}] ({role}) MUST NOT carry restrict qualifier: `{p}`",
            ))

    # Extract actual param identifiers for s_wmax / s_wsum / out_shs1 to stay rename-resilient
    def param_ident(pdecl: str, fallback: str) -> str:
        m = re.search(r"([A-Za-z_]\w*)\s*$", pdecl.strip())
        return m.group(1) if m else fallback

    p_wsum = param_ident(fn.params[3], "s_wsum")
    p_shs1 = param_ident(fn.params[8], "out_shs1")

    syncs = find_convergent_top_level_syncs(fn.body)
    m_bmax = re.search(r"\bu4_block_max_256_shfl\s*\(", fn.body)
    m_wsum_wr = re.search(rf"\b{re.escape(p_wsum)}\s*\[[^\]]+\]\s*=", fn.body)
    m_shs1_rd = re.search(rf"\b{re.escape(p_shs1)}\s*=[^;]*\b{re.escape(p_wsum)}\s*\[\s*7\s*\]", fn.body)

    if not m_bmax:
        viols.append(Violation("R1.3", "`u3_quant_h512_256t` missing `u4_block_max_256_shfl` call"))
    if not m_wsum_wr:
        viols.append(Violation("R1.3", f"`u3_quant_h512_256t` missing write to `{p_wsum}[...]`"))
    if not m_shs1_rd:
        viols.append(Violation("R1.3", f"`u3_quant_h512_256t` missing read `{p_shs1} = ... {p_wsum}[7]`"))

    if m_bmax and m_wsum_wr:
        s1 = [p for p in syncs if m_bmax.end() < p < m_wsum_wr.start()]
        if not s1:
            viols.append(Violation(
                "R1.3",
                "`u3_quant_h512_256t` missing top-level convergent `__syncthreads()` after `u4_block_max_256_shfl`",
            ))
    if m_wsum_wr and m_shs1_rd:
        s2 = [p for p in syncs if m_wsum_wr.end() < p < m_shs1_rd.start()]
        if not s2:
            viols.append(Violation(
                "R1.3",
                f"`u3_quant_h512_256t` missing top-level convergent `__syncthreads()` between `{p_wsum}` write and read",
            ))
    if m_shs1_rd:
        s3 = [p for p in syncs if p > m_shs1_rd.end()]
        if not s3:
            viols.append(Violation(
                "R1.3",
                f"`u3_quant_h512_256t` missing trailing convergent `__syncthreads()` after reading `{p_wsum}[7]`",
            ))
    return viols


def audit_r2_fw256_r128(raw_code: str) -> List[Violation]:
    """R2: `imma_u3_moe_decode_down_fw256_r128_inline_q512_kernel` separate s_wmax/s_wsum + SMEM + pad65."""
    code = strip_cpp_comments(raw_code)
    kname = "imma_u3_moe_decode_down_fw256_r128_inline_q512_kernel"
    fn = extract_function(code, kname)
    if fn is None:
        return [Violation("R2.1", f"Kernel `{kname}` not found")]

    viols: List[Violation] = []
    calls = find_function_calls(fn.body, ["u3_quant_h512_256t"])
    if not calls:
        return [Violation("R2.1", f"`{kname}` has no `u3_quant_h512_256t` call site")]

    ana = SmemLayoutAnalyzer(fn.body)
    for _, _, _, args in calls:
        if len(args) != 9:
            viols.append(Violation("R2.1", f"`{kname}` call to `u3_quant_h512_256t` has {len(args)} args, expected 9"))
            continue
        r_sh = ana.resolve_arg(args[1])
        r_wmax = ana.resolve_arg(args[2])
        r_wsum = ana.resolve_arg(args[3])

        aliased, reason = args_alias(r_wmax, r_wsum)
        if aliased:
            viols.append(Violation("R2.2", f"`{kname}` s_wmax/s_wsum alias detected: {reason}"))
        for other_name, r_other in (("s_wmax", r_wmax), ("s_wsum", r_wsum)):
            ov, ov_reason = args_alias(r_sh, r_other)
            if ov:
                viols.append(Violation("R2.2", f"`{kname}` sh/{other_name} overlap: {ov_reason}"))
            if r_other.byte_start is not None and r_other.byte_end is not None:
                if (r_other.byte_end - r_other.byte_start) < 32:
                    viols.append(Violation("R2.2", f"`{kname}` `{other_name}` buffer < 32 B"))
            else:
                viols.append(Violation("R2.2", f"`{kname}` `{other_name}` arg `{r_other.raw_expr}` not backed by declared __shared__ storage"))

        pad_arg = re.sub(r"\s+", "", args[5])
        if pad_arg in ("true", "false", "1", "0"):
            viols.append(Violation("R2.4", f"`{kname}` pad65 MUST discriminate `!is_sh`, got constant `{args[5]}`"))
        elif not re.search(r"is_sh", pad_arg):
            viols.append(Violation("R2.4", f"`{kname}` pad65 arg `{args[5]}` does not depend on `is_sh`"))

    raw_smem = ana.total_raw_smem_bytes()
    if raw_smem < 584:
        viols.append(Violation(
            "R2.3",
            f"`{kname}` raw SMEM={raw_smem} B < 584 B (expected >= 520 + 32 + 32 B after splitting s_wmax/s_wsum)",
        ))
    if raw_smem > 640:
        viols.append(Violation(
            "R2.3",
            f"`{kname}` raw SMEM={raw_smem} B > 640 B (ELF est {raw_smem + MCC_META_OVERHEAD_B} B)",
        ))
    return viols


def audit_r3_down_dedup(raw_code: str) -> List[Violation]:
    """R3: `imma_u3_moe_decode_down_fw256_dedup_rN_inline_q512_kernel` separate s_wmax/s_wsum + 3 KiB cliff."""
    code = strip_cpp_comments(raw_code)
    kname = "imma_u3_moe_decode_down_fw256_dedup_rN_inline_q512_kernel"
    fn = extract_function(code, kname)
    if fn is None:
        return [Violation("R3.1", f"Kernel `{kname}` not found")]

    viols: List[Violation] = []
    calls = find_function_calls(fn.body, ["u3_quant_h512_256t"])
    if len(calls) < 2:
        return [Violation("R3.1", f"`{kname}` expected >= 2 `u3_quant_h512_256t` calls (Shared+Routed), got {len(calls)}")]

    saw_shared_false = False
    saw_routed_true = False

    # Validate layout & non-aliasing across all instantiations R in {2, 4, 8}
    bounds_by_r = {
        2: (1144, 1200, 1732),
        4: (2208, 2250, ELF_SMEM_CLIFF_B),
        8: (2208, 2250, ELF_SMEM_CLIFF_B),
    }
    alias_reported: Set[Tuple[int, str]] = set()

    for r_val, (min_raw, max_raw, max_elf) in bounds_by_r.items():
        ana = SmemLayoutAnalyzer(fn.body, template_env={"R": r_val})
        raw_smem = ana.total_raw_smem_bytes()
        elf_est = raw_smem + MCC_META_OVERHEAD_B
        if raw_smem < min_raw:
            viols.append(Violation(
                "R3.3",
                f"`{kname}<R={r_val}>` raw SMEM={raw_smem} B < {min_raw} B (union likely still aliasing s_wmax/s_wsum!)",
            ))
        if raw_smem > max_raw or elf_est > max_elf:
            viols.append(Violation(
                "R3.3",
                f"`{kname}<R={r_val}>` raw SMEM={raw_smem} B (ELF est {elf_est} B) exceeds cap ({max_raw} B raw / {max_elf} B ELF)",
            ))

        for ci, (_, _, _, args) in enumerate(calls):
            if len(args) != 9:
                if r_val == 2:
                    viols.append(Violation("R3.1", f"`{kname}` call #{ci} has {len(args)} args, expected 9"))
                continue
            r_sh = ana.resolve_arg(args[1])
            r_wmax = ana.resolve_arg(args[2])
            r_wsum = ana.resolve_arg(args[3])

            aliased, reason = args_alias(r_wmax, r_wsum)
            if aliased and (ci, "wmax_wsum") not in alias_reported:
                alias_reported.add((ci, "wmax_wsum"))
                viols.append(Violation("R3.2", f"`{kname}` call #{ci} s_wmax/s_wsum alias: {reason}"))
            for oname, rother in (("s_wmax", r_wmax), ("s_wsum", r_wsum)):
                ov, ov_r = args_alias(r_sh, rother)
                if ov and (ci, f"sh_{oname}") not in alias_reported:
                    alias_reported.add((ci, f"sh_{oname}"))
                    viols.append(Violation("R3.2", f"`{kname}` call #{ci} sh/{oname} overlap: {ov_r}"))
                if r_val == 4:
                    if rother.byte_start is None or rother.byte_end is None:
                        viols.append(Violation("R3.2", f"`{kname}` call #{ci} `{oname}` arg `{rother.raw_expr}` unresolved in __shared__"))
                    elif (rother.byte_end - rother.byte_start) < 32:
                        viols.append(Violation("R3.2", f"`{kname}` call #{ci} `{oname}` span < 32 B"))

            if r_val == 4:
                pad_clean = re.sub(r"\s+", "", args[5])
                sh_clean = re.sub(r"\s+", "", args[1])
                if pad_clean in ("false", "0") and "128" in sh_clean:
                    saw_shared_false = True
                elif pad_clean in ("true", "1") and "130" in sh_clean:
                    saw_routed_true = True

    if not saw_shared_false:
        viols.append(Violation("R3.1", f"`{kname}` missing HAS_SHARED call with `pad65=false` and stride-128 `sh`"))
    if not saw_routed_true:
        viols.append(Violation("R3.1", f"`{kname}` missing Routed call with `pad65=true` and stride-130 `sh`"))
    return viols


def audit_r4_all_quant_calls(raw_code: str, min_expected_calls: int = 1) -> Tuple[List[Violation], int]:
    """R4: Whole-file scan of EVERY `u3_quant_h512_256t` & `u4_quant_h512_256t` call site."""
    code = strip_cpp_comments(raw_code)
    viols: List[Violation] = []
    funcs = extract_all_device_global_functions(code)
    total_calls = 0

    for fn in funcs:
        if fn.name in ("u3_quant_h512_256t", "u4_quant_h512_256t"):
            continue
        calls = find_function_calls(fn.body, ["u3_quant_h512_256t", "u4_quant_h512_256t"])
        if not calls:
            continue
        ana = SmemLayoutAnalyzer(fn.body, template_env={"R": 4})
        for callee, _, _, args in calls:
            total_calls += 1
            expected_n = 9 if callee == "u3_quant_h512_256t" else 7
            if len(args) != expected_n:
                viols.append(Violation(
                    "R4.1",
                    f"In `{fn.name}`: `{callee}` call has {len(args)} args (expected {expected_n})",
                ))
                continue
            r_sh = ana.resolve_arg(args[1])
            r_wmax = ana.resolve_arg(args[2])
            r_wsum = ana.resolve_arg(args[3])

            aliased, reason = args_alias(r_wmax, r_wsum)
            if aliased:
                viols.append(Violation("R4.2", f"In `{fn.name}` calling `{callee}`: s_wmax/s_wsum alias ({reason})"))
            for oname, rother in (("s_wmax", r_wmax), ("s_wsum", r_wsum)):
                ov, ov_r = args_alias(r_sh, rother)
                if ov:
                    viols.append(Violation("R4.2", f"In `{fn.name}` calling `{callee}`: sh/{oname} overlap ({ov_r})"))

    if total_calls < min_expected_calls:
        viols.append(Violation(
            "R4.1",
            f"Whole-file scan found only {total_calls} quant_h512 calls (expected >= {min_expected_calls})",
        ))
    return viols, total_calls


def run_all_static_audits(raw_code: str, min_expected_calls: int = 1) -> Tuple[List[Violation], int]:
    viols: List[Violation] = []
    viols.extend(audit_r1_u3_quant(raw_code))
    viols.extend(audit_r2_fw256_r128(raw_code))
    viols.extend(audit_r3_down_dedup(raw_code))
    r4_viols, call_cnt = audit_r4_all_quant_calls(raw_code, min_expected_calls=min_expected_calls)
    viols.extend(r4_viols)
    return viols, call_cnt


# ============================================================================
# Section 3: Bit-Exact Numerical Oracle & Hardware UB Witness Simulator (R5)
# ============================================================================

def f32(x: float) -> float:
    return struct.unpack("<f", struct.pack("<f", float(x)))[0]


def f32_bits(x: float) -> int:
    return struct.unpack("<I", struct.pack("<f", f32(x)))[0]


def f32_to_f16_bits(x: float) -> int:
    return struct.unpack("<H", struct.pack("<e", f32(x)))[0]


def f16_bits_to_f32(bits: int) -> float:
    return f32(struct.unpack("<e", struct.pack("<H", bits & 0xFFFF))[0])


def rne_int(x: float) -> int:
    xf = f32(x)
    lo = math.floor(xf)
    frac = xf - lo
    if frac < 0.5:
        return int(lo)
    if frac > 0.5:
        return int(lo + 1)
    return int(lo) if (int(lo) & 1) == 0 else int(lo + 1)


def dp4a_u8(a: int, b: int, acc: int) -> int:
    s = acc
    for sh in (0, 8, 16, 24):
        s += ((a >> sh) & 0xFF) * ((b >> sh) & 0xFF)
    return s & 0xFFFFFFFF


def u3_dp12_u4_ref(w0: int, w1: int, w2: int, sx: Sequence[int], xoff: int, acc: int) -> int:
    ks = (
        w0 & 0x07070707,
        (w0 >> 3) & 0x07070707,
        ((w0 >> 6) & 0x03030303) | ((w1 << 2) & 0x04040404),
        (w1 >> 1) & 0x07070707,
        (w1 >> 4) & 0x07070707,
        ((w1 >> 7) & 0x01010101) | ((w2 << 1) & 0x06060606),
        (w2 >> 2) & 0x07070707,
        (w2 >> 5) & 0x07070707,
    )
    for i, k in enumerate(ks):
        acc = dp4a_u8(k, sx[xoff + i], acc)
    return acc


def pack_u3_group256(src: Sequence[float]) -> Tuple[List[int], int]:
    assert len(src) == 256
    amax = max(abs(f32(v)) for v in src)
    u = [3] * 256
    wsum = 256 * 3
    sc_h = 0
    if amax > 0.0:
        sc_exact = f32(amax / 7.0)
        sc_h = f32_to_f16_bits(sc_exact)
        sc_q = f16_bits_to_f32(sc_h)
        if sc_q > 0.0:
            inv2 = f32(0.5 / sc_exact)
            wsum = 0
            for i in range(256):
                q = int(math.floor(f32(f32(src[i]) * inv2) + 4.0))
                q = 0 if q < 0 else (7 if q > 7 else q)
                u[i] = q
                wsum += q
        else:
            sc_h = 0
    w24: List[int] = []
    for c in range(8):
        p = u[c * 32:(c + 1) * 32]
        w0 = w1 = w2 = 0
        for b in range(4):
            u0, u1, u2, u3 = p[b], p[4 + b], p[8 + b], p[12 + b]
            u4, u5, u6, u7 = p[16 + b], p[20 + b], p[24 + b], p[28 + b]
            b0 = u0 | (u1 << 3) | ((u2 & 3) << 6)
            b1 = (u2 >> 2) | (u3 << 1) | (u4 << 4) | ((u5 & 1) << 7)
            b2 = (u5 >> 1) | (u6 << 2) | (u7 << 5)
            w0 |= b0 << (8 * b)
            w1 |= b1 << (8 * b)
            w2 |= b2 << (8 * b)
        w24.extend([w0, w1, w2])
    return w24, (sc_h & 0xFFFF) | ((wsum & 0xFFFF) << 16)


def unpack_u3_group256(w24: Sequence[int]) -> List[int]:
    """Unpack 24 uint32 words back into 256 unsigned 3-bit integers in natural K-order."""
    out = [0] * 256
    for c in range(8):
        w0, w1, w2 = w24[c * 3], w24[c * 3 + 1], w24[c * 3 + 2]
        ks = (
            w0 & 0x07070707,
            (w0 >> 3) & 0x07070707,
            ((w0 >> 6) & 0x03030303) | ((w1 << 2) & 0x04040404),
            (w1 >> 1) & 0x07070707,
            (w1 >> 4) & 0x07070707,
            ((w1 >> 7) & 0x01010101) | ((w2 << 1) & 0x06060606),
            (w2 >> 2) & 0x07070707,
            (w2 >> 5) & 0x07070707,
        )
        for grp_idx, kw in enumerate(ks):
            for b in range(4):
                out[c * 32 + grp_idx * 4 + b] = (kw >> (8 * b)) & 0xFF
    return out


def pack_u4_row512(src: Sequence[float]) -> Tuple[List[int], float, int]:
    """Pack a 512-element row into Contig64 U4 nibbles (4 tiles x 4 k4 x uint4 = 64 words)."""
    assert len(src) == 512
    amax = max(abs(f32(v)) for v in src)
    sc = f32(amax / 7.5) if amax > 0.0 else 0.0
    inv = f32(7.5 / amax) if amax > 0.0 else 0.0
    q = [8] * 512
    if amax > 0.0:
        for i in range(512):
            qi = int(math.floor(f32(f32(src[i]) * inv) + 8.5))
            q[i] = 0 if qi < 0 else (15 if qi > 15 else qi)
    wsum = sum(q)
    # Match layout read by `imma_u3_moe_decode_down_fw256_*` shared path:
    # For kt in 0..3, k4 in 0..3, uint4 {x,y,z,w} holds pairs at sh[kt*32 + k4 + {0,4, 8,12, 16,20, 24,28}].
    words_u4: List[int] = []
    for kt in range(4):
        for k4 in range(4):
            for lane_w in range(4):
                lo_word_idx = kt * 32 + k4 + lane_w * 8
                hi_word_idx = lo_word_idx + 4
                packed = 0
                for b in range(4):
                    lo_nib = q[lo_word_idx * 4 + b] & 0xF
                    hi_nib = q[hi_word_idx * 4 + b] & 0xF
                    packed |= (lo_nib | (hi_nib << 4)) << (8 * b)
                words_u4.append(packed)
    return words_u4, sc, wsum


def sim_u3_quant_h512_256t(
    h_row: Sequence[float],
    pad65: bool,
    ub_fault: str = "none",
) -> Tuple[List[int], float, int, int]:
    """Bit-exact simulator of `u3_quant_h512_256t` with optional NoAlias UB fault injection."""
    assert len(h_row) == 512
    h32 = [f32(v) for v in h_row]
    # Per-warp max stored in s_wmax[0..7] (each warp = 32 threads = 64 floats)
    s_wmax = [max(abs(v) for v in h32[w * 64:(w + 1) * 64]) for w in range(8)]
    row_amax = max(s_wmax)
    hsc = f32(row_amax * f32(1.0 / 127.0)) if row_amax > 0.0 else f32(0.0)
    hinv = f32(127.0 / row_amax) if row_amax > 0.0 else f32(0.0)

    sh = [0] * (130 if pad65 else 128)
    s_wsum = [0] * 8

    for tid in range(0, 256, 2):
        # Thread tid and tid+1 form a 4-byte uint32 word
        vals = [h32[tid * 2], h32[tid * 2 + 1], h32[(tid + 1) * 2], h32[(tid + 1) * 2 + 1]]
        us = []
        for v in vals:
            if row_amax > 0.0:
                q = max(-127, min(127, rne_int(f32(v * hinv))))
                us.append(q + 128)
            else:
                us.append(128)
        word = us[0] | (us[1] << 8) | (us[2] << 16) | (us[3] << 24)
        word_idx = tid >> 1
        dst_idx = ((tid >> 7) * 65 + (word_idx & 63)) if pad65 else word_idx
        sh[dst_idx] = word
        s_wsum[tid >> 5] += sum(us)

    # Optional UB fault injection: NoAlias reordered load reads float bit-pattern from s_wmax
    if ub_fault == "all_warps_wmax_bits":
        s_wsum = [f32_bits(x) for x in s_wmax]
    elif ub_fault == "g0_warps_wmax_bits":
        for w in range(4):
            s_wsum[w] = f32_bits(s_wmax[w])
    elif ub_fault == "single_0x40600000":
        s_wsum[0] = 0x40600000
    elif ub_fault != "none":
        raise ValueError(f"unknown ub_fault: {ub_fault}")

    shs0 = (s_wsum[0] + s_wsum[1] + s_wsum[2] + s_wsum[3]) & 0xFFFFFFFF
    shs1 = (s_wsum[4] + s_wsum[5] + s_wsum[6] + s_wsum[7]) & 0xFFFFFFFF
    return sh, hsc, shs0, shs1


def sim_u3_down_row_kernel(
    h_row: Sequence[float],
    w24_g0: Sequence[int],
    meta_g0: int,
    w24_g1: Sequence[int],
    meta_g1: int,
    pad65_quant: bool = True,
    ub_fault: str = "none",
) -> float:
    """Bit-exact simulator of U3_g256 MoE down output for one output row (2 groups x 256)."""
    sh, hsc, shs0, shs1 = sim_u3_quant_h512_256t(h_row, pad65=pad65_quant, ub_fault=ub_fault)
    # If pad65_quant was erroneously False while reader uses k2*65 stride, zero-extend buffer
    sh_read = sh + [0, 0] if len(sh) < 130 else sh
    partial: List[float] = []
    for k2, (w24, meta, shs_k) in enumerate(((w24_g0, meta_g0, shs0), (w24_g1, meta_g1, shs1))):
        acc = 0
        for ch in range(8):
            acc = u3_dp12_u4_ref(
                w24[ch * 3], w24[ch * 3 + 1], w24[ch * 3 + 2],
                sh_read, k2 * 65 + ch * 8, acc,
            )
        wsc = f16_bits_to_f32(meta & 0xFFFF)
        w_bias = (meta >> 16) << 8
        signed = ((acc << 1) - w_bias - (shs_k * 7) + 256 * 896) & 0xFFFFFFFF
        if signed >= 0x80000000:
            signed -= 0x100000000
        partial.append(f32(f32(signed) * wsc))
    return f32(f32(partial[0] + partial[1]) * hsc)


def ref_u3_down_row_math(
    h_row: Sequence[float],
    w24_g0: Sequence[int],
    meta_g0: int,
    w24_g1: Sequence[int],
    meta_g1: int,
) -> float:
    """Independent algebraic reference: sum_{k2} (sum_i (2*u_w[i]-7)*(u_x[i]-128)) * wsc * hsc."""
    # Exact algebraic expansion matches `((acc<<1) - (wsum<<8) - shs_k*7 + 256*896)` when wsum==sum(u_w),
    # and generalizes to explicit `meta >> 16` when testing custom meta (like test_u3_split.mu).
    h32 = [f32(v) for v in h_row]
    amax = max(abs(v) for v in h32)
    hsc = f32(amax * f32(1.0 / 127.0)) if amax > 0.0 else f32(0.0)
    hinv = f32(127.0 / amax) if amax > 0.0 else f32(0.0)
    ux = [
        (max(-127, min(127, rne_int(f32(v * hinv)))) + 128) if amax > 0.0 else 128
        for v in h32
    ]
    part = []
    for k2, (w24, meta) in enumerate(((w24_g0, meta_g0), (w24_g1, meta_g1))):
        uw = unpack_u3_group256(w24)
        ux_g = ux[k2 * 256:(k2 + 1) * 256]
        dot_uw_ux = sum(a * b for a, b in zip(uw, ux_g))
        wsum_meta = meta >> 16
        xsum = sum(ux_g)
        # Note: sum((2*uw - 7)*(ux - 128)) = 2*dot - 256*sum(uw) - 7*sum(ux) + 256*7*128
        signed = (2 * dot_uw_ux) - (256 * wsum_meta) - (7 * xsum) + (256 * 896)
        part.append(f32(f32(signed) * f16_bits_to_f32(meta & 0xFFFF)))
    return f32(f32(part[0] + part[1]) * hsc)


def sim_u4_shared_row_kernel(
    h_row: Sequence[float],
    words_u4: Sequence[int],
    wd_sc: float,
    wd_sum: int,
    sh_d_scale: float,
) -> float:
    """Bit-exact simulator of U4 Shared Expert branch (`pad65=false`, `hsu = shs0 + shs1`)."""
    sh, hsc, shs0, shs1 = sim_u3_quant_h512_256t(h_row, pad65=False)
    hsu = (shs0 + shs1) & 0xFFFFFFFF
    acc = 0
    for kt in range(4):
        for k4 in range(4):
            base_w = (kt * 4 + k4) * 4
            ko = kt * 32 + k4
            for lane_w in range(4):
                ww = words_u4[base_w + lane_w]
                lo = ww & 0x0F0F0F0F
                hi = (ww >> 4) & 0x0F0F0F0F
                acc = dp4a_u8(lo, sh[ko + lane_w * 8], acc)
                acc = dp4a_u8(hi, sh[ko + lane_w * 8 + 4], acc)
    sd = (acc - (wd_sum << 7) - (hsu << 3) + (512 << 10)) & 0xFFFFFFFF
    if sd >= 0x80000000:
        sd -= 0x100000000
    return f32(f32(sd) * f32(f32(wd_sc * sh_d_scale) * hsc))


def sim_dedup_dispatch_rN(
    R: int,
    n: int,
    d_ids: Sequence[int],
    h_buf: Sequence[Sequence[float]],
    expert_weights: Dict[int, Tuple[List[int], int, List[int], int]],
    sh_h_buf: Optional[Sequence[Sequence[float]]] = None,
    sh_weight: Optional[Tuple[List[int], float, int, float]] = None,
) -> Tuple[List[Optional[float]], List[float]]:
    """Exact simulator of `imma_u3_moe_decode_down_fw256_dedup_rN_inline_q512_kernel` for 1 output col."""
    assert R in (2, 4, 8) and 1 <= n <= R
    kSubR = 2 if R == 2 else 4
    rr = n * 8
    assert len(d_ids) == rr
    d_out: List[Optional[float]] = [None] * rr

    # Routed blocks a in 0..rr-1 (exact dedup & chunking semantics)
    for a in range(rr):
        tok = a >> 3
        slot = a & 7
        eid = d_ids[a]
        if eid < 0 or eid not in expert_weights:
            continue
        first_in_tok = all(d_ids[tok * 8 + s] != eid for s in range(slot))
        if first_in_tok:
            if any(d_ids[idx] == eid for idx in range(tok * 8)):
                continue  # Deduplicated by an earlier token's owner CTA
            dsts = [a]
            for tn in range(tok + 1, n):
                for s in range(8):
                    if d_ids[tn * 8 + s] == eid:
                        dsts.append(tn * 8 + s)
                        break
        else:
            dsts = [a]

        w24_g0, meta_g0, w24_g1, meta_g1 = expert_weights[eid]
        tot_cnt = len(dsts)
        for off in range(0, tot_cnt, kSubR):
            m_sub = min(kSubR, tot_cnt - off)
            # Phase 2A: quantize m_sub rows into sm.w.sh + mi * 130 (independent s_wmax/s_wsum!)
            sh_chunks = []
            for mi in range(m_sub):
                dst_mi = dsts[off + mi]
                sh_chunks.append(sim_u3_quant_h512_256t(h_buf[dst_mi], pad65=True))
            # Phase 2B: compute all m_sub rows reusing loaded weights once
            for mi in range(m_sub):
                dst_mi = dsts[off + mi]
                sh, hsc, shs0, shs1 = sh_chunks[mi]
                parts = []
                for k2, (w24, meta, shs_k) in enumerate(((w24_g0, meta_g0, shs0), (w24_g1, meta_g1, shs1))):
                    acc = 0
                    for ch in range(8):
                        acc = u3_dp12_u4_ref(
                            w24[ch * 3], w24[ch * 3 + 1], w24[ch * 3 + 2],
                            sh, k2 * 65 + ch * 8, acc,
                        )
                    wsc = f16_bits_to_f32(meta & 0xFFFF)
                    w_bias = (meta >> 16) << 8
                    signed = ((acc << 1) - w_bias - (shs_k * 7) + 256 * 896) & 0xFFFFFFFF
                    if signed >= 0x80000000:
                        signed -= 0x100000000
                    parts.append(f32(f32(signed) * wsc))
                d_out[dst_mi] = f32(f32(parts[0] + parts[1]) * hsc)

    sh_out: List[float] = []
    if sh_h_buf is not None and sh_weight is not None:
        words_u4, wd_sc, wd_sum, sh_d_scale = sh_weight
        sh_out = [0.0] * n
        for off in range(0, n, kSubR):
            m_sub = min(kSubR, n - off)
            for mi in range(m_sub):
                tk = off + mi
                sh_out[tk] = sim_u4_shared_row_kernel(sh_h_buf[tk], words_u4, wd_sc, wd_sum, sh_d_scale)
    return d_out, sh_out


# ============================================================================
# Section 4: Closed-Loop Meta-QA Fixtures (2 Heterogeneous Styles + 22 Mutants)
# ============================================================================

GOLDEN_STYLE_A = r"""
// Wave M10-M3 Style A (mirrors live imma_u4_experts.hip; decoy comment mentions __restrict__ & union rw)
__device__ __forceinline__ void u4_quant_h512_256t(const float* __restrict__ h_row_ptr,
                                                   uint32_t* __restrict__ sh,
                                                   float* __restrict__ s_wmax,
                                                   uint32_t* __restrict__ s_wsum,
                                                   int tid,
                                                   float& out_hsc,
                                                   uint32_t& out_hsu) {
    out_hsc = h_row_ptr[tid];
    out_hsu = sh[tid & 127] + uint32_t(s_wmax[0]) + s_wsum[0];
}

// Note: never put s_wmax and s_wsum in a union rw under __restrict__!
__device__ __forceinline__ void u3_quant_h512_256t(const float* __restrict__ h_row_ptr,
                                                   uint32_t* __restrict__ sh,
                                                   float* s_wmax,
                                                   uint32_t* s_wsum,
                                                   int tid,
                                                   bool pad65,
                                                   float& out_hsc,
                                                   uint32_t& out_shs0,
                                                   uint32_t& out_shs1) {
    const float row_amax = u4_block_max_256_shfl(h_row_ptr[tid], s_wmax);
    __syncthreads();
    out_hsc = (row_amax > 0.0f) ? (row_amax * (1.0f / 127.0f)) : 0.0f;
    if ((tid & 1) == 0) sh[pad65 ? ((tid >> 7) * 65 + ((tid >> 1) & 63)) : (tid >> 1)] = 0x80808080u;
    uint32_t lsum = 256u;
    if ((tid & 31) == 0) s_wsum[tid >> 5] = lsum;
    __syncthreads();
    out_shs0 = (s_wsum[0] + s_wsum[1]) + (s_wsum[2] + s_wsum[3]);
    out_shs1 = (s_wsum[4] + s_wsum[5]) + (s_wsum[6] + s_wsum[7]);
    __syncthreads();
}

template <bool HAS_SHARED>
__global__ void u4_down_caller_sample_kernel(const float* h_row_ptr, int tid) {
    __shared__ uint32_t sh[128];
    __shared__ float s_wmax[8];
    __shared__ uint32_t s_wsum[8];
    float hsc = 0.0f;
    uint32_t hsu = 0u;
    u4_quant_h512_256t(h_row_ptr, sh, s_wmax, s_wsum, tid, hsc, hsu);
}

template <bool HAS_SHARED>
__global__ void __launch_bounds__(256, 4)
imma_u3_moe_decode_down_fw256_r128_inline_q512_kernel(const float* __restrict__ h_row_ptr, int tid, bool is_sh) {
    __shared__ uint32_t sh[130];
    __shared__ float s_wmax[8];
    __shared__ uint32_t s_wsum[8];

    float hsc = 0.0f;
    uint32_t shs0 = 0u, shs1 = 0u;
    u3_quant_h512_256t(h_row_ptr, sh, s_wmax, s_wsum, tid, !is_sh, hsc, shs0, shs1);
}

template <int R, bool HAS_SHARED>
__global__ void __launch_bounds__(256, (R == 2) ? 4 : 3)
imma_u3_moe_decode_down_fw256_dedup_rN_inline_q512_kernel(const float* __restrict__ h_buf,
                                                          const float* __restrict__ sh_h_buf,
                                                          int tid, bool is_sh, int mi, int dst_mi) {
    static_assert(R == 2 || R == 4 || R == 8);
    constexpr int kSubR = (R == 2) ? 2 : 4;
    constexpr int kMaxSlots = R * 8;
    __shared__ union {
        int32_t s_ti[kMaxSlots];
        struct {
            uint32_t sh[kSubR * 130];
            float s_wmax[8];
            uint32_t s_wsum[8];
            float hsc[kSubR];
            uint32_t shs[kSubR * 2];
        } w;
    } sm;
    __shared__ uint32_t s_park[4];

    if constexpr (HAS_SHARED) {
        if (is_sh) {
            float hsc = 0.0f;
            uint32_t shs0 = 0u, shs1 = 0u;
            u3_quant_h512_256t(sh_h_buf, sm.w.sh + mi * 128, sm.w.s_wmax, sm.w.s_wsum,
                               tid, /*pad65=*/false, hsc, shs0, shs1);
            return;
        }
    }
    float hsc = 0.0f;
    uint32_t shs0 = 0u, shs1 = 0u;
    u3_quant_h512_256t(h_buf + size_t(dst_mi) * 512u,
                       sm.w.sh + mi * 130, sm.w.s_wmax, sm.w.s_wsum,
                       tid, /*pad65=*/true, hsc, shs0, shs1);
}
"""

GOLDEN_STYLE_B = r"""
// Wave M10-M3 Style B (heterogeneous legal C++: renamed vars, struct wrapper, unsigned int, ternary pad65)
__device__ __forceinline__ void u4_quant_h512_256t(const float* h_in,
                                                   unsigned int* sh_q,
                                                   float* warp_max_buf,
                                                   unsigned int* warp_sum_buf,
                                                   int lane_id,
                                                   float& scale_out,
                                                   unsigned int& sum_out) {
    scale_out = h_in[lane_id];
    sum_out = sh_q[lane_id & 127] + warp_sum_buf[0] + unsigned(warp_max_buf[0]);
}

__device__ __forceinline__ void u3_quant_h512_256t(const float* __restrict__ src_row,
                                                   unsigned int* __restrict__ sh_act,
                                                   float* sh_warp_max,
                                                   unsigned int* sh_warp_sum,
                                                   int lane,
                                                   bool use_pad65,
                                                   float& scale_out,
                                                   unsigned int& g0_sum,
                                                   unsigned int& g1_sum) {
    const float amax = u4_block_max_256_shfl(src_row[lane], sh_warp_max);
    __syncthreads();
    scale_out = amax;
    if ((lane & 31) == 0) sh_warp_sum[lane >> 5] = 256u;
    __syncthreads();
    g0_sum = (sh_warp_sum[0] + sh_warp_sum[1]) + (sh_warp_sum[2] + sh_warp_sum[3]);
    g1_sum = (sh_warp_sum[4] + sh_warp_sum[5]) + (sh_warp_sum[6] + sh_warp_sum[7]);
    __syncthreads();
}

__global__ void u4_alt_caller_kernel(const float* p, int tid) {
    __shared__ struct {
        unsigned int qbuf[128];
        float max_arr[8];
        unsigned int sum_arr[8];
    } st;
    float sc = 0.0f;
    unsigned int su = 0u;
    u4_quant_h512_256t(p, &st.qbuf[0], &st.max_arr[0], &st.sum_arr[0], tid, sc, su);
}

template <bool HAS_SHARED>
__global__ void __launch_bounds__(256, 4)
imma_u3_moe_decode_down_fw256_r128_inline_q512_kernel(const float* p, int tid, bool is_sh) {
    __shared__ struct {
        unsigned int sh_act[130];
        float sh_warp_max[8];
        unsigned int sh_warp_sum[8];
    } blk_sm;
    float hsc = 0.0f;
    unsigned int s0 = 0u, s1 = 0u;
    u3_quant_h512_256t(p, blk_sm.sh_act, blk_sm.sh_warp_max, blk_sm.sh_warp_sum,
                       tid, is_sh ? false : true, hsc, s0, s1);
}

template <int R, bool HAS_SHARED>
__global__ void __launch_bounds__(256, (R == 2) ? 4 : 3)
imma_u3_moe_decode_down_fw256_dedup_rN_inline_q512_kernel(const float* h_buf,
                                                          const float* sh_h_buf,
                                                          int tid, bool is_sh, int mi) {
    const int kSubR = (R == 2) ? 2 : 4;
    const int kMaxSlots = R * 8;
    __shared__ union {
        int32_t route_ids[kMaxSlots];
        struct {
            unsigned int act_buf[kSubR * 130];
            float warp_max[8];
            unsigned int warp_sum[8];
            float row_sc[kSubR];
            unsigned int row_sum[kSubR * 2];
        } quant_work;
    } smem_u;
    __shared__ unsigned int park_meta[4];

    if constexpr (HAS_SHARED) {
        if (is_sh) {
            float sc = 0.0f;
            unsigned int s0 = 0u, s1 = 0u;
            u3_quant_h512_256t(sh_h_buf, &smem_u.quant_work.act_buf[mi * 128],
                               smem_u.quant_work.warp_max, smem_u.quant_work.warp_sum,
                               tid, false, sc, s0, s1);
            return;
        }
    }
    float sc = 0.0f;
    unsigned int s0 = 0u, s1 = 0u;
    u3_quant_h512_256t(h_buf, smem_u.quant_work.act_buf + mi * 130,
                       &smem_u.quant_work.warp_max[0], &smem_u.quant_work.warp_sum[0],
                       tid, true, sc, s0, s1);
}
"""


def _sub_once(src: str, old: str, new: str) -> str:
    assert old in src, f"Mutator anchor not found: {old!r}"
    return src.replace(old, new, 1)


@dataclass(frozen=True)
class MutantSpec:
    mutant_id: str
    expected_rule: str
    mutate: Callable[[str], str]


MUTANT_SPECS: Tuple[MutantSpec, ...] = (
    # --- R1 Mutants (7) ---
    MutantSpec(
        "M01_r1_restrict_both", "R1.2",
        lambda s: _sub_once(
            s,
            "float* s_wmax,\n                                                   uint32_t* s_wsum,",
            "float* __restrict__ s_wmax,\n                                                   uint32_t* __restrict__ s_wsum,",
        ),
    ),
    MutantSpec(
        "M02_r1_restrict_wmax_only", "R1.2",
        lambda s: _sub_once(s, "float* s_wmax,", "float* __restrict__ s_wmax,"),
    ),
    MutantSpec(
        "M03_r1_restrict_wsum_short", "R1.2",
        lambda s: _sub_once(s, "uint32_t* s_wsum,", "uint32_t* __restrict s_wsum,"),
    ),
    MutantSpec(
        "M04_r1_drop_sync_after_wmax", "R1.3",
        lambda s: _sub_once(
            s,
            "const float row_amax = u4_block_max_256_shfl(h_row_ptr[tid], s_wmax);\n    __syncthreads();",
            "const float row_amax = u4_block_max_256_shfl(h_row_ptr[tid], s_wmax);",
        ),
    ),
    MutantSpec(
        "M05_r1_drop_sync_before_read_wsum", "R1.3",
        lambda s: _sub_once(
            s,
            "if ((tid & 31) == 0) s_wsum[tid >> 5] = lsum;\n    __syncthreads();",
            "if ((tid & 31) == 0) s_wsum[tid >> 5] = lsum;",
        ),
    ),
    MutantSpec(
        "M06_r1_drop_trailing_sync", "R1.3",
        lambda s: _sub_once(
            s,
            "out_shs1 = (s_wsum[4] + s_wsum[5]) + (s_wsum[6] + s_wsum[7]);\n    __syncthreads();",
            "out_shs1 = (s_wsum[4] + s_wsum[5]) + (s_wsum[6] + s_wsum[7]);",
        ),
    ),
    MutantSpec(
        "M07_r1_divergent_sync_in_if", "R1.3",
        lambda s: _sub_once(
            s,
            "const float row_amax = u4_block_max_256_shfl(h_row_ptr[tid], s_wmax);\n    __syncthreads();",
            "const float row_amax = u4_block_max_256_shfl(h_row_ptr[tid], s_wmax);\n    if (pad65) __syncthreads();",
        ),
    ),
    # --- R2 Mutants (5) ---
    MutantSpec(
        "M08_r2_union_rw_kept", "R2.2",
        lambda s: _sub_once(
            s,
            "__shared__ uint32_t sh[130];\n    __shared__ float s_wmax[8];\n    __shared__ uint32_t s_wsum[8];\n\n    float hsc = 0.0f;\n    uint32_t shs0 = 0u, shs1 = 0u;\n    u3_quant_h512_256t(h_row_ptr, sh, s_wmax, s_wsum, tid, !is_sh, hsc, shs0, shs1);",
            "__shared__ uint32_t sh[130];\n    __shared__ union { float s_wmax[8]; uint32_t s_wsum[8]; } rw;\n\n    float hsc = 0.0f;\n    uint32_t shs0 = 0u, shs1 = 0u;\n    u3_quant_h512_256t(h_row_ptr, sh, rw.s_wmax, rw.s_wsum, tid, !is_sh, hsc, shs0, shs1);",
        ),
    ),
    MutantSpec(
        "M09_r2_anon_union_rename", "R2.2",
        lambda s: _sub_once(
            s,
            "__shared__ uint32_t sh[130];\n    __shared__ float s_wmax[8];\n    __shared__ uint32_t s_wsum[8];\n\n    float hsc = 0.0f;\n    uint32_t shs0 = 0u, shs1 = 0u;\n    u3_quant_h512_256t(h_row_ptr, sh, s_wmax, s_wsum, tid, !is_sh, hsc, shs0, shs1);",
            "__shared__ uint32_t sh[130];\n    __shared__ union { float a[8]; uint32_t b[8]; } tmp_u;\n\n    float hsc = 0.0f;\n    uint32_t shs0 = 0u, shs1 = 0u;\n    u3_quant_h512_256t(h_row_ptr, sh, tmp_u.a, tmp_u.b, tid, !is_sh, hsc, shs0, shs1);",
        ),
    ),
    MutantSpec(
        "M10_r2_cast_same_array", "R2.2",
        lambda s: _sub_once(
            s,
            "u3_quant_h512_256t(h_row_ptr, sh, s_wmax, s_wsum, tid, !is_sh, hsc, shs0, shs1);",
            "u3_quant_h512_256t(h_row_ptr, sh, s_wmax, reinterpret_cast<uint32_t*>(s_wmax), tid, !is_sh, hsc, shs0, shs1);",
        ),
    ),
    MutantSpec(
        "M11_r2_pad65_hardcoded_true", "R2.4",
        lambda s: _sub_once(
            s,
            "u3_quant_h512_256t(h_row_ptr, sh, s_wmax, s_wsum, tid, !is_sh, hsc, shs0, shs1);",
            "u3_quant_h512_256t(h_row_ptr, sh, s_wmax, s_wsum, tid, true, hsc, shs0, shs1);",
        ),
    ),
    MutantSpec(
        "M12_r2_smem_bloat", "R2.3",
        lambda s: _sub_once(
            s,
            "__shared__ uint32_t sh[130];\n    __shared__ float s_wmax[8];",
            "__shared__ uint32_t sh[130];\n    __shared__ float s_wmax[128];",
        ),
    ),
    # --- R3 Mutants (6) ---
    MutantSpec(
        "M13_r3_inner_union_rw_kept", "R3.2",
        lambda s: _sub_once(
            _sub_once(
                _sub_once(
                    s,
                    "float s_wmax[8];\n            uint32_t s_wsum[8];",
                    "union { float s_wmax[8]; uint32_t s_wsum[8]; } rw;",
                ),
                "sm.w.s_wmax, sm.w.s_wsum,",
                "sm.w.rw.s_wmax, sm.w.rw.s_wsum,",
            ),
            "sm.w.s_wmax, sm.w.s_wsum,",
            "sm.w.rw.s_wmax, sm.w.rw.s_wsum,",
        ),
    ),
    MutantSpec(
        "M14_r3_anon_inner_union", "R3.2",
        lambda s: _sub_once(
            s,
            "float s_wmax[8];\n            uint32_t s_wsum[8];",
            "union { float s_wmax[8]; uint32_t s_wsum[8]; };",
        ),
    ),
    MutantSpec(
        "M15_r3_cast_alias_in_routed_only", "R3.2",
        lambda s: _sub_once(
            s,
            "sm.w.sh + mi * 130, sm.w.s_wmax, sm.w.s_wsum,",
            "sm.w.sh + mi * 130, sm.w.s_wmax, (uint32_t*)sm.w.s_wmax,",
        ),
    ),
    MutantSpec(
        "M16_r3_routed_pad65_false", "R3.1",
        lambda s: _sub_once(
            s,
            "tid, /*pad65=*/true, hsc, shs0, shs1);",
            "tid, /*pad65=*/false, hsc, shs0, shs1);",
        ),
    ),
    MutantSpec(
        "M17_r3_outer_union_broken_over_cap", "R3.3",
        lambda s: _sub_once(
            s,
            "__shared__ union {\n        int32_t s_ti[kMaxSlots];",
            "__shared__ struct {\n        int32_t s_ti[kMaxSlots];",
        ),
    ),
    MutantSpec(
        "M18_r3_extra_smem_over_3kb_cliff", "R3.3",
        lambda s: _sub_once(
            s,
            "__shared__ uint32_t s_park[4];",
            "__shared__ uint32_t s_park[4];\n    __shared__ uint32_t extra_pad[256];",
        ),
    ),
    # --- R4 Mutants (4) ---
    MutantSpec(
        "M19_r4_u4_quant_union_alias", "R4.2",
        lambda s: _sub_once(
            s,
            "__shared__ uint32_t sh[128];\n    __shared__ float s_wmax[8];\n    __shared__ uint32_t s_wsum[8];\n    float hsc = 0.0f;\n    uint32_t hsu = 0u;\n    u4_quant_h512_256t(h_row_ptr, sh, s_wmax, s_wsum, tid, hsc, hsu);",
            "__shared__ uint32_t sh[128];\n    __shared__ union { float s_wmax[8]; uint32_t s_wsum[8]; } u4rw;\n    float hsc = 0.0f;\n    uint32_t hsu = 0u;\n    u4_quant_h512_256t(h_row_ptr, sh, u4rw.s_wmax, u4rw.s_wsum, tid, hsc, hsu);",
        ),
    ),
    MutantSpec(
        "M20_r4_u4_quant_c_cast_alias", "R4.2",
        lambda s: _sub_once(
            s,
            "u4_quant_h512_256t(h_row_ptr, sh, s_wmax, s_wsum, tid, hsc, hsu);",
            "u4_quant_h512_256t(h_row_ptr, sh, s_wmax, (uint32_t*)s_wmax, tid, hsc, hsu);",
        ),
    ),
    MutantSpec(
        "M21_r4_local_ptr_alias", "R4.2",
        lambda s: _sub_once(
            s,
            "u4_quant_h512_256t(h_row_ptr, sh, s_wmax, s_wsum, tid, hsc, hsu);",
            "uint32_t* sneaky_sum = reinterpret_cast<uint32_t*>(s_wmax);\n    u4_quant_h512_256t(h_row_ptr, sh, s_wmax, sneaky_sum, tid, hsc, hsu);",
        ),
    ),
    MutantSpec(
        "M22_r4_sh_overlaps_wmax", "R4.2",
        lambda s: _sub_once(
            s,
            "__shared__ uint32_t sh[128];\n    __shared__ float s_wmax[8];\n    __shared__ uint32_t s_wsum[8];\n    float hsc = 0.0f;\n    uint32_t hsu = 0u;\n    u4_quant_h512_256t(h_row_ptr, sh, s_wmax, s_wsum, tid, hsc, hsu);",
            "__shared__ union { uint32_t sh[128]; float s_wmax[8]; } bad_u;\n    __shared__ uint32_t s_wsum[8];\n    float hsc = 0.0f;\n    uint32_t hsu = 0u;\n    u4_quant_h512_256t(h_row_ptr, bad_u.sh, bad_u.s_wmax, s_wsum, tid, hsc, hsu);",
        ),
    ),
)


# ============================================================================
# Section 5: Algorithm G Table-Driven CCT & Unittest Suite
# ============================================================================

@dataclass(frozen=True)
class CctRow:
    case_id: str
    req_subset: str         # Ordered subset of {P=pad65, Z=zero_row, D=dedup_chunk, S=shared_u4, A=noalias}
    family: str             # 'hw_probe' | 'fw256_r128' | 'dedup'
    R: int
    n: int
    regime: str             # 'sin21_0x33' | 'random' | 'zero' | 'ties' | 'mixed_zero_extreme'
    ub_fault: str           # 'none' | 'all_warps_wmax_bits' | 'g0_warps_wmax_bits' | 'single_0x40600000'
    pad65_override: Optional[bool]
    has_shared: bool
    dup_mode: str           # 'none' | 'all_same' | 'partial_with_neg1_and_same_tok_dup' | 'all_distinct'
    expected_outcome: str   # 'exact_0ulp' | 'hw_clean_1103' | 'hw_ub_neg377k' | 'hw_ub_neg188k' | 'ub_gt_1e6' | 'pad65_corrupt'


CCT_TABLE: Tuple[CctRow, ...] = (
    # Error-prone & Hardware UB Counterexample Witnesses FIRST
    CctRow("C01_hw_clean_sin21_0x33",      "P,A",       "hw_probe",   1, 1, "sin21_0x33",         "none",                True,  False, "none",                              "hw_clean_1103"),
    CctRow("C02_hw_ub_8warp_neg377k",      "P,!A",      "hw_probe",   1, 1, "sin21_0x33",         "all_warps_wmax_bits", True,  False, "none",                              "hw_ub_neg377k"),
    CctRow("C03_hw_ub_4warp_neg188k",      "P,!A",      "hw_probe",   1, 1, "sin21_0x33",         "g0_warps_wmax_bits",  True,  False, "none",                              "hw_ub_neg188k"),
    CctRow("C04_ub_single_0x40600000",     "P,!A",      "hw_probe",   1, 1, "sin21_0x33",         "single_0x40600000",   True,  False, "none",                              "ub_gt_1e6"),
    CctRow("C05_pad65_stride_mismatch",    "!P,A",      "hw_probe",   1, 1, "sin21_0x33",         "none",                False, False, "none",                              "pad65_corrupt"),
    # fw256_r128 clean regimes (Routed U3 + Shared U4 + zero-row + ties-to-even)
    CctRow("C06_r128_routed_random",       "P,A",       "fw256_r128", 1, 1, "random",             "none",                True,  False, "none",                              "exact_0ulp"),
    CctRow("C07_r128_shared_u4_random",    "P,S,A",     "fw256_r128", 1, 1, "random",             "none",                True,  True,  "none",                              "exact_0ulp"),
    CctRow("C08_r128_zero_row_both",       "P,Z,S,A",   "fw256_r128", 1, 1, "zero",               "none",                True,  True,  "none",                              "exact_0ulp"),
    CctRow("C09_r128_ties_to_even",        "P,A",       "fw256_r128", 1, 1, "ties",               "none",                True,  False, "none",                              "exact_0ulp"),
    # dedup_rN across R in {2, 4, 8}, cnt=1..8, off=0/4 multi-chunk, dup-eid, -1 slot, shared merge
    CctRow("C10_dedup_R2_n2_all_same",     "P,D,S,A",   "dedup",      2, 2, "random",             "none",                None,  True,  "all_same",                          "exact_0ulp"),
    CctRow("C11_dedup_R2_n2_dup_and_neg1", "P,Z,D,S,A", "dedup",      2, 2, "mixed_zero_extreme", "none",                None,  True,  "partial_with_neg1_and_same_tok_dup","exact_0ulp"),
    CctRow("C12_dedup_R4_n3_tail_msub3",   "P,D,S,A",   "dedup",      4, 3, "random",             "none",                None,  True,  "all_same",                          "exact_0ulp"),
    CctRow("C13_dedup_R4_n4_full_msub4",   "P,D,S,A",   "dedup",      4, 4, "random",             "none",                None,  True,  "partial_with_neg1_and_same_tok_dup","exact_0ulp"),
    CctRow("C14_dedup_R8_n5_2chunk_4_1",   "P,D,S,A",   "dedup",      8, 5, "random",             "none",                None,  True,  "all_same",                          "exact_0ulp"),
    CctRow("C15_dedup_R8_n7_2chunk_4_3",   "P,Z,D,S,A", "dedup",      8, 7, "mixed_zero_extreme", "none",                None,  True,  "all_same",                          "exact_0ulp"),
    CctRow("C16_dedup_R8_n8_full_2chunk",  "P,D,S,A",   "dedup",      8, 8, "random",             "none",                None,  True,  "all_same",                          "exact_0ulp"),
)


def _make_h_row(regime: str, rng: random.Random, row_idx: int = 0) -> List[float]:
    if regime == "sin21_0x33":
        return [f32(math.sin(f32(i * 0.17)) * 2.1) for i in range(512)]
    if regime == "zero":
        return [0.0] * 512
    if regime == "ties":
        # Force exact half-way values after scaling by 127 / amax (amax=127.0 -> hinv=1.0)
        vals = [127.0] + [((i % 9) - 4) + 0.5 for i in range(1, 512)]
        return [f32(v) for v in vals]
    if regime == "mixed_zero_extreme":
        if row_idx % 3 == 0:
            return [0.0] * 512
        if row_idx % 3 == 1:
            return [f32(rng.uniform(-1e3, 1e3)) for _ in range(512)]
        return [f32(rng.uniform(-1e-3, 1e-3)) for _ in range(512)]
    return [f32(rng.gauss(0.0, 1.3)) for _ in range(512)]


class TestWaveM10M3U3DownNoAlias(unittest.TestCase):
    # --- R5: Numerical Oracle + Algorithm G CCT + Hardware UB Witnesses ---

    def test_r5_cct_numerical_oracle_and_ub_witnesses(self) -> None:
        rng = random.Random(0x10B3C0DE)
        w24_0x33 = [0x33333333] * 24
        meta_0x33 = 0x3C00 | (768 << 16)

        for row in CCT_TABLE:
            with self.subTest(case=row.case_id, req=row.req_subset):
                if row.family == "hw_probe":
                    h = _make_h_row(row.regime, rng)
                    clean_ref = ref_u3_down_row_math(h, w24_0x33, meta_0x33, w24_0x33, meta_0x33)
                    out = sim_u3_down_row_kernel(
                        h, w24_0x33, meta_0x33, w24_0x33, meta_0x33,
                        pad65_quant=(True if row.pad65_override is None else row.pad65_override),
                        ub_fault=row.ub_fault,
                    )
                    if row.expected_outcome == "hw_clean_1103":
                        self.assertEqual(out, clean_ref, "Bit-exact 0-ULP mismatch against algebraic ref")
                        self.assertAlmostEqual(out, 1103.5087, places=3)
                    elif row.expected_outcome == "hw_ub_neg377k":
                        self.assertAlmostEqual(out, -377347.06, delta=1.0)
                        self.assertGreater(abs(out - clean_ref), 3.7e5)
                    elif row.expected_outcome == "hw_ub_neg188k":
                        self.assertLess(out, -180000.0)
                        self.assertGreater(abs(out - clean_ref), 1.8e5)
                    elif row.expected_outcome == "ub_gt_1e6":
                        self.assertGreater(abs(out - clean_ref), 1.0e6)
                    elif row.expected_outcome == "pad65_corrupt":
                        self.assertGreater(abs(out - clean_ref), 10.0)
                    else:
                        self.fail(f"Unhandled outcome {row.expected_outcome}")

                elif row.family == "fw256_r128":
                    h = _make_h_row(row.regime, rng)
                    w_raw0 = [f32(rng.gauss(0.0, 0.5)) for _ in range(256)]
                    w_raw1 = [f32(rng.gauss(0.0, 0.5)) for _ in range(256)]
                    w24_0, m0 = pack_u3_group256(w_raw0)
                    w24_1, m1 = pack_u3_group256(w_raw1)
                    got = sim_u3_down_row_kernel(h, w24_0, m0, w24_1, m1, pad65_quant=True)
                    ref = ref_u3_down_row_math(h, w24_0, m0, w24_1, m1)
                    self.assertEqual(got, ref)
                    if row.regime == "zero":
                        self.assertEqual(got, 0.0)
                    if row.has_shared:
                        sh_w_raw = [f32(rng.gauss(0.0, 0.4)) for _ in range(512)]
                        words_u4, wd_sc, wd_sum = pack_u4_row512(sh_w_raw)
                        sh_got = sim_u4_shared_row_kernel(h, words_u4, wd_sc, wd_sum, 0.75)
                        if row.regime == "zero":
                            self.assertEqual(sh_got, 0.0)
                        else:
                            # Cross-check against direct non-packed U4 dequantized dot
                            sh_q, hsc, shs0, shs1 = sim_u3_quant_h512_256t(h, pad65=False)
                            self.assertEqual(len(sh_q), 128)
                            # Reconstruct integer x_u8 and w_u4
                            ux = [(sh_q[i >> 2] >> (8 * (i & 3))) & 0xFF for i in range(512)]
                            uw = [0] * 512
                            for kt in range(4):
                                for k4 in range(4):
                                    bw = (kt * 4 + k4) * 4
                                    ko = kt * 32 + k4
                                    for lw in range(4):
                                        ww = words_u4[bw + lw]
                                        for b in range(4):
                                            byte_v = (ww >> (8 * b)) & 0xFF
                                            uw[(ko + lw * 8) * 4 + b] = byte_v & 0xF
                                            uw[(ko + lw * 8 + 4) * 4 + b] = (byte_v >> 4) & 0xF
                            dot_s = sum((a - 8) * (b - 128) for a, b in zip(uw, ux))
                            sh_ref = f32(f32(dot_s) * f32(f32(wd_sc * 0.75) * hsc))
                            self.assertEqual(sh_got, sh_ref)

                elif row.family == "dedup":
                    rr = row.n * 8
                    d_ids: List[int] = []
                    if row.dup_mode == "all_same":
                        for t in range(row.n):
                            # Slot 0..7 share the same 8 experts across all n tokens -> cnt == n!
                            d_ids.extend([10 + s for s in range(8)])
                    elif row.dup_mode == "partial_with_neg1_and_same_tok_dup":
                        for t in range(row.n):
                            # Slot 0 repeats across all tokens; slot 1 duplicates slot 0 inside token 0;
                            # slot 2 is -1 invalid; slot 3..7 mix shared & unique experts.
                            tok_ids = [10, 10 if t == 0 else 20, -1, 13, 14, 30 + t, 40 + t, 17]
                            d_ids.extend(tok_ids)
                    else:
                        d_ids = list(range(rr))

                    unique_eids = sorted({e for e in d_ids if e >= 0})
                    expert_weights: Dict[int, Tuple[List[int], int, List[int], int]] = {}
                    for eid in unique_eids:
                        w0, m0 = pack_u3_group256([f32(rng.gauss(0.0, 0.5)) for _ in range(256)])
                        w1, m1 = pack_u3_group256([f32(rng.gauss(0.0, 0.5)) for _ in range(256)])
                        expert_weights[eid] = (w0, m0, w1, m1)

                    h_buf = [_make_h_row(row.regime, rng, row_idx=i) for i in range(rr)]
                    sh_h_buf = [_make_h_row(row.regime, rng, row_idx=i) for i in range(row.n)]
                    words_u4, wd_sc, wd_sum = pack_u4_row512([f32(rng.gauss(0.0, 0.4)) for _ in range(512)])

                    d_out, sh_out = sim_dedup_dispatch_rN(
                        row.R, row.n, d_ids, h_buf, expert_weights,
                        sh_h_buf=sh_h_buf if row.has_shared else None,
                        sh_weight=(words_u4, wd_sc, wd_sum, 0.5) if row.has_shared else None,
                    )

                    # Verify every active routed slot matches independent reference 0-ULP
                    for a in range(rr):
                        eid = d_ids[a]
                        if eid < 0:
                            self.assertIsNone(d_out[a])
                        else:
                            w0, m0, w1, m1 = expert_weights[eid]
                            ref = ref_u3_down_row_math(h_buf[a], w0, m0, w1, m1)
                            self.assertEqual(d_out[a], ref, f"dedup slot a={a} eid={eid} mismatch")

                    if row.has_shared:
                        self.assertEqual(len(sh_out), row.n)
                        for t in range(row.n):
                            ref_sh = sim_u4_shared_row_kernel(sh_h_buf[t], words_u4, wd_sc, wd_sum, 0.5)
                            self.assertEqual(sh_out[t], ref_sh, f"shared token t={t} mismatch")

    # --- R6: Closed-Loop Meta-QA (2 Golden Styles -> 0% FP; 22 Mutants -> 100% Kill) ---

    def test_r6_meta_qa_golden_styles_zero_false_positives(self) -> None:
        for style_name, code in (("StyleA_LiveLike", GOLDEN_STYLE_A), ("StyleB_Heterogeneous", GOLDEN_STYLE_B)):
            with self.subTest(style=style_name):
                viols, call_cnt = run_all_static_audits(code, min_expected_calls=4)
                self.assertEqual(
                    viols, [],
                    f"Golden {style_name} suffered false positives: {viols}",
                )
                self.assertEqual(call_cnt, 4)
                # Double-check exact raw SMEM layout computed by analyzer on both styles
                clean = strip_cpp_comments(code)
                fn_r128 = extract_function(clean, "imma_u3_moe_decode_down_fw256_r128_inline_q512_kernel")
                assert fn_r128 is not None
                self.assertEqual(SmemLayoutAnalyzer(fn_r128.body).total_raw_smem_bytes(), 584)

                fn_dedup = extract_function(clean, "imma_u3_moe_decode_down_fw256_dedup_rN_inline_q512_kernel")
                assert fn_dedup is not None
                self.assertEqual(SmemLayoutAnalyzer(fn_dedup.body, {"R": 2}).total_raw_smem_bytes(), 1144)
                self.assertEqual(SmemLayoutAnalyzer(fn_dedup.body, {"R": 4}).total_raw_smem_bytes(), 2208)
                self.assertEqual(SmemLayoutAnalyzer(fn_dedup.body, {"R": 8}).total_raw_smem_bytes(), 2208)

    def test_r6_meta_qa_22_adversarial_mutants_100pct_kill(self) -> None:
        self.assertGreaterEqual(len(MUTANT_SPECS), 18)
        for spec in MUTANT_SPECS:
            with self.subTest(mutant=spec.mutant_id, expected=spec.expected_rule):
                mutated = spec.mutate(GOLDEN_STYLE_A)
                self.assertNotEqual(mutated, GOLDEN_STYLE_A, f"Mutant {spec.mutant_id} was a no-op!")
                viols, _ = run_all_static_audits(mutated, min_expected_calls=4)
                rules_hit = [v.rule for v in viols]
                self.assertTrue(
                    any(r.startswith(spec.expected_rule) for r in rules_hit),
                    f"Mutant `{spec.mutant_id}` escaped `{spec.expected_rule}`! Got violations: {viols}",
                )

    # --- Live Repo Static Audit (R1..R4 on real `imma_u4_experts.hip`) ---

    def test_live_repo_imma_u4_experts_m10m3_contract(self) -> None:
        with open(U4_HIP_PATH, "r", encoding="utf-8") as fh:
            src = fh.read()
        viols, call_cnt = run_all_static_audits(src, min_expected_calls=10)
        self.assertGreaterEqual(call_cnt, 10, f"Expected >= 10 quant_h512 call sites, scanned {call_cnt}")
        self.assertEqual(
            viols, [],
            "Live repo `imma_u4_experts.hip` violated Wave M10-M3 contract:\n"
            + "\n".join(f"  [{v.rule}] {v.message}" for v in viols),
        )


if __name__ == "__main__":
    unittest.main()
