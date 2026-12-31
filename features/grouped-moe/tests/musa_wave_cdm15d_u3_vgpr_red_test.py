#!/usr/bin/env python3
"""Wave CDM-15D Adversarial TDD RED Test Suite:
U3_g256 dedup_gu + dedup_down + shared_gu_only_r2 + R=1 gu <= 64 VGPR (MP_21 2-Cluster).

Covers ordered requirements R1..R5:
  R1: Shared branch SPLIT_PROJ (single weight pointer + dual accumulators, no dual wgp/wup
      or 4 accumulators, R=1 no x0..x7 + dual-load peak, zero new external __device__ helpers).
  R2: dedup_gu Routed scalar-only __shared__ s_park (no raw T* pointer fields) + const volatile
      anti-LICM read + 32-bit dst[off >> 2] indexing (no 64-bit packed dst) + LP64 SMEM <= 2500 B
      + 0 atomic / 0 __shfl_down + preserves all 6 musa_wave_n9 structural anchors.
  R3: dedup_down m_inv sunk strictly after for(seg) loop + compact scalar s_park <= 48 B +
      const volatile read + 32-bit dst indexing + R=2 LP64 SMEM <= 1200 B (R=4/8 <= 2250 B) +
      s_wmax/s_wsum separate (non-union) + preserves musa_wave_n9b inline Shared anchors (no
      u4_down_two_tiles) + down_fw256_r128 SMEM in [584, 640] B + HERD_MUSA_U3_EXPERTS default OFF.
  R4: Real g++ -O2 -std=c++17 compiled 0-ULP bit-exact CCT numerical oracle (Shared SPLIT_PROJ vs
      half-split & Routed sunk m_inv + 32-bit dst vs 64-bit d_full) + 4 mandatory negative controls.
  R5: Meta-QA (2 heterogeneous Goldens @ 0% FP, 18 targeted single-fault mutants @ 100% exact
      rule_id kill, pre-CDM15D baseline RED witness) + CLI `--elf-json <path>` MTGPU ELF verifier
      (vgpr <= 64, priv == 0, atom == 0, smem <= 3072) with 4 ELF mutant self-tests.

Usage:
  PYTHONDONTWRITEBYTECODE=1 python3 -m unittest \\
      features/grouped-moe/tests/musa_wave_cdm15d_u3_vgpr_red_test.py -v
  python3 features/grouped-moe/tests/musa_wave_cdm15d_u3_vgpr_red_test.py --elf-json /path/to/elf.json
"""

from __future__ import annotations
import sys as _s; _s.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[2]/"grouped-moe"/"tests")); from seams_loader import expand_local_includes

import argparse
import ast
import json
import os
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[3]
IMMA_U4_EXPERTS_HIP = REPO_ROOT / "features" / "grouped-moe" / "src" / "imma_u4_experts.hip"
SEAMS_CPP = REPO_ROOT / "features" / "grouped-moe" / "src" / "seams.cpp"

# Exact live kernel identifiers in features/grouped-moe/src/imma_u4_experts.hip
K_DEDUP_GU = "imma_u3_moe_decode_gu_sk2_dedup_rN_256_kernel"
K_DEDUP_DOWN = "imma_u3_moe_decode_down_fw256_dedup_rN_inline_q512_kernel"
K_SHARED_GU_ONLY = "imma_u4_shared_gu_only_r2_kernel"
K_R1_GU = "imma_u3_moe_decode_gu_sk2_256_kernel"
K_R1_DOWN = "imma_u3_moe_decode_down_fw256_r128_inline_q512_kernel"

TARGET_KERNELS = (
    K_DEDUP_GU,
    K_DEDUP_DOWN,
    K_SHARED_GU_ONLY,
    K_R1_GU,
    K_R1_DOWN,
)

# Existing external __device__ helpers whitelisted by musa_wave_n9 / musa_wave_n9b / imma_u4_experts.hip.
# Introducing any new external __device__ helper called by the 5 target kernels breaks n9/n9b extractors.
ALLOWED_EXTERNAL_DEVICE_HELPERS = frozenset({
    "u3_dp12_u4",
    "u3_dp12_u4_rN",
    "u3_dp12_u4_r2",
    "u3_stream128_u4",
    "u3_stream128_u4_rN",
    "u3_stream128_u4_r2_lean",
    "u3_gu_half_sum",
    "u3_quant_h512_256t",
    "u4_block_max_256_shfl",
    "u4_down_two_tiles",
    "u4_route_float_to_sortable_u32",
    "u4_quant_h512_256t",
    "u4_silu_f",
    "u4_dp4a",
    "u4_dp4a_u8",
})

# Hardware / contract ceilings (MP_21 S80)
MP21_VGPR_2CLUSTER = 64
MP21_SMEM_CLIFF = 3072
GU_DEDUP_RAW_SMEM_LIMIT_B = 2500
DOWN_DEDUP_R2_RAW_SMEM_LIMIT_B = 1200
DOWN_DEDUP_R48_RAW_SMEM_LIMIT_B = 2250
DOWN_DEDUP_SPARK_LIMIT_B = 48
DOWN_R128_RAW_SMEM_MIN_B = 584
DOWN_R128_RAW_SMEM_MAX_B = 640
UNKNOWN_SMEM_SENTINEL = 999999

# LP64 scalar sizes & alignments
SCALAR_TYPE_LAYOUT: Dict[str, Tuple[int, int]] = {
    "bool": (1, 1),
    "char": (1, 1),
    "signed char": (1, 1),
    "unsigned char": (1, 1),
    "int8_t": (1, 1),
    "uint8_t": (1, 1),
    "std::int8_t": (1, 1),
    "std::uint8_t": (1, 1),
    "short": (2, 2),
    "short int": (2, 2),
    "unsigned short": (2, 2),
    "unsigned short int": (2, 2),
    "int16_t": (2, 2),
    "uint16_t": (2, 2),
    "std::int16_t": (2, 2),
    "std::uint16_t": (2, 2),
    "half": (2, 2),
    "__half": (2, 2),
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
    "half2": (4, 4),
    "__half2": (4, 4),
    "long": (8, 8),
    "long int": (8, 8),
    "unsigned long": (8, 8),
    "unsigned long int": (8, 8),
    "long long": (8, 8),
    "long long int": (8, 8),
    "unsigned long long": (8, 8),
    "unsigned long long int": (8, 8),
    "int64_t": (8, 8),
    "uint64_t": (8, 8),
    "std::int64_t": (8, 8),
    "std::uint64_t": (8, 8),
    "size_t": (8, 8),
    "std::size_t": (8, 8),
    "ptrdiff_t": (8, 8),
    "std::ptrdiff_t": (8, 8),
    "uintptr_t": (8, 8),
    "std::uintptr_t": (8, 8),
    "intptr_t": (8, 8),
    "std::intptr_t": (8, 8),
    "double": (8, 8),
    "float2": (8, 8),
    "uint2": (8, 8),
    "int2": (8, 8),
    "uint4": (16, 16),
    "int4": (16, 16),
    "float4": (16, 16),
}


# =============================================================================
# Layer 1: Lexical stripping, balanced extraction, & fail-closed LP64 SMEM parser
# =============================================================================

def strip_comments_and_strings(src: str) -> str:
    """Strip C/C++ comments and string/char literals while preserving line structure."""
    out: List[str] = []
    n = len(src)
    i = 0
    while i < n:
        ch = src[i]
        nxt = src[i + 1] if i + 1 < n else ""
        if ch == "/" and nxt == "/":
            i += 2
            while i < n and src[i] != "\n":
                i += 1
            continue
        if ch == "/" and nxt == "*":
            i += 2
            while i + 1 < n and not (src[i] == "*" and src[i + 1] == "/"):
                if src[i] == "\n":
                    out.append("\n")
                i += 1
            i = min(n, i + 2)
            out.append(" ")
            continue
        if ch in ('"', "'"):
            quote = ch
            out.append(quote)
            i += 1
            while i < n:
                c = src[i]
                if c == "\\" and i + 1 < n:
                    i += 2
                    continue
                if c == quote:
                    i += 1
                    break
                if c == "\n":
                    out.append("\n")
                i += 1
            out.append(quote)
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def find_matching(src: str, open_pos: int, open_ch: str = "{", close_ch: str = "}") -> int:
    """Return index of matching close_ch for open_ch at open_pos, or -1."""
    if open_pos < 0 or open_pos >= len(src) or src[open_pos] != open_ch:
        return -1
    depth = 0
    for i in range(open_pos, len(src)):
        c = src[i]
        if c == open_ch:
            depth += 1
        elif c == close_ch:
            depth -= 1
            if depth == 0:
                return i
    return -1


def extract_kernel_def(clean_src: str, kernel_name: str) -> Optional[Tuple[str, str, str]]:
    """Extract (header, params, body) for a __global__ kernel definition."""
    pat = re.compile(
        r"(?:template\s*<[^>]*>\s*)?"
        r"__global__\s+[\w\s\*\(\),]*?\b" + re.escape(kernel_name) + r"\s*\(",
        re.DOTALL,
    )
    for m in pat.finditer(clean_src):
        lp = clean_src.find("(", m.start())
        # Ensure we hit the parameter list '(' right after kernel_name, not __launch_bounds__(...)
        name_pos = clean_src.rfind(kernel_name, m.start(), m.end())
        lp = clean_src.find("(", name_pos + len(kernel_name))
        rp = find_matching(clean_src, lp, "(", ")")
        if rp < 0:
            continue
        # Skip trailing qualifiers (noexcept, etc.) to '{' or ';'
        j = rp + 1
        while j < len(clean_src) and clean_src[j].isspace():
            j += 1
        while j < len(clean_src) and clean_src[j] not in "{;":
            j += 1
        if j < len(clean_src) and clean_src[j] == "{":
            rb = find_matching(clean_src, j, "{", "}")
            if rb >= 0:
                return (
                    clean_src[m.start():lp],
                    clean_src[lp + 1:rp],
                    clean_src[j + 1:rb],
                )
    return None


def extract_function_def_any(clean_src: str, func_name: str) -> Optional[Tuple[str, str, str]]:
    """Extract (header, params, body) for a non-kernel C++ function definition."""
    pat = re.compile(r"\b" + re.escape(func_name) + r"\s*\(")
    for m in pat.finditer(clean_src):
        lp = m.end() - 1
        rp = find_matching(clean_src, lp, "(", ")")
        if rp < 0:
            continue
        j = rp + 1
        while j < len(clean_src) and clean_src[j] not in "{;":
            if clean_src[j] in "})":
                break
            j += 1
        if j < len(clean_src) and clean_src[j] == "{":
            # Verify preceding token looks like a return type (not a call inside expression)
            pre = clean_src[max(0, m.start() - 120):m.start()].rstrip()
            if pre.endswith((".", "->", "return", "=", "(", ",", "?", ":")):
                continue
            rb = find_matching(clean_src, j, "{", "}")
            if rb >= 0:
                return (pre, clean_src[lp + 1:rp], clean_src[j + 1:rb])
    return None


def extract_if_branch(body: str, cond_pattern: str) -> Optional[str]:
    """Extract balanced block of the first `if (<cond_pattern>) { ... }` in body."""
    pat = re.compile(r"\bif\s*\(\s*" + cond_pattern + r"\s*\)")
    m = pat.search(body)
    if not m:
        return None
    j = m.end()
    while j < len(body) and body[j].isspace():
        j += 1
    if j < len(body) and body[j] == "{":
        rb = find_matching(body, j, "{", "}")
        if rb >= 0:
            return body[j + 1:rb]
    # Single-statement if
    semi = body.find(";", j)
    return body[j:semi + 1] if semi >= 0 else None


def extract_for_loop(body: str, header_pattern: str, start: int = 0) -> Optional[Tuple[int, int, str, str]]:
    """Find `for (<header_pattern>) { ... }` and return (start_pos, end_pos, header, loop_body)."""
    pat = re.compile(r"\bfor\s*\(")
    pos = start
    while True:
        m = pat.search(body, pos)
        if not m:
            return None
        lp = m.end() - 1
        rp = find_matching(body, lp, "(", ")")
        if rp < 0:
            return None
        hdr = body[lp + 1:rp]
        if re.search(header_pattern, hdr):
            j = rp + 1
            while j < len(body) and body[j].isspace():
                j += 1
            if j < len(body) and body[j] == "{":
                rb = find_matching(body, j, "{", "}")
                if rb >= 0:
                    return (m.start(), rb + 1, hdr, body[j + 1:rb])
            else:
                semi = body.find(";", j)
                if semi >= 0:
                    return (m.start(), semi + 1, hdr, body[j:semi + 1])
        pos = rp + 1


def _align_up(val: int, align: int) -> int:
    if align <= 1:
        return val
    return ((val + align - 1) // align) * align


def _preprocess_c_int_expr(expr: str) -> str:
    """Convert C++ integer suffixes and simple ternary ops into Python AST-safe syntax."""
    s = expr.strip()
    # Strip C++ casts like int(...), size_t(...)
    s = re.sub(r"\b(?:int|unsigned|size_t|uint32_t|int32_t)\s*\(([^()]+)\)", r"(\1)", s)
    # Strip integer suffixes: 128u, 64ul, 8ull, 16ll
    s = re.sub(r"\b(0[xX][0-9a-fA-F]+|\d+)[uUlL]+\b", r"\1", s)
    # Replace integer division '/' with '//' for AST eval
    s = s.replace("/", "//")
    # Handle single-level ternary `cond ? a : b`
    if "?" in s and ":" in s:
        m = re.match(r"^\(?([^?:]+)\?\s*([^?:]+):\s*([^?:]+)\)?$", s)
        if m:
            c, t_val, f_val = m.groups()
            s = f"(({t_val.strip()}) if ({c.strip()}) else ({f_val.strip()}))"
    return s


def eval_int_expr(expr: str, env: Dict[str, int]) -> Optional[int]:
    """Safely evaluate a C++ integer constant expression under env. Fail-closed -> None."""
    s = _preprocess_c_int_expr(expr)
    if not s:
        return None
    try:
        tree = ast.parse(s, mode="eval")
    except SyntaxError:
        return None

    def _eval(node: ast.AST) -> Optional[int]:
        if isinstance(node, ast.Expression):
            return _eval(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, bool)):
            return int(node.value)
        if isinstance(node, ast.Name):
            return env.get(node.id)
        if isinstance(node, ast.UnaryOp):
            v = _eval(node.operand)
            if v is None:
                return None
            if isinstance(node.op, ast.UAdd):
                return +v
            if isinstance(node.op, ast.USub):
                return -v
            if isinstance(node.op, ast.Invert):
                return ~v
            return None
        if isinstance(node, ast.BinOp):
            l = _eval(node.left)
            r = _eval(node.right)
            if l is None or r is None:
                return None
            if isinstance(node.op, ast.Add):
                return l + r
            if isinstance(node.op, ast.Sub):
                return l - r
            if isinstance(node.op, ast.Mult):
                return l * r
            if isinstance(node.op, (ast.FloorDiv, ast.Div)):
                return l // r if r != 0 else None
            if isinstance(node.op, ast.Mod):
                return l % r if r != 0 else None
            if isinstance(node.op, ast.LShift):
                return l << r
            if isinstance(node.op, ast.RShift):
                return l >> r
            if isinstance(node.op, ast.BitOr):
                return l | r
            if isinstance(node.op, ast.BitAnd):
                return l & r
            if isinstance(node.op, ast.BitXor):
                return l ^ r
            return None
        if isinstance(node, ast.Compare) and len(node.ops) == 1 and len(node.comparators) == 1:
            l = _eval(node.left)
            r = _eval(node.comparators[0])
            if l is None or r is None:
                return None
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
            return None
        if isinstance(node, ast.IfExp):
            c = _eval(node.test)
            if c is None:
                return None
            return _eval(node.body) if c else _eval(node.orelse)
        return None

    return _eval(tree)


def collect_constexpr_env(body: str, base_env: Dict[str, int]) -> Dict[str, int]:
    """Collect `constexpr int/uint32_t/size_t NAME = EXPR;` declarations in body."""
    env = dict(base_env)
    decls = re.findall(
        r"\b(?:static\s+)?constexpr\s+(?:unsigned\s+|signed\s+)?"
        r"(?:int|int32_t|uint32_t|size_t|long)\s+([A-Za-z_]\w*)\s*=\s*([^;]+);",
        body,
    )
    for _ in range(4):
        changed = False
        for name, expr in decls:
            if name in env:
                continue
            val = eval_int_expr(expr, env)
            if val is not None:
                env[name] = val
                changed = True
        if not changed:
            break
    return env


def _normalize_scalar_type(raw_type: str) -> str:
    t = re.sub(r"\b(?:const|volatile|__volatile__|__restrict__|restrict|mutable|static|alignas\s*\([^)]*\))\b", " ", raw_type)
    t = re.sub(r"\s+", " ", t).strip()
    return t


def _split_top_level_decls(block: str) -> List[str]:
    """Split a struct/union body into top-level member declaration strings (ending with ';')."""
    out: List[str] = []
    cur: List[str] = []
    depth = 0
    for ch in block:
        cur.append(ch)
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth = max(0, depth - 1)
        elif ch == ";" and depth == 0:
            s = "".join(cur).strip()
            if s and s != ";":
                out.append(s)
            cur = []
    return out


def _parse_declarator_list(rest: str, env: Dict[str, int]) -> List[Tuple[str, bool, Optional[int]]]:
    """Parse `a[8], *p, b[2][4]` -> list of (name, is_ptr, total_elements_or_None)."""
    items: List[str] = []
    cur: List[str] = []
    bdepth = 0
    for ch in rest:
        if ch == "[":
            bdepth += 1
        elif ch == "]":
            bdepth = max(0, bdepth - 1)
        if ch == "," and bdepth == 0:
            items.append("".join(cur).strip())
            cur = []
        else:
            cur.append(ch)
    if cur:
        items.append("".join(cur).strip())

    parsed: List[Tuple[str, bool, Optional[int]]] = []
    for item in items:
        if not item:
            continue
        # Strip optional default initializer `= ...`
        eq = item.find("=")
        if eq >= 0:
            item = item[:eq].strip()
        # Extract array dimensions `[expr]` BEFORE checking for `*` (so `arr[kSubR * 130]` is not misread as pointer!)
        dims = re.findall(r"\[([^\]]+)\]", item)
        base = re.sub(r"\[[^\]]*\]", "", item).strip()
        is_ptr = "*" in base
        m_name = re.search(r"([A-Za-z_]\w*)\s*$", base)
        name = m_name.group(1) if m_name else ""
        total = 1
        for d in dims:
            v = eval_int_expr(d, env)
            if v is None or v < 0:
                total = None
                break
            total *= v
        parsed.append((name, is_ptr, total))
    return parsed


def _parse_single_member(stmt: str, env: Dict[str, int]) -> Dict[str, Any]:
    """Parse one declaration (struct/union or scalar/pointer list) with LP64 layout."""
    s = stmt.strip()
    if s.endswith(";"):
        s = s[:-1].strip()
    # Check optional alignas(N)
    forced_align = 1
    m_al = re.search(r"\balignas\s*\(([^)]+)\)", s)
    if m_al:
        av = eval_int_expr(m_al.group(1), env)
        if av and av > 0:
            forced_align = av
        s = s[:m_al.start()] + " " + s[m_al.end():]
        s = s.strip()

    # Aggregate: struct / union
    m_agg = re.match(r"^(?:const\s+|volatile\s+)*(struct|union)\b(?:\s+([A-Za-z_]\w*))?\s*\{", s)
    if m_agg:
        kind = m_agg.group(1)
        tag = m_agg.group(2) or ""
        lb = s.find("{", m_agg.start())
        rb = find_matching(s, lb, "{", "}")
        if rb < 0:
            return {
                "kind": kind, "name": tag, "size": UNKNOWN_SMEM_SENTINEL, "align": 8,
                "unknown": True, "has_pointer": False, "pointer_fields": [], "members": [],
            }
        inner = s[lb + 1:rb]
        tail = s[rb + 1:].strip()
        members = [_parse_single_member(m, env) for m in _split_top_level_decls(inner)]

        unknown = any(m["unknown"] for m in members)
        ptr_fields: List[str] = []
        for m in members:
            ptr_fields.extend(m["pointer_fields"])
        has_ptr = bool(ptr_fields) or any(m["has_pointer"] for m in members)

        max_align = max([forced_align] + [m["align"] for m in members]) if members else forced_align
        if unknown:
            agg_size = UNKNOWN_SMEM_SENTINEL
        elif kind == "union":
            agg_size = _align_up(max((m["size"] for m in members), default=0), max_align)
        else:
            off = 0
            for m in members:
                off = _align_up(off, m["align"])
                off += m["size"]
            agg_size = _align_up(off, max_align)

        # Tail declarator(s): `sm`, `w`, `arr[2]`, or empty (anonymous)
        if tail:
            decls = _parse_declarator_list(tail, env)
            names = [d[0] for d in decls if d[0]]
            total_size = 0
            for dname, d_ptr, d_cnt in decls:
                if d_ptr:
                    has_ptr = True
                    ptr_fields.append(dname or tag or "<anon_ptr>")
                    if d_cnt is None:
                        unknown = True
                        total_size = UNKNOWN_SMEM_SENTINEL
                    elif not unknown:
                        total_size = _align_up(total_size, 8) + 8 * d_cnt
                        max_align = max(max_align, 8)
                else:
                    if d_cnt is None or unknown:
                        unknown = True
                        total_size = UNKNOWN_SMEM_SENTINEL
                    else:
                        total_size = _align_up(total_size, max_align) + agg_size * d_cnt
            return {
                "kind": kind,
                "tag": tag,
                "name": names[0] if names else tag,
                "names": names,
                "size": UNKNOWN_SMEM_SENTINEL if unknown else total_size,
                "align": max_align,
                "unknown": unknown,
                "has_pointer": has_ptr,
                "pointer_fields": ptr_fields,
                "members": members,
            }

        return {
            "kind": kind,
            "tag": tag,
            "name": tag,
            "names": [tag] if tag else [],
            "size": agg_size,
            "align": max_align,
            "unknown": unknown,
            "has_pointer": has_ptr,
            "pointer_fields": ptr_fields,
            "members": members,
        }

    # Scalar / pointer declaration(s): split base type from declarator list.
    # Handle `const float* a, *b` or `uint32_t sx[520]` or `unsigned long long x`.
    # Find the first declarator name by scanning known leading type tokens.
    s_clean = re.sub(r"\b(?:const|volatile|__volatile__|__restrict__|restrict|static|extern)\b", " ", s)
    s_clean = re.sub(r"\s+", " ", s_clean).strip()

    # Check if base type itself has pointer `*` before first variable name
    first_comma = s_clean.find(",")
    first_part = s_clean[:first_comma] if first_comma >= 0 else s_clean
    # Remove array dims from first_part to isolate `<type> [*...] <name>`
    first_no_arr = re.sub(r"\[[^\]]*\]", "", first_part).strip()
    m_split = re.match(r"^(.*?)(\*+)?\s*([A-Za-z_]\w*)\s*$", first_no_arr)
    if not m_split:
        return {
            "kind": "unknown", "name": s_clean, "size": UNKNOWN_SMEM_SENTINEL, "align": 8,
            "unknown": True, "has_pointer": "*" in s_clean, "pointer_fields": [], "members": [],
        }

    raw_base_type = m_split.group(1).strip()
    base_stars = m_split.group(2) or ""
    base_is_ptr = ("*" in raw_base_type) or bool(base_stars)
    # Reconstruct declarator list substring starting from first variable name (plus any `*` before it)
    first_var = m_split.group(3)
    var_idx = s_clean.find(first_var, len(raw_base_type))
    rest = s_clean[var_idx:] if var_idx >= 0 else first_var
    decls = _parse_declarator_list(rest, env)

    norm_type = _normalize_scalar_type(raw_base_type.replace("*", " "))
    total_size = 0
    max_align = forced_align
    unknown = False
    ptr_fields: List[str] = []
    names: List[str] = []

    for idx, (dname, d_ptr, d_cnt) in enumerate(decls):
        names.append(dname)
        is_ptr = (base_is_ptr and idx == 0) or d_ptr
        if is_ptr:
            ptr_fields.append(dname or "<ptr>")
            elem_sz, elem_al = 8, 8
        elif norm_type in SCALAR_TYPE_LAYOUT:
            elem_sz, elem_al = SCALAR_TYPE_LAYOUT[norm_type]
        else:
            unknown = True
            elem_sz, elem_al = UNKNOWN_SMEM_SENTINEL, 8
        if d_cnt is None:
            unknown = True
        if not unknown:
            max_align = max(max_align, elem_al)
            total_size = _align_up(total_size, elem_al) + elem_sz * d_cnt

    return {
        "kind": "ptr" if ptr_fields else "scalar",
        "type": norm_type,
        "name": names[0] if names else "",
        "names": names,
        "size": UNKNOWN_SMEM_SENTINEL if unknown else total_size,
        "align": max_align,
        "unknown": unknown,
        "has_pointer": bool(ptr_fields),
        "pointer_fields": ptr_fields,
        "members": [],
    }


def parse_shared_decls(body: str, base_env: Optional[Dict[str, int]] = None) -> Tuple[int, List[Dict[str, Any]]]:
    """Parse all `__shared__` declarations in a stripped kernel body.

    Returns (total_lp64_bytes, list_of_decl_dicts). Unknown types return >= UNKNOWN_SMEM_SENTINEL.
    """
    env = collect_constexpr_env(body, base_env or {})
    decls: List[Dict[str, Any]] = []
    pat = re.compile(r"\b__shared__\b")
    pos = 0
    n = len(body)
    while True:
        m = pat.search(body, pos)
        if not m:
            break
        i = m.end()
        # Scan until terminating ';' at brace depth 0
        depth = 0
        while i < n:
            ch = body[i]
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth = max(0, depth - 1)
            elif ch == ";" and depth == 0:
                break
            i += 1
        stmt = body[m.end():i + 1].strip()
        pos = i + 1
        # Ignore extern __shared__ dynamic declarations if preceded by `extern`
        pre_ctx = body[max(0, m.start() - 24):m.start()]
        if re.search(r"\bextern\s+$", pre_ctx):
            continue
        parsed = _parse_single_member(stmt, env)
        parsed["raw"] = stmt
        decls.append(parsed)

    total = 0
    for d in decls:
        if d["unknown"]:
            return (UNKNOWN_SMEM_SENTINEL, decls)
        total = _align_up(total, d["align"])
        total += d["size"]
    return (total, decls)


def find_defined_device_helpers(clean_src: str) -> set:
    """Return set of all `__device__` function names defined in clean_src."""
    helpers = set()
    pat = re.compile(
        r"__device__\s+(?:__forceinline__\s+|inline\s+|static\s+|__host__\s+|constexpr\s+)*"
        r"[\w:<>,\s\*&]+?\b([A-Za-z_]\w*)\s*\(",
    )
    for m in pat.finditer(clean_src):
        name = m.group(1)
        if name in ("if", "for", "while", "switch", "sizeof", "alignas", "static_assert"):
            continue
        lp = m.end() - 1
        rp = find_matching(clean_src, lp, "(", ")")
        if rp < 0:
            continue
        j = rp + 1
        while j < len(clean_src) and clean_src[j].isspace():
            j += 1
        while j < len(clean_src) and clean_src[j] not in "{;":
            j += 1
        if j < len(clean_src) and clean_src[j] == "{":
            helpers.add(name)
    return helpers


def _find_called_idents(body: str) -> set:
    return set(re.findall(r"\b([A-Za-z_]\w*)\s*(?:<[^;{}()]*>)?\s*\(", body))


def _has_forbidden_atomic_or_shfl_down(body: str) -> List[str]:
    hits: List[str] = []
    if re.search(r"\batomic(?:Add|Sub|Exch|Min|Max|Inc|Dec|CAS|And|Or|Xor)\s*\(", body):
        hits.append("atomic*")
    if re.search(r"\b__shfl_down(?:_sync)?\s*\(", body):
        hits.append("__shfl_down[_sync]")
    return hits


def _iter_all_nested_decls(decls: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for d in decls:
        out.append(d)
        if d.get("members"):
            out.extend(_iter_all_nested_decls(d["members"]))
    return out


# =============================================================================
# Layer 2: R1 / R2 / R3 independent adversarial semantic auditors
# =============================================================================

def _check_split_proj_block(block: str, kernel_label: str, rule_id: str) -> List[str]:
    """Audit that a Shared U4 GU block uses single-pointer SPLIT_PROJ (Gate-or-Up per tid>>7)."""
    errs: List[str] = []
    # 1) Must partition threads into Gate/Up halves via tid >> 7 (or threadIdx.x >> 7 or / 128)
    has_proj_split = bool(
        re.search(r"\b(?:tid|threadIdx\.x)\s*>>\s*7\b|\(\s*(?:tid|threadIdx\.x)\s*/\s*128\s*\)", block)
    )
    if not has_proj_split:
        errs.append(f"{rule_id}: `{kernel_label}` missing `tid >> 7` SPLIT_PROJ partition")

    # 2) Must NOT keep simultaneous Gate + Up weight pointers (`wgp` & `wup`, or `wg_u4` & `wu_u4` indexed together)
    has_dual_wptr = bool(re.search(r"\bwgp\b", block) and re.search(r"\bwup\b", block))
    has_dual_indexed = bool(re.search(r"\bwg_u4\s*\[", block) and re.search(r"\bwu_u4\s*\[", block))
    if has_dual_wptr or has_dual_indexed:
        errs.append(
            f"{rule_id}: `{kernel_label}` still holds simultaneous Gate+Up weight pointers (wgp/wup or wg_u4[]/wu_u4[])"
        )

    # 3) Must NOT hold 4 simultaneous dot accumulators (ag0, ag1, au0, au1)
    has_four_acc = all(re.search(rf"\b{v}\b", block) for v in ("ag0", "ag1", "au0", "au1"))
    if has_four_acc:
        errs.append(
            f"{rule_id}: `{kernel_label}` still keeps 4 simultaneous accumulators (ag0, ag1, au0, au1)"
        )

    # 4) Must NOT do bidirectional sp_g + sp_u half-sum exchange
    has_dual_sp_exchange = bool(re.search(r"\bsp_g\b", block) and re.search(r"\bsp_u\b", block))
    if has_dual_sp_exchange:
        errs.append(
            f"{rule_id}: `{kernel_label}` still performs bidirectional sp_g+sp_u half-sum exchange instead of one-way Up->Gate SPLIT_PROJ"
        )

    # 5) Must select a single projection weight pointer via conditional (proj ? up : gate or if/else)
    has_single_ptr_select = bool(
        re.search(r"\?\s*[^:;]*(?:up|sh_up)[^:;]*:\s*[^;]*(?:gate|sh_gate)", block, re.IGNORECASE)
        or re.search(r"\?\s*[^:;]*(?:gate|sh_gate)[^:;]*:\s*[^;]*(?:up|sh_up)", block, re.IGNORECASE)
        or re.search(r"if\s*\([^)]*(?:proj|is_up|up_half)[^)]*\)[^{;]*sh_up", block, re.IGNORECASE)
    )
    if not has_single_ptr_select:
        errs.append(
            f"{rule_id}: `{kernel_label}` missing single-pointer Gate/Up selection by projection half"
        )

    return errs


def audit_r1_shared_split_proj(hip_src: str) -> List[str]:
    """R1: SPLIT_PROJ single-pointer Shared refactor + R=1 live peak fix + zero new __device__ helpers."""
    errs: List[str] = []
    clean = strip_comments_and_strings(hip_src)

    # 1) External __device__ helper whitelist check across all 5 target kernels
    defined_helpers = find_defined_device_helpers(clean)
    disallowed_defined = defined_helpers - ALLOWED_EXTERNAL_DEVICE_HELPERS
    for kname in TARGET_KERNELS:
        kdef = extract_kernel_def(clean, kname)
        if not kdef:
            errs.append(f"R1_MISSING_KERNEL: `{kname}` not found in imma_u4_experts.hip")
            continue
        called = _find_called_idents(kdef[2])
        new_helpers = sorted(called & disallowed_defined)
        if new_helpers:
            errs.append(
                f"R1_NEW_EXTERNAL_DEVICE_HELPER: `{kname}` calls new external __device__ helper(s) "
                f"{new_helpers} (breaks musa_wave_n9 / musa_wave_n9b extractor whitelists)"
            )

    # Positive `if (is_sh)` pattern that explicitly excludes negated `if (!is_sh)`
    pos_is_sh_pat = r"(?:[^)!]*&&\s*)?\bis_sh\b[^)!]*"

    # 2) dedup_gu Shared branch (`if (is_sh)`)
    gu_def = extract_kernel_def(clean, K_DEDUP_GU)
    if gu_def:
        sh_block = extract_if_branch(gu_def[2], pos_is_sh_pat)
        if not sh_block:
            errs.append(f"R1_DEDUP_GU_SHARED_NOT_SPLIT_PROJ: `{K_DEDUP_GU}` missing `if (is_sh)` branch")
        else:
            errs.extend(_check_split_proj_block(sh_block, f"{K_DEDUP_GU}[is_sh]", "R1_DEDUP_GU_SHARED_NOT_SPLIT_PROJ"))

    # 3) shared_gu_only_r2 kernel
    sh_only_def = extract_kernel_def(clean, K_SHARED_GU_ONLY)
    if sh_only_def:
        sh_only_body = sh_only_def[2]
        errs.extend(_check_split_proj_block(sh_only_body, K_SHARED_GU_ONLY, "R1_SHARED_GU_ONLY_NOT_SPLIT_PROJ"))
        bad_hw = _has_forbidden_atomic_or_shfl_down(sh_only_body)
        if bad_hw:
            errs.append(f"R1_SHARED_GU_ONLY_FORBIDDEN_HW: `{K_SHARED_GU_ONLY}` uses forbidden {bad_hw}")
        smem_b, _ = parse_shared_decls(sh_only_body, {"R": 2})
        if smem_b > GU_DEDUP_RAW_SMEM_LIMIT_B:
            errs.append(
                f"R1_SHARED_GU_ONLY_SMEM_EXCEEDED: `{K_SHARED_GU_ONLY}` static SMEM={smem_b} B > {GU_DEDUP_RAW_SMEM_LIMIT_B} B"
            )

    # 4) R=1 gu Shared branch: eliminate simultaneous x0..x7 cache & simultaneous g/u weight loads
    r1_def = extract_kernel_def(clean, K_R1_GU)
    if r1_def:
        r1_body = r1_def[2]
        r1_sh = (
            extract_if_branch(r1_body, pos_is_sh_pat)
            or extract_if_branch(r1_body, r"[^)!]*\bHAS_SH\b[^)!]*\bsh_slot\b[^)!]*")
            or extract_if_branch(r1_body, r"[^)!]*\bHAS_SHARED\b[^)!]*")
        )
        if not r1_sh:
            errs.append(f"R1_R1_GU_SHARED_LIVE_PEAK: `{K_R1_GU}` missing Shared branch")
        else:
            has_x0_x7 = all(re.search(rf"\bx{i}\b", r1_sh) for i in range(8))
            has_dual_gu_load = bool(re.search(r"\bwg_u4\s*\[", r1_sh) and re.search(r"\bwu_u4\s*\[", r1_sh))
            has_dual_wptr = bool(re.search(r"\bwgp\b", r1_sh) and re.search(r"\bwup\b", r1_sh))
            if has_x0_x7 or has_dual_gu_load or has_dual_wptr:
                errs.append(
                    f"R1_R1_GU_SHARED_LIVE_PEAK: `{K_R1_GU}` Shared branch still retains live VGPR peak "
                    f"(x0..x7={has_x0_x7}, dual_wg_wu={has_dual_gu_load}, dual_wgp_wup={has_dual_wptr})"
                )

    return errs


def _find_scalar_park_decls(decls: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Find `__shared__` struct/array parking declarations intended to hold cold scalar pointers."""
    parks: List[Dict[str, Any]] = []
    for d in decls:
        name = (d.get("name") or "").lower()
        tag = (d.get("tag") or "").lower()
        raw = (d.get("raw") or "").lower()
        is_named_park = ("park" in name) or ("park" in tag) or (name in ("s_p", "sp_args", "s_args"))
        # A scalar cold-pointer park must be a struct (or >= 24 B u64-backed parking object)
        if is_named_park:
            parks.append(d)
        elif d["kind"] == "struct" and name != "sm" and ("uint64_t" in raw or "uintptr_t" in raw):
            parks.append(d)
    return parks


def audit_r2_dedup_gu_routed(hip_src: str) -> List[str]:
    """R2: dedup_gu scalar-only s_park + const volatile + 32-bit dst + SMEM <= 2500 B + n9 anchors."""
    errs: List[str] = []
    clean = strip_comments_and_strings(hip_src)
    gu_def = extract_kernel_def(clean, K_DEDUP_GU)
    if not gu_def:
        return [f"R2_MISSING_KERNEL: `{K_DEDUP_GU}` not found"]
    body = gu_def[2]

    # 1) LP64 static SMEM across R in {2, 4, 8}
    decls_r2: List[Dict[str, Any]] = []
    for r_val in (2, 4, 8):
        smem_b, decls = parse_shared_decls(body, {"R": r_val})
        if r_val == 2:
            decls_r2 = decls
        if smem_b > GU_DEDUP_RAW_SMEM_LIMIT_B:
            errs.append(
                f"R2_GU_SMEM_EXCEEDED: `{K_DEDUP_GU}<R={r_val}>` static SMEM={smem_b} B > {GU_DEDUP_RAW_SMEM_LIMIT_B} B"
            )

    # 2) Scalar-only cold pointer s_park (no direct T* pointer fields, must hold cold 64-bit addr scalars >= 32 B)
    parks = _find_scalar_park_decls(decls_r2)
    valid_scalar_park = None
    ptr_violation_fields: List[str] = []
    for p in parks:
        if p["has_pointer"]:
            ptr_violation_fields.extend(p["pointer_fields"])
            continue
        raw = p.get("raw", "")
        has_u64_slot = bool(re.search(r"\b(?:uint64_t|uintptr_t|unsigned\s+long\s+long|size_t)\b", raw))
        if p["size"] >= 32 and not p["unknown"] and has_u64_slot:
            valid_scalar_park = p
    if ptr_violation_fields or valid_scalar_park is None:
        errs.append(
            f"R2_GU_SPARK_MISSING_OR_HAS_PTR: `{K_DEDUP_GU}` requires a scalar-only (>=32 B, uint64_t/uintptr_t, "
            f"zero raw T* fields) __shared__ cold-pointer park (ptr_fields={ptr_violation_fields}, "
            f"found_parks={[(p.get('name'), p.get('size'), p.get('has_pointer')) for p in parks]})"
        )

    # 3) const volatile anti-LICM read of s_park
    has_volatile_read = bool(
        re.search(r"\b(?:const\s+volatile|volatile\s+const|__volatile__|HERD_MOE_SMEM_RO_REF)\b", body)
    )
    if not has_volatile_read:
        errs.append(
            f"R2_GU_MISSING_VOLATILE_READ: `{K_DEDUP_GU}` missing `const volatile` / `__volatile__` read of s_park to block LICM"
        )

    # 4) 32-bit dst indexing (forbid 64-bit packed dst assembly)
    has_64bit_dst = bool(
        re.search(r"\buint64_t\s+\w+\s*=\s*uint64_t\s*\([^;]*\)\s*\|\s*\(\s*uint64_t\s*\([^;]*\)\s*<<\s*32", body)
        or re.search(r"<<\s*32\s*\)\s*;[^;]*>>\s*\(\s*off\s*\*\s*8", body)
    )
    has_32bit_dst = bool(
        re.search(r"\[\s*off\w*\s*>>\s*2\s*\]\s*>>\s*\(\s*\(\s*off\w*\s*&\s*2\s*\)\s*(?:\*\s*8|<<\s*3)\s*\)", body)
        or re.search(r"\[\s*\(\s*off\w*\s*>>\s*2\s*\)\s*\]\s*>>\s*\(\s*\(\s*off\w*\s*&\s*2\s*\)\s*(?:\*\s*8|<<\s*3)\s*\)", body)
        or re.search(r"off\w*\s*>>\s*2[^;]*off\w*\s*&\s*2", body)
    )
    if has_64bit_dst or not has_32bit_dst:
        errs.append(
            f"R2_GU_64BIT_DST_PACKED: `{K_DEDUP_GU}` must use 32-bit `dst[off >> 2] >> ((off & 2) * 8)` indexing "
            f"and remove 64-bit `packed` dst assembly (has_64bit={has_64bit_dst}, has_32bit={has_32bit_dst})"
        )

    # 5) Hardware prohibition: 0 atomic*, 0 __shfl_down[_sync]
    bad_hw = _has_forbidden_atomic_or_shfl_down(body)
    if bad_hw:
        errs.append(f"R2_GU_FORBIDDEN_ATOMIC_OR_SHFL_DOWN: `{K_DEDUP_GU}` uses forbidden {bad_hw}")

    # 6) Preserve all 6 musa_wave_n9 anchors
    n9_anchors = [
        ("u3_gu_half_sum(", r"\bu3_gu_half_sum\s*\("),
        ("if (h == 0) __syncthreads();", r"\bif\s*\(\s*h\s*==\s*0\s*\)\s*__syncthreads\s*\(\s*\)\s*;"),
        ("dst_idx >> 3", r"\bdst_idx\s*>>\s*3\b"),
        ("load_row < m_sub", r"\bload_row\s*<\s*m_sub\b"),
        ("off < tot_cnt", r"\boff\s*<\s*tot_cnt\b"),
        ("if (off + kSubR < tot_cnt) __syncthreads();", r"\bif\s*\(\s*off\s*\+\s*kSubR\s*<\s*tot_cnt\s*\)\s*__syncthreads\s*\(\s*\)\s*;"),
    ]
    missing_n9 = [label for label, pat in n9_anchors if not re.search(pat, body)]
    if missing_n9:
        errs.append(f"R2_GU_N9_ANCHOR_BROKEN: `{K_DEDUP_GU}` broke musa_wave_n9 anchor(s): {missing_n9}")

    return errs


def _check_swmax_swsum_separate(decls: Sequence[Dict[str, Any]]) -> bool:
    """Verify s_wmax and s_wsum exist as separate fields in a struct (NOT union siblings)."""
    def _walk(node: Dict[str, Any]) -> Optional[bool]:
        members = node.get("members") or []
        if not members:
            return None
        direct_names = set()
        for m in members:
            direct_names.update(m.get("names") or [])
            if m.get("name"):
                direct_names.add(m["name"])
        if "s_wmax" in direct_names and "s_wsum" in direct_names:
            return node["kind"] == "struct"
        for m in members:
            res = _walk(m)
            if res is not None:
                return res
        return None

    # Also allow top-level separate __shared__ declarations
    top_names = set()
    for d in decls:
        top_names.update(d.get("names") or [])
        if d.get("name"):
            top_names.add(d["name"])
    if "s_wmax" in top_names and "s_wsum" in top_names:
        return True
    for d in decls:
        res = _walk(d)
        if res is not None:
            return res
    return False


def _extract_env_flag_body(raw_no_comments: str, ident: str) -> Optional[str]:
    """Extract body of either an IIFE lambda `bool <ident> = [...] { ... }();` or a function `<ident>(...) { ... }`."""
    m_iife = re.search(
        r"\b(?:static\s+)?(?:const\s+)?bool\s+" + re.escape(ident) + r"\s*=\s*\[[^\]]*\]\s*(?:\([^)]*\))?\s*\{",
        raw_no_comments,
    )
    if m_iife:
        lb = raw_no_comments.find("{", m_iife.start())
        rb = find_matching(raw_no_comments, lb, "{", "}")
        if rb >= 0:
            return raw_no_comments[lb + 1:rb]
    fdef = extract_function_def_any(raw_no_comments, ident)
    return fdef[2] if fdef else None


def _check_single_env_flag_default_off(flag_name: str, body: str) -> List[str]:
    """Verify a C++ env-parsing body defaults to false when HERD_MUSA_U3_EXPERTS is unset/empty."""
    errs: List[str] = []
    if "HERD_MUSA_U3_EXPERTS" not in body:
        return [f"R3_U3_ENV_DEFAULT_NOT_OFF: `{flag_name}` does not read `HERD_MUSA_U3_EXPERTS`"]

    # Reject default-ON patterns:
    #   1) `if (!v || !*v) return true;`
    #   2) `return !(v && ...);` (opt-out default-ON style)
    #   3) `return !v || ...;`
    #   4) `bool ... = true; ...`
    if re.search(r"if\s*\(\s*!\s*\w+\s*(?:\|\|\s*!\s*\*\s*\w+\s*)?\)\s*return\s+true\b", body):
        errs.append(f"R3_U3_ENV_DEFAULT_NOT_OFF: `{flag_name}` returns true when env is unset/empty")
    if re.search(r"\breturn\s+!\s*\(\s*\w+\s*&&", body):
        errs.append(f"R3_U3_ENV_DEFAULT_NOT_OFF: `{flag_name}` uses opt-out default-ON `return !(v && ...)`")
    if re.search(r"\breturn\s+!\s*\w+\s*\|\|", body):
        errs.append(f"R3_U3_ENV_DEFAULT_NOT_OFF: `{flag_name}` uses default-ON `return !v || ...`")
    if re.search(r"=\s*true\s*;\s*(?:if\s*\(\s*\w+\b|const\s+char)", body):
        errs.append(f"R3_U3_ENV_DEFAULT_NOT_OFF: `{flag_name}` initializes default to true")

    # Must positively require non-null env (either `if (!v...) return false;` or `return v && ...`)
    has_false_guard = bool(
        re.search(r"if\s*\(\s*!\s*\w+\s*(?:\|\|\s*!\s*\*\s*\w+\s*)?\)\s*return\s+false\b", body)
        or re.search(r"\breturn\s+\w+\s*&&\s*(?:\*\s*\w+|\w+\s*\[\s*0\s*\]|(?:\(\s*)?(?:std::)?strcmp)", body)
        or re.search(r"\bif\s*\(\s*\w+\s*&&\s*(?:\*\s*\w+|\w+\s*\[\s*0\s*\])", body)
    )
    if not has_false_guard:
        errs.append(f"R3_U3_ENV_DEFAULT_NOT_OFF: `{flag_name}` lacks explicit default-false guard on unset/empty env")
    return errs


def _audit_u3_env_default_off(seams_src: str) -> List[str]:
    """Verify HERD_MUSA_U3_EXPERTS defaults to OFF in seams.cpp (handles IIFE lambda & functions)."""
    raw_no_comments = re.sub(r"//[^\n]*", "", seams_src)
    raw_no_comments = re.sub(r"/\*.*?\*/", " ", raw_no_comments, flags=re.DOTALL)

    on_body = _extract_env_flag_body(raw_no_comments, "u3_experts_on")
    if on_body is None:
        return ["R3_U3_ENV_DEFAULT_NOT_OFF: `u3_experts_on` not found in seams.cpp"]

    errs = _check_single_env_flag_default_off("u3_experts_on", on_body)
    main_body = _extract_env_flag_body(raw_no_comments, "u3_experts_main_only")
    if main_body is not None:
        errs.extend(_check_single_env_flag_default_off("u3_experts_main_only", main_body))
    return errs


def audit_r3_dedup_down_and_guards(hip_src: str, seams_src: str) -> List[str]:
    """R3: dedup_down m_inv sunk after for(seg) + compact s_park <= 48 B + R=2 SMEM <= 1200 B + guards."""
    errs: List[str] = []
    clean = strip_comments_and_strings(hip_src)

    # 1) dedup_down kernel
    dn_def = extract_kernel_def(clean, K_DEDUP_DOWN)
    if not dn_def:
        errs.append(f"R3_MISSING_KERNEL: `{K_DEDUP_DOWN}` not found")
    else:
        body = dn_def[2]

        # 1a) LP64 static SMEM iron law: R=2 <= 1200 B, R=4/8 <= 2250 B
        smem_r2, decls_r2 = parse_shared_decls(body, {"R": 2})
        if smem_r2 > DOWN_DEDUP_R2_RAW_SMEM_LIMIT_B:
            errs.append(
                f"R3_DOWN_SMEM_EXCEEDED: `{K_DEDUP_DOWN}<R=2>` static SMEM={smem_r2} B > {DOWN_DEDUP_R2_RAW_SMEM_LIMIT_B} B"
            )
        for r_val in (4, 8):
            smem_rn, _ = parse_shared_decls(body, {"R": r_val})
            if smem_rn > DOWN_DEDUP_R48_RAW_SMEM_LIMIT_B:
                errs.append(
                    f"R3_DOWN_SMEM_EXCEEDED: `{K_DEDUP_DOWN}<R={r_val}>` static SMEM={smem_rn} B > {DOWN_DEDUP_R48_RAW_SMEM_LIMIT_B} B"
                )

        # 1b) s_wmax / s_wsum separate (non-union)
        if not _check_swmax_swsum_separate(decls_r2):
            errs.append(
                f"R3_DOWN_SWMAX_SWSUM_ALIASED: `{K_DEDUP_DOWN}` must keep `s_wmax` and `s_wsum` separate (non-union)"
            )

        # 1c) Compact scalar-only s_park <= 48 B (no raw T* pointers)
        parks = _find_scalar_park_decls(decls_r2)
        valid_park = None
        ptr_fields: List[str] = []
        oversize_parks: List[Tuple[str, int]] = []
        for p in parks:
            if p["has_pointer"]:
                ptr_fields.extend(p["pointer_fields"])
                continue
            raw = p.get("raw", "")
            has_u64 = bool(re.search(r"\b(?:uint64_t|uintptr_t|unsigned\s+long\s+long|size_t)\b", raw))
            if p["size"] > DOWN_DEDUP_SPARK_LIMIT_B:
                oversize_parks.append((p.get("name", ""), p["size"]))
            elif p["size"] >= 24 and not p["unknown"] and has_u64:
                valid_park = p
        if ptr_fields or oversize_parks or valid_park is None:
            errs.append(
                f"R3_DOWN_SPARK_MISSING_PTR_OR_OVER_48B: `{K_DEDUP_DOWN}` requires compact scalar-only s_park "
                f"(24..{DOWN_DEDUP_SPARK_LIMIT_B} B, uint64_t/uintptr_t, zero raw T* fields; "
                f"ptr_fields={ptr_fields}, oversize={oversize_parks}, "
                f"found={[(p.get('name'), p.get('size'), p.get('has_pointer')) for p in parks]})"
            )

        # 1d) const volatile anti-LICM read
        if not re.search(r"\b(?:const\s+volatile|volatile\s+const|__volatile__|HERD_MOE_SMEM_RO_REF)\b", body):
            errs.append(
                f"R3_DOWN_MISSING_VOLATILE_READ: `{K_DEDUP_DOWN}` missing `const volatile` / `__volatile__` read of s_park"
            )

        # 1e) 32-bit dst indexing (forbid 64-bit d_full)
        has_64bit_dfull = bool(
            re.search(r"\buint64_t\s+\w+\s*=\s*uint64_t\s*\([^;]*\)\s*\|\s*\(\s*uint64_t\s*\([^;]*\)\s*<<\s*32", body)
            or re.search(r"\bd_full\b", body)
        )
        has_32bit_dst = bool(
            re.search(r"\[\s*off\w*\s*>>\s*2\s*\]\s*>>\s*\(\s*\(\s*off\w*\s*&\s*2\s*\)\s*(?:\*\s*8|<<\s*3)\s*\)", body)
            or re.search(r"\[\s*\(\s*off\w*\s*>>\s*2\s*\)\s*\]\s*>>\s*\(\s*\(\s*off\w*\s*&\s*2\s*\)\s*(?:\*\s*8|<<\s*3)\s*\)", body)
            or re.search(r"off\w*\s*>>\s*2[^;]*off\w*\s*&\s*2", body)
        )
        if has_64bit_dfull or not has_32bit_dst:
            errs.append(
                f"R3_DOWN_64BIT_DST_FULL: `{K_DEDUP_DOWN}` must use 32-bit `dst[off >> 2] >> ((off & 2) * 8)` indexing "
                f"and remove 64-bit `d_full` (has_64bit={has_64bit_dfull}, has_32bit={has_32bit_dst})"
            )

        # 1f) m_inv strictly sunk AFTER `for (... seg ...)` closes inside the `for (... off ...)` loop
        off_loop = extract_for_loop(body, r"\boff\b")
        if not off_loop:
            errs.append(f"R3_DOWN_MINV_NOT_SUNK_AFTER_SEG: `{K_DEDUP_DOWN}` missing Routed `for (off)` loop")
        else:
            off_start, _off_end, _off_hdr, off_body = off_loop
            pre_off = body[:off_start]
            # Fail immediately if m_inv is hoisted before `for (off)`
            if re.search(r"\bm_inv\b", pre_off):
                errs.append(
                    f"R3_DOWN_MINV_NOT_SUNK_AFTER_SEG: `{K_DEDUP_DOWN}` still computes/hoists `m_inv` before `for (off)`"
                )
            else:
                seg_loop = extract_for_loop(off_body, r"\bseg\b")
                if not seg_loop:
                    errs.append(
                        f"R3_DOWN_MINV_NOT_SUNK_AFTER_SEG: `{K_DEDUP_DOWN}` missing `for (seg)` loop inside `for (off)`"
                    )
                else:
                    _seg_start, seg_end, _seg_hdr, _seg_body = seg_loop
                    before_seg_end = off_body[:seg_end]
                    after_seg_end = off_body[seg_end:]
                    if re.search(r"\bm_inv\b", before_seg_end):
                        errs.append(
                            f"R3_DOWN_MINV_NOT_SUNK_AFTER_SEG: `{K_DEDUP_DOWN}` computes `m_inv` before `for (seg)` closes"
                        )
                    elif not re.search(r"\bm_inv\b", after_seg_end):
                        errs.append(
                            f"R3_DOWN_MINV_NOT_SUNK_AFTER_SEG: `{K_DEDUP_DOWN}` missing sunk `m_inv` load after `for (seg)`"
                        )

        # 1g) Hardware prohibitions
        bad_hw = _has_forbidden_atomic_or_shfl_down(body)
        if bad_hw:
            errs.append(f"R3_DOWN_FORBIDDEN_ATOMIC_OR_SHFL_DOWN: `{K_DEDUP_DOWN}` uses forbidden {bad_hw}")

        # 1h) musa_wave_n9b Shared inline anchors + Routed barrier anchor
        sh_block = extract_if_branch(body, r"(?:[^)!]*&&\s*)?\bis_sh\b[^)!]*")
        if not sh_block:
            errs.append(f"R3_DOWN_SHARED_N9B_BROKEN: `{K_DEDUP_DOWN}` missing `if (is_sh)` branch")
        else:
            if re.search(r"\bu4_down_two_tiles\s*\(", sh_block):
                errs.append(
                    f"R3_DOWN_SHARED_N9B_BROKEN: `{K_DEDUP_DOWN}` Shared branch must NOT call `u4_down_two_tiles` (keep inline)"
                )
            has_has1 = bool(re.search(r"\bconst\s+bool\s+has1\s*=\s*\(\s*m_sub\s*>=\s*2\s*\)\s*;", sh_block))
            has_inline_deq = bool(
                re.search(
                    r"float\s*\(\s*int32_t\s*\(\s*a0\s*-\s*bias\s*-\s*\(\s*sm\.w\.shs\s*\[\s*0\s*\]\s*<<\s*3\s*\)"
                    r"\s*\+\s*\(\s*512u?\s*<<\s*10\s*\)\s*\)\s*\)\s*\*\s*\(\s*scale\s*\*\s*sm\.w\.hsc\s*\[\s*0\s*\]\s*\)",
                    sh_block,
                )
            )
            if not (has_has1 and has_inline_deq):
                errs.append(
                    f"R3_DOWN_SHARED_N9B_BROKEN: `{K_DEDUP_DOWN}` Shared branch lost musa_wave_n9b inline anchor "
                    f"(has1={has_has1}, inline_deq={has_inline_deq})"
                )
        if not re.search(r"\bif\s*\(\s*off\s*\+\s*kSubR\s*<\s*tot_cnt\s*\)\s*__syncthreads\s*\(\s*\)\s*;", body):
            errs.append(
                f"R3_DOWN_SHARED_N9B_BROKEN: `{K_DEDUP_DOWN}` Routed branch lost `if (off + kSubR < tot_cnt) __syncthreads();`"
            )

    # 2) down_fw256_r128 SMEM strictly in [584, 640] B
    r1_dn_def = extract_kernel_def(clean, K_R1_DOWN)
    if not r1_dn_def:
        errs.append(f"R3_MISSING_KERNEL: `{K_R1_DOWN}` not found")
    else:
        r1_smem, _ = parse_shared_decls(r1_dn_def[2], {})
        if not (DOWN_R128_RAW_SMEM_MIN_B <= r1_smem <= DOWN_R128_RAW_SMEM_MAX_B):
            errs.append(
                f"R3_DOWN_R128_SMEM_OUT_OF_RANGE: `{K_R1_DOWN}` static SMEM={r1_smem} B "
                f"not in [{DOWN_R128_RAW_SMEM_MIN_B}, {DOWN_R128_RAW_SMEM_MAX_B}] B"
            )

    # 3) HERD_MUSA_U3_EXPERTS default OFF in seams.cpp
    errs.extend(_audit_u3_env_default_off(seams_src))

    return errs


# =============================================================================
# Layer 3: R4 real g++ -O2 -std=c++17 compiled 0-ULP CCT Oracle + 4 NCs
# =============================================================================

R4_CPP17_ORACLE_SOURCE = r"""
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

static inline uint32_t dp4a_u8(uint32_t a, uint32_t b, uint32_t acc) {
    uint32_t s = acc;
    for (int i = 0; i < 4; ++i) {
        s += ((a >> (i * 8)) & 0xFFu) * ((b >> (i * 8)) & 0xFFu);
    }
    return s;
}

static inline float silu_f(float x) {
    return x / (1.0f + std::exp(-x));
}

static inline float apply_clamp(float v, float lim) {
    if (lim <= 0.0f) return v;
    if (v > lim) return lim;
    if (v < -lim) return -lim;
    return v;
}

// Deterministic xorshift32 for reproducible adversarial inputs
struct Rng {
    uint32_t s;
    explicit Rng(uint32_t seed) : s(seed ? seed : 1u) {}
    uint32_t next() {
        uint32_t x = s;
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        s = x;
        return x;
    }
    uint32_t u8_pack(int dist) {
        if (dist == 2) return 0x80808080u; // exact zero-centered unsigned-offset bytes
        uint32_t w = 0;
        for (int i = 0; i < 4; ++i) {
            uint32_t v;
            if (dist == 1) {
                v = 1u + (next() % 120u); // all negative signed values (-127..-8)
            } else if (dist == 3) {
                v = (next() & 1u) ? 255u : 1u; // extreme +/-127 saturation
            } else {
                v = 1u + (next() % 255u); // mixed full-range [1..255]
            }
            w |= (v << (i * 8));
        }
        return w;
    }
    uint32_t u4_pack(int dist) {
        if (dist == 2) return 0x88888888u; // centered nibbles (8)
        uint32_t w = 0;
        for (int i = 0; i < 8; ++i) {
            uint32_t q = (dist == 3) ? ((next() & 1u) ? 15u : 0u) : (next() & 15u);
            w |= (q << (i * 4));
        }
        return w;
    }
    uint32_t u3_pack(int dist) {
        if (dist == 2) return 0u;
        uint32_t w = 0;
        for (int i = 0; i < 10; ++i) {
            uint32_t q = (dist == 3) ? ((next() & 1u) ? 7u : 0u) : (next() & 7u);
            w |= (q << (i * 3));
        }
        return w;
    }
};

static inline bool f32_bit_eq(float a, float b) {
    uint32_t ua = 0, ub = 0;
    std::memcpy(&ua, &a, 4);
    std::memcpy(&ub, &b, 4);
    return ua == ub;
}

// ============================================================================
// Oracle 1: Shared U4 GU — old half=0/1 dual-ptr vs new SPLIT_PROJ single-ptr
// ============================================================================
static bool run_shared_split_proj_case(int R_mode, int m_sub, float clamp_lim, int dist, int bug_mode) {
    // 16 tiles of 128 elements = 2048 input dims; 64 output rows modeled per CTA.
    // Every output row has 16 tiles x 4 words (each word has 8 u4 nibbles -> 2 u8-packed dp4a).
    constexpr int kTiles = 16;
    constexpr int kWordsPerTile = 16; // 16 * 8 = 128 elems -> 32 u8-packed uint32s
    constexpr int kOutRows = 8;

    Rng rng(uint32_t(1009 * R_mode + 97 * m_sub + 31 * dist + int(clamp_lim * 10) + 7));

    std::vector<uint32_t> x_u8(size_t(m_sub) * kTiles * kWordsPerTile * 2u);
    std::vector<uint32_t> x_sum(size_t(m_sub), 0u);
    std::vector<float> x_sc(size_t(m_sub), 0.0f);

    for (int r = 0; r < m_sub; ++r) {
        uint32_t s = 0;
        for (int i = 0; i < kTiles * kWordsPerTile * 2; ++i) {
            uint32_t w = rng.u8_pack(dist);
            x_u8[size_t(r) * kTiles * kWordsPerTile * 2u + size_t(i)] = w;
            for (int b = 0; b < 4; ++b) s += (w >> (b * 8)) & 0xFFu;
        }
        x_sum[r] = s;
        x_sc[r] = (dist == 2) ? 0.0f : (dist == 3 ? 0.125f : 0.0078125f * float(1 + (r & 3)));
    }

    std::vector<uint32_t> wg(size_t(kOutRows) * kTiles * kWordsPerTile);
    std::vector<uint32_t> wu(size_t(kOutRows) * kTiles * kWordsPerTile);
    std::vector<uint32_t> g_bias(kOutRows, 0u), u_bias(kOutRows, 0u);
    std::vector<float> g_sc(kOutRows, 0.0f), u_sc(kOutRows, 0.0f);

    for (int o = 0; o < kOutRows; ++o) {
        uint32_t gb = 0, ub = 0;
        for (int i = 0; i < kTiles * kWordsPerTile; ++i) {
            uint32_t gw = rng.u4_pack(dist);
            uint32_t uw = rng.u4_pack(dist);
            wg[size_t(o) * kTiles * kWordsPerTile + size_t(i)] = gw;
            wu[size_t(o) * kTiles * kWordsPerTile + size_t(i)] = uw;
            for (int nib = 0; nib < 8; ++nib) {
                gb += ((gw >> (nib * 4)) & 15u) * 128u;
                ub += ((uw >> (nib * 4)) & 15u) * 128u;
            }
        }
        g_bias[o] = gb;
        u_bias[o] = ub;
        g_sc[o] = (dist == 3) ? -0.0625f : (0.015625f * float(1 + (o % 5)) * ((o & 1) ? -1.0f : 1.0f));
        u_sc[o] = (dist == 3) ? 0.09375f : (0.01171875f * float(1 + (o % 3)) * ((o & 2) ? -1.0f : 1.0f));
    }

    auto dot_tile = [&](const uint32_t* w_row, int r, int t) -> uint32_t {
        uint32_t acc = 0;
        const size_t w_off = size_t(t) * kWordsPerTile;
        const size_t x_off = size_t(r) * kTiles * kWordsPerTile * 2u + size_t(t) * kWordsPerTile * 2u;
        for (int j = 0; j < kWordsPerTile; ++j) {
            uint32_t pw = w_row[w_off + size_t(j)];
            uint32_t lo = ((pw & 0x0000000Fu)) | ((pw & 0x000000F0u) << 4)
                        | ((pw & 0x00000F00u) << 8) | ((pw & 0x0000F000u) << 12);
            uint32_t hi = ((pw >> 16) & 0x0000000Fu) | (((pw >> 16) & 0x000000F0u) << 4)
                        | (((pw >> 16) & 0x00000F00u) << 8) | (((pw >> 16) & 0x0000F000u) << 12);
            acc = dp4a_u8(lo, x_u8[x_off + size_t(2 * j)], acc);
            acc = dp4a_u8(hi, x_u8[x_off + size_t(2 * j + 1)], acc);
        }
        return acc;
    };

    // Reference: old half=0 (tiles 0..7) + half=1 (tiles 8..15) dual-pointer exchange
    std::vector<float> ref_out(size_t(m_sub) * kOutRows, 0.0f);
    for (int o = 0; o < kOutRows; ++o) {
        const uint32_t* wgp = wg.data() + size_t(o) * kTiles * kWordsPerTile;
        const uint32_t* wup = wu.data() + size_t(o) * kTiles * kWordsPerTile;
        for (int r = 0; r < m_sub; ++r) {
            uint32_t ag_lo = 0, ag_hi = 0, au_lo = 0, au_hi = 0;
            for (int t = 0; t < 8; ++t) {
                ag_lo += dot_tile(wgp, r, t);
                au_lo += dot_tile(wup, r, t);
            }
            for (int t = 8; t < 16; ++t) {
                ag_hi += dot_tile(wgp, r, t);
                au_hi += dot_tile(wup, r, t);
            }
            uint32_t ag = ag_lo + ag_hi;
            uint32_t au = au_lo + au_hi;
            float fg = float(int32_t(ag - g_bias[o] - (x_sum[r] << 3) + (2048u << 10))) * (g_sc[o] * x_sc[r]);
            float fu = float(int32_t(au - u_bias[o] - (x_sum[r] << 3) + (2048u << 10))) * (u_sc[o] * x_sc[r]);
            ref_out[size_t(r) * kOutRows + size_t(o)] = apply_clamp(silu_f(fg) * fu, clamp_lim);
        }
    }

    // Candidate: new SPLIT_PROJ (proj=1 computes Up all 16 tiles -> sm.sp_u; proj=0 computes Gate all 16 tiles -> merge)
    std::vector<float> sp_u(size_t(m_sub) * kOutRows, 0.0f);
    std::vector<float> new_out(size_t(m_sub) * kOutRows, 0.0f);

    const int tiles_limit = (bug_mode == 1) ? 8 : kTiles; // NC1: forget to extend tile loop from 8 to 16
    const int passes = (R_mode == 1) ? 1 : 2;
    const int tiles_per_pass = tiles_limit / passes;

    for (int proj = 1; proj >= 0; --proj) {
        for (int o = 0; o < kOutRows; ++o) {
            const uint32_t* wp = (proj ? wu.data() : wg.data()) + size_t(o) * kTiles * kWordsPerTile;
            uint32_t bias = proj ? u_bias[o] : g_bias[o];
            float sc = proj ? u_sc[o] : g_sc[o];
            uint32_t acc[2] = {0u, 0u};
            for (int pass = 0; pass < passes; ++pass) {
                for (int lt = 0; lt < tiles_per_pass; ++lt) {
                    int t = pass * tiles_per_pass + lt;
                    for (int r = 0; r < m_sub; ++r) {
                        acc[r] += dot_tile(wp, r, t);
                    }
                }
            }
            for (int r = 0; r < m_sub; ++r) {
                uint32_t center = (bug_mode == 4) ? (1024u << 10) : (2048u << 10); // NC4: corrupted center offset
                float fv = float(int32_t(acc[r] - bias - (x_sum[r] << 3) + center)) * (sc * x_sc[r]);
                if (proj == 1) {
                    sp_u[size_t(r) * kOutRows + size_t(o)] = fv;
                } else {
                    float fu = sp_u[size_t(r) * kOutRows + size_t(o)];
                    new_out[size_t(r) * kOutRows + size_t(o)] = apply_clamp(silu_f(fv) * fu, clamp_lim);
                }
            }
        }
    }

    for (size_t i = 0; i < ref_out.size(); ++i) {
        if (!f32_bit_eq(ref_out[i], new_out[i])) return false;
    }
    return true;
}

// ============================================================================
// Oracle 2: Routed U3_g256 Down — m_inv sunk after for(seg) + 32-bit dst[off>>2]
// ============================================================================
static bool run_routed_down_sunk_minv_case(int R_mode, int tot_cnt, int dist, int bug_mode) {
    // n_ff = 512 => 2 U3 groups of 256 elements (seg = 0, 1).
    // Up to 8 routed slots packed into 2 x uint32_t (dst[0] holds slots 0..3, dst[1] holds slots 4..7).
    constexpr int kSegs = 2;
    constexpr int kOutCols = 8;

    Rng rng(uint32_t(4099 * R_mode + 131 * tot_cnt + 17 * dist + 29));

    uint8_t slot_ids[8];
    uint32_t dst32[2] = {0u, 0u};
    for (int i = 0; i < 8; ++i) {
        slot_ids[i] = uint8_t((i * 7 + R_mode * 3 + dist) & 0x3Fu); // distinct slot IDs in 0..63
        dst32[i >> 2] |= uint32_t(slot_ids[i]) << ((i & 3) * 8);
    }
    uint64_t d_full64 = uint64_t(dst32[0]) | (uint64_t(dst32[1]) << 32);

    // Per-slot quantized hidden states for 2 segments of 256 elems
    std::vector<uint8_t> h_q(size_t(64) * kSegs * 256u, 0u);
    std::vector<int32_t> h_sum(size_t(64) * kSegs, 0);
    std::vector<float> h_sc(size_t(64), 0.0f);
    for (int sl = 0; sl < 64; ++sl) {
        h_sc[sl] = (dist == 2) ? 0.0f : (dist == 3 ? 0.0625f : 0.00390625f * float(1 + (sl % 7)));
        for (int seg = 0; seg < kSegs; ++seg) {
            int32_t hs = 0;
            for (int k = 0; k < 256; ++k) {
                uint8_t v = uint8_t((rng.u8_pack(dist) >> ((k & 3) * 8)) & 0xFFu);
                h_q[(size_t(sl) * kSegs + size_t(seg)) * 256u + size_t(k)] = v;
                hs += int32_t(v) - 128; // centered signed sum
            }
            h_sum[size_t(sl) * kSegs + size_t(seg)] = hs;
        }
    }

    // Per-column U3 weights (0..7) & per-segment (scale, min) metadata
    std::vector<uint8_t> w_q(size_t(kOutCols) * kSegs * 256u, 0u);
    std::vector<float> w_scale(size_t(kOutCols) * kSegs, 0.0f);
    std::vector<float> w_min(size_t(kOutCols) * kSegs, 0.0f);
    std::vector<float> inv_meta(size_t(kOutCols), 0.0f);
    for (int col = 0; col < kOutCols; ++col) {
        inv_meta[col] = (dist == 3) ? -0.1875f : (0.03125f * float(1 + (col % 4)) * ((col & 1) ? -1.0f : 1.0f));
        for (int seg = 0; seg < kSegs; ++seg) {
            for (int k = 0; k < 256; ++k) {
                w_q[(size_t(col) * kSegs + size_t(seg)) * 256u + size_t(k)] =
                    (dist == 2) ? 0u : uint8_t(rng.next() & 7u);
            }
            w_scale[size_t(col) * kSegs + size_t(seg)] =
                (dist == 3) ? 0.25f : 0.015625f * float(1 + ((col + seg) % 5));
            w_min[size_t(col) * kSegs + size_t(seg)] =
                (dist == 2) ? 0.0f : (dist == 3 ? -0.5f : -0.0625f * float(1 + ((col * 3 + seg) % 5)));
        }
    }

    auto dot_seg = [&](int col, int sl, int seg) -> int32_t {
        int32_t s = 0;
        const uint8_t* w = w_q.data() + (size_t(col) * kSegs + size_t(seg)) * 256u;
        const uint8_t* h = h_q.data() + (size_t(sl) * kSegs + size_t(seg)) * 256u;
        for (int k = 0; k < 256; ++k) {
            s += int32_t(w[k]) * (int32_t(h[k]) - 128);
        }
        return s;
    };

    std::vector<float> ref_y(size_t(tot_cnt) * kOutCols, 0.0f);
    std::vector<float> new_y(size_t(tot_cnt) * kOutCols, 0.0f);

    // Reference: m_inv hoisted before `for (off)` + 64-bit d_full shifting
    for (int col = 0; col < kOutCols; ++col) {
        const float m_inv_hoisted = inv_meta[col];
        for (int off = 0; off < tot_cnt; off += 2) {
            const int m_sub = (off + 2 <= tot_cnt) ? 2 : 1;
            int d0 = int((d_full64 >> (off * 8)) & 0xFFu);
            int d1 = (m_sub >= 2) ? int((d_full64 >> ((off + 1) * 8)) & 0xFFu) : d0;
            int ds[2] = {d0, d1};
            float acc[2] = {0.0f, 0.0f};
            for (int seg = 0; seg < kSegs; ++seg) {
                float sc = w_scale[size_t(col) * kSegs + size_t(seg)];
                float mn = w_min[size_t(col) * kSegs + size_t(seg)];
                for (int r = 0; r < m_sub; ++r) {
                    int32_t qdot = dot_seg(col, ds[r], seg);
                    int32_t hs = h_sum[size_t(ds[r]) * kSegs + size_t(seg)];
                    acc[r] += (float(qdot) * sc + float(hs) * mn) * h_sc[ds[r]];
                }
            }
            for (int r = 0; r < m_sub; ++r) {
                ref_y[size_t(off + r) * kOutCols + size_t(col)] = acc[r] + m_inv_hoisted * h_sc[ds[r]];
            }
        }
    }

    // Candidate: 32-bit dst[off >> 2] >> ((off & 2) * 8) + m_inv loaded AFTER `for (seg)` closes
    for (int col = 0; col < kOutCols; ++col) {
        for (int off = 0; off < tot_cnt; off += 2) {
            const int m_sub = (off + 2 <= tot_cnt) ? 2 : 1;
            uint32_t dpair = 0u;
            if (bug_mode == 2) {
                // NC2: wrong shift / index bug (forgets off >> 2 when off >= 4)
                dpair = dst32[0] >> ((off & 2) * 8);
            } else {
                dpair = dst32[off >> 2] >> ((off & 2) * 8);
            }
            int d0 = int(dpair & 0xFFu);
            int d1 = (m_sub >= 2) ? int((dpair >> 8) & 0xFFu) : d0;
            int ds[2] = {d0, d1};
            float acc[2] = {0.0f, 0.0f};
            for (int seg = 0; seg < kSegs; ++seg) {
                float sc = w_scale[size_t(col) * kSegs + size_t(seg)];
                float mn = w_min[size_t(col) * kSegs + size_t(seg)];
                for (int r = 0; r < m_sub; ++r) {
                    int32_t qdot = dot_seg(col, ds[r], seg);
                    int32_t hs = h_sum[size_t(ds[r]) * kSegs + size_t(seg)];
                    float mn_eff = (bug_mode == 3) ? -mn : mn; // NC3: wrong min sign
                    acc[r] += (float(qdot) * sc + float(hs) * mn_eff) * h_sc[ds[r]];
                }
            }
            // Sunk AFTER for(seg) closes!
            const float m_inv_sunk = inv_meta[col];
            for (int r = 0; r < m_sub; ++r) {
                new_y[size_t(off + r) * kOutCols + size_t(col)] = acc[r] + m_inv_sunk * h_sc[ds[r]];
            }
        }
    }

    for (size_t i = 0; i < ref_y.size(); ++i) {
        if (!f32_bit_eq(ref_y[i], new_y[i])) return false;
    }
    return true;
}

int main() {
    const int r_vals[] = {1, 2, 4, 8};
    const int tot_vals[] = {1, 2, 3, 5, 8};
    const float clamp_vals[] = {0.0f, 7.0f};
    const int dist_vals[] = {0, 1, 2, 3}; // mixed, all_neg, zero, extreme_min_scale

    int shared_pass = 0, shared_total = 0;
    for (int R : r_vals) {
        int m_max = (R == 1) ? 1 : 2;
        for (int m_sub = 1; m_sub <= m_max; ++m_sub) {
            for (float cl : clamp_vals) {
                for (int dist : dist_vals) {
                    ++shared_total;
                    if (!run_shared_split_proj_case(R, m_sub, cl, dist, 0)) {
                        std::fprintf(stderr, "FAIL shared R=%d m_sub=%d cl=%.1f dist=%d\n", R, m_sub, cl, dist);
                        return 1;
                    }
                    ++shared_pass;
                }
            }
        }
    }

    int routed_pass = 0, routed_total = 0;
    for (int R : r_vals) {
        for (int tot : tot_vals) {
            if (R == 1 && tot > 1) continue;
            if (R == 2 && tot > 2) continue;
            if (R == 4 && tot > 5) continue;
            for (int dist : dist_vals) {
                ++routed_total;
                if (!run_routed_down_sunk_minv_case(R, tot, dist, 0)) {
                    std::fprintf(stderr, "FAIL routed R=%d tot=%d dist=%d\n", R, tot, dist);
                    return 2;
                }
                ++routed_pass;
            }
        }
    }

    // 4 Mandatory Negative Controls: each MUST fail bit-exact match
    if (run_shared_split_proj_case(2, 2, 0.0f, 0, 1)) {
        std::fprintf(stderr, "FAIL NC1_SPLIT_PROJ_HALF_K_DROP unexpectedly passed!\n");
        return 11;
    }
    if (run_routed_down_sunk_minv_case(8, 8, 0, 2)) {
        std::fprintf(stderr, "FAIL NC2_DST32_BAD_SHIFT unexpectedly passed!\n");
        return 12;
    }
    if (run_routed_down_sunk_minv_case(4, 3, 3, 3)) {
        std::fprintf(stderr, "FAIL NC3_MINV_BAD_MIN_SIGN unexpectedly passed!\n");
        return 13;
    }
    if (run_shared_split_proj_case(2, 2, 0.0f, 1, 4)) {
        std::fprintf(stderr, "FAIL NC4_SCALE_OFFSET_CORRUPT unexpectedly passed!\n");
        return 14;
    }

    std::printf("PASS shared=%d/%d routed=%d/%d nc=4/4\n", shared_pass, shared_total, routed_pass, routed_total);
    return 0;
}
"""


# =============================================================================
# Layer 4: ELF `.note` JSON auditor (--elf-json CLI & self-tests)
# =============================================================================

def _extract_elf_kernel_records(elf_data: Any) -> List[Dict[str, Any]]:
    """Normalize n3 / raw msgpack / flat JSON ELF kernel lists into canonical dicts."""
    raw_list: List[Dict[str, Any]] = []
    if isinstance(elf_data, list):
        raw_list = elf_data
    elif isinstance(elf_data, dict):
        if "kernels" in elf_data and isinstance(elf_data["kernels"], list):
            raw_list = elf_data["kernels"]
        else:
            for v in elf_data.values():
                if isinstance(v, dict) and isinstance(v.get("kernels"), list):
                    raw_list.extend(v["kernels"])
                elif isinstance(v, list):
                    raw_list.extend(x for x in v if isinstance(x, dict))

    norm: List[Dict[str, Any]] = []
    for rec in raw_list:
        name = rec.get("name") or rec.get(".name") or rec.get("symbol") or ""
        vgpr = rec.get("vgpr")
        if vgpr is None:
            vgpr = rec.get("temp_reg_count", rec.get(".temp_reg_count"))
        smem = rec.get("smem")
        if smem is None:
            smem = rec.get("shared_memory_size", rec.get(".shared_memory_size"))
        priv = rec.get("priv")
        if priv is None:
            priv = rec.get("private_memory_size", rec.get(".private_memory_size", 0))
        atom = rec.get("atom")
        if atom is None:
            atom = rec.get("global_atomic_count", rec.get(".global_atomic_count", 0))
        norm.append({
            "name": str(name),
            "vgpr": int(vgpr) if vgpr is not None else -1,
            "smem": int(smem) if smem is not None else -1,
            "priv": int(priv) if priv is not None else -1,
            "atom": int(atom) if atom is not None else -1,
        })
    return norm


def audit_cdm15d_elf(elf_data: Any) -> List[str]:
    """Audit MTGPU ELF `.note` JSON for all 5 Wave CDM-15D U3 target kernel families."""
    errs: List[str] = []
    records = _extract_elf_kernel_records(elf_data)
    matched_by_family: Dict[str, List[Dict[str, Any]]] = {k: [] for k in TARGET_KERNELS}

    for rec in records:
        for fam in TARGET_KERNELS:
            if fam in rec["name"]:
                matched_by_family[fam].append(rec)

    for fam, recs in matched_by_family.items():
        if not recs:
            errs.append(f"ELF_MISSING_KERNEL_FAMILY: no ELF record matched `{fam}`")
            continue
        for r in recs:
            if r["vgpr"] < 0 or r["vgpr"] > MP21_VGPR_2CLUSTER:
                errs.append(f"ELF_VGPR_OVER_64: `{r['name']}` vgpr={r['vgpr']} > {MP21_VGPR_2CLUSTER}")
            if r["priv"] != 0:
                errs.append(f"ELF_NONZERO_PRIV_SPILL: `{r['name']}` priv={r['priv']} != 0")
            if r["atom"] != 0:
                errs.append(f"ELF_NONZERO_ATOMIC: `{r['name']}` atom={r['atom']} != 0")
            if r["smem"] < 0 or r["smem"] > MP21_SMEM_CLIFF:
                errs.append(f"ELF_SMEM_OVER_3072: `{r['name']}` smem={r['smem']} > {MP21_SMEM_CLIFF}")

    return errs


# =============================================================================
# Layer 5: Meta-QA fixtures (2 heterogeneous Goldens, pre-CDM15D baseline, 18 mutants)
# =============================================================================

GOLDEN_SEAMS_OFF = r"""
static const bool u3_experts_on = [] {
    const char* v = std::getenv("HERD_MUSA_U3_EXPERTS");
    return v && v[0] == '1';
}();
static const bool u3_experts_main_only = [] {
    const char* v = std::getenv("HERD_MUSA_U3_EXPERTS");
    return v && (std::strcmp(v, "main") == 0 || std::strcmp(v, "MAIN") == 0);
}();
"""

GOLDEN_SEAMS_STYLE_B = r"""
static bool u3_experts_on() {
    const char* env = std::getenv("HERD_MUSA_U3_EXPERTS");
    return env && *env && std::strcmp(env, "0") != 0;
}

static bool u3_experts_main_only() {
    const char* env = std::getenv("HERD_MUSA_U3_EXPERTS");
    if (!env || !*env) return false;
    return std::strcmp(env, "main") == 0;
}
"""

GOLDEN_HIP_STYLE_A = r"""
__device__ __forceinline__ void u3_gu_half_sum(int h) {}
__device__ __forceinline__ void u3_quant_h512_256t(uint32_t* sh) {}
__device__ __forceinline__ void u3_stream128_u4_rN(int seg) {}
__device__ __forceinline__ void u4_down_two_tiles(int a) {}

template <bool HAS_SH, int W>
__global__ void __launch_bounds__(256, 2)
imma_u3_moe_decode_gu_sk2_256_kernel(const uint4* sh_gate_u4, const uint4* sh_up_u4,
                                     const uint32_t* sx_in, float* out, int is_sh) {
    __shared__ uint32_t sx[512];
    __shared__ float sp_u[64];
    const int tid = int(threadIdx.x);
    if (is_sh) {
        const int proj = tid >> 7;
        const uint4* wp = proj ? sh_up_u4 : sh_gate_u4;
        uint32_t acc = 0u;
        for (int t = 0; t < 16; ++t) {
            uint4 w = wp[t * 16 + (tid & 15)];
            acc += __dp4a(w.x, sx[t * 32 + (tid & 31)], acc);
        }
        if (proj == 1) sp_u[tid & 63] = float(acc);
        __syncthreads();
        if (proj == 0) out[tid & 63] = float(acc) * sp_u[tid & 63];
        return;
    }
    u3_gu_half_sum(0);
}

template <bool HAS_SH>
__global__ void __launch_bounds__(128, 4)
imma_u3_moe_decode_down_fw256_r128_inline_q512_kernel(const float* h_in, float* out) {
    __shared__ uint32_t sh[130];
    __shared__ float s_wmax[8];
    __shared__ uint32_t s_wsum[8];
    const int tid = int(threadIdx.x);
    sh[tid] = uint32_t(h_in[tid]);
    s_wmax[tid & 7] = 1.0f;
    s_wsum[tid & 7] = sh[tid];
    out[tid] = s_wmax[tid & 7] + float(s_wsum[tid & 7]);
}

template <int R, bool HAS_SH>
__global__ void __launch_bounds__(256, 2)
imma_u3_moe_decode_gu_sk2_dedup_rN_256_kernel(
    const uint4* sh_gate_u4, const uint4* sh_up_u4, const float* x, float* out,
    const uint32_t* w_routed, const uint16_t* w_meta, int n, int tot_cnt, int is_sh) {
    constexpr int kSubR = 2;
    __shared__ union {
        uint32_t s_ti[R * 8];
        struct { uint32_t sx[520]; float sxs[8]; } work;
        struct { float sfu[64]; } sp;
        struct { float sp_u[64]; } sp_u4;
    } sm;
    __shared__ struct {
        uint64_t x_ptr;
        uint64_t out_ptr;
        uint64_t w_ptr;
        uint64_t meta_ptr;
        uint32_t dst[2];
        int e;
        int tot;
    } s_park;

    const int tid = int(threadIdx.x);
    if (tid == 0) {
        s_park.x_ptr = reinterpret_cast<uint64_t>(x);
        s_park.out_ptr = reinterpret_cast<uint64_t>(out);
        s_park.w_ptr = reinterpret_cast<uint64_t>(w_routed);
        s_park.meta_ptr = reinterpret_cast<uint64_t>(w_meta);
        s_park.dst[0] = 0x03020100u;
        s_park.dst[1] = 0x07060504u;
        s_park.e = 0;
        s_park.tot = tot_cnt;
    }
    __syncthreads();

    if (is_sh) {
        const int proj = tid >> 7;
        const uint4* wp = proj ? sh_up_u4 : sh_gate_u4;
        uint32_t a0 = 0u, a1 = 0u;
        for (int t = 0; t < 16; ++t) {
            uint4 w = wp[t * 16 + (tid & 15)];
            a0 = __dp4a(w.x, sm.work.sx[t * 16], a0);
            a1 = __dp4a(w.y, sm.work.sx[256 + t * 16], a1);
        }
        if (proj == 1) sm.sp_u4.sp_u[tid & 63] = float(a0 + a1);
        __syncthreads();
        if (proj == 0) out[tid & 63] = float(a0) * sm.sp_u4.sp_u[tid & 63];
        return;
    }

    const volatile auto& pk = s_park;
    const float* rx = reinterpret_cast<const float*>(pk.x_ptr);
    float* rout = reinterpret_cast<float*>(pk.out_ptr);
    for (int off = 0; off < tot_cnt; off += kSubR) {
        const int m_sub = (off + kSubR <= tot_cnt) ? kSubR : (tot_cnt - off);
        const uint32_t dpair = pk.dst[off >> 2] >> ((off & 2) * 8);
        const int dst_idx = int(dpair & 0xFFu);
        const int tok = dst_idx >> 3;
        const int load_row = tid >> 7;
        if (load_row < m_sub) sm.work.sx[tid] = uint32_t(rx[tok]);
        const int h = tid >> 7;
        u3_gu_half_sum(h);
        if (h == 0) __syncthreads();
        rout[dst_idx] = float(sm.work.sx[tid]);
        if (off + kSubR < tot_cnt) __syncthreads();
    }
}

template <int R, bool HAS_SH>
__global__ void __launch_bounds__(256, 2)
imma_u3_moe_decode_down_fw256_dedup_rN_inline_q512_kernel(
    const uint4* sh_w, const float* h_in, const uint16_t* down_meta_u3,
    float* out, int tot_cnt, int m_sub_in, int is_sh) {
    constexpr int kSubR = 2;
    __shared__ union {
        uint32_t s_ti[R * 8];
        struct {
            uint32_t sh[260];
            float s_wmax[8];
            uint32_t s_wsum[8];
            float hsc[2];
            uint32_t shs[4];
        } w;
    } sm;
    __shared__ struct {
        uint64_t h_ptr;
        uint64_t meta_ptr;
        uint64_t out_ptr;
        uint32_t dst[2];
        int e;
        int tot;
        int pad0;
        int pad1;
    } s_park; // 48 B exact (1128 + 48 = 1176 B <= 1200 B)

    const int tid = int(threadIdx.x);
    if (tid == 0) {
        s_park.h_ptr = reinterpret_cast<uint64_t>(h_in);
        s_park.meta_ptr = reinterpret_cast<uint64_t>(down_meta_u3);
        s_park.out_ptr = reinterpret_cast<uint64_t>(out);
        s_park.dst[0] = 0x03020100u;
        s_park.dst[1] = 0x07060504u;
        s_park.e = 0;
        s_park.tot = tot_cnt;
    }
    __syncthreads();

    if (is_sh) {
        const int m_sub = m_sub_in;
        const bool has1 = (m_sub >= 2);
        uint32_t a0 = 0u, bias = 0u;
        float scale = 1.0f;
        float y0 = float(int32_t(a0 - bias - (sm.w.shs[0] << 3) + (512u << 10))) * (scale * sm.w.hsc[0]);
        out[tid] = has1 ? y0 : y0 * 0.5f;
        return;
    }

    const volatile auto& pk = s_park;
    const uint16_t* rmeta = reinterpret_cast<const uint16_t*>(pk.meta_ptr);
    float* rout = reinterpret_cast<float*>(pk.out_ptr);
    for (int off = 0; off < tot_cnt; off += kSubR) {
        const uint32_t dpair = pk.dst[off >> 2] >> ((off & 2) * 8);
        const int d0 = int(dpair & 0xFFu);
        u3_quant_h512_256t(sm.w.sh);
        for (int seg = 0; seg < 2; ++seg) {
            u3_stream128_u4_rN(seg);
        }
        const uint32_t m_inv = uint32_t(rmeta[d0]);
        rout[d0] = float(m_inv);
        if (off + kSubR < tot_cnt) __syncthreads();
    }
}

__global__ void __launch_bounds__(256, 2)
imma_u4_shared_gu_only_r2_kernel(const uint4* sh_gate_u4, const uint4* sh_up_u4,
                                 const float* x, float* out) {
    __shared__ uint32_t sx[520];
    __shared__ float sp_u[64];
    const int tid = int(threadIdx.x);
    const int proj = tid >> 7;
    const uint4* wp = proj ? sh_up_u4 : sh_gate_u4;
    uint32_t a0 = 0u, a1 = 0u;
    for (int t = 0; t < 16; ++t) {
        uint4 w = wp[t * 16 + (tid & 15)];
        a0 = __dp4a(w.x, sx[t * 16], a0);
        a1 = __dp4a(w.y, sx[256 + t * 16], a1);
    }
    if (proj == 1) sp_u[tid & 63] = float(a0 + a1);
    __syncthreads();
    if (proj == 0) out[tid & 63] = float(a0) * sp_u[tid & 63];
}
"""

GOLDEN_HIP_STYLE_B = r"""
__device__ __forceinline__ void u3_gu_half_sum(int h) {}
__device__ __forceinline__ void u3_quant_h512_256t(uint32_t* sh) {}
__device__ __forceinline__ void u3_stream128_u4_rN(int seg) {}

template <bool HAS_SH, int W>
__global__ void __launch_bounds__(256, 2)
imma_u3_moe_decode_gu_sk2_256_kernel(const uint4* sh_gate_u4, const uint4* sh_up_u4,
                                     const uint32_t* sx_in, float* out, int is_sh) {
    __shared__ uint32_t sx[512];
    __shared__ float sp_up[64];
    const int lane = int(threadIdx.x);
    if (is_sh) {
        const int is_up = (threadIdx.x >> 7);
        const uint4* wptr = is_up ? sh_up_u4 : sh_gate_u4;
        uint32_t sum = 0u;
        for (int p = 0; p < 2; ++p) {
            for (int lt = 0; lt < 8; ++lt) {
                uint4 w = wptr[(p * 8 + lt) * 16 + (lane & 15)];
                sum = __dp4a(w.x, sx[lt * 32], sum);
            }
        }
        if (is_up) sp_up[lane & 63] = float(sum);
        __syncthreads();
        if (!is_up) out[lane & 63] = float(sum) * sp_up[lane & 63];
        return;
    }
    u3_gu_half_sum(0);
}

template <bool HAS_SH>
__global__ void __launch_bounds__(128, 4)
imma_u3_moe_decode_down_fw256_r128_inline_q512_kernel(const float* h_in, float* out) {
    __shared__ uint32_t sh[134];
    __shared__ float s_wmax[8];
    __shared__ uint32_t s_wsum[8]; // 536 + 32 + 32 = 600 B in [584, 640]
    const int tid = int(threadIdx.x);
    out[tid] = float(sh[tid]) + s_wmax[tid & 7] + float(s_wsum[tid & 7]);
}

template <int R, bool HAS_SH>
__global__ void __launch_bounds__(256, 2)
imma_u3_moe_decode_gu_sk2_dedup_rN_256_kernel(
    const uint4* sh_gate_u4, const uint4* sh_up_u4, const float* x, float* out,
    const uint32_t* w_routed, const uint16_t* w_meta, int n, int tot_cnt, int is_sh) {
    constexpr int kSubR = 2;
    __shared__ union {
        uint32_t s_ti[R * 8];
        struct { uint32_t sx[520]; float sxs[8]; } work;
        struct { float sp_u[64]; } sp_u4;
    } sm;
    __shared__ struct ParkScalars {
        uintptr_t x_addr;
        uintptr_t y_addr;
        uintptr_t w_addr;
        uintptr_t m_addr;
        uint32_t d[2];
    } s_p;

    const int tid = int(threadIdx.x);
    if (tid == 0) {
        s_p.x_addr = reinterpret_cast<uintptr_t>(x);
        s_p.y_addr = reinterpret_cast<uintptr_t>(out);
        s_p.w_addr = reinterpret_cast<uintptr_t>(w_routed);
        s_p.m_addr = reinterpret_cast<uintptr_t>(w_meta);
        s_p.d[0] = 0u;
        s_p.d[1] = 0u;
    }
    __syncthreads();

    if (is_sh) {
        const int is_up = (threadIdx.x >> 7);
        const uint4* wptr = is_up ? sh_up_u4 : sh_gate_u4;
        uint32_t acc0 = 0u, acc1 = 0u;
        for (int pass = 0; pass < 2; ++pass) {
            for (int lt = 0; lt < 8; ++lt) {
                uint4 w = wptr[(pass * 8 + lt) * 16 + (tid & 15)];
                acc0 = __dp4a(w.x, sm.work.sx[lt * 16], acc0);
                acc1 = __dp4a(w.y, sm.work.sx[256 + lt * 16], acc1);
            }
        }
        if (is_up) sm.sp_u4.sp_u[tid & 63] = float(acc0);
        __syncthreads();
        if (!is_up) out[tid & 63] = float(acc0) * sm.sp_u4.sp_u[tid & 63];
        return;
    }

    volatile const ParkScalars* vp = &s_p;
    const float* rx = reinterpret_cast<const float*>(vp->x_addr);
    float* ry = reinterpret_cast<float*>(vp->y_addr);
    for (int off = 0; off < tot_cnt; off += kSubR) {
        const int m_sub = (off + kSubR <= tot_cnt) ? kSubR : (tot_cnt - off);
        const uint32_t pair = vp->d[off >> 2] >> ((off & 2) << 3);
        const int dst_idx = int(pair & 0xFFu);
        const int tok = dst_idx >> 3;
        const int load_row = tid >> 7;
        if (load_row < m_sub) sm.work.sx[tid] = uint32_t(rx[tok]);
        const int h = tid >> 7;
        u3_gu_half_sum(h);
        if (h == 0) __syncthreads();
        ry[dst_idx] = float(sm.work.sx[tid]);
        if (off + kSubR < tot_cnt) __syncthreads();
    }
}

template <int R, bool HAS_SH>
__global__ void __launch_bounds__(256, 2)
imma_u3_moe_decode_down_fw256_dedup_rN_inline_q512_kernel(
    const uint4* sh_w, const float* h_in, const uint16_t* down_meta_u3,
    float* out, int tot_cnt, int m_sub_in, int is_sh) {
    constexpr int kSubR = 2;
    __shared__ union {
        uint32_t s_ti[R * 8];
        struct {
            uint32_t sh[260];
            float s_wmax[8];
            uint32_t s_wsum[8];
            float hsc[2];
            uint32_t shs[4];
        } w;
    } sm;
    __shared__ struct DownPark {
        uintptr_t h_addr;
        uintptr_t m_addr;
        uintptr_t y_addr;
        uint32_t d[2];
        int e;
        int tot;
    } s_p; // 40 B <= 48 B -> 1128 + 40 = 1168 B <= 1200 B

    const int tid = int(threadIdx.x);
    if (tid == 0) {
        s_p.h_addr = reinterpret_cast<uintptr_t>(h_in);
        s_p.m_addr = reinterpret_cast<uintptr_t>(down_meta_u3);
        s_p.y_addr = reinterpret_cast<uintptr_t>(out);
        s_p.d[0] = 0u;
        s_p.d[1] = 0u;
    }
    __syncthreads();

    if (is_sh) {
        const int m_sub = m_sub_in;
        const bool has1 = (m_sub >= 2);
        uint32_t a0 = 0u, bias = 0u;
        float scale = 1.0f;
        float y0 = float(int32_t(a0 - bias - (sm.w.shs[0] << 3) + (512u << 10))) * (scale * sm.w.hsc[0]);
        out[tid] = has1 ? y0 : 0.0f;
        return;
    }

    volatile const DownPark* vp = &s_p;
    const uint16_t* mp = reinterpret_cast<const uint16_t*>(vp->m_addr);
    float* yp = reinterpret_cast<float*>(vp->y_addr);
    for (int off = 0; off < tot_cnt; off += kSubR) {
        const uint32_t pair = vp->d[off >> 2] >> ((off & 2) << 3);
        const int d0 = int(pair & 0xFFu);
        u3_quant_h512_256t(sm.w.sh);
        for (int seg = 0; seg < 2; ++seg) {
            u3_stream128_u4_rN(seg);
        }
        const uint32_t m_inv = uint32_t(mp[d0]);
        yp[d0] = float(m_inv);
        if (off + kSubR < tot_cnt) __syncthreads();
    }
}

__global__ void __launch_bounds__(256, 2)
imma_u4_shared_gu_only_r2_kernel(const uint4* sh_gate_u4, const uint4* sh_up_u4,
                                 const float* x, float* out) {
    __shared__ uint32_t sx[520];
    __shared__ float sp_up[64];
    const int tid = int(threadIdx.x);
    const int is_up = (threadIdx.x >> 7);
    const uint4* wptr = is_up ? sh_up_u4 : sh_gate_u4;
    uint32_t acc0 = 0u, acc1 = 0u;
    for (int pass = 0; pass < 2; ++pass) {
        for (int lt = 0; lt < 8; ++lt) {
            uint4 w = wptr[(pass * 8 + lt) * 16 + (tid & 15)];
            acc0 = __dp4a(w.x, sx[lt * 16], acc0);
            acc1 = __dp4a(w.y, sx[256 + lt * 16], acc1);
        }
    }
    if (is_up) sp_up[tid & 63] = float(acc0);
    __syncthreads();
    if (!is_up) out[tid & 63] = float(acc0) * sp_up[tid & 63];
}
"""

PRE_CDM15D_BASELINE_SNAPSHOT = r"""
__device__ __forceinline__ void u3_gu_half_sum(int h) {}
__device__ __forceinline__ void u3_quant_h512_256t(uint32_t* sh) {}
__device__ __forceinline__ void u3_stream128_u4_rN(int seg) {}

template <bool HAS_SH, int W>
__global__ void __launch_bounds__(256, 2)
imma_u3_moe_decode_gu_sk2_256_kernel(const uint4* wg_u4, const uint4* wu_u4,
                                     const uint32_t* sx, float* out, int is_sh) {
    if (is_sh) {
        uint32_t x0=sx[0],x1=sx[1],x2=sx[2],x3=sx[3],x4=sx[4],x5=sx[5],x6=sx[6],x7=sx[7];
        uint4 g = wg_u4[0]; uint4 u = wu_u4[0];
        out[0] = float(g.x + u.x + x0 + x1 + x2 + x3 + x4 + x5 + x6 + x7);
        return;
    }
    u3_gu_half_sum(0);
}

template <bool HAS_SH>
__global__ void __launch_bounds__(128, 4)
imma_u3_moe_decode_down_fw256_r128_inline_q512_kernel(const float* h_in, float* out) {
    __shared__ uint32_t sh[130];
    __shared__ float s_wmax[8];
    __shared__ uint32_t s_wsum[8];
    out[0] = float(sh[0] + s_wsum[0]) + s_wmax[0];
}

template <int R, bool HAS_SH>
__global__ void __launch_bounds__(256, 2)
imma_u3_moe_decode_gu_sk2_dedup_rN_256_kernel(
    const uint4* sh_gate_u4, const uint4* sh_up_u4, const float* x, float* out, int tot_cnt, int is_sh) {
    constexpr int kSubR = 2;
    __shared__ union {
        uint32_t s_ti[R * 8];
        struct { uint32_t sx[520]; float sxs[8]; } work;
        struct { float sp_g[64]; float sp_u[64]; } sp_u4;
    } sm;
    __shared__ uint32_t s_park[4];
    const int tid = int(threadIdx.x);
    if (is_sh) {
        const uint4* wgp = sh_gate_u4;
        const uint4* wup = sh_up_u4;
        uint32_t ag0 = 0, ag1 = 0, au0 = 0, au1 = 0;
        sm.sp_u4.sp_g[0] = float(ag0 + ag1 + wgp[0].x);
        sm.sp_u4.sp_u[0] = float(au0 + au1 + wup[0].x);
        return;
    }
    for (int off = 0; off < tot_cnt; off += kSubR) {
        uint64_t packed = uint64_t(s_park[2]) | (uint64_t(s_park[3]) << 32);
        const int dst_idx = int((packed >> (off * 8)) & 0xFFu);
        const int tok = dst_idx >> 3;
        const int load_row = tid >> 7;
        const int m_sub = 2;
        if (load_row < m_sub) sm.work.sx[tid] = uint32_t(tok);
        const int h = tid >> 7;
        u3_gu_half_sum(h);
        if (h == 0) __syncthreads();
        if (off + kSubR < tot_cnt) __syncthreads();
    }
}

template <int R, bool HAS_SH>
__global__ void __launch_bounds__(256, 2)
imma_u3_moe_decode_down_fw256_dedup_rN_inline_q512_kernel(
    const uint4* sh_w, const float* h_in, const uint16_t* down_meta_u3, float* out, int tot_cnt, int is_sh) {
    constexpr int kSubR = 2;
    __shared__ union {
        uint32_t s_ti[R * 8];
        struct { uint32_t sh[260]; float s_wmax[8]; uint32_t s_wsum[8]; float hsc[2]; uint32_t shs[4]; } w;
    } sm;
    __shared__ uint32_t s_park[4];
    if (is_sh) {
        const int m_sub = 2;
        const bool has1 = (m_sub >= 2);
        uint32_t a0 = 0u, bias = 0u; float scale = 1.0f;
        out[0] = float(int32_t(a0 - bias - (sm.w.shs[0] << 3) + (512u << 10))) * (scale * sm.w.hsc[0]) + float(has1);
        return;
    }
    const uint32_t m_inv = uint32_t(down_meta_u3[0]);
    for (int off = 0; off < tot_cnt; off += kSubR) {
        uint64_t d_full = uint64_t(s_park[2]) | (uint64_t(s_park[3]) << 32);
        u3_quant_h512_256t(sm.w.sh);
        for (int seg = 0; seg < 2; ++seg) { u3_stream128_u4_rN(seg); }
        out[0] = float(m_inv + uint32_t(d_full));
        if (off + kSubR < tot_cnt) __syncthreads();
    }
}

__global__ void __launch_bounds__(256, 2)
imma_u4_shared_gu_only_r2_kernel(const uint4* sh_gate_u4, const uint4* sh_up_u4, float* out) {
    __shared__ struct { float sp_g[64]; float sp_u[64]; } sp_u4;
    const uint4* wgp = sh_gate_u4;
    const uint4* wup = sh_up_u4;
    uint32_t ag0 = 0, ag1 = 0, au0 = 0, au1 = 0;
    sp_u4.sp_g[0] = float(ag0 + ag1 + wgp[0].x);
    sp_u4.sp_u[0] = float(au0 + au1 + wup[0].x);
    out[0] = sp_u4.sp_g[0] * sp_u4.sp_u[0];
}
"""


def _make_golden_elf_json() -> Dict[str, Any]:
    return {
        "decode": {
            "kernels": [
                {"name": f"void {K_DEDUP_GU}<2, false>(...)", "vgpr": 56, "smem": 2708, "priv": 0, "atom": 0},
                {"name": f"void {K_DEDUP_GU}<2, true>(...)",  "vgpr": 60, "smem": 2708, "priv": 0, "atom": 0},
                {"name": f"void {K_DEDUP_GU}<4, true>(...)",  "vgpr": 62, "smem": 2708, "priv": 0, "atom": 0},
                {"name": f"void {K_DEDUP_GU}<8, true>(...)",  "vgpr": 64, "smem": 2708, "priv": 0, "atom": 0},
                {"name": f"void {K_DEDUP_DOWN}<2, false>(...)", "vgpr": 58, "smem": 1708, "priv": 0, "atom": 0},
                {"name": f"void {K_DEDUP_DOWN}<2, true>(...)",  "vgpr": 62, "smem": 1708, "priv": 0, "atom": 0},
                {"name": f"void {K_DEDUP_DOWN}<8, true>(...)",  "vgpr": 64, "smem": 1708, "priv": 0, "atom": 0},
                {"name": f"void {K_SHARED_GU_ONLY}(...)",       "vgpr": 54, "smem": 2612, "priv": 0, "atom": 0},
                {"name": f"void {K_R1_GU}<true, 0>(...)",       "vgpr": 56, "smem": 2612, "priv": 0, "atom": 0},
                {"name": f"void {K_R1_DOWN}<true>(...)",        "vgpr": 54, "smem": 1116, "priv": 0, "atom": 0},
            ]
        }
    }


def _replace_once(src: str, old: str, new: str) -> str:
    if old not in src:
        raise AssertionError(f"Mutant anchor not found: {old!r}")
    return src.replace(old, new, 1)


# =============================================================================
# unittest TestCase (R1..R5)
# =============================================================================

class WaveCDM15DU3VgprRedTest(unittest.TestCase):
    """Adversarial TDD RED suite for Wave CDM-15D U3 <= 64 VGPR (2-Cluster)."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.hip_src = expand_local_includes(IMMA_U4_EXPERTS_HIP)
        from seams_loader import load_grouped_moe_seams_sources
        cls.seams_src = load_grouped_moe_seams_sources(SEAMS_CPP)

    # ------------------------------------------------------------------
    # R1: Live audit — Shared SPLIT_PROJ + R=1 peak + zero new helpers
    # ------------------------------------------------------------------
    def test_r1_live_shared_split_proj_and_helper_whitelist(self) -> None:
        errs = audit_r1_shared_split_proj(self.hip_src)
        self.assertEqual(errs, [], "R1 violations:\n  " + "\n  ".join(errs))

    # ------------------------------------------------------------------
    # R2: Live audit — dedup_gu scalar s_park + volatile + 32-bit dst + SMEM + n9
    # ------------------------------------------------------------------
    def test_r2_live_dedup_gu_scalar_spark_dst32_and_smem(self) -> None:
        errs = audit_r2_dedup_gu_routed(self.hip_src)
        self.assertEqual(errs, [], "R2 violations:\n  " + "\n  ".join(errs))

    # ------------------------------------------------------------------
    # R3: Live audit — dedup_down m_inv sunk + <=48B s_park + <=1200B SMEM + guards
    # ------------------------------------------------------------------
    def test_r3_live_dedup_down_sunk_minv_smem_and_env_default_off(self) -> None:
        errs = audit_r3_dedup_down_and_guards(self.hip_src, self.seams_src)
        self.assertEqual(errs, [], "R3 violations:\n  " + "\n  ".join(errs))

    # ------------------------------------------------------------------
    # R4: Real g++ -O2 -std=c++17 compiled 0-ULP CCT Oracle + 4 NCs
    # ------------------------------------------------------------------
    def test_r4_cpp17_compiled_zero_ulp_oracle_and_negative_controls(self) -> None:
        with tempfile.TemporaryDirectory(prefix="cdm15d_r4_") as td:
            cpp_path = Path(td) / "oracle.cpp"
            bin_path = Path(td) / "oracle"
            cpp_path.write_text(R4_CPP17_ORACLE_SOURCE, encoding="utf-8")

            comp = subprocess.run(
                ["g++", "-O2", "-std=c++17", "-Wall", "-Wextra", "-Werror", str(cpp_path), "-o", str(bin_path), "-lm"],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(
                comp.returncode, 0,
                f"g++ compile failed:\nSTDOUT:\n{comp.stdout}\nSTDERR:\n{comp.stderr}",
            )

            run = subprocess.run([str(bin_path)], capture_output=True, text=True, check=False)
            self.assertEqual(
                run.returncode, 0,
                f"C++17 oracle failed (rc={run.returncode}):\nSTDOUT:\n{run.stdout}\nSTDERR:\n{run.stderr}",
            )
            self.assertIn("PASS shared=", run.stdout)
            self.assertIn("nc=4/4", run.stdout)

    # ------------------------------------------------------------------
    # R5a: Meta-QA — 2 heterogeneous Goldens (0% FP) + Baseline RED witness
    # ------------------------------------------------------------------
    def test_r5_meta_qa_heterogeneous_goldens_and_baseline_red_witness(self) -> None:
        # 2 heterogeneous compliant Goldens MUST produce 0 errors across R1..R3
        for label, hip_g, seams_g in (
            ("GOLDEN_STYLE_A", GOLDEN_HIP_STYLE_A, GOLDEN_SEAMS_OFF),
            ("GOLDEN_STYLE_B", GOLDEN_HIP_STYLE_B, GOLDEN_SEAMS_STYLE_B),
        ):
            r1 = audit_r1_shared_split_proj(hip_g)
            r2 = audit_r2_dedup_gu_routed(hip_g)
            r3 = audit_r3_dedup_down_and_guards(hip_g, seams_g)
            self.assertEqual(r1, [], f"{label} false positive in R1: {r1}")
            self.assertEqual(r2, [], f"{label} false positive in R2: {r2}")
            self.assertEqual(r3, [], f"{label} false positive in R3: {r3}")

        # Verify LP64 SMEM exact arithmetic on Golden Style A
        clean_a = strip_comments_and_strings(GOLDEN_HIP_STYLE_A)
        dn_a = extract_kernel_def(clean_a, K_DEDUP_DOWN)
        self.assertIsNotNone(dn_a)
        smem_dn_r2, _ = parse_shared_decls(dn_a[2], {"R": 2})
        self.assertEqual(smem_dn_r2, 1176, "Expected exact LP64 1128 + 48 = 1176 B on Golden A dedup_down<R=2>")
        r1_dn_a = extract_kernel_def(clean_a, K_R1_DOWN)
        self.assertIsNotNone(r1_dn_a)
        smem_r1_dn, _ = parse_shared_decls(r1_dn_a[2], {})
        self.assertEqual(smem_r1_dn, 584, "Expected exact LP64 520 + 32 + 32 = 584 B on Golden A down_r128")

        # Pre-CDM15D baseline snapshot MUST fail strictly on R1, R2, and R3
        base_r1 = audit_r1_shared_split_proj(PRE_CDM15D_BASELINE_SNAPSHOT)
        base_r2 = audit_r2_dedup_gu_routed(PRE_CDM15D_BASELINE_SNAPSHOT)
        base_r3 = audit_r3_dedup_down_and_guards(PRE_CDM15D_BASELINE_SNAPSHOT, GOLDEN_SEAMS_OFF)
        self.assertTrue(any("R1_DEDUP_GU_SHARED_NOT_SPLIT_PROJ" in e for e in base_r1), base_r1)
        self.assertTrue(any("R1_SHARED_GU_ONLY_NOT_SPLIT_PROJ" in e for e in base_r1), base_r1)
        self.assertTrue(any("R1_R1_GU_SHARED_LIVE_PEAK" in e for e in base_r1), base_r1)
        self.assertTrue(any("R2_GU_SPARK_MISSING_OR_HAS_PTR" in e for e in base_r2), base_r2)
        self.assertTrue(any("R2_GU_MISSING_VOLATILE_READ" in e for e in base_r2), base_r2)
        self.assertTrue(any("R2_GU_64BIT_DST_PACKED" in e for e in base_r2), base_r2)
        self.assertTrue(any("R3_DOWN_MINV_NOT_SUNK_AFTER_SEG" in e for e in base_r3), base_r3)
        self.assertTrue(any("R3_DOWN_SPARK_MISSING_PTR_OR_OVER_48B" in e for e in base_r3), base_r3)
        self.assertTrue(any("R3_DOWN_64BIT_DST_FULL" in e for e in base_r3), base_r3)

    # ------------------------------------------------------------------
    # R5b: Meta-QA — 18 targeted single-fault mutants (100% exact rule_id kill)
    # ------------------------------------------------------------------
    def test_r5_meta_qa_18_single_fault_mutants_killed(self) -> None:
        def run_all(hip_src: str, seams_src: str = GOLDEN_SEAMS_OFF) -> List[str]:
            return (
                audit_r1_shared_split_proj(hip_src)
                + audit_r2_dedup_gu_routed(hip_src)
                + audit_r3_dedup_down_and_guards(hip_src, seams_src)
            )

        mutants: List[Tuple[str, str, str, str]] = [
            # (id, hip_src, seams_src, expected_rule_id)
            (
                "M01_R1_DEDUP_GU_DUAL_PTR",
                _replace_once(
                    GOLDEN_HIP_STYLE_A,
                    "        const uint4* wp = proj ? sh_up_u4 : sh_gate_u4;\n        uint32_t a0 = 0u, a1 = 0u;",
                    "        const uint4* wgp = sh_gate_u4; const uint4* wup = sh_up_u4; const uint4* wp = proj ? sh_up_u4 : sh_gate_u4;\n        uint32_t ag0 = 0u, ag1 = 0u, au0 = 0u, au1 = 0u; uint32_t a0 = wgp[0].x + wup[0].x, a1 = 0u;",
                ),
                GOLDEN_SEAMS_OFF,
                "R1_DEDUP_GU_SHARED_NOT_SPLIT_PROJ",
            ),
            (
                "M02_R1_SHARED_GU_ONLY_4ACC",
                _replace_once(
                    GOLDEN_HIP_STYLE_A,
                    "    const uint4* wp = proj ? sh_up_u4 : sh_gate_u4;\n    uint32_t a0 = 0u, a1 = 0u;",
                    "    const uint4* wp = proj ? sh_up_u4 : sh_gate_u4;\n    uint32_t ag0 = 0u, ag1 = 0u, au0 = 0u, au1 = 0u; uint32_t a0 = ag0 + au0, a1 = ag1 + au1;",
                ),
                GOLDEN_SEAMS_OFF,
                "R1_SHARED_GU_ONLY_NOT_SPLIT_PROJ",
            ),
            (
                "M03_R1_R1_GU_X0_X7_PEAK",
                _replace_once(
                    GOLDEN_HIP_STYLE_A,
                    "        uint32_t acc = 0u;",
                    "        uint32_t x0=sx[0],x1=sx[1],x2=sx[2],x3=sx[3],x4=sx[4],x5=sx[5],x6=sx[6],x7=sx[7];\n        uint32_t acc = x0+x1+x2+x3+x4+x5+x6+x7;",
                ),
                GOLDEN_SEAMS_OFF,
                "R1_R1_GU_SHARED_LIVE_PEAK",
            ),
            (
                "M04_R1_NEW_EXTERNAL_DEVICE_HELPER",
                "__device__ __forceinline__ uint32_t u3_rogue_helper(uint32_t x) { return x; }\n"
                + _replace_once(
                    GOLDEN_HIP_STYLE_A,
                    "        u3_gu_half_sum(h);",
                    "        u3_gu_half_sum(h); sm.work.sx[0] = u3_rogue_helper(sm.work.sx[0]);",
                ),
                GOLDEN_SEAMS_OFF,
                "R1_NEW_EXTERNAL_DEVICE_HELPER",
            ),
            (
                "M05_R2_GU_SPARK_HAS_RAW_PTR",
                _replace_once(
                    GOLDEN_HIP_STYLE_A,
                    "        uint64_t x_ptr;\n        uint64_t out_ptr;",
                    "        const float* x_ptr;\n        uint64_t out_ptr;",
                ),
                GOLDEN_SEAMS_OFF,
                "R2_GU_SPARK_MISSING_OR_HAS_PTR",
            ),
            (
                "M06_R2_GU_NO_VOLATILE_READ",
                _replace_once(
                    GOLDEN_HIP_STYLE_A,
                    "    const volatile auto& pk = s_park;\n    const float* rx",
                    "    const auto& pk = s_park;\n    const float* rx",
                ),
                GOLDEN_SEAMS_OFF,
                "R2_GU_MISSING_VOLATILE_READ",
            ),
            (
                "M07_R2_GU_64BIT_PACKED_DST",
                _replace_once(
                    GOLDEN_HIP_STYLE_A,
                    "        const uint32_t dpair = pk.dst[off >> 2] >> ((off & 2) * 8);",
                    "        uint64_t packed = uint64_t(pk.dst[0]) | (uint64_t(pk.dst[1]) << 32);\n        const uint32_t dpair = uint32_t(packed >> (off * 8));",
                ),
                GOLDEN_SEAMS_OFF,
                "R2_GU_64BIT_DST_PACKED",
            ),
            (
                "M08_R2_GU_SMEM_OVER_2500",
                _replace_once(
                    GOLDEN_HIP_STYLE_A,
                    "        struct { uint32_t sx[520]; float sxs[8]; } work;",
                    "        struct { uint32_t sx[640]; float sxs[8]; } work;",
                ),
                GOLDEN_SEAMS_OFF,
                "R2_GU_SMEM_EXCEEDED",
            ),
            (
                "M09_R2_GU_N9_ANCHOR_BROKEN",
                _replace_once(
                    GOLDEN_HIP_STYLE_A,
                    "        if (h == 0) __syncthreads();",
                    "        __syncthreads();",
                ),
                GOLDEN_SEAMS_OFF,
                "R2_GU_N9_ANCHOR_BROKEN",
            ),
            (
                "M10_R2_GU_FORBIDDEN_SHFL_DOWN",
                _replace_once(
                    GOLDEN_HIP_STYLE_A,
                    "        rout[dst_idx] = float(sm.work.sx[tid]);",
                    "        rout[dst_idx] = __shfl_down_sync(0xffffffffu, float(sm.work.sx[tid]), 1);",
                ),
                GOLDEN_SEAMS_OFF,
                "R2_GU_FORBIDDEN_ATOMIC_OR_SHFL_DOWN",
            ),
            (
                "M11_R3_DOWN_MINV_BEFORE_OFF",
                _replace_once(
                    GOLDEN_HIP_STYLE_A,
                    "    for (int off = 0; off < tot_cnt; off += kSubR) {\n        const uint32_t dpair = pk.dst[off >> 2] >> ((off & 2) * 8);\n        const int d0 = int(dpair & 0xFFu);\n        u3_quant_h512_256t(sm.w.sh);\n        for (int seg = 0; seg < 2; ++seg) {\n            u3_stream128_u4_rN(seg);\n        }\n        const uint32_t m_inv = uint32_t(rmeta[d0]);",
                    "    const uint32_t m_inv = uint32_t(rmeta[0]);\n    for (int off = 0; off < tot_cnt; off += kSubR) {\n        const uint32_t dpair = pk.dst[off >> 2] >> ((off & 2) * 8);\n        const int d0 = int(dpair & 0xFFu);\n        u3_quant_h512_256t(sm.w.sh);\n        for (int seg = 0; seg < 2; ++seg) {\n            u3_stream128_u4_rN(seg);\n        }",
                ),
                GOLDEN_SEAMS_OFF,
                "R3_DOWN_MINV_NOT_SUNK_AFTER_SEG",
            ),
            (
                "M12_R3_DOWN_MINV_INSIDE_OFF_BEFORE_SEG",
                _replace_once(
                    GOLDEN_HIP_STYLE_A,
                    "        u3_quant_h512_256t(sm.w.sh);\n        for (int seg = 0; seg < 2; ++seg) {\n            u3_stream128_u4_rN(seg);\n        }\n        const uint32_t m_inv = uint32_t(rmeta[d0]);",
                    "        const uint32_t m_inv = uint32_t(rmeta[d0]);\n        u3_quant_h512_256t(sm.w.sh);\n        for (int seg = 0; seg < 2; ++seg) {\n            u3_stream128_u4_rN(seg);\n        }",
                ),
                GOLDEN_SEAMS_OFF,
                "R3_DOWN_MINV_NOT_SUNK_AFTER_SEG",
            ),
            (
                "M13_R3_DOWN_SPARK_OVER_48B_AND_SMEM_OVER_1200",
                _replace_once(
                    GOLDEN_HIP_STYLE_A,
                    "        int pad0;\n        int pad1;\n    } s_park;",
                    "        uint64_t extra0;\n        uint64_t extra1;\n        uint64_t extra2;\n        uint64_t extra3;\n        uint64_t extra4;\n    } s_park;",
                ),
                GOLDEN_SEAMS_OFF,
                "R3_DOWN_SPARK_MISSING_PTR_OR_OVER_48B",
            ),
            (
                "M14_R3_DOWN_64BIT_DFULL",
                _replace_once(
                    GOLDEN_HIP_STYLE_A,
                    "        const uint32_t dpair = pk.dst[off >> 2] >> ((off & 2) * 8);\n        const int d0 = int(dpair & 0xFFu);",
                    "        uint64_t d_full = uint64_t(pk.dst[0]) | (uint64_t(pk.dst[1]) << 32);\n        const int d0 = int((d_full >> (off * 8)) & 0xFFu);",
                ),
                GOLDEN_SEAMS_OFF,
                "R3_DOWN_64BIT_DST_FULL",
            ),
            (
                "M15_R3_DOWN_SWMAX_SWSUM_UNION",
                _replace_once(
                    GOLDEN_HIP_STYLE_A,
                    "            float s_wmax[8];\n            uint32_t s_wsum[8];",
                    "            union { float s_wmax[8]; uint32_t s_wsum[8]; } wu;",
                ),
                GOLDEN_SEAMS_OFF,
                "R3_DOWN_SWMAX_SWSUM_ALIASED",
            ),
            (
                "M16_R3_DOWN_SHARED_USES_U4_TWO_TILES",
                _replace_once(
                    GOLDEN_HIP_STYLE_A,
                    "        float y0 = float(int32_t(a0 - bias - (sm.w.shs[0] << 3) + (512u << 10))) * (scale * sm.w.hsc[0]);",
                    "        u4_down_two_tiles(0); float y0 = 0.0f;",
                ),
                GOLDEN_SEAMS_OFF,
                "R3_DOWN_SHARED_N9B_BROKEN",
            ),
            (
                "M17_R3_DOWN_R128_SMEM_OVER_640",
                _replace_once(
                    GOLDEN_HIP_STYLE_A,
                    "    __shared__ uint32_t sh[130];",
                    "    __shared__ uint32_t sh[160];",
                ),
                GOLDEN_SEAMS_OFF,
                "R3_DOWN_R128_SMEM_OUT_OF_RANGE",
            ),
            (
                "M18_R3_U3_ENV_DEFAULT_ON_OPTOUT",
                GOLDEN_HIP_STYLE_A,
                _replace_once(
                    GOLDEN_SEAMS_OFF,
                    "return v && v[0] == '1';",
                    "return !(v && v[0] == '0');",
                ),
                "R3_U3_ENV_DEFAULT_NOT_OFF",
            ),
            (
                "M19_R3_U3_ENV_DEFAULT_ON_IF_RETURN_TRUE",
                GOLDEN_HIP_STYLE_A,
                _replace_once(
                    GOLDEN_SEAMS_STYLE_B,
                    "return env && *env && std::strcmp(env, \"0\") != 0;",
                    "if (!env || !*env) return true; return std::strcmp(env, \"0\") != 0;",
                ),
                "R3_U3_ENV_DEFAULT_NOT_OFF",
            ),
        ]

        escaped: List[str] = []
        for mid, hip_m, seams_m, expected_rule in mutants:
            errs = run_all(hip_m, seams_m)
            if not any(expected_rule in e for e in errs):
                escaped.append(f"{mid}: expected {expected_rule}, got {errs}")
        self.assertEqual(escaped, [], "Escaped mutants:\n  " + "\n  ".join(escaped))

        # Extra check: M13 must ALSO trigger R3_DOWN_SMEM_EXCEEDED (1128 + 80 = 1208 > 1200)
        m13_hip = mutants[12][1]
        m13_errs = audit_r3_dedup_down_and_guards(m13_hip, GOLDEN_SEAMS_OFF)
        self.assertTrue(any("R3_DOWN_SMEM_EXCEEDED" in e for e in m13_errs), m13_errs)

    # ------------------------------------------------------------------
    # R5c: ELF `.note` JSON verifier self-tests + optional env gate
    # ------------------------------------------------------------------
    def test_r5_elf_json_auditor_selftest_and_optional_env_gate(self) -> None:
        golden_elf = _make_golden_elf_json()
        self.assertEqual(audit_cdm15d_elf(golden_elf), [], "Golden ELF JSON must pass with 0 errors")

        # Msgpack-style flat key compatibility check
        msgpack_elf = {
            "kernels": [
                {
                    ".name": r["name"],
                    ".temp_reg_count": r["vgpr"],
                    ".shared_memory_size": r["smem"],
                    ".private_memory_size": r["priv"],
                    ".global_atomic_count": r["atom"],
                }
                for r in golden_elf["decode"]["kernels"]
            ]
        }
        self.assertEqual(audit_cdm15d_elf(msgpack_elf), [], "Msgpack-style ELF JSON must pass with 0 errors")

        # 4 ELF mutants MUST be caught
        elf_mutants = [
            ("ELF_M1_VGPR_65", 1, "vgpr", 65, "ELF_VGPR_OVER_64"),
            ("ELF_M2_PRIV_16", 5, "priv", 16, "ELF_NONZERO_PRIV_SPILL"),
            ("ELF_M3_ATOM_1",  7, "atom", 1,  "ELF_NONZERO_ATOMIC"),
            ("ELF_M4_SMEM_3100", 3, "smem", 3100, "ELF_SMEM_OVER_3072"),
        ]
        for label, idx, key, val, expected in elf_mutants:
            mut = json.loads(json.dumps(golden_elf))
            mut["decode"]["kernels"][idx][key] = val
            errs = audit_cdm15d_elf(mut)
            self.assertTrue(any(expected in e for e in errs), f"{label}: expected {expected}, got {errs}")

        # Missing family mutant
        mut_miss = json.loads(json.dumps(golden_elf))
        mut_miss["decode"]["kernels"] = [
            k for k in mut_miss["decode"]["kernels"] if K_SHARED_GU_ONLY not in k["name"]
        ]
        errs_miss = audit_cdm15d_elf(mut_miss)
        self.assertTrue(any("ELF_MISSING_KERNEL_FAMILY" in e for e in errs_miss), errs_miss)

        # Optional live ELF JSON gate via environment variable
        env_elf_path = os.environ.get("HERD_WAVE_CDM15D_ELF_JSON")
        if env_elf_path:
            data = json.loads(Path(env_elf_path).read_text(encoding="utf-8"))
            live_elf_errs = audit_cdm15d_elf(data)
            self.assertEqual(live_elf_errs, [], "Live ELF JSON failed:\n  " + "\n  ".join(live_elf_errs))


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Wave CDM-15D U3 <=64 VGPR TDD RED & ELF verifier")
    parser.add_argument("--elf-json", type=str, default=None, help="Path to MTGPU ELF .note JSON to audit")
    args, remaining = parser.parse_known_args(argv)

    if args.elf_json:
        data = json.loads(Path(args.elf_json).read_text(encoding="utf-8"))
        errs = audit_cdm15d_elf(data)
        if errs:
            print("[FAIL] Wave CDM-15D ELF audit failed:")
            for e in errs:
                print(f"  - {e}")
            return 1
        print("[PASS] Wave CDM-15D ELF audit passed (all U3 target kernels <=64 VGPR, 0 priv, 0 atom, <=3072 B SMEM)")
        return 0

    suite = unittest.defaultTestLoader.loadTestsFromTestCase(WaveCDM15DU3VgprRedTest)
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    return 0 if result.wasSuccessful() else 1


if __name__ == "__main__":
    sys.exit(main())
