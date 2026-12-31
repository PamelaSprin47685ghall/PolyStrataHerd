#!/usr/bin/env python3
"""Wave M8-B1 Adversarial TDD & Algorithm-G CCT Suite.

Target contract: QSA 10-layer `features/turboquant-kv/src/attention_overhaul.hip`
static SMEM compression below MTT S80 (mp_21) 3,072 B 4-Cluster cliff with
strict bit-exact 0-ULP equivalence:
  - R1: `ov_saw_regq_hottail_scan` (MUSA: logical Tile=16, HotTile=4, 2x8-row
        SubTile=8 streaming, disjoint union <= 2,400 B across all 6 combinations
        of Selected x FuseMode with QrSmem=false, no dead sq[1][1], zero
        atomic/SLC-barrier in kDirectSplit1, zero divergent __syncthreads()).
  - R2: `ov_saw_regq_scan` (MUSA: logical Tile=32, 4x8-row SubTile=8 streaming,
        static SMEM <= 2,400 B, zero divergent __syncthreads()).
  - R3: `ov_saw_skinny_merge_row<Parts, Workers>` (factors[] & partial[] aliased
        in one __shared__ union, convergent WAR __syncthreads() strictly outside
        `if (part)`, Parts=4 Workers=2 static SMEM <= 2,100 B, 0-ULP order).
  - R4: Bit-exact FP32/FP16-RNE Oracle + GuardedSmemUnion active poison detector
        + Algorithm-G CCT table + 4 constructive adversarial counterexamples.
  - R5: Closed-loop Meta-QA (2 stylistically distinct Goldens with 0 FP +
        17 single-fault negative mutations with 100% targeted kill rate).

Pure Python stdlib; runnable via `python3`, `unittest`, or `pytest`.
"""

from __future__ import annotations

import ast
import math
import os
import re
import struct
import sys
import unittest
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[3]
TARGET_HIP = REPO_ROOT / "features" / "turboquant-kv" / "src" / "attention_overhaul.hip"

# ---------------------------------------------------------------------------
# Exact constants from attention_overhaul.hip (verified verbatim)
# ---------------------------------------------------------------------------
OV_SIGN1 = (0xE46A0359, 0x42F85949, 0xA4C63BBB, 0x49F250A9)
OV_SIGN2 = (0x16ACEE90, 0x3F628FDC, 0xB7A5357A, 0xBEA56562)
K_RECORD = 258
K_SKINNY_SPLITS = 256
K_MUSA_QSA_FUSE_MAX_SPLITS = 16
K_UNIT = struct.unpack("<f", struct.pack("<f", 0.08838834764831845))[0]
NEG_INF = float("-inf")

# Primitive type sizes & alignments (LP64 / HIP / MUSA device ABI)
PRIMITIVE_TYPES: Dict[str, Tuple[int, int]] = {
    "uint4": (16, 16),
    "int4": (16, 16),
    "float4": (16, 16),
    "double2": (16, 16),
    "float2": (8, 8),
    "uint2": (8, 8),
    "int2": (8, 8),
    "uint64_t": (8, 8),
    "int64_t": (8, 8),
    "size_t": (8, 8),
    "double": (8, 8),
    "float": (4, 4),
    "int": (4, 4),
    "unsigned": (4, 4),
    "unsigned int": (4, 4),
    "uint32_t": (4, 4),
    "int32_t": (4, 4),
    "uint16_t": (2, 2),
    "int16_t": (2, 2),
    "unsigned short": (2, 2),
    "short": (2, 2),
    "half": (2, 2),
    "__half": (2, 2),
    "uint8_t": (1, 1),
    "int8_t": (1, 1),
    "unsigned char": (1, 1),
    "char": (1, 1),
    "bool": (1, 1),
}

DIVERGENT_IDS = frozenset(
    {
        "tid",
        "threadIdx",
        "lane",
        "wave",
        "warp",
        "i0",
        "l16",
        "h",
        "sub",
        "part",
        "group",
        "hid",
        "half_id",
    }
)


# ===========================================================================
# Module 1: Static C++/HIP Preprocessor, Recursive SMEM & Barrier Auditor
# ===========================================================================
def strip_comments(src: str) -> str:
    """Strip C/C++ comments while preserving newlines for line diagnostics."""
    out: List[str] = []
    i = 0
    n = len(src)
    in_str = False
    str_ch = ""
    while i < n:
        ch = src[i]
        nxt = src[i + 1] if i + 1 < n else ""
        if in_str:
            out.append(ch)
            if ch == "\\" and i + 1 < n:
                out.append(nxt)
                i += 2
                continue
            if ch == str_ch:
                in_str = False
            i += 1
            continue
        if ch in ('"', "'"):
            in_str = True
            str_ch = ch
            out.append(ch)
            i += 1
            continue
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
            i += 2
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def _eval_pp_cond(expr: str, macros: Dict[str, int]) -> Optional[bool]:
    """Evaluate a simple #if/#elif macro expression; None if unknown/dynamic."""
    s = expr.strip()
    s = re.sub(
        r"defined\s*\(\s*([A-Za-z_]\w*)\s*\)",
        lambda m: "1" if macros.get(m.group(1), 0) else "0",
        s,
    )
    s = re.sub(
        r"defined\s+([A-Za-z_]\w*)",
        lambda m: "1" if macros.get(m.group(1), 0) else "0",
        s,
    )
    s = s.replace("&&", " and ").replace("||", " or ")
    s = re.sub(r"!(?!=)", " not ", s)
    # Replace known macro identifiers
    for k, v in macros.items():
        s = re.sub(rf"\b{k}\b", str(v), s)
    if re.search(r"\b[A-Za-z_]\w*\b", s.replace("and", "").replace("or", "").replace("not", "")):
        return None
    try:
        return bool(eval(s, {"__builtins__": {}}, {}))
    except Exception:
        return None


def eval_preprocessor(src: str, macros: Dict[str, int]) -> str:
    """Resolve #if/#ifdef/#ifndef/#elif/#else/#endif branches for target macros."""
    lines = src.splitlines(keepends=True)
    out: List[str] = []
    # Stack entries: (parent_active, branch_taken, current_active, resolved_known)
    stack: List[Tuple[bool, bool, bool, bool]] = []

    def all_active() -> bool:
        return all(entry[2] for entry in stack)

    for line in lines:
        s = line.lstrip()
        if not s.startswith("#"):
            out.append(line if all_active() else "\n")
            continue
        m_if = re.match(r"#\s*(ifdef|ifndef|if)\b(.*)", s)
        m_elif = re.match(r"#\s*elif\b(.*)", s)
        m_else = re.match(r"#\s*else\b", s)
        m_endif = re.match(r"#\s*endif\b", s)
        if m_if:
            kind, rest = m_if.group(1), m_if.group(2).strip()
            parent = all_active()
            if kind == "ifdef":
                tok = rest.split()[0] if rest.split() else ""
                val: Optional[bool] = bool(macros.get(tok, 0)) if tok in macros else None
            elif kind == "ifndef":
                tok = rest.split()[0] if rest.split() else ""
                val = (not bool(macros.get(tok, 0))) if tok in macros else None
            else:
                val = _eval_pp_cond(rest, macros)
            if val is None:
                stack.append((parent, False, parent, False))
            else:
                stack.append((parent, val, parent and val, True))
            out.append("\n")
        elif m_elif and stack:
            parent, taken, _, known = stack.pop()
            if not known:
                stack.append((parent, False, parent, False))
            else:
                val = _eval_pp_cond(m_elif.group(1).strip(), macros)
                if val is None:
                    stack.append((parent, taken, parent and not taken, False))
                else:
                    cur = parent and (not taken) and val
                    stack.append((parent, taken or val, cur, True))
            out.append("\n")
        elif m_else and stack:
            parent, taken, _, known = stack.pop()
            if not known:
                stack.append((parent, False, parent, False))
            else:
                cur = parent and (not taken)
                stack.append((parent, True, cur, True))
            out.append("\n")
        elif m_endif and stack:
            stack.pop()
            out.append("\n")
        else:
            out.append(line if all_active() else "\n")
    return "".join(out)


def find_matching(text: str, pos: int, open_ch: str = "{", close_ch: str = "}") -> int:
    """Return index of matching closing delimiter or -1."""
    depth = 0
    in_str = False
    str_ch = ""
    i = pos
    n = len(text)
    while i < n:
        ch = text[i]
        if in_str:
            if ch == "\\" and i + 1 < n:
                i += 2
                continue
            if ch == str_ch:
                in_str = False
            i += 1
            continue
        if ch in ('"', "'"):
            in_str = True
            str_ch = ch
        elif ch == open_ch:
            depth += 1
        elif ch == close_ch:
            depth -= 1
            if depth == 0:
                return i
        i += 1
    return -1


def extract_function_body(src: str, func_name: str) -> Tuple[str, str]:
    """Extract (header, body_inside_braces) for a C++/HIP function definition."""
    pat = re.compile(
        rf"(?:template\s*<[^;{{}}]*>\s*)?"
        rf"(?:(?:__device__|__global__|__host__|__forceinline__|static|inline|__launch_bounds__\s*\([^)]*\))\s+)*"
        rf"void\s+{re.escape(func_name)}\s*\("
    )
    for m in pat.finditer(src):
        paren_open = src.find("(", m.start())
        paren_close = find_matching(src, paren_open, "(", ")")
        if paren_close < 0:
            continue
        j = paren_close + 1
        while j < len(src) and src[j].isspace():
            j += 1
        if j < len(src) and src[j] == "{":
            brace_close = find_matching(src, j, "{", "}")
            if brace_close > j:
                return src[m.start() : j], src[j + 1 : brace_close]
    raise ValueError(f"Function definition `{func_name}` not found")


def _cpp_ternary_to_py(expr: str) -> str:
    """Convert nested C++ `a ? b : c` into Python `(b if a else c)`."""
    s = expr.strip()

    def split_top(txt: str, ch: str) -> int:
        depth_p = depth_b = 0
        for idx, c in enumerate(txt):
            if c == "(":
                depth_p += 1
            elif c == ")":
                depth_p -= 1
            elif c == "[":
                depth_b += 1
            elif c == "]":
                depth_b -= 1
            elif c == ch and depth_p == 0 and depth_b == 0:
                return idx
        return -1

    # Strip matching outer parens first if they wrap the whole expression
    while s.startswith("(") and find_matching(s, 0, "(", ")") == len(s) - 1:
        s = s[1:-1].strip()

    q = split_top(s, "?")
    if q < 0:
        # Still recurse inside parenthesized sub-expressions
        out: List[str] = []
        i = 0
        while i < len(s):
            if s[i] == "(":
                end = find_matching(s, i, "(", ")")
                if end > i:
                    out.append("(" + _cpp_ternary_to_py(s[i + 1 : end]) + ")")
                    i = end + 1
                    continue
            out.append(s[i])
            i += 1
        return "".join(out)

    # Find matching ':' for this '?'
    depth_p = depth_q = 0
    col = -1
    for idx in range(q + 1, len(s)):
        c = s[idx]
        if c == "(":
            depth_p += 1
        elif c == ")":
            depth_p -= 1
        elif depth_p == 0:
            if c == "?":
                depth_q += 1
            elif c == ":":
                if depth_q == 0:
                    col = idx
                    break
                depth_q -= 1
    if col < 0:
        return s
    cond = _cpp_ternary_to_py(s[:q])
    t_br = _cpp_ternary_to_py(s[q + 1 : col])
    f_br = _cpp_ternary_to_py(s[col + 1 :])
    return f"(({t_br}) if ({cond}) else ({f_br}))"


def eval_cpp_int_expr(expr: str, env: Dict[str, int]) -> int:
    """Safely evaluate a C++ compile-time integer/boolean expression."""
    s = expr.strip()
    # Replace enum constants like QsaFuseMode::kDirectSplit1
    s = s.replace("QsaFuseMode::kSplit", "0")
    s = s.replace("QsaFuseMode::kDirectSplit1", "1")
    s = s.replace("QsaFuseMode::kFusedMulti", "2")
    s = re.sub(r"\btrue\b", "1", s)
    s = re.sub(r"\bfalse\b", "0", s)
    # Strip integer suffixes (u, ul, ull, l, ll)
    s = re.sub(r"\b(\d+)[uUlL]+\b", r"\1", s)
    # Handle C++ casts like size_t(x) or int(x)
    s = re.sub(r"\b(?:size_t|int|uint32_t|int64_t)\s*\(", "(", s)
    # Handle sizeof(primitive)
    def _sizeof_sub(m: re.Match[str]) -> str:
        ty = " ".join(m.group(1).strip().split())
        if ty in PRIMITIVE_TYPES:
            return str(PRIMITIVE_TYPES[ty][0])
        return m.group(0)

    s = re.sub(r"\bsizeof\s*\(\s*([^()]+)\s*\)", _sizeof_sub, s)
    s = _cpp_ternary_to_py(s)
    s = s.replace("&&", " and ").replace("||", " or ")
    s = re.sub(r"!(?!=)", " not ", s)
    s = s.replace("/", "//")

    node = ast.parse(s, mode="eval")

    def _ev(n: ast.AST) -> int:
        if isinstance(n, ast.Expression):
            return _ev(n.body)
        if isinstance(n, ast.Constant):
            return int(n.value)
        if isinstance(n, ast.Name):
            if n.id in env:
                return int(env[n.id])
            raise KeyError(f"Unknown symbol `{n.id}` in `{expr}`")
        if isinstance(n, ast.UnaryOp):
            v = _ev(n.operand)
            if isinstance(n.op, ast.Not):
                return 0 if v else 1
            if isinstance(n.op, ast.USub):
                return -v
            if isinstance(n.op, ast.UAdd):
                return +v
            if isinstance(n.op, ast.Invert):
                return ~v
        if isinstance(n, ast.BinOp):
            l, r = _ev(n.left), _ev(n.right)
            if isinstance(n.op, ast.Add):
                return l + r
            if isinstance(n.op, ast.Sub):
                return l - r
            if isinstance(n.op, ast.Mult):
                return l * r
            if isinstance(n.op, (ast.FloorDiv, ast.Div)):
                return l // r
            if isinstance(n.op, ast.Mod):
                return l % r
            if isinstance(n.op, ast.LShift):
                return l << r
            if isinstance(n.op, ast.RShift):
                return l >> r
            if isinstance(n.op, ast.BitAnd):
                return l & r
            if isinstance(n.op, ast.BitOr):
                return l | r
            if isinstance(n.op, ast.BitXor):
                return l ^ r
        if isinstance(n, ast.BoolOp):
            if isinstance(n.op, ast.And):
                for val in n.values:
                    if not _ev(val):
                        return 0
                return 1
            if isinstance(n.op, ast.Or):
                for val in n.values:
                    if _ev(val):
                        return 1
                return 0
        if isinstance(n, ast.Compare):
            left = _ev(n.left)
            for op, comp in zip(n.ops, n.comparators):
                right = _ev(comp)
                ok = (
                    (left == right) if isinstance(op, ast.Eq)
                    else (left != right) if isinstance(op, ast.NotEq)
                    else (left < right) if isinstance(op, ast.Lt)
                    else (left <= right) if isinstance(op, ast.LtE)
                    else (left > right) if isinstance(op, ast.Gt)
                    else (left >= right) if isinstance(op, ast.GtE)
                    else False
                )
                if not ok:
                    return 0
                left = right
            return 1
        if isinstance(n, ast.IfExp):
            return _ev(n.body) if _ev(n.test) else _ev(n.orelse)
        raise ValueError(f"Unsupported AST node {type(n).__name__} in `{expr}`")

    return _ev(node)


def extract_constexpr_env(src: str, base_env: Dict[str, int]) -> Dict[str, int]:
    """Extract `constexpr <type> NAME = EXPR;` bindings sequentially."""
    env = dict(base_env)
    pat = re.compile(
        r"\bconstexpr\s+(?:int|size_t|unsigned|uint32_t|int32_t|bool|auto)\s+([A-Za-z_]\w*)\s*=\s*([^;]+);"
    )
    for m in pat.finditer(src):
        name, rhs = m.group(1), m.group(2).strip()
        try:
            env[name] = eval_cpp_int_expr(rhs, env)
        except Exception:
            pass
    return env


def prune_if_constexpr(body: str, env: Dict[str, int]) -> str:
    """Prune `if constexpr (...) { ... } [else { ... }]` using compile-time `env`."""
    out: List[str] = []
    i = 0
    n = len(body)
    pat = re.compile(r"\bif\s+constexpr\s*\(")
    while i < n:
        m = pat.search(body, i)
        if not m:
            out.append(body[i:])
            break
        out.append(body[i : m.start()])
        p_open = body.find("(", m.start())
        p_close = find_matching(body, p_open, "(", ")")
        if p_close < 0:
            out.append(body[m.start() :])
            break
        cond_str = body[p_open + 1 : p_close]
        try:
            cond_val = bool(eval_cpp_int_expr(cond_str, env))
        except Exception:
            out.append(body[m.start() : p_close + 1])
            i = p_close + 1
            continue

        # Parse then-branch (block or single statement)
        j = p_close + 1
        while j < n and body[j].isspace():
            j += 1
        if j < n and body[j] == "{":
            t_end = find_matching(body, j, "{", "}")
            then_code = body[j + 1 : t_end]
            after_then = t_end + 1
        else:
            semi = body.find(";", j)
            if semi < 0:
                out.append(body[m.start() :])
                break
            then_code = body[j : semi + 1]
            after_then = semi + 1

        # Optional else-branch
        k = after_then
        while k < n and body[k].isspace():
            k += 1
        else_code = ""
        after_all = after_then
        if re.match(r"else\b", body[k:]):
            k += 4
            while k < n and body[k].isspace():
                k += 1
            if k < n and body[k] == "{":
                e_end = find_matching(body, k, "{", "}")
                else_code = body[k + 1 : e_end]
                after_all = e_end + 1
            else:
                semi = body.find(";", k)
                if semi >= 0:
                    else_code = body[k : semi + 1]
                    after_all = semi + 1

        chosen = then_code if cond_val else else_code
        out.append(prune_if_constexpr(chosen, env))
        i = after_all
    return "".join(out)


def _align_up(val: int, align: int) -> int:
    if align <= 1:
        return val
    return (val + align - 1) // align * align


@dataclass
class SmemDecl:
    name: str
    kind: str  # "scalar", "array", "struct", "union"
    size: int
    align: int
    dims: Tuple[int, ...] = ()
    children: Tuple["SmemDecl", ...] = ()
    raw_type: str = ""


def parse_file_structs(src: str, env: Dict[str, int]) -> Dict[str, Tuple[int, int]]:
    """Parse file-scope struct definitions (including simple template<bool> specs)."""
    structs: Dict[str, Tuple[int, int]] = {}
    # Match `template<bool ...> struct Name { ... };` and `template<> struct Name<true/false> { ... };`
    pat = re.compile(
        r"(?:template\s*<([^>]*)>\s*)?struct\s+([A-Za-z_]\w*)(?:\s*<([^>]*)>)?\s*\{"
    )
    for m in pat.finditer(src):
        tpl_params = (m.group(1) or "").strip()
        name = m.group(2)
        tpl_args = (m.group(3) or "").strip()
        b_open = src.find("{", m.start())
        b_close = find_matching(src, b_open, "{", "}")
        if b_close < 0:
            continue
        inner = src[b_open + 1 : b_close]
        try:
            sz, al = _size_aggregate(inner, "struct", env, structs)
        except Exception:
            # Non-SMEM host/helper structs referencing external types (e.g. KeySpan) are irrelevant.
            continue
        if tpl_args:
            norm_arg = tpl_args.replace("true", "1").replace("false", "0").strip()
            structs[f"{name}<{norm_arg}>"] = (sz, al)
        elif tpl_params:
            structs[f"{name}<default>"] = (sz, al)
        else:
            structs[name] = (sz, al)
    return structs


def _parse_dims(dim_str: str, env: Dict[str, int]) -> Tuple[int, ...]:
    dims: List[int] = []
    i = 0
    while i < len(dim_str):
        if dim_str[i] == "[":
            end = find_matching(dim_str, i, "[", "]")
            if end < 0:
                break
            dims.append(eval_cpp_int_expr(dim_str[i + 1 : end], env))
            i = end + 1
        else:
            i += 1
    return tuple(dims)


def _strip_member_methods(body: str) -> str:
    """Remove inline member functions inside struct bodies so only data members remain."""
    out: List[str] = []
    i = 0
    n = len(body)
    while i < n:
        # Look for `(...) { ... }` method definitions (but not `alignas(16) struct {`)
        m = re.search(r"\b[A-Za-z_~]\w*\s*\([^;{}]*\)\s*(?:const\s*)?\{", body[i:])
        if not m:
            out.append(body[i:])
            break
        start = i + m.start()
        prefix = body[i:start]
        # Avoid stripping alignas(16) before struct/union
        if re.search(r"\balignas\s*$", body[max(0, start - 16) : start + 7]):
            out.append(body[i : start + 1])
            i = start + 1
            continue
        # Walk back to start of statement in prefix
        last_semi = max(prefix.rfind(";"), prefix.rfind("}"))
        out.append(prefix[: last_semi + 1] if last_semi >= 0 else "")
        brace_pos = i + m.end() - 1
        brace_end = find_matching(body, brace_pos, "{", "}")
        i = brace_end + 1 if brace_end >= 0 else n
    return "".join(out)


def _parse_fields(
    body: str, env: Dict[str, int], file_structs: Dict[str, Tuple[int, int]]
) -> List[SmemDecl]:
    """Parse data member declarations inside a struct or union body."""
    clean = _strip_member_methods(body)
    decls: List[SmemDecl] = []
    i = 0
    n = len(clean)
    while i < n:
        while i < n and clean[i] in " \t\r\n;":
            i += 1
        if i >= n:
            break
        # Optional alignas(N)
        explicit_align = 0
        m_al = re.match(r"alignas\s*\(([^)]+)\)\s*", clean[i:])
        if m_al:
            explicit_align = eval_cpp_int_expr(m_al.group(1), env)
            i += m_al.end()
        # Skip static_assert(...)
        if re.match(r"static_assert\b", clean[i:]):
            semi = clean.find(";", i)
            i = semi + 1 if semi >= 0 else n
            continue
        # Skip using / typedef
        if re.match(r"(?:using|typedef|constexpr|static)\b", clean[i:]):
            semi = clean.find(";", i)
            i = semi + 1 if semi >= 0 else n
            continue
        # Nested struct or union
        m_agg = re.match(r"(struct|union)\s*(?:([A-Za-z_]\w*)\s*)?\{", clean[i:])
        if m_agg:
            kind = m_agg.group(1)
            b_open = i + m_agg.end() - 1
            b_close = find_matching(clean, b_open, "{", "}")
            if b_close < 0:
                break
            semi = clean.find(";", b_close + 1)
            tail = clean[b_close + 1 : semi].strip() if semi >= 0 else ""
            m_tail = re.match(r"([A-Za-z_]\w*)?((?:\s*\[[^\]]+\])*)", tail)
            fname = (m_tail.group(1) if m_tail and m_tail.group(1) else m_agg.group(2) or f"anon_{kind}")
            dims = _parse_dims(m_tail.group(2), env) if (m_tail and m_tail.group(2)) else ()
            children = _parse_fields(clean[b_open + 1 : b_close], env, file_structs)
            elem_sz, elem_al = _layout_children(children, kind)
            if explicit_align > elem_al:
                elem_al = explicit_align
                elem_sz = _align_up(elem_sz, elem_al)
            count = 1
            for d in dims:
                count *= d
            decls.append(
                SmemDecl(
                    name=fname,
                    kind=kind,
                    size=elem_sz * count,
                    align=elem_al,
                    dims=dims,
                    children=tuple(children),
                    raw_type=kind,
                )
            )
            i = semi + 1 if semi >= 0 else b_close + 1
            continue
        # Regular field declaration until `;`
        semi = clean.find(";", i)
        if semi < 0:
            break
        stmt = clean[i:semi].strip()
        i = semi + 1
        if not stmt:
            continue
        parsed = _parse_single_var_decl(stmt, explicit_align, env, file_structs)
        if parsed is not None:
            decls.extend(parsed)
    return decls


def _layout_children(children: Sequence[SmemDecl], kind: str) -> Tuple[int, int]:
    """Compute (sizeof, alignof) of a struct or union from its fields."""
    if not children:
        return (1, 1)  # C++ empty struct has sizeof == 1
    if kind == "union":
        max_al = max(c.align for c in children)
        max_sz = max(c.size for c in children)
        return (_align_up(max_sz, max_al), max_al)
    offset = 0
    max_al = 1
    for c in children:
        max_al = max(max_al, c.align)
        offset = _align_up(offset, c.align)
        offset += c.size
    return (_align_up(offset, max_al), max_al)


def _size_aggregate(
    body: str, kind: str, env: Dict[str, int], file_structs: Dict[str, Tuple[int, int]]
) -> Tuple[int, int]:
    children = _parse_fields(body, env, file_structs)
    return _layout_children(children, kind)


def _resolve_type(
    ty_str: str, env: Dict[str, int], file_structs: Dict[str, Tuple[int, int]]
) -> Tuple[int, int]:
    t = " ".join(ty_str.strip().split())
    if t in PRIMITIVE_TYPES:
        return PRIMITIVE_TYPES[t]
    # Template struct instantiation like OvSmemSqStorage<QrSmem>
    m_tpl = re.match(r"([A-Za-z_]\w*)\s*<\s*([^>]+)\s*>$", t)
    if m_tpl:
        sname = m_tpl.group(1)
        arg_expr = m_tpl.group(2).strip()
        try:
            arg_val = eval_cpp_int_expr(arg_expr, env)
            key = f"{sname}<{arg_val}>"
            if key in file_structs:
                return file_structs[key]
        except Exception:
            pass
        if f"{sname}<default>" in file_structs:
            return file_structs[f"{sname}<default>"]
    if t in file_structs:
        return file_structs[t]
    raise ValueError(f"Unresolved SMEM type `{t}`")


def _parse_single_var_decl(
    stmt: str,
    explicit_align: int,
    env: Dict[str, int],
    file_structs: Dict[str, Tuple[int, int]],
) -> Optional[List[SmemDecl]]:
    """Parse `Type a[N], b[M]` (no nested struct body)."""
    s = re.sub(r"\b(?:volatile|const)\b", "", stmt).strip()
    m_al = re.match(r"alignas\s*\(([^)]+)\)\s*", s)
    if m_al:
        explicit_align = max(explicit_align, eval_cpp_int_expr(m_al.group(1), env))
        s = s[m_al.end() :].strip()
    # Match leading type (including unsigned int / template<...>)
    m_ty = re.match(
        r"(unsigned\s+(?:int|short|char)|[A-Za-z_]\w*(?:\s*<[^>]+>)?)\s+(.+)$",
        s,
        re.DOTALL,
    )
    if not m_ty:
        return None
    ty_str, rest = m_ty.group(1).strip(), m_ty.group(2).strip()
    elem_sz, elem_al = _resolve_type(ty_str, env, file_structs)
    if explicit_align > elem_al:
        elem_al = explicit_align
    out: List[SmemDecl] = []
    # Split declarators by top-level comma
    parts = [p.strip() for p in rest.split(",") if p.strip()]
    for part in parts:
        # Strip optional initializer `= ...` or `{...}`
        part = re.split(r"[={]", part, maxsplit=1)[0].strip()
        m_v = re.match(r"([A-Za-z_]\w*)((?:\s*\[[^\]]+\])*)", part)
        if not m_v:
            continue
        vname = m_v.group(1)
        dims = _parse_dims(m_v.group(2), env) if m_v.group(2) else ()
        count = 1
        for d in dims:
            count *= d
        out.append(
            SmemDecl(
                name=vname,
                kind="array" if dims else "scalar",
                size=elem_sz * count,
                align=elem_al,
                dims=dims,
                raw_type=ty_str,
            )
        )
    return out


def parse_shared_decls(
    body: str, env: Dict[str, int], file_structs: Dict[str, Tuple[int, int]]
) -> List[SmemDecl]:
    """Recursively extract all `__shared__` declarations from a pruned function body."""
    decls: List[SmemDecl] = []
    # Match optional `alignas(N)` before or after `__shared__`
    pat = re.compile(
        r"(?:alignas\s*\(([^)]+)\)\s*)?__shared__\s+(?:alignas\s*\(([^)]+)\)\s*)?"
    )
    pos = 0
    while True:
        m = pat.search(body, pos)
        if not m:
            break
        explicit_align = 0
        if m.group(1):
            explicit_align = max(explicit_align, eval_cpp_int_expr(m.group(1), env))
        if m.group(2):
            explicit_align = max(explicit_align, eval_cpp_int_expr(m.group(2), env))
        i = m.end()
        m_agg = re.match(r"(struct|union)\s*(?:([A-Za-z_]\w*)\s*)?\{", body[i:])
        if m_agg:
            kind = m_agg.group(1)
            b_open = i + m_agg.end() - 1
            b_close = find_matching(body, b_open, "{", "}")
            if b_close < 0:
                break
            semi = body.find(";", b_close + 1)
            tail = body[b_close + 1 : semi].strip() if semi >= 0 else ""
            m_tail = re.match(r"([A-Za-z_]\w*)?((?:\s*\[[^\]]+\])*)", tail)
            vname = (
                m_tail.group(1)
                if (m_tail and m_tail.group(1))
                else (m_agg.group(2) or f"anon_{kind}")
            )
            dims = _parse_dims(m_tail.group(2), env) if (m_tail and m_tail.group(2)) else ()
            children = _parse_fields(body[b_open + 1 : b_close], env, file_structs)
            elem_sz, elem_al = _layout_children(children, kind)
            if explicit_align > elem_al:
                elem_al = explicit_align
                elem_sz = _align_up(elem_sz, elem_al)
            count = 1
            for d in dims:
                count *= d
            decls.append(
                SmemDecl(
                    name=vname,
                    kind=kind,
                    size=elem_sz * count,
                    align=elem_al,
                    dims=dims,
                    children=tuple(children),
                    raw_type=kind,
                )
            )
            pos = semi + 1 if semi >= 0 else b_close + 1
            continue
        semi = body.find(";", i)
        if semi < 0:
            break
        stmt = body[i:semi].strip()
        parsed = _parse_single_var_decl(stmt, explicit_align, env, file_structs)
        if parsed:
            decls.extend(parsed)
        pos = semi + 1
    return decls


def total_static_smem_bytes(decls: Sequence[SmemDecl]) -> int:
    """Compute conservative total static SMEM (declaration order + natural alignment)."""
    offset = 0
    for d in decls:
        offset = _align_up(offset, d.align)
        offset += d.size
    return _align_up(offset, 4)


def find_divergent_syncthreads(body: str) -> List[Tuple[int, str]]:
    """Return list of (char_offset, offending_condition) for thread-divergent __syncthreads()."""
    findings: List[Tuple[int, str]] = []
    # Track enclosing control-statement headers via brace stack
    # Stack item: (is_ctrl_block, cond_str_if_ctrl)
    stack: List[Tuple[bool, str]] = []
    i = 0
    n = len(body)

    def _cond_divergent(cond: str) -> bool:
        toks = set(re.findall(r"\b[A-Za-z_]\w*\b", cond))
        return bool(toks & DIVERGENT_IDS)

    def _active_divergent_cond() -> Optional[str]:
        for is_ctrl, cond in stack:
            if is_ctrl and _cond_divergent(cond):
                return cond
        return None

    while i < n:
        # Check for control statements `if/for/while (...)`
        m_ctrl = re.match(r"\b(if|for|while)\s*\(", body[i:])
        if m_ctrl:
            p_open = i + m_ctrl.end() - 1
            p_close = find_matching(body, p_open, "(", ")")
            if p_close > p_open:
                cond = body[p_open + 1 : p_close].strip()
                j = p_close + 1
                while j < n and body[j].isspace():
                    j += 1
                if j < n and body[j] == "{":
                    stack.append((True, cond))
                    i = j + 1
                    continue
                # Single-statement body: inspect up to `;`
                semi = body.find(";", j)
                if semi > j:
                    single_stmt = body[j : semi + 1]
                    if "__syncthreads" in single_stmt and _cond_divergent(cond):
                        findings.append((j, cond))
                    i = semi + 1
                    continue
        if body[i] == "{":
            stack.append((False, ""))
            i += 1
            continue
        if body[i] == "}":
            if stack:
                stack.pop()
            i += 1
            continue
        if body.startswith("__syncthreads", i):
            div_cond = _active_divergent_cond()
            if div_cond is not None:
                findings.append((i, div_cond))
            i += len("__syncthreads")
            continue
        i += 1
    return findings


def _decl_contains_leaf(decl: SmemDecl, pred) -> bool:
    if pred(decl):
        return True
    return any(_decl_contains_leaf(c, pred) for c in decl.children)


def _find_shared_union_sharing(
    decls: Sequence[SmemDecl], pred_a, pred_b
) -> Optional[SmemDecl]:
    """Return the `__shared__ union` if pred_a and pred_b live in disjoint direct branches."""
    for d in decls:
        if d.kind == "union":
            branches_a = {idx for idx, c in enumerate(d.children) if _decl_contains_leaf(c, pred_a)}
            branches_b = {idx for idx, c in enumerate(d.children) if _decl_contains_leaf(c, pred_b)}
            if branches_a and branches_b and (branches_a - branches_b or branches_b - branches_a):
                if branches_a.isdisjoint(branches_b):
                    return d
    return None


# ---------------------------------------------------------------------------
# R1 / R2 / R3 Contract Auditors (returning list of structured error strings)
# ---------------------------------------------------------------------------
def audit_r1_hottail_scan(src: str) -> Tuple[List[str], Dict[str, int]]:
    """Audit R1 on `ov_saw_regq_hottail_scan` under MUSA (__MUSA_BUILD__=1)."""
    errs: List[str] = []
    smem_report: Dict[str, int] = {}
    clean = strip_comments(src)
    musa_src = eval_preprocessor(clean, {"__MUSA_BUILD__": 1, "__MUSACC__": 1})
    try:
        _, body = extract_function_body(musa_src, "ov_saw_regq_hottail_scan")
    except ValueError as exc:
        return [f"R1_HT_MISSING: {exc}"], smem_report

    base_env = {
        "kSkinnySplits": K_SKINNY_SPLITS,
        "kMusaQsaFuseMaxSplits": K_MUSA_QSA_FUSE_MAX_SPLITS,
        "kRecord": K_RECORD,
    }
    env0 = extract_constexpr_env(body, base_env)
    tile = env0.get("Tile")
    hot_tile = env0.get("HotTile")
    if tile != 16:
        errs.append(
            f"R1_HT_LOGICAL_TILE: MUSA logical cold Tile must be 16 (0-ULP softmax chunking), got {tile}"
        )
    if hot_tile != 4:
        errs.append(
            f"R1_HT_LOGICAL_HOTTILE: MUSA HotTile must be 4, got {hot_tile}"
        )

    file_structs = parse_file_structs(musa_src, env0)

    # Audit all 6 combinations of Selected x FuseMode with QrSmem=false
    for selected in (0, 1):
        for fuse_name, fuse_val in (("kSplit", 0), ("kDirectSplit1", 1), ("kFusedMulti", 2)):
            env = dict(env0)
            env.update({"Selected": selected, "FuseMode": fuse_val, "QrSmem": 0})
            pruned = prune_if_constexpr(body, env)
            decls = parse_shared_decls(pruned, env, file_structs)
            total_b = total_static_smem_bytes(decls)
            key = f"Sel={selected},{fuse_name},QrSmem=0"
            smem_report[key] = total_b
            if total_b > 2400:
                errs.append(
                    f"R1_HT_SMEM_LIMIT: [{key}] static SMEM = {total_b} B > 2,400 B "
                    f"(mp_21 cliff +520 B -> {total_b + 520} B > 3,072 B)"
                )
            # Dead sq[1][1] check: when QrSmem==false, no dead `sq` array placeholder or >=16 B storage
            for d in decls:
                if d.name == "sq" and (d.dims or d.size >= 16):
                    errs.append(
                        f"R1_HT_DEAD_SQ: [{key}] dead `sq` ({d.size} B, dims={d.dims}) under QrSmem=false "
                        f"(must use empty storage with no [1][1] array placeholder)"
                    )

            # Union aliasing check: cold sk & hot sh must share a union, and cold weights must live inside union
            unions = [d for d in decls if d.kind == "union"]
            if not unions:
                errs.append(f"R1_HT_UNION: [{key}] missing __shared__ union for disjoint cold/hot/epilogue phases")
            else:
                u = max(unions, key=lambda x: x.size)
                # Cold sk (1,024 B = [8][8] uint4) & hot sh (2,048 B = 128 uint4) must be in disjoint union branches
                has_cold_branch = any(
                    _decl_contains_leaf(c, lambda x: x.raw_type == "uint4" and x.size == 1024)
                    and _decl_contains_leaf(c, lambda x: x.raw_type == "float" and x.size == 512)
                    for c in u.children
                )
                has_hot_branch = any(
                    _decl_contains_leaf(c, lambda x: x.raw_type == "uint4" and x.size == 2048)
                    and _decl_contains_leaf(c, lambda x: x.raw_type == "float" and x.size == 128)
                    for c in u.children
                )
                if not has_cold_branch:
                    errs.append(
                        f"R1_HT_UNION_COLD: [{key}] union lacks cold branch with SubTile=8 sk(1024B) + weights[16][8](512B)"
                    )
                if not has_hot_branch:
                    errs.append(
                        f"R1_HT_UNION_HOT: [{key}] union lacks hot branch with sh(2048B) + weights[4][8](128B)"
                    )
                # Ensure no standalone `weights` array escaped outside the union
                for d in decls:
                    if d.kind != "union" and "weight" in d.name.lower() and d.size >= 128:
                        errs.append(
                            f"R1_HT_WEIGHTS_OUTSIDE_UNION: [{key}] `{d.name}` ({d.size} B) sits outside __shared__ union"
                        )

            # kDirectSplit1 zero-atomic / zero-SLC-barrier check
            if fuse_val == 1:
                if re.search(r"\batomic[A-Za-z0-9_]*\s*\(", pruned):
                    errs.append(
                        f"R1_HT_DIRECT1_NO_ATOMIC: [{key}] kDirectSplit1 contains atomic* (triggers mp_21 3.65x degrade)"
                    )
                if "__musa_barrier_slc" in pruned:
                    errs.append(
                        f"R1_HT_DIRECT1_NO_SLC: [{key}] kDirectSplit1 contains __musa_barrier_slc()"
                    )

            # Zero divergent __syncthreads() across all 6 instantiations
            div = find_divergent_syncthreads(pruned)
            if div:
                errs.append(
                    f"R1_HT_BARRIER_DIVERGENT: [{key}] divergent __syncthreads() inside `{div[0][1]}`"
                )

    # Cold segment 2x8-row half-step contract (Selected=0, kSplit)
    env_cold = dict(env0)
    env_cold.update({"Selected": 0, "FuseMode": 0, "QrSmem": 0})
    pruned_cold = prune_if_constexpr(body, env_cold)

    # Locate cold segment loop (`for (int base = begin; base < cold_hi; base += Tile)`)
    m_cold = re.search(r"for\s*\([^;]*base\s*=\s*begin[^;]*;\s*base\s*<\s*cold_hi[^)]*\)\s*\{", pruned_cold)
    if not m_cold:
        errs.append("R1_HT_HALFSTEP: missing cold segment loop `for (int base = begin; base < cold_hi; base += Tile)`")
    else:
        c_open = pruned_cold.find("{", m_cold.start())
        c_close = find_matching(pruned_cold, c_open, "{", "}")
        cold_loop = pruned_cold[c_open + 1 : c_close]
        # Must support either (Style A) SubTile=8 streaming loop OR (Style B) explicit 2nd half `if (count > 8)`
        has_sub_loop = bool(
            re.search(r"for\s*\(\s*int\s+([A-Za-z_]\w*)\s*=\s*0\s*;\s*\1\s*<\s*count\s*;\s*\1\s*\+=\s*(?:SubTile|8)\s*\)", cold_loop)
        )
        sub_loops = list(
            re.finditer(r"for\s*\(\s*int\s+([A-Za-z_]\w*)\s*=\s*0\s*;\s*\1\s*<\s*count\s*;\s*\1\s*\+=\s*(?:SubTile|8)\s*\)\s*\{", cold_loop)
        )
        explicit_half_ifs = list(
            re.finditer(r"if\s*\(\s*count\s*>\s*(?:8|SubTile)\s*\)\s*\{", cold_loop)
        )
        if has_sub_loop:
            if len(sub_loops) < 2:
                errs.append(
                    f"R1_HT_HALFSTEP: cold loop must have 2 SubTile=8 streaming loops (K and V), found {len(sub_loops)}"
                )
            else:
                # Verify both K-loop and V-loop use the loop variable as offset into weights[...] and base + ...
                for idx, lm in enumerate(sub_loops[:2]):
                    v = lm.group(1)
                    l_open = cold_loop.find("{", lm.start())
                    l_close = find_matching(cold_loop, l_open, "{", "}")
                    l_body = cold_loop[l_open + 1 : l_close]
                    if not re.search(rf"\bbase\s*\+\s*{v}\b", l_body):
                        errs.append(f"R1_HT_HALFSTEP: cold SubTile loop #{idx+1} missing `base + {v}` row offset")
                    if not re.search(rf"\[[^\]]*\b{v}\s*\+", l_body):
                        errs.append(f"R1_HT_HALFSTEP: cold SubTile loop #{idx+1} missing `[{v} + ...]` weights offset")
                    # Check V-loop ends with an unconditional __syncthreads() (not guarded by sub_off + SubTile < count)
                    if idx == 1:
                        tail_syncs = list(re.finditer(r"__syncthreads\s*\(\s*\)\s*;", l_body))
                        if len(tail_syncs) < 2:
                            errs.append("R1_HT_COLD_EXIT_BARRIER: cold V SubTile loop must have load + exit __syncthreads()")
                        else:
                            # Ensure the last __syncthreads() is at top-level depth 0 of l_body
                            last_pos = tail_syncs[-1].start()
                            depth = l_body[:last_pos].count("{") - l_body[:last_pos].count("}")
                            # Also check single-line `if (...) __syncthreads();`
                            line_start = l_body.rfind("\n", 0, last_pos) + 1
                            prev_line = l_body[line_start:last_pos].strip()
                            if depth != 0 or re.match(r"if\s*\(", prev_line):
                                errs.append(
                                    "R1_HT_COLD_EXIT_BARRIER: cold V-loop exit __syncthreads() is conditional; "
                                    "creates cold->hot / cold->epilogue union WAR hazard"
                                )
        elif len(explicit_half_ifs) >= 2:
            # Style B: explicit 2nd half `if (count > 8)` for both K and V
            for idx, im in enumerate(explicit_half_ifs[:2]):
                b_open = cold_loop.find("{", im.start())
                b_close = find_matching(cold_loop, b_open, "{", "}")
                h_body = cold_loop[b_open + 1 : b_close]
                if not re.search(r"\+\s*(?:8|SubTile)\b", h_body):
                    errs.append(
                        f"R1_HT_HALFSTEP: explicit 2nd half #{idx+1} missing `+ 8` / `+ SubTile` offset"
                    )
                if not re.search(r"weights\s*\[\s*(?:8|SubTile)\s*\+|weights\s*\[[^\]]*\+\s*(?:8|SubTile)\b", h_body):
                    errs.append(
                        f"R1_HT_HALFSTEP: explicit 2nd half #{idx+1} missing `+ 8` offset in weights[...]"
                    )
            # Ensure cold_loop ends with a top-level __syncthreads() (either inside each half or right after)
            # Check that the last statement in cold_loop is either top-level __syncthreads() or both halves end with it
            last_sync = cold_loop.rfind("__syncthreads")
            if last_sync < 0:
                errs.append("R1_HT_COLD_EXIT_BARRIER: cold loop missing exit __syncthreads()")
            else:
                after_last_if = cold_loop[find_matching(cold_loop, cold_loop.find("{", explicit_half_ifs[-1].start()), "{", "}") + 1 :]
                if "__syncthreads" not in after_last_if:
                    # Check if both 1st half (before 2nd half) and 2nd half end with __syncthreads()
                    h2_open = cold_loop.find("{", explicit_half_ifs[-1].start())
                    h2_close = find_matching(cold_loop, h2_open, "{", "}")
                    if "__syncthreads" not in cold_loop[h2_open:h2_close]:
                        errs.append("R1_HT_COLD_EXIT_BARRIER: explicit 2nd V-half missing exit __syncthreads()")
        else:
            errs.append(
                "R1_HT_HALFSTEP: cold loop lacks 2x8-row half-step streaming "
                "(neither 2 SubTile=8 loops nor 2 `if (count > 8)` blocks for K and V)"
            )

        # Cold V-phase must reload scales (`vs`) into `sks`
        if "vs" not in cold_loop or "sks" not in cold_loop:
            errs.append("R1_HT_HALFSTEP: cold loop missing `vs` -> `sks` reload in V phase")

    return errs, smem_report


def audit_r2_regq_scan(src: str) -> Tuple[List[str], int]:
    """Audit R2 on `ov_saw_regq_scan` under MUSA (__MUSA_BUILD__=1)."""
    errs: List[str] = []
    clean = strip_comments(src)
    musa_src = eval_preprocessor(clean, {"__MUSA_BUILD__": 1, "__MUSACC__": 1})
    try:
        _, body = extract_function_body(musa_src, "ov_saw_regq_scan")
    except ValueError as exc:
        return [f"R2_SCAN_MISSING: {exc}"], -1

    base_env = {"kSkinnySplits": K_SKINNY_SPLITS, "kRecord": K_RECORD}
    env0 = extract_constexpr_env(body, base_env)
    tile = env0.get("Tile")
    sub_tile = env0.get("SubTile")
    if tile != 32:
        errs.append(
            f"R2_SCAN_LOGICAL_TILE: MUSA `ov_saw_regq_scan` logical Tile must stay 32 (0-ULP), got {tile}"
        )
    if sub_tile is not None and sub_tile != 8:
        errs.append(
            f"R2_SCAN_SUBTILE: expected SubTile == 8 (4x8-row streaming), got {sub_tile}"
        )

    file_structs = parse_file_structs(musa_src, env0)
    worst_smem = 0
    for selected in (0, 1):
        env = dict(env0)
        env["Selected"] = selected
        pruned = prune_if_constexpr(body, env)
        decls = parse_shared_decls(pruned, env, file_structs)
        total_b = total_static_smem_bytes(decls)
        worst_smem = max(worst_smem, total_b)
        if total_b > 2400:
            errs.append(
                f"R2_SCAN_SMEM_LIMIT: [Sel={selected}] static SMEM = {total_b} B > 2,400 B "
                f"(mp_21 cliff +520 B -> {total_b + 520} B > 3,072 B)"
            )
        div = find_divergent_syncthreads(pruned)
        if div:
            errs.append(
                f"R2_SCAN_BARRIER_DIVERGENT: [Sel={selected}] divergent __syncthreads() inside `{div[0][1]}`"
            )

    # Verify 4x8-row streaming in both K and V phases with offset into weights[...]
    sub_loops = list(
        re.finditer(
            r"for\s*\(\s*int\s+([A-Za-z_]\w*)\s*=\s*0\s*;\s*\1\s*<\s*count\s*;\s*\1\s*\+=\s*(?:SubTile|8)\s*\)\s*\{",
            body,
        )
    )
    if len(sub_loops) < 2:
        errs.append(
            f"R2_SCAN_HALFSTEP: expected 2 SubTile=8 streaming loops (K and V), found {len(sub_loops)}"
        )
    else:
        for idx, lm in enumerate(sub_loops[:2]):
            v = lm.group(1)
            l_open = body.find("{", lm.start())
            l_close = find_matching(body, l_open, "{", "}")
            l_body = body[l_open + 1 : l_close]
            if not re.search(rf"\bbase\s*\+\s*{v}\b", l_body):
                errs.append(f"R2_SCAN_HALFSTEP: SubTile loop #{idx+1} missing `base + {v}` offset")
            # Must use `sub_off + ...` when indexing weights[...] (either directly or via `idx = sub_off + ...`)
            uses_direct_off = bool(re.search(rf"weights\s*\[[^\]]*\b{v}\s*\+", l_body))
            m_alias = re.search(rf"\b(?:const\s+)?int\s+([A-Za-z_]\w*)\s*=\s*{v}\s*\+", l_body)
            uses_alias_off = bool(m_alias and re.search(rf"weights\s*\[\s*{m_alias.group(1)}\s*\]", l_body))
            if not (uses_direct_off or uses_alias_off):
                errs.append(
                    f"R2_SCAN_HALFSTEP: SubTile loop #{idx+1} missing `{v} + ...` offset in `weights[...]`"
                )
            if len(re.findall(r"__syncthreads\s*\(\s*\)", l_body)) < 2:
                errs.append(f"R2_SCAN_HALFSTEP: SubTile loop #{idx+1} requires load + compute __syncthreads()")

    return errs, worst_smem


def audit_r3_merge_row(src: str) -> Tuple[List[str], int]:
    """Audit R3 on `ov_saw_skinny_merge_row<Parts=4, Workers=2>`."""
    errs: List[str] = []
    clean = strip_comments(src)
    musa_src = eval_preprocessor(clean, {"__MUSA_BUILD__": 1, "__MUSACC__": 1})
    try:
        _, body = extract_function_body(musa_src, "ov_saw_skinny_merge_row")
    except ValueError as exc:
        return [f"R3_MERGE_MISSING: {exc}"], -1

    base_env = {
        "kSkinnySplits": K_SKINNY_SPLITS,
        "kRecord": K_RECORD,
        "Parts": 4,
        "Workers": 2,
    }
    env = extract_constexpr_env(body, base_env)
    file_structs = parse_file_structs(musa_src, env)
    pruned = prune_if_constexpr(body, env)
    decls = parse_shared_decls(pruned, env, file_structs)
    total_b = total_static_smem_bytes(decls)

    if total_b > 2100:
        errs.append(
            f"R3_MERGE_SMEM_LIMIT: <Parts=4, Workers=2> static SMEM = {total_b} B > 2,100 B "
            f"(mp_21 cliff +536 B -> {total_b + 536} B > 3,072 B)"
        )

    # Check factors (1,024 B = 256 floats) & partial (2,052 B = 513 floats) live in disjoint branches of same union
    shared_u = _find_shared_union_sharing(
        decls,
        lambda d: d.raw_type == "float" and d.size == K_SKINNY_SPLITS * 4,
        lambda d: d.raw_type == "float" and d.size == ((2 - 1) * 2 * 256 + 1) * 4,
    )
    if shared_u is None:
        errs.append(
            "R3_MERGE_UNION: `factors[kSkinnySplits]` (1024B) and `partial[...]` (2052B) "
            "must be disjoint members of the same __shared__ union"
        )

    # Zero divergent __syncthreads()
    div = find_divergent_syncthreads(pruned)
    if div:
        errs.append(
            f"R3_MERGE_BARRIER_DIVERGENT: divergent __syncthreads() inside `{div[0][1]}`"
        )

    # Verify convergent WAR barrier strictly between factors read loop and `if (part)` partial write,
    # plus RAW barrier strictly between partial write and partial read.
    if shared_u is not None:
        fac_names = [c.name for c in shared_u.children if c.size == K_SKINNY_SPLITS * 4]
        part_names = [c.name for c in shared_u.children if c.size == ((2 - 1) * 2 * 256 + 1) * 4]
        fac_pat = "|".join(re.escape(f"{shared_u.name}.{fn}") for fn in fac_names)
        part_pat = "|".join(re.escape(f"{shared_u.name}.{pn}") for pn in part_names)
    else:
        fac_pat = r"\bfactors\b"
        part_pat = r"\bpartial\b"

    # Find last read of factors (after first __syncthreads() following tid<32 fill)
    fac_uses = list(re.finditer(rf"(?:{fac_pat})\s*\[", pruned))
    part_writes = list(re.finditer(rf"(?:{part_pat})\s*\[[^\]]+\]\s*=", pruned))
    part_reads = [
        m
        for m in re.finditer(rf"(?:{part_pat})\s*\[", pruned)
        if not any(m.start() == w.start() for w in part_writes)
    ]

    if not fac_uses or not part_writes or not part_reads:
        errs.append("R3_MERGE_WAR_BARRIER: could not locate factors read / partial write / partial read phases")
    else:
        last_fac_read = fac_uses[-1].end()
        first_part_write = part_writes[0].start()
        first_part_read = part_reads[0].start()
        # Locate `if (part)` guarding first_part_write
        if_part_matches = list(re.finditer(r"\bif\s*\(\s*part\s*\)", pruned[:first_part_write]))
        guard_pos = if_part_matches[-1].start() if if_part_matches else first_part_write

        # There must be a __syncthreads() strictly in (last_fac_read, guard_pos)
        between_fac_and_guard = pruned[last_fac_read:guard_pos]
        if "__syncthreads" not in between_fac_and_guard:
            errs.append(
                "R3_MERGE_WAR_BARRIER: missing convergent WAR __syncthreads() after factors read loop "
                "and strictly BEFORE `if (part)` partial write!"
            )

        # There must be a RAW __syncthreads() between partial write and partial read
        between_write_and_read = pruned[part_writes[-1].end() : first_part_read]
        if "__syncthreads" not in between_write_and_read:
            errs.append(
                "R3_MERGE_RAW_BARRIER: missing RAW __syncthreads() between partial write and partial read!"
            )

    # Check 0-ULP reduction order preserved: sums[k] accumulated before partial[k], then ov_sign2 -> ov_wht128_wave -> ov_sign1
    pos_sums = pruned.find("sums[k][j]")
    pos_part_rd = part_reads[0].start() if part_reads else -1
    pos_s2 = pruned.find("ov_sign2")
    pos_wht = pruned.find("ov_wht128_wave")
    pos_s1 = pruned.find("ov_sign1")
    if not (0 <= pos_sums < pos_part_rd < pos_s2 < pos_wht < pos_s1):
        errs.append("R3_MERGE_ORDER: 0-ULP reduction/WHT order (sums -> partial -> sign2 -> wht128 -> sign1) disrupted")

    return errs, total_b


def diagnose_merge_seqs_dual_instantiation(src: str) -> Dict[str, Any]:
    """Non-blocking diagnostic for `ov_saw_skinny_merge_seqs` dual-template SMEM stacking."""
    clean = strip_comments(src)
    musa_src = eval_preprocessor(clean, {"__MUSA_BUILD__": 1, "__MUSACC__": 1})
    try:
        _, seq_body = extract_function_body(musa_src, "ov_saw_skinny_merge_seqs")
        _, row_body = extract_function_body(musa_src, "ov_saw_skinny_merge_row")
    except ValueError:
        return {"found": False}
    has_p4 = "ov_saw_skinny_merge_row<4" in seq_body
    has_p1 = "ov_saw_skinny_merge_row<1>" in seq_body
    file_structs = parse_file_structs(musa_src, {"kSkinnySplits": K_SKINNY_SPLITS})
    env4 = extract_constexpr_env(row_body, {"kSkinnySplits": K_SKINNY_SPLITS, "Parts": 4, "Workers": 2})
    env1 = extract_constexpr_env(row_body, {"kSkinnySplits": K_SKINNY_SPLITS, "Parts": 1, "Workers": 1})
    b4 = total_static_smem_bytes(parse_shared_decls(prune_if_constexpr(row_body, env4), env4, file_structs))
    b1 = total_static_smem_bytes(parse_shared_decls(prune_if_constexpr(row_body, env1), env1, file_structs))
    stacked = (b4 + b1) if (has_p4 and has_p1) else max(b4, b1)
    return {
        "found": True,
        "inlines_both_p4_and_p1": has_p4 and has_p1,
        "smem_p4_w2": b4,
        "smem_p1_w1": b1,
        "stacked_static_smem": stacked,
        "est_elf_smem_with_528b_meta": stacked + 528,
        "exceeds_3072_cliff": (stacked + 528) > 3072,
    }


# ===========================================================================
# Module 2: Bit-Exact IEEE-754 FP32/FP16-RNE Oracle & GuardedSmemUnion
# ===========================================================================
def f32(x: float) -> float:
    return struct.unpack("<f", struct.pack("<f", x))[0]


def f32_bits(x: float) -> int:
    return struct.unpack("<I", struct.pack("<f", x))[0]


def f32_fma(a: float, b: float, c: float) -> float:
    """Single-rounding FP32 FMA matching device `fmaf(a, b, c)`."""
    return f32(math.fma(a, b, c))


def f32_exp(x: float) -> float:
    if math.isnan(x):
        return x
    if x <= -104.0:
        return 0.0
    if x >= 89.0:
        return float("inf")
    return f32(math.exp(x))


def f32_to_f16_u16(x: float) -> int:
    """IEEE-754 binary16 round-to-nearest-even bit encoding."""
    try:
        return struct.unpack("<H", struct.pack("<e", f32(x)))[0]
    except OverflowError:
        return 0xFC00 if math.copysign(1.0, x) < 0 else 0x7C00


def f16_u16_to_f32(u: int) -> float:
    return f32(struct.unpack("<e", struct.pack("<H", u & 0xFFFF))[0])


def ov_s4_unpack_nib(nib: int) -> int:
    return ((nib & 0xF) ^ 8) - 8


def ov_signed(x: float, signs: Tuple[int, int, int, int], i: int) -> float:
    return f32(-x) if ((signs[i >> 5] >> (i & 31)) & 1) else f32(x)


def ov_visible(pos: int, delta: int, capacity: int) -> int:
    if pos >= capacity - delta:
        return capacity
    if pos <= -delta:
        return 0
    return pos + delta


def ov_wht128_wave_all_lanes(vals_128: List[float]) -> List[float]:
    """Exact bit-for-bit emulation of `ov_wht128_wave(x[4], lane)` for 32 lanes x 4 regs."""
    # Lane `l` holds x[j] = vals_128[j * 32 + l]
    x = [[f32(vals_128[j * 32 + l]) for j in range(4)] for l in range(32)]
    for off in (1, 2, 4, 8, 16):
        nx = [[0.0] * 4 for _ in range(32)]
        for l in range(32):
            p = l ^ off
            if l & off:
                for j in range(4):
                    nx[l][j] = f32(x[p][j] - x[l][j])
            else:
                for j in range(4):
                    nx[l][j] = f32(x[l][j] + x[p][j])
        x = nx
    out = [0.0] * 128
    for l in range(32):
        a = f32(x[l][0] + x[l][1])
        b = f32(x[l][0] - x[l][1])
        c = f32(x[l][2] + x[l][3])
        d = f32(x[l][2] - x[l][3])
        out[0 * 32 + l] = f32(a + c)
        out[1 * 32 + l] = f32(b + d)
        out[2 * 32 + l] = f32(a - c)
        out[3 * 32 + l] = f32(b - d)
    return out


def ov_saw_wht128_store_head(acc_256: List[float], denom: float) -> List[float]:
    """Exact emulation of `ov_saw_wht128_store` for both H128 groups of one head."""
    out = [0.0] * 256
    for group in (0, 1):
        g_in = [ov_signed(acc_256[group * 128 + i], OV_SIGN2, i) for i in range(128)]
        g_wht = ov_wht128_wave_all_lanes(g_in)
        for i in range(128):
            out[group * 128 + i] = ov_signed(f32(g_wht[i] * denom), OV_SIGN1, i)
    return out


class SmemWarHazardError(RuntimeError):
    """Raised when a union member is overwritten without a convergent barrier."""


class GuardedSmemUnion:
    """Active poison & WAR-hazard detector for disjoint-phase SMEM unions."""

    POISON_F32 = struct.unpack("<f", struct.pack("<I", 0x7FC0BEEF))[0]  # Quiet NaN
    POISON_U32 = 0xDEADBEEF

    def __init__(self, members: Sequence[str]):
        self._members = set(members)
        self.active: Optional[str] = None
        self.dirty_reads_since_barrier: bool = False
        self.data: Dict[str, Any] = {}
        self.switch_count = 0
        self.poison_count = 0

    def barrier(self) -> None:
        self.dirty_reads_since_barrier = False

    def activate(self, member: str, init_payload: Dict[str, Any]) -> None:
        assert member in self._members, f"Unknown union member {member}"
        if self.active is not None and self.active != member:
            if self.dirty_reads_since_barrier:
                raise SmemWarHazardError(
                    f"WAR hazard switching union member `{self.active}` -> `{member}` without __syncthreads()!"
                )
            self.switch_count += 1
        # Poison all inactive members so stale reads explode immediately
        self.data.clear()
        self.active = member
        self.data[member] = init_payload
        self.poison_count += 1

    def check_active(self, member: str) -> Dict[str, Any]:
        if self.active != member:
            raise SmemWarHazardError(
                f"Access to inactive union member `{member}` (active is `{self.active}`)"
            )
        return self.data[member]

    def mark_read(self, member: str) -> Dict[str, Any]:
        payload = self.check_active(member)
        self.dirty_reads_since_barrier = True
        return payload

    def poison_subtile_slots(self, member: str, subtile: int) -> None:
        """Poison all [0..subtile-1] sk/sks slots before loading a new subtile."""
        if self.dirty_reads_since_barrier:
            raise SmemWarHazardError(
                f"WAR hazard reusing subtile slots in `{member}` without __syncthreads()!"
            )
        payload = self.check_active(member)
        payload["sk"] = [[self.POISON_U32] * 32 for _ in range(subtile)]
        payload["sks"] = [[self.POISON_F32, self.POISON_F32] for _ in range(subtile)]
        self.poison_count += 1


# ---------------------------------------------------------------------------
# Deterministic synthetic test-fixture generator (full 256-dim, 8 heads)
# ---------------------------------------------------------------------------
class SplitMix32:
    def __init__(self, seed: int):
        self.state = seed & 0xFFFFFFFF

    def next_u32(self) -> int:
        self.state = (self.state + 0x9E3779B9) & 0xFFFFFFFF
        z = self.state
        z = ((z ^ (z >> 16)) * 0x85EBCA6B) & 0xFFFFFFFF
        z = ((z ^ (z >> 13)) * 0xC2B2AE35) & 0xFFFFFFFF
        return (z ^ (z >> 16)) & 0xFFFFFFFF

    def next_f32(self, lo: float = -1.0, hi: float = 1.0) -> float:
        u = self.next_u32() / 4294967296.0
        return f32(lo + (hi - lo) * u)


@dataclass
class QsaFixture:
    n: int
    kv_heads: int
    kh: int
    scale: float
    query: List[List[float]]       # [8][256] for head group kh
    kc_u32: List[List[int]]        # [n][32] packed 256 x s4
    ks_u16: List[Tuple[int, int]]  # [n] x (s0, s1)
    vc_u32: List[List[int]]        # [n][32] packed 256 x s4
    vs_u16: List[Tuple[int, int]]  # [n] x (s0, s1)
    hot_k_u16: List[List[int]]     # [128][256] FP16 ring
    hot_v_u16: List[List[int]]     # [128][256] FP16 ring
    sel_ids: List[int]             # [n]
    sel_cold_end: int


def build_qsa_fixture(
    seed: int,
    n: int,
    regime: str = "normal",
    selected: bool = False,
    kh: int = 0,
) -> QsaFixture:
    rng = SplitMix32(seed)
    scale = f32(1.0 / math.sqrt(256.0))
    query = [[0.0] * 256 for _ in range(8)]
    for h in range(8):
        for d in range(256):
            if regime == "all_zero":
                query[h][d] = 0.0
            elif regime == "large_neg":
                query[h][d] = f32(-12.0 + rng.next_f32(-0.5, 0.5))
            elif regime == "single_spike":
                query[h][d] = f32(4.0 if d == (h * 7) % 256 else rng.next_f32(-0.05, 0.05))
            else:
                query[h][d] = rng.next_f32(-0.8, 0.8)

    # Physical row pool (at least max(n, 16) for selected indexing)
    pool_n = max(n, 16)
    kc_u32: List[List[int]] = []
    vc_u32: List[List[int]] = []
    ks_u16: List[Tuple[int, int]] = []
    vs_u16: List[Tuple[int, int]] = []
    for r in range(pool_n):
        if regime == "all_zero":
            kc_u32.append([0] * 32)
            vc_u32.append([0] * 32)
            ks_u16.append((0, 0))
            vs_u16.append((0, 0))
        else:
            if regime == "large_neg":
                # Positive nibbles (+7) dot with negative Q -> large negative logits
                kc_u32.append([0x77777777] * 32)
                ks_u16.append((f32_to_f16_u16(2.0), f32_to_f16_u16(2.0)))
            elif regime == "single_spike" and r == (n // 2):
                kc_u32.append([0x77777777] * 32)
                ks_u16.append((f32_to_f16_u16(3.5), f32_to_f16_u16(3.5)))
            else:
                kc_u32.append([rng.next_u32() for _ in range(32)])
                ks_u16.append(
                    (f32_to_f16_u16(rng.next_f32(0.05, 0.5)), f32_to_f16_u16(rng.next_f32(0.05, 0.5)))
                )
            vc_u32.append([rng.next_u32() for _ in range(32)])
            vs_u16.append(
                (f32_to_f16_u16(rng.next_f32(0.05, 0.5)), f32_to_f16_u16(rng.next_f32(0.05, 0.5)))
            )

    hot_k_u16: List[List[int]] = []
    hot_v_u16: List[List[int]] = []
    for slot in range(128):
        if regime == "all_zero":
            hot_k_u16.append([0] * 256)
            hot_v_u16.append([0] * 256)
        elif regime == "all_neg1_sel":
            # Fill hot ring with NaN to prove p < 0 NEVER touches hot_k / hot_v!
            hot_k_u16.append([0x7E00] * 256)
            hot_v_u16.append([0x7E00] * 256)
        elif regime == "large_neg":
            hot_k_u16.append([f32_to_f16_u16(12.0)] * 256)
            hot_v_u16.append([f32_to_f16_u16(rng.next_f32(-0.5, 0.5)) for _ in range(256)])
        elif regime == "single_spike" and slot == ((max(n - 1, 0)) & 127):
            hot_k_u16.append([f32_to_f16_u16(4.0)] * 256)
            hot_v_u16.append([f32_to_f16_u16(rng.next_f32(-0.5, 0.5)) for _ in range(256)])
        else:
            hot_k_u16.append([f32_to_f16_u16(rng.next_f32(-0.6, 0.6)) for _ in range(256)])
            hot_v_u16.append([f32_to_f16_u16(rng.next_f32(-0.6, 0.6)) for _ in range(256)])

    sel_cold_end = max(0, (pool_n & ~63) if pool_n >= 64 else pool_n // 2)
    sel_ids: List[int] = []
    if selected:
        for i in range(n):
            if regime == "all_neg1_sel":
                sel_ids.append(-1)
            elif i % 5 == 2:
                sel_ids.append(-1)  # Negative sentinel mixed with valid rows
            else:
                sel_ids.append((i * 7 + (seed & 3)) % pool_n)
    else:
        sel_ids = list(range(n))

    return QsaFixture(
        n=n,
        kv_heads=2,
        kh=kh,
        scale=scale,
        query=query,
        kc_u32=kc_u32,
        ks_u16=ks_u16,
        vc_u32=vc_u32,
        vs_u16=vs_u16,
        hot_k_u16=hot_k_u16,
        hot_v_u16=hot_v_u16,
        sel_ids=sel_ids,
        sel_cold_end=sel_cold_end,
    )


def _dot_s4_row_all_heads(
    row_u32: Sequence[int], s0: float, s1: float, qr_scaled: Sequence[Sequence[float]]
) -> List[float]:
    """Exact 16-lane x 16-nibble + XOR butterfly (off=8,4,2,1) dot product for 8 heads."""
    out = [0.0] * 8
    _fma = f32_fma
    _f32 = f32
    for h in range(8):
        qh = qr_scaled[h]
        lanes = [0.0] * 16
        for l16 in range(16):
            w0 = row_u32[l16 * 2]
            w1 = row_u32[l16 * 2 + 1]
            qbase = l16 * 16
            d = 0.0
            d = _fma(float(((w0) & 0xF) ^ 8) - 8.0, qh[qbase + 0], d)
            d = _fma(float(((w0 >> 4) & 0xF) ^ 8) - 8.0, qh[qbase + 1], d)
            d = _fma(float(((w0 >> 8) & 0xF) ^ 8) - 8.0, qh[qbase + 2], d)
            d = _fma(float(((w0 >> 12) & 0xF) ^ 8) - 8.0, qh[qbase + 3], d)
            d = _fma(float(((w0 >> 16) & 0xF) ^ 8) - 8.0, qh[qbase + 4], d)
            d = _fma(float(((w0 >> 20) & 0xF) ^ 8) - 8.0, qh[qbase + 5], d)
            d = _fma(float(((w0 >> 24) & 0xF) ^ 8) - 8.0, qh[qbase + 6], d)
            d = _fma(float(((w0 >> 28) & 0xF) ^ 8) - 8.0, qh[qbase + 7], d)
            d = _fma(float(((w1) & 0xF) ^ 8) - 8.0, qh[qbase + 8], d)
            d = _fma(float(((w1 >> 4) & 0xF) ^ 8) - 8.0, qh[qbase + 9], d)
            d = _fma(float(((w1 >> 8) & 0xF) ^ 8) - 8.0, qh[qbase + 10], d)
            d = _fma(float(((w1 >> 12) & 0xF) ^ 8) - 8.0, qh[qbase + 11], d)
            d = _fma(float(((w1 >> 16) & 0xF) ^ 8) - 8.0, qh[qbase + 12], d)
            d = _fma(float(((w1 >> 20) & 0xF) ^ 8) - 8.0, qh[qbase + 13], d)
            d = _fma(float(((w1 >> 24) & 0xF) ^ 8) - 8.0, qh[qbase + 14], d)
            d = _fma(float(((w1 >> 28) & 0xF) ^ 8) - 8.0, qh[qbase + 15], d)
            lanes[l16] = _f32(d * (s1 if l16 >= 8 else s0))
        # Exact 16-lane XOR butterfly reduction (off = 8, 4, 2, 1)
        for off in (8, 4, 2, 1):
            lanes = [_f32(lanes[i] + lanes[i ^ off]) for i in range(16)]
        out[h] = lanes[0]
    return out


def _dot_f16_row_all_heads(
    row_u16: Sequence[int], qr_scaled: Sequence[Sequence[float]]
) -> List[float]:
    """Exact 16-lane x 16-FP16 + XOR butterfly (off=8,4,2,1) dot product for 8 heads."""
    row_f = [f16_u16_to_f32(u) for u in row_u16]
    out = [0.0] * 8
    _fma = f32_fma
    _f32 = f32
    for h in range(8):
        qh = qr_scaled[h]
        lanes = [0.0] * 16
        for l16 in range(16):
            qbase = l16 * 16
            d = 0.0
            for k in range(16):
                d = _fma(row_f[qbase + k], qh[qbase + k], d)
            lanes[l16] = d
        for off in (8, 4, 2, 1):
            lanes = [_f32(lanes[i] + lanes[i ^ off]) for i in range(16)]
        out[h] = lanes[0]
    return out


def _load_selected_hot_row_u16(
    p: int, sel_cold_end: int, c_u32: Sequence[Sequence[int]], s_u16: Sequence[Tuple[int, int]], hot_u16: Sequence[Sequence[int]]
) -> List[int]:
    """Exact emulation of `ov_load_selected_hot_row` returning 256 FP16 u16 values."""
    if p < 0:
        return [0] * 256
    if p >= sel_cold_end:
        return list(hot_u16[p & 127])
    row_u32 = c_u32[p]
    s0 = f16_u16_to_f32(s_u16[p][0])
    s1 = f16_u16_to_f32(s_u16[p][1])
    out = [0] * 256
    for w_idx in range(32):
        word = row_u32[w_idx]
        norm = s1 if w_idx >= 16 else s0
        base = w_idx * 8
        for k in range(8):
            v = f32(float(ov_s4_unpack_nib(word >> (k * 4))) * norm)
            out[base + k] = f32_to_f16_u16(v)
    return out


def _online_softmax_block(
    weights_block: List[List[float]], count: int, top: List[float], sum_v: List[float]
) -> List[float]:
    """Exact 32-lane warp XOR online softmax over `count` rows for 8 heads."""
    shrink = [1.0] * 8
    for hh in range(8):
        dots = [weights_block[l][hh] if l < count else NEG_INF for l in range(32)]
        # Peak reduction (off = 16, 8, 4, 2, 1)
        peaks = [max(top[hh], dots[l]) for l in range(32)]
        for off in (16, 8, 4, 2, 1):
            peaks = [max(peaks[l], peaks[l ^ off]) for l in range(32)]
        peak = peaks[0]
        factor = 1.0 if peak == NEG_INF else f32_exp(f32(top[hh] - peak))
        zs = [0.0 if peak == NEG_INF else f32_exp(f32(dots[l] - peak)) for l in range(32)]
        for l in range(count):
            weights_block[l][hh] = zs[l]
        # Sum reduction (off = 16, 8, 4, 2, 1)
        zred = list(zs)
        for off in (16, 8, 4, 2, 1):
            zred = [f32(zred[l] + zred[l ^ off]) for l in range(32)]
        sum_v[hh] = f32_fma(sum_v[hh], factor, zred[0])
        top[hh] = peak
        shrink[hh] = factor
    return shrink


def _accum_s4_row(
    row_u32: Sequence[int], s0: float, s1: float, weights_row: Sequence[float], acc: List[List[float]]
) -> None:
    """Exact `tid`-indexed byte unpack & FMA accumulate for 1 SAW4 value row."""
    _fma = f32_fma
    _f32 = f32
    vals = [0.0] * 256
    for tid in range(128):
        word = row_u32[tid >> 2]
        byte = (word >> ((tid & 3) * 8)) & 0xFF
        norm = s1 if (tid >> 6) else s0
        vals[tid * 2] = _f32(float(((byte) & 0xF) ^ 8) - 8.0) * norm
        vals[tid * 2] = _f32(vals[tid * 2])
        vals[tid * 2 + 1] = _f32(float(((byte >> 4) & 0xF) ^ 8) - 8.0) * norm
        vals[tid * 2 + 1] = _f32(vals[tid * 2 + 1])
    for hh in range(8):
        w = weights_row[hh]
        ah = acc[hh]
        for i in range(256):
            ah[i] = _fma(w, vals[i], ah[i])


def _accum_f16_row(row_u16: Sequence[int], weights_row: Sequence[float], acc: List[List[float]]) -> None:
    _fma = f32_fma
    vals = [f16_u16_to_f32(u) for u in row_u16]
    for hh in range(8):
        w = weights_row[hh]
        ah = acc[hh]
        for i in range(256):
            ah[i] = _fma(w, vals[i], ah[i])


def sim_hottail_scan(
    fix: QsaFixture,
    splits: int,
    split: int,
    selected: bool = False,
    direct_split1: bool = False,
    tile: int = 16,
    hot_tile: int = 4,
    sub_tile: int = 16,
    use_guarded_union: bool = False,
    inject_bug: Optional[str] = None,
) -> Tuple[List[float], List[float], List[List[float]], Optional[GuardedSmemUnion]]:
    """Simulate `ov_saw_regq_hottail_scan`.

    Returns (top[8], sum[8], payload[8][256], union_tracker).
    When `direct_split1=True`, `payload` is the WHT128-stored final output[8][256];
    otherwise `payload` is the raw split record `acc[8][256]`.
    """
    n = fix.n
    if not selected:
        tiles = (n - 1) // tile + 1 if n > 0 else 0
        first = tiles * split // splits
        last = tiles * (split + 1) // splits
        begin = first * tile
        end = min(n, last * tile)
    else:
        tiles = (n - 1) // hot_tile + 1 if n > 0 else 0
        first = tiles * split // splits
        last = tiles * (split + 1) // splits
        begin = first * hot_tile
        end = min(n, last * hot_tile)

    u = GuardedSmemUnion(("cold", "hot", "direct_epilogue")) if use_guarded_union else None

    if not selected and begin >= end:
        if direct_split1:
            return [NEG_INF] * 8, [0.0] * 8, [[0.0] * 256 for _ in range(8)], u
        return [NEG_INF] * 8, [0.0] * 8, [[0.0] * 256 for _ in range(8)], u

    qr_scaled = [[f32(fix.query[h][d] * fix.scale) for d in range(256)] for h in range(8)]
    acc = [[0.0] * 256 for _ in range(8)]
    top = [NEG_INF] * 8
    sum_v = [0.0] * 8

    if not selected:
        cold_end = n & ~63
        cold_hi = min(end, cold_end)
        hot_lo = max(begin, cold_end)

        # Segment 1: Cold SAW4 [begin, cold_hi)
        if begin < cold_hi and u is not None:
            u.activate(
                "cold",
                {
                    "sk": [[GuardedSmemUnion.POISON_U32] * 32 for _ in range(sub_tile)],
                    "sks": [[GuardedSmemUnion.POISON_F32, GuardedSmemUnion.POISON_F32] for _ in range(sub_tile)],
                    "weights": [[GuardedSmemUnion.POISON_F32] * 8 for _ in range(tile)],
                },
            )
        for base in range(begin, cold_hi, tile):
            count = min(tile, cold_hi - base)
            weights_tile = [[0.0] * 8 for _ in range(tile)] if u is None else u.check_active("cold")["weights"]

            # K-load & K-dot in SubTile chunks
            for sub_off in range(0, count, sub_tile):
                scnt = min(sub_tile, count - sub_off)
                if u is not None:
                    u.poison_subtile_slots("cold", sub_tile)
                    cold = u.check_active("cold")
                    for i0 in range(scnt):
                        cold["sk"][i0] = list(fix.kc_u32[base + sub_off + i0])
                        cold["sks"][i0] = [
                            f16_u16_to_f32(fix.ks_u16[base + sub_off + i0][0]),
                            f16_u16_to_f32(fix.ks_u16[base + sub_off + i0][1]),
                        ]
                    u.barrier()
                    cold = u.mark_read("cold")
                    for i in range(scnt):
                        w_idx = i if (inject_bug == "drop_plus8" and sub_off > 0) else (sub_off + i)
                        dots = _dot_s4_row_all_heads(cold["sk"][i], cold["sks"][i][0], cold["sks"][i][1], qr_scaled)
                        cold["weights"][w_idx] = dots
                    u.barrier()
                else:
                    for i in range(scnt):
                        r = base + sub_off + i
                        s0 = f16_u16_to_f32(fix.ks_u16[r][0])
                        s1 = f16_u16_to_f32(fix.ks_u16[r][1])
                        w_idx = i if (inject_bug == "drop_plus8" and sub_off > 0) else (sub_off + i)
                        weights_tile[w_idx] = _dot_s4_row_all_heads(fix.kc_u32[r], s0, s1, qr_scaled)

            # Online softmax over full logical `Tile`
            if u is not None:
                weights_tile = u.mark_read("cold")["weights"]
            shrink = _online_softmax_block(weights_tile, count, top, sum_v)
            if u is not None:
                u.barrier()

            for hh in range(8):
                sh = shrink[hh]
                ah = acc[hh]
                for d in range(256):
                    ah[d] = f32(ah[d] * sh)

            # V-load & V-accum in SubTile chunks
            for sub_off in range(0, count, sub_tile):
                scnt = min(sub_tile, count - sub_off)
                if u is not None:
                    u.poison_subtile_slots("cold", sub_tile)
                    cold = u.check_active("cold")
                    for i0 in range(scnt):
                        cold["sk"][i0] = list(fix.vc_u32[base + sub_off + i0])
                        cold["sks"][i0] = [
                            f16_u16_to_f32(fix.vs_u16[base + sub_off + i0][0]),
                            f16_u16_to_f32(fix.vs_u16[base + sub_off + i0][1]),
                        ]
                    u.barrier()
                    cold = u.mark_read("cold")
                    for j in range(scnt):
                        w_idx = j if (inject_bug == "drop_plus8" and sub_off > 0) else (sub_off + j)
                        _accum_s4_row(cold["sk"][j], cold["sks"][j][0], cold["sks"][j][1], cold["weights"][w_idx], acc)
                    if not (inject_bug == "omit_cold_exit_barrier" and sub_off + sub_tile >= count):
                        u.barrier()
                else:
                    for j in range(scnt):
                        r = base + sub_off + j
                        s0 = f16_u16_to_f32(fix.vs_u16[r][0])
                        s1 = f16_u16_to_f32(fix.vs_u16[r][1])
                        w_idx = j if (inject_bug == "drop_plus8" and sub_off > 0) else (sub_off + j)
                        _accum_s4_row(fix.vc_u32[r], s0, s1, weights_tile[w_idx], acc)

        # Segment 2: Hot H128-FP16 [hot_lo, end)
        if hot_lo < end and u is not None:
            u.activate(
                "hot",
                {
                    "sh": [[GuardedSmemUnion.POISON_U32 & 0xFFFF] * 256 for _ in range(hot_tile)],
                    "weights": [[GuardedSmemUnion.POISON_F32] * 8 for _ in range(hot_tile)],
                },
            )
        for base in range(hot_lo, end, hot_tile):
            count = min(hot_tile, end - base)
            if u is not None:
                hot = u.check_active("hot")
                for w in range(count):
                    hot["sh"][w] = list(fix.hot_k_u16[(base + w) & 127])
                u.barrier()
                hot = u.mark_read("hot")
                for i in range(count):
                    hot["weights"][i] = _dot_f16_row_all_heads(hot["sh"][i], qr_scaled)
                u.barrier()
                hot = u.check_active("hot")
                for w in range(count):
                    hot["sh"][w] = list(fix.hot_v_u16[(base + w) & 127])
                shrink = _online_softmax_block(hot["weights"], count, top, sum_v)
                u.barrier()
                for hh in range(8):
                    sh = shrink[hh]
                    acc[hh] = [f32(v * sh) for v in acc[hh]]
                hot = u.mark_read("hot")
                for j in range(count):
                    _accum_f16_row(hot["sh"][j], hot["weights"][j], acc)
                u.barrier()
            else:
                w_hot = [[0.0] * 8 for _ in range(hot_tile)]
                for i in range(count):
                    w_hot[i] = _dot_f16_row_all_heads(fix.hot_k_u16[(base + i) & 127], qr_scaled)
                shrink = _online_softmax_block(w_hot, count, top, sum_v)
                for hh in range(8):
                    sh = shrink[hh]
                    acc[hh] = [f32(v * sh) for v in acc[hh]]
                for j in range(count):
                    _accum_f16_row(fix.hot_v_u16[(base + j) & 127], w_hot[j], acc)
    else:
        # Selected == True: HotTile loop over sel_ids[begin..end)
        if begin < end and u is not None:
            u.activate(
                "hot",
                {
                    "sh": [[GuardedSmemUnion.POISON_U32 & 0xFFFF] * 256 for _ in range(hot_tile)],
                    "weights": [[GuardedSmemUnion.POISON_F32] * 8 for _ in range(hot_tile)],
                    "valid": [0] * hot_tile,
                },
            )
        for base in range(begin, end, hot_tile):
            count = min(hot_tile, end - base)
            valid = [1 if fix.sel_ids[base + t] >= 0 else 0 for t in range(count)]
            sh_k = [
                _load_selected_hot_row_u16(
                    fix.sel_ids[base + w], fix.sel_cold_end, fix.kc_u32, fix.ks_u16, fix.hot_k_u16
                )
                for w in range(count)
            ]
            if u is not None:
                hot = u.check_active("hot")
                hot["valid"][:count] = valid
                for w in range(count):
                    hot["sh"][w] = sh_k[w]
                u.barrier()
                hot = u.mark_read("hot")
                for i in range(count):
                    if not hot["valid"][i]:
                        hot["weights"][i] = [NEG_INF] * 8
                    else:
                        hot["weights"][i] = _dot_f16_row_all_heads(hot["sh"][i], qr_scaled)
                u.barrier()
                hot = u.check_active("hot")
                for w in range(count):
                    hot["sh"][w] = _load_selected_hot_row_u16(
                        fix.sel_ids[base + w], fix.sel_cold_end, fix.vc_u32, fix.vs_u16, fix.hot_v_u16
                    )
                shrink = _online_softmax_block(hot["weights"], count, top, sum_v)
                u.barrier()
                for hh in range(8):
                    sh = shrink[hh]
                    acc[hh] = [f32(v * sh) for v in acc[hh]]
                hot = u.mark_read("hot")
                for j in range(count):
                    _accum_f16_row(hot["sh"][j], hot["weights"][j], acc)
                u.barrier()
            else:
                w_hot = [[0.0] * 8 for _ in range(hot_tile)]
                for i in range(count):
                    if not valid[i]:
                        w_hot[i] = [NEG_INF] * 8
                    else:
                        w_hot[i] = _dot_f16_row_all_heads(sh_k[i], qr_scaled)
                shrink = _online_softmax_block(w_hot, count, top, sum_v)
                for hh in range(8):
                    sh = shrink[hh]
                    acc[hh] = [f32(v * sh) for v in acc[hh]]
                for j in range(count):
                    sh_v = _load_selected_hot_row_u16(
                        fix.sel_ids[base + j], fix.sel_cold_end, fix.vc_u32, fix.vs_u16, fix.hot_v_u16
                    )
                    _accum_f16_row(sh_v, w_hot[j], acc)

    if direct_split1:
        if u is not None:
            u.activate("direct_epilogue", {"smem_v": [[GuardedSmemUnion.POISON_F32] * 256 for _ in range(2)]})
        out_heads = [[0.0] * 256 for _ in range(8)]
        for hb in range(0, 8, 2):
            if u is not None:
                ep = u.check_active("direct_epilogue")
                ep["smem_v"][0] = list(acc[hb])
                ep["smem_v"][1] = list(acc[hb + 1])
                u.barrier()
                ep = u.mark_read("direct_epilogue")
                for hid in (0, 1):
                    total = sum_v[hb + hid]
                    denom = f32(K_UNIT / total) if total > 0.0 else 0.0
                    out_heads[hb + hid] = ov_saw_wht128_store_head(ep["smem_v"][hid], denom)
                if hb < 6:
                    u.barrier()
            else:
                for hid in (0, 1):
                    total = sum_v[hb + hid]
                    denom = f32(K_UNIT / total) if total > 0.0 else 0.0
                    out_heads[hb + hid] = ov_saw_wht128_store_head(acc[hb + hid], denom)
        return top, sum_v, out_heads, u

    return top, sum_v, acc, u


def sim_regq_scan(
    fix: QsaFixture,
    splits: int,
    split: int,
    selected: bool = False,
    tile: int = 32,
    sub_tile: int = 32,
    use_guarded_poison: bool = False,
) -> Tuple[List[float], List[float], List[List[float]]]:
    """Simulate `ov_saw_regq_scan` (logical Tile=32, SubTile=32 ref vs SubTile=8 MUSA)."""
    n = fix.n
    tiles = (n - 1) // tile + 1 if n > 0 else 0
    first = tiles * split // splits
    last = tiles * (split + 1) // splits
    begin = first * tile
    end = min(n, last * tile)

    qr_scaled = [[f32(fix.query[h][d] * fix.scale) for d in range(256)] for h in range(8)]
    acc = [[0.0] * 256 for _ in range(8)]
    top = [NEG_INF] * 8
    sum_v = [0.0] * 8

    u = GuardedSmemUnion(("scan",)) if use_guarded_poison else None
    if u is not None:
        u.activate(
            "scan",
            {
                "sk": [[GuardedSmemUnion.POISON_U32] * 32 for _ in range(sub_tile)],
                "sks": [[GuardedSmemUnion.POISON_F32, GuardedSmemUnion.POISON_F32] for _ in range(sub_tile)],
                "weights": [[GuardedSmemUnion.POISON_F32] * 8 for _ in range(tile)],
                "valid": [0] * tile,
            },
        )

    for base in range(begin, end, tile):
        count = min(tile, end - base)
        weights_tile = [[0.0] * 8 for _ in range(tile)] if u is None else u.check_active("scan")["weights"]
        valid = [0] * tile if u is None else u.check_active("scan")["valid"]

        for sub_off in range(0, count, sub_tile):
            scnt = min(sub_tile, count - sub_off)
            if u is not None:
                u.poison_subtile_slots("scan", sub_tile)
                sc = u.check_active("scan")
                for t in range(scnt):
                    p = fix.sel_ids[base + sub_off + t] if selected else (base + sub_off + t)
                    ok = (not selected) or (p >= 0)
                    sc["valid"][sub_off + t] = 1 if ok else 0
                    if ok:
                        sc["sk"][t] = list(fix.kc_u32[p])
                        sc["sks"][t] = [f16_u16_to_f32(fix.ks_u16[p][0]), f16_u16_to_f32(fix.ks_u16[p][1])]
                    else:
                        sc["sk"][t] = [0] * 32
                        sc["sks"][t] = [0.0, 0.0]
                u.barrier()
                sc = u.mark_read("scan")
                for i in range(scnt):
                    idx = sub_off + i
                    if selected and not sc["valid"][idx]:
                        sc["weights"][idx] = [NEG_INF] * 8
                    else:
                        sc["weights"][idx] = _dot_s4_row_all_heads(sc["sk"][i], sc["sks"][i][0], sc["sks"][i][1], qr_scaled)
                u.barrier()
            else:
                for i in range(scnt):
                    idx = sub_off + i
                    p = fix.sel_ids[base + idx] if selected else (base + idx)
                    ok = (not selected) or (p >= 0)
                    valid[idx] = 1 if ok else 0
                    if selected and not ok:
                        weights_tile[idx] = [NEG_INF] * 8
                    else:
                        s0 = f16_u16_to_f32(fix.ks_u16[p][0])
                        s1 = f16_u16_to_f32(fix.ks_u16[p][1])
                        weights_tile[idx] = _dot_s4_row_all_heads(fix.kc_u32[p], s0, s1, qr_scaled)

        if u is not None:
            weights_tile = u.mark_read("scan")["weights"]
        shrink = _online_softmax_block(weights_tile, count, top, sum_v)
        if u is not None:
            u.barrier()

        for hh in range(8):
            sh = shrink[hh]
            acc[hh] = [f32(v * sh) for v in acc[hh]]

        for sub_off in range(0, count, sub_tile):
            scnt = min(sub_tile, count - sub_off)
            if u is not None:
                u.poison_subtile_slots("scan", sub_tile)
                sc = u.check_active("scan")
                for t in range(scnt):
                    p = fix.sel_ids[base + sub_off + t] if selected else (base + sub_off + t)
                    if (not selected) or (p >= 0):
                        sc["sk"][t] = list(fix.vc_u32[p])
                        sc["sks"][t] = [f16_u16_to_f32(fix.vs_u16[p][0]), f16_u16_to_f32(fix.vs_u16[p][1])]
                    else:
                        sc["sk"][t] = [0] * 32
                        sc["sks"][t] = [0.0, 0.0]
                u.barrier()
                sc = u.mark_read("scan")
                for j in range(scnt):
                    _accum_s4_row(sc["sk"][j], sc["sks"][j][0], sc["sks"][j][1], sc["weights"][sub_off + j], acc)
                u.barrier()
            else:
                for j in range(scnt):
                    p = fix.sel_ids[base + sub_off + j] if selected else (base + sub_off + j)
                    if (not selected) or (p >= 0):
                        s0 = f16_u16_to_f32(fix.vs_u16[p][0])
                        s1 = f16_u16_to_f32(fix.vs_u16[p][1])
                        _accum_s4_row(fix.vc_u32[p], s0, s1, weights_tile[sub_off + j], acc)
                    else:
                        _accum_s4_row([0] * 32, 0.0, 0.0, weights_tile[sub_off + j], acc)

    return top, sum_v, acc


def sim_merge_row_4_2(
    records: Sequence[Tuple[float, float, List[float]]],
    use_union: bool = False,
    with_war_barrier: bool = True,
    adversarial_worker1_race: bool = True,
) -> List[float]:
    """Exact bit-for-bit simulation of `ov_saw_skinny_merge_row<Parts=4, Workers=2>`.

    When `use_union=True` and `adversarial_worker1_race=True`, worker 1 finishes
    its split loop FIRST and attempts to write `smem_m.partial` BEFORE worker 0
    reads its remaining splits from `smem_m.factors` unless `with_war_barrier=True`.
    """
    splits = len(records)
    Parts, Workers, Local = 4, 2, 2

    # Wave 0 (tid < 32): compute peak m, factors[0..splits-1], and denom
    lane_m = [NEG_INF] * 32
    for l in range(32):
        m = NEG_INF
        for s in range(l, splits, 32):
            m = max(m, records[s][0])
        lane_m[l] = m
    for off in (16, 8, 4, 2, 1):
        lane_m = [max(lane_m[l], lane_m[l ^ off]) for l in range(32)]
    m_all = lane_m[0]

    # Raw shared union byte buffer (513 floats = 2,052 B) to expose true aliasing!
    union_floats = [GuardedSmemUnion.POISON_F32] * ((Workers - 1) * Local * 256 + 1)
    u = GuardedSmemUnion(("factors", "partial")) if use_union else None
    if u is not None:
        u.activate("factors", {"buf": union_floats})

    factors_separate = [0.0] * K_SKINNY_SPLITS
    lane_tot = [0.0] * 32
    for l in range(32):
        tot = 0.0
        for s in range(l, splits, 32):
            r0, r1, _ = records[s]
            f = f32_exp(f32(r0 - m_all)) if r1 > 0.0 else 0.0
            if use_union:
                union_floats[s] = f
            else:
                factors_separate[s] = f
            tot = f32_fma(f, r1, tot)
        lane_tot[l] = tot
    for off in (16, 8, 4, 2, 1):
        lane_tot = [f32(lane_tot[l] + lane_tot[l ^ off]) for l in range(32)]
    denom = f32(K_UNIT / lane_tot[0]) if lane_tot[0] > 0.0 else 0.0

    if u is not None:
        u.barrier()

    # Worker accumulation: worker 0 (part=0) and worker 1 (part=1)
    sums = [[[0.0] * 256 for _ in range(Local)] for _ in range(Workers)]
    partial_separate = [[0.0] * 256 for _ in range(Local)]

    def run_worker_accum(part: int) -> None:
        for s in range(part * Local, splits, Parts):
            for k in range(Local):
                if s + k < splits:
                    if use_union:
                        if u is not None:
                            u.mark_read("factors")
                        f = union_floats[s + k]
                    else:
                        f = factors_separate[s + k]
                    if f == 0.0:
                        continue
                    src = records[s + k][2]
                    sk = sums[part][k]
                    for idx in range(256):
                        sk[idx] = f32_fma(f, src[idx], sk[idx])

    def run_worker1_write_partial() -> None:
        if use_union:
            if u is not None:
                u.activate("partial", {"buf": union_floats})
            for k in range(Local):
                base = k * 256
                for idx in range(256):
                    union_floats[base + idx] = sums[1][k][idx]
        else:
            for k in range(Local):
                partial_separate[k] = list(sums[1][k])

    if use_union and not with_war_barrier and adversarial_worker1_race:
        # Adversarial schedule: worker 1 finishes first & writes partial while worker 0 still needs factors!
        run_worker_accum(1)
        run_worker1_write_partial()  # Triggers SmemWarHazardError when guarded!
        run_worker_accum(0)
    else:
        run_worker_accum(0)
        run_worker_accum(1)
        if u is not None:
            if with_war_barrier:
                u.barrier()
        run_worker1_write_partial()
        if u is not None:
            u.barrier()

    # Worker 0 (part == 0) final reduction in exact original order
    acc = list(sums[0][0])
    for k in range(1, Local):
        for idx in range(256):
            acc[idx] = f32(acc[idx] + sums[0][k][idx])
    for k in range(Parts - Local):
        if use_union:
            if u is not None:
                u.mark_read("partial")
            for idx in range(256):
                acc[idx] = f32(acc[idx] + union_floats[k * 256 + idx])
        else:
            for idx in range(256):
                acc[idx] = f32(acc[idx] + partial_separate[k][idx])

    return ov_saw_wht128_store_head(acc, denom)


def max_ulp_diff(a: Sequence[float], b: Sequence[float]) -> int:
    assert len(a) == len(b)
    worst = 0
    for x, y in zip(a, b):
        if math.isnan(x) or math.isnan(y):
            return 0x7FFFFFFF
        bx, by = f32_bits(x), f32_bits(y)
        if bx == by:
            continue
        # Treat +0.0 and -0.0 via strict bit equality (0-ULP means bitwise identical!)
        ix = bx if (bx & 0x80000000) == 0 else (0x80000000 - bx)
        iy = by if (by & 0x80000000) == 0 else (0x80000000 - by)
        worst = max(worst, abs(ix - iy) if abs(ix - iy) > 0 else 1)
    return worst


# ===========================================================================
# Algorithm-G Constrained Combinatorial Test Table (compact, zero spaghetti)
# Coordinates: (case_id, req_subset, n, splits, selected, direct_split1, regime)
# Covers ALL 18 boundary `n` values x 4 `splits` x Selected x FuseMode x 5 regimes.
# ===========================================================================
CCT_SCAN_ROWS: Tuple[Tuple[str, str, int, int, bool, bool, str], ...] = (
    # id,     req_subset,             n,   splits, sel,   direct1, regime
    ("C01", "R1+R2+R4:n=0_empty",     0,   1, False, True,  "normal"),
    ("C02", "R1+R2+R4:n=1_min",       1,   1, False, True,  "normal"),
    ("C03", "R1+R2+R4:n=7_sub-1",     7,   1, False, True,  "normal"),
    ("C04", "R1+R2+R4:n=8_sub",       8,   2, False, False, "normal"),
    ("C05", "R1+R2+R4:n=9_sub+1",     9,   1, False, True,  "single_spike"),
    ("C06", "R1+R2+R4:n=15_t16-1",   15,   2, True,  False, "normal"),
    ("C07", "R1+R2+R4:n=16_t16",     16,   1, False, True,  "all_zero"),
    ("C08", "R1+R2+R4:n=17_t16+1",   17,   4, False, False, "large_neg"),
    ("C09", "R1+R2+R4:n=31_t32-1",   31,   2, True,  False, "all_neg1_sel"),
    ("C10", "R1+R2+R4:n=32_t32",     32,   1, False, True,  "normal"),
    ("C11", "R1+R2+R4:n=33_t32+1",   33,   4, False, False, "normal"),
    ("C12", "R1+R2+R4:n=63_hotmax",  63,   2, False, False, "single_spike"),
    ("C13", "R1+R2+R4:n=64_cold1",   64,   1, False, True,  "normal"),
    ("C14", "R1+R2+R4:n=65_mix+1",   65,   1, False, True,  "normal"),
    ("C15", "R1+R2+R4:n=72_mix+8",   72,   2, False, False, "large_neg"),
    ("C16", "R1+R2+R4:n=80_mix+16",  80,   4, False, False, "normal"),
    ("C17", "R1+R2+R4:n=128_cold2", 128,   8, False, False, "normal"),
    ("C18", "R1+R2+R4:n=135_2c+7h", 135,   8, False, False, "single_spike"),
    # Distinct witnesses for high-risk interactions (Selected + large n / direct1 + all_zero / cold+hot 8-split)
    ("C19", "R1+R2+R4:sel_mix65",    65,   4, True,  False, "normal"),
    ("C20", "R1+R2+R4:sel_allneg1",  17,   1, True,  True,  "all_neg1_sel"),
    ("C21", "R1+R2+R4:cold_allzero", 72,   1, False, True,  "all_zero"),
    ("C22", "R1+R2+R4:cold_lneg",    80,   1, False, True,  "large_neg"),
)

# Merge-row <4, 2> CCT table: (case_id, splits, regime)
CCT_MERGE_ROWS: Tuple[Tuple[str, int, str], ...] = (
    ("M01", 1, "normal"),
    ("M02", 2, "normal"),
    ("M03", 4, "single_spike"),
    ("M04", 7, "mixed_empty"),
    ("M05", 8, "normal"),
    ("M06", 13, "large_neg"),
    ("M07", 16, "all_zero"),
    ("M08", 32, "mixed_empty"),
)


# ===========================================================================
# Module 4: Closed-Loop Meta-QA Fixtures (2 Distinct Goldens + 16 Mutations)
# ===========================================================================
GOLDEN_STYLE_A = r"""
constexpr int kSkinnySplits = 256;
constexpr int kMusaQsaFuseMaxSplits = 16;
constexpr int kRecord = 258;

enum class QsaFuseMode : int { kSplit = 0, kDirectSplit1 = 1, kFusedMulti = 2 };

template<bool Enable>
struct OvSmemSqStorage {
    __device__ __forceinline__ float* row(int) { return nullptr; }
};
template<>
struct OvSmemSqStorage<true> {
    alignas(16) float data[8][256];
    __device__ __forceinline__ float* row(int h) { return data[h]; }
};

#if defined(__MUSA_BUILD__)
template<bool Selected = false>
__device__ __forceinline__ void ov_saw_regq_scan(
    const float* query, const uint8_t* kc, const uint16_t* ks,
    const uint8_t* vc, const uint16_t* vs, float* rec, int kv_heads,
    int64_t pos, int room, int delta, float scale, int splits, int stride, int kh, int split,
    float* tail = nullptr, int main_heads = 0, const int32_t* sel_ids = nullptr) {
    constexpr int Tile = 32;
    constexpr int SubTile = 8;
    alignas(16) __shared__ uint4 sk[SubTile][8];
    __shared__ float sks[SubTile][2];
    __shared__ float weights[Tile][8];
    __shared__ float shrink[8];
    __shared__ uint8_t valid[Tile];
    for (int base = begin; base < end; base += Tile) {
        const int count = min(Tile, end - base);
        for (int sub_off = 0; sub_off < count; sub_off += SubTile) {
            const int scnt = min(SubTile, count - sub_off);
            if (i0 < scnt) sk[i0][sub] = key[(base + sub_off + i0) * 8 + sub];
            if (tid < scnt) { valid[sub_off + tid] = 1u; sks[tid][0] = 1.f; }
            __syncthreads();
            for (int i = 0; i < scnt; ++i) {
                const int idx = sub_off + i;
                if (l16 == 0) weights[idx][h] = d;
            }
            __syncthreads();
        }
        __syncthreads();
        for (int sub_off = 0; sub_off < count; sub_off += SubTile) {
            const int scnt = min(SubTile, count - sub_off);
            if (i0 < scnt) sk[i0][sub] = value[(base + sub_off + i0) * 8 + sub];
            if (tid < scnt) { sks[tid][0] = vs[base + sub_off + tid]; }
            __syncthreads();
            for (int j = 0; j < scnt; ++j) {
                const float w = weights[sub_off + j][hh];
                acc[hh][0] = fmaf(w, lo, acc[hh][0]);
            }
            __syncthreads();
        }
    }
}
#endif

template<bool Selected = false, QsaFuseMode FuseMode = QsaFuseMode::kSplit, bool QrSmem = false>
__device__ __forceinline__ void ov_saw_regq_hottail_scan(
    const float* query, const uint8_t* kc, const uint16_t* ks,
    const uint8_t* vc, const uint16_t* vs, const uint16_t* hot_k, const uint16_t* hot_v,
    float* rec, int kv_heads, int64_t pos, int room, int delta, float scale, int splits, int stride,
    int kh, int split, int64_t sel_cold_end = 0, const int32_t* sel_ids = nullptr,
    float* out = nullptr, uint32_t* done_cnt = nullptr, int slot = 0) {
#if defined(__MUSA_BUILD__)
    constexpr int Tile = 16;
    constexpr int HotTile = 4;
#else
    constexpr int Tile = 32;
    constexpr int HotTile = 8;
#endif
    constexpr int SubTile = HotTile * 2;
    alignas(16) __shared__ union {
        uint4 sk[HotTile * 32];
        struct {
            uint4 sk[HotTile * 2][8];
            float sks[HotTile * 2][2];
            float weights[Tile][8];
        } cold;
        struct {
            uint4 sh[HotTile * 32];
            float weights[HotTile][8];
            uint8_t valid[HotTile];
        } hot;
        struct {
            float fac[2][kMusaQsaFuseMaxSplits];
            float denom[2];
        } fuse;
    } smem_u;
    __shared__ float shrink[8];
    __shared__ OvSmemSqStorage<QrSmem> sq;
    __shared__ int s_is_last;

    if constexpr (!Selected) {
        for (int base = begin; base < cold_hi; base += Tile) {
            const int count = min(Tile, cold_hi - base);
            for (int sub_off = 0; sub_off < count; sub_off += SubTile) {
                const int scnt = min(SubTile, count - sub_off);
                if (i0 < scnt) smem_u.cold.sk[i0][sub] = key[(base + sub_off + i0) * 8 + sub];
                if (tid < scnt) smem_u.cold.sks[tid][0] = ks[base + sub_off + tid];
                __syncthreads();
                for (int i = 0; i < scnt; ++i) {
                    if (l16 == 0) smem_u.cold.weights[sub_off + i][h] = d;
                }
                __syncthreads();
            }
            __syncthreads();
            for (int sub_off = 0; sub_off < count; sub_off += SubTile) {
                const int scnt = min(SubTile, count - sub_off);
                if (i0 < scnt) smem_u.cold.sk[i0][sub] = value[(base + sub_off + i0) * 8 + sub];
                if (tid < scnt) smem_u.cold.sks[tid][0] = vs[base + sub_off + tid];
                __syncthreads();
                for (int j = 0; j < scnt; ++j) {
                    const float w = smem_u.cold.weights[sub_off + j][hh];
                    acc[hh][0] = fmaf(w, lo, acc[hh][0]);
                }
                __syncthreads();
            }
        }
        for (int base = hot_lo; base < end; base += HotTile) {
            __syncthreads();
        }
    }
    if constexpr (FuseMode == QsaFuseMode::kDirectSplit1) {
        __syncthreads();
        return;
    }
    if constexpr (FuseMode == QsaFuseMode::kFusedMulti) {
#if defined(__MUSACC__)
        __musa_barrier_slc();
#endif
        __syncthreads();
        if (tid == 0) { const uint32_t p = atomicAdd(&done_cnt[0], 1u); s_is_last = (p + 1u == splits); }
        __syncthreads();
    }
}

template<int Parts, int Workers = Parts>
__device__ __forceinline__ void ov_saw_skinny_merge_row(
    const float* rec, float* out, int stride, int splits, int head) {
    constexpr int Local = Parts / Workers;
    __shared__ union {
        float factors[kSkinnySplits];
        float partial[(Workers - 1) * Local * 256 + 1];
    } smem_m;
    __shared__ float denom;
    if (tid < 32) {
        for (int s = lane; s < splits; s += 32) smem_m.factors[s] = f;
    }
    __syncthreads();
    for (int s = part * Local; s < splits; s += Parts) {
        for (int k = 0; k < Local; ++k) if (s + k < splits) {
            const float f = smem_m.factors[s + k];
            sums[k][j] = fmaf(f, src[j * 32], sums[k][j]);
        }
    }
    if constexpr (Parts > 1) {
        if constexpr (Workers > 1) __syncthreads();
        if (part)
            for (int k = 0; k < Local; ++k)
                for (int j = 0; j < 4; ++j)
                    smem_m.partial[((part - 1) * Local + k) * 256 + j * 32 + lane] = sums[k][j];
        if constexpr (Workers > 1) __syncthreads();
        if (part) return;
        for (int k = 1; k < Local; ++k) acc[j] += sums[k][j];
        for (int k = 0; k < Parts - Local; ++k) acc[j] += smem_m.partial[k * 256 + j * 32 + lane];
    }
    acc[j] = ov_signed(acc[j], ov_sign2, j * 32 + lane);
    ov_wht128_wave(acc, lane);
    dst[j * 32] = ov_signed(acc[j] * denom, ov_sign1, j * 32 + lane);
}
"""

# Golden Style B: completely different naming, explicit `if (count > 8)` two-half-step,
# union-wrapped scan arrays, unconditional WAR barrier in merge_row.
GOLDEN_STYLE_B = r"""
constexpr int kSkinnySplits = 256;
constexpr int kMusaQsaFuseMaxSplits = 16;
constexpr int kRecord = 258;

enum class QsaFuseMode : int { kSplit = 0, kDirectSplit1 = 1, kFusedMulti = 2 };

struct EmptySq {};

#if defined(__MUSA_BUILD__)
template<bool Selected = false>
__device__ __forceinline__ void ov_saw_regq_scan(
    const float* query, const uint8_t* kc, const uint16_t* ks,
    const uint8_t* vc, const uint16_t* vs, float* rec, int kv_heads,
    int64_t pos, int room, int delta, float scale, int splits, int stride, int kh, int split,
    float* tail = nullptr, int main_heads = 0, const int32_t* sel_ids = nullptr) {
    constexpr int Tile = 32;
    constexpr int SubTile = 8;
    alignas(16) __shared__ union {
        struct { uint4 sk[8][8]; float sks[8][2]; } kv;
    } scan_u;
    __shared__ float weights[Tile][8];
    __shared__ float shrink[8];
    __shared__ uint8_t valid[Tile];
    for (int base = begin; base < end; base += Tile) {
        const int count = min(Tile, end - base);
        for (int so = 0; so < count; so += 8) {
            const int scnt = min(8, count - so);
            if (i0 < scnt) scan_u.kv.sk[i0][sub] = key[(base + so + i0) * 8 + sub];
            __syncthreads();
            for (int i = 0; i < scnt; ++i) weights[so + i][h] = d;
            __syncthreads();
        }
        __syncthreads();
        for (int so = 0; so < count; so += 8) {
            const int scnt = min(8, count - so);
            if (i0 < scnt) scan_u.kv.sk[i0][sub] = value[(base + so + i0) * 8 + sub];
            __syncthreads();
            for (int j = 0; j < scnt; ++j) acc[hh][0] = fmaf(weights[so + j][hh], lo, acc[hh][0]);
            __syncthreads();
        }
    }
}
#endif

template<bool Selected = false, QsaFuseMode FuseMode = QsaFuseMode::kSplit, bool QrSmem = false>
__device__ __forceinline__ void ov_saw_regq_hottail_scan(
    const float* query, const uint8_t* kc, const uint16_t* ks,
    const uint8_t* vc, const uint16_t* vs, const uint16_t* hot_k, const uint16_t* hot_v,
    float* rec, int kv_heads, int64_t pos, int room, int delta, float scale, int splits, int stride,
    int kh, int split, int64_t sel_cold_end = 0, const int32_t* sel_ids = nullptr,
    float* out = nullptr, uint32_t* done_cnt = nullptr, int slot = 0) {
#if defined(__MUSA_BUILD__)
    constexpr int Tile = 16;
    constexpr int HotTile = 4;
#else
    constexpr int Tile = 32;
    constexpr int HotTile = 8;
#endif
    alignas(16) __shared__ union {
        uint4 epilogue_v[128];
        struct {
            uint4 c_sk[8][8];
            float c_sks[8][2];
            float weights[Tile][8];
        } c_stage;
        struct {
            uint4 h_sh[HotTile * 32];
            float weights[HotTile][8];
            uint8_t valid[HotTile];
        } h_stage;
        struct {
            float fac[2][kMusaQsaFuseMaxSplits];
            float denom[2];
        } fuse_buf;
    } u_scratch;
    __shared__ float shrink[8];
    __shared__ EmptySq sq;
    __shared__ int s_is_last;

    if constexpr (!Selected) {
        for (int base = begin; base < cold_hi; base += Tile) {
            const int count = min(Tile, cold_hi - base);
            const int c0 = min(8, count);
            if (i0 < c0) u_scratch.c_stage.c_sk[i0][sub] = key[(base + i0) * 8 + sub];
            if (tid < c0) u_scratch.c_stage.c_sks[tid][0] = ks[base + tid];
            __syncthreads();
            for (int i = 0; i < c0; ++i) if (l16 == 0) u_scratch.c_stage.weights[i][h] = d;
            __syncthreads();
            if (count > 8) {
                const int c1 = count - 8;
                if (i0 < c1) u_scratch.c_stage.c_sk[i0][sub] = key[(base + 8 + i0) * 8 + sub];
                if (tid < c1) u_scratch.c_stage.c_sks[tid][0] = ks[base + 8 + tid];
                __syncthreads();
                for (int i = 0; i < c1; ++i) if (l16 == 0) u_scratch.c_stage.weights[8 + i][h] = d;
                __syncthreads();
            }
            // Online softmax over Tile=16
            __syncthreads();
            // V-phase explicit 2 halves
            if (i0 < c0) u_scratch.c_stage.c_sk[i0][sub] = value[(base + i0) * 8 + sub];
            if (tid < c0) u_scratch.c_stage.c_sks[tid][0] = vs[base + tid];
            __syncthreads();
            for (int j = 0; j < c0; ++j) acc[hh][0] = fmaf(u_scratch.c_stage.weights[j][hh], lo, acc[hh][0]);
            __syncthreads();
            if (count > 8) {
                const int c1 = count - 8;
                if (i0 < c1) u_scratch.c_stage.c_sk[i0][sub] = value[(base + 8 + i0) * 8 + sub];
                if (tid < c1) u_scratch.c_stage.c_sks[tid][0] = vs[base + 8 + tid];
                __syncthreads();
                for (int j = 0; j < c1; ++j) acc[hh][0] = fmaf(u_scratch.c_stage.weights[8 + j][hh], lo, acc[hh][0]);
                __syncthreads();
            }
        }
    }
    if constexpr (FuseMode == QsaFuseMode::kDirectSplit1) {
        __syncthreads();
        return;
    }
    if constexpr (FuseMode == QsaFuseMode::kFusedMulti) {
#if defined(__MUSACC__)
        __musa_barrier_slc();
#endif
        __syncthreads();
        if (tid == 0) { s_is_last = atomicAdd(&done_cnt[0], 1u) == splits - 1; }
        __syncthreads();
    }
}

template<int Parts, int Workers = Parts>
__device__ __forceinline__ void ov_saw_skinny_merge_row(
    const float* rec, float* out, int stride, int splits, int head) {
    constexpr int Local = Parts / Workers;
    __shared__ union {
        float w_fac[kSkinnySplits];
        float p_buf[(Workers - 1) * Local * 256 + 1];
    } merge_arena;
    __shared__ float denom;
    if (tid < 32) { for (int s = lane; s < splits; s += 32) merge_arena.w_fac[s] = f; }
    __syncthreads();
    for (int s = part * Local; s < splits; s += Parts) {
        for (int k = 0; k < Local; ++k) if (s + k < splits) {
            const float f = merge_arena.w_fac[s + k];
            sums[k][j] = fmaf(f, src[j * 32], sums[k][j]);
        }
    }
    if constexpr (Parts > 1) {
        __syncthreads();
        if (part) {
            for (int k = 0; k < Local; ++k)
                for (int j = 0; j < 4; ++j)
                    merge_arena.p_buf[((part - 1) * Local + k) * 256 + j * 32 + lane] = sums[k][j];
        }
        __syncthreads();
        if (part) return;
        for (int k = 1; k < Local; ++k) acc[j] += sums[k][j];
        for (int k = 0; k < Parts - Local; ++k) acc[j] += merge_arena.p_buf[k * 256 + j * 32 + lane];
    }
    acc[j] = ov_signed(acc[j], ov_sign2, j * 32 + lane);
    ov_wht128_wave(acc, lane);
    dst[j * 32] = ov_signed(acc[j] * denom, ov_sign1, j * 32 + lane);
}
"""


def _audit_all(src: str) -> List[str]:
    e1, _ = audit_r1_hottail_scan(src)
    e2, _ = audit_r2_regq_scan(src)
    e3, _ = audit_r3_merge_row(src)
    return e1 + e2 + e3


# 16 single-fault negative mutations: (id, base_golden, old, new, expected_err_prefix)
NEGATIVE_MUTATIONS: Tuple[Tuple[str, str, str, str, str], ...] = (
    (
        "M01_HT_MISSING_SECOND_HALF",
        "B",
        """            if (count > 8) {
                const int c1 = count - 8;
                if (i0 < c1) u_scratch.c_stage.c_sk[i0][sub] = key[(base + 8 + i0) * 8 + sub];
                if (tid < c1) u_scratch.c_stage.c_sks[tid][0] = ks[base + 8 + tid];
                __syncthreads();
                for (int i = 0; i < c1; ++i) if (l16 == 0) u_scratch.c_stage.weights[8 + i][h] = d;
                __syncthreads();
            }""",
        "            /* BUG: dropped 2nd half K load */",
        "R1_HT_HALFSTEP",
    ),
    (
        "M02_HT_MISSING_PLUS8_OFFSET",
        "B",
        "u_scratch.c_stage.weights[8 + i][h] = d;",
        "u_scratch.c_stage.weights[i][h] = d;",
        "R1_HT_HALFSTEP",
    ),
    (
        "M03_HT_WEIGHTS_OUTSIDE_UNION",
        "A",
        "            float weights[Tile][8];\n        } cold;",
        "        } cold;",
        "R1_HT_UNION_COLD",
    ),
    (
        "M04_HT_WEIGHTS_SPILL_OVER_2400B",
        "A",
        "    __shared__ float shrink[8];\n    __shared__ OvSmemSqStorage<QrSmem> sq;",
        "    __shared__ float shrink[8];\n    __shared__ float weights_extra[Tile][8];\n    __shared__ OvSmemSqStorage<QrSmem> sq;",
        "R1_HT_SMEM_LIMIT",
    ),
    (
        "M05_HT_DEAD_SQ_1X1_16B",
        "A",
        "    __shared__ OvSmemSqStorage<QrSmem> sq;",
        "    __shared__ uint4 sq[QrSmem ? 8 : 1][QrSmem ? 64 : 1];",
        "R1_HT_DEAD_SQ",
    ),
    (
        "M06_HT_TILE_SHRUNK_TO_8",
        "A",
        "    constexpr int Tile = 16;\n    constexpr int HotTile = 4;",
        "    constexpr int Tile = 8;\n    constexpr int HotTile = 4;",
        "R1_HT_LOGICAL_TILE",
    ),
    (
        "M07_HT_DIRECT1_ATOMIC_LEAK",
        "A",
        "    if constexpr (FuseMode == QsaFuseMode::kDirectSplit1) {\n        __syncthreads();\n        return;\n    }",
        "    if constexpr (FuseMode == QsaFuseMode::kDirectSplit1) {\n        if (tid == 0) atomicAdd(&done_cnt[0], 1u);\n        __syncthreads();\n        return;\n    }",
        "R1_HT_DIRECT1_NO_ATOMIC",
    ),
    (
        "M08_HT_DIRECT1_SLC_LEAK",
        "A",
        "    if constexpr (FuseMode == QsaFuseMode::kDirectSplit1) {\n        __syncthreads();\n        return;\n    }",
        "    if constexpr (FuseMode == QsaFuseMode::kDirectSplit1) {\n        __musa_barrier_slc();\n        __syncthreads();\n        return;\n    }",
        "R1_HT_DIRECT1_NO_SLC",
    ),
    (
        "M09_HT_DIVERGENT_SYNC",
        "A",
        "                if (tid < scnt) smem_u.cold.sks[tid][0] = ks[base + sub_off + tid];\n                __syncthreads();",
        "                if (tid < scnt) { smem_u.cold.sks[tid][0] = ks[base + sub_off + tid]; __syncthreads(); }",
        "R1_HT_BARRIER_DIVERGENT",
    ),
    (
        "M10_HT_OMIT_COLD_EXIT_BARRIER",
        "A",
        "                for (int j = 0; j < scnt; ++j) {\n                    const float w = smem_u.cold.weights[sub_off + j][hh];\n                    acc[hh][0] = fmaf(w, lo, acc[hh][0]);\n                }\n                __syncthreads();",
        "                for (int j = 0; j < scnt; ++j) {\n                    const float w = smem_u.cold.weights[sub_off + j][hh];\n                    acc[hh][0] = fmaf(w, lo, acc[hh][0]);\n                }\n                if (sub_off + SubTile < count) __syncthreads();",
        "R1_HT_COLD_EXIT_BARRIER",
    ),
    (
        "M11_SCAN_KEPT_SK32",
        "A",
        "    alignas(16) __shared__ uint4 sk[SubTile][8];",
        "    alignas(16) __shared__ uint4 sk[32][8];",
        "R2_SCAN_SMEM_LIMIT",
    ),
    (
        "M12_SCAN_TILE_SHRUNK_TO_16",
        "A",
        "    constexpr int Tile = 32;\n    constexpr int SubTile = 8;",
        "    constexpr int Tile = 16;\n    constexpr int SubTile = 8;",
        "R2_SCAN_LOGICAL_TILE",
    ),
    (
        "M13_SCAN_MISSING_SUB_OFFSET",
        "A",
        "            for (int j = 0; j < scnt; ++j) {\n                const float w = weights[sub_off + j][hh];",
        "            for (int j = 0; j < scnt; ++j) {\n                const float w = weights[j][hh];",
        "R2_SCAN_HALFSTEP",
    ),
    (
        "M14_SCAN_DIVERGENT_SYNC",
        "A",
        "            if (i0 < scnt) sk[i0][sub] = key[(base + sub_off + i0) * 8 + sub];",
        "            if (i0 < scnt) { sk[i0][sub] = key[(base + sub_off + i0) * 8 + sub]; __syncthreads(); }",
        "R2_SCAN_BARRIER_DIVERGENT",
    ),
    (
        "M15_MERGE_NO_UNION",
        "A",
        """    __shared__ union {
        float factors[kSkinnySplits];
        float partial[(Workers - 1) * Local * 256 + 1];
    } smem_m;""",
        """    __shared__ float factors[kSkinnySplits];
    __shared__ float partial[(Workers - 1) * Local * 256 + 1];""",
        "R3_MERGE_SMEM_LIMIT",
    ),
    (
        "M16_MERGE_SYNC_INSIDE_IF_PART",
        "A",
        """        if constexpr (Workers > 1) __syncthreads();
        if (part)
            for (int k = 0; k < Local; ++k)
                for (int j = 0; j < 4; ++j)
                    smem_m.partial[((part - 1) * Local + k) * 256 + j * 32 + lane] = sums[k][j];""",
        """        if (part) {
            if constexpr (Workers > 1) __syncthreads();
            for (int k = 0; k < Local; ++k)
                for (int j = 0; j < 4; ++j)
                    smem_m.partial[((part - 1) * Local + k) * 256 + j * 32 + lane] = sums[k][j];
        }""",
        "R3_MERGE_BARRIER_DIVERGENT",
    ),
    (
        "M17_MERGE_MISSING_WAR_BARRIER",
        "A",
        """    if constexpr (Parts > 1) {
        if constexpr (Workers > 1) __syncthreads();
        if (part)""",
        """    if constexpr (Parts > 1) {
        /* BUG: deleted WAR barrier */
        if (part)""",
        "R3_MERGE_WAR_BARRIER",
    ),
)


# ===========================================================================
# Unittest Suite (R1–R5)
# ===========================================================================
class TestWaveM8B1QsaSmem3kCliff(unittest.TestCase):
    """Adversarial TDD + Algorithm-G CCT + Meta-QA for Wave M8-B1."""

    # -----------------------------------------------------------------------
    # R4: 0-ULP Bit-Exact Oracle & GuardedSmemUnion CCT (hottail + regq_scan)
    # -----------------------------------------------------------------------
    def test_r4_cct_hottail_and_regq_scan_0ulp_poison_guarded(self) -> None:
        covered_n = set()
        covered_splits = set()
        covered_regimes = set()
        covered_selected = set()
        covered_direct1 = set()

        for row_idx, (cid, req_sub, n, splits, selected, direct1, regime) in enumerate(CCT_SCAN_ROWS):
            covered_n.add(n)
            covered_splits.add(splits)
            covered_regimes.add(regime)
            covered_selected.add(selected)
            covered_direct1.add(direct1)
            fix = build_qsa_fixture(seed=10007 + row_idx * 97, n=n, regime=regime, selected=selected, kh=row_idx & 1)

            # Test every split (or representative edge splits when splits==8: first, mid, last)
            split_indices = range(splits) if splits <= 4 else (0, 1, splits // 2, splits - 1)
            for sp in split_indices:
                with self.subTest(case=cid, req=req_sub, n=n, splits=splits, split=sp, sel=selected, d1=direct1):
                    # 1. ov_saw_regq_hottail_scan: 2x8-row SubTile=8 + GuardedSmemUnion vs Ref Tile=16 single-load
                    ref_top, ref_sum, ref_pay, _ = sim_hottail_scan(
                        fix, splits, sp, selected=selected, direct_split1=direct1,
                        tile=16, hot_tile=4, sub_tile=16, use_guarded_union=False,
                    )
                    new_top, new_sum, new_pay, u = sim_hottail_scan(
                        fix, splits, sp, selected=selected, direct_split1=direct1,
                        tile=16, hot_tile=4, sub_tile=8, use_guarded_union=True,
                    )
                    self.assertEqual(max_ulp_diff(ref_top, new_top), 0, f"{cid} hottail top ULP drift")
                    self.assertEqual(max_ulp_diff(ref_sum, new_sum), 0, f"{cid} hottail sum ULP drift")
                    for hh in range(8):
                        self.assertEqual(
                            max_ulp_diff(ref_pay[hh], new_pay[hh]),
                            0,
                            f"{cid} hottail head {hh} payload ULP drift (0-ULP required!)",
                        )
                    # For all_zero or all_neg1_sel, output must be strictly finite 0.0 (zero NaN from poisoned hot ring)
                    if regime in ("all_zero", "all_neg1_sel") and direct1:
                        for hh in range(8):
                            self.assertTrue(all(x == 0.0 for x in new_pay[hh]), f"{cid} non-zero/NaN on {regime}")
                    if u is not None and not selected and direct1 and n >= 65:
                        self.assertGreaterEqual(
                            u.switch_count, 2, f"{cid} expected cold->hot->direct_epilogue union switches"
                        )

                    # 2. ov_saw_regq_scan: 4x8-row SubTile=8 + poison vs Ref Tile=32 single-load
                    s_ref_top, s_ref_sum, s_ref_acc = sim_regq_scan(
                        fix, splits, sp, selected=selected, tile=32, sub_tile=32, use_guarded_poison=False,
                    )
                    s_new_top, s_new_sum, s_new_acc = sim_regq_scan(
                        fix, splits, sp, selected=selected, tile=32, sub_tile=8, use_guarded_poison=True,
                    )
                    self.assertEqual(max_ulp_diff(s_ref_top, s_new_top), 0, f"{cid} regq_scan top ULP drift")
                    self.assertEqual(max_ulp_diff(s_ref_sum, s_new_sum), 0, f"{cid} regq_scan sum ULP drift")
                    for hh in range(8):
                        self.assertEqual(
                            max_ulp_diff(s_ref_acc[hh], s_new_acc[hh]),
                            0,
                            f"{cid} regq_scan head {hh} ULP drift",
                        )

        # Contract coverage self-check: every required coordinate axis must be exercised
        self.assertEqual(
            covered_n,
            {0, 1, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 72, 80, 128, 135},
        )
        self.assertEqual(covered_splits, {1, 2, 4, 8})
        self.assertEqual(covered_selected, {False, True})
        self.assertEqual(covered_direct1, {False, True})
        self.assertEqual(covered_regimes, {"normal", "all_zero", "large_neg", "single_spike", "all_neg1_sel"})

    # -----------------------------------------------------------------------
    # R4: 0-ULP Bit-Exact Oracle for `ov_saw_skinny_merge_row<4, 2>`
    # -----------------------------------------------------------------------
    def test_r4_cct_merge_row_4_2_0ulp_union_war_guarded(self) -> None:
        for idx, (cid, splits, regime) in enumerate(CCT_MERGE_ROWS):
            rng = SplitMix32(30011 + idx * 131)
            records: List[Tuple[float, float, List[float]]] = []
            for s in range(splits):
                if regime == "all_zero":
                    records.append((NEG_INF, 0.0, [0.0] * 256))
                elif regime == "mixed_empty" and (s % 3 == 1):
                    records.append((NEG_INF, 0.0, [0.0] * 256))
                elif regime == "large_neg":
                    records.append((f32(-9000.0 - s * 10.0), f32(rng.next_f32(0.1, 2.0)), [rng.next_f32(-1.0, 1.0) for _ in range(256)]))
                elif regime == "single_spike" and s == splits - 1:
                    records.append((f32(50.0), f32(1.0), [rng.next_f32(-2.0, 2.0) for _ in range(256)]))
                else:
                    records.append((f32(rng.next_f32(-4.0, 4.0)), f32(rng.next_f32(0.05, 5.0)), [rng.next_f32(-1.0, 1.0) for _ in range(256)]))
            with self.subTest(case=cid, splits=splits, regime=regime):
                ref_out = sim_merge_row_4_2(records, use_union=False)
                new_out = sim_merge_row_4_2(records, use_union=True, with_war_barrier=True, adversarial_worker1_race=True)
                self.assertEqual(max_ulp_diff(ref_out, new_out), 0, f"{cid} merge_row<4,2> ULP drift!")
                if regime == "all_zero":
                    self.assertTrue(all(x == 0.0 for x in new_out))

    # -----------------------------------------------------------------------
    # Module 3: Constructive Adversarial Counterexamples
    # -----------------------------------------------------------------------
    def test_r4_adversarial_counterexamples_falsify_shortcuts(self) -> None:
        # CE-1: Shrinking hottail logical cold Tile 16 -> 8 breaks 0-ULP online softmax!
        fix_80 = build_qsa_fixture(seed=4242, n=80, regime="normal", selected=False)
        _, _, ref16, _ = sim_hottail_scan(fix_80, 1, 0, selected=False, direct_split1=True, tile=16, hot_tile=4, sub_tile=16)
        _, _, bad8, _ = sim_hottail_scan(fix_80, 1, 0, selected=False, direct_split1=True, tile=8, hot_tile=4, sub_tile=8)
        drift_ce1 = max(max_ulp_diff(ref16[h], bad8[h]) for h in range(8))
        self.assertGreater(drift_ce1, 0, "CE-1 failed: shrinking logical Tile 16->8 must cause observable ULP drift")

        # CE-2: Shrinking regq_scan logical Tile 32 -> 16 breaks 0-ULP online softmax!
        fix_64 = build_qsa_fixture(seed=7331, n=64, regime="normal", selected=False)
        _, _, ref32 = sim_regq_scan(fix_64, 1, 0, selected=False, tile=32, sub_tile=32)
        _, _, bad16 = sim_regq_scan(fix_64, 1, 0, selected=False, tile=16, sub_tile=16)
        drift_ce2 = max(max_ulp_diff(ref32[h], bad16[h]) for h in range(8))
        self.assertGreater(drift_ce2, 0, "CE-2 failed: shrinking regq_scan Tile 32->16 must cause ULP drift")

        # CE-3: Missing WAR barrier in merge_row<4,2> union triggers SmemWarHazardError under worker-1 race!
        rng = SplitMix32(9001)
        recs = [(f32(rng.next_f32(-2.0, 2.0)), f32(1.0), [rng.next_f32(-1.0, 1.0) for _ in range(256)]) for _ in range(8)]
        with self.assertRaises(SmemWarHazardError):
            sim_merge_row_4_2(recs, use_union=True, with_war_barrier=False, adversarial_worker1_race=True)

        # CE-4a: Dropping +8 offset in 2nd cold half corrupts output
        fix_72 = build_qsa_fixture(seed=5555, n=72, regime="normal", selected=False)
        _, _, ref72, _ = sim_hottail_scan(fix_72, 1, 0, direct_split1=True, tile=16, hot_tile=4, sub_tile=16)
        _, _, bad_off, _ = sim_hottail_scan(
            fix_72, 1, 0, direct_split1=True, tile=16, hot_tile=4, sub_tile=8, use_guarded_union=True, inject_bug="drop_plus8"
        )
        drift_ce4 = max(max_ulp_diff(ref72[h], bad_off[h]) for h in range(8))
        self.assertGreater(drift_ce4, 100, "CE-4a failed: dropping +8 offset must visibly corrupt output")

        # CE-4b: Omitting cold V-loop exit barrier triggers cold->hot union SmemWarHazardError!
        with self.assertRaises(SmemWarHazardError):
            sim_hottail_scan(
                fix_72, 1, 0, direct_split1=True, tile=16, hot_tile=4, sub_tile=8,
                use_guarded_union=True, inject_bug="omit_cold_exit_barrier",
            )

    # -----------------------------------------------------------------------
    # R5: Closed-Loop Meta-QA (2 Distinct Goldens 0-FP + 17/17 Mutations 0-FN)
    # -----------------------------------------------------------------------
    def test_r5_meta_qa_two_goldens_zero_false_positives(self) -> None:
        errs_a = _audit_all(GOLDEN_STYLE_A)
        self.assertEqual(errs_a, [], f"Golden_Style_A false positives: {errs_a}")

        errs_b = _audit_all(GOLDEN_STYLE_B)
        self.assertEqual(errs_b, [], f"Golden_Style_B false positives: {errs_b}")

    def test_r5_meta_qa_negative_mutations_100pct_killed(self) -> None:
        self.assertGreaterEqual(len(NEGATIVE_MUTATIONS), 12)
        for mid, base_key, old, new, expected_prefix in NEGATIVE_MUTATIONS:
            with self.subTest(mutation=mid, expected=expected_prefix):
                base_src = GOLDEN_STYLE_A if base_key == "A" else GOLDEN_STYLE_B
                self.assertIn(old, base_src, f"Mutation {mid} anchor not found in Golden_{base_key}")
                mutated = base_src.replace(old, new, 1)
                errs = _audit_all(mutated)
                self.assertTrue(
                    any(e.startswith(expected_prefix) for e in errs),
                    f"Mutation {mid} NOT caught with `{expected_prefix}`; got errs={errs}",
                )

    # -----------------------------------------------------------------------
    # Module 5: Live Repo Contract Audit (R1 + R2 + R3)
    # -----------------------------------------------------------------------
    def test_live_repo_r1_hottail_scan_smem_and_contract(self) -> None:
        src = TARGET_HIP.read_text(encoding="utf-8")
        errs, smem_map = audit_r1_hottail_scan(src)
        self.assertEqual(
            errs,
            [],
            f"Live Repo R1 violations ({len(errs)}):\n  SMEM map: {smem_map}\n  - " + "\n  - ".join(errs),
        )
        self.assertEqual(len(smem_map), 6)
        for k, v in smem_map.items():
            self.assertLessEqual(v, 2400, f"Live R1 [{k}] SMEM {v} B > 2,400 B")

    def test_live_repo_r2_regq_scan_smem_and_contract(self) -> None:
        src = TARGET_HIP.read_text(encoding="utf-8")
        errs, smem_b = audit_r2_regq_scan(src)
        self.assertEqual(
            errs,
            [],
            f"Live Repo R2 violations ({len(errs)}, static SMEM={smem_b} B):\n  - " + "\n  - ".join(errs),
        )
        self.assertLessEqual(smem_b, 2400)

    def test_live_repo_r3_merge_row_union_war_and_smem(self) -> None:
        src = TARGET_HIP.read_text(encoding="utf-8")
        errs, smem_b = audit_r3_merge_row(src)
        self.assertEqual(
            errs,
            [],
            f"Live Repo R3 violations ({len(errs)}, static SMEM={smem_b} B):\n  - " + "\n  - ".join(errs),
        )
        self.assertLessEqual(smem_b, 2100)


if __name__ == "__main__":
    # Print concise live SMEM telemetry before running unittest so CI/QA logs record exact bytes
    if TARGET_HIP.exists():
        _src = TARGET_HIP.read_text(encoding="utf-8")
        _e1, _m1 = audit_r1_hottail_scan(_src)
        _e2, _b2 = audit_r2_regq_scan(_src)
        _e3, _b3 = audit_r3_merge_row(_src)
        _diag = diagnose_merge_seqs_dual_instantiation(_src)
        print(f"[Wave M8-B1 Live SMEM] R1 hottail (6 combos): {_m1} (errs={len(_e1)})")
        print(f"[Wave M8-B1 Live SMEM] R2 regq_scan: {_b2} B (errs={len(_e2)})")
        print(f"[Wave M8-B1 Live SMEM] R3 merge_row<4,2>: {_b3} B (errs={len(_e3)})")
        if _diag.get("found") and _diag.get("exceeds_3072_cliff"):
            print(
                f"[Wave M8-B1 ADVISORY] ov_saw_skinny_merge_seqs inlines BOTH <4,2>({_diag['smem_p4_w2']}B) "
                f"and <1>({_diag['smem_p1_w1']}B) -> stacked {_diag['stacked_static_smem']}B "
                f"(+~528B meta = ~{_diag['est_elf_smem_with_528b_meta']}B > 3,072B cliff!)"
            )
    unittest.main()
