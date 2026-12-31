#!/usr/bin/env python3
"""Wave M3 Slice 1 (M3-SMEM-3KB) Adversarial Contract & 0-ULP Numerical Test Suite.

Enforces the MTT S80 (mp_21, MUSA 4.3.0) 3 KiB SMEM 4-Cluster Concurrency Cliff,
Static Global-Atomic 3.65x Degrade Law (0 global atomics), and 0-LMEM Iron Law
across all 8 Wave M3 SMEM-compression decode kernels:

  O-09c (imma_u4_experts.hip):
    1. imma_u4_moe_decode_gu_sk2_256_kernel                (3428 B -> <= 2080 B, cliff <= 3072 B)
  O-09e (imma_u4_experts.hip):
    2. imma_u4_c64_fw512_sk2_inline_f32_4096_r1_kernel     (4608 B -> <= 2176 B, 2-pass)
    3. imma_u4_c64_fw512_sk2_inline_mulsig_4096_r1_kernel  (4608 B -> <= 2176 B, 2-pass)
    4. imma_u4_c64_fw512_sk2_inline_f32_4096_r2_kernel     (8832 B -> <= 4352 B, 2-pass)
    5. imma_u4_c64_fw512_sk2_inline_mulsig_4096_r2_kernel  (8832 B -> <= 4352 B, 2-pass)
    6. imma_u4_c64_fw512_sk2_inline_f32_4096_r4_kernel     (17536 B -> <= 4352 B, 4-pass, LB(512,2))
    7. imma_u4_c64_fw512_sk2_inline_mulsig_4096_r4_kernel  (17536 B -> <= 4352 B, 4-pass, LB(512,2))
  O-09f (imma_repack.hip):
    8. imma_gr_fused_moe_combine_norm_down_10x4x512_kernel (3332 B -> <= 2368 B, cliff <= 3072 B)

Self-contained (Python stdlib only). Runs:
  1. Constrained Combinatorial Testing (CCT) + 0-ULP float32 bit-exact numerical oracle
     + explicit warp-skew race & per-pass-rescaling counterexample proofs
  2. Meta-QA: 2 distinct valid Golden styles (0 false positives) + 20 single-fault mutants
     (100% detection by exact rule code)
  3. Live-repo audit of all 8 kernels with exact recursive C++ SMEM byte breakdown
"""

from __future__ import annotations

import ast
import math
import operator
import re
import struct
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[3]
U4_HIP = ROOT / "features" / "grouped-moe" / "src" / "imma_u4_experts.hip"
REPACK_HIP = ROOT / "features" / "grouped-moe" / "src" / "imma_repack.hip"


# ============================================================================
# Section 1: C++ Lexer, Recursive Static SMEM Calculator & Alias/Barrier Audit
# ============================================================================

PRIMITIVE_TYPES: Dict[str, Tuple[int, int]] = {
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
    "__nv_bfloat16": (2, 2),
    "int": (4, 4),
    "signed": (4, 4),
    "signed int": (4, 4),
    "unsigned": (4, 4),
    "unsigned int": (4, 4),
    "int32_t": (4, 4),
    "uint32_t": (4, 4),
    "float": (4, 4),
    "half2": (4, 4),
    "__half2": (4, 4),
    "long": (8, 8),
    "unsigned long": (8, 8),
    "long long": (8, 8),
    "unsigned long long": (8, 8),
    "int64_t": (8, 8),
    "uint64_t": (8, 8),
    "size_t": (8, 8),
    "double": (8, 8),
    "int2": (8, 8),
    "uint2": (8, 8),
    "float2": (8, 8),
    "int4": (16, 16),
    "uint4": (16, 16),
    "float4": (16, 16),
    "ulonglong2": (16, 16),
}

ATOMIC_RE = re.compile(
    r"\b(?:atomic(?:Add|Sub|Exch|Min|Max|Inc|Dec|CAS|And|Or|Xor)"
    r"|__atomic_[A-Za-z0-9_]+|atomic_ref)\b"
)

LOCAL_ARRAY_TYPE_PREFIX = (
    r"(?:const\s+|volatile\s+)*"
    r"(?:unsigned\s+long\s+long|long\s+long|unsigned\s+int|unsigned\s+short|"
    r"unsigned\s+char|signed\s+int|unsigned|signed|"
    r"uint8_t|int8_t|uint16_t|int16_t|uint32_t|int32_t|uint64_t|int64_t|"
    r"float|double|int|short|char|bool|half|__half|half2|__half2|"
    r"uint2|uint4|int2|int4|float2|float4|size_t)"
)


def align_up(value: int, align: int) -> int:
    if align <= 1:
        return value
    return ((value + align - 1) // align) * align


def strip_cpp_comments_and_strings(src: str) -> str:
    """Strip C/C++ comments and string/char literals while preserving line structure."""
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
            out.append(" ")
        elif ch == "/" and nxt == "*":
            i += 2
            while i + 1 < n and not (src[i] == "*" and src[i + 1] == "/"):
                if src[i] == "\n":
                    out.append("\n")
                i += 1
            i += 2
            out.append(" ")
        elif ch in ('"', "'"):
            quote = ch
            out.append(" ")
            i += 1
            while i < n:
                if src[i] == "\\" and i + 1 < n:
                    i += 2
                    continue
                if src[i] == quote:
                    i += 1
                    break
                if src[i] == "\n":
                    out.append("\n")
                i += 1
        else:
            out.append(ch)
            i += 1
    return "".join(out)


def find_matching_brace(s: str, open_idx: int) -> int:
    depth = 0
    for i in range(open_idx, len(s)):
        c = s[i]
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                return i
    return -1


def eval_int_expr(expr: str, consts: Dict[str, int]) -> int:
    """Safely evaluate integer constant expressions used in C++ array bounds."""
    cleaned = expr.strip()
    cleaned = re.sub(r"\b(\d+)[uUlL]+\b", r"\1", cleaned)
    cleaned = re.sub(r"\b(0x[0-9a-fA-F]+)[uUlL]+\b", r"\1", cleaned)
    cleaned = cleaned.replace("/", "//")
    node = ast.parse(cleaned, mode="eval").body
    ops = {
        ast.Add: operator.add,
        ast.Sub: operator.sub,
        ast.Mult: operator.mul,
        ast.FloorDiv: operator.floordiv,
        ast.Mod: operator.mod,
        ast.LShift: operator.lshift,
        ast.RShift: operator.rshift,
        ast.BitOr: operator.or_,
        ast.BitAnd: operator.and_,
        ast.BitXor: operator.xor,
    }

    def _eval(nd: ast.AST) -> int:
        if isinstance(nd, ast.Constant) and isinstance(nd.value, int):
            return int(nd.value)
        if isinstance(nd, ast.Name):
            if nd.id in consts:
                return consts[nd.id]
            raise ValueError(f"Unknown constexpr identifier in SMEM bound: {nd.id}")
        if isinstance(nd, ast.UnaryOp):
            v = _eval(nd.operand)
            if isinstance(nd.op, ast.UAdd):
                return +v
            if isinstance(nd.op, ast.USub):
                return -v
        if isinstance(nd, ast.BinOp) and type(nd.op) in ops:
            return int(ops[type(nd.op)](_eval(nd.left), _eval(nd.right)))
        raise ValueError(f"Unsupported constant expression in SMEM bound: {expr!r}")

    return _eval(node)


def extract_constexpr_ints(text: str) -> Dict[str, int]:
    consts: Dict[str, int] = {}
    for m in re.finditer(
        r"\b(?:static\s+)?constexpr\s+(?:int|unsigned(?:\s+int)?|size_t|uint32_t|int32_t)\s+"
        r"([A-Za-z_]\w*)\s*=\s*([^;]+);",
        text,
    ):
        try:
            consts[m.group(1)] = eval_int_expr(m.group(2), consts)
        except Exception:
            pass
    return consts


@dataclass
class KernelExtract:
    name: str
    header: str
    body: str
    start_pos: int
    end_pos: int
    launch_bounds: Optional[Tuple[int, int]]
    in_musa_guard: bool


def is_pos_under_musa_guard(clean_src: str, pos: int) -> bool:
    """Track #if/#ifdef/#ifndef/#elif/#else/#endif stack up to pos."""
    stack: List[Tuple[bool, bool]] = []  # (is_musa_positive, active_is_musa)
    for m in re.finditer(r"^[ \t]*#[ \t]*(if|ifdef|ifndef|elif|else|endif)\b([^\n]*)", clean_src[:pos], re.M):
        kind = m.group(1)
        cond = m.group(2)
        if kind == "ifdef":
            is_m = bool(re.search(r"\b__MUSA_BUILD__\b", cond))
            stack.append((is_m, is_m))
        elif kind == "ifndef":
            is_m = bool(re.search(r"\b__MUSA_BUILD__\b", cond))
            stack.append((is_m, False))
        elif kind == "if":
            has_m = bool(re.search(r"\b__MUSA_BUILD__\b", cond))
            neg_m = bool(re.search(r"!\s*defined\s*\(\s*__MUSA_BUILD__\s*\)", cond))
            pos_m = has_m and not neg_m
            stack.append((has_m, pos_m))
        elif kind == "elif":
            if stack:
                has_m = bool(re.search(r"\b__MUSA_BUILD__\b", cond))
                neg_m = bool(re.search(r"!\s*defined\s*\(\s*__MUSA_BUILD__\s*\)", cond))
                stack[-1] = (has_m, has_m and not neg_m)
        elif kind == "else":
            if stack:
                was_m, was_pos = stack[-1]
                stack[-1] = (was_m, was_m and not was_pos)
        elif kind == "endif":
            if stack:
                stack.pop()
    return any(active_musa for _, active_musa in stack)


def extract_kernel(raw_src: str, kernel_name: str) -> Optional[KernelExtract]:
    clean = strip_cpp_comments_and_strings(raw_src)
    # Match function definition (not forward decl or call): must be preceded by __global__
    pat = re.compile(
        r"__global__\s+void\b[^{;]*?\b" + re.escape(kernel_name) + r"\s*\(",
        re.S,
    )
    m = pat.search(clean)
    if not m:
        return None
    # Walk from '(' to matching ')', then expect '{'
    paren_open = clean.find("(", m.end() - 1)
    depth = 0
    idx = paren_open
    while idx < len(clean):
        if clean[idx] == "(":
            depth += 1
        elif clean[idx] == ")":
            depth -= 1
            if depth == 0:
                break
        idx += 1
    brace_open = clean.find("{", idx)
    if brace_open < 0:
        return None
    brace_close = find_matching_brace(clean, brace_open)
    if brace_close < 0:
        return None
    header = clean[m.start():brace_open]
    body = clean[brace_open + 1:brace_close]
    lb_m = re.search(r"__launch_bounds__\s*\(\s*(\d+)\s*,\s*(\d+)\s*\)", header)
    lb = (int(lb_m.group(1)), int(lb_m.group(2))) if lb_m else None
    return KernelExtract(
        name=kernel_name,
        header=header,
        body=body,
        start_pos=m.start(),
        end_pos=brace_close + 1,
        launch_bounds=lb,
        in_musa_guard=is_pos_under_musa_guard(clean, m.start()),
    )


@dataclass
class SmemRegion:
    gid: int
    path: str
    leaf: str
    offset: int
    size: int
    align: int
    elem_count: int = 1
    elem_size: int = 0
    decl_pos: int = 0


@dataclass
class SmemAnalysis:
    total_bytes: int
    top_decls: List[Tuple[str, int, int]]  # (name, bytes, decl_pos)
    regions: Dict[str, SmemRegion]         # full path -> region
    by_leaf: Dict[str, List[SmemRegion]]   # leaf identifier -> regions
    local_aliases: Dict[str, SmemRegion]   # local ptr/ref alias -> target region
    parse_errors: List[str] = field(default_factory=list)

    def resolve(self, expr: str) -> Optional[SmemRegion]:
        e = expr.strip()
        # Strip leading &, *, casts, parens
        e = re.sub(r"^\(\s*[^)]+\s*\)\s*", "", e)
        e = re.sub(r"^[&*]+\s*", "", e)
        # Drop trailing array index or arithmetic offset like sx + 512
        e = re.split(r"[\[\+\-\s]", e, maxsplit=1)[0].strip()
        if not e:
            return None
        if e in self.regions:
            return self.regions[e]
        if e in self.local_aliases:
            return self.local_aliases[e]
        # Suffix match for paths like sm.sx or u.sp.g
        for p, reg in self.regions.items():
            if p.endswith("." + e) or p == e:
                return reg
        if e in self.by_leaf and len(self.by_leaf[e]) == 1:
            return self.by_leaf[e][0]
        return None

    def overlaps(self, a: Optional[SmemRegion], b: Optional[SmemRegion]) -> bool:
        if a is None or b is None:
            return False
        if a.gid != b.gid:
            return False
        return max(a.offset, b.offset) < min(a.offset + a.size, b.offset + b.size)


def _split_top_level_decls(block: str) -> List[str]:
    """Split semicolon-terminated C++ declarations at brace depth 0."""
    out: List[str] = []
    depth = 0
    start = 0
    i = 0
    while i < len(block):
        c = block[i]
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
        elif c == ";" and depth == 0:
            stmt = block[start:i].strip()
            if stmt:
                out.append(stmt)
            start = i + 1
        i += 1
    return out


def _split_top_level_commas(text: str) -> List[str]:
    out: List[str] = []
    bdepth = 0
    pdepth = 0
    start = 0
    for i, c in enumerate(text):
        if c == "[":
            bdepth += 1
        elif c == "]":
            bdepth -= 1
        elif c == "(":
            pdepth += 1
        elif c == ")":
            pdepth -= 1
        elif c == "," and bdepth == 0 and pdepth == 0:
            out.append(text[start:i].strip())
            start = i + 1
    tail = text[start:].strip()
    if tail:
        out.append(tail)
    return out


def _extract_alignas(text: str, consts: Dict[str, int]) -> Tuple[int, str]:
    align_req = 1

    def _repl(m: re.Match) -> str:
        nonlocal align_req
        arg = m.group(1).strip()
        if arg in PRIMITIVE_TYPES:
            align_req = max(align_req, PRIMITIVE_TYPES[arg][1])
        else:
            align_req = max(align_req, eval_int_expr(arg, consts))
        return " "

    cleaned = re.sub(r"\balignas\s*\(([^)]+)\)", _repl, text)
    return align_req, cleaned


def _parse_type_layout(
    decl: str,
    user_types: Dict[str, Tuple[int, int, List[Tuple[str, str, int, int, int, int]]]],
    consts: Dict[str, int],
) -> Tuple[int, int, List[Tuple[str, str, int, int, int, int, int]]]:
    """Parse a C++ field/variable declaration into:
    (total_size, max_align, list of (rel_path, leaf, rel_offset, size, align, elem_count, elem_size)).
    Supports nested anonymous/named struct & union, alignas, multi-dim arrays, comma declarators.
    """
    s = decl.strip()
    s = re.sub(r"\b(?:volatile|const|mutable)\b", " ", s).strip()
    forced_align, s = _extract_alignas(s, consts)
    s = s.strip()

    # Check if aggregate definition: (struct|union) [Tag] { ... } [declarators]
    agg_m = re.match(r"^(struct|union)\s*(?:([A-Za-z_]\w*)\s*)?\{", s)
    if agg_m:
        kind = agg_m.group(1)
        brace_open = s.find("{", agg_m.start())
        brace_close = find_matching_brace(s, brace_open)
        if brace_close < 0:
            raise ValueError(f"Unmatched brace in aggregate: {decl!r}")
        inner_src = s[brace_open + 1:brace_close]
        tail = s[brace_close + 1:].strip()

        cur_off = 0
        agg_size = 0
        agg_align = max(1, forced_align)
        inner_fields: List[Tuple[str, str, int, int, int, int, int]] = []
        for sub_stmt in _split_top_level_decls(inner_src):
            sub_sz, sub_al, sub_members = _parse_type_layout(sub_stmt, user_types, consts)
            agg_align = max(agg_align, sub_al)
            if kind == "struct":
                base_off = align_up(cur_off, sub_al)
                for rpath, leaf, roff, msz, mal, ec, esz in sub_members:
                    inner_fields.append((rpath, leaf, base_off + roff, msz, mal, ec, esz))
                cur_off = base_off + sub_sz
                agg_size = cur_off
            else:  # union
                for rpath, leaf, roff, msz, mal, ec, esz in sub_members:
                    inner_fields.append((rpath, leaf, roff, msz, mal, ec, esz))
                agg_size = max(agg_size, sub_sz)
        agg_size = align_up(agg_size, agg_align)

        if not tail:
            # Anonymous member struct/union inside parent aggregate
            return agg_size, agg_align, inner_fields

        # One or more named declarators after '}' (e.g. `} rt;` or `} sp[2];`)
        all_members: List[Tuple[str, str, int, int, int, int, int]] = []
        off = 0
        for dpart in _split_top_level_commas(tail):
            dm = re.match(r"^([A-Za-z_]\w*)(.*)$", dpart.strip())
            if not dm:
                raise ValueError(f"Bad aggregate declarator: {dpart!r}")
            vname = dm.group(1)
            dims_str = dm.group(2).strip()
            count = 1
            for arr_m in re.finditer(r"\[([^\]]+)\]", dims_str):
                count *= eval_int_expr(arr_m.group(1), consts)
            tot = agg_size * count
            off = align_up(off, agg_align)
            all_members.append((vname, vname, off, tot, agg_align, count, agg_size))
            for rpath, leaf, roff, msz, mal, ec, esz in inner_fields:
                full = f"{vname}.{rpath}" if rpath else vname
                all_members.append((full, leaf, off + roff, msz, mal, ec, esz))
            off += tot
        return align_up(off, agg_align), agg_align, all_members

    # Non-inline-aggregate declaration: TypeName declarator1, declarator2...
    # Strip optional leading `struct ` / `union ` tag keyword
    s_notag = re.sub(r"^(?:struct|union)\s+", "", s).strip()

    # Find longest matching primitive or user type prefix
    base_type: Optional[str] = None
    rest = ""
    candidates = sorted(list(PRIMITIVE_TYPES.keys()) + list(user_types.keys()), key=len, reverse=True)
    for tname in candidates:
        tm = re.match(r"^" + re.escape(tname) + r"\b(.*)$", s_notag, re.S)
        if tm:
            base_type = tname
            rest = tm.group(1).strip()
            break
    if base_type is None:
        raise ValueError(f"Unrecognized __shared__ type in declaration: {decl!r}")

    if base_type in PRIMITIVE_TYPES:
        tsz, tal = PRIMITIVE_TYPES[base_type]
        sub_proto: List[Tuple[str, str, int, int, int, int]] = []
    else:
        tsz, tal, sub_proto = user_types[base_type]
    tal = max(tal, forced_align)

    members: List[Tuple[str, str, int, int, int, int, int]] = []
    off = 0
    for dpart in _split_top_level_commas(rest):
        # Drop any initializer `= ...`
        dpart_noinit = dpart.split("=", 1)[0].strip()
        # Pointer? (unlikely in __shared__, 8 bytes)
        is_ptr = dpart_noinit.startswith("*")
        dpart_noinit = dpart_noinit.lstrip("* ").strip()
        dm = re.match(r"^([A-Za-z_]\w*)(.*)$", dpart_noinit)
        if not dm:
            raise ValueError(f"Bad declarator in __shared__ decl: {dpart!r}")
        vname = dm.group(1)
        dims_str = dm.group(2).strip()
        count = 1
        for arr_m in re.finditer(r"\[([^\]]+)\]", dims_str):
            count *= eval_int_expr(arr_m.group(1), consts)
        esz = 8 if is_ptr else tsz
        eal = 8 if is_ptr else tal
        tot = esz * count
        off = align_up(off, eal)
        members.append((vname, vname, off, tot, eal, count, esz))
        if not is_ptr and sub_proto:
            for rpath, leaf, roff, msz, mal, ec in sub_proto:
                members.append((f"{vname}.{rpath}", leaf, off + roff, msz, mal, ec, msz // max(1, ec)))
        off += tot
    return align_up(off, tal), tal, members


def _collect_user_types(body: str, consts: Dict[str, int]) -> Dict[str, Tuple[int, int, List[Tuple[str, str, int, int, int, int]]]]:
    """Collect named `struct Foo { ... };` and `union Bar { ... };` definitions inside body."""
    user_types: Dict[str, Tuple[int, int, List[Tuple[str, str, int, int, int, int]]]] = {}
    i = 0
    n = len(body)
    pat = re.compile(r"\b(struct|union)\s+([A-Za-z_]\w*)\s*\{")
    while i < n:
        m = pat.search(body, i)
        if not m:
            break
        # Skip if immediately preceded by __shared__ (that's handled as a __shared__ decl itself)
        prefix = body[max(0, m.start() - 32):m.start()]
        if "__shared__" in prefix.splitlines()[-1]:
            i = m.end()
            continue
        brace_open = m.end() - 1
        brace_close = find_matching_brace(body, brace_open)
        if brace_close < 0:
            break
        semi = body.find(";", brace_close)
        if semi < 0:
            break
        tag = m.group(2)
        decl_text = body[m.start():brace_close + 1]
        try:
            sz, al, members = _parse_type_layout(decl_text, user_types, consts)
            user_types[tag] = (
                sz,
                al,
                [(rp, lf, ro, ms, ma, ec) for rp, lf, ro, ms, ma, ec, _ in members],
            )
        except Exception:
            pass
        i = semi + 1
    return user_types


def analyze_shared_memory(body: str) -> SmemAnalysis:
    """Recursively compute true static SMEM bytes (with union/struct layout) and alias map."""
    consts = extract_constexpr_ints(body)
    user_types = _collect_user_types(body, consts)

    regions: Dict[str, SmemRegion] = {}
    by_leaf: Dict[str, List[SmemRegion]] = {}
    top_decls: List[Tuple[str, int, int]] = []
    parse_errors: List[str] = []

    total_bytes = 0
    gid_counter = 0

    pos = 0
    while True:
        m = re.search(r"\b__shared__\b", body[pos:])
        if not m:
            break
        decl_start = pos + m.start()
        # Capture optional alignas immediately before __shared__ on the same statement
        pre_slice = body[max(0, decl_start - 40):decl_start]
        pre_align_m = re.search(r"(alignas\s*\([^)]+\)\s*)$", pre_slice)
        pre_align = pre_align_m.group(1) if pre_align_m else ""

        # Advance to terminating semicolon at brace depth 0
        i = pos + m.end()
        depth = 0
        while i < len(body):
            c = body[i]
            if c == "{":
                depth += 1
            elif c == "}":
                depth -= 1
            elif c == ";" and depth == 0:
                break
            i += 1
        if i >= len(body):
            parse_errors.append(f"Unterminated __shared__ declaration near offset {decl_start}")
            break
        decl_text = (pre_align + " " + body[pos + m.end():i]).strip()
        pos = i + 1

        try:
            # Handle multi-variable top-level declarations (e.g. `__shared__ unsigned int sp0[64], sp1[64];`)
            # Each top-level declarator gets its own independent gid unless inside a single struct/union!
            agg_check = re.match(r"^(?:alignas\s*\([^)]+\)\s*)*(?:struct|union)\s*(?:[A-Za-z_]\w*\s*)?\{", decl_text)
            if agg_check:
                sz, al, members = _parse_type_layout(decl_text, user_types, consts)
                gid = gid_counter
                gid_counter += 1
                total_bytes += sz
                top_name = members[0][0] if members else f"<anon_{gid}>"
                top_decls.append((top_name, sz, decl_start))
                for rpath, leaf, roff, msz, mal, ec, esz in members:
                    reg = SmemRegion(gid=gid, path=rpath, leaf=leaf, offset=roff, size=msz, align=mal,
                                     elem_count=ec, elem_size=esz, decl_pos=decl_start)
                    regions[rpath] = reg
                    by_leaf.setdefault(leaf, []).append(reg)
            else:
                sz, al, members = _parse_type_layout(decl_text, user_types, consts)
                # Separate top-level declarators (those without '.') get separate gids
                # while child fields of a typed struct/union inherit their parent's gid.
                top_gid_map: Dict[str, int] = {}
                top_off_map: Dict[str, int] = {}
                for rpath, leaf, roff, msz, mal, ec, esz in members:
                    root_var = rpath.split(".", 1)[0]
                    if root_var not in top_gid_map:
                        gid = gid_counter
                        gid_counter += 1
                        top_gid_map[root_var] = gid
                        top_off_map[root_var] = roff
                        total_bytes += msz
                        top_decls.append((root_var, msz, decl_start))
                    gid = top_gid_map[root_var]
                    rel_off = roff - top_off_map[root_var]
                    reg = SmemRegion(gid=gid, path=rpath, leaf=leaf, offset=rel_off, size=msz, align=mal,
                                     elem_count=ec, elem_size=esz, decl_pos=decl_start)
                    regions[rpath] = reg
                    by_leaf.setdefault(leaf, []).append(reg)
        except Exception as exc:
            parse_errors.append(f"Failed to parse __shared__ `{decl_text}`: {exc}")

    # Track lightweight local pointer/reference aliases, e.g. `uint32_t* sx = sm.sx;` or `auto* sp = sm.sp;`
    local_aliases: Dict[str, SmemRegion] = {}
    alias_pat = re.compile(
        r"\b(?:const\s+)?(?:auto|uint32_t|int32_t|uint64_t|unsigned\s+int|unsigned|int|float|uint2|uint4)\s*[*&]\s*"
        r"([A-Za-z_]\w*)\s*=\s*([A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*)\s*;"
    )
    for am in alias_pat.finditer(body):
        lvar, target = am.group(1), am.group(2)
        reg = regions.get(target)
        if reg is None and target in local_aliases:
            reg = local_aliases[target]
        if reg is not None:
            local_aliases[lvar] = reg

    return SmemAnalysis(
        total_bytes=total_bytes,
        top_decls=top_decls,
        regions=regions,
        by_leaf=by_leaf,
        local_aliases=local_aliases,
        parse_errors=parse_errors,
    )


def find_local_stack_arrays(body: str) -> List[str]:
    """Detect non-__shared__ local C arrays inside a kernel body (0-LMEM Iron Law)."""
    # Remove all __shared__ declarations and struct/union type defs first
    masked = list(body)

    def _mask_span(a: int, b: int) -> None:
        for k in range(a, b):
            if masked[k] != "\n":
                masked[k] = " "

    pos = 0
    while True:
        m = re.search(r"\b__shared__\b", body[pos:])
        if not m:
            break
        start = pos + m.start()
        i = pos + m.end()
        depth = 0
        while i < len(body):
            if body[i] == "{":
                depth += 1
            elif body[i] == "}":
                depth -= 1
            elif body[i] == ";" and depth == 0:
                break
            i += 1
        _mask_span(start, min(len(body), i + 1))
        pos = i + 1

    # Mask named struct/union definitions `struct Foo { ... };`
    for m in re.finditer(r"\b(?:struct|union)\s+[A-Za-z_]\w*\s*\{", body):
        bclose = find_matching_brace(body, m.end() - 1)
        if bclose >= 0:
            semi = body.find(";", bclose)
            _mask_span(m.start(), (semi + 1) if semi >= 0 else (bclose + 1))

    clean = "".join(masked)
    pat = re.compile(
        r"(?:^|[;{}])\s*" + LOCAL_ARRAY_TYPE_PREFIX + r"\s+([A-Za-z_]\w*)\s*\[\s*([^\]]+)\s*\]\s*(?:=|;)",
        re.M,
    )
    hits: List[str] = []
    for m in pat.finditer(clean):
        hits.append(f"{m.group(1)}[{m.group(2).strip()}]")
    return hits


def has_convergent_syncthreads(segment: str, *, allow_pass_gt0: bool = True) -> bool:
    """Return True if segment contains a __syncthreads() not gated by a thread-divergent condition.

    When allow_pass_gt0=False (e.g. protecting pass==0 first write after a pre-loop reduction),
    rejects `if (pass > 0) __syncthreads();` because it is skipped on pass == 0!
    """
    for m in re.finditer(r"\b__syncthreads\s*\(\s*\)", segment):
        pre = segment[max(0, m.start() - 80):m.start()]
        last_stmt = re.split(r"[;{}]", pre)[-1]
        if re.search(r"\bif\s*\([^)]*\b(?:tid|threadIdx|lane|k4|half|k_sub|head|l128|l256)\b", last_stmt):
            continue
        if not allow_pass_gt0 and re.search(r"\bif\s*\([^)]*\bpass\s*>\s*0\b", last_stmt):
            continue
        return True
    return False


def find_kloop_dp_positions(body: str) -> List[Tuple[int, int]]:
    """Find (start, end) positions of actual K-loop __dp4a execution sites.

    If __dp4a is defined inside a local helper lambda `auto dp_row = [&](...) { ... __dp4a ... };`,
    returns the call sites of that helper lambda instead of its definition site!
    """
    lambda_spans: List[Tuple[int, int, str]] = []
    for lm in re.finditer(r"\bauto\s+([A-Za-z_]\w*)\s*=\s*\[[^\]]*\]\s*\(", body):
        p0 = lm.end() - 1
        depth = 0
        i = p0
        while i < len(body):
            if body[i] == "(":
                depth += 1
            elif body[i] == ")":
                depth -= 1
                if depth == 0:
                    break
            i += 1
        bopen = body.find("{", i)
        if bopen < 0:
            continue
        bclose = find_matching_brace(body, bopen)
        if bclose < 0:
            continue
        if "__dp4a" in body[bopen:bclose]:
            lambda_spans.append((lm.start(), bclose + 1, lm.group(1)))

    positions: List[Tuple[int, int]] = []
    for dm in re.finditer(r"\b__dp4a\s*\(", body):
        if any(s <= dm.start() < e for s, e, _ in lambda_spans):
            continue
        positions.append((dm.start(), dm.end()))

    for ls, le, lname in lambda_spans:
        for cm in re.finditer(r"\b" + re.escape(lname) + r"\s*\(", body):
            if ls <= cm.start() < le:
                continue
            positions.append((cm.start(), cm.end()))

    positions.sort()
    return positions


def find_call_positions(body: str, fn_name: str) -> List[Tuple[int, int, str]]:
    """Return list of (start, end, args_text) for calls to fn_name(...)."""
    res: List[Tuple[int, int, str]] = []
    for m in re.finditer(r"\b" + re.escape(fn_name) + r"\s*\(", body):
        p0 = m.end() - 1
        depth = 0
        i = p0
        while i < len(body):
            if body[i] == "(":
                depth += 1
            elif body[i] == ")":
                depth -= 1
                if depth == 0:
                    res.append((m.start(), i + 1, body[p0 + 1:i]))
                    break
            i += 1
    return res


def split_call_args(args: str) -> List[str]:
    out: List[str] = []
    depth = 0
    start = 0
    for i, c in enumerate(args):
        if c in "([{":
            depth += 1
        elif c in ")]}":
            depth -= 1
        elif c == "," and depth == 0:
            out.append(args[start:i].strip())
            start = i + 1
    tail = args[start:].strip()
    if tail:
        out.append(tail)
    return out


def find_enclosing_for_loop(body: str, target_pos: int) -> Optional[Tuple[int, int, str]]:
    """Return (loop_start, loop_end, header) of the innermost `for (...) { ... }` enclosing target_pos."""
    best: Optional[Tuple[int, int, str]] = None
    for m in re.finditer(r"\bfor\s*\(", body):
        if m.start() > target_pos:
            break
        p0 = m.end() - 1
        depth = 0
        i = p0
        while i < len(body):
            if body[i] == "(":
                depth += 1
            elif body[i] == ")":
                depth -= 1
                if depth == 0:
                    break
            i += 1
        bopen = body.find("{", i)
        if bopen < 0:
            continue
        bclose = find_matching_brace(body, bopen)
        if bclose < 0:
            continue
        if bopen < target_pos < bclose:
            cand = (m.start(), bclose + 1, body[p0 + 1:i])
            if best is None or (cand[1] - cand[0]) < (best[1] - best[0]):
                best = cand
    return best


def find_all_enclosing_for_loops(body: str, target_pos: int) -> List[Tuple[int, int, str]]:
    """Return all enclosing `for (...) { ... }` loops from outermost to innermost."""
    loops: List[Tuple[int, int, str]] = []
    for m in re.finditer(r"\bfor\s*\(", body):
        if m.start() > target_pos:
            break
        p0 = m.end() - 1
        depth = 0
        i = p0
        while i < len(body):
            if body[i] == "(":
                depth += 1
            elif body[i] == ")":
                depth -= 1
                if depth == 0:
                    break
            i += 1
        bopen = body.find("{", i)
        if bopen < 0:
            continue
        bclose = find_matching_brace(body, bopen)
        if bclose < 0:
            continue
        if bopen < target_pos < bclose:
            loops.append((m.start(), bclose + 1, body[p0 + 1:i]))
    loops.sort(key=lambda x: x[1] - x[0], reverse=True)
    return loops


@dataclass
class KernelSpec:
    name: str
    file_key: str               # "u4" or "repack"
    wave_tag: str               # "O-09c", "O-09e", "O-09f"
    smem_cliff: int             # hard cap (3072 or 4352)
    smem_target: int            # strict target budget
    expected_lb: Tuple[int, int]
    kind: str                   # "gu_sk2", "f32_r1", "mulsig_r1", "f32_r2", "mulsig_r2", "f32_r4", "mulsig_r4", "gr_10x4x512"
    passes: int = 1
    max_sx_words: int = 512
    rows_r: int = 1


KERNEL_SPECS: List[KernelSpec] = [
    KernelSpec(
        name="imma_u4_moe_decode_gu_sk2_256_kernel",
        file_key="u4",
        wave_tag="O-09c",
        smem_cliff=3072,
        smem_target=2080,
        expected_lb=(256, 4),
        kind="gu_sk2",
        passes=1,
        max_sx_words=512,
        rows_r=1,
    ),
    KernelSpec(
        name="imma_u4_c64_fw512_sk2_inline_f32_4096_r1_kernel",
        file_key="u4",
        wave_tag="O-09e",
        smem_cliff=3072,
        smem_target=2176,
        expected_lb=(512, 2),
        kind="f32_r1",
        passes=2,
        max_sx_words=512,
        rows_r=1,
    ),
    KernelSpec(
        name="imma_u4_c64_fw512_sk2_inline_mulsig_4096_r1_kernel",
        file_key="u4",
        wave_tag="O-09e",
        smem_cliff=3072,
        smem_target=2176,
        expected_lb=(512, 2),
        kind="mulsig_r1",
        passes=2,
        max_sx_words=512,
        rows_r=1,
    ),
    KernelSpec(
        name="imma_u4_c64_fw512_sk2_inline_f32_4096_r2_kernel",
        file_key="u4",
        wave_tag="O-09e",
        smem_cliff=4352,
        smem_target=4352,
        expected_lb=(512, 2),
        kind="f32_r2",
        passes=2,
        max_sx_words=1024,
        rows_r=2,
    ),
    KernelSpec(
        name="imma_u4_c64_fw512_sk2_inline_mulsig_4096_r2_kernel",
        file_key="u4",
        wave_tag="O-09e",
        smem_cliff=4352,
        smem_target=4352,
        expected_lb=(512, 2),
        kind="mulsig_r2",
        passes=2,
        max_sx_words=1024,
        rows_r=2,
    ),
    KernelSpec(
        name="imma_u4_c64_fw512_sk2_inline_f32_4096_r4_kernel",
        file_key="u4",
        wave_tag="O-09e",
        smem_cliff=4352,
        smem_target=4352,
        expected_lb=(512, 2),
        kind="f32_r4",
        passes=4,
        max_sx_words=1024,
        rows_r=4,
    ),
    KernelSpec(
        name="imma_u4_c64_fw512_sk2_inline_mulsig_4096_r4_kernel",
        file_key="u4",
        wave_tag="O-09e",
        smem_cliff=4352,
        smem_target=4352,
        expected_lb=(512, 2),
        kind="mulsig_r4",
        passes=4,
        max_sx_words=1024,
        rows_r=4,
    ),
    KernelSpec(
        name="imma_gr_fused_moe_combine_norm_down_10x4x512_kernel",
        file_key="repack",
        wave_tag="O-09f",
        smem_cliff=3072,
        smem_target=2368,
        expected_lb=(512, 2),
        kind="gr_10x4x512",
        passes=1,
        max_sx_words=512,
        rows_r=1,
    ),
]


def _find_sx_region(smem: SmemAnalysis) -> Optional[SmemRegion]:
    """Identify the primary quantized-X shared buffer (uint32_t array of 256..4096 words)."""
    for cand in ("sx", "x_buf", "qx"):
        r = smem.resolve(cand)
        if r is not None and r.size >= 1024:
            return r
    # Fallback: largest uint32_t array (elem_size == 4) >= 1024 B
    u32_arrs = [r for r in smem.regions.values() if r.elem_size == 4 and r.size >= 1024 and r.elem_count >= 256]
    if u32_arrs:
        u32_arrs.sort(key=lambda r: r.size, reverse=True)
        return u32_arrs[0]
    return None


def _find_sp_regions(smem: SmemAnalysis, expected_min_elems: int) -> List[SmemRegion]:
    """Identify Split-K partial reduction shared buffer(s) (sp / sp_g / sp_u / sp0..sp3 / sr_a / sr_w)."""
    hits: List[SmemRegion] = []
    for path, reg in smem.regions.items():
        if reg.elem_size == 4 and reg.elem_count >= expected_min_elems and reg.size <= 1024:
            if re.search(r"(?:^|\.)(?:sp|sp_g|sp_u|sp0|sp1|sp2|sp3|sr_a|sr_w|g|u)$", path):
                hits.append(reg)
    # Deduplicate by (gid, offset, size)
    seen = set()
    uniq: List[SmemRegion] = []
    for r in hits:
        k = (r.gid, r.offset, r.size)
        if k not in seen:
            seen.add(k)
            uniq.append(r)
    return uniq


def _find_region_writes(body: str, reg: SmemRegion, smem: SmemAnalysis) -> List[int]:
    """Find character offsets where a shared region (or any of its local aliases) is written."""
    names = {reg.path, reg.leaf}
    for lvar, target in smem.local_aliases.items():
        if target.gid == reg.gid and target.offset == reg.offset and target.size == reg.size:
            names.add(lvar)
    positions: List[int] = []
    for nm in names:
        esc = re.escape(nm)
        # Direct indexed write: `nm[...] =` (not `==`)
        for m in re.finditer(r"(?<![A-Za-z0-9_])" + esc + r"\s*\[[^\]]+\]\s*=(?!=)", body):
            positions.append(m.start())
        # Reinterpret-cast write: `reinterpret_cast<...>(nm)[...] =`
        for m in re.finditer(r"reinterpret_cast\s*<[^>]+>\s*\(\s*" + esc + r"\s*\)\s*\[[^\]]+\]\s*=(?!=)", body):
            positions.append(m.start())
    positions.sort()
    return positions


@dataclass
class KernelAuditResult:
    spec: KernelSpec
    smem_bytes: int
    launch_bounds: Optional[Tuple[int, int]]
    atomic_count: int
    local_arrays: List[str]
    failures: List[Tuple[str, str]]  # (rule_code, message)


def audit_gu_sk2(ke: KernelExtract, smem: SmemAnalysis, spec: KernelSpec) -> List[Tuple[str, str]]:
    fails: List[Tuple[str, str]] = []
    body = ke.body

    sx_reg = _find_sx_region(smem)
    if sx_reg is None or sx_reg.size != 2048:
        fails.append(("R_O09C_SX_SIZE", f"Expected sx[512] (2048 B), got {sx_reg}"))

    # 1. s_eid MUST NOT alias sx, sp_g, sp_u, or routing arrays (persists into epilogue!)
    eid_reg = smem.resolve("s_eid") or smem.resolve("eid")
    if eid_reg is None:
        fails.append(("R_O09C_EID_NO_ALIAS", "Missing __shared__ s_eid scalar"))
    else:
        for other_name, other_reg in smem.regions.items():
            if other_reg.path == eid_reg.path:
                continue
            # Ignore parent union/struct wrapper itself if eid_reg is inside a non-overlapping struct
            if other_reg.size > eid_reg.size and other_reg.path in eid_reg.path:
                continue
            if smem.overlaps(eid_reg, other_reg):
                fails.append((
                    "R_O09C_EID_NO_ALIAS",
                    f"s_eid ({eid_reg.path} [{eid_reg.offset},{eid_reg.offset+eid_reg.size})) "
                    f"aliases {other_name} [{other_reg.offset},{other_reg.offset+other_reg.size}) -> epilogue corruption!",
                ))
                break

    # 2. sx load from x_u32 MUST happen AFTER INLINE_TOP8 block AND AFTER `if (!exp_base) return;`
    #    with a convergent __syncthreads() before the K-loop __dp4a!
    top8_m = re.search(r"\bif\s+constexpr\s*\(\s*INLINE_TOP8\s*\)\s*\{", body)
    null_m = re.search(r"\bif\s*\(\s*!\s*exp_base\s*\)\s*return\s*;", body)
    first_dp4a = body.find("__dp4a")
    sx_writes = _find_region_writes(body, sx_reg, smem) if sx_reg else []
    # Also allow `x_row` copy via local pointer to sx
    x_u32_load_m = re.search(r"\bx_u32\b", body)

    if not top8_m:
        fails.append(("R_O09C_SX_ORDER", "Missing `if constexpr (INLINE_TOP8)` routing block"))
    else:
        top8_open = body.find("{", top8_m.start())
        top8_close = find_matching_brace(body, top8_open)
        if not sx_writes:
            fails.append(("R_O09C_SX_ORDER", "Could not locate write populating sx from x_u32"))
        else:
            sx_write_pos = sx_writes[0]
            if sx_write_pos < top8_close:
                fails.append((
                    "R_O09C_SX_ORDER",
                    "sx is populated BEFORE INLINE_TOP8 completes -> corrupts aliased routing SMEM and wastes bandwidth on null slots",
                ))
            if null_m and sx_write_pos < null_m.end():
                fails.append((
                    "R_O09C_SX_ORDER",
                    "sx is populated BEFORE `if (!exp_base) return;` null-slot guard",
                ))
            if first_dp4a < 0 or not has_convergent_syncthreads(body[sx_write_pos:first_dp4a]):
                fails.append((
                    "R_O09C_SX_BARRIER",
                    "Missing convergent __syncthreads() between sx population and K-loop __dp4a",
                ))
        if x_u32_load_m and top8_close >= 0 and x_u32_load_m.start() < top8_close:
            # Fine if only computing pointer, but disallow global dereference before top8_close
            if re.search(r"\bx_u32\b[^;]*\[", body[:top8_close]):
                fails.append(("R_O09C_SX_ORDER", "Global x_u32 dereference occurs before INLINE_TOP8 ends"))

    # 3. Preserve Wave M1 O-09 ping-pong K-loop (16 __dp4a) & Wave M2 O-09b sunk epilogue
    dp4a_matches = list(re.finditer(r"\b__dp4a\s*\(", body))
    if len(dp4a_matches) < 16:
        fails.append(("R_O09C_PINGPONG", f"Expected >= 16 __dp4a in Gate+Up K-loop, found {len(dp4a_matches)}"))
    if first_dp4a > 0:
        pre_kloop = body[:first_dp4a]
        for hoisted in ("wg_sc", "wu_sc", "wg_sum", "wu_sum", "sh_g_sc_off", "sh_u_sc_off", "gu_scales_off"):
            if re.search(r"\b" + hoisted + r"\b", pre_kloop):
                fails.append((
                    "R_O09C_SUNK_EPILOGUE",
                    f"Wave M2 O-09b regression: epilogue symbol `{hoisted}` hoisted before K-loop (breaks <=48 VGPR cliff!)",
                ))
                break

    # 4. Post-K-loop barrier before writing sp_g/sp_u when aliased with sx, plus reduction barrier
    last_dp4a = dp4a_matches[-1].end() if dp4a_matches else -1
    sp_regs = _find_sp_regions(smem, expected_min_elems=32)
    if len(sp_regs) < 2:
        fails.append(("R_O09C_SP_BARRIER", "Missing sp_g / sp_u Split-K reduction buffers (>=32 uint32 each)"))
    elif last_dp4a > 0:
        sp_writes: List[int] = []
        aliased_with_sx = False
        for sr in sp_regs:
            if smem.overlaps(sx_reg, sr):
                aliased_with_sx = True
            sp_writes.extend(_find_region_writes(body, sr, smem))
        sp_writes = [p for p in sp_writes if p > last_dp4a]
        if not sp_writes:
            fails.append(("R_O09C_SP_BARRIER", "Could not locate post-K-loop writes to sp_g/sp_u"))
        else:
            first_sp_w = min(sp_writes)
            last_sp_w = max(sp_writes)
            if aliased_with_sx and not has_convergent_syncthreads(body[last_dp4a:first_sp_w]):
                fails.append((
                    "R_O09C_POST_KLOOP_BARRIER",
                    "sp_g/sp_u aliases sx but NO convergent __syncthreads() separates K-loop __dp4a from sp_g/sp_u writes (WAR race!)",
                ))
            epil_m = re.search(r"\bif\s*\(\s*half\s*==\s*0\s*&&\s*k4\s*==\s*0\s*\)", body[last_sp_w:])
            if not epil_m or not has_convergent_syncthreads(body[last_sp_w:last_sp_w + epil_m.start()]):
                fails.append((
                    "R_O09C_SP_BARRIER",
                    "Missing convergent __syncthreads() between sp_g/sp_u writes and half==0 && k4==0 epilogue read",
                ))
    return fails


def audit_o09e_inline_4096(ke: KernelExtract, smem: SmemAnalysis, spec: KernelSpec) -> List[Tuple[str, str]]:
    fails: List[Tuple[str, str]] = []
    body = ke.body

    # 1. sx buffer size <= max_sx_words * 4 (<= 2048 B for r1, <= 4096 B for r2/r4)
    sx_reg = _find_sx_region(smem)
    if sx_reg is None:
        fails.append(("R_O09E_SX_SIZE", "Missing quantized-X shared buffer sx"))
    elif sx_reg.size > spec.max_sx_words * 4:
        fails.append((
            "R_O09E_SX_SIZE",
            f"sx buffer is {sx_reg.size} B ({sx_reg.size // 4} words) > {spec.max_sx_words * 4} B "
            f"({spec.max_sx_words} words) for {spec.passes}-pass {spec.kind}",
        ))

    # 2. Single full-row 4096-dim row_amax / xsc / xsu (NO per-pass rescaling shortcut!)
    #    - Must preserve exact full-row zero-point offset `4096u << 10` (or equivalent 4194304)
    if not re.search(r"(?:4096u?\s*<<\s*10|4096u?\s*\*\s*1024u?|4194304u?)", body):
        fails.append((
            "R_O09E_SINGLE_ROW_SCALE",
            "Missing exact full-4096 zero-point bias `(4096u << 10)` -> per-pass rescaling breaks 0-ULP parity!",
        ))
    if re.search(r"(?:2048u?\s*<<\s*10|1024u?\s*<<\s*10)", body):
        fails.append((
            "R_O09E_SINGLE_ROW_SCALE",
            "Detected half/quarter zero-point bias (`2048u<<10` or `1024u<<10`) -> illegal per-pass rescaling!",
        ))

    max_calls = find_call_positions(body, "u4_block_max_512_shfl")
    sum_calls = find_call_positions(body, "u4_block_sum_512_shfl")
    if not max_calls:
        fails.append(("R_O09E_SINGLE_ROW_SCALE", "Missing u4_block_max_512_shfl full-row amax reduction"))
    if not sum_calls:
        fails.append(("R_O09E_SINGLE_ROW_SCALE", "Missing u4_block_sum_512_shfl full-row xsu reduction"))

    # Check that u4_block_max_512_shfl is NOT called inside a pass loop (which would mean per-pass amax!)
    dp_sites = find_kloop_dp_positions(body)
    if not dp_sites:
        fails.append(("R_O09E_MULTIPASS", "No __dp4a calls found in kernel"))
        return fails

    first_dp4a = dp_sites[0][0]
    last_dp4a = dp_sites[-1][1]

    # Detect outer pass loop enclosing __dp4a vs unrolled multi-pass K-loops
    enclosing_loops = find_all_enclosing_for_loops(body, first_dp4a)
    outer_pass_loop: Optional[Tuple[int, int, str]] = None
    # Distinguish pass loop (enclosing BOTH sx write and __dp4a) from inner kt loop
    sx_writes = _find_region_writes(body, sx_reg, smem) if sx_reg else []
    for lp_start, lp_end, lp_hdr in enclosing_loops:
        if any(lp_start < w < lp_end for w in sx_writes) and lp_start < first_dp4a < lp_end:
            outer_pass_loop = (lp_start, lp_end, lp_hdr)
            break

    # If there is an outer pass loop, u4_block_max_512_shfl MUST NOT sit inside it!
    if outer_pass_loop is not None:
        lp_s, lp_e, lp_hdr = outer_pass_loop
        for mc_s, mc_e, _ in max_calls:
            if lp_s < mc_s < lp_e:
                fails.append((
                    "R_O09E_SINGLE_ROW_SCALE",
                    "u4_block_max_512_shfl called INSIDE multi-pass loop -> illegal per-pass rescaling!",
                ))
                break
        # Check pass trip count matches expected passes (2 for r1, 2/4-pass M5-A2 for r2, 4/8-pass M10-A4 <=512w for r4)
        trip_m = re.search(r"<\s*(\d+)", lp_hdr)
        if trip_m:
            trip = int(trip_m.group(1))
            r2_upgraded_4pass = (
                spec.kind in ("f32_r2", "mulsig_r2")
                and trip == 4
                and sx_reg is not None
                and sx_reg.size <= 512 * 4
            )
            r4_upgraded_8pass = (
                spec.kind in ("f32_r4", "mulsig_r4")
                and trip == 8
                and sx_reg is not None
                and sx_reg.size <= 512 * 4
            )
            if trip != spec.passes and not r2_upgraded_4pass and not r4_upgraded_8pass:
                fails.append((
                    "R_O09E_MULTIPASS",
                    f"Outer pass loop bound is < {trip}, expected {spec.passes} passes for {spec.kind}",
                ))
    else:
        # Unrolled passes: verify there are >= spec.passes distinct K-loop / __dp4a phases
        # AND that no u4_block_max_512_shfl occurs AFTER the first __dp4a!
        for mc_s, mc_e, _ in max_calls:
            if mc_s > first_dp4a:
                fails.append((
                    "R_O09E_SINGLE_ROW_SCALE",
                    "u4_block_max_512_shfl called AFTER first __dp4a pass -> illegal per-pass rescaling!",
                ))
                break
        k_loops: List[Tuple[int, int]] = []
        for ds, _ in dp_sites:
            lp = find_enclosing_for_loop(body, ds)
            if lp is not None:
                span = (lp[0], lp[1])
                if span not in k_loops:
                    k_loops.append(span)
        if len(k_loops) < spec.passes:
            helper_calls = re.findall(r"\b(?:run_pass|do_pass|pass_fn|eval_pass)\s*\(", body)
            if len(helper_calls) < spec.passes:
                fails.append((
                    "R_O09E_MULTIPASS",
                    f"Expected outer {spec.passes}-pass loop or >= {spec.passes} unrolled K-loops, found {len(k_loops)}",
                ))

    # 3. Shared-memory alias & barrier discipline across passes + s_wmax/s_wsum + sp*
    def _arg_region(call_args: str, arg_idx: int) -> Optional[SmemRegion]:
        parts = split_call_args(call_args)
        if arg_idx < len(parts):
            return smem.resolve(parts[arg_idx])
        return None

    wmax_regs = [_arg_region(args, 1) for _, _, args in max_calls]
    wsum_regs = [_arg_region(args, 1) for _, _, args in sum_calls]

    # 3a. s_wmax vs sx alias: u4_block_max_512_shfl ends with `return sw[0];` AFTER its final __syncthreads()!
    #     If s_wmax aliases sx and there is NO intervening sync (explicit or via a non-clobbering block_sum),
    #     writing sx[0] immediately races with slow warps reading sw[0]!
    for (mc_s, mc_e, _), wmr in zip(max_calls, wmax_regs):
        if smem.overlaps(wmr, sx_reg):
            nxt_writes = [w for w in sx_writes if w > mc_e]
            if nxt_writes:
                seg = body[mc_e:nxt_writes[0]]
                if not (has_convergent_syncthreads(seg, allow_pass_gt0=False) or "u4_block_sum_512_shfl" in seg):
                    fails.append((
                        "R_O09E_WMAX_SX_WAR",
                        "s_wmax aliases sx without __syncthreads() guarding `return sw[0]` WAR before writing sx!",
                    ))
                    break

    # 3b. s_wmax vs s_wsum alias: u4_block_max ends with `return sw[0]` after its barrier;
    #     calling u4_block_sum on aliased SMEM without __syncthreads() lets warp 0 clobber sw[0]!
    for (mc_s, mc_e, _), wmr in zip(max_calls, wmax_regs):
        for (sc_s, sc_e, _), wsr in zip(sum_calls, wsum_regs):
            if sc_s > mc_e and smem.overlaps(wmr, wsr):
                if not has_convergent_syncthreads(body[mc_e:sc_s], allow_pass_gt0=False):
                    fails.append((
                        "R_O09E_WMAX_WSUM_WAR",
                        "s_wmax and s_wsum alias in SMEM without __syncthreads() between u4_block_max and u4_block_sum "
                        "(warp 0 clobbers sw[0] while slow warps execute `return sw[0]`!)",
                    ))
                    break

    # 3c. s_wsum vs sx alias:
    #     - FATAL if u4_block_sum runs while sx is live (after an sx write and before K-loop reads it) -> clobbers sx[0..15]!
    #     - WAR RACE if u4_block_sum runs BEFORE first sx write on aliased SMEM without unconditional __syncthreads()
    #       (note `if (pass > 0) __syncthreads();` is skipped on pass==0, so tid==0 overwrites sm.s_wsum[0]!)
    #     - WAR RACE if u4_block_sum runs AFTER K-loop on aliased SMEM without __syncthreads() after last __dp4a!
    for (sc_s, sc_e, _), wsr in zip(sum_calls, wsum_regs):
        if smem.overlaps(wsr, sx_reg):
            if sc_s < last_dp4a:
                if any(w < sc_s for w in sx_writes):
                    fails.append((
                        "R_O09E_WSUM_CLOBBERS_SX",
                        "s_wsum aliases sx and u4_block_sum_512_shfl runs while sx is live -> corrupts sx[0..15]!",
                    ))
                else:
                    nxt_writes = [w for w in sx_writes if w > sc_e]
                    if nxt_writes and not has_convergent_syncthreads(body[sc_e:nxt_writes[0]], allow_pass_gt0=False):
                        fails.append((
                            "R_O09E_WSUM_SX_WAR",
                            "s_wsum aliases sx without unconditional __syncthreads() between u4_block_sum_512_shfl and first sx write "
                            "(tid==0 overwrites sw[0] while slow warps still execute `return sw[0]`!)",
                        ))
            else:
                if not has_convergent_syncthreads(body[last_dp4a:sc_s]):
                    fails.append((
                        "R_O09E_WSUM_POST_KLOOP_WAR",
                        "s_wsum aliases sx after K-loop without __syncthreads() guarding slow warps still reading sx!",
                    ))

    # 3d. Dual barriers separating consecutive passes of sx reuse!
    if outer_pass_loop is not None:
        lp_s, lp_e, _ = outer_pass_loop
        loop_body = body[lp_s:lp_e]
        lp_sx_writes = [w - lp_s for w in sx_writes if lp_s < w < lp_e]
        lp_dp4as = [ds - lp_s for ds, _ in dp_sites if lp_s < ds < lp_e]
        if lp_sx_writes and lp_dp4as:
            # Barrier 1: between filling sx and reading sx in K-loop
            # (either explicit __syncthreads() or non-aliasing u4_block_sum_512_shfl)
            mid_seg = loop_body[max(lp_sx_writes):min(lp_dp4as)]
            has_fill_sync = has_convergent_syncthreads(mid_seg) or ("u4_block_sum_512_shfl" in mid_seg)
            if not has_fill_sync:
                fails.append((
                    "R_O09E_PASS_BARRIER",
                    "Missing __syncthreads() inside pass loop between populating sx and K-loop __dp4a",
                ))
            # Barrier 2: between finishing pass p K-loop and overwriting sx in pass p+1
            pre_seg = loop_body[:min(lp_sx_writes)]
            post_seg = loop_body[max(lp_dp4as):]
            if not (has_convergent_syncthreads(post_seg) or has_convergent_syncthreads(pre_seg)):
                fails.append((
                    "R_O09E_PASS_BARRIER",
                    "Missing inter-pass __syncthreads() in pass loop -> pass p+1 overwrites sx while warps still run pass p __dp4a!",
                ))
    else:
        # Unrolled K-loops: require convergent __syncthreads() between every consecutive K-loop pair
        k_loops: List[Tuple[int, int]] = []
        for ds, _ in dp_sites:
            lp = find_enclosing_for_loop(body, ds)
            if lp is not None:
                span = (lp[0], lp[1])
                if span not in k_loops:
                    k_loops.append(span)
        k_loops.sort()
        for idx in range(len(k_loops) - 1):
            between = body[k_loops[idx][1]:k_loops[idx + 1][0]]
            mid_writes = [w for w in sx_writes if k_loops[idx][1] <= w <= k_loops[idx + 1][0]]
            if mid_writes:
                if not has_convergent_syncthreads(body[k_loops[idx][1]:mid_writes[0]]):
                    fails.append((
                        "R_O09E_PASS_BARRIER",
                        f"Missing __syncthreads() after pass {idx} K-loop before overwriting sx for pass {idx+1}!",
                    ))
                seg_after_w = body[mid_writes[-1]:k_loops[idx + 1][0]]
                if not (has_convergent_syncthreads(seg_after_w) or "u4_block_sum_512_shfl" in seg_after_w):
                    fails.append((
                        "R_O09E_PASS_BARRIER",
                        f"Missing __syncthreads() after filling sx for pass {idx+1} before K-loop!",
                    ))
            elif not has_convergent_syncthreads(between):
                fails.append((
                    "R_O09E_PASS_BARRIER",
                    f"Missing __syncthreads() between unrolled pass {idx} and pass {idx+1}",
                ))

    # 3e. Post-K-loop barrier before writing sp / sp0..sp3 when aliased with sx, plus read barrier
    min_sp_elems = 96 if spec.rows_r == 1 else 64
    sp_regs = _find_sp_regions(smem, expected_min_elems=min_sp_elems)
    if not sp_regs:
        fails.append(("R_O09E_SP_BARRIER", "Missing Split-K partial reduction shared buffer sp/sp0.."))
    else:
        sp_writes: List[int] = []
        aliased_sx = False
        for sr in sp_regs:
            if smem.overlaps(sx_reg, sr):
                aliased_sx = True
            sp_writes.extend(_find_region_writes(body, sr, smem))
        sp_writes = [p for p in sp_writes if p > last_dp4a]
        if not sp_writes:
            fails.append(("R_O09E_SP_BARRIER", "Could not locate post-K-loop writes to sp/sp0.."))
        else:
            first_sp_w = min(sp_writes)
            last_sp_w = max(sp_writes)
            if aliased_sx:
                # Note: a convergent __syncthreads() at the end of the last pass loop (before first_sp_w) also counts!
                if not has_convergent_syncthreads(body[last_dp4a:first_sp_w]):
                    fails.append((
                        "R_O09E_POST_KLOOP_BARRIER",
                        "sp buffer aliases sx but NO convergent __syncthreads() separates final __dp4a from sp writes (WAR race!)",
                    ))
            # Check reduction barrier between sp write and final output store `y[`
            y_store = re.search(r"\by\s*\[", body[last_sp_w:])
            if not y_store or not has_convergent_syncthreads(body[last_sp_w:last_sp_w + y_store.start()]):
                fails.append((
                    "R_O09E_SP_BARRIER",
                    "Missing convergent __syncthreads() between sp writes and final y[...] reduction store",
                ))

    # 4. Tail bounds: row < logical_n_out + partial rows guards (1/2/3 < rows)
    if not re.search(r"\brow\s*<\s*logical_n_out\b|\blogical_n_out\s*>\s*row\b", body):
        fails.append(("R_O09E_TAIL_GUARD", "Missing `row < logical_n_out` tail truncation guard"))
    if spec.rows_r >= 2:
        if not re.search(r"\b1\s*<\s*rows\b|\brows\s*>\s*1\b", body):
            fails.append(("R_O09E_TAIL_GUARD", "Missing `1 < rows` partial-row guard"))
    if spec.rows_r >= 4:
        for r_idx in (2, 3):
            if not re.search(rf"\b{r_idx}\s*<\s*rows\b|\brows\s*>\s*{r_idx}\b", body):
                fails.append(("R_O09E_TAIL_GUARD", f"Missing `{r_idx} < rows` partial-row guard"))

    # 5. mulsig head-interleaving invariant:
    #    16 heads x 256 dim = 4096. Pass 0 MUST carry contiguous heads (head < 8 for 2-pass,
    #    4 heads/pass for 4-pass), NEVER split y0 into pass 0 and y1 into pass 1!
    if spec.kind.startswith("mulsig_"):
        # Verify qg gate half-offset (+ 256) and head stride 256/512 preserved
        if not (re.search(r"256u?\b", body) and re.search(r"512u?\b", body)):
            fails.append(("R_O09E_MULSIG_LAYOUT", "mulsig kernel missing 256/512 head/gate layout strides"))
        # Trap the classic lazy bug: `(pass == 0) ? y0 : y1` or `head * 32 + lane`
        # (which puts all 16 heads' low-128 in pass 0 and high-128 in pass 1, scrambling contiguous K!)
        if (
            re.search(r"\bpass\s*==\s*0\s*\)?\s*\?\s*[^:;]*\by0\b\s*:\s*[^:;]*\by1\b", body)
            or re.search(r"\(\s*pass\s*==\s*0\s*\)[^{]*\by0\b[^{]*\belse\b[^{]*\by1\b", body, re.S)
            or re.search(r"\bhead\s*\*\s*32\b", body)
        ):
            fails.append((
                "R_O09E_MULSIG_LAYOUT",
                "mulsig splits y0/y1 across passes instead of contiguous heads (head<8 vs head>=8) -> scrambles K layout!",
            ))

    return fails


def audit_gr_10x4x512(ke: KernelExtract, smem: SmemAnalysis, spec: KernelSpec) -> List[Tuple[str, str]]:
    fails: List[Tuple[str, str]] = []
    body = ke.body

    sx_reg = _find_sx_region(smem)
    if sx_reg is None or sx_reg.size != 2048:
        fails.append(("R_O09F_SX_SIZE", f"Expected sx[512] (2048 B), got {sx_reg}"))

    # 1. Resolve reduction scratch arguments passed to imma_block_{sum_f,max,sum_u}_512_shfl
    #    CRITICAL MTT S80 HARDWARE INVARIANT:
    #    imma_block_*_512_shfl has NO trailing __syncthreads() after all 512 threads read sw[0..15]!
    #    If any two consecutive reductions share overlapping SMEM (same union), a convergent
    #    __syncthreads() MUST sit between them to prevent fast warps clobbering sw[warp_id] (WAR)!
    sumf_calls = find_call_positions(body, "imma_block_sum_f_512_shfl")
    bmax_calls = find_call_positions(body, "imma_block_max_512_shfl")
    sumu_calls = find_call_positions(body, "imma_block_sum_u_512_shfl")

    def _call_reg(calls: List[Tuple[int, int, str]]) -> Tuple[Optional[Tuple[int, int]], Optional[SmemRegion]]:
        if not calls:
            return None, None
        s, e, args = calls[0]
        parts = split_call_args(args)
        reg = smem.resolve(parts[1]) if len(parts) >= 2 else None
        return (s, e), reg

    sumf_span, wrms_reg = _call_reg(sumf_calls)
    bmax_span, wmax_reg = _call_reg(bmax_calls)
    sumu_span, wsum_reg = _call_reg(sumu_calls)

    if not (sumf_span and bmax_span and sumu_span):
        fails.append(("R_O09F_REDUCE_CALLS", "Missing one of imma_block_{sum_f,max,sum_u}_512_shfl calls"))

    if sumf_span and bmax_span and smem.overlaps(wrms_reg, wmax_reg):
        if not has_convergent_syncthreads(body[sumf_span[1]:bmax_span[0]]):
            fails.append((
                "R_O09F_WAR_REDUCE_BARRIER",
                "wrms & wmax alias in SMEM without convergent __syncthreads() between "
                "imma_block_sum_f_512_shfl and imma_block_max_512_shfl (tail-less helper WAR race!)",
            ))

    if bmax_span and sumu_span and smem.overlaps(wmax_reg, wsum_reg):
        if not has_convergent_syncthreads(body[bmax_span[1]:sumu_span[0]]):
            fails.append((
                "R_O09F_WAR_REDUCE_BARRIER",
                "wmax & wsum alias in SMEM without convergent __syncthreads() between "
                "imma_block_max_512_shfl and imma_block_sum_u_512_shfl (tail-less helper WAR race!)",
            ))

    # Also check s_wm / s_sg vs wrms / wmax / sx
    wm_reg = smem.resolve("s_wm") or smem.resolve("wm")
    sg_reg = smem.resolve("s_sg") or smem.resolve("sg")
    if sumf_span and wm_reg and smem.overlaps(wm_reg, wrms_reg):
        # s_wm is read inside `for (int k = 0; k < n_used; ++k)` before sum_f; must sync before sum_f clobbers it
        k_loop_end = body.find("comb_out", 0, sumf_span[0])
        if k_loop_end < 0 or not has_convergent_syncthreads(body[k_loop_end:sumf_span[0]]):
            fails.append((
                "R_O09F_WAR_REDUCE_BARRIER",
                "s_wm aliases wrms without __syncthreads() after n_used combine loop before imma_block_sum_f_512_shfl!",
            ))
    if sumf_span and sg_reg and smem.overlaps(sg_reg, wrms_reg):
        if not has_convergent_syncthreads(body[:sumf_span[0]]):
            fails.append(("R_O09F_WAR_REDUCE_BARRIER", "s_sg aliases wrms without protective barrier"))

    # Check wsum NEVER clobbers live sx before K-loop!
    dp4a_matches = list(re.finditer(r"\b__dp4a\s*\(", body))
    if not dp4a_matches:
        fails.append(("R_O09F_KLOOP", "No __dp4a calls found in 10x4x512 kernel"))
        return fails
    first_dp4a = dp4a_matches[0].start()
    last_dp4a = dp4a_matches[-1].end()

    sx_writes = _find_region_writes(body, sx_reg, smem) if sx_reg else []
    if sumu_span and smem.overlaps(wsum_reg, sx_reg):
        if sumu_span[0] < last_dp4a and any(w < sumu_span[0] for w in sx_writes):
            fails.append((
                "R_O09F_WSUM_CLOBBERS_SX",
                "wsum aliases sx while sx is live before K-loop -> corrupts sx[0..15]!",
            ))

    # Verify sx visibility before K-loop (either __syncthreads() or non-aliasing imma_block_sum_u_512_shfl)
    if sx_writes:
        seg = body[max(w for w in sx_writes if w < first_dp4a):first_dp4a] if any(w < first_dp4a for w in sx_writes) else ""
        if not (has_convergent_syncthreads(seg) or ("imma_block_sum_u_512_shfl" in seg and not smem.overlaps(wsum_reg, sx_reg))):
            fails.append((
                "R_O09F_SX_VISIBLE",
                "Missing synchronization making sx visible before K-loop __dp4a",
            ))

    # 2. sr_a / sr_w aliasing sx -> MUST have convergent __syncthreads() after K-loop and before sr_a/sr_w writes
    sr_regs = _find_sp_regions(smem, expected_min_elems=128)
    if len(sr_regs) < 2:
        fails.append(("R_O09F_SR_BARRIER", "Missing sr_a / sr_w (128 uint32 each) reduction buffers"))
    else:
        sr_writes: List[int] = []
        aliased_sx = False
        for sr in sr_regs:
            if smem.overlaps(sx_reg, sr):
                aliased_sx = True
            sr_writes.extend(_find_region_writes(body, sr, smem))
        sr_writes = [p for p in sr_writes if p > last_dp4a]
        if not sr_writes:
            fails.append(("R_O09F_SR_BARRIER", "Could not locate post-K-loop writes to sr_a/sr_w"))
        else:
            first_sr_w = min(sr_writes)
            last_sr_w = max(sr_writes)
            if aliased_sx and not has_convergent_syncthreads(body[last_dp4a:first_sr_w]):
                fails.append((
                    "R_O09F_POST_KLOOP_BARRIER",
                    "sr_a/sr_w aliases sx but NO convergent __syncthreads() separates K-loop __dp4a from sr_a/sr_w writes (WAR race!)",
                ))
            tid32_m = re.search(r"\bif\s*\(\s*tid\s*<\s*32\s*\)", body[last_sr_w:])
            if not tid32_m or not has_convergent_syncthreads(body[last_sr_w:last_sr_w + tid32_m.start()]):
                fails.append((
                    "R_O09F_SR_BARRIER",
                    "Missing convergent __syncthreads() between sr_a/sr_w writes and `tid < 32` final reduction",
                ))
    return fails


def audit_kernel_source(raw_src: str, spec: KernelSpec) -> KernelAuditResult:
    ke = extract_kernel(raw_src, spec.name)
    if ke is None:
        return KernelAuditResult(
            spec=spec,
            smem_bytes=-1,
            launch_bounds=None,
            atomic_count=0,
            local_arrays=[],
            failures=[("R_MISSING_KERNEL", f"Kernel {spec.name} not found")],
        )

    fails: List[Tuple[str, str]] = []
    if not ke.in_musa_guard:
        fails.append(("R_MUSA_GUARD", f"{spec.name} is NOT enclosed in #if defined(__MUSA_BUILD__)"))

    if ke.launch_bounds != spec.expected_lb:
        fails.append((
            "R_LAUNCH_BOUNDS",
            f"Expected __launch_bounds__{spec.expected_lb}, got {ke.launch_bounds}",
        ))

    atomics = ATOMIC_RE.findall(ke.body)
    if atomics:
        fails.append((
            "R_ZERO_ATOMIC",
            f"Violates mp_21 Static Global-Atomic 3.65x Degrade Law: found {atomics}",
        ))

    local_arrs = find_local_stack_arrays(ke.body)
    if local_arrs:
        fails.append((
            "R_ZERO_LMEM",
            f"Violates 0-LMEM Iron Law: non-__shared__ local array(s) {local_arrs}",
        ))

    smem = analyze_shared_memory(ke.body)
    for pe in smem.parse_errors:
        fails.append(("R_SMEM_PARSE", pe))

    if smem.total_bytes > spec.smem_cliff:
        fails.append((
            "R_SMEM_CAP",
            f"Static SMEM = {smem.total_bytes} B > {spec.smem_cliff} B cliff "
            f"(decls={[(n, b) for n, b, _ in smem.top_decls]})",
        ))
    elif smem.total_bytes > spec.smem_target:
        fails.append((
            "R_SMEM_TARGET",
            f"Static SMEM = {smem.total_bytes} B > {spec.smem_target} B Wave M3 target "
            f"(decls={[(n, b) for n, b, _ in smem.top_decls]})",
        ))

    if spec.kind == "gu_sk2":
        fails.extend(audit_gu_sk2(ke, smem, spec))
    elif spec.kind == "gr_10x4x512":
        fails.extend(audit_gr_10x4x512(ke, smem, spec))
    else:
        fails.extend(audit_o09e_inline_4096(ke, smem, spec))

    return KernelAuditResult(
        spec=spec,
        smem_bytes=smem.total_bytes,
        launch_bounds=ke.launch_bounds,
        atomic_count=len(atomics),
        local_arrays=local_arrs,
        failures=fails,
    )


def audit_all_kernels(u4_src: str, repack_src: str) -> List[KernelAuditResult]:
    results: List[KernelAuditResult] = []
    for spec in KERNEL_SPECS:
        src = u4_src if spec.file_key == "u4" else repack_src
        results.append(audit_kernel_source(src, spec))
    return results


# ============================================================================
# Section 2: CCT Table-Driven 0-ULP Numerical Oracle & Race Counterexamples
# ============================================================================

def f32(x: float) -> float:
    return struct.unpack("<f", struct.pack("<f", float(x)))[0]


def f32_bits(x: float) -> int:
    return struct.unpack("<I", struct.pack("<f", float(x)))[0]


def float2int_rn(x: float) -> int:
    """IEEE-754 round-to-nearest-even matching CUDA/MUSA __float2int_rn."""
    xf = f32(x)
    lo = math.floor(xf)
    frac = xf - lo
    if frac < 0.5:
        return int(lo)
    if frac > 0.5:
        return int(lo) + 1
    return int(lo) if (int(lo) & 1) == 0 else int(lo) + 1


def sigmoid_f32(x: float) -> float:
    xf = f32(x)
    # Clamp large magnitude to avoid OverflowError in math.exp
    if xf < -88.0:
        return 0.0
    if xf > 88.0:
        return 1.0
    return f32(1.0 / f32(1.0 + f32(math.exp(f32(-xf)))))


def quant_u8_pack_row_f32(vec: Sequence[float]) -> Tuple[List[int], float, int]:
    """Exact replica of u4_pack4_u8 + row_amax + xsu across full vector length K."""
    amax = 0.0
    for v in vec:
        av = abs(f32(v))
        if av > amax:
            amax = av
    amax = f32(amax)
    if amax > 0.0:
        xsc = f32(amax * f32(1.0 / 127.0))
        inv = f32(127.0 / amax)
        q: List[int] = []
        xsu = 0
        for v in vec:
            qi = float2int_rn(f32(f32(v) * inv))
            if qi < -127:
                qi = -127
            elif qi > 127:
                qi = 127
            u = qi + 128
            q.append(u)
            xsu += u
        return q, xsc, xsu
    else:
        return [128] * len(vec), 0.0, 128 * len(vec)


def simulate_inline_4096_reference(
    x_rows: List[List[float]],
    w_u4_rows: List[List[int]],
    w_scales: List[float],
    logical_n_out: int,
    rows: int,
    out_scale: float,
    sentinel: float,
) -> List[List[float]]:
    """Reference 1-pass full sx[1024] K=4096 U4 matvec matching baseline kernels."""
    n_out_buf = len(w_u4_rows)
    out = [[sentinel] * n_out_buf for _ in range(len(x_rows))]
    w_sums = [sum(w) for w in w_u4_rows]
    for r in range(rows):
        qx, xsc, xsu = quant_u8_pack_row_f32(x_rows[r])
        for o in range(min(logical_n_out, n_out_buf)):
            dot = sum(w_u4_rows[o][k] * qx[k] for k in range(4096))
            sdot = (dot - (w_sums[o] << 7) - (xsu << 3) + (4096 << 10)) & 0xFFFFFFFF
            if sdot >= 0x80000000:
                sdot -= 0x100000000
            ws = f32(f32(w_scales[o]) * f32(out_scale))
            out[r][o] = f32(f32(float(sdot)) * f32(ws * xsc))
    return out


def simulate_inline_4096_multipass(
    x_rows: List[List[float]],
    w_u4_rows: List[List[int]],
    w_scales: List[float],
    logical_n_out: int,
    rows: int,
    out_scale: float,
    passes: int,
    k_split: int,
    sentinel: float,
    *,
    bug_per_pass_amax: bool = False,
    bug_mulsig_y0y1_split: bool = False,
    bug_drop_interpass_sync: bool = False,
) -> List[List[float]]:
    """Simulate Wave M3 2-pass (r1/r2) & 4-pass (r4) compressed sx[<=1024] execution."""
    n_out_buf = len(w_u4_rows)
    out = [[sentinel] * n_out_buf for _ in range(len(x_rows))]
    w_sums = [sum(w) for w in w_u4_rows]
    chunk = 4096 // passes
    tiles_per_pass = chunk // 128
    assert chunk % 128 == 0 and tiles_per_pass % k_split == 0

    # Precompute full-row amax (unless simulating the per-pass rescaling bug!)
    row_amax = [max((abs(f32(v)) for v in x_rows[r]), default=0.0) for r in range(rows)]
    row_xsc = [f32(a * f32(1.0 / 127.0)) if a > 0.0 else 0.0 for a in row_amax]
    row_inv = [f32(127.0 / a) if a > 0.0 else 0.0 for a in row_amax]

    if bug_per_pass_amax:
        # Lazy DevOps bug: recomputes independent scale per pass and sums floats
        for r in range(rows):
            for o in range(min(logical_n_out, n_out_buf)):
                acc_f = 0.0
                for p in range(passes):
                    seg = x_rows[r][p * chunk:(p + 1) * chunk]
                    qseg, psc, psu = quant_u8_pack_row_f32(seg)
                    wseg = w_u4_rows[o][p * chunk:(p + 1) * chunk]
                    dot = sum(wseg[i] * qseg[i] for i in range(chunk))
                    sdot = dot - (sum(wseg) << 7) - (psu << 3) + (chunk << 10)
                    acc_f = f32(acc_f + f32(float(sdot)) * f32(f32(f32(w_scales[o]) * f32(out_scale)) * psc))
                out[r][o] = acc_f
        return out

    # Exact multi-pass accumulation across K-split warps into uint32 accumulators
    # acc[r][o][k_sub]
    acc = [[[0] * k_split for _ in range(n_out_buf)] for _ in range(rows)]
    xsu_tot = [0] * rows

    # Reusable SMEM buffer of size `rows * chunk` bytes (== rows * (chunk/4) uint32 words)
    sx_bytes = [[128] * chunk for _ in range(rows)]

    for p in range(passes):
        # Populate pass-p slice of sx using the SINGLE full-row inv!
        for r in range(rows):
            if bug_mulsig_y0y1_split:
                # Lazy bug: puts all 16 heads' [0..127] into pass 0 and [128..255] into pass 1
                seg_vals: List[float] = []
                for h in range(16):
                    base = h * 256 + p * 128
                    seg_vals.extend(x_rows[r][base:base + 128])
            else:
                seg_vals = x_rows[r][p * chunk:(p + 1) * chunk]

            if row_amax[r] > 0.0:
                inv = row_inv[r]
                for i, v in enumerate(seg_vals):
                    qi = float2int_rn(f32(f32(v) * inv))
                    qi = max(-127, min(127, qi))
                    u = qi + 128
                    sx_bytes[r][i] = u
                    xsu_tot[r] += u
            else:
                for i in range(chunk):
                    sx_bytes[r][i] = 128
                xsu_tot[r] += 128 * chunk

        # Simulate inter-pass missing __syncthreads(): fast warp already overwrites sx_bytes with pass p+1!
        read_sx = [row[:] for row in sx_bytes]
        if bug_drop_interpass_sync and p + 1 < passes:
            for r in range(rows):
                nxt_seg = x_rows[r][(p + 1) * chunk:(p + 2) * chunk]
                inv = row_inv[r]
                for i in range(chunk // 2, chunk):
                    qi = max(-127, min(127, float2int_rn(f32(f32(nxt_seg[i]) * inv)))) if row_amax[r] > 0.0 else 0
                    read_sx[r][i] = qi + 128

        # K-split warps consume sx_bytes[r][local_k] paired with global weight tile `p*tiles_per_pass + ks*tpp + kt`
        tpp = tiles_per_pass // k_split
        for ks in range(k_split):
            for kt in range(tpp):
                local_tile = ks * tpp + kt
                glob_tile = p * tiles_per_pass + local_tile
                lk0 = local_tile * 128
                gk0 = glob_tile * 128
                for r in range(rows):
                    for o in range(n_out_buf):
                        s = 0
                        wrow = w_u4_rows[o]
                        srow = read_sx[r]
                        for j in range(128):
                            s += wrow[gk0 + j] * srow[lk0 + j]
                        acc[r][o][ks] = (acc[r][o][ks] + s) & 0xFFFFFFFF

    # Epilogue: Split-K reduction + exact single full-row zero-point correction
    for r in range(rows):
        for o in range(min(logical_n_out, n_out_buf)):
            tot = sum(acc[r][o]) & 0xFFFFFFFF
            sdot = (tot - (w_sums[o] << 7) - (xsu_tot[r] << 3) + (4096 << 10)) & 0xFFFFFFFF
            if sdot >= 0x80000000:
                sdot -= 0x100000000
            ws = f32(f32(w_scales[o]) * f32(out_scale))
            out[r][o] = f32(f32(float(sdot)) * f32(ws * row_xsc[r]))
    return out


def make_mulsig_effective_x(att: List[float], qg: List[float]) -> List[float]:
    """Compute exact 16-head x 256-dim mulsig input y = att * sigmoid(qg_gate)."""
    eff = [0.0] * 4096
    for h in range(16):
        for i in range(256):
            eff[h * 256 + i] = f32(f32(att[h * 256 + i]) * sigmoid_f32(qg[h * 512 + 256 + i]))
    return eff


def deterministic_pattern(seed: int, n: int, regime: str, passes: int = 2) -> List[float]:
    """Deterministic adversarial input generators covering error-prone corner regimes."""
    if regime == "all_zero":
        return [0.0] * n
    if regime == "single_spike_pass0":
        v = [0.0] * n
        v[7] = 13.75
        return v
    if regime == "single_spike_last_pass":
        v = [0.0] * n
        v[n - 19] = -29.5
        return v
    if regime == "extreme_asymmetric_passes":
        chunk = n // passes
        v = [0.0] * n
        for i in range(n):
            p = i // chunk
            # Pass 0 tiny (~1e-3), last pass huge (~64.0) -> exposes per-pass scale divergence
            amp = 1e-3 if p == 0 else (64.0 if p == passes - 1 else 0.5)
            sgn = -1.0 if ((i * 37 + seed) & 1) else 1.0
            v[i] = f32(amp * sgn * (((i * 13 + seed * 7) % 17) / 16.0))
        v[n - 3] = 64.0
        return v
    if regime == "head_0_vs_15_spike":
        v = [0.0] * n
        # Put energy in head 0 high half [128..255] (y1) and head 15 low half [0..127] (y0):
        # avoids the two fixed points (head 0 y0, head 15 y1) of the buggy y0/y1 pass split!
        for i in range(128):
            v[128 + i] = f32(2.5 * (((i + seed) % 9) - 4))
            v[15 * 256 + i] = f32(-5.5 * (((i * 3 + seed) % 7) - 3) / 3.0)
        return v
    if regime == "saturation_boundary":
        return [f32(127.0 if ((i + seed) % 2 == 0) else -127.0) for i in range(n)]
    # dense_mixed_sign
    return [f32((((i * 29 + seed * 53) % 251) - 125) * 0.03125) for i in range(n)]


def make_weights_u4(n_out: int, k_dim: int, seed: int) -> Tuple[List[List[int]], List[float]]:
    w_rows: List[List[int]] = []
    scales: List[float] = []
    for o in range(n_out):
        # Non-periodic Knuth multiplicative hash across (o, k, tile, pass) so no 128-stride
        # head/pass permutation can ever alias identical weight tiles!
        row_w = []
        for k in range(k_dim):
            h = ((o * 73856093) ^ (k * 19349663) ^ ((k >> 7) * 83492791) ^ (seed * 2654435761)) & 0xFFFFFFFF
            h = ((h * 2654435761) >> 24) & 15
            row_w.append(h)
        w_rows.append(row_w)
        scales.append(f32(0.015625 * (1 + ((o + seed) % 7))))
    return w_rows, scales


def run_cct_and_numerical_oracle() -> Tuple[int, int]:
    """Compact table-driven CCT (subsets of 2^N, error-prone first) + 0-ULP + race proofs."""
    # Table rows: (case_id, kind, passes, k_split, rows_active, rows_cap, logical_n_out,
    #              regime, out_scale, is_mulsig)
    CCT_TABLE = [
        # Error-prone boundary subsets first:
        ("C01_r1_f32_zero_tail",       "f32_r1",    2, 4, 1, 1, 5,  "all_zero",                  1.0,    False),
        ("C02_r1_f32_asym_tail",       "f32_r1",    2, 4, 1, 1, 5,  "extreme_asymmetric_passes", 0.375,  False),
        ("C03_r1_f32_spike_last",      "f32_r1",    2, 4, 1, 1, 8,  "single_spike_last_pass",    1.25,   False),
        ("C04_r1_mulsig_head_skew",    "mulsig_r1", 2, 4, 1, 1, 5,  "head_0_vs_15_spike",        0.75,   True),
        ("C05_r1_mulsig_asym",         "mulsig_r1", 2, 4, 1, 1, 6,  "extreme_asymmetric_passes", 1.5,    True),
        ("C06_r2_f32_partial_row1",    "f32_r2",    2, 2, 1, 2, 5,  "extreme_asymmetric_passes", 0.625,  False),
        ("C07_r2_f32_full_sat",        "f32_r2",    2, 2, 2, 2, 7,  "saturation_boundary",       1.0,    False),
        ("C08_r2_mulsig_partial_skew", "mulsig_r2", 2, 2, 1, 2, 5,  "head_0_vs_15_spike",        0.5,    True),
        ("C09_r4_f32_partial_row3",    "f32_r4",    4, 2, 3, 4, 5,  "extreme_asymmetric_passes", 0.875,  False),
        ("C10_r4_f32_full_spike0",     "f32_r4",    4, 2, 4, 4, 8,  "single_spike_pass0",        1.125,  False),
        ("C11_r4_mulsig_partial_row3", "mulsig_r4", 4, 2, 3, 4, 5,  "head_0_vs_15_spike",        0.25,   True),
        ("C12_r4_mulsig_full_mixed",   "mulsig_r4", 4, 2, 4, 4, 7,  "dense_mixed_sign",          1.0,    True),
    ]

    sentinel = struct.unpack("<f", struct.pack("<I", 0x3F123456))[0]
    w_rows, w_scales = make_weights_u4(n_out=8, k_dim=4096, seed=42)
    passed = 0

    for idx, (cid, kind, passes, k_split, rows_act, rows_cap, logical_n_out, regime, oscale, is_mulsig) in enumerate(CCT_TABLE):
        x_rows: List[List[float]] = []
        for r in range(rows_cap):
            if is_mulsig:
                att = deterministic_pattern(idx * 17 + r * 3 + 1, 4096, regime, passes=passes)
                qg = [f32(((k * 19 + r * 7 + idx) % 13 - 6) * 0.5) for k in range(8192)]
                x_rows.append(make_mulsig_effective_x(att, qg))
            else:
                x_rows.append(deterministic_pattern(idx * 17 + r * 3 + 1, 4096, regime, passes=passes))

        ref = simulate_inline_4096_reference(x_rows, w_rows, w_scales, logical_n_out, rows_act, oscale, sentinel)
        got = simulate_inline_4096_multipass(
            x_rows, w_rows, w_scales, logical_n_out, rows_act, oscale, passes, k_split, sentinel
        )
        for r in range(rows_cap):
            for o in range(8):
                assert f32_bits(ref[r][o]) == f32_bits(got[r][o]), (
                    f"{cid} 0-ULP mismatch at (r={r}, o={o}): ref={ref[r][o]} ({f32_bits(ref[r][o]):#x}) "
                    f"!= got={got[r][o]} ({f32_bits(got[r][o]):#x})"
                )
        # Sentinel preservation on truncated tail & inactive rows
        for r in range(rows_cap):
            for o in range(logical_n_out, 8):
                assert f32_bits(got[r][o]) == f32_bits(sentinel), f"{cid} overwrote logical_n_out tail at ({r},{o})"
        for r in range(rows_act, rows_cap):
            for o in range(8):
                assert f32_bits(got[r][o]) == f32_bits(sentinel), f"{cid} overwrote inactive row {r}"
        passed += 1

    # O-09c (gu_sk2_256) delayed sx load + null exp_base + routed/shared 0-ULP parity
    x_gu = deterministic_pattern(99, 2048, "dense_mixed_sign", passes=2)
    qx_gu, xsc_gu, xsu_gu = quant_u8_pack_row_f32(x_gu)
    wg, wgs = make_weights_u4(4, 2048, seed=101)
    wu, wus = make_weights_u4(4, 2048, seed=202)
    for is_sh, null_slot, cl in [(False, False, 7.0), (False, True, 7.0), (True, False, 0.0)]:
        ref_h = [sentinel] * 4
        m3_h = [sentinel] * 4
        for mode_m3, dst in [(False, ref_h), (True, m3_h)]:
            if (not is_sh) and null_slot:
                continue  # early return before writing h_buf (and in M3 before loading sx!)
            for o in range(4):
                dg = sum(wg[o][k] * qx_gu[k] for k in range(2048))
                du = sum(wu[o][k] * qx_gu[k] for k in range(2048))
                sg_i = dg - (sum(wg[o]) << 7) - (xsu_gu << 3) + (2048 << 10)
                su_i = du - (sum(wu[o]) << 7) - (xsu_gu << 3) + (2048 << 10)
                gv = f32(f32(float(sg_i)) * f32(wgs[o] * xsc_gu))
                uv = f32(f32(float(su_i)) * f32(wus[o] * xsc_gu))
                if cl > 0.0:
                    gv = min(gv, cl)
                    uv = min(max(uv, -cl), cl)
                dst[o] = f32(f32(gv * sigmoid_f32(gv)) * uv)
        for o in range(4):
            assert f32_bits(ref_h[o]) == f32_bits(m3_h[o]), f"O-09c 0-ULP mismatch ({is_sh},{null_slot},{cl})"
    passed += 1

    # O-09f (10x4x512) IS_U4 in {True, False} + w_smooth in {None, non-None} + WAR race counterexample!
    x_gr = deterministic_pattern(77, 2048, "dense_mixed_sign", passes=2)
    for is_u4 in (True, False):
        qx_gr, xsc_gr, xsu_gr = quant_u8_pack_row_f32(x_gr)
        # Verify exact signed identity for both IS_U4 and !IS_U4
        w_vec = [((k * 13 + 5) & 15) if is_u4 else ((k * 13 + 5) & 255) for k in range(2048)]
        dot_u = sum(w_vec[k] * qx_gr[k] for k in range(2048))
        ws_u = sum(w_vec)
        if is_u4:
            sd = dot_u - (ws_u << 7) - (xsu_gr << 3) + (2048 << 10)
            exact = sum((w_vec[k] - 8) * (qx_gr[k] - 128) for k in range(2048))
        else:
            sd = dot_u - ((ws_u + xsu_gr) << 7) + 2048 * 16384
            exact = sum((w_vec[k] - 128) * (qx_gr[k] - 128) for k in range(2048))
        assert sd == exact, f"O-09f algebraic identity failed for IS_U4={is_u4}: {sd} != {exact}"
    passed += 1

    # Explicit Adversarial Counterexample Proofs (proving why each barred shortcut is fatal!):
    x_asym = [deterministic_pattern(7, 4096, "extreme_asymmetric_passes", passes=2)]
    ref_asym = simulate_inline_4096_reference(x_asym, w_rows, w_scales, 8, 1, 1.0, sentinel)
    bad_perpass = simulate_inline_4096_multipass(
        x_asym, w_rows, w_scales, 8, 1, 1.0, 2, 4, sentinel, bug_per_pass_amax=True
    )
    max_err_perpass = max(abs(ref_asym[0][o] - bad_perpass[0][o]) for o in range(8))
    assert max_err_perpass > 1e-3, f"Per-pass amax counterexample failed to diverge: {max_err_perpass}"

    x_skew = [deterministic_pattern(11, 4096, "head_0_vs_15_spike", passes=2)]
    ref_skew = simulate_inline_4096_reference(x_skew, w_rows, w_scales, 8, 1, 1.0, sentinel)
    bad_y0y1 = simulate_inline_4096_multipass(
        x_skew, w_rows, w_scales, 8, 1, 1.0, 2, 4, sentinel, bug_mulsig_y0y1_split=True
    )
    max_err_y0y1 = max(abs(ref_skew[0][o] - bad_y0y1[0][o]) for o in range(8))
    assert max_err_y0y1 > 1.0, f"mulsig y0/y1 counterexample failed to diverge: {max_err_y0y1}"

    bad_nosync = simulate_inline_4096_multipass(
        x_asym, w_rows, w_scales, 8, 1, 1.0, 2, 4, sentinel, bug_drop_interpass_sync=True
    )
    max_err_nosync = max(abs(ref_asym[0][o] - bad_nosync[0][o]) for o in range(8))
    assert max_err_nosync > 1.0, f"Dropped inter-pass sync counterexample failed to diverge: {max_err_nosync}"

    # Counterexample RACE_03: 10x4x512 tail-less imma_block_max_512_shfl vs imma_block_sum_u_512_shfl WAR race
    # Warp 0 finishes imma_block_max, enters imma_block_sum_u, writes uint32 lsum=16384 into shared union[0]
    # while Warp 15 is still reading union[0] as float in imma_block_max!
    true_wmax_slot0 = 2.5
    lsum_u32 = 16384  # bit-reinterpreted as float32 = ~2.29589e-41 (subnormal, destroys true max 2.5!)
    corrupted_slot0 = struct.unpack("<f", struct.pack("<I", lsum_u32))[0]
    warp15_clean_amax = max([true_wmax_slot0] + [0.1] * 15)
    warp15_raced_amax = max([corrupted_slot0] + [0.1] * 15)
    assert abs(warp15_clean_amax - warp15_raced_amax) > 2.0, "O-09f WAR race counterexample failed"
    passed += 4

    return passed, passed


# ============================================================================
# Section 3: Meta-QA — 2 Golden Coding Styles (0 FP) + 20 Single-Fault Mutants
# ============================================================================

GOLDEN_STYLE_A_U4 = r"""
#if defined(__MUSA_BUILD__)

__global__ void __launch_bounds__(512, 2)
imma_u4_c64_fw512_sk2_inline_f32_4096_r1_kernel(const uint4* __restrict__ w_u4,
                                                const float* __restrict__ w_scales,
                                                const uint32_t* __restrict__ w_sums,
                                                const float* __restrict__ x,
                                                float* __restrict__ y,
                                                int logical_n_out, float out_scale) {
    const int tid = int(threadIdx.x);
    const int b32 = int(blockIdx.x);
    const int b64 = b32 >> 1;
    const int sub = b32 & 1;
    const int k_sub = tid >> 7;
    const int l128 = tid & 127;
    const int k4 = l128 & 3;
    const int lane256 = sub * 128 + l128;

    __shared__ union {
        uint32_t sx[512];
        unsigned int sp[96];
    } sm;
    __shared__ float s_wmax[16];
    __shared__ uint32_t s_wsum[16];

    const float4* x4 = reinterpret_cast<const float4*>(x);
    const float4 v0 = x4[tid];
    const float4 v1 = x4[512 + tid];
    float am = fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w)));
    am = fmaxf(am, fmaxf(fmaxf(fabsf(v1.x), fabsf(v1.y)), fmaxf(fabsf(v1.z), fabsf(v1.w))));
    const float row_amax = u4_block_max_512_shfl(am, s_wmax);
    const float xsc = (row_amax > 0.0f) ? (row_amax * (1.0f / 127.0f)) : 0.0f;
    const float inv = (row_amax > 0.0f) ? (127.0f / row_amax) : 0.0f;

    uint32_t lsum = 0u;
    unsigned int acc = 0u;
    for (int pass = 0; pass < 2; ++pass) {
        const float4 vp = (pass == 0) ? v0 : v1;
        if (row_amax > 0.0f) {
            sm.sx[tid] = u4_pack4_u8(vp, inv, lsum);
        } else {
            sm.sx[tid] = 0x80808080u;
            lsum += 4u * 128u;
        }
        __syncthreads();
        const uint4* wp = w_u4 + size_t(b64) * 32u * 256u + size_t(pass * 16 + k_sub * 4) * 256u + size_t(lane256);
        uint4 w_cur = wp[0];
        for (int kt = 0; kt < 4; ++kt) {
            uint4 w_nxt{};
            if (kt + 1 < 4) w_nxt = wp[size_t(kt + 1) * 256u];
            const uint32_t* xp = sm.sx + (k_sub * 4 + kt) * 32 + k4;
            acc = __dp4a(w_cur.x & 0x0F0F0F0Fu, xp[0], acc);
            w_cur = w_nxt;
        }
        __syncthreads();
    }
    const uint32_t xsu = u4_block_sum_512_shfl(lsum, s_wsum);
    acc += __shfl_xor_sync(0xffffffffu, acc, 1);
    acc += __shfl_xor_sync(0xffffffffu, acc, 2);
    if (k_sub > 0 && k4 == 0) sm.sp[(k_sub - 1) * 32 + (l128 >> 2)] = acc;
    __syncthreads();
    if (k_sub == 0 && k4 == 0) {
        const int col = l128 >> 2;
        const int row = b32 * 32 + col;
        if (row < logical_n_out) {
            const uint32_t tot = acc + sm.sp[col] + sm.sp[32 + col] + sm.sp[64 + col];
            const int32_t sdot = int32_t(tot - (w_sums[row] << 7) - (xsu << 3) + (4096u << 10));
            y[row] = float(sdot) * (w_scales[row] * out_scale * xsc);
        }
    }
}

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
        uint32_t sx[1024];
        struct { unsigned int sp0[64]; unsigned int sp1[64]; } sp;
    } sm;
    __shared__ float s_wmax[16];
    __shared__ uint32_t s_wsum[16];
    float xsc0 = 0.0f, xsc1 = 0.0f, inv0 = 0.0f, inv1 = 0.0f;
    float am0 = 0.0f, am1 = 0.0f;
    const float row_amax0 = u4_block_max_512_shfl(am0, s_wmax);
    const float row_amax1 = u4_block_max_512_shfl(am1, s_wmax);
    uint32_t lsum0 = 0u, lsum1 = 0u;
    unsigned int acc0 = 0u, acc1 = 0u;
    for (int pass = 0; pass < 2; ++pass) {
        sm.sx[tid] = 0x80808080u;
        sm.sx[512 + tid] = 0x80808080u;
        __syncthreads();
        const uint4* wp = w_u4 + size_t(b64) * 32u * 256u + size_t(pass * 16 + half * 8) * 256u + size_t(l256);
        for (int kt = 0; kt < 8; ++kt) {
            const uint32_t* xp0 = sm.sx + (half * 8 + kt) * 32 + k4;
            acc0 = __dp4a(wp[kt].x, xp0[0], acc0);
            acc1 = __dp4a(wp[kt].y, xp0[512], acc1);
        }
        __syncthreads();
    }
    const uint32_t xsu0 = u4_block_sum_512_shfl(lsum0, s_wsum);
    const uint32_t xsu1 = u4_block_sum_512_shfl(lsum1, s_wsum);
    if (half == 1 && k4 == 0) { sm.sp.sp0[l256 >> 2] = acc0; sm.sp.sp1[l256 >> 2] = acc1; }
    __syncthreads();
    if (half == 0 && k4 == 0) {
        const int col = l256 >> 2;
        const int row = b64 * 64 + col;
        if (row < logical_n_out) {
            const float ws = w_scales[row] * out_scale;
            const uint32_t wsu7 = w_sums[row] << 7;
            y[row] = float(int32_t((acc0 + sm.sp.sp0[col]) - wsu7 - (xsu0 << 3) + (4096u << 10))) * (ws * xsc0);
            if (1 < rows) y[size_t(logical_n_out) + size_t(row)] = float(int32_t((acc1 + sm.sp.sp1[col]) - wsu7 - (xsu1 << 3) + (4096u << 10))) * (ws * xsc1);
        }
    }
}

__global__ void __launch_bounds__(512, 2)
imma_u4_c64_fw512_sk2_inline_f32_4096_r4_kernel(const uint4* __restrict__ w_u4,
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
        uint32_t sx[1024];
        struct { unsigned int sp0[64]; unsigned int sp1[64]; unsigned int sp2[64]; unsigned int sp3[64]; } sp;
    } sm;
    __shared__ float s_wmax[16];
    __shared__ uint32_t s_wsum[16];
    float xsc0 = 0.0f, xsc1 = 0.0f, xsc2 = 0.0f, xsc3 = 0.0f;
    const float a0 = u4_block_max_512_shfl(0.0f, s_wmax);
    uint32_t lsum0 = 0u, lsum1 = 0u, lsum2 = 0u, lsum3 = 0u;
    unsigned int acc0 = 0u, acc1 = 0u, acc2 = 0u, acc3 = 0u;
    for (int pass = 0; pass < 4; ++pass) {
        if (tid < 256) { sm.sx[tid] = 0x80808080u; sm.sx[256 + tid] = 0x80808080u; }
        __syncthreads();
        for (int kt = 0; kt < 4; ++kt) {
            const uint32_t* xp = sm.sx + (half * 4 + kt) * 32 + k4;
            acc0 = __dp4a(w_u4[kt].x, xp[0], acc0);
        }
        __syncthreads();
    }
    const uint32_t xsu0 = u4_block_sum_512_shfl(lsum0, s_wsum);
    const uint32_t xsu1 = u4_block_sum_512_shfl(lsum1, s_wsum);
    const uint32_t xsu2 = u4_block_sum_512_shfl(lsum2, s_wsum);
    const uint32_t xsu3 = u4_block_sum_512_shfl(lsum3, s_wsum);
    if (half == 1 && k4 == 0) {
        const int c = l256 >> 2;
        sm.sp.sp0[c] = acc0; sm.sp.sp1[c] = acc1; sm.sp.sp2[c] = acc2; sm.sp.sp3[c] = acc3;
    }
    __syncthreads();
    if (half == 0 && k4 == 0) {
        const int col = l256 >> 2;
        const int row = b64 * 64 + col;
        if (row < logical_n_out) {
            const float ws = w_scales[row] * out_scale;
            const uint32_t wsu7 = w_sums[row] << 7;
            y[row] = float(int32_t((acc0 + sm.sp.sp0[col]) - wsu7 - (xsu0 << 3) + (4096u << 10))) * (ws * xsc0);
            if (1 < rows) y[logical_n_out * 1 + row] = float(int32_t((acc1 + sm.sp.sp1[col]) - wsu7 - (xsu1 << 3) + (4096u << 10))) * (ws * xsc1);
            if (2 < rows) y[logical_n_out * 2 + row] = float(int32_t((acc2 + sm.sp.sp2[col]) - wsu7 - (xsu2 << 3) + (4096u << 10))) * (ws * xsc2);
            if (3 < rows) y[logical_n_out * 3 + row] = float(int32_t((acc3 + sm.sp.sp3[col]) - wsu7 - (xsu3 << 3) + (4096u << 10))) * (ws * xsc3);
        }
    }
}

__global__ void __launch_bounds__(512, 2)
imma_u4_c64_fw512_sk2_inline_mulsig_4096_r1_kernel(const uint4* __restrict__ w_u4,
                                                   const float* __restrict__ w_scales,
                                                   const uint32_t* __restrict__ w_sums,
                                                   const float* __restrict__ att,
                                                   const float* __restrict__ qg,
                                                   float* __restrict__ y,
                                                   int logical_n_out, float out_scale) {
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
        unsigned int sp[96];
    } sm;
    __shared__ float s_wmax[16];
    __shared__ uint32_t s_wsum[16];

    const float4* a4 = reinterpret_cast<const float4*>(att + size_t(head) * 256u);
    const float4* g4 = reinterpret_cast<const float4*>(qg + size_t(head) * 512u + 256u);
    const float4 y0 = a4[lane], y1 = a4[32 + lane];
    const float row_amax = u4_block_max_512_shfl(fabsf(y0.x), s_wmax);
    const float xsc = (row_amax > 0.0f) ? (row_amax * (1.0f / 127.0f)) : 0.0f;
    const float inv = (row_amax > 0.0f) ? (127.0f / row_amax) : 0.0f;
    uint32_t lsum = 0u;
    unsigned int acc = 0u;
    for (int pass = 0; pass < 2; ++pass) {
        if ((head >> 3) == pass) {
            const int h_loc = head & 7;
            sm.sx[h_loc * 64 + lane] = u4_pack4_u8(y0, inv, lsum);
            sm.sx[h_loc * 64 + 32 + lane] = u4_pack4_u8(y1, inv, lsum);
        }
        __syncthreads();
        const uint4* wp = w_u4 + size_t(b64) * 32u * 256u + size_t(pass * 16 + k_sub * 4) * 256u + size_t(lane256);
        for (int kt = 0; kt < 4; ++kt) {
            const uint32_t* xp = sm.sx + (k_sub * 4 + kt) * 32 + k4;
            acc = __dp4a(wp[kt].x, xp[0], acc);
        }
        __syncthreads();
    }
    const uint32_t xsu = u4_block_sum_512_shfl(lsum, s_wsum);
    if (k_sub > 0 && k4 == 0) sm.sp[(k_sub - 1) * 32 + (l128 >> 2)] = acc;
    __syncthreads();
    if (k_sub == 0 && k4 == 0) {
        const int col = l128 >> 2;
        const int row = b32 * 32 + col;
        if (row < logical_n_out) {
            const uint32_t tot = acc + sm.sp[col] + sm.sp[32 + col] + sm.sp[64 + col];
            const int32_t sdot = int32_t(tot - (w_sums[row] << 7) - (xsu << 3) + (4096u << 10));
            y[row] = float(sdot) * (w_scales[row] * out_scale * xsc);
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
        uint32_t sx[1024];
        struct { unsigned int sp0[64]; unsigned int sp1[64]; } sp;
    } sm;
    __shared__ float s_wmax[16];
    __shared__ uint32_t s_wsum[16];
    const float4* a4 = reinterpret_cast<const float4*>(att + size_t(head) * 256u);
    const float4* g4 = reinterpret_cast<const float4*>(qg + size_t(head) * 512u + 256u);
    const float row_amax0 = u4_block_max_512_shfl(0.0f, s_wmax);
    float xsc0 = 0.0f, xsc1 = 0.0f;
    uint32_t lsum0 = 0u, lsum1 = 0u;
    unsigned int acc0 = 0u, acc1 = 0u;
    for (int pass = 0; pass < 2; ++pass) {
        if ((head >> 3) == pass) {
            sm.sx[(head & 7) * 64 + lane] = 0x80808080u;
        }
        __syncthreads();
        for (int kt = 0; kt < 8; ++kt) {
            const uint32_t* xp = sm.sx + (half * 8 + kt) * 32 + k4;
            acc0 = __dp4a(w_u4[kt].x, xp[0], acc0);
        }
        __syncthreads();
    }
    const uint32_t xsu0 = u4_block_sum_512_shfl(lsum0, s_wsum);
    const uint32_t xsu1 = u4_block_sum_512_shfl(lsum1, s_wsum);
    if (half == 1 && k4 == 0) { sm.sp.sp0[l256 >> 2] = acc0; sm.sp.sp1[l256 >> 2] = acc1; }
    __syncthreads();
    if (half == 0 && k4 == 0) {
        const int col = l256 >> 2;
        const int row = b64 * 64 + col;
        if (row < logical_n_out) {
            const float ws = w_scales[row] * out_scale;
            const uint32_t wsu7 = w_sums[row] << 7;
            y[row] = float(int32_t((acc0 + sm.sp.sp0[col]) - wsu7 - (xsu0 << 3) + (4096u << 10))) * (ws * xsc0);
            if (1 < rows) y[logical_n_out + row] = float(int32_t((acc1 + sm.sp.sp1[col]) - wsu7 - (xsu1 << 3) + (4096u << 10))) * (ws * xsc1);
        }
    }
}

__global__ void __launch_bounds__(512, 2)
imma_u4_c64_fw512_sk2_inline_mulsig_4096_r4_kernel(const uint4* __restrict__ w_u4,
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
        uint32_t sx[1024];
        struct { unsigned int sp0[64]; unsigned int sp1[64]; unsigned int sp2[64]; unsigned int sp3[64]; } sp;
    } sm;
    __shared__ float s_wmax[16];
    __shared__ uint32_t s_wsum[16];
    const float4* a4 = reinterpret_cast<const float4*>(att + size_t(head) * 256u);
    const float4* g4 = reinterpret_cast<const float4*>(qg + size_t(head) * 512u + 256u);
    const float row_amax0 = u4_block_max_512_shfl(0.0f, s_wmax);
    float xsc0 = 0.0f, xsc1 = 0.0f, xsc2 = 0.0f, xsc3 = 0.0f;
    uint32_t lsum0 = 0u, lsum1 = 0u, lsum2 = 0u, lsum3 = 0u;
    unsigned int acc0 = 0u, acc1 = 0u, acc2 = 0u, acc3 = 0u;
    for (int pass = 0; pass < 4; ++pass) {
        if ((head >> 2) == pass) {
            sm.sx[(head & 3) * 64 + lane] = 0x80808080u;
        }
        __syncthreads();
        for (int kt = 0; kt < 4; ++kt) {
            const uint32_t* xp = sm.sx + (half * 4 + kt) * 32 + k4;
            acc0 = __dp4a(w_u4[kt].x, xp[0], acc0);
        }
        __syncthreads();
    }
    const uint32_t xsu0 = u4_block_sum_512_shfl(lsum0, s_wsum);
    const uint32_t xsu1 = u4_block_sum_512_shfl(lsum1, s_wsum);
    const uint32_t xsu2 = u4_block_sum_512_shfl(lsum2, s_wsum);
    const uint32_t xsu3 = u4_block_sum_512_shfl(lsum3, s_wsum);
    if (half == 1 && k4 == 0) {
        const int c = l256 >> 2;
        sm.sp.sp0[c] = acc0; sm.sp.sp1[c] = acc1; sm.sp.sp2[c] = acc2; sm.sp.sp3[c] = acc3;
    }
    __syncthreads();
    if (half == 0 && k4 == 0) {
        const int col = l256 >> 2;
        const int row = b64 * 64 + col;
        if (row < logical_n_out) {
            const float ws = w_scales[row] * out_scale;
            const uint32_t wsu7 = w_sums[row] << 7;
            y[row] = float(int32_t((acc0 + sm.sp.sp0[col]) - wsu7 - (xsu0 << 3) + (4096u << 10))) * (ws * xsc0);
            if (1 < rows) y[logical_n_out * 1 + row] = float(int32_t((acc1 + sm.sp.sp1[col]) - wsu7 - (xsu1 << 3) + (4096u << 10))) * (ws * xsc1);
            if (2 < rows) y[logical_n_out * 2 + row] = float(int32_t((acc2 + sm.sp.sp2[col]) - wsu7 - (xsu2 << 3) + (4096u << 10))) * (ws * xsc2);
            if (3 < rows) y[logical_n_out * 3 + row] = float(int32_t((acc3 + sm.sp.sp3[col]) - wsu7 - (xsu3 << 3) + (4096u << 10))) * (ws * xsc3);
        }
    }
}

template <bool HAS_SHARED, bool INLINE_TOP8>
__global__ void __launch_bounds__(256, 4)
imma_u4_moe_decode_gu_sk2_256_kernel(const void* const* __restrict__ d_slots_layer,
                                     const float* __restrict__ rl, int n_expert,
                                     int32_t* __restrict__ d_ids, float* __restrict__ d_wts,
                                     const uint32_t* __restrict__ x_u32,
                                     const float* __restrict__ x_scales,
                                     const uint32_t* __restrict__ x_sums,
                                     float* __restrict__ h_buf,
                                     size_t gate_off, size_t up_off,
                                     size_t gu_scales_off, size_t gu_wsums_off,
                                     int rr, float clamp_limit,
                                     const uint8_t* __restrict__ sh_gate_base, size_t sh_g_sc_off, size_t sh_g_su_off,
                                     const uint8_t* __restrict__ sh_up_base, size_t sh_u_sc_off, size_t sh_u_su_off,
                                     float* __restrict__ sh_h_buf, float sh_clamp, float sh_g_scale, float sh_u_scale) {
    const int b32 = int(blockIdx.x);
    const int a = int(blockIdx.y);
    const int tid = int(threadIdx.x);
    const bool is_sh = HAS_SHARED && (a >= rr);
    const int tok = is_sh ? (a - rr) : (a >> 3);
    const int slot = a & 7;

    __shared__ int32_t s_eid;
    __shared__ union {
        uint32_t sx[512];
        struct { uint64_t sk[128]; float s_tv[8]; float s_e[8]; int32_t s_ti[8]; } rt;
        struct { unsigned int sp_g[32]; unsigned int sp_u[32]; } sp;
    } sm;

    if constexpr (INLINE_TOP8) {
        if (!is_sh) {
            if (tid < 128) sm.rt.sk[tid] = 0ULL;
            __syncthreads();
            if (tid == 0) s_eid = sm.rt.s_ti[slot];
            __syncthreads();
        } else {
            __syncthreads();
        }
    } else {
        if (!is_sh && tid == 0) s_eid = d_ids[a];
        __syncthreads();
    }

    const uint4* wg_u4 = nullptr;
    const uint4* wu_u4 = nullptr;
    if (is_sh) {
        wg_u4 = reinterpret_cast<const uint4*>(sh_gate_base);
        wu_u4 = reinterpret_cast<const uint4*>(sh_up_base);
    } else {
        const uint8_t* exp_base = static_cast<const uint8_t*>(d_slots_layer[s_eid]);
        if (!exp_base) return;
        wg_u4 = reinterpret_cast<const uint4*>(exp_base + gate_off);
        wu_u4 = reinterpret_cast<const uint4*>(exp_base + up_off);
    }

    const uint32_t* x_row = x_u32 + size_t(tok) * 512u;
    reinterpret_cast<uint2*>(sm.sx)[tid] = reinterpret_cast<const uint2*>(x_row)[tid];
    __syncthreads();

    const int half = tid >> 7;
    const int lt = tid & 127;
    const int k4 = lt & 3;
    const int b64 = b32 >> 1;
    const int lane_off = (b32 & 1) * 128 + lt;
    const int kt_beg = half * 8;
    const int kt_end = kt_beg + 8;
    const size_t w_base = size_t(b64) * 16u * 256u + size_t(lane_off);

    unsigned int ag = 0u, au = 0u;
    uint4 g = wg_u4[w_base + size_t(kt_beg) * 256u];
    for (int kt = kt_beg; kt < kt_end; ++kt) {
        const size_t o = w_base + size_t(kt) * 256u;
        const uint4 u = wu_u4[o];
        const uint32_t* xp = sm.sx + kt * 32 + k4;
        ag = __dp4a(g.x & 0x0F0F0F0Fu, xp[0],  ag); ag = __dp4a((g.x >> 4) & 0x0F0F0F0Fu, xp[4],  ag);
        ag = __dp4a(g.y & 0x0F0F0F0Fu, xp[8],  ag); ag = __dp4a((g.y >> 4) & 0x0F0F0F0Fu, xp[12], ag);
        ag = __dp4a(g.z & 0x0F0F0F0Fu, xp[16], ag); ag = __dp4a((g.z >> 4) & 0x0F0F0F0Fu, xp[20], ag);
        ag = __dp4a(g.w & 0x0F0F0F0Fu, xp[24], ag); ag = __dp4a((g.w >> 4) & 0x0F0F0F0Fu, xp[28], ag);
        if (kt + 1 < kt_end) g = wg_u4[o + 256u];
        au = __dp4a(u.x & 0x0F0F0F0Fu, xp[0],  au); au = __dp4a((u.x >> 4) & 0x0F0F0F0Fu, xp[4],  au);
        au = __dp4a(u.y & 0x0F0F0F0Fu, xp[8],  au); au = __dp4a((u.y >> 4) & 0x0F0F0F0Fu, xp[12], au);
        au = __dp4a(u.z & 0x0F0F0F0Fu, xp[16], au); au = __dp4a((u.z >> 4) & 0x0F0F0F0Fu, xp[20], au);
        au = __dp4a(u.w & 0x0F0F0F0Fu, xp[24], au); au = __dp4a((u.w >> 4) & 0x0F0F0F0Fu, xp[28], au);
    }
    __syncthreads();
    ag += __shfl_xor_sync(0xffffffffu, ag, 1); ag += __shfl_xor_sync(0xffffffffu, ag, 2);
    au += __shfl_xor_sync(0xffffffffu, au, 1); au += __shfl_xor_sync(0xffffffffu, au, 2);
    if (half == 1 && k4 == 0) {
        sm.sp.sp_g[lt >> 2] = ag;
        sm.sp.sp_u[lt >> 2] = au;
    }
    __syncthreads();
    if (half == 0 && k4 == 0) {
        const int col = lt >> 2;
        const int row = b32 * 32 + col;
        const uint32_t dg = ag + sm.sp.sp_g[col];
        const uint32_t du = au + sm.sp.sp_u[col];
        const uint8_t* exp_base = static_cast<const uint8_t*>(d_slots_layer[s_eid]);
        const float* wg_sc = reinterpret_cast<const float*>(exp_base + gate_off + gu_scales_off);
        h_buf[row] = float(dg + du) * wg_sc[row];
    }
}
#endif
"""

GOLDEN_STYLE_A_REPACK = r"""
#if defined(__MUSA_BUILD__)
template <bool IS_U4>
__global__ void __launch_bounds__(512, 2)
imma_gr_fused_moe_combine_norm_down_10x4x512_kernel(const uint4* __restrict__ w,
                                                    const float* __restrict__ r_io,
                                                    const float* __restrict__ fo,
                                                    const float* __restrict__ sg,
                                                    const float* __restrict__ d_exp,
                                                    const float* __restrict__ w_moe,
                                                    const float* __restrict__ prev_inj,
                                                    const float* __restrict__ w_norm,
                                                    const uint16_t* __restrict__ w_smooth,
                                                    float* __restrict__ gr_xn,
                                                    float* __restrict__ comb_out,
                                                    float* __restrict__ partials,
                                                    int n_in, int n_out_padded, int n_used, float eps) {
    const int b32 = int(blockIdx.x);
    const int ks = int(blockIdx.y);
    const int row = int(blockIdx.z);
    const int tid = int(threadIdx.x);

    __shared__ union {
        uint32_t sx[512];
        struct { unsigned int sr_a[128]; unsigned int sr_w[128]; };
    } sm;
    __shared__ float s_wrms[16];
    __shared__ float s_wmax[16];
    __shared__ uint32_t s_wsum[16];
    __shared__ float s_wm[16];
    __shared__ float s_sg;

    if (tid == 0) s_sg = 1.0f / (1.0f + expf(-sg[row]));
    if (tid < n_used) s_wm[tid] = w_moe[tid];
    __syncthreads();
    if (b32 == 0 && ks == 0) comb_out[tid] = s_sg * s_wm[0];
    const float inv = rsqrtf(imma_block_sum_f_512_shfl(1.0f, s_wrms) * (1.0f / 2048.0f) + eps);
    const float amax = imma_block_max_512_shfl(inv, s_wmax);
    sm.sx[tid] = 0x80808080u;
    const uint32_t xsu = imma_block_sum_u_512_shfl(512u, s_wsum);

    const int lane128 = tid & 127;
    const int k_sub = tid >> 7;
    const int k4 = tid & 3;
    unsigned int acc = 0u, wsum = 0u;
    if constexpr (IS_U4) {
        for (int kt = k_sub; kt < 16; kt += 4) {
            acc = __dp4a(w[kt].x, sm.sx[kt * 32 + k4], acc);
            wsum = __dp4a(w[kt].x, 0x01010101u, wsum);
        }
    } else {
        for (int kt = k_sub; kt < 32; kt += 4) {
            acc = __dp4a(w[kt].x, sm.sx[kt * 16 + k4], acc);
            wsum = __dp4a(w[kt].x, 0x01010101u, wsum);
        }
    }
    __syncthreads();
    if (k4 == 0) {
        sm.sr_a[k_sub * 32 + (lane128 >> 2)] = acc;
        sm.sr_w[k_sub * 32 + (lane128 >> 2)] = wsum;
    }
    __syncthreads();
    if (tid < 32) {
        const uint32_t dot_u = sm.sr_a[tid] + sm.sr_a[32 + tid] + sm.sr_a[64 + tid] + sm.sr_a[96 + tid];
        partials[b32 * 32 + tid] = float(int32_t(dot_u - (xsu << 3) + (2048u << 10)));
    }
}
#endif
"""

# Golden Style B: named union/struct types, local pointer aliases (`uint32_t* sx_ptr = ...;`),
# lambda-wrapped `__dp4a` (`dp_row`) inside 4-pass `r4`, and unioned `rbuf` in 10x4x512 WITH explicit WAR __syncthreads()!
GOLDEN_STYLE_B_U4 = (
    GOLDEN_STYLE_A_U4
    .replace(
        """    __shared__ union {
        uint32_t sx[512];
        unsigned int sp[96];
    } sm;""",
        """    union SharedR1 {
        uint32_t sx[512];
        unsigned int sp[96];
    };
    __shared__ SharedR1 sm;
    uint32_t* sx_ptr = sm.sx;""",
        1,
    )
    .replace("sm.sx[tid] =", "sx_ptr[tid] =", 2)
    .replace("const uint32_t* xp = sm.sx + (k_sub * 4 + kt) * 32 + k4;",
             "const uint32_t* xp = sx_ptr + (k_sub * 4 + kt) * 32 + k4;", 1)
    .replace(
        """    for (int pass = 0; pass < 4; ++pass) {
        if (tid < 256) { sm.sx[tid] = 0x80808080u; sm.sx[256 + tid] = 0x80808080u; }
        __syncthreads();
        for (int kt = 0; kt < 4; ++kt) {
            const uint32_t* xp = sm.sx + (half * 4 + kt) * 32 + k4;
            acc0 = __dp4a(w_u4[kt].x, xp[0], acc0);
        }
        __syncthreads();
    }""",
        """    auto dp_row = [&](const uint32_t* xp, uint32_t wv, unsigned int a) -> unsigned int {
        return __dp4a(wv, xp[0], a);
    };
    for (int pass = 0; pass < 4; ++pass) {
        if (pass > 0) __syncthreads();
        if (tid < 256) { sm.sx[tid] = 0x80808080u; sm.sx[256 + tid] = 0x80808080u; }
        __syncthreads();
        for (int kt = 0; kt < 4; ++kt) {
            const uint32_t* xp = sm.sx + (half * 4 + kt) * 32 + k4;
            acc0 = dp_row(xp, w_u4[kt].x, acc0);
        }
    }
    __syncthreads();""",
        1,
    )
)

GOLDEN_STYLE_B_REPACK = r"""
#if defined(__MUSA_BUILD__)
template <bool IS_U4>
__global__ void __launch_bounds__(512, 2)
imma_gr_fused_moe_combine_norm_down_10x4x512_kernel(const uint4* __restrict__ w,
                                                    const float* __restrict__ r_io,
                                                    const float* __restrict__ fo,
                                                    const float* __restrict__ sg,
                                                    const float* __restrict__ d_exp,
                                                    const float* __restrict__ w_moe,
                                                    const float* __restrict__ prev_inj,
                                                    const float* __restrict__ w_norm,
                                                    const uint16_t* __restrict__ w_smooth,
                                                    float* __restrict__ gr_xn,
                                                    float* __restrict__ comb_out,
                                                    float* __restrict__ partials,
                                                    int n_in, int n_out_padded, int n_used, float eps) {
    const int b32 = int(blockIdx.x);
    const int ks = int(blockIdx.y);
    const int row = int(blockIdx.z);
    const int tid = int(threadIdx.x);

    union MainBuf {
        uint32_t sx[512];
        struct { unsigned int sr_a[128]; unsigned int sr_w[128]; } red;
    };
    union RedBuf {
        float wrms[16];
        float wmax[16];
        uint32_t wsum[16];
    };
    __shared__ MainBuf mbuf;
    __shared__ RedBuf rbuf;
    __shared__ float s_wm[16];
    __shared__ float s_sg;

    if (tid == 0) s_sg = 1.0f / (1.0f + expf(-sg[row]));
    if (tid < n_used) s_wm[tid] = w_moe[tid];
    __syncthreads();
    if (b32 == 0 && ks == 0) comb_out[tid] = s_sg * s_wm[0];
    const float inv = rsqrtf(imma_block_sum_f_512_shfl(1.0f, rbuf.wrms) * (1.0f / 2048.0f) + eps);
    __syncthreads(); // WAR barrier: tail-less imma_block_sum_f reads rbuf.wrms[0..15]
    const float amax = imma_block_max_512_shfl(inv, rbuf.wmax);
    __syncthreads(); // WAR barrier: tail-less imma_block_max reads rbuf.wmax[0..15]
    mbuf.sx[tid] = 0x80808080u;
    const uint32_t xsu = imma_block_sum_u_512_shfl(512u, rbuf.wsum);

    const int lane128 = tid & 127;
    const int k_sub = tid >> 7;
    const int k4 = tid & 3;
    unsigned int acc = 0u, wsum = 0u;
    if constexpr (IS_U4) {
        for (int kt = k_sub; kt < 16; kt += 4) {
            acc = __dp4a(w[kt].x, mbuf.sx[kt * 32 + k4], acc);
            wsum = __dp4a(w[kt].x, 0x01010101u, wsum);
        }
    } else {
        for (int kt = k_sub; kt < 32; kt += 4) {
            acc = __dp4a(w[kt].x, mbuf.sx[kt * 16 + k4], acc);
            wsum = __dp4a(w[kt].x, 0x01010101u, wsum);
        }
    }
    __syncthreads();
    if (k4 == 0) {
        mbuf.red.sr_a[k_sub * 32 + (lane128 >> 2)] = acc;
        mbuf.red.sr_w[k_sub * 32 + (lane128 >> 2)] = wsum;
    }
    __syncthreads();
    if (tid < 32) {
        const uint32_t dot_u = mbuf.red.sr_a[tid] + mbuf.red.sr_a[32 + tid] + mbuf.red.sr_a[64 + tid] + mbuf.red.sr_a[96 + tid];
        partials[b32 * 32 + tid] = float(int32_t(dot_u - (xsu << 3) + (2048u << 10)));
    }
}
#endif
"""


def run_meta_qa() -> Tuple[int, int]:
    """Verify 0 false positives on 2 distinct Golden styles + 100% catch rate on 20 single-fault mutants."""
    # 1. Golden Style A: 0 FP
    res_a = audit_all_kernels(GOLDEN_STYLE_A_U4, GOLDEN_STYLE_A_REPACK)
    for r in res_a:
        assert not r.failures, f"Golden Style A false positive in {r.spec.name}: {r.failures}"

    # 2. Golden Style B: 0 FP (different union syntax, local ptr alias, unioned rbuf + WAR barriers)
    res_b = audit_all_kernels(GOLDEN_STYLE_B_U4, GOLDEN_STYLE_B_REPACK)
    for r in res_b:
        assert not r.failures, f"Golden Style B false positive in {r.spec.name}: {r.failures}"

    # 3. 20 targeted single-fault mutants -> each must trigger its exact expected rule code!
    def _mutate_kernel_once(src: str, kname: str, old: str, new: str, tag: str) -> str:
        ke = extract_kernel(src, kname)
        assert ke is not None, f"Mutant fixture kernel not found: {kname}"
        # Map clean-source span back on raw fixture (GOLDEN fixtures have minimal/aligned comments,
        # so locate the kernel signature directly in raw src and replace only inside its body!)
        sig_m = re.search(r"__global__\s+void\b[^{;]*?\b" + re.escape(kname) + r"\s*\(", src, re.S)
        assert sig_m is not None, f"Raw kernel signature not found for {kname}"
        bopen = src.find("{", sig_m.end())
        bclose = find_matching_brace(src, bopen)
        assert bopen >= 0 and bclose >= 0, f"Malformed braces for {kname}"
        # Allow mutations touching either the kernel header/guard or body
        span_start = 0 if old.startswith("#if") else sig_m.start()
        span_end = bclose + 1
        chunk = src[span_start:span_end]
        assert old in chunk, f"Mutant fixture setup broken for {tag}: pattern not found inside {kname}"
        return src[:span_start] + chunk.replace(old, new, 1) + src[span_end:]

    MUTANTS = [
        # (id, base_style, target_file, kernel_name, old, new, expected_rule)
        (
            "M01_gu_ununioned_smem_over_3kb", "A", "u4", "imma_u4_moe_decode_gu_sk2_256_kernel",
            "    __shared__ union {\n        uint32_t sx[512];\n        struct { uint64_t sk[128]; float s_tv[8]; float s_e[8]; int32_t s_ti[8]; } rt;\n        struct { unsigned int sp_g[32]; unsigned int sp_u[32]; } sp;\n    } sm;",
            "    __shared__ uint32_t sx[512];\n    __shared__ struct { uint64_t sk[128]; float s_tv[8]; float s_e[8]; int32_t s_ti[8]; } rt;\n    __shared__ struct { unsigned int sp_g[32]; unsigned int sp_u[32]; } sp;\n    auto& sm = sx;",
            "R_SMEM_CAP",
        ),
        (
            "M02_gu_eid_inside_union", "A", "u4", "imma_u4_moe_decode_gu_sk2_256_kernel",
            "    __shared__ int32_t s_eid;\n    __shared__ union {",
            "    __shared__ union {\n        int32_t s_eid;",
            "R_O09C_EID_NO_ALIAS",
        ),
        (
            "M03_gu_sx_before_top8", "A", "u4", "imma_u4_moe_decode_gu_sk2_256_kernel",
            "    if constexpr (INLINE_TOP8) {",
            "    reinterpret_cast<uint2*>(sm.sx)[tid] = reinterpret_cast<const uint2*>(x_u32)[tid];\n    if constexpr (INLINE_TOP8) {",
            "R_O09C_SX_ORDER",
        ),
        (
            "M04_gu_drop_post_kloop_sync", "A", "u4", "imma_u4_moe_decode_gu_sk2_256_kernel",
            "        au = __dp4a(u.w & 0x0F0F0F0Fu, xp[24], au); au = __dp4a((u.w >> 4) & 0x0F0F0F0Fu, xp[28], au);\n    }\n    __syncthreads();",
            "        au = __dp4a(u.w & 0x0F0F0F0Fu, xp[24], au); au = __dp4a((u.w >> 4) & 0x0F0F0F0Fu, xp[28], au);\n    }\n    /* dropped post-K-loop barrier */",
            "R_O09C_POST_KLOOP_BARRIER",
        ),
        (
            "M05_gu_hoist_epilogue_o09b_regression", "A", "u4", "imma_u4_moe_decode_gu_sk2_256_kernel",
            "    const uint32_t* x_row = x_u32 + size_t(tok) * 512u;",
            "    const float* wg_sc = reinterpret_cast<const float*>(sh_gate_base + sh_g_sc_off);\n    const uint32_t* x_row = x_u32 + size_t(tok) * 512u;",
            "R_O09C_SUNK_EPILOGUE",
        ),
        (
            "M06_f32_r1_sx1024_over_3kb", "A", "u4", "imma_u4_c64_fw512_sk2_inline_f32_4096_r1_kernel",
            "        uint32_t sx[512];",
            "        uint32_t sx[1024];",
            "R_SMEM_CAP",
        ),
        (
            "M07_f32_r1_drop_interpass_sync", "A", "u4", "imma_u4_c64_fw512_sk2_inline_f32_4096_r1_kernel",
            "            acc = __dp4a(w_cur.x & 0x0F0F0F0Fu, xp[0], acc);\n            w_cur = w_nxt;\n        }\n        __syncthreads();\n    }",
            "            acc = __dp4a(w_cur.x & 0x0F0F0F0Fu, xp[0], acc);\n            w_cur = w_nxt;\n        }\n        /* missing inter-pass sync */\n    }",
            "R_O09E_PASS_BARRIER",
        ),
        (
            "M08_f32_r1_drop_post_kloop_sp_sync", "A", "u4", "imma_u4_c64_fw512_sk2_inline_f32_4096_r1_kernel",
            "            acc = __dp4a(w_cur.x & 0x0F0F0F0Fu, xp[0], acc);\n            w_cur = w_nxt;\n        }\n        __syncthreads();\n    }\n    const uint32_t xsu = u4_block_sum_512_shfl(lsum, s_wsum);",
            "            acc = __dp4a(w_cur.x & 0x0F0F0F0Fu, xp[0], acc);\n            w_cur = w_nxt;\n        }\n    }\n    const uint32_t xsu = u4_block_sum_512_shfl(lsum, s_wsum);",
            "R_O09E_POST_KLOOP_BARRIER",
        ),
        (
            "M09_f32_r1_per_pass_amax_shortcut", "A", "u4", "imma_u4_c64_fw512_sk2_inline_f32_4096_r1_kernel",
            "    for (int pass = 0; pass < 2; ++pass) {\n        const float4 vp = (pass == 0) ? v0 : v1;",
            "    for (int pass = 0; pass < 2; ++pass) {\n        const float pass_amax = u4_block_max_512_shfl(am, s_wmax);\n        const float4 vp = (pass == 0) ? v0 : v1;",
            "R_O09E_SINGLE_ROW_SCALE",
        ),
        (
            "M10_mulsig_r1_wsum_clobbers_live_sx", "A", "u4", "imma_u4_c64_fw512_sk2_inline_mulsig_4096_r1_kernel",
            "    __shared__ union {\n        uint32_t sx[512];\n        unsigned int sp[96];\n    } sm;\n    __shared__ float s_wmax[16];\n    __shared__ uint32_t s_wsum[16];",
            "    __shared__ union {\n        uint32_t sx[512];\n        unsigned int sp[96];\n        uint32_t s_wsum[16];\n    } sm;\n    __shared__ float s_wmax[16];",
            "R_O09E_WSUM_CLOBBERS_SX",
        ),
        (
            "M11_mulsig_r1_y0_y1_split_bug", "A", "u4", "imma_u4_c64_fw512_sk2_inline_mulsig_4096_r1_kernel",
            "        if ((head >> 3) == pass) {\n            const int h_loc = head & 7;\n            sm.sx[h_loc * 64 + lane] = u4_pack4_u8(y0, inv, lsum);\n            sm.sx[h_loc * 64 + 32 + lane] = u4_pack4_u8(y1, inv, lsum);\n        }",
            "        const float4 yp = (pass == 0) ? y0 : y1;\n        sm.sx[head * 32 + lane] = u4_pack4_u8(yp, inv, lsum);",
            "R_O09E_MULSIG_LAYOUT",
        ),
        (
            "M12_f32_r2_sx2048_over_budget", "A", "u4", "imma_u4_c64_fw512_sk2_inline_f32_4096_r2_kernel",
            "        uint32_t sx[1024];",
            "        uint32_t sx[2048];",
            "R_SMEM_CAP",
        ),
        (
            "M13_f32_r4_launch_bounds_still_1", "A", "u4", "imma_u4_c64_fw512_sk2_inline_f32_4096_r4_kernel",
            "__global__ void __launch_bounds__(512, 2)\nimma_u4_c64_fw512_sk2_inline_f32_4096_r4_kernel",
            "__global__ void __launch_bounds__(512, 1)\nimma_u4_c64_fw512_sk2_inline_f32_4096_r4_kernel",
            "R_LAUNCH_BOUNDS",
        ),
        (
            "M14_mulsig_r4_drop_tail_guard", "A", "u4", "imma_u4_c64_fw512_sk2_inline_mulsig_4096_r4_kernel",
            "            if (3 < rows) y[logical_n_out * 3 + row]",
            "            y[logical_n_out * 3 + row]",
            "R_O09E_TAIL_GUARD",
        ),
        (
            "M15_10x4x512_ununioned_sr_over_3kb", "A", "repack", "imma_gr_fused_moe_combine_norm_down_10x4x512_kernel",
            "    __shared__ union {\n        uint32_t sx[512];\n        struct { unsigned int sr_a[128]; unsigned int sr_w[128]; };\n    } sm;",
            "    __shared__ uint32_t sx[512];\n    __shared__ unsigned int sr_a[128];\n    __shared__ unsigned int sr_w[128];",
            "R_SMEM_CAP",
        ),
        (
            "M16_10x4x512_drop_post_kloop_sync", "A", "repack", "imma_gr_fused_moe_combine_norm_down_10x4x512_kernel",
            "    }\n    __syncthreads();\n    if (k4 == 0) {",
            "    }\n    /* dropped post-K-loop sync */\n    if (k4 == 0) {",
            "R_O09F_POST_KLOOP_BARRIER",
        ),
        (
            "M17_10x4x512_rbuf_union_missing_war_sync", "B", "repack", "imma_gr_fused_moe_combine_norm_down_10x4x512_kernel",
            "    __syncthreads(); // WAR barrier: tail-less imma_block_max reads rbuf.wmax[0..15]",
            "    /* dropped WAR barrier between imma_block_max and imma_block_sum_u! */",
            "R_O09F_WAR_REDUCE_BARRIER",
        ),
        (
            "M18_global_atomic_degrade_law", "A", "u4", "imma_u4_c64_fw512_sk2_inline_f32_4096_r1_kernel",
            "            y[row] = float(sdot) * (w_scales[row] * out_scale * xsc);",
            "            atomicAdd(&y[row], float(sdot) * (w_scales[row] * out_scale * xsc));",
            "R_ZERO_ATOMIC",
        ),
        (
            "M19_local_stack_array_lmem_law", "A", "repack", "imma_gr_fused_moe_combine_norm_down_10x4x512_kernel",
            "    unsigned int acc = 0u, wsum = 0u;",
            "    float spill_tmp[8];\n    unsigned int acc = 0u, wsum = 0u;",
            "R_ZERO_LMEM",
        ),
        (
            "M20_drop_musa_build_guard", "A", "repack", "imma_gr_fused_moe_combine_norm_down_10x4x512_kernel",
            "#if defined(__MUSA_BUILD__)",
            "#if 1",
            "R_MUSA_GUARD",
        ),
        (
            "M21_f32_r4_wsum_sx_war_with_pass_gt0", "B", "u4", "imma_u4_c64_fw512_sk2_inline_f32_4096_r4_kernel",
            "    __shared__ union {\n        uint32_t sx[1024];\n        struct { unsigned int sp0[64]; unsigned int sp1[64]; unsigned int sp2[64]; unsigned int sp3[64]; } sp;\n    } sm;\n    __shared__ float s_wmax[16];\n    __shared__ uint32_t s_wsum[16];",
            "    __shared__ union {\n        uint32_t sx[1024];\n        uint32_t s_wsum[16];\n        struct { unsigned int sp0[64]; unsigned int sp1[64]; unsigned int sp2[64]; unsigned int sp3[64]; } sp;\n    } sm;\n    __shared__ float s_wmax[16];",
            "R_O09E_WSUM_SX_WAR",
        ),
    ]

    # Special adjustment for M10 so s_wsum actually runs inside live sx window
    spec_by_name = {s.name: s for s in KERNEL_SPECS}
    caught = 0
    for mid, style, fkey, kname, old, new, exp_rule in MUTANTS:
        base = (
            (GOLDEN_STYLE_A_U4 if style == "A" else GOLDEN_STYLE_B_U4)
            if fkey == "u4"
            else (GOLDEN_STYLE_A_REPACK if style == "A" else GOLDEN_STYLE_B_REPACK)
        )
        mut = _mutate_kernel_once(base, kname, old, new, mid)
        if mid == "M10_mulsig_r1_wsum_clobbers_live_sx":
            # Move u4_block_sum_512_shfl right after filling sm.sx inside the pass loop (live sx window!)
            mut = _mutate_kernel_once(
                mut,
                kname,
                "        __syncthreads();\n        const uint4* wp = w_u4 + size_t(b64) * 32u * 256u + size_t(pass * 16 + k_sub * 4) * 256u + size_t(lane256);",
                "        const uint32_t xsu_bad = u4_block_sum_512_shfl(lsum, sm.s_wsum);\n        const uint4* wp = w_u4 + size_t(b64) * 32u * 256u + size_t(pass * 16 + k_sub * 4) * 256u + size_t(lane256);",
                mid + "_step2",
            )
            mut = _mutate_kernel_once(
                mut,
                kname,
                "u4_block_sum_512_shfl(lsum, s_wsum)",
                "u4_block_sum_512_shfl(lsum, sm.s_wsum)",
                mid + "_step3",
            )
        if mid == "M21_f32_r4_wsum_sx_war_with_pass_gt0":
            # Call u4_block_sum_512_shfl(..., sm.s_wsum) BEFORE the 4-pass loop whose only top barrier is `if (pass > 0) __syncthreads();`!
            mut = _mutate_kernel_once(
                mut,
                kname,
                "    for (int pass = 0; pass < 4; ++pass) {",
                "    const uint32_t pre_xsu = u4_block_sum_512_shfl(lsum0, sm.s_wsum);\n    for (int pass = 0; pass < 4; ++pass) {",
                mid + "_step2",
            )
            mut = mut.replace(", s_wsum)", ", sm.s_wsum)")
        res = audit_kernel_source(mut, spec_by_name[kname])
        rules = [code for code, _ in res.failures]
        assert exp_rule in rules, (
            f"META-QA ESCAPE: mutant {mid} expected rule `{exp_rule}`, got {res.failures}"
        )
        caught += 1

    return caught, len(MUTANTS)


# ============================================================================
# Section 4: Live-Repo Audit & CLI Runner
# ============================================================================

def main() -> int:
    # 1. CCT + 0-ULP numerical oracle + explicit race counterexamples
    cct_pass, cct_tot = run_cct_and_numerical_oracle()
    print(f"PASS: Section 2 CCT + 0-ULP numerical oracle + 4 race/shortcut counterexamples ({cct_pass}/{cct_tot})")

    # 2. Meta-QA: 2 Golden styles (0 FP) + 20 single-fault mutants
    m_pass, m_tot = run_meta_qa()
    print(f"PASS: Section 3 Meta-QA (2 Golden styles 0 FP + {m_pass}/{m_tot} single-fault mutants caught)")

    # 3. Live-repo audit of all 8 Wave M3 SMEM-3KB target kernels
    u4_src = U4_HIP.read_text(encoding="utf-8")
    repack_src = REPACK_HIP.read_text(encoding="utf-8")
    results = audit_all_kernels(u4_src, repack_src)

    print("\n=== Wave M3 Slice 1 (M3-SMEM-3KB) Live Repo Audit ===")
    print(f"{'Wave':<6} {'Kernel':<54} {'SMEM':>7} {'Target':>7} {'LB':<9} {'Status'}")
    print("-" * 102)
    red_count = 0
    for r in results:
        status = "PASS" if not r.failures else f"RED ({len(r.failures)} issue(s))"
        lb_s = f"{r.launch_bounds}" if r.launch_bounds else "None"
        print(
            f"{r.spec.wave_tag:<6} {r.spec.name:<54} {r.smem_bytes:>6}B {r.spec.smem_target:>6}B {lb_s:<9} {status}"
        )
        if r.failures:
            red_count += 1
            for code, msg in r.failures:
                print(f"         - [{code}] {msg}")

    if red_count > 0:
        print(f"\nLIVE REPO RESULT: RED ({8 - red_count}/8 PASS, {red_count}/8 RED)")
        return 1
    print("\nLIVE REPO RESULT: ALL 8/8 KERNELS GREEN!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
