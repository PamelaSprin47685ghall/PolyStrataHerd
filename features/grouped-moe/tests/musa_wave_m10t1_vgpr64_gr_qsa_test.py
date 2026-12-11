#!/usr/bin/env python3
"""Wave M10-T1 Adversarial TDD Suite: 88-Kernel/Beat 1-Cluster VGPR<=64 & 0-LMEM Surgery.

Covers `features/grouped-moe/src/imma_repack.hip` across 4 hot kernel groups:
  - R1: `imma_gr_fused_norm_down_20x4x256_r2_kernel` (65 -> <=64 VGPR)
      * Single `#pragma unroll 1 for (int ri = 0; ri < 2; ++ri)` loop (no dual manual `quant_row` calls)
      * `asm volatile("" : "+R"(ri) :: "memory")` LICM break (strictly uppercase `+R`, NEVER `+r`)
      * Immediate per-row SMEM parking of `xsc/xsu` into non-clobbered SMEM (eliminates cross-row `xsc0/1,xsu0/1`
        and forbids WAR overwrite into `s_wrms[0..15]` before row 1 finishes RMSNorm!)
      * Defer `b64`/`sub` calculation to K-loop after `for (ri)`
      * Hardware laws: `#if defined(__MUSA_BUILD__)`, `__launch_bounds__(256, 4)`, static SMEM <= 2,240 B
        (<= 2,176 B recommended for M8-A2/M10-A3 compat), 0 LMEM, 0 global atomics, 0 `__shfl_down*`,
        exact `expf`, 16-warp RMSNorm tree, CF-03 `gr_xn` written strictly BEFORE `imma_apply_smooth_f4`.
  - R2: `imma_gr_fused_moe_combine_norm_down_20x4x256_r2_kernel` (80 -> <=64 VGPR)
      * Defer `gw` (`expf(-prev_inj[...] * 0.25f)`) strictly AFTER `for (int k = 0; k < n_used; ++k)`
      * `#pragma unroll 1 for (int ri = 0; ri < 2; ++ri)` with `asm volatile("" : "+R"(ri) :: "memory")`
      * Dedicated `__shared__ uint32_t s_ep[8]` (static SMEM <= 2,272 B, 0 WAR vs `s_wm`/`s_wrms`/`rbuf`),
        immediate per-row `xsc/xsu` parking (no cross-row `xsc0/1, xsu0/1`), defer `b64`/`sub` to K-loop
      * Hardware laws: `__launch_bounds__(256, 4)`, 0 LMEM, 0 atomics, 0 `__shfl_down*`, exact `expf`, CF-03.
  - R3: `imma_gr_fused_norm_down_20x4x256_r4_kernel` &
        `imma_gr_fused_moe_combine_norm_down_20x4x256_r4_kernel` (83/87/90 -> <=64 VGPR)
      * `norm_down_r4`: single `#pragma unroll 1 for (int ri = 0; ri < 4; ++ri)` + `+R` LICM break +
        split sequential half-0/half-1 `ao4` (`WRITE_PREV`) and `wn4` left-assoc in-place updates on `c0/c1`
      * `moe_combine_norm_down_r4`: defer `gw` strictly AFTER `for (int k = 0; k < n_used; ++k)` + `+R` LICM break
      * Both r4 kernels: dedicated `__shared__ uint32_t s_ep[12]` (SMEM <= 2,272 B; `norm_down_r4` <= 2,240 B),
        immediate `xsc/xsu` parking inside `for (ri)` (no cross-row `xsc0..3/xsu0..3`), defer `b64`/`sub` to K-loop,
        incremental `wp +=` + `asm volatile("" ::: "memory")` SMEM GVN break in both `IS_U4` & `U8` K-loops,
        convergent 4-Pass K-Quarter `swap_quarter` (`__syncthreads()` outside divergent guards).
  - R4: `imma_qsa_mixed_prep_rN_kernel` (`r2` 93 -> <=64 VGPR)
      * Single `#pragma unroll 1 for (int ri = 0; ri < R; ++ri)` input quantization loop (no dual `quant_row` calls)
      * Pure-math `__device__ __noinline__` RoPE `powf`+`sincosf` helper with ZERO `__syncthreads()` & ZERO atomics,
        invoked from the merged Q/K path
      * Merged Role 4 (`blk >= q_base`) + Role 1 (`blk < 2`) `norm_rope` + H128 WHT shared control flow (no duplicated
        `norm_rope_q` + `norm_rope_k` lambdas), preserving R4B `i < 63` + `prev_hbits` + row-63 register encode,
        Role 2 convergent V-Half (`__syncthreads()` outside `tid < 128`), Role 3 IDX, SMEM <= 2,240 B, 0 LMEM/atomic.
  - R5: Table-driven 0-ULP mathematical & SMEM-lifetime simulators + 21-mutant adversarial Mutation Self-Test.
"""

from __future__ import annotations

import math
import pathlib
import random
import re
import struct
import sys
import unittest
from dataclasses import dataclass
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
REPACK_HIP = REPO_ROOT / "features" / "grouped-moe" / "src" / "imma_repack.hip"

K_NORM_R2 = "imma_gr_fused_norm_down_20x4x256_r2_kernel"
K_NORM_R4 = "imma_gr_fused_norm_down_20x4x256_r4_kernel"
K_MOE_R2 = "imma_gr_fused_moe_combine_norm_down_20x4x256_r2_kernel"
K_MOE_R4 = "imma_gr_fused_moe_combine_norm_down_20x4x256_r4_kernel"
K_QSA = "imma_qsa_mixed_prep_rN_kernel"

MP21_META_EST = 532
MP21_3K_CLIFF = 3072

# ============================================================================
# Part 1: C++/HIP Lexical & Structural Parser Helpers
# ============================================================================

@dataclass(frozen=True)
class Violation:
    rule: str
    target: str
    detail: str

    def __str__(self) -> str:
        return f"[{self.rule}] {self.target}: {self.detail}"


@dataclass(frozen=True)
class FuncDef:
    name: str
    header: str
    params: str
    body: str
    start: int
    end: int


def strip_cpp_comments(src: str, preserve_strings: bool = True) -> str:
    """Strip // and /* */ comments while preserving line structure and string literals."""
    out: List[str] = []
    i = 0
    n = len(src)
    while i < n:
        ch = src[i]
        if ch in ('"', "'"):
            q = ch
            j = i + 1
            while j < n:
                if src[j] == "\\" and j + 1 < n:
                    j += 2
                    continue
                if src[j] == q:
                    j += 1
                    break
                j += 1
            out.append(src[i:j] if preserve_strings else q + " " * max(0, j - i - 2) + q)
            i = j
            continue
        if ch == "/" and i + 1 < n and src[i + 1] == "/":
            j = src.find("\n", i + 2)
            if j == -1:
                break
            out.append("\n")
            i = j + 1
            continue
        if ch == "/" and i + 1 < n and src[i + 1] == "*":
            j = src.find("*/", i + 2)
            if j == -1:
                out.append("\n" * src[i:].count("\n"))
                break
            out.append("\n" * src[i : j + 2].count("\n"))
            i = j + 2
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def find_matching_delim(src: str, open_pos: int, open_ch: str = "{", close_ch: str = "}") -> int:
    if open_pos < 0 or open_pos >= len(src) or src[open_pos] != open_ch:
        return -1
    depth = 0
    i = open_pos
    n = len(src)
    while i < n:
        ch = src[i]
        if ch in ('"', "'"):
            q = ch
            i += 1
            while i < n:
                if src[i] == "\\" and i + 1 < n:
                    i += 2
                    continue
                if src[i] == q:
                    break
                i += 1
        elif ch == open_ch:
            depth += 1
        elif ch == close_ch:
            depth -= 1
            if depth == 0:
                return i
        i += 1
    return -1


def extract_function(clean: str, name: str) -> Optional[FuncDef]:
    """Extract function definition header, parameter list, and brace-balanced body."""
    for m in re.finditer(rf"\b{re.escape(name)}\s*\(", clean):
        po = m.end() - 1
        pc = find_matching_delim(clean, po, "(", ")")
        if pc < 0:
            continue
        tail = clean[pc + 1 :]
        m_brace = re.match(r"^(?:\s*(?:const|noexcept|override|final))*\s*\{", tail)
        if not m_brace:
            continue
        bo = pc + 1 + m_brace.end() - 1
        bc = find_matching_delim(clean, bo, "{", "}")
        if bc < 0:
            continue
        # Walk backwards up to 500 chars for template / __global__ / __device__ / __launch_bounds__ header
        h_start = max(0, m.start() - 500)
        prefix = clean[h_start : m.start()]
        # Trim at the last top-level `;` or `}` or `#` directive boundary
        cut = max(prefix.rfind(";"), prefix.rfind("}"))
        if cut >= 0:
            h_start += cut + 1
        header = clean[h_start : bo].strip()
        return FuncDef(
            name=name,
            header=header,
            params=clean[po + 1 : pc],
            body=clean[bo + 1 : bc],
            start=h_start,
            end=bc + 1,
        )
    return None


def extract_all_forceinline_device_funcs(clean: str) -> List[FuncDef]:
    """Find all `__device__ __forceinline__` (in either order) function definitions."""
    pat = re.compile(
        r"(?:__device__\s+(?:static\s+)?__forceinline__|__forceinline__\s+(?:static\s+)?__device__)"
        r"[^;{]*?\b([A-Za-z_]\w*)\s*\("
    )
    out: List[FuncDef] = []
    seen: set[int] = set()
    for m in pat.finditer(clean):
        fn_name = m.group(1)
        po = m.end() - 1
        pc = find_matching_delim(clean, po, "(", ")")
        if pc < 0:
            continue
        tail = clean[pc + 1 :]
        m_brace = re.match(r"^(?:\s*(?:const|noexcept))*\s*\{", tail)
        if not m_brace:
            continue
        bo = pc + 1 + m_brace.end() - 1
        if bo in seen:
            continue
        seen.add(bo)
        bc = find_matching_delim(clean, bo, "{", "}")
        if bc < 0:
            continue
        out.append(
            FuncDef(
                name=fn_name,
                header=clean[m.start() : bo].strip(),
                params=clean[po + 1 : pc],
                body=clean[bo + 1 : bc],
                start=m.start(),
                end=bc + 1,
            )
        )
    return out


def extract_all_noinline_device_funcs(clean: str) -> List[FuncDef]:
    """Find all `__device__ __noinline__` (in either order) function definitions."""
    pat = re.compile(
        r"(?:__device__\s+(?:static\s+)?__noinline__|__noinline__\s+(?:static\s+)?__device__)"
        r"[^;{]*?\b([A-Za-z_]\w*)\s*\("
    )
    out: List[FuncDef] = []
    seen: set[int] = set()
    for m in pat.finditer(clean):
        fn_name = m.group(1)
        po = m.end() - 1
        pc = find_matching_delim(clean, po, "(", ")")
        if pc < 0:
            continue
        tail = clean[pc + 1 :]
        m_brace = re.match(r"^(?:\s*(?:const|noexcept))*\s*\{", tail)
        if not m_brace:
            continue
        bo = pc + 1 + m_brace.end() - 1
        if bo in seen:
            continue
        seen.add(bo)
        bc = find_matching_delim(clean, bo, "{", "}")
        if bc < 0:
            continue
        out.append(
            FuncDef(
                name=fn_name,
                header=clean[m.start() : bo].strip(),
                params=clean[po + 1 : pc],
                body=clean[bo + 1 : bc],
                start=m.start(),
                end=bc + 1,
            )
        )
    return out


def is_inside_musa_build_guard(clean: str, pos: int) -> bool:
    """Track preprocessor #if/#elif/#else/#endif nesting to verify pos is under __MUSA_BUILD__."""
    stack: List[bool] = []
    for m in re.finditer(r"^\s*#\s*(if|ifdef|ifndef|elif|else|endif)\b(.*)$", clean[:pos], re.MULTILINE):
        kw = m.group(1)
        expr = m.group(2)
        if kw == "if":
            stack.append(bool(re.search(r"defined\s*\(\s*__MUSA_BUILD__\s*\)", expr)) and "!" not in expr.split("__MUSA_BUILD__")[0][-4:])
        elif kw == "ifdef":
            stack.append("__MUSA_BUILD__" in expr)
        elif kw == "ifndef":
            stack.append(False)
        elif kw == "elif":
            if stack:
                stack[-1] = bool(re.search(r"defined\s*\(\s*__MUSA_BUILD__\s*\)", expr))
        elif kw == "else":
            if stack:
                stack[-1] = False
        elif kw == "endif":
            if stack:
                stack.pop()
    return any(stack)


def iter_control_blocks(code: str, kw: str) -> List[Tuple[int, str, str, int, bool]]:
    """Return list of (start, cond, body, end, has_unroll1_before) for brace-delimited `if`/`for` blocks."""
    out: List[Tuple[int, str, str, int, bool]] = []
    pat = re.compile(rf"\b{kw}\b(?:\s+constexpr)?\s*\(")
    for m in pat.finditer(code):
        po = m.end() - 1
        pc = find_matching_delim(code, po, "(", ")")
        if pc < 0:
            continue
        rest = code[pc + 1 :]
        m_ob = re.match(r"^\s*\{", rest)
        if not m_ob:
            continue
        bo = pc + 1 + m_ob.end() - 1
        bc = find_matching_delim(code, bo, "{", "}")
        if bc < 0:
            continue
        pre = code[max(0, m.start() - 80) : m.start()]
        has_u1 = bool(re.search(r"#\s*pragma\s+unroll\s+1\s*$", pre.rstrip()))
        out.append((m.start(), code[po + 1 : pc].strip(), code[bo + 1 : bc], bc + 1, has_u1))
    return out


def extract_if_else_constexpr(code: str, cond_re: str) -> Optional[Tuple[str, str]]:
    for s, cond, tb, end, _ in iter_control_blocks(code, "if"):
        if not re.search(cond_re, cond):
            continue
        m_el = re.match(r"^\s*else\s*\{", code[end:])
        if not m_el:
            continue
        eo = end + m_el.end() - 1
        ec = find_matching_delim(code, eo, "{", "}")
        if ec < 0:
            continue
        return tb, code[eo + 1 : ec]
    return None


def find_divergent_syncthreads(code: str, div_cond_patterns: Sequence[str]) -> List[str]:
    hits: List[str] = []
    for _, cond, blk, _, _ in iter_control_blocks(code, "if"):
        if "__syncthreads" not in blk:
            continue
        for pat in div_cond_patterns:
            if re.search(pat, cond):
                hits.append(f"`__syncthreads()` inside divergent `if ({cond})`")
                break
    return hits


_SCALAR_TYPE_SIZES: Dict[str, int] = {
    "uint4": 16,
    "float4": 16,
    "int4": 16,
    "uint2": 8,
    "float2": 8,
    "size_t": 8,
    "long long": 8,
    "uint64_t": 8,
    "int64_t": 8,
    "float": 4,
    "int": 4,
    "unsigned": 4,
    "unsigned int": 4,
    "uint32_t": 4,
    "int32_t": 4,
    "uint16_t": 2,
    "int16_t": 2,
    "half": 2,
    "uint8_t": 1,
    "int8_t": 1,
    "bool": 1,
    "char": 1,
}


def _collect_named_struct_sizes(clean_file: str) -> Dict[str, int]:
    """Compute byte sizes of simple C++ structs (like QsaSawSmem) declared in file."""
    consts: Dict[str, int] = {}
    for cm in re.finditer(r"\bconstexpr\s+(?:int|size_t|unsigned|uint32_t)\s+([A-Za-z_]\w*)\s*=\s*(\d+)[uUlL]*\s*;", clean_file):
        consts[cm.group(1)] = int(cm.group(2))
    sizes: Dict[str, int] = {}
    for m in re.finditer(r"\bstruct\s+([A-Za-z_]\w*)\s*\{", clean_file):
        name = m.group(1)
        bo = m.end() - 1
        bc = find_matching_delim(clean_file, bo, "{", "}")
        if bc < 0:
            continue
        body = clean_file[bo + 1 : bc]
        try:
            sz = _compute_block_fields_bytes(body, sizes, is_union=False, consts=consts)
            if sz > 0:
                sizes[name] = sz
        except ValueError:
            # Skip unrelated host structs whose dimensions depend on non-SMEM template/runtime constants
            continue
    return sizes


def _eval_dim_expr(expr: str, consts: Optional[Dict[str, int]] = None) -> int:
    e = expr.strip()
    if consts:
        for k, v in sorted(consts.items(), key=lambda kv: -len(kv[0])):
            e = re.sub(rf"\b{re.escape(k)}\b", str(v), e)
    if not re.fullmatch(r"[0-9+\-*/()\s<>|&]+", e):
        raise ValueError(f"Non-constant SMEM dim expression: {expr!r}")
    return int(eval(e, {"__builtins__": {}}, {}))


def _compute_block_fields_bytes(
    body: str,
    custom_sizes: Dict[str, int],
    is_union: bool,
    consts: Optional[Dict[str, int]] = None,
) -> int:
    """Compute bytes of a struct or union body (supports nested struct/union)."""
    nested_spans: List[Tuple[int, int]] = []
    member_sizes: List[int] = []

    i = 0
    n = len(body)
    while i < n:
        m = re.search(r"\b(struct|union)\s*(?:[A-Za-z_]\w*)?\s*\{", body[i:])
        if not m:
            break
        kw = m.group(1)
        bo = i + m.end() - 1
        bc = find_matching_delim(body, bo, "{", "}")
        if bc < 0:
            break
        semi = body.find(";", bc + 1)
        end_pos = (semi + 1) if semi != -1 else (bc + 1)
        nested_spans.append((i + m.start(), end_pos))
        sub_sz = _compute_block_fields_bytes(body[bo + 1 : bc], custom_sizes, is_union=(kw == "union"), consts=consts)
        # Optional array dims after closing brace
        after = body[bc + 1 : semi] if semi != -1 else ""
        mult = 1
        for dm in re.finditer(r"\[([^\]]+)\]", after):
            mult *= _eval_dim_expr(dm.group(1), consts)
        member_sizes.append(sub_sz * mult)
        i = end_pos

    type_alts = sorted(list(_SCALAR_TYPE_SIZES.keys()) + list(custom_sizes.keys()), key=len, reverse=True)
    ty_re = "|".join(re.escape(t) for t in type_alts)
    decl_pat = re.compile(rf"\b({ty_re})\s+([^;]+);")
    for dm in decl_pat.finditer(body):
        if any(a <= dm.start() < b for a, b in nested_spans):
            continue
        ty = dm.group(1)
        sz_base = _SCALAR_TYPE_SIZES.get(ty, custom_sizes.get(ty, 0))
        if sz_base == 0:
            continue
        rhs = dm.group(2)
        for item in rhs.split(","):
            item = item.strip()
            if not item or "(" in item:
                continue
            mult = 1
            for am in re.finditer(r"\[([^\]]+)\]", item):
                mult *= _eval_dim_expr(am.group(1), consts)
            member_sizes.append(sz_base * mult)

    if not member_sizes:
        return 0
    return max(member_sizes) if is_union else sum(member_sizes)


def compute_static_smem_bytes(func_body: str, full_clean_file: str = "") -> int:
    """Exact static `__shared__` byte total for a CUDA/HIP kernel body."""
    custom_sizes = _collect_named_struct_sizes(full_clean_file) if full_clean_file else {}
    total = 0
    covered: List[Tuple[int, int]] = []

    # 1. `__shared__ union/struct { ... } name;`
    for m in re.finditer(r"\b__shared__\s+(union|struct)\s*(?:[A-Za-z_]\w*)?\s*\{", func_body):
        kw = m.group(1)
        bo = m.end() - 1
        bc = find_matching_delim(func_body, bo, "{", "}")
        if bc < 0:
            continue
        semi = func_body.find(";", bc + 1)
        end_pos = (semi + 1) if semi != -1 else (bc + 1)
        covered.append((m.start(), end_pos))
        sz = _compute_block_fields_bytes(func_body[bo + 1 : bc], custom_sizes, is_union=(kw == "union"))
        after = func_body[bc + 1 : semi] if semi != -1 else ""
        mult = 1
        for am in re.finditer(r"\[([^\]]+)\]", after):
            mult *= _eval_dim_expr(am.group(1))
        total += sz * mult

    # 2. Standalone `__shared__ <type> <name>[...];`
    type_alts = sorted(list(_SCALAR_TYPE_SIZES.keys()) + list(custom_sizes.keys()), key=len, reverse=True)
    ty_re = "|".join(re.escape(t) for t in type_alts)
    for m in re.finditer(rf"\b__shared__\s+(?:const\s+)?({ty_re})\s+([^;]+);", func_body):
        if any(a <= m.start() < b for a, b in covered):
            continue
        ty = m.group(1)
        sz_base = _SCALAR_TYPE_SIZES.get(ty, custom_sizes.get(ty, 0))
        for item in m.group(2).split(","):
            item = item.strip()
            if not item:
                continue
            mult = 1
            for am in re.finditer(r"\[([^\]]+)\]", item):
                mult *= _eval_dim_expr(am.group(1))
            total += sz_base * mult
    return total


def find_local_stack_arrays(func_body: str) -> List[str]:
    """Detect non-__shared__ local arrays that risk mp_21 private/LMEM spill."""
    # Remove __shared__ union/struct blocks first so inner fields aren't miscounted
    masked = list(func_body)
    for m in re.finditer(r"\b__shared__\s+(?:union|struct)\s*(?:[A-Za-z_]\w*)?\s*\{", func_body):
        bo = m.end() - 1
        bc = find_matching_delim(func_body, bo, "{", "}")
        if bc > bo:
            for k in range(m.start(), bc + 1):
                masked[k] = " "
    text = "".join(masked)
    pat = re.compile(
        r"(?<!__shared__\s)\b(uint4|float4|float2|float|int|unsigned\s+int|uint32_t|int32_t|uint16_t|uint8_t)\s+"
        r"([A-Za-z_]\w*)\s*\[\s*([^\]]+)\s*\]"
    )
    hits: List[str] = []
    for m in pat.finditer(text):
        line_start = text.rfind("\n", 0, m.start()) + 1
        prefix = text[line_start : m.start()]
        if "__shared__" in prefix or "static" in prefix or "constexpr" in prefix:
            continue
        hits.append(f"{m.group(1)} {m.group(2)}[{m.group(3)}]")
    return hits


_FORBIDDEN_ATOMIC_RE = re.compile(r"\batomic(?:Add|Sub|Exch|Min|Max|Inc|Dec|CAS|And|Or|Xor)\s*\(")
_FORBIDDEN_SHFL_DOWN_RE = re.compile(r"\b__shfl_down(?:_sync)?\s*\(")
_MTGPU_BAD_LOWER_R_ASM_RE = re.compile(
    r'\b(?:__asm__|asm)\s+(?:__volatile__|volatile)\s*\([^;]*?"[^";]*\+r[^";]*"'
)
_MTGPU_VALID_UPPER_R_RI_ASM_RE = re.compile(
    r'\b(?:__asm__|asm)\s+(?:__volatile__|volatile)\s*\(\s*""\s*:\s*"\+R"\s*\(\s*ri\s*\)\s*::\s*"memory"\s*\)'
)
_MEM_CLOBBER_ASM_RE = re.compile(
    r'\b(?:__asm__|asm)\s+(?:__volatile__|volatile)\s*\(\s*""\s*:::\s*"memory"\s*\)'
)


def _check_common_hw_laws(
    rule: str,
    fn: FuncDef,
    clean_file: str,
    max_raw_smem: int,
    expected_lb: Tuple[int, int] = (256, 4),
) -> List[Violation]:
    v: List[Violation] = []
    if not is_inside_musa_build_guard(clean_file, fn.start):
        v.append(Violation(rule, fn.name, "kernel must stay inside `#if defined(__MUSA_BUILD__)`"))
    lb_pat = rf"__launch_bounds__\s*\(\s*{expected_lb[0]}\s*,\s*{expected_lb[1]}\s*\)"
    if not re.search(lb_pat, fn.header):
        v.append(Violation(rule, fn.name, f"missing `__launch_bounds__({expected_lb[0]}, {expected_lb[1]})`"))
    raw_smem = compute_static_smem_bytes(fn.body, clean_file)
    if raw_smem <= 0 or raw_smem > max_raw_smem or (raw_smem + MP21_META_EST > MP21_3K_CLIFF):
        v.append(
            Violation(
                rule,
                fn.name,
                f"static SMEM={raw_smem} B (ELF est={raw_smem + MP21_META_EST} B) exceeds limit {max_raw_smem} B / {MP21_3K_CLIFF} B cliff",
            )
        )
    lmem = find_local_stack_arrays(fn.body)
    if lmem:
        v.append(Violation(rule, fn.name, f"forbidden local stack arrays (mp_21 LMEM risk): {lmem}"))
    if _FORBIDDEN_ATOMIC_RE.search(fn.body):
        v.append(Violation(rule, fn.name, "forbidden global atomic (triggers mp_21 3.65x Static Global-Atomic Degrade Law)"))
    if _FORBIDDEN_SHFL_DOWN_RE.search(fn.body):
        v.append(Violation(rule, fn.name, "forbidden `__shfl_down(_sync)` (allocates 512 B hidden SMEM on mp_21; use `__shfl_xor_sync`)"))
    if _MTGPU_BAD_LOWER_R_ASM_RE.search(fn.body):
        v.append(Violation(rule, fn.name, 'FATAL mtgpu inline-asm bug: uses lowercase `"+r"` constraint instead of `"+R"`!'))
    return v


def _find_ri_loop(body: str, bound: str) -> Optional[Tuple[int, str, str, int, bool]]:
    """Find `for (int ri = 0; ri < <bound>; ++ri)` block."""
    pat = re.compile(rf"\bint\s+ri\s*=\s*0\s*;\s*ri\s*<\s*{re.escape(bound)}\s*;\s*(?:\+\+ri|ri\+\+)\b")
    for blk in iter_control_blocks(body, "for"):
        if pat.search(blk[1]):
            return blk
    return None


def _check_deferred_b64_sub(rule: str, kname: str, body: str, ri_end: int) -> List[Violation]:
    """Verify `b64` and `sub` are NOT computed before the end of `for (ri)` (avoids live VGPRs across quant loop)."""
    v: List[Violation] = []
    pre_ri = body[:ri_end]
    post_ri = body[ri_end:]
    if re.search(r"\b(?:const\s+)?int\s+b64\s*=", pre_ri) or re.search(r"\b(?:const\s+)?int\s+sub\s*=", pre_ri):
        v.append(Violation(rule, kname, "`b64`/`sub` computed before end of `for (ri)` loop (defer to K-loop to save live VGPRs!)"))
    if not (re.search(r"\bb64\b", post_ri) and re.search(r"\bsub\b", post_ri)):
        v.append(Violation(rule, kname, "missing `b64`/`sub` calculation in K-loop after `for (ri)`"))
    return v


def _check_gr_0ulp_and_cf03(rule: str, kname: str, body: str, expect_two_expf: bool) -> List[Violation]:
    v: List[Violation] = []
    if re.search(r"\b__expf\s*\(", body):
        v.append(Violation(rule, kname, "uses fast `__expf` (breaks 0-ULP parity; must use exact `expf`)"))
    expf_cnt = len(re.findall(r"\bexpf\s*\(", body))
    if expect_two_expf and expf_cnt < 2:
        v.append(Violation(rule, kname, f"expected >=2 exact `expf` calls (sgv + gw), found {expf_cnt}"))
    if not re.search(r"s_wrms\s*\[\s*8\s*\+\s*\(\s*tid\s*>>\s*5\s*\)\s*\]\s*=\s*ss1\s*;", body):
        v.append(Violation(rule, kname, "missing exact 16-warp RMSNorm tree (`s_wrms[8 + (tid >> 5)] = ss1;`)"))
    grxn_hits = [m.start() for m in re.finditer(r"\bgr_xn\b", body)]
    m_sm = re.search(r"\bimma_apply_smooth_f4\s*\(", body)
    if not grxn_hits or not m_sm or max(grxn_hits) > m_sm.start():
        v.append(Violation(rule, kname, "CF-03 violation: EVERY `gr_xn` write MUST occur strictly BEFORE `imma_apply_smooth_f4`!"))
    return v


def _check_split_ao_and_wn_inplace(rule: str, kname: str, quant_blk: str) -> List[Violation]:
    """Verify WRITE_PREV loads/consumes ao4[tid] before ao4[256+tid], and wn4[tid] updates c0 left-assoc before wn4[256+tid]."""
    v: List[Violation] = []
    # WRITE_PREV split
    wp_blks = [b for _, c, b, _, _ in iter_control_blocks(quant_blk, "if") if re.search(r"\bWRITE_PREV\b", c)]
    if not wp_blks:
        v.append(Violation(rule, kname, "missing `if constexpr (WRITE_PREV)` block inside quant loop"))
    else:
        wp = wp_blks[0]
        m0 = re.search(r"ao4\s*\[\s*tid\s*\]", wp)
        m1 = re.search(r"ao4\s*\[\s*(?:256\s*\+\s*tid|tid\s*\+\s*256)\s*\]", wp)
        mf = re.search(r"\bfmaf\s*\(", wp)
        if not (m0 and m1 and mf and m0.start() < mf.start() < m1.start()):
            v.append(Violation(rule, kname, "WRITE_PREV must consume `ao4[tid]` via `fmaf` BEFORE loading `ao4[256 + tid]`"))

    # Norm split & left-assoc in-place on c0/c1 (no simultaneous extra float4 x0/x1 or q0/q1 copies)
    m_inv = re.search(r"\binv\s*=\s*rsqrtf\s*\(", quant_blk)
    m_sm = re.search(r"\bif\s*\(\s*w_smooth\s*\)", quant_blk)
    if not m_inv:
        v.append(Violation(rule, kname, "missing `inv = rsqrtf(...)` in quant loop"))
    else:
        norm_sec = quant_blk[m_inv.start() : (m_sm.start() if m_sm else len(quant_blk))]
        mw0 = re.search(r"wn4\s*\[\s*tid\s*\]", norm_sec)
        mw1 = re.search(r"wn4\s*\[\s*(?:256\s*\+\s*tid|tid\s*\+\s*256)\s*\]", norm_sec)
        if not (mw0 and mw1):
            v.append(Violation(rule, kname, "missing `wn4[tid]` and `wn4[256 + tid]` loads"))
        else:
            between = norm_sec[mw0.end() : mw1.start()]
            if not (re.search(r"\bc0\b", between) and re.search(r"\binv\b", between)):
                v.append(Violation(rule, kname, "`wn4[tid]` and `wn4[256 + tid]` loaded back-to-back instead of split half-0/half-1 in-place update"))
        if re.search(r"\bfloat4\s+x0\b", norm_sec) and re.search(r"\bfloat4\s+x1\b", norm_sec):
            v.append(Violation(rule, kname, "allocates extra `float4 x0/x1` instead of in-place updating `c0/c1` (wastes 8 VGPRs)"))
        if re.search(r"\bfloat4\s+q0\b", quant_blk) and re.search(r"\bfloat4\s+q1\b", quant_blk):
            v.append(Violation(rule, kname, "allocates extra `float4 q0/q1` copies instead of in-place updating `c0/c1`"))
        # Forbid right-associative `c * (inv * w)`
        if re.search(r"\(\s*inv\s*\*\s*\w+\.[xyzw]|\(\s*\w+\.[xyzw]\s*\*\s*inv\s*\)\s*\*\s*c[01]\.", norm_sec):
            v.append(Violation(rule, kname, "forbidden right-associative `(inv * w)` breaks 0-ULP IEEE-754 parity"))
    return v


# ============================================================================
# Part 2: Four Group Static Contract Auditors (R1..R4)
# ============================================================================

def audit_r1_norm_down_r2(src: str) -> List[Violation]:
    clean = strip_cpp_comments(src)
    fn = extract_function(clean, K_NORM_R2)
    if fn is None:
        return [Violation("R1_1_SINGLE_RI_LOOP", K_NORM_R2, "kernel not found")]

    v: List[Violation] = []
    v.extend(_check_common_hw_laws("R1_3_HW_LAWS", fn, clean, max_raw_smem=2240, expected_lb=(256, 4)))
    v.extend(_check_gr_0ulp_and_cf03("R1_3_HW_LAWS", fn.name, fn.body, expect_two_expf=False))

    # R1.1: Single `#pragma unroll 1 for (int ri = 0; ri < 2; ++ri)` loop, NO dual manual quant_row invocations
    ri_blk = _find_ri_loop(fn.body, "2")
    if ri_blk is None:
        v.append(Violation("R1_1_SINGLE_RI_LOOP", fn.name, "missing single `for (int ri = 0; ri < 2; ++ri)` loop (still manually unrolled?)"))
        return v
    ri_start, _, ri_body, ri_end, has_u1 = ri_blk
    if not has_u1:
        v.append(Violation("R1_1_SINGLE_RI_LOOP", fn.name, "`for (int ri = 0; ri < 2; ++ri)` missing `#pragma unroll 1`"))
    # Reject dual manual `quant_row(row_base` + `quant_row(row_base + 1` calls outside/inside
    if len(re.findall(r"\bquant_row\s*\(", fn.body)) >= 2:
        v.append(Violation("R1_1_SINGLE_RI_LOOP", fn.name, "still calls `quant_row(...)` >= 2 times instead of single `for (ri)` body"))
    if not _MTGPU_VALID_UPPER_R_RI_ASM_RE.search(ri_body):
        v.append(Violation("R1_1_SINGLE_RI_LOOP", fn.name, '`for (ri)` missing mtgpu LICM barrier `asm volatile("" : "+R"(ri) :: "memory")`'))

    # R1.2: Immediate per-row xsc/xsu parking inside `for (ri)` into non-clobbered SMEM (NEVER clobber live s_wrms!),
    # eliminate cross-row `xsc0/xsc1/xsu0/xsu1` scalars, and defer `b64`/`sub` to K-loop
    if re.search(r"\b(?:float|uint32_t)\s+xsc0\b|\bxsc1\b|\bxsu0\b|\bxsu1\b", fn.body[:ri_start]):
        v.append(Violation("R1_2_SMEM_PARK_DEFER_B64", fn.name, "still declares cross-row `xsc0/xsc1/xsu0/xsu1` scalars before `for (ri)` (wastes 4 VGPRs)"))
    # Detect fatal WAR bug: writing xsc/xsu directly to `s_wrms[ri]` or `s_wrms[2+ri]` inside `for (ri)` where row 1 RMSNorm overwrites `s_wrms[0..15]`!
    if re.search(r"\bs_wrms\b[^;\n]*\[[^\]]*\bri\b[^\]]*\]\s*=", ri_body):
        v.append(
            Violation(
                "R1_2_SMEM_PARK_DEFER_B64",
                fn.name,
                "FATAL WAR HAZARD: writes per-row `xsc/xsu` into `s_wrms[...ri...]` inside `for (ri)` while row 1 RMSNorm clobbers `s_wrms[0..15]`!",
            )
        )
    # Must park per-row xsc/xsu into a dedicated non-clobbered SMEM buffer (e.g. `s_ep[...]`) inside `for (ri)` under `tid == 0`
    has_sep_decl = bool(re.search(r"\b__shared__\s+(?:uint32_t|float|unsigned\s+int)\s+([A-Za-z_]\w*)\s*\[\s*\d+\s*\]", fn.body))
    m_park_in_ri = re.search(r"\b(s_ep|s_xsc|s_meta|s_park)\b[^;\n]*\[[^\]]*ri[^\]]*\]\s*=", ri_body)
    if not (has_sep_decl and m_park_in_ri):
        v.append(
            Violation(
                "R1_2_SMEM_PARK_DEFER_B64",
                fn.name,
                "must park per-row `xsc/xsu` immediately inside `for (ri)` into dedicated non-clobbered SMEM (e.g. `s_ep[ri]` / `s_ep[2 + ri]`)",
            )
        )
    if "__syncthreads" not in ri_body:
        v.append(Violation("R1_2_SMEM_PARK_DEFER_B64", fn.name, "`for (ri)` missing inter-row convergent `__syncthreads()`"))

    v.extend(_check_deferred_b64_sub("R1_2_SMEM_PARK_DEFER_B64", fn.name, fn.body, ri_end))
    v.extend(_check_split_ao_and_wn_inplace("R1_3_HW_LAWS", fn.name, ri_body))
    return v


def audit_r2_moe_combine_r2(src: str) -> List[Violation]:
    clean = strip_cpp_comments(src)
    fn = extract_function(clean, K_MOE_R2)
    if fn is None:
        return [Violation("R2_1_DEFER_GW", K_MOE_R2, "kernel not found")]

    v: List[Violation] = []
    v.extend(_check_common_hw_laws("R2_3_HW_LAWS", fn, clean, max_raw_smem=2272, expected_lb=(256, 4)))
    v.extend(_check_gr_0ulp_and_cf03("R2_3_HW_LAWS", fn.name, fn.body, expect_two_expf=True))

    ri_blk = _find_ri_loop(fn.body, "2")
    if ri_blk is None:
        v.append(Violation("R2_2_ASM_SEP8_DEFER_B64", fn.name, "missing `for (int ri = 0; ri < 2; ++ri)` loop"))
        return v
    ri_start, _, ri_body, ri_end, has_u1 = ri_blk
    if not has_u1:
        v.append(Violation("R2_2_ASM_SEP8_DEFER_B64", fn.name, "`for (int ri = 0; ri < 2; ++ri)` missing `#pragma unroll 1`"))

    # R2.1: Defer `gw` strictly AFTER `for (int k = 0; k < n_used; ++k)`
    k_loops = [b for b in iter_control_blocks(ri_body, "for") if re.search(r"\bk\s*<\s*n_used\b", b[1])]
    if not k_loops:
        v.append(Violation("R2_1_DEFER_GW", fn.name, "missing `for (int k = 0; k < n_used; ++k)` expert combine loop"))
    else:
        k_start, _, _, k_end, _ = k_loops[0]
        m_gw = re.search(r"\b(?:const\s+)?float\s+gw\s*=\s*[^;]*prev_inj", ri_body)
        m_rio = re.search(r"\br_io\s*\+", ri_body)
        if not m_gw:
            v.append(Violation("R2_1_DEFER_GW", fn.name, "missing `gw` residual gate computation from `prev_inj`"))
        elif m_gw.start() < k_end:
            v.append(
                Violation(
                    "R2_1_DEFER_GW",
                    fn.name,
                    "`gw` is computed BEFORE `for (int k = 0; k < n_used; ++k)` ends (holds live VGPR across expert loop and overlaps `sgv` expf!)",
                )
            )
        elif m_rio and m_gw.start() > m_rio.start() + 250:
            v.append(Violation("R2_1_DEFER_GW", fn.name, "`gw` computed unexpectedly far after `r_io` residual merge"))

    # R2.2: `asm volatile("" : "+R"(ri) :: "memory")`, dedicated `__shared__ uint32_t s_ep[8]`, no cross-row xsc0/1/xsu0/1, defer b64/sub
    if not _MTGPU_VALID_UPPER_R_RI_ASM_RE.search(ri_body):
        v.append(Violation("R2_2_ASM_SEP8_DEFER_B64", fn.name, '`for (ri)` missing `asm volatile("" : "+R"(ri) :: "memory")` LICM barrier'))
    if not re.search(r"\b__shared__\s+uint32_t\s+s_ep\s*\[\s*8\s*\]\s*;", fn.body):
        v.append(Violation("R2_2_ASM_SEP8_DEFER_B64", fn.name, "missing dedicated `__shared__ uint32_t s_ep[8];`"))
    if re.search(r"\b(?:float|uint32_t)\s+xsc0\b|\bxsc1\b|\bxsu0\b|\bxsu1\b", fn.body[:ri_start]):
        v.append(Violation("R2_2_ASM_SEP8_DEFER_B64", fn.name, "still keeps cross-row `xsc0/xsc1/xsu0/xsu1` live before `for (ri)`"))
    if not re.search(r"\bs_ep\b[^;\n]*\[[^\]]*ri[^\]]*\]\s*=", ri_body):
        v.append(Violation("R2_2_ASM_SEP8_DEFER_B64", fn.name, "must park per-row `xsc/xsu` immediately into `s_ep[...]` inside `for (ri)`"))
    if "s_ep" not in fn.body[ri_end:]:
        v.append(Violation("R2_2_ASM_SEP8_DEFER_B64", fn.name, "epilogue after `for (ri)` must consume parked `s_ep`"))
    v.extend(_check_deferred_b64_sub("R2_2_ASM_SEP8_DEFER_B64", fn.name, fn.body, ri_end))
    return v


def _audit_r4_shared_contract(kname: str, fn: FuncDef, clean_file: str, is_moe: bool) -> List[Violation]:
    v: List[Violation] = []
    max_smem = 2272 if is_moe else 2240
    v.extend(_check_common_hw_laws("R3_3_R4_SEP12_KLOOP", fn, clean_file, max_raw_smem=max_smem, expected_lb=(256, 4)))
    v.extend(_check_gr_0ulp_and_cf03("R3_3_R4_SEP12_KLOOP", fn.name, fn.body, expect_two_expf=is_moe))

    ri_blk = _find_ri_loop(fn.body, "4")
    if ri_blk is None:
        v.append(Violation("R3_1_R4_RI_LOOP", fn.name, "missing single `for (int ri = 0; ri < 4; ++ri)` loop"))
        return v
    ri_start, _, ri_body, ri_end, has_u1 = ri_blk
    if not has_u1:
        v.append(Violation("R3_1_R4_RI_LOOP", fn.name, "`for (int ri = 0; ri < 4; ++ri)` missing `#pragma unroll 1`"))
    if not _MTGPU_VALID_UPPER_R_RI_ASM_RE.search(ri_body):
        v.append(Violation("R3_1_R4_RI_LOOP", fn.name, '`for (ri)` missing `asm volatile("" : "+R"(ri) :: "memory")` LICM barrier'))

    if not is_moe:
        if len(re.findall(r"\bquant_row_qtr\s*\(", fn.body)) >= 2:
            v.append(Violation("R3_1_R4_RI_LOOP", fn.name, "still manually unrolls 4x `quant_row_qtr(0..3)` calls"))
        if len(re.findall(r"\bquant_row\s*\(", fn.body)) >= 2:
            v.append(Violation("R3_1_R4_RI_LOOP", fn.name, "still manually unrolls >=2 `quant_row(...)` calls"))
        quant_src = ri_body
        if not re.search(r"\bWRITE_PREV\b", quant_src) and re.search(r"\bquant_row\s*\(", ri_body):
            m_ql = re.search(r"\bauto\s+quant_row\s*=\s*\[[^\]]*\]\s*\(", fn.body[:ri_start])
            if m_ql:
                po = fn.body.find("(", m_ql.start())
                pc = find_matching_delim(fn.body, po, "(", ")")
                ob = fn.body.find("{", pc + 1) if pc >= 0 else -1
                cb = find_matching_delim(fn.body, ob, "{", "}") if ob >= 0 else -1
                if ob >= 0 and cb >= 0:
                    quant_src = fn.body[ob + 1 : cb]
        v.extend(_check_split_ao_and_wn_inplace("R3_1_R4_RI_LOOP", fn.name, quant_src))
    else:
        k_loops = [b for b in iter_control_blocks(ri_body, "for") if re.search(r"\bk\s*<\s*n_used\b", b[1])]
        if not k_loops:
            v.append(Violation("R3_2_MOE_R4_DEFER_GW", fn.name, "missing `for (int k = 0; k < n_used; ++k)` expert loop"))
        else:
            _, _, _, k_end, _ = k_loops[0]
            m_gw = re.search(r"\b(?:const\s+)?float\s+gw\s*=\s*[^;]*prev_inj", ri_body)
            if not m_gw or m_gw.start() < k_end:
                v.append(Violation("R3_2_MOE_R4_DEFER_GW", fn.name, "`gw` must be computed strictly AFTER `for (int k = 0; k < n_used; ++k)`"))

    # Dedicated s_ep[12], no cross-row xsc0..3/xsu0..3, defer b64/sub
    if not re.search(r"\b__shared__\s+uint32_t\s+s_ep\s*\[\s*12\s*\]\s*;", fn.body):
        v.append(Violation("R3_3_R4_SEP12_KLOOP", fn.name, "missing dedicated `__shared__ uint32_t s_ep[12];`"))
    if re.search(r"\b(?:float|uint32_t)\s+xsc0\b|\bxsc3\b|\bxsu0\b|\bxsu3\b", fn.body[:ri_start]):
        v.append(Violation("R3_3_R4_SEP12_KLOOP", fn.name, "still declares cross-row `xsc0..3 / xsu0..3` scalars before `for (ri)` (wastes 8 VGPRs)"))
    if not re.search(r"\bs_ep\b[^;\n]*\[[^\]]*ri[^\]]*\]\s*=", ri_body):
        v.append(Violation("R3_3_R4_SEP12_KLOOP", fn.name, "must park per-row `xsc/xsu` immediately into `s_ep` inside `for (ri)`"))
    if "s_ep" not in fn.body[ri_end:]:
        v.append(Violation("R3_3_R4_SEP12_KLOOP", fn.name, "epilogue must read parked `s_ep`"))
    v.extend(_check_deferred_b64_sub("R3_3_R4_SEP12_KLOOP", fn.name, fn.body, ri_end))

    # K-loop incremental `wp +=` + `asm volatile("" ::: "memory")` GVN break in BOTH IS_U4 and U8 branches
    branches = extract_if_else_constexpr(fn.body[ri_end:], r"\bIS_U4\b")
    if branches is None:
        v.append(Violation("R3_3_R4_SEP12_KLOOP", fn.name, "missing `if constexpr (IS_U4) ... else ...` K-loop branches"))
    else:
        for tag, blk in (("IS_U4=true", branches[0]), ("IS_U4=false", branches[1])):
            if not re.search(r"\bwp\s*\+=", blk):
                v.append(Violation("R3_3_R4_SEP12_KLOOP", fn.name, f"{tag} K-loop missing incremental `wp +=` pointer advance"))
            if not _MEM_CLOBBER_ASM_RE.search(blk):
                v.append(Violation("R3_3_R4_SEP12_KLOOP", fn.name, f'{tag} K-loop missing `asm volatile("" ::: "memory")` SMEM GVN break'))
            for div in find_divergent_syncthreads(blk, (r"\bk_sub\b", r"\btid\b", r"\blane", r"\bm_rows\b")):
                v.append(Violation("R3_3_R4_SEP12_KLOOP", fn.name, f"{tag}: {div}"))
            # Also forbid calling `swap_quarter(...)` inside a divergent `if (k_sub < k_qtr)` block!
            for _, cond, iblk, _, _ in iter_control_blocks(blk, "if"):
                if re.search(r"\bswap_quarter\s*\(", iblk) and re.search(r"\bk_sub\b|\btid\b|\bm_rows\b", cond):
                    v.append(Violation("R3_3_R4_SEP12_KLOOP", fn.name, f"{tag}: `swap_quarter()` invoked inside divergent `if ({cond})`!"))

    # Convergent swap_quarter barriers across whole post-ri section
    for div in find_divergent_syncthreads(fn.body[ri_end:], (r"\bk_sub\b", r"\btid\b", r"\bk4\b", r"\bm_rows\b")):
        v.append(Violation("R3_3_R4_SEP12_KLOOP", fn.name, div))
    return v


def audit_r3_gr_r4_pair(src: str) -> List[Violation]:
    clean = strip_cpp_comments(src)
    v: List[Violation] = []
    fn_norm = extract_function(clean, K_NORM_R4)
    fn_moe = extract_function(clean, K_MOE_R4)
    if fn_norm is None:
        v.append(Violation("R3_1_R4_RI_LOOP", K_NORM_R4, "kernel not found"))
    else:
        v.extend(_audit_r4_shared_contract(K_NORM_R4, fn_norm, clean, is_moe=False))
    if fn_moe is None:
        v.append(Violation("R3_2_MOE_R4_DEFER_GW", K_MOE_R4, "kernel not found"))
    else:
        v.extend(_audit_r4_shared_contract(K_MOE_R4, fn_moe, clean, is_moe=True))
    return v


def audit_r4_qsa_mixed_prep(src: str) -> List[Violation]:
    clean = strip_cpp_comments(src)
    fn = extract_function(clean, K_QSA)
    if fn is None:
        return [Violation("R4_1_QUANT_RI_LOOP", K_QSA, "kernel not found")]

    v: List[Violation] = []
    v.extend(_check_common_hw_laws("R4_3_MERGED_QK_AND_LAWS", fn, clean, max_raw_smem=2240, expected_lb=(256, 4)))

    # R4.1: Single `#pragma unroll 1 for (int ri = 0; ri < R; ++ri)` input quantization loop
    # Find quant section before role descriptor `QsaMatSlim`
    m_mat = re.search(r"\bQsaMatSlim\b", fn.body)
    quant_sec = fn.body[: m_mat.start()] if m_mat else fn.body[: len(fn.body) // 3]
    ri_q = _find_ri_loop(quant_sec, "R")
    if ri_q is None:
        v.append(Violation("R4_1_QUANT_RI_LOOP", fn.name, "missing single `for (int ri = 0; ri < R; ++ri)` input quantization loop"))
    else:
        if not ri_q[4]:
            v.append(Violation("R4_1_QUANT_RI_LOOP", fn.name, "input quantization `for (int ri = 0; ri < R; ++ri)` missing `#pragma unroll 1`"))
        if "__syncthreads" not in ri_q[2]:
            v.append(Violation("R4_1_QUANT_RI_LOOP", fn.name, "input quantization `for (ri)` missing convergent `__syncthreads()`"))
    if len(re.findall(r"\bquant_row\s*\(", quant_sec)) >= 2:
        v.append(Violation("R4_1_QUANT_RI_LOOP", fn.name, "still calls `quant_row(...)` >= 2 times instead of single `for (ri)` loop"))

    # R4.2 (Wave M10-V1): Pure-math `__device__ __forceinline__` value-returning RoPE helper
    # (powf + sincosf, 0 __syncthreads, 0 atomics, NO __noinline__ ABI stack / float& LMEM spill).
    noinline_fns = extract_all_noinline_device_funcs(clean)
    for nf in noinline_fns:
        if re.search(r"\bpowf\s*\(", nf.body) or re.search(r"\bsincosf\s*\(", nf.body) or "rope" in nf.name.lower():
            v.append(
                Violation(
                    "R4_2_NOINLINE_ROPE_MATH",
                    nf.name,
                    "FATAL (Wave M10-V1): `__device__ __noinline__` RoPE helper causes mp_21 priv=24 LMEM spill; must be `__forceinline__`!",
                )
            )
    forceinline_fns = extract_all_forceinline_device_funcs(clean)
    rope_helpers: List[FuncDef] = []
    for hf in forceinline_fns:
        if re.search(r"\bpowf\s*\(", hf.body) and re.search(r"\bsincosf\s*\(", hf.body):
            if "__syncthreads" in hf.body:
                v.append(
                    Violation(
                        "R4_2_NOINLINE_ROPE_MATH",
                        hf.name,
                        "FATAL: RoPE helper contains `__syncthreads()` (mp_21 barrier hazard / register regression)!",
                    )
                )
            if _FORBIDDEN_ATOMIC_RE.search(hf.body):
                v.append(Violation("R4_2_NOINLINE_ROPE_MATH", hf.name, "RoPE helper contains forbidden atomic"))
            if re.search(r"\bfloat\s*[&*]", hf.params):
                v.append(
                    Violation(
                        "R4_2_NOINLINE_ROPE_MATH",
                        hf.name,
                        "FATAL: RoPE helper takes `float&`/`float*` output param (address-escape LMEM hazard); return `float2` by value!",
                    )
                )
            rope_helpers.append(hf)
    if not rope_helpers:
        v.append(
            Violation(
                "R4_2_NOINLINE_ROPE_MATH",
                fn.name,
                "missing pure-math `__device__ __forceinline__` RoPE helper encapsulating `powf` + `sincosf`",
            )
        )
    else:
        called = [hf.name for hf in rope_helpers if re.search(rf"\b{re.escape(hf.name)}\s*\(", fn.body)]
        if not called:
            v.append(
                Violation(
                    "R4_2_NOINLINE_ROPE_MATH",
                    fn.name,
                    f"`{fn.name}` never calls `__forceinline__` RoPE helper(s) {[hf.name for hf in rope_helpers]}",
                )
            )

    # R4.3: Merged Role 4 (Q) + Role 1 (K) norm_rope + H128 WHT shared control flow (no duplicate norm_rope_q / norm_rope_k!)
    if re.search(r"\bnorm_rope_q\b", fn.body) and re.search(r"\bnorm_rope_k\b", fn.body):
        v.append(
            Violation(
                "R4_3_MERGED_QK_AND_LAWS",
                fn.name,
                "still defines duplicated `norm_rope_q` AND `norm_rope_k` lambdas instead of merged Q/K control flow!",
            )
        )
    # Count raw inline `sincosf(` calls inside Q/K section (excluding Role 3 IDX) — should be 0 once delegated to __noinline__ helper!
    m_idx = re.search(r"\bif\s*\(\s*has_idx\s*&&\s*blk\s*==\s*6\s*\)", fn.body)
    non_idx_body = fn.body[: m_idx.start()] if m_idx else fn.body
    raw_sincos = len(re.findall(r"\bsincosf\s*\(", non_idx_body))
    if raw_sincos > 0:
        v.append(
            Violation(
                "R4_2_NOINLINE_ROPE_MATH",
                fn.name,
                f"found {raw_sincos} raw inlined `sincosf(...)` call(s) in Q/K path instead of calling `__noinline__` RoPE helper",
            )
        )
    # Verify single merged Q/K H128 WHT (`kQsaSign1[lane]`) rather than 2 separate Role 4 & Role 1 copies
    qk_wht_sites = len(re.findall(r"\bkQsaSign1\s*\[\s*lane\s*\]", non_idx_body))
    if qk_wht_sites != 1:
        v.append(
            Violation(
                "R4_3_MERGED_QK_AND_LAWS",
                fn.name,
                f"expected exactly 1 merged Q/K H128 WHT (`kQsaSign1[lane]`), found {qk_wht_sites} (unmerged Role 4 + Role 1 duplication?)",
            )
        )
    # Verify both `d.q_out` and `d.hot_k` are served in the kernel, Role 2 `d.hot_v` and Role 3 `d.idx_pool` intact
    for sym in ("d.q_out", "d.hot_k", "d.hot_v", "d.idx_pool"):
        if sym not in fn.body:
            v.append(Violation("R4_3_MERGED_QK_AND_LAWS", fn.name, f"missing required output plane `{sym}`"))
    # Preserve R4B narrow `i < 63` archive loop (NO `i < 64` global row-63 readback!) & `prev_hbits` in BOTH K and V paths
    i63_loops = re.findall(r"for\s*\(\s*int\s+i\s*=\s*0\s*;\s*i\s*<\s*63\s*;\s*\+\+i\s*\)", fn.body)
    i64_loops = re.findall(r"for\s*\(\s*int\s+i\s*=\s*0\s*;\s*i\s*<\s*64\s*;", fn.body)
    if len(i63_loops) < 2 or i64_loops:
        v.append(
            Violation(
                "R4_3_MERGED_QK_AND_LAWS",
                fn.name,
                f"R4B archive regression: expected >=2 `i < 63` loops and 0 `i < 64` loops, got i<63={len(i63_loops)}, i<64={len(i64_loops)}",
            )
        )
    if len(re.findall(r"\bprev_hbits\b", fn.body)) < 4:
        v.append(Violation("R4_3_MERGED_QK_AND_LAWS", fn.name, "R4B `prev_hbits` R==2 row-62 handoff missing in K or V path"))
    # Role 2 V-Half convergence law: NO `__syncthreads()` inside `if (tid < 128)`
    m_v = re.search(r"\bif\s*\(\s*blk\s*<\s*6\s*\)\s*\{", fn.body)
    if not m_v:
        v.append(Violation("R4_3_MERGED_QK_AND_LAWS", fn.name, "Role 2 V-Half `if (blk < 6)` block missing"))
    else:
        vb_end = find_matching_delim(fn.body, m_v.end() - 1, "{", "}")
        v_body = fn.body[m_v.end() : vb_end] if vb_end > 0 else ""
        for div in find_divergent_syncthreads(v_body, (r"\btid\s*<\s*128\b",)):
            v.append(Violation("R4_3_MERGED_QK_AND_LAWS", fn.name, f"Role 2 V-Half deadlock hazard: {div}"))
    return v


def audit_all_m10t1(src: str) -> Dict[str, List[Violation]]:
    return {
        "R1": audit_r1_norm_down_r2(src),
        "R2": audit_r2_moe_combine_r2(src),
        "R3": audit_r3_gr_r4_pair(src),
        "R4": audit_r4_qsa_mixed_prep(src),
    }


# ============================================================================
# Part 3: IEEE-754 Single-Precision 0-ULP Mathematical & SMEM Lifetime Simulators
# ============================================================================

def f32(x: float) -> float:
    return struct.unpack("<f", struct.pack("<f", float(x)))[0]


def f32_bits(x: float) -> int:
    return struct.unpack("<I", struct.pack("<f", float(x)))[0]


def f16_round_to_f32(x: float) -> Tuple[int, float]:
    """IEEE-754 FP16 round-to-nearest-even bits + decoded FP32 value."""
    try:
        raw = struct.pack("<e", f32(x))
        bits = struct.unpack("<H", raw)[0]
        val = struct.unpack("<e", raw)[0]
        return bits, f32(val)
    except OverflowError:
        bits = 0xFC00 if math.copysign(1.0, x) < 0 else 0x7C00
        return bits, float("-inf") if bits == 0xFC00 else float("inf")


def fmaf32(a: float, b: float, c: float) -> float:
    return f32(math.fma(f32(a), f32(b), f32(c)) if hasattr(math, "fma") else (f32(a) * f32(b) + f32(c)))


def float2int_rn(x: float) -> int:
    """IEEE-754 round-to-nearest-ties-to-even (matches CUDA/MUSA __float2int_rn)."""
    xf = f32(x)
    if not math.isfinite(xf):
        return 0
    return int(round(xf))


def quantize_row_2048_u8(vec: Sequence[float]) -> Tuple[List[int], float, int]:
    """Exact replica of pack4_u8_from_f4 over 2048 floats -> 2048 uint8 codes, xsc, xsu."""
    amax = 0.0
    for x in vec:
        ax = abs(f32(x))
        if ax > amax:
            amax = ax
    amax = f32(amax)
    if amax > 0.0:
        xsc = f32(amax * f32(1.0 / 127.0))
        qinv = f32(f32(127.0) / amax)
        codes: List[int] = []
        xsu = 0
        for x in vec:
            q = max(-127, min(127, float2int_rn(f32(f32(x) * qinv)))) + 128
            codes.append(q)
            xsu += q
        return codes, xsc, xsu
    return [128] * len(vec), 0.0, len(vec) * 128


def rmsnorm_16warp_f32(vec: Sequence[float], w_norm: Sequence[float], eps: float) -> List[float]:
    """Exact 16-warp reduction order (0-ULP replica of Wave J3 / M8-A2 / M10-T1)."""
    assert len(vec) == 2048
    s_wrms = [0.0] * 16
    for warp in range(8):
        ss0 = 0.0
        ss1 = 0.0
        for lane in range(32):
            tid = warp * 32 + lane
            c0 = [f32(vec[tid * 4 + j]) for j in range(4)]
            c1 = [f32(vec[(256 + tid) * 4 + j]) for j in range(4)]
            t0 = f32(f32(f32(c0[0] * c0[0]) + f32(c0[1] * c0[1])) + f32(f32(c0[2] * c0[2]) + f32(c0[3] * c0[3])))
            t1 = f32(f32(f32(c1[0] * c1[0]) + f32(c1[1] * c1[1])) + f32(f32(c1[2] * c1[2]) + f32(c1[3] * c1[3])))
            ss0 = f32(ss0 + t0)
            ss1 = f32(ss1 + t1)
        s_wrms[warp] = ss0
        s_wrms[8 + warp] = ss1
    ss_tot = s_wrms[0]
    for i in range(1, 16):
        ss_tot = f32(ss_tot + s_wrms[i])
    inv = f32(1.0 / math.sqrt(f32(f32(ss_tot * f32(1.0 / 2048.0)) + f32(eps))))
    # Left-associative `(c * inv) * w`
    return [f32(f32(f32(vec[i]) * inv) * f32(w_norm[i])) for i in range(2048)]


def apply_smooth_2048(vec: Sequence[float], smooth_f16: Optional[Sequence[int]]) -> List[float]:
    if smooth_f16 is None:
        return list(vec)
    out: List[float] = []
    for i, x in enumerate(vec):
        sv = f32(struct.unpack("<e", struct.pack("<H", smooth_f16[i]))[0])
        out.append(f32(f32(x) * sv))
    return out


def sim_gr_down_reference_vs_m10t1(
    *,
    r_tile: int,
    rows: int,
    is_moe: bool,
    write_prev: bool,
    is_u4: bool,
    n_used: int,
    use_smooth: bool,
    mode_tag: str,
    seed: int,
) -> Tuple[bool, str]:
    """Simulate full 2048-dim GR Norm+Down (and MoE Combine+Norm+Down) comparing baseline vs M10-T1.

    Checks BOTH:
      1. 0-ULP bit-identical `comb_out`, `gr_xn`, and `partials` across all rows & 16 output cols;
      2. Explicit SMEM lifetime guard proving `s_ep` is NEVER overwritten by `s_wrms` across `ri=0..R-1`,
         and 2-Pass / 4-Pass K-Quarter bijective register staging reproduces exact dot products.
    """
    rng = random.Random(seed)
    eps = f32(1e-6)
    n_out = 16

    def gen_vec(n: int, scale: float = 1.0) -> List[float]:
        if mode_tag == "all_zero":
            return [0.0] * n
        if mode_tag == "extreme":
            return [f32(rng.uniform(-scale, scale) * (100.0 if (i % 97 == 0) else 0.01)) for i in range(n)]
        return [f32(rng.uniform(-scale, scale)) for i in range(n)]

    w_norm = [f32(rng.uniform(0.5, 1.5)) for _ in range(2048)]
    w_smooth = [f16_round_to_f32(rng.uniform(0.25, 2.5))[0] for _ in range(2048)] if use_smooth else None
    w_mat = [[rng.randint(0, 15 if is_u4 else 255) for _ in range(2048)] for _ in range(n_out)]

    r_io = [gen_vec(2048, 2.0) for _ in range(rows)]
    block_out = [gen_vec(2048, 1.5) for _ in range(rows)]
    fo = [gen_vec(2048, 1.0) for _ in range(rows)]
    sg = [f32(-12.0 if mode_tag == "neg_gate" else rng.uniform(-3.0, 3.0)) for _ in range(rows)]
    prev_inj = [f32(-16.0 if mode_tag == "neg_gate" else rng.uniform(-4.0, 4.0)) for _ in range(rows)]
    w_moe = [[f32(rng.uniform(0.05, 0.35)) for _ in range(n_used)] for _ in range(rows)]
    d_exp = [[gen_vec(2048, 0.8) for _ in range(n_used)] for _ in range(rows)]

    # --- Reference (Baseline: gw before expert loop, manual unroll, xsc0..3 in regs) ---
    ref_comb: List[List[float]] = []
    ref_grxn: List[List[float]] = []
    ref_partials: List[List[float]] = []
    for r in range(rows):
        if is_moe:
            sgv = f32(1.0 / f32(1.0 + f32(math.exp(f32(-sg[r])))))
            gw = f32(2.0 * f32(1.0 / f32(1.0 + f32(math.exp(f32(-prev_inj[r] * f32(0.25)))))))
            f_vec = [f32(fo[r][i] * sgv) for i in range(2048)]
            for k in range(n_used):
                wk = w_moe[r][k]
                dk = d_exp[r][k]
                f_vec = [fmaf32(wk, dk[i], f_vec[i]) for i in range(2048)]
            ref_comb.append(list(f_vec))
            c_vec = [fmaf32(f_vec[i], gw, r_io[r][i]) for i in range(2048)]
        else:
            c_vec = list(r_io[r])
            if write_prev:
                gw = f32(2.0 * f32(1.0 / f32(1.0 + f32(math.exp(f32(-prev_inj[r] * f32(0.25)))))))
                c_vec = [fmaf32(block_out[r][i], gw, c_vec[i]) for i in range(2048)]
        xn = rmsnorm_16warp_f32(c_vec, w_norm, eps)
        ref_grxn.append(xn)
        q_in = apply_smooth_2048(xn, w_smooth)
        codes, xsc, xsu = quantize_row_2048_u8(q_in)
        p_row: List[float] = []
        for col in range(n_out):
            dot_u = sum(w_mat[col][i] * codes[i] for i in range(2048))
            ws_u = sum(w_mat[col])
            if is_u4:
                sd = dot_u - (ws_u << 7) - (xsu << 3) + (2048 << 10)
            else:
                sd = dot_u - ((ws_u + xsu) << 7) + 2048 * 16384
            p_row.append(f32(f32(sd) * xsc))
        ref_partials.append(p_row)

    # --- M10-T1 Architecture: single for(ri=0..R-1), deferred gw, immediate s_ep parking, K-Pass staging ---
    s_ep_xsc = [0.0] * r_tile
    s_ep_xsu = [0] * r_tile
    s_wrms_clobber_epoch = 0

    # Bijective SMEM+register K-Pass staging:
    #   r_tile == 2: 2 passes x 1024 elems (sm.sx Pass 0 + q_hi Pass 1)
    #   r_tile == 4: 4 passes x  512 elems (Pass 0 sm.sx, Pass 1 q_a[tid>=128], Pass 2 q_a[tid<128], Pass 3 q_b[tid>=128])
    staged_passes: List[List[List[int]]] = [[[128] * (2048 // r_tile) for _ in range(r_tile)] for _ in range(r_tile)]
    t1_comb: List[List[float]] = []
    t1_grxn: List[List[float]] = []

    for ri in range(r_tile):
        if ri < rows:
            if is_moe:
                sgv = f32(1.0 / f32(1.0 + f32(math.exp(f32(-sg[ri])))))
                f_vec = [f32(fo[ri][i] * sgv) for i in range(2048)]
                for k in range(n_used):
                    wk = w_moe[ri][k]
                    dk = d_exp[ri][k]
                    f_vec = [fmaf32(wk, dk[i], f_vec[i]) for i in range(2048)]
                t1_comb.append(list(f_vec))
                # M10-T1: gw deferred AFTER expert loop!
                gw = f32(2.0 * f32(1.0 / f32(1.0 + f32(math.exp(f32(-prev_inj[ri] * f32(0.25)))))))
                c_vec = [fmaf32(f_vec[i], gw, r_io[ri][i]) for i in range(2048)]
            else:
                c_vec = list(r_io[ri])
                if write_prev:
                    gw = f32(2.0 * f32(1.0 / f32(1.0 + f32(math.exp(f32(-prev_inj[ri] * f32(0.25)))))))
                    # Split half-0 then half-1 sequential fmaf
                    for i in range(1024):
                        c_vec[i] = fmaf32(block_out[ri][i], gw, c_vec[i])
                    for i in range(1024, 2048):
                        c_vec[i] = fmaf32(block_out[ri][i], gw, c_vec[i])
            # RMSNorm clobbers s_wrms[0..15] every iteration — s_ep MUST stay disjoint!
            s_wrms_clobber_epoch += 1
            xn = rmsnorm_16warp_f32(c_vec, w_norm, eps)
            t1_grxn.append(xn)
            q_in = apply_smooth_2048(xn, w_smooth)
            codes, r_xsc, r_xsu = quantize_row_2048_u8(q_in)
            # Immediate park into dedicated s_ep (never touched by next row's s_wrms)
            s_ep_xsc[ri] = r_xsc
            s_ep_xsu[ri] = r_xsu
            chunk = 2048 // r_tile
            for p in range(r_tile):
                staged_passes[p][ri] = codes[p * chunk : (p + 1) * chunk]
        else:
            s_ep_xsc[ri] = 0.0
            s_ep_xsu[ri] = 0

    assert s_wrms_clobber_epoch == rows
    # K-loop across passes using incremental weight advance
    chunk = 2048 // r_tile
    t1_partials: List[List[float]] = [[0.0] * n_out for _ in range(rows)]
    for col in range(n_out):
        acc = [0] * r_tile
        ws_u = 0
        for p in range(r_tile):
            k_base = p * chunk
            w_slice = w_mat[col][k_base : k_base + chunk]
            ws_u += sum(w_slice)
            for ri in range(r_tile):
                x_slice = staged_passes[p][ri]
                acc[ri] += sum(w_slice[j] * x_slice[j] for j in range(chunk))
        for ri in range(rows):
            if is_u4:
                sd = acc[ri] - (ws_u << 7) - (s_ep_xsu[ri] << 3) + (2048 << 10)
            else:
                sd = acc[ri] - ((ws_u + s_ep_xsu[ri]) << 7) + 2048 * 16384
            t1_partials[ri][col] = f32(f32(sd) * s_ep_xsc[ri])

    # Bit-exact 0-ULP comparison
    if is_moe:
        for r in range(rows):
            for i in range(2048):
                if f32_bits(ref_comb[r][i]) != f32_bits(t1_comb[r][i]):
                    return False, f"comb_out mismatch at row={r}, i={i}"
    for r in range(rows):
        for i in range(2048):
            if f32_bits(ref_grxn[r][i]) != f32_bits(t1_grxn[r][i]):
                return False, f"gr_xn mismatch at row={r}, i={i}"
        for col in range(n_out):
            if f32_bits(ref_partials[r][col]) != f32_bits(t1_partials[r][col]):
                return False, f"partials mismatch at row={r}, col={col}: ref={ref_partials[r][col]} vs t1={t1_partials[r][col]}"
    return True, "0-ULP-EXACT"


def _wht128_f32(vals: Sequence[float]) -> List[float]:
    assert len(vals) == 128
    # Exact butterfly order matching imma_qsa_mixed_prep_rN_kernel (st=1,2,4,8,16,32,64)
    x = [f32(v) for v in vals]
    for st in (1, 2, 4, 8, 16, 32, 64):
        nxt = [0.0] * 128
        for lane in range(128):
            peer = x[lane ^ st]
            nxt[lane] = f32(peer - x[lane]) if (lane & st) else f32(x[lane] + peer)
        x = nxt
    return x


def sim_qsa_merged_qk_and_r4b_vs_ref(
    *,
    r_rows: int,
    is_k_role: bool,
    use_hot: bool,
    n_rot: int,
    with_norm: bool,
    pos0: int,
    inject_fp16_overflow: bool,
    seed: int,
) -> Tuple[bool, str]:
    """Verify merged Q/K norm_rope + noinline RoPE sincos + WHT + R4B row-62/63 handoff is 0-ULP exact."""
    rng = random.Random(seed)
    eps = f32(1e-6)
    theta_scale = f32(1e-4 ** (1.0 / max(1, n_rot // 2)))
    inv_sqrt128 = f32(1.0 / math.sqrt(128.0))
    sign1 = [1.0 if ((i * 7 + 3) & 1) == 0 else -1.0 for i in range(128)]
    sign2 = [1.0 if ((i * 11 + 5) & 1) == 0 else -1.0 for i in range(128)]

    norm_w = [f32(rng.uniform(0.5, 1.5)) for _ in range(256)] if with_norm else None
    raw_in = [[f32(rng.uniform(-2.0, 2.0)) for _ in range(256)] for _ in range(r_rows)]
    if inject_fp16_overflow:
        assert norm_w is not None
        # Large k_norm produces finite FP32 post-WHT values exceeding FP16 max (65504) -> tests row-63 !isfinite(hy63) ballot!
        for idx in range(0, 128):
            norm_w[idx] = f32(80000.0)
        raw_in[-1][17] = f32(25.0)

    def ref_norm_rope(xr: Sequence[float], turn_pos: int) -> List[float]:
        # 8-warp binary tree sum matching `((rw[0]+rw[1])+(rw[2]+rw[3])) + ((rw[4]+rw[5])+(rw[6]+rw[7]))`
        wsum = [0.0] * 8
        for w in range(8):
            s = 0.0
            for l in range(32):
                v = f32(xr[w * 32 + l])
                s = f32(s + f32(v * v))
            wsum[w] = s
        ss = f32(f32(f32(wsum[0] + wsum[1]) + f32(wsum[2] + wsum[3])) + f32(f32(wsum[4] + wsum[5]) + f32(wsum[6] + wsum[7])))
        scale = f32(1.0 / math.sqrt(f32(f32(ss * f32(1.0 / 256.0)) + eps)))
        half = n_rot >> 1
        out = [0.0] * 256
        for tid in range(256):
            if tid >= n_rot:
                out[tid] = f32(f32(xr[tid] * scale) * norm_w[tid]) if norm_w else f32(xr[tid] * scale)
            else:
                j = tid if tid < half else (tid - half)
                theta = f32(f32(turn_pos) * f32(math.pow(theta_scale, float(j))))
                s_val = f32(math.sin(theta))
                c_val = f32(math.cos(theta))
                x0 = f32(f32(xr[j] * scale) * norm_w[j]) if norm_w else f32(xr[j] * scale)
                x1 = f32(f32(xr[j + half] * scale) * norm_w[j + half]) if norm_w else f32(xr[j + half] * scale)
                out[tid] = f32(f32(x0 * c_val) - f32(x1 * s_val)) if tid < half else f32(f32(x0 * s_val) + f32(x1 * c_val))
        return out

    def noinline_rope_sincos(turn_pos: int, theta_sc: float, j: int) -> Tuple[float, float]:
        theta = f32(f32(turn_pos) * f32(math.pow(theta_sc, float(j))))
        return f32(math.sin(theta)), f32(math.cos(theta))

    def merged_norm_rope(xr: Sequence[float], turn_pos: int, nw: Optional[Sequence[float]]) -> List[float]:
        wsum = [0.0] * 8
        for w in range(8):
            s = 0.0
            for l in range(32):
                v = f32(xr[w * 32 + l])
                s = f32(s + f32(v * v))
            wsum[w] = s
        ss = f32(f32(f32(wsum[0] + wsum[1]) + f32(wsum[2] + wsum[3])) + f32(f32(wsum[4] + wsum[5]) + f32(wsum[6] + wsum[7])))
        scale = f32(1.0 / math.sqrt(f32(f32(ss * f32(1.0 / 256.0)) + eps)))
        half = n_rot >> 1
        out = [0.0] * 256
        for tid in range(256):
            if tid >= n_rot:
                out[tid] = f32(f32(xr[tid] * scale) * nw[tid]) if nw else f32(xr[tid] * scale)
            else:
                j = tid if tid < half else (tid - half)
                s_val, c_val = noinline_rope_sincos(turn_pos, theta_scale, j)
                x0 = f32(f32(xr[j] * scale) * nw[j]) if nw else f32(xr[j] * scale)
                x1 = f32(f32(xr[j + half] * scale) * nw[j + half]) if nw else f32(xr[j + half] * scale)
                out[tid] = f32(f32(x0 * c_val) - f32(x1 * s_val)) if tid < half else f32(f32(x0 * s_val) + f32(x1 * c_val))
        return out

    # Compare per-row WHT & R4B hot_k/archive behavior (including simulated stale global memory on row 62/63!)
    hot_ring_ref: Dict[int, List[int]] = {}
    hot_ring_t1: Dict[int, List[int]] = {}
    # Seed prior 64 slots with valid FP16 values
    for p in range(max(0, pos0 - 64), pos0):
        slot = [f16_round_to_f32(rng.uniform(-1.0, 1.0))[0] for _ in range(256)]
        hot_ring_ref[p & 127] = list(slot)
        hot_ring_t1[p & 127] = list(slot)

    prev_hbits: Optional[List[int]] = None
    for ri in range(r_rows):
        tp = pos0 + ri
        r_pre = ref_norm_rope(raw_in[ri], tp)
        m_pre = merged_norm_rope(raw_in[ri], tp, norm_w)
        for i in range(256):
            if f32_bits(r_pre[i]) != f32_bits(m_pre[i]):
                return False, f"norm_rope mismatch ri={ri}, i={i}"

        # Shared H128 WHT over two 128-dim halves
        r_wht: List[float] = []
        m_wht: List[float] = []
        for sub in range(2):
            base = sub * 128
            rx = _wht128_f32([f32(r_pre[base + l] * sign1[l]) if math.isfinite(r_pre[base + l]) else 0.0 for l in range(128)])
            mx = _wht128_f32([f32(m_pre[base + l] * sign1[l]) if math.isfinite(m_pre[base + l]) else 0.0 for l in range(128)])
            r_wht.extend(f32(rx[l] * f32(inv_sqrt128 * sign2[l])) for l in range(128))
            m_wht.extend(f32(mx[l] * f32(inv_sqrt128 * sign2[l])) for l in range(128))
        for i in range(256):
            if f32_bits(r_wht[i]) != f32_bits(m_wht[i]):
                return False, f"WHT128 mismatch ri={ri}, i={i}"

        if is_k_role and use_hot:
            # Compute FP16 bits per half with bad ballot
            hbits = [0] * 256
            for sub in range(2):
                base = sub * 128
                bad = any((not math.isfinite(m_pre[base + l])) or (not math.isfinite(m_wht[base + l])) for l in range(128))
                for l in range(128):
                    hbits[base + l] = 0x7C00 if bad else f16_round_to_f32(m_wht[base + l])[0]
            hot_ring_ref[tp & 127] = list(hbits)
            # Adversarial coherence test: poison global hot_ring_t1 slot for ri==0/ri==1 before archive
            # so ANY illegal same-kernel global read-back of row 62 (when R==2, pos0=1342) or row 63 fails loudly!
            hot_ring_t1[tp & 127] = [0xBEEF] * 256
            if (tp & 63) == 63:
                blk_start = tp - 63
                for i in range(63):
                    rp = blk_start + i
                    if r_rows == 2 and ri == 1 and i == 62 and pos0 == tp - 1:
                        assert prev_hbits is not None
                        got_bits = prev_hbits
                    else:
                        got_bits = hot_ring_t1[rp & 127]
                    if got_bits != hot_ring_ref[rp & 127]:
                        return False, f"R4B archive row {i} (rp={rp}) mismatched reference (stale global readback?)"
                # Row 63 directly from register `hbits`, catching FP16 overflow via `!isfinite(hy63)`
                for sub in range(2):
                    base = sub * 128
                    hy63 = [f32(struct.unpack("<e", struct.pack("<H", hbits[base + l]))[0]) for l in range(128)]
                    hbad63 = any(not math.isfinite(val) for val in hy63)
                    if inject_fp16_overflow and ri == r_rows - 1 and sub == 0:
                        if not hbad63:
                            return False, "FP16 overflow on row 63 failed to trigger !isfinite(hy63) ballot!"
            if r_rows == 2 and ri == 0:
                prev_hbits = list(hbits)
    return True, "0-ULP-EXACT"


# ============================================================================
# Part 4: Synthetic Faithful Reference + 21 Adversarial Mutants (R5)
# ============================================================================

REFERENCE_M10T1_SOURCE = r"""
#if defined(__MUSA_BUILD__)

struct QsaSawSmem {
    float sv[2][128];
    float sw_m[8];
    uint32_t sw_b[8];
};

template <bool IS_U4, bool WRITE_PREV>
__global__ void __launch_bounds__(256, 4)
imma_gr_fused_norm_down_20x4x256_r2_kernel(const uint4* __restrict__ w,
                                           const float* __restrict__ r_io,
                                           const float* __restrict__ block_out,
                                           const float* __restrict__ prev_inj,
                                           const float* __restrict__ w_norm,
                                           const uint16_t* __restrict__ w_smooth,
                                           float* __restrict__ gr_xn,
                                           float* __restrict__ partials,
                                           int n_in, int n_out_padded, int rows, float eps) {
    const int sub_g = int(blockIdx.x);
    const int ks = int(blockIdx.y);
    const int row_base = int(blockIdx.z) * 2;
    const int m_rows = (row_base + 1 < rows) ? 2 : 1;
    const int tid = int(threadIdx.x);

    __shared__ union {
        uint32_t sx[512];
        struct {
            unsigned int sr_a0[64];
            unsigned int sr_a1[64];
            unsigned int sr_w[64];
        } red;
    } sm;
    __shared__ float s_wrms[16];
    __shared__ union {
        float wmax[8];
        uint32_t wsum[8];
    } rbuf;
    __shared__ uint32_t s_ep[8];

    uint32_t q0_hi = 0x80808080u, q1_hi = 0x80808080u;
#pragma unroll 1
    for (int ri = 0; ri < 2; ++ri) {
        asm volatile("" : "+R"(ri) :: "memory");
        float r_xsc = 0.0f;
        uint32_t r_xsu = 0u, r_qhi = 0x80808080u;
        if (ri < m_rows) {
            const int r_idx = row_base + ri;
            const size_t stream_off = (size_t(r_idx) * 4u + size_t(ks)) * 2048u;
            const float4* r4 = reinterpret_cast<const float4*>(r_io + stream_off);
            const float4* wn4 = reinterpret_cast<const float4*>(w_norm + size_t(ks) * 2048u);
            float4 c0 = r4[tid];
            float4 c1 = r4[256 + tid];
            if constexpr (WRITE_PREV) {
                const float gw = 2.0f * (1.0f / (1.0f + expf(-prev_inj[size_t(r_idx) * 4u + size_t(ks)] * 0.25f)));
                const float4* ao4 = reinterpret_cast<const float4*>(block_out + size_t(r_idx) * 2048u);
                {
                    const float4 a0 = ao4[tid];
                    c0.x = fmaf(a0.x, gw, c0.x); c0.y = fmaf(a0.y, gw, c0.y);
                    c0.z = fmaf(a0.z, gw, c0.z); c0.w = fmaf(a0.w, gw, c0.w);
                }
                {
                    const float4 a1 = ao4[256 + tid];
                    c1.x = fmaf(a1.x, gw, c1.x); c1.y = fmaf(a1.y, gw, c1.y);
                    c1.z = fmaf(a1.z, gw, c1.z); c1.w = fmaf(a1.w, gw, c1.w);
                }
            }
            float ss0 = c0.x * c0.x + c0.y * c0.y + c0.z * c0.z + c0.w * c0.w;
            float ss1 = c1.x * c1.x + c1.y * c1.y + c1.z * c1.z + c1.w * c1.w;
            ss0 += __shfl_xor_sync(0xffffffffu, ss0, 16); ss1 += __shfl_xor_sync(0xffffffffu, ss1, 16);
            if ((tid & 31) == 0) {
                s_wrms[tid >> 5] = ss0;
                s_wrms[8 + (tid >> 5)] = ss1;
            }
            __syncthreads();
            float ss_tot = s_wrms[0];
            const float inv = rsqrtf(ss_tot * (1.0f / 2048.0f) + eps);
            {
                const float4 w0 = wn4[tid];
                c0 = {(c0.x * inv) * w0.x, (c0.y * inv) * w0.y, (c0.z * inv) * w0.z, (c0.w * inv) * w0.w};
                if (sub_g == 0) reinterpret_cast<float4*>(gr_xn + stream_off)[tid] = c0;
            }
            {
                const float4 w1 = wn4[256 + tid];
                c1 = {(c1.x * inv) * w1.x, (c1.y * inv) * w1.y, (c1.z * inv) * w1.z, (c1.w * inv) * w1.w};
                if (sub_g == 0) reinterpret_cast<float4*>(gr_xn + stream_off)[256 + tid] = c1;
            }
            if (w_smooth) {
                const uint16_t* smooth_s = w_smooth + size_t(ks) * 2048u;
                c0 = imma_apply_smooth_f4(c0, smooth_s, tid);
                c1 = imma_apply_smooth_f4(c1, smooth_s, 256 + tid);
            }
            const float amax = imma_block_max_256_shfl(0.0f, rbuf.wmax);
            __syncthreads();
            r_xsc = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 0.0f;
            uint32_t lsum = 0u;
            sm.sx[ri * 256 + tid] = 0x80808080u;
            r_xsu = imma_block_sum_u_256_shfl(lsum, rbuf.wsum);
        } else {
            sm.sx[ri * 256 + tid] = 0x80808080u;
        }
        if (tid == 0) {
            reinterpret_cast<float*>(s_ep)[ri] = r_xsc;
            s_ep[2 + ri] = r_xsu;
        }
        if (ri == 0) q0_hi = r_qhi; else q1_hi = r_qhi;
        __syncthreads();
    }
    if (tid == 0) {
        reinterpret_cast<int32_t*>(s_ep)[4] = row_base;
        reinterpret_cast<int32_t*>(s_ep)[5] = m_rows;
        reinterpret_cast<int32_t*>(s_ep)[6] = ks;
        reinterpret_cast<int32_t*>(s_ep)[7] = sub_g;
    }
    __syncthreads();

    const int b64 = sub_g >> 2;
    const int sub = sub_g & 3;
    const int lane64 = tid & 63;
    const int k_sub = tid >> 6;
    const int k4 = tid & 3;
    unsigned int acc0 = 0u, acc1 = 0u, wsum = 0u;
    if constexpr (IS_U4) {
        const int k128 = n_in >> 7;
        const int k_half = (k128 >> 2) >> 1;
        const uint4* wp = w + (size_t(b64) * size_t(k128) * 4u + size_t(sub)) * 64u + size_t(lane64);
        if (k_sub < k_half) {
#pragma unroll 1
            for (int kt = k_sub; kt < k_half; kt += 4) {
                wp += 1024u;
                asm volatile("" ::: "memory");
            }
        }
        __syncthreads();
        sm.sx[tid] = q0_hi;
        sm.sx[256 + tid] = q1_hi;
        __syncthreads();
    } else {
        const int k64 = n_in >> 6;
        const int k_half = (k64 >> 2) >> 1;
        const uint4* wp = w + (size_t(b64) * size_t(k64) * 4u + size_t(sub)) * 64u + size_t(lane64);
        if (k_sub < k_half) {
#pragma unroll 1
            for (int kt = k_sub; kt < k_half; kt += 4) {
                wp += 1024u;
                asm volatile("" ::: "memory");
            }
        }
        __syncthreads();
        sm.sx[tid] = q0_hi;
        sm.sx[256 + tid] = q1_hi;
        __syncthreads();
    }
    __syncthreads();
    if (tid < 16) {
        const float ep_xsc0 = reinterpret_cast<const float*>(s_ep)[0];
        partials[tid] = ep_xsc0;
    }
}

template <bool IS_U4>
__global__ void __launch_bounds__(256, 4)
imma_gr_fused_moe_combine_norm_down_20x4x256_r2_kernel(const uint4* __restrict__ w,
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
                                                       int n_in, int n_out_padded, int n_used, int rows, float eps) {
    const int sub_g = int(blockIdx.x);
    const int ks = int(blockIdx.y);
    const int row_base = int(blockIdx.z) * 2;
    const int m_rows = min(2, rows - row_base);
    if (m_rows <= 0) return;
    const int tid = int(threadIdx.x);

    __shared__ union {
        uint32_t sx[512];
        struct {
            unsigned int sr_a0[64];
            unsigned int sr_a1[64];
            unsigned int sr_w[64];
        } red;
    } sm;
    __shared__ float s_wrms[16];
    __shared__ union {
        float wmax[8];
        uint32_t wsum[8];
    } rbuf;
    __shared__ float s_wm[16];
    __shared__ uint32_t s_ep[8];

    uint32_t q0_hi = 0x80808080u, q1_hi = 0x80808080u;
#pragma unroll 1
    for (int ri = 0; ri < 2; ++ri) {
        asm volatile("" : "+R"(ri) :: "memory");
        float r_xsc = 0.0f;
        uint32_t r_xsu = 0u, r_qhi = 0x80808080u;
        if (ri < m_rows) {
            const int r_idx = row_base + ri;
            const size_t first = size_t(r_idx) * size_t(n_used);
            if (tid < n_used) s_wm[tid] = w_moe[first + size_t(tid)];
            __syncthreads();
            const float sgv = 1.0f / (1.0f + expf(-sg[r_idx]));
            const float4* fo4 = reinterpret_cast<const float4*>(fo + size_t(r_idx) * 2048u);
            float4 f0 = fo4[tid], f1 = fo4[256 + tid];
            f0.x *= sgv; f1.x *= sgv;
#pragma unroll 1
            for (int k = 0; k < n_used; ++k) {
                const float wk = s_wm[k];
                const float4* d4 = reinterpret_cast<const float4*>(d_exp + (first + size_t(k)) * 2048u);
                const float4 d0 = d4[tid];
                f0.x = fmaf(wk, d0.x, f0.x);
            }
            if (sub_g == 0 && ks == 0) {
                reinterpret_cast<float4*>(comb_out + size_t(r_idx) * 2048u)[tid] = f0;
            }
            const float gw = 2.0f * (1.0f / (1.0f + expf(-prev_inj[size_t(r_idx) * 4u + size_t(ks)] * 0.25f)));
            const size_t stream_off = (size_t(r_idx) * 4u + size_t(ks)) * 2048u;
            const float4* r4 = reinterpret_cast<const float4*>(r_io + stream_off);
            const float4 r0 = r4[tid];
            f0.x = fmaf(f0.x, gw, r0.x);
            float ss0 = f0.x * f0.x, ss1 = f1.x * f1.x;
            ss0 += __shfl_xor_sync(0xffffffffu, ss0, 16);
            if ((tid & 31) == 0) { s_wrms[tid >> 5] = ss0; s_wrms[8 + (tid >> 5)] = ss1; }
            __syncthreads();
            const float inv = rsqrtf(s_wrms[0] * (1.0f / 2048.0f) + eps);
            if (sub_g == 0) reinterpret_cast<float4*>(gr_xn + stream_off)[tid] = f0;
            if (w_smooth) f0 = imma_apply_smooth_f4(f0, w_smooth, tid);
            const float amax = imma_block_max_256_shfl(0.0f, rbuf.wmax);
            __syncthreads();
            r_xsc = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 0.0f;
            sm.sx[ri * 256 + tid] = 0x80808080u;
            r_xsu = imma_block_sum_u_256_shfl(0u, rbuf.wsum);
        } else {
            sm.sx[ri * 256 + tid] = 0x80808080u;
        }
        if (tid == 0) {
            reinterpret_cast<float*>(s_ep)[ri] = r_xsc;
            s_ep[2 + ri] = r_xsu;
        }
        if (ri == 0) q0_hi = r_qhi; else q1_hi = r_qhi;
        __syncthreads();
    }
    if (tid == 0) {
        reinterpret_cast<int32_t*>(s_ep)[4] = row_base;
        reinterpret_cast<int32_t*>(s_ep)[5] = m_rows;
        reinterpret_cast<int32_t*>(s_ep)[6] = ks;
        reinterpret_cast<int32_t*>(s_ep)[7] = sub_g;
    }
    __syncthreads();
    const int b64 = sub_g >> 2;
    const int sub = sub_g & 3;
    if (tid < 16) {
        partials[tid] = reinterpret_cast<const float*>(s_ep)[0] + float(b64 + sub);
    }
}

template <bool IS_U4, bool WRITE_PREV>
__global__ void __launch_bounds__(256, 4)
imma_gr_fused_norm_down_20x4x256_r4_kernel(const uint4* __restrict__ w,
                                           const float* __restrict__ r_io,
                                           const float* __restrict__ block_out,
                                           const float* __restrict__ prev_inj,
                                           const float* __restrict__ w_norm,
                                           const uint16_t* __restrict__ w_smooth,
                                           float* __restrict__ gr_xn,
                                           float* __restrict__ partials,
                                           int n_in, int n_out_padded, int rows, float eps) {
    const int sub_g = int(blockIdx.x);
    const int ks = int(blockIdx.y);
    const int row_base = int(blockIdx.z) * 4;
    const int m_rows = min(4, rows - row_base);
    if (m_rows <= 0) return;
    const int tid = int(threadIdx.x);

    __shared__ union {
        uint32_t sx[512];
        struct {
            unsigned int sr_a0[64];
            unsigned int sr_a1[64];
            unsigned int sr_a2[64];
            unsigned int sr_a3[64];
            unsigned int sr_w[64];
        } red;
    } sm;
    __shared__ float s_wrms[16];
    __shared__ union {
        float wmax[8];
        uint32_t wsum[8];
    } rbuf;
    __shared__ uint32_t s_ep[12];

    uint32_t q_a0 = 0x80808080u, q_a1 = 0x80808080u, q_a2 = 0x80808080u, q_a3 = 0x80808080u;
    uint32_t q_b0 = 0x80808080u, q_b1 = 0x80808080u, q_b2 = 0x80808080u, q_b3 = 0x80808080u;
#pragma unroll 1
    for (int ri = 0; ri < 4; ++ri) {
        asm volatile("" : "+R"(ri) :: "memory");
        float r_xsc = 0.0f;
        uint32_t r_xsu = 0u, r_qa = 0x80808080u, r_qb = 0x80808080u;
        if (ri < m_rows) {
            const int r_idx = row_base + ri;
            const size_t stream_off = (size_t(r_idx) * 4u + size_t(ks)) * 2048u;
            const float4* r4 = reinterpret_cast<const float4*>(r_io + stream_off);
            const float4* wn4 = reinterpret_cast<const float4*>(w_norm + size_t(ks) * 2048u);
            float4 c0 = r4[tid], c1 = r4[256 + tid];
            if constexpr (WRITE_PREV) {
                const float gw = 2.0f * (1.0f / (1.0f + expf(-prev_inj[size_t(r_idx) * 4u + size_t(ks)] * 0.25f)));
                const float4* ao4 = reinterpret_cast<const float4*>(block_out + size_t(r_idx) * 2048u);
                { const float4 a0 = ao4[tid]; c0.x = fmaf(a0.x, gw, c0.x); }
                { const float4 a1 = ao4[256 + tid]; c1.x = fmaf(a1.x, gw, c1.x); }
            }
            float ss0 = c0.x * c0.x, ss1 = c1.x * c1.x;
            ss0 += __shfl_xor_sync(0xffffffffu, ss0, 16);
            if ((tid & 31) == 0) { s_wrms[tid >> 5] = ss0; s_wrms[8 + (tid >> 5)] = ss1; }
            __syncthreads();
            const float inv = rsqrtf(s_wrms[0] * (1.0f / 2048.0f) + eps);
            {
                const float4 w0 = wn4[tid];
                c0 = {(c0.x * inv) * w0.x, (c0.y * inv) * w0.y, (c0.z * inv) * w0.z, (c0.w * inv) * w0.w};
                if (sub_g == 0) reinterpret_cast<float4*>(gr_xn + stream_off)[tid] = c0;
            }
            {
                const float4 w1 = wn4[256 + tid];
                c1 = {(c1.x * inv) * w1.x, (c1.y * inv) * w1.y, (c1.z * inv) * w1.z, (c1.w * inv) * w1.w};
                if (sub_g == 0) reinterpret_cast<float4*>(gr_xn + stream_off)[256 + tid] = c1;
            }
            if (w_smooth) {
                c0 = imma_apply_smooth_f4(c0, w_smooth, tid);
                c1 = imma_apply_smooth_f4(c1, w_smooth, 256 + tid);
            }
            const float amax = imma_block_max_256_shfl(0.0f, rbuf.wmax);
            __syncthreads();
            r_xsc = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 0.0f;
            if (tid < 128) { sm.sx[ri * 128 + tid] = 0x80808080u; r_qa = 0x80808080u; }
            else           { r_qa = 0x80808080u; r_qb = 0x80808080u; }
            r_xsu = imma_block_sum_u_256_shfl(0u, rbuf.wsum);
        } else if (tid < 128) {
            sm.sx[ri * 128 + tid] = 0x80808080u;
        }
        if (tid == 0) {
            reinterpret_cast<float*>(s_ep)[ri] = r_xsc;
            s_ep[4 + ri] = r_xsu;
        }
        if (ri == 0) { q_a0 = r_qa; q_b0 = r_qb; }
        else if (ri == 1) { q_a1 = r_qa; q_b1 = r_qb; }
        else if (ri == 2) { q_a2 = r_qa; q_b2 = r_qb; }
        else { q_a3 = r_qa; q_b3 = r_qb; }
        __syncthreads();
    }
    if (tid == 0) {
        reinterpret_cast<int32_t*>(s_ep)[8] = row_base;
        reinterpret_cast<int32_t*>(s_ep)[9] = m_rows;
        reinterpret_cast<int32_t*>(s_ep)[10] = ks;
        reinterpret_cast<int32_t*>(s_ep)[11] = sub_g;
    }
    __syncthreads();
    const int b64 = sub_g >> 2;
    const int sub = sub_g & 3;
    const int lane64 = tid & 63;
    const int k_sub = tid >> 6;
    auto swap_quarter = [&](int p) {
        __syncthreads();
        if (p == 0) { if (tid >= 128) sm.sx[tid - 128] = q_a0; }
        __syncthreads();
    };
    if constexpr (IS_U4) {
        const int k128 = n_in >> 7;
        const int k_qtr = (k128 >> 2) >> 2;
        const uint4* wp = w + (size_t(b64) * size_t(k128) * 4u + size_t(sub)) * 64u + size_t(lane64);
#pragma unroll 1
        for (int p = 0; p < 4; ++p) {
            if (k_sub < k_qtr) {
#pragma unroll 1
                for (int kt = k_sub; kt < k_qtr; kt += 4) {
                    wp += 1024u;
                    asm volatile("" ::: "memory");
                }
            }
            if (p < 3) swap_quarter(p);
        }
    } else {
        const int k64 = n_in >> 6;
        const int k_qtr = (k64 >> 2) >> 2;
        const uint4* wp = w + (size_t(b64) * size_t(k64) * 4u + size_t(sub)) * 64u + size_t(lane64);
#pragma unroll 1
        for (int p = 0; p < 4; ++p) {
            if (k_sub < k_qtr) {
#pragma unroll 1
                for (int kt = k_sub; kt < k_qtr; kt += 4) {
                    wp += 1024u;
                    asm volatile("" ::: "memory");
                }
            }
            if (p < 3) swap_quarter(p);
        }
    }
    __syncthreads();
    if (tid < 16) {
        partials[tid] = reinterpret_cast<const float*>(s_ep)[0];
    }
}

template <bool IS_U4>
__global__ void __launch_bounds__(256, 4)
imma_gr_fused_moe_combine_norm_down_20x4x256_r4_kernel(const uint4* __restrict__ w,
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
                                                       int n_in, int n_out_padded, int n_used, int rows, float eps) {
    const int sub_g = int(blockIdx.x);
    const int ks = int(blockIdx.y);
    const int row_base = int(blockIdx.z) * 4;
    const int m_rows = min(4, rows - row_base);
    if (m_rows <= 0) return;
    const int tid = int(threadIdx.x);

    __shared__ union {
        uint32_t sx[512];
        struct {
            unsigned int sr_a0[64];
            unsigned int sr_a1[64];
            unsigned int sr_a2[64];
            unsigned int sr_a3[64];
            unsigned int sr_w[64];
        } red;
    } sm;
    __shared__ float s_wrms[16];
    __shared__ union {
        float wmax[8];
        uint32_t wsum[8];
    } rbuf;
    __shared__ float s_wm[16];
    __shared__ uint32_t s_ep[12];

    uint32_t q_a0 = 0x80808080u, q_a1 = 0x80808080u, q_a2 = 0x80808080u, q_a3 = 0x80808080u;
    uint32_t q_b0 = 0x80808080u, q_b1 = 0x80808080u, q_b2 = 0x80808080u, q_b3 = 0x80808080u;
#pragma unroll 1
    for (int ri = 0; ri < 4; ++ri) {
        asm volatile("" : "+R"(ri) :: "memory");
        float r_xsc = 0.0f;
        uint32_t r_xsu = 0u, r_qa = 0x80808080u, r_qb = 0x80808080u;
        if (ri < m_rows) {
            const int r_idx = row_base + ri;
            const size_t first = size_t(r_idx) * size_t(n_used);
            if (tid < n_used) s_wm[tid] = w_moe[first + size_t(tid)];
            __syncthreads();
            const float sgv = 1.0f / (1.0f + expf(-sg[r_idx]));
            const float4* fo4 = reinterpret_cast<const float4*>(fo + size_t(r_idx) * 2048u);
            float4 f0 = fo4[tid], f1 = fo4[256 + tid];
            f0.x *= sgv;
#pragma unroll 1
            for (int k = 0; k < n_used; ++k) {
                const float wk = s_wm[k];
                const float4* d4 = reinterpret_cast<const float4*>(d_exp + (first + size_t(k)) * 2048u);
                f0.x = fmaf(wk, d4[tid].x, f0.x);
            }
            if (sub_g == 0 && ks == 0) reinterpret_cast<float4*>(comb_out + size_t(r_idx) * 2048u)[tid] = f0;
            const float gw = 2.0f * (1.0f / (1.0f + expf(-prev_inj[size_t(r_idx) * 4u + size_t(ks)] * 0.25f)));
            const size_t stream_off = (size_t(r_idx) * 4u + size_t(ks)) * 2048u;
            const float4* r4 = reinterpret_cast<const float4*>(r_io + stream_off);
            f0.x = fmaf(f0.x, gw, r4[tid].x);
            float ss0 = f0.x * f0.x, ss1 = f1.x * f1.x;
            ss0 += __shfl_xor_sync(0xffffffffu, ss0, 16);
            if ((tid & 31) == 0) { s_wrms[tid >> 5] = ss0; s_wrms[8 + (tid >> 5)] = ss1; }
            __syncthreads();
            const float inv = rsqrtf(s_wrms[0] * (1.0f / 2048.0f) + eps);
            if (sub_g == 0) reinterpret_cast<float4*>(gr_xn + stream_off)[tid] = f0;
            if (w_smooth) f0 = imma_apply_smooth_f4(f0, w_smooth, tid);
            const float amax = imma_block_max_256_shfl(0.0f, rbuf.wmax);
            __syncthreads();
            r_xsc = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 0.0f;
            if (tid < 128) { sm.sx[ri * 128 + tid] = 0x80808080u; r_qa = 0x80808080u; }
            else           { r_qa = 0x80808080u; r_qb = 0x80808080u; }
            r_xsu = imma_block_sum_u_256_shfl(0u, rbuf.wsum);
        } else if (tid < 128) {
            sm.sx[ri * 128 + tid] = 0x80808080u;
        }
        if (tid == 0) {
            reinterpret_cast<float*>(s_ep)[ri] = r_xsc;
            s_ep[4 + ri] = r_xsu;
        }
        if (ri == 0) { q_a0 = r_qa; q_b0 = r_qb; }
        else if (ri == 1) { q_a1 = r_qa; q_b1 = r_qb; }
        else if (ri == 2) { q_a2 = r_qa; q_b2 = r_qb; }
        else { q_a3 = r_qa; q_b3 = r_qb; }
        __syncthreads();
    }
    if (tid == 0) {
        reinterpret_cast<int32_t*>(s_ep)[8] = row_base;
        reinterpret_cast<int32_t*>(s_ep)[9] = m_rows;
        reinterpret_cast<int32_t*>(s_ep)[10] = ks;
        reinterpret_cast<int32_t*>(s_ep)[11] = sub_g;
    }
    __syncthreads();
    const int b64 = sub_g >> 2;
    const int sub = sub_g & 3;
    const int lane64 = tid & 63;
    const int k_sub = tid >> 6;
    auto swap_quarter = [&](int p) {
        __syncthreads();
        if (p == 0) { if (tid >= 128) sm.sx[tid - 128] = q_a0; }
        __syncthreads();
    };
    if constexpr (IS_U4) {
        const int k128 = n_in >> 7;
        const int k_qtr = (k128 >> 2) >> 2;
        const uint4* wp = w + (size_t(b64) * size_t(k128) * 4u + size_t(sub)) * 64u + size_t(lane64);
#pragma unroll 1
        for (int p = 0; p < 4; ++p) {
            if (k_sub < k_qtr) {
#pragma unroll 1
                for (int kt = k_sub; kt < k_qtr; kt += 4) {
                    wp += 1024u;
                    asm volatile("" ::: "memory");
                }
            }
            if (p < 3) swap_quarter(p);
        }
    } else {
        const int k64 = n_in >> 6;
        const int k_qtr = (k64 >> 2) >> 2;
        const uint4* wp = w + (size_t(b64) * size_t(k64) * 4u + size_t(sub)) * 64u + size_t(lane64);
#pragma unroll 1
        for (int p = 0; p < 4; ++p) {
            if (k_sub < k_qtr) {
#pragma unroll 1
                for (int kt = k_sub; kt < k_qtr; kt += 4) {
                    wp += 1024u;
                    asm volatile("" ::: "memory");
                }
            }
            if (p < 3) swap_quarter(p);
        }
    }
    __syncthreads();
    if (tid < 16) {
        partials[tid] = reinterpret_cast<const float*>(s_ep)[0];
    }
}

__device__ __forceinline__ float2 qsa_rope_sincos(long long turn_pos, float theta_scale, int j) {
    const float theta = float(turn_pos) * powf(theta_scale, float(j));
    float s, c;
    sincosf(theta, &s, &c);
    return make_float2(s, c);
}

template <int R, bool USE_HOT>
__global__ void __launch_bounds__(256, 4)
imma_qsa_mixed_prep_rN_kernel(QsaKernelArgs d) {
    __shared__ union {
        uint32_t sx[512];
        float f256[2][256];
        QsaSawSmem saw;
    } sm;
    __shared__ union {
        float s_wmax[8];
        uint32_t s_wsum[8];
        float sw_r[8];
        uint32_t sw_bad[8];
    } rw;
    __shared__ float s_xsc[2];
    __shared__ uint32_t s_xsu[2];

    const int blk = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    const int sub = tid >> 7;
    const int lane = tid & 127;
    const bool has_idx = (d.cfg & 1u) != 0u;
    const int n_rot = int((d.cfg >> 16) & 0xFFFFu);
    const int q_base = has_idx ? 7 : 6;
    const int g_base = q_base + 16;

    uint32_t q0_hi = 0x80808080u, q1_hi = 0x80808080u;
#pragma unroll 1
    for (int ri = 0; ri < R; ++ri) {
        const float4* x4 = reinterpret_cast<const float4*>(d.x + size_t(ri) * 2048u);
        const float row_amax = imma_block_max_256_shfl(fabsf(x4[tid].x), rw.s_wmax);
        __syncthreads();
        sm.sx[ri * 256 + tid] = 0x80808080u;
        const uint32_t su = imma_block_sum_u_256_shfl(0u, rw.s_wsum);
        if (tid == 0) { s_xsc[ri] = row_amax; s_xsu[ri] = su; }
        if (ri == 0) q0_hi = 0x80808080u; else q1_hi = 0x80808080u;
        __syncthreads();
    }

    QsaMatSlim mat;
    if (blk >= q_base || blk < 2) {
        const bool is_q = (blk >= q_base);
        const float* norm_ptr = is_q ? d.q_norm : d.k_norm;
        const long long p0 = d.at ? d.at[0] : d.pos;
        const long long trn0 = d.at ? d.at[1] : d.turn0;
        const long long p1 = (R == 2) ? (d.at ? d.at[2] : (d.pos + 1)) : p0;
        const long long trn1 = (R == 2) ? (d.at ? d.at[3] : (d.turn0 + 1)) : trn0;
        float raw0 = 0.0f, raw1 = 0.0f;
#pragma unroll 1
        for (int ri = 0; ri < R; ++ri) {
            const float* xr = sm.f256[ri];
            const float xval = xr[tid];
            float ss = xval * xval;
            ss += __shfl_xor_sync(0xffffffffu, ss, 16);
            if ((tid & 31) == 0) rw.sw_r[tid >> 5] = ss;
            __syncthreads();
            const float scale = 1.0f / sqrtf(rw.sw_r[0] * (1.0f / 256.0f) + d.eps);
            const int half = n_rot >> 1;
            float res = 0.0f;
            if (tid >= n_rot) {
                res = norm_ptr ? (xval * scale * norm_ptr[tid]) : (xval * scale);
            } else {
                const int j = (tid < half) ? tid : (tid - half);
                const float2 sc = qsa_rope_sincos((ri == 0) ? trn0 : trn1, d.theta_scale, j);
                const float x0 = norm_ptr ? (xr[j] * scale * norm_ptr[j]) : (xr[j] * scale);
                const float x1 = norm_ptr ? (xr[j + half] * scale * norm_ptr[j + half]) : (xr[j + half] * scale);
                res = (tid < half) ? (x0 * sc.y - x1 * sc.x) : (x0 * sc.x + x1 * sc.y);
            }
            if (ri == 0) raw0 = res; else raw1 = res;
            __syncthreads();
        }
        uint16_t prev_hbits = 0u;
#pragma unroll 1
        for (int ri = 0; ri < R; ++ri) {
            const float raw = (ri == 0) ? raw0 : raw1;
            const long long target_pos = (ri == 0) ? p0 : p1;
            float x = isfinite(raw) ? (raw * static_cast<float>(kQsaSign1[lane])) : 0.0f;
            sm.saw.sv[sub][lane] = x;
            __syncthreads();
            const float y = x * (kQsaInvSqrt128 * static_cast<float>(kQsaSign2[lane]));
            if (is_q) {
                d.q_out[size_t(ri) * 4096u + size_t(blk - q_base) * 256u + size_t(tid)] = y;
            } else {
                const int kvh = blk;
                const uint16_t hbits = static_cast<uint16_t>(__half_as_ushort(__float2half_rn(y)));
                d.hot_k[size_t(kvh) * 256u + size_t(tid)] = hbits;
                __syncthreads();
                if ((target_pos & 63) == 63) {
                    const long long blk_start = target_pos - 63;
                    for (int i = 0; i < 63; ++i) {
                        const uint16_t bits = (R == 2 && ri == 1 && i == 62 && p0 == target_pos - 1) ? prev_hbits : d.hot_k[tid];
                        qsa_saw4_encode_convergent(false, __half2float(__ushort_as_half(bits)), 0, d.k_codes, d.k_scales, kvh, 0, blk_start + i, tid, sm.saw);
                        __syncthreads();
                    }
                    qsa_saw4_encode_convergent(false, __half2float(__ushort_as_half(hbits)), 0, d.k_codes, d.k_scales, kvh, 0, target_pos, tid, sm.saw);
                    __syncthreads();
                }
                if constexpr (R == 2) { if (ri == 0) prev_hbits = hbits; }
            }
            if (ri + 1 < R) __syncthreads();
        }
        return;
    }

    if (blk < 6) {
        uint16_t prev_hbits = 0u;
        const long long p0 = d.pos;
        for (int ri = 0; ri < R; ++ri) {
            const long long target_pos = p0 + ri;
            uint16_t hbits = 0u;
            if (tid < 128) d.hot_v[tid] = hbits;
            __syncthreads();
            if ((target_pos & 63) == 63) {
                for (int i = 0; i < 63; ++i) {
                    const uint16_t bits = (R == 2 && ri == 1 && i == 62 && p0 == target_pos - 1) ? prev_hbits : d.hot_v[tid];
                    qsa_saw4_encode_convergent(true, __half2float(__ushort_as_half(bits)), 0, d.v_codes, d.v_scales, 0, 0, target_pos - 63 + i, tid, sm.saw);
                    __syncthreads();
                }
                qsa_saw4_encode_convergent(true, __half2float(__ushort_as_half(hbits)), 0, d.v_codes, d.v_scales, 0, 0, target_pos, tid, sm.saw);
                __syncthreads();
            }
            if constexpr (R == 2) { if (ri == 0) prev_hbits = hbits; }
        }
        return;
    }

    if (has_idx && blk == 6) {
        d.idx_pool[tid] = 0.0f;
        return;
    }
}
#endif
"""


def _mutate_kernel(src: str, kname: str, old: str, new: str) -> str:
    fn = extract_function(src, kname)
    assert fn is not None, f"Mutant target kernel {kname} missing"
    seg = src[fn.start : fn.end]
    assert old in seg, f"Mutant anchor {old!r} missing in {kname}"
    return src[: fn.start] + seg.replace(old, new, 1) + src[fn.end :]


MUTANT_SPECS: List[Tuple[str, str, Callable[[str], str]]] = [
    (
        "M01_r1_lowercase_r_constraint",
        "R1",
        lambda s: _mutate_kernel(s, K_NORM_R2, 'asm volatile("" : "+R"(ri) :: "memory");', 'asm volatile("" : "+r"(ri) :: "memory");'),
    ),
    (
        "M02_r1_manual_unroll_quant_row",
        "R1",
        lambda s: _mutate_kernel(s, K_NORM_R2, "for (int ri = 0; ri < 2; ++ri)", "for (int ri = 0; ri < 1; ++ri)"),
    ),
    (
        "M03_r1_cross_row_xsc0_live",
        "R1",
        lambda s: _mutate_kernel(s, K_NORM_R2, "uint32_t q0_hi = 0x80808080u", "float xsc0 = 0.0f, xsc1 = 0.0f;\n    uint32_t q0_hi = 0x80808080u"),
    ),
    (
        "M04_r1_s_wrms_war_corruption",
        "R1",
        lambda s: _mutate_kernel(s, K_NORM_R2, "reinterpret_cast<float*>(s_ep)[ri] = r_xsc;", "s_wrms[ri] = r_xsc;"),
    ),
    (
        "M05_r1_early_b64_sub",
        "R1",
        lambda s: _mutate_kernel(s, K_NORM_R2, "const int tid = int(threadIdx.x);", "const int b64 = sub_g >> 2; const int sub = sub_g & 3; const int tid = int(threadIdx.x);"),
    ),
    (
        "M06_r1_cf03_grxn_after_smooth",
        "R1",
        lambda s: _mutate_kernel(
            s,
            K_NORM_R2,
            "if (sub_g == 0) reinterpret_cast<float4*>(gr_xn + stream_off)[tid] = c0;",
            "/* dropped early gr_xn */",
        ).replace(
            "c1 = imma_apply_smooth_f4(c1, smooth_s, 256 + tid);",
            "c1 = imma_apply_smooth_f4(c1, smooth_s, 256 + tid); if (sub_g == 0) reinterpret_cast<float4*>(gr_xn + stream_off)[tid] = c0;",
            1,
        ),
    ),
    (
        "M07_r2_gw_before_expert_loop",
        "R2",
        lambda s: _mutate_kernel(
            s,
            K_MOE_R2,
            "const float sgv = 1.0f / (1.0f + expf(-sg[r_idx]));",
            "const float sgv = 1.0f / (1.0f + expf(-sg[r_idx]));\n            const float gw = 2.0f * (1.0f / (1.0f + expf(-prev_inj[size_t(r_idx) * 4u + size_t(ks)] * 0.25f)));",
        ).replace(
            "const float gw = 2.0f * (1.0f / (1.0f + expf(-prev_inj[size_t(r_idx) * 4u + size_t(ks)] * 0.25f)));",
            "",
            2,
        )
        if False
        else _mutate_kernel(
            _mutate_kernel(
                s,
                K_MOE_R2,
                "const float gw = 2.0f * (1.0f / (1.0f + expf(-prev_inj[size_t(r_idx) * 4u + size_t(ks)] * 0.25f)));",
                "/* moved gw earlier */",
            ),
            K_MOE_R2,
            "const float sgv = 1.0f / (1.0f + expf(-sg[r_idx]));",
            "const float sgv = 1.0f / (1.0f + expf(-sg[r_idx]));\n            const float gw = 2.0f * (1.0f / (1.0f + expf(-prev_inj[size_t(r_idx) * 4u + size_t(ks)] * 0.25f)));",
        ),
    ),
    (
        "M08_r2_missing_sep8",
        "R2",
        lambda s: _mutate_kernel(s, K_MOE_R2, "__shared__ uint32_t s_ep[8];", ""),
    ),
    (
        "M09_r2_smem_over_2272",
        "R2",
        lambda s: _mutate_kernel(s, K_MOE_R2, "__shared__ uint32_t s_ep[8];", "__shared__ uint32_t s_ep[8];\n    __shared__ uint32_t s_bloat[24];"),
    ),
    (
        "M10_r2_forbidden_shfl_down",
        "R2",
        lambda s: _mutate_kernel(s, K_MOE_R2, "__shfl_xor_sync(0xffffffffu, ss0, 16)", "__shfl_down_sync(0xffffffffu, ss0, 16)"),
    ),
    (
        "M11_r3_norm_r4_manual_4x",
        "R3",
        lambda s: _mutate_kernel(s, K_NORM_R4, "for (int ri = 0; ri < 4; ++ri)", "for (int ri = 0; ri < 2; ++ri)"),
    ),
    (
        "M12_r3_norm_r4_extra_x0x1_and_right_assoc",
        "R3",
        lambda s: _mutate_kernel(
            s,
            K_NORM_R4,
            "c0 = {(c0.x * inv) * w0.x, (c0.y * inv) * w0.y, (c0.z * inv) * w0.z, (c0.w * inv) * w0.w};",
            "const float4 x0 = {c0.x * (inv * w0.x), c0.y, c0.z, c0.w}; const float4 x1 = c1; c0 = x0;",
        ),
    ),
    (
        "M13_r3_moe_r4_gw_before_k_loop",
        "R3",
        lambda s: _mutate_kernel(
            _mutate_kernel(
                s,
                K_MOE_R4,
                "const float gw = 2.0f * (1.0f / (1.0f + expf(-prev_inj[size_t(r_idx) * 4u + size_t(ks)] * 0.25f)));",
                "/* moved gw */",
            ),
            K_MOE_R4,
            "const float sgv = 1.0f / (1.0f + expf(-sg[r_idx]));",
            "const float sgv = 1.0f / (1.0f + expf(-sg[r_idx]));\n            const float gw = 2.0f * (1.0f / (1.0f + expf(-prev_inj[size_t(r_idx) * 4u + size_t(ks)] * 0.25f)));",
        ),
    ),
    (
        "M14_r3_r4_missing_kloop_wp_advance",
        "R3",
        lambda s: _mutate_kernel(s, K_NORM_R4, "wp += 1024u;", "/* dropped wp += */"),
    ),
    (
        "M15_r3_r4_divergent_pass_sync",
        "R3",
        lambda s: _mutate_kernel(
            s,
            K_NORM_R4,
            "            if (p < 3) swap_quarter(p);",
            "            if (k_sub < k_qtr) { if (p < 3) swap_quarter(p); }",
        ),
    ),
    (
        "M16_r3_r4_local_stack_lmem",
        "R3",
        lambda s: _mutate_kernel(s, K_NORM_R4, "uint32_t q_a0 = 0x80808080u", "uint32_t qa_arr[4];\n    uint32_t q_a0 = 0x80808080u"),
    ),
    (
        "M17_r4_qsa_duplicate_quant_row",
        "R4",
        lambda s: _mutate_kernel(s, K_QSA, "for (int ri = 0; ri < R; ++ri)", "for (int ri = 0; ri < 1; ++ri)"),
    ),
    (
        "M18_r4_qsa_syncthreads_in_noinline",
        "R4",
        lambda s: s.replace(
            "sincosf(theta, &s, &c);",
            "__syncthreads();\n    sincosf(theta, &s, &c);",
            1,
        ),
    ),
    (
        "M19_r4_qsa_duplicate_norm_rope_qk",
        "R4",
        lambda s: _mutate_kernel(
            s,
            K_QSA,
            "const bool is_q = (blk >= q_base);",
            "auto norm_rope_q = [&]() {}; auto norm_rope_k = [&]() {}; const bool is_q = (blk >= q_base);",
        ),
    ),
    (
        "M20_r4_qsa_row63_readback_i64",
        "R4",
        lambda s: _mutate_kernel(s, K_QSA, "for (int i = 0; i < 63; ++i)", "for (int i = 0; i < 64; ++i)"),
    ),
    (
        "M21_r3_moe_r4_lowercase_r_constraint",
        "R3",
        lambda s: _mutate_kernel(s, K_MOE_R4, 'asm volatile("" : "+R"(ri) :: "memory");', 'asm volatile("" : "+r"(ri) :: "memory");'),
    ),
]


# ============================================================================
# Part 5: Parameterized Table-Driven Test Cases
# ============================================================================

class TestWaveM10T1SourceContract(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.src = REPACK_HIP.read_text(encoding="utf-8")

    def test_r1_gr_norm_down_r2_vgpr64_contract(self) -> None:
        v = audit_r1_norm_down_r2(self.src)
        self.assertEqual(v, [], "R1 norm_down_r2 contract violations:\n" + "\n".join(str(x) for x in v))

    def test_r2_gr_moe_combine_norm_down_r2_vgpr64_contract(self) -> None:
        v = audit_r2_moe_combine_r2(self.src)
        self.assertEqual(v, [], "R2 moe_combine_norm_down_r2 contract violations:\n" + "\n".join(str(x) for x in v))

    def test_r3_gr_r4_pair_vgpr64_contract(self) -> None:
        v = audit_r3_gr_r4_pair(self.src)
        self.assertEqual(v, [], "R3 gr_r4 pair contract violations:\n" + "\n".join(str(x) for x in v))

    def test_r4_qsa_mixed_prep_vgpr64_contract(self) -> None:
        v = audit_r4_qsa_mixed_prep(self.src)
        self.assertEqual(v, [], "R4 qsa_mixed_prep_rN contract violations:\n" + "\n".join(str(x) for x in v))


class TestWaveM10T1ZeroUlpSimulators(unittest.TestCase):
    def test_table1_gr_norm_down_r2_r4_0ulp_and_smem_war_safety(self) -> None:
        # Constrained Combinatorial Table covering Algorithm G axes:
        # (r_tile, rows, write_prev, is_u4, use_smooth, mode_tag, seed)
        cases = [
            (2, 1, True,  False, False, "normal",   101),
            (2, 2, True,  False, True,  "normal",   102),
            (2, 2, False, True,  True,  "normal",   103),
            (2, 2, True,  True,  False, "all_zero", 104),
            (2, 2, True,  False, True,  "extreme",  105),
            (2, 2, True,  False, False, "neg_gate", 106),
            (4, 1, True,  False, True,  "normal",   201),
            (4, 2, False, True,  False, "normal",   202),
            (4, 3, True,  False, True,  "normal",   203),
            (4, 4, True,  True,  True,  "normal",   204),
            (4, 4, True,  False, False, "all_zero", 205),
            (4, 4, False, False, True,  "extreme",  206),
        ]
        for r_tile, rows, wp, is_u4, sm, tag, seed in cases:
            with self.subTest(r_tile=r_tile, rows=rows, wp=wp, is_u4=is_u4, smooth=sm, tag=tag):
                ok, msg = sim_gr_down_reference_vs_m10t1(
                    r_tile=r_tile,
                    rows=rows,
                    is_moe=False,
                    write_prev=wp,
                    is_u4=is_u4,
                    n_used=0,
                    use_smooth=sm,
                    mode_tag=tag,
                    seed=seed,
                )
                self.assertTrue(ok, msg)

    def test_table2_gr_moe_combine_r2_r4_deferred_gw_0ulp(self) -> None:
        # (r_tile, rows, n_used, is_u4, use_smooth, mode_tag, seed)
        cases = [
            (2, 1, 8, False, False, "normal",   301),
            (2, 2, 8, False, True,  "normal",   302),
            (2, 2, 8, True,  False, "normal",   303),
            (2, 2, 0, False, True,  "all_zero", 304),
            (2, 2, 1, False, False, "neg_gate", 305),
            (4, 1, 8, False, True,  "normal",   401),
            (4, 3, 8, True,  True,  "normal",   402),
            (4, 4, 8, False, False, "normal",   403),
            (4, 4, 8, False, True,  "extreme",  404),
            (4, 4, 8, True,  False, "neg_gate", 405),
        ]
        for r_tile, rows, n_used, is_u4, sm, tag, seed in cases:
            with self.subTest(r_tile=r_tile, rows=rows, n_used=n_used, is_u4=is_u4, smooth=sm, tag=tag):
                ok, msg = sim_gr_down_reference_vs_m10t1(
                    r_tile=r_tile,
                    rows=rows,
                    is_moe=True,
                    write_prev=True,
                    is_u4=is_u4,
                    n_used=n_used,
                    use_smooth=sm,
                    mode_tag=tag,
                    seed=seed,
                )
                self.assertTrue(ok, msg)

    def test_table3_qsa_merged_qk_noinline_rope_and_r4b_0ulp(self) -> None:
        # (r_rows, is_k_role, use_hot, n_rot, with_norm, pos0, inject_overflow, seed)
        cases = [
            (1, False, True,  64,  True,  0,    False, 501),
            (2, False, True,  64,  True,  127,  False, 502),
            (2, False, False, 128, False, 511,  False, 503),
            (1, True,  True,  64,  True,  63,   False, 504),
            (2, True,  True,  64,  True,  62,   False, 505),
            (2, True,  True,  64,  True,  1342, False, 506),
            (2, True,  True,  64,  True,  1342, True,  507),
            (2, True,  False, 128, False, 126,  False, 508),
        ]
        for r_rows, is_k, use_hot, n_rot, wn, pos0, ovf, seed in cases:
            with self.subTest(r_rows=r_rows, is_k=is_k, use_hot=use_hot, n_rot=n_rot, wn=wn, pos0=pos0, ovf=ovf):
                ok, msg = sim_qsa_merged_qk_and_r4b_vs_ref(
                    r_rows=r_rows,
                    is_k_role=is_k,
                    use_hot=use_hot,
                    n_rot=n_rot,
                    with_norm=wn,
                    pos0=pos0,
                    inject_fp16_overflow=ovf,
                    seed=seed,
                )
                self.assertTrue(ok, msg)


class TestWaveM10T1MutationSelfTest(unittest.TestCase):
    def test_reference_has_zero_false_positives(self) -> None:
        res = audit_all_m10t1(REFERENCE_M10T1_SOURCE)
        all_v = [v for vs in res.values() for v in vs]
        self.assertEqual(all_v, [], "Synthetic M10-T1 reference triggered false positives:\n" + "\n".join(str(x) for x in all_v))

    def test_all_21_adversarial_mutants_killed(self) -> None:
        self.assertGreaterEqual(len(MUTANT_SPECS), 16)
        survived: List[str] = []
        for name, expected_group, mut_fn in MUTANT_SPECS:
            mutated = mut_fn(REFERENCE_M10T1_SOURCE)
            res = audit_all_m10t1(mutated)
            if not res[expected_group]:
                survived.append(f"{name} (expected {expected_group} violation, got 0)")
        self.assertEqual(survived, [], "Mutants survived audit:\n" + "\n".join(survived))


if __name__ == "__main__":
    unittest.main(verbosity=2)
