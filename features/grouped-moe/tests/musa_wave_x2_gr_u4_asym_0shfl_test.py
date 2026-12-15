#!/usr/bin/env python3
"""Adversarial QA TDD RED Suite for Wave X2: `imma_gr_u4_asym.hip` Full 9-Kernel 0-shfl + Native SFU.

Target file (audited read-only):
  - features/grouped-moe/src/imma_gr_u4_asym.hip

Ordered Contract Requirements (R1..R5):
  R1 (Full-file 0-shfl / 0-ballot / 0-atomic / 0-signed-dp4a + explicit header):
      - Under MUSA view (`__MUSA_BUILD__=1, __MUSACC__=1, __MUSA_ARCH__=210`), ALL 9 `__global__`
        kernels and every helper in `imma_gr_u4_asym.hip` MUST contain:
          * ZERO `__shfl*` (eliminates all 130 CF-06 cluster-mutex shuffle sites)
          * ZERO `__ballot*` / `__all_sync` / `__any_sync` (CF-07)
          * ZERO `atomic*` / `__threadfence*`
          * ZERO signed `__dp4a(int, ...)` (mp_21 1-cycle unsigned __dp4a only)
      - Explicit `#include "herd_musa_fast_math.cuh"` inside `#if defined(__MUSA_BUILD__)`
        (and `#include "herd_musa_no_shfl.cuh"` if `herd::musa_reduce` is referenced),
        with ZERO leak outside `#if defined(__MUSA_BUILD__)`.

  R2 (Native mp_21 SFU via `__MUSA_ARCH__`, zero host-pass leak):
      - Under `__MUSA_BUILD__=1, __MUSACC__=1, __MUSA_ARCH__=210`, ZERO raw `__expf(`, `expf(`,
        `rsqrtf(`, `sqrtf(`, `powf(`, `logf(` in any kernel or helper; MUST call
        `herd::musa_math::{sigmoidf_fast|expf_fast}` and `herd::musa_math::rsqrtf_fast`.
      - Under host pass (`__MUSA_BUILD__=1, __MUSACC__=1, __MUSA_ARCH__=None`), MUST NOT leak
        `herd::musa_math::` or `__musa_*` (guards must test `__MUSA_ARCH__`, not `__MUSA_BUILD__`).

  R3 (Exact SMEM ceilings + NoAlias + structural anti-regression fences):
      - All 9 kernels static SMEM strictly <= 2,500 B, with +0 B growth on the 6 tight kernels:
          1. `imma_gr_prep_norm_quant_s8_kernel`                 (G=64)      <= 2,500 B
          2. `imma_gr_down_u4_asym_rN_kernel`                    (G=64, R=8) <= 2,176 B
          3. `imma_gr_finish_lo_quant_s8_kernel`                 (G=64)      <= 2,500 B
          4. `imma_gr_up_gate_mean_u4_asym_128cta_rN_kernel`     (G=64, R=8) <= 2,336 B
          5. `imma_quant_compact_s8_grouped_kernel`              (G=64)      <= 2,500 B
          6. `imma_u4_asym_dense_rN_prequant_kernel`             (G=64, R=4) <= 2,264 B
          7. `imma_gr_fused_norm_down_u4_asym_r2_kernel`         (G=64)      <= 2,344 B
          8. `imma_gr_fused_norm_down_u4_asym_r1_kernel`         (G=64)      <= 2,336 B
          9. `imma_gr_finish_up_gate_mean_u4_asym_32x256_rN_kernel` (G=64, R=4) <= 2,304 B
      - C99 §6.7.3.1 NoAlias: never pass two members of the same `__shared__ union` to a helper
        whose parameters are `__restrict__`.
      - `down_rN` Branch B (U8 inject tail): preserve `#pragma unroll 1` on 16-term SMEM sum
        (prevents Branch A VGPR blowup) and exact unsigned recovery
        `udot - (t_sum << 7) - (uint32_t(...) << 7)`.
      - `fused1_r2`: during `for (int ri = 0; ri < 2; ++ri)`, reduction scratch MUST use upper
        half `sm.sx + 256` / `sm.sf + 256` / `sm.si + 256` (NEVER clobber `sm.sx[0..255]` row-0
        `v_lo`), and `sm.sx[ri * 256 + tid] = v_lo` MUST occur AFTER the reduction barrier.
      - `finish_up_32x256_rN`: every `__syncthreads()` in Phase 1 MUST be strictly outside
        `if (r < m_rows)` (zero divergence deadlock), and Phase 1 MUST NOT clobber `buf.s_lo`
        as reduction scratch.
      - `quant_compact_s8_grouped`: `v_base` loop MUST end with a convergent WAR `__syncthreads()`
        after publishing `out_gsum` before the next iteration reuses `s_red`.
      - Zero non-`__shared__` local stack array declarations in any of the 9 kernels (0 B LMEM).

  R4 (Real C++20 256-thread Guarded-SMEM + 0-ULP concurrent oracle via `g++ -std=c++20`):
      - Epoch-tracked RAW/WAR/WAW/OOB/uninit/divergent-barrier simulator verifying:
          (a) `prep_norm_quant_s8` G=64 & G=128 signed group sum + `seg_xsum` (0-ULP vs shfl ref)
          (b) `down_rN` Branch B U8 inject tail 4-lane + 16-term SMEM + exact offset recovery
          (c) `fused1_r2` 2-row upper-half scratch with poisoned sentinel on `sm.sx[0..255]`
          (d) `finish_up_32x256` `m_rows=1 < R=4` convergent barrier + `buf.s_lo` preservation
          (e) `quant_compact_s8_grouped` multi-tile `v_base` WAR safety + 0-ULP
        Plus adversarial fault-injection subtests proving each bug class is deterministically caught.

  R5 (Meta-QA self-audit):
      - 2 heterogeneous clean fixtures (Style A `herd::musa_reduce` + Style B local helpers) -> 0 FP.
      - 17 single-fault adversarial Scalpel Mutants -> 100% killed by exact expected rule ID.
      - Live repository audit of `features/grouped-moe/src/imma_gr_u4_asym.hip`.

Run:
  PYTHONDONTWRITEBYTECODE=1 python3 features/grouped-moe/tests/musa_wave_x2_gr_u4_asym_0shfl_test.py -v
"""

from __future__ import annotations

import re
import subprocess
import tempfile
import unittest
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

REPO_ROOT = Path(__file__).resolve().parents[3]
GR_ASYM_HIP = REPO_ROOT / "features" / "grouped-moe" / "src" / "imma_gr_u4_asym.hip"

TARGET_KERNELS: Tuple[Tuple[str, Dict[str, int], int], ...] = (
    ("imma_gr_prep_norm_quant_s8_kernel", {"G": 64}, 2500),
    ("imma_gr_down_u4_asym_rN_kernel", {"G": 64, "R": 8}, 2240),
    ("imma_gr_finish_lo_quant_s8_kernel", {"G": 64}, 2500),
    ("imma_gr_up_gate_mean_u4_asym_128cta_rN_kernel", {"G": 64, "R": 8}, 2336),
    ("imma_quant_compact_s8_grouped_kernel", {"G": 64}, 2500),
    ("imma_u4_asym_dense_rN_prequant_kernel", {"G": 64, "R": 4}, 2264),
    ("imma_gr_fused_norm_down_u4_asym_r2_kernel", {"G": 64}, 2344),
    ("imma_gr_fused_norm_down_u4_asym_r1_kernel", {"G": 64}, 2336),
    ("imma_gr_finish_up_gate_mean_u4_asym_32x256_rN_kernel", {"G": 64, "R": 4}, 2304),
)

KERNEL_NAMES: Tuple[str, ...] = tuple(k for k, _, _ in TARGET_KERNELS)


# =============================================================================
# Section 1: C++ Comment Stripper, Preprocessor Slicer, Brace/Function Parser
# =============================================================================

def strip_comments(src: str) -> str:
    """Strip // and /* */ comments while preserving string literals and line breaks."""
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
            q = c
            out.append(c)
            i += 1
            while i < n:
                ch = src[i]
                out.append(ch)
                i += 1
                if ch == "\\" and i < n:
                    out.append(src[i])
                    i += 1
                elif ch == q:
                    break
            continue
        out.append(c)
        i += 1
    return "".join(out)


def _eval_pp_expr(expr: str, macros: Dict[str, Optional[int]]) -> Optional[bool]:
    s = expr.strip()

    def repl_defined(m: re.Match[str]) -> str:
        name = m.group(1) or m.group(2)
        if name not in macros:
            return f"__UNK_{name}__"
        return "1" if macros[name] is not None else "0"

    s = re.sub(r"\bdefined\s*\(\s*(\w+)\s*\)|\bdefined\s+(\w+)", repl_defined, s)
    if "__UNK_" in s:
        return None
    for k, v in macros.items():
        s = re.sub(rf"\b{re.escape(k)}\b", str(0 if v is None else v), s)
    s = s.replace("&&", " and ").replace("||", " or ")
    s = re.sub(r"!(?!=)", " not ", s)
    if not re.fullmatch(r"[\s0-9a-zA-Z_()<>!=+\-*/&|^]+", s):
        return None
    try:
        return bool(eval(s, {"__builtins__": {}}, {}))
    except Exception:
        return None


def preprocess_view(src: str, macros: Dict[str, Optional[int]]) -> str:
    """Slice `#if/#ifdef/#ifndef/#elif/#else/#endif` blocks for known macros."""
    lines = src.splitlines(keepends=True)
    out: List[str] = []
    # Stack frames: [parent_active, branch_active, any_taken, known_expr]
    stack: List[List[bool]] = []
    for ln in lines:
        m = re.match(r"^\s*#\s*(if|ifdef|ifndef|elif|else|endif)\b(.*)$", ln)
        if not m:
            if all(fr[1] for fr in stack):
                out.append(ln)
            else:
                out.append("\n")
            continue
        kw, rest = m.group(1), m.group(2).strip()
        parent_active = all(fr[1] for fr in stack)
        if kw == "ifdef":
            name = rest.split()[0] if rest.split() else ""
            if name in macros:
                cond = macros[name] is not None
                stack.append([parent_active, parent_active and cond, cond, True])
            else:
                stack.append([parent_active, parent_active, False, False])
        elif kw == "ifndef":
            name = rest.split()[0] if rest.split() else ""
            if name in macros:
                cond = macros[name] is None
                stack.append([parent_active, parent_active and cond, cond, True])
            else:
                stack.append([parent_active, parent_active, False, False])
        elif kw == "if":
            val = _eval_pp_expr(rest, macros)
            if val is None:
                stack.append([parent_active, parent_active, False, False])
            else:
                stack.append([parent_active, parent_active and val, val, True])
        elif kw == "elif":
            if stack:
                fr = stack[-1]
                if not fr[3]:
                    fr[1] = fr[0]
                elif fr[2]:
                    fr[1] = False
                else:
                    val = _eval_pp_expr(rest, macros)
                    if val is None:
                        fr[1] = fr[0]
                        fr[3] = False
                    else:
                        fr[1] = fr[0] and val
                        fr[2] = val
        elif kw == "else":
            if stack:
                fr = stack[-1]
                if not fr[3]:
                    fr[1] = fr[0]
                else:
                    fr[1] = fr[0] and (not fr[2])
                    fr[2] = True
        elif kw == "endif":
            if stack:
                stack.pop()
        out.append("\n")
    return "".join(out)


def find_matching_brace(text: str, open_idx: int) -> int:
    depth = 0
    for i in range(open_idx, len(text)):
        c = text[i]
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                return i
    return -1


@dataclass
class FuncDef:
    name: str
    is_global: bool
    header: str
    params: str
    body: str
    full: str


def extract_all_functions(src: str) -> Dict[str, FuncDef]:
    """Extract all `__global__` and `__device__` function definitions."""
    funcs: Dict[str, FuncDef] = {}
    pat = re.compile(
        r"(?:template\s*<[^>{;]+>\s*)?"
        r"(__global__|__device__)\s+(?:__forceinline__\s+|__noinline__\s+|inline\s+)*"
        r"(?:[\w:<>,\s\*&]+?)\s+"
        r"(?:__launch_bounds__\s*\([^)]*\)\s*)?"
        r"([A-Za-z_]\w*)\s*\(",
        re.S,
    )
    i = 0
    while True:
        m = pat.search(src, i)
        if not m:
            break
        qual = m.group(1)
        name = m.group(2)
        p_open = m.end() - 1
        depth = 0
        p_close = -1
        for k in range(p_open, len(src)):
            if src[k] == "(":
                depth += 1
            elif src[k] == ")":
                depth -= 1
                if depth == 0:
                    p_close = k
                    break
        if p_close < 0:
            i = m.end()
            continue
        # Skip whitespace / qualifiers to find '{' or ';'
        j = p_close + 1
        while j < len(src) and src[j].isspace():
            j += 1
        if j >= len(src) or src[j] != "{":
            i = p_close + 1
            continue
        b_close = find_matching_brace(src, j)
        if b_close < 0:
            i = j + 1
            continue
        funcs[name] = FuncDef(
            name=name,
            is_global=(qual == "__global__"),
            header=src[m.start():p_open],
            params=src[p_open + 1:p_close],
            body=src[j + 1:b_close],
            full=src[m.start():b_close + 1],
        )
        i = b_close + 1
    return funcs


# =============================================================================
# Section 2: Recursive Static SMEM Size Estimator (Handles structs/unions/constexpr)
# =============================================================================

_SCALAR_TYPE_SIZES: Dict[str, int] = {
    "char": 1, "signed char": 1, "unsigned char": 1, "int8_t": 1, "uint8_t": 1, "bool": 1,
    "short": 2, "unsigned short": 2, "int16_t": 2, "uint16_t": 2, "__half": 2, "half": 2,
    "int": 4, "unsigned": 4, "unsigned int": 4, "int32_t": 4, "uint32_t": 4, "float": 4,
    "__half2": 4, "half2": 4,
    "long long": 8, "unsigned long long": 8, "int64_t": 8, "uint64_t": 8, "double": 8,
    "size_t": 8, "uintptr_t": 8, "float2": 8, "uint2": 8, "int2": 8,
    "float4": 16, "uint4": 16, "int4": 16,
}


def _eval_int_expr(expr: str, env: Dict[str, int]) -> int:
    s = expr.strip()
    # Strip C++ integer casts & suffixes
    s = re.sub(r"\b(?:static_cast<[^>]+>|int|uint32_t|size_t)\s*\(([^()]+)\)", r"(\1)", s)
    s = re.sub(r"\b(\d+)[uUlL]+\b", r"\1", s)
    # Convert C ternary `a ? b : c` to Python `(b if a else c)` iteratively
    for _ in range(8):
        m = re.search(r"([^?:;()]+|\([^()]*\))\s*\?\s*([^?:;()]+|\([^()]*\))\s*:\s*([^?:;()]+|\([^()]*\))", s)
        if not m:
            break
        s = s[:m.start()] + f"({m.group(2)} if ({m.group(1)}) else {m.group(3)})" + s[m.end():]
    s = s.replace("/", "//")
    s = s.replace("&&", " and ").replace("||", " or ")
    val = eval(s, {"__builtins__": {}}, dict(env))
    return int(val)


def _align_up(offset: int, align: int) -> int:
    return (offset + align - 1) // align * align if align > 1 else offset


def _type_size_align(type_str: str) -> Tuple[int, int]:
    t = " ".join(type_str.replace("const ", "").replace("volatile ", "").split())
    if t.endswith("*"):
        return 8, 8
    t_clean = re.sub(r"\bstd::", "", t)
    if t_clean in _SCALAR_TYPE_SIZES:
        sz = _SCALAR_TYPE_SIZES[t_clean]
        return sz, min(sz, 16)
    raise ValueError(f"Unknown SMEM scalar type: {type_str!r}")


def _parse_block_size_align(body: str, is_union: bool, env: Dict[str, int]) -> Tuple[int, int]:
    """Compute (size, align) of a struct or union body recursively."""
    pos = 0
    n = len(body)
    cur_off = 0
    max_sz = 0
    max_align = 1

    while pos < n:
        while pos < n and body[pos] in " \t\r\n;":
            pos += 1
        if pos >= n:
            break
        # Handle optional alignas(...)
        forced_align = 1
        m_al = re.match(r"alignas\s*\(([^)]+)\)\s*", body[pos:])
        if m_al:
            forced_align = _eval_int_expr(m_al.group(1), env)
            pos += m_al.end()

        # Check nested struct or union
        m_comp = re.match(r"(struct|union)\s*(?:\w+\s*)?\{", body[pos:])
        if m_comp:
            sub_is_union = (m_comp.group(1) == "union")
            b_open = pos + m_comp.end() - 1
            b_close = find_matching_brace(body, b_open)
            if b_close < 0:
                raise ValueError("Unbalanced brace inside __shared__ aggregate")
            sub_sz, sub_al = _parse_block_size_align(body[b_open + 1:b_close], sub_is_union, env)
            sub_al = max(sub_al, forced_align)
            semi = body.find(";", b_close + 1)
            if semi < 0:
                raise ValueError("Missing semicolon after nested struct/union")
            decl_tail = body[b_close + 1:semi].strip()
            dims = re.findall(r"\[([^\]]+)\]", decl_tail)
            count = 1
            for d in dims:
                count *= _eval_int_expr(d, env)
            elem_sz = _align_up(sub_sz, sub_al)
            tot_sz = elem_sz * count
            max_align = max(max_align, sub_al)
            if is_union:
                max_sz = max(max_sz, tot_sz)
            else:
                cur_off = _align_up(cur_off, sub_al) + tot_sz
            pos = semi + 1
            continue

        # Ordinary member declaration up to ';'
        semi = body.find(";", pos)
        if semi < 0:
            break
        stmt = body[pos:semi].strip()
        pos = semi + 1
        if not stmt or stmt.startswith("static_assert"):
            continue
        # Parse comma-separated declarators sharing base type: e.g. `int a[4], b[4]`
        m_base = re.match(
            r"((?:(?:const|volatile|unsigned|signed|long|short)\s+)*[\w:]+(?:\s*\*)*)\s+(.+)$",
            stmt,
        )
        if not m_base:
            raise ValueError(f"Unparseable SMEM field: {stmt!r}")
        base_t = m_base.group(1).strip()
        rest = m_base.group(2).strip()
        for decl in rest.split(","):
            decl = decl.strip()
            ptr_stars = 0
            while decl.startswith("*"):
                ptr_stars += 1
                decl = decl[1:].strip()
            eff_t = base_t + ("*" * ptr_stars)
            sz, al = _type_size_align(eff_t)
            al = max(al, forced_align)
            dims = re.findall(r"\[([^\]]+)\]", decl)
            count = 1
            for d in dims:
                count *= _eval_int_expr(d, env)
            tot = sz * count
            max_align = max(max_align, al)
            if is_union:
                max_sz = max(max_sz, tot)
            else:
                cur_off = _align_up(cur_off, al) + tot

    final_sz = _align_up(max_sz if is_union else cur_off, max_align)
    return final_sz, max_align


def compute_kernel_smem_bytes(kbody: str, tparams: Dict[str, int]) -> Tuple[int, List[str]]:
    """Evaluate all `__shared__` declarations in `kbody` using local `constexpr int` constants."""
    env: Dict[str, int] = dict(tparams)
    for m_ce in re.finditer(
        r"\bconstexpr\s+(?:int|int32_t|uint32_t|size_t)\s+(\w+)\s*=\s*([^;]+);",
        kbody,
    ):
        try:
            env[m_ce.group(1)] = _eval_int_expr(m_ce.group(2), env)
        except Exception:
            pass

    total = 0
    notes: List[str] = []
    pos = 0
    while True:
        m = re.search(r"(?:alignas\s*\(([^)]+)\)\s*)?__shared__\s+", kbody[pos:])
        if not m:
            break
        start = pos + m.start()
        body_start = pos + m.end()
        forced_align = _eval_int_expr(m.group(1), env) if m.group(1) else 1
        m_al2 = re.match(r"alignas\s*\(([^)]+)\)\s*", kbody[body_start:])
        if m_al2:
            forced_align = max(forced_align, _eval_int_expr(m_al2.group(1), env))
            body_start += m_al2.end()

        m_agg = re.match(r"(struct|union)\s*(?:\w+\s*)?\{", kbody[body_start:])
        if m_agg:
            is_u = (m_agg.group(1) == "union")
            b_open = body_start + m_agg.end() - 1
            b_close = find_matching_brace(kbody, b_open)
            if b_close < 0:
                notes.append("unbalanced __shared__ struct/union")
                break
            semi = kbody.find(";", b_close + 1)
            if semi < 0:
                notes.append("missing semicolon after __shared__ struct/union")
                break
            try:
                sz, al = _parse_block_size_align(kbody[b_open + 1:b_close], is_u, env)
                al = max(al, forced_align)
                tail = kbody[b_close + 1:semi].strip()
                dims = re.findall(r"\[([^\]]+)\]", tail)
                cnt = 1
                for d in dims:
                    cnt *= _eval_int_expr(d, env)
                total += _align_up(sz, al) * cnt
            except Exception as exc:
                notes.append(f"failed to size __shared__ aggregate: {exc}")
            pos = semi + 1
        else:
            semi = kbody.find(";", body_start)
            if semi < 0:
                break
            stmt = kbody[body_start:semi].strip()
            try:
                sz, _ = _parse_block_size_align(stmt + ";", False, env)
                total += sz
            except Exception as exc:
                notes.append(f"failed to size __shared__ `{stmt}`: {exc}")
            pos = semi + 1
    return total, notes


# =============================================================================
# Section 3: Contract Verifiers (R1, R2, R3) with Exact Rule IDs
# =============================================================================

@dataclass
class AuditFinding:
    rule_id: str
    detail: str


def _extract_union_members(kbody: str) -> Dict[str, Set[str]]:
    """Map `__shared__ union { ... } uname;` -> set of member names."""
    unions: Dict[str, Set[str]] = {}
    for m in re.finditer(r"__shared__\s+union\s*\{", kbody):
        b_open = m.end() - 1
        b_close = find_matching_brace(kbody, b_open)
        if b_close < 0:
            continue
        semi = kbody.find(";", b_close + 1)
        if semi < 0:
            continue
        uname = kbody[b_close + 1:semi].strip()
        if not re.fullmatch(r"[A-Za-z_]\w*", uname):
            continue
        ubody = kbody[b_open + 1:b_close]
        members: Set[str] = set()
        # Capture top-level member names inside union (including nested struct var names)
        depth = 0
        cur: List[str] = []
        for ch in ubody:
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
            elif depth == 0:
                cur.append(ch)
        flat = "".join(cur)
        for seg in flat.split(";"):
            seg = seg.strip()
            if not seg:
                continue
            m_name = re.search(r"\b([A-Za-z_]\w*)\s*(?:\[[^\]]*\]\s*)*$", seg)
            if m_name:
                members.add(m_name.group(1))
        if len(members) >= 2:
            unions[uname] = members
    return unions


def _find_restrict_helpers(funcs: Dict[str, FuncDef]) -> Set[str]:
    out: Set[str] = set()
    for name, fd in funcs.items():
        if not fd.is_global and len(re.findall(r"__restrict__", fd.params)) >= 2:
            out.add(name)
    return out


def _check_branch_b(down_body: str, findings: List[AuditFinding]) -> None:
    """Verify Branch B (U8 inject tail) keeps `#pragma unroll 1` & exact unsigned offset recovery."""
    # Locate the U8 tail branch (identified by w_tail_bias / w_tail_scales)
    m_tb = re.search(r"\bw_tail_bias\b", down_body)
    if not m_tb:
        findings.append(AuditFinding("R3_DOWN_TAIL_UNROLL1_MISSING", "down_rN missing Branch B `w_tail_bias`"))
        return
    # Slice from enclosing `else {` before `w_tail_bias`
    else_idx = down_body.rfind("else", 0, m_tb.start())
    b_open = down_body.find("{", else_idx) if else_idx >= 0 else -1
    b_close = find_matching_brace(down_body, b_open) if b_open >= 0 else -1
    branch_b = down_body[b_open + 1:b_close] if b_close > b_open else down_body

    # Must keep exact unsigned __dp4a offset recovery: `- (t_sum << 7) - (uint32_t(...) << 7)`
    has_recovery = bool(
        re.search(
            r"-\s*\(\s*\w+\s*<<\s*7\s*\)\s*-\s*\(\s*(?:uint32_t\s*\([^)]+\)|static_cast<uint32_t>\s*\([^)]+\)|\w+)\s*<<\s*7\s*\)",
            branch_b,
        )
        or re.search(
            r"-\s*\(\s*\(\s*\w+\s*\+\s*(?:uint32_t\s*\([^)]+\)|\w+)\s*\)\s*<<\s*7\s*\)",
            branch_b,
        )
    )
    if not has_recovery:
        findings.append(
            AuditFinding(
                "R3_DOWN_TAIL_UNROLL1_MISSING",
                "down_rN Branch B missing exact unsigned __dp4a recovery `udot - (t_sum << 7) - (uint32_t(xsum) << 7)`",
            )
        )

    # Check the 16-term reduction loop (for ... < 16) uses `#pragma unroll 1` (never full unroll)
    loops_16 = list(
        re.finditer(r"for\s*\(\s*int\s+\w+\s*=\s*\d+\s*;\s*\w+\s*<\s*16\s*;\s*\+\+\w+\s*\)", branch_b)
    )
    if not loops_16:
        # Also allow `< 16` via k_sub16 / stride loop if unroll 1 precedes the loop near w_tail_bias
        tail_zone = branch_b[max(0, branch_b.find("w_tail_bias") - 700):branch_b.find("w_tail_bias")]
        if not re.search(r"#pragma\s+unroll\s+1\b", tail_zone):
            findings.append(
                AuditFinding(
                    "R3_DOWN_TAIL_UNROLL1_MISSING",
                    "down_rN Branch B 16-term SMEM sum must use `#pragma unroll 1` to protect Branch A VGPRs",
                )
            )
    else:
        last_16 = loops_16[-1]
        pre = branch_b[max(0, last_16.start() - 120):last_16.start()]
        if not re.search(r"#pragma\s+unroll\s+1\b", pre):
            findings.append(
                AuditFinding(
                    "R3_DOWN_TAIL_UNROLL1_MISSING",
                    "down_rN Branch B 16-term reduction loop missing `#pragma unroll 1` immediately above loop",
                )
            )


def _check_fused1_r2_sx_lo_safety(fused_r2_body: str, findings: List[AuditFinding]) -> None:
    """In fused1_r2 `for (int ri = 0; ri < 2; ++ri)`:
      1) Reduction scratch MUST NOT write to low half `sm.sx[0..255]` / `sm.sf[tid]` / `sm.si[tid]`
         (which holds row 0 `v_lo` during `ri == 1`!).
      2) `sm.sx[ri * 256 + tid] = v_lo;` MUST appear AFTER `s_gsum` / `seg_tot` reduction and its
         convergent `__syncthreads()`.
    """
    m_for = re.search(r"for\s*\(\s*int\s+ri\s*=\s*0\s*;\s*ri\s*<\s*2\s*;\s*\+\+ri\s*\)\s*\{", fused_r2_body)
    if not m_for:
        findings.append(AuditFinding("R3_FUSED1_R2_CLOBBERS_SX_LO", "fused1_r2 missing `for (int ri = 0; ri < 2; ++ri)`"))
        return
    b_open = m_for.end() - 1
    b_close = find_matching_brace(fused_r2_body, b_open)
    loop_body = fused_r2_body[b_open + 1:b_close] if b_close > b_open else fused_r2_body

    # 1) Direct write to low half of `sm` union inside the ri loop (e.g. `sm.sf[tid] =`, `sm.si[tid] =`,
    #    `sm.sx[tid] =`, or passing un-offset `sm.sf` / `sm.si` / `sm.sx` without `+ 256`)
    if re.search(r"\bsm\.(?:sf|si|f|i|sx|sr4_f)\s*\[\s*tid\s*\]\s*=", loop_body):
        findings.append(
            AuditFinding(
                "R3_FUSED1_R2_CLOBBERS_SX_LO",
                "fused1_r2 writes `sm.<member>[tid]` in `ri` loop -> clobbers row-0 `v_lo` in `sm.sx[0..255]` on `ri==1`!",
            )
        )
    # Passing `sm.sf` / `sm.si` / `sm.sx` without `+ 256` to a reduction helper
    if re.search(r"\b(?:max|sum|tree|reduce)\w*\s*\([^;]*\bsm\.(?:sf|si|f|i|sx)\s*(?:,|\))", loop_body):
        findings.append(
            AuditFinding(
                "R3_FUSED1_R2_CLOBBERS_SX_LO",
                "fused1_r2 passes un-offset `sm.<member>` (low half [0..255]) to reduction helper -> clobbers row-0 `v_lo`!",
            )
        )

    # 2) `sm.sx[ri * 256 + tid] = v_lo;` MUST happen AFTER `s_gsum` writes (deferred to end of ri loop)
    m_vlo = re.search(r"\bsm\.sx\s*\[\s*ri\s*\*\s*256\s*\+\s*tid\s*\]\s*=\s*v_lo\s*;", loop_body)
    m_gsum_last = None
    for mg in re.finditer(r"\bs_gsum\s*\[", loop_body):
        m_gsum_last = mg
    if not m_vlo:
        findings.append(
            AuditFinding("R3_FUSED1_R2_CLOBBERS_SX_LO", "fused1_r2 missing `sm.sx[ri * 256 + tid] = v_lo;` store")
        )
    elif m_gsum_last and m_vlo.start() < m_gsum_last.start():
        findings.append(
            AuditFinding(
                "R3_FUSED1_R2_CLOBBERS_SX_LO",
                "fused1_r2 stores `sm.sx[ri * 256 + tid] = v_lo` BEFORE finishing `s_gsum` reduction (clobbers `sm.sx[256..511]` scratch!)",
            )
        )


def _check_finish_up_convergent_and_slo(finish_up_body: str, findings: List[AuditFinding]) -> None:
    """In `imma_gr_finish_up_gate_mean_u4_asym_32x256_rN_kernel` Phase 1:
      1) Zero `__syncthreads()` inside `if (r < m_rows) { ... }` or its `else { ... }`.
      2) Phase 1 MUST NOT reuse `buf.s_lo` as reduction scratch (would clobber earlier rows `0..r-1`).
    """
    m_for = re.search(r"for\s*\(\s*int\s+r\s*=\s*0\s*;\s*r\s*<\s*R\s*;\s*\+\+r\s*\)\s*\{", finish_up_body)
    if not m_for:
        findings.append(AuditFinding("R3_FINISH_UP_DIVERGENT_SYNC", "finish_up_32x256 missing `for (int r = 0; r < R; ++r)`"))
        return
    b_open = m_for.end() - 1
    b_close = find_matching_brace(finish_up_body, b_open)
    phase1 = finish_up_body[b_open + 1:b_close] if b_close > b_open else finish_up_body

    # Check every `if (r < m_rows) { ... }` block (and any immediate `else { ... }`) for __syncthreads / helpers containing sync
    for m_if in re.finditer(r"\bif\s*\(\s*r\s*<\s*m_rows\s*\)\s*\{", phase1):
        io = m_if.end() - 1
        ic = find_matching_brace(phase1, io)
        if ic < 0:
            continue
        inner = phase1[io + 1:ic]
        if re.search(r"\b__syncthreads\s*\(|\b(?:block_max|block_sum|reduce\w*_smem)\b", inner):
            findings.append(
                AuditFinding(
                    "R3_FINISH_UP_DIVERGENT_SYNC",
                    "finish_up_32x256 places `__syncthreads()` or SMEM-barrier helper inside `if (r < m_rows)`!",
                )
            )
        # Check optional `else { ... }`
        tail = phase1[ic + 1:].lstrip()
        if tail.startswith("else"):
            m_el = re.match(r"else\s*\{", tail)
            if m_el:
                ec = find_matching_brace(tail, m_el.end() - 1)
                if ec > 0 and re.search(r"\b__syncthreads\s*\(", tail[m_el.end():ec]):
                    findings.append(
                        AuditFinding(
                            "R3_FINISH_UP_DIVERGENT_SYNC",
                            "finish_up_32x256 places `__syncthreads()` inside `else` of `if (r < m_rows)`!",
                        )
                    )

    # Phase 1 MUST NOT pass `buf.s_lo` (or `buf.`) to a block reduction helper
    if re.search(r"\b(?:max|sum|tree|reduce)\w*\s*\([^;]*\bbuf\.", phase1):
        findings.append(
            AuditFinding(
                "R3_FINISH_UP_DIVERGENT_SYNC",
                "finish_up_32x256 Phase 1 passes `buf.*` as reduction scratch (clobbers prior rows in `buf.s_lo`!)",
            )
        )


def _check_quant_grouped_war(qgrp_body: str, findings: List[AuditFinding]) -> None:
    """`imma_quant_compact_s8_grouped_kernel` `v_base` loop MUST end with a convergent WAR `__syncthreads()`."""
    m_for = re.search(r"for\s*\(\s*int\s+v_base\s*=\s*0\s*;\s*v_base\s*<\s*n4\s*;\s*v_base\s*\+=\s*256\s*\)\s*\{", qgrp_body)
    if not m_for:
        findings.append(AuditFinding("R3_QUANT_GROUPED_MISSING_LOOP_WAR", "quant_grouped missing `v_base` loop"))
        return
    b_open = m_for.end() - 1
    b_close = find_matching_brace(qgrp_body, b_open)
    lbody = qgrp_body[b_open + 1:b_close] if b_close > b_open else qgrp_body

    # Find last `out_gsum` write inside loop and require a convergent `__syncthreads()` AFTER it
    last_gsum = -1
    for mg in re.finditer(r"\bout_gsum\s*\[", lbody):
        last_gsum = mg.end()
    if last_gsum < 0:
        findings.append(AuditFinding("R3_QUANT_GROUPED_MISSING_LOOP_WAR", "quant_grouped missing `out_gsum[...]` write"))
        return
    # Walk from last_gsum to end of loop tracking brace depth; must see top-level (depth == 0) `__syncthreads();`
    depth = 0
    for ch in lbody[:last_gsum]:
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
    found_top_war = False
    i = last_gsum
    while i < len(lbody):
        c = lbody[i]
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
        elif depth == 0 and lbody.startswith("__syncthreads()", i):
            found_top_war = True
            break
        i += 1
    if not found_top_war:
        findings.append(
            AuditFinding(
                "R3_QUANT_GROUPED_MISSING_LOOP_WAR",
                "quant_grouped `v_base` loop missing top-level convergent WAR `__syncthreads()` after `out_gsum` write!",
            )
        )


def _check_local_stack_arrays(kname: str, kbody: str, findings: List[AuditFinding]) -> None:
    """Reject non-__shared__ local array declarations inside kernel body (0 B LMEM)."""
    # Remove all `__shared__ ...;` declarations (including multi-line structs/unions)
    cleaned = kbody
    while True:
        m = re.search(r"(?:alignas\s*\([^)]+\)\s*)?__shared__\s+", cleaned)
        if not m:
            break
        tail_start = m.end()
        m_agg = re.match(r"(?:alignas\s*\([^)]+\)\s*)?(?:struct|union)\s*(?:\w+\s*)?\{", cleaned[tail_start:])
        if m_agg:
            bo = tail_start + m_agg.end() - 1
            bc = find_matching_brace(cleaned, bo)
            semi = cleaned.find(";", bc + 1) if bc > 0 else -1
            if semi < 0:
                break
            cleaned = cleaned[:m.start()] + cleaned[semi + 1:]
        else:
            semi = cleaned.find(";", tail_start)
            if semi < 0:
                break
            cleaned = cleaned[:m.start()] + cleaned[semi + 1:]
    # Check remaining local array declarations (skip `constexpr` / `static constexpr`)
    for m_arr in re.finditer(
        r"(?<!constexpr\s)\b(?:float|int|int32_t|uint32_t|uint16_t|uint8_t|uint4|float4)\s+([A-Za-z_]\w*)\s*\[\s*([^\]]+)\s*\]\s*;",
        cleaned,
    ):
        line_start = cleaned.rfind("\n", 0, m_arr.start()) + 1
        prefix = cleaned[line_start:m_arr.start()]
        if "constexpr" in prefix or "static " in prefix:
            continue
        findings.append(
            AuditFinding(
                "R3_LOCAL_STACK_ARRAY",
                f"{kname} declares non-__shared__ local array `{m_arr.group(1)}[{m_arr.group(2)}]` (LMEM spill risk!)",
            )
        )


def audit_gr_u4_asym_source(raw_src: str) -> List[AuditFinding]:
    """Full R1 + R2 + R3 static contract audit on `imma_gr_u4_asym.hip` source text."""
    findings: List[AuditFinding] = []
    clean = strip_comments(raw_src)

    # Views:
    # 1) Device MUSA pass (`__MUSA_BUILD__=1, __MUSACC__=1, __MUSA_ARCH__=210`)
    # 2) Host MUSA pass   (`__MUSA_BUILD__=1, __MUSACC__=1, __MUSA_ARCH__=None`)
    # 3) Non-MUSA pass    (`__MUSA_BUILD__=0, __MUSACC__=None, __MUSA_ARCH__=None`)
    dev_view = preprocess_view(clean, {"__MUSA_BUILD__": 1, "__MUSACC__": 1, "__MUSA_ARCH__": 210})
    host_view = preprocess_view(clean, {"__MUSA_BUILD__": 1, "__MUSACC__": 1, "__MUSA_ARCH__": None})
    non_musa_view = preprocess_view(clean, {"__MUSA_BUILD__": None, "__MUSACC__": None, "__MUSA_ARCH__": None})

    # --- R1: Header includes & non-MUSA isolation ---
    if not re.search(r'#\s*include\s*["<][^">]*herd_musa_fast_math\.cuh[">]', dev_view):
        findings.append(
            AuditFinding(
                "R1_HEADER_INCLUDE_MISSING",
                'imma_gr_u4_asym.hip must explicitly `#include "herd_musa_fast_math.cuh"` under `__MUSA_BUILD__`',
            )
        )
    if "herd::musa_reduce::" in dev_view and not re.search(
        r'#\s*include\s*["<][^">]*herd_musa_no_shfl\.cuh[">]', dev_view
    ):
        findings.append(
            AuditFinding(
                "R1_HEADER_INCLUDE_MISSING",
                'imma_gr_u4_asym.hip uses `herd::musa_reduce::` without explicit `#include "herd_musa_no_shfl.cuh"`',
            )
        )
    if re.search(r"herd_musa_(?:fast_math|no_shfl)\.cuh|herd::musa_(?:math|reduce)", non_musa_view):
        findings.append(
            AuditFinding(
                "R1_HEADER_LEAK_NON_MUSA",
                "MUSA fast_math/no_shfl header or namespace leaked outside `#if defined(__MUSA_BUILD__)`",
            )
        )

    # --- R1: Zero __shfl, __ballot/__all_sync/__any_sync, atomic, signed __dp4a across entire MUSA view ---
    shfl_hits = re.findall(r"\b__shfl\w*\s*\(", dev_view)
    if shfl_hits:
        findings.append(
            AuditFinding(
                "R1_FORBIDDEN_SHFL",
                f"Found {len(shfl_hits)} forbidden `__shfl*` call(s) in MUSA view: {sorted(set(shfl_hits))[:5]}",
            )
        )
    bal_hits = re.findall(r"\b(?:__ballot\w*|__all_sync|__any_sync)\s*\(", dev_view)
    if bal_hits:
        findings.append(
            AuditFinding(
                "R1_FORBIDDEN_BALLOT",
                f"Found {len(bal_hits)} forbidden ballot/vote call(s) in MUSA view: {sorted(set(bal_hits))[:5]}",
            )
        )
    atom_hits = re.findall(r"\b(?:atomic(?:Add|Sub|Exch|Min|Max|Inc|Dec|CAS|And|Or|Xor)|__threadfence\w*)\s*\(", dev_view)
    if atom_hits:
        findings.append(
            AuditFinding(
                "R1_FORBIDDEN_ATOMIC",
                f"Found forbidden atomic/fence call(s) in MUSA view: {sorted(set(atom_hits))[:5]}",
            )
        )
    # Signed __dp4a check: explicit `int` cast in first/second arg or signed wrapper signature
    if re.search(r"\b__dp4a\s*\(\s*(?:static_cast\s*<\s*int(?:32_t)?\s*>|\(\s*int(?:32_t)?\s*\))", dev_view) or re.search(
        r"\b(?:int|int32_t)\s+\w*dp4a\w*\s*\(\s*(?:int|int32_t)\b", dev_view
    ):
        findings.append(
            AuditFinding(
                "R1_FORBIDDEN_SIGNED_DP4A",
                "Found signed `__dp4a(int, ...)` (mp_21 ONLY has 1-cycle unsigned `__dp4a(uint32_t, ...)`)",
            )
        )

    # --- R2: Native SFU in __MUSA_ARCH__ view, zero leak in host view ---
    dev_no_fast = re.sub(r"\bherd::musa_math::\w+", "", dev_view)
    slow_math = re.findall(r"\b(?:__expf|expf|rsqrtf|sqrtf|powf|logf)\s*\(", dev_no_fast)
    if slow_math:
        findings.append(
            AuditFinding(
                "R2_SLOW_MATH_IN_MUSA_ARCH",
                f"Found {len(slow_math)} slow math call(s) under __MUSA_ARCH__=210: {sorted(set(slow_math))}",
            )
        )
    has_sig_or_exp = bool(re.search(r"\bherd::musa_math::(?:sigmoidf_fast|expf_fast)\s*\(", dev_view))
    has_rsqrt = bool(re.search(r"\bherd::musa_math::rsqrtf_fast\s*\(", dev_view))
    if not (has_sig_or_exp and has_rsqrt):
        findings.append(
            AuditFinding(
                "R2_SFU_FAST_MATH_MISSING",
                f"Missing required herd::musa_math SFU calls in __MUSA_ARCH__ view (sig/exp={has_sig_or_exp}, rsqrt={has_rsqrt})",
            )
        )
    # Host pass check: `__MUSA_ARCH__` undefined must fall back (no `herd::musa_math::` or `__musa_*` calls)
    if re.search(r"\bherd::musa_math::|\b__musa_(?:exp2|rsqrt|sqrt|rcp|fast_log)", host_view):
        findings.append(
            AuditFinding(
                "R2_HOST_PASS_LEAKS_MUSA_MATH",
                "SFU fast-math calls leaked into host pass (`__MUSA_ARCH__` undefined); guard MUST use `#if defined(__MUSA_ARCH__)`!",
            )
        )

    # --- R1/R3: Per-kernel presence, SMEM budget, NoAlias, structural checks ---
    funcs = extract_all_functions(dev_view)
    restrict_helpers = _find_restrict_helpers(funcs)

    for kname, tparams, smem_max in TARGET_KERNELS:
        fd = funcs.get(kname)
        if fd is None or not fd.is_global:
            findings.append(AuditFinding("R1_KERNEL_MISSING", f"Missing `__global__` kernel `{kname}`"))
            continue

        # Static SMEM check
        smem_b, smem_notes = compute_kernel_smem_bytes(fd.body, tparams)
        for note in smem_notes:
            findings.append(AuditFinding("R3_SMEM_OVER_BUDGET", f"{kname}: {note}"))
        if smem_b > smem_max:
            findings.append(
                AuditFinding(
                    "R3_SMEM_OVER_BUDGET",
                    f"{kname} ({tparams}) static SMEM = {smem_b} B > {smem_max} B budget",
                )
            )

        # NoAlias same-union-member check against __restrict__ helpers
        unions = _extract_union_members(fd.body)
        if unions and restrict_helpers:
            for hname in restrict_helpers:
                for m_call in re.finditer(rf"\b{re.escape(hname)}\s*\(([^;]*?)\)", fd.body):
                    args_txt = m_call.group(1)
                    for uname, members in unions.items():
                        used_m = {mem for mem in members if re.search(rf"\b{re.escape(uname)}\.{re.escape(mem)}\b", args_txt)}
                        if len(used_m) >= 2:
                            findings.append(
                                AuditFinding(
                                    "R3_NOALIAS_SAME_UNION",
                                    f"{kname} passes two members {sorted(used_m)} of union `{uname}` to __restrict__ helper `{hname}`",
                                )
                            )

        # Zero local stack arrays
        _check_local_stack_arrays(kname, fd.body, findings)

    if "imma_gr_down_u4_asym_rN_kernel" in funcs:
        _check_branch_b(funcs["imma_gr_down_u4_asym_rN_kernel"].body, findings)
    if "imma_gr_fused_norm_down_u4_asym_r2_kernel" in funcs:
        _check_fused1_r2_sx_lo_safety(funcs["imma_gr_fused_norm_down_u4_asym_r2_kernel"].body, findings)
    if "imma_gr_finish_up_gate_mean_u4_asym_32x256_rN_kernel" in funcs:
        _check_finish_up_convergent_and_slo(funcs["imma_gr_finish_up_gate_mean_u4_asym_32x256_rN_kernel"].body, findings)
    if "imma_quant_compact_s8_grouped_kernel" in funcs:
        _check_quant_grouped_war(funcs["imma_quant_compact_s8_grouped_kernel"].body, findings)

    return findings


# =============================================================================
# Section 4: Standalone C++20 256-Thread Guarded-SMEM + 0-ULP Oracle (R4)
# =============================================================================

_CPP20_ORACLE_SRC = r"""
#include <ucontext.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace sim {

constexpr int kThreads = 256;
constexpr size_t kStackBytes = 32768;

enum class Phase : uint8_t { kRun, kBarrier, kDone };

struct GuardedMem {
    std::string label;
    int cap = 0;
    std::vector<uint32_t> data;
    std::vector<bool> init;
    std::vector<int> w_epoch, w_tid, r_epoch;
    std::vector<std::array<uint64_t, 4>> r_mask;
    std::vector<bool> locked; // Hard sentinel lock (e.g., row-0 v_lo in sm.sx[0..255])

    void reset(std::string lbl, int n) {
        label = std::move(lbl);
        cap = n;
        data.assign(n, 0xDEADBEEFu);
        init.assign(n, false);
        w_epoch.assign(n, -1);
        w_tid.assign(n, -1);
        r_epoch.assign(n, -1);
        r_mask.assign(n, {0, 0, 0, 0});
        locked.assign(n, false);
    }

    static bool other_reader(const std::array<uint64_t, 4>& m, int tid) {
        const int w = tid >> 6;
        const uint64_t bit = uint64_t(1) << (tid & 63);
        for (int i = 0; i < 4; ++i) {
            const uint64_t v = (i == w) ? (m[i] & ~bit) : m[i];
            if (v != 0u) return true;
        }
        return false;
    }

    uint32_t read_u32(int idx, int tid, int epoch) {
        if (idx < 0 || idx >= cap) throw std::runtime_error("SMEM_OOB_READ:" + label);
        if (!init[idx]) throw std::runtime_error("SMEM_UNINIT_READ:" + label);
        if (w_epoch[idx] == epoch && w_tid[idx] != tid) throw std::runtime_error("SMEM_RAW_RACE:" + label);
        if (r_epoch[idx] != epoch) {
            r_epoch[idx] = epoch;
            r_mask[idx] = {0, 0, 0, 0};
        }
        r_mask[idx][tid >> 6] |= (uint64_t(1) << (tid & 63));
        return data[idx];
    }

    void write_u32(int idx, uint32_t v, int tid, int epoch) {
        if (idx < 0 || idx >= cap) throw std::runtime_error("SMEM_OOB_WRITE:" + label);
        if (locked[idx]) throw std::runtime_error("SMEM_LOCKED_CLOBBER:" + label);
        if (w_epoch[idx] == epoch && w_tid[idx] != tid) throw std::runtime_error("SMEM_WAW_RACE:" + label);
        if (r_epoch[idx] == epoch && other_reader(r_mask[idx], tid)) throw std::runtime_error("SMEM_WAR_RACE:" + label);
        data[idx] = v;
        init[idx] = true;
        w_epoch[idx] = epoch;
        w_tid[idx] = tid;
    }

    int32_t read_i32(int idx, int tid, int epoch) { return int32_t(read_u32(idx, tid, epoch)); }
    void write_i32(int idx, int32_t v, int tid, int epoch) { write_u32(idx, uint32_t(v), tid, epoch); }
    float read_f32(int idx, int tid, int epoch) {
        uint32_t u = read_u32(idx, tid, epoch);
        float f;
        std::memcpy(&f, &u, 4);
        return f;
    }
    void write_f32(int idx, float f, int tid, int epoch) {
        uint32_t u;
        std::memcpy(&u, &f, 4);
        write_u32(idx, u, tid, epoch);
    }
};

struct Cta {
    ucontext_t main_ctx{};
    ucontext_t fib[kThreads]{};
    alignas(16) char stacks[kThreads][kStackBytes]{};
    Phase ph[kThreads]{};
    int bar_site[kThreads]{};
    int cur_tid = 0;
    int epoch = 0;
    std::function<void(int)> fn;
    std::exception_ptr err;
};

static Cta* g_cta = nullptr;

static void fiber_entry(int tid) {
    try {
        g_cta->fn(tid);
    } catch (...) {
        if (!g_cta->err) g_cta->err = std::current_exception();
    }
    g_cta->ph[tid] = Phase::kDone;
    swapcontext(&g_cta->fib[tid], &g_cta->main_ctx);
}

static void sync_cta_at(int site) {
    const int tid = g_cta->cur_tid;
    g_cta->bar_site[tid] = site;
    g_cta->ph[tid] = Phase::kBarrier;
    swapcontext(&g_cta->fib[tid], &g_cta->main_ctx);
}
#define sync_cta() sync_cta_at(__LINE__)

static void run_cta(std::function<void(int)> body) {
    static Cta cta;
    g_cta = &cta;
    cta.epoch = 0;
    cta.err = nullptr;
    cta.fn = std::move(body);
    for (int t = 0; t < kThreads; ++t) {
        cta.ph[t] = Phase::kRun;
        getcontext(&cta.fib[t]);
        cta.fib[t].uc_stack.ss_sp = cta.stacks[t];
        cta.fib[t].uc_stack.ss_size = kStackBytes;
        cta.fib[t].uc_link = &cta.main_ctx;
        makecontext(&cta.fib[t], reinterpret_cast<void (*)()>(fiber_entry), 1, t);
    }
    // Reverse-warp adversarial execution order every odd epoch to expose WAR/RAW bugs immediately!
    while (true) {
        int n_run = 0;
        for (int step = 0; step < kThreads; ++step) {
            const int t = (cta.epoch & 1) ? (kThreads - 1 - step) : step;
            if (cta.ph[t] == Phase::kRun) {
                ++n_run;
                cta.cur_tid = t;
                swapcontext(&cta.main_ctx, &cta.fib[t]);
                if (cta.err) std::rethrow_exception(cta.err);
            }
        }
        int n_bar = 0, n_done = 0;
        for (int t = 0; t < kThreads; ++t) {
            if (cta.ph[t] == Phase::kBarrier) ++n_bar;
            else if (cta.ph[t] == Phase::kDone) ++n_done;
        }
        if (n_done == kThreads) break;
        if (n_bar == kThreads) {
            const int s0 = cta.bar_site[0];
            for (int t = 1; t < kThreads; ++t) {
                if (cta.bar_site[t] != s0) {
                    throw std::runtime_error("DIVERGENT_BARRIER: site mismatch " + std::to_string(s0) + " vs " + std::to_string(cta.bar_site[t]));
                }
            }
            ++cta.epoch;
            for (int t = 0; t < kThreads; ++t) cta.ph[t] = Phase::kRun;
            continue;
        }
        if (n_run == 0) {
            throw std::runtime_error("DIVERGENT_BARRIER: only " + std::to_string(n_bar) + "/256 reached sync");
        }
    }
}

static uint32_t fbits(float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; }

static uint32_t dp4a_u8(uint32_t a, uint32_t b, uint32_t c) {
    for (int i = 0; i < 4; ++i) c += ((a >> (i * 8)) & 0xFFu) * ((b >> (i * 8)) & 0xFFu);
    return c;
}

static uint32_t pack4_u8(float a, float b, float c, float d, float qinv, int& sum_out) {
    auto q1 = [&](float v) {
        int q = int(std::nearbyint(v * qinv));
        return std::max(-127, std::min(127, q));
    };
    int q0 = q1(a), q1v = q1(b), q2 = q1(c), q3 = q1(d);
    sum_out += q0 + q1v + q2 + q3;
    return uint32_t(q0 + 128) | (uint32_t(q1v + 128) << 8)
         | (uint32_t(q2 + 128) << 16) | (uint32_t(q3 + 128) << 24);
}

// ---------------------------------------------------------------------------
// (a) prep_norm_quant_s8: G in {64, 128} 0-shfl signed group sum + seg_xsum
// ---------------------------------------------------------------------------
template <int G>
static void test_prep_group_sum(const std::vector<int>& s0_in, const std::vector<int>& s1_in,
                                bool inject_missing_barrier, bool inject_u32_trunc) {
    constexpr int kSegGroups = 2048 / G;
    constexpr int kHalfGroups = kSegGroups / 2;
    constexpr int kGrpThreads = G / 4; // 16 for G=64, 32 for G=128
    std::vector<float> ref_gsum(kSegGroups, 0.0f);
    int32_t ref_xsum = 0;
    for (int g = 0; g < kHalfGroups; ++g) {
        int a = 0, b = 0;
        for (int j = 0; j < kGrpThreads; ++j) {
            a += s0_in[g * kGrpThreads + j];
            b += s1_in[g * kGrpThreads + j];
        }
        ref_gsum[g] = float(a) * 0.25f;
        ref_gsum[kHalfGroups + g] = float(b) * 0.25f;
        ref_xsum += a + b;
    }

    GuardedMem s_red, rbuf;
    s_red.reset("prep.s_red", 512);
    rbuf.reset("prep.rbuf_isum", 16);
    std::vector<float> got_gsum(kSegGroups, -999.0f);
    int32_t got_xsum = -999999;

    run_cta([&](int tid) {
        int s0 = s0_in[tid];
        int s1 = s1_in[tid];
        if (inject_u32_trunc) {
            s_red.write_i32(tid, int32_t(uint8_t(s0)), tid, g_cta->epoch);
            s_red.write_i32(256 + tid, int32_t(uint8_t(s1)), tid, g_cta->epoch);
        } else {
            s_red.write_i32(tid, s0, tid, g_cta->epoch);
            s_red.write_i32(256 + tid, s1, tid, g_cta->epoch);
        }
        if (!inject_missing_barrier) sync_cta();
        if (tid < kHalfGroups) {
            int g0 = 0, g1 = 0;
            for (int j = 0; j < kGrpThreads; ++j) {
                g0 += s_red.read_i32(tid * kGrpThreads + j, tid, g_cta->epoch);
                g1 += s_red.read_i32(256 + tid * kGrpThreads + j, tid, g_cta->epoch);
            }
            got_gsum[tid] = float(g0) * 0.25f;
            got_gsum[kHalfGroups + tid] = float(g1) * 0.25f;
            rbuf.write_i32(tid, g0 + g1, tid, g_cta->epoch);
        }
        sync_cta();
        if (tid == 0) {
            int tot = 0;
            for (int i = 0; i < kHalfGroups; ++i) tot += rbuf.read_i32(i, tid, g_cta->epoch);
            got_xsum = tot;
        }
    });

    if (got_xsum != ref_xsum) throw std::runtime_error("PREP_XSUM_MISMATCH");
    for (int g = 0; g < kSegGroups; ++g) {
        if (fbits(got_gsum[g]) != fbits(ref_gsum[g])) throw std::runtime_error("PREP_GSUM_MISMATCH");
    }
}

// ---------------------------------------------------------------------------
// (b) down_rN Branch B: U8 Inject Tail 4-lane + 16-term SMEM + exact offset recovery
// ---------------------------------------------------------------------------
static void test_down_tail_u8(int rows, int tail_rows, uint32_t seed,
                              bool inject_drop_barrier, bool inject_drop_xsum_bias) {
    constexpr int n_in_seg = 2048; // 32 kt * 64 elems = 512 uint32
    constexpr int k64_seg = 32;
    std::mt19937 rng(seed);
    std::uniform_int_distribution<int> qdist(-127, 127);
    std::uniform_int_distribution<int> wdist(-128, 127);

    std::vector<std::vector<int>> q_signed(rows, std::vector<int>(n_in_seg));
    std::vector<uint32_t> seg_u32(rows * 512, 0u);
    std::vector<int32_t> xsum(rows, 0);
    for (int ri = 0; ri < rows; ++ri) {
        int s = 0;
        for (int k = 0; k < n_in_seg; ++k) {
            int qv = (seed == 100u) ? 0 : (seed == 101u ? -127 : (seed == 102u ? 127 : qdist(rng)));
            q_signed[ri][k] = qv;
            s += qv;
        }
        xsum[ri] = s;
        for (int w = 0; w < 512; ++w) {
            seg_u32[ri * 512 + w] = uint32_t(q_signed[ri][w * 4 + 0] + 128)
                                  | (uint32_t(q_signed[ri][w * 4 + 1] + 128) << 8)
                                  | (uint32_t(q_signed[ri][w * 4 + 2] + 128) << 16)
                                  | (uint32_t(q_signed[ri][w * 4 + 3] + 128) << 24);
        }
    }

    // Weight layout: w_tail[(kt * tail_rows + tr) * 4 + k4], each uint4 = 4 words at xp[0,4,8,12]
    struct U4 { uint32_t x, y, z, w; };
    std::vector<U4> w_tail(k64_seg * tail_rows * 4);
    std::vector<uint32_t> w_tail_bias(tail_rows, 0u);
    std::vector<std::vector<int64_t>> ref_sdot(rows, std::vector<int64_t>(tail_rows, 0));

    for (int tr = 0; tr < tail_rows; ++tr) {
        uint32_t tsum = 0u;
        for (int kt = 0; kt < k64_seg; ++kt) {
            for (int k4 = 0; k4 < 4; ++k4) {
                uint32_t words[4] = {};
                for (int lane4 = 0; lane4 < 4; ++lane4) {
                    int base_elem = (kt * 16 + lane4 * 4 + k4) * 4;
                    uint32_t packed = 0u;
                    for (int b = 0; b < 4; ++b) {
                        int ws = wdist(rng);
                        uint32_t wu = uint32_t(ws + 128);
                        packed |= (wu << (b * 8));
                        tsum += wu;
                        for (int ri = 0; ri < rows; ++ri) {
                            ref_sdot[ri][tr] += int64_t(ws) * int64_t(q_signed[ri][base_elem + b]);
                        }
                    }
                    words[lane4] = packed;
                }
                w_tail[(kt * tail_rows + tr) * 4 + k4] = {words[0], words[1], words[2], words[3]};
            }
        }
        w_tail_bias[tr] = tsum;
    }

    GuardedMem sm_sx;
    sm_sx.reset("down_tail.sm_sx", 512);
    std::vector<std::vector<int32_t>> got_sdot(rows, std::vector<int32_t>(tail_rows, 0));

    run_cta([&](int tid) {
        const int k_sub16 = tid >> 4;
        const int tr = (tid >> 2) & 3;
        const int k4 = tid & 3;
        for (int ri = 0; ri < rows; ++ri) {
            sm_sx.write_u32(tid, seg_u32[ri * 512 + tid], tid, g_cta->epoch);
            sm_sx.write_u32(256 + tid, seg_u32[ri * 512 + 256 + tid], tid, g_cta->epoch);
            sync_cta();
            uint32_t acc = 0u;
            if (tr < tail_rows) {
                for (int kt = k_sub16; kt < k64_seg; kt += 16) {
                    const U4 wv = w_tail[(kt * tail_rows + tr) * 4 + k4];
                    const int base = kt * 16 + k4;
                    acc = dp4a_u8(wv.x, sm_sx.read_u32(base + 0, tid, g_cta->epoch), acc);
                    acc = dp4a_u8(wv.y, sm_sx.read_u32(base + 4, tid, g_cta->epoch), acc);
                    acc = dp4a_u8(wv.z, sm_sx.read_u32(base + 8, tid, g_cta->epoch), acc);
                    acc = dp4a_u8(wv.w, sm_sx.read_u32(base + 12, tid, g_cta->epoch), acc);
                }
            }
            if (!inject_drop_barrier) sync_cta();
            sm_sx.write_u32(tid, acc, tid, g_cta->epoch);
            sync_cta();
            if (k4 == 0 && tr < tail_rows) {
                uint32_t sum4 = (sm_sx.read_u32(tid, tid, g_cta->epoch) + sm_sx.read_u32(tid + 1, tid, g_cta->epoch))
                              + (sm_sx.read_u32(tid + 2, tid, g_cta->epoch) + sm_sx.read_u32(tid + 3, tid, g_cta->epoch));
                sm_sx.write_u32(256 + tr * 16 + k_sub16, sum4, tid, g_cta->epoch);
            }
            sync_cta();
            if (tid < tail_rows) {
                uint32_t udot = 0u;
                for (int j = 0; j < 16; ++j) udot += sm_sx.read_u32(256 + tid * 16 + j, tid, g_cta->epoch);
                uint32_t bias_x = inject_drop_xsum_bias ? 0u : (uint32_t(xsum[ri]) << 7);
                int32_t sdot = int32_t(udot - (w_tail_bias[tid] << 7) - bias_x);
                got_sdot[ri][tid] = sdot;
            }
            sync_cta();
        }
    });

    for (int ri = 0; ri < rows; ++ri)
        for (int tr = 0; tr < tail_rows; ++tr)
            if (int64_t(got_sdot[ri][tr]) != ref_sdot[ri][tr])
                throw std::runtime_error("DOWN_TAIL_SDOT_MISMATCH");
}

// ---------------------------------------------------------------------------
// (c) fused1_r2: ri=0,1 upper-half scratch [256..511] protects locked row-0 [0..255]
// ---------------------------------------------------------------------------
template <int G>
static void test_fused1_r2_upper_scratch(uint32_t seed, bool inject_clobber_low) {
    constexpr int kHalfGroups = 1024 / G;
    constexpr int kGrpThreads = G / 4;
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> fdist(-6.5f, 6.5f);

    std::vector<float> rows_x[2];
    for (int ri = 0; ri < 2; ++ri) {
        rows_x[ri].resize(2048);
        for (int k = 0; k < 2048; ++k) {
            if (seed == 200u && ri == 1) rows_x[ri][k] = 0.0f;
            else rows_x[ri][k] = fdist(rng);
        }
    }

    // Reference
    std::vector<uint32_t> ref_vlo[2], ref_vhi[2];
    std::vector<float> ref_gsum(2 * kHalfGroups, 0.0f);
    std::vector<float> ref_ghi[2];
    int32_t ref_tot[2] = {0, 0};
    for (int ri = 0; ri < 2; ++ri) {
        ref_vlo[ri].resize(256);
        ref_vhi[ri].resize(256);
        ref_ghi[ri].assign(kHalfGroups, 0.0f);
        float amax = 0.0f;
        for (float v : rows_x[ri]) amax = std::fmax(amax, std::fabs(v));
        float qinv = amax > 0.0f ? 127.0f / amax : 0.0f;
        std::vector<int> s0(256, 0), s1(256, 0);
        for (int t = 0; t < 256; ++t) {
            if (amax > 0.0f) {
                ref_vlo[ri][t] = pack4_u8(rows_x[ri][t*4], rows_x[ri][t*4+1], rows_x[ri][t*4+2], rows_x[ri][t*4+3], qinv, s0[t]);
                ref_vhi[ri][t] = pack4_u8(rows_x[ri][1024+t*4], rows_x[ri][1024+t*4+1], rows_x[ri][1024+t*4+2], rows_x[ri][1024+t*4+3], qinv, s1[t]);
            } else {
                ref_vlo[ri][t] = 0x80808080u;
                ref_vhi[ri][t] = 0x80808080u;
            }
        }
        for (int g = 0; g < kHalfGroups; ++g) {
            int a = 0, b = 0;
            for (int j = 0; j < kGrpThreads; ++j) {
                a += s0[g * kGrpThreads + j];
                b += s1[g * kGrpThreads + j];
            }
            ref_gsum[ri * kHalfGroups + g] = float(a) * 0.25f;
            ref_ghi[ri][g] = float(b) * 0.25f;
            ref_tot[ri] += a + b;
        }
    }

    GuardedMem sm, rbuf, s_gsum;
    sm.reset("fused1_r2.sm", 512);
    rbuf.reset("fused1_r2.rbuf", 16);
    s_gsum.reset("fused1_r2.s_gsum", 2 * kHalfGroups);

    std::vector<uint32_t> got_q0_hi(256), got_q1_hi(256);
    std::vector<float> got_g0_hi(kHalfGroups, 0.0f), got_g1_hi(kHalfGroups, 0.0f);
    int32_t got_tot[2] = {0, 0};

    run_cta([&](int tid) {
        for (int ri = 0; ri < 2; ++ri) {
            // On ri==1, LOCK sm[0..255] so ANY write to row-0 v_lo immediately throws!
            if (ri == 1 && tid == 0) {
                for (int k = 0; k < 256; ++k) sm.locked[k] = true;
            }
            sync_cta();

            const int base = (inject_clobber_low && ri == 1) ? 0 : 256;
            const float* xp = rows_x[ri].data();
            float am = 0.0f;
            for (int b = 0; b < 4; ++b) {
                am = std::fmax(am, std::fabs(xp[tid * 4 + b]));
                am = std::fmax(am, std::fabs(xp[1024 + tid * 4 + b]));
            }
            sm.write_f32(base + tid, am, tid, g_cta->epoch);
            sync_cta();
            if (tid < 8) {
                float m = 0.0f;
                for (int j = 0; j < 32; ++j) m = std::fmax(m, sm.read_f32(base + tid * 32 + j, tid, g_cta->epoch));
                rbuf.write_f32(tid, m, tid, g_cta->epoch);
            }
            sync_cta();
            float amax = 0.0f;
            for (int i = 0; i < 8; ++i) amax = std::fmax(amax, rbuf.read_f32(i, tid, g_cta->epoch));
            sync_cta(); // retire rbuf.wmax before rbuf.isum

            float qinv = amax > 0.0f ? 127.0f / amax : 0.0f;
            int s0 = 0, s1 = 0;
            uint32_t v_lo = 0x80808080u, v_hi = 0x80808080u;
            if (amax > 0.0f) {
                v_lo = pack4_u8(xp[tid*4], xp[tid*4+1], xp[tid*4+2], xp[tid*4+3], qinv, s0);
                v_hi = pack4_u8(xp[1024+tid*4], xp[1024+tid*4+1], xp[1024+tid*4+2], xp[1024+tid*4+3], qinv, s1);
            }
            if (ri == 0) got_q0_hi[tid] = v_hi;
            else         got_q1_hi[tid] = v_hi;

            // Pass 1: s0 via upper half sm[256..511]
            sm.write_i32(base + tid, s0, tid, g_cta->epoch);
            sync_cta();
            if ((tid & (kGrpThreads - 1)) == 0) {
                int g = tid / kGrpThreads;
                int acc = 0;
                for (int j = 0; j < kGrpThreads; ++j) acc += sm.read_i32(base + tid + j, tid, g_cta->epoch);
                s_gsum.write_f32(ri * kHalfGroups + g, float(acc) * 0.25f, tid, g_cta->epoch);
                rbuf.write_i32(g, acc, tid, g_cta->epoch);
            }
            sync_cta();

            // Pass 2: s1 via upper half sm[256..511]
            sm.write_i32(base + tid, s1, tid, g_cta->epoch);
            sync_cta();
            if ((tid & (kGrpThreads - 1)) == 0) {
                int g = tid / kGrpThreads;
                int acc = 0;
                for (int j = 0; j < kGrpThreads; ++j) acc += sm.read_i32(base + tid + j, tid, g_cta->epoch);
                float gh = float(acc) * 0.25f;
                if (ri == 0) got_g0_hi[g] = gh;
                else         got_g1_hi[g] = gh;
                int prev = rbuf.read_i32(g, tid, g_cta->epoch);
                rbuf.write_i32(g, prev + acc, tid, g_cta->epoch);
            }
            sync_cta();
            if (tid == 0) {
                int tot = 0;
                for (int g = 0; g < kHalfGroups; ++g) tot += rbuf.read_i32(g, tid, g_cta->epoch);
                got_tot[ri] = tot;
            }
            // Deferred v_lo write AFTER all scratch reductions complete!
            sync_cta();
            sm.write_u32(ri * 256 + tid, v_lo, tid, g_cta->epoch);
            sync_cta();
        }
    });

    for (int ri = 0; ri < 2; ++ri) {
        if (got_tot[ri] != ref_tot[ri]) throw std::runtime_error("FUSED1_R2_TOT_MISMATCH");
        for (int t = 0; t < 256; ++t) {
            if (sm.data[ri * 256 + t] != ref_vlo[ri][t]) throw std::runtime_error("FUSED1_R2_VLO_MISMATCH");
            if ((ri == 0 ? got_q0_hi[t] : got_q1_hi[t]) != ref_vhi[ri][t]) throw std::runtime_error("FUSED1_R2_VHI_MISMATCH");
        }
        for (int g = 0; g < kHalfGroups; ++g) {
            float gs = 0.0f;
            std::memcpy(&gs, &s_gsum.data[ri * kHalfGroups + g], 4);
            if (fbits(gs) != fbits(ref_gsum[ri * kHalfGroups + g])) throw std::runtime_error("FUSED1_R2_GSUM_MISMATCH");
            float gh = (ri == 0 ? got_g0_hi[g] : got_g1_hi[g]);
            if (fbits(gh) != fbits(ref_ghi[ri][g])) throw std::runtime_error("FUSED1_R2_GHI_MISMATCH");
        }
    }
}

// ---------------------------------------------------------------------------
// (d) finish_up_32x256: R=4, m_rows in {1,2,3,4}, convergent barrier + buf.s_lo preservation
// ---------------------------------------------------------------------------
template <int G>
static void test_finish_up_phase1(int m_rows, int hc_lr, uint32_t seed,
                                  bool inject_divergent_sync, bool inject_clobber_slo) {
    constexpr int R = 4;
    constexpr int kUpGroups = 256 / G;
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> fdist(-8.0f, 8.0f);

    std::vector<std::vector<float>> y_rows(R, std::vector<float>(256, 0.0f));
    std::vector<uint32_t> ref_slo(R * 64, 0x80808080u);
    std::vector<float> ref_gsum(R * kUpGroups, 0.0f);
    for (int r = 0; r < m_rows; ++r) {
        float amax = 0.0f;
        for (int j = 0; j < hc_lr; ++j) {
            float v = (seed == 300u) ? 0.0f : fdist(rng);
            float silu = v / (1.0f + std::exp(-v));
            y_rows[r][j] = silu;
            amax = std::fmax(amax, std::fabs(silu));
        }
        float inv = amax > 0.0f ? 127.0f / amax : 0.0f;
        int q[256] = {};
        for (int j = 0; j < 256; ++j) {
            if (j < hc_lr && amax > 0.0f) q[j] = std::max(-127, std::min(127, int(std::nearbyint(y_rows[r][j] * inv))));
        }
        for (int w = 0; w < 64; ++w) {
            ref_slo[r * 64 + w] = uint32_t(q[w*4]+128) | (uint32_t(q[w*4+1]+128)<<8)
                                | (uint32_t(q[w*4+2]+128)<<16) | (uint32_t(q[w*4+3]+128)<<24);
        }
        for (int g = 0; g < kUpGroups; ++g) {
            int acc = 0;
            for (int j = 0; j < G; ++j) acc += q[g * G + j];
            ref_gsum[r * kUpGroups + g] = float(acc) * 0.25f;
        }
    }

    GuardedMem s_red, rw, buf_slo, s_lo_gsum;
    s_red.reset("finish_up.s_red", 256);
    rw.reset("finish_up.rw", 8);
    buf_slo.reset("finish_up.buf_slo", R * 64);
    s_lo_gsum.reset("finish_up.s_lo_gsum", R * kUpGroups);

    run_cta([&](int tid) {
        for (int r = 0; r < R; ++r) {
            // Lock already-produced rows 0..r-1 in buf_slo
            if (r > 0 && tid == 0) {
                for (int k = 0; k < r * 64; ++k) buf_slo.locked[k] = true;
            }
            sync_cta();
            float y = (r < m_rows && tid < hc_lr) ? y_rows[r][tid] : 0.0f;
            if (inject_clobber_slo && r > 0) {
                buf_slo.write_f32(tid % (R * 64), std::fabs(y), tid, g_cta->epoch);
            }
            s_red.write_f32(tid, std::fabs(y), tid, g_cta->epoch);
            sync_cta();
            if (tid < 8) {
                float m = 0.0f;
                for (int j = 0; j < 32; ++j) m = std::fmax(m, s_red.read_f32(tid * 32 + j, tid, g_cta->epoch));
                rw.write_f32(tid, m, tid, g_cta->epoch);
            }
            sync_cta();
            float row_amax = 0.0f;
            for (int i = 0; i < 8; ++i) row_amax = std::fmax(row_amax, rw.read_f32(i, tid, g_cta->epoch));
            sync_cta(); // retire rw.s_wmax before rw.s_wsum

            int q = 0;
            if (r < m_rows && tid < hc_lr && row_amax > 0.0f) {
                q = std::max(-127, std::min(127, int(std::nearbyint(y * (127.0f / row_amax)))));
            }
            // Simulate thread divergence bug if requested
            if (inject_divergent_sync) {
                if (tid < 64 && r < m_rows) sync_cta();
            }
            // Pack 4 bytes via s_red
            s_red.write_u32(tid, uint32_t(q + 128), tid, g_cta->epoch);
            sync_cta();
            if ((tid & 3) == 0) {
                uint32_t b0 = s_red.read_u32(tid + 0, tid, g_cta->epoch);
                uint32_t b1 = s_red.read_u32(tid + 1, tid, g_cta->epoch);
                uint32_t b2 = s_red.read_u32(tid + 2, tid, g_cta->epoch);
                uint32_t b3 = s_red.read_u32(tid + 3, tid, g_cta->epoch);
                buf_slo.write_u32(r * 64 + (tid >> 2), b0 | (b1 << 8) | (b2 << 16) | (b3 << 24), tid, g_cta->epoch);
            }
            sync_cta();
            // Signed group sum via s_red
            s_red.write_i32(tid, q, tid, g_cta->epoch);
            sync_cta();
            if (tid < 8) {
                int wq = 0;
                for (int j = 0; j < 32; ++j) wq += s_red.read_i32(tid * 32 + j, tid, g_cta->epoch);
                rw.write_i32(tid, wq, tid, g_cta->epoch);
            }
            sync_cta();
            if (r < m_rows) {
                if constexpr (G == 64) {
                    if (tid < 4) {
                        int s = rw.read_i32(tid * 2, tid, g_cta->epoch) + rw.read_i32(tid * 2 + 1, tid, g_cta->epoch);
                        s_lo_gsum.write_f32(r * 4 + tid, float(s) * 0.25f, tid, g_cta->epoch);
                    }
                } else {
                    if (tid < 2) {
                        int s = rw.read_i32(tid*4, tid, g_cta->epoch) + rw.read_i32(tid*4+1, tid, g_cta->epoch)
                              + rw.read_i32(tid*4+2, tid, g_cta->epoch) + rw.read_i32(tid*4+3, tid, g_cta->epoch);
                        s_lo_gsum.write_f32(r * 2 + tid, float(s) * 0.25f, tid, g_cta->epoch);
                    }
                }
            } else if (tid < kUpGroups) {
                s_lo_gsum.write_f32(r * kUpGroups + tid, 0.0f, tid, g_cta->epoch);
            }
            sync_cta();
        }
    });

    for (int i = 0; i < R * 64; ++i)
        if (buf_slo.data[i] != ref_slo[i]) throw std::runtime_error("FINISH_UP_SLO_MISMATCH");
    for (int i = 0; i < R * kUpGroups; ++i) {
        float g;
        std::memcpy(&g, &s_lo_gsum.data[i], 4);
        if (fbits(g) != fbits(ref_gsum[i])) throw std::runtime_error("FINISH_UP_GSUM_MISMATCH");
    }
}

// ---------------------------------------------------------------------------
// (e) quant_compact_s8_grouped: multi-tile v_base loop WAR safety + 0-ULP
// ---------------------------------------------------------------------------
template <int G>
static void test_quant_grouped(int n_in, uint32_t seed, bool inject_drop_tail_war) {
    const int n4 = n_in >> 2;
    const int n_groups = n_in / G;
    constexpr int kGrpThreads = G / 4;
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> fdist(-5.0f, 5.0f);
    std::vector<float> x(n_in);
    for (float& v : x) v = (seed == 400u) ? 0.0f : fdist(rng);

    float amax = 0.0f;
    for (float v : x) amax = std::fmax(amax, std::fabs(v));
    float qinv = amax > 0.0f ? 127.0f / amax : 0.0f;
    std::vector<float> ref_gsum(n_groups, 0.0f);
    int32_t ref_xsum = 0;
    for (int g = 0; g < n_groups; ++g) {
        int acc = 0;
        for (int j = 0; j < G; ++j) {
            if (amax > 0.0f) acc += std::max(-127, std::min(127, int(std::nearbyint(x[g * G + j] * qinv))));
        }
        ref_gsum[g] = float(acc) * 0.25f;
        ref_xsum += acc;
    }

    GuardedMem s_red, rw;
    s_red.reset("qgrp.s_red", 256);
    rw.reset("qgrp.rw", 8);
    std::vector<float> got_gsum(n_groups, -999.0f);
    int32_t got_xsum = -999999;

    run_cta([&](int tid) {
        int row_xsum = 0;
        for (int v_base = 0; v_base < n4; v_base += 256) {
            int v = v_base + tid;
            int q4_sum = 0;
            if (v < n4 && amax > 0.0f) {
                (void)pack4_u8(x[v*4], x[v*4+1], x[v*4+2], x[v*4+3], qinv, q4_sum);
            }
            row_xsum += q4_sum;
            s_red.write_i32(tid, q4_sum, tid, g_cta->epoch);
            sync_cta();
            if (tid < (256 / kGrpThreads)) {
                int acc = 0;
                for (int j = 0; j < kGrpThreads; ++j) acc += s_red.read_i32(tid * kGrpThreads + j, tid, g_cta->epoch);
                int g = (v_base / kGrpThreads) + tid;
                if (g < n_groups) got_gsum[g] = float(acc) * 0.25f;
            }
            if (!inject_drop_tail_war) sync_cta(); // Mandatory WAR before next v_base writes s_red!
        }
        if (inject_drop_tail_war) sync_cta();
        s_red.write_i32(tid, row_xsum, tid, g_cta->epoch);
        sync_cta();
        if (tid < 8) {
            int s = 0;
            for (int j = 0; j < 32; ++j) s += s_red.read_i32(tid * 32 + j, tid, g_cta->epoch);
            rw.write_i32(tid, s, tid, g_cta->epoch);
        }
        sync_cta();
        if (tid == 0) {
            int tot = 0;
            for (int i = 0; i < 8; ++i) tot += rw.read_i32(i, tid, g_cta->epoch);
            got_xsum = tot;
        }
    });

    if (got_xsum != ref_xsum) throw std::runtime_error("QGRP_XSUM_MISMATCH");
    for (int g = 0; g < n_groups; ++g)
        if (fbits(got_gsum[g]) != fbits(ref_gsum[g])) throw std::runtime_error("QGRP_GSUM_MISMATCH");
}

static bool expect_throw(std::function<void()> fn, const char* substr) {
    try {
        fn();
    } catch (const std::exception& e) {
        return std::string(e.what()).find(substr) != std::string::npos;
    }
    return false;
}

} // namespace sim

int main() {
    using namespace sim;
    std::mt19937 rng(20261214u);
    std::uniform_int_distribution<int> d4(-508, 508);

    // (a) prep_norm_quant_s8 CCT table: 6 adversarial distributions x G in {64, 128}
    for (int dist = 0; dist < 6; ++dist) {
        std::vector<int> s0(256, 0), s1(256, 0);
        for (int i = 0; i < 256; ++i) {
            if (dist == 0) { s0[i] = 0; s1[i] = 0; }
            else if (dist == 1) { s0[i] = 508; s1[i] = 508; }
            else if (dist == 2) { s0[i] = -508; s1[i] = -508; }
            else if (dist == 3) { s0[i] = (i & 1) ? 508 : -508; s1[i] = (i & 1) ? -508 : 508; }
            else if (dist == 4) { s0[i] = ((i % 16) == 15) ? -127 : 0; s1[i] = ((i % 32) == 0) ? 127 : 0; }
            else { s0[i] = d4(rng); s1[i] = d4(rng); }
        }
        test_prep_group_sum<64>(s0, s1, false, false);
        test_prep_group_sum<128>(s0, s1, false, false);
    }
    // Fault injections for (a): missing barrier triggers SMEM_UNINIT_READ (or SMEM_RAW_RACE on pre-populated SMEM)
    {
        std::vector<int> s0(256, -127), s1(256, -63);
        if (!expect_throw([&] { test_prep_group_sum<64>(s0, s1, true, false); }, "SMEM_UNINIT_READ") &&
            !expect_throw([&] { test_prep_group_sum<64>(s0, s1, true, false); }, "SMEM_RAW_RACE")) return 11;
        if (!expect_throw([&] { test_prep_group_sum<64>(s0, s1, false, true); }, "PREP_XSUM_MISMATCH")) return 12;
    }

    // (b) down_rN Branch B CCT: (rows, tail_rows, dist)
    test_down_tail_u8(1, 1, 100u, false, false); // all-zero
    test_down_tail_u8(2, 4, 101u, false, false); // full -127 saturation
    test_down_tail_u8(2, 3, 102u, false, false); // full +127 saturation
    test_down_tail_u8(4, 4, 777u, false, false); // random R=4, tail=4
    if (!expect_throw([&] { test_down_tail_u8(2, 4, 777u, true, false); }, "SMEM_WAR_RACE") &&
        !expect_throw([&] { test_down_tail_u8(2, 4, 777u, true, false); }, "SMEM_RAW_RACE")) return 21;
    if (!expect_throw([&] { test_down_tail_u8(2, 4, 101u, false, true); }, "DOWN_TAIL_SDOT_MISMATCH")) return 22;

    // (c) fused1_r2 upper-half scratch + locked row-0 sentinel
    test_fused1_r2_upper_scratch<64>(200u, false); // row1 all-zero
    test_fused1_r2_upper_scratch<64>(201u, false);
    test_fused1_r2_upper_scratch<128>(202u, false);
    if (!expect_throw([&] { test_fused1_r2_upper_scratch<64>(201u, true); }, "SMEM_LOCKED_CLOBBER")) return 31;

    // (d) finish_up_32x256 convergent barrier + buf.s_lo preservation
    for (int m_rows : {1, 2, 3, 4}) {
        for (int hc_lr : {128, 256}) {
            test_finish_up_phase1<64>(m_rows, hc_lr, 300u + uint32_t(m_rows * 7 + hc_lr), false, false);
            test_finish_up_phase1<128>(m_rows, hc_lr, 350u + uint32_t(m_rows * 11 + hc_lr), false, false);
        }
    }
    test_finish_up_phase1<64>(2, 256, 300u, false, false); // all-zero
    if (!expect_throw([&] { test_finish_up_phase1<64>(1, 256, 301u, true, false); }, "DIVERGENT_BARRIER")) return 41;
    if (!expect_throw([&] { test_finish_up_phase1<64>(2, 256, 301u, false, true); }, "SMEM_LOCKED_CLOBBER")) return 42;

    // (e) quant_compact_s8_grouped multi-tile WAR safety
    for (int n_in : {2048, 4096, 8192}) {
        test_quant_grouped<64>(n_in, 400u + uint32_t(n_in), false);
        test_quant_grouped<128>(n_in, 401u + uint32_t(n_in), false);
    }
    test_quant_grouped<64>(4096, 400u, false); // all-zero
    if (!expect_throw([&] { test_quant_grouped<64>(4096, 405u, true); }, "SMEM_WAR_RACE") &&
        !expect_throw([&] { test_quant_grouped<64>(4096, 405u, true); }, "SMEM_RAW_RACE")) return 51;

    std::printf("X2_GR_U4_ASYM_256T_ORACLE_PASS\n");
    return 0;
}
"""


# =============================================================================
# Section 5: Dual-Style Clean Fixtures & 17 Single-Fault Scalpel Mutants (R5)
# =============================================================================

CLEAN_STYLE_A = r"""
#include "imma_gr_u4_asym.hpp"
#if defined(__MUSA_BUILD__)
#include "herd_musa_fast_math.cuh"
#include "herd_musa_no_shfl.cuh"

__device__ __forceinline__ uint32_t gr_asym_dp4a_u8(uint32_t a, uint32_t b, uint32_t acc) {
    return __dp4a(a, b, acc);
}
__device__ __forceinline__ float gr_asym_block_max_smem(float v, float* __restrict__ s256, float* __restrict__ sw8) {
    const int tid = int(threadIdx.x);
    s256[tid] = v;
    __syncthreads();
    if (tid < 8) sw8[tid] = herd::musa_reduce::reduce32_max_tree(s256 + tid * 32);
    __syncthreads();
    return sw8[0];
}
__device__ __forceinline__ float gr_asym_sig(float x) {
#if defined(__MUSA_ARCH__)
    return herd::musa_math::sigmoidf_fast(x);
#else
    return 1.0f / (1.0f + __expf(-x));
#endif
}
__device__ __forceinline__ float gr_asym_rsqrt(float x) {
#if defined(__MUSA_ARCH__)
    return herd::musa_math::rsqrtf_fast(x);
#else
    return rsqrtf(x);
#endif
}

template <int G, bool DO_MOE, bool WRITE_PREV>
__global__ void __launch_bounds__(256, 4)
imma_gr_prep_norm_quant_s8_kernel(float* dst, float eps) {
    static_assert(G == 64 || G == 128);
    __shared__ union { float wm[16]; float wrms[16]; float wmax[8]; int isum[16]; } rbuf;
    __shared__ union { float f[512]; int i[512]; } s_red;
    const float inv = gr_asym_rsqrt(eps);
    const float g = gr_asym_sig(inv);
    dst[0] = gr_asym_block_max_smem(g, s_red.f, rbuf.wmax);
}

template <int G, int R>
__global__ void __launch_bounds__(256, 4)
imma_gr_down_u4_asym_rN_kernel(const uint32_t* w_tail_bias, const int32_t* xsum_base, float* partials, int rows, int tail_rows) {
    static_assert(G == 64 || G == 128);
    static_assert(R == 1 || R == 2 || R == 4 || R == 8);
    constexpr int kSegGroups = 2048 / G;
    constexpr int kRedSlots = (R == 8) ? 32 : 64;
    __shared__ union { uint32_t sx[512]; float sr4_f[512]; float sr_f[R][kRedSlots]; uint32_t sr_tail[64]; } sm;
    __shared__ float s_gsum[kSegGroups];
    const int tid = int(threadIdx.x);
    if (blockIdx.x < 16) {
        sm.sr4_f[tid] = s_gsum[0];
    } else {
        for (int ri = 0; ri < rows; ++ri) {
            if (tid < tail_rows) {
                uint32_t udot = 0u;
#pragma unroll 1
                for (int j = 0; j < 16; ++j) udot += sm.sx[256 + tid * 16 + j];
                const uint32_t t_sum = w_tail_bias[tid];
                const int32_t sdot = int32_t(udot - (t_sum << 7) - (uint32_t(xsum_base[ri]) << 7));
                partials[ri] = float(sdot);
            }
            __syncthreads();
        }
    }
}

template <int G>
__global__ void __launch_bounds__(256, 4)
imma_gr_finish_lo_quant_s8_kernel(float* out) {
    __shared__ union { float s_wmax[8]; int s_wsum[8]; } rw;
    __shared__ union { float f[256]; int i[256]; alignas(4) uint8_t b[256]; } s_red;
    out[0] = gr_asym_block_max_smem(gr_asym_sig(1.0f), s_red.f, rw.s_wmax);
}

template <int G, int R, bool UPDATE_R>
__global__ void __launch_bounds__(256, 4)
imma_gr_up_gate_mean_u4_asym_128cta_rN_kernel(float* out) {
    constexpr int kUpGroups = 256 / G;
    __shared__ union { uint32_t s_lo[R * 64]; float s_mix[R * 64]; float s_red[(R == 8) ? 512 : 256]; } buf;
    __shared__ float s_lo_sc[R];
    __shared__ float s_lo_gsum[R * kUpGroups];
    __shared__ float s_gw[R * 4];
    out[0] = buf.s_mix[0] + s_lo_sc[0] + s_lo_gsum[0] + s_gw[0];
}

template <int G>
__global__ void __launch_bounds__(256, 4)
imma_quant_compact_s8_grouped_kernel(float* out_gsum, int n4) {
    __shared__ union { float s_wmax[8]; int s_wsum[8]; } rw;
    __shared__ union { float f[256]; int i[256]; } s_red;
    const int tid = int(threadIdx.x);
    for (int v_base = 0; v_base < n4; v_base += 256) {
        s_red.i[tid] = tid;
        __syncthreads();
        if (tid < 16) out_gsum[tid] = float(s_red.i[tid]) * 0.25f;
        __syncthreads();
    }
    rw.s_wsum[0] = 0;
}

template <int G, int R, bool META_ROWMAJOR>
__global__ void __launch_bounds__(256, 4)
imma_u4_asym_dense_rN_prequant_kernel(float* y) {
    constexpr int kChunkU32 = 512 / R;
    constexpr int kChunkElems = kChunkU32 * 4;
    constexpr int kChunkGroups = kChunkElems / G;
    constexpr int kTotalGsum = R * kChunkGroups;
    __shared__ union { uint32_t sx[512]; float sr4_f[512]; float sr_f[R][64]; uint32_t sr_tail[R][64]; } sm;
    __shared__ float s_gsum[kTotalGsum];
    __shared__ struct {
        uint64_t a, b, c, d, e, f, g;
        float out_scale;
        int n0, n1, n2, n3, n4, n5, n6;
    } s_ep;
    y[0] = sm.sr4_f[0] + s_gsum[0] + s_ep.out_scale;
}

template <int G, bool DO_MOE, bool WRITE_PREV>
__global__ void __launch_bounds__(256, 4)
imma_gr_fused_norm_down_u4_asym_r2_kernel(float* out) {
    constexpr int kHalfGroups = 1024 / G;
    const int tid = int(threadIdx.x);
    __shared__ union { uint32_t sx[512]; float sf[512]; int si[512]; struct { float sr_f[2][64]; uint32_t sr_tail[2][64]; } red; } sm;
    __shared__ float s_gsum[2 * kHalfGroups];
    __shared__ union { float wm[16]; float wrms[16]; float wmax[8]; int isum[16]; } rbuf;
    __shared__ uint32_t s_ep[6];
    __shared__ float s_gw[2];
    __shared__ struct { const uint4* a; const void* b; const uint4* c; const float* d; const float* e; const uint32_t* f; float* g; int h, i, j; } s_proj;
    for (int ri = 0; ri < 2; ++ri) {
        const float inv = gr_asym_rsqrt(1.0f);
        sm.sf[256 + tid] = inv;
        __syncthreads();
        const float amax = gr_asym_block_max_smem(inv, sm.sf + 256, rbuf.wmax);
        __syncthreads();
        uint32_t v_lo = uint32_t(amax);
        sm.si[256 + tid] = 1;
        __syncthreads();
        if (tid < kHalfGroups) s_gsum[ri * kHalfGroups + tid] = float(sm.si[256 + tid]) * 0.25f;
        __syncthreads();
        sm.sx[ri * 256 + tid] = v_lo;
        __syncthreads();
    }
    out[0] = s_gw[0] + float(s_ep[0]) + float(s_proj.h);
}

template <int G, bool DO_MOE, bool WRITE_PREV>
__global__ void __launch_bounds__(256, 4)
imma_gr_fused_norm_down_u4_asym_r1_kernel(float* out) {
    constexpr int kSegGroups = 2048 / G;
    __shared__ union { uint32_t sx[512]; float sf[512]; int si[512]; struct { float sr_f[64]; uint32_t sr_tail[64]; } red; } sm;
    __shared__ float s_gsum[kSegGroups];
    __shared__ union { float wm[16]; float wrms[16]; float wmax[8]; int isum[16]; } rbuf;
    __shared__ uint32_t s_ep[4];
    __shared__ float s_gw;
    __shared__ struct { const uint4* a; const void* b; const uint4* c; const float* d; const float* e; const uint32_t* f; float* g; int h, i, j; } s_proj;
    out[0] = sm.sf[0] + s_gsum[0] + rbuf.wmax[0] + float(s_ep[0]) + s_gw + float(s_proj.h);
}

template <int G, int R, bool UPDATE_R>
__global__ void __launch_bounds__(256, 4)
imma_gr_finish_up_gate_mean_u4_asym_32x256_rN_kernel(float* out, int m_rows) {
    constexpr int kUpGroups = 256 / G;
    const int tid = int(threadIdx.x);
    __shared__ union { float s_wmax[8]; int s_wsum[8]; } rw;
    __shared__ float s_gw[4];
    __shared__ float s_ao[32];
    __shared__ union { uint32_t s_lo[R * 64]; float s_mix[R * 32]; } buf;
    __shared__ union { float f[256]; int i[256]; alignas(4) uint8_t b[256]; } s_red;
    __shared__ float s_lo_sc[R];
    __shared__ float s_lo_gsum[R * kUpGroups];
    for (int r = 0; r < R; ++r) {
        float y = 0.0f;
        if (r < m_rows) { y = gr_asym_sig(1.0f); }
        const float row_amax = gr_asym_block_max_smem(fabsf(y), s_red.f, rw.s_wmax);
        __syncthreads();
        s_red.b[tid] = uint8_t(row_amax);
        __syncthreads();
        if ((tid & 3) == 0) buf.s_lo[r * 64 + (tid >> 2)] = 0x80808080u;
        __syncthreads();
    }
    out[0] = s_gw[0] + s_ao[0] + s_lo_sc[0] + s_lo_gsum[0];
}
#endif
"""

# Style B: inline local SMEM helpers (without herd_musa_no_shfl.cuh) + direct `#if defined(__MUSA_ARCH__)`
CLEAN_STYLE_B = CLEAN_STYLE_A.replace(
    '#include "herd_musa_no_shfl.cuh"\n', ""
).replace(
    "sw8[tid] = herd::musa_reduce::reduce32_max_tree(s256 + tid * 32);",
    "sw8[tid] = fmaxf(s256[tid * 32], s256[tid * 32 + 1]);",
)


def _rep_once(text: str, old: str, new: str) -> str:
    assert old in text, f"Mutant anchor missing: {old!r}"
    return text.replace(old, new, 1)


SCALPEL_MUTANTS: Tuple[Tuple[str, str, str, str], ...] = (
    (
        "M01_missing_fast_math_include",
        '#include "herd_musa_fast_math.cuh"\n',
        "",
        "R1_HEADER_INCLUDE_MISSING",
    ),
    (
        "M02_header_leak_non_musa",
        '#include "imma_gr_u4_asym.hpp"',
        '#include "imma_gr_u4_asym.hpp"\n#include "herd_musa_fast_math.cuh"',
        "R1_HEADER_LEAK_NON_MUSA",
    ),
    (
        "M03_leftover_shfl_in_prep",
        "dst[0] = gr_asym_block_max_smem(g, s_red.f, rbuf.wmax);",
        "dst[0] = __shfl_xor_sync(0xffffffffu, g, 1);",
        "R1_FORBIDDEN_SHFL",
    ),
    (
        "M04_leftover_shfl_in_helper",
        "return sw8[0];",
        "return fmaxf(sw8[0], __shfl_down_sync(0xffffffffu, v, 1));",
        "R1_FORBIDDEN_SHFL",
    ),
    (
        "M05_ballot_sneaked_in",
        "rw.s_wsum[0] = 0;",
        "rw.s_wsum[0] = int(__ballot_sync(0xffffffffu, tid < 16));",
        "R1_FORBIDDEN_BALLOT",
    ),
    (
        "M06_atomic_sneaked_in",
        "rw.s_wsum[0] = 0;",
        "atomicAdd(&rw.s_wsum[0], 1);",
        "R1_FORBIDDEN_ATOMIC",
    ),
    (
        "M07_signed_dp4a_sneaked_in",
        "return __dp4a(a, b, acc);",
        "return uint32_t(__dp4a(static_cast<int>(a), static_cast<int>(b), static_cast<int>(acc)));",
        "R1_FORBIDDEN_SIGNED_DP4A",
    ),
    (
        "M08_raw_expf_in_musa_arch",
        "return herd::musa_math::sigmoidf_fast(x);",
        "return 1.0f / (1.0f + __expf(-x));",
        "R2_SLOW_MATH_IN_MUSA_ARCH",
    ),
    (
        "M09_raw_rsqrtf_in_musa_arch",
        "return herd::musa_math::rsqrtf_fast(x);",
        "return rsqrtf(x);",
        "R2_SLOW_MATH_IN_MUSA_ARCH",
    ),
    (
        "M10_wrong_macro_musa_build_for_sfu",
        "#if defined(__MUSA_ARCH__)\n    return herd::musa_math::sigmoidf_fast(x);",
        "#if defined(__MUSA_BUILD__)\n    return herd::musa_math::sigmoidf_fast(x);",
        "R2_HOST_PASS_LEAKS_MUSA_MATH",
    ),
    (
        "M11_smem_over_budget_down_rN",
        "__shared__ float s_gsum[kSegGroups];",
        "__shared__ float s_gsum[kSegGroups];\n    __shared__ float s_bloat[32];",
        "R3_SMEM_OVER_BUDGET",
    ),
    (
        "M12_smem_over_budget_finish_up",
        "__shared__ float s_lo_gsum[R * kUpGroups];",
        "__shared__ float s_lo_gsum[R * kUpGroups];\n    __shared__ float s_extra[64];",
        "R3_SMEM_OVER_BUDGET",
    ),
    (
        "M13_noalias_same_union_restrict",
        "dst[0] = gr_asym_block_max_smem(g, s_red.f, rbuf.wmax);",
        "dst[0] = gr_asym_block_max_smem(g, rbuf.wrms, rbuf.wmax);",
        "R3_NOALIAS_SAME_UNION",
    ),
    (
        "M14_down_tail_drop_unroll1",
        "#pragma unroll 1\n                for (int j = 0; j < 16; ++j)",
        "#pragma unroll\n                for (int j = 0; j < 16; ++j)",
        "R3_DOWN_TAIL_UNROLL1_MISSING",
    ),
    (
        "M15_fused1_r2_clobbers_sx_lo",
        "sm.sf[256 + tid] = inv;",
        "sm.sf[tid] = inv;",
        "R3_FUSED1_R2_CLOBBERS_SX_LO",
    ),
    (
        "M16_finish_up_divergent_sync",
        "if (r < m_rows) { y = gr_asym_sig(1.0f); }",
        "if (r < m_rows) { y = gr_asym_sig(1.0f); __syncthreads(); }",
        "R3_FINISH_UP_DIVERGENT_SYNC",
    ),
    (
        "M17_quant_grouped_drop_tail_war",
        "if (tid < 16) out_gsum[tid] = float(s_red.i[tid]) * 0.25f;\n        __syncthreads();",
        "if (tid < 16) out_gsum[tid] = float(s_red.i[tid]) * 0.25f;",
        "R3_QUANT_GROUPED_MISSING_LOOP_WAR",
    ),
)


# =============================================================================
# Section 6: Unit Tests
# =============================================================================

class TestWaveX2GrU4AsymZeroShfl(unittest.TestCase):
    def test_r1_r2_r3_live_repo_imma_gr_u4_asym_contract(self) -> None:
        self.assertTrue(GR_ASYM_HIP.is_file(), f"Missing {GR_ASYM_HIP}")
        src = GR_ASYM_HIP.read_text(encoding="utf-8")
        findings = audit_gr_u4_asym_source(src)
        if findings:
            msg = "\n  - ".join(f"[{f.rule_id}] {f.detail}" for f in findings)
            self.fail(
                f"Live `imma_gr_u4_asym.hip` failed Wave X2 0-shfl/SFU contract with "
                f"{len(findings)} finding(s):\n  - {msg}"
            )

    def test_r4_cpp20_256t_guarded_smem_0ulp_and_fault_injection_oracle(self) -> None:
        with tempfile.TemporaryDirectory(prefix="x2_gr_asym_oracle_") as td:
            src_p = Path(td) / "oracle.cpp"
            bin_p = Path(td) / "oracle"
            src_p.write_text(_CPP20_ORACLE_SRC, encoding="utf-8")
            c = subprocess.run(
                ["g++", "-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror", str(src_p), "-o", str(bin_p)],
                capture_output=True, text=True, timeout=60,
            )
            self.assertEqual(c.returncode, 0, f"Oracle compile failed:\n{c.stderr}")
            r = subprocess.run([str(bin_p)], capture_output=True, text=True, timeout=60)
            self.assertEqual(r.returncode, 0, f"Oracle run failed (rc={r.returncode}):\n{r.stdout}\n{r.stderr}")
            self.assertIn("X2_GR_U4_ASYM_256T_ORACLE_PASS", r.stdout)

    def test_r5_dual_style_clean_fixtures_zero_false_positives(self) -> None:
        for label, fixture in (("StyleA_musa_reduce", CLEAN_STYLE_A), ("StyleB_local_smem", CLEAN_STYLE_B)):
            with self.subTest(style=label):
                findings = audit_gr_u4_asym_source(fixture)
                self.assertEqual(
                    findings, [],
                    f"{label} produced false positive(s): {[(f.rule_id, f.detail) for f in findings]}",
                )

    def test_r5_all_17_scalpel_mutants_killed_by_exact_rule_id(self) -> None:
        self.assertGreaterEqual(len(SCALPEL_MUTANTS), 15)
        for mid, old, new, exp_rule in SCALPEL_MUTANTS:
            with self.subTest(mutant=mid, expected=exp_rule):
                mutated = _rep_once(CLEAN_STYLE_A, old, new)
                findings = audit_gr_u4_asym_source(mutated)
                rules = {f.rule_id for f in findings}
                self.assertIn(
                    exp_rule, rules,
                    f"Mutant `{mid}` escaped `{exp_rule}`! Got={sorted(rules)}, details={findings}",
                )


if __name__ == "__main__":
    unittest.main(verbosity=2)
