#!/usr/bin/env python3
"""
Wave M6-C Adversarial TDD RED & Constrained Combinatorial Test (CCT) Suite:
  QSA 10+1 layer `imma_mixed{3,4}` + `q4_prep_5in1` fusion
  for `rows in {1, 2}` on 2x MTT S80 (`mp_21`).

Zero-dependency standalone runner (compatible with pytest and direct python3 execution):
    PYTHONDONTWRITEBYTECODE=1 python3 features/turboquant-kv/tests/musa_wave_m6c_qsa_mixed4_prep5in1_test.py -v

Ordered Requirement Vector (N = 5 primary groups, error-prone blind spots first):
  R1 [Cross-Module Zero-Coupling C ABI & Fallback Safety]:
     - `features/turboquant-kv/src/seams_cuda.cpp`: zero `#include` of any grouped-moe header;
       uses `#include <dlfcn.h>` + `dlsym(RTLD_DEFAULT, "herd_imma_qsa_mixed_prep_rN")`;
       strict gates (`qsa_5in1_single_on && saw() && !axes && !sparse && n in {1,2} &&
       !hachi_may_run && head_dim_==256 && n_head_==16 && n_kv_==2 &&
       (idx_block<=0 || (idx_dim_==128 && idx_block<=31))`); invoked BEFORE `lin_mixed`;
       returns via `q4apply(..., hot_k, hot_v) + q4project_out + return` on true;
       clean fallback on false/null with NO duplicate `q4_hot_tail_prepare_single_seq` and
       NO premature `kHotTailHotAhead` state pollution.
     - `features/grouped-moe/src/seams.cpp`: `extern "C" __attribute__((visibility("default")))`
       export `herd_imma_qsa_mixed_prep_rN(...) noexcept`, independent opt-in default-OFF toggle
       `HERD_MUSA_QSA_FUSE_MIXED4_PREP` (`=1` enables; Wave M8 dual-S80 bench falsified default-ON:
       `M8_sp21_all` vs `M8_sp21_qsa_off`: `b2_code_math_128` 97.60 vs 106.91 tok/s [-9.31],
       `b2_prose_rep_128` 85.74 vs 92.66 [-6.92], `g1_math_128` 50.41 vs 56.71 [-6.30] due to
       87-CTA load imbalance + VGPR=91..93 1-Cluster occupancy drop), entry validation (`rows in {1,2}`,
       `n_in==2048`, `wq=8192/wk=512/wv=512`, optional `widx=128` & `idx_block<=31`, reject
       `is_u3`, `smooth_off!=0`, `tp2_lookup_dense`), independent per-matrix U4/U8 lookup.
     - `features/grouped-moe/src/imma_repack.hpp`: declares `struct ImmaQsaMixedPrepDesc` and
       `bool imma_qsa_mixed_prep_rN(...)`.
  R2 [87/86-CTA U8-First Topology & Interleaved Contig64 Q/Gate + V-Half Split]:
     - Guarded under `#if defined(__MUSA_BUILD__)`, total `has_idx ? 87 : 86` x 256T (never
       20/21-CTA gate-stuffed starvation).
     - N5A splits the roles into K/Q (18 CTAs) and gate/V/optional IDX (68 or 69 CTAs).
     - Original U8-first 5 roles: K-Fused (`blk 0..1`, 4 C64 blocks `kvh*4+0..3`, no `kraw` write),
       V-Half-Fused (`blk 2..5`, 2 C64 blocks `kvh*4+vh*2+0..1`, half-head `vh`, group `kvh*2+vh`,
       no `v_` write), IDX-Fused (`blk 6` if `has_idx`, 2 C64 blocks, no `idx_kraw` write),
       Q-Fused (`q_base..+15`, 4 C64 blocks `h*8+0..3`, zero `qg_out[Q]` write, writes `q_out`),
       Gate-GEMV (`g_base..+63`, 1 C64 block `h*8+4+s4`, writes `qg_out[h*512+256+s4*64]`).
  R3 [SMEM <= 2,540 B (<= 3 KiB 4-Cluster Cliff), 0-LMEM, 0-Atomic, Convergent Barriers & R==2 Union Safety]:
     - Static SMEM strictly <= 2,540 B for both R=1 and R=2 (leaving >= 532 B for mp_21 metadata).
     - Zero non-`__shared__` local stack arrays (0-LMEM) after stripping `__shared__` aggregates.
     - Zero `atomicAdd`/`atomicOr` (non-finite uses `__ballot_sync`).
     - Zero thread-divergent `__syncthreads()` (especially inside `if (tid < 128)` / `if (lane < ...)`).
     - R==2 union live-value preservation: row 1 extracted from `f256[1]` before row 0 overwrites `saw`.
     - Exact math formula discipline: Q/K RMSNorm `1.0f / sqrtf(...)`, IDX RMSNorm `rsqrtf(...)`,
       non-finite `0x7c00` sentinel, 64-row hot-tail archive `[target_pos - 63 .. target_pos]`.
  R4 [IEEE-754 float32 + FP16 0-ULP Two-Kernel Oracle & Algorithm-G CCT Matrix]:
     - Bit-exact verification across full 2048-dim Contig64 Pass-Outer 2-Pass GEMV + RMSNorm/RoPE +
       128-pt Rademacher WHT + 4-cand MSE SAW4 + Hot-Tail + IDX pool + `GuardedSmemUnion` clobber
       detector + dead-intermediate canary checks.
  R5 [Constructive Adversarial Counterexamples (CE01-CE09) + Closed-Loop Meta-QA (2 Goldens, 20 Mutants)]:
     - 9 executable behavioral counterexamples proving lazy DevOps shortcuts break invariants.
     - 2 distinct-style Golden implementations (0 FP) + 20 single-point source mutants (100% kill
       with exact rule-prefix matching) + Live Repo contract audit.
"""

from __future__ import annotations

import dataclasses
import math
import operator
import pathlib
import random
import re
import struct
import sys
import unittest
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
SEAMS_CUDA_CPP = REPO_ROOT / "features" / "turboquant-kv" / "src" / "seams_cuda.cpp"
GM_SEAMS_CPP = REPO_ROOT / "features" / "grouped-moe" / "src" / "seams.cpp"
REPACK_HPP = REPO_ROOT / "features" / "grouped-moe" / "src" / "imma_repack.hpp"
REPACK_HIP = REPO_ROOT / "features" / "grouped-moe" / "src" / "imma_repack.hip"


# =============================================================================
# 1. C++ Comment/Brace/Preprocessor/SMEM/Barrier Structural Parsers (DRY)
# =============================================================================

def strip_cpp_comments(src: str, blank_strings: bool = False) -> str:
    """Strip C/C++ comments preserving newlines; optionally blank string/char literals."""
    out: List[str] = []
    i = 0
    n = len(src)
    while i < n:
        c = src[i]
        nxt = src[i + 1] if i + 1 < n else ""
        if c == "/" and nxt == "/":
            i += 2
            while i < n and src[i] != "\n":
                out.append(" ")
                i += 1
        elif c == "/" and nxt == "*":
            out.append("  ")
            i += 2
            while i < n:
                if src[i] == "*" and i + 1 < n and src[i + 1] == "/":
                    out.append("  ")
                    i += 2
                    break
                out.append("\n" if src[i] == "\n" else " ")
                i += 1
        elif c in ('"', "'"):
            quote = c
            out.append(c)
            i += 1
            while i < n:
                ch = src[i]
                if ch == "\\" and i + 1 < n:
                    out.append("  " if blank_strings else (ch + src[i + 1]))
                    i += 2
                    continue
                if ch == quote:
                    out.append(ch)
                    i += 1
                    break
                if blank_strings:
                    out.append("\n" if ch == "\n" else " ")
                else:
                    out.append(ch)
                i += 1
        else:
            out.append(c)
            i += 1
    return "".join(out)


def find_matching_delim(src: str, open_idx: int, open_ch: str = "{", close_ch: str = "}") -> int:
    """Return index of matching closing delimiter for `src[open_idx] == open_ch`, or -1."""
    if open_idx < 0 or open_idx >= len(src) or src[open_idx] != open_ch:
        return -1
    depth = 0
    for i in range(open_idx, len(src)):
        ch = src[i]
        if ch == open_ch:
            depth += 1
        elif ch == close_ch:
            depth -= 1
            if depth == 0:
                return i
    return -1


def extract_function_block(src: str, name_regex: str) -> Optional[Tuple[str, str, int, int]]:
    """
    Find function definition matching `name_regex` followed by `(...) ... { ... }`.
    Returns `(header, body, start_idx, end_idx)` or None. Skips forward declarations `;`.
    """
    clean = strip_cpp_comments(src, blank_strings=False)
    for m in re.finditer(name_regex, clean):
        p_open = clean.find("(", m.end() - 1)
        if p_open == -1:
            continue
        p_close = find_matching_delim(clean, p_open, "(", ")")
        if p_close == -1:
            continue
        j = p_close + 1
        while j < len(clean) and clean[j] in " \t\r\n":
            j += 1
        # Allow qualifiers like `noexcept`, `const`, trailing return type, attributes
        brace = -1
        k = j
        while k < len(clean):
            ch = clean[k]
            if ch == "{":
                brace = k
                break
            if ch == ";":
                break
            k += 1
        if brace == -1:
            continue
        end_brace = find_matching_delim(clean, brace, "{", "}")
        if end_brace == -1:
            continue
        # Walk backwards to capture template / return type / extern "C" prefix on adjacent lines
        line_start = clean.rfind("\n", 0, m.start()) + 1
        prev_cut = max(0, line_start - 300)
        hdr = clean[prev_cut:brace]
        # Keep only from last `;` or `}` in hdr to avoid pulling prior function
        last_sep = max(hdr.rfind(";"), hdr.rfind("}"))
        if last_sep != -1:
            hdr = hdr[last_sep + 1:]
        body = clean[brace + 1:end_brace]
        return hdr, body, m.start(), end_brace + 1
    return None


def extract_all_matching_functions(src: str, name_regex: str) -> List[Tuple[str, str, int, int]]:
    """Return all function definitions matching `name_regex`."""
    clean = strip_cpp_comments(src, blank_strings=False)
    results: List[Tuple[str, str, int, int]] = []
    seen_ends: set[int] = set()
    for m in re.finditer(name_regex, clean):
        p_open = clean.find("(", m.end() - 1)
        if p_open == -1:
            continue
        p_close = find_matching_delim(clean, p_open, "(", ")")
        if p_close == -1:
            continue
        k = p_close + 1
        brace = -1
        while k < len(clean):
            if clean[k] == "{":
                brace = k
                break
            if clean[k] == ";":
                break
            k += 1
        if brace == -1:
            continue
        end_brace = find_matching_delim(clean, brace, "{", "}")
        if end_brace == -1 or end_brace in seen_ends:
            continue
        seen_ends.add(end_brace)
        prev_cut = max(0, m.start() - 320)
        hdr = clean[prev_cut:brace]
        last_sep = max(hdr.rfind(";"), hdr.rfind("}"))
        if last_sep != -1:
            hdr = hdr[last_sep + 1:]
        results.append((hdr, clean[brace + 1:end_brace], m.start(), end_brace + 1))
    return results


def is_pos_under_musa_build(src: str, target_pos: int) -> bool:
    """
    Track preprocessor `#if / #ifdef / #ifndef / #elif / #else / #endif` stack up to `target_pos`
    and return True iff `target_pos` lies strictly inside an active `__MUSA_BUILD__` true branch.
    """
    clean = strip_cpp_comments(src, blank_strings=True)
    # Stack entries: (is_musa_guard: bool, active_true_branch: bool)
    stack: List[Tuple[bool, bool]] = []
    pos = 0
    for line in clean.splitlines(keepends=True):
        if pos > target_pos:
            break
        s = line.lstrip()
        if s.startswith("#"):
            d = s[1:].lstrip()
            if re.match(r"ifdef\s+__MUSA_BUILD__\b", d):
                stack.append((True, True))
            elif re.match(r"ifndef\s+__MUSA_BUILD__\b", d):
                stack.append((True, False))
            elif re.match(r"(?:ifdef|ifndef)\b", d):
                stack.append((False, False))
            elif re.match(r"if\b", d):
                cond = d[2:]
                if re.search(r"!\s*defined\s*\(\s*__MUSA_BUILD__\s*\)", cond):
                    stack.append((True, False))
                elif re.search(r"defined\s*\(\s*__MUSA_BUILD__\s*\)", cond):
                    stack.append((True, True))
                else:
                    stack.append((False, False))
            elif re.match(r"elif\b", d):
                if stack:
                    cond = d[4:]
                    if re.search(r"!\s*defined\s*\(\s*__MUSA_BUILD__\s*\)", cond):
                        stack[-1] = (True, False)
                    elif re.search(r"defined\s*\(\s*__MUSA_BUILD__\s*\)", cond):
                        stack[-1] = (True, True)
                    else:
                        stack[-1] = (False, False)
            elif re.match(r"else\b", d):
                if stack:
                    is_m, act = stack[-1]
                    stack[-1] = (is_m, not act) if is_m else (False, False)
            elif re.match(r"endif\b", d):
                if stack:
                    stack.pop()
        pos += len(line)
    return any(is_m and act for is_m, act in stack)


_SCALAR_SIZES: Dict[str, Tuple[int, int]] = {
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
    "__half": (2, 2),
    "half": (2, 2),
    "int": (4, 4),
    "unsigned": (4, 4),
    "unsigned int": (4, 4),
    "int32_t": (4, 4),
    "uint32_t": (4, 4),
    "float": (4, 4),
    "__half2": (4, 4),
    "half2": (4, 4),
    "int64_t": (8, 8),
    "uint64_t": (8, 8),
    "long long": (8, 8),
    "unsigned long long": (8, 8),
    "double": (8, 8),
    "size_t": (8, 8),
    "float2": (8, 8),
    "uint2": (8, 8),
    "int2": (8, 8),
    "float4": (16, 16),
    "uint4": (16, 16),
    "int4": (16, 16),
}


def _eval_dim_expr(expr: str, env: Dict[str, int]) -> int:
    """Safely evaluate integer C++ array-dimension expression using `env`."""
    e = expr.strip()
    e = re.sub(r"\b(\d+)[uUlL]+\b", r"\1", e)
    # Handle C++ ternary `cond ? a : b` recursively
    if "?" in e and ":" in e:
        # Strip outer matching parens
        while e.startswith("(") and find_matching_delim(e, 0, "(", ")") == len(e) - 1:
            e = e[1:-1].strip()
        # Split top-level `?` and `:`
        depth = 0
        q_idx = -1
        c_idx = -1
        for i, ch in enumerate(e):
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
            elif depth == 0 and ch == "?" and q_idx == -1:
                q_idx = i
            elif depth == 0 and ch == ":" and q_idx != -1:
                c_idx = i
                break
        if q_idx != -1 and c_idx != -1:
            cond_s = e[:q_idx].strip()
            t_s = e[q_idx + 1:c_idx].strip()
            f_s = e[c_idx + 1:].strip()
            cond_val = _eval_dim_expr(cond_s, env)
            return _eval_dim_expr(t_s if cond_val else f_s, env)
    # Replace identifiers from env
    def repl(m: re.Match[str]) -> str:
        name = m.group(0)
        if name in env:
            return str(env[name])
        raise ValueError(f"Unknown SMEM dimension identifier: {name!r} in {expr!r}")
    py_expr = re.sub(r"\b[A-Za-z_][A-Za-z0-9_]*\b", repl, e)
    py_expr = py_expr.replace("&&", " and ").replace("||", " or ")
    if not re.fullmatch(r"[0-9\s+\-*/%()<>=!&|^andor]+", py_expr):
        raise ValueError(f"Unsupported SMEM dim expression: {expr!r}")
    return int(eval(py_expr.replace("/", "//"), {"__builtins__": {}}, {}))


def _align_up(val: int, align: int) -> int:
    return ((val + align - 1) // align) * align if align > 1 else val


def _extract_constexpr_ints(body: str, base_env: Dict[str, int]) -> Dict[str, int]:
    env = dict(base_env)
    for m in re.finditer(r"\b(?:static\s+)?constexpr\s+(?:int|unsigned|size_t|uint32_t|int32_t)\s+(\w+)\s*=\s*([^;]+);", body):
        try:
            env[m.group(1)] = _eval_dim_expr(m.group(2), env)
        except Exception:
            pass
    return env


def _measure_aggregate_members(
    inner: str,
    is_union: bool,
    env: Dict[str, int],
    custom_types: Optional[Dict[str, Tuple[int, int]]] = None,
) -> Tuple[int, int]:
    """Recursively measure `(size, align)` of a C++ struct/union body."""
    type_map: Dict[str, Tuple[int, int]] = dict(_SCALAR_SIZES)
    if custom_types:
        type_map.update(custom_types)
    size = 0
    max_align = 1
    i = 0
    n = len(inner)
    while i < n:
        while i < n and inner[i] in " \t\r\n;":
            i += 1
        if i >= n:
            break
        m_agg = re.match(r"(union|struct)\b(?:\s+\w+)?\s*\{", inner[i:])
        if m_agg:
            kind = m_agg.group(1)
            open_b = i + m_agg.end() - 1
            close_b = find_matching_delim(inner, open_b, "{", "}")
            if close_b == -1:
                raise ValueError("Unbalanced brace inside __shared__ aggregate")
            sub_sz, sub_al = _measure_aggregate_members(
                inner[open_b + 1:close_b], kind == "union", env, custom_types
            )
            semi = inner.find(";", close_b + 1)
            if semi == -1:
                raise ValueError("Missing semicolon after nested aggregate")
            tail = inner[close_b + 1:semi]
            # Handle array dims on aggregate field like `struct { ... } a[2];`
            mult = 1
            for dm in re.finditer(r"\[([^\]]+)\]", tail):
                mult *= _eval_dim_expr(dm.group(1), env)
            fld_sz = sub_sz * mult
            max_align = max(max_align, sub_al)
            if is_union:
                size = max(size, fld_sz)
            else:
                size = _align_up(size, sub_al) + fld_sz
            i = semi + 1
            continue
        semi = inner.find(";", i)
        if semi == -1:
            break
        stmt = inner[i:semi].strip()
        i = semi + 1
        if not stmt or stmt.startswith("static_assert"):
            continue
        # Parse type + comma-separated declarators, e.g. `float a[2][4], b[4]`
        stmt_clean = re.sub(r"\b(?:alignas\s*\([^)]*\)|volatile|const)\b", "", stmt).strip()
        matched_type = None
        for tname in sorted(type_map.keys(), key=len, reverse=True):
            if re.match(rf"^{re.escape(tname)}\b", stmt_clean):
                matched_type = tname
                rest = stmt_clean[len(tname):].strip()
                break
        if matched_type is None:
            raise ValueError(f"Unrecognized __shared__ member type in: {stmt!r}")
        base_sz, base_al = type_map[matched_type]
        for decl in rest.split(","):
            decl = decl.strip()
            if not decl:
                continue
            mult = 1
            for dm in re.finditer(r"\[([^\]]+)\]", decl):
                mult *= _eval_dim_expr(dm.group(1), env)
            fld_sz = base_sz * mult
            max_align = max(max_align, base_al)
            if is_union:
                size = max(size, fld_sz)
            else:
                size = _align_up(size, base_al) + fld_sz
    return _align_up(size, max_align), max_align


def _collect_named_aggregates(file_src: str, env: Dict[str, int]) -> Dict[str, Tuple[int, int]]:
    """Collect `(size, align)` of named `struct Name { ... };` / `union Name { ... };` in `file_src`."""
    clean = strip_cpp_comments(file_src, blank_strings=True)
    found: Dict[str, Tuple[int, int]] = {}
    # Multi-pass to handle structs referencing earlier structs
    for _ in range(3):
        changed = False
        for m in re.finditer(r"\b(struct|union)\s+([A-Za-z_]\w*)\s*\{", clean):
            kind, name = m.group(1), m.group(2)
            if name in found:
                continue
            open_b = m.end() - 1
            close_b = find_matching_delim(clean, open_b, "{", "}")
            if close_b == -1:
                continue
            try:
                sz_al = _measure_aggregate_members(clean[open_b + 1:close_b], kind == "union", env, found)
                found[name] = sz_al
                changed = True
            except Exception:
                continue
        if not changed:
            break
    return found


def compute_static_smem_bytes(
    kernel_body: str,
    template_env: Dict[str, int],
    file_src: str = "",
) -> Tuple[int, List[Tuple[str, int]]]:
    """
    Parse every `__shared__` declaration in `kernel_body` (scalar, array, struct, union,
    and named file-scope structs like `QsaSawSmem`) and return `(total_aligned_bytes, entries)`.
    """
    clean = strip_cpp_comments(kernel_body, blank_strings=True)
    env = _extract_constexpr_ints(clean, {
        "kSawGroupDim": 128,
        "kNumCandidates": 4,
        "kPeakCandidates": 3,
        "kIdxDim": 128,
        "kIdxRing": 32,
        "kHotTailBlock": 64,
        "kHotTailSlots": 128,
        **template_env,
    })
    custom_types = _collect_named_aggregates(file_src, env) if file_src else {}
    entries: List[Tuple[str, int]] = []
    total = 0
    pos = 0
    for m in re.finditer(r"\b__shared__\b", clean):
        if m.start() < pos:
            continue
        j = m.end()
        while j < len(clean) and clean[j] in " \t\r\n":
            j += 1
        # Optional alignas(...)
        al_override = 1
        m_al = re.match(r"alignas\s*\(([^)]+)\)\s*", clean[j:])
        if m_al:
            al_override = _eval_dim_expr(m_al.group(1), env)
            j += m_al.end()
        m_agg = re.match(r"(union|struct)\b(?:\s+\w+)?\s*\{", clean[j:])
        if m_agg:
            kind = m_agg.group(1)
            open_b = j + m_agg.end() - 1
            close_b = find_matching_delim(clean, open_b, "{", "}")
            if close_b == -1:
                raise ValueError("Unbalanced __shared__ aggregate")
            semi = clean.find(";", close_b + 1)
            if semi == -1:
                raise ValueError("Missing ';' after __shared__ aggregate")
            sz, al = _measure_aggregate_members(clean[open_b + 1:close_b], kind == "union", env, custom_types)
            tail = clean[close_b + 1:semi]
            mult = 1
            for dm in re.finditer(r"\[([^\]]+)\]", tail):
                mult *= _eval_dim_expr(dm.group(1), env)
            sz *= mult
            al = max(al, al_override)
            total = _align_up(total, al) + sz
            entries.append((f"__shared__ {kind} {tail.strip()}", sz))
            pos = semi + 1
        else:
            semi = clean.find(";", j)
            if semi == -1:
                break
            decl_stmt = clean[j:semi].strip()
            sz, al = _measure_aggregate_members(decl_stmt + ";", False, env, custom_types)
            al = max(al, al_override)
            total = _align_up(total, al) + sz
            entries.append((f"__shared__ {decl_stmt}", sz))
            pos = semi + 1
    return total, entries


def strip_shared_and_static_decls(body: str) -> str:
    """
    Remove all `__shared__ ...;` (including balanced `union/struct { ... }`) and
    `static constexpr` / `__constant__` declarations so LMEM stack-array scanning
    never false-positives on SMEM union members or compile-time ROM tables.
    """
    clean = strip_cpp_comments(body, blank_strings=True)
    out: List[str] = []
    i = 0
    n = len(clean)
    pat = re.compile(r"\b(?:__shared__|__constant__|static\s+constexpr)\b")
    while i < n:
        m = pat.search(clean, i)
        if not m:
            out.append(clean[i:])
            break
        out.append(clean[i:m.start()])
        j = m.end()
        # Advance to closing `;`, skipping balanced `{ ... }` blocks (union/struct/init-list)
        while j < n:
            if clean[j] == "{":
                close_b = find_matching_delim(clean, j, "{", "}")
                if close_b == -1:
                    j = n
                    break
                j = close_b + 1
                continue
            if clean[j] == ";":
                j += 1
                break
            j += 1
        i = j
    return "".join(out)


def find_local_stack_arrays(body: str) -> List[str]:
    """Detect any non-`__shared__` local stack array declarations (LMEM risk)."""
    stripped = strip_shared_and_static_decls(body)
    types = r"(?:const\s+)?(?:unsigned\s+short|unsigned\s+int|unsigned\s+char|long\s+long|signed\s+char|int8_t|uint8_t|int16_t|uint16_t|int32_t|uint32_t|int64_t|uint64_t|float|double|int|short|char|bool|__half|__half2|float2|float4|uint2|uint4|int2|int4)"
    hits: List[str] = []
    for m in re.finditer(rf"(?<![\w:])({types})\s+([A-Za-z_]\w*)\s*(\[[^\]]+\])+", stripped):
        hits.append(m.group(0).strip())
    return hits


_THREAD_DEP_IDENT = re.compile(
    r"\b(?:tid|lane|sub|warp|lane_id|warp_id|k4|r64|th|tx|threadIdx)\b"
)


def find_divergent_syncthreads(body: str) -> List[str]:
    """
    Lexically walk every `if (...)` / `else` branch in `body`. If a branch condition depends
    on a thread-varying index (e.g., `tid < 128`, `lane < 4`, `sub == 0`) AND its lexical
    scope contains `__syncthreads()`, report it as a warp-divergent barrier hazard.
    Uniform conditions (`blk`, `has_idx`, `rows`, `t`, `r`, `i`, `R`, `USE_HOT`, `target_pos`,
    `idx_block`, `is_u4`, `hot_k`, `hot_v`) are allowed to guard `__syncthreads()`.
    """
    clean = strip_cpp_comments(body, blank_strings=True)
    violations: List[str] = []
    for m in re.finditer(r"\bif\s*(?:constexpr\s*)?\(", clean):
        p_open = clean.find("(", m.start())
        p_close = find_matching_delim(clean, p_open, "(", ")")
        if p_close == -1:
            continue
        cond = clean[p_open + 1:p_close]
        if not _THREAD_DEP_IDENT.search(cond):
            continue
        # Extract the controlled `if` statement/block
        k = p_close + 1
        while k < len(clean) and clean[k] in " \t\r\n":
            k += 1
        if k >= len(clean):
            continue
        if clean[k] == "{":
            end_b = find_matching_delim(clean, k, "{", "}")
            if end_b == -1:
                continue
            branch_src = clean[k + 1:end_b]
            after_if = end_b + 1
        else:
            semi = clean.find(";", k)
            if semi == -1:
                continue
            branch_src = clean[k:semi + 1]
            after_if = semi + 1
        if "__syncthreads" in branch_src:
            violations.append(f"if ({cond.strip()}) contains __syncthreads()")
        # Also inspect immediate `else` branch of a thread-dependent `if`!
        m_else = re.match(r"\s*else\b", clean[after_if:])
        if m_else:
            ek = after_if + m_else.end()
            while ek < len(clean) and clean[ek] in " \t\r\n":
                ek += 1
            if ek < len(clean) and clean[ek] == "{":
                e_end = find_matching_delim(clean, ek, "{", "}")
                if e_end != -1 and "__syncthreads" in clean[ek + 1:e_end]:
                    violations.append(f"else of if ({cond.strip()}) contains __syncthreads()")
            elif ek < len(clean):
                e_semi = clean.find(";", ek)
                if e_semi != -1 and "__syncthreads" in clean[ek:e_semi + 1]:
                    violations.append(f"else of if ({cond.strip()}) contains __syncthreads()")
    return violations


# =============================================================================
# 2. Module A: Static Contract Auditors (R1, R2, R3)
# =============================================================================

def audit_r1_cross_module_abi(
    seams_cuda_src: str,
    gm_seams_src: str,
    repack_hpp_src: str,
) -> List[str]:
    """Audit R1 across seams_cuda.cpp, grouped-moe/src/seams.cpp, and imma_repack.hpp."""
    v: List[str] = []
    sc_no_cmt = strip_cpp_comments(seams_cuda_src, blank_strings=False)
    gm_no_cmt = strip_cpp_comments(gm_seams_src, blank_strings=False)
    hp_no_cmt = strip_cpp_comments(repack_hpp_src, blank_strings=False)

    # 1. Zero `#include` of grouped-moe headers in turboquant-kv/src/seams_cuda.cpp
    for inc in re.finditer(r'^\s*#\s*include\s*[<"]([^">]+)[">]', sc_no_cmt, re.MULTILINE):
        hdr = inc.group(1)
        if any(tok in hdr for tok in ("grouped-moe", "grouped_moe", "imma_repack", "imma_u4", "musa_sym_pp")):
            v.append(f"R1_NO_GROUPED_MOE_INCLUDE: forbidden header include '{hdr}' in seams_cuda.cpp")

    # 2. `<dlfcn.h>` + `dlsym(RTLD_DEFAULT, "herd_imma_qsa_mixed_prep_rN")`
    if not re.search(r"^\s*#\s*include\s*<dlfcn\.h>", sc_no_cmt, re.MULTILINE):
        v.append("R1_DLFCN_DLSYM: seams_cuda.cpp missing `#include <dlfcn.h>`")
    if not re.search(
        r'dlsym\s*\(\s*RTLD_DEFAULT\s*,\s*"herd_imma_qsa_mixed_prep_rN"\s*\)',
        sc_no_cmt,
    ):
        v.append('R1_DLFCN_DLSYM: seams_cuda.cpp missing dlsym(RTLD_DEFAULT, "herd_imma_qsa_mixed_prep_rN")')

    # 3. `q4attn` gates, ordering BEFORE `lin_mixed`, and fallback hot-tail safety
    q4_fn = extract_function_block(seams_cuda_src, r"\bvoid\s+q4attn\s*\(")
    if q4_fn is None:
        v.append("R1_Q4ATTN_GATES: cannot locate `void q4attn(...)` in seams_cuda.cpp")
    else:
        _, q4_body, _, _ = q4_fn
        # Locate fused symbol resolution and actual invocation inside q4attn
        fused_sym = re.search(r'"herd_imma_qsa_mixed_prep_rN"', q4_body)
        fused_call_pos = -1
        if fused_sym:
            m_var = re.search(
                r"(\w+)\s*=\s*(?:reinterpret_cast<[^>]+>\s*\(|\([^)]*\))\s*dlsym\s*\([^)]*herd_imma_qsa_mixed_prep_rN",
                q4_body,
                re.DOTALL,
            )
            if m_var:
                fn_var = m_var.group(1)
                fused_call_m = re.search(rf"\b{re.escape(fn_var)}\s*\(", q4_body[m_var.end():])
                if fused_call_m:
                    fused_call_pos = m_var.end() + fused_call_m.start()
            else:
                fused_call_pos = fused_sym.start()
        else:
            # Check if a helper in seams_cuda.cpp wraps dlsym and is called inside q4attn
            m_hlp = re.search(r"(\w+)\s*\([^)]*\)\s*\{[^{}]*herd_imma_qsa_mixed_prep_rN", sc_no_cmt, re.DOTALL)
            if m_hlp:
                hlp_var = re.search(rf"(\w+)\s*=\s*{re.escape(m_hlp.group(1))}\s*\(", q4_body)
                if hlp_var:
                    call_m = re.search(rf"\b{re.escape(hlp_var.group(1))}\s*\(", q4_body[hlp_var.end():])
                    fused_call_pos = (hlp_var.end() + call_m.start()) if call_m else hlp_var.start()
                else:
                    hlp_call = re.search(rf"\b{re.escape(m_hlp.group(1))}\s*\(", q4_body)
                    fused_call_pos = hlp_call.start() if hlp_call else -1

        lin_mixed_m = re.search(r"\be->lin_mixed\s*\(", q4_body)
        if fused_call_pos == -1:
            v.append("R1_CALL_BEFORE_LIN_MIXED: q4attn does not invoke herd_imma_qsa_mixed_prep_rN")
        elif lin_mixed_m is None or fused_call_pos > lin_mixed_m.start():
            v.append("R1_CALL_BEFORE_LIN_MIXED: fused QSA call must occur strictly BEFORE e->lin_mixed(...)")
        else:
            pre_lin = q4_body[:lin_mixed_m.start()]
            # Verify all mandatory pre-lin_mixed gates exist in the fused guard region
            required_gate_checks = [
                ("qsa_5in1_single_on / HERD_MUSA_QSA_5IN1", r"(?:qsa_5in1_single_on|HERD_MUSA_QSA_5IN1)"),
                ("saw()", r"\bsaw\s*\(\s*\)"),
                ("!axes", r"!\s*axes\b"),
                ("!sparse", r"!\s*sparse\b"),
                ("n in {1, 2}", r"(?:n\s*==\s*1\s*\|\|\s*n\s*==\s*2|n\s*>=\s*1\s*&&\s*n\s*<=\s*2|n\s*<=\s*2\s*&&\s*n\s*>=\s*1|\(?\s*n\s*==\s*1\b.*n\s*==\s*2\b)"),
                ("head_dim_ == 256", r"head_dim_\s*==\s*256\b"),
                ("n_head_ == 16", r"(?:n_head_\s*==\s*16\b|q4_prep5in1_heads_ok\s*\(\s*e->n_head_\s*,\s*e->n_kv_\s*\))"),
                ("n_kv_ == 2", r"(?:n_kv_\s*==\s*2\b|q4_prep5in1_heads_ok\s*\(\s*e->n_head_\s*,\s*e->n_kv_\s*\))"),
                ("idx_block / idx_dim_ == 128 & <= 31", r"idx_dim_\s*==\s*128\b.*idx_block\s*<=\s*31\b|idx_block\s*<=\s*31\b.*idx_dim_\s*==\s*128\b"),
                ("hachi_may_run guard", r"hachi_may_run"),
            ]
            for label, pat in required_gate_checks:
                if not re.search(pat, pre_lin, re.DOTALL):
                    v.append(f"R1_Q4ATTN_GATES: fused path before lin_mixed missing gate `{label}`")

            # Verify fused success path runs q4apply + q4project_out + return
            after_call = pre_lin[fused_call_pos:]
            if not (re.search(r"\bq4apply\s*\(", after_call) and
                    re.search(r"\bq4project_out\s*\(", after_call) and
                    re.search(r"\breturn\s*;", after_call)):
                v.append("R1_CALL_BEFORE_LIN_MIXED: fused success path must call q4apply + q4project_out + return before lin_mixed")

            # Verify fallback hot-tail safety:
            # (a) Must NOT call `q4_hot_tail_set_state(..., kHotTailHotAhead)` BEFORE the fused call returns true!
            before_call = pre_lin[:fused_call_pos]
            if re.search(r"\bq4_hot_tail_set_state\s*\([^;]*kHotTailHotAhead", before_call):
                v.append("R1_FALLBACK_HOT_TAIL_SAFE: q4_hot_tail_set_state(..., kHotTailHotAhead) called BEFORE fused call succeeds (pollutes state on fallback)")
            # (b) If `q4_hot_tail_prepare_single_seq` is called BEFORE the fused call, the fallback
            #     2-kernel path after `lin_mixed` MUST guard against duplicate execution (e.g. `hot_prepared` flag).
            post_lin = q4_body[lin_mixed_m.start():]
            if re.search(r"\bq4_hot_tail_prepare_single_seq\s*\(", before_call):
                # Find the prepare call in post_lin and check it is guarded by a bool flag
                m_post_prep = re.search(r"\bq4_hot_tail_prepare_single_seq\s*\(", post_lin)
                if m_post_prep:
                    window_before = post_lin[max(0, m_post_prep.start() - 220):m_post_prep.start()]
                    # Must have a guard flag like `!hot_prepared` / `!prepared` / `hot_tail_prepared`
                    if not re.search(r"!\s*\w*prep\w*|\w*prep\w*\s*==\s*false", window_before, re.IGNORECASE):
                        v.append("R1_FALLBACK_HOT_TAIL_SAFE: q4_hot_tail_prepare_single_seq runs before fused call AND unconditionally again in fallback path (double prepare bug)")

    # 4. `grouped-moe/src/seams.cpp` extern "C" visibility("default") export + checks
    gm_fn = extract_function_block(gm_seams_src, r"\bherd_imma_qsa_mixed_prep_rN\s*\(")
    if gm_fn is None:
        v.append("R1_GM_EXPORT_SIGNATURE: herd_imma_qsa_mixed_prep_rN definition missing in grouped-moe/src/seams.cpp")
    else:
        gm_hdr, gm_body, gm_start, _ = gm_fn
        # Check header (and immediate enclosing extern "C" block if any)
        ctx_before = gm_no_cmt[max(0, gm_start - 400):gm_start]
        if not (re.search(r'extern\s+"C"', gm_hdr) or re.search(r'extern\s+"C"\s*\{', ctx_before)):
            v.append('R1_GM_EXPORT_SIGNATURE: herd_imma_qsa_mixed_prep_rN missing `extern "C"` linkage')
        if not re.search(r'visibility\s*\(\s*"default"\s*\)', gm_hdr):
            v.append('R1_GM_EXPORT_SIGNATURE: herd_imma_qsa_mixed_prep_rN missing `__attribute__((visibility("default")))`')
        if "noexcept" not in gm_hdr:
            v.append("R1_GM_EXPORT_SIGNATURE: herd_imma_qsa_mixed_prep_rN missing `noexcept`")

        # Parameter count check (exact 39-parameter C ABI contract, skipping __attribute__((...)))
        fn_nm_idx = gm_hdr.find("herd_imma_qsa_mixed_prep_rN")
        p_open = gm_hdr.find("(", fn_nm_idx) if fn_nm_idx != -1 else -1
        p_close = find_matching_delim(gm_hdr, p_open, "(", ")") if p_open != -1 else -1
        if p_open != -1 and p_close != -1:
            params = [p.strip() for p in gm_hdr[p_open + 1:p_close].split(",") if p.strip()]
            if len(params) != 39:
                v.append(f"R1_GM_EXPORT_SIGNATURE: expected 39 C ABI parameters, got {len(params)}")
        else:
            v.append("R1_GM_EXPORT_SIGNATURE: malformed parameter list for herd_imma_qsa_mixed_prep_rN")

        # Independent toggle HERD_MUSA_QSA_FUSE_MIXED4_PREP opt-in default OFF (`=1` enables;
        # Wave M8 dual-S80 bench falsified default-ON: -6.3..-9.3 tok/s due to 87-CTA imbalance + VGPR=91..93).
        m_env = re.search(r'getenv\s*\(\s*"HERD_MUSA_QSA_FUSE_MIXED4_PREP"\s*\)', gm_body)
        if not m_env:
            v.append("R1_GM_ENV_DEFAULT_OFF: missing getenv(\"HERD_MUSA_QSA_FUSE_MIXED4_PREP\") in herd_imma_qsa_mixed_prep_rN")
        else:
            env_ctx = gm_body[m_env.start():min(len(gm_body), m_env.end() + 200)]
            # Must default OFF (`v && v[0] == '1'` or `!env_v || env_v[0] != '1'`), NOT default-ON (`'0'` disable)
            has_opt_in_1 = bool(re.search(r"\[\s*0\s*\]\s*(?:==|!=)\s*'1'", env_ctx))
            has_default_on_0 = bool(re.search(r"\[\s*0\s*\]\s*(?:==|!=)\s*'0'", env_ctx))
            if not has_opt_in_1 or has_default_on_0:
                v.append(
                    "R1_GM_ENV_DEFAULT_OFF: HERD_MUSA_QSA_FUSE_MIXED4_PREP must default OFF "
                    "(opt-in '1' only; falsified default-ON in Wave M8 S80 bench)"
                )

        # Entry validation checks
        entry_checks = [
            ("rows in {1,2}", r"(?:rows\s*!=\s*1\s*&&\s*rows\s*!=\s*2|rows\s*<\s*1\s*\|\|\s*rows\s*>\s*2|rows\s*>\s*2)"),
            ("n_in == 2048", r"2048"),
            ("wq_n_out == 8192", r"8192"),
            ("wk/wv_n_out == 512", r"512"),
            ("widx_n_out == 128", r"128"),
            ("idx_block <= 31", r"31"),
            ("reject is_u3", r"\bis_u3\b"),
            ("reject smooth_off", r"\bsmooth_off\b"),
            ("reject tp2_lookup_dense", r"\btp2_lookup_dense\b"),
        ]
        for label, pat in entry_checks:
            if not re.search(pat, gm_body):
                v.append(f"R1_GM_ENTRY_CHECKS: herd_imma_qsa_mixed_prep_rN missing validation `{label}`")

        # Independent per-matrix U4/U8 lookup (must NOT hardcode wq=U4-only or wk/wv=U8-only)
        has_u4_lookup = bool(re.search(r"\bimma_lookup_u4_dense\s*\(", gm_body))
        has_u8_lookup = bool(re.search(r"\bimma_lookup_u8\s*\(", gm_body))
        if not (has_u4_lookup and has_u8_lookup):
            v.append("R1_GM_PER_MATRIX_U4U8_LOOKUP: must look up BOTH imma_lookup_u4_dense and imma_lookup_u8 per matrix")
        else:
            # Check whether a helper lambda/function handles both U4 and U8 and is called for all 4 mats,
            # OR each of wq/wk/wv/widx explicitly checks both.
            # Catch lazy shortcut: `imma_lookup_u4_dense(wq_p)` with NO `imma_lookup_u8(wq_p)` and no generic helper.
            direct_wq_u4 = bool(re.search(r"\bimma_lookup_u4_dense\s*\(\s*wq_p\s*\)", gm_body))
            direct_wq_u8 = bool(re.search(r"\bimma_lookup_u8\s*\(\s*wq_p\s*\)", gm_body))
            direct_wk_u4 = bool(re.search(r"\bimma_lookup_u4_dense\s*\(\s*wk_p\s*\)", gm_body))
            direct_wk_u8 = bool(re.search(r"\bimma_lookup_u8\s*\(\s*wk_p\s*\)", gm_body))
            if (direct_wq_u4 and not direct_wq_u8) or (direct_wk_u8 and not direct_wk_u4):
                v.append("R1_GM_PER_MATRIX_U4U8_LOOKUP: hardcoded U4/U8 per matrix (must independently look up U4 or U8 for every matrix)")

    # 5. `imma_repack.hpp` declarations
    if not re.search(r"\bstruct\s+ImmaQsaMixedPrepDesc\b", hp_no_cmt):
        v.append("R1_HPP_DECL: imma_repack.hpp missing `struct ImmaQsaMixedPrepDesc`")
    if not re.search(r"\bbool\s+imma_qsa_mixed_prep_rN\s*\(", hp_no_cmt):
        v.append("R1_HPP_DECL: imma_repack.hpp missing `bool imma_qsa_mixed_prep_rN(...)`")

    return v


def _find_qsa_fused_kernel_and_launcher(
    repack_hip_src: str,
) -> Tuple[Optional[Tuple[str, str, int, int]], Optional[Tuple[str, str, int, int]], List[Tuple[str, str, int, int]]]:
    """Locate the QSA fused kernel, launcher `imma_qsa_mixed_prep_rN`, and dedicated device helpers."""
    launcher = extract_function_block(repack_hip_src, r"\bbool\s+imma_qsa_mixed_prep_rN\s*\(")
    # Match kernel by common naming pattern containing qsa + mixed/prep + kernel
    kernels = extract_all_matching_functions(
        repack_hip_src,
        r"\b\w*qsa\w*(?:mixed|prep)\w*_kernel\b\s*\(",
    )
    kernel = kernels[0] if kernels else None
    # Collect dedicated QSA device helpers (referenced in kernel or prefixed with qsa_mixed_prep / qsa_fused / saw4_qsa)
    helpers: List[Tuple[str, str, int, int]] = []
    if kernel:
        k_body = kernel[1]
        for h in extract_all_matching_functions(repack_hip_src, r"\b(?:qsa_\w+|imma_qsa_\w+)\s*\("):
            if h[2] == kernel[2]:
                continue
            if launcher and h[2] == launcher[2]:
                continue
            # Extract helper name
            nm = re.search(r"(\w+)\s*\($", h[0].strip() + "(")
            if not nm:
                nm = re.search(r"\b((?:qsa_|imma_qsa_)\w+)\b", h[0])
            if nm and re.search(rf"\b{re.escape(nm.group(1))}\b", k_body):
                helpers.append(h)
    return kernel, launcher, helpers


def audit_r2_topology_and_mapping(repack_hip_src: str) -> List[str]:
    """Audit R2: MUSA build guard, 87/86-CTA grid, U8-first 5 roles, interleaved Q/Gate & V-Half."""
    v: List[str] = []
    kernel, launcher, helpers = _find_qsa_fused_kernel_and_launcher(repack_hip_src)
    if kernel is None:
        v.append("R2_KERNEL_MISSING: no QSA mixed+prep `__global__` kernel found in imma_repack.hip")
        return v
    if launcher is None:
        v.append("R2_LAUNCHER_MISSING: `bool imma_qsa_mixed_prep_rN(...)` missing in imma_repack.hip")
        return v

    k_hdr, k_body, k_pos, _ = kernel
    l_hdr, l_body, l_pos, _ = launcher
    combined_k = k_body + "\n" + "\n".join(h[1] for h in helpers)

    # 1. Strictly under `#if defined(__MUSA_BUILD__)`
    if not is_pos_under_musa_build(repack_hip_src, k_pos):
        v.append("R2_MUSA_BUILD_GUARD: QSA fused kernel is NOT inside `#if defined(__MUSA_BUILD__)`")
    if not is_pos_under_musa_build(repack_hip_src, l_pos):
        v.append("R2_MUSA_BUILD_GUARD: imma_qsa_mixed_prep_rN launcher is NOT inside `#if defined(__MUSA_BUILD__)`")

    # N5A splits the old grid into two independently specialized kernels. The
    # N5A host witness exercises both projection bodies with guarded weights;
    # ensure the actual entry point submits those roles for each row/hot pair.
    if re.search(r"\bROLE\b", k_hdr):
        src = strip_cpp_comments(repack_hip_src)
        grids = dict(re.findall(r"constexpr\s+int\s+(kQsaPrep\w+Ctas)\s*=\s*(\d+)\s*;", src))
        launch = re.compile(
            r"imma_qsa_mixed_prep_rN_kernel<(\d+),(false|true),(\d+),(\d+)>"
            r"<<<(\w+),256,0,s>>>\(args\);"
        )
        host = re.sub(r"\s+", "", l_body)
        required = [(str(n), hot, role, tiles, grid)
                    for n in (1, 2) for hot in ("true", "false")
                    for role, tiles, grid in (("0", "4", "grid_kq"), ("1", "2", "grid_rest"))]
        if (grids.get("kQsaPrepKqCtas") != "18" or grids.get("kQsaPrepRestCtas") != "68"
                or "grid_kq=kQsaPrepKqCtas;" not in host
                or "grid_rest=kQsaPrepRestCtas+int(d.has_idx);" not in host
                or launch.findall(host) != required):
            v.append("R2_GRID_87_86: expected 18 K/Q and 68 (+1 IDX) gate/V blocks of 256 lanes for each specialization")
        body = re.sub(r"\s+", "", k_body)
        projections = {
            "K": ("is_k=(blk<2);", "mat=d.wk;b64_0=blk*4;"),
            "Q": ("if(blk>=2){constinth=blk-2;mat=d.wq;b64_0=h*8;", "d.q_out["),
            "gate": ("is_gate=ROLE==1&&blk<64;", "b64_0=(g>>2)*8+4+(g&3);",
                     "mr=(b64_0+c)*64+r64;", "d.qg_out[mr]=", "d.qg_out[8192u+size_t(mr)]="),
            "V": ("if(blk>=64&&blk<68)", "v_local=blk-64;", "kvh=v_local>>1;",
                  "vh=v_local&1;", "mat=d.wv;b64_0=kvh*4+vh*2;"),
            "IDX": ("if(blk==kQsaPrepRestCtas)", "mat=d.widx;", "d.idx_pool", "d.idx_raw_ring["),
        }
        for role, markers in projections.items():
            if not all(marker in body for marker in markers):
                v.append(f"R2_U8_FIRST_ROLES: missing or misaddressed {role} role")
        if re.search(r"\b(?:kraw|vraw|v_out|idx_kraw)\b", k_hdr):
            v.append("R2_NO_DEAD_INTERMEDIATE_WRITES: dead intermediate output buffers")
        return v

    # 2. Grid == has_idx ? 87 : 86 (and 256 threads)
    has_87_86 = bool(
        re.search(r"\b87[uU]?\b.*\b86[uU]?\b|\b86[uU]?\b.*\b87[uU]?\b", l_body, re.DOTALL)
        or re.search(r"\b86[uU]?\s*\+\s*\(?\s*\w*idx\w*\s*\?\s*1[uU]?\s*:\s*0[uU]?\s*\)?", l_body)
        or re.search(r"\b86[uU]?\s*\+\s*(?:unsigned|int|static_cast<\w+>)\s*\([^)]*idx", l_body)
    )
    has_256t = bool(re.search(r"<<<[^,>]+,\s*256[uU]?\b", l_body))
    if not has_87_86:
        v.append("R2_GRID_87_86: launcher must launch `has_idx ? 87 : 86` CTAs (never 20/21-CTA gate-stuffed starvation)")
    if not has_256t:
        v.append("R2_GRID_87_86: launcher must launch with 256 threads per CTA")

    # 3. U8-first 5 roles & exact Contig64 mappings
    # K-Fused: blk < 2, kvh*4
    if not re.search(r"\bblk\s*<\s*2\b|\bblockIdx\.x\s*<\s*2\b", combined_k):
        v.append("R2_U8_FIRST_ROLES: missing K-Fused U8-first role at `blk < 2` (blk 0..1)")
    # V-Half-Fused: blk < 6 (blk 2..5), split into kvh and vh (either directly on `(blk-2)` or via temp var),
    # C64 base kvh*4 + vh*2
    has_vhalf_range = bool(re.search(r"\bblk\s*<\s*6\b|\bblockIdx\.x\s*<\s*6\b", combined_k))
    has_vhalf_sub2 = bool(re.search(r"\bblk\s*-\s*2\b", combined_k))
    has_vhalf_split = bool(
        has_vhalf_sub2
        and re.search(r"\bkvh\s*=\s*[^;]*(?:>>\s*1|/\s*2)", combined_k)
        and re.search(r"\bvh\s*=\s*[^;]*(?:&\s*1|%\s*2)", combined_k)
    )
    has_vhalf_c64 = bool(
        re.search(r"\bkvh\s*\*\s*4\s*\+\s*vh\s*\*\s*2\b|\(\s*kvh\s*<<\s*2\s*\)\s*\+\s*\(\s*vh\s*<<\s*1\s*\)|\bblk\s*-\s*2\b.*\*\s*2", combined_k)
    )
    if not (has_vhalf_range and has_vhalf_split and has_vhalf_c64):
        v.append("R2_U8_FIRST_ROLES: missing V-Half-Fused role at `blk 2..5` with kvh/vh split and 2x Contig64 mapping")

    # IDX-Fused: blk == 6 (or has_idx && blk == 6), idx_pool & idx_raw_ring
    has_idx_role = bool(
        re.search(r"\bblk\s*==\s*6\b", combined_k)
        and re.search(r"\bidx_pool\b", combined_k)
        and re.search(r"\bidx_raw_ring\b", combined_k)
    )
    if not has_idx_role:
        v.append("R2_U8_FIRST_ROLES: missing IDX-Fused role at `blk == 6` updating idx_pool & idx_raw_ring")

    # Q-Fused: q_base = has_idx ? 7 : 6 (16 CTAs), Contig64 block = h * 8 + {0..3}
    has_q_base = bool(
        re.search(r"\?\s*7\s*:\s*6\b|\b6\s*\+\s*\(?\s*(?:int\s*\()?[^;]*idx", combined_k)
        and re.search(r"\+\s*16\b|<\s*16\b", combined_k)
    )
    has_q_interleaved = bool(
        re.search(r"\b(?:h|qh|head)\s*\*\s*8\b|\(\s*(?:h|qh|head)\s*<<\s*3\s*\)", combined_k)
    )
    if not (has_q_base and has_q_interleaved):
        v.append("R2_U8_FIRST_ROLES: missing Q-Fused role at `q_base = has_idx ? 7 : 6` with interleaved Contig64 `h * 8 + 0..3`")

    # Gate-GEMV: g_base = q_base + 16 (64 CTAs), Contig64 block = h * 8 + 4 + s4,
    # qg_out write with 8192 row stride at either `h*512 + 256 + s4*64` or algebraically identical `b64 * 64 + r64`
    has_gate_split = bool(
        re.search(r"(?:>>\s*2|/\s*4)", combined_k)
        and re.search(r"(?:&\s*3|%\s*4)", combined_k)
    )
    has_gate_c64 = bool(
        re.search(r"(?:\*\s*8|<<\s*3)\s*\+\s*4\s*\+", combined_k)
        or re.search(r"\+\s*4\s*\+\s*(?:s4|sub4|q4|b4)", combined_k)
    )
    has_gate_out = bool(
        re.search(r"\b8192[uU]?\b", combined_k)
        and re.search(r"\bqg_out\b", combined_k)
        and (
            (re.search(r"\b512[uU]?\b", combined_k) and re.search(r"\b256[uU]?\b", combined_k))
            or re.search(r"\b(?:b64|b64_g)\s*\*\s*64\s*\+\s*(?:r64|\(\s*tid\s*>>\s*2\s*\))", combined_k)
        )
    )
    if not (has_gate_split and has_gate_c64 and has_gate_out):
        v.append("R2_U8_FIRST_ROLES: missing Gate-GEMV 64-CTA role with interleaved Contig64 `h * 8 + 4 + s4` writing qg_out[..., h*512 + 256 + s4*64]")

    # Zero dead intermediate output pointers in kernel signature
    if re.search(r"\b(?:kraw|vraw|v_out|idx_kraw)\b", k_hdr):
        v.append("R2_NO_DEAD_INTERMEDIATE_WRITES: fused kernel header must not accept dead intermediate output buffers (kraw/vraw/idx_kraw)")

    return v


def audit_r3_smem_lmem_atomic_barriers(repack_hip_src: str) -> List[str]:
    """Audit R3: SMEM <= 2,540 B, 0-LMEM, 0-Atomic, convergent barriers, R==2 union live safety, math guards."""
    v: List[str] = []
    kernel, _, helpers = _find_qsa_fused_kernel_and_launcher(repack_hip_src)
    if kernel is None:
        v.append("R3_KERNEL_MISSING: cannot audit R3 without QSA fused kernel")
        return v

    k_hdr, k_body, _, _ = kernel
    all_bodies = [k_body] + [h[1] for h in helpers]
    combined = "\n".join(all_bodies)

    # 1. Static SMEM <= 2,540 B for both R=1 and R=2
    for r_val in (1, 2):
        try:
            total_b = 0
            all_entries: List[Tuple[str, int]] = []
            for bdy in all_bodies:
                sb, ents = compute_static_smem_bytes(bdy, {"R": r_val}, file_src=repack_hip_src)
                total_b += sb
                all_entries.extend(ents)
            if total_b == 0:
                v.append(f"R3_STATIC_SMEM_LE_2540: R={r_val} parsed 0 B static SMEM (missing __shared__?)")
            elif total_b > 2540:
                v.append(f"R3_STATIC_SMEM_LE_2540: R={r_val} static SMEM = {total_b} B exceeds 2,540 B (3 KiB 4-Cluster cliff!) entries={all_entries}")
        except Exception as exc:
            v.append(f"R3_STATIC_SMEM_LE_2540: failed to parse static SMEM for R={r_val}: {exc}")

    # 2. Zero non-`__shared__` local stack arrays (0-LMEM)
    lmem_hits: List[str] = []
    for bdy in all_bodies:
        lmem_hits.extend(find_local_stack_arrays(bdy))
    if lmem_hits:
        v.append(f"R3_ZERO_LMEM_STACK_ARRAYS: found non-__shared__ local stack arrays (LMEM risk): {lmem_hits}")

    # 3. Zero atomicAdd / atomicOr / atomicCAS / atomicMax; require __ballot_sync
    atomics = re.findall(r"\batomic(?:Add|Or|And|Xor|Min|Max|Exch|CAS)\b", combined)
    if atomics:
        v.append(f"R3_ZERO_ATOMIC: forbidden atomic ops in QSA fused kernel: {sorted(set(atomics))}")
    if "__ballot_sync" not in combined:
        v.append("R3_ZERO_ATOMIC: non-finite reduction must use warp `__ballot_sync` (zero-atomic)")

    # 4. Zero thread-divergent `__syncthreads()`
    div_syncs: List[str] = []
    for bdy in all_bodies:
        div_syncs.extend(find_divergent_syncthreads(bdy))
    if div_syncs:
        v.append(f"R3_NO_DIVERGENT_SYNCTHREADS: thread-divergent __syncthreads() detected: {div_syncs}")

    # 5. R==2 SMEM union live-value preservation:
    if re.search(r"\b__shared__\s+(?:alignas\([^)]*\)\s*)?union\b", combined):
        clean_k = strip_cpp_comments(combined, blank_strings=True)
        sign1_positions = [m.start() for m in re.finditer(r"\bk\w*Sign1\b", clean_k)]
        for lm in re.finditer(r"\bfor\s*\(\s*int\s+(\w+)\s*=\s*0\s*;\s*\1\s*<\s*(?:R|rows)\s*;\s*\+\+\1\s*\)\s*\{", clean_k):
            loop_var = lm.group(1)
            lb = find_matching_delim(clean_k, lm.end() - 1, "{", "}")
            if lb == -1:
                continue
            lbody = clean_k[lm.end():lb]
            reads_sm_row = bool(re.search(rf"\b\w*f256\s*\[\s*{re.escape(loop_var)}\s*\]", lbody))
            writes_sm_wht = bool(re.search(r"\b(?:saw|sv|s_q|wht)\b[^;]*=", lbody)) or bool(re.search(r"\bk\w*Sign1\b", lbody))
            if reads_sm_row and writes_sm_wht:
                v.append(
                    f"R3_R2_SMEM_UNION_LIVE_SAFETY: loop `for (int {loop_var} = 0; {loop_var} < R; ++{loop_var})` "
                    "reads aliased SMEM f256[r] while overwriting SMEM union in WHT/SAW4 (row 0 clobbers row 1!)"
                )
        if not sign1_positions:
            v.append("R3_R2_SMEM_UNION_LIVE_SAFETY: missing Rademacher WHT (k*Sign1) in fused kernel")
        else:
            has_r1_extract = bool(
                re.search(r"\b(?:raw1|val1|x1_row|row1|q1|k1|v1|r1_val|xval1|v_r1|y1_raw|y1_pre)\b", clean_k)
                or re.search(r"if\s*(?:constexpr\s*)?\(\s*R\s*==\s*2\s*\)[^{]*\{[^}]*\[1\]", clean_k, re.DOTALL)
            )
            if not has_r1_extract:
                v.append("R3_R2_SMEM_UNION_LIVE_SAFETY: R==2 must preserve row-1 values from SMEM union into registers before row-0 WHT/SAW4")

    # 6. Math exactness guards + bit-exact Rademacher WHT sign-table verification if defined in file
    if not re.search(r"1\.0f\s*/\s*sqrtf\s*\(", combined):
        v.append("R3_MATH_EXACTNESS_GUARDS: Q/K RMSNorm must use `1.0f / sqrtf(...)` to match saw4.hip 0-ULP")
    if "rsqrtf(" not in combined:
        v.append("R3_MATH_EXACTNESS_GUARDS: IDX 128-dim RMSNorm must use `rsqrtf(...)` to match saw4.hip 0-ULP")
    if not re.search(r"0x7c00u?", combined, re.IGNORECASE):
        v.append("R3_MATH_EXACTNESS_GUARDS: missing non-finite FP16 +Inf sentinel `0x7c00u`")
    if not (re.search(r"&\s*63\s*\)\s*==\s*63", combined) and re.search(r"-\s*63\b", combined)):
        v.append("R3_MATH_EXACTNESS_GUARDS: missing hot-tail 64-row archive trigger `(pos & 63) == 63` with `pos - 63` start")

    clean_file = strip_cpp_comments(repack_hip_src, blank_strings=True)
    for tag, expected_tbl in (("Sign1", K_SIGN1), ("Sign2", K_SIGN2)):
        for m in re.finditer(rf"\b(k\w*{tag})\s*\[\s*128\s*\]\s*=\s*\{{([^}}]+)\}}", clean_file):
            vals = tuple(int(tok) for tok in re.findall(r"-?\d+", m.group(2)))
            if vals != expected_tbl:
                v.append(
                    f"R3_WHT_SIGN_TABLE_EXACT: {m.group(1)}[128] disagrees with saw4.hip canonical {tag} "
                    f"(len={len(vals)} vs 128)"
                )

    return v


# =============================================================================
# 3. Module B: IEEE-754 float32 + FP16 0-ULP Two-Kernel Oracle & 87-CTA Simulator
# =============================================================================

K_INV_SQRT_128 = struct.unpack("<f", struct.pack("<f", 0.08838834764831845))[0]
K_RMS_STEP_MULT = struct.unpack("<f", struct.pack("<f", 0.3356))[0]

K_SIGN1: Tuple[int, ...] = (
    -1, 1, 1, -1, -1, 1, -1, 1, -1, -1, 1, 1, 1, 1, 1, 1,
    1, -1, 1, -1, 1, -1, -1, 1, 1, 1, -1, 1, 1, -1, -1, -1,
    -1, 1, 1, -1, 1, 1, -1, 1, -1, 1, 1, -1, -1, 1, -1, 1,
    1, 1, 1, -1, -1, -1, -1, -1, 1, -1, 1, 1, 1, 1, -1, 1,
    -1, -1, 1, -1, -1, -1, 1, -1, -1, -1, 1, -1, -1, -1, 1, 1,
    1, -1, -1, 1, 1, 1, -1, -1, 1, 1, -1, 1, 1, -1, 1, -1,
    -1, 1, 1, -1, 1, -1, 1, -1, 1, 1, 1, 1, -1, 1, -1, 1,
    1, -1, 1, 1, -1, -1, -1, -1, -1, 1, 1, -1, 1, 1, -1, 1,
)

K_SIGN2: Tuple[int, ...] = (
    1, 1, 1, 1, -1, 1, 1, -1, 1, -1, -1, -1, 1, -1, -1, -1,
    1, 1, -1, -1, 1, -1, 1, -1, 1, -1, -1, 1, -1, 1, 1, 1,
    1, 1, -1, -1, -1, 1, -1, -1, -1, -1, -1, -1, 1, 1, 1, -1,
    1, -1, 1, 1, 1, -1, -1, 1, -1, -1, -1, -1, -1, -1, 1, 1,
    1, -1, 1, -1, -1, -1, -1, 1, -1, 1, -1, 1, -1, -1, 1, 1,
    -1, 1, -1, 1, 1, -1, 1, -1, -1, -1, -1, 1, -1, -1, 1, -1,
    1, -1, 1, 1, 1, -1, -1, 1, -1, 1, -1, 1, 1, -1, -1, 1,
    -1, 1, -1, 1, 1, -1, 1, -1, 1, -1, -1, -1, -1, -1, 1, -1,
)

_PACK_F = struct.Struct("<f").pack
_UNPACK_F = struct.Struct("<f").unpack
_UNPACK_U32 = struct.Struct("<I").unpack
_PACK_U32 = struct.Struct("<I").pack
_PACK_E = struct.Struct("<e").pack
_UNPACK_E = struct.Struct("<e").unpack
_PACK_U16 = struct.Struct("<H").pack
_UNPACK_U16 = struct.Struct("<H").unpack


def f32(x: float) -> float:
    return _UNPACK_F(_PACK_F(x))[0]


def f32_bits(x: float) -> int:
    return _UNPACK_U32(_PACK_F(x))[0]


def bits_to_f32(b: int) -> float:
    return _UNPACK_F(_PACK_U32(b & 0xFFFFFFFF))[0]


def f32_add(a: float, b: float) -> float:
    return f32(a + b)


def f32_sub(a: float, b: float) -> float:
    return f32(a - b)


def f32_mul(a: float, b: float) -> float:
    return f32(a * b)


def f32_div(a: float, b: float) -> float:
    return f32(a / b)


def f32_sqrt(x: float) -> float:
    return f32(math.sqrt(x)) if x >= 0.0 else float("nan")


def f32_inv_sqrt_exact(x: float) -> float:
    """`1.0f / sqrtf(x)` — exact double rounding to f32 matching saw4.hip Q/K RMSNorm."""
    return f32_div(1.0, f32_sqrt(x))


def f32_rsqrt_approx(x: float) -> float:
    """Simulated hardware `rsqrtf(x)`: faithful 1-ULP reciprocal-sqrt approximation."""
    # Exact 1/sqrt(double) rounded directly to f32 differs from f32(1.0f / f32(sqrtf(x)))
    # on inputs where double-rounding of sqrtf+div introduces a 1-ULP discrepancy!
    if x < 0.0:
        return float("nan")
    if x == 0.0:
        return float("inf")
    return f32(1.0 / math.sqrt(float(x)))


def f32_to_f16_bits_rn(x: float) -> int:
    """IEEE-754 float32 -> binary16 round-to-nearest-even (`__half_as_ushort(__float2half_rn(x))`)."""
    if math.isnan(x):
        return 0x7E00
    if math.isinf(x):
        return 0xFC00 if math.copysign(1.0, x) < 0 else 0x7C00
    try:
        return _UNPACK_U16(_PACK_E(x))[0]
    except OverflowError:
        return 0xFC00 if math.copysign(1.0, x) < 0 else 0x7C00


def f16_bits_to_f32(bits: int) -> float:
    """`__half2float(__ushort_as_half(bits))`."""
    return f32(_UNPACK_E(_PACK_U16(bits & 0xFFFF))[0])


def quantize_s4_f32(y: float, stored_scale: float) -> int:
    """Exact replica of `saw4.hip:quantize_s4` (`__MUSA_BUILD__` branch)."""
    mag = f32_div(abs(y), stored_scale)
    if mag > 7.0:
        mag = 7.0
    q = min(7, int(round(mag)))  # Python round() is IEEE-754 round-half-to-even (__float2int_rn)
    return -q if y < 0.0 else q


def f32_pow(base: float, exp: float) -> float:
    return f32(math.pow(base, exp))


def f32_sincos(theta: float) -> Tuple[float, float]:
    return f32(math.sin(theta)), f32(math.cos(theta))


def warp_sum_32(vals: Sequence[float]) -> float:
    """Exact 32-lane `__shfl_xor_sync` tree sum (`off = 16, 8, 4, 2, 1`)."""
    buf = list(vals)
    for off in (16, 8, 4, 2, 1):
        nxt = [0.0] * 32
        for i in range(32):
            nxt[i] = f32_add(buf[i], buf[i ^ off])
        buf = nxt
    return buf[0]


def warp_max_32(vals: Sequence[float]) -> float:
    buf = list(vals)
    for off in (16, 8, 4, 2, 1):
        nxt = [0.0] * 32
        for i in range(32):
            a, b = buf[i], buf[i ^ off]
            nxt[i] = b if (math.isnan(a) or b > a) else a
        buf = nxt
    return buf[0]


def hadamard128_f32(vals: Sequence[float]) -> List[float]:
    """Exact 128-pt Rademacher WHT matching `saw4.hip:q4_prep_5in1_body`."""
    x = [f32_mul(vals[i], float(K_SIGN1[i])) for i in range(128)]
    for h in (1, 2, 4, 8, 16, 32, 64):
        nxt = [0.0] * 128
        for lane in range(128):
            peer = x[lane ^ h]
            nxt[lane] = f32_sub(peer, x[lane]) if (lane & h) else f32_add(x[lane], peer)
        x = nxt
    return [f32_mul(x[i], f32_mul(K_INV_SQRT_128, float(K_SIGN2[i]))) for i in range(128)]


def saw4_encode_half_128(y: Sequence[float], bad: bool) -> Tuple[bytes, int]:
    """Exact replica of `saw4_encode_y_256` for one 128-dim half-head -> `(64B codes, u16 scale)`."""
    yy = [0.0] * 128 if bad else list(y)
    wpk = [warp_max_32([abs(yy[w * 32 + l]) for l in range(32)]) for w in range(4)]
    wss = [warp_sum_32([f32_mul(yy[w * 32 + l], yy[w * 32 + l]) for l in range(32)]) for w in range(4)]
    peak = max(max(wpk[0], wpk[1]), max(wpk[2], wpk[3]))
    ss_tot = f32_add(f32_add(wss[0], wss[1]), f32_add(wss[2], wss[3]))
    rms = f32_sqrt(f32_mul(ss_tot, f32_div(1.0, 128.0)))

    cand_bits = [0x3C00] * 4
    if peak != 0.0:
        cands = [
            f32_mul(peak, f32_div(1.0, 7.0)),
            f32_mul(peak, f32_div(f32(0.85), 7.0)),
            f32_mul(peak, f32_div(f32(0.72), 7.0)),
            f32_mul(K_RMS_STEP_MULT, rms),
        ]
        for ci, cval in enumerate(cands):
            clamped = cval if (not math.isnan(cval) and cval < 65504.0) else 65504.0
            bits = f32_to_f16_bits_rn(clamped)
            if (not math.isfinite(cval)) or bits >= 0x7C00:
                bits = 0x7BFF
            elif bits == 0:
                bits = 0x0001
            cand_bits[ci] = bits

    best_bits = 0x3C00
    if peak != 0.0:
        best_bits = cand_bits[0]
        best_err = None
        for ci in range(4):
            stored = f16_bits_to_f32(cand_bits[ci])
            werrs = []
            for w in range(4):
                lane_errs = []
                for l in range(32):
                    val = yy[w * 32 + l]
                    qi = quantize_s4_f32(val, stored)
                    diff = f32_sub(val, f32_mul(float(qi), stored))
                    lane_errs.append(f32_mul(diff, diff))
                werrs.append(warp_sum_32(lane_errs))
            tot = f32_add(f32_add(werrs[0], werrs[1]), f32_add(werrs[2], werrs[3]))
            if best_err is None or tot < best_err:
                best_err = tot
                best_bits = cand_bits[ci]

    if bad:
        return bytes(64), 0x7C00

    stored = f16_bits_to_f32(best_bits)
    qs = [quantize_s4_f32(yy[i], stored) & 0xF for i in range(128)]
    codes = bytearray(64)
    for i in range(64):
        codes[i] = qs[2 * i] | (qs[2 * i + 1] << 4)
    return bytes(codes), best_bits


def quantize_x_2048_inline(x_row: Sequence[float]) -> Tuple[List[int], float, int]:
    """Exact inline FP32 -> U8 activation quantization matching `imma_repack.hip`."""
    assert len(x_row) == 2048
    am = 0.0
    for v in x_row:
        av = abs(v)
        if av > am:
            am = av
    xsc = f32_div(am, 127.0) if am > 0.0 else 0.0
    inv = f32_div(127.0, am) if am > 0.0 else 0.0
    xu8 = [0] * 2048
    xsu = 0
    for i, v in enumerate(x_row):
        q = int(round(f32_mul(v, inv)))
        if q < -127:
            q = -127
        elif q > 127:
            q = 127
        u = q + 128
        xu8[i] = u
        xsu += u
    return xu8, xsc, xsu


@dataclasses.dataclass
class CompactContig64Mat:
    """
    Compact full-2048-dim Contig64 U4/U8 matrix representation.
    Each row stores genuine 2048 weights (split into independent Pass-0 [0..1023] and
    Pass-1 [1024..2047] halves so Pass-Outer 2-Pass correctness is truly exercised!),
    plus per-row `w_sc`, `w_su`, `out_scale`, and `is_u4`.
    """
    n_out: int
    is_u4: bool
    out_scale: float
    # Block-level compact generator: each C64 block has 64 rows, each row is 64-byte base
    # tiled 16x for Pass-0 and a distinct 64-byte base tiled 16x for Pass-1 (2048 weights total).
    pass0_rows: List[bytes]   # len == n_out, each 64B (tiled 16x -> 1024 weights)
    pass1_rows: List[bytes]   # len == n_out, each 64B (tiled 16x -> 1024 weights)
    w_sc: List[float]
    w_su: List[int]
    # Optional direct non-finite override on specific (row_idx, output_row) to inject NaN/Inf cleanly
    inject_override: Dict[Tuple[int, int], float] = dataclasses.field(default_factory=dict)

    def dot_pass0(self, mr: int, x_p0_folded: Sequence[int]) -> int:
        # Exact sum_{k=0..1023} w[mr, k] * x[k] == sum_{j=0..63} base0[j] * (sum_{t=0..15} x[t*64+j])
        return sum(map(operator.mul, self.pass0_rows[mr], x_p0_folded))

    def dot_pass1(self, mr: int, x_p1_folded: Sequence[int]) -> int:
        return sum(map(operator.mul, self.pass1_rows[mr], x_p1_folded))

    def dequant_row(self, mr: int, dot_u: int, xsu: int, xsc: float, row_idx: int) -> float:
        if (row_idx, mr) in self.inject_override:
            return self.inject_override[(row_idx, mr)]
        wsu = self.w_su[mr]
        ws = f32_mul(self.w_sc[mr], self.out_scale)
        if self.is_u4:
            sd = (dot_u - (wsu << 7) - (xsu << 3) + (2048 << 10)) & 0xFFFFFFFF
        else:
            sd = (dot_u - ((wsu + xsu) << 7) + 2048 * 16384) & 0xFFFFFFFF
        if sd >= 0x80000000:
            sd -= 0x100000000
        return f32_mul(float(sd), f32_mul(ws, xsc))


def fold_x_halves(xu8: Sequence[int]) -> Tuple[List[int], List[int]]:
    """Exact linear folding of x[0..1023] and x[1024..2047] mod 64 (0-bit exact integer identity)."""
    p0 = [0] * 64
    p1 = [0] * 64
    for t in range(16):
        o0 = t * 64
        o1 = 1024 + t * 64
        for j in range(64):
            p0[j] += xu8[o0 + j]
            p1[j] += xu8[o1 + j]
    return p0, p1


def make_synth_mat(
    rng: random.Random,
    n_out: int,
    is_u4: bool,
    out_scale: float = 1.0,
    scale_mag: float = 0.015,
    all_zero: bool = False,
) -> CompactContig64Mat:
    """Create a deterministic full-2048 Contig64 U4 or U8 matrix with distinct Pass-0 / Pass-1 weights."""
    p0_rows: List[bytes] = []
    p1_rows: List[bytes] = []
    w_sc: List[float] = []
    w_su: List[int] = []
    zero_val = 8 if is_u4 else 128
    lo, hi = (0, 15) if is_u4 else (0, 255)
    for mr in range(n_out):
        if all_zero:
            b0 = bytes([zero_val] * 64)
            b1 = bytes([zero_val] * 64)
            sc = f32(scale_mag)
        else:
            b0 = bytes(rng.randint(lo, hi) for _ in range(64))
            b1 = bytes(rng.randint(lo, hi) for _ in range(64))
            sc = f32(scale_mag * (0.6 + 0.8 * ((mr * 37 + 11) % 29) / 29.0))
        p0_rows.append(b0)
        p1_rows.append(b1)
        w_sc.append(sc)
        w_su.append((sum(b0) + sum(b1)) * 16)
    return CompactContig64Mat(
        n_out=n_out,
        is_u4=is_u4,
        out_scale=f32(out_scale),
        pass0_rows=p0_rows,
        pass1_rows=p1_rows,
        w_sc=w_sc,
        w_su=w_su,
    )


class SmemUnionClobberError(RuntimeError):
    """Raised by GuardedSmemUnion when aliased `f256[1]` is read after `saw` overwrote the union."""


class DivergentBarrierDeadlockError(RuntimeError):
    """Raised when a simulated 256-thread CTA hits `__syncthreads()` with non-full active mask."""


class GuardedSmemUnion:
    """
    Exact 2,048 B aliased SMEM union model:
      - `sx[512]` (u32, 2048 B)
      - `f256[2][256]` (f32, 2048 B)
      - `saw` (WHT `sv[256]` + SAW4 scratch, <= 2048 B)
    Writing `saw` explicitly poisons `f256` with `None` so any post-clobber read of `f256[1]`
    immediately detonates `SmemUnionClobberError`!
    """

    def __init__(self) -> None:
        self.owner: str = "init"
        self.f256: List[List[Optional[float]]] = [[None] * 256, [None] * 256]

    def write_sx(self) -> None:
        self.owner = "sx"
        self.f256 = [[None] * 256, [None] * 256]

    def write_f256(self, r: int, vals: Sequence[float]) -> None:
        self.owner = "f256"
        self.f256[r] = list(vals)

    def read_f256(self, r: int) -> List[float]:
        if self.owner == "saw" or any(v is None for v in self.f256[r]):
            raise SmemUnionClobberError(
                f"SMEM union live-value clobber: reading f256[{r}] after union overwritten by `{self.owner}`!"
            )
        return [float(v) for v in self.f256[r]]  # type: ignore[arg-type]

    def enter_saw_scratch(self) -> None:
        self.owner = "saw"
        # Poison both f256[0] and f256[1] to model real 2,048 B union aliasing
        self.f256 = [[None] * 256, [None] * 256]


@dataclasses.dataclass
class QsaTestState:
    """Mutable KV/Hot-Tail/IDX/Q/Gate output state for exact bit-level comparison."""
    qg_out: List[int]                  # f32 bits [rows * 8192]
    q_out: List[int]                   # f32 bits [rows * 4096]
    k_codes: Dict[Tuple[int, int], bytes]    # (pos, group 0..3) -> 64B
    k_scales: Dict[Tuple[int, int], int]     # (pos, group 0..3) -> u16
    v_codes: Dict[Tuple[int, int], bytes]    # (pos, group 0..3) -> 64B
    v_scales: Dict[Tuple[int, int], int]     # (pos, group 0..3) -> u16
    hot_k: Dict[Tuple[int, int], List[int]]  # (slot 0..127, kvh 0..1) -> 256 u16 bits
    hot_v: Dict[Tuple[int, int], List[int]]  # (slot 0..127, kvh 0..1) -> 256 u16 bits
    idx_raw_ring: Dict[int, List[int]]       # (pos & 31) -> 128 f32 bits
    idx_pool: Dict[int, List[int]]           # (pos // idx_block) -> 128 f32 bits
    # Dead intermediate canaries (touched ONLY by 2-kernel oracle, NEVER by fused kernel!)
    kraw_canary: List[int]
    v_canary: List[int]
    idx_kraw_canary: List[int]


def make_initial_state(
    rng: random.Random,
    rows: int,
    pos0: int,
    use_hot: bool,
    has_idx: bool,
    canary_bits: int = 0x5A5A5A5A,
) -> QsaTestState:
    """Pre-populate hot-tail ring (for 64-row archive) and idx_raw_ring (for idx_block mean pool)."""
    hot_k: Dict[Tuple[int, int], List[int]] = {}
    hot_v: Dict[Tuple[int, int], List[int]] = {}
    if use_hot:
        # Populate previous 128 slots with realistic finite FP16 values (plus one non-finite sentinel slot
        # if pos0 triggers archive on a specific case, injected separately by the caller if requested).
        for slot in range(128):
            for kvh in range(2):
                hot_k[(slot, kvh)] = [
                    f32_to_f16_bits_rn(f32(((slot * 13 + kvh * 7 + j * 3) % 41 - 20) * 0.05))
                    for j in range(256)
                ]
                hot_v[(slot, kvh)] = [
                    f32_to_f16_bits_rn(f32(((slot * 11 + kvh * 5 + j * 7) % 37 - 18) * 0.06))
                    for j in range(256)
                ]
    idx_ring: Dict[int, List[int]] = {}
    if has_idx:
        for slot in range(32):
            idx_ring[slot] = [
                f32_bits(f32(((slot * 17 + j * 5) % 53 - 26) * 0.04))
                for j in range(128)
            ]
    return QsaTestState(
        qg_out=[canary_bits] * (rows * 8192),
        q_out=[canary_bits] * (rows * 4096),
        k_codes={},
        k_scales={},
        v_codes={},
        v_scales={},
        hot_k=hot_k,
        hot_v=hot_v,
        idx_raw_ring=idx_ring,
        idx_pool={},
        kraw_canary=[canary_bits] * (rows * 512),
        v_canary=[canary_bits] * (rows * 512),
        idx_kraw_canary=[canary_bits] * (rows * 128),
    )


def clone_state(st: QsaTestState) -> QsaTestState:
    return QsaTestState(
        qg_out=list(st.qg_out),
        q_out=list(st.q_out),
        k_codes=dict(st.k_codes),
        k_scales=dict(st.k_scales),
        v_codes=dict(st.v_codes),
        v_scales=dict(st.v_scales),
        hot_k={k: list(val) for k, val in st.hot_k.items()},
        hot_v={k: list(val) for k, val in st.hot_v.items()},
        idx_raw_ring={k: list(val) for k, val in st.idx_raw_ring.items()},
        idx_pool={k: list(val) for k, val in st.idx_pool.items()},
        kraw_canary=list(st.kraw_canary),
        v_canary=list(st.v_canary),
        idx_kraw_canary=list(st.idx_kraw_canary),
    )


def _rmsnorm_rope_256(
    xr: Sequence[float],
    norm_w: Optional[Sequence[float]],
    n_rot: int,
    theta_scale: float,
    turn_pos: int,
    eps: float,
    use_rsqrt_bug: bool = False,
) -> List[float]:
    """Exact replica of `saw4.hip:q4_prep_5in1_body` Q/K 256-dim RMSNorm + RoPE."""
    sw = [warp_sum_32([f32_mul(xr[w * 32 + l], xr[w * 32 + l]) for l in range(32)]) for w in range(8)]
    ss = f32_add(
        f32_add(f32_add(sw[0], sw[1]), f32_add(sw[2], sw[3])),
        f32_add(f32_add(sw[4], sw[5]), f32_add(sw[6], sw[7])),
    )
    denom_arg = f32_add(f32_mul(ss, f32_div(1.0, 256.0)), eps)
    scale = f32_rsqrt_approx(denom_arg) if use_rsqrt_bug else f32_inv_sqrt_exact(denom_arg)
    half = n_rot >> 1
    out = [0.0] * 256
    for tid in range(256):
        if tid >= n_rot:
            base = f32_mul(xr[tid], scale)
            out[tid] = f32_mul(base, norm_w[tid]) if norm_w is not None else base
        else:
            j = tid if tid < half else (tid - half)
            theta = f32_mul(float(turn_pos), f32_pow(theta_scale, float(j)))
            x0 = f32_mul(xr[j], scale)
            x1 = f32_mul(xr[j + half], scale)
            if norm_w is not None:
                x0 = f32_mul(x0, norm_w[j])
                x1 = f32_mul(x1, norm_w[j + half])
            s, c = f32_sincos(theta)
            out[tid] = (
                f32_sub(f32_mul(x0, c), f32_mul(x1, s))
                if tid < half
                else f32_add(f32_mul(x0, s), f32_mul(x1, c))
            )
    return out


def _archive_hot_half(
    hot_plane: Dict[Tuple[int, int], List[int]],
    codes_dst: Dict[Tuple[int, int], bytes],
    scales_dst: Dict[Tuple[int, int], int],
    kvh: int,
    sub: int,
    target_pos: int,
    off_by_one_bug: bool = False,
) -> None:
    """Archive 64 completed hot-tail rows `[target_pos - 63 .. target_pos]` for `(kvh, sub)`."""
    blk_start = (target_pos - 62) if off_by_one_bug else (target_pos - 63)
    group = kvh * 2 + sub
    lo = sub * 128
    hi = lo + 128
    for i in range(64):
        rp = blk_start + i
        slot = rp & 127
        hrow = hot_plane[(slot, kvh)][lo:hi]
        ys = [f16_bits_to_f32(b) for b in hrow]
        bad = any(not math.isfinite(val) for val in ys)
        codes, sc = saw4_encode_half_128(ys, bad)
        codes_dst[(rp, group)] = codes
        scales_dst[(rp, group)] = sc


def run_two_kernel_oracle(
    x_rows: Sequence[Sequence[float]],
    wq: CompactContig64Mat,
    wk: CompactContig64Mat,
    wv: CompactContig64Mat,
    widx: Optional[CompactContig64Mat],
    q_norm: Optional[Sequence[float]],
    k_norm: Optional[Sequence[float]],
    idx_k_norm: Optional[Sequence[float]],
    idx_block: int,
    n_rot: int,
    theta_scale: float,
    pos: int,
    turn0: int,
    eps: float,
    at: Optional[Sequence[int]],
    use_hot: bool,
    state: QsaTestState,
) -> QsaTestState:
    """
    Reference 2-Kernel Oracle:
      Kernel 1: `imma_mixed{3,4}` -> writes full `qg_out`, `kraw`, `v`, optional `idx_kraw`.
      Kernel 2: `q4_prep_5in1_window` -> Q/K/V/IDX transforms + SAW4 / Hot-Tail archive.
    """
    rows = len(x_rows)
    has_idx = idx_block > 0 and widx is not None
    # Kernel 1: GEMV with full 2048-dim U8 activation quant
    q_xs = [quantize_x_2048_inline(xr) for xr in x_rows]
    folded = [fold_x_halves(xu8) for xu8, _, _ in q_xs]

    qg_f = [[0.0] * 8192 for _ in range(rows)]
    kraw_f = [[0.0] * 512 for _ in range(rows)]
    vraw_f = [[0.0] * 512 for _ in range(rows)]
    idx_f = [[0.0] * 128 for _ in range(rows)] if has_idx else []

    for r in range(rows):
        _, xsc, xsu = q_xs[r]
        fp0, fp1 = folded[r]
        for mr in range(8192):
            val = wq.dequant_row(mr, wq.dot_pass0(mr, fp0) + wq.dot_pass1(mr, fp1), xsu, xsc, r)
            qg_f[r][mr] = val
            state.qg_out[r * 8192 + mr] = f32_bits(val)
        for mr in range(512):
            kv = wk.dequant_row(mr, wk.dot_pass0(mr, fp0) + wk.dot_pass1(mr, fp1), xsu, xsc, r)
            vv = wv.dequant_row(mr, wv.dot_pass0(mr, fp0) + wv.dot_pass1(mr, fp1), xsu, xsc, r)
            kraw_f[r][mr] = kv
            vraw_f[r][mr] = vv
            state.kraw_canary[r * 512 + mr] = f32_bits(kv)
            state.v_canary[r * 512 + mr] = f32_bits(vv)
        if has_idx and widx is not None:
            for mr in range(128):
                iv = widx.dequant_row(mr, widx.dot_pass0(mr, fp0) + widx.dot_pass1(mr, fp1), xsu, xsc, r)
                idx_f[r][mr] = iv
                state.idx_kraw_canary[r * 128 + mr] = f32_bits(iv)

    # Kernel 2: `q4_prep_5in1_window` row by row
    p0_idx = at[0] if at is not None else pos
    for t in range(rows):
        tpos = at[2 * t] if at is not None else (pos + t)
        tturn = at[2 * t + 1] if at is not None else (turn0 + t)

        # Q (16 heads)
        for h in range(16):
            xr = qg_f[t][h * 512:h * 512 + 256]
            rot = _rmsnorm_rope_256(xr, q_norm, n_rot, theta_scale, tturn, eps)
            h0 = hadamard128_f32(rot[:128])
            h1 = hadamard128_f32(rot[128:])
            out_row = h0 + h1
            base = t * 4096 + h * 256
            for i in range(256):
                state.q_out[base + i] = f32_bits(out_row[i])

        # K (2 KV heads) & V (2 KV heads)
        for is_v in (False, True):
            for kvh in range(2):
                if not is_v:
                    raw = _rmsnorm_rope_256(
                        kraw_f[t][kvh * 256:(kvh + 1) * 256],
                        k_norm, n_rot, theta_scale, tturn, eps,
                    )
                else:
                    raw = list(vraw_f[t][kvh * 256:(kvh + 1) * 256])

                hot_plane = state.hot_v if is_v else state.hot_k
                codes_dst = state.v_codes if is_v else state.k_codes
                scales_dst = state.v_scales if is_v else state.k_scales

                for sub in (0, 1):
                    seg = raw[sub * 128:(sub + 1) * 128]
                    bad = any(not math.isfinite(val) for val in seg)
                    clean_seg = [val if math.isfinite(val) else 0.0 for val in seg]
                    y = hadamard128_f32(clean_seg)
                    if any(not math.isfinite(val) for val in y):
                        bad = True
                    if use_hot:
                        slot = tpos & 127
                        hvals = [0x7C00 if bad else f32_to_f16_bits_rn(val) for val in y]
                        hot_plane[(slot, kvh)][sub * 128:(sub + 1) * 128] = hvals
                        if (tpos & 63) == 63:
                            _archive_hot_half(hot_plane, codes_dst, scales_dst, kvh, sub, tpos)
                    else:
                        codes, sc = saw4_encode_half_128(y, bad)
                        codes_dst[(tpos, kvh * 2 + sub)] = codes
                        scales_dst[(tpos, kvh * 2 + sub)] = sc

        # IDX (blk 20)
        if has_idx and idx_k_norm is not None:
            if tpos % idx_block == idx_block - 1:
                m = [0.0] * 128
                inv_ib = f32_div(1.0, float(idx_block))
                for lane in range(128):
                    s = 0.0
                    for k in range(idx_block):
                        pk = tpos - (idx_block - 1 - k)
                        if pk >= p0_idx:
                            src_val = idx_f[pk - p0_idx][lane]
                        else:
                            src_val = bits_to_f32(state.idx_raw_ring[pk & 31][lane])
                        s = f32_add(s, src_val)
                    m[lane] = f32_mul(s, inv_ib)
                sw = [warp_sum_32([f32_mul(m[w * 32 + l], m[w * 32 + l]) for l in range(32)]) for w in range(4)]
                total_ss = f32_add(f32_add(sw[0], sw[1]), f32_add(sw[2], sw[3]))
                inv = f32_rsqrt_approx(f32_add(f32_mul(total_ss, f32_div(1.0, 128.0)), eps))
                sv = [f32_mul(f32_mul(m[i], inv), idx_k_norm[i]) for i in range(128)]
                half = n_rot >> 1
                turn_first = tturn - (idx_block - 1)
                dst = [0] * 128
                for lane in range(half):
                    theta = f32_mul(float(turn_first), f32_pow(theta_scale, float(lane)))
                    s, c = f32_sincos(theta)
                    x0, x1 = sv[lane], sv[lane + half]
                    dst[lane] = f32_bits(f32_sub(f32_mul(x0, c), f32_mul(x1, s)))
                    dst[lane + half] = f32_bits(f32_add(f32_mul(x0, s), f32_mul(x1, c)))
                for lane in range(n_rot, 128):
                    dst[lane] = f32_bits(sv[lane])
                state.idx_pool[tpos // idx_block] = dst
            state.idx_raw_ring[tpos & 31] = [f32_bits(v) for v in idx_f[t]]

    return state


@dataclasses.dataclass
class FusedBugFlags:
    """Fault-injection switches used exclusively by Module C adversarial counterexamples."""
    non_interleaved_qg: bool = False
    vhalf_divergent_sync: bool = False
    r2_union_clobber: bool = False
    r2_idx_miss_row0: bool = False
    hot_archive_off_by_one: bool = False
    nonfinite_drop_sentinel: bool = False
    q_rmsnorm_rsqrt_bug: bool = False


def run_fused_87cta_sim(
    x_rows: Sequence[Sequence[float]],
    wq: CompactContig64Mat,
    wk: CompactContig64Mat,
    wv: CompactContig64Mat,
    widx: Optional[CompactContig64Mat],
    q_norm: Optional[Sequence[float]],
    k_norm: Optional[Sequence[float]],
    idx_k_norm: Optional[Sequence[float]],
    idx_block: int,
    n_rot: int,
    theta_scale: float,
    pos: int,
    turn0: int,
    eps: float,
    at: Optional[Sequence[int]],
    use_hot: bool,
    state: QsaTestState,
    bugs: FusedBugFlags = FusedBugFlags(),
) -> Tuple[QsaTestState, int]:
    """
    Faithful 87/86-CTA U8-first single-kernel fused simulator with:
      - Pass-Outer 2-Pass (Pass 0: k=0..1023, Pass 1: k=1024..2047)
      - GuardedSmemUnion (active poison on `saw` entry!)
      - 256-thread convergent barrier enforcement
      - Zero writes to `qg_out[Q]`, `kraw_canary`, `v_canary`, `idx_kraw_canary`.
    Returns `(state, launched_grid_ctas)`.
    """
    rows = len(x_rows)
    assert rows in (1, 2)
    has_idx = idx_block > 0 and widx is not None
    grid_ctas = 87 if has_idx else 86
    q_base = 7 if has_idx else 6
    g_base = q_base + 16  # 23 or 22; 64 Gate CTAs -> 87 or 86 total

    q_xs = [quantize_x_2048_inline(xr) for xr in x_rows]
    folded = [fold_x_halves(xu8) for xu8, _, _ in q_xs]
    p0_idx = at[0] if at is not None else pos

    def sync_256(active_threads: int) -> None:
        if active_threads != 256:
            raise DivergentBarrierDeadlockError(
                f"__syncthreads() invoked with only {active_threads}/256 active threads (warp deadlock!)"
            )

    def gemv_pass_outer(mat: CompactContig64Mat, b64_list: Sequence[int], sm: GuardedSmemUnion) -> List[List[float]]:
        """Pass-Outer 2-Pass: Pass 0 over all blocks in `b64_list`, then Pass 1 over all blocks."""
        n_b = len(b64_list)
        # Pass 0: sx holds x[0..1023]
        sm.write_sx()
        acc = [[0] * (n_b * 64) for _ in range(rows)]
        for bi, b64 in enumerate(b64_list):
            for r in range(rows):
                fp0 = folded[r][0]
                for i in range(64):
                    acc[r][bi * 64 + i] = mat.dot_pass0(b64 * 64 + i, fp0)
        sync_256(256)
        # Pass 1: sx holds x[1024..2047]
        sm.write_sx()
        out = [[0.0] * (n_b * 64) for _ in range(rows)]
        for bi, b64 in enumerate(b64_list):
            for r in range(rows):
                fp1 = folded[r][1]
                _, xsc, xsu = q_xs[r]
                for i in range(64):
                    mr = b64 * 64 + i
                    dot_u = acc[r][bi * 64 + i] + mat.dot_pass1(mr, fp1)
                    out[r][bi * 64 + i] = mat.dequant_row(mr, dot_u, xsu, xsc, r)
        sync_256(256)
        return out

    def encode_kv_half(
        raw_half: Sequence[float],
        is_v: bool,
        kvh: int,
        sub: int,
        tpos: int,
        sm: GuardedSmemUnion,
    ) -> None:
        sm.enter_saw_scratch()
        if is_v and bugs.vhalf_divergent_sync:
            # Fault injection CE03: `__syncthreads()` inside `if (tid < 128)`!
            sync_256(128)
        sync_256(256)
        bad = any(not math.isfinite(val) for val in raw_half)
        clean_seg = [val if math.isfinite(val) else 0.0 for val in raw_half]
        y = hadamard128_f32(clean_seg)
        if any(not math.isfinite(val) for val in y):
            bad = True
        hot_plane = state.hot_v if is_v else state.hot_k
        codes_dst = state.v_codes if is_v else state.k_codes
        scales_dst = state.v_scales if is_v else state.k_scales

        if use_hot:
            slot = tpos & 127
            if bad and bugs.nonfinite_drop_sentinel:
                # Fault injection CE07: drop 0x7c00 sentinel and emit finite 0.0
                hvals = [0x0000] * 128
            else:
                hvals = [0x7C00 if bad else f32_to_f16_bits_rn(val) for val in y]
            hot_plane[(slot, kvh)][sub * 128:(sub + 1) * 128] = hvals
            sync_256(256)
            if (tpos & 63) == 63:
                _archive_hot_half(
                    hot_plane, codes_dst, scales_dst, kvh, sub, tpos,
                    off_by_one_bug=bugs.hot_archive_off_by_one,
                )
        else:
            if bad and bugs.nonfinite_drop_sentinel:
                codes, sc = saw4_encode_half_128([0.0] * 128, False)
            else:
                codes, sc = saw4_encode_half_128(y, bad)
            codes_dst[(tpos, kvh * 2 + sub)] = codes
            scales_dst[(tpos, kvh * 2 + sub)] = sc

    for blk in range(grid_ctas):
        sm = GuardedSmemUnion()
        if blk < 2:
            # Role 1: K-Fused (2 CTAs, 4 C64 blocks each)
            kvh = blk
            res = gemv_pass_outer(wk, [kvh * 4 + s for s in range(4)], sm)
            for r in range(rows):
                sm.write_f256(r, res[r])
            sync_256(256)
            # Extract row 0 and (if R==2 and not clobber bug) row 1 into scalar registers BEFORE WHT/SAW4!
            rot_rows: List[List[float]] = []
            if rows == 2 and not bugs.r2_union_clobber:
                for r in range(2):
                    tturn = at[2 * r + 1] if at is not None else (turn0 + r)
                    rot_rows.append(_rmsnorm_rope_256(
                        sm.read_f256(r), k_norm, n_rot, theta_scale, tturn, eps,
                        use_rsqrt_bug=bugs.q_rmsnorm_rsqrt_bug,
                    ))
                for r in range(2):
                    tpos = at[2 * r] if at is not None else (pos + r)
                    for sub in (0, 1):
                        encode_kv_half(rot_rows[r][sub * 128:(sub + 1) * 128], False, kvh, sub, tpos, sm)
            else:
                for r in range(rows):
                    tpos = at[2 * r] if at is not None else (pos + r)
                    tturn = at[2 * r + 1] if at is not None else (turn0 + r)
                    rot = _rmsnorm_rope_256(
                        sm.read_f256(r), k_norm, n_rot, theta_scale, tturn, eps,
                        use_rsqrt_bug=bugs.q_rmsnorm_rsqrt_bug,
                    )
                    for sub in (0, 1):
                        encode_kv_half(rot[sub * 128:(sub + 1) * 128], False, kvh, sub, tpos, sm)

        elif blk < 6:
            # Role 2: V-Half-Fused (4 CTAs, 2 C64 blocks each)
            kvh = (blk - 2) >> 1
            vh = (blk - 2) & 1
            res = gemv_pass_outer(wv, [kvh * 4 + vh * 2 + 0, kvh * 4 + vh * 2 + 1], sm)
            # Store 128-dim result in scalar registers (0 SMEM conflict with saw!)
            for r in range(rows):
                tpos = at[2 * r] if at is not None else (pos + r)
                encode_kv_half(res[r], True, kvh, vh, tpos, sm)

        elif has_idx and blk == 6:
            # Role 3: IDX-Fused (1 CTA, 2 C64 blocks)
            assert widx is not None and idx_k_norm is not None
            res = gemv_pass_outer(widx, [0, 1], sm)
            row0_reg = list(res[0])
            row1_reg = list(res[1]) if rows == 2 else []
            for t in range(rows):
                tpos = at[2 * t] if at is not None else (pos + t)
                tturn = at[2 * t + 1] if at is not None else (turn0 + t)
                cur_row = row0_reg if t == 0 else row1_reg
                if tpos % idx_block == idx_block - 1:
                    m = [0.0] * 128
                    inv_ib = f32_div(1.0, float(idx_block))
                    for lane in range(128):
                        s = 0.0
                        for k in range(idx_block):
                            pk = tpos - (idx_block - 1 - k)
                            if pk == tpos:
                                src_val = cur_row[lane]
                            elif pk == p0_idx and t == 1 and not bugs.r2_idx_miss_row0:
                                src_val = row0_reg[lane]
                            elif pk == p0_idx and t == 1 and bugs.r2_idx_miss_row0:
                                # Fault injection CE05: read stale ring instead of row 0!
                                # (Simulate ring not yet updated by using pre-step stale value)
                                src_val = bits_to_f32(state.idx_raw_ring[(pk + 1) & 31][lane])
                            else:
                                src_val = bits_to_f32(state.idx_raw_ring[pk & 31][lane])
                            s = f32_add(s, src_val)
                        m[lane] = f32_mul(s, inv_ib)
                    sw = [warp_sum_32([f32_mul(m[w * 32 + l], m[w * 32 + l]) for l in range(32)]) for w in range(4)]
                    total_ss = f32_add(f32_add(sw[0], sw[1]), f32_add(sw[2], sw[3]))
                    inv = f32_rsqrt_approx(f32_add(f32_mul(total_ss, f32_div(1.0, 128.0)), eps))
                    sv = [f32_mul(f32_mul(m[i], inv), idx_k_norm[i]) for i in range(128)]
                    sync_256(256)
                    half = n_rot >> 1
                    turn_first = tturn - (idx_block - 1)
                    dst = [0] * 128
                    for lane in range(half):
                        theta = f32_mul(float(turn_first), f32_pow(theta_scale, float(lane)))
                        s, c = f32_sincos(theta)
                        x0, x1 = sv[lane], sv[lane + half]
                        dst[lane] = f32_bits(f32_sub(f32_mul(x0, c), f32_mul(x1, s)))
                        dst[lane + half] = f32_bits(f32_add(f32_mul(x0, s), f32_mul(x1, c)))
                    for lane in range(n_rot, 128):
                        dst[lane] = f32_bits(sv[lane])
                    state.idx_pool[tpos // idx_block] = dst
                # Write ring AFTER pooling (matching saw4.hip order)
                state.idx_raw_ring[tpos & 31] = [f32_bits(v) for v in cur_row]

        elif blk < g_base:
            # Role 4: Q-Fused (16 CTAs, 4 C64 blocks `h*8 + 0..3`, zero qg_out write!)
            h = blk - q_base
            b64s = ([h * 4 + s for s in range(4)] if bugs.non_interleaved_qg else [h * 8 + s for s in range(4)])
            res = gemv_pass_outer(wq, b64s, sm)
            for r in range(rows):
                sm.write_f256(r, res[r])
            sync_256(256)
            if rows == 2 and not bugs.r2_union_clobber:
                rots = []
                for r in range(2):
                    tturn = at[2 * r + 1] if at is not None else (turn0 + r)
                    rots.append(_rmsnorm_rope_256(
                        sm.read_f256(r), q_norm, n_rot, theta_scale, tturn, eps,
                        use_rsqrt_bug=bugs.q_rmsnorm_rsqrt_bug,
                    ))
                for r in range(2):
                    sm.enter_saw_scratch()
                    out_row = hadamard128_f32(rots[r][:128]) + hadamard128_f32(rots[r][128:])
                    base = r * 4096 + h * 256
                    for i in range(256):
                        state.q_out[base + i] = f32_bits(out_row[i])
            else:
                for r in range(rows):
                    tturn = at[2 * r + 1] if at is not None else (turn0 + r)
                    rot = _rmsnorm_rope_256(
                        sm.read_f256(r), q_norm, n_rot, theta_scale, tturn, eps,
                        use_rsqrt_bug=bugs.q_rmsnorm_rsqrt_bug,
                    )
                    sm.enter_saw_scratch()
                    out_row = hadamard128_f32(rot[:128]) + hadamard128_f32(rot[128:])
                    base = r * 4096 + h * 256
                    for i in range(256):
                        state.q_out[base + i] = f32_bits(out_row[i])

        else:
            # Role 5: Gate-GEMV (64 CTAs, 1 C64 block `h*8 + 4 + s4`, writes qg_out Gate half!)
            g = blk - g_base
            h = g >> 2
            s4 = g & 3
            b64 = (64 + g) if bugs.non_interleaved_qg else (h * 8 + 4 + s4)
            res = gemv_pass_outer(wq, [b64], sm)
            for r in range(rows):
                dst_off = r * 8192 + h * 512 + 256 + s4 * 64
                for i in range(64):
                    state.qg_out[dst_off + i] = f32_bits(res[r][i])

    return state, grid_ctas


def assert_states_0ulp_and_canaries(
    oracle: QsaTestState,
    fused: QsaTestState,
    rows: int,
    has_idx: bool,
    use_hot: bool,
    canary_bits: int = 0x5A5A5A5A,
) -> None:
    """Assert 0-ULP bit-exactness across all live outputs AND 100% untouched dead canaries."""
    # 1. `q_out` 0-ULP
    if fused.q_out != oracle.q_out:
        for idx, (a, b) in enumerate(zip(oracle.q_out, fused.q_out)):
            if a != b:
                raise AssertionError(
                    f"q_out mismatch at idx={idx}: oracle=0x{a:08x} ({bits_to_f32(a)}) vs fused=0x{b:08x} ({bits_to_f32(b)})"
                )
    # 2. `qg_out`: Q halves UNTOUCHED canary, Gate halves 0-ULP exact
    for r in range(rows):
        for h in range(16):
            q_off = r * 8192 + h * 512
            g_off = q_off + 256
            if any(x != canary_bits for x in fused.qg_out[q_off:q_off + 256]):
                raise AssertionError(f"qg_out[Q] canary clobbered at row={r}, head={h}!")
            if fused.qg_out[g_off:g_off + 256] != oracle.qg_out[g_off:g_off + 256]:
                raise AssertionError(f"qg_out[Gate] mismatch at row={r}, head={h}!")
    # 3. Dead intermediate canaries untouched
    if any(x != canary_bits for x in fused.kraw_canary):
        raise AssertionError("Dead intermediate kraw buffer was written by fused kernel!")
    if any(x != canary_bits for x in fused.v_canary):
        raise AssertionError("Dead intermediate v_ buffer was written by fused kernel!")
    if any(x != canary_bits for x in fused.idx_kraw_canary):
        raise AssertionError("Dead intermediate idx_kraw buffer was written by fused kernel!")
    # 4. SAW4 codes & scales
    if fused.k_codes != oracle.k_codes or fused.k_scales != oracle.k_scales:
        raise AssertionError(f"K SAW4 mismatch: scales fused={fused.k_scales} vs oracle={oracle.k_scales}")
    if fused.v_codes != oracle.v_codes or fused.v_scales != oracle.v_scales:
        raise AssertionError(f"V SAW4 mismatch: scales fused={fused.v_scales} vs oracle={oracle.v_scales}")
    # 5. Hot-tail rings
    if use_hot:
        if fused.hot_k != oracle.hot_k:
            raise AssertionError("hot_k ring mismatch!")
        if fused.hot_v != oracle.hot_v:
            raise AssertionError("hot_v ring mismatch!")
    # 6. IDX ring & pool
    if has_idx:
        if fused.idx_raw_ring != oracle.idx_raw_ring:
            raise AssertionError("idx_raw_ring mismatch!")
        if fused.idx_pool != oracle.idx_pool:
            raise AssertionError("idx_pool mismatch!")


# =============================================================================
# 4. Algorithm-G Constrained Combinatorial Testing (CCT) Table (18 Feasible Rows)
# =============================================================================

@dataclasses.dataclass(frozen=True)
class CctRow:
    cid: str
    req_subset: Tuple[str, ...]
    rows: int
    idx_block: int                       # 0 => no IDX (86 CTAs); 1..31 => IDX (87 CTAs)
    use_hot: bool
    pos: int
    turn0: int
    at: Optional[Tuple[int, ...]]        # None or length 2*rows
    mat_u4: Tuple[bool, bool, bool, bool]  # (wq, wk, wv, widx) independent U4/U8!
    q_norm_on: bool
    k_norm_on: bool
    n_rot: int
    numeric_edge: str                    # normal / nan_k0 / inf_k1 / nan_v0 / inf_v1 / all_zero / large / tiny
    expect_grid: int
    expect_archives: int                 # number of archived positions (0, 1, or 2)
    expect_idx_writes: int               # number of idx_pool writes (0, 1, or 2)


CCT_MATRIX: Tuple[CctRow, ...] = (
    # Error-prone high-interaction rows FIRST (R=2 + hot-tail archive + IDX row0->row1 dep + hetero formats)
    CctRow("CCT01_r2_hot_arch63_idx_r0dep_hetero", ("R2_87CTA", "R3_UNION_R2", "R4_HOT_ARCH", "R4_IDX_R0_DEP", "R4_HETERO"),
           rows=2, idx_block=4, use_hot=True, pos=62, turn0=100, at=None,
           mat_u4=(True, False, True, False), q_norm_on=True, k_norm_on=True, n_rot=64,
           numeric_edge="normal", expect_grid=87, expect_archives=1, expect_idx_writes=1),
    CctRow("CCT02_r2_hot_arch63_first_row_wrap", ("R2_87CTA", "R3_UNION_R2", "R4_HOT_ARCH", "R4_IDX_HIT0"),
           rows=2, idx_block=8, use_hot=True, pos=63, turn0=200, at=None,
           mat_u4=(False, True, False, True), q_norm_on=True, k_norm_on=True, n_rot=128,
           numeric_edge="normal", expect_grid=87, expect_archives=1, expect_idx_writes=1),
    # Physical feasibility constraint: when idx_block > 0, idx_dim == 128 requires n_rot <= 128
    # (n_rot == 256 is exercised on non-IDX QSA layers such as CCT14).
    CctRow("CCT03_r2_cold_idx_b1_both_hit_at_nonmono", ("R2_87CTA", "R4_AT_PTR", "R4_IDX_BOTH", "R4_NORM_NULL"),
           rows=2, idx_block=1, use_hot=False, pos=10, turn0=10, at=(15, 77, 16, 99),
           mat_u4=(True, True, True, True), q_norm_on=False, k_norm_on=False, n_rot=128,
           numeric_edge="normal", expect_grid=87, expect_archives=0, expect_idx_writes=2),
    CctRow("CCT04_r2_no_idx_86cta_hot_wrap127", ("R2_86CTA", "R3_UNION_R2", "R4_HOT_WRAP128"),
           rows=2, idx_block=0, use_hot=True, pos=127, turn0=50, at=None,
           mat_u4=(True, False, False, False), q_norm_on=True, k_norm_on=False, n_rot=64,
           numeric_edge="normal", expect_grid=86, expect_archives=1, expect_idx_writes=0),
    CctRow("CCT05_r2_idx31_boundary_r0dep_all_u8", ("R2_87CTA", "R4_IDX_MAX31", "R4_ALL_U8"),
           rows=2, idx_block=31, use_hot=False, pos=60, turn0=60, at=None,
           mat_u4=(False, False, False, False), q_norm_on=False, k_norm_on=True, n_rot=64,
           numeric_edge="normal", expect_grid=87, expect_archives=0, expect_idx_writes=1),
    CctRow("CCT06_r1_hot_arch63_nonfin_nan_k0", ("R2_87CTA", "R3_NONFIN_HOT", "R4_HOT_ARCH"),
           rows=1, idx_block=16, use_hot=True, pos=63, turn0=63, at=None,
           mat_u4=(True, False, False, False), q_norm_on=True, k_norm_on=True, n_rot=64,
           numeric_edge="nan_k0", expect_grid=87, expect_archives=1, expect_idx_writes=1),
    CctRow("CCT07_r2_hot_nonfin_inf_v1_no_arch", ("R2_86CTA", "R3_NONFIN_HOT", "R3_VHALF"),
           rows=2, idx_block=0, use_hot=True, pos=12, turn0=12, at=None,
           mat_u4=(True, False, True, False), q_norm_on=True, k_norm_on=True, n_rot=128,
           numeric_edge="inf_v1", expect_grid=86, expect_archives=0, expect_idx_writes=0),
    CctRow("CCT08_r1_cold_nonfin_inf_k1", ("R2_86CTA", "R3_NONFIN_COLD"),
           rows=1, idx_block=0, use_hot=False, pos=19, turn0=33, at=None,
           mat_u4=(True, True, False, False), q_norm_on=True, k_norm_on=True, n_rot=64,
           numeric_edge="inf_k1", expect_grid=86, expect_archives=0, expect_idx_writes=0),
    CctRow("CCT09_r2_cold_nonfin_nan_v0", ("R2_87CTA", "R3_NONFIN_COLD", "R3_VHALF"),
           rows=2, idx_block=8, use_hot=False, pos=6, turn0=6, at=None,
           mat_u4=(False, True, True, False), q_norm_on=True, k_norm_on=True, n_rot=64,
           numeric_edge="nan_v0", expect_grid=87, expect_archives=0, expect_idx_writes=1),
    CctRow("CCT10_r1_cold_all_zero_peak_0x3c00", ("R2_86CTA", "R4_ZERO_PEAK"),
           rows=1, idx_block=0, use_hot=False, pos=0, turn0=0, at=None,
           mat_u4=(True, False, False, False), q_norm_on=True, k_norm_on=True, n_rot=64,
           numeric_edge="all_zero", expect_grid=86, expect_archives=0, expect_idx_writes=0),
    CctRow("CCT11_r1_cold_large_clip_65504_0x7bff", ("R2_86CTA", "R4_LARGE_CLIP"),
           rows=1, idx_block=0, use_hot=False, pos=7, turn0=7, at=None,
           mat_u4=(True, False, False, False), q_norm_on=True, k_norm_on=True, n_rot=64,
           numeric_edge="large", expect_grid=86, expect_archives=0, expect_idx_writes=0),
    CctRow("CCT12_r1_cold_tiny_subnormal_0x0001", ("R2_86CTA", "R4_TINY_SUBNORM"),
           rows=1, idx_block=0, use_hot=False, pos=8, turn0=8, at=None,
           mat_u4=(True, False, False, False), q_norm_on=True, k_norm_on=True, n_rot=64,
           numeric_edge="tiny", expect_grid=86, expect_archives=0, expect_idx_writes=0),
    CctRow("CCT13_r1_hot_at_ptr_arch63_idx_miss", ("R2_87CTA", "R4_AT_PTR", "R4_HOT_ARCH"),
           rows=1, idx_block=16, use_hot=True, pos=0, turn0=0, at=(191, 512),
           mat_u4=(True, False, False, False), q_norm_on=True, k_norm_on=True, n_rot=64,
           numeric_edge="normal", expect_grid=87, expect_archives=1, expect_idx_writes=1),
    CctRow("CCT14_r2_hot_at_ptr_double_arch_jump", ("R2_86CTA", "R4_AT_PTR", "R4_HOT_ARCH_2X"),
           rows=2, idx_block=0, use_hot=True, pos=0, turn0=0, at=(63, 10, 127, 25),
           mat_u4=(True, False, False, False), q_norm_on=True, k_norm_on=True, n_rot=256,
           numeric_edge="normal", expect_grid=86, expect_archives=2, expect_idx_writes=0),
    CctRow("CCT15_r1_cold_idx_no_trigger_ring_only", ("R2_87CTA", "R4_IDX_MISS"),
           rows=1, idx_block=16, use_hot=False, pos=3, turn0=3, at=None,
           mat_u4=(True, False, False, True), q_norm_on=False, k_norm_on=True, n_rot=128,
           numeric_edge="normal", expect_grid=87, expect_archives=0, expect_idx_writes=0),
    CctRow("CCT16_r2_cold_mid_no_hot_standard_qwen4", ("R2_87CTA", "R3_UNION_R2", "R4_STD_QWEN4"),
           rows=2, idx_block=16, use_hot=False, pos=14, turn0=14, at=None,
           mat_u4=(True, False, False, False), q_norm_on=True, k_norm_on=True, n_rot=64,
           numeric_edge="normal", expect_grid=87, expect_archives=0, expect_idx_writes=1),
)


def build_case_inputs(row: CctRow, seed: int) -> Tuple[Any, ...]:
    rng = random.Random(seed)
    all_zero = (row.numeric_edge == "all_zero")
    scale_mag = 0.015
    if row.numeric_edge == "large":
        scale_mag = 12000.0
    elif row.numeric_edge == "tiny":
        scale_mag = 1e-13
    x_rows = [
        [0.0 if all_zero else f32(rng.uniform(-1.5, 1.5)) for _ in range(2048)]
        for _ in range(row.rows)
    ]
    wq = make_synth_mat(rng, 8192, row.mat_u4[0], out_scale=1.0, scale_mag=scale_mag, all_zero=all_zero)
    wk = make_synth_mat(rng, 512, row.mat_u4[1], out_scale=1.0, scale_mag=scale_mag, all_zero=all_zero)
    wv = make_synth_mat(rng, 512, row.mat_u4[2], out_scale=1.0, scale_mag=scale_mag, all_zero=all_zero)
    widx = (
        make_synth_mat(rng, 128, row.mat_u4[3], out_scale=1.0, scale_mag=scale_mag, all_zero=all_zero)
        if row.idx_block > 0
        else None
    )
    if row.numeric_edge == "nan_k0":
        wk.inject_override[(0, 17)] = float("nan")
    elif row.numeric_edge == "inf_k1":
        wk.inject_override[(0, 256 + 128 + 9)] = float("inf")
    elif row.numeric_edge == "nan_v0":
        wv.inject_override[(row.rows - 1, 5)] = float("nan")
    elif row.numeric_edge == "inf_v1":
        wv.inject_override[(row.rows - 1, 256 + 128 + 33)] = float("-inf")

    q_norm = [f32(rng.uniform(0.7, 1.4)) for _ in range(256)] if row.q_norm_on else None
    k_norm = [f32(rng.uniform(0.7, 1.4)) for _ in range(256)] if row.k_norm_on else None
    idx_k_norm = [f32(rng.uniform(0.7, 1.4)) for _ in range(128)] if row.idx_block > 0 else None
    init_state = make_initial_state(rng, row.rows, row.pos, row.use_hot, row.idx_block > 0)
    return x_rows, wq, wk, wv, widx, q_norm, k_norm, idx_k_norm, init_state


# =============================================================================
# 5. Module C: Host `q4attn` Fallback State-Machine Simulator (for CE08)
# =============================================================================

@dataclasses.dataclass
class HotTailHostSim:
    """Models q4attn host-side hot-tail state transitions across fused + fallback paths."""
    recording: bool
    has_hot_ptrs: bool
    fused_returns: bool
    fallback_runs_5in1: bool
    prepare_calls: int = 0
    state_label: str = "kHotTailClean"
    lin_mixed_calls: int = 0
    prep_5in1_calls: int = 0
    q4apply_calls: int = 0

    def run_q4attn(self, *, bug_double_prepare: bool = False, bug_premature_hot_ahead: bool = False) -> None:
        hot_prepared = False
        # Fused attempt BEFORE lin_mixed
        if self.has_hot_ptrs:
            if not self.recording:
                self.prepare_calls += 1
                hot_prepared = True
            elif bug_premature_hot_ahead:
                # Bug: mutates host state BEFORE confirming fused succeeded!
                self.state_label = "kHotTailHotAhead"
        if self.fused_returns:
            if self.has_hot_ptrs and self.recording:
                self.state_label = "kHotTailHotAhead"
            self.q4apply_calls += 1
            return
        # Fallback: 2-kernel path
        self.lin_mixed_calls += 1
        if self.fallback_runs_5in1:
            if self.has_hot_ptrs:
                if not self.recording:
                    if bug_double_prepare or not hot_prepared:
                        self.prepare_calls += 1
                else:
                    self.state_label = "kHotTailHotAhead"
            self.prep_5in1_calls += 1
            self.q4apply_calls += 1


# =============================================================================
# 6. Module D: Two Distinct-Style Golden Fixture Sets + 20 Single-Point Mutants
# =============================================================================

GOLDEN_A_SEAMS_CUDA = r"""
#include <dlfcn.h>
#include <saw4_gpu.hpp>

void q4attn(Qwen4* e, Qwen4::Block& b, int il, int64_t pos, int n) {
    if (!q4compressed(e)) return original_q4attn(e, b, il, pos, n);
    int64_t first = 0;
    const auto* axes = e->turns(pos, n, &first);
    const auto* at = e->recording_ ? e->at_ : nullptr;
    const int room = at ? e->room(n) : 0;
    const bool sparse = b.idx_block > 0 && (at ? room : pos + n) > e->qsa_dense_limit(b.idx_block);
    bool hot_prepared = false;
#if defined(__MUSA_BUILD__)
    static const bool qsa_5in1_single_on = [] {
        const char* v = std::getenv("HERD_MUSA_QSA_5IN1");
        return !(v && v[0] == '0' && v[1] == '\0');
    }();
    bool hachi_may_run = false;
    if (qsa_5in1_single_on && saw() && !axes && !sparse && (n == 1 || n == 2) &&
        !hachi_may_run && e->head_dim_ == 256 && e->n_head_ == 16 && e->n_kv_ == 2 &&
        (b.idx_block <= 0 || (e->idx_dim_ == 128 && b.idx_block <= 31))) {
        using QsaFusedFn = bool (*)(
            const void*, float, int, int, const void*, float, int, int,
            const void*, float, int, int, const void*, float, int, int,
            const float*, float*, float*, const float*, const float*,
            void*, uint16_t*, void*, uint16_t*,
            const float*, float*, float*, int, int, float,
            long long, long long, int, float, const long long*,
            uint16_t*, uint16_t*, void*) noexcept;
        static const QsaFusedFn fused_fn = reinterpret_cast<QsaFusedFn>(
            dlsym(RTLD_DEFAULT, "herd_imma_qsa_mixed_prep_rN"));
        if (fused_fn) {
            const Cache c = q4cache(e, b, e->bound());
            uint16_t *hot_k = nullptr, *hot_v = nullptr;
            q4_hot_tail_ptrs(e, il, e->bound(), hot_k, hot_v);
            if (hot_k && hot_v && !e->recording_) {
                q4_hot_tail_prepare_single_seq(e, e->bound(), pos);
                hot_prepared = true;
            }
            if (fused_fn(b.wq.p, b.wq.scale, b.wq.n_in, b.wq.n_out,
                         b.wk.p, b.wk.scale, b.wk.n_in, b.wk.n_out,
                         b.wv.p, b.wv.scale, b.wv.n_in, b.wv.n_out,
                         b.idx_block > 0 ? b.idx_k_proj.p : nullptr,
                         b.idx_block > 0 ? b.idx_k_proj.scale : 1.0f,
                         b.idx_block > 0 ? b.idx_k_proj.n_in : 0,
                         b.idx_block > 0 ? b.idx_k_proj.n_out : 0,
                         e->xn_, e->qg_, e->q_, fp(b.q_norm), fp(b.k_norm),
                         c.k, c.ks, c.v, c.vs,
                         b.idx_block > 0 ? fp(b.idx_k_norm) : nullptr,
                         b.idx_block > 0 ? b.idx_raw_ring : nullptr,
                         b.idx_block > 0 ? b.idx_pool : nullptr,
                         b.idx_block, e->n_rot_, e->theta_scale_,
                         pos, first, n, e->rms_eps_, at, hot_k, hot_v, e->st_)) {
                if (hot_k && hot_v && e->recording_) {
                    q4_hot_tail_set_state(e, e->bound(), kHotTailHotAhead);
                }
                q4apply(e, b, c, e->bound(), il, 0, pos, n, at, room, b.idx_pool, false, false, true, hot_k, hot_v);
                q4project_out(e, b, n);
                return;
            }
        }
    }
#endif
    bool projected = e->lin_mixed(nullptr, nullptr, 4, n);
    if (!hot_prepared && !e->recording_) {
        q4_hot_tail_prepare_single_seq(e, e->bound(), pos);
    }
    q4apply(e, b, q4cache(e, b, e->bound()), e->bound(), il, 0, pos, n, at, room, b.idx_pool, false, false);
    q4project_out(e, b, n);
}
"""

GOLDEN_A_GM_SEAMS = r"""
extern "C" __attribute__((visibility("default"))) bool herd_imma_qsa_mixed_prep_rN(
    const void* wq_p, float wq_scale, int wq_n_in, int wq_n_out,
    const void* wk_p, float wk_scale, int wk_n_in, int wk_n_out,
    const void* wv_p, float wv_scale, int wv_n_in, int wv_n_out,
    const void* widx_p, float widx_scale, int widx_n_in, int widx_n_out,
    const float* x, float* qg_out, float* q_out,
    const float* q_norm, const float* k_norm,
    void* k_codes, uint16_t* k_scales, void* v_codes, uint16_t* v_scales,
    const float* idx_k_norm, float* idx_raw_ring, float* idx_pool, int idx_block,
    int n_rot, float theta_scale, long long pos, long long turn0,
    int rows, float eps, const long long* at,
    uint16_t* hot_k, uint16_t* hot_v, void* stream) noexcept {
    static const bool enabled = [] {
        const char* v = std::getenv("HERD_MUSA_QSA_FUSE_MIXED4_PREP");
        return v && v[0] == '1';
    }();
    if (!enabled || !wq_p || !wk_p || !wv_p || !x || !qg_out || !q_out || !stream) return false;
    if (rows != 1 && rows != 2) return false;
    if (wq_n_in != 2048 || wk_n_in != 2048 || wv_n_in != 2048) return false;
    if (wq_n_out != 8192 || wk_n_out != 512 || wv_n_out != 512) return false;
    const bool has_idx = (idx_block > 0);
    if (has_idx && (!widx_p || widx_n_in != 2048 || widx_n_out != 128 || idx_block > 31)) return false;

    auto fill_mat = [](const void* p, float sc, int n_in, int n_out, gm::ImmaGrMatDesc& d) -> bool {
        if (gm::tp2_lookup_dense(p)) return false;
        if (const auto* u4 = gm::imma_lookup_u4_dense(p)) {
            if (u4->is_u3 || u4->smooth_off != 0 || u4->n_in != n_in || u4->n_out != n_out) return false;
            d = {u4->base, u4->scales_off, u4->wsums_off, u4->n_in, u4->n_out, u4->n_out_padded, true, sc, false};
            return true;
        }
        if (const auto* u8 = gm::imma_lookup_u8(p)) {
            if (u8->smooth_off != 0 || u8->n_in != n_in || u8->n_out != n_out) return false;
            d = {u8->base, u8->scales_off, u8->wsums_off, u8->n_in, u8->n_out, u8->n_out_padded, false, sc, false};
            return true;
        }
        return false;
    };
    gm::ImmaQsaMixedPrepDesc desc{};
    if (!fill_mat(wq_p, wq_scale, 2048, 8192, desc.wq)) return false;
    if (!fill_mat(wk_p, wk_scale, 2048, 512, desc.wk)) return false;
    if (!fill_mat(wv_p, wv_scale, 2048, 512, desc.wv)) return false;
    if (has_idx && !fill_mat(widx_p, widx_scale, 2048, 128, desc.widx)) return false;
    return gm::imma_qsa_mixed_prep_rN(desc, stream);
}
"""

GOLDEN_A_REPACK_HPP = r"""
struct ImmaQsaMixedPrepDesc {
    ImmaGrMatDesc wq{};
    ImmaGrMatDesc wk{};
    ImmaGrMatDesc wv{};
    ImmaGrMatDesc widx{};
    const float* x = nullptr;
    int rows = 1;
};
bool imma_qsa_mixed_prep_rN(const ImmaQsaMixedPrepDesc& d, void* stream);
"""

GOLDEN_A_REPACK_HIP = r"""
#if defined(__MUSA_BUILD__)
template <int R, bool USE_HOT>
__global__ void __launch_bounds__(256, 4)
imma_qsa_mixed_prep_rN_kernel(
    const float* __restrict__ x, int rows,
    const void* wq_b, size_t wq_sc, size_t wq_ws, float wq_os, bool wq_u4,
    const void* wk_b, size_t wk_sc, size_t wk_ws, float wk_os, bool wk_u4,
    const void* wv_b, size_t wv_sc, size_t wv_ws, float wv_os, bool wv_u4,
    const void* wi_b, size_t wi_sc, size_t wi_ws, float wi_os, bool wi_u4, bool has_idx,
    float* __restrict__ qg_out, float* __restrict__ q_out,
    const float* __restrict__ q_norm, const float* __restrict__ k_norm,
    uint8_t* __restrict__ k_codes, uint16_t* __restrict__ k_scales,
    uint8_t* __restrict__ v_codes, uint16_t* __restrict__ v_scales,
    const float* __restrict__ idx_k_norm, float* __restrict__ idx_raw_ring,
    float* __restrict__ idx_pool, int idx_block, int n_rot, float theta_scale,
    long long pos, long long turn0, float eps, const long long* __restrict__ at,
    uint16_t* __restrict__ hot_k, uint16_t* __restrict__ hot_v) {
    __shared__ union {
        uint32_t sx[512];
        float f256[R][256];
        struct {
            float sv[256];
            float s_werr[2][4][4];
            float s_wpk[2][4];
            float s_wss[2][4];
            uint8_t s_q[2][128];
            uint16_t cand_bits[2][4];
            uint16_t s_scale_bits[2];
        } saw;
    } sm;
    __shared__ float sw[8];
    __shared__ uint32_t s_bad[2];

    const int blk = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    const int sub = tid >> 7;
    const int lane = tid & 127;
    const int q_base = has_idx ? 7 : 6;
    const int g_base = q_base + 16;

    if (blk < 2) {
        const int kvh = blk;
        const int b64_0 = kvh * 4;
        float raw0 = 0.0f, raw1 = 0.0f;
        // RMSNorm + RoPE: extract both rows BEFORE entering sm.saw!
        const float scale = 1.0f / sqrtf(sw[0] * (1.0f / 256.0f) + eps);
        raw0 = sm.f256[0][tid] * scale;
        if constexpr (R == 2) { raw1 = sm.f256[1][tid] * scale; }
        __syncthreads();
        const unsigned bm = __ballot_sync(0xffffffffu, !isfinite(raw0));
        if ((tid & 31) == 0) s_bad[sub] = bm;
        __syncthreads();
        float xw = raw0 * static_cast<float>(kSign1[lane]);
        sm.saw.sv[tid] = xw;
        __syncthreads();
        if constexpr (USE_HOT) {
            uint16_t hb = s_bad[sub] ? uint16_t(0x7c00u) : uint16_t(0u);
            hot_k[tid] = hb;
            __syncthreads();
            if ((pos & 63) == 63) {
                const long long blk_start = pos - 63;
                for (int i = 0; i < 64; ++i) { __syncthreads(); }
            }
        }
    } else if (blk < 6) {
        const int kvh = (blk - 2) >> 1;
        const int vh = (blk - 2) & 1;
        const int b64_v = kvh * 4 + vh * 2;
        const int group = kvh * 2 + vh;
        const unsigned bm = __ballot_sync(0xffffffffu, false);
        __syncthreads();
        if (tid < 128) { sm.saw.sv[lane] = float(b64_v + group + bm); }
        __syncthreads();
    } else if (has_idx && blk == 6) {
        const float inv = rsqrtf(sw[0] * (1.0f / 128.0f) + eps);
        __syncthreads();
        if (tid < 128) {
            idx_pool[tid] = inv * idx_k_norm[tid];
            idx_raw_ring[(pos & 31) * 128 + tid] = inv;
        }
    } else if (blk < g_base) {
        const int h = blk - q_base;
        const int b64_q = h * 8;
        float val0 = sm.f256[0][tid], val1 = 0.0f;
        if constexpr (R == 2) { val1 = sm.f256[1][tid]; }
        __syncthreads();
        q_out[h * 256 + tid] = val0 + val1 + float(b64_q);
    } else {
        const int g = blk - g_base;
        const int h = g >> 2;
        const int s4 = g & 3;
        const int b64_g = h * 8 + 4 + s4;
        qg_out[0 * 8192 + h * 512 + 256 + s4 * 64 + (tid >> 2)] = float(b64_g);
    }
}

bool imma_qsa_mixed_prep_rN(const ImmaQsaMixedPrepDesc& d, void* stream) {
    const bool has_idx = (d.idx_block > 0);
    const unsigned grid = has_idx ? 87u : 86u;
    imma_qsa_mixed_prep_rN_kernel<2, true><<<grid, 256, 0, static_cast<cudaStream_t>(stream)>>>();
    return true;
}
#endif
"""

# Golden Style B: genuinely different C++ coding style (helper fn for dlsym, `86 + int(has_idx)`,
# `/ 2` & `% 2`, `struct` outside helper, separate `recording_` guard) -> MUST ALSO yield 0 FP!
GOLDEN_B_SEAMS_CUDA = r"""
#include <dlfcn.h>
#include <saw4_gpu.hpp>

static auto resolve_qsa_fused_fn() {
    using Fn = bool (*)(
        const void*, float, int, int, const void*, float, int, int,
        const void*, float, int, int, const void*, float, int, int,
        const float*, float*, float*, const float*, const float*,
        void*, uint16_t*, void*, uint16_t*,
        const float*, float*, float*, int, int, float,
        long long, long long, int, float, const long long*,
        uint16_t*, uint16_t*, void*) noexcept;
    static const Fn ptr = (Fn)dlsym(RTLD_DEFAULT, "herd_imma_qsa_mixed_prep_rN");
    return ptr;
}

void q4attn(Qwen4* e, Qwen4::Block& b, int il, int64_t pos, int n) {
    int64_t first = 0;
    const auto* axes = e->turns(pos, n, &first);
    const auto* at = e->recording_ ? e->at_ : nullptr;
    const int room = at ? e->room(n) : 0;
    const bool sparse = b.idx_block > 0 && pos + n > e->qsa_dense_limit(b.idx_block);
    bool hot_tail_prepared = false;
#if defined(__MUSA_BUILD__)
    static const bool qsa_5in1_single_on = std::getenv("HERD_MUSA_QSA_5IN1") == nullptr;
    bool hachi_may_run = false;
    if (qsa_5in1_single_on && saw() && !axes && !sparse && n >= 1 && n <= 2 && !hachi_may_run &&
        e->head_dim_ == 256 && e->n_head_ == 16 && e->n_kv_ == 2 &&
        (b.idx_block <= 0 || (b.idx_block <= 31 && e->idx_dim_ == 128))) {
        if (auto fn = resolve_qsa_fused_fn()) {
            const Cache c = q4cache(e, b, e->bound());
            uint16_t *hot_k = nullptr, *hot_v = nullptr;
            q4_hot_tail_ptrs(e, il, e->bound(), hot_k, hot_v);
            if (hot_k && hot_v && !e->recording_) {
                q4_hot_tail_prepare_single_seq(e, e->bound(), pos);
                hot_tail_prepared = true;
            }
            const bool ok = fn(b.wq.p, 1.0f, 2048, 8192, b.wk.p, 1.0f, 2048, 512,
                               b.wv.p, 1.0f, 2048, 512, nullptr, 1.0f, 0, 0,
                               e->xn_, e->qg_, e->q_, fp(b.q_norm), fp(b.k_norm),
                               c.k, c.ks, c.v, c.vs, nullptr, nullptr, nullptr, 0,
                               e->n_rot_, e->theta_scale_, pos, first, n, e->rms_eps_, at, hot_k, hot_v, e->st_);
            if (ok) {
                if (hot_k && hot_v && e->recording_) q4_hot_tail_set_state(e, e->bound(), kHotTailHotAhead);
                q4apply(e, b, c, e->bound(), il, 0, pos, n, at, room, b.idx_pool, false, false, true, hot_k, hot_v);
                q4project_out(e, b, n);
                return;
            }
        }
    }
#endif
    (void)e->lin_mixed(nullptr, nullptr, 3, n);
    if (!hot_tail_prepared && !e->recording_) {
        q4_hot_tail_prepare_single_seq(e, e->bound(), pos);
    }
    q4project_out(e, b, n);
}
"""

GOLDEN_B_GM_SEAMS = r"""
extern "C" {
__attribute__((visibility("default"))) bool herd_imma_qsa_mixed_prep_rN(
    const void* wq_p, float wq_scale, int wq_n_in, int wq_n_out,
    const void* wk_p, float wk_scale, int wk_n_in, int wk_n_out,
    const void* wv_p, float wv_scale, int wv_n_in, int wv_n_out,
    const void* widx_p, float widx_scale, int widx_n_in, int widx_n_out,
    const float* x, float* qg_out, float* q_out,
    const float* q_norm, const float* k_norm,
    void* k_codes, uint16_t* k_scales, void* v_codes, uint16_t* v_scales,
    const float* idx_k_norm, float* idx_raw_ring, float* idx_pool, int idx_block,
    int n_rot, float theta_scale, long long pos, long long turn0,
    int rows, float eps, const long long* at,
    uint16_t* hot_k, uint16_t* hot_v, void* stream) noexcept {
    const char* env_v = std::getenv("HERD_MUSA_QSA_FUSE_MIXED4_PREP");
    if (!env_v || env_v[0] != '1') return false;
    if (rows < 1 || rows > 2) return false;
    if (wq_n_in != 2048 || wq_n_out != 8192 || wk_n_out != 512 || wv_n_out != 512) return false;
    if (idx_block > 0 && (!widx_p || widx_n_out != 128 || idx_block > 31)) return false;
    auto resolve_one = [](const void* p, gm::ImmaGrMatDesc& out) -> bool {
        if (gm::tp2_lookup_dense(p)) return false;
        if (auto* u4 = gm::imma_lookup_u4_dense(p)) {
            if (u4->is_u3 || u4->smooth_off != 0) return false;
            return true;
        }
        if (auto* u8 = gm::imma_lookup_u8(p)) {
            if (u8->smooth_off != 0) return false;
            return true;
        }
        return false;
    };
    gm::ImmaQsaMixedPrepDesc desc{};
    if (!resolve_one(wq_p, desc.wq) || !resolve_one(wk_p, desc.wk) || !resolve_one(wv_p, desc.wv)) return false;
    if (idx_block > 0 && !resolve_one(widx_p, desc.widx)) return false;
    return gm::imma_qsa_mixed_prep_rN(desc, stream);
}
}
"""

GOLDEN_B_REPACK_HIP = (
    """
#if defined(__MUSA_BUILD__)
#ifndef SOME_UNRELATED_MACRO
#define SOME_UNRELATED_MACRO 1
#endif
__device__ __constant__ int8_t kQsaSign1[128] = {
"""
    + ",".join(str(x) for x in K_SIGN1)
    + """
};
__device__ __constant__ int8_t kQsaSign2[128] = {
"""
    + ",".join(str(x) for x in K_SIGN2)
    + """
};
struct QsaSawSmem {
    float sv[2][128];
    float s_werr[2][4][4];
    float s_wpk[2][4];
    float s_wss[2][4];
    uint8_t s_q[2][128];
    uint16_t cand_bits[2][4];
    uint16_t s_scale_bits[2];
};
template <int R, bool USE_HOT>
__global__ void __launch_bounds__(256, 4)
qsa_mixed_prep_musa_kernel(
    const float* __restrict__ x, int rows, bool has_idx,
    float* __restrict__ qg_out, float* __restrict__ q_out,
    const float* __restrict__ idx_k_norm, float* __restrict__ idx_raw_ring,
    float* __restrict__ idx_pool, long long pos, float eps,
    uint16_t* __restrict__ hot_k) {
    __shared__ alignas(16) union {
        uint32_t sx[512];
        float f256[R][256];
        QsaSawSmem saw;
    } sm;
    __shared__ float sw[8];
    __shared__ uint32_t s_bad[2];
    const int blk = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    const int lane = tid & 127;
    const int q_base = 6 + int(has_idx);
    const int g_base = q_base + 16;
    if (blk < 2) {
        const int kvh = blk;
        const int b64 = kvh * 4;
        const float sc = 1.0f / sqrtf(sw[0] * (1.0f / 256.0f) + eps);
        const float xval0 = sm.f256[0][tid] * sc;
        const float xval1 = (R == 2) ? (sm.f256[1][tid] * sc) : 0.0f;
        __syncthreads();
        const unsigned m0 = __ballot_sync(0xffffffffu, !isfinite(xval0 + xval1));
        if ((tid & 31) == 0) s_bad[0] = m0;
        __syncthreads();
        sm.saw.sv[0][lane] = xval0 * float(kQsaSign1[lane]) + float(b64);
        __syncthreads();
        if ((pos & 63) == 63) {
            const long long start = pos - 63;
            hot_k[0] = s_bad[0] ? uint16_t(0x7c00u) : uint16_t(start);
        }
    } else if (blk < 6) {
        const int v_idx = blk - 2;
        const int kvh = v_idx / 2;
        const int vh = v_idx % 2;
        const int b64_v = (kvh << 2) + (vh << 1);
        __syncthreads();
        if (tid < 128) sm.saw.sv[0][lane] = float(b64_v);
        __syncthreads();
    } else if (has_idx && blk == 6) {
        const float inv = rsqrtf(sw[0] * (1.0f / 128.0f) + eps);
        __syncthreads();
        if (tid < 128) {
            idx_pool[tid] = inv * idx_k_norm[tid];
            idx_raw_ring[(pos & 31) * 128 + tid] = inv;
        }
    } else if (blk < g_base) {
        const int head = blk - q_base;
        const int b64_q = (head << 3);
        const float q0 = sm.f256[0][tid];
        const float q1 = (R == 2) ? sm.f256[1][tid] : 0.0f;
        __syncthreads();
        q_out[head * 256 + tid] = q0 + q1 + float(b64_q);
    } else {
        const int g = blk - g_base;
        const int head = g / 4;
        const int s4 = g % 4;
        const int b64_g = (head << 3) + 4 + s4;
        const int mr = b64_g * 64 + (tid >> 2);
        qg_out[8192u + size_t(mr)] = float(b64_g);
    }
}

bool imma_qsa_mixed_prep_rN(const ImmaQsaMixedPrepDesc& d, void* stream) {
    const unsigned grid = 86u + unsigned(int(d.idx_block > 0));
    qsa_mixed_prep_musa_kernel<2, false><<<grid, 256, 0, static_cast<cudaStream_t>(stream)>>>();
    return true;
}
#endif
"""
)


# =============================================================================
# 7. unittest Test Suite (Modules B, C, D, E)
# =============================================================================

class TestWaveM6cOracleAndCct(unittest.TestCase):
    """Module B: IEEE-754 float32 + FP16 0-ULP Oracle vs 87/86-CTA Fused Simulator (16 CCT rows)."""

    def test_cct_matrix_0ulp_and_canaries(self) -> None:
        covered_axes = {
            "rows": set(),
            "has_idx": set(),
            "use_hot": set(),
            "at": set(),
            "q_norm": set(),
            "k_norm": set(),
            "n_rot": set(),
            "edges": set(),
            "wq_fmt": set(),
            "wk_fmt": set(),
            "wv_fmt": set(),
            "widx_fmt": set(),
        }
        for idx, row in enumerate(CCT_MATRIX):
            with self.subTest(cid=row.cid, req_subset=row.req_subset):
                x_rows, wq, wk, wv, widx, q_norm, k_norm, idx_k_norm, init_st = build_case_inputs(row, 1000 + idx)
                st_oracle = clone_state(init_st)
                st_fused = clone_state(init_st)
                eps = f32(1e-6)
                theta_scale = f32(math.pow(1000000.0, -2.0 / float(row.n_rot)))

                run_two_kernel_oracle(
                    x_rows, wq, wk, wv, widx, q_norm, k_norm, idx_k_norm,
                    row.idx_block, row.n_rot, theta_scale, row.pos, row.turn0,
                    eps, row.at, row.use_hot, st_oracle,
                )
                _, grid_ctas = run_fused_87cta_sim(
                    x_rows, wq, wk, wv, widx, q_norm, k_norm, idx_k_norm,
                    row.idx_block, row.n_rot, theta_scale, row.pos, row.turn0,
                    eps, row.at, row.use_hot, st_fused,
                )

                self.assertEqual(grid_ctas, row.expect_grid, f"{row.cid}: grid CTA mismatch")
                assert_states_0ulp_and_canaries(st_oracle, st_fused, row.rows, row.idx_block > 0, row.use_hot)

                # Verify derived contract outcome signatures
                if row.use_hot:
                    archived_pos = {p for (p, _) in st_fused.k_scales.keys()}
                    self.assertEqual(len(archived_pos), row.expect_archives * 64,
                                     f"{row.cid}: expected {row.expect_archives}*64 archived hot-tail rows")
                if row.idx_block > 0:
                    self.assertEqual(len(st_fused.idx_pool), row.expect_idx_writes,
                                     f"{row.cid}: unexpected idx_pool write count")

                # Verify non-finite sentinels when injected
                if row.numeric_edge == "nan_k0":
                    slot = (row.at[0] if row.at else row.pos) & 127
                    self.assertTrue(all(b == 0x7C00 for b in st_fused.hot_k[(slot, 0)][:128]))
                    self.assertEqual(st_fused.k_scales[(row.pos, 0)], 0x7C00)
                    self.assertEqual(st_fused.k_codes[(row.pos, 0)], bytes(64))
                elif row.numeric_edge == "inf_k1":
                    self.assertEqual(st_fused.k_scales[(row.pos, 3)], 0x7C00)
                    self.assertEqual(st_fused.k_codes[(row.pos, 3)], bytes(64))
                elif row.numeric_edge == "nan_v0":
                    tpos = row.pos + row.rows - 1
                    self.assertEqual(st_fused.v_scales[(tpos, 0)], 0x7C00)
                    self.assertEqual(st_fused.v_codes[(tpos, 0)], bytes(64))
                elif row.numeric_edge == "inf_v1":
                    slot = (row.pos + row.rows - 1) & 127
                    self.assertTrue(all(b == 0x7C00 for b in st_fused.hot_v[(slot, 1)][128:]))
                elif row.numeric_edge == "all_zero":
                    self.assertEqual(st_fused.k_scales[(row.pos, 0)], 0x3C00)
                    self.assertEqual(st_fused.v_scales[(row.pos, 0)], 0x3C00)
                elif row.numeric_edge == "large":
                    # V has no RMSNorm so raw large magnitude reaches FP16 max finite clip 0x7BFF
                    self.assertEqual(st_fused.v_scales[(row.pos, 0)], 0x7BFF)
                elif row.numeric_edge == "tiny":
                    # V has no RMSNorm so tiny non-zero magnitude floors to smallest FP16 subnormal 0x0001
                    self.assertEqual(st_fused.v_scales[(row.pos, 0)], 0x0001)

                covered_axes["rows"].add(row.rows)
                covered_axes["has_idx"].add(row.idx_block > 0)
                covered_axes["use_hot"].add(row.use_hot)
                covered_axes["at"].add(row.at is not None)
                covered_axes["q_norm"].add(row.q_norm_on)
                covered_axes["k_norm"].add(row.k_norm_on)
                covered_axes["n_rot"].add(row.n_rot)
                covered_axes["edges"].add(row.numeric_edge)
                covered_axes["wq_fmt"].add(row.mat_u4[0])
                covered_axes["wk_fmt"].add(row.mat_u4[1])
                covered_axes["wv_fmt"].add(row.mat_u4[2])
                if row.idx_block > 0:
                    covered_axes["widx_fmt"].add(row.mat_u4[3])

        # Guarantee full axis value coverage across CCT table
        self.assertEqual(covered_axes["rows"], {1, 2})
        self.assertEqual(covered_axes["has_idx"], {False, True})
        self.assertEqual(covered_axes["use_hot"], {False, True})
        self.assertEqual(covered_axes["at"], {False, True})
        self.assertEqual(covered_axes["q_norm"], {False, True})
        self.assertEqual(covered_axes["k_norm"], {False, True})
        self.assertEqual(covered_axes["n_rot"], {64, 128, 256})
        self.assertEqual(covered_axes["wq_fmt"], {False, True})
        self.assertEqual(covered_axes["wk_fmt"], {False, True})
        self.assertEqual(covered_axes["wv_fmt"], {False, True})
        self.assertEqual(covered_axes["widx_fmt"], {False, True})


class TestWaveM6cAdversarialCounterexamples(unittest.TestCase):
    """Module C: 9 Constructive Adversarial Behavioral Counterexamples (CE01-CE09)."""

    def _run_pair(self, row: CctRow, bugs: FusedBugFlags, seed: int = 4242) -> Tuple[QsaTestState, QsaTestState, int]:
        x_rows, wq, wk, wv, widx, q_norm, k_norm, idx_k_norm, init_st = build_case_inputs(row, seed)
        eps = f32(1e-6)
        theta_scale = f32(math.pow(1000000.0, -2.0 / float(row.n_rot)))
        st_o = clone_state(init_st)
        st_f = clone_state(init_st)
        run_two_kernel_oracle(
            x_rows, wq, wk, wv, widx, q_norm, k_norm, idx_k_norm,
            row.idx_block, row.n_rot, theta_scale, row.pos, row.turn0, eps, row.at, row.use_hot, st_o,
        )
        _, grid = run_fused_87cta_sim(
            x_rows, wq, wk, wv, widx, q_norm, k_norm, idx_k_norm,
            row.idx_block, row.n_rot, theta_scale, row.pos, row.turn0, eps, row.at, row.use_hot, st_f,
            bugs=bugs,
        )
        return st_o, st_f, grid

    def test_ce01_gate_stuffed_into_q_21_cta_starvation(self) -> None:
        """CE01: Stuffing Gate into Q yields 21 CTAs (< 32 MPs -> 34.4% MP starvation); caught by R2."""
        bad_hip = GOLDEN_A_REPACK_HIP.replace("has_idx ? 87u : 86u", "has_idx ? 21u : 20u")
        errs = audit_r2_topology_and_mapping(bad_hip)
        self.assertTrue(any(e.startswith("R2_GRID_87_86") for e in errs), errs)

    def test_ce02_non_interleaved_qg_contig64_blocks(self) -> None:
        """CE02: Non-interleaved Q/Gate Contig64 mapping corrupts Q & Gate outputs vs Oracle."""
        st_o, st_f, _ = self._run_pair(CCT_MATRIX[0], FusedBugFlags(non_interleaved_qg=True))
        with self.assertRaises(AssertionError):
            assert_states_0ulp_and_canaries(st_o, st_f, 2, True, True)

    def test_ce03_vhalf_divergent_syncthreads_deadlock(self) -> None:
        """CE03: `__syncthreads()` inside `if (tid < 128)` in V-Half causes 256T warp deadlock."""
        with self.assertRaises(DivergentBarrierDeadlockError):
            self._run_pair(CCT_MATRIX[0], FusedBugFlags(vhalf_divergent_sync=True))

    def test_ce04_r2_smem_union_clobbers_row1(self) -> None:
        """CE04: R==2 writing sm.saw on row 0 without saving row 1 clobbers sm.f256[1]."""
        with self.assertRaises(SmemUnionClobberError):
            self._run_pair(CCT_MATRIX[0], FusedBugFlags(r2_union_clobber=True))

    def test_ce05_r2_idx_row1_misses_row0_value(self) -> None:
        """CE05: R==2 IDX pooling at row 1 reading stale ring instead of row 0 corrupts idx_pool."""
        st_o, st_f, _ = self._run_pair(CCT_MATRIX[0], FusedBugFlags(r2_idx_miss_row0=True))
        with self.assertRaises(AssertionError):
            assert_states_0ulp_and_canaries(st_o, st_f, 2, True, True)

    def test_ce06_hot_tail_archive_off_by_one(self) -> None:
        """CE06: Hot-tail archive starting at pos-62 instead of pos-63 misses row 0 and misaligns codes."""
        st_o, st_f, _ = self._run_pair(CCT_MATRIX[0], FusedBugFlags(hot_archive_off_by_one=True))
        with self.assertRaises(AssertionError):
            assert_states_0ulp_and_canaries(st_o, st_f, 2, True, True)

    def test_ce07_nonfinite_drops_0x7c00_sentinel(self) -> None:
        """CE07: Failing to write FP16 +Inf `0x7c00` sentinel on NaN/Inf violates both hot & cold contracts."""
        for row in (CCT_MATRIX[5], CCT_MATRIX[7]):  # hot NaN & cold Inf
            st_o, st_f, _ = self._run_pair(row, FusedBugFlags(nonfinite_drop_sentinel=True))
            with self.assertRaises(AssertionError):
                assert_states_0ulp_and_canaries(st_o, st_f, row.rows, row.idx_block > 0, row.use_hot)

    def test_ce08_dlsym_false_fallback_corrupts_hottail(self) -> None:
        """CE08: Fused fallback corrupts hot-tail via double prepare (non-recording) or premature HotAhead (recording)."""
        # Clean contract PASSES
        ok_live = HotTailHostSim(recording=False, has_hot_ptrs=True, fused_returns=False, fallback_runs_5in1=True)
        ok_live.run_q4attn()
        self.assertEqual(ok_live.prepare_calls, 1)
        ok_rec = HotTailHostSim(recording=True, has_hot_ptrs=True, fused_returns=False, fallback_runs_5in1=False)
        ok_rec.run_q4attn()
        self.assertEqual(ok_rec.state_label, "kHotTailClean")

        # Bug 1: Double prepare on non-recording fallback
        bad_live = HotTailHostSim(recording=False, has_hot_ptrs=True, fused_returns=False, fallback_runs_5in1=True)
        bad_live.run_q4attn(bug_double_prepare=True)
        self.assertGreater(bad_live.prepare_calls, 1, "Double prepare bug must be exposed")

        # Bug 2: Premature kHotTailHotAhead pollution when fallback doesn't run 5in1
        bad_rec = HotTailHostSim(recording=True, has_hot_ptrs=True, fused_returns=False, fallback_runs_5in1=False)
        bad_rec.run_q4attn(bug_premature_hot_ahead=True)
        self.assertNotEqual(bad_rec.state_label, "kHotTailClean", "Premature state pollution must be exposed")

    def test_ce09_q_rmsnorm_rsqrtf_1ulp_drift(self) -> None:
        """CE09: Using `rsqrtf` instead of `1.0f / sqrtf` in Q/K RMSNorm causes real IEEE-754 1-ULP drift."""
        # Construct deterministic witness where f32(1/sqrt(double)) != f32(1.0f / f32(sqrtf(x)))
        witness_x = None
        for k in range(1, 2000):
            cand = f32(0.1 + k * 0.00317)
            if f32_bits(f32_inv_sqrt_exact(cand)) != f32_bits(f32_rsqrt_approx(cand)):
                witness_x = cand
                break
        self.assertIsNotNone(witness_x, "Must find IEEE-754 witness separating 1/sqrtf vs rsqrtf")
        # Build constant 256-dim vector whose mean-square + eps == witness_x
        eps = f32(1e-6)
        v_elem = f32_sqrt(f32_sub(witness_x, eps))  # type: ignore[arg-type]
        xr = [v_elem] * 256
        out_exact = _rmsnorm_rope_256(xr, None, 64, f32(0.95), 7, eps, use_rsqrt_bug=False)
        out_bug = _rmsnorm_rope_256(xr, None, 64, f32(0.95), 7, eps, use_rsqrt_bug=True)
        diffs = sum(f32_bits(a) != f32_bits(b) for a, b in zip(out_exact, out_bug))
        self.assertGreater(diffs, 0, "rsqrtf shortcut MUST diverge from 1.0f/sqrtf by >= 1 ULP")


class TestWaveM6cMetaQa(unittest.TestCase):
    """Module D: Closed-Loop Meta-QA — 2 Distinct Golden Styles (0 FP) + 20 Single-Point Mutants (100% Kill)."""

    def test_two_distinct_golden_styles_zero_fp(self) -> None:
        for label, sc, gm, hp, hip in (
            ("Golden_Style_A", GOLDEN_A_SEAMS_CUDA, GOLDEN_A_GM_SEAMS, GOLDEN_A_REPACK_HPP, GOLDEN_A_REPACK_HIP),
            ("Golden_Style_B", GOLDEN_B_SEAMS_CUDA, GOLDEN_B_GM_SEAMS, GOLDEN_A_REPACK_HPP, GOLDEN_B_REPACK_HIP),
        ):
            with self.subTest(golden=label):
                self.assertEqual(audit_r1_cross_module_abi(sc, gm, hp), [], f"{label} R1 FP!")
                self.assertEqual(audit_r2_topology_and_mapping(hip), [], f"{label} R2 FP!")
                self.assertEqual(audit_r3_smem_lmem_atomic_barriers(hip), [], f"{label} R3 FP!")

    def test_20_single_point_mutants_100pct_kill(self) -> None:
        def run_all(sc: str, gm: str, hp: str, hip: str) -> List[str]:
            return (
                audit_r1_cross_module_abi(sc, gm, hp)
                + audit_r2_topology_and_mapping(hip)
                + audit_r3_smem_lmem_atomic_barriers(hip)
            )

        mutants: List[Tuple[str, str, Callable[[], Tuple[str, str, str, str]]]] = [
            ("M01_include_grouped_moe_header", "R1_NO_GROUPED_MOE_INCLUDE", lambda: (
                '#include "../../grouped-moe/src/imma_repack.hpp"\n' + GOLDEN_A_SEAMS_CUDA,
                GOLDEN_A_GM_SEAMS, GOLDEN_A_REPACK_HPP, GOLDEN_A_REPACK_HIP,
            )),
            ("M02_missing_dlfcn_or_dlsym", "R1_DLFCN_DLSYM", lambda: (
                GOLDEN_A_SEAMS_CUDA.replace("#include <dlfcn.h>", ""),
                GOLDEN_A_GM_SEAMS, GOLDEN_A_REPACK_HPP, GOLDEN_A_REPACK_HIP,
            )),
            ("M03_missing_hachi_or_rows_gate", "R1_Q4ATTN_GATES", lambda: (
                GOLDEN_A_SEAMS_CUDA.replace("(n == 1 || n == 2)", "(n >= 1 && n <= 8)"),
                GOLDEN_A_GM_SEAMS, GOLDEN_A_REPACK_HPP, GOLDEN_A_REPACK_HIP,
            )),
            ("M04_fused_called_after_lin_mixed", "R1_CALL_BEFORE_LIN_MIXED", lambda: (
                GOLDEN_A_SEAMS_CUDA.replace(
                    "bool hot_prepared = false;",
                    "bool hot_prepared = false; (void)e->lin_mixed(nullptr, nullptr, 4, n);",
                ),
                GOLDEN_A_GM_SEAMS, GOLDEN_A_REPACK_HPP, GOLDEN_A_REPACK_HIP,
            )),
            ("M05_fallback_double_prepare_hottail", "R1_FALLBACK_HOT_TAIL_SAFE", lambda: (
                GOLDEN_A_SEAMS_CUDA.replace(
                    "if (!hot_prepared && !e->recording_) {",
                    "if (!e->recording_) {",
                ),
                GOLDEN_A_GM_SEAMS, GOLDEN_A_REPACK_HPP, GOLDEN_A_REPACK_HIP,
            )),
            ("M06_premature_hot_ahead_before_fused", "R1_FALLBACK_HOT_TAIL_SAFE", lambda: (
                GOLDEN_A_SEAMS_CUDA.replace(
                    "if (hot_k && hot_v && !e->recording_) {",
                    "if (hot_k && hot_v && e->recording_) q4_hot_tail_set_state(e, e->bound(), kHotTailHotAhead);\n"
                    "if (hot_k && hot_v && !e->recording_) {",
                ),
                GOLDEN_A_GM_SEAMS, GOLDEN_A_REPACK_HPP, GOLDEN_A_REPACK_HIP,
            )),
            ("M07_env_default_on", "R1_GM_ENV_DEFAULT_OFF", lambda: (
                GOLDEN_A_SEAMS_CUDA,
                GOLDEN_A_GM_SEAMS.replace("return v && v[0] == '1';", "return !(v && v[0] == '0');"),
                GOLDEN_A_REPACK_HPP, GOLDEN_A_REPACK_HIP,
            )),
            ("M08_missing_visibility_default", "R1_GM_EXPORT_SIGNATURE", lambda: (
                GOLDEN_A_SEAMS_CUDA,
                GOLDEN_A_GM_SEAMS.replace('__attribute__((visibility("default"))) ', ""),
                GOLDEN_A_REPACK_HPP, GOLDEN_A_REPACK_HIP,
            )),
            ("M09_skip_u3_or_tp2_check", "R1_GM_ENTRY_CHECKS", lambda: (
                GOLDEN_A_SEAMS_CUDA,
                GOLDEN_A_GM_SEAMS.replace("if (gm::tp2_lookup_dense(p)) return false;", ""),
                GOLDEN_A_REPACK_HPP, GOLDEN_A_REPACK_HIP,
            )),
            ("M10_hardcode_wq_u4_only", "R1_GM_PER_MATRIX_U4U8_LOOKUP", lambda: (
                GOLDEN_A_SEAMS_CUDA,
                GOLDEN_A_GM_SEAMS.replace(
                    "if (!fill_mat(wq_p, wq_scale, 2048, 8192, desc.wq)) return false;",
                    "if (!gm::imma_lookup_u4_dense(wq_p)) return false;",
                ),
                GOLDEN_A_REPACK_HPP, GOLDEN_A_REPACK_HIP,
            )),
            ("M11_missing_hpp_desc", "R1_HPP_DECL", lambda: (
                GOLDEN_A_SEAMS_CUDA, GOLDEN_A_GM_SEAMS,
                GOLDEN_A_REPACK_HPP.replace("struct ImmaQsaMixedPrepDesc", "struct OtherDesc"),
                GOLDEN_A_REPACK_HIP,
            )),
            ("M12_missing_musa_build_guard", "R2_MUSA_BUILD_GUARD", lambda: (
                GOLDEN_A_SEAMS_CUDA, GOLDEN_A_GM_SEAMS, GOLDEN_A_REPACK_HPP,
                GOLDEN_A_REPACK_HIP.replace("#if defined(__MUSA_BUILD__)", "#if 1"),
            )),
            ("M13_grid_21_gate_stuffed_into_q", "R2_GRID_87_86", lambda: (
                GOLDEN_A_SEAMS_CUDA, GOLDEN_A_GM_SEAMS, GOLDEN_A_REPACK_HPP,
                GOLDEN_A_REPACK_HIP.replace("has_idx ? 87u : 86u", "has_idx ? 21u : 20u"),
            )),
            ("M14_wrong_qg_non_interleaved_map", "R2_U8_FIRST_ROLES", lambda: (
                GOLDEN_A_SEAMS_CUDA, GOLDEN_A_GM_SEAMS, GOLDEN_A_REPACK_HPP,
                GOLDEN_A_REPACK_HIP.replace("const int b64_g = h * 8 + 4 + s4;", "const int b64_g = 64 + g;"),
            )),
            ("M15_smem_exceeds_2540_bytes", "R3_STATIC_SMEM_LE_2540", lambda: (
                GOLDEN_A_SEAMS_CUDA, GOLDEN_A_GM_SEAMS, GOLDEN_A_REPACK_HPP,
                GOLDEN_A_REPACK_HIP.replace("__shared__ float sw[8];", "__shared__ float sw[8];\n    __shared__ float extra[512];"),
            )),
            ("M16_local_stack_array_lmem_leak", "R3_ZERO_LMEM_STACK_ARRAYS", lambda: (
                GOLDEN_A_SEAMS_CUDA, GOLDEN_A_GM_SEAMS, GOLDEN_A_REPACK_HPP,
                GOLDEN_A_REPACK_HIP.replace("float raw0 = 0.0f, raw1 = 0.0f;", "float raw_arr[4]; float raw0 = raw_arr[0], raw1 = 0.0f;"),
            )),
            ("M17_atomic_or_in_nonfinite", "R3_ZERO_ATOMIC", lambda: (
                GOLDEN_A_SEAMS_CUDA, GOLDEN_A_GM_SEAMS, GOLDEN_A_REPACK_HPP,
                GOLDEN_A_REPACK_HIP.replace("if ((tid & 31) == 0) s_bad[sub] = bm;", "atomicOr(&s_bad[sub], bm);"),
            )),
            ("M18_divergent_syncthreads_in_tid_lt_128", "R3_NO_DIVERGENT_SYNCTHREADS", lambda: (
                GOLDEN_A_SEAMS_CUDA, GOLDEN_A_GM_SEAMS, GOLDEN_A_REPACK_HPP,
                GOLDEN_A_REPACK_HIP.replace(
                    "if (tid < 128) { sm.saw.sv[lane] = float(b64_v + group + bm); }",
                    "if (tid < 128) { sm.saw.sv[lane] = float(b64_v + group + bm); __syncthreads(); }",
                ),
            )),
            ("M19_r2_union_clobber_loop", "R3_R2_SMEM_UNION_LIVE_SAFETY", lambda: (
                GOLDEN_A_SEAMS_CUDA, GOLDEN_A_GM_SEAMS, GOLDEN_A_REPACK_HPP,
                GOLDEN_A_REPACK_HIP.replace(
                    "raw0 = sm.f256[0][tid] * scale;\n        if constexpr (R == 2) { raw1 = sm.f256[1][tid] * scale; }\n        __syncthreads();\n        const unsigned bm = __ballot_sync(0xffffffffu, !isfinite(raw0));\n        if ((tid & 31) == 0) s_bad[sub] = bm;\n        __syncthreads();\n        float xw = raw0 * static_cast<float>(kSign1[lane]);\n        sm.saw.sv[tid] = xw;",
                    "for (int r = 0; r < R; ++r) { float xw = sm.f256[r][tid] * scale * static_cast<float>(kSign1[lane]); sm.saw.sv[tid] = xw; }\n        const unsigned bm = __ballot_sync(0xffffffffu, false);",
                ),
            )),
            ("M20_q_rmsnorm_uses_rsqrtf", "R3_MATH_EXACTNESS_GUARDS", lambda: (
                GOLDEN_A_SEAMS_CUDA, GOLDEN_A_GM_SEAMS, GOLDEN_A_REPACK_HPP,
                GOLDEN_A_REPACK_HIP.replace("1.0f / sqrtf(sw[0]", "rsqrtf(sw[0]"),
            )),
            ("M21_corrupted_wht_sign1_table", "R3_WHT_SIGN_TABLE_EXACT", lambda: (
                GOLDEN_B_SEAMS_CUDA, GOLDEN_B_GM_SEAMS, GOLDEN_A_REPACK_HPP,
                GOLDEN_B_REPACK_HIP.replace("kQsaSign1[128] = {\n-1,", "kQsaSign1[128] = {\n1,"),
            )),
        ]

        self.assertEqual(len(mutants), 21)
        for name, expected_prefix, build in mutants:
            with self.subTest(mutant=name, expected=expected_prefix):
                sc, gm, hp, hip = build()
                errs = run_all(sc, gm, hp, hip)
                self.assertTrue(
                    any(e.startswith(expected_prefix) for e in errs),
                    f"Mutant {name} escaped expected rule `{expected_prefix}`! Actual errs={errs}",
                )


class TestWaveM6cLiveRepoAudit(unittest.TestCase):
    """Module E: Live Repository Contract Audit across all 4 Wave M6-C files."""

    def test_live_r1_cross_module_abi(self) -> None:
        errs = audit_r1_cross_module_abi(
            SEAMS_CUDA_CPP.read_text(encoding="utf-8"),
            GM_SEAMS_CPP.read_text(encoding="utf-8"),
            REPACK_HPP.read_text(encoding="utf-8"),
        )
        self.assertEqual(errs, [], "Live Repo R1 violations:\n  - " + "\n  - ".join(errs))

    def test_live_r2_topology_and_mapping(self) -> None:
        errs = audit_r2_topology_and_mapping(REPACK_HIP.read_text(encoding="utf-8"))
        self.assertEqual(errs, [], "Live Repo R2 violations:\n  - " + "\n  - ".join(errs))

    def test_live_r3_smem_lmem_atomic_barriers(self) -> None:
        errs = audit_r3_smem_lmem_atomic_barriers(REPACK_HIP.read_text(encoding="utf-8"))
        self.assertEqual(errs, [], "Live Repo R3 violations:\n  - " + "\n  - ".join(errs))


if __name__ == "__main__":
    unittest.main()
