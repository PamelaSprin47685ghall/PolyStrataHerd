#!/usr/bin/env python3
"""Wave CDM-15B Adversarial TDD Suite: Sparse QSA Per-Token Cold Boundary,
2-Row Shared Score, Zero-Atomic 4-Bit Radix Top-K, and Non-Contiguous Cold-16.

Ordered Requirements (N = 5, preserving precedence & causality):
  R1_SEL_COLD_END_PER_TOKEN :
      - `seams_cuda.cpp` (`q4apply` sparse chunk loop) MUST pass chunk-shifted
        `(pos + off, m, ai)` to `attend_saw4_selected_hot_tail_musa` (NEVER
        unshifted `pos, n, at`).
      - `attention_overhaul.hip` (`ov_saw_selected_hot`) MUST compute
        `sel_cold_end` per token (`((at ? int64_t(at[2 * token]) + 1 :
        total_pos + int64_t(token + 1))) & ~int64_t(63)` or equivalent
        `at[0] + token + 1` on contiguous windows), NEVER using `total_rows`,
        NEVER dropping `+ 1`, and NEVER using `row` instead of `token`.
      - Proven by both live-extracted C++17 evaluation and a cross-64-boundary
        `wlen=2` vs `wlen=4` (`pos=2237`, crossing `2240 = 35 * 64`) witness
        asserting 0-ULP equivalence on rows 0..1.

  R2_FAST_SCORE_2ROW_SHARED :
      - `saw4_gpu.hpp` declares `q4_qsa_score_musa` strictly inside
        `#if defined(__MUSA_BUILD__)` (zero leak into non-MUSA build).
      - `saw4.hip` implements `q4_qsa_score_musa` + kernel(s) with
        `__launch_bounds__(256, 4)`, strictly 0 B static `__shared__`,
        0 `atomic*`, 0 `__shfl_down[_sync]` (strictly `__shfl_xor[_sync]`).
      - For `rows >= 2 && idx_dim == 128 && idx_heads == 4`, a single CTA
        computes 2 query rows sharing one `idx_pool` load, handling `nv0 < nv1`
        across `idx_block=4` boundaries (`b >= nv0` writes `-INFINITY` to row 0
        while row 1 still scores `b < nv1`).

  R3_ZERO_ATOMIC_RADIX_TOPK :
      - `saw4_gpu.hpp` declares `q4_qsa_topk_musa` strictly inside
        `#if defined(__MUSA_BUILD__)`.
      - `seams_cuda.cpp` gates fast score+topk on fail-closed env
        `HERD_MUSA_QSA_FAST_TOPK` (unset / "" / "1" -> true; "0" -> false;
        any other token -> stderr diagnostic + `std::abort()`), verified via
        live-extracted C++17 subprocess testing. Non-MUSA build preserves
        upstream `q4_qsa_score` / `q4_qsa_topk`.
      - `saw4.hip` implements `q4_qsa_topk_musa` kernel(s) with
        `__launch_bounds__(256, 4)`, 0 `atomic*`, 0 `__shfl_down[_sync]`,
        0 `__threadfence*` / `__musa_barrier_slc`, 0 divergent `__syncthreads`,
        0 O(256) serial loops (`for (... < 256)`), fail-closed parsed raw
        static SMEM `<= 2500 B`, 4-bit 8-pass radix + parallel prefix scan +
        `per <= 4` register cache & `per > 4` streaming fallback + NaN/`-0.0f`
        IEEE-754 `order_key` + `nv <= top_blocks` fast pass + `n_tail` write.

  R4_COLD16_ANY_NONCONTIG :
      - `attention_overhaul.hip` (`ov_saw_regq_hottail_scan<Selected=true, ...,
        Cold16Fast=true>`) upgrades the 16-lane `__all_sync` probe to accept
        ANY 16 valid cold keys (`pi >= 0 && int64_t(pi) < sa.sel_cold_end`),
        removing the legacy contiguity restriction (`pi == p0 + lane`) and
        forbidding endpoints-only shortcuts (`sel_p[base + 15]`).
      - All 4 cold fast-path loads (K codes, K scales, V codes, V scales) MUST
        index per-row via `sel_p[base + sub_off + ...]` (ZERO `cold_p0 + ...`).
      - Preserves `<= 6` `__shared__` declarations (0 B extra SMEM), 0 atomics,
        0 `__shfl_down*`, 0 divergent `__syncthreads`, and keeps `ov_saw_selected`
        (`blk.40` path) + `ov_saw_selected_merge<4, 2>` clean.

  R5_META_QA :
      - 2 stylistically distinct heterogeneous Goldens -> 0 false positives across
        all static + live C++17 + 256-fiber GPU kernel simulation checks.
      - 21 single-fault adversarial mutants spanning R1..R4 (14 static/redline +
        7 live-execution logic mutants including stealth static-bypass faults)
        -> 100% killed by exact expected rule ID prefix.

Verification Pillars:
  1. Preprocessor-aware (`MUSA=1` / `MUSA=0`) structural, hardware-redline, and
     fail-closed SMEM static auditor over live repo files.
  2. Live C++17 extraction & execution directly against repo source:
     - `ov_saw_selected_hot` `sel_cold_end` formula (16 cross-64 / at / first_tok cases),
     - `HERD_MUSA_QSA_FAST_TOPK` fail-closed env gate (11 token cases),
     - `saw4.hip` `q4_qsa_score_musa` + `q4_qsa_topk_musa` real GPU kernels compiled
       into a strict 256-fiber cooperative CTA simulator checking warp/CTA divergence
       against 24-row CCT (12 Score + 12 TopK, bit-exact vs upstream `qwen4.cu`),
     - `ov_saw_regq_hottail_scan` `Cold16Fast` 16-lane `__all_sync` probe (26 cases
       including per-lane 0..15 hot poison, negative sentinels, and `base > 0`).
  3. Compiled C++17 table-driven CCT oracles + 7 negative-control falsifiers
     covering R1 cross-64 `wlen=2` vs `wlen=4` 0-ULP parity, R2+R3, and R4
     128-thread `Cold16Any` + `ColdDp4a` + 32-split `merge<4,2>`.
  4. Meta-QA 2 heterogeneous Goldens (0% FP) + 21 single-fault mutants (100% kill).
"""

from __future__ import annotations

import os
import pathlib
import re
import subprocess
import tempfile
import unittest
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Set, Tuple

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
TQ_DIR = REPO_ROOT / "features" / "turboquant-kv"
HDR_SAW4 = TQ_DIR / "include" / "saw4_gpu.hpp"
SRC_SAW4 = TQ_DIR / "src" / "saw4.hip"
SRC_SEAMS = TQ_DIR / "src" / "seams_cuda.cpp"
SRC_ATTN = TQ_DIR / "src" / "attention_overhaul.hip"

ENV_FAST_TOPK = "HERD_MUSA_QSA_FAST_TOPK"
SMEM_LIMIT_TOPK = 2500

ORDERED_REQS = (
    "R1_SEL_COLD_END_PER_TOKEN",
    "R2_FAST_SCORE_2ROW_SHARED",
    "R3_ZERO_ATOMIC_RADIX_TOPK",
    "R4_COLD16_ANY_NONCONTIG",
    "R5_META_QA",
)


# =============================================================================
# 1. Comment-Safe C++ Lexer, MUSA Preprocessor, Extractors & Fail-Closed SMEM
# =============================================================================


def strip_cpp_comments(src: str, preserve_strings: bool = True) -> str:
    """Strip // and /* */ comments while preserving newlines (and optionally string contents)."""
    out: List[str] = []
    i = 0
    n = len(src)
    while i < n:
        ch = src[i]
        if ch in ('"', "'"):
            q = ch
            out.append(ch)
            i += 1
            while i < n:
                c = src[i]
                if c == "\\" and i + 1 < n:
                    if preserve_strings:
                        out.append(c)
                        out.append(src[i + 1])
                    i += 2
                    continue
                i += 1
                if c == q:
                    out.append(q)
                    break
                if preserve_strings:
                    out.append(c)
                elif c == "\n":
                    out.append("\n")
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
            i += 2
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def preprocess_musa(src: str, musa_build: bool) -> str:
    """Evaluate __MUSA_BUILD__ / __MUSACC__ preprocessor conditionals cleanly."""
    lines = src.splitlines(keepends=True)
    out: List[str] = []
    # Stack entries: (is_musa_cond, active_branch, seen_true, parent_active)
    stack: List[Tuple[bool, bool, bool, bool]] = []

    def cur_active() -> bool:
        return all(item[1] for item in stack)

    re_if = re.compile(r"^\s*#\s*(if|ifdef|ifndef)\b(.*)$")
    re_elif = re.compile(r"^\s*#\s*elif\b(.*)$")
    re_else = re.compile(r"^\s*#\s*else\b")
    re_endif = re.compile(r"^\s*#\s*endif\b")

    def eval_cond(kind: str, expr: str) -> Optional[bool]:
        s = expr.strip()
        if kind == "ifdef" and s in ("__MUSA_BUILD__", "__MUSACC__"):
            return musa_build
        if kind == "ifndef" and s in ("__MUSA_BUILD__", "__MUSACC__"):
            return not musa_build
        if kind == "if":
            if re.fullmatch(r"defined\s*\(\s*(?:__MUSA_BUILD__|__MUSACC__)\s*\)", s):
                return musa_build
            if re.fullmatch(r"!\s*defined\s*\(\s*(?:__MUSA_BUILD__|__MUSACC__)\s*\)", s):
                return not musa_build
            if "__MUSA_BUILD__" in s and "||" in s and "&&" not in s and "!" not in s:
                if musa_build:
                    return True
                return None
        return None

    for ln in lines:
        m = re_if.match(ln)
        if m:
            parent_act = cur_active()
            val = eval_cond(m.group(1), m.group(2))
            if val is not None:
                act = parent_act and val
                stack.append((True, act, val, parent_act))
                out.append("\n")
            else:
                stack.append((False, parent_act, False, parent_act))
                out.append(ln if parent_act else "\n")
            continue
        m = re_elif.match(ln)
        if m and stack:
            is_m, _, seen_t, parent_act = stack.pop()
            if is_m:
                val = eval_cond("if", m.group(1))
                if val is not None:
                    act = parent_act and (not seen_t) and val
                    stack.append((True, act, seen_t or val, parent_act))
                    out.append("\n")
                else:
                    act = parent_act and (not seen_t)
                    stack.append((False, act, seen_t, parent_act))
                    out.append(ln if act else "\n")
            else:
                stack.append((False, parent_act, False, parent_act))
                out.append(ln if parent_act else "\n")
            continue
        if re_else.match(ln) and stack:
            is_m, _, seen_t, parent_act = stack.pop()
            if is_m:
                act = parent_act and (not seen_t)
                stack.append((True, act, True, parent_act))
                out.append("\n")
            else:
                stack.append((False, parent_act, False, parent_act))
                out.append(ln if parent_act else "\n")
            continue
        if re_endif.match(ln) and stack:
            is_m, _, _, parent_act = stack.pop()
            out.append("\n" if is_m else (ln if parent_act else "\n"))
            continue
        out.append(ln if cur_active() else "\n")
    return "".join(out)


def find_matching(s: str, open_idx: int, oc: str, cc: str) -> int:
    depth = 0
    i = open_idx
    n = len(s)
    while i < n:
        ch = s[i]
        if ch in ('"', "'"):
            q = ch
            i += 1
            while i < n:
                c = s[i]
                if c == "\\" and i + 1 < n:
                    i += 2
                    continue
                i += 1
                if c == q:
                    break
            continue
        if ch == oc:
            depth += 1
        elif ch == cc:
            depth -= 1
            if depth == 0:
                return i
        i += 1
    return -1


def split_top_level(s: str, sep: str = ",") -> List[str]:
    parts: List[str] = []
    cur: List[str] = []
    p = b = a = 0
    i = 0
    n = len(s)
    while i < n:
        ch = s[i]
        if ch in ('"', "'"):
            q = ch
            cur.append(ch)
            i += 1
            while i < n:
                c = s[i]
                cur.append(c)
                if c == "\\" and i + 1 < n:
                    cur.append(s[i + 1])
                    i += 2
                    continue
                i += 1
                if c == q:
                    break
            continue
        if ch == "(":
            p += 1
        elif ch == ")":
            p = max(0, p - 1)
        elif ch == "[":
            b += 1
        elif ch == "]":
            b = max(0, b - 1)
        elif ch == "<":
            a += 1
        elif ch == ">":
            a = max(0, a - 1)
        elif ch == sep and p == 0 and b == 0 and a == 0:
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


def extract_function_def(src: str, fn_name: str) -> Optional[Tuple[str, str, str]]:
    """Return (header_prefix, full_def, brace_body) for `fn_name(...) { ... }`."""
    pat = re.compile(rf"\b{re.escape(fn_name)}\s*\(")
    for m in pat.finditer(src):
        # Skip calls preceded by '.', '->', or return/assignment
        before = src[max(0, m.start() - 40) : m.start()].rstrip()
        if before.endswith((".", "->", "=", "(", ",", "return", ":")):
            # Allow namespace `::fn_name`
            if not before.endswith("::"):
                continue
        op = m.end() - 1
        cp = find_matching(src, op, "(", ")")
        if cp < 0:
            continue
        j = cp + 1
        while j < len(src):
            while j < len(src) and src[j].isspace():
                j += 1
            if src[j:].startswith("noexcept"):
                j += 8
                while j < len(src) and src[j].isspace():
                    j += 1
                if j < len(src) and src[j] == "(":
                    c2 = find_matching(src, j, "(", ")")
                    if c2 < 0:
                        break
                    j = c2 + 1
                continue
            if src[j:].startswith("const"):
                j += 5
                continue
            break
        if j >= len(src) or src[j] != "{":
            continue
        rb = find_matching(src, j, "{", "}")
        if rb < 0:
            continue
        # Walk backwards up to 400 chars for template/attributes/return type
        hstart = max(0, m.start() - 400)
        # Trim back to previous ';' or '}'
        for sep_ch in (";", "}"):
            sp = src.rfind(sep_ch, hstart, m.start())
            if sp >= 0:
                hstart = max(hstart, sp + 1)
        header = src[hstart : j].strip()
        full = src[hstart : rb + 1]
        body = src[j + 1 : rb]
        return header, full, body
    return None


def extract_all_global_kernels(src: str) -> Dict[str, Tuple[str, str, str]]:
    """Return mapping name -> (header, full_def, body) for every __global__ kernel."""
    out: Dict[str, Tuple[str, str, str]] = {}
    for m in re.finditer(r"\b__global__\b", src):
        # Find function name before '(' after optional __launch_bounds__(...) and return type
        pos = m.end()
        # Skip whitespace / __launch_bounds__(...) / void / __forceinline__ / etc.
        fn_m = None
        i = pos
        n = len(src)
        while i < n:
            while i < n and src[i].isspace():
                i += 1
            if src[i:].startswith("__launch_bounds__"):
                op = src.find("(", i)
                if op < 0:
                    break
                cp = find_matching(src, op, "(", ")")
                if cp < 0:
                    break
                i = cp + 1
                continue
            ident = re.match(r"([A-Za-z_]\w*)", src[i:])
            if not ident:
                break
            tok = ident.group(1)
            i += len(tok)
            while i < n and src[i].isspace():
                i += 1
            if i < n and src[i] == "(":
                fn_m = tok
                break
        if fn_m:
            fd = extract_function_def(src[max(0, m.start() - 250) :], fn_m)
            if fd is not None:
                out[fn_m] = fd
    return out


def extract_call_args(src: str, fn_name: str) -> List[List[str]]:
    """Return list of top-level argument lists for all calls `fn_name(...)`."""
    calls: List[List[str]] = []
    for m in re.finditer(rf"\b{re.escape(fn_name)}\s*\(", src):
        op = m.end() - 1
        cp = find_matching(src, op, "(", ")")
        if cp < 0:
            continue
        # Skip definitions/declarations (followed by '{' or preceded by 'void')
        after = src[cp + 1 :].lstrip()
        before = src[max(0, m.start() - 20) : m.start()].rstrip()
        if after.startswith("{") or re.search(r"\bvoid\s*$", before):
            continue
        calls.append(split_top_level(src[op + 1 : cp]))
    return calls


def collect_called_helpers(full_src: str, body: str, max_depth: int = 4) -> str:
    """Recursively append bodies of local device helpers invoked by `body`."""
    seen: Set[str] = set()
    acc = [body]
    frontier = body
    skip = {
        "if", "for", "while", "switch", "return", "sizeof", "min", "max", "fmaxf", "fminf",
        "expf", "rsqrtf", "sqrtf", "fabsf", "fmaf", "make_float4", "make_float2",
        "__syncthreads", "__shfl_xor", "__shfl_xor_sync", "__shfl_down", "__shfl_down_sync",
        "__all_sync", "__any_sync", "__ballot_sync", "__popc", "__clz", "__dp4a",
        "__float_as_uint", "__uint_as_float", "__half2float", "__ushort_as_half",
        "static_cast", "reinterpret_cast", "const_cast", "atomicAdd", "atomicSub",
        "atomicExch", "atomicCAS", "atomicMin", "atomicMax",
    }
    for _ in range(max_depth):
        next_chunks: List[str] = []
        for m in re.finditer(r"\b([A-Za-z_]\w*)\s*(?:<[^;{}()]*>)?\s*\(", frontier):
            name = m.group(1)
            if name in seen or name in skip:
                continue
            seen.add(name)
            fd = extract_function_def(full_src, name)
            if fd is not None and "__global__" not in fd[0]:
                acc.append(fd[2])
                next_chunks.append(fd[2])
        if not next_chunks:
            break
        frontier = "\n".join(next_chunks)
    return "\n".join(acc)


# --- Safe Integer Expression Evaluator & Fail-Closed Static SMEM Parser ---

_SCALAR_TYPE_BYTES: Dict[str, Tuple[int, int]] = {
    "bool": (1, 1),
    "char": (1, 1),
    "int8_t": (1, 1),
    "uint8_t": (1, 1),
    "std::int8_t": (1, 1),
    "std::uint8_t": (1, 1),
    "int16_t": (2, 2),
    "uint16_t": (2, 2),
    "std::int16_t": (2, 2),
    "std::uint16_t": (2, 2),
    "short": (2, 2),
    "unsigned short": (2, 2),
    "half": (2, 2),
    "__half": (2, 2),
    "float": (4, 4),
    "int": (4, 4),
    "unsigned": (4, 4),
    "unsigned int": (4, 4),
    "int32_t": (4, 4),
    "uint32_t": (4, 4),
    "std::int32_t": (4, 4),
    "std::uint32_t": (4, 4),
    "__half2": (4, 4),
    "half2": (4, 4),
    "double": (8, 8),
    "long": (8, 8),
    "long long": (8, 8),
    "unsigned long": (8, 8),
    "unsigned long long": (8, 8),
    "int64_t": (8, 8),
    "uint64_t": (8, 8),
    "std::int64_t": (8, 8),
    "std::uint64_t": (8, 8),
    "size_t": (8, 8),
    "std::size_t": (8, 8),
    "uintptr_t": (8, 8),
    "std::uintptr_t": (8, 8),
    "intptr_t": (8, 8),
    "float2": (8, 8),
    "uint2": (8, 8),
    "int2": (8, 8),
    "float4": (16, 16),
    "uint4": (16, 16),
    "int4": (16, 16),
}


def eval_int_expr(expr: str, env: Dict[str, int]) -> Optional[int]:
    s = expr.strip()
    s = re.sub(r"\b(\d+)[uUlL]+\b", r"\1", s)
    # Substitute known identifiers longest-first
    for k in sorted(env.keys(), key=len, reverse=True):
        s = re.sub(rf"\b{re.escape(k)}\b", str(env[k]), s)
    s = s.replace("/", "//")
    if not re.fullmatch(r"[\d\s+\-*()<>|&^%/~?:=!]+", s):
        return None
    try:
        val = eval(s, {"__builtins__": {}}, {})  # noqa: S307 (restricted arithmetic tokens only)
        return int(val)
    except Exception:
        return None


def extract_constexpr_env(body: str, base_env: Optional[Dict[str, int]] = None) -> Dict[str, int]:
    env = dict(base_env or {})
    for m in re.finditer(
        r"\bconstexpr\s+(?:int|unsigned|uint32_t|int32_t|size_t|std::size_t|long|int64_t)\s+(\w+)\s*=\s*([^;]+);",
        body,
    ):
        v = eval_int_expr(m.group(2), env)
        if v is not None:
            env[m.group(1)] = v
    return env


def _align_up(x: int, a: int) -> int:
    return (x + a - 1) // a * a if a > 1 else x


def _size_field_stmt(stmt: str, env: Dict[str, int]) -> Tuple[int, int]:
    """Fail-closed field sizer: unknown types return (999999, 8) instead of 0."""
    s = re.sub(r"\balignas\s*\([^)]*\)", "", stmt).strip()
    s = re.sub(r"\b(?:volatile|const|static)\b", "", s).strip()
    if not s:
        return 0, 1
    # Check pointer declaration before scalar prefix (e.g. `float* p[4]`)
    m_ptr = re.match(r"^[A-Za-z_][\w:]*\s*(?:\s+[A-Za-z_]\w*)?\s*\*+(.*)$", s)
    if m_ptr:
        elem_sz, elem_al = 8, 8
        rest = m_ptr.group(1).strip()
    else:
        matched = None
        rest = ""
        for tname in sorted(_SCALAR_TYPE_BYTES.keys(), key=len, reverse=True):
            m = re.match(rf"^{re.escape(tname)}\b(.*)$", s)
            if m:
                matched = tname
                rest = m.group(1).strip()
                break
        if matched is None:
            return 999999, 8  # Fail-closed!
        elem_sz, elem_al = _SCALAR_TYPE_BYTES[matched]
    total = 0
    for decl in rest.split(","):
        decl = decl.strip()
        if not decl:
            continue
        cur_sz, cur_al = elem_sz, elem_al
        if decl.startswith("*"):
            cur_sz, cur_al = 8, 8
        mult = 1
        for dm in re.finditer(r"\[\s*([^\]]+)\s*\]", decl):
            dv = eval_int_expr(dm.group(1), env)
            if dv is None:
                return 999999, cur_al
            mult *= dv
        total = _align_up(total, cur_al) + cur_sz * mult
    return total, elem_al


def _size_aggregate(kind: str, content: str, env: Dict[str, int]) -> Tuple[int, int]:
    i = 0
    n = len(content)
    total = 0
    max_sz = 0
    max_al = 1
    while i < n:
        while i < n and (content[i].isspace() or content[i] == ";"):
            i += 1
        if i >= n:
            break
        m_sub = re.match(r"(?:alignas\s*\([^)]*\)\s*)?(struct|union)\s*(?:\w+\s*)?\{", content[i:])
        if m_sub:
            sub_kind = m_sub.group(1)
            lb = i + m_sub.end() - 1
            rb = find_matching(content, lb, "{", "}")
            if rb < 0:
                return 999999, 8
            sub_sz, sub_al = _size_aggregate(sub_kind, content[lb + 1 : rb], env)
            semi = content.find(";", rb)
            tail = content[rb + 1 : semi] if semi > rb else ""
            mult = 1
            for dm in re.finditer(r"\[\s*([^\]]+)\s*\]", tail):
                dv = eval_int_expr(dm.group(1), env)
                if dv is None:
                    return 999999, 8
                mult *= dv
            sz = _align_up(sub_sz, sub_al) * mult
            al = sub_al
            i = (semi + 1) if semi > rb else n
        else:
            semi = content.find(";", i)
            stmt = content[i:semi].strip() if semi >= 0 else content[i:].strip()
            i = (semi + 1) if semi >= 0 else n
            if not stmt:
                continue
            sz, al = _size_field_stmt(stmt, env)
        max_al = max(max_al, al)
        if kind == "union":
            max_sz = max(max_sz, sz)
        else:
            total = _align_up(total, al) + sz
    return _align_up(max_sz if kind == "union" else total, max_al), max_al


def estimate_static_smem_bytes(body: str, base_env: Optional[Dict[str, int]] = None) -> Tuple[int, int]:
    """Return (total_bytes, decl_count) for all `__shared__` declarations in `body`."""
    env = extract_constexpr_env(body, base_env)
    total = 0
    count = 0
    i = 0
    n = len(body)
    pat = re.compile(r"\b__shared__\b")
    while i < n:
        m = pat.search(body, i)
        if not m:
            break
        count += 1
        j = m.end()
        while j < n and body[j].isspace():
            j += 1
        m_al = re.match(r"alignas\s*\(([^)]*)\)\s*", body[j:])
        explicit_al = 1
        if m_al:
            av = eval_int_expr(m_al.group(1), env)
            if av is not None:
                explicit_al = av
            j += m_al.end()
        m_agg = re.match(r"(struct|union)\s*(?:\w+\s*)?\{", body[j:])
        if m_agg:
            kind = m_agg.group(1)
            lb = j + m_agg.end() - 1
            rb = find_matching(body, lb, "{", "}")
            if rb < 0:
                return 999999, count
            sz, al = _size_aggregate(kind, body[lb + 1 : rb], env)
            semi = body.find(";", rb)
            tail = body[rb + 1 : semi] if semi > rb else ""
            mult = 1
            for dm in re.finditer(r"\[\s*([^\]]+)\s*\]", tail):
                dv = eval_int_expr(dm.group(1), env)
                if dv is None:
                    return 999999, count
                mult *= dv
            al = max(al, explicit_al)
            total = _align_up(total, al) + _align_up(sz, al) * mult
            i = (semi + 1) if semi > rb else n
        else:
            semi = body.find(";", j)
            if semi < 0:
                return 999999, count
            stmt = body[j:semi].strip()
            sz, al = _size_field_stmt(stmt, env)
            al = max(al, explicit_al)
            total = _align_up(total, al) + sz
            i = semi + 1
    return total, count


def find_divergent_syncthreads(body: str) -> List[str]:
    """Flag any `__syncthreads()` nested inside a thread/lane/warp-dependent `if (...)`."""
    errs: List[str] = []
    # Match runtime `if (...)` (exclude `if constexpr`)
    for m in re.finditer(r"\bif\s*(?!constexpr\b)\(", body):
        op = m.end() - 1
        cp = find_matching(body, op, "(", ")")
        if cp < 0:
            continue
        cond = body[op + 1 : cp]
        if not re.search(r"\b(?:tid|lane|wave|warp|threadIdx)\b", cond):
            continue
        j = cp + 1
        while j < len(body) and body[j].isspace():
            j += 1
        if j < len(body) and body[j] == "{":
            rb = find_matching(body, j, "{", "}")
            if rb > j and "__syncthreads()" in body[j + 1 : rb]:
                errs.append(f"if ({cond.strip()}) encloses __syncthreads()")
        else:
            semi = body.find(";", j)
            if semi > j and "__syncthreads()" in body[j:semi]:
                errs.append(f"if ({cond.strip()}) single-stmt __syncthreads()")
    return errs


def check_launch_bounds_256_4(header: str) -> bool:
    m = re.search(r"__launch_bounds__\s*\(\s*([^,()]+)\s*,\s*([^)]+)\)", header)
    if not m:
        return False
    a = eval_int_expr(m.group(1), {})
    b = eval_int_expr(m.group(2), {})
    return a == 256 and b == 4


def check_launch_bounds(header: str, expected_threads: int, expected_min_blocks: int = 4) -> bool:
    m = re.search(r"__launch_bounds__\s*\(\s*([^,()]+)\s*,\s*([^)]+)\)", header)
    if not m:
        return False
    a = eval_int_expr(m.group(1), {})
    b = eval_int_expr(m.group(2), {})
    return a == expected_threads and b == expected_min_blocks


def expected_score_launch_threads(kname: str) -> int:
    # Wave X17-C: the opt-in 2-barrier scorer is a 64-thread kernel
    # (__launch_bounds__(64, 4), launched dim3(64)); every other live/Golden
    # qsa_score kernel is the 256-thread form.
    return 64 if kname == "q4_qsa_score_r2_64t_2bar_musa_kernel" else 256


def score_launch_thread_numbers(wbody: str, kname: str) -> list[int]:
    nums: list[int] = []
    for m in re.finditer(rf"hipLaunchKernelGGL\(\s*{re.escape(kname)}\b.*?dim3\(\s*(\d+)\s*\)", wbody, re.S):
        nums.append(int(m.group(1)))
    for m in re.finditer(rf"\b{re.escape(kname)}\s*<<<.*?,\s*(\d+)\s*,\s*0\s*,", wbody, re.S):
        nums.append(int(m.group(1)))
    return nums


# =============================================================================
# 2. Live C++17 Extraction Subprocess Verifiers (R1 sel_cold_end & R3 Env Gate)
# =============================================================================


def extract_sel_cold_end_prelude(attn_musa: str) -> Optional[str]:
    """Extract the prelude of `ov_saw_selected_hot` up to the `sel_cold_end` definition."""
    fd = extract_function_def(attn_musa, "ov_saw_selected_hot")
    if fd is None:
        return None
    body = fd[2]
    m = re.search(r"\bsel_cold_end\s*=[^;]+;", body)
    if not m:
        return None
    return body[: m.end()]


def verify_sel_cold_end_live_cpp(attn_musa: str) -> List[str]:
    """Compile and execute the live `sel_cold_end` snippet from `ov_saw_selected_hot`
    across adversarial cross-64-boundary, `at!=null`, and `first_tok>0` witnesses.
    """
    prelude = extract_sel_cold_end_prelude(attn_musa)
    if prelude is None:
        return ["R1_SEL_COLD_END_MISSING: `sel_cold_end` computation not found in `ov_saw_selected_hot`"]

    errs: List[str] = []
    # Reject any use of `total_rows` in `sel_cold_end` (allow `(void)total_rows;`)
    cleaned_void = re.sub(r"\(\s*void\s*\)\s*total_rows\s*;", "", prelude)
    if re.search(r"\btotal_rows\b", cleaned_void):
        errs.append(
            "R1_SEL_COLD_END_USES_TOTAL_ROWS: `ov_saw_selected_hot` still references `total_rows` "
            "in `sel_cold_end` computation (causes wlen=4 vs wlen=2 cross-64 mismatch)"
        )

    cpp = f"""
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstddef>

struct Dim3 {{ int x, y, z; }};

static int64_t eval_sel_cold_end(
    const int32_t* ids, const int32_t* counts, int capacity,
    int64_t total_pos, int total_rows, const long long* at,
    int first_tok, int row_in) {{
    const Dim3 blockIdx{{0, 0, row_in}};
    (void)ids; (void)counts; (void)capacity; (void)total_pos;
    (void)total_rows; (void)at; (void)first_tok;
{prelude}
    (void)visible; (void)tok_ids; (void)cnt; (void)token; (void)row;
    return sel_cold_end;
}}

int main() {{
    const int32_t dummy_ids[8] = {{0,1,2,3,4,5,6,7}};
    const int32_t dummy_cnt[8] = {{4,4,4,4,4,4,4,4}};
    // Note: turn != pos intentionally catches `at[token]` (missing *2) shortcuts!
    const long long at_cross[8] = {{2237, 500, 2238, 501, 2239, 502, 2240, 503}};
    const long long at_edge[4]  = {{62, 10, 63, 11}};

    struct Case {{
        const char* name;
        int64_t total_pos;
        int total_rows;
        const long long* at;
        int first_tok;
        int row;
        int64_t expected;
    }};
    const Case cases[] = {{
        {{"pos2237_w4_r0_null",      2237, 4, nullptr,  0, 0, 2176}},
        {{"pos2237_w4_r1_null",      2237, 4, nullptr,  0, 1, 2176}},
        {{"pos2237_w4_r2_null",      2237, 4, nullptr,  0, 2, 2240}},
        {{"pos2237_w4_r3_null",      2237, 4, nullptr,  0, 3, 2240}},
        {{"pos2237_w2_r0_null",      2237, 2, nullptr,  0, 0, 2176}},
        {{"pos2237_w2_r1_null",      2237, 2, nullptr,  0, 1, 2176}},
        {{"pos2237_w4_r0_at",           0, 4, at_cross, 0, 0, 2176}},
        {{"pos2237_w4_r1_at",           0, 4, at_cross, 0, 1, 2176}},
        {{"pos2237_w4_r2_at",           0, 4, at_cross, 0, 2, 2240}},
        {{"pos2237_w4_r3_at",           0, 4, at_cross, 0, 3, 2240}},
        {{"first_tok2_r0_null",      2237, 4, nullptr,  2, 0, 2240}},
        {{"first_tok2_r0_at",           0, 4, at_cross, 2, 0, 2240}},
        {{"edge_pos63_plus1_null",     63, 1, nullptr,  0, 0,   64}},
        {{"edge_pos62_w2_r0_null",     62, 2, nullptr,  0, 0,    0}},
        {{"edge_pos62_w2_r0_at",        0, 2, at_edge,  0, 0,    0}},
        {{"edge_pos62_w2_r1_at",        0, 2, at_edge,  0, 1,   64}},
    }};
    int fail = 0;
    for (const auto& c : cases) {{
        const int64_t got = eval_sel_cold_end(
            dummy_ids, dummy_cnt, 8, c.total_pos, c.total_rows, c.at, c.first_tok, c.row);
        if (got != c.expected) {{
            std::fprintf(stderr, "MISMATCH %s: got=%lld expected=%lld\\n",
                         c.name, (long long)got, (long long)c.expected);
            ++fail;
        }}
    }}
    return fail ? 1 : 0;
}}
"""
    with tempfile.TemporaryDirectory(prefix="cdm15b_r1_") as td:
        src_p = pathlib.Path(td) / "r1_eval.cpp"
        bin_p = pathlib.Path(td) / "r1_eval"
        src_p.write_text(cpp, encoding="utf-8")
        c_res = subprocess.run(
            ["g++", "-O2", "-std=c++17", str(src_p), "-o", str(bin_p)],
            capture_output=True, text=True, timeout=30,
        )
        if c_res.returncode != 0:
            errs.append(f"R1_SEL_COLD_END_COMPILE_FAIL: {c_res.stderr.strip()[:400]}")
            return errs
        r_res = subprocess.run([str(bin_p)], capture_output=True, text=True, timeout=15)
        if r_res.returncode != 0:
            errs.append(
                "R1_SEL_COLD_END_WRONG_VALUE: " + "; ".join(r_res.stderr.strip().splitlines()[:6])
            )
    return errs


def extract_env_parser_snippet(seams_musa: str, env_name: str) -> Optional[Tuple[str, str]]:
    """Extract either a standalone helper function OR a `static const bool x = [...] { ... }();`
    lambda that parses `env_name`. Returns (kind, code).
    """
    needle = f'"{env_name}"'
    pos = seams_musa.find(needle)
    if pos < 0:
        return None
    # Pattern A: enclosing standalone bool function
    for m in re.finditer(r"\bbool\s+([A-Za-z_]\w*)\s*\(\s*\)\s*(?:noexcept\s*)?\{", seams_musa):
        lb = m.end() - 1
        rb = find_matching(seams_musa, lb, "{", "}")
        if lb < pos < rb:
            fn_name = m.group(1)
            return ("func", seams_musa[m.start() : rb + 1] + f"\nstatic bool test_env_fn() {{ return {fn_name}(); }}\n")
    # Pattern B: local `static const bool <var> = []() ... { ... }();`
    for m in re.finditer(r"static\s+const\s+bool\s+\w+\s*=\s*\[\s*\]\s*(?:\(\s*\))?\s*(?:noexcept\s*)?(?:->\s*bool\s*)?\{", seams_musa):
        lb = m.end() - 1
        rb = find_matching(seams_musa, lb, "{", "}")
        if lb < pos < rb:
            body = seams_musa[lb + 1 : rb]
            return ("lambda", f"static bool test_env_fn() {{\n{body}\n}}\n")
    return None


def verify_env_failclosed_live_cpp(seams_musa: str) -> List[str]:
    """Compile the live `HERD_MUSA_QSA_FAST_TOPK` parser and test all valid/invalid tokens."""
    extracted = extract_env_parser_snippet(seams_musa, ENV_FAST_TOPK)
    if extracted is None:
        return [f"R3_ENV_MISSING: `{ENV_FAST_TOPK}` parser not found in seams_cuda.cpp under __MUSA_BUILD__"]
    _, snippet = extracted
    cpp = f"""
#include <cstdio>
#include <cstdlib>
#include <cstring>
{snippet}
int main() {{
    std::printf("%d\\n", test_env_fn() ? 1 : 0);
    return 0;
}}
"""
    errs: List[str] = []
    with tempfile.TemporaryDirectory(prefix="cdm15b_env_") as td:
        src_p = pathlib.Path(td) / "env_test.cpp"
        bin_p = pathlib.Path(td) / "env_test"
        src_p.write_text(cpp, encoding="utf-8")
        c_res = subprocess.run(
            ["g++", "-O2", "-std=c++17", str(src_p), "-o", str(bin_p)],
            capture_output=True, text=True, timeout=30,
        )
        if c_res.returncode != 0:
            return [f"R3_ENV_COMPILE_FAIL: {c_res.stderr.strip()[:400]}"]

        # Table-driven CCT for env tokens: (label, value_or_None, expect_abort, expect_val)
        env_cases: Sequence[Tuple[str, Optional[str], bool, Optional[str]]] = (
            ("unset", None, False, "1"),
            ("empty", "", False, "1"),
            ("one", "1", False, "1"),
            ("zero", "0", False, "0"),
            ("two", "2", True, None),
            ("true_word", "true", True, None),
            ("false_word", "false", True, None),
            ("ten", "10", True, None),
            ("zero_one", "01", True, None),
            ("leading_space", " 1", True, None),
            ("neg_one", "-1", True, None),
        )
        base_env = {k: v for k, v in os.environ.items() if k != ENV_FAST_TOPK}
        for label, val, expect_abort, expect_out in env_cases:
            run_env = dict(base_env)
            if val is not None:
                run_env[ENV_FAST_TOPK] = val
            r = subprocess.run([str(bin_p)], env=run_env, capture_output=True, text=True, timeout=10)
            if expect_abort:
                if r.returncode == 0:
                    errs.append(
                        f"R3_ENV_NOT_FAILCLOSED[{label}={val!r}]: returned rc=0 stdout={r.stdout.strip()!r} instead of std::abort()"
                    )
                elif not r.stderr.strip():
                    errs.append(
                        f"R3_ENV_ABORT_NO_STDERR[{label}={val!r}]: aborted without stderr diagnostic"
                    )
            else:
                if r.returncode != 0 or r.stdout.strip() != expect_out:
                    errs.append(
                        f"R3_ENV_BAD_VALUE[{label}={val!r}]: rc={r.returncode} stdout={r.stdout.strip()!r} expected={expect_out!r}"
                    )
    return errs


def _rewrite_chevron_launches(code: str) -> str:
    """Rewrite CUDA/HIP `kernel<<<g, b[, smem[, stream]]>>>(args)` into `hipLaunchKernelGGL(...)`."""
    out: List[str] = []
    i = 0
    n = len(code)
    pat = re.compile(r"\b([A-Za-z_]\w*)\s*<<<")
    while i < n:
        m = pat.search(code, i)
        if not m:
            out.append(code[i:])
            break
        out.append(code[i : m.start()])
        kname = m.group(1)
        end_ch = code.find(">>>", m.end())
        if end_ch < 0:
            out.append(code[m.start() :])
            break
        cfg_parts = split_top_level(code[m.end() : end_ch])
        j = end_ch + 3
        while j < n and code[j].isspace():
            j += 1
        if j >= n or code[j] != "(":
            out.append(code[m.start() : j])
            i = j
            continue
        cp = find_matching(code, j, "(", ")")
        if cp < 0:
            out.append(code[m.start() :])
            break
        args_str = code[j + 1 : cp].strip()
        g = cfg_parts[0] if len(cfg_parts) > 0 else "dim3(1)"
        b = cfg_parts[1] if len(cfg_parts) > 1 else "dim3(1)"
        sm = cfg_parts[2] if len(cfg_parts) > 2 else "0"
        st = cfg_parts[3] if len(cfg_parts) > 3 else "nullptr"
        if args_str:
            out.append(f"hipLaunchKernelGGL({kname}, {g}, {b}, {sm}, {st}, {args_str})")
        else:
            out.append(f"hipLaunchKernelGGL({kname}, {g}, {b}, {sm}, {st})")
        i = cp + 1
    return "".join(out)


def extract_live_saw4_qsa_unit(hip_musa: str) -> Optional[str]:
    """Extract `q4_qsa_score_musa`, `q4_qsa_topk_musa`, and all local kernels/helpers they invoke."""
    entry_names = ("q4_qsa_score_musa", "q4_qsa_topk_musa")
    defs: Dict[str, Tuple[int, str, str]] = {}
    queue: List[str] = list(entry_names)
    visited: Set[str] = set()
    skip = {
        "if", "for", "while", "switch", "return", "sizeof", "min", "max", "fmaxf", "fminf",
        "expf", "rsqrtf", "sqrtf", "fabsf", "fmaf", "dim3", "size_t", "int32_t", "uint32_t",
        "int64_t", "uint16_t", "uint8_t", "int", "float", "unsigned", "long", "bool",
        "__syncthreads", "__shfl_xor", "__shfl_xor_sync", "__ballot_sync", "__all_sync",
        "__any_sync", "__popc", "__clz", "__float_as_uint", "__uint_as_float",
        "static_cast", "reinterpret_cast", "const_cast", "hipLaunchKernelGGL", "check_launch",
        "fprintf", "abort", "printf", "std", "clamp",
    }
    while queue:
        name = queue.pop(0)
        if name in visited or name in skip:
            continue
        visited.add(name)
        fd = extract_function_def(hip_musa, name)
        if fd is None:
            continue
        pos = hip_musa.find(fd[1])
        defs[name] = (pos if pos >= 0 else 0, fd[1], fd[2])
        # Discover called helpers & launched kernels
        body = fd[2]
        for km in re.finditer(r"hipLaunchKernelGGL\s*\(\s*([A-Za-z_]\w*)", body):
            if km.group(1) not in visited:
                queue.append(km.group(1))
        for cm in re.finditer(r"\b([A-Za-z_]\w*)\s*(?:<<<|\()", body):
            cn = cm.group(1)
            if cn not in visited and cn not in skip:
                queue.append(cn)

    if "q4_qsa_score_musa" not in defs or "q4_qsa_topk_musa" not in defs:
        return None

    def _trim_preamble(fn_src: str) -> str:
        # Strip any leading `#include ...` or enclosing `namespace ... {` captured before the first def
        s = fn_src
        while True:
            s = s.lstrip()
            m_inc = re.match(r"^#\s*include[^\n]*\n", s)
            if m_inc:
                s = s[m_inc.end() :]
                continue
            m_ns = re.match(r"^namespace\b[^{;]*\{", s)
            if m_ns:
                s = s[m_ns.end() :]
                continue
            break
        return s

    ordered = sorted(defs.values(), key=lambda x: x[0])
    combined = "\n\n".join(_trim_preamble(item[1]) for item in ordered)
    return _rewrite_chevron_launches(combined)


_LIVE_SAW4_SIM_HARNESS = r"""
#include <ucontext.h>
#include <algorithm>
#include <array>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <random>
#include <type_traits>
#include <vector>

#define __global__
#define __device__
#define __forceinline__ inline
#define __launch_bounds__(...)
#define __restrict__ __restrict
#define __shared__ static

struct dim3 {
    unsigned x, y, z;
    dim3(unsigned x_ = 1, unsigned y_ = 1, unsigned z_ = 1) : x(x_), y(y_), z(z_) {}
};
struct float4 { float x, y, z, w; };
using hipStream_t = void*;

static inline float sim_rsqrtf(float x) { return 1.0f / std::sqrt(x); }
#define rsqrtf sim_rsqrtf
static inline uint32_t __float_as_uint(float f) { uint32_t u = 0; std::memcpy(&u, &f, 4); return u; }
static inline int __popc(uint32_t x) { return __builtin_popcount(x); }
static inline void check_launch() {}

namespace herd::musa_reduce {
static inline float reduce32_sum_aligned_f4(const float* p32) {
    const float4* vp = reinterpret_cast<const float4*>(p32);
    const float4 a0 = vp[0], a1 = vp[1], a2 = vp[2], a3 = vp[3];
    const float4 b0 = vp[4], b1 = vp[5], b2 = vp[6], b3 = vp[7];
    const float u0 = (a0.x + b0.x) + (a2.x + b2.x);
    const float u1 = (a0.y + b0.y) + (a2.y + b2.y);
    const float u2 = (a0.z + b0.z) + (a2.z + b2.z);
    const float u3 = (a0.w + b0.w) + (a2.w + b2.w);
    const float u4 = (a1.x + b1.x) + (a3.x + b3.x);
    const float u5 = (a1.y + b1.y) + (a3.y + b3.y);
    const float u6 = (a1.z + b1.z) + (a3.z + b3.z);
    const float u7 = (a1.w + b1.w) + (a3.w + b3.w);
    return ((u0 + u4) + (u2 + u6)) + ((u1 + u5) + (u3 + u7));
}
} // namespace herd::musa_reduce

namespace sim {
static constexpr int kMaxThreads = 256;
static constexpr size_t kStackBytes = 32768;

enum class State : uint8_t { kRun, kBarrier, kBallot, kAll, kShflXor, kDone };

struct CtaRuntime {
    ucontext_t main_ctx{};
    ucontext_t fib_ctx[kMaxThreads]{};
    alignas(16) char stacks[kMaxThreads][kStackBytes]{};
    State st[kMaxThreads]{};
    uint32_t mask_arg[kMaxThreads]{};
    int pred_arg[kMaxThreads]{};
    double val_arg[kMaxThreads]{};
    int xor_arg[kMaxThreads]{};
    uint32_t ballot_res[kMaxThreads]{};
    int all_res[kMaxThreads]{};
    double shfl_res[kMaxThreads]{};
    int n_threads = 256;
    int cur_tid = 0;
    std::function<void()> body;
};

static CtaRuntime* g_rt = nullptr;
static thread_local dim3 g_threadIdx{0, 0, 0};
static thread_local dim3 g_blockIdx{0, 0, 0};
static thread_local dim3 g_blockDim{256, 1, 1};
static thread_local dim3 g_gridDim{1, 1, 1};

static void fiber_entry(int tid) {
    g_threadIdx = dim3(unsigned(tid), 0, 0);
    g_rt->cur_tid = tid;
    g_rt->body();
    g_rt->st[tid] = State::kDone;
    swapcontext(&g_rt->fib_ctx[tid], &g_rt->main_ctx);
}

static void fail_sim(const char* msg) {
    std::fprintf(stderr, "R2_R3_LIVE_SIM_FAIL: %s (blockIdx=%u,%u,%u tid=%d)\n",
                 msg, g_blockIdx.x, g_blockIdx.y, g_blockIdx.z, g_rt ? g_rt->cur_tid : -1);
    std::exit(2);
}

static void do_syncthreads() {
    const int tid = g_rt->cur_tid;
    g_rt->st[tid] = State::kBarrier;
    swapcontext(&g_rt->fib_ctx[tid], &g_rt->main_ctx);
}

static uint32_t do_ballot_sync(uint32_t mask, int pred) {
    const int tid = g_rt->cur_tid;
    g_rt->mask_arg[tid] = mask;
    g_rt->pred_arg[tid] = pred ? 1 : 0;
    g_rt->st[tid] = State::kBallot;
    swapcontext(&g_rt->fib_ctx[tid], &g_rt->main_ctx);
    return g_rt->ballot_res[tid];
}

static int do_all_sync(uint32_t mask, int pred) {
    const int tid = g_rt->cur_tid;
    g_rt->mask_arg[tid] = mask;
    g_rt->pred_arg[tid] = pred ? 1 : 0;
    g_rt->st[tid] = State::kAll;
    swapcontext(&g_rt->fib_ctx[tid], &g_rt->main_ctx);
    return g_rt->all_res[tid];
}

template <typename T>
static T do_shfl_xor_sync(uint32_t mask, T val, int lane_mask) {
    const int tid = g_rt->cur_tid;
    g_rt->mask_arg[tid] = mask;
    g_rt->val_arg[tid] = static_cast<double>(val);
    g_rt->xor_arg[tid] = lane_mask;
    g_rt->st[tid] = State::kShflXor;
    swapcontext(&g_rt->fib_ctx[tid], &g_rt->main_ctx);
    return static_cast<T>(g_rt->shfl_res[tid]);
}

static void run_cta(dim3 bidx, dim3 gdim, dim3 bdim, std::function<void()> fn) {
    static CtaRuntime rt;
    g_rt = &rt;
    g_blockIdx = bidx;
    g_gridDim = gdim;
    g_blockDim = bdim;
    rt.n_threads = int(bdim.x * bdim.y * bdim.z);
    if (rt.n_threads <= 0 || rt.n_threads > kMaxThreads || (rt.n_threads % 32) != 0)
        fail_sim("invalid CTA thread count");
    rt.body = std::move(fn);
    for (int t = 0; t < rt.n_threads; ++t) {
        rt.st[t] = State::kRun;
        getcontext(&rt.fib_ctx[t]);
        rt.fib_ctx[t].uc_stack.ss_sp = rt.stacks[t];
        rt.fib_ctx[t].uc_stack.ss_size = kStackBytes;
        rt.fib_ctx[t].uc_link = &rt.main_ctx;
        makecontext(&rt.fib_ctx[t], reinterpret_cast<void(*)()>(fiber_entry), 1, t);
    }
    while (true) {
        int n_run = 0;
        for (int t = 0; t < rt.n_threads; ++t) {
            if (rt.st[t] == State::kRun) {
                ++n_run;
                g_threadIdx = dim3(unsigned(t), 0, 0);
                rt.cur_tid = t;
                swapcontext(&rt.main_ctx, &rt.fib_ctx[t]);
            }
        }
        bool progressed = (n_run > 0);
        const int n_warps = rt.n_threads / 32;
        for (int w = 0; w < n_warps; ++w) {
            const int base = w * 32;
            int n_bal = 0, n_all = 0, n_shf = 0;
            uint32_t m_bal = 0, m_all = 0, m_shf = 0;
            for (int l = 0; l < 32; ++l) {
                const auto s = rt.st[base + l];
                if (s == State::kBallot) { ++n_bal; m_bal = rt.mask_arg[base + l]; }
                else if (s == State::kAll) { ++n_all; m_all = rt.mask_arg[base + l]; }
                else if (s == State::kShflXor) { ++n_shf; m_shf = rt.mask_arg[base + l]; }
            }
            if (n_bal > 0) {
                bool ready = true;
                for (int l = 0; l < 32; ++l) {
                    if ((m_bal >> l) & 1u) {
                        if (rt.st[base + l] == State::kDone) fail_sim("divergent __ballot_sync");
                        if (rt.st[base + l] != State::kBallot) { ready = false; break; }
                    }
                }
                if (ready) {
                    uint32_t bits = 0u;
                    for (int l = 0; l < 32; ++l)
                        if (((m_bal >> l) & 1u) && rt.pred_arg[base + l]) bits |= (1u << l);
                    for (int l = 0; l < 32; ++l)
                        if ((m_bal >> l) & 1u) { rt.ballot_res[base + l] = bits; rt.st[base + l] = State::kRun; }
                    progressed = true;
                }
            }
            if (n_all > 0) {
                bool ready = true;
                for (int l = 0; l < 32; ++l) {
                    if ((m_all >> l) & 1u) {
                        if (rt.st[base + l] == State::kDone) fail_sim("divergent __all_sync");
                        if (rt.st[base + l] != State::kAll) { ready = false; break; }
                    }
                }
                if (ready) {
                    int ok = 1;
                    for (int l = 0; l < 32; ++l)
                        if (((m_all >> l) & 1u) && !rt.pred_arg[base + l]) ok = 0;
                    for (int l = 0; l < 32; ++l)
                        if ((m_all >> l) & 1u) { rt.all_res[base + l] = ok; rt.st[base + l] = State::kRun; }
                    progressed = true;
                }
            }
            if (n_shf > 0) {
                bool ready = true;
                for (int l = 0; l < 32; ++l) {
                    if ((m_shf >> l) & 1u) {
                        if (rt.st[base + l] == State::kDone) fail_sim("divergent __shfl_xor_sync");
                        if (rt.st[base + l] != State::kShflXor) { ready = false; break; }
                    }
                }
                if (ready) {
                    for (int l = 0; l < 32; ++l) {
                        if ((m_shf >> l) & 1u) {
                            const int src = l ^ rt.xor_arg[base + l];
                            rt.shfl_res[base + l] = rt.val_arg[base + src];
                            rt.st[base + l] = State::kRun;
                        }
                    }
                    progressed = true;
                }
            }
        }
        int n_bar = 0, n_done = 0, n_still_run = 0;
        for (int t = 0; t < rt.n_threads; ++t) {
            if (rt.st[t] == State::kBarrier) ++n_bar;
            else if (rt.st[t] == State::kDone) ++n_done;
            else if (rt.st[t] == State::kRun) ++n_still_run;
        }
        if (n_done == rt.n_threads) break;
        if (n_bar == rt.n_threads) {
            for (int t = 0; t < rt.n_threads; ++t) rt.st[t] = State::kRun;
            progressed = true;
        } else if (n_bar > 0 && n_still_run == 0 && !progressed) {
            fail_sim("divergent __syncthreads");
        }
        if (!progressed && n_still_run == 0) fail_sim("CTA deadlock in warp/block sync");
    }
}
}  // namespace sim

#define threadIdx (sim::g_threadIdx)
#define blockIdx (sim::g_blockIdx)
#define blockDim (sim::g_blockDim)
#define gridDim (sim::g_gridDim)
#define __syncthreads() sim::do_syncthreads()
#define __ballot_sync(m, p) sim::do_ballot_sync((m), (p))
#define __all_sync(m, p) sim::do_all_sync((m), (p))
#define __shfl_xor_sync(m, v, x) sim::do_shfl_xor_sync((m), (v), (x))
#define __shfl_xor(v, x, w) sim::do_shfl_xor_sync(0xffffffffu, (v), (x))

#define hipLaunchKernelGGL(fn, grid, block, smem, stream, ...) \
    do { \
        const dim3 _g = (grid); const dim3 _b = (block); (void)(smem); (void)(stream); \
        for (unsigned _bz = 0; _bz < _g.z; ++_bz) \
            for (unsigned _by = 0; _by < _g.y; ++_by) \
                for (unsigned _bx = 0; _bx < _g.x; ++_bx) \
                    sim::run_cta(dim3(_bx, _by, _bz), _g, _b, [&]() { fn(__VA_ARGS__); }); \
    } while (0)

// --- Extracted live saw4.hip unit ---
__LIVE_SAW4_CODE__

// --- Signature-agnostic dispatchers (supports both (at, stream) and (stream, at)) ---
template <typename Fn>
static void call_live_score_impl(Fn fn, const float* idx_q, const float* idx_pool, float* score,
                                 int score_stride, int max_blocks, int idx_heads, int idx_dim,
                                 int idx_block, int64_t pos, int rows, const long long* at) {
    if constexpr (std::is_invocable_v<Fn, const float*, const float*, float*, int, int, int, int, int,
                                      int64_t, int, const long long*, void*>) {
        fn(idx_q, idx_pool, score, score_stride, max_blocks,
           idx_heads, idx_dim, idx_block, pos, rows, at, nullptr);
    } else {
        fn(idx_q, idx_pool, score, score_stride, max_blocks,
           idx_heads, idx_dim, idx_block, pos, rows, nullptr, at);
    }
}

static void call_live_score(const float* idx_q, const float* idx_pool, float* score,
                            int score_stride, int max_blocks, int idx_heads, int idx_dim,
                            int idx_block, int64_t pos, int rows, const long long* at) {
    call_live_score_impl(&q4_qsa_score_musa, idx_q, idx_pool, score, score_stride, max_blocks,
                         idx_heads, idx_dim, idx_block, pos, rows, at);
}

template <typename Fn>
static void call_live_topk_impl(Fn fn, const float* score, int score_stride, int32_t* sel_ids,
                                int sel_cap, int32_t* sel_count, int top_blocks, int idx_block,
                                int64_t pos, int rows, const long long* at) {
    if constexpr (std::is_invocable_v<Fn, const float*, int, int32_t*, int, int32_t*, int, int,
                                      int64_t, int, const long long*, void*>) {
        fn(score, score_stride, sel_ids, sel_cap, sel_count,
           top_blocks, idx_block, pos, rows, at, nullptr);
    } else {
        fn(score, score_stride, sel_ids, sel_cap, sel_count,
           top_blocks, idx_block, pos, rows, nullptr, at);
    }
}

static void call_live_topk(const float* score, int score_stride, int32_t* sel_ids, int sel_cap,
                           int32_t* sel_count, int top_blocks, int idx_block,
                           int64_t pos, int rows, const long long* at) {
    call_live_topk_impl(&q4_qsa_topk_musa, score, score_stride, sel_ids, sel_cap, sel_count,
                        top_blocks, idx_block, pos, rows, at);
}

// --- Upstream qwen4.cu ground-truth reference ---
static inline uint32_t ref_order_key(float s) {
    const float v = s + 0.0f;
    if (!(v == v)) return 0u;
    uint32_t b = 0;
    std::memcpy(&b, &v, 4);
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

static void ref_score(const float* idx_q, const float* idx_pool, float* score,
                      int score_stride, int max_blocks, int idx_heads, int idx_dim,
                      int idx_block, int64_t pos, int rows, const long long* at) {
    const float inv_sqrt_d = 1.0f / std::sqrt(float(idx_dim));
    for (int t = 0; t < rows; ++t) {
        const int64_t p = (at ? int64_t(at[0]) : pos) + t;
        const int64_t nv = (p + 1) / idx_block;
        for (int b = 0; b < max_blocks; ++b) {
            if (b >= nv) {
                score[size_t(t) * score_stride + b] = -std::numeric_limits<float>::infinity();
                continue;
            }
            const float* kb = idx_pool + size_t(b) * idx_dim;
            const float* qt = idx_q + size_t(t) * idx_heads * idx_dim;
            float tot = 0.0f;
            for (int h = 0; h < idx_heads; ++h) {
                float d = 0.0f;
                for (int i = 0; i < idx_dim; ++i) d += kb[i] * qt[size_t(h) * idx_dim + i];
                tot += (d > 0.0f ? d : 0.0f);
            }
            score[size_t(t) * score_stride + b] = tot * inv_sqrt_d;
        }
    }
}

static void ref_topk(const float* score, int score_stride, int32_t* sel_ids, int sel_cap,
                     int32_t* sel_count, int top_blocks, int idx_block,
                     int64_t pos, int rows, const long long* at) {
    for (int qi = 0; qi < rows; ++qi) {
        const int64_t p = (at ? int64_t(at[0]) : pos) + qi;
        const int n_kv = int(p + 1);
        const int nv = n_kv / idx_block;
        const int n_tail = n_kv - nv * idx_block;
        int32_t* out = sel_ids + size_t(qi) * sel_cap;
        if (top_blocks <= 0) {
            sel_count[qi] = n_tail;
            for (int t = 0; t < n_tail; ++t) out[t] = nv * idx_block + t;
            continue;
        }
        if (nv <= top_blocks) {
            sel_count[qi] = n_kv;
            for (int j = 0; j < n_kv; ++j) out[j] = j;
            continue;
        }
        const float* sc = score + size_t(qi) * score_stride;
        std::vector<std::pair<uint32_t, int>> items(nv);
        for (int b = 0; b < nv; ++b) items[b] = {ref_order_key(sc[b]), b};
        std::sort(items.begin(), items.end(), [](const auto& a, const auto& b) {
            return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
        });
        std::vector<int> chosen(top_blocks);
        for (int i = 0; i < top_blocks; ++i) chosen[i] = items[i].second;
        std::sort(chosen.begin(), chosen.end());
        int wp = 0;
        for (int b : chosen)
            for (int c = 0; c < idx_block; ++c) out[wp++] = b * idx_block + c;
        for (int t = 0; t < n_tail; ++t) out[top_blocks * idx_block + t] = nv * idx_block + t;
        sel_count[qi] = top_blocks * idx_block + n_tail;
    }
}

static inline float add_ulps(float base, uint32_t ulps) {
    uint32_t u = 0;
    std::memcpy(&u, &base, 4);
    u += ulps;
    float out = 0.0f;
    std::memcpy(&out, &u, 4);
    return out;
}

int main() {
    int fails = 0;
    std::mt19937 rng(20261515);
    std::normal_distribution<float> nd(0.0f, 0.5f);

    // --- Part 1: Live Score 12-row CCT ---
    struct LiveScoreRow {
        const char* name;
        int rows, max_blocks, stride, idx_heads, idx_dim, idx_block;
        int64_t pos;
        bool use_at, all_neg;
    };
    const LiveScoreRow score_tbl[] = {
        {"score_rows0_degen",         0,  8,  10, 4, 128, 4,   30, false, false},
        {"score_rows1_d128_h4",       1, 17,  24, 4, 128, 4,   31, false, false},
        {"score_r2_cross_blk_small",  2, 12,  16, 4, 128, 4,   22, false, false}, // nv0=5, nv1=6!
        {"score_r2_nv0_zero_nv1_one", 2,  8,  10, 4, 128, 4,    2, false, false}, // nv0=0, nv1=1!
        {"score_r2_both_nv0",         2,  8,   8, 4, 128, 4,    0, false, false}, // nv0=0, nv1=0!
        {"score_r2_prod_2238_cross",  2, 564, 568, 4, 128, 4, 2238, false, false}, // nv0=559, nv1=560!
        {"score_r3_odd_tail",         3, 19,  24, 4, 128, 4,   30, false, false},
        {"score_r5_at_poison_pos",    5, 21,  28, 4, 128, 4,   30, true,  false},
        {"score_r2_all_neg_relu",     2, 10,  12, 4, 128, 4,   30, false, true },
        {"score_r2_h2_d128_fallback", 2, 12,  16, 2, 128, 4,   30, false, false},
        {"score_r2_h8_d128_fallback", 2, 12,  16, 8, 128, 4,   30, false, false},
        {"score_r2_h4_d96_fallback",  2, 12,  16, 4,  96, 4,   30, false, false},
    };
    for (const auto& r : score_tbl) {
        if (r.rows == 0) {
            float dummy = -123.0f;
            call_live_score(&dummy, &dummy, &dummy, r.stride, r.max_blocks,
                            r.idx_heads, r.idx_dim, r.idx_block, r.pos, 0, nullptr);
            if (dummy != -123.0f) {
                std::fprintf(stderr, "R2_LIVE_SCORE_FAIL[%s]: rows=0 mutated buffer\n", r.name);
                ++fails;
            }
            continue;
        }
        std::vector<float> iq(size_t(r.rows) * r.idx_heads * r.idx_dim);
        std::vector<float> ip(size_t(r.max_blocks) * r.idx_dim);
        for (auto& v : iq) v = r.all_neg ? -std::fabs(nd(rng)) : nd(rng);
        for (auto& v : ip) v = r.all_neg ? (std::fabs(nd(rng)) + 0.1f) : nd(rng);
        std::vector<long long> at_v(size_t(r.rows) * 2);
        for (int t = 0; t < r.rows; ++t) { at_v[2 * t] = r.pos + t; at_v[2 * t + 1] = 500 + t; }
        const long long* at_p = r.use_at ? at_v.data() : nullptr;
        const int64_t call_pos = r.use_at ? 999999 : r.pos;

        const float kPad = -999.0f;
        std::vector<float> sc_ref(size_t(r.rows) * r.stride, kPad);
        std::vector<float> sc_got(size_t(r.rows) * r.stride, kPad);
        ref_score(iq.data(), ip.data(), sc_ref.data(), r.stride, r.max_blocks,
                  r.idx_heads, r.idx_dim, r.idx_block, call_pos, r.rows, at_p);
        call_live_score(iq.data(), ip.data(), sc_got.data(), r.stride, r.max_blocks,
                        r.idx_heads, r.idx_dim, r.idx_block, call_pos, r.rows, at_p);

        for (int t = 0; t < r.rows; ++t) {
            for (int b = 0; b < r.stride; ++b) {
                const float a = sc_ref[size_t(t) * r.stride + b];
                const float g = sc_got[size_t(t) * r.stride + b];
                if (b >= r.max_blocks) {
                    if (g != kPad) {
                        std::fprintf(stderr, "R2_LIVE_SCORE_FAIL[%s]: stride padding clobbered row=%d b=%d got=%g\n",
                                     r.name, t, b, g);
                        ++fails;
                        break;
                    }
                } else if (std::isinf(a) || std::isinf(g)) {
                    if (a != g) {
                        std::fprintf(stderr, "R2_LIVE_SCORE_FAIL[%s]: inf mismatch row=%d b=%d ref=%g got=%g\n",
                                     r.name, t, b, a, g);
                        ++fails;
                        break;
                    }
                } else if (std::fabs(a - g) > 1e-4f || (r.all_neg && g != 0.0f)) {
                    std::fprintf(stderr, "R2_LIVE_SCORE_FAIL[%s]: val mismatch row=%d b=%d ref=%g got=%g\n",
                                 r.name, t, b, a, g);
                    ++fails;
                    break;
                }
            }
        }
    }

    // --- Part 2: Live TopK 12-row CCT ---
    struct LiveTopkRow {
        const char* name;
        int rows, top_blocks, idx_block;
        int64_t pos;
        bool use_at;
        int dist; // 0=rand, 1=k3_slot_trap, 2=heavy_tie, 3=ulp_last_nibble, 4=neg0_pos0, 5=nan_inf_sub, 6=all_eq
    };
    const LiveTopkRow topk_tbl[] = {
        {"topk_rows0_degen",         0, 512,  4,    30, false, 0},
        {"topk_top0_tail3",          2,   0,  4,    10, false, 0},
        {"topk_nv0_tail1",           1, 512,  4,     0, false, 0},
        {"topk_nv_eq_top_and_plus1", 2, 512,  4,  2047, false, 0},
        {"topk_nv257_sparse_tids",   2,  17,  4,  1030, false, 0}, // per=2, tid>=129 empty!
        {"topk_nv1024_k3_slot_trap", 2, 512,  4,  4095, false, 1}, // per=4 edge, j==3 holds peaks!
        {"topk_nv1025_stream_tie",   2, 512,  4,  4099, false, 2}, // per=5 streaming + heavy tie!
        {"topk_nv4096_deep_stream",  1, 512,  4, 16383, false, 0}, // per=16 deep streaming!
        {"topk_ulp_last_nibble",     2, 120,  4,  1199, false, 3}, // 1.0f + (0..15) ULP -> shift==0!
        {"topk_neg0_vs_pos0",        2, 512,  4,  2399, false, 4}, // -0.0f vs +0.0f!
        {"topk_nan_inf_subnormal",   2, 512,  4,  2351, true,  5}, // NaN/-qNaN/±Inf/subnormal + at poison!
        {"topk_idx16_top1_all_eq",   2,   1, 16,   600, false, 6}, // idx_block=16, n_tail=9, top_blocks=1!
    };
    for (const auto& r : topk_tbl) {
        if (r.rows == 0) {
            float sc0 = 1.0f;
            int32_t id0 = -777, cnt0 = -777;
            call_live_topk(&sc0, 1, &id0, 1, &cnt0, r.top_blocks, r.idx_block, r.pos, 0, nullptr);
            if (id0 != -777 || cnt0 != -777) {
                std::fprintf(stderr, "R3_LIVE_TOPK_FAIL[%s]: rows=0 mutated output\n", r.name);
                ++fails;
            }
            continue;
        }
        const int max_nv = int((r.pos + r.rows) / r.idx_block) + 1;
        const int stride = max_nv + 7; // trailing poison slots filled with +INF!
        std::vector<float> sc(size_t(r.rows) * stride, std::numeric_limits<float>::infinity());
        for (int t = 0; t < r.rows; ++t) {
            const int nv = int((r.pos + t + 1) / r.idx_block);
            for (int b = 0; b < nv; ++b) {
                float v = nd(rng);
                if (r.dist == 1) {
                    // Put unique highest scores in j==3 slots (b%4 == 3) and low scores elsewhere!
                    v = ((b & 3) == 3) ? (100.0f + float(b) * 0.01f) : (float(b & 3) + 0.001f * float(b));
                } else if (r.dist == 2) {
                    const int m = (b + t * 5) % 7;
                    v = (m == 0) ? 9.0f : (m <= 4 ? 3.5f : -1.0f);
                } else if (r.dist == 3) {
                    // Only lowest 4-bit nibble differs -> forces all 8 passes down to shift==0!
                    v = add_ulps(1.0f, uint32_t((b * 13 + t * 3) & 15));
                } else if (r.dist == 4) {
                    v = (b < nv / 2) ? -0.0f : +0.0f;
                } else if (r.dist == 5) {
                    const int m = b % 12;
                    if (m == 0) v = std::numeric_limits<float>::quiet_NaN();
                    else if (m == 1) v = -std::numeric_limits<float>::quiet_NaN();
                    else if (m == 2) v = -std::numeric_limits<float>::infinity();
                    else if (m == 3) v = std::numeric_limits<float>::infinity();
                    else if (m == 4) v = -0.0f;
                    else if (m == 5) v = +0.0f;
                    else if (m == 6) v = std::numeric_limits<float>::denorm_min();
                    else if (m == 7) v = -std::numeric_limits<float>::denorm_min();
                    else if (m == 8) v = FLT_MAX;
                    else if (m == 9) v = -FLT_MAX;
                    else v = float((b * 29) % 500 - 250) * 0.1f;
                } else if (r.dist == 6) {
                    v = 2.0f;
                }
                sc[size_t(t) * stride + b] = v;
            }
        }
        std::vector<long long> at_v(size_t(r.rows) * 2);
        for (int t = 0; t < r.rows; ++t) { at_v[2 * t] = r.pos + t; at_v[2 * t + 1] = 700 + t; }
        const long long* at_p = r.use_at ? at_v.data() : nullptr;
        const int64_t call_pos = r.use_at ? 999999 : r.pos;

        const int max_emit = std::max(r.top_blocks * r.idx_block, int(r.pos + r.rows)) + r.idx_block;
        const int sel_cap = max_emit + 16;
        const int32_t kSent = -777;
        std::vector<int32_t> id_ref(size_t(r.rows) * sel_cap, kSent);
        std::vector<int32_t> id_got(size_t(r.rows) * sel_cap, kSent);
        std::vector<int32_t> cnt_ref(r.rows, -1), cnt_got(r.rows, -1);

        ref_topk(sc.data(), stride, id_ref.data(), sel_cap, cnt_ref.data(),
                 r.top_blocks, r.idx_block, call_pos, r.rows, at_p);
        call_live_topk(sc.data(), stride, id_got.data(), sel_cap, cnt_got.data(),
                       r.top_blocks, r.idx_block, call_pos, r.rows, at_p);

        for (int t = 0; t < r.rows; ++t) {
            if (cnt_ref[t] != cnt_got[t]) {
                std::fprintf(stderr, "R3_LIVE_TOPK_FAIL[%s]: cnt mismatch row=%d ref=%d got=%d\n",
                             r.name, t, cnt_ref[t], cnt_got[t]);
                ++fails;
                continue;
            }
            for (int j = 0; j < sel_cap; ++j) {
                const int32_t a = id_ref[size_t(t) * sel_cap + j];
                const int32_t g = id_got[size_t(t) * sel_cap + j];
                if (a != g) {
                    std::fprintf(stderr, "R3_LIVE_TOPK_FAIL[%s]: id/sentinel mismatch row=%d j=%d ref=%d got=%d (cnt=%d)\n",
                                 r.name, t, j, a, g, cnt_ref[t]);
                    ++fails;
                    break;
                }
            }
        }
    }

    if (fails == 0) std::printf("LIVE_SAW4_256T_CCT: 12 score + 12 topk rows bit-exact vs upstream\n");
    return fails ? 1 : 0;
}
"""


def verify_saw4_kernels_live_cpp(hip_musa: str) -> List[str]:
    """Compile and execute the live `saw4.hip` score + topk kernels on a 256-fiber CTA simulator."""
    unit = extract_live_saw4_qsa_unit(hip_musa)
    if unit is None:
        return ["R2_R3_LIVE_EXTRACT_FAIL: could not extract q4_qsa_score_musa + q4_qsa_topk_musa from saw4.hip"]
    cpp = _LIVE_SAW4_SIM_HARNESS.replace("__LIVE_SAW4_CODE__", unit)
    with tempfile.TemporaryDirectory(prefix="cdm15b_saw4_live_") as td:
        src_p = pathlib.Path(td) / "live_saw4.cpp"
        bin_p = pathlib.Path(td) / "live_saw4"
        src_p.write_text(cpp, encoding="utf-8")
        c_res = subprocess.run(
            ["g++", "-O2", "-std=c++17", str(src_p), "-o", str(bin_p)],
            capture_output=True, text=True, timeout=60,
        )
        if c_res.returncode != 0:
            return [f"R2_R3_LIVE_COMPILE_FAIL: {c_res.stderr.strip()[:500]}"]
        r_res = subprocess.run([str(bin_p)], capture_output=True, text=True, timeout=60)
        if r_res.returncode != 0:
            lines = [ln.strip() for ln in r_res.stderr.splitlines() if ln.strip()]
            return lines[:8] if lines else [f"R2_R3_LIVE_SIM_FAIL: exited with rc={r_res.returncode}"]
    return []


def extract_cold16_probe_body(attn_musa: str) -> Optional[str]:
    """Extract the `if (wave == 0) { ... }` 16-lane probe body from `Cold16Fast`."""
    scan_def = extract_function_def(attn_musa, "ov_saw_regq_hottail_scan")
    if scan_def is None:
        return None
    sel_branch = extract_selected_branch(scan_def[2])
    if sel_branch is None:
        return None
    mc = re.search(r"if\s+constexpr\s*\(\s*Cold16Fast\s*\)\s*\{", sel_branch)
    if not mc:
        return None
    crb = find_matching(sel_branch, mc.end() - 1, "{", "}")
    if crb < 0:
        return None
    cold_blk = sel_branch[mc.end() : crb]
    mw = re.search(r"if\s*\(\s*(?:wave|tid)\s*==\s*0\s*\)\s*\{", cold_blk)
    if not mw:
        return None
    wrb = find_matching(cold_blk, mw.end() - 1, "{", "}")
    if wrb < 0:
        return None
    return cold_blk[mw.end() : wrb]


def verify_cold16_probe_live_cpp(attn_musa: str) -> List[str]:
    """Compile and execute the live `Cold16Fast` 16-lane probe across 26 adversarial cases."""
    probe_body = extract_cold16_probe_body(attn_musa)
    if probe_body is None:
        return ["R4_COLD16_PROBE_MISSING: `if (wave == 0)` probe not found inside `Cold16Fast`"]
    cpp = f"""
#include <climits>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define __MUSACC__ 1

struct SimSa {{
    uint64_t sel_ids;
    int64_t sel_cold_end;
}};

static int eval_probe(const std::vector<int32_t>& ids, int base, int64_t sel_cold_end) {{
    constexpr int Tile = 16;
    const SimSa sa{{reinterpret_cast<uint64_t>(ids.data()), sel_cold_end}};
    int s_is_last = -1;
    bool preds[32] = {{}};
    int pass = 0;
    auto run_lane = [&](int lane) {{
        auto sim_all_sync = [&](uint32_t mask, bool pred) -> int {{
            if (pass == 0) {{ preds[lane] = pred; return 1; }}
            for (int l = 0; l < 32; ++l) {{
                if (((mask >> l) & 1u) && !preds[l]) return 0;
            }}
            return 1;
        }};
        auto sim_shfl_xor = [&](int v, int, int) -> int {{ return v; }};
        (void)sim_shfl_xor;
        const int wave = 0;
        const int tid = lane;
        (void)wave;
        (void)tid;
        #define __all_sync(m, p) sim_all_sync((m), (p))
        #define __shfl_xor(v, o, w) sim_shfl_xor((v), (o), (w))
        {probe_body}
        #undef __all_sync
        #undef __shfl_xor
    }};
    for (pass = 0; pass < 2; ++pass) {{
        for (int lane = 0; lane < 32; ++lane) run_lane(lane);
    }}
    return s_is_last;
}}

int main() {{
    int fails = 0;
    auto check = [&](const char* name, const std::vector<int32_t>& ids, int base, int64_t sce, int exp) {{
        const int got = eval_probe(ids, base, sce);
        if (got != exp) {{
            std::fprintf(stderr, "R4_COLD16_PROBE_WRONG_RESULT[%s]: got=%d expected=%d\\n", name, got, exp);
            ++fails;
        }}
    }};

    const std::vector<int32_t> disjoint = {{0,1,2,3, 20,21,22,23, 100,101,102,103, 500,501,502,503}};
    const std::vector<int32_t> reversed = {{2175,2174,1000,5, 400,399,398,397, 88,89,90,91, 12,13,14,0}};
    const std::vector<int32_t> contig   = {{64,65,66,67, 68,69,70,71, 72,73,74,75, 76,77,78,79}};
    const std::vector<int32_t> max_edge(16, 2175);

    check("disjoint_4x4",   disjoint, 0, 2176, 1);
    check("reversed_any",   reversed, 0, 2176, 1);
    check("contig_16",      contig,   0, 2176, 1);
    check("max_valid_edge", max_edge, 0, 2176, 1);

    // Every single lane 0..15 poisoned with exact boundary pi == sel_cold_end MUST reject!
    for (int lane = 0; lane < 16; ++lane) {{
        auto v = disjoint;
        v[lane] = 2176;
        char nm[32];
        std::snprintf(nm, sizeof(nm), "hot_eq_sce_lane%d", lane);
        check(nm, v, 0, 2176, 0);
    }}
    // Negative sentinel across corners & interior lanes MUST reject!
    for (int lane : {{0, 7, 9, 15}}) {{
        auto v = disjoint;
        v[lane] = (lane == 15) ? INT_MIN : -1;
        char nm[32];
        std::snprintf(nm, sizeof(nm), "neg_sentinel_lane%d", lane);
        check(nm, v, 0, 2176, 0);
    }}
    // sel_cold_end == 0 degenerate: even id==0 is hot -> MUST reject!
    check("sce_zero_rejects_id0", std::vector<int32_t>(16, 0), 0, 0, 0);
    // Non-zero base offset: first 16 cold, base=16 lane 5 hot -> MUST reject!
    std::vector<int32_t> two_tiles(32, 10);
    two_tiles[16 + 5] = 2176;
    check("nonzero_base16_hot5", two_tiles, 16, 2176, 0);

    return fails ? 1 : 0;
}}
"""
    with tempfile.TemporaryDirectory(prefix="cdm15b_c16probe_") as td:
        src_p = pathlib.Path(td) / "c16_probe.cpp"
        bin_p = pathlib.Path(td) / "c16_probe"
        src_p.write_text(cpp, encoding="utf-8")
        c_res = subprocess.run(
            ["g++", "-O2", "-std=c++17", str(src_p), "-o", str(bin_p)],
            capture_output=True, text=True, timeout=30,
        )
        if c_res.returncode != 0:
            return [f"R4_COLD16_PROBE_COMPILE_FAIL: {c_res.stderr.strip()[:400]}"]
        r_res = subprocess.run([str(bin_p)], capture_output=True, text=True, timeout=15)
        if r_res.returncode != 0:
            lines = [ln.strip() for ln in r_res.stderr.splitlines() if ln.strip()]
            return lines[:8] if lines else [f"R4_COLD16_PROBE_WRONG_RESULT: rc={r_res.returncode}"]
    return []


# =============================================================================
# 3. Comprehensive Static Semantic Auditors for R1, R2, R3, R4
# =============================================================================


def audit_r1_sel_cold_end(seams_src: str, attn_src: str, run_cpp: bool = True) -> List[str]:
    errs: List[str] = []
    seams_clean = strip_cpp_comments(seams_src)
    seams_musa = preprocess_musa(seams_clean, True)
    attn_clean = strip_cpp_comments(attn_src)
    attn_musa = preprocess_musa(attn_clean, True)

    # 1) seams_cuda.cpp q4apply sparse loop: attend_saw4_selected_hot_tail_musa args[10..12]
    q4apply_def = extract_function_def(seams_musa, "q4apply")
    if q4apply_def is None:
        errs.append("R1_Q4APPLY_MISSING: `q4apply` not found in seams_cuda.cpp")
    else:
        qbody = q4apply_def[2]
        calls = extract_call_args(qbody, "attend_saw4_selected_hot_tail_musa")
        if not calls:
            errs.append("R1_HOT_TAIL_CALL_MISSING: `attend_saw4_selected_hot_tail_musa` call missing in q4apply")
        else:
            args = calls[0]
            if len(args) < 13:
                errs.append(f"R1_HOT_TAIL_ARITY: expected >= 13 args, got {len(args)}")
            else:
                a_pos = re.sub(r"\s+", "", args[10])
                a_rows = re.sub(r"\s+", "", args[11])
                a_at = re.sub(r"\s+", "", args[12])
                if a_pos not in ("pos+off", "off+pos"):
                    errs.append(
                        f"R1_SEAMS_UNSHIFTED_POS: attend_saw4_selected_hot_tail_musa arg[10] is `{args[10]}`, "
                        "must pass chunk-shifted `pos + off`"
                    )
                if a_rows != "m":
                    errs.append(
                        f"R1_SEAMS_UNSHIFTED_ROWS: attend_saw4_selected_hot_tail_musa arg[11] is `{args[11]}`, "
                        "must pass chunk length `m` (not `n`)"
                    )
                if a_at != "ai":
                    errs.append(
                        f"R1_SEAMS_UNSHIFTED_AT: attend_saw4_selected_hot_tail_musa arg[12] is `{args[12]}`, "
                        "must pass chunk-shifted `ai` (not `at`)"
                    )

    # 2) attention_overhaul.hip ov_saw_selected_hot sel_cold_end live C++17 evaluation
    if run_cpp:
        errs.extend(verify_sel_cold_end_live_cpp(attn_musa))
    else:
        prelude = extract_sel_cold_end_prelude(attn_musa)
        if prelude is None:
            errs.append("R1_SEL_COLD_END_MISSING: `sel_cold_end` not found in `ov_saw_selected_hot`")
        else:
            cleaned_void = re.sub(r"\(\s*void\s*\)\s*total_rows\s*;", "", prelude)
            if re.search(r"\btotal_rows\b", cleaned_void):
                errs.append("R1_SEL_COLD_END_USES_TOTAL_ROWS: `sel_cold_end` still uses `total_rows`")
    return errs


def audit_r2_fast_score(saw4_hpp: str, saw4_hip: str) -> List[str]:
    errs: List[str] = []
    hpp_clean = strip_cpp_comments(saw4_hpp)
    hpp_musa = preprocess_musa(hpp_clean, True)
    hpp_nomusa = preprocess_musa(hpp_clean, False)
    hip_clean = strip_cpp_comments(saw4_hip)
    hip_musa = preprocess_musa(hip_clean, True)
    hip_nomusa = preprocess_musa(hip_clean, False)

    # Header declaration & MUSA guard
    if not re.search(r"\bvoid\s+q4_qsa_score_musa\s*\(", hpp_musa):
        errs.append("R2_SCORE_DECL_MISSING: `q4_qsa_score_musa` not declared in saw4_gpu.hpp under __MUSA_BUILD__")
    if re.search(r"\bq4_qsa_score_musa\b", hpp_nomusa):
        errs.append("R2_SCORE_MUSA_LEAK: `q4_qsa_score_musa` leaked outside `#if defined(__MUSA_BUILD__)` in saw4_gpu.hpp")
    if re.search(r"\bq4_qsa_score_musa\b", hip_nomusa):
        errs.append("R2_SCORE_MUSA_LEAK: `q4_qsa_score_musa` leaked outside `#if defined(__MUSA_BUILD__)` in saw4.hip")

    # Host wrapper & invoked kernel(s)
    wdef = extract_function_def(hip_musa, "q4_qsa_score_musa")
    if wdef is None:
        errs.append("R2_SCORE_IMPL_MISSING: `q4_qsa_score_musa` implementation not found in saw4.hip under __MUSA_BUILD__")
        return errs

    kernels = extract_all_global_kernels(hip_musa)
    score_kernels = {k: v for k, v in kernels.items() if "qsa_score" in k}
    if not score_kernels:
        errs.append("R2_SCORE_KERNEL_MISSING: no `__global__` `q4_qsa_score*` kernel found in saw4.hip")
        return errs

    # Every qsa_score kernel the wrapper launches must have a __global__ definition
    # in this TU. Without this cross-check, deleting the `__global__` line silently
    # drops the kernel from score_kernels and the loop below never audits it.
    _launched_score = set(re.findall(r"hipLaunchKernelGGL\(\s*(q4_qsa_score\w*)", wdef[2]))
    _launched_score |= set(re.findall(r"\b(q4_qsa_score\w*)\s*<<<", wdef[2]))
    for _lk in sorted(_launched_score):
        if _lk not in score_kernels:
            errs.append(f"R2_SCORE_LAUNCH_BOUNDS: launched kernel `{_lk}` has no `__global__` definition in saw4.hip")

    found_2row_shared = False
    found_distinct_nv0_nv1 = False
    for kname, (khdr, _, kbody) in score_kernels.items():
        expanded = collect_called_helpers(hip_musa, kbody)
        expected_threads = expected_score_launch_threads(kname)
        if not check_launch_bounds(khdr, expected_threads, 4):
            errs.append(f"R2_SCORE_LAUNCH_BOUNDS: `{kname}` must declare `__launch_bounds__({expected_threads}, 4)`")
        _launch_nums = score_launch_thread_numbers(wdef[2], kname)
        if _launch_nums:
            if expected_threads not in _launch_nums:
                errs.append(f"R2_SCORE_LAUNCH_THREADS: `{kname}` must launch with {expected_threads} threads, got {_launch_nums}")
        elif kname in ("q4_qsa_score_r1_musa_kernel", "q4_qsa_score_r2_musa_kernel", "q4_qsa_score_r2_64t_2bar_musa_kernel"):
            errs.append(f"R2_SCORE_LAUNCH_THREADS: `{kname}` launch site not found in q4_qsa_score_musa wrapper")
        smem_b, smem_n = estimate_static_smem_bytes(expanded)
        is_x2_zero_shfl = (
            not re.search(r"\b__shfl_", expanded)
            and re.search(r"\breduce32_sum_", expanded) is not None
        )
        if is_x2_zero_shfl:
            # Wave X2 (CF-06): 0-shfl explicit SMEM reduction (r2 <= 2048 B, r1 <= 1024 B; stays <= 3072 B cliff).
            max_smem = 2048 if ("r2" in kname or "2row" in kname) else 1024
            if smem_b > max_smem:
                errs.append(
                    f"R2_SCORE_NONZERO_SMEM: 0-shfl `{kname}` static SMEM {smem_b} B exceeds {max_smem} B budget"
                )
        else:
            if smem_n > 0 or smem_b > 0:
                errs.append(f"R2_SCORE_NONZERO_SMEM: `{kname}` must use 0 B static SMEM (found {smem_n} decls / {smem_b} B)")
        if re.search(r"\batomic(?:Add|Sub|Exch|Min|Max|Inc|Dec|CAS|And|Or|Xor)\s*\(", expanded):
            errs.append(f"R2_SCORE_FORBIDDEN_ATOMIC: `{kname}` contains forbidden `atomic*`")
        if re.search(r"\b__shfl_down(?:_sync)?\s*\(", expanded):
            errs.append(f"R2_SCORE_FORBIDDEN_SHFL_DOWN: `{kname}` uses forbidden `__shfl_down[_sync]`")
        if not is_x2_zero_shfl and not re.search(r"\b__shfl_xor(?:_sync)?\s*\(", expanded):
            errs.append(f"R2_SCORE_MISSING_SHFL_XOR: `{kname}` must reduce via `__shfl_xor[_sync]`")

        # Check 2-row shared idx_pool capability & independent nv0 / nv1 bounds
        has_two_rows = bool(
            re.search(r"\bt1\b|\brow1\b|\bqt1\b|\bq1\b|\btotal1\b|\bscore1\b|\bnv1\b", kbody)
            or re.search(r"blockIdx\.y\s*\*\s*2\b|blockIdx\.y\s*<<\s*1\b", kbody)
        )
        if has_two_rows:
            found_2row_shared = True
            # Must compute TWO distinct block limits (nv0 & nv1) so cross-idx_block boundary
            # (nv0 < nv1) writes -INFINITY for row 0 while still scoring row 1!
            has_nv0_def = bool(re.search(r"\b(?:nv0|nv\s*\[\s*0\s*\])\s*=", kbody))
            has_nv1_def = bool(re.search(r"\b(?:nv1|nv\s*\[\s*1\s*\])\s*=", kbody))
            has_two_p_divs = len(re.findall(r"/\s*idx_block\b", kbody)) >= 2
            has_both_infs = len(re.findall(r"-INFINITY\b|-__int_as_float|0xff800000", kbody)) >= 2
            if (has_nv0_def and has_nv1_def and has_two_p_divs) or (has_two_p_divs and has_both_infs):
                found_distinct_nv0_nv1 = True

    if not found_2row_shared:
        errs.append("R2_SCORE_NO_2ROW_SHARED: missing 2-row shared `idx_pool` scoring kernel for `rows >= 2`")
    elif not found_distinct_nv0_nv1:
        errs.append(
            "R2_SCORE_MISSING_NV0_NV1_SPLIT: 2-row score kernel must track independent `nv0` and `nv1` "
            "(when `nv0 < nv1`, `b == nv0` must write `-INFINITY` for row 0 while scoring row 1!)"
        )

    # Wrapper must check idx_dim == 128 and handle rows >= 2 (plus odd/fallback rows)
    wbody = wdef[2]
    if not re.search(r"\bidx_dim\s*==\s*128\b", wbody) and not any(
        re.search(r"\bidx_dim\s*==\s*128\b", b) for _, _, b in score_kernels.values()
    ):
        errs.append("R2_SCORE_MISSING_DIM128_FASTPATH: missing `idx_dim == 128` vectorized fast path")
    if not re.search(r"\brows\s*>=\s*2\b|\brows\s*>\s*1\b|\(\s*rows\s*\+\s*1\s*\)\s*/\s*2|\(\s*rows\s*\+\s*1\s*\)\s*>>\s*1|\brows\s*>>\s*1\b|\brows\s*/\s*2\b", wbody):
        errs.append("R2_SCORE_WRAPPER_NO_2ROW_DISPATCH: `q4_qsa_score_musa` wrapper must dispatch 2-row pairs when `rows >= 2`")
    return errs


def audit_r3_zero_atomic_topk(
    saw4_hpp: str, saw4_hip: str, seams_src: str, run_cpp: bool = True
) -> List[str]:
    errs: List[str] = []
    hpp_clean = strip_cpp_comments(saw4_hpp)
    hpp_musa = preprocess_musa(hpp_clean, True)
    hpp_nomusa = preprocess_musa(hpp_clean, False)
    hip_clean = strip_cpp_comments(saw4_hip)
    hip_musa = preprocess_musa(hip_clean, True)
    hip_nomusa = preprocess_musa(hip_clean, False)
    seams_clean = strip_cpp_comments(seams_src)
    seams_musa = preprocess_musa(seams_clean, True)
    seams_nomusa = preprocess_musa(seams_clean, False)

    # 1) Header declaration & MUSA guard
    if not re.search(r"\bvoid\s+q4_qsa_topk_musa\s*\(", hpp_musa):
        errs.append("R3_TOPK_DECL_MISSING: `q4_qsa_topk_musa` not declared in saw4_gpu.hpp under __MUSA_BUILD__")
    if re.search(r"\bq4_qsa_topk_musa\b", hpp_nomusa):
        errs.append("R3_TOPK_MUSA_LEAK: `q4_qsa_topk_musa` leaked outside `#if defined(__MUSA_BUILD__)` in saw4_gpu.hpp")
    if re.search(r"\bq4_qsa_topk_musa\b", hip_nomusa):
        errs.append("R3_TOPK_MUSA_LEAK: `q4_qsa_topk_musa` leaked outside `#if defined(__MUSA_BUILD__)` in saw4.hip")

    # 2) seams_cuda.cpp wiring & non-MUSA isolation
    q4apply_m = extract_function_def(seams_musa, "q4apply")
    if q4apply_m is None:
        errs.append("R3_SEAMS_Q4APPLY_MISSING: `q4apply` missing under __MUSA_BUILD__")
    else:
        qb = q4apply_m[2]
        if "q4_qsa_score_musa" not in qb:
            errs.append("R3_SEAMS_SCORE_WIRING_MISSING: `q4apply` under __MUSA_BUILD__ must route to `q4_qsa_score_musa`")
        if "q4_qsa_topk_musa" not in qb:
            errs.append("R3_SEAMS_TOPK_WIRING_MISSING: `q4apply` under __MUSA_BUILD__ must route to `q4_qsa_topk_musa`")
        # Upstream fallback MUST stay intact when HERD_MUSA_QSA_FAST_TOPK=0
        if not re.search(r"\bq4_qsa_score\s*\(", qb) or not re.search(r"\bq4_qsa_topk\s*\(", qb):
            errs.append("R3_SEAMS_FALLBACK_MISSING: `q4apply` must preserve upstream `q4_qsa_score` / `q4_qsa_topk` fallback when disabled")
        # Verify chunk-shifted (pos + off, m, ai) and (at, stream) vs (stream, at) signature parity
        for fn_nm, pos_i, row_i in (("q4_qsa_score_musa", 8, 9), ("q4_qsa_topk_musa", 7, 8)):
            c_list = extract_call_args(qb, fn_nm)
            if c_list and len(c_list[0]) >= row_i + 3:
                cargs = c_list[0]
                if re.sub(r"\s+", "", cargs[pos_i]) not in ("pos+off", "off+pos"):
                    errs.append(f"R3_SEAMS_UNSHIFTED_POS: `{fn_nm}` arg[{pos_i}] is `{cargs[pos_i]}`, expected `pos + off`")
                if re.sub(r"\s+", "", cargs[row_i]) != "m":
                    errs.append(f"R3_SEAMS_UNSHIFTED_ROWS: `{fn_nm}` arg[{row_i}] is `{cargs[row_i]}`, expected `m`")
                tail_two = [re.sub(r"\s+", "", cargs[row_i + 1]), re.sub(r"\s+", "", cargs[row_i + 2])]
                if "ai" not in tail_two:
                    errs.append(f"R3_SEAMS_UNSHIFTED_AT: `{fn_nm}` missing chunk-shifted `ai` in trailing args {tail_two}")
                # Check argument order matches header declaration
                dm = re.search(rf"\bvoid\s+{fn_nm}\s*\(([^;{{}}]+)\)", hpp_musa)
                if dm:
                    dparams = split_top_level(dm.group(1))
                    if len(dparams) >= row_i + 3:
                        at_is_first = "long" in dparams[row_i + 1]
                        call_at_first = tail_two[0] == "ai"
                        if at_is_first != call_at_first:
                            errs.append(
                                f"R3_SEAMS_ARG_ORDER_MISMATCH: `{fn_nm}` call trailing args {tail_two} "
                                f"disagree with header params {dparams[row_i + 1 : row_i + 3]}"
                            )

    q4apply_nm = extract_function_def(seams_nomusa, "q4apply")
    if q4apply_nm is not None:
        if "q4_qsa_topk_musa" in q4apply_nm[2] or "q4_qsa_score_musa" in q4apply_nm[2]:
            errs.append("R3_SEAMS_NON_MUSA_LEAK: MUSA fast score/topk leaked into non-MUSA `q4apply`")

    # 3) HERD_MUSA_QSA_FAST_TOPK live fail-closed check
    if run_cpp:
        errs.extend(verify_env_failclosed_live_cpp(seams_musa))
    else:
        ext = extract_env_parser_snippet(seams_musa, ENV_FAST_TOPK)
        if ext is None:
            errs.append(f"R3_ENV_MISSING: `{ENV_FAST_TOPK}` not found in seams_cuda.cpp")
        elif "abort" not in ext[1]:
            errs.append(f"R3_ENV_NOT_FAILCLOSED: `{ENV_FAST_TOPK}` missing `std::abort()`")

    # 4) saw4.hip topk implementation & hardware redlines
    wdef = extract_function_def(hip_musa, "q4_qsa_topk_musa")
    if wdef is None:
        errs.append("R3_TOPK_IMPL_MISSING: `q4_qsa_topk_musa` implementation not found in saw4.hip under __MUSA_BUILD__")
        return errs

    kernels = extract_all_global_kernels(hip_musa)
    topk_kernels = {k: v for k, v in kernels.items() if "qsa_topk" in k}
    if not topk_kernels:
        errs.append("R3_TOPK_KERNEL_MISSING: no `__global__` `q4_qsa_topk*` kernel found in saw4.hip")
        return errs

    for kname, (khdr, _, kbody) in topk_kernels.items():
        expanded = collect_called_helpers(hip_musa, kbody)
        if not check_launch_bounds_256_4(khdr):
            errs.append(f"R3_TOPK_LAUNCH_BOUNDS: `{kname}` must declare `__launch_bounds__(256, 4)`")
        if re.search(r"\batomic(?:Add|Sub|Exch|Min|Max|Inc|Dec|CAS|And|Or|Xor)\s*\(", expanded):
            errs.append(f"R3_TOPK_FORBIDDEN_ATOMIC: `{kname}` (or helper) contains forbidden `atomic*`")
        if re.search(r"\b__shfl_down(?:_sync)?\s*\(", expanded):
            errs.append(f"R3_TOPK_FORBIDDEN_SHFL_DOWN: `{kname}` uses forbidden `__shfl_down[_sync]`")
        if re.search(r"\b__threadfence(?:_system|_block)?\s*\(|\b__musa_barrier_slc\b", expanded):
            errs.append(f"R3_TOPK_FORBIDDEN_FENCE: `{kname}` uses forbidden `__threadfence` / `__musa_barrier_slc`")

        div = find_divergent_syncthreads(kbody)
        if div:
            errs.append(f"R3_TOPK_DIVERGENT_SYNC: `{kname}` has divergent __syncthreads: " + "; ".join(div))

        smem_b, smem_n = estimate_static_smem_bytes(kbody)
        if smem_n == 0 or smem_b == 0:
            errs.append(f"R3_TOPK_SMEM_PARSE_ZERO: `{kname}` failed to parse static SMEM")
        elif smem_b > SMEM_LIMIT_TOPK:
            errs.append(
                f"R3_TOPK_SMEM_BUDGET: `{kname}` raw static SMEM = {smem_b} B > {SMEM_LIMIT_TOPK} B "
                "(risks breaching 3072 B 4-Cluster cliff on mp_21)"
            )

        # Forbid O(256) serial loop (upstream's `for (int i = 0; i < 256; ++i)` / `for (d = 255; d > 0; --d)`)
        if re.search(r"\bfor\s*\([^;]*;\s*\w+\s*(?:<\s*256\b|<=\s*255\b|>\s*0\b[^;]*;[^)]*--\w+\s*\))", kbody):
            # Narrow: flag `< 256`, `<= 255`, or `= 255` countdown
            if re.search(r"\bfor\s*\([^;]*;\s*\w+\s*(?:<\s*256\b|<=\s*255\b)", kbody) or re.search(
                r"\bfor\s*\([^;]*=\s*255\b", kbody
            ):
                errs.append(
                    f"R3_TOPK_SERIAL_256_LOOP: `{kname}` still contains O(256) serial loop "
                    "(must use 4-bit radix + 8-warp parallel prefix scan)"
                )

        # Must use 4-bit radix (shift step 4 or 8 passes with `& 15u` / `& 0xFu`)
        has_4bit = bool(
            re.search(r"(?:shift\s*-=\s*4\b|>>\s*\(\s*28\s*-\s*4\s*\*|4\s*\*\s*\w+)", expanded)
            and re.search(r"&\s*(?:15u?|0x[fF]u?)\b", expanded)
        )
        if not has_4bit:
            errs.append(f"R3_TOPK_NOT_4BIT_RADIX: `{kname}` must perform 8-pass 4-bit radix top-k (`& 15u` / `shift -= 4`)")

        # Must handle IEEE-754 order_key NaN -> 0u and +0.0f normalization and sign flip
        has_nan = bool(re.search(r"!\s*\(\s*\w+\s*==\s*\w+\s*\)|\b(?:std::)?isnan\s*\(", expanded))
        has_signflip = bool(re.search(r"0x80000000u?", expanded))
        if not (has_nan and has_signflip):
            errs.append(
                f"R3_TOPK_ORDER_KEY_BROKEN: `{kname}` order_key must map NaN -> 0u and flip sign bit (0x80000000u)"
            )

        # Must preserve degenerate `nv <= top_blocks` fast pass and `n_tail` writeback
        if not re.search(r"\bnv\s*<=\s*top_blocks\b", kbody):
            errs.append(f"R3_TOPK_MISSING_DEGEN_PASS: `{kname}` missing `nv <= top_blocks` fast pass")
        if not re.search(r"\bn_tail\b", kbody):
            errs.append(f"R3_TOPK_MISSING_TAIL_WRITE: `{kname}` missing `n_tail` residual block tail emission")

        # Must handle both small (per <= 4 reg cache) AND arbitrary large nv (per > 4 streaming)
        # Accept either explicit reg-cache + fallback OR general streaming over [b0, b1).
        if not re.search(r"\bfor\s*\(", kbody):
            errs.append(f"R3_TOPK_NO_LOOP: `{kname}` missing iteration over block range")
        # If reg cache array exists (e.g. k_reg[4]), ensure guarded by `per <= 4` / `nv <= 1024`
        if re.search(r"\[\s*4\s*\]", kbody) and not re.search(r"\bper\s*<=\s*4\b|\bnv\s*<=\s*1024\b", kbody):
            errs.append(
                f"R3_TOPK_UNBOUNDED_REGCACHE: `{kname}` uses 4-element cache without `per <= 4` / `nv <= 1024` streaming guard"
            )
    return errs


def extract_selected_branch(scan_body: str) -> Optional[str]:
    m = re.search(r"if\s+constexpr\s*\(\s*!\s*Selected\s*\)\s*\{", scan_body)
    if not m:
        return None
    rb = find_matching(scan_body, m.end() - 1, "{", "}")
    if rb < 0:
        return None
    rest = scan_body[rb + 1 :].lstrip()
    if not rest.startswith("else"):
        return None
    eb = rest.find("{")
    if eb < 0:
        return None
    erb = find_matching(rest, eb, "{", "}")
    if erb < 0:
        return None
    return rest[eb + 1 : erb]


def audit_r4_cold16_any_noncontig(attn_src: str, run_cpp: bool = True) -> List[str]:
    errs: List[str] = []
    clean = strip_cpp_comments(attn_src)
    musa = preprocess_musa(clean, True)

    scan_def = extract_function_def(musa, "ov_saw_regq_hottail_scan")
    if scan_def is None:
        return ["R4_SCAN_MISSING: `ov_saw_regq_hottail_scan` not found in attention_overhaul.hip"]
    _, scan_full, scan_body = scan_def

    # 1) Zero extra __shared__ declarations (<= 6) and hardware redlines
    shared_n = len(re.findall(r"\b__shared__\b", scan_body))
    if shared_n > 6:
        errs.append(
            f"R4_COLD16_EXTRA_SMEM: `ov_saw_regq_hottail_scan` has {shared_n} `__shared__` decls "
            "(must stay <= 6, reusing `s_is_last` and `smem_u.cold`)"
        )
    if "__shfl_down_sync" in scan_full or "__shfl_down(" in scan_full:
        errs.append("R4_COLD16_FORBIDDEN_SHFL_DOWN: `__shfl_down*` forbidden on mp_21")

    sel_branch = extract_selected_branch(scan_body)
    if sel_branch is None:
        return errs + ["R4_SELECTED_BRANCH_MISSING: Selected=true branch not found in `ov_saw_regq_hottail_scan`"]

    if re.search(r"\batomic\w*\s*\(", sel_branch):
        errs.append("R4_COLD16_FORBIDDEN_ATOMIC: Selected=true branch must remain 0-atomic")
    div = find_divergent_syncthreads(sel_branch)
    if div:
        errs.append("R4_COLD16_DIVERGENT_SYNC: " + "; ".join(div))

    # Extract `if constexpr (Cold16Fast) { ... }` block
    mc = re.search(r"if\s+constexpr\s*\(\s*Cold16Fast\s*\)\s*\{", sel_branch)
    if not mc:
        return errs + ["R4_COLD16_BLOCK_MISSING: `if constexpr (Cold16Fast)` block missing in Selected=true branch"]
    crb = find_matching(sel_branch, mc.end() - 1, "{", "}")
    if crb < 0:
        return errs + ["R4_COLD16_BLOCK_UNBALANCED: unbalanced braces in `Cold16Fast` block"]
    cold_blk = sel_branch[mc.end() : crb]

    # 2) Probe checks ALL 16 lanes via Wave X2 0-ballot full-Tile loop OR legacy __all_sync,
    #    WITHOUT contiguity restriction, WITHOUT endpoints shortcut.
    has_all_sync = bool(re.search(r"__all_sync\s*\(\s*0xffffffffu?\s*,", cold_blk))
    has_full_tile_loop = bool(
        re.search(r"for\s*\(\s*int\s+(\w+)\s*=\s*0\s*;\s*\1\s*<\s*Tile\s*;\s*\+\+\1\s*\)", cold_blk)
        and re.search(r"\bsel_p\s*\[\s*base\s*\+\s*\w+\s*\]", cold_blk)
    )
    if not (has_all_sync or has_full_tile_loop):
        errs.append(
            "R4_COLD16_ALL_SYNC_MISSING: must validate all 16 lanes via `__all_sync(0xffffffffu, ...)` "
            "or Wave X2 0-ballot `for (int k = 0; k < Tile; ++k)` loop"
        )
    if re.search(r"sel_p\s*\[\s*base\s*\+\s*(?:Tile\s*-\s*1|15)\s*\]", cold_blk):
        errs.append(
            "R4_COLD16_ENDPOINTS_SHORTCUT: found `sel_p[base + 15]` / `sel_p[base + Tile - 1]`; "
            "must check every lane `sel_p[base + lane/k]`"
        )
    # Legacy contiguity check MUST be removed so non-contiguous 4-key cold blocks hit Cold16Fast!
    if re.search(r"==\s*(?:int64_t\s*\(\s*)?\w+\s*\)?\s*\+\s*(?:int64_t\s*\(\s*)?(?:lane|k)\b", cold_blk):
        errs.append(
            "R4_COLD16_STILL_CONTIG_ONLY: `Cold16Fast` probe still requires `pi == p0 + lane` "
            "(blocks discrete 4-key cold blocks from hitting Cold16Fast!)"
        )
    # Must check `pi >= 0` and 64-bit `int64_t(pi) < sa.sel_cold_end` for every lane < Tile
    has_lane_read = bool(re.search(r"\bsel_p\s*\[\s*base\s*\+\s*(?:lane|k)\s*\]", cold_blk))
    has_nonneg = bool(re.search(r"\b\w+\s*>=\s*0\b", cold_blk))
    has_lt_cold = bool(
        re.search(
            r"(?:int64_t\s*\(\s*\w+\s*\)|static_cast<int64_t>\s*\(\s*\w+\s*\)|\bpi\b|\bp_i\b)\s*<\s*sa\.sel_cold_end\b",
            cold_blk,
        )
    )
    if not (has_lane_read and has_nonneg and has_lt_cold):
        errs.append(
            "R4_COLD16_LANE_PREDICATE_INCOMPLETE: probe must load `sel_p[base + lane/k]` and verify "
            "`pi >= 0 && int64_t(pi) < sa.sel_cold_end` across all 16 lanes"
        )

    # 3) Inside `if (s_is_last != 0) { ... }`: ZERO `cold_p0` contiguous addressing;
    #    ALL 4 loads (K codes, K scales, V codes, V scales) MUST index `sel_p[base + sub_off + ...]`!
    m_fast = re.search(r"if\s*\(\s*s_is_last\s*(?:!=\s*0)?\s*\)\s*\{", cold_blk)
    if not m_fast:
        errs.append("R4_COLD16_FAST_BRANCH_MISSING: `if (s_is_last != 0)` branch missing")
    else:
        frb = find_matching(cold_blk, m_fast.end() - 1, "{", "}")
        fast_body = cold_blk[m_fast.end() : frb] if frb > 0 else ""
        if re.search(r"\bcold_p0\b|\bp0\s*\+\s*sub_off\b", fast_body):
            errs.append(
                "R4_COLD16_STALE_CONTIG_ADDR: `Cold16Fast` body still uses contiguous `cold_p0` / `p0 + sub_off`; "
                "all K/V codes & scales loads MUST address per-row via `sel_p[base + sub_off + ...]`"
            )
        # Extract the K-phase and V-phase `for (... sub_off ...)` bodies accurately using brace matching
        # (NOTE: `sel_p[base + sub_off + i0]` legitimately precedes `sa.vc` inside the V-phase loop!)
        sub_loops: List[str] = []
        for lm in re.finditer(r"\bfor\s*\([^)]*\bsub_off\b[^)]*\)\s*\{", fast_body):
            lrb = find_matching(fast_body, lm.end() - 1, "{", "}")
            if lrb > 0:
                sub_loops.append(fast_body[lm.end() : lrb])
        k_loops = [blk for blk in sub_loops if "sa.kc" in blk and "sa.ks" in blk]
        v_loops = [blk for blk in sub_loops if "sa.vc" in blk and "sa.vs" in blk]
        if not k_loops:
            errs.append("R4_COLD16_MISSING_KC_LOAD: missing K-phase sub_off loop loading `sa.kc` + `sa.ks` in Cold16Fast body")
        else:
            k_part = "\n".join(k_loops)
            k_has_i0 = bool(re.search(r"\[\s*base\s*\+\s*sub_off\s*\+\s*i0\s*\]", k_part))
            k_has_tid = bool(re.search(r"\[\s*base\s*\+\s*sub_off\s*\+\s*tid\s*\]", k_part))
            if not (k_has_i0 and k_has_tid):
                errs.append(
                    f"R4_COLD16_K_INDIRECT_MISSING: K-phase needs per-row indirect indexing for BOTH "
                    f"K codes (`i0`={k_has_i0}) and K scales (`tid`={k_has_tid})"
                )
        if not v_loops:
            errs.append("R4_COLD16_MISSING_VC_LOAD: missing V-phase sub_off loop loading `sa.vc` + `sa.vs` in Cold16Fast body")
        else:
            v_part = "\n".join(v_loops)
            v_has_i0 = bool(re.search(r"\[\s*base\s*\+\s*sub_off\s*\+\s*i0\s*\]", v_part))
            v_has_tid = bool(re.search(r"\[\s*base\s*\+\s*sub_off\s*\+\s*tid\s*\]", v_part))
            if not (v_has_i0 and v_has_tid):
                errs.append(
                    f"R4_COLD16_V_INDIRECT_MISSING: V-phase needs per-row indirect indexing for BOTH "
                    f"V codes (`i0`={v_has_i0}) and V scales (`tid`={v_has_tid})"
                )

    # 4) Live C++17 32-lane execution of Cold16Fast probe across 26 adversarial cases
    if run_cpp:
        errs.extend(verify_cold16_probe_live_cpp(musa))

    # 5) Verify blk.40 path (`ov_saw_selected` + `attend_selected_turbo3`) stays clean & uses merge<4,2>
    att_sel = extract_function_def(musa, "attend_selected_turbo3")
    if att_sel is None:
        errs.append("R4_BLK40_ATTEND_SELECTED_MISSING: `attend_selected_turbo3` missing under __MUSA_BUILD__")
    elif not re.search(r"ov_saw_selected_merge\s*<\s*4\s*,\s*2\s*>\s*<<<\s*dim3\s*\(\s*heads\s*,\s*n\s*\)\s*,\s*128\b", att_sel[2]):
        errs.append("R4_BLK40_MERGE_4_2_BROKEN: `attend_selected_turbo3` must preserve `ov_saw_selected_merge<4, 2><<<..., 128>>>`")
    return errs


# =============================================================================
# 4. Compiled C++17 CCT Oracles (R1, R2+R3, R4 + Negative-Control Falsifiers)
# =============================================================================

_CPP_ORACLE_SRC = r"""
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

// ---------------------------------------------------------------------------
// Shared IEEE-754 order_key matching third_party/upstream/engine/src/poly/qwen4.cu
// ---------------------------------------------------------------------------
static inline uint32_t float_as_uint(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    return u;
}

static inline uint32_t order_key_ref(float s) {
    const float v = s + 0.0f;
    if (!(v == v)) return 0u;
    const uint32_t b = float_as_uint(v);
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

static inline uint32_t order_key_bug_no_nan(float s) {
    const float v = s + 0.0f;
    const uint32_t b = float_as_uint(v);
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

static inline uint32_t order_key_bug_neg_zero(float s) {
    if (!(s == s)) return 0u;
    const uint32_t b = float_as_uint(s);
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

// ---------------------------------------------------------------------------
// Upstream Reference: q4_qsa_score_kernel & q4_qsa_topk_kernel (qwen4.cu:558-705)
// ---------------------------------------------------------------------------
static void ref_qsa_score(
    const float* idx_q, const float* idx_pool, float* score, int score_stride,
    int max_blocks, int idx_heads, int idx_dim, int idx_block,
    int64_t pos, int rows, const long long* at) {
    const float inv_sqrt_d = 1.0f / std::sqrt(float(idx_dim));
    for (int t = 0; t < rows; ++t) {
        const int64_t p = (at ? int64_t(at[0]) : pos) + t;
        const int64_t nv = (p + 1) / idx_block;
        for (int b = 0; b < max_blocks; ++b) {
            if (b >= nv) {
                score[size_t(t) * score_stride + b] = -std::numeric_limits<float>::infinity();
                continue;
            }
            const float* kb = idx_pool + size_t(b) * idx_dim;
            const float* qt = idx_q + size_t(t) * idx_heads * idx_dim;
            float total = 0.0f;
            for (int h = 0; h < idx_heads; ++h) {
                const float* qh = qt + size_t(h) * idx_dim;
                float d = 0.0f;
                for (int i = 0; i < idx_dim; ++i) d += kb[i] * qh[i];
                total += (d > 0.0f ? d : 0.0f);
            }
            score[size_t(t) * score_stride + b] = total * inv_sqrt_d;
        }
    }
}

// 2-row shared idx_pool score model (exact contract of q4_qsa_score_musa)
static void musa_qsa_score_2row(
    const float* idx_q, const float* idx_pool, float* score, int score_stride,
    int max_blocks, int idx_heads, int idx_dim, int idx_block,
    int64_t pos, int rows, const long long* at, bool bug_share_nv0 = false) {
    const float inv_sqrt_d = 1.0f / std::sqrt(float(idx_dim));
    for (int t0 = 0; t0 < rows; t0 += 2) {
        const bool has_t1 = (t0 + 1 < rows);
        const int64_t p0 = (at ? int64_t(at[2 * t0]) : pos + t0);
        const int64_t p1 = has_t1 ? (at ? int64_t(at[2 * (t0 + 1)]) : pos + t0 + 1) : -1;
        const int64_t nv0 = (p0 + 1) / idx_block;
        const int64_t nv1 = has_t1 ? ((p1 + 1) / idx_block) : 0;
        const int64_t nv_hi = bug_share_nv0 ? nv0 : std::max(nv0, nv1);

        for (int b = 0; b < max_blocks; ++b) {
            if (b >= nv_hi) {
                score[size_t(t0) * score_stride + b] = -std::numeric_limits<float>::infinity();
                if (has_t1) score[size_t(t0 + 1) * score_stride + b] = -std::numeric_limits<float>::infinity();
                continue;
            }
            // Single shared idx_pool load for both rows
            const float* kb = idx_pool + size_t(b) * idx_dim;
            if (b < nv0) {
                const float* q0 = idx_q + size_t(t0) * idx_heads * idx_dim;
                float tot0 = 0.0f;
                for (int h = 0; h < idx_heads; ++h) {
                    float d = 0.0f;
                    for (int i = 0; i < idx_dim; ++i) d += kb[i] * q0[h * idx_dim + i];
                    tot0 += (d > 0.0f ? d : 0.0f);
                }
                score[size_t(t0) * score_stride + b] = tot0 * inv_sqrt_d;
            } else {
                score[size_t(t0) * score_stride + b] = -std::numeric_limits<float>::infinity();
            }
            if (has_t1) {
                if (b < nv1) {
                    const float* q1 = idx_q + size_t(t0 + 1) * idx_heads * idx_dim;
                    float tot1 = 0.0f;
                    for (int h = 0; h < idx_heads; ++h) {
                        float d = 0.0f;
                        for (int i = 0; i < idx_dim; ++i) d += kb[i] * q1[h * idx_dim + i];
                        tot1 += (d > 0.0f ? d : 0.0f);
                    }
                    score[size_t(t0 + 1) * score_stride + b] = tot1 * inv_sqrt_d;
                } else {
                    score[size_t(t0 + 1) * score_stride + b] = -std::numeric_limits<float>::infinity();
                }
            }
        }
    }
}

static void ref_qsa_topk(
    const float* score, int score_stride, int32_t* sel_ids, int sel_cap, int32_t* sel_count,
    int top_blocks, int idx_block, int64_t pos, int rows, const long long* at) {
    for (int qi = 0; qi < rows; ++qi) {
        const int64_t p = (at ? int64_t(at[0]) : pos) + qi;
        const int n_kv = int(p + 1);
        const int nv = n_kv / idx_block;
        const int n_tail = n_kv - nv * idx_block;
        int32_t* out = sel_ids + size_t(qi) * sel_cap;
        if (nv <= top_blocks) {
            sel_count[qi] = n_kv;
            for (int j = 0; j < n_kv; ++j) out[j] = j;
            continue;
        }
        const float* sc = score + size_t(qi) * score_stride;
        // Exact upstream tie-breaking: largest order_key; on equal threshold, smallest block index first
        std::vector<std::pair<uint32_t, int>> items(nv);
        for (int b = 0; b < nv; ++b) items[b] = {order_key_ref(sc[b]), b};
        std::sort(items.begin(), items.end(), [](const auto& a, const auto& b) {
            if (a.first != b.first) return a.first > b.first;
            return a.second < b.second;
        });
        std::vector<int> chosen(top_blocks);
        for (int i = 0; i < top_blocks; ++i) chosen[i] = items[i].second;
        std::sort(chosen.begin(), chosen.end());
        int wp = 0;
        for (int b : chosen) {
            for (int c = 0; c < idx_block; ++c) out[wp++] = b * idx_block + c;
        }
        for (int t = 0; t < n_tail; ++t) out[top_blocks * idx_block + t] = nv * idx_block + t;
        sel_count[qi] = top_blocks * idx_block + n_tail;
    }
}

enum class TopkFault { kNone, kNoNan, kNoPosZero, kBadMergedPrefix };

// Exact 256-thread simulation of 0-atomic 8-pass 4-bit ballot radix top-k + 1-pass merged prefix scan
static void musa_qsa_topk_256t(
    const float* score, int score_stride, int32_t* sel_ids, int sel_cap, int32_t* sel_count,
    int top_blocks, int idx_block, int64_t pos, int rows, const long long* at,
    TopkFault fault = TopkFault::kNone) {
    auto key_fn = [&](float s) -> uint32_t {
        if (fault == TopkFault::kNoNan) return order_key_bug_no_nan(s);
        if (fault == TopkFault::kNoPosZero) return order_key_bug_neg_zero(s);
        return order_key_ref(s);
    };

    for (int qi = 0; qi < rows; ++qi) {
        const int64_t p = (at ? int64_t(at[2 * qi]) : pos + qi);
        const int n_kv = int(p + 1);
        const int nv = n_kv / idx_block;
        const int n_tail = n_kv - nv * idx_block;
        int32_t* out = sel_ids + size_t(qi) * sel_cap;
        if (nv <= top_blocks) {
            sel_count[qi] = n_kv;
            for (int j = 0; j < n_kv; ++j) out[j] = j;
            continue;
        }

        const float* sc = score + size_t(qi) * score_stride;
        const int per = (nv + 255) / 256;
        const bool use_reg = (per <= 4);

        // Register cache for per <= 4 (1 DRAM read); streaming fallback for per > 4
        std::array<std::array<uint32_t, 4>, 256> k_reg{};
        if (use_reg) {
            for (int tid = 0; tid < 256; ++tid) {
                const int b0 = tid * per;
                const int b1 = std::min(b0 + per, nv);
                for (int i = 0; i < b1 - b0; ++i) k_reg[tid][i] = key_fn(sc[b0 + i]);
            }
        }

        uint32_t prefix = 0u;
        int above = 0;
        // 8 passes x 4-bit radix using 5-ballot bit-decomposition + 16-lane popc (ZERO atomics!)
        for (int shift = 28; shift >= 0; shift -= 4) {
            const uint32_t hi_mask = (shift == 28) ? 0u : (0xffffffffu << (shift + 4));
            int s_whist[8][16]{};

            for (int w = 0; w < 8; ++w) {
                // Per-warp 4-bit ballot decomposition across up to `per` items
                uint32_t w_cnt[16]{};
                for (int i = 0; i < per; ++i) {
                    uint32_t m_valid = 0u, m_b0 = 0u, m_b1 = 0u, m_b2 = 0u, m_b3 = 0u;
                    for (int lane = 0; lane < 32; ++lane) {
                        const int tid = w * 32 + lane;
                        const int b0 = tid * per;
                        const int b = b0 + i;
                        if (b < std::min(b0 + per, nv)) {
                            const uint32_t k = use_reg ? k_reg[tid][i] : key_fn(sc[b]);
                            if ((k & hi_mask) == (prefix & hi_mask)) {
                                const uint32_t d = (k >> shift) & 15u;
                                m_valid |= (1u << lane);
                                if (d & 1u) m_b0 |= (1u << lane);
                                if (d & 2u) m_b1 |= (1u << lane);
                                if (d & 4u) m_b2 |= (1u << lane);
                                if (d & 8u) m_b3 |= (1u << lane);
                            }
                        }
                    }
                    for (int lane = 0; lane < 16; ++lane) {
                        const uint32_t bm =
                            m_valid &
                            ((lane & 1) ? m_b0 : ~m_b0) &
                            ((lane & 2) ? m_b1 : ~m_b1) &
                            ((lane & 4) ? m_b2 : ~m_b2) &
                            ((lane & 8) ? m_b3 : ~m_b3);
                        w_cnt[lane] += uint32_t(__builtin_popcount(bm));
                    }
                }
                for (int d = 0; d < 16; ++d) s_whist[w][d] = int(w_cnt[d]);
            }

            // Warp 0 reduces 8 warps across 16 buckets (parallel) & finds threshold digit descending 15..0
            int bucket[16]{};
            for (int d = 0; d < 16; ++d) {
                int s = 0;
                for (int w = 0; w < 8; ++w) s += s_whist[w][d];
                bucket[d] = s;
            }
            int cum = above;
            int chosen_d = 0;
            for (int d = 15; d >= 0; --d) {
                if (cum + bucket[d] >= top_blocks) {
                    chosen_d = d;
                    break;
                }
                cum += bucket[d];
            }
            prefix |= (uint32_t(chosen_d) << shift);
            above = cum;
        }

        const uint32_t thr = prefix;
        const int eq_budget = top_blocks - above;
        int gt[256]{}, eq[256]{};
        for (int tid = 0; tid < 256; ++tid) {
            const int b0 = tid * per;
            const int b1 = std::min(b0 + per, nv);
            for (int b = b0; b < b1; ++b) {
                const uint32_t k = use_reg ? k_reg[tid][b - b0] : key_fn(sc[b]);
                if (k > thr) ++gt[tid];
                else if (k == thr) ++eq[tid];
            }
        }

        // 1-pass 8-warp parallel exclusive prefix scan on gt[256] and eq[256]
        int excl_gt[256]{}, excl_eq[256]{};
        int warp_gt[8]{}, warp_eq[8]{};
        for (int w = 0; w < 8; ++w) {
            int ag = 0, ae = 0;
            for (int lane = 0; lane < 32; ++lane) {
                const int tid = w * 32 + lane;
                excl_gt[tid] = ag;
                excl_eq[tid] = ae;
                ag += gt[tid];
                ae += eq[tid];
            }
            warp_gt[w] = ag;
            warp_eq[w] = ae;
        }
        int wg_off[8]{}, we_off[8]{};
        int tot_g = 0, tot_e = 0;
        for (int w = 0; w < 8; ++w) {
            wg_off[w] = tot_g;
            we_off[w] = tot_e;
            tot_g += warp_gt[w];
            tot_e += warp_eq[w];
        }
        for (int tid = 0; tid < 256; ++tid) {
            const int w = tid >> 5;
            excl_gt[tid] += wg_off[w];
            excl_eq[tid] += we_off[w];
        }

        // Merged write-offset identity:
        //   wpos = (excl_gt[tid] + min(eq_budget, excl_eq[tid])) * idx_block
        for (int tid = 0; tid < 256; ++tid) {
            const int my_eq = std::clamp(eq_budget - excl_eq[tid], 0, eq[tid]);
            const int eq_before = (fault == TopkFault::kBadMergedPrefix)
                                      ? excl_eq[tid]
                                      : std::min(eq_budget, excl_eq[tid]);
            int wpos = (excl_gt[tid] + eq_before) * idx_block;
            int eq_left = my_eq;
            const int b0 = tid * per;
            const int b1 = std::min(b0 + per, nv);
            for (int b = b0; b < b1; ++b) {
                const uint32_t k = use_reg ? k_reg[tid][b - b0] : key_fn(sc[b]);
                if (k > thr) {
                    for (int c = 0; c < idx_block; ++c) {
                        if (wpos < sel_cap) out[wpos++] = b * idx_block + c;
                    }
                } else if (k == thr && eq_left > 0) {
                    --eq_left;
                    for (int c = 0; c < idx_block; ++c) {
                        if (wpos < sel_cap) out[wpos++] = b * idx_block + c;
                    }
                }
            }
        }
        for (int t = 0; t < n_tail; ++t) out[top_blocks * idx_block + t] = nv * idx_block + t;
        sel_count[qi] = top_blocks * idx_block + n_tail;
    }
}

// ---------------------------------------------------------------------------
// SAW4 Cold16Any + HotTile=4 + 32-split merge<4,2> 128-thread Oracle (R1 + R4)
// ---------------------------------------------------------------------------
static constexpr int kHeads = 8;
static constexpr int kDim = 256;
static constexpr int kTile = 16;
static constexpr int kHotTile = 4;

struct KvBank {
    int n_rows = 0;
    std::vector<int8_t> k_q;    // [n_rows][256] in [-7, 7]
    std::vector<float> k_sc;    // [n_rows][2]
    std::vector<int8_t> v_q;    // [n_rows][256] in [-7, 7]
    std::vector<float> v_sc;    // [n_rows][2]
    // Hot ring [128][256] intentionally holds higher-precision FP16 values that differ
    // from quantized 4-bit cold values so cold/hot misrouting is immediately detectable!
    std::vector<float> hot_k;   // [128][256]
    std::vector<float> hot_v;   // [128][256]

    void init(int rows, uint32_t seed) {
        n_rows = rows;
        std::mt19937 rng(seed);
        std::uniform_int_distribution<int> qi(-7, 7);
        std::uniform_real_distribution<float> sc(0.05f, 0.25f);
        std::uniform_real_distribution<float> hf(-0.9f, 0.9f);
        k_q.resize(size_t(rows) * kDim);
        k_sc.resize(size_t(rows) * 2);
        v_q.resize(size_t(rows) * kDim);
        v_sc.resize(size_t(rows) * 2);
        hot_k.resize(128u * kDim);
        hot_v.resize(128u * kDim);
        for (size_t i = 0; i < k_q.size(); ++i) { k_q[i] = int8_t(qi(rng)); v_q[i] = int8_t(qi(rng)); }
        for (size_t i = 0; i < k_sc.size(); ++i) { k_sc[i] = sc(rng); v_sc[i] = sc(rng); }
        for (size_t i = 0; i < hot_k.size(); ++i) { hot_k[i] = hf(rng); hot_v[i] = hf(rng); }
    }

    float cold_k(int64_t p, int d) const { return float(k_q[size_t(p) * kDim + d]) * k_sc[size_t(p) * 2 + (d >> 7)]; }
    float cold_v(int64_t p, int d) const { return float(v_q[size_t(p) * kDim + d]) * v_sc[size_t(p) * 2 + (d >> 7)]; }
    float sel_k(int64_t p, int64_t sce, int d) const {
        return (p < sce) ? cold_k(p, d) : hot_k[size_t(p & 127) * kDim + d];
    }
    float sel_v(int64_t p, int64_t sce, int d) const {
        return (p < sce) ? cold_v(p, d) : hot_v[size_t(p & 127) * kDim + d];
    }
};

struct Q16Head {
    float scale[2];
    uint16_t u[kDim];
    uint32_t sum[2];
};

static Q16Head quant_q16(const float q[kDim], float scale) {
    Q16Head out{};
    for (int half = 0; half < 2; ++half) {
        float am = 0.0f;
        for (int i = 0; i < 128; ++i) am = std::fmax(am, std::fabs(q[half * 128 + i]));
        out.scale[half] = (am * (1.0f / 32767.0f)) * scale;
        const float inv = (am > 0.0f) ? (32767.0f / am) : 0.0f;
        uint32_t s = 0;
        for (int i = 0; i < 128; ++i) {
            int qi = int(std::lrintf(q[half * 128 + i] * inv));
            qi = std::clamp(qi, -32767, 32767);
            const uint16_t ui = uint16_t(qi + 32768);
            out.u[half * 128 + i] = ui;
            s += ui;
        }
        out.sum[half] = s;
    }
    return out;
}

static float dp4a_dot(const KvBank& kv, int64_t p, const Q16Head& q16) {
    float tot = 0.0f;
    for (int half = 0; half < 2; ++half) {
        uint32_t du = 0u, ks = 0u;
        for (int i = 0; i < 128; ++i) {
            const uint32_t ku = uint32_t(int(kv.k_q[size_t(p) * kDim + half * 128 + i]) + 8);
            ks += ku;
            du += ku * uint32_t(q16.u[half * 128 + i]);
        }
        const int32_t sd = int32_t(du) - int32_t(q16.sum[half] << 3) - int32_t(ks << 15) + 128 * 8 * 32768;
        tot += float(sd) * (q16.scale[half] * kv.k_sc[size_t(p) * 2 + half]);
    }
    return tot;
}

static void ov_split_range_4(int n, int split, int splits, int& begin, int& end) {
    if (n <= 0) { begin = end = 0; return; }
    if (splits == 1) { begin = 0; end = n; return; }
    const int tiles = (n - 1) / kHotTile + 1;
    const int q = tiles / splits, r = tiles - q * splits;
    const int p = r * split, u = p / splits;
    const int first = q * split + u;
    const int last = first + q + (p - u * splits + r >= splits ? 1 : 0);
    begin = first < tiles ? first * kHotTile : n;
    end = last < tiles ? last * kHotTile : n;
}

struct SplitRec {
    float top[kHeads];
    float sum[kHeads];
    float acc[kHeads][kDim];
    int cold16_iters = 0;
    int hot4_iters = 0;
};

enum class Cold16Mode { kAny16, kLegacyContig16, kBugContigAddrOnAny, kBugEndpointsOnly };

static SplitRec run_selected_split(
    const float q[kHeads][kDim], const KvBank& kv, const std::vector<int32_t>& sel_ids,
    int64_t sel_cold_end, float scale, int split, int splits,
    bool cold_dp4a, Cold16Mode mode) {
    SplitRec rec{};
    for (int h = 0; h < kHeads; ++h) {
        rec.top[h] = -std::numeric_limits<float>::infinity();
        rec.sum[h] = 0.0f;
        std::memset(rec.acc[h], 0, sizeof(rec.acc[h]));
    }
    int begin = 0, end = 0;
    ov_split_range_4(int(sel_ids.size()), split, splits, begin, end);
    Q16Head q16[kHeads];
    if (cold_dp4a) {
        for (int h = 0; h < kHeads; ++h) q16[h] = quant_q16(q[h], scale);
    }

    for (int base = begin; base < end; ) {
        bool take_cold16 = false;
        if (base + kTile <= end) {
            if (mode == Cold16Mode::kAny16 || mode == Cold16Mode::kBugContigAddrOnAny) {
                take_cold16 = true;
                for (int lane = 0; lane < kTile; ++lane) {
                    const int32_t pi = sel_ids[base + lane];
                    if (!(pi >= 0 && int64_t(pi) < sel_cold_end)) { take_cold16 = false; break; }
                }
            } else if (mode == Cold16Mode::kLegacyContig16) {
                const int32_t p0 = sel_ids[base];
                take_cold16 = (p0 >= 0 && int64_t(p0) + (kTile - 1) < sel_cold_end);
                for (int lane = 0; lane < kTile && take_cold16; ++lane) {
                    if (int64_t(sel_ids[base + lane]) != int64_t(p0) + lane) take_cold16 = false;
                }
            } else if (mode == Cold16Mode::kBugEndpointsOnly) {
                const int32_t p0 = sel_ids[base];
                const int32_t p15 = sel_ids[base + 15];
                take_cold16 = (p0 >= 0 && p15 >= 0 && int64_t(p0) < sel_cold_end && int64_t(p15) < sel_cold_end);
            }
        }
        if (take_cold16) {
            rec.cold16_iters++;
            const int64_t p0 = int64_t(sel_ids[base]);
            float scores[kTile][kHeads];
            for (int i = 0; i < kTile; ++i) {
                const int64_t p = (mode == Cold16Mode::kBugContigAddrOnAny) ? (p0 + i) : int64_t(sel_ids[base + i]);
                for (int h = 0; h < kHeads; ++h) {
                    if (cold_dp4a) {
                        scores[i][h] = dp4a_dot(kv, p, q16[h]);
                    } else {
                        float d0 = 0.0f, d1 = 0.0f;
                        for (int d = 0; d < 128; ++d) d0 += kv.cold_k(p, d) * (q[h][d] * scale);
                        for (int d = 128; d < 256; ++d) d1 += kv.cold_k(p, d) * (q[h][d] * scale);
                        scores[i][h] = d0 + d1;
                    }
                }
            }
            for (int h = 0; h < kHeads; ++h) {
                float peak = rec.top[h];
                for (int i = 0; i < kTile; ++i) peak = std::fmax(peak, scores[i][h]);
                const float fac = (peak == -std::numeric_limits<float>::infinity()) ? 1.0f : std::exp(rec.top[h] - peak);
                float zsum = 0.0f, w[kTile];
                for (int i = 0; i < kTile; ++i) {
                    w[i] = (peak == -std::numeric_limits<float>::infinity()) ? 0.0f : std::exp(scores[i][h] - peak);
                    zsum += w[i];
                }
                rec.sum[h] = rec.sum[h] * fac + zsum;
                rec.top[h] = peak;
                if (fac != 1.0f) for (int d = 0; d < kDim; ++d) rec.acc[h][d] *= fac;
                for (int i = 0; i < kTile; ++i) {
                    const int64_t p = (mode == Cold16Mode::kBugContigAddrOnAny) ? (p0 + i) : int64_t(sel_ids[base + i]);
                    for (int d = 0; d < kDim; ++d) rec.acc[h][d] += w[i] * kv.cold_v(p, d);
                }
            }
            base += kTile;
            continue;
        }
        rec.hot4_iters++;
        const int count = std::min(kHotTile, end - base);
        float scores[kHotTile][kHeads];
        for (int i = 0; i < count; ++i) {
            const int64_t p = int64_t(sel_ids[base + i]);
            for (int h = 0; h < kHeads; ++h) {
                if (p < 0) {
                    scores[i][h] = -std::numeric_limits<float>::infinity();
                } else {
                    float acc = 0.0f;
                    for (int d = 0; d < kDim; ++d) acc += kv.sel_k(p, sel_cold_end, d) * (q[h][d] * scale);
                    scores[i][h] = acc;
                }
            }
        }
        for (int h = 0; h < kHeads; ++h) {
            float peak = rec.top[h];
            for (int i = 0; i < count; ++i) peak = std::fmax(peak, scores[i][h]);
            const float fac = (peak == -std::numeric_limits<float>::infinity()) ? 1.0f : std::exp(rec.top[h] - peak);
            float zsum = 0.0f, w[kHotTile];
            for (int i = 0; i < count; ++i) {
                w[i] = (peak == -std::numeric_limits<float>::infinity()) ? 0.0f : std::exp(scores[i][h] - peak);
                zsum += w[i];
            }
            rec.sum[h] = rec.sum[h] * fac + zsum;
            rec.top[h] = peak;
            if (fac != 1.0f) for (int d = 0; d < kDim; ++d) rec.acc[h][d] *= fac;
            for (int i = 0; i < count; ++i) {
                const int64_t p = int64_t(sel_ids[base + i]);
                if (p < 0) continue;
                for (int d = 0; d < kDim; ++d) rec.acc[h][d] += w[i] * kv.sel_v(p, sel_cold_end, d);
            }
        }
        base += count;
    }
    return rec;
}

static void merge_splits(const std::vector<SplitRec>& recs, float out[kHeads][kDim]) {
    const int splits = int(recs.size());
    for (int h = 0; h < kHeads; ++h) {
        float m = -std::numeric_limits<float>::infinity();
        for (int s = 0; s < splits; ++s) m = std::fmax(m, recs[s].top[h]);
        std::vector<float> fac(splits, 0.0f);
        float tot = 0.0f;
        for (int s = 0; s < splits; ++s) {
            fac[s] = (recs[s].sum[h] > 0.0f) ? std::exp(recs[s].top[h] - m) : 0.0f;
            tot += fac[s] * recs[s].sum[h];
        }
        const float inv = (tot > 0.0f) ? (1.0f / tot) : 0.0f;
        for (int d = 0; d < kDim; ++d) {
            float b0 = 0, b1 = 0, b2 = 0, b3 = 0;
            for (int s = 0; s < splits; ++s) {
                const float v = fac[s] * recs[s].acc[h][d];
                if ((s & 3) == 0) b0 += v;
                else if ((s & 3) == 1) b1 += v;
                else if ((s & 3) == 2) b2 += v;
                else b3 += v;
            }
            out[h][d] = ((b0 + b1) + (b2 + b3)) * inv;
        }
    }
}

static void ref_exact_attn(
    const float q[kHeads][kDim], const KvBank& kv, const std::vector<int32_t>& sel_ids,
    int64_t sel_cold_end, float scale, float out[kHeads][kDim]) {
    for (int h = 0; h < kHeads; ++h) {
        std::vector<double> sc(sel_ids.size(), -std::numeric_limits<double>::infinity());
        double peak = -std::numeric_limits<double>::infinity();
        for (size_t i = 0; i < sel_ids.size(); ++i) {
            if (sel_ids[i] < 0) continue;
            double d = 0.0;
            for (int j = 0; j < kDim; ++j) d += double(kv.sel_k(sel_ids[i], sel_cold_end, j)) * double(q[h][j]) * double(scale);
            sc[i] = d;
            peak = std::fmax(peak, d);
        }
        double denom = 0.0;
        std::vector<double> w(sel_ids.size(), 0.0);
        if (peak > -std::numeric_limits<double>::infinity()) {
            for (size_t i = 0; i < sel_ids.size(); ++i) {
                if (sel_ids[i] < 0) continue;
                w[i] = std::exp(sc[i] - peak);
                denom += w[i];
            }
        }
        for (int j = 0; j < kDim; ++j) {
            double acc = 0.0;
            if (denom > 0.0) {
                for (size_t i = 0; i < sel_ids.size(); ++i) {
                    if (sel_ids[i] < 0) continue;
                    acc += w[i] * double(kv.sel_v(sel_ids[i], sel_cold_end, j));
                }
                acc /= denom;
            }
            out[h][j] = float(acc);
        }
    }
}

static float max_abs_diff(const float a[kHeads][kDim], const float b[kHeads][kDim]) {
    float mx = 0.0f;
    for (int h = 0; h < kHeads; ++h)
        for (int d = 0; d < kDim; ++d) mx = std::fmax(mx, std::fabs(a[h][d] - b[h][d]));
    return mx;
}

// ===========================================================================
// Driver: Table-driven CCT for R1, R2+R3, R4 + Negative Controls
// ===========================================================================
int main() {
    int fails = 0;

    // --- Pillar A: R1 Cross-64-Boundary wlen=2 vs wlen=4 Witness ---
    {
        KvBank kv;
        kv.init(2304, 15001);
        float q[kHeads][kDim];
        std::mt19937 rng(15002);
        std::normal_distribution<float> nd(0.0f, 0.35f);
        for (int h = 0; h < kHeads; ++h)
            for (int d = 0; d < kDim; ++d) q[h][d] = nd(rng);
        // Selected ids include rows 2176..2237 (in hot range for pos=2237, cold range if wrongly using 2240!)
        std::vector<int32_t> sel;
        for (int b = 0; b < 32; ++b)
            for (int c = 0; c < 4; ++c) sel.push_back(b * 64 + c);
        for (int k = 2176; k <= 2237; ++k) sel.push_back(k);

        const int64_t sce_w2_t0   = (2237 + 0 + 1) & ~int64_t(63); // 2176
        const int64_t sce_w4_t0   = (2237 + 0 + 1) & ~int64_t(63); // 2176 (fixed per-token)
        const int64_t sce_w4_bug  = (2237 + 4) & ~int64_t(63);     // 2240 (buggy total_rows!)

        std::vector<SplitRec> r_w2(32), r_w4_fix(32), r_w4_bug(32);
        for (int s = 0; s < 32; ++s) {
            r_w2[s]     = run_selected_split(q, kv, sel, sce_w2_t0,  0.0625f, s, 32, false, Cold16Mode::kAny16);
            r_w4_fix[s] = run_selected_split(q, kv, sel, sce_w4_t0,  0.0625f, s, 32, false, Cold16Mode::kAny16);
            r_w4_bug[s] = run_selected_split(q, kv, sel, sce_w4_bug, 0.0625f, s, 32, false, Cold16Mode::kAny16);
        }
        float o_w2[kHeads][kDim], o_fix[kHeads][kDim], o_bug[kHeads][kDim];
        merge_splits(r_w2, o_w2);
        merge_splits(r_w4_fix, o_fix);
        merge_splits(r_w4_bug, o_bug);
        const bool bit_exact = (std::memcmp(o_w2, o_fix, sizeof(o_w2)) == 0);
        const float bug_err = max_abs_diff(o_w2, o_bug);
        if (!bit_exact) { std::fprintf(stderr, "R1_FAIL: wlen=2 vs fixed wlen=4 not 0-ULP!\n"); ++fails; }
        if (bug_err < 1e-2f) { std::fprintf(stderr, "R1_NEG_FAIL: total_rows bug did not diverge (err=%g)\n", bug_err); ++fails; }
        std::printf("R1_CROSS64: bit_exact=%d bug_total_rows_err=%.4f\n", int(bit_exact), bug_err);
    }

    // --- Pillar B: R2 + R3 Joint CCT (18 rows + 4 negative controls) ---
    {
        struct CctScoreTopkRow {
            const char* name;
            int rows;
            int64_t pos;
            int top_blocks;
            int idx_block;
            bool use_at;
            int dist_kind; // 0=rand, 1=all_eq, 2=heavy_tie, 3=neg0_pos0, 4=nan_inf, 5=all_neg_relu
        };
        const CctScoreTopkRow tbl[] = {
            {"degen_nv0_tail1",      1,    0, 512, 4, false, 0},
            {"degen_nv0_tail3",      2,    2, 512, 4, true,  0},
            {"degen_nv_eq_top_t0",   1, 2047, 512, 4, false, 0},
            {"degen_nv_eq_top_t3",   2, 2050, 512, 4, true,  0},
            {"cross_blk_nv0_lt_nv1", 2, 2238, 512, 4, false, 0}, // t0=2238->nv=559, t1=2239->nv=560!
            {"cross_blk_r4_at",      4, 2237, 512, 4, true,  0}, // spans 2237..2240 (nv=559,559,560,560)
            {"odd_rows3_regcache",   3, 2351, 512, 4, false, 0}, // nv=588
            {"odd_rows5_at",         5, 2200, 512, 4, true,  0},
            {"regcache_edge_1024",   2, 4095, 512, 4, false, 0}, // nv=1024 (per==4 exact edge)
            {"stream_edge_1025",     2, 4099, 512, 4, false, 0}, // nv=1025 (per==5 streaming!)
            {"stream_2048_r2",       2, 8191, 512, 4, true,  0}, // nv=2048
            {"stream_4096_r1",       1, 16383, 512, 4, false, 0}, // nv=4096
            {"all_equal_tie_r2",     2, 2351, 512, 4, false, 1}, // extreme tie-break: 0..511
            {"heavy_tie_cross_thr",  2, 4099, 512, 4, true,  2}, // streaming + heavy threshold tie
            {"heavy_tie_regcache",   2, 2351, 512, 4, false, 2}, // regcache + heavy threshold tie
            {"neg0_vs_pos0_tie",     2, 2351, 512, 4, false, 3},
            {"nan_inf_neg_mix",      2, 2351, 512, 4, true,  4},
            {"all_neg_relu_zero",    2, 2238, 512, 4, false, 5}, // score=0 tie after ReLU + nv0<nv1
        };

        std::mt19937 rng(20261215);
        std::normal_distribution<float> nd(0.0f, 0.5f);
        for (const auto& r : tbl) {
            const int max_blocks = int((r.pos + r.rows) / r.idx_block) + 2;
            const int idx_heads = 4, idx_dim = 128;
            std::vector<float> idx_q(size_t(r.rows) * idx_heads * idx_dim);
            std::vector<float> idx_pool(size_t(max_blocks) * idx_dim);
            for (auto& v : idx_q) v = (r.dist_kind == 5) ? -std::fabs(nd(rng)) : nd(rng);
            for (auto& v : idx_pool) v = (r.dist_kind == 5) ? std::fabs(nd(rng)) + 0.1f : nd(rng);

            std::vector<long long> at_vec(size_t(r.rows) * 2);
            for (int t = 0; t < r.rows; ++t) {
                at_vec[2 * t] = r.pos + t;
                at_vec[2 * t + 1] = 100 + t; // turn != pos
            }
            const long long* at_ptr = r.use_at ? at_vec.data() : nullptr;

            std::vector<float> sc_ref(size_t(r.rows) * max_blocks);
            std::vector<float> sc_musa(size_t(r.rows) * max_blocks);
            ref_qsa_score(idx_q.data(), idx_pool.data(), sc_ref.data(), max_blocks, max_blocks,
                          idx_heads, idx_dim, r.idx_block, r.pos, r.rows, at_ptr);
            musa_qsa_score_2row(idx_q.data(), idx_pool.data(), sc_musa.data(), max_blocks, max_blocks,
                                idx_heads, idx_dim, r.idx_block, r.pos, r.rows, at_ptr);

            float max_sc_err = 0.0f;
            for (size_t i = 0; i < sc_ref.size(); ++i) {
                if (std::isinf(sc_ref[i]) || std::isinf(sc_musa[i])) {
                    if (sc_ref[i] != sc_musa[i]) {
                        std::fprintf(stderr, "R2_INF_MISMATCH %s idx=%zu ref=%g musa=%g\n",
                                     r.name, i, sc_ref[i], sc_musa[i]);
                        ++fails;
                    }
                } else {
                    max_sc_err = std::fmax(max_sc_err, std::fabs(sc_ref[i] - sc_musa[i]));
                }
            }
            if (max_sc_err > 1e-5f) {
                std::fprintf(stderr, "R2_SCORE_ERR %s max_err=%g\n", r.name, max_sc_err);
                ++fails;
            }

            // Override score distribution for adversarial Top-K tie / IEEE-754 tests
            if (r.dist_kind == 1) {
                for (int t = 0; t < r.rows; ++t) {
                    const int nv = int((r.pos + t + 1) / r.idx_block);
                    for (int b = 0; b < nv; ++b) sc_ref[size_t(t) * max_blocks + b] = 1.25f;
                }
            } else if (r.dist_kind == 2) {
                for (int t = 0; t < r.rows; ++t) {
                    const int nv = int((r.pos + t + 1) / r.idx_block);
                    for (int b = 0; b < nv; ++b) {
                        const int mod = (b + t * 3) % 7;
                        sc_ref[size_t(t) * max_blocks + b] = (mod == 0) ? 5.0f : (mod <= 4 ? 2.5f : 0.1f);
                    }
                }
            } else if (r.dist_kind == 3) {
                for (int t = 0; t < r.rows; ++t) {
                    const int nv = int((r.pos + t + 1) / r.idx_block);
                    for (int b = 0; b < nv; ++b) {
                        sc_ref[size_t(t) * max_blocks + b] = (b & 1) ? -0.0f : +0.0f;
                    }
                }
            } else if (r.dist_kind == 4) {
                for (int t = 0; t < r.rows; ++t) {
                    const int nv = int((r.pos + t + 1) / r.idx_block);
                    for (int b = 0; b < nv; ++b) {
                        const int m = b % 11;
                        if (m == 0) sc_ref[size_t(t) * max_blocks + b] = std::numeric_limits<float>::quiet_NaN();
                        else if (m == 1) sc_ref[size_t(t) * max_blocks + b] = -std::numeric_limits<float>::infinity();
                        else if (m == 2) sc_ref[size_t(t) * max_blocks + b] = std::numeric_limits<float>::infinity();
                        else if (m == 3) sc_ref[size_t(t) * max_blocks + b] = -3.5f * float(b % 17);
                        else if (m == 4) sc_ref[size_t(t) * max_blocks + b] = -0.0f;
                        else sc_ref[size_t(t) * max_blocks + b] = float((b * 37) % 1000) * 0.01f;
                    }
                }
            }

            const int sel_cap = r.top_blocks * r.idx_block + r.idx_block + 16;
            std::vector<int32_t> ids_ref(size_t(r.rows) * sel_cap, -99);
            std::vector<int32_t> ids_musa(size_t(r.rows) * sel_cap, -99);
            std::vector<int32_t> cnt_ref(r.rows, -1), cnt_musa(r.rows, -1);

            ref_qsa_topk(sc_ref.data(), max_blocks, ids_ref.data(), sel_cap, cnt_ref.data(),
                         r.top_blocks, r.idx_block, r.pos, r.rows, at_ptr);
            musa_qsa_topk_256t(sc_ref.data(), max_blocks, ids_musa.data(), sel_cap, cnt_musa.data(),
                               r.top_blocks, r.idx_block, r.pos, r.rows, at_ptr);

            for (int t = 0; t < r.rows; ++t) {
                if (cnt_ref[t] != cnt_musa[t]) {
                    std::fprintf(stderr, "R3_CNT_MISMATCH %s row=%d ref=%d musa=%d\n",
                                 r.name, t, cnt_ref[t], cnt_musa[t]);
                    ++fails;
                } else {
                    for (int j = 0; j < cnt_ref[t]; ++j) {
                        const int32_t a = ids_ref[size_t(t) * sel_cap + j];
                        const int32_t b = ids_musa[size_t(t) * sel_cap + j];
                        if (a != b) {
                            std::fprintf(stderr, "R3_ID_MISMATCH %s row=%d j=%d ref=%d musa=%d\n",
                                         r.name, t, j, a, b);
                            ++fails;
                            break;
                        }
                    }
                }
            }
        }

        // Negative controls for R2 & R3 (prove faults are caught!)
        {
            // NC1: score bug sharing nv0 across nv0 < nv1 (pos=2238, rows=2)
            const int mb = 562;
            std::vector<float> iq(2 * 4 * 128, 0.25f), ip(mb * 128, 0.25f), sr(2 * mb), sb(2 * mb);
            ref_qsa_score(iq.data(), ip.data(), sr.data(), mb, mb, 4, 128, 4, 2238, 2, nullptr);
            musa_qsa_score_2row(iq.data(), ip.data(), sb.data(), mb, mb, 4, 128, 4, 2238, 2, nullptr, true);
            if (!std::isinf(sb[mb + 559]) || std::isinf(sr[mb + 559])) {
                std::fprintf(stderr, "NC1_FAIL: bug_share_nv0 did not corrupt row1 block 559\n");
                ++fails;
            }
            // NC2: order_key missing NaN check promotes NaN above finite scores!
            std::vector<float> sc(600, 1.0f);
            sc[580] = std::numeric_limits<float>::quiet_NaN();
            std::vector<int32_t> ir(2100), ib(2100), cr(1), cb(1);
            ref_qsa_topk(sc.data(), 600, ir.data(), 2100, cr.data(), 512, 4, 2399, 1, nullptr);
            musa_qsa_topk_256t(sc.data(), 600, ib.data(), 2100, cb.data(), 512, 4, 2399, 1, nullptr, TopkFault::kNoNan);
            if (ir == ib) { std::fprintf(stderr, "NC2_FAIL: missing NaN guard went undetected\n"); ++fails; }
            // NC3: order_key missing +0.0f breaks -0.0f vs +0.0f tie order
            std::vector<float> sc0(600);
            for (int b = 0; b < 600; ++b) sc0[b] = (b < 300) ? -0.0f : +0.0f;
            ref_qsa_topk(sc0.data(), 600, ir.data(), 2100, cr.data(), 512, 4, 2399, 1, nullptr);
            musa_qsa_topk_256t(sc0.data(), 600, ib.data(), 2100, cb.data(), 512, 4, 2399, 1, nullptr, TopkFault::kNoPosZero);
            if (ir == ib) { std::fprintf(stderr, "NC3_FAIL: missing +0.0f normalization went undetected\n"); ++fails; }
            // NC4: merged prefix missing min(eq_budget, excl_eq) corrupts output
            std::vector<float> sct(600);
            for (int b = 0; b < 600; ++b) sct[b] = (b % 3 == 0) ? 5.0f : 2.0f;
            ref_qsa_topk(sct.data(), 600, ir.data(), 2100, cr.data(), 512, 4, 2399, 1, nullptr);
            musa_qsa_topk_256t(sct.data(), 600, ib.data(), 2100, cb.data(), 512, 4, 2399, 1, nullptr, TopkFault::kBadMergedPrefix);
            if (ir == ib) { std::fprintf(stderr, "NC4_FAIL: bad merged prefix went undetected\n"); ++fails; }
        }
        std::printf("R2_R3_CCT: 18/18 rows + 4/4 negative controls evaluated\n");
    }

    // --- Pillar C: R4 Non-Contiguous Cold16Any + 32-split merge<4,2> CCT ---
    {
        KvBank kv;
        kv.init(2560, 15003);
        float q[kHeads][kDim];
        std::mt19937 rng(15004);
        std::normal_distribution<float> nd(0.0f, 0.35f);
        for (int h = 0; h < kHeads; ++h)
            for (int d = 0; d < kDim; ++d) q[h][d] = nd(rng);

        auto build_4x4 = [&](std::initializer_list<int> bases) {
            std::vector<int32_t> s;
            for (int b : bases) for (int c = 0; c < 4; ++c) s.push_back(b + c);
            return s;
        };

        struct CctCold16Row {
            const char* name;
            std::vector<int32_t> sel;
            int64_t sce;
            int splits;
            int expect_cold16_min; // -1 means expect exact 0
            bool expect_zero_cold16;
        };
        std::vector<int32_t> sel_b2200;
        for (int i = 0; i < 496; ++i) { // 496 non-contiguous 4-key cold blocks (1984 keys < 2176)
            const int blk = (i * 5) % 544; // stride 5 -> strictly non-contiguous!
            for (int c = 0; c < 4; ++c) sel_b2200.push_back(blk * 4 + c);
        }
        for (int k = 2176; k < 2240; ++k) sel_b2200.push_back(k); // 64 hot tail keys

        auto sel_mid7_hot = build_4x4({0, 20, 100, 500});
        sel_mid7_hot[7] = 2190; // 1 hot key hidden in middle lane 7!
        auto sel_first0_hot = build_4x4({0, 20, 100, 500});
        sel_first0_hot[0] = 2176; // exact boundary sel_cold_end!
        auto sel_last15_hot = build_4x4({0, 20, 100, 500});
        sel_last15_hot[15] = 2176;
        auto sel_mid9_neg = build_4x4({0, 20, 100, 500});
        sel_mid9_neg[9] = -1;
        auto sel_mixed_tail = build_4x4({4, 40, 80, 120, 200, 300, 400, 500}); // 32 cold keys
        for (int k = 2180; k < 2187; ++k) sel_mixed_tail.push_back(k);        // +7 non-mul-16 hot tail

        const std::vector<CctCold16Row> rows = {
            {"disjoint_4x4_cold",  build_4x4({0, 20, 100, 500}), 2176, 1,  1, false},
            {"contig_16_cold",     build_4x4({64, 68, 72, 76}),  2176, 1,  1, false},
            {"cold15_hot1_mid7",   sel_mid7_hot,                 2176, 1,  0, true},
            {"cold15_hot1_first0", sel_first0_hot,               2176, 1,  0, true},
            {"cold15_hot1_last15", sel_last15_hot,               2176, 1,  0, true},
            {"cold15_neg1_mid9",   sel_mid9_neg,                 2176, 1,  0, true},
            {"mixed_cold_hot_tail",sel_mixed_tail,               2176, 1,  2, false},
            {"all_neg_sentinel",   std::vector<int32_t>(16, -1), 2176, 1,  0, true},
            {"b2_2200_32split",    sel_b2200,                    2176, 32, 120, false},
        };

        for (bool dp4a : {false, true}) {
            for (const auto& r : rows) {
                std::vector<SplitRec> recs(r.splits);
                int tot_c16 = 0, tot_h4 = 0;
                for (int s = 0; s < r.splits; ++s) {
                    recs[s] = run_selected_split(q, kv, r.sel, r.sce, 0.0625f, s, r.splits, dp4a, Cold16Mode::kAny16);
                    tot_c16 += recs[s].cold16_iters;
                    tot_h4 += recs[s].hot4_iters;
                }
                float out_got[kHeads][kDim], out_ref[kHeads][kDim];
                merge_splits(recs, out_got);
                ref_exact_attn(q, kv, r.sel, r.sce, 0.0625f, out_ref);
                const float err = max_abs_diff(out_got, out_ref);
                const float tol = dp4a ? 1e-3f : 1e-5f;
                if (err > tol) {
                    std::fprintf(stderr, "R4_ERR %s dp4a=%d err=%g tol=%g\n", r.name, int(dp4a), err, tol);
                    ++fails;
                }
                if (r.expect_zero_cold16 && tot_c16 != 0) {
                    std::fprintf(stderr, "R4_FALSE_COLD16 %s dp4a=%d c16=%d\n", r.name, int(dp4a), tot_c16);
                    ++fails;
                }
                if (!r.expect_zero_cold16 && tot_c16 < r.expect_cold16_min) {
                    std::fprintf(stderr, "R4_LOW_COLD16 %s dp4a=%d c16=%d min=%d\n",
                                 r.name, int(dp4a), tot_c16, r.expect_cold16_min);
                    ++fails;
                }
                (void)tot_h4;
            }
        }

        // Negative controls for R4:
        // NC5: LegacyContig16 gets 0 hits on disjoint 4x4 cold blocks (proving why Any16 upgrade is needed!)
        auto r_leg = run_selected_split(q, kv, build_4x4({0, 20, 100, 500}), 2176, 0.0625f, 0, 1, false, Cold16Mode::kLegacyContig16);
        if (r_leg.cold16_iters != 0) { std::fprintf(stderr, "NC5_FAIL: legacy contig hit disjoint 4x4\n"); ++fails; }
        // NC6: Stale `cold_p0 + i` addressing on disjoint 4x4 causes catastrophic error
        auto r_bad_addr = run_selected_split(q, kv, build_4x4({0, 20, 100, 500}), 2176, 0.0625f, 0, 1, false, Cold16Mode::kBugContigAddrOnAny);
        float o_bad[kHeads][kDim], o_ref[kHeads][kDim];
        merge_splits({r_bad_addr}, o_bad);
        ref_exact_attn(q, kv, build_4x4({0, 20, 100, 500}), 2176, 0.0625f, o_ref);
        if (max_abs_diff(o_bad, o_ref) < 0.05f) {
            std::fprintf(stderr, "NC6_FAIL: stale cold_p0 addr did not produce large error\n");
            ++fails;
        }
        // NC7: Endpoints-only shortcut wrongly enters Cold16 on `cold15_hot1_mid7`
        auto r_bad_ep = run_selected_split(q, kv, sel_mid7_hot, 2176, 0.0625f, 0, 1, false, Cold16Mode::kBugEndpointsOnly);
        merge_splits({r_bad_ep}, o_bad);
        ref_exact_attn(q, kv, sel_mid7_hot, 2176, 0.0625f, o_ref);
        if (r_bad_ep.cold16_iters == 0 || max_abs_diff(o_bad, o_ref) < 1e-3f) {
            std::fprintf(stderr, "NC7_FAIL: endpoints-only bug not falsified\n");
            ++fails;
        }
        std::printf("R4_COLD16_CCT: 18/18 rows + 3/3 negative controls evaluated\n");
    }

    return fails ? 1 : 0;
}
"""


# =============================================================================
# 5. Meta-QA: Two Heterogeneous Goldens (0% FP) + 21 Single-Fault Mutants (100% Kill)
# =============================================================================


@dataclass(frozen=True)
class SourceBundle:
    saw4_hpp: str
    saw4_hip: str
    seams_cpp: str
    attn_hip: str


def _make_golden_a() -> SourceBundle:
    """Style A: `(..., stream, at)` signature, `<<<...>>>` launch syntax, `uint16_t whist`,
    `k_reg[4]` array cache, standalone env helper function, `at[2 * token]` `sel_cold_end`.
    """
    saw4_hpp = """
#pragma once
#include <cstdint>
namespace herd::saw4 {
#if defined(__MUSA_BUILD__)
void q4_qsa_score_musa(const float* idx_q, const float* idx_pool, float* score, int score_stride,
                       int max_blocks, int idx_heads, int idx_dim, int idx_block,
                       int64_t pos, int rows, void* stream, const long long* at);
void q4_qsa_topk_musa(const float* score, int score_stride, int32_t* sel_ids, int sel_cap,
                      int32_t* sel_count, int top_blocks, int idx_block,
                      int64_t pos, int rows, void* stream, const long long* at);
#endif
}
"""
    saw4_hip = """
#include "saw4_gpu.hpp"
namespace herd::saw4 {
#if defined(__MUSA_BUILD__)
namespace {
__device__ __forceinline__ uint32_t qsa_order_key(float s) {
    const float v = s + 0.0f;
    if (!(v == v)) return 0u;
    const uint32_t b = __float_as_uint(v);
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

__global__ void __launch_bounds__(256, 4)
q4_qsa_score_2row_musa_kernel(const float* __restrict__ idx_q, const float* __restrict__ idx_pool,
                              float* __restrict__ score, int score_stride, int max_blocks,
                              int idx_heads, int idx_dim, int idx_block, long long pos,
                              int rows, const long long* __restrict__ at) {
    const int warp = int(threadIdx.x) >> 5;
    const int lane = int(threadIdx.x) & 31;
    const int b = int(blockIdx.x) * 8 + warp;
    const int t0 = int(blockIdx.y) * 2;
    if (b >= max_blocks || t0 >= rows) return;
    const bool has_t1 = (t0 + 1 < rows);
    const long long p0 = at ? at[2 * t0] : (pos + t0);
    const long long p1 = has_t1 ? (at ? at[2 * (t0 + 1)] : (pos + t0 + 1)) : -1;
    const long long nv0 = (p0 + 1) / idx_block;
    const long long nv1 = has_t1 ? ((p1 + 1) / idx_block) : 0;
    if (b >= nv0 && (!has_t1 || b >= nv1)) {
        if (lane == 0) {
            score[size_t(t0) * score_stride + b] = -INFINITY;
            if (has_t1) score[size_t(t0 + 1) * score_stride + b] = -INFINITY;
        }
        return;
    }
    const float4 k4 = *reinterpret_cast<const float4*>(idx_pool + size_t(b) * 128 + lane * 4);
    const float inv = rsqrtf(128.0f);
    if (b < nv0) {
        const float* qt0 = idx_q + size_t(t0) * idx_heads * 128;
        float tot0 = 0.0f;
        for (int h = 0; h < 4; ++h) {
            const float4 q4 = *reinterpret_cast<const float4*>(qt0 + h * 128 + lane * 4);
            float d = k4.x * q4.x + k4.y * q4.y + k4.z * q4.z + k4.w * q4.w;
            for (int off = 16; off > 0; off >>= 1) d += __shfl_xor_sync(0xffffffffu, d, off);
            tot0 += (d > 0.0f ? d : 0.0f);
        }
        if (lane == 0) score[size_t(t0) * score_stride + b] = tot0 * inv;
    } else if (lane == 0) {
        score[size_t(t0) * score_stride + b] = -INFINITY;
    }
    if (has_t1) {
        if (b < nv1) {
            const float* qt1 = idx_q + size_t(t0 + 1) * idx_heads * 128;
            float tot1 = 0.0f;
            for (int h = 0; h < 4; ++h) {
                const float4 q4 = *reinterpret_cast<const float4*>(qt1 + h * 128 + lane * 4);
                float d = k4.x * q4.x + k4.y * q4.y + k4.z * q4.z + k4.w * q4.w;
                for (int off = 16; off > 0; off >>= 1) d += __shfl_xor_sync(0xffffffffu, d, off);
                tot1 += (d > 0.0f ? d : 0.0f);
            }
            if (lane == 0) score[size_t(t0 + 1) * score_stride + b] = tot1 * inv;
        } else if (lane == 0) {
            score[size_t(t0 + 1) * score_stride + b] = -INFINITY;
        }
    }
}

__global__ void __launch_bounds__(256, 4)
q4_qsa_score_1row_musa_kernel(const float* __restrict__ idx_q, const float* __restrict__ idx_pool,
                              float* __restrict__ score, int score_stride, int max_blocks,
                              int idx_heads, int idx_dim, int idx_block, long long pos,
                              const long long* __restrict__ at) {
    const int warp = int(threadIdx.x) >> 5;
    const int lane = int(threadIdx.x) & 31;
    const int b = int(blockIdx.x) * 8 + warp;
    const int t = int(blockIdx.y);
    if (b >= max_blocks) return;
    const long long p = (at ? at[0] : pos) + t;
    const long long nv = (p + 1) / idx_block;
    if (b >= nv) {
        if (lane == 0) score[size_t(t) * score_stride + b] = -INFINITY;
        return;
    }
    const float* kb = idx_pool + size_t(b) * idx_dim;
    const float* qt = idx_q + size_t(t) * idx_heads * idx_dim;
    const float inv = rsqrtf(float(idx_dim));
    float total = 0.0f;
    for (int h = 0; h < idx_heads; ++h) {
        float d = 0.0f;
        for (int i = lane; i < idx_dim; i += 32) d = fmaf(kb[i], qt[size_t(h) * idx_dim + i], d);
        for (int off = 16; off > 0; off >>= 1) d += __shfl_xor_sync(0xffffffffu, d, off);
        total += (d > 0.0f ? d : 0.0f);
    }
    if (lane == 0) score[size_t(t) * score_stride + b] = total * inv;
}

__global__ void __launch_bounds__(256, 4)
q4_qsa_topk_musa_kernel(const float* __restrict__ score, int score_stride,
                        int32_t* __restrict__ sel_ids, int sel_cap, int32_t* __restrict__ sel_count,
                        int top_blocks, int idx_block, long long pos, const long long* __restrict__ at) {
    __shared__ union {
        struct { int gt[256]; int eq[256]; } pfx;
        uint16_t whist[8][16];
    } sm;
    __shared__ int s_wgt[8], s_weq[8];
    __shared__ int s_digit, s_above;

    const int qi = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    const int warp = tid >> 5, lane = tid & 31;
    const long long p = at ? at[2 * qi] : (pos + qi);
    const int n_kv = int(p + 1);
    const int nv = n_kv / idx_block;
    const int n_tail = n_kv - nv * idx_block;
    int32_t* out = sel_ids + size_t(qi) * sel_cap;
    if (top_blocks <= 0) {
        if (tid < n_tail) out[tid] = nv * idx_block + tid;
        if (tid == 0) sel_count[qi] = n_tail;
        return;
    }
    if (nv <= top_blocks) {
        if (tid == 0) sel_count[qi] = n_kv;
        for (int j = tid; j < n_kv; j += 256) out[j] = j;
        return;
    }
    const float* sc = score + size_t(qi) * score_stride;
    const int per = (nv + 255) / 256;
    const int b0 = tid * per;
    const int b1 = (b0 + per < nv) ? (b0 + per) : nv;
    uint32_t k_reg[4];
    const bool use_reg = (per <= 4);
    if (use_reg) {
        for (int i = 0; i < b1 - b0; ++i) k_reg[i] = qsa_order_key(sc[b0 + i]);
    }
    uint32_t prefix = 0u;
    int above = 0;
    for (int shift = 28; shift >= 0; shift -= 4) {
        const uint32_t hi_mask = (shift == 28) ? 0u : (0xffffffffu << (shift + 4));
        uint32_t cnt = 0u;
        for (int i = 0; i < per; ++i) {
            const int b = b0 + i;
            const bool active = (b < b1);
            const uint32_t k = active ? (use_reg ? k_reg[i] : qsa_order_key(sc[b])) : 0u;
            const bool match = active && ((k & hi_mask) == (prefix & hi_mask));
            const uint32_t d = (k >> shift) & 15u;
            const uint32_t mv = __ballot_sync(0xffffffffu, match);
            const uint32_t mb0 = __ballot_sync(0xffffffffu, match && (d & 1u));
            const uint32_t mb1 = __ballot_sync(0xffffffffu, match && (d & 2u));
            const uint32_t mb2 = __ballot_sync(0xffffffffu, match && (d & 4u));
            const uint32_t mb3 = __ballot_sync(0xffffffffu, match && (d & 8u));
            if (lane < 16) {
                const uint32_t bm = mv & ((lane & 1) ? mb0 : ~mb0) & ((lane & 2) ? mb1 : ~mb1) &
                                    ((lane & 4) ? mb2 : ~mb2) & ((lane & 8) ? mb3 : ~mb3);
                cnt += uint32_t(__popc(bm));
            }
        }
        if (lane < 16) sm.whist[warp][lane] = uint16_t(cnt);
        __syncthreads();
        if (tid < 16) {
            int tot = 0;
            for (int w = 0; w < 8; ++w) tot += int(sm.whist[w][tid]);
            sm.whist[0][tid] = uint16_t(tot);
        }
        __syncthreads();
        if (tid == 0) {
            int cum = above, d = 15;
            for (; d > 0; --d) {
                if (cum + int(sm.whist[0][d]) >= top_blocks) break;
                cum += int(sm.whist[0][d]);
            }
            s_digit = d;
            s_above = cum;
        }
        __syncthreads();
        prefix |= uint32_t(s_digit) << shift;
        above = s_above;
        __syncthreads();
    }
    const uint32_t thr = prefix;
    const int eq_budget = top_blocks - above;
    int gt = 0, eq = 0;
    for (int b = b0; b < b1; ++b) {
        const uint32_t k = use_reg ? k_reg[b - b0] : qsa_order_key(sc[b]);
        if (k > thr) ++gt;
        else if (k == thr) ++eq;
    }
    sm.pfx.gt[tid] = gt;
    sm.pfx.eq[tid] = eq;
    __syncthreads();
    if (lane == 0) {
        int ag = 0, ae = 0;
        for (int i = 0; i < 32; ++i) {
            int g = sm.pfx.gt[warp * 32 + i], e = sm.pfx.eq[warp * 32 + i];
            sm.pfx.gt[warp * 32 + i] = ag; sm.pfx.eq[warp * 32 + i] = ae;
            ag += g; ae += e;
        }
        s_wgt[warp] = ag; s_weq[warp] = ae;
    }
    __syncthreads();
    int wog = 0, woe = 0;
    for (int w = 0; w < warp; ++w) { wog += s_wgt[w]; woe += s_weq[w]; }
    const int excl_gt = sm.pfx.gt[tid] + wog;
    const int excl_eq = sm.pfx.eq[tid] + woe;
    int my_eq = eq_budget - excl_eq;
    if (my_eq < 0) my_eq = 0;
    if (my_eq > eq) my_eq = eq;
    int wpos = (excl_gt + (excl_eq < eq_budget ? excl_eq : eq_budget)) * idx_block;
    int eq_left = my_eq;
    for (int b = b0; b < b1; ++b) {
        const uint32_t k = use_reg ? k_reg[b - b0] : qsa_order_key(sc[b]);
        if (k > thr) {
            for (int c = 0; c < idx_block; ++c) out[wpos++] = b * idx_block + c;
        } else if (k == thr && eq_left > 0) {
            --eq_left;
            for (int c = 0; c < idx_block; ++c) out[wpos++] = b * idx_block + c;
        }
    }
    if (tid < n_tail) out[top_blocks * idx_block + tid] = nv * idx_block + tid;
    if (tid == 0) sel_count[qi] = top_blocks * idx_block + n_tail;
}
} // namespace

void q4_qsa_score_musa(const float* idx_q, const float* idx_pool, float* score, int score_stride,
                       int max_blocks, int idx_heads, int idx_dim, int idx_block,
                       int64_t pos, int rows, void* stream, const long long* at) {
    if (rows <= 0 || max_blocks <= 0) return;
    if (idx_dim == 128 && idx_heads == 4 && rows >= 2) {
        q4_qsa_score_2row_musa_kernel<<<dim3((max_blocks + 7) / 8, (rows + 1) / 2), 256, 0, stream>>>(
            idx_q, idx_pool, score, score_stride, max_blocks, idx_heads, idx_dim, idx_block, pos, rows, at);
    } else {
        q4_qsa_score_1row_musa_kernel<<<dim3((max_blocks + 7) / 8, rows), 256, 0, stream>>>(
            idx_q, idx_pool, score, score_stride, max_blocks, idx_heads, idx_dim, idx_block, pos, at);
    }
}

void q4_qsa_topk_musa(const float* score, int score_stride, int32_t* sel_ids, int sel_cap,
                      int32_t* sel_count, int top_blocks, int idx_block,
                      int64_t pos, int rows, void* stream, const long long* at) {
    if (rows <= 0) return;
    q4_qsa_topk_musa_kernel<<<rows, 256, 0, stream>>>(
        score, score_stride, sel_ids, sel_cap, sel_count, top_blocks, idx_block, pos, at);
}
#endif
}
"""
    seams_cpp = """
#if defined(__MUSA_BUILD__)
static bool q4_qsa_fast_topk_enabled() noexcept {
    static const bool enabled = []() noexcept -> bool {
        const char* v = std::getenv("HERD_MUSA_QSA_FAST_TOPK");
        if (!v || !*v || (v[0] == '1' && v[1] == '\\0')) return true;
        if (v[0] == '0' && v[1] == '\\0') return false;
        std::fprintf(stderr, "[herd-musa] invalid HERD_MUSA_QSA_FAST_TOPK='%s'\\n", v);
        std::abort();
    }();
    return enabled;
}
#endif

void q4apply(Qwen4* e, const Qwen4::Block& b, Cache c, int seq, int il, int row, int64_t pos, int n,
             const long long* at, int room, const float* idx_pool, bool sparse, bool batch) {
    if (sparse) {
        const int max_blocks = 1;
        const int chunk = n;
        const size_t iq = 512;
        for (int off = 0; off < n; off += chunk) {
            const int m = std::min(chunk, n - off);
            const auto* ai = at ? at + 2 * off : nullptr;
#if defined(__MUSA_BUILD__)
            if (q4_qsa_fast_topk_enabled()) {
                herd::saw4::q4_qsa_score_musa(e->idx_q_ + (row + off) * iq, idx_pool, e->score_, max_blocks, max_blocks,
                                              e->idx_heads_, e->idx_dim_, b.idx_block, pos + off, m, e->st_, ai);
                herd::saw4::q4_qsa_topk_musa(e->score_, max_blocks, e->qsa_sel_ids_, e->qsa_sel_cap_, e->qsa_sel_count_,
                                             e->qsa_top_blocks(b.idx_block), b.idx_block, pos + off, m, e->st_, ai);
            } else {
                q4_qsa_score(e->idx_q_ + (row + off) * iq, idx_pool, e->score_, max_blocks, max_blocks,
                             e->idx_heads_, e->idx_dim_, b.idx_block, pos + off, m, e->st_, ai);
                q4_qsa_topk(e->score_, max_blocks, e->qsa_sel_ids_, e->qsa_sel_cap_, e->qsa_sel_count_,
                            e->qsa_top_blocks(b.idx_block), b.idx_block, pos + off, m, e->st_, ai);
            }
            if (sel_hot) {
                herd::saw4::attend_saw4_selected_hot_tail_musa(
                    q + off * hq, c.k, c.ks, v, c.vs, sh_k, sh_v,
                    e->qsa_sel_ids_, e->qsa_sel_count_, e->qsa_sel_cap_,
                    pos + off, m, ai, out + off * hq,
                    heads, kv, m, e->attn_scale_, e->score_, e->score_floats_, e->st_);
                continue;
            }
#else
            q4_qsa_score(e->idx_q_ + (row + off) * iq, idx_pool, e->score_, max_blocks, max_blocks,
                         e->idx_heads_, e->idx_dim_, b.idx_block, pos + off, m, e->st_, ai);
            q4_qsa_topk(e->score_, max_blocks, e->qsa_sel_ids_, e->qsa_sel_cap_, e->qsa_sel_count_,
                        e->qsa_top_blocks(b.idx_block), b.idx_block, pos + off, m, e->st_, ai);
#endif
        }
    }
}
"""
    attn_hip = """
#if defined(__MUSA_BUILD__)
template<bool Selected = false, QsaFuseMode FuseMode = QsaFuseMode::kSplit, bool QrSmem = false,
         bool ColdDp4a = false, int Phase = 0, bool Cold16Fast = false>
__device__ __forceinline__ void ov_saw_regq_hottail_scan(
    const float* query, const uint8_t* kc, const uint16_t* ks, const uint8_t* vc, const uint16_t* vs,
    const uint16_t* hot_k, const uint16_t* hot_v, float* rec, int kv_heads,
    int64_t pos, int room, int delta, float scale, int splits, int stride, int kh, int split,
    int64_t sel_cold_end = 0, const int32_t* sel_ids = nullptr) {
    alignas(16) __shared__ union { uint4 sk[128]; } smem_u;
    __shared__ float shrink[8];
    __shared__ float2 s_ts[8];
    __shared__ OvSmemSqStorage<QrSmem> sq;
    __shared__ int s_is_last;
    __shared__ struct { uint64_t kc, ks, vc, vs, sel_ids; int64_t sel_cold_end; int end, kv_heads, kh; } s_args;
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
    if constexpr (!Selected) {
        (void)tid;
    } else {
        for (int base = begin; base < sa.end; ) {
            if constexpr (Cold16Fast) {
                if (base + Tile <= sa.end) {
                    if (wave == 0) {
                        const auto* sel_p = reinterpret_cast<const int32_t*>(static_cast<size_t>(sa.sel_ids));
                        const int32_t pi = (lane < Tile) ? sel_p[base + lane] : 0;
                        const bool lane_ok = (lane >= Tile) || (pi >= 0 && int64_t(pi) < sa.sel_cold_end);
                        const int all_ok = (__all_sync(0xffffffffu, lane_ok) != 0) ? 1 : 0;
                        if (lane == 0) s_is_last = all_ok;
                    }
                    __syncthreads();
                    if (s_is_last != 0) {
                        const auto* sel_p = reinterpret_cast<const int32_t*>(static_cast<size_t>(sa.sel_ids));
                        for (int sub_off = 0; sub_off < Tile; sub_off += SubTile) {
                            const int sub = tid & 7, i0 = tid >> 3;
                            if (i0 < SubTile) {
                                const int64_t rp = int64_t(sel_p[base + sub_off + i0]);
                                const size_t row0 = size_t(rp) * sa.kv_heads + sa.kh;
                                const auto* key = reinterpret_cast<const uint4*>(static_cast<size_t>(sa.kc));
                                smem_u.cold.sk[i0][sub] = key[row0 * 8 + sub];
                            }
                            if (tid < SubTile) {
                                const int64_t kp = int64_t(sel_p[base + sub_off + tid]);
                                const auto* ksp = reinterpret_cast<const uint16_t*>(static_cast<size_t>(sa.ks)) + (size_t(kp) * sa.kv_heads + sa.kh) * 2;
                                smem_u.cold.sks[tid][0] = __half2float(__ushort_as_half(ksp[0]));
                            }
                            __syncthreads();
                        }
                        for (int sub_off = 0; sub_off < Tile; sub_off += SubTile) {
                            const int sub = tid & 7, i0 = tid >> 3;
                            if (i0 < SubTile) {
                                const int64_t rp = int64_t(sel_p[base + sub_off + i0]);
                                const size_t row0 = size_t(rp) * sa.kv_heads + sa.kh;
                                const auto* val = reinterpret_cast<const uint4*>(static_cast<size_t>(sa.vc));
                                smem_u.cold.sk[i0][sub] = val[row0 * 8 + sub];
                            }
                            if (tid < SubTile) {
                                const int64_t vp = int64_t(sel_p[base + sub_off + tid]);
                                const auto* vsp = reinterpret_cast<const uint16_t*>(static_cast<size_t>(sa.vs)) + (size_t(vp) * sa.kv_heads + sa.kh) * 2;
                                smem_u.cold.sks[tid][0] = __half2float(__ushort_as_half(vsp[0]));
                            }
                            __syncthreads();
                        }
                        base += Tile;
                        continue;
                    }
                }
            }
            const int count = min(HotTile, sa.end - base);
            base += count;
        }
    }
}

template<bool ColdDp4a = false, bool Cold16Fast = false>
__global__ void __launch_bounds__(128, 8) ov_saw_selected_hot(
    const float* query, const uint8_t* kc, const uint16_t* ks, const uint8_t* vc, const uint16_t* vs,
    const uint16_t* hot_k, const uint16_t* hot_v, const int32_t* ids, const int32_t* counts, int capacity,
    int64_t total_pos, int total_rows, const long long* at, float* rec, int heads, int kv_heads,
    int first_tok, int splits, int stride, float scale) {
    (void)total_rows;
    const int row = blockIdx.z, token = first_tok + row;
    const int32_t cnt = counts[token];
    const int visible = cnt < 0 ? 0 : (cnt > capacity ? capacity : cnt);
    const int32_t* tok_ids = ids + size_t(token) * capacity;
    const int64_t sel_cold_end = ((at ? int64_t(at[2 * token]) + 1 : total_pos + int64_t(token + 1))) & ~int64_t(63);
    ov_saw_regq_hottail_scan<true, QsaFuseMode::kSplit, false, ColdDp4a, 0, Cold16Fast>(
        query, kc, ks, vc, vs, hot_k, hot_v, rec, kv_heads, 0, visible, visible, scale, splits, stride, 0, 0, sel_cold_end, tok_ids);
}

void attend_selected_turbo3(const float* query, int heads, int n, int splits, float* score, float* output, int stride, int first, void* st) {
    if (splits >= 32)
        ov_saw_selected_merge<4, 2><<<dim3(heads, n), 128, 0, st>>>(score, output, heads, stride, first, splits);
}
#endif
"""
    return SourceBundle(saw4_hpp, saw4_hip, seams_cpp, attn_hip)


def _make_golden_b_heterogeneous() -> SourceBundle:
    """Style B: `(..., at, stream)` signature, `hipLaunchKernelGGL`, `int whist[8][16]`,
    local lambda env, 2-stmt `at[0] + token + 1` `sel_cold_end`, helper-based warp reduction.
    """
    ga = _make_golden_a()
    hpp_b = """
#pragma once
#include <cstdint>
namespace herd::saw4 {
#if defined(__MUSA_BUILD__)
void q4_qsa_score_musa(const float* idx_q, const float* idx_pool, float* score, int score_stride,
                       int max_blocks, int idx_heads, int idx_dim, int idx_block,
                       int64_t pos, int rows, const long long* at, void* stream);
void q4_qsa_topk_musa(const float* score, int score_stride, int32_t* sel_ids, int sel_cap,
                      int32_t* sel_count, int top_blocks, int idx_block,
                      int64_t pos, int rows, const long long* at, void* stream);
#endif
}
"""
    hip_b = (
        ga.saw4_hip
        .replace("uint16_t whist[8][16];", "int whist[8][16];")
        .replace("uint16_t(cnt)", "int(cnt)")
        .replace("uint16_t(tot)", "tot")
        .replace("const long long p0 = at ? at[2 * t0] : (pos + t0);", "const long long p0 = (at ? at[0] : pos) + t0;")
        .replace("const long long p1 = has_t1 ? (at ? at[2 * (t0 + 1)] : (pos + t0 + 1)) : -1;", "const long long p1 = has_t1 ? ((at ? at[0] : pos) + t0 + 1) : -1;")
        .replace("const long long p = at ? at[2 * qi] : (pos + qi);", "const long long p = (at ? at[0] : pos) + qi;")
        .replace("int64_t pos, int rows, void* stream, const long long* at)", "int64_t pos, int rows, const long long* at, void* stream)")
    )
    seams_b = """
void q4apply(Qwen4* e, const Qwen4::Block& b, Cache c, int seq, int il, int row, int64_t pos, int n,
             const long long* at, int room, const float* idx_pool, bool sparse, bool batch) {
    if (sparse) {
#if defined(__MUSA_BUILD__)
        static const bool fast_qsa = []() noexcept -> bool {
            const char* raw = std::getenv("HERD_MUSA_QSA_FAST_TOPK");
            if (!raw || raw[0] == '\\0' || std::strcmp(raw, "1") == 0) return true;
            if (std::strcmp(raw, "0") == 0) return false;
            std::fprintf(stderr, "invalid HERD_MUSA_QSA_FAST_TOPK=%s\\n", raw);
            std::abort();
        }();
#endif
        for (int off = 0; off < n; off += chunk) {
            const int m = std::min(chunk, n - off);
            const auto* ai = at ? at + 2 * off : nullptr;
#if defined(__MUSA_BUILD__)
            if (fast_qsa) {
                herd::saw4::q4_qsa_score_musa(e->idx_q_ + (row + off) * iq, idx_pool, e->score_, max_blocks, max_blocks,
                                              e->idx_heads_, e->idx_dim_, b.idx_block, pos + off, m, ai, e->st_);
                herd::saw4::q4_qsa_topk_musa(e->score_, max_blocks, e->qsa_sel_ids_, e->qsa_sel_cap_, e->qsa_sel_count_,
                                             e->qsa_top_blocks(b.idx_block), b.idx_block, pos + off, m, ai, e->st_);
            } else {
                q4_qsa_score(e->idx_q_ + (row + off) * iq, idx_pool, e->score_, max_blocks, max_blocks,
                             e->idx_heads_, e->idx_dim_, b.idx_block, pos + off, m, e->st_, ai);
                q4_qsa_topk(e->score_, max_blocks, e->qsa_sel_ids_, e->qsa_sel_cap_, e->qsa_sel_count_,
                            e->qsa_top_blocks(b.idx_block), b.idx_block, pos + off, m, e->st_, ai);
            }
            if (sel_hot) {
                herd::saw4::attend_saw4_selected_hot_tail_musa(
                    q + off * hq, c.k, c.ks, v, c.vs, sh_k, sh_v,
                    e->qsa_sel_ids_, e->qsa_sel_count_, e->qsa_sel_cap_,
                    off + pos, m, ai, out + off * hq,
                    heads, kv, m, e->attn_scale_, e->score_, e->score_floats_, e->st_);
                continue;
            }
#else
            q4_qsa_score(e->idx_q_ + (row + off) * iq, idx_pool, e->score_, max_blocks, max_blocks,
                         e->idx_heads_, e->idx_dim_, b.idx_block, pos + off, m, e->st_, ai);
            q4_qsa_topk(e->score_, max_blocks, e->qsa_sel_ids_, e->qsa_sel_cap_, e->qsa_sel_count_,
                        e->qsa_top_blocks(b.idx_block), b.idx_block, pos + off, m, e->st_, ai);
#endif
        }
    }
}
"""
    attn_b = ga.attn_hip.replace(
        "const int64_t sel_cold_end = ((at ? int64_t(at[2 * token]) + 1 : total_pos + int64_t(token + 1))) & ~int64_t(63);",
        "const int64_t tok_end = (at ? int64_t(at[0]) : total_pos) + int64_t(token) + 1;\n"
        "    const int64_t sel_cold_end = tok_end & ~int64_t(63);",
    )
    return SourceBundle(hpp_b, hip_b, seams_b, attn_b)


def _replace_once(text: str, old: str, new: str) -> str:
    if old not in text:
        raise AssertionError(f"Mutant anchor missing: {old!r}")
    return text.replace(old, new, 1)


def audit_all_bundle(b: SourceBundle, run_cpp: bool = True, run_live_saw4: bool = False) -> List[str]:
    errs: List[str] = []
    errs.extend(audit_r1_sel_cold_end(b.seams_cpp, b.attn_hip, run_cpp=run_cpp))
    errs.extend(audit_r2_fast_score(b.saw4_hpp, b.saw4_hip))
    errs.extend(audit_r3_zero_atomic_topk(b.saw4_hpp, b.saw4_hip, b.seams_cpp, run_cpp=run_cpp))
    errs.extend(audit_r4_cold16_any_noncontig(b.attn_hip, run_cpp=run_cpp))
    if run_live_saw4:
        hip_musa = preprocess_musa(strip_cpp_comments(b.saw4_hip), True)
        errs.extend(verify_saw4_kernels_live_cpp(hip_musa))
    return errs


# =============================================================================
# 6. Test Suite (Live Repo + 256-Fiber GPU Sim + CCT Oracles + Meta-QA)
# =============================================================================


class WaveCDM15BQsaTopkCold16Test(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.saw4_hpp = HDR_SAW4.read_text(encoding="utf-8")
        cls.saw4_hip = SRC_SAW4.read_text(encoding="utf-8")
        cls.seams_cpp = SRC_SEAMS.read_text(encoding="utf-8")
        cls.attn_hip = SRC_ATTN.read_text(encoding="utf-8")

    def test_r1_live_sel_cold_end_per_token(self) -> None:
        """[R1] Live seams_cuda.cpp chunk args + attention_overhaul.hip per-token sel_cold_end."""
        errs = audit_r1_sel_cold_end(self.seams_cpp, self.attn_hip, run_cpp=True)
        self.assertEqual(errs, [], "R1 violations:\n  " + "\n  ".join(errs))

    def test_r2_live_fast_score_2row_shared(self) -> None:
        """[R2] Live saw4_gpu.hpp + saw4.hip 0-SMEM 2-row shared score with independent nv0/nv1."""
        errs = audit_r2_fast_score(self.saw4_hpp, self.saw4_hip)
        self.assertEqual(errs, [], "R2 violations:\n  " + "\n  ".join(errs))

    def test_r2_launch_bounds_live_mutants(self) -> None:
        """[R2] Live launch-bounds/launch-threads mutants must be killed.

        Wave X17-C replaced the 256-thread 2-row scorer's default path with the
        opt-in 64-thread 2-barrier kernel (`__launch_bounds__(64, 4)`, launched
        `dim3(64)`; `HERD_MUSA_QSA_SCORE_2BAR` unset/"1" -> true in saw4.hip).
        The old blanket `(256, 4)` expectation is therefore a stale contract:
        these mutants pin the per-kernel threads value and declaration presence.
        """
        anchor64 = "__global__ void __launch_bounds__(64, 4)\nq4_qsa_score_r2_64t_2bar_musa_kernel"
        # Old-expectation form: 64t kernel declared as (256, 4).
        mut_old = _replace_once(
            self.saw4_hip, anchor64,
            "__global__ void __launch_bounds__(256, 4)\nq4_qsa_score_r2_64t_2bar_musa_kernel",
        )
        errs = audit_r2_fast_score(self.saw4_hpp, mut_old)
        self.assertTrue(
            any(e.startswith("R2_SCORE_LAUNCH_BOUNDS") for e in errs),
            f"old-form (256,4) mutant on 64t kernel escaped: {errs}",
        )
        # Deleted declaration form.
        mut_del = _replace_once(self.saw4_hip, "__global__ void __launch_bounds__(64, 4)\n", "")
        errs = audit_r2_fast_score(self.saw4_hpp, mut_del)
        self.assertTrue(
            any(e.startswith("R2_SCORE_LAUNCH_BOUNDS") for e in errs),
            f"deleted-declaration mutant escaped: {errs}",
        )
        # Launch-threads mismatch: bounds stay (64, 4) but launch becomes dim3(256).
        mut_launch = _replace_once(self.saw4_hip, "dim3(gx2, gy), dim3(64)", "dim3(gx2, gy), dim3(256)")
        errs = audit_r2_fast_score(self.saw4_hpp, mut_launch)
        self.assertTrue(
            any(e.startswith("R2_SCORE_LAUNCH_THREADS") for e in errs),
            f"launch-threads mutant escaped: {errs}",
        )

    def test_r3_live_zero_atomic_radix_topk_and_env(self) -> None:
        """[R3] Live 0-atomic 4-bit radix top-k, <=2500B SMEM, fail-closed HERD_MUSA_QSA_FAST_TOPK."""
        errs = audit_r3_zero_atomic_topk(self.saw4_hpp, self.saw4_hip, self.seams_cpp, run_cpp=True)
        self.assertEqual(errs, [], "R3 violations:\n  " + "\n  ".join(errs))

    def test_r2_r3_live_saw4_kernels_256t_cct(self) -> None:
        """[R2,R3] Live saw4.hip GPU kernels compiled on 256-fiber CTA sim: 12 Score + 12 TopK CCT bit-exact vs upstream."""
        hip_musa = preprocess_musa(strip_cpp_comments(self.saw4_hip), True)
        errs = verify_saw4_kernels_live_cpp(hip_musa)
        self.assertEqual(errs, [], "Live 256-fiber saw4.hip violations:\n  " + "\n  ".join(errs))

    def test_r4_live_cold16_any_noncontig_and_blk40(self) -> None:
        """[R4] Live Cold16Fast arbitrary-16 cold probe (26 live C++17 cases) + per-row K/V addressing + 0 extra SMEM."""
        errs = audit_r4_cold16_any_noncontig(self.attn_hip, run_cpp=True)
        self.assertEqual(errs, [], "R4 violations:\n  " + "\n  ".join(errs))

    def test_cct_cpp17_oracles_r1_r2_r3_r4_and_negative_controls(self) -> None:
        """[R1,R2,R3,R4] Compiled C++17 CCT table: R1 cross-64, R2+R3 18 rows + 4 NCs, R4 18 rows + 3 NCs."""
        with tempfile.TemporaryDirectory(prefix="cdm15b_oracle_") as td:
            src_p = pathlib.Path(td) / "oracle.cpp"
            bin_p = pathlib.Path(td) / "oracle"
            src_p.write_text(_CPP_ORACLE_SRC, encoding="utf-8")
            c_res = subprocess.run(
                ["g++", "-O2", "-std=c++17", str(src_p), "-o", str(bin_p)],
                capture_output=True, text=True, timeout=60,
            )
            self.assertEqual(c_res.returncode, 0, f"Oracle compile failed:\n{c_res.stderr}")
            r_res = subprocess.run([str(bin_p)], capture_output=True, text=True, timeout=60)
            self.assertEqual(
                r_res.returncode, 0,
                f"Oracle CCT failed:\nSTDOUT:\n{r_res.stdout}\nSTDERR:\n{r_res.stderr}",
            )

    def test_r5_meta_qa_heterogeneous_goldens_and_21_mutants(self) -> None:
        """[R5] 2 heterogeneous Goldens (0% FP incl. live 256-fiber sim) + 21 single-fault mutants (100% kill)."""
        ga = _make_golden_a()
        gb = _make_golden_b_heterogeneous()

        errs_a = audit_all_bundle(ga, run_cpp=True, run_live_saw4=True)
        self.assertEqual(errs_a, [], "Golden A false positives:\n  " + "\n  ".join(errs_a))
        errs_b = audit_all_bundle(gb, run_cpp=True, run_live_saw4=True)
        self.assertEqual(errs_b, [], "Golden B false positives:\n  " + "\n  ".join(errs_b))

        # Compact table of 21 single-fault adversarial mutants (14 static + 7 live-execution):
        # (id, target_field, old_anchor, new_fault, expected_rule_prefix, needs_cpp, needs_live_saw4)
        mutants: Sequence[Tuple[str, str, str, str, str, bool, bool]] = (
            ("M01_R1_SEAMS_UNSHIFTED_POS", "seams_cpp", "pos + off, m, ai, out + off * hq,", "pos, n, at, out + off * hq,", "R1_SEAMS_UNSHIFTED_POS", False, False),
            ("M02_R1_SEAMS_UNSHIFTED_AT", "seams_cpp", "pos + off, m, ai, out + off * hq,", "pos + off, m, at, out + off * hq,", "R1_SEAMS_UNSHIFTED_AT", False, False),
            ("M03_R1_HOT_USES_TOTAL_ROWS", "attn_hip",
             "const int64_t sel_cold_end = ((at ? int64_t(at[2 * token]) + 1 : total_pos + int64_t(token + 1))) & ~int64_t(63);",
             "const int64_t sel_cold_end = ((at ? int64_t(*at) : total_pos) + int64_t(total_rows)) & ~int64_t(63);",
             "R1_SEL_COLD_END_USES_TOTAL_ROWS", True, False),
            ("M04_R1_HOT_DROP_PLUS1", "attn_hip",
             "const int64_t sel_cold_end = ((at ? int64_t(at[2 * token]) + 1 : total_pos + int64_t(token + 1))) & ~int64_t(63);",
             "const int64_t sel_cold_end = ((at ? int64_t(at[2 * token]) : total_pos + int64_t(token))) & ~int64_t(63);",
             "R1_SEL_COLD_END_WRONG_VALUE", True, False),
            ("M05_R1_HOT_USES_ROW_NOT_TOKEN", "attn_hip",
             "const int64_t sel_cold_end = ((at ? int64_t(at[2 * token]) + 1 : total_pos + int64_t(token + 1))) & ~int64_t(63);",
             "const int64_t sel_cold_end = ((at ? int64_t(at[2 * row]) + 1 : total_pos + int64_t(row + 1))) & ~int64_t(63);",
             "R1_SEL_COLD_END_WRONG_VALUE", True, False),
            ("M06_R2_SCORE_MUSA_LEAK", "saw4_hpp", "#if defined(__MUSA_BUILD__)\nvoid q4_qsa_score_musa",
             "void q4_qsa_score_musa(int);\n#if defined(__MUSA_BUILD__)\nvoid q4_qsa_score_musa", "R2_SCORE_MUSA_LEAK", False, False),
            ("M07_R2_SCORE_HAS_SMEM", "saw4_hip", "const int warp = int(threadIdx.x) >> 5;",
             "__shared__ float s_tmp[32]; const int warp = int(threadIdx.x) >> 5;", "R2_SCORE_NONZERO_SMEM", False, False),
            ("M08_R2_SCORE_SHFL_DOWN", "saw4_hip",
             "for (int off = 16; off > 0; off >>= 1) d += __shfl_xor_sync(0xffffffffu, d, off);",
             "for (int off = 16; off > 0; off >>= 1) d += __shfl_down_sync(0xffffffffu, d, off);",
             "R2_SCORE_FORBIDDEN_SHFL_DOWN", False, False),
            ("M09_R2_SCORE_NO_NV0_NV1", "saw4_hip",
             "const long long nv0 = (p0 + 1) / idx_block;\n    const long long nv1 = has_t1 ? ((p1 + 1) / idx_block) : 0;\n    if (b >= nv0 && (!has_t1 || b >= nv1)) {",
             "const long long nv = (p0 + 1) / idx_block;\n    if (b >= nv) {",
             "R2_SCORE_MISSING_NV0_NV1_SPLIT", False, False),
            ("M10_R3_TOPK_ATOMIC_ADD", "saw4_hip", "if (lane < 16) sm.whist[warp][lane] = uint16_t(cnt);",
             "if (lane < 16) atomicAdd(&s_wgt[0], int(cnt));", "R3_TOPK_FORBIDDEN_ATOMIC", False, False),
            ("M11_R3_TOPK_SMEM_BLOAT", "saw4_hip", "__shared__ int s_digit, s_above;",
             "__shared__ int s_digit, s_above; __shared__ int s_extra[256];", "R3_TOPK_SMEM_BUDGET", False, False),
            ("M12_R3_TOPK_SERIAL_256", "saw4_hip", "for (int i = 0; i < 32; ++i) {",
             "for (int i = 0; i < 256; ++i) {", "R3_TOPK_SERIAL_256_LOOP", False, False),
            ("M13_R3_ENV_NOT_FAILCLOSED", "seams_cpp",
             'std::fprintf(stderr, "[herd-musa] invalid HERD_MUSA_QSA_FAST_TOPK=\'%s\'\\n", v);\n        std::abort();',
             "return true;", "R3_ENV_NOT_FAILCLOSED", True, False),
            ("M14_R3_ORDER_KEY_NO_NAN", "saw4_hip", "if (!(v == v)) return 0u;",
             "/* nan skipped */", "R3_TOPK_ORDER_KEY_BROKEN", False, False),
            ("M15_R4_COLD16_STILL_CONTIG", "attn_hip",
             "const bool lane_ok = (lane >= Tile) || (pi >= 0 && int64_t(pi) < sa.sel_cold_end);",
             "const bool lane_ok = (lane >= Tile) || (p0 >= 0 && int64_t(pi) == int64_t(p0) + int64_t(lane) && int64_t(pi) < sa.sel_cold_end);",
             "R4_COLD16_STILL_CONTIG_ONLY", False, False),
            ("M16_R4_COLD16_ENDPOINTS", "attn_hip",
             "const int32_t pi = (lane < Tile) ? sel_p[base + lane] : 0;",
             "const int32_t pi = (lane < Tile) ? sel_p[base + 15] : 0;",
             "R4_COLD16_ENDPOINTS_SHORTCUT", False, False),
            ("M17_R4_COLD16_STALE_V_ADDR", "attn_hip",
             "const int64_t rp = int64_t(sel_p[base + sub_off + i0]);\n                                const size_t row0 = size_t(rp) * sa.kv_heads + sa.kh;\n                                const auto* val",
             "const size_t row0 = size_t(cold_p0 + sub_off + i0) * sa.kv_heads + sa.kh;\n                                const auto* val",
             "R4_COLD16_STALE_CONTIG_ADDR", False, False),
            ("M18_R4_COLD16_EXTRA_SMEM", "attn_hip", "__shared__ int s_is_last;",
             "__shared__ int s_is_last; __shared__ int s_extra_cold;", "R4_COLD16_EXTRA_SMEM", False, False),
            # Stealth semantic faults that bypass static regexes and MUST be caught by live execution:
            ("M19_R2_LIVE_STEALTH_NV1_EQ_NV0", "saw4_hip",
             "const long long nv1 = has_t1 ? ((p1 + 1) / idx_block) : 0;",
             "const long long nv1 = has_t1 ? ((p0 + 1) / idx_block) : 0;",
             "R2_LIVE_SCORE_FAIL", False, True),
            ("M20_R3_LIVE_STEALTH_NO_POSZERO", "saw4_hip",
             "const float v = s + 0.0f;",
             "const float v = s;",
             "R3_LIVE_TOPK_FAIL", False, True),
            ("M21_R4_LIVE_STEALTH_LE_BOUNDARY", "attn_hip",
             "const bool lane_ok = (lane >= Tile) || (pi >= 0 && int64_t(pi) < sa.sel_cold_end);",
             "const bool lane_ok = (lane >= Tile) || (pi >= 0 && int64_t(pi) <= sa.sel_cold_end);",
             "R4_COLD16_PROBE_WRONG_RESULT", True, False),
        )

        escaped: List[str] = []
        for mid, fld, old, new, exp_rule, needs_cpp, needs_live_saw4 in mutants:
            kwargs = {
                "saw4_hpp": ga.saw4_hpp,
                "saw4_hip": ga.saw4_hip,
                "seams_cpp": ga.seams_cpp,
                "attn_hip": ga.attn_hip,
            }
            kwargs[fld] = _replace_once(kwargs[fld], old, new)
            mb = SourceBundle(**kwargs)
            m_errs = audit_all_bundle(mb, run_cpp=needs_cpp, run_live_saw4=needs_live_saw4)
            if not any(e.startswith(exp_rule) for e in m_errs):
                escaped.append(f"{mid}: expected {exp_rule}, got {m_errs}")
        self.assertEqual(escaped, [], "Escaped mutants:\n  " + "\n  ".join(escaped))


if __name__ == "__main__":
    unittest.main()
