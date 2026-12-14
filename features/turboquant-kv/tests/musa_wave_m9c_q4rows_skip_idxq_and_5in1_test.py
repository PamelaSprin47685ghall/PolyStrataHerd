#!/usr/bin/env python3
"""Wave M9-C Adversarial QA Suite:
  - M9-C1: Early `any_sparse` scan in `q4rows` & skip 10-layer `idx_q_proj` when `!any_sparse`
           (both 4-matrix `lin_mixed` for n<=2 AND `!rows_idx_done` `e->lin(b.idx_k_proj, ...)` for n>=3).
  - M9-C2: 0-LMEM `q4_prep_5in1_rows_host4_musa_kernel` + `q4_prep_5in1_rows_host_musa` (<=4 rows/chunk,
           zero cross-chunk same-seq pair split) + non-graph `q4rows` safe wiring.

Pure Python stdlib; runnable via `python3` or `pytest`/`unittest`.
Structure:
  1. Ordered requirements (R1..R7) & shared lexical/structural C++/HIP auditor.
  2. Exhaustive behavioral oracle for B=1..8 mixed wlens in {1,2} (all 87 partitions) + naive counterexamples.
  3. Algorithm-G Constrained Combinatorial Testing (CCT) table with compact outcome signatures.
  4. Closed-loop Meta-QA: 2 heterogeneous Golden styles (0 FP) + 20 targeted mutants (100% kill).
  5. Live repository contract tests (M9-C1 & M9-C2).
"""

from __future__ import annotations

import re
import sys
import unittest
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[3]
SAW4_HPP = REPO_ROOT / "features/turboquant-kv/include/saw4_gpu.hpp"
SAW4_HIP = REPO_ROOT / "features/turboquant-kv/src/saw4.hip"
SEAMS_CPP = REPO_ROOT / "features/turboquant-kv/src/seams_cuda.cpp"

# Ordered requirement catalog (precedence matches control-flow order in q4rows + saw4).
REQUIREMENTS: Tuple[str, ...] = (
    "R1_EARLY_SPARSE_SCAN",
    "R2_SKIP_IDXQ_ON_DENSE",
    "R3_HPP_MUSA_DECL",
    "R4_HOST4_KERNEL_0LMEM",
    "R5_HOST_CHUNK_NO_SPLIT",
    "R6_NONGRAPH_5IN1_SAFE_GATE",
    "R7_NO_DUP_AND_CLEAN_FALLBACK",
)


@dataclass(frozen=True)
class Violation:
    req: str
    code: str
    detail: str


# =============================================================================
# 1. Shared Lexical / Structural C++ & HIP Helpers
# =============================================================================


def strip_comments(src: str) -> str:
    """Replace C/C++ comments with spaces while preserving line count & string literals."""
    out: List[str] = []
    i, n = 0, len(src)
    while i < n:
        ch = src[i]
        if ch in ('"', "'"):
            quote = ch
            out.append(ch)
            i += 1
            while i < n:
                c = src[i]
                out.append(c)
                i += 1
                if c == "\\" and i < n:
                    out.append(src[i])
                    i += 1
                elif c == quote:
                    break
            continue
        if ch == "/" and i + 1 < n and src[i + 1] == "/":
            while i < n and src[i] != "\n":
                out.append(" ")
                i += 1
            continue
        if ch == "/" and i + 1 < n and src[i + 1] == "*":
            out.append("  ")
            i += 2
            while i + 1 < n and not (src[i] == "*" and src[i + 1] == "/"):
                out.append("\n" if src[i] == "\n" else " ")
                i += 1
            if i + 1 < n:
                out.append("  ")
                i += 2
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def find_matching_delim(src: str, open_idx: int, open_ch: str, close_ch: str) -> int:
    """Return index of matching closing delimiter (skipping string/char literals), or -1."""
    depth = 0
    i, n = open_idx, len(src)
    while i < n:
        ch = src[i]
        if ch in ('"', "'"):
            quote = ch
            i += 1
            while i < n:
                c = src[i]
                i += 1
                if c == "\\" and i < n:
                    i += 1
                elif c == quote:
                    break
            continue
        if ch == open_ch:
            depth += 1
        elif ch == close_ch:
            depth -= 1
            if depth == 0:
                return i
        i += 1
    return -1


def extract_function(src: str, name: str) -> Optional[Tuple[int, str, str]]:
    """Return (def_start_idx, params_str, body_str) for function definition `name(...) { ... }`."""
    pat = re.compile(rf"\b{re.escape(name)}\s*\(")
    for m in pat.finditer(src):
        # Skip calls preceded by `.`, `->`, `::` when looking for definitions (allow `herd::saw4::name` only if followed by `{`).
        open_p = m.end() - 1
        close_p = find_matching_delim(src, open_p, "(", ")")
        if close_p < 0:
            continue
        # Skip trailing qualifiers (const, noexcept, etc.) until `{` or `;`
        j = close_p + 1
        while j < len(src) and src[j] in " \t\r\n":
            j += 1
        if j < len(src) and src[j] == "{":
            close_b = find_matching_delim(src, j, "{", "}")
            if close_b > j:
                return (m.start(), src[open_p + 1 : close_p], src[j : close_b + 1])
    return None


def find_musa_guard_spans(src: str) -> List[Tuple[int, int]]:
    """Return [(start, end), ...] char spans strictly inside `#if defined(__MUSA_BUILD__)` active branches."""
    spans: List[Tuple[int, int]] = []
    # Stack frames: [is_musa_cond, active_start_or_None]
    stack: List[List[object]] = []
    pos = 0
    for line in src.splitlines(keepends=True):
        s = line.lstrip()
        if s.startswith("#"):
            m_if = re.match(r"#\s*(if|ifdef|ifndef)\b(.*)", s)
            m_elif = re.match(r"#\s*elif\b(.*)", s)
            m_else = re.match(r"#\s*else\b", s)
            m_end = re.match(r"#\s*endif\b", s)
            if m_if:
                kw, expr = m_if.group(1), m_if.group(2)
                is_musa = (
                    (kw == "ifdef" and "__MUSA_BUILD__" in expr)
                    or (
                        kw == "if"
                        and re.search(r"defined\s*\(\s*__MUSA_BUILD__\s*\)|defined\s+__MUSA_BUILD__\b", expr)
                        and not re.search(r"!\s*defined\s*\(\s*__MUSA_BUILD__\s*\)", expr)
                    )
                )
                stack.append([is_musa, pos + len(line) if is_musa else None])
            elif m_elif and stack:
                frame = stack[-1]
                if frame[1] is not None:
                    spans.append((int(frame[1]), pos))
                    frame[1] = None
                expr = m_elif.group(1)
                is_musa = bool(
                    re.search(r"defined\s*\(\s*__MUSA_BUILD__\s*\)|defined\s+__MUSA_BUILD__\b", expr)
                    and not re.search(r"!\s*defined\s*\(\s*__MUSA_BUILD__\s*\)", expr)
                )
                frame[0] = is_musa
                frame[1] = pos + len(line) if is_musa else None
            elif m_else and stack:
                frame = stack[-1]
                if frame[1] is not None:
                    spans.append((int(frame[1]), pos))
                    frame[1] = None
                frame[0] = False
            elif m_end and stack:
                frame = stack.pop()
                if frame[1] is not None:
                    spans.append((int(frame[1]), pos))
        pos += len(line)
    return spans


def in_any_span(idx: int, spans: Sequence[Tuple[int, int]]) -> bool:
    return any(lo <= idx < hi for lo, hi in spans)


def skip_ws_and_pp(src: str, idx: int) -> int:
    """Advance past whitespace and whole C preprocessor directive lines (`#...`)."""
    n = len(src)
    while idx < n:
        while idx < n and src[idx] in " \t\r\n":
            idx += 1
        if idx < n and src[idx] == "#":
            # Skip to end of directive (respecting backslash line continuations)
            while idx < n:
                nl = src.find("\n", idx)
                if nl < 0:
                    return n
                line_end = nl - 1
                while line_end >= idx and src[line_end] in " \t\r":
                    line_end -= 1
                idx = nl + 1
                if line_end < 0 or src[line_end] != "\\":
                    break
            continue
        break
    return idx


def find_stmt_or_block_end(body: str, start_after_cond: int) -> int:
    """Given index right after `if (...)`, return end index of the controlled block or single statement."""
    j = skip_ws_and_pp(body, start_after_cond)
    n = len(body)
    if j >= n:
        return n
    if body[j] == "{":
        end_b = find_matching_delim(body, j, "{", "}")
        return (end_b + 1) if end_b >= 0 else n
    # Single statement ending at `;` (ignoring nested parens/strings/preprocessor lines)
    depth = 0
    while j < n:
        if body[j] == "#" and (j == 0 or body[j - 1] == "\n"):
            j = skip_ws_and_pp(body, j)
            continue
        ch = body[j]
        if ch in ('"', "'"):
            q = ch
            j += 1
            while j < n:
                c = body[j]
                j += 1
                if c == "\\" and j < n:
                    j += 1
                elif c == q:
                    break
            continue
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth = max(0, depth - 1)
        elif ch == ";" and depth == 0:
            return j + 1
        j += 1
    return n


def iter_if_statements(body: str) -> List[Tuple[int, str, int, int, Optional[Tuple[int, int]]]]:
    """Return list of (if_start, cond_str, then_start, then_end, else_span_or_None)."""
    results: List[Tuple[int, str, int, int, Optional[Tuple[int, int]]]] = []
    for m in re.finditer(r"\bif\s*\(", body):
        # Skip `#if`
        if m.start() > 0 and body[m.start() - 1] == "#":
            continue
        open_p = m.end() - 1
        close_p = find_matching_delim(body, open_p, "(", ")")
        if close_p < 0:
            continue
        cond = body[open_p + 1 : close_p]
        then_start = close_p + 1
        then_end = find_stmt_or_block_end(body, then_start)
        # Check optional `else` (skipping interleaved `#if/#else/#endif` lines)
        j = skip_ws_and_pp(body, then_end)
        else_span: Optional[Tuple[int, int]] = None
        if body[j : j + 4] == "else" and (j + 4 >= len(body) or not (body[j + 4].isalnum() or body[j + 4] == "_")):
            k = skip_ws_and_pp(body, j + 4)
            if body[k : k + 2] == "if" and k + 2 < len(body) and not (body[k + 2].isalnum() or body[k + 2] == "_"):
                # Chained else-if (possibly spanning multiple `else if ... else ...` arms)
                p_open = body.find("(", k + 2)
                if p_open >= 0:
                    p_close = find_matching_delim(body, p_open, "(", ")")
                    if p_close >= 0:
                        else_end = find_stmt_or_block_end(body, p_close + 1)
                        # Extend across any subsequent chained `else` belonging to this `else if`
                        while True:
                            nxt = skip_ws_and_pp(body, else_end)
                            if body[nxt : nxt + 4] == "else" and (
                                nxt + 4 >= len(body) or not (body[nxt + 4].isalnum() or body[nxt + 4] == "_")
                            ):
                                nk = skip_ws_and_pp(body, nxt + 4)
                                if body[nk : nk + 2] == "if" and nk + 2 < len(body) and not (body[nk + 2].isalnum() or body[nk + 2] == "_"):
                                    po = body.find("(", nk + 2)
                                    pc = find_matching_delim(body, po, "(", ")") if po >= 0 else -1
                                    if pc >= 0:
                                        else_end = find_stmt_or_block_end(body, pc + 1)
                                        continue
                                else:
                                    else_end = find_stmt_or_block_end(body, nk)
                            break
                        else_span = (k, else_end)
            else:
                else_end = find_stmt_or_block_end(body, k)
                else_span = (k, else_end)
        results.append((m.start(), cond, then_start, then_end, else_span))
    return results


def pos_guarded_by(
    ifs: Sequence[Tuple[int, str, int, int, Optional[Tuple[int, int]]]],
    idx: int,
    then_pred: Callable[[str], bool],
    else_pred: Optional[Callable[[str], bool]] = None,
) -> bool:
    """True iff `idx` lies in a `then` branch matching `then_pred(cond)` or an `else` branch matching `else_pred(cond)`."""
    for _, cond, ts, te, esp in ifs:
        if ts <= idx < te and then_pred(cond):
            return True
        if esp is not None and else_pred is not None and esp[0] <= idx < esp[1] and else_pred(cond):
            return True
    return False


# =============================================================================
# 2. Wave M9-C Contract Auditor (Single Source of Truth for Live + Meta-QA)
# =============================================================================


def audit_m9c1_seams(seams_raw: str) -> List[Violation]:
    """Audit Wave M9-C1 in `q4rows` (`seams_cuda.cpp`)."""
    v: List[Violation] = []
    seams = strip_comments(seams_raw)
    fn = extract_function(seams, "q4rows")
    if not fn:
        return [Violation("R1_EARLY_SPARSE_SCAN", "no_q4rows", "q4rows definition not found")]
    _, _, body = fn
    ifs = iter_if_statements(body)

    # R1: `any_sparse`, `row_sparse`, `pair_only` must be computed BEFORE any lin_mixed / lin / lin_pair call.
    m_any = re.search(r"\bbool\s+any_sparse\s*=\s*false\s*;", body)
    m_row_sp = re.search(r"\bbool\s+row_sparse\s*\[", body)
    m_pair = re.search(r"\bbool\s+pair_only\s*=", body)
    m_scan_loop = re.search(r"qsa_dense_limit\s*\(\s*b\.idx_block\s*\)", body)
    # Find the projection block's first lin_mixed / lin(b.wq
    m_first_lin = re.search(r"\be->(?:lin_mixed|lin\s*\(\s*b\.wq|lin_pair\s*\(\s*b\.idx_q_proj)\b", body)
    if not (m_any and m_row_sp and m_pair and m_scan_loop and m_first_lin):
        v.append(Violation("R1_EARLY_SPARSE_SCAN", "missing_sparse_scan_tokens",
                           "q4rows missing any_sparse/row_sparse/pair_only scan or projection calls"))
        return v

    # Note: the Hachi seal loop at top also mentions `qsa_dense_limit(b.idx_block)`; find the one AFTER `bool any_sparse`.
    m_scan_after_any = re.search(r"qsa_dense_limit\s*\(\s*b\.idx_block\s*\)", body[m_any.start() :])
    scan_end_pos = (m_any.start() + m_scan_after_any.end()) if m_scan_after_any else -1
    if m_any.start() >= m_first_lin.start() or scan_end_pos < 0 or scan_end_pos >= m_first_lin.start():
        v.append(Violation("R1_EARLY_SPARSE_SCAN", "late_any_sparse_scan",
                           "any_sparse/row_sparse/pair_only scan must complete BEFORE lin_mixed/lin projections"))
    if "if (m_slot > 2) pair_only = false;" not in re.sub(r"\s+", " ", body[m_any.start() : m_first_lin.start()]):
        v.append(Violation("R1_EARLY_SPARSE_SCAN", "missing_pair_only_guard",
                           "Early scan must clear pair_only when m_slot > 2"))

    # R2: Projection paths when b.idx_block > 0
    # 2a) Must have a 4-matrix dense lin_mixed({&b.wq, &b.wk, &b.wv, &b.idx_k_proj}) WITHOUT &b.idx_q_proj.
    m_w4 = re.search(
        r"const\s+Dev\s*\*\s*(\w+)\s*\[\s*\]\s*\{([^}]*)\}",
        body,
    )
    # Collect all Dev* arrays declared in q4rows
    dev_arrays: List[Tuple[int, str, List[str]]] = []
    for dm in re.finditer(r"const\s+Dev\s*\*\s*(\w+)\s*\[\s*4?5?3?\s*\]\s*=?\s*\{([^}]*)\}", body):
        elems = [tok.strip() for tok in dm.group(2).split(",") if tok.strip()]
        dev_arrays.append((dm.start(), dm.group(1), elems))

    has_w5_sparse = False
    has_w4_dense = False
    has_w3_plain = False
    for pos_arr, arr_name, elems in dev_arrays:
        if elems == ["&b.wq", "&b.wk", "&b.wv", "&b.idx_q_proj", "&b.idx_k_proj"]:
            # Must be guarded by `any_sparse` (positive) and paired with lin_mixed(..., 5, n)
            guarded_sparse = pos_guarded_by(
                ifs, pos_arr,
                then_pred=lambda c: bool(re.search(r"(?<!!)\bany_sparse\b", c)),
                else_pred=lambda c: bool(re.search(r"!\s*any_sparse\b", c)),
            )
            calls_5 = bool(re.search(rf"\be->lin_mixed\s*\(\s*{re.escape(arr_name)}\s*,\s*\w+\s*,\s*5\s*,\s*n\s*\)", body[pos_arr : pos_arr + 400]))
            if guarded_sparse and calls_5:
                has_w5_sparse = True
            else:
                v.append(Violation("R2_SKIP_IDXQ_ON_DENSE", "unguarded_w5_lin_mixed",
                                   "5-matrix lin_mixed with &b.idx_q_proj must be gated by `any_sparse`"))
        elif elems == ["&b.wq", "&b.wk", "&b.wv", "&b.idx_k_proj"]:
            guarded_dense = pos_guarded_by(
                ifs, pos_arr,
                then_pred=lambda c: bool(re.search(r"!\s*any_sparse\b", c)),
                else_pred=lambda c: bool(re.search(r"(?<!!)\bany_sparse\b", c)),
            )
            m_call4 = re.search(rf"\be->lin_mixed\s*\(\s*{re.escape(arr_name)}\s*,\s*(\w+)\s*,\s*4\s*,\s*n\s*\)", body[pos_arr : pos_arr + 450])
            calls_4 = bool(m_call4)
            local_span = body[pos_arr : pos_arr + m_call4.end()] if m_call4 else ""
            has_idx_kraw = ("e->idx_kraw_" in local_span) and ("e->idx_qraw_" not in local_span)
            if guarded_dense and calls_4 and has_idx_kraw:
                has_w4_dense = True
            else:
                v.append(Violation("R2_SKIP_IDXQ_ON_DENSE", "bad_w4_lin_mixed",
                                   "4-matrix lin_mixed must be gated by `!any_sparse`, pass count=4, and target e->idx_kraw_ (not idx_qraw_)"))
        elif elems == ["&b.wq", "&b.wk", "&b.wv"]:
            has_w3_plain = True

    if not has_w4_dense:
        v.append(Violation("R2_SKIP_IDXQ_ON_DENSE", "missing_w4_dense_lin_mixed",
                           "b.idx_block > 0 && !any_sparse must call 4-matrix lin_mixed({wq, wk, wv, idx_k_proj})"))
    if not has_w5_sparse:
        v.append(Violation("R2_SKIP_IDXQ_ON_DENSE", "missing_w5_sparse_lin_mixed",
                           "b.idx_block > 0 && any_sparse must retain 5-matrix lin_mixed({wq, wk, wv, idx_q_proj, idx_k_proj})"))
    if not has_w3_plain:
        v.append(Violation("R2_SKIP_IDXQ_ON_DENSE", "missing_w3_plain_lin_mixed",
                           "3-matrix lin_mixed fallback for b.idx_block <= 0 / non-idx must remain intact"))

    # 2b) `!rows_idx_done` fallback (CRITICAL for n >= 3 where q4_lin_mixed returns false due to n<=2 TC fence!):
    #     - When `any_sparse`: must call `e->lin_pair(b.idx_q_proj, b.idx_k_proj, ...)`
    #     - When `!any_sparse`: must call ONLY `e->lin(b.idx_k_proj, ...)` and NEVER `lin_pair(b.idx_q_proj, ...)`
    lin_pair_idx = list(re.finditer(r"\be->lin_pair\s*\(\s*b\.idx_q_proj\s*,\s*b\.idx_k_proj\b", body))
    if not lin_pair_idx:
        v.append(Violation("R2_SKIP_IDXQ_ON_DENSE", "missing_sparse_lin_pair_fallback",
                           "Missing `e->lin_pair(b.idx_q_proj, b.idx_k_proj, ...)` fallback for `any_sparse`"))
    for lp in lin_pair_idx:
        if not pos_guarded_by(
            ifs, lp.start(),
            then_pred=lambda c: bool(re.search(r"(?<!!)\bany_sparse\b", c)),
            else_pred=lambda c: bool(re.search(r"!\s*any_sparse\b", c)),
        ):
            v.append(Violation("R2_SKIP_IDXQ_ON_DENSE", "unguarded_lin_pair_idxq",
                               "`e->lin_pair(b.idx_q_proj, b.idx_k_proj, ...)` in !rows_idx_done fallback MUST be gated by `any_sparse` (otherwise B=4/8 n>=3 still runs idx_q_proj!)"))

    lin_k_only = list(re.finditer(r"\be->lin\s*\(\s*b\.idx_k_proj\s*,\s*e->xn_\s*,\s*e->idx_kraw_\s*,\s*n\b", body))
    if not any(
        pos_guarded_by(
            ifs, lk.start(),
            then_pred=lambda c: bool(re.search(r"!\s*any_sparse\b", c)),
            else_pred=lambda c: bool(re.search(r"(?<!!)\bany_sparse\b", c)),
        )
        for lk in lin_k_only
    ):
        v.append(Violation("R2_SKIP_IDXQ_ON_DENSE", "missing_dense_lin_idxk_only",
                           "`!rows_idx_done && !any_sparse` fallback must call `e->lin(b.idx_k_proj, e->xn_, e->idx_kraw_, n, ...)` without idx_q_proj"))

    # 2c) `head_norm_rope_rows(e->idx_qraw_, ...)` must exist AND be strictly gated by `any_sparse`
    idx_q_norms = list(re.finditer(r"\bhead_norm_rope_rows\s*\(\s*e->idx_qraw_\b", body))
    if not idx_q_norms:
        v.append(Violation("R2_SKIP_IDXQ_ON_DENSE", "missing_sparse_idx_q_norm",
                           "Sparse path must retain `head_norm_rope_rows(e->idx_qraw_, ...)`"))
    for qn in idx_q_norms:
        if not pos_guarded_by(
            ifs, qn.start(),
            then_pred=lambda c: bool(re.search(r"(?<!!)\bany_sparse\b", c)),
            else_pred=lambda c: bool(re.search(r"!\s*any_sparse\b", c)),
        ):
            v.append(Violation("R2_SKIP_IDXQ_ON_DENSE", "unguarded_idx_q_norm",
                               "`head_norm_rope_rows(e->idx_qraw_, ...)` must only execute when `any_sparse` is true"))
    return v


def audit_m9c2_hpp(hpp_raw: str) -> List[Violation]:
    """Audit Wave M9-C2 declaration in `saw4_gpu.hpp`."""
    v: List[Violation] = []
    hpp = strip_comments(hpp_raw)
    musa_spans = find_musa_guard_spans(hpp)
    m = re.search(r"\bvoid\s+q4_prep_5in1_rows_host_musa\s*\(", hpp)
    if not m:
        return [Violation("R3_HPP_MUSA_DECL", "missing_host_musa_decl",
                          "saw4_gpu.hpp missing declaration `void q4_prep_5in1_rows_host_musa(...)`")]
    if not in_any_span(m.start(), musa_spans):
        v.append(Violation("R3_HPP_MUSA_DECL", "decl_outside_musa_guard",
                           "`q4_prep_5in1_rows_host_musa` declaration must be inside `#if defined(__MUSA_BUILD__)`"))
    close_p = find_matching_delim(hpp, m.end() - 1, "(", ")")
    if close_p < 0:
        v.append(Violation("R3_HPP_MUSA_DECL", "malformed_decl", "Malformed parameter list in saw4_gpu.hpp"))
        return v
    params = hpp[m.end() : close_p]
    if len(re.findall(r"\bconst\s+RowCaches\s*&", params)) < 2:
        v.append(Violation("R3_HPP_MUSA_DECL", "missing_rowcaches_ref",
                           "`q4_prep_5in1_rows_host_musa` must take `const RowCaches& kc, const RowCaches& vc` by host const ref"))
    if not re.search(r"\bconst\s+Q4IdxRowPtrs\s*&", params):
        v.append(Violation("R3_HPP_MUSA_DECL", "missing_idx_rows_ref",
                           "`q4_prep_5in1_rows_host_musa` must take `const Q4IdxRowPtrs&`"))
    return v


def audit_m9c2_hip(hip_raw: str) -> List[Violation]:
    """Audit Wave M9-C2 kernel + host launcher in `saw4.hip`."""
    v: List[Violation] = []
    hip = strip_comments(hip_raw)
    musa_spans = find_musa_guard_spans(hip)

    # --- R4: 0-LMEM `q4_prep_5in1_rows_host4_musa_kernel` ---
    kfn = extract_function(hip, "q4_prep_5in1_rows_host4_musa_kernel")
    if not kfn:
        v.append(Violation("R4_HOST4_KERNEL_0LMEM", "missing_host4_kernel",
                           "saw4.hip missing `q4_prep_5in1_rows_host4_musa_kernel`"))
    else:
        k_start, k_params, k_body = kfn
        if not in_any_span(k_start, musa_spans):
            v.append(Violation("R4_HOST4_KERNEL_0LMEM", "kernel_outside_musa_guard",
                               "`q4_prep_5in1_rows_host4_musa_kernel` must be inside `#if defined(__MUSA_BUILD__)`"))
        # Strictly ZERO RowCaches / Q4IdxRowPtrs params (neither by-value -> 1024B LMEM bomb, nor by-pointer -> host-stack segfault!)
        if re.search(r"\b(?:RowCaches|Q4IdxRowPtrs)\b", k_params):
            v.append(Violation("R4_HOST4_KERNEL_0LMEM", "forbidden_struct_param_in_host4",
                               "`q4_prep_5in1_rows_host4_musa_kernel` MUST NOT take RowCaches or Q4IdxRowPtrs (neither by-value nor by-ptr); unpack <=4 bare pointer groups"))
        # Zero non-__shared__ local stack arrays in kernel body
        for arr_m in re.finditer(
            r"(?m)^(?![^\n]*__shared__)[^\n;]*\b(?:void|uint8_t|uint16_t|uint32_t|int|float|long)\s*\*?\s*\w+\s*\[\s*\d+\s*\]",
            k_body,
        ):
            v.append(Violation("R4_HOST4_KERNEL_0LMEM", "local_stack_array_in_host4",
                               f"Non-__shared__ local array risks LMEM spill on mp_21: `{arr_m.group(0).strip()}`"))
            break
        # Must index by blockIdx.y, read at[2*r] & at[2*r+1], select among <=4 slots (no case 4..7), and propagate prev_same/p0_idx/idx_cur
        if "blockIdx.y" not in k_body:
            v.append(Violation("R4_HOST4_KERNEL_0LMEM", "missing_blockIdx_y", "host4 kernel must use blockIdx.y for row index"))
        if re.search(r"\bcase\s+[4-9]\s*:", k_body):
            v.append(Violation("R4_HOST4_KERNEL_0LMEM", "more_than_4_slots_in_host4",
                               "host4 kernel should pack <= 4 row pointer groups, not 5..8"))
        # Check prev_same semantics: must detect same raw_ring as r-1 when r > 0 and shift p0_idx & idx_cur to r-1
        has_prev_same = bool(
            re.search(r"\br\s*>\s*0\b", k_body)
            and re.search(r"at\s*\[\s*2\s*\*\s*\(\s*r\s*-\s*1\s*\)\s*\]", k_body)
            and re.search(r"\(\s*r\s*-\s*1\s*\)\s*:\s*r\b", k_body)
        )
        if not has_prev_same:
            v.append(Violation("R4_HOST4_KERNEL_0LMEM", "broken_prev_same_in_host4",
                               "host4 kernel must propagate prev_same -> p0_idx = at[2*(r-1)] and idx_cur = idx_kraw + (r-1)*128 when r>0 shares raw_ring"))
        # Check q4_prep_5in1_body call with standard strides (either literal 8192/512/4096/128 or parameterized N_HEAD*512/N_KV*256/N_HEAD*256/128)
        has_lit_strides = all(tok in k_body for tok in ("8192", "512", "4096", "128"))
        has_param_strides = (
            re.search(r"N_HEAD\s*\)\s*\*\s*512u?", k_body)
            and re.search(r"N_KV\s*\)\s*\*\s*256u?", k_body)
            and re.search(r"N_HEAD\s*\)\s*\*\s*256u?", k_body)
            and "128" in k_body
        )
        if "q4_prep_5in1_body" not in k_body or not (has_lit_strides or has_param_strides):
            v.append(Violation("R4_HOST4_KERNEL_0LMEM", "missing_body_call_or_strides",
                               "host4 kernel must delegate to q4_prep_5in1_body with 8192/512/4096/128 row strides"))

    # --- R5: `q4_prep_5in1_rows_host_musa` chunking & zero cross-chunk split ---
    hfn = extract_function(hip, "q4_prep_5in1_rows_host_musa")
    if not hfn:
        v.append(Violation("R5_HOST_CHUNK_NO_SPLIT", "missing_host_launcher",
                           "saw4.hip missing host launcher `q4_prep_5in1_rows_host_musa`"))
    else:
        h_start, _, h_body = hfn
        if not in_any_span(h_start, musa_spans):
            v.append(Violation("R5_HOST_CHUNK_NO_SPLIT", "launcher_outside_musa_guard",
                               "`q4_prep_5in1_rows_host_musa` must be inside `#if defined(__MUSA_BUILD__)`"))
        if not (re.search(r"\brows\s*<=\s*0\b", h_body) and re.search(r"\brows\s*>\s*8\b", h_body)):
            v.append(Violation("R5_HOST_CHUNK_NO_SPLIT", "missing_rows_1_8_guard",
                               "Host launcher must guard `rows <= 0 || rows > 8`"))
        # Must use a loop (`while` or `for`) because e.g. wlens=[1,2,2,1,2] requires 3 chunks (3+3+2)!
        if not re.search(r"\b(?:while|for)\s*\([^)]*<\s*rows\b", h_body):
            v.append(Violation("R5_HOST_CHUNK_NO_SPLIT", "missing_chunk_loop",
                               "Host launcher must loop `base < rows` (a 2-chunk hardcode breaks 8-row [1,2,2,1,2] -> 3+3+2!)"))
        # Must shrink chunk from 4 to 3 when boundary rows (end-1, end) belong to same sequence
        has_same_seq_cmp = bool(
            re.search(r"(?:raw_ring|codes)\s*\[\s*[^]]*\+\s*3\s*\]\s*==\s*[^;\n]*(?:raw_ring|codes)\s*\[\s*[^]]*\+\s*4\s*\]", h_body)
            or re.search(r"(?:raw_ring|codes)\s*\[\s*[^]]*\+\s*4\s*\]\s*==\s*[^;\n]*(?:raw_ring|codes)\s*\[\s*[^]]*\+\s*3\s*\]", h_body)
            or re.search(r"(?:raw_ring|codes)\s*\[\s*[^]]*-\s*1\s*\]\s*==\s*[^;\n]*(?:raw_ring|codes)\s*\[", h_body)
            or re.search(r"(?:raw_ring|codes)\s*\[\s*[^]]+\]\s*==\s*[^;\n]*(?:raw_ring|codes)\s*\[\s*[^]]*-\s*1\s*\]", h_body)
        )
        has_shrink_to_3 = bool(
            re.search(r"\bchunk\s*=\s*3\b|--\s*chunk\b|\bchunk\s*--|\bchunk\s*-=\s*1\b", h_body)
        )
        if not (has_same_seq_cmp and has_shrink_to_3):
            v.append(Violation("R5_HOST_CHUNK_NO_SPLIT", "missing_same_seq_shrink_to_3",
                               "Host launcher must shrink chunk 4 -> 3 whenever chunk_end < rows and rows (end-1, end) share sequence"))
        # Must advance all 6 base-relative pointers (literal 8192/512/4096 or parameterized qg_stride/kv_stride/qout_stride)
        required_offsets = [
            ("qg_8192", r"\*\s*(?:8192u?|qg_stride)\b"),
            ("kv_512", r"\*\s*(?:512u?|kv_stride)\b"),
            ("qout_4096", r"\*\s*(?:4096u?|qout_stride)\b"),
            ("idx_128", r"\*\s*128u?\b"),
            ("at_2x", r"\bat\s*\+\s*(?:2\s*\*\s*\w+|\w+\s*\*\s*2u?|size_t\s*\(\s*\w+\s*\)\s*\*\s*2u?)"),
        ]
        for label, pat in required_offsets:
            cnt = len(re.findall(pat, h_body))
            if cnt == 0 or (label == "kv_512" and cnt < 2):
                v.append(Violation("R5_HOST_CHUNK_NO_SPLIT", f"missing_offset_{label}",
                                   f"Host launcher missing base pointer offset `{label}` across chunks"))
        # Must clamp slot indices (< chunk or < rows) before reading kc/vc/idx_rows[base + j]
        if not re.search(r"(?:<\s*chunk|<\s*rows)\s*\)?\s*\?", h_body):
            v.append(Violation("R5_HOST_CHUNK_NO_SPLIT", "missing_slot_clamp",
                               "Host launcher must guard per-slot pointer reads with `< chunk ? ...` or `< rows ? ...`"))
        # Must launch host4 kernel with dim3(21 vs 20 or n_head+2*n_kv+idx, chunk) and block 256
        has_idx_flag = bool(re.search(r"\bconst\s+bool\s+(\w+)\s*=\s*[^;]*\bidx_kraw\b", h_body))
        has_21_20 = bool(
            re.search(r"\bidx_kraw\b[^;]*\?\s*21u?\s*:\s*20u?", h_body)
            or (has_idx_flag and re.search(r"\?\s*21u?\s*:\s*20u?", h_body))
            or (has_idx_flag and re.search(r"unsigned\s*\(\s*n_head\s*\+\s*2\s*\*\s*n_kv\s*\)\s*\+\s*\(\s*\w+\s*\?\s*1u?\s*:\s*0u?\s*\)", h_body))
        )
        has_launch = bool(
            re.search(
                r"hipLaunchKernelGGL\s*\(\s*q4_prep_5in1_rows_host4_musa_kernel\s*,\s*dim3\s*\([^,]+,\s*(?:unsigned\s*\(\s*chunk\s*\)|static_cast<\s*unsigned\s*>\s*\(\s*chunk\s*\)|chunk)\s*\)\s*,\s*dim3\s*\(\s*256u?\s*\)",
                h_body,
            )
            or re.search(
                r"q4_prep_5in1_rows_host4_musa_kernel\s*<[^>]+>\s*<<<\s*dim3\s*\([^,]+,\s*(?:unsigned\s*\(\s*chunk\s*\)|static_cast<\s*unsigned\s*>\s*\(\s*chunk\s*\)|chunk)\s*\)\s*,\s*dim3\s*\(\s*256u?\s*\)",
                h_body,
            )
        )
        if not (has_21_20 and has_launch):
            v.append(Violation("R5_HOST_CHUNK_NO_SPLIT", "bad_host4_grid_or_launch",
                               "Host launcher must launch `q4_prep_5in1_rows_host4_musa_kernel` with dim3(idx_kraw?21:20, chunk), dim3(256)"))
    return v


def audit_m9c2_seams(seams_raw: str) -> List[Violation]:
    """Audit Wave M9-C2 non-graph 5-in-1 safe gating & fallback cleanliness in `q4rows`."""
    v: List[Violation] = []
    seams = strip_comments(seams_raw)
    musa_spans = find_musa_guard_spans(seams)
    fn = extract_function(seams, "q4rows")
    if not fn:
        return [Violation("R6_NONGRAPH_5IN1_SAFE_GATE", "no_q4rows", "q4rows not found")]
    fn_start, _, body = fn
    ifs = iter_if_statements(body)

    # Locate call to q4_prep_5in1_rows_host_musa
    m_call = re.search(r"\bq4_prep_5in1_rows_host_musa\s*\(", body)
    if not m_call:
        return [Violation("R6_NONGRAPH_5IN1_SAFE_GATE", "missing_host_5in1_call",
                          "q4rows missing call to `herd::saw4::q4_prep_5in1_rows_host_musa(...)`")]
    if not in_any_span(fn_start + m_call.start(), musa_spans):
        v.append(Violation("R6_NONGRAPH_5IN1_SAFE_GATE", "host_5in1_call_outside_musa",
                           "`q4_prep_5in1_rows_host_musa` call in q4rows must be inside `#if defined(__MUSA_BUILD__)`"))

    # Never pass host-stack skc/svc to q4_prep_5in1_rows_device_musa
    if re.search(r"q4_prep_5in1_rows_device_musa\s*\([^;]*&\s*(?:skc|host_skc)", body):
        v.append(Violation("R6_NONGRAPH_5IN1_SAFE_GATE", "host_stack_ptr_to_device_kernel",
                           "NEVER pass host-stack `&skc`/`&svc` to `q4_prep_5in1_rows_device_musa` (GPU illegal address!)"))

    # Find boolean flag defining the non-graph 5-in-1 condition (e.g. `use_qsa_5in1_host` / `use_qsa_5in1_rows_host`)
    m_flag = re.search(r"\bconst\s+bool\s+(\w*5in1\w*host\w*|\w*host\w*5in1\w*)\s*=\s*([^;]+);", body)
    if not m_flag:
        v.append(Violation("R6_NONGRAPH_5IN1_SAFE_GATE", "missing_host_5in1_flag",
                           "q4rows must define an explicit `const bool use_qsa_5in1_host = ...;` gate"))
        return v

    flag_name = m_flag.group(1)
    flag_expr = m_flag.group(2)
    flag_pos = m_flag.start()

    # Check whether `!bh::q4_batch_attn_graph` is explicitly in flag_expr OR guaranteed by earlier graph-mode return
    has_non_graph_guard = bool(re.search(r"!\s*bh::q4_batch_attn_graph\b", flag_expr))
    if not has_non_graph_guard:
        for _, cond, ts, te, _ in ifs:
            if "bh::q4_batch_attn_graph" in cond and "!" not in cond.split("bh::q4_batch_attn_graph")[0][-2:] and "return;" in body[ts:te] and te <= flag_pos:
                has_non_graph_guard = True
                break
    if not has_non_graph_guard:
        v.append(Violation("R6_NONGRAPH_5IN1_SAFE_GATE", "missing_non_graph_guard",
                           f"`{flag_name}` must require `!bh::q4_batch_attn_graph`"))

    # CRITICAL: Evaluate gate completeness ONLY from `flag_expr` + ifs enclosing `flag_pos`
    # (NEVER borrow conditions from a downstream `dense_batch` if enclosing `m_call`, because skipping
    #  upstream `norm(q)/norm(k)` depends solely on `flag_name`!)
    enclosing_flag_conds = [flag_expr] + [
        cond for _, cond, ts, te, _ in ifs if ts <= flag_pos < te
    ]
    combined_gate = " && ".join(enclosing_flag_conds)

    gate_checks = [
        ("qsa_5in1_on", r"\bqsa_5in1_on\b"),
        ("not_any_sparse", r"!\s*any_sparse\b"),
        ("pair_only", r"\bpair_only\b"),
        ("saw", r"\bsaw\s*\(\s*\)"),
        ("at", r"\bat\b"),
        ("n_ge_2", r"\bn\s*>=\s*2\b|\bn\s*>\s*1\b"),
        ("n_le_8", r"\bn\s*<=\s*8\b"),
        ("dim_256", r"\bdim\s*==\s*256\b"),
        ("n_head_16", r"\be->n_head_\s*==\s*16\b|\bq4_prep5in1_heads_ok\s*\(\s*e->n_head_\s*,\s*e->n_kv_\s*\)"),
        ("n_kv_2", r"\be->n_kv_\s*==\s*2\b|\bq4_prep5in1_heads_ok\s*\(\s*e->n_head_\s*,\s*e->n_kv_\s*\)"),
        ("idx_geom", r"\be->idx_dim_\s*==\s*128\b[^;]*\bb\.idx_block\s*<=\s*31\b"),
        ("dense_rows_eq_n", r"\bdense_rows\s*==\s*n\b"),
        ("not_any_images", r"!\s*any_images\b"),
        ("score_or_overflow", r"\bscore_need\s*<=\s*score_floats\s*\|\|\s*overflow\b"),
    ]
    for cname, cpat in gate_checks:
        if not re.search(cpat, combined_gate):
            v.append(Violation("R6_NONGRAPH_5IN1_SAFE_GATE", f"missing_gate_{cname}",
                               f"Non-graph 5-in-1 gate `{flag_name}` missing safety condition `{cname}`"))

    # R7a: Dense-batch safety metadata (`any_images`, `dense_rows`, `score_need`, `overflow`) MUST be computed
    #      BEFORE `flag_pos` AND BEFORE skipping `q4_idx_store_pool` / `norm(q)` / `norm(k)`!
    m_ovf_def = re.search(r"\bconst\s+bool\s+overflow\s*=", body)
    m_dense_def = re.search(r"\bint\s+dense_rows\s*=\s*0\b", body)
    m_idx_pool_call = re.search(r"\bq4_idx_store_pool_seqs\s*\(", body)
    m_norm_q = re.search(r"\bnorm\s*\(\s*e->qg_\b", body)
    m_norm_k = re.search(r"\bnorm\s*\(\s*e->kraw_\b", body)

    if not (m_ovf_def and m_dense_def and m_idx_pool_call and m_norm_q and m_norm_k):
        v.append(Violation("R7_NO_DUP_AND_CLEAN_FALLBACK", "missing_prep_anchors",
                           "q4rows missing expected overflow/dense_rows/idx_store_pool/norm anchors"))
        return v

    if m_ovf_def.start() >= flag_pos or m_dense_def.start() >= flag_pos:
        v.append(Violation("R7_NO_DUP_AND_CLEAN_FALLBACK", "flag_computed_before_safety_scan",
                           f"`{flag_name}` must be computed AFTER dense_rows/any_images/score_need/overflow scan so fallback paths are never poisoned"))

    # Identify valid skip-guard boolean names: always `flag_name`, plus an optional `bool <done_var> = false;`
    # that is ONLY set to `true` inside an `if (flag_name)` block that also invokes `q4_prep_5in1_rows_host_musa`.
    guard_names = [flag_name]
    pos_gate = lambda c: bool(re.search(rf"(?<!!)\b{re.escape(flag_name)}\b", c))
    neg_gate = lambda c: bool(re.search(rf"!\s*{re.escape(flag_name)}\b", c))

    for dm in re.finditer(r"\bbool\s+(\w*5in1\w*done\w*|\w*done\w*5in1\w*)\s*=\s*false\s*;", body):
        dname = dm.group(1)
        assigns = list(re.finditer(rf"\b{re.escape(dname)}\s*=\s*true\s*;", body))
        if assigns and all(
            pos_guarded_by(ifs, a.start(), then_pred=pos_gate, else_pred=neg_gate)
            for a in assigns
        ):
            # Ensure `dname = true` lives inside the same `flag_name` branch as `m_call`
            same_branch_as_call = any(
                ts <= m_call.start() < te and all(ts <= a.start() < te for a in assigns) and pos_gate(cond)
                for _, cond, ts, te, _ in ifs
            )
            if same_branch_as_call:
                guard_names.append(dname)

    guard_alt = "|".join(re.escape(g) for g in guard_names)
    neg_flag = lambda c: bool(re.search(rf"!\s*(?:{guard_alt})\b", c))
    pos_flag = lambda c: bool(re.search(rf"(?<!!)\b(?:{guard_alt})\b", c))

    # R7b: Separate `q4_idx_store_pool_seqs`, `norm(q)`, `norm(k)` MUST be skipped when `guard_names` is true!
    for label, match in (
        ("q4_idx_store_pool_seqs", m_idx_pool_call),
        ("norm_q", m_norm_q),
        ("norm_k", m_norm_k),
    ):
        if match.start() < m_ovf_def.start():
            v.append(Violation("R7_NO_DUP_AND_CLEAN_FALLBACK", f"{label}_before_safety_scan",
                               f"`{label}` runs before dense-batch safety scan and cannot be safely skipped by `{flag_name}`"))
        elif not pos_guarded_by(ifs, match.start(), then_pred=neg_flag, else_pred=pos_flag):
            v.append(Violation("R7_NO_DUP_AND_CLEAN_FALLBACK", f"unskipped_{label}",
                               f"`{label}` must be guarded by `!{flag_name}` (or gated done-flag) so 5-in-1 does not run duplicate prep"))

    # R7c: In the dense-batch branch (after `dense_rows > 0 && !any_images`), `store_kv_rows` and `rotate_query_h128`
    #      MUST be skipped when `guard_names` is true (avoid clobbering skc with uninitialized e->k_ and double-rotating e->q_!).
    m_dense_branch = re.search(r"if\s*\(\s*dense_rows\s*>\s*0\s*&&\s*!\s*any_images\b", body)
    if not m_dense_branch:
        v.append(Violation("R7_NO_DUP_AND_CLEAN_FALLBACK", "missing_dense_batch_branch",
                           "q4rows missing dense-batch branch"))
    else:
        db_start = m_dense_branch.start()
        for label, pat in (
            ("store_kv_rows", r"\bstore_kv_rows\s*\("),
            ("rotate_query_h128", r"\brotate_query_h128\s*\("),
        ):
            for cm in re.finditer(pat, body[db_start:]):
                abs_pos = db_start + cm.start()
                if not pos_guarded_by(ifs, abs_pos, then_pred=neg_flag, else_pred=pos_flag):
                    v.append(Violation("R7_NO_DUP_AND_CLEAN_FALLBACK", f"dup_{label}_under_host_5in1",
                                       f"Dense-batch `{label}` MUST be skipped when `{flag_name}` is true (prevents clobbering skc with stale e->k_ & double-rotating e->q_!)"))

        # Confirm dense-batch branch still executes attend_seqs_turbo3, decode_slots, q4project_out after host_5in1
        tail_after_call = body[m_call.end() :]
        for must_have in ("attend_seqs_turbo3", "decode_slots", "q4project_out"):
            if must_have not in tail_after_call:
                v.append(Violation("R7_NO_DUP_AND_CLEAN_FALLBACK", f"missing_post_5in1_{must_have}",
                                   f"Host 5-in-1 path must still flow into `{must_have}`"))

    # R7d: Call to `q4_prep_5in1_rows_host_musa` itself must be strictly guarded by `flag_name`
    if not pos_guarded_by(ifs, m_call.start(), then_pred=pos_gate, else_pred=neg_gate):
        v.append(Violation("R7_NO_DUP_AND_CLEAN_FALLBACK", "unguarded_host_5in1_call",
                           f"`q4_prep_5in1_rows_host_musa` call must be guarded by `{flag_name}`"))

    return v


def audit_wave_m9c(hpp_raw: str, hip_raw: str, seams_raw: str) -> List[Violation]:
    return (
        audit_m9c1_seams(seams_raw)
        + audit_m9c2_hpp(hpp_raw)
        + audit_m9c2_hip(hip_raw)
        + audit_m9c2_seams(seams_raw)
    )


# =============================================================================
# 3. Exhaustive Behavioral Oracle for Chunking & Same-Seq Boundary Splitting
# =============================================================================


@dataclass(frozen=True)
class RowSpec:
    seq: int
    pos: int
    turn: int
    idx_k_val: float  # scalar proxy for 128-dim idx_kraw vector


def all_wlen_partitions(total_rows: int) -> List[Tuple[int, ...]]:
    """All ordered tuples of wlens in {1, 2} summing to total_rows (Fibonacci count)."""
    if total_rows == 0:
        return [()]
    res: List[Tuple[int, ...]] = []
    for w in (1, 2):
        if w <= total_rows:
            for tail in all_wlen_partitions(total_rows - w):
                res.append((w,) + tail)
    return res


def build_batch_rows(wlens: Sequence[int], base_pos_per_seq: Sequence[int]) -> List[RowSpec]:
    rows: List[RowSpec] = []
    for s_idx, (w, p0) in enumerate(zip(wlens, base_pos_per_seq)):
        for off in range(w):
            rows.append(
                RowSpec(
                    seq=s_idx,
                    pos=p0 + off,
                    turn=p0 + off,
                    idx_k_val=float((s_idx + 1) * 100 + off * 7 + (p0 + off)),
                )
            )
    return rows


def simulate_kernel_launch(
    chunk_rows: Sequence[RowSpec],
    has_idx: bool,
    idx_block: int,
    ring_state: Dict[int, Dict[int, float]],
    pool_state: Dict[int, Dict[int, float]],
    slot_cap: int = 4,
) -> List[Tuple[int, bool, int, float]]:
    """Exact behavioral replica of `q4_prep_5in1_rows_device_musa_kernel` / `host4_musa_kernel` for blk==20.

    Returns per-row trace `(seq, prev_same, p0_idx, idx_cur_val)`.
    Models concurrent launch semantics: within a single launch, row r reads `ring_state` from BEFORE
    this launch for `pk != p0_idx` and reads `idx_cur` for `pk == p0_idx`, matching GPU CTA parallelism.
    """
    snapshot_ring = {s: dict(m) for s, m in ring_state.items()}
    traces: List[Tuple[int, bool, int, float]] = []
    pending_ring_writes: List[Tuple[int, int, float]] = []

    for r, row in enumerate(chunk_rows):
        # Simulate hardware `default: return slot3` wrap if caller violates slot_cap!
        eff_r = r if r < slot_cap else (slot_cap - 1)
        eff_seq = chunk_rows[eff_r].seq
        prev_eff_seq = chunk_rows[eff_r - 1].seq if eff_r > 0 else -1
        prev_same = bool(has_idx and r > 0 and prev_eff_seq == eff_seq)
        p0_idx = chunk_rows[r - 1].pos if prev_same else row.pos
        idx_cur_val = chunk_rows[r - 1].idx_k_val if prev_same else row.idx_k_val
        traces.append((eff_seq, prev_same, p0_idx, idx_cur_val))

        if has_idx and idx_block > 0:
            p = row.pos
            if ((p + 1) % idx_block) == 0:
                vals = []
                for k in range(idx_block):
                    pk = p - (idx_block - 1 - k)
                    if pk == p:
                        vals.append(row.idx_k_val)
                    elif pk == p0_idx:
                        vals.append(idx_cur_val)
                    else:
                        vals.append(snapshot_ring.get(eff_seq, {}).get(pk, -9999.0))
                pool_state.setdefault(eff_seq, {})[p // idx_block] = sum(vals) / float(idx_block)
            pending_ring_writes.append((eff_seq, p, row.idx_k_val))

    for s, p, val in pending_ring_writes:
        ring_state.setdefault(s, {})[p] = val
    return traces


def run_host4_chunked(
    rows: Sequence[RowSpec],
    has_idx: bool,
    idx_block: int,
    *,
    shrink_on_same_seq: bool = True,
    max_2_chunks_bug: bool = False,
) -> Tuple[List[Tuple[int, int]], List[Tuple[int, bool, int, float]], Dict[int, Dict[int, float]], Dict[int, Dict[int, float]]]:
    """Run host chunking schedule and return (chunk_ranges, traces, ring_state, pool_state)."""
    n = len(rows)
    # Pre-seed history positions [0..pos-1] for each sequence so pooling at boundary is deterministic
    ring_state: Dict[int, Dict[int, float]] = {}
    seen_first: Dict[int, int] = {}
    for row in rows:
        if row.seq not in seen_first:
            seen_first[row.seq] = row.pos
            ring_state[row.seq] = {pk: float((row.seq + 1) * 10 + pk) for pk in range(max(0, row.pos - 32), row.pos)}
    pool_state: Dict[int, Dict[int, float]] = {}
    chunks: List[Tuple[int, int]] = []
    traces: List[Tuple[int, bool, int, float]] = []

    if max_2_chunks_bug:
        # Predictable DevOps shortcut: split into at most 2 launches instead of `while (base < rows)`
        c0 = min(4, n)
        if shrink_on_same_seq and c0 == 4 and 4 < n and rows[3].seq == rows[4].seq:
            c0 = 3
        chunks.append((0, c0))
        traces.extend(simulate_kernel_launch(rows[0:c0], has_idx, idx_block, ring_state, pool_state, slot_cap=4))
        if n > c0:
            chunks.append((c0, n))
            traces.extend(simulate_kernel_launch(rows[c0:n], has_idx, idx_block, ring_state, pool_state, slot_cap=4))
        return chunks, traces, ring_state, pool_state

    base = 0
    while base < n:
        chunk = min(4, n - base)
        if shrink_on_same_seq and chunk == 4 and base + 4 < n and rows[base + 3].seq == rows[base + 4].seq:
            chunk = 3
        chunks.append((base, base + chunk))
        traces.extend(simulate_kernel_launch(rows[base : base + chunk], has_idx, idx_block, ring_state, pool_state, slot_cap=4))
        base += chunk
    return chunks, traces, ring_state, pool_state


# =============================================================================
# 4. Algorithm-G CCT Reference Model for `q4rows` (Compact Outcome Signatures)
# =============================================================================


@dataclass(frozen=True)
class Q4RowsCase:
    name: str
    req_subset: Tuple[str, ...]
    has_idx: bool
    any_sparse: bool
    graph_mode: bool
    qsa_5in1_on: bool
    lin_mixed_ok: bool  # True for n<=2 (TC fence), False for n>=3
    pair_only: bool
    saw_codec: bool
    n: int
    geom_ok: bool
    dense_safety: str  # "ok" | "images" | "score_oob_no_ovf" | "score_ovf_ok" | "partial_dense"


@dataclass(frozen=True)
class Q4RowsOutcome:
    proj_kind: str
    ran_idx_q_norm: bool
    path_kind: str
    skipped_separate_prep: bool
    ran_store_kv_and_rot: bool
    fallback_clean: bool


def q4rows_contract_oracle(c: Q4RowsCase) -> Q4RowsOutcome:
    """Authoritative contract derivation for `q4rows` (Wave M9-C1 + M9-C2)."""
    # Physical feasibility assertions
    assert not (not c.has_idx and c.any_sparse), "Infeasible: sparse requires idx_block > 0"
    assert not (c.n >= 3 and c.lin_mixed_ok), "Infeasible: q4_lin_mixed TC fence forces lin_mixed_ok=False for n>=3"

    # M9-C1: Projection & idx_q_norm
    if not c.has_idx:
        proj_kind = "w3_mixed" if c.lin_mixed_ok else "w3_fallback"
        ran_idx_q_norm = False
    elif c.any_sparse:
        proj_kind = "w5_mixed_with_idxq" if c.lin_mixed_ok else "w5_fallback_pair_qk"
        ran_idx_q_norm = True
    else:
        proj_kind = "w4_mixed_no_idxq" if c.lin_mixed_ok else "w4_fallback_k_only"
        ran_idx_q_norm = False

    # Existing MUSA graph-mode 5-in-1 path (n in 1..8)
    if c.graph_mode and c.qsa_5in1_on and not c.any_sparse and c.pair_only and c.saw_codec and 1 <= c.n <= 8 and c.geom_ok:
        return Q4RowsOutcome(proj_kind, ran_idx_q_norm, "device_5in1", True, False, True)
    if c.graph_mode and not c.any_sparse:
        return Q4RowsOutcome(proj_kind, ran_idx_q_norm, "graph_legacy", False, True, True)

    # Non-graph dense-batch safety evaluation
    dense_rows_all = (not c.any_sparse) and (c.dense_safety != "partial_dense")
    any_images = c.dense_safety == "images"
    score_fits_or_ovf = c.dense_safety != "score_oob_no_ovf"
    enters_dense_batch = (not any_images) and score_fits_or_ovf and (dense_rows_all or c.dense_safety == "partial_dense")

    # M9-C2: Non-graph host 5-in-1 gate
    use_host_5in1 = (
        (not c.graph_mode)
        and c.qsa_5in1_on
        and (not c.any_sparse)
        and c.pair_only
        and c.saw_codec
        and (2 <= c.n <= 8)
        and c.geom_ok
        and dense_rows_all
        and (not any_images)
        and score_fits_or_ovf
    )
    if use_host_5in1:
        return Q4RowsOutcome(proj_kind, ran_idx_q_norm, "host_5in1", True, False, True)
    if enters_dense_batch:
        return Q4RowsOutcome(proj_kind, ran_idx_q_norm, "dense_legacy", False, True, True)
    # Per-row fallback: MUST NEVER have skipped norm(k)/idx_store_pool or pre-rotated e->q_
    return Q4RowsOutcome(proj_kind, ran_idx_q_norm, "per_row_fallback", False, False, True)


# Algorithm-G CCT table: error-prone boundary interactions first, distinct witnesses preserved.
CCT_TABLE: Tuple[Tuple[Q4RowsCase, Q4RowsOutcome], ...] = (
    # --- Primary M9-C1 + M9-C2 hot paths (distinct witnesses for n=2 vs n=6 vs n=8, idx vs non-idx, overflow) ---
    (
        Q4RowsCase("hot_b4_n6_idx_dense_host5in1", ("R1_EARLY_SPARSE_SCAN", "R2_SKIP_IDXQ_ON_DENSE", "R5_HOST_CHUNK_NO_SPLIT", "R6_NONGRAPH_5IN1_SAFE_GATE", "R7_NO_DUP_AND_CLEAN_FALLBACK"),
                   True, False, False, True, False, True, True, 6, True, "ok"),
        Q4RowsOutcome("w4_fallback_k_only", False, "host_5in1", True, False, True),
    ),
    (
        Q4RowsCase("hot_b8_n8_idx_dense_host5in1", ("R1_EARLY_SPARSE_SCAN", "R2_SKIP_IDXQ_ON_DENSE", "R5_HOST_CHUNK_NO_SPLIT", "R6_NONGRAPH_5IN1_SAFE_GATE", "R7_NO_DUP_AND_CLEAN_FALLBACK"),
                   True, False, False, True, False, True, True, 8, True, "ok"),
        Q4RowsOutcome("w4_fallback_k_only", False, "host_5in1", True, False, True),
    ),
    (
        Q4RowsCase("hot_b2_n2_idx_dense_lin_mixed4_host5in1", ("R1_EARLY_SPARSE_SCAN", "R2_SKIP_IDXQ_ON_DENSE", "R6_NONGRAPH_5IN1_SAFE_GATE", "R7_NO_DUP_AND_CLEAN_FALLBACK"),
                   True, False, False, True, True, True, True, 2, True, "ok"),
        Q4RowsOutcome("w4_mixed_no_idxq", False, "host_5in1", True, False, True),
    ),
    (
        Q4RowsCase("hot_n6_nonidx_dense_host5in1", ("R5_HOST_CHUNK_NO_SPLIT", "R6_NONGRAPH_5IN1_SAFE_GATE", "R7_NO_DUP_AND_CLEAN_FALLBACK"),
                   False, False, False, True, False, True, True, 6, True, "ok"),
        Q4RowsOutcome("w3_fallback", False, "host_5in1", True, False, True),
    ),
    (
        Q4RowsCase("hot_n6_idx_overflow_buf_host5in1", ("R2_SKIP_IDXQ_ON_DENSE", "R6_NONGRAPH_5IN1_SAFE_GATE", "R7_NO_DUP_AND_CLEAN_FALLBACK"),
                   True, False, False, True, False, True, True, 6, True, "score_ovf_ok"),
        Q4RowsOutcome("w4_fallback_k_only", False, "host_5in1", True, False, True),
    ),
    # --- High-risk fallback safety witnesses (MUST NOT pre-rotate Q or skip norm(k)/idx_pool) ---
    (
        Q4RowsCase("safety_any_images_forces_clean_fallback", ("R2_SKIP_IDXQ_ON_DENSE", "R6_NONGRAPH_5IN1_SAFE_GATE", "R7_NO_DUP_AND_CLEAN_FALLBACK"),
                   True, False, False, True, False, True, True, 4, True, "images"),
        Q4RowsOutcome("w4_fallback_k_only", False, "per_row_fallback", False, False, True),
    ),
    (
        Q4RowsCase("safety_score_oob_no_overflow_clean_fallback", ("R2_SKIP_IDXQ_ON_DENSE", "R6_NONGRAPH_5IN1_SAFE_GATE", "R7_NO_DUP_AND_CLEAN_FALLBACK"),
                   True, False, False, True, False, True, True, 4, True, "score_oob_no_ovf"),
        Q4RowsOutcome("w4_fallback_k_only", False, "per_row_fallback", False, False, True),
    ),
    (
        Q4RowsCase("safety_partial_dense_rejects_host5in1", ("R2_SKIP_IDXQ_ON_DENSE", "R6_NONGRAPH_5IN1_SAFE_GATE", "R7_NO_DUP_AND_CLEAN_FALLBACK"),
                   True, False, False, True, False, True, True, 4, True, "partial_dense"),
        Q4RowsOutcome("w4_fallback_k_only", False, "dense_legacy", False, True, True),
    ),
    # --- Sparse preservation witnesses (M9-C1 MUST keep idx_q_proj + idx_q_norm, M9-C2 MUST stay off) ---
    (
        Q4RowsCase("sparse_n2_keeps_w5_and_idxq_norm", ("R1_EARLY_SPARSE_SCAN", "R2_SKIP_IDXQ_ON_DENSE", "R6_NONGRAPH_5IN1_SAFE_GATE"),
                   True, True, False, True, True, True, True, 2, True, "partial_dense"),
        Q4RowsOutcome("w5_mixed_with_idxq", True, "dense_legacy", False, True, True),
    ),
    (
        Q4RowsCase("sparse_n6_keeps_lin_pair_and_idxq_norm", ("R1_EARLY_SPARSE_SCAN", "R2_SKIP_IDXQ_ON_DENSE", "R6_NONGRAPH_5IN1_SAFE_GATE"),
                   True, True, False, True, False, True, True, 6, True, "partial_dense"),
        Q4RowsOutcome("w5_fallback_pair_qk", True, "dense_legacy", False, True, True),
    ),
    (
        Q4RowsCase("sparse_images_clean_per_row_fallback", ("R1_EARLY_SPARSE_SCAN", "R2_SKIP_IDXQ_ON_DENSE", "R7_NO_DUP_AND_CLEAN_FALLBACK"),
                   True, True, False, True, False, True, True, 4, True, "images"),
        Q4RowsOutcome("w5_fallback_pair_qk", True, "per_row_fallback", False, False, True),
    ),
    # --- Single-axis rejection boundaries for host_5in1 ---
    (
        Q4RowsCase("reject_n1_below_min", ("R2_SKIP_IDXQ_ON_DENSE", "R6_NONGRAPH_5IN1_SAFE_GATE"),
                   True, False, False, True, True, True, True, 1, True, "ok"),
        Q4RowsOutcome("w4_mixed_no_idxq", False, "dense_legacy", False, True, True),
    ),
    (
        Q4RowsCase("reject_n9_above_max8", ("R2_SKIP_IDXQ_ON_DENSE", "R6_NONGRAPH_5IN1_SAFE_GATE"),
                   True, False, False, True, False, True, True, 9, True, "ok"),
        Q4RowsOutcome("w4_fallback_k_only", False, "dense_legacy", False, True, True),
    ),
    (
        Q4RowsCase("reject_not_pair_only_m_slot_ge_3", ("R1_EARLY_SPARSE_SCAN", "R6_NONGRAPH_5IN1_SAFE_GATE"),
                   True, False, False, True, False, False, True, 6, True, "ok"),
        Q4RowsOutcome("w4_fallback_k_only", False, "dense_legacy", False, True, True),
    ),
    (
        Q4RowsCase("reject_env_qsa_5in1_off", ("R2_SKIP_IDXQ_ON_DENSE", "R6_NONGRAPH_5IN1_SAFE_GATE"),
                   True, False, False, False, False, True, True, 6, True, "ok"),
        Q4RowsOutcome("w4_fallback_k_only", False, "dense_legacy", False, True, True),
    ),
    (
        Q4RowsCase("reject_non_saw_codec", ("R6_NONGRAPH_5IN1_SAFE_GATE",),
                   True, False, False, True, False, True, False, 6, True, "ok"),
        Q4RowsOutcome("w4_fallback_k_only", False, "dense_legacy", False, True, True),
    ),
    (
        Q4RowsCase("reject_bad_geometry", ("R6_NONGRAPH_5IN1_SAFE_GATE",),
                   True, False, False, True, False, True, True, 6, False, "ok"),
        Q4RowsOutcome("w4_fallback_k_only", False, "dense_legacy", False, True, True),
    ),
    # --- Graph-mode isolation (MUST use device_5in1 or graph_legacy, NEVER host_5in1) ---
    (
        Q4RowsCase("graph_mode_dense_uses_device_5in1", ("R2_SKIP_IDXQ_ON_DENSE", "R6_NONGRAPH_5IN1_SAFE_GATE"),
                   True, False, True, True, False, True, True, 6, True, "ok"),
        Q4RowsOutcome("w4_fallback_k_only", False, "device_5in1", True, False, True),
    ),
    (
        Q4RowsCase("graph_mode_5in1_off_uses_graph_legacy", ("R2_SKIP_IDXQ_ON_DENSE", "R6_NONGRAPH_5IN1_SAFE_GATE"),
                   True, False, True, False, False, True, True, 6, True, "ok"),
        Q4RowsOutcome("w4_fallback_k_only", False, "graph_legacy", False, True, True),
    ),
    (
        Q4RowsCase("graph_mode_nonidx_n2_uses_w3_mixed_device_5in1", ("R2_SKIP_IDXQ_ON_DENSE", "R6_NONGRAPH_5IN1_SAFE_GATE"),
                   False, False, True, True, True, True, True, 2, True, "ok"),
        Q4RowsOutcome("w3_mixed", False, "device_5in1", True, False, True),
    ),
)


# =============================================================================
# 5. Closed-Loop Meta-QA Fixtures (2 Heterogeneous Golden Styles + 20 Mutants)
# =============================================================================

GOLDEN_HPP_A = r"""
namespace herd::saw4 {
struct RowCaches { static constexpr int kMax = 32; void* codes[kMax]; uint16_t* scales[kMax]; };
#if defined(__MUSA_BUILD__)
struct Q4IdxRowPtrs { static constexpr int kMax = RowCaches::kMax; float* raw_ring[kMax] = {}; float* pool[kMax] = {}; };
void q4_prep_5in1_rows_device_musa(const float* qg, const float* kraw, const float* vraw,
                                   const float* q_norm, const float* k_norm, float* q_out,
                                   const RowCaches* kc, const RowCaches* vc,
                                   const float* idx_kraw, const float* idx_k_norm,
                                   const Q4IdxRowPtrs& idx_rows, int idx_block,
                                   int n_rot, float theta_scale, float eps,
                                   int rows, const long long* at, void* stream);
void q4_prep_5in1_rows_host_musa(const float* qg, const float* kraw, const float* vraw,
                                 const float* q_norm, const float* k_norm, float* q_out,
                                 const RowCaches& kc, const RowCaches& vc,
                                 const float* idx_kraw, const float* idx_k_norm,
                                 const Q4IdxRowPtrs& idx_rows, int idx_block,
                                 int n_rot, float theta_scale, float eps,
                                 int rows, const long long* at, void* stream);
#endif
}
"""

GOLDEN_HIP_A = r"""
#if defined(__MUSA_BUILD__)
__global__ void __launch_bounds__(256, 4)
q4_prep_5in1_rows_host4_musa_kernel(const float* __restrict__ qg,
                                    const float* __restrict__ kraw,
                                    const float* __restrict__ vraw,
                                    const float* __restrict__ q_norm,
                                    const float* __restrict__ k_norm,
                                    float* __restrict__ q_out,
                                    uint8_t* kc0, uint16_t* ks0, uint8_t* vc0, uint16_t* vs0, float* rr0, float* pl0,
                                    uint8_t* kc1, uint16_t* ks1, uint8_t* vc1, uint16_t* vs1, float* rr1, float* pl1,
                                    uint8_t* kc2, uint16_t* ks2, uint8_t* vc2, uint16_t* vs2, float* rr2, float* pl2,
                                    uint8_t* kc3, uint16_t* ks3, uint8_t* vc3, uint16_t* vs3, float* rr3, float* pl3,
                                    const float* __restrict__ idx_kraw,
                                    const float* __restrict__ idx_k_norm,
                                    int idx_block, int n_rot, float theta_scale, float eps,
                                    const long long* __restrict__ at) {
    const int r = int(blockIdx.y);
    const long long p = at[2 * r];
    const long long trn = at[2 * r + 1];
    auto pick_kc = [&](int i) { switch (i) { case 0: return kc0; case 1: return kc1; case 2: return kc2; default: return kc3; } };
    auto pick_ks = [&](int i) { switch (i) { case 0: return ks0; case 1: return ks1; case 2: return ks2; default: return ks3; } };
    auto pick_vc = [&](int i) { switch (i) { case 0: return vc0; case 1: return vc1; case 2: return vc2; default: return vc3; } };
    auto pick_vs = [&](int i) { switch (i) { case 0: return vs0; case 1: return vs1; case 2: return vs2; default: return vs3; } };
    auto pick_rr = [&](int i) { switch (i) { case 0: return rr0; case 1: return rr1; case 2: return rr2; default: return rr3; } };
    auto pick_pl = [&](int i) { switch (i) { case 0: return pl0; case 1: return pl1; case 2: return pl2; default: return pl3; } };
    float* ring = pick_rr(r);
    float* pool = pick_pl(r);
    const bool prev_same = (idx_kraw && ring && r > 0 && pick_rr(r - 1) == ring);
    const long long p0_idx = prev_same ? at[2 * (r - 1)] : p;
    const float* idx_cur = idx_kraw ? (idx_kraw + size_t(prev_same ? (r - 1) : r) * 128u) : nullptr;
    q4_prep_5in1_body(
        qg + size_t(r) * 8192u, kraw + size_t(r) * 512u, vraw + size_t(r) * 512u,
        q_norm, k_norm, q_out + size_t(r) * 4096u,
        pick_kc(r), pick_ks(r), pick_vc(r), pick_vs(r),
        idx_kraw ? (idx_kraw + size_t(r) * 128u) : nullptr, idx_cur,
        idx_k_norm, ring, pool, idx_block, n_rot, theta_scale, p, p0_idx, trn, eps);
}

void q4_prep_5in1_rows_host_musa(const float* qg, const float* kraw, const float* vraw,
                                 const float* q_norm, const float* k_norm, float* q_out,
                                 const RowCaches& kc, const RowCaches& vc,
                                 const float* idx_kraw, const float* idx_k_norm,
                                 const Q4IdxRowPtrs& idx_rows, int idx_block,
                                 int n_rot, float theta_scale, float eps,
                                 int rows, const long long* at, void* stream) {
    if (rows <= 0 || rows > 8) return;
    const unsigned n_ctas = (idx_kraw && idx_block > 0) ? 21u : 20u;
    int base = 0;
    while (base < rows) {
        int chunk = (rows - base < 4) ? (rows - base) : 4;
        if (chunk == 4 && base + 4 < rows) {
            const bool same_idx = idx_kraw && idx_rows.raw_ring[base + 3] &&
                                  idx_rows.raw_ring[base + 3] == idx_rows.raw_ring[base + 4];
            const bool same_kv = kc.codes[base + 3] && kc.codes[base + 3] == kc.codes[base + 4];
            if (same_idx || same_kv) chunk = 3;
        }
        auto gkc = [&](int j) { return j < chunk ? static_cast<uint8_t*>(kc.codes[base + j]) : nullptr; };
        auto gks = [&](int j) { return j < chunk ? kc.scales[base + j] : nullptr; };
        auto gvc = [&](int j) { return j < chunk ? static_cast<uint8_t*>(vc.codes[base + j]) : nullptr; };
        auto gvs = [&](int j) { return j < chunk ? vc.scales[base + j] : nullptr; };
        auto grr = [&](int j) { return j < chunk ? idx_rows.raw_ring[base + j] : nullptr; };
        auto gpl = [&](int j) { return j < chunk ? idx_rows.pool[base + j] : nullptr; };
        hipLaunchKernelGGL(q4_prep_5in1_rows_host4_musa_kernel,
                           dim3(n_ctas, unsigned(chunk)), dim3(256), 0,
                           reinterpret_cast<hipStream_t>(stream),
                           qg + size_t(base) * 8192u, kraw + size_t(base) * 512u, vraw + size_t(base) * 512u,
                           q_norm, k_norm, q_out + size_t(base) * 4096u,
                           gkc(0), gks(0), gvc(0), gvs(0), grr(0), gpl(0),
                           gkc(1), gks(1), gvc(1), gvs(1), grr(1), gpl(1),
                           gkc(2), gks(2), gvc(2), gvs(2), grr(2), gpl(2),
                           gkc(3), gks(3), gvc(3), gvs(3), grr(3), gpl(3),
                           idx_kraw ? (idx_kraw + size_t(base) * 128u) : nullptr, idx_k_norm,
                           idx_block, n_rot, theta_scale, eps, at + 2 * base);
        base += chunk;
    }
    check_launch();
}
#endif
"""

GOLDEN_SEAMS_A = r"""
void q4rows(Qwen4* e, Qwen4::Block& b, int il, int n) {
    const auto* at = e->at_;
    const int dim = e->head_dim_, width = dim * e->n_kv_;
    const size_t kv = size_t(width), hq = size_t(e->n_head_) * size_t(dim);
    const float scale = e->attn_scale_;

    bool any_sparse = false;
    bool row_sparse[RowCaches::kMax]{};
    const auto row_room = [&](int64_t pos, int m) {
        const auto bound = std::exchange(e->pos_, pos);
        const int room = e->room(m);
        e->pos_ = bound;
        return room;
    };
    bool pair_only = n <= Q4IdxSeqs::kMax;
    if (b.idx_block > 0) {
        for (int i = 0; i < n;) {
            const auto& r = e->rows_of_[i];
            int m_slot = 1;
            while (i + m_slot < n && e->rows_of_[i + m_slot].seq == r.seq) ++m_slot;
            if (m_slot > 2) pair_only = false;
            bool slot_sparse = false;
            for (int j = 0; j < m_slot && !slot_sparse; j += 2) {
                const int m = std::min(2, m_slot - j);
                slot_sparse = row_room(r.pos + j, m) > e->qsa_dense_limit(b.idx_block);
            }
            if (slot_sparse) {
                any_sparse = true;
                if (i + m_slot <= RowCaches::kMax) {
                    for (int r_idx = i; r_idx < i + m_slot; ++r_idx) row_sparse[r_idx] = true;
                }
            }
            i += m_slot;
        }
    }

    bool rows_idx_done = false;
    bool rows_qkv_done = false;
    if (b.idx_block > 0) {
        if (any_sparse) {
            const Dev* w5[]{&b.wq, &b.wk, &b.wv, &b.idx_q_proj, &b.idx_k_proj};
            float* y5[]{e->qg_, e->kraw_, e->v_, e->idx_qraw_, e->idx_kraw_};
            if (e->lin_mixed(w5, y5, 5, n)) rows_idx_done = rows_qkv_done = true;
        } else {
            const Dev* w4[]{&b.wq, &b.wk, &b.wv, &b.idx_k_proj};
            float* y4[]{e->qg_, e->kraw_, e->v_, e->idx_kraw_};
            if (e->lin_mixed(w4, y4, 4, n)) rows_idx_done = rows_qkv_done = true;
        }
    }
    if (!rows_qkv_done) {
        const Dev* w3[]{&b.wq, &b.wk, &b.wv};
        float* y3[]{e->qg_, e->kraw_, e->v_};
        rows_qkv_done = e->lin_mixed(w3, y3, 3, n);
    }
    if (!rows_qkv_done) {
        e->lin(b.wq, e->xn_, e->qg_, n, e->xq_);
        e->lin_pair(b.wk, b.wv, e->xn_, e->kraw_, e->v_, n, e->xq_);
    }
    if (b.idx_block > 0) {
        if (!rows_idx_done) {
            if (any_sparse) {
                e->lin_pair(b.idx_q_proj, b.idx_k_proj, e->xn_, e->idx_qraw_, e->idx_kraw_, n, nullptr);
            } else {
                e->lin(b.idx_k_proj, e->xn_, e->idx_kraw_, n, e->xq_);
            }
        }
        if (any_sparse)
            head_norm_rope_rows(e->idx_qraw_, e->idx_dim_, fp(b.idx_q_norm), e->idx_q_, e->idx_dim_,
                                e->idx_heads_, e->n_rot_, e->theta_scale_, n, e->rms_eps_, e->st_,
                                e->sections_, at + 1);
    }
#if defined(__MUSA_BUILD__)
    static const bool qsa_5in1_on = true;
    const bool use_qsa_5in1_rows = qsa_5in1_on && !any_sparse && bh::q4_batch_attn_graph &&
        pair_only && saw() && at && n >= 1 && n <= 8 &&
        dim == 256 && e->n_head_ == 16 && e->n_kv_ == 2 &&
        (b.idx_block <= 0 || (e->idx_dim_ == 128 && b.idx_block <= 31));
    if (use_qsa_5in1_rows) {
        herd::saw4::q4_prep_5in1_rows_device_musa(e->qg_, e->kraw_, e->v_, fp(b.q_norm), fp(b.k_norm), e->q_,
            &plan->k, &plan->v, nullptr, nullptr, idx_rows, b.idx_block, e->n_rot_, e->theta_scale_, e->rms_eps_, n, at, e->st_);
        q4project_out(e, b, n);
        return;
    }
#endif
    const size_t score_floats = e->score_floats_;
    size_t score_need = 0, max_slice = 0;
    int dense_rows = 0, overflow_row = -1;
    const bh::qh::LayerState* seals[RowCaches::kMax]{};
    bool any_images = false;
    auto* state_ptr = providers[1] ? &bh::states()[e] : nullptr;
    if (!bh::q4_batch_attn_graph && at && n <= RowCaches::kMax) {
        for (int i = 0, m; i < n; i += m) {
            m = causal_rows(e->rows_of_, i, n);
            if (row_sparse[i]) continue;
            dense_rows += m;
        }
    }
    const bool overflow = saw() && state_ptr && state_ptr->q4_overflow_score;
#if defined(__MUSA_BUILD__)
    const bool use_qsa_5in1_host = !bh::q4_batch_attn_graph && qsa_5in1_on && !any_sparse &&
        pair_only && saw() && at && n >= 2 && n <= 8 &&
        dim == 256 && e->n_head_ == 16 && e->n_kv_ == 2 &&
        (b.idx_block <= 0 || (e->idx_dim_ == 128 && b.idx_block <= 31)) &&
        dense_rows == n && !any_images && (score_need <= score_floats || overflow);
#else
    const bool use_qsa_5in1_host = false;
#endif
    if (!use_qsa_5in1_host) {
        if (b.idx_block > 0) {
            if (pair_only) {
                q4_idx_store_pool_seqs(e->idx_kraw_, fp(b.idx_k_norm), seqs, at, e->idx_dim_, b.idx_block,
                                       e->n_rot_, e->theta_scale_, e->sections_, n, e->rms_eps_, e->st_);
            } else {
                q4_idx_store_pool(e->idx_kraw_, fp(b.idx_k_norm), nullptr, nullptr, e->idx_dim_, b.idx_block,
                                  e->n_rot_, e->theta_scale_, e->sections_, 0, 0, 1, e->rms_eps_, e->st_, at);
            }
        }
        const auto norm = [&](const float* in, int stride, const Dev& nw, float* out, int d, int h) {
            head_norm_rope_rows(in, stride, fp(nw), out, d, h, e->n_rot_, e->theta_scale_, n, e->rms_eps_,
                                e->st_, e->sections_, at + 1);
        };
        norm(e->qg_, 2 * dim, b.q_norm, e->q_, dim, e->n_head_);
        norm(e->kraw_, dim, b.k_norm, e->k_, dim, e->n_kv_);
    }
    if (!any_sparse && bh::q4_batch_attn_graph) {
        q4project_out(e, b, n);
        return;
    }
    if (dense_rows > 0 && !any_images && at && n <= RowCaches::kMax && (score_need <= score_floats || overflow)) {
        herd::saw4::RowCaches skc{}, svc{};
#if defined(__MUSA_BUILD__)
        if (use_qsa_5in1_host) {
            herd::saw4::Q4IdxRowPtrs idx_rows{};
            herd::saw4::q4_prep_5in1_rows_host_musa(
                e->qg_, e->kraw_, e->v_, fp(b.q_norm), fp(b.k_norm), e->q_,
                skc, svc, b.idx_block > 0 ? e->idx_kraw_ : nullptr,
                b.idx_block > 0 ? fp(b.idx_k_norm) : nullptr, idx_rows, b.idx_block,
                e->n_rot_, e->theta_scale_, e->rms_eps_, n, at, e->st_);
        } else
#endif
        if (saw()) {
#if defined(__MUSA_BUILD__)
            herd::saw4::store_kv_rows(e->k_, e->v_, skc, svc, int(kv), n, at, e->st_);
#endif
            herd::saw4::rotate_query_h128(e->q_, int(hq), n, e->st_);
        }
        herd::turbo3::attend_seqs_turbo3(seqs, dim, e->n_head_, e->n_kv_, scale, e->st_);
        bh::qh::decode_slots(compact, compact_count, e->score_, score_floats, scale, e->st_);
        q4project_out(e, b, n);
        return;
    }
    q4apply(e, b, c, r.seq, il, 0, 0, 1, at, 1, nullptr, false, true);
}
"""

# Golden Style B: distinct valid coding style (`for` loop, `--chunk`, `kc.codes` check, `idx_kraw ? 21 : 20`,
#                 `if (!any_sparse)` inverted order, `if (!use_qsa_5in1_host)` wrapper inside `else if (saw())`).
GOLDEN_HIP_B = (
    GOLDEN_HIP_A
    .replace("const unsigned n_ctas = (idx_kraw && idx_block > 0) ? 21u : 20u;",
             "const unsigned n_ctas = idx_kraw ? 21u : 20u;")
    .replace("int base = 0;\n    while (base < rows) {",
             "for (int base = 0; base < rows;) {")
    .replace(
        "        if (chunk == 4 && base + 4 < rows) {\n"
        "            const bool same_idx = idx_kraw && idx_rows.raw_ring[base + 3] &&\n"
        "                                  idx_rows.raw_ring[base + 3] == idx_rows.raw_ring[base + 4];\n"
        "            const bool same_kv = kc.codes[base + 3] && kc.codes[base + 3] == kc.codes[base + 4];\n"
        "            if (same_idx || same_kv) chunk = 3;\n"
        "        }",
        "        const int end = base + chunk;\n"
        "        if (chunk == 4 && end < rows && kc.codes[end - 1] == kc.codes[end]) --chunk;",
    )
    .replace("j < chunk ?", "(base + j) < rows ?")
)

GOLDEN_SEAMS_B = (
    GOLDEN_SEAMS_A
    .replace(
        "        if (any_sparse) {\n"
        "            const Dev* w5[]{&b.wq, &b.wk, &b.wv, &b.idx_q_proj, &b.idx_k_proj};\n"
        "            float* y5[]{e->qg_, e->kraw_, e->v_, e->idx_qraw_, e->idx_kraw_};\n"
        "            if (e->lin_mixed(w5, y5, 5, n)) rows_idx_done = rows_qkv_done = true;\n"
        "        } else {\n"
        "            const Dev* w4[]{&b.wq, &b.wk, &b.wv, &b.idx_k_proj};\n"
        "            float* y4[]{e->qg_, e->kraw_, e->v_, e->idx_kraw_};\n"
        "            if (e->lin_mixed(w4, y4, 4, n)) rows_idx_done = rows_qkv_done = true;\n"
        "        }",
        "        if (!any_sparse) {\n"
        "            const Dev* w4[]{&b.wq, &b.wk, &b.wv, &b.idx_k_proj};\n"
        "            float* y4[]{e->qg_, e->kraw_, e->v_, e->idx_kraw_};\n"
        "            if (e->lin_mixed(w4, y4, 4, n)) rows_idx_done = rows_qkv_done = true;\n"
        "        } else {\n"
        "            const Dev* w5[]{&b.wq, &b.wk, &b.wv, &b.idx_q_proj, &b.idx_k_proj};\n"
        "            float* y5[]{e->qg_, e->kraw_, e->v_, e->idx_qraw_, e->idx_kraw_};\n"
        "            if (e->lin_mixed(w5, y5, 5, n)) rows_idx_done = rows_qkv_done = true;\n"
        "        }",
    )
    .replace(
        "            if (any_sparse) {\n"
        "                e->lin_pair(b.idx_q_proj, b.idx_k_proj, e->xn_, e->idx_qraw_, e->idx_kraw_, n, nullptr);\n"
        "            } else {\n"
        "                e->lin(b.idx_k_proj, e->xn_, e->idx_kraw_, n, e->xq_);\n"
        "            }",
        "            if (!any_sparse) {\n"
        "                e->lin(b.idx_k_proj, e->xn_, e->idx_kraw_, n, nullptr);\n"
        "            } else {\n"
        "                e->lin_pair(b.idx_q_proj, b.idx_k_proj, e->xn_, e->idx_qraw_, e->idx_kraw_, n, nullptr);\n"
        "            }",
    )
    .replace("use_qsa_5in1_host", "use_qsa_5in1_rows_host")
)

# Golden Style C: Two-stage done-flag (`host_5in1_done = true`) + `has_idx` bool + `base + chunk` comparison + `off < chunk ? (base + off) : base` clamp.
GOLDEN_HIP_C = (
    GOLDEN_HIP_A
    .replace(
        "const unsigned n_ctas = (idx_kraw && idx_block > 0) ? 21u : 20u;\n    int base = 0;\n    while (base < rows) {",
        "const bool has_idx = (idx_kraw && idx_k_norm && idx_block > 0);\n    const unsigned n_ctas = has_idx ? 21u : 20u;\n    for (int base = 0; base < rows; ) {",
    )
    .replace(
        "        if (chunk == 4 && base + 4 < rows) {\n"
        "            const bool same_idx = idx_kraw && idx_rows.raw_ring[base + 3] &&\n"
        "                                  idx_rows.raw_ring[base + 3] == idx_rows.raw_ring[base + 4];\n"
        "            const bool same_kv = kc.codes[base + 3] && kc.codes[base + 3] == kc.codes[base + 4];\n"
        "            if (same_idx || same_kv) chunk = 3;\n"
        "        }",
        "        if (base + chunk < rows) {\n"
        "            const bool same_kv = (kc.codes[base + chunk] == kc.codes[base + chunk - 1]);\n"
        "            const bool same_idx = has_idx && idx_rows.raw_ring[base + chunk] &&\n"
        "                                  idx_rows.raw_ring[base + chunk] == idx_rows.raw_ring[base + chunk - 1];\n"
        "            if (same_kv || same_idx) --chunk;\n"
        "        }",
    )
    .replace("j < chunk ? static_cast<uint8_t*>(kc.codes[base + j]) : nullptr",
             "static_cast<uint8_t*>(kc.codes[j < chunk ? (base + j) : base])")
)

GOLDEN_SEAMS_C = (
    GOLDEN_SEAMS_A
    .replace(
        "#if defined(__MUSA_BUILD__)\n"
        "    const bool use_qsa_5in1_host = !bh::q4_batch_attn_graph && qsa_5in1_on && !any_sparse &&\n"
        "        pair_only && saw() && at && n >= 2 && n <= 8 &&\n"
        "        dim == 256 && e->n_head_ == 16 && e->n_kv_ == 2 &&\n"
        "        (b.idx_block <= 0 || (e->idx_dim_ == 128 && b.idx_block <= 31)) &&\n"
        "        dense_rows == n && !any_images && (score_need <= score_floats || overflow);\n"
        "#else\n"
        "    const bool use_qsa_5in1_host = false;\n"
        "#endif\n"
        "    if (!use_qsa_5in1_host) {\n"
        "        if (b.idx_block > 0) {",
        "#if defined(__MUSA_BUILD__)\n"
        "    bool host_5in1_done = false;\n"
        "    herd::saw4::RowCaches host_skc{}, host_svc{};\n"
        "    const bool use_qsa_5in1_rows_host = !bh::q4_batch_attn_graph && qsa_5in1_on && !any_sparse &&\n"
        "        pair_only && saw() && at && n >= 2 && n <= 8 &&\n"
        "        dim == 256 && e->n_head_ == 16 && e->n_kv_ == 2 &&\n"
        "        (b.idx_block <= 0 || (e->idx_dim_ == 128 && b.idx_block <= 31)) &&\n"
        "        dense_rows == n && !any_images && (score_need <= score_floats || overflow);\n"
        "    if (use_qsa_5in1_rows_host) {\n"
        "        herd::saw4::Q4IdxRowPtrs idx_rows{};\n"
        "        herd::saw4::q4_prep_5in1_rows_host_musa(\n"
        "            e->qg_, e->kraw_, e->v_, fp(b.q_norm), fp(b.k_norm), e->q_,\n"
        "            host_skc, host_svc, b.idx_block > 0 ? e->idx_kraw_ : nullptr,\n"
        "            b.idx_block > 0 ? fp(b.idx_k_norm) : nullptr, idx_rows, b.idx_block,\n"
        "            e->n_rot_, e->theta_scale_, e->rms_eps_, n, at, e->st_);\n"
        "        host_5in1_done = true;\n"
        "    }\n"
        "#else\n"
        "    constexpr bool host_5in1_done = false;\n"
        "#endif\n"
        "    if (!host_5in1_done && b.idx_block > 0) {",
    )
    .replace(
        "        const auto norm = [&](const float* in, int stride, const Dev& nw, float* out, int d, int h) {\n"
        "            head_norm_rope_rows(in, stride, fp(nw), out, d, h, e->n_rot_, e->theta_scale_, n, e->rms_eps_,\n"
        "                                e->st_, e->sections_, at + 1);\n"
        "        };\n"
        "        norm(e->qg_, 2 * dim, b.q_norm, e->q_, dim, e->n_head_);\n"
        "        norm(e->kraw_, dim, b.k_norm, e->k_, dim, e->n_kv_);\n"
        "    }",
        "    if (!host_5in1_done) {\n"
        "        const auto norm = [&](const float* in, int stride, const Dev& nw, float* out, int d, int h) {\n"
        "            head_norm_rope_rows(in, stride, fp(nw), out, d, h, e->n_rot_, e->theta_scale_, n, e->rms_eps_,\n"
        "                                e->st_, e->sections_, at + 1);\n"
        "        };\n"
        "        norm(e->qg_, 2 * dim, b.q_norm, e->q_, dim, e->n_head_);\n"
        "        norm(e->kraw_, dim, b.k_norm, e->k_, dim, e->n_kv_);\n"
        "    }",
    )
    .replace(
        "#if defined(__MUSA_BUILD__)\n"
        "        if (use_qsa_5in1_host) {\n"
        "            herd::saw4::Q4IdxRowPtrs idx_rows{};\n"
        "            herd::saw4::q4_prep_5in1_rows_host_musa(\n"
        "                e->qg_, e->kraw_, e->v_, fp(b.q_norm), fp(b.k_norm), e->q_,\n"
        "                skc, svc, b.idx_block > 0 ? e->idx_kraw_ : nullptr,\n"
        "                b.idx_block > 0 ? fp(b.idx_k_norm) : nullptr, idx_rows, b.idx_block,\n"
        "                e->n_rot_, e->theta_scale_, e->rms_eps_, n, at, e->st_);\n"
        "        } else\n"
        "#endif\n"
        "        if (saw()) {\n"
        "#if defined(__MUSA_BUILD__)\n"
        "            herd::saw4::store_kv_rows(e->k_, e->v_, skc, svc, int(kv), n, at, e->st_);\n"
        "#endif\n"
        "            herd::saw4::rotate_query_h128(e->q_, int(hq), n, e->st_);\n"
        "        }",
        "        if (!host_5in1_done) {\n"
        "            if (saw()) {\n"
        "#if defined(__MUSA_BUILD__)\n"
        "                herd::saw4::store_kv_rows(e->k_, e->v_, skc, svc, int(kv), n, at, e->st_);\n"
        "#endif\n"
        "                herd::saw4::rotate_query_h128(e->q_, int(hq), n, e->st_);\n"
        "            }\n"
        "        }",
    )
)


def make_mutants() -> List[Tuple[str, str, str, str, str]]:
    """Return 22 single-point mutants: (name, expected_req, hpp, hip, seams)."""
    mutants: List[Tuple[str, str, str, str, str]] = []

    def add(name: str, req: str, hpp: str = GOLDEN_HPP_A, hip: str = GOLDEN_HIP_A, seams: str = GOLDEN_SEAMS_A) -> None:
        mutants.append((name, req, hpp, hip, seams))

    # M01: Late any_sparse scan (after lin_mixed)
    m01 = GOLDEN_SEAMS_A.replace(
        "    bool rows_idx_done = false;",
        "    bool _early = e->lin_mixed(nullptr, nullptr, 3, n);\n    bool rows_idx_done = false;",
    )
    # Better: move lin_mixed call before `bool any_sparse`
    m01 = GOLDEN_SEAMS_A.replace(
        "    bool any_sparse = false;",
        "    e->lin(b.wq, e->xn_, e->qg_, n, e->xq_);\n    bool any_sparse = false;",
    )
    add("M01_late_any_sparse_scan", "R1_EARLY_SPARSE_SCAN", seams=m01)

    # M02: Dense !any_sparse still passes &b.idx_q_proj to lin_mixed
    m02 = GOLDEN_SEAMS_A.replace(
        "const Dev* w4[]{&b.wq, &b.wk, &b.wv, &b.idx_k_proj};",
        "const Dev* w4[]{&b.wq, &b.wk, &b.wv, &b.idx_q_proj, &b.idx_k_proj};",
    )
    add("M02_dense_passes_idx_q_in_lin_mixed", "R2_SKIP_IDXQ_ON_DENSE", seams=m02)

    # M03: `!rows_idx_done` fallback still unconditionally calls lin_pair(idx_q_proj, idx_k_proj) (B=4/8 n>=3 trap!)
    m03 = GOLDEN_SEAMS_A.replace(
        "            if (any_sparse) {\n"
        "                e->lin_pair(b.idx_q_proj, b.idx_k_proj, e->xn_, e->idx_qraw_, e->idx_kraw_, n, nullptr);\n"
        "            } else {\n"
        "                e->lin(b.idx_k_proj, e->xn_, e->idx_kraw_, n, e->xq_);\n"
        "            }",
        "            e->lin_pair(b.idx_q_proj, b.idx_k_proj, e->xn_, e->idx_qraw_, e->idx_kraw_, n, nullptr);",
    )
    add("M03_dense_fallback_calls_lin_pair_idxq", "R2_SKIP_IDXQ_ON_DENSE", seams=m03)

    # M04: Sparse path accidentally drops idx_q_proj in lin_mixed
    m04 = GOLDEN_SEAMS_A.replace(
        "const Dev* w5[]{&b.wq, &b.wk, &b.wv, &b.idx_q_proj, &b.idx_k_proj};",
        "const Dev* w5[]{&b.wq, &b.wk, &b.wv, &b.idx_k_proj};",
    )
    add("M04_sparse_drops_idx_q_proj", "R2_SKIP_IDXQ_ON_DENSE", seams=m04)

    # M05: `head_norm_rope_rows(e->idx_qraw_, ...)` runs unconditionally even when !any_sparse
    m05 = GOLDEN_SEAMS_A.replace(
        "        if (any_sparse)\n            head_norm_rope_rows(e->idx_qraw_,",
        "        head_norm_rope_rows(e->idx_qraw_,",
    )
    add("M05_unconditional_idx_q_norm", "R2_SKIP_IDXQ_ON_DENSE", seams=m05)

    # M06: saw4_gpu.hpp decl placed outside `#if defined(__MUSA_BUILD__)`
    m06 = GOLDEN_HPP_A.replace(
        "#endif\n}",
        "#endif\nvoid q4_prep_5in1_rows_host_musa(const float*, const float*, const float*, const float*, const float*, float*, const RowCaches&, const RowCaches&, const float*, const float*, const Q4IdxRowPtrs&, int, int, float, float, int, const long long*, void*);\n}",
    ).replace(
        "void q4_prep_5in1_rows_host_musa(const float* qg, const float* kraw, const float* vraw,\n"
        "                                 const float* q_norm, const float* k_norm, float* q_out,\n"
        "                                 const RowCaches& kc, const RowCaches& vc,\n"
        "                                 const float* idx_kraw, const float* idx_k_norm,\n"
        "                                 const Q4IdxRowPtrs& idx_rows, int idx_block,\n"
        "                                 int n_rot, float theta_scale, float eps,\n"
        "                                 int rows, const long long* at, void* stream);",
        "",
    )
    add("M06_hpp_decl_outside_musa_guard", "R3_HPP_MUSA_DECL", hpp=m06)

    # M07: host4 kernel takes RowCaches by value (1024 B/thread LMEM bomb!)
    m07 = GOLDEN_HIP_A.replace(
        "uint8_t* kc0, uint16_t* ks0,",
        "RowCaches kc_byval, uint8_t* kc0, uint16_t* ks0,",
    )
    add("M07_host4_byval_rowcaches_lmem_bomb", "R4_HOST4_KERNEL_0LMEM", hip=m07)

    # M08: host4 kernel takes `const RowCaches*` (GPU segfault on host stack ptr!)
    m08 = GOLDEN_HIP_A.replace(
        "uint8_t* kc0, uint16_t* ks0,",
        "const RowCaches* kc, uint8_t* kc0, uint16_t* ks0,",
    )
    add("M08_host4_host_ptr_rowcaches_segfault", "R4_HOST4_KERNEL_0LMEM", hip=m08)

    # M09: host4 kernel declares local stack pointer array `uint8_t* kcs[4]` (LMEM spill!)
    m09 = GOLDEN_HIP_A.replace(
        "    const int r = int(blockIdx.y);",
        "    uint8_t* kcs[4] = {kc0, kc1, kc2, kc3};\n    const int r = int(blockIdx.y);",
    )
    add("M09_host4_local_stack_array_lmem", "R4_HOST4_KERNEL_0LMEM", hip=m09)

    # M10: host4 kernel drops prev_same propagation
    m10 = GOLDEN_HIP_A.replace(
        "    const bool prev_same = (idx_kraw && ring && r > 0 && pick_rr(r - 1) == ring);\n"
        "    const long long p0_idx = prev_same ? at[2 * (r - 1)] : p;\n"
        "    const float* idx_cur = idx_kraw ? (idx_kraw + size_t(prev_same ? (r - 1) : r) * 128u) : nullptr;",
        "    const long long p0_idx = p;\n"
        "    const float* idx_cur = idx_kraw ? (idx_kraw + size_t(r) * 128u) : nullptr;",
    )
    add("M10_host4_broken_prev_same", "R4_HOST4_KERNEL_0LMEM", hip=m10)

    # M11: Host launcher omits same-seq shrink 4 -> 3
    m11 = GOLDEN_HIP_A.replace("if (same_idx || same_kv) chunk = 3;", "if (false) (void)same_idx;")
    add("M11_host_naive_fixed4_no_shrink", "R5_HOST_CHUNK_NO_SPLIT", hip=m11)

    # M12: Host launcher removes `while (base < rows)` loop (hardcoded 2-chunk bug)
    m12 = GOLDEN_HIP_A.replace("while (base < rows) {", "if (base < rows) {")
    add("M12_host_hardcoded_two_chunks", "R5_HOST_CHUNK_NO_SPLIT", hip=m12)

    # M13: Host launcher forgets `at + 2 * base` offset across chunks
    m13 = GOLDEN_HIP_A.replace("eps, at + 2 * base);", "eps, at);")
    add("M13_host_missing_at_offset", "R5_HOST_CHUNK_NO_SPLIT", hip=m13)

    # M14: Host launcher hardcodes grid `20u` (misses blk==20 idx_store_pool CTA)
    m14 = GOLDEN_HIP_A.replace("const unsigned n_ctas = (idx_kraw && idx_block > 0) ? 21u : 20u;",
                               "const unsigned n_ctas = 20u;")
    add("M14_host_wrong_grid_fixed_20", "R5_HOST_CHUNK_NO_SPLIT", hip=m14)

    # M15: Host launcher omits `< chunk` slot clamp
    m15 = GOLDEN_HIP_A.replace("j < chunk ?", "true ?")
    add("M15_host_missing_slot_clamp", "R5_HOST_CHUNK_NO_SPLIT", hip=m15)

    # M16: q4rows gate omits `!any_images`
    m16 = GOLDEN_SEAMS_A.replace("dense_rows == n && !any_images && (score_need <= score_floats || overflow)",
                                 "dense_rows == n && (score_need <= score_floats || overflow)")
    add("M16_q4rows_missing_any_images_guard", "R6_NONGRAPH_5IN1_SAFE_GATE", seams=m16)

    # M17: q4rows gate omits `(score_need <= score_floats || overflow)`
    m17 = GOLDEN_SEAMS_A.replace("dense_rows == n && !any_images && (score_need <= score_floats || overflow)",
                                 "dense_rows == n && !any_images")
    add("M17_q4rows_missing_score_overflow_guard", "R6_NONGRAPH_5IN1_SAFE_GATE", seams=m17)

    # M18: q4rows gate omits `dense_rows == n`
    m18 = GOLDEN_SEAMS_A.replace("dense_rows == n && !any_images", "dense_rows > 0 && !any_images")
    add("M18_q4rows_missing_dense_rows_eq_n", "R6_NONGRAPH_5IN1_SAFE_GATE", seams=m18)

    # M19: q4rows forgets to skip `store_kv_rows` + `rotate_query_h128` after `q4_prep_5in1_rows_host_musa`
    m19 = GOLDEN_SEAMS_A.replace("        } else\n#endif\n        if (saw()) {",
                                 "        }\n#endif\n        if (saw()) {")
    add("M19_q4rows_dup_store_kv_and_rotate_q", "R7_NO_DUP_AND_CLEAN_FALLBACK", seams=m19)

    # M20: q4rows runs `norm(q)` outside `!use_qsa_5in1_host` guard
    m20 = GOLDEN_SEAMS_A.replace(
        "    if (!use_qsa_5in1_host) {\n",
        "    norm(e->qg_, 2 * dim, b.q_norm, e->q_, dim, e->n_head_);\n    if (!use_qsa_5in1_host) {\n",
    )
    add("M20_q4rows_unskipped_norm_q", "R7_NO_DUP_AND_CLEAN_FALLBACK", seams=m20)

    # M21: Two-stage done-flag set unconditionally outside `if (use_qsa_5in1_host)` (poisons fallback!)
    m21 = GOLDEN_SEAMS_C.replace("host_5in1_done = true;", "").replace(
        "    if (!host_5in1_done && b.idx_block > 0) {",
        "    host_5in1_done = true;\n    if (!host_5in1_done && b.idx_block > 0) {",
    )
    add("M21_done_flag_set_unconditionally", "R7_NO_DUP_AND_CLEAN_FALLBACK", seams=m21)

    # M22: `q4_prep_5in1_rows_host_musa` called outside `#if defined(__MUSA_BUILD__)` guard (breaks CUDA build!)
    m22 = GOLDEN_SEAMS_A.replace(
        "#if defined(__MUSA_BUILD__)\n        if (use_qsa_5in1_host) {",
        "        if (use_qsa_5in1_host) {",
    ).replace(
        "        } else\n#endif\n        if (saw()) {",
        "        } else\n        if (saw()) {",
    )
    add("M22_host_5in1_call_outside_musa_guard", "R6_NONGRAPH_5IN1_SAFE_GATE", seams=m22)

    return mutants


# =============================================================================
# 6. Unit Test Suite
# =============================================================================


class WaveM9COracleAndCCTTests(unittest.TestCase):
    """Independent behavioral oracles & Algorithm-G CCT table."""

    def test_exhaustive_chunking_all_87_wlen_partitions(self) -> None:
        """Exhaustively test all 87 partitions of wlens in {1,2} for total_rows in 1..8."""
        total_cases = 0
        for total_rows in range(1, 9):
            parts = all_wlen_partitions(total_rows)
            for wlens in parts:
                for idx_block in (1, 4, 8):
                    # Choose pos so every 2-row seq lands right on an idx_block pooling boundary!
                    base_pos = [idx_block * (s + 2) - w for s, w in enumerate(wlens)]
                    rows = build_batch_rows(wlens, base_pos)

                    # Unchunked single-launch device oracle (slot_cap=8)
                    ring_ref: Dict[int, Dict[int, float]] = {}
                    for s, p0 in enumerate(base_pos):
                        ring_ref[s] = {pk: float((s + 1) * 10 + pk) for pk in range(max(0, p0 - 32), p0)}
                    pool_ref: Dict[int, Dict[int, float]] = {}
                    ref_traces = simulate_kernel_launch(rows, True, idx_block, ring_ref, pool_ref, slot_cap=8)

                    # Host4 chunked with same-seq shrink
                    chunks, traces, ring_got, pool_got = run_host4_chunked(
                        rows, True, idx_block, shrink_on_same_seq=True
                    )
                    # Every chunk has 1 <= len <= 4 and covers [0..total_rows) exactly once
                    covered = []
                    for lo, hi in chunks:
                        self.assertGreaterEqual(hi - lo, 1)
                        self.assertLessEqual(hi - lo, 4)
                        # Zero cross-chunk same-seq split!
                        if hi < total_rows:
                            self.assertNotEqual(
                                rows[hi - 1].seq, rows[hi].seq,
                                f"Split same seq across chunk boundary ({hi-1}, {hi}) for wlens={wlens}",
                            )
                        covered.extend(range(lo, hi))
                    self.assertEqual(covered, list(range(total_rows)))
                    # Bit-identical traces, ring writes, and pooled outputs vs unchunked device oracle
                    self.assertEqual(traces, ref_traces, f"Trace mismatch for wlens={wlens}, idx_block={idx_block}")
                    self.assertEqual(ring_got, ring_ref)
                    self.assertEqual(pool_got, pool_ref)
                    total_cases += 1
        self.assertEqual(total_cases, 87 * 3)

    def test_adversarial_counterexamples_falsify_naive_shortcuts(self) -> None:
        """Prove naive fixed-4 chunking fails on [1,2,2,1] and hardcoded 2-chunk fails on [1,2,2,1,2]."""
        # Counterexample 1: [1, 2, 2, 1] splits S2 across chunk boundary (3, 4) under naive fixed-4!
        wlens1 = (1, 2, 2, 1)
        rows1 = build_batch_rows(wlens1, [7, 6, 6, 7])  # S2 pos=(6, 7), idx_block=8 -> pool triggers at pos=7
        chunks_bad, traces_bad, _, _ = run_host4_chunked(rows1, True, 8, shrink_on_same_seq=False)
        self.assertEqual(chunks_bad, [(0, 4), (4, 6)])
        # Row 4 is S2's second row, yet naive fixed-4 sets prev_same=False and p0_idx=7 instead of 6!
        self.assertFalse(traces_bad[4][1], "Expected naive fixed-4 to lose prev_same on split row 4")
        self.assertEqual(traces_bad[4][2], 7)

        chunks_ok, traces_ok, _, _ = run_host4_chunked(rows1, True, 8, shrink_on_same_seq=True)
        self.assertEqual(chunks_ok, [(0, 3), (3, 6)])
        self.assertTrue(traces_ok[4][1])
        self.assertEqual(traces_ok[4][2], 6)

        # Counterexample 2: [1, 2, 2, 1, 2] (8 rows) triggers shrink TWICE -> 3 chunks (3+3+2)!
        # Hardcoded 2-chunk implementation launches chunk1 of size 5 (>4) and corrupts row 7 onto slot 3!
        wlens2 = (1, 2, 2, 1, 2)
        rows2 = build_batch_rows(wlens2, [7, 6, 6, 7, 6])
        chunks_2bug, traces_2bug, _, _ = run_host4_chunked(
            rows2, True, 8, shrink_on_same_seq=True, max_2_chunks_bug=True
        )
        self.assertEqual(chunks_2bug, [(0, 3), (3, 8)])
        # Row 7 (seq=4) got silently redirected to slot 3 (seq=3 -> rows2[6].seq == 4, wait slot3 of rows2[3:8] is rows2[6])
        # Actually verify chunk size > 4 directly and verify trace mismatch on [1, 2, 2, 2, 1] where rows[6].seq!=rows[7].seq!
        self.assertGreater(chunks_2bug[1][1] - chunks_2bug[1][0], 4)

        wlens3 = (1, 2, 2, 2, 1)  # S0, S1, S1, S2, S2, S3, S3, S4 -> chunks must be (0,3),(3,7),(7,8)!
        rows3 = build_batch_rows(wlens3, [7, 6, 6, 6, 7])
        _, traces_3bug, _, _ = run_host4_chunked(rows3, True, 8, shrink_on_same_seq=True, max_2_chunks_bug=True)
        chunks_3ok, traces_3ok, _, _ = run_host4_chunked(rows3, True, 8, shrink_on_same_seq=True)
        self.assertEqual(chunks_3ok, [(0, 3), (3, 7), (7, 8)])
        # Under 2-chunk bug, row 7 (seq=4) clobbers seq=3 (slot 3 of rows3[3:8])!
        self.assertEqual(traces_3bug[7][0], 3)
        self.assertEqual(traces_3ok[7][0], 4)

    def test_algorithm_g_cct_table_outcomes(self) -> None:
        """Verify all 20 Algorithm-G CCT rows match their derived contract outcome signatures."""
        covered_reqs = set()
        for case, expected in CCT_TABLE:
            with self.subTest(case=case.name):
                got = q4rows_contract_oracle(case)
                self.assertEqual(got, expected)
                # Core safety invariant: fallback path MUST always remain clean
                self.assertTrue(got.fallback_clean)
                # Core mutual exclusion: never both skipped_separate_prep and ran_store_kv_and_rot
                self.assertFalse(got.skipped_separate_prep and got.ran_store_kv_and_rot)
                # Core M9-C1 invariant: idx_q_norm runs iff has_idx && any_sparse
                self.assertEqual(got.ran_idx_q_norm, case.has_idx and case.any_sparse)
                covered_reqs.update(case.req_subset)
        # Every runtime requirement in q4rows must be exercised by at least one CCT witness
        self.assertTrue({"R1_EARLY_SPARSE_SCAN", "R2_SKIP_IDXQ_ON_DENSE", "R5_HOST_CHUNK_NO_SPLIT",
                         "R6_NONGRAPH_5IN1_SAFE_GATE", "R7_NO_DUP_AND_CLEAN_FALLBACK"}.issubset(covered_reqs))


class WaveM9CMetaQATests(unittest.TestCase):
    """Closed-loop Meta-QA: 0 FP on 3 heterogeneous Golden styles, 100% kill on 22 targeted mutants."""

    def test_golden_styles_zero_false_positives(self) -> None:
        for style_name, hpp, hip, seams in (
            ("Style_A", GOLDEN_HPP_A, GOLDEN_HIP_A, GOLDEN_SEAMS_A),
            ("Style_B", GOLDEN_HPP_A, GOLDEN_HIP_B, GOLDEN_SEAMS_B),
            ("Style_C_two_stage_done_flag", GOLDEN_HPP_A, GOLDEN_HIP_C, GOLDEN_SEAMS_C),
        ):
            with self.subTest(style=style_name):
                viols = audit_wave_m9c(hpp, hip, seams)
                self.assertEqual(viols, [], f"Golden {style_name} had false positives: {viols}")

    def test_22_targeted_mutants_100_percent_killed(self) -> None:
        mutants = make_mutants()
        self.assertEqual(len(mutants), 22)
        for name, expected_req, hpp, hip, seams in mutants:
            with self.subTest(mutant=name):
                viols = audit_wave_m9c(hpp, hip, seams)
                hit_reqs = {x.req for x in viols}
                self.assertIn(
                    expected_req,
                    hit_reqs,
                    f"Mutant {name} survived! Expected req={expected_req}, got={viols}",
                )


class WaveM9CLiveRepoTests(unittest.TestCase):
    """Live repository contract audit against actual source files."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.hpp_src = SAW4_HPP.read_text(encoding="utf-8")
        cls.hip_src = SAW4_HIP.read_text(encoding="utf-8")
        cls.seams_src = SEAMS_CPP.read_text(encoding="utf-8")

    def test_live_m9c1_early_sparse_scan_and_skip_idxq(self) -> None:
        viols = audit_m9c1_seams(self.seams_src)
        self.assertEqual(
            viols,
            [],
            "Wave M9-C1 violations in features/turboquant-kv/src/seams_cuda.cpp:\n"
            + "\n".join(f"  [{x.req}] {x.code}: {x.detail}" for x in viols),
        )

    def test_live_m9c2_saw4_hpp_decl(self) -> None:
        viols = audit_m9c2_hpp(self.hpp_src)
        self.assertEqual(
            viols,
            [],
            "Wave M9-C2 violations in features/turboquant-kv/include/saw4_gpu.hpp:\n"
            + "\n".join(f"  [{x.req}] {x.code}: {x.detail}" for x in viols),
        )

    def test_live_m9c2_saw4_hip_host4_kernel_and_chunking(self) -> None:
        viols = audit_m9c2_hip(self.hip_src)
        self.assertEqual(
            viols,
            [],
            "Wave M9-C2 violations in features/turboquant-kv/src/saw4.hip:\n"
            + "\n".join(f"  [{x.req}] {x.code}: {x.detail}" for x in viols),
        )

    def test_live_m9c2_seams_nongraph_5in1_safe_wiring(self) -> None:
        viols = audit_m9c2_seams(self.seams_src)
        self.assertEqual(
            viols,
            [],
            "Wave M9-C2 violations in features/turboquant-kv/src/seams_cuda.cpp:\n"
            + "\n".join(f"  [{x.req}] {x.code}: {x.detail}" for x in viols),
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
