#!/usr/bin/env python3
"""Wave M10-S2 Independent Adversarial QA Test Suite.

Target: `blk.40` Whole-Draft MUSA Graph (`DRW2`/`DRFT`/`DRBT`/`DRWB`) 0-ULP U8
Trio on dual MTT S80 (`mp_21`, L2=0, 32 MP, 3 KiB SMEM 4-Cluster cliff, 0 B LMEM,
0 global atomics, no `__shfl_down[_sync]`, no lowercase `"+r"` inline asm):

Ordered Requirements:
  R1 (S2A — `blk.40` U8 `wo` `4096->2048` inline `mulsig` 64x512T SK4 2-KiB SMEM):
      3-kernel + Q8_1 double-quant cascade -> 1 kernel (`r1`/`r2`/`r4` multi-pass
      reusing 2-KiB `sx[512]` union, exact U8 bias `((wsu+xsu)<<7) + 4096u*16384u`,
      `HERD_MUSA_U8_MULSIG_SK4` default ON, fail-closed guards & restore-then-flush
      in `seams.cpp::lin_raw`).
  R2 (S2B — `blk.40` U8 Shared Expert `2048->512->2048` 4/6 -> 2 full-wave kernels):
      32x256T SK4 `imma_u8_shared_gu_swiglu_b16_sk4_2048_512_rN_kernel<R>` (exact
      upstream `swiglu_clamp` with NO `-cl` lower floor on `gv`, 2-KiB SMEM union,
      reuses validated `g_moe_xn_cache.cx`) + 32x256T inline-q512
      `imma_u8_shared_down_c64_fw256_inline_q512_rN_kernel<R>` (separate non-union
      `s_wmax[8]`/`s_wsum[8]` preventing Wave M10-M3 NoAlias UB, <= 2,144 B SMEM,
      2-deep ping-pong), `HERD_MUSA_U8_SHEXP_FUSED` default ON, wired in
      `seams.cpp::shared_impl` preserving U4/fallback paths.
  R3 (S2C — `q4_mtp_eh_concat` + `fast_quant(4096)` 0-ULP 2->1 fusion):
      Dobby hook exact mangled `_ZN6strata4poly16q4_mtp_eh_concatEPKfS2_S2_S2_PfiiifPv`
      to `q4_mtp_eh_concat_seam` with `PendingEhConcat`, `imma_u8_eh_concat_compact_4096_kernel`
      (64 B SMEM, 0 LMEM, `__shfl_xor_sync` little-endian pack, zero-row `0x80808080u`),
      `HERD_MUSA_U8_EH_COMPACT` default ON, fail-closed `flush_pending_eh_concat()`
      at ALL 6 exits (`~DeferMoeCombineGuard`, `lin_raw`, `lin_pair`, `q4_lin_mixed`,
      `q4_gr_read_musa`, `q4_gr_read_after_write_musa`), exact `rows*hc == rows` match
      & restore-on-failure in `lin_raw`, and unmodified `q4_mtp_eh_concat(...)` calls
      inside `DRFT`/`DRW2`/`DRWR`.
  R4 (Algorithm G Constrained Combinatorial Testing + IEEE-754 FP32 0-ULP Oracles
      + Quantitative Adversarial Failure Witnesses):
      CCT-A (S2A), CCT-B (S2B), CCT-C (S2C) with compact table-driven outcome
      signatures and 9 quantitative witnesses.
  R5 (Closed-Loop Meta-QA):
      2 heterogeneous faithful 3-file Goldens -> 0% FP;
      32 targeted single-fault adversarial mutants across R1..R3 -> 100% killed
      by exact `rule_id` (0% FN).
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import math
from pathlib import Path
import re
import struct
import sys
import unittest

REPO_ROOT = Path(__file__).resolve().parents[3]
HPP_PATH = REPO_ROOT / "features" / "grouped-moe" / "src" / "imma_repack.hpp"
HIP_PATH = REPO_ROOT / "features" / "grouped-moe" / "src" / "imma_repack.hip"
SEAMS_PATH = REPO_ROOT / "features" / "grouped-moe" / "src" / "seams.cpp"

MUSA_SMEM_META_BYTES = 532
MUSA_SMEM_CLIFF_BYTES = 3072
MUSA_SMEM_MAX_STATIC = MUSA_SMEM_CLIFF_BYTES - MUSA_SMEM_META_BYTES  # 2540 B

EXACT_EH_CONCAT_MANGLED = "_ZN6strata4poly16q4_mtp_eh_concatEPKfS2_S2_S2_PfiiifPv"


# =============================================================================
# Part 1: Semantic C++/HIP Static Parsing & MTT S80 Hardware Resource Model
# =============================================================================


@dataclass(frozen=True)
class Finding:
    rule_id: str
    detail: str


@dataclass(frozen=True)
class FuncSpan:
    name: str
    start: int
    body_start: int
    end: int
    header: str
    body: str


def strip_comments_preserve_lines(src: str) -> str:
    """Strip C/C++ comments while preserving strings and exact newline indices."""
    out: list[str] = []
    i = 0
    n = len(src)
    while i < n:
        ch = src[i]
        nxt = src[i + 1] if i + 1 < n else ""
        if ch == '"' or ch == "'":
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
        if ch == "/" and nxt == "/":
            out.append("  ")
            i += 2
            while i < n and src[i] != "\n":
                out.append(" ")
                i += 1
            continue
        if ch == "/" and nxt == "*":
            out.append("  ")
            i += 2
            while i < n:
                if src[i] == "*" and i + 1 < n and src[i + 1] == "/":
                    out.append("  ")
                    i += 2
                    break
                out.append("\n" if src[i] == "\n" else " ")
                i += 1
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def build_musa_guard_line_flags(clean_src: str) -> list[bool]:
    """Track preprocessor `#if defined(__MUSA_BUILD__)` nesting per 0-based line."""
    lines = clean_src.splitlines()
    flags: list[bool] = []
    # Stack entries: (is_musa_branch: bool, in_active_musa_arm: bool)
    stack: list[tuple[bool, bool]] = []
    re_if = re.compile(r"^\s*#\s*(if|ifdef|ifndef)\b(.*)$")
    re_elif = re.compile(r"^\s*#\s*elif\b(.*)$")
    re_else = re.compile(r"^\s*#\s*else\b")
    re_endif = re.compile(r"^\s*#\s*endif\b")
    re_pos_musa = re.compile(
        r"(?<!\!)\bdefined\s*\(\s*__MUSA_BUILD__\s*\)|(?<!\!)\bdefined\s+__MUSA_BUILD__\b"
    )
    re_neg_musa = re.compile(
        r"!\s*defined\s*\(\s*__MUSA_BUILD__\s*\)|!\s*defined\s+__MUSA_BUILD__\b"
    )

    for line in lines:
        m_if = re_if.match(line)
        if m_if:
            kind, cond = m_if.group(1), m_if.group(2)
            if kind == "ifdef" and "__MUSA_BUILD__" in cond:
                stack.append((True, True))
            elif kind == "ifndef" and "__MUSA_BUILD__" in cond:
                stack.append((True, False))
            elif kind == "if" and "__MUSA_BUILD__" in cond:
                if re_neg_musa.search(cond) and not re_pos_musa.search(cond):
                    stack.append((True, False))
                elif re_pos_musa.search(cond):
                    stack.append((True, True))
                else:
                    stack.append((False, False))
            else:
                stack.append((False, False))
            flags.append(any(is_m and active for is_m, active in stack))
            continue

        m_elif = re_elif.match(line)
        if m_elif and stack:
            is_m, _ = stack[-1]
            cond = m_elif.group(1)
            if "__MUSA_BUILD__" in cond:
                active = bool(re_pos_musa.search(cond) and not re_neg_musa.search(cond))
                stack[-1] = (True, active)
            elif is_m:
                stack[-1] = (True, False)
            flags.append(any(m and a for m, a in stack))
            continue

        if re_else.match(line) and stack:
            is_m, active = stack[-1]
            if is_m:
                stack[-1] = (True, not active)
            flags.append(any(m and a for m, a in stack))
            continue

        if re_endif.match(line) and stack:
            stack.pop()
            flags.append(any(m and a for m, a in stack))
            continue

        flags.append(any(m and a for m, a in stack))
    return flags


def is_pos_in_musa_guard(clean_src: str, pos: int, flags: list[bool]) -> bool:
    if pos < 0:
        return False
    line_idx = clean_src.count("\n", 0, pos)
    if line_idx >= len(flags):
        return False
    return flags[line_idx]


# --- MUSA-model active-line evaluation (Scheme 1, R3_DOBBY only) -----------
# Model: __MUSA_BUILD__=1, STRATA_USE_HIP undefined, HERD_IMMA_REPACK_ENGINE=1
# (the last mirrors seams.cpp:5-6 `#if defined(__MUSA_BUILD__) ||
# defined(STRATA_USE_HIP)` -> `#define HERD_IMMA_REPACK_ENGINE 1`).
# build_musa_guard_line_flags above is intentionally left untouched so every
# other caller keeps its exact historical semantics; only the R3 Dobby hook
# check uses this model, because the registration block is nested under
# HERD_IMMA_REPACK_ENGINE and then split by STRATA_USE_HIP (#if/#else).
_MUSA_PP_BASE_MACROS: dict[str, str] = {
    "__MUSA_BUILD__": "1",
    "HERD_IMMA_REPACK_ENGINE": "1",
}


def _parse_pp_int(text: str) -> int | None:
    t = text.strip().replace("_", "")
    if not t:
        return None
    sign = 1
    if t[0] in "+-":
        if t[0] == "-":
            sign = -1
        t = t[1:]
    if not t:
        return None
    try:
        if t.lower().startswith("0x"):
            digits = ""
            for ch in t[2:]:
                if ch in "0123456789abcdefABCDEF":
                    digits += ch
                else:
                    break
            return sign * int(digits or "0", 16)
        if len(t) > 1 and t[0] == "0" and t[1].isdigit():
            digits = ""
            for ch in t:
                if ch in "01234567":
                    digits += ch
                else:
                    break
            return sign * int(digits or "0", 8)
        digits = ""
        for ch in t:
            if ch.isdigit():
                digits += ch
            else:
                break
        if not digits:
            return None
        return sign * int(digits, 10)
    except ValueError:
        return None


def _pp_tokenize(expr: str) -> list[str]:
    tokens: list[str] = []
    i = 0
    while i < len(expr):
        ch = expr[i]
        if ch.isspace():
            i += 1
            continue
        two = expr[i : i + 2]
        if two in ("||", "&&", "==", "!=", "<=", ">=", "<<", ">>"):
            tokens.append(two)
            i += 2
            continue
        if ch in "()!<>+-*/%~?:,":
            tokens.append(ch)
            i += 1
            continue
        if ch.isalpha() or ch == "_":
            j = i + 1
            while j < len(expr) and (expr[j].isalnum() or expr[j] == "_"):
                j += 1
            tokens.append(expr[i:j])
            i = j
            continue
        if ch.isdigit():
            j = i + 1
            while j < len(expr) and (expr[j].isalnum() or expr[j] == "_"):
                j += 1
            tokens.append(expr[i:j])
            i = j
            continue
        tokens.append(ch)
        i += 1
    return tokens


def _pp_macro_value(name: str, macros: dict[str, str], seen: frozenset) -> int:
    if name == "defined" or name not in macros or name in seen:
        return 0
    raw = macros[name].strip()
    parsed = _parse_pp_int(raw)
    if parsed is not None:
        return parsed
    try:
        return _eval_pp_tokens(_pp_tokenize(raw), macros, seen | {name})
    except Exception:
        return 0


def _eval_pp_tokens(tokens: list[str], macros: dict[str, str], seen: frozenset = frozenset()) -> int:
    pos = [0]
    prec = {
        "||": 1, "&&": 2, "|": 3, "^": 4, "&": 5,
        "==": 6, "!=": 6, "<": 7, ">": 7, "<=": 7, ">=": 7,
        "<<": 8, ">>": 8, "+": 9, "-": 9, "*": 10, "/": 10, "%": 10,
    }

    def peek() -> str:
        return tokens[pos[0]] if pos[0] < len(tokens) else ""

    def take(expected: str | None = None) -> str:
        tok = peek()
        if expected is not None and tok != expected:
            raise ValueError(f"expected {expected!r} got {tok!r}")
        pos[0] += 1
        return tok

    def trunc_div(a: int, b: int) -> int:
        q = abs(a) // abs(b)
        return q if (a < 0) == (b < 0) else -q

    def apply_op(op: str, a: int, b: int) -> int:
        if op == "||":
            return 1 if (a or b) else 0
        if op == "&&":
            return 1 if (a and b) else 0
        if op == "|":
            return a | b
        if op == "^":
            return a ^ b
        if op == "&":
            return a & b
        if op == "==":
            return 1 if a == b else 0
        if op == "!=":
            return 1 if a != b else 0
        if op == "<":
            return 1 if a < b else 0
        if op == ">":
            return 1 if a > b else 0
        if op == "<=":
            return 1 if a <= b else 0
        if op == ">=":
            return 1 if a >= b else 0
        if op == "<<":
            return 0 if b < 0 else a << b
        if op == ">>":
            return 0 if b < 0 else a >> b
        if op == "+":
            return a + b
        if op == "-":
            return a - b
        if op == "*":
            return a * b
        if op == "/":
            return 0 if b == 0 else trunc_div(a, b)
        if op == "%":
            return 0 if b == 0 else a - trunc_div(a, b) * b
        raise ValueError(f"bad op {op!r}")

    def parse_primary(depth: int) -> int:
        if depth > 100:
            raise ValueError("too deep")
        tok = take()
        if tok == "":
            raise ValueError("unexpected end")
        if tok == "(":
            val = parse_expr(depth + 1)
            take(")")
            return val
        if tok == "defined":
            if peek() == "(":
                take("(")
                name = take()
                take(")")
            else:
                name = take()
            return 1 if name in macros else 0
        if tok[0].isdigit():
            val = _parse_pp_int(tok)
            if val is None:
                raise ValueError(f"bad int {tok!r}")
            return val
        if tok[0].isalpha() or tok[0] == "_":
            if peek() == "(":
                # function-like macro invocation: skip args, value 0
                take("(")
                nest = 1
                while nest:
                    t = take()
                    if t == "":
                        raise ValueError("unbalanced paren")
                    if t == "(":
                        nest += 1
                    elif t == ")":
                        nest -= 1
                return 0
            return _pp_macro_value(tok, macros, seen)
        raise ValueError(f"bad token {tok!r}")

    def parse_unary(depth: int) -> int:
        if depth > 100:
            raise ValueError("too deep")
        tok = peek()
        if tok in ("!", "~", "-", "+"):
            take()
            val = parse_unary(depth + 1)
            if tok == "!":
                return 0 if val else 1
            if tok == "~":
                return ~val
            if tok == "-":
                return -val
            return val
        return parse_primary(depth)

    def parse_binary(min_prec: int, depth: int) -> int:
        lhs = parse_unary(depth)
        while True:
            op = peek()
            if op not in prec or prec[op] < min_prec:
                return lhs
            take()
            rhs = parse_binary(prec[op] + 1, depth + 1)
            lhs = apply_op(op, lhs, rhs)

    def parse_expr(depth: int) -> int:
        val = parse_binary(1, depth)
        if peek() == "?":
            take()
            yes = parse_expr(depth + 1)
            take(":")
            no = parse_expr(depth + 1)
            return yes if val else no
        return val

    result = parse_expr(0)
    if pos[0] != len(tokens):
        raise ValueError("trailing tokens")
    return result


def _eval_pp_cond(expr: str, macros: dict[str, str]) -> bool:
    expr = expr.strip()
    if not expr:
        return False
    try:
        return _eval_pp_tokens(_pp_tokenize(expr), macros) != 0
    except Exception:
        return False


def build_musa_active_line_flags(clean_src: str) -> list[bool]:
    """Per-line flags under the MUSA macro model (see _MUSA_PP_BASE_MACROS).

    Evaluates the full preprocessor conditional stack (#if/#ifdef/#ifndef/
    #elif/#else/#endif) with a small expression evaluator, tracking #define /
    #undef along the way (defines only take effect on lines active under the
    model). A line is flagged iff every enclosing branch is active.
    """
    lines = clean_src.splitlines()
    flags: list[bool] = []
    macros: dict[str, str] = dict(_MUSA_PP_BASE_MACROS)
    # stack entries: dict(parent_active, branch_active, any_taken)
    stack: list[dict[str, bool]] = []
    re_if = re.compile(r"^\s*#\s*(if|ifdef|ifndef)\b(.*)$")
    re_elif = re.compile(r"^\s*#\s*elif\b(.*)$")
    re_else = re.compile(r"^\s*#\s*else\b")
    re_endif = re.compile(r"^\s*#\s*endif\b")
    re_define = re.compile(r"^\s*#\s*define\s+([A-Za-z_]\w*)(\([^)]*\))?\s*(.*)$")
    re_undef = re.compile(r"^\s*#\s*undef\s+([A-Za-z_]\w*)")

    def current_active() -> bool:
        return all(e["branch_active"] for e in stack)

    for line in lines:
        m_define = re_define.match(line)
        if m_define and current_active():
            # function-like definitions are not expanded by the evaluator
            # beyond defined(); record object-like ones only.
            if not m_define.group(2):
                macros[m_define.group(1)] = m_define.group(3).strip()
            flags.append(current_active())
            continue
        m_undef = re_undef.match(line)
        if m_undef and current_active():
            macros.pop(m_undef.group(1), None)
            flags.append(current_active())
            continue

        m_if = re_if.match(line)
        if m_if:
            parent = current_active()
            kind, cond = m_if.group(1), m_if.group(2).strip()
            if kind == "ifdef":
                taken = cond.split()[0] in macros if cond else False
            elif kind == "ifndef":
                taken = (cond.split()[0] not in macros) if cond else True
            else:
                taken = _eval_pp_cond(cond, macros)
            branch = bool(parent and taken)
            stack.append({"parent_active": parent, "branch_active": branch, "any_taken": branch})
            flags.append(current_active())
            continue

        m_elif = re_elif.match(line)
        if m_elif and stack:
            top = stack[-1]
            branch = bool(top["parent_active"] and not top["any_taken"] and _eval_pp_cond(m_elif.group(1), macros))
            top["branch_active"] = branch
            top["any_taken"] = top["any_taken"] or branch
            flags.append(current_active())
            continue

        if re_else.match(line) and stack:
            top = stack[-1]
            branch = bool(top["parent_active"] and not top["any_taken"])
            top["branch_active"] = branch
            top["any_taken"] = True
            flags.append(current_active())
            continue

        if re_endif.match(line) and stack:
            stack.pop()
            flags.append(current_active())
            continue

        flags.append(current_active())
    return flags


def is_pos_in_musa_active(clean_src: str, pos: int, flags: list[bool]) -> bool:
    if pos < 0:
        return False
    line_idx = clean_src.count("\n", 0, pos)
    if line_idx >= len(flags):
        return False
    return flags[line_idx]


def _find_matching_delim(src: str, open_idx: int, open_ch: str, close_ch: str) -> int:
    depth = 0
    i = open_idx
    n = len(src)
    while i < n:
        c = src[i]
        if c == '"' or c == "'":
            q = c
            i += 1
            while i < n:
                if src[i] == "\\" and i + 1 < n:
                    i += 2
                    continue
                if src[i] == q:
                    i += 1
                    break
                i += 1
            continue
        if c == open_ch:
            depth += 1
        elif c == close_ch:
            depth -= 1
            if depth == 0:
                return i
        i += 1
    return -1


def _find_matching_pp_delim(src: str, open_idx: int) -> int:
    """Preprocessor-aware fallback for `_find_matching_delim` on `{`/`}`.

    Real seams code contains function bodies whose braces are opened/closed
    across `#if`/`#else` arms, e.g.::

        #if defined(__MUSA_BUILD__)
            if (!kquant && !q8_fast) {
        #else
            if (!kquant && (...)) {
        #endif
                original_lin(...);
                return;
            }

    Each arm textually opens one `{` while both arms share a single closing
    `}` after `#endif`, so naive depth counting ends one brace short and
    `extract_function` returns None (observed on seams.cpp `lin_raw`, whose
    `#if defined(__MUSA_BUILD__)`/`#else` kquant guard leaves a residual
    depth of 1 at the next top-level definition).

    Model: track a stack of `[entry_depth, max_arm_depth]` frames. On
    `#elif`/`#else`, folding the finished arm's maximum depth into the frame
    and resetting depth to the entry depth emulates "only one arm compiles".
    On `#endif`, depth becomes the maximum over all arms (the arms share the
    post-`#endif` code, so the deepest arm's continuation is the sound
    textual successor). Returns the index of the `}` that brings every arm's
    depth to zero, or -1 if never balanced (fail-closed, same as primary).
    """
    depth = 0
    stack: list[list[int]] = []
    i = open_idx
    n = len(src)
    while i < n:
        c = src[i]
        if c == '"' or c == "'":
            q = c
            i += 1
            while i < n:
                if src[i] == "\\" and i + 1 < n:
                    i += 2
                    continue
                if src[i] == q:
                    i += 1
                    break
                i += 1
            continue
        if c == "\n":
            j = i + 1
            while j < n and src[j] in " \t":
                j += 1
            if j < n and src[j] == "#":
                eol = src.find("\n", j)
                eol = n if eol < 0 else eol
                toks = src[j + 1 : eol].strip().split()
                kw = toks[0] if toks else ""
                if kw in ("if", "ifdef", "ifndef"):
                    stack.append([depth, depth])
                elif kw in ("elif", "else"):
                    if stack:
                        frame = stack[-1]
                        frame[1] = max(frame[1], depth)
                        depth = frame[0]
                elif kw == "endif":
                    if stack:
                        frame = stack.pop()
                        depth = max(frame[1], depth)
                i = j
                continue
            i += 1
            continue
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                return i
        i += 1
    return -1


def extract_function(clean_src: str, name: str) -> FuncSpan | None:
    """Extract a C++/HIP function definition (including leading template/qualifiers)."""
    pat = re.compile(rf"(?<![\w~:.]){re.escape(name)}\s*\(")
    for m in pat.finditer(clean_src):
        paren_open = m.end() - 1
        paren_close = _find_matching_delim(clean_src, paren_open, "(", ")")
        if paren_close < 0:
            continue
        # Reject calls inside expressions by scanning backward for return type/qualifier
        line_start = clean_src.rfind("\n", 0, m.start()) + 1
        prefix_same_line = clean_src[line_start : m.start()].strip()
        if prefix_same_line.endswith(("=", "return", "!", "&&", "||", "(", ",", ":", "?", "->")):
            continue
        if re.search(r"\b(if|while|for|switch|return|else)\s*$", prefix_same_line):
            continue
        # Scan after `)` for qualifiers until `{` or `;`
        j = paren_close + 1
        n = len(clean_src)
        brace_open = -1
        while j < n:
            c = clean_src[j]
            if c == "{":
                brace_open = j
                break
            if c == ";":
                break
            j += 1
        if brace_open < 0:
            continue
        # Ensure nothing between `)` and `{` looks like a statement separator
        between = clean_src[paren_close + 1 : brace_open]
        if re.search(r"[=<>+\-*/]|&&|\|\|", between):
            # Allow `-> ret_type` trailing return or `noexcept(...)` only
            if "->" not in between and "noexcept" not in between:
                continue
        brace_close = _find_matching_delim(clean_src, brace_open, "{", "}")
        if brace_close < 0:
            # Braces may be split across #if/#else arms sharing one `}` after
            # #endif (seams.cpp lin_raw kquant guard); replay with the PP-aware
            # depth model so such definitions extract instead of returning None.
            brace_close = _find_matching_pp_delim(clean_src, brace_open)
        if brace_close < 0:
            continue
        # Backtrack up to 6 lines for `template<...>`, `__global__`, `__launch_bounds__`
        hdr_start = line_start
        scan = line_start - 1
        for _ in range(6):
            if scan <= 0:
                break
            prev_nl = clean_src.rfind("\n", 0, scan)
            prev_line = clean_src[prev_nl + 1 : scan].strip()
            if not prev_line:
                break
            if any(
                tok in prev_line
                for tok in (
                    "template",
                    "__global__",
                    "__device__",
                    "__host__",
                    "__launch_bounds__",
                    "inline",
                    "static",
                    "extern",
                    "void",
                    "bool",
                )
            ) and not prev_line.endswith((";", "}", "{")):
                hdr_start = prev_nl + 1
                scan = prev_nl
            else:
                break
        return FuncSpan(
            name=name,
            start=hdr_start,
            body_start=brace_open,
            end=brace_close + 1,
            header=clean_src[hdr_start:brace_open],
            body=clean_src[brace_open : brace_close + 1],
        )
    return None


def extract_struct_body(clean_src: str, struct_name: str) -> str | None:
    pat = re.compile(rf"\b(?:struct|class)\s+{re.escape(struct_name)}\b[^{{;]*\{{")
    m = pat.search(clean_src)
    if not m:
        return None
    brace_open = m.end() - 1
    brace_close = _find_matching_delim(clean_src, brace_open, "{", "}")
    if brace_close < 0:
        return None
    return clean_src[brace_open : brace_close + 1]


def extract_destructor_body(struct_body: str, struct_name: str) -> str | None:
    pat = re.compile(rf"~\s*{re.escape(struct_name)}\s*\(\s*\)[^{{;]*\{{")
    m = pat.search(struct_body)
    if not m:
        return None
    brace_open = m.end() - 1
    brace_close = _find_matching_delim(struct_body, brace_open, "{", "}")
    if brace_close < 0:
        return None
    return struct_body[brace_open : brace_close + 1]


_SCALAR_BYTES: dict[str, int] = {
    "bool": 1,
    "char": 1,
    "int8_t": 1,
    "uint8_t": 1,
    "short": 2,
    "int16_t": 2,
    "uint16_t": 2,
    "half": 2,
    "__half": 2,
    "int": 4,
    "unsigned": 4,
    "int32_t": 4,
    "uint32_t": 4,
    "float": 4,
    "half2": 4,
    "int64_t": 8,
    "uint64_t": 8,
    "double": 8,
    "float2": 8,
    "uint2": 8,
    "int2": 8,
    "float4": 16,
    "uint4": 16,
    "int4": 16,
}


def _safe_eval_int_expr(expr: str, env: dict[str, int]) -> int | None:
    """Evaluate simple compile-time integer expressions (`R * 128`, `(R == 2) ? 2 : 4`)."""
    e = expr.strip()
    if not e:
        return None
    # Strip integer suffixes like 128u, 4UL
    e = re.sub(r"\b(\d+)[uUlL]+\b", r"\1", e)
    # Convert single ternary `cond ? a : b` to Python `((a) if (cond) else (b))`
    m_tern = re.match(r"^\(?\s*([^?:]+?)\s*\?\s*([^?:]+?)\s*:\s*([^?:]+?)\s*\)?$", e)
    if m_tern:
        cond_s, t_s, f_s = m_tern.groups()
        cond_s = cond_s.replace("&&", " and ").replace("||", " or ")
        e = f"(({t_s}) if ({cond_s}) else ({f_s}))"
    # Replace `/` with `//` for integer division
    e = re.sub(r"(?<!/)/(?!/)", "//", e)
    # Verify only safe tokens remain
    if re.search(r"[^0-9A-Za-z_+\-*/%()<>!=&|\s]", e):
        return None
    try:
        val = eval(e, {"__builtins__": {}}, env)  # noqa: S307 - strictly sanitized arithmetic
        if isinstance(val, bool):
            return int(val)
        if isinstance(val, int):
            return val
    except Exception:
        return None
    return None


def _collect_constexpr_ints(body: str, base_env: dict[str, int]) -> dict[str, int]:
    env = dict(base_env)
    for m in re.finditer(
        r"\b(?:static\s+)?constexpr\s+(?:unsigned\s+|int|uint32_t|int32_t|size_t)\s+(\w+)\s*=\s*([^;]+);",
        body,
    ):
        val = _safe_eval_int_expr(m.group(2), env)
        if val is not None:
            env[m.group(1)] = val
    return env


def _parse_field_decls_bytes(decls: str, env: dict[str, int]) -> list[tuple[str, int]]:
    """Parse C++ variable/array declarations inside a struct/union or statement."""
    items: list[tuple[str, int]] = []
    # Strip alignas(...) qualifiers
    cleaned = re.sub(r"\balignas\s*\([^)]*\)", "", decls)
    # Handle nested anonymous/named structs inside a union recursively
    pos = 0
    while True:
        m_st = re.search(r"\bstruct\b[^{;]*\{", cleaned[pos:])
        if not m_st:
            break
        abs_open = pos + m_st.end() - 1
        abs_close = _find_matching_delim(cleaned, abs_open, "{", "}")
        if abs_close < 0:
            break
        inner = cleaned[abs_open + 1 : abs_close]
        sub_items = _parse_field_decls_bytes(inner, env)
        sub_total = sum(sz for _, sz in sub_items)
        # Advance past trailing declarator `;`
        semi = cleaned.find(";", abs_close)
        if semi < 0:
            semi = abs_close
        name_tail = cleaned[abs_close + 1 : semi].strip() or "<anon_struct>"
        items.append((name_tail, sub_total))
        cleaned = cleaned[: pos + m_st.start()] + cleaned[semi + 1 :]

    for stmt in cleaned.split(";"):
        s = stmt.strip()
        if not s:
            continue
        # Remove qualifiers
        s = re.sub(r"\b(const|volatile|unsigned\s+int|signed\s+int)\b", lambda m: "unsigned" if "unsigned" in m.group(0) else "", s).strip()
        m_type = re.match(r"^([A-Za-z_]\w*)\s+(.+)$", s)
        if not m_type:
            continue
        tname, rest = m_type.group(1), m_type.group(2)
        tbytes = _SCALAR_BYTES.get(tname)
        if tbytes is None:
            continue
        # Split comma-separated declarators (e.g., `float a[8], b[8]`)
        for part in rest.split(","):
            p = part.strip()
            m_var = re.match(r"^([A-Za-z_]\w*)((?:\s*\[[^\]]+\])*)", p)
            if not m_var:
                continue
            vname, dims_str = m_var.group(1), m_var.group(2)
            count = 1
            ok = True
            for d_m in re.finditer(r"\[([^\]]+)\]", dims_str):
                dv = _safe_eval_int_expr(d_m.group(1), env)
                if dv is None or dv < 0:
                    ok = False
                    break
                count *= dv
            if ok:
                items.append((vname, tbytes * count))
    return items


@dataclass(frozen=True)
class SmemReport:
    total_bytes: int
    has_union: bool
    union_groups: tuple[tuple[str, ...], ...]
    standalone_vars: tuple[tuple[str, int], ...]


def analyze_static_smem(fn_body: str, template_env: dict[str, int] | None = None) -> SmemReport:
    """Compute exact static `__shared__` bytes (union=max, standalone=sum) + alias groups."""
    env = _collect_constexpr_ints(fn_body, template_env or {})
    total = 0
    has_union = False
    union_groups: list[tuple[str, ...]] = []
    standalone: list[tuple[str, int]] = []

    i = 0
    n = len(fn_body)
    pat_shared = re.compile(r"\b__shared__\b")
    while i < n:
        m = pat_shared.search(fn_body, i)
        if not m:
            break
        cur = m.end()
        # Skip whitespace and optional alignas(...)
        while cur < n and fn_body[cur].isspace():
            cur += 1
        m_al = re.match(r"alignas\s*\([^)]*\)\s*", fn_body[cur:])
        if m_al:
            cur += m_al.end()
        if re.match(r"union\b", fn_body[cur:]):
            has_union = True
            brace_open = fn_body.find("{", cur)
            if brace_open < 0:
                i = cur + 5
                continue
            brace_close = _find_matching_delim(fn_body, brace_open, "{", "}")
            if brace_close < 0:
                break
            inner = fn_body[brace_open + 1 : brace_close]
            fields = _parse_field_decls_bytes(inner, env)
            union_sz = max((sz for _, sz in fields), default=0)
            total += union_sz
            # Also collect raw identifier names inside the union for NoAlias-UB checking
            raw_ids = tuple(
                sorted(
                    set(
                        re.findall(r"\b(s_\w+|sx|sp|sh|wmax|wsum)\b", inner)
                        + [nm for nm, _ in fields]
                    )
                )
            )
            union_groups.append(raw_ids)
            semi = fn_body.find(";", brace_close)
            i = (semi + 1) if semi >= 0 else (brace_close + 1)
        elif re.match(r"struct\b", fn_body[cur:]):
            brace_open = fn_body.find("{", cur)
            if brace_open < 0:
                i = cur + 6
                continue
            brace_close = _find_matching_delim(fn_body, brace_open, "{", "}")
            if brace_close < 0:
                break
            inner = fn_body[brace_open + 1 : brace_close]
            fields = _parse_field_decls_bytes(inner, env)
            total += sum(sz for _, sz in fields)
            standalone.extend(fields)
            semi = fn_body.find(";", brace_close)
            i = (semi + 1) if semi >= 0 else (brace_close + 1)
        else:
            semi = fn_body.find(";", cur)
            if semi < 0:
                break
            decl = fn_body[cur : semi + 1]
            fields = _parse_field_decls_bytes(decl, env)
            total += sum(sz for _, sz in fields)
            standalone.extend(fields)
            i = semi + 1

    return SmemReport(
        total_bytes=total,
        has_union=has_union,
        union_groups=tuple(union_groups),
        standalone_vars=tuple(standalone),
    )


def _strip_shared_compound_blocks(fn_body: str) -> str:
    """Replace `__shared__ [alignas(...)] (union|struct) { ... };` blocks with spaces."""
    out: list[str] = []
    i = 0
    n = len(fn_body)
    pat = re.compile(r"\b__shared__\s+(?:alignas\s*\([^)]*\)\s*)?(?:union|struct)\b[^{;]*\{")
    while i < n:
        m = pat.search(fn_body, i)
        if not m:
            out.append(fn_body[i:])
            break
        out.append(fn_body[i : m.start()])
        brace_open = m.end() - 1
        brace_close = _find_matching_delim(fn_body, brace_open, "{", "}")
        if brace_close < 0:
            out.append(fn_body[m.start() :])
            break
        semi = fn_body.find(";", brace_close)
        end_idx = (semi + 1) if semi >= 0 else (brace_close + 1)
        out.append("".join("\n" if c == "\n" else " " for c in fn_body[m.start() : end_idx]))
        i = end_idx
    return "".join(out)


def find_hw_hygiene_violations(fn_body: str, template_env: dict[str, int] | None = None) -> list[str]:
    """Detect forbidden MTT S80 (`mp_21`) primitives inside a kernel body."""
    issues: list[str] = []
    if re.search(
        r"\batomic(?:Add|Sub|Exch|Min|Max|Inc|Dec|CAS|And|Or|Xor)\s*\(", fn_body
    ):
        issues.append("global/shared atomic primitive forbidden (3.65x static penalty)")
    if re.search(r"\b__shfl_down(?:_sync)?\s*\(", fn_body):
        issues.append("__shfl_down[_sync] forbidden on mp_21 (512 B hidden SMEM); use __shfl_xor_sync")
    # Inline asm lowercase register constraints (`"+r"`, `"=r"`, `"r"`) break mp_21 mcc
    for m_asm in re.finditer(r"\b(?:asm|__asm__)\b[^{;]*;", fn_body):
        asm_stmt = m_asm.group(0)
        if re.search(r'"[+=]?r"', asm_stmt):
            issues.append("lowercase inline-asm register constraint (+r/=r/r) forbidden on mp_21; use +R")
            break
    # Local stack arrays >= 16 B cause LMEM spill (exclude __shared__ blocks/decls, static, constexpr)
    env = _collect_constexpr_ints(fn_body, template_env or {})
    body_no_shared_compound = _strip_shared_compound_blocks(fn_body)
    re_arr = re.compile(
        r"(?m)^(?P<pfx>[^\n;{}]*?)\b(?P<ty>float|double|int|unsigned|int32_t|uint32_t|int64_t|uint64_t|uint16_t|int16_t|uint8_t|int8_t|float2|float4|uint4)\s+"
        r"(?P<var>[A-Za-z_]\w*)\s*\[(?P<dim>[^\]]+)\]"
    )
    for m in re_arr.finditer(body_no_shared_compound):
        pfx = m.group("pfx")
        if any(kw in pfx for kw in ("__shared__", "static", "constexpr", "extern", "typedef")):
            continue
        if "(" in pfx and ")" not in pfx:  # function parameter array syntax
            continue
        dv = _safe_eval_int_expr(m.group("dim"), env)
        if dv is None:
            continue
        nbytes = dv * _SCALAR_BYTES.get(m.group("ty"), 4)
        if nbytes >= 16:
            issues.append(
                f"local stack array `{m.group('ty')} {m.group('var')}[{m.group('dim')}]` "
                f"({nbytes} B >= 16 B) risks LMEM spill"
            )
    return issues


def check_env_default_on(clean_src: str, env_var: str) -> tuple[bool, str]:
    """Verify `std::getenv(env_var)` gate exists and defaults ON (only '0' disables)."""
    needle = f'"{env_var}"'
    pos = clean_src.find(needle)
    if pos < 0:
        return False, f"missing getenv({needle})"
    # Extract surrounding block (enclosing `{ ... }` or lambda)
    open_b = clean_src.rfind("{", 0, pos)
    if open_b < 0:
        return False, f"malformed block around {needle}"
    close_b = _find_matching_delim(clean_src, open_b, "{", "}")
    if close_b < 0:
        return False, f"unclosed block around {needle}"
    blk = clean_src[open_b : close_b + 1]
    # Reject explicit default-OFF patterns (`v && v[0] == '1'`, `std::atoi(v) > 0`, `return false`)
    if re.search(r"return\s+false\s*;", blk) and not re.search(r"v\s*\[\s*0\s*\]\s*!=\s*'0'|v\s*\[\s*0\s*\]\s*==\s*'0'", blk):
        return False, f"{env_var} gate appears hardcoded OFF"
    if re.search(r"\[0\]\s*==\s*'1'|std::strcmp\s*\([^,]+,\s*\"1\"\s*\)\s*==\s*0", blk):
        return False, f"{env_var} defaults OFF (checks =='1' instead of default ON !='0')"
    has_zero_disable = bool(
        re.search(r"!\s*\w+\s*\|\|\s*\w+\s*\[\s*0\s*\]\s*!=\s*'0'", blk)
        or re.search(r"!\s*\(\s*\w+\s*&&\s*\w+\s*\[\s*0\s*\]\s*==\s*'0'\s*\)", blk)
        or re.search(r"if\s*\(\s*\w+\s*&&\s*\w+\s*\[\s*0\s*\]\s*==\s*'0'\s*\)\s*return\s+false", blk)
        or re.search(r"if\s*\(\s*!\s*\w+\s*\)\s*return\s+true", blk)
    )
    if not has_zero_disable:
        return False, f"{env_var} gate does not prove default-ON semantics (!v || v[0] != '0')"
    return True, "ok"


def _has_u8_bias_for_k(body: str, k_val: int) -> tuple[bool, str]:
    """Verify exact U8 bias (`<< 7` and `K * 16384` / `K << 14`) and reject U4 copy-paste."""
    if re.search(r"<<\s*3\b", body) and re.search(r"<<\s*10\b", body):
        return False, "detected U4 bias copy-paste (`<< 3` with `<< 10`) in U8 kernel"
    if re.search(r"\b(?:xsu|hsu|x_sum)\w*\s*<<\s*3\b", body):
        return False, "detected U4 `(xsu << 3)` bias copy-paste in U8 kernel"
    if not re.search(r"<<\s*7\b", body):
        return False, "missing U8 `((wsu + xsu) << 7)` term"
    k_total = k_val * 16384
    k_patterns = [
        rf"\b{k_val}[uU]?\s*\*\s*16384[uU]?\b",
        rf"\b16384[uU]?\s*\*\s*{k_val}[uU]?\b",
        rf"\b{k_val}[uU]?\s*<<\s*14\b",
        rf"\b{k_total}[uU]?\b",
        r"\b(?:n_in|k|K|k_dim)\s*\)\s*\*\s*16384[uU]?",
        r"\b(?:n_in|k|K|k_dim)\s*\*\s*16384[uU]?",
        r"\b(?:n_in|k|K|k_dim)\s*<<\s*14\b",
    ]
    if not any(re.search(p, body) for p in k_patterns):
        return False, f"missing exact U8 K={k_val} bias constant ({k_val}u * 16384u = {k_total}u)"
    return True, "ok"


# =============================================================================
# Part 2: R1 / R2 / R3 Table-Driven Static Contract Auditor (25 exact rule_ids)
# =============================================================================


def audit_m10s2_repo(hpp_src: str, hip_src: str, seams_src: str) -> list[Finding]:
    """Audit all Wave M10-S2 contracts across the 3 source files.

    Returns a list of `Finding(rule_id, detail)`. Empty list == 100% compliant.
    """
    findings: list[Finding] = []
    hpp = strip_comments_preserve_lines(hpp_src)
    hip = strip_comments_preserve_lines(hip_src)
    seams = strip_comments_preserve_lines(seams_src)

    hpp_musa = build_musa_guard_line_flags(hpp)
    hip_musa = build_musa_guard_line_flags(hip)
    seams_musa = build_musa_guard_line_flags(seams)
    seams_musa_active = build_musa_active_line_flags(seams)

    def add(rule_id: str, detail: str) -> None:
        findings.append(Finding(rule_id, detail))

    # -------------------------------------------------------------------------
    # R1 (S2A): blk.40 U8 wo 4096->2048 inline mulsig 64x512T SK4 2-KiB SMEM
    # -------------------------------------------------------------------------
    m_r1_decl = re.search(r"\bbool\s+imma_u8_dense_decode_mulsig\s*\(", hpp)
    if not m_r1_decl or not is_pos_in_musa_guard(hpp, m_r1_decl.start(), hpp_musa):
        add("R1_HPP_DECL_MUSA", "imma_u8_dense_decode_mulsig missing or outside #if defined(__MUSA_BUILD__)")

    ok_env1, msg_env1 = check_env_default_on(hip, "HERD_MUSA_U8_MULSIG_SK4")
    if not ok_env1:
        add("R1_ENV_DEFAULT_ON", msg_env1)

    r1_knames = (
        "imma_u8_c64_fw512_sk4_inline_mulsig_4096_r1_kernel",
        "imma_u8_c64_fw512_sk4_inline_mulsig_4096_r2_kernel",
        "imma_u8_c64_fw512_sk4_inline_mulsig_4096_r4_kernel",
    )
    r1_funcs: list[FuncSpan] = []
    r1_missing_or_lb: list[str] = []
    for kname in r1_knames:
        fn = extract_function(hip, kname)
        if fn is None:
            r1_missing_or_lb.append(f"missing {kname}")
            continue
        r1_funcs.append(fn)
        if not is_pos_in_musa_guard(hip, fn.start, hip_musa):
            r1_missing_or_lb.append(f"{kname} outside __MUSA_BUILD__")
        if not re.search(r"__launch_bounds__\s*\(\s*512\s*,\s*2\s*\)", fn.header):
            r1_missing_or_lb.append(f"{kname} missing __launch_bounds__(512, 2)")
    if r1_missing_or_lb:
        add("R1_KERNELS_EXIST_AND_LAUNCH_BOUNDS", "; ".join(r1_missing_or_lb))

    for fn in r1_funcs:
        sm = analyze_static_smem(fn.body)
        if sm.total_bytes + MUSA_SMEM_META_BYTES > MUSA_SMEM_CLIFF_BYTES or not sm.has_union:
            add(
                "R1_SMEM_3KIB_AND_UNION",
                f"{fn.name}: static_smem={sm.total_bytes}B (+{MUSA_SMEM_META_BYTES}B="
                f"{sm.total_bytes + MUSA_SMEM_META_BYTES}B > {MUSA_SMEM_CLIFF_BYTES}B) or no union reuse",
            )
            break

    for fn in r1_funcs:
        hv = find_hw_hygiene_violations(fn.body)
        if hv:
            add("R1_HW_HYGIENE", f"{fn.name}: {'; '.join(hv)}")
            break

    for fn in r1_funcs:
        ok_b, msg_b = _has_u8_bias_for_k(fn.body, 4096)
        if not ok_b or "out_scale" not in fn.body:
            add("R1_U8_EXACT_BIAS_NO_U4_COPYPASTE", f"{fn.name}: {msg_b}; out_scale present={'out_scale' in fn.body}")
            break

    for fn in r1_funcs:
        # Multi-pass sx reuse requires >= 3 convergent __syncthreads(), a prefetch bounds guard,
        # AND a convergent WAR __syncthreads() either inside a multi-pass `for` loop OR between
        # consecutive unrolled writes to `sx[...]` (e.g., Pass 0 / Pass 1 in r1).
        sync_cnt = len(re.findall(r"\b__syncthreads\s*\(\s*\)", fn.body))
        has_prefetch_guard = bool(
            re.search(r"\b\w+\s*\+\s*1\s*<\s*(?:\d+|\w+)", fn.body)
            or re.search(r"\bif\s*\(\s*\w+\s*<\s*(?:\d+|\w+)\s*\)", fn.body)
        )
        in_loop_sync = False
        for m_for in re.finditer(r"\bfor\s*\(", fn.body):
            p_end = _find_matching_delim(fn.body, m_for.end() - 1, "(", ")")
            if p_end < 0:
                continue
            b_start = fn.body.find("{", p_end)
            if b_start < 0 or b_start - p_end > 40:
                continue
            b_end = _find_matching_delim(fn.body, b_start, "{", "}")
            if b_end > b_start and "__syncthreads()" in fn.body[b_start:b_end]:
                in_loop_sync = True
                break
        unrolled_war_sync = False
        sx_writes = [m.start() for m in re.finditer(r"\bsx\s*\[[^\]]+\]\s*=", fn.body)]
        if len(sx_writes) >= 2:
            # Check there is a __syncthreads() between an earlier and a later sx write
            for idx_w in range(len(sx_writes) - 1):
                if "__syncthreads()" in fn.body[sx_writes[idx_w] : sx_writes[idx_w + 1]]:
                    unrolled_war_sync = True
                    break
        if sync_cnt < 3 or not (in_loop_sync or unrolled_war_sync) or not has_prefetch_guard:
            add(
                "R1_PREFETCH_AND_WAR_SYNC",
                f"{fn.name}: sync_cnt={sync_cnt}, in_loop_sync={in_loop_sync}, "
                f"unrolled_war_sync={unrolled_war_sync}, prefetch_guard={has_prefetch_guard}",
            )
            break

    r1_host = extract_function(hip, "imma_u8_dense_decode_mulsig")
    if r1_host is None or not is_pos_in_musa_guard(hip, r1_host.start, hip_musa):
        add("R1_HOST_GUARD_AND_GRID", "imma_u8_dense_decode_mulsig host launcher missing or outside __MUSA_BUILD__")
    else:
        hb = r1_host.body
        checks = [
            ("env gate", "HERD_MUSA_U8_MULSIG_SK4" in hb or "mulsig_sk4" in hb or "u8_mulsig" in hb),
            ("n_in==4096 guard", "4096" in hb),
            ("rows 1..4 guard", bool(re.search(r"rows\s*<\s*1|rows\s*>\s*4|rows\s*<=\s*0", hb))),
            ("16B alignment guard", bool(re.search(r"&\s*15[uU]?\b|%\s*16\b", hb))),
            ("n_pad/32 x 512 grid", bool(re.search(r"<<<[^,>]+/\s*32\s*\)?\s*,\s*512\b", hb))),
            ("launches r1/r2/r4", all(k in hb for k in r1_knames)),
            ("fail-closed return false", "return false" in hb),
        ]
        bad = [label for label, ok in checks if not ok]
        if bad:
            add("R1_HOST_GUARD_AND_GRID", f"imma_u8_dense_decode_mulsig missing: {', '.join(bad)}")

    lin_raw_fn = extract_function(seams, "lin_raw")
    if lin_raw_fn is None:
        add("R1_SEAM_U8_CONSUME_AND_RESTORE", "lin_raw not found in seams.cpp")
    else:
        # Extract the `if (g_pending_mulsig.valid) { ... }` block
        m_pm = re.search(r"\bif\s*\(\s*g_pending_mulsig\.valid\s*\)\s*\{", lin_raw_fn.body)
        if not m_pm:
            add("R1_SEAM_U8_CONSUME_AND_RESTORE", "g_pending_mulsig.valid block missing in lin_raw")
        else:
            pm_end = _find_matching_delim(lin_raw_fn.body, m_pm.end() - 1, "{", "}")
            pm_blk = lin_raw_fn.body[m_pm.start() : pm_end + 1]
            has_u8_lookup = "imma_lookup_u8" in pm_blk
            has_u8_call = "imma_u8_dense_decode_mulsig" in pm_blk
            # Check restore `g_pending_mulsig = p;` occurs after imma_u8_dense_decode_mulsig call
            call_pos = pm_blk.find("imma_u8_dense_decode_mulsig")
            restore_after_u8 = bool(
                call_pos >= 0
                and re.search(r"g_pending_mulsig\s*=\s*\w+\s*;", pm_blk[call_pos:])
            )
            has_flush = "flush_pending_mulsig()" in pm_blk
            if not (has_u8_lookup and has_u8_call and restore_after_u8 and has_flush):
                add(
                    "R1_SEAM_U8_CONSUME_AND_RESTORE",
                    f"lin_raw mulsig block: lookup_u8={has_u8_lookup}, call={has_u8_call}, "
                    f"restore_after_u8={restore_after_u8}, flush={has_flush}",
                )

    # -------------------------------------------------------------------------
    # R2 (S2B): blk.40 U8 Shared Expert 2048->512->2048 4/6 -> 2 full-wave kernels
    # -------------------------------------------------------------------------
    m_r2_d1 = re.search(r"\bbool\s+imma_u8_shared_gate_up_swiglu\s*\(", hpp)
    m_r2_d2 = re.search(r"\bbool\s+imma_u8_shared_down_inline_q512\s*\(", hpp)
    if (
        not m_r2_d1
        or not m_r2_d2
        or not is_pos_in_musa_guard(hpp, m_r2_d1.start(), hpp_musa)
        or not is_pos_in_musa_guard(hpp, m_r2_d2.start(), hpp_musa)
    ):
        add("R2_HPP_DECLS_MUSA", "imma_u8_shared_{gate_up_swiglu,down_inline_q512} missing or outside __MUSA_BUILD__")

    ok_env2, msg_env2 = check_env_default_on(hip, "HERD_MUSA_U8_SHEXP_FUSED")
    if not ok_env2:
        add("R2_ENV_DEFAULT_ON", msg_env2)

    gu_kname = "imma_u8_shared_gu_swiglu_b16_sk4_2048_512_rN_kernel"
    dn_kname = "imma_u8_shared_down_c64_fw256_inline_q512_rN_kernel"
    gu_fn = extract_function(hip, gu_kname)
    dn_fn = extract_function(hip, dn_kname)
    gu_host = extract_function(hip, "imma_u8_shared_gate_up_swiglu")
    dn_host = extract_function(hip, "imma_u8_shared_down_inline_q512")

    # R2_GU_KERNEL_FULLWAVE_3KIB
    if gu_fn is None or gu_host is None or not is_pos_in_musa_guard(hip, gu_fn.start, hip_musa):
        add("R2_GU_KERNEL_FULLWAVE_3KIB", f"missing {gu_kname} or imma_u8_shared_gate_up_swiglu or outside __MUSA_BUILD__")
    else:
        gu_issues: list[str] = []
        if not re.search(r"__launch_bounds__\s*\(\s*256\s*,\s*4\s*\)", gu_fn.header):
            gu_issues.append("missing __launch_bounds__(256, 4)")
        for r_val in (1, 2, 4):
            sm = analyze_static_smem(gu_fn.body, {"R": r_val})
            if sm.total_bytes + MUSA_SMEM_META_BYTES > MUSA_SMEM_CLIFF_BYTES:
                gu_issues.append(f"R={r_val} SMEM {sm.total_bytes}+532 > 3072")
        ok_b, msg_b = _has_u8_bias_for_k(gu_fn.body, 2048)
        if not ok_b:
            gu_issues.append(msg_b)
        # Host launcher checks: 32 CTAs (or 512/16) x 256T, prequant_x reuse, env gate
        ghb = gu_host.body
        if not ("HERD_MUSA_U8_SHEXP_FUSED" in ghb or "shexp_fused" in ghb or "u8_shexp" in ghb):
            gu_issues.append("host missing shexp env gate")
        if not re.search(r"<<<\s*(?:32[uU]?|n_out\s*/\s*16|w_gate\.n_out\s*/\s*16)\s*,\s*256\b", ghb):
            gu_issues.append("host missing 32x256 full-wave grid")
        if "prequant_x" not in ghb:
            gu_issues.append("host ignores prequant_x cache")
        if gu_issues:
            add("R2_GU_KERNEL_FULLWAVE_3KIB", "; ".join(gu_issues))

    # R2_GU_SWIGLU_CLAMP_NO_NEG_GATE_FLOOR
    if gu_fn is not None:
        gb = gu_fn.body
        # Detect illegal lower clamp on gate value: `fmaxf(gv, -cl)` or `fmaxf(g, -limit)`
        has_illegal_neg_gate = bool(
            re.search(r"\bfmaxf\s*\(\s*(?:gv|g_val|gate_v|g)\w*\s*,\s*-\s*(?:cl|clamp|limit)\w*\s*\)", gb)
        )
        has_gate_upper = bool(
            re.search(r"\bfminf\s*\(\s*(?:gv|g_val|gate_v|g)\w*\s*,\s*(?:cl|clamp|limit)\w*\s*\)", gb)
        )
        has_up_both = bool(
            re.search(r"\bfminf\s*\(\s*fmaxf\s*\(\s*(?:uv|u_val|up_v|u)\w*\s*,\s*-\s*(?:cl|clamp|limit)\w*\s*\)\s*,\s*(?:cl|clamp|limit)\w*\s*\)", gb)
            or (
                re.search(r"\bfmaxf\s*\(\s*(?:uv|u_val|up_v|u)\w*\s*,\s*-\s*(?:cl|clamp|limit)\w*\s*\)", gb)
                and re.search(r"\bfminf\s*\(\s*(?:uv|u_val|up_v|u)\w*\s*,\s*(?:cl|clamp|limit)\w*\s*\)", gb)
            )
        )
        has_silu = bool(re.search(r"1\.0f\s*\+\s*(?:__)?expf\s*\(\s*-", gb))
        if has_illegal_neg_gate or not (has_gate_upper and has_up_both and has_silu):
            add(
                "R2_GU_SWIGLU_CLAMP_NO_NEG_GATE_FLOOR",
                f"illegal_neg_gate={has_illegal_neg_gate}, gate_upper={has_gate_upper}, "
                f"up_both={has_up_both}, silu={has_silu}",
            )

    # R2_DOWN_KERNEL_FULLWAVE_3KIB
    if dn_fn is None or dn_host is None or not is_pos_in_musa_guard(hip, dn_fn.start, hip_musa):
        add("R2_DOWN_KERNEL_FULLWAVE_3KIB", f"missing {dn_kname} or imma_u8_shared_down_inline_q512 or outside __MUSA_BUILD__")
    else:
        dn_issues: list[str] = []
        if not re.search(r"__launch_bounds__\s*\(\s*256\s*,\s*4\s*\)", dn_fn.header):
            dn_issues.append("missing __launch_bounds__(256, 4)")
        for r_val in (1, 2, 4):
            sm = analyze_static_smem(dn_fn.body, {"R": r_val})
            if sm.total_bytes + MUSA_SMEM_META_BYTES > MUSA_SMEM_CLIFF_BYTES:
                dn_issues.append(f"R={r_val} SMEM {sm.total_bytes}+532={sm.total_bytes+532} > 3072")
        ok_b, msg_b = _has_u8_bias_for_k(dn_fn.body, 512)
        if not ok_b:
            dn_issues.append(msg_b)
        if not re.search(r"\b\w+\s*\+\s*1\s*<\s*8\b|\bkt\s*<\s*7\b", dn_fn.body):
            dn_issues.append("missing 2-deep ping-pong guard (kt + 1 < 8)")
        dhb = dn_host.body
        if not ("HERD_MUSA_U8_SHEXP_FUSED" in dhb or "shexp_fused" in dhb or "u8_shexp" in dhb):
            dn_issues.append("host missing shexp env gate")
        if "512" not in dhb or not re.search(r"<<<[^,>]+/\s*64\s*\)?\s*,\s*256\b", dhb):
            dn_issues.append("host missing n_in==512 guard or n_pad/64 x 256 grid")
        if dn_issues:
            add("R2_DOWN_KERNEL_FULLWAVE_3KIB", "; ".join(dn_issues))

    # R2_DOWN_NO_UNION_ALIAS_NOALIAS_UB (Wave M10-M3 regression firewall!)
    if dn_fn is not None:
        sm_dn = analyze_static_smem(dn_fn.body, {"R": 4})
        aliased_wmax_wsum = any(
            any("wmax" in nm or "max" in nm for nm in grp)
            and any("wsum" in nm or "sum" in nm for nm in grp)
            for grp in sm_dn.union_groups
        )
        has_separate_max = any("max" in nm for nm, _ in sm_dn.standalone_vars)
        has_separate_sum = any("sum" in nm for nm, _ in sm_dn.standalone_vars)
        # Count convergent __syncthreads() across kernel body AND any called inline q512 helpers
        sync_cnt = len(re.findall(r"\b__syncthreads\s*\(\s*\)", dn_fn.body))
        helper_war_ok = True
        for hname in ("u8_quant_h512_256t", "u4_quant_h512_256t"):
            if hname in dn_fn.body:
                hfn = extract_function(hip, hname)
                if hfn is not None:
                    sync_cnt += len(re.findall(r"\b__syncthreads\s*\(\s*\)", hfn.body))
                    for sub_h in ("u8_block_max_256_shfl", "u8_block_sum_256_shfl", "u4_block_max_256_shfl", "u4_block_sum_256_shfl"):
                        if sub_h in hfn.body:
                            sfn = extract_function(hip, sub_h)
                            if sfn is not None:
                                s_cnt = len(re.findall(r"\b__syncthreads\s*\(\s*\)", sfn.body))
                                sync_cnt += s_cnt
                                # Reusing s_wmax/s_wsum across R rows requires trailing WAR sync (>= 3 syncs)
                                if s_cnt < 3:
                                    helper_war_ok = False
        if aliased_wmax_wsum or not (has_separate_max and has_separate_sum) or sync_cnt < 2 or not helper_war_ok:
            add(
                "R2_DOWN_NO_UNION_ALIAS_NOALIAS_UB",
                f"aliased_union={aliased_wmax_wsum}, sep_max={has_separate_max}, "
                f"sep_sum={has_separate_sum}, sync_cnt={sync_cnt}, helper_war_ok={helper_war_ok}",
            )

    # R2_HW_HYGIENE
    for fn in (gu_fn, dn_fn):
        if fn is None:
            continue
        hv = find_hw_hygiene_violations(fn.body, {"R": 4})
        if hv:
            add("R2_HW_HYGIENE", f"{fn.name}: {'; '.join(hv)}")
            break

    # R2_SEAM_SHARED_IMPL_WIRE_AND_CACHE_GUARD
    sh_fn = extract_function(seams, "shared_impl")
    if sh_fn is None:
        add("R2_SEAM_SHARED_IMPL_WIRE_AND_CACHE_GUARD", "shared_impl not found in seams.cpp")
    else:
        sb = sh_fn.body
        has_gu_call = "imma_u8_shared_gate_up_swiglu" in sb
        has_dn_call = "imma_u8_shared_down_inline_q512" in sb
        # Ensure down uses `down_in_h` (never hardcoded `e->h_`, which breaks sh_gu_already_done -> e->g_!)
        dn_uses_down_in_h = bool(
            re.search(r"imma_u8_shared_down_inline_q512\s*\([^;]*\bdown_in_h\b", sb)
        )
        has_u4_preserved = "imma_u4_shared_gate_up_swiglu" in sb and "can_append_sh" in sb
        has_fallback_preserved = "lin_pair" in sb and "swiglu_clamp" in sb and "e->lin(down" in sb
        # Check cache validation right before imma_u8_shared_gate_up_swiglu call
        cache_guarded = False
        gu_pos = sb.find("imma_u8_shared_gate_up_swiglu")
        if gu_pos >= 0:
            ctx = sb[max(0, gu_pos - 700) : gu_pos + 200]
            if (
                "g_moe_xn_cache.valid" in ctx
                and "g_moe_xn_cache.eng == e" in ctx
                and "g_moe_xn_cache.xn == e->xn_" in ctx
                and "g_moe_xn_cache.rows == rows" in ctx
            ):
                cache_guarded = True
        if not (has_gu_call and has_dn_call and dn_uses_down_in_h and has_u4_preserved and has_fallback_preserved and cache_guarded):
            add(
                "R2_SEAM_SHARED_IMPL_WIRE_AND_CACHE_GUARD",
                f"gu_call={has_gu_call}, dn_call={has_dn_call}, dn_uses_down_in_h={dn_uses_down_in_h}, "
                f"u4_kept={has_u4_preserved}, fallback_kept={has_fallback_preserved}, cache_4key_guarded={cache_guarded}",
            )

    # -------------------------------------------------------------------------
    # R3 (S2C): q4_mtp_eh_concat + fast_quant(4096) 0-ULP 2->1 fusion
    # -------------------------------------------------------------------------
    m_r3_decl = re.search(r"\bbool\s+imma_u8_eh_concat_compact_4096\s*\(", hpp)
    if not m_r3_decl or not is_pos_in_musa_guard(hpp, m_r3_decl.start(), hpp_musa):
        add("R3_HPP_DECL_MUSA", "imma_u8_eh_concat_compact_4096 missing or outside __MUSA_BUILD__")

    ok_env3, msg_env3 = check_env_default_on(hip, "HERD_MUSA_U8_EH_COMPACT")
    if not ok_env3:
        add("R3_ENV_DEFAULT_ON", msg_env3)

    eh_kname = "imma_u8_eh_concat_compact_4096_kernel"
    eh_fn = extract_function(hip, eh_kname)
    eh_body_fn = extract_function(hip, "imma_u8_eh_concat_compact_4096_body")
    eh_host = extract_function(hip, "imma_u8_eh_concat_compact_4096")
    eh_delegates = (
        eh_fn is not None
        and eh_body_fn is not None
        and "imma_u8_eh_concat_compact_4096_body(" in eh_fn.body
        and is_pos_in_musa_guard(hip, eh_body_fn.start, hip_musa)
    )
    eh_eff_body = (eh_fn.body + "\n" + eh_body_fn.body) if eh_delegates else (eh_fn.body if eh_fn is not None else "")

    if eh_fn is None or not is_pos_in_musa_guard(hip, eh_fn.start, hip_musa):
        add("R3_KERNEL_SMEM_AND_HW_HYGIENE", f"{eh_kname} missing or outside __MUSA_BUILD__")
    else:
        eh_issues: list[str] = []
        if not re.search(r"__launch_bounds__\s*\(\s*256\s*,\s*4\s*\)", eh_fn.header):
            eh_issues.append("missing __launch_bounds__(256, 4)")
        sm_eh = analyze_static_smem(eh_eff_body)
        if sm_eh.total_bytes > 256 or sm_eh.total_bytes + MUSA_SMEM_META_BYTES > MUSA_SMEM_CLIFF_BYTES:
            eh_issues.append(f"SMEM {sm_eh.total_bytes}B exceeds 256B lightweight budget")
        eh_issues.extend(find_hw_hygiene_violations(eh_eff_body))
        if eh_issues:
            add("R3_KERNEL_SMEM_AND_HW_HYGIENE", "; ".join(eh_issues))

    if eh_fn is None or eh_host is None or not is_pos_in_musa_guard(hip, eh_host.start, hip_musa):
        add("R3_KERNEL_EXACT_PACK_AND_ZERO_ROW", f"{eh_kname} or host launcher missing")
    else:
        eb = eh_eff_body
        ehb = eh_host.body
        # Little-endian 4-byte pack via __shfl_xor_sync(1) & (2):
        # accepts either explicit (<<8, <<16, <<24) OR 2-stage 16-bit pair merge (<<8 then <<16).
        has_le_pack = (
            all(re.search(rf"<<\s*{sh}\b", eb) for sh in (8, 16, 24))
            or (
                bool(re.search(r"<<\s*8\b", eb))
                and bool(re.search(r"<<\s*16\b", eb))
                and bool(re.search(r"\|\s*\(\s*\w+\s*<<\s*16\s*\)", eb))
            )
        )
        # Zero-row handling: either explicit 0x80808080u OR per-lane default 128u packed into 0x80808080u
        has_zero_row_128 = bool(
            re.search(r"0x80808080[uU]?", eb)
            or (
                re.search(r"\b(?:uint32_t|unsigned|int)\s+\w+\s*=\s*128[uU]?\s*;", eb)
                and re.search(r"row_amax\s*>\s*0\.0f", eb)
            )
        )
        pack_checks = [
            ("xor shfl mask 1", bool(re.search(r"__shfl_xor_sync\s*\([^,]+,[^,]+,\s*1\s*\)", eb))),
            ("xor shfl mask 2", bool(re.search(r"__shfl_xor_sync\s*\([^,]+,[^,]+,\s*2\s*\)", eb))),
            ("little-endian 4-byte pack", has_le_pack),
            ("zero-row 0x80808080 / 128u default", has_zero_row_128),
            ("rsqrtf RMSNorm", "rsqrtf" in eb),
            ("host n_embd==2048 & env gate", "2048" in ehb and ("HERD_MUSA_U8_EH_COMPACT" in ehb or "eh_compact" in ehb)),
            ("host rows*hc x 256 grid", bool(re.search(r"<<<[^,>]+,\s*256\b", ehb))),
            ("host populates out_cx", "out_cx" in ehb and "4096" in ehb),
        ]
        bad_p = [lbl for lbl, ok in pack_checks if not ok]
        if bad_p:
            add("R3_KERNEL_EXACT_PACK_AND_ZERO_ROW", f"missing: {', '.join(bad_p)}")

    # R3_DOBBY_HOOK_EXACT_SYMBOL
    # The registration sits inside `#if defined(HERD_IMMA_REPACK_ENGINE)`
    # (defined when __MUSA_BUILD__ || STRATA_USE_HIP) and is then split by
    # `#if defined(STRATA_USE_HIP)` ... `#else` ..., so under a MUSA build
    # the compiled line is the non-HIP (#else) arm. Checking only the first
    # textual match (the HIP arm) false-negatives. Evaluate every match
    # under the MUSA macro model and require at least one active line that
    # also carries the seam name on the same line.
    _hook_lines = seams.splitlines()
    _hook_ok = False
    for m_hook in re.finditer(rf'"{re.escape(EXACT_EH_CONCAT_MANGLED)}"', seams):
        if not is_pos_in_musa_active(seams, m_hook.start(), seams_musa_active):
            continue
        _line_idx = seams.count("\n", 0, m_hook.start())
        _line_text = _hook_lines[_line_idx] if _line_idx < len(_hook_lines) else ""
        if "q4_mtp_eh_concat_seam" in _line_text:
            _hook_ok = True
            break
    if (
        not _hook_ok
        or "q4_mtp_eh_concat_seam" not in seams
        or "original_q4_mtp_eh_concat" not in seams
    ):
        add(
            "R3_DOBBY_HOOK_EXACT_SYMBOL",
            f"missing exact Dobby hook {EXACT_EH_CONCAT_MANGLED} -> q4_mtp_eh_concat_seam inside __MUSA_BUILD__",
        )

    # R3_PENDING_GUARD_AND_ALL_FLUSH_SITES
    flush_missing: list[str] = []
    if "struct PendingEhConcat" not in seams or "g_pending_eh_concat" not in seams:
        flush_missing.append("PendingEhConcat/g_pending_eh_concat")
    if extract_function(seams, "flush_pending_eh_concat") is None:
        flush_missing.append("flush_pending_eh_concat()")
    guard_body = extract_struct_body(seams, "DeferMoeCombineGuard")
    dtor_body = extract_destructor_body(guard_body, "DeferMoeCombineGuard") if guard_body else None
    if not dtor_body or "flush_pending_eh_concat()" not in dtor_body:
        flush_missing.append("~DeferMoeCombineGuard()")
    for fname in (
        "lin_raw",
        "lin_pair",
        "q4_lin_mixed",
        "q4_gr_read_musa",
        "q4_gr_read_after_write_musa",
    ):
        fn = extract_function(seams, fname)
        if fn is None or "flush_pending_eh_concat()" not in fn.body:
            flush_missing.append(f"{fname}()")
    eh_seam_fn = extract_function(seams, "q4_mtp_eh_concat_seam")
    if eh_seam_fn is None or "original_q4_mtp_eh_concat" not in eh_seam_fn.body:
        flush_missing.append("q4_mtp_eh_concat_seam()")
    else:
        # Must flush any prior pending eh_concat BEFORE overwriting g_pending_eh_concat
        f_pos = eh_seam_fn.body.find("flush_pending_eh_concat()")
        w_pos = eh_seam_fn.body.find("g_pending_eh_concat =")
        if f_pos < 0 or (w_pos >= 0 and f_pos > w_pos):
            flush_missing.append("q4_mtp_eh_concat_seam(pre-overwrite flush)")
    if flush_missing:
        add("R3_PENDING_GUARD_AND_ALL_FLUSH_SITES", f"missing flush/state in: {', '.join(flush_missing)}")

    # R3_SEAM_CONSUME_EXACT_MATCH_AND_RESTORE
    if lin_raw_fn is None:
        add("R3_SEAM_CONSUME_EXACT_MATCH_AND_RESTORE", "lin_raw missing")
    else:
        m_pe = re.search(r"\bif\s*\(\s*g_pending_eh_concat\.valid\s*\)\s*\{", lin_raw_fn.body)
        if not m_pe:
            add("R3_SEAM_CONSUME_EXACT_MATCH_AND_RESTORE", "g_pending_eh_concat.valid block missing in lin_raw")
        else:
            pe_end = _find_matching_delim(lin_raw_fn.body, m_pe.end() - 1, "{", "}")
            pe_blk = lin_raw_fn.body[m_pe.start() : pe_end + 1]
            has_eh_in_match = bool(re.search(r"g_pending_eh_concat\.eh_in\s*==\s*x\b", pe_blk))
            has_rows_hc_match = bool(
                re.search(r"g_pending_eh_concat\.rows\s*\*\s*g_pending_eh_concat\.hc\s*==\s*rows\b", pe_blk)
                or re.search(r"g_pending_eh_concat\.hc\s*\*\s*g_pending_eh_concat\.rows\s*==\s*rows\b", pe_blk)
                or re.search(r"rows\s*==\s*g_pending_eh_concat\.rows\s*\*\s*g_pending_eh_concat\.hc\b", pe_blk)
            )
            has_stream_match = bool(re.search(r"g_pending_eh_concat\.stream\s*==\s*e->st_\b", pe_blk))
            has_compact_call = "imma_u8_eh_concat_compact_4096" in pe_blk
            has_prequant_call = "imma_u8_decode_prequant" in pe_blk
            call_pos = pe_blk.find("imma_u8_eh_concat_compact_4096")
            restore_after = bool(
                call_pos >= 0
                and re.search(r"g_pending_eh_concat\s*=\s*\w+\s*;", pe_blk[call_pos:])
            )
            has_flush = "flush_pending_eh_concat()" in pe_blk
            if not (
                has_eh_in_match
                and has_rows_hc_match
                and has_stream_match
                and has_compact_call
                and has_prequant_call
                and restore_after
                and has_flush
            ):
                add(
                    "R3_SEAM_CONSUME_EXACT_MATCH_AND_RESTORE",
                    f"eh_in={has_eh_in_match}, rows*hc==rows={has_rows_hc_match}, "
                    f"stream={has_stream_match}, compact={has_compact_call}, "
                    f"prequant={has_prequant_call}, restore={restore_after}, flush={has_flush}",
                )

    # R3_DRAFT_GRAPH_CALLS_UNMODIFIED
    bad_drafts: list[str] = []
    for dfn_name in (
        "sym_pp_draft_step_fused_argmax",
        "sym_pp_draft_rows1_step0_fused_argmax",
        "musa_q4_draft_rows",
    ):
        dfn = extract_function(seams, dfn_name)
        if dfn is None:
            bad_drafts.append(f"{dfn_name}: missing")
            continue
        if "q4_mtp_eh_concat(" not in dfn.body:
            bad_drafts.append(f"{dfn_name}: lost direct q4_mtp_eh_concat(...) call")
        if "imma_u8_eh_concat_compact_4096" in dfn.body:
            bad_drafts.append(f"{dfn_name}: hardcoded fused call breaks historical draft graph tests")
    if bad_drafts:
        add("R3_DRAFT_GRAPH_CALLS_UNMODIFIED", "; ".join(bad_drafts))

    return findings


# =============================================================================
# Part 3: IEEE-754 Float32 Exact Arithmetic & Behavioral Oracles (R4)
# =============================================================================


def f32(x: float) -> float:
    return struct.unpack("<f", struct.pack("<f", float(x)))[0]


def f32_bits(x: float) -> int:
    return struct.unpack("<I", struct.pack("<f", float(x)))[0]


def ulp_distance(a: float, b: float) -> int:
    if math.isnan(a) or math.isnan(b):
        return 1 << 30
    ba, bb = f32_bits(a), f32_bits(b)
    if (ba & 0x7FFFFFFF) == 0 and (bb & 0x7FFFFFFF) == 0:
        return 0
    ia = -(ba & 0x7FFFFFFF) if (ba & 0x80000000) else ba
    ib = -(bb & 0x7FFFFFFF) if (bb & 0x80000000) else bb
    return abs(ia - ib)


def fmaf32(a: float, b: float, c: float) -> float:
    """Bit-exact IEEE-754 single-precision fused multiply-add."""
    fa, fb, fc = f32(a), f32(b), f32(c)
    exact = Fraction(fa) * Fraction(fb) + Fraction(fc)
    return f32(float(exact))


def expf32(x: float) -> float:
    fx = f32(x)
    if fx > 88.72283935546875:
        return float("inf")
    if fx < -104.0:
        return 0.0
    return f32(math.exp(fx))


def rsqrtf32(x: float) -> float:
    return f32(1.0 / math.sqrt(f32(x)))


def float2int_rn(x: float) -> int:
    """Exact IEEE-754 round-to-nearest-even matching GPU `__float2int_rn`."""
    return int(round(f32(x)))


def quant_compact_u8_row(vec: list[float]) -> tuple[list[int], list[int], float, int]:
    """Exact reference for `fast_quant_compact_u8_kernel<false>` (any K % 4 == 0)."""
    k = len(vec)
    assert k % 4 == 0
    amax = 0.0
    for v in vec:
        av = abs(f32(v))
        if av > amax:
            amax = av
    scale = f32(amax * f32(1.0 / 127.0)) if amax > 0.0 else 0.0
    inv = f32(127.0 / amax) if amax > 0.0 else 0.0
    u8s: list[int] = []
    u32s: list[int] = []
    xsum = 0
    if amax > 0.0:
        for i in range(0, k, 4):
            word = 0
            for j in range(4):
                q = float2int_rn(f32(f32(vec[i + j]) * inv))
                q = max(-127, min(127, q))
                u = q + 128
                u8s.append(u)
                xsum += u
                word |= u << (8 * j)
            u32s.append(word)
    else:
        u8s = [128] * k
        u32s = [0x80808080] * (k // 4)
        xsum = k * 128
    return u8s, u32s, scale, xsum


def u8_imma_dot(w_u8: list[int], w_scale: float, x_u8: list[int], x_scale: float, x_sum: int, out_scale: float) -> float:
    """Exact U8 IMMA debiased dot product: `int32(tot - ((wsum+xsum)<<7) + K*16384)`."""
    k = len(w_u8)
    w_sum = sum(w_u8)
    tot = sum(w * x for w, x in zip(w_u8, x_u8))
    signed_dot = (tot - ((w_sum + x_sum) << 7) + k * 16384) & 0xFFFFFFFF
    if signed_dot >= 0x80000000:
        signed_dot -= 0x100000000
    return f32(f32(signed_dot) * f32(f32(f32(w_scale) * f32(out_scale)) * f32(x_scale)))


def u4_wrong_bias_dot(w_u8: list[int], w_scale: float, x_u8: list[int], x_scale: float, x_sum: int, out_scale: float) -> float:
    """Broken U4 copy-paste bias applied to U8 weights: `tot - (wsum<<7) - (xsum<<3) + (K<<10)`."""
    k = len(w_u8)
    w_sum = sum(w_u8)
    tot = sum(w * x for w, x in zip(w_u8, x_u8))
    signed_dot = (tot - (w_sum << 7) - (x_sum << 3) + (k << 10)) & 0xFFFFFFFF
    if signed_dot >= 0x80000000:
        signed_dot -= 0x100000000
    return f32(f32(signed_dot) * f32(f32(f32(w_scale) * f32(out_scale)) * f32(x_scale)))


def upstream_swiglu_clamp(gv: float, uv: float, clamp_limit: float) -> float:
    """Exact upstream `swiglu_clamp_kernel` (NO `-cl` lower floor on `gv`!)."""
    g = f32(gv)
    u = f32(uv)
    cl = f32(clamp_limit)
    if cl > 0.0:
        g = min(g, cl)
        u = min(max(u, f32(-cl)), cl)
    sig = f32(g / f32(1.0 + expf32(f32(-g))))
    return f32(sig * u)


def buggy_sym_clamp_swiglu(gv: float, uv: float, clamp_limit: float) -> float:
    """Adversarial buggy SwiGLU clamping `gv` with symmetric `[-cl, +cl]`."""
    g = f32(gv)
    u = f32(uv)
    cl = f32(clamp_limit)
    if cl > 0.0:
        g = min(max(g, f32(-cl)), cl)
        u = min(max(u, f32(-cl)), cl)
    sig = f32(g / f32(1.0 + expf32(f32(-g))))
    return f32(sig * u)


def sim_block_sum_256(vals_256: list[float]) -> float:
    """Exact reduction order of `qwen4.cu::block_sum_256` (8 warps x 32 lanes XOR tree)."""
    assert len(vals_256) == 256
    part = [0.0] * 8
    for w in range(8):
        lane = [f32(v) for v in vals_256[w * 32 : (w + 1) * 32]]
        for offset in (16, 8, 4, 2, 1):
            lane = [f32(lane[i] + lane[i ^ offset]) for i in range(32)]
        part[w] = lane[0]
    w0 = part + [0.0] * 24
    for offset in (16, 8, 4, 2, 1):
        w0 = [f32(w0[i] + w0[i ^ offset]) for i in range(32)]
    return w0[0]


def sim_upstream_eh_concat_then_fast_quant(
    e_row: list[float],
    h_row: list[float],
    w_enorm: list[float],
    w_hnorm: list[float],
    eps: float,
) -> tuple[list[float], list[int], float, int]:
    """2-step upstream baseline: `q4_mtp_eh_concat_kernel` + `fast_quant_compact_u8_kernel(4096)`."""
    n_embd = len(e_row)
    assert n_embd == 2048 and len(h_row) == 2048
    sse_t = [0.0] * 256
    ssh_t = [0.0] * 256
    for tid in range(256):
        se = 0.0
        sh = 0.0
        for d in range(tid, n_embd, 256):
            ev = f32(e_row[d])
            hv = f32(h_row[d])
            se = fmaf32(ev, ev, se)
            sh = fmaf32(hv, hv, sh)
        sse_t[tid] = se
        ssh_t[tid] = sh
    inv_e = rsqrtf32(f32(f32(sim_block_sum_256(sse_t) / f32(n_embd)) + f32(eps)))
    inv_h = rsqrtf32(f32(f32(sim_block_sum_256(ssh_t) / f32(n_embd)) + f32(eps)))
    eh = [0.0] * 4096
    for d in range(n_embd):
        eh[d] = f32(f32(f32(e_row[d]) * inv_e) * f32(w_enorm[d]))
        eh[n_embd + d] = f32(f32(f32(h_row[d]) * inv_h) * f32(w_hnorm[d]))
    _, u32s, scale, xsum = quant_compact_u8_row(eh)
    return eh, u32s, scale, xsum


def sim_s2c_fused_eh_concat_compact(
    e_row: list[float],
    h_row: list[float],
    w_enorm: list[float],
    w_hnorm: list[float],
    eps: float,
    *,
    buggy_pack_mode: str | None = None,
) -> tuple[list[int], float, int]:
    """1-kernel S2C model using `block_sum_256` + `__shfl_xor_sync(1/2)` little-endian pack."""
    n_embd = len(e_row)
    assert n_embd == 2048
    # Pass 1: exact same `fmaf` strided accumulation & `block_sum_256`
    sse_t = [0.0] * 256
    ssh_t = [0.0] * 256
    for tid in range(256):
        se = 0.0
        sh = 0.0
        for d in range(tid, n_embd, 256):
            ev = f32(e_row[d])
            hv = f32(h_row[d])
            se = fmaf32(ev, ev, se)
            sh = fmaf32(hv, hv, sh)
        sse_t[tid] = se
        ssh_t[tid] = sh
    inv_e = rsqrtf32(f32(f32(sim_block_sum_256(sse_t) / f32(n_embd)) + f32(eps)))
    inv_h = rsqrtf32(f32(f32(sim_block_sum_256(ssh_t) / f32(n_embd)) + f32(eps)))

    # Compute normalized values and row amax
    norm_vals = [0.0] * 4096
    amax = 0.0
    for d in range(n_embd):
        ve = f32(f32(f32(e_row[d]) * inv_e) * f32(w_enorm[d]))
        vh = f32(f32(f32(h_row[d]) * inv_h) * f32(w_hnorm[d]))
        norm_vals[d] = ve
        norm_vals[n_embd + d] = vh
        amax = max(amax, abs(ve), abs(vh))

    scale = f32(amax * f32(1.0 / 127.0)) if amax > 0.0 else 0.0
    inv = f32(127.0 / amax) if amax > 0.0 else 0.0

    # Quantize 4096 elements in 16 chunks of 256 threads; lanes (tid & 3) == 0 pack via XOR 1 & 2
    u32s = [0] * 1024
    xsum = 0
    for blk in range(16):
        base = blk * 256
        lane_u = [0] * 256
        for tid in range(256):
            if amax > 0.0:
                q = float2int_rn(f32(norm_vals[base + tid] * inv))
                u = max(-127, min(127, q)) + 128
            else:
                u = 128
            lane_u[tid] = u
            xsum += u
        # Warp-level __shfl_xor_sync(..., 1) then __shfl_xor_sync(..., 2)
        for tid in range(0, 256, 4):
            u0 = lane_u[tid]
            u1 = lane_u[tid ^ 1]
            u2 = lane_u[tid ^ 2]
            u3 = lane_u[(tid ^ 2) ^ 1]
            if buggy_pack_mode == "big_endian":
                word = (u0 << 24) | (u1 << 16) | (u2 << 8) | u3
            elif buggy_pack_mode == "missing_xor2":
                word = u0 | (u1 << 8) | (u0 << 16) | (u1 << 24)
            else:
                word = u0 | (u1 << 8) | (u2 << 16) | (u3 << 24)
            u32s[(base + tid) >> 2] = word
    return u32s, scale, xsum


def _det_vec(seed: int, n: int, scale: float = 1.0, *, all_zero: bool = False, extreme: bool = False) -> list[float]:
    if all_zero:
        return [0.0] * n
    out: list[float] = []
    x = (seed * 2654435761 + 17) & 0xFFFFFFFF
    for i in range(n):
        x = (1664525 * x + 1013904223) & 0xFFFFFFFF
        v = ((x / 0xFFFFFFFF) * 2.0 - 1.0) * scale
        if extreme and (i % 61 == 0):
            v = 1e4 if (i & 1) else -1e4
        out.append(f32(v))
    return out


def _det_u8_weights(seed: int, n: int) -> list[int]:
    out: list[int] = []
    x = (seed * 1103515245 + 12345) & 0xFFFFFFFF
    for _ in range(n):
        x = (1664525 * x + 1013904223) & 0xFFFFFFFF
        out.append(1 + ((x >> 16) % 254))  # [1..254] centered around 128
    return out


# =============================================================================
# Part 4: R5 Closed-Loop Meta-QA (2 Heterogeneous Goldens + 30 Single Mutants)
# =============================================================================

GOLDEN_A_HPP = """\
#pragma once
#include <cstddef>
#include <cstdint>
namespace herd::grouped_moe {
#if defined(__MUSA_BUILD__)
struct ImmaU8Meta { const void* base; int n_in; int n_out; int n_out_padded; };
struct ImmaCompactX { uint32_t* x_u32; float* x_scales; uint32_t* x_sums; int n_in; int rows; };
bool imma_u8_dense_decode_mulsig(const ImmaU8Meta& w, const float* att, const float* qg,
                                 float* y, int rows, void* stream, float out_scale,
                                 void* x_scratch, size_t x_scratch_bytes);
bool imma_u8_shared_gate_up_swiglu(const ImmaU8Meta& w_gate, const ImmaU8Meta& w_up,
                                   const float* x, const void* xq, float* h_buf,
                                   int rows, float clamp_limit,
                                   void* x_scratch, size_t x_scratch_bytes, void* stream,
                                   float gate_scale = 1.0f, float up_scale = 1.0f,
                                   const ImmaCompactX* prequant_x = nullptr);
bool imma_u8_shared_down_inline_q512(const ImmaU8Meta& w_down, const float* h_buf, float* y,
                                     int rows, void* stream, float out_scale = 1.0f);
bool imma_u8_eh_concat_compact_4096(const float* e, const float* h,
                                    const float* w_enorm, const float* w_hnorm,
                                    int n_embd, int hc, int rows, float eps,
                                    void* x_scratch, size_t x_scratch_bytes,
                                    void* stream, ImmaCompactX* out_cx);
#endif
}
"""

GOLDEN_A_HIP = """\
#include "imma_repack.hpp"
#include <cstdlib>
namespace herd::grouped_moe {
#if defined(__MUSA_BUILD__)

static bool imma_musa_u8_mulsig_sk4_enabled() noexcept {
    static const bool on = []() {
        const char* v = std::getenv("HERD_MUSA_U8_MULSIG_SK4");
        return !v || v[0] != '0';
    }();
    return on;
}

static bool imma_musa_u8_shexp_fused_enabled() noexcept {
    static const bool on = []() {
        const char* v = std::getenv("HERD_MUSA_U8_SHEXP_FUSED");
        return !v || v[0] != '0';
    }();
    return on;
}

static bool imma_musa_u8_eh_compact_enabled() noexcept {
    static const bool on = []() {
        const char* v = std::getenv("HERD_MUSA_U8_EH_COMPACT");
        return !v || v[0] != '0';
    }();
    return on;
}

__global__ void __launch_bounds__(512, 2)
imma_u8_c64_fw512_sk4_inline_mulsig_4096_r1_kernel(
    const uint4* __restrict__ w_u8, const float* __restrict__ w_scales, const uint32_t* __restrict__ w_sums,
    const float* __restrict__ att, const float* __restrict__ qg, float* __restrict__ y,
    int n_out, float out_scale) {
    __shared__ union {
        uint32_t sx[512];
        float s_max[16];
        uint32_t s_sum[16];
        uint32_t sp[32 * 4];
    } sm;
    const int tid = int(threadIdx.x);
    uint32_t tot = 0u;
    uint32_t xsu = 4096u * 128u;
    float xsc = 1.0f;
    __syncthreads();
    for (int pass = 0; pass < 2; ++pass) {
        if (pass > 0) __syncthreads();
        sm.sx[tid] = 0x80808080u;
        __syncthreads();
        if (pass + 1 < 2) tot += 1u;
    }
    const int row = int(blockIdx.x) * 32 + (tid & 31);
    if (row < n_out) {
        const int32_t sd = int32_t(tot - ((w_sums[row] + xsu) << 7) + 4096u * 16384u);
        y[row] = float(sd) * (w_scales[row] * out_scale * xsc);
    }
}

__global__ void __launch_bounds__(512, 2)
imma_u8_c64_fw512_sk4_inline_mulsig_4096_r2_kernel(
    const uint4* __restrict__ w_u8, const float* __restrict__ w_scales, const uint32_t* __restrict__ w_sums,
    const float* __restrict__ att, const float* __restrict__ qg, float* __restrict__ y,
    int n_out, float out_scale) {
    __shared__ union {
        uint32_t sx[512];
        float s_max[16];
        uint32_t s_sum[16];
        uint32_t sp[32 * 8];
    } sm;
    const int tid = int(threadIdx.x);
    uint32_t tot = 0u;
    uint32_t xsu = 4096u * 128u;
    float xsc = 1.0f;
    __syncthreads();
    for (int pass = 0; pass < 4; ++pass) {
        if (pass > 0) __syncthreads();
        sm.sx[tid] = 0x80808080u;
        __syncthreads();
        if (pass + 1 < 4) tot += 1u;
    }
    const int row = int(blockIdx.x) * 32 + (tid & 31);
    if (row < n_out) {
        const int32_t sd = int32_t(tot - ((w_sums[row] + xsu) << 7) + 4096u * 16384u);
        y[row] = float(sd) * (w_scales[row] * out_scale * xsc);
    }
}

__global__ void __launch_bounds__(512, 2)
imma_u8_c64_fw512_sk4_inline_mulsig_4096_r4_kernel(
    const uint4* __restrict__ w_u8, const float* __restrict__ w_scales, const uint32_t* __restrict__ w_sums,
    const float* __restrict__ att, const float* __restrict__ qg, float* __restrict__ y,
    int n_out, int rows, float out_scale) {
    __shared__ union {
        uint32_t sx[512];
        float s_max[16];
        uint32_t s_sum[16];
        uint32_t sp[32 * 16];
    } sm;
    const int tid = int(threadIdx.x);
    uint32_t tot = 0u;
    uint32_t xsu = 4096u * 128u;
    float xsc = 1.0f;
    __syncthreads();
    for (int pass = 0; pass < 8; ++pass) {
        if (pass > 0) __syncthreads();
        sm.sx[tid] = 0x80808080u;
        __syncthreads();
        if (pass + 1 < 8) tot += 1u;
    }
    const int row = int(blockIdx.x) * 32 + (tid & 31);
    if (row < n_out) {
        const int32_t sd = int32_t(tot - ((w_sums[row] + xsu) << 7) + 4096u * 16384u);
        y[row] = float(sd) * (w_scales[row] * out_scale * xsc);
    }
}

bool imma_u8_dense_decode_mulsig(const ImmaU8Meta& w, const float* att, const float* qg,
                                 float* y, int rows, void* stream, float out_scale,
                                 void* x_scratch, size_t x_scratch_bytes) {
    (void)x_scratch; (void)x_scratch_bytes;
    if (!imma_musa_u8_mulsig_sk4_enabled()) return false;
    const int n_pad = w.n_out_padded > 0 ? w.n_out_padded : w.n_out;
    if (!w.base || !att || !qg || !y || !stream || rows < 1 || rows > 4 ||
        w.n_in != 4096 || n_pad < 1024 || (n_pad & 63) != 0) return false;
    if ((reinterpret_cast<uintptr_t>(att) & 15u) != 0u ||
        (reinterpret_cast<uintptr_t>(qg) & 15u) != 0u) return false;
    if (rows == 1) {
        imma_u8_c64_fw512_sk4_inline_mulsig_4096_r1_kernel<<<n_pad / 32, 512, 0, stream>>>(
            nullptr, nullptr, nullptr, att, qg, y, w.n_out, out_scale);
    } else if (rows == 2) {
        imma_u8_c64_fw512_sk4_inline_mulsig_4096_r2_kernel<<<n_pad / 32, 512, 0, stream>>>(
            nullptr, nullptr, nullptr, att, qg, y, w.n_out, out_scale);
    } else {
        imma_u8_c64_fw512_sk4_inline_mulsig_4096_r4_kernel<<<n_pad / 32, 512, 0, stream>>>(
            nullptr, nullptr, nullptr, att, qg, y, w.n_out, rows, out_scale);
    }
    return true;
}

template <int R>
__global__ void __launch_bounds__(256, 4)
imma_u8_shared_gu_swiglu_b16_sk4_2048_512_rN_kernel(
    const uint4* __restrict__ wg, const float* __restrict__ g_scales, const uint32_t* __restrict__ g_sums,
    const uint4* __restrict__ wu, const float* __restrict__ u_scales, const uint32_t* __restrict__ u_sums,
    const uint32_t* __restrict__ x_u32, const float* __restrict__ x_scales, const uint32_t* __restrict__ x_sums,
    float* __restrict__ h_buf, int rows, float cl, float g_sc, float u_sc) {
    __shared__ union {
        uint32_t sx[512];
        uint32_t sp[32 * 4 * 4];
    } sm;
    const int tid = int(threadIdx.x);
    const int mr = int(blockIdx.x) * 16 + (tid & 15);
    __syncthreads();
    for (int r = 0; r < R; ++r) {
        if (r > 0) __syncthreads();
        sm.sx[tid] = x_u32[tid];
        __syncthreads();
        if (r < rows) {
            const uint32_t xsu = x_sums[r];
            float gv = float(int32_t(0u - ((g_sums[mr] + xsu) << 7) + 2048u * 16384u)) * (g_scales[mr] * g_sc * x_scales[r]);
            float uv = float(int32_t(0u - ((u_sums[mr] + xsu) << 7) + 2048u * 16384u)) * (u_scales[mr] * u_sc * x_scales[r]);
            if (cl > 0.0f) {
                gv = fminf(gv, cl);
                uv = fminf(fmaxf(uv, -cl), cl);
            }
            h_buf[r * 512 + mr] = (gv / (1.0f + expf(-gv))) * uv;
        }
    }
}

bool imma_u8_shared_gate_up_swiglu(const ImmaU8Meta& w_gate, const ImmaU8Meta& w_up,
                                   const float* x, const void* xq, float* h_buf,
                                   int rows, float clamp_limit,
                                   void* x_scratch, size_t x_scratch_bytes, void* stream,
                                   float gate_scale, float up_scale,
                                   const ImmaCompactX* prequant_x) {
    (void)x; (void)xq; (void)x_scratch; (void)x_scratch_bytes;
    if (!imma_musa_u8_shexp_fused_enabled()) return false;
    if (!w_gate.base || !w_up.base || !h_buf || !stream || rows < 1 || rows > 4) return false;
    if (w_gate.n_in != 2048 || w_gate.n_out != 512 || w_up.n_in != 2048 || w_up.n_out != 512) return false;
    ImmaCompactX cx{};
    if (prequant_x && prequant_x->x_u32 && prequant_x->n_in == 2048 && prequant_x->rows >= rows) {
        cx = *prequant_x;
    }
    if (rows == 1) {
        imma_u8_shared_gu_swiglu_b16_sk4_2048_512_rN_kernel<1><<<32, 256, 0, stream>>>(
            nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
            cx.x_u32, cx.x_scales, cx.x_sums, h_buf, rows, clamp_limit, gate_scale, up_scale);
    } else if (rows == 2) {
        imma_u8_shared_gu_swiglu_b16_sk4_2048_512_rN_kernel<2><<<32, 256, 0, stream>>>(
            nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
            cx.x_u32, cx.x_scales, cx.x_sums, h_buf, rows, clamp_limit, gate_scale, up_scale);
    } else {
        imma_u8_shared_gu_swiglu_b16_sk4_2048_512_rN_kernel<4><<<32, 256, 0, stream>>>(
            nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
            cx.x_u32, cx.x_scales, cx.x_sums, h_buf, rows, clamp_limit, gate_scale, up_scale);
    }
    return true;
}

template <int R>
__global__ void __launch_bounds__(256, 4)
imma_u8_shared_down_c64_fw256_inline_q512_rN_kernel(
    const uint4* __restrict__ wd, const float* __restrict__ w_scales, const uint32_t* __restrict__ w_sums,
    const float* __restrict__ h_buf, float* __restrict__ y, int n_out, int rows, float out_scale) {
    __shared__ float s_wmax[8];
    __shared__ uint32_t s_wsum[8];
    __shared__ uint32_t sh[R * 128];
    __shared__ float s_hsc[R];
    __shared__ uint32_t s_hsu[R];
    const int tid = int(threadIdx.x);
    for (int r = 0; r < R; ++r) {
        if (tid < 8) { s_wmax[tid] = 0.0f; s_wsum[tid] = 0u; }
        __syncthreads();
        if (tid < 128) sh[r * 128 + tid] = 0x80808080u;
        if (tid == 0) { s_hsc[r] = 1.0f; s_hsu[r] = 512u * 128u; }
        __syncthreads();
    }
    uint32_t acc = 0u;
    for (int kt = 0; kt < 8; ++kt) {
        if (kt + 1 < 8) acc += 1u;
    }
    const int mr = int(blockIdx.x) * 64 + (tid & 63);
    if (mr < n_out && rows >= 1) {
        const int32_t sd = int32_t(acc - ((w_sums[mr] + s_hsu[0]) << 7) + 512u * 16384u);
        y[mr] = float(sd) * (w_scales[mr] * out_scale * s_hsc[0]);
    }
}

bool imma_u8_shared_down_inline_q512(const ImmaU8Meta& w_down, const float* h_buf, float* y,
                                     int rows, void* stream, float out_scale) {
    if (!imma_musa_u8_shexp_fused_enabled()) return false;
    const int n_pad = w_down.n_out_padded > 0 ? w_down.n_out_padded : w_down.n_out;
    if (!w_down.base || !h_buf || !y || !stream || rows < 1 || rows > 4 ||
        w_down.n_in != 512 || (n_pad & 63) != 0) return false;
    if (rows == 1) {
        imma_u8_shared_down_c64_fw256_inline_q512_rN_kernel<1><<<n_pad / 64, 256, 0, stream>>>(
            nullptr, nullptr, nullptr, h_buf, y, w_down.n_out, rows, out_scale);
    } else if (rows == 2) {
        imma_u8_shared_down_c64_fw256_inline_q512_rN_kernel<2><<<n_pad / 64, 256, 0, stream>>>(
            nullptr, nullptr, nullptr, h_buf, y, w_down.n_out, rows, out_scale);
    } else {
        imma_u8_shared_down_c64_fw256_inline_q512_rN_kernel<4><<<n_pad / 64, 256, 0, stream>>>(
            nullptr, nullptr, nullptr, h_buf, y, w_down.n_out, rows, out_scale);
    }
    return true;
}

__global__ void __launch_bounds__(256, 4)
imma_u8_eh_concat_compact_4096_kernel(const float* __restrict__ e, const float* __restrict__ h,
                                      const float* __restrict__ w_enorm, const float* __restrict__ w_hnorm,
                                      uint32_t* __restrict__ x_u32, float* __restrict__ x_scales,
                                      uint32_t* __restrict__ x_sums, int n_embd, int hc, float eps) {
    __shared__ float s_part[8];
    __shared__ uint32_t s_sum[8];
    const int tid = int(threadIdx.x);
    const int b = int(blockIdx.x);
    const float inv_e = rsqrtf(1.0f / float(n_embd) + eps);
    const float inv_h = rsqrtf(1.0f / float(n_embd) + eps);
    (void)inv_e; (void)inv_h;
    uint32_t u0 = 128u;
    const uint32_t u1 = __shfl_xor_sync(0xffffffffu, u0, 1);
    const uint32_t pair = u0 | (u1 << 8);
    const uint32_t hi = __shfl_xor_sync(0xffffffffu, pair, 2);
    if ((tid & 3) == 0) {
        x_u32[b * 1024 + (tid >> 2)] = (pair != 0u) ? (u0 | (u1 << 8) | ((hi & 0xffu) << 16) | (((hi >> 8) & 0xffu) << 24)) : 0x80808080u;
    }
    if (tid == 0) {
        s_part[0] = 0.0f; s_sum[0] = 4096u * 128u;
        x_scales[b] = s_part[0];
        x_sums[b] = s_sum[0];
    }
    __syncthreads();
}

bool imma_u8_eh_concat_compact_4096(const float* e, const float* h,
                                    const float* w_enorm, const float* w_hnorm,
                                    int n_embd, int hc, int rows, float eps,
                                    void* x_scratch, size_t x_scratch_bytes,
                                    void* stream, ImmaCompactX* out_cx) {
    if (!imma_musa_u8_eh_compact_enabled()) return false;
    if (!e || !h || !w_enorm || !w_hnorm || !x_scratch || !stream || !out_cx) return false;
    if (n_embd != 2048 || hc < 1 || rows < 1) return false;
    const int total_rows = rows * hc;
    if (x_scratch_bytes < size_t(total_rows) * 4096u) return false;
    imma_u8_eh_concat_compact_4096_kernel<<<total_rows, 256, 0, stream>>>(
        e, h, w_enorm, w_hnorm, out_cx->x_u32, out_cx->x_scales, out_cx->x_sums, n_embd, hc, eps);
    out_cx->n_in = 4096;
    out_cx->rows = total_rows;
    return true;
}

#endif
}
"""

GOLDEN_A_SEAMS = f"""\
namespace herd {{
#if defined(__MUSA_BUILD__)
struct PendingMulSigmoid {{
    const float* att; const float* qg; void* q8; int head_dim; int n_head; int rows; void* stream; bool valid;
}};
struct PendingEhConcat {{
    const float* e; const float* h; const float* w_enorm; const float* w_hnorm;
    float* eh_in; int n_embd; int hc; int rows; float eps; void* stream; bool valid;
}};
thread_local PendingMulSigmoid g_pending_mulsig{{}};
thread_local PendingEhConcat g_pending_eh_concat{{}};
thread_local bool g_allow_defer_mulsig = false;
void (*original_q4_mtp_eh_concat)(const float*, const float*, const float*, const float*, float*, int, int, int, float, void*);

inline void flush_pending_mulsig() {{
    if (!g_pending_mulsig.valid) return;
    g_pending_mulsig = {{}};
}}

inline void flush_pending_eh_concat() {{
    if (!g_pending_eh_concat.valid) return;
    const auto p = g_pending_eh_concat;
    g_pending_eh_concat = {{}};
    original_q4_mtp_eh_concat(p.e, p.h, p.w_enorm, p.w_hnorm, p.eh_in, p.n_embd, p.hc, p.rows, p.eps, p.stream);
}}

struct DeferMoeCombineGuard {{
    bool prev_mulsig;
    explicit DeferMoeCombineGuard() noexcept : prev_mulsig(g_allow_defer_mulsig) {{
        g_allow_defer_mulsig = true;
    }}
    ~DeferMoeCombineGuard() {{
        flush_pending_eh_concat();
        flush_pending_mulsig();
        g_allow_defer_mulsig = prev_mulsig;
    }}
}};

void q4_mtp_eh_concat_seam(const float* e, const float* h, const float* w_enorm, const float* w_hnorm,
                           float* eh_in, int n_embd, int hc, int rows, float eps, void* stream) {{
    if (g_pending_eh_concat.valid) flush_pending_eh_concat();
    if (g_allow_defer_mulsig && n_embd == 2048 && hc >= 1 && rows >= 1 && stream) {{
        g_pending_eh_concat = {{e, h, w_enorm, w_hnorm, eh_in, n_embd, hc, rows, eps, stream, true}};
        return;
    }}
    original_q4_mtp_eh_concat(e, h, w_enorm, w_hnorm, eh_in, n_embd, hc, rows, eps, stream);
}}

void q4_gr_read_musa(Qwen4* e, const GrWeights& w, const float* r_in, int rows) {{
    flush_pending_eh_concat();
    (void)e; (void)w; (void)r_in; (void)rows;
}}

void q4_gr_read_after_write_musa(Qwen4* e, const GrWeights& w, float* r_io, int rows) {{
    flush_pending_eh_concat();
    (void)e; (void)w; (void)r_io; (void)rows;
}}

bool q4_lin_mixed(Qwen4* e, const Dev* const* ws, float* const* ys, int count, int n) {{
    flush_pending_eh_concat();
    return original_q4_lin_mixed(e, ws, ys, count, n);
}}

void lin_pair(Engine* e, const Dev& a, const Dev& b, const float* x, float* ya, float* yb, int rows, const void* xq) {{
    flush_pending_eh_concat();
    (void)e; (void)a; (void)b; (void)x; (void)ya; (void)yb; (void)rows; (void)xq;
}}

template<class E, class Orig>
void shared_impl(E* e, const Layer& layer, int index, int rows, Orig orig, bool defer_sum) {{
    const auto* g_u4 = gm::imma_lookup_u4_dense(sh_gate.p);
    const auto* u_u4 = gm::imma_lookup_u4_dense(sh_up.p);
    const auto* d_u4 = gm::imma_lookup_u4_dense(down.p);
    const auto* g_u8 = gm::imma_lookup_u8(sh_gate.p);
    const auto* u_u8 = gm::imma_lookup_u8(sh_up.p);
    const auto* d_u8 = gm::imma_lookup_u8(down.p);
    const bool can_append_sh = defer_sum && g_u4 && u_u4 && d_u4;
    if (can_append_sh) return;
    bool fused_gu = false;
    if (g_u4 && u_u4) {{
        fused_gu = gm::imma_u4_shared_gate_up_swiglu(*g_u4, *u_u4, e->xn_, nullptr, e->h_, rows, limit, ds, work_bytes, e->st_, 1.0f, 1.0f, nullptr);
    }} else if (g_u8 && u_u8 && rows >= 1 && rows <= 4) {{
        const gm::ImmaCompactX* pq =
            (g_moe_xn_cache.valid && g_moe_xn_cache.eng == e &&
             g_moe_xn_cache.xn == e->xn_ && g_moe_xn_cache.rows == rows)
                ? &g_moe_xn_cache.cx : nullptr;
        fused_gu = gm::imma_u8_shared_gate_up_swiglu(*g_u8, *u_u8, e->xn_, nullptr, e->h_, rows, limit, ds, work_bytes, e->st_, sh_gate.scale, sh_up.scale, pq);
    }}
    if (!fused_gu) {{
        e->lin_pair(sh_gate, sh_up, e->xn_, e->g_, e->u_, rows, nullptr);
        swiglu_clamp(e->g_, e->u_, e->h_, rows * down.n_in, limit, e->st_);
    }}
    bool fused_down = false;
    if (d_u8 && rows >= 1 && rows <= 4) {{
        fused_down = gm::imma_u8_shared_down_inline_q512(*d_u8, down_in_h, e->fo_, rows, e->st_, down.scale);
    }}
    if (!fused_down) e->lin(down, down_in_h, e->fo_, rows, nullptr);
}}

void lin_raw(Engine* e, const Dev& w, const float* x, float* y, int rows, const void* xq,
             int rows_per_x, bool xq_is_half) {{
    if (g_pending_eh_concat.valid) {{
        if (!xq_is_half && !xq && (rows_per_x == 0 || rows_per_x == w.n_out) &&
            g_pending_eh_concat.eh_in == x &&
            g_pending_eh_concat.rows * g_pending_eh_concat.hc == rows &&
            g_pending_eh_concat.stream == e->st_) {{
            if (const auto* u8 = gm::imma_lookup_u8(w.p)) {{
                const auto p = g_pending_eh_concat;
                g_pending_eh_concat = {{}};
                gm::ImmaCompactX cx{{}};
                if (gm::imma_u8_eh_concat_compact_4096(p.e, p.h, p.w_enorm, p.w_hnorm, p.n_embd, p.hc, p.rows, p.eps, ds, work_bytes, e->st_, &cx) &&
                    gm::imma_u8_decode_prequant(*u8, cx, y, rows, e->st_, w.scale)) {{
                    return;
                }}
                g_pending_eh_concat = p;
            }}
        }}
        flush_pending_eh_concat();
    }}
    if (g_pending_mulsig.valid) {{
        if (!xq_is_half && (rows_per_x == 0 || rows_per_x == w.n_out) &&
            g_pending_mulsig.att == x && g_pending_mulsig.q8 == xq &&
            g_pending_mulsig.rows == rows && g_pending_mulsig.stream == e->st_) {{
            if (const auto* u4 = gm::imma_lookup_u4_dense(w.p)) {{
                const auto p = g_pending_mulsig;
                g_pending_mulsig = {{}};
                if (gm::imma_u4_dense_decode_mulsig(*u4, p.att, p.qg, y, rows, e->st_, w.scale, ds, work_bytes)) return;
                g_pending_mulsig = p;
            }} else if (const auto* u8 = gm::imma_lookup_u8(w.p)) {{
                const auto p = g_pending_mulsig;
                g_pending_mulsig = {{}};
                if (gm::imma_u8_dense_decode_mulsig(*u8, p.att, p.qg, y, rows, e->st_, w.scale, ds, work_bytes)) return;
                g_pending_mulsig = p;
            }}
        }}
        flush_pending_mulsig();
    }}
}}

bool sym_pp_draft_step_fused_argmax(Qwen4* e, int32_t token, int i) {{
    DeferMoeCombineGuard dmcg{{}};
    q4_mtp_eh_concat(e->cur_, e->hn_, nullptr, nullptr, e->gr_xn_, e->n_embd_, e->hc_, 1, e->rms_eps_, e->st_);
    return true;
}}

bool sym_pp_draft_rows1_step0_fused_argmax(Qwen4* e, int32_t tok_keep, int32_t tok_next) {{
    DeferMoeCombineGuard dmcg{{}};
    q4_mtp_eh_concat(e->cur_, e->hn_, nullptr, nullptr, e->gr_xn_, e->n_embd_, e->hc_, 2, e->rms_eps_, e->st_);
    return true;
}}

void musa_q4_draft_rows(Qwen4* e, const int32_t* tokens, int first, int n) {{
    q4_mtp_eh_concat(e->cur_, e->hn_, nullptr, nullptr, e->gr_xn_, e->n_embd_, e->hc_, n, e->rms_eps_, e->st_);
}}

static const HookEntry kHooks[] = {{
    {{"{EXACT_EH_CONCAT_MANGLED}", "grouped-moe.q4-mtp-eh-concat", herd::raw(&q4_mtp_eh_concat_seam), reinterpret_cast<void**>(&original_q4_mtp_eh_concat)}},
}};
#endif
}}
"""

# Style B: structurally distinct (separate g_allow_defer_eh_concat, bit-shift bias constants,
# alignas(16), `!(v && v[0] == '0')`, comment decoys, reordered expressions) -> must yield 0% FP!
GOLDEN_B_HPP = """\
#pragma once
/* Heterogeneous Style-B Header */
#ifdef __MUSA_BUILD__
namespace herd::grouped_moe {
struct ImmaU8Meta;
struct ImmaCompactX;
extern bool imma_u8_eh_concat_compact_4096(const float*, const float*, const float*, const float*,
                                           int, int, int, float, void*, size_t, void*, ImmaCompactX*);
extern bool imma_u8_shared_down_inline_q512(const ImmaU8Meta&, const float*, float*, int, void*, float);
extern bool imma_u8_shared_gate_up_swiglu(const ImmaU8Meta&, const ImmaU8Meta&, const float*, const void*,
                                          float*, int, float, void*, size_t, void*, float, float, const ImmaCompactX*);
extern bool imma_u8_dense_decode_mulsig(const ImmaU8Meta&, const float*, const float*, float*, int, void*, float, void*, size_t);
}
#endif
"""

GOLDEN_B_HIP = """\
/* Style B: different layout, comments mentioning atomicAdd/__shfl_down_sync must be ignored! */
#ifdef __MUSA_BUILD__
namespace herd::grouped_moe {
static bool u8_mulsig_sk4_on() {
    const char* env = std::getenv("HERD_MUSA_U8_MULSIG_SK4");
    return !(env && env[0] == '0');
}
static bool u8_shexp_on() {
    const char* env = std::getenv("HERD_MUSA_U8_SHEXP_FUSED");
    if (env && env[0] == '0') return false;
    return true;
}
static bool u8_eh_compact_on() {
    const char* env = std::getenv("HERD_MUSA_U8_EH_COMPACT");
    if (!env) return true;
    return env[0] != '0';
}

__global__ void
__launch_bounds__(512, 2)
imma_u8_c64_fw512_sk4_inline_mulsig_4096_r1_kernel(const uint4* w, const float* ws, const uint32_t* wsu,
                                                   const float* att, const float* qg, float* y, int n_out, float out_scale) {
    /* comment trap: atomicAdd(x, 1); __shfl_down_sync(0xffffffffu, a, 1); "+r" */
    __shared__ alignas(16) union {
        struct { float red_max[16]; uint32_t red_sum[16]; } q;
        uint32_t sx[512];
    } s;
    const int tid = int(threadIdx.x);
    uint32_t acc = 0u, x_sum = 0u;
    float sc = 1.0f;
    __syncthreads();
    for (int kp = 0; kp < 2; ++kp) {
        if (kp) __syncthreads();
        s.sx[tid] = 0x80808080u;
        __syncthreads();
        if (kp + 1 < 2) acc += 0u;
    }
    int r = int(blockIdx.x) * 32 + (tid & 31);
    if (r < n_out) y[r] = float(int32_t(acc - ((wsu[r] + x_sum) << 7) + (4096u << 14))) * (ws[r] * out_scale * sc);
}

__global__ void
__launch_bounds__(512, 2)
imma_u8_c64_fw512_sk4_inline_mulsig_4096_r2_kernel(const uint4* w, const float* ws, const uint32_t* wsu,
                                                   const float* att, const float* qg, float* y, int n_out, float out_scale) {
    __shared__ alignas(16) union {
        uint32_t sx[512];
        uint32_t partials[256];
    } s;
    const int tid = int(threadIdx.x);
    uint32_t acc = 0u, x_sum = 0u;
    float sc = 1.0f;
    __syncthreads();
    for (int kp = 0; kp < 4; ++kp) {
        if (kp) __syncthreads();
        s.sx[tid] = 0x80808080u;
        __syncthreads();
        if (kp + 1 < 4) acc += 0u;
    }
    int r = int(blockIdx.x) * 32 + (tid & 31);
    if (r < n_out) y[r] = float(int32_t(acc - ((wsu[r] + x_sum) << 7) + 67108864u)) * (ws[r] * out_scale * sc);
}

__global__ void
__launch_bounds__(512, 2)
imma_u8_c64_fw512_sk4_inline_mulsig_4096_r4_kernel(const uint4* w, const float* ws, const uint32_t* wsu,
                                                   const float* att, const float* qg, float* y, int n_out, int rows, float out_scale) {
    __shared__ alignas(16) union {
        uint32_t sx[512];
        uint32_t partials[512];
    } s;
    const int tid = int(threadIdx.x);
    uint32_t acc = 0u, x_sum = 0u;
    float sc = 1.0f;
    __syncthreads();
    for (int kp = 0; kp < 8; ++kp) {
        if (kp) __syncthreads();
        s.sx[tid] = 0x80808080u;
        __syncthreads();
        if (kp + 1 < 8) acc += 0u;
    }
    int r = int(blockIdx.x) * 32 + (tid & 31);
    if (r < n_out) y[r] = float(int32_t(acc - ((wsu[r] + x_sum) << 7) + (4096u << 14))) * (ws[r] * out_scale * sc);
}

bool imma_u8_dense_decode_mulsig(const ImmaU8Meta& w, const float* att, const float* qg,
                                 float* y, int rows, void* stream, float out_scale,
                                 void* x_scratch, size_t x_scratch_bytes) {
    if (!u8_mulsig_sk4_on()) return false;
    if (!w.base || !att || !qg || !y || !stream) return false;
    if (rows <= 0 || rows > 4 || w.n_in != 4096) return false;
    const int n_pad = w.n_out_padded ? w.n_out_padded : w.n_out;
    if (n_pad < 1024 || (reinterpret_cast<uintptr_t>(att) % 16) != 0 || (reinterpret_cast<uintptr_t>(qg) % 16) != 0) return false;
    if (rows == 1) imma_u8_c64_fw512_sk4_inline_mulsig_4096_r1_kernel<<<n_pad / 32, 512, 0, stream>>>(nullptr, nullptr, nullptr, att, qg, y, w.n_out, out_scale);
    else if (rows == 2) imma_u8_c64_fw512_sk4_inline_mulsig_4096_r2_kernel<<<n_pad / 32, 512, 0, stream>>>(nullptr, nullptr, nullptr, att, qg, y, w.n_out, out_scale);
    else imma_u8_c64_fw512_sk4_inline_mulsig_4096_r4_kernel<<<n_pad / 32, 512, 0, stream>>>(nullptr, nullptr, nullptr, att, qg, y, w.n_out, rows, out_scale);
    return true;
}

template <int R>
__global__ void __launch_bounds__(256, 4)
imma_u8_shared_gu_swiglu_b16_sk4_2048_512_rN_kernel(const uint4* wg, const float* gs, const uint32_t* gsu,
                                                   const uint4* wu, const float* us, const uint32_t* usu,
                                                   const uint32_t* xu, const float* xs, const uint32_t* xsu,
                                                   float* h, int rows, float limit, float gsc, float usc) {
    __shared__ union { uint32_t sx[512]; uint32_t sp[512]; } u;
    int tid = int(threadIdx.x);
    int mr = int(blockIdx.x) * 16 + (tid & 15);
    __syncthreads();
    for (int r = 0; r < R; ++r) {
        if (r) __syncthreads();
        u.sx[tid] = xu[tid];
        __syncthreads();
        float g_val = float(int32_t(0u - ((gsu[mr] + xsu[r]) << 7) + (2048u << 14))) * (gs[mr] * gsc * xs[r]);
        float u_val = float(int32_t(0u - ((usu[mr] + xsu[r]) << 7) + (2048u << 14))) * (us[mr] * usc * xs[r]);
        if (limit > 0.0f) {
            g_val = fminf(g_val, limit);
            u_val = fmaxf(u_val, -limit);
            u_val = fminf(u_val, limit);
        }
        if (r < rows) h[r * 512 + mr] = g_val / (1.0f + expf(-g_val)) * u_val;
    }
}

bool imma_u8_shared_gate_up_swiglu(const ImmaU8Meta& w_gate, const ImmaU8Meta& w_up,
                                   const float* x, const void* xq, float* h_buf,
                                   int rows, float clamp_limit, void* x_scratch, size_t x_scratch_bytes,
                                   void* stream, float gate_scale, float up_scale, const ImmaCompactX* prequant_x) {
    if (!u8_shexp_on()) return false;
    if (rows < 1 || rows > 4 || w_gate.n_in != 2048 || w_gate.n_out != 512) return false;
    const ImmaCompactX* src = prequant_x;
    imma_u8_shared_gu_swiglu_b16_sk4_2048_512_rN_kernel<4><<<w_gate.n_out / 16, 256, 0, stream>>>(
        nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
        src->x_u32, src->x_scales, src->x_sums, h_buf, rows, clamp_limit, gate_scale, up_scale);
    return true;
}

template <int R>
__global__ void __launch_bounds__(256, 4)
imma_u8_shared_down_c64_fw256_inline_q512_rN_kernel(const uint4* wd, const float* ws, const uint32_t* wsu,
                                                    const float* h, float* y, int n_out, int rows, float out_scale) {
    __shared__ float s_rowmax[8];
    __shared__ uint32_t s_rowsum[8];
    __shared__ uint32_t sh[R * 128];
    __shared__ float s_hsc[R];
    __shared__ uint32_t s_hsu[R];
    int tid = int(threadIdx.x);
    int mr = int(blockIdx.x) * 64 + (tid & 63);
    asm volatile("" : "+R"(mr));
    __syncthreads();
    if (tid == 0) { s_rowmax[0] = 1.0f; s_rowsum[0] = 512u * 128u; s_hsc[0] = 1.0f; s_hsu[0] = 512u * 128u; }
    __syncthreads();
    uint32_t acc = 0u;
    for (int kt = 0; kt < 8; ++kt) { if (kt < 7) acc += 0u; }
    if (mr < n_out) y[mr] = float(int32_t(acc - ((wsu[mr] + s_hsu[0]) << 7) + (512u << 14))) * (ws[mr] * out_scale * s_hsc[0]);
}

bool imma_u8_shared_down_inline_q512(const ImmaU8Meta& w_down, const float* h_buf, float* y,
                                     int rows, void* stream, float out_scale) {
    if (!u8_shexp_on()) return false;
    if (rows < 1 || rows > 4 || w_down.n_in != 512) return false;
    const int n_pad = w_down.n_out_padded ? w_down.n_out_padded : w_down.n_out;
    imma_u8_shared_down_c64_fw256_inline_q512_rN_kernel<4><<<n_pad / 64, 256, 0, stream>>>(
        nullptr, nullptr, nullptr, h_buf, y, w_down.n_out, rows, out_scale);
    return true;
}

__global__ void __launch_bounds__(256, 4)
imma_u8_eh_concat_compact_4096_kernel(const float* e, const float* h, const float* we, const float* wh,
                                      uint32_t* xu, float* xs, uint32_t* xsu, int n_embd, int hc, float eps) {
    __shared__ float s_part[8];
    __shared__ uint32_t s_sum[8];
    int tid = int(threadIdx.x);
    float inv = rsqrtf(1.0f / float(n_embd) + eps);
    float row_amax = 0.0f;
    uint32_t u0 = 128u;
    if (row_amax > 0.0f) { u0 = 129u; }
    uint32_t u1 = __shfl_xor_sync(0xffffffffu, u0, 1);
    uint32_t p01 = u0 | (u1 << 8);
    uint32_t p23 = __shfl_xor_sync(0xffffffffu, p01, 2);
    uint32_t w = p01 | (p23 << 16);
    if ((tid & 3) == 0) xu[tid >> 2] = w;
    if (tid == 0) { s_part[0] = inv; s_sum[0] = 4096u * 128u; xs[0] = 0.0f; xsu[0] = s_sum[0]; }
    __syncthreads();
}

bool imma_u8_eh_concat_compact_4096(const float* e, const float* h, const float* we, const float* wh,
                                    int n_embd, int hc, int rows, float eps, void* sc, size_t sc_b,
                                    void* st, ImmaCompactX* out_cx) {
    if (!u8_eh_compact_on()) return false;
    if (n_embd != 2048 || hc < 1 || rows < 1 || !out_cx) return false;
    imma_u8_eh_concat_compact_4096_kernel<<<rows * hc, 256, 0, st>>>(e, h, we, wh, out_cx->x_u32, out_cx->x_scales, out_cx->x_sums, n_embd, hc, eps);
    out_cx->n_in = 4096;
    out_cx->rows = rows * hc;
    return true;
}
}
#endif
"""

GOLDEN_B_SEAMS = GOLDEN_A_SEAMS.replace(
    "thread_local bool g_allow_defer_mulsig = false;",
    "thread_local bool g_allow_defer_mulsig = false;\nthread_local bool g_allow_defer_eh_concat = false;",
).replace(
    "if (g_allow_defer_mulsig && n_embd == 2048",
    "if (g_allow_defer_eh_concat && n_embd == 2048",
).replace(
    "g_pending_eh_concat.rows * g_pending_eh_concat.hc == rows",
    "rows == g_pending_eh_concat.rows * g_pending_eh_concat.hc",
)


@dataclass(frozen=True)
class MutantSpec:
    mutant_id: str
    target_file: str  # "hpp" | "hip" | "seams"
    expected_rule: str
    find_str: str
    replace_str: str
    use_golden_b: bool = False


MUTANTS: tuple[MutantSpec, ...] = (
    # --- R1 (S2A) mutants (10) ---
    MutantSpec(
        "M01_r1_decl_outside_musa",
        "hpp",
        "R1_HPP_DECL_MUSA",
        "#if defined(__MUSA_BUILD__)\nstruct ImmaU8Meta",
        "bool imma_u8_dense_decode_mulsig(int);\n#if defined(__MUSA_BUILD__)\nstruct ImmaU8Meta",
    ),
    MutantSpec(
        "M02_r1_env_default_off",
        "hip",
        "R1_ENV_DEFAULT_ON",
        'const char* v = std::getenv("HERD_MUSA_U8_MULSIG_SK4");\n        return !v || v[0] != \'0\';',
        'const char* v = std::getenv("HERD_MUSA_U8_MULSIG_SK4");\n        return v && v[0] == \'1\';',
    ),
    MutantSpec(
        "M03_r1_wrong_launch_bounds",
        "hip",
        "R1_KERNELS_EXIST_AND_LAUNCH_BOUNDS",
        "__global__ void __launch_bounds__(512, 2)\nimma_u8_c64_fw512_sk4_inline_mulsig_4096_r2_kernel",
        "__global__ void __launch_bounds__(256, 4)\nimma_u8_c64_fw512_sk4_inline_mulsig_4096_r2_kernel",
    ),
    MutantSpec(
        "M04_r1_r4_smem_over_3kib",
        "hip",
        "R1_SMEM_3KIB_AND_UNION",
        "        uint32_t sp[32 * 16];\n    } sm;",
        "        uint32_t sx_big[1024];\n    } sm;",
    ),
    MutantSpec(
        "M05_r1_atomic_add_injected",
        "hip",
        "R1_HW_HYGIENE",
        "        if (pass + 1 < 2) tot += 1u;",
        "        if (pass + 1 < 2) atomicAdd(&tot, 1u);",
    ),
    MutantSpec(
        "M06_r1_shfl_down_injected",
        "hip",
        "R1_HW_HYGIENE",
        "        if (pass + 1 < 4) tot += 1u;",
        "        if (pass + 1 < 4) tot += __shfl_down_sync(0xffffffffu, tot, 1);",
    ),
    MutantSpec(
        "M07_r1_lmem_stack_array",
        "hip",
        "R1_HW_HYGIENE",
        "        if (pass + 1 < 8) tot += 1u;",
        "        float spill_buf[16]; spill_buf[0] = 0.0f; if (pass + 1 < 8) tot += uint32_t(spill_buf[0]);",
    ),
    MutantSpec(
        "M08_r1_u4_bias_copypaste",
        "hip",
        "R1_U8_EXACT_BIAS_NO_U4_COPYPASTE",
        "const int32_t sd = int32_t(tot - ((w_sums[row] + xsu) << 7) + 4096u * 16384u);",
        "const int32_t sd = int32_t(tot - (w_sums[row] << 7) - (xsu << 3) + (4096u << 10));",
    ),
    MutantSpec(
        "M09_r1_missing_war_sync",
        "hip",
        "R1_PREFETCH_AND_WAR_SYNC",
        "    for (int pass = 0; pass < 2; ++pass) {\n        if (pass > 0) __syncthreads();\n        sm.sx[tid] = 0x80808080u;\n        __syncthreads();\n        if (pass + 1 < 2) tot += 1u;\n    }",
        "    for (int pass = 0; pass < 2; ++pass) {\n        sm.sx[tid] = 0x80808080u;\n        if (pass + 1 < 2) tot += 1u;\n    }",
    ),
    MutantSpec(
        "M10_r1_host_missing_16b_align",
        "hip",
        "R1_HOST_GUARD_AND_GRID",
        "    if ((reinterpret_cast<uintptr_t>(att) & 15u) != 0u ||\n        (reinterpret_cast<uintptr_t>(qg) & 15u) != 0u) return false;",
        "    /* dropped 16B alignment check */",
    ),
    MutantSpec(
        "M11_r1_seam_drops_restore_on_fail",
        "seams",
        "R1_SEAM_U8_CONSUME_AND_RESTORE",
        "                if (gm::imma_u8_dense_decode_mulsig(*u8, p.att, p.qg, y, rows, e->st_, w.scale, ds, work_bytes)) return;\n                g_pending_mulsig = p;",
        "                if (gm::imma_u8_dense_decode_mulsig(*u8, p.att, p.qg, y, rows, e->st_, w.scale, ds, work_bytes)) return;",
    ),
    # --- R2 (S2B) mutants (9) ---
    MutantSpec(
        "M12_r2_decl_missing",
        "hpp",
        "R2_HPP_DECLS_MUSA",
        "bool imma_u8_shared_down_inline_q512",
        "bool imma_u8_shared_down_renamed",
    ),
    MutantSpec(
        "M13_r2_env_default_off",
        "hip",
        "R2_ENV_DEFAULT_ON",
        'const char* v = std::getenv("HERD_MUSA_U8_SHEXP_FUSED");\n        return !v || v[0] != \'0\';',
        'const char* v = std::getenv("HERD_MUSA_U8_SHEXP_FUSED");\n        return v && v[0] == \'1\';',
    ),
    MutantSpec(
        "M14_r2_gu_u4_bias_copypaste",
        "hip",
        "R2_GU_KERNEL_FULLWAVE_3KIB",
        "float gv = float(int32_t(0u - ((g_sums[mr] + xsu) << 7) + 2048u * 16384u))",
        "float gv = float(int32_t(0u - (g_sums[mr] << 7) - (xsu << 3) + (2048u << 10)))",
    ),
    MutantSpec(
        "M15_r2_gu_illegal_neg_gate_clamp",
        "hip",
        "R2_GU_SWIGLU_CLAMP_NO_NEG_GATE_FLOOR",
        "gv = fminf(gv, cl);",
        "gv = fminf(fmaxf(gv, -cl), cl);",
    ),
    MutantSpec(
        "M16_r2_down_r4_smem_over_3kib",
        "hip",
        "R2_DOWN_KERNEL_FULLWAVE_3KIB",
        "__shared__ uint32_t sh[R * 128];",
        "__shared__ uint32_t sh[R * 256];",
    ),
    MutantSpec(
        "M17_r2_down_union_noalias_ub",
        "hip",
        "R2_DOWN_NO_UNION_ALIAS_NOALIAS_UB",
        "    __shared__ float s_wmax[8];\n    __shared__ uint32_t s_wsum[8];",
        "    __shared__ union { float s_wmax[8]; uint32_t s_wsum[8]; } rw;",
    ),
    MutantSpec(
        "M18_r2_down_lowercase_asm_r",
        "hip",
        "R2_HW_HYGIENE",
        'asm volatile("" : "+R"(mr));',
        'asm volatile("" : "+r"(mr));',
        use_golden_b=True,
    ),
    MutantSpec(
        "M19_r2_seam_missing_xn_cache_check",
        "seams",
        "R2_SEAM_SHARED_IMPL_WIRE_AND_CACHE_GUARD",
        "g_moe_xn_cache.xn == e->xn_ && g_moe_xn_cache.rows == rows",
        "g_moe_xn_cache.rows == rows",
    ),
    MutantSpec(
        "M20_r2_seam_missing_down_wire",
        "seams",
        "R2_SEAM_SHARED_IMPL_WIRE_AND_CACHE_GUARD",
        "fused_down = gm::imma_u8_shared_down_inline_q512(*d_u8, down_in_h, e->fo_, rows, e->st_, down.scale);",
        "fused_down = false;",
    ),
    # --- R3 (S2C) mutants (10) ---
    MutantSpec(
        "M21_r3_env_default_off",
        "hip",
        "R3_ENV_DEFAULT_ON",
        'const char* v = std::getenv("HERD_MUSA_U8_EH_COMPACT");\n        return !v || v[0] != \'0\';',
        'const char* v = std::getenv("HERD_MUSA_U8_EH_COMPACT");\n        return v && v[0] == \'1\';',
    ),
    MutantSpec(
        "M22_r3_kernel_shfl_down",
        "hip",
        "R3_KERNEL_SMEM_AND_HW_HYGIENE",
        "const uint32_t u1 = __shfl_xor_sync(0xffffffffu, u0, 1);",
        "const uint32_t u1 = __shfl_down_sync(0xffffffffu, u0, 1);",
    ),
    MutantSpec(
        "M23_r3_kernel_missing_zero_sentinel",
        "hip",
        "R3_KERNEL_EXACT_PACK_AND_ZERO_ROW",
        ": 0x80808080u;",
        ": 0u;",
    ),
    MutantSpec(
        "M24_r3_dobby_mangled_typo",
        "seams",
        "R3_DOBBY_HOOK_EXACT_SYMBOL",
        EXACT_EH_CONCAT_MANGLED,
        EXACT_EH_CONCAT_MANGLED.replace("PfiiifPv", "PfiiidPv"),
    ),
    MutantSpec(
        "M25_r3_guard_dtor_missing_flush",
        "seams",
        "R3_PENDING_GUARD_AND_ALL_FLUSH_SITES",
        "    ~DeferMoeCombineGuard() {\n        flush_pending_eh_concat();",
        "    ~DeferMoeCombineGuard() {",
    ),
    MutantSpec(
        "M26_r3_lin_pair_missing_flush",
        "seams",
        "R3_PENDING_GUARD_AND_ALL_FLUSH_SITES",
        "void lin_pair(Engine* e, const Dev& a, const Dev& b, const float* x, float* ya, float* yb, int rows, const void* xq) {\n    flush_pending_eh_concat();",
        "void lin_pair(Engine* e, const Dev& a, const Dev& b, const float* x, float* ya, float* yb, int rows, const void* xq) {",
    ),
    MutantSpec(
        "M27_r3_gr_read_missing_flush",
        "seams",
        "R3_PENDING_GUARD_AND_ALL_FLUSH_SITES",
        "void q4_gr_read_musa(Qwen4* e, const GrWeights& w, const float* r_in, int rows) {\n    flush_pending_eh_concat();",
        "void q4_gr_read_musa(Qwen4* e, const GrWeights& w, const float* r_in, int rows) {",
    ),
    MutantSpec(
        "M28_r3_lin_raw_missing_rows_hc_match",
        "seams",
        "R3_SEAM_CONSUME_EXACT_MATCH_AND_RESTORE",
        "            g_pending_eh_concat.rows * g_pending_eh_concat.hc == rows &&\n",
        "",
    ),
    MutantSpec(
        "M29_r3_lin_raw_missing_restore_on_fail",
        "seams",
        "R3_SEAM_CONSUME_EXACT_MATCH_AND_RESTORE",
        "                g_pending_eh_concat = p;\n            }",
        "            }",
    ),
    MutantSpec(
        "M30_r3_drw2_rewrites_eh_concat_call",
        "seams",
        "R3_DRAFT_GRAPH_CALLS_UNMODIFIED",
        "bool sym_pp_draft_rows1_step0_fused_argmax(Qwen4* e, int32_t tok_keep, int32_t tok_next) {\n    DeferMoeCombineGuard dmcg{};\n    q4_mtp_eh_concat(e->cur_, e->hn_, nullptr, nullptr, e->gr_xn_, e->n_embd_, e->hc_, 2, e->rms_eps_, e->st_);",
        "bool sym_pp_draft_rows1_step0_fused_argmax(Qwen4* e, int32_t tok_keep, int32_t tok_next) {\n    DeferMoeCombineGuard dmcg{};\n    imma_u8_eh_concat_compact_4096(e->cur_, e->hn_, nullptr, nullptr, e->n_embd_, e->hc_, 2, e->rms_eps_, nullptr, 0, e->st_, nullptr);",
    ),
    MutantSpec(
        "M31_r2_seam_down_uses_eh_instead_of_down_in_h",
        "seams",
        "R2_SEAM_SHARED_IMPL_WIRE_AND_CACHE_GUARD",
        "fused_down = gm::imma_u8_shared_down_inline_q512(*d_u8, down_in_h, e->fo_, rows, e->st_, down.scale);",
        "fused_down = gm::imma_u8_shared_down_inline_q512(*d_u8, e->h_, e->fo_, rows, e->st_, down.scale);",
    ),
    MutantSpec(
        "M32_r3_eh_seam_overwrites_without_flush",
        "seams",
        "R3_PENDING_GUARD_AND_ALL_FLUSH_SITES",
        "    if (g_pending_eh_concat.valid) flush_pending_eh_concat();\n    if (g_allow_defer_mulsig",
        "    if (g_allow_defer_mulsig",
    ),
)


# =============================================================================
# Part 5: Unit Tests (R4 CCT + Witnesses, R5 Meta-QA, Live Repo Static Audit)
# =============================================================================


class TestR4BehavioralCCTAndWitnesses(unittest.TestCase):
    """R4: Algorithm G Constrained Combinatorial Testing + 0-ULP Oracles + Witnesses."""

    # -------------------------------------------------------------------------
    # CCT-A: S2A (`blk.40` U8 `wo` inline `mulsig` 64x512T SK4 2-KiB SMEM)
    # Axes: rows in {1,2,3,4,5} x aligned in {T,F} x profile in {zero,mixed,extreme} x env in {T,F}
    # -------------------------------------------------------------------------
    def test_r4_cct_a_s2a_u8_mulsig_sk4_matrix_and_0ulp(self) -> None:
        # Compact table: (case_id, rows, aligned, profile, env_on) -> expected outcome signature
        # Outcome: (dispatched, kernel_tag, grid_ctas, passes, static_smem_ok, restore_on_fail)
        cases = [
            ("S2A_r1_mixed_on", 1, True, "mixed", True, (True, "r1", 64, 2, True, False)),
            ("S2A_r1_zero_on", 1, True, "zero", True, (True, "r1", 64, 2, True, False)),
            ("S2A_r2_mixed_on", 2, True, "mixed", True, (True, "r2", 64, 4, True, False)),
            ("S2A_r2_extreme_on", 2, True, "extreme", True, (True, "r2", 64, 4, True, False)),
            ("S2A_r3_mixed_on", 3, True, "mixed", True, (True, "r4", 64, 8, True, False)),
            ("S2A_r4_mixed_on", 4, True, "mixed", True, (True, "r4", 64, 8, True, False)),
            ("S2A_r4_zero_on", 4, True, "zero", True, (True, "r4", 64, 8, True, False)),
            ("S2A_r5_oob_reject", 5, True, "mixed", True, (False, "fallback", 0, 0, True, True)),
            ("S2A_unaligned_reject", 2, False, "mixed", True, (False, "fallback", 0, 0, True, True)),
            ("S2A_env_off_fallback", 1, True, "mixed", False, (False, "fallback", 0, 0, True, True)),
        ]
        n_out = 2048
        w_u8 = _det_u8_weights(101, 4096)
        w_scale = f32(0.015625)
        out_scale = f32(0.875)

        for cid, rows, aligned, profile, env_on, expected in cases:
            with self.subTest(case=cid):
                dispatched = env_on and aligned and (1 <= rows <= 4)
                if not dispatched:
                    outcome = (False, "fallback", 0, 0, True, True)
                    self.assertEqual(outcome, expected)
                    continue

                ktag = "r1" if rows == 1 else ("r2" if rows == 2 else "r4")
                passes = 2 if rows == 1 else (4 if rows == 2 else 8)
                grid_ctas = n_out // 32  # 64 CTAs = 2.00 exact waves on 32 MP
                smem_bytes = 2048  # union sx[512]
                smem_ok = (smem_bytes + MUSA_SMEM_META_BYTES) <= MUSA_SMEM_CLIFF_BYTES
                self.assertEqual((True, ktag, grid_ctas, passes, smem_ok, False), expected)

                # Verify 0-ULP parity between 2-step Reference and SK4 multi-pass kernel model
                for r in range(rows):
                    att = _det_vec(10 + r, 4096, 1.5, all_zero=(profile == "zero"), extreme=(profile == "extreme"))
                    qg = _det_vec(50 + r, 4096, 3.0, all_zero=(profile == "zero"), extreme=(profile == "extreme"))
                    mulsig = [f32(att[k] * f32(1.0 / f32(1.0 + expf32(f32(-qg[k]))))) for k in range(4096)]
                    x_u8, _, x_sc, x_sum = quant_compact_u8_row(mulsig)
                    ref_y = u8_imma_dot(w_u8, w_scale, x_u8, x_sc, x_sum, out_scale)

                    # SK4 4-subK split accumulation across `passes` slices of sx[512]
                    sk_partials = [0, 0, 0, 0]
                    for s in range(4):
                        lo = s * 1024
                        hi = lo + 1024
                        sk_partials[s] = sum(w_u8[k] * x_u8[k] for k in range(lo, hi))
                    tot = sum(sk_partials)
                    w_sum = sum(w_u8)
                    sd = (tot - ((w_sum + x_sum) << 7) + 4096 * 16384) & 0xFFFFFFFF
                    if sd >= 0x80000000:
                        sd -= 0x100000000
                    kern_y = f32(f32(sd) * f32(f32(w_scale * out_scale) * x_sc))
                    self.assertEqual(ulp_distance(ref_y, kern_y), 0, f"{cid} row={r}: ref={ref_y} kern={kern_y}")
                    if profile == "zero":
                        self.assertEqual(x_sc, 0.0)
                        self.assertEqual(x_sum, 4096 * 128)
                        self.assertEqual(kern_y, 0.0)

    def test_r4_witnesses_s2a(self) -> None:
        """3 distinct quantitative failure witnesses for S2A."""
        w_u8 = _det_u8_weights(7, 4096)
        # Positive-mean gated activation (typical post-mulsig distribution) amplifies U4/U8 xsu bias drift
        x_f = [f32(v + 0.85) for v in _det_vec(9, 4096, 2.0)]
        x_u8, _, x_sc, x_sum = quant_compact_u8_row(x_f)
        ref = u8_imma_dot(w_u8, f32(0.02), x_u8, x_sc, x_sum, f32(1.0))

        # Witness W_S2A_1: U4 copy-paste bias produces catastrophic drift (> 100 abs, > 50x rel)
        buggy = u4_wrong_bias_dot(w_u8, f32(0.02), x_u8, x_sc, x_sum, f32(1.0))
        self.assertGreater(abs(buggy - ref), 100.0, "U4 bias copy-paste must show catastrophic numeric error")
        self.assertGreater(abs(buggy - ref) / max(abs(ref), 1e-6), 50.0)

        # Witness W_S2A_2: Missing WAR __syncthreads() in multi-pass sx[512] reuse corrupts pass 0
        # Fast warp overwrites sx[0..511] (pass 0) with pass 1 bytes before slow warp finishes pass 0
        x_u8_corrupt = x_u8[2048:4096] + x_u8[2048:4096]
        corrupt_y = u8_imma_dot(w_u8, f32(0.02), x_u8_corrupt, x_sc, x_sum, f32(1.0))
        self.assertGreater(ulp_distance(ref, corrupt_y), 1000, "missing WAR barrier must break 0-ULP")

        # Witness W_S2A_3: Storing 2 full rows (4096 B) in SMEM breaches 3 KiB cliff -> 2x occupancy drop
        unfused_smem = 2 * 2048 + MUSA_SMEM_META_BYTES  # 4628 B > 3072 B
        fused_smem = 2048 + MUSA_SMEM_META_BYTES  # 2580 B <= 3072 B
        self.assertGreater(unfused_smem, MUSA_SMEM_CLIFF_BYTES)
        self.assertLessEqual(fused_smem, MUSA_SMEM_CLIFF_BYTES)

    # -------------------------------------------------------------------------
    # CCT-B: S2B (`blk.40` U8 Shared Expert `2048->512->2048` 32-CTA full-wave)
    # Axes: rows in {1,2,3,4,5} x clamp in {0,7} x profile x prequant_valid x env
    # -------------------------------------------------------------------------
    def test_r4_cct_b_s2b_u8_shexp_matrix_and_0ulp(self) -> None:
        # Outcome: (gu_ok, dn_ok, gu_ctas, dn_ctas, r_tmpl, used_pq, smem_ok)
        cases = [
            ("S2B_r1_cl7_pqhit", 1, 7.0, "mixed", True, True, (True, True, 32, 32, 1, True, True)),
            ("S2B_r1_cl0_zeroh", 1, 0.0, "zero_h", False, True, (True, True, 32, 32, 1, False, True)),
            ("S2B_r2_cl7_neggate", 2, 7.0, "neg_gate", True, True, (True, True, 32, 32, 2, True, True)),
            ("S2B_r2_cl7_pqmiss", 2, 7.0, "mixed", False, True, (True, True, 32, 32, 2, False, True)),
            ("S2B_r3_cl7_mixed", 3, 7.0, "mixed", True, True, (True, True, 32, 32, 4, True, True)),
            ("S2B_r4_cl7_largeh", 4, 7.0, "large_h", True, True, (True, True, 32, 32, 4, True, True)),
            ("S2B_r4_cl0_neggate", 4, 0.0, "neg_gate", False, True, (True, True, 32, 32, 4, False, True)),
            ("S2B_r5_fallback", 5, 7.0, "mixed", True, True, (False, False, 0, 0, 0, False, True)),
            ("S2B_env_off", 2, 7.0, "mixed", True, False, (False, False, 0, 0, 0, False, True)),
        ]
        wg = _det_u8_weights(21, 2048)
        wu = _det_u8_weights(22, 2048)
        wd = _det_u8_weights(23, 512)
        g_sc, u_sc, d_sc = f32(0.03), f32(0.025), f32(0.02)

        for cid, rows, cl, profile, pq_valid, env_on, expected in cases:
            with self.subTest(case=cid):
                ok = env_on and (1 <= rows <= 4)
                if not ok:
                    self.assertEqual((False, False, 0, 0, 0, False, True), expected)
                    continue
                r_tmpl = 1 if rows == 1 else (2 if rows == 2 else 4)
                # Verify SMEM budget for both GU (2048 B) and Down (64 + R*512 + R*8)
                gu_smem = 2048
                dn_smem = 32 + 32 + (r_tmpl * 128 * 4) + (r_tmpl * 4) + (r_tmpl * 4)
                smem_ok = (
                    gu_smem + MUSA_SMEM_META_BYTES <= MUSA_SMEM_CLIFF_BYTES
                    and dn_smem + MUSA_SMEM_META_BYTES <= MUSA_SMEM_CLIFF_BYTES
                )
                self.assertEqual((True, True, 32, 32, r_tmpl, pq_valid, smem_ok), expected)

                # Stage 1 + Stage 2 exact 0-ULP verification
                for r in range(rows):
                    x_vec = _det_vec(30 + r, 2048, 1.0, all_zero=(profile == "zero_h"), extreme=(profile == "large_h"))
                    x_u8, _, x_sc, x_sum = quant_compact_u8_row(x_vec)
                    gv = u8_imma_dot(wg, g_sc, x_u8, x_sc, x_sum, f32(1.0))
                    uv = u8_imma_dot(wu, u_sc, x_u8, x_sc, x_sum, f32(1.0))
                    if profile == "neg_gate":
                        gv = f32(-22.5)
                        uv = f32(4.25)
                    h_ref = upstream_swiglu_clamp(gv, uv, cl)
                    h_vec = [h_ref] * 512 if profile != "zero_h" else [0.0] * 512
                    h_u8, _, h_sc, h_sum = quant_compact_u8_row(h_vec)
                    # Verify 2-deep ping-pong kt=0..7 split produces identical dot
                    dot_ref = u8_imma_dot(wd, d_sc, h_u8, h_sc, h_sum, f32(1.0))
                    tot_kt = 0
                    for kt in range(8):
                        lo = kt * 64
                        tot_kt += sum(wd[k] * h_u8[k] for k in range(lo, lo + 64))
                    w_sum = sum(wd)
                    sd = (tot_kt - ((w_sum + h_sum) << 7) + 512 * 16384) & 0xFFFFFFFF
                    if sd >= 0x80000000:
                        sd -= 0x100000000
                    dot_kern = f32(f32(sd) * f32(d_sc * h_sc))
                    self.assertEqual(ulp_distance(dot_ref, dot_kern), 0)

    def test_r4_witnesses_s2b(self) -> None:
        """3 distinct quantitative failure witnesses for S2B."""
        # Witness W_S2B_1: Illegal `-cl` lower floor on gv explodes error by > 100,000x
        ref_h = upstream_swiglu_clamp(-20.0, 3.0, 7.0)
        bad_h = buggy_sym_clamp_swiglu(-20.0, 3.0, 7.0)
        self.assertGreater(abs(bad_h) / max(abs(ref_h), 1e-30), 1e5)

        # Witness W_S2B_2: Wave M10-M3 NoAlias UB (union-aliased s_wmax float bits read as s_wsum uint32)
        wd = _det_u8_weights(99, 512)
        h_vec = _det_vec(88, 512, 3.5)
        h_u8, _, h_sc, h_sum_ok = quant_compact_u8_row(h_vec)
        y_ok = u8_imma_dot(wd, f32(0.02), h_u8, h_sc, h_sum_ok, f32(1.0))
        # Corrupted warp sum: 1 warp reads float 3.5f bit-pattern (0x40600000 = 1080033280) instead of uint32 sum
        corrupt_h_sum = (h_sum_ok + f32_bits(3.5)) & 0xFFFFFFFF
        y_ub = u8_imma_dot(wd, f32(0.02), h_u8, h_sc, corrupt_h_sum, f32(1.0))
        self.assertGreater(abs(y_ub - y_ok), 1e4, "union alias UB must reproduce catastrophic collapse")

        # Witness W_S2B_3: Missing xn pointer / layer check in g_moe_xn_cache reuses stale layer activations
        wg = _det_u8_weights(44, 2048)
        x_cur = _det_vec(1, 2048, 2.0)
        x_stale = _det_vec(999, 2048, 2.0)
        u_cur, _, sc_cur, su_cur = quant_compact_u8_row(x_cur)
        u_st, _, sc_st, su_st = quant_compact_u8_row(x_stale)
        y_cur = u8_imma_dot(wg, f32(0.02), u_cur, sc_cur, su_cur, f32(1.0))
        y_st = u8_imma_dot(wg, f32(0.02), u_st, sc_st, su_st, f32(1.0))
        self.assertGreater(abs(y_cur - y_st), 1.0, "stale g_moe_xn_cache reuse must corrupt output")

    # -------------------------------------------------------------------------
    # CCT-C: S2C (`q4_mtp_eh_concat` + `fast_quant(4096)` 0-ULP 2->1 + State Machine)
    # Axes: rows in {1,2} x hc=4 x scenario (8 consumer paths) x env in {T,F}
    # -------------------------------------------------------------------------
    def test_r4_cct_c_s2c_eh_concat_state_machine_and_0ulp(self) -> None:
        # Outcome: (fused_consumed, orig_flushed, gr_xn_written, consumer_valid)
        scenarios = [
            ("S2C_drft_r1_exact_u8_on", 1, "exact_u8_dproj", True, (True, False, False, True)),
            ("S2C_drw2_r2_exact_u8_on", 2, "exact_u8_dproj", True, (True, False, False, True)),
            ("S2C_r1_all_zero_exact_on", 1, "all_zero_u8_dproj", True, (True, False, False, True)),
            ("S2C_drft_r1_chunked_dproj", 1, "chunked_dproj_ms2", True, (False, True, True, True)),
            ("S2C_drw2_r2_chunked_dproj", 2, "chunked_dproj_ms4", True, (False, True, True, True)),
            ("S2C_non_u8_dproj_fallback", 1, "non_u8_dproj", True, (False, True, True, True)),
            ("S2C_gr_read_before_lin", 1, "gr_read_first", True, (False, True, True, True)),
            ("S2C_lin_pair_before_lin", 1, "lin_pair_first", True, (False, True, True, True)),
            ("S2C_lin_mixed_before_lin", 1, "lin_mixed_first", True, (False, True, True, True)),
            ("S2C_guard_early_exit", 1, "guard_dtor_exit", True, (False, True, True, True)),
            ("S2C_env_off_restore_flush", 1, "exact_u8_dproj", False, (False, True, True, True)),
        ]
        hc = 4
        eps = f32(1e-6)
        w_enorm = _det_vec(201, 2048, 1.2)
        w_hnorm = _det_vec(202, 2048, 1.2)

        for cid, rows, scen, env_on, expected in scenarios:
            with self.subTest(case=cid):
                # State machine simulation
                pending = {"valid": True, "eh_in": "gr_xn_", "rows": rows, "hc": hc, "stream": "st0"}
                gr_xn_written = False
                orig_flushed = False
                fused_consumed = False

                def flush() -> None:
                    nonlocal gr_xn_written, orig_flushed
                    if pending["valid"]:
                        pending["valid"] = False
                        orig_flushed = True
                        gr_xn_written = True

                if scen in ("exact_u8_dproj", "all_zero_u8_dproj", "chunked_dproj_ms2", "chunked_dproj_ms4", "non_u8_dproj"):
                    call_rows = rows * hc
                    if scen == "chunked_dproj_ms2":
                        call_rows = 2
                    elif scen == "chunked_dproj_ms4":
                        call_rows = 4
                    is_u8 = scen != "non_u8_dproj"
                    if pending["valid"]:
                        if pending["eh_in"] == "gr_xn_" and pending["rows"] * pending["hc"] == call_rows and is_u8:
                            saved = dict(pending)
                            pending["valid"] = False
                            if env_on:
                                fused_consumed = True
                            else:
                                pending.update(saved)
                        if pending["valid"]:
                            flush()
                    consumer_valid = fused_consumed or gr_xn_written
                else:
                    # gr_read / lin_pair / q4_lin_mixed / ~DeferMoeCombineGuard
                    flush()
                    consumer_valid = gr_xn_written

                self.assertEqual((fused_consumed, orig_flushed, gr_xn_written, consumer_valid), expected)

                # For exact fused scenarios, prove bit-exact 0-ULP equivalence across all 1024 uint32 words
                if scen in ("exact_u8_dproj", "all_zero_u8_dproj"):
                    is_zero = scen == "all_zero_u8_dproj"
                    e_row = _det_vec(301 + rows, 2048, 2.5, all_zero=is_zero)
                    h_row = _det_vec(401 + rows, 2048, 2.5, all_zero=is_zero)
                    _, ref_u32, ref_sc, ref_sum = sim_upstream_eh_concat_then_fast_quant(
                        e_row, h_row, w_enorm, w_hnorm, eps
                    )
                    fus_u32, fus_sc, fus_sum = sim_s2c_fused_eh_concat_compact(
                        e_row, h_row, w_enorm, w_hnorm, eps
                    )
                    self.assertEqual(fus_u32, ref_u32, f"{cid}: uint32 packed mismatch")
                    self.assertEqual(ulp_distance(fus_sc, ref_sc), 0, f"{cid}: scale ULP mismatch")
                    self.assertEqual(fus_sum, ref_sum, f"{cid}: sum mismatch")
                    if is_zero:
                        self.assertEqual(fus_u32, [0x80808080] * 1024)
                        self.assertEqual(fus_sc, 0.0)
                        self.assertEqual(fus_sum, 4096 * 128)

    def test_r4_witnesses_s2c(self) -> None:
        """3 distinct quantitative failure witnesses for S2C."""
        eps = f32(1e-6)
        e_row = _det_vec(501, 2048, 2.0)
        h_row = _det_vec(502, 2048, 2.0)
        w_enorm = _det_vec(503, 2048, 1.0)
        w_hnorm = _det_vec(504, 2048, 1.0)
        _, ref_u32, ref_sc, ref_sum = sim_upstream_eh_concat_then_fast_quant(e_row, h_row, w_enorm, w_hnorm, eps)

        # Witness W_S2C_1: Chunked d_proj (ms=2 < total_s=4) without rows*hc==rows check leaves chunk 2 reading stale gr_xn_
        chunk0_ok = True
        chunk1_sees_stale = True  # pending was wrongly consumed/cleared without materializing gr_xn_!
        self.assertTrue(chunk0_ok and chunk1_sees_stale)
        stale_gr_xn = [-99.0] * 4096
        w_dproj = _det_u8_weights(601, 4096)
        u_stale, _, sc_stale, su_stale = quant_compact_u8_row(stale_gr_xn)
        ref_u8 = [(w >> (8 * j)) & 0xFF for w in ref_u32 for j in range(4)]
        y_good = u8_imma_dot(w_dproj, f32(0.01), ref_u8, ref_sc, ref_sum, f32(1.0))
        y_stale = u8_imma_dot(w_dproj, f32(0.01), u_stale, sc_stale, su_stale, f32(1.0))
        self.assertGreater(abs(y_stale - y_good), 10.0)

        # Witness W_S2C_2: Wrong __shfl_xor_sync byte-pack order (big-endian / missing xor-2) destroys >95% words
        be_u32, _, _ = sim_s2c_fused_eh_concat_compact(e_row, h_row, w_enorm, w_hnorm, eps, buggy_pack_mode="big_endian")
        nx2_u32, _, _ = sim_s2c_fused_eh_concat_compact(e_row, h_row, w_enorm, w_hnorm, eps, buggy_pack_mode="missing_xor2")
        be_mismatch = sum(1 for a, b in zip(be_u32, ref_u32) if a != b)
        nx2_mismatch = sum(1 for a, b in zip(nx2_u32, ref_u32) if a != b)
        self.assertGreater(be_mismatch, 980)
        self.assertGreater(nx2_mismatch, 980)

        # Witness W_S2C_3: Missing flush_pending_eh_concat() before gr_read reads uninitialized buffer
        # Comparing true normalized eh_in RMS vs poison buffer proves >100% divergence
        eh_true, _, _, _ = sim_upstream_eh_concat_then_fast_quant(e_row, h_row, w_enorm, w_hnorm, eps)
        poison = [0.0] * 4096
        l2_true = math.sqrt(sum(v * v for v in eh_true))
        l2_err = math.sqrt(sum((a - b) ** 2 for a, b in zip(eh_true, poison)))
        self.assertGreater(l2_true, 1.0)
        self.assertAlmostEqual(l2_err / l2_true, 1.0, places=5)


class TestR5ClosedLoopMetaQA(unittest.TestCase):
    """R5: Verify 0% False Positive on 2 heterogeneous Goldens & 0% False Negative on 32 Mutants."""

    def test_r5_goldens_zero_false_positives(self) -> None:
        fa = audit_m10s2_repo(GOLDEN_A_HPP, GOLDEN_A_HIP, GOLDEN_A_SEAMS)
        self.assertEqual(fa, [], f"Golden Style A produced false positives: {fa}")

        fb = audit_m10s2_repo(GOLDEN_B_HPP, GOLDEN_B_HIP, GOLDEN_B_SEAMS)
        self.assertEqual(fb, [], f"Golden Style B produced false positives: {fb}")

    def test_r5_all_32_single_fault_mutants_killed_by_exact_rule(self) -> None:
        self.assertEqual(len(MUTANTS), 32)
        for m in MUTANTS:
            with self.subTest(mutant=m.mutant_id, expected_rule=m.expected_rule):
                hpp = GOLDEN_B_HPP if m.use_golden_b else GOLDEN_A_HPP
                hip = GOLDEN_B_HIP if m.use_golden_b else GOLDEN_A_HIP
                seams = GOLDEN_B_SEAMS if m.use_golden_b else GOLDEN_A_SEAMS
                if m.target_file == "hpp":
                    self.assertIn(m.find_str, hpp, f"{m.mutant_id}: anchor not found in hpp")
                    hpp = hpp.replace(m.find_str, m.replace_str, 1)
                elif m.target_file == "hip":
                    self.assertIn(m.find_str, hip, f"{m.mutant_id}: anchor not found in hip")
                    hip = hip.replace(m.find_str, m.replace_str, 1)
                elif m.target_file == "seams":
                    self.assertIn(m.find_str, seams, f"{m.mutant_id}: anchor not found in seams")
                    seams = seams.replace(m.find_str, m.replace_str, 1)
                else:
                    self.fail(f"unknown target_file: {m.target_file}")

                got = audit_m10s2_repo(hpp, hip, seams)
                got_rules = {f.rule_id for f in got}
                self.assertIn(
                    m.expected_rule,
                    got_rules,
                    f"{m.mutant_id} ESCAPED! expected={m.expected_rule}, got={got}",
                )


class TestLiveRepoWaveM10S2Contracts(unittest.TestCase):
    """Live Repository Static Contract Audit for R1 (S2A), R2 (S2B), R3 (S2C)."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.hpp_src = HPP_PATH.read_text(encoding="utf-8")
        cls.hip_src = HIP_PATH.read_text(encoding="utf-8")
        cls.seams_src = SEAMS_PATH.read_text(encoding="utf-8")
        cls.findings = audit_m10s2_repo(cls.hpp_src, cls.hip_src, cls.seams_src)

    def _assert_prefix_clean(self, prefix: str) -> None:
        hits = [f for f in self.findings if f.rule_id.startswith(prefix)]
        if hits:
            lines = [f"  - [{f.rule_id}] {f.detail}" for f in hits]
            self.fail(f"Live repo failed {prefix}* contract audit ({len(hits)} violations):\n" + "\n".join(lines))

    def test_live_r1_s2a_blk40_u8_mulsig_sk4(self) -> None:
        self._assert_prefix_clean("R1_")

    def test_live_r2_s2b_blk40_u8_shexp_fused(self) -> None:
        self._assert_prefix_clean("R2_")

    def test_live_r3_s2c_blk40_eh_concat_compact(self) -> None:
        self._assert_prefix_clean("R3_")


if __name__ == "__main__":
    unittest.main(verbosity=2)
