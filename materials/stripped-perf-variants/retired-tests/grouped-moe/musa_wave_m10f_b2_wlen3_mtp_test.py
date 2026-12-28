#!/usr/bin/env python3
"""Wave M10-F Adversarial TDD RED & Constrained Combinatorial Test (CCT) Suite.

Targets B=2 Ring Tik-Tok 2-Step Speculative MTP (wlen in {2, 3}, adaptive per-slot EMA
with hysteresis, 0-VRAM dual-point recurrent snapshots in `features/grouped-moe/src/seams.cpp`).

Ordered Requirement Set (N = 6):
  R01_PRELOAD_AND_WINDOW_STAGE0_T3
  R02_ZERO_VRAM_DUAL_SNAP_MAPPING_AND_GUARDS
  R03_DUAL_POINT_ROLLBACK_AND_TRUNCATE_OFFSET
  R04_EMIT_MTP_SLOT_WLEN3_AND_PENDING_EMIT_CAP3
  R05_TWO_STEP_DRAFT_PICK_ISOLATION_AND_AHEAD_INVARIANT
  R06_META_QA_AND_LIVE_AUDIT

Pure Python stdlib (`unittest`), zero external dependencies.
"""

from __future__ import annotations

import os
import re
import unittest
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

if __package__:
    from .musa_wave_m1b_o13_bgen_mtp_ring_test import expand_native_waits
else:
    from musa_wave_m1b_o13_bgen_mtp_ring_test import expand_native_waits


REPO_ROOT = Path(__file__).resolve().parents[3]
SEAMS_PATH = REPO_ROOT / "features" / "grouped-moe" / "src" / "seams.cpp"

ORDERED_REQUIREMENTS: Tuple[str, ...] = (
    "R01_PRELOAD_AND_WINDOW_STAGE0_T3",
    "R02_ZERO_VRAM_DUAL_SNAP_MAPPING_AND_GUARDS",
    "R03_DUAL_POINT_ROLLBACK_AND_TRUNCATE_OFFSET",
    "R04_EMIT_MTP_SLOT_WLEN3_AND_PENDING_EMIT_CAP3",
    "R05_TWO_STEP_DRAFT_PICK_ISOLATION_AND_AHEAD_INVARIANT",
    "R06_META_QA_AND_LIVE_AUDIT",
)


# ============================================================================
# 1. C++ Lexical Stripper & Balanced-Brace Structural Extractors (stdlib-only)
# ============================================================================

def strip_cpp_comments(src: str) -> str:
    """Remove // and /* ... */ comments while preserving string literals and line count."""
    out: List[str] = []
    i, n = 0, len(src)
    in_str = False
    in_chr = False
    while i < n:
        c = src[i]
        nxt = src[i + 1] if i + 1 < n else ""
        if in_str:
            out.append(c)
            if c == "\\" and i + 1 < n:
                out.append(nxt)
                i += 2
                continue
            if c == '"':
                in_str = False
            i += 1
        elif in_chr:
            out.append(c)
            if c == "\\" and i + 1 < n:
                out.append(nxt)
                i += 2
                continue
            if c == "'":
                in_chr = False
            i += 1
        elif c == '"':
            in_str = True
            out.append(c)
            i += 1
        elif c == "'":
            in_chr = True
            out.append(c)
            i += 1
        elif c == "/" and nxt == "/":
            i += 2
            while i < n and src[i] != "\n":
                i += 1
        elif c == "/" and nxt == "*":
            i += 2
            while i + 1 < n and not (src[i] == "*" and src[i + 1] == "/"):
                if src[i] == "\n":
                    out.append("\n")
                i += 1
            i += 2
        else:
            out.append(c)
            i += 1
    return "".join(out)


def strip_cpp_comments_and_strings(src: str) -> str:
    """Remove comments and blank out string/char contents (preserving quotes and newlines)."""
    no_cmt = strip_cpp_comments(src)
    out: List[str] = []
    i, n = 0, len(no_cmt)
    while i < n:
        c = no_cmt[i]
        if c in ('"', "'"):
            q = c
            out.append(q)
            i += 1
            while i < n and no_cmt[i] != q:
                if no_cmt[i] == "\\" and i + 1 < n:
                    i += 2
                    continue
                if no_cmt[i] == "\n":
                    out.append("\n")
                i += 1
            if i < n:
                out.append(q)
                i += 1
        else:
            out.append(c)
            i += 1
    return "".join(out)


def find_matching_delim(src: str, open_idx: int, open_ch: str = "{", close_ch: str = "}") -> int:
    """Return index of matching closing delimiter for `src[open_idx]`, or -1."""
    if open_idx < 0 or open_idx >= len(src) or src[open_idx] != open_ch:
        return -1
    depth = 0
    i, n = open_idx, len(src)
    while i < n:
        c = src[i]
        if c in ('"', "'"):
            q = c
            i += 1
            while i < n and src[i] != q:
                if src[i] == "\\" and i + 1 < n:
                    i += 2
                    continue
                i += 1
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


def extract_function_body(src: str, fn_name: str) -> Optional[Tuple[str, str]]:
    """Extract (param_list, body_inside_braces) for top-level function definition `fn_name`."""
    pat = re.compile(rf"(?<![\w~]){re.escape(fn_name)}\s*\(")
    for m in pat.finditer(src):
        # Reject call sites preceded by '.', '->', '::' only if member/namespace call, or '='
        prefix = src[max(0, m.start() - 40) : m.start()].rstrip()
        if prefix.endswith((".", "->", "=", "(", ",", "!", "&", "|", "return")):
            continue
        p_open = m.end() - 1
        p_close = find_matching_delim(src, p_open, "(", ")")
        if p_close < 0:
            continue
        # Scan qualifiers (const, noexcept, -> ret) up to '{' or ';'
        tail_m = re.match(r"\s*(?:const\b\s*)?(?:noexcept\b(?:\s*\([^)]*\))?\s*)?(?:->[^{;]+)?([\{;])", src[p_close + 1 :])
        if not tail_m or tail_m.group(1) != "{":
            continue
        b_open = p_close + 1 + tail_m.start(1)
        b_close = find_matching_delim(src, b_open, "{", "}")
        if b_close < 0:
            continue
        return src[p_open + 1 : p_close], src[b_open + 1 : b_close]
    return None


def extract_named_lambda_body(scope: str, var_name: str) -> Optional[Tuple[str, str]]:
    """Extract (params, body) for `auto <var_name> = [...](...) [-> ...] { ... };`."""
    pat = re.compile(rf"\bauto\s+{re.escape(var_name)}\s*=\s*\[[^\]]*\]\s*\(")
    m = pat.search(scope)
    if not m:
        return None
    p_open = m.end() - 1
    p_close = find_matching_delim(scope, p_open, "(", ")")
    if p_close < 0:
        return None
    tail_m = re.match(r"\s*(?:noexcept\b\s*)?(?:->[^{;]+)?\{", scope[p_close + 1 :])
    if not tail_m:
        return None
    b_open = p_close + 1 + tail_m.end() - 1
    b_close = find_matching_delim(scope, b_open, "{", "}")
    if b_close < 0:
        return None
    return scope[p_open + 1 : p_close], scope[b_open + 1 : b_close]


def extract_struct_body(scope: str, struct_name: str) -> Optional[str]:
    """Extract brace body of `struct <struct_name> { ... };`."""
    m = re.search(rf"\bstruct\s+{re.escape(struct_name)}\s*\{{", scope)
    if not m:
        return None
    b_open = m.end() - 1
    b_close = find_matching_delim(scope, b_open, "{", "}")
    if b_close < 0:
        return None
    return scope[b_open + 1 : b_close]


def extract_if_blocks(scope: str, cond_predicate) -> List[Tuple[str, str, int]]:
    """Return list of (cond_text, block_body, start_idx) for `if (<cond>) { ... }` matching predicate."""
    results: List[Tuple[str, str, int]] = []
    for m in re.finditer(r"\bif\s*\(", scope):
        p_open = m.end() - 1
        p_close = find_matching_delim(scope, p_open, "(", ")")
        if p_close < 0:
            continue
        cond = scope[p_open + 1 : p_close]
        if not cond_predicate(cond):
            continue
        rest = scope[p_close + 1 :]
        ws_m = re.match(r"\s*\{", rest)
        if not ws_m:
            # Single-statement if
            semi = rest.find(";")
            body = rest[: semi + 1] if semi >= 0 else rest[:120]
            results.append((cond, body, m.start()))
            continue
        b_open = p_close + 1 + ws_m.end() - 1
        b_close = find_matching_delim(scope, b_open, "{", "}")
        if b_close < 0:
            continue
        results.append((cond, scope[b_open + 1 : b_close], m.start()))
    return results


# ============================================================================
# 2. Static Semantic Contract Auditor for Wave M10-F (`R01..R05`)
# ============================================================================

def _parse_int_lit(tok: str) -> Optional[int]:
    t = tok.strip().rstrip("uUlL")
    try:
        return int(t, 0)
    except ValueError:
        return None


def _eval_simple_mul_expr(expr: str, var_name: str = "r_row") -> Optional[int]:
    """Evaluate `3u * r_row`, `r_row * 3`, `size_t(3) * r_row`, or plain integer literal."""
    e = re.sub(r"\b(?:size_t|std::size_t|unsigned|int)\s*\(\s*([^)]+)\s*\)", r"\1", expr).strip()
    if var_name:
        m = re.fullmatch(rf"(\d+[uUlL]*)\s*\*\s*{re.escape(var_name)}", e)
        if m:
            return _parse_int_lit(m.group(1))
        m = re.fullmatch(rf"{re.escape(var_name)}\s*\*\s*(\d+[uUlL]*)", e)
        if m:
            return _parse_int_lit(m.group(1))
    m_prod = re.fullmatch(r"(\d+[uUlL]*)\s*\*\s*(\d+[uUlL]*)", e)
    if m_prod:
        a, b = _parse_int_lit(m_prod.group(1)), _parse_int_lit(m_prod.group(2))
        if a is not None and b is not None:
            return a * b
    return _parse_int_lit(e)


def _split_top_level_args(args_str: str) -> List[str]:
    parts: List[str] = []
    cur: List[str] = []
    depth = 0
    for ch in args_str:
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth = max(0, depth - 1)
        elif ch == "," and depth == 0:
            parts.append("".join(cur).strip())
            cur = []
            continue
        cur.append(ch)
    if cur or parts:
        parts.append("".join(cur).strip())
    return parts


def _find_call_args(scope: str, fn_name: str) -> List[Tuple[int, List[str]]]:
    calls: List[Tuple[int, List[str]]] = []
    for m in re.finditer(rf"\b{re.escape(fn_name)}\s*\(", scope):
        p_open = m.end() - 1
        p_close = find_matching_delim(scope, p_open, "(", ")")
        if p_close < 0:
            continue
        calls.append((m.start(), _split_top_level_args(scope[p_open + 1 : p_close])))
    return calls


def _extract_enclosing_lambda_or_stmt(src: str, pos: int) -> str:
    """Extract the innermost `{ ... }` block enclosing `pos` (e.g., an env-init lambda body)."""
    depth = 0
    open_idx = -1
    for i in range(pos, -1, -1):
        ch = src[i]
        if ch == "}":
            depth += 1
        elif ch == "{":
            if depth == 0:
                open_idx = i
                break
            depth -= 1
    if open_idx >= 0:
        close_idx = find_matching_delim(src, open_idx, "{", "}")
        if close_idx > open_idx:
            return src[open_idx + 1 : close_idx]
    semi = src.find(";", pos)
    return src[max(0, pos - 120) : (semi + 1 if semi >= 0 else pos + 200)]


def _collect_pick_symbols(scope: str) -> Tuple[Dict[str, int], set]:
    """Collect local integer constants & ternary wlen3 pick-slot expressions (evaluated when wlen3=True),
    plus candidate boolean ready-flag names guarding wlen3 activation."""
    sym_when_wlen3: Dict[str, int] = {}
    ready_flags: set = set()

    # Detect boolean wlen3 readiness flags (expressions referencing `snap_places_` or `wlogits_rows_`)
    for m in re.finditer(r"\bconst\s+bool\s+(\w+)\s*=\s*([^;]+);", scope):
        vname, rhs = m.group(1), m.group(2)
        if "snap_places_" in rhs or "wlogits_rows_" in rhs or "can_take_pair" in rhs:
            ready_flags.add(vname)

    # Plain const/constexpr ints: `constexpr int kDr1Dst = 4;` / `const int dr_dst0 = 2;`
    for m in re.finditer(r"\b(?:constexpr|const)\s+(?:int|size_t|unsigned)\s+(\w+)\s*=\s*(\d+[uUlL]*)\s*;", scope):
        val = _parse_int_lit(m.group(2))
        if val is not None:
            sym_when_wlen3[m.group(1)] = val

    # Ternary slot selectors: `const int dr0_dst = b2_wlen3_ready ? 3 : 2;` or nested false-branch `? 3 : (...)`
    for m in re.finditer(
        r"\b(?:const\s+)?(?:int|size_t|unsigned)\s+(\w+)\s*=\s*(!?)\s*(\w+)\s*\?\s*([^:;]+)\s*:\s*([^;]+);",
        scope,
    ):
        vname, neg, cond_var, t_tok, f_tok = m.group(1), m.group(2), m.group(3), m.group(4).strip(), m.group(5).strip()
        if cond_var in ready_flags or re.search(r"wlen3|dual_snap", cond_var, re.I):
            chosen = f_tok if neg == "!" else t_tok
            cv = _parse_int_lit(chosen)
            if cv is not None:
                sym_when_wlen3[vname] = cv

    return sym_when_wlen3, ready_flags


def _eval_pick_slot(expr: str, sym_when_wlen3: Dict[str, int]) -> Optional[int]:
    """Evaluate a pick-slot index expression (e.g. `3`, `dr0_dst`, `kDr1Dst`, `e1->d_picks_ + dr0_dst`)."""
    e = expr.strip()
    m_plus = re.search(r"(?:d_picks_|h_picks_)\s*\+\s*(.+)$", e)
    if m_plus:
        e = m_plus.group(1).strip()
    e = re.sub(r"\b(?:size_t|std::size_t|int|unsigned)\s*\(\s*([^)]+)\s*\)", r"\1", e).strip()
    lit = _parse_int_lit(e)
    if lit is not None:
        return lit
    if e in sym_when_wlen3:
        return sym_when_wlen3[e]
    # Inline ternary `flag ? 3 : 2`
    m_tern = re.fullmatch(r"(!?)\s*(\w+)\s*\?\s*(\d+[uUlL]*)\s*:\s*(\d+[uUlL]*)", e)
    if m_tern:
        neg, _, t_tok, f_tok = m_tern.groups()
        tv, fv = _parse_int_lit(t_tok), _parse_int_lit(f_tok)
        if tv is not None and fv is not None:
            return fv if neg == "!" else tv
    return None


def _extract_2step_draft_branch(n2_body: str) -> Optional[str]:
    """Locate the exact 2-step draft branch block inside `if (N == 2)` regardless of whether
    DevOps wrote `if (want_wlen3) { 2-step } else { 1-step }` or `if (!want_wlen3) { 1-step } else { 2-step }`."""
    # Scan top-level/inner `if (...) { ... } [else { ... }]` blocks in n2_body and pick the smallest
    # single branch body containing >= 2 `cudaEventSynchronize(ev_dr)` calls!
    candidates: List[str] = []
    for m in re.finditer(r"\bif\s*\(", n2_body):
        p_open = m.end() - 1
        p_close = find_matching_delim(n2_body, p_open, "(", ")")
        if p_close < 0:
            continue
        rest = n2_body[p_close + 1 :]
        ws_m = re.match(r"\s*\{", rest)
        if not ws_m:
            continue
        b_open = p_close + 1 + ws_m.end() - 1
        b_close = find_matching_delim(n2_body, b_open, "{", "}")
        if b_close < 0:
            continue
        if_body = n2_body[b_open + 1 : b_close]
        if len(re.findall(r"cudaEventSynchronize\s*\(\s*ev_dr\s*\)", if_body)) >= 2:
            candidates.append(if_body)
        # Check optional `else { ... }`
        after_if = n2_body[b_close + 1 :]
        em = re.match(r"\s*else\s*\{", after_if)
        if em:
            e_open = b_close + 1 + em.end() - 1
            e_close = find_matching_delim(n2_body, e_open, "{", "}")
            if e_close > e_open:
                else_body = n2_body[e_open + 1 : e_close]
                if len(re.findall(r"cudaEventSynchronize\s*\(\s*ev_dr\s*\)", else_body)) >= 2:
                    candidates.append(else_body)
    if candidates:
        return min(candidates, key=len)
    if len(re.findall(r"cudaEventSynchronize\s*\(\s*ev_dr\s*\)", n2_body)) >= 2:
        return n2_body
    return None


def audit_m10f_source(raw_seams_src: str) -> Dict[str, List[str]]:
    """Audit `features/grouped-moe/src/seams.cpp` against Wave M10-F contracts R01..R05."""
    errs: Dict[str, List[str]] = {r: [] for r in ORDERED_REQUIREMENTS[:5]}
    clean_keep_str = strip_cpp_comments(raw_seams_src)
    clean_no_str = strip_cpp_comments_and_strings(raw_seams_src)

    # ------------------------------------------------------------------
    # R01: sym_pp_preload_stage0_row0 (>=3u*r_row, >=6u) & stage0 (t > 3)
    # ------------------------------------------------------------------
    preload_def = extract_function_body(clean_no_str, "sym_pp_preload_stage0_row0")
    if not preload_def:
        errs["R01_PRELOAD_AND_WINDOW_STAGE0_T3"].append(
            "R01: `sym_pp_preload_stage0_row0` not found in seams.cpp"
        )
    else:
        pbody = preload_def[1]
        r_calls = _find_call_args(pbody, "sym_pp_host_r")
        if not r_calls or len(r_calls[0][1]) < 2:
            errs["R01_PRELOAD_AND_WINDOW_STAGE0_T3"].append(
                "R01: `sym_pp_preload_stage0_row0` missing `sym_pp_host_r(slot, >=3u*r_row)` call"
            )
        else:
            r_mult = _eval_simple_mul_expr(r_calls[0][1][1], "r_row")
            if r_mult is None or r_mult < 3:
                errs["R01_PRELOAD_AND_WINDOW_STAGE0_T3"].append(
                    f"R01: `sym_pp_preload_stage0_row0` requests `{r_calls[0][1][1]}` (< 3u * r_row); "
                    "t==3 would trigger realloc and clobber preloaded row 0!"
                )
        at_calls = _find_call_args(pbody, "sym_pp_host_at")
        if not at_calls or len(at_calls[0][1]) < 3:
            errs["R01_PRELOAD_AND_WINDOW_STAGE0_T3"].append(
                "R01: `sym_pp_preload_stage0_row0` missing `sym_pp_host_at(0, slot, >=6u)` call"
            )
        else:
            at_cap = _eval_simple_mul_expr(at_calls[0][1][2], "")
            if at_cap is None or at_cap < 6:
                errs["R01_PRELOAD_AND_WINDOW_STAGE0_T3"].append(
                    f"R01: `sym_pp_preload_stage0_row0` requests `h_at` cap `{at_calls[0][1][2]}` (< 6u); "
                    "t==3 requires >= 6 long long entries!"
                )

    st0_def = extract_function_body(clean_no_str, "sym_pp_window_stage0")
    if not st0_def:
        errs["R01_PRELOAD_AND_WINDOW_STAGE0_T3"].append("R01: `sym_pp_window_stage0` not found in seams.cpp")
    else:
        st0_body = st0_def[1]
        if re.search(r"if\s*\(\s*row0_preloaded\s*&&\s*(?:t\s*>\s*2|t\s*>=\s*3|2\s*<\s*t)\s*\)", st0_body):
            errs["R01_PRELOAD_AND_WINDOW_STAGE0_T3"].append(
                "R01: `sym_pp_window_stage0` still disables `row0_preloaded` for `t > 2` (blocks wlen==3 preload!)"
            )
        elif not re.search(
            r"if\s*\(\s*row0_preloaded\s*&&\s*(?:t\s*>\s*[3-9]|t\s*>=\s*[4-9]|[3-9]\s*<\s*t)\s*\)",
            st0_body,
        ):
            errs["R01_PRELOAD_AND_WINDOW_STAGE0_T3"].append(
                "R01: `sym_pp_window_stage0` missing `if (row0_preloaded && t > 3) row0_preloaded = false;` upper bound guard"
            )

    # Locate `musa_sym_pp_bgen_mtp_tiktok` (keep string literals for env check + no-str for AST)
    tiktok_keep_def = extract_function_body(clean_keep_str, "musa_sym_pp_bgen_mtp_tiktok")
    tiktok_def = extract_function_body(clean_no_str, "musa_sym_pp_bgen_mtp_tiktok")
    if not tiktok_def or not tiktok_keep_def:
        for r in ORDERED_REQUIREMENTS[1:5]:
            errs[r].append(f"{r[:3]}: `musa_sym_pp_bgen_mtp_tiktok` not found in seams.cpp")
        return errs

    tbody_str = tiktok_keep_def[1]
    tbody = expand_native_waits(tiktok_def[1])

    # ------------------------------------------------------------------
    # R02: HERD_MUSA_B2_WLEN3 (0=off default, 1=EMA, 2=force), 7 guards,
    #      0-VRAM dual-snap mapping S[0]->snap_, S[1]->step_snap_, distinct snap_key
    # ------------------------------------------------------------------
    env_m = re.search(r'std::getenv\s*\(\s*"HERD_MUSA_B2_WLEN3"\s*\)', tbody_str)
    if not env_m:
        errs["R02_ZERO_VRAM_DUAL_SNAP_MAPPING_AND_GUARDS"].append(
            'R02: missing `std::getenv("HERD_MUSA_B2_WLEN3")` control knob in `musa_sym_pp_bgen_mtp_tiktok`'
        )
    else:
        env_block = _extract_enclosing_lambda_or_stmt(tbody_str, env_m.start())
        # Reject default-ON patterns like `return !(v && v[0] == '0')` or `if (!v) return 1;`
        if re.search(r"return\s*!\s*\(\s*\w+\s*&&\s*\w+\s*\[\s*0\s*\]\s*==\s*'0'\s*\)", env_block) or re.search(
            r"if\s*\(\s*!\s*\w+(?:\s*\|\|\s*!\s*\w+\s*\[\s*0\s*\])?\s*\)\s*return\s*[12]\b", env_block
        ):
            errs["R02_ZERO_VRAM_DUAL_SNAP_MAPPING_AND_GUARDS"].append(
                "R02: `HERD_MUSA_B2_WLEN3` MUST default to 0 (OFF), NOT default-ON!"
            )
        # Inside the env-parsing lambda itself, must parse tri-state 0 / 1 / 2 (not boolean 0 / 1)
        has_mode_parse = bool(
            (re.search(r"'2'|return\s+2\b", env_block) and re.search(r"'1'|return\s+1\b", env_block))
            or re.search(r"std::atoi|std::strtol|std::clamp", env_block)
        )
        if not has_mode_parse:
            errs["R02_ZERO_VRAM_DUAL_SNAP_MAPPING_AND_GUARDS"].append(
                "R02: `HERD_MUSA_B2_WLEN3` initializer must parse tri-state modes 0 (off) / 1 (EMA) / 2 (force)"
            )
        # Extract the env mode variable name and confirm downstream code checks mode == 2 / >= 2
        env_var_m = re.search(r"\b(\w+)\s*=\s*\[[^\]]*\]", tbody_str[max(0, env_m.start() - 120) : env_m.start()])
        if env_var_m:
            ev = env_var_m.group(1)
            if not re.search(rf"\b{re.escape(ev)}\s*(?:==|>=)\s*2\b", tbody):
                errs["R02_ZERO_VRAM_DUAL_SNAP_MAPPING_AND_GUARDS"].append(
                    f"R02: downstream code never distinguishes force mode (`{ev} == 2` / `>= 2`) from EMA mode"
                )

    # Zero extra cudaMalloc in musa_sym_pp_bgen_mtp_tiktok
    if re.search(r"\bcudaMalloc\s*\(", tbody):
        errs["R02_ZERO_VRAM_DUAL_SNAP_MAPPING_AND_GUARDS"].append(
            "R02: 0-VRAM VIOLATION — `cudaMalloc` called inside `musa_sym_pp_bgen_mtp_tiktok`!"
        )

    # All 7 capacity/precondition fences for wlen=3
    guard_checks = [
        ("N == 2", r"\bN\s*==\s*2\b"),
        ("e0.opt_.window >= 3", r"\be0\.opt_\.window\s*>=\s*3\b|\be0\.opt_\.window\s*>\s*2\b"),
        ("e1->opt_.window >= 3", r"\be1->opt_\.window\s*>=\s*3\b|\be1->opt_\.window\s*>\s*2\b"),
        ("e0.snap_ & e0.snap_places_ >= 2", r"\be0\.snap_\b"),
        ("e1->snap_ & e1->snap_places_ >= 2", r"\be1->snap_\b"),
        ("e0.snap_places_ >= 2", r"\be0\.snap_places_\s*>=\s*2\b|\be0\.snap_places_\s*>\s*1\b"),
        ("e1->snap_places_ >= 2", r"\be1->snap_places_\s*>=\s*2\b|\be1->snap_places_\s*>\s*1\b"),
        ("e0.step_snap_ & e1->step_snap_", r"\be0\.step_snap_\b"),
        ("e1->wlogits_rows_ >= 5", r"\be1->wlogits_rows_\s*>=\s*5\b|\be1->wlogits_rows_\s*>\s*4\b"),
        (
            "e0.card_rows() >= 3 * e0.n_used_",
            r"\be0\.card_rows\s*\(\s*\)\s*>=\s*(?:3\s*\*\s*e0\.n_used_|e0\.n_used_\s*\*\s*3)\b",
        ),
        (
            "e1->card_rows() >= 3 * e1->n_used_",
            r"\be1->card_rows\s*\(\s*\)\s*>=\s*(?:3\s*\*\s*e1->n_used_|e1->n_used_\s*\*\s*3)\b",
        ),
        ("sym_pp_can_take_pair(&e0, 3)", r"\bsym_pp_can_take_pair\s*\(\s*&e0\s*,\s*3\s*\)"),
    ]
    for label, pat in guard_checks:
        if not re.search(pat, tbody):
            errs["R02_ZERO_VRAM_DUAL_SNAP_MAPPING_AND_GUARDS"].append(
                f"R02: missing required wlen=3 precondition fence `{label}`"
            )

    # Dual-snap 0-VRAM mapping: S[0] -> e0.snap_ / e1->snap_, S[1] -> e0.step_snap_ / e1->step_snap_
    has_s0_snap0 = bool(
        re.search(r"S\s*\[\s*0\s*\]\.snap0\s*=[^;]*\be0\.snap_\b", tbody)
        or re.search(r"\.snap0\s*=[^;]*\bidx\s*==\s*0\b[^;]*\?\s*e0\.snap_\s*:\s*e0\.step_snap_\b", tbody)
        or re.search(r"\.snap0\s*=[^;]*\bidx\s*==\s*0\b[^;]*\?\s*\([^;]*e0\.snap_[^;]*\)\s*:\s*\([^;]*e0\.step_snap_", tbody)
    )
    has_s0_snap1 = bool(
        re.search(r"S\s*\[\s*0\s*\]\.snap1\s*=[^;]*\be1->snap_\b", tbody)
        or re.search(r"\.snap1\s*=[^;]*\bidx\s*==\s*0\b[^;]*\?\s*e1->snap_\s*:\s*e1->step_snap_\b", tbody)
        or re.search(r"\.snap1\s*=[^;]*\bidx\s*==\s*0\b[^;]*\?\s*\([^;]*e1->snap_[^;]*\)\s*:\s*\([^;]*e1->step_snap_", tbody)
    )
    has_s1_base_snap0 = bool(
        re.search(r"S\s*\[\s*1\s*\]\.snap0\s*=[^;]*\be0\.step_snap_\b(?!\s*\+)", tbody)
        or re.search(r"\.snap0\s*=[^;]*\bidx\s*==\s*0\b[^;]*:\s*e0\.step_snap_\b(?!\s*\+)", tbody)
    )
    has_s1_base_snap1 = bool(
        re.search(r"S\s*\[\s*1\s*\]\.snap1\s*=[^;]*\be1->step_snap_\b(?!\s*\+)", tbody)
        or re.search(r"\.snap1\s*=[^;]*\bidx\s*==\s*0\b[^;]*:\s*e1->step_snap_\b(?!\s*\+)", tbody)
    )
    if not (has_s0_snap0 and has_s0_snap1):
        errs["R02_ZERO_VRAM_DUAL_SNAP_MAPPING_AND_GUARDS"].append(
            "R02: missing 0-VRAM dual-snap mapping `S[0]` -> `e0.snap_` / `e1->snap_`"
        )
    if not (has_s1_base_snap0 and has_s1_base_snap1):
        errs["R02_ZERO_VRAM_DUAL_SNAP_MAPPING_AND_GUARDS"].append(
            "R02: missing safe 0-VRAM dual-snap base mapping `S[1]` -> `e0.step_snap_` / `e1->step_snap_` "
            "(MUST NOT offset by `+ s * rec_n_`, which overflows `step_snap_[3]` when s==2!)"
        )

    # Distinct snap_key (must not collide with wlen=2 `0x100 + s`)
    snap_key_assigns = re.findall(r"\.snap_key\s*=\s*([^;]+);", tbody)
    has_distinct_snap_key = any(
        (re.search(r"0x[2-9a-fA-F][0-9a-fA-F]+|\b0x18\w|\b0x200\b|\b512\b", expr) is not None)
        for expr in snap_key_assigns
    )
    if not has_distinct_snap_key:
        errs["R02_ZERO_VRAM_DUAL_SNAP_MAPPING_AND_GUARDS"].append(
            "R02: dual-snap mode must assign a distinct `snap_key` (e.g. `0x200 + idx`), "
            "NOT collide with wlen=2 `0x100 + s` graph cache keys!"
        )

    # ------------------------------------------------------------------
    # R03: TikMtpSlot::toks[3] & dual-point rollback + truncate offset on BOTH GPUs
    # ------------------------------------------------------------------
    tik_struct = extract_struct_body(tbody, "TikMtpSlot")
    if not tik_struct:
        errs["R03_DUAL_POINT_ROLLBACK_AND_TRUNCATE_OFFSET"].append("R03: `struct TikMtpSlot` missing")
    else:
        tm = re.search(r"\bint32_t\s+toks\s*\[\s*(\d+)\s*\]", tik_struct)
        if not tm or int(tm.group(1)) < 3:
            errs["R03_DUAL_POINT_ROLLBACK_AND_TRUNCATE_OFFSET"].append(
                f"R03: `TikMtpSlot::toks` must have capacity >= 3 (found `{tm.group(0) if tm else 'missing'}`)"
            )

    for gpu_label, fn_name, snap_field, rec_expr, pos_expr in (
        ("GPU0", "keep_gpu0", "snap0", "e0.rec_n_", "e0.pos_"),
        ("GPU1", "keep_gpu1", "snap1", "e1->rec_n_", "e1->pos_"),
    ):
        kdef = extract_named_lambda_body(tbody, fn_name)
        if not kdef:
            errs["R03_DUAL_POINT_ROLLBACK_AND_TRUNCATE_OFFSET"].append(f"R03: `{fn_name}` lambda missing")
            continue
        kbody = kdef[1]
        has_snap_off = bool(
            (re.search(r"\bkept\s*-\s*1\b|std::popcount\s*\(", kbody)
             and re.search(rf"{snap_field}\s*\+", kbody)
             and re.search(re.escape(rec_expr), kbody))
        )
        if not has_snap_off:
            errs["R03_DUAL_POINT_ROLLBACK_AND_TRUNCATE_OFFSET"].append(
                f"R03: `{fn_name}` ({gpu_label}) rollback memcpy must offset `{snap_field}` by "
                f"`size_t(kept - 1) * size_t({rec_expr})` (hardcoding `+0` corrupts kept==2 state!)"
            )
        if re.search(rf"on_keep_truncate\s*\(\s*{re.escape(pos_expr)}\s*\+\s*1\b", kbody):
            errs["R03_DUAL_POINT_ROLLBACK_AND_TRUNCATE_OFFSET"].append(
                f"R03: `{fn_name}` ({gpu_label}) hardcodes `on_keep_truncate({pos_expr} + 1, ...)` — "
                f"MUST be `{pos_expr} + kept` for wlen==3, kept==2!"
            )
        elif not re.search(rf"on_keep_truncate\s*\(\s*{re.escape(pos_expr)}\s*\+\s*(?:kept|from)\b", kbody):
            errs["R03_DUAL_POINT_ROLLBACK_AND_TRUNCATE_OFFSET"].append(
                f"R03: `{fn_name}` ({gpu_label}) missing `on_keep_truncate({pos_expr} + kept, kept, ...)`"
            )

    # ------------------------------------------------------------------
    # R04: PendingEmit::toks[3], emit_mtp_slot kept in {1,2,3} w/ alive1 guard,
    #      and Per-Slot EMA hysteresis state machine
    # ------------------------------------------------------------------
    pe_struct = extract_struct_body(tbody, "PendingEmit")
    if not pe_struct:
        errs["R04_EMIT_MTP_SLOT_WLEN3_AND_PENDING_EMIT_CAP3"].append("R04: `struct PendingEmit` missing")
    else:
        pm = re.search(r"\bint32_t\s+toks\s*\[\s*(\d+)\s*\]", pe_struct)
        if not pm or int(pm.group(1)) < 3:
            errs["R04_EMIT_MTP_SLOT_WLEN3_AND_PENDING_EMIT_CAP3"].append(
                f"R04: `PendingEmit::toks` must have capacity >= 3 (found `{pm.group(0) if pm else 'missing'}`); "
                "kept==3 overflows `toks[2]`!"
            )

    emit_def = extract_named_lambda_body(tbody, "emit_mtp_slot")
    if not emit_def:
        errs["R04_EMIT_MTP_SLOT_WLEN3_AND_PENDING_EMIT_CAP3"].append("R04: `emit_mtp_slot` lambda missing")
    else:
        ebody = emit_def[1]
        if re.search(r"(?:S\s*\[\s*size_t\s*\(\s*idx\s*\)\s*\]|\w+)\.wlen\s*==\s*2\b", ebody):
            errs["R04_EMIT_MTP_SLOT_WLEN3_AND_PENDING_EMIT_CAP3"].append(
                "R04: `emit_mtp_slot` checks strict `wlen == 2` (breaks wlen == 3 acceptance! MUST use `wlen >= 2`)"
            )
        has_general_wlen_loop = bool(
            re.search(r"for\s*\(\s*int\s+(\w+)\s*=\s*1\s*;\s*\1\s*<\s*(?:S\s*\[\s*size_t\s*\(\s*idx\s*\)\s*\]|\w+)\.wlen\b", ebody)
            and re.search(r"if\s*\(\s*!\s*alive\s*\|\|\s*\w+\s*!=\s*(?:S\s*\[\s*size_t\s*\(\s*idx\s*\)\s*\]|\w+)\.toks\s*\[\s*\w+\s*\]\s*\)\s*break\s*;", ebody)
            and re.search(r"h_picks_\s*\[\s*\w+\s*\]", ebody)
            and re.search(r"out_kept\s*=\s*\w+\s*\+\s*1\b", ebody)
            and re.search(r"alive\s*=\s*record_one\s*\(", ebody)
        )
        if not has_general_wlen_loop:
            if not re.search(r"\bwlen\s*>=\s*2\b|\bwlen\s*>\s*1\b", ebody):
                errs["R04_EMIT_MTP_SLOT_WLEN3_AND_PENDING_EMIT_CAP3"].append(
                    "R04: `emit_mtp_slot` missing `wlen >= 2` first-speculation acceptance check"
                )
            if not (
                re.search(r"h_picks_\s*\[\s*2\s*\]", ebody)
                and re.search(r"toks\s*\[\s*2\s*\]", ebody)
                and re.search(r"out_kept\s*=\s*3\b", ebody)
            ):
                errs["R04_EMIT_MTP_SLOT_WLEN3_AND_PENDING_EMIT_CAP3"].append(
                    "R04: `emit_mtp_slot` missing 3rd token verification (`h_picks_[2]`, `toks[2]`, `out_kept = 3`)"
                )
        tok2_pos = ebody.find("toks[2]")
        if tok2_pos >= 0:
            before_tok2 = ebody[:tok2_pos]
            captured = re.findall(r"(?:const\s+)?bool\s+(\w+)\s*=\s*record_one\s*\(", before_tok2)
            if len(captured) < 2:
                errs["R04_EMIT_MTP_SLOT_WLEN3_AND_PENDING_EMIT_CAP3"].append(
                    "R04: `emit_mtp_slot` must capture 2nd `record_one(t)` (`alive1`) and guard 3rd token on it "
                    "(never emit tok2 after tok1 triggered EOS/max_new/max_context!)"
                )
            else:
                alive1_var = captured[1]
                ifs_tok2 = extract_if_blocks(ebody, lambda c: "toks[2]" in c or "wlen >= 3" in c or "wlen == 3" in c)
                if not any(re.search(rf"\b{re.escape(alive1_var)}\b", c) for c, _, _ in ifs_tok2):
                    errs["R04_EMIT_MTP_SLOT_WLEN3_AND_PENDING_EMIT_CAP3"].append(
                        f"R04: `emit_mtp_slot` 3rd-token branch not gated by `{alive1_var}`!"
                    )

    has_per_slot_ema_state = bool(
        (tik_struct and re.search(r"\b(?:float|double)\s+\w*ema\w*", tik_struct, re.I))
        or re.search(r"\b(?:float|double)\s+\w*ema\w*\s*\[\s*2\s*\]", tbody, re.I)
        or re.search(r"std::vector\s*<\s*(?:float|double)\s*>\s*\w*ema\w*", tbody, re.I)
    )
    float_thresh = [
        float(m.group(1))
        for m in re.finditer(r"\b\w*ema\w*(?:\s*\[[^\]]+\])?\s*(?:>=|>|<=|<)\s*(0\.\d+)f?\b", tbody, re.I)
    ]
    distinct_thresh = sorted(set(float_thresh))
    has_hysteresis = len(distinct_thresh) >= 2 and (distinct_thresh[-1] - distinct_thresh[0] >= 0.04)
    if not (has_per_slot_ema_state and has_hysteresis):
        errs["R04_EMIT_MTP_SLOT_WLEN3_AND_PENDING_EMIT_CAP3"].append(
            "R04: missing Per-Slot EMA hysteresis state machine "
            f"(state={has_per_slot_ema_state}, thresholds={distinct_thresh}; need 2 distinct thresholds with deadband >= 0.04)"
        )

    # ------------------------------------------------------------------
    # R05: 2-Step Draft Pick Isolation (dst 3 & 4), Zero-Bubble Pipeline Order,
    #      and Fatal `ahead_pos_`/`ahead_tok_` Invariant (Symbol-Aware!)
    # ------------------------------------------------------------------
    sym_wlen3, ready_flags = _collect_pick_symbols(tbody)
    n2_blocks = extract_if_blocks(tbody, lambda c: re.fullmatch(r"\s*N\s*==\s*2\s*", c) is not None)
    if not n2_blocks:
        errs["R05_TWO_STEP_DRAFT_PICK_ISOLATION_AND_AHEAD_INVARIANT"].append(
            "R05: could not locate `if (N == 2)` steady-loop block"
        )
    else:
        n2_body = max(n2_blocks, key=lambda item: len(item[1]))[1]
        # Merge local constants declared inside `if (N == 2)` too
        n2_syms, n2_flags = _collect_pick_symbols(n2_body)
        sym_wlen3.update(n2_syms)
        ready_flags.update(n2_flags)

        # 5.1 Symbol-evaluated pick-slot isolation in `if (N == 2)`
        read_pick_slots = set()
        for m_hp in re.finditer(r"h_picks_\s*\[\s*([^\]]+)\s*\]", n2_body):
            v = _eval_pick_slot(m_hp.group(1), sym_wlen3)
            if v is not None:
                read_pick_slots.add(v)
        if 3 not in read_pick_slots or 4 not in read_pick_slots:
            errs["R05_TWO_STEP_DRAFT_PICK_ISOLATION_AND_AHEAD_INVARIANT"].append(
                f"R05: `if (N == 2)` must read isolated pick slots {{3, 4}} under wlen3 (evaluated reads={sorted(read_pick_slots)}); "
                "slot 2 collides with `stage1(nxt)` 3rd token `h_picks_[2]`!"
            )

        # Verify DRW2 call does NOT write slot 2 while wlen3 can be active on `nxt`
        drw2_calls = _find_call_args(n2_body, "sym_pp_draft_rows1_step0_fused_argmax")
        if drw2_calls:
            drw2_pos, drw2_args = drw2_calls[0]
            d_eval = _eval_pick_slot(drw2_args[3], sym_wlen3) if len(drw2_args) > 5 else None
            if d_eval is not None and d_eval < 3:
                pre_drw2 = n2_body[:drw2_pos]
                flag_pat = "|".join(re.escape(f) for f in sorted(ready_flags)) if ready_flags else r"\w*wlen3\w*"
                # Accept ONLY if `try_drw2` definition or enclosing `if (...)` explicitly disables DRW2 via `!<ready_flag>`
                gated_off = bool(
                    re.search(rf"\btry_drw2\s*=[^;]*!\s*(?:{flag_pat})\b", pre_drw2)
                    or re.search(rf"\bif\s*\([^)]*!\s*(?:{flag_pat})\b[^)]*\)\s*\{{[^{{}}]*$", pre_drw2)
                )
                if not gated_off:
                    errs["R05_TWO_STEP_DRAFT_PICK_ISOLATION_AND_AHEAD_INVARIANT"].append(
                        f"R05: `DRW2` writes pick slot `{drw2_args[3]}` (evaluates to {d_eval} < 3 under wlen3) "
                        "without gating DRW2 off — collides with `stage1(nxt)` `h_picks_[2]`!"
                    )

        # Verify 2-step draft branch isolates i=0 (>=3) and i=1 (>=4) and follows strict zero-bubble order
        branch2 = _extract_2step_draft_branch(n2_body)
        if not branch2:
            errs["R05_TWO_STEP_DRAFT_PICK_ISOLATION_AND_AHEAD_INVARIANT"].append(
                "R05: missing 2-step draft branch with 2 `cudaEventSynchronize(ev_dr)` points in `if (N == 2)`"
            )
        else:
            # Verify i=0 & i=1 draft calls inside the 2-step branch pass isolated dst slots (3 and 4)
            step_dsts_found: List[Tuple[int, Optional[int], int]] = []  # (pos, eval_dst, inferred_step)
            for fn_nm in ("launch_draft_slot_step", "launch_draft_slot", "sym_pp_draft_step_fused_argmax"):
                for pos, args in _find_call_args(branch2, fn_nm):
                    if fn_nm == "launch_draft_slot_step" and len(args) >= 4:
                        step_v = _parse_int_lit(args[2])
                        dst_v = _eval_pick_slot(args[3], sym_wlen3)
                        step_dsts_found.append((pos, dst_v, step_v if step_v is not None else -1))
                    elif fn_nm == "launch_draft_slot" and len(args) >= 2:
                        dst_v = _eval_pick_slot(args[1], sym_wlen3)
                        step_v = _parse_int_lit(args[6]) if len(args) >= 7 else 0
                        step_dsts_found.append((pos, dst_v, step_v if step_v is not None else 0))
                    elif fn_nm == "sym_pp_draft_step_fused_argmax" and len(args) >= 6:
                        step_v = _parse_int_lit(args[2])
                        dst_v = _eval_pick_slot(args[3], sym_wlen3)
                        step_dsts_found.append((pos, dst_v, step_v if step_v is not None else -1))
            # Also handle dedicated step2 helpers like `launch_draft_step2(cur, g1, 4, ...)`
            for m_s2 in re.finditer(r"\b(\w*draft\w*(?:step2|second|i1|2)\w*)\s*\(", branch2, re.I):
                fn_nm = m_s2.group(1)
                if fn_nm in ("launch_draft_slot_step", "launch_draft_slot", "sym_pp_draft_step_fused_argmax"):
                    continue
                p_open = m_s2.end() - 1
                p_close = find_matching_delim(branch2, p_open, "(", ")")
                if p_close > p_open:
                    args = _split_top_level_args(branch2[p_open + 1 : p_close])
                    evals = [_eval_pick_slot(a, sym_wlen3) for a in args]
                    dst_v = 4 if 4 in evals else next((v for v in evals if v is not None and v >= 3), None)
                    step_dsts_found.append((m_s2.start(), dst_v, 1))

            i0_dsts = [d for _, d, s in step_dsts_found if s == 0 and d is not None]
            i1_dsts = [d for _, d, s in step_dsts_found if s == 1 and d is not None]
            if not any(d >= 3 for d in i0_dsts):
                errs["R05_TWO_STEP_DRAFT_PICK_ISOLATION_AND_AHEAD_INVARIANT"].append(
                    f"R05: 2-step draft `i=0` must write isolated pick slot >= 3 (found i0_dsts={i0_dsts})"
                )
            if not any(d >= 4 for d in i1_dsts):
                errs["R05_TWO_STEP_DRAFT_PICK_ISOLATION_AND_AHEAD_INVARIANT"].append(
                    f"R05: 2-step draft `i=1` must write isolated pick slot >= 4 (found i1_dsts={i1_dsts})"
                )

            # Pipeline ordering STRICTLY INSIDE the 2-step branch!
            ev_syncs = [m.start() for m in re.finditer(r"cudaEventSynchronize\s*\(\s*ev_dr\s*\)", branch2)]
            st1_calls = [m.start() for m in re.finditer(r"sym_pp_window_stage1\s*\(", branch2)]
            keep0_calls = [m.start() for m in re.finditer(r"\bkeep_gpu0\s*\(", branch2)]
            flush_calls = [m.start() for m in re.finditer(r"\bflush_emitted_tokens\s*\(", branch2)]
            preload_calls = [m.start() for m in re.finditer(r"\bsym_pp_preload_stage0_row0\s*\(", branch2)]

            sync0, sync1 = ev_syncs[0], ev_syncs[1]
            # Missing a wait on either step can look like two waits when the
            # single-draft branch is included. Check each published pick too.
            picks = [(_eval_pick_slot(m.group(1), sym_wlen3), m.start()) for m in
                     re.finditer(r"h_picks_\s*\[\s*([^\]]+)\s*\]\s*\.token", branch2)]
            if (len(ev_syncs) != 2 or len(picks) != 2 or picks[0][0] not in i0_dsts
                    or picks[1][0] not in i1_dsts or not sync0 < picks[0][1] < sync1 < picks[1][1]
                    or not any(picks[0][1] < p < sync1 for p, _, step in step_dsts_found if step == 1)):
                errs["R05_TWO_STEP_DRAFT_PICK_ISOLATION_AND_AHEAD_INVARIANT"].append(
                    "R05: each draft pick must follow its own completion and precede its dependent launch"
                )
            if not any(pos < sync0 for pos in keep0_calls):
                errs["R05_TWO_STEP_DRAFT_PICK_ISOLATION_AND_AHEAD_INVARIANT"].append(
                    "R05: in 2-step draft, `keep_gpu0` must execute BEFORE 1st `cudaEventSynchronize(ev_dr)`!"
                )
            if not any(pos < sync0 for pos in flush_calls):
                errs["R05_TWO_STEP_DRAFT_PICK_ISOLATION_AND_AHEAD_INVARIANT"].append(
                    "R05: in 2-step draft, `flush_emitted_tokens` must execute BEFORE 1st `cudaEventSynchronize(ev_dr)`!"
                )
            if not any(pos < sync0 for pos in preload_calls):
                errs["R05_TWO_STEP_DRAFT_PICK_ISOLATION_AND_AHEAD_INVARIANT"].append(
                    "R05: in 2-step draft, `sym_pp_preload_stage0_row0` must execute BEFORE 1st `cudaEventSynchronize(ev_dr)`!"
                )
            mid_st1 = [p for p in st1_calls if sync0 < p < sync1]
            if not mid_st1:
                errs["R05_TWO_STEP_DRAFT_PICK_ISOLATION_AND_AHEAD_INVARIANT"].append(
                    "R05: ZERO-BUBBLE VIOLATION — in 2-step draft, `sym_pp_window_stage1(nxt)` MUST be enqueued "
                    "AFTER i=1 launch and BEFORE 2nd `cudaEventSynchronize(ev_dr)`!"
                )
            else:
                i1_positions = [p for p, _, s in step_dsts_found if s == 1 and sync0 < p < mid_st1[0]]
                if not i1_positions:
                    errs["R05_TWO_STEP_DRAFT_PICK_ISOLATION_AND_AHEAD_INVARIANT"].append(
                        "R05: `sym_pp_window_stage1(nxt)` appears BEFORE i=1 draft launch (GPU1 stage1 would block i=1 draft!)"
                    )

        # 5.2 Fatal `ahead_pos_` / `ahead_tok_` invariant & `cover(pos + step + 1)` across ALL draft lambdas!
        # Inspect every local lambda inside `musa_sym_pp_bgen_mtp_tiktok` that calls `sym_pp_draft_step_fused_argmax`
        for lm in re.finditer(r"\bauto\s+(\w+)\s*=\s*\[[^\]]*\]\s*\(", tbody):
            lname = lm.group(1)
            ldef = extract_named_lambda_body(tbody, lname)
            if not ldef:
                continue
            lparams, lbody = ldef
            if "sym_pp_draft_step_fused_argmax" not in lbody:
                continue
            step_pm = re.search(r"\bint\s+(step_i|draft_i|step|i)\b", lparams)
            if step_pm:
                sp = step_pm.group(1)
                ahead_assigns = list(re.finditer(r"e1->ahead_(?:pos|tok)_\s*=", lbody))
                zero_ifs = extract_if_blocks(
                    lbody,
                    lambda c, sp=sp: re.search(rf"\b{re.escape(sp)}\s*==\s*0\b|!\s*{re.escape(sp)}\b", c) is not None,
                )
                for am in ahead_assigns:
                    in_zero_guard = any(
                        idx <= am.start() <= idx + len(blk) + 40 for _, blk, idx in zero_ifs
                    )
                    if not in_zero_guard:
                        errs["R05_TWO_STEP_DRAFT_PICK_ISOLATION_AND_AHEAD_INVARIANT"].append(
                            f"R05: FATAL AHEAD INVARIANT — `{am.group(0)}` in `{lname}` is NOT guarded by "
                            f"`if ({sp} == 0)`; i==1 would overwrite `ahead_pos_/ahead_tok_`!"
                        )
                if re.search(r"e1->cover\s*\(\s*e1->pos_\s*\+\s*1\s*\)", lbody) and not re.search(
                    rf"e1->cover\s*\(\s*e1->pos_\s*\+\s*(?:{re.escape(sp)}\s*\+\s*1|1\s*\+\s*{re.escape(sp)}|2)\s*\)",
                    lbody,
                ):
                    errs["R05_TWO_STEP_DRAFT_PICK_ISOLATION_AND_AHEAD_INVARIANT"].append(
                        f"R05: `{lname}` hardcodes `e1->cover(e1->pos_ + 1)` — i==1 requires `cover(pos + step + 1)`!"
                    )
            else:
                # Dedicated i=1 helper (calls sym_pp_draft_step_fused_argmax with literal step=1)
                if re.search(r"sym_pp_draft_step_fused_argmax\s*\([^;]+,\s*1\s*,", lbody):
                    if re.search(r"e1->ahead_(?:pos|tok)_\s*=", lbody):
                        errs["R05_TWO_STEP_DRAFT_PICK_ISOLATION_AND_AHEAD_INVARIANT"].append(
                            f"R05: FATAL AHEAD INVARIANT — step-1 helper `{lname}` overwrites `e1->ahead_pos_`/`ahead_tok_`!"
                        )
                    if re.search(r"e1->cover\s*\(\s*e1->pos_\s*\+\s*1\s*\)", lbody):
                        errs["R05_TWO_STEP_DRAFT_PICK_ISOLATION_AND_AHEAD_INVARIANT"].append(
                            f"R05: step-1 helper `{lname}` hardcodes `e1->cover(e1->pos_ + 1)` instead of `pos_ + 2`!"
                        )

        # Ensure `keep_gpu1` preserves `first = (... ? 1 : 0)` (NEVER `first = ... ? 2`)
        kg1_def = extract_named_lambda_body(tbody, "keep_gpu1")
        if kg1_def and re.search(r"\bfirst\s*=\s*[^;]*\?\s*2\b", kg1_def[1]):
            errs["R05_TWO_STEP_DRAFT_PICK_ISOLATION_AND_AHEAD_INVARIANT"].append(
                "R05: FATAL KV CORRUPTION — `keep_gpu1` sets `first = 2`, skipping exact backbone `hn_[1]` overwrite of approx `own` KV!"
            )

    return errs


# ============================================================================
# 3. Behavioral Oracles & Adversarial Simulators (Algorithm-G CCT Models)
# ============================================================================

class HostStagingArena:
    """Faithfully models `sym_pp_host_r` / `sym_pp_host_at` realloc-clobber semantics."""

    def __init__(self) -> None:
        self.h_r: List[Optional[List[int]]] = [None, None]
        self.h_r_cap = 0
        self.h_at: List[Optional[List[int]]] = [None, None]
        self.h_at_cap = 0
        self.realloc_count = 0

    def host_r(self, slot: int, min_rows: int) -> List[int]:
        slot &= 1
        if self.h_r[slot] is not None and self.h_r_cap >= min_rows:
            return self.h_r[slot]  # type: ignore[return-value]
        self.realloc_count += 1
        self.h_r_cap = max(min_rows, 2)
        self.h_r = [[-999] * self.h_r_cap for _ in range(2)]
        return self.h_r[slot]  # type: ignore[return-value]

    def host_at(self, slot: int, min_items: int) -> List[int]:
        slot &= 1
        if self.h_at[slot] is not None and self.h_at_cap >= min_items:
            return self.h_at[slot]  # type: ignore[return-value]
        self.realloc_count += 1
        self.h_at_cap = max(min_items, 4)
        self.h_at = [[-999] * self.h_at_cap for _ in range(2)]
        return self.h_at[slot]  # type: ignore[return-value]


def sim_preload_and_stage0(
    t: int, preload_r_rows: int, preload_at_items: int, stage0_max_preloaded_t: int
) -> Tuple[List[int], List[int], int]:
    """Simulate preload(row0) -> stage0(tokens[0..t-1]), returning (h_r[0..t-1], h_at[0..2t-1], reallocs_in_stage0)."""
    arena = HostStagingArena()
    tokens = [100 + i for i in range(t)]
    pos = 50
    # Preload row 0
    hr = arena.host_r(0, preload_r_rows)
    hat = arena.host_at(0, preload_at_items)
    hr[0] = tokens[0] * 10 + pos
    hat[0] = pos
    hat[1] = pos // 4
    row0_preloaded = True
    reallocs_before = arena.realloc_count

    # Stage 0
    if row0_preloaded and t > stage0_max_preloaded_t:
        row0_preloaded = False
    hr2 = arena.host_r(0, t)
    hat2 = arena.host_at(0, t * 2)
    start_i = 1 if row0_preloaded else 0
    for i in range(start_i, t):
        hr2[i] = tokens[i] * 10 + (pos + i)
        hat2[2 * i] = pos + i
        hat2[2 * i + 1] = (pos + i) // 4
    return hr2[:t], hat2[: 2 * t], arena.realloc_count - reallocs_before


@dataclass
class DualSnapConfig:
    env: Optional[str]
    n_slots: int
    opt_window: int
    snap_places: int
    has_snap: bool
    has_step_snap: bool
    batch: int
    wlogits_rows: int
    card_rows_ok: bool
    can_take_pair3: bool
    rec_n: int = 1024


def sim_dual_snap_init(cfg: DualSnapConfig, buggy_s1_offset: bool = False) -> Dict[str, object]:
    """Simulate R02 mode parsing, precondition fencing, and 0-VRAM dual-snap layout."""
    mode = 0
    if cfg.env == "1":
        mode = 1
    elif cfg.env == "2":
        mode = 2
    guards_ok = (
        mode != 0
        and cfg.n_slots == 2
        and cfg.opt_window >= 3
        and cfg.has_snap
        and cfg.snap_places >= 2
        and cfg.has_step_snap
        and cfg.batch >= 1
        and cfg.wlogits_rows >= 5
        and cfg.card_rows_ok
        and cfg.can_take_pair3
    )
    active = bool(guards_ok)
    if active:
        # S[0] -> snap_[0..1], S[1] -> step_snap_[0..1]
        s0_range = ("snap_", 0, 2 * cfg.rec_n)
        if buggy_s1_offset:
            # Classic bug: S[1] uses step_snap_ + s * rec_n_ (s=2 => [2..4), OOB for batch=2 cap=3!)
            s1_base = 2 * cfg.rec_n
        else:
            s1_base = 0
        s1_range = ("step_snap_", s1_base, s1_base + 2 * cfg.rec_n)
        snap_cap = cfg.snap_places * cfg.rec_n
        step_snap_cap = (cfg.batch + 1) * cfg.rec_n
        oob = (s0_range[2] > snap_cap) or (s1_range[2] > step_snap_cap)
        keys = (0x200, 0x201)
    else:
        s0_range = ("step_snap_", 1 * cfg.rec_n, 2 * cfg.rec_n)
        s1_range = ("step_snap_", 2 * cfg.rec_n, 3 * cfg.rec_n)
        oob = False
        keys = (0x101, 0x102)
    return {
        "mode": mode,
        "active": active,
        "extra_vram_bytes": 0,
        "s0_range": s0_range,
        "s1_range": s1_range,
        "oob": oob,
        "keys": keys,
    }


def sim_dual_point_rollback(
    wlen: int,
    kept: int,
    pos0: int = 100,
    buggy_snap_offset0: bool = False,
    buggy_trunc_pos1: bool = False,
    buggy_gpu1_only_old: bool = False,
) -> Dict[str, object]:
    """Simulate GDN dual-point snapshot write (snap_tokens(wlen)) + keep_gpu0/keep_gpu1 rollback."""
    # Ground truth states after token 0, 1, 2
    states = {0: f"S_{pos0}", 1: f"S_{pos0 + 1}", 2: f"S_{pos0 + 2}", 3: f"S_{pos0 + 3}"}
    snap_bits = (1 << (wlen - 1)) - 1 if wlen > 1 else 0
    # Write snapshots after each token r where (snap_bits >> r) & 1
    snaps: List[str] = []
    for r in range(wlen):
        if (snap_bits >> r) & 1:
            snaps.append(states[r + 1])

    out: Dict[str, object] = {}
    for gpu in ("gpu0", "gpu1"):
        cur_state = states[wlen]
        trunc_call = None
        copy_slot = None
        if kept < wlen:
            use_old_snap = buggy_snap_offset0 or (buggy_gpu1_only_old and gpu == "gpu1")
            use_old_trunc = buggy_trunc_pos1 or (buggy_gpu1_only_old and gpu == "gpu1")
            copy_slot = 0 if use_old_snap else (kept - 1)
            cur_state = snaps[copy_slot]
            trunc_pos = (pos0 + 1) if use_old_trunc else (pos0 + kept)
            trunc_call = (trunc_pos, kept, wlen)
        out[gpu] = {
            "final_state": cur_state,
            "expected_state": states[kept],
            "copy_slot": copy_slot,
            "trunc_call": trunc_call,
            "final_pos": pos0 + kept,
        }
    return out


def sim_emit_mtp_slot(
    toks: Sequence[int],
    wlen: int,
    h_picks: Sequence[int],
    eos_tok: int,
    max_new: int,
    max_ctx: int,
    held_init: Sequence[int],
    produced_init: int,
    buggy_strict_wlen2: bool = False,
    buggy_toks_cap2: bool = False,
    buggy_skip_alive1: bool = False,
) -> Dict[str, object]:
    """Simulate `emit_mtp_slot` with `PendingEmit::toks` overflow detector vs serial oracle."""
    cap = 2 if buggy_toks_cap2 else 3
    pe_toks: List[int] = []
    lines: List[str] = []
    held = list(held_init)
    produced = produced_init
    active = True

    def record_one(tok: int) -> bool:
        nonlocal produced, active
        produced += 1
        if len(pe_toks) >= cap:
            raise IndexError(f"PendingEmit::toks[{cap}] stack buffer overflow on token #{len(pe_toks) + 1}")
        pe_toks.append(tok)
        lines.append(f"BT 0 {tok}")
        fin = (
            "stop"
            if tok == eos_tok
            else ("length" if produced >= max_new else ("length" if len(held) + 2 > max_ctx else None))
        )
        if fin:
            lines.append(f"BDONE 0 {produced} {fin}")
            active = False
            return False
        return True

    held.append(toks[0])
    kept = 1
    t = h_picks[0]
    alive0 = record_one(t)
    wlen_ok1 = (wlen == 2) if buggy_strict_wlen2 else (wlen >= 2)
    if alive0 and wlen_ok1 and t == toks[1]:
        held.append(t)
        kept = 2
        t = h_picks[1]
        alive1 = record_one(t)
        if (True if buggy_skip_alive1 else alive1) and wlen >= 3 and t == toks[2]:
            held.append(t)
            kept = 3
            t = h_picks[2]
            record_one(t)
    return {
        "kept": kept,
        "next": t,
        "held": held,
        "produced": produced,
        "active": active,
        "lines": lines,
        "n_emitted": len(pe_toks),
    }


def serial_emit_oracle(
    toks: Sequence[int],
    wlen: int,
    h_picks: Sequence[int],
    eos_tok: int,
    max_new: int,
    max_ctx: int,
    held_init: Sequence[int],
    produced_init: int,
) -> Dict[str, object]:
    """Ground-truth step-by-step greedy decode oracle for a speculative window of length `wlen`."""
    held = list(held_init)
    produced = produced_init
    active = True
    lines: List[str] = []
    kept = 0
    nxt = -1
    for step in range(wlen):
        held.append(toks[step])
        kept = step + 1
        out_tok = h_picks[step]
        produced += 1
        lines.append(f"BT 0 {out_tok}")
        nxt = out_tok
        fin = (
            "stop"
            if out_tok == eos_tok
            else ("length" if produced >= max_new else ("length" if len(held) + 2 > max_ctx else None))
        )
        if fin:
            lines.append(f"BDONE 0 {produced} {fin}")
            active = False
            break
        if step + 1 >= wlen or out_tok != toks[step + 1]:
            break
    return {
        "kept": kept,
        "next": nxt,
        "held": held,
        "produced": produced,
        "active": active,
        "lines": lines,
        "n_emitted": kept,
    }


@dataclass
class PerSlotEma:
    """Reference Per-Slot EMA with hysteresis deadband [exit_th, enter_th]."""

    alpha: float = 0.20
    enter_th: float = 0.62
    exit_th: float = 0.52
    ema: float = 0.50
    want_wlen3: bool = False

    def observe(self, hit_rate: float, mode: int) -> bool:
        if mode == 0:
            self.want_wlen3 = False
            return False
        if mode == 2:
            self.want_wlen3 = True
            return True
        self.ema = (1.0 - self.alpha) * self.ema + self.alpha * hit_rate
        if not self.want_wlen3 and self.ema >= self.enter_th:
            self.want_wlen3 = True
        elif self.want_wlen3 and self.ema <= self.exit_th:
            self.want_wlen3 = False
        return self.want_wlen3


def sim_two_step_beat_pipeline(
    *,
    wlen3_active: bool,
    cur_want_wlen3: bool,
    nxt_wlen: int,
    g1_val: int,
    g2_val: int,
    can_step2: bool,
    kept_cur: int = 2,
    pos_old: int = 20,
    toks_cur: Tuple[int, int, int] = (10, 11, 12),
    sl_next: int = 13,
    buggy_dst2: bool = False,
    buggy_i1_clobber_ahead: bool = False,
    buggy_first2_skip_row1: bool = False,
    buggy_stage1_after_sync2: bool = False,
    buggy_no_cover2: bool = False,
) -> Dict[str, object]:
    """Simulate one B=2 Ring beat checking pick-slot races, timeline ordering, and blk.40 KV exactness."""
    events: List[str] = []
    # GPU1 picks memory: track writers before sync
    picks_writers: Dict[int, List[str]] = {i: [] for i in range(5)}
    picks_vals: List[int] = [-1] * 5
    # blk.40 KV exactness map: pos -> "EXACT" | "APPROX"
    blk40_kv: Dict[int, str] = {p: "EXACT" for p in range(pos_old)}
    # Prior beat's draft wrote pos_old using EXACT hn_[0], and (if prev was wlen=3) pos_old+1 using APPROX own
    blk40_kv[pos_old] = "EXACT"
    blk40_kv[pos_old + 1] = "APPROX"
    ahead_pos = pos_old
    ahead_tok = toks_cur[0]
    covered_until = pos_old + kept_cur

    # 1. keep_gpu1(cur, kept_cur) commits exact backbone hn_[1..kept_cur-1] into blk.40 KV
    first = 2 if buggy_first2_skip_row1 else (1 if (ahead_pos == pos_old and toks_cur[0] == ahead_tok) else 0)
    for j in range(first, kept_cur):
        blk40_kv[pos_old + j] = "EXACT"
    pos_after = pos_old + kept_cur
    ahead_pos = -1

    # Verify all committed positions [0 .. pos_after - 1] have EXACT blk.40 KV!
    approx_committed = [p for p in range(pos_after) if blk40_kv.get(p) != "EXACT"]

    dr_dst0 = 2 if buggy_dst2 else (3 if wlen3_active else 2)
    dr_dst1 = 4
    stage1_enqueued = False
    new_toks = [sl_next, 0, 0]
    new_wlen = 1

    def enqueue_stage1_nxt() -> None:
        nonlocal stage1_enqueued
        stage1_enqueued = True
        events.append("ENQ_STAGE1_NXT")
        for r in range(nxt_wlen):
            picks_writers[r].append("stage1_nxt")
            picks_vals[r] = 900 + r

    if wlen3_active and cur_want_wlen3:
        # Step 0 (i=0): exact hn_[0] -> blk.40 KV at pos_after
        covered_until = max(covered_until, pos_after + 1)
        blk40_kv[pos_after] = "EXACT"
        picks_writers[dr_dst0].append("draft_i0")
        picks_vals[dr_dst0] = g1_val
        ahead_pos = pos_after
        ahead_tok = sl_next
        events.append("ENQ_DRAFT_I0")

        # Overlap host work BEFORE 1st ev_dr sync
        events.append("KEEP_GPU0")
        events.append("FLUSH_STDOUT")
        events.append("PRELOAD_ROW0")

        events.append("SYNC_EV_DR_I0")
        g1 = picks_vals[dr_dst0]

        if g1 >= 0 and can_step2:
            if not buggy_no_cover2:
                covered_until = max(covered_until, pos_after + 2)
            # Step 1 (i=1): approx `own` -> blk.40 KV at pos_after + 1
            blk40_kv[pos_after + 1] = "APPROX"
            picks_writers[dr_dst1].append("draft_i1")
            picks_vals[dr_dst1] = g2_val
            if buggy_i1_clobber_ahead:
                ahead_pos = pos_after + 1
                ahead_tok = g1
            events.append("ENQ_DRAFT_I1")

            if not buggy_stage1_after_sync2:
                enqueue_stage1_nxt()

            events.append("SYNC_EV_DR_I1")
            g2 = picks_vals[dr_dst1]

            if buggy_stage1_after_sync2:
                enqueue_stage1_nxt()

            new_toks = [sl_next, g1, g2 if g2 >= 0 else 0]
            new_wlen = 3 if g2 >= 0 else 2
        else:
            enqueue_stage1_nxt()
            new_toks = [sl_next, g1 if g1 >= 0 else 0, 0]
            new_wlen = 2 if g1 >= 0 else 1
    else:
        # 1-step draft path (wlen <= 2)
        covered_until = max(covered_until, pos_after + 1)
        blk40_kv[pos_after] = "EXACT"
        picks_writers[dr_dst0].append("draft_i0")
        picks_vals[dr_dst0] = g1_val
        ahead_pos = pos_after
        ahead_tok = sl_next
        events.append("ENQ_DRAFT_I0")
        enqueue_stage1_nxt()
        events.append("KEEP_GPU0")
        events.append("FLUSH_STDOUT")
        events.append("PRELOAD_ROW0")
        events.append("SYNC_EV_DR_I0")
        g1 = picks_vals[dr_dst0]
        new_toks = [sl_next, g1 if g1 >= 0 else 0, 0]
        new_wlen = 2 if g1 >= 0 else 1

    events.append("ENQ_STAGE0_CUR")
    pick_races = {k: v for k, v in picks_writers.items() if len(v) > 1}
    need_cover = pos_after + 2 if (wlen3_active and cur_want_wlen3 and g1_val >= 0 and can_step2) else pos_after + 1
    return {
        "events": events,
        "pick_races": pick_races,
        "approx_committed": approx_committed,
        "ahead_pos": ahead_pos,
        "ahead_tok": ahead_tok,
        "expected_ahead_pos": pos_after,
        "expected_ahead_tok": sl_next,
        "stage1_enqueued": stage1_enqueued,
        "new_toks": tuple(new_toks),
        "new_wlen": new_wlen,
        "cover_ok": covered_until >= need_cover,
    }


# ============================================================================
# 4. Meta-QA Golden C++ Fixtures (3 Distinct Legal Styles) & 22 Adversarial Mutants
# ============================================================================

GOLDEN_STYLE_A = r"""
bool sym_pp_preload_stage0_row0(Engine* e0, int32_t tok0, int slot) {
    const size_t e_row = size_t(e0->n_embd_);
    const size_t r_row = size_t(e0->streams()) * e_row;
    float* h_r = gm::sym_pp_host_r(slot, 3u * r_row);
    long long* h_at = gm::sym_pp_host_at(0, slot, 6u);
    if (!h_r || !h_at) return false;
    return true;
}

bool sym_pp_window_stage0(Engine* e0, const int32_t* tokens, int t, float* host_pass_dst,
                          int slot = 0, int prev_slot = -1, float* snap_dst = nullptr, int snap_key = 0,
                          bool row0_preloaded = false) {
    if (row0_preloaded && t > 3) row0_preloaded = false;
    return true;
}

bool musa_sym_pp_bgen_mtp_tiktok(strata::poly::Engine& e0, void* session,
                                 SymSlotLayout* slots, const std::vector<int>& active_b,
                                 bool (*is_eos_fn)(const void*, int32_t)) noexcept {
    const int N = int(active_b.size());
    strata::poly::Engine* e1 = e0.next_.get();
    static const int b2_wlen3_mode = []() noexcept -> int {
        const char* v = std::getenv("HERD_MUSA_B2_WLEN3");
        if (!v || v[0] == '\0' || v[0] == '0') return 0;
        if (v[0] == '2') return 2;
        return (v[0] == '1') ? 1 : 0;
    }();
    const bool b2_wlen3_active =
        (b2_wlen3_mode != 0) && (N == 2) &&
        e0.opt_.window >= 3 && e1->opt_.window >= 3 &&
        (e0.rec_n_ == 0 || (e0.snap_ && e0.snap_places_ >= 2 && e0.step_snap_)) &&
        (e1->rec_n_ == 0 || (e1->snap_ && e1->snap_places_ >= 2 && e1->step_snap_)) &&
        e1->wlogits_rows_ >= 5 &&
        e0.card_rows() >= 3 * e0.n_used_ && e1->card_rows() >= 3 * e1->n_used_ &&
        sym_pp_can_take_pair(&e0, 3);

    struct TikMtpSlot {
        int b = 0;
        int seq = 0;
        int32_t toks[3] = {0, 0, 0};
        int wlen = 1;
        float* snap0 = nullptr;
        float* snap1 = nullptr;
        int snap_key = 0;
        float ema_acc = 0.50f;
        bool want_wlen3 = false;
    };

    std::vector<TikMtpSlot> S(static_cast<size_t>(N));
    for (int idx = 0; idx < N; ++idx) {
        const int s = active_b[size_t(idx)] + 1;
        S[size_t(idx)].seq = s;
        if (b2_wlen3_active) {
            S[size_t(idx)].snap0 = (e0.rec_n_ > 0) ? (idx == 0 ? e0.snap_ : e0.step_snap_) : nullptr;
            S[size_t(idx)].snap1 = (e1->rec_n_ > 0) ? (idx == 0 ? e1->snap_ : e1->step_snap_) : nullptr;
            S[size_t(idx)].snap_key = 0x200 + idx;
            S[size_t(idx)].want_wlen3 = (b2_wlen3_mode == 2);
        } else {
            S[size_t(idx)].snap0 = (e0.rec_n_ > 0) ? (e0.step_snap_ + size_t(s) * size_t(e0.rec_n_)) : nullptr;
            S[size_t(idx)].snap1 = (e1->rec_n_ > 0) ? (e1->step_snap_ + size_t(s) * size_t(e1->rec_n_)) : nullptr;
            S[size_t(idx)].snap_key = 0x100 + s;
        }
    }

    auto launch_draft_slot = [&](int idx, int dst_off, int host_slot, cudaEvent_t ev_mark,
                                 int split_blocks = 0, bool* gpu0_armed = nullptr,
                                 int step_i = 0, int32_t tok_override = -1) -> bool {
        const int32_t tok = (tok_override >= 0) ? tok_override : slots[S[size_t(idx)].b].next;
        e1->cover(e1->pos_ + step_i + 1);
        const bool fused_ok = (q4_1 && sym_pp_draft_step_fused_argmax(
            q4_1, tok, step_i, e1->d_picks_ + dst_off, e1->h_picks_ + dst_off,
            dst_off, host_slot, split_blocks));
        if (!fused_ok) e1->draft_step(tok, step_i);
        if (step_i == 0) {
            e1->ahead_pos_ = e1->pos_;
            e1->ahead_tok_ = tok;
        }
        if (ev_mark) (void)cudaEventRecord(ev_mark, st1);
        return true;
    };

    auto keep_gpu0 = [&](int idx, int kept) {
        if (kept < S[size_t(idx)].wlen) {
            if (e0.rec_n_ > 0 && S[size_t(idx)].snap0) {
                const float* src0 = S[size_t(idx)].snap0 + size_t(kept - 1) * size_t(e0.rec_n_);
                (void)cudaMemcpyAsync(e0.state_, src0, size_t(e0.rec_n_) * sizeof(float), cudaMemcpyDeviceToDevice, st0);
            }
            e0.on_keep_truncate(e0.pos_ + kept, kept, S[size_t(idx)].wlen);
        }
    };

    auto keep_gpu1 = [&](int idx, int kept) {
        if (kept < S[size_t(idx)].wlen) {
            if (e1->rec_n_ > 0 && S[size_t(idx)].snap1) {
                const float* src1 = S[size_t(idx)].snap1 + size_t(kept - 1) * size_t(e1->rec_n_);
                (void)cudaMemcpyAsync(e1->state_, src1, size_t(e1->rec_n_) * sizeof(float), cudaMemcpyDeviceToDevice, st1);
            }
            e1->on_keep_truncate(e1->pos_ + kept, kept, S[size_t(idx)].wlen);
        }
        if (e1->draft_) {
            const int first = (e1->ahead_pos_ == e1->pos_ && S[size_t(idx)].toks[0] == e1->ahead_tok_) ? 1 : 0;
            e1->draft_rows(S[size_t(idx)].toks, first, kept);
        }
    };

    struct PendingEmit {
        int b = 0;
        int n_toks = 0;
        int32_t toks[3] = {0, 0, 0};
        const char* fin = nullptr;
        bool flushed = true;
    };

    auto emit_mtp_slot = [&](int idx, int& out_kept, PendingEmit* deferred = nullptr) {
        auto record_one = [&](int32_t tok) -> bool { return tok != 0; };
        out_kept = 1;
        int32_t t = e1->h_picks_[0].token;
        const bool alive0 = record_one(t);
        if (alive0 && S[size_t(idx)].wlen >= 2 && t == S[size_t(idx)].toks[1]) {
            out_kept = 2;
            t = e1->h_picks_[1].token;
            const bool alive1 = record_one(t);
            if (alive1 && S[size_t(idx)].wlen >= 3 && t == S[size_t(idx)].toks[2]) {
                out_kept = 3;
                t = e1->h_picks_[2].token;
                (void)record_one(t);
            }
        }
        if (b2_wlen3_active && b2_wlen3_mode == 1 && S[size_t(idx)].wlen >= 2) {
            const float sample = float(out_kept - 1) / float(S[size_t(idx)].wlen - 1);
            S[size_t(idx)].ema_acc = 0.80f * S[size_t(idx)].ema_acc + 0.20f * sample;
            if (!S[size_t(idx)].want_wlen3 && S[size_t(idx)].ema_acc >= 0.62f) {
                S[size_t(idx)].want_wlen3 = true;
            } else if (S[size_t(idx)].want_wlen3 && S[size_t(idx)].ema_acc <= 0.52f) {
                S[size_t(idx)].want_wlen3 = false;
            }
        }
    };

    for (int beat = 0; beat < 10; ++beat) {
        if (N == 2) {
            const int dr_dst0 = b2_wlen3_active ? 3 : 2;
            const bool cur_use_wlen3 = b2_wlen3_active && (b2_wlen3_mode == 2 || S[size_t(cur)].want_wlen3);
            if (cur_use_wlen3) {
                keep_gpu1(cur, kept_cur);
                const bool has_dr0 = launch_draft_slot(cur, 3, mb_cur, ev_dr, 0, nullptr, 0, sl_cur.next);
                keep_gpu0(cur, kept_cur);
                flush_emitted_tokens(pending_emit);
                const bool row0_preloaded = sym_pp_preload_stage0_row0(&e0, sl_cur.next, mb_cur);
                int32_t g1 = -1;
                if (has_dr0) {
                    (void)cudaEventSynchronize(ev_dr);
                    g1 = e1->h_picks_[3].token;
                }
                bool has_dr1 = false;
                if (g1 >= 0) {
                    has_dr1 = launch_draft_slot(cur, 4, mb_cur, ev_dr, 0, nullptr, 1, g1);
                }
                const bool st1_nxt_ok = sym_pp_window_stage1(e1, S[size_t(nxt)].toks, S[size_t(nxt)].wlen, true, mb_nxt, 0, S[size_t(nxt)].snap1, S[size_t(nxt)].snap_key);
                int32_t g2 = -1;
                if (has_dr1) {
                    (void)cudaEventSynchronize(ev_dr);
                    g2 = e1->h_picks_[4].token;
                }
                (void)st1_nxt_ok;
                (void)row0_preloaded;
                S[size_t(cur)].toks[0] = sl_cur.next;
                S[size_t(cur)].toks[1] = (g1 >= 0) ? g1 : 0;
                S[size_t(cur)].toks[2] = (g2 >= 0) ? g2 : 0;
                S[size_t(cur)].wlen = (g1 >= 0) ? ((g2 >= 0) ? 3 : 2) : 1;
            } else {
                sym_pp_draft_rows1_step0_fused_argmax(
                    q4_1, S[size_t(cur)].toks[1], sl_cur.next,
                    e1->d_picks_ + dr_dst0, e1->h_picks_ + dr_dst0, dr_dst0, mb_cur, 0);
                const bool st1_nxt_ok = sym_pp_window_stage1(e1, S[size_t(nxt)].toks, S[size_t(nxt)].wlen, true, mb_nxt, 0, S[size_t(nxt)].snap1, S[size_t(nxt)].snap_key);
                keep_gpu0(cur, kept_cur);
                flush_emitted_tokens(pending_emit);
                sym_pp_preload_stage0_row0(&e0, sl_cur.next, mb_cur);
                (void)cudaEventSynchronize(ev_dr);
                const int32_t g_next = e1->h_picks_[dr_dst0].token;
                (void)st1_nxt_ok;
                (void)g_next;
            }
        }
    }
    return true;
}
"""

# Golden Style B: separate step2 helper, std::popcount rollback, explicit S[0]/S[1] assignment, external ema[2]
GOLDEN_STYLE_B = r"""
bool sym_pp_preload_stage0_row0(Engine* e0, int32_t tok0, int slot) {
    const size_t r_row = size_t(e0->streams()) * size_t(e0->n_embd_);
    float* h_r = gm::sym_pp_host_r(slot, r_row * 4u);
    long long* h_at = gm::sym_pp_host_at(0, slot, 8u);
    if (!h_r || !h_at) return false;
    return true;
}

bool sym_pp_window_stage0(Engine* e0, const int32_t* tokens, int t, float* host_pass_dst,
                          int slot = 0, int prev_slot = -1, float* snap_dst = nullptr, int snap_key = 0,
                          bool row0_preloaded = false) {
    // comment decoy: old code used if (row0_preloaded && t > 2)
    if (row0_preloaded && t >= 4) row0_preloaded = false;
    return true;
}

bool musa_sym_pp_bgen_mtp_tiktok(strata::poly::Engine& e0, void* session,
                                 SymSlotLayout* slots, const std::vector<int>& active_b,
                                 bool (*is_eos_fn)(const void*, int32_t)) noexcept {
    const int N = int(active_b.size());
    strata::poly::Engine* e1 = e0.next_.get();
    static const int wlen3_cfg = []() noexcept -> int {
        const char* v = std::getenv("HERD_MUSA_B2_WLEN3");
        if (!v || !v[0]) return 0;
        const int parsed = std::atoi(v);
        return (parsed == 1 || parsed == 2) ? parsed : 0;
    }();
    const bool dual_snap_ready =
        wlen3_cfg > 0 && N == 2 &&
        e0.opt_.window > 2 && e1->opt_.window > 2 &&
        e0.snap_ != nullptr && e1->snap_ != nullptr &&
        e0.snap_places_ > 1 && e1->snap_places_ > 1 &&
        e0.step_snap_ != nullptr && e1->step_snap_ != nullptr &&
        e1->wlogits_rows_ > 4 &&
        e0.card_rows() >= e0.n_used_ * 3 && e1->card_rows() >= e1->n_used_ * 3 &&
        sym_pp_can_take_pair(&e0, 3);

    struct TikMtpSlot {
        int b = 0;
        int seq = 0;
        int32_t toks[4] = {0, 0, 0, 0};
        int wlen = 1;
        float* snap0 = nullptr;
        float* snap1 = nullptr;
        int snap_key = 0;
    };

    float slot_ema[2] = {0.55f, 0.55f};
    bool slot_use3[2] = {wlen3_cfg == 2, wlen3_cfg == 2};

    std::vector<TikMtpSlot> S(static_cast<size_t>(N));
    if (dual_snap_ready) {
        S[0].snap0 = e0.snap_;
        S[0].snap1 = e1->snap_;
        S[0].snap_key = 0x200;
        S[1].snap0 = e0.step_snap_;
        S[1].snap1 = e1->step_snap_;
        S[1].snap_key = 0x201;
    }

    auto launch_draft_slot = [&](int idx, int dst_off, int host_slot, cudaEvent_t ev_mark) -> bool {
        e1->cover(e1->pos_ + 1);
        sym_pp_draft_step_fused_argmax(q4_1, slots[idx].next, 0, e1->d_picks_ + dst_off, e1->h_picks_ + dst_off, dst_off, host_slot, 0);
        e1->ahead_pos_ = e1->pos_;
        e1->ahead_tok_ = slots[idx].next;
        if (ev_mark) (void)cudaEventRecord(ev_mark, st1);
        return true;
    };

    auto launch_draft_step2 = [&](int idx, int32_t g1_tok, int dst_off, int host_slot, cudaEvent_t ev_mark) -> bool {
        e1->cover(e1->pos_ + 2);
        sym_pp_draft_step_fused_argmax(q4_1, g1_tok, 1, e1->d_picks_ + dst_off, e1->h_picks_ + dst_off, dst_off, host_slot, 0);
        // Deliberately DO NOT touch e1->ahead_pos_ or e1->ahead_tok_!
        if (ev_mark) (void)cudaEventRecord(ev_mark, st1);
        return true;
    };

    auto keep_gpu0 = [&](int idx, int kept) {
        if (kept < S[size_t(idx)].wlen) {
            const unsigned left = e0.snap_tokens(S[size_t(idx)].wlen) & ((1u << kept) - 1u);
            const size_t snap_slot = size_t(std::popcount(left) - 1);
            (void)cudaMemcpyAsync(e0.state_, S[size_t(idx)].snap0 + snap_slot * size_t(e0.rec_n_),
                                  size_t(e0.rec_n_) * sizeof(float), cudaMemcpyDeviceToDevice, st0);
            e0.on_keep_truncate(e0.pos_ + kept, kept, S[size_t(idx)].wlen);
        }
    };

    auto keep_gpu1 = [&](int idx, int kept) {
        if (kept < S[size_t(idx)].wlen) {
            const size_t snap_off = size_t(kept - 1) * size_t(e1->rec_n_);
            (void)cudaMemcpyAsync(e1->state_, S[size_t(idx)].snap1 + snap_off,
                                  size_t(e1->rec_n_) * sizeof(float), cudaMemcpyDeviceToDevice, st1);
            e1->on_keep_truncate(e1->pos_ + kept, kept, S[size_t(idx)].wlen);
        }
        const int first = (e1->ahead_pos_ == e1->pos_ && S[size_t(idx)].toks[0] == e1->ahead_tok_) ? 1 : 0;
        e1->draft_rows(S[size_t(idx)].toks, first, kept);
    };

    struct PendingEmit {
        int b = 0;
        int n_toks = 0;
        int32_t toks[4] = {0, 0, 0, 0};
        bool flushed = true;
    };

    auto emit_mtp_slot = [&](int idx, int& out_kept, PendingEmit* deferred = nullptr) {
        auto record_one = [&](int32_t tok) -> bool { return tok > 0; };
        out_kept = 1;
        int32_t t = e1->h_picks_[0].token;
        bool alive0 = record_one(t);
        if (alive0 && S[size_t(idx)].wlen > 1 && t == S[size_t(idx)].toks[1]) {
            out_kept = 2;
            t = e1->h_picks_[1].token;
            bool alive1 = record_one(t);
            if (alive1 && S[size_t(idx)].wlen == 3 && t == S[size_t(idx)].toks[2]) {
                out_kept = 3;
                t = e1->h_picks_[2].token;
                (void)record_one(t);
            }
        }
        if (dual_snap_ready && wlen3_cfg == 1 && S[size_t(idx)].wlen >= 2) {
            const float obs = (out_kept >= 2) ? 1.0f : 0.0f;
            slot_ema[idx] = 0.85f * slot_ema[idx] + 0.15f * obs;
            if (slot_ema[idx] >= 0.65f) slot_use3[idx] = true;
            else if (slot_ema[idx] <= 0.50f) slot_use3[idx] = false;
        }
    };

    if (N == 2) {
        const bool try_drw2 = !dual_snap_ready && kept_cur == 2;
        if (dual_snap_ready && (wlen3_cfg == 2 || slot_use3[cur])) {
            keep_gpu1(cur, kept_cur);
            launch_draft_slot(cur, 3, mb_cur, ev_dr);
            keep_gpu0(cur, kept_cur);
            flush_emitted_tokens(pending_emit);
            sym_pp_preload_stage0_row0(&e0, sl_cur.next, mb_cur);
            (void)cudaEventSynchronize(ev_dr);
            const int32_t g1 = e1->h_picks_[3].token;
            launch_draft_step2(cur, g1, 4, mb_cur, ev_dr);
            sym_pp_window_stage1(e1, S[size_t(nxt)].toks, S[size_t(nxt)].wlen, true, mb_nxt, 0, S[size_t(nxt)].snap1, S[size_t(nxt)].snap_key);
            (void)cudaEventSynchronize(ev_dr);
            const int32_t g2 = e1->h_picks_[4].token;
            (void)g2;
        } else if (try_drw2) {
            sym_pp_draft_rows1_step0_fused_argmax(q4_1, S[size_t(cur)].toks[1], sl_cur.next, e1->d_picks_ + 2, e1->h_picks_ + 2, 2, mb_cur, 0);
            sym_pp_window_stage1(e1, S[size_t(nxt)].toks, S[size_t(nxt)].wlen, true, mb_nxt, 0, S[size_t(nxt)].snap1, S[size_t(nxt)].snap_key);
            (void)cudaEventSynchronize(ev_dr);
        }
    }
    return true;
}
"""

# Golden Style C: 3*2u h_at, ternary dr_dst0 for both DRW2 and 1-step fallback, comment decoys
GOLDEN_STYLE_C = GOLDEN_STYLE_A.replace(
    "gm::sym_pp_host_at(0, slot, 6u)",
    "/* decoy: 4u */ gm::sym_pp_host_at(0, slot, 3u * 2u)",
).replace(
    "const int dr_dst0 = b2_wlen3_active ? 3 : 2;",
    "// decoy: d_picks_ + 2\n            const int dr_dst0 = b2_wlen3_active ? 3 : 2;",
)

# Golden Style D: inverted `if (!want_wlen3_cur) { 1-step } else { 2-step }` with `dr0_dst`/`kDr1Dst`/`launch_draft_slot_step`
GOLDEN_STYLE_D = r"""
bool sym_pp_preload_stage0_row0(Engine* e0, int32_t tok0, int slot) {
    const size_t r_row = size_t(e0->streams()) * size_t(e0->n_embd_);
    float* h_r = gm::sym_pp_host_r(slot, 3u * r_row);
    long long* h_at = gm::sym_pp_host_at(0, slot, 6u);
    return h_r && h_at;
}

bool sym_pp_window_stage0(Engine* e0, const int32_t* tokens, int t, float* host_pass_dst,
                          int slot = 0, int prev_slot = -1, float* snap_dst = nullptr, int snap_key = 0,
                          bool row0_preloaded = false) {
    if (row0_preloaded && t > 3) row0_preloaded = false;
    return true;
}

bool musa_sym_pp_bgen_mtp_tiktok(strata::poly::Engine& e0, void* session,
                                 SymSlotLayout* slots, const std::vector<int>& active_b,
                                 bool (*is_eos_fn)(const void*, int32_t)) noexcept {
    const int N = int(active_b.size());
    strata::poly::Engine* e1 = e0.next_.get();
    static const int b2_wlen3_mode = [] {
        const char* v = std::getenv("HERD_MUSA_B2_WLEN3");
        if (!v || v[0] == '\0' || v[0] == '0') return 0;
        if (v[0] == '2') return 2;
        return 1;
    }();
    const bool b2_wlen3_ready =
        (b2_wlen3_mode > 0) && (N == 2) &&
        (e0.opt_.window >= 3) && (e1->opt_.window >= 3) &&
        (e0.rec_n_ == 0 || (e0.snap_ && e0.snap_places_ >= 2 && e0.step_snap_)) &&
        (e1->rec_n_ == 0 || (e1->snap_ && e1->snap_places_ >= 2 && e1->step_snap_)) &&
        (e1->wlogits_rows_ >= 5) &&
        (e0.card_rows() >= 3 * e0.n_used_) && (e1->card_rows() >= 3 * e1->n_used_) &&
        sym_pp_can_take_pair(&e0, 3);
    const int dr0_dst = b2_wlen3_ready ? 3 : 2;
    constexpr int kDr1Dst = 4;

    struct TikMtpSlot {
        int b = 0;
        int seq = 0;
        int32_t toks[3] = {0, 0, 0};
        int wlen = 1;
        float* snap0 = nullptr;
        float* snap1 = nullptr;
        int snap_key = 0;
        float ema_acc = 0.50f;
        bool use_wlen3 = false;
    };

    std::vector<TikMtpSlot> S(static_cast<size_t>(N));
    for (int idx = 0; idx < N; ++idx) {
        if (b2_wlen3_ready) {
            S[size_t(idx)].snap0 = (e0.rec_n_ > 0) ? ((idx == 0) ? e0.snap_ : e0.step_snap_) : nullptr;
            S[size_t(idx)].snap1 = (e1->rec_n_ > 0) ? ((idx == 0) ? e1->snap_ : e1->step_snap_) : nullptr;
            S[size_t(idx)].snap_key = 0x200 + idx;
            S[size_t(idx)].use_wlen3 = (b2_wlen3_mode >= 2);
        }
    }

    auto launch_draft_slot_step = [&](int idx, int32_t tok, int step_i, int dst_off, int host_slot, cudaEvent_t ev_mark) -> bool {
        e1->cover(e1->pos_ + step_i + 1);
        sym_pp_draft_step_fused_argmax(q4_1, tok, step_i, e1->d_picks_ + dst_off, e1->h_picks_ + dst_off, dst_off, host_slot, 0);
        if (step_i == 0) {
            e1->ahead_pos_ = e1->pos_;
            e1->ahead_tok_ = tok;
        }
        if (ev_mark) (void)cudaEventRecord(ev_mark, st1);
        return true;
    };

    auto keep_gpu0 = [&](int idx, int kept) {
        if (kept < S[size_t(idx)].wlen) {
            const float* src = S[size_t(idx)].snap0 + size_t(kept - 1) * size_t(e0.rec_n_);
            (void)cudaMemcpyAsync(e0.state_, src, size_t(e0.rec_n_) * sizeof(float), cudaMemcpyDeviceToDevice, st0);
            e0.on_keep_truncate(e0.pos_ + kept, kept, S[size_t(idx)].wlen);
        }
    };
    auto keep_gpu1 = [&](int idx, int kept) {
        if (kept < S[size_t(idx)].wlen) {
            const float* src = S[size_t(idx)].snap1 + size_t(kept - 1) * size_t(e1->rec_n_);
            (void)cudaMemcpyAsync(e1->state_, src, size_t(e1->rec_n_) * sizeof(float), cudaMemcpyDeviceToDevice, st1);
            e1->on_keep_truncate(e1->pos_ + kept, kept, S[size_t(idx)].wlen);
        }
        const int first = (e1->ahead_pos_ == e1->pos_ && S[size_t(idx)].toks[0] == e1->ahead_tok_) ? 1 : 0;
        e1->draft_rows(S[size_t(idx)].toks, first, kept);
    };

    struct PendingEmit {
        int b = 0;
        int n_toks = 0;
        int32_t toks[3] = {0, 0, 0};
        bool flushed = true;
    };

    auto emit_mtp_slot = [&](int idx, int& out_kept, PendingEmit* deferred = nullptr) {
        auto record_one = [&](int32_t tok) -> bool { return tok != 0; };
        auto& st = S[size_t(idx)];
        out_kept = 1;
        int32_t t = e1->h_picks_[0].token;
        const bool alive0 = record_one(t);
        if (alive0 && st.wlen >= 2 && t == st.toks[1]) {
            out_kept = 2;
            t = e1->h_picks_[1].token;
            const bool alive1 = record_one(t);
            if (alive1 && st.wlen >= 3 && t == st.toks[2]) {
                out_kept = 3;
                t = e1->h_picks_[2].token;
                (void)record_one(t);
            }
        }
        if (b2_wlen3_ready && st.wlen >= 2) {
            st.ema_acc = 0.8f * st.ema_acc + 0.2f * float(out_kept - 1);
            if (b2_wlen3_mode >= 2) st.use_wlen3 = true;
            else if (!st.use_wlen3 && st.ema_acc >= 0.62f) st.use_wlen3 = true;
            else if (st.use_wlen3 && st.ema_acc < 0.52f) st.use_wlen3 = false;
        }
    };

    if (N == 2) {
        const bool want_wlen3_cur = b2_wlen3_ready && S[size_t(cur)].use_wlen3;
        if (!want_wlen3_cur) {
            sym_pp_draft_rows1_step0_fused_argmax(q4_1, S[size_t(cur)].toks[1], sl_cur.next, e1->d_picks_ + dr0_dst, e1->h_picks_ + dr0_dst, dr0_dst, mb_cur, 0);
            sym_pp_window_stage1(e1, S[size_t(nxt)].toks, S[size_t(nxt)].wlen, true, mb_nxt, 0, S[size_t(nxt)].snap1, S[size_t(nxt)].snap_key);
            keep_gpu0(cur, kept_cur);
            flush_emitted_tokens(pending_emit);
            sym_pp_preload_stage0_row0(&e0, sl_cur.next, mb_cur);
            (void)cudaEventSynchronize(ev_dr);
            const int32_t g1 = e1->h_picks_[dr0_dst].token;
            (void)g1;
        } else {
            keep_gpu1(cur, kept_cur);
            launch_draft_slot_step(cur, sl_cur.next, 0, dr0_dst, mb_cur, ev_dr);
            keep_gpu0(cur, kept_cur);
            flush_emitted_tokens(pending_emit);
            sym_pp_preload_stage0_row0(&e0, sl_cur.next, mb_cur);
            (void)cudaEventSynchronize(ev_dr);
            const int32_t g1 = e1->h_picks_[dr0_dst].token;
            launch_draft_slot_step(cur, g1, 1, kDr1Dst, mb_cur, ev_dr);
            sym_pp_window_stage1(e1, S[size_t(nxt)].toks, S[size_t(nxt)].wlen, true, mb_nxt, 0, S[size_t(nxt)].snap1, S[size_t(nxt)].snap_key);
            (void)cudaEventSynchronize(ev_dr);
            const int32_t g2 = e1->h_picks_[kDr1Dst].token;
            (void)g2;
        }
    }
    return true;
}
"""


def make_mutants() -> List[Tuple[str, str, str]]:
    """Return 26 targeted single-fault mutants `(id, expected_req_prefix, mutated_cpp)`."""
    base = GOLDEN_STYLE_A
    mutants: List[Tuple[str, str, str]] = [
        # R01 mutants
        ("M01_PRELOAD_HR_2U", "R01_", base.replace("3u * r_row", "2u * r_row")),
        ("M02_PRELOAD_HAT_4U", "R01_", base.replace("sym_pp_host_at(0, slot, 6u)", "sym_pp_host_at(0, slot, 4u)")),
        ("M03_STAGE0_T_GT_2", "R01_", base.replace("if (row0_preloaded && t > 3)", "if (row0_preloaded && t > 2)")),
        # R02 mutants
        (
            "M04_ENV_DEFAULT_ON",
            "R02_",
            base.replace(
                "if (!v || v[0] == '\\0' || v[0] == '0') return 0;",
                "if (!v || !v[0]) return 1;\n        if (v[0] == '0') return 0;",
            ),
        ),
        (
            "M05_ENV_NO_TRISTATE",
            "R02_",
            base.replace("if (v[0] == '2') return 2;\n        return (v[0] == '1') ? 1 : 0;", "return v[0] == '1' ? 1 : 0;").replace(
                "b2_wlen3_mode == 2", "b2_wlen3_mode == 1"
            ),
        ),
        ("M06_MISSING_SNAP_PLACES_GUARD", "R02_", base.replace("e0.snap_places_ >= 2 && ", "")),
        ("M07_MISSING_WLOGITS_5_GUARD", "R02_", base.replace("e1->wlogits_rows_ >= 5 &&", "e1->wlogits_rows_ >= 3 &&")),
        ("M08_MISSING_CAN_TAKE_PAIR3", "R02_", base.replace("sym_pp_can_take_pair(&e0, 3)", "sym_pp_can_take_pair(&e0, 2)")),
        (
            "M09_EXTRA_CUDAMALLOC_VRAM",
            "R02_",
            base.replace(
                "S[size_t(idx)].snap_key = 0x200 + idx;",
                "cudaMalloc(&S[size_t(idx)].snap0, 64);\n            S[size_t(idx)].snap_key = 0x200 + idx;",
            ),
        ),
        (
            "M10_S1_STEP_SNAP_OOB_OFFSET",
            "R02_",
            base.replace(
                "(idx == 0 ? e0.snap_ : e0.step_snap_)",
                "(idx == 0 ? e0.snap_ : e0.step_snap_ + size_t(s) * size_t(e0.rec_n_))",
            ),
        ),
        ("M11_SNAP_KEY_COLLISION_0X100", "R02_", base.replace("0x200 + idx", "0x100 + s")),
        # R03 mutants
        ("M12_TIKSLOT_TOKS_CAP2", "R03_", base.replace("int32_t toks[3] = {0, 0, 0};", "int32_t toks[2] = {0, 0};", 1)),
        (
            "M13_KEEP0_SNAP_NO_OFFSET",
            "R03_",
            base.replace(
                "const float* src0 = S[size_t(idx)].snap0 + size_t(kept - 1) * size_t(e0.rec_n_);",
                "const float* src0 = S[size_t(idx)].snap0;",
            ),
        ),
        (
            "M14_KEEP1_TRUNC_HARDCODE_POS1",
            "R03_",
            base.replace("e1->on_keep_truncate(e1->pos_ + kept, kept,", "e1->on_keep_truncate(e1->pos_ + 1, kept,"),
        ),
        # R04 mutants
        (
            "M15_PENDING_EMIT_TOKS_CAP2",
            "R04_",
            base[: base.find("struct PendingEmit")]
            + base[base.find("struct PendingEmit") :].replace("int32_t toks[3] = {0, 0, 0};", "int32_t toks[2] = {0, 0};", 1),
        ),
        (
            "M16_EMIT_STRICT_WLEN_EQ_2",
            "R04_",
            base.replace("S[size_t(idx)].wlen >= 2 && t == S[size_t(idx)].toks[1]", "S[size_t(idx)].wlen == 2 && t == S[size_t(idx)].toks[1]"),
        ),
        (
            "M17_EMIT_MISSING_ALIVE1_GUARD",
            "R04_",
            base.replace("const bool alive1 = record_one(t);\n            if (alive1 &&", "(void)record_one(t);\n            if ("),
        ),
        (
            "M18_MISSING_EMA_HYSTERESIS",
            "R04_",
            base.replace("S[size_t(idx)].ema_acc <= 0.52f", "S[size_t(idx)].ema_acc < 0.62f"),
        ),
        # R05 mutants
        (
            "M19_DRAFT_I0_CLOBBER_PICK2",
            "R05_",
            base.replace("launch_draft_slot(cur, 3, mb_cur", "launch_draft_slot(cur, 2, mb_cur")
            .replace("e1->h_picks_[3].token", "e1->h_picks_[2].token")
            .replace("const int dr_dst0 = b2_wlen3_active ? 3 : 2;", "const int dr_dst0 = 2;"),
        ),
        (
            "M20_I1_CLOBBERS_AHEAD_POS",
            "R05_",
            base.replace(
                "if (step_i == 0) {\n            e1->ahead_pos_ = e1->pos_;\n            e1->ahead_tok_ = tok;\n        }",
                "e1->ahead_pos_ = e1->pos_;\n        e1->ahead_tok_ = tok;",
            ),
        ),
        (
            "M21_STAGE1_AFTER_SECOND_SYNC",
            "R05_",
            base.replace(
                """                const bool st1_nxt_ok = sym_pp_window_stage1(e1, S[size_t(nxt)].toks, S[size_t(nxt)].wlen, true, mb_nxt, 0, S[size_t(nxt)].snap1, S[size_t(nxt)].snap_key);
                int32_t g2 = -1;
                if (has_dr1) {
                    (void)cudaEventSynchronize(ev_dr);
                    g2 = e1->h_picks_[4].token;
                }""",
                """                int32_t g2 = -1;
                if (has_dr1) {
                    (void)cudaEventSynchronize(ev_dr);
                    g2 = e1->h_picks_[4].token;
                }
                const bool st1_nxt_ok = sym_pp_window_stage1(e1, S[size_t(nxt)].toks, S[size_t(nxt)].wlen, true, mb_nxt, 0, S[size_t(nxt)].snap1, S[size_t(nxt)].snap_key);""",
            ),
        ),
        (
            "M22_OVERLAP_AFTER_FIRST_SYNC",
            "R05_",
            base.replace(
                """                keep_gpu0(cur, kept_cur);
                flush_emitted_tokens(pending_emit);
                const bool row0_preloaded = sym_pp_preload_stage0_row0(&e0, sl_cur.next, mb_cur);
                int32_t g1 = -1;
                if (has_dr0) {
                    (void)cudaEventSynchronize(ev_dr);
                    g1 = e1->h_picks_[3].token;
                }""",
                """                int32_t g1 = -1;
                if (has_dr0) {
                    (void)cudaEventSynchronize(ev_dr);
                    g1 = e1->h_picks_[3].token;
                }
                keep_gpu0(cur, kept_cur);
                flush_emitted_tokens(pending_emit);
                const bool row0_preloaded = sym_pp_preload_stage0_row0(&e0, sl_cur.next, mb_cur);""",
            ),
        ),
        (
            "M23_STEP1_HARDCODE_COVER_POS1",
            "R05_",
            base.replace("e1->cover(e1->pos_ + step_i + 1);", "e1->cover(e1->pos_ + 1);"),
        ),
        (
            "M24_DRW2_HARDCODE_DST2_UNDER_WLEN3",
            "R05_",
            base.replace(
                "e1->d_picks_ + dr_dst0, e1->h_picks_ + dr_dst0, dr_dst0",
                "e1->d_picks_ + 2, e1->h_picks_ + 2, 2",
            ),
        ),
        (
            "M25_KEEP1_FIRST2_CORRUPTS_KV",
            "R05_",
            base.replace("? 1 : 0;", "? 2 : 0;"),
        ),
        (
            "M26_STAGE1_BEFORE_I1_LAUNCH",
            "R05_",
            base.replace(
                """                bool has_dr1 = false;
                if (g1 >= 0) {
                    has_dr1 = launch_draft_slot(cur, 4, mb_cur, ev_dr, 0, nullptr, 1, g1);
                }
                const bool st1_nxt_ok = sym_pp_window_stage1(e1, S[size_t(nxt)].toks, S[size_t(nxt)].wlen, true, mb_nxt, 0, S[size_t(nxt)].snap1, S[size_t(nxt)].snap_key);""",
                """                const bool st1_nxt_ok = sym_pp_window_stage1(e1, S[size_t(nxt)].toks, S[size_t(nxt)].wlen, true, mb_nxt, 0, S[size_t(nxt)].snap1, S[size_t(nxt)].snap_key);
                bool has_dr1 = false;
                if (g1 >= 0) {
                    has_dr1 = launch_draft_slot(cur, 4, mb_cur, ev_dr, 0, nullptr, 1, g1);
                }""",
            ),
        ),
    ]
    return mutants


# ============================================================================
# 5. Unittest Suite (Table-Driven CCT + Counterexamples + Meta-QA + Live Audit)
# ============================================================================

class TestWaveM10FB2Wlen3Mtp(unittest.TestCase):
    def test_01_cct_r01_preload_and_r02_dual_snap_matrix(self) -> None:
        """CCT for R01 (realloc-clobber witness) & R02 (16-row guard/mapping matrix + OOB witness)."""
        # --- R01: Table-driven preload x stage0 interaction ---
        r01_table = [
            # (case_id, t, pre_r, pre_at, max_t, exp_exact, exp_reallocs)
            ("WLEN2_BASELINE", 2, 3, 6, 3, True, 0),
            ("WLEN3_FIXED", 3, 3, 6, 3, True, 0),
            ("WLEN4_SAFE_FALLBACK", 4, 3, 6, 3, True, 2),
            ("BUG_PRELOAD_2U_CLOBBERS_ROW0", 3, 2, 6, 3, False, 1),
            ("BUG_PRELOAD_4U_CLOBBERS_AT0", 3, 3, 4, 3, False, 1),
        ]
        for cid, t, pre_r, pre_at, max_t, exp_exact, exp_reallocs in r01_table:
            with self.subTest(r01=cid):
                hr, hat, reallocs = sim_preload_and_stage0(t, pre_r, pre_at, max_t)
                exp_hr = [(100 + i) * 10 + (50 + i) for i in range(t)]
                exp_hat = [x for i in range(t) for x in (50 + i, (50 + i) // 4)]
                self.assertEqual(reallocs, exp_reallocs)
                if exp_exact:
                    self.assertEqual(hr, exp_hr)
                    self.assertEqual(hat, exp_hat)
                else:
                    # Constructive witness: realloc clobbered row 0 with uninitialized -999!
                    self.assertTrue(hr[0] == -999 or hat[0] == -999, f"{cid} must witness clobber")

        # --- R02: 16-row CCT precondition & 0-VRAM dual-snap matrix ---
        base_kw = dict(
            env="1",
            n_slots=2,
            opt_window=8,
            snap_places=3,
            has_snap=True,
            has_step_snap=True,
            batch=2,
            wlogits_rows=8,
            card_rows_ok=True,
            can_take_pair3=True,
        )
        r02_rows = [
            ("DEFAULT_UNSET_OFF", {"env": None}, 0, False),
            ("EXPLICIT_0_OFF", {"env": "0"}, 0, False),
            ("INVALID_ENV_OFF", {"env": "9"}, 0, False),
            ("MODE1_EMA_ALL_OK", {"env": "1"}, 1, True),
            ("MODE2_FORCE_ALL_OK", {"env": "2"}, 2, True),
            ("TIGHT_BOUNDARY_OK", {"env": "2", "opt_window": 3, "snap_places": 2, "batch": 1, "wlogits_rows": 5}, 2, True),
            ("FAIL_N3_RING", {"n_slots": 3}, 1, False),
            ("FAIL_WINDOW_2", {"opt_window": 2}, 1, False),
            ("FAIL_SNAP_PLACES_1", {"snap_places": 1}, 1, False),
            ("FAIL_NULL_SNAP", {"has_snap": False}, 1, False),
            ("FAIL_NULL_STEP_SNAP", {"has_step_snap": False}, 1, False),
            ("FAIL_WLOGITS_4", {"wlogits_rows": 4}, 1, False),
            ("FAIL_CARD_ROWS", {"card_rows_ok": False}, 1, False),
            ("FAIL_CAN_TAKE_PAIR3", {"can_take_pair3": False}, 1, False),
            ("FAIL_MULTI_MODE2_W2_WLOG4", {"env": "2", "opt_window": 2, "wlogits_rows": 4}, 2, False),
            ("MODE1_BATCH2_DISJOINT", {"env": "1", "batch": 2, "snap_places": 2}, 1, True),
        ]
        for cid, overrides, exp_mode, exp_active in r02_rows:
            with self.subTest(r02=cid):
                kw = dict(base_kw)
                kw.update(overrides)
                res = sim_dual_snap_init(DualSnapConfig(**kw))
                self.assertEqual(res["mode"], exp_mode)
                self.assertEqual(res["active"], exp_active)
                self.assertEqual(res["extra_vram_bytes"], 0)
                self.assertFalse(res["oob"])
                if exp_active:
                    # Distinct physical backing buffers + distinct graph cache keys
                    self.assertNotEqual(res["s0_range"][0], res["s1_range"][0])
                    self.assertEqual(res["keys"], (0x200, 0x201))
                else:
                    self.assertEqual(res["keys"], (0x101, 0x102))

        # Constructive OOB witness: S[1] = step_snap_ + s*rec_n_ (s=2, batch=2 => cap=3, writes [2..4) OOB!)
        buggy_res = sim_dual_snap_init(DualSnapConfig(**base_kw), buggy_s1_offset=True)
        self.assertTrue(buggy_res["oob"], "Buggy S[1]=step_snap_+s*rec_n_ must overflow step_snap_[3]")

    def test_02_cct_r03_dual_point_rollback_and_truncate(self) -> None:
        """Full 6-row (wlen in 1..3) x (kept in 1..wlen) rollback & truncate CCT + 3 bug witnesses."""
        expected_table = [
            # (wlen, kept, exp_copy_slot, exp_trunc)
            (1, 1, None, None),
            (2, 1, 0, (101, 1, 2)),
            (2, 2, None, None),
            (3, 1, 0, (101, 1, 3)),
            (3, 2, 1, (102, 2, 3)),
            (3, 3, None, None),
        ]
        for wlen, kept, exp_slot, exp_trunc in expected_table:
            with self.subTest(wlen=wlen, kept=kept):
                res = sim_dual_point_rollback(wlen, kept, pos0=100)
                for gpu in ("gpu0", "gpu1"):
                    g = res[gpu]
                    self.assertEqual(g["final_state"], g["expected_state"])
                    self.assertEqual(g["copy_slot"], exp_slot)
                    self.assertEqual(g["trunc_call"], exp_trunc)
                    self.assertEqual(g["final_pos"], 100 + kept)

        # 3 adversarial witnesses specifically exposed by (wlen=3, kept=2)
        b_snap0 = sim_dual_point_rollback(3, 2, pos0=100, buggy_snap_offset0=True)
        self.assertNotEqual(b_snap0["gpu0"]["final_state"], b_snap0["gpu0"]["expected_state"])
        b_trunc1 = sim_dual_point_rollback(3, 2, pos0=100, buggy_trunc_pos1=True)
        self.assertEqual(b_trunc1["gpu0"]["trunc_call"], (101, 2, 3))  # Wrong: truncates kept token at pos+1!
        b_gpu1 = sim_dual_point_rollback(3, 2, pos0=100, buggy_gpu1_only_old=True)
        self.assertEqual(b_gpu1["gpu0"]["final_state"], b_gpu1["gpu0"]["expected_state"])
        self.assertNotEqual(b_gpu1["gpu1"]["final_state"], b_gpu1["gpu1"]["expected_state"])

    def test_03_cct_r04_emit_wlen3_and_ema_hysteresis(self) -> None:
        """18-row emit_mtp_slot CCT vs serial oracle + PendingEmit overflow witness + Per-Slot EMA hysteresis."""
        EOS = 99
        # (case_id, toks, wlen, h_picks, max_new, max_ctx, held_len, prod_init, exp_kept, exp_active)
        emit_rows = [
            ("W1_NORMAL", (10, 0, 0), 1, (20, 0, 0), 10, 64, 5, 0, 1, True),
            ("W1_EOS", (10, 0, 0), 1, (EOS, 0, 0), 10, 64, 5, 0, 1, False),
            ("W2_MISS", (10, 11, 0), 2, (20, 21, 0), 10, 64, 5, 0, 1, True),
            ("W2_HIT", (10, 11, 0), 2, (11, 22, 0), 10, 64, 5, 0, 2, True),
            ("W2_HIT_T1_EOS", (10, 11, 0), 2, (11, EOS, 0), 10, 64, 5, 0, 2, False),
            ("W2_T0_MAXNEW_STOP", (10, 11, 0), 2, (11, 22, 0), 1, 64, 5, 0, 1, False),
            ("W3_MISS0", (10, 11, 12), 3, (20, 21, 22), 10, 64, 5, 0, 1, True),
            ("W3_HIT1_MISS2", (10, 11, 12), 3, (11, 30, 31), 10, 64, 5, 0, 2, True),
            ("W3_HIT1_HIT2_FULL3", (10, 11, 12), 3, (11, 12, 33), 10, 64, 5, 0, 3, True),
            ("W3_T0_EOS_NO_T1_T2", (10, EOS, 12), 3, (EOS, 12, 33), 10, 64, 5, 0, 1, False),
            ("W3_T1_EOS_NO_T2", (10, 11, EOS), 3, (11, EOS, 33), 10, 64, 5, 0, 2, False),
            ("W3_T2_EOS_STOP", (10, 11, 12), 3, (11, 12, EOS), 10, 64, 5, 0, 3, False),
            ("W3_T0_MAXNEW1", (10, 11, 12), 3, (11, 12, 33), 1, 64, 5, 0, 1, False),
            ("W3_T1_MAXNEW2", (10, 11, 12), 3, (11, 12, 33), 2, 64, 5, 0, 2, False),
            ("W3_T2_MAXNEW3", (10, 11, 12), 3, (11, 12, 33), 3, 64, 5, 0, 3, False),
            ("W3_T0_MAXCTX", (10, 11, 12), 3, (11, 12, 33), 10, 7, 5, 0, 1, False),
            ("W3_T1_MAXCTX", (10, 11, 12), 3, (11, 12, 33), 10, 8, 5, 0, 2, False),
            ("W3_T2_MAXCTX", (10, 11, 12), 3, (11, 12, 33), 10, 9, 5, 0, 3, False),
        ]
        for cid, toks, wlen, picks, max_new, max_ctx, hlen, pinit, exp_kept, exp_active in emit_rows:
            with self.subTest(emit=cid):
                held0 = list(range(1, 1 + hlen))
                got = sim_emit_mtp_slot(toks, wlen, picks, EOS, max_new, max_ctx, held0, pinit)
                oracle = serial_emit_oracle(toks, wlen, picks, EOS, max_new, max_ctx, held0, pinit)
                self.assertEqual(got, oracle)
                self.assertEqual(got["kept"], exp_kept)
                self.assertEqual(got["active"], exp_active)
                self.assertLessEqual(got["n_emitted"], 3)

        # Adversarial counterexamples on R04
        with self.assertRaises(IndexError):
            sim_emit_mtp_slot((10, 11, 12), 3, (11, 12, 33), EOS, 10, 64, [1], 0, buggy_toks_cap2=True)
        bad_eq2 = sim_emit_mtp_slot((10, 11, 12), 3, (11, 12, 33), EOS, 10, 64, [1], 0, buggy_strict_wlen2=True)
        self.assertEqual(bad_eq2["kept"], 1, "Strict wlen==2 bug silently drops all wlen==3 hits!")
        bad_alive1 = sim_emit_mtp_slot((10, 11, 12), 3, (11, 12, 33), EOS, 2, 64, [1], 0, buggy_skip_alive1=True)
        self.assertEqual(bad_alive1["kept"], 3, "Missing alive1 guard illegally emits 3rd token past max_new=2!")

        # Per-Slot EMA hysteresis state machine
        slot0 = PerSlotEma()
        slot1 = PerSlotEma()
        # Independent slots: slot0 high accept (0.85) upgrades to wlen=3; slot1 low accept (0.30) stays wlen=2
        for _ in range(8):
            slot0.observe(0.85, mode=1)
            slot1.observe(0.30, mode=1)
        self.assertTrue(slot0.want_wlen3)
        self.assertFalse(slot1.want_wlen3)
        # Deadband stability [0.52, 0.62]: hovering around 0.57 causes 0 oscillation on slot0 (stays True)
        slot0.ema = 0.58
        for rate in (0.55, 0.60, 0.54, 0.59, 0.56, 0.58):
            self.assertTrue(slot0.observe(rate, mode=1))
        # Drop to low accept (0.20) demotes slot0 cleanly back to wlen=2
        for _ in range(6):
            slot0.observe(0.20, mode=1)
        self.assertFalse(slot0.want_wlen3)
        # Deadband stability from False: hovering around 0.57 stays False (no thrashing)
        slot0.ema = 0.56
        for rate in (0.58, 0.54, 0.60, 0.55, 0.59):
            self.assertFalse(slot0.observe(rate, mode=1))
        # Mode 2 forces True; Mode 0 forces False
        self.assertTrue(slot1.observe(0.0, mode=2))
        self.assertFalse(slot1.observe(1.0, mode=0))

    def test_04_cct_r05_two_step_draft_pipeline_and_ahead_kv_oracle(self) -> None:
        """10-row 2-step draft timeline, pick-slot isolation & blk.40 KV exactness CCT + 5 bug witnesses."""
        rows = [
            # (cid, active, want3, nxt_wl, g1, g2, step2_ok, kept, exp_wlen)
            ("OFF_W2_NXT2", False, False, 2, 20, 21, True, 2, 2),
            ("ACTIVE_EMA_W2_NXT3_NO_RACE", True, False, 3, 20, 21, True, 2, 2),
            ("ACTIVE_W3_NXT2_BOTH_OK", True, True, 2, 20, 21, True, 2, 3),
            ("ACTIVE_W3_NXT3_BOTH_OK", True, True, 3, 20, 21, True, 3, 3),
            ("ACTIVE_W3_KEPT1_ROLLBACK", True, True, 3, 20, 21, True, 1, 3),
            ("ACTIVE_W3_G1_FAIL", True, True, 3, -1, 21, True, 2, 1),
            ("ACTIVE_W3_G2_FAIL_DEGRADE2", True, True, 3, 20, -1, True, 2, 2),
            ("ACTIVE_W3_STEP2_BOUND_DENY", True, True, 3, 20, 21, False, 2, 2),
            ("ACTIVE_W3_KEPT2_OVERWRITE_APPROX", True, True, 2, 30, 31, True, 2, 3),
            ("ACTIVE_W3_KEPT3_OVERWRITE_APPROX", True, True, 3, 40, 41, True, 3, 3),
        ]
        for cid, active, want3, nxt_wl, g1, g2, step2_ok, kept, exp_wl in rows:
            with self.subTest(pipe=cid):
                res = sim_two_step_beat_pipeline(
                    wlen3_active=active,
                    cur_want_wlen3=want3,
                    nxt_wlen=nxt_wl,
                    g1_val=g1,
                    g2_val=g2,
                    can_step2=step2_ok,
                    kept_cur=kept,
                )
                self.assertEqual(res["pick_races"], {}, f"{cid}: pick-slot data race detected!")
                self.assertEqual(res["approx_committed"], [], f"{cid}: approx own KV leaked into committed rows!")
                self.assertEqual(res["ahead_pos"], res["expected_ahead_pos"])
                self.assertEqual(res["ahead_tok"], res["expected_ahead_tok"])
                self.assertTrue(res["stage1_enqueued"])
                self.assertTrue(res["cover_ok"])
                self.assertEqual(res["new_wlen"], exp_wl)
                ev = res["events"]
                # Verify strict zero-bubble timeline order
                self.assertLess(ev.index("KEEP_GPU0"), ev.index("SYNC_EV_DR_I0"))
                self.assertLess(ev.index("FLUSH_STDOUT"), ev.index("SYNC_EV_DR_I0"))
                self.assertLess(ev.index("PRELOAD_ROW0"), ev.index("SYNC_EV_DR_I0"))
                if "ENQ_DRAFT_I1" in ev:
                    self.assertLess(ev.index("SYNC_EV_DR_I0"), ev.index("ENQ_DRAFT_I1"))
                    self.assertLess(ev.index("ENQ_DRAFT_I1"), ev.index("ENQ_STAGE1_NXT"))
                    self.assertLess(ev.index("ENQ_STAGE1_NXT"), ev.index("SYNC_EV_DR_I1"))
                    self.assertLess(ev.index("SYNC_EV_DR_I1"), ev.index("ENQ_STAGE0_CUR"))

        # 5 constructive bug witnesses
        # W1: dst=2 collides with stage1(nxt) wlen=3 writing h_picks_[2]
        w1 = sim_two_step_beat_pipeline(
            wlen3_active=True, cur_want_wlen3=False, nxt_wlen=3, g1_val=20, g2_val=21, can_step2=True, buggy_dst2=True
        )
        self.assertIn(2, w1["pick_races"])
        # W2: i=1 clobbers ahead_pos_/ahead_tok_
        w2 = sim_two_step_beat_pipeline(
            wlen3_active=True, cur_want_wlen3=True, nxt_wlen=3, g1_val=20, g2_val=21, can_step2=True, buggy_i1_clobber_ahead=True
        )
        self.assertNotEqual(w2["ahead_pos"], w2["expected_ahead_pos"])
        # W3: first=2 skips overwriting approx `own` KV at pos_old+1
        w3 = sim_two_step_beat_pipeline(
            wlen3_active=True, cur_want_wlen3=True, nxt_wlen=3, g1_val=20, g2_val=21, can_step2=True, kept_cur=2, buggy_first2_skip_row1=True
        )
        self.assertNotEqual(w3["approx_committed"], [])
        # W4: stage1(nxt) serialized after 2nd sync
        w4 = sim_two_step_beat_pipeline(
            wlen3_active=True, cur_want_wlen3=True, nxt_wlen=3, g1_val=20, g2_val=21, can_step2=True, buggy_stage1_after_sync2=True
        )
        self.assertGreater(w4["events"].index("ENQ_STAGE1_NXT"), w4["events"].index("SYNC_EV_DR_I1"))
        # W5: i=1 missing cover(pos+2)
        w5 = sim_two_step_beat_pipeline(
            wlen3_active=True, cur_want_wlen3=True, nxt_wlen=3, g1_val=20, g2_val=21, can_step2=True, buggy_no_cover2=True
        )
        self.assertFalse(w5["cover_ok"])

    def test_05_r06_meta_qa_four_goldens_and_26_mutants(self) -> None:
        """Closed-loop Meta-QA: 4 distinct legal C++ styles -> 0 FP; 26 single-fault mutants -> 26/26 killed."""
        for name, src in (
            ("GOLDEN_STYLE_A", GOLDEN_STYLE_A),
            ("GOLDEN_STYLE_B", GOLDEN_STYLE_B),
            ("GOLDEN_STYLE_C", GOLDEN_STYLE_C),
            ("GOLDEN_STYLE_D", GOLDEN_STYLE_D),
        ):
            with self.subTest(golden=name):
                res = audit_m10f_source(src)
                flat = [e for errs in res.values() for e in errs]
                self.assertEqual(flat, [], f"False positive on legal {name}: {flat}")

        mutants = make_mutants()
        self.assertGreaterEqual(len(mutants), 26)
        for mid, exp_prefix, msrc in mutants:
            with self.subTest(mutant=mid):
                self.assertNotEqual(msrc, GOLDEN_STYLE_A, f"Mutant {mid} failed to mutate base source!")
                res = audit_m10f_source(msrc)
                matched = [
                    e for req, errs in res.items() if req.startswith(exp_prefix) for e in errs
                ]
                self.assertTrue(
                    len(matched) > 0,
                    f"Mutant {mid} SURVIVED audit (expected violation under `{exp_prefix}*`, got {res})",
                )

    def test_06_r06_live_repo_audit(self) -> None:
        """Audit live `features/grouped-moe/src/seams.cpp` against Wave M10-F contracts R01..R05."""
        self.assertTrue(SEAMS_PATH.is_file(), f"Missing target file: {SEAMS_PATH}")
        src = SEAMS_PATH.read_text(encoding="utf-8")
        res = audit_m10f_source(src)
        all_errs = [e for r in ORDERED_REQUIREMENTS[:5] for e in res[r]]
        if all_errs:
            formatted = "\n  - ".join(all_errs)
            self.fail(
                f"Wave M10-F Live Repo Audit RED ({len(all_errs)} violation(s) across "
                f"{sum(1 for r in ORDERED_REQUIREMENTS[:5] if res[r])}/5 rules):\n  - {formatted}"
            )


if __name__ == "__main__":
    unittest.main(verbosity=2)
