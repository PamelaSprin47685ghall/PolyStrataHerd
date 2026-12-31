#!/usr/bin/env python3
"""Wave M10-I adversarial TDD & Constrained Combinatorial Testing (CCT) suite.

Verifies caller-driven `bool need_own` gating for blk.40 `own` D2D copy and
`defer_head` (MoE combine fusion into `d_hc_head_` GR_READ) across:
  - `sym_pp_draft_step_fused_argmax`        ('DRFT')
  - `sym_pp_draft_batch_fused_argmax`       ('DRBT')
  - `sym_pp_draft_rows1_step0_fused_argmax` ('DRW2')
and all 9 caller sites in `features/grouped-moe/src/seams.cpp`.

Why this matters:
  Upstream defaults `opt_.window` to 8 (or 4) for Qwen4 (`engine.cpp:4206`),
  so legacy `e->opt_.window <= 2` gates made `defer_head` 100% dead code in
  default runs while wasting 32 KiB D2D copies on single-step multi-stream
  drafts and the final step of chained single-stream / B=2 wlen=3 drafts.

Ordered requirements audited (R01..R07):
  R01  Function signatures & poka-yoke defaults (`DRFT` default `true`;
       `DRBT` & `DRW2` default `false`).
  R02  Unified `save_own = need_own && (window > 2)` and
       `defer_head = !df2_ && !dump && !save_own`; `if (save_own)` flushes
       pending MoE combine strictly before D2D copying `own`.
  R03  Graph `wkey` physical isolation for `DRFT`, `DRBT`, `DRW2` encoding
       both `save_own` and `defer_head` (zero cross-mode graph collision).
  R04  Strict `g_allow_defer_moe_combine = defer_head` / `= false` bracketing
       around `e->layer_tail(...)`, no unconditional early flush before
       `gr_read(e->d_hc_head_, ...)`, and mandatory fallback flush afterward.
  R05  Single-stream `musa_sym_pp_draft` (`e->next_` and local paths) passes
       `window > i + 2` (exact chained MTP necessity).
  R06  All single-step multi-stream paths (`draft_many`, `launch_draft_one`,
       `DRBT`, `DRW2`, `launch_draft_slot`) execute with `need_own = false`.
  R07  `B=2 want_wlen3_cur` 2-step split: `launch_draft_slot_step` accepts
       `bool need_own = false` and forwards it to `DRFT`; `want_wlen3_cur`
       passes `need_own = true` for `step_i=0` and `false` for `step_i=1`.
"""

from __future__ import annotations

import itertools
import pathlib
import re
import unittest
from dataclasses import dataclass, field
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple


REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
SEAMS_PATH = REPO_ROOT / "features" / "grouped-moe" / "src" / "seams.cpp"

ORDERED_REQUIREMENTS = (
    "R01",
    "R02",
    "R03",
    "R04",
    "R05",
    "R06",
    "R07",
)


# =============================================================================
# Part 1: Comment-safe C++ structural parser & R01..R07 static contract auditor
# =============================================================================


def strip_cpp_comments_and_strings(src: str) -> str:
    """Replace C++ comments and string/char literals with spaces, preserving newlines."""
    out: List[str] = []
    i = 0
    n = len(src)
    while i < n:
        ch = src[i]
        nxt = src[i + 1] if i + 1 < n else ""
        if ch == "/" and nxt == "/":
            out.append("  ")
            i += 2
            while i < n and src[i] != "\n":
                out.append(" ")
                i += 1
        elif ch == "/" and nxt == "*":
            out.append("  ")
            i += 2
            while i < n:
                if src[i] == "*" and i + 1 < n and src[i + 1] == "/":
                    out.append("  ")
                    i += 2
                    break
                out.append("\n" if src[i] == "\n" else " ")
                i += 1
        elif ch in ('"', "'"):
            quote = ch
            out.append(" ")
            i += 1
            while i < n:
                c = src[i]
                if c == "\\" and i + 1 < n:
                    out.append(" ")
                    out.append("\n" if src[i + 1] == "\n" else " ")
                    i += 2
                    continue
                out.append("\n" if c == "\n" else " ")
                i += 1
                if c == quote:
                    break
        else:
            out.append(ch)
            i += 1
    return "".join(out)


def extract_balanced(src: str, open_idx: int, open_ch: str = "{", close_ch: str = "}") -> Tuple[str, int]:
    """Return (text_including_delimiters, index_after_close) starting at open_idx."""
    if open_idx < 0 or open_idx >= len(src) or src[open_idx] != open_ch:
        raise ValueError(f"Expected {open_ch!r} at index {open_idx}")
    depth = 0
    i = open_idx
    n = len(src)
    while i < n:
        c = src[i]
        if c == open_ch:
            depth += 1
        elif c == close_ch:
            depth -= 1
            if depth == 0:
                return src[open_idx : i + 1], i + 1
        i += 1
    raise ValueError(f"Unclosed {open_ch!r} starting at {open_idx}")


def split_top_level_args(arg_str: str) -> List[str]:
    """Split a C++ argument or parameter list on top-level commas."""
    parts: List[str] = []
    cur: List[str] = []
    p_depth = b_depth = s_depth = a_depth = 0
    i = 0
    n = len(arg_str)
    while i < n:
        c = arg_str[i]
        nxt = arg_str[i + 1] if i + 1 < n else ""
        prev = arg_str[i - 1] if i > 0 else ""
        if c == "(":
            p_depth += 1
        elif c == ")":
            p_depth = max(0, p_depth - 1)
        elif c == "{":
            b_depth += 1
        elif c == "}":
            b_depth = max(0, b_depth - 1)
        elif c == "[":
            s_depth += 1
        elif c == "]":
            s_depth = max(0, s_depth - 1)
        elif c == "<" and p_depth == 0 and b_depth == 0 and s_depth == 0 and nxt not in ("<", "=") and prev != "<":
            # Heuristic for template parameter lists such as `std::vector<int>`; only open when identifier precedes.
            if re.search(r"[A-Za-z0-9_]\s*$", "".join(cur)):
                a_depth += 1
        elif c == ">" and a_depth > 0 and prev != "-":
            a_depth -= 1

        if c == "," and p_depth == 0 and b_depth == 0 and s_depth == 0 and a_depth == 0:
            item = "".join(cur).strip()
            if item:
                parts.append(item)
            cur = []
        else:
            cur.append(c)
        i += 1
    tail = "".join(cur).strip()
    if tail:
        parts.append(tail)
    return parts


def _normalize_ws(expr: str) -> str:
    return re.sub(r"\s+", " ", expr).strip()


def _strip_outer_parens(expr: str) -> str:
    s = _normalize_ws(expr)
    while len(s) >= 2 and s[0] == "(" and s[-1] == ")":
        try:
            blk, end = extract_balanced(s, 0, "(", ")")
        except ValueError:
            break
        if end == len(s) and blk == s:
            s = s[1:-1].strip()
        else:
            break
    return s


def _split_top_level_op(expr: str, op: str) -> List[str]:
    """Split expression by top-level binary operator (`&&` or `||`), stripping outer parens."""
    s = _strip_outer_parens(expr)
    parts: List[str] = []
    cur: List[str] = []
    depth = 0
    i = 0
    n = len(s)
    oplen = len(op)
    while i < n:
        c = s[i]
        if c == "(":
            depth += 1
        elif c == ")":
            depth = max(0, depth - 1)
        if depth == 0 and s[i : i + oplen] == op:
            parts.append(_strip_outer_parens("".join(cur)))
            cur = []
            i += oplen
            continue
        cur.append(c)
        i += 1
    parts.append(_strip_outer_parens("".join(cur)))
    return [p for p in parts if p]


def extract_function(clean_src: str, name: str) -> Optional[Tuple[str, str]]:
    """Extract (params_inner, body_inner) for a C++ function definition."""
    pat = re.compile(rf"\b{re.escape(name)}\s*\(")
    for m in pat.finditer(clean_src):
        # Reject call sites preceded by `.` or `->` or `return` or `=` or `(` or `!` or `&&` or `||`
        prefix = clean_src[max(0, m.start() - 40) : m.start()]
        if re.search(r"(?:->|\.|return|=|\(|!|&&|\|\||,|\?|:)\s*$", prefix):
            continue
        open_p = clean_src.find("(", m.start())
        try:
            params_blk, after_p = extract_balanced(clean_src, open_p, "(", ")")
        except ValueError:
            continue
        # Skip optional qualifiers (`const`, `noexcept`, `-> ret`) up to `{` or `;`
        j = after_p
        n = len(clean_src)
        while j < n and clean_src[j] not in "{;":
            j += 1
        if j < n and clean_src[j] == "{":
            body_blk, _ = extract_balanced(clean_src, j, "{", "}")
            return params_blk[1:-1], body_blk[1:-1]
    return None


def extract_lambda(clean_scope: str, var_name: str) -> Optional[Tuple[str, str]]:
    """Extract (params_inner, body_inner) for `auto var_name = [...](...) ... { ... };`."""
    pat = re.compile(rf"\b{re.escape(var_name)}\s*=\s*\[[^\]]*\]\s*\(")
    m = pat.search(clean_scope)
    if not m:
        return None
    open_p = clean_scope.find("(", m.start())
    params_blk, after_p = extract_balanced(clean_scope, open_p, "(", ")")
    j = after_p
    n = len(clean_scope)
    while j < n and clean_scope[j] != "{":
        j += 1
    if j >= n:
        return None
    body_blk, _ = extract_balanced(clean_scope, j, "{", "}")
    return params_blk[1:-1], body_blk[1:-1]


def find_calls(clean_scope: str, callee_name: str) -> List[Tuple[int, List[str]]]:
    """Find all call sites of `callee_name(...)` in clean_scope (excluding definitions)."""
    calls: List[Tuple[int, List[str]]] = []
    pat = re.compile(rf"(?<![A-Za-z0-9_]){re.escape(callee_name)}\s*\(")
    for m in pat.finditer(clean_scope):
        open_p = clean_scope.find("(", m.start())
        try:
            args_blk, after_p = extract_balanced(clean_scope, open_p, "(", ")")
        except ValueError:
            continue
        # Skip function definitions (`bool foo(...) {`)
        rest = clean_scope[after_p:].lstrip()
        if rest.startswith("{"):
            continue
        calls.append((m.start(), split_top_level_args(args_blk[1:-1])))
    return calls


def parse_param(param_text: str) -> Tuple[str, str, Optional[str]]:
    """Parse a C++ parameter into (type_str, param_name, default_value_or_None)."""
    s = _normalize_ws(param_text)
    default_val: Optional[str] = None
    if "=" in s:
        lhs, rhs = s.split("=", 1)
        s = lhs.strip()
        default_val = _normalize_ws(rhs)
    m = re.match(r"^(.*?)([A-Za-z_]\w*)$", s)
    if not m:
        return s, "", default_val
    return _normalize_ws(m.group(1)), m.group(2), default_val


def is_bool_literal(expr: str, value: bool) -> bool:
    s = _strip_outer_parens(expr)
    return s == ("true" if value else "false")


def is_window_gt_2(expr: str, obj_pat: str = r"e") -> bool:
    """Match mathematically equivalent forms of `e->opt_.window > 2` (reject `>= 2`, `> 1`, `> 3`, `<= 2`)."""
    s = _strip_outer_parens(expr)
    win = rf"{obj_pat}\s*(?:->|\.)\s*opt_\.window"
    patterns = (
        rf"^{win}\s*>\s*2$",
        rf"^2\s*<\s*{win}$",
        rf"^{win}\s*>=\s*3$",
        rf"^3\s*<=\s*{win}$",
    )
    return any(re.match(p, s) for p in patterns)


def is_window_le_2(expr: str, obj_pat: str = r"e") -> bool:
    s = _strip_outer_parens(expr)
    win = rf"{obj_pat}\s*(?:->|\.)\s*opt_\.window"
    patterns = (
        rf"^{win}\s*<=\s*2$",
        rf"^2\s*>=\s*{win}$",
        rf"^{win}\s*<\s*3$",
        rf"^3\s*>\s*{win}$",
    )
    return any(re.match(p, s) for p in patterns)


def is_window_gt_i_plus_2(expr: str, obj_pat: str, idx_var: str = "i") -> bool:
    """Match exact mathematical equivalents of `obj->opt_.window > i + 2` (reject off-by-one/constants)."""
    s = _strip_outer_parens(expr)
    win = rf"{obj_pat}\s*(?:->|\.)\s*opt_\.window"
    iv = re.escape(idx_var)
    patterns = (
        rf"^{win}\s*>\s*\(?\s*{iv}\s*\+\s*2\s*\)?$",
        rf"^{win}\s*>\s*\(?\s*2\s*\+\s*{iv}\s*\)?$",
        rf"^\(?\s*{iv}\s*\+\s*2\s*\)?\s*<\s*{win}$",
        rf"^\(?\s*2\s*\+\s*{iv}\s*\)?\s*<\s*{win}$",
        rf"^{win}\s*>=\s*\(?\s*{iv}\s*\+\s*3\s*\)?$",
        rf"^{win}\s*>=\s*\(?\s*3\s*\+\s*{iv}\s*\)?$",
        rf"^\(?\s*{iv}\s*\+\s*3\s*\)?\s*<=\s*{win}$",
        rf"^\(?\s*3\s*\+\s*{iv}\s*\)?\s*<=\s*{win}$",
        rf"^\(?\s*{win}\s*-\s*2\s*\)?\s*>\s*{iv}$",
        rf"^{iv}\s*<\s*\(?\s*{win}\s*-\s*2\s*\)?$",
        rf"^\(?\s*{win}\s*-\s*3\s*\)?\s*>=\s*{iv}$",
        rf"^{iv}\s*<=\s*\(?\s*{win}\s*-\s*3\s*\)?$",
    )
    return any(re.match(p, s) for p in patterns)


def _extract_bool_locals(clean_body: str) -> Dict[str, str]:
    """Map local `bool` variable names to their initializer expressions."""
    defs: Dict[str, str] = {}
    pat = re.compile(r"\b(?:const\s+)?bool\s+([A-Za-z_]\w*)\s*=\s*([^;]+);")
    for m in pat.finditer(clean_body):
        defs[m.group(1)] = _normalize_ws(m.group(2))
    return defs


def _is_save_own_expr(expr: str, need_own_param: str) -> bool:
    """Check `need_own_param && (e->opt_.window > 2)` in either operand order."""
    terms = _split_top_level_op(expr, "&&")
    if len(terms) != 2:
        return False
    a, b = terms[0], terms[1]
    return (a == need_own_param and is_window_gt_2(b, "e")) or (
        b == need_own_param and is_window_gt_2(a, "e")
    )


def _is_negated_save_own_expr(term: str, save_own_vars: Sequence[str], need_own_param: str) -> bool:
    t = _strip_outer_parens(term)
    for v in save_own_vars:
        if re.match(rf"^!\s*{re.escape(v)}$", t):
            return True
    # Also accept explicit inline De Morgan expansion: `(!need_own || e->opt_.window <= 2)`
    or_terms = _split_top_level_op(t, "||")
    if len(or_terms) == 2:
        x, y = or_terms
        neg_p = rf"^!\s*{re.escape(need_own_param)}$"
        if (re.match(neg_p, x) and is_window_le_2(y, "e")) or (
            re.match(neg_p, y) and is_window_le_2(x, "e")
        ):
            return True
    return False


def _is_defer_head_expr(expr: str, save_own_vars: Sequence[str], need_own_param: str) -> bool:
    """Check `!e->df2_ && !e->opt_.dump && !save_own` in any conjunction order."""
    terms = _split_top_level_op(expr, "&&")
    if len(terms) != 3:
        return False
    has_df2 = any(re.match(r"^!\s*e->df2_$", _strip_outer_parens(t)) for t in terms)
    has_dump = any(re.match(r"^!\s*e->opt_\.dump$", _strip_outer_parens(t)) for t in terms)
    has_not_save = any(_is_negated_save_own_expr(t, save_own_vars, need_own_param) for t in terms)
    return has_df2 and has_dump and has_not_save


def _extract_exec_graph_lambda(clean_body: str) -> Optional[Tuple[str, str]]:
    """Return (pre_graph_code, graph_lambda_body) split around `sym_pp_exec_graph(...)`."""
    m = re.search(r"\bsym_pp_exec_graph\s*\(", clean_body)
    if not m:
        return None
    open_p = clean_body.find("(", m.start())
    args_blk, _ = extract_balanced(clean_body, open_p, "(", ")")
    lam_open = args_blk.find("{")
    if lam_open < 0:
        return None
    lam_blk, _ = extract_balanced(args_blk, lam_open, "{", "}")
    return clean_body[: m.start()], lam_blk[1:-1]


def _eval_cpp_flag_expr(
    expr: str,
    save_val: bool,
    defer_val: bool,
    save_vars: Sequence[str],
    defer_vars: Sequence[str],
) -> Optional[int]:
    """Safely evaluate a C++ integer/boolean wkey flag expression on (save_own, defer_head).

    Returns an integer if the expression is a pure combination of save_own/defer_head,
    integer literals, ternary `?:`, `|`, `&`, `^`, `+`, `-`, `*`, `<<`, `>>`, `||`, `&&`, `!`,
    `int(...)`, `static_cast<int>(...)`; returns None if unrelated runtime identifiers appear.
    """
    s = _normalize_ws(expr)
    # Strip C++ casts like `static_cast<int>(x)` or `int(x)`
    s = re.sub(r"\bstatic_cast\s*<\s*(?:int|unsigned|bool)\s*>\s*\(", "int(", s)
    # Replace known save_own / defer_head variables with Python booleans
    for v in sorted(save_vars, key=len, reverse=True):
        s = re.sub(rf"\b{re.escape(v)}\b", "SAVE_V", s)
    for v in sorted(defer_vars, key=len, reverse=True):
        s = re.sub(rf"\b{re.escape(v)}\b", "DEFER_V", s)
    # Bail out if any unknown identifier remains (e.g. `e->bound_` or `split_blocks`)
    rem_ids = set(re.findall(r"\b[A-Za-z_]\w*\b", s)) - {"SAVE_V", "DEFER_V", "int", "true", "false"}
    if rem_ids or "->" in s or "." in s:
        return None

    # Convert C++ ternary `cond ? a : b` recursively from innermost parens outward
    def _conv_ternary(text: str) -> str:
        t = text.strip()
        # First recursively transform parenthesized subexpressions
        out: List[str] = []
        i = 0
        n = len(t)
        while i < n:
            if t[i] == "(":
                blk, nxt = extract_balanced(t, i, "(", ")")
                out.append("(" + _conv_ternary(blk[1:-1]) + ")")
                i = nxt
            else:
                out.append(t[i])
                i += 1
        t = "".join(out)
        # Find top-level `?` and matching `:`
        depth = 0
        q_idx = -1
        c_idx = -1
        for idx, ch in enumerate(t):
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
            elif depth == 0:
                if ch == "?" and q_idx < 0:
                    q_idx = idx
                elif ch == ":" and q_idx >= 0:
                    c_idx = idx
                    break
        if q_idx >= 0 and c_idx > q_idx:
            cond = _conv_ternary(t[:q_idx])
            a = _conv_ternary(t[q_idx + 1 : c_idx])
            b = _conv_ternary(t[c_idx + 1 :])
            return f"(({a}) if ({cond}) else ({b}))"
        return t

    py_expr = _conv_ternary(s)
    py_expr = py_expr.replace("||", " or ").replace("&&", " and ")
    py_expr = re.sub(r"!(?!=)", " not ", py_expr)
    py_expr = re.sub(r"\btrue\b", "True", py_expr)
    py_expr = re.sub(r"\bfalse\b", "False", py_expr)
    try:
        val = eval(py_expr, {"__builtins__": {"int": int}}, {"SAVE_V": save_val, "DEFER_V": defer_val})
        return int(val)
    except Exception:
        return None


def _check_wkey_encodes_flags(
    pre_graph: str,
    ns_hex: str,
    save_own_vars: Sequence[str],
    defer_head_vars: Sequence[str],
    need_own_param: str,
    tag: str,
) -> List[str]:
    """Verify `wkey` block (with expected namespace hex) injectively encodes BOTH save_own and defer_head."""
    errs: List[str] = []
    if ns_hex not in pre_graph:
        errs.append(f"R03_WKEY_{tag}_NS: missing graph namespace {ns_hex}")
        return errs

    pushes: List[str] = []
    for _, args in find_calls(pre_graph, "wkey.push_back"):
        if args:
            pushes.append(_normalize_ws(args[0]))
    # Also tolerate `wkey = { ... }` if someone writes an initializer list.
    m_init = re.search(r"\bwkey\s*=\s*\{", pre_graph)
    if m_init:
        blk, _ = extract_balanced(pre_graph, m_init.end() - 1, "{", "}")
        pushes.extend(_normalize_ws(x) for x in split_top_level_args(blk[1:-1]))

    all_push_text = " ; ".join(pushes)
    # Reject legacy raw `e->opt_.window > 2` in wkey (which fails to distinguish need_own=true vs false!).
    for p in pushes:
        if re.search(r"\be->opt_\.window\s*(?:>\s*2|>=\s*3|<=\s*2|<\s*3)", p) and not re.search(
            rf"\b{re.escape(need_own_param)}\b", p
        ):
            errs.append(
                f"R03_WKEY_{tag}_LEGACY_WINDOW: wkey encodes raw opt_.window without {need_own_param}: {p!r}"
            )

    encodes_save = any(
        re.search(rf"\b{re.escape(v)}\b", all_push_text) for v in save_own_vars
    ) or (
        re.search(rf"\b{re.escape(need_own_param)}\b", all_push_text) is not None
        and re.search(r"opt_\.window", all_push_text) is not None
    )
    encodes_defer = any(
        re.search(rf"\b{re.escape(v)}\b", all_push_text) for v in defer_head_vars
    ) or (
        re.search(r"\be->df2_\b", all_push_text) is not None
        and re.search(r"\be->opt_\.dump\b", all_push_text) is not None
    )

    if not encodes_save:
        errs.append(f"R03_WKEY_{tag}_NO_SAVE_OWN: wkey does not encode save_own")
    if not encodes_defer:
        errs.append(f"R03_WKEY_{tag}_NO_DEFER_HEAD: wkey does not encode defer_head")

    # Truth-table injectivity check across the 3 physically reachable (save_own, defer_head) states:
    # (False, True) [fused], (False, False) [df2/dump], (True, False) [chained own copy].
    # Catches subtle bit-collision bugs like `(save_own || defer_head)` or `(save_own ? 1 : 0) + (defer_head ? 1 : 0)`.
    if encodes_save and encodes_defer and save_own_vars and defer_head_vars:
        flag_pushes = [
            p
            for p in pushes
            if any(re.search(rf"\b{re.escape(v)}\b", p) for v in (*save_own_vars, *defer_head_vars))
        ]
        if flag_pushes:
            reachable = ((False, True), (False, False), (True, False))
            sigs: Dict[Tuple[int, ...], Tuple[bool, bool]] = {}
            all_evaluable = True
            for sv, dv in reachable:
                vals: List[int] = []
                for p in flag_pushes:
                    ev = _eval_cpp_flag_expr(p, sv, dv, save_own_vars, defer_head_vars)
                    if ev is None:
                        all_evaluable = False
                        break
                    vals.append(ev)
                if not all_evaluable:
                    break
                key_tuple = tuple(vals)
                if key_tuple in sigs:
                    errs.append(
                        f"R03_WKEY_{tag}_COLLISION: wkey flag exprs {flag_pushes!r} collide on "
                        f"states {sigs[key_tuple]} and {(sv, dv)} -> {key_tuple}"
                    )
                    break
                sigs[key_tuple] = (sv, dv)
    return errs


def _extract_if_blocks_in_region(region: str) -> List[Tuple[str, str, int, int]]:
    """Return list of (cond_inner, then_body_inner, start_idx, end_idx) for top-level `if` statements."""
    out: List[Tuple[str, str, int, int]] = []
    i = 0
    n = len(region)
    while i < n:
        m = re.search(r"\bif\s*\(", region[i:])
        if not m:
            break
        start = i + m.start()
        open_p = region.find("(", start)
        cond_blk, after_p = extract_balanced(region, open_p, "(", ")")
        j = after_p
        while j < n and region[j].isspace():
            j += 1
        if j < n and region[j] == "{":
            then_blk, after_then = extract_balanced(region, j, "{", "}")
            out.append((cond_blk[1:-1].strip(), then_blk[1:-1], start, after_then))
            i = after_then
        else:
            semi = region.find(";", j)
            if semi < 0:
                break
            out.append((cond_blk[1:-1].strip(), region[j : semi + 1], start, semi + 1))
            i = semi + 1
    return out


def _extract_wlen3_branches(tiktok_body: str) -> Optional[Tuple[str, str]]:
    """Extract (wlen3_true_branch, wlen3_false_branch) regardless of `if (!want_wlen3_cur)` vs `if (want_wlen3_cur)`."""
    pat = re.compile(r"\bif\s*\(\s*(!?)\s*want_wlen3_cur\s*\)\s*\{")
    m = pat.search(tiktok_body)
    if not m:
        return None
    negated = m.group(1) == "!"
    open_then = tiktok_body.find("{", m.start())
    then_blk, after_then = extract_balanced(tiktok_body, open_then, "{", "}")
    rest = tiktok_body[after_then:]
    m_else = re.match(r"\s*else\s*\{", rest)
    if not m_else:
        return None
    open_else = after_then + m_else.end() - 1
    else_blk, _ = extract_balanced(tiktok_body, open_else, "{", "}")
    if negated:
        return else_blk[1:-1], then_blk[1:-1]
    return then_blk[1:-1], else_blk[1:-1]


def _audit_draft_kernel_fn(
    clean_src: str,
    fn_name: str,
    tag: str,
    ns_hex: str,
    expected_default: bool,
    expected_prev_param_type: str,
    own_copy_dst_re: str,
) -> List[str]:
    """Audit R01, R02, R03, R04 on one of DRFT / DRBT / DRW2."""
    errs: List[str] = []
    parsed = extract_function(clean_src, fn_name)
    if parsed is None:
        return [f"R01_{tag}_SIG_MISSING_FN: function `{fn_name}` not found"]
    params_str, body = parsed
    params = split_top_level_args(params_str)

    # --- R01: Signature & poka-yoke default ---
    if len(params) < 2:
        return [f"R01_{tag}_SIG_SHORT: `{fn_name}` has fewer than 2 parameters"]
    # DRBT accepts a ninth argument: per-sequence offsets into the hidden
    # state ring. Do not mistake its default for the ownership policy.
    if tag == "DRBT" and len(params) == 9:
        kind, _, default = parse_param(params.pop())
        if not re.fullmatch(r"(?:const int|int const)\s*\*", kind) or default != "nullptr":
            errs.append("R01_DRBT_SIG: optional hidden offsets must default to nullptr")
    prev_type, _, _ = parse_param(params[-2])
    last_type, need_own_param, last_default = parse_param(params[-1])
    if last_type != "bool" or not need_own_param:
        errs.append(
            f"R01_{tag}_SIG: ownership parameter of `{fn_name}` must be `bool <name> = "
            f"{str(expected_default).lower()}`, got `{params[-1]}`"
        )
        return errs
    if prev_type != expected_prev_param_type:
        errs.append(
            f"R01_{tag}_SIG_PREV: parameter preceding ownership in `{fn_name}` must have type "
            f"`{expected_prev_param_type}`, got `{params[-2]}`"
        )
    expected_def_str = "true" if expected_default else "false"
    if last_default != expected_def_str:
        errs.append(
            f"R01_{tag}_DEFAULT: `{fn_name}` bool `{need_own_param}` must default to "
            f"`{expected_def_str}` (poka-yoke), got `{last_default}`"
        )

    # --- Split around sym_pp_exec_graph ---
    split_res = _extract_exec_graph_lambda(body)
    if split_res is None:
        errs.append(f"R03_WKEY_{tag}_NO_EXEC_GRAPH: `{fn_name}` missing sym_pp_exec_graph")
        return errs
    pre_graph, graph_body = split_res

    # --- R02: Identify save_own and defer_head definitions ---
    bool_locals = _extract_bool_locals(pre_graph + "\n" + graph_body)
    save_own_vars = [k for k, v in bool_locals.items() if _is_save_own_expr(v, need_own_param)]
    defer_head_vars = [
        k for k, v in bool_locals.items() if _is_defer_head_expr(v, save_own_vars, need_own_param)
    ]

    if not save_own_vars:
        # Also allow inline usage if `if (need_own && (e->opt_.window > 2))` exists directly
        if not re.search(rf"\bif\s*\([^)]*\b{re.escape(need_own_param)}\b[^)]*opt_\.window", graph_body):
            errs.append(
                f"R02_SAVE_OWN_{tag}: missing `save_own = {need_own_param} && (e->opt_.window > 2)`"
            )

    # --- R03: wkey physical isolation ---
    errs.extend(_check_wkey_encodes_flags(pre_graph, ns_hex, save_own_vars, defer_head_vars, need_own_param, tag))

    # --- R04: Strict bracketing around e->layer_tail(...) + no early flush + post-head flush ---
    m_tail = re.search(r"\be->layer_tail\s*\([^;]*\)\s*;", graph_body)
    m_head = re.search(r"\be->gr_read\s*\(\s*e->d_hc_head_\s*,[^;]*\)\s*;", graph_body)
    if not m_tail:
        errs.append(f"R04_DEFER_BRACKET_{tag}: missing `e->layer_tail(...)` inside graph body")
        return errs
    if not m_head or m_head.start() <= m_tail.end():
        errs.append(f"R04_POST_HEAD_FLUSH_{tag}: missing `e->gr_read(e->d_hc_head_, ...)` after layer_tail")
        return errs

    before_tail = graph_body[: m_tail.start()].rstrip()
    # DOWN and the tail must see the same policy. If the graph includes a
    # card projection, the last assignment has to precede that projection.
    assignments = list(re.finditer(r"\bg_allow_defer_moe_combine\s*=\s*([^;]+);", before_tail))
    m_set = assignments[-1] if assignments else None
    card = re.search(r"\be->moe_card\s*\(", before_tail)
    if not m_set or (card and card.start() < m_set.end()):
        errs.append(
            f"R04_DEFER_BRACKET_{tag}: before DOWN and `e->layer_tail(...)` must assign "
            f"`g_allow_defer_moe_combine = <defer_head>`"
        )
    else:
        assigned_expr = _normalize_ws(m_set.group(1))
        valid_defer_rhs = (assigned_expr in defer_head_vars) or _is_defer_head_expr(
            assigned_expr, save_own_vars, need_own_param
        )
        if not valid_defer_rhs:
            errs.append(
                f"R02_DEFER_HEAD_{tag}: `g_allow_defer_moe_combine` assigned invalid expression "
                f"`{assigned_expr}` (must equal `!e->df2_ && !e->opt_.dump && !save_own`)"
            )

    between = graph_body[m_tail.end() : m_head.start()]
    m_reset = re.match(r"\s*g_allow_defer_moe_combine\s*=\s*false\s*;", between)
    if not m_reset:
        errs.append(
            f"R04_DEFER_BRACKET_{tag}: statement immediately after `e->layer_tail(...)` must reset "
            f"`g_allow_defer_moe_combine = false;`"
        )
        after_reset = between
    else:
        after_reset = between[m_reset.end() :]

    # Extract `if (save_own)` block in `after_reset` and verify R02 (flush before D2D copy) & R04 (no early flush)
    if_blocks = _extract_if_blocks_in_region(after_reset)
    save_own_block: Optional[Tuple[str, str, int, int]] = None
    for cond, blk, st_i, en_i in if_blocks:
        c_norm = _strip_outer_parens(cond)
        if c_norm in save_own_vars or _is_save_own_expr(c_norm, need_own_param):
            save_own_block = (cond, blk, st_i, en_i)
            break

    if save_own_block is None:
        errs.append(
            f"R02_SAVE_OWN_{tag}_IF: missing `if (save_own)` block between layer_tail and gr_read(d_hc_head_)"
        )
        outside_save_own = after_reset
    else:
        _, blk, st_i, en_i = save_own_block
        m_flush_in = re.search(r"\bflush_pending_moe_combine\s*\(\s*\)\s*;", blk)
        m_copy_in = re.search(
            rf"\bcudaMemcpyAsync\s*\(\s*{own_copy_dst_re}[^;]*cudaMemcpyDeviceToDevice[^;]*\)\s*;",
            blk,
        )
        if not m_copy_in:
            errs.append(f"R02_OWN_COPY_{tag}: `if (save_own)` block missing D2D cudaMemcpyAsync into own")
        if not m_flush_in:
            errs.append(
                f"R02_OWN_FLUSH_{tag}: `if (save_own)` block missing `flush_pending_moe_combine()` before own copy"
            )
        elif m_copy_in and m_flush_in.start() >= m_copy_in.start():
            errs.append(
                f"R02_OWN_FLUSH_{tag}_ORDER: `flush_pending_moe_combine()` must precede D2D copy into own"
            )
        outside_save_own = after_reset[:st_i] + " " + after_reset[en_i:]

    if re.search(r"\bflush_pending_moe_combine\s*\(\s*\)", outside_save_own):
        errs.append(
            f"R04_EARLY_FLUSH_{tag}: unconditional `flush_pending_moe_combine()` found between "
            f"layer_tail and gr_read(d_hc_head_) (silently kills fusion!)"
        )

    after_head = graph_body[m_head.end() :]
    if not re.search(r"\bflush_pending_moe_combine\s*\(\s*\)\s*;", after_head):
        errs.append(
            f"R04_POST_HEAD_FLUSH_{tag}: missing fallback `flush_pending_moe_combine()` after gr_read(d_hc_head_)"
        )
    return errs


def audit_wave_m10i(seams_src: str) -> List[str]:
    """Audit all Wave M10-I requirements R01..R07 against C++ source text."""
    clean = strip_cpp_comments_and_strings(seams_src)
    errs: List[str] = []

    # 1) R01..R04 on the three draft graph functions
    errs.extend(
        _audit_draft_kernel_fn(
            clean,
            fn_name="sym_pp_draft_step_fused_argmax",
            tag="DRFT",
            ns_hex="0x44524654",
            expected_default=True,
            expected_prev_param_type="int",
            own_copy_dst_re=r"(?:own|e->hn_\s*\+\s*(?:e->hc_dim_|dh))",
        )
    )
    errs.extend(
        _audit_draft_kernel_fn(
            clean,
            fn_name="sym_pp_draft_batch_fused_argmax",
            tag="DRBT",
            ns_hex="0x44524254",
            expected_default=False,
            expected_prev_param_type="int",
            own_copy_dst_re=r"(?:own_k|e->seq_state\s*\([^)]*\)\s*\+\s*(?:e->hc_dim_|dh))",
        )
    )
    errs.extend(
        _audit_draft_kernel_fn(
            clean,
            fn_name="sym_pp_draft_rows1_step0_fused_argmax",
            tag="DRW2",
            ns_hex="0x44525732",
            expected_default=False,
            expected_prev_param_type="int",
            own_copy_dst_re=r"(?:e->hn_\s*\+\s*(?:dh|e->hc_dim_)|own)",
        )
    )

    # 2) R05: Single-stream `musa_sym_pp_draft` (both `e->next_` and local paths)
    draft_fn = extract_function(clean, "musa_sym_pp_draft")
    if draft_fn is None:
        errs.append("R05_SINGLE_DRAFT_MISSING: `musa_sym_pp_draft` not found")
    else:
        draft_params, draft_body = draft_fn
        idx_var = "i"
        dp_list = split_top_level_args(draft_params)
        if len(dp_list) >= 3:
            _, p_idx, _ = parse_param(dp_list[2])
            if p_idx:
                idx_var = p_idx
        m_next_if = re.search(r"\bif\s*\(\s*e->next_\s*\)\s*\{", draft_body)
        if not m_next_if:
            errs.append("R05_SINGLE_DRAFT_NEXT: `if (e->next_)` branch not found in `musa_sym_pp_draft`")
        else:
            open_b = draft_body.find("{", m_next_if.start())
            next_blk, after_next = extract_balanced(draft_body, open_b, "{", "}")
            local_blk = draft_body[after_next:]

            next_calls = find_calls(next_blk, "sym_pp_draft_step_fused_argmax")
            if not next_calls:
                errs.append("R05_SINGLE_DRAFT_NEXT: missing DRFT call in `e->next_` path")
            for _, args in next_calls:
                if len(args) < 9:
                    errs.append(
                        f"R05_SINGLE_DRAFT_NEXT: DRFT call in `e->next_` must explicitly pass 9th arg "
                        f"`e1->opt_.window > {idx_var} + 2`, got {len(args)} args"
                    )
                elif not is_window_gt_i_plus_2(args[8], r"(?:e1|q4_1)", idx_var):
                    errs.append(
                        f"R05_SINGLE_DRAFT_NEXT: invalid need_own expr `{args[8]}` "
                        f"(expected `e1->opt_.window > {idx_var} + 2`)"
                    )

            local_calls = find_calls(local_blk, "sym_pp_draft_step_fused_argmax")
            if not local_calls:
                errs.append("R05_SINGLE_DRAFT_LOCAL: missing DRFT call in local path")
            for _, args in local_calls:
                if len(args) < 9:
                    errs.append(
                        f"R05_SINGLE_DRAFT_LOCAL: DRFT call in local path must explicitly pass 9th arg "
                        f"`e->opt_.window > {idx_var} + 2`, got {len(args)} args"
                    )
                elif not is_window_gt_i_plus_2(args[8], r"(?:e|q4)", idx_var):
                    errs.append(
                        f"R05_SINGLE_DRAFT_LOCAL: invalid need_own expr `{args[8]}` "
                        f"(expected `e->opt_.window > {idx_var} + 2`)"
                    )

    # 3) R06: Multi-stream `musa_sym_pp_draft_many`
    many_fn = extract_function(clean, "musa_sym_pp_draft_many")
    if many_fn is None:
        errs.append("R06_DRAFT_MANY_MISSING: `musa_sym_pp_draft_many` not found")
    else:
        many_calls = find_calls(many_fn[1], "sym_pp_draft_step_fused_argmax")
        if not many_calls:
            errs.append("R06_DRAFT_MANY: missing DRFT call in `musa_sym_pp_draft_many`")
        for _, args in many_calls:
            if len(args) < 9 or not is_bool_literal(args[8], False):
                got = args[8] if len(args) >= 9 else "<omitted (defaults to true!)>"
                errs.append(
                    f"R06_DRAFT_MANY: `musa_sym_pp_draft_many` DRFT call must pass explicit `false`, got `{got}`"
                )

    # 4) R06: `musa_sym_pp_bgen_mtp_packed_tiktok` (`launch_draft_one` + `DRBT`)
    packed_fn = extract_function(clean, "musa_sym_pp_bgen_mtp_packed_tiktok")
    if packed_fn is None:
        errs.append("R06_PACKED_MISSING: `musa_sym_pp_bgen_mtp_packed_tiktok` not found")
    else:
        packed_body = packed_fn[1]
        ldo = extract_lambda(packed_body, "launch_draft_one")
        if ldo is None:
            errs.append("R06_LAUNCH_DRAFT_ONE: lambda `launch_draft_one` not found")
        else:
            ldo_calls = find_calls(ldo[1], "sym_pp_draft_step_fused_argmax")
            if not ldo_calls:
                errs.append("R06_LAUNCH_DRAFT_ONE: missing DRFT call inside `launch_draft_one`")
            for _, args in ldo_calls:
                if len(args) < 9 or not is_bool_literal(args[8], False):
                    got = args[8] if len(args) >= 9 else "<omitted (defaults to true!)>"
                    errs.append(
                        f"R06_LAUNCH_DRAFT_ONE: DRFT call must pass explicit `false`, got `{got}`"
                    )

        drbt_calls = find_calls(packed_body, "sym_pp_draft_batch_fused_argmax")
        if not drbt_calls:
            errs.append("R06_DRBT_CALL: missing DRBT call inside `musa_sym_pp_bgen_mtp_packed_tiktok`")
        for _, args in drbt_calls:
            if len(args) >= 8 and not is_bool_literal(args[7], False):
                errs.append(f"R06_DRBT_CALL: DRBT call must use `need_own=false`, got `{args[7]}`")

    # 5) R06 + R07: `musa_sym_pp_bgen_mtp_tiktok`
    tiktok_fn = extract_function(clean, "musa_sym_pp_bgen_mtp_tiktok")
    if tiktok_fn is None:
        errs.append("R07_TIKTOK_MISSING: `musa_sym_pp_bgen_mtp_tiktok` not found")
    else:
        tk_body = tiktok_fn[1]

        # R07: `launch_draft_slot_step` parameter & forwarding
        ldss = extract_lambda(tk_body, "launch_draft_slot_step")
        if ldss is None:
            errs.append("R07_LAUNCH_STEP_PARAM: lambda `launch_draft_slot_step` not found")
        else:
            ldss_params = split_top_level_args(ldss[0])
            if not ldss_params:
                errs.append("R07_LAUNCH_STEP_PARAM: `launch_draft_slot_step` has empty params")
            else:
                p_type, p_name, p_def = parse_param(ldss_params[-1])
                if p_type != "bool" or not p_name or p_def != "false":
                    errs.append(
                        f"R07_LAUNCH_STEP_PARAM: `launch_draft_slot_step` trailing param must be "
                        f"`bool <name> = false`, got `{ldss_params[-1]}`"
                    )
                else:
                    fwd_calls = find_calls(ldss[1], "sym_pp_draft_step_fused_argmax")
                    if not fwd_calls:
                        errs.append("R07_LAUNCH_STEP_FORWARD: missing DRFT call in `launch_draft_slot_step`")
                    for _, args in fwd_calls:
                        if len(args) < 9 or _strip_outer_parens(args[8]) != p_name:
                            got = args[8] if len(args) >= 9 else "<omitted>"
                            errs.append(
                                f"R07_LAUNCH_STEP_FORWARD: `launch_draft_slot_step` must forward "
                                f"`{p_name}` as 9th arg to DRFT, got `{got}`"
                            )

        # R06: `launch_draft_slot` must pass `false` (or omit relying on default `false`)
        lds = extract_lambda(tk_body, "launch_draft_slot")
        if lds is None:
            errs.append("R06_LAUNCH_DRAFT_SLOT: lambda `launch_draft_slot` not found")
        else:
            lds_calls = find_calls(lds[1], "launch_draft_slot_step")
            if not lds_calls:
                errs.append("R06_LAUNCH_DRAFT_SLOT: `launch_draft_slot` must call `launch_draft_slot_step`")
            for _, args in lds_calls:
                if len(args) >= 9 and not is_bool_literal(args[8], False):
                    errs.append(
                        f"R06_LAUNCH_DRAFT_SLOT: `launch_draft_slot` must pass `false` (or omit), got `{args[8]}`"
                    )

        # R06 + R07: `want_wlen3_cur` branches (`!want_wlen3_cur` -> DRW2 false; `want_wlen3_cur` -> step0 true, step1 false)
        branches = _extract_wlen3_branches(tk_body)
        if branches is None:
            errs.append("R07_WLEN3_BRANCH: `if ([!]want_wlen3_cur) { ... } else { ... }` not found")
        else:
            wlen3_true_blk, wlen3_false_blk = branches

            drw2_calls = find_calls(wlen3_false_blk, "sym_pp_draft_rows1_step0_fused_argmax")
            if not drw2_calls:
                errs.append("R06_DRW2_CALL: missing DRW2 call in `!want_wlen3_cur` branch")
            for _, args in drw2_calls:
                if len(args) >= 9 and not is_bool_literal(args[8], False):
                    errs.append(f"R06_DRW2_CALL: DRW2 call must use `need_own=false`, got `{args[8]}`")

            step_calls = find_calls(wlen3_true_blk, "launch_draft_slot_step")
            step0_calls = [(pos, args) for pos, args in step_calls if len(args) >= 3 and _strip_outer_parens(args[2]) == "0"]
            step1_calls = [(pos, args) for pos, args in step_calls if len(args) >= 3 and _strip_outer_parens(args[2]) == "1"]

            if not step0_calls:
                errs.append("R07_WLEN3_STEP0: missing `step_i=0` call in `want_wlen3_cur` branch")
            for _, args in step0_calls:
                if len(args) < 9 or not is_bool_literal(args[8], True):
                    got = args[8] if len(args) >= 9 else "<omitted (defaults to false!)>"
                    errs.append(
                        f"R07_WLEN3_STEP0: `want_wlen3_cur` step_i=0 must pass explicit `need_own=true`, got `{got}`"
                    )

            if not step1_calls:
                errs.append("R07_WLEN3_STEP1: missing `step_i=1` call in `want_wlen3_cur` branch")
            for _, args in step1_calls:
                if len(args) >= 9 and not is_bool_literal(args[8], False):
                    errs.append(
                        f"R07_WLEN3_STEP1: `want_wlen3_cur` step_i=1 must pass `false` (or omit), got `{args[8]}`"
                    )

            if step0_calls and step1_calls and step0_calls[0][0] >= step1_calls[0][0]:
                errs.append("R07_WLEN3_ORDER: `step_i=0` must be launched before `step_i=1`")

    # 6) Exhaustiveness guard: ensure no stray/unaccounted call to DRFT/DRBT/DRW2 exists anywhere in file.
    all_drft_calls = find_calls(clean, "sym_pp_draft_step_fused_argmax")
    all_drbt_calls = find_calls(clean, "sym_pp_draft_batch_fused_argmax")
    all_drw2_calls = find_calls(clean, "sym_pp_draft_rows1_step0_fused_argmax")
    if len(all_drft_calls) != 5:
        errs.append(f"R06_EXHAUSTIVE_DRFT_COUNT: expected 5 DRFT call sites, found {len(all_drft_calls)}")
    if len(all_drbt_calls) != 1:
        errs.append(f"R06_EXHAUSTIVE_DRBT_COUNT: expected 1 DRBT call site, found {len(all_drbt_calls)}")
    if len(all_drw2_calls) != 1:
        errs.append(f"R06_EXHAUSTIVE_DRW2_COUNT: expected 1 DRW2 call site, found {len(all_drw2_calls)}")

    return errs


# =============================================================================
# Part 2: Algorithm-G Constrained Combinatorial Behavioral Oracle State Machine
# =============================================================================


@dataclass(frozen=True)
class FaultProfile:
    """Configurable fault injections to witness concrete adversarial failures."""

    legacy_window_le_2: bool = False
    drop_save_own_from_wkey: bool = False
    drop_defer_from_wkey: bool = False
    omit_not_save_own_in_defer_head: bool = False
    skip_flush_before_own: bool = False
    uncond_early_flush: bool = False
    wlen3_step0_need_own_false: bool = False
    wlen3_step1_need_own_true: bool = False
    single_draft_hardcoded_false: bool = False
    single_draft_hardcoded_true: bool = False
    drft_default_false: bool = False


@dataclass(frozen=True)
class CompiledGraphPlan:
    kind: str
    save_own: bool
    defer_head: bool
    uncond_early_flush: bool
    skip_flush_before_own: bool


@dataclass
class DraftStepOutcome:
    kind: str
    wkey: Tuple[int, ...]
    cache_hit: bool
    save_own: bool
    defer_head: bool
    moe_combine_fused: bool
    own_d2d_bytes: int
    input_source: str
    own_read_fresh: bool
    own_written_exact: bool
    head_residual_exact: bool
    head_residual_value: Tuple[int, int]  # (base_sum, moe_sum)


class DraftGraphMachine:
    """Exact behavioral oracle for blk.40 graph caching, deferred MoE combine, and `own` lifetime."""

    OWN_BYTES_PER_ROW = 32768  # hc_dim_ (4 * 2048) * sizeof(float)

    def __init__(self, faults: FaultProfile = FaultProfile()) -> None:
        self.faults = faults
        self.graph_cache: Dict[Tuple[int, ...], CompiledGraphPlan] = {}
        # Per-seq state: hn_exact_tag and own slot (fresh_from_step, base_val, moe_val, exact_flag)
        self.own_slots: Dict[int, Optional[Tuple[int, int, int, bool]]] = {}
        self.step_serial = 0

    def reset_own_stale(self, seq: int = 0) -> None:
        """Seed `own` with stale garbage from an earlier unrelated turn."""
        self.own_slots[seq] = (-999, -777, -555, False)

    def run(
        self,
        *,
        kind: str,
        window: int,
        df2: bool,
        dump: bool,
        need_own: Optional[bool],
        step_i: int = 0,
        bound: int = 0,
        m: int = 1,
        head_key: int = 1,
        dr: int = 131072,
        dst_slot: int = 0,
        lent: int = 0,
        split_blocks: int = 0,
        seqs: Optional[Tuple[int, ...]] = None,
    ) -> DraftStepOutcome:
        if seqs is None:
            seqs = tuple(bound + k for k in range(m))
        if need_own is None:
            if kind == "DRFT":
                eff_need_own = False if self.faults.drft_default_false else True
            else:
                eff_need_own = False
        else:
            eff_need_own = need_own

        if self.faults.legacy_window_le_2:
            save_own = window > 2
            defer_head = (not df2) and (not dump) and (window <= 2)
        else:
            save_own = eff_need_own and (window > 2)
            if self.faults.omit_not_save_own_in_defer_head:
                defer_head = (not df2) and (not dump)
            else:
                defer_head = (not df2) and (not dump) and (not save_own)

        ns_map = {"DRFT": 0x44524654, "DRBT": 0x44524254, "DRW2": 0x44525732}
        flag_bits = (
            (0 if self.faults.drop_save_own_from_wkey else (1 if save_own else 0))
            | (0 if self.faults.drop_defer_from_wkey else (2 if defer_head else 0))
        )
        if kind == "DRFT":
            wkey = (ns_map[kind], bound, 0 if step_i == 0 else 1, head_key, dr, dst_slot, lent, split_blocks, flag_bits)
        elif kind == "DRBT":
            wkey = (ns_map[kind], m, dr, lent, flag_bits) + seqs
        elif kind == "DRW2":
            wkey = (ns_map[kind], bound, head_key, dr, dst_slot, lent, split_blocks, flag_bits)
        else:
            raise ValueError(f"Unknown draft kind {kind}")

        cache_hit = wkey in self.graph_cache
        if cache_hit:
            plan = self.graph_cache[wkey]
        else:
            plan = CompiledGraphPlan(
                kind=kind,
                save_own=save_own,
                defer_head=defer_head,
                uncond_early_flush=self.faults.uncond_early_flush,
                skip_flush_before_own=self.faults.skip_flush_before_own,
            )
            self.graph_cache[wkey] = plan

        # Execute the compiled graph plan (replaying cached plan exposes wkey collision bugs!)
        self.step_serial += 1
        in_src = "hn" if step_i == 0 else "own"
        own_read_fresh = True
        if step_i > 0:
            slot = self.own_slots.get(bound)
            if slot is None or slot[0] != step_i - 1 or not slot[3]:
                own_read_fresh = False

        # Base attention residual + pending MoE delta
        base_r = 1000 + self.step_serial * 10 + step_i
        moe_delta = 7 + step_i

        pending_moe = False
        r_base = base_r
        r_moe = 0
        # layer_tail with g_allow_defer_moe_combine = plan.defer_head
        if plan.defer_head:
            pending_moe = True
        else:
            r_moe = moe_delta

        # Unconditional early flush bug destroys fusion even when defer_head was true!
        if plan.uncond_early_flush and pending_moe:
            r_moe = moe_delta
            pending_moe = False

        own_d2d_bytes = 0
        own_written_exact = True
        if plan.save_own:
            if not plan.skip_flush_before_own and pending_moe:
                r_moe = moe_delta
                pending_moe = False
            own_d2d_bytes = self.OWN_BYTES_PER_ROW * len(seqs)
            exact = (r_moe == moe_delta)
            own_written_exact = exact
            for sq in seqs:
                self.own_slots[sq] = (step_i, r_base, r_moe, exact)

        # gr_read(d_hc_head_) consumes pending_moe if still armed -> fused!
        moe_combine_fused = pending_moe
        if pending_moe:
            r_moe = moe_delta
            pending_moe = False
        head_residual = (r_base, r_moe)
        head_exact = head_residual == (base_r, moe_delta)

        return DraftStepOutcome(
            kind=kind,
            wkey=wkey,
            cache_hit=cache_hit,
            save_own=plan.save_own,
            defer_head=plan.defer_head,
            moe_combine_fused=moe_combine_fused,
            own_d2d_bytes=own_d2d_bytes,
            input_source=in_src,
            own_read_fresh=own_read_fresh,
            own_written_exact=own_written_exact,
            head_residual_exact=head_exact,
            head_residual_value=head_residual,
        )

    def run_single_stream_chain(self, window: int, *, df2: bool = False, dump: bool = False) -> List[DraftStepOutcome]:
        """Simulate `main.cpp:835-841` loop `i = 0 .. window-2` via `musa_sym_pp_draft`."""
        self.reset_own_stale(0)
        outcomes: List[DraftStepOutcome] = []
        max_d = max(0, window - 1)
        for i in range(max_d):
            if self.faults.single_draft_hardcoded_false:
                n_own = False
            elif self.faults.single_draft_hardcoded_true:
                n_own = True
            else:
                n_own = window > (i + 2)
            outcomes.append(self.run(kind="DRFT", window=window, df2=df2, dump=dump, need_own=n_own, step_i=i))
        return outcomes

    def run_b2_wlen3_pair(self, window: int = 8, *, bound: int = 0, df2: bool = False) -> Tuple[DraftStepOutcome, DraftStepOutcome]:
        """Simulate `B=2 want_wlen3_cur` 2-step draft (`step_i=0` -> `step_i=1`)."""
        self.reset_own_stale(bound)
        n0 = False if self.faults.wlen3_step0_need_own_false else True
        n1 = True if self.faults.wlen3_step1_need_own_true else False
        o0 = self.run(kind="DRFT", window=window, df2=df2, dump=False, need_own=n0, step_i=0, bound=bound)
        o1 = self.run(kind="DRFT", window=window, df2=df2, dump=False, need_own=n1, step_i=1, bound=bound)
        return o0, o1


# =============================================================================
# Part 3: Dual heterogeneous Golden C++ fixtures & 29 targeted single-point mutants
# =============================================================================


GOLDEN_A_SEAMS = r"""
bool sym_pp_draft_step_fused_argmax(Qwen4* e, int32_t token, int i,
                                    Likeliest* d_dst, Likeliest* h_dst,
                                    int dst_slot, int host_slot,
                                    int split_blocks = 0,
                                    bool need_own = true) {
    const bool save_own = need_own && (e->opt_.window > 2);
    const bool defer_head = (!e->df2_ && !e->opt_.dump && !save_own);
    std::vector<int> wkey;
    if (allow_graph) {
        wkey.push_back(0x44524654);
        wkey.push_back(e->bound_);
        wkey.push_back((i == 0) ? 0 : 1);
        wkey.push_back(split_blocks);
        wkey.push_back((save_own ? 1 : 0) | (defer_head ? 2 : 0));
    }
    sym_pp_exec_graph(e, wkey, allow_graph, [&] {
        float* own = e->hn_ + e->hc_dim_;
        g_allow_defer_moe_combine = defer_head;
        e->layer_tail(L, il, 1);
        g_allow_defer_moe_combine = false;
        if (save_own) {
            flush_pending_moe_combine();
            (void)cudaMemcpyAsync(own, e->r_, size_t(e->hc_dim_) * sizeof(float), cudaMemcpyDeviceToDevice, st);
        }
        e->gr_read(e->d_hc_head_, e->r_, e->xn_, e->xq_, nullptr, 1);
        flush_pending_moe_combine();
    });
    return true;
}

bool sym_pp_draft_batch_fused_argmax(Qwen4* e, const int* seqs, const int32_t* tokens, int m,
                                     Likeliest* d_dst, Likeliest* h_dst,
                                     int drbt_slot = 0,
                                     bool need_own = false) {
    const bool save_own = need_own && (e->opt_.window > 2);
    const bool defer_head = (!e->df2_ && !e->opt_.dump && !save_own);
    std::vector<int> wkey;
    if (allow_graph) {
        wkey.push_back(0x44524254);
        wkey.push_back(m);
        wkey.push_back((save_own ? 1 : 0) | (defer_head ? 2 : 0));
    }
    sym_pp_exec_graph(e, wkey, allow_graph, [&] {
        g_allow_defer_moe_combine = defer_head;
        e->layer_tail(L, il, m);
        g_allow_defer_moe_combine = false;
        if (save_own) {
            flush_pending_moe_combine();
            for (int k = 0; k < m; ++k) {
                float* own_k = e->seq_state(seqs[k], e->hn_) + e->hc_dim_;
                (void)cudaMemcpyAsync(own_k, e->r_ + size_t(k) * size_t(e->hc_dim_),
                                      size_t(e->hc_dim_) * sizeof(float), cudaMemcpyDeviceToDevice, st);
            }
        }
        e->gr_read(e->d_hc_head_, e->r_, e->xn_, e->xq_, nullptr, m);
        flush_pending_moe_combine();
    });
    return true;
}

bool sym_pp_draft_rows1_step0_fused_argmax(Qwen4* e, int32_t tok_keep, int32_t tok_next,
                                           Likeliest* d_dst, Likeliest* h_dst,
                                           int dst_slot, int host_slot,
                                           int split_blocks = 0,
                                           bool need_own = false) {
    const bool save_own = need_own && (e->opt_.window > 2);
    const bool defer_head = (!e->df2_ && !e->opt_.dump && !save_own);
    std::vector<int> wkey;
    wkey.push_back(0x44525732);
    wkey.push_back(e->bound_);
    wkey.push_back(split_blocks);
    wkey.push_back((save_own ? 1 : 0) | (defer_head ? 2 : 0));
    sym_pp_exec_graph(e, wkey, true, [&] {
        g_allow_defer_moe_combine = defer_head;
        e->layer_tail(L, il, 1);
        g_allow_defer_moe_combine = false;
        if (save_own) {
            flush_pending_moe_combine();
            (void)cudaMemcpyAsync(e->hn_ + dh, e->r_, size_t(e->hc_dim_) * sizeof(float), cudaMemcpyDeviceToDevice, st);
        }
        e->gr_read(e->d_hc_head_, e->r_, e->xn_, e->xq_, nullptr, 1);
        flush_pending_moe_combine();
    });
    return true;
}

int32_t musa_sym_pp_draft(Engine* e, int32_t token, int i, float* prob) {
    if (e->next_) {
        if (sym_pp_draft_step_fused_argmax(q4_1, token, i, e1->d_picks_, e1->h_picks_,
                                           0, 0, split_b, (e1->opt_.window > i + 2))) {
            return e1->h_picks_[0].token;
        }
        return e->next_->draft(token, i, prob);
    }
    if (!sym_pp_draft_step_fused_argmax(q4, token, i, e->d_picks_, e->h_picks_,
                                        0, 0, 0, (e->opt_.window > i + 2))) {
        return original_sym_draft(e, token, i, prob);
    }
    return e->h_picks_[0].token;
}

void musa_sym_pp_draft_many(Engine* e0, const int* seqs, const int32_t* tokens, int n, int32_t* guesses) {
    for (int i = 0; i < n; ++i) {
        if (!(q4_1 && sym_pp_draft_step_fused_argmax(q4_1, tokens[i], 0,
                                                     e1->d_picks_ + slot_off, e1->h_picks_ + slot_off,
                                                     slot_off, slot_off, 0, false))) {
            e1->draft_step(tokens[i], 0);
        }
    }
}

void musa_sym_pp_bgen_mtp_packed_tiktok() {
    auto launch_draft_one = [&](int idx, int dst_off, int host_slot) -> bool {
        if (!sym_pp_draft_step_fused_argmax(q4_1, sl.next, 0,
                                            e1->d_picks_ + dst_off, e1->h_picks_ + dst_off,
                                            dst_off, host_slot, 0, false)) {
            e1->draft_step(sl.next, 0);
        }
        return true;
    };
    if (sym_pp_draft_batch_fused_argmax(q4_1, sub_seqs, sub_toks, sub_m,
                                        ded_d_picks, ded_h_picks, drbt_slot, false)) {
        return;
    }
}

void musa_sym_pp_bgen_mtp_tiktok() {
    auto launch_draft_slot_step = [&](int idx, int32_t tok, int step_i, int dst_off, int host_slot,
                                      cudaEvent_t ev_mark, int split_blocks = 0,
                                      bool* gpu0_armed = nullptr,
                                      bool need_own = false) -> bool {
        const bool fused_ok = (q4_1 && sym_pp_draft_step_fused_argmax(
            q4_1, tok, step_i, e1->d_picks_ + dst_off, e1->h_picks_ + dst_off,
            dst_off, host_slot, split_blocks, need_own));
        return fused_ok;
    };
    auto launch_draft_slot = [&](int idx, int dst_off, int host_slot, cudaEvent_t ev_mark,
                                 int split_blocks = 0, bool* gpu0_armed = nullptr) -> bool {
        return launch_draft_slot_step(idx, sl.next, 0, dst_off, host_slot, ev_mark, split_blocks, gpu0_armed, false);
    };
    if (!want_wlen3_cur) {
        drw2_ok = sym_pp_draft_rows1_step0_fused_argmax(
            q4_1, S[cur].toks[1], sl_cur.next, e1->d_picks_ + dr0_dst, e1->h_picks_ + dr0_dst,
            dr0_dst, mb_cur, 0, false);
        if (!drw2_ok) launch_draft_slot(cur, dr0_dst, mb_cur, ev_dr, 0, nullptr);
    } else {
        const bool has_dr0 = launch_draft_slot_step(cur, sl_cur.next, 0, dr0_dst, mb_cur, ev_dr, 0, nullptr, true);
        const bool has_dr1 = has_dr0 && launch_draft_slot_step(cur, g_next, 1, kDr1Dst, mb_cur, ev_dr, 0, nullptr, false);
    }
}
"""


# Intentionally heterogeneous legal style:
#   - Alternative variable/param names (`retain_own`, `keep_own`, `fuse_blk40_head`)
#   - Reordered conjunctions & mathematically equivalent comparisons (`>= 3`, `i + 2 < window`, `window >= i + 3`)
#   - Separate `wkey.push_back` entries for save_own and defer_head
#   - Reversed `if (want_wlen3_cur) { ... } else { ... }` branch order
#   - Relying on safe `false` defaults for DRBT, DRW2, launch_draft_slot, and wlen3 step_i=1
#   - Adversarial comment & string decoys (`// flush_pending_moe_combine();`, `"window <= 2"`)
GOLDEN_B_HETEROGENEOUS = r"""
// Decoy comment: sym_pp_draft_step_fused_argmax(fake, 0, 0, a, b, 0, 0, 0, false)
bool sym_pp_draft_step_fused_argmax(Qwen4* e, int32_t token, int step,
                                    Likeliest* d_dst, Likeliest* h_dst,
                                    int dst_slot, int host_slot,
                                    int split_blocks = 0,
                                    bool retain_own = true) {
    const char* note = "flush_pending_moe_combine(); e->opt_.window <= 2";
    const bool keep_own = (e->opt_.window >= 3) && retain_own;
    const bool fuse_blk40_head = (!keep_own && !e->opt_.dump && !e->df2_);
    std::vector<int> wkey;
    if (allow_graph) {
        wkey.push_back(0x44524654);
        wkey.push_back(keep_own ? 1 : 0);
        wkey.push_back(fuse_blk40_head ? 1 : 0);
    }
    sym_pp_exec_graph(e, wkey, allow_graph, [&] {
        float* own = e->hn_ + e->hc_dim_;
        /* decoy: g_allow_defer_moe_combine = false; */
        g_allow_defer_moe_combine = fuse_blk40_head;
        e->layer_tail(L, il, 1);
        g_allow_defer_moe_combine = false;
        // decoy: flush_pending_moe_combine();
        if (keep_own) {
            flush_pending_moe_combine();
            cudaMemcpyAsync(own, e->r_, size_t(e->hc_dim_) * sizeof(float), cudaMemcpyDeviceToDevice, st);
        }
        e->gr_read(e->d_hc_head_, e->r_, e->xn_, e->xq_, nullptr, 1);
        flush_pending_moe_combine();
    });
    return true;
}

bool sym_pp_draft_batch_fused_argmax(Qwen4* e, const int* seqs, const int32_t* tokens, int m,
                                     Likeliest* d_dst, Likeliest* h_dst,
                                     int drbt_slot = 0,
                                     bool persist_own = false) {
    const bool must_save = (3 <= e->opt_.window) && persist_own;
    const bool can_fuse = (!e->opt_.dump && !must_save && !e->df2_);
    std::vector<int> wkey;
    if (allow_graph) {
        wkey.push_back(0x44524254);
        wkey.push_back(int(must_save));
        wkey.push_back(int(can_fuse));
    }
    sym_pp_exec_graph(e, wkey, allow_graph, [&] {
        g_allow_defer_moe_combine = can_fuse;
        e->layer_tail(L, il, m);
        g_allow_defer_moe_combine = false;
        if (must_save) {
            flush_pending_moe_combine();
            for (int k = 0; k < m; ++k) {
                float* own_k = e->seq_state(seqs[k], e->hn_) + e->hc_dim_;
                cudaMemcpyAsync(own_k, e->r_, size_t(e->hc_dim_) * sizeof(float), cudaMemcpyDeviceToDevice, st);
            }
        }
        e->gr_read(e->d_hc_head_, e->r_, e->xn_, e->xq_, nullptr, m);
        flush_pending_moe_combine();
    });
    return true;
}

bool sym_pp_draft_rows1_step0_fused_argmax(Qwen4* e, int32_t tok_keep, int32_t tok_next,
                                           Likeliest* d_dst, Likeliest* h_dst,
                                           int dst_slot, int host_slot,
                                           int split_blocks = 0,
                                           bool save_state = false) {
    const bool do_save = save_state && (2 < e->opt_.window);
    const bool do_defer = (!e->df2_ && !do_save && !e->opt_.dump);
    std::vector<int> wkey = {0x44525732, e->bound_, (do_save ? 1 : 0) | (do_defer ? 2 : 0)};
    sym_pp_exec_graph(e, wkey, true, [&] {
        g_allow_defer_moe_combine = do_defer;
        e->layer_tail(L, il, 1);
        g_allow_defer_moe_combine = false;
        if (do_save) {
            flush_pending_moe_combine();
            cudaMemcpyAsync(e->hn_ + dh, e->r_, size_t(e->hc_dim_) * sizeof(float), cudaMemcpyDeviceToDevice, st);
        }
        e->gr_read(e->d_hc_head_, e->r_, e->xn_, e->xq_, nullptr, 1);
        flush_pending_moe_combine();
    });
    return true;
}

int32_t musa_sym_pp_draft(Engine* e, int32_t token, int step_idx, float* prob) {
    if (e->next_) {
        if (sym_pp_draft_step_fused_argmax(q4_1, token, step_idx, e1->d_picks_, e1->h_picks_,
                                           0, 0, split_b, (step_idx + 2 < e1->opt_.window))) {
            return e1->h_picks_[0].token;
        }
        return e->next_->draft(token, step_idx, prob);
    }
    if (!sym_pp_draft_step_fused_argmax(q4, token, step_idx, e->d_picks_, e->h_picks_,
                                        0, 0, 0, (e->opt_.window >= step_idx + 3))) {
        return original_sym_draft(e, token, step_idx, prob);
    }
    return e->h_picks_[0].token;
}

void musa_sym_pp_draft_many(Engine* e0, const int* seqs, const int32_t* tokens, int n, int32_t* guesses) {
    if (!sym_pp_draft_step_fused_argmax(q4_1, tokens[0], 0, e1->d_picks_, e1->h_picks_, 0, 0, 0, false)) {
        e1->draft_step(tokens[0], 0);
    }
}

void musa_sym_pp_bgen_mtp_packed_tiktok() {
    auto launch_draft_one = [&](int idx, int dst_off, int host_slot) -> bool {
        return sym_pp_draft_step_fused_argmax(q4_1, sl.next, 0, e1->d_picks_, e1->h_picks_, dst_off, host_slot, 0, false);
    };
    // Omit 8th arg -> safely relies on R01 DRBT default `false`
    sym_pp_draft_batch_fused_argmax(q4_1, sub_seqs, sub_toks, sub_m, ded_d_picks, ded_h_picks, drbt_slot);
}

void musa_sym_pp_bgen_mtp_tiktok() {
    auto launch_draft_slot_step = [&](int idx, int32_t tok, int step_i, int dst_off, int host_slot,
                                      cudaEvent_t ev_mark, int split_blocks = 0,
                                      bool* gpu0_armed = nullptr,
                                      bool keep_own_arg = false) -> bool {
        return sym_pp_draft_step_fused_argmax(
            q4_1, tok, step_i, e1->d_picks_ + dst_off, e1->h_picks_ + dst_off,
            dst_off, host_slot, split_blocks, keep_own_arg);
    };
    auto launch_draft_slot = [&](int idx, int dst_off, int host_slot, cudaEvent_t ev_mark,
                                 int split_blocks = 0, bool* gpu0_armed = nullptr) -> bool {
        // Omit 9th arg -> safely relies on R07 default `false`
        return launch_draft_slot_step(idx, sl.next, 0, dst_off, host_slot, ev_mark, split_blocks, gpu0_armed);
    };
    if (want_wlen3_cur) {
        const bool ok0 = launch_draft_slot_step(cur, sl_cur.next, 0, dr0_dst, mb_cur, ev_dr, 0, nullptr, true);
        // Omit 9th arg on step_i=1 -> safely relies on R07 default `false`
        const bool ok1 = ok0 && launch_draft_slot_step(cur, g_next, 1, kDr1Dst, mb_cur, ev_dr, 0, nullptr);
    } else {
        // Omit 9th arg on DRW2 -> safely relies on R01 DRW2 default `false`
        drw2_ok = sym_pp_draft_rows1_step0_fused_argmax(
            q4_1, S[cur].toks[1], sl_cur.next, e1->d_picks_ + dr0_dst, e1->h_picks_ + dr0_dst,
            dr0_dst, mb_cur, 0);
    }
}
"""


def _sub_once(src: str, old: str, new: str) -> str:
    idx = src.find(old)
    if idx < 0:
        raise AssertionError(f"Mutant anchor not found: {old!r}")
    return src[:idx] + new + src[idx + len(old) :]


def _sub_nth(src: str, old: str, new: str, nth: int) -> str:
    pos = -1
    for _ in range(nth):
        pos = src.find(old, pos + 1)
        if pos < 0:
            raise AssertionError(f"Mutant anchor #{nth} not found: {old!r}")
    return src[:pos] + new + src[pos + len(old) :]


# Compact table of 29 targeted single-point source mutants covering all R01..R07
MUTANT_TABLE: Tuple[Tuple[str, Callable[[str], str], str], ...] = (
    # R01: signatures & poka-yoke defaults
    ("M01_drft_missing_need_own_param", lambda s: _sub_once(s, "int split_blocks = 0,\n                                    bool need_own = true)", "int split_blocks = 0)"), "R01_DRFT_SIG"),
    ("M02_drft_default_false", lambda s: _sub_once(s, "bool need_own = true)", "bool need_own = false)"), "R01_DRFT_DEFAULT"),
    ("M03_drbt_missing_need_own_param", lambda s: _sub_once(s, "int drbt_slot = 0,\n                                     bool need_own = false)", "int drbt_slot = 0)"), "R01_DRBT_SIG"),
    ("M04_drbt_default_true", lambda s: _sub_once(s, "int drbt_slot = 0,\n                                     bool need_own = false)", "int drbt_slot = 0,\n                                     bool need_own = true)"), "R01_DRBT_DEFAULT"),
    ("M05_drw2_missing_need_own_param", lambda s: _sub_once(s, "int split_blocks = 0,\n                                           bool need_own = false)", "int split_blocks = 0)"), "R01_DRW2_SIG"),
    ("M06_drw2_default_true", lambda s: _sub_once(s, "int split_blocks = 0,\n                                           bool need_own = false)", "int split_blocks = 0,\n                                           bool need_own = true)"), "R01_DRW2_DEFAULT"),
    # R02: save_own, defer_head, and flush-before-own ordering
    ("M07_drft_save_own_legacy_window_only", lambda s: _sub_nth(s, "const bool save_own = need_own && (e->opt_.window > 2);", "const bool save_own = (e->opt_.window > 2);", 1), "R02_SAVE_OWN_DRFT"),
    ("M08_drbt_save_own_off_by_one_ge2", lambda s: _sub_nth(s, "const bool save_own = need_own && (e->opt_.window > 2);", "const bool save_own = need_own && (e->opt_.window >= 2);", 2), "R02_SAVE_OWN_DRBT"),
    ("M09_drw2_defer_head_legacy_window_le2", lambda s: _sub_nth(s, "const bool defer_head = (!e->df2_ && !e->opt_.dump && !save_own);", "const bool defer_head = (!e->df2_ && !e->opt_.dump && e->opt_.window <= 2);", 3), "R02_DEFER_HEAD_DRW2"),
    ("M10_drft_defer_head_missing_df2", lambda s: _sub_nth(s, "const bool defer_head = (!e->df2_ && !e->opt_.dump && !save_own);", "const bool defer_head = (!e->opt_.dump && !save_own);", 1), "R02_DEFER_HEAD_DRFT"),
    ("M11_drbt_defer_head_missing_dump", lambda s: _sub_nth(s, "const bool defer_head = (!e->df2_ && !e->opt_.dump && !save_own);", "const bool defer_head = (!e->df2_ && !save_own);", 2), "R02_DEFER_HEAD_DRBT"),
    ("M12_drft_own_copy_missing_flush", lambda s: _sub_nth(s, "if (save_own) {\n            flush_pending_moe_combine();", "if (save_own) {\n            /* dropped flush */", 1), "R02_OWN_FLUSH_DRFT"),
    ("M13_drw2_own_copy_flush_after_copy", lambda s: _sub_once(s, "if (save_own) {\n            flush_pending_moe_combine();\n            (void)cudaMemcpyAsync(e->hn_ + dh, e->r_, size_t(e->hc_dim_) * sizeof(float), cudaMemcpyDeviceToDevice, st);\n        }", "if (save_own) {\n            (void)cudaMemcpyAsync(e->hn_ + dh, e->r_, size_t(e->hc_dim_) * sizeof(float), cudaMemcpyDeviceToDevice, st);\n            flush_pending_moe_combine();\n        }"), "R02_OWN_FLUSH_DRW2_ORDER"),
    # R03: wkey physical isolation
    ("M14_drft_wkey_missing_flags", lambda s: _sub_nth(s, "wkey.push_back((save_own ? 1 : 0) | (defer_head ? 2 : 0));", "// dropped flags", 1), "R03_WKEY_DRFT"),
    ("M15_drbt_wkey_legacy_window_gt2", lambda s: _sub_nth(s, "wkey.push_back((save_own ? 1 : 0) | (defer_head ? 2 : 0));", "wkey.push_back(((e->opt_.window > 2) ? 1 : 0) | (defer_head ? 2 : 0));", 2), "R03_WKEY_DRBT_LEGACY_WINDOW"),
    ("M16_drw2_wkey_missing_defer_head", lambda s: _sub_nth(s, "wkey.push_back((save_own ? 1 : 0) | (defer_head ? 2 : 0));", "wkey.push_back(save_own ? 1 : 0);", 3), "R03_WKEY_DRW2_NO_DEFER_HEAD"),
    # R04: bracketing, no early flush, mandatory fallback flush
    ("M17_drft_missing_defer_reset", lambda s: _sub_nth(s, "e->layer_tail(L, il, 1);\n        g_allow_defer_moe_combine = false;", "e->layer_tail(L, il, 1);", 1), "R04_DEFER_BRACKET_DRFT"),
    ("M18_drbt_uncond_early_flush", lambda s: _sub_once(s, "e->layer_tail(L, il, m);\n        g_allow_defer_moe_combine = false;", "e->layer_tail(L, il, m);\n        g_allow_defer_moe_combine = false;\n        flush_pending_moe_combine();"), "R04_EARLY_FLUSH_DRBT"),
    ("M19_drw2_missing_post_head_flush", lambda s: _sub_nth(s, "e->gr_read(e->d_hc_head_, e->r_, e->xn_, e->xq_, nullptr, 1);\n        flush_pending_moe_combine();", "e->gr_read(e->d_hc_head_, e->r_, e->xn_, e->xq_, nullptr, 1);", 2), "R04_POST_HEAD_FLUSH_DRW2"),
    # R05: single-stream musa_sym_pp_draft
    ("M20_single_draft_next_hardcoded_false", lambda s: _sub_once(s, "(e1->opt_.window > i + 2)", "false"), "R05_SINGLE_DRAFT_NEXT"),
    ("M21_single_draft_local_off_by_one", lambda s: _sub_once(s, "(e->opt_.window > i + 2)", "(e->opt_.window > i + 1)"), "R05_SINGLE_DRAFT_LOCAL"),
    ("M22_single_draft_local_omitted_arg", lambda s: _sub_once(s, "0, 0, 0, (e->opt_.window > i + 2))", "0, 0, 0)"), "R05_SINGLE_DRAFT_LOCAL"),
    # R06: multi-stream single-step paths
    ("M23_draft_many_omitted_false", lambda s: _sub_once(s, "slot_off, slot_off, 0, false))", "slot_off, slot_off, 0))"), "R06_DRAFT_MANY"),
    ("M24_packed_launch_draft_one_true", lambda s: _sub_once(s, "dst_off, host_slot, 0, false))", "dst_off, host_slot, 0, true))"), "R06_LAUNCH_DRAFT_ONE"),
    ("M25_packed_drbt_call_true", lambda s: _sub_once(s, "ded_d_picks, ded_h_picks, drbt_slot, false))", "ded_d_picks, ded_h_picks, drbt_slot, true))"), "R06_DRBT_CALL"),
    ("M26_tiktok_drw2_call_true", lambda s: _sub_once(s, "dr0_dst, mb_cur, 0, false);", "dr0_dst, mb_cur, 0, true);"), "R06_DRW2_CALL"),
    # R07: B=2 want_wlen3_cur 2-step split
    ("M27_launch_slot_step_no_forward", lambda s: _sub_once(s, "dst_off, host_slot, split_blocks, need_own));", "dst_off, host_slot, split_blocks, false));"), "R07_LAUNCH_STEP_FORWARD"),
    ("M28_wlen3_step0_false", lambda s: _sub_once(s, "launch_draft_slot_step(cur, sl_cur.next, 0, dr0_dst, mb_cur, ev_dr, 0, nullptr, true);", "launch_draft_slot_step(cur, sl_cur.next, 0, dr0_dst, mb_cur, ev_dr, 0, nullptr, false);"), "R07_WLEN3_STEP0"),
    ("M29_wlen3_step1_true", lambda s: _sub_once(s, "launch_draft_slot_step(cur, g_next, 1, kDr1Dst, mb_cur, ev_dr, 0, nullptr, false);", "launch_draft_slot_step(cur, g_next, 1, kDr1Dst, mb_cur, ev_dr, 0, nullptr, true);"), "R07_WLEN3_STEP1"),
    ("M30_launch_slot_step_default_true", lambda s: _sub_once(s, "bool* gpu0_armed = nullptr,\n                                      bool need_own = false)", "bool* gpu0_armed = nullptr,\n                                      bool need_own = true)"), "R07_LAUNCH_STEP_PARAM"),
    # Extra high-adversity mutants: wkey bit-collisions & stale `if (window > 2)` guard
    ("M31_drft_wkey_bit_collision_or", lambda s: _sub_nth(s, "wkey.push_back((save_own ? 1 : 0) | (defer_head ? 2 : 0));", "wkey.push_back((save_own || defer_head) ? 1 : 0);", 1), "R03_WKEY_DRFT_COLLISION"),
    ("M32_drbt_wkey_bit_collision_sum", lambda s: _sub_nth(s, "wkey.push_back((save_own ? 1 : 0) | (defer_head ? 2 : 0));", "wkey.push_back((save_own ? 1 : 0) + (defer_head ? 1 : 0));", 2), "R03_WKEY_DRBT_COLLISION"),
    ("M33_drft_if_uses_legacy_window_gt2", lambda s: _sub_nth(s, "if (save_own) {", "if (e->opt_.window > 2) {", 1), "R02_SAVE_OWN_DRFT_IF"),
)


# =============================================================================
# Part 4: Test Suites (CCT Oracle, Adversarial Witnesses, Meta-QA, Live Repo)
# =============================================================================


class WaveM10ICCTOracleTest(unittest.TestCase):
    """Algorithm-G Constrained Combinatorial behavioral oracle across all axes and callers."""

    def test_full_24_state_cartesian_matrix_across_all_three_kernels(self) -> None:
        """Exhaustively verify (window in {2,4,8}) x (df2 in {0,1}) x (dump in {0,1}) x (need_own in {0,1})."""
        axes = itertools.product(("DRFT", "DRBT", "DRW2"), (2, 4, 8), (False, True), (False, True), (False, True))
        checked = 0
        for kind, window, df2, dump, need_own in axes:
            m = 4 if kind == "DRBT" else 1
            mach = DraftGraphMachine()
            out = mach.run(kind=kind, window=window, df2=df2, dump=dump, need_own=need_own, m=m)
            exp_save = need_own and (window > 2)
            exp_defer = (not df2) and (not dump) and (not exp_save)
            exp_bytes = (DraftGraphMachine.OWN_BYTES_PER_ROW * m) if exp_save else 0

            with self.subTest(kind=kind, window=window, df2=df2, dump=dump, need_own=need_own):
                self.assertEqual(out.save_own, exp_save)
                self.assertEqual(out.defer_head, exp_defer)
                self.assertEqual(out.moe_combine_fused, exp_defer)
                self.assertEqual(out.own_d2d_bytes, exp_bytes)
                self.assertTrue(out.own_written_exact)
                self.assertTrue(out.head_residual_exact)
                # Mutual exclusion invariant: save_own and defer_head can NEVER both be true.
                self.assertFalse(out.save_own and out.defer_head)
            checked += 1
        self.assertEqual(checked, 3 * 24)

    def test_wkey_injectivity_across_save_own_and_defer_head_modes(self) -> None:
        """Same (kind, bound, i==0) MUST map to distinct wkeys for distinct (save_own, defer_head) pairs."""
        # Valid reachable (save_own, defer_head) pairs: (F, T), (F, F), (T, F).
        configs = (
            ("fused_no_own", 8, False, False, False, (False, True)),
            ("df2_no_own", 8, True, False, False, (False, False)),
            ("save_own_no_fuse", 8, False, False, True, (True, False)),
        )
        for kind in ("DRFT", "DRBT", "DRW2"):
            m = 2 if kind == "DRBT" else 1
            mach = DraftGraphMachine()
            seen: Dict[Tuple[int, ...], Tuple[bool, bool]] = {}
            for label, win, df2, dump, need_own, exp_pair in configs:
                out = mach.run(kind=kind, window=win, df2=df2, dump=dump, need_own=need_own, m=m)
                with self.subTest(kind=kind, label=label):
                    self.assertEqual((out.save_own, out.defer_head), exp_pair)
                    self.assertFalse(out.cache_hit, f"{kind}/{label} collided with prior graph {out.wkey}")
                    self.assertNotIn(out.wkey, seen)
                    seen[out.wkey] = exp_pair

    def test_all_nine_caller_scenarios_table_driven(self) -> None:
        """Table-driven verification of all 9 real caller paths under default window=8 and boundary windows."""
        # 1) Single-stream chained MTP (`musa_sym_pp_draft` e->next_ & local) across window in {2, 3, 4, 8}
        for window in (2, 3, 4, 8):
            mach = DraftGraphMachine()
            chain = mach.run_single_stream_chain(window)
            self.assertEqual(len(chain), window - 1)
            for i, out in enumerate(chain):
                is_last = (i == window - 2)
                with self.subTest(scenario="single_stream_chain", window=window, step_i=i):
                    self.assertEqual(out.input_source, "hn" if i == 0 else "own")
                    self.assertTrue(out.own_read_fresh, f"step {i} read stale own")
                    self.assertEqual(out.save_own, not is_last)
                    self.assertEqual(out.defer_head, is_last)
                    self.assertEqual(out.moe_combine_fused, is_last)
                    self.assertEqual(out.own_d2d_bytes, 0 if is_last else 32768)
                    self.assertTrue(out.head_residual_exact)

        # 2) Single-step multi-stream paths under default window=8 (ALL must fuse with 0B own copy)
        multistream_rows = (
            ("draft_many", "DRFT", 1, False),
            ("packed_launch_draft_one", "DRFT", 1, False),
            ("packed_drbt_m2", "DRBT", 2, None),  # relies on DRBT default false
            ("packed_drbt_m4", "DRBT", 4, False),
            ("tiktok_drw2", "DRW2", 1, None),  # relies on DRW2 default false
            ("tiktok_launch_draft_slot", "DRFT", 1, False),
        )
        for name, kind, m, need_own in multistream_rows:
            mach = DraftGraphMachine()
            out = mach.run(kind=kind, window=8, df2=False, dump=False, need_own=need_own, m=m)
            with self.subTest(scenario=name):
                self.assertFalse(out.save_own)
                self.assertTrue(out.defer_head)
                self.assertTrue(out.moe_combine_fused)
                self.assertEqual(out.own_d2d_bytes, 0)
                self.assertTrue(out.head_residual_exact)

        # 3) B=2 want_wlen3_cur 2-step split + hot-switching with 1-step on same bound_=0
        mach = DraftGraphMachine()
        # First warm 1-step graph (i=0, need_own=False -> defer_head=True)
        one_step_a = mach.run(kind="DRFT", window=8, df2=False, dump=False, need_own=False, step_i=0, bound=0)
        self.assertTrue(one_step_a.moe_combine_fused)
        self.assertEqual(one_step_a.own_d2d_bytes, 0)

        # Switch to wlen3 (i=0 need_own=True -> i=1 need_own=False) on the EXACT same bound_=0!
        w0, w1 = mach.run_b2_wlen3_pair(window=8, bound=0)
        self.assertFalse(w0.cache_hit, "wlen3 step_i=0 MUST NOT collide with 1-step graph!")
        self.assertTrue(w0.save_own)
        self.assertFalse(w0.defer_head)
        self.assertEqual(w0.own_d2d_bytes, 32768)

        self.assertTrue(w1.own_read_fresh, "wlen3 step_i=1 MUST read fresh own written by step_i=0!")
        self.assertFalse(w1.save_own)
        self.assertTrue(w1.defer_head)
        self.assertTrue(w1.moe_combine_fused)
        self.assertEqual(w1.own_d2d_bytes, 0)

        # Switch back to 1-step -> hits its own isolated fused graph!
        one_step_b = mach.run(kind="DRFT", window=8, df2=False, dump=False, need_own=False, step_i=0, bound=0)
        self.assertTrue(one_step_b.cache_hit)
        self.assertTrue(one_step_b.moe_combine_fused)
        self.assertEqual(one_step_b.own_d2d_bytes, 0)


class WaveM10IAdversarialWitnessTest(unittest.TestCase):
    """8 concrete adversarial counterexamples proving real failure modes caught by R01..R07."""

    def test_c1_legacy_window8_dead_code_kills_all_multistream_fusion(self) -> None:
        bad = DraftGraphMachine(FaultProfile(legacy_window_le_2=True))
        for kind, m in (("DRFT", 1), ("DRBT", 4), ("DRW2", 1)):
            out = bad.run(kind=kind, window=8, df2=False, dump=False, need_own=False, m=m)
            self.assertFalse(out.moe_combine_fused, f"C1: legacy gate dead-codes fusion on {kind}")
            self.assertEqual(out.own_d2d_bytes, 32768 * m)

    def test_c2_drft_wkey_collision_causes_wlen3_step1_stale_own_corruption(self) -> None:
        bad = DraftGraphMachine(FaultProfile(drop_save_own_from_wkey=True, drop_defer_from_wkey=True))
        # Warm 1-step graph at (bound=0, i=0)
        bad.run(kind="DRFT", window=8, df2=False, dump=False, need_own=False, step_i=0, bound=0)
        # wlen3 step_i=0 collides with 1-step graph -> skips writing own -> step_i=1 reads stale garbage!
        w0, w1 = bad.run_b2_wlen3_pair(window=8, bound=0)
        self.assertTrue(w0.cache_hit)
        self.assertFalse(w0.save_own)
        self.assertFalse(w1.own_read_fresh, "C2 witness: wkey collision silently feeds stale own to step_i=1")

    def test_c3_wlen3_step0_false_corrupts_step1_own_read(self) -> None:
        bad = DraftGraphMachine(FaultProfile(wlen3_step0_need_own_false=True))
        w0, w1 = bad.run_b2_wlen3_pair(window=8, bound=0)
        self.assertFalse(w0.save_own)
        self.assertFalse(w1.own_read_fresh, "C3 witness: step_i=0 need_own=false breaks step_i=1")

    def test_c4_single_draft_hardcoded_false_breaks_chained_mtp(self) -> None:
        bad = DraftGraphMachine(FaultProfile(single_draft_hardcoded_false=True))
        chain = bad.run_single_stream_chain(window=8)
        self.assertTrue(chain[0].own_read_fresh)
        self.assertFalse(chain[1].own_read_fresh, "C4 witness: hardcoded false corrupts single-stream i=1")

    def test_c5_save_own_missing_flush_drops_moe_residual_in_own(self) -> None:
        # Realistic double-failure witness: defer_head omits `!save_own` AND `if (save_own)` drops flush
        # -> pending MoE residual is still deferred during cudaMemcpyAsync, so `own` copies stale pre-MoE r_!
        bad = DraftGraphMachine(
            FaultProfile(omit_not_save_own_in_defer_head=True, skip_flush_before_own=True)
        )
        w0, w1 = bad.run_b2_wlen3_pair(window=8, bound=0)
        self.assertTrue(w0.save_own)
        self.assertTrue(w0.defer_head)
        self.assertFalse(w0.own_written_exact, "C5 witness: missing flush copies pre-MoE residual into own")
        self.assertFalse(w1.own_read_fresh)
        # Meanwhile, defense-in-depth with flush enabled saves exact `own` even if defer_head were armed
        flushed = DraftGraphMachine(
            FaultProfile(omit_not_save_own_in_defer_head=True, skip_flush_before_own=False)
        )
        f0, f1 = flushed.run_b2_wlen3_pair(window=8, bound=0)
        self.assertTrue(f0.own_written_exact and f1.own_read_fresh)

    def test_c6_drft_default_false_violates_poka_yoke_for_omitting_chained_caller(self) -> None:
        # Healthy poka-yoke default (true) preserves chained own when caller omits need_own
        good = DraftGraphMachine()
        good.reset_own_stale(0)
        g0 = good.run(kind="DRFT", window=8, df2=False, dump=False, need_own=None, step_i=0)
        g1 = good.run(kind="DRFT", window=8, df2=False, dump=False, need_own=None, step_i=1)
        self.assertTrue(g0.save_own and g1.own_read_fresh)

        # Broken default (false) silently drops own for any omitting chained caller
        bad = DraftGraphMachine(FaultProfile(drft_default_false=True))
        bad.reset_own_stale(0)
        b0 = bad.run(kind="DRFT", window=8, df2=False, dump=False, need_own=None, step_i=0)
        b1 = bad.run(kind="DRFT", window=8, df2=False, dump=False, need_own=None, step_i=1)
        self.assertFalse(b0.save_own)
        self.assertFalse(b1.own_read_fresh, "C6 witness: DRFT default=false silently breaks omitting caller")

    def test_c7_unconditional_early_flush_silently_kills_fusion(self) -> None:
        bad = DraftGraphMachine(FaultProfile(uncond_early_flush=True))
        out = bad.run(kind="DRW2", window=8, df2=False, dump=False, need_own=False)
        self.assertTrue(out.defer_head)
        self.assertTrue(out.head_residual_exact)
        self.assertFalse(out.moe_combine_fused, "C7 witness: unconditional early flush destroys fusion")

    def test_c8_last_step_need_own_true_wastes_32kib_and_loses_fusion(self) -> None:
        bad_wlen3 = DraftGraphMachine(FaultProfile(wlen3_step1_need_own_true=True))
        _, w1 = bad_wlen3.run_b2_wlen3_pair(window=8)
        self.assertTrue(w1.save_own)
        self.assertFalse(w1.moe_combine_fused)
        self.assertEqual(w1.own_d2d_bytes, 32768)

        bad_single = DraftGraphMachine(FaultProfile(single_draft_hardcoded_true=True))
        chain = bad_single.run_single_stream_chain(window=8)
        self.assertFalse(chain[-1].moe_combine_fused, "C8 witness: last step i=window-2 loses fusion")
        self.assertEqual(chain[-1].own_d2d_bytes, 32768)


class WaveM10IMetaQATest(unittest.TestCase):
    """Closed-loop Meta-QA: 0 false positives on 2 heterogeneous goldens + 100% kill on 33 mutants."""

    def test_zero_false_positives_on_two_heterogeneous_goldens(self) -> None:
        for name, src in (("Golden_A_compact", GOLDEN_A_SEAMS), ("Golden_B_heterogeneous", GOLDEN_B_HETEROGENEOUS)):
            with self.subTest(golden=name):
                errs = audit_wave_m10i(src)
                self.assertEqual(errs, [], f"{name} produced unexpected false positive(s): {errs}")

    def test_all_33_single_point_mutants_killed_with_precise_codes(self) -> None:
        self.assertEqual(len(MUTANT_TABLE), 33)
        for mutant_name, mutate_fn, expected_code_prefix in MUTANT_TABLE:
            with self.subTest(mutant=mutant_name):
                mutated = mutate_fn(GOLDEN_A_SEAMS)
                self.assertNotEqual(mutated, GOLDEN_A_SEAMS, f"{mutant_name} was a no-op")
                errs = audit_wave_m10i(mutated)
                self.assertTrue(
                    errs,
                    f"Mutant {mutant_name} survived audit_wave_m10i! Expected prefix {expected_code_prefix}",
                )
                self.assertTrue(
                    any(e.startswith(expected_code_prefix) for e in errs),
                    f"Mutant {mutant_name} killed with wrong code(s) {errs}; expected prefix {expected_code_prefix}",
                )

    def test_cct_ordered_requirement_subsets_coverage_matrix(self) -> None:
        """Compact table-driven verification of high-risk cross-requirement subsets of 2^7 (R01..R07)."""
        # Each row pairs an ordered requirement subset with a concrete composite witness on GOLDEN_A_SEAMS
        # that exercises simultaneous interaction across every requirement in the subset.
        cct_subsets: Tuple[Tuple[Tuple[str, ...], Callable[[str], str], Tuple[str, ...]], ...] = (
            # {R01, R06}: DRFT default flipped false + draft_many omits arg (silent reliance trap!)
            (
                ("R01", "R06"),
                lambda s: _sub_once(
                    _sub_once(s, "bool need_own = true)", "bool need_own = false)"),
                    "slot_off, slot_off, 0, false))",
                    "slot_off, slot_off, 0))",
                ),
                ("R01_DRFT_DEFAULT", "R06_DRAFT_MANY"),
            ),
            # {R02, R03, R04}: DRFT legacy window>2 + missing wkey flags + early flush
            (
                ("R02", "R03", "R04"),
                lambda s: _sub_nth(
                    _sub_nth(
                        _sub_nth(
                            s,
                            "const bool save_own = need_own && (e->opt_.window > 2);",
                            "const bool save_own = (e->opt_.window > 2);",
                            1,
                        ),
                        "wkey.push_back((save_own ? 1 : 0) | (defer_head ? 2 : 0));",
                        "// dropped flags",
                        1,
                    ),
                    "e->layer_tail(L, il, 1);\n        g_allow_defer_moe_combine = false;",
                    "e->layer_tail(L, il, 1);\n        g_allow_defer_moe_combine = false;\n        flush_pending_moe_combine();",
                    1,
                ),
                ("R02_SAVE_OWN_DRFT", "R03_WKEY_DRFT", "R04_EARLY_FLUSH_DRFT"),
            ),
            # {R01, R05, R07}: Single-stream off-by-one + wlen3 step0 false + launch_slot_step default true
            (
                ("R01", "R05", "R07"),
                lambda s: _sub_once(
                    _sub_once(
                        _sub_once(s, "bool need_own = true)", "bool need_own = false)"),
                        "(e1->opt_.window > i + 2)",
                        "(e1->opt_.window > i + 3)",
                    ),
                    "launch_draft_slot_step(cur, sl_cur.next, 0, dr0_dst, mb_cur, ev_dr, 0, nullptr, true);",
                    "launch_draft_slot_step(cur, sl_cur.next, 0, dr0_dst, mb_cur, ev_dr, 0, nullptr, false);",
                ),
                ("R01_DRFT_DEFAULT", "R05_SINGLE_DRAFT_NEXT", "R07_WLEN3_STEP0"),
            ),
            # {R03, R06, R07}: DRFT wkey bit-collision + DRW2 true + wlen3 step1 true
            (
                ("R03", "R06", "R07"),
                lambda s: _sub_once(
                    _sub_once(
                        _sub_nth(
                            s,
                            "wkey.push_back((save_own ? 1 : 0) | (defer_head ? 2 : 0));",
                            "wkey.push_back((save_own || defer_head) ? 1 : 0);",
                            1,
                        ),
                        "dr0_dst, mb_cur, 0, false);",
                        "dr0_dst, mb_cur, 0, true);",
                    ),
                    "launch_draft_slot_step(cur, g_next, 1, kDr1Dst, mb_cur, ev_dr, 0, nullptr, false);",
                    "launch_draft_slot_step(cur, g_next, 1, kDr1Dst, mb_cur, ev_dr, 0, nullptr, true);",
                ),
                ("R03_WKEY_DRFT_COLLISION", "R06_DRW2_CALL", "R07_WLEN3_STEP1"),
            ),
        )
        covered_reqs = set()
        for subset, mutate_fn, expected_prefixes in cct_subsets:
            covered_reqs.update(subset)
            with self.subTest(subset=subset):
                errs = audit_wave_m10i(mutate_fn(GOLDEN_A_SEAMS))
                for pfx in expected_prefixes:
                    self.assertTrue(
                        any(e.startswith(pfx) for e in errs),
                        f"Subset {subset} missed expected prefix {pfx} in {errs}",
                    )
        self.assertEqual(covered_reqs, set(ORDERED_REQUIREMENTS))


class WaveM10ILiveRepoContractTest(unittest.TestCase):
    """Live static contract audit against `features/grouped-moe/src/seams.cpp`."""

    def test_live_seams_cpp_satisfies_wave_m10i_r01_to_r07(self) -> None:
        self.assertTrue(SEAMS_PATH.is_file(), f"Missing {SEAMS_PATH}")
        src = SEAMS_PATH.read_text(encoding="utf-8")
        errs = audit_wave_m10i(src)
        self.assertEqual(
            errs,
            [],
            "Live `features/grouped-moe/src/seams.cpp` violated Wave M10-I contract(s):\n  - "
            + "\n  - ".join(errs),
        )


if __name__ == "__main__":
    unittest.main()
