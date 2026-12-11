#!/usr/bin/env python3
"""Wave M10-C Adversarial QA Suite: Packed MTP P0-1/P0-2/P1-1a & wlen Rollback P0 Fix.

Ordered Requirements (N = 6):
  R01  HOST_AT_8_SLOTS_ZERO_LEAK
       musa_sym_pp.hip: kSymPpHostAtSlots == 8 (power of 2), full-array zero-init
       for ev_h2d_done / h2d_armed / h_at, and all init/cleanup/mask paths bound to
       kSymPpHostAtSlots (no hardcoded 4 / & 3 / & 1 leaks or aliasing).
  R02  DRBT_AT_SLOT_AND_HR_PHYSICAL_ISOLATION
       seams.cpp::sym_pp_draft_batch_fused_argmax: backward-compatible drbt_slot = 0,
       at_slot in [4..5] shared identically by host_at / wait_h2d / mark_h2d,
       h_r_ isolated into [12..19] with 2x2 ev_drbt_hr events + capacity guard >= 20
       falling back safely to [0..m-1] + e->ev_hr_.
  R03  DRBT_DEFER_HEAD_GRAPH_CONTRACT
       seams.cpp::sym_pp_draft_batch_fused_argmax: defer_head = (!df2_ && !dump &&
       window <= 2), g_allow_defer_moe_combine scoped tightly around layer_tail,
       wkey distinguishes defer_head, window > 2 flushes before own_k copy, and
       gr_read(d_hc_head_) is followed by fallback flush_pending_moe_combine().
  R04  WLEN_OVERWRITE_ROLLBACK_P0_BUGFIX
       seams.cpp::musa_sym_pp_bgen_mtp_packed_tiktok: keep_slot_gpu0 takes explicit
       prev_wlen (never reads mutable S[idx].wlen for rollback/truncate), and all call
       sites (prime failure, main beat hook, final drain) pass pre-overwrite prev_wlen.
  R05  DEFERRED_GROUP_EMIT_AND_EXACT_ONCE_OVERLAP_HOOK
       seams.cpp::musa_sym_pp_bgen_mtp_packed_tiktok: PendingGroupEmit (>= 12 entries:
       4 slots x (2 BT + 1 BDONE)) + idempotent flush + RAII flush guard; draft_group
       passes drbt_slot to DRBT, runs on_gpu1_queued exactly once via run_hook_once
       after GPU1 enqueue and before ev_dr sync & wlen overwrite, and restores dev 1.
  R06  META_QA_AND_LIVE_AUDIT
       Closed-loop Meta-QA (3 heterogeneous legal styles = 0 FP; 30 single-point
       adversarial mutants = 100% targeted kill) + live repo contract audit.
"""

from __future__ import annotations

import pathlib
import re
import unittest
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Tuple

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
MUSA_SYM_PP_HIP = REPO_ROOT / "features" / "grouped-moe" / "src" / "musa_sym_pp.hip"
SEAMS_CPP = REPO_ROOT / "features" / "grouped-moe" / "src" / "seams.cpp"

REQUIREMENTS: Tuple[str, ...] = (
    "R01_HOST_AT_8_SLOTS_ZERO_LEAK",
    "R02_DRBT_AT_SLOT_AND_HR_PHYSICAL_ISOLATION",
    "R03_DRBT_DEFER_HEAD_GRAPH_CONTRACT",
    "R04_WLEN_OVERWRITE_ROLLBACK_P0_BUGFIX",
    "R05_DEFERRED_GROUP_EMIT_AND_EXACT_ONCE_OVERLAP_HOOK",
    "R06_META_QA_AND_LIVE_AUDIT",
)


# ---------------------------------------------------------------------------
# C++ Lexical Scrubbing & Balanced Block Extraction (No Fragile Line Regex)
# ---------------------------------------------------------------------------

def strip_cpp_comments_and_strings(src: str, keep_strings: bool = False) -> str:
    """Replace comments (and optionally string/char literals) with spaces, preserving offsets."""
    out: List[str] = []
    n = len(src)
    i = 0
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
            while i + 1 < n and not (src[i] == "*" and src[i + 1] == "/"):
                out.append("\n" if src[i] == "\n" else " ")
                i += 1
            if i + 1 < n:
                out.append("  ")
                i += 2
        elif ch in ('"', "'"):
            q = ch
            out.append(ch if keep_strings else " ")
            i += 1
            while i < n:
                c = src[i]
                if c == "\\" and i + 1 < n:
                    out.append(src[i : i + 2] if keep_strings else "  ")
                    i += 2
                    continue
                out.append(c if keep_strings else ("\n" if c == "\n" else " "))
                i += 1
                if c == q:
                    break
        else:
            out.append(ch)
            i += 1
    return "".join(out)


def extract_balanced(text: str, open_idx: int, open_ch: str = "{", close_ch: str = "}") -> Tuple[str, int]:
    """Return (substring including delimiters, end_index_exclusive) from open_idx."""
    if open_idx < 0 or open_idx >= len(text) or text[open_idx] != open_ch:
        return "", -1
    depth = 0
    for i in range(open_idx, len(text)):
        if text[i] == open_ch:
            depth += 1
        elif text[i] == close_ch:
            depth -= 1
            if depth == 0:
                return text[open_idx : i + 1], i + 1
    return "", -1


def extract_function(code: str, name: str) -> Optional[Tuple[str, str]]:
    """Find top-level/nested function definition `name(...) { ... }`, returning (params, body)."""
    pat = re.compile(rf"\b{re.escape(name)}\s*\(")
    for m in pat.finditer(code):
        params, end_p = extract_balanced(code, m.end() - 1, "(", ")")
        if end_p < 0:
            continue
        rest = code[end_p:]
        qm = re.match(r"[\s\w:&*<>,=]*?(\{|;)", rest)
        if not qm or qm.group(1) != "{":
            continue
        brace_idx = end_p + qm.start(1)
        body, _ = extract_balanced(code, brace_idx, "{", "}")
        if body:
            return params[1:-1], body
    return None


def extract_lambda_or_fn(scope: str, var_name: str) -> Optional[Tuple[str, str]]:
    """Extract either `auto var_name = [&](params) -> ret { body }` or regular function `var_name`."""
    pat = re.compile(rf"\b{re.escape(var_name)}\s*=\s*\[[^\]]*\]\s*\(")
    m = pat.search(scope)
    if m:
        params, end_p = extract_balanced(scope, m.end() - 1, "(", ")")
        if end_p >= 0:
            rest = scope[end_p:]
            bm = re.search(r"\{", rest)
            if bm:
                body, _ = extract_balanced(scope, end_p + bm.start(), "{", "}")
                if body:
                    return params[1:-1], body
    return extract_function(scope, var_name)


def split_top_level_args(arg_str: str) -> List[str]:
    """Split comma-separated C++ argument/parameter list at depth 0."""
    args: List[str] = []
    cur: List[str] = []
    d_paren = d_brace = d_brack = d_angle = 0
    for ch in arg_str:
        if ch == "(":
            d_paren += 1
        elif ch == ")":
            d_paren = max(0, d_paren - 1)
        elif ch == "{":
            d_brace += 1
        elif ch == "}":
            d_brace = max(0, d_brace - 1)
        elif ch == "[":
            d_brack += 1
        elif ch == "]":
            d_brack = max(0, d_brack - 1)
        elif ch == "<":
            d_angle += 1
        elif ch == ">":
            d_angle = max(0, d_angle - 1)
        elif ch == "," and d_paren == d_brace == d_brack == d_angle == 0:
            args.append("".join(cur).strip())
            cur = []
            continue
        cur.append(ch)
    tail = "".join(cur).strip()
    if tail:
        args.append(tail)
    return args


def find_calls(scope: str, callee: str) -> List[Tuple[int, List[str]]]:
    """Find all call sites `callee(a1, a2, ...)` in `scope`, excluding definitions."""
    calls: List[Tuple[int, List[str]]] = []
    pat = re.compile(rf"\b{re.escape(callee)}\s*\(")
    for m in pat.finditer(scope):
        prefix = scope[max(0, m.start() - 32) : m.start()]
        if re.search(r"\b(?:void|bool|int|auto|float|double|long)\s*$", prefix):
            continue
        paren, end_p = extract_balanced(scope, m.end() - 1, "(", ")")
        if end_p < 0:
            continue
        after = scope[end_p : end_p + 24].lstrip()
        if after.startswith("{") or after.startswith("noexcept") or after.startswith("->"):
            continue
        calls.append((m.start(), split_top_level_args(paren[1:-1])))
    return calls


def contains_mutable_s_wlen(text: str) -> bool:
    """Detect `S[<any nested expr>].wlen` using balanced bracket scanning."""
    for m in re.finditer(r"\bS\s*\[", text):
        _, end_b = extract_balanced(text, m.end() - 1, "[", "]")
        if end_b > 0 and re.match(r"\s*\.wlen\b", text[end_b:]):
            return True
    return False


def extract_rhs_expr(text: str, start: int) -> str:
    """Extract C++ comparison RHS from `start` until top-level delimiter (`)`, `;`, `&&`, `||`, `,`, `\n`)."""
    depth = 0
    i = start
    n = len(text)
    while i < n:
        ch = text[i]
        if ch == "(":
            depth += 1
        elif ch == ")":
            if depth == 0:
                break
            depth -= 1
        elif depth == 0 and (ch in ";,\n" or text[i : i + 2] in ("&&", "||")):
            break
        i += 1
    return text[start:i].strip()


# ---------------------------------------------------------------------------
# Static Contract Auditors (R01..R05) — Style-Agnostic, Adversarial
# ---------------------------------------------------------------------------

def audit_musa_sym_pp(src: str) -> List[Tuple[str, str]]:
    """Audit features/grouped-moe/src/musa_sym_pp.hip for R01."""
    errs: List[Tuple[str, str]] = []
    code = strip_cpp_comments_and_strings(src, keep_strings=False)

    # R01.1: kSymPpHostAtSlots == 8 (and power of 2)
    m_slots = re.search(r"\bkSymPpHostAtSlots\s*=\s*(\d+)\s*;", code)
    if not m_slots:
        errs.append(("R01.slots_const", "missing `kSymPpHostAtSlots = <N>;`"))
        n_slots = 0
    else:
        n_slots = int(m_slots.group(1))
        if n_slots != 8 or (n_slots & (n_slots - 1)) != 0:
            errs.append(("R01.slots_value", f"kSymPpHostAtSlots must be 8 (power of 2), got {n_slots}"))

    # R01.2: Full-array zero initialization for ev_h2d_done / h2d_armed / h_at
    # Accepts `{}` / `{{}}` / `= {}` / `= {{}}` or explicit 2x8 initializer; rejects 4-elem brace lists or uninit.
    for field in ("ev_h2d_done", "h2d_armed", "h_at"):
        fm = re.search(
            rf"\b{field}\s*\[\s*2\s*\]\s*\[\s*kSymPpHostAtSlots\s*\]([^;]*);",
            code,
        )
        if not fm:
            errs.append(("R01.array_decl", f"missing `[2][kSymPpHostAtSlots]` declaration for `{field}`"))
            continue
        init = fm.group(1).strip()
        if not init:
            errs.append(("R01.array_init", f"`{field}` lacks zero-initialization"))
            continue
        if re.fullmatch(r"=?\s*\{\s*\}|=?\s*\{\s*\{\s*\}\s*\}", init):
            continue
        # Otherwise require 2 inner brace rows each with exactly 8 items (reject stale 4-item rows)
        rows = re.findall(r"\{([^{}]*)\}", init)
        if len(rows) != 2 or any(len([x for x in r.split(",") if x.strip()]) != 8 for r in rows):
            errs.append(("R01.array_init", f"`{field}` has partial/stale initializer: `{init}`"))

    # R01.3: Slot-dimension loop bounds in sym_cleanup_all, sym_pp_init_runtime, sym_pp_host_at
    # must use kSymPpHostAtSlots (distinguishing outer device loop `d < 2` from inner slot loop).
    for fn_name, must_touch in (
        ("sym_cleanup_all", ("h_at", "ev_h2d_done", "h2d_armed")),
        ("sym_pp_init_runtime", ("ev_h2d_done",)),
        ("sym_pp_host_at", ("h_at",)),
    ):
        extracted = extract_function(code, fn_name)
        if not extracted:
            errs.append(("R01.fn_missing", f"missing function `{fn_name}`"))
            continue
        _, body = extracted
        matched_any = False
        for fm in re.finditer(r"\bfor\s*\(([^;]*);([^;]*);([^)]*)\)\s*", body):
            init_part, cond = fm.group(1), fm.group(2)
            vm = re.search(r"\b(\w+)\s*=", init_part)
            loop_var = vm.group(1) if vm else ""
            tail_idx = fm.end()
            if tail_idx < len(body) and body[tail_idx] == "{":
                loop_body, _ = extract_balanced(body, tail_idx, "{", "}")
            else:
                semi = body.find(";", tail_idx)
                loop_body = body[tail_idx : semi + 1] if semi >= 0 else ""
            if not loop_var or not loop_body:
                continue
            indexes_slot_dim = any(
                re.search(rf"\b{f}\s*\[[^\]]+\]\s*\[\s*{re.escape(loop_var)}\s*\]", loop_body)
                for f in must_touch
            )
            if indexes_slot_dim:
                matched_any = True
                if "kSymPpHostAtSlots" not in cond:
                    errs.append((
                        "R01.loop_bound",
                        f"`{fn_name}` slot loop `{loop_var}` over {must_touch} uses non-kSymPpHostAtSlots bound: `{cond.strip()}`",
                    ))
        if not matched_any:
            errs.append(("R01.loop_missing", f"`{fn_name}` does not iterate slot dimension of {must_touch}"))

    # R01.4: Bitmask wrapping in host_at / wait_h2d / mark_h2d must use (kSymPpHostAtSlots - 1)
    for fn_name in ("sym_pp_host_at", "sym_pp_wait_h2d_done", "sym_pp_mark_h2d_done"):
        extracted = extract_function(code, fn_name)
        if not extracted:
            errs.append(("R01.mask_fn_missing", f"missing `{fn_name}`"))
            continue
        _, body = extracted
        if not re.search(r"&\s*=?\s*\(\s*kSymPpHostAtSlots\s*-\s*1\s*\)|kSymPpHostAtSlots\s*-\s*1", body):
            errs.append(("R01.mask_bound", f"`{fn_name}` must mask slot with `(kSymPpHostAtSlots - 1)`"))

    return errs


def audit_seams_cpp(src: str) -> List[Tuple[str, str]]:
    """Audit features/grouped-moe/src/seams.cpp for R02, R03, R04, R05."""
    errs: List[Tuple[str, str]] = []
    code = strip_cpp_comments_and_strings(src, keep_strings=False)
    code_str = strip_cpp_comments_and_strings(src, keep_strings=True)

    # ---------------- R02 & R03: sym_pp_draft_batch_fused_argmax ----------------
    drbt = extract_function(code, "sym_pp_draft_batch_fused_argmax")
    if not drbt:
        errs.append(("R02.drbt_missing", "missing `sym_pp_draft_batch_fused_argmax`"))
    else:
        drbt_params, drbt_body = drbt
        plist = split_top_level_args(drbt_params)
        slot_param = None
        if len(plist) >= 7:
            # Wave M10-I allows an optional trailing `bool need_own = ...` after `int <slot> = 0`.
            cand_list = [plist[-1]]
            if len(plist) >= 8 and re.search(r"\bbool\s+\w+\s*=\s*(?:true|false)\b", plist[-1]):
                cand_list.append(plist[-2])
            for cand in cand_list:
                m_def = re.search(r"\bint\s+(\w+)\s*=\s*0\b", cand)
                if m_def:
                    slot_param = m_def.group(1)
                    break
        if not slot_param:
            errs.append(("R02.drbt_param", "sym_pp_draft_batch_fused_argmax must accept trailing `int <slot> = 0`"))

        # R02.2: at_slot must map to [4..5] and be consistent across host_at / wait_h2d / mark_h2d
        c_host = find_calls(drbt_body, "sym_pp_host_at")
        c_wait = find_calls(drbt_body, "sym_pp_wait_h2d_done")
        c_mark = find_calls(drbt_body, "sym_pp_mark_h2d_done")
        if not (c_host and c_wait and c_mark):
            errs.append(("R02.at_calls_missing", "DRBT must call sym_pp_host_at, wait_h2d_done, mark_h2d_done"))
        else:
            a_host = c_host[0][1][1] if len(c_host[0][1]) >= 2 else ""
            a_wait = c_wait[0][1][1] if len(c_wait[0][1]) >= 2 else ""
            a_mark = c_mark[0][1][1] if len(c_mark[0][1]) >= 2 else ""
            if not (a_host and a_host == a_wait == a_mark):
                errs.append((
                    "R02.at_slot_mismatch",
                    f"host_at/wait/mark must share identical at_slot expr, got ({a_host!r}, {a_wait!r}, {a_mark!r})",
                ))
            else:
                # Resolve variable definition if a_host is an identifier
                slot_expr = a_host
                if re.fullmatch(r"\w+", a_host):
                    dm = re.search(rf"\b{re.escape(a_host)}\s*=\s*([^;]+);", drbt_body)
                    if dm:
                        slot_expr = dm.group(1).strip()
                # Also resolve intermediate bit var like `slot_bit = drbt_slot & 1`
                expr_expanded = slot_expr
                for vm in re.finditer(r"\b(\w+)\s*=\s*([^;]+);", drbt_body):
                    vname, vrhs = vm.group(1), vm.group(2).strip()
                    if vname != a_host and re.search(rf"\b{re.escape(vname)}\b", expr_expanded):
                        if "& 1" in vrhs or "&1" in vrhs or "% 2" in vrhs:
                            expr_expanded = re.sub(rf"\b{re.escape(vname)}\b", f"({vrhs})", expr_expanded)
                # Must add base 4 (or constant == 4) to parity of slot_param
                has_base4 = bool(re.search(r"\b4\s*\+|\+\s*4\b", expr_expanded))
                if not has_base4:
                    # Check constexpr base == 4
                    for bm in re.finditer(r"\b(\w+)\s*=\s*4\s*;", drbt_body):
                        if re.search(rf"\b{re.escape(bm.group(1))}\s*\+|\+\s*{re.escape(bm.group(1))}\b", expr_expanded):
                            has_base4 = True
                has_parity = bool(re.search(r"&\s*1\b|%\s*2\b", expr_expanded))
                uses_param = bool(slot_param and re.search(rf"\b{re.escape(slot_param)}\b", expr_expanded))
                if not (has_base4 and has_parity and uses_param):
                    errs.append((
                        "R02.at_slot_range",
                        f"DRBT at_slot must map `{slot_param}` parity into [4..5] (e.g. `4 + ({slot_param} & 1)`), got `{slot_expr}` -> `{expr_expanded}`",
                    ))

        # R02.3: h_r_ isolation into [12..19] + 2x2 events + capacity guard >= 20 + fallback to e->ev_hr_
        # Collect numeric constexpr/const ints inside DRBT to evaluate base/stride/threshold cleanly
        const_ints: Dict[str, int] = {}
        for cm in re.finditer(r"\b(?:constexpr\s+|const\s+)?(?:int|size_t)\s+(\w+)\s*=\s*(\d+)\s*;", drbt_body):
            const_ints[cm.group(1)] = int(cm.group(2))

        def eval_simple_int(expr: str) -> Optional[int]:
            e = re.sub(r"\bsize_t\s*\(([^()]+)\)", r"(\1)", expr)
            for k, v in const_ints.items():
                e = re.sub(rf"\b{re.escape(k)}\b", str(v), e)
            if not re.fullmatch(r"[\d\s+\-*()/]+", e):
                return None
            try:
                return int(eval(e, {"__builtins__": {}}, {}))
            except Exception:
                return None

        # Check 2x2 per-slot event array + active synchronize & record usage
        m_ev = re.search(r"\bcudaEvent_t\s+(\w+)\s*\[\s*2\s*\]\s*\[\s*2\s*\]", drbt_body)
        if not m_ev:
            errs.append(("R02.hr_events", "DRBT must maintain dedicated 2x2 cudaEvent_t[2][2] for isolated h_r_ slots"))
        else:
            ev_name = m_ev.group(1)
            has_ev_sync = bool(re.search(rf"cudaEventSynchronize\s*\([^;]*\b{re.escape(ev_name)}\b", drbt_body))
            has_ev_rec = bool(re.search(rf"cudaEventRecord\s*\([^;]*\b{re.escape(ev_name)}\b", drbt_body))
            if not (has_ev_sync and has_ev_rec):
                errs.append((
                    "R02.hr_events_lifecycle",
                    f"DRBT 2x2 event `{ev_name}` must be both synchronized and recorded (sync={has_ev_sync}, rec={has_ev_rec})",
                ))

        # Check h_r_ offset base >= 12 and stride >= 4
        hr_off_ok = False
        for om in re.finditer(r"(\w+)\s*\+\s*(\w+)\s*\*\s*(\w+)", drbt_body):
            b_val = eval_simple_int(om.group(1))
            s_val = eval_simple_int(om.group(3))
            if b_val is not None and s_val is not None and b_val >= 12 and s_val >= 4:
                hr_off_ok = True
                break
        if not hr_off_ok:
            errs.append(("R02.hr_offset", "DRBT h_r_ slot offset must use base >= 12 and stride >= 4 (isolating [12..19])"))

        # Check capacity guard >= 20 referencing buf_rows_ and hc_
        has_cap_expr = bool(re.search(r"buf_rows_", drbt_body) and re.search(r"\bhc_", drbt_body))
        cap_ge_20 = False
        for gm in re.finditer(r">=\s*", drbt_body):
            rhs = extract_rhs_expr(drbt_body, gm.end())
            val = eval_simple_int(rhs)
            if val is not None and val >= 20:
                cap_ge_20 = True
                break
        if not (has_cap_expr and cap_ge_20):
            errs.append(("R02.hr_cap_guard", "DRBT must guard isolated h_r_ with capacity >= 20 (buf_rows_ * hc_)"))

        # Check fallback synchronization uses e->ev_hr_
        if "ev_hr_" not in drbt_body:
            errs.append(("R02.hr_fallback", "DRBT must retain e->ev_hr_ synchronization on small-buffer fallback"))

        # R03: defer_head contract inside DRBT
        # R03.1: defer_head requires !df2_, !dump, and either window <= 2 OR !save_own (where save_own = need_own && window > 2)
        save_own_var = None
        for bm in re.finditer(r"\b(?:const\s+)?bool\s+(\w+)\s*=\s*([^;]+);", drbt_body):
            rhs = bm.group(2)
            if re.search(r"e->opt_\.window\s*(?:>\s*2|>=\s*3)", rhs) and "need_own" in rhs:
                save_own_var = bm.group(1)
                break
        defer_var = None
        defer_rhs = ""
        for bm in re.finditer(r"\b(?:const\s+)?bool\s+(\w+)\s*=\s*([^;]+);", drbt_body):
            rhs = bm.group(2)
            if "df2_" in rhs or ("window" in rhs and "<=" in rhs):
                defer_var = bm.group(1)
                defer_rhs = rhs
                break
        if not defer_var:
            errs.append(("R03.defer_def", "DRBT missing `defer_head` boolean definition"))
        else:
            has_not_df2 = bool(re.search(r"!\s*e->df2_", defer_rhs))
            has_not_dump = bool(re.search(r"!\s*e->opt_\.dump", defer_rhs))
            has_win_le2 = bool(re.search(r"e->opt_\.window\s*<=\s*2|2\s*>=\s*e->opt_\.window", defer_rhs))
            has_not_save_own = bool(save_own_var and re.search(rf"!\s*{re.escape(save_own_var)}\b", defer_rhs))
            if not (has_not_df2 and has_not_dump and (has_win_le2 or has_not_save_own)):
                errs.append((
                    "R03.defer_cond",
                    f"DRBT `{defer_var}` must require `!e->df2_ && !e->opt_.dump && (window <= 2 || !save_own)`, got `{defer_rhs.strip()}`",
                ))

        # R03.2: wkey must encode defer_head (not only window > 2)
        wkey_pushes = "\n".join(m.group(1) for m in re.finditer(r"\bwkey\.push_back\s*\(([^;]+)\);", drbt_body))
        if not defer_var or not re.search(rf"\b{re.escape(defer_var)}\b", wkey_pushes):
            errs.append(("R03.wkey_defer", "DRBT Graph wkey must encode `defer_head` to prevent df2/window collisions"))

        # R03.3: g_allow_defer_moe_combine = defer_var before layer_tail, reset to false immediately after
        m_tail = re.search(r"e->layer_tail\s*\(\s*L\s*,\s*il\s*,\s*m\s*\)\s*;", drbt_body)
        if not m_tail:
            errs.append(("R03.layer_tail_missing", "DRBT missing `e->layer_tail(L, il, m);`"))
        else:
            pre_tail = drbt_body[max(0, m_tail.start() - 220) : m_tail.start()]
            post_tail = drbt_body[m_tail.end() : m_tail.end() + 900]
            if not defer_var or not re.search(rf"\bg_allow_defer_moe_combine\s*=\s*{re.escape(defer_var)}\s*;", pre_tail):
                errs.append(("R03.defer_set", "DRBT must set `g_allow_defer_moe_combine = defer_head` before `layer_tail`"))
            m_reset = re.search(r"\bg_allow_defer_moe_combine\s*=\s*false\s*;", post_tail)
            m_own_if = re.search(r"\bif\s*\(\s*e->opt_\.window\s*>\s*2\s*\)\s*\{", post_tail)
            if not m_own_if and save_own_var:
                m_own_if = re.search(rf"\bif\s*\(\s*{re.escape(save_own_var)}\s*\)\s*\{{", post_tail)
            m_gr_head = re.search(r"e->gr_read\s*\(\s*e->d_hc_head_", post_tail)
            if not m_reset or (m_own_if and m_reset.start() > m_own_if.start()):
                errs.append(("R03.defer_reset", "DRBT must reset `g_allow_defer_moe_combine = false` right after `layer_tail`"))
            # R03.4: save_own / window > 2 branch must flush before copying own_k
            if not m_own_if:
                errs.append(("R03.win_gt2_missing", "DRBT missing `if (e->opt_.window > 2)` / `if (save_own)` own_k copy branch"))
            else:
                own_blk, _ = extract_balanced(post_tail, m_own_if.end() - 1, "{", "}")
                p_flush = own_blk.find("flush_pending_moe_combine")
                p_copy = own_blk.find("cudaMemcpyAsync")
                if p_flush < 0 or (p_copy >= 0 and p_flush > p_copy):
                    errs.append(("R03.win_gt2_flush", "DRBT `window > 2` branch must call `flush_pending_moe_combine()` before `own_k` copy"))
            # R03.5: gr_read(d_hc_head_) must be followed by fallback flush_pending_moe_combine()
            if not m_gr_head:
                errs.append(("R03.gr_head_missing", "DRBT missing `e->gr_read(e->d_hc_head_, ...)`"))
            else:
                after_head = post_tail[m_gr_head.end() : m_gr_head.end() + 260]
                if "flush_pending_moe_combine" not in after_head:
                    errs.append(("R03.gr_head_flush", "DRBT must call fallback `flush_pending_moe_combine()` after `gr_read(d_hc_head_)`"))

    # ---------------- R04 & R05: musa_sym_pp_bgen_mtp_packed_tiktok ----------------
    packed = extract_function(code, "musa_sym_pp_bgen_mtp_packed_tiktok")
    packed_str = extract_function(code_str, "musa_sym_pp_bgen_mtp_packed_tiktok")
    if not packed or not packed_str:
        errs.append(("R04.packed_missing", "missing `musa_sym_pp_bgen_mtp_packed_tiktok`"))
        return errs

    _, pbody = packed
    _, pbody_str = packed_str

    # R04.1: keep_slot_gpu0 takes 3 params (idx, kept, prev_wlen) and never reads S[...].wlen
    k0 = extract_lambda_or_fn(pbody, "keep_slot_gpu0")
    if not k0:
        errs.append(("R04.keep0_missing", "missing `keep_slot_gpu0` in packed tiktok"))
    else:
        k0_params, k0_body = k0
        k0_plist = split_top_level_args(k0_params)
        if len(k0_plist) != 3:
            errs.append(("R04.keep0_sig", f"`keep_slot_gpu0` must take 3 params (idx, kept, prev_wlen), got {len(k0_plist)}"))
        else:
            pw_match = re.search(r"(\w+)\s*$", k0_plist[2])
            pw_name = pw_match.group(1) if pw_match else ""
            if contains_mutable_s_wlen(k0_body):
                errs.append(("R04.keep0_reads_mutable_wlen", "`keep_slot_gpu0` must NOT read mutable `S[...].wlen`"))
            if not pw_name or not re.search(rf"<\s*{re.escape(pw_name)}\b", k0_body):
                errs.append(("R04.keep0_cmp", f"`keep_slot_gpu0` must compare `kept < {pw_name}`"))
            trunc_calls = find_calls(k0_body, "on_keep_truncate")
            if not trunc_calls or len(trunc_calls[0][1]) < 3 or pw_name not in trunc_calls[0][1][2]:
                errs.append(("R04.keep0_truncate_arg", f"`keep_slot_gpu0` must pass `{pw_name}` to `on_keep_truncate`"))

    # R04.2: Every call site to keep_slot_gpu0 in packed tiktok passes 3 args, none reading S[...].wlen directly in hook
    k0_calls = find_calls(pbody, "keep_slot_gpu0")
    if len(k0_calls) < 3:
        errs.append(("R04.keep0_callsites", f"expected >= 3 keep_slot_gpu0 call sites (prime/main/drain), found {len(k0_calls)}"))
    for pos_c, args_c in k0_calls:
        if len(args_c) != 3:
            errs.append(("R04.keep0_call_arity", f"keep_slot_gpu0 call at offset {pos_c} passes {len(args_c)} args (expected 3)"))
        elif contains_mutable_s_wlen(args_c[2]):
            errs.append(("R04.keep0_call_live_wlen", f"keep_slot_gpu0 call passes live `S[...].wlen` instead of pre-overwrite snapshot: `{args_c[2]}`"))

    # R04.3: Main beat loop snapshots prev_wlen from S[...].wlen BEFORE draft_group_and_maybe_launch_nxt
    m_main_loop = re.search(r"\bfor\s*\(\s*int\s+\w+\s*=\s*0\s*;\s*\w+\s*<\s*max_beats\b", pbody)
    if not m_main_loop:
        errs.append(("R04.main_loop_missing", "missing steady-state `max_beats` loop"))
    else:
        brace_i = pbody.find("{", m_main_loop.end())
        main_body, _ = extract_balanced(pbody, brace_i, "{", "}")
        m_draft_call = re.search(r"\bdraft_group_and_maybe_launch_nxt\s*\(", main_body)
        if not m_draft_call:
            errs.append(("R04.main_draft_missing", "main loop missing `draft_group_and_maybe_launch_nxt` call"))
        else:
            before_draft = main_body[: m_draft_call.start()]
            if not re.search(r"\[\s*4\s*\].*\.wlen|\.wlen\s*;", before_draft, re.DOTALL):
                errs.append(("R04.prev_wlen_snapshot", "main loop must snapshot `S[...].wlen` before `draft_group_and_maybe_launch_nxt`"))

            # R05.5: Main beat loop instantiates RAII flush guard & passes drbt_slot + overlap hook
            has_raii_dtor = bool(re.search(r"~\w+\s*\(\s*\)\s*\{[^}]*\(", main_body))
            if not has_raii_dtor:
                errs.append(("R05.raii_guard_missing", "main loop missing RAII flush guard destructor for deferred emit"))

            dc_paren, _ = extract_balanced(main_body, m_draft_call.end() - 1, "(", ")")
            dc_args = split_top_level_args(dc_paren[1:-1])
            if len(dc_args) < 8:
                errs.append(("R05.main_draft_arity", f"main loop draft_group call must pass drbt_slot & hook (>= 8 args), got {len(dc_args)}"))
            else:
                hook_arg = dc_args[-1]
                if "keep_slot_gpu0" not in hook_arg:
                    errs.append(("R05.hook_keep0", "main loop overlap hook must invoke `keep_slot_gpu0`"))
                if not re.search(r"flush_\w+\s*\(", hook_arg):
                    errs.append(("R05.hook_flush", "main loop overlap hook must flush deferred group emit"))
                # Must pass drbt_slot varying with beat/group (e.g. mb_cur & 1, cur & 1, beat & 1)
                if not re.search(r"&\s*1|%\s*2|\bcur\b|\bmb_cur\b|\bbeat\b", dc_args[3]):
                    errs.append(("R05.main_drbt_slot", f"main loop must pass alternating drbt_slot, got `{dc_args[3]}`"))

    # R05.1: Deferred group emit buffer capacity >= 12 + idempotent flushed flag + BT/BDONE/fflush
    cap_ok = False
    for sm in re.finditer(r"\bstruct\s+\w*(?:Emit|Group)\w*\s*\{", pbody):
        sblk, _ = extract_balanced(pbody, sm.end() - 1, "{", "}")
        arr_m = re.search(r"\[\s*(\d+)\s*\]", sblk)
        has_flushed = bool(re.search(r"\bbool\s+\w*flush\w*\b", sblk, re.IGNORECASE))
        if arr_m and int(arr_m.group(1)) >= 12 and has_flushed:
            cap_ok = True
            break
    if not cap_ok:
        errs.append(("R05.emit_buf_cap", "missing deferred group emit struct with capacity >= 12 (4x(2 BT+1 BDONE)) and flushed flag"))

    # Check stdout formatting & fflush in deferred flush helper
    if not (re.search(r'"BT %d %d\\n"', pbody_str) and re.search(r'"BDONE %d %lld %s %.1f\\n"', pbody_str) and "fflush(stdout)" in pbody):
        errs.append(("R05.emit_format", "packed tiktok must preserve exact BT/BDONE printf formats and fflush(stdout)"))

    # Check idempotency check in flush function (`if (...flushed) return;`)
    flush_fn = None
    for m_fl in re.finditer(r"\b(flush_\w+)\s*=\s*\[", pbody):
        flush_fn = extract_lambda_or_fn(pbody, m_fl.group(1))
        if flush_fn:
            break
    if not flush_fn:
        errs.append(("R05.flush_fn_missing", "missing deferred `flush_*` helper lambda/function"))
    else:
        _, fl_body = flush_fn
        if not re.search(r"\bif\s*\(\s*\w+\.flushed\s*\)\s*return\s*;", fl_body) or not re.search(r"\w+\.flushed\s*=\s*true\s*;", fl_body):
            errs.append(("R05.flush_idempotent", "deferred flush helper must short-circuit on `flushed` and set `flushed = true`"))

    # R05.2: emit_group supports optional deferred pointer (default nullptr)
    eg = extract_lambda_or_fn(pbody, "emit_group")
    if not eg:
        errs.append(("R05.emit_group_missing", "missing `emit_group`"))
    else:
        eg_params, eg_body = eg
        if "= nullptr" not in eg_params and "=nullptr" not in eg_params:
            errs.append(("R05.emit_group_default", "`emit_group` must keep optional `deferred = nullptr` parameter"))
        if not re.search(r"\bif\s*\(\s*!\s*\w+\s*\)\s*flush_\w+\s*\(", eg_body):
            errs.append(("R05.emit_group_immediate", "`emit_group` must flush immediately when deferred pointer is null"))

    # R05.3: draft_group_and_maybe_launch_nxt contract (drbt_slot forwarding, once-guard, ordering, device restore)
    dg = extract_lambda_or_fn(pbody, "draft_group_and_maybe_launch_nxt")
    if not dg:
        errs.append(("R05.draft_group_missing", "missing `draft_group_and_maybe_launch_nxt`"))
    else:
        dg_params, dg_body = dg
        dg_plist = split_top_level_args(dg_params)
        if len(dg_plist) < 8:
            errs.append(("R05.draft_group_sig", f"`draft_group_and_maybe_launch_nxt` must accept drbt_slot and hook (>= 8 params), got {len(dg_plist)}"))
        drbt_slot_var = re.search(r"(\w+)\s*$", dg_plist[3]).group(1) if len(dg_plist) >= 4 else ""
        hook_param = re.search(r"(\w+)\s*$", dg_plist[-1]).group(1) if dg_plist else ""

        # Check once-guard wrapper around hook_param
        once_wrapper = None
        if hook_param:
            for lm in re.finditer(r"\b(\w+)\s*=\s*\[[^\]]*\]\s*\(\s*\)\s*\{", dg_body):
                lbody, _ = extract_balanced(dg_body, lm.end() - 1, "{", "}")
                if re.search(rf"\b{re.escape(hook_param)}\s*\(\s*\)", lbody) and re.search(r"\bif\s*\(\s*!\s*\w+\s*\)", lbody):
                    once_wrapper = lm.group(1)
                    break
        if not once_wrapper:
            errs.append(("R05.once_guard", "`draft_group_and_maybe_launch_nxt` must wrap hook in an idempotent once-guard"))

        # Check !do_draft branch calls stage1(nxt) then once_wrapper before return
        m_nodraft = re.search(r"\bif\s*\(\s*!\s*do_draft\s*\)\s*\{", dg_body)
        if not m_nodraft:
            errs.append(("R05.no_draft_branch", "missing `if (!do_draft)` branch"))
        else:
            nd_blk, _ = extract_balanced(dg_body, m_nodraft.end() - 1, "{", "}")
            if once_wrapper and f"{once_wrapper}()" not in nd_blk:
                errs.append(("R05.no_draft_hook", "`!do_draft` branch must invoke once-guarded hook before returning"))
            p_s1 = nd_blk.find("launch_grp_stage1")
            p_hk = nd_blk.find(f"{once_wrapper}()") if once_wrapper else -1
            if p_s1 >= 0 and p_hk >= 0 and p_s1 > p_hk:
                errs.append(("R05.no_draft_order", "`!do_draft` branch must enqueue `launch_grp_stage1` before running hook"))

        # Check DRBT fast path forwards drbt_slot, orders record -> stage1 -> hook -> cudaSetDevice(1) -> sync -> wlen overwrite
        drbt_calls = find_calls(dg_body, "sym_pp_draft_batch_fused_argmax")
        if not drbt_calls:
            errs.append(("R05.drbt_call_missing", "`draft_group_and_maybe_launch_nxt` missing DRBT call"))
        else:
            c_pos, c_args = drbt_calls[0]
            if len(c_args) < 7 or (drbt_slot_var and drbt_slot_var not in c_args[6]):
                errs.append(("R05.drbt_slot_forward", f"DRBT call must forward `{drbt_slot_var}` as 7th arg, got {c_args}"))
            # Extract fast-path `if (sub_m >= 2 && sym_pp_draft_batch_fused_argmax(...)) { ... }`
            brace_fp = dg_body.find("{", c_pos)
            fp_blk, _ = extract_balanced(dg_body, brace_fp, "{", "}")
            p_rec = fp_blk.find("cudaEventRecord(ev_dr")
            p_st1 = fp_blk.find("launch_grp_stage1")
            p_hk = fp_blk.find(f"{once_wrapper}()") if once_wrapper else -1
            p_sync = fp_blk.find("cudaEventSynchronize(ev_dr)")
            p_wlen = fp_blk.find(".wlen")
            if min(p_rec, p_st1, p_hk, p_sync, p_wlen) < 0:
                errs.append(("R05.drbt_fast_steps", "DRBT fast path missing one of record/stage1/hook/sync/wlen"))
            elif not (p_rec < p_st1 < p_hk < p_sync < p_wlen):
                errs.append((
                    "R05.drbt_fast_order",
                    f"DRBT fast path ordering violated: rec={p_rec}, st1={p_st1}, hook={p_hk}, sync={p_sync}, wlen={p_wlen}",
                ))
            else:
                between_hk_sync = fp_blk[p_hk:p_sync]
                if not re.search(r"cudaSetDevice\s*\(\s*1\s*\)", between_hk_sync):
                    errs.append(("R05.drbt_dev1_restore", "DRBT fast path must call `cudaSetDevice(1)` after hook before `cudaEventSynchronize(ev_dr)`"))

        # Check chunked fallback loop calls once_wrapper before ev_dr sync & wlen overwrite (and never raw hook_param)
        m_chunk = re.search(r"\bfor\s*\(\s*int\s+base\s*=\s*0\s*;\s*base\s*<\s*m\b", dg_body)
        if not m_chunk:
            errs.append(("R05.chunk_loop_missing", "missing chunked fallback loop"))
        else:
            cb_idx = dg_body.find("{", m_chunk.end())
            chunk_blk, _ = extract_balanced(dg_body, cb_idx, "{", "}")
            if hook_param and re.search(rf"\b{re.escape(hook_param)}\s*\(\s*\)", chunk_blk):
                errs.append(("R05.chunk_raw_hook", "chunked fallback must use once-guard, NOT raw hook (would fire twice for m=4!)"))
            p_chk_hk = chunk_blk.find(f"{once_wrapper}()") if once_wrapper else -1
            p_chk_sync = chunk_blk.find("cudaEventSynchronize(ev_dr)")
            p_chk_wlen = chunk_blk.find(".wlen")
            if p_chk_hk < 0 or p_chk_sync < 0 or p_chk_wlen < 0 or not (p_chk_hk < p_chk_sync < p_chk_wlen):
                errs.append((
                    "R05.chunk_order",
                    f"chunked fallback must invoke once-guard before sync & wlen overwrite (hk={p_chk_hk}, sync={p_chk_sync}, wlen={p_chk_wlen})",
                ))

    # R05.4: Prime draft calls must pass distinct drbt_slot (0 and 1)
    dg_calls = find_calls(pbody, "draft_group_and_maybe_launch_nxt")
    prime_slots = [args[3] for _, args in dg_calls if len(args) >= 4 and re.fullmatch(r"\d+", args[3].strip())]
    if len(prime_slots) < 2 or len(set(prime_slots[:2])) < 2:
        errs.append(("R05.prime_slots", f"Prime draft calls must use distinct drbt_slots (0 and 1), got {prime_slots}"))

    return errs


# ---------------------------------------------------------------------------
# Behavioral Reference & Adversarial Simulators (CCT Models for R01..R05)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class SlotSimState:
    pos: int
    kv_len: int
    gdn_state: str
    snap0: str
    wlen: int


def simulate_wlen_step(
    prev_wlen: int,
    kept: int,
    next_wlen: int,
    use_fixed_explicit_prev: bool,
) -> Tuple[bool, Optional[Tuple[int, int, int]], SlotSimState]:
    """Deterministic single-slot GPU0 state machine comparing Buggy vs Fixed keep_slot_gpu0."""
    # Pre-step state: stage0 ran [tok0] (if prev_wlen==1) or [tok0, tok1] (if prev_wlen==2).
    # At pos=10: state before window was S_10.
    # If prev_wlen==1: stage0 advanced GDN to S_11; snap0 holds stale S_old (e.g. from 2 beats ago!).
    # If prev_wlen==2: stage0 saved snap0 = S_11 after tok0, then advanced GDN to S_12.
    pos0 = 10
    if prev_wlen == 1:
        st = SlotSimState(pos=pos0, kv_len=pos0 + 1, gdn_state="S_11", snap0="STALE_S_OLD", wlen=1)
    else:
        st = SlotSimState(pos=pos0, kv_len=pos0 + 2, gdn_state="S_12", snap0="S_11", wlen=2)

    if use_fixed_explicit_prev:
        # Fixed: capture prev_wlen snapshot before draft overwrites wlen, then run keep0 with snapshot
        snap_prev = st.wlen
        st_after_draft = SlotSimState(st.pos, st.kv_len, st.gdn_state, st.snap0, next_wlen)
        chk_wlen = snap_prev
        cur_wlen_field = st_after_draft.wlen
    else:
        # Buggy: draft overwrites S[idx].wlen FIRST, then keep_slot_gpu0 reads mutated S[idx].wlen
        st_after_draft = SlotSimState(st.pos, st.kv_len, st.gdn_state, st.snap0, next_wlen)
        chk_wlen = st_after_draft.wlen
        cur_wlen_field = st_after_draft.wlen

    rolled_back = False
    trunc_args: Optional[Tuple[int, int, int]] = None
    gdn = st_after_draft.gdn_state
    kv = st_after_draft.kv_len
    if kept < chk_wlen:
        rolled_back = True
        gdn = st_after_draft.snap0
        trunc_args = (pos0 + 1, kept, chk_wlen)
        kv = pos0 + kept
    return rolled_back, trunc_args, SlotSimState(pos=pos0 + kept, kv_len=kv, gdn_state=gdn, snap0=st.snap0, wlen=cur_wlen_field)


def oracle_wlen_step(prev_wlen: int, kept: int, next_wlen: int) -> Tuple[bool, Optional[Tuple[int, int, int]], SlotSimState]:
    """Contract ground truth derived directly from speculative verification semantics."""
    pos0 = 10
    need_rollback = kept < prev_wlen
    expected_gdn = "S_11" if kept == 1 else "S_12"
    expected_snap = "STALE_S_OLD" if prev_wlen == 1 else "S_11"
    trunc = (pos0 + 1, kept, prev_wlen) if need_rollback else None
    return need_rollback, trunc, SlotSimState(
        pos=pos0 + kept,
        kv_len=pos0 + kept,
        gdn_state=expected_gdn,
        snap0=expected_snap,
        wlen=next_wlen,
    )


def simulate_drbt_defer_head(
    df2: bool,
    dump: bool,
    window: int,
    gr_read_consumes: bool,
    encode_defer_in_wkey: bool = True,
) -> Dict[str, object]:
    """State-machine simulator for R03 DRBT defer_head + wkey + own_k + fallback flush."""
    defer_head = (not df2) and (not dump) and (window <= 2)
    wkey_flag = (1 if window > 2 else 0) | ((2 if defer_head else 0) if encode_defer_in_wkey else 0)

    allow_defer = False
    pending_combine = False
    own_k_saw_pending = False

    # layer_tail
    allow_defer = defer_head
    if allow_defer:
        pending_combine = True
    # immediate reset after layer_tail
    allow_defer = False

    if window > 2:
        # contract: flush before copying own_k
        pending_combine = False
        own_k_saw_pending = pending_combine

    # gr_read(d_hc_head_)
    if gr_read_consumes and pending_combine:
        pending_combine = False
    # fallback flush_pending_moe_combine()
    pending_combine = False

    return {
        "defer_head": defer_head,
        "wkey_flag": wkey_flag,
        "allow_defer_after": allow_defer,
        "own_k_saw_pending": own_k_saw_pending,
        "pending_after": pending_combine,
    }


def simulate_pending_group_emit(
    slots_spec: Sequence[Tuple[int, int, int, Optional[str], Optional[str]]],
    buf_cap: int = 12,
    throw_stage: str = "none",
) -> Dict[str, object]:
    """Simulate synchronous emit_group vs deferred PendingGroupEmit + RAII guard.

    slots_spec item: (b, wlen, kept, fin0, fin1)
    throw_stage: 'none' | 'before_emit' | 'after_emit_before_hook' | 'inside_hook'
    """
    # Synchronous oracle stdout
    sync_lines: List[str] = []
    for b, wlen, kept, fin0, fin1 in slots_spec:
        sync_lines.append(f"BT {b} {100 + b * 10}")
        if fin0:
            sync_lines.append(f"BDONE {b} 1 {fin0} 1.0")
            continue
        if wlen == 2 and kept == 2:
            sync_lines.append(f"BT {b} {101 + b * 10}")
            if fin1:
                sync_lines.append(f"BDONE {b} 2 {fin1} 1.0")

    # Deferred path with RAII guard
    entries: List[str] = []
    flushed = True
    out_lines: List[str] = []
    flush_calls = 0

    def flush() -> None:
        nonlocal flushed, flush_calls
        if flushed:
            return
        out_lines.extend(entries)
        flush_calls += 1
        flushed = True

    caught_exc = False
    try:
        if throw_stage == "before_emit":
            raise RuntimeError("boom_before_emit")
        entries = []
        flushed = False
        for b, wlen, kept, fin0, fin1 in slots_spec:
            if len(entries) < buf_cap:
                entries.append(f"BT {b} {100 + b * 10}")
            if fin0:
                if len(entries) < buf_cap:
                    entries.append(f"BDONE {b} 1 {fin0} 1.0")
                continue
            if wlen == 2 and kept == 2:
                if len(entries) < buf_cap:
                    entries.append(f"BT {b} {101 + b * 10}")
                if fin1:
                    if len(entries) < buf_cap:
                        entries.append(f"BDONE {b} 2 {fin1} 1.0")
        if throw_stage == "after_emit_before_hook":
            raise RuntimeError("boom_after_emit")
        if throw_stage == "inside_hook":
            raise RuntimeError("boom_inside_hook")
        flush()
    except RuntimeError:
        caught_exc = True
    finally:
        # RAII PendingGroupEmitFlushGuard::~PendingGroupEmitFlushGuard()
        flush()

    return {
        "sync_lines": sync_lines,
        "out_lines": out_lines,
        "flush_calls": flush_calls,
        "caught_exc": caught_exc,
    }


def simulate_draft_group_schedule(
    mode: str,
    m: int,
    do_draft: bool,
    do_nxt: bool,
    drbt_slot: int,
    disjoint_dr_picks: bool,
    chunk_ok_mask: Tuple[bool, ...] = (True, True, True, True),
    buggy_no_once_guard: bool = False,
) -> Dict[str, object]:
    """Deterministic event trace simulator for draft_group_and_maybe_launch_nxt (all 4 paths)."""
    trace: List[str] = []
    hook_calls = 0
    ran_hook = False
    current_dev = 1
    drbt_seen_slot: Optional[int] = None

    def run_hook() -> None:
        nonlocal hook_calls, ran_hook, current_dev
        if not buggy_no_once_guard and ran_hook:
            return
        ran_hook = True
        hook_calls += 1
        current_dev = 0  # keep_slot_gpu0 switches device to 0!
        trace.append("HOOK_KEEP0_AND_FLUSH")

    if not do_draft:
        if do_nxt:
            trace.append("ENQ_STAGE1_NXT")
        run_hook()
    elif mode == "DRBT_FAST":
        drbt_seen_slot = drbt_slot
        trace.append(f"ENQ_DRBT(slot={drbt_slot})")
        trace.append("REC_EV_DR")
        if do_nxt:
            trace.append("ENQ_STAGE1_NXT")
        run_hook()
        current_dev = 1
        trace.append("SET_DEV1")
        trace.append(f"SYNC_EV_DR(dev={current_dev})")
        trace.append("OVERWRITE_WLEN")
    else:
        chunk = min(2, m)
        for base in range(0, m, chunk):
            end = min(m, base + chunk)
            is_last = end >= m
            any_ok = any(chunk_ok_mask[k] for k in range(base, end))
            if any_ok:
                trace.append(f"ENQ_CHUNK_{base}_{end}")
                trace.append("REC_EV_DR")
            if is_last and do_nxt and disjoint_dr_picks:
                trace.append("ENQ_STAGE1_NXT")
            run_hook()
            if any_ok:
                current_dev = 1
                trace.append("SET_DEV1")
                trace.append(f"SYNC_EV_DR(dev={current_dev})")
            trace.append(f"OVERWRITE_WLEN_{base}_{end}")
            if is_last and do_nxt and not disjoint_dr_picks:
                trace.append("ENQ_STAGE1_NXT")
        run_hook()

    return {
        "trace": trace,
        "hook_calls": hook_calls,
        "drbt_seen_slot": drbt_seen_slot,
    }


# ---------------------------------------------------------------------------
# Heterogeneous Legal Golden Fixtures for Meta-QA (3 Distinct Styles, 0 FP)
# ---------------------------------------------------------------------------

GOLDEN_SYM_PP_A = """
constexpr int kSymPpSlots = 2;
constexpr int kSymPpHostAtSlots = 8;
struct SymPpRuntime {
    cudaEvent_t ev_h2d_done[2][kSymPpHostAtSlots]{};
    bool h2d_armed[2][kSymPpHostAtSlots]{};
    long long* h_at[2][kSymPpHostAtSlots]{};
};
void sym_cleanup_all() {
    auto& rt = sym_rt();
    for (int d = 0; d < 2; ++d) {
        for (int s = 0; s < kSymPpHostAtSlots; ++s) {
            if (rt.h_at[d][s]) { cudaFreeHost(rt.h_at[d][s]); rt.h_at[d][s] = nullptr; }
            rt.ev_h2d_done[d][s] = nullptr;
            rt.h2d_armed[d][s] = false;
        }
    }
}
bool sym_pp_init_runtime() {
    auto& rt = sym_rt();
    for (int d = 0; d < 2; ++d) {
        for (int s = 0; s < kSymPpHostAtSlots; ++s) {
            cudaEventCreateWithFlags(&rt.ev_h2d_done[d][s], 0);
        }
    }
    return true;
}
long long* sym_pp_host_at(int dev, int slot, size_t min_items) noexcept {
    auto& rt = sym_rt();
    slot &= (kSymPpHostAtSlots - 1);
    for (int s = 0; s < kSymPpHostAtSlots; ++s) {
        if (rt.h_at[dev][s]) cudaFreeHost(rt.h_at[dev][s]);
    }
    return rt.h_at[dev][slot];
}
void sym_pp_wait_h2d_done(int dev, int slot) noexcept {
    slot &= (kSymPpHostAtSlots - 1);
}
void sym_pp_mark_h2d_done(int dev, int slot, void* st) noexcept {
    slot &= (kSymPpHostAtSlots - 1);
}
"""

GOLDEN_SYM_PP_B = """
// Style B: explicit 2x8 initializers, `= {}` mix, different loop variable names
static constexpr int kSymPpHostAtSlots = 8;
struct SymPpRuntime {
    cudaEvent_t ev_h2d_done[2][kSymPpHostAtSlots] = {
        {nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr},
        {nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr}
    };
    bool h2d_armed[2][kSymPpHostAtSlots] = {{}};
    long long* h_at[2][kSymPpHostAtSlots] = {};
};
void sym_cleanup_all() {
    for (int dev = 0; dev < 2; ++dev) {
        for (int idx = 0; idx < kSymPpHostAtSlots; ++idx) {
            if (rt.h_at[dev][idx]) cudaFreeHost(rt.h_at[dev][idx]);
            rt.ev_h2d_done[dev][idx] = nullptr;
            rt.h2d_armed[dev][idx] = false;
        }
    }
}
bool sym_pp_init_runtime() {
    for (int dev = 0; dev < 2; ++dev) {
        for (int idx = 0; idx < kSymPpHostAtSlots; ++idx) {
            cudaEventCreateWithFlags(&rt.ev_h2d_done[dev][idx], 0);
        }
    }
    return true;
}
long long* sym_pp_host_at(int d, int s, size_t n) noexcept {
    const int masked = s & (kSymPpHostAtSlots - 1);
    for (int k = 0; k < kSymPpHostAtSlots; ++k) {
        rt.h_at[d][k] = nullptr;
    }
    return rt.h_at[d][masked];
}
void sym_pp_wait_h2d_done(int d, int s) noexcept {
    const int k = s & (kSymPpHostAtSlots - 1);
    (void)k;
}
void sym_pp_mark_h2d_done(int d, int s, void* st) noexcept {
    const int k = s & (kSymPpHostAtSlots - 1);
    (void)k;
}
"""

GOLDEN_SYM_PP_C = """
/* Style C: comments with decoy text `kSymPpHostAtSlots = 4;`, `slot & 3` */
constexpr int kSymPpHostAtSlots = 8; // formerly 4
struct SymPpRuntime {
    cudaEvent_t ev_h2d_done[2][kSymPpHostAtSlots] = {};
    bool h2d_armed[2][kSymPpHostAtSlots]{};
    long long* h_at[2][kSymPpHostAtSlots] = {{}};
};
void sym_cleanup_all() {
    for (int d = 0; d < 2; ++d) {
        for (int s = 0; s < kSymPpHostAtSlots; ++s) {
            rt.h_at[d][s] = nullptr;
            rt.ev_h2d_done[d][s] = nullptr;
            rt.h2d_armed[d][s] = false;
        }
    }
}
bool sym_pp_init_runtime() {
    for (int d = 0; d < 2; ++d) {
        for (int s = 0; s < kSymPpHostAtSlots; ++s) {
            rt.ev_h2d_done[d][s] = nullptr;
        }
    }
    return true;
}
long long* sym_pp_host_at(int dev, int slot, size_t n) noexcept {
    slot &= (kSymPpHostAtSlots - 1);
    for (int s = 0; s < kSymPpHostAtSlots; ++s) rt.h_at[dev][s] = nullptr;
    return rt.h_at[dev][slot];
}
void sym_pp_wait_h2d_done(int dev, int slot) noexcept { slot &= (kSymPpHostAtSlots - 1); }
void sym_pp_mark_h2d_done(int dev, int slot, void* st) noexcept { slot &= (kSymPpHostAtSlots - 1); }
"""

GOLDEN_SEAMS_A = """
bool sym_pp_draft_batch_fused_argmax(Qwen4* e, const int* seqs, const int32_t* tokens, int m,
                                     Likeliest* d_dst, Likeliest* h_dst, int drbt_slot = 0) {
    const int dev_idx = (e->device_ != 0) ? 1 : 0;
    const int slot_bit = drbt_slot & 1;
    constexpr int kDrbtHrBase = 12;
    constexpr int kDrbtHrStride = 4;
    const size_t hr_total_rows = size_t(std::max(1, e->buf_rows_)) * size_t(std::max(1, e->hc_));
    const bool use_drbt_hr = (hr_total_rows >= size_t(kDrbtHrBase + 2 * kDrbtHrStride));
    static cudaEvent_t ev_drbt_hr[2][2] = {{nullptr, nullptr}, {nullptr, nullptr}};
    if (use_drbt_hr) cudaEventSynchronize(ev_drbt_hr[dev_idx][slot_bit]);
    if (!use_drbt_hr && e->ev_hr_) cudaEventSynchronize(e->ev_hr_);
    const size_t hr_row_off = use_drbt_hr ? size_t(kDrbtHrBase + slot_bit * kDrbtHrStride) : 0u;
    float* h_r_dst = e->h_r_ + hr_row_off * e_row;
    if (use_drbt_hr) cudaEventRecord(ev_drbt_hr[dev_idx][slot_bit], st);
    const int at_slot = 4 + slot_bit;
    long long* h_at = gm::sym_pp_host_at(dev_idx, at_slot, size_t(m) * 2u);
    gm::sym_pp_wait_h2d_done(dev_idx, at_slot);
    gm::sym_pp_mark_h2d_done(dev_idx, at_slot, e->st_);
    const bool defer_head = (!e->df2_ && !e->opt_.dump && e->opt_.window <= 2);
    std::vector<int> wkey;
    wkey.push_back(((e->opt_.window > 2) ? 1 : 0) | (defer_head ? 2 : 0));
    g_allow_defer_moe_combine = false;
    g_allow_defer_moe_combine = defer_head;
    e->layer_tail(L, il, m);
    g_allow_defer_moe_combine = false;
    if (e->opt_.window > 2) {
        flush_pending_moe_combine();
        cudaMemcpyAsync(own_k, e->r_, 16, cudaMemcpyDeviceToDevice, st);
    }
    e->gr_read(e->d_hc_head_, e->r_, e->xn_, e->xq_, nullptr, m);
    flush_pending_moe_combine();
    return true;
}

bool musa_sym_pp_bgen_mtp_packed_tiktok(Engine& e0, int burst) {
    auto keep_slot_gpu0 = [&](int idx, int kept, int prev_wlen) {
        cudaSetDevice(0);
        if (kept < prev_wlen) {
            e0.on_keep_truncate(e0.pos_ + 1, kept, prev_wlen);
        }
    };
    struct PendingGroupEmit {
        struct Entry { bool is_done = false; };
        Entry entries[12]{};
        int count = 0;
        bool flushed = true;
    };
    auto flush_emitted_group = [&](PendingGroupEmit& pge) {
        if (pge.flushed) return;
        std::printf("BT %d %d\\n", 0, 0);
        std::printf("BDONE %d %lld %s %.1f\\n", 0, 0LL, "stop", 0.0);
        std::fflush(stdout);
        pge.flushed = true;
    };
    auto emit_group = [&](int g, std::vector<int>& out_kept, PendingGroupEmit* deferred = nullptr) -> bool {
        PendingGroupEmit local_pge{};
        PendingGroupEmit& pge = deferred ? *deferred : local_pge;
        if (!deferred) flush_emitted_group(pge);
        return true;
    };
    auto draft_group_and_maybe_launch_nxt = [&](int g_dr, int g_nxt, int mb_nxt, int drbt_slot,
                                                bool do_draft, bool do_nxt, bool& nxt_ok,
                                                auto&& on_gpu1_queued) {
        bool ran_hook = false;
        auto run_hook_once = [&]() {
            if (!ran_hook) { ran_hook = true; on_gpu1_queued(); }
        };
        if (!do_draft) {
            if (do_nxt) nxt_ok = launch_grp_stage1(g_nxt, mb_nxt);
            run_hook_once();
            return;
        }
        if (sub_m >= 2 && sym_pp_draft_batch_fused_argmax(q4_1, sub_seqs, sub_toks, sub_m,
                                                          ded_d_picks, ded_h_picks, drbt_slot)) {
            cudaEventRecord(ev_dr, st1);
            if (do_nxt) nxt_ok = launch_grp_stage1(g_nxt, mb_nxt);
            run_hook_once();
            cudaSetDevice(1);
            cudaEventSynchronize(ev_dr);
            S[0].wlen = 2;
            return;
        }
        for (int base = 0; base < m; base += draft_chunk) {
            if (any_ok) cudaEventRecord(ev_dr, st1);
            if (is_last && do_nxt && disjoint_dr_picks) nxt_ok = launch_grp_stage1(g_nxt, mb_nxt);
            run_hook_once();
            if (any_ok) { cudaSetDevice(1); cudaEventSynchronize(ev_dr); }
            S[0].wlen = 1;
            if (is_last && do_nxt && !disjoint_dr_picks) nxt_ok = launch_grp_stage1(g_nxt, mb_nxt);
        }
        run_hook_once();
    };
    draft_group_and_maybe_launch_nxt(0, 1, 1, 0, true, false, dummy_ok, noop_hook);
    draft_group_and_maybe_launch_nxt(1, 0, 0, 1, true, false, dummy_ok, noop_hook);
    if (!launch_grp_stage0(1, 1, 0)) {
        const int prev_wl = S[0].wlen;
        keep_slot_gpu0(0, k0[0], prev_wl);
        return true;
    }
    for (int beat = 0; beat < max_beats; ++beat) {
        PendingGroupEmit pending_emit{};
        struct PendingGroupEmitFlushGuard {
            PendingGroupEmit& pge;
            decltype(flush_emitted_group)& fn;
            ~PendingGroupEmitFlushGuard() { fn(pge); }
        } pge_guard{pending_emit, flush_emitted_group};
        int prev_wlens[4] = {1, 1, 1, 1};
        prev_wlens[0] = S[0].wlen;
        emit_group(cur, kept_cur, &pending_emit);
        draft_group_and_maybe_launch_nxt(cur, nxt, mb_nxt, mb_cur & 1, cur_can_continue, true, st1_nxt_ok, [&]() {
            keep_slot_gpu0(grp[cur][0], kept_cur[0], prev_wlens[0]);
            flush_emitted_group(pending_emit);
        });
    }
    {
        const int prev_wl = S[0].wlen;
        keep_slot_gpu0(0, kept_fin[0], prev_wl);
    }
    return true;
}
"""

GOLDEN_SEAMS_B = """
// Style B: completely renamed vars, literal constants 12/4/20, std::function hook, `cur & 1`
bool sym_pp_draft_batch_fused_argmax(Qwen4* e, const int* seqs, const int32_t* tokens, int m,
                                     Likeliest* d_dst, Likeliest* h_dst, int ping_pong_id = 0) {
    const int card = (e->device_ != 0) ? 1 : 0;
    const int parity = ping_pong_id & 1;
    const size_t total_hr = size_t(e->buf_rows_) * size_t(e->hc_);
    const bool isolated_hr = (total_hr >= 20);
    static cudaEvent_t drbt_ev[2][2] = {};
    if (isolated_hr) cudaEventSynchronize(drbt_ev[card][parity]);
    if (!isolated_hr && e->ev_hr_) cudaEventSynchronize(e->ev_hr_);
    const size_t row_base = isolated_hr ? size_t(12 + parity * 4) : 0;
    (void)row_base;
    if (isolated_hr) cudaEventRecord(drbt_ev[card][parity], st);
    long long* h_at = gm::sym_pp_host_at(card, 4 + (ping_pong_id & 1), size_t(m) * 2u);
    gm::sym_pp_wait_h2d_done(card, 4 + (ping_pong_id & 1));
    gm::sym_pp_mark_h2d_done(card, 4 + (ping_pong_id & 1), e->st_);
    const bool can_defer = (2 >= e->opt_.window && !e->opt_.dump && !e->df2_);
    wkey.push_back(can_defer ? 1 : 0);
    g_allow_defer_moe_combine = false;
    g_allow_defer_moe_combine = can_defer;
    e->layer_tail(L, il, m);
    g_allow_defer_moe_combine = false;
    if (e->opt_.window > 2) {
        flush_pending_moe_combine();
        cudaMemcpyAsync(own_k, e->r_, 16, cudaMemcpyDeviceToDevice, st);
    }
    e->gr_read(e->d_hc_head_, e->r_, e->xn_, e->xq_, nullptr, m);
    flush_pending_moe_combine();
    return true;
}

bool musa_sym_pp_bgen_mtp_packed_tiktok(Engine& e0, int burst) {
    auto keep_slot_gpu0 = [&](int slot_i, int kept_n, int old_window_len) {
        if (kept_n < old_window_len) e0.on_keep_truncate(e0.pos_ + 1, kept_n, old_window_len);
    };
    struct GroupEmitQueue {
        int rows[16]{};
        bool flushed = true;
    };
    auto flush_queue = [&](GroupEmitQueue& q) {
        if (q.flushed) return;
        std::printf("BT %d %d\\n", 0, 0);
        std::printf("BDONE %d %lld %s %.1f\\n", 0, 0LL, "length", 0.0);
        std::fflush(stdout);
        q.flushed = true;
    };
    auto emit_group = [&](int g, std::vector<int>& out_kept, GroupEmitQueue* out_q = nullptr) -> bool {
        GroupEmitQueue tmp{};
        if (!out_q) flush_queue(tmp);
        return true;
    };
    auto draft_group_and_maybe_launch_nxt = [&](int g_dr, int g_nxt, int mb_nxt, int slot_id,
                                                bool do_draft, bool do_nxt, bool& nxt_ok,
                                                std::function<void()> after_enq) {
        bool fired = false;
        auto fire_once = [&]() { if (!fired) { fired = true; after_enq(); } };
        if (!do_draft) {
            if (do_nxt) nxt_ok = launch_grp_stage1(g_nxt, mb_nxt);
            fire_once();
            return;
        }
        if (sub_m >= 2 && sym_pp_draft_batch_fused_argmax(q4_1, sub_seqs, sub_toks, sub_m,
                                                          ded_d_picks, ded_h_picks, slot_id)) {
            cudaEventRecord(ev_dr, st1);
            if (do_nxt) nxt_ok = launch_grp_stage1(g_nxt, mb_nxt);
            fire_once();
            cudaSetDevice(1);
            cudaEventSynchronize(ev_dr);
            S[0].wlen = 2;
            return;
        }
        for (int base = 0; base < m; base += draft_chunk) {
            if (any_ok) cudaEventRecord(ev_dr, st1);
            if (is_last && do_nxt && disjoint_dr_picks) nxt_ok = launch_grp_stage1(g_nxt, mb_nxt);
            fire_once();
            if (any_ok) { cudaSetDevice(1); cudaEventSynchronize(ev_dr); }
            S[0].wlen = 1;
        }
        fire_once();
    };
    draft_group_and_maybe_launch_nxt(0, 1, 1, 0, true, false, ok, noop);
    draft_group_and_maybe_launch_nxt(1, 0, 0, 1, true, false, ok, noop);
    {
        const int saved_wl = S[0].wlen;
        keep_slot_gpu0(0, k0[0], saved_wl);
    }
    for (int step = 0; step < max_beats; ++step) {
        GroupEmitQueue q{};
        struct QueueGuard {
            GroupEmitQueue& ref;
            decltype(flush_queue)& f;
            ~QueueGuard() { f(ref); }
        } guard{q, flush_queue};
        int snap_w[4] = {1, 1, 1, 1};
        snap_w[0] = S[0].wlen;
        emit_group(cur, kept_cur, &q);
        draft_group_and_maybe_launch_nxt(cur, nxt, mb_nxt, cur & 1, cont, true, ok, [&]() {
            keep_slot_gpu0(grp[cur][0], kept_cur[0], snap_w[0]);
            flush_queue(q);
        });
    }
    {
        const int saved_wl = S[0].wlen;
        keep_slot_gpu0(0, kept_fin[0], saved_wl);
    }
    return true;
}
"""

GOLDEN_SEAMS_C = (
    "// Decoy comment: sym_pp_host_at(dev_idx, 0, ...) S[idx].wlen entries[8]\n"
    + GOLDEN_SEAMS_A.replace("kDrbtHrBase = 12", "kDrbtHrBase = 16")
                    .replace("mb_cur & 1", "beat % 2")
)


# ---------------------------------------------------------------------------
# Unit Test Suite (CCT + Counterexamples + Meta-QA + Live Repo Audit)
# ---------------------------------------------------------------------------

class WaveM10CPackedP0AndWlenFixTests(unittest.TestCase):
    # -----------------------------------------------------------------------
    # Test 1: R01 + R02 Physical Slot Disjointness, Bitmask & h_r_ Bounds CCT
    # -----------------------------------------------------------------------
    def test_01_r01_r02_slot_disjointness_and_hr_bounds_cct(self) -> None:
        # 1A: Table-driven host_at slot-count contract (R01)
        slot_count_cases = [
            # (kSymPpHostAtSlots, is_pow2, drbt_aliases_stage1_or_drwr)
            (8, True, False),   # Legal Wave M10-C contract
            (4, True, True),    # Legacy bug: 4 + (slot & 1) wraps & 3 -> [0..1], collides with stage1!
            (6, False, True),   # Non-power-of-2 bug: & 5 collapses bit 1, aliases slots!
            (2, True, True),    # Severe aliasing
        ]
        for cap, exp_pow2, exp_collision in slot_count_cases:
            with self.subTest(host_at_cap=cap):
                is_pow2 = cap > 0 and (cap & (cap - 1)) == 0
                self.assertEqual(is_pow2, exp_pow2)
                mask = cap - 1
                stage1_slots = {(mb & 1) & mask for mb in range(4)}
                drwr_slots = {(2 + (s & 1)) & mask for s in range(4)}
                drbt_slots = {(4 + (s & 1)) & mask for s in range(4)}
                has_collision = bool(
                    (drbt_slots & stage1_slots)
                    or (drbt_slots & drwr_slots)
                    or (stage1_slots & drwr_slots)
                    or len(drbt_slots) < 2
                )
                self.assertEqual(has_collision, exp_collision)

        # 1B: 16-beat interleaved schedule verifying 0 host_at collisions under cap=8
        for beat in range(16):
            mb_cur = beat & 1
            mb_nxt = mb_cur ^ 1
            s1_slot = mb_nxt & 7
            drwr_slot = (2 + (beat & 1)) & 7
            drbt_slot = (4 + (mb_cur & 1)) & 7
            self.assertEqual(len({s1_slot, drwr_slot, drbt_slot}), 3)
            self.assertIn(s1_slot, {0, 1})
            self.assertIn(drwr_slot, {2, 3})
            self.assertIn(drbt_slot, {4, 5})

        # 1C: h_r_ physical partitions disjointness & capacity fallback CCT (R02)
        part_draft_in = set(range(0, 2))
        part_drft = set(range(2, 4))
        part_drwr = set(range(4, 12))
        part_drbt_0 = set(range(12, 16))
        part_drbt_1 = set(range(16, 20))
        partitions = [part_draft_in, part_drft, part_drwr, part_drbt_0, part_drbt_1]
        for i in range(len(partitions)):
            for j in range(i + 1, len(partitions)):
                self.assertTrue(partitions[i].isdisjoint(partitions[j]))

        hr_cap_cases = [
            # (buf_rows, hc, m, drbt_slot, exp_isolated, exp_range_start, exp_in_bounds)
            (8, 1, 2, 0, False, 0, True),     # total=8 < 20 -> safe fallback to [0..1]
            (8, 1, 4, 1, False, 0, True),     # total=8 < 20 -> safe fallback to [0..3]
            (19, 1, 4, 1, False, 0, True),    # boundary 19 < 20 -> MUST NOT touch [16..19]
            (20, 1, 4, 0, True, 12, True),    # exact boundary 20 -> [12..15]
            (20, 1, 4, 1, True, 16, True),    # exact boundary 20 -> [16..19]
            (8, 4, 4, 0, True, 12, True),     # real Qwen4 typical (buf_rows=8, hc=4 -> 32 >= 20)
            (8, 4, 4, 1, True, 16, True),
            (64, 4, 2, 3, True, 16, True),    # odd drbt_slot=3 wraps via & 1 -> slot 1 [16..19]
        ]
        for buf_rows, hc, m, slot, exp_iso, exp_off, exp_ok in hr_cap_cases:
            with self.subTest(buf_rows=buf_rows, hc=hc, m=m, slot=slot):
                total = max(1, buf_rows) * max(1, hc)
                use_iso = total >= 20
                off = (12 + (slot & 1) * 4) if use_iso else 0
                in_bounds = (off + m) <= total
                self.assertEqual(use_iso, exp_iso)
                self.assertEqual(off, exp_off)
                self.assertEqual(in_bounds, exp_ok)

    # -----------------------------------------------------------------------
    # Test 2: R03 DRBT defer_head State Machine & wkey Collision CCT
    # -----------------------------------------------------------------------
    def test_02_r03_drbt_defer_head_and_wkey_cct(self) -> None:
        # Full constrained product over (df2, dump, window, gr_read_consumes) = 32 rows
        seen_keys: Dict[Tuple[int, int], bool] = {}
        for df2 in (False, True):
            for dump in (False, True):
                for window in (1, 2, 3, 4):
                    for consumes in (True, False):
                        with self.subTest(df2=df2, dump=dump, window=window, consumes=consumes):
                            res = simulate_drbt_defer_head(df2, dump, window, consumes, encode_defer_in_wkey=True)
                            exp_defer = (not df2) and (not dump) and (window <= 2)
                            self.assertEqual(res["defer_head"], exp_defer)
                            self.assertFalse(res["allow_defer_after"], "g_allow_defer_moe_combine leaked true!")
                            self.assertFalse(res["own_k_saw_pending"], "own_k copied uncombined r_!")
                            self.assertFalse(res["pending_after"], "pending combine survived gr_read fallback!")
                            # wkey_flag must never map two different defer_head behaviors to the same key
                            k = (int(window > 2), int(res["wkey_flag"]))
                            if k in seen_keys:
                                self.assertEqual(seen_keys[k], exp_defer)
                            else:
                                seen_keys[k] = exp_defer

        # Counterexample: omitting defer_head from wkey causes direct collision between df2=False & df2=True!
        bad_a = simulate_drbt_defer_head(df2=False, dump=False, window=2, gr_read_consumes=True, encode_defer_in_wkey=False)
        bad_b = simulate_drbt_defer_head(df2=True, dump=False, window=2, gr_read_consumes=True, encode_defer_in_wkey=False)
        self.assertNotEqual(bad_a["defer_head"], bad_b["defer_head"])
        self.assertEqual(bad_a["wkey_flag"], bad_b["wkey_flag"], "counterexample must prove collision when defer_head omitted")

    # -----------------------------------------------------------------------
    # Test 3: R04 wlen Overwrite Rollback P0 Bug CCT + Two Fatal Counterexamples
    # -----------------------------------------------------------------------
    def test_03_r04_wlen_overwrite_p0_bug_cct_and_counterexamples(self) -> None:
        # Exhaustive feasible tuples: (prev_wlen in {1,2}) x (kept <= prev_wlen) x (next_wlen in {1,2})
        cases = [
            # (prev_wlen, kept, next_wlen, buggy_fails_contract, witness_tag)
            (2, 1, 1, True,  "FATAL_CE1_MISSED_ROLLBACK_2_TO_1"),
            (1, 1, 2, True,  "FATAL_CE2_STALE_SNAP0_OVERWRITE_1_TO_2"),
            (2, 1, 2, False, "coincidentally_masked_rollback"),
            (2, 2, 2, False, "both_accepted_no_rollback"),
            (2, 2, 1, False, "accepted_then_wlen1"),
            (1, 1, 1, False, "steady_wlen1"),
        ]
        for prev_w, kept, next_w, exp_buggy_diverges, tag in cases:
            with self.subTest(tag=tag, prev_wlen=prev_w, kept=kept, next_wlen=next_w):
                oracle = oracle_wlen_step(prev_w, kept, next_w)
                fixed = simulate_wlen_step(prev_w, kept, next_w, use_fixed_explicit_prev=True)
                buggy = simulate_wlen_step(prev_w, kept, next_w, use_fixed_explicit_prev=False)
                self.assertEqual(fixed, oracle, f"Fixed path diverged from oracle on {tag}")
                self.assertEqual(buggy != oracle, exp_buggy_diverges, f"Buggy witness mismatch on {tag}")

        # Explicit assertions on the two catastrophic real-world B=4/B=8 failure modes:
        # CE1: slot rejected guess (2->1) AND cannot guess next beat (next_wlen=1) -> buggy leaves S_12 & kv=12!
        rb_b1, tr_b1, st_b1 = simulate_wlen_step(2, 1, 1, use_fixed_explicit_prev=False)
        rb_f1, tr_f1, st_f1 = simulate_wlen_step(2, 1, 1, use_fixed_explicit_prev=True)
        self.assertFalse(rb_b1)
        self.assertEqual(st_b1.gdn_state, "S_12")  # poisoned with rejected token state
        self.assertTrue(rb_f1)
        self.assertEqual(tr_f1, (11, 1, 2))
        self.assertEqual(st_f1.gdn_state, "S_11")

        # CE2: slot had wlen=1 (no snap0 taken!) AND gets a draft guess for next beat (next_wlen=2) -> buggy clobbers with STALE_S_OLD!
        rb_b2, _, st_b2 = simulate_wlen_step(1, 1, 2, use_fixed_explicit_prev=False)
        rb_f2, tr_f2, st_f2 = simulate_wlen_step(1, 1, 2, use_fixed_explicit_prev=True)
        self.assertTrue(rb_b2)
        self.assertEqual(st_b2.gdn_state, "STALE_S_OLD")  # catastrophic time-travel corruption!
        self.assertFalse(rb_f2)
        self.assertIsNone(tr_f2)
        self.assertEqual(st_f2.gdn_state, "S_11")

        # Multi-slot mixed group (B=8, m=4) containing BOTH CE1 & CE2 simultaneously in one beat
        mixed_group = [(2, 1, 1), (1, 1, 2), (2, 2, 2), (2, 1, 2)]
        for idx, (pw, kp, nw) in enumerate(mixed_group):
            self.assertEqual(
                simulate_wlen_step(pw, kp, nw, use_fixed_explicit_prev=True),
                oracle_wlen_step(pw, kp, nw),
                f"Mixed B=8 slot {idx} failed",
            )

    # -----------------------------------------------------------------------
    # Test 4: R05 PendingGroupEmit + RAII Guard + Exact-Once Overlap Hook CCT
    # -----------------------------------------------------------------------
    def test_04_r05_deferred_emit_and_exact_once_overlap_cct(self) -> None:
        # 4A: Deferred PendingGroupEmit byte-for-byte parity, 12-entry worst case, and exception safety
        worst_case_4slots = [
            (0, 2, 2, None, "stop"),
            (1, 2, 2, None, "cancel"),
            (2, 2, 2, None, "length"),
            (3, 2, 2, None, "length"),
        ]  # 8 BT + 4 BDONE = 12 entries!
        mixed_2slots = [
            (0, 2, 1, None, None),
            (1, 1, 1, "stop", None),
        ]

        emit_cases = [
            # (name, slots_spec, buf_cap, throw_stage, exp_exact_match, exp_flush_calls, exp_exc)
            ("b8_max12_normal", worst_case_4slots, 12, "none", True, 1, False),
            ("b8_max12_exc_after_emit", worst_case_4slots, 12, "after_emit_before_hook", True, 1, True),
            ("b8_max12_exc_in_hook", worst_case_4slots, 12, "inside_hook", True, 1, True),
            ("b8_exc_before_emit_noop", worst_case_4slots, 12, "before_emit", False, 0, True),
            ("b4_mixed_normal", mixed_2slots, 12, "none", True, 1, False),
            ("counterexample_cap8_truncates", worst_case_4slots, 8, "none", False, 1, False),
        ]
        for name, spec, cap, stage, exp_match, exp_flushes, exp_exc in emit_cases:
            with self.subTest(emit_case=name):
                r = simulate_pending_group_emit(spec, buf_cap=cap, throw_stage=stage)
                self.assertEqual(r["caught_exc"], exp_exc)
                self.assertEqual(r["flush_calls"], exp_flushes)
                if stage == "before_emit":
                    self.assertEqual(r["out_lines"], [])
                elif exp_match:
                    self.assertEqual(r["out_lines"], r["sync_lines"])
                    if spec is worst_case_4slots:
                        self.assertEqual(len(r["out_lines"]), 12)
                else:
                    self.assertNotEqual(r["out_lines"], r["sync_lines"])
                    self.assertEqual(len(r["out_lines"]), 8)

        # 4B: All 4 draft_group_and_maybe_launch_nxt execution paths + Prime/Drain
        sched_cases = [
            # (name, mode, m, do_draft, do_nxt, drbt_slot, disjoint, ok_mask)
            ("no_draft_with_nxt", "CHUNK", 4, False, True, 0, True, (True, True, True, True)),
            ("no_draft_prime_or_stop", "CHUNK", 2, False, False, 1, True, (True, True)),
            ("drbt_fast_b4_slot0", "DRBT_FAST", 2, True, True, 0, True, (True, True)),
            ("drbt_fast_b8_slot1", "DRBT_FAST", 4, True, True, 1, True, (True, True, True, True)),
            ("drbt_fast_prime_no_nxt", "DRBT_FAST", 4, True, False, 1, True, (True, True, True, True)),
            ("chunk_b4_disjoint_ok", "CHUNK", 2, True, True, 0, True, (True, True)),
            ("chunk_b8_disjoint_ok", "CHUNK", 4, True, True, 1, True, (True, True, True, True)),
            ("chunk_b8_disjoint_none_ok", "CHUNK", 4, True, True, 0, True, (False, False, False, False)),
            ("chunk_b4_nondisjoint_ok", "CHUNK", 2, True, True, 0, False, (True, True)),
            ("chunk_b8_nondisjoint_partial", "CHUNK", 4, True, True, 1, False, (False, True, True, False)),
        ]
        for name, mode, m, do_draft, do_nxt, slot, disjoint, ok_mask in sched_cases:
            with self.subTest(sched_case=name):
                res = simulate_draft_group_schedule(mode, m, do_draft, do_nxt, slot, disjoint, ok_mask)
                trace: List[str] = res["trace"]  # type: ignore[assignment]
                self.assertEqual(res["hook_calls"], 1, f"{name}: hook must run EXACTLY once, trace={trace}")

                hk_i = trace.index("HOOK_KEEP0_AND_FLUSH")
                # Every ev_dr sync and every wlen overwrite must happen STRICTLY AFTER hook
                for idx_t, ev in enumerate(trace):
                    if ev.startswith("SYNC_EV_DR"):
                        self.assertGreater(idx_t, hk_i, f"{name}: hook ran after SYNC_EV_DR: {trace}")
                        self.assertEqual(ev, "SYNC_EV_DR(dev=1)", f"{name}: device not restored to 1!")
                    if ev.startswith("OVERWRITE_WLEN"):
                        self.assertGreater(idx_t, hk_i, f"{name}: hook ran after OVERWRITE_WLEN: {trace}")

                if not do_draft and do_nxt:
                    self.assertLess(trace.index("ENQ_STAGE1_NXT"), hk_i)
                if mode == "DRBT_FAST" and do_draft:
                    self.assertEqual(res["drbt_seen_slot"], slot)
                    self.assertLess(trace.index("REC_EV_DR"), hk_i)
                    if do_nxt:
                        self.assertLess(trace.index("ENQ_STAGE1_NXT"), hk_i)
                if mode == "CHUNK" and do_draft and m == 2 and do_nxt and disjoint:
                    self.assertLess(trace.index("ENQ_STAGE1_NXT"), hk_i)

        # Counterexample: missing once-guard in m=4 chunked fallback fires hook TWICE (corrupting GPU0 pos += kept x2!)
        buggy_m4 = simulate_draft_group_schedule(
            "CHUNK", 4, True, True, 0, True, (True, True, True, True), buggy_no_once_guard=True
        )
        self.assertGreater(buggy_m4["hook_calls"], 1)

    # -----------------------------------------------------------------------
    # Test 5: R06 Closed-Loop Meta-QA (3 Golden Styles = 0 FP; 22 Mutants = 100% Kill)
    # -----------------------------------------------------------------------
    def test_05_r06_meta_qa_zero_fp_and_targeted_mutant_kills(self) -> None:
        # 5A: 3 heterogeneous legal styles -> strictly 0 false positives
        for idx, (sym_src, seams_src) in enumerate(
            (
                (GOLDEN_SYM_PP_A, GOLDEN_SEAMS_A),
                (GOLDEN_SYM_PP_B, GOLDEN_SEAMS_B),
                (GOLDEN_SYM_PP_C, GOLDEN_SEAMS_C),
            ),
            start=1,
        ):
            with self.subTest(golden_style=idx):
                self.assertEqual(audit_musa_sym_pp(sym_src), [], f"Golden style {idx} sym_pp FP")
                self.assertEqual(audit_seams_cpp(seams_src), [], f"Golden style {idx} seams FP")

        # 5B: 22 single-point adversarial mutants across R01..R05 -> 100% targeted kill
        sym_mutants: List[Tuple[str, str, Callable[[str], str]]] = [
            ("M01_slots_4", "R01.slots_value", lambda s: s.replace("kSymPpHostAtSlots = 8", "kSymPpHostAtSlots = 4")),
            ("M02_slots_6_nonpow2", "R01.slots_value", lambda s: s.replace("kSymPpHostAtSlots = 8", "kSymPpHostAtSlots = 6")),
            (
                "M03_stale_4elem_init",
                "R01.array_init",
                lambda s: s.replace(
                    "ev_h2d_done[2][kSymPpHostAtSlots]{};",
                    "ev_h2d_done[2][kSymPpHostAtSlots] = {{nullptr, nullptr, nullptr, nullptr}, {nullptr, nullptr, nullptr, nullptr}};",
                ),
            ),
            (
                "M04_uninit_h_at",
                "R01.array_init",
                lambda s: s.replace("h_at[2][kSymPpHostAtSlots]{};", "h_at[2][kSymPpHostAtSlots];"),
            ),
            (
                "M05_cleanup_hardcoded_4",
                "R01.loop_bound",
                lambda s: s.replace(
                    "for (int s = 0; s < kSymPpHostAtSlots; ++s) {\n            if (rt.h_at",
                    "for (int s = 0; s < 4; ++s) {\n            if (rt.h_at",
                ),
            ),
            (
                "M06_mask_hardcoded_3",
                "R01.mask_bound",
                lambda s: s.replace(
                    "void sym_pp_wait_h2d_done(int dev, int slot) noexcept {\n    slot &= (kSymPpHostAtSlots - 1);",
                    "void sym_pp_wait_h2d_done(int dev, int slot) noexcept {\n    slot &= 3;",
                ),
            ),
        ]

        seams_mutants: List[Tuple[str, str, Callable[[str], str]]] = [
            (
                "M07_drbt_missing_default_slot",
                "R02.drbt_param",
                lambda s: s.replace("int drbt_slot = 0)", ")"),
            ),
            (
                "M08_drbt_hardcoded_at0",
                "R02.at_slot_range",
                lambda s: s.replace("const int at_slot = 4 + slot_bit;", "const int at_slot = 0;"),
            ),
            (
                "M09_drbt_at_collides_drwr",
                "R02.at_slot_range",
                lambda s: s.replace("const int at_slot = 4 + slot_bit;", "const int at_slot = 2 + slot_bit;"),
            ),
            (
                "M10_drbt_asymmetric_wait_mark",
                "R02.at_slot_mismatch",
                lambda s: s.replace("sym_pp_mark_h2d_done(dev_idx, at_slot,", "sym_pp_mark_h2d_done(dev_idx, 0,"),
            ),
            (
                "M11_drbt_hr_collides_drwr",
                "R02.hr_offset",
                lambda s: s.replace("kDrbtHrBase = 12;", "kDrbtHrBase = 4;"),
            ),
            (
                "M12_drbt_hr_cap_too_small",
                "R02.hr_cap_guard",
                lambda s: s.replace("size_t(kDrbtHrBase + 2 * kDrbtHrStride)", "size_t(16)"),
            ),
            (
                "M13_drbt_defer_drops_df2",
                "R03.defer_cond",
                lambda s: s.replace("!e->df2_ && !e->opt_.dump && e->opt_.window <= 2", "!e->opt_.dump && e->opt_.window <= 2"),
            ),
            (
                "M14_drbt_wkey_omits_defer",
                "R03.wkey_defer",
                lambda s: s.replace("((e->opt_.window > 2) ? 1 : 0) | (defer_head ? 2 : 0)", "(e->opt_.window > 2) ? 1 : 0"),
            ),
            (
                "M15_drbt_no_reset_after_tail",
                "R03.defer_reset",
                lambda s: s.replace("e->layer_tail(L, il, m);\n    g_allow_defer_moe_combine = false;", "e->layer_tail(L, il, m);"),
            ),
            (
                "M16_drbt_win_gt2_missing_flush",
                "R03.win_gt2_flush",
                lambda s: s.replace(
                    "if (e->opt_.window > 2) {\n        flush_pending_moe_combine();",
                    "if (e->opt_.window > 2) {",
                ),
            ),
            (
                "M17_drbt_gr_head_missing_flush",
                "R03.gr_head_flush",
                lambda s: s.replace(
                    "e->gr_read(e->d_hc_head_, e->r_, e->xn_, e->xq_, nullptr, m);\n    flush_pending_moe_combine();",
                    "e->gr_read(e->d_hc_head_, e->r_, e->xn_, e->xq_, nullptr, m);",
                ),
            ),
            (
                "M18_keep0_reads_mutable_wlen",
                "R04.keep0_reads_mutable_wlen",
                lambda s: s.replace("if (kept < prev_wlen)", "if (kept < S[size_t(idx)].wlen)"),
            ),
            (
                "M19_keep0_half_fix_truncate_arg",
                "R04.keep0_truncate_arg",
                lambda s: s.replace("e0.on_keep_truncate(e0.pos_ + 1, kept, prev_wlen);", "e0.on_keep_truncate(e0.pos_ + 1, kept, 2);"),
            ),
            (
                "M20_emit_buf_cap8_truncates",
                "R05.emit_buf_cap",
                lambda s: s.replace("Entry entries[12]{};", "Entry entries[8]{};"),
            ),
            (
                "M21_missing_raii_guard",
                "R05.raii_guard_missing",
                lambda s: s.replace("~PendingGroupEmitFlushGuard() { fn(pge); }", "void manual_flush() { fn(pge); }"),
            ),
            (
                "M22_hook_after_ev_dr_sync",
                "R05.drbt_fast_order",
                lambda s: s.replace(
                    "run_hook_once();\n            cudaSetDevice(1);\n            cudaEventSynchronize(ev_dr);",
                    "cudaSetDevice(1);\n            cudaEventSynchronize(ev_dr);\n            run_hook_once();",
                ),
            ),
            (
                "M23_missing_dev1_restore_after_hook",
                "R05.drbt_dev1_restore",
                lambda s: s.replace(
                    "run_hook_once();\n            cudaSetDevice(1);\n            cudaEventSynchronize(ev_dr);",
                    "run_hook_once();\n            cudaEventSynchronize(ev_dr);",
                ),
            ),
            (
                "M24_chunk_raw_hook_double_fire",
                "R05.chunk_raw_hook",
                lambda s: s.replace(
                    "if (is_last && do_nxt && disjoint_dr_picks) nxt_ok = launch_grp_stage1(g_nxt, mb_nxt);\n            run_hook_once();",
                    "if (is_last && do_nxt && disjoint_dr_picks) nxt_ok = launch_grp_stage1(g_nxt, mb_nxt);\n            on_gpu1_queued();",
                ),
            ),
            (
                "M25_no_draft_forgets_hook",
                "R05.no_draft_hook",
                lambda s: s.replace(
                    "if (!do_draft) {\n            if (do_nxt) nxt_ok = launch_grp_stage1(g_nxt, mb_nxt);\n            run_hook_once();",
                    "if (!do_draft) {\n            if (do_nxt) nxt_ok = launch_grp_stage1(g_nxt, mb_nxt);",
                ),
            ),
            (
                "M26_drbt_call_omits_slot",
                "R05.drbt_slot_forward",
                lambda s: s.replace("ded_d_picks, ded_h_picks, drbt_slot))", "ded_d_picks, ded_h_picks))"),
            ),
            (
                "M27_drbt_hr_event_no_record",
                "R02.hr_events_lifecycle",
                lambda s: s.replace("if (use_drbt_hr) cudaEventRecord(ev_drbt_hr[dev_idx][slot_bit], st);", ""),
            ),
            (
                "M28_main_hook_passes_live_wlen",
                "R04.keep0_call_live_wlen",
                lambda s: s.replace(
                    "keep_slot_gpu0(grp[cur][0], kept_cur[0], prev_wlens[0]);",
                    "keep_slot_gpu0(grp[cur][0], kept_cur[0], S[size_t(grp[cur][0])].wlen);",
                ),
            ),
            (
                "M29_drain_keep0_2args",
                "R04.keep0_call_arity",
                lambda s: s.replace("keep_slot_gpu0(0, kept_fin[0], prev_wl);", "keep_slot_gpu0(0, kept_fin[0]);"),
            ),
            (
                "M30_flush_not_idempotent_double_print",
                "R05.flush_idempotent",
                lambda s: s.replace("if (pge.flushed) return;", ""),
            ),
        ]

        killed = 0
        for name, expected_rule, mutate in sym_mutants:
            with self.subTest(mutant=name):
                mut_src = mutate(GOLDEN_SYM_PP_A)
                self.assertNotEqual(mut_src, GOLDEN_SYM_PP_A, f"{name}: mutant was a no-op!")
                res = audit_musa_sym_pp(mut_src)
                rules = [r for r, _ in res]
                self.assertIn(expected_rule, rules, f"{name}: expected {expected_rule}, got {res}")
                killed += 1

        for name, expected_rule, mutate in seams_mutants:
            with self.subTest(mutant=name):
                mut_src = mutate(GOLDEN_SEAMS_A)
                self.assertNotEqual(mut_src, GOLDEN_SEAMS_A, f"{name}: mutant was a no-op!")
                res = audit_seams_cpp(mut_src)
                rules = [r for r, _ in res]
                self.assertIn(expected_rule, rules, f"{name}: expected {expected_rule}, got {res}")
                killed += 1

        self.assertEqual(killed, 30)

    # -----------------------------------------------------------------------
    # Test 6: R06 Live Repository Contract Audit
    # -----------------------------------------------------------------------
    def test_06_r06_live_repo_contract_audit(self) -> None:
        sym_src = MUSA_SYM_PP_HIP.read_text(encoding="utf-8")
        seams_src = SEAMS_CPP.read_text(encoding="utf-8")
        sym_errs = audit_musa_sym_pp(sym_src)
        seams_errs = audit_seams_cpp(seams_src)
        self.assertEqual(sym_errs, [], f"Live musa_sym_pp.hip violations: {sym_errs}")
        self.assertEqual(seams_errs, [], f"Live seams.cpp violations: {seams_errs}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
