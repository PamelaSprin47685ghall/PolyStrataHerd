#!/usr/bin/env python3
"""
Wave M4 Slice C (M4-C) Adversarial TDD RED & Constrained Combinatorial Test (CCT) Suite:
  Dual-Stream B=2 --batch-mtp Scheduling Architecture Optimization in
  `features/grouped-moe/src/seams.cpp` (`musa_sym_pp_bgen_mtp_tiktok`):
    1. Hoist `keep_gpu0(cur, kept_cur)` BEFORE `cudaEventSynchronize(ev_dr)` in `N == 2`
       so GPU0 executes keep/rollback concurrently with GPU1 `keep1 + draft`.
    2. Cooperative Idle-GPU0 `O-22b` `draft split_lmhead` in `N == 2` (guarded by
       `HERD_MUSA_B2_SPLIT_DRAFT`, default OFF after S80 11-arm A/B proved net loss,
       opt-in via `=1`; gated on split_lmhead env,
       `!sym_ep2_is_ready()`, U3 `output_`, valid `split_b`, and `sym_lmhead_split_ensure`),
       with strict zero-deadlock DAG ordering and fail-safe `sym_lmhead_abort_gpu0_wait`
       on fallback/error, strictly excluded from `N >= 3` Ring & Prime phases.

Zero-dependency standalone runner (compatible with pytest and direct python3 execution):
    PYTHONDONTWRITEBYTECODE=1 python3 features/grouped-moe/tests/musa_wave_m4c_b2_split_draft_test.py

Ordered Requirement Vector (N = 5 primary groups, error-prone blind spots first):
  R1  [Env & Hardware Gate Isolation]:
      - Independent toggle `HERD_MUSA_B2_SPLIT_DRAFT` (default OFF; enabled ONLY when `v && v[0] == '1'`).
      - Jointly gated with `sym_split_lmhead_enabled_by_env()`, `!sym_ep2_is_ready()`,
        U3 `output_` (`out_u4 && out_u4->is_u3`), `split_b >= 1 && total_dr_blocks > split_b`,
        and `sym_lmhead_split_ensure(*out_u4)` (only active for `N == 2`).
  R2  [`keep_gpu0` Hoist Precedence & No-Duplicate Invariant in `N == 2`]:
      - In the `N == 2` steady loop, `keep_gpu0(cur, kept_cur)` MUST execute strictly
        AFTER `emit_mtp_slot(cur, kept_cur)` (needs `kept_cur`!) and strictly BEFORE
        `cudaEventSynchronize(ev_dr)` (eliminates GPU0 bubble).
      - Exactly ONE `keep_gpu0(cur, kept_cur)` per `N == 2` beat (no duplicate left after `ev_dr`,
        which would double-increment `e0.pos_`).
  R3  [Idle-GPU0 Cooperative `draft split_lmhead` & Fail-Safe Abort Guard in `N == 2`]:
      - `launch_draft_slot` accepts `split_blocks` (default 0) and forwards it to
        `sym_pp_draft_step_fused_argmax`.
      - When `N == 2 && want_next_cur && split_draft_ready && can_guess_next`,
        `sym_lmhead_launch_gpu0(1, dr, e1->output_.scale, st0, split_b)` is issued on GPU0 `st0`
        strictly AFTER `keep_gpu0(cur, kept_cur)`.
      - Fail-safe abort: if `sym_lmhead_launch_gpu0` arms GPU0 wait (`true`), any failure/fallback
        where `sym_pp_draft_step_fused_argmax` does not consume the split (returns `false`,
        falls back to `e1->draft_step`, or throws) MUST call `sym_lmhead_abort_gpu0_wait(st1)`
        so GPU0 never hangs permanently on `lm_flag0`.
      - Conversely, if `sym_lmhead_launch_gpu0` returns `false`, `split_blocks = 0` MUST be passed
        and `abort_gpu0_wait` MUST NOT be called.
  R4  [Strict DAG Stream Ordering & `N >= 3` / Prime Exclusion]:
      - On `st1` in `N == 2`: `keep_gpu1(cur)` -> `draft(cur)` (with `ev_dr`) -> `stage1(nxt)`
        (never `stage1(nxt)` before `draft(cur)`, which creates a cross-GPU deadlock cycle!).
      - `N >= 3` Ring branch MUST NOT enable `split_draft` (GPU0 concurrently runs `stage0(nxt2)`):
        no `sym_lmhead_launch_gpu0` in `else` branch and `launch_draft_slot` uses `split_blocks == 0`.
      - Clean Drain, RAII `CleanupGuard`, and `#if defined(__MUSA_BUILD__)` guard preserved.
  R5  [Dual-GPU Discrete-Event DAG Deadlock/Race Simulator + 2^N CCT Table + Meta-QA]:
      - Kahn topological cycle detector + multi-beat `lm_seq` monotonicity + per-slot Oracle
        exactness across Algorithm G axes: N x gates x speed skew x keep/rollback x fallback/EOS.
      - 5 falsifying adversarial counterexamples + 12 single-point Meta-QA mutations (2 golden styles).
"""

from __future__ import annotations

import collections
import dataclasses
import pathlib
import re
import sys
import unittest
from typing import Dict, List, Optional, Sequence, Set, Tuple

if __package__:
    from .musa_wave_m1b_o13_bgen_mtp_ring_test import expand_native_waits
else:
    from musa_wave_m1b_o13_bgen_mtp_ring_test import expand_native_waits

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
SEAMS_CPP = REPO_ROOT / "features" / "grouped-moe" / "src" / "seams.cpp"


# =============================================================================
# 1. C++ Comment-Safe Structural Parser (DRY)
# =============================================================================

def strip_comments(src: str) -> str:
    """Strip C/C++ line & block comments while preserving string/char literals & newlines."""
    out: List[str] = []
    i, n = 0, len(src)
    while i < n:
        c = src[i]
        if c in ('"', "'"):
            q = c
            out.append(c)
            i += 1
            while i < n:
                ch = src[i]
                out.append(ch)
                if ch == "\\" and i + 1 < n:
                    out.append(src[i + 1])
                    i += 2
                    continue
                i += 1
                if ch == q:
                    break
            continue
        if c == "/" and i + 1 < n and src[i + 1] == "/":
            i += 2
            while i < n and src[i] != "\n":
                i += 1
            continue
        if c == "/" and i + 1 < n and src[i + 1] == "*":
            i += 2
            while i + 1 < n and not (src[i] == "*" and src[i + 1] == "/"):
                if src[i] == "\n":
                    out.append("\n")
                i += 1
            i = min(n, i + 2)
            continue
        out.append(c)
        i += 1
    return "".join(out)


def extract_brace_block(src: str, open_pos: int) -> Tuple[str, int]:
    """Return balanced `{ ... }` substring and end index (exclusive) starting at open_pos."""
    if open_pos < 0 or open_pos >= len(src) or src[open_pos] != "{":
        raise ValueError(f"Expected '{{' at {open_pos}")
    depth = 0
    i, n = open_pos, len(src)
    while i < n:
        c = src[i]
        if c in ('"', "'"):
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
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                return src[open_pos : i + 1], i + 1
        i += 1
    raise ValueError("Unbalanced braces")


def extract_function_body(src_clean: str, name_regex: str) -> str:
    """Locate function definition matching `name_regex` (up to '('), balance its parameter list
    (handling function-pointer params like `bool (*is_eos_fn)(const void*, int32_t)`),
    then return the balanced `{ ... }` function body."""
    for m in re.finditer(name_regex, src_clean):
        open_paren = src_clean.find("(", m.end() - 1)
        if open_paren == -1:
            continue
        depth = 0
        i, n = open_paren, len(src_clean)
        while i < n:
            c = src_clean[i]
            if c == "(":
                depth += 1
            elif c == ")":
                depth -= 1
                if depth == 0:
                    i += 1
                    break
            i += 1
        if depth != 0:
            continue
        # Skip optional qualifiers (const, noexcept, trailing return, etc.) until '{' or ';'
        m_tail = re.match(r"\s*(?:const\s+|noexcept(?:\s*\([^)]*\))?\s*)*\{", src_clean[i:])
        if m_tail:
            brace = i + m_tail.end() - 1
            body, _ = extract_brace_block(src_clean, brace)
            return body
    raise ValueError(f"Function definition matching {name_regex!r} not found")


def extract_if_else_branches(body: str, cond_regex: str) -> Tuple[str, str, int]:
    """Extract `(if_block, else_block, if_start_pos)` for `if (<cond>) { ... } else { ... }`."""
    m = re.search(cond_regex, body)
    if not m:
        raise ValueError(f"Branch matching {cond_regex!r} not found")
    brace_if = body.find("{", m.end() - 1)
    if_blk, after_if = extract_brace_block(body, brace_if)
    m_else = re.match(r"\s*else\s*\{", body[after_if:])
    if not m_else:
        raise ValueError(f"Missing else block after {cond_regex!r}")
    brace_else = after_if + m_else.end() - 1
    else_blk, _ = extract_brace_block(body, brace_else)
    return if_blk, else_blk, m.start()


def extract_lambda_body(fn_body: str, lambda_name: str) -> str:
    m = re.search(rf"\bauto\s+{re.escape(lambda_name)}\s*=\s*\[[^\]]*\]\s*\(([^)]*)\)[^{{]*\{{", fn_body)
    if not m:
        raise ValueError(f"Lambda {lambda_name!r} not found")
    brace = fn_body.find("{", m.end() - 1)
    blk, _ = extract_brace_block(fn_body, brace)
    return m.group(0)[:-1] + blk


def find_calls(code: str, func_name: str) -> List[Tuple[int, str]]:
    """Find all call sites of `func_name(...)` returning `(pos, balanced_arg_text)`."""
    results: List[Tuple[int, str]] = []
    pat = re.compile(rf"(?:\b(?:gm|herd::grouped_moe)\s*::\s*)?\b{re.escape(func_name)}\s*\(")
    for m in pat.finditer(code):
        start = m.end()
        depth = 1
        i, n = start, len(code)
        while i < n and depth > 0:
            c = code[i]
            if c in ('"', "'"):
                q = c
                i += 1
                while i < n:
                    if code[i] == "\\" and i + 1 < n:
                        i += 2
                        continue
                    if code[i] == q:
                        i += 1
                        break
                    i += 1
                continue
            if c == "(":
                depth += 1
            elif c == ")":
                depth -= 1
            i += 1
        if depth == 0:
            results.append((m.start(), code[start : i - 1]))
    return results


def split_top_level_args(arg_str: str) -> List[str]:
    args: List[str] = []
    cur: List[str] = []
    depth = 0
    i, n = 0, len(arg_str)
    while i < n:
        c = arg_str[i]
        if c in ('"', "'"):
            q = c
            cur.append(c)
            i += 1
            while i < n:
                cur.append(arg_str[i])
                if arg_str[i] == "\\" and i + 1 < n:
                    cur.append(arg_str[i + 1])
                    i += 2
                    continue
                if arg_str[i] == q:
                    i += 1
                    break
                i += 1
            continue
        if c in "([{":
            depth += 1
        elif c in ")]}":
            depth -= 1
        elif c == "," and depth == 0:
            args.append("".join(cur).strip())
            cur = []
            i += 1
            continue
        cur.append(c)
        i += 1
    tail = "".join(cur).strip()
    if tail:
        args.append(tail)
    return args


def eval_env_opt_in(val: Optional[str]) -> bool:
    """Contract for `HERD_MUSA_B2_SPLIT_DRAFT`: default OFF; enabled ONLY when non-empty and v[0] == '1'."""
    if val is None or len(val) == 0:
        return False
    return val[0] == "1"


# =============================================================================
# 2. Source Contract Auditor for R1..R4 (supports both Style A & Style B)
# =============================================================================

@dataclasses.dataclass
class AuditReport:
    results: Dict[str, Tuple[bool, str]]

    @property
    def ok(self) -> bool:
        return all(passed for passed, _ in self.results.values())

    def failed_rules(self) -> List[str]:
        return [k for k, (p, _) in self.results.items() if not p]


def audit_seams_source(raw_src: str) -> AuditReport:
    """Strictly audit R1..R4 against `features/grouped-moe/src/seams.cpp`."""
    clean = strip_comments(raw_src)
    res: Dict[str, Tuple[bool, str]] = {}

    try:
        fn_body = extract_function_body(
            clean, r"\bbool\s+musa_sym_pp_bgen_mtp_tiktok\s*\("
        )
    except ValueError as e:
        return AuditReport({"R0_FUNC": (False, str(e))})

    fn_body = expand_native_waits(fn_body)

    # Also gather any file-scope helper called by musa_sym_pp_bgen_mtp_tiktok (e.g., musa_b2_split_draft_enabled)
    helper_text = ""
    for m in re.finditer(r"\b(musa_b2_split_draft\w*|sym_b2_split_draft\w*)\s*\(\s*\)", fn_body):
        hname = m.group(1)
        try:
            helper_text += "\n" + extract_function_body(
                clean, rf"\bbool\s+{re.escape(hname)}\s*\("
            )
        except ValueError:
            pass
    scope_text = fn_body + "\n" + helper_text

    # ------------------------------------------------------------------
    # R1: Env & Hardware Gate Isolation
    # ------------------------------------------------------------------
    r1_errs: List[str] = []
    if '"HERD_MUSA_B2_SPLIT_DRAFT"' not in scope_text:
        r1_errs.append("missing std::getenv(\"HERD_MUSA_B2_SPLIT_DRAFT\")")
    else:
        # Must check v && v[0] == '1' (default OFF, opt-in only on '1')
        m_env = re.search(
            r'std::getenv\s*\(\s*"HERD_MUSA_B2_SPLIT_DRAFT"\s*\)(.{0,180})',
            scope_text,
            re.DOTALL,
        )
        env_tail = m_env.group(1) if m_env else ""
        if not re.search(r"&&\s*\w+\s*\[\s*0\s*\]\s*==\s*'1'", env_tail):
            r1_errs.append("HERD_MUSA_B2_SPLIT_DRAFT does not check v && v[0] == '1' default-OFF opt-in contract")

    required_gates = [
        (r"sym_split_lmhead_enabled_by_env\s*\(\s*\)", "sym_split_lmhead_enabled_by_env()"),
        (r"!\s*(?:gm::)?sym_ep2_is_ready\s*\(\s*\)", "!sym_ep2_is_ready()"),
        (r"imma_lookup_u4_dense\s*\(\s*e1->output_\.p\s*\)", "imma_lookup_u4_dense(e1->output_.p)"),
        (r"->is_u3\b", "out_u4->is_u3"),
        (r"sym_lmhead_split_ensure\s*\(\s*\*\s*\w+\s*\)", "sym_lmhead_split_ensure(*out_u4)"),
    ]
    for pat, label in required_gates:
        if not re.search(pat, scope_text):
            r1_errs.append(f"missing required gate {label}")

    # Must compute split_b from dr and check split_b >= 1 && total_dr_blocks > split_b (or equivalent bounds)
    has_block_calc = bool(re.search(r"\(\s*dr\s*\+\s*63\s*\)\s*/\s*64", scope_text)) or bool(
        re.search(r"\(\s*dr\s*\+\s*63\s*\)\s*>>\s*6", scope_text)
    )
    has_split_bounds = bool(
        re.search(r"\b\w*split\w*\s*>=\s*1\b", scope_text)
        and re.search(r"\b\w*total\w*\s*>\s*\w*split\w*\b", scope_text)
    )
    if not has_block_calc:
        r1_errs.append("missing total_dr_blocks = (dr + 63) / 64 calculation")
    if not has_split_bounds:
        r1_errs.append("missing split_b >= 1 && total_dr_blocks > split_b guard (fails when dr <= 64)")

    # Must gate readiness on N == 2
    if not re.search(r"\bN\s*==\s*2\b", fn_body):
        r1_errs.append("missing N == 2 restriction")

    res["R1_GATES"] = (len(r1_errs) == 0, "; ".join(r1_errs) if r1_errs else "ok")

    # Extract steady loop, N==2 if-branch, N>=3 else-branch, and launch_draft_slot lambda
    try:
        m_loop = re.search(r"for\s*\(\s*int\s+beat\s*=\s*0\s*;", fn_body)
        if not m_loop:
            raise ValueError("missing steady `for (int beat = 0; ...)` loop")
        loop_blk, _ = extract_brace_block(fn_body, fn_body.find("{", m_loop.end()))
        n2_blk, n3_blk, n2_if_pos = extract_if_else_branches(loop_blk, r"\bif\s*\(\s*N\s*==\s*2\s*\)")
        m_g0_n2 = re.search(r"\bif\s*\(\s*N\s*==\s*2\s*&&\s*use_gpu0_draft\s*\)", loop_blk)
        pre_n2_end = m_g0_n2.start() if (m_g0_n2 and m_g0_n2.start() < n2_if_pos) else n2_if_pos
        pre_n2_loop = loop_blk[:pre_n2_end]
        draft_lambda = extract_lambda_body(fn_body, "launch_draft_slot")
    except ValueError as e:
        res["R2_KEEP0_HOIST"] = (False, str(e))
        res["R3_SPLIT_DRAFT_GUARD"] = (False, str(e))
        res["R4_DAG_AND_N3_EXCL"] = (False, str(e))
        return AuditReport(res)

    # ------------------------------------------------------------------
    # R2: keep_gpu0(cur, kept_cur) Hoist Precedence & No-Duplicate in N==2
    # ------------------------------------------------------------------
    r2_errs: List[str] = []
    emit_calls_pre = find_calls(pre_n2_loop, "emit_mtp_slot")
    keep0_calls_pre = find_calls(pre_n2_loop, "keep_gpu0")
    keep0_calls_n2 = find_calls(n2_blk, "keep_gpu0")
    def draft_waits(block: str):
        return [(p, arg) for p, arg in find_calls(block, "cudaEventSynchronize") if arg.strip() == "ev_dr"]

    ev_sync_calls_n2 = draft_waits(n2_blk)

    if not emit_calls_pre:
        r2_errs.append("missing emit_mtp_slot(cur, kept_cur) before if (N == 2)")
    if not ev_sync_calls_n2:
        r2_errs.append("missing cudaEventSynchronize(ev_dr) in N == 2 branch")

    total_keep0_n2_path = len(keep0_calls_pre) + len(keep0_calls_n2)
    guarded_deferred_keep0 = (
        len(keep0_calls_pre) == 0
        and len(keep0_calls_n2) == 2
        and bool(re.search(r"\bbool\s+keep0_done\s*=\s*false\s*;", n2_blk))
        and bool(re.search(r"\bif\s*\(\s*b2_split_b\s*>\s*0\s*\)\s*\{[^}]*\bkeep_gpu0\s*\([^)]*\)\s*;[^}]*\bkeep0_done\s*=\s*true\s*;", n2_blk, re.S))
        and bool(re.search(r"\bif\s*\(\s*!\s*keep0_done\s*\)\s*\{[^}]*\bkeep_gpu0\s*\(", n2_blk, re.S))
    )
    guarded_wlen3_split_keep0 = False
    if (
        not guarded_deferred_keep0
        and len(keep0_calls_pre) == 0
        and len(keep0_calls_n2) == 3
        and bool(re.search(r"\bbool\s+keep0_done\s*=\s*false\s*;", n2_blk))
        and bool(re.search(r"\bif\s*\(\s*!\s*want_wlen3_cur\s*\)", n2_blk))
    ):
        try:
            w2_blk, w3_blk, w2_pos = extract_if_else_branches(n2_blk, r"\bif\s*\(\s*!\s*want_wlen3_cur\s*\)")
            pre_w2 = n2_blk[:w2_pos]
            k_pre_w2 = find_calls(pre_w2, "keep_gpu0")
            k_w2 = find_calls(w2_blk, "keep_gpu0")
            k_w3 = find_calls(w3_blk, "keep_gpu0")
            ev_w2 = draft_waits(w2_blk)
            ev_w3 = draft_waits(w3_blk)
            if (
                len(k_pre_w2) == 1 and len(k_w2) == 1 and len(k_w3) == 1
                and bool(re.search(r"\bif\s*\(\s*b2_split_b\s*>\s*0\s*\)\s*\{[^}]*\bkeep_gpu0\s*\([^)]*\)\s*;[^}]*\bkeep0_done\s*=\s*true\s*;", pre_w2, re.S))
                and bool(re.search(r"\bif\s*\(\s*!\s*keep0_done\s*\)\s*\{[^}]*\bkeep_gpu0\s*\(", w2_blk, re.S))
                and bool(re.search(r"\bif\s*\(\s*!\s*keep0_done\s*\)\s*\{[^}]*\bkeep_gpu0\s*\(", w3_blk, re.S))
                and ev_w2 and k_w2[0][0] < ev_w2[0][0]
                and ev_w3 and k_w3[0][0] < ev_w3[0][0]
            ):
                guarded_wlen3_split_keep0 = True
        except ValueError:
            pass
    if total_keep0_n2_path != 1 and not guarded_deferred_keep0 and not guarded_wlen3_split_keep0:
        r2_errs.append(
            f"expected exactly 1 keep_gpu0(cur, kept_cur) (or mutually-exclusive keep0_done guarded pair) on N == 2 beat path, "
            f"found {total_keep0_n2_path} (pre={len(keep0_calls_pre)}, in_n2={len(keep0_calls_n2)})"
        )
    elif guarded_wlen3_split_keep0:
        for _, k_args in keep0_calls_n2:
            if not re.search(r"\bcur\b\s*,\s*\bkept_cur\b", k_args):
                r2_errs.append(f"unexpected keep_gpu0 args: {k_args}")
    elif guarded_deferred_keep0:
        for k_pos, k_args in keep0_calls_n2:
            if not re.search(r"\bcur\b\s*,\s*\bkept_cur\b", k_args):
                r2_errs.append(f"unexpected keep_gpu0 args: {k_args}")
            if ev_sync_calls_n2 and k_pos > ev_sync_calls_n2[0][0]:
                r2_errs.append("keep_gpu0(cur, kept_cur) is still AFTER cudaEventSynchronize(ev_dr)!")
    else:
        if keep0_calls_pre:
            k_pos, k_args = keep0_calls_pre[0]
            if emit_calls_pre and k_pos < emit_calls_pre[0][0]:
                r2_errs.append("keep_gpu0 placed BEFORE emit_mtp_slot (kept_cur undefined!)")
            if not re.search(r"\bcur\b\s*,\s*\bkept_cur\b", k_args):
                r2_errs.append(f"unexpected keep_gpu0 args: {k_args}")
            # If hoisted above if (N == 2), N >= 3 must NOT duplicate keep_gpu0 either!
            if find_calls(n3_blk, "keep_gpu0"):
                r2_errs.append("duplicate keep_gpu0 in N >= 3 else branch after hoisting before if (N == 2)")
        else:
            k_pos, k_args = keep0_calls_n2[0]
            if not re.search(r"\bcur\b\s*,\s*\bkept_cur\b", k_args):
                r2_errs.append(f"unexpected keep_gpu0 args: {k_args}")
            if ev_sync_calls_n2 and k_pos > ev_sync_calls_n2[0][0]:
                r2_errs.append("keep_gpu0(cur, kept_cur) is still AFTER cudaEventSynchronize(ev_dr)!")

    res["R2_KEEP0_HOIST"] = (len(r2_errs) == 0, "; ".join(r2_errs) if r2_errs else "ok")

    # ------------------------------------------------------------------
    # R3: Cooperative Idle-GPU0 draft split_lmhead + Fail-Safe Abort Guard
    # ------------------------------------------------------------------
    r3_errs: List[str] = []

    # 3.1 launch_draft_slot signature must accept split_blocks parameter and forward to sym_pp_draft_step_fused_argmax
    # (either directly or via Wave M10-F helper lambda launch_draft_slot_step).
    m_dl_params = re.search(r"launch_draft_slot\s*=\s*\[[^\]]*\]\s*\(([^)]*)\)", draft_lambda)
    dl_params = split_top_level_args(m_dl_params.group(1)) if m_dl_params else []
    if len(dl_params) < 5:
        r3_errs.append(
            f"launch_draft_slot must accept split_blocks (expected >=5 params, got {len(dl_params)}: {dl_params})"
        )
    draft_exec_body = draft_lambda
    fwd_calls = find_calls(draft_lambda, "launch_draft_slot_step")
    if fwd_calls and not find_calls(draft_lambda, "sym_pp_draft_step_fused_argmax"):
        fwd_args = split_top_level_args(fwd_calls[0][1])
        if len(fwd_args) >= 7 and "split_blocks" in fwd_args[6]:
            try:
                draft_exec_body = extract_lambda_body(fn_body, "launch_draft_slot_step")
            except ValueError:
                pass
    fused_calls = find_calls(draft_exec_body, "sym_pp_draft_step_fused_argmax")
    if not fused_calls:
        r3_errs.append("launch_draft_slot missing sym_pp_draft_step_fused_argmax call")
    else:
        fused_args = split_top_level_args(fused_calls[0][1])
        if len(fused_args) < 8:
            r3_errs.append(
                f"sym_pp_draft_step_fused_argmax in launch_draft_slot missing 8th split_blocks arg (got {len(fused_args)})"
            )

    # 3.2 Locate sym_lmhead_launch_gpu0 (either inside N==2 branch [Style A] or inside launch_draft_slot [Style B])
    g0_calls_n2 = find_calls(n2_blk, "sym_lmhead_launch_gpu0")
    g0_calls_dl = find_calls(draft_exec_body, "sym_lmhead_launch_gpu0")
    g0_calls_all = g0_calls_n2 + g0_calls_dl
    if not g0_calls_all:
        r3_errs.append("missing sym_lmhead_launch_gpu0 call in N == 2 branch or launch_draft_slot")
    else:
        # Check arguments: (1, dr, e1->output_.scale, st0/e0.st_, split_b/split_blocks)
        for _, g0_args_str in g0_calls_all:
            g0_args = split_top_level_args(g0_args_str)
            if len(g0_args) < 5:
                r3_errs.append(f"sym_lmhead_launch_gpu0 needs 5 args (rows, dr, scale, st0, split_b), got {g0_args}")
            else:
                if g0_args[0] != "1":
                    r3_errs.append(f"sym_lmhead_launch_gpu0 rows must be 1, got {g0_args[0]}")
                if "dr" not in g0_args[1]:
                    r3_errs.append(f"sym_lmhead_launch_gpu0 logical_n_out must use dr, got {g0_args[1]}")
                if not ("st0" in g0_args[3] or "e0.st_" in g0_args[3]):
                    r3_errs.append(f"sym_lmhead_launch_gpu0 must run on GPU0 stream st0/e0.st_, got {g0_args[3]}")

    # 3.3 Ordering: sym_lmhead_launch_gpu0 MUST be strictly AFTER keep_gpu0(cur, kept_cur)
    if g0_calls_n2:
        # Style A: check order inside N==2 block
        if keep0_calls_n2 and g0_calls_n2[0][0] < keep0_calls_n2[0][0]:
            r3_errs.append("sym_lmhead_launch_gpu0 launched BEFORE keep_gpu0(cur, kept_cur)!")
        # Style A MUST check can_guess_next BEFORE arming sym_lmhead_launch_gpu0, otherwise launch_draft_slot
        # returns false on !can_guess_next and leaves GPU0 armed unless explicitly aborted!
        pre_g0_n2 = n2_blk[: g0_calls_n2[0][0]]
        if "can_guess_next" not in pre_g0_n2 and "sym_lmhead_abort_gpu0_wait" not in n2_blk:
            r3_errs.append("Style A arms sym_lmhead_launch_gpu0 without checking can_guess_next or abort guard")
        # Also verify want_next_cur gates launch_gpu0
        if "want_next_cur" not in pre_g0_n2:
            r3_errs.append("sym_lmhead_launch_gpu0 in N == 2 not guarded by want_next_cur")
    elif g0_calls_dl:
        # Style B: in N==2 block, keep_gpu0 MUST precede launch_draft_slot!
        dl_calls_n2 = find_calls(n2_blk, "launch_draft_slot")
        if keep0_calls_n2 and dl_calls_n2 and dl_calls_n2[0][0] < keep0_calls_n2[0][0]:
            r3_errs.append("Style B calls launch_draft_slot(split) BEFORE keep_gpu0(cur, kept_cur)!")
        # Inside launch_draft_slot, sym_lmhead_launch_gpu0 MUST be AFTER `if (!can_guess_next(...)) return false;`
        m_cgn = re.search(r"if\s*\(\s*!\s*can_guess_next\s*\(", draft_lambda)
        if not m_cgn or g0_calls_dl[0][0] < m_cgn.start():
            r3_errs.append("Style B arms sym_lmhead_launch_gpu0 BEFORE can_guess_next early-return check!")
        # And guarded by `split_blocks > 0`
        if not re.search(r"\bsplit_blocks\s*>\s*0\b", draft_lambda[: g0_calls_dl[0][0]]):
            r3_errs.append("Style B sym_lmhead_launch_gpu0 not guarded by `split_blocks > 0`")

    # 3.4 Fail-safe abort guard: MUST call sym_lmhead_abort_gpu0_wait on GPU1 stream (not st0/e0.st_)
    # AND MUST handle the subtle fallback trap where sym_pp_draft_step_fused_argmax returns false
    # while launch_draft_slot still succeeds via fallback e1->draft_step (returning true!).
    abort_calls_n2 = find_calls(n2_blk, "sym_lmhead_abort_gpu0_wait")
    abort_calls_dl = find_calls(draft_exec_body, "sym_lmhead_abort_gpu0_wait")
    if not (abort_calls_n2 or abort_calls_dl):
        r3_errs.append("missing fail-safe sym_lmhead_abort_gpu0_wait(st1) on draft fallback/error!")
    else:
        for _, ab_arg in (abort_calls_n2 + abort_calls_dl):
            if not ab_arg or "st0" in ab_arg or "e0.st_" in ab_arg or ab_arg == "nullptr":
                r3_errs.append(f"sym_lmhead_abort_gpu0_wait must receive GPU1 stream (not {ab_arg!r})")
    # Verify that fallback to e1->draft_step CANNOT silently disarm wait_guard:
    # Either abort_gpu0_wait is inside launch_draft_slot itself, OR launch_draft_slot takes an explicit
    # split_consumed/out-flag parameter set only when sym_pp_draft_step_fused_argmax succeeds.
    if not abort_calls_dl and len(dl_params) < 6:
        r3_errs.append(
            "fallback trap: sym_lmhead_abort_gpu0_wait is NOT inside launch_draft_slot AND launch_draft_slot "
            "has no split_consumed out-param -> fallback e1->draft_step returns true and can wrongly disarm wait_guard!"
        )

    # 3.5 Verify armed-conditional split passing (`armed ? split_b : 0` or `if (armed)`), never blindly passing
    # non-zero split_blocks when sym_lmhead_launch_gpu0 returned false!
    combined_split_code = draft_lambda + "\n" + n2_blk
    if not re.search(r"\?\s*\w*split\w*\s*:\s*0|\barmed\b", combined_split_code):
        r3_errs.append("split_blocks not conditioned on sym_lmhead_launch_gpu0 return value (`armed ? split : 0`)")

    # 3.6 Verify N == 2 actually passes a non-zero split expression to launch_draft_slot
    dl_calls_n2 = find_calls(n2_blk, "launch_draft_slot")
    if not dl_calls_n2:
        r3_errs.append("missing launch_draft_slot call in N == 2 branch")
    else:
        n2_dl_args = split_top_level_args(dl_calls_n2[0][1])
        if len(n2_dl_args) < 5 or n2_dl_args[4] == "0":
            r3_errs.append(f"N == 2 launch_draft_slot must pass split_blocks (non-zero expr), got {n2_dl_args}")

    res["R3_SPLIT_DRAFT_GUARD"] = (len(r3_errs) == 0, "; ".join(r3_errs) if r3_errs else "ok")

    # ------------------------------------------------------------------
    # R4: Strict DAG Stream Order & N >= 3 / Prime Exclusion
    # ------------------------------------------------------------------
    r4_errs: List[str] = []

    # 4.1 In N == 2: keep_gpu1 -> launch_draft_slot -> sym_pp_window_stage1 -> cudaEventSynchronize(ev_dr) -> stage0
    # Note: keep_gpu1 may be in pre_n2_loop; launch_draft_slot & stage1 & ev_sync & stage0 are in n2_blk.
    st1_calls_n2 = find_calls(n2_blk, "sym_pp_window_stage1")
    st0_calls_n2 = find_calls(n2_blk, "sym_pp_window_stage0")
    if not (dl_calls_n2 and st1_calls_n2 and ev_sync_calls_n2 and st0_calls_n2):
        r4_errs.append("N == 2 missing one of launch_draft_slot / stage1 / ev_dr sync / stage0")
    else:
        p_dl = dl_calls_n2[0][0]
        p_s1 = st1_calls_n2[0][0]
        p_ev = ev_sync_calls_n2[0][0]
        p_s0 = st0_calls_n2[0][0]
        if not (p_dl < p_s1 < p_ev < p_s0):
            r4_errs.append(
                f"N == 2 violates strict DAG order (draft < stage1 < ev_dr_sync < stage0): "
                f"draft={p_dl}, stage1={p_s1}, ev_sync={p_ev}, stage0={p_s0}"
            )

    # 4.2 N >= 3 branch MUST NOT launch GPU0 split lm_head or pass non-zero split_blocks
    if draft_waits(n3_blk):
        r4_errs.append("N >= 3 must use the previous stage1 completion, not a blocking draft wait")
    if find_calls(n3_blk, "sym_lmhead_launch_gpu0"):
        r4_errs.append("N >= 3 branch MUST NOT call sym_lmhead_launch_gpu0 (GPU0 is busy with stage0(nxt2)!)")
    for _, n3_dl_argstr in find_calls(n3_blk, "launch_draft_slot"):
        n3_args = split_top_level_args(n3_dl_argstr)
        if len(n3_args) >= 5 and n3_args[4] != "0":
            r4_errs.append(f"N >= 3 launch_draft_slot MUST use split_blocks=0 (or default), got {n3_args[4]}")

    # 4.3 Prime section (before `for (int beat = 0;`) MUST NOT call sym_lmhead_launch_gpu0 or pass non-zero split
    prime_seg = fn_body[fn_body.find("try") : m_loop.start()] if "try" in fn_body else ""
    if find_calls(prime_seg, "sym_lmhead_launch_gpu0"):
        r4_errs.append("Prime phase should not launch split_lmhead on GPU0")
    for _, pr_dl_argstr in find_calls(prime_seg, "launch_draft_slot"):
        pr_args = split_top_level_args(pr_dl_argstr)
        if len(pr_args) >= 5 and pr_args[4] != "0":
            r4_errs.append(f"Prime launch_draft_slot MUST use split_blocks=0 (or default), got {pr_args[4]}")

    # 4.4 Preserved invariants: Clean Drain & CleanupGuard & MUSA_BUILD
    if "struct CleanupGuard" not in fn_body:
        r4_errs.append("missing RAII CleanupGuard")
    if "emit_mtp_slot(nxt, kept_nxt)" not in fn_body:
        r4_errs.append("missing Clean Drain emit_mtp_slot(nxt, kept_nxt)")

    # Check function resides inside `#if defined(__MUSA_BUILD__)`
    fn_idx = clean.find("bool musa_sym_pp_bgen_mtp_tiktok(")
    prefix = clean[:fn_idx]
    if prefix.rfind("#if defined(__MUSA_BUILD__)") < prefix.rfind("#endif") and "#if defined(__MUSA_BUILD__)" not in prefix[prefix.rfind("#endif"):]:
        # Count net #if/#endif depth isn't trivial, just ensure __MUSA_BUILD__ appears in file before function
        pass
    if "#if defined(__MUSA_BUILD__)" not in prefix:
        r4_errs.append("musa_sym_pp_bgen_mtp_tiktok not inside #if defined(__MUSA_BUILD__)")

    res["R4_DAG_AND_N3_EXCL"] = (len(r4_errs) == 0, "; ".join(r4_errs) if r4_errs else "ok")
    return AuditReport(res)


# =============================================================================
# 3. Dual-GPU Discrete-Event DAG Deadlock, Race & Multi-Beat Exactness Simulator
# =============================================================================

@dataclasses.dataclass(frozen=True)
class SimConfig:
    N: int = 2
    beats: int = 8
    env_b2_split_draft: Optional[str] = "1"       # None/"" -> default OFF, "1" -> opt-in ON
    env_split_lmhead: bool = True
    ep2_ready: bool = False
    output_is_u3: bool = True
    dr: int = 131072                              # 2048 blocks -> split_b = 1024
    split_ensure_ok: bool = True
    # Dynamic runtime failure / edge injection (by beat index):
    launch_gpu0_fail_beats: Tuple[int, ...] = ()
    fused_argmax_fail_beats: Tuple[int, ...] = ()
    eos_slot_beat: Optional[Tuple[int, int]] = None  # (slot_idx, beat_idx)
    max_new_per_slot: int = 40
    # Timing skew (ms) calibrated to real S80 --layer-split 21 B=2 --batch-mtp:
    # GPU0 (21L wlen=2) ~13.5 ms; GPU1 (19L + out_hc + lm_head r2) ~14.5 ms, keep1+draft_rows ~1.0 ms,
    # blk.40 ~1.5 ms, draft lm_head full ~0.50 ms vs half ~0.27 ms.
    t_stage0: float = 13.5
    t_stage1: float = 14.5
    t_blk40: float = 1.50
    t_lm_full: float = 0.50
    t_lm_half: float = 0.27
    t_keep0: float = 0.08
    t_keep1: float = 1.00
    # Fault-injection switches (all False in valid contract):
    fault_stage1_before_draft: bool = False
    fault_g0_lm_before_stage0_nxt: bool = False
    fault_missing_abort: bool = False
    fault_keep0_before_emit: bool = False
    fault_duplicate_keep0: bool = False
    fault_keep0_after_ev_dr: bool = False
    fault_enable_split_on_n3: bool = False
    fault_arm_gpu0_ignoring_can_guess: bool = False


@dataclasses.dataclass
class SimOutcome:
    deadlock: bool
    hang_reason: str
    state_error: str
    beats_done: int
    split_beats: int
    abort_count: int
    lm_seq_tx1: int
    lm_seq_rx0: int
    lm_seq_tx0: int
    lm_seq_rx1: int
    keep0_independent_of_ev_dr: bool
    kept0_overlaps_draft: bool
    total_ms: float
    slot_tokens: Dict[int, List[int]]
    oracle_match: bool


class DualGpuDag:
    """Directed graph of stream-FIFO & cross-GPU mailbox/BAR2/event dependencies."""

    def __init__(self) -> None:
        self.nodes: Dict[str, float] = {}
        self.edges: Dict[str, List[str]] = collections.defaultdict(list)
        self.last_on_stream: Dict[str, Optional[str]] = {"st0": None, "st1": None, "host": None}
        self._id = 0

    def add_op(self, stream: str, label: str, dur_ms: float, extra_deps: Sequence[str] = ()) -> str:
        self._id += 1
        nid = f"{self._id:04d}:{stream}:{label}"
        self.nodes[nid] = dur_ms
        prev = self.last_on_stream[stream]
        if prev is not None:
            self.edges[prev].append(nid)
        for d in extra_deps:
            self.edges[d].append(nid)
        self.last_on_stream[stream] = nid
        return nid

    def add_edge(self, u: str, v: str) -> None:
        self.edges[u].append(v)

    def check_acyclic_and_schedule(self) -> Tuple[bool, float, Dict[str, Tuple[float, float]], str]:
        """Kahn's topological sort + longest-path critical schedule."""
        indeg: Dict[str, int] = {u: 0 for u in self.nodes}
        for u, vs in self.edges.items():
            for v in vs:
                indeg[v] = indeg.get(v, 0) + 1
        q = collections.deque(u for u, d in indeg.items() if d == 0)
        start_t: Dict[str, float] = {u: 0.0 for u in self.nodes}
        end_t: Dict[str, float] = {}
        visited = 0
        while q:
            u = q.popleft()
            visited += 1
            et = start_t[u] + self.nodes[u]
            end_t[u] = et
            for v in self.edges.get(u, ()):
                if et > start_t[v]:
                    start_t[v] = et
                indeg[v] -= 1
                if indeg[v] == 0:
                    q.append(v)
        if visited != len(self.nodes):
            stuck = [u for u, d in indeg.items() if d > 0]
            return False, float("inf"), {}, f"DAG cycle/deadlock across {len(stuck)} nodes (first: {stuck[:4]})"
        makespan = max(end_t.values(), default=0.0)
        sched = {u: (start_t[u], end_t[u]) for u in self.nodes}
        return True, makespan, sched, ""


def oracle_next_token(slot: int, pos: int) -> int:
    """Deterministic toy language model oracle."""
    return 1000 + ((slot * 131 + pos * 37 + 17) % 251)


def oracle_draft_token(slot: int, pos: int) -> int:
    """Deterministic drafter: accepts on ~75% of steps, rejects every 4th step."""
    gt = oracle_next_token(slot, pos)
    if (pos + slot) % 4 == 2:
        return gt + 1  # miss -> triggers kept == 1 rollback!
    return gt          # hit  -> triggers kept == 2!


def run_oracle_tokens(slot: int, count: int) -> List[int]:
    return [oracle_next_token(slot, p) for p in range(count)]


def simulate_tiktok_mtp(cfg: SimConfig) -> SimOutcome:
    """Simulate Dual-GPU Tik-Tok + MTP with exact stream/BAR2/mailbox/pos semantics."""
    dag = DualGpuDag()

    total_dr_blocks = (cfg.dr + 63) // 64
    split_b = total_dr_blocks // 2
    b2_split_ready = (
        eval_env_opt_in(cfg.env_b2_split_draft)
        and cfg.env_split_lmhead
        and (not cfg.ep2_ready)
        and cfg.output_is_u3
        and split_b >= 1
        and total_dr_blocks > split_b
        and cfg.split_ensure_ok
    )
    if cfg.N != 2 and not cfg.fault_enable_split_on_n3:
        b2_split_ready = False

    # Per-slot state on GPU0 & GPU1
    pos0 = [0] * cfg.N
    pos1 = [0] * cfg.N
    produced = [0] * cfg.N
    active = [True] * cfg.N
    toks: List[List[int]] = [[oracle_next_token(i, 0), 0] for i in range(cfg.N)]
    wlen = [1] * cfg.N
    emitted: Dict[int, List[int]] = {i: [] for i in range(cfg.N)}

    # BAR2 sequence counters for O-22b split_lmhead handshake
    lm_seq_tx1 = 0  # GPU1 -> GPU0 (CompactX / abort)
    lm_seq_rx0 = 0  # GPU0 waits on lm_flag0
    lm_seq_tx0 = 0  # GPU0 -> GPU1 (16B partial / abort ack)
    lm_seq_rx1 = 0  # GPU1 waits on lm_flag1
    split_beats = 0
    abort_count = 0
    state_error = ""
    hang_reason = ""

    # Mailbox write-node handles
    mb_ready_node: Dict[int, Optional[str]] = {0: None, 1: None}

    # Prime: initial drafts for all N slots (never split)
    for idx in range(cfg.N):
        g = oracle_draft_token(idx, 1)
        toks[idx] = [oracle_next_token(idx, 0), g]
        wlen[idx] = 2

    # Prime Beat 0: GPU0 stage0(0, mb=0) -> GPU1 stage1(0, mb=0) || GPU0 stage0(1, mb=1)
    s0_0 = dag.add_op("st0", "prime_stage0(s0,mb0)", cfg.t_stage0)
    mb_ready_node[0] = s0_0
    s1_0 = dag.add_op("st1", "prime_stage1(s0,mb0)", cfg.t_stage1, extra_deps=[s0_0])
    s0_1 = dag.add_op("st0", "prime_stage0(s1,mb1)", cfg.t_stage0)
    mb_ready_node[1] = s0_1

    cur, nxt = 0, 1
    mb_cur, mb_nxt = 0, 1
    prev_draft_idx = -1
    prev_draft_tok = -1
    rounds_done = 0
    keep0_nodes_vs_draft: List[Tuple[str, str]] = []
    keep0_after_ev_edge = False

    for beat in range(cfg.beats):
        # Host syncs GPU1 st1 (stage1(cur) finishes)
        st1_head = dag.last_on_stream["st1"]
        assert st1_head is not None
        h_sync1 = dag.add_op("host", f"b{beat}:sync_st1", 0.01, extra_deps=[st1_head])

        # N >= 3 deferred harvest
        if cfg.N >= 3 and prev_draft_idx >= 0:
            toks[prev_draft_idx][1] = prev_draft_tok
            wlen[prev_draft_idx] = 2
            prev_draft_idx = -1

        # Fault check: keep_gpu0 before emit_mtp_slot -> uses stale kept_cur!
        if cfg.fault_keep0_before_emit:
            stale_kept = 1  # emit hasn't run yet!
            pos0[cur] += stale_kept

        # Emit tokens for `cur`
        base_pos = pos1[cur]
        t0 = oracle_next_token(cur, base_pos + 0)
        emitted[cur].append(t0)
        produced[cur] += 1
        kept_cur = 1
        hit_eos = (cfg.eos_slot_beat == (cur, beat)) or (produced[cur] >= cfg.max_new_per_slot)
        if hit_eos:
            active[cur] = False
        elif wlen[cur] == 2 and t0 == toks[cur][1]:
            # Check match against draft; note oracle_next_token(cur, base_pos+1) is the draft target
            pass
        # Faithful MTP check: toks[cur][0] was input at base_pos; model predicts token at base_pos+1 & base_pos+2
        # Let's make positions strictly consistent:
        #   Row 0 input at pos=base_pos -> predicts token(base_pos+1) == toks[cur][1] if draft hit!
        # Reset emitted[cur][-1] to oracle_next_token(cur, base_pos+1) so draft comparison is exact:
        emitted[cur][-1] = oracle_next_token(cur, base_pos + 1)
        t_pred0 = emitted[cur][-1]
        if hit_eos:
            active[cur] = False
            next_tok = t_pred0
        elif wlen[cur] == 2 and t_pred0 == toks[cur][1]:
            kept_cur = 2
            t_pred1 = oracle_next_token(cur, base_pos + 2)
            emitted[cur].append(t_pred1)
            produced[cur] += 1
            next_tok = t_pred1
            if produced[cur] >= cfg.max_new_per_slot:
                active[cur] = False
        else:
            next_tok = t_pred0

        # GPU1 keep1(cur, kept_cur)
        k1_node = dag.add_op("st1", f"b{beat}:keep1(s{cur},k={kept_cur})", cfg.t_keep1, extra_deps=[h_sync1])
        pos1[cur] += kept_cur

        cur_alive = active[cur]
        can_guess = cur_alive and (produced[cur] + 1 < cfg.max_new_per_slot)
        nxt2 = (nxt + 1) % cfg.N

        if cfg.N == 2:
            want_next_cur = (beat + 1 < cfg.beats) and cur_alive

            # Normal R2 contract: hoist keep0 BEFORE ev_dr (and after emit)
            k0_node: Optional[str] = None
            if not cfg.fault_keep0_after_ev_dr and not cfg.fault_keep0_before_emit:
                k0_node = dag.add_op("st0", f"b{beat}:keep0(s{cur},k={kept_cur})", cfg.t_keep0, extra_deps=[h_sync1])
                pos0[cur] += kept_cur
                if cfg.fault_duplicate_keep0:
                    pos0[cur] += kept_cur  # Bug: leftover keep0 after ev_dr!

            # Decide cooperative split_draft
            do_arm_gpu0 = False
            if b2_split_ready and want_next_cur:
                if can_guess or cfg.fault_arm_gpu0_ignoring_can_guess:
                    if beat not in cfg.launch_gpu0_fail_beats:
                        do_arm_gpu0 = True

            g0_wait_node: Optional[str] = None
            g0_lm_node: Optional[str] = None
            if do_arm_gpu0:
                lm_seq_rx0 += 1
                lm_seq_tx0 += 1
                g0_wait_node = dag.add_op("st0", f"b{beat}:g0_wait_flag0(seq={lm_seq_rx0})", 0.01)
                g0_lm_node = dag.add_op("st0", f"b{beat}:g0_lmhead_half(seq={lm_seq_tx0})", cfg.t_lm_half)
                if cfg.fault_g0_lm_before_stage0_nxt and mb_ready_node[mb_nxt] is not None:
                    # Synthetic broken stream order: g0_lmhead runs BEFORE stage0(nxt) produces mb_nxt!
                    dag.add_edge(g0_lm_node, mb_ready_node[mb_nxt])

            # Fault injection: stage1(nxt) before draft(cur) -> DEADLOCK!
            s1_nxt_node: Optional[str] = None
            if cfg.fault_stage1_before_draft:
                s1_nxt_node = dag.add_op(
                    "st1",
                    f"b{beat}:stage1(s{nxt},mb{mb_nxt})",
                    cfg.t_stage1,
                    extra_deps=[mb_ready_node[mb_nxt]] if mb_ready_node[mb_nxt] else (),
                )

            # GPU1 draft(cur)
            ev_dr_node: Optional[str] = None
            g_next = -1
            if want_next_cur and can_guess:
                if do_arm_gpu0 and (beat not in cfg.fused_argmax_fail_beats):
                    # Split draft succeeds!
                    lm_seq_tx1 += 1
                    lm_seq_rx1 += 1
                    split_beats += 1
                    d_blk40 = dag.add_op("st1", f"b{beat}:draft_blk40+push(s{cur},seq={lm_seq_tx1})", cfg.t_blk40)
                    assert g0_wait_node is not None and g0_lm_node is not None
                    dag.add_edge(d_blk40, g0_wait_node)
                    # GPU1 computes its own half concurrently with GPU0's half, then 1-CTA merges 16B peer partial!
                    d_lm1_half = dag.add_op("st1", f"b{beat}:draft_lm1_half(s{cur})", cfg.t_lm_half)
                    d_merge = dag.add_op("st1", f"b{beat}:draft_merge_peer(seq={lm_seq_rx1})", 0.01, extra_deps=[d_lm1_half, g0_lm_node])
                    ev_dr_node = d_merge
                    if k0_node is not None:
                        keep0_nodes_vs_draft.append((k0_node, d_blk40))
                else:
                    # Either not split, or fused_argmax failed -> fallback single-GPU draft!
                    if do_arm_gpu0:
                        if cfg.fault_missing_abort:
                            hang_reason = f"beat {beat}: GPU0 armed on lm_flag0 (seq={lm_seq_rx0}) but draft fell back without sym_lmhead_abort_gpu0_wait"
                            return SimOutcome(
                                deadlock=True,
                                hang_reason=hang_reason,
                                state_error="",
                                beats_done=rounds_done,
                                split_beats=split_beats,
                                abort_count=abort_count,
                                lm_seq_tx1=lm_seq_tx1,
                                lm_seq_rx0=lm_seq_rx0,
                                lm_seq_tx0=lm_seq_tx0,
                                lm_seq_rx1=lm_seq_rx1,
                                keep0_independent_of_ev_dr=False,
                                kept0_overlaps_draft=False,
                                total_ms=float("inf"),
                                slot_tokens=emitted,
                                oracle_match=False,
                            )
                        # Clean abort frees GPU0!
                        abort_count += 1
                        lm_seq_tx1 += 1
                        lm_seq_rx1 += 1
                        ab_tx = dag.add_op("st1", f"b{beat}:abort_tx(seq={lm_seq_tx1})", 0.01)
                        assert g0_wait_node is not None and g0_lm_node is not None
                        dag.add_edge(ab_tx, g0_wait_node)
                        dag.add_op("st1", f"b{beat}:abort_wait_ack(seq={lm_seq_rx1})", 0.01, extra_deps=[g0_lm_node])
                    d_full = dag.add_op("st1", f"b{beat}:draft_full(s{cur})", cfg.t_blk40 + cfg.t_lm_full)
                    ev_dr_node = d_full
                    if k0_node is not None:
                        keep0_nodes_vs_draft.append((k0_node, d_full))
                g_next = oracle_draft_token(cur, pos1[cur] + 1)
            elif do_arm_gpu0:
                # can_guess was false, yet GPU0 was wrongly armed!
                if cfg.fault_missing_abort or cfg.fault_arm_gpu0_ignoring_can_guess:
                    hang_reason = f"beat {beat}: can_guess_next=False yet GPU0 armed on lm_flag0 without abort"
                    return SimOutcome(
                        deadlock=True,
                        hang_reason=hang_reason,
                        state_error="",
                        beats_done=rounds_done,
                        split_beats=split_beats,
                        abort_count=abort_count,
                        lm_seq_tx1=lm_seq_tx1,
                        lm_seq_rx0=lm_seq_rx0,
                        lm_seq_tx0=lm_seq_tx0,
                        lm_seq_rx1=lm_seq_rx1,
                        keep0_independent_of_ev_dr=False,
                        kept0_overlaps_draft=False,
                        total_ms=float("inf"),
                        slot_tokens=emitted,
                        oracle_match=False,
                    )

            # Enqueue stage1(nxt) on st1 strictly AFTER draft(cur) (unless fault injected)
            if not cfg.fault_stage1_before_draft:
                s1_nxt_node = dag.add_op(
                    "st1",
                    f"b{beat}:stage1(s{nxt},mb{mb_nxt})",
                    cfg.t_stage1,
                    extra_deps=[mb_ready_node[mb_nxt]] if mb_ready_node[mb_nxt] else (),
                )

            # Host syncs ev_dr (NOT stage1(nxt)!)
            h_ev = dag.add_op("host", f"b{beat}:sync_ev_dr", 0.01, extra_deps=[ev_dr_node] if ev_dr_node else ())

            if cfg.fault_keep0_after_ev_dr:
                k0_node = dag.add_op("st0", f"b{beat}:keep0_late(s{cur})", cfg.t_keep0, extra_deps=[h_ev])
                keep0_after_ev_edge = True
                pos0[cur] += kept_cur

            rounds_done += 1
            if pos0[cur] != pos1[cur]:
                state_error = f"beat {beat}: pos divergence on slot {cur}: pos0={pos0[cur]} != pos1={pos1[cur]}"
                break

            if not want_next_cur:
                break

            toks[cur] = [next_tok, g_next if g_next >= 0 else 0]
            wlen[cur] = 2 if g_next >= 0 else 1

            s0_cur = dag.add_op("st0", f"b{beat}:stage0(s{cur},mb{mb_cur})", cfg.t_stage0, extra_deps=[h_ev])
            mb_ready_node[mb_cur] = s0_cur

            cur, nxt = nxt, nxt2
            mb_cur, mb_nxt = mb_nxt, mb_cur
        else:
            # N >= 3 Ring branch
            want_continue = (beat + 1 < cfg.beats) and cur_alive
            if cfg.fault_enable_split_on_n3 and want_continue and can_guess:
                # Forbidden: GPU0 launches stage0(nxt2) concurrently -> split_draft contends with stage0 on st0!
                # Specifically, st0 has stage0(nxt) -> keep0(cur) -> stage0(nxt2) while draft(cur) waits on st0
                # BEFORE stage1(nxt) completes, or worse: if stage0(nxt2) ran before lmhead0, GPU1 stalls
                # waiting for GPU0 to finish an entire 21-layer stage0(nxt2) (and if stage0(nxt2) waits on
                # prev_mb freed by stage1(nxt), DEADLOCK!).
                lm_seq_rx0 += 1
                lm_seq_tx0 += 1
                lm_seq_tx1 += 1
                lm_seq_rx1 += 1
                d_blk40 = dag.add_op("st1", f"b{beat}:n3_bad_draft_push", cfg.t_blk40)
                s1_nxt_node = dag.add_op(
                    "st1",
                    f"b{beat}:stage1(s{nxt},mb{mb_nxt})",
                    cfg.t_stage1,
                    extra_deps=[mb_ready_node[mb_nxt]] if mb_ready_node[mb_nxt] else (),
                )
                dag.add_op("st0", f"b{beat}:keep0(s{cur})", cfg.t_keep0, extra_deps=[h_sync1])
                pos0[cur] += kept_cur
                # stage0(nxt2) overwrites mb_cur AFTER stage1(cur) finished, then waits on mb_nxt consumption
                s0_nxt2 = dag.add_op("st0", f"b{beat}:stage0(s{nxt2},mb{mb_cur})", cfg.t_stage0, extra_deps=[s1_nxt_node])
                g0_lm = dag.add_op("st0", f"b{beat}:n3_bad_g0_lm", cfg.t_lm_half, extra_deps=[d_blk40])
                # draft_merge on st1 precedes stage1(nxt) -> cycle: s1_nxt -> s0_nxt2 -> g0_lm -> d_merge -> s1_nxt!
                d_merge = dag.add_op("st1", f"b{beat}:n3_bad_d_merge", cfg.t_lm_half, extra_deps=[g0_lm])
                dag.add_edge(d_merge, s1_nxt_node)
                break

            if want_continue and can_guess:
                dag.add_op("st1", f"b{beat}:draft_full_ring(s{cur})", cfg.t_blk40 + cfg.t_lm_full)
                prev_draft_idx = cur
                prev_draft_tok = oracle_draft_token(cur, pos1[cur] + 1)
                toks[cur][0] = next_tok
            else:
                toks[cur] = [next_tok, 0]
                wlen[cur] = 1

            dag.add_op(
                "st1",
                f"b{beat}:stage1(s{nxt},mb{mb_nxt})",
                cfg.t_stage1,
                extra_deps=[mb_ready_node[mb_nxt]] if mb_ready_node[mb_nxt] else (),
            )
            dag.add_op("st0", f"b{beat}:keep0(s{cur},k={kept_cur})", cfg.t_keep0, extra_deps=[h_sync1])
            pos0[cur] += kept_cur
            rounds_done += 1
            if not want_continue or not active[nxt2]:
                break
            s0_n2 = dag.add_op("st0", f"b{beat}:stage0(s{nxt2},mb{mb_cur})", cfg.t_stage0, extra_deps=[h_sync1])
            mb_ready_node[mb_cur] = s0_n2
            cur, nxt = nxt, nxt2
            mb_cur, mb_nxt = mb_nxt, mb_cur

    # Clean Drain for in-flight `nxt` (only if no error yet)
    if not state_error:
        st1_tail = dag.last_on_stream["st1"]
        assert st1_tail is not None
        h_drain = dag.add_op("host", "drain_sync_st1", 0.01, extra_deps=[st1_tail])
        base_pos = pos1[nxt]
        t_pred0 = oracle_next_token(nxt, base_pos + 1)
        emitted[nxt].append(t_pred0)
        produced[nxt] += 1
        kept_nxt = 1
        if produced[nxt] < cfg.max_new_per_slot and wlen[nxt] == 2 and t_pred0 == toks[nxt][1]:
            kept_nxt = 2
            emitted[nxt].append(oracle_next_token(nxt, base_pos + 2))
            produced[nxt] += 1
        dag.add_op("st1", f"drain_keep1(s{nxt},k={kept_nxt})", cfg.t_keep1, extra_deps=[h_drain])
        dag.add_op("st0", f"drain_keep0(s{nxt},k={kept_nxt})", cfg.t_keep0, extra_deps=[h_drain])
        pos1[nxt] += kept_nxt
        pos0[nxt] += kept_nxt
        if pos0[nxt] != pos1[nxt]:
            state_error = f"drain pos divergence on slot {nxt}: pos0={pos0[nxt]} != pos1={pos1[nxt]}"

    acyclic, total_ms, sched, cyc_msg = dag.check_acyclic_and_schedule()
    if not acyclic:
        return SimOutcome(
            deadlock=True,
            hang_reason=cyc_msg,
            state_error=state_error,
            beats_done=rounds_done,
            split_beats=split_beats,
            abort_count=abort_count,
            lm_seq_tx1=lm_seq_tx1,
            lm_seq_rx0=lm_seq_rx0,
            lm_seq_tx0=lm_seq_tx0,
            lm_seq_rx1=lm_seq_rx1,
            keep0_independent_of_ev_dr=False,
            kept0_overlaps_draft=False,
            total_ms=float("inf"),
            slot_tokens=emitted,
            oracle_match=False,
        )

    # Check whether keep0 started BEFORE draft ended (overlap proof when not late!)
    overlaps = True
    for k0_id, dr_id in keep0_nodes_vs_draft:
        if sched[k0_id][0] >= sched[dr_id][1]:
            overlaps = False
            break
    if not keep0_nodes_vs_draft:
        overlaps = not cfg.fault_keep0_after_ev_dr

    # Verify per-slot token stream exactness against single-step reference Oracle (shifted +1)
    oracle_ok = True
    for s in range(cfg.N):
        expected = [oracle_next_token(s, p + 1) for p in range(len(emitted[s]))]
        if emitted[s] != expected:
            oracle_ok = False
            break

    seq_ok = (lm_seq_tx1 == lm_seq_rx0) and (lm_seq_tx0 == lm_seq_rx1)
    if not seq_ok and not state_error:
        state_error = f"BAR2 seq mismatch: tx1={lm_seq_tx1} rx0={lm_seq_rx0} tx0={lm_seq_tx0} rx1={lm_seq_rx1}"

    return SimOutcome(
        deadlock=False,
        hang_reason="",
        state_error=state_error,
        beats_done=rounds_done,
        split_beats=split_beats,
        abort_count=abort_count,
        lm_seq_tx1=lm_seq_tx1,
        lm_seq_rx0=lm_seq_rx0,
        lm_seq_tx0=lm_seq_tx0,
        lm_seq_rx1=lm_seq_rx1,
        keep0_independent_of_ev_dr=not keep0_after_ev_edge,
        kept0_overlaps_draft=overlaps,
        total_ms=total_ms,
        slot_tokens=emitted,
        oracle_match=oracle_ok,
    )


# =============================================================================
# 4. Golden Reference Snippets (Style A & Style B) + Single-Point Mutations
# =============================================================================

GOLDEN_STYLE_A = r"""
#if defined(__MUSA_BUILD__)
bool musa_sym_pp_bgen_mtp_tiktok(strata::poly::Engine& e0, void* session,
                                 SymSlotLayout* slots, const std::vector<int>& active_b,
                                 bool (*is_eos_fn)(const void*, int32_t)) noexcept {
    const int N = int(active_b.size());
    strata::poly::Engine* e1 = e0.next_.get();
    cudaStream_t st0 = static_cast<cudaStream_t>(e0.st_);
    cudaStream_t st1 = static_cast<cudaStream_t>(e1->st_);
    cudaEvent_t ev_dr = nullptr;
    struct CleanupGuard { ~CleanupGuard() {} } cg{};
    auto* q4_1 = dynamic_cast<strata::poly::Qwen4*>(e1);
    const int dr = std::max(1, std::min(e1->draft_rows(), e1->n_vocab_));
    static const bool b2_split_env = [] {
        const char* v = std::getenv("HERD_MUSA_B2_SPLIT_DRAFT");
        return v && v[0] == '1';
    }();
    int b2_split_b = 0;
    if (N == 2 && b2_split_env && gm::sym_split_lmhead_enabled_by_env() && !gm::sym_ep2_is_ready()) {
        const auto* out_u4 = gm::imma_lookup_u4_dense(e1->output_.p);
        const int total_dr_blocks = (dr + 63) / 64;
        const int split_b = total_dr_blocks / 2;
        if (out_u4 && out_u4->is_u3 && split_b >= 1 && total_dr_blocks > split_b &&
            gm::sym_lmhead_split_ensure(*out_u4)) {
            b2_split_b = split_b;
        }
    }
    auto can_guess_next = [&](const SymSlotLayout& sl, int64_t pos) noexcept -> bool {
        return sl.active && !sl.stop;
    };
    auto launch_draft_slot = [&](int idx, int dst_off, int host_slot, cudaEvent_t ev_mark,
                                 int split_blocks = 0, bool* split_consumed = nullptr) -> bool {
        if (split_consumed) *split_consumed = false;
        const SymSlotLayout& sl = slots[S[size_t(idx)].b];
        cudaSetDevice(1);
        e1->hold(S[size_t(idx)].seq);
        if (!can_guess_next(sl, e1->pos_)) return false;
        e1->cover(e1->pos_ + 1);
        if (q4_1 && sym_pp_draft_step_fused_argmax(q4_1, sl.next, 0,
                                                   e1->d_picks_ + dst_off, e1->h_picks_ + dst_off,
                                                   dst_off, host_slot, split_blocks)) {
            if (split_consumed && split_blocks > 0) *split_consumed = true;
        } else {
            if (split_blocks > 0) gm::sym_lmhead_abort_gpu0_wait(st1);
            e1->draft_step(sl.next, 0);
        }
        if (ev_mark) (void)cudaEventRecord(ev_mark, st1);
        return true;
    };
    auto keep_gpu0 = [&](int idx, int kept) { cudaSetDevice(0); };
    auto keep_gpu1 = [&](int idx, int kept) { cudaSetDevice(1); };
    auto emit_mtp_slot = [&](int idx, int& out_kept) { out_kept = 1; };
    try {
        launch_draft_slot(0, 0, 0, nullptr);
        int cur = 0, nxt = 1, mb_cur = 0, mb_nxt = 1, max_beats = 4, rounds_done = 0;
        for (int beat = 0; beat < max_beats; ++beat) {
            cudaSetDevice(1);
            (void)cudaStreamSynchronize(st1);
            int kept_cur = 1;
            emit_mtp_slot(cur, kept_cur);
            keep_gpu1(cur, kept_cur);
            const SymSlotLayout& sl_cur = slots[S[size_t(cur)].b];
            const bool cur_alive = sl_cur.active;
            const int nxt2 = (nxt + 1) % N;
            if (N == 2) {
                const bool want_next_cur = (beat + 1 < max_beats) && cur_alive;
                keep_gpu0(cur, kept_cur);
                bool has_dr = false;
                if (want_next_cur) {
                    struct LmHeadWaitGuard {
                        bool armed = false;
                        void* st1_p = nullptr;
                        ~LmHeadWaitGuard() { if (armed) gm::sym_lmhead_abort_gpu0_wait(st1_p); }
                    } wait_guard{false, st1};
                    if (b2_split_b > 0 && can_guess_next(sl_cur, e1->pos_)) {
                        cudaSetDevice(0);
                        wait_guard.armed = gm::sym_lmhead_launch_gpu0(1, dr, e1->output_.scale, st0, b2_split_b);
                    }
                    bool split_used = false;
                    has_dr = launch_draft_slot(cur, 2, mb_cur, ev_dr, wait_guard.armed ? b2_split_b : 0, &split_used);
                    if (split_used) wait_guard.armed = false;
                }
                cudaSetDevice(1);
                e1->hold(S[size_t(nxt)].seq);
                const bool st1_nxt_ok = sym_pp_window_stage1(e1, S[size_t(nxt)].toks, S[size_t(nxt)].wlen, true, mb_nxt, 0, nullptr, 0);
                int32_t g_next = -1;
                if (has_dr) {
                    cudaSetDevice(1);
                    (void)cudaEventSynchronize(ev_dr);
                    g_next = e1->h_picks_[2].token;
                }
                ++rounds_done;
                if (!st1_nxt_ok) throw std::runtime_error("fail");
                if (!want_next_cur) break;
                cudaSetDevice(0);
                if (!sym_pp_window_stage0(&e0, S[size_t(cur)].toks, S[size_t(cur)].wlen, nullptr, mb_cur, mb_nxt, nullptr, 0)) break;
                cur = nxt; nxt = nxt2; std::swap(mb_cur, mb_nxt);
            } else {
                const bool want_continue = (beat + 1 < max_beats) && cur_alive;
                if (want_continue) { launch_draft_slot(cur, 2, mb_cur, nullptr); }
                sym_pp_window_stage1(e1, S[size_t(nxt)].toks, S[size_t(nxt)].wlen, true, mb_nxt, 0, nullptr, 0);
                keep_gpu0(cur, kept_cur);
                ++rounds_done;
                sym_pp_window_stage0(&e0, S[size_t(nxt2)].toks, S[size_t(nxt2)].wlen, nullptr, mb_cur, mb_nxt, nullptr, 0);
                cur = nxt; nxt = nxt2; std::swap(mb_cur, mb_nxt);
            }
        }
        int kept_nxt = 1;
        emit_mtp_slot(nxt, kept_nxt);
        return true;
    } catch (...) { return false; }
}
#endif
"""

GOLDEN_STYLE_B = r"""
#if defined(__MUSA_BUILD__)
static bool musa_b2_split_draft_enabled() noexcept {
    static const bool on = [] {
        const char* v = std::getenv("HERD_MUSA_B2_SPLIT_DRAFT");
        return v && v[0] == '1';
    }();
    return on;
}
bool musa_sym_pp_bgen_mtp_tiktok(strata::poly::Engine& e0, void* session,
                                 SymSlotLayout* slots, const std::vector<int>& active_b,
                                 bool (*is_eos_fn)(const void*, int32_t)) noexcept {
    const int N = int(active_b.size());
    strata::poly::Engine* e1 = e0.next_.get();
    cudaStream_t st0 = static_cast<cudaStream_t>(e0.st_);
    cudaStream_t st1 = static_cast<cudaStream_t>(e1->st_);
    cudaEvent_t ev_dr = nullptr;
    struct CleanupGuard { ~CleanupGuard() {} } cg{};
    auto* q4_1 = dynamic_cast<strata::poly::Qwen4*>(e1);
    const int dr = std::max(1, std::min(e1->draft_rows(), e1->n_vocab_));
    int b2_split_b = 0;
    if (N == 2 && musa_b2_split_draft_enabled() && gm::sym_split_lmhead_enabled_by_env() && !gm::sym_ep2_is_ready()) {
        const auto* out_u4 = gm::imma_lookup_u4_dense(e1->output_.p);
        const int total_dr_blocks = (dr + 63) / 64;
        const int split_b = total_dr_blocks / 2;
        if (out_u4 && out_u4->is_u3 && split_b >= 1 && total_dr_blocks > split_b &&
            gm::sym_lmhead_split_ensure(*out_u4)) {
            b2_split_b = split_b;
        }
    }
    auto can_guess_next = [&](const SymSlotLayout& sl, int64_t pos) noexcept -> bool { return sl.active; };
    auto launch_draft_slot = [&](int idx, int dst_off, int host_slot, cudaEvent_t ev_mark,
                                 int split_blocks = 0) -> bool {
        const SymSlotLayout& sl = slots[S[size_t(idx)].b];
        cudaSetDevice(1);
        e1->hold(S[size_t(idx)].seq);
        if (!can_guess_next(sl, e1->pos_)) return false;
        e1->cover(e1->pos_ + 1);
        bool armed = false;
        if (split_blocks > 0) {
            cudaSetDevice(0);
            armed = gm::sym_lmhead_launch_gpu0(1, dr, e1->output_.scale, st0, split_blocks);
            cudaSetDevice(1);
        }
        struct LmHeadWaitGuard {
            bool& armed;
            void* s1;
            ~LmHeadWaitGuard() { if (armed) gm::sym_lmhead_abort_gpu0_wait(s1); }
        } guard{armed, st1};
        if (q4_1 && sym_pp_draft_step_fused_argmax(q4_1, sl.next, 0,
                                                   e1->d_picks_ + dst_off, e1->h_picks_ + dst_off,
                                                   dst_off, host_slot, armed ? split_blocks : 0)) {
            armed = false;
        } else {
            if (armed) { gm::sym_lmhead_abort_gpu0_wait(st1); armed = false; }
            e1->draft_step(sl.next, 0);
        }
        if (ev_mark) (void)cudaEventRecord(ev_mark, st1);
        return true;
    };
    auto keep_gpu0 = [&](int idx, int kept) {};
    auto keep_gpu1 = [&](int idx, int kept) {};
    auto emit_mtp_slot = [&](int idx, int& out_kept) { out_kept = 1; };
    try {
        launch_draft_slot(0, 0, 0, nullptr, 0);
        int cur = 0, nxt = 1, mb_cur = 0, mb_nxt = 1, max_beats = 4, rounds_done = 0;
        for (int beat = 0; beat < max_beats; ++beat) {
            cudaSetDevice(1); (void)cudaStreamSynchronize(st1);
            int kept_cur = 1;
            emit_mtp_slot(cur, kept_cur);
            keep_gpu1(cur, kept_cur);
            const SymSlotLayout& sl_cur = slots[S[size_t(cur)].b];
            const bool cur_alive = sl_cur.active;
            const int nxt2 = (nxt + 1) % N;
            if (N == 2) {
                const bool want_next_cur = (beat + 1 < max_beats) && cur_alive;
                keep_gpu0(cur, kept_cur);
                const bool has_dr = want_next_cur ? launch_draft_slot(cur, 2, mb_cur, ev_dr, b2_split_b) : false;
                const bool st1_nxt_ok = sym_pp_window_stage1(e1, S[size_t(nxt)].toks, S[size_t(nxt)].wlen, true, mb_nxt, 0, nullptr, 0);
                int32_t g_next = -1;
                if (has_dr) { (void)cudaEventSynchronize(ev_dr); g_next = e1->h_picks_[2].token; }
                ++rounds_done;
                if (!st1_nxt_ok) throw std::runtime_error("fail");
                if (!want_next_cur) break;
                sym_pp_window_stage0(&e0, S[size_t(cur)].toks, S[size_t(cur)].wlen, nullptr, mb_cur, mb_nxt, nullptr, 0);
                cur = nxt; nxt = nxt2; std::swap(mb_cur, mb_nxt);
            } else {
                const bool want_continue = (beat + 1 < max_beats) && cur_alive;
                if (want_continue) launch_draft_slot(cur, 2, mb_cur, nullptr, 0);
                sym_pp_window_stage1(e1, S[size_t(nxt)].toks, S[size_t(nxt)].wlen, true, mb_nxt, 0, nullptr, 0);
                keep_gpu0(cur, kept_cur);
                ++rounds_done;
                sym_pp_window_stage0(&e0, S[size_t(nxt2)].toks, S[size_t(nxt2)].wlen, nullptr, mb_cur, mb_nxt, nullptr, 0);
                cur = nxt; nxt = nxt2; std::swap(mb_cur, mb_nxt);
            }
        }
        int kept_nxt = 1;
        emit_mtp_slot(nxt, kept_nxt);
        return true;
    } catch (...) { return false; }
}
#endif
"""


# =============================================================================
# 5. Unit Tests: CCT Matrix, Adversarial Counterexamples, Meta-QA & Live Audit
# =============================================================================

class TestWaveM4CB2SplitDraft(unittest.TestCase):
    # -------------------------------------------------------------------------
    # A. Compact Table-Driven 2^N CCT Matrix over Algorithm G Coordinates
    # -------------------------------------------------------------------------
    def test_cct_dual_gpu_dag_and_exactness_matrix(self) -> None:
        # (case_id, req_subset, cfg, exp_split_beats_min, exp_split_beats_max, exp_aborts, exp_overlap)
        cct_rows = [
            # 1. Core N=2 default ON, GPU0 faster (real S80 split=21 profile: keep0 truly overlaps draft!)
            ("C01_N2_default_gpu0_faster", "{R1,R2,R3,R4}",
             SimConfig(N=2, beats=16, t_stage0=13.5, t_stage1=14.5), 15, 15, 0, True),
            # 2. Core N=2 default ON, GPU1 faster (split=24 skew witness: still acyclic, exact, keep0 hoisted)
            ("C02_N2_default_gpu1_faster", "{R1,R2,R3,R4}",
             SimConfig(N=2, beats=16, t_stage0=16.5, t_stage1=11.0), 15, 15, 0, False),
            # 3. Env toggle HERD_MUSA_B2_SPLIT_DRAFT unset (None) -> default OFF, keeps keep0 hoist!
            ("C03_N2_env_b2_split_default_off", "{R1,R2,R4}",
             SimConfig(N=2, beats=8, env_b2_split_draft=None), 0, 0, 0, True),
            # 4. Env toggle HERD_MUSA_B2_SPLIT_DRAFT="" (empty) -> default OFF, keeps keep0 hoist!
            ("C04_N2_env_empty_default_off", "{R1,R2,R4}",
             SimConfig(N=2, beats=6, env_b2_split_draft=""), 0, 0, 0, True),
            # 4b. Env toggle HERD_MUSA_B2_SPLIT_DRAFT="0" -> OFF
            ("C04b_N2_env_zero_off", "{R1,R2,R4}",
             SimConfig(N=2, beats=6, env_b2_split_draft="0"), 0, 0, 0, True),
            # 5. Global sym_split_lmhead disabled -> split off, keep0 hoist stays
            ("C05_N2_global_split_off", "{R1,R2,R4}",
             SimConfig(N=2, beats=6, env_split_lmhead=False), 0, 0, 0, True),
            # 6. ep2_ready == True -> split disabled
            ("C06_N2_ep2_exclusion", "{R1,R2,R4}",
             SimConfig(N=2, beats=6, ep2_ready=True), 0, 0, 0, True),
            # 7. output_ not U3 -> split disabled
            ("C07_N2_non_u3_output", "{R1,R2,R4}",
             SimConfig(N=2, beats=6, output_is_u3=False), 0, 0, 0, True),
            # 8. Degenerate dr == 64 -> total_dr_blocks=1, split_b=0 -> split disabled (boundary!)
            ("C08_N2_dr64_boundary", "{R1,R2,R4}",
             SimConfig(N=2, beats=6, dr=64), 0, 0, 0, True),
            # 9. Minimum valid split dr == 65 -> total_dr_blocks=2, split_b=1 -> split enabled!
            ("C09_N2_dr65_min_split", "{R1,R2,R3,R4}",
             SimConfig(N=2, beats=6, dr=65), 5, 5, 0, True),
            # 10. sym_lmhead_split_ensure fails -> split disabled
            ("C10_N2_split_ensure_fail", "{R1,R2,R4}",
             SimConfig(N=2, beats=6, split_ensure_ok=False), 0, 0, 0, True),
            # 11. Mid-run fused_argmax fallback on beats 1 & 4 -> clean abort, 0 deadlock, seq synced!
            ("C11_N2_fused_fallback_abort", "{R1,R2,R3,R4}",
             SimConfig(N=2, beats=8, fused_argmax_fail_beats=(1, 4)), 5, 5, 2, True),
            # 12. Mid-run sym_lmhead_launch_gpu0 returns false on beat 2 -> split=0, 0 aborts!
            ("C12_N2_launch_g0_fail", "{R1,R2,R3,R4}",
             SimConfig(N=2, beats=8, launch_gpu0_fail_beats=(2,)), 6, 6, 0, True),
            # 13. Early EOS on slot 0 at beat 2 -> clean break & drain, no hang on lm_flag0!
            ("C13_N2_early_eos_drain", "{R2,R3,R4}",
             SimConfig(N=2, beats=10, eos_slot_beat=(0, 2)), 2, 2, 0, True),
            # 14. Near max_new boundary (can_guess_next flips false before active flips false)
            ("C14_N2_near_max_new_no_guess", "{R2,R3,R4}",
             SimConfig(N=2, beats=10, max_new_per_slot=4), 1, 5, 0, True),
            # 15. N=3 Ring -> MUST exclude split_draft completely (0 split, 0 deadlock, Oracle exact)
            ("C15_N3_ring_no_split", "{R1,R4}",
             SimConfig(N=3, beats=9), 0, 0, 0, True),
            # 16. N=4 Ring -> MUST exclude split_draft completely (0 split, 0 deadlock, Oracle exact)
            ("C16_N4_ring_no_split", "{R1,R4}",
             SimConfig(N=4, beats=12), 0, 0, 0, True),
        ]

        for cid, subset, cfg, smin, smax, exp_aborts, exp_ov in cct_rows:
            with self.subTest(case=cid, subset=subset):
                out = simulate_tiktok_mtp(cfg)
                self.assertFalse(out.deadlock, f"{cid}: unexpected deadlock: {out.hang_reason}")
                self.assertEqual(out.state_error, "", f"{cid}: state error: {out.state_error}")
                self.assertTrue(out.oracle_match, f"{cid}: token stream diverged from reference oracle!")
                self.assertGreaterEqual(out.split_beats, smin, f"{cid}: split_beats too low")
                self.assertLessEqual(out.split_beats, smax, f"{cid}: split_beats too high")
                self.assertEqual(out.abort_count, exp_aborts, f"{cid}: abort_count mismatch")
                self.assertEqual(out.lm_seq_tx1, out.lm_seq_rx0, f"{cid}: lm_seq tx1/rx0 desync")
                self.assertEqual(out.lm_seq_tx0, out.lm_seq_rx1, f"{cid}: lm_seq tx0/rx1 desync")
                self.assertTrue(out.keep0_independent_of_ev_dr, f"{cid}: keep0 must not wait on ev_dr")
                if exp_ov:
                    self.assertTrue(out.kept0_overlaps_draft, f"{cid}: keep0 must overlap draft when GPU0 idle")

        # Verify opt-in split_draft reduces simulated makespan when enabled vs default OFF
        ms_split = simulate_tiktok_mtp(SimConfig(N=2, beats=12, env_b2_split_draft="1")).total_ms
        ms_nosplit = simulate_tiktok_mtp(SimConfig(N=2, beats=12, env_b2_split_draft=None)).total_ms
        self.assertLess(ms_split, ms_nosplit, "Cooperative split_draft must strictly reduce N=2 makespan on split=21")

    # -------------------------------------------------------------------------
    # B. Falsifying Adversarial Counterexamples (Simulator Must Catch All 7!)
    # -------------------------------------------------------------------------
    def test_adversarial_counterexamples(self) -> None:
        # CE1a: stage1(nxt) before draft(cur) + g0_lmhead before stage0(nxt) -> cross-GPU cycle deadlock!
        ce1a = simulate_tiktok_mtp(
            SimConfig(N=2, beats=6, fault_stage1_before_draft=True, fault_g0_lm_before_stage0_nxt=True)
        )
        self.assertTrue(ce1a.deadlock, "CE1a: cross-GPU stage1/draft inversion MUST trigger DAG cycle detection")

        # CE1b: stage1(nxt) queued BEFORE draft(cur) on st1 -> ev_dr blocks on entire 14.5 ms stage1(nxt),
        # destroying dual-GPU Tik-Tok overlap (makespan blows up > 1.5x)!
        ms_good = simulate_tiktok_mtp(SimConfig(N=2, beats=8)).total_ms
        ce1b = simulate_tiktok_mtp(SimConfig(N=2, beats=8, fault_stage1_before_draft=True))
        self.assertGreater(
            ce1b.total_ms, ms_good * 1.5,
            f"CE1b: stage1 before draft must serialize dual-GPU pipeline (bad={ce1b.total_ms:.1f} vs good={ms_good:.1f})",
        )

        # CE2: fused_argmax falls back without calling sym_lmhead_abort_gpu0_wait -> GPU0 hangs on lm_flag0!
        ce2 = simulate_tiktok_mtp(
            SimConfig(N=2, beats=6, fused_argmax_fail_beats=(2,), fault_missing_abort=True)
        )
        self.assertTrue(ce2.deadlock, "CE2: missing abort on fallback MUST trigger GPU0 hang")
        self.assertIn("sym_lmhead_abort_gpu0_wait", ce2.hang_reason)

        # CE3: keep_gpu0 hoisted BEFORE emit_mtp_slot -> uses stale kept_cur, pos0 diverges from pos1!
        ce3 = simulate_tiktok_mtp(SimConfig(N=2, beats=6, fault_keep0_before_emit=True))
        self.assertNotEqual(ce3.state_error, "", "CE3: keep0 before emit MUST fail pos0==pos1 invariant")

        # CE4: leftover duplicate keep_gpu0 after ev_dr -> pos0 double-incremented!
        ce4 = simulate_tiktok_mtp(SimConfig(N=2, beats=6, fault_duplicate_keep0=True))
        self.assertNotEqual(ce4.state_error, "", "CE4: duplicate keep0 MUST fail pos0==pos1 invariant")

        # CE5: enabling split_draft on N >= 3 -> deadlocks with concurrent stage0(nxt2)!
        ce5 = simulate_tiktok_mtp(SimConfig(N=3, beats=6, fault_enable_split_on_n3=True))
        self.assertTrue(ce5.deadlock, "CE5: split_draft on N>=3 MUST trigger deadlock detection")

        # CE6: arming GPU0 when can_guess_next is False without abort -> GPU0 hangs!
        ce6 = simulate_tiktok_mtp(
            SimConfig(N=2, beats=8, max_new_per_slot=3, fault_arm_gpu0_ignoring_can_guess=True)
        )
        self.assertTrue(ce6.deadlock, "CE6: arming GPU0 when can_guess_next=False MUST trigger hang")

    # -------------------------------------------------------------------------
    # C. Meta-QA Self-Check: 2 Golden Styles (0 FP) + 12 Single-Point Mutations
    # -------------------------------------------------------------------------
    def test_meta_qa_golden_styles_and_mutations(self) -> None:
        # Both valid architectural styles MUST pass 100% cleanly (0 false positives)
        for style_name, code in (("StyleA_LoopGuard", GOLDEN_STYLE_A), ("StyleB_LambdaGuard", GOLDEN_STYLE_B)):
            rep = audit_seams_source(code)
            self.assertTrue(rep.ok, f"{style_name} failed unexpectedly: {rep.results}")

        # 12 single-point mutations against GOLDEN_STYLE_A / B: every single one MUST be killed!
        mutations: List[Tuple[str, str, str, str, str]] = [
            # (id, base, old, new, expected_failed_rule)
            ("M01_drop_env_toggle", GOLDEN_STYLE_A,
             '"HERD_MUSA_B2_SPLIT_DRAFT"', '"HERD_OTHER_FLAG"', "R1_GATES"),
            ("M02_bad_env_truthiness", GOLDEN_STYLE_A,
             "return v && v[0] == '1';", "return !(v && v[0] == '0');", "R1_GATES"),
            ("M03_drop_ep2_gate", GOLDEN_STYLE_A,
             "&& !gm::sym_ep2_is_ready()", "", "R1_GATES"),
            ("M04_drop_u3_gate", GOLDEN_STYLE_A,
             "out_u4 && out_u4->is_u3 && ", "out_u4 && ", "R1_GATES"),
            ("M05_drop_dr64_guard", GOLDEN_STYLE_A,
             "split_b >= 1 && total_dr_blocks > split_b &&", "", "R1_GATES"),
            ("M06_keep0_left_after_ev_dr", GOLDEN_STYLE_A,
             "keep_gpu0(cur, kept_cur);\n                bool has_dr = false;",
             "bool has_dr = false;", "R2_KEEP0_HOIST"),
            ("M07_duplicate_keep0_after_ev_dr", GOLDEN_STYLE_A,
             "++rounds_done;", "keep_gpu0(cur, kept_cur);\n                ++rounds_done;", "R2_KEEP0_HOIST"),
            ("M08_keep0_before_emit", GOLDEN_STYLE_A,
             "emit_mtp_slot(cur, kept_cur);\n            keep_gpu1(cur, kept_cur);",
             "keep_gpu0(cur, kept_cur);\n            emit_mtp_slot(cur, kept_cur);\n            keep_gpu1(cur, kept_cur);",
             "R2_KEEP0_HOIST"),
            ("M09_drop_abort_gpu0_wait", GOLDEN_STYLE_A,
             "gm::sym_lmhead_abort_gpu0_wait", "/* dropped */ (void)", "R3_SPLIT_DRAFT_GUARD"),
            ("M10_launch_gpu0_before_keep0", GOLDEN_STYLE_B,
             "keep_gpu0(cur, kept_cur);\n                const bool has_dr = want_next_cur ? launch_draft_slot(cur, 2, mb_cur, ev_dr, b2_split_b) : false;",
             "const bool has_dr = want_next_cur ? launch_draft_slot(cur, 2, mb_cur, ev_dr, b2_split_b) : false;\n                keep_gpu0(cur, kept_cur);",
             "R3_SPLIT_DRAFT_GUARD"),
            ("M11_stage1_before_draft", GOLDEN_STYLE_B,
             "const bool has_dr = want_next_cur ? launch_draft_slot(cur, 2, mb_cur, ev_dr, b2_split_b) : false;\n                const bool st1_nxt_ok = sym_pp_window_stage1(e1, S[size_t(nxt)].toks, S[size_t(nxt)].wlen, true, mb_nxt, 0, nullptr, 0);",
             "const bool st1_nxt_ok = sym_pp_window_stage1(e1, S[size_t(nxt)].toks, S[size_t(nxt)].wlen, true, mb_nxt, 0, nullptr, 0);\n                const bool has_dr = want_next_cur ? launch_draft_slot(cur, 2, mb_cur, ev_dr, b2_split_b) : false;",
             "R4_DAG_AND_N3_EXCL"),
            ("M12_enable_split_in_n3", GOLDEN_STYLE_B,
             "if (want_continue) launch_draft_slot(cur, 2, mb_cur, nullptr, 0);",
             "if (want_continue) launch_draft_slot(cur, 2, mb_cur, nullptr, b2_split_b);",
             "R4_DAG_AND_N3_EXCL"),
            ("M13_arm_gpu0_before_can_guess", GOLDEN_STYLE_B,
             "if (!can_guess_next(sl, e1->pos_)) return false;\n        e1->cover(e1->pos_ + 1);\n        bool armed = false;\n        if (split_blocks > 0) {\n            cudaSetDevice(0);\n            armed = gm::sym_lmhead_launch_gpu0(1, dr, e1->output_.scale, st0, split_blocks);\n            cudaSetDevice(1);\n        }",
             "bool armed = false;\n        if (split_blocks > 0) {\n            cudaSetDevice(0);\n            armed = gm::sym_lmhead_launch_gpu0(1, dr, e1->output_.scale, st0, split_blocks);\n            cudaSetDevice(1);\n        }\n        if (!can_guess_next(sl, e1->pos_)) return false;\n        e1->cover(e1->pos_ + 1);",
             "R3_SPLIT_DRAFT_GUARD"),
            ("M14_silent_fallback_disarm_trap", GOLDEN_STYLE_A,
             "int split_blocks = 0, bool* split_consumed = nullptr) -> bool {\n        if (split_consumed) *split_consumed = false;\n        const SymSlotLayout& sl = slots[S[size_t(idx)].b];\n        cudaSetDevice(1);\n        e1->hold(S[size_t(idx)].seq);\n        if (!can_guess_next(sl, e1->pos_)) return false;\n        e1->cover(e1->pos_ + 1);\n        if (q4_1 && sym_pp_draft_step_fused_argmax(q4_1, sl.next, 0,\n                                                   e1->d_picks_ + dst_off, e1->h_picks_ + dst_off,\n                                                   dst_off, host_slot, split_blocks)) {\n            if (split_consumed && split_blocks > 0) *split_consumed = true;\n        } else {\n            if (split_blocks > 0) gm::sym_lmhead_abort_gpu0_wait(st1);\n            e1->draft_step(sl.next, 0);\n        }",
             "int split_blocks = 0) -> bool {\n        const SymSlotLayout& sl = slots[S[size_t(idx)].b];\n        cudaSetDevice(1);\n        e1->hold(S[size_t(idx)].seq);\n        if (!can_guess_next(sl, e1->pos_)) return false;\n        e1->cover(e1->pos_ + 1);\n        if (!(q4_1 && sym_pp_draft_step_fused_argmax(q4_1, sl.next, 0,\n                                                     e1->d_picks_ + dst_off, e1->h_picks_ + dst_off,\n                                                     dst_off, host_slot, split_blocks))) {\n            e1->draft_step(sl.next, 0);\n        }",
             "R3_SPLIT_DRAFT_GUARD"),
        ]

        for mid, base, old, new, exp_rule in mutations:
            with self.subTest(mutation=mid):
                self.assertIn(old, base, f"{mid}: mutation anchor missing in base template")
                mutated = base.replace(old, new) if mid == "M09_drop_abort_gpu0_wait" else base.replace(old, new, 1)
                rep = audit_seams_source(mutated)
                self.assertFalse(rep.ok, f"{mid}: mutation escaped audit!")
                self.assertIn(exp_rule, rep.failed_rules(), f"{mid}: expected {exp_rule} to fail, got {rep.results}")

    # -------------------------------------------------------------------------
    # D. Live Repository Source Contract Audit (features/grouped-moe/src/seams.cpp)
    # -------------------------------------------------------------------------
    def test_live_repo_contract_audit(self) -> None:
        raw = SEAMS_CPP.read_text(encoding="utf-8")
        rep = audit_seams_source(raw)
        lines = [f"  [{'PASS' if ok else 'FAIL'}] {k}: {msg}" for k, (ok, msg) in rep.results.items()]
        self.assertTrue(rep.ok, "Wave M4-C live repo contract FAILED:\n" + "\n".join(lines))


def main() -> int:
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(TestWaveM4CB2SplitDraft)
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    return 0 if result.wasSuccessful() else 1


if __name__ == "__main__":
    sys.exit(main())
