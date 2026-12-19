#!/usr/bin/env python3
"""
Wave M5-A1 Adversarial QA & Algorithm-G Constrained Combinatorial Test Suite
============================================================================
Target: B=2 --batch-mtp Zero-Bubble Four-Piece Suite on 2x MTT S80 (mp_21)

Ordered Requirement Vector (N = 11 source/contract rules + R5 CCT/CE/Meta-QA):
  R1.1  HOST_AT_4SLOT_STRUCT         SymPpRuntime expands h_at / ev_h2d_done / h2d_armed to 4 slots
                                     (while keeping pp_inbox1 / ev_ready / ev_dma_done / h_r0 at 2 slots).
  R1.2  HOST_AT_MASK_AND_LIFECYCLE   sym_pp_host_at / wait_h2d_done / mark_h2d_done mask by 4 slots
                                     (slot & 3 or % 4, NEVER slot & 1); sym_pp_init_runtime creates all 4
                                     ev_h2d_done[d][0..3]; sym_cleanup_all frees all 4 h_at[d][0..3],
                                     nulls ev_h2d_done[d][0..3], and in the MUSA arm NEVER destroys
                                     ev_h2d_done/ev_ready/ev_dma_done slot events via cudaEventDestroy
                                     (Mystery 2; HIP-guarded destroys excluded; X42 persistent
                                     ev_drw2b_*_dev staging events destroyed once at teardown excluded).
  R1.3  DRAFT_ROWS_AT_SLOT_ISOLATION musa_q4_draft_rows uses disjoint slots {2, 3} (e.g., 2 + hr_slot)
                                     consistently across host_at, wait_h2d_done, and mark_h2d_done.
  R2.1  DRAFT_STEP_PER_SLOT_EV_HR    sym_pp_draft_step_fused_argmax isolates host_slot in {0, 1} with
                                     dedicated per-slot events AND physically disjoint h_r_ slots {2, 3}
                                     (requiring hr_cap >= 4) so mb_cur==0 NEVER stalls on global e->ev_hr_
                                     AND NEVER clobbers h_r_[0..1] in-flight from ungraphed draft_input_q4
                                     nor h_r_[4..11] owned by graphed musa_q4_draft_rows!
  R2.2  DRAFT_STEP_FALLBACK_GUARD    Fallback path (host_slot < 0 || host_slot >= hr_cap || hr_cap < 4)
                                     still synchronizes & records e->ev_hr_ with cudaEventDisableTiming
                                     and zero per-call create/destroy leak.
  R3.1  WAIT_COPY_KERNEL_SAFETY      sym_wait_flag_and_copy_r_kernel inside #if defined(__MUSA_BUILD__),
                                     __launch_bounds__(256), 0 atomics, 0 local stack arrays (0-LMEM),
                                     0 static __shared__, tid==0 clock64() backoff + bounded timeout +
                                     __threadfence_system() + local_seq_rx update.
  R3.2  WAIT_COPY_SYNC_AND_VEC4      Convergent top-level __syncthreads() strictly AFTER tid==0 wait and
                                     BEFORE full-256T strided 16B (float4/uint4) copy loop over bytes/16.
  R3.3  RECV_R_ASYNC_FUSED_DISPATCH  sym_pp_recv_r_async launches 1x sym_wait_flag_and_copy_r_kernel<<<1,256>>>
                                     when (bytes & 15u) == 0u (ZERO extra cudaMemcpyAsync on fast path)
                                     and keeps unaligned fallback (sym_wait_flag_backoff_kernel + cudaMemcpyAsync).
  R4.1  EMIT_SPLIT_PURE_AND_IO       musa_sym_pp_bgen_mtp_tiktok splits pure in-memory token/kept/state update
                                     (ZERO printf/fflush on deferred path) from stdout printf+fflush helper
                                     (idempotent via clear / count=0 / flushed=true).
  R4.2  N2_DEFER_FLUSH_AFTER_ENQUEUE In N == 2 steady loop, keep_gpu1 + keep_gpu0 + launch_draft_slot +
                                     sym_pp_window_stage1 ALL enqueue BEFORE stdout flush/fflush.
  R4.3  EMIT_ZERO_LOSS_ALL_EXITS     Every exit path (normal beat, !st1_nxt_ok throw, !want_next_cur break,
                                     Prime Beat 0 fallback, Clean Drain, N>=3) flushes all pending BT/BDONE
                                     lines in exact reference order with zero drop and zero duplication.

Standalone stdlib-only runner (pytest-compatible):
  PYTHONDONTWRITEBYTECODE=1 python3 features/grouped-moe/tests/musa_wave_m5a1_b2_zero_bubbles_test.py
"""
from __future__ import annotations

import dataclasses
import pathlib
import re
import unittest
from typing import Dict, List, Optional, Sequence, Tuple

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
SYM_PP_HIP = REPO_ROOT / "features" / "grouped-moe" / "src" / "musa_sym_pp.hip"
SEAMS_CPP = REPO_ROOT / "features" / "grouped-moe" / "src" / "seams.cpp"


# ============================================================================
# Part 1: Comment-Safe C++/HIP Lexer & Structural Helpers (Zero-FP Design)
# ============================================================================

def strip_comments(src: str) -> str:
    """Strip C/C++ comments while preserving newlines and string literals."""
    out: List[str] = []
    i = 0
    n = len(src)
    while i < n:
        c = src[i]
        if c == '"' or c == "'":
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


def find_matching_delim(src: str, open_idx: int, open_ch: str = "{", close_ch: str = "}") -> int:
    """Return index of matching closing delimiter, respecting string literals."""
    depth = 0
    i = open_idx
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
                    i += 1
                    break
                i += 1
            continue
        if ch == open_ch:
            depth += 1
        elif ch == close_ch:
            depth -= 1
            if depth == 0:
                return i
        i += 1
    return -1


def extract_struct_body(clean: str, name: str) -> Optional[Tuple[str, int, int]]:
    m = re.search(rf"\bstruct\s+{re.escape(name)}\s*\{{", clean)
    if not m:
        return None
    end = find_matching_delim(clean, m.end() - 1)
    if end < 0:
        return None
    return clean[m.end() : end], m.start(), end + 1


def extract_function_def(clean: str, name: str) -> Optional[Tuple[str, str, int, int]]:
    """Return (header, body, start_pos, end_pos) for function/kernel definition `name`."""
    pat = re.compile(rf"\b{re.escape(name)}\s*\(")
    for m in pat.finditer(clean):
        p_open = m.end() - 1
        p_close = find_matching_delim(clean, p_open, "(", ")")
        if p_close < 0:
            continue
        tail = clean[p_close + 1 : min(len(clean), p_close + 140)]
        b_m = re.match(r"\s*(?:const\s*)?(?:noexcept(?:\s*\([^)]*\))?\s*)?\{", tail)
        if not b_m:
            continue
        b_open = p_close + 1 + b_m.end() - 1
        b_close = find_matching_delim(clean, b_open, "{", "}")
        if b_close < 0:
            continue
        hdr_start = max(0, clean.rfind("\n", 0, max(0, m.start() - 180)))
        header = clean[hdr_start : b_open]
        body = clean[b_open + 1 : b_close]
        return header, body, m.start(), b_close + 1
    return None


def extract_if_block(src: str, cond_regex: str, start: int = 0) -> Optional[Tuple[str, int, int]]:
    """Extract brace block following `if (<cond_regex>) { ... }`."""
    for m in re.finditer(r"\bif(?:\s+constexpr)?\s*\(", src[start:]):
        p_open = start + m.end() - 1
        p_close = find_matching_delim(src, p_open, "(", ")")
        if p_close < 0:
            continue
        cond = src[p_open + 1 : p_close]
        if not re.search(cond_regex, cond):
            continue
        q = p_close + 1
        while q < len(src) and src[q].isspace():
            q += 1
        if q < len(src) and src[q] == "{":
            b_close = find_matching_delim(src, q, "{", "}")
            if b_close > q:
                return src[q + 1 : b_close], start + m.start(), b_close + 1
    return None


def find_for_loops(code: str) -> List[Tuple[int, str, str]]:
    """Parse all `for (<header>) {<body>}` or single-stmt `for (<header>) <stmt>;` respecting nested parens."""
    loops: List[Tuple[int, str, str]] = []
    for m in re.finditer(r"\bfor\s*\(", code):
        p_open = m.end() - 1
        p_close = find_matching_delim(code, p_open, "(", ")")
        if p_close < 0:
            continue
        hdr = code[p_open + 1 : p_close]
        q = p_close + 1
        while q < len(code) and code[q].isspace():
            q += 1
        if q < len(code) and code[q] == "{":
            b_close = find_matching_delim(code, q, "{", "}")
            if b_close > q:
                loops.append((m.start(), hdr, code[q + 1 : b_close]))
        else:
            semi = code.find(";", q)
            if semi > q:
                loops.append((m.start(), hdr, code[q : semi + 1]))
    return loops


def extract_calls(code: str, fn_name: str) -> List[Tuple[int, List[str]]]:
    """Return list of (pos, arg_strings) for calls to `fn_name(...)`."""
    out: List[Tuple[int, List[str]]] = []
    for m in re.finditer(rf"(?<![A-Za-z0-9_]){re.escape(fn_name)}\s*\(", code):
        p_open = m.end() - 1
        p_close = find_matching_delim(code, p_open, "(", ")")
        if p_close < 0:
            continue
        inner = code[p_open + 1 : p_close]
        args: List[str] = []
        cur: List[str] = []
        depth = 0
        for ch in inner:
            if ch in "([{":
                depth += 1
            elif ch in ")]}":
                depth -= 1
            elif ch == "," and depth == 0:
                args.append("".join(cur).strip())
                cur = []
                continue
            cur.append(ch)
        if "".join(cur).strip():
            args.append("".join(cur).strip())
        out.append((m.start(), args))
    return out


def is_under_musa_guard(src: str, pos: int) -> bool:
    """Nesting-aware #if / #ifdef / #else / #endif check for __MUSA_BUILD__."""
    stack: List[bool] = []
    for m in re.finditer(r"^\s*#\s*(if|ifdef|ifndef|elif|else|endif)\b([^\n]*)", src[:pos], re.M):
        d = m.group(1)
        expr = m.group(2)
        if d in ("if", "ifdef", "ifndef"):
            is_musa = (d == "ifdef" and "__MUSA_BUILD__" in expr) or (
                d == "if" and bool(re.search(r"defined\s*\(\s*__MUSA_BUILD__\s*\)", expr))
                and not bool(re.search(r"!\s*defined\s*\(\s*__MUSA_BUILD__\s*\)", expr))
            )
            stack.append(is_musa)
        elif d == "elif":
            if stack:
                stack[-1] = bool(re.search(r"defined\s*\(\s*__MUSA_BUILD__\s*\)", expr)) and not bool(
                    re.search(r"!\s*defined\s*\(\s*__MUSA_BUILD__\s*\)", expr)
                )
        elif d == "else":
            if stack:
                stack[-1] = False
        elif d == "endif":
            if stack:
                stack.pop()
    return any(stack)


def _musa_active_view(src: str) -> str:
    """Preprocessor view with __MUSA_BUILD__=True and HIP macros=False (line-preserving)."""
    def _cond(expr: str) -> bool:
        e = expr.strip()
        e = re.sub(r"defined\s*\(\s*(\w+)\s*\)", lambda m: "True" if m.group(1) == "__MUSA_BUILD__" else "False", e)
        e = re.sub(r"defined\s+(\w+)", lambda m: "True" if m.group(1) == "__MUSA_BUILD__" else "False", e)
        e = e.replace("&&", " and ").replace("||", " or ")
        e = re.sub(r"!(?!=)", " not ", e)
        try:
            return bool(eval(e, {"__builtins__": {}}, {}))
        except Exception:
            return False

    out: List[str] = []
    stack: List[List[bool]] = []  # frames: [parent_effective_active, active, branch_taken]
    for line in src.splitlines(keepends=True):
        dm = re.match(r"\s*#\s*(if|ifdef|ifndef|elif|else|endif)\b([^\n]*)", line)
        blank = "\n" if line.endswith("\n") else ""
        if dm:
            kind, rest = dm.group(1), dm.group(2).strip()
            if kind in ("if", "ifdef", "ifndef"):
                parent_eff = stack[-1][1] if stack else True
                if kind == "if":
                    cond = _cond(rest)
                else:
                    tm = re.match(r"(\w+)", rest)
                    tok = tm.group(1) if tm else ""
                    cond = (tok == "__MUSA_BUILD__") if kind == "ifdef" else (tok != "__MUSA_BUILD__")
                stack.append([parent_eff, parent_eff and cond, cond])
            elif kind == "elif" and stack:
                fr = stack[-1]
                cond = _cond(rest)
                fr[1] = fr[0] and not fr[2] and cond
                fr[2] = fr[2] or cond
            elif kind == "else" and stack:
                fr = stack[-1]
                fr[1] = fr[0] and not fr[2]
                fr[2] = True
            elif kind == "endif" and stack:
                stack.pop()
            out.append(blank)
            continue
        active = stack[-1][1] if stack else True
        out.append(line if active else blank)
    return "".join(out)


_MUSA_BANNED_CLEANUP_EVENTS = ("ev_h2d_done", "ev_ready", "ev_dma_done")


def _musa_cleanup_banned_destroys(musa_body: str) -> List[str]:
    """Fields destroyed via cudaEventDestroy in a MUSA-active cleanup body (direct or alias)."""
    aliases = {
        m.group(1)
        for m in re.finditer(r"\b(?:cudaEvent_t\s+)?(\w+)\s*=\s*rt\.(\w+)\b", musa_body)
        if m.group(2) in _MUSA_BANNED_CLEANUP_EVENTS
    }
    found: List[str] = []
    for m in re.finditer(r"cudaEventDestroy\s*\(", musa_body):
        p_close = find_matching_delim(musa_body, m.end() - 1, "(", ")")
        if p_close < 0:
            continue
        arg = musa_body[m.end() : p_close].strip()
        fm = re.search(r"\brt\.(\w+)\b", arg)
        if fm and fm.group(1) in _MUSA_BANNED_CLEANUP_EVENTS:
            found.append(fm.group(1))
        elif re.fullmatch(r"\w+", arg) and arg in aliases:
            found.append(arg)
    return found


def resolve_int_consts(clean: str) -> Dict[str, int]:
    """Collect simple integer constexpr / const definitions for symbolic bound evaluation."""
    consts: Dict[str, int] = {}
    for m in re.finditer(
        r"\b(?:static\s+)?(?:constexpr|const)\s+(?:int|size_t|unsigned)\s+(\w+)\s*=\s*([0-9]+)\s*u?\s*;",
        clean,
    ):
        consts[m.group(1)] = int(m.group(2))
    return consts


def eval_simple_int(expr: str, env: Dict[str, int]) -> Optional[int]:
    expr = expr.strip()
    expr = re.sub(r"(\d+)\s*[uUlL]+\b", r"\1", expr)
    if re.fullmatch(r"[0-9]+", expr):
        return int(expr)
    if expr in env:
        return env[expr]
    if re.fullmatch(r"[A-Za-z0-9_+\-*/&|%()\s]+", expr):
        try:
            val = eval(expr, {"__builtins__": {}}, env)
            if isinstance(val, int):
                return val
        except Exception:
            return None
    return None


def find_local_stack_arrays(body: str) -> List[str]:
    """Find non-__shared__ local array declarations that would trigger LMEM spill on mp_21."""
    found: List[str] = []
    for line in body.splitlines():
        s = line.strip()
        if not s or "__shared__" in s or "static " in s or "extern " in s:
            continue
        m = re.match(
            r"^(?:const\s+)?(?:float|double|int|unsigned|uint32_t|int32_t|uint64_t|uint8_t|char|float4|uint4|__half|__half2)\s+"
            r"([A-Za-z_]\w*)\s*\[[^\]]+\]",
            s,
        )
        if m:
            found.append(m.group(1))
    return found


# ============================================================================
# Part 2: Source Contract Auditor (R1.1..R4.3)
# ============================================================================

def audit_wave_m5a1_sources(sym_pp_src: str, seams_src: str) -> Dict[str, List[str]]:
    """Audit musa_sym_pp.hip and seams.cpp against all 11 Wave M5-A1 contracts."""
    errs: Dict[str, List[str]] = {
        "R1.1": [], "R1.2": [], "R1.3": [],
        "R2.1": [], "R2.2": [],
        "R3.1": [], "R3.2": [], "R3.3": [],
        "R4.1": [], "R4.2": [], "R4.3": [],
    }
    sym_clean = strip_comments(sym_pp_src)
    seams_clean = strip_comments(seams_src)
    sym_consts = resolve_int_consts(sym_clean)

    # ------------------------------------------------------------------
    # R1.1: SymPpRuntime 4-slot h_at / ev_h2d_done / h2d_armed (keep pp_inbox1 at 2)
    # ------------------------------------------------------------------
    rt_info = extract_struct_body(sym_clean, "SymPpRuntime")
    at_slots_dim: Optional[int] = None
    if not rt_info:
        errs["R1.1"].append("R1.1: SymPpRuntime struct missing in musa_sym_pp.hip")
    else:
        rt_body = rt_info[0]
        for field in ("h_at", "ev_h2d_done", "h2d_armed"):
            fm = re.search(rf"\b{field}\s*\[\s*2\s*\]\s*\[\s*([^\]]+)\s*\]", rt_body)
            if not fm:
                errs["R1.1"].append(f"R1.1: SymPpRuntime::{field}[2][N] declaration missing")
            else:
                dim_val = eval_simple_int(fm.group(1), sym_consts)
                is_pow2_ge4 = (dim_val is not None and dim_val >= 4 and (dim_val & (dim_val - 1)) == 0)
                if not is_pow2_ge4:
                    errs["R1.1"].append(
                        f"R1.1: SymPpRuntime::{field}[2][{fm.group(1).strip()}] evaluates to {dim_val}, MUST be power-of-two >= 4"
                    )
                else:
                    if at_slots_dim is None:
                        at_slots_dim = dim_val
                    elif dim_val != at_slots_dim:
                        errs["R1.1"].append(
                            f"R1.1: SymPpRuntime::{field} slot count {dim_val} != {at_slots_dim}"
                        )
        inb_m = re.search(r"\bpp_inbox1\s*\[\s*([^\]]+)\s*\]", rt_body)
        if inb_m:
            inb_val = eval_simple_int(inb_m.group(1), sym_consts)
            if inb_val != 2:
                errs["R1.1"].append(f"R1.1: SymPpRuntime::pp_inbox1 must remain 2 slots (got {inb_val})")

    want_at_slots = at_slots_dim if at_slots_dim is not None else 4

    # ------------------------------------------------------------------
    # R1.2: >=4-slot mask (slot & (N-1) / % N, NEVER slot & 1) + init/cleanup lifecycle
    # ------------------------------------------------------------------
    def _has_4slot_mask(body: str) -> bool:
        if re.search(r"\bslot\s*&=\s*1\b|\bslot\s*&\s*1\b", body):
            return False
        want_mask = want_at_slots - 1
        if re.search(rf"\bslot\s*&=\s*{want_mask}\b|\bslot\s*&\s*{want_mask}\b|\bslot\s*%=\s*{want_at_slots}\b|\bslot\s*%\s*{want_at_slots}\b", body):
            return True
        for m in re.finditer(r"\bslot\s*(?:&=|&)\s*\(?([^;,\)]+)\)?", body):
            if eval_simple_int(m.group(1), sym_consts) == want_mask:
                return True
        for m in re.finditer(r"\bslot\s*(?:%=|%)\s*\(?([^;,\)]+)\)?", body):
            if eval_simple_int(m.group(1), sym_consts) == want_at_slots:
                return True
        return False

    def _innermost_loop_bound_containing(body: str, target_re: str) -> Optional[int]:
        """Find the innermost `for (int var = 0; var < BOUND; ...)` enclosing `target_re`."""
        matches: List[Tuple[int, Optional[int]]] = []
        for _, hdr, lbody in find_for_loops(body):
            if not re.search(target_re, lbody):
                continue
            hm = re.match(r"\s*(?:int|size_t)\s+(\w+)\s*=\s*0\s*;\s*\1\s*<\s*([^;]+);", hdr)
            if hm:
                matches.append((len(lbody), eval_simple_int(hm.group(2), sym_consts)))
        if not matches:
            return None
        matches.sort(key=lambda x: x[0])  # Innermost loop has shortest body
        return matches[0][1]

    for fn in ("sym_pp_host_at", "sym_pp_wait_h2d_done", "sym_pp_mark_h2d_done"):
        fdef = extract_function_def(sym_clean, fn)
        if not fdef:
            errs["R1.2"].append(f"R1.2: `{fn}` not found in musa_sym_pp.hip")
            continue
        fbody = fdef[1]
        if not _has_4slot_mask(fbody):
            errs["R1.2"].append(f"R1.2: `{fn}` must mask slot to {want_at_slots} slots (`slot &= {want_at_slots - 1}` / `% {want_at_slots}`, NEVER `slot &= 1`)")
        if fn == "sym_pp_host_at":
            b_alloc = _innermost_loop_bound_containing(fbody, r"cudaMallocHost\s*\(\s*&\s*rt\.h_at")
            if b_alloc != want_at_slots:
                errs["R1.2"].append(
                    f"R1.2: `sym_pp_host_at` allocation loop must iterate over all {want_at_slots} slots (found bound={b_alloc})"
                )

    init_def = extract_function_def(sym_clean, "sym_pp_init_runtime")
    if not init_def:
        errs["R1.2"].append("R1.2: `sym_pp_init_runtime` missing")
    else:
        ev_bound = _innermost_loop_bound_containing(init_def[1], r"cudaEventCreateWithFlags\s*\(\s*&\s*rt\.ev_h2d_done")
        if ev_bound != want_at_slots:
            errs["R1.2"].append(
                f"R1.2: `sym_pp_init_runtime` must create all {want_at_slots} `rt.ev_h2d_done[d][0..{want_at_slots - 1}]` (found bound={ev_bound})"
            )

    clean_def = extract_function_def(sym_clean, "sym_cleanup_all")
    if not clean_def:
        errs["R1.2"].append("R1.2: `sym_cleanup_all` missing")
    else:
        cbody = clean_def[1]
        hat_bound = _innermost_loop_bound_containing(cbody, r"cudaFreeHost\s*\(\s*rt\.h_at\s*\[")
        evn_bound = _innermost_loop_bound_containing(cbody, r"rt\.ev_h2d_done\s*\[[^\]]+\]\s*\[[^\]]+\]\s*=\s*nullptr")
        if hat_bound != want_at_slots:
            errs["R1.2"].append(
                f"R1.2: `sym_cleanup_all` must cudaFreeHost all {want_at_slots} `rt.h_at[d][0..{want_at_slots - 1}]` (found bound={hat_bound})"
            )
        if evn_bound != want_at_slots:
            errs["R1.2"].append(
                f"R1.2: `sym_cleanup_all` must null all {want_at_slots} `rt.ev_h2d_done[d][0..{want_at_slots - 1}]` (found bound={evn_bound})"
            )
        # Narrowed predicate (original intent, cf. mutant M07): in the MUSA arm,
        # sym_cleanup_all must not destroy the init-created per-slot events
        # ev_h2d_done/ev_ready/ev_dma_done. HIP-guarded destroys compile out of
        # the MUSA view. X42 dev-staging events ev_drw2b_hptrs_dev /
        # ev_drw2b_combo_dev (musa_sym_pp.hip:1048/:1053, unguarded) and the
        # other persistent ev_drw2b_* staging events are created once, reused
        # via armed flags, and destroyed once at teardown together with their
        # paired buffers after cudaDeviceSynchronize -- not the per-beat
        # ev_h2d_done lifecycle -- so they are excluded above by field name.
        banned_destroys = _musa_cleanup_banned_destroys(_musa_active_view(cbody))
        if banned_destroys:
            errs["R1.2"].append(
                "R1.2: `sym_cleanup_all` MUST NOT cudaEventDestroy MUSA slot events "
                f"{sorted(set(banned_destroys))} (ev_h2d_done/ev_ready/ev_dma_done) in MUSA arm (Mystery 2)"
            )

    # ------------------------------------------------------------------
    # R1.3: musa_q4_draft_rows uses disjoint at_slot in {2, 3} consistently
    # ------------------------------------------------------------------
    dr_def = extract_function_def(seams_clean, "musa_q4_draft_rows")
    if not dr_def:
        errs["R1.3"].append("R1.3: `musa_q4_draft_rows` missing in seams.cpp")
    else:
        dr_body = dr_def[1]
        dr_consts = resolve_int_consts(dr_body)
        at_expr_map: Dict[str, str] = {}
        for am in re.finditer(r"\bconst\s+int\s+(\w+)\s*=\s*([^;]+);", dr_body):
            at_expr_map[am.group(1)] = am.group(2).strip()

        def _eval_draft_rows_slot(arg: str, hr_slot_val: int) -> Optional[int]:
            expr = arg.strip()
            for _ in range(4):
                if expr in at_expr_map:
                    expr = at_expr_map[expr]
                else:
                    break
            env = dict(dr_consts)
            env["hr_slot"] = hr_slot_val
            return eval_simple_int(expr, env)

        c_host = extract_calls(dr_body, "sym_pp_host_at")
        c_wait = extract_calls(dr_body, "sym_pp_wait_h2d_done")
        c_mark = extract_calls(dr_body, "sym_pp_mark_h2d_done")
        if not (c_host and c_wait and c_mark):
            errs["R1.3"].append("R1.3: `musa_q4_draft_rows` must call sym_pp_host_at / wait_h2d_done / mark_h2d_done")
        else:
            slot_args = [
                ("sym_pp_host_at", c_host[0][1][1] if len(c_host[0][1]) >= 2 else ""),
                ("sym_pp_wait_h2d_done", c_wait[0][1][1] if len(c_wait[0][1]) >= 2 else ""),
                ("sym_pp_mark_h2d_done", c_mark[0][1][1] if len(c_mark[0][1]) >= 2 else ""),
            ]
            resolved_sets = []
            for label, sarg in slot_args:
                v0 = _eval_draft_rows_slot(sarg, 0)
                v1 = _eval_draft_rows_slot(sarg, 1)
                if v0 not in (2, 3) or v1 not in (2, 3) or v0 == v1:
                    errs["R1.3"].append(
                        f"R1.3: `musa_q4_draft_rows` passes colliding/invalid slot `{sarg}` to `{label}` "
                        f"(hr_slot=0->{v0}, hr_slot=1->{v1}; MUST map {{0,1}} -> {{2,3}}!)"
                    )
                resolved_sets.append((v0, v1))
            if len(set(resolved_sets)) != 1:
                errs["R1.3"].append(
                    f"R1.3: `musa_q4_draft_rows` uses inconsistent slot mappings across host_at/wait/mark: {resolved_sets}"
                )

    # ------------------------------------------------------------------
    # R2.1 & R2.2: sym_pp_draft_step_fused_argmax per-slot ev_hr_slot[2] +
    #              DISJOINT h_r_[2..3] slot (NO clobber of ungraphed draft_rows h_r_[0..1]!)
    # ------------------------------------------------------------------
    ds_def = extract_function_def(seams_clean, "sym_pp_draft_step_fused_argmax")
    if not ds_def:
        errs["R2.1"].append("R2.1: `sym_pp_draft_step_fused_argmax` missing in seams.cpp")
        errs["R2.2"].append("R2.2: `sym_pp_draft_step_fused_argmax` missing in seams.cpp")
    else:
        ds_body = ds_def[1]
        at_idx = ds_body.find("sym_pp_host_at")
        hr_sec = ds_body[:at_idx] if at_idx > 0 else ds_body[:1800]

        has_slot_ev_arr = bool(
            re.search(r"cudaEvent_t\s+\w+\s*(?:\[\s*2\s*\])?\s*\[\s*2\s*\]", seams_clean)
            and re.search(r"\b(?:ev_hr_slot|hr_ev|draft_step_hr_ring|slot_ev)\b", hr_sec)
        ) or bool(re.search(r"static\s+cudaEvent_t\s+\w+\s*\[\s*2\s*\]", hr_sec))
        has_slot01_cond = bool(
            re.search(
                r"(?:host_slot\s*>=\s*0\s*&&\s*host_slot\s*<\s*2|host_slot\s*==\s*0\s*\|\|\s*host_slot\s*==\s*1)",
                hr_sec,
            )
        )
        if not (has_slot_ev_arr and has_slot01_cond):
            errs["R2.1"].append(
                "R2.1: `sym_pp_draft_step_fused_argmax` must maintain dedicated per-slot cudaEvent_t[2] "
                "for `host_slot in {0, 1}`"
            )

        # CRITICAL HARDWARE RACE CHECK (caught by Algorithm-G CCT C01/C04!):
        # When `use_slot_ev` skips syncing global `e->ev_hr_` (which protects ungraphed draft_input_q4's
        # writes to `e->h_r_[0..1]`), the per-slot h_r_ row index MUST be physically disjoint from [0..1]
        # AND from graphed musa_q4_draft_rows [4..11] -> MUST map {0, 1} -> {2, 3} with `hr_cap >= 4`!
        ds_consts = resolve_int_consts(hr_sec)
        has_disjoint_hr_offset = False
        # Inspect `hr_slot` or `h_r_ptr` expression when per-slot event is active
        # Accept e.g. `use_slot_ev ? (2 + host_slot) : ...`, `kDraftStepHrBase + host_slot`, `hr_slot = 2 + host_slot`
        hr_assigns = re.findall(r"\b(?:const\s+int\s+)?hr_slot\s*=\s*([^;]+);", hr_sec)
        ptr_assigns = re.findall(r"\bfloat\s*\*\s*h_r_ptr\s*=\s*([^;]+);", hr_sec)
        hr_cap_ge4 = bool(re.search(r"\b(?:hr_cap|e->rows_)\s*>=\s*4\b", hr_sec))
        for expr in hr_assigns + ptr_assigns:
            # Look for + 2 or kDraftStepHrBase (=2) offset on host_slot
            if re.search(r"(?:\b2\s*\+\s*host_slot|\bhost_slot\s*\+\s*2\b)", expr):
                has_disjoint_hr_offset = True
            for cname, cval in ds_consts.items():
                if cval in (2, 3) and re.search(rf"\b{re.escape(cname)}\s*\+\s*host_slot|\bhost_slot\s*\+\s*{re.escape(cname)}\b", expr):
                    has_disjoint_hr_offset = True
        if not (has_disjoint_hr_offset and hr_cap_ge4):
            errs["R2.1"].append(
                "R2.1: ASYNC H2D CLOBBER RACE! Skipping global `e->ev_hr_` while writing `e->h_r_[0]` clobbers "
                "in-flight ungraphed `draft_input_q4` (DRAFT_ROWS_GRAPH=0 default)! Per-slot path MUST require "
                "`hr_cap >= 4` and offset `h_r_` to physically disjoint slots `{2, 3}` (`2 + host_slot`), "
                "isolated from both `draft_input_q4` [0..1] and `musa_q4_draft_rows` [4..11]!"
            )

        # Ensure per-slot branch does NOT stall on global e->ev_hr_
        # (Fallback `else` branch may still sync `e->ev_hr_` when `use_slot_ev == false`)
        if not has_slot01_cond and re.search(r"\bhost_slot\s*<=\s*0\b", hr_sec):
            errs["R2.1"].append("R2.1: unconditional `host_slot <= 0` stalls even beats on global `e->ev_hr_`")

        ev_creates = re.findall(r"cudaEventCreateWithFlags\s*\([^;]+;", hr_sec)
        if not ev_creates or any("cudaEventDisableTiming" not in c for c in ev_creates):
            errs["R2.2"].append("R2.2: per-slot and fallback events must use `cudaEventDisableTiming`")
        if "cudaEventDestroy" in hr_sec:
            errs["R2.2"].append("R2.2: `sym_pp_draft_step_fused_argmax` must NOT destroy events per-call (Mystery 2)")
        has_fb_sync = bool(re.search(r"cudaEventSynchronize\s*\([^)]*e->ev_hr_", hr_sec))
        has_fb_rec = bool(re.search(r"cudaEventRecord\s*\([^)]*e->ev_hr_", hr_sec))
        if not (has_fb_sync and has_fb_rec):
            errs["R2.2"].append(
                "R2.2: `sym_pp_draft_step_fused_argmax` fallback path must keep cudaEventSynchronize + "
                "cudaEventRecord on `e->ev_hr_`"
            )
        p_inp = hr_sec.find("e->input(")
        p_cpy = hr_sec.find("cudaMemcpyAsync(e->cur_")
        p_syncs = [m.start() for m in re.finditer(r"cudaEventSynchronize\s*\(", hr_sec)]
        p_recs = [m.start() for m in re.finditer(r"cudaEventRecord\s*\(", hr_sec)]
        if p_inp < 0 or p_cpy < 0 or not p_syncs or not p_recs:
            errs["R2.2"].append("R2.2: missing sync -> input -> H2D -> record sequence in h_r_ staging")
        else:
            if not all(s < p_inp for s in p_syncs):
                errs["R2.2"].append("R2.2: cudaEventSynchronize must run strictly BEFORE e->input writes h_r_ptr")
            if not all(r > p_cpy for r in p_recs):
                errs["R2.2"].append("R2.2: cudaEventRecord must run strictly AFTER cudaMemcpyAsync(e->cur_, ...)")

    # ------------------------------------------------------------------
    # R3.1, R3.2, R3.3: sym_wait_flag_and_copy_r_kernel + sym_pp_recv_r_async
    # ------------------------------------------------------------------
    wk_def = extract_function_def(sym_clean, "sym_wait_flag_and_copy_r_kernel")
    if not wk_def:
        errs["R3.1"].append("R3.1: `sym_wait_flag_and_copy_r_kernel` missing in musa_sym_pp.hip")
        errs["R3.2"].append("R3.2: `sym_wait_flag_and_copy_r_kernel` missing in musa_sym_pp.hip")
    else:
        wk_hdr, wk_body, wk_pos, _ = wk_def
        if not is_under_musa_guard(sym_clean, wk_pos):
            errs["R3.1"].append("R3.1: `sym_wait_flag_and_copy_r_kernel` must reside under `#if defined(__MUSA_BUILD__)`")
        if not re.search(r"__launch_bounds__\s*\(\s*256\b", wk_hdr):
            errs["R3.1"].append("R3.1: `sym_wait_flag_and_copy_r_kernel` must declare `__launch_bounds__(256)`")
        if re.search(r"\batomic[A-Z]\w*\s*\(", wk_body):
            errs["R3.1"].append("R3.1: `sym_wait_flag_and_copy_r_kernel` MUST have 0 global atomics (mp_21 3.65x law)")
        if "__shared__" in wk_body:
            errs["R3.1"].append("R3.1: `sym_wait_flag_and_copy_r_kernel` must use 0 B static __shared__ memory")
        larrs = find_local_stack_arrays(wk_body)
        if larrs:
            errs["R3.1"].append(f"R3.1: `sym_wait_flag_and_copy_r_kernel` declares local stack arrays (LMEM): {larrs}")

        tid0_blk = extract_if_block(wk_body, r"\b(?:threadIdx\.x|tid)\s*==\s*0\b")
        if not tid0_blk:
            errs["R3.1"].append("R3.1: `sym_wait_flag_and_copy_r_kernel` missing `if (threadIdx.x == 0)` flag-wait block")
        else:
            t0_body, _, t0_end = tid0_blk
            if "clock64()" not in t0_body:
                errs["R3.1"].append("R3.1: flag wait must use `clock64()` backoff")
            if not re.search(r"\bbreak\b", t0_body) or not re.search(r"polls|timeout|iters|tries", t0_body):
                errs["R3.1"].append("R3.1: flag wait MUST include a bounded timeout `break` (AGENTS.md 1.6 anti-hang)")
            if "__threadfence_system()" not in t0_body:
                errs["R3.1"].append("R3.1: flag wait must execute `__threadfence_system()` after flag arrival")
            if not re.search(r"local_seq_rx\s*\[\s*slot\s*\]\s*=\s*\w+\s*;", t0_body):
                errs["R3.1"].append("R3.1: flag wait must update `local_seq_rx[slot] = want;`")
            if "__syncthreads()" in t0_body:
                errs["R3.2"].append(
                    "R3.2: DEADLOCK! `__syncthreads()` placed INSIDE `if (threadIdx.x == 0)` (only thread 0 reaches it!)"
                )

            post_t0 = wk_body[t0_end:]
            sync_m = re.search(r"__syncthreads\s*\(\s*\)\s*;", post_t0)
            copy_loops = find_for_loops(post_t0)
            if not sync_m:
                errs["R3.2"].append(
                    "R3.2: MISSING convergent `__syncthreads()` after `if (threadIdx.x == 0)` wait block "
                    "(warps 1..7 race ahead and read stale pp_inbox1!)"
                )
            if not copy_loops:
                errs["R3.2"].append(
                    "R3.2: `sym_wait_flag_and_copy_r_kernel` must loop across all `bytes / 16` 16B vectors "
                    "(single-element copy truncates 64 KiB payload to 4 KiB!)"
                )
            else:
                loop_pos, loop_hdr, loop_body = copy_loops[0]
                if sync_m and sync_m.start() > loop_pos:
                    errs["R3.2"].append("R3.2: convergent `__syncthreads()` must precede the 16B copy loop")
                if not re.search(r"\+=\s*(?:256u?|blockDim\.x)", loop_hdr):
                    errs["R3.2"].append(f"R3.2: copy loop must stride by 256 / blockDim.x (got `{loop_hdr.strip()}`)")
                if "=" not in loop_body:
                    errs["R3.2"].append("R3.2: copy loop body must assign vector elements dst[i] = src[i]")
            if not re.search(r"\b(?:float4|uint4)\b", wk_hdr + "\n" + post_t0):
                errs["R3.2"].append("R3.2: copy path must use coalesced 16B `float4` or `uint4` vector loads/stores")

    recv_def = extract_function_def(sym_clean, "sym_pp_recv_r_async")
    if not recv_def:
        errs["R3.3"].append("R3.3: `sym_pp_recv_r_async` missing in musa_sym_pp.hip")
    else:
        rbody = recv_def[1]
        if not re.search(r"sym_wait_flag_and_copy_r_kernel\s*<<<\s*1u?\s*,\s*256u?\s*,", rbody):
            errs["R3.3"].append(
                "R3.3: `sym_pp_recv_r_async` must launch `sym_wait_flag_and_copy_r_kernel<<<1, 256, 0, cs1>>>`"
            )
        aligned_blk = extract_if_block(rbody, r"(?:bytes\s*&\s*15u?\s*\)\s*==\s*0|bytes\s*%\s*16u?\s*==\s*0)")
        if not aligned_blk:
            errs["R3.3"].append("R3.3: `sym_pp_recv_r_async` must gate fused kernel on 16B alignment `(bytes & 15u) == 0u`")
        else:
            ab, _, a_end = aligned_blk
            if "sym_wait_flag_and_copy_r_kernel" not in ab:
                errs["R3.3"].append("R3.3: fused kernel launch must be inside the 16B-aligned branch")
            if "cudaMemcpyAsync" in ab:
                errs["R3.3"].append(
                    "R3.3: 16B-aligned fast path MUST NOT also call `cudaMemcpyAsync` (defeats the fusion!)"
                )
            if not re.search(r"\breturn\s+true\b", ab) and "else" not in rbody[a_end : a_end + 40]:
                errs["R3.3"].append(
                    "R3.3: 16B-aligned fast path must return or use `else` so it does NOT fall through into cudaMemcpyAsync!"
                )
            # Also verify bytes / 16 or bytes >> 4 is passed (or computed inside kernel)
            if wk_def and not re.search(r"(?:>>\s*4|/\s*16\b|/\s*sizeof\s*\(\s*(?:float4|uint4)\s*\))", ab + "\n" + wk_def[1]):
                errs["R3.3"].append("R3.3: neither sym_pp_recv_r_async nor kernel divides `bytes` by 16 for vector count")
        if "sym_wait_flag_backoff_kernel" not in rbody or "cudaMemcpyAsync" not in rbody:
            errs["R3.3"].append(
                "R3.3: `sym_pp_recv_r_async` must retain unaligned fallback (sym_wait_flag_backoff_kernel + cudaMemcpyAsync)"
            )

    # ------------------------------------------------------------------
    # R4.1, R4.2, R4.3: Deferred stdout printf+fflush in musa_sym_pp_bgen_mtp_tiktok
    # ------------------------------------------------------------------
    tk_def = extract_function_def(seams_clean, "musa_sym_pp_bgen_mtp_tiktok")
    if not tk_def:
        for k in ("R4.1", "R4.2", "R4.3"):
            errs[k].append(f"{k}: `musa_sym_pp_bgen_mtp_tiktok` missing in seams.cpp")
    else:
        tk_body = tk_def[1]

        lambdas: Dict[str, Tuple[str, int, int]] = {}
        for lm in re.finditer(
            r"\bauto\s+(\w+)\s*=\s*\[[^\]]*\]\s*\([^)]*\)\s*(?:noexcept\s*)?(?:->\s*[^{]+)?\{",
            tk_body,
        ):
            b_end = find_matching_delim(tk_body, lm.end() - 1)
            if b_end > lm.end():
                lambdas[lm.group(1)] = (tk_body[lm.end() : b_end], lm.start(), b_end + 1)

        pure_names: List[str] = []
        flush_names: List[str] = []
        for lname, (lbody, _, _) in lambdas.items():
            # Flush helper prints BT/BDONE and calls fflush
            if "printf" in lbody and "fflush" in lbody and ("BT " in lbody or "BDONE " in lbody):
                flush_names.append(lname)
            # Pure (or optionally deferred) state-update helper: updates sl.held/produced/next with NO printf/fflush directly
            # (or only calls flush helper guarded by `if (!deferred)`)
            if ("sl.held.push_back" in lbody or "sl.produced" in lbody) and "sl.next" in lbody:
                if "printf" not in lbody and "fflush" not in lbody:
                    pure_names.append(lname)

        if not pure_names:
            errs["R4.1"].append(
                "R4.1: `musa_sym_pp_bgen_mtp_tiktok` must define a pure/deferred in-memory emit helper "
                "(updates sl.held/produced/active/next/out_kept with ZERO direct std::printf / std::fflush)"
            )
        if not flush_names:
            errs["R4.1"].append(
                "R4.1: `musa_sym_pp_bgen_mtp_tiktok` must define a separate stdout flush helper "
                "(prints BT/BDONE + std::fflush(stdout))"
            )
        else:
            f_body = lambdas[flush_names[0]][0]
            idempotent_re = (
                r"\.clear\s*\(\s*\)|\.count\s*=\s*0|\.n\s*=\s*0|\.n_toks?\s*=\s*0|"
                r"\.flushed\s*=\s*true|pending\w*\s*=\s*\{\}|pending\w*\s*=\s*0"
            )
            if not re.search(idempotent_re, f_body):
                errs["R4.1"].append(
                    f"R4.1: stdout flush helper `{flush_names[0]}` must clear/mark-flushed its pending state (idempotency!)"
                )

        # R4.2: Check N == 2 steady loop ordering
        steady_m = re.search(r"for\s*\(\s*int\s+beat\s*=\s*0\s*;\s*beat\s*<\s*max_beats\s*;\s*\+\+beat\s*\)\s*\{", tk_body)
        if not steady_m:
            errs["R4.2"].append("R4.2: steady `for (int beat = 0; beat < max_beats; ++beat)` loop missing")
        else:
            s_end = find_matching_delim(tk_body, steady_m.end() - 1)
            steady_body = tk_body[steady_m.end() : s_end]
            n2_blk = extract_if_block(steady_body, r"\bN\s*==\s*2\b")
            if not n2_blk:
                errs["R4.2"].append("R4.2: `if (N == 2)` branch missing in steady loop")
            else:
                n2_body, n2_start, _ = n2_blk
                pre_n2 = steady_body[:n2_start]

                # Detect RAII flush guard inside steady loop (covers all exits of beat, incl. N>=3 & throws!)
                # Exclude `~B2LmHeadWaitGuard` by checking destructor calls flush/fflush/printf or `fn(`
                has_raii_flush = bool(
                    re.search(
                        r"~[A-Za-z_]*Emit[A-Za-z_]*\s*\(\s*\)\s*\{[^}]*(?:flush|fflush|printf|\bfn\s*\()|"
                        r"~[A-Za-z_]\w*\s*\(\s*\)\s*\{[^}]*(?:" + "|".join(re.escape(f) for f in flush_names) + r"|fflush|printf)",
                        steady_body,
                        re.S,
                    )
                ) if flush_names else False

                # Before `if (N == 2)`, MUST NOT flush stdout directly!
                # Strip RAII struct definitions from pre_n2 so destructor body isn't mistaken for eager call
                pre_n2_no_struct = re.sub(r"struct\s+\w+\s*\{[^}]*\{[^}]*\}[^}]*\}\s*\w+\s*\{[^}]*\}\s*;", "", pre_n2, flags=re.S)
                if "fflush" in pre_n2_no_struct or "printf" in pre_n2_no_struct:
                    errs["R4.2"].append("R4.2: stdout printf/fflush still runs BEFORE `if (N == 2)` GPU enqueue!")
                for fn_name in flush_names:
                    if re.search(rf"\b{re.escape(fn_name)}\s*\(", pre_n2_no_struct):
                        errs["R4.2"].append(f"R4.2: `{fn_name}()` called BEFORE `if (N == 2)` GPU enqueue!")
                # If unified emit_mtp_slot(idx, out_kept, &pending) is used, pre_n2 MUST pass 3rd deferred arg!
                for pn in pure_names:
                    if any(fn in lambdas[pn][0] for fn in flush_names):
                        for _, cargs in extract_calls(pre_n2_no_struct, pn):
                            if len(cargs) < 3 or cargs[2] in ("nullptr", "NULL", "0"):
                                errs["R4.2"].append(
                                    f"R4.2: `{pn}` called eagerly (without deferred buffer) BEFORE `if (N == 2)` GPU enqueue!"
                                )

                # Beat-segment ordering (harness fix): the steady loop now has TWO
                # `N == 2` branches (gpu0_draft fast path first, which the extractor
                # above returns). The contractual default-path ordering lives in
                # the plain `else if (N == 2)` segment. Locate it by the `else if`
                # anchor, use ABSOLUTE offsets in steady_body, and require RELATIVE
                # ORDER (not mere presence): keep_gpu1 precedes launch_draft_slot;
                # keep_gpu0 precedes sym_pp_window_stage1. Live anchors:
                # seams.cpp:18868 else-if, :19186 keep_gpu1, :19200 launch_draft_slot,
                # :19235 keep_gpu0, :19227 sym_pp_window_stage1.
                n2_anchor_m = re.search(r"else\s+if\s*\(\s*N\s*==\s*2\s*\)\s*\{", steady_body)
                # Golden shapes have no `else if (N == 2)`: keep1 is a shared
                # prelude before `if (N == 2)`, so fall back to the whole beat segment.
                plain_start = n2_anchor_m.end() if n2_anchor_m else 0
                plain_seg = steady_body[plain_start:]

                def _first_pos(name: str) -> int:
                    rel = plain_seg.find(name)
                    return plain_start + rel if rel >= 0 else -1

                p_k1 = _first_pos("keep_gpu1(")
                p_k0 = _first_pos("keep_gpu0(")
                p_dr = _first_pos("launch_draft_slot(")
                p_s1 = _first_pos("sym_pp_window_stage1(")
                if p_k1 < 0:
                    errs["R4.2"].append("R4.2: `keep_gpu1` missing in N == 2 beat segment")
                if p_k0 < 0:
                    errs["R4.2"].append("R4.2: `keep_gpu0` missing in N == 2 beat segment")
                if p_dr < 0:
                    errs["R4.2"].append("R4.2: `launch_draft_slot` missing in N == 2 beat segment")
                if p_s1 < 0:
                    errs["R4.2"].append("R4.2: `sym_pp_window_stage1` missing in N == 2 beat segment")
                if p_k1 >= 0 and p_dr >= 0 and p_k1 > p_dr:
                    errs["R4.2"].append(
                        "R4.2: `keep_gpu1` must be invoked before `launch_draft_slot` in beat loop"
                    )
                if p_k0 >= 0 and p_s1 >= 0 and p_k0 > p_s1:
                    errs["R4.2"].append(
                        "R4.2: `keep_gpu0` must be invoked before `sym_pp_window_stage1` in beat loop"
                    )
                if min(p_k1, p_k0, p_dr, p_s1) >= 0:
                    flush_positions = [
                        plain_start + m.start()
                        for fn_name in flush_names
                        for m in re.finditer(rf"\b{re.escape(fn_name)}\s*\(", plain_seg)
                    ] + [
                        plain_start + m.start()
                        for m in re.finditer(r"std::fflush\s*\(\s*stdout\s*\)", plain_seg)
                    ]
                    first_flush = min(flush_positions) if flush_positions else -1
                    if first_flush < 0:
                        errs["R4.2"].append(
                            "R4.2: `if (N == 2)` never flushes pending stdout tokens after enqueuing GPU work!"
                        )
                    else:
                        # Branch-aware flush check: a top-level block that
                        # performs BOTH launch_draft_slot and stage1 must flush
                        # after both (kills M20 flush-before-stage1); blocks
                        # without both anchors fall back to the global
                        # existential check (some flush after all firsts).
                        def _flush_after(seg_text: str, base: int, thr: int) -> bool:
                            return any(
                                base + m.start() > thr
                                for fn_name in flush_names
                                for m in re.finditer(rf"\b{re.escape(fn_name)}\s*\(", seg_text)
                            ) or any(
                                base + m.start() > thr
                                for m in re.finditer(r"std::fflush\s*\(\s*stdout\s*\)", seg_text)
                            )

                        blocks: List[Tuple[int, str]] = []
                        _i = 0
                        _depth = 0
                        while _i < len(plain_seg):
                            _ch = plain_seg[_i]
                            if _ch == "{":
                                _depth += 1
                                _i += 1
                                continue
                            if _ch == "}":
                                _depth -= 1
                                _i += 1
                                continue
                            _boundary = _i == 0 or not (plain_seg[_i - 1].isalnum() or plain_seg[_i - 1] == "_")
                            if _depth == 0 and _boundary and (plain_seg.startswith("else", _i) or plain_seg.startswith("if", _i)):
                                _j = _i + (4 if plain_seg.startswith("else", _i) else 2)
                                while _j < len(plain_seg) and plain_seg[_j].isspace():
                                    _j += 1
                                if plain_seg.startswith("if", _j):
                                    _j += 2
                                    while _j < len(plain_seg) and plain_seg[_j].isspace():
                                        _j += 1
                                if _j < len(plain_seg) and plain_seg[_j] == "(":
                                    _pc = find_matching_delim(plain_seg, _j, "(", ")")
                                    if _pc < 0:
                                        break
                                    _j = _pc + 1
                                    while _j < len(plain_seg) and plain_seg[_j].isspace():
                                        _j += 1
                                if _j < len(plain_seg) and plain_seg[_j] == "{":
                                    _bc = find_matching_delim(plain_seg, _j, "{", "}")
                                    if _bc < 0:
                                        break
                                    blocks.append((_j + 1, plain_seg[_j + 1 : _bc]))
                                    _i = _bc + 1
                                    continue
                            _i += 1
                        _qualified = False
                        _bad_block = False
                        for _bstart, _bbody in blocks:
                            if "launch_draft_slot(" in _bbody and "sym_pp_window_stage1(" in _bbody:
                                _qualified = True
                                _thr = _bstart + max(
                                    _bbody.find("launch_draft_slot("),
                                    _bbody.find("sym_pp_window_stage1("),
                                )
                                _k0r = _bbody.find("keep_gpu0(")
                                if _k0r >= 0:
                                    _thr = max(_thr, _bstart + _k0r)
                                if not _flush_after(_bbody, _bstart, _thr):
                                    _bad_block = True
                        if (_qualified and _bad_block) or (
                            not _qualified
                            and not any(f > max(p_k1, p_k0, p_dr, p_s1) for f in flush_positions)
                        ):
                            errs["R4.2"].append(
                                "R4.2: stdout flush occurs BEFORE all of keep_gpu1/keep_gpu0/launch_draft_slot/"
                                "sym_pp_window_stage1 are enqueued!"
                            )
                        p_throw = n2_body.find("throw std::runtime_error")
                        p_wn_brk = n2_body.find("if (!want_next_cur)")
                        if not has_raii_flush:
                            if p_throw > 0 and first_flush > n2_start + p_throw:
                                errs["R4.3"].append(
                                    "R4.3: N == 2 flush is AFTER `if (!st1_nxt_ok) throw` without RAII guard!"
                                )
                            if p_wn_brk > 0 and first_flush > n2_start + p_wn_brk:
                                errs["R4.3"].append(
                                    "R4.3: N == 2 flush is AFTER `if (!want_next_cur) break;` without RAII guard!"
                                )

                # R4.3: N >= 3 branch & Clean Drain
                after_n2 = steady_body[n2_blk[2] :]
                else_m = re.match(r"\s*else\s*\{", after_n2)
                if else_m and not has_raii_flush:
                    eb_end = find_matching_delim(after_n2, else_m.end() - 1)
                    n3_body = after_n2[else_m.end() : eb_end]
                    n3_flushes = [
                        m.start() for fn_name in flush_names for m in re.finditer(rf"\b{re.escape(fn_name)}\s*\(", n3_body)
                    ] + [m.start() for m in re.finditer(r"std::fflush\s*\(\s*stdout\s*\)", n3_body)]
                    if not n3_flushes:
                        errs["R4.3"].append("R4.3: `else` (N >= 3) branch missing stdout flush (and no RAII guard)!")
                    else:
                        p_n3_throw = n3_body.find("throw std::runtime_error")
                        if p_n3_throw > 0 and min(n3_flushes) > p_n3_throw:
                            errs["R4.3"].append("R4.3: N >= 3 branch throws before flushing pending BT/BDONE!")

            post_steady = tk_body[s_end:]
            # Clean Drain either calls flush helper, calls fflush, or calls eager 2-arg emit_mtp_slot(nxt, kept_nxt)
            drain_immediate_ok = False
            for pn in pure_names:
                if any(fn in lambdas[pn][0] for fn in flush_names):
                    for _, cargs in extract_calls(post_steady, pn):
                        if len(cargs) == 2:
                            drain_immediate_ok = True
            has_drain_flush = (
                drain_immediate_ok
                or any(re.search(rf"\b{re.escape(fn)}\s*\(", post_steady) for fn in flush_names)
                or ("fflush" in post_steady)
            )
            if not has_drain_flush:
                errs["R4.3"].append("R4.3: Clean Drain path after steady loop must flush final `nxt` slot BT/BDONE!")

    return errs


# ============================================================================
# Part 3: Algorithm-G Hardware Timing & Dataflow Simulator (CCT + Counterexamples)
# ============================================================================

class HostAtAndHrHardwareSim:
    """Cycle-accurate behavioral simulator for 4-slot h_at + per-slot ev_hr_slot[2] + disjoint h_r_[2..3]."""

    def __init__(
        self,
        host_at_slots: int = 4,
        draft_rows_at_offset: int = 2,
        draft_rows_mark_offset: int = 2,
        draft_step_per_slot_ev: bool = True,
        draft_step_hr_offset: int = 2,  # Physically disjoint from ungraphed draft_input_q4 [0..1] & graphed [4..11]!
        hr_cap: int = 16,
    ) -> None:
        self.host_at_slots = host_at_slots
        self.draft_rows_at_offset = draft_rows_at_offset
        self.draft_rows_mark_offset = draft_rows_mark_offset
        self.draft_step_per_slot_ev = draft_step_per_slot_ev
        self.draft_step_hr_offset = draft_step_hr_offset
        self.hr_cap = hr_cap

        self.h_at_busy: List[float] = [0.0] * host_at_slots
        self.h_at_buf: List[Tuple[int, int]] = [(-1, -1)] * host_at_slots
        self.h_at_armed: List[bool] = [False] * host_at_slots

        self.global_ev_hr_until: float = 0.0
        self.slot_ev_hr_until: List[float] = [0.0, 0.0]
        self.hr_buf_busy_until: List[float] = [0.0] * max(1, hr_cap)
        self.gpu_stream_t: float = 0.0
        self.host_t: float = 0.0

        self.host_stalls: List[Tuple[str, float]] = []
        self.data_races: List[str] = []

    def _enqueue_gpu(self, dur_us: float) -> float:
        start = max(self.host_t, self.gpu_stream_t)
        self.gpu_stream_t = start + dur_us
        return self.gpu_stream_t

    def _sync_until(self, target_us: float, reason: str) -> None:
        if target_us > self.host_t:
            self.host_stalls.append((reason, target_us - self.host_t))
            self.host_t = target_us

    def run_draft_rows(self, hr_slot: int, pos: int, draft_rows_graph: bool) -> None:
        self.host_t += 1.0
        if not draft_rows_graph:
            # Ungraphed upstream Qwen4::draft_input_q4 ALWAYS writes e->h_r_[0] and records global e->ev_hr_!
            self._sync_until(self.global_ev_hr_until, "ungraphed_draft_rows_ev_hr")
            if self.hr_buf_busy_until[0] > self.host_t:
                self.data_races.append("HR_BUF_CLOBBER_IN_UNGRAPHED_DRAFT_ROWS_SLOT_0")
            done_h2d = self._enqueue_gpu(30.0)
            self.global_ev_hr_until = done_h2d
            self.hr_buf_busy_until[0] = done_h2d
            self._enqueue_gpu(80.0)
            return

        s_host = (self.draft_rows_at_offset + (hr_slot & 1)) % self.host_at_slots
        s_mark = (self.draft_rows_mark_offset + (hr_slot & 1)) % self.host_at_slots
        if self.h_at_armed[s_host]:
            self._sync_until(self.h_at_busy[s_host], f"draft_rows_wait_at_{s_host}")
            self.h_at_armed[s_host] = False
        if self.h_at_busy[s_host] > self.host_t:
            self.data_races.append(f"HOST_AT_CLOBBER_IN_DRAFT_ROWS_SLOT_{s_host}")
        self.h_at_buf[s_host] = (pos, pos)
        done_h2d = self._enqueue_gpu(15.0)
        self.h_at_busy[s_host] = done_h2d
        self.h_at_armed[s_mark] = True
        if s_mark != s_host:
            self.h_at_busy[s_mark] = done_h2d
        # Graphed musa_q4_draft_rows owns h_r_[4 + hr_slot*4] when hr_cap >= 12
        if self.hr_cap >= 12:
            self.hr_buf_busy_until[4 + (hr_slot & 1) * 4] = done_h2d
        self._enqueue_gpu(40.0)

    def run_draft_step(self, host_slot: int, pos: int) -> None:
        self.host_t += 1.0
        use_per_slot = self.draft_step_per_slot_ev and (0 <= host_slot < 2) and (self.hr_cap >= 4)
        if use_per_slot:
            hr_slot = self.draft_step_hr_offset + host_slot
            self._sync_until(self.slot_ev_hr_until[host_slot], f"draft_step_slot_ev_{host_slot}")
        else:
            hr_slot = (host_slot % self.hr_cap) if host_slot >= 0 else 0
            if (not self.draft_step_per_slot_ev and (host_slot <= 0 or host_slot >= self.hr_cap)) or (
                self.draft_step_per_slot_ev
            ):
                self._sync_until(self.global_ev_hr_until, "draft_step_global_ev_hr")

        if self.hr_buf_busy_until[hr_slot] > self.host_t:
            self.data_races.append(f"HR_BUF_CLOBBER_SLOT_{hr_slot}")

        done_hr = self._enqueue_gpu(10.0)
        self.hr_buf_busy_until[hr_slot] = done_hr
        if use_per_slot:
            self.slot_ev_hr_until[host_slot] = done_hr
        else:
            self.global_ev_hr_until = done_hr

        at_slot = (host_slot & 1) if host_slot >= 0 else 0
        at_idx = at_slot % self.host_at_slots
        if self.h_at_armed[at_idx]:
            self._sync_until(self.h_at_busy[at_idx], f"draft_step_wait_at_{at_idx}")
            self.h_at_armed[at_idx] = False
        if self.h_at_busy[at_idx] > self.host_t:
            self.data_races.append(f"HOST_AT_CLOBBER_IN_DRAFT_STEP_SLOT_{at_idx}")
        self.h_at_buf[at_idx] = (pos, pos)
        done_at = self._enqueue_gpu(5.0)
        self.h_at_busy[at_idx] = done_at
        self.h_at_armed[at_idx] = True
        self._enqueue_gpu(400.0)


def sim_wait_flag_and_copy(
    bytes_len: int,
    src_initial: bytes,
    src_after_flag: bytes,
    arrive_at_poll: int,
    max_polls: int = 1000,
    has_convergent_sync: bool = True,
    has_full_loop: bool = True,
    has_timeout: bool = True,
    warps_1_7_ahead: bool = True,
) -> Tuple[bytes, int, bool]:
    """Simulate sym_pp_recv_r_async + sym_wait_flag_and_copy_r_kernel (256T, 8 warps)."""
    assert len(src_initial) == bytes_len and len(src_after_flag) == bytes_len
    if bytes_len == 0:
        return b"", 0, False
    if (bytes_len & 15) != 0:
        polls = 0
        timed_out = False
        while polls < arrive_at_poll:
            polls += 1
            if has_timeout and polls > max_polls:
                timed_out = True
                break
        return (src_initial if timed_out else src_after_flag), 1, timed_out

    dst = bytearray(bytes_len)
    n_vec4 = bytes_len // 16
    polls = 0
    timed_out = False
    while polls < arrive_at_poll:
        polls += 1
        if has_timeout and polls > max_polls:
            timed_out = True
            break
        if not has_timeout and polls > max_polls * 4:
            raise TimeoutError("HANG: infinite flag wait without clock64() timeout guard!")

    for tid in range(256):
        warp = tid >> 5
        sees_stale = (not has_convergent_sync) and warps_1_7_ahead and (warp > 0) and (arrive_at_poll > 0)
        view = src_initial if (timed_out or sees_stale) else src_after_flag
        iters = range(tid, n_vec4, 256) if has_full_loop else ([tid] if tid < n_vec4 else [])
        for idx in iters:
            off = idx * 16
            dst[off : off + 16] = view[off : off + 16]
    return bytes(dst), 0, timed_out


@dataclasses.dataclass
class SimSlot:
    b: int
    max_new: int
    held_len: int
    next_tok: int
    active: bool = True
    stop: bool = False
    produced: int = 0
    wlen: int = 2
    toks: List[int] = dataclasses.field(default_factory=lambda: [0, 0])


def run_bgen_emit_sim(
    n_slots: int,
    max_beats: int,
    picks_seq: Sequence[Tuple[int, int]],
    eos_tok: int,
    max_context: int,
    cancel_at_beat: Optional[int] = None,
    stage1_fail_at_beat: Optional[int] = None,
    stage0_fail_at_beat: Optional[int] = None,
    deferred_mode: bool = True,
    bug_flush_after_throw: bool = False,
    bug_drop_on_early_break: bool = False,
    bug_no_clear_pending: bool = False,
) -> Tuple[List[str], bool, bool]:
    """Compare deferred stdout emit vs reference immediate emit across all exit/error paths."""
    slots = [SimSlot(b=i, max_new=6, held_len=10, next_tok=100 + i) for i in range(n_slots)]
    for s in slots:
        s.toks = [s.next_tok, s.next_tok + 1]
        s.wlen = 2

    stdout_lines: List[str] = []
    pending: List[str] = []
    all_n2_enqueued_before_flush = True
    threw = False
    beat_cursor = [0]

    def compute_emit(idx: int) -> int:
        sl = slots[idx]
        def emit_one(tok: int) -> bool:
            sl.produced += 1
            pending.append(f"BT {sl.b} {tok}")
            fin = (
                "stop" if tok == eos_tok
                else "cancel" if sl.stop
                else "length" if sl.produced >= sl.max_new
                else "length" if sl.held_len + 2 > max_context
                else None
            )
            if fin is not None:
                pending.append(f"BDONE {sl.b} {sl.produced} {fin}")
                sl.active = False
                return False
            return True

        p0, p1 = picks_seq[min(beat_cursor[0], len(picks_seq) - 1)]
        beat_cursor[0] += 1
        sl.held_len += 1
        kept = 1
        t = p0
        alive0 = emit_one(t)
        if alive0 and sl.wlen == 2 and t == sl.toks[1]:
            sl.held_len += 1
            kept = 2
            t = p1
            emit_one(t)
        sl.next_tok = t
        return kept

    def flush_pending() -> None:
        stdout_lines.extend(pending)
        if not bug_no_clear_pending:
            pending.clear()

    cur, nxt = 0, 1
    try:
        for beat in range(max_beats):
            if cancel_at_beat is not None and beat == cancel_at_beat:
                slots[cur].stop = True
            compute_emit(cur)
            if not deferred_mode:
                flush_pending()

            cur_alive = slots[cur].active and not slots[cur].stop and (slots[cur].held_len + 1 <= max_context)
            nxt2 = (nxt + 1) % n_slots

            if n_slots == 2:
                want_next_cur = (beat + 1 < max_beats) and cur_alive
                enqueued_ops = ["keep1", "keep0", "draft", "stage1"]
                st1_ok = (stage1_fail_at_beat != beat)
                if deferred_mode and not bug_flush_after_throw and not bug_drop_on_early_break:
                    if len(enqueued_ops) < 4:
                        all_n2_enqueued_before_flush = False
                    flush_pending()
                if not st1_ok:
                    raise RuntimeError("stage1 failed")
                if deferred_mode and bug_flush_after_throw and not bug_drop_on_early_break:
                    flush_pending()
                if not want_next_cur:
                    if bug_drop_on_early_break:
                        # Local beat-scoped PendingEmit destroyed without flush guard!
                        pending.clear()
                    break
                if deferred_mode and bug_drop_on_early_break:
                    flush_pending()
                slots[cur].toks = [slots[cur].next_tok, slots[cur].next_tok + 1]
                slots[cur].wlen = 2
                if stage0_fail_at_beat == beat:
                    break
                cur, nxt = nxt, nxt2
            else:
                want_continue = (beat + 1 < max_beats) and cur_alive
                st1_ok = (stage1_fail_at_beat != beat)
                if deferred_mode:
                    flush_pending()
                if not st1_ok:
                    raise RuntimeError("stage1 failed")
                if not want_continue or not slots[nxt2].active or slots[nxt2].stop:
                    break
                if stage0_fail_at_beat == beat:
                    break
                cur, nxt = nxt, nxt2

        # Clean Drain of in-flight `nxt`
        compute_emit(nxt)
        flush_pending()
    except RuntimeError:
        threw = True

    return stdout_lines, all_n2_enqueued_before_flush, threw


# ============================================================================
# Part 4: 3 Distinct Legal Golden Fixtures (0 FP) & 20 Single-Fault Mutants
# ============================================================================

GOLDEN_SYM_PP_STYLE_A = r"""
#if defined(__MUSA_BUILD__)
namespace herd::grouped_moe {
constexpr int kSymPpSlots = 2;
constexpr int kSymPpHostAtSlots = 4;

struct SymPpRuntime {
    cudaEvent_t ev_ready[2][kSymPpSlots] = {{nullptr, nullptr}, {nullptr, nullptr}};
    cudaEvent_t ev_dma_done[2][kSymPpSlots] = {{nullptr, nullptr}, {nullptr, nullptr}};
    cudaEvent_t ev_h2d_done[2][kSymPpHostAtSlots] = {};
    bool dma_armed[2][kSymPpSlots] = {{false, false}, {false, false}};
    bool h2d_armed[2][kSymPpHostAtSlots] = {};
    uint8_t* pp_inbox1[kSymPpSlots] = {nullptr, nullptr};
    float* h_r0[kSymPpSlots] = {nullptr, nullptr};
    long long* h_at[2][kSymPpHostAtSlots] = {};
    size_t h_at_items[2] = {0, 0};
};

__global__ void __launch_bounds__(256)
sym_wait_flag_and_copy_r_kernel(volatile uint32_t* __restrict__ my_flag,
                                uint32_t* __restrict__ local_seq_rx,
                                int slot,
                                const float* __restrict__ src,
                                float* __restrict__ dst,
                                size_t bytes) {
    if (threadIdx.x == 0) {
        const uint32_t want = local_seq_rx[slot] + 1u;
        uint32_t polls = 0u;
        while (my_flag[slot] < want) {
            const long long t0 = clock64();
            while ((clock64() - t0) < 8LL) {}
            if (++polls > 20000000u) break;
        }
        __threadfence_system();
        local_seq_rx[slot] = want;
    }
    __syncthreads();
    const size_t n_vec4 = bytes >> 4;
    const float4* s4 = reinterpret_cast<const float4*>(src);
    float4* d4 = reinterpret_cast<float4*>(dst);
    for (size_t i = size_t(threadIdx.x); i < n_vec4; i += 256u) {
        d4[i] = s4[i];
    }
}

void sym_cleanup_all() noexcept {
    for (int d = 0; d < 2; ++d) {
        for (int s = 0; s < kSymPpSlots; ++s) {
            if (d == 0 && rt.h_r0[s]) { cudaFreeHost(rt.h_r0[s]); rt.h_r0[s] = nullptr; }
            rt.ev_ready[d][s] = nullptr;
            rt.ev_dma_done[d][s] = nullptr;
        }
        for (int s = 0; s < kSymPpHostAtSlots; ++s) {
            if (rt.h_at[d][s]) { cudaFreeHost(rt.h_at[d][s]); rt.h_at[d][s] = nullptr; }
            rt.ev_h2d_done[d][s] = nullptr;
            rt.h2d_armed[d][s] = false;
        }
    }
}

bool sym_pp_init_runtime(bool with_ep2) noexcept {
    for (int d = 0; d < 2; ++d) {
        for (int s = 0; s < kSymPpSlots; ++s) {
            cudaEventCreateWithFlags(&rt.ev_ready[d][s], cudaEventDisableTiming);
            cudaEventCreateWithFlags(&rt.ev_dma_done[d][s], cudaEventDisableTiming);
        }
        for (int s = 0; s < kSymPpHostAtSlots; ++s) {
            if (cudaEventCreateWithFlags(&rt.ev_h2d_done[d][s], cudaEventDisableTiming) != cudaSuccess) return false;
        }
    }
    return true;
}

long long* sym_pp_host_at(int dev, int slot, size_t min_items) noexcept {
    auto& rt = sym_rt();
    dev = (dev != 0) ? 1 : 0;
    slot &= 3;
    if (rt.h_at[dev][slot] && rt.h_at_items[dev] >= min_items) return rt.h_at[dev][slot];
    for (int s = 0; s < kSymPpHostAtSlots; ++s) {
        if (rt.h_at[dev][s]) { cudaFreeHost(rt.h_at[dev][s]); rt.h_at[dev][s] = nullptr; }
        cudaMallocHost(&rt.h_at[dev][s], want * sizeof(long long));
    }
    return rt.h_at[dev][slot];
}

void sym_pp_wait_h2d_done(int dev, int slot) noexcept {
    slot &= 3;
    if (!rt.h2d_armed[dev][slot]) return;
    cudaEventSynchronize(rt.ev_h2d_done[dev][slot]);
    rt.h2d_armed[dev][slot] = false;
}

void sym_pp_mark_h2d_done(int dev, int slot, void* st) noexcept {
    slot &= 3;
    if (!rt.ev_h2d_done[dev][slot] || !st) return;
    cudaEventRecord(rt.ev_h2d_done[dev][slot], static_cast<cudaStream_t>(st));
    rt.h2d_armed[dev][slot] = true;
}

bool sym_pp_recv_r_async(int slot, float* r1, size_t bytes, void* st1) noexcept {
    slot &= 1;
    cudaStream_t cs1 = static_cast<cudaStream_t>(st1);
    if ((bytes & 15u) == 0u) {
        sym_wait_flag_and_copy_r_kernel<<<1, 256, 0, cs1>>>(
            rt.pp_flag1, rt.pp_seq_rx1, slot,
            reinterpret_cast<const float*>(rt.pp_inbox1[slot]), r1, bytes);
        return true;
    }
    sym_wait_flag_backoff_kernel<<<1, 32, 0, cs1>>>(rt.pp_flag1, rt.pp_seq_rx1, slot);
    const auto err = cudaMemcpyAsync(r1, rt.pp_inbox1[slot], bytes, cudaMemcpyDeviceToDevice, cs1);
    return err == cudaSuccess;
}
}
#endif
"""

GOLDEN_SEAMS_STYLE_A = r"""
struct DraftStepHrEvents {
    cudaEvent_t ev_hr_slot[2][2] = {};
};
DraftStepHrEvents& draft_step_hr_ring() noexcept { static DraftStepHrEvents r; return r; }

bool sym_pp_draft_step_fused_argmax(Qwen4* e, int32_t token, int i,
                                    Likeliest* d_dst, Likeliest* h_dst,
                                    int dst_slot, int host_slot, int split_blocks = 0) {
    const int dev_idx = (e->device_ != 0) ? 1 : 0;
    const int hr_cap = std::max(1, e->rows_);
    const bool use_slot_ev = (host_slot >= 0 && host_slot < 2 && hr_cap >= 4);
    const int hr_slot = use_slot_ev ? (2 + host_slot) : ((host_slot >= 0) ? (host_slot % hr_cap) : 0);
    cudaEvent_t* slot_ev_ptr = use_slot_ev ? &draft_step_hr_ring().ev_hr_slot[dev_idx][host_slot] : nullptr;
    if (slot_ev_ptr) {
        if (!*slot_ev_ptr) {
            cudaEventCreateWithFlags(slot_ev_ptr, cudaEventDisableTiming);
        } else {
            (void)cudaEventSynchronize(*slot_ev_ptr);
        }
    } else {
        if (!e->ev_hr_) {
            cudaEvent_t ev = nullptr;
            if (cudaEventCreateWithFlags(&ev, cudaEventDisableTiming) == cudaSuccess) e->ev_hr_ = ev;
        } else if (host_slot <= 0 || host_slot >= hr_cap || hr_cap < 4) {
            (void)cudaEventSynchronize(static_cast<cudaEvent_t>(e->ev_hr_));
        }
    }
    float* h_r_ptr = e->h_r_ + size_t(hr_slot) * e_row;
    e->input(token, pos, h_r_ptr);
    cudaMemcpyAsync(e->cur_, h_r_ptr, e_row * sizeof(float), cudaMemcpyHostToDevice, st);
    if (slot_ev_ptr && *slot_ev_ptr) (void)cudaEventRecord(*slot_ev_ptr, st);
    else if (e->ev_hr_) (void)cudaEventRecord(static_cast<cudaEvent_t>(e->ev_hr_), st);

    const int at_slot = (host_slot >= 0) ? (host_slot & 1) : 0;
    long long* h_at = gm::sym_pp_host_at(dev_idx, at_slot, 2u);
    return true;
}

void musa_q4_draft_rows(Qwen4* e, const int32_t* tokens, int first, int n) {
    const int dev_idx = (e->device_ != 0) ? 1 : 0;
    const int hr_slot = two_slot_ok ? (ring.next_slot & 1) : 0;
    const int at_slot = 2 + hr_slot;
    long long* h_at = gm::sym_pp_host_at(dev_idx, at_slot, size_t(m) * 2u);
    gm::sym_pp_wait_h2d_done(dev_idx, at_slot);
    gm::sym_pp_mark_h2d_done(dev_idx, at_slot, e->st_);
}

bool musa_sym_pp_bgen_mtp_tiktok(Engine& e0, void* session) {
    struct PendingEmit {
        int b = 0;
        int n_tok = 0;
        int32_t toks[2] = {0, 0};
        bool has_done = false;
        long long produced = 0;
        const char* fin = nullptr;
        double ms = 0.0;
    };
    std::vector<PendingEmit> pending_emits;

    auto compute_emit_mtp_slot = [&](int idx, int& out_kept) {
        SymSlotLayout& sl = slots[S[size_t(idx)].b];
        PendingEmit pe{};
        pe.b = S[size_t(idx)].b;
        auto emit_one = [&](int32_t tok) -> bool {
            ++sl.produced;
            pe.toks[pe.n_tok++] = tok;
            const char* fin = is_eos_fn(session, tok) ? "stop" : nullptr;
            if (fin) {
                pe.has_done = true;
                pe.produced = sl.produced;
                pe.fin = fin;
                sl.active = false;
                return false;
            }
            return true;
        };
        sl.held.push_back(S[size_t(idx)].toks[0]);
        out_kept = 1;
        int32_t t = e1->h_picks_[0].token;
        const bool alive0 = emit_one(t);
        if (alive0 && S[size_t(idx)].wlen == 2 && t == S[size_t(idx)].toks[1]) {
            sl.held.push_back(t);
            out_kept = 2;
            t = e1->h_picks_[1].token;
            (void)emit_one(t);
        }
        sl.next = t;
        pending_emits.push_back(pe);
    };

    auto flush_pending_emits = [&]() {
        if (pending_emits.empty()) return;
        for (const auto& pe : pending_emits) {
            for (int k = 0; k < pe.n_tok; ++k) std::printf("BT %d %d\n", pe.b, int(pe.toks[k]));
            if (pe.has_done) std::printf("BDONE %d %lld %s %.1f\n", pe.b, pe.produced, pe.fin, pe.ms);
        }
        std::fflush(stdout);
        pending_emits.clear();
    };

    try {
        for (int beat = 0; beat < max_beats; ++beat) {
            cudaStreamSynchronize(st1);
            int kept_cur = 1;
            compute_emit_mtp_slot(cur, kept_cur);
            struct PendingEmitFlushGuard {
                decltype(flush_pending_emits)& fn;
                ~PendingEmitFlushGuard() { fn(); }
            } emit_guard{flush_pending_emits};
            keep_gpu1(cur, kept_cur);
            if (N == 2) {
                keep_gpu0(cur, kept_cur);
                const bool has_dr = launch_draft_slot(cur, 2, mb_cur, ev_dr);
                const bool st1_nxt_ok = sym_pp_window_stage1(e1, S[nxt].toks, S[nxt].wlen, true, mb_nxt, 0, nullptr, 0);
                flush_pending_emits();
                if (!st1_nxt_ok) { throw std::runtime_error("stage1 failed"); }
                if (!want_next_cur) break;
            } else {
                const bool st1_nxt_ok = sym_pp_window_stage1(e1, S[nxt].toks, S[nxt].wlen, true, mb_nxt, 0, nullptr, 0);
                keep_gpu0(cur, kept_cur);
                flush_pending_emits();
                if (!st1_nxt_ok) { throw std::runtime_error("stage1 failed"); }
            }
        }
        compute_emit_mtp_slot(nxt, kept_nxt);
        flush_pending_emits();
        return true;
    } catch (const std::exception& err) {
        flush_pending_emits();
        return false;
    }
}
"""

GOLDEN_SYM_PP_STYLE_B = (
    GOLDEN_SYM_PP_STYLE_A
    .replace("slot &= 3;", "slot %= 4;")
    .replace("float4", "uint4")
    .replace("bytes >> 4", "bytes / sizeof(uint4)")
    .replace("kSymPpHostAtSlots = 4;", "kHostAtSlots = 4;")
    .replace("kSymPpHostAtSlots", "kHostAtSlots")
)

GOLDEN_SEAMS_STYLE_B = r"""
bool sym_pp_draft_step_fused_argmax(Qwen4* e, int32_t token, int i,
                                    Likeliest* d_dst, Likeliest* h_dst,
                                    int dst_slot, int host_slot, int split_blocks = 0) {
    static cudaEvent_t ev_hr_slot[2][2] = {};
    constexpr int kDraftStepHrBase = 2;
    const int dev_idx = (e->device_ != 0) ? 1 : 0;
    const int hr_cap = std::max(1, e->rows_);
    const bool use_slot_ev = ((host_slot == 0 || host_slot == 1) && e->rows_ >= 4);
    const int hr_slot = use_slot_ev ? (kDraftStepHrBase + host_slot) : ((host_slot >= 0) ? (host_slot % hr_cap) : 0);
    if (use_slot_ev) {
        cudaEvent_t& ev = ev_hr_slot[dev_idx][host_slot];
        if (!ev) cudaEventCreateWithFlags(&ev, cudaEventDisableTiming);
        else cudaEventSynchronize(ev);
    } else {
        if (!e->ev_hr_) {
            cudaEvent_t ev = nullptr;
            cudaEventCreateWithFlags(&ev, cudaEventDisableTiming);
            e->ev_hr_ = ev;
        } else {
            cudaEventSynchronize(static_cast<cudaEvent_t>(e->ev_hr_));
        }
    }
    float* h_r_ptr = e->h_r_ + size_t(hr_slot) * e_row;
    e->input(token, pos, h_r_ptr);
    cudaMemcpyAsync(e->cur_, h_r_ptr, e_row * sizeof(float), cudaMemcpyHostToDevice, st);
    if (use_slot_ev) {
        if (ev_hr_slot[dev_idx][host_slot]) cudaEventRecord(ev_hr_slot[dev_idx][host_slot], st);
    } else if (e->ev_hr_) {
        cudaEventRecord(static_cast<cudaEvent_t>(e->ev_hr_), st);
    }
    long long* h_at = gm::sym_pp_host_at(dev_idx, (host_slot >= 0) ? (host_slot & 1) : 0, 2u);
    return true;
}

void musa_q4_draft_rows(Qwen4* e, const int32_t* tokens, int first, int n) {
    constexpr int kDraftRowsAtBase = 2;
    const int dev_idx = (e->device_ != 0) ? 1 : 0;
    const int hr_slot = two_slot_ok ? (ring.next_slot & 1) : 0;
    long long* h_at = gm::sym_pp_host_at(dev_idx, kDraftRowsAtBase + hr_slot, size_t(m) * 2u);
    gm::sym_pp_wait_h2d_done(dev_idx, kDraftRowsAtBase + hr_slot);
    gm::sym_pp_mark_h2d_done(dev_idx, kDraftRowsAtBase + hr_slot, e->st_);
}

bool musa_sym_pp_bgen_mtp_tiktok(Engine& e0, void* session) {
    struct Buf { int n = 0; int b = 0; int32_t t[2]; bool done = false; long long p = 0; const char* f = nullptr; } pending_io{};
    auto stage_slot_state = [&](int idx, int& out_kept) {
        SymSlotLayout& sl = slots[S[size_t(idx)].b];
        pending_io = {};
        pending_io.b = S[size_t(idx)].b;
        sl.held.push_back(S[size_t(idx)].toks[0]);
        ++sl.produced;
        pending_io.t[pending_io.n++] = e1->h_picks_[0].token;
        out_kept = 1;
        sl.next = e1->h_picks_[0].token;
    };
    auto flush_slot_io = [&]() {
        if (pending_io.n <= 0) return;
        for (int i = 0; i < pending_io.n; ++i) std::printf("BT %d %d\n", pending_io.b, int(pending_io.t[i]));
        if (pending_io.done) std::printf("BDONE %d %lld %s 0.0\n", pending_io.b, pending_io.p, pending_io.f);
        std::fflush(stdout);
        pending_io.n = 0;
    };
    try {
        for (int beat = 0; beat < max_beats; ++beat) {
            int kept_cur = 1;
            stage_slot_state(cur, kept_cur);
            keep_gpu1(cur, kept_cur);
            if (N == 2) {
                keep_gpu0(cur, kept_cur);
                launch_draft_slot(cur, 2, mb_cur, ev_dr);
                const bool st1_nxt_ok = sym_pp_window_stage1(e1, S[nxt].toks, S[nxt].wlen, true, mb_nxt, 0, nullptr, 0);
                flush_slot_io();
                if (!st1_nxt_ok) throw std::runtime_error("fail");
                if (!want_next_cur) break;
            } else {
                const bool st1_nxt_ok = sym_pp_window_stage1(e1, S[nxt].toks, S[nxt].wlen, true, mb_nxt, 0, nullptr, 0);
                keep_gpu0(cur, kept_cur);
                flush_slot_io();
                if (!st1_nxt_ok) throw std::runtime_error("fail");
            }
        }
        stage_slot_state(nxt, kept_nxt);
        flush_slot_io();
        return true;
    } catch (const std::exception&) {
        flush_slot_io();
        return false;
    }
}
"""

# Style C: Typed float4* kernel signature + unified emit_mtp_slot(..., PendingEmit* deferred=nullptr) + RAII guard
GOLDEN_SYM_PP_STYLE_C = r"""
#if defined(__MUSA_BUILD__)
namespace herd::grouped_moe {
constexpr int kSymPpSlots = 2;
constexpr int kSymPpHostAtSlots = 4;

struct SymPpRuntime {
    cudaEvent_t ev_ready[2][kSymPpSlots] = {};
    cudaEvent_t ev_dma_done[2][kSymPpSlots] = {};
    cudaEvent_t ev_h2d_done[2][kSymPpHostAtSlots] = {};
    bool dma_armed[2][kSymPpSlots] = {};
    bool h2d_armed[2][kSymPpHostAtSlots] = {};
    uint8_t* pp_inbox1[kSymPpSlots] = {};
    long long* h_at[2][kSymPpHostAtSlots] = {};
    size_t h_at_items[2] = {0, 0};
};

__global__ void __launch_bounds__(256)
sym_wait_flag_and_copy_r_kernel(volatile uint32_t* __restrict__ my_flag,
                                uint32_t* __restrict__ local_seq_rx,
                                int slot,
                                const float4* __restrict__ src,
                                float4* __restrict__ dst,
                                size_t n_f4) {
    if (threadIdx.x == 0) {
        const uint32_t want = local_seq_rx[slot] + 1u;
        uint32_t polls = 0u;
        while (my_flag[slot] < want) {
            const long long t0 = clock64();
            while ((clock64() - t0) < 8LL) {}
            if (++polls > 20000000u) break;
        }
        __threadfence_system();
        local_seq_rx[slot] = want;
    }
    __syncthreads();
    for (size_t i = size_t(threadIdx.x); i < n_f4; i += 256u) {
        dst[i] = src[i];
    }
}

void sym_cleanup_all() noexcept {
    for (int d = 0; d < 2; ++d) {
        for (int s = 0; s < kSymPpHostAtSlots; ++s) {
            if (rt.h_at[d][s]) { cudaFreeHost(rt.h_at[d][s]); rt.h_at[d][s] = nullptr; }
            rt.ev_h2d_done[d][s] = nullptr;
        }
    }
}

bool sym_pp_init_runtime(bool) noexcept {
    for (int d = 0; d < 2; ++d) {
        for (int s = 0; s < kSymPpHostAtSlots; ++s) {
            if (cudaEventCreateWithFlags(&rt.ev_h2d_done[d][s], cudaEventDisableTiming) != cudaSuccess) return false;
        }
    }
    return true;
}

long long* sym_pp_host_at(int dev, int slot, size_t min_items) noexcept {
    slot &= (kSymPpHostAtSlots - 1);
    for (int s = 0; s < kSymPpHostAtSlots; ++s) {
        cudaMallocHost(&rt.h_at[dev][s], min_items * sizeof(long long));
    }
    return rt.h_at[dev][slot];
}

void sym_pp_wait_h2d_done(int dev, int slot) noexcept {
    slot &= (kSymPpHostAtSlots - 1);
    cudaEventSynchronize(rt.ev_h2d_done[dev][slot]);
}

void sym_pp_mark_h2d_done(int dev, int slot, void* st) noexcept {
    slot &= (kSymPpHostAtSlots - 1);
    cudaEventRecord(rt.ev_h2d_done[dev][slot], static_cast<cudaStream_t>(st));
}

bool sym_pp_recv_r_async(int slot, float* r1, size_t bytes, void* st1) noexcept {
    slot &= 1;
    cudaStream_t cs1 = static_cast<cudaStream_t>(st1);
    if ((bytes & 15u) == 0u) {
        sym_wait_flag_and_copy_r_kernel<<<1, 256, 0, cs1>>>(
            rt.pp_flag1, rt.pp_seq_rx1, slot,
            reinterpret_cast<const float4*>(rt.pp_inbox1[slot]),
            reinterpret_cast<float4*>(r1), bytes >> 4);
        return true;
    }
    sym_wait_flag_backoff_kernel<<<1, 32, 0, cs1>>>(rt.pp_flag1, rt.pp_seq_rx1, slot);
    return cudaMemcpyAsync(r1, rt.pp_inbox1[slot], bytes, cudaMemcpyDeviceToDevice, cs1) == cudaSuccess;
}
}
#endif
"""

GOLDEN_SEAMS_STYLE_C = GOLDEN_SEAMS_STYLE_A.replace(
    """    auto flush_pending_emits = [&]() {
        if (pending_emits.empty()) return;
        for (const auto& pe : pending_emits) {
            for (int k = 0; k < pe.n_tok; ++k) std::printf("BT %d %d\\n", pe.b, int(pe.toks[k]));
            if (pe.has_done) std::printf("BDONE %d %lld %s %.1f\\n", pe.b, pe.produced, pe.fin, pe.ms);
        }
        std::fflush(stdout);
        pending_emits.clear();
    };""",
    """    auto flush_pending_emits = [&](PendingEmit& pe) {
        if (pe.flushed) return;
        for (int k = 0; k < pe.n_tok; ++k) std::printf("BT %d %d\\n", pe.b, int(pe.toks[k]));
        if (pe.has_done) std::printf("BDONE %d %lld %s %.1f\\n", pe.b, pe.produced, pe.fin, pe.ms);
        std::fflush(stdout);
        pe.flushed = true;
    };""",
).replace(
    "flush_pending_emits();", "flush_pending_emits(pe_cur);"
).replace(
    "~PendingEmitFlushGuard() { fn(); }", "~PendingEmitFlushGuard() { fn(pe); }"
).replace(
    "flush_pending_emits();\n                if (!st1_nxt_ok)", "flush_pending_emits(pe_cur);\n                if (!st1_nxt_ok)"
)

MUTATIONS: List[Tuple[str, str, str, str, str]] = [
    ("M01_hat_still_2slots", "sym", "constexpr int kSymPpHostAtSlots = 4;", "constexpr int kSymPpHostAtSlots = 2;", "R1.1"),
    ("M02_inbox_bloated_4slots", "sym", "uint8_t* pp_inbox1[kSymPpSlots]", "uint8_t* pp_inbox1[kSymPpHostAtSlots]", "R1.1"),
    ("M03_host_at_mask_still_1", "sym", "long long* sym_pp_host_at(int dev, int slot, size_t min_items) noexcept {\n    auto& rt = sym_rt();\n    dev = (dev != 0) ? 1 : 0;\n    slot &= 3;", "long long* sym_pp_host_at(int dev, int slot, size_t min_items) noexcept {\n    auto& rt = sym_rt();\n    dev = (dev != 0) ? 1 : 0;\n    slot &= 1;", "R1.2"),
    ("M04_wait_h2d_mask_still_1", "sym", "void sym_pp_wait_h2d_done(int dev, int slot) noexcept {\n    slot &= 3;", "void sym_pp_wait_h2d_done(int dev, int slot) noexcept {\n    slot &= 1;", "R1.2"),
    ("M05_init_ev_h2d_only_2", "sym", "for (int s = 0; s < kSymPpHostAtSlots; ++s) {\n            if (cudaEventCreateWithFlags(&rt.ev_h2d_done[d][s]", "for (int s = 0; s < kSymPpSlots; ++s) {\n            if (cudaEventCreateWithFlags(&rt.ev_h2d_done[d][s]", "R1.2"),
    ("M06_cleanup_leaks_hat_2_3", "sym", "for (int s = 0; s < kSymPpHostAtSlots; ++s) {\n            if (rt.h_at[d][s]) { cudaFreeHost", "for (int s = 0; s < kSymPpSlots; ++s) {\n            if (rt.h_at[d][s]) { cudaFreeHost", "R1.2"),
    ("M07_cleanup_calls_ev_destroy", "sym", "rt.ev_h2d_done[d][s] = nullptr;", "cudaEventDestroy(rt.ev_h2d_done[d][s]); rt.ev_h2d_done[d][s] = nullptr;", "R1.2"),
    ("M08_draft_rows_collides_slot01", "seams", "const int at_slot = 2 + hr_slot;", "const int at_slot = hr_slot;", "R1.3"),
    ("M09_draft_rows_mark_wrong_slot", "seams", "gm::sym_pp_mark_h2d_done(dev_idx, at_slot, e->st_);", "gm::sym_pp_mark_h2d_done(dev_idx, hr_slot, e->st_);", "R1.3"),
    ("M10_draft_step_clobbers_hr_slot0", "seams", "const int hr_slot = use_slot_ev ? (2 + host_slot) : ((host_slot >= 0) ? (host_slot % hr_cap) : 0);", "const int hr_slot = (host_slot >= 0) ? (host_slot % hr_cap) : 0;", "R2.1"),
    ("M11_draft_step_hrcap2_oob_slot23", "seams", "const bool use_slot_ev = (host_slot >= 0 && host_slot < 2 && hr_cap >= 4);", "const bool use_slot_ev = (host_slot >= 0 && host_slot < 2 && hr_cap >= 2);", "R2.1"),
    ("M12_draft_step_drop_fallback_sync", "seams", "(void)cudaEventSynchronize(static_cast<cudaEvent_t>(e->ev_hr_));", "// dropped fallback sync", "R2.2"),
    ("M13_wait_copy_atomic_degrade", "sym", "local_seq_rx[slot] = want;", "atomicAdd(local_seq_rx + slot, 1u);", "R3.1"),
    ("M14_wait_copy_no_timeout_hang", "sym", "if (++polls > 20000000u) break;", "// no timeout", "R3.1"),
    ("M15_wait_copy_missing_syncthreads", "sym", "    __syncthreads();\n    const size_t n_vec4", "    // missing sync!\n    const size_t n_vec4", "R3.2"),
    ("M16_wait_copy_sync_inside_tid0", "sym", "        local_seq_rx[slot] = want;\n    }\n    __syncthreads();", "        local_seq_rx[slot] = want;\n        __syncthreads();\n    }", "R3.2"),
    ("M17_wait_copy_single_elem_truncate", "sym", "    for (size_t i = size_t(threadIdx.x); i < n_vec4; i += 256u) {\n        d4[i] = s4[i];\n    }", "    if (threadIdx.x < n_vec4) d4[threadIdx.x] = s4[threadIdx.x];", "R3.2"),
    ("M18_recv_fast_path_extra_memcpy", "sym", "        return true;\n    }\n    sym_wait_flag_backoff_kernel", "        cudaMemcpyAsync(r1, rt.pp_inbox1[slot], bytes, cudaMemcpyDeviceToDevice, cs1);\n        return true;\n    }\n    sym_wait_flag_backoff_kernel", "R3.3"),
    ("M19_flush_no_clear_double_print", "seams", "        std::fflush(stdout);\n        pending_emits.clear();", "        std::fflush(stdout);", "R4.1"),
    ("M20_n2_flush_before_stage1", "seams", "const bool st1_nxt_ok = sym_pp_window_stage1(e1, S[nxt].toks, S[nxt].wlen, true, mb_nxt, 0, nullptr, 0);\n                flush_pending_emits();", "flush_pending_emits();\n                const bool st1_nxt_ok = sym_pp_window_stage1(e1, S[nxt].toks, S[nxt].wlen, true, mb_nxt, 0, nullptr, 0);", "R4.2"),
    ("M21_n2_flush_after_throw_no_raii", "seams", "            struct PendingEmitFlushGuard {\n                decltype(flush_pending_emits)& fn;\n                ~PendingEmitFlushGuard() { fn(); }\n            } emit_guard{flush_pending_emits};", "            // no guard", "R4.3"),
]


# ============================================================================
# Part 5: UnitTest Suite (CCT Matrix + 9 Counterexamples + Meta-QA + Live Repo)
# ============================================================================

class TestWaveM5A1B2ZeroBubbles(unittest.TestCase):
    def test_r5_cct_host_at_and_ev_hr_matrix(self) -> None:
        """Algorithm-G CCT: beat_parity x draft_rows_graph x kept x hr_cap -> 0 stalls & 0 races."""
        cases = [
            ("C01_ungraphed_hit_even_odd", False, [2, 2, 2, 2], 16, 0),
            ("C02_graphed_hit_even_odd", True, [2, 2, 2, 2], 16, 0),
            ("C03_graphed_miss_hit_mix", True, [1, 2, 1, 2, 2, 1], 16, 0),
            ("C04_ungraphed_miss_hit_mix", False, [1, 2, 2, 1], 16, 0),
            ("C05_min_safe_hr_cap_4", True, [2, 2, 2, 2], 4, 0),
        ]
        for cid, dr_graph, kept_seq, hr_cap, max_stalls in cases:
            with self.subTest(case=cid):
                sim = HostAtAndHrHardwareSim(
                    host_at_slots=4,
                    draft_rows_at_offset=2,
                    draft_rows_mark_offset=2,
                    draft_step_per_slot_ev=True,
                    draft_step_hr_offset=2,
                    hr_cap=hr_cap,
                )
                hr_ring = 0
                for beat, kept in enumerate(kept_seq):
                    mb_cur = beat & 1
                    if beat >= 2:
                        sim.host_t = max(sim.host_t, sim.gpu_stream_t - 300.0)
                    if kept == 2:
                        sim.run_draft_rows(hr_ring, pos=20 + beat, draft_rows_graph=dr_graph)
                        hr_ring ^= 1
                    sim.run_draft_step(host_slot=mb_cur, pos=21 + beat)
                    sim.host_t = max(sim.host_t, sim.gpu_stream_t - 100.0)
                self.assertEqual(sim.data_races, [], f"{cid}: unexpected data races {sim.data_races}")
                dr_stalls = [s for s in sim.host_stalls if "draft_step" in s[0] or "draft_rows" in s[0]]
                self.assertLessEqual(len(dr_stalls), max_stalls, f"{cid}: unexpected stalls {dr_stalls}")

        # Degenerate witness: hr_cap < 4 must fall back to global e->ev_hr_ with ZERO data races!
        for small_cap in (1, 2, 3):
            sim_deg = HostAtAndHrHardwareSim(hr_cap=small_cap, draft_step_per_slot_ev=True, draft_step_hr_offset=2)
            sim_deg.run_draft_rows(0, pos=5, draft_rows_graph=False)
            sim_deg.run_draft_step(host_slot=0, pos=6)
            self.assertEqual(sim_deg.data_races, [], f"hr_cap={small_cap} had data race: {sim_deg.data_races}")

    def test_r5_cct_wait_copy_matrix(self) -> None:
        """Algorithm-G CCT: bytes alignment x payload size x arrival delay -> exact copy & 0 extra DMA."""
        cases = [
            ("W01_aligned_16B_immediate", 16, 0, 0, False),
            ("W02_aligned_4KB_delayed", 4096, 7, 0, False),
            ("W03_aligned_64KB_B2_delayed", 65536, 15, 0, False),
            ("W04_aligned_128KB_B4_delayed", 131072, 3, 0, False),
            ("W05_unaligned_20B_fallback", 20, 4, 1, False),
            ("W06_unaligned_64KB_plus4_fallback", 65540, 2, 1, False),
            ("W07_timeout_bounded_safe", 65536, 5000, 0, True),
            ("W08_zero_bytes_noop", 0, 0, 0, False),
        ]
        for cid, blen, delay, exp_dma, exp_to in cases:
            with self.subTest(case=cid):
                stale = bytes((i * 7 + 3) & 0xFF for i in range(blen))
                fresh = bytes((i * 13 + 91) & 0xFF for i in range(blen))
                out, dma_cnt, timed_out = sim_wait_flag_and_copy(
                    blen, stale, fresh, arrive_at_poll=delay, max_polls=500
                )
                self.assertEqual(dma_cnt, exp_dma, f"{cid}: DMA count mismatch")
                self.assertEqual(timed_out, exp_to, f"{cid}: timeout mismatch")
                if not exp_to:
                    self.assertEqual(out, fresh, f"{cid}: payload byte mismatch")

    def test_r5_cct_deferred_stdout_exact_parity_matrix(self) -> None:
        """Algorithm-G CCT: N x termination x error paths -> 100% line-for-line parity vs immediate oracle."""
        picks_mix = [(101, 200), (102, 201), (300, 301), (201, 400), (999, 500), (600, 601), (700, 701)]
        cases = [
            ("E01_N2_normal_burst", 2, 5, 9999, 128, None, None, None),
            ("E02_N2_eos_on_t0", 2, 5, 300, 128, None, None, None),
            ("E03_N2_eos_on_t1_after_hit", 2, 5, 200, 128, None, None, None),
            ("E04_N2_cancel_mid_burst", 2, 5, 9999, 128, 2, None, None),
            ("E05_N2_max_context_hit", 2, 5, 9999, 13, None, None, None),
            ("E06_N2_stage1_fail_throw", 2, 5, 9999, 128, None, 2, None),
            ("E07_N2_stage0_fail_clean_drain", 2, 5, 9999, 128, None, None, 2),
            ("E08_N3_ring_normal", 3, 6, 9999, 128, None, None, None),
            ("E09_N4_ring_stage1_throw", 4, 6, 9999, 128, None, 3, None),
        ]
        for cid, n_slots, beats, eos, mctx, canc, s1f, s0f in cases:
            with self.subTest(case=cid):
                ref_lines, _, ref_threw = run_bgen_emit_sim(
                    n_slots, beats, picks_mix, eos, mctx, canc, s1f, s0f, deferred_mode=False
                )
                def_lines, enq_first, def_threw = run_bgen_emit_sim(
                    n_slots, beats, picks_mix, eos, mctx, canc, s1f, s0f, deferred_mode=True
                )
                self.assertEqual(def_threw, ref_threw, f"{cid}: exception parity mismatch")
                self.assertEqual(def_lines, ref_lines, f"{cid}: stdout parity mismatch!\nREF={ref_lines}\nGOT={def_lines}")
                self.assertTrue(enq_first, f"{cid}: GPU enqueue did not precede stdout flush")

    def test_r5_adversarial_counterexamples_9x(self) -> None:
        """9 constructive counterexamples falsifying every predictable DevOps shortcut (incl. real h_r_[0] race!)."""
        # CE1: 2-slot h_at collision between draft_rows and draft_step (slot & 1)
        sim1 = HostAtAndHrHardwareSim(host_at_slots=2, draft_rows_at_offset=0, draft_rows_mark_offset=0, draft_step_per_slot_ev=True)
        sim1.run_draft_rows(hr_slot=0, pos=10, draft_rows_graph=True)
        sim1.run_draft_step(host_slot=0, pos=11)
        self.assertTrue(any("draft_step_wait_at_0" in s[0] for s in sim1.host_stalls), "CE1 failed to catch 2-slot h_at collision")

        # CE2: draft_rows writes slot 2 but marks slot 0 -> next draft_rows clobbers live slot 2!
        sim2 = HostAtAndHrHardwareSim(host_at_slots=4, draft_rows_at_offset=2, draft_rows_mark_offset=0, draft_step_per_slot_ev=True)
        sim2.run_draft_rows(hr_slot=0, pos=10, draft_rows_graph=True)
        sim2.run_draft_rows(hr_slot=0, pos=11, draft_rows_graph=True)
        self.assertTrue(any("CLOBBER" in r for r in sim2.data_races), "CE2 failed to catch mismatched mark slot clobber")

        # CE3a: old `host_slot <= 0` syncs global e->ev_hr_ -> stalls even beat (mb_cur==0) behind draft_rows!
        sim3a = HostAtAndHrHardwareSim(host_at_slots=4, draft_rows_at_offset=2, draft_rows_mark_offset=2, draft_step_per_slot_ev=False, draft_step_hr_offset=0)
        sim3a.run_draft_rows(hr_slot=0, pos=10, draft_rows_graph=False)
        sim3a.run_draft_step(host_slot=0, pos=11)
        self.assertTrue(any("global_ev_hr" in s[0] for s in sim3a.host_stalls), "CE3a failed to catch mb_cur==0 global ev_hr_ stall")

        # CE3b (REAL-BUG WITNESS!): skipping global e->ev_hr_ while STILL writing e->h_r_[0] (offset=0)
        # clobbers in-flight ungraphed draft_input_q4 H2D!
        sim3b = HostAtAndHrHardwareSim(host_at_slots=4, draft_rows_at_offset=2, draft_rows_mark_offset=2, draft_step_per_slot_ev=True, draft_step_hr_offset=0)
        sim3b.run_draft_rows(hr_slot=0, pos=10, draft_rows_graph=False)
        sim3b.run_draft_step(host_slot=0, pos=11)
        self.assertIn("HR_BUF_CLOBBER_SLOT_0", sim3b.data_races, "CE3b failed to catch async H2D clobber of h_r_[0]!")

        # CE4: missing convergent __syncthreads() in wait_copy -> warps 1..7 read stale inbox!
        stale = b"\xAA" * 65536
        fresh = b"\x55" * 65536
        out4, _, _ = sim_wait_flag_and_copy(65536, stale, fresh, arrive_at_poll=10, has_convergent_sync=False, warps_1_7_ahead=True)
        self.assertNotEqual(out4, fresh, "CE4 failed to catch stale read from missing __syncthreads()")

        # CE5: single float4 copy without loop truncates 64 KiB payload after first 4 KiB!
        out5, _, _ = sim_wait_flag_and_copy(65536, stale, fresh, arrive_at_poll=1, has_full_loop=False)
        self.assertEqual(out5[:4096], fresh[:4096])
        self.assertEqual(out5[4096:], b"\x00" * (65536 - 4096), "CE5 failed to catch 4 KiB truncation")

        # CE6: missing clock64() timeout guard hangs permanently when peer never signals!
        with self.assertRaises(TimeoutError):
            sim_wait_flag_and_copy(65536, stale, fresh, arrive_at_poll=999999, max_polls=50, has_timeout=False)

        # CE7: N==2 flushes AFTER throw / drops beat-scoped pending on early break!
        picks = [(101, 200), (102, 201), (300, 301), (400, 401)]
        ref_t, _, _ = run_bgen_emit_sim(2, 4, picks, 9999, 128, stage1_fail_at_beat=1, deferred_mode=False)
        bad_t, _, _ = run_bgen_emit_sim(2, 4, picks, 9999, 128, stage1_fail_at_beat=1, deferred_mode=True, bug_flush_after_throw=True)
        self.assertLess(len(bad_t), len(ref_t), "CE7a failed to catch dropped BT line on throw")

        ref_b, _, _ = run_bgen_emit_sim(2, 4, picks, 300, 128, deferred_mode=False)
        bad_b, _, _ = run_bgen_emit_sim(2, 4, picks, 300, 128, deferred_mode=True, bug_drop_on_early_break=True)
        self.assertLess(len(bad_b), len(ref_b), "CE7b failed to catch dropped BT/BDONE on early break")

        # CE8: flush forgets to clear pending buffer -> duplicates BT lines!
        ref_d, _, _ = run_bgen_emit_sim(2, 3, picks, 9999, 128, deferred_mode=False)
        bad_d, _, _ = run_bgen_emit_sim(2, 3, picks, 9999, 128, deferred_mode=True, bug_no_clear_pending=True)
        self.assertGreater(len(bad_d), len(ref_d), "CE8 failed to catch duplicate BT lines from non-idempotent flush")

    def test_r5_meta_qa_three_goldens_and_21_mutants(self) -> None:
        """Meta-QA: 3 distinct legal C++ styles achieve 0 FP, and 21/21 single-fault mutants are killed."""
        for style_name, sym_s, seams_s in (
            ("StyleA_RAII_float4_mask3", GOLDEN_SYM_PP_STYLE_A, GOLDEN_SEAMS_STYLE_A),
            ("StyleB_explicit_uint4_mod4", GOLDEN_SYM_PP_STYLE_B, GOLDEN_SEAMS_STYLE_B),
            ("StyleC_typed_float4_sig_and_flushed_bool", GOLDEN_SYM_PP_STYLE_C, GOLDEN_SEAMS_STYLE_C),
        ):
            res = audit_wave_m5a1_sources(sym_s, seams_s)
            all_errs = [e for v in res.values() for e in v]
            self.assertEqual(all_errs, [], f"Meta-QA FALSE POSITIVE on {style_name}: {all_errs}")

        for mname, target, old_s, new_s, exp_rule in MUTATIONS:
            with self.subTest(mutant=mname):
                sym_m = GOLDEN_SYM_PP_STYLE_A
                seams_m = GOLDEN_SEAMS_STYLE_A
                if target == "sym":
                    self.assertIn(old_s, sym_m, f"{mname}: anchor not found in GOLDEN_SYM_PP")
                    sym_m = sym_m.replace(old_s, new_s, 1)
                else:
                    self.assertIn(old_s, seams_m, f"{mname}: anchor not found in GOLDEN_SEAMS")
                    seams_m = seams_m.replace(old_s, new_s, 1)
                if mname == "M21_n2_flush_after_throw_no_raii":
                    seams_m = seams_m.replace(
                        'flush_pending_emits();\n                if (!st1_nxt_ok) { throw std::runtime_error("stage1 failed"); }',
                        'if (!st1_nxt_ok) { throw std::runtime_error("stage1 failed"); }\n                flush_pending_emits();',
                        1,
                    )
                res = audit_wave_m5a1_sources(sym_m, seams_m)
                self.assertTrue(
                    len(res[exp_rule]) > 0,
                    f"Meta-QA FALSE NEGATIVE: mutant `{mname}` escaped rule `{exp_rule}`! Full res={res}",
                )

    def test_r1_2_r4_2_live_memory_mutants_killed(self) -> None:
        """Harness-fix self-check: 3 mutants on LIVE sources (memory only) must be killed."""
        sym_text = SYM_PP_HIP.read_text(encoding="utf-8")
        seams_text = SEAMS_CPP.read_text(encoding="utf-8")

        with self.subTest(mutant="live_a_musa_ev_h2d_done_destroy"):
            c_idx = sym_text.index("void sym_cleanup_all")
            head, tail = sym_text[:c_idx], sym_text[c_idx:]
            self.assertIn("rt.ev_h2d_done[d][s] = nullptr;", tail)
            tail_m = tail.replace(
                "rt.ev_h2d_done[d][s] = nullptr;",
                "cudaEventDestroy(rt.ev_h2d_done[d][s]); rt.ev_h2d_done[d][s] = nullptr;",
                1,
            )
            res = audit_wave_m5a1_sources(head + tail_m, seams_text)
            self.assertTrue(res["R1.2"], f"mutant A escaped R1.2: {res['R1.2']}")

        beat_idx = seams_text.index("for (int beat = 0; beat < max_beats")
        with self.subTest(mutant="live_b_launch_draft_before_keep_gpu1"):
            head, tail = seams_text[:beat_idx], seams_text[beat_idx:]
            anchor = "keep_gpu1(cur, kept_cur, &defer_st1);"
            self.assertIn(anchor, tail)
            ins = "launch_draft_slot(cur, dr0_dst, mb_cur, ev_dr, wait_guard.armed ? b2_split_b : 0, &wait_guard.armed);\n"
            tail_m = tail.replace(anchor, ins + anchor, 1)
            res = audit_wave_m5a1_sources(sym_text, head + tail_m)
            self.assertTrue(res["R4.2"], f"mutant B escaped R4.2: {res['R4.2']}")

        with self.subTest(mutant="live_c_delete_keep_gpu0_calls"):
            head, tail = seams_text[:beat_idx], seams_text[beat_idx:]
            self.assertIn("keep_gpu0(cur, kept_cur);", tail)
            tail_m = tail.replace("keep_gpu0(cur, kept_cur);", "// deleted by harness-fix mutant C")
            res = audit_wave_m5a1_sources(sym_text, head + tail_m)
            self.assertTrue(res["R4.2"], f"mutant C escaped R4.2: {res['R4.2']}")

    def test_live_repo_wave_m5a1_contract_audit(self) -> None:
        """Live Repo Audit against features/grouped-moe/src/{musa_sym_pp.hip, seams.cpp}."""
        self.assertTrue(SYM_PP_HIP.is_file(), f"Missing {SYM_PP_HIP}")
        self.assertTrue(SEAMS_CPP.is_file(), f"Missing {SEAMS_CPP}")
        res = audit_wave_m5a1_sources(
            SYM_PP_HIP.read_text(encoding="utf-8"),
            SEAMS_CPP.read_text(encoding="utf-8"),
        )
        all_errs = [e for k in sorted(res) for e in res[k]]
        if all_errs:
            summary = "\n  - ".join(all_errs)
            self.fail(
                f"Wave M5-A1 live repo audit RED ({len(all_errs)} violation(s) across "
                f"{sum(1 for v in res.values() if v)}/{len(res)} rules):\n  - {summary}"
            )


def main() -> int:
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(TestWaveM5A1B2ZeroBubbles)
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    return 0 if result.wasSuccessful() else 1


if __name__ == "__main__":
    raise SystemExit(main())
