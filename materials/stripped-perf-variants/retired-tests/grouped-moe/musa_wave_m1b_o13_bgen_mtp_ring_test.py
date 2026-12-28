#!/usr/bin/env python3
"""
Wave M1B (O-13) Adversarial TDD RED & Constrained Combinatorial Test (CCT) Suite:
  BGEN B=4/8 --batch-mtp N-Slot Ring Cross-Step Tik-Tok
  + sym_pp_graph_cap >= 24 (env cap >= 64)
  + musa_sym_pp_step4 2-Slot Event replacing full-stream cudaStreamSynchronize

Zero-dependency standalone runner (compatible with pytest and direct python3 execution):
    PYTHONDONTWRITEBYTECODE=1 python3 features/grouped-moe/tests/musa_wave_m1b_o13_bgen_mtp_ring_test.py

Ordered Requirement Vector (N=12 -> physically meaningful subsets of 2^N, error-prone first):
  R1  sym_pp_graph_cap() default >= 24, HERD_MUSA_SYM_GRAPH_CAP allows [0, >=64]
  R2  musa_sym_pp_bgen_mtp_tiktok():
      - R2.a lift active_b.size() != 2 hard cap (accept N >= 2, reject N < 2)
      - R2.b dynamic std::vector<TikMtpSlot> (forbid fixed TikMtpSlot S[2])
      - R2.c zero-bubble N >= 3 steady loop (NO cudaEventSynchronize(ev_dr) when N >= 3;
             keep ev_dr sync when N == 2)
      - R2.d deferred h_picks_[2] harvest AFTER cudaStreamSynchronize(st1) and BEFORE
             next launch_draft_slot(..., 2, ...) (no DraftPickClobberHazard)
      - R2.e Prime generalizes safely to all N slots without exceeding wlogits_rows_ or
             2-slot host_slot bounds
      - R2.f preserved fail-closed guards (env default ON, greedy check, ep2, wlogits_rows_<3,
             step_snap_, sym_batch_mtp_map, seq_has_image, Prime fail win_=0, Clean Drain,
             RAII CleanupGuard, #if defined(__MUSA_BUILD__))
  R3  musa_sym_pp_step4():
      - R3.a NO cudaStreamSynchronize inside `if (i >= 2)` loop branch
      - R3.b local non-static 2-slot cudaEvent_t[2] (forbid static / atexit libmusart crash)
      - R3.c cudaEventCreateWithFlags(..., cudaEventDisableTiming) on device 1
      - R3.d cudaEventRecord on GPU1 stream after stage1 + cudaEventSynchronize(ev[slot])
             in `if (i >= 2)` (never wrong slot^1)
      - R3.e RAII destructor destroys both events on every exit/error path
  R4  Full dual-GPU N-Slot Ring state-machine simulation + hardware hazard detectors
      + 18-row CCT matrix vs single-step Oracle + 6 adversarial counterexamples
      + step4 2-slot event overlap timeline + 15-case Meta-QA mutation self-audit.
"""

from __future__ import annotations

import dataclasses
import importlib
import pathlib
import re
import sys
import tempfile
import unittest
from typing import Dict, List, Optional, Sequence, Set, Tuple

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
SEAMS_CPP = REPO_ROOT / "features" / "grouped-moe" / "src" / "seams.cpp"


# =============================================================================
# 1. C++ Source Parsing & Structural Audit Primitives (DRY, comment-safe)
# =============================================================================

def strip_comments(src: str) -> str:
    """Strip C/C++ line and block comments while preserving string literals and newlines."""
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


def extract_brace_block(src: str, open_pos: int) -> str:
    """Return balanced `{ ... }` block starting at open_pos, ignoring strings/chars."""
    assert src[open_pos] == "{", f"Expected '{{' at {open_pos}"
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
                return src[open_pos : i + 1]
        i += 1
    raise ValueError(f"Unbalanced braces starting at offset {open_pos}")


def extract_paren_expr(src: str, open_pos: int) -> Tuple[str, int]:
    """Return (inner_expr, close_pos) for balanced `(...)` starting at open_pos."""
    assert src[open_pos] == "(", f"Expected '(' at {open_pos}"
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
        if c == "(":
            depth += 1
        elif c == ")":
            depth -= 1
            if depth == 0:
                return src[open_pos + 1 : i], i
        i += 1
    raise ValueError(f"Unbalanced parens starting at offset {open_pos}")


def extract_function_body(clean_src: str, sig_pattern: str) -> Optional[str]:
    """Find function definition matching sig_pattern (skipping forward decls ending in `;`)."""
    for m in re.finditer(sig_pattern, clean_src, re.MULTILINE):
        pos = m.end()
        # Advance past parameter list / qualifiers until `{` or `;`
        while pos < len(clean_src):
            ch = clean_src[pos]
            if ch == "(":
                _, end_p = extract_paren_expr(clean_src, pos)
                pos = end_p + 1
                continue
            if ch == ";":
                break
            if ch == "{":
                return extract_brace_block(clean_src, pos)
            pos += 1
    return None


def local_lambda(body: str, name: str) -> str:
    decl = re.search(rf"\bauto\s+{name}\s*=\s*\[[^\]]*\]\s*(?:\([^)]*\)\s*)?{{", body)
    if not decl:
        raise ValueError(f"missing local lambda: {name}")
    return extract_brace_block(body, decl.end() - 1)


def expand_native_waits(body: str) -> str:
    """Use the real local callback at each wait site, not its name as a fence."""
    call = re.compile(r"\bwait_native_draft\s*\(\s*\)\s*;")
    if not call.search(body):
        return body
    wrapper = local_lambda(body, "wait_native_draft")
    return call.sub(lambda _: wrapper, body)


def find_enclosing_if_conditions(block: str, target_pos: int) -> List[str]:
    """Return all `if (<cond>)` expressions whose controlled statement/block covers target_pos."""
    conds: List[str] = []
    for m in re.finditer(r"\bif\s*\(", block):
        if m.start() >= target_pos:
            break
        open_p = m.end() - 1
        try:
            cond_expr, close_p = extract_paren_expr(block, open_p)
        except ValueError:
            continue
        j = close_p + 1
        while j < len(block) and block[j].isspace():
            j += 1
        if j >= len(block):
            continue
        if block[j] == "{":
            try:
                body = extract_brace_block(block, j)
            except ValueError:
                continue
            end_pos = j + len(body)
        else:
            semi = block.find(";", j)
            end_pos = (semi + 1) if semi != -1 else len(block)
        if j <= target_pos < end_pos:
            conds.append(cond_expr)
    return conds


def cond_gates_n_eq_2(conds: Sequence[str], scope_text: str) -> bool:
    """Check whether enclosing if-conditions restrict execution to N == 2 (not N >= 3)."""
    direct_pat = re.compile(
        r"(?:\b[A-Za-z_]\w*(?:\.size\(\))?\s*(?:==|<=)\s*2\b|\b2\s*(?:==|>=)\s*[A-Za-z_]\w*(?:\.size\(\))?\b)"
    )
    # Also allow pure comparison bool flags like `const bool is_two = (n_slots == 2);`,
    # but NEVER treat a function call / ternary expression like `launch_draft_slot(..., (N==2)?ev:nullptr)`
    # as an N==2 guard!
    bool_flags: Set[str] = set()
    for m in re.finditer(r"\bbool\s+([A-Za-z_]\w*)\s*=\s*([^;]+);", scope_text):
        fname, rhs = m.group(1), m.group(2)
        if "?" in rhs:
            continue
        # Strip benign `.size()` calls before checking for general function calls
        rhs_no_size = re.sub(r"\.size\s*\(\s*\)", "", rhs)
        if re.search(r"\b[A-Za-z_]\w*\s*\(", rhs_no_size):
            continue
        if direct_pat.search(rhs):
            bool_flags.add(fname)
    for c in conds:
        if direct_pat.search(c):
            return True
        for fl in bool_flags:
            if re.search(rf"(?<!\!)\b{re.escape(fl)}\b", c):
                return True
    return False


# =============================================================================
# 2. Source Audit Engine (R1 + R2 + R3) returning tagged violation list
# =============================================================================

def audit_r1_graph_cap(clean_src: str) -> List[Tuple[str, str]]:
    """Audit R1: sym_pp_graph_cap() default >= 24 and env upper cap >= 64."""
    errs: List[Tuple[str, str]] = []
    body = extract_function_body(clean_src, r"\bint\s+sym_pp_graph_cap\s*\(")
    if body is None:
        return [("R1_FUNC_MISSING", "sym_pp_graph_cap() definition not found")]

    if "HERD_MUSA_SYM_GRAPH_CAP" not in body:
        errs.append(("R1_ENV_MISSING", "sym_pp_graph_cap() missing HERD_MUSA_SYM_GRAPH_CAP"))

    # Default return literal (integer return statement)
    int_returns = [int(m.group(1)) for m in re.finditer(r"\breturn\s+(\d+)\s*;", body)]
    if not int_returns or max(int_returns) < 24:
        errs.append((
            "R1_DEFAULT_LT_24",
            f"sym_pp_graph_cap() default return {int_returns!r} < 24 (O-13 requires >= 24)",
        ))

    # Upper bound check on env var `n`: look for `<= K` or `< K` (or `std::min`)
    upper_vals: List[int] = []
    for m in re.finditer(r"\b\w+\s*<=\s*(\d+)\b", body):
        upper_vals.append(int(m.group(1)))
    for m in re.finditer(r"\b\w+\s*<\s*(\d+)\b", body):
        upper_vals.append(int(m.group(1)) - 1)
    if not upper_vals or max(upper_vals) < 64:
        errs.append((
            "R1_ENV_CAP_LT_64",
            f"sym_pp_graph_cap() env upper cap {upper_vals!r} < 64 (O-13 requires >= 64)",
        ))

    # Lower bound check: must still allow 0 (disable) and reject negatives
    if not re.search(r"\b\w+\s*>=\s*0\b", body):
        errs.append(("R1_ENV_LOWER_BOUND", "sym_pp_graph_cap() missing >= 0 lower bound check"))
    return errs


def audit_r2_bgen_mtp_ring(clean_src: str) -> List[Tuple[str, str]]:
    """Audit R2: musa_sym_pp_bgen_mtp_tiktok N-Slot Ring + zero-bubble + preserved guards."""
    errs: List[Tuple[str, str]] = []
    fn_pos = re.search(r"\bbool\s+musa_sym_pp_bgen_mtp_tiktok\s*\(", clean_src)
    body = extract_function_body(clean_src, r"\bbool\s+musa_sym_pp_bgen_mtp_tiktok\s*\(")
    if body is None or fn_pos is None:
        return [("R2_FUNC_MISSING", "musa_sym_pp_bgen_mtp_tiktok() definition not found")]

    body = expand_native_waits(body)

    # MUSA build guard wrapping tiktok
    prefix = clean_src[: fn_pos.start()]
    if len(re.findall(r"#\s*if[^\n]*__MUSA_BUILD__", prefix)) == 0:
        errs.append(("R2_MUSA_GUARD_MISSING", "musa_sym_pp_bgen_mtp_tiktok not under __MUSA_BUILD__"))

    # R2.a: Must NOT reject active_b.size() != 2; must reject < 2
    if re.search(r"active_b\.size\(\)\s*!=\s*2\b", body):
        errs.append(("R2_HARDCODED_NE2", "active_b.size() != 2 hard cap still blocks B>=3"))
    if not re.search(r"(?:active_b\.size\(\)|\b\w+)\s*<\s*2\b", body):
        errs.append(("R2_MISSING_LT2_GUARD", "missing < 2 lower bound guard on active_b count"))

    # R2.b: Dynamic std::vector<TikMtpSlot>, forbid fixed TikMtpSlot S[2]
    if re.search(r"\bTikMtpSlot\s+\w+\s*\[\s*2\s*\]", body):
        errs.append(("R2_FIXED_ARRAY_S2", "fixed TikMtpSlot S[2] cannot hold B=4/8 slots"))
    if not re.search(r"std::vector\s*<\s*TikMtpSlot\s*>", body):
        errs.append(("R2_NO_VECTOR_SLOTS", "missing std::vector<TikMtpSlot> dynamic slot storage"))

    # Locate steady loop: the `for` / `while` loop containing `sym_pp_window_stage1` and `launch_draft_slot`
    steady_loop: Optional[str] = None
    steady_start = -1
    for m in re.finditer(r"\b(?:for|while)\s*\(", body):
        _, close_p = extract_paren_expr(body, m.end() - 1)
        j = close_p + 1
        while j < len(body) and body[j].isspace():
            j += 1
        if j < len(body) and body[j] == "{":
            blk = extract_brace_block(body, j)
            if "launch_draft_slot" in blk and "emit_mtp_slot" in blk:
                steady_loop = blk
                steady_start = m.start()
                break

    if steady_loop is None:
        errs.append(("R2_STEADY_LOOP_MISSING", "steady ring loop with launch_draft_slot+emit_mtp_slot missing"))
    else:
        # R2.c: cudaEventSynchronize(ev_dr) must exist (for N==2) AND be strictly gated to N==2
        ev_syncs = list(re.finditer(r"\bcudaEventSynchronize\s*\(\s*(\w+)\s*\)", steady_loop))
        if not any(call.group(1) == "ev_dr" for call in ev_syncs):
            errs.append(("R2_N2_EVDR_SYNC_MISSING", "missing cudaEventSynchronize(ev_dr) for N==2 path"))
        else:
            scope_for_flags = body[:steady_start] + "\n" + steady_loop
            for m in ev_syncs:
                conds = find_enclosing_if_conditions(steady_loop, m.start())
                if not cond_gates_n_eq_2(conds, scope_for_flags):
                    errs.append((
                        "R2_N3_EVDR_BUBBLE",
                        f"cudaEventSynchronize({m.group(1)}) not gated to N==2 (enclosing conds={conds!r})",
                    ))
                    break

        # R2.d: Deferred h_picks_[2] harvest must happen AFTER cudaStreamSynchronize(st1)
        #       and BEFORE next launch_draft_slot(..., 2, ...) to avoid DraftPickClobberHazard.
        m_sync = re.search(r"\bcudaStreamSynchronize\s*\(", steady_loop)
        m_draft = re.search(r"\blaunch_draft_slot\s*\(", steady_loop)
        if not m_sync or not m_draft:
            errs.append(("R2_LOOP_SYNC_OR_DRAFT_MISSING", "steady loop missing st1 sync or launch_draft_slot"))
        else:
            between = steady_loop[m_sync.end() : m_draft.start()]
            # Must read h_picks_[2] (draft slot) between st1 sync and next draft launch
            has_deferred_harvest = bool(
                re.search(r"h_picks_\s*\[\s*2\s*\]", between)
                or re.search(r"h_picks_\s*\+\s*2\b", between)
            )
            if not has_deferred_harvest:
                errs.append((
                    "R2_MISSING_DEFERRED_HARVEST",
                    "N>=3 steady loop must harvest h_picks_[2] after st1 sync and BEFORE next launch_draft_slot",
                ))

        # R2.e: Prime region (before steady loop) must generalize beyond hardcoded 2-slot only
        #       and MUST NOT pass raw loop variable `i` as unbounded dst_off (`launch_draft_slot(i, i, ...)`)
        prime_part = body[:steady_start]
        if re.search(r"\blaunch_draft_slot\s*\(\s*([A-Za-z_]\w*)\s*,\s*\1\s*,", prime_part):
            errs.append((
                "R2_PRIME_UNBOUNDED_DST_OFF",
                "Prime passes raw slot index as dst_off (overflows wlogits_rows_==3 when N>=4)",
            ))
        # Check Prime handles N slots via loop (not only hardcoded 0 and 1 without loop)
        prime_has_loop_draft = False
        for m in re.finditer(r"\bfor\s*\(", prime_part):
            _, cp = extract_paren_expr(prime_part, m.end() - 1)
            j = cp + 1
            while j < len(prime_part) and prime_part[j].isspace():
                j += 1
            if j < len(prime_part) and prime_part[j] == "{":
                pblk = extract_brace_block(prime_part, j)
                if "launch_draft_slot" in pblk:
                    prime_has_loop_draft = True
                    # If loop reuses bounded dst_off/host_slot, ensure st1 sync inside or batching
                    if "cudaStreamSynchronize" not in pblk:
                        errs.append((
                            "R2_PRIME_LOOP_NO_SYNC",
                            "Prime multi-slot draft loop lacks cudaStreamSynchronize (host_slot/h_picks_ overwrite)",
                        ))
                    break
        if not prime_has_loop_draft:
            errs.append((
                "R2_PRIME_NOT_GENERALIZED",
                "Prime phase only drafts hardcoded slots 0..1 instead of generalizing across N slots",
            ))

    # Check per-seq seq_has_image: must guard e0.image_at with e0.bound_ inside lambda,
    # and forbid unbound e0.image_at( anywhere outside the seq_has_image lambda body.
    seq_img_ok = False
    m_seq_img = re.search(r"auto\s+seq_has_image\s*=\s*\[[^\]]*\]\s*\([^)]*\)[^{]*\{", body)
    if m_seq_img:
        lam_start = m_seq_img.end() - 1
        lam_blk = extract_brace_block(body, lam_start)
        outside = body[:lam_start] + body[lam_start + len(lam_blk) :]
        if "e0.bound_" in lam_blk and "seq_has_image(" in outside and "e0.image_at(" not in outside:
            seq_img_ok = True
    elif "seq_has_image(" in body and "e0.image_at(" not in body:
        seq_img_ok = True

    # R2.f: Preserved fail-closed invariants (table-driven)
    preserved_checks: Sequence[Tuple[str, bool, str]] = (
        (
            "R2_GUARD_ENV_DEFAULT_ON",
            bool(re.search(r"HERD_MUSA_BGEN_MTP_TIKTOK", clean_src))
            and not bool(re.search(
                r"HERD_MUSA_BGEN_MTP_TIKTOK[\s\S]{0,160}return\s+v\s*&&\s*v\[0\]\s*==\s*'1'",
                clean_src,
            )),
            "HERD_MUSA_BGEN_MTP_TIKTOK must stay default ON (opt-out ='0')",
        ),
        (
            "R2_GUARD_EP2",
            "sym_ep2_is_ready()" in body,
            "missing sym_ep2_is_ready() exclusion",
        ),
        (
            "R2_GUARD_WLOGITS_LT3",
            bool(re.search(r"wlogits_rows_\s*<\s*3", body)),
            "missing wlogits_rows_ < 3 guard",
        ),
        (
            "R2_GUARD_STEP_SNAP",
            "step_snap_" in body and "rec_n_" in body,
            "missing rec_n_ > 0 / step_snap_ GDN rollback guard",
        ),
        (
            "R2_GUARD_BATCH_MTP_MAP",
            "sym_batch_mtp_map()" in body,
            "missing sym_batch_mtp_map().empty() exclusion",
        ),
        (
            "R2_GUARD_SEQ_HAS_IMAGE",
            seq_img_ok,
            "must use per-seq seq_has_image (e0.bound_-guarded) and forbid unbound e0.image_at(",
        ),
        (
            "R2_GUARD_CLEANUP_RAII",
            "CleanupGuard" in body and "cudaEventDestroy" in body,
            "missing RAII CleanupGuard with cudaEventDestroy",
        ),
        (
            "R2_GUARD_PRIME_FAIL_RESET_WIN",
            bool(re.search(r"e0\.win_\s*=\s*0", body)),
            "missing e0.win_ = 0 reset on Prime/drain failure",
        ),
        (
            "R2_GUARD_CLEAN_DRAIN",
            body.count("emit_mtp_slot") >= 3
            and body.count("keep_gpu1") >= 3
            and body.count("keep_gpu0") >= 3,
            "missing Clean Drain (emit_mtp_slot + keep_gpu1 + keep_gpu0 outside steady loop)",
        ),
    )
    for tag, ok, msg in preserved_checks:
        if not ok:
            errs.append((tag, msg))

    # Caller musa_sym_pp_bgen_step must still enforce greedy check before delegating
    step_body = extract_function_body(clean_src, r"\bbool\s+musa_sym_pp_bgen_step\s*\(")
    if step_body is None:
        errs.append(("R2_CALLER_MISSING", "musa_sym_pp_bgen_step() not found"))
    else:
        m_call = re.search(r"musa_sym_pp_bgen_mtp_tiktok\s*\(", step_body)
        m_greedy = re.search(r"!\s*sym_slot_greedy\s*\(", step_body)
        if not m_call or not m_greedy or m_greedy.start() > m_call.start():
            errs.append((
                "R2_GUARD_GREEDY_BEFORE_DELEGATE",
                "musa_sym_pp_bgen_step must enforce !sym_slot_greedy before calling musa_sym_pp_bgen_mtp_tiktok",
            ))
    return errs


def audit_r3_step4_2slot_event(clean_src: str) -> List[Tuple[str, str]]:
    """Audit R3: musa_sym_pp_step4 replaces `if (i >= 2)` cudaStreamSynchronize with local RAII 2-slot events."""
    errs: List[Tuple[str, str]] = []
    body = extract_function_body(clean_src, r"\b(?:void|bool)\s+musa_sym_pp_step4\s*\(")
    if body is None:
        return [("R3_FUNC_MISSING", "musa_sym_pp_step4() definition not found")]

    # Locate main `for (int i = 0; i < n; ++i)` loop
    main_loop: Optional[str] = None
    for m in re.finditer(r"\bfor\s*\(\s*int\s+(\w+)\s*=\s*0\s*;\s*\1\s*<\s*\w+\s*;\s*\+\+\1\s*\)", body):
        open_p = body.find("(", m.start())
        _, cp = extract_paren_expr(body, open_p)
        j = cp + 1
        while j < len(body) and body[j].isspace():
            j += 1
        if j < len(body) and body[j] == "{":
            blk = extract_brace_block(body, j)
            if "sym_pp_window_stage1" in blk:
                main_loop = blk
                break

    if main_loop is None:
        return [("R3_MAIN_LOOP_MISSING", "musa_sym_pp_step4 main loop with stage1 not found")]

    # Extract `if (i >= 2)` block(s) inside main_loop
    ge2_blocks: List[str] = []
    for m in re.finditer(r"\bif\s*\(\s*\w+\s*>=\s*2\s*\)", main_loop):
        j = m.end()
        while j < len(main_loop) and main_loop[j].isspace():
            j += 1
        if j < len(main_loop) and main_loop[j] == "{":
            ge2_blocks.append(extract_brace_block(main_loop, j))
        else:
            semi = main_loop.find(";", j)
            ge2_blocks.append(main_loop[j : (semi + 1 if semi != -1 else len(main_loop))])

    if not ge2_blocks:
        errs.append(("R3_GE2_BRANCH_MISSING", "musa_sym_pp_step4 missing `if (i >= 2)` branch"))
    else:
        ge2_joined = "\n".join(ge2_blocks)
        has_ev_sync = bool(re.search(r"\bcudaEventSynchronize\s*\(", ge2_joined))
        if not has_ev_sync:
            errs.append((
                "R3_NO_EVENT_SYNC_IN_GE2",
                "musa_sym_pp_step4 `if (i >= 2)` missing cudaEventSynchronize(ev[slot])",
            ))
        # Allow cudaStreamSynchronize ONLY inside an explicit `else` fallback when an event failed to create;
        # forbid unconditional or primary-path cudaStreamSynchronize inside `if (i >= 2)`!
        if "cudaStreamSynchronize" in ge2_joined:
            # Strip `else { ... }` / `else ...;` fallback blocks that follow an `if (...) { ... cudaEventSynchronize ... }`
            primary_ge2 = ge2_joined
            for m_else in list(re.finditer(r"\belse\b", primary_ge2))[::-1]:
                before_else = primary_ge2[: m_else.start()]
                if "cudaEventSynchronize" not in before_else:
                    continue
                j = m_else.end()
                while j < len(primary_ge2) and primary_ge2[j].isspace():
                    j += 1
                if j < len(primary_ge2) and primary_ge2[j] == "{":
                    eblk = extract_brace_block(primary_ge2, j)
                    primary_ge2 = primary_ge2[: m_else.start()] + primary_ge2[j + len(eblk) :]
                else:
                    semi = primary_ge2.find(";", j)
                    end_e = (semi + 1) if semi != -1 else len(primary_ge2)
                    primary_ge2 = primary_ge2[: m_else.start()] + primary_ge2[end_e:]
            if "cudaStreamSynchronize" in primary_ge2 or not has_ev_sync:
                errs.append((
                    "R3_STREAM_SYNC_IN_GE2",
                    "musa_sym_pp_step4 `if (i >= 2)` still blocks full GPU1 stream with cudaStreamSynchronize",
                ))
        # Catch wrong-slot bug (waiting on slot^1 or 1-slot instead of slot)
        if re.search(r"\bcudaEventSynchronize\s*\([^)]*(?:\^\s*1|1\s*-\s*\w+)", ge2_joined):
            errs.append((
                "R3_WRONG_SLOT_EVENT_WAIT",
                "musa_sym_pp_step4 waits on opposite slot (slot^1 / 1-slot) instead of reused `slot`",
            ))

    # Forbid static cudaEvent_t (atexit crash on mtgpu 5.2.0 / libmusart)
    if re.search(r"\bstatic\b[^;\n]*\bcudaEvent_t\b", body):
        errs.append((
            "R3_STATIC_EVENT_FORBIDDEN",
            "static cudaEvent_t in musa_sym_pp_step4 risks atexit SIGSEGV on mtgpu/libmusart",
        ))

    # Require local 2-slot cudaEvent_t array
    if not re.search(r"\bcudaEvent_t\s+\w+\s*\[\s*2\s*\]", body):
        errs.append((
            "R3_NO_2SLOT_EVENT_ARRAY",
            "musa_sym_pp_step4 missing local `cudaEvent_t <name>[2]` array",
        ))

    # Require cudaEventCreateWithFlags(..., cudaEventDisableTiming)
    if not re.search(r"\bcudaEventCreateWithFlags\s*\([^;]*cudaEventDisableTiming", body):
        errs.append((
            "R3_NO_DISABLE_TIMING_CREATE",
            "musa_sym_pp_step4 missing cudaEventCreateWithFlags(..., cudaEventDisableTiming)",
        ))

    # Require cudaEventRecord inside main_loop AFTER sym_pp_window_stage1
    m_st1 = re.search(r"sym_pp_window_stage1\s*\(", main_loop)
    m_rec = re.search(r"\bcudaEventRecord\s*\(", main_loop)
    if not m_rec or (m_st1 and m_rec.start() < m_st1.start()):
        errs.append((
            "R3_NO_EVENT_RECORD_AFTER_STAGE1",
            "musa_sym_pp_step4 missing cudaEventRecord(ev[slot], st1) after sym_pp_window_stage1",
        ))

    # Require RAII destructor calling cudaEventDestroy
    has_raii_destroy = False
    for m in re.finditer(r"~\s*\w+\s*\(\s*\)\s*(?:noexcept\s*)?\{", body):
        dtor_blk = extract_brace_block(body, m.end() - 1)
        if "cudaEventDestroy" in dtor_blk:
            has_raii_destroy = True
            break
    if not has_raii_destroy:
        errs.append((
            "R3_NO_RAII_EVENT_DESTROY",
            "musa_sym_pp_step4 missing RAII destructor calling cudaEventDestroy on all exit paths",
        ))

    return errs


def audit_all_wave_m1b_o13(raw_src: str) -> List[Tuple[str, str]]:
    clean = strip_comments(raw_src)
    return (
        audit_r1_graph_cap(clean)
        + audit_r2_bgen_mtp_ring(clean)
        + audit_r3_step4_2slot_event(clean)
    )


# =============================================================================
# 3. Dual-GPU N-Slot Ring Tik-Tok + MTP Hardware-Hazard State-Machine Simulator
# =============================================================================

class HardwareHazardError(RuntimeError):
    """Raised immediately upon any dual-GPU pipeline / mailbox / scratch hazard."""


class MailboxOverwriteHazard(HardwareHazardError):
    pass


class DraftPickClobberHazard(HardwareHazardError):
    pass


class UnsyncedDraftReadHazard(HardwareHazardError):
    pass


class HostAtSlotCollisionHazard(HardwareHazardError):
    pass


class PickSlotCollisionHazard(HardwareHazardError):
    pass


class BoundsOverflowHazard(HardwareHazardError):
    pass


class PosDesyncHazard(HardwareHazardError):
    pass


class GdnStateDriftHazard(HardwareHazardError):
    pass


class SlotBufferOverlapHazard(HardwareHazardError):
    pass


EOS_TOK = 2


def deterministic_gdn_step(state: int, pos: int, tok: int, gpu_id: int) -> int:
    """Nonlinear stateful GDN recurrence sensitive to exact (state, pos, tok)."""
    return ((state * 1315423911) ^ ((pos + 17) * 2654435761) ^ ((tok + 31) * 40503) ^ (gpu_id * 0x9E37)) & 0xFFFFFFFF


def oracle_next_token(seq_id: int, gdn0: int, gdn1: int, pos: int, tok_in: int,
                      eos_at_produced: Optional[int], produced_so_far: int) -> int:
    """Exact target model greedy argmax given synchronized (gdn0, gdn1, pos, tok_in)."""
    if eos_at_produced is not None and produced_so_far == eos_at_produced:
        return EOS_TOK
    h = ((gdn0 ^ (gdn1 << 1)) + seq_id * 97 + pos * 31 + tok_in * 13) & 0x7FFFFFFF
    return 10 + (h % 997)


@dataclasses.dataclass
class SeqSpec:
    seq_id: int
    prompt_len: int
    init_tok: int
    max_new: int
    max_context: int
    eos_at: Optional[int] = None          # 0-based produced index that emits EOS
    cancel_at_produced: Optional[int] = None
    draft_mode: str = "accept"            # "accept", "reject", "alt", "unguessed", "accept_then_reject"


@dataclasses.dataclass
class SeqRuntime:
    spec: SeqSpec
    pos: int
    gdn0: int
    gdn1: int
    next_tok: int
    produced: int = 0
    done: bool = False
    stop_reason: str = ""
    emitted: List[int] = dataclasses.field(default_factory=list)
    bdone_count: int = 0


def make_runtime(spec: SeqSpec) -> SeqRuntime:
    seed0 = (0xA5A50000 + spec.seq_id * 7919) & 0xFFFFFFFF
    seed1 = (0x5A5A0000 + spec.seq_id * 6271) & 0xFFFFFFFF
    return SeqRuntime(
        spec=spec,
        pos=spec.prompt_len,
        gdn0=seed0,
        gdn1=seed1,
        next_tok=spec.init_tok,
    )


def run_sequential_oracle(specs: Sequence[SeqSpec], max_total_steps: int = 500) -> List[SeqRuntime]:
    """Ground-truth single-token non-speculative oracle."""
    rts = [make_runtime(s) for s in specs]
    for _ in range(max_total_steps):
        any_active = False
        for rt in rts:
            if rt.done:
                continue
            any_active = True
            if rt.spec.cancel_at_produced is not None and rt.produced >= rt.spec.cancel_at_produced:
                rt.done = True
                rt.stop_reason = "cancel"
                rt.bdone_count += 1
                continue
            if rt.produced >= rt.spec.max_new:
                rt.done = True
                rt.stop_reason = "length"
                rt.bdone_count += 1
                continue
            if rt.pos >= rt.spec.max_context:
                rt.done = True
                rt.stop_reason = "context"
                rt.bdone_count += 1
                continue
            rt.gdn0 = deterministic_gdn_step(rt.gdn0, rt.pos, rt.next_tok, 0)
            rt.gdn1 = deterministic_gdn_step(rt.gdn1, rt.pos, rt.next_tok, 1)
            tok = oracle_next_token(
                rt.spec.seq_id, rt.gdn0, rt.gdn1, rt.pos, rt.next_tok,
                rt.spec.eos_at, rt.produced,
            )
            rt.pos += 1
            rt.emitted.append(tok)
            rt.produced += 1
            rt.next_tok = tok
            if tok == EOS_TOK:
                rt.done = True
                rt.stop_reason = "eos"
                rt.bdone_count += 1
            elif rt.produced >= rt.spec.max_new:
                rt.done = True
                rt.stop_reason = "length"
                rt.bdone_count += 1
            elif rt.pos >= rt.spec.max_context:
                rt.done = True
                rt.stop_reason = "context"
                rt.bdone_count += 1
        if not any_active:
            break
    return rts


@dataclasses.dataclass
class FaultInject:
    """Deliberate bug switches for adversarial counterexample verification."""
    overwrite_mailbox: bool = False
    clobber_draft_before_harvest: bool = False
    force_ev_dr_sync_on_n3: bool = False
    skip_clean_drain: bool = False
    skip_gdn_rollback: bool = False
    stage0_fail_on_beat: Optional[int] = None
    prime_stage1_fail: bool = False


class DualGpuRingSimulator:
    """Faithful 2-GPU N-Slot Ring Tik-Tok + MTP simulator with strict hardware hazard detectors."""

    def __init__(self, specs: Sequence[SeqSpec], wlogits_rows: int = 3,
                 host_slots: int = 2, faults: Optional[FaultInject] = None):
        self.rts = [make_runtime(s) for s in specs]
        self.wlogits_rows = wlogits_rows
        self.host_slots = host_slots
        self.faults = faults or FaultInject()

        # Per-GPU explicit state (must stay in lockstep across bursts/drains)
        self.e0_pos = [rt.pos for rt in self.rts]
        self.e1_pos = [rt.pos for rt in self.rts]
        self.e0_gdn = [rt.gdn0 for rt in self.rts]
        self.e1_gdn = [rt.gdn1 for rt in self.rts]
        self.e0_win = 0
        self.e1_win = 0

        # Hardware buffers with strict hazard tracking
        # mailbox[mb]: None or dict(slot_idx, wlen, toks, gdn0_after, snap0)
        self.mailbox: List[Optional[Dict]] = [None, None]
        self.host_at_busy: List[bool] = [False] * host_slots

        # h_picks_[0..wlogits_rows-1]: track pending-on-st1 vs ready-unread vs free
        self.picks_state: List[str] = ["free"] * wlogits_rows
        self.picks_val: List[Optional[int]] = [None] * wlogits_rows
        self.st1_queue: List[Tuple[str, Dict]] = []
        self.ev_dr_recorded = False
        self.ev_dr_pending_val: Optional[int] = None

        # Telemetry
        self.ev_dr_syncs = 0
        self.beats_run = 0
        self.draft_attempts = 0
        self.draft_accepts = 0
        self.ring_calls = 0

    def _can_guess_next(self, idx: int) -> bool:
        rt = self.rts[idx]
        if rt.done:
            return False
        if rt.spec.cancel_at_produced is not None and rt.produced >= rt.spec.cancel_at_produced:
            return False
        if rt.produced + 1 >= rt.spec.max_new:
            return False
        if self.e1_pos[idx] + 2 > rt.spec.max_context:
            return False
        return True

    def _compute_draft_tok(self, idx: int, attempt_no: int) -> Optional[int]:
        rt = self.rts[idx]
        mode = rt.spec.draft_mode
        if mode == "unguessed" and attempt_no == 0:
            return None
        # Compute oracle's real t0 from current committed (e0_gdn, e1_gdn, pos, next_tok)
        g0 = deterministic_gdn_step(self.e0_gdn[idx], self.e1_pos[idx], rt.next_tok, 0)
        g1 = deterministic_gdn_step(self.e1_gdn[idx], self.e1_pos[idx], rt.next_tok, 1)
        true_t0 = oracle_next_token(
            rt.spec.seq_id, g0, g1, self.e1_pos[idx], rt.next_tok,
            rt.spec.eos_at, rt.produced,
        )
        if mode == "accept":
            return true_t0
        if mode == "reject":
            return (true_t0 + 7) % 997 + 10
        if mode == "alt":
            return true_t0 if (attempt_no % 2 == 0) else ((true_t0 + 11) % 997 + 10)
        if mode == "accept_then_reject":
            return true_t0 if attempt_no < 2 else ((true_t0 + 13) % 997 + 10)
        return true_t0

    def _launch_draft(self, idx: int, dst_off: int, host_slot: int,
                      attempt_no: int, record_ev_dr: bool) -> bool:
        if dst_off < 0 or dst_off >= self.wlogits_rows:
            raise BoundsOverflowHazard(f"draft dst_off={dst_off} >= wlogits_rows={self.wlogits_rows}")
        if host_slot < 0 or host_slot >= self.host_slots:
            raise BoundsOverflowHazard(f"draft host_slot={host_slot} >= host_slots={self.host_slots}")
        if not self._can_guess_next(idx):
            return False
        if self.host_at_busy[host_slot]:
            raise HostAtSlotCollisionHazard(f"host_slot={host_slot} overwritten before st1 consumed it")
        if self.picks_state[dst_off] in ("pending", "ready_unread"):
            raise DraftPickClobberHazard(
                f"h_picks_[{dst_off}] overwritten while state={self.picks_state[dst_off]} (unharvested draft!)"
            )
        dtok = self._compute_draft_tok(idx, attempt_no)
        if dtok is None:
            return False
        self.draft_attempts += 1
        self.host_at_busy[host_slot] = True
        self.picks_state[dst_off] = "pending"
        self.st1_queue.append(("draft", {
            "idx": idx, "dst_off": dst_off, "host_slot": host_slot,
            "val": dtok, "record_ev_dr": record_ev_dr,
        }))
        return True

    def _stage0(self, idx: int, mb: int, toks: List[int]) -> bool:
        if self.mailbox[mb] is not None:
            raise MailboxOverwriteHazard(
                f"GPU0 overwrote mailbox[{mb}] before GPU1 consumed slot={self.mailbox[mb]['idx']}"
            )
        snap0 = self.e0_gdn[idx]
        cur_g0 = snap0
        g0_after: List[int] = []
        for k, t in enumerate(toks):
            cur_g0 = deterministic_gdn_step(cur_g0, self.e0_pos[idx] + k, t, 0)
            g0_after.append(cur_g0)
        self.e0_gdn[idx] = cur_g0
        self.e0_win = len(toks)
        self.mailbox[mb] = {
            "idx": idx,
            "wlen": len(toks),
            "toks": list(toks),
            "snap0": snap0,
            "g0_after": g0_after,
        }
        return True

    def _stage1_enqueue(self, idx: int, mb: int) -> bool:
        pkg = self.mailbox[mb]
        if pkg is None or pkg["idx"] != idx:
            raise MailboxOverwriteHazard(f"GPU1 stage1 expected idx={idx} in mailbox[{mb}], got {pkg}")
        if self.picks_state[0] != "free" or (pkg["wlen"] > 1 and self.picks_state[1] != "free"):
            raise PickSlotCollisionHazard("stage1 overwrote unread verify h_picks_[0..1]")
        self.picks_state[0] = "pending"
        if pkg["wlen"] > 1:
            self.picks_state[1] = "pending"
        self.st1_queue.append(("stage1", {"idx": idx, "mb": mb, "pkg": pkg}))
        return True

    def _sync_ev_dr(self) -> int:
        self.ev_dr_syncs += 1
        # Flush only up to the draft op that recorded ev_dr (leaves subsequent stage1 in flight)
        remaining = []
        found = False
        val: Optional[int] = None
        for op, payload in self.st1_queue:
            if not found:
                if op == "draft":
                    self.host_at_busy[payload["host_slot"]] = False
                    self.picks_val[payload["dst_off"]] = payload["val"]
                    self.picks_state[payload["dst_off"]] = "ready_unread"
                    if payload["record_ev_dr"]:
                        found = True
                        val = payload["val"]
                else:
                    raise HardwareHazardError("Unexpected stage1 before ev_dr in st1 queue")
            else:
                remaining.append((op, payload))
        self.st1_queue = remaining
        assert found and val is not None, "ev_dr synced without being recorded"
        self.picks_state[2] = "free"
        return val

    def _sync_st1(self) -> Dict[int, Dict]:
        """Drain all queued ops on GPU1 stream (both pending draft and stage1)."""
        stage1_results: Dict[int, Dict] = {}
        for op, payload in self.st1_queue:
            if op == "draft":
                self.host_at_busy[payload["host_slot"]] = False
                self.picks_val[payload["dst_off"]] = payload["val"]
                self.picks_state[payload["dst_off"]] = "ready_unread"
            elif op == "stage1":
                idx = payload["idx"]
                mb = payload["mb"]
                pkg = payload["pkg"]
                # GPU1 consumes mailbox[mb]
                self.mailbox[mb] = None
                snap1 = self.e1_gdn[idx]
                rt = self.rts[idx]
                cur_g1 = snap1
                preds: List[int] = []
                g1_after: List[int] = []
                for k, t in enumerate(pkg["toks"]):
                    cur_g1 = deterministic_gdn_step(cur_g1, self.e1_pos[idx] + k, t, 1)
                    g1_after.append(cur_g1)
                    p = oracle_next_token(
                        rt.spec.seq_id, pkg["g0_after"][k], cur_g1,
                        self.e1_pos[idx] + k, t, rt.spec.eos_at, rt.produced + k,
                    )
                    preds.append(p)
                self.e1_gdn[idx] = cur_g1
                self.e1_win = pkg["wlen"]
                for k, p in enumerate(preds):
                    self.picks_val[k] = p
                    self.picks_state[k] = "ready_unread"
                stage1_results[idx] = {
                    "pkg": pkg, "snap1": snap1, "g1_after": g1_after, "preds": preds,
                }
        self.st1_queue.clear()
        return stage1_results

    def _harvest_pick(self, dst_off: int) -> int:
        if self.picks_state[dst_off] != "ready_unread":
            raise UnsyncedDraftReadHazard(
                f"Tried to harvest h_picks_[{dst_off}] in state={self.picks_state[dst_off]}"
            )
        val = self.picks_val[dst_off]
        assert val is not None
        self.picks_state[dst_off] = "free"
        return val

    def _emit_and_keep_gpu1(self, idx: int, res: Dict) -> Tuple[int, bool, Dict]:
        """Emit 1 or 2 tokens from h_picks_[0..1] and update GPU1 state (exact match to seams.cpp)."""
        rt = self.rts[idx]
        pkg = res["pkg"]
        wlen = pkg["wlen"]
        t0 = self._harvest_pick(0)
        t1 = self._harvest_pick(1) if wlen > 1 else -1

        def push_tok(tok: int) -> bool:
            rt.emitted.append(tok)
            rt.produced += 1
            rt.next_tok = tok
            if tok == EOS_TOK:
                rt.done = True
                rt.stop_reason = "eos"
                rt.bdone_count += 1
                return True
            if rt.produced >= rt.spec.max_new:
                rt.done = True
                rt.stop_reason = "length"
                rt.bdone_count += 1
                return True
            if self.e1_pos[idx] + 1 >= rt.spec.max_context:
                rt.done = True
                rt.stop_reason = "context"
                rt.bdone_count += 1
                return True
            return False

        # First token always emitted
        stopped = push_tok(t0)
        kept = 1
        if not stopped and wlen > 1 and t0 == pkg["toks"][1]:
            # Check max_context after first token (+1 -> +2)
            self.draft_accepts += 1
            # For push_tok check, temporarily compare against e1_pos + 2
            rt.emitted.append(t1)
            rt.produced += 1
            rt.next_tok = t1
            kept = 2
            if t1 == EOS_TOK:
                rt.done = True
                rt.stop_reason = "eos"
                rt.bdone_count += 1
                stopped = True
            elif rt.produced >= rt.spec.max_new:
                rt.done = True
                rt.stop_reason = "length"
                rt.bdone_count += 1
                stopped = True
            elif self.e1_pos[idx] + 2 >= rt.spec.max_context:
                rt.done = True
                rt.stop_reason = "context"
                rt.bdone_count += 1
                stopped = True

        # keep_gpu1: rollback GDN if kept < wlen
        if kept < wlen and not self.faults.skip_gdn_rollback:
            self.e1_gdn[idx] = res["g1_after"][kept - 1]
        self.e1_pos[idx] += kept
        self.e1_win = 0
        return kept, stopped, pkg

    def _keep_gpu0(self, idx: int, kept: int, pkg: Dict) -> None:
        if kept < pkg["wlen"] and not self.faults.skip_gdn_rollback:
            self.e0_gdn[idx] = pkg["g0_after"][kept - 1]
        self.e0_pos[idx] += kept
        self.e0_win = 0

    def run_ring_burst(self, active_indices: List[int], burst: int = 64) -> bool:
        """Execute one musa_sym_pp_bgen_mtp_tiktok() burst over N = len(active_indices) >= 2 slots."""
        n = len(active_indices)
        if n < 2:
            return False
        self.ring_calls += 1

        # Pre-check cancel/done before entering ring (matches bgen_step outer filter)
        for idx in active_indices:
            rt = self.rts[idx]
            if rt.spec.cancel_at_produced is not None and rt.produced >= rt.spec.cancel_at_produced:
                rt.done = True
                rt.stop_reason = "cancel"
                rt.bdone_count += 1
                return False

        # Per-slot draft table
        has_draft = [False] * n
        draft_tok = [0] * n
        attempts = [0] * n

        # --- PRIME: safely draft all N slots in 2-slot batches respecting wlogits_rows_ & host_slots ---
        batch_cap = min(self.host_slots, max(1, self.wlogits_rows - 1))
        pos_i = 0
        while pos_i < n:
            launched: List[Tuple[int, int]] = []
            for lane in range(batch_cap):
                if pos_i + lane >= n:
                    break
                si = pos_i + lane
                idx = active_indices[si]
                ok = self._launch_draft(idx, dst_off=lane, host_slot=lane,
                                        attempt_no=attempts[si], record_ev_dr=False)
                attempts[si] += 1
                if ok:
                    launched.append((si, lane))
            if launched:
                self._sync_st1()
                for si, lane in launched:
                    draft_tok[si] = self._harvest_pick(lane)
                    has_draft[si] = True
            pos_i += batch_cap

        def make_toks(si: int) -> List[int]:
            rt = self.rts[active_indices[si]]
            return [rt.next_tok, draft_tok[si]] if has_draft[si] else [rt.next_tok]

        # Prime GPU0 stage0(S[0], mb=0) -> GPU1 stage1(S[0], mb=0) + GPU0 stage0(S[1], mb=1)
        s0_toks = make_toks(0)
        self._stage0(active_indices[0], mb=0, toks=s0_toks)

        if self.faults.prime_stage1_fail:
            # Rollback snap0, clear mailbox and e0_win
            pkg0 = self.mailbox[0]
            assert pkg0 is not None
            self.e0_gdn[active_indices[0]] = pkg0["snap0"]
            self.e0_win = 0
            self.mailbox[0] = None
            return False

        self._stage1_enqueue(active_indices[0], mb=0)
        s1_toks = make_toks(1)
        self._stage0(active_indices[1], mb=1, toks=s1_toks)

        cur_si = 0
        nxt_si = 1
        mb_cur = 0
        mb_nxt = 1
        pending_draft_si: Optional[int] = None

        # --- STEADY N-SLOT RING LOOP ---
        for beat in range(burst):
            self.beats_run += 1
            cur_idx = active_indices[cur_si]
            nxt_idx = active_indices[nxt_si]

            # 1. Sync st1: finishes stage1(cur) AND (for N>=3) previous beat's draft(pending_draft_si)
            res_map = self._sync_st1()

            # 2. Deferred harvest of h_picks_[2] BEFORE launching next draft (critical for N>=3!)
            if pending_draft_si is not None and not self.faults.clobber_draft_before_harvest:
                draft_tok[pending_draft_si] = self._harvest_pick(2)
                has_draft[pending_draft_si] = True
                pending_draft_si = None

            # 3. Emit cur + keep_gpu1(cur)
            kept_cur, stopped_cur, pkg_cur = self._emit_and_keep_gpu1(cur_idx, res_map[cur_idx])

            # Check cancel on any active slot
            any_cancel = any(
                self.rts[active_indices[k]].spec.cancel_at_produced is not None
                and self.rts[active_indices[k]].produced >= self.rts[active_indices[k]].spec.cancel_at_produced
                for k in range(n)
            )

            # Should we break to Clean Drain?
            if stopped_cur or any_cancel or (beat + 1 >= burst):
                # Commit GPU0 for cur, then Drain in-flight nxt on GPU1
                if not self.faults.skip_clean_drain:
                    self._keep_gpu0(cur_idx, kept_cur, pkg_cur)
                # Discard any unread draft in picks_state[2] if clobber fault wasn't active
                if self.picks_state[2] == "ready_unread":
                    self.picks_state[2] = "free"
                if not self.faults.skip_clean_drain:
                    self._stage1_enqueue(nxt_idx, mb=mb_nxt)
                    dres = self._sync_st1()
                    kept_nxt, _, pkg_nxt = self._emit_and_keep_gpu1(nxt_idx, dres[nxt_idx])
                    self._keep_gpu0(nxt_idx, kept_nxt, pkg_nxt)
                return True

            # 4. Launch draft for cur into dst_off=2 (only record ev_dr if N==2 or fault injected)
            need_ev_dr = (n == 2) or self.faults.force_ev_dr_sync_on_n3
            # Reset cur's has_draft before attempting new draft (avoid stale draft bug!)
            has_draft[cur_si] = False
            launched = self._launch_draft(
                cur_idx, dst_off=2, host_slot=mb_cur,
                attempt_no=attempts[cur_si], record_ev_dr=need_ev_dr,
            )
            attempts[cur_si] += 1

            # Fault injection: reading h_picks_[2] AFTER launching new draft triggers DraftPickClobberHazard
            if pending_draft_si is not None and self.faults.clobber_draft_before_harvest:
                draft_tok[pending_draft_si] = self._harvest_pick(2)
                pending_draft_si = None

            # 5. Enqueue stage1(nxt, mb_nxt) on GPU1 immediately (pipelined behind draft(cur))
            self._stage1_enqueue(nxt_idx, mb=mb_nxt)

            # 6. Sync ev_dr ONLY when N == 2 (zero-bubble for N >= 3!)
            if need_ev_dr:
                if launched:
                    draft_tok[cur_si] = self._sync_ev_dr()
                    has_draft[cur_si] = True
            else:
                pending_draft_si = cur_si if launched else None

            # 7. GPU0: keep_gpu0(cur) and launch stage0(next_g0) on freed mailbox mb_cur
            self._keep_gpu0(cur_idx, kept_cur, pkg_cur)
            next_g0_si = (nxt_si + 1) % n
            next_g0_idx = active_indices[next_g0_si]
            target_mb = mb_nxt if self.faults.overwrite_mailbox else mb_cur

            if self.faults.stage0_fail_on_beat is not None and beat == self.faults.stage0_fail_on_beat:
                # Simulate stage0(next_g0) failure: must Clean Drain in-flight nxt on GPU1 & keep e0_win==0!
                dres = self._sync_st1()
                if pending_draft_si is not None and self.picks_state[2] == "ready_unread":
                    self.picks_state[2] = "free"
                    pending_draft_si = None
                kept_nxt, _, pkg_nxt = self._emit_and_keep_gpu1(nxt_idx, dres[nxt_idx])
                self._keep_gpu0(nxt_idx, kept_nxt, pkg_nxt)
                self.e0_win = 0
                return True

            self._stage0(next_g0_idx, mb=target_mb, toks=make_toks(next_g0_si))

            # Advance ring pointers & flip double-buffered mailbox
            cur_si = nxt_si
            nxt_si = next_g0_si
            mb_cur, mb_nxt = mb_nxt, mb_cur

        return True

    def run_full_bgen_lifecycle(self, burst: int = 64, max_rounds: int = 200) -> None:
        """Drive complete BGEN lifecycle: Ring Tik-Tok while >=2 active, single-step tail for 1 active."""
        for _ in range(max_rounds):
            # Mark any newly cancelled slots
            for idx, rt in enumerate(self.rts):
                if not rt.done and rt.spec.cancel_at_produced is not None and rt.produced >= rt.spec.cancel_at_produced:
                    rt.done = True
                    rt.stop_reason = "cancel"
                    rt.bdone_count += 1
            active = [i for i, rt in enumerate(self.rts) if not rt.done]
            if not active:
                break
            if len(active) >= 2:
                ok = self.run_ring_burst(active, burst=burst)
                # Verify GPU0/GPU1 strict invariants after every ring burst exit!
                self._assert_sync_invariants()
                if not ok:
                    # Fallback single step for all active slots
                    self._single_step_fallback(active)
            else:
                self._single_step_fallback(active)
            self._assert_sync_invariants()

    def _single_step_fallback(self, active: List[int]) -> None:
        for idx in active:
            rt = self.rts[idx]
            if rt.done:
                continue
            self._stage0(idx, mb=0, toks=[rt.next_tok])
            self._stage1_enqueue(idx, mb=0)
            res = self._sync_st1()
            kept, _, pkg = self._emit_and_keep_gpu1(idx, res[idx])
            self._keep_gpu0(idx, kept, pkg)

    def _assert_sync_invariants(self) -> None:
        if self.e0_win != 0 or self.e1_win != 0:
            raise PosDesyncHazard(f"Non-zero residual win_: e0={self.e0_win}, e1={self.e1_win}")
        if any(m is not None for m in self.mailbox):
            raise MailboxOverwriteHazard(f"Leaked unconsumed mailbox entries: {self.mailbox}")
        for i in range(len(self.rts)):
            if self.e0_pos[i] != self.e1_pos[i]:
                raise PosDesyncHazard(f"seq {i}: e0.pos_={self.e0_pos[i]} != e1.pos_={self.e1_pos[i]}")
            if self.e0_gdn[i] != self.e1_gdn[i] and False:  # separate per-GPU seeds; check vs oracle
                pass


def simulate_step4_timeline(n_reqs: int, mode: str = "2slot_event") -> Tuple[float, int]:
    """
    Timeline simulator for musa_sym_pp_step4 (each stage0=1.0ms on GPU0, stage1=1.0ms on GPU1).
    Modes:
      - "stream_sync": legacy `if (i >= 2) cudaStreamSynchronize(e1->st_)` (serializes i with i-1)
      - "2slot_event": O-13 `if (i >= 2) cudaEventSynchronize(ev[slot])` (overlaps i with i-1!)
      - "wrong_slot":  buggy `ev[slot ^ 1]` on FIFO st1 (waits on later i-1 -> degenerates to stream_sync!)
      - "no_sync":     omitted wait in `if (i >= 2)` (raises SlotBufferOverlapHazard!)
    Returns (total_makespan_ms, overlapped_pairs).
    """
    g0_free = 0.0
    g1_free = 0.0
    slot_g1_done: List[float] = [0.0, 0.0]
    host_t = 0.0
    overlaps = 0
    for i in range(n_reqs):
        slot = i & 1
        if i >= 2:
            if mode == "stream_sync":
                host_t = max(host_t, g1_free)
            elif mode == "2slot_event":
                host_t = max(host_t, slot_g1_done[slot])
            elif mode == "wrong_slot":
                host_t = max(host_t, slot_g1_done[slot ^ 1])
            elif mode == "no_sync":
                pass
            if host_t < slot_g1_done[slot]:
                raise SlotBufferOverlapHazard(
                    f"req {i} reused slot {slot} at t={host_t:.1f} before GPU1 finished it at t={slot_g1_done[slot]:.1f}"
                )
        # GPU0 executes stage0(i, slot)
        s0_start = max(host_t, g0_free)
        if s0_start < g1_free:
            overlaps += 1
        s0_end = s0_start + 1.0
        g0_free = s0_end
        # GPU1 executes stage1(i, slot) after stage0 completes and GPU1 is free
        s1_start = max(s0_end, g1_free)
        s1_end = s1_start + 1.0
        g1_free = s1_end
        slot_g1_done[slot] = s1_end
    return g1_free, overlaps


# =============================================================================
# 4. Golden Synthetic C++ Fixture & Meta-QA Targeted Negative Mutations
# =============================================================================

GOLDEN_SEAMS_FIXTURE = r"""
#if defined(__MUSA_BUILD__)
static int sym_pp_graph_cap() noexcept {
    static const int cap = [] {
        if (const char* v = std::getenv("HERD_MUSA_SYM_GRAPH_CAP")) {
            const int n = std::atoi(v);
            if (n >= 0 && n <= 64) return n;
        }
        return 24;
    }();
    return cap;
}

static bool musa_bgen_mtp_tiktok_enabled() noexcept {
    static const bool on = [] {
        const char* v = std::getenv("HERD_MUSA_BGEN_MTP_TIKTOK");
        return !(v && v[0] == '0');
    }();
    return on;
}

bool musa_sym_pp_step4(strata::poly::Engine& e0, int n) {
    int prev_dev = 0;
    cudaGetDevice(&prev_dev);
    cudaSetDevice(1);
    cudaEvent_t ev_slot_done[2] = {nullptr, nullptr};
    for (int s = 0; s < 2; ++s) {
        if (cudaEventCreateWithFlags(&ev_slot_done[s], cudaEventDisableTiming) != cudaSuccess) {
            for (int k = 0; k < s; ++k) (void)cudaEventDestroy(ev_slot_done[k]);
            cudaSetDevice(prev_dev);
            return false;
        }
    }
    struct Step4EvGuard {
        cudaEvent_t* ev;
        int pdev;
        ~Step4EvGuard() {
            cudaSetDevice(1);
            for (int s = 0; s < 2; ++s) {
                if (ev[s]) (void)cudaEventDestroy(ev[s]);
            }
            cudaSetDevice(pdev);
        }
    } ev_guard{ev_slot_done, prev_dev};

    for (int i = 0; i < n; ++i) {
        const int slot = i & 1;
        if (i >= 2) {
            cudaSetDevice(1);
            (void)cudaEventSynchronize(ev_slot_done[slot]);
        }
        if (!sym_pp_window_stage1(e1, slot)) return false;
        cudaSetDevice(1);
        (void)cudaEventRecord(ev_slot_done[slot], static_cast<cudaStream_t>(e1->st_));
    }
    cudaSetDevice(1);
    (void)cudaStreamSynchronize(static_cast<cudaStream_t>(e1->st_));
    return true;
}

bool musa_sym_pp_bgen_mtp_tiktok(strata::poly::Engine& e0, const std::vector<int>& active_b, int burst) {
    if (!musa_bgen_mtp_tiktok_enabled()) return false;
    if (active_b.size() < 2) return false;
    if (sym_ep2_is_ready()) return false;
    if (e1->wlogits_rows_ < 3) return false;
    if (!sym_batch_mtp_map().empty()) return false;
    if (e0.rec_n_ > 0 && !e0.step_snap_) return false;

    const int n_slots = static_cast<int>(active_b.size());
    std::vector<TikMtpSlot> S(n_slots);
    auto seq_has_image = [&](int s, int64_t row) noexcept -> bool {
        if (s == e0.bound_) return e0.image_at(row) != nullptr;
        return false;
    };
    for (int i = 0; i < n_slots; ++i) {
        if (seq_has_image(S[i].seq, 0)) return false;
    }

    cudaEvent_t ev_dr = nullptr;
    (void)cudaEventCreateWithFlags(&ev_dr, cudaEventDisableTiming);
    struct CleanupGuard {
        cudaEvent_t ev;
        ~CleanupGuard() {
            cudaSetDevice(1);
            if (ev) (void)cudaEventDestroy(ev);
        }
    } cg{ev_dr};

    auto launch_draft_slot = [&](int idx, int dst_off, int host_slot, cudaEvent_t ev) -> bool {
        return true;
    };
    auto emit_mtp_slot = [&](int idx) -> bool { return false; };
    auto keep_gpu1 = [&](int idx, int kept) {};
    auto keep_gpu0 = [&](int idx, int kept) {};

    // Prime all N slots in 2-slot batches respecting wlogits_rows_ and host_slot
    for (int base = 0; base < n_slots; base += 2) {
        const int cnt = std::min(2, n_slots - base);
        for (int lane = 0; lane < cnt; ++lane) {
            (void)launch_draft_slot(base + lane, lane, lane, nullptr);
        }
        (void)cudaStreamSynchronize(st1);
        for (int lane = 0; lane < cnt; ++lane) {
            S[base + lane].draft_tok = e1->h_picks_[lane].token;
        }
    }

    if (!sym_pp_window_stage1(e1, 0)) {
        e0.win_ = 0;
        return false;
    }

    int cur = 0, nxt = 1, mb_cur = 0, mb_nxt = 1;
    int pending_draft = -1;
    for (int beat = 0; beat < burst; ++beat) {
        (void)cudaStreamSynchronize(st1);
        if (pending_draft >= 0) {
            S[pending_draft].draft_tok = e1->h_picks_[2].token;
            pending_draft = -1;
        }
        bool stopped = emit_mtp_slot(cur);
        keep_gpu1(cur, 1);
        if (stopped) {
            keep_gpu0(cur, 1);
            break;
        }
        const bool launched = launch_draft_slot(cur, 2, mb_cur, (n_slots == 2) ? ev_dr : nullptr);
        (void)sym_pp_window_stage1(e1, mb_nxt);
        if (n_slots == 2) {
            if (launched) {
                (void)cudaEventSynchronize(ev_dr);
                S[cur].draft_tok = e1->h_picks_[2].token;
            }
        } else {
            pending_draft = launched ? cur : -1;
        }
        keep_gpu0(cur, 1);
        cur = nxt;
        nxt = (nxt + 1) % n_slots;
        std::swap(mb_cur, mb_nxt);
    }

    // Clean Drain
    (void)cudaStreamSynchronize(st1);
    (void)emit_mtp_slot(nxt);
    keep_gpu1(nxt, 1);
    keep_gpu0(nxt, 1);
    (void)cudaStreamSynchronize(st0);
    return true;
}

bool musa_sym_pp_bgen_step(strata::poly::Engine& e0) {
    bool all_greedy = true;
    if (!sym_slot_greedy(slot)) all_greedy = false;
    if (all_greedy && musa_sym_pp_bgen_mtp_tiktok(e0, active_b, 64)) return true;
    return false;
}
#endif
"""


# =============================================================================
# 5. Test Cases: R1/R2/R3 Live Source Audit, R4 CCT Matrix, Counterexamples, Meta-QA
# =============================================================================

class TestWaveM1BO13SourceAudit(unittest.TestCase):
    """Live source audit against features/grouped-moe/src/seams.cpp (TDD RED on HEAD)."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.raw_src = SEAMS_CPP.read_text(encoding="utf-8")
        cls.clean_src = strip_comments(cls.raw_src)

    def test_r1_sym_pp_graph_cap_contract(self) -> None:
        errs = audit_r1_graph_cap(self.clean_src)
        self.assertEqual(errs, [], f"R1 graph_cap violations: {errs}")

    def test_r2_bgen_mtp_n_slot_ring_contract(self) -> None:
        errs = audit_r2_bgen_mtp_ring(self.clean_src)
        self.assertEqual(errs, [], f"R2 N-Slot Ring violations: {errs}")

    def test_r3_step4_2slot_event_contract(self) -> None:
        errs = audit_r3_step4_2slot_event(self.clean_src)
        self.assertEqual(errs, [], f"R3 step4 2-slot event violations: {errs}")


    def test_native_pick_publication_at_event_not_stream_completion(self) -> None:
        """Run the actual wait and pick consumers at every profiling level."""
        name = 'musa_wave_m3_o13b_packed_tiktok_test'
        packed = importlib.import_module(f'.{name}', __package__) if __package__ else importlib.import_module(name)
        controller = extract_function_body(self.clean_src, r'\bbool\s+musa_sym_pp_bgen_mtp_tiktok\s*\(')
        self.assertIsNotNone(controller)
        program = packed.PACKED_COMPLETION_WITNESS.split('@PROFILE_INCLUDE@', 1)[0] + '@PROFILE_INCLUDE@\n'
        program += 'static void bgen_check_cuda(cudaError_t rc, const char* operation) ' + extract_function_body(
            self.clean_src, r'\bvoid\s+bgen_check_cuda\s*\(')
        program += r'''
        namespace bp = bgen_prof;
        int main(int argc, char** argv) {
            mode = argv[1];
            bp::BgenBurstProfile prof("b2_g1", 2, bp::level(), false);
            auto beat = prof.steady_beat();
            Stream stream{1};
            Event event;
            auto ev_dr = &event;
            struct Pick { int token = poison; };
            struct Engine { Pick h_picks_[5]; } gpu;
            auto* e1 = &gpu;
            const std::string_view scenario = mode;
            const bool single = scenario.substr(0, 6) == "single";
            const int dr0_dst = scenario == "single" || scenario == "single-fail" ? 2 : 3;
            const int kDr1Dst = 4;
            if (scenario == "single-fail") mode = "first-wait";
            int g_next = -1, g_next2 = -1;
            bool row0_preloaded = false;
            int e0 = 0, mb_cur = 0;
            struct { int next = 11; } sl_cur;
            auto sym_pp_preload_stage0_row0 = [&](int*, int, int) { return waits == 0; };
            auto stage0_with_profile = [&](auto&& launch) @STAGE0@;
            auto wait_native_draft = [&] @WAIT@;
            for (bool ok : {false, true}) {
                int calls = 0;
                require(stage0_with_profile([&]{ ++calls; return ok; }) == ok && calls == 1,
                        "verification failure or success was not forwarded exactly once");
            }
            for (int step = 0; step < (single ? 1 : 2); ++step) {
                const bool has_dr = single, has_dr0 = !single && step == 0, has_dr1 = step == 1;
                const int slot = step ? kDr1Dst : dr0_dst;
                stream.jobs.emplace_back([&, slot]{ gpu.h_picks_[slot].token = 100 + slot; });
                draft_kind = step ? "second" : "first";
                cudaSetDevice(1);
                require(cudaEventRecord(ev_dr, &stream) == cudaSuccess, "event record failed");
                bool later = false;
                stream.jobs.emplace_back([&]{ later = true; });
                cudaSetDevice(0);
                bool error = false;
                try {
                    @READS@
                } catch (const std::runtime_error&) { error = true; }
                bool must_fail = mode == (step ? "second-wait" : "first-wait");
                require(error == must_fail && waits == step + 1 && !later, "incorrect completion fence");
                require((step ? g_next2 : g_next) == (must_fail ? -1 : 100 + slot), "read stale draft");
                if (must_fail) break;
                stream.finish(stream.jobs.size());
            }
        }
        '''
        m_native_n2 = re.search(r'\belse\s+if\s*\(\s*N\s*==\s*2\s*\)\s*\{', controller)
        native_scope = extract_brace_block(controller, m_native_n2.end() - 1) if m_native_n2 else controller
        consumers = []
        for flag in ('has_dr', 'has_dr0', 'has_dr1'):
            match = re.search(rf'\bif\s*\(\s*{flag}\s*\)\s*\{{', native_scope)
            self.assertIsNotNone(match, flag)
            consumers.append(match[0][:-1] + extract_brace_block(native_scope, match.end() - 1))
        program = (program.replace('@STAGE0@', local_lambda(controller, 'stage0_with_profile'))
                   .replace('@WAIT@', local_lambda(controller, 'wait_native_draft'))
                   .replace('@READS@', '\n'.join(consumers)))
        with tempfile.TemporaryDirectory() as work:
            exe = packed.bgen_witness(self, work, 'native-wait', program)
            for level in (None, '1', '2'):
                for case in ('single', 'single-fail', 'single-wide', 'pair', 'first-wait', 'second-wait'):
                    with self.subTest(level=level, case=case):
                        run = packed.run_bgen_witness(exe, case, level)
                        self.assertEqual(run.returncode, 0, run.stderr)


class TestWaveM1BO13RingCCTSimulation(unittest.TestCase):
    """R4: Compact Table-Driven 2^N CCT State-Machine Matrix vs Single-Step Reference Oracle."""

    # (case_id, specs, burst, wlogits_rows, faults, expect_zero_ev_dr)
    CCT_MATRIX: Sequence[Tuple[str, List[SeqSpec], int, int, Optional[FaultInject], bool]] = (
        # Error-prone & boundary cases FIRST
        (
            "CCT01_N4_ALL_REJECT_ROLLBACK",
            [SeqSpec(i, 12 + i, 100 + i, max_new=10, max_context=64, draft_mode="reject") for i in range(4)],
            64, 3, None, True,
        ),
        (
            "CCT02_N4_ALL_ACCEPT_ZERO_BUBBLE",
            [SeqSpec(i, 16 + i, 200 + i, max_new=14, max_context=64, draft_mode="accept") for i in range(4)],
            64, 3, None, True,
        ),
        (
            "CCT03_N3_ODD_RING_LCM6_PHASE",
            [SeqSpec(i, 8 + i * 3, 300 + i, max_new=15, max_context=64,
                     draft_mode=("accept", "alt", "reject")[i]) for i in range(3)],
            64, 3, None, True,
        ),
        (
            "CCT04_N5_ODD_RING_LCM10_LONG",
            [SeqSpec(i, 10 + i, 400 + i, max_new=18, max_context=64,
                     draft_mode=("accept", "reject", "alt", "unguessed", "accept_then_reject")[i])
             for i in range(5)],
            64, 3, None, True,
        ),
        (
            "CCT05_N8_STRICT_WLOGITS3_MIXED",
            [SeqSpec(i, 6 + i, 500 + i, max_new=12, max_context=64,
                     draft_mode=("accept", "reject", "alt", "unguessed")[i % 4]) for i in range(8)],
            64, 3, None, True,
        ),
        (
            "CCT06_N4_BEAT0_IMMEDIATE_EOS",
            [
                SeqSpec(0, 10, 600, max_new=12, max_context=64, eos_at=0, draft_mode="accept"),
                SeqSpec(1, 11, 601, max_new=12, max_context=64, draft_mode="accept"),
                SeqSpec(2, 12, 602, max_new=12, max_context=64, draft_mode="alt"),
                SeqSpec(3, 13, 603, max_new=12, max_context=64, draft_mode="reject"),
            ],
            64, 3, None, True,
        ),
        (
            "CCT07_N4_BEAT1_EOS_AFTER_DEFERRED_LAUNCH",
            [
                SeqSpec(0, 10, 610, max_new=12, max_context=64, draft_mode="accept"),
                SeqSpec(1, 11, 611, max_new=12, max_context=64, eos_at=0, draft_mode="accept"),
                SeqSpec(2, 12, 612, max_new=12, max_context=64, draft_mode="accept"),
                SeqSpec(3, 13, 613, max_new=12, max_context=64, draft_mode="alt"),
            ],
            64, 3, None, True,
        ),
        (
            "CCT08_N3_SECOND_ACCEPTED_TOKEN_IS_EOS",
            [
                SeqSpec(0, 10, 620, max_new=10, max_context=64, eos_at=1, draft_mode="accept"),
                SeqSpec(1, 11, 621, max_new=10, max_context=64, eos_at=3, draft_mode="accept"),
                SeqSpec(2, 12, 622, max_new=10, max_context=64, draft_mode="accept"),
            ],
            64, 3, None, True,
        ),
        (
            "CCT09_N4_MAX_NEW_1_NO_OVEREMIT",
            [
                SeqSpec(0, 10, 630, max_new=1, max_context=64, draft_mode="accept"),
                SeqSpec(1, 11, 631, max_new=1, max_context=64, draft_mode="accept"),
                SeqSpec(2, 12, 632, max_new=2, max_context=64, draft_mode="accept"),
                SeqSpec(3, 13, 633, max_new=5, max_context=64, draft_mode="accept"),
            ],
            64, 3, None, True,
        ),
        (
            "CCT10_N4_MID_BURST_CANCEL",
            [
                SeqSpec(0, 10, 640, max_new=20, max_context=64, draft_mode="accept"),
                SeqSpec(1, 11, 641, max_new=20, max_context=64, cancel_at_produced=4, draft_mode="accept"),
                SeqSpec(2, 12, 642, max_new=20, max_context=64, draft_mode="alt"),
                SeqSpec(3, 13, 643, max_new=20, max_context=64, draft_mode="reject"),
            ],
            64, 3, None, True,
        ),
        (
            "CCT11_N4_MAX_CONTEXT_BOUNDARY",
            [
                SeqSpec(0, 18, 650, max_new=20, max_context=21, draft_mode="accept"),
                SeqSpec(1, 17, 651, max_new=20, max_context=20, draft_mode="accept"),
                SeqSpec(2, 10, 652, max_new=10, max_context=25, draft_mode="alt"),
                SeqSpec(3, 12, 653, max_new=10, max_context=22, draft_mode="reject"),
            ],
            64, 3, None, True,
        ),
        (
            "CCT12_N8_STAGE0_MID_FAIL_CLEAN_DRAIN",
            [SeqSpec(i, 10 + i, 660 + i, max_new=10, max_context=64, draft_mode="accept") for i in range(8)],
            64, 3, FaultInject(stage0_fail_on_beat=3), True,
        ),
        (
            "CCT13_N4_BURST_1_REENTRANT_MULTI_ROUND",
            [SeqSpec(i, 8 + i, 670 + i, max_new=9, max_context=64,
                     draft_mode=("accept", "alt", "reject", "accept")[i]) for i in range(4)],
            1, 3, None, True,
        ),
        (
            "CCT14_N4_BURST_2_REENTRANT_MULTI_ROUND",
            [SeqSpec(i, 8 + i, 680 + i, max_new=11, max_context=64,
                     draft_mode=("accept", "unguessed", "alt", "reject")[i]) for i in range(4)],
            2, 3, None, True,
        ),
        (
            "CCT15_N2_REGRESSION_RETAINS_EVDR_SYNC",
            [
                SeqSpec(0, 10, 690, max_new=12, max_context=64, draft_mode="accept"),
                SeqSpec(1, 12, 691, max_new=12, max_context=64, draft_mode="alt"),
            ],
            64, 3, None, False,
        ),
        (
            "CCT16_N2_PRIME_STAGE1_FAIL_ROLLBACK",
            [
                SeqSpec(0, 10, 700, max_new=6, max_context=64, draft_mode="accept"),
                SeqSpec(1, 11, 701, max_new=6, max_context=64, draft_mode="reject"),
            ],
            64, 3, FaultInject(prime_stage1_fail=True), False,
        ),
        (
            "CCT17_N4_STALE_DRAFT_GUARD_NEAR_LIMIT",
            [
                SeqSpec(0, 10, 710, max_new=3, max_context=64, draft_mode="accept"),
                SeqSpec(1, 11, 711, max_new=5, max_context=64, draft_mode="accept"),
                SeqSpec(2, 12, 712, max_new=4, max_context=64, draft_mode="accept"),
                SeqSpec(3, 13, 713, max_new=6, max_context=64, draft_mode="accept"),
            ],
            64, 3, None, True,
        ),
        (
            "CCT18_N8_ASYMMETRIC_LIFECYCLE_SHRINK_8_TO_1",
            [
                SeqSpec(i, 10 + i, 720 + i, max_new=l, max_context=64,
                        eos_at=(l - 1 if i % 3 == 0 else None),
                        draft_mode=("accept", "alt", "reject", "unguessed")[i % 4])
                for i, l in enumerate((1, 2, 3, 5, 7, 11, 13, 17))
            ],
            64, 3, None, False,  # shrinks down to N=2 near end, so ev_dr allowed once N==2
        ),
    )

    def test_cct_matrix_exact_parity_vs_oracle(self) -> None:
        for case_id, specs, burst, wrows, faults, expect_zero_ev_dr in self.CCT_MATRIX:
            with self.subTest(case=case_id):
                oracle = run_sequential_oracle(specs)
                sim = DualGpuRingSimulator(specs, wlogits_rows=wrows, host_slots=2, faults=faults)
                sim.run_full_bgen_lifecycle(burst=burst)

                # Exact token-by-token, seq-by-seq, pos, GDN, BDONE parity
                for i, (ort, srt) in enumerate(zip(oracle, sim.rts)):
                    self.assertEqual(srt.emitted, ort.emitted, f"{case_id} seq={i} token mismatch")
                    self.assertEqual(srt.done, ort.done, f"{case_id} seq={i} done mismatch")
                    self.assertEqual(srt.bdone_count, ort.bdone_count, f"{case_id} seq={i} BDONE count mismatch")
                    self.assertEqual(sim.e0_pos[i], ort.pos, f"{case_id} seq={i} e0.pos_ drift")
                    self.assertEqual(sim.e1_pos[i], ort.pos, f"{case_id} seq={i} e1.pos_ drift")
                    self.assertEqual(sim.e0_gdn[i], ort.gdn0, f"{case_id} seq={i} e0 GDN state drift")
                    self.assertEqual(sim.e1_gdn[i], ort.gdn1, f"{case_id} seq={i} e1 GDN state drift")

                # Zero-bubble check for pure N>=3 cases (before lifecycle shrinks to N=2)
                if expect_zero_ev_dr and len(specs) >= 3:
                    # Re-check on initial pure-N burst where all N slots stay active
                    sim_pure = DualGpuRingSimulator(specs, wlogits_rows=wrows, host_slots=2, faults=faults)
                    sim_pure.run_ring_burst(list(range(len(specs))), burst=burst)
                    self.assertEqual(
                        sim_pure.ev_dr_syncs, 0,
                        f"{case_id}: N={len(specs)}>=3 MUST have 0 ev_dr syncs, got {sim_pure.ev_dr_syncs}",
                    )
                elif case_id == "CCT15_N2_REGRESSION_RETAINS_EVDR_SYNC":
                    self.assertGreater(sim.ev_dr_syncs, 0, "N=2 must retain ev_dr sync path")

    def test_step4_2slot_event_overlap_superiority(self) -> None:
        t_stream, ov_stream = simulate_step4_timeline(8, mode="stream_sync")
        t_event, ov_event = simulate_step4_timeline(8, mode="2slot_event")
        self.assertLess(t_event, t_stream, "2-slot event must achieve strictly lower makespan than stream_sync")
        self.assertGreater(ov_event, ov_stream, "2-slot event must unlock more GPU0/GPU1 overlap")
        # For 8 uniform 1ms+1ms stages: 2-slot event ideal pipeline = 9.0ms; stream_sync stalls every step >= 2
        self.assertAlmostEqual(t_event, 9.0, places=6)
        self.assertGreaterEqual(t_stream, 12.0)


class TestWaveM1BO13AdversarialCounterexamples(unittest.TestCase):
    """Behavioral counterexamples proving the harness loudly catches real dual-GPU bugs."""

    def _base_n4_specs(self, mode: str = "accept") -> List[SeqSpec]:
        return [SeqSpec(i, 10 + i, 800 + i, max_new=10, max_context=64, draft_mode=mode) for i in range(4)]

    def test_ce1_mailbox_overwrite_hazard_caught(self) -> None:
        sim = DualGpuRingSimulator(self._base_n4_specs(), faults=FaultInject(overwrite_mailbox=True))
        with self.assertRaises(MailboxOverwriteHazard):
            sim.run_ring_burst([0, 1, 2, 3], burst=16)

    def test_ce2_draft_clobber_before_harvest_caught(self) -> None:
        sim = DualGpuRingSimulator(self._base_n4_specs(), faults=FaultInject(clobber_draft_before_harvest=True))
        with self.assertRaises(DraftPickClobberHazard):
            sim.run_ring_burst([0, 1, 2, 3], burst=16)

    def test_ce3_n3_needless_ev_dr_sync_bubble_caught(self) -> None:
        sim = DualGpuRingSimulator(self._base_n4_specs(), faults=FaultInject(force_ev_dr_sync_on_n3=True))
        sim.run_ring_burst([0, 1, 2, 3], burst=16)
        self.assertGreater(sim.ev_dr_syncs, 0, "Fault must trigger non-zero ev_dr_syncs on N>=3")

    def test_ce4_skip_clean_drain_causes_pos_desync_or_leak(self) -> None:
        specs = self._base_n4_specs()
        specs[0].eos_at = 2
        sim = DualGpuRingSimulator(specs, faults=FaultInject(skip_clean_drain=True))
        sim.run_ring_burst([0, 1, 2, 3], burst=16)
        with self.assertRaises((PosDesyncHazard, MailboxOverwriteHazard)):
            sim._assert_sync_invariants()

    def test_ce5_missing_gdn_rollback_diverges_from_oracle(self) -> None:
        specs = self._base_n4_specs(mode="reject")
        oracle = run_sequential_oracle(specs)
        sim = DualGpuRingSimulator(specs, faults=FaultInject(skip_gdn_rollback=True))
        sim.run_full_bgen_lifecycle(burst=64)
        diverged = any(
            sim.rts[i].emitted != oracle[i].emitted or sim.e0_gdn[i] != oracle[i].gdn0
            for i in range(len(specs))
        )
        self.assertTrue(diverged, "Missing GDN rollback MUST diverge visibly from oracle")

    def test_ce6a_step4_wrong_slot_event_kills_overlap(self) -> None:
        t_event, ov_event = simulate_step4_timeline(8, mode="2slot_event")
        t_wrong, ov_wrong = simulate_step4_timeline(8, mode="wrong_slot")
        t_stream, ov_stream = simulate_step4_timeline(8, mode="stream_sync")
        self.assertGreater(t_wrong, t_event, "Waiting on ev[slot^1] must lose pipeline overlap")
        self.assertEqual(t_wrong, t_stream)
        self.assertEqual(ov_wrong, ov_stream)
        self.assertLess(ov_wrong, ov_event)

    def test_ce6b_step4_missing_sync_triggers_buffer_overlap_hazard(self) -> None:
        with self.assertRaises(SlotBufferOverlapHazard):
            simulate_step4_timeline(6, mode="no_sync")


class TestWaveM1BO13MetaQAMutations(unittest.TestCase):
    """Meta-QA self-audit: Golden synthetic fixture passes cleanly; 15 targeted mutations 100% caught."""

    # (mutation_name, old_substring, new_substring, expected_violation_tag)
    MUTATIONS: Sequence[Tuple[str, str, str, str]] = (
        ("M01_R1_DEFAULT_16", "return 24;", "return 16;", "R1_DEFAULT_LT_24"),
        ("M02_R1_CAP_32", "n <= 64", "n <= 32", "R1_ENV_CAP_LT_64"),
        ("M03_R2_HARDCODE_NE2", "active_b.size() < 2", "active_b.size() != 2", "R2_HARDCODED_NE2"),
        ("M04_R2_FIXED_S2", "std::vector<TikMtpSlot> S(n_slots);", "TikMtpSlot S[2]{};", "R2_FIXED_ARRAY_S2"),
        (
            "M05_R2_UNCONDITIONAL_EVDR_ON_N3",
            "if (n_slots == 2) {\n            if (launched) {\n                (void)cudaEventSynchronize(ev_dr);",
            "if (launched) {\n            if (true) {\n                (void)cudaEventSynchronize(ev_dr);",
            "R2_N3_EVDR_BUBBLE",
        ),
        (
            "M06_R2_MISSING_DEFERRED_HARVEST",
            "S[pending_draft].draft_tok = e1->h_picks_[2].token;",
            "// forgot deferred harvest",
            "R2_MISSING_DEFERRED_HARVEST",
        ),
        (
            "M07_R2_PRIME_UNBOUNDED_DST_OFF",
            "(void)launch_draft_slot(base + lane, lane, lane, nullptr);",
            "for (int i = 0; i < n_slots; ++i) { (void)launch_draft_slot(i, i, i, nullptr); }",
            "R2_PRIME_UNBOUNDED_DST_OFF",
        ),
        (
            "M08_R2_ENV_OPT_IN_ONLY",
            "return !(v && v[0] == '0');",
            "return v && v[0] == '1';",
            "R2_GUARD_ENV_DEFAULT_ON",
        ),
        (
            "M09_R2_UNBOUND_IMAGE_AT",
            "if (seq_has_image(S[i].seq, 0)) return false;",
            "if (e0.image_at(0)) return false;",
            "R2_GUARD_SEQ_HAS_IMAGE",
        ),
        (
            "M10_R2_DROP_CLEAN_DRAIN",
            "// Clean Drain\n    (void)cudaStreamSynchronize(st1);\n    (void)emit_mtp_slot(nxt);\n    keep_gpu1(nxt, 1);\n    keep_gpu0(nxt, 1);",
            "// omitted clean drain",
            "R2_GUARD_CLEAN_DRAIN",
        ),
        (
            "M11_R3_STREAM_SYNC_IN_GE2",
            "(void)cudaEventSynchronize(ev_slot_done[slot]);",
            "(void)cudaStreamSynchronize(static_cast<cudaStream_t>(e1->st_));",
            "R3_STREAM_SYNC_IN_GE2",
        ),
        (
            "M12_R3_STATIC_EVENT_ATEXIT_CRASH",
            "cudaEvent_t ev_slot_done[2] = {nullptr, nullptr};",
            "static cudaEvent_t ev_slot_done[2] = {nullptr, nullptr};",
            "R3_STATIC_EVENT_FORBIDDEN",
        ),
        (
            "M13_R3_NO_RAII_DESTROY",
            "if (ev[s]) (void)cudaEventDestroy(ev[s]);",
            "// leaked event",
            "R3_NO_RAII_EVENT_DESTROY",
        ),
        (
            "M14_R3_WRONG_SLOT_WAIT",
            "(void)cudaEventSynchronize(ev_slot_done[slot]);",
            "(void)cudaEventSynchronize(ev_slot_done[slot ^ 1]);",
            "R3_WRONG_SLOT_EVENT_WAIT",
        ),
        (
            "M15_R3_NO_EVENT_RECORD",
            "(void)cudaEventRecord(ev_slot_done[slot], static_cast<cudaStream_t>(e1->st_));",
            "// omitted record",
            "R3_NO_EVENT_RECORD_AFTER_STAGE1",
        ),
        (
            "M16_R3_UNCONDITIONAL_STREAM_SYNC_ALONGSIDE_EVENT",
            "(void)cudaEventSynchronize(ev_slot_done[slot]);",
            "(void)cudaEventSynchronize(ev_slot_done[slot]);\n            (void)cudaStreamSynchronize(static_cast<cudaStream_t>(e1->st_));",
            "R3_STREAM_SYNC_IN_GE2",
        ),
    )

    def test_golden_fixture_zero_false_positives(self) -> None:
        errs = audit_all_wave_m1b_o13(GOLDEN_SEAMS_FIXTURE)
        self.assertEqual(errs, [], f"Golden fixture must pass with 0 false positives, got: {errs}")

    def test_all_16_negative_mutations_caught_with_exact_tag(self) -> None:
        for name, old, new, expected_tag in self.MUTATIONS:
            with self.subTest(mutation=name):
                self.assertIn(old, GOLDEN_SEAMS_FIXTURE, f"{name}: anchor not found in golden fixture")
                mutated = GOLDEN_SEAMS_FIXTURE.replace(old, new, 1)
                errs = audit_all_wave_m1b_o13(mutated)
                tags = {t for t, _ in errs}
                self.assertIn(
                    expected_tag, tags,
                    f"Mutation {name} missed expected tag {expected_tag!r}; got {errs}",
                )


if __name__ == "__main__":
    unittest.main(verbosity=2)
