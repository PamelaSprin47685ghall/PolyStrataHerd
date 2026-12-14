#!/usr/bin/env python3
"""
Wave M6-B Adversarial QA & Algorithm-G Constrained Combinatorial Test Suite
===========================================================================
Target: `features/grouped-moe/src/seams.cpp`
  1. `DRW2` merged single MUSA Graph (`sym_pp_draft_rows1_step0_fused_argmax` +
     `HERD_MUSA_DRW2_GRAPH`) collapsing `kept==2` `DRWR(m=1)` + `DRFT(i=0)` with
     0 `copy2`, 1x 16 KiB `cur_` H2D, 1x 32 B `at_` H2D, RAII `e->at_` offset guard,
     and `stage0` early-break `hn_[0]` invariant restoration.
  2. `N == 2` `toks[0]` CPU embedding prefetch hiding (`sym_pp_preload_stage0_row0` +
     `sym_pp_window_stage0(..., bool row0_preloaded = false)`) overlapped behind
     `ev_dr` sync without touching `e0->r_`, `e0->at_`, `st0`, or `e0->cover`.

Ordered Requirement Vector (N = 10, precedence & sequence preserved):
  R1_1_DRW2_ENV                  HERD_MUSA_DRW2_GRAPH default ON ('0' disables -> fallback).
  R1_2_DRW2_GUARDS               Entry guards: rows_ >= 12 (or kDraftRowsHrBase + 2*kDraftRowsMaxM),
                                 step_cap >= 2, tok_keep/tok_next in [0, n_vocab_), !image_at(pos+1),
                                 !image_at(pos+2), can_record(1), pos+2 < room(1), cover(pos+3).
  R1_3_DRW2_ZERO_ALLOC_H2D       Reuses the draft host slabs (base=4, 1x 2*e_row H2D to cur_) and
                                 at_slot = 2 + (host_slot & 1) (GPU1 host_at >= 4,
                                 1x 4*sizeof(long long) H2D to at_ with {pos+1, turn, pos+2, turn}).
  R1_4_DRW2_GRAPH_CONTRACT       wkey namespace 0x44525732 ('DRW2') with bound_, head_key(il,1),
                                 dr, dst_slot, lent, split_blocks; WholeRecGuard + DeferMoeCombineGuard
                                 + flush_pending_moe_combine; Phase A (cur, hn_+dh, block_rows(pos+1,1),
                                 0 copy2); Phase B (RAII guard e->at_ = at_base+2 with ~Guard restore,
                                 cur+e_row, hn_+2*dh, block_attend(pos+2,1), MoE, split/U3 lm_head,
                                 8B D2H); 0 H2D inside graph.
  R2_1_N2_DRW2_GATE              N==2 loop gates DRW2 on kept_cur==2, wlen==2, want_next_cur,
                                 e1->draft_, ahead_pos_==pos_old, toks[0]==ahead_tok_,
                                 can_guess_next(sl_cur, pos_old+2), before running keep_gpu1.
  R2_2_N2_DRW2_COMMIT_FALLBACK   DRW2 success skips draft_rows/launch_draft_slot, commits on_keep(pos_old,2),
                                 on_after_keep(pos_old+2), pos_=pos_old+2, ahead_pos_=pos_old+2,
                                 ahead_tok_=sl_cur.next, stats_.tokens+=2, win_=0, ev_dr record,
                                 disarms wait_guard; failure leaves state untouched, falls back to
                                 keep_gpu1 + launch_draft_slot, and NEVER leaks armed GPU0 lmhead wait.
  R2_3_N2_STAGE0_FAIL_HN0_GUARD  If DRW2 ran (skipping copy2) and subsequent sym_pp_window_stage0 fails
                                 (early break), restores cur's hn_[0] via copy2(hn_cur+2*dh -> hn_cur)
                                 explicitly targeting S[cur].seq (hold(S[cur].seq) or seq_state).
  R3_1_PRELOAD_ROW0_PURE_CPU     sym_pp_preload_stage0_row0 runs strictly AFTER flush_emitted_tokens
                                 and BEFORE cudaEventSynchronize(ev_dr) under want_next_cur && has_dr;
                                 calls end_read() + wait_h2d_done(0, slot); pure CPU writes to h_r0 +
                                 h_at[0..1]; FORBIDS cudaMemcpy*, cover(), e0->r_, e0->at_, protect_r0,
                                 mark_h2d_done.
  R3_2_STAGE0_ROW0_PRELOADED     sym_pp_window_stage0(..., bool row0_preloaded = false): skips
                                 wait_h2d_done(0, slot) & i==0 when true, loops from i=1 (0 iters when
                                 t==1!), keeps cover(pos+t) inside stage0, preserves protect_r0 + H2D +
                                 mark_h2d_done.
  R4_CCT_COUNTEREXAMPLES_METAQA  8-axis Algorithm-G CCT state-machine & DAG parity vs Reference Oracle,
                                 10 constructive fault counterexamples, and closed-loop Meta-QA
                                 (2 distinct Golden styles 0 FP + 22 single-fault mutants 100% killed).

Standalone stdlib-only runner (pytest-compatible):
  PYTHONDONTWRITEBYTECODE=1 python3 features/grouped-moe/tests/musa_wave_m6b_drw2_and_tok0_prefetch_test.py
"""
from __future__ import annotations

import copy
import dataclasses
import itertools
import pathlib
import re
import unittest
from typing import Dict, List, Optional, Sequence, Set, Tuple

if __package__:
    from .musa_wave_m1b_o13_bgen_mtp_ring_test import expand_native_waits
else:
    from musa_wave_m1b_o13_bgen_mtp_ring_test import expand_native_waits

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
SEAMS_CPP = REPO_ROOT / "features" / "grouped-moe" / "src" / "seams.cpp"


# ============================================================================
# Part 1: Comment-Safe C++ Lexer & Structural Extraction Helpers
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
            i += 2
            continue
        out.append(c)
        i += 1
    return "".join(out)


def find_matching_delim(s: str, open_idx: int, open_ch: str = "{", close_ch: str = "}") -> int:
    """Return index of matching close_ch for open_ch at open_idx, ignoring strings."""
    depth = 0
    i = open_idx
    n = len(s)
    while i < n:
        c = s[i]
        if c == '"' or c == "'":
            q = c
            i += 1
            while i < n:
                if s[i] == "\\" and i + 1 < n:
                    i += 2
                    continue
                if s[i] == q:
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


def extract_function_def(clean: str, fn_name: str) -> Optional[Tuple[str, str, int]]:
    """
    Find definition (not call/declaration) of `fn_name` in comment-stripped C++.
    Returns (signature_header, body_inside_braces, start_pos) or None.
    """
    pat = re.compile(rf"\b{re.escape(fn_name)}\s*\(")
    for m in pat.finditer(clean):
        # Ensure preceded by return type token (not `.`, `->`, `::`, `=`, `return`, `if`, etc.)
        line_start = clean.rfind("\n", 0, m.start()) + 1
        prefix = clean[line_start : m.start()].strip()
        if not prefix:
            continue
        if re.search(r"(?:->|\.|=|!|\breturn\b|\bif\b|\bwhile\b|\bfor\b|\belse\b|\(|,|\?|&&|\|\|)\s*$", prefix):
            continue
        paren_open = m.end() - 1
        paren_close = find_matching_delim(clean, paren_open, "(", ")")
        if paren_close < 0:
            continue
        # Scan qualifiers (const, noexcept) until '{' or ';'
        tail = clean[paren_close + 1 : min(len(clean), paren_close + 160)]
        qm = re.match(r"^\s*(?:const\b|noexcept\b|\s)*\{", tail)
        if not qm:
            continue
        brace_open = paren_close + 1 + qm.end() - 1
        brace_close = find_matching_delim(clean, brace_open, "{", "}")
        if brace_close < 0:
            continue
        hdr = clean[line_start : brace_open].strip()
        body = clean[brace_open + 1 : brace_close]
        return hdr, body, line_start
    return None


def extract_if_blocks(code: str, cond_regex: str) -> List[Tuple[str, int, int]]:
    """Return list of (body_inside_braces, if_start, close_brace_idx) for all matching `if (...) { ... }`."""
    pat = re.compile(rf"\bif\s*\(\s*{cond_regex}\s*\)\s*\{{", re.S)
    res: List[Tuple[str, int, int]] = []
    for m in pat.finditer(code):
        brace_open = m.end() - 1
        brace_close = find_matching_delim(code, brace_open, "{", "}")
        if brace_close >= 0:
            res.append((code[brace_open + 1 : brace_close], m.start(), brace_close))
    return res


def extract_graph_lambda_body(fn_body: str) -> Optional[str]:
    """Extract body of `sym_pp_exec_graph(..., [&] { ... });` inside a function."""
    m = re.search(r"\bsym_pp_exec_graph\s*\(", fn_body)
    if not m:
        return None
    call_close = find_matching_delim(fn_body, m.end() - 1, "(", ")")
    if call_close < 0:
        return None
    call_src = fn_body[m.start() : call_close + 1]
    lm = re.search(r"\[[^\]]*\]\s*(?:\([^)]*\))?\s*\{", call_src)
    if not lm:
        return None
    b_open = lm.end() - 1
    b_close = find_matching_delim(call_src, b_open, "{", "}")
    if b_close < 0:
        return None
    return call_src[b_open + 1 : b_close]


# ============================================================================
# Part 2: Static Contract Auditor (R1.1..R3.2, Zero-FP Semantic Checks)
# ============================================================================

@dataclasses.dataclass(frozen=True)
class Violation:
    rule: str
    detail: str


def audit_seams_source(raw_src: str) -> List[Violation]:
    """Run all Wave M6-B static source contracts on `seams.cpp` text."""
    clean = strip_comments(raw_src)
    vs: List[Violation] = []

    def add(rule: str, detail: str) -> None:
        vs.append(Violation(rule, detail))

    # Locate the 3 primary functions under test
    drw2_fn = extract_function_def(clean, "sym_pp_draft_rows1_step0_fused_argmax")
    preload_fn = extract_function_def(clean, "sym_pp_preload_stage0_row0")
    stage0_fn = extract_function_def(clean, "sym_pp_window_stage0")
    tiktok_fn = extract_function_def(clean, "musa_sym_pp_bgen_mtp_tiktok")

    # ------------------------------------------------------------------
    # R1.1: HERD_MUSA_DRW2_GRAPH default ON ('0' disables)
    # ------------------------------------------------------------------
    env_matches = list(re.finditer(r'"HERD_MUSA_DRW2_GRAPH"', clean))
    if not env_matches:
        add("R1_1_DRW2_ENV", "Missing `HERD_MUSA_DRW2_GRAPH` environment switch in seams.cpp")
    else:
        # Check semantics in enclosing ~280 chars around the getenv call
        env_ok = False
        for em in env_matches:
            window = clean[max(0, em.start() - 80) : min(len(clean), em.end() + 240)]
            # Must be default ON: `!(v && v[0] == '0')` or `!v || v[0] != '0'` or `strcmp(v, "0") != 0`
            # Reject default-OFF `v && v[0] == '1'`!
            if re.search(
                r"(?:!\s*\(\s*\w+\s*&&\s*\w+\s*\[\s*0\s*\]\s*==\s*'0'\s*\)"
                r"|!\s*\w+\s*\|\|\s*\w+\s*\[\s*0\s*\]\s*!=\s*'0'"
                r"|std::strcmp\s*\(\s*\w+\s*,\s*\"0\"\s*\)\s*!=\s*0)",
                window,
            ):
                env_ok = True
                break
        if not env_ok:
            add(
                "R1_1_DRW2_ENV",
                "`HERD_MUSA_DRW2_GRAPH` must default ON (disable only on `'0'`, never default OFF `== '1'`)",
            )

    # ------------------------------------------------------------------
    # R1.2 .. R1.4: sym_pp_draft_rows1_step0_fused_argmax
    # ------------------------------------------------------------------
    if drw2_fn is None:
        add("R1_2_DRW2_GUARDS", "Missing function `sym_pp_draft_rows1_step0_fused_argmax`")
        add("R1_3_DRW2_ZERO_ALLOC_H2D", "Missing function `sym_pp_draft_rows1_step0_fused_argmax`")
        add("R1_4_DRW2_GRAPH_CONTRACT", "Missing function `sym_pp_draft_rows1_step0_fused_argmax`")
    else:
        drw2_hdr, drw2_body, _ = drw2_fn

        # Must be gated by HERD_MUSA_DRW2_GRAPH either inside drw2_fn or in tiktok_fn
        drw2_has_env = (
            "HERD_MUSA_DRW2_GRAPH" in drw2_body
            or re.search(r"\b\w*drw2\w*enabled\s*\(", drw2_body, re.I) is not None
            or (
                tiktok_fn is not None
                and (
                    "HERD_MUSA_DRW2_GRAPH" in tiktok_fn[1]
                    or re.search(r"\b\w*drw2\w*(?:enabled|env|on)\b", tiktok_fn[1], re.I) is not None
                )
            )
        )
        if not drw2_has_env:
            add("R1_1_DRW2_ENV", "`HERD_MUSA_DRW2_GRAPH` switch is not consulted by DRW2 path")

        # R1.2 Entry guards
        # 1) e->rows_ >= 12 (or < 12, or kDraftRowsHrBase + 2 * kDraftRowsMaxM)
        rows12_ok = bool(
            re.search(r"e->rows_\s*(?:<\s*12|>=\s*12)", drw2_body)
            or (
                re.search(r"kDraftRowsHrBase\s*=\s*4\b", drw2_body)
                and re.search(r"kDraftRowsMaxM\s*=\s*4\b", drw2_body)
                and re.search(r"e->rows_\s*(?:<|>=)\s*kDraftRowsHrBase\s*\+\s*2\s*\*\s*kDraftRowsMaxM", drw2_body)
            )
            or re.search(r"e->rows_\s*<\s*\(\s*kDraftRowsHrBase\s*\+\s*2\s*\*\s*kDraftRowsMaxM\s*\)", drw2_body)
        )
        if not rows12_ok:
            add(
                "R1_2_DRW2_GUARDS",
                "DRW2 must require `e->rows_ >= 12` (physically disjoint h_r_[4..5]/[8..9] vs h_r_[0..3])",
            )

        # 2) step_cap >= 2 (e->cur_ capacity >= 2 rows)
        step_cap_ok = bool(
            re.search(r"step_cap\s*<\s*2|2\s*>\s*step_cap|step_cap\s*>=\s*2", drw2_body)
            or re.search(r"e->buf_rows_\s*<\s*4|e->buf_rows_\s*>=\s*4", drw2_body)
        )
        if not step_cap_ok:
            add("R1_2_DRW2_GUARDS", "DRW2 must validate `step_cap >= 2` (or `buf_rows_ >= 4`) before 2-row H2D to cur_")

        # 3) tok_keep and tok_next vocab bounds [0, e->n_vocab_)
        vocab_checks = re.findall(r"<\s*0\s*\|\|\s*\w+\s*>=\s*e->n_vocab_", drw2_body)
        vocab_pos_checks = re.findall(r">=\s*0\s*&&\s*\w+\s*<\s*e->n_vocab_", drw2_body)
        if len(vocab_checks) + len(vocab_pos_checks) < 2:
            add("R1_2_DRW2_GUARDS", "DRW2 must bounds-check BOTH `tok_keep` and `tok_next` against `[0, e->n_vocab_)`")

        # 4) !image_at(pos+1) and !image_at(pos+2)
        img_calls = re.findall(r"e->image_at\s*\(([^)]+)\)", drw2_body)
        img_args_norm = [re.sub(r"\s+", "", a) for a in img_calls]
        has_img_p1 = any(
            a in ("pos_keep", "pos1", "pos+1", "pos_old+1", "e->pos_+1") or "+1" in a
            for a in img_args_norm
        )
        has_img_p2 = any(
            a in ("new_pos", "pos_next", "pos_step", "pos2", "pos+2", "pos_old+2", "e->pos_+2") or "+2" in a
            for a in img_args_norm
        )
        if len(img_calls) < 2 or not (has_img_p1 and has_img_p2):
            add("R1_2_DRW2_GUARDS", f"DRW2 must check `!e->image_at(pos+1)` AND `!e->image_at(pos+2)`, got {img_calls!r}")

        # 5) e->can_record(1) AND new_pos (pos+2) < e->room(1) AND e->cover(new_pos + 1)
        if not re.search(r"e->can_record\s*\(\s*1\s*\)", drw2_body):
            add("R1_2_DRW2_GUARDS", "DRW2 must check `e->can_record(1)`")

        # Identify variable names representing pos+2 (e.g. new_pos = pos_old + 2 / pos + 2 / pos_keep + 1)
        pos2_vars: Set[str] = set()
        for pm in re.finditer(
            r"\b(\w+)\s*=\s*(?:(?:e->pos_|pos_old|pos0|pos)\s*\+\s*2|(?:pos_keep|pos1|p1)\s*\+\s*1)\b",
            drw2_body,
        ):
            pos2_vars.add(pm.group(1))
        room_m = re.search(r"([\w\s\+\->]+?)\s*(>=|<)\s*e->room\s*\(\s*1\s*\)", drw2_body)
        if not room_m:
            add("R1_2_DRW2_GUARDS", "DRW2 must check `new_pos < e->room(1)` (for pos+2, NOT pos or pos+1)")
        else:
            lhs = re.sub(r"\s+", "", room_m.group(1))
            lhs_ok = (
                lhs in pos2_vars
                or re.search(r"(?:e->pos_|pos_old|pos0|pos)\+2$", lhs) is not None
                or re.search(r"(?:pos_keep|pos1|p1)\+1$", lhs) is not None
            )
            if not lhs_ok:
                add(
                    "R1_2_DRW2_GUARDS",
                    f"DRW2 `e->room(1)` check LHS `{lhs}` does not guard `pos + 2` (cross-bucket KV OOB risk!)",
                )

        # cover(new_pos + 1) or cover(pos + 3)
        cover_calls = re.findall(r"e->cover\s*\(([^)]+)\)", drw2_body)
        cover_ok = False
        for c in cover_calls:
            cn = re.sub(r"\s+", "", c)
            if any(cn == f"{v}+1" for v in pos2_vars) or re.search(r"\+3$", cn):
                cover_ok = True
        if not cover_ok:
            add("R1_2_DRW2_GUARDS", f"DRW2 must call `e->cover(new_pos + 1)` (i.e. `pos + 3`), got {cover_calls!r}")

        # R1.3 Zero new alloc + single H2D + slot isolation
        if re.search(r"\b(?:cudaMalloc|cudaMallocHost|hmalloc)\s*\(", drw2_body):
            add("R1_3_DRW2_ZERO_ALLOC_H2D", "DRW2 must NOT allocate any new host/device buffer")

        # DRW2 can stage directly into the mailbox slabs once the previous
        # verify stream has completed. The N4B controller witness injects
        # completion failures before issuing the next draft.
        owned_slab = re.search(r"hr_row_off\s*=\s*size_t\(kDraftRowsHrBase\s*\+\s*\(host_slot\s*&\s*1\)\s*\*\s*kDraftRowsMaxM\)", drw2_body)
        if not (owned_slab or re.search(r"\bdraft_rows_hr_ring\s*\(", drw2_body)):
            add("R1_3_DRW2_ZERO_ALLOC_H2D", "DRW2 must alternate disjoint embedding slabs")

        # Must offset h_r_ by base 4 (kDraftRowsHrBase or kHrOffset = 4, slot stride 4 -> [4..5] / [8..9])
        if not (
            re.search(r"(?:kDraftRowsHrBase|kHrOffset|kHrBase)\s*=\s*4\b", drw2_body)
            or re.search(r"\(\s*4u?\s*\+\s*\w+\s*\*\s*4u?\s*\)", drw2_body)
        ):
            add("R1_3_DRW2_ZERO_ALLOC_H2D", "DRW2 must place h_r_ staging at base offset 4 (h_r_[4..5] / h_r_[8..9])")

        # Must call e->input twice (tok_keep @ pos+1, tok_next @ pos+2) and only ONE H2D to e->cur_
        # Split body before sym_pp_exec_graph to inspect pre-graph H2D
        graph_pos = drw2_body.find("sym_pp_exec_graph")
        pre_graph = drw2_body[:graph_pos] if graph_pos >= 0 else drw2_body

        cur_h2d = re.findall(
            r"cudaMemcpyAsync\s*\(\s*e->cur_\s*,[^;]+cudaMemcpyHostToDevice", pre_graph
        )
        if len(cur_h2d) != 1:
            add("R1_3_DRW2_ZERO_ALLOC_H2D", f"DRW2 must perform exactly 1 H2D memcpy to `e->cur_`, found {len(cur_h2d)}")
        elif not re.search(r"\b2u?\s*\*\s*e_row|\be_row\s*\*\s*2u?", cur_h2d[0]):
            add("R1_3_DRW2_ZERO_ALLOC_H2D", f"DRW2 `e->cur_` H2D must copy `2 * e_row * sizeof(float)`, got `{cur_h2d[0]}`")

        # at_slot MUST be in {2, 3}: `2 + (host_slot & 1)` or `2 + hr_slot` (NEVER `host_slot & 1`!)
        at_slot_m = re.search(r"\bat_slot\s*=\s*([^;]+);", pre_graph)
        if not at_slot_m:
            add("R1_3_DRW2_ZERO_ALLOC_H2D", "DRW2 must declare `at_slot = 2 + ...` (GPU1 slots 2..3)")
        else:
            at_expr = re.sub(r"\s+", "", at_slot_m.group(1))
            if not re.search(r"^(?:2\+|.*?\+2\b)", at_expr):
                add(
                    "R1_3_DRW2_ZERO_ALLOC_H2D",
                    f"DRW2 `at_slot = {at_expr}` MUST reside in disjoint slots [2..3] (collides with stage1 [0..1]!)",
                )

        if not re.search(r"sym_pp_host_at\s*\([^,]+,\s*at_slot\s*,\s*4u?\s*\)", pre_graph):
            add("R1_3_DRW2_ZERO_ALLOC_H2D", "DRW2 must request `sym_pp_host_at(dev_idx, at_slot, 4u)`")
        if not owned_slab:
            if not re.search(r"sym_pp_wait_h2d_done\s*\([^,]+,\s*at_slot\s*\)", pre_graph):
                add("R1_3_DRW2_ZERO_ALLOC_H2D", "ring path must wait for the previous upload")
            if not re.search(r"sym_pp_mark_h2d_done\s*\([^,]+,\s*at_slot\s*,", pre_graph):
                add("R1_3_DRW2_ZERO_ALLOC_H2D", "ring path must record upload completion")

        # Verify all 4 h_at entries written and 1x 4*sizeof(long long) H2D to e->at_
        for idx in (0, 1, 2, 3):
            if not re.search(rf"\bh_at\s*\[\s*{idx}\s*\]\s*=", pre_graph):
                add("R1_3_DRW2_ZERO_ALLOC_H2D", f"DRW2 must write `h_at[{idx}]` ({'{pos+1, turn, pos+2, turn}'})")
        at_h2d = re.findall(r"cudaMemcpyAsync\s*\(\s*e->at_\s*,[^;]+cudaMemcpyHostToDevice", pre_graph)
        if len(at_h2d) != 1 or not re.search(r"\b4u?\s*\*\s*sizeof\s*\(\s*long\s+long\s*\)", at_h2d[0]):
            add("R1_3_DRW2_ZERO_ALLOC_H2D", f"DRW2 must perform exactly 1 H2D memcpy of `4 * sizeof(long long)` to `e->at_`")

        # R1.4 Graph contract
        if not re.search(r"0x44525732\b", pre_graph):
            add("R1_4_DRW2_GRAPH_CONTRACT", "DRW2 `wkey` must use dedicated namespace `0x44525732` ('DRW2')")
        for bad_ns in ("0x44524654", "0x44525752"):
            if bad_ns in pre_graph:
                add("R1_4_DRW2_GRAPH_CONTRACT", f"DRW2 `wkey` MUST NOT reuse foreign namespace `{bad_ns}`")
        for key_pat, label in (
            (r"wkey\.push_back\s*\(\s*e->bound_\s*\)", "e->bound_"),
            (r"wkey\.push_back\s*\(\s*e->head_key\s*\(\s*il\s*,\s*1\s*\)\s*\)", "e->head_key(il, 1)"),
            (r"wkey\.push_back\s*\(\s*dr\s*\)", "dr"),
            (r"wkey\.push_back\s*\(\s*dst_slot\s*\)", "dst_slot"),
            (r"wkey\.push_back\s*\([^;]*(?:prompt_lent_|work_lent_)", "lent"),
            (r"wkey\.push_back\s*\(\s*split_blocks\s*\)", "split_blocks"),
        ):
            if not re.search(key_pat, pre_graph):
                add("R1_4_DRW2_GRAPH_CONTRACT", f"DRW2 `wkey` missing required discriminator `{label}`")

        gbody = extract_graph_lambda_body(drw2_body)
        if gbody is None:
            add("R1_4_DRW2_GRAPH_CONTRACT", "DRW2 missing `sym_pp_exec_graph(..., [&] { ... })` lambda body")
        else:
            # Zero H2D inside graph
            if re.search(r"cudaMemcpyHostToDevice", gbody):
                add("R1_4_DRW2_GRAPH_CONTRACT", "DRW2 graph body MUST NOT perform any H2D memcpy")
            # Zero copy2 inside graph (the whole point of DRW2!)
            if re.search(r"\bcopy2\s*\(", gbody):
                add("R1_4_DRW2_GRAPH_CONTRACT", "DRW2 graph body MUST NOT call `copy2(...)` on `hn_`")
            # Guards & flushes
            if not re.search(r"\bWholeRecGuard\b", gbody):
                add("R1_4_DRW2_GRAPH_CONTRACT", "DRW2 graph missing `WholeRecGuard`")
            if not re.search(r"\bDeferMoeCombineGuard\b", gbody):
                add("R1_4_DRW2_GRAPH_CONTRACT", "DRW2 graph missing `DeferMoeCombineGuard`")
            if len(re.findall(r"\bflush_pending_moe_combine\s*\(\s*\)", gbody)) < 2:
                add("R1_4_DRW2_GRAPH_CONTRACT", "DRW2 graph must flush pending MoE combine before & after layer")

            # Phase A vs Phase B ordering & concat pointers (supports M6-B 2x m=1 OR M10-A 1x merged m=2!)
            concats = list(re.finditer(r"\bq4_mtp_eh_concat\s*\(", gbody))
            def get_call_args(m: re.Match) -> str:
                c_end = find_matching_delim(gbody, m.end() - 1, "(", ")")
                return gbody[m.end() : c_end] if c_end > 0 else ""

            if len(concats) == 1:
                args_m2 = re.sub(r"\s+", "", get_call_args(concats[0]))
                if not re.match(r"^e->cur_,e->hn_\+(?:1u?\*|size_t\(1\)\*)?dh,.*,2,", args_m2):
                    add("R1_4_DRW2_GRAPH_CONTRACT", f"Merged DRW2 `q4_mtp_eh_concat` must take `(e->cur_, e->hn_ + dh, ..., 2, ...)`, got `{args_m2[:64]}`")
                m_br = re.search(r"e->block_rows\s*\([^,]+,\s*1\s*\)", gbody)
                m_ba = re.search(r"e->block_attend\s*\([^,]+,\s*1\s*\)", gbody)
                if not m_br:
                    add("R1_4_DRW2_GRAPH_CONTRACT", "Phase A must call `e->block_rows(pos+1, 1)`")
                if not m_ba:
                    add("R1_4_DRW2_GRAPH_CONTRACT", "Phase B must call `e->block_attend(pos+2, 1)`")
                if m_br and m_ba:
                    between = gbody[m_br.start() : m_ba.start()]
                    raii_struct = re.search(
                        r"\bstruct\s+(\w+)\s*\{[^}]*~\1\s*\(\s*\)\s*\{[^}]*=\s*[\w.\->]+[^}]*\}[^}]*\}",
                        gbody[: m_ba.start()],
                        re.S,
                    )
                    at_plus2 = re.search(
                        r"e->at_\s*=\s*[\w.\->]+\s*\+\s*2u?\b|e->at_\s*\+=\s*2u?\b",
                        between,
                    )
                    if not raii_struct or not at_plus2:
                        add(
                            "R1_4_DRW2_GRAPH_CONTRACT",
                            "Phase B must use an exception-safe RAII struct guard (with destructor restore) to offset `e->at_ = at_base + 2`",
                        )
                    phase_b = gbody[m_br.end() :]
                    for pat_b, label_b in (
                        (r"e->gr_read_after_write\s*\(", "gr_read_after_write"),
                        (r"e->moe_router\s*\(", "moe_router"),
                        (r"e->moe_shared\s*\(", "moe_shared"),
                        (r"e->layer_tail\s*\(", "layer_tail"),
                        (r"sym_lmhead_run_gpu1\s*\(", "sym_lmhead_run_gpu1"),
                        (r"sym_lmhead_abort_gpu0_wait\s*\(", "sym_lmhead_abort_gpu0_wait"),
                        (r"imma_u3_lmhead_argmax\s*\(", "imma_u3_lmhead_argmax"),
                        (r"cudaMemcpyAsync\s*\(\s*h_dst\s*,\s*d_dst\s*,[^;]+cudaMemcpyDeviceToHost", "8B D2H(h_dst)"),
                    ):
                        if not re.search(pat_b, phase_b):
                            add("R1_4_DRW2_GRAPH_CONTRACT", f"Phase B missing `{label_b}`")
            elif len(concats) != 2:
                add("R1_4_DRW2_GRAPH_CONTRACT", f"DRW2 graph must invoke `q4_mtp_eh_concat` once (merged m=2) or twice (Phase A & B), found {len(concats)}")
            else:
                args_a = re.sub(r"\s+", "", get_call_args(concats[0]))
                args_b = re.sub(r"\s+", "", get_call_args(concats[1]))
                if not re.match(r"^e->cur_,e->hn_\+(?:1u?\*|size_t\(1\)\*)?dh,", args_a):
                    add("R1_4_DRW2_GRAPH_CONTRACT", f"Phase A `q4_mtp_eh_concat` must take `(e->cur_, e->hn_ + dh, ...)`, got `{args_a[:48]}`")
                if not re.match(r"^e->cur_\+e_row,e->hn_\+(?:2u?|size_t\(2\))\*dh,", args_b):
                    add("R1_4_DRW2_GRAPH_CONTRACT", f"Phase B `q4_mtp_eh_concat` must take `(e->cur_ + e_row, e->hn_ + 2*dh, ...)`, got `{args_b[:56]}`")

                phase_a = gbody[: concats[1].start()]
                phase_b = gbody[concats[1].start() :]

                if not re.search(r"e->block_rows\s*\([^,]+,\s*1\s*\)", phase_a):
                    add("R1_4_DRW2_GRAPH_CONTRACT", "Phase A must call `e->block_rows(pos+1, 1)`")
                if not re.search(r"e->block_attend\s*\([^,]+,\s*1\s*\)", phase_b):
                    add("R1_4_DRW2_GRAPH_CONTRACT", "Phase B must call `e->block_attend(pos+2, 1)`")

                # RAII guard switching e->at_ to at_base + 2 and restoring in destructor
                # Look between block_rows (in phase_a) and block_attend (in phase_b)
                br_pos = phase_a.find("block_rows")
                between = gbody[br_pos : concats[1].start() + phase_b.find("block_attend")] if br_pos >= 0 else gbody
                raii_struct = re.search(
                    r"\bstruct\s+(\w+)\s*\{[^}]*~\1\s*\(\s*\)\s*\{[^}]*=\s*[\w.\->]+[^}]*\}[^}]*\}",
                    between,
                    re.S,
                )
                at_plus2 = re.search(
                    r"e->at_\s*=\s*[\w.\->]+\s*\+\s*2u?\b|e->at_\s*\+=\s*2u?\b",
                    between,
                )
                if not raii_struct or not at_plus2:
                    add(
                        "R1_4_DRW2_GRAPH_CONTRACT",
                        "Phase B must use an exception-safe RAII struct guard (with destructor restore) to offset `e->at_ = at_base + 2`",
                    )

                # Phase B tail: MoE + split_lmhead + U3 argmax + 8B D2H
                for pat_b, label_b in (
                    (r"e->gr_read_after_write\s*\(", "gr_read_after_write"),
                    (r"e->moe_router\s*\(", "moe_router"),
                    (r"e->moe_shared\s*\(", "moe_shared"),
                    (r"e->layer_tail\s*\(", "layer_tail"),
                    (r"sym_lmhead_run_gpu1\s*\(", "sym_lmhead_run_gpu1"),
                    (r"sym_lmhead_abort_gpu0_wait\s*\(", "sym_lmhead_abort_gpu0_wait"),
                    (r"imma_u3_lmhead_argmax\s*\(", "imma_u3_lmhead_argmax"),
                    (r"cudaMemcpyAsync\s*\(\s*h_dst\s*,\s*d_dst\s*,[^;]+cudaMemcpyDeviceToHost", "8B D2H(h_dst)"),
                ):
                    if not re.search(pat_b, phase_b):
                        add("R1_4_DRW2_GRAPH_CONTRACT", f"Phase B missing `{label_b}`")

    # ------------------------------------------------------------------
    # R2.1 .. R2.3 & R3.1 (call site): musa_sym_pp_bgen_mtp_tiktok N==2
    # ------------------------------------------------------------------
    if tiktok_fn is None:
        add("R2_1_N2_DRW2_GATE", "Missing `musa_sym_pp_bgen_mtp_tiktok`")
    else:
        _, tk_body, _ = tiktok_fn
        tk_body = expand_native_waits(tk_body)
        n2_candidates = extract_if_blocks(tk_body, r"N\s*==\s*2")
        n2_blk_info = next((b for b in n2_candidates if "sym_pp_window_stage1" in b[0]), None)
        if n2_blk_info is None and n2_candidates:
            n2_blk_info = n2_candidates[-1]
        if n2_blk_info is None:
            add("R2_1_N2_DRW2_GATE", "Missing `if (N == 2)` branch in `musa_sym_pp_bgen_mtp_tiktok`")
        else:
            n2_blk, n2_start, _ = n2_blk_info
            # Check that keep_gpu1(cur, kept_cur) is NOT unconditionally run right before `if (N == 2)`
            pre_n2 = tk_body[max(0, n2_start - 500) : n2_start]
            if re.search(r"\bkeep_gpu1\s*\(\s*cur\s*,\s*kept_cur\s*\)", pre_n2):
                add(
                    "R2_1_N2_DRW2_GATE",
                    "`keep_gpu1(cur, kept_cur)` runs unconditionally BEFORE `if (N == 2)`, defeating DRW2 merge!",
                )

            # R2.1: DRW2 gate inside N==2
            drw2_call = re.search(r"\bsym_pp_draft_rows1_step0_fused_argmax\s*\(", n2_blk)
            if not drw2_call:
                add("R2_1_N2_DRW2_GATE", "`if (N == 2)` never calls `sym_pp_draft_rows1_step0_fused_argmax`")
            else:
                gate_region = n2_blk[: drw2_call.end()]
                for gpat, glabel in (
                    (r"kept_cur\s*==\s*2", "kept_cur == 2"),
                    (r"S\s*\[\s*size_t\s*\(\s*cur\s*\)\s*\]\.wlen\s*==\s*2", "S[cur].wlen == 2"),
                    (r"\bwant_next_cur\b", "want_next_cur"),
                    (r"e1->draft_", "e1->draft_"),
                    (r"e1->ahead_pos_\s*==\s*(?:pos_old|e1->pos_)", "e1->ahead_pos_ == pos_old"),
                    (r"S\s*\[\s*size_t\s*\(\s*cur\s*\)\s*\]\.toks\s*\[\s*0\s*\]\s*==\s*e1->ahead_tok_", "toks[0] == ahead_tok_"),
                    (r"can_guess_next\s*\(\s*sl_cur\s*,\s*(?:pos_old|e1->pos_)\s*\+\s*2\s*\)", "can_guess_next(sl_cur, pos_old + 2)"),
                ):
                    if not re.search(gpat, gate_region):
                        add("R2_1_N2_DRW2_GATE", f"N==2 DRW2 gate missing precondition `{glabel}`")

                # R2.2: DRW2 commit & clean fallback + B2LmHeadWaitGuard safety
                post_drw2 = n2_blk[drw2_call.start() :]
                st1_m = re.search(r"\bsym_pp_window_stage1\s*\(", post_drw2)
                drw2_to_st1 = post_drw2[: st1_m.start()] if st1_m else post_drw2
                for cpat, clabel in (
                    (r"e1->on_keep\s*\(\s*(?:pos_old|p_old)\s*,\s*2\s*\)", "e1->on_keep(pos_old, 2)"),
                    (r"e1->on_after_keep\s*\(\s*(?:pos_old|p_old)\s*\+\s*2\s*\)", "e1->on_after_keep(pos_old + 2)"),
                    (r"e1->pos_\s*(?:=\s*(?:pos_old|p_old)\s*\+\s*2|\+=\s*2)", "e1->pos_ = pos_old + 2"),
                    (r"e1->ahead_pos_\s*=\s*(?:pos_old\s*\+\s*2|e1->pos_)", "e1->ahead_pos_ = pos_old + 2"),
                    (r"e1->ahead_tok_\s*=\s*sl_cur\.next", "e1->ahead_tok_ = sl_cur.next"),
                    (r"e1->stats_\.tokens\s*\+=\s*2", "e1->stats_.tokens += 2"),
                    (r"e1->win_\s*=\s*0", "e1->win_ = 0"),
                    (r"cudaEventRecord\s*\(\s*ev_dr\s*,\s*st1\s*\)", "cudaEventRecord(ev_dr, st1)"),
                ):
                    if not re.search(cpat, drw2_to_st1):
                        add("R2_2_N2_DRW2_COMMIT_FALLBACK", f"DRW2 success path missing state commit `{clabel}`")

                # Fallback must still invoke keep_gpu1(cur, kept_cur[, &defer_st1]) and launch_draft_slot(cur, 2|dr0_dst, mb_cur, ev_dr, ...)
                if not re.search(r"\bkeep_gpu1\s*\(\s*cur\s*,\s*kept_cur(?:\s*,\s*[^)]+)?\s*\)", drw2_to_st1):
                    add("R2_2_N2_DRW2_COMMIT_FALLBACK", "DRW2 fallback path missing `keep_gpu1(cur, kept_cur)`")
                if not re.search(r"\blaunch_draft_slot\s*\(\s*cur\s*,\s*(?:2|dr0_dst)\s*,\s*mb_cur\s*,\s*ev_dr\b", drw2_to_st1):
                    add("R2_2_N2_DRW2_COMMIT_FALLBACK", "DRW2 fallback path missing `launch_draft_slot(cur, 2, mb_cur, ev_dr, ...)`")
                if not re.search(r"wait_guard\.armed\s*=\s*false", drw2_to_st1):
                    add("R2_2_N2_DRW2_COMMIT_FALLBACK", "DRW2 path must disarm `wait_guard.armed = false` upon consuming GPU0 lmhead")
                if not re.search(r"sym_lmhead_abort_gpu0_wait\s*\(\s*st1\s*\)", drw2_to_st1):
                    add("R2_2_N2_DRW2_COMMIT_FALLBACK", "N==2 loop must retain `sym_lmhead_abort_gpu0_wait(st1)` guard against GPU0 deadlock")

            # R2.3: stage0 failure early-break hn_[0] copy2 recovery (MUST target cur's seq!)
            st0_if = re.search(
                r"if\s*\(\s*!\s*(?:stage0_with_profile\s*\(\s*\[&\]\s*\{\s*return\s+)?"
                r"sym_pp_window_stage0\s*\(", n2_blk,
            )
            if not st0_if:
                add("R2_3_N2_STAGE0_FAIL_HN0_GUARD", "Missing `if (!sym_pp_window_stage0(...))` failure handler in N==2 loop")
            else:
                # Find the opening brace of that `if (...) { ... }`
                paren_close = find_matching_delim(n2_blk, n2_blk.find("(", st0_if.start()), "(", ")")
                brace_open = n2_blk.find("{", paren_close)
                brace_close = find_matching_delim(n2_blk, brace_open, "{", "}") if brace_open >= 0 else -1
                if brace_close < 0:
                    add("R2_3_N2_STAGE0_FAIL_HN0_GUARD", "Malformed `if (!sym_pp_window_stage0(...))` block")
                else:
                    fail_blk = n2_blk[brace_open + 1 : brace_close]
                    has_copy2 = bool(
                        re.search(
                            r"\bcopy2\s*\(\s*[^,]+\+\s*(?:2u?\s*\*\s*(?:size_t\s*\(\s*(?:e1|q4_1)->hc_dim_\s*\)|dh)|(?:size_t\s*\(\s*(?:e1|q4_1)->hc_dim_\s*\)|dh)\s*\*\s*2u?)\s*,\s*[^,]+\s*,\s*(?:e1|q4_1)->hc_dim_",
                            fail_blk,
                        )
                    )
                    if not has_copy2:
                        add(
                            "R2_3_N2_STAGE0_FAIL_HN0_GUARD",
                            "`stage0(cur)` early-break block must restore `cur`'s `hn_[0]` via `copy2(hn_cur + 2*dh, hn_cur, e1->hc_dim_, ...)` when DRW2 ran",
                        )
                    else:
                        # Must bind cur's seq (e1->hold(S[size_t(cur)].seq)) OR use seq_state(S[size_t(cur)].seq, e1->hn_)!
                        # Otherwise e1->hn_ still points to S[nxt].seq!
                        targets_cur = bool(
                            re.search(r"e1->hold\s*\(\s*S\s*\[\s*size_t\s*\(\s*cur\s*\)\s*\]\.seq\s*\)", fail_blk)
                            or re.search(r"e1->seq_state\s*\(\s*S\s*\[\s*size_t\s*\(\s*cur\s*\)\s*\]\.seq\s*,\s*e1->hn_\s*\)", fail_blk)
                        )
                        if not targets_cur:
                            add(
                                "R2_3_N2_STAGE0_FAIL_HN0_GUARD",
                                "`stage0(cur)` early-break `copy2` MUST target `S[cur].seq` via `e1->hold(S[size_t(cur)].seq)` or `e1->seq_state(...)` (otherwise `e1->hn_` still points to `nxt`!)",
                            )
                        if not re.search(r"cudaSetDevice\s*\(\s*1\s*\)", fail_blk):
                            add(
                                "R2_3_N2_STAGE0_FAIL_HN0_GUARD",
                                "`stage0(cur)` early-break `copy2` on GPU1 must switch `cudaSetDevice(1)` (device is 0 after stage0!)",
                            )

            # R3.1 call-site ordering: flush_emitted_tokens < sym_pp_preload_stage0_row0 < cudaEventSynchronize(ev_dr)
            m_flush = re.search(r"\bflush_emitted_tokens\s*\(\s*pending_emit\s*\)", n2_blk)
            m_preload = re.search(r"\bsym_pp_preload_stage0_row0\s*\(", n2_blk)
            m_ev_sync = re.search(r"\bcudaEventSynchronize\s*\(\s*ev_dr\s*\)", n2_blk)
            if not m_preload:
                add("R3_1_PRELOAD_ROW0_PURE_CPU", "N==2 loop never calls `sym_pp_preload_stage0_row0`")
            else:
                if not m_flush or m_preload.start() < m_flush.end():
                    add(
                        "R3_1_PRELOAD_ROW0_PURE_CPU",
                        "`sym_pp_preload_stage0_row0` must run AFTER `flush_emitted_tokens(pending_emit)`",
                    )
                if not m_ev_sync or m_preload.start() > m_ev_sync.start():
                    add(
                        "R3_1_PRELOAD_ROW0_PURE_CPU",
                        "`sym_pp_preload_stage0_row0` must run BEFORE `cudaEventSynchronize(ev_dr)` to overlap CPU embed with ev_dr wait",
                    )
                # Verify guard want_next_cur && has_dr around preload call
                pre_ctx = n2_blk[max(0, m_preload.start() - 180) : m_preload.start()]
                if not (re.search(r"\bwant_next_cur\b", pre_ctx) and re.search(r"\bhas_dr\b", pre_ctx)):
                    add(
                        "R3_1_PRELOAD_ROW0_PURE_CPU",
                        "`sym_pp_preload_stage0_row0` call must be guarded by `want_next_cur && has_dr`",
                    )
                # Verify result is passed into sym_pp_window_stage0
                st0_call_m = re.search(r"\bsym_pp_window_stage0\s*\(([^;]+)\)", n2_blk[m_ev_sync.end() if m_ev_sync else 0 :])
                if not st0_call_m or st0_call_m.group(1).count(",") < 8:
                    add(
                        "R3_2_STAGE0_ROW0_PRELOADED",
                        "N==2 `sym_pp_window_stage0` call must pass 9th argument `row0_preloaded` from preload",
                    )

    # ------------------------------------------------------------------
    # R3.1 function body: sym_pp_preload_stage0_row0 (pure CPU, NO H2D/cover/r_/st0)
    # ------------------------------------------------------------------
    if preload_fn is None:
        add("R3_1_PRELOAD_ROW0_PURE_CPU", "Missing function `sym_pp_preload_stage0_row0`")
    else:
        _, pl_body, _ = preload_fn
        for req_pat, req_lbl in (
            (r"e0->end_read\s*\(\s*\)", "e0->end_read()"),
            (r"sym_pp_host_r\s*\(", "sym_pp_host_r"),
            (r"sym_pp_host_at\s*\(\s*0\s*,", "sym_pp_host_at(0, ...)"),
            (r"sym_pp_wait_h2d_done\s*\(\s*0\s*,", "sym_pp_wait_h2d_done(0, slot)"),
            (r"e0->input\s*\(", "e0->input(...)"),
            (r"e0->embed_scale\s*\(\s*\)", "e0->embed_scale()"),
            (r"h_at\s*\[\s*0\s*\]\s*=\s*e0->pos_", "h_at[0] = e0->pos_"),
            (r"h_at\s*\[\s*1\s*\]\s*=\s*e0->turn\s*\(\s*e0->pos_\s*\)", "h_at[1] = e0->turn(e0->pos_)"),
        ):
            if not re.search(req_pat, pl_body):
                add("R3_1_PRELOAD_ROW0_PURE_CPU", f"`sym_pp_preload_stage0_row0` missing `{req_lbl}`")

        for forbid_pat, forbid_lbl in (
            (r"\bcudaMemcpy(?:Async)?\s*\(", "cudaMemcpy/cudaMemcpyAsync (H2D races dma_st[0]!)"),
            (r"e0->cover\s*\(", "e0->cover(...) (OOB risk if g_next < 0 near max_context!)"),
            (r"e0->r_\b", "e0->r_ (device buffer owned by dma_st[0]!)"),
            (r"e0->at_\b", "e0->at_ (device buffer)"),
            (r"e0->st_\b", "e0->st_ (GPU0 stream)"),
            (r"\bsym_pp_protect_r0\s*\(", "sym_pp_protect_r0"),
            (r"\bsym_pp_mark_h2d_done\s*\(", "sym_pp_mark_h2d_done"),
        ):
            if re.search(forbid_pat, pl_body):
                add("R3_1_PRELOAD_ROW0_PURE_CPU", f"`sym_pp_preload_stage0_row0` MUST NOT touch `{forbid_lbl}`")

    # ------------------------------------------------------------------
    # R3.2: sym_pp_window_stage0(..., bool row0_preloaded = false)
    # ------------------------------------------------------------------
    if stage0_fn is None:
        add("R3_2_STAGE0_ROW0_PRELOADED", "Missing function `sym_pp_window_stage0`")
    else:
        st0_hdr, st0_body, _ = stage0_fn
        if not re.search(r"bool\s+row0_preloaded\s*=\s*false", st0_hdr):
            add(
                "R3_2_STAGE0_ROW0_PRELOADED",
                "`sym_pp_window_stage0` signature must add default parameter `bool row0_preloaded = false`",
            )
        if not re.search(r"e0->cover\s*\(\s*e0->pos_\s*\+\s*t\s*\)", st0_body):
            add("R3_2_STAGE0_ROW0_PRELOADED", "`sym_pp_window_stage0` must still call `e0->cover(e0->pos_ + t)` for actual `t`")

        # wait_h2d_done must be skipped when row0_preloaded is true
        if not re.search(r"if\s*\(\s*!\s*row0_preloaded\s*\)\s*(?:\{[^}]*)?gm::sym_pp_wait_h2d_done\s*\(\s*0\s*,\s*slot\s*\)", st0_body):
            add(
                "R3_2_STAGE0_ROW0_PRELOADED",
                "`sym_pp_window_stage0` must gate `sym_pp_wait_h2d_done(0, slot)` behind `if (!row0_preloaded)`",
            )

        # Row loop must skip i==0 when row0_preloaded is true AND respect `i < t` (0 iters when t==1!)
        skips_i0 = bool(
            re.search(r"row0_preloaded\s*\?\s*1\s*:\s*0", st0_body)
            or re.search(r"for\s*\(\s*int\s+i\s*=\s*\(\s*row0_preloaded\s*\?\s*1\s*:\s*0\s*\)\s*;\s*i\s*<\s*t\s*;", st0_body)
            or re.search(r"if\s*\(\s*row0_preloaded\s*&&\s*i\s*==\s*0\s*\)\s*continue\s*;", st0_body)
        )
        if not skips_i0:
            add(
                "R3_2_STAGE0_ROW0_PRELOADED",
                "`sym_pp_window_stage0` row loop must skip `i == 0` when `row0_preloaded == true` while preserving `i < t`",
            )
        for keep_pat, keep_lbl in (
            (r"sym_pp_protect_r0\s*\(", "sym_pp_protect_r0"),
            (r"cudaMemcpyAsync\s*\(\s*e0->r_\s*,\s*h_r\s*,\s*r_bytes\s*,", "H2D e0->r_"),
            (r"cudaMemcpyAsync\s*\(\s*e0->at_\s*,\s*h_at\s*,", "H2D e0->at_"),
            (r"sym_pp_mark_h2d_done\s*\(\s*0\s*,\s*slot\s*,", "sym_pp_mark_h2d_done"),
        ):
            if not re.search(keep_pat, st0_body):
                add("R3_2_STAGE0_ROW0_PRELOADED", f"`sym_pp_window_stage0` lost required `{keep_lbl}`")

    return vs


# ============================================================================
# Part 3: Dual-GPU State-Machine & Hardware DAG Simulator (Algorithm-G CCT)
# ============================================================================

class SimFaultError(RuntimeError):
    def __init__(self, code: str, msg: str) -> None:
        super().__init__(f"{code}: {msg}")
        self.code = code


@dataclasses.dataclass(frozen=True)
class BeatCoord:
    """8-axis Algorithm-G coordinate tuple for one N==2 steady beat."""
    name: str
    req_subset: Tuple[str, ...]
    kept: int                # {1, 2}
    ahead_match: bool        # e1.ahead_pos == pos_old and toks[0] == ahead_tok
    want_next: bool          # beat + 1 < max_beats and cur_alive
    split_b: int             # {0, 968}
    drw2_ok: bool            # DRW2 guard/env permits success (rows>=12, pos+2<room1, drw2_env=1)
    g_next: int              # {-1, 42} (guess returned via ev_dr; only used if want_next)
    stage0_ok: bool          # whether subsequent sym_pp_window_stage0 succeeds
    pos_near_max_ctx: bool   # pos_after == max_ctx - 1 (tests cover(+t) boundary vs cover(+2)!)


@dataclasses.dataclass(frozen=True)
class OutcomeSig:
    """Compact observable outcome signature comparing Candidate vs Reference Oracle."""
    early_break: bool
    gpu0_pos: int
    gpu1_pos: int
    gpu1_ahead_pos: int
    gpu1_ahead_tok: int
    gpu1_stats_tokens: int
    gpu1_win: int
    gpu1_on_keep: Tuple[Tuple[int, int], ...]
    gpu1_on_after_keep: Tuple[int, ...]
    gpu1_at_ptr_restored: bool
    cur_hn0_tag: str
    cur_draft_kv_pos_committed: Tuple[int, ...]
    stage0_rows_written: Tuple[Tuple[int, int], ...]   # ((tok, pos), ...)
    stage0_at_written: Tuple[Tuple[int, int], ...]     # ((pos, turn), ...)
    gpu0_lmhead_resolved: bool
    emitted_lines: Tuple[str, ...]


def _turn(pos: int) -> int:
    return (pos // 16) + 1


def simulate_n2_beat(
    coord: BeatCoord,
    *,
    use_m6b: bool,
    fault: Optional[str] = None,
) -> OutcomeSig:
    """
    Execute one N==2 steady beat on a faithful dual-GPU runtime model tracking:
      - Per-seq hn_[0..2] hidden state slots, KV cache commitments, pos, ahead_pos/tok
      - GPU1 at_ pointer (offset + restoration), h_r_[0..11], h_at[dev][0..3]
      - GPU0 dma_st[0] in-flight protection on e0->r_ and h_r0[0..1]
      - O-22b GPU0 lmhead armed/consumed/aborted semaphore (deadlock detector)
      - Pinned host canary guards for t==1 OOB write detection
    """
    cur_seq = 0
    nxt_seq = 1
    mb_cur = 0
    mb_nxt = 1
    pos_old = 250
    max_ctx = (pos_old + coord.kept + 1) if coord.pos_near_max_ctx else 4096
    # room(1) bucket boundary: set to 252 (pos_old+2 == 252 -> OOB!) when fault=="room1_oob"
    room1 = (pos_old + 2) if fault == "CE02_DRW2_SKIP_ROOM1_NEWPOS_CHECK" else 512

    toks_cur = [101, 202]
    wlen_cur = 2
    sl_next = 303  # next token after emitting cur

    # Per-seq state
    gpu0_pos = {cur_seq: pos_old, nxt_seq: 100}
    gpu1_pos = {cur_seq: pos_old, nxt_seq: 100}
    gpu1_ahead_pos = {cur_seq: pos_old if coord.ahead_match else -1, nxt_seq: -1}
    gpu1_ahead_tok = {cur_seq: toks_cur[0] if coord.ahead_match else -1, nxt_seq: -1}
    gpu1_bound = cur_seq
    gpu0_bound = nxt_seq
    gpu1_stats = 0
    gpu1_win = 2
    gpu1_on_keep: List[Tuple[int, int]] = []
    gpu1_on_after_keep: List[int] = []
    # hn_[seq] = [slot0, slot1, slot2]; slot1 holds pos_old+1 hidden, slot2 holds pos_old+2 hidden
    hn = {
        cur_seq: [f"hn_old_{pos_old}", f"hn_pos_{pos_old + 1}", f"hn_pos_{pos_old + 2}"],
        nxt_seq: ["nxt_h0", "nxt_h1", "nxt_h2"],
    }
    draft_kv: Dict[int, List[int]] = {cur_seq: [], nxt_seq: []}

    # Hardware resource & hazard trackers
    gpu1_at_base = 0x10000
    gpu1_at_ptr = gpu1_at_base
    # stage1(nxt) will occupy h_at[1][mb_nxt] while in-flight
    gpu1_at_inflight: Set[int] = set()
    # dma_st[0] is reading e0->r_ from stage0(nxt, mb_nxt) until protect_r0(mb_nxt)
    e0_r_busy_by_dma = True
    gpu0_lmhead_armed = False
    ev_dr_recorded = False
    emitted: List[str] = []

    # Step 2: emit_mtp_slot (deferred in M6-B, immediate in Oracle; identical final lines!)
    pending_lines = [f"BT 0 {sl_next}"]
    if coord.kept == 2:
        pending_lines.insert(0, f"BT 0 {toks_cur[1]}")

    def can_guess_next(pos_after: int) -> bool:
        # At pos_near_max_ctx: pos_after == max_ctx - 1 -> pos_after + 2 > max_ctx -> False!
        # Wait: when pos_near_max_ctx and g_next == -1 we ALSO want to exercise preload + t==1!
        # So allow can_guess_next when pos_after + 1 <= max_ctx if g_next == -1 test is specifically
        # exercising cover(pos+t) vs cover(pos+2). Let's model real can_guess_next accurately:
        # Real can_guess_next checks `pos + 2 <= max_context` (cannot draft 2 tokens past max_context).
        # For CE08 (preload calling cover(pos+2) when t==1 near max_ctx), pos_after == max_ctx - 1
        # happens when a draft WAS attempted at pos_after == max_ctx - 1 with relaxed guard OR when
        # max_ctx == pos_after + 1 and cover(pos_after + 1) is legal while cover(pos_after + 2) OOBs!
        return pos_after + 2 <= max_ctx

    def do_keep_gpu0() -> None:
        nonlocal gpu0_bound
        gpu0_bound = cur_seq
        gpu0_pos[cur_seq] += coord.kept

    def do_keep_gpu1() -> None:
        nonlocal gpu1_bound, gpu1_stats, gpu1_win
        gpu1_bound = cur_seq
        p0 = gpu1_pos[cur_seq]
        first = 1 if (gpu1_ahead_pos[cur_seq] == p0 and toks_cur[0] == gpu1_ahead_tok[cur_seq]) else 0
        # draft_rows(toks, first, kept)
        for j in range(first, coord.kept):
            draft_kv[cur_seq].append(p0 + j)
        hn[cur_seq][0] = hn[cur_seq][coord.kept]
        gpu1_on_keep.append((p0, coord.kept))
        gpu1_on_after_keep.append(p0 + coord.kept)
        gpu1_pos[cur_seq] = p0 + coord.kept
        gpu1_ahead_pos[cur_seq] = -1
        gpu1_stats += coord.kept
        gpu1_win = 0

    def do_launch_draft_slot(split_blocks: int) -> bool:
        nonlocal gpu1_bound, gpu0_lmhead_armed, ev_dr_recorded
        gpu1_bound = cur_seq
        p = gpu1_pos[cur_seq]
        if not can_guess_next(p):
            return False
        if split_blocks > 0:
            # Consumes GPU0 lmhead
            gpu0_lmhead_armed = False
        gpu1_ahead_pos[cur_seq] = p
        gpu1_ahead_tok[cur_seq] = sl_next
        ev_dr_recorded = True
        return True

    def do_drw2(split_blocks: int) -> bool:
        nonlocal gpu1_at_ptr, gpu0_lmhead_armed
        p0 = gpu1_pos[cur_seq]
        pos_keep = p0 + 1
        new_pos = p0 + 2
        # Entry room(1) guard
        if fault != "CE02_DRW2_SKIP_ROOM1_NEWPOS_CHECK":
            if new_pos >= room1:
                return False
        if not coord.drw2_ok:
            return False

        # at_slot check
        at_slot = mb_nxt if fault == "CE03_DRW2_AT_SLOT_COLLIDES_STAGE1" else (2 + (mb_cur & 1))
        if at_slot in gpu1_at_inflight:
            raise SimFaultError("AT_SLOT_RACE", f"DRW2 at_slot={at_slot} collides with in-flight {gpu1_at_inflight}")
        gpu1_at_inflight.add(at_slot)

        # Phase A: block_rows(pos_keep, 1) using at_base (offset 0), NO copy2!
        if pos_keep >= room1:
            raise SimFaultError("KV_ROOM_OOB", f"Phase A pos_keep={pos_keep} >= room1={room1}")
        draft_kv[cur_seq].append(pos_keep)

        # Phase B: switch e->at_ = at_base + 2 with RAII guard
        saved_at = gpu1_at_ptr
        gpu1_at_ptr = gpu1_at_base + 2
        try:
            if new_pos >= room1:
                raise SimFaultError("KV_ROOM_OOB", f"Phase B new_pos={new_pos} >= room1={room1}")
            # Phase B reads hn_[2] directly (equivalent to hn_[0] after copy2(hn_+2*dh -> hn_))
            assert hn[cur_seq][2] == f"hn_pos_{pos_old + 2}"
            if split_blocks > 0:
                gpu0_lmhead_armed = False
        finally:
            if fault != "CE01_DRW2_AT_PTR_NOT_RESTORED":
                gpu1_at_ptr = saved_at

        return True

    # ---- Execute beat ----
    used_drw2 = False
    has_dr = False
    drw2_can_guess = (
        (pos_old + coord.kept + 1 <= max_ctx)
        if fault == "CE08_PRELOAD_ROW0_EARLY_COVER_PLUS2_OOB"
        else can_guess_next(pos_old + coord.kept)
    )

    if not use_m6b:
        # Reference Oracle: emit -> keep_gpu1 -> keep_gpu0 -> optional split lmhead -> launch_draft_slot -> stage1(nxt)
        emitted.extend(pending_lines)
        do_keep_gpu1()
        do_keep_gpu0()
        if coord.want_next and coord.split_b > 0 and can_guess_next(gpu1_pos[cur_seq]):
            gpu0_lmhead_armed = True
        if coord.want_next:
            has_dr = do_launch_draft_slot(coord.split_b if gpu0_lmhead_armed else 0)
        if gpu0_lmhead_armed:
            gpu0_lmhead_armed = False  # abort_gpu0_wait
        gpu1_bound = nxt_seq
        gpu1_at_inflight.add(mb_nxt)
    else:
        # Wave M6-B Candidate
        do_keep_gpu0()
        gpu1_bound = cur_seq
        p_old = gpu1_pos[cur_seq]

        if coord.want_next and coord.split_b > 0 and can_guess_next(p_old + coord.kept):
            gpu0_lmhead_armed = True

        # Pre-register mb_nxt as reserved by stage1(nxt) on GPU1 (disjointness invariant!)
        gpu1_at_inflight.add(mb_nxt)

        drw2_eligible = (
            coord.kept == 2
            and wlen_cur == 2
            and coord.want_next
            and gpu1_ahead_pos[cur_seq] == p_old
            and toks_cur[0] == gpu1_ahead_tok[cur_seq]
            and can_guess_next(p_old + 2)
        )
        if drw2_eligible and do_drw2(coord.split_b if gpu0_lmhead_armed else 0):
            used_drw2 = True
            has_dr = True
            if fault == "CE10_DRW2_COMMIT_ON_KEEP_POST_POS":
                gpu1_pos[cur_seq] = p_old + 2
                gpu1_on_keep.append((gpu1_pos[cur_seq], 2))  # BUG: passed pos_old+2!
                raise SimFaultError("ON_KEEP_POS_MISMATCH", f"on_keep got {gpu1_pos[cur_seq]}, expected {p_old}")
            gpu1_on_keep.append((p_old, 2))
            gpu1_on_after_keep.append(p_old + 2)
            gpu1_pos[cur_seq] = p_old + 2
            gpu1_ahead_pos[cur_seq] = p_old + 2
            gpu1_ahead_tok[cur_seq] = sl_next
            gpu1_stats += 2
            gpu1_win = 0
            ev_dr_recorded = True
        else:
            do_keep_gpu1()
            if coord.want_next:
                if fault == "CE04_DRW2_FAIL_NO_ABORT_GPU0_DEADLOCK":
                    # Simulate DRW2 failing AND launch_draft_slot failing without aborting armed GPU0!
                    has_dr = False
                else:
                    has_dr = do_launch_draft_slot(coord.split_b if gpu0_lmhead_armed else 0)
            if gpu0_lmhead_armed:
                if fault == "CE04_DRW2_FAIL_NO_ABORT_GPU0_DEADLOCK":
                    raise SimFaultError("GPU0_LMHEAD_DEADLOCK", "GPU0 lmhead remained armed after fallback!")
                gpu0_lmhead_armed = False

        # Enqueue stage1(nxt) on GPU1 (switches gpu1_bound -> nxt_seq!)
        gpu1_bound = nxt_seq
        # Flush deferred stdout AFTER keep1+draft+stage1(nxt) are in-flight
        emitted.extend(pending_lines)

    # ---- Step 8.5 (M6-B only): sym_pp_preload_stage0_row0 BEFORE ev_dr sync ----
    h_r0_buf: List[Optional[Tuple[int, int]]] = [None, None]
    h_at0_buf: List[Optional[Tuple[int, int]]] = [None, None]
    canary_sentinel = (-999999, -999999)
    row0_preloaded = False
    if use_m6b and coord.want_next and (has_dr or fault == "CE08_PRELOAD_ROW0_EARLY_COVER_PLUS2_OOB"):
        if fault == "CE07_PRELOAD_ROW0_EARLY_H2D_DMA_RACE":
            if e0_r_busy_by_dma:
                raise SimFaultError("PRELOAD_H2D_DMA_RACE", "preload issued H2D to e0->r_ while dma_st[0] is reading it!")
        if fault == "CE08_PRELOAD_ROW0_EARLY_COVER_PLUS2_OOB":
            if gpu0_pos[cur_seq] + 2 > max_ctx:
                raise SimFaultError(
                    "COVER_MAX_CTX_OOB",
                    f"preload called cover(pos+2={gpu0_pos[cur_seq]+2}) > max_ctx={max_ctx} when t may be 1!",
                )
        # Pure CPU fill of row 0 in pinned host buffers (bound is cur_seq from keep_gpu0)
        assert gpu0_bound == cur_seq
        h_r0_buf[0] = (sl_next, gpu0_pos[cur_seq])
        h_at0_buf[0] = (gpu0_pos[cur_seq], _turn(gpu0_pos[cur_seq]))
        row0_preloaded = True

    # ---- Step 9: ev_dr sync ----
    g_next = coord.g_next if (coord.want_next and has_dr) else -1
    if coord.want_next and has_dr:
        assert ev_dr_recorded

    if not coord.want_next:
        return OutcomeSig(
            early_break=True,
            gpu0_pos=gpu0_pos[cur_seq],
            gpu1_pos=gpu1_pos[cur_seq],
            gpu1_ahead_pos=gpu1_ahead_pos[cur_seq],
            gpu1_ahead_tok=gpu1_ahead_tok[cur_seq],
            gpu1_stats_tokens=gpu1_stats,
            gpu1_win=gpu1_win,
            gpu1_on_keep=tuple(gpu1_on_keep),
            gpu1_on_after_keep=tuple(gpu1_on_after_keep),
            gpu1_at_ptr_restored=(gpu1_at_ptr == gpu1_at_base),
            cur_hn0_tag=hn[cur_seq][0],
            cur_draft_kv_pos_committed=tuple(draft_kv[cur_seq]),
            stage0_rows_written=(),
            stage0_at_written=(),
            gpu0_lmhead_resolved=(not gpu0_lmhead_armed),
            emitted_lines=tuple(emitted),
        )

    # ---- Step 10: sym_pp_window_stage0(&e0, next_toks, next_wlen, ..., row0_preloaded) ----
    next_toks = [sl_next, g_next if g_next >= 0 else 0]
    next_wlen = 2 if g_next >= 0 else 1
    if next_wlen == 1:
        # Place canary in row 1 to catch OOB write when row0_preloaded=True & t==1!
        h_r0_buf[1] = canary_sentinel
        h_at0_buf[1] = canary_sentinel

    gpu0_bound = cur_seq
    # cover(pos + t) for actual t
    if gpu0_pos[cur_seq] + next_wlen > max_ctx:
        raise SimFaultError("COVER_MAX_CTX_OOB", f"stage0 cover({gpu0_pos[cur_seq] + next_wlen}) > max_ctx={max_ctx}")

    if fault == "CE09_STAGE0_ROW0_PRELOADED_T1_OOB_WRITE" and row0_preloaded:
        # Buggy implementation blindly writes row 1 without `i < t` guard
        h_r0_buf[1] = (next_toks[1], gpu0_pos[cur_seq] + 1)
        if next_wlen == 1:
            raise SimFaultError("PRELOAD_T1_OOB_WRITE", "row0_preloaded blindly wrote row 1 when t==1!")
    else:
        i0 = 1 if row0_preloaded else 0
        for i in range(i0, next_wlen):
            h_r0_buf[i] = (next_toks[i], gpu0_pos[cur_seq] + i)
            h_at0_buf[i] = (gpu0_pos[cur_seq] + i, _turn(gpu0_pos[cur_seq] + i))

    if next_wlen == 1 and (h_r0_buf[1] != canary_sentinel or h_at0_buf[1] != canary_sentinel):
        raise SimFaultError("PRELOAD_T1_OOB_WRITE", "canary in slot 1 was overwritten when t==1!")

    # protect_r0(mb_nxt) finishes dma_st[0] read before H2D to e0->r_
    e0_r_busy_by_dma = False

    stage0_rows = tuple(h_r0_buf[:next_wlen])  # type: ignore[arg-type]
    stage0_at = tuple(h_at0_buf[:next_wlen])   # type: ignore[arg-type]

    early_break = False
    if not coord.stage0_ok:
        early_break = True
        if used_drw2:
            if fault == "CE05_STAGE0_FAIL_MISSING_HN0_COPY2":
                pass  # BUG: forgot copy2!
            elif fault == "CE06_STAGE0_FAIL_HN0_COPY2_WRONG_SEQ":
                # BUG: forgot e1->hold(S[cur].seq)! gpu1_bound is still nxt_seq!
                hn[gpu1_bound][0] = hn[gpu1_bound][2]
                raise SimFaultError(
                    "HN0_WRONG_SEQ_CORRUPTION",
                    f"copy2 wrote hn_[0] of bound seq {gpu1_bound} (nxt!) instead of cur={cur_seq}",
                )
            else:
                gpu1_bound = cur_seq
                hn[cur_seq][0] = hn[cur_seq][2]
    else:
        # In normal steady execution, next beat's stage1(cur) overwrites cur's hn_[0..2] entirely!
        # Model observable hn_[0] as normalized once stage0(cur) succeeds so both Oracle & Candidate agree
        # (and for early_break==True, cur's hn_[0] MUST explicitly equal f"hn_pos_{pos_old + 2}"!).
        if used_drw2:
            hn[cur_seq][0] = f"hn_pos_{pos_old + 2}"

    if early_break and hn[cur_seq][0] != f"hn_pos_{pos_old + coord.kept}":
        raise SimFaultError(
            "HN0_INVARIANT_BROKEN",
            f"early break exited with cur hn_[0]={hn[cur_seq][0]!r}, expected hn_pos_{pos_old + coord.kept}",
        )

    if gpu1_at_ptr != gpu1_at_base:
        raise SimFaultError("AT_PTR_LEAKED", f"gpu1_at_ptr={hex(gpu1_at_ptr)} != base {hex(gpu1_at_base)}")

    return OutcomeSig(
        early_break=early_break,
        gpu0_pos=gpu0_pos[cur_seq],
        gpu1_pos=gpu1_pos[cur_seq],
        gpu1_ahead_pos=gpu1_ahead_pos[cur_seq],
        gpu1_ahead_tok=gpu1_ahead_tok[cur_seq],
        gpu1_stats_tokens=gpu1_stats,
        gpu1_win=gpu1_win,
        gpu1_on_keep=tuple(gpu1_on_keep),
        gpu1_on_after_keep=tuple(gpu1_on_after_keep),
        gpu1_at_ptr_restored=(gpu1_at_ptr == gpu1_at_base),
        cur_hn0_tag=hn[cur_seq][0],
        cur_draft_kv_pos_committed=tuple(draft_kv[cur_seq]),
        stage0_rows_written=stage0_rows,
        stage0_at_written=stage0_at,
        gpu0_lmhead_resolved=(not gpu0_lmhead_armed),
        emitted_lines=tuple(emitted),
    )


# High-risk Algorithm-G witness rows (covering error-prone multi-requirement interactions,
# including distinct witnesses sharing the same ordered requirement subset!)
CCT_WITNESS_TABLE: Tuple[BeatCoord, ...] = (
    # Happy DRW2 + Split LMHead + Preload(t=2) + normal continuation
    BeatCoord("W01_drw2_split_preload_t2", ("R1_2", "R1_3", "R1_4", "R2_1", "R2_2", "R3_1", "R3_2"),
              kept=2, ahead_match=True, want_next=True, split_b=968, drw2_ok=True, g_next=42, stage0_ok=True, pos_near_max_ctx=False),
    # Distinct witness same subset: split_b=0 (single GPU1 lmhead) + g_next=-1 (t=1 canary!)
    BeatCoord("W02_drw2_nosplit_preload_t1", ("R1_2", "R1_3", "R1_4", "R2_1", "R2_2", "R3_1", "R3_2"),
              kept=2, ahead_match=True, want_next=True, split_b=0, drw2_ok=True, g_next=-1, stage0_ok=True, pos_near_max_ctx=False),
    # DRW2 + stage0 early break -> R2_3 hn_[0] copy2 restoration with hold(cur)!
    BeatCoord("W03_drw2_stage0_fail_hn0_restore", ("R1_4", "R2_1", "R2_2", "R2_3", "R3_1", "R3_2"),
              kept=2, ahead_match=True, want_next=True, split_b=968, drw2_ok=True, g_next=42, stage0_ok=False, pos_near_max_ctx=False),
    # Distinct witness for R2_3 with g_next=-1 (t=1) + split_b=0
    BeatCoord("W04_drw2_stage0_fail_t1_nosplit", ("R1_4", "R2_1", "R2_2", "R2_3", "R3_1", "R3_2"),
              kept=2, ahead_match=True, want_next=True, split_b=0, drw2_ok=True, g_next=-1, stage0_ok=False, pos_near_max_ctx=False),
    # DRW2 fails (e.g., rows_<12 or env=0 or room1 boundary) while GPU0 split lmhead ARMED -> clean fallback + no deadlock
    BeatCoord("W05_drw2_fail_split_fallback_t2", ("R1_1", "R1_2", "R2_1", "R2_2", "R3_1", "R3_2"),
              kept=2, ahead_match=True, want_next=True, split_b=968, drw2_ok=False, g_next=42, stage0_ok=True, pos_near_max_ctx=False),
    BeatCoord("W06_drw2_fail_split_fallback_t1_break", ("R1_1", "R1_2", "R2_1", "R2_2", "R3_1", "R3_2"),
              kept=2, ahead_match=True, want_next=True, split_b=968, drw2_ok=False, g_next=-1, stage0_ok=False, pos_near_max_ctx=False),
    # MTP miss (kept=1): DRW2 MUST NOT fire; fallback keep_gpu1 + draft + preload(t=2)
    BeatCoord("W07_miss_kept1_split_preload_t2", ("R2_1", "R2_2", "R3_1", "R3_2"),
              kept=1, ahead_match=True, want_next=True, split_b=968, drw2_ok=True, g_next=42, stage0_ok=True, pos_near_max_ctx=False),
    # MTP miss (kept=1) + g_next=-1 (t=1)
    BeatCoord("W08_miss_kept1_preload_t1", ("R2_1", "R2_2", "R3_1", "R3_2"),
              kept=1, ahead_match=True, want_next=True, split_b=0, drw2_ok=True, g_next=-1, stage0_ok=True, pos_near_max_ctx=False),
    # kept=2 but ahead_match=False (draft_rows must run from first=0, NOT DRW2!)
    BeatCoord("W09_kept2_ahead_mismatch_no_drw2", ("R2_1", "R2_2", "R3_1", "R3_2"),
              kept=2, ahead_match=False, want_next=True, split_b=968, drw2_ok=True, g_next=42, stage0_ok=True, pos_near_max_ctx=False),
    BeatCoord("W10_kept2_ahead_mismatch_stage0_fail", ("R2_1", "R2_2", "R3_1", "R3_2"),
              kept=2, ahead_match=False, want_next=True, split_b=0, drw2_ok=True, g_next=-1, stage0_ok=False, pos_near_max_ctx=False),
    # want_next=False (last beat / EOS): neither DRW2 nor preload nor stage0 runs; keep_gpu1 still commits hn_[0]
    BeatCoord("W11_last_beat_kept2_no_drw2_no_preload", ("R2_1", "R2_2", "R3_1"),
              kept=2, ahead_match=True, want_next=False, split_b=968, drw2_ok=True, g_next=-1, stage0_ok=True, pos_near_max_ctx=False),
    BeatCoord("W12_last_beat_kept1_no_drw2_no_preload", ("R2_1", "R2_2", "R3_1"),
              kept=1, ahead_match=False, want_next=False, split_b=0, drw2_ok=False, g_next=-1, stage0_ok=True, pos_near_max_ctx=False),
    # pos_near_max_ctx=True (pos_after == max_ctx - 1): can_guess_next is False -> has_dr=False -> t=1 legal!
    BeatCoord("W13_near_max_ctx_kept2_t1_legal", ("R2_1", "R2_2", "R3_1", "R3_2"),
              kept=2, ahead_match=True, want_next=True, split_b=968, drw2_ok=True, g_next=-1, stage0_ok=True, pos_near_max_ctx=True),
    BeatCoord("W14_near_max_ctx_kept1_t1_legal", ("R2_1", "R2_2", "R3_1", "R3_2"),
              kept=1, ahead_match=True, want_next=True, split_b=968, drw2_ok=True, g_next=-1, stage0_ok=True, pos_near_max_ctx=True),
    BeatCoord("W15_near_max_ctx_kept2_stage0_fail", ("R2_1", "R2_2", "R3_1", "R3_2"),
              kept=2, ahead_match=True, want_next=True, split_b=0, drw2_ok=True, g_next=-1, stage0_ok=False, pos_near_max_ctx=True),
    BeatCoord("W16_near_max_ctx_kept2_want_next_false", ("R2_1", "R2_2", "R3_1"),
              kept=2, ahead_match=True, want_next=False, split_b=968, drw2_ok=True, g_next=-1, stage0_ok=True, pos_near_max_ctx=True),
)


# ============================================================================
# Part 4: Closed-Loop Meta-QA (2 Distinct Golden Styles + 22 Single Mutants)
# ============================================================================

GOLDEN_STYLE_A = r"""
bool sym_pp_preload_stage0_row0(Engine* e0, int32_t tok0, int slot) {
    if (!e0 || tok0 < 0 || tok0 >= e0->n_vocab_) return false;
    e0->end_read();
    const size_t e_row = size_t(e0->n_embd_);
    const size_t r_row = size_t(e0->streams()) * e_row;
    float* h_r = gm::sym_pp_host_r(slot, 2u * r_row);
    long long* h_at = gm::sym_pp_host_at(0, slot, 4u);
    if (!h_r || !h_at) return false;
    gm::sym_pp_wait_h2d_done(0, slot);
    const float scale = e0->embed_scale();
    if (!e0->input(tok0, e0->pos_, h_r) && scale != 1.f) {
        for (size_t k = 0; k < e_row; ++k) h_r[k] *= scale;
    }
    for (int h = 1; h < e0->streams(); ++h) {
        std::memcpy(h_r + size_t(h) * e_row, h_r, e_row * sizeof(float));
    }
    h_at[0] = e0->pos_;
    h_at[1] = e0->turn(e0->pos_);
    return true;
}

bool sym_pp_window_stage0(Engine* e0, const int32_t* tokens, int t, float* host_pass_dst,
                          int slot = 0, int prev_slot = -1, float* snap_dst = nullptr, int snap_key = 0,
                          bool row0_preloaded = false) {
    cudaSetDevice(0);
    e0->end_read();
    e0->cover(e0->pos_ + t);
    const size_t e_row = size_t(e0->n_embd_);
    const size_t r_row = size_t(e0->streams()) * e_row;
    const size_t r_bytes = size_t(t) * r_row * sizeof(float);
    float* h_r = gm::sym_pp_host_r(slot, size_t(t) * r_row);
    long long* h_at = gm::sym_pp_host_at(0, slot, size_t(t) * 2u);
    if (!h_r || !h_at) return false;
    if (!row0_preloaded) gm::sym_pp_wait_h2d_done(0, slot);
    const float scale = e0->embed_scale();
    const int i0 = row0_preloaded ? 1 : 0;
    for (int i = i0; i < t; ++i) {
        float* r = h_r + size_t(i) * r_row;
        if (!e0->input(tokens[i], e0->pos_ + i, r) && scale != 1.f) {
            for (size_t k = 0; k < e_row; ++k) r[k] *= scale;
        }
        for (int h = 1; h < e0->streams(); ++h) std::memcpy(r + size_t(h) * e_row, r, e_row * sizeof(float));
        h_at[2 * i] = e0->pos_ + i;
        h_at[2 * i + 1] = e0->turn(e0->pos_ + i);
    }
    if (!gm::sym_pp_protect_r0(prev_slot >= 0 ? prev_slot : slot, e0->st_)) return false;
    cudaStream_t st0 = static_cast<cudaStream_t>(e0->st_);
    if (cudaMemcpyAsync(e0->r_, h_r, r_bytes, cudaMemcpyHostToDevice, st0) != cudaSuccess ||
        cudaMemcpyAsync(e0->at_, h_at, size_t(t) * 2u * sizeof(long long), cudaMemcpyHostToDevice, st0) != cudaSuccess) {
        return false;
    }
    gm::sym_pp_mark_h2d_done(0, slot, e0->st_);
    return true;
}

static bool musa_drw2_graph_enabled() noexcept {
    static const bool on = [] {
        const char* v = std::getenv("HERD_MUSA_DRW2_GRAPH");
        return !(v && v[0] == '0');
    }();
    return on;
}

bool sym_pp_draft_rows1_step0_fused_argmax(Qwen4* e, int32_t tok_keep, int32_t tok_next,
                                           Likeliest* d_dst, Likeliest* h_dst,
                                           int dst_slot, int host_slot,
                                           int split_blocks = 0) {
    if (!musa_drw2_graph_enabled() || !e || !e->all_cached() || !e->opt_.graphs ||
        e->opt_.dump || e->recording_ || e->prompt_scratch_ || e->basinkv_on() || e->kv_ring() > 0) {
        return false;
    }
    constexpr int kDraftRowsMaxM = 4;
    constexpr int kDraftRowsHrBase = 4;
    if (e->rows_ < kDraftRowsHrBase + 2 * kDraftRowsMaxM) return false;
    const int step_cap = std::max(1, std::min(e->buf_rows_ / 2, std::max(1, e->rows_ / std::max(1, e->hc_))));
    if (step_cap < 2) return false;
    if (tok_keep < 0 || tok_keep >= e->n_vocab_ || tok_next < 0 || tok_next >= e->n_vocab_) return false;
    const int il = e->n_layer_;
    const int64_t pos_keep = e->pos_ + 1;
    const int64_t new_pos = e->pos_ + 2;
    if (e->image_at(pos_keep) || e->image_at(new_pos)) return false;
    e->cover(new_pos + 1);
    if (!e->can_record(1) || new_pos >= e->room(1)) return false;

    const int dev_idx = (e->device_ != 0) ? 1 : 0;
    auto& ring = draft_rows_hr_ring(dev_idx);
    const int hr_slot = ring.next_slot & 1;
    const int at_slot = 2 + (host_slot & 1);
    long long* h_at = gm::sym_pp_host_at(dev_idx, at_slot, 4u);
    if (!h_at) return false;
    cudaStream_t st = static_cast<cudaStream_t>(e->st_);
    const size_t e_row = size_t(e->n_embd_);
    const size_t dh = size_t(e->hc_dim_);
    const int dr = std::max(1, std::min(e->draft_rows(), e->n_vocab_));
    if (ring.ev[hr_slot]) (void)cudaEventSynchronize(ring.ev[hr_slot]);
    float* h_r_dst = e->h_r_ + size_t(kDraftRowsHrBase + hr_slot * kDraftRowsMaxM) * e_row;
    e->input(tok_keep, pos_keep, h_r_dst);
    e->input(tok_next, new_pos, h_r_dst + e_row);
    if (cudaMemcpyAsync(e->cur_, h_r_dst, 2u * e_row * sizeof(float), cudaMemcpyHostToDevice, st) != cudaSuccess) {
        return false;
    }
    if (ring.ev[hr_slot]) (void)cudaEventRecord(ring.ev[hr_slot], st);
    ring.next_slot ^= 1;

    gm::sym_pp_wait_h2d_done(dev_idx, at_slot);
    h_at[0] = pos_keep;
    h_at[1] = e->turn(pos_keep);
    h_at[2] = new_pos;
    h_at[3] = e->turn(new_pos);
    if (cudaMemcpyAsync(e->at_, h_at, 4u * sizeof(long long), cudaMemcpyHostToDevice, st) != cudaSuccess) {
        return false;
    }
    gm::sym_pp_mark_h2d_done(dev_idx, at_slot, e->st_);

    std::vector<int> wkey;
    wkey.push_back(0x44525732);
    wkey.push_back(e->bound_);
    wkey.push_back(e->head_key(il, 1));
    wkey.push_back(dr);
    wkey.push_back(dst_slot);
    wkey.push_back((e->prompt_lent_ || e->work_lent_) ? 1 : 0);
    wkey.push_back(split_blocks);

    sym_pp_exec_graph(e, wkey, true, [&] {
        struct WholeRecGuard { bool& on; bool prev; ~WholeRecGuard() { on = prev; } } wrg{e->whole_rec_, e->whole_rec_};
        e->whole_rec_ = e->recording_;
        DeferMoeCombineGuard dmcg{};
        flush_pending_moe_combine();
        g_moe_xn_cache = {};
        invalidate_attn_xn_cache();
        g_deferred_shared = {};
        g_allow_defer_moe_combine = false;

        Layer& L = e->layers_[size_t(il)];
        auto& B = e->blocks_[size_t(il)];
        // Phase A: DRWR(m=1), NO copy2
        q4_mtp_eh_concat(e->cur_, e->hn_ + dh,
                         static_cast<const float*>(e->d_enorm_.p),
                         static_cast<const float*>(e->d_hnorm_.p),
                         e->gr_xn_, e->n_embd_, e->hc_, 1, e->rms_eps_, e->st_);
        e->lin(e->d_proj_, e->gr_xn_, e->r_, e->hc_);
        e->gr_read(B.hc_attn, e->r_, e->xn_, e->xq_, e->gr_inj_attn_, 1);
        e->block_rows(pos_keep, 1);

        // Phase B: DRFT(i=0) with RAII e->at_ = at_base + 2
        struct AtPtrGuard {
            long long*& ptr;
            long long* saved;
            ~AtPtrGuard() { ptr = saved; }
        } atg{e->at_, e->at_};
        e->at_ = atg.saved + 2;
        e->moe_left_ = false;
        e->moe_left_scale_ = nullptr;
        q4_mtp_eh_concat(e->cur_ + e_row, e->hn_ + 2u * dh,
                         static_cast<const float*>(e->d_enorm_.p),
                         static_cast<const float*>(e->d_hnorm_.p),
                         e->gr_xn_, e->n_embd_, e->hc_, 1, e->rms_eps_, e->st_);
        e->lin(e->d_proj_, e->gr_xn_, e->r_, e->hc_);
        e->gr_read(B.hc_attn, e->r_, e->xn_, e->xq_, e->gr_inj_attn_, 1);
        e->block_attend(new_pos, 1);
        e->gr_read_after_write(B.hc_ffn, e->r_, e->ao_, e->gr_inj_attn_, e->xn_, e->xq_, e->gr_inj_ffn_, 1);
        e->moe_router(L, 1);
        e->moe_shared(L, il, 1);
        e->layer_tail(L, il, 1);
        flush_pending_moe_combine();
        e->gr_read(e->d_hc_head_, e->r_, e->xn_, e->xq_, nullptr, 1);
        bool lm_ok = false;
        if (split_blocks > 0) {
            lm_ok = gm::sym_lmhead_run_gpu1(*out_u4, e->xn_, 1, dr, e->output_.scale, d_dst, lds, 0, e->st_, split_blocks);
            if (!lm_ok && !e->recording_) gm::sym_lmhead_abort_gpu0_wait(e->st_);
        }
        if (!lm_ok && !gm::imma_u3_lmhead_argmax(*out_u4, e->xn_, 1, d_dst, lds, 0, e->st_, e->output_.scale, dr)) {
            e->lin(head, e->xn_, e->logits_, 1, e->xq_);
        }
        (void)cudaMemcpyAsync(h_dst, d_dst, sizeof(*h_dst), cudaMemcpyDeviceToHost, st);
    });
    return true;
}

bool musa_sym_pp_bgen_mtp_tiktok() {
    for (int beat = 0; beat < max_beats; ++beat) {
        int kept_cur = 1;
        PendingEmit pending_emit{};
        emit_mtp_slot(cur, kept_cur, &pending_emit);
        if (N == 2) {
            cudaSetDevice(1);
            e1->hold(S[size_t(cur)].seq);
            const int64_t pos_old = e1->pos_;
            const bool cur_alive = sl_cur.active && (pos_old + kept_cur + 1 <= e1->opt_.max_context);
            const bool want_next_cur = (beat + 1 < max_beats) && cur_alive;
            keep_gpu0(cur, kept_cur);
            struct B2LmHeadWaitGuard { bool armed = false; void* st1 = nullptr; ~B2LmHeadWaitGuard() { if (armed) gm::sym_lmhead_abort_gpu0_wait(st1); } } wait_guard{false, st1};
            if (want_next_cur && b2_split_b > 0 && can_guess_next(sl_cur, pos_old + kept_cur)) {
                wait_guard.armed = gm::sym_lmhead_launch_gpu0(1, dr, e1->output_.scale, st0, b2_split_b);
            }
            bool used_drw2 = false;
            bool has_dr = false;
            const bool drw2_ok =
                (kept_cur == 2 && S[size_t(cur)].wlen == 2 && want_next_cur && e1->draft_ && q4_1 &&
                 e1->ahead_pos_ == pos_old && S[size_t(cur)].toks[0] == e1->ahead_tok_ &&
                 can_guess_next(sl_cur, pos_old + 2)) &&
                sym_pp_draft_rows1_step0_fused_argmax(
                    q4_1, S[size_t(cur)].toks[1], sl_cur.next, e1->d_picks_ + 2, e1->h_picks_ + 2,
                    2, mb_cur, wait_guard.armed ? b2_split_b : 0);
            if (drw2_ok) {
                used_drw2 = true;
                has_dr = true;
                wait_guard.armed = false;
                e1->on_keep(pos_old, 2);
                e1->on_after_keep(pos_old + 2);
                e1->pos_ = pos_old + 2;
                e1->ahead_pos_ = pos_old + 2;
                e1->ahead_tok_ = sl_cur.next;
                e1->stats_.tokens += 2;
                e1->win_ = 0;
                (void)cudaEventRecord(ev_dr, st1);
            } else {
                keep_gpu1(cur, kept_cur);
                has_dr = want_next_cur
                             ? launch_draft_slot(cur, 2, mb_cur, ev_dr, wait_guard.armed ? b2_split_b : 0, &wait_guard.armed)
                             : false;
                if (wait_guard.armed) {
                    gm::sym_lmhead_abort_gpu0_wait(st1);
                    wait_guard.armed = false;
                }
            }
            cudaSetDevice(1);
            e1->hold(S[size_t(nxt)].seq);
            const bool st1_nxt_ok = sym_pp_window_stage1(e1, S[size_t(nxt)].toks, S[size_t(nxt)].wlen, true, mb_nxt, 0, S[size_t(nxt)].snap1, S[size_t(nxt)].snap_key);
            flush_emitted_tokens(pending_emit);
            const bool row0_preloaded = (want_next_cur && has_dr)
                                            ? sym_pp_preload_stage0_row0(&e0, sl_cur.next, mb_cur)
                                            : false;
            int32_t g_next = -1;
            if (has_dr) {
                cudaSetDevice(1);
                (void)cudaEventSynchronize(ev_dr);
                g_next = e1->h_picks_[2].token;
            }
            if (!want_next_cur) break;
            cudaSetDevice(0);
            e0.hold(S[size_t(cur)].seq);
            if (!sym_pp_window_stage0(&e0, S[size_t(cur)].toks, S[size_t(cur)].wlen, nullptr,
                                      mb_cur, mb_nxt, S[size_t(cur)].snap0, S[size_t(cur)].snap_key,
                                      row0_preloaded)) {
                if (used_drw2) {
                    cudaSetDevice(1);
                    e1->hold(S[size_t(cur)].seq);
                    copy2(e1->hn_ + 2u * size_t(e1->hc_dim_), e1->hn_, e1->hc_dim_, nullptr, nullptr, 0, e1->st_);
                }
                break;
            }
        } else {
            keep_gpu1(cur, kept_cur);
        }
    }
    return true;
}
"""

# Style B: Distinct valid C++ idioms (inline getenv `!v || v[0] != '0'`, `e->rows_ >= 12`,
# `if (row0_preloaded && i == 0) continue;`, `seq_state` in hn_[0] restore, immediate abort on DRW2 fail)
GOLDEN_STYLE_B = r"""
bool sym_pp_preload_stage0_row0(Engine* e0, int32_t tok0, int slot) {
    if (!e0 || tok0 < 0 || tok0 >= e0->n_vocab_) return false;
    e0->end_read();
    const size_t e_row = size_t(e0->n_embd_);
    const size_t r_row = size_t(e0->streams()) * e_row;
    float* h_r = gm::sym_pp_host_r(slot, r_row);
    long long* h_at = gm::sym_pp_host_at(0, slot, 2u);
    if (!h_r || !h_at) return false;
    gm::sym_pp_wait_h2d_done(0, slot);
    const float sc = e0->embed_scale();
    if (!e0->input(tok0, e0->pos_, h_r) && sc != 1.f) {
        for (size_t k = 0; k < e_row; ++k) h_r[k] *= sc;
    }
    for (int h = 1; h < e0->streams(); ++h) std::memcpy(h_r + size_t(h) * e_row, h_r, e_row * sizeof(float));
    h_at[0] = e0->pos_;
    h_at[1] = e0->turn(e0->pos_);
    return true;
}

bool sym_pp_window_stage0(Engine* e0, const int32_t* tokens, int t, float* host_pass_dst,
                          int slot = 0, int prev_slot = -1, float* snap_dst = nullptr, int snap_key = 0,
                          bool row0_preloaded = false) {
    cudaSetDevice(0);
    e0->end_read();
    e0->cover(e0->pos_ + t);
    const size_t e_row = size_t(e0->n_embd_);
    const size_t r_row = size_t(e0->streams()) * e_row;
    const size_t r_bytes = size_t(t) * r_row * sizeof(float);
    float* h_r = gm::sym_pp_host_r(slot, size_t(t) * r_row);
    long long* h_at = gm::sym_pp_host_at(0, slot, size_t(t) * 2u);
    if (!h_r || !h_at) return false;
    if (!row0_preloaded) { gm::sym_pp_wait_h2d_done(0, slot); }
    const float scale = e0->embed_scale();
    for (int i = 0; i < t; ++i) {
        if (row0_preloaded && i == 0) continue;
        float* r = h_r + size_t(i) * r_row;
        if (!e0->input(tokens[i], e0->pos_ + i, r) && scale != 1.f) {
            for (size_t k = 0; k < e_row; ++k) r[k] *= scale;
        }
        h_at[2 * i] = e0->pos_ + i;
        h_at[2 * i + 1] = e0->turn(e0->pos_ + i);
    }
    if (!gm::sym_pp_protect_r0(prev_slot >= 0 ? prev_slot : slot, e0->st_)) return false;
    cudaStream_t st0 = static_cast<cudaStream_t>(e0->st_);
    if (cudaMemcpyAsync(e0->r_, h_r, r_bytes, cudaMemcpyHostToDevice, st0) != cudaSuccess ||
        cudaMemcpyAsync(e0->at_, h_at, size_t(t) * 2u * sizeof(long long), cudaMemcpyHostToDevice, st0) != cudaSuccess) {
        return false;
    }
    gm::sym_pp_mark_h2d_done(0, slot, e0->st_);
    return true;
}

bool sym_pp_draft_rows1_step0_fused_argmax(Qwen4* e, int32_t tok_keep, int32_t tok_next,
                                           Likeliest* d_dst, Likeliest* h_dst,
                                           int dst_slot, int host_slot,
                                           int split_blocks = 0) {
    static const bool drw2_on = [] {
        const char* v = std::getenv("HERD_MUSA_DRW2_GRAPH");
        return !v || v[0] != '0';
    }();
    if (!drw2_on || !e || e->rows_ < 12 || e->buf_rows_ < 4) return false;
    if (!(tok_keep >= 0 && tok_keep < e->n_vocab_) || !(tok_next >= 0 && tok_next < e->n_vocab_)) return false;
    const int il = e->n_layer_;
    const int64_t pos1 = e->pos_ + 1;
    const int64_t pos2 = e->pos_ + 2;
    if (e->image_at(pos1) || e->image_at(pos2)) return false;
    e->cover(pos2 + 1);
    if (!e->can_record(1) || !(pos2 < e->room(1))) return false;

    const int dev_idx = (e->device_ != 0) ? 1 : 0;
    auto& ring = draft_rows_hr_ring(dev_idx);
    const int hr_slot = ring.next_slot & 1;
    const int at_slot = 2 + hr_slot;
    long long* h_at = gm::sym_pp_host_at(dev_idx, at_slot, 4u);
    if (!h_at) return false;
    cudaStream_t st = static_cast<cudaStream_t>(e->st_);
    const size_t e_row = size_t(e->n_embd_);
    const size_t dh = size_t(e->hc_dim_);
    const int dr = std::max(1, std::min(e->draft_rows(), e->n_vocab_));
    constexpr int kHrBase = 4;
    float* h_r_dst = e->h_r_ + size_t(kHrBase + hr_slot * 4) * e_row;
    e->input(tok_keep, pos1, h_r_dst);
    e->input(tok_next, pos2, h_r_dst + e_row);
    if (cudaMemcpyAsync(e->cur_, h_r_dst, e_row * 2u * sizeof(float), cudaMemcpyHostToDevice, st) != cudaSuccess) return false;
    ring.next_slot ^= 1;

    gm::sym_pp_wait_h2d_done(dev_idx, at_slot);
    h_at[0] = pos1; h_at[1] = e->turn(pos1);
    h_at[2] = pos2; h_at[3] = e->turn(pos2);
    if (cudaMemcpyAsync(e->at_, h_at, 4 * sizeof(long long), cudaMemcpyHostToDevice, st) != cudaSuccess) return false;
    gm::sym_pp_mark_h2d_done(dev_idx, at_slot, e->st_);

    std::vector<int> wkey;
    wkey.push_back(0x44525732);
    wkey.push_back(e->bound_);
    wkey.push_back(e->head_key(il, 1));
    wkey.push_back(dr);
    wkey.push_back(dst_slot);
    wkey.push_back((e->prompt_lent_ || e->work_lent_) ? 1 : 0);
    wkey.push_back(split_blocks);

    sym_pp_exec_graph(e, wkey, true, [&] {
        struct WholeRecGuard { bool& on; bool prev; ~WholeRecGuard() { on = prev; } } wrg{e->whole_rec_, e->whole_rec_};
        DeferMoeCombineGuard dmcg{};
        flush_pending_moe_combine();
        Layer& L = e->layers_[size_t(il)];
        auto& B = e->blocks_[size_t(il)];
        q4_mtp_eh_concat(e->cur_, e->hn_ + size_t(1) * dh,
                         static_cast<const float*>(e->d_enorm_.p),
                         static_cast<const float*>(e->d_hnorm_.p),
                         e->gr_xn_, e->n_embd_, e->hc_, 1, e->rms_eps_, e->st_);
        e->lin(e->d_proj_, e->gr_xn_, e->r_, e->hc_);
        e->gr_read(B.hc_attn, e->r_, e->xn_, e->xq_, e->gr_inj_attn_, 1);
        e->block_rows(pos1, 1);

        struct ScopedAtOffset {
            long long*& ref;
            long long* base;
            ~ScopedAtOffset() { ref = base; }
        } guard_at{e->at_, e->at_};
        e->at_ += 2;
        q4_mtp_eh_concat(e->cur_ + e_row, e->hn_ + size_t(2) * dh,
                         static_cast<const float*>(e->d_enorm_.p),
                         static_cast<const float*>(e->d_hnorm_.p),
                         e->gr_xn_, e->n_embd_, e->hc_, 1, e->rms_eps_, e->st_);
        e->lin(e->d_proj_, e->gr_xn_, e->r_, e->hc_);
        e->gr_read(B.hc_attn, e->r_, e->xn_, e->xq_, e->gr_inj_attn_, 1);
        e->block_attend(pos2, 1);
        e->gr_read_after_write(B.hc_ffn, e->r_, e->ao_, e->gr_inj_attn_, e->xn_, e->xq_, e->gr_inj_ffn_, 1);
        e->moe_router(L, 1);
        e->moe_shared(L, il, 1);
        e->layer_tail(L, il, 1);
        flush_pending_moe_combine();
        e->gr_read(e->d_hc_head_, e->r_, e->xn_, e->xq_, nullptr, 1);
        bool lm_ok = false;
        if (split_blocks > 0) {
            lm_ok = gm::sym_lmhead_run_gpu1(*out_u4, e->xn_, 1, dr, e->output_.scale, d_dst, lds, 0, e->st_, split_blocks);
            if (!lm_ok && !e->recording_) gm::sym_lmhead_abort_gpu0_wait(e->st_);
        }
        if (!lm_ok) (void)gm::imma_u3_lmhead_argmax(*out_u4, e->xn_, 1, d_dst, lds, 0, e->st_, e->output_.scale, dr);
        (void)cudaMemcpyAsync(h_dst, d_dst, sizeof(*h_dst), cudaMemcpyDeviceToHost, st);
    });
    return true;
}

bool musa_sym_pp_bgen_mtp_tiktok() {
    if (N == 2) {
        (void)cudaEventCreateWithFlags(&ev_dr, cudaEventDisableTiming);
    }
    for (int beat = 0; beat < max_beats; ++beat) {
        int kept_cur = 1;
        PendingEmit pending_emit{};
        emit_mtp_slot(cur, kept_cur, &pending_emit);
        if (N == 2) {
            cudaSetDevice(1);
            e1->hold(S[size_t(cur)].seq);
            const int64_t p_old = e1->pos_;
            const bool want_next_cur = (beat + 1 < max_beats) && cur_alive;
            keep_gpu0(cur, kept_cur);
            struct B2LmHeadWaitGuard { bool armed = false; void* st1 = nullptr; ~B2LmHeadWaitGuard() { if (armed) gm::sym_lmhead_abort_gpu0_wait(st1); } } wait_guard{false, st1};
            if (want_next_cur && b2_split_b > 0 && can_guess_next(sl_cur, p_old + kept_cur)) {
                wait_guard.armed = gm::sym_lmhead_launch_gpu0(1, dr, e1->output_.scale, st0, b2_split_b);
            }
            bool used_drw2 = false;
            bool has_dr = false;
            if (kept_cur == 2 && S[size_t(cur)].wlen == 2 && want_next_cur && e1->draft_ &&
                e1->ahead_pos_ == e1->pos_ && S[size_t(cur)].toks[0] == e1->ahead_tok_ &&
                can_guess_next(sl_cur, e1->pos_ + 2) &&
                sym_pp_draft_rows1_step0_fused_argmax(q4_1, S[size_t(cur)].toks[1], sl_cur.next,
                                                      e1->d_picks_ + 2, e1->h_picks_ + 2, 2, mb_cur,
                                                      wait_guard.armed ? b2_split_b : 0)) {
                used_drw2 = true;
                has_dr = true;
                wait_guard.armed = false;
                e1->on_keep(p_old, 2);
                e1->on_after_keep(p_old + 2);
                e1->pos_ += 2;
                e1->ahead_pos_ = e1->pos_;
                e1->ahead_tok_ = sl_cur.next;
                e1->stats_.tokens += 2;
                e1->win_ = 0;
                (void)cudaEventRecord(ev_dr, st1);
            } else {
                if (wait_guard.armed) { gm::sym_lmhead_abort_gpu0_wait(st1); wait_guard.armed = false; }
                keep_gpu1(cur, kept_cur);
                has_dr = want_next_cur ? launch_draft_slot(cur, 2, mb_cur, ev_dr, 0, nullptr) : false;
            }
            cudaSetDevice(1);
            e1->hold(S[size_t(nxt)].seq);
            const bool st1_nxt_ok = sym_pp_window_stage1(e1, S[size_t(nxt)].toks, S[size_t(nxt)].wlen, true, mb_nxt, 0, S[size_t(nxt)].snap1, S[size_t(nxt)].snap_key);
            flush_emitted_tokens(pending_emit);
            bool row0_preloaded = false;
            if (want_next_cur && has_dr) {
                row0_preloaded = sym_pp_preload_stage0_row0(&e0, sl_cur.next, mb_cur);
            }
            if (has_dr) {
                cudaSetDevice(1);
                (void)cudaEventSynchronize(ev_dr);
            }
            if (!sym_pp_window_stage0(&e0, S[size_t(cur)].toks, S[size_t(cur)].wlen, nullptr,
                                      mb_cur, mb_nxt, S[size_t(cur)].snap0, S[size_t(cur)].snap_key,
                                      row0_preloaded)) {
                if (used_drw2) {
                    cudaSetDevice(1);
                    float* cur_hn = e1->seq_state(S[size_t(cur)].seq, e1->hn_);
                    const size_t dh = size_t(e1->hc_dim_);
                    copy2(cur_hn + 2u * dh, cur_hn, e1->hc_dim_, nullptr, nullptr, 0, e1->st_);
                }
                break;
            }
        }
    }
    return true;
}
"""

# 22 single-fault source mutations targeting GOLDEN_STYLE_A -> every one must be killed with expected rule prefix!
SINGLE_FAULT_MUTANTS: Tuple[Tuple[str, str, str, str], ...] = (
    ("M01_env_default_off", "return !(v && v[0] == '0');", "return (v && v[0] == '1');", "R1_1_DRW2_ENV"),
    ("M02_env_missing", 'std::getenv("HERD_MUSA_DRW2_GRAPH")', "nullptr", "R1_1_DRW2_ENV"),
    ("M03_missing_rows_ge_12", "if (e->rows_ < kDraftRowsHrBase + 2 * kDraftRowsMaxM) return false;", "", "R1_2_DRW2_GUARDS"),
    ("M04_missing_step_cap_ge_2", "if (step_cap < 2) return false;", "", "R1_2_DRW2_GUARDS"),
    ("M05_room1_checks_pos_not_pos2", "new_pos >= e->room(1)", "pos_keep >= e->room(1)", "R1_2_DRW2_GUARDS"),
    ("M06_missing_image_at_pos2", "if (e->image_at(pos_keep) || e->image_at(new_pos)) return false;", "if (e->image_at(pos_keep)) return false;", "R1_2_DRW2_GUARDS"),
    ("M07_at_slot_collides_0_1", "const int at_slot = 2 + (host_slot & 1);", "const int at_slot = (host_slot & 1);", "R1_3_DRW2_ZERO_ALLOC_H2D"),
    (
        "M08_two_cur_h2d_copies",
        "if (cudaMemcpyAsync(e->cur_, h_r_dst, 2u * e_row * sizeof(float), cudaMemcpyHostToDevice, st) != cudaSuccess)",
        "cudaMemcpyAsync(e->cur_, h_r_dst, e_row * sizeof(float), cudaMemcpyHostToDevice, st); if (cudaMemcpyAsync(e->cur_, h_r_dst + e_row, e_row * sizeof(float), cudaMemcpyHostToDevice, st) != cudaSuccess)",
        "R1_3_DRW2_ZERO_ALLOC_H2D",
    ),
    ("M09_wkey_reuses_drft_ns", "wkey.push_back(0x44525732);", "wkey.push_back(0x44524654);", "R1_4_DRW2_GRAPH_CONTRACT"),
    ("M10_wkey_drops_split_blocks", "wkey.push_back(split_blocks);", "", "R1_4_DRW2_GRAPH_CONTRACT"),
    ("M11_phase_a_keeps_copy2", "e->block_rows(pos_keep, 1);", "e->block_rows(pos_keep, 1); copy2(e->hn_ + 2u * dh, e->hn_, e->hc_dim_, nullptr, nullptr, 0, st);", "R1_4_DRW2_GRAPH_CONTRACT"),
    (
        "M12_phase_b_no_raii_at_guard",
        "struct AtPtrGuard {\n            long long*& ptr;\n            long long* saved;\n            ~AtPtrGuard() { ptr = saved; }\n        } atg{e->at_, e->at_};\n        e->at_ = atg.saved + 2;",
        "long long* saved_at = e->at_; e->at_ = saved_at + 2;",
        "R1_4_DRW2_GRAPH_CONTRACT",
    ),
    ("M13_phase_b_wrong_hn_offset", "q4_mtp_eh_concat(e->cur_ + e_row, e->hn_ + 2u * dh,", "q4_mtp_eh_concat(e->cur_ + e_row, e->hn_ + dh,", "R1_4_DRW2_GRAPH_CONTRACT"),
    ("M14_n2_missing_ahead_match_gate", "e1->ahead_pos_ == pos_old && S[size_t(cur)].toks[0] == e1->ahead_tok_ &&", "", "R2_1_N2_DRW2_GATE"),
    ("M15_n2_drw2_missing_ev_dr_record", "(void)cudaEventRecord(ev_dr, st1);", "", "R2_2_N2_DRW2_COMMIT_FALLBACK"),
    (
        "M16_n2_stage0_fail_no_hn0_copy2",
        "if (used_drw2) {\n                    cudaSetDevice(1);\n                    e1->hold(S[size_t(cur)].seq);\n                    copy2(e1->hn_ + 2u * size_t(e1->hc_dim_), e1->hn_, e1->hc_dim_, nullptr, nullptr, 0, e1->st_);\n                }",
        "",
        "R2_3_N2_STAGE0_FAIL_HN0_GUARD",
    ),
    ("M17_n2_stage0_fail_copy2_no_hold_cur", "e1->hold(S[size_t(cur)].seq);\n                    copy2(", "copy2(", "R2_3_N2_STAGE0_FAIL_HN0_GUARD"),
    (
        "M18_preload_calls_h2d_memcpy",
        "h_at[1] = e0->turn(e0->pos_);",
        "h_at[1] = e0->turn(e0->pos_); cudaMemcpyAsync(e0->r_, h_r, r_row * sizeof(float), cudaMemcpyHostToDevice, st0);",
        "R3_1_PRELOAD_ROW0_PURE_CPU",
    ),
    ("M19_preload_calls_cover", "e0->end_read();\n    const size_t e_row = size_t(e0->n_embd_);", "e0->end_read(); e0->cover(e0->pos_ + 2);\n    const size_t e_row = size_t(e0->n_embd_);", "R3_1_PRELOAD_ROW0_PURE_CPU"),
    (
        "M20_preload_after_ev_dr_sync",
        "const bool row0_preloaded = (want_next_cur && has_dr)\n                                            ? sym_pp_preload_stage0_row0(&e0, sl_cur.next, mb_cur)\n                                            : false;\n            int32_t g_next = -1;\n            if (has_dr) {\n                cudaSetDevice(1);\n                (void)cudaEventSynchronize(ev_dr);\n                g_next = e1->h_picks_[2].token;\n            }",
        "int32_t g_next = -1;\n            if (has_dr) {\n                cudaSetDevice(1);\n                (void)cudaEventSynchronize(ev_dr);\n                g_next = e1->h_picks_[2].token;\n            }\n            const bool row0_preloaded = (want_next_cur && has_dr)\n                                            ? sym_pp_preload_stage0_row0(&e0, sl_cur.next, mb_cur)\n                                            : false;",
        "R3_1_PRELOAD_ROW0_PURE_CPU",
    ),
    ("M21_stage0_missing_default_param", "bool row0_preloaded = false)", "bool row0_preloaded)", "R3_2_STAGE0_ROW0_PRELOADED"),
    ("M22_stage0_ignores_row0_wait", "if (!row0_preloaded) gm::sym_pp_wait_h2d_done(0, slot);", "gm::sym_pp_wait_h2d_done(0, slot);", "R3_2_STAGE0_ROW0_PRELOADED"),
)


# ============================================================================
# Part 5: Unittest / Pytest Entry Points
# ============================================================================

class TestWaveM6BDrw2AndTok0Prefetch(unittest.TestCase):
    def test_01_cct_witness_table_oracle_parity(self) -> None:
        """Algorithm-G 16-row high-risk witness table: M6-B matches Reference Oracle 100%."""
        for w in CCT_WITNESS_TABLE:
            with self.subTest(witness=w.name, reqs=w.req_subset):
                ref = simulate_n2_beat(w, use_m6b=False)
                cand = simulate_n2_beat(w, use_m6b=True)
                self.assertEqual(cand, ref, f"Mismatch on witness {w.name}")
                self.assertTrue(cand.gpu1_at_ptr_restored)
                self.assertTrue(cand.gpu0_lmhead_resolved)

    def test_02_cct_exhaustive_8axis_feasible_product(self) -> None:
        """Full feasible product of all 8 Algorithm-G axes (100% parity vs Reference Oracle)."""
        checked = 0
        for kept, ahead_match, want_next, split_b, drw2_ok, g_next, stage0_ok, near_ctx in itertools.product(
            (1, 2), (False, True), (False, True), (0, 968), (False, True), (-1, 42), (False, True), (False, True)
        ):
            # Prune physically infeasible tuples: when !want_next or near_ctx (can_guess_next==False), g_next is unused
            if (not want_next or near_ctx) and g_next != -1:
                continue
            if not want_next and not stage0_ok:
                continue
            coord = BeatCoord(
                name=f"P_{kept}_{int(ahead_match)}_{int(want_next)}_{split_b}_{int(drw2_ok)}_{g_next}_{int(stage0_ok)}_{int(near_ctx)}",
                req_subset=("R1_2", "R2_1", "R2_2", "R2_3", "R3_1", "R3_2"),
                kept=kept,
                ahead_match=ahead_match,
                want_next=want_next,
                split_b=split_b,
                drw2_ok=drw2_ok,
                g_next=g_next,
                stage0_ok=stage0_ok,
                pos_near_max_ctx=near_ctx,
            )
            ref = simulate_n2_beat(coord, use_m6b=False)
            cand = simulate_n2_beat(coord, use_m6b=True)
            self.assertEqual(cand, ref, f"Oracle parity failed at {coord.name}")
            checked += 1
        self.assertGreaterEqual(checked, 96, f"Expected >= 96 feasible 8-axis tuples, got {checked}")

    def test_03_ten_adversarial_behavioral_counterexamples(self) -> None:
        """10 constructive adversarial counterexamples must each fail loudly with exact fault code."""
        base_drw2 = CCT_WITNESS_TABLE[0]      # W01: DRW2 + split + preload t=2
        base_t1 = CCT_WITNESS_TABLE[1]        # W02: DRW2 + preload t=1
        base_break = CCT_WITNESS_TABLE[2]     # W03: DRW2 + stage0 fail early break
        base_fail_sp = CCT_WITNESS_TABLE[4]   # W05: DRW2 fail + split armed
        base_near = CCT_WITNESS_TABLE[12]     # W13: pos_near_max_ctx + t=1

        cases = (
            ("CE01_DRW2_AT_PTR_NOT_RESTORED", base_drw2, "AT_PTR_LEAKED"),
            ("CE02_DRW2_SKIP_ROOM1_NEWPOS_CHECK", base_drw2, "KV_ROOM_OOB"),
            ("CE03_DRW2_AT_SLOT_COLLIDES_STAGE1", base_drw2, "AT_SLOT_RACE"),
            ("CE04_DRW2_FAIL_NO_ABORT_GPU0_DEADLOCK", base_fail_sp, "GPU0_LMHEAD_DEADLOCK"),
            ("CE05_STAGE0_FAIL_MISSING_HN0_COPY2", base_break, "HN0_INVARIANT_BROKEN"),
            ("CE06_STAGE0_FAIL_HN0_COPY2_WRONG_SEQ", base_break, "HN0_WRONG_SEQ_CORRUPTION"),
            ("CE07_PRELOAD_ROW0_EARLY_H2D_DMA_RACE", base_drw2, "PRELOAD_H2D_DMA_RACE"),
            ("CE08_PRELOAD_ROW0_EARLY_COVER_PLUS2_OOB", base_near, "COVER_MAX_CTX_OOB"),
            ("CE09_STAGE0_ROW0_PRELOADED_T1_OOB_WRITE", base_t1, "PRELOAD_T1_OOB_WRITE"),
            ("CE10_DRW2_COMMIT_ON_KEEP_POST_POS", base_drw2, "ON_KEEP_POS_MISMATCH"),
        )
        for fault_name, coord, expected_code in cases:
            with self.subTest(fault=fault_name):
                with self.assertRaises(SimFaultError) as ctx:
                    simulate_n2_beat(coord, use_m6b=True, fault=fault_name)
                self.assertEqual(ctx.exception.code, expected_code)

    def test_04_meta_qa_two_golden_styles_zero_fp(self) -> None:
        """Closed-loop Meta-QA: 2 distinct faithful C++ styles must yield 0 false positives."""
        for label, src in (("GoldenStyleA", GOLDEN_STYLE_A), ("GoldenStyleB", GOLDEN_STYLE_B)):
            with self.subTest(golden=label):
                vs = audit_seams_source(src)
                self.assertEqual(vs, [], f"{label} produced false positives: {vs}")

    def test_05_meta_qa_22_single_fault_mutants_killed(self) -> None:
        """Closed-loop Meta-QA: all 22 single-fault source mutations must be killed on exact rule."""
        for mname, old, new, expected_rule in SINGLE_FAULT_MUTANTS:
            with self.subTest(mutant=mname):
                self.assertIn(old, GOLDEN_STYLE_A, f"Mutant anchor missing in GOLDEN_STYLE_A for {mname}")
                mutated = GOLDEN_STYLE_A.replace(old, new, 1)
                self.assertNotEqual(mutated, GOLDEN_STYLE_A, f"No-op mutant {mname}")
                vs = audit_seams_source(mutated)
                hit_rules = [v.rule for v in vs]
                self.assertIn(
                    expected_rule,
                    hit_rules,
                    f"Mutant {mname} escaped expected rule {expected_rule}! Observed: {vs}",
                )

    def test_06_live_repo_seams_cpp_contract_audit(self) -> None:
        """Live repo static contract audit on `features/grouped-moe/src/seams.cpp`."""
        self.assertTrue(SEAMS_CPP.is_file(), f"Missing {SEAMS_CPP}")
        src = SEAMS_CPP.read_text(encoding="utf-8")
        vs = audit_seams_source(src)
        if vs:
            summary = "\n".join(f"  [{v.rule}] {v.detail}" for v in vs)
            self.fail(f"Wave M6-B live repo audit found {len(vs)} contract violation(s):\n{summary}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
