#!/usr/bin/env python3
"""Wave X33-A adversarial QA suite: uncaptured `HERD_MUSA_PROFILE_DRW2B=1`
RAII 12-stage GPU + 3-stage host profiler (`Drw2bProf`) inside
`sym_pp_draft_rows_and_batch_fused_argmax` (`features/grouped-moe/src/seams.cpp`).

Ordered Requirements (N=8, preserving precedence & sequence):
  R1_STATIC_CONTRACT:
      - `HERD_MUSA_PROFILE_DRW2B` strict `"1"` gating (`v[0]=='1' && v[1]=='\\0'`),
        default OFF; `allow_graph` early return and `cudaStreamIsCapturing`
        guard (rc + status) strictly before any `cudaEventCreate`;
      - bounded static counter (limit in [1,256]) with post-success increment;
      - 13-event array (`kEvents=13`, `cudaEvent_t ev[13]`), RAII destructor
        destroys events and restores `prev_dev`; partial create-failure block
        destroys already-created events, restores `prev_dev`, deactivates;
      - `mark` guards `!active || reported` and bounds-checks `idx` in
        `[0, kEvents)`; `finish` guards `!active || reported`, sets
        `reported=true`, syncs `ev[12]`, loops 12 consecutive pairs
        `(ev[i], ev[i+1])`, then total `(ev[0], ev[12])`;
      - 12-stage ordering in the host function: init before mark(0); embed
        before mark(0) before cur_ H2D before mark(1) before exec_graph;
        marks 2..12 bracket eh_concat/dproj/grA/prepAll/attend/grF/router/
        moe/grH/lm/d2h; finish after exec_graph with `(hit_n, sub_m, tot_m,
        sparse, embed_us, stage_us, work_host_us)`;
      - exact `[herd-prof-drw2b]` format line with all 12 segment fields in
        order plus `host_us(embed=%.1f stage=%.1f work=%.1f)`.
  R2_ENV_GATING:
      unset / "" / "0" / malformed values ("2","10","01","true"," 1","1 ")
      -> ZERO CUDA calls (capture/getdev/setdev/create/record/sync/elapsed/
      destroy), ZERO stderr lines.
  R3_GRAPH_AND_CAPTURE_FAIL_CLOSED:
      env="1" with graph_allowed=true -> zero CUDA calls (guard before
      capture); capture Active/Invalidated/API-failure -> zero events, zero
      getdev/setdev/create/record/sync/elapsed/destroy, zero output.
  R4_FULL_LIFECYCLE_AND_PAIR_MAPPING:
      env="1", uncaptured: 13 creates, 13 record, 1 sync on ev[12], exactly
      13 elapsed calls with pairs (ev0,ev1)..(ev11,ev12) then (ev0,ev12),
      13 destroys, active_left=0, exact printed values including sparse flag
      and 3 host us values.
  R5_RAII_EARLY_EXIT_EXCEPTION_AND_FAILURES:
      partial marks / exception / partial create failure at k=1,2,7,13 /
      basic no-finish -> all created events destroyed, active_left=0, no
      print/sync/elapsed, device context restored.
  R6_MARK_FINISH_IDEMPOTENCY_AND_BOUNDS:
      double finish prints once/syncs once/elapsed 13; mark after finish and
      before init suppressed; out-of-range mark (-1,13,9999) does not record.
  R7_DEVICE_SWITCH_RESTORE:
      initial!=target -> cudaSetDevice(target) before creates, creates and
      destroys happen on target device, final_dev restored to initial after
      destructor / partial-failure cleanup; external device drift before
      destructor still destroys on target then restores prev_dev;
      getdev/setdev failures fail closed with zero events.
  R8_BOUNDED_COUNTER:
      graph/capture/env-off/failed-create attempts do NOT burn quota;
      exactly limit cycles succeed (13 events each), later cycles create 0.

Algorithm G Axes:
  A (env): {unset, "", "0", "1", "2", "10", "01", "true", " 1", "1 "}
  B (graph_allowed): {false, true}
  C (capture): {none, active, invalidated, apifail}
  D (device): {same(0,0), switch(1->0), switch(0->1)}
  E (lifecycle): {full sparse=1/0, partial_marks, exception, double_finish,
                  oob_marks, mark_before_init, basic_no_finish,
                  fail_create k=1/2/7/13, getdev_fail, setdev_fail,
                  device_changed_between, counter_mixed}

The live implementation is audited statically (R1) and behaviorally via a
C++20+UBSan mock-CUDA harness that extracts `Drw2bProf` verbatim from the
live source (R2..R8).  Static and behavioral single-fault mutants are killed
by exact rule IDs / field divergences.
"""

from __future__ import annotations

import os
import re
import subprocess
import tempfile
import unittest
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parents[3]
SEAMS_CPP = REPO_ROOT / "features/grouped-moe/src/seams.cpp"
ENV_NAME = "HERD_MUSA_PROFILE_DRW2B"
FUNC_NAME = "sym_pp_draft_rows_and_batch_fused_argmax"
MARKER = "[herd-prof-drw2b]"


# ---------------------------------------------------------------------------
# Lexical helpers
# ---------------------------------------------------------------------------

def strip_comments(src: str) -> str:
    out: List[str] = []
    i = 0
    n = len(src)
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
        elif ch == "/" and i + 1 < n and src[i + 1] == "/":
            i += 2
            while i < n and src[i] != "\n":
                i += 1
        elif ch == "/" and i + 1 < n and src[i + 1] == "*":
            i += 2
            while i + 1 < n and not (src[i] == "*" and src[i + 1] == "/"):
                if src[i] == "\n":
                    out.append("\n")
                i += 1
            i += 2
        else:
            out.append(ch)
            i += 1
    return "".join(out)


def match_delim(src: str, open_idx: int, open_ch: str = "{", close_ch: str = "}") -> int:
    if open_idx < 0 or open_idx >= len(src) or src[open_idx] != open_ch:
        return -1
    depth = 0
    i = open_idx
    n = len(src)
    while i < n:
        c = src[i]
        if c in ('"', "'"):
            q = c
            i += 1
            while i < n:
                ch = src[i]
                i += 1
                if ch == "\\" and i < n:
                    i += 1
                elif ch == q:
                    break
            continue
        if c == open_ch:
            depth += 1
        elif c == close_ch:
            depth -= 1
            if depth == 0:
                return i
        i += 1
    return -1


def extract_function(clean_src: str, name: str) -> Optional[str]:
    pat = re.compile(rf"\bbool\s+{re.escape(name)}\s*\(")
    for m in pat.finditer(clean_src):
        lp = clean_src.find("(", m.start())
        if lp < 0:
            continue
        rp = match_delim(clean_src, lp, "(", ")")
        if rp < 0:
            continue
        tail = clean_src[rp + 1:]
        mb = re.match(r"\s*\{", tail)
        if not mb:
            continue
        lb = rp + 1 + mb.end() - 1
        rb = match_delim(clean_src, lb, "{", "}")
        if rb < 0:
            continue
        return clean_src[m.start():rb + 1]
    return None


def extract_struct(func_body: str) -> Tuple[Optional[str], Optional[str]]:
    for m in re.finditer(r"\bstruct\s+(\w+)\s*\{", func_body):
        lb = func_body.find("{", m.start())
        if lb < 0:
            continue
        rb = match_delim(func_body, lb, "{", "}")
        if rb < 0:
            continue
        text = func_body[m.start():rb + 1]
        if "cudaEvent_t" in text:
            return m.group(1), text
    return None, None


def extract_method(block: str, header_pat: str) -> Tuple[Optional[str], Optional[str]]:
    m = re.search(header_pat, block)
    if not m:
        return None, None
    lp = block.find("(", m.start())
    if lp < 0:
        return None, None
    rp = match_delim(block, lp, "(", ")")
    if rp < 0:
        return None, None
    tail = block[rp + 1:]
    mb = re.match(r"\s*\{", tail)
    if not mb:
        return None, None
    lb = rp + 1 + mb.end() - 1
    rb = match_delim(block, lb, "{", "}")
    if rb < 0:
        return None, None
    return block[m.start():rb + 1], block[lb + 1:rb]


def norm_ws(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()


def _replace_once(src: str, old: str, new: str, tag: str = "") -> str:
    cnt = src.count(old)
    if cnt != 1:
        raise AssertionError(f"expected exactly 1 occurrence of {old[:90]!r} ({tag}), found {cnt}")
    return src.replace(old, new, 1)


def parse_counter_limit(src: str) -> int:
    """Extract the bounded static counter limit from the live struct (default 80)."""
    clean = strip_comments(src)
    func = extract_function(clean, FUNC_NAME)
    if not func:
        return 80
    _sname, stext = extract_struct(func)
    if not stext:
        return 80
    _full, init_body = extract_method(stext, r"\bvoid\s+init\s*\(")
    if not init_body:
        return 80
    mn = re.search(r"static\s+int\s+(\w+)\s*=\s*0\s*;", init_body)
    if not mn:
        return 80
    ml = re.search(rf"if\s*\(\s*{re.escape(mn.group(1))}\s*>=\s*(\d+)\s*\)\s*return\s*;", init_body)
    return int(ml.group(1)) if ml else 80


# ---------------------------------------------------------------------------
# R1 static contract audit
# ---------------------------------------------------------------------------

def audit_r1(src: str) -> List[Tuple[str, str]]:
    errs: List[Tuple[str, str]] = []
    clean = strip_comments(src)
    func = extract_function(clean, FUNC_NAME)
    if func is None:
        return [("R1_FUNCTION_MISSING", f"{FUNC_NAME} definition not found")]

    sname, stext = extract_struct(func)
    if stext is None or sname is None:
        return [("R1_PROF_STRUCT_MISSING", "no struct containing cudaEvent_t inside function")]

    init_full, init_body = extract_method(stext, r"\bvoid\s+init\s*\(")
    mark_full, mark_body = extract_method(stext, r"\bvoid\s+mark\s*\(")
    fin_full, fin_body = extract_method(stext, r"\bvoid\s+finish\s*\(")
    dtor_full, _dtor_body = extract_method(stext, rf"~\s*{re.escape(sname)}\s*\(")

    if init_full is None or init_body is None:
        return [("R1_INIT_MISSING", "Drw2bProf::init not found")]

    # --- env strict "1" parse ---
    if not re.search(r'(?:std\s*::\s*)?getenv\s*\(\s*"HERD_MUSA_PROFILE_DRW2B"\s*\)', init_body):
        errs.append(("R1_ENV_VAR_MISSING", "HERD_MUSA_PROFILE_DRW2B getenv missing in init"))
    has_one = re.search(r"\[\s*0\s*\]\s*==\s*'1'", init_body) is not None
    has_nul = any(re.search(p, init_body) is not None for p in (
        r"\[\s*1\s*\]\s*==\s*'\\0'",
        r"\[\s*1\s*\]\s*==\s*0\b",
        r"!\s*\w+\s*\[\s*1\s*\]",
        r"\[\s*1\s*\]\s*!=\s*'\\0'",
    ))
    if not (has_one and has_nul):
        errs.append(("R1_ENV_STRICT_ONE_BAD",
                     "env parse must require v[0]=='1' AND v[1]=='\\0' (strict '1')"))

    # --- allow_graph early return ---
    graph_re = re.search(r"if\s*\(\s*graph_allowed\s*\)\s*return\s*;", init_body)
    if "graph_allowed" not in init_full or graph_re is None:
        errs.append(("R1_GRAPH_GUARD_MISSING", "init must early-return when graph_allowed is true"))
    else:
        fc_pos = init_body.find("cudaEventCreate")
        if fc_pos >= 0 and graph_re.start() > fc_pos:
            errs.append(("R1_GRAPH_GUARD_MISSING", "graph_allowed guard appears after cudaEventCreate"))

    # --- capture guard (fail-closed on API failure or non-None capture) ---
    cap_pos = init_body.find("cudaStreamIsCapturing")
    first_create_pos = init_body.find("cudaEventCreate")
    if cap_pos < 0:
        errs.append(("R1_CAPTURE_GUARD_MISSING", "cudaStreamIsCapturing guard missing in init"))
    else:
        if first_create_pos >= 0 and cap_pos > first_create_pos:
            errs.append(("R1_CAPTURE_ORDER_BAD",
                         "cudaStreamIsCapturing must run strictly before first cudaEventCreate"))
        n_init = norm_ws(init_body)
        mcap = re.search(
            r"if\s*\(([^;{}]*cudaStreamIsCapturing[^;{}]*)\)\s*(?:\{\s*)?return\s*;",
            n_init,
        )
        if not mcap:
            errs.append(("R1_CAPTURE_GUARD_MISSING",
                         "cudaStreamIsCapturing must be in an early-return if guard"))
        else:
            cond = mcap.group(1)
            if not re.search(
                r"cudaStreamIsCapturing\s*\([^)]*\)\s*!=\s*cudaSuccess\s*\|\|\s*"
                r"[^;]*!=\s*cudaStreamCaptureStatusNone",
                cond,
            ):
                errs.append(("R1_CAPTURE_STATUS_BAD",
                             "capture guard must reject rc!=cudaSuccess OR cap!=None"))

    # --- bounded static counter ---
    mn = re.search(r"static\s+int\s+(\w+)\s*=\s*0\s*;", init_body)
    if not mn:
        errs.append(("R1_COUNTER_LIMIT_BAD", "bounded static counter declaration missing in init"))
    else:
        cname = mn.group(1)
        ml = re.search(
            rf"if\s*\(\s*{re.escape(cname)}\s*>=\s*(\d+)\s*\)\s*return\s*;",
            init_body,
        )
        if not ml:
            errs.append(("R1_COUNTER_LIMIT_BAD", "bounded counter limit guard missing"))
        else:
            lim = int(ml.group(1))
            if not (1 <= lim <= 256):
                errs.append(("R1_COUNTER_LIMIT_BAD", f"counter limit {lim} out of [1,256]"))
        if not re.search(rf"(?:\+\+\s*{re.escape(cname)}\b|{re.escape(cname)}\s*\+\+)", init_body):
            errs.append(("R1_COUNTER_INCREMENT_MISSING", "successful activation counter increment missing"))

    # --- 13-event array ---
    mke = re.search(r"kEvents\s*=\s*(\d+)", stext)
    marr = re.search(r"cudaEvent_t\s+\w+\s*\[\s*(\w+)\s*\]", stext)
    ok_events = False
    if mke and marr:
        k_enum = int(mke.group(1))
        dim = marr.group(1)
        dim_val = k_enum if dim == "kEvents" else (int(dim) if dim.isdigit() else -1)
        ok_events = (k_enum == 13 and dim_val == 13)
    if not ok_events:
        errs.append(("R1_EVENT_ARRAY_BAD", "profiler must declare kEvents=13 and cudaEvent_t[13]"))

    # --- RAII destructor ---
    if dtor_full is None:
        errs.append(("R1_RAII_DTOR_DESTROY_MISSING", "Drw2bProf destructor missing"))
    else:
        if "cudaEventDestroy" not in dtor_full:
            errs.append(("R1_RAII_DTOR_DESTROY_MISSING",
                         "destructor must destroy created events via cudaEventDestroy"))
        if not re.search(r"cudaSetDevice\s*\(\s*prev_dev\s*\)", dtor_full):
            errs.append(("R1_DTOR_DEVICE_RESTORE_MISSING",
                         "destructor must restore prev_dev via cudaSetDevice(prev_dev)"))

    # --- partial create-failure cleanup ---
    mok = re.search(r"if\s*\(\s*!\s*ok\s*\)\s*\{", init_body)
    if not mok:
        errs.append(("R1_PARTIAL_CREATE_CLEANUP_MISSING", "if (!ok) cleanup block missing in init"))
    else:
        lb = init_body.find("{", mok.start())
        rb = match_delim(init_body, lb, "{", "}")
        blk = init_body[lb:rb + 1] if rb > lb else ""
        if ("cudaEventDestroy" not in blk
                or not re.search(r"cudaSetDevice\s*\(\s*prev_dev\s*\)", blk)
                or "active = false" not in blk
                or "created = false" not in blk):
            errs.append(("R1_PARTIAL_CREATE_CLEANUP_MISSING",
                         "partial create failure must destroy events, restore prev_dev, clear active/created"))

    # --- marker and exact 12-segment format line ---
    if MARKER not in func:
        errs.append(("R1_MARKER_MISSING", f"{MARKER} output missing in {FUNC_NAME}"))
    nfunc = norm_ws(func)
    ordered_tokens = [
        MARKER, "hit_n=%d", "sub_m=%d", "tot=%d", "sp=%d", "tot=%.3fms",
        "h2d=%.3f", "eh=%.3f", "dproj=%.3f", "grA=%.3f", "prepAll=%.3f",
        "attend=%.3f", "grF=%.3f", "router=%.3f", "moe=%.3f", "grH=%.3f",
        "lm=%.3f", "d2h=%.3f", "host_us(embed=%.1f", "stage=%.1f", "work=%.1f",
    ]
    fmt_pos = -1
    fmt_bad = False
    for tok in ordered_tokens:
        idx = nfunc.find(tok, fmt_pos + 1)
        if idx < 0:
            fmt_bad = True
            break
        fmt_pos = idx
    if fmt_bad:
        errs.append(("R1_SEGMENT_FORMAT_BAD",
                     "profile line must contain marker, 12 segment fields in order, and host_us(embed/stage/work)"))

    if not re.search(
        r"drw2b_prof\s*\.\s*finish\s*\(\s*hit_n\s*,\s*sub_m\s*,\s*tot_m\s*,\s*prof_any_sparse\s*,"
        r"\s*prof_embed_us\s*,\s*prof_stage_us\s*,\s*prof_work_host_us\s*\)",
        nfunc,
    ):
        errs.append(("R1_FINISH_CALL_BAD",
                     "finish call must pass (hit_n, sub_m, tot_m, sparse, embed_us, stage_us, work_us)"))

    # --- host wall-clock timing variables ---
    host_ok = ("steady_clock" in nfunc and "ProfClock::now()" in nfunc)
    for var in ("prof_embed_us", "prof_stage_us", "prof_work_host_us"):
        if not re.search(rf"{re.escape(var)}\s*=\s*[^;]*?\.count\s*\(\s*\)", nfunc):
            host_ok = False
    if not host_ok:
        errs.append(("R1_HOST_TIMING_BAD",
                     "3 host wall-clock segments (embed/stage/work) must be measured via steady_clock .count()"))

    # --- mark guards ---
    if mark_body is None:
        errs.append(("R1_MARK_GUARD_BAD", "mark method missing"))
    else:
        n_mark = norm_ws(mark_body)
        if not re.search(r"if\s*\(\s*!\s*active\s*\|\|\s*reported\s*\)\s*return\s*;", n_mark):
            errs.append(("R1_MARK_GUARD_BAD", "mark must guard (!active || reported)"))
        if not (re.search(r"idx\s*>=\s*0", n_mark)
                and re.search(r"idx\s*<\s*(?:kEvents|13)\b", n_mark)):
            errs.append(("R1_MARK_BOUNDS_BAD", "mark must bounds-check idx in [0, kEvents)"))

    # --- finish contract ---
    if fin_body is None:
        errs.append(("R1_FINISH_CONTRACT_BAD", "finish method missing"))
    else:
        n_fin = norm_ws(fin_body)
        if not re.search(r"if\s*\(\s*!\s*active\s*\|\|\s*reported\s*\)\s*return\s*;", n_fin) \
                or "reported = true;" not in n_fin:
            errs.append(("R1_FINISH_IDEMPOTENT_BAD",
                         "finish must guard (!active || reported) and set reported=true"))
        if not re.search(r"cudaEventSynchronize\s*\(\s*ev\s*\[\s*12\s*\]\s*\)", n_fin):
            errs.append(("R1_FINISH_SYNC_BAD", "finish must synchronize ev[12]"))
        has_loop = re.search(r"for\s*\(\s*int\s+i\s*=\s*0\s*;\s*i\s*<\s*12\s*;\s*\+\+i\s*\)", n_fin)
        has_seg = re.search(
            r"cudaEventElapsedTime\s*\(\s*&\s*seg_ms\s*\[\s*i\s*\]\s*,\s*ev\s*\[\s*i\s*\]\s*,"
            r"\s*ev\s*\[\s*i\s*\+\s*1\s*\]\s*\)",
            n_fin,
        )
        has_tot = re.search(
            r"cudaEventElapsedTime\s*\(\s*&\s*tot_ms\s*,\s*ev\s*\[\s*0\s*\]\s*,\s*ev\s*\[\s*12\s*\]\s*\)",
            n_fin,
        )
        if not (has_loop and has_seg and has_tot):
            errs.append(("R1_FINISH_ELAPSED_BAD",
                         "finish must compute 12 consecutive pairs (ev[i],ev[i+1]) and total (ev[0],ev[12])"))

    # --- marks 0..12 presence and monotonic ordering ---
    mark_positions: Dict[int, List[int]] = {i: [] for i in range(13)}
    for mm in re.finditer(r"drw2b_prof\s*\.\s*mark\s*\(\s*(\d+)\s*\)", nfunc):
        idx = int(mm.group(1))
        if idx in mark_positions:
            mark_positions[idx].append(mm.start())
        else:
            errs.append(("R1_MARK_ORDER_BAD", f"unexpected profiler mark index {idx}"))
    for i in range(13):
        if not mark_positions[i]:
            errs.append(("R1_MARK_ORDER_BAD", f"drw2b_prof.mark({i}) missing"))
    have_all_marks = all(mark_positions[i] for i in range(13))
    if have_all_marks:
        for i in range(12):
            if max(mark_positions[i]) >= min(mark_positions[i + 1]):
                errs.append(("R1_MARK_ORDER_BAD",
                             f"mark({i}) at {mark_positions[i]} not strictly before mark({i+1}) at {mark_positions[i+1]}"))

        init_call = nfunc.find("drw2b_prof.init(")
        m0 = min(mark_positions[0])
        m1 = min(mark_positions[1])
        exec_pos = nfunc.find("sym_pp_exec_graph(")
        if init_call < 0 or init_call >= m0 or (exec_pos >= 0 and init_call >= exec_pos):
            errs.append(("R1_INIT_CALL_ORDER_BAD",
                         "drw2b_prof.init(...) must precede mark(0) and sym_pp_exec_graph"))
        if exec_pos < 0:
            errs.append(("R1_MARK_ORDER_BAD", "sym_pp_exec_graph call missing"))
        else:
            lp = nfunc.find("(", exec_pos)
            exec_end = match_delim(nfunc, lp, "(", ")") if lp >= 0 else -1
            if exec_end < 0:
                errs.append(("R1_MARK_ORDER_BAD", "cannot match sym_pp_exec_graph(...) call"))
            else:
                if not (m0 < m1 < exec_pos):
                    errs.append(("R1_MARK_ORDER_BAD", "mark(0)/mark(1) must precede sym_pp_exec_graph"))
                for i in range(2, 13):
                    if not (exec_pos < min(mark_positions[i]) and max(mark_positions[i]) < exec_end):
                        errs.append(("R1_MARK_ORDER_BAD",
                                     f"mark({i}) must be inside sym_pp_exec_graph lambda"))
                finish_pos = nfunc.find("drw2b_prof.finish(")
                if finish_pos < exec_end:
                    errs.append(("R1_MARK_ORDER_BAD", "drw2b_prof.finish(...) must follow sym_pp_exec_graph"))

        # milestone bracket checks
        def _between(left_pos: int, right_pos: int, token: str, label: str) -> bool:
            p = nfunc.find(token, left_pos) if left_pos >= 0 else nfunc.find(token)
            ok = p >= 0 and p < right_pos
            if not ok:
                errs.append(("R1_MARK_ORDER_BAD",
                             f"{label}: expected '{token}' strictly between offsets {left_pos} and {right_pos}"))
            return ok

        # embed before mark(0); cur_ H2D between mark(0) and mark(1); stage hptrs between mark(0)/mark(1)
        _between(0, m0, "e->embed(", "embed->mark0")
        _between(m0, m1, "cudaMemcpyAsync(e->cur_", "mark0->curH2D->mark1")
        if m1 > m0 and nfunc.find("sym_pp_stage_drw2b_hptrs", m0, m1) < 0:
            errs.append(("R1_MARK_ORDER_BAD", "hptrs staging must run between mark(0) and mark(1)"))

        # eh_concat before mark(2), mark(2) before dproj decode/lin, before mark(3), grA between 3/4
        eh_pos = nfunc.find("imma_u8_eh_concat_compact_4096_dptrs(")
        min_m2 = min(mark_positions[2])
        max_m2 = max(mark_positions[2])
        if eh_pos < 0 or min_m2 <= eh_pos:
            errs.append(("R1_MARK_ORDER_BAD", "mark(2) must follow eh_concat"))
        lin_dproj = nfunc.find("e->lin(e->d_proj_")
        dec_pos = nfunc.find("imma_u8_decode_prequant(")
        if lin_dproj < 0 or max_m2 >= lin_dproj:
            errs.append(("R1_MARK_ORDER_BAD", "mark(2) must precede e->lin(e->d_proj_, ...)"))
        m3 = min(mark_positions[3])
        if dec_pos < 0 or dec_pos >= m3 or (lin_dproj >= 0 and lin_dproj >= m3):
            errs.append(("R1_MARK_ORDER_BAD", "dproj decode/lin must precede mark(3)"))
        _between(m3, min(mark_positions[4]), "gr_read(B.hc_attn", "mark3->grA->mark4")
        _between(min(mark_positions[4]), min(mark_positions[5]), "herd_q4_drw2b_prep_all(", "mark4->prepAll->mark5")
        _between(min(mark_positions[5]), min(mark_positions[6]), "herd_q4_drw2b_attend_sub(", "mark5->attend->mark6")
        _between(min(mark_positions[6]), min(mark_positions[7]), "gr_read_after_write", "mark6->grF->mark7")
        _between(min(mark_positions[7]), min(mark_positions[8]), "e->moe_router(", "mark7->router->mark8")
        _between(min(mark_positions[8]), min(mark_positions[9]), "e->moe_shared(", "mark8->moe_shared->mark9")
        if nfunc.find("e->moe_shared(", min(mark_positions[8]), min(mark_positions[9])) >= 0:
            card_pos = nfunc.find("e->moe_card(", min(mark_positions[8]), min(mark_positions[9]))
            tail_pos = nfunc.find("e->layer_tail(", min(mark_positions[8]), min(mark_positions[9]))
            if card_pos < 0 or tail_pos < 0 or not (card_pos < tail_pos < min(mark_positions[9])):
                errs.append(("R1_MARK_ORDER_BAD", "moe_card/layer_tail must run between mark(8) and mark(9)"))
        _between(min(mark_positions[9]), min(mark_positions[10]), "e->gr_read(e->d_hc_head_", "mark9->grH->mark10")
        flush_pos = nfunc.find("flush_pending_moe_combine()", min(mark_positions[9]))
        if flush_pos < 0 or flush_pos >= min(mark_positions[10]):
            errs.append(("R1_MARK_ORDER_BAD", "flush_pending_moe_combine() must run between mark(9) and mark(10)"))
        _between(min(mark_positions[10]), min(mark_positions[11]), "imma_u3_lmhead_argmax(", "mark10->lm->mark11")
        _between(min(mark_positions[11]), min(mark_positions[12]), "cudaMemcpyAsync(h_dst, d_dst", "mark11->d2h->mark12")

    return errs


# ---------------------------------------------------------------------------
# R2 C++20 behavioral + RAII harness with mock CUDA runtime
# ---------------------------------------------------------------------------

CPP_PRELUDE = r'''
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstddef>
#include <cstdint>

using cudaStream_t = void*;
struct MockEvent;
using cudaEvent_t = MockEvent*;
enum cudaStreamCaptureStatus {
    cudaStreamCaptureStatusNone = 0,
    cudaStreamCaptureStatusActive = 1,
    cudaStreamCaptureStatusInvalidated = 2
};
static const int cudaSuccess = 0;

struct MockEvent { int id; };
static MockEvent g_pool[4096];
static int g_pool_next_id = 0;
static int g_create_calls = 0, g_create_ok = 0, g_create_fail = 0;
static int g_destroy_calls = 0, g_destroy_ok = 0, g_destroy_null = 0, g_destroy_bad = 0;
static int g_active_events = 0;
static int g_record_calls = 0, g_record_bad = 0, g_record_bad_stream = 0;
static int g_sync_calls = 0, g_sync_bad = 0, g_sync_not_last_created = 0;
static int g_elapsed_calls = 0, g_elapsed_bad = 0;
static int g_capture_calls = 0, g_capturing_status = 0, g_capture_rc = 0;
static int g_getdev_calls = 0, g_getdev_fail = 0;
static int g_setdev_calls = 0, g_setdev_ok = 0, g_setdev_fail = 0, g_fail_set_dev = 0;
static int g_current_dev = 0;
static int g_target_dev = -1;
static int g_create_wrong_dev = 0, g_destroy_wrong_dev = 0;
static cudaStream_t g_expected_stream = nullptr;
static int g_last_created_id = 0;
static int g_fail_create_at = -1;
static int g_pair_a[8192], g_pair_b[8192], g_pair_n = 0;

static bool is_live_event(cudaEvent_t ev, int* out_id) {
    if (!ev) return false;
    for (int i = 0; i < 4096; ++i) {
        if (&g_pool[i] == ev) {
            if (g_pool[i].id > 0) {
                if (out_id) *out_id = g_pool[i].id;
                return true;
            }
            return false;
        }
    }
    return false;
}

static int cudaStreamIsCapturing(cudaStream_t, cudaStreamCaptureStatus* st) {
    ++g_capture_calls;
    if (st) *st = static_cast<cudaStreamCaptureStatus>(g_capturing_status);
    return g_capture_rc;
}

static int cudaGetDevice(int* dev) {
    ++g_getdev_calls;
    if (g_getdev_fail) return 1;
    if (dev) *dev = g_current_dev;
    return cudaSuccess;
}

static int cudaSetDevice(int dev) {
    ++g_setdev_calls;
    if (g_fail_set_dev) {
        ++g_setdev_fail;
        return 1;
    }
    ++g_setdev_ok;
    g_current_dev = dev;
    return cudaSuccess;
}

static int cudaEventCreate(cudaEvent_t* ev) {
    ++g_create_calls;
    if (g_fail_create_at > 0 && g_create_calls == g_fail_create_at) {
        ++g_create_fail;
        if (ev) *ev = nullptr;
        return 1;
    }
    int slot = -1;
    for (int i = 0; i < 4096; ++i) {
        if (g_pool[i].id == 0) { slot = i; break; }
    }
    if (slot < 0) return 2;
    g_pool[slot].id = ++g_pool_next_id;
    if (ev) *ev = &g_pool[slot];
    ++g_create_ok;
    ++g_active_events;
    g_last_created_id = g_pool[slot].id;
    if (g_target_dev >= 0 && g_current_dev != g_target_dev) ++g_create_wrong_dev;
    return cudaSuccess;
}

static int cudaEventDestroy(cudaEvent_t ev) {
    ++g_destroy_calls;
    if (!ev) { ++g_destroy_null; return cudaSuccess; }
    for (int i = 0; i < 4096; ++i) {
        if (&g_pool[i] == ev) {
            if (g_pool[i].id > 0) {
                if (g_target_dev >= 0 && g_current_dev != g_target_dev) ++g_destroy_wrong_dev;
                g_pool[i].id = 0;
                --g_active_events;
                ++g_destroy_ok;
            } else {
                ++g_destroy_bad;
            }
            return cudaSuccess;
        }
    }
    ++g_destroy_bad;
    return 1;
}

static int cudaEventRecord(cudaEvent_t ev, cudaStream_t st) {
    ++g_record_calls;
    if (g_expected_stream && st != g_expected_stream) ++g_record_bad_stream;
    if (!is_live_event(ev, nullptr)) { ++g_record_bad; return 1; }
    return cudaSuccess;
}

static int cudaEventSynchronize(cudaEvent_t ev) {
    ++g_sync_calls;
    int id = -1;
    if (!is_live_event(ev, &id)) { ++g_sync_bad; return 1; }
    if (id != g_last_created_id) ++g_sync_not_last_created;
    return cudaSuccess;
}

static int cudaEventElapsedTime(float* ms, cudaEvent_t a, cudaEvent_t b) {
    ++g_elapsed_calls;
    int ia = -1, ib = -1;
    bool va = is_live_event(a, &ia);
    bool vb = is_live_event(b, &ib);
    if (!va || !vb) ++g_elapsed_bad;
    if (g_pair_n < 8192) {
        g_pair_a[g_pair_n] = va ? ia : -1;
        g_pair_b[g_pair_n] = vb ? ib : -1;
        ++g_pair_n;
    }
    int local = (g_elapsed_calls - 1) % 13;
    float val = (local < 12) ? (0.125f * static_cast<float>(local + 1)) : 2.5f;
    if (ms) *ms = val;
    return (va && vb) ? cudaSuccess : 1;
}
'''

CPP_DRIVER = r'''
int main(int argc, char** argv) {
    const char* scenario = argc > 1 ? argv[1] : "full";
    const char* capture_arg = argc > 2 ? argv[2] : "none";
    int fail_create_at = argc > 3 ? std::atoi(argv[3]) : 0;
    int init_dev = argc > 4 ? std::atoi(argv[4]) : 0;
    int target_dev = argc > 5 ? std::atoi(argv[5]) : 0;
    int graph_allowed = argc > 6 ? std::atoi(argv[6]) : 0;
    int cycles = argc > 7 ? std::atoi(argv[7]) : 0;

    cudaStream_t st = reinterpret_cast<cudaStream_t>(static_cast<std::uintptr_t>(0x1000));
    g_expected_stream = st;
    g_current_dev = init_dev;
    g_target_dev = target_dev;
    if (std::strcmp(capture_arg, "none") == 0) {
        g_capturing_status = 0; g_capture_rc = 0;
    } else if (std::strcmp(capture_arg, "active") == 0) {
        g_capturing_status = cudaStreamCaptureStatusActive; g_capture_rc = 0;
    } else if (std::strcmp(capture_arg, "invalidated") == 0) {
        g_capturing_status = cudaStreamCaptureStatusInvalidated; g_capture_rc = 0;
    } else if (std::strcmp(capture_arg, "apifail") == 0) {
        g_capturing_status = 0; g_capture_rc = 1;
    }
    if (fail_create_at > 0) g_fail_create_at = fail_create_at;

    if (std::strcmp(scenario, "full") == 0) {
        {
            Drw2bProf p;
            p.init(st, graph_allowed != 0, target_dev);
            for (int i = 0; i < 13; ++i) p.mark(i);
            p.finish(7, 8, 15, true, 123.0, 456.0, 789.0);
        }
    } else if (std::strcmp(scenario, "full_sparse_false") == 0) {
        {
            Drw2bProf p;
            p.init(st, false, target_dev);
            for (int i = 0; i < 13; ++i) p.mark(i);
            p.finish(3, 5, 8, false, 1.0, 2.0, 3.0);
        }
    } else if (std::strcmp(scenario, "partial_marks") == 0) {
        {
            Drw2bProf p;
            p.init(st, false, target_dev);
            for (int i = 0; i <= 4; ++i) p.mark(i);
        }
    } else if (std::strcmp(scenario, "exception") == 0) {
        try {
            Drw2bProf p;
            p.init(st, false, target_dev);
            for (int i = 0; i <= 3; ++i) p.mark(i);
            throw 42;
        } catch (int) {}
    } else if (std::strcmp(scenario, "double_finish") == 0) {
        {
            Drw2bProf p;
            p.init(st, false, target_dev);
            for (int i = 0; i < 13; ++i) p.mark(i);
            p.finish(7, 8, 15, true, 123.0, 456.0, 789.0);
            p.mark(0);
            p.mark(12);
            p.finish(7, 8, 15, true, 123.0, 456.0, 789.0);
        }
    } else if (std::strcmp(scenario, "oob_marks") == 0) {
        {
            Drw2bProf p;
            p.init(st, false, target_dev);
            p.mark(-1);
            p.mark(0);
            p.mark(13);
            p.mark(9999);
            p.mark(12);
            p.finish(2, 4, 6, false, 1.0, 2.0, 3.0);
        }
    } else if (std::strcmp(scenario, "mark_before_init") == 0) {
        {
            Drw2bProf p;
            p.mark(0);
            p.mark(5);
            p.finish(1, 1, 2, false, 1.0, 2.0, 3.0);
            p.init(st, false, target_dev);
            for (int i = 0; i < 13; ++i) p.mark(i);
            p.finish(7, 8, 15, true, 123.0, 456.0, 789.0);
        }
    } else if (std::strcmp(scenario, "basic_no_finish") == 0) {
        {
            Drw2bProf p;
            p.init(st, false, target_dev);
            for (int i = 0; i < 13; ++i) p.mark(i);
        }
    } else if (std::strcmp(scenario, "device_changed_between") == 0) {
        {
            Drw2bProf p;
            p.init(st, false, target_dev);
            for (int i = 0; i < 3; ++i) p.mark(i);
            g_current_dev = init_dev;
        }
    } else if (std::strcmp(scenario, "getdev_fail") == 0) {
        g_getdev_fail = 1;
        {
            Drw2bProf p;
            p.init(st, false, target_dev);
            p.mark(0);
            p.finish(1, 1, 2, false, 1.0, 2.0, 3.0);
        }
    } else if (std::strcmp(scenario, "setdev_fail") == 0) {
        g_fail_set_dev = 1;
        {
            Drw2bProf p;
            p.init(st, false, target_dev);
            p.mark(0);
            p.finish(1, 1, 2, false, 1.0, 2.0, 3.0);
        }
    } else if (std::strcmp(scenario, "fail_create") == 0) {
        {
            Drw2bProf p;
            p.init(st, false, target_dev);
            p.mark(0);
            p.mark(1);
            p.finish(7, 8, 15, true, 123.0, 456.0, 789.0);
        }
    } else if (std::strcmp(scenario, "counter_mixed") == 0) {
        int ncycles = cycles > 0 ? cycles : 130;
        setenv("HERD_MUSA_PROFILE_DRW2B", "1", 1);
        for (int k = 0; k < 5; ++k) {
            Drw2bProf p; p.init(st, true, target_dev); p.mark(0); p.mark(1);
            p.finish(1, 1, 2, false, 1.0, 2.0, 3.0);
        }
        g_capturing_status = 1;
        for (int k = 0; k < 5; ++k) {
            Drw2bProf p; p.init(st, false, target_dev); p.mark(0); p.mark(1);
            p.finish(1, 1, 2, false, 1.0, 2.0, 3.0);
        }
        g_capturing_status = 0;
        setenv("HERD_MUSA_PROFILE_DRW2B", "0", 1);
        for (int k = 0; k < 5; ++k) {
            Drw2bProf p; p.init(st, false, target_dev); p.mark(0); p.mark(1);
            p.finish(1, 1, 2, false, 1.0, 2.0, 3.0);
        }
        setenv("HERD_MUSA_PROFILE_DRW2B", "1", 1);
        for (int k = 0; k < 2; ++k) {
            g_fail_create_at = g_create_calls + 2;
            Drw2bProf p; p.init(st, false, target_dev); p.mark(0); p.mark(1);
            p.finish(1, 1, 2, false, 1.0, 2.0, 3.0);
            g_fail_create_at = -1;
        }
        g_getdev_fail = 1;
        for (int k = 0; k < 2; ++k) {
            Drw2bProf p; p.init(st, false, target_dev); p.mark(0); p.mark(1);
            p.finish(1, 1, 2, false, 1.0, 2.0, 3.0);
        }
        g_getdev_fail = 0;
        g_fail_set_dev = 1;
        for (int k = 0; k < 2; ++k) {
            Drw2bProf p; p.init(st, false, target_dev); p.mark(0); p.mark(1);
            p.finish(1, 1, 2, false, 1.0, 2.0, 3.0);
        }
        g_fail_set_dev = 0;
        for (int k = 0; k < ncycles; ++k) {
            Drw2bProf p; p.init(st, false, target_dev);
            for (int i = 0; i < 13; ++i) p.mark(i);
            p.finish(k, 8, 16, false, 1.0, 2.0, 3.0);
        }
    } else {
        std::printf("UNKNOWN_SCENARIO\n");
        return 2;
    }

    std::printf("RESULT create_calls=%d create_ok=%d create_fail=%d destroy_calls=%d "
                "destroy_ok=%d destroy_null=%d destroy_bad=%d active_left=%d record=%d "
                "record_bad=%d record_bad_stream=%d sync=%d sync_bad=%d "
                "sync_not_last_created=%d elapsed=%d elapsed_bad=%d capture_calls=%d "
                "getdev_calls=%d setdev_calls=%d setdev_ok=%d setdev_fail=%d "
                "create_wrong_dev=%d destroy_wrong_dev=%d final_dev=%d pair_n=%d pairs=",
                g_create_calls, g_create_ok, g_create_fail, g_destroy_calls,
                g_destroy_ok, g_destroy_null, g_destroy_bad, g_active_events,
                g_record_calls, g_record_bad, g_record_bad_stream, g_sync_calls,
                g_sync_bad, g_sync_not_last_created, g_elapsed_calls, g_elapsed_bad,
                g_capture_calls, g_getdev_calls, g_setdev_calls, g_setdev_ok,
                g_setdev_fail, g_create_wrong_dev, g_destroy_wrong_dev,
                g_current_dev, g_pair_n);
    int shown = g_pair_n;
    if (shown > 13) shown = 13;
    for (int i = 0; i < shown; ++i) {
        if (i) std::printf(",");
        std::printf("%d:%d", g_pair_a[i], g_pair_b[i]);
    }
    std::printf("\n");
    return 0;
}
'''


def build_harness_cpp(src: str) -> str:
    clean = strip_comments(src)
    func = extract_function(clean, FUNC_NAME)
    if func is None:
        raise AssertionError(f"{FUNC_NAME} not found")
    sname, stext = extract_struct(func)
    if stext is None or sname is None:
        raise AssertionError("Drw2bProf struct not found")
    if sname != "Drw2bProf":
        stext = re.sub(r"\bstruct\s+" + re.escape(sname) + r"\b", "struct Drw2bProf", stext, count=1)
        stext = stext.replace("~" + sname, "~Drw2bProf")
    return CPP_PRELUDE + "\n" + stext + ";\n" + CPP_DRIVER


def compile_harness(cpp_src: str, td: Path, tag: str) -> Path:
    cpp_p = td / f"{tag}.cpp"
    exe = td / f"{tag}.bin"
    cpp_p.write_text(cpp_src, encoding="utf-8")
    r = subprocess.run(
        ["g++", "-std=c++20", "-O1", "-fsanitize=undefined",
         "-fno-sanitize-recover=all", "-o", str(exe), str(cpp_p)],
        capture_output=True, text=True, timeout=120,
    )
    if r.returncode != 0:
        raise AssertionError(f"harness compile failed ({tag}):\n{r.stderr[:3000]}")
    return exe


def run_scenario_raw(
    exe: Path,
    scenario: str,
    env_value: Optional[str],
    capture: str = "none",
    fail_create_at: Optional[int] = None,
    init_dev: int = 0,
    target_dev: int = 0,
    graph_allowed: bool = False,
    cycles: Optional[int] = None,
) -> Tuple[int, Dict[str, object], str, List[str], List[str]]:
    env = os.environ.copy()
    env.pop(ENV_NAME, None)
    if env_value is not None:
        env[ENV_NAME] = env_value
    cmd = [
        str(exe), scenario, capture,
        str(fail_create_at if fail_create_at is not None else 0),
        str(init_dev), str(target_dev),
        "1" if graph_allowed else "0",
        str(cycles if cycles is not None else 0),
    ]
    p = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=30)
    fields: Dict[str, object] = {}
    m = re.search(r"^RESULT (.+)$", p.stdout, re.M)
    if m:
        for token in m.group(1).split():
            k, v = token.split("=", 1)
            fields[k] = v if k == "pairs" else int(v)
    err_lines = [ln for ln in p.stderr.splitlines() if ln.strip()]
    stdout_lines = [ln for ln in p.stdout.splitlines() if ln.strip()]
    return p.returncode, fields, p.stderr, err_lines, stdout_lines


def run_scenario_ok(
    exe: Path,
    scenario: str,
    env_value: Optional[str],
    capture: str = "none",
    fail_create_at: Optional[int] = None,
    init_dev: int = 0,
    target_dev: int = 0,
    graph_allowed: bool = False,
    cycles: Optional[int] = None,
) -> Tuple[Dict[str, object], str, List[str]]:
    rc, fields, stderr_txt, err_lines, _stdout = run_scenario_raw(
        exe, scenario, env_value, capture, fail_create_at,
        init_dev, target_dev, graph_allowed, cycles,
    )
    if rc != 0:
        raise AssertionError(
            f"harness rc={rc} scenario={scenario} env={env_value!r} capture={capture} "
            f"fail={fail_create_at}\nstderr={stderr_txt[:1500]}"
        )
    if not fields:
        raise AssertionError(f"missing RESULT line scenario={scenario} stderr={stderr_txt[:1000]}")
    return fields, stderr_txt, err_lines


# ---------------------------------------------------------------------------
# Expected signatures & CCT rows
# ---------------------------------------------------------------------------

FULL_LINE = (
    "[herd-prof-drw2b] hit_n=7 sub_m=8 tot=15 sp=1: tot=2.500ms "
    "(h2d=0.125 eh=0.250 dproj=0.375 grA=0.500 prepAll=0.625 attend=0.750 "
    "grF=0.875 router=1.000 moe=1.125 grH=1.250 lm=1.375 d2h=1.500) "
    "host_us(embed=123.0 stage=456.0 work=789.0)"
)
SPARSE_FALSE_LINE = (
    "[herd-prof-drw2b] hit_n=3 sub_m=5 tot=8 sp=0: tot=2.500ms "
    "(h2d=0.125 eh=0.250 dproj=0.375 grA=0.500 prepAll=0.625 attend=0.750 "
    "grF=0.875 router=1.000 moe=1.125 grH=1.250 lm=1.375 d2h=1.500) "
    "host_us(embed=1.0 stage=2.0 work=3.0)"
)
OOB_LINE = (
    "[herd-prof-drw2b] hit_n=2 sub_m=4 tot=6 sp=0: tot=2.500ms "
    "(h2d=0.125 eh=0.250 dproj=0.375 grA=0.500 prepAll=0.625 attend=0.750 "
    "grF=0.875 router=1.000 moe=1.125 grH=1.250 lm=1.375 d2h=1.500) "
    "host_us(embed=1.0 stage=2.0 work=3.0)"
)
FULL_PAIRS = "1:2,2:3,3:4,4:5,5:6,6:7,7:8,8:9,9:10,10:11,11:12,12:13,1:13"

ZERO_ALL = {
    "create_calls": 0, "create_ok": 0, "create_fail": 0,
    "destroy_calls": 0, "destroy_ok": 0, "destroy_null": 0, "destroy_bad": 0,
    "active_left": 0, "record": 0, "record_bad": 0, "record_bad_stream": 0,
    "sync": 0, "sync_bad": 0, "sync_not_last_created": 0,
    "elapsed": 0, "elapsed_bad": 0,
    "capture_calls": 0, "getdev_calls": 0, "setdev_calls": 0,
    "setdev_ok": 0, "setdev_fail": 0,
    "create_wrong_dev": 0, "destroy_wrong_dev": 0, "final_dev": 0,
    "pair_n": 0, "pairs": "",
}

ZERO_CAPTURE_FAIL = {
    "create_calls": 0, "create_ok": 0, "create_fail": 0,
    "destroy_calls": 0, "destroy_ok": 0, "destroy_null": 0, "destroy_bad": 0,
    "active_left": 0, "record": 0, "record_bad": 0, "record_bad_stream": 0,
    "sync": 0, "sync_bad": 0, "sync_not_last_created": 0,
    "elapsed": 0, "elapsed_bad": 0,
    "capture_calls": 1, "getdev_calls": 0, "setdev_calls": 0,
    "setdev_ok": 0, "setdev_fail": 0,
    "create_wrong_dev": 0, "destroy_wrong_dev": 0, "final_dev": 0,
    "pair_n": 0, "pairs": "",
}

FULL_NORMAL = {
    "create_calls": 13, "create_ok": 13, "create_fail": 0,
    "destroy_calls": 13, "destroy_ok": 13, "destroy_null": 0, "destroy_bad": 0,
    "active_left": 0, "record": 13, "record_bad": 0, "record_bad_stream": 0,
    "sync": 1, "sync_bad": 0, "sync_not_last_created": 0,
    "elapsed": 13, "elapsed_bad": 0,
    "capture_calls": 1, "getdev_calls": 1, "setdev_calls": 0,
    "setdev_ok": 0, "setdev_fail": 0,
    "create_wrong_dev": 0, "destroy_wrong_dev": 0,
    "final_dev": 0, "pair_n": 13, "pairs": FULL_PAIRS,
}


def full_switch(target: int, initial: int) -> Dict[str, object]:
    d = dict(FULL_NORMAL)
    d.update({
        "setdev_calls": 3, "setdev_ok": 3,
        "final_dev": initial,
    })
    return d


# (case_id, scenario, env, capture, fail_at, init_dev, target_dev, graph_allowed, cycles, exp, err_n, line_substr)
CCT_ROWS: List[Tuple] = [
    # R2: env strict gating, default OFF = zero CUDA runtime calls
    ("env_unset", "full", None, "none", None, 0, 0, False, None, ZERO_ALL, 0, None),
    ("env_empty", "full", "", "none", None, 0, 0, False, None, ZERO_ALL, 0, None),
    ("env_zero", "full", "0", "none", None, 0, 0, False, None, ZERO_ALL, 0, None),
    ("env_two", "full", "2", "none", None, 0, 0, False, None, ZERO_ALL, 0, None),
    ("env_ten", "full", "10", "none", None, 0, 0, False, None, ZERO_ALL, 0, None),
    ("env_zero_one", "full", "01", "none", None, 0, 0, False, None, ZERO_ALL, 0, None),
    ("env_true", "full", "true", "none", None, 0, 0, False, None, ZERO_ALL, 0, None),
    ("env_lead_space", "full", " 1", "none", None, 0, 0, False, None, ZERO_ALL, 0, None),
    ("env_trail_space", "full", "1 ", "none", None, 0, 0, False, None, ZERO_ALL, 0, None),
    ("env_switch_off_zero_calls", "full", None, "none", None, 1, 0, False, None, {
        **ZERO_ALL, "final_dev": 1,
    }, 0, None),
    # R3: allow_graph=true or capturing stream -> fail closed
    ("graph_allowed_env1", "full", "1", "none", None, 0, 0, True, None, ZERO_ALL, 0, None),
    ("capture_active", "full", "1", "active", None, 0, 0, False, None, ZERO_CAPTURE_FAIL, 0, None),
    ("capture_invalidated", "full", "1", "invalidated", None, 0, 0, False, None, ZERO_CAPTURE_FAIL, 0, None),
    ("capture_apifail", "full", "1", "apifail", None, 0, 0, False, None, ZERO_CAPTURE_FAIL, 0, None),
    # R4: full lifecycle, sparse flags, pair mapping, output format
    ("full_normal", "full", "1", "none", None, 0, 0, False, None, FULL_NORMAL, 1, FULL_LINE),
    ("full_sparse_false", "full_sparse_false", "1", "none", None, 0, 0, False, None, FULL_NORMAL, 1, SPARSE_FALSE_LINE),
    # R7: device switch/restore and failures
    ("full_switch_1to0", "full", "1", "none", None, 1, 0, False, None, full_switch(0, 1), 1, FULL_LINE),
    ("full_switch_0to1", "full", "1", "none", None, 0, 1, False, None, full_switch(1, 0), 1, FULL_LINE),
    ("getdev_fail", "getdev_fail", "1", "none", None, 0, 0, False, None, {
        **ZERO_ALL, "capture_calls": 1, "getdev_calls": 1,
    }, 0, None),
    ("setdev_fail", "setdev_fail", "1", "none", None, 1, 0, False, None, {
        **ZERO_ALL, "capture_calls": 1, "getdev_calls": 1,
        "setdev_calls": 1, "setdev_ok": 0, "setdev_fail": 1, "final_dev": 1,
    }, 0, None),
    # R5: early exit, exception, partial create failures k=1,2,7,13, no finish
    ("partial_marks", "partial_marks", "1", "none", None, 1, 0, False, None, {
        "create_calls": 13, "create_ok": 13, "destroy_calls": 13, "destroy_ok": 13,
        "active_left": 0, "record": 5, "record_bad": 0, "sync": 0, "elapsed": 0,
        "pair_n": 0, "pairs": "", "capture_calls": 1, "getdev_calls": 1,
        "setdev_calls": 3, "setdev_ok": 3, "create_wrong_dev": 0,
        "destroy_wrong_dev": 0, "final_dev": 1,
    }, 0, None),
    ("exception_unwind", "exception", "1", "none", None, 1, 0, False, None, {
        "create_calls": 13, "create_ok": 13, "destroy_calls": 13, "destroy_ok": 13,
        "active_left": 0, "record": 4, "record_bad": 0, "sync": 0, "elapsed": 0,
        "pair_n": 0, "pairs": "", "final_dev": 1,
        "create_wrong_dev": 0, "destroy_wrong_dev": 0,
    }, 0, None),
    ("basic_no_finish", "basic_no_finish", "1", "none", None, 0, 0, False, None, {
        "create_calls": 13, "create_ok": 13, "destroy_calls": 13, "destroy_ok": 13,
        "active_left": 0, "record": 13, "record_bad": 0, "sync": 0, "elapsed": 0,
        "pair_n": 0, "pairs": "", "final_dev": 0,
    }, 0, None),
    ("fail_create_k1", "fail_create", "1", "none", 1, 0, 0, False, None, {
        "create_calls": 1, "create_ok": 0, "create_fail": 1,
        "destroy_calls": 0, "destroy_ok": 0, "destroy_null": 0, "destroy_bad": 0,
        "active_left": 0, "record": 0, "sync": 0, "elapsed": 0, "pair_n": 0,
        "final_dev": 0, "capture_calls": 1, "getdev_calls": 1, "setdev_calls": 0,
    }, 0, None),
    ("fail_create_k2", "fail_create", "1", "none", 2, 0, 0, False, None, {
        "create_calls": 2, "create_ok": 1, "create_fail": 1,
        "destroy_calls": 1, "destroy_ok": 1, "destroy_null": 0, "destroy_bad": 0,
        "active_left": 0, "record": 0, "sync": 0, "elapsed": 0, "pair_n": 0,
        "final_dev": 0, "setdev_calls": 0,
    }, 0, None),
    ("fail_create_k7_switch", "fail_create", "1", "none", 7, 1, 0, False, None, {
        "create_calls": 7, "create_ok": 6, "create_fail": 1,
        "destroy_calls": 6, "destroy_ok": 6, "destroy_null": 0, "destroy_bad": 0,
        "active_left": 0, "record": 0, "sync": 0, "elapsed": 0, "pair_n": 0,
        "final_dev": 1, "capture_calls": 1, "getdev_calls": 1,
        "setdev_calls": 2, "setdev_ok": 2,
        "create_wrong_dev": 0, "destroy_wrong_dev": 0,
    }, 0, None),
    ("fail_create_k13_switch", "fail_create", "1", "none", 13, 1, 0, False, None, {
        "create_calls": 13, "create_ok": 12, "create_fail": 1,
        "destroy_calls": 12, "destroy_ok": 12, "destroy_null": 0, "destroy_bad": 0,
        "active_left": 0, "record": 0, "sync": 0, "elapsed": 0, "pair_n": 0,
        "final_dev": 1, "setdev_calls": 2, "setdev_ok": 2,
        "create_wrong_dev": 0, "destroy_wrong_dev": 0,
    }, 0, None),
    # R6: idempotency and bounds
    ("double_finish", "double_finish", "1", "none", None, 0, 0, False, None, {
        **FULL_NORMAL,
    }, 1, FULL_LINE),
    ("oob_marks", "oob_marks", "1", "none", None, 0, 0, False, None, {
        **FULL_NORMAL,
        "record": 2, "record_bad": 0, "sync": 1, "elapsed": 13,
    }, 1, OOB_LINE),
    ("mark_before_init", "mark_before_init", "1", "none", None, 0, 0, False, None, FULL_NORMAL, 1, FULL_LINE),
    # R7 adversarial: external device drift before destructor
    ("device_changed_between", "device_changed_between", "1", "none", None, 1, 0, False, None, {
        "create_calls": 13, "create_ok": 13, "destroy_calls": 13, "destroy_ok": 13,
        "active_left": 0, "record": 3, "record_bad": 0, "sync": 0, "elapsed": 0,
        "pair_n": 0, "create_wrong_dev": 0, "destroy_wrong_dev": 0,
        "setdev_calls": 3, "setdev_ok": 3, "final_dev": 1,
    }, 0, None),
]


class TestWaveX33AProfileDrw2b(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.src = SEAMS_CPP.read_text(encoding="utf-8")
        cls.limit = parse_counter_limit(cls.src)
        cls._td = tempfile.TemporaryDirectory(prefix="herd_x33a_qa_")
        cls.td = Path(cls._td.name)
        cls.exe = compile_harness(build_harness_cpp(cls.src), cls.td, "live")

    @classmethod
    def tearDownClass(cls) -> None:
        cls._td.cleanup()

    def test_r1_live_static_contract(self) -> None:
        errs = audit_r1(self.src)
        if errs:
            msg = "\n".join(f"  {rid}: {detail}" for rid, detail in errs)
            self.fail(f"R1 static contract violations ({len(errs)}):\n{msg}")

    def test_r2_to_r7_behavioral_cct_matrix(self) -> None:
        self.assertTrue(1 <= self.limit <= 256,
                        f"parsed counter limit {self.limit} out of [1,256]")
        for row in CCT_ROWS:
            (case_id, scenario, env_val, capture, fail_at,
             init_dev, target_dev, graph_allowed, cycles,
             exp, err_n, line_substr) = row
            with self.subTest(case=case_id):
                fields, stderr_txt, lines = run_scenario_ok(
                    self.exe, scenario, env_val, capture=capture,
                    fail_create_at=fail_at, init_dev=init_dev,
                    target_dev=target_dev, graph_allowed=graph_allowed,
                    cycles=cycles,
                )
                for k, v in exp.items():
                    self.assertEqual(
                        fields.get(k), v,
                        f"[{case_id}] field {k}: got {fields.get(k)!r}, want {v!r} (all={fields})",
                    )
                self.assertEqual(
                    len(lines), err_n,
                    f"[{case_id}] stderr lines={lines!r}, want {err_n} (stderr={stderr_txt!r})",
                )
                if line_substr is not None:
                    self.assertIn(line_substr, stderr_txt,
                                  f"[{case_id}] missing expected profile line; got {stderr_txt!r}")

    def test_r8_bounded_counter_mixed_attempts(self) -> None:
        cycles = self.limit + 50
        fields, stderr_txt, lines = run_scenario_ok(
            self.exe, "counter_mixed", "1", init_dev=1, target_dev=0, cycles=cycles,
        )
        succeeded = min(cycles, self.limit)
        # 2 failed-create attempts (1 ok create + 1 failed create each) before the valid cycles.
        exp = {
            "create_calls": 4 + succeeded * 13,
            "create_ok": 2 + succeeded * 13,
            "create_fail": 2,
            "destroy_calls": 2 + succeeded * 13,
            "destroy_ok": 2 + succeeded * 13,
            "destroy_null": 0,
            "destroy_bad": 0,
            "active_left": 0,
            "record": succeeded * 13,
            "record_bad": 0,
            "record_bad_stream": 0,
            "sync": succeeded,
            "sync_bad": 0,
            "sync_not_last_created": 0,
            "elapsed": succeeded * 13,
            "elapsed_bad": 0,
            "pair_n": succeeded * 13,
            "create_wrong_dev": 0,
            "destroy_wrong_dev": 0,
            "final_dev": 1,
        }
        for k, v in exp.items():
            self.assertEqual(fields.get(k), v,
                             f"[counter_mixed] field {k}: got {fields.get(k)!r}, want {v!r}")
        self.assertEqual(len(lines), succeeded,
                         f"[counter_mixed] printed lines={len(lines)}, want {succeeded}")
        for ln in lines:
            self.assertRegex(
                ln,
                r"^\[herd-prof-drw2b\] hit_n=\d+ sub_m=8 tot=16 sp=0: tot=2\.500ms "
                r"\(h2d=0\.125 eh=0\.250 dproj=0\.375 grA=0\.500 prepAll=0\.625 attend=0\.750 "
                r"grF=0\.875 router=1\.000 moe=1\.125 grH=1\.250 lm=1\.375 d2h=1\.500\) "
                r"host_us\(embed=1\.0 stage=2\.0 work=3\.0\)$",
            )
        self.assertIn(f"hit_n={succeeded - 1} sub_m=8 tot=16 sp=0", lines[-1])

    # -----------------------------------------------------------------------
    # R9 static mutants killed by exact rule IDs
    # -----------------------------------------------------------------------

    def test_r9_static_mutants_killed(self) -> None:
        self.assertEqual(audit_r1(self.src), [], "clean live source must pass R1")

        def capture_after_create(src: str) -> str:
            old_cap = (
                "            cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;\n"
                "            if (cudaStreamIsCapturing(s, &cap) != cudaSuccess || "
                "cap != cudaStreamCaptureStatusNone) return;\n"
            )
            s = _replace_once(src, old_cap, "            cudaStreamCaptureStatus cap = "
                                            "cudaStreamCaptureStatusNone;\n", "cap-decl")
            return _replace_once(
                s,
                "            ++prof_drw2b_cnt;\n",
                "            if (cudaStreamIsCapturing(s, &cap) != cudaSuccess || "
                "cap != cudaStreamCaptureStatusNone) return;\n"
                "            ++prof_drw2b_cnt;\n",
                "cap-after-create",
            )

        dtor_old = (
            "        ~Drw2bProf() {\n"
            "            if (created) {\n"
            "                if (dev >= 0 && dev != prev_dev) (void)cudaSetDevice(dev);\n"
            "                for (int i = 0; i < kEvents; ++i) {\n"
            "                    if (ev[i]) {\n"
            "                        (void)cudaEventDestroy(ev[i]);\n"
            "                        ev[i] = nullptr;\n"
            "                    }\n"
            "                }\n"
            "                created = false;\n"
            "                active = false;\n"
            "                if (prev_dev >= 0 && prev_dev != dev) (void)cudaSetDevice(prev_dev);\n"
            "            }\n"
            "        }\n"
        )
        dtor_no_destroy = (
            "        ~Drw2bProf() {\n"
            "            if (created) {\n"
            "                if (dev >= 0 && dev != prev_dev) (void)cudaSetDevice(dev);\n"
            "                for (int i = 0; i < kEvents; ++i) ev[i] = nullptr;\n"
            "                created = false;\n"
            "                active = false;\n"
            "                if (prev_dev >= 0 && prev_dev != dev) (void)cudaSetDevice(prev_dev);\n"
            "            }\n"
            "        }\n"
        )
        dtor_no_restore = (
            "        ~Drw2bProf() {\n"
            "            if (created) {\n"
            "                for (int i = 0; i < kEvents; ++i) {\n"
            "                    if (ev[i]) {\n"
            "                        (void)cudaEventDestroy(ev[i]);\n"
            "                        ev[i] = nullptr;\n"
            "                    }\n"
            "                }\n"
            "                created = false;\n"
            "                active = false;\n"
            "            }\n"
            "        }\n"
        )
        cleanup_old = (
            "            if (!ok) {\n"
            "                for (int i = 0; i < kEvents; ++i) {\n"
            "                    if (ev[i]) {\n"
            "                        (void)cudaEventDestroy(ev[i]);\n"
            "                        ev[i] = nullptr;\n"
            "                    }\n"
            "                }\n"
            "                if (prev_dev >= 0 && prev_dev != dev) (void)cudaSetDevice(prev_dev);\n"
            "                prev_dev = -1;\n"
            "                dev = -1;\n"
            "                created = false;\n"
            "                active = false;\n"
            "                return;\n"
            "            }\n"
        )
        static_mutants: List[Tuple[str, Callable[[str], str], str]] = [
            ("M01_ENV_VAR_NAME",
             lambda s: _replace_once(s, '"HERD_MUSA_PROFILE_DRW2B"',
                                     '"HERD_MUSA_PROFILE_DRW2B_BROKEN"', "M01"),
             "R1_ENV_VAR_MISSING"),
            ("M02_ENV_STRICT_ONE",
             lambda s: _replace_once(s, "!(v[0] == '1' && v[1] == '\\0')",
                                     "!(v[0] == '1')", "M02"),
             "R1_ENV_STRICT_ONE_BAD"),
            ("M03_GRAPH_GUARD_REMOVED",
             lambda s: _replace_once(s, "            if (graph_allowed) return;\n",
                                     "            // graph guard removed\n", "M03"),
             "R1_GRAPH_GUARD_MISSING"),
            ("M04_CAPTURE_GUARD_REMOVED",
             lambda s: _replace_once(
                 s,
                 "            cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;\n"
                 "            if (cudaStreamIsCapturing(s, &cap) != cudaSuccess || "
                 "cap != cudaStreamCaptureStatusNone) return;\n",
                 "            // capture guard removed\n", "M04"),
             "R1_CAPTURE_GUARD_MISSING"),
            ("M05_CAPTURE_STATUS_WEAKENED",
             lambda s: _replace_once(s, " || cap != cudaStreamCaptureStatusNone", "", "M05"),
             "R1_CAPTURE_STATUS_BAD"),
            ("M06_CAPTURE_ORDER_SWAPPED", capture_after_create, "R1_CAPTURE_ORDER_BAD"),
            ("M07_COUNTER_GUARD_REMOVED",
             lambda s: _replace_once(s, "            if (prof_drw2b_cnt >= 80) return;\n",
                                     "            // counter guard removed\n", "M07"),
             "R1_COUNTER_LIMIT_BAD"),
            ("M08_COUNTER_LIMIT_TOO_BIG",
             lambda s: _replace_once(s, "if (prof_drw2b_cnt >= 80) return;",
                                     "if (prof_drw2b_cnt >= 9999) return;", "M08"),
             "R1_COUNTER_LIMIT_BAD"),
            ("M09_COUNTER_INCREMENT_REMOVED",
             lambda s: _replace_once(s, "            ++prof_drw2b_cnt;\n",
                                     "            (void)prof_drw2b_cnt;\n", "M09"),
             "R1_COUNTER_INCREMENT_MISSING"),
            ("M10_EVENT_ARRAY_SIZE",
             lambda s: _replace_once(s, "cudaEvent_t ev[13]{};", "cudaEvent_t ev[12]{};", "M10"),
             "R1_EVENT_ARRAY_BAD"),
            ("M11_DTOR_REMOVED",
             lambda s: _replace_once(s, dtor_old, "        // destructor removed\n", "M11"),
             "R1_RAII_DTOR_DESTROY_MISSING"),
            ("M12_DTOR_DESTROY_REMOVED",
             lambda s: _replace_once(s, dtor_old, dtor_no_destroy, "M12"),
             "R1_RAII_DTOR_DESTROY_MISSING"),
            ("M13_DTOR_DEVICE_RESTORE_REMOVED",
             lambda s: _replace_once(s, dtor_old, dtor_no_restore, "M13"),
             "R1_DTOR_DEVICE_RESTORE_MISSING"),
            ("M14_PARTIAL_CLEANUP_REMOVED",
             lambda s: _replace_once(s, cleanup_old, "            if (!ok) { return; }\n", "M14"),
             "R1_PARTIAL_CREATE_CLEANUP_MISSING"),
            ("M15_MARKER_BROKEN",
             lambda s: _replace_once(s, "[herd-prof-drw2b]", "[herd-prof-drw2bX]", "M15"),
             "R1_MARKER_MISSING"),
            ("M16_SEGMENT_RENAMED",
             lambda s: _replace_once(s, "prepAll=%.3f", "prepall=%.3f", "M16"),
             "R1_SEGMENT_FORMAT_BAD"),
            ("M17_SEGMENT_SWAPPED",
             lambda s: _replace_once(s, "grH=%.3f lm=%.3f d2h=%.3f",
                                     "grH=%.3f d2h=%.3f lm=%.3f", "M17"),
             "R1_SEGMENT_FORMAT_BAD"),
            ("M18_MARK5_REMOVED",
             lambda s: _replace_once(s, "        drw2b_prof.mark(5);\n", "", "M18"),
             "R1_MARK_ORDER_BAD"),
            ("M19_MARK3_4_SWAPPED",
             lambda s: _replace_once(
                 s,
                 "        drw2b_prof.mark(3);\n"
                 "        e->gr_read(B.hc_attn, e->r_, e->xn_, e->xq_, e->gr_inj_attn_, tot_m);\n"
                 "        drw2b_prof.mark(4);\n",
                 "        drw2b_prof.mark(4);\n"
                 "        e->gr_read(B.hc_attn, e->r_, e->xn_, e->xq_, e->gr_inj_attn_, tot_m);\n"
                 "        drw2b_prof.mark(3);\n", "M19"),
             "R1_MARK_ORDER_BAD"),
            ("M20_FINISH_IDEMPOTENCY_GUARD",
             lambda s: _replace_once(
                 s,
                 "            if (!active || reported) return;\n            reported = true;\n",
                 "            if (!active) return;\n            reported = true;\n", "M20"),
             "R1_FINISH_IDEMPOTENT_BAD"),
            ("M21_FINISH_SYNC_EV11",
             lambda s: _replace_once(s, "(void)cudaEventSynchronize(ev[12]);",
                                     "(void)cudaEventSynchronize(ev[11]);", "M21"),
             "R1_FINISH_SYNC_BAD"),
            ("M22_FINISH_ELAPSED_TOTAL_EV11",
             lambda s: _replace_once(s, "(void)cudaEventElapsedTime(&tot_ms, ev[0], ev[12]);",
                                     "(void)cudaEventElapsedTime(&tot_ms, ev[0], ev[11]);", "M22"),
             "R1_FINISH_ELAPSED_BAD"),
            ("M23_MARK_BOUNDS_REMOVED",
             lambda s: _replace_once(
                 s,
                 "if (idx >= 0 && idx < kEvents) (void)cudaEventRecord(ev[idx], st);",
                 "(void)cudaEventRecord(ev[idx], st);", "M23"),
             "R1_MARK_BOUNDS_BAD"),
            ("M24_MARK_REPORTED_GUARD_REMOVED",
             lambda s: _replace_once(
                 s,
                 "        void mark(int idx) {\n            if (!active || reported) return;\n",
                 "        void mark(int idx) {\n            if (!active) return;\n", "M24"),
             "R1_MARK_GUARD_BAD"),
            ("M25_INIT_CALL_REMOVED",
             lambda s: _replace_once(s, "    drw2b_prof.init(st, allow_graph, e->device_);\n",
                                     "    // init removed\n", "M25"),
             "R1_INIT_CALL_ORDER_BAD"),
            ("M26_FINISH_CALL_HOST_SWAP",
             lambda s: _replace_once(s, "prof_embed_us, prof_stage_us, prof_work_host_us",
                                     "prof_stage_us, prof_embed_us, prof_work_host_us", "M26"),
             "R1_FINISH_CALL_BAD"),
            ("M27_CAPTURE_OR_TO_AND",
             lambda s: _replace_once(
                 s,
                 "if (cudaStreamIsCapturing(s, &cap) != cudaSuccess || "
                 "cap != cudaStreamCaptureStatusNone) return;",
                 "if (cudaStreamIsCapturing(s, &cap) != cudaSuccess && "
                 "cap != cudaStreamCaptureStatusNone) return;", "M27"),
             "R1_CAPTURE_STATUS_BAD"),
        ]
        for name, mutator, expected_rule in static_mutants:
            with self.subTest(mutant=name):
                mutated = mutator(self.src)
                self.assertNotEqual(mutated, self.src)
                ids = [rid for rid, _ in audit_r1(mutated)]
                self.assertIn(expected_rule, ids,
                              f"{name}: expected rule {expected_rule}, got {ids[:8]}")

    # -----------------------------------------------------------------------
    # R10 behavioral mutants killed by the harness
    # -----------------------------------------------------------------------

    def test_r10_behavioral_mutants_killed_by_harness(self) -> None:
        dtor_old = (
            "        ~Drw2bProf() {\n"
            "            if (created) {\n"
            "                if (dev >= 0 && dev != prev_dev) (void)cudaSetDevice(dev);\n"
            "                for (int i = 0; i < kEvents; ++i) {\n"
            "                    if (ev[i]) {\n"
            "                        (void)cudaEventDestroy(ev[i]);\n"
            "                        ev[i] = nullptr;\n"
            "                    }\n"
            "                }\n"
            "                created = false;\n"
            "                active = false;\n"
            "                if (prev_dev >= 0 && prev_dev != dev) (void)cudaSetDevice(prev_dev);\n"
            "            }\n"
            "        }\n"
        )

        # Each entry: (name, mutator, runner_spec) where runner_spec returns (args_kwargs, check_fn(fields, lines, rc)->bool killed)
        mutants: List[Tuple[str, Callable[[str], str], Callable[[Path], Tuple[bool, str]]]] = []

        def add(name: str, mutator: Callable[[str], str],
                scenario: str, env_val: Optional[str], check: Callable[[Dict[str, object], List[str], int], bool],
                *, capture: str = "none", fail_at: Optional[int] = None,
                init_dev: int = 0, target_dev: int = 0,
                graph_allowed: bool = False, cycles: Optional[int] = None) -> None:
            def run(exe: Path) -> Tuple[bool, str]:
                rc, fields, stderr_txt, lines, _stdout = run_scenario_raw(
                    exe, scenario, env_val, capture=capture, fail_create_at=fail_at,
                    init_dev=init_dev, target_dev=target_dev,
                    graph_allowed=graph_allowed, cycles=cycles,
                )
                if rc != 0:
                    return True, f"rc={rc} stderr={stderr_txt[:200]}"
                killed = check(fields, lines, rc)
                return killed, f"fields={fields} lines={len(lines)}"
            mutants.append((name, mutator, run))

        add("B01_ENV_PREFIX_PERMISSIVE",
            lambda s: _replace_once(s, "!(v[0] == '1' && v[1] == '\\0')",
                                    "!(v[0] == '1')", "B01"),
            "full", "10", lambda f, l, rc: f.get("create_ok") != 0 or len(l) != 0)
        add("B02_GRAPH_GUARD_REMOVED",
            lambda s: _replace_once(s, "            if (graph_allowed) return;\n",
                                    "            // graph guard removed\n", "B02"),
            "full", "1", lambda f, l, rc: f.get("create_ok") != 0,
            graph_allowed=True)
        add("B03_CAPTURE_STATUS_INVERTED",
            lambda s: _replace_once(s, "cap != cudaStreamCaptureStatusNone",
                                    "cap == cudaStreamCaptureStatusNone", "B03"),
            "full", "1", lambda f, l, rc: f.get("create_ok") != 0,
            capture="active")
        add("B04_PARTIAL_CLEANUP_REMOVED",
            lambda s: _replace_once(
                s,
                "            if (!ok) {\n"
                "                for (int i = 0; i < kEvents; ++i) {\n"
                "                    if (ev[i]) {\n"
                "                        (void)cudaEventDestroy(ev[i]);\n"
                "                        ev[i] = nullptr;\n"
                "                    }\n"
                "                }\n"
                "                if (prev_dev >= 0 && prev_dev != dev) (void)cudaSetDevice(prev_dev);\n"
                "                prev_dev = -1;\n"
                "                dev = -1;\n"
                "                created = false;\n"
                "                active = false;\n"
                "                return;\n"
                "            }\n",
                "            if (!ok) { return; }\n", "B04"),
            "fail_create", "1", lambda f, l, rc: f.get("active_left") != 0 or f.get("final_dev") != 1,
            fail_at=2, init_dev=1, target_dev=0)
        add("B05_DTOR_DESTROY_REMOVED",
            lambda s: _replace_once(s, dtor_old,
                                    "        ~Drw2bProf() {\n"
                                    "            if (created) {\n"
                                    "                for (int i = 0; i < kEvents; ++i) ev[i] = nullptr;\n"
                                    "                created = false; active = false;\n"
                                    "            }\n"
                                    "        }\n", "B05"),
            "full", "1", lambda f, l, rc: f.get("destroy_calls") != 13 or f.get("active_left") != 0)
        add("B06_DTOR_RESTORE_REMOVED",
            lambda s: _replace_once(
                s, dtor_old,
                "        ~Drw2bProf() {\n"
                "            if (created) {\n"
                "                if (dev >= 0 && dev != prev_dev) (void)cudaSetDevice(dev);\n"
                "                for (int i = 0; i < kEvents; ++i) {\n"
                "                    if (ev[i]) { (void)cudaEventDestroy(ev[i]); ev[i] = nullptr; }\n"
                "                }\n"
                "                created = false; active = false;\n"
                "            }\n"
                "        }\n", "B06"),
            "full", "1", lambda f, l, rc: f.get("final_dev") != 1,
            init_dev=1, target_dev=0)
        add("B07_COUNTER_GUARD_REMOVED",
            lambda s: _replace_once(s, "            if (prof_drw2b_cnt >= 80) return;\n",
                                    "            // counter guard removed\n", "B07"),
            "counter_mixed", "1",
            lambda f, l, rc: f.get("sync") != self.limit,
            init_dev=1, target_dev=0, cycles=self.limit + 50)
        add("B08_DOUBLE_FINISH_PRINTS_TWICE",
            lambda s: _replace_once(
                s,
                "            if (!active || reported) return;\n            reported = true;\n",
                "            if (!active) return;\n            reported = true;\n", "B08"),
            "double_finish", "1",
            lambda f, l, rc: len(l) != 1 or f.get("sync") != 1 or f.get("elapsed") != 13)
        add("B09_MARK_AFTER_FINISH_RECORDS",
            lambda s: _replace_once(
                s,
                "        void mark(int idx) {\n            if (!active || reported) return;\n",
                "        void mark(int idx) {\n            if (!active) return;\n", "B09"),
            "double_finish", "1",
            lambda f, l, rc: f.get("record") != 13)
        add("B10_MARK_BOUNDS_WEAKENED",
            lambda s: _replace_once(
                s,
                "if (idx >= 0 && idx < kEvents) (void)cudaEventRecord(ev[idx], st);",
                "if (idx >= 0 && idx <= kEvents + 1) (void)cudaEventRecord(ev[idx], st);", "B10"),
            "oob_marks", "1",
            lambda f, l, rc: f.get("record") != 2 or f.get("record_bad") != 0)
        add("B11_SYNC_WRONG_EVENT",
            lambda s: _replace_once(s, "(void)cudaEventSynchronize(ev[12]);",
                                    "(void)cudaEventSynchronize(ev[11]);", "B11"),
            "full", "1", lambda f, l, rc: f.get("sync_not_last_created") != 0)
        add("B12_TOTAL_ELAPSED_PAIR_WRONG",
            lambda s: _replace_once(s, "(void)cudaEventElapsedTime(&tot_ms, ev[0], ev[12]);",
                                    "(void)cudaEventElapsedTime(&tot_ms, ev[0], ev[11]);", "B12"),
            "full", "1", lambda f, l, rc: f.get("pairs") != FULL_PAIRS)
        add("B13_COUNTER_INCREMENT_REMOVED",
            lambda s: _replace_once(s, "            ++prof_drw2b_cnt;\n",
                                    "            (void)prof_drw2b_cnt;\n", "B13"),
            "counter_mixed", "1", lambda f, l, rc: f.get("sync") != self.limit,
            init_dev=1, target_dev=0, cycles=self.limit + 50)
        add("B14_DEVICE_NOT_SET_IN_INIT",
            lambda s: _replace_once(
                s,
                "            if (device != cur_dev) {\n"
                "                if (cudaSetDevice(device) != cudaSuccess) return;\n"
                "            }\n",
                "            (void)cur_dev;\n", "B14"),
            "full", "1", lambda f, l, rc: f.get("create_wrong_dev") != 0 or f.get("final_dev") != 1,
            init_dev=1, target_dev=0)
        add("B15_SPARSE_FLAG_HARDCODED",
            lambda s: _replace_once(s, "sparse_v ? 1 : 0", "0", "B15"),
            "full", "1", lambda f, l, rc: not any("sp=1" in ln for ln in l))
        add("B16_SEGMENT_ELAPSED_ORDER_WRONG",
            lambda s: _replace_once(s, "(void)cudaEventElapsedTime(&seg_ms[i], ev[i], ev[i + 1]);",
                                    "(void)cudaEventElapsedTime(&seg_ms[i], ev[i], ev[i]);", "B16"),
            "full", "1", lambda f, l, rc: f.get("pairs") != FULL_PAIRS)
        add("B17_CAPTURE_OR_TO_AND",
            lambda s: _replace_once(
                s,
                "if (cudaStreamIsCapturing(s, &cap) != cudaSuccess || "
                "cap != cudaStreamCaptureStatusNone) return;",
                "if (cudaStreamIsCapturing(s, &cap) != cudaSuccess && "
                "cap != cudaStreamCaptureStatusNone) return;", "B17"),
            "full", "1", lambda f, l, rc: f.get("create_ok") != 0,
            capture="active")

        for idx, (name, mutator, runner) in enumerate(mutants):
            with self.subTest(mutant=name):
                mutated = mutator(self.src)
                self.assertNotEqual(mutated, self.src)
                exe = compile_harness(build_harness_cpp(mutated), self.td, f"bmut{idx}")
                killed, detail = runner(exe)
                self.assertTrue(killed, f"{name}: mutant survived harness: {detail}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
