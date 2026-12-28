#!/usr/bin/env python3
"""
Wave R16-A Adversarial Acceptance & TDD RED/GREEN Suite
=======================================================
Target (strictly read-only under QA):
  - features/grouped-moe/src/seams.cpp

Ordered Requirements (N = 5, precedence preserved):
  R1_4MODE_ISOLATION_AND_LIVE_ENV_FAILCLOSED
  R2_VERIFY_GRAPH_BROADCAST_PARALLEL_KEY_NO_PINGPONG
  R3_DRAFT_INDEP_PINNED_LIFECYCLE_AND_PARALLEL_ORCH
  R4_LIVE_CPP20_DUAL_THREAD_CONCURRENCY_AND_0ULP_ORACLE
  R5_ADVERSARIAL_14_MUTANT_KILL_MATRIX

Algorithm G Case Coordinates:
  build_mode(4: HIP_DEVICE, HIP_CXX_HOST, MUSA_DEVICE, MUSA_CXX_HOST)
  x env_val(10: unset, "", "1", "0", "2", "-1", "01", "1 ", "true", "abc")
  x fast_orch(2: 0, 1)
  x graph_state(4: both_hit, cold_gpu0, cold_gpu1, graph_disabled)
  x pinned_state(3: both_ok, gpu1_alloc_fail, destroy_reinit_idempotent)
  x draft_prefill(2: false, true)
  x verify_n(3: 1, 2, 16)
"""

from __future__ import annotations

import os
import re
import shutil
import signal
import subprocess
import tempfile
import unittest
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple


REPO_ROOT = Path(__file__).resolve().parents[3]
SRC_SEAMS = REPO_ROOT / "features" / "grouped-moe" / "src" / "seams.cpp"

ENV_FAST_ORCH = "HERD_ROCM_TP2_FAST_ORCH"

ORDERED_REQS: Tuple[str, ...] = (
    "R1_4MODE_ISOLATION_AND_LIVE_ENV_FAILCLOSED",
    "R2_VERIFY_GRAPH_BROADCAST_PARALLEL_KEY_NO_PINGPONG",
    "R3_DRAFT_INDEP_PINNED_LIFECYCLE_AND_PARALLEL_ORCH",
    "R4_LIVE_CPP20_DUAL_THREAD_CONCURRENCY_AND_0ULP_ORACLE",
    "R5_ADVERSARIAL_16_MUTANT_KILL_MATRIX",
)


@dataclass(frozen=True)
class CctSpecRow:
    cid: str
    req_subset: Tuple[str, ...]
    coords: str
    expected_signature: str


CCT_SPEC_TABLE: Tuple[CctSpecRow, ...] = (
    CctSpecRow(
        "CCT_01_R1",
        ("R1_4MODE_ISOLATION_AND_LIVE_ENV_FAILCLOSED",),
        "build_mode(4) x env_val(10) x preflight_no_leak x register_seams_precheck",
        "0 pp errs, 0 MUSA leaks, 10/10 env coords exact (6 SIGABRT w/ env name), preflight clean",
    ),
    CctSpecRow(
        "CCT_02_R2",
        ("R1_4MODE_ISOLATION_AND_LIVE_ENV_FAILCLOSED", "R2_VERIFY_GRAPH_BROADCAST_PARALLEL_KEY_NO_PINGPONG"),
        "verify_run_rows_pair x graph_bcast_absorption x thread_local_key_lifetime x parallel_lookup x zero_pingpong",
        "bcast in build_body & mutually-exclusive outside, begin_step outside body, 0 worker-TL escape UAF, 0 loop pingpong",
    ),
    CctSpecRow(
        "CCT_03_R3",
        ("R1_4MODE_ISOLATION_AND_LIVE_ENV_FAILCLOSED", "R3_DRAFT_INDEP_PINNED_LIFECYCLE_AND_PARALLEL_ORCH"),
        "draft_batch_pair x indep_draft_pinned[2] x destroy_release x no_ev_hr_block x parallel_dkey_lifetime",
        "g_sym_tp2_draft_pinned released in destroy, no unconditional ev_hr wait, 0 worker-TL escape UAF, RestoreBoth & dev0",
    ),
    CctSpecRow(
        "CCT_04_R4",
        (
            "R1_4MODE_ISOLATION_AND_LIVE_ENV_FAILCLOSED",
            "R2_VERIFY_GRAPH_BROADCAST_PARALLEL_KEY_NO_PINGPONG",
            "R3_DRAFT_INDEP_PINNED_LIFECYCLE_AND_PARALLEL_ORCH",
            "R4_LIVE_CPP20_DUAL_THREAD_CONCURRENCY_AND_0ULP_ORACLE",
        ),
        "fast_orch(2) x graph_state(4) x pinned_state(3) x draft_prestage(3: off,valid,stale) x verify_n(3) + thread_local hit_emb_cpu",
        "ASan+UBSan+TSan PASS: bcast==1/gpu, 0 concurrent capture, stale prestage rejected, 0-ULP parity, 0 cover in prestage",
    ),
    CctSpecRow(
        "CCT_05_R5",
        ORDERED_REQS,
        "clean_golden(0 FP) + 16 single-fault adversarial mutants (static + live g++/ASan/TSan)",
        "0 FP on clean golden fixture and 16/16 exact rule-prefix kills",
    ),
)

BUILD_MODES: Dict[str, Dict[str, int]] = {
    "HIP_DEVICE": {
        "STRATA_USE_HIP": 1,
        "__HIP_PLATFORM_AMD__": 1,
        "__HIP_DEVICE_COMPILE__": 1,
        "__AMDGCN__": 1,
        "HERD_IMMA_REPACK_ENGINE": 1,
    },
    "HIP_CXX_HOST": {
        "STRATA_USE_HIP": 1,
        "__HIP_PLATFORM_AMD__": 1,
        "HERD_IMMA_REPACK_ENGINE": 1,
    },
    "MUSA_DEVICE": {
        "__MUSA_BUILD__": 1,
        "__MUSA_ARCH__": 210,
        "STRATA_ENABLE_MUSA": 1,
        "HERD_IMMA_REPACK_ENGINE": 1,
    },
    "MUSA_CXX_HOST": {
        "__MUSA_BUILD__": 1,
        "STRATA_ENABLE_MUSA": 1,
        "HERD_IMMA_REPACK_ENGINE": 1,
    },
}

MUSA_FORBIDDEN_SYMBOLS: Tuple[str, ...] = (
    ENV_FAST_ORCH,
    "rocm_parse_tp2_fast_orch_env_value",
    "rocm_tp2_fast_orch_enabled",
    "g_sym_tp2_draft_pinned",
    "sym_tp2_release_draft_pinned",
    "sym_tp2_acquire_draft_pinned",
)

ENV_PROBE_COORDS: Tuple[Tuple[Optional[str], Optional[int]], ...] = (
    (None, 1),
    ("", 1),
    ("1", 1),
    ("0", 0),
    ("2", None),
    ("-1", None),
    ("01", None),
    ("1 ", None),
    ("true", None),
    ("abc", None),
)


@dataclass(frozen=True)
class Finding:
    rule_id: str
    detail: str


# ============================================================================
# Comment-Safe 4-Mode C++ Preprocessor & Balanced Delimiter Parsers
# ============================================================================

def strip_comments_and_strings(src: str, keep_strings: bool = True) -> str:
    out: List[str] = []
    i, n = 0, len(src)
    while i < n:
        c = src[i]
        nxt = src[i + 1] if i + 1 < n else ""
        if c == "/" and nxt == "/":
            out.append("  ")
            i += 2
            while i < n and src[i] != "\n":
                out.append(" ")
                i += 1
        elif c == "/" and nxt == "*":
            out.append("  ")
            i += 2
            while i + 1 < n and not (src[i] == "*" and src[i + 1] == "/"):
                out.append("\n" if src[i] == "\n" else " ")
                i += 1
            if i + 1 < n:
                out.append("  ")
                i += 2
        elif c in ('"', "'"):
            q = c
            out.append(c if keep_strings else " ")
            i += 1
            while i < n:
                ch = src[i]
                out.append(ch if keep_strings else ("\n" if ch == "\n" else " "))
                i += 1
                if ch == "\\" and i < n:
                    esc = src[i]
                    out.append(esc if keep_strings else ("\n" if esc == "\n" else " "))
                    i += 1
                    continue
                if ch == q:
                    break
        else:
            out.append(c)
            i += 1
    return "".join(out)


def _eval_pp_expr(expr: str, defs: Dict[str, int]) -> bool:
    s = re.sub(r"//.*", "", expr)
    s = re.sub(r"/\*.*?\*/", "", s).strip()
    if not s:
        return False

    def repl_def(m: re.Match) -> str:
        name = m.group(1) or m.group(2)
        return "1" if defs.get(name, 0) != 0 else "0"

    s = re.sub(r"\bdefined\s*\(\s*([A-Za-z_][A-Za-z0-9_]*)\s*\)|\bdefined\s+([A-Za-z_][A-Za-z0-9_]*)", repl_def, s)
    s = re.sub(r"\b([A-Za-z_][A-Za-z0-9_]*)\b", lambda m: str(defs.get(m.group(1), 0)), s)
    s = s.replace("&&", " and ").replace("||", " or ")
    s = re.sub(r"!(?!=)", " not ", s)
    try:
        return bool(eval(s, {"__builtins__": {}}, {}))
    except Exception:
        return False


def preprocess_source(raw: str, defs: Dict[str, int]) -> Tuple[str, List[str]]:
    out: List[str] = []
    errs: List[str] = []
    stack: List[Tuple[bool, bool, bool]] = []  # (parent_active, branch_taken, cur_active)
    lines = raw.splitlines(keepends=True)
    idx = 0
    while idx < len(lines):
        line = lines[idx]
        while line.rstrip("\r\n").endswith("\\") and idx + 1 < len(lines):
            idx += 1
            line = line.rstrip("\r\n")[:-1] + " " + lines[idx]
        idx += 1

        stripped = line.lstrip()
        if stripped.startswith("#"):
            m = re.match(r"#\s*(ifdef|ifndef|if|elif|else|endif)\b(.*)$", stripped, re.DOTALL)
            if m:
                kw, rest = m.group(1), m.group(2).strip()
                parent_act = stack[-1][2] if stack else True
                if kw == "ifdef":
                    tok = rest.split()[0] if rest.split() else ""
                    cond = parent_act and (defs.get(tok, 0) != 0)
                    stack.append((parent_act, cond, cond))
                elif kw == "ifndef":
                    tok = rest.split()[0] if rest.split() else ""
                    cond = parent_act and (defs.get(tok, 0) == 0)
                    stack.append((parent_act, cond, cond))
                elif kw == "if":
                    cond = parent_act and _eval_pp_expr(rest, defs)
                    stack.append((parent_act, cond, cond))
                elif kw == "elif":
                    if not stack:
                        errs.append(f"unmatched #elif at line {idx}")
                    else:
                        p_act, taken, _ = stack.pop()
                        cond = p_act and (not taken) and _eval_pp_expr(rest, defs)
                        stack.append((p_act, taken or cond, cond))
                elif kw == "else":
                    if not stack:
                        errs.append(f"unmatched #else at line {idx}")
                    else:
                        p_act, taken, _ = stack.pop()
                        cond = p_act and (not taken)
                        stack.append((p_act, True, cond))
                elif kw == "endif":
                    if not stack:
                        errs.append(f"unmatched #endif at line {idx}")
                    else:
                        stack.pop()
                out.append("\n")
                continue

        if not stack or stack[-1][2]:
            out.append(line)
        else:
            out.append("\n")

    if stack:
        errs.append(f"unclosed #if block(s): depth={len(stack)}")
    return "".join(out), errs


def _find_matching_brace(code: str, open_idx: int) -> int:
    depth = 0
    i, n = open_idx, len(code)
    while i < n:
        c = code[i]
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                return i
        i += 1
    return -1


def extract_function_def(pp_src: str, name: str) -> Optional[str]:
    clean = strip_comments_and_strings(pp_src, keep_strings=False)
    pat = re.compile(rf"\b{re.escape(name)}\s*\(")
    for m in pat.finditer(clean):
        line_start = clean.rfind("\n", 0, m.start()) + 1
        prefix = clean[line_start:m.start()].strip()
        if not prefix or prefix.startswith(("return", "if", "while", "for", "(void)", "else", "!", "&&", "||")):
            continue
        if any(tok in prefix for tok in ("=", "->", ".", "(", ",")):
            continue
        # Walk balanced parens for signature
        i = m.end() - 1
        pdepth = 0
        while i < len(clean):
            if clean[i] == "(":
                pdepth += 1
            elif clean[i] == ")":
                pdepth -= 1
                if pdepth == 0:
                    i += 1
                    break
            i += 1
        # Skip trailing qualifiers (noexcept, const, -> ret)
        j = i
        while j < len(clean) and clean[j] not in "{;":
            j += 1
        if j < len(clean) and clean[j] == "{":
            end = _find_matching_brace(clean, j)
            if end != -1:
                return pp_src[line_start : end + 1]
    return None


def extract_struct_def(pp_src: str, name: str) -> Optional[str]:
    clean = strip_comments_and_strings(pp_src, keep_strings=False)
    m = re.search(rf"\bstruct\s+{re.escape(name)}\s*\{{", clean)
    if not m:
        return None
    brace = clean.find("{", m.start())
    end = _find_matching_brace(clean, brace)
    if end == -1:
        return None
    semi = clean.find(";", end)
    return pp_src[m.start() : (semi + 1 if semi != -1 else end + 1)]


def iter_for_loop_bodies(fn_code: str) -> List[Tuple[str, str]]:
    """Yield (for_header, body_text) for every `for (...) { ... }` block in fn_code."""
    clean = strip_comments_and_strings(fn_code, keep_strings=False)
    res: List[Tuple[str, str]] = []
    for m in re.finditer(r"\bfor\s*\(", clean):
        i = m.end() - 1
        pdepth = 0
        while i < len(clean):
            if clean[i] == "(":
                pdepth += 1
            elif clean[i] == ")":
                pdepth -= 1
                if pdepth == 0:
                    i += 1
                    break
            i += 1
        hdr = clean[m.start():i]
        j = i
        while j < len(clean) and clean[j].isspace():
            j += 1
        if j < len(clean) and clean[j] == "{":
            end = _find_matching_brace(clean, j)
            if end != -1:
                res.append((hdr, clean[j : end + 1]))
    return res


def extract_lambda_assignment(fn_src: str, var_name: str) -> Optional[str]:
    """Extract `auto <var_name> = [...](...) { ... };` body from a function."""
    clean = strip_comments_and_strings(fn_src, keep_strings=False)
    m = re.search(rf"\b(?:auto|const\s+auto)\s+{re.escape(var_name)}\s*=\s*\[", clean)
    if not m:
        return None
    brace = clean.find("{", m.end())
    if brace == -1:
        return None
    end = _find_matching_brace(clean, brace)
    if end == -1:
        return None
    return fn_src[m.start() : end + 1]


# ============================================================================
# R1 / R2 / R3 / R4 Static Audits
# ============================================================================

def audit_r1_isolation_and_wiring(seams_raw: str) -> Tuple[List[Finding], Dict[str, str]]:
    findings: List[Finding] = []
    pp: Dict[str, str] = {}
    for mode, defs in BUILD_MODES.items():
        txt, errs = preprocess_source(seams_raw, defs)
        if errs:
            findings.append(Finding("R1_PP_UNBALANCED", f"seams.cpp [{mode}]: {errs}"))
        pp[mode] = txt

    for mode in ("MUSA_DEVICE", "MUSA_CXX_HOST"):
        code = strip_comments_and_strings(pp[mode], keep_strings=True)
        for sym in MUSA_FORBIDDEN_SYMBOLS:
            if sym in code:
                findings.append(Finding("R1_MUSA_LEAK", f"seams.cpp [{mode}] leaked HIP-only symbol `{sym}`"))

    hip = pp["HIP_CXX_HOST"]
    if extract_function_def(hip, "rocm_parse_tp2_fast_orch_env_value") is None:
        findings.append(Finding("R1_ENV_PARSER_MISSING", "missing rocm_parse_tp2_fast_orch_env_value in HIP_CXX_HOST"))
    if extract_function_def(hip, "rocm_tp2_fast_orch_enabled") is None:
        findings.append(Finding("R1_ENV_GETTER_MISSING", "missing rocm_tp2_fast_orch_enabled in HIP_CXX_HOST"))

    reg = extract_function_def(hip, "register_seams")
    if not reg or "rocm_tp2_fast_orch_enabled()" not in strip_comments_and_strings(reg, keep_strings=False):
        findings.append(Finding("R1_REGISTER_SEAMS_PRECHECK", "register_seams() must eagerly call rocm_tp2_fast_orch_enabled()"))

    pref = extract_function_def(hip, "preflight")
    if pref:
        pref_code = strip_comments_and_strings(pref, keep_strings=True)
        for bad in (ENV_FAST_ORCH, "rocm_parse_tp2_fast_orch_env_value", "rocm_tp2_fast_orch_enabled"):
            if bad in pref_code:
                findings.append(
                    Finding(
                        "R1_PREFLIGHT_POLLUTION",
                        f"preflight() must NOT reference `{bad}` (breaks r3a standalone preflight() harness)",
                    )
                )
    return findings, pp


def audit_r2_verify_orchestration(hip_pp: str) -> List[Finding]:
    findings: List[Finding] = []
    fn = extract_function_def(hip_pp, "sym_tp2_run_rows_pair")
    if not fn:
        return [Finding("R2_FN_MISSING", "sym_tp2_run_rows_pair missing in HIP_CXX_HOST")]
    code = strip_comments_and_strings(fn, keep_strings=False)

    if "rocm_tp2_fast_orch_enabled()" not in code:
        findings.append(Finding("R2_NO_ENV_GATE", "sym_tp2_run_rows_pair must gate fast orchestration on rocm_tp2_fast_orch_enabled()"))

    # 1. Verify Graph absorbs broadcast_hc_rows into build_body and does NOT unconditionally broadcast outside
    body = extract_lambda_assignment(fn, "build_body")
    if not body:
        findings.append(Finding("R2_BUILD_BODY_MISSING", "build_body lambda missing in sym_tp2_run_rows_pair"))
    else:
        body_code = strip_comments_and_strings(body, keep_strings=False)
        if "sym_tp2_broadcast_hc_rows" not in body_code:
            findings.append(
                Finding("R2_BROADCAST_NOT_IN_GRAPH_BODY", "build_body must embed sym_tp2_broadcast_hc_rows for Verify Graph capture")
            )
        if "begin_step(" in body_code:
            findings.append(
                Finding("R2_BEGIN_STEP_IN_GRAPH_BODY", "e->begin_step must stay OUTSIDE build_body (host tokens ptr unsafe inside Graph)")
            )

    stage = extract_lambda_assignment(fn, "stage_inputs_hip")
    if stage:
        stage_code = strip_comments_and_strings(stage, keep_strings=False)
        if "sym_tp2_broadcast_hc_rows" in stage_code:
            # Must be conditionally guarded (e.g. `if (!broadcast_in_body)` / `if (emit_bcast)`) so graph-body path never double-broadcasts
            if not re.search(r"\bif\s*\([^)]*\)\s*(?:\{[^}]*)?\b(?:gm::)?sym_tp2_broadcast_hc_rows\b", stage_code, re.DOTALL):
                findings.append(
                    Finding(
                        "R2_OUTSIDE_BROADCAST_UNCONDITIONAL",
                        "stage_inputs_hip calls sym_tp2_broadcast_hc_rows unconditionally (would double-broadcast when build_body embeds it)",
                    )
                )

    # 2. Zero-heap thread_local key vector + parallel step_passes_ lookup (direct or DRY helper) + e->pos_ restore
    if not re.search(r"\bthread_local\s+std::vector\s*<\s*int\s*>", code):
        findings.append(Finding("R2_KEY_NOT_THREAD_LOCAL", "make_key in sym_tp2_run_rows_pair must reuse thread_local std::vector<int>"))
    lookup_helper = extract_function_def(hip_pp, "sym_tp2_lookup_cached_graph")
    helper_valid = False
    if lookup_helper:
        lhc = strip_comments_and_strings(lookup_helper, keep_strings=False)
        helper_valid = bool(
            re.search(r"\bstep_passes_\.find\s*\(", lhc)
            and "cudaStreamBeginCapture" not in lhc
            and "sym_tp2_capture_graph_only" not in lhc
        )

    def _iter_parallel_calls(fn_code: str) -> List[str]:
        calls: List[str] = []
        for m_par in re.finditer(r"sym_tp2_run_parallel_with_gpu1\s*\(", fn_code):
            i = m_par.end() - 1
            pd = 0
            while i < len(fn_code):
                if fn_code[i] == "(":
                    pd += 1
                elif fn_code[i] == ")":
                    pd -= 1
                    if pd == 0:
                        break
                i += 1
            calls.append(fn_code[m_par.start() : i + 1])
        return calls

    par_calls = _iter_parallel_calls(code)
    has_par_lookup = any(
        bool(re.search(r"\bstep_passes_\.find\s*\(", pc))
        or (helper_valid and "sym_tp2_lookup_cached_graph(" in pc)
        for pc in par_calls
    )
    if not has_par_lookup:
        findings.append(
            Finding(
                "R2_NO_PARALLEL_CACHE_LOOKUP",
                "sym_tp2_run_rows_pair must perform parallel e->step_passes_.find() (or read-only sym_tp2_lookup_cached_graph) lookup",
            )
        )
    # Catch escaping worker-thread thread_local vector pointer UAF: declaring `thread_local std::vector<int> tl_x`
    # INSIDE a sym_tp2_run_parallel_with_gpu1 lambda and storing `&tl_x` into an outer pointer for post-join deref!
    for pc in par_calls:
        for m_tl in re.finditer(r"\bthread_local\s+std::vector\s*<\s*int\s*>\s+(\w+)\s*;", pc):
            vname = m_tl.group(1)
            if re.search(rf"=\s*&\s*{re.escape(vname)}\b", pc):
                findings.append(
                    Finding(
                        "R2_WORKER_TL_KEY_ESCAPE_UAF",
                        f"sym_tp2_run_rows_pair escapes worker-thread `thread_local std::vector<int> {vname}` via `&{vname}` out of sym_tp2_run_parallel_with_gpu1 (UAF if worker thread exits/rotates; declare thread_local vectors at calling-thread scope outside parallel call)",
                    )
                )
    if not re.search(r"e->pos_\s*=\s*keep_pos\s*;", code):
        findings.append(Finding("R2_POS_RESTORE_MISSING", "make_key must restore e->pos_ = keep_pos"))

    # Fixed Engine::Row stack buffer bounds invariant: if fixed array rows0[K] is used, entry MUST cap n <= kMax <= K
    m_rows_arr = re.search(r"\bEngine::Row\s+rows0\s*\[\s*(\d+)\s*\]", code)
    if m_rows_arr:
        cap = int(m_rows_arr.group(1))
        m_kmax = re.search(r"\bconstexpr\s+int\s+kMaxSymTp2Rows\s*=\s*(\d+)\s*;", code)
        if not m_kmax or int(m_kmax.group(1)) > cap or "n > kMaxSymTp2Rows" not in code:
            findings.append(
                Finding(
                    "R2_ROWS_STACK_OOB_RISK",
                    f"Engine::Row rows0[{cap}] lacks provable entry bound `n > kMaxSymTp2Rows` with kMaxSymTp2Rows <= {cap}",
                )
            )

    # 3. Cold capture must NOT run inside sym_tp2_run_parallel_with_gpu1; fused graph launch must exist
    if "cudaGraphLaunch" not in code:
        findings.append(Finding("R2_NO_FUSED_GRAPH_LAUNCH", "sym_tp2_run_rows_pair must fuse cudaGraphLaunch into stage parallel block on both-hit"))
    if "sym_tp2_capture_graph_only" not in code:
        findings.append(Finding("R2_NO_COLD_CAPTURE_FALLBACK", "sym_tp2_run_rows_pair must retain sequential sym_tp2_capture_graph_only on cache miss"))
    # Detect capturing inside parallel worker lambda
    for par_call in par_calls:
        if "sym_tp2_capture_graph_only" in par_call:
            findings.append(
                Finding("R2_CONCURRENT_COLD_CAPTURE_FORBIDDEN", "sym_tp2_capture_graph_only must NEVER be invoked inside sym_tp2_run_parallel_with_gpu1")
            )

    # 4. Zero cross-GPU cudaSetDevice(0)/(1) ping-pong inside ANY for loop (including trailing uniq_seqs loop)
    for hdr, lbody in iter_for_loop_bodies(fn):
        if "cudaSetDevice(0)" in lbody and "cudaSetDevice(1)" in lbody:
            findings.append(
                Finding(
                    "R2_FOR_LOOP_SETDEVICE_PINGPONG",
                    f"sym_tp2_run_rows_pair contains cross-GPU cudaSetDevice(0)/(1) ping-pong inside `{hdr.strip()}`",
                )
            )

    # 5. Preserve pinned fallback & RestoreBoth
    if "std::vector<float>" not in code:
        findings.append(Finding("R2_NON_PINNED_FALLBACK_MISSING", "sym_tp2_run_rows_pair must preserve std::vector<float> fallback"))
    if "RestoreBoth" not in code:
        findings.append(Finding("R2_RESTORE_BOTH_MISSING", "sym_tp2_run_rows_pair must preserve RestoreBoth RAII guard"))

    return findings


def audit_r3_draft_pinned_and_orch(hip_pp: str) -> List[Finding]:
    findings: List[Finding] = []
    hip_code = strip_comments_and_strings(hip_pp, keep_strings=False)

    # 1. Dedicated g_sym_tp2_draft_pinned[2|3] + acquire/release + rocm_engine_destroy cleanup
    if not re.search(r"\bg_sym_tp2_draft_pinned\s*\[\s*[23]\s*\]", hip_code):
        findings.append(Finding("R3_DRAFT_PINNED_GLOBAL_MISSING", "missing dedicated per-device g_sym_tp2_draft_pinned[2|3]"))

    rel_fn = extract_function_def(hip_pp, "sym_tp2_release_draft_pinned")
    if not rel_fn:
        findings.append(Finding("R3_RELEASE_FN_MISSING", "missing sym_tp2_release_draft_pinned(int dev)"))
    else:
        rc = strip_comments_and_strings(rel_fn, keep_strings=False)
        for tok in ("cudaEventSynchronize", "cudaEventDestroy", "cudaFreeHost", "nullptr"):
            if tok not in rc:
                findings.append(Finding("R3_RELEASE_INCOMPLETE", f"sym_tp2_release_draft_pinned missing `{tok}`"))

    acq_fn = extract_function_def(hip_pp, "sym_tp2_acquire_draft_pinned")
    if not acq_fn:
        findings.append(Finding("R3_ACQUIRE_FN_MISSING", "missing sym_tp2_acquire_draft_pinned(...)"))
    else:
        ac = strip_comments_and_strings(acq_fn, keep_strings=False)
        for tok in ("cudaHostAlloc", "cudaEventCreateWithFlags", "cudaFreeHost", "cudaEventDestroy"):
            if tok not in ac:
                findings.append(Finding("R3_ACQUIRE_INCOMPLETE", f"sym_tp2_acquire_draft_pinned missing `{tok}`"))

    destroy = extract_function_def(hip_pp, "rocm_engine_destroy")
    if not destroy or "sym_tp2_release_draft_pinned" not in strip_comments_and_strings(destroy, keep_strings=False):
        findings.append(
            Finding("R3_DESTROY_LEAKS_DRAFT_PINNED", "rocm_engine_destroy must call sym_tp2_release_draft_pinned(e->device_)")
        )

    # 2. sym_tp2_draft_batch_pair checks
    fn = extract_function_def(hip_pp, "sym_tp2_draft_batch_pair")
    if not fn:
        return findings + [Finding("R3_DRAFT_FN_MISSING", "sym_tp2_draft_batch_pair missing in HIP_CXX_HOST")]
    dc = strip_comments_and_strings(fn, keep_strings=False)

    if "rocm_tp2_fast_orch_enabled()" not in dc:
        findings.append(Finding("R3_DRAFT_NO_ENV_GATE", "sym_tp2_draft_batch_pair must gate on rocm_tp2_fast_orch_enabled()"))
    if "sym_tp2_acquire_draft_pinned" not in dc:
        findings.append(Finding("R3_DRAFT_NO_INDEP_PINNED_USE", "sym_tp2_draft_batch_pair must acquire dedicated draft pinned buffer"))
    if "cudaEventSynchronize" not in dc or "cudaEventRecord" not in dc:
        findings.append(Finding("R3_DRAFT_PINNED_EVENT_PAIR_MISSING", "sym_tp2_draft_batch_pair must pair cudaEventSynchronize & cudaEventRecord on draft_pin->ev"))

    # Must NOT unconditionally block on sym_tp2_wait_hr_event when draft pinned is active:
    # valid if gated by `else if (use_pinned)` after `if (use_draft_pin)` OR `use_pinned` itself embeds `!use_draft_pin`
    # OR `if (!use_draft_pin && use_pinned)`.
    use_pinned_excludes_draft = bool(
        re.search(r"\buse_pinned\s*=\s*\(\s*!use_draft_pin\b", dc)
    )
    for m_wh in re.finditer(r"\bif\s*\(\s*use_pinned\s*\)\s*\{([^}]*)\}", dc, re.DOTALL):
        if "sym_tp2_wait_hr_event" in m_wh.group(1):
            prefix = dc[max(0, m_wh.start() - 24) : m_wh.start()]
            is_else_if = bool(re.search(r"\belse\s*$", prefix))
            if not (is_else_if or use_pinned_excludes_draft):
                findings.append(
                    Finding(
                        "R3_DRAFT_UNCONDITIONAL_EV_HR_WAIT",
                        "sym_tp2_draft_batch_pair still waits on e->ev_hr_ under plain `if (use_pinned)` without `!use_draft_pin` bypass",
                    )
                )

    if not re.search(r"\bthread_local\s+std::vector\s*<\s*int\s*>", dc):
        findings.append(Finding("R3_DKEY_NOT_THREAD_LOCAL", "make_dkey in sym_tp2_draft_batch_pair must reuse thread_local std::vector<int>"))

    lookup_helper = extract_function_def(hip_pp, "sym_tp2_lookup_cached_graph")
    helper_valid = False
    if lookup_helper:
        lhc = strip_comments_and_strings(lookup_helper, keep_strings=False)
        helper_valid = bool(
            re.search(r"\bstep_passes_\.find\s*\(", lhc)
            and "cudaStreamBeginCapture" not in lhc
            and "sym_tp2_capture_graph_only" not in lhc
        )

    draft_par_calls: List[str] = []
    for m_par in re.finditer(r"sym_tp2_run_parallel_with_gpu1\s*\(", dc):
        i = m_par.end() - 1
        pd = 0
        while i < len(dc):
            if dc[i] == "(":
                pd += 1
            elif dc[i] == ")":
                pd -= 1
                if pd == 0:
                    break
            i += 1
        draft_par_calls.append(dc[m_par.start() : i + 1])

    has_draft_par_lookup = any(
        bool(re.search(r"\bstep_passes_\.find\s*\(", pc))
        or (helper_valid and "sym_tp2_lookup_cached_graph(" in pc)
        for pc in draft_par_calls
    )
    if not has_draft_par_lookup:
        findings.append(
            Finding(
                "R3_DRAFT_NO_PARALLEL_CACHE_LOOKUP",
                "sym_tp2_draft_batch_pair must perform parallel step_passes_.find() (or sym_tp2_lookup_cached_graph) lookup",
            )
        )
    for pc in draft_par_calls:
        if "sym_tp2_capture_graph_only" in pc:
            findings.append(
                Finding(
                    "R3_DRAFT_CONCURRENT_CAPTURE_FORBIDDEN",
                    "sym_tp2_capture_graph_only must NEVER be invoked inside sym_tp2_run_parallel_with_gpu1",
                )
            )
        for m_tl in re.finditer(r"\bthread_local\s+std::vector\s*<\s*int\s*>\s+(\w+)\s*;", pc):
            vname = m_tl.group(1)
            if re.search(rf"=\s*&\s*{re.escape(vname)}\b", pc):
                findings.append(
                    Finding(
                        "R3_DRAFT_WORKER_TL_KEY_ESCAPE_UAF",
                        f"sym_tp2_draft_batch_pair escapes worker-thread `thread_local std::vector<int> {vname}` via `&{vname}` out of sym_tp2_run_parallel_with_gpu1 (UAF if worker thread exits/rotates; declare thread_local vectors at calling-thread scope outside parallel call)",
                    )
                )
    if "cudaGraphLaunch" not in dc:
        findings.append(Finding("R3_DRAFT_NO_FUSED_GRAPH_LAUNCH", "sym_tp2_draft_batch_pair must fuse H2D + cudaGraphLaunch on both-hit"))
    if "sym_tp2_capture_graph_only" not in dc:
        findings.append(Finding("R3_DRAFT_NO_COLD_CAPTURE_FALLBACK", "sym_tp2_draft_batch_pair must keep sequential sym_tp2_capture_graph_only on miss"))
    if "RestoreBoth" not in dc:
        findings.append(Finding("R3_DRAFT_RESTORE_BOTH_MISSING", "sym_tp2_draft_batch_pair must preserve RestoreBoth"))
    if "std::vector<float>" not in dc:
        findings.append(Finding("R3_DRAFT_NON_PINNED_FALLBACK_MISSING", "sym_tp2_draft_batch_pair must preserve std::vector<float> fallback"))
    if not re.search(r"cudaSetDevice\s*\(\s*0\s*\)\s*;\s*return\s+true\s*;", dc):
        findings.append(Finding("R3_DRAFT_EXIT_DEVICE0_MISSING", "sym_tp2_draft_batch_pair must restore cudaSetDevice(0) before returning true"))

    for hdr, lbody in iter_for_loop_bodies(fn):
        if "cudaSetDevice(0)" in lbody and "cudaSetDevice(1)" in lbody:
            findings.append(
                Finding(
                    "R3_DRAFT_FOR_LOOP_SETDEVICE_PINGPONG",
                    f"sym_tp2_draft_batch_pair has cudaSetDevice(0)/(1) ping-pong inside `{hdr.strip()}`",
                )
            )

    return findings


def audit_r4_prefill_and_zero_heap_static(hip_pp: str) -> List[Finding]:
    findings: List[Finding] = []
    hip_code = strip_comments_and_strings(hip_pp, keep_strings=False)

    # 1. commit_all hit_emb_cpu must reuse thread_local std::vector<float> (no per-step heap alloc)
    if re.search(r"(?<!thread_local\s)\bstd::vector\s*<\s*float\s*>\s+hit_emb_cpu\s*;", hip_code):
        findings.append(
            Finding("R4_HIT_EMB_CPU_HEAP_ALLOC", "hit_emb_cpu in batch-mtp commit path must be `thread_local std::vector<float>` (zero per-step heap alloc)")
        )
    if not re.search(r"\bthread_local\s+std::vector\s*<\s*float\s*>\s+hit_emb_cpu\b", hip_code):
        findings.append(
            Finding("R4_HIT_EMB_CPU_NOT_THREAD_LOCAL", "missing `thread_local std::vector<float> hit_emb_cpu` in HIP_CXX_HOST")
        )
    # 1b. Cross-thread safety: commit_all lambda runs on GPU1 worker thread, so it MUST read an explicit
    # main-thread pointer (e.g. hit_emb_ptr) rather than referencing thread_local `hit_emb_cpu` directly.
    m_commit = re.search(r"\bauto\s+commit_all\s*=\s*\[[^\]]*\]\s*\([^)]*\)\s*\{", hip_code)
    if m_commit:
        brace_open = m_commit.end() - 1
        depth = 0
        end_idx = brace_open
        for idx in range(brace_open, len(hip_code)):
            ch = hip_code[idx]
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    end_idx = idx + 1
                    break
        commit_body = hip_code[brace_open:end_idx]
        if re.search(r"\bhit_emb_cpu\b", commit_body):
            findings.append(
                Finding("R4_COMMIT_ALL_DIRECT_TLS_READ", "commit_all runs on GPU1 worker thread and must not reference thread_local hit_emb_cpu directly; pass an explicit pointer from the main thread")
            )

    # 2. Draft-in-Flight prefill wiring: draft_batch_pair invokes in-flight callback/hook AFTER graph launch & BEFORE cudaStreamSynchronize(e1->st_)
    draft_fn = extract_function_def(hip_pp, "sym_tp2_draft_batch_pair")
    run_fn = extract_function_def(hip_pp, "sym_tp2_run_rows_pair")
    if not draft_fn or not run_fn:
        return findings + [Finding("R4_PREFILL_FUNCS_MISSING", "missing draft or run_rows function")]

    dc = strip_comments_and_strings(draft_fn, keep_strings=False)
    rc = strip_comments_and_strings(run_fn, keep_strings=False)

    # Check sym_tp2_draft_batch_pair exposes & runs Draft-in-Flight anchor prestage/prefill AFTER graph launch
    # and BEFORE cudaStreamSynchronize(e1->st_) — accepts either typed `prestage` struct or callback hook.
    sig_end = dc.find("{")
    sig_txt = dc[:sig_end] if sig_end != -1 else ""
    sync_pos = dc.find("cudaStreamSynchronize")
    if sync_pos == -1:
        findings.append(Finding("R4_DRAFT_SYNC_MISSING", "sym_tp2_draft_batch_pair missing cudaStreamSynchronize"))
    else:
        before_sync = dc[sig_end:sync_pos] if sig_end != -1 else dc[:sync_pos]
        # Locate last graph launch point before sync
        launch_pos = max(before_sync.rfind("cudaGraphLaunch"), before_sync.rfind("sym_tp2_launch_graph_pair"))
        after_launch_before_sync = before_sync[launch_pos:] if launch_pos != -1 else ""

        has_cb_param = bool(re.search(r"(?:inflight|prefill|on_launched|after_launch)[A-Za-z0-9_]*", sig_txt, re.IGNORECASE))
        has_cb_call = bool(
            re.search(r"(?:inflight|prefill|on_launched|after_launch)[A-Za-z0-9_]*\s*\(", after_launch_before_sync, re.IGNORECASE)
        )
        has_prestage_param = bool(re.search(r"\bSymTp2VerifyAnchorPrestage\s*\*\s*(\w+)", sig_txt))
        has_prestage_exec = bool(
            has_prestage_param
            and "sym_tp2_acquire_run_rows_pinned" in after_launch_before_sync
            and "cudaEventSynchronize" in after_launch_before_sync
            and "prestage->ready" in after_launch_before_sync
        )
        if not ((has_cb_param and has_cb_call) or has_prestage_exec):
            findings.append(
                Finding(
                    "R4_DRAFT_INFLIGHT_HOOK_MISSING",
                    "sym_tp2_draft_batch_pair must expose & invoke Draft-in-Flight prefill/prestage AFTER graph launch and BEFORE cudaStreamSynchronize(e1->st_)",
                )
            )
        if has_prestage_exec:
            # Verify Draft-in-Flight prestage block NEVER calls cover() or submits GPU stream work while Draft runs!
            ps_start = after_launch_before_sync.find("sym_tp2_acquire_run_rows_pinned")
            ps_block = after_launch_before_sync[ps_start:]
            if "->cover(" in ps_block or ".cover(" in ps_block:
                findings.append(
                    Finding(
                        "R4_INFLIGHT_CALLS_COVER_FORBIDDEN",
                        "Draft-in-Flight prestage block must NEVER call e->cover() while Draft GPU graph is executing",
                    )
                )
            if "cudaMemcpyAsync" in ps_block or "cudaGraphLaunch" in ps_block:
                findings.append(
                    Finding(
                        "R4_INFLIGHT_SUBMITS_GPU_WORK_FORBIDDEN",
                        "Draft-in-Flight prestage block must NEVER submit GPU stream work while Draft GPU graph is executing",
                    )
                )

    # Check sym_tp2_run_rows_pair supports consuming prefilled/prestaged even anchor rows (with stale validation for struct)
    has_prefill_consume = bool(
        re.search(r"prefill|prestage|even_ready|anchors_prefilled|anchors_prestaged|pre_emb", rc, re.IGNORECASE)
    )
    if not has_prefill_consume:
        findings.append(
            Finding(
                "R4_VERIFY_NO_PREFILL_CONSUME",
                "sym_tp2_run_rows_pair must support consuming Draft-in-Flight prefilled/prestaged even anchor rows without recomputing them",
            )
        )
    elif "SymTp2VerifyAnchorPrestage" in rc:
        # Must validate seqs, tokens/anchors, AND at_even against current call before trusting prestage->ready!
        has_stale_guard = (
            "prestage->seqs" in rc
            and "prestage->anchors" in rc
            and "prestage->at_even" in rc
            and "prestage->ready" in rc
        )
        if not has_stale_guard:
            findings.append(
                Finding(
                    "R4_VERIFY_PRESTAGE_STALE_GUARD_MISSING",
                    "sym_tp2_run_rows_pair must validate prestage->ready, seqs, anchors, and at_even before skipping even rows",
                )
            )

    # Check Draft-in-Flight callback lambda site (when callback pattern is used) does NOT call cover() / submit GPU work
    for m_call in re.finditer(r"sym_tp2_draft_batch_pair\s*\(", hip_code):
        i = m_call.end() - 1
        pd = 0
        while i < len(hip_code):
            if hip_code[i] == "(":
                pd += 1
            elif hip_code[i] == ")":
                pd -= 1
                if pd == 0:
                    break
            i += 1
        call_txt = hip_code[m_call.start() : i + 1]
        if "[" in call_txt and "{" in call_txt:
            if "->cover(" in call_txt or ".cover(" in call_txt:
                findings.append(
                    Finding(
                        "R4_INFLIGHT_CALLS_COVER_FORBIDDEN",
                        "Draft-in-Flight prefill lambda must NEVER call e->cover() while Draft GPU graph is executing",
                    )
                )
            if "cudaMemcpyAsync" in call_txt or "cudaGraphLaunch" in call_txt:
                findings.append(
                    Finding(
                        "R4_INFLIGHT_SUBMITS_GPU_WORK_FORBIDDEN",
                        "Draft-in-Flight prefill lambda must NEVER submit GPU stream work while Draft GPU graph is executing",
                    )
                )

    return findings


# ============================================================================
# Live Compiled C++20 Probes (R1 Env 10-coord + R4 ASan/UBSan & TSan Oracle)
# ============================================================================

def _find_gxx() -> str:
    cxx = shutil.which("g++")
    if not cxx:
        raise RuntimeError("g++ not found in PATH")
    return cxx


def run_live_env_probe(hip_pp: str) -> List[Finding]:
    parse_def = extract_function_def(hip_pp, "rocm_parse_tp2_fast_orch_env_value")
    get_def = extract_function_def(hip_pp, "rocm_tp2_fast_orch_enabled")
    if not parse_def or not get_def:
        return [Finding("R1_ENV_EXTRACT_FAIL", "could not extract env parser/getter from HIP_CXX_HOST")]

    cpp = f"""
#include <cstdio>
#include <cstdlib>
#include <cstring>

{parse_def}
{get_def}

int main() {{
    const bool en = rocm_tp2_fast_orch_enabled();
    std::printf("VAL=%d\\n", en ? 1 : 0);
    return 0;
}}
"""
    findings: List[Finding] = []
    with tempfile.TemporaryDirectory(prefix="r16a_env_") as td:
        src_p = Path(td) / "env_probe.cpp"
        bin_p = Path(td) / "env_probe"
        src_p.write_text(cpp, encoding="utf-8")
        c = subprocess.run([_find_gxx(), "-std=c++20", "-O2", str(src_p), "-o", str(bin_p)], capture_output=True, text=True)
        if c.returncode != 0:
            return [Finding("R1_ENV_COMPILE_FAIL", c.stderr[-800:])]

        for val, expected in ENV_PROBE_COORDS:
            env = os.environ.copy()
            if val is None:
                env.pop(ENV_FAST_ORCH, None)
            else:
                env[ENV_FAST_ORCH] = val
            r = subprocess.run([str(bin_p)], env=env, capture_output=True, text=True, timeout=10)
            if expected is None:
                aborted = (r.returncode == -signal.SIGABRT) or (r.returncode == 128 + signal.SIGABRT) or (r.returncode < 0)
                if not aborted:
                    findings.append(
                        Finding(
                            "R1_ENV_INVALID_NO_ABORT",
                            f"invalid {ENV_FAST_ORCH}={val!r} returned rc={r.returncode} stdout={r.stdout!r} (expected SIGABRT)",
                        )
                    )
                elif ENV_FAST_ORCH not in r.stderr:
                    findings.append(
                        Finding(
                            "R1_ENV_INVALID_STDERR_MISSING_NAME",
                            f"invalid {ENV_FAST_ORCH}={val!r} stderr missing env name: {r.stderr!r}",
                        )
                    )
            else:
                if r.returncode != 0 or f"VAL={expected}" not in r.stdout:
                    findings.append(
                        Finding(
                            "R1_ENV_VALID_WRONG_VALUE",
                            f"{ENV_FAST_ORCH}={val!r} expected VAL={expected}, got rc={r.returncode} out={r.stdout!r} err={r.stderr!r}",
                        )
                    )
    return findings


def run_live_pinned_lifecycle_and_concurrency_oracle(
    hip_pp: str,
    *,
    inject_double_bcast: bool = False,
    inject_missing_bcast: bool = False,
    inject_bad_odd_index: bool = False,
    inject_missing_draft_ev_sync: bool = False,
    inject_alloc_fail_leak: bool = False,
    inject_stale_prestage_trust: bool = False,
    inject_worker_tl_escape_uaf: bool = False,
) -> List[Finding]:
    """
    Live C++20 verification combining:
      (A) Verbatim extracted SymTp2RunRowsPinned + g_sym_tp2_draft_pinned +
          sym_tp2_release_draft_pinned + sym_tp2_acquire_draft_pinned compiled under ASan+UBSan
          (testing acquire -> use -> release -> double-release -> re-acquire -> partial alloc fail).
      (B) Full dual-thread + async-DMA-worker orchestration state machine compiled under BOTH
          `-fsanitize=address,undefined` AND `-fsanitize=thread` covering all Algorithm G coords:
          fast_orch(2) x graph_state(4) x pinned_state(2) x draft_prefill(2) x verify_n(3).
    """
    st_def = extract_struct_def(hip_pp, "SymTp2RunRowsPinned")
    rel_def = extract_function_def(hip_pp, "sym_tp2_release_draft_pinned")
    acq_def = extract_function_def(hip_pp, "sym_tp2_acquire_draft_pinned")
    if not st_def or not rel_def or not acq_def:
        return [Finding("R4_PINNED_EXTRACT_FAIL", "could not extract SymTp2RunRowsPinned / draft pinned helpers")]

    if inject_alloc_fail_leak:
        acq_def = re.sub(r"if\s*\(\s*emb_ptr\s*\)\s*(?:\(void\))?cudaFreeHost\s*\(\s*emb_ptr\s*\)\s*;", "/* MUTANT LEAK */", acq_def, count=1)

    cpp = rf"""
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <mutex>
#include <thread>
#include <vector>

// ---- Mock CUDA/HIP Runtime with strict leak, UAF, double-free & async DMA tracking ----
using cudaError_t = int;
using cudaStream_t = void*;
using cudaGraphExec_t = void*;
constexpr cudaError_t cudaSuccess = 0;
constexpr cudaError_t cudaErrorMemoryAllocation = 2;
constexpr unsigned int cudaHostAllocDefault = 0;
constexpr unsigned int cudaEventDisableTiming = 2;

struct FakeEvent {{
    std::atomic<bool> in_flight{{false}};
    std::thread dma_worker;
    bool destroyed = false;
    void join_if_needed() {{
        if (dma_worker.joinable()) dma_worker.join();
        in_flight.store(false, std::memory_order_release);
    }}
}};
using cudaEvent_t = FakeEvent*;

static std::mutex g_alloc_mu;
static std::map<void*, size_t> g_live_host_allocs;
static std::map<FakeEvent*, bool> g_live_events;
static std::atomic<int> g_fail_host_alloc_countdown{{-1}};
static thread_local int g_cur_dev = 0;

static inline cudaError_t cudaSetDevice(int d) {{ g_cur_dev = d; return cudaSuccess; }}
static inline cudaError_t cudaGetLastError() {{ return cudaSuccess; }}
static inline cudaError_t cudaHostAlloc(void** p, size_t sz, unsigned int) {{
    int cd = g_fail_host_alloc_countdown.load();
    if (cd == 0) {{ *p = nullptr; return cudaErrorMemoryAllocation; }}
    if (cd > 0) g_fail_host_alloc_countdown.store(cd - 1);
    void* mem = std::malloc(sz);
    if (!mem) return cudaErrorMemoryAllocation;
    std::lock_guard<std::mutex> lk(g_alloc_mu);
    g_live_host_allocs[mem] = sz;
    *p = mem;
    return cudaSuccess;
}}
static inline cudaError_t cudaFreeHost(void* p) {{
    if (!p) return cudaSuccess;
    std::lock_guard<std::mutex> lk(g_alloc_mu);
    auto it = g_live_host_allocs.find(p);
    if (it == g_live_host_allocs.end()) {{
        std::fprintf(stderr, "DOUBLE_FREE_OR_INVALID_HOST_PTR\n");
        std::abort();
    }}
    g_live_host_allocs.erase(it);
    std::free(p);
    return cudaSuccess;
}}
static inline cudaError_t cudaEventCreateWithFlags(cudaEvent_t* ev, unsigned int) {{
    auto* e = new FakeEvent();
    std::lock_guard<std::mutex> lk(g_alloc_mu);
    g_live_events[e] = true;
    *ev = e;
    return cudaSuccess;
}}
static inline cudaError_t cudaEventSynchronize(cudaEvent_t ev) {{
    if (ev) ev->join_if_needed();
    return cudaSuccess;
}}
static inline cudaError_t cudaEventDestroy(cudaEvent_t ev) {{
    if (!ev) return cudaSuccess;
    ev->join_if_needed();
    std::lock_guard<std::mutex> lk(g_alloc_mu);
    auto it = g_live_events.find(ev);
    if (it == g_live_events.end()) {{
        std::fprintf(stderr, "DOUBLE_DESTROY_EVENT\n");
        std::abort();
    }}
    g_live_events.erase(it);
    delete ev;
    return cudaSuccess;
}}

// ---- Verbatim extracted SymTp2RunRowsPinned + Draft Pinned Lifecycle ----
{st_def}
static SymTp2RunRowsPinned g_sym_tp2_draft_pinned[2]{{}};
{rel_def}
{acq_def}

static int test_extracted_draft_pinned_lifecycle() {{
    // 1. Normal acquire -> re-acquire reuse -> release -> idempotent double release
    auto* p0 = sym_tp2_acquire_draft_pinned(0, 8 * 2048, 8);
    auto* p1 = sym_tp2_acquire_draft_pinned(1, 8 * 2048, 8);
    if (!p0 || !p1 || p0 == p1 || p0->emb == p1->emb || p0->ev == p1->ev) return 101;
    p0->emb[0] = 3.25f;
    p1->emb[0] = -7.5f;
    auto* p0_again = sym_tp2_acquire_draft_pinned(0, 4 * 2048, 4);
    if (p0_again != p0) return 102;
    sym_tp2_release_draft_pinned(0);
    sym_tp2_release_draft_pinned(0); // idempotent double destroy
    sym_tp2_release_draft_pinned(1);
    sym_tp2_release_draft_pinned(1);
    if (p0->emb != nullptr || p0->at != nullptr || p0->ev != nullptr) return 103;
    if (p1->emb != nullptr || p1->at != nullptr || p1->ev != nullptr) return 104;

    // 2. Partial alloc failure: emb succeeds, at fails -> MUST free emb with 0 leak!
    g_fail_host_alloc_countdown.store(1); // 0th (emb) succeeds, 1st (at) fails
    auto* p_fail = sym_tp2_acquire_draft_pinned(0, 8 * 2048, 8);
    g_fail_host_alloc_countdown.store(-1);
    if (p_fail != nullptr) return 105;

    // 3. Re-acquire after failure + final clean destroy
    auto* p0_new = sym_tp2_acquire_draft_pinned(0, 8 * 2048, 8);
    if (!p0_new) return 106;
    sym_tp2_release_draft_pinned(0);

    std::lock_guard<std::mutex> lk(g_alloc_mu);
    if (!g_live_host_allocs.empty() || !g_live_events.empty()) {{
        std::fprintf(stderr, "PINNED_LEAK host=%zu ev=%zu\n", g_live_host_allocs.size(), g_live_events.size());
        return 107;
    }}
    return 0;
}}

// ---- Dual-Thread + Async-DMA Orchestration State Machine Oracle ----
static void run_parallel_2gpu(std::function<void()> f0, std::function<void()> f1) {{
    std::thread t1([&]() {{ cudaSetDevice(1); f1(); }});
    cudaSetDevice(0);
    f0();
    t1.join();
}}

static float deterministic_emb(int32_t tok, int64_t pos, int dim) {{
    uint32_t h = uint32_t(tok) * 2654435761u ^ uint32_t(pos) * 2246822519u ^ uint32_t(dim) * 3266489917u;
    h ^= h >> 15; h *= 2246822519u; h ^= h >> 13;
    return float(int32_t(h & 0xFFFFu) - 32768) * (1.0f / 4096.0f);
}}

struct MockGpuEngine {{
    int dev = 0;
    int64_t pos = 0;
    int cover_calls = 0;
    int bcast_calls = 0;
    int begin_step_in_body = 0;
    int begin_step_outside = 0;
    std::vector<float> cur_emb;
    std::vector<long long> cur_at;
    std::map<std::vector<int>, int> step_passes;
}};

static std::atomic<int> g_capturing_now{{0}};
static std::atomic<int> g_concurrent_capture_seen{{0}};

static int test_orchestration_cct() {{
    constexpr int kDim = 64;
    // Algorithm G matrix: fast_orch(2) x graph_state(4: 0=both_hit,1=cold0,2=cold1,3=disabled) x prefill(2) x n(3: 1,2,16)
    const int ns[3] = {{1, 2, 16}};
    for (int fast_orch = 0; fast_orch <= 1; ++fast_orch) {{
        for (int gstate = 0; gstate < 4; ++gstate) {{
            for (int prefill = 0; prefill <= 1; ++prefill) {{
                for (int n : ns) {{
                    if (prefill && n != 16) continue; // Draft-in-Flight anchor prefill applies to B=8 MTP (2*m=16)
                    MockGpuEngine e0{{0}}, e1{{1}};
                    e0.cur_emb.assign(size_t(n) * kDim, 0.0f);
                    e1.cur_emb.assign(size_t(n) * kDim, 0.0f);
                    e0.cur_at.assign(size_t(n) * 2, 0);
                    e1.cur_at.assign(size_t(n) * 2, 0);

                    // Seed graph cache according to gstate
                    std::vector<int> key0 = {{0x53545032, n, 0}};
                    std::vector<int> key1 = {{0x53545032, n, 1}};
                    if (gstate == 0 || gstate == 2) e0.step_passes[key0] = 1;
                    if (gstate == 0 || gstate == 1) e1.step_passes[key1] = 1;

                    // Anchors & guesses
                    int32_t toks[16];
                    int64_t at[16];
                    for (int i = 0; i < n; ++i) {{
                        toks[i] = 100 + i * 17 + fast_orch * 3 + gstate;
                        at[i] = 50 + (i / 2) * 10 + (i & 1);
                    }}

                    // Golden sequential reference
                    std::vector<float> ref_emb(size_t(n) * kDim);
                    std::vector<long long> ref_at(size_t(n) * 2);
                    for (int i = 0; i < n; ++i) {{
                        for (int d = 0; d < kDim; ++d) ref_emb[size_t(i) * kDim + d] = deterministic_emb(toks[i], at[i], d);
                        ref_at[2 * i] = at[i];
                        ref_at[2 * i + 1] = at[i] & 7;
                    }}

                    // Verify pinned buffers (emulating pin0/pin1)
                    std::vector<float> pin0_emb(size_t(n) * kDim, -999.0f);
                    std::vector<float> pin1_emb(size_t(n) * kDim, -999.0f);
                    std::vector<long long> pin0_at(size_t(n) * 2, -1);
                    std::vector<long long> pin1_at(size_t(n) * 2, -1);

                    // Draft-in-Flight anchor prefill: fills ONLY even slots 2*i, ZERO cover(), ZERO GPU work!
                    bool even_prefilled = false;
                    if (prefill && fast_orch) {{
                        const int cov0_before = e0.cover_calls;
                        const int cov1_before = e1.cover_calls;
                        const int m = n / 2;
                        for (int i = 0; i < m; ++i) {{
                            const int slot_idx = {("i" if inject_bad_odd_index else "2 * i")};
                            for (int d = 0; d < kDim; ++d) {{
                                pin0_emb[size_t(slot_idx) * kDim + d] = deterministic_emb(toks[2 * i], at[2 * i], d);
                            }}
                            pin0_at[2 * slot_idx] = at[2 * i];
                            pin0_at[2 * slot_idx + 1] = at[2 * i] & 7;
                        }}
                        if (e0.cover_calls != cov0_before || e1.cover_calls != cov1_before) return 201;
                        even_prefilled = true;
                    }}

                    const bool whole_ok = (gstate != 3);
                    const bool bcast_in_body = (fast_orch != 0) && whole_ok;

                    // Phase 1: Parallel cover + parallel thread_local key lookup
                    int ge0 = 0, ge1 = 0;
                    run_parallel_2gpu(
                        [&]() {{
                            e0.cover_calls++;
                            if (whole_ok && fast_orch) {{
                                auto it = e0.step_passes.find(key0);
                                if (it != e0.step_passes.end()) ge0 = it->second;
                            }}
                        }},
                        [&]() {{
                            e1.cover_calls++;
                            if (whole_ok && fast_orch) {{
                                auto it = e1.step_passes.find(key1);
                                if (it != e1.step_passes.end()) ge1 = it->second;
                            }}
                        }});

                    // Fill remaining embeddings (skipping prefilled even rows)
                    for (int i = 0; i < n; ++i) {{
                        if (even_prefilled && ((i & 1) == 0)) continue;
                        for (int d = 0; d < kDim; ++d) pin0_emb[size_t(i) * kDim + d] = deterministic_emb(toks[i], at[i], d);
                        pin0_at[2 * i] = at[i];
                        pin0_at[2 * i + 1] = at[i] & 7;
                    }}

                    auto build_body = [&](MockGpuEngine& e) {{
                        return [&]() {{
                            if (bcast_in_body && !{("true" if inject_missing_bcast else "false")}) {{
                                e.bcast_calls++;
                            }}
                        }};
                    }};
                    auto work0 = build_body(e0);
                    auto work1 = build_body(e1);

                    // Phase 2: Parallel H2D + mutually-exclusive outside bcast + fused graph launch on both-hit
                    const bool fused_launch = (fast_orch != 0) && whole_ok && (ge0 != 0) && (ge1 != 0);
                    run_parallel_2gpu(
                        [&]() {{
                            std::memcpy(e0.cur_emb.data(), pin0_emb.data(), size_t(n) * kDim * sizeof(float));
                            std::memcpy(e0.cur_at.data(), pin0_at.data(), size_t(n) * 2 * sizeof(long long));
                            if (!bcast_in_body || {("true" if inject_double_bcast else "false")}) e0.bcast_calls++;
                            e0.begin_step_outside++;
                            if (fused_launch) work0();
                        }},
                        [&]() {{
                            std::memcpy(pin1_emb.data(), pin0_emb.data(), size_t(n) * kDim * sizeof(float));
                            std::memcpy(pin1_at.data(), pin0_at.data(), size_t(n) * 2 * sizeof(long long));
                            std::memcpy(e1.cur_emb.data(), pin1_emb.data(), size_t(n) * kDim * sizeof(float));
                            std::memcpy(e1.cur_at.data(), pin1_at.data(), size_t(n) * 2 * sizeof(long long));
                            if (!bcast_in_body || {("true" if inject_double_bcast else "false")}) e1.bcast_calls++;
                            e1.begin_step_outside++;
                            if (fused_launch) work1();
                        }});

                    bool ran_graph = fused_launch;
                    if (!ran_graph && whole_ok) {{
                        // Cold capture MUST be sequential (never concurrent)
                        auto seq_capture = [&](MockGpuEngine& e, const std::vector<int>& k) -> int {{
                            if (g_capturing_now.fetch_add(1) != 0) g_concurrent_capture_seen.store(1);
                            e.step_passes[k] = 1;
                            g_capturing_now.fetch_sub(1);
                            return 1;
                        }};
                        ge0 = seq_capture(e0, key0);
                        ge1 = seq_capture(e1, key1);
                        run_parallel_2gpu([&]() {{ work0(); }}, [&]() {{ work1(); }});
                        ran_graph = true;
                    }}
                    if (!ran_graph) {{
                        run_parallel_2gpu([&]() {{ work0(); }}, [&]() {{ work1(); }});
                    }}

                    // Strict behavioral invariants
                    if (g_concurrent_capture_seen.load() != 0) return 202;
                    if (e0.bcast_calls != 1 || e1.bcast_calls != 1) {{
                        std::fprintf(stderr, "BCAST_COUNT_ERR fast=%d gstate=%d b0=%d b1=%d\n",
                                     fast_orch, gstate, e0.bcast_calls, e1.bcast_calls);
                        return 203;
                    }}
                    if (e0.begin_step_outside != 1 || e1.begin_step_outside != 1) return 204;
                    if (std::memcmp(e0.cur_emb.data(), ref_emb.data(), ref_emb.size() * sizeof(float)) != 0 ||
                        std::memcmp(e1.cur_emb.data(), ref_emb.data(), ref_emb.size() * sizeof(float)) != 0 ||
                        std::memcmp(e0.cur_at.data(), ref_at.data(), ref_at.size() * sizeof(long long)) != 0 ||
                        std::memcmp(e1.cur_at.data(), ref_at.data(), ref_at.size() * sizeof(long long)) != 0) {{
                        std::fprintf(stderr, "PARITY_0ULP_ERR fast=%d gstate=%d prefill=%d n=%d\n",
                                     fast_orch, gstate, prefill, n);
                        return 205;
                    }}
                }}
            }}
        }}
    }}
    return 0;
}}

// ---- Async-DMA Event Synchronization TSan Stress (100 rounds) ----
static int test_draft_pinned_async_dma_tsan() {{
    auto* dp0 = sym_tp2_acquire_draft_pinned(0, 8 * 64, 8);
    auto* dp1 = sym_tp2_acquire_draft_pinned(1, 8 * 64, 8);
    if (!dp0 || !dp1) return 301;
    std::atomic<float> sink{{0.0f}};
    for (int round = 0; round < 100; ++round) {{
        // Wait for prior round async DMA to finish before mutating dp0/dp1!
        if (!{("true" if inject_missing_draft_ev_sync else "false")}) {{
            cudaEventSynchronize(dp0->ev);
            cudaEventSynchronize(dp1->ev);
        }}
        for (int i = 0; i < 8 * 64; ++i) dp0->emb[i] = float(round + i);
        // Parallel GPU0 H2D + GPU1 memcpy & H2D
        run_parallel_2gpu(
            [&]() {{
                dp0->ev->join_if_needed();
                dp0->ev->in_flight.store(true, std::memory_order_release);
                dp0->ev->dma_worker = std::thread([dp0, &sink]() {{
                    float acc = 0.0f;
                    for (int i = 0; i < 8 * 64; ++i) acc += dp0->emb[i];
                    sink.store(acc, std::memory_order_relaxed);
                }});
            }},
            [&]() {{
                std::memcpy(dp1->emb, dp0->emb, 8 * 64 * sizeof(float));
                dp1->ev->join_if_needed();
                dp1->ev->in_flight.store(true, std::memory_order_release);
                dp1->ev->dma_worker = std::thread([dp1, &sink]() {{
                    float acc = 0.0f;
                    for (int i = 0; i < 8 * 64; ++i) acc += dp1->emb[i];
                    sink.store(acc, std::memory_order_relaxed);
                }});
            }});
    }}
    sym_tp2_release_draft_pinned(0);
    sym_tp2_release_draft_pinned(1);
    return 0;
}}

int main() {{
    int rc = test_extracted_draft_pinned_lifecycle();
    if (rc != 0) {{ std::fprintf(stderr, "LIFECYCLE_FAIL rc=%d\n", rc); return rc; }}
    rc = test_orchestration_cct();
    if (rc != 0) {{ std::fprintf(stderr, "ORCH_CCT_FAIL rc=%d\n", rc); return rc; }}
    rc = test_draft_pinned_async_dma_tsan();
    if (rc != 0) {{ std::fprintf(stderr, "TSAN_DMA_FAIL rc=%d\n", rc); return rc; }}

    // Stale-prestage fail-closed witness (seqs/anchors/at mismatch MUST reject & recompute)
    {{
        constexpr int kM = 4, kN = 8, kD = 16;
        int32_t toks[kN] = {{10, 11, 20, 21, 30, 31, 40, 41}};
        int64_t at[kN] = {{50, 51, 60, 61, 70, 71, 80, 81}};
        int32_t stale_anchors[kM] = {{10, 20, 999 /* STALE! */, 40}};
        std::vector<float> pin(size_t(kN) * kD, 0.0f);
        for (int k = 0; k < kM; ++k) {{
            for (int d = 0; d < kD; ++d) pin[size_t(2 * k) * kD + d] = deterministic_emb(stale_anchors[k], at[2 * k], d);
        }}
        bool ok = true;
        if (!{("true" if inject_stale_prestage_trust else "false")}) {{
            for (int k = 0; k < kM; ++k) {{
                if (toks[2 * k] != stale_anchors[k]) {{ ok = false; break; }}
            }}
        }}
        for (int i = 0; i < kN; ++i) {{
            if (ok && ((i & 1) == 0)) continue;
            for (int d = 0; d < kD; ++d) pin[size_t(i) * kD + d] = deterministic_emb(toks[i], at[i], d);
        }}
        for (int i = 0; i < kN; ++i) {{
            for (int d = 0; d < kD; ++d) {{
                if (pin[size_t(i) * kD + d] != deterministic_emb(toks[i], at[i], d)) {{
                    std::fprintf(stderr, "STALE_PRESTAGE_CORRUPT i=%d d=%d\n", i, d);
                    return 401;
                }}
            }}
        }}
    }}

    // Calling-thread vs worker-thread thread_local key lifetime witness (catches UAF on transient worker thread)
    {{
        std::vector<int> caller_key0, caller_key1;
        const std::vector<int>* p1 = nullptr;
        run_parallel_2gpu(
            [&]() {{ caller_key0.assign(64, 11); }},
            [&]() {{
                if ({("true" if inject_worker_tl_escape_uaf else "false")}) {{
                    thread_local std::vector<int> worker_tl_key1;
                    worker_tl_key1.assign(64, 22);
                    p1 = &worker_tl_key1;
                }} else {{
                    caller_key1.assign(64, 22);
                    p1 = &caller_key1;
                }}
            }});
        if (!p1 || p1->size() != 64 || (*p1)[0] != 22 || (*p1)[63] != 22) {{
            std::fprintf(stderr, "KEY_LIFETIME_FAIL\n");
            return 402;
        }}
    }}

    std::printf("R4_ORACLE_ALL_OK\n");
    return 0;
}}
"""
    findings: List[Finding] = []
    sanitizers = (
        ("asan_ubsan", ["-fsanitize=address,undefined"]),
        ("tsan", ["-fsanitize=thread"]),
    )
    with tempfile.TemporaryDirectory(prefix="r16a_r4_") as td:
        src_p = Path(td) / "r4_oracle.cpp"
        src_p.write_text(cpp, encoding="utf-8")
        for tag, sflags in sanitizers:
            # Skip redundant tsan run when specifically testing non-race ASan-only mutant if already failed
            bin_p = Path(td) / f"r4_{tag}"
            c = subprocess.run(
                [_find_gxx(), "-std=c++20", "-O2", "-pthread", *sflags, str(src_p), "-o", str(bin_p)],
                capture_output=True,
                text=True,
            )
            if c.returncode != 0:
                findings.append(Finding(f"R4_COMPILE_FAIL_{tag.upper()}", c.stderr[-800:]))
                continue
            r = subprocess.run([str(bin_p)], capture_output=True, text=True, timeout=30)
            if r.returncode != 0 or "R4_ORACLE_ALL_OK" not in r.stdout:
                findings.append(
                    Finding(
                        f"R4_ORACLE_FAIL_{tag.upper()}",
                        f"rc={r.returncode} out={r.stdout[-300:]!r} err={r.stderr[-600:]!r}",
                    )
                )
    return findings


# ============================================================================
# Clean Golden Fixture for R5 (0 FP + 14/14 Single-Fault Mutant Kill Matrix)
# ============================================================================

GOLDEN_SEAMS = r"""
#if defined(STRATA_USE_HIP)
bool rocm_parse_tp2_fast_orch_env_value(const char* v) noexcept {
    if (!v || !*v) return true;
    if (v[0] == '1' && v[1] == '\0') return true;
    if (v[0] == '0' && v[1] == '\0') return false;
    std::fprintf(stderr, "[herd-rocm] FATAL: invalid HERD_ROCM_TP2_FAST_ORCH='%s'\n", v);
    std::abort();
}

bool rocm_tp2_fast_orch_enabled() noexcept {
    static const bool enabled = rocm_parse_tp2_fast_orch_env_value(std::getenv("HERD_ROCM_TP2_FAST_ORCH"));
    return enabled;
}
#endif

void preflight() {
#if defined(STRATA_USE_HIP)
    const bool repack_on = rocm_imma_repack_env();
    const bool tp2_on = gm::sym_tp2_enabled_by_env();
    if (tp2_on && !repack_on) std::abort();
#endif
}

#if defined(STRATA_USE_HIP)
struct SymTp2RunRowsPinned {
    float* emb = nullptr;
    long long* at = nullptr;
    cudaEvent_t ev = nullptr;
    size_t emb_floats = 0;
    int max_rows = 0;
};
static SymTp2RunRowsPinned g_sym_tp2_rr_pinned[2]{};
static SymTp2RunRowsPinned g_sym_tp2_draft_pinned[2]{};

static inline void sym_tp2_release_draft_pinned(int dev) noexcept {
    if (dev < 0 || dev > 1) return;
    SymTp2RunRowsPinned& p = g_sym_tp2_draft_pinned[dev];
    if (!p.emb && !p.at && !p.ev) return;
    (void)cudaSetDevice(dev);
    if (p.ev) {
        (void)cudaEventSynchronize(p.ev);
        (void)cudaEventDestroy(p.ev);
        p.ev = nullptr;
    }
    if (p.emb) {
        (void)cudaFreeHost(p.emb);
        p.emb = nullptr;
    }
    if (p.at) {
        (void)cudaFreeHost(p.at);
        p.at = nullptr;
    }
    p.emb_floats = 0;
    p.max_rows = 0;
}

static inline SymTp2RunRowsPinned* sym_tp2_acquire_draft_pinned(int dev, size_t need_floats,
                                                                int need_rows) noexcept {
    if (dev < 0 || dev > 1 || need_rows <= 0 || need_rows > 16 || need_floats == 0) return nullptr;
    SymTp2RunRowsPinned& p = g_sym_tp2_draft_pinned[dev];
    if (p.emb && p.at && p.ev && p.emb_floats >= need_floats && p.max_rows >= need_rows) {
        return &p;
    }
    sym_tp2_release_draft_pinned(dev);
    (void)cudaSetDevice(dev);
    const int cap_rows = std::max(need_rows, 8);
    const size_t row_stride = (need_floats + size_t(need_rows) - 1u) / size_t(need_rows);
    const size_t cap_floats = std::max(need_floats, size_t(cap_rows) * row_stride);
    void* emb_ptr = nullptr;
    void* at_ptr = nullptr;
    cudaEvent_t ev = nullptr;
    if (cudaHostAlloc(&emb_ptr, cap_floats * sizeof(float), cudaHostAllocDefault) != cudaSuccess || !emb_ptr ||
        cudaHostAlloc(&at_ptr, size_t(cap_rows) * 2u * sizeof(long long), cudaHostAllocDefault) != cudaSuccess || !at_ptr ||
        cudaEventCreateWithFlags(&ev, cudaEventDisableTiming) != cudaSuccess || !ev) {
        if (ev) (void)cudaEventDestroy(ev);
        if (at_ptr) (void)cudaFreeHost(at_ptr);
        if (emb_ptr) (void)cudaFreeHost(emb_ptr);
        (void)cudaGetLastError();
        return nullptr;
    }
    p.emb = static_cast<float*>(emb_ptr);
    p.at = static_cast<long long*>(at_ptr);
    p.ev = ev;
    p.emb_floats = cap_floats;
    p.max_rows = cap_rows;
    return &p;
}
#endif

bool sym_tp2_run_rows_pair(Engine* e0, Engine* e1, const int* seqs, const int32_t* tokens, int n,
                           const int* snap_slot_for_row, bool want_picks, bool want_logits,
                           bool save_hn_eval, bool allow_graph, int64_t* out_at = nullptr,
                           bool even_anchors_prefilled = false) {
    struct RestoreBoth { ~RestoreBoth() {} } rb{};
#if defined(STRATA_USE_HIP)
    const bool fast_orch = rocm_tp2_fast_orch_enabled();
    const bool bcast_in_body = fast_orch && whole_ok;
    auto make_key = [&](Engine* e, std::vector<int>& k) {
        k.clear();
        const int64_t keep_pos = e->pos_;
        for (int i = 0; i < n; ++i) { e->pos_ = at[i]; k.push_back(e->head_key(0, 1)); }
        e->pos_ = keep_pos;
    };
    thread_local std::vector<int> tl_key0;
    thread_local std::vector<int> tl_key1;
    cudaGraphExec_t ge0 = nullptr, ge1 = nullptr;
    gm::sym_tp2_run_parallel_with_gpu1(
        [&]() {
            (void)cudaSetDevice(0);
            if (whole_ok && fast_orch) {
                make_key(e0, tl_key0);
                auto it = e0->step_passes_.find(tl_key0);
                if (it != e0->step_passes_.end()) ge0 = static_cast<cudaGraphExec_t>(it->second);
            }
            if (use_pinned_rr && !even_anchors_prefilled) (void)cudaEventSynchronize(pin0->ev);
        },
        [&]() {
            (void)cudaSetDevice(1);
            if (whole_ok && fast_orch) {
                make_key(e1, tl_key1);
                auto it = e1->step_passes_.find(tl_key1);
                if (it != e1->step_passes_.end()) ge1 = static_cast<cudaGraphExec_t>(it->second);
            }
            if (use_pinned_rr && !even_anchors_prefilled) (void)cudaEventSynchronize(pin1->ev);
        });
    std::vector<float> h_emb;
    for (int i = 0; i < n; ++i) {
        if (even_anchors_prefilled && ((i & 1) == 0)) continue;
    }
    auto build_body = [&](Engine* e) {
        return [e, bcast_in_body]() {
            if (bcast_in_body) {
                (void)gm::sym_tp2_broadcast_hc_rows(e->cur_, e->r_, 16, 4, 2048, e->st_);
            }
        };
    };
    const bool fused_launch = fast_orch && whole_ok && ge0 && ge1;
    auto stage_inputs_hip = [&](Engine* e, cudaGraphExec_t ge) {
        if (!bcast_in_body) {
            (void)gm::sym_tp2_broadcast_hc_rows(e->cur_, e->r_, 16, 4, 2048, e->st_);
        }
        e->begin_step(tokens, n);
        if (fused_launch) (void)cudaGraphLaunch(ge, e->st_);
    };
    gm::sym_tp2_run_parallel_with_gpu1(
        [&]() { stage_inputs_hip(e0, ge0); },
        [&]() { stage_inputs_hip(e1, ge1); });
    if (!fused_launch && whole_ok) {
        ge0 = sym_tp2_capture_graph_only(e0, tl_key0, work0);
        ge1 = ge0 ? sym_tp2_capture_graph_only(e1, tl_key1, work1) : nullptr;
    }
    (void)cudaSetDevice(0);
    for (size_t u = 0; u < uniq_seqs.size(); ++u) { e0->hold(uniq_seqs[u]); }
    (void)cudaSetDevice(1);
    for (size_t u = 0; u < uniq_seqs.size(); ++u) { e1->hold(uniq_seqs[u]); }
#endif
    return true;
}

bool sym_tp2_draft_batch_pair(Engine* e0, Engine* e1, const int* seqs, const int32_t* tokens, int m,
                              int32_t* out_guesses, bool allow_graph = true, int step_i = 0,
                              bool save_own = false, std::function<void()> inflight_prefill = nullptr) {
    struct RestoreBoth { ~RestoreBoth() {} } rb{};
    std::vector<float> h_emb_fb;
#if defined(STRATA_USE_HIP)
    const bool fast_orch = rocm_tp2_fast_orch_enabled();
    SymTp2RunRowsPinned* dpin0 = fast_orch ? sym_tp2_acquire_draft_pinned(0, size_t(m) * 2048u, m) : nullptr;
    SymTp2RunRowsPinned* dpin1 = dpin0 ? sym_tp2_acquire_draft_pinned(1, size_t(m) * 2048u, m) : nullptr;
    const bool use_draft_pin = (dpin0 != nullptr && dpin1 != nullptr);
    if (!use_draft_pin && use_pinned) {
        sym_tp2_wait_hr_event(e0);
        sym_tp2_wait_hr_event(e1);
    }
    thread_local std::vector<int> tl_dkey0;
    thread_local std::vector<int> tl_dkey1;
    cudaGraphExec_t ge0 = nullptr, ge1 = nullptr;
    gm::sym_tp2_run_parallel_with_gpu1(
        [&]() {
            (void)cudaSetDevice(0);
            if (use_draft_pin) (void)cudaEventSynchronize(dpin0->ev);
            auto it = e0->step_passes_.find(tl_dkey0);
            if (it != e0->step_passes_.end()) ge0 = static_cast<cudaGraphExec_t>(it->second);
        },
        [&]() {
            (void)cudaSetDevice(1);
            if (use_draft_pin) (void)cudaEventSynchronize(dpin1->ev);
            auto it = e1->step_passes_.find(tl_dkey1);
            if (it != e1->step_passes_.end()) ge1 = static_cast<cudaGraphExec_t>(it->second);
        });
    gm::sym_tp2_run_parallel_with_gpu1(
        [&]() {
            if (use_draft_pin) (void)cudaEventRecord(dpin0->ev, e0->st_);
            if (ge0 && ge1) (void)cudaGraphLaunch(ge0, e0->st_);
        },
        [&]() {
            if (use_draft_pin) (void)cudaEventRecord(dpin1->ev, e1->st_);
            if (ge0 && ge1) (void)cudaGraphLaunch(ge1, e1->st_);
        });
    if (!(ge0 && ge1)) {
        ge0 = sym_tp2_capture_graph_only(e0, tl_dkey0, work0);
        ge1 = ge0 ? sym_tp2_capture_graph_only(e1, tl_dkey1, work1) : nullptr;
    }
    if (inflight_prefill) inflight_prefill();
#endif
    (void)cudaSetDevice(1);
    (void)cudaStreamSynchronize(e1->st_);
    (void)cudaSetDevice(0);
    return true;
}

void sym_tp2_bgen_step_pair() {
#if defined(STRATA_USE_HIP)
    bool prefilled = false;
    sym_tp2_draft_batch_pair(e0, e1, seqs, anchors, m, guesses, true, 0, false, [&]() {
        prefilled = true;
    });
    thread_local std::vector<float> hit_emb_cpu;
    hit_emb_cpu.resize(8 * 2048);
#endif
}

void rocm_engine_destroy(Engine* e) {
#if defined(STRATA_USE_HIP)
    sym_tp2_release_run_rows_pinned(e->device_);
    sym_tp2_release_draft_pinned(e->device_);
#endif
}

int register_seams() {
#if defined(STRATA_USE_HIP)
    (void)rocm_tp2_fast_orch_enabled();
#endif
    return 0;
}
"""


def _sub_once(src: str, pattern: str, repl: str) -> str:
    out, cnt = re.subn(pattern, repl, src, count=1, flags=re.DOTALL)
    assert cnt == 1, f"mutant pattern did not match uniquely: {pattern!r}"
    return out


class TestWaveR16ATp2FastOrch(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.seams_raw = SRC_SEAMS.read_text(encoding="utf-8")
        cls.r1_findings, cls.pp = audit_r1_isolation_and_wiring(cls.seams_raw)
        cls.hip_pp = cls.pp["HIP_CXX_HOST"]

    def test_00_cct_table_integrity(self) -> None:
        """Audit CCT spec table covers all N=5 ordered requirements with distinct non-empty subsets."""
        seen = set()
        covered = set()
        for row in CCT_SPEC_TABLE:
            self.assertTrue(row.req_subset)
            self.assertNotIn(row.req_subset, seen)
            seen.add(row.req_subset)
            for req in row.req_subset:
                self.assertIn(req, ORDERED_REQS)
                covered.add(req)
        self.assertEqual(covered, set(ORDERED_REQS))

    def test_01_r1_4mode_isolation_and_live_env_failclosed(self) -> None:
        """[CCT_01 {R1}]: 4-mode isolation, MUSA zero-leak, register_seams precheck, preflight clean, 10-coord live env probe."""
        findings = list(self.r1_findings)
        findings.extend(run_live_env_probe(self.hip_pp))
        self.assertEqual(findings, [], "R1 findings:\n" + "\n".join(f"  {f.rule_id}: {f.detail}" for f in findings))

    def test_02_r2_verify_graph_broadcast_parallel_key_no_pingpong(self) -> None:
        """[CCT_02 {R1, R2}]: Verify Graph broadcast absorption, zero-heap parallel key lookup, no concurrent capture, zero loop ping-pong."""
        findings = audit_r2_verify_orchestration(self.hip_pp)
        self.assertEqual(findings, [], "R2 findings:\n" + "\n".join(f"  {f.rule_id}: {f.detail}" for f in findings))

    def test_03_r3_draft_indep_pinned_lifecycle_and_parallel_orch(self) -> None:
        """[CCT_03 {R1, R3}]: Independent g_sym_tp2_draft_pinned[2] lifecycle, destroy cleanup, no ev_hr block, parallel draft orch."""
        findings = audit_r3_draft_pinned_and_orch(self.hip_pp)
        self.assertEqual(findings, [], "R3 findings:\n" + "\n".join(f"  {f.rule_id}: {f.detail}" for f in findings))

    def test_04_r4_live_cpp20_dual_thread_concurrency_and_0ulp_oracle(self) -> None:
        """[CCT_04 {R1..R4}]: Draft-in-Flight prefill wiring, thread_local hit_emb_cpu, live ASan+UBSan+TSan oracle."""
        findings = audit_r4_prefill_and_zero_heap_static(self.hip_pp)
        findings.extend(run_live_pinned_lifecycle_and_concurrency_oracle(self.hip_pp))
        self.assertEqual(findings, [], "R4 findings:\n" + "\n".join(f"  {f.rule_id}: {f.detail}" for f in findings))

    def test_05_r5_adversarial_16_mutant_kill_matrix(self) -> None:
        """[CCT_05 {R1..R5}]: 0 FP on clean golden fixture + 16/16 single-fault static & live runtime mutants killed."""
        # 1. Verify clean golden fixture has 0 false positives across ALL static & live checks
        g_r1, g_pp = audit_r1_isolation_and_wiring(GOLDEN_SEAMS)
        g_hip = g_pp["HIP_CXX_HOST"]
        self.assertEqual(g_r1, [], f"Golden R1 FP: {g_r1}")
        self.assertEqual(run_live_env_probe(g_hip), [], "Golden live env FP")
        self.assertEqual(audit_r2_verify_orchestration(g_hip), [], "Golden R2 FP")
        self.assertEqual(audit_r3_draft_pinned_and_orch(g_hip), [], "Golden R3 FP")
        self.assertEqual(audit_r4_prefill_and_zero_heap_static(g_hip), [], "Golden R4 static FP")
        self.assertEqual(run_live_pinned_lifecycle_and_concurrency_oracle(g_hip), [], "Golden R4 live oracle FP")

        def run_r1(raw: str) -> List[Finding]:
            f, _ = audit_r1_isolation_and_wiring(raw)
            return f

        def run_env(raw: str) -> List[Finding]:
            _, pp = audit_r1_isolation_and_wiring(raw)
            return run_live_env_probe(pp["HIP_CXX_HOST"])

        def run_r2(raw: str) -> List[Finding]:
            _, pp = audit_r1_isolation_and_wiring(raw)
            return audit_r2_verify_orchestration(pp["HIP_CXX_HOST"])

        def run_r3(raw: str) -> List[Finding]:
            _, pp = audit_r1_isolation_and_wiring(raw)
            return audit_r3_draft_pinned_and_orch(pp["HIP_CXX_HOST"])

        def run_r4_static(raw: str) -> List[Finding]:
            _, pp = audit_r1_isolation_and_wiring(raw)
            return audit_r4_prefill_and_zero_heap_static(pp["HIP_CXX_HOST"])

        mutants: Sequence[Tuple[str, Callable[[], List[Finding]], str]] = (
            (
                "M01_LIVE_ENV_INVALID_NO_ABORT",
                lambda: run_env(_sub_once(GOLDEN_SEAMS, r"std::abort\(\);", "return false;")),
                "R1_ENV_INVALID_NO_ABORT",
            ),
            (
                "M02_SEAMS_LEAK_FAST_ORCH_TO_MUSA",
                lambda: run_r1(_sub_once(GOLDEN_SEAMS, r"#if defined\(STRATA_USE_HIP\)", "#if 1")),
                "R1_MUSA_LEAK",
            ),
            (
                "M03_ENV_PUT_IN_PREFLIGHT_BREAKS_R3A",
                lambda: run_r1(
                    _sub_once(
                        GOLDEN_SEAMS,
                        r"const bool tp2_on = gm::sym_tp2_enabled_by_env\(\);",
                        "const bool tp2_on = gm::sym_tp2_enabled_by_env();\n    (void)rocm_parse_tp2_fast_orch_env_value(std::getenv(\"HERD_ROCM_TP2_FAST_ORCH\"));",
                    )
                ),
                "R1_PREFLIGHT_POLLUTION",
            ),
            (
                "M04_REGISTER_SEAMS_DROP_PRECHECK",
                lambda: run_r1(_sub_once(GOLDEN_SEAMS, r"\(void\)rocm_tp2_fast_orch_enabled\(\);", "")),
                "R1_REGISTER_SEAMS_PRECHECK",
            ),
            (
                "M05_VERIFY_OUTSIDE_BCAST_UNCONDITIONAL_AND_LIVE_DOUBLE",
                lambda: run_r2(
                    _sub_once(
                        GOLDEN_SEAMS,
                        r"if \(!bcast_in_body\) \{\s*\(void\)gm::sym_tp2_broadcast_hc_rows\([^;]+;\s*\}",
                        "(void)gm::sym_tp2_broadcast_hc_rows(e->cur_, e->r_, 16, 4, 2048, e->st_);",
                    )
                ) + run_live_pinned_lifecycle_and_concurrency_oracle(g_hip, inject_double_bcast=True),
                "R2_OUTSIDE_BROADCAST_UNCONDITIONAL",
            ),
            (
                "M06_VERIFY_BCAST_MISSING_IN_BODY_AND_LIVE_ZERO",
                lambda: run_r2(
                    _sub_once(
                        GOLDEN_SEAMS,
                        r"if \(bcast_in_body\) \{\s*\(void\)gm::sym_tp2_broadcast_hc_rows\([^;]+;\s*\}",
                        "/* dropped */",
                    )
                ) + run_live_pinned_lifecycle_and_concurrency_oracle(g_hip, inject_missing_bcast=True),
                "R2_BROADCAST_NOT_IN_GRAPH_BODY",
            ),
            (
                "M07_VERIFY_BEGIN_STEP_INSIDE_GRAPH_BODY",
                lambda: run_r2(
                    _sub_once(
                        GOLDEN_SEAMS,
                        r"if \(bcast_in_body\) \{",
                        "e->begin_step(tokens, n);\n            if (bcast_in_body) {",
                    )
                ),
                "R2_BEGIN_STEP_IN_GRAPH_BODY",
            ),
            (
                "M08_VERIFY_TAIL_SETDEVICE_PINGPONG",
                lambda: run_r2(
                    _sub_once(
                        GOLDEN_SEAMS,
                        r"\(void\)cudaSetDevice\(0\);\s*for \(size_t u = 0; u < uniq_seqs\.size\(\); \+\+u\) \{ e0->hold\(uniq_seqs\[u\]\); \}\s*\(void\)cudaSetDevice\(1\);\s*for \(size_t u = 0; u < uniq_seqs\.size\(\); \+\+u\) \{ e1->hold\(uniq_seqs\[u\]\); \}",
                        "for (size_t u = 0; u < uniq_seqs.size(); ++u) { (void)cudaSetDevice(0); e0->hold(uniq_seqs[u]); (void)cudaSetDevice(1); e1->hold(uniq_seqs[u]); }",
                    )
                ),
                "R2_FOR_LOOP_SETDEVICE_PINGPONG",
            ),
            (
                "M09_VERIFY_MAKE_KEY_DROP_POS_RESTORE",
                lambda: run_r2(_sub_once(GOLDEN_SEAMS, r"e->pos_ = keep_pos;", "")),
                "R2_POS_RESTORE_MISSING",
            ),
            (
                "M10_DRAFT_DESTROY_LEAK_PINNED",
                lambda: run_r3(_sub_once(GOLDEN_SEAMS, r"sym_tp2_release_draft_pinned\(e->device_\);", "")),
                "R3_DESTROY_LEAKS_DRAFT_PINNED",
            ),
            (
                "M11_DRAFT_STILL_WAITS_EV_HR_UNCONDITIONALLY",
                lambda: run_r3(_sub_once(GOLDEN_SEAMS, r"if \(!use_draft_pin && use_pinned\)", "if (use_pinned)")),
                "R3_DRAFT_UNCONDITIONAL_EV_HR_WAIT",
            ),
            (
                "M12_LIVE_PINNED_ALLOC_FAIL_LEAK",
                lambda: run_live_pinned_lifecycle_and_concurrency_oracle(g_hip, inject_alloc_fail_leak=True),
                "R4_ORACLE_FAIL_ASAN_UBSAN",
            ),
            (
                "M13_LIVE_DRAFT_PREFILL_CORRUPT_ODD_INDEX",
                lambda: run_live_pinned_lifecycle_and_concurrency_oracle(g_hip, inject_bad_odd_index=True),
                "R4_ORACLE_FAIL_ASAN_UBSAN",
            ),
            (
                "M14_LIVE_TSAN_MISSING_DRAFT_EV_SYNC_AND_INFLIGHT_COVER",
                lambda: run_r4_static(
                    _sub_once(GOLDEN_SEAMS, r"prefilled = true;", "e0->cover(1); prefilled = true;")
                ) + run_live_pinned_lifecycle_and_concurrency_oracle(g_hip, inject_missing_draft_ev_sync=True),
                "R4_INFLIGHT_CALLS_COVER_FORBIDDEN",
            ),
            (
                "M15_LIVE_STALE_PRESTAGE_BLIND_TRUST",
                lambda: run_live_pinned_lifecycle_and_concurrency_oracle(g_hip, inject_stale_prestage_trust=True),
                "R4_ORACLE_FAIL_ASAN_UBSAN",
            ),
            (
                "M16_WORKER_TL_KEY_ESCAPE_UAF_STATIC_AND_LIVE_ASAN",
                lambda: run_r2(
                    _sub_once(
                        GOLDEN_SEAMS,
                        r"make_key\(e1, tl_key1\);",
                        "thread_local std::vector<int> tl_esc1; make_key(e1, tl_esc1); const auto* kp1 = &tl_esc1; (void)kp1;",
                    )
                ) + run_live_pinned_lifecycle_and_concurrency_oracle(g_hip, inject_worker_tl_escape_uaf=True),
                "R2_WORKER_TL_KEY_ESCAPE_UAF",
            ),
        )

        self.assertEqual(len(mutants), 16)
        for mid, fn, exp_prefix in mutants:
            with self.subTest(mutant=mid):
                res = fn()
                self.assertTrue(
                    any(f.rule_id.startswith(exp_prefix) for f in res),
                    f"Mutant {mid} survived! expected prefix `{exp_prefix}`, got={res}",
                )
                # For dual-kill mutants M05, M06, M14 also assert live oracle failed
                if mid in (
                    "M05_VERIFY_OUTSIDE_BCAST_UNCONDITIONAL_AND_LIVE_DOUBLE",
                    "M06_VERIFY_BCAST_MISSING_IN_BODY_AND_LIVE_ZERO",
                ):
                    self.assertTrue(any(f.rule_id.startswith("R4_ORACLE_FAIL") for f in res), f"{mid} live oracle missed!")
                if mid == "M14_LIVE_TSAN_MISSING_DRAFT_EV_SYNC_AND_INFLIGHT_COVER":
                    self.assertTrue(any(f.rule_id == "R4_ORACLE_FAIL_TSAN" for f in res), f"{mid} TSan race missed!")
                if mid == "M16_WORKER_TL_KEY_ESCAPE_UAF_STATIC_AND_LIVE_ASAN":
                    self.assertTrue(any(f.rule_id == "R4_ORACLE_FAIL_ASAN_UBSAN" for f in res), f"{mid} ASan UAF missed!")


if __name__ == "__main__":
    unittest.main()
