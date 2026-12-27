#!/usr/bin/env python3
"""
Adversarial TDD Contract & Verification Suite for Wave R9-A:
  Slice 9A (`seams.cpp`, `musa_sym_tp2.hip`):
    - P0 `sym_tp2_window_pair` `snap_tokens(t)` + `snap_places_` OOB fix
    - P1 `sym_tp2_capture_graph_only` `e->recorded_ = true` Guesses anti-poison fix
    - P1 HIP FP16 1-CTA AllReduce default cap 2 -> 3 (`rows == 3` cuts 160 nodes)
    - P1 Low-latency bounded-spin `SymTp2PeerWorker` + fail-closed
      `HERD_ROCM_SYM_TP2_PAR_GRAPH_LAUNCH` + DRY `sym_tp2_launch_graph_pair`
    - P1 HIP hook `Engine::keep(int)` -> `rocm_sym_tp2_keep` (dual-GPU parallel
      restore / sparse replay / batched blk.40 commit + mandatory `hn_` advance)
    - P2 Pinned staging (`h_r_`/`h_at_` + `ev_hr_`) with vector fallback in
      `sym_tp2_window_pair` & `sym_tp2_draft_batch_pair`
  Slice 9D (`qsa_fp16_musa.hip`, `gdn_leap.hip`):
    - Single-instruction RDNA2 `ds_swizzle_b32` replacing `ds_bpermute_b32`
    - `ov_fp16_seqs8_scan_hip_kernel` VGPR recovery (91/108 -> <=72/<=80, 0 spill)
    - `gdn_leap.hip::raw_fp16_dot8_decay` AMDGCN `"+v"(dc)` + `head32_512` <=76 VGPR, 0 spill

Ordered Requirements (N = 5, preserving precedence):
  1. R1_WINDOW_SNAP_TOKENS_P0_AND_RECORDED_FLAG
  2. R2_AR1CTA3_SPIN_PEERWORKER_AND_PAR_GRAPH_LAUNCH
  3. R3_ROCM_ENGINE_KEEP_PARALLEL_COMMIT_AND_PINNED_STAGING
  4. R4_QSA_GDN_DS_SWIZZLE_AND_VGPR_GFX1030_ISA
  5. R5_ADVERSARIAL_24_MUTANT_KILL_MATRIX

Algorithm G Coordinate Axes:
  - Build mode axis     : {HIP_DEVICE, HIP_CXX_HOST, MUSA_DEVICE, CUDA_CXX_HOST}
  - Window/snap axis    : t in {2..8} x rec_n in {0, 1024} x snap_places0 x snap_places1
  - Keep/draft axis     : n in {1..win} x ahead_hit in {F, T} x sparse_from_lt_n in {F, T}
                          x batch_commit in {F, T} x dlsym_ok in {F, T}
  - Env axis            : {unset, "", "1", "0", 12 malformed strings}
  - AR/Graph axis       : ar_mode in {-1, 0, 1} x par_launch in {F, T} x rows in {1,2,3,4,8,16}
  - Swizzle axis        : width in {32, 16, 8} x mask in {1, 2, 4, 8, 16}

Runnable command:
  PYTHONDONTWRITEBYTECODE=1 python3 -B \
    /home/kunweiz/PolyStrataHerd-rocm/features/grouped-moe/tests/rocm_wave_r9a_tp2_runtime_and_swizzle_test.py -v
"""

from __future__ import annotations

import math
import os
import random
import re
import shutil
import signal
import struct
import subprocess
import tempfile
import unittest
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[3]
GM_SRC = REPO_ROOT / "features" / "grouped-moe" / "src"
TQ_SRC = REPO_ROOT / "features" / "turboquant-kv" / "src"
LQ_SRC = REPO_ROOT / "features" / "leapquant-v3" / "src"
HIP_COMPAT = REPO_ROOT / "third_party" / "upstream" / "engine" / "include" / "strata" / "hip_compat"

SRC_SEAMS = GM_SRC / "seams.cpp"
SRC_SYM_TP2 = GM_SRC / "musa_sym_tp2.hip"
SRC_SYM_TP2_HPP = GM_SRC / "musa_sym_tp2.hpp"
SRC_QSA = TQ_SRC / "qsa_fp16_musa.hip"
SRC_GDN = LQ_SRC / "gdn_leap.hip"

ORDERED_REQS: Tuple[str, ...] = (
    "R1_WINDOW_SNAP_TOKENS_P0_AND_RECORDED_FLAG",
    "R2_AR1CTA3_SPIN_PEERWORKER_AND_PAR_GRAPH_LAUNCH",
    "R3_ROCM_ENGINE_KEEP_PARALLEL_COMMIT_AND_PINNED_STAGING",
    "R4_QSA_GDN_DS_SWIZZLE_AND_VGPR_GFX1030_ISA",
    "R5_ADVERSARIAL_24_MUTANT_KILL_MATRIX",
)

MODES: Dict[str, Dict[str, int]] = {
    "HIP_DEVICE": {
        "STRATA_USE_HIP": 1,
        "__HIPCC__": 1,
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
    "CUDA_CXX_HOST": {
        "STRATA_USE_CUDA": 1,
    },
}

QSA_HOT_SWIZZLE_KERNELS: Tuple[str, ...] = (
    "ov_fp16_seqs8_scan_hip_kernelILb0E",
    "ov_fp16_seqs8_scan_hip_kernelILb1E",
    "ov_fp16_seqs8_direct1_qhead_hip_kernel",
    "ov_fp16_seqs8_merge_hip_kernel",
    "q4_prep_fp16_rows_host16_hip_kernelILi8ELi1E",
    "q4_prep_fp16_rows_host16_hip_kernelILi16ELi2E",
    "ov_fp16_seqs4_direct1_qhead_kernel",
)


@dataclass(frozen=True)
class Finding:
    rule: str
    file: str
    detail: str


# =============================================================================
# Strict 4-mode C/C++ preprocessor + comment/string-safe C++ block extractor
# =============================================================================

def _join_continued_lines(text: str) -> List[str]:
    raw = text.splitlines()
    out: List[str] = []
    i = 0
    while i < len(raw):
        line = raw[i]
        while line.endswith("\\") and i + 1 < len(raw):
            i += 1
            line = line[:-1] + raw[i]
        out.append(line)
        i += 1
    return out


def _strip_comments_from_expr(expr: str) -> str:
    expr = re.sub(r"/\*.*?\*/", " ", expr)
    expr = re.sub(r"//.*", "", expr)
    return expr.strip()


def _eval_pp_expr(expr: str, macros: Dict[str, int]) -> bool:
    s = _strip_comments_from_expr(expr)
    if not s:
        return False

    def repl_defined(m: re.Match[str]) -> str:
        name = m.group(1) or m.group(2)
        return "1" if name in macros else "0"

    s = re.sub(r"\bdefined\s*\(\s*([A-Za-z_]\w*)\s*\)|\bdefined\s+([A-Za-z_]\w*)", repl_defined, s)

    def repl_ident(m: re.Match[str]) -> str:
        tok = m.group(0)
        if tok in ("and", "or", "not"):
            return tok
        return str(macros.get(tok, 0))

    s = re.sub(r"\b[A-Za-z_]\w*\b", repl_ident, s)
    s = s.replace("&&", " and ").replace("||", " or ")
    s = re.sub(r"!(?!=)", " not ", s)
    s = re.sub(r"\b(\d+)[uUlL]+\b", r"\1", s)
    try:
        return bool(eval(s, {"__builtins__": {}}, {}))
    except Exception:
        return False


def preprocess_mode(src: str, base_macros: Dict[str, int], fname: str) -> Tuple[str, List[Finding]]:
    """Strict 4-mode preprocessor with #if/#endif balance and active #define/#undef tracking."""
    macros = dict(base_macros)
    findings: List[Finding] = []
    # Stack entries: (parent_active, this_branch_active, any_branch_taken, seen_else)
    stack: List[Tuple[bool, bool, bool, bool]] = []
    out_lines: List[str] = []

    for lineno, line in enumerate(_join_continued_lines(src), 1):
        stripped = line.lstrip()
        if stripped.startswith("#"):
            m = re.match(r"^#\s*([a-zA-Z_]\w*)(.*)$", stripped)
            if m:
                kw, rest = m.group(1), m.group(2).strip()
                parent_active = all(s[1] for s in stack)
                if kw == "ifdef":
                    name = _strip_comments_from_expr(rest).split()[0] if _strip_comments_from_expr(rest) else ""
                    cond = parent_active and (name in macros)
                    stack.append((parent_active, cond, cond, False))
                    continue
                if kw == "ifndef":
                    name = _strip_comments_from_expr(rest).split()[0] if _strip_comments_from_expr(rest) else ""
                    cond = parent_active and (name not in macros)
                    stack.append((parent_active, cond, cond, False))
                    continue
                if kw == "if":
                    cond = parent_active and _eval_pp_expr(rest, macros)
                    stack.append((parent_active, cond, cond, False))
                    continue
                if kw == "elif":
                    if not stack:
                        findings.append(Finding("PP_UNBALANCED", fname, f"line {lineno}: #elif without #if"))
                        continue
                    p_act, _, taken, seen_else = stack.pop()
                    if seen_else:
                        findings.append(Finding("PP_UNBALANCED", fname, f"line {lineno}: #elif after #else"))
                    cond = p_act and (not taken) and _eval_pp_expr(rest, macros)
                    stack.append((p_act, cond, taken or cond, seen_else))
                    continue
                if kw == "else":
                    if not stack:
                        findings.append(Finding("PP_UNBALANCED", fname, f"line {lineno}: #else without #if"))
                        continue
                    p_act, _, taken, seen_else = stack.pop()
                    if seen_else:
                        findings.append(Finding("PP_UNBALANCED", fname, f"line {lineno}: duplicate #else"))
                    cond = p_act and (not taken)
                    stack.append((p_act, cond, True, True))
                    continue
                if kw == "endif":
                    if not stack:
                        findings.append(Finding("PP_UNBALANCED", fname, f"line {lineno}: #endif without #if"))
                    else:
                        stack.pop()
                    continue
                if parent_active and kw == "define":
                    dm = re.match(r"^([A-Za-z_]\w*)(?:\(([^)]*)\))?(?:\s+(.*))?$", rest)
                    if dm and dm.group(2) is None:
                        val_s = _strip_comments_from_expr(dm.group(3) or "1")
                        try:
                            macros[dm.group(1)] = int(val_s, 0)
                        except ValueError:
                            macros[dm.group(1)] = 1
                elif parent_active and kw == "undef":
                    um = re.match(r"^([A-Za-z_]\w*)", rest)
                    if um:
                        macros.pop(um.group(1), None)
        if all(s[1] for s in stack):
            out_lines.append(line)

    if stack:
        findings.append(Finding("PP_UNBALANCED", fname, f"unclosed #if block(s): depth={len(stack)}"))
    return "\n".join(out_lines), findings


def strip_cpp_comments(code: str) -> str:
    """Remove // and /* */ comments while preserving string/char literals and newlines."""
    out: List[str] = []
    i = 0
    n = len(code)
    while i < n:
        c = code[i]
        nxt = code[i + 1] if i + 1 < n else ""
        if c == "/" and nxt == "/":
            i += 2
            while i < n and code[i] != "\n":
                i += 1
            continue
        if c == "/" and nxt == "*":
            i += 2
            while i + 1 < n and not (code[i] == "*" and code[i + 1] == "/"):
                if code[i] == "\n":
                    out.append("\n")
                i += 1
            i += 2
            continue
        if c in ('"', "'"):
            q = c
            out.append(c)
            i += 1
            while i < n:
                ch = code[i]
                out.append(ch)
                if ch == "\\" and i + 1 < n:
                    i += 1
                    out.append(code[i])
                elif ch == q:
                    i += 1
                    break
                i += 1
            continue
        out.append(c)
        i += 1
    return "".join(out)


def _match_delim(code: str, open_idx: int, open_ch: str, close_ch: str) -> int:
    depth = 0
    i = open_idx
    n = len(code)
    while i < n:
        c = code[i]
        nxt = code[i + 1] if i + 1 < n else ""
        if c == "/" and nxt == "/":
            i += 2
            while i < n and code[i] != "\n":
                i += 1
            continue
        if c == "/" and nxt == "*":
            i += 2
            while i + 1 < n and not (code[i] == "*" and code[i + 1] == "/"):
                i += 1
            i += 2
            continue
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
        if c == open_ch:
            depth += 1
        elif c == close_ch:
            depth -= 1
            if depth == 0:
                return i
        i += 1
    return -1


def extract_function_span(code: str, fn_name: str) -> Optional[Tuple[int, int, int, int]]:
    """Return (sig_start, brace_open, brace_close, end) for the C++ definition of fn_name."""
    pat = re.compile(rf"\b{re.escape(fn_name)}\s*\(")
    for m in pat.finditer(code):
        # Skip matches inside comments or lines starting with //
        line_start = code.rfind("\n", 0, m.start()) + 1
        prefix = code[line_start:m.start()]
        if "//" in prefix:
            continue
        # Reject call-sites (preceded by '.', '->', '::' as call, '=', 'return', '(', ',', '&&', '||', '!')
        p_strip = prefix.rstrip()
        if p_strip.endswith((".", "->", "=", "(", ",", "!", "&", "|", "?", ":")):
            continue
        if re.search(r"\b(?:return|if|while|for|switch|else)\s*$", p_strip):
            continue
        lp = m.end() - 1
        rp = _match_delim(code, lp, "(", ")")
        if rp < 0:
            continue
        # Walk past qualifiers: const, noexcept, override, -> ret_type, trailing attrs
        j = rp + 1
        while j < len(code) and code[j] in " \t\r\n":
            j += 1
        while True:
            qm = re.match(r"(?:const|noexcept(?:\([^)]*\))?|override|final)\b", code[j:])
            if qm:
                j += qm.end()
                while j < len(code) and code[j] in " \t\r\n":
                    j += 1
                continue
            if code[j:j + 2] == "->":
                j += 2
                while j < len(code) and code[j] not in "{;":
                    j += 1
                break
            break
        if j < len(code) and code[j] == "{":
            rb = _match_delim(code, j, "{", "}")
            if rb > j:
                return (line_start, j, rb, rb + 1)
    return None


def extract_function_body(code: str, fn_name: str) -> Optional[str]:
    sp = extract_function_span(code, fn_name)
    if sp is None:
        return None
    return code[sp[0]:sp[3]]


def extract_class_body(code: str, class_name: str) -> Optional[str]:
    pat = re.compile(rf"\b(?:class|struct)\s+{re.escape(class_name)}\b[^{{;]*\{{")
    m = pat.search(code)
    if not m:
        return None
    lb = m.end() - 1
    rb = _match_delim(code, lb, "{", "}")
    if rb < 0:
        return None
    return code[m.start():rb + 1]


def expand_with_local_helpers(code: str, fn_body: str, max_depth: int = 2) -> str:
    """Append bodies of same-file sym_tp2_*/rocm_sym_tp2_* helpers called from fn_body (DRY-friendly)."""
    seen: set[str] = set()
    acc = [fn_body]
    frontier = fn_body
    for _ in range(max_depth):
        next_parts: List[str] = []
        for m in re.finditer(r"\b((?:rocm_)?sym_tp2_\w+)\s*\(", frontier):
            callee = m.group(1)
            if callee in seen:
                continue
            seen.add(callee)
            cbody = extract_function_body(code, callee)
            if cbody and cbody not in acc:
                acc.append(cbody)
                next_parts.append(cbody)
        if not next_parts:
            break
        frontier = "\n".join(next_parts)
    return "\n".join(acc)


def find_env_parser_fn(srcs: Sequence[Tuple[str, str]], env_name: str) -> Optional[Tuple[str, str]]:
    """Locate the C++ function parsing `env_name` (supports musa_sym_tp2.{hpp,hip} or seams.cpp)."""
    for fname, text in srcs:
        if env_name not in text:
            continue
        # 1. Explicit parse function referencing env_name by name
        for m in re.finditer(r"\b(\w*par_graph_launch\w*)\s*\(", text):
            fn_name = m.group(1)
            body = extract_function_body(text, fn_name)
            if body and env_name in body:
                full = expand_with_local_helpers(text, body)
                if "abort" in full:
                    return fname, full
        # 2. Any function taking const char* mentioning env_name & abort
        for m in re.finditer(r"\b([A-Za-z_]\w*)\s*\(\s*const\s+char\s*\*", text):
            fn_name = m.group(1)
            body = extract_function_body(text, fn_name)
            if body and env_name in body:
                full = expand_with_local_helpers(text, body)
                if "abort" in full:
                    return fname, full
        # 3. Any zero-arg function mentioning env_name (may call a shared parse helper)
        for m in re.finditer(r"\b((?:rocm_)?sym_tp2_\w+)\s*\(\s*\)", text):
            fn_name = m.group(1)
            body = extract_function_body(text, fn_name)
            if body and env_name in body:
                full = expand_with_local_helpers(text, body)
                if "abort" in full:
                    return fname, full
    return None


# =============================================================================
# Auditors (R1..R4) — pure functions on source strings for golden + mutant tests
# =============================================================================

def audit_r1_seams(seams_src: str) -> List[Finding]:
    findings: List[Finding] = []
    expanded: Dict[str, str] = {}
    for mode, macros in MODES.items():
        text, pp_f = preprocess_mode(seams_src, macros, f"seams.cpp[{mode}]")
        findings.extend(pp_f)
        expanded[mode] = text

    # Check both HIP_CXX_HOST and MUSA_DEVICE where sym_tp2_window_pair & capture live
    for mode in ("HIP_CXX_HOST", "MUSA_DEVICE"):
        code = strip_cpp_comments(expanded[mode])

        win_body = extract_function_body(code, "sym_tp2_window_pair")
        if not win_body:
            findings.append(Finding("R1_WINDOW_FN_MISSING", f"seams.cpp[{mode}]", "sym_tp2_window_pair missing"))
        else:
            win_eff = expand_with_local_helpers(code, win_body)
            if re.search(r"\(\s*1u?\s*<<\s*\(\s*t\s*-\s*1\s*\)\s*\)\s*-\s*1u?", win_eff):
                findings.append(Finding(
                    "R1_WINDOW_HARDCODED_SBITS",
                    f"seams.cpp[{mode}]",
                    "sym_tp2_window_pair still hardcodes ((1u << (t - 1)) - 1u) causing OOB snap_ write for t >= 5",
                ))
            if not re.search(r"\be0\s*->\s*snap_tokens\s*\(\s*t\s*\)", win_eff):
                findings.append(Finding(
                    "R1_WINDOW_SNAP_TOKENS_CALL",
                    f"seams.cpp[{mode}]",
                    "sym_tp2_window_pair must compute sbits via e0->snap_tokens(t)",
                ))
            has_snap_places = (
                "e0->snap_places_" in win_eff and "e1->snap_places_" in win_eff
            )
            has_popcount_bound = bool(
                re.search(r"popcount\s*\(\s*\w+\s*\)", win_eff)
                and "snap_places_" in win_eff
            )
            if not (has_snap_places and has_popcount_bound):
                findings.append(Finding(
                    "R1_WINDOW_SNAP_PLACES_GUARD",
                    f"seams.cpp[{mode}]",
                    "sym_tp2_window_pair must guard rec_n_>0 && snap_ against snap_places_<=0 and popcount(sbits) > min(e0->snap_places_, e1->snap_places_)",
                ))

        cap_body = extract_function_body(code, "sym_tp2_capture_graph_only")
        if not cap_body:
            findings.append(Finding("R1_CAPTURE_FN_MISSING", f"seams.cpp[{mode}]", "sym_tp2_capture_graph_only missing"))
        else:
            m_cached = re.search(r"\bcached\s*=\s*exec\s*;", cap_body)
            m_rec = re.search(r"\be\s*->\s*recorded_\s*=\s*true\s*;", cap_body)
            if not m_rec:
                findings.append(Finding(
                    "R1_CAPTURE_RECORDED_FLAG",
                    f"seams.cpp[{mode}]",
                    "sym_tp2_capture_graph_only must set e->recorded_ = true after successful graph instantiation",
                ))
            elif m_cached and m_rec.start() < m_cached.start():
                findings.append(Finding(
                    "R1_CAPTURE_RECORDED_ORDER",
                    f"seams.cpp[{mode}]",
                    "e->recorded_ = true must be set AFTER cached = exec (not before instantiation succeeds)",
                ))
    return findings


def audit_r2_tp2_and_seams(sym_hip_src: str, sym_hpp_src: str, seams_src: str) -> List[Finding]:
    findings: List[Finding] = []
    hip_exp: Dict[str, str] = {}
    seams_exp: Dict[str, str] = {}
    hpp_exp: Dict[str, str] = {}
    for mode, macros in MODES.items():
        t1, f1 = preprocess_mode(sym_hip_src, macros, f"musa_sym_tp2.hip[{mode}]")
        t2, f2 = preprocess_mode(seams_src, macros, f"seams.cpp[{mode}]")
        t3, f3 = preprocess_mode(sym_hpp_src, macros, f"musa_sym_tp2.hpp[{mode}]")
        findings.extend(f1 + f2 + f3)
        hip_exp[mode] = strip_cpp_comments(t1)
        seams_exp[mode] = strip_cpp_comments(t2)
        hpp_exp[mode] = strip_cpp_comments(t3)

    # 1. HIP 1-CTA default cap: 1->8, 0->1, unset(-1)->3 (supports ternary or if/else)
    for mode in ("HIP_DEVICE", "HIP_CXX_HOST"):
        cap_fn = extract_function_body(hip_exp[mode], "sym_tp2_rocm_ar_fp16_1cta_max_rows")
        cap_ok = bool(cap_fn) and (
            bool(re.search(r"\(\s*\w+\s*==\s*1\s*\)\s*\?\s*8\s*:\s*\(\s*\w+\s*==\s*0\s*\?\s*1\s*:\s*3\s*\)", cap_fn))
            or (
                bool(re.search(r"==\s*1\b[^;]*\b8\b", cap_fn))
                and bool(re.search(r"==\s*0\b[^;]*\b1\b", cap_fn))
                and bool(re.search(r"\breturn\s+3\s*;", cap_fn))
            )
        )
        if not cap_ok:
            findings.append(Finding(
                "R2_AR_1CTA_DEFAULT_CAP_3",
                f"musa_sym_tp2.hip[{mode}]",
                "sym_tp2_rocm_ar_fp16_1cta_max_rows must map tri-state: 1->8, 0->1, unset(-1)->3",
            ))

    # 2. SymTp2PeerWorker bounded short-spin + cv fallback + exception propagation
    pw = extract_class_body(hip_exp["HIP_CXX_HOST"], "SymTp2PeerWorker")
    if not pw:
        findings.append(Finding("R2_PEERWORKER_MISSING", "musa_sym_tp2.hip", "SymTp2PeerWorker class missing"))
    else:
        has_atomic = bool(re.search(r"\bstd::atomic\s*<", pw))
        has_spin_loop = bool(re.search(r"(?:for|while)\s*\([^)]*(?:<|<=|--)[^)]*\)", pw)) and bool(
            re.search(r"(?:_mm_pause|__builtin_ia32_pause|sched_yield|this_thread::yield|cpu_relax|\"pause\")", pw)
        )
        has_cv_wait = "cv_.wait" in pw and "cv_done_.wait" in pw
        has_rethrow = "std::rethrow_exception(ex0)" in pw and "std::rethrow_exception(ex1)" in pw
        if not has_atomic:
            findings.append(Finding("R2_PEERWORKER_ATOMIC_SPIN", "musa_sym_tp2.hip", "SymTp2PeerWorker missing std::atomic state for low-latency wake"))
        if not has_spin_loop:
            findings.append(Finding("R2_PEERWORKER_BOUNDED_SPIN", "musa_sym_tp2.hip", "SymTp2PeerWorker missing bounded spin-pause/yield loop before cv fallback"))
        if not has_cv_wait:
            findings.append(Finding("R2_PEERWORKER_CV_FALLBACK", "musa_sym_tp2.hip", "SymTp2PeerWorker must retain cv_.wait and cv_done_.wait idle sleep fallback"))
        if not has_rethrow:
            findings.append(Finding("R2_PEERWORKER_EXCEPTION_PROPAGATION", "musa_sym_tp2.hip", "SymTp2PeerWorker must preserve ex0/ex1 std::rethrow_exception"))

    # 3. HERD_ROCM_SYM_TP2_PAR_GRAPH_LAUNCH fail-closed parser
    env_hit = find_env_parser_fn(
        [("musa_sym_tp2.hpp", hpp_exp["HIP_CXX_HOST"]),
         ("musa_sym_tp2.hip", hip_exp["HIP_CXX_HOST"]),
         ("seams.cpp", seams_exp["HIP_CXX_HOST"])],
        "HERD_ROCM_SYM_TP2_PAR_GRAPH_LAUNCH",
    )
    if env_hit is None:
        findings.append(Finding(
            "R2_PAR_GRAPH_ENV_PARSER",
            "musa_sym_tp2/seams",
            "Missing fail-closed parser for HERD_ROCM_SYM_TP2_PAR_GRAPH_LAUNCH with std::abort()",
        ))
    else:
        _, pbody = env_hit
        if "FATAL" not in pbody or "std::abort" not in pbody:
            findings.append(Finding(
                "R2_PAR_GRAPH_ENV_FAILCLOSED",
                env_hit[0],
                "HERD_ROCM_SYM_TP2_PAR_GRAPH_LAUNCH parser must print FATAL and std::abort()",
            ))

    # 4. DRY sym_tp2_launch_graph_pair in seams.cpp (HIP parallel w/ serial fallback, MUSA serial)
    hip_seams = seams_exp["HIP_CXX_HOST"]
    musa_seams = seams_exp["MUSA_DEVICE"]
    lgp_hip = extract_function_body(hip_seams, "sym_tp2_launch_graph_pair")
    if not lgp_hip:
        findings.append(Finding("R2_DRY_LAUNCH_GRAPH_PAIR", "seams.cpp[HIP]", "Missing DRY helper sym_tp2_launch_graph_pair"))
    else:
        if "sym_tp2_run_parallel_with_gpu1" not in lgp_hip:
            findings.append(Finding("R2_PAR_GRAPH_LAUNCH_PARALLEL", "seams.cpp[HIP]", "sym_tp2_launch_graph_pair must invoke sym_tp2_run_parallel_with_gpu1 under HIP"))
        if "par_graph_launch" not in lgp_hip.lower():
            findings.append(Finding("R2_PAR_GRAPH_LAUNCH_TOGGLE", "seams.cpp[HIP]", "sym_tp2_launch_graph_pair must respect HERD_ROCM_SYM_TP2_PAR_GRAPH_LAUNCH toggle"))
        # Must also have serial fallback path when toggle is 0 (either 4 explicit calls or lambda reuse across both branches)
        glaunch_cnt = len(re.findall(r"\bcudaGraphLaunch\s*\(", lgp_hip))
        par_idx = lgp_hip.find("sym_tp2_run_parallel_with_gpu1")
        has_serial_after = par_idx >= 0 and (
            glaunch_cnt >= 4
            or (glaunch_cnt >= 2 and bool(re.search(r"cudaSetDevice\s*\(\s*1\s*\)|launch", lgp_hip[par_idx:])))
        )
        if not has_serial_after:
            findings.append(Finding(
                "R2_PAR_GRAPH_LAUNCH_SERIAL_FALLBACK",
                "seams.cpp[HIP]",
                "sym_tp2_launch_graph_pair must contain both parallel and serial fallback cudaGraphLaunch paths",
            ))

    lgp_musa = extract_function_body(musa_seams, "sym_tp2_launch_graph_pair")
    if lgp_musa and "sym_tp2_run_parallel_with_gpu1" in lgp_musa:
        findings.append(Finding(
            "R2_MUSA_GRAPH_LAUNCH_REGRESSION",
            "seams.cpp[MUSA]",
            "sym_tp2_launch_graph_pair must stay serial under MUSA_DEVICE (no parallel thread leak)",
        ))

    for caller in ("sym_tp2_run_rows_pair", "sym_tp2_draft_batch_pair", "sym_tp2_window_pair"):
        cbody = extract_function_body(hip_seams, caller)
        if not cbody:
            findings.append(Finding("R2_CALLER_MISSING", "seams.cpp[HIP]", f"{caller} missing"))
        elif "sym_tp2_launch_graph_pair(" not in cbody:
            findings.append(Finding(
                "R2_CALLER_NOT_USING_DRY_PAIR",
                "seams.cpp[HIP]",
                f"{caller} must launch dual-GPU graphs through DRY sym_tp2_launch_graph_pair()",
            ))
        elif "cudaGraphLaunch(" in cbody:
            # Intentional parallel-worker fusion: stage_inputs* + cudaGraphLaunch inside sym_tp2_run_parallel_with_gpu1()
            # avoids a host join barrier between H2D and graph launch.
            if "sym_tp2_run_parallel_with_gpu1(" not in cbody:
                findings.append(Finding(
                    "R2_CALLER_DUPLICATE_GRAPH_LAUNCH",
                    "seams.cpp[HIP]",
                    f"{caller} still contains raw cudaGraphLaunch() instead of DRY sym_tp2_launch_graph_pair()",
                ))

    return findings


def audit_r3_keep_and_pinned(seams_src: str) -> List[Finding]:
    findings: List[Finding] = []
    exp: Dict[str, str] = {}
    for mode, macros in MODES.items():
        t, f = preprocess_mode(seams_src, macros, f"seams.cpp[{mode}]")
        findings.extend(f)
        exp[mode] = strip_cpp_comments(t)

    hip_s = exp["HIP_CXX_HOST"]
    musa_s = exp["MUSA_DEVICE"]
    cuda_s = exp["CUDA_CXX_HOST"]

    # 1. Seam registration isolation: HIP registers Engine::keep -> rocm_sym_tp2_keep; MUSA/CUDA zero leak
    keep_sym = "_ZN6strata4poly6Engine4keepEi"
    if not re.search(rf'"{re.escape(keep_sym)}"[^\n]*rocm_sym_tp2_keep', hip_s):
        findings.append(Finding(
            "R3_KEEP_SEAM_REGISTER",
            "seams.cpp[HIP]",
            f"register_seams() under HIP must hook {keep_sym} -> rocm_sym_tp2_keep",
        ))
    for non_hip, txt in (("MUSA_DEVICE", musa_s), ("CUDA_CXX_HOST", cuda_s)):
        if "rocm_sym_tp2_keep" in txt:
            findings.append(Finding(
                "R3_KEEP_NONHIP_LEAK",
                f"seams.cpp[{non_hip}]",
                f"rocm_sym_tp2_keep leaked into {non_hip}",
            ))

    # 2. rocm_sym_tp2_keep behavioral contract (penetrates DRY local helpers)
    kbody_raw = extract_function_body(hip_s, "rocm_sym_tp2_keep")
    if not kbody_raw:
        findings.append(Finding("R3_KEEP_FN_MISSING", "seams.cpp[HIP]", "rocm_sym_tp2_keep function missing"))
    else:
        kbody = expand_with_local_helpers(hip_s, kbody_raw)
        if "original_sym_keep" not in kbody or "sym_tp2_can_take_pair" not in kbody:
            findings.append(Finding(
                "R3_KEEP_FALLBACK_GUARD",
                "seams.cpp[HIP]",
                "rocm_sym_tp2_keep must validate sym_tp2_can_take_pair/env/win_ and fallback to original_sym_keep",
            ))
        if "sym_tp2_run_parallel_with_gpu1" not in kbody:
            findings.append(Finding(
                "R3_KEEP_PARALLEL_EXEC",
                "seams.cpp[HIP]",
                "rocm_sym_tp2_keep must run GPU0 & GPU1 commit/restore via sym_tp2_run_parallel_with_gpu1",
            ))
        if "snap_tokens" not in kbody or "on_keep_truncate" not in kbody:
            findings.append(Finding(
                "R3_KEEP_SNAP_RESTORE",
                "seams.cpp[HIP]",
                "rocm_sym_tp2_keep must handle n < win_ via snap_tokens + snap_ D2D restore + on_keep_truncate",
            ))
        # Sparse replay deadlock prevention: NEVER call serial eng->run(...)! Must use sym_tp2_run_rows_pair.
        if re.search(r"->\s*run\s*\(", kbody):
            findings.append(Finding(
                "R3_KEEP_SERIAL_RUN_DEADLOCK",
                "seams.cpp[HIP]",
                "rocm_sym_tp2_keep must NEVER call serial single-GPU ->run() on sparse replay (BAR2 deadlock!)",
            ))
        if "sym_tp2_run_rows_pair" not in kbody or "on_keep_replay" not in kbody:
            findings.append(Finding(
                "R3_KEEP_SPARSE_REPLAY_PAIR",
                "seams.cpp[HIP]",
                "rocm_sym_tp2_keep must support sparse from < n replay via dual-GPU sym_tp2_run_rows_pair + on_keep_replay",
            ))
        # Batched blk.40 commit + fallback draft_rows (verify real attn_store binding & call in keep scope)
        kbody_exp = expand_with_local_helpers(hip_s, kbody)
        has_attn_store_call = (
            "herd_q4_attn_store_rows" in kbody_exp
            and bool(re.search(r"\b(?:herd_q4_attn_store_rows|\w*attn_store\w*)\s*\(", kbody_exp))
        )
        if not has_attn_store_call:
            findings.append(Finding("R3_KEEP_BATCH_ATTN_STORE", "seams.cpp[HIP]", "rocm_sym_tp2_keep must invoke herd_q4_attn_store_rows (directly or via dlsym fn ptr)"))
        for req_tok, rule_id in (
            ("sym_tp2_mtp_eh_concat_ptrs", "R3_KEEP_BATCH_EH_CONCAT"),
            ("ev_hr_", "R3_KEEP_BATCH_PINNED_EV"),
            ("draft_rows(", "R3_KEEP_DRAFT_ROWS_FALLBACK"),
        ):
            if req_tok not in kbody:
                findings.append(Finding(rule_id, "seams.cpp[HIP]", f"rocm_sym_tp2_keep missing {req_tok}"))

        # Critical bug trap: copy2(hn_ + n*dh, hn_, ...) & ahead_pos_ = -1 MUST execute even when first == n (m_dr == 0)!
        if not re.search(r"copy2\s*\([^;]*hn_\s*\+[^;]*n[^;]*,\s*[^;]*hn_", kbody):
            findings.append(Finding(
                "R3_KEEP_HN_ADVANCE_COPY2",
                "seams.cpp[HIP]",
                "rocm_sym_tp2_keep must advance hn_ via copy2(hn_ + n * dh, hn_, ...)",
            ))
        else:
            for cm in re.finditer(r"copy2\s*\([^;]*hn_\s*\+[^;]*n[^;]*,\s*[^;]*hn_", kbody):
                before = kbody[:cm.start()]
                unclosed: List[int] = []
                for idx, ch in enumerate(before):
                    if ch == "{":
                        unclosed.append(idx)
                    elif ch == "}" and unclosed:
                        unclosed.pop()
                trapped_in_mdr = False
                for b_idx in unclosed:
                    hdr = before[max(0, b_idx - 160):b_idx]
                    if re.search(r"\bif\s*\([^)]*(?:m_dr\s*>\s*0|first\s*<\s*n)[^)]*\)\s*$", hdr):
                        trapped_in_mdr = True
                        break
                if trapped_in_mdr:
                    findings.append(Finding(
                        "R3_KEEP_HN_ADVANCE_TRAPPED_IN_MDR",
                        "seams.cpp[HIP]",
                        "copy2(hn_ + n*dh, hn_) must NOT be gated by m_dr > 0 / first < n (breaks hn_ when first == n!)",
                    ))

        if "ahead_pos_" not in kbody_raw or not re.search(r"ahead_pos_\s*=\s*-1\s*;", kbody_raw):
            findings.append(Finding("R3_KEEP_AHEAD_POS_RESET", "seams.cpp[HIP]", "rocm_sym_tp2_keep must clear ahead_pos_ = -1"))
        if "on_keep(" not in kbody or "on_after_keep(" not in kbody or not re.search(r"win_\s*=\s*0\s*;", kbody):
            findings.append(Finding(
                "R3_KEEP_COMMIT_STATE_UPDATE",
                "seams.cpp[HIP]",
                "rocm_sym_tp2_keep must update on_keep, on_after_keep, pos_ += n, stats_.tokens += n, and win_ = 0",
            ))
        if re.search(r"\be1\s*->\s*keep\s*\(|\bnext_\s*->\s*keep\s*\(", kbody):
            findings.append(Finding(
                "R3_KEEP_DOUBLE_COMMIT_NEXT",
                "seams.cpp[HIP]",
                "rocm_sym_tp2_keep must not recurse into e1->keep/next_->keep after parallel GPU0+GPU1 commit",
            ))

    # 3. Pinned staging in sym_tp2_window_pair & sym_tp2_draft_batch_pair (penetrates DRY local helpers)
    for fn_name in ("sym_tp2_window_pair", "sym_tp2_draft_batch_pair"):
        fbody_raw = extract_function_body(hip_s, fn_name)
        if not fbody_raw:
            findings.append(Finding("R3_STAGING_FN_MISSING", "seams.cpp[HIP]", f"{fn_name} missing"))
            continue
        fbody = expand_with_local_helpers(hip_s, fbody_raw)
        has_pinned = "h_r_" in fbody and "h_at_" in fbody and "ev_hr_" in fbody
        has_ev_sync = "cudaEventSynchronize" in fbody and "cudaEventRecord" in fbody
        has_vec_fallback = "std::vector<float>" in fbody
        if not (has_pinned and has_ev_sync):
            findings.append(Finding(
                "R3_PINNED_STAGING",
                "seams.cpp[HIP]",
                f"{fn_name} must reuse pinned h_r_/h_at_ with ev_hr_ cudaEventSynchronize/cudaEventRecord under HIP",
            ))
        if not has_vec_fallback:
            findings.append(Finding(
                "R3_PINNED_STAGING_FALLBACK",
                "seams.cpp[HIP]",
                f"{fn_name} must keep std::vector<float> fallback when pinned capacity/pointers are insufficient",
            ))

    return findings


def audit_r4_swizzle_and_vgpr_sources(qsa_src: str, gdn_src: str) -> List[Finding]:
    findings: List[Finding] = []
    qsa_exp: Dict[str, str] = {}
    gdn_exp: Dict[str, str] = {}
    for mode, macros in MODES.items():
        tq, fq = preprocess_mode(qsa_src, macros, f"qsa_fp16_musa.hip[{mode}]")
        tg, fg = preprocess_mode(gdn_src, macros, f"gdn_leap.hip[{mode}]")
        findings.extend(fq + fg)
        qsa_exp[mode] = strip_cpp_comments(tq)
        gdn_exp[mode] = strip_cpp_comments(tg)

    # 1. QSA: all 7 fp16_hip_* helpers must use __builtin_amdgcn_ds_swizzle under HIP_DEVICE; 0 raw __shfl_xor
    qsa_hd = qsa_exp["HIP_DEVICE"]
    if "__builtin_amdgcn_ds_swizzle" not in qsa_hd:
        findings.append(Finding(
            "R4_QSA_DS_SWIZZLE_MISSING",
            "qsa_fp16_musa.hip[HIP_DEVICE]",
            "qsa_fp16_musa.hip must use __builtin_amdgcn_ds_swizzle under HIP_DEVICE",
        ))
    qsa_helpers = (
        "fp16_hip_wave32_sum",
        "fp16_hip_wave32_max",
        "fp16_hip_wave32_sum_u32",
        "fp16_hip_sub16_sum",
        "fp16_hip_sub16_max",
        "fp16_hip_sub8_max",
        "fp16_hip_sub8_sum_u32",
    )
    for hname in qsa_helpers:
        hb = extract_function_body(qsa_hd, hname)
        if not hb:
            findings.append(Finding("R4_QSA_HELPER_MISSING", "qsa_fp16_musa.hip[HIP_DEVICE]", f"{hname} missing"))
        elif "__shfl_xor(" in hb:
            findings.append(Finding(
                "R4_QSA_RAW_SHFL_XOR",
                "qsa_fp16_musa.hip[HIP_DEVICE]",
                f"{hname} still calls raw __shfl_xor() instead of ds_swizzle helper",
            ))

    for non_hip in ("MUSA_DEVICE", "CUDA_CXX_HOST"):
        if "__builtin_amdgcn_ds_swizzle" in qsa_exp[non_hip]:
            findings.append(Finding(
                "R4_QSA_NONHIP_SWIZZLE_LEAK",
                f"qsa_fp16_musa.hip[{non_hip}]",
                f"__builtin_amdgcn_ds_swizzle leaked into {non_hip}",
            ))

    # 2. GDN: leap_shfl_xor32 (directly or via DRY helper leap_ds_swizzle_xor32_u32) uses __builtin_amdgcn_ds_swizzle under HIP_DEVICE
    gdn_hd = gdn_exp["HIP_DEVICE"]
    gdn_md = gdn_exp["MUSA_DEVICE"]
    lshfl_hd = extract_function_body(gdn_hd, "leap_shfl_xor32") or ""
    lshfl_helper_hd = extract_function_body(gdn_hd, "leap_ds_swizzle_xor32_u32") or ""
    lshfl_scope_hd = lshfl_hd + ("\n" + lshfl_helper_hd if "leap_ds_swizzle_xor32_u32" in lshfl_hd else "")
    if not lshfl_hd or "__builtin_amdgcn_ds_swizzle" not in lshfl_scope_hd:
        findings.append(Finding(
            "R4_GDN_DS_SWIZZLE_MISSING",
            "gdn_leap.hip[HIP_DEVICE]",
            "leap_shfl_xor32 must lower XOR 1/2/4/8/16 to __builtin_amdgcn_ds_swizzle under HIP_DEVICE",
        ))
    # Verify conv_norm_gates_seq_body does not bypass leap_shfl_xor32 with raw __shfl_xor
    conv_body = extract_function_body(gdn_hd, "leap_q4_conv_norm_gates_seq_body")
    if conv_body and "__shfl_xor(" in conv_body:
        findings.append(Finding(
            "R4_GDN_CONV_RAW_SHFL_XOR",
            "gdn_leap.hip[HIP_DEVICE]",
            "leap_q4_conv_norm_gates_seq_body still calls raw __shfl_xor instead of leap_shfl_xor32",
        ))
    if "__builtin_amdgcn_ds_swizzle" in gdn_md:
        findings.append(Finding(
            "R4_GDN_MUSA_SWIZZLE_LEAK",
            "gdn_leap.hip[MUSA_DEVICE]",
            "__builtin_amdgcn_ds_swizzle leaked into MUSA_DEVICE",
        ))

    dot8_hd = extract_function_body(gdn_hd, "raw_fp16_dot8_decay") or ""
    upd8_hd = extract_function_body(gdn_hd, "raw_fp16_update8_dotq") or ""
    if not dot8_hd:
        findings.append(Finding(
            "R4_GDN_DOT8_MISSING",
            "gdn_leap.hip[HIP_DEVICE]",
            "raw_fp16_dot8_decay missing under HIP_DEVICE",
        ))
    # Anti-Goodhart: AMDGCN "+v" CSE barrier may pin `dc` in raw_fp16_dot8_decay OR pin `w` in raw_fp16_update8_dotq
    # (keeping uniform `dc` in SGPR avoids wasting a VGPR on gfx1030).
    has_amdgcn_v_barrier = bool(
        re.search(r'asm\s+volatile\s*\(\s*""\s*:\s*"\+v"\s*\(', dot8_hd + "\n" + upd8_hd)
    )
    if not has_amdgcn_v_barrier:
        findings.append(Finding(
            "R4_GDN_AMDGCN_V_PIN_MISSING",
            "gdn_leap.hip[HIP_DEVICE]",
            'raw_fp16_dot8_decay or raw_fp16_update8_dotq must include AMDGCN asm volatile("" : "+v"(...)) CSE barrier under HIP_DEVICE',
        ))
    if '"+R"' in (dot8_hd + "\n" + upd8_hd):
        findings.append(Finding(
            "R4_GDN_HIP_FORBIDDEN_MTGPU_R_PIN",
            "gdn_leap.hip[HIP_DEVICE]",
            'raw_fp16_dot8_decay/update8_dotq must not expose MTGPU "+R" asm under HIP_DEVICE',
        ))
    dot8_md = extract_function_body(gdn_md, "raw_fp16_dot8_decay")
    if not dot8_md or not re.search(r'asm\s+volatile\s*\(\s*""\s*:\s*"\+R"\s*\(\s*dc\s*\)', dot8_md):
        findings.append(Finding(
            "R4_GDN_MUSA_R_PIN_REGRESSION",
            "gdn_leap.hip[MUSA_DEVICE]",
            'raw_fp16_dot8_decay must preserve MTGPU "+R"(dc) under MUSA_DEVICE',
        ))

    return findings


# =============================================================================
# Mathematical Oracles & Algorithm G Models
# =============================================================================

def upstream_snap_tokens(t: int, snap_places: int) -> int:
    """Exact mirror of upstream Engine::snap_tokens(int t) (engine.cpp:11038)."""
    most = t - 1
    if most <= 0 or snap_places <= 0:
        return 0
    if most <= snap_places:
        return (1 << most) - 1
    bits = 0
    for i in range(snap_places):
        bits |= 1 << (i * most // snap_places)
    return bits


def simulate_window_and_keep(
    t: int,
    rec_n: int,
    snap_places0: int,
    snap_places1: int,
    keep_n: int,
    ahead_hit: bool,
    draft_on: bool,
    batch_commit: bool,
    dlsym_ok: bool,
    *,
    bug_hardcode_sbits: bool = False,
    bug_trap_hn_copy_in_mdr: bool = False,
) -> Dict[str, object]:
    """Contract-derived state-machine oracle for sym_tp2_window_pair + rocm_sym_tp2_keep."""
    assert 2 <= t <= 8
    assert 1 <= keep_n <= t
    min_places = min(snap_places0, snap_places1)
    if rec_n > 0:
        sbits = ((1 << (t - 1)) - 1) if bug_hardcode_sbits else upstream_snap_tokens(t, snap_places0)
        pop = sbits.bit_count()
        if pop > min_places:
            if bug_hardcode_sbits:
                return {"status": "OOB_MEMORY_FAULT", "written_slots": pop, "cap": min_places}
            return {"status": "WINDOW_SAFE_FALLBACK", "written_slots": 0, "cap": min_places}
        if min_places <= 0:
            return {"status": "WINDOW_SAFE_FALLBACK", "written_slots": 0, "cap": min_places}
    else:
        sbits = 0

    # Simulate keep(keep_n)
    needs_restore = (keep_n < t) and (rec_n > 0)
    from_idx = keep_n
    snap_slot = -1
    sparse_replay_len = 0
    if needs_restore:
        left = sbits & ((1 << keep_n) - 1)
        from_idx = left.bit_length()
        snap_slot = left.bit_count() - 1
        assert 0 <= snap_slot < min_places
        if from_idx < keep_n:
            sparse_replay_len = keep_n - from_idx

    first = 1 if ahead_hit else 0
    m_dr = (keep_n - first) if (draft_on and first < keep_n) else 0
    if not draft_on:
        commit_path = "NO_DRAFT"
        hn_advanced = False
    else:
        if m_dr == 0:
            commit_path = "SKIP_BLK40_ONLY_HN_ADVANCE"
        elif batch_commit and dlsym_ok and m_dr <= 8:
            commit_path = "PARALLEL_BATCH_BLK40"
        else:
            commit_path = "PARALLEL_FALLBACK_DRAFT_ROWS"
        hn_advanced = (not bug_trap_hn_copy_in_mdr) or (m_dr > 0)

    return {
        "status": "OK",
        "sbits": sbits,
        "pop": sbits.bit_count(),
        "snap_slot": snap_slot,
        "sparse_replay_len": sparse_replay_len,
        "m_dr": m_dr,
        "commit_path": commit_path,
        "hn_advanced": hn_advanced,
        "ahead_pos_after": -1 if draft_on else 0,
    }


def route_r2_ar_and_graph_oracle(
    is_hip: bool,
    ar_fp16: bool,
    ar_mode: int,
    par_env: Optional[str],
    rows: int,
    graph_ok: bool,
) -> Tuple[str, str]:
    """Contract-derived Algorithm G routing for (AllReduce path, Graph launch path)."""
    if is_hip and par_env not in (None, "", "0", "1"):
        return ("FATAL_ABORT", "FATAL_ABORT")
    if is_hip and ar_fp16:
        max_r = 8 if ar_mode == 1 else (1 if ar_mode == 0 else 3)
        ar_path = "FP16_1CTA" if rows <= max_r else "FP16_MULTICTA"
    else:
        ar_path = "FP32_1CTA" if (ar_mode == 1 and rows <= 8) else "FP32_MULTICTA"

    if not graph_ok:
        launch_path = "EAGER_PARALLEL"
    elif is_hip and par_env != "0":
        launch_path = "PARALLEL_GRAPH_LAUNCH"
    else:
        launch_path = "SERIAL_GRAPH_LAUNCH"
    return (ar_path, launch_path)


def _f32(x: float) -> float:
    return struct.unpack("<f", struct.pack("<f", x))[0]


def sim_ds_swizzle_xor_lane(lanes: Sequence[int], mask: int, offset_bits: int = 0x1F) -> List[int]:
    """Exact AMDGCN ds_swizzle_b32 QDMode / BitMode lane lookup: dst[i] = src[(i & and_m) | or_m ^ xor_m]."""
    and_m = offset_bits & 0x1F
    or_m = (offset_bits >> 5) & 0x1F
    xor_m = mask & 0x1F
    return [lanes[((i & and_m) | or_m) ^ xor_m] for i in range(32)]


def sim_hip_shfl_xor(lanes: Sequence[int], mask: int, width: int) -> List[int]:
    """Exact HIP __shfl_xor(val, mask, width) over 32-lane wave32."""
    out: List[int] = []
    for i in range(32):
        base = (i // width) * width
        sub = i - base
        src = base + ((sub ^ mask) if (sub ^ mask) < width else sub)
        out.append(lanes[src])
    return out


# =============================================================================
# Live gfx1030 ISA compiler & linear O(N) `.amdgpu_metadata` parser
# =============================================================================

@dataclass(frozen=True)
class KernelIsaInfo:
    name: str
    vgpr: int
    sgpr: int
    lds: int
    spill: int
    ds_bpermute: int
    ds_swizzle: int
    flat_load_x4: int
    swizzle_xor_masks: Tuple[int, ...]
    swizzle_malformed: Tuple[str, ...]


def decode_amdgcn_swizzle_offset(offset_tok: str) -> Tuple[Optional[int], bool]:
    """Decode an AMDGPU `ds_swizzle_b32 ... offset:<tok>` operand into (xor_mask_if_pure_xor, is_malformed)."""
    s = offset_tok.strip()
    m_swap = re.fullmatch(r"swizzle\(\s*SWAP\s*,\s*(\d+)\s*\)", s)
    if m_swap:
        k = int(m_swap.group(1))
        return (k, k not in (1, 2, 4, 8, 16))
    m_qp = re.fullmatch(r"swizzle\(\s*QUAD_PERM\s*,\s*\[([^\]]+)\]\s*\)", s)
    if m_qp:
        p = [int(x.strip()) for x in m_qp.group(1).split(",")]
        if len(p) == 4:
            if p == [1, 0, 3, 2]:
                return (1, False)
            if p == [2, 3, 0, 1]:
                return (2, False)
            if p == [3, 2, 1, 0]:
                return (3, False)
        return (None, False)
    m_bm = re.fullmatch(r"swizzle\(\s*BITMODE\s*,\s*(0x[0-9a-fA-F]+|\d+)\s*,\s*(0x[0-9a-fA-F]+|\d+)\s*,\s*(0x[0-9a-fA-F]+|\d+)\s*\)", s)
    if m_bm:
        and_m = int(m_bm.group(1), 0)
        or_m = int(m_bm.group(2), 0)
        xor_m = int(m_bm.group(3), 0)
        if and_m == 0x1F and or_m == 0 and xor_m in (1, 2, 4, 8, 16):
            return (xor_m, False)
        # Missing | 0x1f causes and_m != 0x1f with nonzero xor_m -> silent lane collapse!
        return (None, xor_m != 0 and and_m != 0x1F)
    m_hex = re.fullmatch(r"(0x[0-9a-fA-F]+|\d+)", s)
    if m_hex:
        val = int(m_hex.group(1), 0)
        if (val & 0x8000) == 0:
            and_m = val & 0x1F
            or_m = (val >> 5) & 0x1F
            xor_m = (val >> 10) & 0x1F
            if and_m == 0x1F and or_m == 0 and xor_m in (1, 2, 4, 8, 16):
                return (xor_m, False)
            return (None, xor_m != 0 and and_m != 0x1F)
    return (None, False)


def compile_and_parse_gfx1030(src_path: Path, extra_includes: Sequence[Path]) -> List[KernelIsaInfo]:
    hipcc = shutil.which("hipcc") or "/opt/rocm/bin/hipcc"
    if not Path(hipcc).exists():
        raise unittest.SkipTest("hipcc not available on host")
    with tempfile.TemporaryDirectory(prefix="qa9a_isa_") as td:
        asm_path = Path(td) / (src_path.stem + ".s")
        cmd = [
            hipcc,
            "--offload-arch=gfx1030",
            "-std=c++20",
            "-O3",
            "--cuda-device-only",
            "-S",
            "-DSTRATA_USE_HIP",
            "-D__HIP_PLATFORM_AMD__",
            f"-I{HIP_COMPAT}",
        ]
        for inc in extra_includes:
            cmd.append(f"-I{inc}")
        cmd.extend([str(src_path), "-o", str(asm_path)])
        proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=180)
        if proc.returncode != 0:
            raise AssertionError(f"hipcc -S failed for {src_path.name}:\n{proc.stderr[-2000:]}")
        asm = asm_path.read_text(encoding="utf-8", errors="replace")

    meta_idx = asm.find("amdhsa.kernels:")
    if meta_idx < 0:
        raise AssertionError(f"No amdhsa.kernels metadata found in {src_path.name} assembly")
    meta = asm[meta_idx:]
    infos: List[KernelIsaInfo] = []
    for blk in meta.split("\n  - .args:")[1:]:
        nm_m = re.search(r"\.name:\s+'?([^\s']+)'?", blk)
        if not nm_m:
            continue
        nm = nm_m.group(1)
        vg_m = re.search(r"\.vgpr_count:\s+(\d+)", blk)
        sg_m = re.search(r"\.sgpr_count:\s+(\d+)", blk)
        lds_m = re.search(r"\.group_segment_fixed_size:\s+(\d+)", blk)
        sp_m = re.search(r"\.private_segment_fixed_size:\s+(\d+)", blk)
        pos = asm.find(nm + ":")
        end = asm.find(".Lfunc_end", pos) if pos >= 0 else -1
        body = asm[pos:end] if (pos >= 0 and end > pos) else ""
        xor_masks: List[int] = []
        malformed: List[str] = []
        for sw_m in re.finditer(r"\bds_swizzle_b32\b[^\n]*?\boffset:([^\s;]+)", body):
            tok = sw_m.group(1)
            xm, bad = decode_amdgcn_swizzle_offset(tok)
            if xm is not None and xm not in xor_masks:
                xor_masks.append(xm)
            if bad:
                malformed.append(tok)
        infos.append(KernelIsaInfo(
            name=nm,
            vgpr=int(vg_m.group(1)) if vg_m else -1,
            sgpr=int(sg_m.group(1)) if sg_m else -1,
            lds=int(lds_m.group(1)) if lds_m else -1,
            spill=int(sp_m.group(1)) if sp_m else -1,
            ds_bpermute=len(re.findall(r"\bds_bpermute_b32\b", body)),
            ds_swizzle=len(re.findall(r"\bds_swizzle_b32\b", body)),
            flat_load_x4=len(re.findall(r"\bflat_load_dwordx4\b", body)),
            swizzle_xor_masks=tuple(sorted(xor_masks)),
            swizzle_malformed=tuple(malformed),
        ))
    return infos


# =============================================================================
# Canonical Golden Fixtures (for independent R5 24-mutant self-calibration)
# =============================================================================

GOLDEN_SYM_TP2_HPP = r"""
#pragma once
#include <cstdio>
#include <cstdlib>
inline bool sym_tp2_parse_rocm_par_graph_launch_env_value(const char* v) noexcept {
    if (!v || v[0] == '\0') return true;
    if (v[0] == '1' && v[1] == '\0') return true;
    if (v[0] == '0' && v[1] == '\0') return false;
    std::fprintf(stderr, "[herd-sym-tp2] FATAL: invalid HERD_ROCM_SYM_TP2_PAR_GRAPH_LAUNCH='%s' (expected '0' or '1')\n", v);
    std::abort();
}
"""

GOLDEN_SYM_TP2_HIP = r"""
#include <atomic>
#include <condition_variable>
#include <mutex>
#include <thread>
class SymTp2PeerWorker {
  public:
    void run_parallel(std::function<void()> fn0, std::function<void()> fn1) {
        state_.store(1u, std::memory_order_release);
        cv_.notify_one();
        std::exception_ptr ex0 = nullptr, ex1 = nullptr;
        if (fn0) fn0();
        for (int s = 0; s < 4000; ++s) {
            if (state_.load(std::memory_order_acquire) == 0u) break;
            std::this_thread::yield();
        }
        if (state_.load(std::memory_order_acquire) != 0u) {
            std::unique_lock<std::mutex> lk(mu_);
            cv_done_.wait(lk, [this]() { return state_.load(std::memory_order_acquire) == 0u; });
        }
        if (ex0) std::rethrow_exception(ex0);
        if (ex1) std::rethrow_exception(ex1);
    }
    void run_loop() {
        for (;;) {
            for (int s = 0; s < 4000; ++s) {
                if (state_.load(std::memory_order_acquire) != 0u) break;
                std::this_thread::yield();
            }
            if (state_.load(std::memory_order_acquire) == 0u) {
                std::unique_lock<std::mutex> lk(mu_);
                cv_.wait(lk, [this]() { return state_.load(std::memory_order_acquire) != 0u; });
            }
            state_.store(0u, std::memory_order_release);
            cv_done_.notify_one();
        }
    }
    std::atomic<uint32_t> state_{0u};
    std::mutex mu_;
    std::condition_variable cv_;
    std::condition_variable cv_done_;
};
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
static inline int sym_tp2_rocm_ar_fp16_1cta_max_rows() noexcept {
    const int ar_mode = sym_tp2_ar_1cta_mode();
    return (ar_mode == 1) ? 8 : (ar_mode == 0 ? 1 : 3);
}
#endif
"""

GOLDEN_SEAMS_CPP = r"""
#if defined(HERD_IMMA_REPACK_ENGINE)
template <typename Fn>
cudaGraphExec_t sym_tp2_capture_graph_only(Engine* e, const std::vector<int>& wkey, Fn&& work) {
    cudaGraphExec_t exec = nullptr;
    cached = exec;
    e->graphs_.push_back(exec);
    e->rec_made_[exec] = e->rec_call_;
    e->recorded_ = true;
    return exec;
}

static bool sym_tp2_launch_graph_pair(cudaGraphExec_t ge0, void* st0, cudaGraphExec_t ge1, void* st1) {
#if defined(STRATA_USE_HIP)
    if (sym_tp2_rocm_par_graph_launch_enabled()) {
        cudaError_t l0 = cudaSuccess, l1 = cudaSuccess;
        gm::sym_tp2_run_parallel_with_gpu1(
            [&]() { (void)cudaSetDevice(0); l0 = cudaGraphLaunch(ge0, static_cast<cudaStream_t>(st0)); },
            [&]() { (void)cudaSetDevice(1); l1 = cudaGraphLaunch(ge1, static_cast<cudaStream_t>(st1)); });
        return l0 == cudaSuccess && l1 == cudaSuccess;
    }
#endif
    (void)cudaSetDevice(0);
    const cudaError_t l0 = cudaGraphLaunch(ge0, static_cast<cudaStream_t>(st0));
    (void)cudaSetDevice(1);
    const cudaError_t l1 = cudaGraphLaunch(ge1, static_cast<cudaStream_t>(st1));
    return l0 == cudaSuccess && l1 == cudaSuccess;
}

static bool sym_tp2_run_rows_pair(Engine* e0, Engine* e1) {
    if (ge0 && ge1) {
        if (sym_tp2_launch_graph_pair(ge0, e0->st_, ge1, e1->st_)) ran_graph = true;
    }
    return ran_graph;
}

static bool sym_tp2_draft_batch_pair(Engine* e0, Engine* e1, int m) {
    const bool use_pinned = (e0->h_r_ && e1->h_r_ && e0->h_at_ && e1->h_at_ && m <= e0->rows_);
    std::vector<float> h_emb;
    if (use_pinned) {
        if (e0->ev_hr_) (void)cudaEventSynchronize(e0->ev_hr_);
        (void)cudaMemcpyAsync(e0->cur_, e0->h_r_, 0, cudaMemcpyHostToDevice, st);
        (void)cudaMemcpyAsync(e0->at_, e0->h_at_, 0, cudaMemcpyHostToDevice, st);
        (void)cudaEventRecord(e0->ev_hr_, st);
    } else {
        h_emb.resize(size_t(m));
    }
    if (ge0 && ge1) {
        if (sym_tp2_launch_graph_pair(ge0, e0->st_, ge1, e1->st_)) ran_graph = true;
    }
    return ran_graph;
}

static bool sym_tp2_window_pair(Engine* e0, const int32_t* tokens, int t) {
    Engine* e1 = e0->next_.get();
    const uint32_t sbits = (e0->rec_n_ > 0 && e0->snap_) ? e0->snap_tokens(t) : 0u;
    if (e0->rec_n_ > 0 && e0->snap_) {
        const int min_sp = std::min(e0->snap_places_, e1->snap_places_);
        if (min_sp <= 0 || int(std::popcount(sbits)) > min_sp) return false;
    }
    const bool use_pinned = (e0->h_r_ && e1->h_r_ && e0->h_at_ && e1->h_at_ && t <= e0->rows_);
    std::vector<float> h_emb;
    if (use_pinned) {
        if (e0->ev_hr_) (void)cudaEventSynchronize(e0->ev_hr_);
        (void)cudaMemcpyAsync(e0->cur_, e0->h_r_, 0, cudaMemcpyHostToDevice, st);
        (void)cudaMemcpyAsync(e0->at_, e0->h_at_, 0, cudaMemcpyHostToDevice, st);
        (void)cudaEventRecord(e0->ev_hr_, st);
    } else {
        h_emb.resize(size_t(t));
    }
    if (ge0 && ge1) {
        if (sym_tp2_launch_graph_pair(ge0, e0->st_, ge1, e1->st_)) ran_graph = true;
    }
    return ran_graph;
}
#endif

#if defined(STRATA_USE_HIP)
void rocm_sym_tp2_keep(Engine* e0, int n) {
    if (!gm::sym_tp2_enabled_by_env() || !e0 || !sym_tp2_can_take_pair(e0, 1) || n < 1 || n > e0->win_) {
        original_sym_keep(e0, n);
        return;
    }
    Engine* e1 = e0->next_.get();
    const int win = e0->win_;
    const int64_t pos0 = e0->pos_;
    if (n < win) {
        const unsigned left = e0->snap_tokens(win) & ((1u << n) - 1u);
        const int from = int(std::bit_width(left));
        const int slot = int(std::popcount(left)) - 1;
        gm::sym_tp2_run_parallel_with_gpu1(
            [&]() { e0->on_keep_truncate(pos0 + from, n, win); },
            [&]() { e1->on_keep_truncate(pos0 + from, n, win); });
        if (from < n) {
            e0->on_keep_replay(true);
            e1->on_keep_replay(true);
            (void)sym_tp2_run_rows_pair(e0, e1);
            e0->on_keep_replay(false);
            e1->on_keep_replay(false);
        }
    }
    const int first = (e0->ahead_pos_ == pos0 && e0->win_tok_[0] == e0->ahead_tok_) ? 1 : 0;
    const int m_dr = (e0->draft_ && first < n) ? (n - first) : 0;
    auto keep_one = [&](Engine* eng) {
        if (eng->draft_) {
            if (m_dr > 0 && sym_tp2_rocm_batch_commit_enabled() && herd_q4_attn_store_rows) {
                (void)cudaEventSynchronize(eng->ev_hr_);
                (void)gm::sym_tp2_mtp_eh_concat_ptrs();
                (void)q4_idx_store_pool_seqs();
                (void)herd_q4_attn_store_rows();
                (void)cudaEventRecord(eng->ev_hr_, st);
            } else if (m_dr > 0) {
                eng->draft_rows(eng->win_tok_, first, n);
            }
            copy2(eng->hn_ + size_t(n) * dh, eng->hn_, int(dh), nullptr, nullptr, 0, eng->st_);
            eng->ahead_pos_ = -1;
        }
        eng->on_keep(pos0, n);
        eng->on_after_keep(pos0 + n);
        eng->pos_ += n;
        eng->stats_.tokens += n;
        eng->win_ = 0;
    };
    gm::sym_tp2_run_parallel_with_gpu1([&]() { keep_one(e0); }, [&]() { keep_one(e1); });
}
#endif

int register_seams() {
#if defined(STRATA_USE_HIP)
    const SeamEntry seams[] = {
        {"_ZN6strata4poly6Engine4keepEi", "grouped-moe.rocm-sym-tp2-keep", herd::raw(&rocm_sym_tp2_keep), reinterpret_cast<void**>(&original_sym_keep), Pad::compiler},
    };
#endif
    return 0;
}
"""

GOLDEN_QSA_HIP = r"""
#if defined(__HIP_PLATFORM_AMD__)
__device__ __forceinline__ uint32_t fp16_hip_shfl_xor_u32(uint32_t u, int mask) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN__)
    if (mask == 1)  return static_cast<uint32_t>(__builtin_amdgcn_ds_swizzle(static_cast<int>(u), (1  << 10) | 0x1f));
    if (mask == 2)  return static_cast<uint32_t>(__builtin_amdgcn_ds_swizzle(static_cast<int>(u), (2  << 10) | 0x1f));
    if (mask == 4)  return static_cast<uint32_t>(__builtin_amdgcn_ds_swizzle(static_cast<int>(u), (4  << 10) | 0x1f));
    if (mask == 8)  return static_cast<uint32_t>(__builtin_amdgcn_ds_swizzle(static_cast<int>(u), (8  << 10) | 0x1f));
    if (mask == 16) return static_cast<uint32_t>(__builtin_amdgcn_ds_swizzle(static_cast<int>(u), (16 << 10) | 0x1f));
#endif
    return __shfl_xor(u, mask, 32);
}
__device__ __forceinline__ float fp16_hip_shfl_xor_f32(float v, int mask) {
    uint32_t u = 0u; __builtin_memcpy(&u, &v, 4);
    u = fp16_hip_shfl_xor_u32(u, mask);
    float out = 0.0f; __builtin_memcpy(&out, &u, 4);
    return out;
}
__device__ __forceinline__ float fp16_hip_wave32_sum(float v) {
    v += fp16_hip_shfl_xor_f32(v, 16); v += fp16_hip_shfl_xor_f32(v, 8);
    v += fp16_hip_shfl_xor_f32(v, 4); v += fp16_hip_shfl_xor_f32(v, 2); v += fp16_hip_shfl_xor_f32(v, 1);
    return v;
}
__device__ __forceinline__ float fp16_hip_wave32_max(float v) {
    v = fmaxf(v, fp16_hip_shfl_xor_f32(v, 16)); v = fmaxf(v, fp16_hip_shfl_xor_f32(v, 8));
    v = fmaxf(v, fp16_hip_shfl_xor_f32(v, 4)); v = fmaxf(v, fp16_hip_shfl_xor_f32(v, 2)); v = fmaxf(v, fp16_hip_shfl_xor_f32(v, 1));
    return v;
}
__device__ __forceinline__ uint32_t fp16_hip_wave32_sum_u32(uint32_t v) {
    v += fp16_hip_shfl_xor_u32(v, 16); v += fp16_hip_shfl_xor_u32(v, 8);
    v += fp16_hip_shfl_xor_u32(v, 4); v += fp16_hip_shfl_xor_u32(v, 2); v += fp16_hip_shfl_xor_u32(v, 1);
    return v;
}
__device__ __forceinline__ float fp16_hip_sub16_sum(float v) {
    v += fp16_hip_shfl_xor_f32(v, 8); v += fp16_hip_shfl_xor_f32(v, 4);
    v += fp16_hip_shfl_xor_f32(v, 2); v += fp16_hip_shfl_xor_f32(v, 1);
    return v;
}
__device__ __forceinline__ float fp16_hip_sub16_max(float v) {
    v = fmaxf(v, fp16_hip_shfl_xor_f32(v, 8)); v = fmaxf(v, fp16_hip_shfl_xor_f32(v, 4));
    v = fmaxf(v, fp16_hip_shfl_xor_f32(v, 2)); v = fmaxf(v, fp16_hip_shfl_xor_f32(v, 1));
    return v;
}
__device__ __forceinline__ float fp16_hip_sub8_max(float v) {
    v = fmaxf(v, fp16_hip_shfl_xor_f32(v, 4)); v = fmaxf(v, fp16_hip_shfl_xor_f32(v, 2)); v = fmaxf(v, fp16_hip_shfl_xor_f32(v, 1));
    return v;
}
__device__ __forceinline__ uint32_t fp16_hip_sub8_sum_u32(uint32_t v) {
    v += fp16_hip_shfl_xor_u32(v, 4); v += fp16_hip_shfl_xor_u32(v, 2); v += fp16_hip_shfl_xor_u32(v, 1);
    return v;
}
#endif
"""

GOLDEN_GDN_HIP = r"""
__device__ __forceinline__ float leap_shfl_xor32(float v, int offset) {
#if defined(__CUDACC__)
    return __shfl_xor_sync(0xffffffffu, v, offset);
#elif defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN__)
    uint32_t u = 0u; __builtin_memcpy(&u, &v, 4);
    if (offset == 1)  u = static_cast<uint32_t>(__builtin_amdgcn_ds_swizzle(static_cast<int>(u), (1  << 10) | 0x1f));
    else if (offset == 2)  u = static_cast<uint32_t>(__builtin_amdgcn_ds_swizzle(static_cast<int>(u), (2  << 10) | 0x1f));
    else if (offset == 4)  u = static_cast<uint32_t>(__builtin_amdgcn_ds_swizzle(static_cast<int>(u), (4  << 10) | 0x1f));
    else if (offset == 8)  u = static_cast<uint32_t>(__builtin_amdgcn_ds_swizzle(static_cast<int>(u), (8  << 10) | 0x1f));
    else if (offset == 16) u = static_cast<uint32_t>(__builtin_amdgcn_ds_swizzle(static_cast<int>(u), (16 << 10) | 0x1f));
    else return __shfl_xor(v, offset, 32);
    float out = 0.0f; __builtin_memcpy(&out, &u, 4);
    return out;
#else
    return __shfl_xor(v, offset, 32);
#endif
}
__device__ __forceinline__ float raw_fp16_dot8_decay(uint4 w, float dc, const float* __restrict__ k8) {
#if defined(__MUSA_ARCH__)
    asm volatile("" : "+R"(dc));
#elif defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN__)
    asm volatile("" : "+v"(dc));
#endif
    return dc;
}
__device__ __forceinline__ void leap_q4_conv_norm_gates_seq_body(float& q) {
    q += leap_shfl_xor32(q, 16);
}
"""


def _sub_once(pattern: str, repl: str, flags: int = 0) -> Callable[[str], str]:
    rx = re.compile(pattern, flags)

    def _fn(src: str) -> str:
        new, cnt = rx.subn(repl, src, count=1)
        if cnt != 1:
            raise AssertionError(f"Mutant regex matched {cnt} times (expected 1): {pattern}")
        return new

    return _fn


def _sub_all(pattern: str, repl: str, flags: int = 0) -> Callable[[str], str]:
    rx = re.compile(pattern, flags)

    def _fn(src: str) -> str:
        new, cnt = rx.subn(repl, src)
        if cnt < 1:
            raise AssertionError(f"Mutant regex matched 0 times: {pattern}")
        return new

    return _fn


def _mutate_in_fn(fn_name: str, pattern: str, repl: str, flags: int = 0, count: int = 1) -> Callable[[str], str]:
    rx = re.compile(pattern, flags)

    def _fn(src: str) -> str:
        sp = extract_function_span(src, fn_name)
        if sp is None:
            raise AssertionError(f"Function {fn_name} not found for mutation")
        body = src[sp[0]:sp[3]]
        new_body, cnt = rx.subn(repl, body, count=count)
        if cnt < 1 or (count == 1 and cnt != 1):
            raise AssertionError(f"Mutant regex in {fn_name} matched {cnt} times: {pattern}")
        return src[:sp[0]] + new_body + src[sp[3]:]

    return _fn


def _build_24_mutants() -> List[Tuple[str, str, Callable[[str], str], str]]:
    """Return 24 targeted single-fault adversarial mutants: (id, target_key, mutator, expected_rule_prefix)."""
    return [
        # R1 (4 mutants)
        ("M01_HARDCODE_WINDOW_SBITS", "seams",
         _mutate_in_fn("sym_tp2_window_pair", r"e0\s*->\s*snap_tokens\s*\(\s*t\s*\)", "((1u << (t - 1)) - 1u)"),
         "R1_WINDOW_HARDCODED_SBITS"),
        ("M02_DROP_SNAP_PLACES_GUARD", "seams",
         _mutate_in_fn("sym_tp2_window_pair", r"popcount\s*\(\s*sbits\s*\)", "0 /* dropped popcount */", count=0),
         "R1_WINDOW_SNAP_PLACES_GUARD"),
        ("M03_DROP_CAPTURE_RECORDED_FLAG", "seams",
         _mutate_in_fn("sym_tp2_capture_graph_only", r"e\s*->\s*recorded_\s*=\s*true\s*;", "/* dropped recorded_ */"),
         "R1_CAPTURE_RECORDED_FLAG"),
        ("M04_RECORDED_BEFORE_CACHED", "seams",
         _mutate_in_fn("sym_tp2_capture_graph_only",
                       r"(cached\s*=\s*exec\s*;)(.*?)(e\s*->\s*recorded_\s*=\s*true\s*;)",
                       r"\3 \1\2", re.S),
         "R1_CAPTURE_RECORDED_ORDER"),

        # R2 (6 mutants)
        ("M05_AR_1CTA_CAP_REVERT_2", "sym_hip",
         _mutate_in_fn("sym_tp2_rocm_ar_fp16_1cta_max_rows", r"\?\s*1\s*:\s*3\s*\)", "? 1 : 2)"),
         "R2_AR_1CTA_DEFAULT_CAP_3"),
        ("M06_PEERWORKER_DROP_SPIN", "sym_hip",
         _sub_all(r"\w*(?:_mm_pause|__builtin_ia32_pause|sched_yield|this_thread::yield|cpu_relax)\s*\(\s*\)",
                  "/* dropped spin */", re.S),
         "R2_PEERWORKER_BOUNDED_SPIN"),
        ("M07_PEERWORKER_DROP_CV_WAIT", "sym_hip",
         _sub_once(r"cv_\.wait\s*\(", "/* dropped cv wait */ cv_noop("),
         "R2_PEERWORKER_CV_FALLBACK"),
        ("M08_PAR_GRAPH_ENV_DROP_ABORT", "sym_hpp_or_hip",
         _sub_once(r"(HERD_ROCM_SYM_TP2_PAR_GRAPH_LAUNCH[^;]*;\s*)std::abort\s*\(\s*\)\s*;",
                   r"\1return false;", re.S),
         "R2_PAR_GRAPH_ENV_"),
        ("M09_DRY_LAUNCH_DROP_PARALLEL", "seams",
         _mutate_in_fn("sym_tp2_launch_graph_pair", r"sym_tp2_run_parallel_with_gpu1", "sym_tp2_serial_noop"),
         "R2_PAR_GRAPH_LAUNCH_PARALLEL"),
        ("M10_WINDOW_BYPASS_DRY_LAUNCH", "seams",
         _mutate_in_fn("sym_tp2_window_pair", r"sym_tp2_launch_graph_pair\s*\([^)]*\)",
                       "(cudaGraphLaunch(ge0, st0) == cudaSuccess)"),
         "R2_CALLER_NOT_USING_DRY_PAIR"),

        # R3 (8 mutants)
        ("M11_UNREGISTER_KEEP_SEAM", "seams",
         _sub_once(r'"_ZN6strata4poly6Engine4keepEi"', '"_ZN6strata4poly6Engine4noopEi"'),
         "R3_KEEP_SEAM_REGISTER"),
        ("M12_KEEP_SERIAL_RUN_DEADLOCK", "seams",
         _mutate_in_fn("rocm_sym_tp2_keep", r"sym_tp2_run_rows_pair\s*\(", "e0->run("),
         "R3_KEEP_SERIAL_RUN_DEADLOCK"),
        ("M13_KEEP_DROP_BATCH_ATTN_STORE", "seams",
         _mutate_in_fn("rocm_sym_tp2_keep", r"herd_q4_attn_store_rows", "noop_batch_commit_stub", count=0),
         "R3_KEEP_BATCH_ATTN_STORE"),
        ("M14_KEEP_DROP_HN_COPY2", "seams",
         _mutate_in_fn("rocm_sym_tp2_keep", r"copy2\s*\([^;]*hn_\s*\+[^;]*n[^;]*,\s*[^;]*hn_[^;]*;",
                       "/* dropped hn_ advance */"),
         "R3_KEEP_HN_ADVANCE_COPY2"),
        ("M15_KEEP_TRAP_HN_COPY2_IN_MDR", "seams",
         _mutate_in_fn("rocm_sym_tp2_keep", r"(copy2\s*\([^;]*hn_\s*\+[^;]*n[^;]*,\s*[^;]*hn_[^;]*;)",
                       r"if (m_dr > 0) { \1 }"),
         "R3_KEEP_HN_ADVANCE_TRAPPED_IN_MDR"),
        ("M16_KEEP_DROP_AHEAD_POS_RESET", "seams",
         _mutate_in_fn("rocm_sym_tp2_keep", r"ahead_pos_\s*=\s*-1\s*;", "/* dropped ahead_pos_ */", count=0),
         "R3_KEEP_AHEAD_POS_RESET"),
        ("M17_KEEP_RECURSIVE_NEXT_KEEP", "seams",
         _mutate_in_fn("rocm_sym_tp2_keep", r"win_\s*=\s*0\s*;", "win_ = 0; e1->keep(n);"),
         "R3_KEEP_DOUBLE_COMMIT_NEXT"),
        ("M18_WINDOW_DROP_PINNED_EV", "seams",
         _mutate_in_fn("sym_tp2_window_pair", r"cudaEventSynchronize|sym_tp2_wait_hr_event", "noopEventSync", count=0),
         "R3_PINNED_STAGING"),

        # R4 (6 mutants)
        ("M19_QSA_DROP_DS_SWIZZLE", "qsa",
         _sub_all(r"__builtin_amdgcn_ds_swizzle", "__shfl_xor_bad_stub"),
         "R4_QSA_DS_SWIZZLE_MISSING"),
        ("M20_QSA_RAW_SHFL_IN_SUB8", "qsa",
         _mutate_in_fn("fp16_hip_sub8_max", r"fp16_hip_\w+\s*\(\s*v\s*,\s*4\s*\)", "__shfl_xor(v, 4, 8)"),
         "R4_QSA_RAW_SHFL_XOR"),
        ("M21_GDN_DROP_DS_SWIZZLE", "gdn",
         _sub_all(r"__builtin_amdgcn_ds_swizzle", "__shfl_xor_bad_stub"),
         "R4_GDN_DS_SWIZZLE_MISSING"),
        ("M22_GDN_CONV_RAW_SHFL", "gdn",
         _mutate_in_fn(
             "leap_q4_conv_norm_gates_seq_body",
             r"(?:leap_shfl_xor\w*\s*\(\s*q\s*,\s*(?:16|off)\s*\)|block_sum_128\s*\(\s*act\s*\*\s*act\s*,\s*part\s*\))",
             "__shfl_xor(act, 16, 32)",
             count=0,
         ),
         "R4_GDN_CONV_RAW_SHFL_XOR"),
        ("M23_GDN_DROP_AMDGCN_V_PIN", "gdn",
         _sub_all(r'asm\s+volatile\s*\(\s*""\s*:[^;]*?"\+v"[^;]*?\)\s*;', "/* dropped +v */"),
         "R4_GDN_AMDGCN_V_PIN_MISSING"),
        ("M24_GDN_DROP_MUSA_R_PIN", "gdn",
         _mutate_in_fn("raw_fp16_dot8_decay", r'asm\s+volatile\s*\(\s*""\s*:\s*"\+R"\s*\(\s*dc\s*\)\s*\)\s*;', "/* dropped +R */"),
         "R4_GDN_MUSA_R_PIN_REGRESSION"),
    ]


# =============================================================================
# Test Suite
# =============================================================================

class TestWaveR9ATp2RuntimeAndSwizzle(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.seams_src = SRC_SEAMS.read_text(encoding="utf-8")
        cls.sym_hip_src = SRC_SYM_TP2.read_text(encoding="utf-8")
        cls.sym_hpp_src = SRC_SYM_TP2_HPP.read_text(encoding="utf-8")
        cls.qsa_src = SRC_QSA.read_text(encoding="utf-8")
        cls.gdn_src = SRC_GDN.read_text(encoding="utf-8")

    # ------------------------------------------------------------------
    # Subset {R1} + {R1, R3}: snap_tokens P0 OOB + recorded_=true + oracle
    # ------------------------------------------------------------------
    def test_subset_r1_window_snap_tokens_recorded_and_oracle_cct(self) -> None:
        # 1. Algorithm G CCT table across t x rec_n x snap_places0 x snap_places1 x keep_n x ahead_hit
        # Columns: (t, rec_n, sp0, sp1, keep_n, ahead_hit, draft, batch, dlsym, exp_status, exp_replay, exp_path, exp_hn)
        cct_rows = [
            # Dense window t=3, sp=3 -> no replay, full batch commit
            (3, 1024, 3, 3, 2, False, True, True, True, "OK", 0, "PARALLEL_BATCH_BLK40", True),
            # Dense window t=4, sp=3 -> exact boundary popcount=3 == 3
            (4, 1024, 3, 3, 3, True, True, True, True, "OK", 0, "PARALLEL_BATCH_BLK40", True),
            # Sparse window t=5, sp=3 -> snap_tokens(5)=0b0111 (bits 0,1,2 -> pop=3<=3):
            #   keep(3) has from=3 (0 replay); keep(4) has from=3 < 4 -> sparse replay of 1 token!
            (5, 1024, 3, 3, 3, True, True, True, True, "OK", 0, "PARALLEL_BATCH_BLK40", True),
            (5, 1024, 3, 3, 4, True, True, True, True, "OK", 1, "PARALLEL_BATCH_BLK40", True),
            # Sparse window t=8, sp=3 -> snap_tokens(8)=0b0100101 (pop=3<=3); keep(7) -> from=5 < 7 -> replay 2!
            (8, 1024, 3, 3, 7, False, True, True, True, "OK", 2, "PARALLEL_BATCH_BLK40", True),
            # Degenerate sp=0 with rec_n>0 -> MUST safe-fallback (zero OOB!)
            (3, 1024, 0, 0, 2, False, True, True, True, "WINDOW_SAFE_FALLBACK", 0, "", False),
            # Asymmetric rank snap_places (3 vs 2) with t=4 -> pop=3 > min(3,2)=2 -> MUST safe-fallback!
            (4, 1024, 3, 2, 2, False, True, True, True, "WINDOW_SAFE_FALLBACK", 0, "", False),
            # Pure attention model (rec_n=0, sp=0) -> sbits=0, no snapshot needed, OK!
            (6, 0, 0, 0, 4, False, True, True, True, "OK", 0, "PARALLEL_BATCH_BLK40", True),
            # Critical trap: n=1 with ahead_hit=True -> first==n (m_dr==0) -> SKIP blk.40 but MUST still advance hn_!
            (3, 1024, 3, 3, 1, True, True, True, True, "OK", 0, "SKIP_BLK40_ONLY_HN_ADVANCE", True),
            # Batch toggle OFF -> parallel fallback draft_rows, hn_ still advanced
            (4, 1024, 3, 3, 3, False, True, False, True, "OK", 0, "PARALLEL_FALLBACK_DRAFT_ROWS", True),
            # Missing dlsym -> parallel fallback draft_rows
            (4, 1024, 3, 3, 3, False, True, True, False, "OK", 0, "PARALLEL_FALLBACK_DRAFT_ROWS", True),
            # No draft head -> NO_DRAFT
            (3, 1024, 3, 3, 2, False, False, True, True, "OK", 0, "NO_DRAFT", False),
        ]
        for row in cct_rows:
            t, rec_n, sp0, sp1, kn, ah, dr, bc, dl, exp_st, exp_rep, exp_path, exp_hn = row
            got = simulate_window_and_keep(t, rec_n, sp0, sp1, kn, ah, dr, bc, dl)
            self.assertEqual(got["status"], exp_st, f"CCT mismatch on {row}: {got}")
            if exp_st == "OK":
                self.assertEqual(got["sparse_replay_len"], exp_rep, f"replay mismatch on {row}")
                self.assertEqual(got["commit_path"], exp_path, f"commit_path mismatch on {row}")
                self.assertEqual(got["hn_advanced"], exp_hn, f"hn_advanced mismatch on {row}")

        # 2. Falsifying counterexamples
        bad_oob = simulate_window_and_keep(5, 1024, 3, 3, 3, False, True, True, True, bug_hardcode_sbits=True)
        self.assertEqual(bad_oob["status"], "OOB_MEMORY_FAULT")
        self.assertEqual(bad_oob["written_slots"], 4)
        self.assertEqual(bad_oob["cap"], 3)

        bad_hn = simulate_window_and_keep(3, 1024, 3, 3, 1, True, True, True, True, bug_trap_hn_copy_in_mdr=True)
        self.assertFalse(bad_hn["hn_advanced"], "Counterexample: trapping copy2 in m_dr>0 drops hn_ advance when first==n")

        # 3. Live source audit for R1
        findings = audit_r1_seams(self.seams_src)
        self.assertEqual(findings, [], f"R1 live source findings: {findings}")

    # ------------------------------------------------------------------
    # Subset {R2} + {R1, R2}: 1-CTA=3 + spin PeerWorker + live g++ 16-row env CCT + DRY launch
    # ------------------------------------------------------------------
    def test_subset_r2_ar1cta3_peerworker_par_graph_and_live_gxx_cct(self) -> None:
        # 1. Algorithm G routing table across {HIP, MUSA} x ar_fp16 x ar_mode x par_env x rows x graph_ok
        route_rows = [
            # HIP default unset ar_mode=-1: rows<=3 -> FP16_1CTA, rows>=4 -> FP16_MULTICTA!
            (True, True, -1, None, 1, True, ("FP16_1CTA", "PARALLEL_GRAPH_LAUNCH")),
            (True, True, -1, "",   2, True, ("FP16_1CTA", "PARALLEL_GRAPH_LAUNCH")),
            (True, True, -1, "1",  3, True, ("FP16_1CTA", "PARALLEL_GRAPH_LAUNCH")),
            (True, True, -1, None, 4, True, ("FP16_MULTICTA", "PARALLEL_GRAPH_LAUNCH")),
            (True, True, -1, None, 8, True, ("FP16_MULTICTA", "PARALLEL_GRAPH_LAUNCH")),
            (True, True, -1, None, 16, True, ("FP16_MULTICTA", "PARALLEL_GRAPH_LAUNCH")),
            # PAR_GRAPH_LAUNCH=0 forces serial graph launch while preserving AR 1-CTA=3
            (True, True, -1, "0",  3, True, ("FP16_1CTA", "SERIAL_GRAPH_LAUNCH")),
            # AR_1CTA=0 restricts 1-CTA to rows==1; AR_1CTA=1 expands to rows<=8
            (True, True,  0, "1",  2, True, ("FP16_MULTICTA", "PARALLEL_GRAPH_LAUNCH")),
            (True, True,  1, "1",  8, True, ("FP16_1CTA", "PARALLEL_GRAPH_LAUNCH")),
            (True, True,  1, "1",  9, True, ("FP16_MULTICTA", "PARALLEL_GRAPH_LAUNCH")),
            # Eager fallback when graph capture fails
            (True, True, -1, "1",  3, False, ("FP16_1CTA", "EAGER_PARALLEL")),
            # Malformed PAR_GRAPH_LAUNCH aborts fail-closed
            (True, True, -1, "2",  3, True, ("FATAL_ABORT", "FATAL_ABORT")),
            # MUSA stays serial graph launch + FP32 AR
            (False, False, -1, "2", 3, True, ("FP32_MULTICTA", "SERIAL_GRAPH_LAUNCH")),
        ]
        for is_hip, fp16, arm, penv, r, gok, exp in route_rows:
            self.assertEqual(route_r2_ar_and_graph_oracle(is_hip, fp16, arm, penv, r, gok), exp)

        # 2. Live source audit for R2
        findings = audit_r2_tp2_and_seams(self.sym_hip_src, self.sym_hpp_src, self.seams_src)
        self.assertEqual(findings, [], f"R2 live source findings: {findings}")

    def test_subset_r2b_live_gxx_ar1cta_peerworker_and_par_graph_env_cct(self) -> None:
        # 3a. Live g++ -std=c++20 -O2 compile & execute real sym_tp2_rocm_ar_fp16_1cta_max_rows()
        hip_hpp, _ = preprocess_mode(self.sym_hpp_src, MODES["HIP_CXX_HOST"], "hpp")
        hip_hip, _ = preprocess_mode(self.sym_hip_src, MODES["HIP_CXX_HOST"], "hip")
        hip_seams, _ = preprocess_mode(self.seams_src, MODES["HIP_CXX_HOST"], "seams")
        hip_hip_clean = strip_cpp_comments(hip_hip)

        cap_src = extract_function_body(hip_hip_clean, "sym_tp2_rocm_ar_fp16_1cta_max_rows")
        self.assertIsNotNone(cap_src, "sym_tp2_rocm_ar_fp16_1cta_max_rows missing for live g++ test")
        with tempfile.TemporaryDirectory(prefix="qa9a_ar1cta_") as td:
            cpp = Path(td) / "test_ar_1cta.cpp"
            exe = Path(td) / "test_ar_1cta"
            cpp.write_text(
                "#include <cstdio>\n"
                "static int g_mode = -1;\n"
                "static int sym_tp2_ar_1cta_mode() noexcept { return g_mode; }\n"
                + cap_src + "\n"  # type: ignore[operator]
                + "int main() {\n"
                "  const int modes[4] = {-1, 0, 1, 2};\n"
                "  for (int m : modes) { g_mode = m; std::printf(\"%d \", sym_tp2_rocm_ar_fp16_1cta_max_rows()); }\n"
                "  return 0;\n"
                "}\n",
                encoding="utf-8",
            )
            cproc = subprocess.run(
                ["g++", "-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror", str(cpp), "-o", str(exe)],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=60,
            )
            self.assertEqual(cproc.returncode, 0, f"g++ ar_1cta compile failed:\n{cproc.stderr}")
            r = subprocess.run([str(exe)], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=15)
            self.assertEqual(r.returncode, 0)
            self.assertEqual(r.stdout.strip(), "3 1 8 3", f"Tri-state AR 1-CTA cap mismatch: got {r.stdout.strip()!r}")

        # 3b. Live g++ -std=c++20 -O2 -pthread stress test on real SymTp2PeerWorker:
        #     hot spin (300 back-to-back), Dekker sleep/wake both sides, 3 exception modes + survival, stop/restart
        pw_src = extract_class_body(hip_hip_clean, "SymTp2PeerWorker")
        self.assertIsNotNone(pw_src, "SymTp2PeerWorker missing for live g++ concurrency stress test")
        relax_src = extract_function_body(hip_hip_clean, "sym_tp2_cpu_relax") or ""
        with tempfile.TemporaryDirectory(prefix="qa9a_pw_") as td:
            cpp = Path(td) / "test_peerworker.cpp"
            exe = Path(td) / "test_peerworker"
            cpp.write_text(
                "#include <atomic>\n#include <cassert>\n#include <chrono>\n#include <condition_variable>\n"
                "#include <cstdio>\n#include <exception>\n#include <functional>\n#include <mutex>\n"
                "#include <stdexcept>\n#include <string>\n#include <thread>\n"
                "#if defined(__x86_64__) || defined(__i386__)\n#include <immintrin.h>\n#endif\n"
                "static thread_local int g_dev = -1;\n"
                "static inline int cudaSetDevice(int d) noexcept { g_dev = d; return 0; }\n"
                + relax_src + "\n"
                + pw_src + ";\n"  # type: ignore[operator]
                + r"""
int main() {
    SymTp2PeerWorker w;
    // 1. Hot back-to-back spin path (300 iterations) + device pinning verification
    std::atomic<int> sum0{0}, sum1{0};
    for (int i = 0; i < 300; ++i) {
        w.run_parallel(
            [&]() { assert(g_dev == 0); sum0.fetch_add(1, std::memory_order_relaxed); },
            [&]() { assert(g_dev == 1); sum1.fetch_add(1, std::memory_order_relaxed); });
        assert(g_dev == 0);
    }
    assert(sum0.load() == 300 && sum1.load() == 300);

    // 2. Cross-sleep boundary on BOTH sides (worker enters cv_.wait; main enters cv_done_.wait)
    for (int r = 0; r < 8; ++r) {
        std::this_thread::sleep_for(std::chrono::milliseconds(3));
        int a = 0, b = 0;
        w.run_parallel(
            [&]() { a = r + 1; },
            [&]() {
                if (r & 1) std::this_thread::sleep_for(std::chrono::milliseconds(3));
                b = r + 10;
            });
        assert(a == r + 1 && b == r + 10 && g_dev == 0);
    }

    // 3. Exception propagation matrix: ex0 only, ex1 only, both (ex0 wins), then worker must stay healthy
    bool caught = false;
    try { w.run_parallel([]() { throw std::runtime_error("E0"); }, []() {}); }
    catch (const std::runtime_error& e) { caught = (std::string(e.what()) == "E0"); }
    assert(caught && g_dev == 0);

    caught = false;
    try { w.run_parallel([]() {}, []() { throw std::runtime_error("E1"); }); }
    catch (const std::runtime_error& e) { caught = (std::string(e.what()) == "E1"); }
    assert(caught && g_dev == 0);

    caught = false;
    try {
        w.run_parallel(
            []() { throw std::runtime_error("E0_BOTH"); },
            []() { throw std::runtime_error("E1_BOTH"); });
    } catch (const std::runtime_error& e) { caught = (std::string(e.what()) == "E0_BOTH"); }
    assert(caught && g_dev == 0);

    // Survival after exceptions
    int ok0 = 0, ok1 = 0;
    w.run_parallel([&]() { ok0 = 7; }, [&]() { ok1 = 9; });
    assert(ok0 == 7 && ok1 == 9);

    // 4. Stop, idempotent double-stop, and clean restart
    w.stop_and_join();
    w.stop_and_join();
    int r0 = 0, r1 = 0;
    w.run_parallel([&]() { r0 = 11; }, [&]() { r1 = 13; });
    assert(r0 == 11 && r1 == 13);
    w.stop_and_join();
    std::puts("PEERWORKER_OK");
    return 0;
}
""",
                encoding="utf-8",
            )
            cproc = subprocess.run(
                ["g++", "-std=c++20", "-O2", "-pthread", "-Wall", "-Wextra", str(cpp), "-o", str(exe)],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=60,
            )
            self.assertEqual(cproc.returncode, 0, f"g++ SymTp2PeerWorker compile failed:\n{cproc.stderr}")
            r = subprocess.run([str(exe)], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=15)
            self.assertEqual(r.returncode, 0, f"SymTp2PeerWorker runtime failed (rc={r.returncode}): {r.stderr}")
            self.assertIn("PEERWORKER_OK", r.stdout)

        # 3c. Live g++ -std=c++20 -O2 -Wall -Wextra -Werror compile & 16-row subprocess CCT on real parser
        hit = find_env_parser_fn(
            [("musa_sym_tp2.hpp", strip_cpp_comments(hip_hpp)),
             ("musa_sym_tp2.hip", hip_hip_clean),
             ("seams.cpp", strip_cpp_comments(hip_seams))],
            "HERD_ROCM_SYM_TP2_PAR_GRAPH_LAUNCH",
        )
        self.assertIsNotNone(hit, "Could not locate HERD_ROCM_SYM_TP2_PAR_GRAPH_LAUNCH parser for live g++ test")
        _, fn_src = hit  # type: ignore[misc]
        fn_name_m = re.search(r"\b(\w+)\s*\(", fn_src)
        self.assertIsNotNone(fn_name_m)
        fn_name = fn_name_m.group(1)  # type: ignore[union-attr]
        takes_char_ptr = bool(re.search(rf"\b{re.escape(fn_name)}\s*\(\s*const\s+char\s*\*", fn_src))

        with tempfile.TemporaryDirectory(prefix="qa9a_env_") as td:
            cpp = Path(td) / "test_par_env.cpp"
            exe = Path(td) / "test_par_env"
            call_expr = (
                f"{fn_name}(std::getenv(\"HERD_ROCM_SYM_TP2_PAR_GRAPH_LAUNCH\"))"
                if takes_char_ptr else f"{fn_name}()"
            )
            cpp.write_text(
                "#include <cstdio>\n#include <cstdlib>\n#include <cstring>\n"
                + fn_src + "\n"
                + f"int main() {{ std::printf(\"%d\\n\", {call_expr} ? 1 : 0); return 0; }}\n",
                encoding="utf-8",
            )
            cproc = subprocess.run(
                ["g++", "-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror", str(cpp), "-o", str(exe)],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=60,
            )
            self.assertEqual(cproc.returncode, 0, f"g++ compile failed:\n{cproc.stderr}")

            env_cases: List[Tuple[Optional[str], Optional[int]]] = [
                (None, 1), ("", 1), ("1", 1), ("0", 0),
                ("2", None), ("-1", None), ("true", None), ("false", None),
                ("yes", None), ("on", None), ("off", None), (" 1", None),
                ("1 ", None), ("01", None), ("00", None), ("par", None),
            ]
            for val, exp_out in env_cases:
                env = os.environ.copy()
                if val is None:
                    env.pop("HERD_ROCM_SYM_TP2_PAR_GRAPH_LAUNCH", None)
                else:
                    env["HERD_ROCM_SYM_TP2_PAR_GRAPH_LAUNCH"] = val
                r = subprocess.run([str(exe)], env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=15)
                if exp_out is not None:
                    self.assertEqual(r.returncode, 0, f"env={val!r} failed rc={r.returncode}: {r.stderr}")
                    self.assertEqual(r.stdout.strip(), str(exp_out), f"env={val!r} output mismatch")
                else:
                    self.assertEqual(r.returncode, -signal.SIGABRT, f"env={val!r} must SIGABRT, got rc={r.returncode}")
                    self.assertIn("FATAL", r.stderr, f"env={val!r} stderr missing FATAL: {r.stderr}")
                    self.assertIn("HERD_ROCM_SYM_TP2_PAR_GRAPH_LAUNCH", r.stderr, f"env={val!r} stderr missing var name")

    # ------------------------------------------------------------------
    # Subset {R3} + {R1, R2, R3}: rocm_sym_tp2_keep + pinned staging
    # ------------------------------------------------------------------
    def test_subset_r3_keep_hook_parallel_commit_and_pinned_staging(self) -> None:
        findings = audit_r3_keep_and_pinned(self.seams_src)
        self.assertEqual(findings, [], f"R3 live source findings: {findings}")

    # ------------------------------------------------------------------
    # Subset {R4}: ds_swizzle 0-ULP oracle + static audit + live gfx1030 ISA
    # ------------------------------------------------------------------
    def test_subset_r4_ds_swizzle_0ulp_oracle_and_live_gfx1030_isa(self) -> None:
        # 1. Exact 0-ULP bit-for-bit oracle verifying ds_swizzle_b32 (mask<<10)|0x1f across width={32,16,8}
        rng = random.Random(20260901)
        f_vals = [
            _f32(0.0), _f32(-0.0), _f32(1e-38), _f32(-1e-38), _f32(65504.0), _f32(-65504.0),
            float("-inf"), _f32(3.1415927),
        ] + [_f32(rng.uniform(-100.0, 100.0)) for _ in range(24)]
        bits_f = [struct.unpack("<I", struct.pack("<f", x))[0] for x in f_vals]
        u_vals = [rng.getrandbits(20) for _ in range(32)]

        for width, masks in ((32, (16, 8, 4, 2, 1)), (16, (8, 4, 2, 1)), (8, (4, 2, 1))):
            for m in masks:
                sw = sim_ds_swizzle_xor_lane(bits_f, m, 0x1F)
                sh = sim_hip_shfl_xor(bits_f, m, width)
                self.assertEqual(sw, sh, f"Bit mismatch for width={width} mask={m}")
            # Full reduction equivalence (sum & max on f32, sum on u32)
            a_sw, a_sh = list(f_vals), list(f_vals)
            mx_sw, mx_sh = list(f_vals), list(f_vals)
            u_sw, u_sh = list(u_vals), list(u_vals)
            for m in masks:
                b_sw = [struct.unpack("<f", struct.pack("<I", b))[0] for b in sim_ds_swizzle_xor_lane([struct.unpack("<I", struct.pack("<f", x))[0] for x in a_sw], m)]
                b_sh = [struct.unpack("<f", struct.pack("<I", b))[0] for b in sim_hip_shfl_xor([struct.unpack("<I", struct.pack("<f", x))[0] for x in a_sh], m, width)]
                a_sw = [_f32(x + y) for x, y in zip(a_sw, b_sw)]
                a_sh = [_f32(x + y) for x, y in zip(a_sh, b_sh)]

                mb_sw = [struct.unpack("<f", struct.pack("<I", b))[0] for b in sim_ds_swizzle_xor_lane([struct.unpack("<I", struct.pack("<f", x))[0] for x in mx_sw], m)]
                mb_sh = [struct.unpack("<f", struct.pack("<I", b))[0] for b in sim_hip_shfl_xor([struct.unpack("<I", struct.pack("<f", x))[0] for x in mx_sh], m, width)]
                mx_sw = [max(x, y) for x, y in zip(mx_sw, mb_sw)]
                mx_sh = [max(x, y) for x, y in zip(mx_sh, mb_sh)]

                ub_sw = sim_ds_swizzle_xor_lane(u_sw, m)
                ub_sh = sim_hip_shfl_xor(u_sh, m, width)
                u_sw = [(x + y) & 0xFFFFFFFF for x, y in zip(u_sw, ub_sw)]
                u_sh = [(x + y) & 0xFFFFFFFF for x, y in zip(u_sh, ub_sh)]
            self.assertEqual(
                [struct.unpack("<I", struct.pack("<f", x))[0] for x in a_sw],
                [struct.unpack("<I", struct.pack("<f", x))[0] for x in a_sh],
            )
            self.assertEqual(mx_sw, mx_sh)
            self.assertEqual(u_sw, u_sh)

        # Falsifying counterexample 1: wrong and_mask=0x00 collapses every lane to lane ^ mask = constant!
        self.assertNotEqual(sim_ds_swizzle_xor_lane(u_vals, 1, 0x00), sim_hip_shfl_xor(u_vals, 1, 32))
        # Falsifying counterexample 2: applying mask=8 to sub8 crosses 8-lane subgroup boundary!
        self.assertNotEqual(sim_ds_swizzle_xor_lane(u_vals, 8, 0x1F), sim_hip_shfl_xor(u_vals, 8, 8))
        # Decoder self-calibration on AMDGCN ds_swizzle_b32 offset syntax (valid vs malformed missing |0x1f)
        self.assertEqual(decode_amdgcn_swizzle_offset("swizzle(SWAP,16)"), (16, False))
        self.assertEqual(decode_amdgcn_swizzle_offset("swizzle(QUAD_PERM,[1,0,3,2])"), (1, False))
        self.assertEqual(decode_amdgcn_swizzle_offset("swizzle(BITMODE,0x1f,0x00,0x08)"), (8, False))
        self.assertEqual(decode_amdgcn_swizzle_offset("swizzle(BITMODE,0x00,0x00,0x01)"), (None, True))
        self.assertEqual(decode_amdgcn_swizzle_offset("0x0400"), (None, True))

        # 2. Static 4-mode audit of qsa_fp16_musa.hip & gdn_leap.hip
        findings = audit_r4_swizzle_and_vgpr_sources(self.qsa_src, self.gdn_src)
        self.assertEqual(findings, [], f"R4 static findings: {findings}")

        # 3. Live hipcc --offload-arch=gfx1030 -O3 --cuda-device-only -S ISA & metadata audit
        qsa_infos = compile_and_parse_gfx1030(
            SRC_QSA,
            [
                REPO_ROOT / "features" / "turboquant-kv" / "include",
                TQ_SRC,
                REPO_ROOT / "features" / "gpu-runtime" / "include",
                REPO_ROOT / "features" / "kv-runtime" / "include",
                REPO_ROOT / "third_party" / "upstream" / "engine" / "include",
            ],
        )
        gdn_infos = compile_and_parse_gfx1030(
            SRC_GDN,
            [
                REPO_ROOT / "features" / "leapquant-v3" / "include",
                LQ_SRC,
                REPO_ROOT / "features" / "gpu-runtime" / "include",
                REPO_ROOT / "third_party" / "upstream" / "engine" / "include",
                REPO_ROOT / "third_party" / "upstream" / "engine" / "src" / "kernels",
            ],
        )

        # Verify QSA hot kernels (including ISA-level ds_swizzle_b32 offset decoding!)
        for sub in QSA_HOT_SWIZZLE_KERNELS:
            matches = [k for k in qsa_infos if sub in k.name]
            self.assertGreaterEqual(len(matches), 1, f"Missing QSA gfx1030 kernel matching {sub}")
            for k in matches:
                self.assertEqual(k.spill, 0, f"QSA kernel {k.name} has register spill={k.spill}")
                self.assertEqual(k.ds_bpermute, 0, f"QSA kernel {k.name} still emits ds_bpermute_b32={k.ds_bpermute}")
                self.assertGreater(k.ds_swizzle, 0, f"QSA kernel {k.name} emitted 0 ds_swizzle_b32")
                self.assertEqual(k.swizzle_malformed, (), f"QSA kernel {k.name} emitted malformed ds_swizzle offset: {k.swizzle_malformed}")
                self.assertTrue(k.swizzle_xor_masks, f"QSA kernel {k.name} missing decoded XOR ds_swizzle_b32 masks")
                if "ov_fp16_seqs8_scan_hip_kernelILb0E" in k.name:
                    self.assertLessEqual(k.vgpr, 72, f"seqs8_scan<false> VGPR={k.vgpr} > 72 (baseline 91)")
                elif "ov_fp16_seqs8_scan_hip_kernelILb1E" in k.name:
                    self.assertLessEqual(k.vgpr, 80, f"seqs8_scan<true> VGPR={k.vgpr} > 80 (baseline 108)")

        # Verify GDN hot kernels
        conv_kernels = [k for k in gdn_infos if "leap_q4_conv_norm_gates_seqs" in k.name]
        self.assertGreaterEqual(len(conv_kernels), 4, "Expected >= 4 leap_q4_conv_norm_gates_seqs* instances")
        for k in conv_kernels:
            self.assertEqual(k.spill, 0, f"GDN conv kernel {k.name} spill={k.spill}")
            self.assertEqual(k.ds_bpermute, 0, f"GDN conv kernel {k.name} still emits ds_bpermute={k.ds_bpermute}")
            # *_nol2_kernel intentionally skips q/k L2 norm (paired with INLINE_L2_QK=true).
            if "nol2" not in k.name:
                self.assertGreater(k.ds_swizzle, 0, f"GDN conv kernel {k.name} emitted 0 ds_swizzle")
                self.assertEqual(k.swizzle_malformed, (), f"GDN conv kernel {k.name} malformed swizzle: {k.swizzle_malformed}")
                self.assertTrue(k.swizzle_xor_masks, f"GDN conv kernel {k.name} missing decoded XOR swizzle masks")

        head_kernels = [k for k in gdn_infos if re.search(r"leap_q4_gdn_(?:raw_)?fp16_head32_512", k.name)]
        self.assertGreaterEqual(len(head_kernels), 10, "Expected >= 10 head32_512 instances")
        hot_sub64_cnt = 0
        for k in head_kernels:
            self.assertEqual(k.spill, 0, f"GDN head32_512 kernel {k.name} spill={k.spill}")
            # Wave R18-B1 intentionally uses 2x5 Wave32 __shfl_xor (10 ds_bpermute) inside WRITE_PH128=true only;
            # every WRITE_PH128=false kernel (head32, seqs4, seqs8, seqs8_dparity) must emit ds_bpermute==0.
            is_write_ph128 = bool(re.search(
                r"(?:raw_fp16_head32_512_musa_kernelILb[01]ELb[01]ELb[01]ELi\d+ELb1E"
                r"|seqs4_musa_kernelILb[01]ELb[01]ELb1E"
                r"|seqs8_(?:dparity_)?musa_kernelILb[01]ELb1E)",
                k.name,
            ))
            if is_write_ph128:
                self.assertLessEqual(k.ds_bpermute, 10, f"GDN WRITE_PH128 kernel {k.name} ds_bpermute={k.ds_bpermute} > 10")
            else:
                self.assertEqual(k.ds_bpermute, 0, f"GDN head32_512 kernel {k.name} still emits ds_bpermute={k.ds_bpermute}")
            # seqs8 / seqs8_dparity 4th bool param is ZERO_SHFL; ZERO_SHFL=true emits 0 ds_swizzle by design.
            is_zero_shfl = bool(re.search(r"seqs8_(?:dparity_)?musa_kernelILb[01]ELb[01]ELb[01]ELb1E", k.name))
            if is_zero_shfl:
                # WRITE_Q8=false ZERO_SHFL=true emits 0 ds_swizzle; WRITE_Q8=true still uses ds_swizzle for Q8 reduction.
                self.assertEqual(k.swizzle_malformed, (), f"GDN ZERO_SHFL kernel {k.name} malformed swizzle: {k.swizzle_malformed}")
                if "seqs8_dparity_musa_kernelILb0E" in k.name or "seqs8_musa_kernelILb0E" in k.name:
                    self.assertEqual(k.ds_swizzle, 0, f"GDN ZERO_SHFL WRITE_Q8=false kernel {k.name} emitted unexpected ds_swizzle={k.ds_swizzle}")
            else:
                self.assertGreater(k.ds_swizzle, 0, f"GDN head32_512 kernel {k.name} emitted 0 ds_swizzle")
                self.assertEqual(k.swizzle_malformed, (), f"GDN head32_512 kernel {k.name} malformed swizzle: {k.swizzle_malformed}")
                self.assertTrue(k.swizzle_xor_masks, f"GDN head32_512 kernel {k.name} missing decoded XOR swizzle masks")
            # Main hot decode/batch kernels (WRITE_PH128=false, INT8_STATE=false, PARK_ARGS=false, FIXED_ROWS<=1)
            # must hit <= 64 VGPR (16w/SIMD); legacy cold USE_SEQS=true stays <= 80;
            # experimental INT8_STATE=true / PARK_ARGS=true stay <= 104 with 0 spill.
            is_cold_use_seqs = "raw_fp16_head32_512_musa_kernelILb1" in k.name
            is_int8_or_park = bool(re.search(
                r"(?:raw_fp16_head32_512_musa_kernelILb[01]ELb[01]ELb[01]ELi\d+ELb[01]E(?:Lb1E|Lb[01]ELb1E)"
                r"|seqs4_musa_kernelILb[01]ELb[01]ELb[01]ELi\d+E(?:Lb1E|Lb[01]ELb1E)"
                r"|seqs8_(?:dparity_)?musa_kernelILb[01]ELb[01]ELb[01]ELb[01]ELb1E"
                r"|hamax_r2_musa_kernelILb1E)",
                k.name,
            ))
            vgpr_cap = 104 if is_int8_or_park else (80 if is_cold_use_seqs else 76)
            self.assertLessEqual(k.vgpr, vgpr_cap, f"GDN head32_512 kernel {k.name} VGPR={k.vgpr} > {vgpr_cap}")
            if (not is_int8_or_park) and (not is_write_ph128) and re.search(
                r"(?:seqs4_musa_kernelILb[01]ELb[01]ELb0E|seqs8_(?:dparity_)?musa_kernelILb[01]ELb0E|raw_fp16_head32_512_musa_kernelILb0ELb[01]ELb[01]ELi[01]ELb0E)",
                k.name,
            ):
                self.assertLessEqual(k.vgpr, 64, f"Hot GDN head32_512 kernel {k.name} VGPR={k.vgpr} > 64 (RDNA2 16w/SIMD)")
                hot_sub64_cnt += 1
        self.assertGreaterEqual(hot_sub64_cnt, 10, f"Expected >= 10 hot head32_512 kernels <= 64 VGPR, got {hot_sub64_cnt}")

    # ------------------------------------------------------------------
    # Subset {R5} + {R1..R5}: 24 single-fault adversarial mutant kill matrix
    # ------------------------------------------------------------------
    def _run_24_mutant_matrix(
        self,
        label: str,
        seams_s: str,
        sym_hip_s: str,
        sym_hpp_s: str,
        qsa_s: str,
        gdn_s: str,
    ) -> None:
        def audit_all(s_seams: str, s_hip: str, s_hpp: str, s_qsa: str, s_gdn: str) -> List[Finding]:
            return (
                audit_r1_seams(s_seams)
                + audit_r2_tp2_and_seams(s_hip, s_hpp, s_seams)
                + audit_r3_keep_and_pinned(s_seams)
                + audit_r4_swizzle_and_vgpr_sources(s_qsa, s_gdn)
            )

        base_findings = audit_all(seams_s, sym_hip_s, sym_hpp_s, qsa_s, gdn_s)
        self.assertEqual(base_findings, [], f"[{label}] baseline must have 0 findings, got: {base_findings}")

        mutants = _build_24_mutants()
        self.assertEqual(len(mutants), 24)
        for mid, target, mutator, exp_prefix in mutants:
            ms, mhip, mhpp, mqsa, mgdn = seams_s, sym_hip_s, sym_hpp_s, qsa_s, gdn_s
            if target == "seams":
                ms = mutator(seams_s)
                self.assertNotEqual(ms, seams_s, f"[{label}] {mid} was a no-op")
            elif target == "sym_hip":
                mhip = mutator(sym_hip_s)
                self.assertNotEqual(mhip, sym_hip_s, f"[{label}] {mid} was a no-op")
            elif target == "sym_hpp_or_hip":
                if "HERD_ROCM_SYM_TP2_PAR_GRAPH_LAUNCH" in sym_hpp_s:
                    mhpp = mutator(sym_hpp_s)
                    self.assertNotEqual(mhpp, sym_hpp_s, f"[{label}] {mid} was a no-op")
                elif "HERD_ROCM_SYM_TP2_PAR_GRAPH_LAUNCH" in sym_hip_s:
                    mhip = mutator(sym_hip_s)
                    self.assertNotEqual(mhip, sym_hip_s, f"[{label}] {mid} was a no-op")
                else:
                    ms = mutator(seams_s)
                    self.assertNotEqual(ms, seams_s, f"[{label}] {mid} was a no-op")
            elif target == "qsa":
                mqsa = mutator(qsa_s)
                self.assertNotEqual(mqsa, qsa_s, f"[{label}] {mid} was a no-op")
            elif target == "gdn":
                mgdn = mutator(gdn_s)
                self.assertNotEqual(mgdn, gdn_s, f"[{label}] {mid} was a no-op")
            else:
                raise AssertionError(f"Unknown target {target}")

            mf = audit_all(ms, mhip, mhpp, mqsa, mgdn)
            matched = [f for f in mf if f.rule.startswith(exp_prefix)]
            self.assertTrue(
                matched,
                f"[{label}] Mutant {mid} ESCAPED! Expected rule prefix '{exp_prefix}', got: {mf}",
            )

    def test_subset_r5a_golden_24_mutant_self_calibration(self) -> None:
        # Self-calibrate audit engine on canonical golden fixtures (always 0 FP, 24/24 killed)
        self._run_24_mutant_matrix(
            "GOLDEN",
            GOLDEN_SEAMS_CPP,
            GOLDEN_SYM_TP2_HIP,
            GOLDEN_SYM_TP2_HPP,
            GOLDEN_QSA_HIP,
            GOLDEN_GDN_HIP,
        )

    def test_subset_r5b_live_sources_24_mutant_kill_matrix(self) -> None:
        # Run exact 24/24 kill matrix directly on live 4-file sources!
        self._run_24_mutant_matrix(
            "LIVE",
            self.seams_src,
            self.sym_hip_src,
            self.sym_hpp_src,
            self.qsa_src,
            self.gdn_src,
        )


if __name__ == "__main__":
    unittest.main()
