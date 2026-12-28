#!/usr/bin/env python3
"""Wave X41-E independent adversarial QA: HERD_MUSA_GDN_VSPLIT_WO=2 fail-closed guard.

Pure local CPU + C++20 UBSan test suite (no production source edits, no remote GPU).

Ordered Requirement List (N=5) & Constrained Combinatorial Testing (CCT) with Algorithm G axes:
  R1_FAIL_CLOSED_MODE2
      When HERD_MUSA_GDN_VSPLIT_WO=="2", `musa_gdn_vsplit_wo_mode()` in
      `features/leapquant-v3/src/seams_qwen4.cpp` MUST emit a diagnostic to `stderr`
      naming `HERD_MUSA_GDN_VSPLIT_WO` and explaining the mp_21 / 512T hardware hang,
      and terminate via `std::abort()` (SIGABRT, rc == -6; NOT exit(1) and NOT return 2/0).

  R2_VALID_AND_COMPAT_ENV_CCT
      Exact env value contract crossed with sibling-env isolation and process-level static
      caching (Algorithm G axes):
        - `unset`, `""`, `"0"` -> return 0 (rc=0, empty stderr);
        - `"4"` -> return 4 (rc=0, empty stderr);
        - Non-"2"/non-"4" inputs (`"1"`, `"3"`, `"8"`, `"20"`, `"42"`, `"2abc"`, `"4abc"`,
          `" 2"`, `"2 "`, `"+2"`, `"02"`, `"-2"`, `" 4"`, `"4 "`, `"04"`, `"bad"`) -> return 0
          for compatibility with legacy `cdm14`/`m10q3` tests and to catch prefix-match or
          `atoi` bugs;
        - Process-level `static const` cache: a cached `0` or `4` MUST NOT drift or abort if
          `setenv("HERD_MUSA_GDN_VSPLIT_WO", "2", 1)` happens after first call, whereas
          setting `"2"` before first call MUST abort immediately;
        - Sibling env axes (`HERD_MUSA_GDN_VSPLIT_GATE_IN_SPLITV`, `HERD_MUSA_GDN_SKIP_WO_Q8`,
          `HERD_MUSA_GDN_FP16_FIXED`) MUST NOT perturb any outcome.

  R3_STATIC_FENCE_AND_CALLSITE_GUARDS
      Source-level and end-to-end callsite invariants:
        - `musa_gdn_vsplit_wo_mode()` exists under `#if defined(__MUSA_BUILD__)` and is
          absent when `__MUSA_BUILD__` is undefined;
        - Single source of truth: `"HERD_MUSA_GDN_VSPLIT_WO"` is read at exactly one site
          across `features/leapquant-v3/src/` (inside `musa_gdn_vsplit_wo_mode()`);
        - No `return 2;` and no `exit(`/`_exit(` inside `musa_gdn_vsplit_wo_mode()`;
        - Callsite in `seams_qwen4.cpp` passes `vsplit_wo` from `musa_gdn_vsplit_wo_mode()`
          to `leap_q4_gdn_raw_fp16_state_only_splitv_scaled_rN` (never hardcoded `2`), and
          live callsite simulation can ONLY emit `v_splits == 4` or skip (never `2`).

  R4_KERNEL_LEGACY_LOCK_PRESERVATION
      Chesterton's fence: `features/leapquant-v3/src/gdn_leap.hip` MUST keep
      `leap_q4_gdn_fp16_splitv_scaled_musa_kernel` (including its `(2, 512) || (4, 256)`
      and `FIXED_ROWS in {0, 2}` static_asserts) and
      `leap_q4_gdn_raw_fp16_state_only_splitv_scaled_rN` (including both `<4, 256, ...>`
      and `<2, 512, ...>` instantiations and `v_splits == 2 || v_splits == 4` guard) intact
      so legacy `x1`/`x3`/`x5_p0`/`x40`/`cdm14`/`m10q3` kernel locks remain undisturbed.

  R5_ADVERSARIAL_SINGLE_FAULT_MUTANTS
      5 static single-fault mutants + 10 live-compiled C++20 UBSan dynamic single-fault
      mutants (return 2, silent return 0, omit env name, omit hang reason, collateral abort
      on "4", prefix-match bug aborting "20"/"2abc", `exit(1)` instead of `abort()`,
      stdout instead of stderr, dropped `static` cache, prefix-match bug accepting "42"/"4abc")
      MUST all be killed 100%.
"""
from __future__ import annotations

import os
import pathlib
import re
import signal
import subprocess
import tempfile
import unittest
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

ROOT = pathlib.Path(__file__).resolve().parents[3]
LEAP_SRC_DIR = ROOT / "features/leapquant-v3/src"
SEAMS_QWEN4 = LEAP_SRC_DIR / "seams_qwen4.cpp"
GDN_HIP = LEAP_SRC_DIR / "gdn_leap.hip"

ENV_VSPLIT_WO = "HERD_MUSA_GDN_VSPLIT_WO"
CXX = os.environ.get("CXX", "c++")


# ============================================================================
# Comment-aware C++ / Preprocessor extraction helpers
# ============================================================================

def strip_comments(src: str) -> str:
    out: List[str] = []
    i = 0
    n = len(src)
    in_str: Optional[str] = None
    while i < n:
        ch = src[i]
        nxt = src[i + 1] if i + 1 < n else ""
        if in_str:
            out.append(ch)
            if ch == "\\" and i + 1 < n:
                out.append(nxt)
                i += 2
                continue
            if ch == in_str:
                in_str = None
            i += 1
            continue
        if ch == "/" and nxt == "/":
            while i < n and src[i] != "\n":
                i += 1
            continue
        if ch == "/" and nxt == "*":
            i += 2
            while i + 1 < n and not (src[i] == "*" and src[i + 1] == "/"):
                if src[i] == "\n":
                    out.append("\n")
                i += 1
            i += 2
            continue
        if ch in ('"', "'"):
            in_str = ch
            out.append(ch)
            i += 1
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def _eval_pp_expr(expr: str, macros: Dict[str, int]) -> bool:
    s = re.sub(
        r"\bdefined\s*\(\s*(\w+)\s*\)",
        lambda m: "1" if macros.get(m.group(1), 0) else "0",
        expr,
    )
    s = re.sub(
        r"\bdefined\s+(\w+)\b",
        lambda m: "1" if macros.get(m.group(1), 0) else "0",
        s,
    )
    s = re.sub(
        r"\b([A-Za-z_]\w*)\b",
        lambda m: str(macros.get(m.group(1), 0)),
        s,
    )
    s = s.replace("&&", " and ").replace("||", " or ")
    s = re.sub(r"!(?!=)", " not ", s)
    if not re.fullmatch(r"[\s0-9()<>!=+\-*/&|^andornot]+", s):
        return False
    try:
        return bool(eval(s, {"__builtins__": {}}, {}))  # noqa: S307
    except Exception:
        return False


def eval_preprocessor(src: str, macros: Dict[str, int]) -> str:
    """Evaluate `#if`/`#ifdef`/`#ifndef`/`#elif`/`#else`/`#endif` blocks cleanly."""
    clean = strip_comments(src)
    # Join backslash-continued directive lines while preserving line structure.
    raw_lines = clean.splitlines()
    lines: List[str] = []
    i = 0
    while i < len(raw_lines):
        ln = raw_lines[i]
        while ln.endswith("\\") and i + 1 < len(raw_lines):
            ln = ln[:-1] + raw_lines[i + 1]
            i += 1
        lines.append(ln)
        i += 1

    # Stack frames: (parent_active, branch_taken, cur_active)
    stack: List[Tuple[bool, bool, bool]] = []
    out: List[str] = []
    for ln in lines:
        m = re.match(r"^\s*#\s*(ifdef|ifndef|if|elif|else|endif)\b(.*)$", ln)
        if not m:
            if not stack or stack[-1][2]:
                out.append(ln)
            continue
        kw, rest = m.group(1), m.group(2).strip()
        if kw == "ifdef":
            parent = stack[-1][2] if stack else True
            cond = bool(macros.get(rest.split()[0], 0)) if rest else False
            active = parent and cond
            stack.append((parent, active, active))
        elif kw == "ifndef":
            parent = stack[-1][2] if stack else True
            cond = not bool(macros.get(rest.split()[0], 0)) if rest else True
            active = parent and cond
            stack.append((parent, active, active))
        elif kw == "if":
            parent = stack[-1][2] if stack else True
            cond = _eval_pp_expr(rest, macros) if parent else False
            active = parent and cond
            stack.append((parent, active, active))
        elif kw == "elif":
            if not stack:
                continue
            parent, taken, _ = stack.pop()
            cond = (not taken) and parent and _eval_pp_expr(rest, macros)
            stack.append((parent, taken or cond, cond))
        elif kw == "else":
            if not stack:
                continue
            parent, taken, _ = stack.pop()
            active = parent and (not taken)
            stack.append((parent, True, active))
        elif kw == "endif":
            if stack:
                stack.pop()
    return "\n".join(out)


def match_pair(src: str, open_idx: int, open_ch: str, close_ch: str) -> int:
    depth = 0
    i = open_idx
    n = len(src)
    in_str: Optional[str] = None
    while i < n:
        ch = src[i]
        if in_str:
            if ch == "\\" and i + 1 < n:
                i += 2
                continue
            if ch == in_str:
                in_str = None
            i += 1
            continue
        if ch in ('"', "'"):
            in_str = ch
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


def extract_function_def(src: str, name: str, *, require_global: bool = False) -> Optional[str]:
    clean = strip_comments(src)
    pat = re.compile(rf"\b{re.escape(name)}\s*\(")
    for m in pat.finditer(clean):
        pos = m.start()
        start = pos
        while start > 0 and clean[start - 1] not in ";{}":
            start -= 1
        prefix = clean[start:pos]
        if re.search(r"\b(?:return|if|while|for|switch|sizeof|decltype)\b\s*$", prefix):
            continue
        if re.search(r"(?:->|\.|::|=|\(|!|,|\?|&|\|)\s*$", prefix):
            continue
        if require_global and "__global__" not in prefix:
            continue
        hdr = prefix.lstrip()
        real_start = start + (len(prefix) - len(hdr))
        op = m.end() - 1
        cp = match_pair(clean, op, "(", ")")
        if cp < 0:
            continue
        j = cp + 1
        while j < len(clean) and clean[j] in " \t\r\n":
            j += 1
        tail = clean[j : j + 200]
        mb = re.match(
            r"(?:(?:const|noexcept|override|final|__attribute__\s*\(\([^)]*\)\))\s*)*\{",
            tail,
        )
        if not mb:
            continue
        bo = j + mb.end() - 1
        bc = match_pair(clean, bo, "{", "}")
        if bc < 0:
            continue
        lines = clean[real_start : bc + 1].splitlines(keepends=True)
        while lines and (lines[0].strip() == "" or lines[0].lstrip().startswith("#")):
            lines.pop(0)
        return "".join(lines)
    return None


def find_mode2_if_span(fn_src: str) -> Optional[Tuple[int, int, int]]:
    """Locate the `if (...) <stmt-or-block>` handling mode '2' inside `musa_gdn_vsplit_wo_mode`.

    Returns `(if_start, body_start, stmt_end)` or None.
    """
    pat = re.compile(r"\bif\s*\(")
    for m in pat.finditer(fn_src):
        op = m.end() - 1
        cp = match_pair(fn_src, op, "(", ")")
        if cp < 0:
            continue
        cond = fn_src[op + 1 : cp]
        if not re.search(r"'2'|\"2\"", cond):
            continue
        j = cp + 1
        while j < len(fn_src) and fn_src[j] in " \t\r\n":
            j += 1
        if j >= len(fn_src):
            continue
        if fn_src[j] == "{":
            end = match_pair(fn_src, j, "{", "}")
            if end < 0:
                continue
            return (m.start(), j, end + 1)
        semi = fn_src.find(";", j)
        if semi < 0:
            continue
        return (m.start(), j, semi + 1)
    return None


# ============================================================================
# Static contract auditor (R1 + R3 + R4) — reused verbatim for static mutants
# ============================================================================

def audit_static_contract(
    seams_src: str,
    gdn_src: str,
    extra_leap_files: Optional[Dict[str, str]] = None,
) -> List[Tuple[str, str]]:
    """Return list of `(rule_id, message)` violations against Wave X41-E contract."""
    errs: List[Tuple[str, str]] = []

    musa_on = eval_preprocessor(seams_src, {"__MUSA_BUILD__": 1})
    musa_off = eval_preprocessor(seams_src, {})

    fn_on = extract_function_def(musa_on, "musa_gdn_vsplit_wo_mode")
    fn_off = extract_function_def(musa_off, "musa_gdn_vsplit_wo_mode")

    if fn_on is None:
        errs.append(("R3_MUSA_FN_MISSING", "musa_gdn_vsplit_wo_mode() missing under __MUSA_BUILD__"))
    if fn_off is not None:
        errs.append(("R3_NON_MUSA_LEAK", "musa_gdn_vsplit_wo_mode() must stay guarded inside #if defined(__MUSA_BUILD__)"))

    # Single source of truth across leapquant-v3/src for HERD_MUSA_GDN_VSPLIT_WO
    src_hits = len(re.findall(r'"HERD_MUSA_GDN_VSPLIT_WO"', strip_comments(seams_src)))
    if extra_leap_files:
        for fname, content in extra_leap_files.items():
            src_hits += len(re.findall(r'"HERD_MUSA_GDN_VSPLIT_WO"', strip_comments(content)))
    if src_hits != 1:
        errs.append(
            ("R3_SINGLE_ENV_READ", f"expected exactly 1 read of {ENV_VSPLIT_WO} in leapquant-v3/src, found {src_hits}")
        )

    if fn_on is not None:
        if f'"{ENV_VSPLIT_WO}"' not in fn_on:
            errs.append(("R3_ENV_NOT_IN_FN", f"musa_gdn_vsplit_wo_mode() does not read {ENV_VSPLIT_WO}"))
        if re.search(r"\breturn\s+2\s*;", fn_on):
            errs.append(("R1_FORBID_RETURN_2", "musa_gdn_vsplit_wo_mode() must never contain `return 2;`"))
        if re.search(r"\b(?:std::)?(?:_?[Ee]xit|quick_exit)\s*\(", fn_on):
            errs.append(("R1_FORBID_EXIT", "musa_gdn_vsplit_wo_mode() must use std::abort(), not exit()/_exit()"))
        if not re.search(r"\bstatic\s+const\s+int\b", fn_on):
            errs.append(("R2_STATIC_CACHE_MISSING", "musa_gdn_vsplit_wo_mode() must preserve process-level `static const int` cache"))

        span2 = find_mode2_if_span(fn_on)
        if span2 is None:
            errs.append(("R1_MODE2_BRANCH_MISSING", "missing explicit '2' branch in musa_gdn_vsplit_wo_mode()"))
        else:
            _, bstart, bend = span2
            branch2 = fn_on[bstart:bend]
            if not re.search(r"\b(?:std::)?abort\s*\(\s*\)", branch2):
                errs.append(("R1_MODE2_NO_ABORT", "'2' branch in musa_gdn_vsplit_wo_mode() must call std::abort()"))
            if not re.search(r"\bstderr\b|\bstd::cerr\b", branch2):
                errs.append(("R1_MODE2_NO_STDERR", "'2' branch in musa_gdn_vsplit_wo_mode() must diagnose to stderr"))
            if ENV_VSPLIT_WO not in branch2:
                errs.append(("R1_MODE2_NO_ENV_DIAG", f"'2' branch diagnostic must name {ENV_VSPLIT_WO}"))
            if not (re.search(r"mp_21|512T", branch2, re.I) and re.search(r"hang|deadlock", branch2, re.I)):
                errs.append(("R1_MODE2_NO_HANG_REASON", "'2' branch diagnostic must explain mp_21/512T hardware hang"))

        if not re.search(r"\breturn\s+4\s*;", fn_on):
            errs.append(("R2_MODE4_RETURN_MISSING", "musa_gdn_vsplit_wo_mode() must still support returning 4"))

    # Callsite audit: leap_q4_gdn_raw_fp16_state_only_splitv_scaled_rN must never be called with literal 2
    call_pat = re.compile(r"\bleap_q4_gdn_raw_fp16_state_only_splitv_scaled_rN\s*\(")
    call_count = 0
    for m in call_pat.finditer(musa_on):
        op = m.end() - 1
        cp = match_pair(musa_on, op, "(", ")")
        if cp < 0:
            continue
        call_count += 1
        args = [a.strip() for a in musa_on[op + 1 : cp].split(",")]
        if not args or args[-1] == "2":
            errs.append(("R3_CALLSITE_LITERAL_2", "splitv_scaled_rN callsite must never pass literal v_splits=2"))
        elif args[-1] != "vsplit_wo":
            errs.append(("R3_CALLSITE_UNEXPECTED_ARG", f"unexpected v_splits arg `{args[-1]}` at splitv_scaled_rN callsite"))
    if call_count < 1:
        errs.append(("R3_CALLSITE_MISSING", "splitv_scaled_rN callsite missing under __MUSA_BUILD__"))

    # R4 Chesterton's fence: gdn_leap.hip splitv_scaled kernel and host wrapper remain intact
    kern = extract_function_def(gdn_src, "leap_q4_gdn_fp16_splitv_scaled_musa_kernel", require_global=True)
    if kern is None:
        errs.append(("R4_KERNEL_MISSING", "leap_q4_gdn_fp16_splitv_scaled_musa_kernel missing from gdn_leap.hip"))
    else:
        if not re.search(r"V_SPLITS\s*==\s*2\s*&&\s*BLOCK_T\s*==\s*512", kern):
            errs.append(("R4_KERNEL_V2_ASSERT_MISSING", "splitv_scaled kernel must keep (V_SPLITS==2 && BLOCK_T==512) static_assert"))
        if not re.search(r"V_SPLITS\s*==\s*4\s*&&\s*BLOCK_T\s*==\s*256", kern):
            errs.append(("R4_KERNEL_V4_ASSERT_MISSING", "splitv_scaled kernel must keep (V_SPLITS==4 && BLOCK_T==256) static_assert"))
        if not re.search(r"FIXED_ROWS\s*==\s*0\s*\|\|\s*FIXED_ROWS\s*==\s*2", kern):
            errs.append(("R4_KERNEL_FIXED_ASSERT_MISSING", "splitv_scaled kernel must keep FIXED_ROWS in {0, 2} static_assert"))

    host = extract_function_def(gdn_src, "leap_q4_gdn_raw_fp16_state_only_splitv_scaled_rN")
    if host is None:
        errs.append(("R4_HOST_SPLITV_MISSING", "leap_q4_gdn_raw_fp16_state_only_splitv_scaled_rN missing from gdn_leap.hip"))
    else:
        if not re.search(r"v_splits\s*==\s*2\s*\|\|\s*v_splits\s*==\s*4", host):
            errs.append(("R4_HOST_VSPLITS_GUARD_MISSING", "splitv_scaled_rN must retain `v_splits == 2 || v_splits == 4` guard"))
        for inst in ("<4, 256, true, 2>", "<4, 256, true, 0>", "<4, 256, false, 2>", "<4, 256, false, 0>",
                     "<2, 512, true, 2>", "<2, 512, true, 0>", "<2, 512, false, 2>", "<2, 512, false, 0>"):
            if inst not in host:
                errs.append(("R4_HOST_KERNEL_INST_MISSING", f"splitv_scaled_rN missing kernel instantiation `{inst}`"))

    return errs


# ============================================================================
# Live C++20 UBSan harness compiler & table-driven CCT runner
# ============================================================================

HARNESS_TEMPLATE = r"""
#define _POSIX_C_SOURCE 200809L
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>

#if !defined(__MUSA_BUILD__)
#error "harness must compile with -D__MUSA_BUILD__"
#endif

namespace {
@FN_SOURCE@
}  // namespace

int main(int argc, char** argv) {
    const char* cmd = (argc > 1) ? argv[1] : "mode";
    if (std::strcmp(cmd, "mode") == 0) {
        const int m = musa_gdn_vsplit_wo_mode();
        std::printf("%d\n", m);
        return 0;
    }
    if (std::strcmp(cmd, "callsite") == 0) {
        const int vsplit_wo = musa_gdn_vsplit_wo_mode();
        if (vsplit_wo > 0) {
            std::printf("LAUNCH:%d\n", vsplit_wo);
        } else {
            std::printf("SKIP\n");
        }
        return 0;
    }
    if (std::strcmp(cmd, "cache_then_mutate") == 0) {
        const int r1 = musa_gdn_vsplit_wo_mode();
        if (setenv("HERD_MUSA_GDN_VSPLIT_WO", "2", 1) != 0) {
            std::fprintf(stderr, "harness setenv failed\n");
            return 99;
        }
        const int r2 = musa_gdn_vsplit_wo_mode();
        std::printf("%d,%d\n", r1, r2);
        return 0;
    }
    if (std::strcmp(cmd, "mutate_before_first") == 0) {
        if (setenv("HERD_MUSA_GDN_VSPLIT_WO", "2", 1) != 0) {
            std::fprintf(stderr, "harness setenv failed\n");
            return 99;
        }
        const int r = musa_gdn_vsplit_wo_mode();
        std::printf("%d\n", r);
        return 0;
    }
    std::fprintf(stderr, "unknown cmd: %s\n", cmd);
    return 98;
}
"""


def compile_vsplit_harness(fn_src: str, workdir: pathlib.Path, tag: str) -> pathlib.Path:
    cpp_path = workdir / f"{tag}.cpp"
    exe_path = workdir / f"{tag}.bin"
    cpp_path.write_text(HARNESS_TEMPLATE.replace("@FN_SOURCE@", fn_src), encoding="utf-8")
    cmd = [
        CXX, "-std=c++20", "-O1", "-Wall", "-Wextra",
        "-fsanitize=undefined", "-fno-sanitize-recover=all",
        "-D__MUSA_BUILD__=1",
        str(cpp_path), "-o", str(exe_path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if res.returncode != 0:
        raise AssertionError(
            f"C++20 UBSan compile failed for {tag}:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
        )
    return exe_path


@dataclass(frozen=True)
class EnvCctRow:
    case_id: str
    req_subset: Tuple[str, ...]
    cmd: str
    env_val: Optional[str]
    siblings: Tuple[Tuple[str, str], ...]
    expect_abort: bool
    expect_stdout: str


SIBLING_CLEAN: Tuple[Tuple[str, str], ...] = ()
SIBLING_OFF: Tuple[Tuple[str, str], ...] = (
    ("HERD_MUSA_GDN_VSPLIT_GATE_IN_SPLITV", "0"),
    ("HERD_MUSA_GDN_SKIP_WO_Q8", "0"),
    ("HERD_MUSA_GDN_FP16_FIXED", "0"),
)
SIBLING_ON: Tuple[Tuple[str, str], ...] = (
    ("HERD_MUSA_GDN_VSPLIT_GATE_IN_SPLITV", "1"),
    ("HERD_MUSA_GDN_SKIP_WO_Q8", "1"),
    ("HERD_MUSA_GDN_FP16_FIXED", "1"),
)

# Compact table-driven CCT covering Algorithm G axes:
#   env_val (21 distinct witnesses) x sibling_env (3 profiles) x call_seq (4 modes)
DYNAMIC_CCT_ROWS: Tuple[EnvCctRow, ...] = (
    # --- R1: Fail-closed SIGABRT on exact "2" (distinct sibling & init-order witnesses) ---
    EnvCctRow("m2_clean",          ("R1",),       "mode",                "2",    SIBLING_CLEAN, True,  ""),
    EnvCctRow("m2_sibling_off",    ("R1", "R2"),  "mode",                "2",    SIBLING_OFF,   True,  ""),
    EnvCctRow("m2_sibling_on",     ("R1", "R2"),  "mode",                "2",    SIBLING_ON,    True,  ""),
    EnvCctRow("m2_callsite",       ("R1", "R3"),  "callsite",            "2",    SIBLING_CLEAN, True,  ""),
    EnvCctRow("m2_mutate_before",  ("R1", "R2"),  "mutate_before_first", "0",    SIBLING_CLEAN, True,  ""),

    # --- R2: Valid default OFF & mode 4 + sibling isolation ---
    EnvCctRow("unset_clean",       ("R2",),       "mode",                None,   SIBLING_CLEAN, False, "0"),
    EnvCctRow("unset_sib_off",     ("R2",),       "mode",                None,   SIBLING_OFF,   False, "0"),
    EnvCctRow("empty_clean",       ("R2",),       "mode",                "",     SIBLING_CLEAN, False, "0"),
    EnvCctRow("zero_clean",        ("R2",),       "mode",                "0",    SIBLING_CLEAN, False, "0"),
    EnvCctRow("four_clean",        ("R2",),       "mode",                "4",    SIBLING_CLEAN, False, "4"),
    EnvCctRow("four_sib_off",      ("R2",),       "mode",                "4",    SIBLING_OFF,   False, "4"),
    EnvCctRow("four_sib_on",       ("R2",),       "mode",                "4",    SIBLING_ON,    False, "4"),

    # --- R2: Legacy-compat fallback values & classic prefix/atoi/whitespace traps ---
    EnvCctRow("compat_1",          ("R2",),       "mode",                "1",    SIBLING_CLEAN, False, "0"),
    EnvCctRow("compat_3",          ("R2",),       "mode",                "3",    SIBLING_CLEAN, False, "0"),
    EnvCctRow("compat_8",          ("R2",),       "mode",                "8",    SIBLING_CLEAN, False, "0"),
    EnvCctRow("trap_prefix_20",    ("R1", "R2"),  "mode",                "20",   SIBLING_CLEAN, False, "0"),
    EnvCctRow("trap_prefix_2abc",  ("R1", "R2"),  "mode",                "2abc", SIBLING_CLEAN, False, "0"),
    EnvCctRow("trap_lead_sp_2",    ("R1", "R2"),  "mode",                " 2",   SIBLING_CLEAN, False, "0"),
    EnvCctRow("trap_trail_sp_2",   ("R1", "R2"),  "mode",                "2 ",   SIBLING_CLEAN, False, "0"),
    EnvCctRow("trap_plus_2",       ("R1", "R2"),  "mode",                "+2",   SIBLING_CLEAN, False, "0"),
    EnvCctRow("trap_octal_02",     ("R1", "R2"),  "mode",                "02",   SIBLING_CLEAN, False, "0"),
    EnvCctRow("trap_neg_2",        ("R1", "R2"),  "mode",                "-2",   SIBLING_CLEAN, False, "0"),
    EnvCctRow("trap_prefix_42",    ("R2",),       "mode",                "42",   SIBLING_CLEAN, False, "0"),
    EnvCctRow("trap_prefix_4abc",  ("R2",),       "mode",                "4abc", SIBLING_CLEAN, False, "0"),
    EnvCctRow("trap_lead_sp_4",    ("R2",),       "mode",                " 4",   SIBLING_CLEAN, False, "0"),
    EnvCctRow("trap_trail_sp_4",   ("R2",),       "mode",                "4 ",   SIBLING_CLEAN, False, "0"),
    EnvCctRow("trap_octal_04",     ("R2",),       "mode",                "04",   SIBLING_CLEAN, False, "0"),
    EnvCctRow("compat_bad",        ("R2",),       "mode",                "bad",  SIBLING_CLEAN, False, "0"),

    # --- R2: Process-level static cache idempotency against late setenv("2") ---
    EnvCctRow("cache_0_then_m2",   ("R1", "R2"),  "cache_then_mutate",   "0",    SIBLING_CLEAN, False, "0,0"),
    EnvCctRow("cache_4_then_m2",   ("R1", "R2"),  "cache_then_mutate",   "4",    SIBLING_CLEAN, False, "4,4"),
    EnvCctRow("cache_u_then_m2",   ("R1", "R2"),  "cache_then_mutate",   None,   SIBLING_CLEAN, False, "0,0"),

    # --- R3: End-to-end callsite fence (only LAUNCH:4 or SKIP, never LAUNCH:2) ---
    EnvCctRow("cs_unset",          ("R2", "R3"),  "callsite",            None,   SIBLING_CLEAN, False, "SKIP"),
    EnvCctRow("cs_0",              ("R2", "R3"),  "callsite",            "0",    SIBLING_CLEAN, False, "SKIP"),
    EnvCctRow("cs_4",              ("R2", "R3"),  "callsite",            "4",    SIBLING_CLEAN, False, "LAUNCH:4"),
    EnvCctRow("cs_20",             ("R2", "R3"),  "callsite",            "20",   SIBLING_CLEAN, False, "SKIP"),
)


def run_dynamic_cct(exe: pathlib.Path, rows: Sequence[EnvCctRow]) -> List[Tuple[str, str]]:
    """Run all CCT rows against a compiled binary and return `(case_id, reason)` failures."""
    failures: List[Tuple[str, str]] = []
    base_env = {
        k: v for k, v in os.environ.items()
        if not k.startswith("HERD_MUSA_GDN_")
    }
    for row in rows:
        env = dict(base_env)
        for sk, sv in row.siblings:
            env[sk] = sv
        if row.env_val is not None:
            env[ENV_VSPLIT_WO] = row.env_val

        res = subprocess.run(
            [str(exe), row.cmd],
            env=env,
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        out = res.stdout.strip()
        err = res.stderr

        if row.expect_abort:
            if res.returncode != -signal.SIGABRT:
                failures.append((
                    row.case_id,
                    f"expected SIGABRT ({-signal.SIGABRT}), got rc={res.returncode}, "
                    f"stdout={out!r}, stderr={err!r}",
                ))
                continue
            if out != "":
                failures.append((row.case_id, f"expected empty stdout on abort, got {out!r}"))
            if ENV_VSPLIT_WO not in err:
                failures.append((row.case_id, f"stderr missing `{ENV_VSPLIT_WO}`: {err!r}"))
            if not re.search(r"mp_21|512T", err, re.I):
                failures.append((row.case_id, f"stderr missing mp_21/512T hardware context: {err!r}"))
            if not re.search(r"hang|deadlock", err, re.I):
                failures.append((row.case_id, f"stderr missing hang/deadlock explanation: {err!r}"))
        else:
            if res.returncode != 0:
                failures.append((
                    row.case_id,
                    f"expected rc=0, got rc={res.returncode}, stdout={out!r}, stderr={err!r}",
                ))
                continue
            if out != row.expect_stdout:
                failures.append((row.case_id, f"expected stdout={row.expect_stdout!r}, got {out!r}"))
            if err != "":
                failures.append((row.case_id, f"expected clean empty stderr on non-abort, got {err!r}"))
            if row.cmd == "callsite" and out == "LAUNCH:2":
                failures.append((row.case_id, "FORBIDDEN: callsite launched splitv_scaled_rN with v_splits=2"))
    return failures


# ============================================================================
# Unit test suite
# ============================================================================

class TestWaveX41GdnVsplitFailClosed(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.seams_src = SEAMS_QWEN4.read_text(encoding="utf-8")
        cls.gdn_src = GDN_HIP.read_text(encoding="utf-8")
        cls.other_leap_files = {
            p.name: p.read_text(encoding="utf-8")
            for p in sorted(LEAP_SRC_DIR.iterdir())
            if p.is_file() and p != SEAMS_QWEN4
        }
        musa_on = eval_preprocessor(cls.seams_src, {"__MUSA_BUILD__": 1})
        cls.live_fn = extract_function_def(musa_on, "musa_gdn_vsplit_wo_mode")
        cls.tmpdir_obj = tempfile.TemporaryDirectory(prefix="wave_x41_vsplit_")
        cls.tmpdir = pathlib.Path(cls.tmpdir_obj.name)
        cls.live_exe: Optional[pathlib.Path] = None
        if cls.live_fn is not None:
            cls.live_exe = compile_vsplit_harness(cls.live_fn, cls.tmpdir, "live_vsplit")

    @classmethod
    def tearDownClass(cls) -> None:
        cls.tmpdir_obj.cleanup()

    def test_r1_r3_r4_static_contract_and_legacy_kernel_fence(self) -> None:
        """{R1, R3, R4}: Static fail-closed invariants, __MUSA_BUILD__ fence, callsite, and gdn_leap lock."""
        errs = audit_static_contract(self.seams_src, self.gdn_src, self.other_leap_files)
        self.assertEqual(
            errs,
            [],
            "Static contract violations:\n" + "\n".join(f"  - {rid}: {msg}" for rid, msg in errs),
        )

    def test_r1_r2_r3_live_ubsan_env_and_callsite_cct(self) -> None:
        """{R1, R2, R3}: Live-extracted C++20 UBSan subprocess CCT across 35 Algorithm G witnesses."""
        self.assertIsNotNone(self.live_exe, "musa_gdn_vsplit_wo_mode() could not be extracted under __MUSA_BUILD__")
        assert self.live_exe is not None
        failures = run_dynamic_cct(self.live_exe, DYNAMIC_CCT_ROWS)
        self.assertEqual(
            failures,
            [],
            "Live UBSan CCT failures:\n" + "\n".join(f"  - {cid}: {msg}" for cid, msg in failures),
        )

    def test_r5a_static_single_fault_mutation_kill_matrix(self) -> None:
        """{R1, R3, R4, R5}: 5 static single-fault mutants MUST be killed by their exact rule IDs."""
        base_errs = audit_static_contract(self.seams_src, self.gdn_src, self.other_leap_files)
        self.assertEqual(
            base_errs,
            [],
            "Baseline static audit failed before mutation:\n"
            + "\n".join(f"  - {rid}: {msg}" for rid, msg in base_errs),
        )

        # Build single-fault mutations on seams_src / gdn_src
        fn_span_src = self.seams_src
        m_fn = re.search(r"int\s+musa_gdn_vsplit_wo_mode\s*\(\s*\)", fn_span_src)
        self.assertIsNotNone(m_fn)
        assert m_fn is not None
        b_open = fn_span_src.find("{", m_fn.end())
        b_close = match_pair(fn_span_src, b_open, "{", "}")
        self.assertGreater(b_close, b_open)
        fn_raw = fn_span_src[m_fn.start() : b_close + 1]
        span2 = find_mode2_if_span(fn_raw)
        self.assertIsNotNone(span2)
        assert span2 is not None
        _, s2_b, s2_e = span2

        def replace_fn(new_fn: str) -> str:
            return fn_span_src[: m_fn.start()] + new_fn + fn_span_src[b_close + 1 :]

        mutants: List[Tuple[str, str, str, str]] = [
            (
                "SM1_RESTORE_RETURN_2",
                replace_fn(fn_raw[:s2_b] + "return 2;" + fn_raw[s2_e:]),
                self.gdn_src,
                "R1_FORBID_RETURN_2",
            ),
            (
                "SM2_USE_EXIT_NOT_ABORT",
                replace_fn(re.sub(r"\b(?:std::)?abort\s*\(\s*\)", "std::exit(1)", fn_raw, count=1)),
                self.gdn_src,
                "R1_FORBID_EXIT",
            ),
            (
                "SM3_BYPASS_SECOND_GETENV",
                self.seams_src + '\n// bypass\nstatic const char* _rogue = std::getenv("HERD_MUSA_GDN_VSPLIT_WO");\n',
                self.gdn_src,
                "R3_SINGLE_ENV_READ",
            ),
            (
                "SM4_DELETE_GDN_V2_INST",
                self.seams_src,
                self.gdn_src.replace("<2, 512, true, 2>", "<4, 256, true, 2>", 1),
                "R4_HOST_KERNEL_INST_MISSING",
            ),
            (
                "SM5_UNWRAP_MUSA_BUILD_FENCE",
                fn_raw + "\n" + self.seams_src,
                self.gdn_src,
                "R3_NON_MUSA_LEAK",
            ),
        ]

        for name, m_seams, m_gdn, expected_rule in mutants:
            with self.subTest(mutant=name):
                self.assertTrue(
                    m_seams != self.seams_src or m_gdn != self.gdn_src,
                    f"mutant {name} was a no-op",
                )
                errs = audit_static_contract(m_seams, m_gdn, self.other_leap_files)
                rule_ids = {rid for rid, _ in errs}
                self.assertIn(
                    expected_rule,
                    rule_ids,
                    f"static mutant {name} was NOT killed by {expected_rule}; got {errs}",
                )

    def test_r5b_dynamic_compiled_mutation_kill_matrix(self) -> None:
        """{R1, R2, R3, R5}: 10 live-compiled C++20 UBSan single-fault mutants MUST all be killed."""
        self.assertIsNotNone(self.live_fn)
        self.assertIsNotNone(self.live_exe)
        assert self.live_fn is not None and self.live_exe is not None

        base_fail = run_dynamic_cct(self.live_exe, DYNAMIC_CCT_ROWS)
        self.assertEqual(
            base_fail,
            [],
            "Live implementation fails baseline CCT before dynamic mutation:\n"
            + "\n".join(f"  - {cid}: {msg}" for cid, msg in base_fail),
        )

        fn = self.live_fn
        span2 = find_mode2_if_span(fn)
        self.assertIsNotNone(span2, "could not locate '2' branch in live musa_gdn_vsplit_wo_mode()")
        assert span2 is not None
        s2_if, s2_b, s2_e = span2
        b2 = fn[s2_b:s2_e]

        # Build 9 orthogonal single-fault dynamic mutants directly from live function text
        def mutate_prefix_bug(src: str) -> str:
            cond = src[s2_if:s2_b]
            m_cond = re.sub(r"&&\s*\w+\s*\[\s*1\s*\]\s*==\s*(?:'\\0'|0)", "", cond, count=1)
            if m_cond == cond:
                m_cond = re.sub(
                    r"(?:std::)?strcmp\s*\(\s*(\w+)\s*,\s*\"2\"\s*\)\s*==\s*0",
                    r"\1[0] == '2'",
                    cond,
                    count=1,
                )
            return src[:s2_if] + m_cond + src[s2_b:]

        b2_no_reason = re.sub(r"mp_21|512T|27-barrier|hardware|hang|deadlock", "disabled", b2, flags=re.I)

        mutants: List[Tuple[str, str, Tuple[str, ...]]] = [
            (
                "DM1_MODE2_RETURN_2",
                fn[:s2_b] + "{ return 2; }" + fn[s2_e:],
                ("m2_clean", "m2_callsite"),
            ),
            (
                "DM2_MODE2_SILENT_RETURN_0",
                fn[:s2_b] + "{ return 0; }" + fn[s2_e:],
                ("m2_clean", "m2_callsite"),
            ),
            (
                "DM3_MODE2_STDERR_OMIT_ENV_NAME",
                fn[:s2_b] + b2.replace(ENV_VSPLIT_WO, "VSPLIT_MODE") + fn[s2_e:],
                ("m2_clean",),
            ),
            (
                "DM4_MODE2_STDERR_OMIT_REASON",
                fn[:s2_b] + b2_no_reason + fn[s2_e:],
                ("m2_clean",),
            ),
            (
                "DM5_MODE4_COLLATERAL_ABORT",
                re.sub(
                    r"\breturn\s+4\s*;",
                    lambda _: '{ std::fprintf(stderr, "HERD_MUSA_GDN_VSPLIT_WO=4 disabled mp_21 512T hang\\n"); std::abort(); }',
                    fn,
                    count=1,
                ),
                ("four_clean", "cs_4"),
            ),
            (
                "DM6_PREFIX_MATCH_2_NO_NUL",
                mutate_prefix_bug(fn),
                ("trap_prefix_20", "trap_prefix_2abc"),
            ),
            (
                "DM7_EXIT_INSTEAD_OF_ABORT",
                fn[:s2_b] + re.sub(r"\b(?:std::)?abort\s*\(\s*\)", "std::exit(1)", b2, count=1) + fn[s2_e:],
                ("m2_clean",),
            ),
            (
                "DM8_STDOUT_INSTEAD_OF_STDERR",
                fn[:s2_b] + re.sub(r"\bstderr\b", "stdout", b2, count=1) + fn[s2_e:],
                ("m2_clean",),
            ),
            (
                "DM9_DROP_STATIC_CACHE",
                re.sub(r"\bstatic\s+const\s+int\b", "const int", fn, count=1),
                ("cache_0_then_m2", "cache_4_then_m2"),
            ),
            (
                "DM10_PREFIX_MATCH_4_NO_NUL",
                re.sub(
                    r"(\w+\s*\[\s*0\s*\]\s*==\s*'4')\s*&&\s*\w+\s*\[\s*1\s*\]\s*==\s*(?:'\\0'|0)",
                    r"\1",
                    fn,
                    count=1,
                ),
                ("trap_prefix_42", "trap_prefix_4abc"),
            ),
        ]

        # Run only the focused killer subset + full table verification per mutant
        for name, m_fn, expected_kill_ids in mutants:
            with self.subTest(mutant=name):
                self.assertNotEqual(m_fn, fn, f"dynamic mutant {name} produced identical source")
                exe = compile_vsplit_harness(m_fn, self.tmpdir, name)
                fails = run_dynamic_cct(exe, DYNAMIC_CCT_ROWS)
                failed_ids = {cid for cid, _ in fails}
                for kid in expected_kill_ids:
                    self.assertIn(
                        kid,
                        failed_ids,
                        f"dynamic mutant {name} survived killer witness `{kid}`; all failures={fails}",
                    )


if __name__ == "__main__":
    unittest.main()
