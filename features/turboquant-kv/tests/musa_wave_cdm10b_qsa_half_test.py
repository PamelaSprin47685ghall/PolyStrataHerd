#!/usr/bin/env python3
"""Wave CDM-10B Adversarial QA Suite: turboquant-kv QSA (8, 1) Half-Width Support.

Targets:
  - features/turboquant-kv/include/saw4_gpu.hpp
  - features/turboquant-kv/src/saw4.hip
  - features/turboquant-kv/src/seams_cuda.cpp

Structure:
  1. Ordered requirements (R1..R6) & C++/HIP lexical + structural auditor.
  2. Independent Algorithm-G Constrained Combinatorial Testing (CCT) geometry &
     memory-bounds oracle covering (16,2)/(8,1) x has_idx x use_hot x rows(1,2,4,5,8)
     x target_pos(0,63,64,127,128), plus adversarial broken-stride counterexamples.
  3. Live C++ runtime witnesses compiled with system g++:
       (a) Extracts real saw4.hip host wrappers (rewriting kernel launch syntax to
           launch recorder) to verify exact template args, grid CTAs, chunk base
           pointer offsets (catching rows=5..8 base*8192 bugs!), and SIGABRT
           fail-closed behavior on invalid (n_head, n_kv) pairs.
       (b) Extracts real seams_cuda.cpp guard predicates (plus any helper predicates)
           and executes a C++ truth table over 8 (n_head, n_kv) coordinates so
           over-permissive guards like allowing (16,1)/(8,2) fail immediately.
  4. Closed-loop Meta-QA: 2 heterogeneous Golden styles (0 FP) + 10 targeted
     mutants (100% kill).
  5. Live repository contract tests.
"""

from __future__ import annotations

import os
import re
import signal
import subprocess
import sys
import tempfile
import unittest
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[3]
SAW4_HPP = REPO_ROOT / "features/turboquant-kv/include/saw4_gpu.hpp"
SAW4_HIP = REPO_ROOT / "features/turboquant-kv/src/saw4.hip"
SEAMS_CPP = REPO_ROOT / "features/turboquant-kv/src/seams_cuda.cpp"

# Ordered requirement catalog (precedence follows device body -> kernels -> wrappers -> seams -> runtime).
REQUIREMENTS: Tuple[str, ...] = (
    "R1_BODY_TEMPLATE_AND_HOTTAIL",
    "R2_FOUR_KERNELS_STRIDE_AND_CTAS",
    "R3_WRAPPERS_COMPAT_AND_FAIL_CLOSED",
    "R4_SEAMS_Q4GEOMETRY_WEAK_HOOK",
    "R5_SEAMS_NINE_GUARDS_PASSTHROUGH_HOTTAIL",
    "R6_CCT_SIMULATION_AND_CPP_WITNESS",
)

SUPPORTED_GEOMS: Tuple[Tuple[int, int], ...] = ((16, 2), (8, 1))
INVALID_GEOMS: Tuple[Tuple[int, int], ...] = (
    (16, 1),
    (8, 2),
    (12, 2),
    (4, 1),
    (32, 4),
    (0, 0),
    (8, 0),
    (-8, -1),
)

FOUR_KERNELS: Tuple[str, ...] = (
    "q4_prep_5in1_musa_kernel",
    "q4_prep_5in1_window_musa_kernel",
    "q4_prep_5in1_rows_device_musa_kernel",
    "q4_prep_5in1_rows_host4_musa_kernel",
)

FOUR_WRAPPERS: Tuple[str, ...] = (
    "q4_prep_5in1_musa",
    "q4_prep_5in1_window_musa",
    "q4_prep_5in1_rows_device_musa",
    "q4_prep_5in1_rows_host_musa",
)


@dataclass(frozen=True)
class Violation:
    req: str
    code: str
    detail: str


# =============================================================================
# 1. Lexical & C++/HIP Extraction Helpers
# =============================================================================

def strip_cpp_comments(src: str) -> str:
    """Remove // and /* */ comments while preserving string literals and newlines."""
    out: List[str] = []
    i = 0
    n = len(src)
    while i < n:
        c = src[i]
        if c == '"' or c == "'":
            quote = c
            out.append(c)
            i += 1
            while i < n:
                ch = src[i]
                out.append(ch)
                i += 1
                if ch == "\\" and i < n:
                    out.append(src[i])
                    i += 1
                elif ch == quote:
                    break
        elif c == "/" and i + 1 < n and src[i + 1] == "/":
            out.append("  ")
            i += 2
            while i < n and src[i] != "\n":
                out.append(" ")
                i += 1
        elif c == "/" and i + 1 < n and src[i + 1] == "*":
            out.append("  ")
            i += 2
            while i + 1 < n and not (src[i] == "*" and src[i + 1] == "/"):
                out.append("\n" if src[i] == "\n" else " ")
                i += 1
            if i + 1 < n:
                out.append("  ")
                i += 2
            else:
                i = n
        else:
            out.append(c)
            i += 1
    return "".join(out)


def find_matching(text: str, open_idx: int, open_ch: str, close_ch: str) -> int:
    depth = 0
    i = open_idx
    n = len(text)
    while i < n:
        ch = text[i]
        if ch == '"' or ch == "'":
            q = ch
            i += 1
            while i < n:
                if text[i] == "\\" and i + 1 < n:
                    i += 2
                elif text[i] == q:
                    i += 1
                    break
                else:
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


def extract_function_with_header(src: str, name: str) -> Optional[Tuple[str, str, str]]:
    """Return (template_and_sig, params_str, body_str) for function definition `name`."""
    pat = re.compile(rf"\b{re.escape(name)}\s*\(")
    for m in pat.finditer(src):
        lparen = m.end() - 1
        rparen = find_matching(src, lparen, "(", ")")
        if rparen < 0:
            continue
        tail = src[rparen + 1:]
        m_brace = re.match(r"\s*(?:noexcept\s*)?(?:const\s*)?\{", tail)
        if not m_brace:
            continue
        lbrace = rparen + 1 + m_brace.end() - 1
        rbrace = find_matching(src, lbrace, "{", "}")
        if rbrace < 0:
            continue
        # Walk backwards up to 8 lines for template<...> and attributes.
        line_start = src.rfind("\n", 0, m.start()) + 1
        prefix_start = line_start
        for _ in range(8):
            if prefix_start <= 0:
                break
            prev_nl = prefix_start - 1  # '\n' ending the previous line
            prev_line_start = src.rfind("\n", 0, prev_nl) + 1
            prev_line = src[prev_line_start:prev_nl].strip()
            if not prev_line or prev_line.endswith(";") or prev_line.endswith("}") or prev_line.startswith("#"):
                break
            prefix_start = prev_line_start
        header = src[prefix_start:rparen + 1]
        params = src[lparen + 1:rparen]
        body = src[lbrace:rbrace + 1]
        return header, params, body
    return None


def extract_decl_params(src: str, name: str) -> Optional[Tuple[int, str]]:
    """Return (start_idx, params_str) for a C++ declaration `void name(...);`."""
    pat = re.compile(rf"\bvoid\s+{re.escape(name)}\s*\(")
    for m in pat.finditer(src):
        lparen = m.end() - 1
        rparen = find_matching(src, lparen, "(", ")")
        if rparen < 0:
            continue
        after = src[rparen + 1:].lstrip()
        if after.startswith(";"):
            return m.start(), src[lparen + 1:rparen]
    return None


def is_inside_musa_guard(src: str, pos: int) -> bool:
    """Verify `pos` lies inside an active `#if defined(__MUSA_BUILD__)` block."""
    depth = 0
    musa_depths: List[int] = []
    cur = 0
    for line in src.splitlines(keepends=True):
        if cur > pos:
            break
        s = line.strip()
        if s.startswith("#if"):
            depth += 1
            if re.search(r"defined\s*\(\s*__MUSA_BUILD__\s*\)", s) and not re.search(r"!\s*defined\s*\(\s*__MUSA_BUILD__\s*\)", s):
                musa_depths.append(depth)
        elif s.startswith("#else") or s.startswith("#elif"):
            if musa_depths and musa_depths[-1] == depth:
                musa_depths.pop()
            if s.startswith("#elif") and re.search(r"defined\s*\(\s*__MUSA_BUILD__\s*\)", s):
                musa_depths.append(depth)
        elif s.startswith("#endif"):
            if musa_depths and musa_depths[-1] == depth:
                musa_depths.pop()
            depth = max(0, depth - 1)
        cur += len(line)
    return bool(musa_depths)


def split_top_level_args(arg_str: str) -> List[str]:
    args: List[str] = []
    cur: List[str] = []
    depth_p = depth_b = depth_a = 0
    i = 0
    n = len(arg_str)
    while i < n:
        ch = arg_str[i]
        if ch in ('"', "'"):
            q = ch
            cur.append(ch)
            i += 1
            while i < n:
                cur.append(arg_str[i])
                if arg_str[i] == "\\" and i + 1 < n:
                    i += 1
                    cur.append(arg_str[i])
                elif arg_str[i] == q:
                    i += 1
                    break
                i += 1
            continue
        if ch == "(":
            depth_p += 1
        elif ch == ")":
            depth_p -= 1
        elif ch == "{":
            depth_b += 1
        elif ch == "}":
            depth_b -= 1
        elif ch == "," and depth_p == 0 and depth_b == 0 and depth_a == 0:
            args.append("".join(cur).strip())
            cur = []
            i += 1
            continue
        cur.append(ch)
        i += 1
    tail = "".join(cur).strip()
    if tail:
        args.append(tail)
    return args


def extract_template_int_params(header: str) -> List[Tuple[str, Optional[int]]]:
    m = re.search(r"template\s*<([^>]+)>", header)
    if not m:
        return []
    out: List[Tuple[str, Optional[int]]] = []
    for part in split_top_level_args(m.group(1)):
        pm = re.match(r"int\s+([A-Za-z_]\w*)(?:\s*=\s*(-?\d+))?$", part.strip())
        if pm:
            out.append((pm.group(1), int(pm.group(2)) if pm.group(2) is not None else None))
    return out


# =============================================================================
# 2. Static & Structural Contract Auditors (R1..R5)
# =============================================================================

def audit_r1_body_and_hottail(saw4_hip: str) -> List[Violation]:
    clean = strip_cpp_comments(saw4_hip)
    errs: List[Violation] = []

    fn = extract_function_with_header(clean, "q4_prep_5in1_body")
    if not fn:
        return [Violation("R1_BODY_TEMPLATE_AND_HOTTAIL", "R1_MISSING_BODY", "q4_prep_5in1_body not found")]
    header, _params, body = fn

    tparams = dict(extract_template_int_params(header))
    head_p = next((k for k, v in tparams.items() if v == 16 and "HEAD" in k.upper()), None)
    kv_p = next((k for k, v in tparams.items() if v == 2 and "KV" in k.upper()), None)
    if not head_p or not kv_p:
        errs.append(Violation(
            "R1_BODY_TEMPLATE_AND_HOTTAIL",
            "R1_BODY_NOT_TEMPLATED",
            f"q4_prep_5in1_body must template int N_HEAD = 16, int N_KV = 2; found int template params={tparams}",
        ))
        return errs

    # Reject hardcoded (16, 2) literals in q4_prep_5in1_body.
    forbidden_patterns = [
        ("R1_HARDCODE_BLK_LT_16", r"\bblk\s*<\s*16\b"),
        ("R1_HARDCODE_BLK_LT_20", r"\bblk\s*<\s*20\b"),
        ("R1_HARDCODE_BLK_GE_18", r"\bblk\s*>=\s*18\b"),
        ("R1_HARDCODE_BLK_SUB_16", r"\bblk\s*-\s*16\b"),
        ("R1_HARDCODE_BLK_SUB_18", r"\bblk\s*-\s*18\b"),
        ("R1_HARDCODE_BLK_EQ_20", r"\bblk\s*==\s*20\b"),
        ("R1_HARDCODE_SLOT_MUL_2", r"\bslot\s*\*\s*2u?\b"),
    ]
    for code, pat in forbidden_patterns:
        if re.search(pat, body):
            errs.append(Violation("R1_BODY_TEMPLATE_AND_HOTTAIL", code, f"Forbidden hardcoded literal matching /{pat}/ in q4_prep_5in1_body"))

    # Hot-plane index must multiply slot by N_KV (or size_t(N_KV)).
    if not re.search(rf"\bslot\s*\*\s*(?:size_t\s*\(\s*)?{re.escape(kv_p)}\s*\)?\s*\+\s*(?:size_t\s*\(\s*)?kvh", body):
        errs.append(Violation(
            "R1_BODY_TEMPLATE_AND_HOTTAIL",
            "R1_HOT_PLANE_STRIDE_MISSING",
            f"hot_plane index in q4_prep_5in1_body must use slot * size_t({kv_p}) + kvh",
        ))

    # Every call to saw4_encode_hot_row_256 and saw4_encode_y_256 inside q4_prep_5in1_body must pass kv_p, never literal 2.
    for callee, kv_arg_idx in (("saw4_encode_hot_row_256", 3), ("saw4_encode_y_256", 4)):
        calls = list(re.finditer(rf"\b{callee}\s*\(", body))
        if not calls:
            errs.append(Violation("R1_BODY_TEMPLATE_AND_HOTTAIL", f"R1_MISSING_{callee}", f"{callee} missing from q4_prep_5in1_body"))
        for m in calls:
            rp = find_matching(body, m.end() - 1, "(", ")")
            if rp < 0:
                continue
            args = split_top_level_args(body[m.end():rp])
            if len(args) <= kv_arg_idx:
                errs.append(Violation("R1_BODY_TEMPLATE_AND_HOTTAIL", "R1_BAD_ENCODE_ARITY", f"{callee} unexpected arg count {len(args)}"))
                continue
            kv_arg = args[kv_arg_idx].strip()
            if kv_arg in ("2", "2u") or kv_p not in kv_arg:
                errs.append(Violation(
                    "R1_BODY_TEMPLATE_AND_HOTTAIL",
                    f"R1_HARDCODE_KV_IN_{callee}",
                    f"{callee} arg[{kv_arg_idx}] must pass {kv_p}, got `{kv_arg}`",
                ))

    # Verify hot-tail maintenance kernels stay dynamic on kv_heads (never hardcode slot*2u).
    for mk in ("saw4_flush_hot_range_musa_kernel", "saw4_fill_hot_from_kv_musa_kernel", "saw4_restore_hot_from_saw_musa_kernel"):
        mfn = extract_function_with_header(clean, mk)
        if not mfn:
            errs.append(Violation("R1_BODY_TEMPLATE_AND_HOTTAIL", "R1_MISSING_MAINT_KERNEL", f"Missing {mk}"))
        else:
            if re.search(r"\bslot\s*\*\s*2u?\b", mfn[2]):
                errs.append(Violation("R1_BODY_TEMPLATE_AND_HOTTAIL", "R1_MAINT_HARDCODE_SLOT2", f"{mk} hardcodes slot*2"))

    return errs


def audit_r2_four_kernels_and_strides(saw4_hip: str) -> List[Violation]:
    clean = strip_cpp_comments(saw4_hip)
    errs: List[Violation] = []

    for kname in FOUR_KERNELS:
        fn = extract_function_with_header(clean, kname)
        if not fn:
            errs.append(Violation("R2_FOUR_KERNELS_STRIDE_AND_CTAS", "R2_MISSING_KERNEL", f"Kernel {kname} not found"))
            continue
        header, _params, body = fn
        tparams = dict(extract_template_int_params(header))
        head_p = next((k for k, v in tparams.items() if v == 16 and "HEAD" in k.upper()), None)
        kv_p = next((k for k, v in tparams.items() if v == 2 and "KV" in k.upper()), None)
        if not head_p or not kv_p:
            errs.append(Violation(
                "R2_FOUR_KERNELS_STRIDE_AND_CTAS",
                "R2_KERNEL_NOT_TEMPLATED",
                f"{kname} must template int N_HEAD = 16, int N_KV = 2; found {tparams}",
            ))
            continue

        # Must forward <..., N_HEAD, N_KV> into q4_prep_5in1_body.
        body_calls = list(re.finditer(r"\bq4_prep_5in1_body\s*(?:<([^>]+)>)?\s*\(", body))
        if not body_calls:
            errs.append(Violation("R2_FOUR_KERNELS_STRIDE_AND_CTAS", "R2_NO_BODY_CALL", f"{kname} does not call q4_prep_5in1_body"))
        for bc in body_calls:
            tpl = bc.group(1) or ""
            if head_p not in tpl or kv_p not in tpl:
                errs.append(Violation(
                    "R2_FOUR_KERNELS_STRIDE_AND_CTAS",
                    "R2_BODY_TPL_NOT_FORWARDED",
                    f"{kname} calls q4_prep_5in1_body<{tpl}> without forwarding {head_p}, {kv_p}",
                ))

        # Multi-row kernels must NOT hardcode 8192u / 512u / 4096u row strides or blk < 16 / 20.
        if kname != "q4_prep_5in1_musa_kernel":
            for code, pat in (
                ("R2_HARDCODE_QG_8192", r"\*\s*8192u?\b"),
                ("R2_HARDCODE_KV_512", r"\b(?:kraw|vraw)\s*\+\s*[^;,\n]*\*\s*512u?\b"),
                ("R2_HARDCODE_QOUT_4096", r"\bq_out\s*\+\s*[^;,\n]*\*\s*4096u?\b"),
                ("R2_HARDCODE_BLK_16", r"\bblk\s*(?:<|>=)\s*16\b"),
                ("R2_HARDCODE_BLK_20", r"\bblk\s*(?:<|==)\s*20\b"),
            ):
                if re.search(pat, body):
                    errs.append(Violation(
                        "R2_FOUR_KERNELS_STRIDE_AND_CTAS",
                        code,
                        f"{kname} retains hardcoded (16,2) stride/block literal matching /{pat}/",
                    ))

    # Host wrapper `q4_prep_5in1_rows_host_musa` chunk base pointer arithmetic must ALSO scale by n_head / n_kv!
    rh = extract_function_with_header(clean, "q4_prep_5in1_rows_host_musa")
    if rh:
        _, _, rh_body = rh
        for code, pat in (
            ("R2_HOST_CHUNK_HARDCODE_QG_8192", r"\bqg\s*\+\s*[^,\n]*\*\s*8192u?\b"),
            ("R2_HOST_CHUNK_HARDCODE_KV_512", r"\b(?:kraw|vraw)\s*\+\s*[^,\n]*\*\s*512u?\b"),
            ("R2_HOST_CHUNK_HARDCODE_QOUT_4096", r"\bq_out\s*\+\s*[^,\n]*\*\s*4096u?\b"),
        ):
            if re.search(pat, rh_body):
                errs.append(Violation(
                    "R2_FOUR_KERNELS_STRIDE_AND_CTAS",
                    code,
                    f"q4_prep_5in1_rows_host_musa chunk loop hardcodes (16,2) base offset /{pat}/ (breaks rows=5..8!)",
                ))

    # All 4 wrappers must instantiate both (16, 2) and (8, 1) (directly or via a dispatch helper)
    # and never hardcode 21u : 20u unconditionally.
    has_file_half_inst = bool(re.search(r"<\s*(?:(?:true|false)\s*,\s*)?8\s*,\s*1\s*>", clean)) or bool(
        re.search(r"\bn_head\s*==\s*8\b[^\n;]*\bn_kv\s*==\s*1\b", clean)
    )
    for wname in FOUR_WRAPPERS:
        wfn = extract_function_with_header(clean, wname)
        if not wfn:
            errs.append(Violation("R2_FOUR_KERNELS_STRIDE_AND_CTAS", "R2_MISSING_WRAPPER", f"Wrapper {wname} not found"))
            continue
        _, _, wbody = wfn
        # Accept direct `<..., 8, 1>`, or `<..., kNH, kNK>` / helper dispatch combined with (8, 1) instantiation.
        has_half_inst = bool(re.search(r"<\s*(?:(?:true|false)\s*,\s*)?8\s*,\s*1\s*>", wbody)) or (
            has_file_half_inst and bool(re.search(r"<\s*(?:[A-Za-z_]\w*\s*,\s*)?[A-Za-z_]\w*\s*,\s*[A-Za-z_]\w*\s*>", wbody)
                                        or re.search(r"\bdispatch\w*\s*\(", wbody, flags=re.I))
        )
        if not has_half_inst:
            errs.append(Violation(
                "R2_FOUR_KERNELS_STRIDE_AND_CTAS",
                "R2_MISSING_HALF_INSTANTIATION",
                f"Wrapper {wname} does not instantiate or dispatch kernel with (8, 1)",
            ))
        # Reject unconditional 21u : 20u CTA count when n_head==8, n_kv==1.
        if re.search(r"\?\s*21u?\s*:\s*20u?\b", wbody):
            errs.append(Violation(
                "R2_FOUR_KERNELS_STRIDE_AND_CTAS",
                "R2_HARDCODE_CTAS_21_20",
                f"Wrapper {wname} still hardcodes `? 21u : 20u` instead of computing n_head + 2*n_kv + has_idx (11/10 for (8,1))",
            ))

    return errs


def audit_r3_wrappers_compat_and_fail_closed(saw4_hpp: str, saw4_hip: str) -> List[Violation]:
    errs: List[Violation] = []
    clean_hpp = strip_cpp_comments(saw4_hpp)
    clean_hip = strip_cpp_comments(saw4_hip)

    # Collect names of any local host helper functions that fail-closed (abort/throw) on bad geom.
    fail_closed_helpers: set = set()
    for hm in re.finditer(r"\b(?:void|bool|int)\s+([A-Za-z_]\w*)\s*\([^)]*\)\s*(?:noexcept\s*)?\{", clean_hip):
        hname = hm.group(1)
        if hname in FOUR_WRAPPERS:
            continue
        rb = find_matching(clean_hip, hm.end() - 1, "{", "}")
        if rb >= 0:
            hbody = clean_hip[hm.end() - 1:rb + 1]
            if re.search(r"\b(?:std::)?abort\s*\(\s*\)|\bthrow\s+", hbody) and (
                "n_head" in hm.group(0) or "n_kv" in hm.group(0) or "16" in hbody or "8" in hbody
            ):
                fail_closed_helpers.add(hname)

    for wname in FOUR_WRAPPERS:
        decl = extract_decl_params(clean_hpp, wname)
        if not decl:
            errs.append(Violation("R3_WRAPPERS_COMPAT_AND_FAIL_CLOSED", "R3_HPP_DECL_MISSING", f"{wname} missing in saw4_gpu.hpp"))
        else:
            pos, pstr = decl
            if not is_inside_musa_guard(saw4_hpp, pos):
                errs.append(Violation("R3_WRAPPERS_COMPAT_AND_FAIL_CLOSED", "R3_HPP_NOT_MUSA_GUARDED", f"{wname} not inside #if defined(__MUSA_BUILD__)"))
            params = split_top_level_args(pstr)
            if len(params) < 2 or not re.match(r"int\s+\w+\s*=\s*16$", params[-2]) or not re.match(r"int\s+\w+\s*=\s*2$", params[-1]):
                errs.append(Violation(
                    "R3_WRAPPERS_COMPAT_AND_FAIL_CLOSED",
                    "R3_HPP_DEFAULT_PARAMS_BAD",
                    f"{wname} in saw4_gpu.hpp must end with `int n_head = 16, int n_kv = 2`; got tail={params[-2:]}",
                ))

        wfn = extract_function_with_header(clean_hip, wname)
        if not wfn:
            errs.append(Violation("R3_WRAPPERS_COMPAT_AND_FAIL_CLOSED", "R3_HIP_DEF_MISSING", f"{wname} missing in saw4.hip"))
            continue
        _, pstr, wbody = wfn
        params = split_top_level_args(pstr)
        if len(params) < 2 or not re.match(r"int\s+\w+(?:\s*=\s*16)?$", params[-2]) or not re.match(r"int\s+\w+(?:\s*=\s*2)?$", params[-1]):
            errs.append(Violation(
                "R3_WRAPPERS_COMPAT_AND_FAIL_CLOSED",
                "R3_HIP_PARAMS_BAD",
                f"{wname} in saw4.hip must end with `int n_head, int n_kv`; got tail={params[-2:]}",
            ))
            continue
        # Must fail-closed directly or via a validated fail-closed helper (also verified at runtime by fork()+SIGABRT in R6).
        has_fail_closed = bool(re.search(r"\b(?:std::)?abort\s*\(\s*\)|\bthrow\s+", wbody)) or any(
            re.search(rf"\b{re.escape(h)}\s*(?:<[^>]*>)?\s*\(", wbody) for h in fail_closed_helpers
        )
        if not has_fail_closed:
            errs.append(Violation(
                "R3_WRAPPERS_COMPAT_AND_FAIL_CLOSED",
                "R3_NO_FAIL_CLOSED",
                f"{wname} in saw4.hip must fail-closed (stderr + std::abort() or throw) on unsupported (n_head, n_kv)",
            ))

    return errs


def audit_r4_seams_q4geometry_weak_hook(seams_cpp: str) -> List[Violation]:
    clean = strip_cpp_comments(seams_cpp)
    errs: List[Violation] = []

    weak_decl_pat = re.compile(
        r'extern\s+"C"\s+(?:'
        r'(?:__attribute__\s*\(\s*\(\s*weak\s*\)\s*\)\s+)?void\s+herd_musa_sym_tp2_on_q4_geometry\s*\(\s*void\s*\*(?:\s*\w+)?\s*\)\s*(?:noexcept\s*)?(?:__attribute__\s*\(\s*\(\s*weak\s*\)\s*\)\s*)?;'
        r')'
    )
    decl_m = weak_decl_pat.search(clean)
    if not decl_m or "__attribute__" not in decl_m.group(0) or "weak" not in decl_m.group(0) or "noexcept" not in decl_m.group(0):
        errs.append(Violation(
            "R4_SEAMS_Q4GEOMETRY_WEAK_HOOK",
            "R4_MISSING_WEAK_DECL",
            'seams_cuda.cpp missing `extern "C" void herd_musa_sym_tp2_on_q4_geometry(void*) noexcept __attribute__((weak));`',
        ))

    q4g = extract_function_with_header(clean, "q4geometry")
    if not q4g:
        errs.append(Violation("R4_SEAMS_Q4GEOMETRY_WEAK_HOOK", "R4_MISSING_Q4GEOMETRY", "q4geometry not found"))
        return errs
    _, _, body = q4g

    orig_m = re.search(r"\boriginal_q4geometry\s*\(\s*e\s*\)", body)
    idx_chk = body.find("incompatible QSA indexer geometry")
    # Locate the `if (!q4compressed(e)) { ... }` early-return block inside q4geometry if present.
    early_span: Optional[Tuple[int, int]] = None
    em = re.search(r"\bif\s*\(\s*!\s*q4compressed\s*\(\s*e\s*\)\s*\)\s*\{", body)
    if em:
        lb = em.end() - 1
        rb = find_matching(body, lb, "{", "}")
        if rb >= 0 and "return;" in body[lb:rb + 1]:
            early_span = (lb, rb + 1)

    in_q4g_calls = list(re.finditer(r"\bherd_musa_sym_tp2_on_q4_geometry\s*\(\s*e\s*\)", body))
    if not in_q4g_calls:
        errs.append(Violation("R4_SEAMS_Q4GEOMETRY_WEAK_HOOK", "R4_HOOK_NOT_CALLED_IN_Q4GEOMETRY", "q4geometry must invoke herd_musa_sym_tp2_on_q4_geometry(e)"))
    else:
        tail_calls = 0
        early_calls = 0
        for cm in in_q4g_calls:
            if not orig_m or cm.start() < orig_m.end():
                errs.append(Violation("R4_SEAMS_Q4GEOMETRY_WEAK_HOOK", "R4_HOOK_BEFORE_ORIGINAL", "hook must run AFTER original_q4geometry(e)"))
            before_call = body[max(0, cm.start() - 120):cm.start()]
            if not re.search(r"\bif\s*\([^)]*herd_musa_sym_tp2_on_q4_geometry", before_call):
                errs.append(Violation(
                    "R4_SEAMS_Q4GEOMETRY_WEAK_HOOK",
                    "R4_MISSING_WEAK_NULL_GUARD",
                    "weak symbol call herd_musa_sym_tp2_on_q4_geometry(e) MUST be null-guarded `if (herd_musa_sym_tp2_on_q4_geometry)`",
                ))
            if early_span and early_span[0] <= cm.start() < early_span[1]:
                early_calls += 1
            elif idx_chk >= 0 and cm.start() > idx_chk:
                tail_calls += 1
            else:
                errs.append(Violation(
                    "R4_SEAMS_Q4GEOMETRY_WEAK_HOOK",
                    "R4_HOOK_BEFORE_GEOM_CHECKS",
                    "herd_musa_sym_tp2_on_q4_geometry(e) must only run at the END of q4geometry (or inside `!q4compressed(e)` early-return)",
                ))
        if tail_calls != 1:
            errs.append(Violation(
                "R4_SEAMS_Q4GEOMETRY_WEAK_HOOK",
                "R4_TAIL_HOOK_COUNT_BAD",
                f"Expected exactly 1 hook call at the tail of q4geometry after geometry validation; found {tail_calls}",
            ))
        if early_calls > 1:
            errs.append(Violation(
                "R4_SEAMS_Q4GEOMETRY_WEAK_HOOK",
                "R4_EARLY_HOOK_DUPLICATE",
                f"Expected at most 1 hook call inside `!q4compressed(e)` early-return; found {early_calls}",
            ))

    # Every call in the entire file must live inside q4geometry (no stray calls elsewhere!).
    all_real_calls = [m for m in re.finditer(r"\bherd_musa_sym_tp2_on_q4_geometry\s*\(", clean)
                      if not re.match(r"\s*void\s*\*", clean[m.end():])]
    if len(all_real_calls) != len(in_q4g_calls):
        errs.append(Violation(
            "R4_SEAMS_Q4GEOMETRY_WEAK_HOOK",
            "R4_STRAY_HOOK_OUTSIDE_Q4GEOMETRY",
            f"Found stray herd_musa_sym_tp2_on_q4_geometry call(s) outside q4geometry: total={len(all_real_calls)} vs in_q4geometry={len(in_q4g_calls)}",
        ))

    return errs


# Metadata for the 9 historical (16, 2) guard sites in seams_cuda.cpp.
# Each entry: (site_id, enclosing_func, kind, cond_must_contain, body_must_contain, is_reject_if_true)
#   kind in {"if", "const_bool", "return"}
NINE_GUARD_SPECS: Tuple[Tuple[str, str, str, Tuple[str, ...], Tuple[str, ...], bool], ...] = (
    ("G1_hot_tail_init", "q4_hot_tail_init", "if", ("q4_hot_tail_enabled",), (), True),
    ("G2_q4alloc_overflow", "q4alloc", "if", ("opt_.batch",), ("q4_overflow_score",), False),
    ("G3_q4rows_5in1_device", "q4rows", "const_bool", ("use_qsa_5in1_rows",), (), False),
    ("G4_q4rows_5in1_host", "q4rows", "const_bool", ("use_qsa_5in1_rows_host",), (), False),
    ("G5_q4rows_compact_decode", "q4rows", "if", ("decode_slots",), (), True),
    ("G6_q4attn_fused_mixed_prep", "q4attn", "if", ("qsa_5in1_single_on", "e->xn_"), (), False),
    ("G7_q4attn_5in1_single_win", "q4attn", "if", ("qsa_5in1_single_on", "n >= 1", "n <= 8"), (), False),
    ("G8_hachi_plan_batch_graph", "plan_batch_graph", "if", ("head_dim_", "slots < 1"), (), True),
    ("G9_hachi_multi_draft_v2", "multi_draft_active_v2", "return", ("rows_ >= 4", "head_dim_ == 256"), (), False),
)


def extract_helper_geom_functions(clean_seams: str) -> str:
    """Extract any small inline/static bool helper functions referencing n_head/n_kv or head/kv."""
    helpers: List[str] = []
    pat = re.compile(r"(?:static\s+)?(?:inline\s+|constexpr\s+)*bool\s+([A-Za-z_]\w*)\s*\(([^)]*)\)\s*(?:noexcept\s*)?\{")
    for m in pat.finditer(clean_seams):
        fname = m.group(1)
        if fname in ("q4compressed", "q4_hot_tail_enabled", "q4_hot_tail_has", "q4_hot_tail_ptrs",
                     "plan_batch_graph", "multi_draft_active_v2"):
            continue
        lbrace = m.end() - 1
        rbrace = find_matching(clean_seams, lbrace, "{", "}")
        if rbrace < 0:
            continue
        body = clean_seams[lbrace:rbrace + 1]
        if ("16" in body and "8" in body and ("2" in body or "1" in body)) or ("n_head" in m.group(2) and "n_kv" in m.group(2)):
            # Only pull pure geometry predicates (no external engine dependencies beyond head/kv).
            if not re.search(r"\b(?:providers|bh::|cuda|q4_hot_tail_map|std::getenv|saw\s*\()", body):
                helpers.append(clean_seams[m.start():rbrace + 1])
    return "\n".join(helpers)


def _norm_ws(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()


def extract_guard_expr(
    func_body: str,
    kind: str,
    cond_must: Tuple[str, ...],
    body_must: Tuple[str, ...],
) -> Optional[str]:
    """Balanced-delimiter extractor for `if (...)`, `const bool <var> = ...;`, or `return ...;`."""
    if kind == "const_bool":
        var = cond_must[0]
        m = re.search(rf"\bconst\s+bool\s+{re.escape(var)}\s*=\s*([^;]+);", func_body, flags=re.S)
        return m.group(1).strip() if m else None
    if kind == "return":
        for m in re.finditer(r"\breturn\s+([^;]+);", func_body, flags=re.S):
            norm = _norm_ws(m.group(1))
            if all(tok in norm for tok in cond_must):
                return m.group(1).strip()
        return None
    # kind == "if": walk every `if (` with exact balanced parentheses and optional `{ ... }` block.
    for m in re.finditer(r"\bif\s*\(", func_body):
        lp = m.end() - 1
        rp = find_matching(func_body, lp, "(", ")")
        if rp < 0:
            continue
        cond = func_body[lp + 1:rp].strip()
        norm_cond = _norm_ws(cond)
        if not all(tok in norm_cond for tok in cond_must):
            continue
        if body_must:
            after = func_body[rp + 1:].lstrip()
            if after.startswith("{"):
                lb = func_body.find("{", rp + 1)
                rb = find_matching(func_body, lb, "{", "}")
                blk = func_body[lb:rb + 1] if rb >= 0 else ""
            else:
                semi = func_body.find(";", rp + 1)
                blk = func_body[rp + 1:semi + 1] if semi >= 0 else ""
            if not all(tok in blk for tok in body_must):
                continue
        return cond
    return None


def evaluate_seams_nine_guards_cpp(seams_cpp: str) -> Tuple[List[Violation], Dict[str, Dict[Tuple[int, int], bool]]]:
    """Compile and execute all 9 seams_cuda.cpp guard expressions across valid & invalid (n_head, n_kv)."""
    clean = strip_cpp_comments(seams_cpp)
    errs: List[Violation] = []
    truth: Dict[str, Dict[Tuple[int, int], bool]] = {}

    extracted: List[Tuple[str, str, bool]] = []
    for site_id, fname, kind, cond_must, body_must, is_reject in NINE_GUARD_SPECS:
        fn = extract_function_with_header(clean, fname)
        if not fn:
            errs.append(Violation("R5_SEAMS_NINE_GUARDS_PASSTHROUGH_HOTTAIL", f"R5_MISSING_FN_{fname}", f"Function {fname} not found"))
            continue
        expr = extract_guard_expr(fn[2], kind, cond_must, body_must)
        if not expr:
            errs.append(Violation("R5_SEAMS_NINE_GUARDS_PASSTHROUGH_HOTTAIL", f"R5_MISSING_GUARD_{site_id}", f"Guard anchor {site_id} not found in {fname}"))
            continue
        extracted.append((site_id, expr, is_reject))

    if not extracted:
        return errs, truth

    helpers_cpp = extract_helper_geom_functions(clean)
    # Build a self-contained C++17 evaluator stub where every non-geometry flag is set to the neutral
    # "allow" value so the boolean outcome depends purely on (n_head, n_kv).
    cases_cpp: List[str] = []
    for site_id, expr, is_reject in extracted:
        # Handle `e.` vs `e->` seamlessly by exposing `e` as pointer or reference as needed.
        uses_dot = bool(re.search(r"\be\.", expr)) and not bool(re.search(r"\be->", expr))
        bind = "MockQwen4& e = eng;" if uses_dot else "MockQwen4* e = &eng;"
        allowed_expr = f"!({expr})" if is_reject else f"({expr})"
        cases_cpp.append(f"""
        {{
            {bind}
            bool allowed = {allowed_expr};
            std::printf("{site_id} %d %d %d\\n", nh, nk, allowed ? 1 : 0);
        }}
        """)

    driver_src = f"""
#include <cstdio>
#include <cstdint>
#include <algorithm>

struct MockOpt {{ int batch = 2; }};
struct MockBlock {{ int idx_block = 4; }};
struct MockQwen4 {{
    int n_head_ = 16;
    int n_kv_ = 2;
    int head_dim_ = 256;
    int idx_dim_ = 128;
    int rows_ = 8;
    float* xn_ = reinterpret_cast<float*>(0x1000);
    float* score_ = reinterpret_cast<float*>(0x2000);
    void* st_ = nullptr;
    MockOpt opt_{{}};
}};
namespace strata {{ namespace poly {{ using Qwen4 = MockQwen4; }} }}
using Qwen4 = MockQwen4;

static bool q4_hot_tail_enabled() {{ return true; }}
static bool saw() {{ return true; }}
static bool q4compressed(const MockQwen4*) {{ return true; }}
static bool providers[2] = {{true, true}};
struct BaseCfg {{ bool enabled = true; }};
static BaseCfg base_cfg{{true}};
namespace bh {{
    static int q4_batch_attn_graph_dummy = 1;
    static int* q4_batch_attn_graph = &q4_batch_attn_graph_dummy;
    namespace qh {{
        static bool decode_slots(int, int, float*, size_t, float, void*) {{ return true; }}
    }}
}}

{helpers_cpp}

int main() {{
    const int geoms[][2] = {{
        {{16, 2}}, {{8, 1}},
        {{16, 1}}, {{8, 2}}, {{12, 2}}, {{4, 1}}, {{32, 4}}, {{0, 0}}, {{8, 0}}, {{-8, -1}}
    }};
    const bool qsa_5in1_on = true;
    const bool qsa_5in1_single_on = true;
    const bool any_sparse = false;
    const bool pair_only = true;
    const bool at = true;
    const bool axes = false;
    const bool sparse = false;
    const bool allow_sparse_fused = !sparse;
    const int n = 2;
    const int dim = 256;
    const int dense_rows = 2;
    const bool any_images = false;
    const size_t score_need = 1;
    const size_t score_floats = 100;
    const bool overflow = false;
    const int compact = 0, compact_count = 1;
    const float scale = 1.0f;
    const int slots = 2, count = 2;
    MockBlock b{{4}};

    for (const auto& g : geoms) {{
        const int nh = g[0], nk = g[1];
        MockQwen4 eng;
        eng.n_head_ = nh;
        eng.n_kv_ = nk;
        // For G4 (non-graph), flip q4_batch_attn_graph temporarily around G4 if needed:
        // Actually handle G3 vs G4 cleanly by masking `!bh::q4_batch_attn_graph` below.
        {"".join(
            c.replace("!bh::q4_batch_attn_graph", "true")
             .replace("bh::q4_batch_attn_graph", "true")
            for c in cases_cpp
        )}
    }}
    return 0;
}}
"""
    with tempfile.TemporaryDirectory(prefix="cdm10b_qsa_guards_") as td:
        cpp_path = Path(td) / "eval_guards.cpp"
        exe_path = Path(td) / "eval_guards"
        cpp_path.write_text(driver_src, encoding="utf-8")
        comp = subprocess.run(
            ["g++", "-std=c++20", "-O1", str(cpp_path), "-o", str(exe_path)],
            capture_output=True, text=True, timeout=30,
        )
        if comp.returncode != 0:
            errs.append(Violation(
                "R5_SEAMS_NINE_GUARDS_PASSTHROUGH_HOTTAIL",
                "R5_GUARD_EVAL_COMPILE_FAIL",
                f"Failed to compile seams_cuda.cpp guard evaluator: {comp.stderr[:600]}",
            ))
            return errs, truth
        run = subprocess.run([str(exe_path)], capture_output=True, text=True, timeout=15)
        if run.returncode != 0:
            errs.append(Violation(
                "R5_SEAMS_NINE_GUARDS_PASSTHROUGH_HOTTAIL",
                "R5_GUARD_EVAL_RUN_FAIL",
                f"Guard evaluator exited {run.returncode}: {run.stderr[:400]}",
            ))
            return errs, truth

    for line in run.stdout.strip().splitlines():
        parts = line.split()
        if len(parts) != 4:
            continue
        sid, nh_s, nk_s, al_s = parts
        truth.setdefault(sid, {})[(int(nh_s), int(nk_s))] = (al_s == "1")

    for sid, table in truth.items():
        for g in SUPPORTED_GEOMS:
            if not table.get(g, False):
                errs.append(Violation(
                    "R5_SEAMS_NINE_GUARDS_PASSTHROUGH_HOTTAIL",
                    f"R5_GUARD_REJECTS_SUPPORTED_{sid}_{g[0]}x{g[1]}",
                    f"Guard {sid} rejected valid geometry {g}",
                ))
        for g in INVALID_GEOMS:
            if table.get(g, False):
                errs.append(Violation(
                    "R5_SEAMS_NINE_GUARDS_PASSTHROUGH_HOTTAIL",
                    f"R5_GUARD_ALLOWS_INVALID_{sid}_{g[0]}x{g[1]}",
                    f"Guard {sid} over-permissively ACCEPTED invalid geometry {g}!",
                ))

    return errs, truth


def audit_r5_seams_passthrough_and_hottail(seams_cpp: str) -> List[Violation]:
    clean = strip_cpp_comments(seams_cpp)
    errs, _ = evaluate_seams_nine_guards_cpp(seams_cpp)

    # Verify all 4 q4_prep_5in1_* call sites explicitly pass e->n_head_, e->n_kv_.
    expected_calls = (
        ("q4_prep_5in1_rows_device_musa", 20),
        ("q4_prep_5in1_rows_host_musa", 20),
        ("q4_prep_5in1_musa", 26),
        ("q4_prep_5in1_window_musa", 27),
    )
    for callee, expected_arity in expected_calls:
        calls = list(re.finditer(rf"\b{callee}\s*\(", clean))
        if not calls:
            errs.append(Violation("R5_SEAMS_NINE_GUARDS_PASSTHROUGH_HOTTAIL", f"R5_MISSING_CALL_{callee}", f"{callee} call not found in seams_cuda.cpp"))
            continue
        for m in calls:
            rp = find_matching(clean, m.end() - 1, "(", ")")
            if rp < 0:
                continue
            args = split_top_level_args(clean[m.end():rp])
            if len(args) != expected_arity:
                errs.append(Violation(
                    "R5_SEAMS_NINE_GUARDS_PASSTHROUGH_HOTTAIL",
                    f"R5_PASSTHROUGH_ARITY_{callee}",
                    f"{callee} call must explicitly pass e->n_head_, e->n_kv_ ({expected_arity} args); got {len(args)} args (tail={args[-2:]})",
                ))
                continue
            if "n_head_" not in args[-2] or "n_kv_" not in args[-1]:
                errs.append(Violation(
                    "R5_SEAMS_NINE_GUARDS_PASSTHROUGH_HOTTAIL",
                    f"R5_PASSTHROUGH_ARGS_{callee}",
                    f"{callee} tail args must pass e->n_head_, e->n_kv_; got {args[-2:]}",
                ))

    # Verify Q4HotTailArena allocation, ptr calculation, copy_seq, flush, restore are all dynamic in e->n_kv_.
    ht_init = extract_function_with_header(clean, "q4_hot_tail_init")
    if not ht_init:
        errs.append(Violation("R5_SEAMS_NINE_GUARDS_PASSTHROUGH_HOTTAIL", "R5_MISSING_HOTTAIL_INIT", "q4_hot_tail_init missing"))
    else:
        body = ht_init[2]
        if not re.search(r"plane_elems\s*=\s*[^;]*kHotTailSlots[^;]*e->n_kv_[^;]*e->head_dim_", body):
            errs.append(Violation("R5_SEAMS_NINE_GUARDS_PASSTHROUGH_HOTTAIL", "R5_HOTTAIL_PLANE_NOT_DYNAMIC", "q4_hot_tail_init plane_elems must multiply by e->n_kv_"))
        if re.search(r"kHotTailSlots\s*\*\s*2u?\s*\*\s*(?:e->head_dim_|256)", body):
            errs.append(Violation("R5_SEAMS_NINE_GUARDS_PASSTHROUGH_HOTTAIL", "R5_HOTTAIL_HARDCODE_2", "q4_hot_tail_init hardcodes 2 KV heads"))

    for fn_name, callee in (
        ("q4_flush_hot_tail_layer", "saw4_flush_hot_range_musa"),
        ("q4_restore_hot_tail_layer", "saw4_restore_hot_from_saw_musa"),
    ):
        fn = extract_function_with_header(clean, fn_name)
        if not fn:
            errs.append(Violation("R5_SEAMS_NINE_GUARDS_PASSTHROUGH_HOTTAIL", f"R5_MISSING_{fn_name}", f"{fn_name} missing"))
        else:
            cm = re.search(rf"\b{callee}\s*\(", fn[2])
            if not cm:
                errs.append(Violation("R5_SEAMS_NINE_GUARDS_PASSTHROUGH_HOTTAIL", f"R5_MISSING_{callee}", f"{callee} missing in {fn_name}"))
            else:
                rp = find_matching(fn[2], cm.end() - 1, "(", ")")
                args = split_top_level_args(fn[2][cm.end():rp])
                if len(args) < 7 or "n_kv_" not in args[6]:
                    errs.append(Violation("R5_SEAMS_NINE_GUARDS_PASSTHROUGH_HOTTAIL", f"R5_STATIC_KV_IN_{fn_name}", f"{fn_name} must pass e->n_kv_ to {callee}"))

    return errs


# =============================================================================
# 3. Live C++ Compilation & Runtime Behavior Witness for saw4.hip Wrappers (R6)
# =============================================================================

def rewrite_kernel_launches_for_host_harness(wrapper_src: str) -> str:
    """Rewrite CUDA `kernel<T...><<<grid, block, smem, stream>>>(args...)` and
    `hipLaunchKernelGGL(kernel<T...>, grid, block, smem, stream, args...)` into
    calls to `record_launch_b<T...>(...)` or `record_launch_i<T...>(...)` so g++
    evaluates real compile-time template arguments (including template lambdas / helpers)."""
    out = wrapper_src

    def make_call(kname: str, ktpl: str, grid_e: str, block_e: str, kargs: List[str]) -> str:
        is_bool_first = ("rows_" not in kname)
        fn_name = "record_launch_b" if is_bool_first else "record_launch_i"
        tpl_part = f"<{ktpl}>" if ktpl else ("<false, 16, 2>" if is_bool_first else "<16, 2>")
        return f'{fn_name}{tpl_part}("{kname}", {grid_e}, {block_e}, {", ".join(kargs[:6])})'

    # 1. Rewrite `hipLaunchKernelGGL(...)` (both templated and non-templated kernels).
    out = re.sub(r"HIP_KERNEL_NAME\s*\(\s*([^)]+)\s*\)", r"\1", out)
    res: List[str] = []
    i = 0
    while True:
        m = re.search(r"\bhipLaunchKernelGGL\s*\(", out[i:])
        if not m:
            res.append(out[i:])
            break
        res.append(out[i:i + m.start()])
        lp = i + m.end() - 1
        rp = find_matching(out, lp, "(", ")")
        if rp < 0:
            res.append(out[i + m.start():])
            break
        raw_args = out[lp + 1:rp]
        parts: List[str] = []
        cur: List[str] = []
        dp = db = da = 0
        for ch in raw_args:
            if ch == "(": dp += 1
            elif ch == ")": dp -= 1
            elif ch == "{": db += 1
            elif ch == "}": db -= 1
            elif ch == "<" and not parts: da += 1
            elif ch == ">" and not parts and da > 0: da -= 1
            elif ch == "," and dp == 0 and db == 0 and da == 0:
                parts.append("".join(cur).strip())
                cur = []
                continue
            cur.append(ch)
        if "".join(cur).strip():
            parts.append("".join(cur).strip())

        kexpr = parts[0]
        km = re.match(r"([A-Za-z_]\w*)(?:\s*<(.+)>)?$", kexpr, flags=re.S)
        kname = km.group(1) if km else kexpr
        ktpl = km.group(2).strip() if (km and km.group(2)) else ""
        res.append(make_call(kname, ktpl, parts[1], parts[2], parts[5:]))
        i = rp + 1
    out = "".join(res)

    # 2. Rewrite `kernel<...><<<grid, block, smem, stream>>>(args...)`.
    res = []
    i = 0
    while True:
        m = re.search(r"\b(q4_prep_5in1_\w+_kernel)\s*(?:<([^>]+)>)?\s*<<<", out[i:])
        if not m:
            res.append(out[i:])
            break
        res.append(out[i:i + m.start()])
        kname = m.group(1)
        ktpl = (m.group(2) or "").strip()
        cfg_start = i + m.end()
        cfg_end = out.find(">>>", cfg_start)
        if cfg_end < 0:
            res.append(out[i + m.start():])
            break
        cfg_parts = split_top_level_args(out[cfg_start:cfg_end])
        lp = out.find("(", cfg_end + 3)
        rp = find_matching(out, lp, "(", ")")
        kargs = split_top_level_args(out[lp + 1:rp])
        res.append(make_call(kname, ktpl, cfg_parts[0], cfg_parts[1], kargs))
        i = rp + 1
    return "".join(res)


def run_cpp_wrapper_launch_witness(saw4_hip: str) -> List[Violation]:
    """Compile and execute the REAL 4 host wrappers extracted from saw4.hip under g++.

    Tests:
      - Supported (16,2) and (8,1) x has_idx in {0,1} x use_hot in {0,1} x rows in {1,2,4,5,8}
        asserting exact compile-time template instantiation (NH, NK), exact grid.x (21/20 vs 11/10),
        exact grid.y, and exact chunk base pointer offsets (catching rows=5/8 `base * 8192u` bugs!).
      - Default argument backward compatibility (omitting n_head, n_kv defaults to (16,2)).
      - Forked child tests on invalid (n_head, n_kv) pairs asserting fail-closed (SIGABRT or
        throw with 0 launches).
    """
    clean = strip_cpp_comments(saw4_hip)
    errs: List[Violation] = []

    wrapper_blocks: List[str] = []
    for wname in FOUR_WRAPPERS:
        fn = extract_function_with_header(clean, wname)
        if not fn:
            return [Violation("R6_CCT_SIMULATION_AND_CPP_WITNESS", "R6_MISSING_WRAPPER", f"{wname} missing for C++ witness")]
        params = split_top_level_args(fn[1])
        if len(params) < 2 or not re.match(r"int\s+\w+(?:\s*=\s*16)?$", params[-2]) or not re.match(r"int\s+\w+(?:\s*=\s*2)?$", params[-1]):
            errs.append(Violation(
                "R6_CCT_SIMULATION_AND_CPP_WITNESS",
                "R6_WRAPPER_MISSING_GEOM_PARAMS",
                f"{wname} lacks trailing `int n_head, int n_kv` parameters; cannot execute (8,1) C++ runtime witness (tail={params[-2:]})",
            ))
            continue
        full_src = f"{fn[0]} {fn[2]}"
        wrapper_blocks.append(rewrite_kernel_launches_for_host_harness(full_src))
    if errs:
        return errs

    # Capture any non-device host helper functions (templated or plain) called by the 4 wrappers.
    helper_blocks: List[str] = []
    seen_helpers: set = set()
    for hm in re.finditer(r"(?:template\s*<[^>]+>\s*)?(?:static\s+)?(?:inline\s+|constexpr\s+)*(?:bool|void|int|unsigned|size_t)\s+([A-Za-z_]\w*)\s*\([^)]*\)\s*(?:noexcept\s*)?\{", clean):
        hname = hm.group(1)
        if hname in seen_helpers or hname in FOUR_WRAPPERS or hname in FOUR_KERNELS or hname == "check_launch":
            continue
        pre = clean[max(0, hm.start() - 80):hm.start()]
        if "__device__" in pre or "__global__" in pre:
            continue
        lb = hm.end() - 1
        rb = find_matching(clean, lb, "{", "}")
        if rb < 0:
            continue
        blk = clean[hm.start():rb + 1]
        # Include helper only if referenced by at least one wrapper (or another helper via geom/prep naming).
        if any(re.search(rf"\b{re.escape(hname)}\b", wb) for wb in wrapper_blocks):
            seen_helpers.add(hname)
            helper_blocks.append(rewrite_kernel_launches_for_host_harness(blk))

    harness = f"""
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <sys/wait.h>
#include <unistd.h>

struct dim3 {{
    unsigned x, y, z;
    dim3(unsigned x_ = 1, unsigned y_ = 1, unsigned z_ = 1) : x(x_), y(y_), z(z_) {{}}
}};
using cudaStream_t = void*;
using hipStream_t = void*;

struct RowCaches {{
    static constexpr int kMax = 32;
    void* codes[kMax] = {{}};
    uint16_t* scales[kMax] = {{}};
}};
struct Q4IdxRowPtrs {{
    static constexpr int kMax = 32;
    float* raw_ring[kMax] = {{}};
    float* pool[kMax] = {{}};
}};

struct LaunchRec {{
    std::string kernel;
    int tpl_hot;
    int tpl_nh;
    int tpl_nk;
    unsigned gx, gy, bx;
    ptrdiff_t qg_off, kraw_off, vraw_off, qout_off;
}};

static const float* g_qg_base = nullptr;
static const float* g_kraw_base = nullptr;
static const float* g_vraw_base = nullptr;
static const float* g_qout_base = nullptr;
static std::vector<LaunchRec> g_recs;

static void check_launch() {{}}

template <bool HOT, int NH = 16, int NK = 2>
static void record_launch_b(const char* kernel, dim3 grid, dim3 block,
                            const float* qg, const float* kraw, const float* vraw,
                            const float* /*qn*/, const float* /*kn*/, const float* qout) {{
    g_recs.push_back(LaunchRec{{
        kernel, HOT ? 1 : 0, NH, NK, grid.x, grid.y, block.x,
        qg - g_qg_base, kraw - g_kraw_base, vraw - g_vraw_base, qout - g_qout_base
    }});
}}

template <int NH = 16, int NK = 2>
static void record_launch_i(const char* kernel, dim3 grid, dim3 block,
                            const float* qg, const float* kraw, const float* vraw,
                            const float* /*qn*/, const float* /*kn*/, const float* qout) {{
    g_recs.push_back(LaunchRec{{
        kernel, -1, NH, NK, grid.x, grid.y, block.x,
        qg - g_qg_base, kraw - g_kraw_base, vraw - g_vraw_base, qout - g_qout_base
    }});
}}

// Forward declarations with default args matching saw4_gpu.hpp contract.
void q4_prep_5in1_musa(const float*, const float*, const float*, const float*, const float*, float*,
                       void*, uint16_t*, void*, uint16_t*, const float*, const float*,
                       float*, float*, int, int, float, int64_t, int64_t, float, const long long*, void*,
                       uint16_t* = nullptr, uint16_t* = nullptr, int = 16, int = 2);
void q4_prep_5in1_window_musa(const float*, const float*, const float*, const float*, const float*, float*,
                              void*, uint16_t*, void*, uint16_t*, const float*, const float*,
                              float*, float*, int, int, float, int64_t, int64_t, int, float, const long long*, void*,
                              uint16_t* = nullptr, uint16_t* = nullptr, int = 16, int = 2);
void q4_prep_5in1_rows_device_musa(const float*, const float*, const float*, const float*, const float*, float*,
                                   const RowCaches*, const RowCaches*, const float*, const float*,
                                   const Q4IdxRowPtrs&, int, int, float, float, int, const long long*, void*,
                                   int = 16, int = 2);
void q4_prep_5in1_rows_host_musa(const float*, const float*, const float*, const float*, const float*, float*,
                                 const RowCaches&, const RowCaches&, const float*, const float*,
                                 const Q4IdxRowPtrs&, int, int, float, float, int, const long long*, void*,
                                 int = 16, int = 2);

{chr(10).join(helper_blocks)}

{chr(10).join(wrapper_blocks)}

static int g_fails = 0;
#define EXPECT(cond, msg, ...) do {{ \\
    if (!(cond)) {{ std::fprintf(stderr, "FAIL: " msg "\\n", ##__VA_ARGS__); ++g_fails; }} \\
}} while (0)

int main() {{
    static float buf_qg[8 * 8192];
    static float buf_kraw[8 * 512];
    static float buf_vraw[8 * 512];
    static float buf_qn[256], buf_kn[256], buf_qout[8 * 4096];
    static uint8_t buf_kc[1024], buf_vc[1024];
    static uint16_t buf_ks[1024], buf_vs[1024], buf_hk[1024], buf_hv[1024];
    static float buf_idx_k[8 * 128], buf_idx_kn[128], buf_rr[8][128], buf_pl[8][128];
    static long long buf_at[16] = {{0}};

    g_qg_base = buf_qg; g_kraw_base = buf_kraw; g_vraw_base = buf_vraw; g_qout_base = buf_qout;

    RowCaches kc{{}}, vc{{}};
    Q4IdxRowPtrs idx_rows{{}};
    for (int r = 0; r < 8; ++r) {{
        kc.codes[r] = buf_kc + r * 32;
        kc.scales[r] = buf_ks + r * 32;
        vc.codes[r] = buf_vc + r * 32;
        vc.scales[r] = buf_vs + r * 32;
        idx_rows.raw_ring[r] = buf_rr[r];
        idx_rows.pool[r] = buf_pl[r];
    }}

    // 1. Default-arg backward compatibility (omitting n_head, n_kv must act as (16, 2)).
    g_recs.clear();
    q4_prep_5in1_musa(buf_qg, buf_kraw, buf_vraw, buf_qn, buf_kn, buf_qout,
                      buf_kc, buf_ks, buf_vc, buf_vs, buf_idx_k, buf_idx_kn, buf_rr[0], buf_pl[0], 4,
                      64, 1.0f, 0, 0, 1e-6f, buf_at, nullptr, buf_hk, buf_hv);
    EXPECT(g_recs.size() == 1 && g_recs[0].gx == 21u && g_recs[0].tpl_nh == 16 && g_recs[0].tpl_nk == 2,
           "default single expected gx=21 tpl=(16,2), got sz=%zu gx=%u tpl=(%d,%d)",
           g_recs.size(), g_recs.empty() ? 0u : g_recs[0].gx,
           g_recs.empty() ? -1 : g_recs[0].tpl_nh, g_recs.empty() ? -1 : g_recs[0].tpl_nk);

    // 2. CCT across (16,2) and (8,1) x has_idx x use_hot x rows(1,2,4,5,8).
    const int geoms[2][2] = {{{{16, 2}}, {{8, 1}}}};
    for (const auto& g : geoms) {{
        const int nh = g[0], nk = g[1];
        const ptrdiff_t qg_stride = ptrdiff_t(nh) * 512;
        const ptrdiff_t kv_stride = ptrdiff_t(nk) * 256;
        const ptrdiff_t qo_stride = ptrdiff_t(nh) * 256;

        for (int has_idx = 0; has_idx <= 1; ++has_idx) {{
            const unsigned exp_ctas = unsigned(nh + 2 * nk + has_idx);
            const float* ik = has_idx ? buf_idx_k : nullptr;
            const float* ikn = has_idx ? buf_idx_kn : nullptr;
            float* rr0 = has_idx ? buf_rr[0] : nullptr;
            float* pl0 = has_idx ? buf_pl[0] : nullptr;
            const int ib = has_idx ? 4 : 0;

            for (int use_hot = 0; use_hot <= 1; ++use_hot) {{
                uint16_t* hk = use_hot ? buf_hk : nullptr;
                uint16_t* hv = use_hot ? buf_hv : nullptr;

                // Single row
                g_recs.clear();
                q4_prep_5in1_musa(buf_qg, buf_kraw, buf_vraw, buf_qn, buf_kn, buf_qout,
                                  buf_kc, buf_ks, buf_vc, buf_vs, ik, ikn, rr0, pl0, ib,
                                  64, 1.0f, 63, 63, 1e-6f, buf_at, nullptr, hk, hv, nh, nk);
                EXPECT(g_recs.size() == 1 && g_recs[0].gx == exp_ctas && g_recs[0].gy == 1u &&
                       g_recs[0].tpl_nh == nh && g_recs[0].tpl_nk == nk && g_recs[0].tpl_hot == use_hot,
                       "single (%d,%d) idx=%d hot=%d: gx=%u(exp %u) tpl=(%d,%d,h=%d)",
                       nh, nk, has_idx, use_hot, g_recs.empty()?0u:g_recs[0].gx, exp_ctas,
                       g_recs.empty()?-1:g_recs[0].tpl_nh, g_recs.empty()?-1:g_recs[0].tpl_nk,
                       g_recs.empty()?-1:g_recs[0].tpl_hot);

                // Window rows=2,4
                for (int rows : {{2, 4}}) {{
                    g_recs.clear();
                    q4_prep_5in1_window_musa(buf_qg, buf_kraw, buf_vraw, buf_qn, buf_kn, buf_qout,
                                             buf_kc, buf_ks, buf_vc, buf_vs, ik, ikn, rr0, pl0, ib,
                                             64, 1.0f, 62, 62, rows, 1e-6f, buf_at, nullptr, hk, hv, nh, nk);
                    EXPECT(g_recs.size() == 1 && g_recs[0].gx == exp_ctas && g_recs[0].gy == unsigned(rows) &&
                           g_recs[0].tpl_nh == nh && g_recs[0].tpl_nk == nk && g_recs[0].tpl_hot == use_hot,
                           "window (%d,%d) r=%d idx=%d hot=%d: gx=%u(exp %u) gy=%u tpl=(%d,%d,h=%d)",
                           nh, nk, rows, has_idx, use_hot,
                           g_recs.empty()?0u:g_recs[0].gx, exp_ctas, g_recs.empty()?0u:g_recs[0].gy,
                           g_recs.empty()?-1:g_recs[0].tpl_nh, g_recs.empty()?-1:g_recs[0].tpl_nk,
                           g_recs.empty()?-1:g_recs[0].tpl_hot);
                }}
            }}

            // rows_device: rows=2, 4, 8
            for (int rows : {{2, 4, 8}}) {{
                g_recs.clear();
                q4_prep_5in1_rows_device_musa(buf_qg, buf_kraw, buf_vraw, buf_qn, buf_kn, buf_qout,
                                              &kc, &vc, ik, ikn, idx_rows, ib,
                                              64, 1.0f, 1e-6f, rows, buf_at, nullptr, nh, nk);
                EXPECT(g_recs.size() == 1 && g_recs[0].gx == exp_ctas && g_recs[0].gy == unsigned(rows) &&
                       g_recs[0].tpl_nh == nh && g_recs[0].tpl_nk == nk,
                       "rows_device (%d,%d) r=%d idx=%d: gx=%u(exp %u) tpl=(%d,%d)",
                       nh, nk, rows, has_idx, g_recs.empty()?0u:g_recs[0].gx, exp_ctas,
                       g_recs.empty()?-1:g_recs[0].tpl_nh, g_recs.empty()?-1:g_recs[0].tpl_nk);
            }}

            // rows_host: rows=2, 4, 5, 8 (rows=5 & 8 exercise multi-chunk base>0 pointer offsets!)
            for (int rows : {{2, 4, 5, 8}}) {{
                g_recs.clear();
                q4_prep_5in1_rows_host_musa(buf_qg, buf_kraw, buf_vraw, buf_qn, buf_kn, buf_qout,
                                            kc, vc, ik, ikn, idx_rows, ib,
                                            64, 1.0f, 1e-6f, rows, buf_at, nullptr, nh, nk);
                unsigned total_r = 0;
                for (const auto& rec : g_recs) {{
                    EXPECT(rec.gx == exp_ctas && rec.tpl_nh == nh && rec.tpl_nk == nk,
                           "rows_host (%d,%d) r=%d idx=%d chunk gx=%u(exp %u) tpl=(%d,%d)",
                           nh, nk, rows, has_idx, rec.gx, exp_ctas, rec.tpl_nh, rec.tpl_nk);
                    EXPECT(rec.qg_off == ptrdiff_t(total_r) * qg_stride &&
                           rec.kraw_off == ptrdiff_t(total_r) * kv_stride &&
                           rec.vraw_off == ptrdiff_t(total_r) * kv_stride &&
                           rec.qout_off == ptrdiff_t(total_r) * qo_stride,
                           "rows_host (%d,%d) r=%d base=%u BAD CHUNK OFFSET: qg=%td(exp %td) kv=%td(exp %td) qo=%td(exp %td)",
                           nh, nk, rows, total_r,
                           rec.qg_off, ptrdiff_t(total_r) * qg_stride,
                           rec.kraw_off, ptrdiff_t(total_r) * kv_stride,
                           rec.qout_off, ptrdiff_t(total_r) * qo_stride);
                    total_r += rec.gy;
                }}
                EXPECT(total_r == unsigned(rows), "rows_host (%d,%d) r=%d covered=%u", nh, nk, rows, total_r);
            }}
        }}
    }}

    // 3. Fail-closed checks in forked children: invalid (n_head, n_kv) MUST abort (or launch 0 kernels + non-zero).
    const int bad_geoms[][2] = {{{{16, 1}}, {{8, 2}}, {{12, 2}}, {{0, 1}}}};
    for (int w = 0; w < 4; ++w) {{
        for (const auto& bg : bad_geoms) {{
            pid_t pid = fork();
            if (pid == 0) {{
                // Silence expected stderr message in child.
                (void)freopen("/dev/null", "w", stderr);
                g_recs.clear();
                try {{
                    if (w == 0) {{
                        q4_prep_5in1_musa(buf_qg, buf_kraw, buf_vraw, buf_qn, buf_kn, buf_qout,
                                          buf_kc, buf_ks, buf_vc, buf_vs, nullptr, nullptr, nullptr, nullptr, 0,
                                          64, 1.0f, 0, 0, 1e-6f, buf_at, nullptr, nullptr, nullptr, bg[0], bg[1]);
                    }} else if (w == 1) {{
                        q4_prep_5in1_window_musa(buf_qg, buf_kraw, buf_vraw, buf_qn, buf_kn, buf_qout,
                                                 buf_kc, buf_ks, buf_vc, buf_vs, nullptr, nullptr, nullptr, nullptr, 0,
                                                 64, 1.0f, 0, 0, 2, 1e-6f, buf_at, nullptr, nullptr, nullptr, bg[0], bg[1]);
                    }} else if (w == 2) {{
                        q4_prep_5in1_rows_device_musa(buf_qg, buf_kraw, buf_vraw, buf_qn, buf_kn, buf_qout,
                                                      &kc, &vc, nullptr, nullptr, idx_rows, 0,
                                                      64, 1.0f, 1e-6f, 2, buf_at, nullptr, bg[0], bg[1]);
                    }} else {{
                        q4_prep_5in1_rows_host_musa(buf_qg, buf_kraw, buf_vraw, buf_qn, buf_kn, buf_qout,
                                                    kc, vc, nullptr, nullptr, idx_rows, 0,
                                                    64, 1.0f, 1e-6f, 2, buf_at, nullptr, bg[0], bg[1]);
                    }}
                }} catch (...) {{
                    _exit(42); // throwing on invalid geom with 0 launches is also fail-closed
                }}
                _exit(g_recs.empty() ? 0 : 99);
            }}
            int status = 0;
            waitpid(pid, &status, 0);
            const bool aborted = WIFSIGNALED(status) && (WTERMSIG(status) == SIGABRT);
            const bool threw = WIFEXITED(status) && (WEXITSTATUS(status) == 42);
            EXPECT(aborted || threw,
                   "wrapper#%d MUST fail-closed (SIGABRT/throw) on invalid geom (%d,%d); status=0x%x",
                   w, bg[0], bg[1], status);
        }}
    }}

    return g_fails == 0 ? 0 : 1;
}}
"""
    with tempfile.TemporaryDirectory(prefix="cdm10b_saw4_witness_") as td:
        cpp_path = Path(td) / "saw4_witness.cpp"
        exe_path = Path(td) / "saw4_witness"
        cpp_path.write_text(harness, encoding="utf-8")
        comp = subprocess.run(
            ["g++", "-std=c++20", "-O1", str(cpp_path), "-o", str(exe_path)],
            capture_output=True, text=True, timeout=30,
        )
        if comp.returncode != 0:
            errs.append(Violation(
                "R6_CCT_SIMULATION_AND_CPP_WITNESS",
                "R6_SAW4_WITNESS_COMPILE_FAIL",
                f"Failed to compile saw4.hip host wrapper witness: {comp.stderr[:700]}",
            ))
            return errs
        run = subprocess.run([str(exe_path)], capture_output=True, text=True, timeout=20)
        if run.returncode != 0:
            for line in run.stderr.strip().splitlines()[:12]:
                errs.append(Violation("R6_CCT_SIMULATION_AND_CPP_WITNESS", "R6_SAW4_WITNESS_FAIL", line))
            if not errs:
                errs.append(Violation("R6_CCT_SIMULATION_AND_CPP_WITNESS", "R6_SAW4_WITNESS_RC", f"Exit rc={run.returncode}"))
    return errs


# =============================================================================
# 4. Independent Algorithm-G CCT Geometry & Memory-Bounds Simulator (R6)
# =============================================================================

@dataclass(frozen=True)
class CctSimCase:
    case_id: str
    n_head: int
    n_kv: int
    has_idx: bool
    use_hot: bool
    rows: int
    target_pos: int
    mode: str  # "single", "window", "rows_device", "rows_host"


# Compact Algorithm-G CCT matrix covering key interactions across all 6 axes.
CCT_SIM_MATRIX: Tuple[CctSimCase, ...] = (
    # (8, 1) half-width core interactions: boundaries 0, 63 (archive!), 64, 127 (ring wrap + archive!), 128 (wrap overwrite)
    CctSimCase("H01_8x1_single_cold_pos0",        8, 1, False, False, 1,   0, "single"),
    CctSimCase("H02_8x1_single_hot_idx_pos63",    8, 1, True,  True,  1,  63, "single"),
    CctSimCase("H03_8x1_single_hot_idx_pos64",    8, 1, True,  True,  1,  64, "single"),
    CctSimCase("H04_8x1_single_hot_pos127",       8, 1, False, True,  1, 127, "single"),
    CctSimCase("H05_8x1_single_hot_idx_pos128",   8, 1, True,  True,  1, 128, "single"),
    CctSimCase("H06_8x1_window_hot_r2_pos62",     8, 1, True,  True,  2,  62, "window"),  # crosses 63 inside window!
    CctSimCase("H07_8x1_window_hot_r4_pos125",    8, 1, True,  True,  4, 125, "window"),  # crosses 127->128 inside window!
    CctSimCase("H08_8x1_window_cold_r8_pos0",     8, 1, False, False, 8,   0, "window"),
    CctSimCase("H09_8x1_rowsdev_idx_r4_pos63",    8, 1, True,  False, 4,  63, "rows_device"),
    CctSimCase("H10_8x1_rowshost_idx_r5_pos127",  8, 1, True,  False, 5, 127, "rows_host"),  # 2 chunks (4+1): catches base*8192!
    CctSimCase("H11_8x1_rowshost_noidx_r8_pos64", 8, 1, False, False, 8,  64, "rows_host"),  # 2 chunks (4+4): catches base*8192!
    # (16, 2) regression parity interactions
    CctSimCase("F01_16x2_single_hot_idx_pos63",  16, 2, True,  True,  1,  63, "single"),
    CctSimCase("F02_16x2_single_hot_pos128",     16, 2, False, True,  1, 128, "single"),
    CctSimCase("F03_16x2_window_hot_r4_pos125",  16, 2, True,  True,  4, 125, "window"),
    CctSimCase("F04_16x2_rowsdev_idx_r2_pos0",   16, 2, True,  False, 2,   0, "rows_device"),
    CctSimCase("F05_16x2_rowshost_idx_r5_pos63", 16, 2, True,  False, 5,  63, "rows_host"),
    CctSimCase("F06_16x2_rowshost_r8_pos128",    16, 2, False, False, 8, 128, "rows_host"),
)


def simulate_q4_prep_5in1_geometry(
    case: CctSimCase,
    *,
    bug_slot_mul2: bool = False,
    bug_qg_stride_8192: bool = False,
    bug_base_stride_8192: bool = False,
    bug_nctas_21: bool = False,
    bug_kv_heads_2: bool = False,
) -> Dict[str, object]:
    """Exact address-space simulator of q4_prep_5in1_{body,kernels,wrappers} with tight bounds."""
    nh, nk = case.n_head, case.n_kv
    head_dim = 256
    hot_slots = 128
    idx_dim = 128
    idx_block = 4
    max_pos = case.target_pos + case.rows + 8

    # Tight buffer sizes (in elements) matching allocated device buffers for (nh, nk).
    qg_size = case.rows * nh * 2 * head_dim
    kv_size = case.rows * nk * head_dim
    qout_size = case.rows * nh * head_dim
    hot_size = hot_slots * nk * head_dim
    saw_groups_total = max_pos * nk * 2
    idx_ring_size = 32 * idx_dim
    idx_pool_size = (max_pos // idx_block + 2) * idx_dim

    oob: List[str] = []
    qout_written = bytearray(qout_size)
    hot_k_written_slots: Dict[int, set] = {}
    hot_v_written_slots: Dict[int, set] = {}
    archived_k_groups: set = set()
    archived_v_groups: set = set()
    cold_k_groups: set = set()
    cold_v_groups: set = set()
    idx_pool_written: set = set()

    n_ctas = (21 if case.has_idx else 20) if bug_nctas_21 else (nh + 2 * nk + (1 if case.has_idx else 0))
    qg_row_stride = 8192 if bug_qg_stride_8192 else (nh * 512)
    kv_row_stride = nk * 256
    qo_row_stride = nh * 256
    base_qg_stride = 8192 if bug_base_stride_8192 else (nh * 512)
    base_kv_stride = nk * 256
    base_qo_stride = nh * 256
    eff_hot_nk = 2 if bug_slot_mul2 else nk
    eff_saw_nk = 2 if bug_kv_heads_2 else nk

    def check_range(name: str, start: int, length: int, limit: int) -> bool:
        if start < 0 or start + length > limit:
            oob.append(f"{name}[{start}..{start + length}) OOB limit={limit}")
            return False
        return True

    # Partition rows into chunks (only rows_host splits into <=4-row chunks).
    chunks: List[Tuple[int, int]] = []
    if case.mode == "rows_host":
        b = 0
        while b < case.rows:
            c = min(4, case.rows - b)
            chunks.append((b, c))
            b += c
    else:
        chunks.append((0, case.rows))

    for base, chunk in chunks:
        qg_base = base * base_qg_stride
        kv_base = base * base_kv_stride
        qo_base = base * base_qo_stride
        for r in range(chunk):
            pos = case.target_pos + base + r
            for blk in range(n_ctas):
                if blk < nh:
                    # Q head blk
                    qg_off = qg_base + r * qg_row_stride + blk * 512
                    qo_off = qo_base + r * qo_row_stride + blk * 256
                    check_range("qg", qg_off, 256, qg_size)
                    if check_range("q_out", qo_off, 256, qout_size):
                        for t in range(256):
                            qout_written[qo_off + t] += 1
                elif blk < nh + 2 * nk:
                    is_v = blk >= nh + nk
                    kvh = (blk - (nh + nk)) if is_v else (blk - nh)
                    kv_off = kv_base + r * kv_row_stride + kvh * 256
                    check_range("vraw" if is_v else "kraw", kv_off, 256, kv_size)
                    if case.use_hot:
                        slot = pos & (hot_slots - 1)
                        hot_off = (slot * eff_hot_nk + kvh) * 256
                        if check_range("hot_v" if is_v else "hot_k", hot_off, 256, hot_size):
                            (hot_v_written_slots if is_v else hot_k_written_slots).setdefault(slot, set()).add(kvh)
                        if (pos & 63) == 63:
                            blk_start = pos - 63
                            for i in range(64):
                                rp = blk_start + i
                                rslot = rp & (hot_slots - 1)
                                if i < 63:
                                    check_range("hot_read", (rslot * eff_saw_nk + kvh) * 256, 256, hot_size)
                                for sub in (0, 1):
                                    gslot = rp * (eff_saw_nk * 2) + (kvh * 2 + sub)
                                    if check_range("saw_archive", gslot, 1, saw_groups_total):
                                        (archived_v_groups if is_v else archived_k_groups).add(gslot)
                    else:
                        for sub in (0, 1):
                            gslot = pos * (eff_saw_nk * 2) + (kvh * 2 + sub)
                            if check_range("saw_cold", gslot, 1, saw_groups_total):
                                (cold_v_groups if is_v else cold_k_groups).add(gslot)
                elif blk == nh + 2 * nk and case.has_idx:
                    rslot = pos & 31
                    check_range("idx_raw_ring", rslot * idx_dim, idx_dim, idx_ring_size)
                    if pos % idx_block == idx_block - 1:
                        bidx = pos // idx_block
                        if check_range("idx_pool", bidx * idx_dim, idx_dim, idx_pool_size):
                            idx_pool_written.add(bidx)
                else:
                    # Extra stray CTA beyond nh + 2*nk + has_idx!
                    oob.append(f"stray_cta blk={blk} >= valid_max={nh + 2 * nk + (1 if case.has_idx else 0)}")

    # Compute compact observable outcome signature.
    qout_exact_once = all(v == 1 for v in qout_written)
    expected_archive_blocks = sum(1 for r in range(case.rows) if ((case.target_pos + r) & 63) == 63) if case.use_hot else 0
    expected_archived_groups = expected_archive_blocks * 64 * nk * 2
    expected_cold_groups = 0 if case.use_hot else (case.rows * nk * 2)
    expected_idx_pools = {
        (case.target_pos + r) // idx_block
        for r in range(case.rows)
        if case.has_idx and ((case.target_pos + r) % idx_block == idx_block - 1)
    }

    return {
        "oob_count": len(oob),
        "oob_sample": oob[:3],
        "qout_exact_once": qout_exact_once,
        "archived_k_ok": len(archived_k_groups) == expected_archived_groups,
        "archived_v_ok": len(archived_v_groups) == expected_archived_groups,
        "cold_k_ok": len(cold_k_groups) == expected_cold_groups,
        "cold_v_ok": len(cold_v_groups) == expected_cold_groups,
        "idx_pool_ok": idx_pool_written == expected_idx_pools,
        "hot_k_heads_ok": (not case.use_hot) or all(v == set(range(nk)) for v in hot_k_written_slots.values()),
        "hot_v_heads_ok": (not case.use_hot) or all(v == set(range(nk)) for v in hot_v_written_slots.values()),
    }


# =============================================================================
# 5. Synthetic Golden Fixtures (2 Heterogeneous Styles) & Meta-QA Mutants
# =============================================================================

GOLDEN_SAW4_HPP = """
#if defined(__MUSA_BUILD__)
void q4_prep_5in1_musa(const float* qg, const float* kraw, const float* vraw,
                       const float* q_norm, const float* k_norm, float* q_out,
                       void* k_codes, uint16_t* k_scales, void* v_codes, uint16_t* v_scales,
                       const float* idx_kraw, const float* idx_k_norm, float* idx_raw_ring, float* idx_pool, int idx_block,
                       int n_rot, float theta_scale, int64_t pos, int64_t turn0,
                       float eps, const long long* at, void* stream,
                       uint16_t* hot_k = nullptr, uint16_t* hot_v = nullptr,
                       int n_head = 16, int n_kv = 2);
void q4_prep_5in1_window_musa(const float* qg, const float* kraw, const float* vraw,
                              const float* q_norm, const float* k_norm, float* q_out,
                              void* k_codes, uint16_t* k_scales, void* v_codes, uint16_t* v_scales,
                              const float* idx_kraw, const float* idx_k_norm, float* idx_raw_ring, float* idx_pool, int idx_block,
                              int n_rot, float theta_scale, int64_t pos, int64_t turn0,
                              int rows, float eps, const long long* at, void* stream,
                              uint16_t* hot_k = nullptr, uint16_t* hot_v = nullptr,
                              int n_head = 16, int n_kv = 2);
void q4_prep_5in1_rows_device_musa(const float* qg, const float* kraw, const float* vraw,
                                   const float* q_norm, const float* k_norm, float* q_out,
                                   const RowCaches* kc, const RowCaches* vc,
                                   const float* idx_kraw, const float* idx_k_norm,
                                   const Q4IdxRowPtrs& idx_rows, int idx_block,
                                   int n_rot, float theta_scale, float eps,
                                   int rows, const long long* at, void* stream,
                                   int n_head = 16, int n_kv = 2);
void q4_prep_5in1_rows_host_musa(const float* qg, const float* kraw, const float* vraw,
                                 const float* q_norm, const float* k_norm, float* q_out,
                                 const RowCaches& kc, const RowCaches& vc,
                                 const float* idx_kraw, const float* idx_k_norm,
                                 const Q4IdxRowPtrs& idx_rows, int idx_block,
                                 int n_rot, float theta_scale, float eps,
                                 int rows, const long long* at, void* stream,
                                 int n_head = 16, int n_kv = 2);
#endif
"""

GOLDEN_SAW4_HIP_STYLE_A = """
template <bool USE_HOT = false, int MODE = 0, int N_HEAD = 16, int N_KV = 2>
__device__ __forceinline__ void q4_prep_5in1_body(
    Q4Prep5in1Smem& sm, const float* qg_row, const float* kraw_row, const float* vraw_row,
    const float* q_norm, const float* k_norm, float* q_out_row,
    uint8_t* k_codes_base, uint16_t* k_scales_base, uint8_t* v_codes_base, uint16_t* v_scales_base,
    const float* idx_kraw_row, const float* idx_kraw_cur, const float* idx_k_norm,
    float* idx_raw_ring, float* idx_pool, int idx_block, int n_rot, float theta_scale,
    long long target_pos, long long p0_idx, long long turn_pos, float eps,
    uint16_t* hot_k = nullptr, uint16_t* hot_v = nullptr) {
    const int blk = int(blockIdx.x);
    if constexpr (MODE == 0 || MODE == 1) {
        if (blk < N_HEAD) { return; }
    }
    if constexpr (MODE == 0 || MODE == 2) {
        if (blk < N_HEAD + 2 * N_KV) {
            const bool is_v = (blk >= N_HEAD + N_KV);
            const int kvh = is_v ? (blk - (N_HEAD + N_KV)) : (blk - N_HEAD);
            if constexpr (USE_HOT) {
                if (hot_k && hot_v) {
                    const size_t slot = size_t(target_pos & 127);
                    hot_plane[(slot * size_t(N_KV) + size_t(kvh)) * 256u + size_t(tid)] = hbits;
                    saw4_encode_hot_row_256(hot_plane, dst_codes_base, dst_scales_base, N_KV, kvh, blk_start + i,
                                            tid, sub, lane, sm.s_bad, sm.s_wpk, sm.s_wss, sm.s_werr,
                                            sm.cand_bits, sm.s_scale_bits, sm.s_q);
                    saw4_encode_y_256(y63, sm.s_bad[sub], dst_codes_base, dst_scales_base, N_KV, kvh, target_pos,
                                      sub, lane, sm.s_wpk, sm.s_wss, sm.s_werr, sm.cand_bits, sm.s_scale_bits, sm.s_q);
                    return;
                }
            } else {
                saw4_encode_y_256(y, sm.s_bad[sub], dst_codes_base, dst_scales_base, N_KV, kvh, target_pos,
                                  sub, lane, sm.s_wpk, sm.s_wss, sm.s_werr, sm.cand_bits, sm.s_scale_bits, sm.s_q);
                return;
            }
        }
    }
    if constexpr (MODE == 0 || MODE == 3) {
        if (blk == N_HEAD + 2 * N_KV && idx_kraw_row) { return; }
    }
}

template <bool USE_HOT, int N_HEAD = 16, int N_KV = 2>
__global__ void q4_prep_5in1_musa_kernel(const float* qg, const float* kraw, const float* vraw,
    const float* q_norm, const float* k_norm, float* q_out,
    uint8_t* kc, uint16_t* ks, uint8_t* vc, uint16_t* vs,
    const float* ik, const float* ikn, float* rr, float* pl, int ib,
    int nr, float ts, long long pos, long long t0, float eps, const long long* at, uint16_t* hk, uint16_t* hv) {
    __shared__ Q4Prep5in1Smem sm;
    q4_prep_5in1_body<USE_HOT, 0, N_HEAD, N_KV>(sm, qg, kraw, vraw, q_norm, k_norm, q_out,
        kc, ks, vc, vs, ik, ik, ikn, rr, pl, ib, nr, ts, pos, pos, t0, eps, hk, hv);
}

template <bool USE_HOT, int N_HEAD = 16, int N_KV = 2>
__global__ void q4_prep_5in1_window_musa_kernel(const float* qg, const float* kraw, const float* vraw,
    const float* q_norm, const float* k_norm, float* q_out,
    uint8_t* kc, uint16_t* ks, uint8_t* vc, uint16_t* vs,
    const float* ik, const float* ikn, float* rr, float* pl, int ib,
    int nr, float ts, long long pos, long long t0, int rows, float eps, const long long* at, uint16_t* hk, uint16_t* hv) {
    __shared__ Q4Prep5in1Smem sm;
    const int blk = int(blockIdx.x);
    const int r = int(blockIdx.y);
    if (blk < N_HEAD) {
        q4_prep_5in1_body<false, 1, N_HEAD, N_KV>(sm, qg + size_t(r) * size_t(N_HEAD) * 512u, nullptr, nullptr,
            q_norm, nullptr, q_out + size_t(r) * size_t(N_HEAD) * 256u, nullptr, nullptr, nullptr, nullptr,
            nullptr, nullptr, nullptr, nullptr, nullptr, 0, nr, ts, pos, pos, t0, eps, nullptr, nullptr);
    } else if (blk < N_HEAD + 2 * N_KV) {
        q4_prep_5in1_body<USE_HOT, 2, N_HEAD, N_KV>(sm, nullptr, kraw + size_t(r) * size_t(N_KV) * 256u,
            vraw + size_t(r) * size_t(N_KV) * 256u, nullptr, k_norm, nullptr, kc, ks, vc, vs,
            nullptr, nullptr, nullptr, nullptr, nullptr, 0, nr, ts, pos, pos, t0, eps, hk, hv);
    } else if (blk == N_HEAD + 2 * N_KV) {
        q4_prep_5in1_body<false, 3, N_HEAD, N_KV>(sm, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
            nullptr, nullptr, nullptr, nullptr, ik, ik, ikn, rr, pl, ib, nr, ts, pos, pos, t0, eps, nullptr, nullptr);
    }
}

template <int N_HEAD = 16, int N_KV = 2>
__global__ void q4_prep_5in1_rows_device_musa_kernel(const float* qg, const float* kraw, const float* vraw,
    const float* q_norm, const float* k_norm, float* q_out, const RowCaches* kc, const RowCaches* vc,
    const float* ik, const float* ikn, float* rr0, float* pl0, int ib, int nr, float ts, float eps, const long long* at) {
    __shared__ Q4Prep5in1Smem sm;
    const int r = int(blockIdx.y);
    q4_prep_5in1_body<false, 0, N_HEAD, N_KV>(sm,
        qg + size_t(r) * size_t(N_HEAD) * 512u, kraw + size_t(r) * size_t(N_KV) * 256u, vraw + size_t(r) * size_t(N_KV) * 256u,
        q_norm, k_norm, q_out + size_t(r) * size_t(N_HEAD) * 256u, nullptr, nullptr, nullptr, nullptr,
        ik, ik, ikn, rr0, pl0, ib, nr, ts, 0, 0, 0, eps);
}

template <int N_HEAD = 16, int N_KV = 2>
__global__ void q4_prep_5in1_rows_host4_musa_kernel(const float* qg, const float* kraw, const float* vraw,
    const float* q_norm, const float* k_norm, float* q_out,
    uint8_t* kc0, uint16_t* ks0, uint8_t* vc0, uint16_t* vs0,
    const float* ik, const float* ikn, float* rr0, float* pl0, int ib, int nr, float ts, float eps, const long long* at) {
    __shared__ Q4Prep5in1Smem sm;
    const int r = int(blockIdx.y);
    q4_prep_5in1_body<false, 0, N_HEAD, N_KV>(sm,
        qg + size_t(r) * size_t(N_HEAD) * 512u, kraw + size_t(r) * size_t(N_KV) * 256u, vraw + size_t(r) * size_t(N_KV) * 256u,
        q_norm, k_norm, q_out + size_t(r) * size_t(N_HEAD) * 256u, kc0, ks0, vc0, vs0,
        ik, ik, ikn, rr0, pl0, ib, nr, ts, 0, 0, 0, eps);
}

__global__ void saw4_flush_hot_range_musa_kernel(int kv_heads) { (void)kv_heads; }
__global__ void saw4_fill_hot_from_kv_musa_kernel(int kv_heads) {
    hot_plane[(slot * size_t(kv_heads) + size_t(kvh)) * 256u + size_t(tid)] = hbits;
}
__global__ void saw4_restore_hot_from_saw_musa_kernel(int kv_heads) {
    hot_plane[(slot * size_t(kv_heads) + size_t(kvh)) * 256u + size_t(tid)] = hbits;
}

void q4_prep_5in1_musa(const float* qg, const float* kraw, const float* vraw,
                       const float* q_norm, const float* k_norm, float* q_out,
                       void* k_codes, uint16_t* k_scales, void* v_codes, uint16_t* v_scales,
                       const float* idx_kraw, const float* idx_k_norm, float* idx_raw_ring, float* idx_pool, int idx_block,
                       int n_rot, float theta_scale, int64_t pos, int64_t turn0,
                       float eps, const long long* at, void* stream,
                       uint16_t* hot_k, uint16_t* hot_v, int n_head, int n_kv) {
    const bool has_idx = (idx_kraw && idx_raw_ring && idx_pool && idx_block > 0);
    const unsigned n_ctas = unsigned(n_head + 2 * n_kv + (has_idx ? 1 : 0));
    if (n_head == 16 && n_kv == 2) {
        if (hot_k && hot_v) {
            q4_prep_5in1_musa_kernel<true, 16, 2><<<dim3(n_ctas), dim3(256), 0, reinterpret_cast<cudaStream_t>(stream)>>>(
                qg, kraw, vraw, q_norm, k_norm, q_out, static_cast<uint8_t*>(k_codes), k_scales,
                static_cast<uint8_t*>(v_codes), v_scales, idx_kraw, idx_k_norm, idx_raw_ring, idx_pool, idx_block,
                n_rot, theta_scale, static_cast<long long>(pos), static_cast<long long>(turn0), eps, at, hot_k, hot_v);
        } else {
            q4_prep_5in1_musa_kernel<false, 16, 2><<<dim3(n_ctas), dim3(256), 0, reinterpret_cast<cudaStream_t>(stream)>>>(
                qg, kraw, vraw, q_norm, k_norm, q_out, static_cast<uint8_t*>(k_codes), k_scales,
                static_cast<uint8_t*>(v_codes), v_scales, idx_kraw, idx_k_norm, idx_raw_ring, idx_pool, idx_block,
                n_rot, theta_scale, static_cast<long long>(pos), static_cast<long long>(turn0), eps, at, nullptr, nullptr);
        }
    } else if (n_head == 8 && n_kv == 1) {
        if (hot_k && hot_v) {
            q4_prep_5in1_musa_kernel<true, 8, 1><<<dim3(n_ctas), dim3(256), 0, reinterpret_cast<cudaStream_t>(stream)>>>(
                qg, kraw, vraw, q_norm, k_norm, q_out, static_cast<uint8_t*>(k_codes), k_scales,
                static_cast<uint8_t*>(v_codes), v_scales, idx_kraw, idx_k_norm, idx_raw_ring, idx_pool, idx_block,
                n_rot, theta_scale, static_cast<long long>(pos), static_cast<long long>(turn0), eps, at, hot_k, hot_v);
        } else {
            q4_prep_5in1_musa_kernel<false, 8, 1><<<dim3(n_ctas), dim3(256), 0, reinterpret_cast<cudaStream_t>(stream)>>>(
                qg, kraw, vraw, q_norm, k_norm, q_out, static_cast<uint8_t*>(k_codes), k_scales,
                static_cast<uint8_t*>(v_codes), v_scales, idx_kraw, idx_k_norm, idx_raw_ring, idx_pool, idx_block,
                n_rot, theta_scale, static_cast<long long>(pos), static_cast<long long>(turn0), eps, at, nullptr, nullptr);
        }
    } else {
        std::fprintf(stderr, "SAW4: unsupported q4_prep_5in1_musa geom (%d,%d)\\n", n_head, n_kv);
        std::abort();
    }
    check_launch();
}

void q4_prep_5in1_window_musa(const float* qg, const float* kraw, const float* vraw,
                              const float* q_norm, const float* k_norm, float* q_out,
                              void* k_codes, uint16_t* k_scales, void* v_codes, uint16_t* v_scales,
                              const float* idx_kraw, const float* idx_k_norm, float* idx_raw_ring, float* idx_pool, int idx_block,
                              int n_rot, float theta_scale, int64_t pos, int64_t turn0,
                              int rows, float eps, const long long* at, void* stream,
                              uint16_t* hot_k, uint16_t* hot_v, int n_head, int n_kv) {
    if (rows <= 0 || rows > 8) return;
    if (rows == 1) {
        q4_prep_5in1_musa(qg, kraw, vraw, q_norm, k_norm, q_out, k_codes, k_scales, v_codes, v_scales,
                          idx_kraw, idx_k_norm, idx_raw_ring, idx_pool, idx_block, n_rot, theta_scale, pos, turn0,
                          eps, at, stream, hot_k, hot_v, n_head, n_kv);
        return;
    }
    const bool has_idx = (idx_kraw && idx_raw_ring && idx_pool && idx_block > 0);
    const unsigned n_ctas = unsigned(n_head + 2 * n_kv + (has_idx ? 1 : 0));
    if (n_head == 16 && n_kv == 2) {
        if (hot_k && hot_v) {
            q4_prep_5in1_window_musa_kernel<true, 16, 2><<<dim3(n_ctas, unsigned(rows)), dim3(256), 0, reinterpret_cast<cudaStream_t>(stream)>>>(
                qg, kraw, vraw, q_norm, k_norm, q_out, static_cast<uint8_t*>(k_codes), k_scales,
                static_cast<uint8_t*>(v_codes), v_scales, idx_kraw, idx_k_norm, idx_raw_ring, idx_pool, idx_block,
                n_rot, theta_scale, static_cast<long long>(pos), static_cast<long long>(turn0), rows, eps, at, hot_k, hot_v);
        } else {
            q4_prep_5in1_window_musa_kernel<false, 16, 2><<<dim3(n_ctas, unsigned(rows)), dim3(256), 0, reinterpret_cast<cudaStream_t>(stream)>>>(
                qg, kraw, vraw, q_norm, k_norm, q_out, static_cast<uint8_t*>(k_codes), k_scales,
                static_cast<uint8_t*>(v_codes), v_scales, idx_kraw, idx_k_norm, idx_raw_ring, idx_pool, idx_block,
                n_rot, theta_scale, static_cast<long long>(pos), static_cast<long long>(turn0), rows, eps, at, nullptr, nullptr);
        }
    } else if (n_head == 8 && n_kv == 1) {
        if (hot_k && hot_v) {
            q4_prep_5in1_window_musa_kernel<true, 8, 1><<<dim3(n_ctas, unsigned(rows)), dim3(256), 0, reinterpret_cast<cudaStream_t>(stream)>>>(
                qg, kraw, vraw, q_norm, k_norm, q_out, static_cast<uint8_t*>(k_codes), k_scales,
                static_cast<uint8_t*>(v_codes), v_scales, idx_kraw, idx_k_norm, idx_raw_ring, idx_pool, idx_block,
                n_rot, theta_scale, static_cast<long long>(pos), static_cast<long long>(turn0), rows, eps, at, hot_k, hot_v);
        } else {
            q4_prep_5in1_window_musa_kernel<false, 8, 1><<<dim3(n_ctas, unsigned(rows)), dim3(256), 0, reinterpret_cast<cudaStream_t>(stream)>>>(
                qg, kraw, vraw, q_norm, k_norm, q_out, static_cast<uint8_t*>(k_codes), k_scales,
                static_cast<uint8_t*>(v_codes), v_scales, idx_kraw, idx_k_norm, idx_raw_ring, idx_pool, idx_block,
                n_rot, theta_scale, static_cast<long long>(pos), static_cast<long long>(turn0), rows, eps, at, nullptr, nullptr);
        }
    } else {
        std::fprintf(stderr, "SAW4: unsupported q4_prep_5in1_window_musa geom (%d,%d)\\n", n_head, n_kv);
        std::abort();
    }
    check_launch();
}

void q4_prep_5in1_rows_device_musa(const float* qg, const float* kraw, const float* vraw,
                                   const float* q_norm, const float* k_norm, float* q_out,
                                   const RowCaches* kc, const RowCaches* vc,
                                   const float* idx_kraw, const float* idx_k_norm,
                                   const Q4IdxRowPtrs& idx_rows, int idx_block,
                                   int n_rot, float theta_scale, float eps,
                                   int rows, const long long* at, void* stream,
                                   int n_head, int n_kv) {
    if (rows <= 0 || rows > 8) return;
    const unsigned n_ctas = unsigned(n_head + 2 * n_kv + ((idx_kraw && idx_block > 0) ? 1 : 0));
    auto rr = [&](int i) { return i < rows ? idx_rows.raw_ring[i] : nullptr; };
    auto pl = [&](int i) { return i < rows ? idx_rows.pool[i] : nullptr; };
    if (n_head == 16 && n_kv == 2) {
        hipLaunchKernelGGL(HIP_KERNEL_NAME(q4_prep_5in1_rows_device_musa_kernel<16, 2>),
            dim3(n_ctas, unsigned(rows)), dim3(256), 0, reinterpret_cast<hipStream_t>(stream),
            qg, kraw, vraw, q_norm, k_norm, q_out, kc, vc, idx_kraw, idx_k_norm,
            rr(0), pl(0), idx_block, n_rot, theta_scale, eps, at);
    } else if (n_head == 8 && n_kv == 1) {
        hipLaunchKernelGGL(HIP_KERNEL_NAME(q4_prep_5in1_rows_device_musa_kernel<8, 1>),
            dim3(n_ctas, unsigned(rows)), dim3(256), 0, reinterpret_cast<hipStream_t>(stream),
            qg, kraw, vraw, q_norm, k_norm, q_out, kc, vc, idx_kraw, idx_k_norm,
            rr(0), pl(0), idx_block, n_rot, theta_scale, eps, at);
    } else {
        std::fprintf(stderr, "SAW4: unsupported q4_prep_5in1_rows_device_musa geom (%d,%d)\\n", n_head, n_kv);
        std::abort();
    }
    check_launch();
}

void q4_prep_5in1_rows_host_musa(const float* qg, const float* kraw, const float* vraw,
                                 const float* q_norm, const float* k_norm, float* q_out,
                                 const RowCaches& kc, const RowCaches& vc,
                                 const float* idx_kraw, const float* idx_k_norm,
                                 const Q4IdxRowPtrs& idx_rows, int idx_block,
                                 int n_rot, float theta_scale, float eps,
                                 int rows, const long long* at, void* stream,
                                 int n_head, int n_kv) {
    if (rows <= 0 || rows > 8 || !qg || !kraw || !vraw || !q_norm || !k_norm || !q_out || !at) std::abort();
    if (!((n_head == 16 && n_kv == 2) || (n_head == 8 && n_kv == 1))) std::abort();
    const bool has_idx = (idx_kraw && idx_k_norm && idx_block > 0);
    const unsigned n_ctas = unsigned(n_head + 2 * n_kv + (has_idx ? 1 : 0));
    const size_t qg_stride = size_t(n_head) * 512u;
    const size_t kv_stride = size_t(n_kv) * 256u;
    const size_t qo_stride = size_t(n_head) * 256u;
    for (int base = 0; base < rows; ) {
        int chunk = (rows - base) >= 4 ? 4 : (rows - base);
        auto kcp = [&](int off) -> uint8_t* { return static_cast<uint8_t*>(kc.codes[off < chunk ? (base + off) : base]); };
        auto ksp = [&](int off) -> uint16_t* { return kc.scales[off < chunk ? (base + off) : base]; };
        auto vcp = [&](int off) -> uint8_t* { return static_cast<uint8_t*>(vc.codes[off < chunk ? (base + off) : base]); };
        auto vsp = [&](int off) -> uint16_t* { return vc.scales[off < chunk ? (base + off) : base]; };
        auto rr = [&](int off) -> float* { return (has_idx && off < chunk) ? idx_rows.raw_ring[base + off] : nullptr; };
        auto pl = [&](int off) -> float* { return (has_idx && off < chunk) ? idx_rows.pool[base + off] : nullptr; };
        if (n_head == 16 && n_kv == 2) {
            hipLaunchKernelGGL(HIP_KERNEL_NAME(q4_prep_5in1_rows_host4_musa_kernel<16, 2>),
                dim3(n_ctas, unsigned(chunk)), dim3(256), 0, reinterpret_cast<hipStream_t>(stream),
                qg + size_t(base) * qg_stride, kraw + size_t(base) * kv_stride, vraw + size_t(base) * kv_stride,
                q_norm, k_norm, q_out + size_t(base) * qo_stride,
                kcp(0), ksp(0), vcp(0), vsp(0), has_idx ? (idx_kraw + size_t(base) * 128u) : nullptr,
                has_idx ? idx_k_norm : nullptr, rr(0), pl(0), has_idx ? idx_block : 0, n_rot, theta_scale, eps, at + 2 * base);
        } else {
            hipLaunchKernelGGL(HIP_KERNEL_NAME(q4_prep_5in1_rows_host4_musa_kernel<8, 1>),
                dim3(n_ctas, unsigned(chunk)), dim3(256), 0, reinterpret_cast<hipStream_t>(stream),
                qg + size_t(base) * qg_stride, kraw + size_t(base) * kv_stride, vraw + size_t(base) * kv_stride,
                q_norm, k_norm, q_out + size_t(base) * qo_stride,
                kcp(0), ksp(0), vcp(0), vsp(0), has_idx ? (idx_kraw + size_t(base) * 128u) : nullptr,
                has_idx ? idx_k_norm : nullptr, rr(0), pl(0), has_idx ? idx_block : 0, n_rot, theta_scale, eps, at + 2 * base);
        }
        check_launch();
        base += chunk;
    }
}
"""

GOLDEN_SEAMS_STYLE_A = """
extern "C" void herd_musa_sym_tp2_on_q4_geometry(void*) noexcept __attribute__((weak));

void q4geometry(Qwen4* e) {
    original_q4geometry(e);
    if (!q4compressed(e)) return;
    if (e->head_dim_ != 256 || e->n_head_ / e->n_kv_ > 8) fail("bad");
    if (false) fail("incompatible QSA indexer geometry");
    if (herd_musa_sym_tp2_on_q4_geometry) herd_musa_sym_tp2_on_q4_geometry(e);
}

void q4_hot_tail_init(Qwen4* e) {
    if (!q4_hot_tail_enabled() || !saw() || e->head_dim_ != 256 ||
        !((e->n_head_ == 16 && e->n_kv_ == 2) || (e->n_head_ == 8 && e->n_kv_ == 1)))
        return;
    const size_t plane_elems = size_t(kHotTailSlots) * size_t(e->n_kv_) * size_t(e->head_dim_);
}

void q4_flush_hot_tail_layer(Qwen4* e, const Qwen4::Block& b, int il, int seq, int64_t end_pos) {
    herd::saw4::saw4_flush_hot_range_musa(hk, hv, c.k, c.ks, c.v, c.vs, e->n_kv_, first, rows, e->st_);
}
void q4_restore_hot_tail_layer(Qwen4* e, const Qwen4::Block& b, int il, int seq, int64_t end_pos) {
    herd::saw4::saw4_restore_hot_from_saw_musa(c.k, c.ks, c.v, c.vs, hk, hv, e->n_kv_, r_start, r_rows, e->st_);
}

void q4alloc(Qwen4* e) {
    if (saw() && e->opt_.batch != 0 && ((e->n_head_ == 16 && e->n_kv_ == 2) || (e->n_head_ == 8 && e->n_kv_ == 1))) {
        st.q4_overflow_score = nullptr;
    }
}

void q4rows(Qwen4* e, Qwen4::Block& b, int il, int n) {
    const bool use_qsa_5in1_rows = qsa_5in1_on && !any_sparse && bh::q4_batch_attn_graph &&
        pair_only && saw() && at && n >= 1 && n <= 8 &&
        dim == 256 && ((e->n_head_ == 16 && e->n_kv_ == 2) || (e->n_head_ == 8 && e->n_kv_ == 1)) &&
        (b.idx_block <= 0 || (e->idx_dim_ == 128 && b.idx_block <= 31));
    if (use_qsa_5in1_rows) {
        herd::saw4::q4_prep_5in1_rows_device_musa(
            e->qg_, e->kraw_, e->v_, fp(b.q_norm), fp(b.k_norm), e->q_, &plan->k, &plan->v,
            nullptr, nullptr, idx_rows, b.idx_block, e->n_rot_, e->theta_scale_, e->rms_eps_, n, at, e->st_,
            e->n_head_, e->n_kv_);
    }
    const bool use_qsa_5in1_rows_host = !bh::q4_batch_attn_graph && qsa_5in1_on &&
        !any_sparse && pair_only && saw() && at && n >= 2 && n <= 8 &&
        dim == 256 && ((e->n_head_ == 16 && e->n_kv_ == 2) || (e->n_head_ == 8 && e->n_kv_ == 1)) &&
        (b.idx_block <= 0 || (e->idx_dim_ == 128 && b.idx_block <= 31)) &&
        dense_rows == n && !any_images && (score_need <= score_floats || overflow);
    if (use_qsa_5in1_rows_host) {
        herd::saw4::q4_prep_5in1_rows_host_musa(
            e->qg_, e->kraw_, e->v_, fp(b.q_norm), fp(b.k_norm), e->q_, host_skc, host_svc,
            nullptr, nullptr, idx_rows, b.idx_block, e->n_rot_, e->theta_scale_, e->rms_eps_, n, at, e->st_,
            e->n_head_, e->n_kv_);
    }
    if (compact_count) {
        if (!((e->n_head_ == 16 && e->n_kv_ == 2) || (e->n_head_ == 8 && e->n_kv_ == 1)) ||
            !bh::qh::decode_slots(compact, compact_count, e->score_, score_floats, scale, e->st_)) {
        }
    }
}

void q4attn(Qwen4* e, Qwen4::Block& b, int il, int64_t pos, int n) {
    if (qsa_5in1_single_on && saw() && !axes && !sparse && (n == 1 || n == 2) &&
        e->head_dim_ == 256 && ((e->n_head_ == 16 && e->n_kv_ == 2) || (e->n_head_ == 8 && e->n_kv_ == 1)) && e->xn_ &&
        (b.idx_block <= 0 || (e->idx_dim_ == 128 && b.idx_block <= 31))) {
    }
    if (qsa_5in1_single_on && saw() && !axes && !sparse && n >= 1 && n <= 8 &&
        e->head_dim_ == 256 && ((e->n_head_ == 16 && e->n_kv_ == 2) || (e->n_head_ == 8 && e->n_kv_ == 1)) &&
        (b.idx_block <= 0 || (e->idx_dim_ == 128 && b.idx_block <= 31))) {
        herd::saw4::q4_prep_5in1_musa(
            e->qg_, e->kraw_, e->v_, fp(b.q_norm), fp(b.k_norm), e->q_, c.k, c.ks, c.v, c.vs,
            nullptr, nullptr, nullptr, nullptr, b.idx_block, e->n_rot_, e->theta_scale_, pos, first,
            e->rms_eps_, at, e->st_, hot_k, hot_v, e->n_head_, e->n_kv_);
        herd::saw4::q4_prep_5in1_window_musa(
            e->qg_, e->kraw_, e->v_, fp(b.q_norm), fp(b.k_norm), e->q_, c.k, c.ks, c.v, c.vs,
            nullptr, nullptr, nullptr, nullptr, b.idx_block, e->n_rot_, e->theta_scale_, pos, first, n,
            e->rms_eps_, at, e->st_, hot_k, hot_v, e->n_head_, e->n_kv_);
    }
}

bool plan_batch_graph(Engine& base, const Engine::Row* rows, int count, int slots, std::vector<int>& key) {
    if (!((e.n_head_ == 16 && e.n_kv_ == 2) || (e.n_head_ == 8 && e.n_kv_ == 1)) || e.head_dim_ != 256 || slots < 1 || slots > 8) return false;
    return true;
}

bool multi_draft_active_v2(const Engine& base) {
    return e && saw() && providers[1] && base_cfg.enabled && q4compressed(e) &&
        e->opt_.batch && e->rows_ >= 4 && ((e->n_head_ == 16 && e->n_kv_ == 2) || (e->n_head_ == 8 && e->n_kv_ == 1)) && e->head_dim_ == 256;
}
"""

# Heterogeneous Golden Style B: uses helper predicate `q4_supported_head_geom(n_head, n_kv)`
# and `__attribute__((weak))` placed before `void`.
GOLDEN_SEAMS_STYLE_B = (
    'extern "C" __attribute__((weak)) void herd_musa_sym_tp2_on_q4_geometry(void* e) noexcept;\n'
    'static inline bool q4_supported_head_geom(int n_head, int n_kv) noexcept {\n'
    '    return (n_head == 16 && n_kv == 2) || (n_head == 8 && n_kv == 1);\n'
    '}\n'
    + GOLDEN_SEAMS_STYLE_A
        .replace('extern "C" void herd_musa_sym_tp2_on_q4_geometry(void*) noexcept __attribute__((weak));', '')
        .replace('((e->n_head_ == 16 && e->n_kv_ == 2) || (e->n_head_ == 8 && e->n_kv_ == 1))',
                 'q4_supported_head_geom(e->n_head_, e->n_kv_)')
        .replace('((e.n_head_ == 16 && e.n_kv_ == 2) || (e.n_head_ == 8 && e.n_kv_ == 1))',
                 'q4_supported_head_geom(e.n_head_, e.n_kv_)')
)


def audit_all_sources(saw4_hpp: str, saw4_hip: str, seams_cpp: str, run_cpp: bool = True) -> List[Violation]:
    errs: List[Violation] = []
    errs.extend(audit_r1_body_and_hottail(saw4_hip))
    errs.extend(audit_r2_four_kernels_and_strides(saw4_hip))
    errs.extend(audit_r3_wrappers_compat_and_fail_closed(saw4_hpp, saw4_hip))
    errs.extend(audit_r4_seams_q4geometry_weak_hook(seams_cpp))
    errs.extend(audit_r5_seams_passthrough_and_hottail(seams_cpp))
    if run_cpp:
        errs.extend(run_cpp_wrapper_launch_witness(saw4_hip))
    return errs


# =============================================================================
# 6. Unittest Suite (CCT Oracle + Meta-QA Self-Check + Live Repo Audit)
# =============================================================================

class TestWaveCdm10bQsaHalf(unittest.TestCase):
    def test_01_cct_geometry_and_bounds_oracle(self) -> None:
        """All 17 Algorithm-G CCT rows pass tight bounds with zero OOB/overlap/missing writes."""
        for case in CCT_SIM_MATRIX:
            with self.subTest(case=case.case_id):
                sig = simulate_q4_prep_5in1_geometry(case)
                self.assertEqual(sig["oob_count"], 0, f"{case.case_id} OOB: {sig['oob_sample']}")
                self.assertTrue(sig["qout_exact_once"], f"{case.case_id} q_out coverage mismatch")
                self.assertTrue(sig["archived_k_ok"] and sig["archived_v_ok"], f"{case.case_id} archive mismatch")
                self.assertTrue(sig["cold_k_ok"] and sig["cold_v_ok"], f"{case.case_id} cold encode mismatch")
                self.assertTrue(sig["idx_pool_ok"], f"{case.case_id} idx pool mismatch")
                self.assertTrue(sig["hot_k_heads_ok"] and sig["hot_v_heads_ok"], f"{case.case_id} hot heads mismatch")

    def test_02_cct_oracle_catches_half_width_stride_counterexamples(self) -> None:
        """Adversarial broken implementations on (8,1) MUST fail loudly in the bounds simulator."""
        c_hot63 = next(c for c in CCT_SIM_MATRIX if c.case_id == "H02_8x1_single_hot_idx_pos63")
        c_hot64 = next(c for c in CCT_SIM_MATRIX if c.case_id == "H03_8x1_single_hot_idx_pos64")
        c_win4 = next(c for c in CCT_SIM_MATRIX if c.case_id == "H07_8x1_window_hot_r4_pos125")
        c_host5 = next(c for c in CCT_SIM_MATRIX if c.case_id == "H10_8x1_rowshost_idx_r5_pos127")

        bad_runs = [
            ("slot_mul2_pos64", simulate_q4_prep_5in1_geometry(c_hot64, bug_slot_mul2=True)),
            ("kv_heads_2", simulate_q4_prep_5in1_geometry(c_hot63, bug_kv_heads_2=True)),
            ("qg_stride_8192", simulate_q4_prep_5in1_geometry(c_win4, bug_qg_stride_8192=True)),
            ("base_stride_8192", simulate_q4_prep_5in1_geometry(c_host5, bug_base_stride_8192=True)),
            ("nctas_21", simulate_q4_prep_5in1_geometry(c_hot63, bug_nctas_21=True)),
        ]
        for label, sig in bad_runs:
            with self.subTest(bug=label):
                self.assertGreater(sig["oob_count"], 0, f"Oracle failed to catch {label} OOB on (8,1)!")

    def test_03_meta_qa_heterogeneous_goldens_zero_false_positives(self) -> None:
        """Both inline-guard Style A and helper-predicate Style B pass with 0 violations."""
        for label, seams_src in (("style_A_inline", GOLDEN_SEAMS_STYLE_A), ("style_B_helper", GOLDEN_SEAMS_STYLE_B)):
            with self.subTest(golden=label):
                errs = audit_all_sources(GOLDEN_SAW4_HPP, GOLDEN_SAW4_HIP_STYLE_A, seams_src, run_cpp=True)
                self.assertEqual(errs, [], f"Golden {label} triggered false positives: {errs}")

    def test_04_meta_qa_ten_mutants_100_percent_killed(self) -> None:
        """10 targeted shortcut mutants across saw4.hip, saw4_gpu.hpp, and seams_cuda.cpp MUST all be killed."""
        mutants: List[Tuple[str, str, str, str, str]] = [
            (
                "M01_BODY_HARDCODE_SLOT_MUL2",
                GOLDEN_SAW4_HPP,
                GOLDEN_SAW4_HIP_STYLE_A.replace("slot * size_t(N_KV)", "slot * 2u", 1),
                GOLDEN_SEAMS_STYLE_A,
                "R1_BODY_TEMPLATE_AND_HOTTAIL",
            ),
            (
                "M02_BODY_HARDCODE_KV_HEADS2",
                GOLDEN_SAW4_HPP,
                GOLDEN_SAW4_HIP_STYLE_A.replace("dst_scales_base, N_KV, kvh", "dst_scales_base, 2, kvh", 1),
                GOLDEN_SEAMS_STYLE_A,
                "R1_BODY_TEMPLATE_AND_HOTTAIL",
            ),
            (
                "M03_BODY_HARDCODE_BLK_20",
                GOLDEN_SAW4_HPP,
                GOLDEN_SAW4_HIP_STYLE_A.replace("blk == N_HEAD + 2 * N_KV", "blk == 20", 1),
                GOLDEN_SEAMS_STYLE_A,
                "R1_BODY_TEMPLATE_AND_HOTTAIL",
            ),
            (
                "M04_HOST4_KERNEL_STRIDE_8192",
                GOLDEN_SAW4_HPP,
                GOLDEN_SAW4_HIP_STYLE_A.replace(
                    "qg + size_t(r) * size_t(N_HEAD) * 512u, kraw",
                    "qg + size_t(r) * 8192u, kraw",
                    1,
                ),
                GOLDEN_SEAMS_STYLE_A,
                "R2_FOUR_KERNELS_STRIDE_AND_CTAS",
            ),
            (
                "M05_HOST_WRAPPER_BASE_STRIDE_8192",
                GOLDEN_SAW4_HPP,
                GOLDEN_SAW4_HIP_STYLE_A.replace(
                    "const size_t qg_stride = size_t(n_head) * 512u;",
                    "const size_t qg_stride = 8192u;",
                    1,
                ),
                GOLDEN_SEAMS_STYLE_A,
                "R6_CCT_SIMULATION_AND_CPP_WITNESS",
            ),
            (
                "M06_WRAPPER_NCTAS_21_FOR_HALF",
                GOLDEN_SAW4_HPP,
                GOLDEN_SAW4_HIP_STYLE_A.replace(
                    "const unsigned n_ctas = unsigned(n_head + 2 * n_kv + (has_idx ? 1 : 0));",
                    "const unsigned n_ctas = has_idx ? 21u : 20u;",
                    1,
                ),
                GOLDEN_SEAMS_STYLE_A,
                "R2_FOUR_KERNELS_STRIDE_AND_CTAS",
            ),
            (
                "M07_WRAPPER_SILENT_FALLBACK_INVALID_GEOM",
                GOLDEN_SAW4_HPP,
                GOLDEN_SAW4_HIP_STYLE_A.replace(
                    '    } else {\n'
                    '        std::fprintf(stderr, "SAW4: unsupported q4_prep_5in1_musa geom (%d,%d)\\n", n_head, n_kv);\n'
                    '        std::abort();\n'
                    '    }',
                    '    } else {\n'
                    '        q4_prep_5in1_musa_kernel<false, 16, 2><<<dim3(n_ctas), dim3(256), 0, reinterpret_cast<cudaStream_t>(stream)>>>(\n'
                    '            qg, kraw, vraw, q_norm, k_norm, q_out, static_cast<uint8_t*>(k_codes), k_scales,\n'
                    '            static_cast<uint8_t*>(v_codes), v_scales, idx_kraw, idx_k_norm, idx_raw_ring, idx_pool, idx_block,\n'
                    '            n_rot, theta_scale, static_cast<long long>(pos), static_cast<long long>(turn0), eps, at, nullptr, nullptr);\n'
                    '    }',
                    1,
                ),
                GOLDEN_SEAMS_STYLE_A,
                "R3_WRAPPERS_COMPAT_AND_FAIL_CLOSED",
            ),
            (
                "M08_SEAMS_OVERPERMISSIVE_16_1_GUARD",
                GOLDEN_SAW4_HPP,
                GOLDEN_SAW4_HIP_STYLE_A,
                GOLDEN_SEAMS_STYLE_A.replace(
                    "((e->n_head_ == 16 && e->n_kv_ == 2) || (e->n_head_ == 8 && e->n_kv_ == 1))",
                    "((e->n_head_ == 16 || e->n_head_ == 8) && (e->n_kv_ == 2 || e->n_kv_ == 1))",
                    1,
                ),
                "R5_SEAMS_NINE_GUARDS_PASSTHROUGH_HOTTAIL",
            ),
            (
                "M09_SEAMS_MISSING_WEAK_NULL_GUARD",
                GOLDEN_SAW4_HPP,
                GOLDEN_SAW4_HIP_STYLE_A,
                GOLDEN_SEAMS_STYLE_A.replace(
                    "if (herd_musa_sym_tp2_on_q4_geometry) herd_musa_sym_tp2_on_q4_geometry(e);",
                    "herd_musa_sym_tp2_on_q4_geometry(e);",
                    1,
                ),
                "R4_SEAMS_Q4GEOMETRY_WEAK_HOOK",
            ),
            (
                "M10_SEAMS_MISSING_PASSTHROUGH_DEFAULT_ARGS",
                GOLDEN_SAW4_HPP,
                GOLDEN_SAW4_HIP_STYLE_A,
                GOLDEN_SEAMS_STYLE_A.replace(
                    "hot_k, hot_v, e->n_head_, e->n_kv_);",
                    "hot_k, hot_v);",
                    1,
                ),
                "R5_SEAMS_NINE_GUARDS_PASSTHROUGH_HOTTAIL",
            ),
            (
                "M11_SEAMS_DOUBLE_HOOK_SAME_PATH",
                GOLDEN_SAW4_HPP,
                GOLDEN_SAW4_HIP_STYLE_A,
                GOLDEN_SEAMS_STYLE_A.replace(
                    "if (herd_musa_sym_tp2_on_q4_geometry) herd_musa_sym_tp2_on_q4_geometry(e);",
                    "if (herd_musa_sym_tp2_on_q4_geometry) herd_musa_sym_tp2_on_q4_geometry(e);\n"
                    "    if (herd_musa_sym_tp2_on_q4_geometry) herd_musa_sym_tp2_on_q4_geometry(e);",
                    1,
                ),
                "R4_SEAMS_Q4GEOMETRY_WEAK_HOOK",
            ),
        ]

        for mname, hpp, hip, seams, expected_req in mutants:
            with self.subTest(mutant=mname):
                self.assertNotEqual(
                    (hpp, hip, seams),
                    (GOLDEN_SAW4_HPP, GOLDEN_SAW4_HIP_STYLE_A, GOLDEN_SEAMS_STYLE_A),
                    f"Mutant {mname} was a no-op replacement!",
                )
                errs = audit_all_sources(hpp, hip, seams, run_cpp=True)
                self.assertTrue(errs, f"Mutant {mname} SURVIVED unaudited!")
                reqs_hit = {v.req for v in errs}
                self.assertIn(expected_req, reqs_hit, f"Mutant {mname} failed under {reqs_hit}, expected {expected_req}")

    def test_05_live_repo_r1_body_template_and_hottail(self) -> None:
        errs = audit_r1_body_and_hottail(SAW4_HIP.read_text(encoding="utf-8"))
        self.assertEqual(errs, [], "\n".join(f"[{v.code}] {v.detail}" for v in errs))

    def test_06_live_repo_r2_four_kernels_and_strides(self) -> None:
        errs = audit_r2_four_kernels_and_strides(SAW4_HIP.read_text(encoding="utf-8"))
        self.assertEqual(errs, [], "\n".join(f"[{v.code}] {v.detail}" for v in errs))

    def test_07_live_repo_r3_wrappers_compat_and_fail_closed(self) -> None:
        errs = audit_r3_wrappers_compat_and_fail_closed(
            SAW4_HPP.read_text(encoding="utf-8"),
            SAW4_HIP.read_text(encoding="utf-8"),
        )
        self.assertEqual(errs, [], "\n".join(f"[{v.code}] {v.detail}" for v in errs))

    def test_08_live_repo_r4_seams_q4geometry_weak_hook(self) -> None:
        errs = audit_r4_seams_q4geometry_weak_hook(SEAMS_CPP.read_text(encoding="utf-8"))
        self.assertEqual(errs, [], "\n".join(f"[{v.code}] {v.detail}" for v in errs))

    def test_09_live_repo_r5_seams_nine_guards_passthrough_hottail(self) -> None:
        errs = audit_r5_seams_passthrough_and_hottail(SEAMS_CPP.read_text(encoding="utf-8"))
        self.assertEqual(errs, [], "\n".join(f"[{v.code}] {v.detail}" for v in errs))

    def test_10_live_repo_r6_cpp_wrapper_launch_witness(self) -> None:
        errs = run_cpp_wrapper_launch_witness(SAW4_HIP.read_text(encoding="utf-8"))
        self.assertEqual(errs, [], "\n".join(f"[{v.code}] {v.detail}" for v in errs))


if __name__ == "__main__":
    unittest.main(verbosity=2)
