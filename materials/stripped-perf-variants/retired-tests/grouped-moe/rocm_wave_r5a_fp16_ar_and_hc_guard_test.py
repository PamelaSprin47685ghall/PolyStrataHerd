#!/usr/bin/env python3
"""
Adversarial Constrained Combinatorial Testing (CCT) + Live g++/hipcc Subprocess +
IEEE-754 FP16 Mathematical Oracle + 20-Mutant Kill Matrix for Wave R5-A:
  ROCm Coherent-Host FP16-Compressed AllReduce (4 KiB/row) +
  Single-CTA rows==1 AR #2 Fusion +
  HERD_MUSA_IMMA_HC=0 Dual-Layer Null-lo_xq Poka-Yoke Guard.

Ordered Requirements (N = 5, preserving precedence & dependency order):
  1. R1_AR_FP16_ENV_AND_PREFLIGHT_FAILCLOSED
       - Live `g++ -std=c++20` compiled subprocess directly including live
         `features/grouped-moe/src/musa_sym_tp2.hpp`:
         * 16-row single-variable CCT for `sym_tp2_parse_rocm_ar_fp16_env_value`:
           nullptr / "" / "0" -> false (rc=0); "1" -> true (rc=0); any invalid
           string ("true", "false", "2", "-1", "fp16", "1 ", " 1", "00", "01",
           "10", "on", "yes") -> SIGABRT with stderr naming
           `HERD_ROCM_SYM_TP2_AR_FP16` and `FATAL`.
         * 14-row cross-env preflight interaction CCT across
           (HERD_ROCM_IMMA_REPACK x HERD_ROCM_SYM_TP2 x HERD_ROCM_SYM_TP2_AR_FP16),
           confirming fail-closed abort even when HERD_ROCM_SYM_TP2=0/unset, and
           zero-regression default-OFF when unset.
         * Static + 5-mode preprocessed verification that `seams.cpp::preflight()`
           validates `HERD_ROCM_SYM_TP2_AR_FP16` under HIP_CXX_HOST and never
           leaks ROCm env validation into MUSA_CXX_HOST or CUDA_CXX_HOST.
  2. R2_FP16_COHERENT_AR_KERNELS_AND_RDNA2_MEMORDER
       - 5-mode preprocessor audit (`HIP_DEVICE`, `HIP_CXX_HOST`, `MUSA_DEVICE`,
         `MUSA_CXX_HOST`, `CUDA_CXX_HOST`) with strict #if/#endif balance and
         active-branch #define/#undef tracking across all 4 owned source files.
       - HIP-only `<hip/hip_fp16.h>`, `sym_tp2_rocm_ar_fp16_enabled()`,
         tri-state `sym_tp2_ar_1cta_mode()` + `sym_tp2_rocm_ar_fp16_1cta_max_rows()`
         (unset -> rows<=4, 0 -> rows==1, 1 -> rows<=8),
         dual-sided [-65504.0f, 65504.0f] `sym_tp2_clamp_f16` (forbidding 65536),
         `sym_tp2_pack_f4x2_to_h8`, 128-bit volatile vector `sym_tp2_ld_vol_u4` /
         `sym_tp2_ld_vol_f4` (forbidding plain `*ptr` or non-volatile casts), and
         `sym_tp2_unpack_h8_to_f4x2`.
       - All 6 FP16 Coherent-Host AllReduce kernels audited for exact RDNA2
         system-scope memory-ordering monotonicity:
           pack -> __threadfence_system -> __syncthreads -> store_flag_rel ->
           wait_flag_backoff -> __syncthreads -> __threadfence_system -> ld_vol_u4,
         ping-pong slot `(seq - 1u) & 1u`, zero direct non-volatile peer inbox
         dereference, explicit `eid >= 0` guard strictly before `d_buf`/`d4` load
         (0.0f * NaN immunity), `reg_direct` (rows <= 4 && n_vec8 <= 256) with
         FP32 `local_tmp` fallback for rows 5..8, FP32 `local_tmp` preservation
         in multi-CTA push, and unaligned-safe `tap_out` handling.
       - Host dispatch guards (`ar_fp16_on && (dim & 7) == 0` for AR #1;
         `ar_fp16_on && aligned16 && (n_embd & 7) == 0` for AR #2), tri-state
         `rows <= ar_1cta_max_rows` 1-CTA gating, exact multi-CTA kernel launch
         ordering (push -> signal_wait -> add/gr_write), and intact FP32 fallback
         + MUSA zero-regression.
       - Live `/opt/rocm/bin/hipcc --offload-arch=gfx1030 -std=c++20 -c/-S`
         compile, `nm -C` symbol audit, and RDNA2 ISA verification of 128-bit
         `flat_load_dwordx4 ... glc dlc` with zero scratch (`private_segment_fixed_size: 0`).
  3. R3_IEEE754_FP16_CLAMP_AND_ZERO_NAN_ORACLE
       - Exact IEEE-754 binary16/binary32 oracle (Python `struct` + live C++20
         `std::fminf`/`std::fmaxf` witness) covering normal residuals [-50, 50],
         subnormals, -0.0/+0.0, exact boundary +/-65504.0, Inf-rounding threshold
         +/-65520.0, off-by-one +/-65536.0, +/-70000.0, +/-1e5, +/-1e38, +/-Inf.
       - Counterexample falsification proving unclamped 65520.0f / 70000.0f and
         wrong-bound 65536.0f turn into +Inf and poison residuals with NaN.
       - End-to-end 2-rank AR #1 and AR #2 (MoE combine + shared gate + FP16
         ping-pong exchange + GR write + optional tap_out) oracle across
         {all_even, all_odd, mixed_4_4, zero_local_hit} x {NaN, +Inf, -Inf}
         non-local poison x {normal, overflow_70k} x rows x hc, proving BOTH
         zero NaN/Inf AND tight numeric accuracy (< 1e-3 in normal regime,
         defeating silent `-65504.0f` NaN-swallowing bugs), plus falsification
         counterexample when `eid >= 0` is removed.
  4. R4_HC_ZERO_NULL_LO_XQ_POKA_YOKE
       - Dual-layer defense across `grouped.hip` and `seams.cpp`:
         * Proves non-MUSA `q4_gr_up_{q6k,q8}_nofence_kernel` unconditionally
           dereferences `lo_xq` (making the guard physically necessary).
         * Layer 1 (`grouped.hip::q4_gr_up_nofence`): under HIP_DEVICE,
           HIP_CXX_HOST, CUDA_CXX_HOST, entry MUST reject `!lo_xq` before any
           kernel launch (`if (!lo_xq) return false;`); under MUSA_DEVICE,
           retains inline `lo_f32` quantization zero-regression.
         * Layer 2 (`seams.cpp::q4_gr_finish`): under HIP_CXX_HOST (with
           HERD_IMMA_REPACK_ENGINE derived via `#define`), `up_direct_f32` MUST
           be constant `false` (never calling `q4_gr_up_nofence(..., nullptr, ...)`
           when `HERD_MUSA_IMMA_HC=0`), while MUSA_CXX_HOST preserves dynamic
           `up_direct_f32` zero-regression and HIP default-OFF passthrough holds.
  5. R5_ADVERSARIAL_14_MUTANT_KILL_MATRIX
       - 0 false positives on the canonical live source files.
       - 20 targeted single-fault adversarial mutants (exceeding the 14-mutant
         floor), 20/20 verified non-noop and killed by exact rule ID prefix.

Algorithm G Coordinate Axes:
  - Env axis        : HERD_ROCM_IMMA_REPACK x HERD_ROCM_SYM_TP2 x
                      HERD_ROCM_SYM_TP2_AR_FP16 x HERD_MUSA_IMMA_HC
  - Build-mode axis : {HIP_DEVICE, HIP_CXX_HOST, MUSA_DEVICE, MUSA_CXX_HOST,
                       CUDA_CXX_HOST}
  - Dispatch axis   : ar_fp16_on x rows({0,1,2,4,5,8,9,16}) x dim_mod8({0,4,2}) x
                      aligned16({T,F}) x ar_1cta_mode({-1,0,1})
  - Numeric/NaN axis: residual_regime({normal, subnormal, boundary_65504,
                      threshold_65520, overflow_70k, inf}) x
                      expert_split({all_even, all_odd, mixed_4_4, zero_local_hit}) x
                      poison({NaN, +Inf, -Inf}) x hc({1, 2, 4})
  - HC-guard axis   : build_mode({HIP, MUSA}) x lo_xq({null, valid}) x
                      lo_f32({null, valid}) x w_type({8, 14, 12}) x hc_lr

Runnable command:
  PYTHONDONTWRITEBYTECODE=1 python3 -B \
    /home/kunweiz/PolyStrataHerd-rocm/features/grouped-moe/tests/rocm_wave_r5a_fp16_ar_and_hc_guard_test.py -v
"""

from __future__ import annotations

import math
import os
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
GM_DIR = REPO_ROOT / "features" / "grouped-moe"
GM_SRC = GM_DIR / "src"

HDR_SYM_TP2 = GM_SRC / "musa_sym_tp2.hpp"
SRC_SYM_TP2 = GM_SRC / "musa_sym_tp2.hip"
SRC_GROUPED = GM_SRC / "grouped.hip"
SRC_SEAMS = GM_SRC / "seams.cpp"

ORDERED_REQS: Tuple[str, ...] = (
    "R1_AR_FP16_ENV_AND_PREFLIGHT_FAILCLOSED",
    "R2_FP16_COHERENT_AR_KERNELS_AND_RDNA2_MEMORDER",
    "R3_IEEE754_FP16_CLAMP_AND_ZERO_NAN_ORACLE",
    "R4_HC_ZERO_NULL_LO_XQ_POKA_YOKE",
    "R5_ADVERSARIAL_14_MUTANT_KILL_MATRIX",
)

# Meaningful CCT subsets of 2^N covered by this suite (singleton + critical interactions).
COVERED_CCT_SUBSETS: Tuple[Tuple[str, ...], ...] = (
    ("R1_AR_FP16_ENV_AND_PREFLIGHT_FAILCLOSED",),
    ("R2_FP16_COHERENT_AR_KERNELS_AND_RDNA2_MEMORDER",),
    ("R3_IEEE754_FP16_CLAMP_AND_ZERO_NAN_ORACLE",),
    ("R4_HC_ZERO_NULL_LO_XQ_POKA_YOKE",),
    ("R1_AR_FP16_ENV_AND_PREFLIGHT_FAILCLOSED", "R2_FP16_COHERENT_AR_KERNELS_AND_RDNA2_MEMORDER"),
    ("R2_FP16_COHERENT_AR_KERNELS_AND_RDNA2_MEMORDER", "R3_IEEE754_FP16_CLAMP_AND_ZERO_NAN_ORACLE"),
    ("R1_AR_FP16_ENV_AND_PREFLIGHT_FAILCLOSED", "R4_HC_ZERO_NULL_LO_XQ_POKA_YOKE"),
    ("R2_FP16_COHERENT_AR_KERNELS_AND_RDNA2_MEMORDER", "R4_HC_ZERO_NULL_LO_XQ_POKA_YOKE"),
    (
        "R1_AR_FP16_ENV_AND_PREFLIGHT_FAILCLOSED",
        "R2_FP16_COHERENT_AR_KERNELS_AND_RDNA2_MEMORDER",
        "R4_HC_ZERO_NULL_LO_XQ_POKA_YOKE",
        "R5_ADVERSARIAL_14_MUTANT_KILL_MATRIX",
    ),
)

MODES: Dict[str, Dict[str, int]] = {
    "HIP_DEVICE": {
        "STRATA_USE_HIP": 1,
        "__HIPCC__": 1,
        "__HIP_PLATFORM_AMD__": 1,
        "__HIP_DEVICE_COMPILE__": 1,
        "__AMDGCN__": 1,
    },
    "HIP_CXX_HOST": {
        "STRATA_USE_HIP": 1,
        "__HIP_PLATFORM_AMD__": 1,
    },
    "MUSA_DEVICE": {
        "__MUSA_BUILD__": 1,
        "__MUSA_ARCH__": 210,
        "STRATA_ENABLE_MUSA": 1,
    },
    "MUSA_CXX_HOST": {
        "__MUSA_BUILD__": 1,
        "STRATA_ENABLE_MUSA": 1,
    },
    "CUDA_CXX_HOST": {
        "STRATA_USE_CUDA": 1,
    },
}

R5A_FP16_KERNELS: Tuple[str, ...] = (
    "sym_tp2_allreduce_1cta_fp16_kernel",
    "sym_tp2_ar_push_fp16_kernel",
    "sym_tp2_ar_add_fp16_kernel",
    "sym_tp2_moe_combine_ar_gr_write_1cta_fp16_kernel",
    "sym_tp2_moe_combine_push_fp16_kernel",
    "sym_tp2_ar_gr_write_fp16_kernel",
)


@dataclass(frozen=True)
class Finding:
    rule_id: str
    file: str
    detail: str


# ---------------------------------------------------------------------------
# Comment stripper, 5-mode C++ conditional preprocessor (with #define tracking)
# and brace-balanced function body extractor
# ---------------------------------------------------------------------------
def strip_comments(src: str) -> str:
    out: List[str] = []
    i, n = 0, len(src)
    in_str = False
    in_chr = False
    while i < n:
        c = src[i]
        nxt = src[i + 1] if i + 1 < n else ""
        if in_str:
            out.append(c)
            if c == "\\" and i + 1 < n:
                out.append(nxt)
                i += 2
                continue
            if c == '"':
                in_str = False
            i += 1
            continue
        if in_chr:
            out.append(c)
            if c == "\\" and i + 1 < n:
                out.append(nxt)
                i += 2
                continue
            if c == "'":
                in_chr = False
            i += 1
            continue
        if c == '"':
            in_str = True
            out.append(c)
            i += 1
            continue
        if c == "'":
            in_chr = True
            out.append(c)
            i += 1
            continue
        if c == "/" and nxt == "/":
            while i < n and src[i] != "\n":
                i += 1
            continue
        if c == "/" and nxt == "*":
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


def _eval_pp_expr(expr: str, defs: Dict[str, int]) -> bool:
    s = re.sub(r"//.*", "", expr).strip()
    s = re.sub(r"/\*.*?\*/", "", s)
    s = re.sub(
        r"defined\s*\(\s*([A-Za-z_]\w*)\s*\)",
        lambda m: "1" if m.group(1) in defs else "0",
        s,
    )
    s = re.sub(
        r"defined\s+([A-Za-z_]\w*)",
        lambda m: "1" if m.group(1) in defs else "0",
        s,
    )
    s = re.sub(r"\b([A-Za-z_]\w*)\b", lambda m: str(defs.get(m.group(1), 0)), s)
    s = s.replace("&&", " and ").replace("||", " or ")
    s = re.sub(r"!(?!=)", " not ", s)
    s = re.sub(r"\b(\d+)[uUlL]+\b", r"\1", s)
    try:
        return bool(eval(s, {"__builtins__": {}}, {}))
    except Exception:
        return False


def preprocess(src: str, initial_defs: Dict[str, int]) -> Tuple[str, Optional[str]]:
    """5-mode conditional preprocessor with strict #if/#endif balance and active #define/#undef."""
    defs = dict(initial_defs)
    # Join backslash-continued directive lines first.
    raw_lines = src.splitlines()
    lines: List[str] = []
    i = 0
    while i < len(raw_lines):
        cur = raw_lines[i]
        while cur.endswith("\\") and i + 1 < len(raw_lines):
            i += 1
            cur = cur[:-1] + raw_lines[i]
        lines.append(cur)
        i += 1

    out: List[str] = []
    # stack entries: (parent_active, branch_taken, cur_active, seen_else)
    stack: List[Tuple[bool, bool, bool, bool]] = []
    for lineno, line in enumerate(lines, 1):
        s = line.lstrip()
        if s.startswith("#"):
            m = re.match(r"^#\s*([A-Za-z_]\w*)(.*)$", s)
            if m:
                kw, rest = m.group(1), m.group(2).strip()
                parent_active = all(e[2] for e in stack)
                if kw == "ifdef":
                    name = rest.split()[0] if rest else ""
                    cond = parent_active and (name in defs)
                    stack.append((parent_active, cond, cond, False))
                    out.append("")
                    continue
                if kw == "ifndef":
                    name = rest.split()[0] if rest else ""
                    cond = parent_active and (name not in defs)
                    stack.append((parent_active, cond, cond, False))
                    out.append("")
                    continue
                if kw == "if":
                    cond = parent_active and _eval_pp_expr(rest, defs)
                    stack.append((parent_active, cond, cond, False))
                    out.append("")
                    continue
                if kw == "elif":
                    if not stack:
                        return "", f"unmatched #elif at line {lineno}"
                    p_act, taken, _, seen_else = stack.pop()
                    if seen_else:
                        return "", f"#elif after #else at line {lineno}"
                    cond = p_act and (not taken) and _eval_pp_expr(rest, defs)
                    stack.append((p_act, taken or cond, cond, False))
                    out.append("")
                    continue
                if kw == "else":
                    if not stack:
                        return "", f"unmatched #else at line {lineno}"
                    p_act, taken, _, seen_else = stack.pop()
                    if seen_else:
                        return "", f"duplicate #else at line {lineno}"
                    cond = p_act and (not taken)
                    stack.append((p_act, True, cond, True))
                    out.append("")
                    continue
                if kw == "endif":
                    if not stack:
                        return "", f"unmatched #endif at line {lineno}"
                    stack.pop()
                    out.append("")
                    continue
                if parent_active and kw == "define":
                    dm = re.match(r"^([A-Za-z_]\w*)(?:\s+([0-9]+))?(?:\s|$)", rest)
                    if dm and not re.match(r"^[A-Za-z_]\w*\(", rest):
                        defs[dm.group(1)] = int(dm.group(2)) if dm.group(2) is not None else 1
                elif parent_active and kw == "undef":
                    um = re.match(r"^([A-Za-z_]\w*)", rest)
                    if um:
                        defs.pop(um.group(1), None)
        if all(e[2] for e in stack):
            out.append(line)
        else:
            out.append("")
    if stack:
        return "", f"unclosed #if block(s): depth={len(stack)}"
    return "\n".join(out), None


def extract_function_body(code: str, name: str) -> Optional[str]:
    """Extract brace-balanced body (including signature) for a C++/HIP function definition."""
    pat = re.compile(rf"\b{re.escape(name)}\s*\(")
    for m in pat.finditer(code):
        # Skip calls preceded by `.` or `->` or `return` or `=` or `(` or `,`
        before = code[max(0, m.start() - 40) : m.start()].rstrip()
        if before.endswith((".", "->", "=", "(", ",", "!", "&", "|", "+", "-", "*", "return", "&&", "||")):
            continue
        # Match balanced parameter list `(...)`
        p = m.end() - 1
        depth = 0
        n = len(code)
        while p < n:
            if code[p] == "(":
                depth += 1
            elif code[p] == ")":
                depth -= 1
                if depth == 0:
                    p += 1
                    break
            p += 1
        if depth != 0:
            continue
        # Skip qualifiers (const, noexcept, override, etc.) to `{` or `;`
        q = p
        while q < n and code[q] not in "{;":
            q += 1
        if q >= n or code[q] != "{":
            continue
        # Extract balanced `{ ... }`
        b_depth = 0
        end = q
        while end < n:
            ch = code[end]
            if ch == "{":
                b_depth += 1
            elif ch == "}":
                b_depth -= 1
                if b_depth == 0:
                    return code[m.start() : end + 1]
            end += 1
    return None


def _check_ordered_markers(
    body: str,
    markers: Sequence[Tuple[str, str]],
) -> Optional[str]:
    """Assert regex markers appear in strictly ascending start-offset order."""
    last_pos = -1
    last_label = ""
    for label, pattern in markers:
        m = re.search(pattern, body, re.S)
        if not m:
            return f"missing required marker '{label}' (pattern={pattern})"
        if m.start() <= last_pos:
            # Try searching after last_pos for repeated markers like __threadfence_system / __syncthreads
            m2 = re.search(pattern, body[last_pos + 1 :], re.S)
            if not m2:
                return f"marker '{label}' does not occur after '{last_label}'"
            last_pos = last_pos + 1 + m2.start()
        else:
            last_pos = m.start()
        last_label = label
    return None


# ---------------------------------------------------------------------------
# Pure, mutant-testable static + semantic contract auditor across all 4 files
# ---------------------------------------------------------------------------
def load_live_sources() -> Dict[str, str]:
    return {
        "musa_sym_tp2.hpp": HDR_SYM_TP2.read_text(encoding="utf-8"),
        "musa_sym_tp2.hip": SRC_SYM_TP2.read_text(encoding="utf-8"),
        "grouped.hip": SRC_GROUPED.read_text(encoding="utf-8"),
        "seams.cpp": SRC_SEAMS.read_text(encoding="utf-8"),
    }


def audit_all(sources: Dict[str, str]) -> List[Finding]:
    findings: List[Finding] = []
    pp: Dict[str, Dict[str, str]] = {}

    # 0. Strict 5-mode preprocessor balance across all 4 files
    for fname, raw in sources.items():
        pp[fname] = {}
        for mode_name, defs in MODES.items():
            expanded, err = preprocess(raw, defs)
            if err is not None:
                findings.append(
                    Finding(
                        f"R2_PP_BALANCE_{mode_name}",
                        fname,
                        f"preprocessor error in {mode_name}: {err}",
                    )
                )
            pp[fname][mode_name] = strip_comments(expanded)

    # -----------------------------------------------------------------------
    # R1: Header parser + seams.cpp::preflight() fail-closed wiring
    # -----------------------------------------------------------------------
    hpp_hip = pp["musa_sym_tp2.hpp"]["HIP_CXX_HOST"]
    parser_body = extract_function_body(hpp_hip, "sym_tp2_parse_rocm_ar_fp16_env_value")
    if not parser_body:
        findings.append(
            Finding(
                "R1_ENV_PARSER_MISSING",
                "musa_sym_tp2.hpp",
                "sym_tp2_parse_rocm_ar_fp16_env_value not defined",
            )
        )
    else:
        if "HERD_ROCM_SYM_TP2_AR_FP16" not in parser_body or "std::abort()" not in parser_body:
            findings.append(
                Finding(
                    "R1_ENV_PARSER_ABORT",
                    "musa_sym_tp2.hpp",
                    "parser must log HERD_ROCM_SYM_TP2_AR_FP16 and call std::abort()",
                )
            )

    seams_hip = pp["seams.cpp"]["HIP_CXX_HOST"]
    seams_musa = pp["seams.cpp"]["MUSA_CXX_HOST"]
    seams_cuda = pp["seams.cpp"]["CUDA_CXX_HOST"]

    preflight_hip = extract_function_body(seams_hip, "preflight")
    if not preflight_hip:
        findings.append(Finding("R1_PREFLIGHT_MISSING", "seams.cpp", "preflight() missing under HIP_CXX_HOST"))
    else:
        if not re.search(
            r'sym_tp2_parse_rocm_ar_fp16_env_value\s*\(\s*std::getenv\s*\(\s*"HERD_ROCM_SYM_TP2_AR_FP16"\s*\)\s*\)',
            preflight_hip,
        ):
            findings.append(
                Finding(
                    "R1_PREFLIGHT_AR_FP16_MISSING",
                    "seams.cpp",
                    "HIP preflight() must validate HERD_ROCM_SYM_TP2_AR_FP16 via sym_tp2_parse_rocm_ar_fp16_env_value",
                )
            )

    for non_hip_mode, src_txt in (("MUSA_CXX_HOST", seams_musa), ("CUDA_CXX_HOST", seams_cuda)):
        pf = extract_function_body(src_txt, "preflight") or ""
        if "HERD_ROCM_SYM_TP2_AR_FP16" in pf or "sym_tp2_parse_rocm_ar_fp16_env_value" in pf:
            findings.append(
                Finding(
                    f"R1_PREFLIGHT_LEAK_{non_hip_mode}",
                    "seams.cpp",
                    f"ROCm AR_FP16 preflight leaked into {non_hip_mode}",
                )
            )

    # -----------------------------------------------------------------------
    # R2: FP16 Coherent-Host AR kernels, primitives, RDNA2 memorder, dispatch,
    #     and MUSA zero-regression
    # -----------------------------------------------------------------------
    hip_dev = pp["musa_sym_tp2.hip"]["HIP_DEVICE"]
    musa_dev = pp["musa_sym_tp2.hip"]["MUSA_DEVICE"]
    cuda_host = pp["musa_sym_tp2.hip"]["CUDA_CXX_HOST"]

    if not re.search(r"#\s*include\s*<hip/hip_fp16\.h>", hip_dev):
        findings.append(
            Finding("R2_HIP_FP16_HEADER_MISSING", "musa_sym_tp2.hip", "HIP build must include <hip/hip_fp16.h>")
        )
    for leak_mode, txt in (("MUSA_DEVICE", musa_dev), ("CUDA_CXX_HOST", cuda_host)):
        if "hip_fp16.h" in txt:
            findings.append(
                Finding(
                    f"R2_MUSA_FP16_HEADER_LEAK",
                    "musa_sym_tp2.hip",
                    f"<hip/hip_fp16.h> leaked into {leak_mode}",
                )
            )
        for kname in R5A_FP16_KERNELS:
            if kname in txt:
                findings.append(
                    Finding(
                        f"R2_NON_HIP_KERNEL_LEAK",
                        "musa_sym_tp2.hip",
                        f"HIP-only kernel {kname} leaked into {leak_mode}",
                    )
                )

    # MUSA zero-regression checks on original FP32 paths
    for musa_orig in (
        "sym_tp2_allreduce_1cta_f32_kernel",
        "sym_tp2_moe_combine_push_vec4_kernel",
        "sym_tp2_ar_gr_write_vec4_kernel",
    ):
        if not extract_function_body(musa_dev, musa_orig):
            findings.append(
                Finding("R2_MUSA_ORIG_KERNEL_REGRESSION", "musa_sym_tp2.hip", f"MUSA_DEVICE lost {musa_orig}")
            )

    # sym_tp2_rocm_ar_fp16_enabled
    en_body = extract_function_body(hip_dev, "sym_tp2_rocm_ar_fp16_enabled")
    if not en_body or not re.search(
        r'sym_tp2_parse_rocm_ar_fp16_env_value\s*\(\s*std::getenv\s*\(\s*"HERD_ROCM_SYM_TP2_AR_FP16"\s*\)\s*\)',
        en_body,
    ):
        findings.append(
            Finding(
                "R2_ROCM_AR_FP16_ENABLED_HELPER",
                "musa_sym_tp2.hip",
                "sym_tp2_rocm_ar_fp16_enabled must call sym_tp2_parse_rocm_ar_fp16_env_value(std::getenv(...))",
            )
        )

    # sym_tp2_clamp_f16: dual-sided [-65504.0f, 65504.0f] clamp, forbid 65536
    clamp_body = extract_function_body(hip_dev, "sym_tp2_clamp_f16")
    if not clamp_body:
        findings.append(Finding("R2_FP16_CLAMP_MISSING", "musa_sym_tp2.hip", "sym_tp2_clamp_f16 missing"))
    else:
        has_lo = bool(re.search(r"fmaxf\s*\([^;]*-65504(?:\.0)?f", clamp_body))
        has_hi = bool(re.search(r"fminf\s*\([^;]*,\s*65504(?:\.0)?f", clamp_body))
        has_bad_65536 = "65536" in clamp_body
        if not (has_lo and has_hi) or has_bad_65536:
            findings.append(
                Finding(
                    "R2_FP16_CLAMP_BOUNDS",
                    "musa_sym_tp2.hip",
                    f"sym_tp2_clamp_f16 must clamp both [-65504.0f, 65504.0f] without 65536 (lo={has_lo}, hi={has_hi})",
                )
            )

    # sym_tp2_pack_h2 / sym_tp2_pack_f4x2_to_h8
    pack_h2 = extract_function_body(hip_dev, "sym_tp2_pack_h2") or ""
    pack_h8 = extract_function_body(hip_dev, "sym_tp2_pack_f4x2_to_h8") or ""
    if not pack_h8:
        findings.append(Finding("R2_FP16_PACK_MISSING", "musa_sym_tp2.hip", "sym_tp2_pack_f4x2_to_h8 missing"))
    else:
        combined_pack = pack_h2 + "\n" + pack_h8
        if "sym_tp2_clamp_f16" not in combined_pack:
            findings.append(
                Finding("R2_FP16_PACK_UNCLAMPED", "musa_sym_tp2.hip", "FP16 pack path must call sym_tp2_clamp_f16")
            )
        if "__floats2half2_rn" not in combined_pack and "__float2half_rn" not in combined_pack:
            findings.append(
                Finding("R2_FP16_PACK_CONVERT", "musa_sym_tp2.hip", "FP16 pack path must convert via half intrinsic")
            )

    # sym_tp2_ar_1cta_mode + sym_tp2_rocm_ar_fp16_1cta_max_rows tri-state contract
    mode_body = extract_function_body(hip_dev, "sym_tp2_ar_1cta_mode")
    if (
        not mode_body
        or '"HERD_ROCM_SYM_TP2_AR_1CTA"' not in mode_body
        or '"HERD_MUSA_SYM_TP2_AR_1CTA"' not in mode_body
        or "return -1;" not in mode_body
    ):
        findings.append(
            Finding(
                "R2_AR_1CTA_TRISTATE_MISSING",
                "musa_sym_tp2.hip",
                "sym_tp2_ar_1cta_mode must parse HERD_ROCM_SYM_TP2_AR_1CTA / HERD_MUSA_SYM_TP2_AR_1CTA with tri-state -1/0/1",
            )
        )
    max_rows_body = extract_function_body(hip_dev, "sym_tp2_rocm_ar_fp16_1cta_max_rows")
    if not max_rows_body or not re.search(
        r"\(\s*ar_mode\s*==\s*1\s*\)\s*\?\s*8\s*:\s*\(\s*ar_mode\s*==\s*0\s*\?\s*1\s*:\s*3\s*\)",
        max_rows_body,
    ):
        findings.append(
            Finding(
                "R2_AR_1CTA_MAX_ROWS_CONTRACT",
                "musa_sym_tp2.hip",
                "sym_tp2_rocm_ar_fp16_1cta_max_rows must map tri-state mode: 1->8, 0->1, unset(-1)->3",
            )
        )

    # 128-bit volatile vector coherent loads under HIP_DEVICE (ext_vector_type(4)), never bare `*ptr`
    has_u32x4_typedef = bool(
        re.search(r"typedef\s+uint32_t\s+sym_tp2_u32x4\s+__attribute__\s*\(\(\s*ext_vector_type\s*\(\s*4\s*\)\s*\)\)", hip_dev)
    )
    has_f32x4_typedef = bool(
        re.search(r"typedef\s+float\s+sym_tp2_f32x4\s+__attribute__\s*\(\(\s*ext_vector_type\s*\(\s*4\s*\)\s*\)\)", hip_dev)
    )
    ld_vol = extract_function_body(hip_dev, "sym_tp2_ld_vol_u4")
    if not ld_vol:
        findings.append(Finding("R2_VOL_LD_U4_MISSING", "musa_sym_tp2.hip", "sym_tp2_ld_vol_u4 missing"))
    else:
        has_vol_vec = has_u32x4_typedef and bool(re.search(r"const\s+volatile\s+sym_tp2_u32x4\s*\*", ld_vol))
        has_4_lanes = all(f"[{k}]" in ld_vol for k in (0, 1, 2, 3))
        has_bare_deref = bool(re.search(r"return\s+\*\s*ptr\s*;", ld_vol))
        if not has_vol_vec or not has_4_lanes or has_bare_deref:
            findings.append(
                Finding(
                    "R2_VOL_LD_U4_NON_VOLATILE",
                    "musa_sym_tp2.hip",
                    "sym_tp2_ld_vol_u4 must perform 128-bit volatile sym_tp2_u32x4 read (4 lanes) and never bare `*ptr`",
                )
            )

    ld_vol_f4 = extract_function_body(hip_dev, "sym_tp2_ld_vol_f4")
    if not ld_vol_f4 or not has_f32x4_typedef or not re.search(r"const\s+volatile\s+sym_tp2_f32x4\s*\*", ld_vol_f4):
        findings.append(
            Finding(
                "R2_VOL_LD_F4_NON_VOLATILE",
                "musa_sym_tp2.hip",
                "HIP_DEVICE sym_tp2_ld_vol_f4 must perform 128-bit volatile sym_tp2_f32x4 read",
            )
        )
    ld_vol_f4_musa = extract_function_body(musa_dev, "sym_tp2_ld_vol_f4")
    if not ld_vol_f4_musa or not re.search(r"const\s+volatile\s+float\s*\*", ld_vol_f4_musa):
        findings.append(
            Finding(
                "R2_MUSA_VOL_LD_F4_REGRESSION",
                "musa_sym_tp2.hip",
                "MUSA_DEVICE sym_tp2_ld_vol_f4 must retain volatile float* 4-lane read",
            )
        )

    # sym_tp2_unpack_h8_to_f4x2
    unpack_h8 = extract_function_body(hip_dev, "sym_tp2_unpack_h8_to_f4x2")
    if not unpack_h8 or "__half22float2" not in unpack_h8:
        findings.append(
            Finding("R2_FP16_UNPACK_MISSING", "musa_sym_tp2.hip", "sym_tp2_unpack_h8_to_f4x2 must unpack via __half22float2")
        )

    # Check all 6 FP16 kernels exist
    kbodies: Dict[str, str] = {}
    for kname in R5A_FP16_KERNELS:
        body = extract_function_body(hip_dev, kname)
        if not body:
            findings.append(Finding("R2_FP16_KERNEL_MISSING", "musa_sym_tp2.hip", f"missing kernel {kname}"))
        else:
            kbodies[kname] = body

    # Volatile-only peer inbox read check on all 4 reader kernels
    reader_kernels_and_vars = (
        ("sym_tp2_allreduce_1cta_fp16_kernel", ("src_local", "local_inbox0", "local_inbox1")),
        ("sym_tp2_ar_add_fp16_kernel", ("peer", "local_inbox0", "local_inbox1")),
        ("sym_tp2_moe_combine_ar_gr_write_1cta_fp16_kernel", ("src_peer", "local_inbox0", "local_inbox1")),
        ("sym_tp2_ar_gr_write_fp16_kernel", ("src_peer", "local_inbox0", "local_inbox1")),
    )
    for kname, peer_vars in reader_kernels_and_vars:
        body = kbodies.get(kname)
        if not body:
            continue
        if "sym_tp2_ld_vol_u4" not in body:
            findings.append(
                Finding(
                    "R2_KERNEL_PEER_READ_NOT_VOLATILE",
                    "musa_sym_tp2.hip",
                    f"{kname} must read peer inbox via sym_tp2_ld_vol_u4",
                )
            )
        for pv in peer_vars:
            if re.search(rf"\b{pv}\s*\[", body) or re.search(rf"\*\s*\(\s*{pv}\b", body):
                findings.append(
                    Finding(
                        "R2_KERNEL_DIRECT_PEER_DEREF",
                        "musa_sym_tp2.hip",
                        f"{kname} directly dereferences peer inbox '{pv}[...]' instead of sym_tp2_ld_vol_u4",
                    )
                )

    # Single-CTA RDNA2 strict memory-ordering sequence on both 1-CTA FP16 kernels
    for kname in ("sym_tp2_allreduce_1cta_fp16_kernel", "sym_tp2_moe_combine_ar_gr_write_1cta_fp16_kernel"):
        body = kbodies.get(kname)
        if not body:
            continue
        if not re.search(r"\(\s*seq\s*-\s*1u?\s*\)\s*&\s*1u?", body):
            findings.append(
                Finding("R2_1CTA_PINGPONG_SLOT", "musa_sym_tp2.hip", f"{kname} missing ping-pong slot `(seq - 1u) & 1u`")
            )
        ord_err = _check_ordered_markers(
            body,
            [
                ("pack_fp16_push", r"sym_tp2_pack_f4x2_to_h8\s*\("),
                ("pre_sync_fence_system", r"__threadfence_system\s*\(\s*\)"),
                ("pre_flag_syncthreads", r"__syncthreads\s*\(\s*\)"),
                ("store_flag_rel", r"sym_tp2_store_flag_rel\s*\("),
                ("wait_flag_backoff", r"sym_tp2_wait_flag_backoff\s*\("),
                ("post_wait_syncthreads", r"__syncthreads\s*\(\s*\)"),
                ("post_wait_fence_system", r"__threadfence_system\s*\(\s*\)"),
                ("volatile_peer_load", r"sym_tp2_ld_vol_u4\s*\("),
            ],
        )
        if ord_err:
            findings.append(
                Finding("R2_1CTA_RDNA2_MEMORDER", "musa_sym_tp2.hip", f"{kname}: {ord_err}")
            )

    # MoE combine kernels: explicit `eid >= 0` (or `eid < 0` skip) strictly BEFORE d4/d_buf load
    for kname in ("sym_tp2_moe_combine_ar_gr_write_1cta_fp16_kernel", "sym_tp2_moe_combine_push_fp16_kernel"):
        body = kbodies.get(kname)
        if not body:
            continue
        guard_m = re.search(r"if\s*\(\s*eid\s*>=\s*0\s*\)|if\s*\(\s*eid\s*<\s*0\s*\)\s*continue\s*;", body)
        load_m = re.search(r"\bd4\s*\[|\bd_buf\s*\[", body)
        if not guard_m or not load_m or guard_m.start() >= load_m.start():
            findings.append(
                Finding(
                    "R2_MOE_COMBINE_EID_GUARD",
                    "musa_sym_tp2.hip",
                    f"{kname} must check eid >= 0 / skip eid < 0 strictly before loading d4/d_buf",
                )
            )

    # 1-CTA AR #2 FP16 kernel: strict reg_direct bound (rows <= 4 && n_vec8 <= 256) + ltmp4 fallback for rows 5..8
    ar2_1cta_body = kbodies.get("sym_tp2_moe_combine_ar_gr_write_1cta_fp16_kernel")
    if ar2_1cta_body:
        has_reg_direct_guard = bool(
            re.search(r"const\s+bool\s+reg_direct\s*=\s*\(\s*rows\s*<=\s*4\s*&&\s*n_vec8\s*<=\s*256\s*\)\s*;", ar2_1cta_body)
        )
        has_ltmp_fallback = bool(re.search(r"ltmp4\s*\[[^\]]+\]\s*=\s*out0", ar2_1cta_body)) and bool(
            re.search(r"ltmp4\s*\[[^\]]+\]\s*=\s*out1", ar2_1cta_body)
        )
        if not has_reg_direct_guard or not has_ltmp_fallback:
            findings.append(
                Finding(
                    "R2_1CTA_AR2_REG_DIRECT_CONTRACT",
                    "musa_sym_tp2.hip",
                    f"sym_tp2_moe_combine_ar_gr_write_1cta_fp16_kernel must guard reg_direct=(rows<=4&&n_vec8<=256) ({has_reg_direct_guard}) and keep ltmp4 fallback ({has_ltmp_fallback})",
                )
            )

    # Multi-CTA combine push must keep FP32 local_tmp AND write FP16 peer_inbox
    push_comb = kbodies.get("sym_tp2_moe_combine_push_fp16_kernel")
    if push_comb:
        has_ltmp = bool(re.search(r"ltmp4\s*\[[^\]]+\]\s*=\s*out0", push_comb)) and bool(
            re.search(r"ltmp4\s*\[[^\]]+\]\s*=\s*out1", push_comb)
        )
        has_peer_fp16 = bool(re.search(r"dst_peer\s*\[[^\]]+\]\s*=\s*sym_tp2_pack_f4x2_to_h8\s*\(", push_comb))
        if not has_ltmp or not has_peer_fp16:
            findings.append(
                Finding(
                    "R2_MULTI_COMBINE_LOCAL_FP32_AND_PEER_FP16",
                    "musa_sym_tp2.hip",
                    f"sym_tp2_moe_combine_push_fp16_kernel must write FP32 ltmp4 ({has_ltmp}) and FP16 dst_peer ({has_peer_fp16})",
                )
            )

    # Optional tap_out unaligned-safe handling on both GR write FP16 kernels
    for kname in ("sym_tp2_moe_combine_ar_gr_write_1cta_fp16_kernel", "sym_tp2_ar_gr_write_fp16_kernel"):
        body = kbodies.get(kname)
        if body and ("if (tap_out)" not in body or "& 15u" not in body):
            findings.append(
                Finding(
                    "R2_GR_WRITE_TAP_OUT_ALIGN_SAFE",
                    "musa_sym_tp2.hip",
                    f"{kname} must handle optional tap_out with 16-byte alignment guard",
                )
            )

    # Host dispatch AR #1: sym_tp2_allreduce_f32_inplace
    ar1_body = extract_function_body(hip_dev, "sym_tp2_allreduce_f32_inplace")
    if not ar1_body:
        findings.append(Finding("R2_AR1_DISPATCH_MISSING", "musa_sym_tp2.hip", "sym_tp2_allreduce_f32_inplace missing"))
    else:
        if not re.search(
            r"if\s*\(\s*sym_tp2_rocm_ar_fp16_enabled\s*\(\s*\)\s*&&\s*\(\s*dim\s*&\s*7\s*\)\s*==\s*0\s*\)",
            ar1_body,
        ):
            findings.append(
                Finding(
                    "R2_AR1_FP16_GUARD",
                    "musa_sym_tp2.hip",
                    "sym_tp2_allreduce_f32_inplace must gate FP16 path on sym_tp2_rocm_ar_fp16_enabled() && (dim & 7) == 0",
                )
            )
        ord_err = _check_ordered_markers(
            ar1_body,
            [
                ("ar1_max_rows", r"sym_tp2_rocm_ar_fp16_1cta_max_rows\s*\(\s*\)"),
                ("ar1_rows_gate", r"if\s*\(\s*rows\s*<=\s*ar_1cta_max_rows"),
                ("ar1_1cta_fp16", r"sym_tp2_allreduce_1cta_fp16_kernel\s*<<<\s*1u?\s*,\s*256u?"),
                ("ar1_push_fp16", r"sym_tp2_ar_push_fp16_kernel\s*<<<"),
                ("ar1_signal_wait", r"sym_tp2_ar_signal_wait_kernel\s*<<<"),
                ("ar1_add_fp16", r"sym_tp2_ar_add_fp16_kernel\s*<<<"),
                ("ar1_fallback_1cta_f32", r"sym_tp2_allreduce_1cta_f32_kernel\s*<<<"),
                ("ar1_fallback_push_vec4", r"sym_tp2_ar_push_vec4_kernel\s*<<<"),
            ],
        )
        if ord_err:
            findings.append(Finding("R2_AR1_DISPATCH_ORDER_OR_FALLBACK", "musa_sym_tp2.hip", ord_err))

    # Host dispatch AR #2: sym_tp2_moe_combine_allreduce_gr_write
    ar2_body = extract_function_body(hip_dev, "sym_tp2_moe_combine_allreduce_gr_write")
    if not ar2_body:
        findings.append(
            Finding("R2_AR2_DISPATCH_MISSING", "musa_sym_tp2.hip", "sym_tp2_moe_combine_allreduce_gr_write missing")
        )
    else:
        if not re.search(
            r"if\s*\(\s*sym_tp2_rocm_ar_fp16_enabled\s*\(\s*\)\s*&&\s*aligned16\s*&&\s*\(\s*n_embd\s*&\s*7\s*\)\s*==\s*0\s*\)",
            ar2_body,
        ):
            findings.append(
                Finding(
                    "R2_AR2_FP16_GUARD",
                    "musa_sym_tp2.hip",
                    "sym_tp2_moe_combine_allreduce_gr_write must gate FP16 path on sym_tp2_rocm_ar_fp16_enabled() && aligned16 && (n_embd & 7) == 0",
                )
            )
        ord_err = _check_ordered_markers(
            ar2_body,
            [
                ("ar2_max_rows", r"sym_tp2_rocm_ar_fp16_1cta_max_rows\s*\(\s*\)"),
                ("ar2_rows_gate", r"if\s*\(\s*rows\s*<=\s*ar_1cta_max_rows\s*\)"),
                ("ar2_1cta_fp16", r"sym_tp2_moe_combine_ar_gr_write_1cta_fp16_kernel\s*<<<\s*1u?\s*,\s*256u?"),
                ("ar2_push_fp16", r"sym_tp2_moe_combine_push_fp16_kernel\s*<<<"),
                ("ar2_signal_wait", r"sym_tp2_ar_signal_wait_kernel\s*<<<"),
                ("ar2_gr_write_fp16", r"sym_tp2_ar_gr_write_fp16_kernel\s*<<<"),
                ("ar2_fallback_vec4", r"sym_tp2_moe_combine_push_vec4_kernel\s*<<<"),
                ("ar2_fallback_1cta_f32", r"sym_tp2_moe_combine_ar_gr_write_1cta_kernel\s*<<<"),
            ],
        )
        if ord_err:
            findings.append(Finding("R2_AR2_DISPATCH_ORDER_OR_FALLBACK", "musa_sym_tp2.hip", ord_err))

    # -----------------------------------------------------------------------
    # R4: Dual-layer Poka-Yoke guard for HERD_MUSA_IMMA_HC=0 (null lo_xq)
    # -----------------------------------------------------------------------
    # Layer 1: grouped.hip
    for mode_name in ("HIP_DEVICE", "HIP_CXX_HOST", "CUDA_CXX_HOST"):
        g_txt = pp["grouped.hip"][mode_name]
        # Verify physical necessity: kernels dereference lo_xq directly without inline lo_f32 branch
        for kname in ("q4_gr_up_q6k_nofence_kernel", "q4_gr_up_q8_nofence_kernel"):
            kb = extract_function_body(g_txt, kname)
            if not kb:
                findings.append(Finding("R4_GROUPED_KERNEL_MISSING", "grouped.hip", f"{kname} missing in {mode_name}"))
            elif re.search(r"if\s*\(\s*!\s*lo_xq\s*&&\s*lo_f32\s*\)", kb):
                findings.append(
                    Finding(
                        "R4_GROUPED_MUSA_INLINE_LEAK",
                        "grouped.hip",
                        f"MUSA-only inline lo_f32 branch leaked into {mode_name} {kname}",
                    )
                )
        up_fn = extract_function_body(g_txt, "q4_gr_up_nofence")
        if not up_fn:
            findings.append(
                Finding("R4_GROUPED_UP_NOFENCE_MISSING", "grouped.hip", f"q4_gr_up_nofence missing in {mode_name}")
            )
        else:
            guard_m = re.search(r"if\s*\(\s*!\s*lo_xq\s*\)\s*return\s+false\s*;", up_fn)
            launch_m = re.search(r"launch_q4_gr_up_", up_fn)
            if not guard_m or not launch_m or guard_m.start() >= launch_m.start():
                findings.append(
                    Finding(
                        "R4_GROUPED_NULL_LO_XQ_GUARD",
                        "grouped.hip",
                        f"{mode_name} q4_gr_up_nofence must reject `!lo_xq` before any kernel launch",
                    )
                )

    # MUSA_DEVICE zero-regression on grouped.hip: must keep inline lo_f32 path & NOT unconditionally reject !lo_xq
    g_musa = pp["grouped.hip"]["MUSA_DEVICE"]
    up_musa = extract_function_body(g_musa, "q4_gr_up_nofence")
    if not up_musa:
        findings.append(Finding("R4_GROUPED_MUSA_MISSING", "grouped.hip", "MUSA_DEVICE missing q4_gr_up_nofence"))
    else:
        if re.search(r"if\s*\(\s*!\s*lo_xq\s*\)\s*return\s+false\s*;", up_musa):
            findings.append(
                Finding(
                    "R4_GROUPED_MUSA_REGRESSION",
                    "grouped.hip",
                    "MUSA_DEVICE q4_gr_up_nofence must NOT reject !lo_xq when lo_f32 is provided",
                )
            )
        if not re.search(r"\(\s*!\s*lo_xq\s*&&\s*!\s*lo_f32\s*\)", up_musa):
            findings.append(
                Finding(
                    "R4_GROUPED_MUSA_BOTH_NULL_GUARD",
                    "grouped.hip",
                    "MUSA_DEVICE q4_gr_up_nofence must still reject (!lo_xq && !lo_f32)",
                )
            )

    # Layer 2: seams.cpp::q4_gr_finish
    gr_hip = extract_function_body(seams_hip, "q4_gr_finish")
    if not gr_hip:
        findings.append(Finding("R4_SEAMS_GR_FINISH_MISSING", "seams.cpp", "HIP_CXX_HOST missing q4_gr_finish"))
    else:
        if not re.search(r"if\s*\(\s*!\s*imma_repack_active\s*\(\s*\)\s*\)\s*\{\s*original_q4_gr_finish", gr_hip):
            findings.append(
                Finding(
                    "R4_SEAMS_HIP_DEFAULT_OFF_PASSTHROUGH",
                    "seams.cpp",
                    "HIP_CXX_HOST q4_gr_finish lost default-OFF passthrough to original_q4_gr_finish",
                )
            )
        if not re.search(r"\b(?:constexpr|const)\s+bool\s+up_direct_f32\s*=\s*false\s*;", gr_hip):
            findings.append(
                Finding(
                    "R4_SEAMS_HIP_UP_DIRECT_F32_MUST_BE_FALSE",
                    "seams.cpp",
                    "HIP_CXX_HOST q4_gr_finish must force `up_direct_f32 = false` so null lo_xq is never passed",
                )
            )
        # Ensure no dynamic up_direct_f32 assignment exists in HIP_CXX_HOST
        if re.search(r"bool\s+up_direct_f32\s*=\s*q_up\b", gr_hip):
            findings.append(
                Finding(
                    "R4_SEAMS_HIP_UP_DIRECT_F32_DYNAMIC",
                    "seams.cpp",
                    "HIP_CXX_HOST q4_gr_finish illegally enables dynamic up_direct_f32",
                )
            )

    gr_musa = extract_function_body(seams_musa, "q4_gr_finish")
    if not gr_musa:
        findings.append(Finding("R4_SEAMS_MUSA_GR_FINISH_MISSING", "seams.cpp", "MUSA_CXX_HOST missing q4_gr_finish"))
    else:
        if not re.search(r"const\s+bool\s+up_direct_f32\s*=\s*q_up\s*&&", gr_musa):
            findings.append(
                Finding(
                    "R4_SEAMS_MUSA_UP_DIRECT_F32_REGRESSION",
                    "seams.cpp",
                    "MUSA_CXX_HOST q4_gr_finish lost dynamic up_direct_f32 Wave 12 optimization",
                )
            )

    return findings


# ---------------------------------------------------------------------------
# Pure IEEE-754 binary32/binary16 mathematical oracle & 2-rank AR simulator
# ---------------------------------------------------------------------------
def f32(x: float) -> float:
    return struct.unpack("<f", struct.pack("<f", x))[0]


def fma_f32(a: float, b: float, c: float) -> float:
    """IEEE-754 GPU fmaf() semantics: invalid ops (0*Inf, Inf-Inf) yield quiet NaN rather than Python ValueError."""
    if hasattr(math, "fma"):
        try:
            return f32(math.fma(a, b, c))
        except ValueError:
            return float("nan")
    return f32(a * b + c)


def clamp_f16_c99(x: float) -> float:
    """Exact C99 fminf(fmaxf(x, -65504.0f), 65504.0f) semantics (NaN returns the other operand)."""
    # fmaxf(x, -65504.0f)
    t = -65504.0 if math.isnan(x) else max(x, -65504.0)
    # fminf(t, 65504.0f)
    res = 65504.0 if math.isnan(t) else min(t, 65504.0)
    # Preserve -0.0 sign when x == -0.0
    if x == 0.0:
        return math.copysign(0.0, x)
    return f32(res)


def f32_to_f16_bits(x: float) -> int:
    """IEEE-754 binary32 -> binary16 round-to-nearest-even (handles overflow -> +/-Inf)."""
    xf = f32(x)
    if math.isnan(xf):
        return 0x7E00
    try:
        return struct.unpack("<H", struct.pack("<e", xf))[0]
    except OverflowError:
        return 0xFC00 if math.copysign(1.0, xf) < 0.0 else 0x7C00


def f16_bits_to_f32(bits: int) -> float:
    return f32(struct.unpack("<e", struct.pack("<H", bits & 0xFFFF))[0])


def fp16_roundtrip(x: float, clamp_limit: Optional[float] = 65504.0) -> Tuple[int, float]:
    if clamp_limit is not None:
        xf = -clamp_limit if math.isnan(x) else max(-clamp_limit, min(clamp_limit, x))
        if x == 0.0:
            xf = math.copysign(0.0, x)
    else:
        xf = f32(x)
    bits = f32_to_f16_bits(xf)
    return bits, f16_bits_to_f32(bits)


def sigmoid_f32(x: float) -> float:
    return f32(1.0 / (1.0 + math.exp(-max(-80.0, min(80.0, x)))))


def pack_f4x2_to_u4(vals8: Sequence[float], clamp_limit: Optional[float] = 65504.0) -> Tuple[int, int, int, int]:
    """Bit-exact oracle for sym_tp2_pack_f4x2_to_h8: 8 floats -> uint4 (4 packed half2 u32 words)."""
    assert len(vals8) == 8
    words: List[int] = []
    for k in range(0, 8, 2):
        lo = fp16_roundtrip(vals8[k], clamp_limit=clamp_limit)[0]
        hi = fp16_roundtrip(vals8[k + 1], clamp_limit=clamp_limit)[0]
        words.append(lo | (hi << 16))
    return (words[0], words[1], words[2], words[3])


def unpack_u4_to_f4x2(u4: Tuple[int, int, int, int]) -> List[float]:
    """Bit-exact oracle for sym_tp2_unpack_h8_to_f4x2: uint4 -> 8 floats preserving lane order."""
    out: List[float] = []
    for w in u4:
        out.append(f16_bits_to_f32(w & 0xFFFF))
        out.append(f16_bits_to_f32((w >> 16) & 0xFFFF))
    return out


def simulate_sym_tp2_ar2_row(
    r_io_init: Sequence[Sequence[float]],   # [hc][n_embd]
    fo_partial: Tuple[Sequence[float], Sequence[float]],  # rank 0/1 [n_embd]
    sg: float,
    d_buf: Tuple[Sequence[Sequence[float]], Sequence[Sequence[float]]],  # rank 0/1 [n_used][n_embd]
    wts: Tuple[Sequence[float], Sequence[float]],         # rank 0/1 [n_used]
    ids: Tuple[Sequence[int], Sequence[int]],             # rank 0/1 [n_used]
    inject: Sequence[float],                              # [hc]
    *,
    use_fp16: bool,
    clamp_limit: Optional[float] = 65504.0,
    skip_neg_eid: bool = True,
) -> Tuple[List[List[float]], List[float], List[List[float]], List[float], List[float]]:
    """
    Bit-faithful 2-rank oracle for sym_tp2_moe_combine_allreduce_gr_write (both
    1-CTA rows==1 fused kernel and multi-CTA push + gr_write kernels):
      - Local rank keeps exact FP32 partial;
      - Peer rank sends clamped FP16 uint4 packs (when use_fp16) or FP32 over Coherent-Host;
      - Local rank sums local_fp32 + unpacked_peer and applies GR write + tap_out mean.
    Returns (r_out, tap_out, partials, peer_tx, gw).
    """
    hc = len(r_io_init)
    n_embd = len(r_io_init[0])
    assert (n_embd & 7) == 0
    n_used = len(ids[0])
    gate = sigmoid_f32(sg)

    partials: List[List[float]] = [[], []]
    for rank in (0, 1):
        out = [f32(fo_partial[rank][j] * gate) for j in range(n_embd)]
        for k in range(n_used):
            eid = ids[rank][k]
            if skip_neg_eid and eid < 0:
                continue
            w = f32(wts[rank][k])
            dk = d_buf[rank][k]
            for j in range(n_embd):
                out[j] = fma_f32(w, dk[j], out[j])
        partials[rank] = out

    # Evaluate from rank 0 perspective via 8-element uint4 lane-preserving pack/unpack
    local_p = partials[0]
    if use_fp16:
        peer_p: List[float] = []
        for off in range(0, n_embd, 8):
            packed = pack_f4x2_to_u4(partials[1][off : off + 8], clamp_limit=clamp_limit)
            peer_p.extend(unpack_u4_to_f4x2(packed))
    else:
        peer_p = [f32(v) for v in partials[1]]
    tot = [f32(local_p[j] + peer_p[j]) for j in range(n_embd)]

    inv_hc = f32(1.0 / float(hc))
    gw = [f32(2.0 / (1.0 + math.exp(-inject[h] * inv_hc))) for h in range(hc)]
    r_out = [[0.0] * n_embd for _ in range(hc)]
    tap_out = [0.0] * n_embd
    for j in range(n_embd):
        m = 0.0
        for h in range(hc):
            nv = f32(tot[j] * gw[h] + r_io_init[h][j])
            r_out[h][j] = nv
            m = f32(m + nv)
        tap_out[j] = f32(m * inv_hc)
    return r_out, tap_out, partials, peer_p, gw


# ---------------------------------------------------------------------------
# Reference dispatch decision models mirroring exact Wave R5-A contracts
# ---------------------------------------------------------------------------
def ar1_dispatch_route(
    *,
    ready: bool,
    rank: int,
    rows: int,
    dim: int,
    ar_fp16_on: bool,
    ar_1cta_mode: int = -1,
    max_elems: int = 512 * 2048,
) -> str:
    if not ready or rank not in (0, 1) or rows < 1 or dim <= 0 or (dim & 3) != 0:
        return "REJECT"
    force_1cta = ar_1cta_mode == 1
    if ar_fp16_on and (dim & 7) == 0:
        ar_1cta_max_rows = 8 if ar_1cta_mode == 1 else (1 if ar_1cta_mode == 0 else 3)
        if rows <= ar_1cta_max_rows and rows * dim <= max_elems:
            return "FP16_1CTA"
        return "FP16_MULTICTA"
    if (rows == 1 or (force_1cta and rows <= 8)) and rows * dim <= max_elems:
        return "FP32_1CTA"
    return "FP32_MULTICTA"


def ar2_dispatch_route(
    *,
    ready: bool,
    rank: int,
    rows: int,
    n_embd: int,
    n_used: int,
    hc: int,
    aligned16: bool,
    ar_fp16_on: bool,
    ar_1cta_mode: int = -1,
    max_rows: int = 32,
    max_dim: int = 2048,
) -> str:
    if (
        not ready
        or rank not in (0, 1)
        or rows < 1
        or rows > max_rows
        or n_embd <= 0
        or n_embd > max_dim
        or (n_embd & 3) != 0
        or n_used < 1
        or hc < 1
    ):
        return "REJECT"
    force_1cta = ar_1cta_mode == 1
    if ar_fp16_on and aligned16 and (n_embd & 7) == 0:
        ar_1cta_max_rows = 8 if ar_1cta_mode == 1 else (1 if ar_1cta_mode == 0 else 3)
        return "FP16_1CTA" if rows <= ar_1cta_max_rows else "FP16_MULTICTA"
    if (not force_1cta) and aligned16:
        return "FP32_VEC4_MULTICTA"
    if rows <= 8:
        return "FP32_1CTA"
    return "FP32_UNALIGNED_FALLBACK"


def q4_gr_up_nofence_guard_outcome(
    *,
    is_musa: bool,
    w_type: int,
    lo_xq_valid: bool,
    lo_f32_valid: bool,
    rows: int,
    hc: int,
    n_embd: int,
    hc_lr: int,
) -> bool:
    if (not is_musa) and (not lo_xq_valid):
        return False
    if (
        (not lo_xq_valid and not lo_f32_valid)
        or rows < 1
        or rows > 8
        or hc < 1
        or hc > 8
        or n_embd <= 0
        or (n_embd % 32) != 0
        or hc_lr <= 0
        or hc_lr > 512
    ):
        return False
    if w_type == 14:
        return (hc_lr % 256) == 0
    if w_type == 8:
        return (hc_lr % 32) == 0
    return False


# ---------------------------------------------------------------------------
# UnitTest Suite
# ---------------------------------------------------------------------------
class WaveR5AFp16ArAndHcGuardTest(unittest.TestCase):
    _sources: Dict[str, str]
    _tmpdir: tempfile.TemporaryDirectory
    _env_bin: Path
    _clamp_bin: Path

    @classmethod
    def setUpClass(cls) -> None:
        cls._sources = load_live_sources()
        cls._tmpdir = tempfile.TemporaryDirectory(prefix="wave_r5a_qa_")
        td = Path(cls._tmpdir.name)

        # Build live C++20 harness for R1 env parser + cross-env preflight CCT
        env_cpp = td / "env_harness.cpp"
        env_cpp.write_text(
            r"""
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include "musa_sym_tp2.hpp"

static bool rocm_imma_repack_env_mirror(const char* v) noexcept {
    if (!v || v[0] == '\0' || (v[0] == '0' && v[1] == '\0')) return false;
    if (v[0] == '1' && v[1] == '\0') return true;
    std::fprintf(stderr,
                 "[herd] grouped-moe: invalid HERD_ROCM_IMMA_REPACK='%s' (expected unset, empty, 0, or 1)\n",
                 v);
    std::abort();
}

int main(int argc, char** argv) {
    if (argc < 2) return 2;
    const char* mode = argv[1];
    if (std::strcmp(mode, "ar_fp16") == 0) {
        const char* val = (argc >= 3 && std::strcmp(argv[2], "__NULL__") != 0) ? argv[2] : nullptr;
        const bool ok = herd::grouped_moe::sym_tp2_parse_rocm_ar_fp16_env_value(val);
        std::printf("%s\n", ok ? "true" : "false");
        return 0;
    }
    if (std::strcmp(mode, "rocm_tp2") == 0) {
        const char* val = (argc >= 3 && std::strcmp(argv[2], "__NULL__") != 0) ? argv[2] : nullptr;
        const bool ok = herd::grouped_moe::sym_tp2_parse_rocm_env_value(val);
        std::printf("%s\n", ok ? "true" : "false");
        return 0;
    }
    if (std::strcmp(mode, "musa_tp2") == 0) {
        const char* val = (argc >= 3 && std::strcmp(argv[2], "__NULL__") != 0) ? argv[2] : nullptr;
        const bool ok = herd::grouped_moe::sym_tp2_parse_env_value(val);
        std::printf("%s\n", ok ? "true" : "false");
        return 0;
    }
    if (std::strcmp(mode, "preflight") == 0) {
        // Exact preflight sequence matching seams.cpp::preflight() under STRATA_USE_HIP
        const bool repack_on = rocm_imma_repack_env_mirror(std::getenv("HERD_ROCM_IMMA_REPACK"));
        const bool tp2_on = herd::grouped_moe::sym_tp2_parse_rocm_env_value(std::getenv("HERD_ROCM_SYM_TP2"));
        const bool ar_fp16_on = herd::grouped_moe::sym_tp2_parse_rocm_ar_fp16_env_value(
            std::getenv("HERD_ROCM_SYM_TP2_AR_FP16"));
        if (tp2_on && !repack_on) {
            std::fprintf(stderr,
                         "[herd-sym-tp2] FATAL: HERD_ROCM_SYM_TP2=1 requires HERD_ROCM_IMMA_REPACK=1\n");
            std::abort();
        }
        std::printf("repack=%d tp2=%d ar_fp16=%d\n", int(repack_on), int(tp2_on), int(ar_fp16_on));
        return 0;
    }
    return 3;
}
""",
            encoding="utf-8",
        )
        cls._env_bin = td / "env_harness"
        res = subprocess.run(
            ["g++", "-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror", f"-I{GM_SRC}", str(env_cpp), "-o", str(cls._env_bin)],
            capture_output=True,
            text=True,
        )
        if res.returncode != 0:
            raise RuntimeError(f"Failed to compile live env_harness:\n{res.stderr}")

        # Build live C++20 IEEE-754 clamp oracle verifying exact C99 fminf/fmaxf bit semantics
        clamp_cpp = td / "clamp_harness.cpp"
        clamp_cpp.write_text(
            r"""
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>

static float sym_tp2_clamp_f16(float x) {
    return std::fminf(std::fmaxf(x, -65504.0f), 65504.0f);
}

int main() {
    uint32_t in_bits = 0;
    while (std::scanf("%x", &in_bits) == 1) {
        float x = 0.0f;
        std::memcpy(&x, &in_bits, sizeof(x));
        const float y = sym_tp2_clamp_f16(x);
        uint32_t out_bits = 0;
        std::memcpy(&out_bits, &y, sizeof(out_bits));
        std::printf("%08x\n", out_bits);
    }
    return 0;
}
""",
            encoding="utf-8",
        )
        cls._clamp_bin = td / "clamp_harness"
        res2 = subprocess.run(
            ["g++", "-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror", str(clamp_cpp), "-o", str(cls._clamp_bin)],
            capture_output=True,
            text=True,
        )
        if res2.returncode != 0:
            raise RuntimeError(f"Failed to compile clamp_harness:\n{res2.stderr}")

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmpdir.cleanup()

    # =======================================================================
    # R1: Live g++ -std=c++20 env parser + cross-env preflight CCT
    # =======================================================================
    def test_r1_live_ar_fp16_env_parser_cct(self) -> None:
        """[Subset {R1}] 16-row single-variable CCT on live sym_tp2_parse_rocm_ar_fp16_env_value."""
        # (raw_arg, expected_outcome, expected_stdout_or_stderr_tokens)
        cases: Tuple[Tuple[str, str, Tuple[str, ...]], ...] = (
            ("__NULL__", "OK", ("false",)),
            ("", "OK", ("false",)),
            ("0", "OK", ("false",)),
            ("1", "OK", ("true",)),
            ("true", "ABRT", ("HERD_ROCM_SYM_TP2_AR_FP16", "FATAL", "'true'")),
            ("false", "ABRT", ("HERD_ROCM_SYM_TP2_AR_FP16", "FATAL", "'false'")),
            ("2", "ABRT", ("HERD_ROCM_SYM_TP2_AR_FP16", "FATAL", "'2'")),
            ("-1", "ABRT", ("HERD_ROCM_SYM_TP2_AR_FP16", "FATAL", "'-1'")),
            ("fp16", "ABRT", ("HERD_ROCM_SYM_TP2_AR_FP16", "FATAL", "'fp16'")),
            ("1 ", "ABRT", ("HERD_ROCM_SYM_TP2_AR_FP16", "FATAL", "'1 '")),
            (" 1", "ABRT", ("HERD_ROCM_SYM_TP2_AR_FP16", "FATAL", "' 1'")),
            ("00", "ABRT", ("HERD_ROCM_SYM_TP2_AR_FP16", "FATAL", "'00'")),
            ("01", "ABRT", ("HERD_ROCM_SYM_TP2_AR_FP16", "FATAL", "'01'")),
            ("10", "ABRT", ("HERD_ROCM_SYM_TP2_AR_FP16", "FATAL", "'10'")),
            ("on", "ABRT", ("HERD_ROCM_SYM_TP2_AR_FP16", "FATAL", "'on'")),
            ("yes", "ABRT", ("HERD_ROCM_SYM_TP2_AR_FP16", "FATAL", "'yes'")),
        )
        for raw, expect, tokens in cases:
            with self.subTest(raw=raw, expect=expect):
                proc = subprocess.run(
                    [str(self._env_bin), "ar_fp16", raw],
                    capture_output=True,
                    text=True,
                )
                if expect == "OK":
                    self.assertEqual(proc.returncode, 0, msg=f"stderr={proc.stderr}")
                    self.assertEqual(proc.stdout.strip(), tokens[0])
                    self.assertEqual(proc.stderr, "")
                else:
                    self.assertEqual(
                        proc.returncode,
                        -signal.SIGABRT,
                        msg=f"expected SIGABRT for {raw!r}, got rc={proc.returncode}, stderr={proc.stderr!r}",
                    )
                    for tok in tokens:
                        self.assertIn(tok, proc.stderr, msg=f"missing {tok!r} in stderr={proc.stderr!r}")

        # Verify zero-regression on sibling parsers in same header
        for mode, val, exp in (("rocm_tp2", "0", "false"), ("rocm_tp2", "1", "true"), ("musa_tp2", "1", "true")):
            proc = subprocess.run([str(self._env_bin), mode, val], capture_output=True, text=True)
            self.assertEqual(proc.returncode, 0)
            self.assertEqual(proc.stdout.strip(), exp)

    def test_r1_cross_env_preflight_interaction_cct(self) -> None:
        """[Subset {R1, R4}] 14-row cross-env preflight CCT (REPACK x TP2 x AR_FP16)."""
        # (repack, tp2, ar_fp16, expect_kind, expect_sig)
        rows: Tuple[Tuple[Optional[str], Optional[str], Optional[str], str, str], ...] = (
            (None, None, None, "OK", "repack=0 tp2=0 ar_fp16=0"),
            ("", "", "", "OK", "repack=0 tp2=0 ar_fp16=0"),
            ("0", "0", "0", "OK", "repack=0 tp2=0 ar_fp16=0"),
            ("1", "0", "0", "OK", "repack=1 tp2=0 ar_fp16=0"),
            ("1", "1", None, "OK", "repack=1 tp2=1 ar_fp16=0"),
            ("1", "1", "0", "OK", "repack=1 tp2=1 ar_fp16=0"),
            ("1", "1", "1", "OK", "repack=1 tp2=1 ar_fp16=1"),
            ("0", "0", "1", "OK", "repack=0 tp2=0 ar_fp16=1"),
            # Fail-closed even when TP2=0/unset so typos never silently lurk
            (None, None, "fp16", "ABRT", "HERD_ROCM_SYM_TP2_AR_FP16"),
            ("0", "0", "2", "ABRT", "HERD_ROCM_SYM_TP2_AR_FP16"),
            ("1", "1", "true", "ABRT", "HERD_ROCM_SYM_TP2_AR_FP16"),
            ("1", "1", "1 ", "ABRT", "HERD_ROCM_SYM_TP2_AR_FP16"),
            # Dependency conflict: TP2=1 without REPACK=1 must abort
            ("0", "1", "1", "ABRT", "requires HERD_ROCM_IMMA_REPACK=1"),
            # Invalid REPACK aborts before downstream checks
            ("bogus", "1", "2", "ABRT", "HERD_ROCM_IMMA_REPACK"),
        )
        base_env = {
            k: v
            for k, v in os.environ.items()
            if k not in ("HERD_ROCM_IMMA_REPACK", "HERD_ROCM_SYM_TP2", "HERD_ROCM_SYM_TP2_AR_FP16")
        }
        for repack, tp2, ar_fp16, kind, sig in rows:
            with self.subTest(repack=repack, tp2=tp2, ar_fp16=ar_fp16):
                env = dict(base_env)
                if repack is not None:
                    env["HERD_ROCM_IMMA_REPACK"] = repack
                if tp2 is not None:
                    env["HERD_ROCM_SYM_TP2"] = tp2
                if ar_fp16 is not None:
                    env["HERD_ROCM_SYM_TP2_AR_FP16"] = ar_fp16
                proc = subprocess.run(
                    [str(self._env_bin), "preflight"],
                    env=env,
                    capture_output=True,
                    text=True,
                )
                if kind == "OK":
                    self.assertEqual(proc.returncode, 0, msg=f"stderr={proc.stderr}")
                    self.assertEqual(proc.stdout.strip(), sig)
                else:
                    self.assertEqual(proc.returncode, -signal.SIGABRT, msg=f"rc={proc.returncode} stderr={proc.stderr}")
                    self.assertIn(sig, proc.stderr)

    # =======================================================================
    # R2: Dispatch CCT + Live hipcc gfx1030 compilation & symbol audit
    # =======================================================================
    def test_r2_dispatch_coordinate_cct(self) -> None:
        """[Subset {R1, R2}] Table-driven Algorithm G dispatch routing CCT for AR #1 and AR #2 (tri-state 1-CTA)."""
        # AR #1: (ready, rank, rows, dim, ar_fp16, ar_1cta_mode) -> route
        ar1_table: Tuple[Tuple[bool, int, int, int, bool, int, str], ...] = (
            (False, 0, 1, 2048, True, -1, "REJECT"),
            (True, 2, 1, 2048, True, -1, "REJECT"),
            (True, 0, 0, 2048, True, -1, "REJECT"),
            (True, 0, 1, 2046, True, -1, "REJECT"),        # dim % 4 != 0
            (True, 0, 1, 2048, True, -1, "FP16_1CTA"),     # B=1 decode fast path (4 KiB)
            (True, 1, 1, 8, True, -1, "FP16_1CTA"),        # min valid 8-elem boundary
            (True, 0, 2, 2048, True, -1, "FP16_1CTA"),     # default unset: rows==2 1-CTA FP16 reg-direct
            (True, 0, 3, 2048, True, -1, "FP16_1CTA"),     # default unset upper boundary rows<=3 1-CTA FP16 (Wave R9 w=3 MTP)
            (True, 0, 4, 2048, True, -1, "FP16_MULTICTA"), # default unset: B=2 rows==4 Multi-CTA 128-bit parallel PCIe
            (True, 0, 5, 2048, True, -1, "FP16_MULTICTA"), # default unset: rows>=5 Multi-CTA FP16
            (True, 0, 1, 2048, True, 0, "FP16_1CTA"),      # explicit OFF (0): rows==1 still 1-CTA
            (True, 0, 2, 2048, True, 0, "FP16_MULTICTA"),  # explicit OFF (0): rows>=2 Multi-CTA
            (True, 0, 8, 2048, True, 1, "FP16_1CTA"),      # explicit ON (1): rows<=8 1-CTA override
            (True, 0, 9, 2048, True, 1, "FP16_MULTICTA"),  # rows > 8 overrides 1CTA
            (True, 0, 1, 2044, True, -1, "FP32_1CTA"),     # dim % 8 == 4 -> safe FP32 fallback!
            (True, 0, 4, 2044, True, -1, "FP32_MULTICTA"), # dim % 8 == 4 multi-row FP32 fallback!
            (True, 0, 1, 2048, False, -1, "FP32_1CTA"),    # default-OFF exact FP32
            (True, 0, 4, 2048, False, -1, "FP32_MULTICTA"),# FP32 unaffected by HIP FP16 rows<=4 default
            (True, 0, 16, 2048, False, -1, "FP32_MULTICTA"),
        )
        for ready, rank, rows, dim, fp16, m1, expected in ar1_table:
            with self.subTest(ar="AR1", rows=rows, dim=dim, fp16=fp16, ar_1cta_mode=m1):
                got = ar1_dispatch_route(
                    ready=ready, rank=rank, rows=rows, dim=dim, ar_fp16_on=fp16, ar_1cta_mode=m1
                )
                self.assertEqual(got, expected)

        # AR #2: (rows, n_embd, aligned16, ar_fp16, ar_1cta_mode) -> route
        ar2_table: Tuple[Tuple[int, int, bool, bool, int, str], ...] = (
            (0, 2048, True, True, -1, "REJECT"),
            (33, 2048, True, True, -1, "REJECT"),
            (1, 2052, True, True, -1, "REJECT"),               # > kSymTp2ArMaxDim
            (1, 2048, True, True, -1, "FP16_1CTA"),            # rows==1 fused 1-CTA FP16
            (2, 2048, True, True, -1, "FP16_1CTA"),            # default unset: rows==2 1-CTA reg-direct
            (3, 2048, True, True, -1, "FP16_1CTA"),            # default unset upper boundary: rows==3 1-CTA reg-direct (Wave R9)
            (4, 2048, True, True, -1, "FP16_MULTICTA"),        # default unset: B=2 rows==4 multi-CTA FP16
            (5, 2048, True, True, -1, "FP16_MULTICTA"),        # default unset: rows>=5 multi-CTA FP16
            (1, 2048, True, True, 0, "FP16_1CTA"),             # explicit OFF (0): rows==1 still 1-CTA
            (2, 2048, True, True, 0, "FP16_MULTICTA"),         # explicit OFF (0): rows>=2 multi-CTA
            (4, 2048, True, True, 1, "FP16_1CTA"),             # explicit ON (1): rows<=4 reg-direct
            (8, 2048, True, True, 1, "FP16_1CTA"),             # explicit ON (1): rows 5..8 ltmp4 fallback
            (9, 2048, True, True, 1, "FP16_MULTICTA"),         # explicit ON (1): rows>8 multi-CTA
            (16, 2048, True, True, -1, "FP16_MULTICTA"),       # B=8 MTP verify 16-row FP16
            (1, 2044, True, True, -1, "FP32_VEC4_MULTICTA"),   # n_embd % 8 == 4 -> safe FP32 fallback
            (1, 2048, False, True, -1, "FP32_1CTA"),           # unaligned16 -> safe FP32 1CTA fallback
            (12, 2048, False, True, -1, "FP32_UNALIGNED_FALLBACK"),
            (1, 2048, True, False, -1, "FP32_VEC4_MULTICTA"),  # default-OFF exact FP32
        )
        for rows, n_embd, aligned16, fp16, m1, expected in ar2_table:
            with self.subTest(ar="AR2", rows=rows, n_embd=n_embd, aligned16=aligned16, fp16=fp16, ar_1cta_mode=m1):
                got = ar2_dispatch_route(
                    ready=True,
                    rank=0,
                    rows=rows,
                    n_embd=n_embd,
                    n_used=8,
                    hc=2,
                    aligned16=aligned16,
                    ar_fp16_on=fp16,
                    ar_1cta_mode=m1,
                )
                self.assertEqual(got, expected)

    def test_r2_live_hipcc_gfx1030_compile_and_symbols(self) -> None:
        """[Subset {R2}] Live hipcc --offload-arch=gfx1030 -c compile of musa_sym_tp2.hip + nm symbol audit."""
        hipcc = shutil.which("hipcc") or ("/opt/rocm/bin/hipcc" if os.path.exists("/opt/rocm/bin/hipcc") else None)
        if not hipcc:
            self.skipTest("hipcc not found on host")
        obj = Path(self._tmpdir.name) / "musa_sym_tp2_gfx1030.o"
        cmd = [
            hipcc,
            "--offload-arch=gfx1030",
            "-std=c++20",
            "-O2",
            "-DSTRATA_USE_HIP",
            "-D__HIP_PLATFORM_AMD__",
            f"-I{REPO_ROOT / 'third_party/upstream/engine/include/strata/hip_compat'}",
            f"-I{REPO_ROOT / 'third_party/upstream/engine/include'}",
            f"-I{GM_SRC}",
            "-c",
            "-x",
            "hip",
            str(SRC_SYM_TP2),
            "-o",
            str(obj),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True)
        self.assertEqual(res.returncode, 0, msg=f"hipcc failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}")
        self.assertTrue(obj.exists() and obj.stat().st_size > 0)

        nm = subprocess.run(["nm", "-C", str(obj)], capture_output=True, text=True, check=True)
        syms = nm.stdout
        for kname in R5A_FP16_KERNELS:
            self.assertIn(kname, syms, msg=f"compiled gfx1030 object missing kernel symbol {kname}")
            self.assertIn(
                f"__device_stub__{kname}",
                syms,
                msg=f"compiled gfx1030 object missing launch stub for {kname}",
            )
        self.assertIn("sym_tp2_parse_rocm_ar_fp16_env_value", syms)

        # Also compile device-only gfx1030 ISA and verify 128-bit coherent loads + zero scratch spill
        asm = Path(self._tmpdir.name) / "musa_sym_tp2_gfx1030.s"
        asm_cmd = [
            hipcc,
            "--offload-arch=gfx1030",
            "-std=c++20",
            "-O2",
            "-DSTRATA_USE_HIP",
            "-D__HIP_PLATFORM_AMD__",
            f"-I{REPO_ROOT / 'third_party/upstream/engine/include/strata/hip_compat'}",
            f"-I{REPO_ROOT / 'third_party/upstream/engine/include'}",
            f"-I{GM_SRC}",
            "--cuda-device-only",
            "-S",
            "-x",
            "hip",
            str(SRC_SYM_TP2),
            "-o",
            str(asm),
        ]
        asm_res = subprocess.run(asm_cmd, capture_output=True, text=True)
        self.assertEqual(asm_res.returncode, 0, msg=f"hipcc -S failed:\n{asm_res.stderr}")
        asm_txt = asm.read_text(encoding="utf-8", errors="replace")
        for kname in (
            "sym_tp2_allreduce_1cta_fp16_kernel",
            "sym_tp2_ar_add_fp16_kernel",
            "sym_tp2_moe_combine_ar_gr_write_1cta_fp16_kernel",
            "sym_tp2_ar_gr_write_fp16_kernel",
            "sym_tp2_allreduce_1cta_f32_kernel",
        ):
            m = re.search(rf"^([A-Za-z0-9_]*{re.escape(kname)}[A-Za-z0-9_]*):[^\n]*\n(.*?)\n\ts_endpgm", asm_txt, re.M | re.S)
            self.assertIsNotNone(m, msg=f"gfx1030 asm missing {kname}")
            sym, kbody = m.group(1), m.group(2)
            self.assertRegex(
                kbody,
                r"(?:global|flat)_load_dwordx4[^\n]*glc[^\n]*dlc",
                msg=f"{kname} must emit 128-bit coherent dwordx4 glc dlc load on gfx1030",
            )
            self.assertNotIn("scratch_", kbody, msg=f"{kname} spilled to scratch memory on gfx1030")
            meta_m = re.search(rf"\.name:\s+{re.escape(sym)}\b(.*?)(?=\n\s+-\s+\.args:|\n\s+amdhsa\.|\Z)", asm_txt, re.S)
            self.assertIsNotNone(meta_m, msg=f"gfx1030 metadata missing for {kname}")
            self.assertRegex(
                meta_m.group(1),
                r"\.private_segment_fixed_size:\s+0\b",
                msg=f"{kname} must have private_segment_fixed_size == 0",
            )

    # =======================================================================
    # R3: IEEE-754 FP16 clamp + 0.0f*NaN immunity mathematical oracle
    # =======================================================================
    def test_r3_ieee754_fp16_clamp_oracle_and_falsification(self) -> None:
        """[Subset {R2, R3}] Bit-exact IEEE-754 FP16 clamp oracle + live C++20 fminf/fmaxf parity + counterexamples."""
        # (value, regime, max_rel_err_or_exact_val)
        test_vectors: Tuple[Tuple[float, str, Optional[float]], ...] = (
            (-50.0, "normal", 1e-3),
            (-12.345, "normal", 1e-3),
            (-1.0, "normal", 1e-3),
            (-0.001, "normal", 1e-3),
            (-0.0, "signed_zero", 0.0),
            (+0.0, "signed_zero", 0.0),
            (+0.001, "normal", 1e-3),
            (+1.0, "normal", 1e-3),
            (+12.345, "normal", 1e-3),
            (+50.0, "normal", 1e-3),
            (1e-6, "subnormal", None),
            (-1e-6, "subnormal", None),
            (6.103515625e-5, "min_normal", 0.0),
            (65504.0, "boundary_hi", 65504.0),
            (-65504.0, "boundary_lo", -65504.0),
            (65520.0, "overflow_hi", 65504.0),   # exact IEEE-754 RNE threshold to +Inf!
            (-65520.0, "overflow_lo", -65504.0),
            (65536.0, "overflow_hi", 65504.0),   # classic off-by-one wrong clamp bound!
            (70000.0, "overflow_hi", 65504.0),
            (-70000.0, "overflow_lo", -65504.0),
            (1e5, "overflow_hi", 65504.0),
            (-1e5, "overflow_lo", -65504.0),
            (1e38, "overflow_hi", 65504.0),
            (-1e38, "overflow_lo", -65504.0),
            (float("inf"), "overflow_hi", 65504.0),
            (float("-inf"), "overflow_lo", -65504.0),
        )

        # Cross-check Python C99 clamp model bit-for-bit against live g++ fminf/fmaxf binary
        hex_in = "\n".join(f"{struct.unpack('<I', struct.pack('<f', v))[0]:08x}" for v, _, _ in test_vectors) + "\n"
        c_res = subprocess.run([str(self._clamp_bin)], input=hex_in, capture_output=True, text=True, check=True)
        c_bits = [int(line.strip(), 16) for line in c_res.stdout.splitlines() if line.strip()]
        self.assertEqual(len(c_bits), len(test_vectors))

        for idx, (val, regime, bound) in enumerate(test_vectors):
            with self.subTest(val=val, regime=regime):
                py_clamped = clamp_f16_c99(val)
                py_bits = struct.unpack("<I", struct.pack("<f", py_clamped))[0]
                self.assertEqual(py_bits, c_bits[idx], msg=f"Python/C++20 clamp bit mismatch for {val}")

                h_bits, unpacked = fp16_roundtrip(val, clamp_limit=65504.0)
                self.assertTrue(math.isfinite(unpacked), msg=f"clamped FP16 produced non-finite for {val}: {unpacked}")
                self.assertFalse(math.isnan(unpacked))

                if regime == "normal":
                    rel = abs(unpacked - f32(val)) / abs(f32(val))
                    self.assertLess(rel, bound, msg=f"rel err {rel} >= {bound} for {val}")
                elif regime == "signed_zero":
                    self.assertEqual(unpacked, 0.0)
                    self.assertEqual(math.copysign(1.0, unpacked), math.copysign(1.0, val))
                elif regime == "min_normal":
                    self.assertEqual(unpacked, f32(val))
                elif regime in ("boundary_hi", "overflow_hi"):
                    self.assertEqual(unpacked, 65504.0)
                    self.assertEqual(h_bits, 0x7BFF)
                elif regime in ("boundary_lo", "overflow_lo"):
                    self.assertEqual(unpacked, -65504.0)
                    self.assertEqual(h_bits, 0xFBFF)
                elif regime == "subnormal":
                    self.assertLessEqual(abs(unpacked - f32(val)), 6.0e-8)

        # Adversarial falsification witnesses:
        # 1) Without clamp, +65520.0f and +70000.0f become +Inf (0x7c00), and +Inf + (-Inf) -> NaN!
        for bad_val in (65520.0, 65536.0, 70000.0, 1e5):
            bits_unclamped, unp_unclamped = fp16_roundtrip(bad_val, clamp_limit=None)
            self.assertEqual(bits_unclamped, 0x7C00)
            self.assertTrue(math.isinf(unp_unclamped))
            _, neg_unp = fp16_roundtrip(-bad_val, clamp_limit=None)
            self.assertTrue(math.isnan(unp_unclamped + neg_unp), msg="unclamped opposite overflows must yield NaN")

        # 2) Wrong off-by-one clamp limit 65536.0f STILL overflows to +Inf!
        bits_wrong_bound, unp_wrong_bound = fp16_roundtrip(70000.0, clamp_limit=65536.0)
        self.assertEqual(bits_wrong_bound, 0x7C00)
        self.assertTrue(math.isinf(unp_wrong_bound))

    def test_r3_two_rank_ar2_zero_nan_and_accuracy_oracle(self) -> None:
        """[Subset {R2, R3}] 2-rank AR #2 oracle across expert splits x NaN/Inf poison x overflow x hc."""
        n_embd = 16  # 2 uint4 packs (n_vec8 = 2)
        n_used = 8
        splits: Dict[str, Tuple[List[int], List[int]]] = {
            "all_even": ([0, 2, 4, 6, 8, 10, 12, 14], [-1] * 8),
            "all_odd": ([-1] * 8, [1, 3, 5, 7, 9, 11, 13, 15]),
            "mixed_4_4": ([0, -1, 4, -1, 8, -1, 12, -1], [-1, 3, -1, 7, -1, 11, -1, 15]),
            "zero_local_hit": ([-1] * 8, [1, 3, 5, 7, 9, 11, 13, 15]),
        }
        poisons: Tuple[Tuple[str, float], ...] = (
            ("NaN", float("nan")),
            ("+Inf", float("inf")),
            ("-Inf", float("-inf")),
        )
        # Compact CCT matrix covering all splits, poisons, regimes, and hc values
        matrix: Tuple[Tuple[str, str, str, int], ...] = (
            ("all_even", "NaN", "normal", 2),
            ("all_odd", "NaN", "normal", 2),
            ("mixed_4_4", "NaN", "normal", 1),
            ("mixed_4_4", "+Inf", "normal", 2),
            ("mixed_4_4", "-Inf", "normal", 4),
            ("zero_local_hit", "NaN", "normal", 2),
            ("mixed_4_4", "NaN", "overflow_70k", 2),
            ("all_odd", "+Inf", "overflow_70k", 4),
        )
        for split_name, poison_name, regime, hc in matrix:
            with self.subTest(split=split_name, poison=poison_name, regime=regime, hc=hc):
                ids0, ids1 = splits[split_name]
                poison_val = dict(poisons)[poison_name]
                scale = 70000.0 if regime == "overflow_70k" else 1.5
                r_init = [[f32(0.25 * (h + 1) + 0.1 * (j - 8)) for j in range(n_embd)] for h in range(hc)]
                fo0 = [f32(scale * (0.2 + 0.05 * ((j % 5) - 2))) for j in range(n_embd)]
                fo1 = [f32(scale * (-0.15 + 0.04 * ((j % 7) - 3))) for j in range(n_embd)]
                wts0 = [f32(0.125 if eid >= 0 else 0.0) for eid in ids0]
                wts1 = [f32(0.125 if eid >= 0 else 0.0) for eid in ids1]
                d0 = [
                    [poison_val] * n_embd if eid < 0 else [f32(scale * (0.3 + 0.02 * (k + j))) for j in range(n_embd)]
                    for k, eid in enumerate(ids0)
                ]
                d1 = [
                    [poison_val] * n_embd if eid < 0 else [f32(scale * (-0.25 + 0.03 * (k - j))) for j in range(n_embd)]
                    for k, eid in enumerate(ids1)
                ]
                inject = [f32(0.5 * (h + 1)) for h in range(hc)]

                # Reference exact FP32 with eid guard
                r_ref, tap_ref, partials_ref, _, gw = simulate_sym_tp2_ar2_row(
                    r_init, (fo0, fo1), 0.35, (d0, d1), (wts0, wts1), (ids0, ids1), inject,
                    use_fp16=False, skip_neg_eid=True,
                )
                # Clamped FP16 with eid guard (Wave R5-A contract)
                r_fp16, tap_fp16, _, peer_tx, _ = simulate_sym_tp2_ar2_row(
                    r_init, (fo0, fo1), 0.35, (d0, d1), (wts0, wts1), (ids0, ids1), inject,
                    use_fp16=True, clamp_limit=65504.0, skip_neg_eid=True,
                )

                peer_ref = partials_ref[1]
                # 1) Transport-layer exact binary16 RNE relative error (< 5e-4 < 1e-3)
                for j in range(n_embd):
                    self.assertTrue(math.isfinite(peer_tx[j]), msg=f"non-finite peer_tx[{j}]")
                    if regime == "normal":
                        rel = abs(peer_tx[j] - peer_ref[j]) / max(abs(peer_ref[j]), 1e-6)
                        self.assertLess(
                            rel,
                            1e-3,
                            msg=f"FP16 transport rel err {rel} >= 1e-3 at j={j}: tx={peer_tx[j]} ref={peer_ref[j]}",
                        )

                # 2) Downstream forward-error bound: immune to catastrophic cancellation in r_init + g*tot
                #    yet catches any NaN/Inf leak OR silent clamp-swallowed -65504.0 corruption!
                mean_gw = sum(gw) / float(hc)
                for h in range(hc):
                    for j in range(n_embd):
                        self.assertTrue(math.isfinite(r_fp16[h][j]), msg=f"non-finite r_io[{h}][{j}]")
                        if regime == "normal":
                            tol = gw[h] * (5e-4 * abs(peer_ref[j]) + 1e-6) + 1e-5
                            self.assertLessEqual(
                                abs(r_fp16[h][j] - r_ref[h][j]),
                                tol,
                                msg=f"r_io drift at [{h}][{j}]: fp16={r_fp16[h][j]} ref={r_ref[h][j]} tol={tol}",
                            )
                for j in range(n_embd):
                    self.assertTrue(math.isfinite(tap_fp16[j]))
                    if regime == "normal":
                        tol = mean_gw * (5e-4 * abs(peer_ref[j]) + 1e-6) + 1e-5
                        self.assertLessEqual(
                            abs(tap_fp16[j] - tap_ref[j]),
                            tol,
                            msg=f"tap_out drift at [{j}]: fp16={tap_fp16[j]} ref={tap_ref[j]} tol={tol}",
                        )

                # Counterexample falsification: removing `eid >= 0` guard causes 0.0f * NaN/Inf -> NaN
                # even when FP16 clamp IS active (proving clamp cannot mask missing eid guard!)
                if split_name in ("mixed_4_4", "zero_local_hit"):
                    r_bad, tap_bad, _, _, _ = simulate_sym_tp2_ar2_row(
                        r_init, (fo0, fo1), 0.35, (d0, d1), (wts0, wts1), (ids0, ids1), inject,
                        use_fp16=True, clamp_limit=65504.0, skip_neg_eid=False,
                    )
                    self.assertTrue(
                        any(math.isnan(v) for row in r_bad for v in row) and any(math.isnan(v) for v in tap_bad),
                        msg=f"counterexample failed: expected 0.0f * {poison_name} to poison outputs without eid guard",
                    )

    def test_r3_two_rank_ar1_u4_lane_order_and_pingpong_oracle(self) -> None:
        """[Subset {R2, R3}] 2-rank AR #1 8-lane uint4 pack/unpack lane order & ping-pong slot invariance across rows."""
        for rows, regime in ((1, "normal"), (2, "normal"), (4, "overflow_70k")):
            with self.subTest(rows=rows, regime=regime):
                dim = 16  # 2 uint4 packs/row
                scale = 70000.0 if regime == "overflow_70k" else 7.5
                buf0 = [f32(scale * (0.13 * ((i % 9) - 4) + 0.01 * i)) for i in range(rows * dim)]
                buf1 = [f32(scale * (-0.11 * ((i % 7) - 3) + 0.02 * i)) for i in range(rows * dim)]

                # Simulate 2 consecutive rounds verifying ping-pong slot alternation (0 -> 1)
                for seq in (1, 2):
                    slot = (seq - 1) & 1
                    self.assertEqual(slot, (seq - 1) % 2)
                    peer0_u4 = [pack_f4x2_to_u4(buf1[off : off + 8], clamp_limit=65504.0) for off in range(0, rows * dim, 8)]
                    peer1_u4 = [pack_f4x2_to_u4(buf0[off : off + 8], clamp_limit=65504.0) for off in range(0, rows * dim, 8)]
                    unp0 = [v for u in peer0_u4 for v in unpack_u4_to_f4x2(u)]
                    unp1 = [v for u in peer1_u4 for v in unpack_u4_to_f4x2(u)]
                    out0 = [f32(buf0[i] + unp0[i]) for i in range(rows * dim)]
                    out1 = [f32(buf1[i] + unp1[i]) for i in range(rows * dim)]

                    for i in range(rows * dim):
                        self.assertTrue(math.isfinite(out0[i]) and math.isfinite(out1[i]))
                        if regime == "normal":
                            ref = f32(buf0[i] + buf1[i])
                            self.assertLessEqual(abs(out0[i] - ref), 5e-4 * abs(buf1[i]) + 1e-5)
                            self.assertLessEqual(abs(out1[i] - ref), 5e-4 * abs(buf0[i]) + 1e-5)

    # =======================================================================
    # R4: Dual-layer Poka-Yoke guard coordinate CCT
    # =======================================================================
    def test_r4_hc_zero_null_lo_xq_poka_yoke_cct(self) -> None:
        """[Subset {R4}] Algorithm G collision table for q4_gr_up_nofence: HIP fails closed on !lo_xq while MUSA retains lo_f32."""
        # (is_musa, w_type, lo_xq_valid, lo_f32_valid, rows, hc, n_embd, hc_lr, expected_ok)
        cases: Tuple[Tuple[bool, int, bool, bool, int, int, int, int, bool], ...] = (
            # Critical Algorithm G collision pair: identical args, different backend!
            (False, 8, False, True, 1, 2, 2048, 256, False),   # HIP + null lo_xq + valid lo_f32 -> FAIL CLOSED!
            (True, 8, False, True, 1, 2, 2048, 256, True),     # MUSA + null lo_xq + valid lo_f32 -> inline Q8_1 OK
            (False, 14, False, True, 4, 2, 2048, 256, False),  # HIP Q6_K + null lo_xq -> FAIL CLOSED!
            (True, 14, False, True, 4, 2, 2048, 256, True),    # MUSA Q6_K + null lo_xq -> OK
            # Both null rejected everywhere
            (False, 8, False, False, 1, 2, 2048, 256, False),
            (True, 8, False, False, 1, 2, 2048, 256, False),
            # Valid lo_xq accepted on both HIP and MUSA when geometry matches
            (False, 8, True, False, 1, 2, 2048, 256, True),
            (False, 14, True, False, 8, 2, 2048, 256, True),
            # Alignment & range boundaries
            (False, 14, True, False, 1, 2, 2048, 128, False),  # Q6_K needs hc_lr % 256 == 0
            (False, 8, True, False, 1, 2, 2048, 32, True),     # Q8_0 needs hc_lr % 32 == 0
            (False, 8, True, False, 9, 2, 2048, 256, False),   # rows > 8
            (False, 8, True, False, 1, 2, 2048, 544, False),   # hc_lr > 512
            (False, 12, True, False, 1, 2, 2048, 256, False),  # unsupported w_type
        )
        for is_musa, w_type, lo_xq, lo_f32, rows, hc, n_embd, hc_lr, expected in cases:
            with self.subTest(is_musa=is_musa, w_type=w_type, lo_xq=lo_xq, lo_f32=lo_f32, rows=rows, hc_lr=hc_lr):
                self.assertEqual(
                    q4_gr_up_nofence_guard_outcome(
                        is_musa=is_musa,
                        w_type=w_type,
                        lo_xq_valid=lo_xq,
                        lo_f32_valid=lo_f32,
                        rows=rows,
                        hc=hc,
                        n_embd=n_embd,
                        hc_lr=hc_lr,
                    ),
                    expected,
                )

    # =======================================================================
    # R1+R2+R4: Canonical live source audit (0 false positives)
    # =======================================================================
    def test_golden_live_sources_zero_findings(self) -> None:
        """[Subset {R1, R2, R4}] Canonical live sources must pass all 5-mode and semantic invariants with 0 findings."""
        findings = audit_all(self._sources)
        self.assertEqual(
            findings,
            [],
            msg="Unexpected findings on live sources:\n" + "\n".join(f"  - [{f.rule_id}] {f.file}: {f.detail}" for f in findings),
        )

    # =======================================================================
    # R5: 20-Mutant Adversarial Kill Matrix (>= 14 required)
    # =======================================================================
    def test_r5_adversarial_20_mutant_kill_matrix(self) -> None:
        """[Subset {R1, R2, R4, R5}] 20 single-fault adversarial mutants: 0 false positives on golden, 20/20 killed by exact rule ID."""
        # First confirm golden baseline has 0 findings
        self.assertEqual(audit_all(self._sources), [])

        def mutate_in_fn(src: str, fn_name: str, old: str, new: str) -> str:
            body = extract_function_body(src, fn_name)
            if not body or old not in body:
                raise AssertionError(f"mutant anchor {old!r} not found in {fn_name}")
            mutated_body = body.replace(old, new, 1)
            return src.replace(body, mutated_body, 1)

        # (mutant_id, target_file, mutator, expected_rule_prefix)
        mutants: Tuple[Tuple[str, str, Callable[[str], str], str], ...] = (
            (
                "M01_WRONG_FP16_CLAMP_HI_65536",
                "musa_sym_tp2.hip",
                lambda s: mutate_in_fn(s, "sym_tp2_clamp_f16", "65504.0f)", "65536.0f)"),
                "R2_FP16_CLAMP_BOUNDS",
            ),
            (
                "M02_DROP_FP16_CLAMP_LO",
                "musa_sym_tp2.hip",
                lambda s: mutate_in_fn(s, "sym_tp2_clamp_f16", "fmaxf(x, -65504.0f)", "x"),
                "R2_FP16_CLAMP_BOUNDS",
            ),
            (
                "M03_DROP_CLAMP_CALL_IN_PACK",
                "musa_sym_tp2.hip",
                lambda s: mutate_in_fn(
                    s,
                    "sym_tp2_pack_h2",
                    "__floats2half2_rn(sym_tp2_clamp_f16(a), sym_tp2_clamp_f16(b))",
                    "__floats2half2_rn(a, b)",
                ),
                "R2_FP16_PACK_UNCLAMPED",
            ),
            (
                "M04_NON_VOLATILE_LD_VOL_U4",
                "musa_sym_tp2.hip",
                lambda s: mutate_in_fn(
                    s,
                    "sym_tp2_ld_vol_u4",
                    "const sym_tp2_u32x4 v = *reinterpret_cast<const volatile sym_tp2_u32x4_global*>(ptr);\n    return make_uint4(v[0], v[1], v[2], v[3]);",
                    "return *ptr;",
                ),
                "R2_VOL_LD_U4_NON_VOLATILE",
            ),
            (
                "M05_DIRECT_PEER_DEREF_1CTA_AR1",
                "musa_sym_tp2.hip",
                lambda s: mutate_in_fn(
                    s,
                    "sym_tp2_allreduce_1cta_fp16_kernel",
                    "sym_tp2_ld_vol_u4(src_local + tid)",
                    "src_local[tid]",
                ),
                "R2_KERNEL_DIRECT_PEER_DEREF",
            ),
            (
                "M06_DIRECT_PEER_DEREF_AR_ADD",
                "musa_sym_tp2.hip",
                lambda s: mutate_in_fn(
                    s,
                    "sym_tp2_ar_add_fp16_kernel",
                    "sym_tp2_ld_vol_u4(peer + i)",
                    "peer[i]",
                ),
                "R2_KERNEL_PEER_READ_NOT_VOLATILE",
            ),
            (
                "M07_DIRECT_PEER_DEREF_GR_WRITE",
                "musa_sym_tp2.hip",
                lambda s: mutate_in_fn(
                    s,
                    "sym_tp2_ar_gr_write_fp16_kernel",
                    "sym_tp2_ld_vol_u4(src_peer + size_t(row) * size_t(n_vec8) + size_t(j8))",
                    "src_peer[size_t(row) * size_t(n_vec8) + size_t(j8)]",
                ),
                "R2_KERNEL_PEER_READ_NOT_VOLATILE",
            ),
            (
                "M08_DROP_EID_GUARD_1CTA_AR2",
                "musa_sym_tp2.hip",
                lambda s: mutate_in_fn(s, "sym_tp2_moe_combine_ar_gr_write_1cta_fp16_kernel", "if (eid >= 0)", "if (true)"),
                "R2_MOE_COMBINE_EID_GUARD",
            ),
            (
                "M09_DROP_EID_GUARD_PUSH_AR2",
                "musa_sym_tp2.hip",
                lambda s: mutate_in_fn(s, "sym_tp2_moe_combine_push_fp16_kernel", "if (eid >= 0)", "if (true)"),
                "R2_MOE_COMBINE_EID_GUARD",
            ),
            (
                "M10_DROP_POST_WAIT_FENCE_1CTA_AR1",
                "musa_sym_tp2.hip",
                lambda s: mutate_in_fn(
                    s,
                    "sym_tp2_allreduce_1cta_fp16_kernel",
                    "    __syncthreads();\n    __threadfence_system();\n\n    if (n_vec8 <= 256) {\n        if (tid < n_vec8) {\n            float4 b0, b1;",
                    "    __syncthreads();\n\n    if (n_vec8 <= 256) {\n        if (tid < n_vec8) {\n            float4 b0, b1;",
                ),
                "R2_1CTA_RDNA2_MEMORDER",
            ),
            (
                "M11_DROP_WAIT_BACKOFF_1CTA_AR2",
                "musa_sym_tp2.hip",
                lambda s: mutate_in_fn(
                    s,
                    "sym_tp2_moe_combine_ar_gr_write_1cta_fp16_kernel",
                    "sym_tp2_wait_flag_backoff(lf, seq);",
                    "// deleted wait",
                ),
                "R2_1CTA_RDNA2_MEMORDER",
            ),
            (
                "M12_DROP_PREFLIGHT_AR_FP16_CHECK",
                "seams.cpp",
                lambda s: mutate_in_fn(
                    s,
                    "preflight",
                    '(void)gm::sym_tp2_parse_rocm_ar_fp16_env_value(std::getenv("HERD_ROCM_SYM_TP2_AR_FP16"));',
                    "// deleted ar_fp16 check",
                ),
                "R1_PREFLIGHT_AR_FP16_MISSING",
            ),
            (
                "M13_DROP_DIM_ALIGN8_AR1",
                "musa_sym_tp2.hip",
                lambda s: mutate_in_fn(
                    s,
                    "sym_tp2_allreduce_f32_inplace",
                    "if (sym_tp2_rocm_ar_fp16_enabled() && (dim & 7) == 0)",
                    "if (sym_tp2_rocm_ar_fp16_enabled())",
                ),
                "R2_AR1_FP16_GUARD",
            ),
            (
                "M14_DROP_NEMBD_ALIGN8_AR2",
                "musa_sym_tp2.hip",
                lambda s: mutate_in_fn(
                    s,
                    "sym_tp2_moe_combine_allreduce_gr_write",
                    "if (sym_tp2_rocm_ar_fp16_enabled() && aligned16 && (n_embd & 7) == 0)",
                    "if (sym_tp2_rocm_ar_fp16_enabled() && aligned16)",
                ),
                "R2_AR2_FP16_GUARD",
            ),
            (
                "M15_DROP_GROUPED_NULL_LO_XQ_GUARD",
                "grouped.hip",
                lambda s: mutate_in_fn(
                    s,
                    "q4_gr_up_nofence",
                    "if (!lo_xq) return false;",
                    "// removed null lo_xq guard",
                ),
                "R4_GROUPED_NULL_LO_XQ_GUARD",
            ),
            (
                "M16_ENABLE_HIP_UP_DIRECT_F32",
                "seams.cpp",
                lambda s: mutate_in_fn(
                    s,
                    "q4_gr_finish",
                    "constexpr bool up_direct_f32 = false;",
                    "const bool up_direct_f32 = q_up && w.up.p;",
                ),
                "R4_SEAMS_HIP_UP_DIRECT_F32_MUST_BE_FALSE",
            ),
            (
                "M17_LEAK_HIP_FP16_HEADER_TO_MUSA",
                "musa_sym_tp2.hip",
                lambda s: s.replace('#include "imma_u4_experts.hpp"\n', '#include "imma_u4_experts.hpp"\n#include <hip/hip_fp16.h>\n', 1),
                "R2_MUSA_FP16_HEADER_LEAK",
            ),
            (
                "M18_DROP_LOCAL_FP32_TMP_MULTI_PUSH",
                "musa_sym_tp2.hip",
                lambda s: mutate_in_fn(
                    s,
                    "sym_tp2_moe_combine_push_fp16_kernel",
                    "ltmp4[row_off4 + j4_0] = out0;",
                    "// dropped fp32 local_tmp write",
                ),
                "R2_MULTI_COMBINE_LOCAL_FP32_AND_PEER_FP16",
            ),
            (
                "M19_DROP_AR1_SIGNAL_WAIT_MULTI",
                "musa_sym_tp2.hip",
                lambda s: mutate_in_fn(
                    s,
                    "sym_tp2_allreduce_f32_inplace",
                    "sym_tp2_ar_signal_wait_kernel<<<1u, 32u, 0, st>>>(\n                rt.ar_flag[peer][0], rt.ar_flag[peer][1],\n                rt.ar_flag[rank][0], rt.ar_flag[rank][1],\n                rt.ar_seq[rank]);",
                    "// dropped fp16 multi-cta signal_wait",
                ),
                "R2_AR1_DISPATCH_ORDER_OR_FALLBACK",
            ),
            (
                "M20_DROP_AR2_ALIGNED16_GUARD",
                "musa_sym_tp2.hip",
                lambda s: mutate_in_fn(
                    s,
                    "sym_tp2_moe_combine_allreduce_gr_write",
                    "if (sym_tp2_rocm_ar_fp16_enabled() && aligned16 && (n_embd & 7) == 0)",
                    "if (sym_tp2_rocm_ar_fp16_enabled() && (n_embd & 7) == 0)",
                ),
                "R2_AR2_FP16_GUARD",
            ),
            (
                "M21_DROP_VOLATILE_QUALIFIER_IN_LD_VOL_U4",
                "musa_sym_tp2.hip",
                lambda s: mutate_in_fn(
                    s,
                    "sym_tp2_ld_vol_u4",
                    "const volatile sym_tp2_u32x4*",
                    "const sym_tp2_u32x4*",
                ),
                "R2_VOL_LD_U4_NON_VOLATILE",
            ),
            (
                "M22_BREAK_TRISTATE_DEFAULT_1CTA_ROWS",
                "musa_sym_tp2.hip",
                lambda s: mutate_in_fn(
                    s,
                    "sym_tp2_rocm_ar_fp16_1cta_max_rows",
                    "(ar_mode == 1) ? 8 : (ar_mode == 0 ? 1 : 3)",
                    "(ar_mode == 1) ? 8 : 1",
                ),
                "R2_AR_1CTA_MAX_ROWS_CONTRACT",
            ),
            (
                "M23_OVERFLOW_AR2_1CTA_REG_DIRECT_ARRAY",
                "musa_sym_tp2.hip",
                lambda s: mutate_in_fn(
                    s,
                    "sym_tp2_moe_combine_ar_gr_write_1cta_fp16_kernel",
                    "const bool reg_direct = (rows <= 4 && n_vec8 <= 256);",
                    "const bool reg_direct = (rows <= 8 && n_vec8 <= 256);",
                ),
                "R2_1CTA_AR2_REG_DIRECT_CONTRACT",
            ),
        )

        self.assertGreaterEqual(len(mutants), 14)
        killed = 0
        for mid, target_file, mutator, expected_prefix in mutants:
            with self.subTest(mutant=mid, expected_prefix=expected_prefix):
                mutated_sources = dict(self._sources)
                mutated_text = mutator(self._sources[target_file])
                self.assertNotEqual(mutated_text, self._sources[target_file], msg=f"{mid} was a no-op mutation!")
                mutated_sources[target_file] = mutated_text
                m_findings = audit_all(mutated_sources)
                self.assertTrue(m_findings, msg=f"SURVIVED MUTANT {mid}: expected rule {expected_prefix}")
                matched = [f for f in m_findings if f.rule_id.startswith(expected_prefix)]
                self.assertTrue(
                    matched,
                    msg=f"MUTANT {mid} hit wrong rules {[f.rule_id for f in m_findings]} (expected prefix {expected_prefix})",
                )
                killed += 1
        self.assertEqual(killed, len(mutants))


if __name__ == "__main__":
    unittest.main()
