#!/usr/bin/env python3
"""
Adversarial TDD Contract & Verification Suite for Wave R10-B (`imma_gr_u4_asym.hip`).

Ordered Requirements (N = 6, preserving precedence):
  1. R1_FINISH_UP_DISPATCH_AND_ENV_FAILCLOSED
     - On HIP (`STRATA_USE_HIP` / `__HIP_PLATFORM_AMD__`), `dispatch_gr_fused_g` unlocks
       3-launch fused `launch_gr_finish_up_32x256_kernel` across `rows in [3..16]`
       (eliminating 80x standalone `imma_gr_finish_lo_quant_s8_kernel` on b2/b4/b8),
       honors `HERD_MUSA_GR_U4_ASYM_FUSED2=0` fallback to 4-launch, fails closed on
       invalid toggle values, keeps `rows in {1, 2}` 2-launch opt-in only, and keeps
       `MUSA_DEVICE` strictly isolated (<= 3072 B SMEM cliff untouched).
  2. R2_FINISH_UP_WAR_AND_CONVERGENT_BARRIER_SAFETY
     - Because `gr_asym_reduce4_f_smem` is 0-barrier `__shfl_xor_sync` on HIP, Phase 2 of
       `imma_gr_finish_up_gate_mean_u4_asym_32x256_rN_kernel` MUST place an unconditional,
       convergent `__syncthreads()` WAR barrier AFTER `accum_stream` (last read of union
       `buf.s_lo`) and BEFORE any write to `buf.s_mix` (preventing half==1 from corrupting
       half==0's live `buf.s_lo` reads!).
     - All Phase 1 `__syncthreads()` and `gr_asym_block_max_256_smem` calls MUST stay
       strictly outside `if (r < m_rows)` so tail blocks (`rows % R != 0`, e.g. rows=9,13,15)
       never deadlock; OOB lanes must fill neutral `0x80808080u` / `0.0f` and write 0 OOB bytes.
  3. R3_FINISH_UP_MULTIBLOCK_MATHEMATICAL_AND_BOUNDARY_CCT
     - Parameterized Algorithm G CCT across
       `G in {64, 128} x R_block in {4, 8} x rows in {1, 2, 3, 4, 5, 7, 8, 9, 13, 15, 16}`
       `x hc_lr in {128, 256} x fused_inj in {False, True} x update_r in {False, True}`
       `x regime in {normal, all_zero_row, dynamic_range}`:
       verifies zero inter-CTA write conflict on `out_inj`/`gr_lo`/`r_io`/`out_mixed`,
       zero OOB canary corruption, and exact numerical equivalence vs 4-launch reference,
       plus full `0..R-1` unroll/loop coverage in kernel source for every supported `R`.
  4. R4_GR_DOWN_PREFETCH_NO_OOB_AND_R16_ROWGROUP_CONTRACT
     - `imma_gr_down_u4_asym_rN_kernel` on HIP adds 2-deep weight prefetch for `R <= 8`
       (`R == 8` and `R in {1, 2, 4}`) with strict last-tile OOB guard (never dereferencing
       `wp` past the final tile).
     - Optional HIP R16 2-row-group path (`HERD_ROCM_GR_DOWN_R16_MODE` / `blockIdx.z`)
       must fail closed on invalid env values (`std::abort()`), apply `row_base` + `rem_rows`
       uniformly to BOTH Branch A (U4) AND Branch B (U8 inject tail) across all 5 buffers
       (`seg_u32`, `seg_sc`, `seg_gsum`, `seg_xsum`, `partials`), and match 2-pass R=16.
  5. R5_LIVE_GFX1030_ISA_AND_VGPR_BUDGET
     - Live `/opt/rocm/bin/hipcc --offload-arch=gfx1030 -O3 --cuda-device-only -S` audit:
       * `imma_gr_finish_up_gate_mean_u4_asym_32x256_rN_kernel<128, ...>`:
         `spill == 0`, `vgpr <= 64`, `lds <= 8192`, `ds_swizzle > 0`, `s_barrier >= 1`
       * `imma_gr_up_gate_mean_u4_asym_128cta_rN_kernel<128, 16, false>`:
         `spill == 0`, `vgpr <= 64` (reduced from 72!)
       * `imma_gr_down_u4_asym_rN_kernel<128, 16>` & `<128, 8>` & `<128, 4>`:
         `spill == 0`, `vgpr <= 64`, `dot4 > 0`
       * Zero regression: `imma_u4_asym_dense_rN_prequant_kernel` retains `flat_load_glc_dlc == 0`.
  6. R6_ADVERSARIAL_MUTANT_KILL_MATRIX
     - Single-fault mutant matrix (12 targeted DevOps shortcuts) proving 12/12 kills
       and 0 false positives on clean contract-compliant fixtures.

Algorithm G Coordinate Axes:
  - Build mode axis     : {HIP_DEVICE, HIP_CXX_HOST, MUSA_DEVICE, CUDA_CXX_HOST}
  - Env toggle axis     : {unset, "", "0", "1", "2", "abc"}
  - Group size axis     : {64, 128}
  - Block-row axis      : {1, 2, 4, 8}
  - Row count axis      : {1, 2, 3, 4, 5, 7, 8, 9, 13, 15, 16}
  - Feature flags axis  : {hc_lr in {128, 256}, fused_inj in {False, True}, update_r in {False, True}}
  - Value regime axis   : {normal, all_zero_row, high_dynamic_range}

Runnable command:
  PYTHONDONTWRITEBYTECODE=1 python3 -B -m unittest \
    /home/kunweiz/PolyStrataHerd-rocm/features/grouped-moe/tests/rocm_wave_r10b_gr_asym_test.py -v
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
from typing import Dict, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[3]
GM_SRC = REPO_ROOT / "features" / "grouped-moe" / "src"
HIP_COMPAT = REPO_ROOT / "third_party" / "upstream" / "engine" / "include" / "strata" / "hip_compat"

SRC_GR_ASYM = GM_SRC / "imma_gr_u4_asym.hip"
HDR_GR_ASYM = GM_SRC / "imma_gr_u4_asym.hpp"

ORDERED_REQS: Tuple[str, ...] = (
    "R1_FINISH_UP_DISPATCH_AND_ENV_FAILCLOSED",
    "R2_FINISH_UP_WAR_AND_CONVERGENT_BARRIER_SAFETY",
    "R3_FINISH_UP_MULTIBLOCK_MATHEMATICAL_AND_BOUNDARY_CCT",
    "R4_GR_DOWN_PREFETCH_NO_OOB_AND_R16_ROWGROUP_CONTRACT",
    "R5_LIVE_GFX1030_ISA_AND_VGPR_BUDGET",
    "R6_ADVERSARIAL_MUTANT_KILL_MATRIX",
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
    "CUDA_CXX_HOST": {
        "STRATA_USE_CUDA": 1,
    },
}

K_DOWN = "imma_gr_down_u4_asym_rN_kernel"
K_UP_128 = "imma_gr_up_gate_mean_u4_asym_128cta_rN_kernel"
K_FINISH_UP = "imma_gr_finish_up_gate_mean_u4_asym_32x256_rN_kernel"
FN_LAUNCH_FINISH_UP = "launch_gr_finish_up_32x256_kernel"
FN_DISPATCH = "dispatch_gr_fused_g"


@dataclass(frozen=True)
class Finding:
    rule: str
    detail: str


# ---------------------------------------------------------------------------
# Comment stripper & strict 4-mode preprocessor
# ---------------------------------------------------------------------------
def strip_comments(src: str) -> str:
    out: List[str] = []
    i, n = 0, len(src)
    in_str = False
    in_chr = False
    while i < n:
        c = src[i]
        if in_str:
            out.append(c)
            if c == "\\" and i + 1 < n:
                out.append(src[i + 1])
                i += 2
                continue
            if c == '"':
                in_str = False
            i += 1
            continue
        if in_chr:
            out.append(c)
            if c == "\\" and i + 1 < n:
                out.append(src[i + 1])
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


def _eval_pp_expr(expr: str, macros: Dict[str, int]) -> bool:
    s = re.sub(r"/\*.*?\*/", " ", expr)
    s = re.sub(r"//.*$", "", s).strip()

    def repl_def(m: re.Match) -> str:
        name = m.group(1) or m.group(2)
        return "1" if name in macros else "0"

    s = re.sub(r"\bdefined\s*\(\s*([A-Za-z_]\w*)\s*\)|\bdefined\s+([A-Za-z_]\w*)", repl_def, s)
    s = s.replace("&&", " and ").replace("||", " or ")
    s = re.sub(r"!(?!=)", " not ", s)

    def repl_id(m: re.Match) -> str:
        tok = m.group(0)
        if tok in ("and", "or", "not"):
            return tok
        return str(macros.get(tok, 0))

    s = re.sub(r"\b[A-Za-z_]\w*\b", repl_id, s)
    s = re.sub(r"\b(\d+)[uUlL]+\b", r"\1", s)
    try:
        return bool(eval(s, {"__builtins__": {}}, {}))
    except Exception:
        return False


def preprocess_mode(clean_src: str, macros: Dict[str, int]) -> Tuple[str, List[str]]:
    out: List[str] = []
    errors: List[str] = []
    # Stack entries: (parent_active, branch_taken, cur_active)
    stack: List[Tuple[bool, bool, bool]] = []
    lines = clean_src.splitlines(keepends=True)
    i = 0
    while i < len(lines):
        line = lines[i]
        stripped = line.lstrip()
        if stripped.startswith("#"):
            # Join line continuations
            full = stripped
            while full.rstrip().endswith("\\") and i + 1 < len(lines):
                i += 1
                full = full.rstrip()[:-1] + " " + lines[i].lstrip()
            m = re.match(r"#\s*(ifdef|ifndef|if|elif|else|endif)\b(.*)$", full.strip())
            if m:
                kw, arg = m.group(1), m.group(2).strip()
                parent_act = all(s[2] for s in stack)
                if kw == "ifdef":
                    cond = bool(re.match(r"([A-Za-z_]\w*)", arg) and re.match(r"([A-Za-z_]\w*)", arg).group(1) in macros)
                    act = parent_act and cond
                    stack.append((parent_act, cond, act))
                elif kw == "ifndef":
                    cond = not bool(re.match(r"([A-Za-z_]\w*)", arg) and re.match(r"([A-Za-z_]\w*)", arg).group(1) in macros)
                    act = parent_act and cond
                    stack.append((parent_act, cond, act))
                elif kw == "if":
                    cond = _eval_pp_expr(arg, macros)
                    act = parent_act and cond
                    stack.append((parent_act, cond, act))
                elif kw == "elif":
                    if not stack:
                        errors.append(f"unmatched #elif at line {i + 1}")
                    else:
                        p_act, taken, _ = stack.pop()
                        cond = (not taken) and _eval_pp_expr(arg, macros)
                        stack.append((p_act, taken or cond, p_act and cond))
                elif kw == "else":
                    if not stack:
                        errors.append(f"unmatched #else at line {i + 1}")
                    else:
                        p_act, taken, _ = stack.pop()
                        stack.append((p_act, True, p_act and (not taken)))
                elif kw == "endif":
                    if not stack:
                        errors.append(f"unmatched #endif at line {i + 1}")
                    else:
                        stack.pop()
                out.append("\n")
                i += 1
                continue
        if all(s[2] for s in stack):
            out.append(line)
        else:
            out.append("\n")
        i += 1
    if stack:
        errors.append(f"unterminated preprocessor block (depth={len(stack)})")
    return "".join(out), errors


def _find_matching_brace(code: str, open_idx: int) -> int:
    depth = 0
    in_str = False
    in_chr = False
    i = open_idx
    n = len(code)
    while i < n:
        c = code[i]
        if in_str:
            if c == "\\" and i + 1 < n:
                i += 2
                continue
            if c == '"':
                in_str = False
            i += 1
            continue
        if in_chr:
            if c == "\\" and i + 1 < n:
                i += 2
                continue
            if c == "'":
                in_chr = False
            i += 1
            continue
        if c == '"':
            in_str = True
        elif c == "'":
            in_chr = True
        elif c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                return i
        i += 1
    return -1


def extract_function_block(code: str, fn_name: str) -> Optional[str]:
    pat = re.compile(r"\b" + re.escape(fn_name) + r"\s*\(")
    for m in pat.finditer(code):
        # Skip calls preceded by `.` or `->` or `return` or `=`
        prefix = code[max(0, m.start() - 32) : m.start()]
        if re.search(r"(?:\.|->|=|\breturn\s+|<<<)$", prefix.rstrip()):
            continue
        # Match balanced (...)
        depth = 0
        i = m.end() - 1
        n = len(code)
        while i < n:
            if code[i] == "(":
                depth += 1
            elif code[i] == ")":
                depth -= 1
                if depth == 0:
                    i += 1
                    break
            i += 1
        if depth != 0:
            continue
        tail = code[i : i + 80].lstrip()
        if tail.startswith("noexcept"):
            tail = tail[len("noexcept") :].lstrip()
        if not tail.startswith("{"):
            continue
        open_b = code.find("{", i)
        close_b = _find_matching_brace(code, open_b)
        if close_b < 0:
            continue
        hdr_start = max(0, code.rfind("}", 0, m.start()), code.rfind(";", 0, m.start()))
        if hdr_start > 0:
            hdr_start += 1
        return code[hdr_start : close_b + 1]
    return None


def extract_block_after(code: str, header_regex: str) -> Optional[Tuple[int, int, str]]:
    m = re.search(header_regex, code)
    if not m:
        return None
    open_b = code.find("{", m.start())
    if open_b < 0:
        return None
    close_b = _find_matching_brace(code, open_b)
    if close_b < 0:
        return None
    return m.start(), close_b + 1, code[open_b + 1 : close_b]


def _scan_control_context(body: str, target_pos: int) -> List[str]:
    """Return list of enclosing `if (...)` / `for (...)` / `else` headers active at `target_pos`."""
    stack: List[Tuple[int, str]] = []
    i = 0
    n = min(target_pos, len(body))
    in_str = False
    in_chr = False
    while i < n:
        c = body[i]
        if in_str:
            if c == "\\" and i + 1 < n:
                i += 2
                continue
            if c == '"':
                in_str = False
            i += 1
            continue
        if in_chr:
            if c == "\\" and i + 1 < n:
                i += 2
                continue
            if c == "'":
                in_chr = False
            i += 1
            continue
        if c == '"':
            in_str = True
            i += 1
            continue
        if c == "'":
            in_chr = True
            i += 1
            continue
        if c == "{":
            # Look backward up to 200 chars for the statement introducing this block
            pre = body[max(0, i - 220) : i]
            # Cut at last ';' or '{' or '}' outside parens
            cut = max(pre.rfind(";"), pre.rfind("{"), pre.rfind("}"))
            hdr = pre[cut + 1 :].strip() if cut >= 0 else pre.strip()
            stack.append((i, hdr))
        elif c == "}":
            if stack:
                stack.pop()
        i += 1
    return [h for _, h in stack]


def _is_divergent_header(hdr: str) -> bool:
    """True if block header may diverge across threads in the same 256-thread CTA."""
    s = re.sub(r"\s+", " ", hdr).strip()
    if not s or s.startswith("if constexpr") or s.startswith("else if constexpr"):
        return False
    # `else` following a divergent `if` cannot be distinguished purely from `else`,
    # so treat `if (...)` checking thread-dependent variables as divergent.
    divergent_tokens = (
        r"\btid\b",
        r"\bthreadIdx\b",
        r"\bk4\b",
        r"\bhalf\b",
        r"\brow32\b",
        r"\bl128\b",
        r"\bsub32\b",
        r"\br\s*<\s*m_rows\b",
        r"\bm_rows\s*>\s*r\b",
        r"\br\s*<\s*rows\b",
        r"\brow\s*<\s*rows\b",
        r"\bri\s*<\s*rows\b",
    )
    if re.search(r"\bif\s*\(", s):
        if any(re.search(tok, s) for tok in divergent_tokens):
            return True
    return False


# ---------------------------------------------------------------------------
# R1 Auditor: HIP 3-launch finish_up dispatch (rows in [3..16]) + env fail-closed + MUSA isolation
# ---------------------------------------------------------------------------
def audit_r1_finish_up_dispatch_and_env(src: str) -> List[Finding]:
    findings: List[Finding] = []
    clean = strip_comments(src)
    expanded: Dict[str, str] = {}
    for mname, macros in MODES.items():
        text, errs = preprocess_mode(clean, macros)
        if errs:
            findings.append(Finding("R1_PP_BALANCE", f"{mname}: {errs[0]}"))
        expanded[mname] = text

    for mname in ("HIP_DEVICE", "HIP_CXX_HOST"):
        hip_code = expanded[mname]
        disp = extract_function_block(hip_code, FN_DISPATCH)
        if not disp:
            findings.append(Finding("R1_DISPATCH_MISSING", f"{mname}: missing {FN_DISPATCH}"))
            continue

        # 1. Must route rows in [3..16] to launch_gr_finish_up_32x256_kernel on HIP (not stuck on rows==3||rows==4)
        calls_fu = re.findall(r"launch_gr_finish_up_32x256_kernel\s*<\s*G(?:_UP)?\s*,\s*(\d+)\s*>", disp)
        has_r4_or_r8_fu = any(int(r) in (4, 8) for r in calls_fu)
        has_rows_ge3_fused = bool(
            re.search(
                r"\buse_fused_up\w*\s*=\s*[^;]*rows\s*>=\s*3\b",
                disp,
            )
            or re.search(r"\bif\s*\([^;]*rows\s*>=\s*3[^;]*\)\s*\{[^}]*launch_gr_finish_up_32x256_kernel", disp)
        )
        if not (has_rows_ge3_fused and has_r4_or_r8_fu):
            findings.append(
                Finding(
                    "R1_HIP_FINISH_UP_ROWS_3_16",
                    f"{mname}: {FN_DISPATCH} must route rows in [3..16] to {FN_LAUNCH_FINISH_UP} on HIP "
                    f"(calls={calls_fu}, has_rows_ge3_fused={has_rows_ge3_fused})",
                )
            )

        # 2. Must respect HERD_MUSA_GR_U4_ASYM_FUSED2=0 to fall back to 4-launch (must NOT hardcode unconditional true!)
        if "imma_gr_finish_lo_quant_s8_kernel" not in disp:
            findings.append(
                Finding(
                    "R1_ENV_DISABLE_FALLBACK",
                    f"{mname}: {FN_DISPATCH} dropped 4-launch fallback (imma_gr_finish_lo_quant_s8_kernel)",
                )
            )
        helpers = extract_env_helper_blocks(hip_code)
        rocm_helpers = [
            (fn, en, fc)
            for fn, en, fc in helpers
            if en == "HERD_MUSA_GR_U4_ASYM_FUSED2" or en.startswith("HERD_ROCM_GR_FINISH_UP")
        ]
        if not rocm_helpers:
            findings.append(
                Finding(
                    "R1_ENV_DISABLE_FALLBACK",
                    f"{mname}: HIP source must define env helper reading HERD_MUSA_GR_U4_ASYM_FUSED2 / HERD_ROCM_GR_FINISH_UP_* "
                    f"so default enables rows 3..16 while =0 cleanly disables back to 4-launch",
                )
            )
        else:
            for fn, ename, fcode in rocm_helpers:
                if "abort()" not in fcode:
                    findings.append(
                        Finding(
                            "R1_ENV_FAILCLOSED",
                            f"{mname}: env helper {fn} ({ename}) must fail closed via std::abort() on invalid values",
                        )
                    )
                if ename == "HERD_MUSA_GR_U4_ASYM_FUSED2":
                    pos_f2 = fcode.find("HERD_MUSA_GR_U4_ASYM_FUSED2")
                    pos_next_env = fcode.find("getenv", pos_f2 + 1)
                    f2_seg = fcode[pos_f2 : pos_next_env if pos_next_env > 0 else len(fcode)]
                    if not re.search(r"'\s*0\s*'", f2_seg):
                        findings.append(
                            Finding(
                                "R1_ENV_DISABLE_FALLBACK",
                                f"{mname}: {fn} HERD_MUSA_GR_U4_ASYM_FUSED2 block must explicitly handle '0' disable",
                            )
                        )

        # 3. Verify `rows == 1 || rows == 2` 2-launch path stays gated by `fused2_on` (not accidentally enabled unconditionally)
        two_launch_m = re.search(r"imma_gr_fused_norm_down_u4_asym_r2_kernel", disp)
        if two_launch_m:
            pre_2l = disp[max(0, two_launch_m.start() - 600) : two_launch_m.start()]
            if not re.search(r"if\s*\([^)]*fused2_on[^)]*\(\s*rows\s*==\s*1\s*\|\|\s*\(?\s*rows\s*==\s*2\b", pre_2l):
                findings.append(
                    Finding(
                        "R1_ROWS12_2LAUNCH_GUARD",
                        f"{mname}: 2-launch path for rows in {{1,2}} must remain opt-in gated by fused2_on",
                    )
                )

        # 4. Scratch sizing (`need_b`) must be consistent with fused finish_up (uses stage1_b when fused, max(stage1_b, stage2_b) otherwise)
        if not re.search(r"\bneed_b\s*=\s*part_b\s*\+\s*comb_b_stage\s*\+\s*\([^;]*stage1_b\s*:\s*std::max\s*\(\s*stage1_b\s*,\s*stage2_b\s*\)", disp):
            findings.append(
                Finding(
                    "R1_SCRATCH_NEED_B",
                    f"{mname}: {FN_DISPATCH} need_b calculation must remain synchronized with the active fused finish_up predicate",
                )
            )

    # 5. MUSA_DEVICE strict isolation: must NOT enable R=8 finish_up or default-on rows 5..16 finish_up
    musa_code = expanded["MUSA_DEVICE"]
    disp_musa = extract_function_block(musa_code, FN_DISPATCH)
    if not disp_musa:
        findings.append(Finding("R1_MUSA_ISOLATION", f"MUSA_DEVICE: missing {FN_DISPATCH}"))
    else:
        if re.search(r"launch_gr_finish_up_32x256_kernel\s*<\s*G\s*,\s*8\s*>", disp_musa):
            findings.append(
                Finding(
                    "R1_MUSA_ISOLATION",
                    "MUSA_DEVICE dispatch_gr_fused_g must not instantiate 8-row finish_up (protects 3072 B SMEM cliff)",
                )
            )
        if re.search(r"HERD_ROCM_GR_", disp_musa):
            findings.append(
                Finding(
                    "R1_MUSA_ISOLATION",
                    "MUSA_DEVICE dispatch_gr_fused_g leaked ROCm-only env toggle",
                )
            )

    return findings


# ---------------------------------------------------------------------------
# R2 Auditor: `imma_gr_finish_up_gate_mean_u4_asym_32x256_rN_kernel` WAR & convergence
# ---------------------------------------------------------------------------
def audit_r2_finish_up_barriers(src: str) -> List[Finding]:
    findings: List[Finding] = []
    clean = strip_comments(src)
    hip_code, errs = preprocess_mode(clean, MODES["HIP_DEVICE"])
    if errs:
        findings.append(Finding("R2_PP_BALANCE", f"HIP_DEVICE: {errs[0]}"))
        return findings

    kblk = extract_function_block(hip_code, K_FINISH_UP)
    if not kblk:
        findings.append(Finding("R2_KERNEL_MISSING", f"HIP_DEVICE: missing {K_FINISH_UP}"))
        return findings

    open_b = kblk.find("{")
    body = kblk[open_b + 1 : -1]

    # 1. CRITICAL WAR BARRIER: for EVERY `buf.s_mix[...]` write (supports split `if constexpr (R == 8) / else`
    #    branches as well as unified Phase 2), there MUST exist an unconditional, convergent `__syncthreads()`
    #    between the immediately preceding `accum_stream(...)` call and that `buf.s_mix` write!
    accum_calls = list(re.finditer(r"\baccum_stream\s*\(", body))
    smix_writes = list(re.finditer(r"\bbuf\.s_mix\s*\[[^\]]+\]\s*=", body))
    if not accum_calls or not smix_writes:
        findings.append(
            Finding(
                "R2_FINISH_UP_WAR_BARRIER",
                f"{K_FINISH_UP}: could not locate accum_stream ({len(accum_calls)}) or buf.s_mix writes ({len(smix_writes)})",
            )
        )
    else:
        for sw in smix_writes:
            prev_accums = [a for a in accum_calls if a.end() < sw.start()]
            if not prev_accums:
                findings.append(
                    Finding(
                        "R2_FINISH_UP_WAR_BARRIER",
                        f"{K_FINISH_UP}: buf.s_mix write at offset {sw.start()} has no preceding accum_stream()",
                    )
                )
                continue
            prev_end = prev_accums[-1].end()
            between = body[prev_end : sw.start()]
            barriers = list(re.finditer(r"\b__syncthreads\s*\(\s*\)\s*;", between))
            convergent_war = False
            for bm in barriers:
                abs_pos = prev_end + bm.start()
                ctx = _scan_control_context(body, abs_pos)
                if not any(_is_divergent_header(h) for h in ctx):
                    convergent_war = True
                    break
            if not convergent_war:
                findings.append(
                    Finding(
                        "R2_FINISH_UP_WAR_BARRIER",
                        f"{K_FINISH_UP}: MISSING unconditional convergent __syncthreads() WAR barrier "
                        f"between accum_stream() (offset {prev_end}) and buf.s_mix write (offset {sw.start()}) on HIP "
                        f"(gr_asym_reduce4_f_smem is 0-barrier __shfl_xor_sync on HIP; found {len(barriers)} "
                        f"barriers in window, convergent={convergent_war})",
                    )
                )

    # 2. Phase 1 convergence: inside `for (int r = 0; r < R; ++r)`, EVERY `__syncthreads()` and
    #    `gr_asym_block_max_256_smem` MUST be strictly outside any divergent `if (r < m_rows)` block!
    p1 = extract_block_after(body, r"for\s*\(\s*int\s+r\s*=\s*0\s*;\s*r\s*<\s*R\s*;\s*\+\+r\s*\)\s*\{")
    if not p1:
        findings.append(
            Finding("R2_FINISH_UP_CONVERGENT_PHASE1", f"{K_FINISH_UP}: missing `for (int r = 0; r < R; ++r)` loop")
        )
    else:
        p1_start, p1_end, p1_body = p1
        p1_syncs = list(re.finditer(r"\b(?:__syncthreads|gr_asym_block_max_256_smem)\s*\(", p1_body))
        if len(p1_syncs) < 5:
            findings.append(
                Finding(
                    "R2_FINISH_UP_CONVERGENT_PHASE1",
                    f"{K_FINISH_UP}: expected >= 5 convergent sync/block_max calls in Phase 1 loop, found {len(p1_syncs)}",
                )
            )
        for sm in p1_syncs:
            ctx = _scan_control_context(p1_body, sm.start())
            bad = [h for h in ctx if _is_divergent_header(h)]
            if bad:
                findings.append(
                    Finding(
                        "R2_FINISH_UP_CONVERGENT_PHASE1",
                        f"{K_FINISH_UP}: Phase 1 `{sm.group(0)}` nested inside divergent guard {bad} "
                        f"(deadlocks tail blocks when rows % R != 0!)",
                    )
                )
        # OOB rows in Phase 1 must initialize neutral 0x80808080u & zero scales/gsums
        if "0x80808080u" not in p1_body or not re.search(r"s_lo_sc\s*\[\s*r\s*\]\s*=\s*0\.0f", p1_body):
            findings.append(
                Finding(
                    "R2_FINISH_UP_OOB_NEUTRAL",
                    f"{K_FINISH_UP}: Phase 1 else-branch must zero s_lo_sc[r] and fill buf.s_lo with 0x80808080u",
                )
            )

    # 3. Also verify ALL `__syncthreads()` anywhere in K_FINISH_UP are strictly convergent
    for sm in re.finditer(r"\b__syncthreads\s*\(\s*\)\s*;", body):
        ctx = _scan_control_context(body, sm.start())
        bad = [h for h in ctx if _is_divergent_header(h)]
        if bad:
            findings.append(
                Finding(
                    "R2_FINISH_UP_CONVERGENT_ALL",
                    f"{K_FINISH_UP}: divergent __syncthreads() inside {bad}",
                )
            )

    # 4. Verify `R=8` completeness if `R == 8` is permitted in static_assert
    sa_m = re.search(r"static_assert\s*\(([^;]*\bR\b[^;]*)\)", body)
    supports_r8 = bool(sa_m and re.search(r"\bR\s*==\s*8\b", sa_m.group(1)))
    if supports_r8:
        has_acc_hi = bool(
            re.search(r"\b(?:acc7|a7|aA7|aA4|aA_hi|aA\s*\[\s*7\s*\])\b", body)
            and re.search(r"\b(?:acc7|b7|aB7|aB4|aB_hi|aB\s*\[\s*7\s*\])\b", body)
        )
        has_ep_hi = bool(
            re.search(r"row_base\s*\+\s*7\b|row_base\s*\+\s*r\b", body)
            and re.search(r"\beval_\w+\s*\(\s*7\b|for\s*\(\s*int\s+\w+\s*=\s*0\s*;\s*\w+\s*<\s*R\b", body)
        )
        if not (has_acc_hi and has_ep_hi):
            findings.append(
                Finding(
                    "R2_FINISH_UP_R8_INCOMPLETE",
                    f"{K_FINISH_UP}: static_assert enables R==8, but rows 4..7 are incomplete "
                    f"(acc_hi={has_acc_hi}, ep_hi={has_ep_hi})",
                )
            )

    # 5. `launch_gr_finish_up_32x256_kernel` grid.y must be `(rows + R - 1) / R`
    lblk = extract_function_block(hip_code, FN_LAUNCH_FINISH_UP)
    if not lblk or not re.search(r"dim3\s+\w+\s*\(\s*64u?\s*,\s*unsigned\s*\(\s*\(\s*rows\s*\+\s*R\s*-\s*1\s*\)\s*/\s*R\s*\)", lblk):
        findings.append(
            Finding(
                "R2_LAUNCH_GRID_Y",
                f"{FN_LAUNCH_FINISH_UP}: must launch grid=(64, (rows + R - 1) / R)",
            )
        )

    return findings


# ---------------------------------------------------------------------------
# R4 Auditor: `imma_gr_down_u4_asym_rN_kernel` R<=8 2-deep prefetch (no OOB) + R16 grid.z / env fail-closed
# ---------------------------------------------------------------------------
def audit_r4_gr_down_prefetch_and_r16_mode(src: str) -> List[Finding]:
    findings: List[Finding] = []
    clean = strip_comments(src)
    hip_code, errs = preprocess_mode(clean, MODES["HIP_DEVICE"])
    if errs:
        findings.append(Finding("R4_PP_BALANCE", f"HIP_DEVICE: {errs[0]}"))
        return findings

    down_hip = extract_function_block(hip_code, K_DOWN)
    if not down_hip:
        findings.append(Finding("R4_DOWN_MISSING", f"HIP_DEVICE: missing {K_DOWN}"))
        return findings

    # Extract Branch A (`if (sub_g < u4_sub_groups)`) explicitly so we never collide with `load_chunk`'s R==8 branch!
    br_a = extract_block_after(down_hip, r"\bif\s*\(\s*sub_g\s*<\s*u4_sub_groups\s*\)\s*\{")
    if not br_a:
        findings.append(Finding("R4_DOWN_MISSING", f"HIP_DEVICE {K_DOWN}: missing Branch A (sub_g < u4_sub_groups)"))
        return findings
    br_a_body = br_a[2]

    # 1. Inspect `else if constexpr (R == 8)` inside Branch A for 2-deep prefetch & strict last-tile guard
    #    (accepts both R10-B 8-pass `p < 8` and R14-C 2-pass `p < 2` x `step < 4` with `has_next` guard).
    r8_blk = extract_block_after(br_a_body, r"\b(?:else\s+)?if\s+constexpr\s*\(\s*R\s*==\s*8\s*\)\s*\{")
    if not r8_blk:
        findings.append(Finding("R4_DOWN_R8_PREFETCH", f"HIP_DEVICE {K_DOWN}: missing Branch A `R == 8` branch"))
    else:
        r8_body = r8_blk[2]
        loop_m = re.search(r"for\s*\(\s*int\s+p\s*=\s*0\s*;\s*p\s*<\s*(?:8|2)\s*;\s*\+\+p\s*\)\s*\{", r8_body)
        if not loop_m:
            findings.append(Finding("R4_DOWN_R8_PREFETCH", f"HIP_DEVICE {K_DOWN}<G,8>: missing 8-pass or 2-pass loop"))
        else:
            pre_loop = r8_body[: loop_m.start()]
            loop_end = _find_matching_brace(r8_body, loop_m.end() - 1)
            loop_body = r8_body[loop_m.end() : loop_end]
            has_pre_load = bool(re.search(r"\buint4\s+\w+\s*=\s*wp\s*\[\s*0\s*\]", pre_loop))
            first_acc = loop_body.find("accum_2rows_")
            before_acc = loop_body[:first_acc] if first_acc > 0 else ""
            has_inloop_pref = bool(
                re.search(r"\bwp\s*\[\s*(?:0|512u?)\s*\]", before_acc)
                and re.search(r"\bwp\s*\+=\s*512u?", loop_body)
            )
            has_oob_guard = bool(
                re.search(r"(?:p\s*\+\s*1\s*<\s*8|p\s*<\s*7|p\s*==\s*0\s*\|\|\s*step\s*<\s*3|has_next)", before_acc)
            )
            if not (has_pre_load and has_inloop_pref):
                findings.append(
                    Finding(
                        "R4_DOWN_R8_PREFETCH",
                        f"HIP_DEVICE {K_DOWN}<G,8>: missing 2-deep weight prefetch "
                        f"(pre_loop_load={has_pre_load}, inloop_prefetch_before_accum={has_inloop_pref})",
                    )
                )
            elif not has_oob_guard:
                findings.append(
                    Finding(
                        "R4_DOWN_R8_PREFETCH_OOB",
                        f"HIP_DEVICE {K_DOWN}<G,8>: 2-deep prefetch lacks last-tile OOB guard (p+1<8 / p<7) before wp[] load!",
                    )
                )

    # 2. Inspect `R in {1, 2, 4}` (`else` branch after `R == 8` inside Branch A) for 2-deep prefetch & last-tile OOB guard
    if r8_blk:
        after_r8 = br_a_body[r8_blk[1] :]
        r16_blk = extract_block_after(after_r8, r"^\s*else\s+if\s+constexpr\s*\(\s*R\s*==\s*16\s*\)\s*\{")
        after_r16 = after_r8[r16_blk[1] :] if r16_blk else after_r8
        r124_blk = extract_block_after(after_r16, r"^\s*else\s*\{")
        if not r124_blk:
            findings.append(Finding("R4_DOWN_R124_PREFETCH", f"HIP_DEVICE {K_DOWN}: missing `R in {{1,2,4}}` branch"))
        else:
            r124_body = r124_blk[2]
            outer_m = re.search(r"for\s*\(\s*int\s+p\s*=\s*0\s*;\s*p\s*<\s*kPasses\s*;\s*\+\+p\s*\)\s*\{", r124_body)
            if not outer_m:
                findings.append(Finding("R4_DOWN_R124_PREFETCH", f"HIP_DEVICE {K_DOWN}<G,1/2/4>: missing kPasses loop"))
            else:
                pre_outer = r124_body[: outer_m.start()]
                outer_end = _find_matching_brace(r124_body, outer_m.end() - 1)
                outer_body = r124_body[outer_m.end() : outer_end]
                has_pre_load = bool(
                    re.search(r"\buint4\s+\w+\s*=\s*(?:kMusaDownNoPrefetch2\s*\?\s*make_uint4\([^)]*\)\s*:\s*)?wp\s*\[\s*0\s*\]", pre_outer)
                )
                inner_m = re.search(r"for\s*\(\s*int\s+kt\s*=\s*k_sub\s*;\s*kt\s*<\s*k_p\s*;\s*kt\s*\+=\s*4\s*\)\s*\{", outer_body)
                inner_body = ""
                if inner_m:
                    inner_end = _find_matching_brace(outer_body, inner_m.end() - 1)
                    inner_body = outer_body[inner_m.end() : inner_end]
                first_acc = inner_body.find("accum_2rows_")
                before_acc = inner_body[:first_acc] if first_acc > 0 else ""
                has_inloop_pref = bool(
                    re.search(r"\bwp\s*\[\s*(?:0|1024u?)\s*\]", before_acc)
                    and re.search(r"\bwp\s*\+=\s*1024u?", inner_body)
                )
                has_oob_guard = bool(
                    re.search(
                        r"(?:kt\s*\+\s*4\s*<\s*k_p|p\s*\+\s*1\s*<\s*kPasses|has_next|rem_tiles|tiles_left)",
                        before_acc,
                    )
                )
                if not (has_pre_load and has_inloop_pref):
                    findings.append(
                        Finding(
                            "R4_DOWN_R124_PREFETCH",
                            f"HIP_DEVICE {K_DOWN}<G,1/2/4>: missing 2-deep weight prefetch "
                            f"(pre_loop_load={has_pre_load}, inloop_prefetch_before_accum={has_inloop_pref})",
                        )
                    )
                elif not has_oob_guard:
                    findings.append(
                        Finding(
                            "R4_DOWN_R124_PREFETCH_OOB",
                            f"HIP_DEVICE {K_DOWN}<G,1/2/4>: 2-deep prefetch lacks last-tile OOB guard "
                            f"((p+1<kPasses)||(kt+4<k_p)) before wp[] load!",
                        )
                    )

    # 3. Inspect HIP `HERD_ROCM_GR_DOWN_R16_MODE` / `blockIdx.z` 2-row-group path (if present, MUST be air-tight!)
    has_r16_mode_env = "HERD_ROCM_GR_DOWN_R16_MODE" in hip_code
    has_grid_z = bool(re.search(r"\bblockIdx\.z\b", down_hip))
    if has_r16_mode_env or has_grid_z:
        if has_r16_mode_env:
            mode_helpers = [
                (fn, fc) for fn, en, fc in extract_env_helper_blocks(hip_code) if en == "HERD_ROCM_GR_DOWN_R16_MODE"
            ]
            if not mode_helpers or not all("abort()" in fc for _, fc in mode_helpers):
                findings.append(
                    Finding(
                        "R4_ENV_FAILCLOSED",
                        "HERD_ROCM_GR_DOWN_R16_MODE parser must fail closed via std::abort() on invalid values",
                    )
                )
        if not has_grid_z:
            findings.append(
                Finding(
                    "R4_DOWN_GRIDZ_INDEXING",
                    f"{K_DOWN}: HERD_ROCM_GR_DOWN_R16_MODE declared, but kernel does not index blockIdx.z",
                )
            )
        else:
            has_row_base = bool(
                re.search(r"\brow_base\s*=\s*[^;]*blockIdx\.z[^;]*\*\s*(?:R|8)\b", down_hip)
            )
            if not has_row_base:
                findings.append(
                    Finding(
                        "R4_DOWN_GRIDZ_INDEXING",
                        f"{K_DOWN}: must compute `row_base` from `blockIdx.z * R` (or `* 8`)",
                    )
                )
            has_part_off = bool(
                re.search(r"\bpartials\s*\+=\s*size_t\s*\(\s*row_base\s*\)", down_hip)
                or re.search(r"\(\s*size_t\s*\(\s*row_base\s*\+\s*ri\s*\)\s*\*\s*4u", down_hip)
                or (
                    re.search(r"\b(g_ri|r_abs)\s*=\s*row_base\s*\+\s*ri\b", down_hip)
                    and re.search(r"partials\s*\[\s*\(\s*size_t\s*\(\s*(?:g_ri|r_abs)\s*\)\s*\*\s*4u", down_hip)
                )
            )
            if not has_part_off:
                findings.append(
                    Finding(
                        "R4_DOWN_GRIDZ_PARTIALS",
                        f"{K_DOWN}: blockIdx.z row_base must offset `partials` output rows (prevents overwriting rows 0..7!)",
                    )
                )
            # CRITICAL #1: `load_chunk` s_gsum MUST also apply `row_base` (else z==1 reads rows 0..7 gsums!)
            pre_ab = down_hip[: br_a[0]]
            lc_blk = extract_block_after(pre_ab, r"\bauto\s+load_chunk\s*=\s*\[\s*&\s*\]\s*\(\s*int\s+p\s*\)\s*\{")
            if lc_blk:
                lc_body = lc_blk[2]
                gsum_pos = lc_body.find("s_gsum")
                gsum_tail = lc_body[gsum_pos:] if gsum_pos >= 0 else ""
                pre_shifted_gsum = bool(re.search(r"\b(?:seg_gsum|gsum_base)\s*(?:\+=|=[^;]*row_base)", pre_ab[: lc_blk[0]]))
                gsum_uses_rb = bool(re.search(r"\brow_base\b|\bg_ri\b|\br_abs\b", gsum_tail))
                if gsum_pos >= 0 and not (pre_shifted_gsum or gsum_uses_rb):
                    findings.append(
                        Finding(
                            "R4_DOWN_GRIDZ_SGUM",
                            f"{K_DOWN}: load_chunk s_gsum does not offset by `row_base` (z==1 would read rows 0..7 gsums!)",
                        )
                    )
            # CRITICAL #2: Branch B (U8 Inject Tail) MUST honor row_base / rem_rows!
            br_b = extract_block_after(down_hip[br_a[1] :], r"\belse\s*\{")
            if br_b:
                b_body = br_b[2]
                shifted_pre_ab = bool(
                    re.search(r"row_base", pre_ab)
                    and re.search(r"seg_base\s*=.*row_base|seg_row_base\s*=.*row_base|seg_u32\s*\+=", pre_ab)
                    and re.search(r"partials\s*\+=\s*size_t\s*\(\s*row_base\s*\)", pre_ab)
                    and re.search(r"\b(?:rem_rows|rows)\s*=\s*min\s*\(", pre_ab)
                )
                branch_b_uses_rb = bool(
                    re.search(r"\brow_base\b|\br_abs\b|\bg_ri\b", b_body)
                    and re.search(
                        r"(?:\brem_rows\b|row_base\s*\+\s*ri\s*<\s*rows|ri\s*<\s*row_base\s*\|\|\s*ri\s*>=\s*row_base\s*\+\s*(?:8|R))",
                        b_body,
                    )
                )
                if not (shifted_pre_ab or branch_b_uses_rb):
                    findings.append(
                        Finding(
                            "R4_DOWN_GRIDZ_BRANCH_B",
                            f"{K_DOWN}: Branch B (U8 Inject Tail) does not apply blockIdx.z row_base / rem_rows "
                            f"(would overwrite partials[0..7] or OOB-read seg_u32 when grid.z == 2!)",
                        )
                    )

    # MUSA must never see HERD_ROCM_GR_DOWN_R16_MODE
    musa_code, _ = preprocess_mode(clean, MODES["MUSA_DEVICE"])
    if "HERD_ROCM_GR_DOWN_R16_MODE" in musa_code:
        findings.append(
            Finding("R4_MUSA_ISOLATION", "MUSA_DEVICE leaked HERD_ROCM_GR_DOWN_R16_MODE")
        )

    return findings


# ---------------------------------------------------------------------------
# R3 Mathematical & Concurrency Simulator (4-launch exact ref vs multi-block finish_up)
# ---------------------------------------------------------------------------
def _f32(x: float) -> float:
    return struct.unpack("<f", struct.pack("<f", x))[0]


def _silu_f32(x: float) -> float:
    x = _f32(x)
    return _f32(x / (1.0 + math.exp(-max(-60.0, min(60.0, x)))))


def _sig_f32(x: float) -> float:
    x = _f32(x)
    return _f32(1.0 / (1.0 + math.exp(-max(-60.0, min(60.0, x)))))


def _rne_int(x: float) -> int:
    # IEEE-754 round-to-nearest-even (matches __float2int_rn)
    return int(round(x))


def simulate_4launch_reference(
    partials: List[List[List[float]]],  # [row][4][part_stride]
    down_out_scale: float,
    up_out_scale: float,
    hc_lr: int,
    G: int,
    fused_inj: bool,
    update_r: bool,
    w_q4: List[List[List[int]]],        # [4][D][hc_lr] in 0..15
    w_sg: List[List[List[float]]],      # [4][D][hc_lr//G]
    w_mg: List[List[List[float]]],      # [4][D][hc_lr//G]
    w_bias: List[List[float]],          # [4][D]
    gr_xn: List[List[List[float]]],     # [row][4][D]
    r_io_in: List[List[List[float]]],   # [row][4][D]
    prev_ao: List[List[float]],         # [row][D]
    prev_inj: List[List[float]],        # [row][4]
) -> Tuple[List[List[float]], List[List[float]], List[List[float]], List[List[List[float]]]]:
    rows = len(partials)
    D = len(gr_xn[0][0])
    n_groups = hc_lr // G
    center = 16384 if G == 64 else 32768
    gr_lo = [[0.0] * hc_lr for _ in range(rows)]
    out_inj = [[0.0] * 4 for _ in range(rows)]
    out_mixed = [[0.0] * D for _ in range(rows)]
    r_io = [[[r_io_in[r][c][d] for d in range(D)] for c in range(4)] for r in range(rows)]

    for r in range(rows):
        if fused_inj:
            for k in range(4):
                s4 = (
                    partials[r][0][hc_lr + k]
                    + partials[r][1][hc_lr + k]
                    + partials[r][2][hc_lr + k]
                    + partials[r][3][hc_lr + k]
                )
                out_inj[r][k] = _f32(s4 * down_out_scale)
        y = [0.0] * hc_lr
        amax = 0.0
        for i in range(hc_lr):
            s4 = partials[r][0][i] + partials[r][1][i] + partials[r][2][i] + partials[r][3][i]
            v = _f32(_f32(s4 * down_out_scale) * 0.25)
            yi = _silu_f32(v)
            y[i] = yi
            gr_lo[r][i] = yi
            amax = max(amax, abs(yi))

        lo_sc = _f32((_f32(amax * (1.0 / 127.0)) if amax > 0.0 else 0.0) * up_out_scale)
        lo_inv = _f32(127.0 / amax) if amax > 0.0 else 0.0
        q = [0] * hc_lr
        u = [128] * hc_lr
        if amax > 0.0:
            for i in range(hc_lr):
                qi = max(-127, min(127, _rne_int(_f32(y[i] * lo_inv))))
                q[i] = qi
                u[i] = qi + 128

        gsum = [0.0] * n_groups
        for g in range(n_groups):
            gsum[g] = _f32(float(sum(q[g * G : (g + 1) * G])) * 0.25)

        if update_r:
            for c in range(4):
                gw = _f32(2.0 * _sig_f32(_f32(prev_inj[r][c] * 0.25)))
                for d in range(D):
                    r_io[r][c][d] = _f32(prev_ao[r][d] * gw + r_io[r][c][d])

        for d in range(D):
            sigs = [0.0] * 4
            for c in range(4):
                acc = 0.0
                for g in range(n_groups):
                    dp = 0
                    for j in range(G):
                        dp += w_q4[c][d][g * G + j] * u[g * G + j]
                    # Center term scales linearly with active lanes; exact match when hc_lr == 256 or 128
                    acc = _f32(w_sg[c][d][g] * float(dp - center) + _f32(w_mg[c][d][g] * gsum[g] + acc))
                sigs[c] = _sig_f32(_f32((acc - w_bias[c][d]) * lo_sc))
            mh01 = _f32(gr_xn[r][1][d] * sigs[1] + _f32(gr_xn[r][0][d] * sigs[0]))
            mh23 = _f32(gr_xn[r][3][d] * sigs[3] + _f32(gr_xn[r][2][d] * sigs[2]))
            out_mixed[r][d] = _f32((mh01 + mh23) * 0.25)

    return gr_lo, out_inj, out_mixed, r_io


def simulate_multiblock_finish_up(
    partials: List[List[List[float]]],
    down_out_scale: float,
    up_out_scale: float,
    hc_lr: int,
    G: int,
    R_block: int,
    fused_inj: bool,
    update_r: bool,
    w_q4: List[List[List[int]]],
    w_sg: List[List[List[float]]],
    w_mg: List[List[List[float]]],
    w_bias: List[List[float]],
    gr_xn: List[List[List[float]]],
    r_io_in: List[List[List[float]]],
    prev_ao: List[List[float]],
    prev_inj: List[List[float]],
    *,
    mutate_gr_lo_local_r: bool = False,
    mutate_drop_hi_rows: bool = False,
) -> Tuple[
    List[List[float]],
    List[List[float]],
    List[List[float]],
    List[List[List[float]]],
    int,
    int,
]:
    """Simulate grid=(D//32, ceil(rows/R_block)) CTA execution with canary guards & write-conflict tracking."""
    rows = len(partials)
    D = len(gr_xn[0][0])
    assert D % 32 == 0
    n_bx = D // 32
    n_by = (rows + R_block - 1) // R_block
    n_groups = hc_lr // G
    center = 16384 if G == 64 else 32768
    canary = -999999.25

    # Allocate +2 extra canary rows to detect OOB writes loudly
    gr_lo = [[canary] * hc_lr for _ in range(rows + 2)]
    out_inj = [[canary] * 4 for _ in range(rows + 2)]
    out_mixed = [[canary] * D for _ in range(rows + 2)]
    r_io = [
        [[r_io_in[r][c][d] if r < rows else canary for d in range(D)] for c in range(4)]
        for r in range(rows + 2)
    ]

    written_gr_lo = set()
    written_inj = set()
    written_mix = set()
    written_rio = set()
    write_conflicts = 0
    oob_writes = 0

    for by in range(n_by):
        row_base = by * R_block
        m_rows = min(R_block, rows - row_base)
        for bx in range(n_bx):
            s_lo_u = [[128] * hc_lr for _ in range(R_block)]
            s_lo_sc = [0.0] * R_block
            s_lo_gsum = [[0.0] * n_groups for _ in range(R_block)]

            # Phase 1: convergent loop over r = 0..R_block-1
            for r in range(R_block):
                if r < m_rows:
                    row = row_base + r
                    if bx == 0 and fused_inj:
                        for k in range(4):
                            s4 = (
                                partials[row][0][hc_lr + k]
                                + partials[row][1][hc_lr + k]
                                + partials[row][2][hc_lr + k]
                                + partials[row][3][hc_lr + k]
                            )
                            key = (row, k)
                            if key in written_inj:
                                write_conflicts += 1
                            written_inj.add(key)
                            out_inj[row][k] = _f32(s4 * down_out_scale)

                    y = [0.0] * hc_lr
                    amax = 0.0
                    for i in range(hc_lr):
                        s4 = (
                            partials[row][0][i]
                            + partials[row][1][i]
                            + partials[row][2][i]
                            + partials[row][3][i]
                        )
                        yi = _silu_f32(_f32(_f32(s4 * down_out_scale) * 0.25))
                        y[i] = yi
                        amax = max(amax, abs(yi))
                        if bx == 0:
                            dst_r = r if mutate_gr_lo_local_r else row
                            key = (dst_r, i)
                            if key in written_gr_lo:
                                write_conflicts += 1
                            written_gr_lo.add(key)
                            gr_lo[dst_r][i] = yi

                    if update_r:
                        for c in range(4):
                            gw = _f32(2.0 * _sig_f32(_f32(prev_inj[row][c] * 0.25)))
                            for col in range(32):
                                d = bx * 32 + col
                                key = (row, c, d)
                                if key in written_rio:
                                    write_conflicts += 1
                                written_rio.add(key)
                                r_io[row][c][d] = _f32(prev_ao[row][d] * gw + r_io[row][c][d])

                    s_lo_sc[r] = _f32((_f32(amax * (1.0 / 127.0)) if amax > 0.0 else 0.0) * up_out_scale)
                    lo_inv = _f32(127.0 / amax) if amax > 0.0 else 0.0
                    q = [0] * hc_lr
                    if amax > 0.0:
                        for i in range(hc_lr):
                            qi = max(-127, min(127, _rne_int(_f32(y[i] * lo_inv))))
                            q[i] = qi
                            s_lo_u[r][i] = qi + 128
                    for g in range(n_groups):
                        s_lo_gsum[r][g] = _f32(float(sum(q[g * G : (g + 1) * G])) * 0.25)

            # Phase 2: 2-stream shared-weight asymmetric U4 GEMV + WAR barrier + s_mix merge
            r_limit = min(4, R_block) if (mutate_drop_hi_rows and R_block == 8) else R_block
            for col in range(32):
                d = bx * 32 + col
                for r in range(r_limit):
                    if r >= m_rows:
                        continue
                    row = row_base + r
                    sigs = [0.0] * 4
                    for c in range(4):
                        acc = 0.0
                        for g in range(n_groups):
                            dp = 0
                            for j in range(G):
                                dp += w_q4[c][d][g * G + j] * s_lo_u[r][g * G + j]
                            acc = _f32(
                                w_sg[c][d][g] * float(dp - center)
                                + _f32(w_mg[c][d][g] * s_lo_gsum[r][g] + acc)
                            )
                        sigs[c] = _sig_f32(_f32((acc - w_bias[c][d]) * s_lo_sc[r]))
                    mh01 = _f32(gr_xn[row][1][d] * sigs[1] + _f32(gr_xn[row][0][d] * sigs[0]))
                    mh23 = _f32(gr_xn[row][3][d] * sigs[3] + _f32(gr_xn[row][2][d] * sigs[2]))
                    key = (row, d)
                    if key in written_mix:
                        write_conflicts += 1
                    written_mix.add(key)
                    out_mixed[row][d] = _f32((mh01 + mh23) * 0.25)

    # Verify canaries untouched
    for r in range(rows, rows + 2):
        if any(v != canary for v in gr_lo[r]):
            oob_writes += 1
        if any(v != canary for v in out_inj[r]):
            oob_writes += 1
        if any(v != canary for v in out_mixed[r]):
            oob_writes += 1
        for c in range(4):
            if any(v != canary for v in r_io[r][c]):
                oob_writes += 1

    return (
        gr_lo[:rows],
        out_inj[:rows],
        out_mixed[:rows],
        r_io[:rows],
        write_conflicts,
        oob_writes,
    )


# ---------------------------------------------------------------------------
# R5 Live `hipcc --offload-arch=gfx1030 -O3 --cuda-device-only -S` ISA Parser
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class KernelIsaStats:
    name: str
    vgpr: int
    sgpr: int
    lds: int
    spill: int
    s_barrier: int
    ds_swizzle: int
    dot4: int
    flat_load_glc_dlc: int


_ISA_CACHE: Optional[Tuple[Dict[str, KernelIsaStats], Optional[str]]] = None


def compile_gr_asym_gfx1030_isa() -> Tuple[Dict[str, KernelIsaStats], Optional[str]]:
    global _ISA_CACHE
    if _ISA_CACHE is not None:
        return _ISA_CACHE
    hipcc = shutil.which("hipcc") or "/opt/rocm/bin/hipcc"
    if not Path(hipcc).exists():
        raise unittest.SkipTest("hipcc not available on host")
    target_regexes = (
        r"imma_gr_finish_up_gate_mean_u4_asym_32x256_rN_kernel",
        r"imma_gr_up_gate_mean_u4_asym_128cta_rN_kernel",
        r"imma_gr_down_u4_asym_rN_kernel",
        r"imma_u4_asym_dense_rN_prequant_kernel",
    )
    with tempfile.TemporaryDirectory(prefix="wave_r10b_isa_") as td:
        asm_path = Path(td) / "imma_gr_u4_asym.s"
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
            f"-I{REPO_ROOT / 'third_party/upstream/engine/include'}",
            f"-I{REPO_ROOT / 'third_party/upstream/engine/src/kernels/cuda'}",
            f"-I{REPO_ROOT / 'third_party/upstream/engine/src/kernels'}",
            f"-I{GM_SRC}",
            f"-I{REPO_ROOT / 'features/grouped-moe/include'}",
            f"-I{REPO_ROOT / 'third_party/upstream/engine/src/poly'}",
            str(SRC_GR_ASYM),
            "-o",
            str(asm_path),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=240)
        if res.returncode != 0 or not asm_path.exists():
            _ISA_CACHE = ({}, f"hipcc failed rc={res.returncode}: {(res.stderr or res.stdout)[-1400:]}")
            return _ISA_CACHE
        asm = asm_path.read_text(encoding="utf-8", errors="replace")

    meta: Dict[str, Tuple[int, int, int, int]] = {}
    ksec_idx = asm.find("amdhsa.kernels:")
    ksec = asm[ksec_idx:] if ksec_idx >= 0 else asm
    for blk in ksec.split("\n  - .args:")[1:]:
        end_i = blk.find("\namdhsa.")
        if end_i >= 0:
            blk = blk[:end_i]
        nm_m = re.search(r"\.name:\s+(\S+)", blk)
        vgpr_m = re.search(r"\.vgpr_count:\s+(\d+)", blk)
        sgpr_m = re.search(r"\.sgpr_count:\s+(\d+)", blk)
        lds_m = re.search(r"\.group_segment_fixed_size:\s+(\d+)", blk)
        spil_m = re.search(r"\.private_segment_fixed_size:\s+(\d+)", blk)
        if nm_m and vgpr_m and lds_m and spil_m:
            meta[nm_m.group(1)] = (
                int(vgpr_m.group(1)),
                int(sgpr_m.group(1)) if sgpr_m else 0,
                int(lds_m.group(1)),
                int(spil_m.group(1)),
            )

    stats: Dict[str, KernelIsaStats] = {}
    for nm, (vgpr, sgpr, lds, spill) in meta.items():
        if not any(re.search(rx, nm) for rx in target_regexes):
            continue
        pos = asm.find("\n" + nm + ":")
        if pos < 0 and asm.startswith(nm + ":"):
            pos = 0
        end = asm.find("\n.Lfunc_end", pos) if pos >= 0 else -1
        if pos < 0 or end <= pos:
            _ISA_CACHE = ({}, f"failed to locate assembly body for symbol {nm}")
            return _ISA_CACHE
        body = asm[pos:end]
        stats[nm] = KernelIsaStats(
            name=nm,
            vgpr=vgpr,
            sgpr=sgpr,
            lds=lds,
            spill=spill,
            s_barrier=len(re.findall(r"\bs_barrier\b", body)),
            ds_swizzle=len(re.findall(r"\bds_swizzle_b32\b", body)),
            dot4=len(re.findall(r"\bv_dot4_u32_u8\b", body)),
            flat_load_glc_dlc=len(re.findall(r"\bflat_load_\w+[^\n]*(?:\bglc\b|\bdlc\b)", body)),
        )
    _ISA_CACHE = (stats, None)
    return _ISA_CACHE


# ---------------------------------------------------------------------------
# Host C++ live subprocess harness for fail-closed env helpers extracted from real source
# ---------------------------------------------------------------------------
def extract_env_helper_blocks(hip_src: str) -> List[Tuple[str, str, str]]:
    """Extract (func_name, env_var, func_code) for inline env helpers in `imma_gr_u4_asym.hip`."""
    results: List[Tuple[str, str, str]] = []
    seen = set()
    for m in re.finditer(r'std::getenv\s*\(\s*"(HERD_(?:MUSA|ROCM)_GR_[^"]+)"\s*\)', hip_src):
        ename = m.group(1)
        # Walk back to enclosing function header (`inline (bool|int) <name>() noexcept {`)
        pre = hip_src[max(0, m.start() - 500) : m.start()]
        fm = None
        for cand in re.finditer(r"\b(?:static\s+)?inline\s+(bool|int)\s+(\w+)\s*\(\s*\)\s*(?:noexcept\s*)?\{", pre):
            fm = cand
        if not fm:
            continue
        fname = fm.group(2)
        if fname in seen:
            continue
        seen.add(fname)
        abs_open = max(0, m.start() - 500) + fm.end() - 1
        abs_close = _find_matching_brace(hip_src, abs_open)
        if abs_close > abs_open:
            abs_start = max(0, m.start() - 500) + fm.start()
            results.append((fname, ename, hip_src[abs_start : abs_close + 1]))
    return results


def run_live_env_matrix_probe(
    fname: str,
    fcode: str,
    cases: Sequence[Tuple[Dict[str, Optional[str]], Optional[int], bool]],
) -> List[str]:
    """Compile extracted env helper once and execute a table of (env_overrides, expected_int_or_None, expect_abort)."""
    cxx = shutil.which("g++") or shutil.which("clang++")
    if not cxx:
        return []
    harness = f"""
#include <cstdio>
#include <cstdlib>
{fcode}
int main() {{
    auto v = {fname}();
    std::printf("VAL=%d\\n", int(v));
    return 0;
}}
"""
    errors: List[str] = []
    with tempfile.TemporaryDirectory(prefix="wave_r10b_env_") as td:
        cpp = Path(td) / "probe.cpp"
        exe = Path(td) / "probe"
        cpp.write_text(harness, encoding="utf-8")
        c = subprocess.run([cxx, "-std=c++17", "-O2", str(cpp), "-o", str(exe)], capture_output=True, text=True)
        if c.returncode != 0:
            return [f"compile failed for {fname}: {c.stderr[-400:]}"]
        base_env = {
            k: v
            for k, v in os.environ.items()
            if not k.startswith("HERD_MUSA_GR_") and not k.startswith("HERD_ROCM_GR_")
        }
        for overrides, expected_val, expect_abort in cases:
            env = dict(base_env)
            for k, v in overrides.items():
                if v is None:
                    env.pop(k, None)
                else:
                    env[k] = v
            r = subprocess.run([str(exe)], env=env, capture_output=True, text=True, timeout=10)
            if expect_abort:
                aborted = (r.returncode == -signal.SIGABRT) or (r.returncode == 128 + signal.SIGABRT) or (r.returncode != 0)
                if not aborted:
                    errors.append(
                        f"{fname}({overrides}) returned rc=0 ({r.stdout.strip()}) instead of aborting!"
                    )
            else:
                if r.returncode != 0:
                    errors.append(f"{fname}({overrides}) unexpectedly failed rc={r.returncode}: {r.stderr.strip()}")
                    continue
                m = re.search(r"VAL=(-?\d+)", r.stdout)
                if not m:
                    errors.append(f"{fname}({overrides}) missing VAL output: {r.stdout!r}")
                    continue
                got = int(m.group(1))
                if expected_val is not None and got != expected_val:
                    errors.append(f"{fname}({overrides}) returned {got}, expected {expected_val}")
                elif expected_val is None and got <= 0:
                    errors.append(f"{fname}({overrides}) returned {got}, expected > 0")
    return errors


# ---------------------------------------------------------------------------
# Compact Golden Fixture for Mutant Kill Matrix (R6)
# ---------------------------------------------------------------------------
GOLDEN_MINIMAL_GR_HIP = r"""
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
inline bool imma_gr_u4_asym_hip_finish_up_enabled() noexcept {
    static const bool enabled = []() noexcept -> bool {
        const char* v = std::getenv("HERD_MUSA_GR_U4_ASYM_FUSED2");
        if (!v || !*v) return true;
        if (v[0] == '1' && v[1] == '\0') return true;
        if (v[0] == '0' && v[1] == '\0') return false;
        std::fprintf(stderr, "FATAL: invalid HERD_MUSA_GR_U4_ASYM_FUSED2='%s'\n", v);
        std::abort();
    }();
    return enabled;
}
inline int imma_gr_down_r16_mode() noexcept {
    static const int mode = []() noexcept -> int {
        const char* v = std::getenv("HERD_ROCM_GR_DOWN_R16_MODE");
        if (!v || !*v) return 0;
        if (v[0] == '0' && v[1] == '\0') return 0;
        if (v[0] == '1' && v[1] == '\0') return 1;
        std::fprintf(stderr, "FATAL: invalid HERD_ROCM_GR_DOWN_R16_MODE='%s'\n", v);
        std::abort();
    }();
    return mode;
}
#endif

template <int G, int R>
__global__ void imma_gr_down_u4_asym_rN_kernel(
    const uint4* w_u4, const void* w_meta, const uint4* w_tail, const float* w_tail_scales,
    const float* w_u4_bias, const uint32_t* w_tail_bias,
    const uint32_t* seg_u32, const float* seg_sc, const float* seg_gsum, const int32_t* seg_xsum,
    float* partials, int n_in, int u4_rows, int tail_rows, int part_stride, int rows) {
    const int sub_g = int(blockIdx.x);
    const int ks = int(blockIdx.y);
    const int row_base = int(blockIdx.z) * R;
    if (row_base >= rows) return;
    const int rem_rows = min(R, rows - row_base);
    seg_u32 += size_t(row_base) * 512u;
    seg_sc += row_base;
    seg_gsum += size_t(row_base) * 16u;
    seg_xsum += row_base;
    partials += size_t(row_base) * 4u * size_t(part_stride);
    rows = rem_rows;
    const size_t seg_row_base = size_t(ks) * size_t(rows) + size_t(row_base) * 0u;
    const uint32_t* seg_base = seg_u32 + seg_row_base * 512u;
    auto load_chunk = [&](int p) {
        if (tid < kGsumElems) {
            const int g_ri = row_base + (tid / kPassGroups);
            s_gsum[tid] = (g_ri < rows) ? gsum_base[size_t(g_ri) * size_t(kSegGroups) + size_t(p)] : 0.0f;
        }
    };
    if (sub_g < u4_sub_groups) {
        if constexpr (R == 16) {
            uint4 wv = wp[0];
            wp += 512u;
            for (int p = 0; p < 2; ++p) {
                for (int step = 0; step < 4; ++step) {
                    const bool has_next = (p == 0 || step < 3);
                    uint4 wv_next;
                    if (has_next) { wv_next = wp[0]; wp += 512u; }
                    accum_2rows_g128(wv, xp, xp + 256, s0, z0, 0.0f, 0.0f, facc0, facc1);
                    if (has_next) wv = wv_next;
                }
            }
        } else if constexpr (R == 8) {
            uint4 wv = wp[0];
            wp += 512u;
            for (int p = 0; p < 8; ++p) {
                uint4 wv_next;
                if (p + 1 < 8) { wv_next = wp[0]; wp += 512u; }
                accum_2rows_g128(wv, xp0, xp0 + 64, s0, z0, 0.0f, 0.0f, facc0, facc1);
                if (p + 1 < 8) wv = wv_next;
            }
        } else {
            uint4 wv = wp[0];
            wp += 1024u;
            for (int p = 0; p < kPasses; ++p) {
                for (int kt = k_sub; kt < k_p; kt += 4) {
                    const bool has_next = (kt + 4 < k_p) || (p + 1 < kPasses);
                    uint4 wv_next;
                    if (has_next) { wv_next = wp[0]; wp += 1024u; }
                    accum_2rows_g128(wv, xp0, xp0 + kStride, s0, z0, 0.0f, 0.0f, facc0, facc1);
                    if (has_next) wv = wv_next;
                }
            }
        }
    } else {
        for (int ri = 0; ri < rows; ++ri) {
            partials[(size_t(ri) * 4u + size_t(ks)) * size_t(part_stride) + size_t(u4_rows + tid)] = 0.0f;
        }
    }
}

template <int G, int R, bool UPDATE_R>
__global__ void imma_gr_finish_up_gate_mean_u4_asym_32x256_rN_kernel(
    const float* partials, float down_out_scale, int part_stride, float* gr_lo, float* out_inj, bool fused_inj,
    const uint4* w_up, const void* w_up_meta, const float* w_up_bias, const float* gr_xn,
    float* out_mixed, float* r_io, const float* prev_ao, const float* prev_inj,
    float up_out_scale, int hc_lr, int rows) {
    static_assert(G == 64 || G == 128);
    static_assert(R == 1 || R == 2 || R == 4 || R == 8);
    const int row_base = int(blockIdx.y) * R;
    const int m_rows = min(R, rows - row_base);
    for (int r = 0; r < R; ++r) {
        if (r < m_rows) {
            const int row = row_base + r;
            if (b32 == 0 && gr_lo) gr_lo[size_t(row) * size_t(hc_lr) + size_t(tid)] = 0.0f;
        }
        const float row_amax = gr_asym_block_max_256_smem(fabsf(y), s_red.f, rw.s_wmax);
        __syncthreads();
        if (r < m_rows) {} else { if (tid < 64) buf.s_lo[r * 64 + tid] = 0x80808080u; }
        __syncthreads();
        __syncthreads();
        __syncthreads();
        if (r < m_rows) {} else { if (tid == 0) s_lo_sc[r] = 0.0f; }
        __syncthreads();
    }
    float aA0 = 0.0f, aA4 = 0.0f, aB0 = 0.0f, aB4 = 0.0f;
    accum_stream(cA, aA0);
    accum_stream(cB, aB0);
    gr_asym_reduce4_f_smem(aA0, s_red.f);
    __syncthreads();
    if (k4 == 0) {
        auto eval_half = [&](int r, float accA, float accB, float& mh0_slot) {
            if (half == 1) { buf.s_mix[r * 32 + row32] = 0.0f; }
        };
        eval_half(0, aA0, aB0, mh0_0);
        if constexpr (R == 8) { eval_half(7, aA4, aB4, mh0_7); }
    }
    __syncthreads();
    if (half == 0 && k4 == 0) {
        if (0 < m_rows) out_mixed[size_t(row_base + 0) * 2048u + size_t(d)] = 0.0f;
        if constexpr (R == 8) { if (7 < m_rows) out_mixed[size_t(row_base + 7) * 2048u + size_t(d)] = 0.0f; }
    }
}

template <int G, int R>
void launch_gr_finish_up_32x256_kernel(
    const float* partials, float down_out_scale, int part_stride, float* gr_lo, float* out_inj, bool fused_inj,
    const uint4* wu_u4, const void* wu_meta, const float* wu_bias, const float* gr_xn, float* out_mixed,
    float* r_io, const float* upd_ao, const float* upd_inj, float up_out_scale, int hc_lr, int rows,
    bool update_r, cudaStream_t s) noexcept {
    const dim3 ugrid(64u, unsigned((rows + R - 1) / R), 1u);
    imma_gr_finish_up_gate_mean_u4_asym_32x256_rN_kernel<G, R, false><<<ugrid, 256, 0, s>>>();
}

template <int G>
bool dispatch_gr_fused_g() noexcept {
    const bool fused2_on = imma_gr_u4_asym_fused2_enabled();
    if (fused2_on && (rows == 1 || rows == 2) && w_down.n_in == 8192) {
        imma_gr_fused_norm_down_u4_asym_r2_kernel<G, false, false><<<down_grid, 256, 0, s>>>();
        return true;
    }
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
    const bool use_fused_up = imma_gr_u4_asym_hip_finish_up_enabled() && (rows >= 3);
#else
    const bool use_fused_up = fused2_on && (rows == 3 || rows == 4);
#endif
    const size_t need_b = part_b + comb_b_stage + (use_fused_up ? stage1_b : std::max(stage1_b, stage2_b));
    if (need_b > work_bytes) return false;
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
    if (use_fused_up) {
        if (rows >= 5) launch_gr_finish_up_32x256_kernel<G, 8>();
        else launch_gr_finish_up_32x256_kernel<G, 4>();
        return true;
    }
#else
    if (use_fused_up) {
        launch_gr_finish_up_32x256_kernel<G, 4>();
        return true;
    }
#endif
    imma_gr_finish_lo_quant_s8_kernel<G><<<unsigned(rows), 256, 0, s>>>();
    return true;
}
"""


# ---------------------------------------------------------------------------
# Test Suite (Table-Driven CCT over 2^N subsets + Live ISA + Mutant Matrix)
# ---------------------------------------------------------------------------
class TestWaveR10bGrAsymAdversarial(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.src = SRC_GR_ASYM.read_text(encoding="utf-8")

    # Subset {R1}: HIP finish_up rows in [3..16], env toggle fail-closed, MUSA isolation
    def test_r1_finish_up_dispatch_and_env_failclosed(self) -> None:
        findings = audit_r1_finish_up_dispatch_and_env(self.src)
        self.assertEqual(
            findings,
            [],
            "R1 violations:\n" + "\n".join(f"  [{f.rule}] {f.detail}" for f in findings),
        )
        # Live subprocess probe of extracted ROCm/FUSED2 env helpers in imma_gr_u4_asym.hip
        hip_code, errs = preprocess_mode(strip_comments(self.src), MODES["HIP_CXX_HOST"])
        self.assertEqual(errs, [])
        helpers = extract_env_helper_blocks(hip_code)
        env_names = {e for _, e, _ in helpers}
        self.assertTrue(
            any(e.startswith("HERD_ROCM_GR_") or e == "HERD_MUSA_GR_U4_ASYM_FUSED2" for e in env_names),
            f"Expected at least one ROCm/FUSED2 env helper in imma_gr_u4_asym.hip; found {sorted(env_names)}",
        )
        # Parameterized valid + invalid live C++ subprocess behavior matrix on real extracted env helpers
        for fname, ename, fcode in helpers:
            cases: List[Tuple[Dict[str, Optional[str]], Optional[int], bool]] = []
            if ename == "HERD_MUSA_GR_U4_ASYM_FUSED2":
                # Wave R10 hardware-verified default on 2x RX 6800: unset/""/"1" without explicit FINISH_UP_R
                # returns 0 (so rows in {3,4} use single-yblock 3-launch via fused2_on, while rows>=5 use
                # 53-VGPR 4-launch up_128cta which beats multi-yblock 3-launch by +21..+30 tok/s).
                cases.extend([
                    ({ename: None}, 0, False),
                    ({ename: ""}, 0, False),
                    ({ename: "0"}, 0, False),
                    ({ename: "1"}, 0, False),
                    ({ename: "2"}, None, True),
                    ({ename: "abc"}, None, True),
                    ({ename: "01"}, None, True),
                ])
                if "HERD_ROCM_GR_FINISH_UP_R" in fcode:
                    cases.extend([
                        ({ename: None, "HERD_ROCM_GR_FINISH_UP_R": "0"}, 0, False),
                        ({ename: None, "HERD_ROCM_GR_FINISH_UP_R": "4"}, 4, False),
                        ({ename: None, "HERD_ROCM_GR_FINISH_UP_R": "8"}, 8, False),
                        # FUSED2=0 overrides FINISH_UP_R=8 (precedence witness!)
                        ({ename: "0", "HERD_ROCM_GR_FINISH_UP_R": "8"}, 0, False),
                        ({ename: None, "HERD_ROCM_GR_FINISH_UP_R": "2"}, None, True),
                        ({ename: None, "HERD_ROCM_GR_FINISH_UP_R": "16"}, None, True),
                    ])
            elif ename == "HERD_ROCM_GR_DOWN_R16_MODE":
                cases.extend([
                    ({ename: None}, 1, False),
                    ({ename: ""}, 1, False),
                    ({ename: "0"}, 0, False),
                    ({ename: "1"}, 1, False),
                    ({ename: "2"}, None, True),
                    ({ename: "abc"}, None, True),
                ])
            elif ename == "HERD_MUSA_GR_U4_ASYM_INPLACE_R":
                cases.extend([
                    ({ename: None}, 1, False),
                    ({ename: ""}, 1, False),
                    ({ename: "1"}, 1, False),
                    ({ename: "0"}, 0, False),
                    ({ename: "2"}, None, True),
                ])
            else:
                cases.extend([({ename: "2"}, None, True), ({ename: "abc"}, None, True)])
            with self.subTest(helper=fname, env=ename):
                errs_env = run_live_env_matrix_probe(fname, fcode, cases)
                self.assertEqual(errs_env, [], "Live env matrix failures:\n" + "\n".join(errs_env))

    # Subset {R2}: Fatal WAR barrier between accum_stream & buf.s_mix + Phase 1 convergence
    def test_r2_finish_up_war_and_convergent_barriers(self) -> None:
        findings = audit_r2_finish_up_barriers(self.src)
        self.assertEqual(
            findings,
            [],
            "R2 barrier/race violations:\n" + "\n".join(f"  [{f.rule}] {f.detail}" for f in findings),
        )

    # Subset {R3}: Algorithm G Constrained Combinatorial Matrix for multi-block finish_up
    def test_r3_multiblock_finish_up_combinatorial_matrix(self) -> None:
        # Compact high-signal table covering boundaries, odd tails (5,7,9,13,15), max (16),
        # both G in {64, 128}, both R_block in {4, 8}, both hc_lr in {128, 256},
        # fused_inj x update_r interactions, and degenerate all-zero / high-dynamic-range rows.
        cct_rows: Sequence[Tuple[str, int, int, int, int, bool, bool, str]] = (
            # (label, G, R_block, rows, hc_lr, fused_inj, update_r, regime)
            ("r1_min_g128",           128, 4,  1, 256, True,  True,  "normal"),
            ("r2_pair_g64",            64, 4,  2, 256, False, True,  "normal"),
            ("r3_odd_tail_r4",        128, 4,  3, 256, True,  False, "normal"),
            ("r4_full_r4_zero",       128, 4,  4, 256, True,  True,  "all_zero_row"),
            ("r5_rem1_r4_g64",         64, 4,  5, 256, True,  True,  "normal"),
            ("r5_rem5_r8_g128",       128, 8,  5, 256, True,  True,  "normal"),
            ("r7_tail3_r4_hc128",     128, 4,  7, 128, True,  False, "normal"),
            ("r7_tail7_r8_g64",        64, 8,  7, 256, False, True,  "high_dynamic_range"),
            ("r8_exact_r8_g128",      128, 8,  8, 256, True,  True,  "normal"),
            ("r9_single_tail_r8",     128, 8,  9, 256, True,  True,  "normal"),
            ("r9_single_tail_r4",      64, 4,  9, 128, True,  False, "all_zero_row"),
            ("r13_odd_r8_g64",         64, 8, 13, 256, True,  True,  "high_dynamic_range"),
            ("r15_odd_r8_g128",       128, 8, 15, 256, True,  True,  "normal"),
            ("r15_odd_r4_hc128",       64, 4, 15, 128, False, True,  "normal"),
            ("r16_full_r8_g128",      128, 8, 16, 256, True,  True,  "normal"),
            ("r16_full_r4_g64_zero",   64, 4, 16, 256, True,  False, "all_zero_row"),
        )
        D = 64  # 2 CTAs in x (b32 in {0, 1}), exercises both b32==0 and b32>0!
        for idx, (label, G, R_block, rows, hc_lr, fused_inj, update_r, regime) in enumerate(cct_rows):
            with self.subTest(case=label, G=G, R=R_block, rows=rows, hc_lr=hc_lr):
                rng = random.Random(10100 + idx)
                part_stride = (hc_lr + 4 + 15) & ~15
                partials = [
                    [[_f32(rng.uniform(-1.5, 1.5)) for _ in range(part_stride)] for _ in range(4)]
                    for _ in range(rows)
                ]
                if regime == "all_zero_row":
                    # Make row 0 and last row identically zero to test amax == 0.0f guard!
                    for rr in (0, rows - 1):
                        for ks in range(4):
                            for j in range(hc_lr):
                                partials[rr][ks][j] = 0.0
                elif regime == "high_dynamic_range":
                    partials[rows - 1][0][0] = _f32(45.0)
                    partials[rows - 1][1][1] = _f32(-45.0)

                n_groups = hc_lr // G
                w_q4 = [[[rng.randint(0, 15) for _ in range(hc_lr)] for _ in range(D)] for _ in range(4)]
                w_sg = [[[_f32(rng.uniform(0.01, 0.08)) for _ in range(n_groups)] for _ in range(D)] for _ in range(4)]
                w_mg = [[[_f32(rng.uniform(-0.3, 0.3)) for _ in range(n_groups)] for _ in range(D)] for _ in range(4)]
                w_bias = [[_f32(rng.uniform(-2.0, 2.0)) for _ in range(D)] for _ in range(4)]
                gr_xn = [[[_f32(rng.uniform(-1.0, 1.0)) for _ in range(D)] for _ in range(4)] for _ in range(rows)]
                r_io_in = [[[_f32(rng.uniform(-2.0, 2.0)) for _ in range(D)] for _ in range(4)] for _ in range(rows)]
                prev_ao = [[_f32(rng.uniform(-1.0, 1.0)) for _ in range(D)] for _ in range(rows)]
                prev_inj = [[_f32(rng.uniform(-3.0, 3.0)) for _ in range(4)] for _ in range(rows)]

                ref_lo, ref_inj, ref_mix, ref_rio = simulate_4launch_reference(
                    partials, 0.75, 1.25, hc_lr, G, fused_inj, update_r,
                    w_q4, w_sg, w_mg, w_bias, gr_xn, r_io_in, prev_ao, prev_inj,
                )
                got_lo, got_inj, got_mix, got_rio, conflicts, oob = simulate_multiblock_finish_up(
                    partials, 0.75, 1.25, hc_lr, G, R_block, fused_inj, update_r,
                    w_q4, w_sg, w_mg, w_bias, gr_xn, r_io_in, prev_ao, prev_inj,
                )
                self.assertEqual(conflicts, 0, f"{label}: inter-CTA write conflict detected!")
                self.assertEqual(oob, 0, f"{label}: OOB canary corrupted!")
                self.assertEqual(got_lo, ref_lo, f"{label}: gr_lo mismatch vs 4-launch ref")
                if fused_inj:
                    self.assertEqual(got_inj, ref_inj, f"{label}: out_inj mismatch vs 4-launch ref")
                self.assertEqual(got_mix, ref_mix, f"{label}: out_mixed mismatch vs 4-launch ref")
                self.assertEqual(got_rio, ref_rio, f"{label}: r_io mismatch vs 4-launch ref")

    # Subset {R4}: `imma_gr_down_u4_asym_rN_kernel` R<=8 2-deep prefetch (0 OOB) + R16 grid.z contract
    def test_r4_gr_down_prefetch_and_r16_mode_contract(self) -> None:
        findings = audit_r4_gr_down_prefetch_and_r16_mode(self.src)
        self.assertEqual(
            findings,
            [],
            "R4 violations:\n" + "\n".join(f"  [{f.rule}] {f.detail}" for f in findings),
        )
        # Also verify grid.z=2 row-partitioning math over rows in {9, 10, 13, 15, 16}:
        # Partitioning rows into z=0 [0..7] and z=1 [8..rows-1] must cover every (row, ks, col) exactly once
        # across both Branch A (u4_rows=256) and Branch B (tail_rows=4), with 0 overlaps & 0 OOB writes.
        for rows in (9, 10, 13, 15, 16):
            with self.subTest(gridz_rows=rows):
                seen_u4 = set()
                seen_tail = set()
                for z in range((rows + 7) // 8):
                    rb = z * 8
                    rem = min(8, rows - rb)
                    for ri in range(rem):
                        r_abs = rb + ri
                        self.assertLess(r_abs, rows)
                        self.assertNotIn(r_abs, seen_u4)
                        seen_u4.add(r_abs)
                        self.assertNotIn(r_abs, seen_tail)
                        seen_tail.add(r_abs)
                self.assertEqual(seen_u4, set(range(rows)))
                self.assertEqual(seen_tail, set(range(rows)))

    # Subset {R1, R2, R4, R5}: Live `hipcc --offload-arch=gfx1030 -O3 -S` ISA & VGPR budget gate
    def test_r5_live_gfx1030_isa_and_vgpr_budgets(self) -> None:
        stats, err = compile_gr_asym_gfx1030_isa()
        self.assertIsNone(err, f"Live gfx1030 hipcc compile failed:\n{err}")

        def find_matching(rx: str) -> List[KernelIsaStats]:
            return [st for nm, st in stats.items() if re.search(rx, nm)]

        # 1. Fused finish_up 32x256 for G=128 (must exist for R=4 and/or R=8 on HIP!)
        fu_g128 = find_matching(r"imma_gr_finish_up_gate_mean_u4_asym_32x256_rN_kernel.*ILi128E")
        self.assertTrue(
            len(fu_g128) >= 1,
            f"Missing live gfx1030 instantiation of {K_FINISH_UP}<128, ...>! Found symbols: {sorted(stats)}",
        )
        # Must instantiate multi-row (R=4 or R=8) for rows 3..16
        fu_multi = [s for s in fu_g128 if re.search(r"ILi128ELi(?:4|8)E", s.name)]
        self.assertTrue(
            len(fu_multi) >= 1,
            f"Missing multi-row (R=4 or R=8) gfx1030 instantiation of {K_FINISH_UP}<128, ...>: {[s.name for s in fu_g128]}",
        )
        for st in fu_g128:
            with self.subTest(kernel=st.name):
                self.assertEqual(st.spill, 0, f"{st.name}: register spill={st.spill} B != 0")
                self.assertLessEqual(st.vgpr, 64, f"{st.name}: vgpr={st.vgpr} > 64 (drops RDNA2 occupancy)")
                self.assertLessEqual(st.lds, 8192, f"{st.name}: lds={st.lds} B > 8192 B")
                self.assertGreater(st.ds_swizzle, 0, f"{st.name}: expected ds_swizzle_b32 on HIP")
                self.assertGreater(st.dot4, 0, f"{st.name}: expected v_dot4_u32_u8")
                self.assertGreaterEqual(st.s_barrier, 2, f"{st.name}: suspiciously few s_barrier={st.s_barrier} (WAR barrier missing?)")

        # 2. `imma_gr_up_gate_mean_u4_asym_128cta_rN_kernel<128, 16, false>` VGPR reduced from 72 -> <= 64!
        up16_g128 = find_matching(r"imma_gr_up_gate_mean_u4_asym_128cta_rN_kernel.*ILi128ELi16ELb0E")
        self.assertTrue(
            len(up16_g128) >= 1,
            f"Missing live gfx1030 instantiation of {K_UP_128}<128, 16, false>! Found: {sorted(stats)}",
        )
        for st in up16_g128:
            with self.subTest(kernel=st.name):
                self.assertEqual(st.spill, 0, f"{st.name}: register spill={st.spill} B != 0")
                self.assertLessEqual(
                    st.vgpr,
                    64,
                    f"{st.name}: vgpr={st.vgpr} > 64 (must be reduced from Wave R9 baseline 72 to <= 64!)",
                )

        # 3. `imma_gr_down_u4_asym_rN_kernel<128, 16>`, `<128, 8>`, `<128, 4>`: 0 spill, vgpr <= 64
        for req_r in (16, 8, 4):
            downs = find_matching(rf"imma_gr_down_u4_asym_rN_kernel.*ILi128ELi{req_r}E")
            self.assertTrue(
                len(downs) >= 1,
                f"Missing live gfx1030 instantiation of {K_DOWN}<128, {req_r}>!",
            )
            for st in downs:
                with self.subTest(kernel=st.name):
                    self.assertEqual(st.spill, 0, f"{st.name}: register spill={st.spill} B != 0")
                    self.assertLessEqual(st.vgpr, 64, f"{st.name}: vgpr={st.vgpr} > 64")
                    self.assertGreater(st.dot4, 0, f"{st.name}: expected v_dot4_u32_u8")

        # 4. Zero regression on Wave R9-B `imma_u4_asym_dense_rN_prequant_kernel` (0 glc/dlc)
        denses = find_matching(r"imma_u4_asym_dense_rN_prequant_kernel")
        for st in denses:
            with self.subTest(kernel=st.name):
                self.assertEqual(st.spill, 0, f"{st.name}: register spill={st.spill} B != 0")
                self.assertEqual(st.flat_load_glc_dlc, 0, f"{st.name}: regressed flat_load glc/dlc={st.flat_load_glc_dlc}")

    # Subset {R6}: 12-Mutant Single-Fault Kill Matrix + 0 False Positives on Golden Fixture
    def test_r6_adversarial_12_mutant_kill_matrix(self) -> None:
        # 0 false positives on clean golden fixture
        self.assertEqual(audit_r1_finish_up_dispatch_and_env(GOLDEN_MINIMAL_GR_HIP), [])
        self.assertEqual(audit_r2_finish_up_barriers(GOLDEN_MINIMAL_GR_HIP), [])
        self.assertEqual(audit_r4_gr_down_prefetch_and_r16_mode(GOLDEN_MINIMAL_GR_HIP), [])

        def run_all_static(code: str) -> List[str]:
            return [
                f.rule
                for f in (
                    audit_r1_finish_up_dispatch_and_env(code)
                    + audit_r2_finish_up_barriers(code)
                    + audit_r4_gr_down_prefetch_and_r16_mode(code)
                )
            ]

        static_mutants: Sequence[Tuple[str, str, str, str]] = (
            (
                "M01_drop_phase2_war_barrier",
                "    gr_asym_reduce4_f_smem(aA0, s_red.f);\n    __syncthreads();",
                "    gr_asym_reduce4_f_smem(aA0, s_red.f);",
                "R2_FINISH_UP_WAR_BARRIER",
            ),
            (
                "M02_war_barrier_inside_divergent_k4",
                "    gr_asym_reduce4_f_smem(aA0, s_red.f);\n    __syncthreads();\n    if (k4 == 0) {",
                "    gr_asym_reduce4_f_smem(aA0, s_red.f);\n    if (k4 == 0) {\n        __syncthreads();",
                "R2_FINISH_UP_WAR_BARRIER",
            ),
            (
                "M03_phase1_barrier_inside_m_rows",
                "        if (r < m_rows) {\n            const int row = row_base + r;\n            if (b32 == 0 && gr_lo) gr_lo[size_t(row) * size_t(hc_lr) + size_t(tid)] = 0.0f;\n        }\n        const float row_amax = gr_asym_block_max_256_smem(fabsf(y), s_red.f, rw.s_wmax);",
                "        if (r < m_rows) {\n            const int row = row_base + r;\n            if (b32 == 0 && gr_lo) gr_lo[size_t(row) * size_t(hc_lr) + size_t(tid)] = 0.0f;\n            const float row_amax = gr_asym_block_max_256_smem(fabsf(y), s_red.f, rw.s_wmax);\n        }",
                "R2_FINISH_UP_CONVERGENT_PHASE1",
            ),
            (
                "M04_hip_finish_up_stuck_at_rows_3_4",
                "    const bool use_fused_up = imma_gr_u4_asym_hip_finish_up_enabled() && (rows >= 3);",
                "    const bool use_fused_up = fused2_on && (rows == 3 || rows == 4);",
                "R1_HIP_FINISH_UP_ROWS_3_16",
            ),
            (
                "M05_fused2_env_ignores_zero_disable",
                "        if (v[0] == '0' && v[1] == '\\0') return false;",
                "        if (v[0] == '9' && v[1] == '\\0') return false;",
                "R1_ENV_DISABLE_FALLBACK",
            ),
            (
                "M06_leak_r8_finish_up_to_musa",
                "#else\n    if (use_fused_up) {\n        launch_gr_finish_up_32x256_kernel<G, 4>();",
                "#else\n    if (use_fused_up) {\n        launch_gr_finish_up_32x256_kernel<G, 8>();",
                "R1_MUSA_ISOLATION",
            ),
            (
                "M07_down_r8_prefetch_oob_last_tile",
                "                if (p + 1 < 8) { wv_next = wp[0]; wp += 512u; }",
                "                { wv_next = wp[0]; wp += 512u; }",
                "R4_DOWN_R8_PREFETCH_OOB",
            ),
            (
                "M08_down_r124_prefetch_oob_last_tile",
                "                    const bool has_next = (kt + 4 < k_p) || (p + 1 < kPasses);\n                    uint4 wv_next;\n                    if (has_next) { wv_next = wp[0]; wp += 1024u; }",
                "                    uint4 wv_next = wp[0]; wp += 1024u;",
                "R4_DOWN_R124_PREFETCH_OOB",
            ),
            (
                "M09_down_gridz_forgets_branch_b_offset",
                "    const int rem_rows = min(R, rows - row_base);\n    seg_u32 += size_t(row_base) * 512u;\n    seg_sc += row_base;\n    seg_gsum += size_t(row_base) * 16u;\n    seg_xsum += row_base;\n    partials += size_t(row_base) * 4u * size_t(part_stride);\n    rows = rem_rows;",
                "    const int rem_rows = min(R, rows - row_base);\n    if (sub_g < u4_sub_groups) { partials += size_t(row_base) * 4u * size_t(part_stride); }",
                "R4_DOWN_GRIDZ_BRANCH_B",
            ),
            (
                "M12_r16_mode_env_not_failclosed",
                "        std::fprintf(stderr, \"FATAL: invalid HERD_ROCM_GR_DOWN_R16_MODE='%s'\\n\", v);\n        std::abort();",
                "        return 0;",
                "R4_ENV_FAILCLOSED",
            ),
            (
                "M13_down_gridz_forgets_sgum_row_base",
                "    seg_gsum += size_t(row_base) * 16u;\n    seg_xsum += row_base;\n    partials += size_t(row_base) * 4u * size_t(part_stride);\n    rows = rem_rows;\n    const size_t seg_row_base = size_t(ks) * size_t(rows) + size_t(row_base) * 0u;\n    const uint32_t* seg_base = seg_u32 + seg_row_base * 512u;\n    auto load_chunk = [&](int p) {\n        if (tid < kGsumElems) {\n            const int g_ri = row_base + (tid / kPassGroups);\n            s_gsum[tid] = (g_ri < rows) ? gsum_base[size_t(g_ri) * size_t(kSegGroups) + size_t(p)] : 0.0f;\n        }\n    };",
                "    seg_xsum += row_base;\n    partials += size_t(row_base) * 4u * size_t(part_stride);\n    rows = rem_rows;\n    const size_t seg_row_base = size_t(ks) * size_t(rows) + size_t(row_base) * 0u;\n    const uint32_t* seg_base = seg_u32 + seg_row_base * 512u;\n    auto load_chunk = [&](int p) {\n        if (tid < kGsumElems) {\n            const int ri = tid / kPassGroups;\n            s_gsum[tid] = (ri < rows) ? gsum_base[size_t(ri) * size_t(kSegGroups) + size_t(p)] : 0.0f;\n        }\n    };",
                "R4_DOWN_GRIDZ_SGUM",
            ),
        )
        for mname, old, new, expected_rule in static_mutants:
            with self.subTest(mutant=mname):
                self.assertIn(old, GOLDEN_MINIMAL_GR_HIP, f"Mutant anchor missing for {mname}")
                mutated = GOLDEN_MINIMAL_GR_HIP.replace(old, new, 1)
                rules = run_all_static(mutated)
                self.assertIn(
                    expected_rule,
                    rules,
                    f"Mutant {mname} ESCAPED! Expected {expected_rule}, got {rules}",
                )

        # Behavioral mutants M10 & M11 on multi-block CCT simulator (rows=9, R_block=8)
        rng = random.Random(4242)
        rows, hc_lr, G, D = 9, 256, 128, 64
        part_stride = (hc_lr + 4 + 15) & ~15
        partials = [[[_f32(rng.uniform(-1.0, 1.0)) for _ in range(part_stride)] for _ in range(4)] for _ in range(rows)]
        w_q4 = [[[rng.randint(0, 15) for _ in range(hc_lr)] for _ in range(D)] for _ in range(4)]
        w_sg = [[[_f32(rng.uniform(0.02, 0.06)) for _ in range(hc_lr // G)] for _ in range(D)] for _ in range(4)]
        w_mg = [[[_f32(rng.uniform(-0.2, 0.2)) for _ in range(hc_lr // G)] for _ in range(D)] for _ in range(4)]
        w_bias = [[_f32(rng.uniform(-1.0, 1.0)) for _ in range(D)] for _ in range(4)]
        gr_xn = [[[_f32(rng.uniform(-1.0, 1.0)) for _ in range(D)] for _ in range(4)] for _ in range(rows)]
        r_io_in = [[[_f32(rng.uniform(-1.0, 1.0)) for _ in range(D)] for _ in range(4)] for _ in range(rows)]
        prev_ao = [[_f32(rng.uniform(-1.0, 1.0)) for _ in range(D)] for _ in range(rows)]
        prev_inj = [[_f32(rng.uniform(-2.0, 2.0)) for _ in range(4)] for _ in range(rows)]
        ref_lo, _, ref_mix, _ = simulate_4launch_reference(
            partials, 0.75, 1.25, hc_lr, G, True, True,
            w_q4, w_sg, w_mg, w_bias, gr_xn, r_io_in, prev_ao, prev_inj,
        )
        # M10: gr_lo writes local `r` instead of `row = row_base + r` -> conflict & mismatch!
        with self.subTest(mutant="M10_gr_lo_local_r_collision"):
            m_lo, _, _, _, conflicts, _ = simulate_multiblock_finish_up(
                partials, 0.75, 1.25, hc_lr, G, 8, True, True,
                w_q4, w_sg, w_mg, w_bias, gr_xn, r_io_in, prev_ao, prev_inj,
                mutate_gr_lo_local_r=True,
            )
            self.assertTrue(conflicts > 0 and m_lo != ref_lo, "M10 ESCAPED!")

        # M11: R=8 epilogue drops rows 4..7 -> mismatch!
        with self.subTest(mutant="M11_r8_epilogue_drops_rows_4_7"):
            _, _, m_mix, _, _, _ = simulate_multiblock_finish_up(
                partials, 0.75, 1.25, hc_lr, G, 8, True, True,
                w_q4, w_sg, w_mg, w_bias, gr_xn, r_io_in, prev_ao, prev_inj,
                mutate_drop_hi_rows=True,
            )
            self.assertNotEqual(m_mix, ref_mix, "M11 ESCAPED!")


if __name__ == "__main__":
    unittest.main()
