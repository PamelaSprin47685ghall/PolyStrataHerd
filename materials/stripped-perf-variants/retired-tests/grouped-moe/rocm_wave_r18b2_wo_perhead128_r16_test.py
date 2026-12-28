#!/usr/bin/env python3
"""Adversarial TDD RED acceptance test suite for ROCm Wave R18-B2:
Grouped-MoE U4 `wo` PerHead128 (`rows <= 16`) consumer + `HERD_ROCM_WO_PERHEAD128` fail-closed toggle.

Ordered Requirement Set (N = 5, precedence preserved; Algorithm G + CCT table-driven):
  R1_ENV_FAILCLOSED_4MODE_AND_SEAMS_WIRING
    - 4-mode preprocessor hygiene on seams.cpp (HIP_CXX_HOST / MUSA_CXX_HOST), 0 imbalance.
    - HIP-only `rocm_parse_wo_perhead128_env_value` / `rocm_wo_perhead128_enabled` (0 leak to MUSA),
      live g++ 10-coord probe: unset/""/"1" -> true, "0" -> false, invalid -> stderr + SIGABRT,
      and pre-checked in `register_seams()`.
    - `herd_imma_can_perhead128_wo`, `herd_imma_arm_pending_perhead128`, and `lin_raw`
      `g_pending_ph128` consumption relax to `rows <= 16` on HIP while preserving `rows <= 8`
      unchanged on MUSA; HIP `herd_imma_can_perhead128_wo` checks `rocm_wo_perhead128_enabled()`
      and strictly rejects U8 / U3 / smooth / asym weights (protecting Draft blk.40).
  R2_HIP_FW_PERHEAD128_KERNEL_AND_DISPATCH
    - 4-mode preprocessor hygiene on imma_u4_experts.hip (HIP_DEVICE / HIP_CXX_HOST /
      MUSA_DEVICE / MUSA_CXX_HOST), 0 imbalance.
    - HIP-only `imma_u4_c64_fw_perhead128_rN_kernel<THREADS, R, SX_STRIDE>` (0 leak to MUSA):
      __launch_bounds__(128, >=4), single uint32_t smem[R * SX_STRIDE] <= 16,384 B (forbids
      putting h_scale / h_bias into __shared__), `#pragma unroll 1` on kt loop, `wsu_g << 7`,
      `h_bias` strictly guarded by `k4 == 0`, 4-lane shuffle reduction, `k4 == 0 && row < logical_n_out`
      and `ri < rows` output guards, 0 rcpf / asm memory clobber.
    - `imma_u4_dense_decode_perhead128` relaxes `px.rows <= 16` on HIP and dispatches `n_in == 2048`
      (`rows in [9..16]`) to `imma_u4_c64_fw_perhead128_rN_kernel<128, 8, 512>` with
      `grid=(n_pad/32, (rows+7)/8), block=128`; MUSA preserves `px.rows <= 8` & 256cta only.
  R3_LIVE_128T_CPP20_ASAN_UBSAN_0ULP_ORACLE
    - Verbatim-extracted `imma_u4_c64_fw_perhead128_rN_kernel<128, 8, 512>` executed on a real
      128-thread `std::barrier<>` + Wave32 shuffle simulator under ASan + UBSan across 7 tight-heap
      Algorithm G witnesses: rows in {1, 4, 7, 8, 9, 13, 16}, n_in in {256, 512, 2048},
      logical_n_out in {31, 63, 64, 95, 127, 2048}, mixed head scales (all-zero, extreme +/-,
      5-order-of-magnitude dynamic range, huge h_bias 4x-trap), out_scale != 1.0, output canaries,
      and dual oracle (<= 1 ULP vs lane-exact fmaf reference AND < 1e-4 rel err vs pure math double).
  R4_LIVE_GFX1030_ISA_HARD_GATES
    - Real `/opt/rocm/bin/hipcc -O3 -std=c++20 --offload-arch=gfx1030 --cuda-device-only -S` on
      imma_u4_experts.hip verifying `imma_u4_c64_fw_perhead128_rN_kernel<128, 8, 512>`:
      `vgpr <= 64`, `spill_v == 0`, `spill_s == 0`, `priv == 0`, `lds == 16384`, `flat_all == 0`,
      `s_barrier == 1`, `v_dot4_u32_u8 >= 16`, `v_rcp_f32 <= v_div_fixup_f32`.
  R5_ADVERSARIAL_15_MUTANT_KILL_MATRIX
    - 0 false positives on self-contained Clean Golden baseline (static + live env + live 128T).
    - 15/15 verified non-noop single-fault mutants killed (11 static/env + 4 live 128T ASan+UBSan).
"""

from __future__ import annotations

import os
import re
import shutil
import signal
import subprocess
import tempfile
import threading
import unittest
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[3]
SRC_U4 = ROOT / "features" / "grouped-moe" / "src" / "imma_u4_experts.hip"
SRC_U4_HPP = ROOT / "features" / "grouped-moe" / "src" / "imma_u4_experts.hpp"
SRC_SEAMS = ROOT / "features" / "grouped-moe" / "src" / "seams.cpp"
HIP_COMPAT = ROOT / "third_party" / "upstream" / "engine" / "include" / "strata" / "hip_compat"

K_FW_PH128 = "imma_u4_c64_fw_perhead128_rN_kernel"
K_256CTA_PH128 = "imma_u4_c64_perhead128_256cta_rN_kernel"
FN_DISPATCH_PH128 = "imma_u4_dense_decode_perhead128"
ENV_NAME = "HERD_ROCM_WO_PERHEAD128"
FN_ENV_PARSE = "rocm_parse_wo_perhead128_env_value"
FN_ENV_ENABLED = "rocm_wo_perhead128_enabled"

PREPROC_MODES: Dict[str, Dict[str, int]] = {
    "HIP_DEVICE": {
        "STRATA_USE_HIP": 1,
        "__HIP_PLATFORM_AMD__": 1,
        "__HIP_DEVICE_COMPILE__": 1,
    },
    "HIP_CXX_HOST": {
        "STRATA_USE_HIP": 1,
        "__HIP_PLATFORM_AMD__": 1,
        "HERD_IMMA_REPACK_ENGINE": 1,
    },
    "MUSA_DEVICE": {
        "__MUSA_BUILD__": 1,
        "__MUSA_ARCH__": 220,
    },
    "MUSA_CXX_HOST": {
        "__MUSA_BUILD__": 1,
        "HERD_IMMA_REPACK_ENGINE": 1,
    },
}

ORDERED_REQUIREMENTS: Tuple[str, ...] = (
    "R1_ENV_FAILCLOSED_4MODE_AND_SEAMS_WIRING",
    "R2_HIP_FW_PERHEAD128_KERNEL_AND_DISPATCH",
    "R3_LIVE_128T_CPP20_ASAN_UBSAN_0ULP_ORACLE",
    "R4_LIVE_GFX1030_ISA_HARD_GATES",
    "R5_ADVERSARIAL_15_MUTANT_KILL_MATRIX",
)

CCT_ROWS: Tuple[Tuple[str, Tuple[str, ...], str, str], ...] = (
    ("W01_R1_ENV_10COORD_4MODE", ("R1",),
     "BuildMode={HIP_CXX_HOST,MUSA_CXX_HOST} x Env={unset,'','1','0',6-invalid} x register_seams",
     "HIP-only fail-closed parser (MUSA 0-leak), 10/10 live g++ probe coords exact, prechecked in register_seams"),
    ("W02_R1_SEAMS_ROWS16_AND_BLK40_GUARD", ("R1",),
     "API={can_ph128,arm_ph128,lin_raw} x BuildMode={HIP,MUSA} x Weight={U4,U8_blk40,U3,asym,smooth} x rows={1,8,9,16,17}",
     "HIP accepts U4 rows<=16 when enabled & rejects U8/U3/asym/smooth/dump/rows>16; MUSA strictly rows<=8"),
    ("W03_R2_KERNEL_AND_DISPATCH_4MODE", ("R2",),
     "BuildMode=4-mode x Kernel=fw_perhead128<128,8,512> x Dispatch=imma_u4_dense_decode_perhead128",
     "HIP-only kernel (MUSA 0-leak), SMEM<=16384B (no h_scale/h_bias in LDS), unroll 1, k4==0 h_bias, HIP rows<=16 / MUSA rows<=8"),
    ("W04_R3_128T_TIGHT_TAIL_AND_HBIAS_TRAP", ("R2", "R3"),
     "128T ASan+UBSan x rows={1,7,8} x n_out={31,64,127} x huge non-zero h_bias 4x trap",
     "<=1 ULP lane-ref & <1e-4 pure double math; catches 4x h_bias bug and OOB row/col access"),
    ("W05_R3_128T_GRIDY2_EXTREME_AND_FULL2048", ("R2", "R3"),
     "128T ASan+UBSan x rows={4,9,13,16} x n_in={512,2048} x n_out={63,64,95,2048} x zero/extreme heads x neg out_scale",
     "Exact grid.y=1 offset, zero-head/impulse-head exactness, 0 ASan OOB on partial tile, canary untouched"),
    ("W06_R4_GFX1030_ISA_HARD_GATES", ("R2", "R4"),
     "hipcc -O3 --offload-arch=gfx1030 -S x imma_u4_c64_fw_perhead128_rN_kernel<128,8,512>",
     "vgpr<=64, spill=0/0, priv=0, lds==16384, flat==0, s_barrier==1, v_dot4_u32_u8>=16, rcp<=div_fixup"),
    ("W07_R5_GOLDEN_AND_15_MUTANT_MATRIX", ("R1", "R2", "R3", "R4", "R5"),
     "Clean self-contained Golden baseline + 15 single-fault static/env/live-128T mutants",
     "0 FP on Golden, 15/15 verified non-noop mutants killed by exact rule / live ASan oracle"),
)

_EXEC_SEM = threading.Semaphore(1)


@dataclass(frozen=True)
class Finding:
    rule: str
    detail: str


@dataclass(frozen=True)
class KernelIsaStats:
    name: str
    vgpr: int
    sgpr: int
    spill_v: int
    spill_s: int
    priv: int
    lds: int
    flat_all: int
    s_barrier: int
    v_dot4_u32_u8: int
    v_rcp_f32: int
    v_div_fixup_f32: int


# ---------------------------------------------------------------------------
# Comment stripper, 4-mode preprocessor, and balanced brace extraction
# ---------------------------------------------------------------------------

def strip_comments(src: str) -> str:
    out: List[str] = []
    i = 0
    n = len(src)
    in_str = False
    in_chr = False
    while i < n:
        ch = src[i]
        nxt = src[i + 1] if i + 1 < n else ""
        if in_str:
            out.append(ch)
            if ch == "\\" and i + 1 < n:
                out.append(nxt)
                i += 2
                continue
            if ch == '"':
                in_str = False
            i += 1
            continue
        if in_chr:
            out.append(ch)
            if ch == "\\" and i + 1 < n:
                out.append(nxt)
                i += 2
                continue
            if ch == "'":
                in_chr = False
            i += 1
            continue
        if ch == '"':
            in_str = True
            out.append(ch)
            i += 1
            continue
        if ch == "'":
            in_chr = True
            out.append(ch)
            i += 1
            continue
        if ch == "/" and nxt == "/":
            i += 2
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
        out.append(ch)
        i += 1
    return "".join(out)


def _eval_pp_expr(expr: str, macros: Dict[str, int]) -> int:
    expr = re.sub(r"//.*", "", expr).strip()
    expr = re.sub(
        r"\bdefined\s*\(\s*([A-Za-z_]\w*)\s*\)",
        lambda m: "1" if m.group(1) in macros else "0",
        expr,
    )
    expr = re.sub(
        r"\bdefined\s+([A-Za-z_]\w*)",
        lambda m: "1" if m.group(1) in macros else "0",
        expr,
    )
    expr = re.sub(
        r"\b([A-Za-z_]\w*)\b",
        lambda m: str(macros.get(m.group(1), 0)),
        expr,
    )
    expr = expr.replace("&&", " and ").replace("||", " or ")
    expr = re.sub(r"!(?!=)", " not ", expr)
    try:
        return 1 if eval(expr, {"__builtins__": {}}, {}) else 0
    except Exception:
        return 0


def preprocess_conditional_view(src: str, macros: Dict[str, int]) -> Tuple[str, int]:
    """Evaluate #if/#ifdef/#ifndef/#elif/#else/#endif preserving line count.
    Returns (filtered_source, stack_imbalance)."""
    lines = src.splitlines(keepends=True)
    out: List[str] = []
    # stack frames: [parent_active, branch_active, any_branch_taken]
    stack: List[List[bool]] = []
    imbalance = 0

    for line in lines:
        s = line.lstrip()
        if not s.startswith("#"):
            active = all(f[1] for f in stack)
            out.append(line if active else "\n")
            continue

        m = re.match(r"#\s*(ifdef|ifndef|if|elif|else|endif)\b(.*)", s)
        if not m:
            active = all(f[1] for f in stack)
            out.append(line if active else "\n")
            continue

        kw, rest = m.group(1), m.group(2).strip()
        parent_active = all(f[1] for f in stack)

        if kw == "ifdef":
            tok = rest.split()[0] if rest.split() else ""
            cond = tok in macros
            stack.append([parent_active, parent_active and cond, cond])
        elif kw == "ifndef":
            tok = rest.split()[0] if rest.split() else ""
            cond = tok not in macros
            stack.append([parent_active, parent_active and cond, cond])
        elif kw == "if":
            cond = bool(_eval_pp_expr(rest, macros))
            stack.append([parent_active, parent_active and cond, cond])
        elif kw == "elif":
            if not stack:
                imbalance += 1
            else:
                p_act, _, taken = stack[-1]
                cond = (not taken) and bool(_eval_pp_expr(rest, macros))
                stack[-1] = [p_act, p_act and cond, taken or cond]
        elif kw == "else":
            if not stack:
                imbalance += 1
            else:
                p_act, _, taken = stack[-1]
                stack[-1] = [p_act, p_act and (not taken), True]
        elif kw == "endif":
            if not stack:
                imbalance += 1
            else:
                stack.pop()
        out.append("\n")

    imbalance += len(stack)
    return "".join(out), imbalance


def extract_function_def(src: str, name: str) -> Optional[str]:
    """Extract full function/template definition (including leading template/qualifiers) with balanced braces."""
    pat = re.compile(rf"\b{re.escape(name)}\s*\(")
    for m in pat.finditer(src):
        # Scan balanced argument list
        p_open = m.end() - 1
        depth = 0
        i = p_open
        n = len(src)
        while i < n:
            if src[i] == "(":
                depth += 1
            elif src[i] == ")":
                depth -= 1
                if depth == 0:
                    i += 1
                    break
            i += 1
        # Skip trailing qualifiers (noexcept, const, etc.) until '{' or ';'
        while i < n and src[i] in " \t\r\n":
            i += 1
        while i < n:
            if src[i] == "{":
                break
            if src[i] == ";":
                i = -1
                break
            # Allow qualifiers like noexcept / const / override / -> type
            m_q = re.match(r"(?:noexcept(?:\s*\([^)]*\))?|const|override|final|->\s*[A-Za-z0-9_:*&<>\s]+?)(?=[\s{;])", src[i:])
            if m_q:
                i += m_q.end()
                while i < n and src[i] in " \t\r\n":
                    i += 1
            else:
                i = -1
                break
        if i < 0 or i >= n or src[i] != "{":
            continue

        # Balanced function body
        b_depth = 0
        j = i
        in_str = False
        in_chr = False
        while j < n:
            ch = src[j]
            if in_str:
                if ch == "\\" and j + 1 < n:
                    j += 2
                    continue
                if ch == '"':
                    in_str = False
            elif in_chr:
                if ch == "\\" and j + 1 < n:
                    j += 2
                    continue
                if ch == "'":
                    in_chr = False
            else:
                if ch == '"':
                    in_str = True
                elif ch == "'":
                    in_chr = True
                elif ch == "{":
                    b_depth += 1
                elif ch == "}":
                    b_depth -= 1
                    if b_depth == 0:
                        j += 1
                        break
            j += 1
        if b_depth != 0:
            continue

        # Walk back up to 12 lines to capture template<...> / __global__ / extern "C" / return type
        line_start = src.rfind("\n", 0, m.start()) + 1
        start = line_start
        for _ in range(12):
            prev_nl = src.rfind("\n", 0, max(0, start - 1))
            cand_start = prev_nl + 1 if prev_nl >= 0 else 0
            seg = src[cand_start:start].strip()
            if not seg:
                break
            if seg.endswith(";") or seg.endswith("}") or seg.startswith("#"):
                break
            start = cand_start
            if seg.startswith("template") or seg.startswith('extern "C"'):
                break
        return src[start:j]
    return None


def extract_balanced_block_after(src: str, pattern: str) -> Optional[str]:
    m = re.search(pattern, src)
    if not m:
        return None
    brace = src.find("{", m.end() - 1)
    if brace < 0:
        return None
    depth = 0
    i = brace
    n = len(src)
    while i < n:
        ch = src[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return src[m.start() : i + 1]
        i += 1
    return None


# ---------------------------------------------------------------------------
# R1 Audit: seams.cpp 4-mode isolation, fail-closed env, rows<=16 & blk.40 guard
# ---------------------------------------------------------------------------

def audit_r1_seams(seams_src: str) -> List[Finding]:
    findings: List[Finding] = []
    clean = strip_comments(seams_src)

    views: Dict[str, str] = {}
    for mode in ("HIP_CXX_HOST", "MUSA_CXX_HOST"):
        v, imb = preprocess_conditional_view(clean, PREPROC_MODES[mode])
        if imb != 0:
            findings.append(Finding("R1_SEAMS_PREPROC_IMBALANCE", f"{mode} imbalance={imb}"))
        views[mode] = v

    hip_v = views["HIP_CXX_HOST"]
    musa_v = views["MUSA_CXX_HOST"]

    # 1. Fail-closed env parser & enabled helper strictly HIP-only (0 leak to MUSA)
    for fn in (FN_ENV_PARSE, FN_ENV_ENABLED):
        if not extract_function_def(hip_v, fn):
            findings.append(Finding("R1_ENV_FN_MISSING_HIP", f"{fn} missing in HIP_CXX_HOST"))
        if fn in musa_v:
            findings.append(Finding("R1_ENV_LEAK_MUSA", f"{fn} leaked into MUSA_CXX_HOST"))
    if ENV_NAME in musa_v:
        findings.append(Finding("R1_ENV_LEAK_MUSA", f"{ENV_NAME} leaked into MUSA_CXX_HOST"))

    parse_def = extract_function_def(hip_v, FN_ENV_PARSE)
    if parse_def:
        if ENV_NAME not in parse_def:
            findings.append(Finding("R1_ENV_NAME_MISSING", f"{FN_ENV_PARSE} must log {ENV_NAME} on invalid value"))
        if "abort(" not in parse_def:
            findings.append(Finding("R1_ENV_NO_ABORT", f"{FN_ENV_PARSE} must call std::abort() on invalid value"))

    # 2. register_seams() pre-check
    reg_def = extract_function_def(hip_v, "register_seams")
    if not reg_def or FN_ENV_ENABLED not in reg_def:
        findings.append(
            Finding("R1_REGISTER_SEAMS_PRECHECK_MISSING", f"register_seams() must pre-check {FN_ENV_ENABLED}() on HIP")
        )

    # 3. herd_imma_can_perhead128_wo (HIP rows<=16 + env guard + U4-only; MUSA rows<=8 untouched)
    can_hip = extract_function_def(hip_v, "herd_imma_can_perhead128_wo")
    can_musa = extract_function_def(musa_v, "herd_imma_can_perhead128_wo")
    if not can_hip:
        findings.append(Finding("R1_CAN_PH128_MISSING_HIP", "herd_imma_can_perhead128_wo missing in HIP_CXX_HOST"))
    else:
        if f"{FN_ENV_ENABLED}()" not in can_hip:
            findings.append(Finding("R1_CAN_PH128_ENV_GUARD_MISSING", f"HIP herd_imma_can_perhead128_wo must check {FN_ENV_ENABLED}()"))
        if not re.search(r"rows\s*>\s*16\b|rows\s*<=\s*16\b", can_hip):
            findings.append(Finding("R1_CAN_PH128_HIP_ROWS16_MISSING", "HIP herd_imma_can_perhead128_wo must relax rows bound to 16"))
        if re.search(r"rows\s*>\s*8\b", can_hip):
            findings.append(Finding("R1_CAN_PH128_HIP_STILL_ROWS8", "HIP herd_imma_can_perhead128_wo still caps rows > 8"))
        if "imma_lookup_u4_dense" not in can_hip:
            findings.append(Finding("R1_CAN_PH128_U4_LOOKUP_MISSING", "HIP herd_imma_can_perhead128_wo must look up U4 dense metadata"))
        if "imma_lookup_u8" in can_hip:
            findings.append(Finding("R1_CAN_PH128_U8_FORBIDDEN", "herd_imma_can_perhead128_wo must NEVER accept U8 weights (protects Draft blk.40)"))
        for guard in ("is_u3", "smooth_off", "asym_group"):
            if guard not in can_hip:
                findings.append(Finding("R1_CAN_PH128_META_GUARD_MISSING", f"HIP herd_imma_can_perhead128_wo missing {guard} guard"))

    if not can_musa:
        findings.append(Finding("R1_CAN_PH128_MISSING_MUSA", "herd_imma_can_perhead128_wo missing in MUSA_CXX_HOST"))
    else:
        # Updated for commit 6acbc3e (X43-X48): MUSA kernels & seams support rows <= 16.
        if not re.search(r"rows\s*>\s*16\b", can_musa) or re.search(r"rows\s*>\s*(?:8|32)\b", can_musa):
            findings.append(Finding("R1_MUSA_ROWS8_CONTRACT_BROKEN", "MUSA herd_imma_can_perhead128_wo must preserve rows > 16 bound"))

    # 4. herd_imma_arm_pending_perhead128 (HIP rows<=16; MUSA rows<=8)
    arm_hip = extract_function_def(hip_v, "herd_imma_arm_pending_perhead128")
    arm_musa = extract_function_def(musa_v, "herd_imma_arm_pending_perhead128")
    if not arm_hip:
        findings.append(Finding("R1_ARM_PH128_MISSING_HIP", "herd_imma_arm_pending_perhead128 missing in HIP_CXX_HOST"))
    else:
        if not re.search(r"rows\s*>\s*16\b|rows\s*<=\s*16\b", arm_hip) or re.search(r"rows\s*>\s*8\b", arm_hip):
            findings.append(Finding("R1_ARM_PH128_HIP_ROWS16_MISSING", "HIP herd_imma_arm_pending_perhead128 must relax rows bound to 16"))
        if "clear_pending_ph128" not in arm_hip:
            findings.append(Finding("R1_ARM_PH128_CLEAR_ON_INVALID", "herd_imma_arm_pending_perhead128 must clear pending state on invalid args"))

    if not arm_musa:
        findings.append(Finding("R1_ARM_PH128_MISSING_MUSA", "herd_imma_arm_pending_perhead128 missing in MUSA_CXX_HOST"))
    else:
        if not re.search(r"rows\s*>\s*16\b", arm_musa) or re.search(r"rows\s*>\s*(?:8|32)\b", arm_musa):
            findings.append(Finding("R1_MUSA_ROWS8_CONTRACT_BROKEN", "MUSA herd_imma_arm_pending_perhead128 must preserve rows > 16 bound"))

    # 5. lin_raw g_pending_ph128 consumption block (HIP rows<=16; MUSA rows<=8; unconditional clear)
    ph_blk_hip = extract_balanced_block_after(hip_v, r"\bif\s*\(\s*g_pending_ph128\.valid\s*\)")
    ph_blk_musa = extract_balanced_block_after(musa_v, r"\bif\s*\(\s*g_pending_ph128\.valid\s*\)")
    if not ph_blk_hip:
        findings.append(Finding("R1_LIN_RAW_PH128_MISSING_HIP", "g_pending_ph128 consumption block missing in HIP_CXX_HOST"))
    else:
        m_clr = re.search(r"clear_pending_ph128\s*\(\s*\)", ph_blk_hip)
        m_disp = re.search(r"imma_u4_dense_decode_perhead128", ph_blk_hip)
        if not m_clr or not m_disp or m_clr.start() > m_disp.start():
            findings.append(Finding("R1_LIN_RAW_CLEAR_BEFORE_USE", "g_pending_ph128 must call clear_pending_ph128() before dispatch"))
        if not re.search(r"rows\s*<=\s*16\b", ph_blk_hip) or re.search(r"rows\s*<=\s*8\b", ph_blk_hip):
            findings.append(Finding("R1_LIN_RAW_HIP_ROWS16_MISSING", "HIP lin_raw g_pending_ph128 block must relax rows <= 16"))
        if "!e->opt_.dump" not in ph_blk_hip:
            findings.append(Finding("R1_LIN_RAW_DUMP_GUARD_MISSING", "HIP lin_raw g_pending_ph128 block must reject e->opt_.dump"))
        if "imma_lookup_u8" in ph_blk_hip:
            findings.append(Finding("R1_LIN_RAW_U8_FORBIDDEN", "lin_raw g_pending_ph128 block must only consume U4 dense weights"))

    if not ph_blk_musa:
        findings.append(Finding("R1_LIN_RAW_PH128_MISSING_MUSA", "g_pending_ph128 consumption block missing in MUSA_CXX_HOST"))
    else:
        if not re.search(r"rows\s*<=\s*16\b", ph_blk_musa) or re.search(r"rows\s*<=\s*(?:8|32)\b", ph_blk_musa):
            findings.append(Finding("R1_MUSA_ROWS8_CONTRACT_BROKEN", "MUSA lin_raw g_pending_ph128 block must preserve rows <= 16"))

    return findings


# ---------------------------------------------------------------------------
# R2 Audit: imma_u4_experts.hip 4-mode isolation, kernel contract & dispatch
# ---------------------------------------------------------------------------

def audit_r2_u4_experts(u4_src: str) -> List[Finding]:
    findings: List[Finding] = []
    clean = strip_comments(u4_src)

    views: Dict[str, str] = {}
    for mode, macros in PREPROC_MODES.items():
        v, imb = preprocess_conditional_view(clean, macros)
        if imb != 0:
            findings.append(Finding("R2_U4_PREPROC_IMBALANCE", f"{mode} imbalance={imb}"))
        views[mode] = v

    hip_dev = views["HIP_DEVICE"]
    hip_host = views["HIP_CXX_HOST"]
    musa_dev = views["MUSA_DEVICE"]
    musa_host = views["MUSA_CXX_HOST"]

    # 1. Kernel presence strictly HIP-only (0 leak to MUSA)
    k_def = extract_function_def(hip_dev, K_FW_PH128)
    if not k_def:
        findings.append(Finding("R2_KERNEL_MISSING_HIP", f"{K_FW_PH128} missing in HIP_DEVICE"))
    if K_FW_PH128 in musa_dev or K_FW_PH128 in musa_host:
        findings.append(Finding("R2_KERNEL_LEAK_MUSA", f"{K_FW_PH128} leaked into MUSA build view"))

    if k_def:
        # 2. __launch_bounds__ with minBlocks >= 4 for (128, 8)
        m_lb = re.search(r"__launch_bounds__\s*\(([^)]+)\)", k_def)
        if not m_lb:
            findings.append(Finding("R2_LAUNCH_BOUNDS_MISSING", f"{K_FW_PH128} missing __launch_bounds__"))
        else:
            lb_args = [a.strip() for a in m_lb.group(1).split(",")]
            if len(lb_args) < 2:
                findings.append(Finding("R2_LAUNCH_BOUNDS_MINBLOCKS_MISSING", f"{K_FW_PH128} __launch_bounds__ needs minBlocks>=4"))
            else:
                mb_expr = lb_args[1]
                # Evaluate for THREADS=128, R=8
                mb_eval = re.sub(r"\bTHREADS\b", "128", mb_expr)
                mb_eval = re.sub(r"\bR\b", "8", mb_eval)
                try:
                    # Convert simple C ternary `c ? a : b` if needed
                    if "?" not in mb_eval:
                        mb_val = int(eval(mb_eval, {"__builtins__": {}}, {}))
                        if mb_val < 4:
                            findings.append(Finding("R2_LAUNCH_BOUNDS_TOO_LOW", f"{K_FW_PH128} minBlocks={mb_val} < 4"))
                except Exception:
                    if not re.search(r"\b4\b", mb_expr):
                        findings.append(Finding("R2_LAUNCH_BOUNDS_TOO_LOW", f"{K_FW_PH128} minBlocks expr `{mb_expr}` missing 4"))

        # 3. Single uint32_t smem[R * SX_STRIDE] <= 16,384 B; forbid h_scale / h_bias in __shared__
        shared_decls = re.findall(r"__shared__\s+[^;]+;", k_def)
        if not shared_decls:
            findings.append(Finding("R2_SMEM_MISSING", f"{K_FW_PH128} missing __shared__ tile buffer"))
        for sd in shared_decls:
            if re.search(r"\b(?:float|int32_t|int)\b", sd) and not re.search(r"\bunsigned\s+int\b|\buint32_t\b", sd):
                findings.append(Finding("R2_FORBIDDEN_META_IN_SMEM", f"forbidden metadata in __shared__ (breaks 16 KiB LDS cliff): {sd}"))
            if re.search(r"s_hsc|s_hbi|h_scale|h_bias", sd):
                findings.append(Finding("R2_FORBIDDEN_META_IN_SMEM", f"h_scale/h_bias must NOT be stored in __shared__: {sd}"))
        if len(shared_decls) > 1:
            findings.append(Finding("R2_FORBIDDEN_META_IN_SMEM", f"{K_FW_PH128} declares {len(shared_decls)} __shared__ arrays (expected 1 uint32_t smem[R*SX_STRIDE])"))

        # 4. `#pragma unroll 1` immediately guarding `for (int kt = 0; kt < k128; ++kt)`
        if not re.search(r"#pragma\s+unroll\s+1\s*\n\s*for\s*\(\s*int\s+kt\s*=\s*0\s*;\s*kt\s*<\s*k128", k_def):
            findings.append(Finding("R2_KT_UNROLL_1_MISSING", f"{K_FW_PH128} missing `#pragma unroll 1` immediately before kt loop"))

        # 5. wsu_g accumulation + << 7 + k4 == 0 h_bias guard
        if "0x01010101u" not in k_def:
            findings.append(Finding("R2_WSU_G_DP4A_MISSING", f"{K_FW_PH128} missing 0x01010101u dp4a for per-head wsu_g"))
        if not re.search(r"<<\s*7\b", k_def):
            findings.append(Finding("R2_WSU_SHIFT7_MISSING", f"{K_FW_PH128} missing `wsu_g << 7` zero-point term"))
        if not re.search(r"k4\s*==\s*0\b[^;\n]*h_bias|if\s*\(\s*k4\s*==\s*0\s*\)[^{;]*h_bias", k_def):
            findings.append(Finding("R2_HBIAS_K4_GUARD_MISSING", f"{K_FW_PH128} must guard h_bias addition with `k4 == 0` (prevent 4x bias bug)"))

        # 6. 4-lane shuffle reduction (accept __shfl_xor or __shfl_xor_sync)
        has_shfl1 = bool(re.search(r"__shfl_xor(?:_sync)?\s*\([^)]*,\s*1\s*(?:,\s*32\s*)?\)", k_def))
        has_shfl2 = bool(re.search(r"__shfl_xor(?:_sync)?\s*\([^)]*,\s*2\s*(?:,\s*32\s*)?\)", k_def))
        if not (has_shfl1 and has_shfl2):
            findings.append(Finding("R2_SHFL_REDUCE4_MISSING", f"{K_FW_PH128} missing 4-lane __shfl_xor(..., 1) and (..., 2) reduction"))

        # 7. Output guards: k4 == 0 & row < logical_n_out & tail-row guard
        if not re.search(r"if\s*\(\s*k4\s*==\s*0", k_def):
            findings.append(Finding("R2_EPILOGUE_K4_GUARD_MISSING", f"{K_FW_PH128} missing `if (k4 == 0)` epilogue guard"))
        if not re.search(r"row\s*<\s*logical_n_out", k_def):
            findings.append(Finding("R2_EPILOGUE_NOUT_GUARD_MISSING", f"{K_FW_PH128} missing `row < logical_n_out` guard"))

        # 8. Forbidden fast-math / memory clobbers
        if "__builtin_amdgcn_rcpf" in k_def or "rcpf(" in k_def:
            findings.append(Finding("R2_RCPF_FORBIDDEN", f"{K_FW_PH128} uses forbidden rcpf"))
        if re.search(r'"memory"', k_def):
            findings.append(Finding("R2_MEMORY_CLOBBER_FORBIDDEN", f"{K_FW_PH128} contains forbidden asm memory clobber"))

    # 9. imma_u4_dense_decode_perhead128 dispatch (HIP rows<=16 -> fw_perhead128; MUSA rows<=8 -> 256cta only)
    disp_hip = extract_function_def(hip_host, FN_DISPATCH_PH128)
    disp_musa = extract_function_def(musa_host, FN_DISPATCH_PH128)
    if not disp_hip:
        findings.append(Finding("R2_DISPATCH_MISSING_HIP", f"{FN_DISPATCH_PH128} missing in HIP_CXX_HOST"))
    else:
        if not re.search(r"px\.rows\s*>\s*16\b|px\.rows\s*<=\s*16\b", disp_hip):
            findings.append(Finding("R2_DISPATCH_HIP_ROWS16_MISSING", f"HIP {FN_DISPATCH_PH128} must relax px.rows <= 16"))
        m_fw_call = re.search(rf"{K_FW_PH128}\s*<\s*128\s*,\s*8\s*,\s*512\s*>", disp_hip)
        pre_fw = disp_hip[: m_fw_call.start()] if m_fw_call else disp_hip
        if re.search(r"px\.rows\s*>\s*8\b", pre_fw):
            findings.append(Finding("R2_DISPATCH_HIP_STILL_ROWS8", f"HIP {FN_DISPATCH_PH128} still rejects px.rows > 8 before {K_FW_PH128}"))
        if not m_fw_call:
            findings.append(Finding("R2_DISPATCH_FW_PH128_R8_MISSING", f"HIP {FN_DISPATCH_PH128} must launch {K_FW_PH128}<128, 8, 512>"))
        if not re.search(r"n_pad\s*(?:/\s*32|>>\s*5)", disp_hip):
            findings.append(Finding("R2_DISPATCH_GRIDX_32_MISSING", f"HIP {FN_DISPATCH_PH128} must compute grid.x = n_pad / 32 (or >> 5)"))

    if not disp_musa:
        findings.append(Finding("R2_DISPATCH_MISSING_MUSA", f"{FN_DISPATCH_PH128} missing in MUSA_CXX_HOST"))
    else:
        if not re.search(r"px\.rows\s*>\s*16\b", disp_musa) or re.search(r"px\.rows\s*>\s*(?:8|32)\b", disp_musa):
            findings.append(Finding("R2_MUSA_DISPATCH_ROWS8_BROKEN", f"MUSA {FN_DISPATCH_PH128} must preserve px.rows > 16"))
        if K_FW_PH128 in disp_musa:
            findings.append(Finding("R2_KERNEL_LEAK_MUSA", f"MUSA {FN_DISPATCH_PH128} must NOT reference {K_FW_PH128}"))
        if K_256CTA_PH128 not in disp_musa:
            findings.append(Finding("R2_MUSA_256CTA_BROKEN", f"MUSA {FN_DISPATCH_PH128} must preserve {K_256CTA_PH128}"))

    return findings


# ---------------------------------------------------------------------------
# Live g++ 10-coord fail-closed env probe
# ---------------------------------------------------------------------------

def run_live_env_probes(seams_src: str) -> List[Finding]:
    findings: List[Finding] = []
    clean = strip_comments(seams_src)
    hip_v, imb = preprocess_conditional_view(clean, PREPROC_MODES["HIP_CXX_HOST"])
    if imb != 0:
        return [Finding("R1_ENV_PROBE_PREPROC_ERR", f"imbalance={imb}")]
    parse_def = extract_function_def(hip_v, FN_ENV_PARSE)
    en_def = extract_function_def(hip_v, FN_ENV_ENABLED)
    if not parse_def or not en_def:
        return [Finding("R1_ENV_PROBE_MISSING_DEFS", f"missing {FN_ENV_PARSE} or {FN_ENV_ENABLED}")]

    harness = f"""
#include <cstdio>
#include <cstdlib>
#include <cstring>

{parse_def}

{en_def}

int main() {{
    const bool en = {FN_ENV_ENABLED}();
    std::printf("RESULT=%d\\n", en ? 1 : 0);
    return 0;
}}
"""
    coords: Sequence[Tuple[Optional[str], Optional[int]]] = (
        (None, 1),
        ("", 1),
        ("1", 1),
        ("0", 0),
        ("2", None),
        ("true", None),
        ("false", None),
        ("on", None),
        ("01", None),
        (" 1", None),
    )
    with tempfile.TemporaryDirectory(prefix="r18b2_env_") as td:
        cpp = Path(td) / "probe.cpp"
        exe = Path(td) / "probe"
        cpp.write_text(harness, encoding="utf-8")
        c = subprocess.run(
            ["g++", "-O2", "-std=c++20", "-Wall", "-Wextra", str(cpp), "-o", str(exe)],
            text=True,
            capture_output=True,
        )
        if c.returncode != 0:
            return [Finding("R1_ENV_PROBE_COMPILE_FAIL", c.stderr[-1500:])]

        for val, expect in coords:
            env = os.environ.copy()
            if val is None:
                env.pop(ENV_NAME, None)
            else:
                env[ENV_NAME] = val
            r = subprocess.run([str(exe)], env=env, text=True, capture_output=True, timeout=10)
            if expect is None:
                aborted = (r.returncode == -signal.SIGABRT) or (r.returncode == 128 + signal.SIGABRT)
                if not aborted or ENV_NAME not in r.stderr:
                    findings.append(
                        Finding(
                            "R1_ENV_PROBE_NOT_FAILCLOSED",
                            f"val={val!r}: expected SIGABRT + {ENV_NAME} on stderr, got rc={r.returncode} stderr={r.stderr!r}",
                        )
                    )
            else:
                if r.returncode != 0 or f"RESULT={expect}" not in r.stdout:
                    findings.append(
                        Finding(
                            "R1_ENV_PROBE_WRONG_VALUE",
                            f"val={val!r}: expected RESULT={expect}, got rc={r.returncode} out={r.stdout!r} err={r.stderr!r}",
                        )
                    )
    return findings


# ---------------------------------------------------------------------------
# R3 Live 128-Thread C++20 ASan+UBSan 0-ULP Oracle
# ---------------------------------------------------------------------------

def _sanitize_kernel_for_host_sim(k_src: str) -> str:
    # Replace __shared__ array with CTA-scoped static buffer cleared/poisoned before each CTA launch
    s = re.sub(r"__launch_bounds__\s*\([^)]*\)", "", k_src)
    s = re.sub(r"\b__global__\b", "", s)
    s = re.sub(r"\b__device__\b", "", s)
    s = re.sub(r"\b__forceinline__\b", "inline", s)
    s = re.sub(r"\b__restrict__\b", "", s)
    # Replace __shared__ T arr[SIZE]; with thread-shared CTA-local storage inside SimRuntime
    s = re.sub(
        r"__shared__\s+(?:unsigned\s+int|uint32_t)\s+(\w+)\s*\[[^\]]+\]\s*;",
        r"uint32_t* const \1 = g_rt->cta_smem;",
        s,
    )
    return s


def run_live_128t_oracle(u4_src: str, sanitize: bool = True) -> List[Finding]:
    clean = strip_comments(u4_src)
    hip_dev, imb = preprocess_conditional_view(clean, PREPROC_MODES["HIP_DEVICE"])
    if imb != 0:
        return [Finding("R3_SIM_PREPROC_ERR", f"imbalance={imb}")]
    k_raw = extract_function_def(hip_dev, K_FW_PH128)
    if not k_raw:
        return [Finding("R3_SIM_KERNEL_MISSING", f"{K_FW_PH128} not found in HIP_DEVICE")]
    k_sim = _sanitize_kernel_for_host_sim(k_raw)

    cpp_code = f"""
#include <algorithm>
#include <barrier>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

using std::min;
using std::max;

struct Dim3 {{ unsigned x = 0, y = 0, z = 0; }};
struct alignas(16) uint4 {{ uint32_t x, y, z, w; }};
struct alignas(16) float4 {{ float x, y, z, w; }};

static thread_local Dim3 threadIdx{{0, 0, 0}};
static thread_local Dim3 blockIdx{{0, 0, 0}};
static thread_local Dim3 gridDim{{1, 1, 1}};

struct SimRuntime {{
    static constexpr int kThreads = 128;
    static constexpr int kWarps = 4;
    std::barrier<> cta_bar{{kThreads}};
    std::barrier<> warp_bar[kWarps]{{
        std::barrier<>(32), std::barrier<>(32), std::barrier<>(32), std::barrier<>(32)
    }};
    uint32_t shfl_buf[kWarps][32]{{}};
    uint32_t cta_smem[8 * 512]{{}};
}};
static SimRuntime* g_rt = nullptr;

static inline void __syncthreads() {{ g_rt->cta_bar.arrive_and_wait(); }}

static inline uint32_t _sim_shfl_xor_u32(uint32_t v, int lane_mask) {{
    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    g_rt->shfl_buf[warp][lane] = v;
    g_rt->warp_bar[warp].arrive_and_wait();
    const uint32_t out = g_rt->shfl_buf[warp][lane ^ lane_mask];
    g_rt->warp_bar[warp].arrive_and_wait();
    return out;
}}

static inline float __shfl_xor(float v, int lane_mask, int = 32) {{
    uint32_t u; std::memcpy(&u, &v, 4);
    u = _sim_shfl_xor_u32(u, lane_mask);
    float r; std::memcpy(&r, &u, 4);
    return r;
}}
static inline uint32_t __shfl_xor(uint32_t v, int lane_mask, int = 32) {{
    return _sim_shfl_xor_u32(v, lane_mask);
}}
static inline int __shfl_xor(int v, int lane_mask, int = 32) {{
    return int(_sim_shfl_xor_u32(uint32_t(v), lane_mask));
}}
static inline float __shfl_xor_sync(uint32_t, float v, int lane_mask) {{ return __shfl_xor(v, lane_mask, 32); }}
static inline uint32_t __shfl_xor_sync(uint32_t, uint32_t v, int lane_mask) {{ return __shfl_xor(v, lane_mask, 32); }}
static inline int __shfl_xor_sync(uint32_t, int v, int lane_mask) {{ return __shfl_xor(v, lane_mask, 32); }}

static inline uint32_t __dp4a(uint32_t a, uint32_t b, uint32_t c) {{
    uint32_t s = c;
    for (int i = 0; i < 4; ++i) {{
        s += ((a >> (8 * i)) & 0xFFu) * ((b >> (8 * i)) & 0xFFu);
    }}
    return s;
}}

static inline float fmaf_ref(float a, float b, float c) {{ return std::fmaf(a, b, c); }}

{k_sim}

// Independent weight packer matching imma_u4_c64_fw_rN_kernel layout:
// For each b64 = row / 64, row_in_64 = row % 64, kt in [0..k128), k4 in [0..3],
// word_idx in [0..3] (off = word_idx * 8), byte b in [0..3]:
//   lo nibble -> col = kt*128 + (off + k4)*4 + b
//   hi nibble -> col = kt*128 + (off + 4 + k4)*4 + b
static void pack_u4_c64(const std::vector<uint8_t>& qw, int n_in, int n_pad,
                        std::vector<uint4>& w_u4) {{
    const int k128 = n_in >> 7;
    const int nb64 = n_pad >> 6;
    w_u4.assign(size_t(nb64) * size_t(k128) * 256u, uint4{{0, 0, 0, 0}});
    for (int b64 = 0; b64 < nb64; ++b64) {{
        for (int kt = 0; kt < k128; ++kt) {{
            for (int row64 = 0; row64 < 64; ++row64) {{
                const int row = b64 * 64 + row64;
                for (int k4 = 0; k4 < 4; ++k4) {{
                    const int lane = row64 * 4 + k4;
                    uint32_t words[4] = {{0, 0, 0, 0}};
                    for (int wi = 0; wi < 4; ++wi) {{
                        const int off = wi * 8;
                        uint32_t ww = 0u;
                        for (int b = 0; b < 4; ++b) {{
                            const int col_lo = kt * 128 + (off + k4) * 4 + b;
                            const int col_hi = kt * 128 + (off + 4 + k4) * 4 + b;
                            const uint32_t lo = uint32_t(qw[size_t(row) * size_t(n_in) + size_t(col_lo)] & 0xFu);
                            const uint32_t hi = uint32_t(qw[size_t(row) * size_t(n_in) + size_t(col_hi)] & 0xFu);
                            ww |= ((lo | (hi << 4)) << (8 * b));
                        }}
                        words[wi] = ww;
                    }}
                    w_u4[(size_t(b64) * size_t(k128) + size_t(kt)) * 256u + size_t(lane)] =
                        uint4{{words[0], words[1], words[2], words[3]}};
                }}
            }}
        }}
    }}
}}

static uint32_t xorshift32(uint32_t& s) {{
    s ^= s << 13; s ^= s >> 17; s ^= s << 5;
    return s;
}}

static int ulp_dist(float a, float b) {{
    if (std::isnan(a) || std::isnan(b)) return 999999;
    if (a == b) return 0;
    int32_t ia, ib;
    std::memcpy(&ia, &a, 4);
    std::memcpy(&ib, &b, 4);
    if (ia < 0) ia = int32_t(0x80000000u) - ia;
    if (ib < 0) ib = int32_t(0x80000000u) - ib;
    return std::abs(ia - ib);
}}

struct CaseSpec {{
    const char* name;
    int rows;
    int n_in;
    int n_out;
    float out_scale;
    int mode; // 0=normal, 1=hbias_4x_trap, 2=mixed_dynamic_scales, 3=zero_and_extreme_heads
    uint32_t seed;
    bool sample_ctas;
}};

static int run_case(const CaseSpec& cs) {{
    const int n_pad = ((cs.n_out + 63) / 64) * 64;
    const int k128 = cs.n_in >> 7;
    const int k_u32 = cs.n_in >> 2;

    uint32_t rng = cs.seed;
    std::vector<uint8_t> qw(size_t(n_pad) * size_t(cs.n_in));
    for (size_t i = 0; i < qw.size(); ++i) {{
        if (cs.mode == 1) {{
            // Small centered weights near 8 so dot - wsu7 is tiny while h_bias is huge!
            qw[i] = uint8_t(7 + (xorshift32(rng) % 3));
        }} else {{
            qw[i] = uint8_t(xorshift32(rng) & 15u);
        }}
    }}
    std::vector<uint4> w_u4;
    pack_u4_c64(qw, cs.n_in, n_pad, w_u4);

    std::vector<float> w_scales(size_t(cs.n_out));
    for (int j = 0; j < cs.n_out; ++j) {{
        w_scales[size_t(j)] = 0.05f + 0.25f * float(xorshift32(rng) & 255u) / 255.0f;
    }}

    // Tight-heap allocations for x_u32, h_scale, h_bias to trap ANY out-of-bounds read under ASan!
    std::vector<uint8_t> qx(size_t(cs.rows) * size_t(cs.n_in));
    std::vector<uint32_t> x_u32(size_t(cs.rows) * size_t(k_u32), 0u);
    std::vector<float> h_scale(size_t(cs.rows) * size_t(k128), 0.0f);
    std::vector<int32_t> h_bias(size_t(cs.rows) * size_t(k128), 0);

    for (int r = 0; r < cs.rows; ++r) {{
        for (int kt = 0; kt < k128; ++kt) {{
            uint32_t h_sum = 0u;
            float sc = 0.01f + 0.1f * float((xorshift32(rng) & 255u)) / 255.0f;
            if (cs.mode == 1) {{
                // Bias qx heavily away from 128 -> huge h_bias (~+/-120,000) to vaporize 4x bias bug!
                const bool pos_side = ((r + kt) & 1) == 0;
                for (int c = 0; c < 128; ++c) {{
                    const uint8_t v = pos_side ? uint8_t(240 + (xorshift32(rng) % 15))
                                               : uint8_t(1 + (xorshift32(rng) % 15));
                    qx[size_t(r) * size_t(cs.n_in) + size_t(kt * 128 + c)] = v;
                    h_sum += v;
                }}
                sc = 0.25f;
            }} else if (cs.mode == 2) {{
                // 5-order-of-magnitude per-head scale swing + alternating signs
                static const float kScs[8] = {{1e-4f, 0.0f, 5.0f, 2e-3f, 0.75f, 1e-2f, 3.25f, 5e-4f}};
                sc = kScs[(r * 3 + kt) & 7];
                for (int c = 0; c < 128; ++c) {{
                    const uint8_t v = (sc == 0.0f) ? 128u : uint8_t(1 + (xorshift32(rng) % 255));
                    qx[size_t(r) * size_t(cs.n_in) + size_t(kt * 128 + c)] = v;
                    h_sum += v;
                }}
            }} else if (cs.mode == 3) {{
                if (r == 0) {{
                    // All-zero row
                    sc = 0.0f;
                    for (int c = 0; c < 128; ++c) {{
                        qx[size_t(r) * size_t(cs.n_in) + size_t(kt * 128 + c)] = 128u;
                        h_sum += 128u;
                    }}
                }} else if (r == 1) {{
                    // Extreme positive row
                    sc = 2.5f;
                    for (int c = 0; c < 128; ++c) {{
                        qx[size_t(r) * size_t(cs.n_in) + size_t(kt * 128 + c)] = 255u;
                        h_sum += 255u;
                    }}
                }} else if (r == 2) {{
                    // Extreme negative row
                    sc = 2.5f;
                    for (int c = 0; c < 128; ++c) {{
                        qx[size_t(r) * size_t(cs.n_in) + size_t(kt * 128 + c)] = 1u;
                        h_sum += 1u;
                    }}
                }} else if (r == cs.rows - 1) {{
                    // Impulse on single head kt == (k128 - 1) only!
                    sc = (kt == k128 - 1) ? 1.75f : 0.0f;
                    for (int c = 0; c < 128; ++c) {{
                        const uint8_t v = (kt == k128 - 1) ? uint8_t(1 + (xorshift32(rng) % 255)) : 128u;
                        qx[size_t(r) * size_t(cs.n_in) + size_t(kt * 128 + c)] = v;
                        h_sum += v;
                    }}
                }} else {{
                    for (int c = 0; c < 128; ++c) {{
                        const uint8_t v = uint8_t(1 + (xorshift32(rng) % 255));
                        qx[size_t(r) * size_t(cs.n_in) + size_t(kt * 128 + c)] = v;
                        h_sum += v;
                    }}
                }}
            }} else {{
                for (int c = 0; c < 128; ++c) {{
                    const uint8_t v = uint8_t(1 + (xorshift32(rng) % 255));
                    qx[size_t(r) * size_t(cs.n_in) + size_t(kt * 128 + c)] = v;
                    h_sum += v;
                }}
            }}
            h_scale[size_t(r) * size_t(k128) + size_t(kt)] = sc;
            h_bias[size_t(r) * size_t(k128) + size_t(kt)] = int32_t(131072u - (h_sum << 3));
            for (int w = 0; w < 32; ++w) {{
                uint32_t p = 0u;
                for (int b = 0; b < 4; ++b) {{
                    p |= uint32_t(qx[size_t(r) * size_t(cs.n_in) + size_t(kt * 128 + w * 4 + b)]) << (8 * b);
                }}
                x_u32[size_t(r) * size_t(k_u32) + size_t(kt * 32 + w)] = p;
            }}
        }}
    }}

    // Output buffer with trailing canary values (32 floats) to catch OOB logical_n_out / rows writes!
    constexpr size_t kCanary = 32u;
    const float kSentinel = -99999.25f;
    const size_t y_len = size_t(cs.rows) * size_t(cs.n_out);
    std::vector<float> y_buf(y_len + kCanary, kSentinel);

    const int gx_total = n_pad / 32;
    const int gy_total = (cs.rows + 7) / 8;
    std::vector<int> bx_list;
    if (cs.sample_ctas && gx_total > 6) {{
        bx_list = {{0, 1, gx_total / 2, gx_total - 2, gx_total - 1}};
    }} else {{
        for (int bx = 0; bx < gx_total; ++bx) bx_list.push_back(bx);
    }}

    SimRuntime rt;
    g_rt = &rt;
    gridDim = Dim3{{unsigned(gx_total), unsigned(gy_total), 1u}};

    for (int by = 0; by < gy_total; ++by) {{
        for (int bx : bx_list) {{
            // Poison CTA SMEM with 0xA5 before EVERY CTA launch to expose uninitialized SMEM reads!
            std::memset(rt.cta_smem, 0xA5, sizeof(rt.cta_smem));
            std::vector<std::thread> threads;
            threads.reserve(128);
            for (int t = 0; t < 128; ++t) {{
                threads.emplace_back([&, t, bx, by]() {{
                    threadIdx = Dim3{{unsigned(t), 0u, 0u}};
                    blockIdx = Dim3{{unsigned(bx), unsigned(by), 0u}};
                    {K_FW_PH128}<128, 8, 512>(
                        w_u4.data(), w_scales.data(),
                        x_u32.data(), h_scale.data(), h_bias.data(),
                        y_buf.data(), cs.n_in, cs.n_out, cs.rows, cs.out_scale);
                }});
            }}
            for (auto& th : threads) th.join();
        }}
    }}

    // Check trailing canary untouched
    for (size_t i = 0; i < kCanary; ++i) {{
        if (y_buf[y_len + i] != kSentinel) {{
            std::fprintf(stderr, "[%s] CANARY CORRUPTED at +%zu: got=%g\\n", cs.name, i, y_buf[y_len + i]);
            return 1;
        }}
    }}

    // Dual Oracle verification over all launched CTAs
    for (int bx : bx_list) {{
        for (int j_off = 0; j_off < 32; ++j_off) {{
            const int row = bx * 32 + j_off;
            if (row >= cs.n_out) continue;
            for (int r = 0; r < cs.rows; ++r) {{
                // 1) Pure mathematical double oracle: sum_kt h_scale * sum_(c=0..127) (qw-8)*(qx-128)
                double math_sum = 0.0;
                double cond_sum = 0.0;
                // 2) Lane-aligned fmaf + xor1/xor2 reference
                float lane_f[4] = {{0.0f, 0.0f, 0.0f, 0.0f}};
                for (int kt = 0; kt < k128; ++kt) {{
                    const float hs = h_scale[size_t(r) * size_t(k128) + size_t(kt)];
                    const int32_t hb = h_bias[size_t(r) * size_t(k128) + size_t(kt)];
                    int64_t head_exact = 0;
                    for (int c = 0; c < 128; ++c) {{
                        const int wv = int(qw[size_t(row) * size_t(cs.n_in) + size_t(kt * 128 + c)]) - 8;
                        const int xv = int(qx[size_t(r) * size_t(cs.n_in) + size_t(kt * 128 + c)]) - 128;
                        head_exact += int64_t(wv) * int64_t(xv);
                    }}
                    math_sum += double(hs) * double(head_exact);

                    for (int k4 = 0; k4 < 4; ++k4) {{
                        uint32_t dot = 0u, wsu_g = 0u;
                        for (int wi = 0; wi < 4; ++wi) {{
                            const int off = wi * 8;
                            for (int b = 0; b < 4; ++b) {{
                                const int col_lo = kt * 128 + (off + k4) * 4 + b;
                                const int col_hi = kt * 128 + (off + 4 + k4) * 4 + b;
                                const uint32_t lo = qw[size_t(row) * size_t(cs.n_in) + size_t(col_lo)];
                                const uint32_t hi = qw[size_t(row) * size_t(cs.n_in) + size_t(col_hi)];
                                const uint32_t xlo = qx[size_t(r) * size_t(cs.n_in) + size_t(col_lo)];
                                const uint32_t xhi = qx[size_t(r) * size_t(cs.n_in) + size_t(col_hi)];
                                wsu_g += lo + hi;
                                dot += lo * xlo + hi * xhi;
                            }}
                        }}
                        const int32_t adj = int32_t(dot - (wsu_g << 7)) + ((k4 == 0) ? hb : 0);
                        cond_sum += std::fabs(double(adj) * double(hs));
                        lane_f[k4] = fmaf_ref(float(adj), hs, lane_f[k4]);
                    }}
                }}
                const float lane_red = (lane_f[0] + lane_f[1]) + (lane_f[2] + lane_f[3]);
                const float ref_lane = lane_red * (w_scales[size_t(row)] * cs.out_scale);
                const double row_sc = double(w_scales[size_t(row)]) * double(cs.out_scale);
                const double ref_math = math_sum * row_sc;
                const float got = y_buf[size_t(r) * size_t(cs.n_out) + size_t(row)];

                const int ulp = ulp_dist(got, ref_lane);
                const double abs_err = std::fabs(double(got) - ref_math);
                const double tol = 1e-5 * std::max(1.0, cond_sum * std::fabs(row_sc));
                if (ulp > 1 || abs_err > tol) {{
                    std::fprintf(stderr,
                        "[%s] MISMATCH row_r=%d col=%d: got=%.8g ref_lane=%.8g (ulp=%d) ref_math=%.8g (err=%.3e tol=%.3e)\\n",
                        cs.name, r, row, got, ref_lane, ulp, ref_math, abs_err, tol);
                    return 1;
                }}
            }}
        }}
    }}
    return 0;
}}

int main() {{
    const CaseSpec cases[] = {{
        {{"W1_ROWS1_NOUT31_TAIL",            1,  256,   31,  1.0f,   0, 101u, false}},
        {{"W2_ROWS7_NOUT64_HBIAS_4X_TRAP",   7, 2048,   64,  1.0f,   1, 202u, false}},
        {{"W3_ROWS8_NOUT127_MIXED_SCALES",   8, 2048,  127,  1.0f,   2, 303u, false}},
        {{"W4_ROWS9_GRIDY2_TIGHT_OOB",       9, 2048,   64,  1.0f,   1, 404u, false}},
        {{"W5_ROWS13_ZERO_EXTREME_IMPULSE", 13, 2048,   95,  1.0f,   3, 505u, false}},
        {{"W6_ROWS16_FULL_2048X2048",       16, 2048, 2048,  0.375f, 2, 606u, true}},
        {{"W7_ROWS4_NEG_SCALE_CANARY",       4,  512,   63, -0.625f, 0, 707u, false}},
    }};
    for (const auto& c : cases) {{
        if (run_case(c) != 0) return 1;
    }}
    std::printf("ALL_7_128T_WITNESSES_OK\\n");
    return 0;
}}
"""
    with tempfile.TemporaryDirectory(prefix="r18b2_sim_") as td:
        cpp = Path(td) / "sim.cpp"
        exe = Path(td) / "sim"
        cpp.write_text(cpp_code, encoding="utf-8")
        flags = ["g++", "-O2", "-std=c++20", "-pthread"]
        if sanitize:
            flags += ["-fsanitize=address,undefined", "-fno-omit-frame-pointer"]
        flags += [str(cpp), "-o", str(exe)]
        c = subprocess.run(flags, text=True, capture_output=True)
        if c.returncode != 0:
            return [Finding("R3_SIM_COMPILE_FAIL", c.stderr[-2000:])]
        with _EXEC_SEM:
            r = subprocess.run([str(exe)], text=True, capture_output=True, timeout=60)
        if r.returncode != 0 or "ALL_7_128T_WITNESSES_OK" not in r.stdout:
            return [Finding("R3_SIM_ORACLE_FAIL", f"rc={r.returncode}\nOUT:{r.stdout[-1000:]}\nERR:{r.stderr[-1500:]}")]
    return []


# ---------------------------------------------------------------------------
# R4 Real hipcc --offload-arch=gfx1030 -S ISA Hard Gates
# ---------------------------------------------------------------------------

def compile_and_parse_gfx1030_isa(src_path: Path) -> Tuple[Optional[Dict[str, KernelIsaStats]], str]:
    hipcc = shutil.which("hipcc") or "/opt/rocm/bin/hipcc"
    if not Path(hipcc).exists():
        return None, f"hipcc not found at {hipcc}"
    with tempfile.TemporaryDirectory(prefix="r18b2_isa_") as td:
        out_s = Path(td) / "u4.s"
        cmd = [
            hipcc, "-O3", "-std=c++20", "--offload-arch=gfx1030",
            "-S", "--cuda-device-only",
            "-DSTRATA_USE_HIP", "-D__HIP_PLATFORM_AMD__",
            f"-I{HIP_COMPAT}",
            f"-I{ROOT / 'third_party' / 'upstream' / 'engine' / 'include'}",
            f"-I{ROOT / 'features' / 'grouped-moe' / 'src'}",
            str(src_path), "-o", str(out_s),
        ]
        p = subprocess.run(cmd, text=True, capture_output=True, timeout=180)
        if p.returncode != 0:
            return None, f"hipcc failed rc={p.returncode}:\n{p.stderr[-2500:]}"
        asm = out_s.read_text(encoding="utf-8", errors="replace")

    meta: Dict[str, Dict[str, int]] = {}
    m_yaml = re.search(r"\.amdgpu_metadata\s*(.*?)\.end_amdgpu_metadata", asm, re.DOTALL)
    if m_yaml:
        for blk in re.split(r"(?m)^\s*-\s+(?=\.)", m_yaml.group(1)):
            m_nm = re.search(r"(?m)^\s*\.name:\s*['\"]?([^'\"\s]+)['\"]?", blk)
            if not m_nm:
                continue
            ent = meta.setdefault(m_nm.group(1), {})
            for key, fld in (
                (".vgpr_count:", "vgpr"),
                (".sgpr_count:", "sgpr"),
                (".vgpr_spill_count:", "spill_v"),
                (".sgpr_spill_count:", "spill_s"),
                (".private_segment_fixed_size:", "priv"),
                (".group_segment_fixed_size:", "lds"),
            ):
                mv = re.search(rf"{re.escape(key)}\s*(\d+)", blk)
                if mv:
                    ent[fld] = int(mv.group(1))

    stats: Dict[str, KernelIsaStats] = {}
    for sec in re.split(r"(?=^\s*\.globl\s+_Z)", asm, flags=re.M):
        mg = re.match(r"^\s*\.globl\s+(_Z\S+)", sec)
        if not mg:
            continue
        sym = mg.group(1)
        body = sec.split(".Lfunc_end")[0]
        md = meta.get(sym, {})
        stats[sym] = KernelIsaStats(
            name=sym,
            vgpr=md.get("vgpr", -1),
            sgpr=md.get("sgpr", -1),
            spill_v=md.get("spill_v", 0),
            spill_s=md.get("spill_s", 0),
            priv=md.get("priv", 0),
            lds=md.get("lds", 0),
            flat_all=len(re.findall(r"\bflat_(?:load|store|atomic)\w*", body)),
            s_barrier=len(re.findall(r"\bs_barrier\b", body)),
            v_dot4_u32_u8=len(re.findall(r"\bv_dot4_u32_u8\b", body)),
            v_rcp_f32=len(re.findall(r"\bv_rcp_f32\b", body)),
            v_div_fixup_f32=len(re.findall(r"\bv_div_fixup_f32\b", body)),
        )
    return stats, ""


# ---------------------------------------------------------------------------
# Self-contained Clean Golden Baseline for R5 0-FP & 15-mutant kill proof
# ---------------------------------------------------------------------------

GOLDEN_SEAMS = r"""
#if defined(STRATA_USE_HIP)
bool rocm_parse_wo_perhead128_env_value(const char* v) noexcept {
    if (!v || !*v) return true;
    if (v[0] == '1' && v[1] == '\0') return true;
    if (v[0] == '0' && v[1] == '\0') return false;
    std::fprintf(stderr,
                 "[herd-rocm] FATAL: invalid HERD_ROCM_WO_PERHEAD128='%s' "
                 "(expected unset, \"\", '0', or '1')\n",
                 v);
    std::abort();
}

bool rocm_wo_perhead128_enabled() noexcept {
    static const bool enabled =
        rocm_parse_wo_perhead128_env_value(std::getenv("HERD_ROCM_WO_PERHEAD128"));
    return enabled;
}
#endif

void lin_raw_golden() {
    if (g_pending_ph128.valid) {
        const auto p = g_pending_ph128;
        clear_pending_ph128();
        if (!e->opt_.dump && !xq_is_half && (rows_per_x == 0 || rows_per_x == w.n_out) &&
            p.expected_x == x && p.q8 != nullptr && p.rows == rows && p.n_in == w.n_in &&
            p.stream == e->st_) {
            if (const auto* u4 = gm::imma_lookup_u4_dense(w.p)) {
#if defined(STRATA_USE_HIP)
                if ((u4->n_in == 2048 || u4->n_in == 4096) && u4->smooth_off == 0u &&
                    u4->asym_group == 0 && !u4->is_u3 && rows >= 1 && rows <= 16) {
#else
                if ((u4->n_in == 2048 || u4->n_in == 4096) && u4->smooth_off == 0u &&
                    u4->asym_group == 0 && !u4->is_u3 && rows >= 1 && rows <= 16) {
#endif
                    const gm::ImmaPerHead128X px = gm::imma_ph128_view_from_q8(p.q8, u4->n_in, rows);
                    if (gm::imma_u4_dense_decode_perhead128(*u4, px, y, e->st_, w.scale)) {
                        return;
                    }
                }
            }
        }
    }
}

void register_seams() {
#if defined(STRATA_USE_HIP)
    (void)rocm_wo_perhead128_enabled();
#endif
}

#if defined(__MUSA_BUILD__) || defined(STRATA_USE_HIP)
extern "C" __attribute__((visibility("default"))) bool herd_imma_can_perhead128_wo(
    const void* wo_p, int n_in, int n_out, int rows) noexcept {
#if defined(STRATA_USE_HIP)
    if (!rocm_wo_perhead128_enabled()) return false;
    if (!wo_p || rows < 1 || rows > 16 || (n_in != 2048 && n_in != 4096)) return false;
#else
    if (!wo_p || rows < 1 || rows > 16 || (n_in != 2048 && n_in != 4096)) return false;
#endif
    const gm::ImmaU4DenseMeta* u4 = gm::imma_lookup_u4_dense(wo_p);
    if (!u4 || u4->is_u3 || u4->smooth_off != 0u || u4->asym_group != 0) return false;
    if (u4->n_in != n_in || u4->n_out != n_out) return false;
    const int n_pad = (u4->n_out_padded > 0) ? u4->n_out_padded : u4->n_out;
    return n_pad >= 1024 && n_pad <= 4096 && gm::imma_u4_eligible_shape(n_in, n_pad);
}

extern "C" __attribute__((visibility("default"))) void herd_imma_arm_pending_perhead128(
    const void* expected_x, void* q8_buf, int n_in, int rows, void* stream) noexcept {
#if defined(STRATA_USE_HIP)
    if (!expected_x || !q8_buf || (n_in != 2048 && n_in != 4096) || rows < 1 || rows > 16 || !stream) {
#else
    if (!expected_x || !q8_buf || (n_in != 2048 && n_in != 4096) || rows < 1 || rows > 16 || !stream) {
#endif
        clear_pending_ph128();
        return;
    }
    g_pending_ph128 = {expected_x, q8_buf, n_in, rows, stream, true};
}
#endif
"""

GOLDEN_U4 = r"""
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
template <int THREADS, int R, int SX_STRIDE = 512>
__global__ void __launch_bounds__(THREADS, 4)
imma_u4_c64_fw_perhead128_rN_kernel(const uint4* __restrict__ w_u4,
                                    const float* __restrict__ w_scales,
                                    const uint32_t* __restrict__ x_u32,
                                    const float* __restrict__ h_scale,
                                    const int32_t* __restrict__ h_bias,
                                    float* __restrict__ y,
                                    int n_in, int logical_n_out, int rows, float out_scale) {
    static_assert(THREADS == 128);
    static_assert(R == 4 || R == 8);
    static_assert(SX_STRIDE == 512);
    constexpr int kRowsPerCta = THREADS / 4;

    const int tid = int(threadIdx.x);
    const int k128 = n_in >> 7;
    const int k_u32 = n_in >> 2;
    const int k4 = tid & 3;

    const int b32 = int(blockIdx.x);
    const int b64 = b32 >> 1;
    const int lane_off = (b32 & 1) * 128 + tid;
    const uint4* wp = w_u4 + size_t(b64) * size_t(k128) * 256u + size_t(lane_off);

    const int row_base = int(blockIdx.y) * R;
    if (row_base >= rows) return;

    __shared__ uint32_t smem[R * SX_STRIDE];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const int ri = min(row_base + r, rows - 1);
        const uint32_t* xr = x_u32 + size_t(ri) * size_t(k_u32);
        for (int i = tid; i < k_u32; i += THREADS) {
            smem[r * SX_STRIDE + i] = xr[i];
        }
    }
    __syncthreads();

    float facc[R];
#pragma unroll
    for (int r = 0; r < R; ++r) facc[r] = 0.0f;

    uint4 w_cur = wp[0];
#pragma unroll 1
    for (int kt = 0; kt < k128; ++kt) {
        uint4 w_nxt;
        if (kt + 1 < k128) w_nxt = wp[size_t(kt + 1) * 256u];
        const int ko = kt * 32 + k4;
        uint32_t dot[R];
#pragma unroll
        for (int r = 0; r < R; ++r) dot[r] = 0u;
        uint32_t wsu_g = 0u;
        auto dp_word = [&](uint32_t ww, int off) {
            const uint32_t lo = ww & 0x0F0F0F0Fu;
            const uint32_t hi = (ww >> 4) & 0x0F0F0F0Fu;
            wsu_g = __dp4a(lo, 0x01010101u, wsu_g);
            wsu_g = __dp4a(hi, 0x01010101u, wsu_g);
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const uint32_t* xp = smem + r * SX_STRIDE + ko + off;
                dot[r] = __dp4a(lo, xp[0], dot[r]);
                dot[r] = __dp4a(hi, xp[4], dot[r]);
            }
        };
        dp_word(w_cur.x, 0);
        dp_word(w_cur.y, 8);
        dp_word(w_cur.z, 16);
        dp_word(w_cur.w, 24);

        const uint32_t wsu7 = wsu_g << 7;
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const int ri = min(row_base + r, rows - 1);
            const size_t hi = size_t(ri) * size_t(k128) + size_t(kt);
            const int32_t adj = int32_t(dot[r] - wsu7) + ((k4 == 0) ? h_bias[hi] : 0);
            facc[r] = fmaf(float(adj), h_scale[hi], facc[r]);
        }
        w_cur = w_nxt;
    }

#pragma unroll
    for (int r = 0; r < R; ++r) {
        facc[r] += __shfl_xor(facc[r], 1, 32);
        facc[r] += __shfl_xor(facc[r], 2, 32);
    }
    if (k4 == 0) {
        const int row = int(blockIdx.x) * kRowsPerCta + (tid >> 2);
        if (row < logical_n_out) {
            const float ws = w_scales[row] * out_scale;
            const size_t ldo = size_t(logical_n_out);
            float* y_base = y + size_t(row_base) * ldo;
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const int ri = row_base + r;
                if (ri < rows) {
                    y_base[size_t(r) * ldo + size_t(row)] = facc[r] * ws;
                }
            }
        }
    }
}
#endif

bool imma_u4_dense_decode_perhead128(const ImmaU4DenseMeta& w, const ImmaPerHead128X& px, float* y,
                                     void* stream, float out_scale) {
    if (!w.base || w.asym_group != 0 || w.smooth_off != 0u || w.is_u3) return false;
    if (!px.x_u32 || !px.h_scale || !px.h_bias || !y || !stream) return false;
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
    if (px.n_in != w.n_in || (w.n_in != 2048 && w.n_in != 4096) || px.rows < 1 || px.rows > 16) return false;
#else
    if (px.n_in != w.n_in || (w.n_in != 2048 && w.n_in != 4096) || px.rows < 1 || px.rows > 16) return false;
#endif
    const int n_pad = (w.n_out_padded > 0) ? w.n_out_padded : w.n_out;
    if (!imma_u4_eligible_shape(w.n_in, n_pad) || n_pad < w.n_out || n_pad < 1024 || n_pad > 4096) return false;
    const auto* wb = static_cast<const uint8_t*>(w.base);
    const auto* w_u4 = reinterpret_cast<const uint4*>(wb);
    const auto* w_scales = reinterpret_cast<const float*>(wb + w.scales_off);
    cudaStream_t st = static_cast<cudaStream_t>(stream);
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
    if (w.n_in == 2048 && (n_pad & 31) == 0) {
        const dim3 grid(unsigned(n_pad / 32), unsigned((px.rows + 7) / 8));
        imma_u4_c64_fw_perhead128_rN_kernel<128, 8, 512><<<grid, 128, 0, st>>>(
            w_u4, w_scales, px.x_u32, px.h_scale, px.h_bias, y, w.n_in, w.n_out, px.rows, out_scale);
        return true;
    }
    if (px.rows > 8) return false;
#endif
    const unsigned blocks8 = unsigned(n_pad >> 3);
    imma_u4_c64_perhead128_256cta_rN_kernel<8><<<blocks8, 256, 0, st>>>(
        w_u4, w_scales, px.x_u32, px.h_scale, px.h_bias, y, w.n_in, w.n_out, px.rows, out_scale);
    return true;
}
"""


def _sub_once(pattern: str, repl: str) -> Callable[[str], Optional[str]]:
    def _fn(src: str) -> Optional[str]:
        out, n = re.subn(pattern, repl, src, count=1, flags=re.S)
        return out if (n == 1 and out != src) else None
    return _fn


# ---------------------------------------------------------------------------
# UnitTest Suite
# ---------------------------------------------------------------------------

class RocmWaveR18b2WoPerhead128R16Test(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.seams_src = SRC_SEAMS.read_text(encoding="utf-8")
        cls.u4_src = SRC_U4.read_text(encoding="utf-8")

    def test_00_cct_table_integrity(self) -> None:
        """{R1..R5}: Verify ordered requirement coverage & CCT table integrity."""
        self.assertEqual(len(ORDERED_REQUIREMENTS), 5)
        covered = set()
        names = set()
        for row_name, reqs, axes, outcome in CCT_ROWS:
            self.assertNotIn(row_name, names)
            names.add(row_name)
            self.assertTrue(axes and outcome)
            for r in reqs:
                covered.add(r)
        self.assertEqual(covered, {"R1", "R2", "R3", "R4", "R5"})

    def test_01_r1_seams_4mode_and_live_10coord_env_probe(self) -> None:
        """{R1}: 4-mode seams.cpp audit + live g++ 10-coord HERD_ROCM_WO_PERHEAD128 probe."""
        f_static = audit_r1_seams(self.seams_src)
        self.assertEqual(
            f_static, [],
            "R1 seams.cpp contract violations:\n  " + "\n  ".join(f"[{f.rule}] {f.detail}" for f in f_static),
        )
        f_env = run_live_env_probes(self.seams_src)
        self.assertEqual(
            f_env, [],
            "R1 live 10-coord env probe failures:\n  " + "\n  ".join(f"[{f.rule}] {f.detail}" for f in f_env),
        )

    def test_02_r2_u4_experts_kernel_and_dispatch_4mode(self) -> None:
        """{R2}: 4-mode HIP-only imma_u4_c64_fw_perhead128_rN_kernel & dispatch contract."""
        f_u4 = audit_r2_u4_experts(self.u4_src)
        self.assertEqual(
            f_u4, [],
            "R2 imma_u4_experts.hip contract violations:\n  " + "\n  ".join(f"[{f.rule}] {f.detail}" for f in f_u4),
        )

    def test_03_r3_live_128t_cpp20_asan_ubsan_0ulp_oracle(self) -> None:
        """{R2, R3}: Real 128T std::barrier ASan+UBSan dual oracle across 7 tight-heap witnesses."""
        f_sim = run_live_128t_oracle(self.u4_src, sanitize=True)
        self.assertEqual(
            f_sim, [],
            "R3 live 128T ASan+UBSan oracle failures:\n  " + "\n  ".join(f"[{f.rule}] {f.detail}" for f in f_sim),
        )

    def test_04_r4_live_gfx1030_isa_hard_gates(self) -> None:
        """{R2, R4}: Real hipcc gfx1030 ISA gates for imma_u4_c64_fw_perhead128_rN_kernel<128,8,512>."""
        stats, err = compile_and_parse_gfx1030_isa(SRC_U4)
        self.assertIsNotNone(stats, f"R4 hipcc compile failed:\n{err}")
        assert stats is not None

        matches_r8 = [
            st for nm, st in stats.items()
            if K_FW_PH128 in nm and "ILi128ELi8ELi512EE" in nm
        ]
        self.assertTrue(
            matches_r8,
            f"R4 missing {K_FW_PH128}<128, 8, 512> symbol in gfx1030 ISA!",
        )
        fails: List[str] = []
        for st in matches_r8:
            if st.vgpr <= 0 or st.vgpr > 64:
                fails.append(f"<128,8,512>: vgpr={st.vgpr} > 64 (occupancy cliff!)")
            if st.spill_v != 0 or st.spill_s != 0:
                fails.append(f"<128,8,512>: spill={st.spill_v}/{st.spill_s} != 0")
            if st.priv != 0:
                fails.append(f"<128,8,512>: priv={st.priv} != 0")
            if st.lds != 16384:
                fails.append(f"<128,8,512>: lds={st.lds} != 16384 (breaks 16 KiB 4 CTA/CU contract)")
            if st.flat_all != 0:
                fails.append(f"<128,8,512>: flat_all={st.flat_all} != 0")
            if st.s_barrier != 1:
                fails.append(f"<128,8,512>: s_barrier={st.s_barrier} != 1")
            if st.v_dot4_u32_u8 < 16:
                fails.append(f"<128,8,512>: v_dot4_u32_u8={st.v_dot4_u32_u8} < 16")
            if st.v_rcp_f32 > st.v_div_fixup_f32:
                fails.append(f"<128,8,512>: v_rcp_f32={st.v_rcp_f32} > v_div_fixup_f32={st.v_div_fixup_f32}")

        # Optional <128,4,512> regression guard if instantiated
        for nm, st in stats.items():
            if K_FW_PH128 in nm and "ILi128ELi4ELi512EE" in nm:
                if st.vgpr <= 0 or st.vgpr > 64 or st.spill_v != 0 or st.priv != 0 or st.lds != 8192 or st.flat_all != 0 or st.s_barrier != 1:
                    fails.append(f"<128,4,512>: bad ISA vg={st.vgpr} sp={st.spill_v} priv={st.priv} lds={st.lds} flat={st.flat_all} bar={st.s_barrier}")

        self.assertEqual(fails, [], "R4 live gfx1030 ISA violations:\n  " + "\n  ".join(fails))

    def test_05_r5_adversarial_15_mutant_kill_matrix(self) -> None:
        """{R1..R5}: 0 FP on Clean Golden baseline + 15/15 verified single-fault mutant kills."""
        # 1. Verify 0 false positives on Clean Golden baseline (static + live env + live 128T ASan+UBSan)
        self.assertEqual(audit_r1_seams(GOLDEN_SEAMS), [], "Golden seams FP!")
        self.assertEqual(run_live_env_probes(GOLDEN_SEAMS), [], "Golden env probe FP!")
        self.assertEqual(audit_r2_u4_experts(GOLDEN_U4), [], "Golden u4 static FP!")
        self.assertEqual(run_live_128t_oracle(GOLDEN_U4, sanitize=True), [], "Golden 128T ASan+UBSan FP!")

        # 2. Static & live-env mutants (11)
        static_env_mutants: Sequence[Tuple[str, str, Callable[[str], Optional[str]], str]] = (
            ("M01_ENV_SILENT_FALLBACK_NO_ABORT", "seams_env",
             _sub_once(r"std::abort\s*\(\s*\)\s*;", "return true;"),
             "R1_ENV_PROBE_NOT_FAILCLOSED"),
            ("M02_ENV_DEFAULT_FALSE", "seams_env",
             _sub_once(r"if\s*\(\s*!v\s*\|\|\s*!\*v\s*\)\s*return\s+true\s*;", "if (!v || !*v) return false;"),
             "R1_ENV_PROBE_WRONG_VALUE"),
            ("M03_ENV_LEAK_TO_MUSA", "seams",
             _sub_once(r"#if defined\(STRATA_USE_HIP\)\n(bool rocm_parse_wo_perhead128_env_value)", r"#if defined(STRATA_USE_HIP) || defined(__MUSA_BUILD__)\n\1"),
             "R1_ENV_LEAK_MUSA"),
            ("M04_DROP_REGISTER_SEAMS_PRECHECK", "seams",
             _sub_once(r"\(void\)rocm_wo_perhead128_enabled\(\);", "/* dropped */"),
             "R1_REGISTER_SEAMS_PRECHECK_MISSING"),
            ("M05_CAN_PH128_DROP_ENV_CHECK", "seams",
             _sub_once(r"if\s*\(\s*!rocm_wo_perhead128_enabled\(\)\s*\)\s*return\s+false\s*;", "/* dropped */"),
             "R1_CAN_PH128_ENV_GUARD_MISSING"),
            ("M06_CAN_PH128_ALLOW_U8_BLK40", "seams",
             _sub_once(r"(const gm::ImmaU4DenseMeta\* u4 = gm::imma_lookup_u4_dense\(wo_p\);)", r"\1\n    if (gm::imma_lookup_u8(wo_p)) return true;"),
             "R1_CAN_PH128_U8_FORBIDDEN"),
            ("M07_LIN_RAW_STILL_ROWS_LE_8_ON_HIP", "seams",
             _sub_once(r"rows >= 1 && rows <= 16", "rows >= 1 && rows <= 8"),
             "R1_LIN_RAW_HIP_ROWS16_MISSING"),
            ("M08_MUSA_ROWS_RELAXED_TO_32", "seams",
             _sub_once(r"(#else\n\s*if \(!wo_p \|\| rows < 1 \|\| rows > )16", r"\g<1>32"),
             "R1_MUSA_ROWS8_CONTRACT_BROKEN"),
            ("M09_KERNEL_LEAK_TO_MUSA", "u4",
             _sub_once(r"#if defined\(STRATA_USE_HIP\) \|\| defined\(__HIP_PLATFORM_AMD__\)", "#if 1"),
             "R2_KERNEL_LEAK_MUSA"),
            ("M10_HSCALE_IN_SMEM_OVER_16K", "u4",
             _sub_once(r"(__shared__ uint32_t smem\[R \* SX_STRIDE\];)", r"\1\n    __shared__ float s_hsc[128];"),
             "R2_FORBIDDEN_META_IN_SMEM"),
            ("M11_DROP_UNROLL_1_ON_KT", "u4",
             _sub_once(r"#pragma unroll 1\n(\s*for \(int kt = 0; kt < k128; \+\+kt\))", r"\1"),
             "R2_KT_UNROLL_1_MISSING"),
        )
        for mid, kind, mutator, expected_rule in static_env_mutants:
            with self.subTest(mutant=mid):
                if kind == "seams":
                    mut = mutator(GOLDEN_SEAMS)
                    self.assertIsNotNone(mut, f"{mid}: mutator was a no-op")
                    rules = {f.rule for f in audit_r1_seams(mut)}  # type: ignore[arg-type]
                elif kind == "seams_env":
                    mut = mutator(GOLDEN_SEAMS)
                    self.assertIsNotNone(mut, f"{mid}: mutator was a no-op")
                    rules = {f.rule for f in run_live_env_probes(mut)}  # type: ignore[arg-type]
                else:
                    mut = mutator(GOLDEN_U4)
                    self.assertIsNotNone(mut, f"{mid}: mutator was a no-op")
                    rules = {f.rule for f in audit_r2_u4_experts(mut)}  # type: ignore[arg-type]
                self.assertIn(expected_rule, rules, f"{mid} SURVIVED! got rules={sorted(rules)}")

        # 3. Live 128-thread ASan+UBSan runtime mutants (4) — prove silent numerical & OOB bugs are killed!
        live_mutants: Sequence[Tuple[str, Callable[[str], Optional[str]]]] = (
            ("M12_LIVE_128T_HBIAS_ADDED_4X",
             _sub_once(r"\(\(k4 == 0\) \? h_bias\[hi\] : 0\)", "h_bias[hi]")),
            ("M13_LIVE_128T_TAIL_ROW_OOB_HSCALE",
             _sub_once(r"(const uint32_t wsu7 = wsu_g << 7;[\s\S]*?)const int ri = min\(row_base \+ r, rows - 1\);",
                       r"\1const int ri = row_base + r;")),
            ("M14_LIVE_128T_WRONG_Y_ROW_BASE",
             _sub_once(r"float\* y_base = y \+ size_t\(row_base\) \* ldo;", "float* y_base = y;")),
            ("M15_LIVE_128T_DROP_NOUT_GUARD",
             _sub_once(r"if \(row < logical_n_out\)", "if (true)")),
        )
        for mid, mutator in live_mutants:
            with self.subTest(mutant=mid):
                mut = mutator(GOLDEN_U4)
                self.assertIsNotNone(mut, f"{mid}: mutator was a no-op")
                fs = run_live_128t_oracle(mut, sanitize=True)  # type: ignore[arg-type]
                self.assertTrue(
                    any(f.rule == "R3_SIM_ORACLE_FAIL" for f in fs),
                    f"{mid} SURVIVED live 128T ASan+UBSan oracle! got {fs}",
                )


if __name__ == "__main__":
    unittest.main()
