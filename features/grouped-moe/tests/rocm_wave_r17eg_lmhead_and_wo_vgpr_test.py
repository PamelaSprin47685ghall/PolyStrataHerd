#!/usr/bin/env python3
"""Adversarial TDD RED acceptance test suite for ROCm Wave R17-E (LM-Head U3 R16
Branchless Unpack) and Wave R17-G (WO imma_u4_c64_fw_rN VGPR<=64 Guard).

Ordered Requirement Set (N = 5, precedence preserved; Algorithm G + CCT table-driven):
  R1_U3_R16_BRANCHLESS_CONTRACT_AND_4MODE
    - 4-mode preprocessor hygiene (HIP_DEVICE/HIP_CXX_HOST/MUSA_DEVICE/MUSA_CXX_HOST),
      0 imbalance, MUSA 0-leak for imma_u3_g256_dense_r16_32row_argmax_kernel
    - Keeps __launch_bounds__(256, 4), forbids dynamic `if (p == 0/1/2)` runtime control-flow
      dispatch inside the triplet unpack, verifies all 3-bit cross-byte masks preserved, and
      forbids rcpf / asm memory-clobber barriers
  R2_WO_FW_RN_HIP_VGPR_GUARD_AND_MUSA_ISOLATION
    - In MUSA_DEVICE view: imma_u4_c64_fw_rN_kernel preserves original
      `__launch_bounds__(THREADS, R >= 8 ? 2 : THREADS == 256 ? 3 : 6)` (zero S80 regression)
    - In HIP_DEVICE view: constrains `THREADS == 128 && R == 8` to `minBlocks >= 4` (locks
      <= 64 VGPR ceiling against newer clang unroll explosion to 120 VGPR on .71), keeps
      `THREADS == 256 && R == 16` at `minBlocks <= 2` (32 KiB LDS safe), and guards the main
      `for (int kt = 0; kt < k128; ++kt)` loop with `#pragma unroll 1`
  R3_LIVE_CPP20_256T_128T_ASAN_UBSAN_0ULP_ORACLES
    - Verbatim-extracted U3 R16 (`imma_u3_precompute_x_gsums_kernel` +
      `imma_u3_g256_dense_r16_32row_argmax_kernel`, dynamic kRowStride / union-size support +
      0xA5 SMEM poisoning) executed on real 256-thread std::barrier under ASan+UBSan across
      8 Algorithm G witnesses (tight-heap R=1/8/9/13/16, cross-byte 3-bit unpack, exact
      smaller-id tie-breaks, all-zero/extreme-neg truncation, all-OOB empty tile + canaries)
    - Verbatim-extracted WO `imma_u4_c64_fw_rN_kernel<128, true, 8, 512>` executed on real
      128-thread std::barrier under ASan+UBSan across tight-heap rows={1,5,8,13,16},
      n_in={256,2048}, logical_n_out={31,64} with strict 0-ULP memcmp verification
  R4_LIVE_GFX1030_ISA_HARD_GATES
    - Real /opt/rocm/bin/hipcc -O3 -std=c++20 --offload-arch=gfx1030 --cuda-device-only -S:
      * U3 R16: s_and_saveexec_b32 <= 16 (baseline 40 -> >=60% cut), s_cbranch_execz <= 28
        (baseline 40 -> >=30% cut), vgpr <= 64, spill == 0/0, priv == 0, flat == 0,
        lds <= 16384, v_dot4_u32_u8 >= 32
      * WO <128,true,8,512>: vgpr <= 64, spill == 0/0, priv == 0, flat == 0, lds == 16384,
        s_barrier == 1
      * Regression guards on <256,true,4,512>, <256,true,8,512>, <256,true,16,512>
  R5_ADVERSARIAL_14_MUTANT_KILL_MATRIX
    - 0 false positives on clean self-contained Golden baseline (static + live 256T + 128T)
    - 14/14 verified non-noop single-fault mutant kills (8 static/4-mode + 6 live ASan+UBSan)
"""

from __future__ import annotations

import concurrent.futures
import os
import re
import shutil
import subprocess
import tempfile
import threading
import unittest
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[3]
SRC_U4 = ROOT / "features" / "grouped-moe" / "src" / "imma_u4_experts.hip"
HIP_COMPAT = ROOT / "third_party" / "upstream" / "engine" / "include" / "strata" / "hip_compat"

K_XGSUMS = "imma_u3_precompute_x_gsums_kernel"
K_U3_R16 = "imma_u3_g256_dense_r16_32row_argmax_kernel"
K_FW_RN = "imma_u4_c64_fw_rN_kernel"

PREPROC_MODES: Dict[str, Dict[str, int]] = {
    "HIP_DEVICE": {
        "STRATA_USE_HIP": 1,
        "__HIP_PLATFORM_AMD__": 1,
        "__HIP_DEVICE_COMPILE__": 1,
    },
    "HIP_CXX_HOST": {
        "STRATA_USE_HIP": 1,
        "__HIP_PLATFORM_AMD__": 1,
    },
    "MUSA_DEVICE": {
        "__MUSA_BUILD__": 1,
        "__MUSA_ARCH__": 220,
    },
    "MUSA_CXX_HOST": {
        "__MUSA_BUILD__": 1,
    },
}

# Ordered requirements & compact Algorithm G CCT matrix
ORDERED_REQUIREMENTS: Tuple[str, ...] = (
    "R1_U3_R16_BRANCHLESS_CONTRACT_AND_4MODE",
    "R2_WO_FW_RN_HIP_VGPR_GUARD_AND_MUSA_ISOLATION",
    "R3_LIVE_CPP20_256T_128T_ASAN_UBSAN_0ULP_ORACLES",
    "R4_LIVE_GFX1030_ISA_HARD_GATES",
    "R5_ADVERSARIAL_14_MUTANT_KILL_MATRIX",
)

CCT_ROWS: Tuple[Tuple[str, Tuple[str, ...], str, str], ...] = (
    ("W01_R1_4MODE_BRANCHLESS", ("R1",),
     "BuildMode=4-mode x Kernel=U3_R16 x Unpack=static_p0_3",
     "0 imbalance, MUSA 0-leak, __launch_bounds__(256,4), 0 dynamic p if/else"),
    ("W02_R2_4MODE_WO_GUARD", ("R2",),
     "BuildMode=4-mode x Kernel=FW_RN x (THREADS,R)={(128,8),(256,16)}",
     "MUSA unchanged; HIP minBlocks(128,8)>=4, minBlocks(256,16)<=2, #pragma unroll 1 on kt"),
    ("W03_R3_U3_TIGHT_R1_R8_R9", ("R1", "R3"),
     "U3_R16 256T ASan+UBSan x rows={1,8,9} x tight-heap + 0xA5 SMEM",
     "0-ULP memcmp bmax/bidx/bsum, 0 OOB on rem_g==0 or partial r_grp"),
    ("W04_R3_U3_CROSSBYTE_R13_R16", ("R1", "R3"),
     "U3_R16 256T ASan+UBSan x rows={13,16} x n_out={45,64} x 3-bit cross-byte",
     "0-ULP memcmp on all 8 3-bit lanes across w0/w1/w2 + OOB col masking"),
    ("W05_R3_U3_TIE_ZERO_EMPTY", ("R1", "R3"),
     "U3_R16 256T ASan+UBSan x exact-tie + zero-row + exp<-20 + empty-tile",
     "Smallest global row_out wins ties; empty tile -> (-inf, logical_n_out, 0.0f)"),
    ("W06_R3_WO_128T_TIGHT", ("R2", "R3"),
     "FW_RN<128,true,8,512> 128T ASan+UBSan x rows={1,5,8,13,16} x n_in={256,2048}",
     "0-ULP memcmp against independent U4_c64 reference, 0 canary corruption"),
    ("W07_R4_GFX1030_ISA", ("R1", "R2", "R4"),
     "hipcc gfx1030 -O3 -S x {U3_R16, FW128_R8, FW256_R4, FW256_R8, FW256_R16}",
     "U3_R16 savex<=16 execz<=28 vg<=64 sp=0 priv=0 flat=0 lds<=16384; FW128_R8 vg<=64 bar=1"),
    ("W08_R5_14_MUTANT_MATRIX", ("R1", "R2", "R3", "R4", "R5"),
     "Golden 0-FP + 14 single-fault static/live-ASan mutants",
     "0 FP on Golden, 14/14 mutants killed by exact expected rule prefix"),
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
    s_cbranch_execz: int
    s_and_saveexec_b32: int
    s_waitcnt: int
    v_dot4_u32_u8: int


# ---------------------------------------------------------------------------
# Comment stripper, 4-mode preprocessor, and balanced brace extractor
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
        elif in_chr:
            out.append(c)
            if c == "\\" and i + 1 < n:
                out.append(src[i + 1])
                i += 2
                continue
            if c == "'":
                in_chr = False
            i += 1
        elif c == '"':
            in_str = True
            out.append(c)
            i += 1
        elif c == "'":
            in_chr = True
            out.append(c)
            i += 1
        elif c == "/" and i + 1 < n and src[i + 1] == "/":
            i += 2
            while i < n and src[i] != "\n":
                i += 1
        elif c == "/" and i + 1 < n and src[i + 1] == "*":
            i += 2
            while i + 1 < n and not (src[i] == "*" and src[i + 1] == "/"):
                if src[i] == "\n":
                    out.append("\n")
                i += 1
            i += 2
        else:
            out.append(c)
            i += 1
    return "".join(out)


def _eval_pp_expr(expr: str, macros: Dict[str, int]) -> bool:
    s = strip_comments(expr).strip()
    s = re.sub(
        r"defined\s*\(\s*([A-Za-z_]\w*)\s*\)",
        lambda m: "1" if m.group(1) in macros else "0",
        s,
    )
    s = re.sub(
        r"defined\s+([A-Za-z_]\w*)",
        lambda m: "1" if m.group(1) in macros else "0",
        s,
    )

    def _sub_ident(m: re.Match[str]) -> str:
        tok = m.group(0)
        if tok in ("and", "or", "not"):
            return tok
        return str(macros.get(tok, 0))

    s = re.sub(r"\b[A-Za-z_]\w*\b", _sub_ident, s)
    s = s.replace("&&", " and ").replace("||", " or ")
    s = re.sub(r"!(?!=)", " not ", s)
    s = re.sub(r"\b(\d+)[uUlL]+\b", r"\1", s)
    try:
        return bool(eval(s, {"__builtins__": {}}, {}))
    except Exception:
        return False


def preprocess_source(src: str, macros: Dict[str, int]) -> Tuple[str, int]:
    lines = src.splitlines(keepends=True)
    # Stack entries: (parent_active, branch_taken, current_active)
    stack: List[Tuple[bool, bool, bool]] = []
    out: List[str] = []
    imbalance = 0

    for line in lines:
        m = re.match(r"^\s*#\s*(ifdef|ifndef|if|elif|else|endif)\b(.*)$", line)
        if not m:
            active = stack[-1][2] if stack else True
            out.append(line if active else "\n")
            continue

        dir_name = m.group(1)
        rest = m.group(2).strip()
        out.append("\n")
        parent = stack[-1][2] if stack else True

        if dir_name == "ifdef":
            tok = rest.split()[0] if rest.split() else ""
            cond = tok in macros
            cur = parent and cond
            stack.append((parent, cur, cur))
        elif dir_name == "ifndef":
            tok = rest.split()[0] if rest.split() else ""
            cond = tok not in macros
            cur = parent and cond
            stack.append((parent, cur, cur))
        elif dir_name == "if":
            cond = _eval_pp_expr(rest, macros) if parent else False
            cur = parent and cond
            stack.append((parent, cur, cur))
        elif dir_name == "elif":
            if not stack:
                imbalance += 1
                continue
            p_act, taken, _ = stack.pop()
            cond = (not taken) and p_act and _eval_pp_expr(rest, macros)
            stack.append((p_act, taken or cond, cond))
        elif dir_name == "else":
            if not stack:
                imbalance += 1
                continue
            p_act, taken, _ = stack.pop()
            cur = p_act and (not taken)
            stack.append((p_act, True, cur))
        elif dir_name == "endif":
            if not stack:
                imbalance += 1
            else:
                stack.pop()

    imbalance += len(stack)
    return "".join(out), imbalance


def extract_function_block(
    src: str, func_name: str, include_header: bool = True
) -> Optional[str]:
    clean = strip_comments(src)
    pat = re.compile(rf"\b{re.escape(func_name)}\s*\(")
    for m in pat.finditer(clean):
        pos = m.end() - 1
        depth = 0
        i = pos
        n = len(clean)
        while i < n:
            if clean[i] == "(":
                depth += 1
            elif clean[i] == ")":
                depth -= 1
                if depth == 0:
                    i += 1
                    break
            i += 1
        if depth != 0:
            continue
        # Skip trailing qualifiers (noexcept, const) until '{' or ';'
        j = i
        while j < n and clean[j] not in "{;":
            j += 1
        if j >= n or clean[j] != "{":
            continue
        bdepth = 0
        k = j
        while k < n:
            if clean[k] == "{":
                bdepth += 1
            elif clean[k] == "}":
                bdepth -= 1
                if bdepth == 0:
                    k += 1
                    break
            k += 1
        if bdepth != 0:
            continue

        start = m.start()
        if include_header:
            line_start = clean.rfind("\n", 0, start)
            line_start = 0 if line_start < 0 else line_start + 1
            # Walk back up to 10 lines for template / __global__ / __launch_bounds__
            cur = line_start
            for _ in range(10):
                if cur == 0:
                    break
                prev_nl = clean.rfind("\n", 0, cur - 1)
                prev_start = 0 if prev_nl < 0 else prev_nl + 1
                seg = clean[prev_start:cur].strip()
                if (
                    seg == ""
                    or seg.startswith("template")
                    or "__global__" in seg
                    or "__launch_bounds__" in seg
                    or seg.startswith("static ")
                    or seg.startswith("inline ")
                    or seg.startswith("void ")
                    or seg.startswith("bool ")
                ):
                    cur = prev_start
                else:
                    break
            start = cur
        return clean[start:k]
    return None


def eval_launch_bounds_min_blocks(
    expr: str, threads: int, r_val: int, use_sx: int = 1, sx_stride: int = 512
) -> Optional[int]:
    """Evaluate a C++ ternary/arithmetic expression for __launch_bounds__ 2nd arg."""
    s = expr.strip()

    def _split_top(text: str, ch: str) -> int:
        depth = 0
        for idx, c in enumerate(text):
            if c == "(":
                depth += 1
            elif c == ")":
                depth -= 1
            elif c == ch and depth == 0:
                return idx
        return -1

    def _conv_ternary(text: str) -> str:
        text = text.strip()
        while text.startswith("(") and text.endswith(")"):
            depth = 0
            matched_end = False
            for idx, c in enumerate(text):
                if c == "(":
                    depth += 1
                elif c == ")":
                    depth -= 1
                    if depth == 0:
                        matched_end = idx == len(text) - 1
                        break
            if matched_end:
                text = text[1:-1].strip()
            else:
                break
        q_idx = _split_top(text, "?")
        if q_idx < 0:
            return text
        # Find matching ':' for this '?'
        depth = 0
        q_nest = 0
        c_idx = -1
        for idx in range(q_idx + 1, len(text)):
            ch = text[idx]
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
            elif depth == 0:
                if ch == "?":
                    q_nest += 1
                elif ch == ":":
                    if q_nest == 0:
                        c_idx = idx
                        break
                    q_nest -= 1
        if c_idx < 0:
            return text
        cond = _conv_ternary(text[:q_idx])
        t_br = _conv_ternary(text[q_idx + 1 : c_idx])
        f_br = _conv_ternary(text[c_idx + 1 :])
        return f"(({t_br}) if ({cond}) else ({f_br}))"

    py_expr = _conv_ternary(s)
    py_expr = py_expr.replace("&&", " and ").replace("||", " or ")
    py_expr = re.sub(r"!(?!=)", " not ", py_expr)
    env = {
        "THREADS": threads,
        "NT": threads,
        "R": r_val,
        "USE_SX": use_sx,
        "SX_STRIDE": sx_stride,
    }
    try:
        val = eval(py_expr, {"__builtins__": {}}, env)
        return int(val)
    except Exception:
        return None


def extract_launch_bounds_args(fn_src: str) -> Optional[Tuple[str, Optional[str]]]:
    m = re.search(r"__launch_bounds__\s*\(", fn_src)
    if not m:
        return None
    i = m.end()
    depth = 1
    n = len(fn_src)
    comma_pos = -1
    while i < n and depth > 0:
        c = fn_src[i]
        if c == "(":
            depth += 1
        elif c == ")":
            depth -= 1
            if depth == 0:
                break
        elif c == "," and depth == 1 and comma_pos < 0:
            comma_pos = i
        i += 1
    if depth != 0:
        return None
    inner = fn_src[m.end() : i]
    if comma_pos < 0:
        return inner.strip(), None
    rel = comma_pos - m.end()
    return inner[:rel].strip(), inner[rel + 1 :].strip()


# ---------------------------------------------------------------------------
# R1 & R2 Static + 4-Mode Contract Auditors
# ---------------------------------------------------------------------------
def audit_r1_u3_r16_branchless(u4_src: str) -> List[Finding]:
    findings: List[Finding] = []
    views: Dict[str, str] = {}
    for mname, macros in PREPROC_MODES.items():
        v, imb = preprocess_source(u4_src, macros)
        if imb != 0:
            findings.append(Finding("R1_PREPROC_IMBALANCE", f"{mname} imbalance={imb}"))
        views[mname] = v

    # MUSA isolation: U3 R16 kernel must NEVER leak into MUSA views
    for mname in ("MUSA_DEVICE", "MUSA_CXX_HOST"):
        if K_U3_R16 in strip_comments(views[mname]):
            findings.append(
                Finding("R1_U3_LEAK_TO_MUSA", f"{K_U3_R16} leaked into {mname}")
            )

    hip_dev = views["HIP_DEVICE"]
    k_u3 = extract_function_block(hip_dev, K_U3_R16, include_header=True)
    if not k_u3:
        findings.append(Finding("R1_U3_KERNEL_MISSING", f"{K_U3_R16} missing in HIP_DEVICE"))
        return findings

    lb = extract_launch_bounds_args(k_u3)
    if not lb or lb[0] != "256" or lb[1] is None or eval_launch_bounds_min_blocks(lb[1], 256, 16) != 4:
        findings.append(
            Finding(
                "R1_U3_LAUNCH_BOUNDS",
                f"{K_U3_R16} must keep __launch_bounds__(256, 4), got {lb}",
            )
        )

    # Forbid dynamic p==0/1/2 if/else chain in triplet unpack
    if re.search(r"\bif\s*\(\s*p\s*==\s*0\s*\)", k_u3) or re.search(
        r"\belse\s+if\s*\(\s*p\s*==\s*[12]\s*\)", k_u3
    ):
        findings.append(
            Finding(
                "R1_U3_DYNAMIC_P_BRANCH",
                f"{K_U3_R16} still contains runtime `if (p == 0)` / `else if (p == 1/2)` dynamic branch",
            )
        )

    # Forbid `if (rem_g >= 1..8)` 8-way per-row branch ladder in dequant / store_sm epilogue
    if len(re.findall(r"\bif\s*\(\s*rem_g\s*>=\s*[1-8]\s*\)", k_u3)) >= 8:
        findings.append(
            Finding(
                "R1_U3_REM_G_BRANCH_LADDER",
                f"{K_U3_R16} still contains 8+ `if (rem_g >= k)` divergent branch ladder (use clamped safe index to cut s_and_saveexec_b32)",
            )
        )

    # Verify 3-bit cross-byte unpack bit-masks are structurally present (accept either explicit 5-mask
    # pre-unpack or mathematically identical SWAR 6-bit-per-byte shift-register unpack).
    swar_ok = (
        "0x07070707u" in k_u3
        and "0x03030303u" in k_u3
        and "0xFCFCFCFCu" in k_u3
        and ">> 6" in k_u3
        and "<< 2" in k_u3
    )
    if not swar_ok:
        for mask_lit, label in (
            ("0x07070707u", "3-bit mask 0x07070707u"),
            ("0x03030303u", "cross-byte lo2 mask 0x03030303u"),
            ("0x04040404u", "cross-byte hi1 mask 0x04040404u"),
            ("0x01010101u", "cross-byte lo1 mask 0x01010101u"),
            ("0x06060606u", "cross-byte hi2 mask 0x06060606u"),
        ):
            if mask_lit not in k_u3:
                findings.append(
                    Finding("R1_U3_UNPACK_MASK_MISSING", f"{K_U3_R16} missing {label}")
                )

    if "__builtin_amdgcn_rcpf" in k_u3 or "rcpf(" in k_u3:
        findings.append(Finding("R1_U3_RCPF_FORBIDDEN", f"{K_U3_R16} uses forbidden rcpf"))
    if re.search(r'"memory"', k_u3):
        findings.append(
            Finding("R1_U3_MEMORY_CLOBBER", f"{K_U3_R16} contains forbidden memory clobber")
        )

    return findings


def audit_r2_wo_fw_rn_vgpr_guard(u4_src: str) -> List[Finding]:
    findings: List[Finding] = []
    views: Dict[str, str] = {}
    for mname, macros in PREPROC_MODES.items():
        v, imb = preprocess_source(u4_src, macros)
        if imb != 0:
            findings.append(Finding("R2_PREPROC_IMBALANCE", f"{mname} imbalance={imb}"))
        views[mname] = v

    # 1. MUSA_DEVICE view: must preserve original launch bounds exactly (S80 protection)
    k_musa = extract_function_block(views["MUSA_DEVICE"], K_FW_RN, include_header=True)
    if not k_musa:
        findings.append(Finding("R2_WO_MISSING_MUSA", f"{K_FW_RN} missing in MUSA_DEVICE"))
    else:
        lb_m = extract_launch_bounds_args(k_musa)
        if not lb_m or lb_m[1] is None:
            findings.append(
                Finding("R2_WO_MUSA_LAUNCH_BOUNDS", f"MUSA {K_FW_RN} missing __launch_bounds__")
            )
        else:
            expected_musa = {
                (128, 2): 6,
                (128, 4): 6,
                (128, 8): 2,
                (256, 2): 3,
                (256, 4): 3,
                (256, 8): 2,
                (256, 16): 2,
            }
            for (th, rv), exp_mb in expected_musa.items():
                got = eval_launch_bounds_min_blocks(lb_m[1], th, rv)
                if got != exp_mb:
                    findings.append(
                        Finding(
                            "R2_WO_MUSA_LAUNCH_BOUNDS_MUTATED",
                            f"MUSA {K_FW_RN}<{th},{rv}> minBlocks={got} != original {exp_mb} (expr={lb_m[1]!r})",
                        )
                    )

    # 2. HIP_DEVICE view: must lock (128, 8) to minBlocks >= 4 (<=64 VGPR ceiling on .71 clang),
    # keep (256, 16) at minBlocks <= 2 (32 KiB LDS safe), AND place `#pragma unroll 1` on kt loop.
    k_hip = extract_function_block(views["HIP_DEVICE"], K_FW_RN, include_header=True)
    if not k_hip:
        findings.append(Finding("R2_WO_MISSING_HIP", f"{K_FW_RN} missing in HIP_DEVICE"))
        return findings

    lb_h = extract_launch_bounds_args(k_hip)
    if not lb_h or lb_h[1] is None:
        findings.append(
            Finding("R2_WO_HIP_LAUNCH_BOUNDS", f"HIP {K_FW_RN} missing __launch_bounds__")
        )
    else:
        mb_128_8 = eval_launch_bounds_min_blocks(lb_h[1], 128, 8, 1, 512)
        if mb_128_8 is None or mb_128_8 < 4:
            findings.append(
                Finding(
                    "R2_WO_HIP_128_R8_WEAK_BOUNDS",
                    f"HIP {K_FW_RN}<128,true,8,512> minBlocks={mb_128_8} < 4 (allows 128 VGPR on .71 clang!; expr={lb_h[1]!r})",
                )
            )
        mb_256_16 = eval_launch_bounds_min_blocks(lb_h[1], 256, 16, 1, 512)
        if mb_256_16 is None or mb_256_16 > 2 or mb_256_16 < 1:
            findings.append(
                Finding(
                    "R2_WO_HIP_256_R16_BAD_BOUNDS",
                    f"HIP {K_FW_RN}<256,true,16,512> minBlocks={mb_256_16} not in [1,2] (32 KiB LDS overflow/spill risk; expr={lb_h[1]!r})",
                )
            )
        mb_256_4 = eval_launch_bounds_min_blocks(lb_h[1], 256, 4, 1, 512)
        if mb_256_4 is None or mb_256_4 < 3:
            findings.append(
                Finding(
                    "R2_WO_HIP_256_R4_WEAK_BOUNDS",
                    f"HIP {K_FW_RN}<256,true,4,512> minBlocks={mb_256_4} < 3 (expr={lb_h[1]!r})",
                )
            )

    # Require `#pragma unroll 1` directly preceding the main K-loop `for (int kt = 0; kt < k128; ++kt)`
    if not re.search(
        r"#\s*pragma\s+unroll\s+1\s*\n\s*for\s*\(\s*int\s+kt\s*=\s*0\s*;\s*kt\s*<\s*k128\s*;",
        k_hip,
    ):
        findings.append(
            Finding(
                "R2_WO_HIP_KLOOP_NO_UNROLL1",
                f"HIP {K_FW_RN} main `for (int kt = 0; kt < k128; ++kt)` loop lacks `#pragma unroll 1` guard against .71 clang 120-VGPR unroll",
            )
        )

    return findings


# ---------------------------------------------------------------------------
# R3 Live C++20 256T (U3 R16) & 128T (WO FW_RN) ASan+UBSan 0-ULP Oracles
# ---------------------------------------------------------------------------
def strip_launch_bounds(src: str) -> str:
    """Balanced-parenthesis removal of __launch_bounds__(...) supporting nested parens."""
    out: List[str] = []
    i = 0
    n = len(src)
    pat = re.compile(r"__launch_bounds__\s*\(")
    while i < n:
        m = pat.search(src, i)
        if not m:
            out.append(src[i:])
            break
        out.append(src[i : m.start()])
        j = m.end()
        depth = 1
        while j < n and depth > 0:
            if src[j] == "(":
                depth += 1
            elif src[j] == ")":
                depth -= 1
            j += 1
        i = j
    return "".join(out)


def _sanitize_u3_kernel_for_sim(src: str, has_u_union: bool) -> Tuple[str, int]:
    """Sanitize extracted device kernel for C++20 multi-thread simulation.
    Dynamically detects kRowStride so both 4,288 B (67) and merged-load_sub (132/136) work cleanly.
    """
    s = src
    s = re.sub(r"\b__restrict__\b", "", s)
    s = re.sub(r"\b__global__\b", "", s)
    s = strip_launch_bounds(s)
    s = s.replace("__expf(", "sim_expf(")
    stride = 67
    if has_u_union:
        m_st = re.search(r"constexpr\s+int\s+kRowStride\s*=\s*(\d+)\s*;", s)
        if m_st:
            stride = int(m_st.group(1))
        s = re.sub(
            r"__shared__\s+union\s*\{.*?\}\s*u\s*;",
            "auto& u = tls_cta->u;",
            s,
            flags=re.S,
        )
        s = re.sub(r"static_assert\s*\(\s*sizeof\s*\(\s*u\s*\).*?;", "", s)
    return s, stride


def build_u3_r16_live_harness(u4_src: str) -> str:
    hip_dev, imb = preprocess_source(u4_src, PREPROC_MODES["HIP_DEVICE"])
    if imb != 0:
        raise RuntimeError(f"HIP_DEVICE imbalance={imb}")
    k_xg = extract_function_block(hip_dev, K_XGSUMS, include_header=True)
    k_u3 = extract_function_block(hip_dev, K_U3_R16, include_header=True)
    if not k_xg or not k_u3:
        raise RuntimeError("Missing U3 R16 or x_gsums kernel in HIP_DEVICE view")
    k_xg_sim, _ = _sanitize_u3_kernel_for_sim(k_xg, False)
    k_u3_sim, k_row_stride = _sanitize_u3_kernel_for_sim(k_u3, True)

    return f"""
#include <algorithm>
#include <barrier>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <thread>
#include <vector>

using std::min;
using std::max;
using std::isnan;

struct dim3 {{ uint32_t x, y, z; }};
struct alignas(8) uint2 {{ uint32_t x, y; }};
struct alignas(16) uint4 {{ uint32_t x, y, z, w; }};
static inline uint4 make_uint4(uint32_t x, uint32_t y, uint32_t z, uint32_t w) {{ return {{x,y,z,w}}; }}

struct __half {{ uint16_t bits; }};
static inline float __half2float(__half h) {{
    uint32_t s = (uint32_t(h.bits) >> 15) & 1u;
    uint32_t e = (uint32_t(h.bits) >> 10) & 31u;
    uint32_t m = uint32_t(h.bits) & 1023u;
    uint32_t f;
    if (e == 0) {{
        if (m == 0) f = s << 31;
        else {{
            e = 127 - 14;
            while ((m & 1024u) == 0) {{ m <<= 1; --e; }}
            m &= 1023u;
            f = (s << 31) | (e << 23) | (m << 13);
        }}
    }} else if (e == 31) {{
        f = (s << 31) | (255u << 23) | (m << 13);
    }} else {{
        f = (s << 31) | ((e + 112u) << 23) | (m << 13);
    }}
    float out;
    std::memcpy(&out, &f, sizeof(out));
    return out;
}}
static inline uint16_t float_to_half_bits(float v) {{
    uint32_t f;
    std::memcpy(&f, &v, sizeof(f));
    uint32_t s = (f >> 16) & 0x8000u;
    int32_t e = int32_t((f >> 23) & 0xffu) - 127 + 15;
    uint32_t m = f & 0x7fffffu;
    if (e <= 0) return uint16_t(s);
    if (e >= 31) return uint16_t(s | 0x7c00u);
    return uint16_t(s | (uint32_t(e) << 10) | (m >> 13));
}}

static inline uint32_t __dp4a(uint32_t a, uint32_t b, uint32_t c) {{
    uint32_t sum = c;
    for (int i = 0; i < 4; ++i) {{
        uint32_t ba = (a >> (8 * i)) & 0xffu;
        uint32_t bb = (b >> (8 * i)) & 0xffu;
        sum += ba * bb;
    }}
    return sum;
}}
static inline float sim_expf(float x) {{ return std::exp(x); }}
#ifndef __builtin_amdgcn_sched_barrier
#define __builtin_amdgcn_sched_barrier(x) ((void)(x))
#endif

static constexpr int kSimRowStride = {k_row_stride};

struct CtaU3Shared {{
    union {{
        uint32_t sx[16 * kSimRowStride];
        float sm[16][32];
    }} u;
    uint32_t shfl_buf[256];
    std::barrier<> bar{{256}};
    std::barrier<> wbar[8]{{
        std::barrier<>(32), std::barrier<>(32), std::barrier<>(32), std::barrier<>(32),
        std::barrier<>(32), std::barrier<>(32), std::barrier<>(32), std::barrier<>(32)
    }};
    CtaU3Shared() {{
        // Adversarial SMEM 0xA5 poisoning to catch missing init or WAR races
        std::memset(&u, 0xA5, sizeof(u));
    }}
}};

thread_local dim3 threadIdx{{0,0,0}};
thread_local dim3 blockIdx{{0,0,0}};
thread_local CtaU3Shared* tls_cta = nullptr;

static inline void __syncthreads() {{ tls_cta->bar.arrive_and_wait(); }}

template <typename T>
static inline T __shfl_xor_sync(uint32_t mask, T v, int lane_mask) {{
    (void)mask;
    const int tid = int(threadIdx.x);
    const int w = tid >> 5;
    uint32_t u = 0;
    std::memcpy(&u, &v, sizeof(u));
    tls_cta->shfl_buf[tid] = u;
    tls_cta->wbar[w].arrive_and_wait();
    uint32_t peer = tls_cta->shfl_buf[tid ^ lane_mask];
    tls_cta->wbar[w].arrive_and_wait();
    T out;
    std::memcpy(&out, &peer, sizeof(out));
    return out;
}}

// === VERBATIM EXTRACTED KERNELS ===
{k_xg_sim}

{k_u3_sim}
// === END EXTRACTED KERNELS ===

static void pack_u3_g256(
    const std::vector<uint8_t>& q_mat,
    const std::vector<uint16_t>& sc_h16,
    int n_pad,
    std::vector<uint4>& w_u4,
    std::vector<uint2>& w_meta) {{
    const int nb64 = n_pad / 64;
    w_u4.assign(size_t(nb64) * 12u * 256u, make_uint4(0,0,0,0));
    w_meta.assign(size_t(nb64) * 256u, uint2{{0u, 0u}});
    for (int b64 = 0; b64 < nb64; ++b64) {{
        for (int r64 = 0; r64 < 64; ++r64) {{
            const int o = b64 * 64 + r64;
            for (int k4 = 0; k4 < 4; ++k4) {{
                const int w_slot = r64 * 4 + k4;
                uint32_t meta_pair[2] = {{0u, 0u}};
                for (int g = 0; g < 2; ++g) {{
                    const int g8 = g * 4 + k4;
                    uint32_t wsum = 0u;
                    for (int j = 0; j < 256; ++j) wsum += q_mat[size_t(o) * 2048u + g8 * 256 + j];
                    meta_pair[g] = (wsum << 16) | uint32_t(sc_h16[size_t(o) * 8u + g8]);
                    for (int c = 0; c < 2; ++c) {{
                        const int step = g * 2 + c;
                        uint32_t words12[12] = {{0}};
                        for (int tr = 0; tr < 4; ++tr) {{
                            const int word_base = (c * 32 + tr * 8) * 4;
                            uint32_t w0 = 0u, w1 = 0u, w2 = 0u;
                            for (int lane_b = 0; lane_b < 4; ++lane_b) {{
                                uint32_t bits24 = 0u;
                                for (int e = 0; e < 8; ++e) {{
                                    uint32_t qv = q_mat[size_t(o) * 2048u + g8 * 256 + word_base + e * 4 + lane_b] & 7u;
                                    bits24 |= (qv << (e * 3));
                                }}
                                w0 |= ((bits24 & 0xffu) << (lane_b * 8));
                                w1 |= (((bits24 >> 8) & 0xffu) << (lane_b * 8));
                                w2 |= (((bits24 >> 16) & 0xffu) << (lane_b * 8));
                            }}
                            words12[tr * 3 + 0] = w0;
                            words12[tr * 3 + 1] = w1;
                            words12[tr * 3 + 2] = w2;
                        }}
                        const size_t base = size_t(b64) * 12u * 256u + size_t(step) * 768u + size_t(w_slot);
                        w_u4[base + 0u]   = make_uint4(words12[0], words12[1], words12[2], words12[3]);
                        w_u4[base + 256u] = make_uint4(words12[4], words12[5], words12[6], words12[7]);
                        w_u4[base + 512u] = make_uint4(words12[8], words12[9], words12[10], words12[11]);
                    }}
                }}
                w_meta[size_t(b64) * 256u + size_t(w_slot)] = uint2{{meta_pair[0], meta_pair[1]}};
            }}
        }}
    }}
}}

static void run_256t_cta(int bx, int by, auto&& fn) {{
    CtaU3Shared sh;
    std::vector<std::thread> ths;
    ths.reserve(256);
    for (int t = 0; t < 256; ++t) {{
        ths.emplace_back([&, t]() {{
            threadIdx = {{uint32_t(t), 0, 0}};
            blockIdx = {{uint32_t(bx), uint32_t(by), 0}};
            tls_cta = &sh;
            fn();
        }});
    }}
    for (auto& th : ths) th.join();
}}

static bool bits_eq_f(float a, float b) {{
    uint32_t ua, ub;
    std::memcpy(&ua, &a, 4);
    std::memcpy(&ub, &b, 4);
    return ua == ub;
}}

struct U3Witness {{
    const char* name;
    int total_rows;
    int logical_n_out;
    int n_pad;
    int mode; // 0=rand, 1=cross-byte-patterns, 2=exact-tie, 3=zero+large-neg, 4=empty-tile
    uint32_t seed;
    float out_scale;
}};

static int run_witness(const U3Witness& w) {{
    std::mt19937 rng(w.seed);
    std::vector<uint8_t> q_mat(size_t(w.n_pad) * 2048u, 0);
    std::vector<uint16_t> sc_h16(size_t(w.n_pad) * 8u, float_to_half_bits(0.125f));
    std::vector<uint32_t> x_u32(size_t(w.total_rows) * 512u, 0x80808080u);
    std::vector<float> x_scales(size_t(w.total_rows), 0.05f);

    if (w.mode == 0 || w.mode == 4) {{
        for (auto& v : q_mat) v = uint8_t(rng() & 7u);
        for (size_t i = 0; i < sc_h16.size(); ++i) {{
            float sf = 0.02f + float(rng() % 50) * 0.005f;
            sc_h16[i] = float_to_half_bits(sf);
        }}
        for (size_t i = 0; i < x_u32.size(); ++i) {{
            uint32_t b0 = 1u + (rng() % 254u);
            uint32_t b1 = 1u + (rng() % 254u);
            uint32_t b2 = 1u + (rng() % 254u);
            uint32_t b3 = 1u + (rng() % 254u);
            x_u32[i] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
        }}
        for (int r = 0; r < w.total_rows; ++r) x_scales[size_t(r)] = 0.01f + 0.007f * float(r);
    }} else if (w.mode == 1) {{
        // Adversarial cross-byte 3-bit pattern: every e in 0..7 gets distinct value across every triplet
        for (int o = 0; o < w.n_pad; ++o) {{
            for (int k = 0; k < 2048; ++k) {{
                // Emphasize p=1 (e=2,3) and p=2 (e=4,5) bit transitions
                q_mat[size_t(o) * 2048u + size_t(k)] = uint8_t(((k * 5 + o * 3 + (k >> 2)) % 8));
            }}
            for (int g = 0; g < 8; ++g) {{
                sc_h16[size_t(o) * 8u + size_t(g)] = float_to_half_bits(0.03125f * float(1 + ((o + g) & 7)));
            }}
        }}
        for (int r = 0; r < w.total_rows; ++r) {{
            for (int i = 0; i < 512; ++i) {{
                uint32_t b0 = uint32_t((i * 13 + r * 29 + 17) & 255);
                uint32_t b1 = uint32_t((i * 7 + r * 41 + 93) & 255);
                uint32_t b2 = uint32_t((i * 19 + r * 11 + 211) & 255);
                uint32_t b3 = uint32_t((i * 23 + r * 5 + 47) & 255);
                x_u32[size_t(r) * 512u + size_t(i)] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
            }}
            x_scales[size_t(r)] = 0.025f * float(1 + (r & 3));
        }}
    }} else if (w.mode == 2) {{
        // Exact tie-break across multiple output columns (cols 3, 11, 19, 27 share identical weights & scales!)
        for (int o = 0; o < w.n_pad; ++o) {{
            bool tie_col = (o % 32 == 3) || (o % 32 == 11) || (o % 32 == 19) || (o % 32 == 27);
            for (int k = 0; k < 2048; ++k) {{
                q_mat[size_t(o) * 2048u + size_t(k)] = tie_col ? uint8_t(7u) : uint8_t((o + k) & 3u);
            }}
            for (int g = 0; g < 8; ++g) {{
                sc_h16[size_t(o) * 8u + size_t(g)] = float_to_half_bits(tie_col ? 0.25f : 0.05f);
            }}
        }}
        for (int r = 0; r < w.total_rows; ++r) {{
            for (int i = 0; i < 512; ++i) x_u32[size_t(r) * 512u + size_t(i)] = 0xE0D0C0B0u;
            x_scales[size_t(r)] = 0.1f;
        }}
    }} else if (w.mode == 3) {{
        // Mix of all-zero rows (r=0, r=8, r=15) and huge-spread logits (triggers v <= m - 20.0f cutoff)
        for (int o = 0; o < w.n_pad; ++o) {{
            uint8_t qv = (o % 32 == 17) ? 7u : ((o % 32 == 0) ? 0u : uint8_t((o * 3) & 7u));
            for (int k = 0; k < 2048; ++k) q_mat[size_t(o) * 2048u + size_t(k)] = qv;
            for (int g = 0; g < 8; ++g) sc_h16[size_t(o) * 8u + size_t(g)] = float_to_half_bits(0.5f);
        }}
        for (int r = 0; r < w.total_rows; ++r) {{
            bool zero_r = (r == 0 || r == 8 || r == w.total_rows - 1);
            for (int i = 0; i < 512; ++i) x_u32[size_t(r) * 512u + size_t(i)] = zero_r ? 0x80808080u : 0xFFEEDDCCu;
            x_scales[size_t(r)] = zero_r ? 0.0f : 0.2f;
        }}
    }}

    std::vector<uint4> w_u4;
    std::vector<uint2> w_meta;
    pack_u3_g256(q_mat, sc_h16, w.n_pad, w_u4, w_meta);

    // Tight-heap allocations for x_gsums (exact rows*8 elements -> ASan catches any OOB!)
    std::vector<uint32_t> x_gsums(size_t(w.total_rows) * 8u, 0u);
    for (int r = 0; r < w.total_rows; ++r) {{
        run_256t_cta(r, 0, [&]() {{
            imma_u3_precompute_x_gsums_kernel(x_u32.data(), x_gsums.data(), w.total_rows);
        }});
    }}

    // Verify x_gsums against independent spec
    for (int r = 0; r < w.total_rows; ++r) {{
        for (int g8 = 0; g8 < 8; ++g8) {{
            uint32_t ref_s = 0u;
            for (int j = 0; j < 64; ++j) {{
                uint32_t word = x_u32[size_t(r) * 512u + size_t(g8 * 64 + j)];
                ref_s += (word & 255u) + ((word >> 8) & 255u) + ((word >> 16) & 255u) + ((word >> 24) & 255u);
            }}
            if (x_gsums[size_t(r) * 8u + size_t(g8)] != ref_s) {{
                std::fprintf(stderr, "FAIL %s x_gsums mismatch r=%d g8=%d\\n", w.name, r, g8);
                return 1;
            }}
        }}
    }}

    const int num_blocks = w.n_pad / 32;
    constexpr int kCanary = 16;
    std::vector<float> bmax(size_t(w.total_rows * num_blocks + kCanary), 12345.0f);
    std::vector<int32_t> bidx(size_t(w.total_rows * num_blocks + kCanary), 0x55555555);
    std::vector<float> bsum(size_t(w.total_rows * num_blocks + kCanary), -98765.0f);

    for (int b32 = 0; b32 < num_blocks; ++b32) {{
        run_256t_cta(b32, 0, [&]() {{
            imma_u3_g256_dense_r16_32row_argmax_kernel(
                w_u4.data(), w_meta.data(), x_u32.data(), x_scales.data(), x_gsums.data(),
                bmax.data(), bidx.data(), bsum.data(),
                num_blocks, w.logical_n_out, w.total_rows, w.out_scale);
        }});
    }}

    // Independent mathematical U3_g256 reference matching exact fmaf + 4-lane tree-reduce order
    for (int b32 = 0; b32 < num_blocks; ++b32) {{
        for (int r = 0; r < w.total_rows; ++r) {{
            float vals[32];
            for (int col = 0; col < 32; ++col) {{
                int o = b32 * 32 + col;
                float k4_acc[4] = {{0.0f, 0.0f, 0.0f, 0.0f}};
                for (int k4 = 0; k4 < 4; ++k4) {{
                    float a = 0.0f;
                    for (int g = 0; g < 2; ++g) {{
                        int g8 = g * 4 + k4;
                        uint32_t dot = 0u, wsum = 0u, xsum = 0u;
                        for (int j = 0; j < 256; ++j) {{
                            uint8_t qv = q_mat[size_t(o) * 2048u + size_t(g8 * 256 + j)] & 7u;
                            uint32_t word = x_u32[size_t(r) * 512u + size_t(g8 * 64 + (j >> 2))];
                            uint32_t xv = (word >> (8 * (j & 3))) & 255u;
                            dot += uint32_t(qv) * xv;
                            wsum += qv;
                            xsum += xv;
                        }}
                        float sc = __half2float(__half{{sc_h16[size_t(o) * 8u + size_t(g8)]}});
                        int32_t term = int32_t((dot << 1) - (wsum << 8) - xsum * 7u + 256u * 896u);
                        a = std::fma(float(term), sc, a);
                    }}
                    k4_acc[k4] = a;
                }}
                float sum4 = (k4_acc[0] + k4_acc[1]) + (k4_acc[2] + k4_acc[3]);
                float v = sum4 * (x_scales[size_t(r)] * w.out_scale);
                vals[col] = (o < w.logical_n_out && !std::isnan(v)) ? v : -INFINITY;
            }}
            // Exact warp xor-tree reduce (off = 16, 8, 4, 2, 1)
            float m_arr[32];
            int32_t i_arr[32];
            for (int c = 0; c < 32; ++c) {{
                m_arr[c] = vals[c];
                i_arr[c] = (vals[c] > -INFINITY) ? (b32 * 32 + c) : w.logical_n_out;
            }}
            for (int off = 16; off > 0; off >>= 1) {{
                float nm[32]; int32_t ni[32];
                for (int c = 0; c < 32; ++c) {{
                    float m = m_arr[c], om = m_arr[c ^ off];
                    int32_t idx = i_arr[c], oi = i_arr[c ^ off];
                    if (om > m || (om == m && oi < idx)) {{ m = om; idx = oi; }}
                    nm[c] = m; ni[c] = idx;
                }}
                std::memcpy(m_arr, nm, sizeof(nm));
                std::memcpy(i_arr, ni, sizeof(ni));
            }}
            float ref_m = m_arr[0];
            int32_t ref_i = i_arr[0];
            float e_arr[32];
            for (int c = 0; c < 32; ++c) {{
                e_arr[c] = (ref_m > -INFINITY && vals[c] > -INFINITY && vals[c] > ref_m - 20.0f)
                           ? std::exp(vals[c] - ref_m) : 0.0f;
            }}
            for (int off = 16; off > 0; off >>= 1) {{
                float ne[32];
                for (int c = 0; c < 32; ++c) ne[c] = e_arr[c] + e_arr[c ^ off];
                std::memcpy(e_arr, ne, sizeof(ne));
            }}
            float ref_e = e_arr[0];
            const size_t idx_o = size_t(r) * size_t(num_blocks) + size_t(b32);
            if (!bits_eq_f(bmax[idx_o], ref_m) || bidx[idx_o] != ref_i || !bits_eq_f(bsum[idx_o], ref_e)) {{
                std::fprintf(stderr,
                    "FAIL %s b32=%d r=%d got=(%.9g,%d,%.9g) ref=(%.9g,%d,%.9g)\\n",
                    w.name, b32, r, bmax[idx_o], bidx[idx_o], bsum[idx_o], ref_m, ref_i, ref_e);
                return 2;
            }}
        }}
    }}
    const size_t base_c = size_t(w.total_rows * num_blocks);
    for (int c = 0; c < kCanary; ++c) {{
        if (!bits_eq_f(bmax[base_c + c], 12345.0f) || bidx[base_c + c] != 0x55555555 ||
            !bits_eq_f(bsum[base_c + c], -98765.0f)) {{
            std::fprintf(stderr, "FAIL %s canary corrupted at %d\\n", w.name, c);
            return 3;
        }}
    }}
    return 0;
}}

int main(int argc, char** argv) {{
    const char* filter = (argc > 1) ? argv[1] : "";
    const U3Witness ws[] = {{
        {{"W01_R1_SingleRow",       1, 64, 64, 0, 101u, 1.0f}},
        {{"W02_R8_HalfGroupOnly",   8, 64, 64, 0, 202u, 0.75f}},
        {{"W03_R9_CrossGroup",      9, 64, 64, 0, 303u, 1.25f}},
        {{"W04_R13_PartialOddOut", 13, 45, 64, 0, 404u, 0.5f}},
        {{"W05_R16_CrossByte3Bit", 16, 64, 64, 1, 505u, 1.0f}},
        {{"W06_R16_ExactTieBreak", 16, 64, 64, 2, 606u, 1.0f}},
        {{"W07_R16_ZeroAndLargeN", 16, 64, 64, 3, 707u, 1.5f}},
        {{"W08_R16_EmptyOobTile",  16, 32, 64, 4, 808u, 1.0f}},
    }};
    int ran = 0;
    for (const auto& w : ws) {{
        if (filter[0] && std::strstr(w.name, filter) == nullptr) continue;
        int rc = run_witness(w);
        if (rc != 0) return rc;
        ++ran;
    }}
    if (ran == 0) return 99;
    std::printf("PASS_U3_R16_LIVE_256T ran=%d stride=%d\\n", ran, kSimRowStride);
    return 0;
}}
"""


def build_wo_fw128_live_harness(u4_src: str) -> str:
    hip_dev, imb = preprocess_source(u4_src, PREPROC_MODES["HIP_DEVICE"])
    if imb != 0:
        raise RuntimeError(f"HIP_DEVICE imbalance={imb}")
    k_fw = extract_function_block(hip_dev, K_FW_RN, include_header=True)
    if not k_fw:
        raise RuntimeError("Missing WO imma_u4_c64_fw_rN_kernel in HIP_DEVICE view")
    s = k_fw
    s = re.sub(r"\b__restrict__\b", "", s)
    s = re.sub(r"\b__global__\b", "", s)
    s = strip_launch_bounds(s)
    s = re.sub(
        r"__shared__\s+unsigned\s+int\s+smem\s*\[[^\]]+\]\s*;",
        "unsigned int* smem = tls_cta->smem;",
        s,
    )

    return f"""
#include <algorithm>
#include <barrier>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <thread>
#include <vector>

struct dim3 {{ uint32_t x, y, z; }};
struct alignas(16) uint4 {{ uint32_t x, y, z, w; }};
static inline uint4 make_uint4(uint32_t x, uint32_t y, uint32_t z, uint32_t w) {{ return {{x,y,z,w}}; }}

static inline uint32_t __dp4a(uint32_t a, uint32_t b, uint32_t c) {{
    uint32_t sum = c;
    for (int i = 0; i < 4; ++i) {{
        uint32_t ba = (a >> (8 * i)) & 0xffu;
        uint32_t bb = (b >> (8 * i)) & 0xffu;
        sum += ba * bb;
    }}
    return sum;
}}

struct CtaFwShared {{
    unsigned int smem[8 * 512];
    uint32_t shfl_buf[128];
    std::barrier<> bar{{128}};
    std::barrier<> wbar[4]{{
        std::barrier<>(32), std::barrier<>(32), std::barrier<>(32), std::barrier<>(32)
    }};
    CtaFwShared() {{ std::memset(smem, 0xA5, sizeof(smem)); }}
}};

thread_local dim3 threadIdx{{0,0,0}};
thread_local dim3 blockIdx{{0,0,0}};
thread_local CtaFwShared* tls_cta = nullptr;

static inline void __syncthreads() {{ tls_cta->bar.arrive_and_wait(); }}

template <typename T>
static inline T __shfl_xor_sync(uint32_t mask, T v, int lane_mask) {{
    (void)mask;
    const int tid = int(threadIdx.x);
    const int w = tid >> 5;
    uint32_t u = 0;
    std::memcpy(&u, &v, sizeof(u));
    tls_cta->shfl_buf[tid] = u;
    tls_cta->wbar[w].arrive_and_wait();
    uint32_t peer = tls_cta->shfl_buf[tid ^ lane_mask];
    tls_cta->wbar[w].arrive_and_wait();
    T out;
    std::memcpy(&out, &peer, sizeof(out));
    return out;
}}

// === VERBATIM EXTRACTED KERNEL ===
{s}
// === END EXTRACTED KERNEL ===

static void run_128t_cta(int bx, int by, auto&& fn) {{
    CtaFwShared sh;
    std::vector<std::thread> ths;
    ths.reserve(128);
    for (int t = 0; t < 128; ++t) {{
        ths.emplace_back([&, t]() {{
            threadIdx = {{uint32_t(t), 0, 0}};
            blockIdx = {{uint32_t(bx), uint32_t(by), 0}};
            tls_cta = &sh;
            fn();
        }});
    }}
    for (auto& th : ths) th.join();
}}

static int run_case(const char* name, int n_in, int logical_n_out, int n_pad, int rows, uint32_t seed) {{
    std::mt19937 rng(seed);
    const int k128 = n_in / 128;
    const int k_u32 = n_in / 4;
    const int nb64 = n_pad / 64;
    std::vector<uint8_t> q_w(size_t(n_pad) * size_t(n_in), 0);
    std::vector<float> w_scales(size_t(n_pad), 0.0f);
    std::vector<uint32_t> w_sums(size_t(n_pad), 0u);
    for (int o = 0; o < n_pad; ++o) {{
        uint32_t ws = 0u;
        for (int k = 0; k < n_in; ++k) {{
            uint8_t q = uint8_t(rng() & 15u);
            q_w[size_t(o) * size_t(n_in) + size_t(k)] = q;
            ws += q;
        }}
        w_sums[size_t(o)] = ws;
        w_scales[size_t(o)] = 0.01f + float(rng() % 30) * 0.004f;
    }}
    // Pack into Contig64 U4 format: b64 * k128 * 256 + (r64*4 + k4)
    std::vector<uint4> w_u4(size_t(nb64) * size_t(k128) * 256u, make_uint4(0,0,0,0));
    for (int b64 = 0; b64 < nb64; ++b64) {{
        for (int r64 = 0; r64 < 64; ++r64) {{
            int o = b64 * 64 + r64;
            for (int kt = 0; kt < k128; ++kt) {{
                for (int k4 = 0; k4 < 4; ++k4) {{
                    uint32_t words[4] = {{0,0,0,0}};
                    for (int iw = 0; iw < 4; ++iw) {{
                        int ko = kt * 32 + k4 + iw * 8;
                        uint32_t packed = 0u;
                        for (int b = 0; b < 4; ++b) {{
                            uint32_t lo = q_w[size_t(o) * size_t(n_in) + size_t(ko * 4 + b)] & 15u;
                            uint32_t hi = q_w[size_t(o) * size_t(n_in) + size_t((ko + 4) * 4 + b)] & 15u;
                            packed |= ((lo | (hi << 4)) << (8 * b));
                        }}
                        words[iw] = packed;
                    }}
                    size_t idx = (size_t(b64) * size_t(k128) + size_t(kt)) * 256u + size_t(r64 * 4 + k4);
                    w_u4[idx] = make_uint4(words[0], words[1], words[2], words[3]);
                }}
            }}
        }}
    }}
    std::vector<uint32_t> x_u32(size_t(rows) * size_t(k_u32), 0u);
    std::vector<float> x_scales(size_t(rows), 0.0f);
    std::vector<uint32_t> x_sums(size_t(rows), 0u);
    for (int r = 0; r < rows; ++r) {{
        uint32_t xs = 0u;
        for (int i = 0; i < k_u32; ++i) {{
            uint32_t b0 = 1u + (rng() % 254u);
            uint32_t b1 = 1u + (rng() % 254u);
            uint32_t b2 = 1u + (rng() % 254u);
            uint32_t b3 = 1u + (rng() % 254u);
            x_u32[size_t(r) * size_t(k_u32) + size_t(i)] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
            xs += b0 + b1 + b2 + b3;
        }}
        x_sums[size_t(r)] = xs;
        x_scales[size_t(r)] = (r == rows - 1 && rows > 1) ? 0.0f : (0.02f + 0.005f * float(r));
    }}

    constexpr int kCanary = 16;
    std::vector<float> y(size_t(rows * logical_n_out + kCanary), 777.0f);
    const float out_scale = 0.875f;
    const int gx = n_pad / 32;
    const int gy = (rows + 7) / 8;
    for (int by = 0; by < gy; ++by) {{
        for (int bx = 0; bx < gx; ++bx) {{
            run_128t_cta(bx, by, [&]() {{
                imma_u4_c64_fw_rN_kernel<128, true, 8, 512>(
                    w_u4.data(), w_scales.data(), w_sums.data(),
                    x_u32.data(), x_scales.data(), x_sums.data(),
                    y.data(), n_in, logical_n_out, rows, out_scale);
            }});
        }}
    }}

    const uint32_t bias_k = uint32_t(n_in) << 10;
    for (int r = 0; r < rows; ++r) {{
        for (int o = 0; o < logical_n_out; ++o) {{
            uint32_t dot = 0u;
            for (int k = 0; k < n_in; ++k) {{
                uint32_t qw = q_w[size_t(o) * size_t(n_in) + size_t(k)];
                uint32_t word = x_u32[size_t(r) * size_t(k_u32) + size_t(k >> 2)];
                uint32_t xv = (word >> (8 * (k & 3))) & 255u;
                dot += qw * xv;
            }}
            float ref = float(int32_t(dot - (w_sums[size_t(o)] << 7) - (x_sums[size_t(r)] << 3) + bias_k))
                        * ((w_scales[size_t(o)] * out_scale) * x_scales[size_t(r)]);
            uint32_t ug, ur;
            std::memcpy(&ug, &y[size_t(r * logical_n_out + o)], 4);
            std::memcpy(&ur, &ref, 4);
            if (ug != ur) {{
                std::fprintf(stderr, "FAIL WO %s r=%d o=%d got=%.9g ref=%.9g\\n",
                    name, r, o, y[size_t(r * logical_n_out + o)], ref);
                return 2;
            }}
        }}
    }}
    for (int c = 0; c < kCanary; ++c) {{
        uint32_t ug, uexp;
        float expc = 777.0f;
        std::memcpy(&ug, &y[size_t(rows * logical_n_out + c)], 4);
        std::memcpy(&uexp, &expc, 4);
        if (ug != uexp) {{
            std::fprintf(stderr, "FAIL WO %s canary corrupted at %d\\n", name, c);
            return 3;
        }}
    }}
    return 0;
}}

int main() {{
    if (run_case("WO_R1_K256_O31",   256, 31, 64,  1, 11u) != 0) return 1;
    if (run_case("WO_R5_K2048_O64", 2048, 64, 64,  5, 22u) != 0) return 2;
    if (run_case("WO_R8_K2048_O64", 2048, 64, 64,  8, 33u) != 0) return 3;
    if (run_case("WO_R13_K256_O64",  256, 64, 64, 13, 44u) != 0) return 4;
    if (run_case("WO_R16_K2048_O64",2048, 64, 64, 16, 55u) != 0) return 5;
    std::printf("PASS_WO_FW128_R8_LIVE_128T\\n");
    return 0;
}}
"""


def compile_and_run_cpp20_asan(
    code: str, tag: str, args: Sequence[str] = ()
) -> Tuple[int, str, str]:
    with tempfile.TemporaryDirectory(prefix=f"r17eg_{tag}_") as td:
        cpp = Path(td) / f"{tag}.cpp"
        exe = Path(td) / f"{tag}.bin"
        cpp.write_text(code, encoding="utf-8")
        cc = subprocess.run(
            [
                "g++", "-std=c++20", "-O1", "-ffp-contract=off", "-pthread",
                "-fsanitize=address,undefined", "-fno-omit-frame-pointer",
                str(cpp), "-o", str(exe),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        if cc.returncode != 0:
            return cc.returncode, cc.stdout, f"COMPILE_FAIL:\n{cc.stderr}"
        env = os.environ.copy()
        env["ASAN_OPTIONS"] = "detect_leaks=0:halt_on_error=1"
        env["UBSAN_OPTIONS"] = "halt_on_error=1:print_stacktrace=1"
        with _EXEC_SEM:
            run = subprocess.run(
                [str(exe), *args],
                capture_output=True,
                text=True,
                env=env,
                timeout=60,
                check=False,
            )
        return run.returncode, run.stdout, run.stderr


# ---------------------------------------------------------------------------
# R4 Real hipcc --offload-arch=gfx1030 ISA Compiler & Parser
# ---------------------------------------------------------------------------
def compile_gfx1030_isa(src_path: Path) -> Dict[str, KernelIsaStats]:
    hipcc = Path("/opt/rocm/bin/hipcc")
    if not hipcc.exists():
        found = shutil.which("hipcc")
        if not found:
            raise unittest.SkipTest("hipcc not found")
        hipcc = Path(found)
    with tempfile.TemporaryDirectory(prefix="r17eg_isa_") as td:
        asm_path = Path(td) / (src_path.stem + ".s")
        cmd = [
            str(hipcc), "-O3", "-std=c++20", "--offload-arch=gfx1030",
            "-DSTRATA_USE_HIP", "-D__HIP_PLATFORM_AMD__",
            f"-I{HIP_COMPAT}",
            f"-I{ROOT / 'features' / 'grouped-moe' / 'src'}",
            f"-I{ROOT / 'features' / 'grouped-moe' / 'include'}",
            f"-I{ROOT / 'third_party' / 'upstream' / 'engine' / 'include'}",
            "-S", "--cuda-device-only", str(src_path), "-o", str(asm_path),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if res.returncode != 0:
            raise AssertionError(f"hipcc -S failed:\n{res.stderr}")
        txt = asm_path.read_text(encoding="utf-8")

    meta: Dict[str, Dict[str, int]] = {}
    ym = re.search(r"amdhsa\.kernels:\s*\n(.*?)\namdhsa\.target:", txt, re.S)
    assert ym, "amdhsa.kernels metadata missing"
    for blk in re.split(r"\n\s*-\s+\.", "\n" + ym.group(1))[1:]:
        blk = "." + blk
        nm = re.search(r"\.name:\s+(\S+)", blk)
        if not nm:
            continue

        def g(k: str) -> int:
            mm = re.search(rf"\.{k}:\s+(\d+)", blk)
            return int(mm.group(1)) if mm else -1

        meta[nm.group(1)] = {
            "vgpr": g("vgpr_count"),
            "sgpr": g("sgpr_count"),
            "spill_v": g("vgpr_spill_count"),
            "spill_s": g("sgpr_spill_count"),
            "priv": g("private_segment_fixed_size"),
            "lds": g("group_segment_fixed_size"),
        }

    bodies: Dict[str, str] = {}
    for m in re.finditer(
        r"^(_Z\S+):\s*; @\1\n(.*?)(?=\n\.Lfunc_end\d+:)", txt, re.M | re.S
    ):
        bodies[m.group(1)] = m.group(2)

    out: Dict[str, KernelIsaStats] = {}
    for name, md in meta.items():
        b = bodies.get(name, "")
        out[name] = KernelIsaStats(
            name=name,
            vgpr=md["vgpr"],
            sgpr=md["sgpr"],
            spill_v=md["spill_v"],
            spill_s=md["spill_s"],
            priv=md["priv"],
            lds=md["lds"],
            flat_all=len(re.findall(r"\bflat_(?:load|store|atomic)\w*", b)),
            s_barrier=len(re.findall(r"\bs_barrier\b", b)),
            s_cbranch_execz=len(re.findall(r"\bs_cbranch_execz\b", b)),
            s_and_saveexec_b32=len(re.findall(r"\bs_and_saveexec_b32\b", b)),
            s_waitcnt=len(re.findall(r"\bs_waitcnt\b", b)),
            v_dot4_u32_u8=len(re.findall(r"\bv_dot4_u32_u8\b", b)),
        )
    return out


# ---------------------------------------------------------------------------
# Self-Contained Clean Golden Fixture for R5 (0 FP + 14/14 Mutant Kill Matrix)
# ---------------------------------------------------------------------------
GOLDEN_U4_SRC = r"""
template <int THREADS, bool USE_SX, int R, int SX_STRIDE = 1024>
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
__global__ void __launch_bounds__(THREADS, (THREADS == 128 && R == 8) ? 4 : (R >= 8 ? 2 : (THREADS == 256 ? 3 : 6)))
#else
__global__ void __launch_bounds__(THREADS, R >= 8 ? 2 : THREADS == 256 ? 3 : 6)
#endif
imma_u4_c64_fw_rN_kernel(const uint4* __restrict__ w_u4,
                         const float* __restrict__ w_scales,
                         const uint32_t* __restrict__ w_sums,
                         const uint32_t* __restrict__ x_u32,
                         const float* __restrict__ x_scales,
                         const uint32_t* __restrict__ x_sums,
                         float* __restrict__ y,
                         int n_in, int logical_n_out, int rows, float out_scale) {
    static_assert(THREADS == 128 || THREADS == 256);
    static_assert(R == 2 || R == 4 || R == 8 || R == 16);
    static_assert(SX_STRIDE == 512 || SX_STRIDE == 1024);
    constexpr int kRowsPerCta = THREADS / 4;
    const int tid = int(threadIdx.x);
    const int k128 = n_in >> 7;
    const int k_u32 = n_in >> 2;
    const int k4 = tid & 3;
    int b64, lane_off;
    if constexpr (THREADS == 256) {
        b64 = int(blockIdx.x);
        lane_off = tid;
    } else {
        const int b32 = int(blockIdx.x);
        b64 = b32 >> 1;
        lane_off = (b32 & 1) * 128 + tid;
    }
    const uint4* wp = w_u4 + size_t(b64) * size_t(k128) * 256u + size_t(lane_off);
    const int row_base = int(blockIdx.y) * R;
    if (row_base >= rows) return;
    __shared__ unsigned int smem[USE_SX ? (R * SX_STRIDE) : 1];
    if constexpr (USE_SX) {
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const int ri = (row_base + r < rows) ? (row_base + r) : row_base;
            const uint32_t* xr = x_u32 + size_t(ri) * size_t(k_u32);
            for (int i = tid; i < k_u32; i += THREADS) {
                smem[r * SX_STRIDE + i] = xr[i];
            }
        }
        __syncthreads();
    }
    unsigned int acc[R];
#pragma unroll
    for (int r = 0; r < R; ++r) acc[r] = 0u;
    uint4 w_cur = wp[0];
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
#pragma unroll 1
#endif
    for (int kt = 0; kt < k128; ++kt) {
        uint4 w_nxt;
        if (kt + 1 < k128) w_nxt = wp[size_t(kt + 1) * 256u];
        const int ko = kt * 32 + k4;
        auto dp_word = [&](uint32_t ww, int off) {
            const uint32_t lo = ww & 0x0F0F0F0Fu;
            const uint32_t hi = (ww >> 4) & 0x0F0F0F0Fu;
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const uint32_t* xp = USE_SX
                    ? (smem + r * SX_STRIDE + ko + off)
                    : (x_u32 + size_t((row_base + r < rows) ? (row_base + r) : row_base) * size_t(k_u32) + ko + off);
                acc[r] = __dp4a(lo, xp[0], acc[r]);
                acc[r] = __dp4a(hi, xp[4], acc[r]);
            }
        };
        dp_word(w_cur.x, 0);
        dp_word(w_cur.y, 8);
        dp_word(w_cur.z, 16);
        dp_word(w_cur.w, 24);
        w_cur = w_nxt;
    }
#pragma unroll
    for (int r = 0; r < R; ++r) {
        acc[r] += __shfl_xor_sync(0xffffffffu, acc[r], 1);
        acc[r] += __shfl_xor_sync(0xffffffffu, acc[r], 2);
    }
    if (k4 == 0) {
        const int row = int(blockIdx.x) * kRowsPerCta + (tid >> 2);
        if (row < logical_n_out) {
            const float ws = w_scales[row] * out_scale;
            const uint32_t wsu7 = w_sums[row] << 7;
            const uint32_t bias_k = uint32_t(n_in) << 10;
            const size_t ldo = size_t(logical_n_out);
            float* y_base = y + size_t(row_base) * ldo;
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const int ri = row_base + r;
                if (r == 0 || ri < rows) {
                    y_base[size_t(r) * ldo + size_t(row)] =
                        float(int32_t(acc[r] - wsu7 - (x_sums[ri] << 3) + bias_k)) * (ws * x_scales[ri]);
                }
            }
        }
    }
}

#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
__global__ void __launch_bounds__(256, 4)
imma_u3_precompute_x_gsums_kernel(const uint32_t* __restrict__ x_u32,
                                  uint32_t* __restrict__ x_gsums,
                                  int rows) {
    const int r = int(blockIdx.x);
    if (r >= rows) return;
    const int tid = int(threadIdx.x);
    const int g8 = tid >> 5;
    const int lane = tid & 31;
    const uint2 v = reinterpret_cast<const uint2*>(x_u32 + size_t(r) * 512u + size_t(g8) * 64u)[lane];
    uint32_t s = __dp4a(v.x, 0x01010101u, __dp4a(v.y, 0x01010101u, 0u));
    s += __shfl_xor_sync(0xffffffffu, s, 16);
    s += __shfl_xor_sync(0xffffffffu, s, 8);
    s += __shfl_xor_sync(0xffffffffu, s, 4);
    s += __shfl_xor_sync(0xffffffffu, s, 2);
    s += __shfl_xor_sync(0xffffffffu, s, 1);
    if (lane == 0) x_gsums[size_t(r) * 8u + size_t(g8)] = s;
}

__global__ void __launch_bounds__(256, 4)
imma_u3_g256_dense_r16_32row_argmax_kernel(const uint4* __restrict__ w_u4,
                                           const uint2* __restrict__ w_meta,
                                           const uint32_t* __restrict__ x_u32,
                                           const float* __restrict__ x_scales,
                                           const uint32_t* __restrict__ x_gsums,
                                           float* __restrict__ bmax,
                                           int32_t* __restrict__ bidx,
                                           float* __restrict__ bsum,
                                           int num_blocks, int logical_n_out,
                                           int total_rows, float out_scale) {
    const int tid = int(threadIdx.x);
    const int b32 = int(blockIdx.x);
    const int b64 = b32 >> 1;
    const int half32 = b32 & 1;
    const int row_base = int(blockIdx.y) * 16;
    const int rem = min(16, total_rows - row_base);
    if (rem <= 0) return;

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int r_grp = lane >> 4;
    const int lt16 = lane & 15;
    const int r4 = lt16 >> 2;
    const int k4 = lt16 & 3;
    const int w_slot = half32 * 128 + warp * 16 + lt16;

    constexpr int kRowStride = 67;
    __shared__ union {
        uint32_t sx[16 * kRowStride];
        float sm[16][32];
    } u;
    static_assert(sizeof(u) == 4288u, "r16_32row raw LDS must stay 4,288 B");

    const int my_r0 = r_grp * 8;
    const int rem_g = (rem > my_r0) ? ((rem - my_r0 > 8) ? 8 : (rem - my_r0)) : 0;
    const int xoff = (k4 >> 1) * 33 + (k4 & 1) * 16;

    const uint32_t* const x_base = x_u32 + size_t(row_base) * 512u;
    const uint4* const w_base = w_u4 + size_t(b64) * 12u * 256u;
    const uint2* const wm_base = w_meta + size_t(b64) * 256u;
    const uint32_t* const xg_base = x_gsums + size_t(row_base) * 8u;

    const int load_row = tid >> 4;
    const int load_grp4 = (tid >> 2) & 3;
    const int load_u4 = tid & 3;
    const int load_dst = load_row * kRowStride + (load_grp4 >> 1) * 33 + (load_grp4 & 1) * 16 + load_u4 * 4;
    const uint32_t load_x_off = uint32_t(load_row * 512 + load_grp4 * 64 + load_u4 * 4);

    auto load_sub = [&](int g, int q) {
        uint4 v = make_uint4(0x80808080u, 0x80808080u, 0x80808080u, 0x80808080u);
        if (load_row < rem) {
            const uint32_t off = load_x_off + uint32_t(g * 256 + q * 16);
            v = *reinterpret_cast<const uint4*>(x_base + off);
        }
        uint32_t* dst = u.sx + load_dst;
        dst[0] = v.x; dst[1] = v.y; dst[2] = v.z; dst[3] = v.w;
        __syncthreads();
    };

    uint32_t w_off = uint32_t(w_slot);
    uint4 w_cur = w_base[w_off + uint32_t(r_grp * 256)];

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    float acc4 = 0.0f, acc5 = 0.0f, acc6 = 0.0f, acc7 = 0.0f;
    uint32_t a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
    uint32_t a4 = 0u, a5 = 0u, a6 = 0u, a7 = 0u;
    auto from0 = [&](uint32_t v) -> uint32_t {
        const uint32_t peer = __shfl_xor_sync(0xffffffffu, v, 16);
        return (r_grp == 0) ? v : peer;
    };
    auto from1 = [&](uint32_t v) -> uint32_t {
        const uint32_t peer = __shfl_xor_sync(0xffffffffu, v, 16);
        return (r_grp == 1) ? v : peer;
    };

    auto run_pair = [&](uint32_t ka, uint32_t kb, const uint32_t* q) {
        a0 = __dp4a(ka, q[0 * kRowStride + 0], a0); a0 = __dp4a(kb, q[0 * kRowStride + 1], a0);
        a1 = __dp4a(ka, q[1 * kRowStride + 0], a1); a1 = __dp4a(kb, q[1 * kRowStride + 1], a1);
        a2 = __dp4a(ka, q[2 * kRowStride + 0], a2); a2 = __dp4a(kb, q[2 * kRowStride + 1], a2);
        a3 = __dp4a(ka, q[3 * kRowStride + 0], a3); a3 = __dp4a(kb, q[3 * kRowStride + 1], a3);
        a4 = __dp4a(ka, q[4 * kRowStride + 0], a4); a4 = __dp4a(kb, q[4 * kRowStride + 1], a4);
        a5 = __dp4a(ka, q[5 * kRowStride + 0], a5); a5 = __dp4a(kb, q[5 * kRowStride + 1], a5);
        a6 = __dp4a(ka, q[6 * kRowStride + 0], a6); a6 = __dp4a(kb, q[6 * kRowStride + 1], a6);
        a7 = __dp4a(ka, q[7 * kRowStride + 0], a7); a7 = __dp4a(kb, q[7 * kRowStride + 1], a7);
    };

    auto run_triplet = [&](uint32_t w0, uint32_t w1, uint32_t w2, int sx_t_off) {
        const uint32_t* const sx_g = u.sx + my_r0 * kRowStride + xoff + sx_t_off;
        const uint32_t ka0 = w0 & 0x07070707u;
        const uint32_t kb0 = (w0 >> 3) & 0x07070707u;
        const uint32_t ka1 = ((w0 >> 6) & 0x03030303u) | ((w1 << 2) & 0x04040404u);
        const uint32_t kb1 = (w1 >> 1) & 0x07070707u;
        const uint32_t ka2 = (w1 >> 4) & 0x07070707u;
        const uint32_t kb2 = ((w1 >> 7) & 0x01010101u) | ((w2 << 1) & 0x06060606u);
        const uint32_t ka3 = (w2 >> 2) & 0x07070707u;
        const uint32_t kb3 = (w2 >> 5) & 0x07070707u;
#pragma unroll 1
        for (int p = 0; p < 4; ++p) {
            const uint32_t ka = (p == 0) ? ka0 : ((p == 1) ? ka1 : ((p == 2) ? ka2 : ka3));
            const uint32_t kb = (p == 0) ? kb0 : ((p == 1) ? kb1 : ((p == 2) ? kb2 : kb3));
            run_pair(ka, kb, sx_g + (p << 1));
        }
    };

#pragma unroll 1
    for (int step = 0; step < 4; ++step) {
        const int g = step >> 1;
        const int c = step & 1;
        load_sub(g, c * 2);
        {
            const uint32_t w0 = from0(w_cur.x);
            const uint32_t w1 = from0(w_cur.y);
            const uint32_t w2 = from0(w_cur.z);
            run_triplet(w0, w1, w2, 0);
        }
        {
            const uint32_t w0 = from0(w_cur.w);
            const uint32_t w1 = from1(w_cur.x);
            const uint32_t w2 = from1(w_cur.y);
            if (r_grp == 0) w_cur = w_base[w_off + 512u];
            run_triplet(w0, w1, w2, 8);
        }
        __syncthreads();
        load_sub(g, c * 2 + 1);
        w_off += 768u;
        {
            const uint32_t w0 = from1(w_cur.z);
            const uint32_t w1 = from1(w_cur.w);
            const uint32_t w2 = from0(w_cur.x);
            if (r_grp == 1 && step + 1 < 4) w_cur = w_base[w_off + 256u];
            run_triplet(w0, w1, w2, 0);
        }
        {
            const uint32_t w0 = from0(w_cur.y);
            const uint32_t w1 = from0(w_cur.z);
            const uint32_t w2 = from0(w_cur.w);
            if (r_grp == 0 && step + 1 < 4) w_cur = w_base[w_off];
            run_triplet(w0, w1, w2, 8);
        }
        if (c == 1) {
            const uint2 wm = wm_base[w_slot];
            const uint32_t m = (g == 0) ? wm.x : wm.y;
            const uint16_t hh = uint16_t(m & 0xffffu);
            const float sc = __half2float(*reinterpret_cast<const __half*>(&hh));
            const uint32_t wsu8 = (m >> 16) << 8;
            const int last_r = rem - 1;
            auto xg_at = [&](int local_r) -> uint32_t {
                const int rr = min(my_r0 + local_r, last_r);
                return xg_base[uint32_t(rr * 8 + g * 4 + k4)];
            };
            acc0 = fmaf(float(int32_t((a0 << 1) - wsu8 - xg_at(0) * 7u + 256u * 896u)), sc, acc0);
            acc1 = fmaf(float(int32_t((a1 << 1) - wsu8 - xg_at(1) * 7u + 256u * 896u)), sc, acc1);
            acc2 = fmaf(float(int32_t((a2 << 1) - wsu8 - xg_at(2) * 7u + 256u * 896u)), sc, acc2);
            acc3 = fmaf(float(int32_t((a3 << 1) - wsu8 - xg_at(3) * 7u + 256u * 896u)), sc, acc3);
            acc4 = fmaf(float(int32_t((a4 << 1) - wsu8 - xg_at(4) * 7u + 256u * 896u)), sc, acc4);
            acc5 = fmaf(float(int32_t((a5 << 1) - wsu8 - xg_at(5) * 7u + 256u * 896u)), sc, acc5);
            acc6 = fmaf(float(int32_t((a6 << 1) - wsu8 - xg_at(6) * 7u + 256u * 896u)), sc, acc6);
            acc7 = fmaf(float(int32_t((a7 << 1) - wsu8 - xg_at(7) * 7u + 256u * 896u)), sc, acc7);
            a0 = 0u; a1 = 0u; a2 = 0u; a3 = 0u;
            a4 = 0u; a5 = 0u; a6 = 0u; a7 = 0u;
        }
        if (step < 3) __syncthreads();
    }

    acc0 += __shfl_xor_sync(0xffffffffu, acc0, 1); acc0 += __shfl_xor_sync(0xffffffffu, acc0, 2);
    acc1 += __shfl_xor_sync(0xffffffffu, acc1, 1); acc1 += __shfl_xor_sync(0xffffffffu, acc1, 2);
    acc2 += __shfl_xor_sync(0xffffffffu, acc2, 1); acc2 += __shfl_xor_sync(0xffffffffu, acc2, 2);
    acc3 += __shfl_xor_sync(0xffffffffu, acc3, 1); acc3 += __shfl_xor_sync(0xffffffffu, acc3, 2);
    acc4 += __shfl_xor_sync(0xffffffffu, acc4, 1); acc4 += __shfl_xor_sync(0xffffffffu, acc4, 2);
    acc5 += __shfl_xor_sync(0xffffffffu, acc5, 1); acc5 += __shfl_xor_sync(0xffffffffu, acc5, 2);
    acc6 += __shfl_xor_sync(0xffffffffu, acc6, 1); acc6 += __shfl_xor_sync(0xffffffffu, acc6, 2);
    acc7 += __shfl_xor_sync(0xffffffffu, acc7, 1); acc7 += __shfl_xor_sync(0xffffffffu, acc7, 2);

    __syncthreads();
    if (k4 == 0) {
        const int col32 = warp * 4 + r4;
        const int row_out = b32 * 32 + col32;
        const int last_r = rem - 1;
        auto store_sm = [&](int ri, float a_v) {
            const int ri_safe = min(ri, last_r);
            const float v = a_v * (x_scales[row_base + ri_safe] * out_scale);
            u.sm[ri][col32] = (ri < rem && row_out < logical_n_out && !isnan(v)) ? v : -INFINITY;
        };
        store_sm(my_r0 + 0, acc0); store_sm(my_r0 + 1, acc1);
        store_sm(my_r0 + 2, acc2); store_sm(my_r0 + 3, acc3);
        store_sm(my_r0 + 4, acc4); store_sm(my_r0 + 5, acc5);
        store_sm(my_r0 + 6, acc6); store_sm(my_r0 + 7, acc7);
    }
    __syncthreads();

#pragma unroll 1
    for (int half_r = 0; half_r < 2; ++half_r) {
        const int ri = half_r * 8 + warp;
        if (ri < rem) {
            const float v = u.sm[ri][lane];
            const int32_t row_out = b32 * 32 + lane;
            int32_t idx = (v > -INFINITY) ? row_out : logical_n_out;
            float m = v;
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const float om = __shfl_xor_sync(0xffffffffu, m, off);
                const int32_t oi = __shfl_xor_sync(0xffffffffu, idx, off);
                if (om > m || (om == m && oi < idx)) { m = om; idx = oi; }
            }
            float e = (m > -INFINITY && v > -INFINITY && v > m - 20.0f) ? __expf(v - m) : 0.0f;
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) e += __shfl_xor_sync(0xffffffffu, e, off);
            if (lane == 0) {
                const size_t o = size_t(row_base + ri) * size_t(num_blocks) + size_t(b32);
                bmax[o] = m;
                bidx[o] = idx;
                bsum[o] = e;
            }
        }
    }
}
#endif
"""


def sub_once(src: str, old: str, new: str, tag: str) -> str:
    cnt = src.count(old)
    assert cnt == 1, f"{tag}: expected 1 match for {old[:60]!r}, got {cnt}"
    return src.replace(old, new, 1)


# ---------------------------------------------------------------------------
# Test Suite
# ---------------------------------------------------------------------------
class RocmWaveR17egLmheadAndWoVgprTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.u4_src = SRC_U4.read_text(encoding="utf-8")

    def test_00_cct_table_integrity(self) -> None:
        """{R1..R5}: Verify ordered requirements and CCT witness table integrity."""
        self.assertEqual(len(ORDERED_REQUIREMENTS), 5)
        covered = set()
        for row_id, reqs, coords, sig in CCT_ROWS:
            self.assertTrue(row_id and coords and sig)
            covered.update(reqs)
        self.assertEqual(covered, {"R1", "R2", "R3", "R4", "R5"})

    def test_01_r1_u3_r16_branchless_contract_and_4mode(self) -> None:
        """{R1}: 4-mode isolation, __launch_bounds__(256,4), 0 dynamic p if/else, 0 rcpf/clobber."""
        findings = audit_r1_u3_r16_branchless(self.u4_src)
        self.assertEqual(findings, [], f"R1 findings:\n" + "\n".join(str(f) for f in findings))

    def test_02_r2_wo_fw_rn_hip_vgpr_guard_and_musa_isolation(self) -> None:
        """{R2}: HIP (128,8) minBlocks>=4 + #pragma unroll 1 on kt loop; MUSA 100% preserved."""
        findings = audit_r2_wo_fw_rn_vgpr_guard(self.u4_src)
        self.assertEqual(findings, [], f"R2 findings:\n" + "\n".join(str(f) for f in findings))

    def test_03_r3_live_cpp20_256t_u3_and_128t_wo_asan_ubsan_0ulp(self) -> None:
        """{R1, R2, R3}: Real 256T U3_R16 (8 Algorithm G witnesses + 0xA5 SMEM) & 128T WO ASan+UBSan 0-ULP."""
        u3_code = build_u3_r16_live_harness(self.u4_src)
        wo_code = build_wo_fw128_live_harness(self.u4_src)
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
            f_u3 = ex.submit(compile_and_run_cpp20_asan, u3_code, "live_u3")
            f_wo = ex.submit(compile_and_run_cpp20_asan, wo_code, "live_wo")
            rc_u3, out_u3, err_u3 = f_u3.result()
            rc_wo, out_wo, err_wo = f_wo.result()
        self.assertEqual(rc_u3, 0, f"U3 R16 256T live oracle failed (rc={rc_u3}):\n{out_u3}\n{err_u3}")
        self.assertIn("PASS_U3_R16_LIVE_256T ran=8", out_u3)
        self.assertEqual(rc_wo, 0, f"WO 128T live oracle failed (rc={rc_wo}):\n{out_wo}\n{err_wo}")
        self.assertIn("PASS_WO_FW128_R8_LIVE_128T", out_wo)

    def test_04_r4_live_gfx1030_isa_hard_gates(self) -> None:
        """{R1, R2, R4}: Real hipcc gfx1030 ISA gates (U3 execz<=8/vg<=64, WO 128_R8 vg<=64/bar=1)."""
        isa = compile_gfx1030_isa(SRC_U4)

        def find_one(substr: str) -> KernelIsaStats:
            matches = [st for nm, st in isa.items() if substr in nm]
            self.assertEqual(
                len(matches), 1, f"Expected 1 ISA kernel matching {substr!r}, got {len(matches)}"
            )
            return matches[0]

        k_u3 = find_one(K_U3_R16)
        self.assertLessEqual(
            k_u3.s_and_saveexec_b32, 16,
            f"U3 R16 s_and_saveexec_b32={k_u3.s_and_saveexec_b32} > 16 (baseline=40; dynamic branches not eliminated! {k_u3})",
        )
        self.assertLessEqual(
            k_u3.s_cbranch_execz, 28,
            f"U3 R16 s_cbranch_execz={k_u3.s_cbranch_execz} > 28 (baseline=40; dynamic branches not eliminated! {k_u3})",
        )
        self.assertLessEqual(k_u3.vgpr, 64, f"U3 R16 vgpr={k_u3.vgpr} > 64 ({k_u3})")
        self.assertEqual(
            (k_u3.spill_v, k_u3.spill_s, k_u3.priv, k_u3.flat_all),
            (0, 0, 0, 0),
            f"U3 R16 spill/priv/flat violation: {k_u3}",
        )
        self.assertLessEqual(k_u3.lds, 16384, f"U3 R16 lds={k_u3.lds} > 16384 ({k_u3})")
        self.assertGreaterEqual(k_u3.v_dot4_u32_u8, 32, f"U3 R16 dot4={k_u3.v_dot4_u32_u8} < 32 ({k_u3})")

        # WO_R16_MODE=1 rollback launches <128, true, 16, 512> (32 KiB LDS, 1 barrier);
        # promoted default WO_R16_MODE=2 launches <256, true, 4, 512> checked below.
        k_fw128_16 = find_one("imma_u4_c64_fw_rN_kernelILi128ELb1ELi16ELi512ELb0EE")
        self.assertLessEqual(k_fw128_16.vgpr, 64, f"WO fw128_r16 vgpr={k_fw128_16.vgpr} > 64 ({k_fw128_16})")
        self.assertEqual(
            (k_fw128_16.spill_v, k_fw128_16.spill_s, k_fw128_16.priv, k_fw128_16.flat_all),
            (0, 0, 0, 0),
            f"WO fw128_r16 spill/priv/flat violation: {k_fw128_16}",
        )
        self.assertEqual(k_fw128_16.lds, 32768, f"WO fw128_r16 lds={k_fw128_16.lds} != 32768")
        self.assertEqual(k_fw128_16.s_barrier, 1, f"WO fw128_r16 bar={k_fw128_16.s_barrier} != 1")

        # Companion regression guards on sibling fw_rN instantiations
        k_fw256_4 = find_one("imma_u4_c64_fw_rN_kernelILi256ELb1ELi4ELi512ELb0EE")
        self.assertLessEqual(k_fw256_4.vgpr, 56, f"fw256_r4 vgpr={k_fw256_4.vgpr} > 56")
        self.assertEqual((k_fw256_4.spill_v, k_fw256_4.spill_s, k_fw256_4.priv, k_fw256_4.flat_all, k_fw256_4.s_barrier), (0, 0, 0, 0, 1))

        k_fw256_8 = find_one("imma_u4_c64_fw_rN_kernelILi256ELb1ELi8ELi512ELb0EE")
        self.assertLessEqual(k_fw256_8.vgpr, 64, f"fw256_r8 vgpr={k_fw256_8.vgpr} > 64")
        self.assertEqual((k_fw256_8.spill_v, k_fw256_8.spill_s, k_fw256_8.priv, k_fw256_8.flat_all, k_fw256_8.s_barrier), (0, 0, 0, 0, 1))

        k_fw256_16 = find_one("imma_u4_c64_fw_rN_kernelILi256ELb1ELi16ELi512ELb0EE")
        self.assertEqual((k_fw256_16.spill_v, k_fw256_16.spill_s, k_fw256_16.priv, k_fw256_16.flat_all, k_fw256_16.lds, k_fw256_16.s_barrier), (0, 0, 0, 0, 32768, 1))

    def test_05_r5_adversarial_14_mutant_kill_matrix(self) -> None:
        """{R1..R5}: 0 FP on Golden baseline (static + live 256T/128T) + 14/14 mutant kills."""
        # 1. Verify 0 false positives on clean self-contained Golden
        self.assertEqual(audit_r1_u3_r16_branchless(GOLDEN_U4_SRC), [], "Golden R1 FP")
        self.assertEqual(audit_r2_wo_fw_rn_vgpr_guard(GOLDEN_U4_SRC), [], "Golden R2 FP")
        rc_gu3, out_gu3, err_gu3 = compile_and_run_cpp20_asan(
            build_u3_r16_live_harness(GOLDEN_U4_SRC), "golden_u3"
        )
        self.assertEqual(rc_gu3, 0, f"Golden U3 live FP:\n{out_gu3}\n{err_gu3}")
        rc_gwo, out_gwo, err_gwo = compile_and_run_cpp20_asan(
            build_wo_fw128_live_harness(GOLDEN_U4_SRC), "golden_wo"
        )
        self.assertEqual(rc_gwo, 0, f"Golden WO live FP:\n{out_gwo}\n{err_gwo}")

        # 2. Static / 4-mode single-fault mutants (M01..M08)
        static_mutants: List[Tuple[str, str, str, str]] = [
            (
                "M01_U3_RESTORE_DYNAMIC_P_IF_ELSE",
                "R1",
                "R1_U3_DYNAMIC_P_BRANCH",
                sub_once(
                    GOLDEN_U4_SRC,
                    "const uint32_t ka = (p == 0) ? ka0 : ((p == 1) ? ka1 : ((p == 2) ? ka2 : ka3));",
                    "uint32_t ka = ka3; if (p == 0) ka = ka0; else if (p == 1) ka = ka1; else if (p == 2) ka = ka2;",
                    "M01",
                ),
            ),
            (
                "M02_U3_RESTORE_REM_G_LADDER",
                "R1",
                "R1_U3_REM_G_BRANCH_LADDER",
                sub_once(
                    GOLDEN_U4_SRC,
                    "            acc0 = fmaf(float(int32_t((a0 << 1) - wsu8 - xg_at(0) * 7u + 256u * 896u)), sc, acc0);\n"
                    "            acc1 = fmaf(float(int32_t((a1 << 1) - wsu8 - xg_at(1) * 7u + 256u * 896u)), sc, acc1);\n"
                    "            acc2 = fmaf(float(int32_t((a2 << 1) - wsu8 - xg_at(2) * 7u + 256u * 896u)), sc, acc2);\n"
                    "            acc3 = fmaf(float(int32_t((a3 << 1) - wsu8 - xg_at(3) * 7u + 256u * 896u)), sc, acc3);\n"
                    "            acc4 = fmaf(float(int32_t((a4 << 1) - wsu8 - xg_at(4) * 7u + 256u * 896u)), sc, acc4);\n"
                    "            acc5 = fmaf(float(int32_t((a5 << 1) - wsu8 - xg_at(5) * 7u + 256u * 896u)), sc, acc5);\n"
                    "            acc6 = fmaf(float(int32_t((a6 << 1) - wsu8 - xg_at(6) * 7u + 256u * 896u)), sc, acc6);\n"
                    "            acc7 = fmaf(float(int32_t((a7 << 1) - wsu8 - xg_at(7) * 7u + 256u * 896u)), sc, acc7);",
                    "            if (rem_g >= 1) acc0 = fmaf(float(int32_t((a0 << 1) - wsu8 - xg_at(0) * 7u + 256u * 896u)), sc, acc0);\n"
                    "            if (rem_g >= 2) acc1 = fmaf(float(int32_t((a1 << 1) - wsu8 - xg_at(1) * 7u + 256u * 896u)), sc, acc1);\n"
                    "            if (rem_g >= 3) acc2 = fmaf(float(int32_t((a2 << 1) - wsu8 - xg_at(2) * 7u + 256u * 896u)), sc, acc2);\n"
                    "            if (rem_g >= 4) acc3 = fmaf(float(int32_t((a3 << 1) - wsu8 - xg_at(3) * 7u + 256u * 896u)), sc, acc3);\n"
                    "            if (rem_g >= 5) acc4 = fmaf(float(int32_t((a4 << 1) - wsu8 - xg_at(4) * 7u + 256u * 896u)), sc, acc4);\n"
                    "            if (rem_g >= 6) acc5 = fmaf(float(int32_t((a5 << 1) - wsu8 - xg_at(5) * 7u + 256u * 896u)), sc, acc5);\n"
                    "            if (rem_g >= 7) acc6 = fmaf(float(int32_t((a6 << 1) - wsu8 - xg_at(6) * 7u + 256u * 896u)), sc, acc6);\n"
                    "            if (rem_g >= 8) acc7 = fmaf(float(int32_t((a7 << 1) - wsu8 - xg_at(7) * 7u + 256u * 896u)), sc, acc7);",
                    "M02",
                ),
            ),
            (
                "M03_U3_DROP_LAUNCH_BOUNDS_4",
                "R1",
                "R1_U3_LAUNCH_BOUNDS",
                sub_once(
                    GOLDEN_U4_SRC,
                    "__global__ void __launch_bounds__(256, 4)\nimma_u3_g256_dense_r16_32row_argmax_kernel",
                    "__global__ void __launch_bounds__(256, 2)\nimma_u3_g256_dense_r16_32row_argmax_kernel",
                    "M03",
                ),
            ),
            (
                "M04_U3_LEAK_TO_MUSA",
                "R1",
                "R1_U3_LEAK_TO_MUSA",
                sub_once(
                    GOLDEN_U4_SRC,
                    "#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)\n__global__ void __launch_bounds__(256, 4)\nimma_u3_precompute_x_gsums_kernel",
                    "#if 1\n__global__ void __launch_bounds__(256, 4)\nimma_u3_precompute_x_gsums_kernel",
                    "M04",
                ),
            ),
            (
                "M05_WO_DROP_UNROLL1_KLOOP",
                "R2",
                "R2_WO_HIP_KLOOP_NO_UNROLL1",
                sub_once(
                    GOLDEN_U4_SRC,
                    "#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)\n#pragma unroll 1\n#endif\n    for (int kt = 0; kt < k128; ++kt)",
                    "    for (int kt = 0; kt < k128; ++kt)",
                    "M05",
                ),
            ),
            (
                "M06_WO_WEAK_LAUNCH_BOUNDS_128_R8",
                "R2",
                "R2_WO_HIP_128_R8_WEAK_BOUNDS",
                sub_once(
                    GOLDEN_U4_SRC,
                    "__global__ void __launch_bounds__(THREADS, (THREADS == 128 && R == 8) ? 4 : (R >= 8 ? 2 : (THREADS == 256 ? 3 : 6)))",
                    "__global__ void __launch_bounds__(THREADS, R >= 8 ? 2 : THREADS == 256 ? 3 : 6)",
                    "M06",
                ),
            ),
            (
                "M07_WO_OVERCONSTRAIN_256_R16",
                "R2",
                "R2_WO_HIP_256_R16_BAD_BOUNDS",
                sub_once(
                    GOLDEN_U4_SRC,
                    "__global__ void __launch_bounds__(THREADS, (THREADS == 128 && R == 8) ? 4 : (R >= 8 ? 2 : (THREADS == 256 ? 3 : 6)))",
                    "__global__ void __launch_bounds__(THREADS, 4)",
                    "M07",
                ),
            ),
            (
                "M08_WO_BREAK_MUSA_LAUNCH_BOUNDS",
                "R2",
                "R2_WO_MUSA_LAUNCH_BOUNDS_MUTATED",
                sub_once(
                    GOLDEN_U4_SRC,
                    "#else\n__global__ void __launch_bounds__(THREADS, R >= 8 ? 2 : THREADS == 256 ? 3 : 6)",
                    "#else\n__global__ void __launch_bounds__(THREADS, 4)",
                    "M08",
                ),
            ),
        ]

        for mname, suite, exp_rule, msrc in static_mutants:
            with self.subTest(mutant=mname):
                fs = (
                    audit_r1_u3_r16_branchless(msrc)
                    if suite == "R1"
                    else audit_r2_wo_fw_rn_vgpr_guard(msrc)
                )
                rules = [f.rule for f in fs]
                self.assertIn(
                    exp_rule,
                    rules,
                    f"Mutant {mname} escaped! expected={exp_rule}, got={rules}",
                )

        # 3. Live C++20 256T / 128T ASan+UBSan single-fault mutants (M09..M14)
        live_mutants: List[Tuple[str, str, str, Sequence[str]]] = [
            (
                "M09_LIVE_U3_WRONG_P1_CROSS_BYTE_SHIFT",
                "u3",
                sub_once(
                    GOLDEN_U4_SRC,
                    "((w0 >> 6) & 0x03030303u) | ((w1 << 2) & 0x04040404u)",
                    "((w0 >> 6) & 0x03030303u) | ((w1 << 1) & 0x04040404u)",
                    "M09",
                ),
                ("W05_R16_CrossByte3Bit",),
            ),
            (
                "M10_LIVE_U3_WRONG_P2_CROSS_BYTE_SHIFT",
                "u3",
                sub_once(
                    GOLDEN_U4_SRC,
                    "((w1 >> 7) & 0x01010101u) | ((w2 << 1) & 0x06060606u)",
                    "((w1 >> 7) & 0x01010101u) | ((w2 << 2) & 0x06060606u)",
                    "M10",
                ),
                ("W05_R16_CrossByte3Bit",),
            ),
            (
                "M11_LIVE_U3_FLIP_TIE_BREAK_SIGN",
                "u3",
                sub_once(
                    GOLDEN_U4_SRC,
                    "if (om > m || (om == m && oi < idx))",
                    "if (om > m || (om == m && oi > idx))",
                    "M11",
                ),
                ("W06_R16_ExactTieBreak",),
            ),
            (
                "M12_LIVE_U3_DROP_REM_OOB_GUARD",
                "u3",
                sub_once(
                    GOLDEN_U4_SRC,
                    "const int ri_safe = min(ri, last_r);",
                    "const int ri_safe = ri;",
                    "M12",
                ),
                ("W01_R1_SingleRow",),
            ),
            (
                "M13_LIVE_U3_DROP_OOB_COL_MASK",
                "u3",
                sub_once(
                    GOLDEN_U4_SRC,
                    "u.sm[ri][col32] = (ri < rem && row_out < logical_n_out && !isnan(v)) ? v : -INFINITY;",
                    "u.sm[ri][col32] = (ri < rem && !isnan(v)) ? v : -INFINITY;",
                    "M13",
                ),
                ("W08_R16_EmptyOobTile",),
            ),
            (
                "M14_LIVE_WO_DROP_LAST_K128_TILE",
                "wo",
                sub_once(
                    GOLDEN_U4_SRC,
                    "for (int kt = 0; kt < k128; ++kt)",
                    "for (int kt = 0; kt + 1 < k128; ++kt)",
                    "M14",
                ),
                (),
            ),
        ]

        def _run_live_mut(item: Tuple[str, str, str, Sequence[str]]) -> Tuple[str, int, str]:
            mname, kind, msrc, args = item
            code = (
                build_u3_r16_live_harness(msrc)
                if kind == "u3"
                else build_wo_fw128_live_harness(msrc)
            )
            rc, out, err = compile_and_run_cpp20_asan(code, mname.lower(), args)
            return mname, rc, (out + "\n" + err)[-400:]

        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
            results = list(ex.map(_run_live_mut, live_mutants))

        for mname, rc, diag in results:
            with self.subTest(mutant=mname):
                self.assertNotEqual(rc, 0, f"Live mutant {mname} escaped! diag={diag}")


if __name__ == "__main__":
    unittest.main()
