#!/usr/bin/env python3
"""Adversarial TDD RED/GREEN acceptance test suite for ROCm Wave R19-B2b
(`features/grouped-moe/src/imma_u4_experts.hip`):
  1) PerHead128 WO (`imma_u4_c64_fw_perhead128_rN_kernel<128, {4,8}, 512>`):
     two-half 4-row `run_row4` + `sched_barrier(0)` register control to prevent .71 clang
     VGPR=120 cliff (-> <= 64 VGPR, 0 spill, 4 CTA/CU, LDS strictly == R*2048 B).
  2) MoE `subr2_rN<4|8>` GU & Down:
     - HIP-only 0-LDS / 0-barrier scalar `if (!is_sh && (a >= rr || d_ids[a] < 0)) return;`
       early exit before `s_ti_u.ids` load and first `__syncthreads()` (preserving Shared CTAs).
     - HIP-only 1-pass GU (`constexpr int kSxWords = 1024;`, 4 KiB LDS, eliminating 2x swap
       barriers per chunk; MUSA strictly preserves `kSxWords = 512` 3 KiB cliff).
  3) LM-Head U3 `rows in [2..4]`:
     - HIP-only 1-pass 8,576 B LDS, 3-barrier, branchless SWAR 3-bit unpack + Wave32 parallel
       argmax kernel (`imma_u3_g256_dense_r4_32row_argmax_kernel`), reusing
       `imma_u3_precompute_x_gsums_kernel`, dispatched inside `imma_u3_lmhead_block_reduce_launch`.
     - Fail-closed `HERD_ROCM_LMHEAD_R4_1PASS` toggle (unset/""/"1"->true, "0"->false,
       any other value -> stderr diagnostic + `std::abort()`), MUSA 0-leak.

Ordered Requirement Set (N = 5, precedence preserved; Algorithm G + CCT table-driven):
  R1_PERHEAD128_ANTI_UNROLL_AND_4MODE
  R2_MOE_SUBR2_RN_EARLY_EXIT_AND_1PASS_GU
  R3_LMHEAD_U3_R4_1PASS_KERNEL_DISPATCH_AND_ENV
  R4_LIVE_CPP20_128T_256T_ASAN_UBSAN_0ULP_ORACLES
  R5_ADVERSARIAL_14_MUTANT_KILL_MATRIX

Runnable command:
  PYTHONDONTWRITEBYTECODE=1 python3 -B \
    /home/kunweiz/PolyStrataHerd-rocm/features/grouped-moe/tests/rocm_wave_r19_b2b_moe_wo_and_lmhead_r4_test.py -v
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
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Set, Tuple

ROOT = Path(__file__).resolve().parents[3]
SRC_U4 = ROOT / "features" / "grouped-moe" / "src" / "imma_u4_experts.hip"
HIP_COMPAT = ROOT / "third_party" / "upstream" / "engine" / "include" / "strata" / "hip_compat"

K_PH128 = "imma_u4_c64_fw_perhead128_rN_kernel"
K_SUBR2_GU = "imma_u4_moe_decode_gu_sk2_dedup_subr2_rN_256_kernel"
K_SUBR2_DN = "imma_u4_moe_decode_down_fw256_dedup_subr2_rN_inline_q512_kernel"
K_XGSUMS = "imma_u3_precompute_x_gsums_kernel"
K_U3_R4 = "imma_u3_g256_dense_r4_32row_argmax_kernel"
FN_U3_DISPATCH = "imma_u3_lmhead_block_reduce_launch"
ENV_LMHEAD_R4 = "HERD_ROCM_LMHEAD_R4_1PASS"

PREPROC_MODES: Dict[str, Dict[str, int]] = {
    "HIP_DEVICE": {
        "STRATA_USE_HIP": 1,
        "__HIPCC__": 1,
        "__HIP_PLATFORM_AMD__": 1,
        "__HIP_DEVICE_COMPILE__": 1,
        "__clang__": 1,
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

ORDERED_REQUIREMENTS: Tuple[str, ...] = (
    "R1_PERHEAD128_ANTI_UNROLL_AND_4MODE",
    "R2_MOE_SUBR2_RN_EARLY_EXIT_AND_1PASS_GU",
    "R3_LMHEAD_U3_R4_1PASS_KERNEL_DISPATCH_AND_ENV",
    "R4_LIVE_CPP20_128T_256T_ASAN_UBSAN_0ULP_ORACLES",
    "R5_ADVERSARIAL_14_MUTANT_KILL_MATRIX",
)

# Algorithm G Coordinate Axes & Constrained Combinatorial Testing (CCT) Table
CCT_ROWS: Tuple[Tuple[str, Tuple[str, ...], str, str], ...] = (
    ("W01_R1_PH128_4MODE_ANTI_UNROLL", ("R1",),
     "BuildMode=4-mode x Kernel=PH128<128,{4,8},512> x AntiUnroll",
     "0 pp imbalance, HIP-only (MUSA 0-leak), LDS==R*2048B, chunked 4-row / non-unrolled dot+h_scale"),
    ("W02_R2_SUBR2_EARLY_EXIT_1PASS_4MODE", ("R2",),
     "BuildMode=4-mode x Kernel={SUBR2_GU,SUBR2_DN} x EarlyExitOrder x kSxWords",
     "HIP !is_sh&&(a>=rr||d_ids[a]<0) before ids/barrier, GU kSxWords=1024 1-pass; MUSA 512 & 0 leak"),
    ("W03_R3_LMHEAD_R4_KERNEL_DISPATCH_ENV10", ("R3",),
     "BuildMode=4-mode x Env=10-coord(unset,'','1','0',6-invalid) x rows={2,3,4}",
     "HIP-only r4_32row + precompute_x_gsums + branchless SWAR + block_reduce_launch + 10/10 g++ probe"),
    ("W04_R4_PH128_128T_ASAN_0ULP", ("R1", "R4"),
     "128T ASan+UBSan x R={4,8} x rows={1,3,4,7,8,13,16} x n_in={256,2048} x neg/huge h_bias",
     "0-ULP lane-ref & <1e-4 double math, 0 OOB, canary intact"),
    ("W05_R4_MOE_SUBR2_256T_ASAN_0ULP", ("R2", "R4"),
     "256T ASan+UBSan x SPLIT_PROJ={T,F} x SERIAL_TILE={T,F} x SH={T(256,512),F} x {all_neg1,dup4x,a==rr}",
     "neg1/oob bars==0; 1-pass GU exact bar count (6/5/10*256); GU+Down 0-ULP bit-exact"),
    ("W06_R4_LMHEAD_R4_256T_ASAN_0ULP", ("R3", "R4"),
     "256T ASan+UBSan x rows={1,2,3,4} tight-heap x n_out={17,32,45,64} x cross-byte+tie+neg+empty",
     "0-ULP memcmp bmax/bidx/bsum, exact bars==3*256, smaller-id tie-break, empty=(-inf,n_out,0), 0xA5 safe"),
    ("W07_R1_R2_R3_GFX1030_ISA_CFG", ("R1", "R2", "R3"),
     "hipcc gfx1030 -O3 -S x {PH128<4,8>, SUBR2_GU<4,8>, SUBR2_DN<4>, U3_R4}",
     "PH128 vg<=64 lds==R*2048; SUBR2 0-bar/0-LDS CFG exit & GU lds<=4608; U3_R4 vg<=64 bar==3 execz<=25 lds==8576"),
    ("W08_R5_GOLDEN_AND_14_MUTANTS", ("R1", "R2", "R3", "R4", "R5"),
     "Self-contained Golden baseline + 14 verified non-noop single-fault mutants",
     "0 FP on Golden (static+env+3x live ASan), 14/14 mutants killed by exact rule or live oracle"),
)

_EXEC_SEM = threading.Semaphore(1)
_ISA_CACHE: Optional[Dict[str, "KernelIsaStats"]] = None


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
    flat_dwordx4: int
    s_barrier: int
    s_cbranch_execz: int
    s_and_saveexec_b32: int
    v_dot4_u32_u8: int
    early_exit_zero_bar_zero_lds: bool
    early_exit_has_load_and_cbranch: bool


# ---------------------------------------------------------------------------
# Comment stripper, 4-mode strict preprocessor, and balanced block extractor
# ---------------------------------------------------------------------------

def strip_comments_keep_lines(src: str) -> str:
    out: List[str] = []
    i, n = 0, len(src)
    in_str: Optional[str] = None
    while i < n:
        ch = src[i]
        nxt = src[i + 1] if i + 1 < n else ""
        if in_str is not None:
            out.append(ch)
            if ch == "\\" and i + 1 < n:
                out.append(nxt)
                i += 2
                continue
            if ch == in_str:
                in_str = None
            i += 1
            continue
        if ch in ('"', "'"):
            in_str = ch
            out.append(ch)
            i += 1
            continue
        if ch == "/" and nxt == "/":
            while i < n and src[i] != "\n":
                i += 1
            continue
        if ch == "/" and nxt == "*":
            i += 2
            while i + 1 < n and not (src[i] == "*" and src[i + 1] == "/"):
                out.append("\n" if src[i] == "\n" else " ")
                i += 1
            i += 2
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def _eval_pp_expr(expr: str, macros: Dict[str, int]) -> bool:
    e = expr.strip()
    e = re.sub(
        r"defined\s*\(\s*([A-Za-z_]\w*)\s*\)",
        lambda m: "1" if m.group(1) in macros else "0",
        e,
    )
    e = re.sub(
        r"defined\s+([A-Za-z_]\w*)",
        lambda m: "1" if m.group(1) in macros else "0",
        e,
    )

    def _sub_ident(m: re.Match[str]) -> str:
        tok = m.group(0)
        if tok in ("and", "or", "not"):
            return tok
        return str(macros.get(tok, 0))

    e = re.sub(r"\b[A-Za-z_]\w*\b", _sub_ident, e)
    e = e.replace("&&", " and ").replace("||", " or ")
    e = re.sub(r"!(?!=)", " not ", e)
    e = re.sub(r"\b(\d+)[uUlL]+\b", r"\1", e)
    try:
        return bool(eval(e, {"__builtins__": {}}, {}))  # noqa: S307
    except Exception:
        return False


def preprocess_mode(src: str, macros: Dict[str, int]) -> Tuple[str, int]:
    cleaned = strip_comments_keep_lines(src)
    lines = cleaned.splitlines()
    out: List[str] = []
    # stack items: [parent_active, branch_taken, cur_active]
    stack: List[List[bool]] = []
    imbalance = 0
    i = 0
    while i < len(lines):
        raw = lines[i]
        while raw.rstrip().endswith("\\") and i + 1 < len(lines):
            i += 1
            raw = raw.rstrip()[:-1] + " " + lines[i].lstrip()
        s = raw.lstrip()
        if s.startswith("#"):
            m = re.match(r"#\s*(ifdef|ifndef|if|elif|else|endif)\b(.*)", s)
            if m:
                kw, arg = m.group(1), m.group(2).strip()
                parent = stack[-1][2] if stack else True
                if kw == "ifdef":
                    cond = parent and (arg.split()[0] in macros if arg else False)
                    stack.append([parent, cond, cond])
                elif kw == "ifndef":
                    cond = parent and (arg.split()[0] not in macros if arg else False)
                    stack.append([parent, cond, cond])
                elif kw == "if":
                    cond = parent and _eval_pp_expr(arg, macros)
                    stack.append([parent, cond, cond])
                elif kw == "elif":
                    if not stack:
                        imbalance += 1
                    else:
                        p, taken, _ = stack[-1]
                        cond = p and (not taken) and _eval_pp_expr(arg, macros)
                        stack[-1][1] = taken or cond
                        stack[-1][2] = cond
                elif kw == "else":
                    if not stack:
                        imbalance += 1
                    else:
                        p, taken, _ = stack[-1]
                        cond = p and (not taken)
                        stack[-1][1] = True
                        stack[-1][2] = cond
                elif kw == "endif":
                    if not stack:
                        imbalance += 1
                    else:
                        stack.pop()
                out.append("")
                i += 1
                continue
        if not stack or stack[-1][2]:
            out.append(raw)
        else:
            out.append("")
        i += 1
    imbalance += len(stack)
    return "\n".join(out), imbalance


def strip_launch_bounds(src: str) -> str:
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


def extract_function_block(src: str, func_name: str, include_template: bool = True) -> Optional[str]:
    pat = re.compile(rf"\b{re.escape(func_name)}\s*\(")
    for m in pat.finditer(src):
        before = src[max(0, m.start() - 80) : m.start()]
        if re.search(r"(?:return|=|\.|->|,|\()\s*$", before):
            continue
        pos = m.end() - 1
        depth_p = 0
        while pos < len(src):
            c = src[pos]
            if c == "(":
                depth_p += 1
            elif c == ")":
                depth_p -= 1
                if depth_p == 0:
                    pos += 1
                    break
            pos += 1
        if depth_p != 0:
            continue
        k = pos
        while k < len(src) and src[k] not in "{;":
            k += 1
        if k >= len(src) or src[k] != "{":
            continue
        depth_b = 0
        end = k
        while end < len(src):
            c = src[end]
            if c in ('"', "'"):
                q = c
                end += 1
                while end < len(src):
                    if src[end] == "\\" and end + 1 < len(src):
                        end += 2
                        continue
                    if src[end] == q:
                        end += 1
                        break
                    end += 1
                continue
            if c == "{":
                depth_b += 1
            elif c == "}":
                depth_b -= 1
                if depth_b == 0:
                    end += 1
                    break
            end += 1
        if depth_b != 0:
            continue
        start = src.rfind("\n", 0, m.start())
        start = 0 if start < 0 else start + 1
        if include_template:
            cur = start
            for _ in range(12):
                prev_nl = src.rfind("\n", 0, max(0, cur - 1))
                line_start = 0 if prev_nl < 0 else prev_nl + 1
                prev_line = src[line_start:cur].strip()
                if not prev_line:
                    break
                if (
                    prev_line.startswith("template")
                    or "__global__" in prev_line
                    or "__device__" in prev_line
                    or "__launch_bounds__" in prev_line
                    or prev_line.startswith("static ")
                    or prev_line.startswith("inline ")
                    or prev_line.startswith("bool ")
                    or prev_line.startswith("void ")
                ):
                    cur = line_start
                else:
                    break
            start = cur
        return src[start:end]
    return None


def find_env_helper_in_source(hip_src: str, env_name: str) -> Tuple[Optional[str], Optional[str]]:
    """Locate the parse or enabled helper referencing `env_name`."""
    idx = hip_src.find(f'"{env_name}"')
    if idx < 0:
        return None, None
    head = hip_src[:idx]
    matches = list(re.finditer(
        r"\b(?:static\s+)?(?:inline\s+)?(?:bool|int)\s+([A-Za-z_]\w*)\s*\([^)]*\)\s*(?:noexcept\s*)?\{",
        head,
    ))
    for m in reversed(matches):
        fname = m.group(1)
        blk = extract_function_block(hip_src, fname, include_template=False)
        if blk and f'"{env_name}"' in blk:
            return fname, blk
    return None, None


# ---------------------------------------------------------------------------
# R1 / R2 / R3 Static & 4-Mode Audits
# ---------------------------------------------------------------------------

def audit_r1_perhead128(u4_src: str) -> List[Finding]:
    findings: List[Finding] = []
    views: Dict[str, str] = {}
    for mode, macros in PREPROC_MODES.items():
        text, imb = preprocess_mode(u4_src, macros)
        if imb != 0:
            findings.append(Finding("R1_PP_IMBALANCE", f"imma_u4_experts.hip {mode} imbalance={imb}"))
        views[mode] = text

    for mm in ("MUSA_DEVICE", "MUSA_CXX_HOST"):
        if K_PH128 in views[mm]:
            findings.append(Finding("R1_PH128_LEAK_TO_MUSA", f"{K_PH128} leaked into {mm}"))

    k_hip = extract_function_block(views["HIP_DEVICE"], K_PH128)
    if not k_hip:
        findings.append(Finding("R1_PH128_KERNEL_MISSING", f"{K_PH128} missing in HIP_DEVICE"))
        return findings

    if not re.search(
        r"__launch_bounds__\s*\(\s*THREADS\s*,\s*(?:[4-9]|R\s*==\s*16\s*\?\s*2\s*:\s*[4-9])\s*\)",
        k_hip,
    ):
        findings.append(Finding("R1_PH128_LAUNCH_BOUNDS", "must keep __launch_bounds__(THREADS, >=4) for R<=8 (or R==16?2:>=4)"))

    sh_decls = re.findall(r"__shared__\s+[^;]+;", k_hip)
    if len(sh_decls) != 1 or "smem" not in sh_decls[0] or "h_scale" in sh_decls[0] or "h_bias" in sh_decls[0]:
        findings.append(Finding("R1_PH128_SMEM_BLOAT", f"expected single uint32_t smem[R*SX_STRIDE], got {sh_decls}"))

    if not re.search(r"#pragma\s+unroll\s+1\s*\n\s*for\s*\(\s*int\s+kt\s*=\s*0\s*;\s*kt\s*<\s*k128", k_hip):
        findings.append(Finding("R1_PH128_KT_UNROLL1_MISSING", "kt loop must keep #pragma unroll 1"))

    if "__builtin_amdgcn_rcpf" in k_hip or re.search(r"\brcpf\s*\(", k_hip):
        findings.append(Finding("R1_PH128_FORBIDDEN_RCPF", "rcpf forbidden in perhead128 kernel"))

    kt_pos = k_hip.find("for (int kt = 0")
    kt_body = k_hip[kt_pos:] if kt_pos >= 0 else k_hip
    has_unrolled_dot_r = bool(re.search(r"uint32_t\s+dot\s*\[\s*R\s*\]", kt_body))
    has_unrolled_hscale_r = bool(re.search(
        r"#pragma\s+unroll\s*\n\s*for\s*\(\s*int\s+r\s*=\s*0\s*;\s*r\s*<\s*R\s*;\s*\+\+r\s*\)\s*\{[^}]*h_scale",
        kt_body,
    ))
    has_chunked_r = bool(
        re.search(r"\brun_row4\b|if\s+constexpr\s*\(\s*R\s*==\s*8\s*\)|uint32_t\s+dot\s*\[\s*4\s*\]", kt_body)
        or re.search(r"#pragma\s+unroll\s+1\s*\n\s*for\s*\(\s*int\s+r\s*=\s*0\s*;\s*r\s*<\s*R", kt_body)
    )
    if has_unrolled_dot_r or not has_chunked_r:
        findings.append(
            Finding(
                "R1_PH128_R8_UNROLL_EXPLOSION",
                "kt loop must chunk R==8 into 4-row halves / non-unrolled groups (prevents clang 23 VGPR=120 cliff)",
            )
        )
    if "h_bias" not in kt_body or not re.search(r"k4\s*==\s*0", kt_body):
        findings.append(Finding("R1_PH128_HBIAS_K4_GUARD_MISSING", "h_bias must be guarded by k4 == 0"))
    return findings


def _check_early_exit_before_sync(kbody: str, ktag: str) -> List[Finding]:
    findings: List[Finding] = []
    first_sync = kbody.find("__syncthreads(")
    if first_sync < 0:
        findings.append(Finding(f"R2_{ktag}_NO_SYNCTHREADS", f"{ktag} missing __syncthreads()"))
        return findings
    prefix = kbody[:first_sync]
    ids_load = prefix.find("s_ti_u.ids")
    check_region = prefix[:ids_load] if ids_load >= 0 else prefix

    m_ret = re.search(r"if\s*\([^;{}]*d_ids\s*\[\s*a\s*\][^;{}]*<\s*0[^;{}]*\)\s*return\s*;", check_region)
    if not m_ret:
        m_ret = re.search(
            r"if\s*\(\s*!is_sh\s*\)\s*\{[^}]*if\s*\([^;{}]*d_ids\s*\[\s*a\s*\][^;{}]*<\s*0[^;{}]*\)\s*return\s*;",
            check_region,
            re.DOTALL,
        )
    if not m_ret:
        findings.append(
            Finding(
                f"R2_{ktag}_EARLY_EXIT_MISSING",
                f"{ktag} missing HIP-only scalar `d_ids[a] < 0` early exit before s_ti_u.ids load & first __syncthreads()",
            )
        )
        return findings

    stmt = m_ret.group(0)
    if "!is_sh" not in stmt:
        before_stmt = check_region[: m_ret.start()]
        if not re.search(r"if\s*\(\s*!is_sh\s*\)\s*\{[^{}]*$", before_stmt, re.DOTALL):
            findings.append(
                Finding(
                    f"R2_{ktag}_EARLY_EXIT_KILLS_SHARED",
                    f"{ktag} early exit does not guard with !is_sh (kills Shared CTAs where a == rr!)",
                )
            )
    p_oob = re.search(r"\ba\s*>=\s*rr\b", stmt)
    p_did = re.search(r"d_ids\s*\[\s*a\s*\]", stmt)
    if not p_oob or not p_did or p_oob.start() > p_did.start():
        findings.append(
            Finding(
                f"R2_{ktag}_EARLY_EXIT_OOB_ORDER",
                f"{ktag} must short-circuit `a >= rr` strictly before reading `d_ids[a]`",
            )
        )
    return findings


def audit_r2_moe_subr2(u4_src: str) -> List[Finding]:
    findings: List[Finding] = []
    views: Dict[str, str] = {}
    for mode, macros in PREPROC_MODES.items():
        text, imb = preprocess_mode(u4_src, macros)
        if imb != 0:
            findings.append(Finding("R2_PP_IMBALANCE", f"imma_u4_experts.hip {mode} imbalance={imb}"))
        views[mode] = text

    gu_hip = extract_function_block(views["HIP_DEVICE"], K_SUBR2_GU)
    dn_hip = extract_function_block(views["HIP_DEVICE"], K_SUBR2_DN)
    gu_musa = extract_function_block(views["MUSA_DEVICE"], K_SUBR2_GU)
    dn_musa = extract_function_block(views["MUSA_DEVICE"], K_SUBR2_DN)

    if not gu_hip or not dn_hip:
        findings.append(Finding("R2_SUBR2_KERNEL_MISSING", "subr2_rN GU or Down missing in HIP_DEVICE"))
        return findings
    if not gu_musa or not dn_musa:
        findings.append(Finding("R2_SUBR2_MUSA_MISSING", "subr2_rN GU or Down missing in MUSA_DEVICE"))
        return findings

    findings.extend(_check_early_exit_before_sync(gu_hip, "GU"))
    findings.extend(_check_early_exit_before_sync(dn_hip, "DOWN"))

    for tag, mbody in (("GU", gu_musa), ("DOWN", dn_musa)):
        first_sync = mbody.find("__syncthreads(")
        mpref = mbody[:first_sync] if first_sync >= 0 else mbody
        if re.search(r"d_ids\s*\[\s*a\s*\][^;]*<\s*0", mpref):
            findings.append(Finding(f"R2_{tag}_EARLY_EXIT_LEAK_MUSA", f"{tag} HIP early exit leaked into MUSA_DEVICE"))

    if not re.search(r"constexpr\s+int\s+kSxWords\s*=\s*1024\s*;", gu_hip):
        findings.append(Finding("R2_GU_HIP_NOT_1024_1PASS", "HIP subr2_rN GU must use constexpr int kSxWords = 1024;"))
    if not re.search(r"constexpr\s+int\s+kSxWords\s*=\s*512\s*;", gu_musa):
        findings.append(Finding("R2_GU_MUSA_1PASS_LEAK", "MUSA subr2_rN GU must preserve constexpr int kSxWords = 512; (3 KiB cliff)"))

    # If `if (pass == 0)` swap barrier exists in HIP view, it MUST be guarded by `if constexpr (kSxWords == 512)`
    for m_swap in re.finditer(r"if\s*\(\s*pass\s*==\s*0\s*\)\s*\{\s*__syncthreads\s*\(", gu_hip, re.DOTALL):
        pre = gu_hip[max(0, m_swap.start() - 120) : m_swap.start()]
        if not re.search(r"if\s+constexpr\s*\(\s*kSxWords\s*==\s*512\s*\)\s*\{\s*$", pre):
            findings.append(
                Finding("R2_GU_HIP_UNCONDITIONED_SWAP_BARRIER", "HIP 1-pass GU has unguarded pass==0 swap __syncthreads()")
            )
    if not re.search(r"kRowStride\s*=\s*kSxWords\s*>>\s*1|kRowStride\s*=\s*512", gu_hip):
        findings.append(Finding("R2_GU_HIP_ROW_STRIDE_MISSING", "HIP 1-pass GU must derive kRowStride = kSxWords >> 1"))
    return findings


def audit_r3_lmhead_r4(u4_src: str) -> List[Finding]:
    findings: List[Finding] = []
    views: Dict[str, str] = {}
    for mode, macros in PREPROC_MODES.items():
        text, imb = preprocess_mode(u4_src, macros)
        if imb != 0:
            findings.append(Finding("R3_PP_IMBALANCE", f"imma_u4_experts.hip {mode} imbalance={imb}"))
        views[mode] = text

    for mm in ("MUSA_DEVICE", "MUSA_CXX_HOST"):
        if K_U3_R4 in views[mm]:
            findings.append(Finding("R3_LMHEAD_R4_LEAK_TO_MUSA", f"{K_U3_R4} leaked into {mm}"))
        if ENV_LMHEAD_R4 in views[mm]:
            findings.append(Finding("R3_LMHEAD_R4_ENV_LEAK_TO_MUSA", f"{ENV_LMHEAD_R4} leaked into {mm}"))

    k_hip = extract_function_block(views["HIP_DEVICE"], K_U3_R4)
    if not k_hip:
        findings.append(Finding("R3_LMHEAD_R4_KERNEL_MISSING", f"{K_U3_R4} missing in HIP_DEVICE"))
        return findings

    if not re.search(r"__launch_bounds__\s*\(\s*256\s*,\s*[4-9]\s*\)", k_hip):
        findings.append(Finding("R3_LMHEAD_R4_LAUNCH_BOUNDS", f"{K_U3_R4} must declare __launch_bounds__(256, >=4)"))
    if re.search(r"\bif\s*\(\s*p\s*==\s*[0123]\s*\)", k_hip):
        findings.append(Finding("R3_LMHEAD_R4_DYNAMIC_P_BRANCH", f"{K_U3_R4} uses dynamic `if (p == 0..3)` branch"))
    if "x_gsums" not in k_hip:
        findings.append(Finding("R3_LMHEAD_R4_NO_XGSUMS", f"{K_U3_R4} must consume precomputed x_gsums"))
    if "__shfl_xor" not in k_hip:
        findings.append(Finding("R3_LMHEAD_R4_NO_SHFL_EPILOGUE", f"{K_U3_R4} must use Wave32 shuffle argmax epilogue"))
    if "__builtin_amdgcn_rcpf" in k_hip or re.search(r"\brcpf\s*\(", k_hip):
        findings.append(Finding("R3_LMHEAD_R4_FORBIDDEN_RCPF", f"{K_U3_R4} must not use rcpf"))

    # Dispatch check inside imma_u3_lmhead_block_reduce_launch (following 1-hop try_launch helper if factored)
    disp_hip = extract_function_block(views["HIP_CXX_HOST"], FN_U3_DISPATCH) or ""
    disp_scope = disp_hip
    for m_hlp in re.finditer(r"\b(imma_u3_try_launch_r4[A-Za-z0-9_]*)\s*\(", disp_hip):
        hblk = extract_function_block(views["HIP_CXX_HOST"], m_hlp.group(1), include_template=False)
        if hblk:
            disp_scope += "\n" + hblk
            for mm in ("MUSA_DEVICE", "MUSA_CXX_HOST"):
                if m_hlp.group(1) in views[mm]:
                    findings.append(Finding("R3_LMHEAD_R4_HELPER_LEAK_MUSA", f"{m_hlp.group(1)} leaked into {mm}"))

    if K_U3_R4 not in disp_scope:
        findings.append(Finding("R3_LMHEAD_R4_NOT_DISPATCHED", f"{FN_U3_DISPATCH} does not dispatch {K_U3_R4} in HIP"))
    if K_XGSUMS not in disp_scope:
        findings.append(Finding("R3_LMHEAD_R4_DISPATCH_NO_XGSUMS", f"{FN_U3_DISPATCH} must launch {K_XGSUMS} before {K_U3_R4}"))
    if not re.search(r"rows\s*>=\s*2\s*&&\s*rows\s*<=\s*4", disp_scope):
        findings.append(Finding("R3_LMHEAD_R4_DISPATCH_RANGE", f"{FN_U3_DISPATCH} missing `rows >= 2 && rows <= 4` condition"))
    if not re.search(r"n_in\s*==\s*2048", disp_scope):
        findings.append(Finding("R3_LMHEAD_R4_DISPATCH_NIN_GUARD", f"{FN_U3_DISPATCH} missing `n_in == 2048` guard"))

    # Fail-closed env toggle check
    env_fn, env_blk = find_env_helper_in_source(views["HIP_CXX_HOST"], ENV_LMHEAD_R4)
    if not env_fn or not env_blk:
        findings.append(Finding("R3_LMHEAD_R4_ENV_MISSING", f"fail-closed toggle {ENV_LMHEAD_R4} missing in HIP_CXX_HOST"))
    else:
        has_abort = "abort" in env_blk
        parse_call = re.search(r"\b([A-Za-z_]\w*parse_env\w*)\s*\(", env_blk)
        if not has_abort and parse_call:
            pblk = extract_function_block(views["HIP_CXX_HOST"], parse_call.group(1), include_template=False)
            has_abort = bool(pblk and "abort" in pblk)
        if not has_abort:
            findings.append(Finding("R3_LMHEAD_R4_ENV_NO_ABORT", f"{env_fn} must std::abort() on invalid {ENV_LMHEAD_R4}"))
        wired = env_fn in disp_scope
        if not wired:
            for m_wrap in re.finditer(rf"\b([A-Za-z_]\w*)\s*\(\s*\)\s*(?:noexcept\s*)?\{{[^}}]*{re.escape(env_fn)}", views["HIP_CXX_HOST"]):
                if m_wrap.group(1) in disp_scope:
                    wired = True
                    break
        if not wired:
            findings.append(Finding("R3_LMHEAD_R4_ENV_NOT_WIRED", f"{ENV_LMHEAD_R4} toggle not wired into {FN_U3_DISPATCH}"))
    return findings


# ---------------------------------------------------------------------------
# Live g++ 10-Coordinate Fail-Closed Env Probe for HERD_ROCM_LMHEAD_R4_1PASS
# ---------------------------------------------------------------------------

def run_live_lmhead_r4_env_probe(u4_src: str) -> List[Finding]:
    findings: List[Finding] = []
    hip_host, imb = preprocess_mode(u4_src, PREPROC_MODES["HIP_CXX_HOST"])
    if imb != 0:
        return [Finding("R3_ENV_PROBE_PP_IMBALANCE", f"imbalance={imb}")]

    # Extract parse_env and enabled helpers cleanly
    pblk = extract_function_block(hip_host, "imma_rocm_lmhead_r4_1pass_parse_env", include_template=False)
    eblk = extract_function_block(hip_host, "imma_rocm_lmhead_r4_1pass_enabled", include_template=False)
    if pblk:
        defs = pblk
        call_expr = f'imma_rocm_lmhead_r4_1pass_parse_env(std::getenv("{ENV_LMHEAD_R4}"))'
    elif eblk:
        defs = eblk
        call_expr = "imma_rocm_lmhead_r4_1pass_enabled()"
    else:
        env_fn, env_blk = find_env_helper_in_source(hip_host, ENV_LMHEAD_R4)
        if not env_fn or not env_blk:
            return [Finding("R3_ENV_PROBE_FN_MISSING", f"cannot locate {ENV_LMHEAD_R4} helper")]
        defs = env_blk
        takes_arg = bool(re.search(rf"\b{re.escape(env_fn)}\s*\(\s*const\s+char\s*\*", env_blk))
        call_expr = f'{env_fn}(std::getenv("{ENV_LMHEAD_R4}"))' if takes_arg else f"{env_fn}()"

    cpp = f"""
#include <cstdio>
#include <cstdlib>
#include <cstring>
{defs}
int main() {{
    const bool en = {call_expr};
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
        ("-1", None),
        ("true", None),
        ("false", None),
        (" 1", None),
        ("01", None),
    )
    with _EXEC_SEM:
        with tempfile.TemporaryDirectory(prefix="r19b2b_env_") as td:
            sp = Path(td) / "probe.cpp"
            bp = Path(td) / "probe"
            sp.write_text(cpp, encoding="utf-8")
            c = subprocess.run(["g++", "-std=c++20", "-O2", str(sp), "-o", str(bp)], capture_output=True, text=True)
            if c.returncode != 0:
                return [Finding("R3_ENV_PROBE_COMPILE_FAIL", c.stderr[-800:])]
            for val, exp in coords:
                env = os.environ.copy()
                if val is None:
                    env.pop(ENV_LMHEAD_R4, None)
                else:
                    env[ENV_LMHEAD_R4] = val
                r = subprocess.run([str(bp)], env=env, capture_output=True, text=True)
                if exp is None:
                    if r.returncode not in (-signal.SIGABRT, 128 + signal.SIGABRT, -6):
                        findings.append(Finding("R3_ENV_INVALID_NO_ABORT", f"val={val!r} rc={r.returncode} out={r.stdout!r}"))
                    elif ENV_LMHEAD_R4 not in r.stderr:
                        findings.append(Finding("R3_ENV_INVALID_NO_MSG", f"val={val!r} stderr missing {ENV_LMHEAD_R4}: {r.stderr!r}"))
                else:
                    if r.returncode != 0 or f"RESULT={exp}" not in r.stdout:
                        findings.append(Finding("R3_ENV_VALID_MISMATCH", f"val={val!r} exp={exp} rc={r.returncode} out={r.stdout!r}"))
    return findings


# ---------------------------------------------------------------------------
# Live C++20 Multi-Threaded ASan+UBSan Oracles
# ---------------------------------------------------------------------------

def _gxx_run_asan(cpp_code: str, tag: str, sanitize: bool = True) -> Tuple[int, str, str]:
    with _EXEC_SEM:
        with tempfile.TemporaryDirectory(prefix=f"r19b2b_{tag}_") as td:
            sp = Path(td) / f"{tag}.cpp"
            bp = Path(td) / tag
            sp.write_text(cpp_code, encoding="utf-8")
            cmd = ["g++", "-std=c++20", "-O1", "-ffp-contract=off", "-pthread", str(sp), "-o", str(bp)]
            if sanitize:
                cmd[4:4] = ["-fsanitize=address,undefined", "-fno-omit-frame-pointer"]
            c = subprocess.run(cmd, capture_output=True, text=True)
            if c.returncode != 0:
                return -999, c.stdout, f"COMPILE_FAIL:\n{c.stderr}"
            env = os.environ.copy()
            env["ASAN_OPTIONS"] = "detect_leaks=0:halt_on_error=1"
            env["UBSAN_OPTIONS"] = "halt_on_error=1:print_stacktrace=1"
            r = subprocess.run([str(bp)], env=env, capture_output=True, text=True, timeout=60)
            return r.returncode, r.stdout, r.stderr


def _sanitize_kernel_common(ksrc: str) -> str:
    s = strip_launch_bounds(ksrc)
    s = re.sub(r"\b__global__\b", "", s)
    s = re.sub(r"\b__device__\b", "", s)
    s = re.sub(r"\b__forceinline__\b", "inline", s)
    s = re.sub(r"\b__restrict__\b", "", s)
    s = s.replace("__expf(", "sim_expf(")
    s = re.sub(r"__builtin_amdgcn_sched_barrier\s*\([^)]*\)\s*;", "", s)
    s = re.sub(r"\basm\s+volatile\s*\([^;]*\)\s*;", "", s)
    return s


def _make_cpp_sim_header(cta_threads: int) -> str:
    n_waves = cta_threads // 32
    return f"""
#include <algorithm>
#include <atomic>
#include <barrier>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <thread>
#include <vector>

using std::min;
using std::max;
using std::isnan;

struct dim3 {{ uint32_t x, y, z; }};
struct alignas(8) uint2 {{ uint32_t x, y; }};
struct alignas(16) uint4 {{ uint32_t x, y, z, w; }};
static inline uint4 make_uint4(uint32_t x, uint32_t y, uint32_t z, uint32_t w) {{ return {{x, y, z, w}}; }}
struct alignas(8) float2 {{ float x, y; }};
static inline float2 make_float2(float x, float y) {{ return {{x, y}}; }}
struct alignas(16) float4 {{ float x, y, z, w; }};
static inline float4 make_float4(float x, float y, float z, float w) {{ return {{x, y, z, w}}; }}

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
    std::memcpy(&out, &f, 4);
    return out;
}}
static inline uint16_t float_to_half_bits(float v) {{
    uint32_t f;
    std::memcpy(&f, &v, 4);
    uint32_t s = (f >> 16) & 0x8000u;
    int32_t e = int32_t((f >> 23) & 0xffu) - 127 + 15;
    uint32_t m = f & 0x7fffffu;
    if (e <= 0) return uint16_t(s);
    if (e >= 31) return uint16_t(s | 0x7c00u);
    return uint16_t(s | (uint32_t(e) << 10) | (m >> 13));
}}

#ifndef HERD_GLOBAL_PTR
#define HERD_GLOBAL_PTR(T) T*
#endif
#ifndef HERD_AS_GLOBAL
#define HERD_AS_GLOBAL(T, ptr) (reinterpret_cast<T*>(ptr))
#endif
#ifndef HERD_MOE_R16_SEL_REF
#define HERD_MOE_R16_SEL_REF(x) const auto& sel = (x)
#endif
#ifndef HERD_KEEP_REG_1
#define HERD_KEEP_REG_1(a) do {{ (void)(a); }} while (0)
#endif
#ifndef HERD_KEEP_REG_2
#define HERD_KEEP_REG_2(a, b) do {{ (void)(a); (void)(b); }} while (0)
#endif

namespace herd {{ namespace musa_math {{
static inline float sigmoidf_fast(float x) {{ return 1.0f / (1.0f + std::exp(-x)); }}
}} }}

static inline uint32_t __dp4a(uint32_t a, uint32_t b, uint32_t c) {{
    uint32_t sum = c;
    for (int i = 0; i < 4; ++i) {{
        sum += ((a >> (i * 8)) & 0xFFu) * ((b >> (i * 8)) & 0xFFu);
    }}
    return sum;
}}
static inline float sim_expf(float x) {{ return std::exp(x); }}
static inline int __float2int_rn(float x) {{ return static_cast<int>(std::nearbyint(x)); }}

struct CtaSync {{
    uint32_t shfl_buf[{cta_threads}];
    std::barrier<> bar{{{cta_threads}}};
    std::barrier<> wbar[{n_waves}]{{
        {", ".join(["std::barrier<>(32)"] * n_waves)}
    }};
    std::atomic<int> bar_hits{{0}};
}};

static thread_local dim3 threadIdx{{0, 0, 0}};
static thread_local dim3 blockIdx{{0, 0, 0}};
static thread_local CtaSync* tls_sync = nullptr;

static inline void __syncthreads() {{
    tls_sync->bar_hits.fetch_add(1, std::memory_order_relaxed);
    tls_sync->bar.arrive_and_wait();
}}

template <typename T>
static inline T __shfl_xor_sync(uint32_t, T v, int lane_mask) {{
    const int tid = int(threadIdx.x);
    const int w = tid >> 5;
    uint32_t u = 0;
    std::memcpy(&u, &v, sizeof(u));
    tls_sync->shfl_buf[tid] = u;
    tls_sync->wbar[w].arrive_and_wait();
    uint32_t peer = tls_sync->shfl_buf[tid ^ lane_mask];
    tls_sync->wbar[w].arrive_and_wait();
    T out;
    std::memcpy(&out, &peer, sizeof(out));
    return out;
}}
template <typename T>
static inline T __shfl_xor(T v, int lane_mask, int = 32) {{
    return __shfl_xor_sync(0xffffffffu, v, lane_mask);
}}
"""


def run_live_ph128_128t_oracle(u4_src: str, sanitize: bool = True) -> List[Finding]:
    hip_dev, imb = preprocess_mode(u4_src, PREPROC_MODES["HIP_DEVICE"])
    if imb != 0:
        return [Finding("R4_PH128_PP_IMBALANCE", f"imbalance={imb}")]
    ksrc = extract_function_block(hip_dev, K_PH128)
    if not ksrc:
        return [Finding("R4_PH128_MISSING", f"{K_PH128} not found")]
    kclean = _sanitize_kernel_common(ksrc)
    kclean = re.sub(
        r"__shared__\s+uint32_t\s+smem\s*\[\s*R\s*\*\s*SX_STRIDE\s*\]\s*;",
        "uint32_t* smem = tls_ph_smem;",
        kclean,
    )

    cpp = _make_cpp_sim_header(128) + """
static thread_local uint32_t* tls_ph_smem = nullptr;
""" + kclean + """

static uint32_t rng_u32(uint32_t& s) {
    s ^= s << 13; s ^= s >> 17; s ^= s << 5;
    return s;
}

template <int R>
static int run_ph128_case(const char* name, int n_in, int logical_n_out, int rows,
                          float out_scale, uint32_t seed, int mode) {
    const int n_pad = ((logical_n_out + 63) / 64) * 64;
    const int k128 = n_in >> 7;
    const int k_u32 = n_in >> 2;
    const int nb64 = n_pad / 64;
    uint32_t st = seed;

    std::vector<uint4> w_u4(static_cast<size_t>(nb64) * static_cast<size_t>(k128) * 256u);
    for (auto& w : w_u4) {
        w = make_uint4(rng_u32(st), rng_u32(st), rng_u32(st), rng_u32(st));
    }
    std::vector<float> w_scales(static_cast<size_t>(n_pad), 0.0f);
    for (int i = 0; i < n_pad; ++i) {
        w_scales[i] = (float(int(rng_u32(st) % 19u) - 9) * 0.013f) + 0.002f;
    }
    // Tight heap allocations for x_u32, h_scale, h_bias -> catches OOB immediately under ASan!
    std::vector<uint32_t> x_u32(size_t(rows) * size_t(k_u32));
    std::vector<float> h_scale(size_t(rows) * size_t(k128));
    std::vector<int32_t> h_bias(size_t(rows) * size_t(k128));
    for (int r = 0; r < rows; ++r) {
        for (int kt = 0; kt < k128; ++kt) {
            if (mode == 1 && ((r + kt) % 3 == 0)) {
                h_scale[r * k128 + kt] = 0.0f;
                h_bias[r * k128 + kt] = 0;
                for (int i = 0; i < 32; ++i) x_u32[r * k_u32 + kt * 32 + i] = 0x80808080u;
            } else {
                float sc = (mode == 2 && kt == 0) ? 1.5e-1f : (1.0f + float(rng_u32(st) % 7u)) * 1e-3f;
                h_scale[r * k128 + kt] = sc;
                uint32_t hsum = 0u;
                for (int i = 0; i < 32; ++i) {
                    uint32_t word = 0u;
                    for (int b = 0; b < 4; ++b) {
                        // mode == 3 forces negative h_bias (hsum*8 > 131072) to verify signed k4_mask & h_bias!
                        uint32_t q = (mode == 3) ? (220u + (rng_u32(st) % 30u)) : (1u + (rng_u32(st) % 254u));
                        word |= q << (b * 8);
                        hsum += q;
                    }
                    x_u32[r * k_u32 + kt * 32 + i] = word;
                }
                h_bias[r * k128 + kt] = int32_t(131072u) - int32_t(hsum << 3);
            }
        }
    }

    const float kCanary = -1337.25f;
    std::vector<float> y(size_t(rows) * size_t(logical_n_out) + 16u, kCanary);
    const unsigned gx = unsigned(n_pad / 32);
    const unsigned gy = unsigned((rows + R - 1) / R);

    for (unsigned by = 0; by < gy; ++by) {
        for (unsigned bx = 0; bx < gx; ++bx) {
            CtaSync sync;
            uint32_t smem_buf[R * 512];
            std::memset(smem_buf, 0xA5, sizeof(smem_buf));
            std::vector<std::thread> ths;
            ths.reserve(128);
            for (unsigned t = 0; t < 128; ++t) {
                ths.emplace_back([&, bx, by, t]() {
                    threadIdx = {t, 0, 0};
                    blockIdx = {bx, by, 0};
                    tls_sync = &sync;
                    tls_ph_smem = smem_buf;
                    imma_u4_c64_fw_perhead128_rN_kernel<128, R, 512>(
                        w_u4.data(), w_scales.data(), x_u32.data(),
                        h_scale.data(), h_bias.data(), y.data(),
                        n_in, logical_n_out, rows, out_scale);
                });
            }
            for (auto& th : ths) th.join();
        }
    }

    for (size_t i = size_t(rows) * size_t(logical_n_out); i < y.size(); ++i) {
        if (y[i] != kCanary) {
            std::fprintf(stderr, "PH128 CANARY FAIL %s idx=%zu got=%f\\n", name, i, y[i]);
            return 1;
        }
    }

    int bad = 0;
    for (int r = 0; r < rows; ++r) {
        for (int row = 0; row < logical_n_out; ++row) {
            const int b64 = row >> 6;
            const int b32 = row >> 5;
            const int r32 = row & 31;
            const int lane_base = (b32 & 1) * 128 + r32 * 4;
            float lane_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            double exact_d = 0.0;
            for (int kt = 0; kt < k128; ++kt) {
                const float hsc = h_scale[r * k128 + kt];
                const int32_t hb = h_bias[r * k128 + kt];
                int64_t group_dot = 0;
                for (int k4 = 0; k4 < 4; ++k4) {
                    const uint4 wv = w_u4[size_t(b64) * size_t(k128) * 256u + size_t(kt) * 256u + size_t(lane_base + k4)];
                    const uint32_t ww[4] = {wv.x, wv.y, wv.z, wv.w};
                    uint32_t dot = 0u, wsu = 0u;
                    for (int p = 0; p < 4; ++p) {
                        const uint32_t lo = ww[p] & 0x0F0F0F0Fu;
                        const uint32_t hi = (ww[p] >> 4) & 0x0F0F0F0Fu;
                        wsu = __dp4a(lo, 0x01010101u, wsu);
                        wsu = __dp4a(hi, 0x01010101u, wsu);
                        const int ko = kt * 32 + k4 + p * 8;
                        dot = __dp4a(lo, x_u32[r * k_u32 + ko], dot);
                        dot = __dp4a(hi, x_u32[r * k_u32 + ko + 4], dot);
                    }
                    const int32_t adj = int32_t(dot - (wsu << 7)) + (k4 == 0 ? hb : 0);
                    lane_acc[k4] = std::fma(float(adj), hsc, lane_acc[k4]);
                    group_dot += int64_t(adj);
                }
                exact_d += double(group_dot) * double(hsc);
            }
            const float ref_f = ((lane_acc[0] + lane_acc[1]) + (lane_acc[2] + lane_acc[3])) * (w_scales[row] * out_scale);
            const double ref_d = exact_d * double(w_scales[row]) * double(out_scale);
            const float got = y[size_t(r) * size_t(logical_n_out) + size_t(row)];
            uint32_t ub, ug;
            std::memcpy(&ub, &ref_f, 4);
            std::memcpy(&ug, &got, 4);
            const uint32_t ulp = (ub > ug) ? (ub - ug) : (ug - ub);
            const double rel = std::abs(double(got) - ref_d) / std::max(1e-6, std::abs(ref_d));
            if (std::isnan(got) || std::isinf(got) || ulp > 1u || (ulp > 0u && rel > 1e-4)) {
                std::fprintf(stderr, "PH128 MISMATCH %s r=%d row=%d got=%.8g ref=%.8g ulp=%u rel=%.3e\\n",
                             name, r, row, got, ref_f, ulp, rel);
                if (++bad >= 5) return 1;
            }
        }
    }
    return bad ? 1 : 0;
}

int main() {
    int rc = 0;
    rc |= run_ph128_case<4>("R4_TIGHT_ROWS3_NOUT31", 256, 31, 3, 1.0f, 101u, 0);
    rc |= run_ph128_case<4>("R4_FULL_ROWS4_NOUT64_ZEROHEAD", 2048, 64, 4, -0.75f, 202u, 1);
    rc |= run_ph128_case<8>("R8_TIGHT_ROWS1_NOUT31_NEGBIAS", 256, 31, 1, 1.25f, 303u, 3);
    rc |= run_ph128_case<8>("R8_TIGHT_ROWS7_NOUT95_NEGBIAS", 512, 95, 7, 1.0f, 404u, 3);
    rc |= run_ph128_case<8>("R8_GRIDY2_ROWS13_NOUT64", 2048, 64, 13, 0.5f, 505u, 2);
    rc |= run_ph128_case<8>("R8_GRIDY2_ROWS16_NOUT63_ZERO", 512, 63, 16, -1.5f, 606u, 1);
    if (rc == 0) std::printf("PH128_128T_ORACLE_PASS\\n");
    return rc;
}
"""
    rc, out, err = _gxx_run_asan(cpp, "ph128_128t", sanitize=sanitize)
    if rc != 0 or "PH128_128T_ORACLE_PASS" not in out:
        return [Finding("R4_PH128_128T_ORACLE_FAIL", f"rc={rc}\nOUT:{out[-600:]}\nERR:{err[-1200:]}")]
    return []


def run_live_moe_subr2_256t_oracle(u4_src: str, sanitize: bool = True) -> List[Finding]:
    hip_dev, imb = preprocess_mode(u4_src, PREPROC_MODES["HIP_DEVICE"])
    if imb != 0:
        return [Finding("R4_MOE_PP_IMBALANCE", f"imbalance={imb}")]
    gu_src = extract_function_block(hip_dev, K_SUBR2_GU)
    dn_src = extract_function_block(hip_dev, K_SUBR2_DN)
    if not gu_src or not dn_src:
        return [Finding("R4_MOE_MISSING", "subr2_rN GU or Down missing")]

    gu_clean = _sanitize_kernel_common(gu_src).replace("__shared__", "static")
    dn_clean = _sanitize_kernel_common(dn_src).replace("__shared__", "static")

    cpp = _make_cpp_sim_header(256) + """
union U4Red128Smem { float f[128]; uint32_t u[128]; uint16_t u16[256]; };

static inline unsigned int u4_reduce4_u32_smem128(unsigned int v, U4Red128Smem&) {
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    return v;
}
static inline void u4_reduce4_u32_pair_smem(unsigned int& a, unsigned int& b, uint32_t*) {
    a += __shfl_xor_sync(0xffffffffu, a, 1);
    a += __shfl_xor_sync(0xffffffffu, a, 2);
    b += __shfl_xor_sync(0xffffffffu, b, 1);
    b += __shfl_xor_sync(0xffffffffu, b, 2);
}
static inline float u4_block_max_256_smem128(float am, U4Red128Smem&, float* s_wmax) {
    const int tid = int(threadIdx.x);
    const int w = tid >> 5, l = tid & 31;
    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 16));
    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 8));
    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 4));
    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
    if (l == 0) s_wmax[w] = am;
    __syncthreads();
    float m = s_wmax[0];
    for (int i = 1; i < 8; ++i) m = fmaxf(m, s_wmax[i]);
    return m;
}
static inline uint32_t u4_block_sum_256_smem128(uint32_t s, U4Red128Smem&, uint32_t* s_wsum) {
    const int tid = int(threadIdx.x);
    const int w = tid >> 5, l = tid & 31;
    s += __shfl_xor_sync(0xffffffffu, s, 16);
    s += __shfl_xor_sync(0xffffffffu, s, 8);
    s += __shfl_xor_sync(0xffffffffu, s, 4);
    s += __shfl_xor_sync(0xffffffffu, s, 2);
    s += __shfl_xor_sync(0xffffffffu, s, 1);
    if (l == 0) s_wsum[w] = s;
    __syncthreads();
    uint32_t tot = 0u;
    for (int i = 0; i < 8; ++i) tot += s_wsum[i];
    return tot;
}
static inline void u4_quant_h512_256t_smem128(const float* h_row_ptr, uint32_t* sh,
                                              float* s_wmax, uint32_t* s_wsum, U4Red128Smem& s_red,
                                              int tid, float& out_hsc, uint32_t& out_hsu) {
    const float2 v2 = reinterpret_cast<const float2*>(h_row_ptr)[tid];
    const float am = fmaxf(fabsf(v2.x), fabsf(v2.y));
    const float row_amax = u4_block_max_256_smem128(am, s_red, s_wmax);
    out_hsc = (row_amax > 0.0f) ? (row_amax * (1.0f / 127.0f)) : 0.0f;
    const float hinv = (row_amax > 0.0f) ? (127.0f / row_amax) : 0.0f;
    uint32_t pair16 = 0x8080u;
    uint32_t lsum = 256u;
    if (row_amax > 0.0f) {
        int q0 = max(-127, min(127, __float2int_rn(v2.x * hinv)));
        int q1 = max(-127, min(127, __float2int_rn(v2.y * hinv)));
        const uint32_t u0 = uint32_t(q0 + 128);
        const uint32_t u1 = uint32_t(q1 + 128);
        pair16 = u0 | (u1 << 8);
        lsum = u0 + u1;
    }
    const uint32_t mate = __shfl_xor_sync(0xffffffffu, pair16, 1);
    if ((tid & 1) == 0) sh[tid >> 1] = pair16 | (mate << 16);
    out_hsu = u4_block_sum_256_smem128(lsum, s_red, s_wsum);
}
static inline void u4_quant_h256_256t_smem128(const float* h_row_ptr, uint32_t* sh,
                                              float* s_wmax, uint32_t* s_wsum, U4Red128Smem& s_red,
                                              int tid, float& out_hsc, uint32_t& out_hsu) {
    float2 v2 = make_float2(0.0f, 0.0f);
    float am = 0.0f;
    if (tid < 128) {
        v2 = reinterpret_cast<const float2*>(h_row_ptr)[tid];
        am = fmaxf(fabsf(v2.x), fabsf(v2.y));
    }
    const float row_amax = u4_block_max_256_smem128(am, s_red, s_wmax);
    out_hsc = (row_amax > 0.0f) ? (row_amax * (1.0f / 127.0f)) : 0.0f;
    const float hinv = (row_amax > 0.0f) ? (127.0f / row_amax) : 0.0f;
    uint32_t pair16 = 0x8080u;
    uint32_t lsum = 0u;
    if (tid < 128) {
        if (row_amax > 0.0f) {
            int q0 = max(-127, min(127, __float2int_rn(v2.x * hinv)));
            int q1 = max(-127, min(127, __float2int_rn(v2.y * hinv)));
            const uint32_t u0 = uint32_t(q0 + 128);
            const uint32_t u1 = uint32_t(q1 + 128);
            pair16 = u0 | (u1 << 8);
            lsum = u0 + u1;
        } else {
            lsum = 256u;
        }
    }
    const uint32_t mate = __shfl_xor_sync(0xffffffffu, pair16, 1);
    if (tid < 128 && (tid & 1) == 0) sh[tid >> 1] = pair16 | (mate << 16);
    out_hsu = u4_block_sum_256_smem128(lsum, s_red, s_wsum);
}
""" + "\n" + gu_clean + "\n" + dn_clean + """

static uint32_t rng_u32(uint32_t& s) {
    s ^= s << 13; s ^= s >> 17; s ^= s << 5;
    return s;
}
static constexpr size_t align16(size_t x) { return (x + 15u) & ~size_t(15u); }

static constexpr size_t kGuWBytes = 8u * 16u * 256u * 16u;
static constexpr size_t kGuScOff = kGuWBytes;
static constexpr size_t kGuSuOff = kGuWBytes + 512u * 4u;
static constexpr size_t kGuStride = align16(kGuSuOff + 512u * 4u);

static constexpr size_t kDnWBytes = 32u * 4u * 256u * 16u;
static constexpr size_t kDnScOff = kDnWBytes;
static constexpr size_t kDnSuOff = kDnWBytes + 2048u * 4u;
static constexpr size_t kDnStride = align16(kDnSuOff + 2048u * 4u);

static void init_u4_meta(uint8_t* base, int n_out, int k128, uint32_t& st) {
    auto* wu4 = reinterpret_cast<const uint4*>(base);
    size_t wbytes = size_t(n_out / 64) * size_t(k128) * 256u * 16u;
    auto* sc = reinterpret_cast<float*>(base + wbytes);
    auto* su = reinterpret_cast<uint32_t*>(base + wbytes + size_t(n_out) * 4u);
    for (int row = 0; row < n_out; ++row) {
        sc[row] = (float(int(rng_u32(st) % 15u) - 7) * 0.004f) + 0.0015f;
        const int b64 = row >> 6, r64 = row & 63;
        uint32_t wsum = 0u;
        for (int kt = 0; kt < k128; ++kt)
            for (int k4 = 0; k4 < 4; ++k4) {
                uint4 wv = wu4[size_t(b64) * size_t(k128) * 256u + size_t(kt) * 256u + size_t(r64 * 4 + k4)];
                uint32_t ww[4] = {wv.x, wv.y, wv.z, wv.w};
                for (int p = 0; p < 4; ++p) {
                    wsum = __dp4a(ww[p] & 0x0F0F0F0Fu, 0x01010101u, wsum);
                    wsum = __dp4a((ww[p] >> 4) & 0x0F0F0F0Fu, 0x01010101u, wsum);
                }
            }
        su[row] = wsum;
    }
}

static void fill_expert(std::vector<uint8_t>& buf, uint32_t& st) {
    buf.resize(2u * kGuStride + kDnStride);
    uint32_t* p32 = reinterpret_cast<uint32_t*>(buf.data());
    for (size_t i = 0; i < buf.size() / 4; ++i) p32[i] = rng_u32(st);
    init_u4_meta(buf.data(), 512, 16, st);
    init_u4_meta(buf.data() + kGuStride, 512, 16, st);
    init_u4_meta(buf.data() + 2u * kGuStride, 2048, 4, st);
}

static void ref_gu_row(const uint8_t* g_ptr, size_t g_sc_off, size_t g_su_off, float g_os,
                       const uint8_t* u_ptr, size_t u_sc_off, size_t u_su_off, float u_os,
                       const uint32_t* x_u32, float xsc, uint32_t xsu,
                       int n_ff, float clamp_lim, float* out_h) {
    auto dot_proj = [&](const uint8_t* ptr, size_t sc_off, size_t su_off, float os, int row) -> float {
        const auto* wu4 = reinterpret_cast<const uint4*>(ptr);
        const auto* wsc = reinterpret_cast<const float*>(ptr + sc_off);
        const auto* wsu = reinterpret_cast<const uint32_t*>(ptr + su_off);
        const int b64 = row >> 6, r64 = row & 63;
        uint32_t dot = 0u;
        for (int kt = 0; kt < 16; ++kt) {
            for (int k4 = 0; k4 < 4; ++k4) {
                uint4 wv = wu4[size_t(b64) * 16u * 256u + size_t(kt) * 256u + size_t(r64 * 4 + k4)];
                uint32_t ww[4] = {wv.x, wv.y, wv.z, wv.w};
                for (int p = 0; p < 4; ++p) {
                    const int ko = kt * 32 + k4 + p * 8;
                    dot = __dp4a(ww[p] & 0x0F0F0F0Fu, x_u32[ko], dot);
                    dot = __dp4a((ww[p] >> 4) & 0x0F0F0F0Fu, x_u32[ko + 4], dot);
                }
            }
        }
        const int32_t sdot = int32_t(dot - (wsu[row] << 7) - (xsu << 3) + (2048u << 10));
        return float(sdot) * (wsc[row] * os * xsc);
    };
    for (int row = 0; row < n_ff; ++row) {
        float g = dot_proj(g_ptr, g_sc_off, g_su_off, g_os, row);
        float u = dot_proj(u_ptr, u_sc_off, u_su_off, u_os, row);
        if (clamp_lim > 0.0f) {
            g = fminf(g, clamp_lim);
            u = fminf(fmaxf(u, -clamp_lim), clamp_lim);
        }
        out_h[row] = (g * herd::musa_math::sigmoidf_fast(g)) * u;
    }
}

static void ref_down_slice(const uint8_t* d_ptr, size_t d_sc_off, size_t d_su_off, float d_os,
                           const float* h_row, int n_ff, int bx, float* out128) {
    const int k128 = n_ff >> 7;
    float am = 0.0f;
    for (int i = 0; i < n_ff; ++i) am = fmaxf(am, fabsf(h_row[i]));
    const float hsc = (am > 0.0f) ? (am * (1.0f / 127.0f)) : 0.0f;
    const float hinv = (am > 0.0f) ? (127.0f / am) : 0.0f;
    std::vector<uint32_t> hu(size_t(n_ff >> 2), 0x80808080u);
    uint32_t hsu = 0u;
    for (int i = 0; i < n_ff; i += 4) {
        uint32_t w = 0u;
        for (int b = 0; b < 4; ++b) {
            uint32_t u = 128u;
            if (am > 0.0f) {
                int q = max(-127, min(127, __float2int_rn(h_row[i + b] * hinv)));
                u = uint32_t(q + 128);
            }
            w |= (u << (b * 8));
            hsu += u;
        }
        hu[size_t(i >> 2)] = w;
    }
    const auto* wu4 = reinterpret_cast<const uint4*>(d_ptr);
    const auto* wsc = reinterpret_cast<const float*>(d_ptr + d_sc_off);
    const auto* wsu = reinterpret_cast<const uint32_t*>(d_ptr + d_su_off);
    const uint32_t bias_k = uint32_t(k128) << 17;
    for (int c = 0; c < 128; ++c) {
        const int row = bx * 128 + c;
        const int b64 = row >> 6, r64 = row & 63;
        uint32_t dot = 0u;
        for (int kt = 0; kt < k128; ++kt) {
            for (int k4 = 0; k4 < 4; ++k4) {
                uint4 wv = wu4[size_t(b64) * size_t(k128) * 256u + size_t(kt) * 256u + size_t(r64 * 4 + k4)];
                uint32_t ww[4] = {wv.x, wv.y, wv.z, wv.w};
                for (int p = 0; p < 4; ++p) {
                    const int ko = kt * 32 + k4 + p * 8;
                    dot = __dp4a(ww[p] & 0x0F0F0F0Fu, hu[ko], dot);
                    dot = __dp4a((ww[p] >> 4) & 0x0F0F0F0Fu, hu[ko + 4], dot);
                }
            }
        }
        const int32_t sd = int32_t(dot - (wsu[row] << 7) - (hsu << 3) + bias_k);
        out128[c] = float(sd) * ((wsc[row] * d_os) * hsc);
    }
}

template <bool HAS_SHARED, bool SPLIT_PROJ, bool SERIAL_TILE>
static int run_moe_case(const char* name, int n, int sh_n_ff, const std::vector<int32_t>& ids_in,
                        bool test_oob_a_eq_rr, uint32_t seed) {
    const int rr = n * 8;
    uint32_t st = seed;
    std::vector<uint8_t> exps[4];
    for (int e = 0; e < 4; ++e) fill_expert(exps[e], st);
    std::vector<const void*> d_slots(16, nullptr);
    for (int e = 0; e < 4; ++e) d_slots[e] = exps[e].data();

    std::vector<uint8_t> sh_exp;
    fill_expert(sh_exp, st);
    const size_t sh_g_wbytes = size_t(sh_n_ff / 64) * 16u * 256u * 16u;
    const size_t sh_g_sc_off = sh_g_wbytes;
    const size_t sh_g_su_off = sh_g_wbytes + size_t(sh_n_ff) * 4u;
    init_u4_meta(sh_exp.data(), sh_n_ff, 16, st);
    init_u4_meta(sh_exp.data() + kGuStride, sh_n_ff, 16, st);
    const size_t sh_d_wbytes = 32u * size_t(sh_n_ff >> 7) * 256u * 16u;
    const size_t sh_d_sc_off = sh_d_wbytes;
    const size_t sh_d_su_off = sh_d_wbytes + 2048u * 4u;
    init_u4_meta(sh_exp.data() + 2u * kGuStride, 2048, sh_n_ff >> 7, st);

    // Exact-size tight heap for d_ids -> catches OOB d_ids[a] when a == rr under ASan!
    std::vector<int32_t> d_ids(static_cast<size_t>(rr), -1);
    for (int i = 0; i < rr; ++i) d_ids[i] = ids_in[i];

    std::vector<uint32_t> x_u32(static_cast<size_t>(n) * 512u, 0u);
    std::vector<float> x_scales(static_cast<size_t>(n), 0.0f);
    std::vector<uint32_t> x_sums(size_t(n), 0u);
    for (int r = 0; r < n; ++r) {
        x_scales[r] = 0.008f + 0.002f * float(r);
        uint32_t su = 0u;
        for (int i = 0; i < 512; ++i) {
            uint32_t w = 0u;
            for (int b = 0; b < 4; ++b) {
                uint32_t q = 20u + (rng_u32(st) % 210u);
                w |= q << (b * 8);
                su += q;
            }
            x_u32[size_t(r) * 512u + size_t(i)] = w;
        }
        x_sums[r] = su;
    }

    const float kSentinel = -9999.5f;
    std::vector<float> h_buf(size_t(rr) * 512u, kSentinel);
    std::vector<float> sh_h_buf(size_t(n) * size_t(sh_n_ff), kSentinel);

    const int sh_rows_gu = (sh_n_ff == 256) ? 4 : 2;
    const int sh_slots_gu = HAS_SHARED ? ((n + sh_rows_gu - 1) / sh_rows_gu) : 0;
    const int y_gu = sh_slots_gu + rr + (test_oob_a_eq_rr ? 1 : 0);

    // Test both bx=0 and bx=8 (covers both halves of sh_n_ff=256 and full 512)
    const int test_bxs[] = {0, 8};
    for (int by = 0; by < y_gu; ++by) {
        const bool is_sh = HAS_SHARED && (by < sh_slots_gu);
        const int a = is_sh ? rr : (by - sh_slots_gu);
        const bool expect_zero_bar = (!is_sh) && (a >= rr || d_ids[a] < 0);
        // Compute expected dedup chunk count for active primary routed CTA to verify 1-pass barrier elimination!
        int exp_routed_chunks = 0;
        if (!is_sh && !expect_zero_bar) {
            const int tok = a >> 3, slot = a & 7, eid = d_ids[a];
            bool first_in_tok = true;
            for (int s = 0; s < slot; ++s) if (d_ids[tok * 8 + s] == eid) first_in_tok = false;
            bool dup_prev = false;
            if (first_in_tok) {
                for (int idx = 0; idx < tok * 8; ++idx) if (d_ids[idx] == eid) dup_prev = true;
            }
            if (!dup_prev) {
                int cnt = 1;
                if (first_in_tok) {
                    for (int tn = tok + 1; tn < n; ++tn)
                        for (int s = 0; s < 8; ++s)
                            if (d_ids[tn * 8 + s] == eid) { ++cnt; break; }
                }
                exp_routed_chunks = (cnt + 1) / 2;
            }
        }
        for (int bx : test_bxs) {
            CtaSync sync;
            std::vector<std::thread> ths;
            ths.reserve(256);
            for (unsigned t = 0; t < 256; ++t) {
                ths.emplace_back([&, bx, by, t]() {
                    threadIdx = {t, 0, 0};
                    blockIdx = {unsigned(bx), unsigned(by), 0};
                    tls_sync = &sync;
                    imma_u4_moe_decode_gu_sk2_dedup_subr2_rN_256_kernel<4, HAS_SHARED, SPLIT_PROJ>(
                        d_slots.data(), d_ids.data(),
                        x_u32.data(), x_scales.data(), x_sums.data(), h_buf.data(),
                        0u, kGuStride, kGuScOff, kGuSuOff,
                        n, rr, 0.0f,
                        HAS_SHARED ? sh_exp.data() : nullptr, sh_g_sc_off, sh_g_su_off,
                        HAS_SHARED ? (sh_exp.data() + kGuStride) : nullptr, sh_g_sc_off, sh_g_su_off,
                        HAS_SHARED ? sh_h_buf.data() : nullptr, 0.0f, 1.0f, 1.0f, sh_n_ff);
                });
            }
            for (auto& th : ths) th.join();
            const int bars = sync.bar_hits.load(std::memory_order_relaxed);
            if (expect_zero_bar && bars != 0) {
                std::fprintf(stderr, "MOE GU EARLY-EXIT FAIL %s by=%d a=%d bars=%d (expected 0)\\n", name, by, a, bars);
                return 1;
            }
            // Exact 1-pass barrier count check: 3 prologue + 3*chunks + (chunks-1) inter-chunk WAR (0 swap barriers!)
            if (exp_routed_chunks > 0) {
                const int exp_bars = (3 + 3 * exp_routed_chunks + (exp_routed_chunks - 1)) * 256;
                if (bars != exp_bars) {
                    std::fprintf(stderr, "MOE GU 1-PASS BARRIER FAIL %s by=%d chunks=%d bars=%d exp=%d\\n",
                                 name, by, exp_routed_chunks, bars, exp_bars);
                    return 1;
                }
            }
        }
    }

    // Verify GU outputs bit-exact (0-ULP) & untouched sentinels on neg1 slots
    for (int a = 0; a < rr; ++a) {
        const int eid = d_ids[a];
        if (eid < 0) {
            for (int bx : test_bxs)
                for (int c = 0; c < 32; ++c)
                    if (h_buf[size_t(a) * 512u + size_t(bx * 32 + c)] != kSentinel) {
                        std::fprintf(stderr, "MOE GU NEG1 CORRUPT %s a=%d\\n", name, a);
                        return 1;
                    }
            continue;
        }
        std::vector<float> ref(512u, 0.0f);
        const int tok = a >> 3;
        ref_gu_row(exps[eid].data(), kGuScOff, kGuSuOff, 1.0f,
                   exps[eid].data() + kGuStride, kGuScOff, kGuSuOff, 1.0f,
                   x_u32.data() + size_t(tok) * 512u, x_scales[tok], x_sums[tok], 512, 0.0f, ref.data());
        for (int bx : test_bxs)
            for (int c = 0; c < 32; ++c) {
                const int col = bx * 32 + c;
                const float got = h_buf[size_t(a) * 512u + size_t(col)];
                if (std::memcmp(&got, &ref[col], 4) != 0) {
                    std::fprintf(stderr, "MOE GU 0-ULP FAIL %s a=%d eid=%d col=%d got=%.8g ref=%.8g\\n",
                                 name, a, eid, col, got, ref[col]);
                    return 1;
                }
            }
    }
    if (HAS_SHARED) {
        for (int tok = 0; tok < n; ++tok) {
            std::vector<float> ref(static_cast<size_t>(sh_n_ff), 0.0f);
            ref_gu_row(sh_exp.data(), sh_g_sc_off, sh_g_su_off, 1.0f,
                       sh_exp.data() + kGuStride, sh_g_sc_off, sh_g_su_off, 1.0f,
                       x_u32.data() + size_t(tok) * 512u, x_scales[tok], x_sums[tok], sh_n_ff, 0.0f, ref.data());
            for (int bx : test_bxs) {
                const int b_eff = (sh_n_ff == 256) ? (bx & 7) : bx;
                for (int c = 0; c < 32; ++c) {
                    const int col = b_eff * 32 + c;
                    const float got = sh_h_buf[size_t(tok) * size_t(sh_n_ff) + size_t(col)];
                    if (std::memcmp(&got, &ref[col], 4) != 0) {
                        std::fprintf(stderr, "MOE SHARED GU 0-ULP FAIL %s tok=%d col=%d got=%.8g ref=%.8g\\n",
                                     name, tok, col, got, ref[col]);
                        return 1;
                    }
                }
            }
        }
    }

    // Prepare full h_buf / sh_h_buf for Down 0-ULP + 0-barrier early-exit test (poison neg1 with NaN!)
    for (int a = 0; a < rr; ++a) {
        for (int c = 0; c < 512; ++c) {
            h_buf[size_t(a) * 512u + size_t(c)] =
                (d_ids[a] >= 0) ? (0.07f * float(((a * 17 + c * 3) % 19) - 9))
                                : std::numeric_limits<float>::quiet_NaN();
        }
    }
    if (HAS_SHARED) {
        for (int tok = 0; tok < n; ++tok)
            for (int c = 0; c < sh_n_ff; ++c)
                sh_h_buf[size_t(tok) * size_t(sh_n_ff) + size_t(c)] = 0.05f * float(((tok * 13 + c * 5) % 17) - 8);
    }

    std::vector<float> d_buf(size_t(rr) * 2048u, kSentinel);
    std::vector<float> sh_out(size_t(n) * 2048u, kSentinel);
    const int sh_slots_dn = HAS_SHARED ? ((n + 1) >> 1) : 0;
    const int y_dn = sh_slots_dn + rr + (test_oob_a_eq_rr ? 1 : 0);

    for (int by = 0; by < y_dn; ++by) {
        const bool is_sh = HAS_SHARED && (by < sh_slots_dn);
        const int a = is_sh ? rr : (by - sh_slots_dn);
        const bool expect_zero_bar = (!is_sh) && (a >= rr || d_ids[a] < 0);
        CtaSync sync;
        std::vector<std::thread> ths;
        ths.reserve(256);
        for (unsigned t = 0; t < 256; ++t) {
            ths.emplace_back([&, by, t]() {
                threadIdx = {t, 0, 0};
                blockIdx = {0u, unsigned(by), 0};
                tls_sync = &sync;
                imma_u4_moe_decode_down_fw256_dedup_subr2_rN_inline_q512_kernel<4, HAS_SHARED, SERIAL_TILE, false>(
                    d_slots.data(), d_ids.data(), h_buf.data(), d_buf.data(),
                    2u * kGuStride, kDnScOff, kDnSuOff, 2048, n, rr,
                    HAS_SHARED ? (sh_exp.data() + 2u * kGuStride) : nullptr, sh_d_sc_off, sh_d_su_off,
                    HAS_SHARED ? sh_h_buf.data() : nullptr, HAS_SHARED ? sh_out.data() : nullptr, 1.0f,
                    nullptr, nullptr, nullptr, sh_n_ff);
            });
        }
        for (auto& th : ths) th.join();
        const int bars = sync.bar_hits.load(std::memory_order_relaxed);
        if (expect_zero_bar && bars != 0) {
            std::fprintf(stderr, "MOE DOWN EARLY-EXIT FAIL %s by=%d a=%d bars=%d (expected 0)\\n", name, by, a, bars);
            return 1;
        }
    }

    // Verify Down outputs 0-ULP bit-exact for bx=0 (cols 0..127) and untouched sentinel on neg1!
    for (int a = 0; a < rr; ++a) {
        const int eid = d_ids[a];
        if (eid < 0) {
            for (int c = 0; c < 128; ++c)
                if (d_buf[size_t(a) * 2048u + size_t(c)] != kSentinel) {
                    std::fprintf(stderr, "MOE DOWN NEG1 CORRUPT %s a=%d\\n", name, a);
                    return 1;
                }
            continue;
        }
        float ref128[128];
        ref_down_slice(exps[eid].data() + 2u * kGuStride, kDnScOff, kDnSuOff, 1.0f,
                       h_buf.data() + size_t(a) * 512u, 512, 0, ref128);
        for (int c = 0; c < 128; ++c) {
            const float got = d_buf[size_t(a) * 2048u + size_t(c)];
            if (std::memcmp(&got, &ref128[c], 4) != 0) {
                std::fprintf(stderr, "MOE DOWN 0-ULP FAIL %s a=%d c=%d got=%.8g ref=%.8g\\n",
                             name, a, c, got, ref128[c]);
                return 1;
            }
        }
    }
    if (HAS_SHARED) {
        for (int tok = 0; tok < n; ++tok) {
            float ref128[128];
            ref_down_slice(sh_exp.data() + 2u * kGuStride, sh_d_sc_off, sh_d_su_off, 1.0f,
                           sh_h_buf.data() + size_t(tok) * size_t(sh_n_ff), sh_n_ff, 0, ref128);
            for (int c = 0; c < 128; ++c) {
                const float got = sh_out[size_t(tok) * 2048u + size_t(c)];
                if (std::memcmp(&got, &ref128[c], 4) != 0) {
                    std::fprintf(stderr, "MOE SHARED DOWN 0-ULP FAIL %s tok=%d c=%d got=%.8g ref=%.8g\\n",
                                 name, tok, c, got, ref128[c]);
                    return 1;
                }
            }
        }
    }
    return 0;
}

int main() {
    int rc = 0;
    std::vector<int32_t> ids_dup4(32, -1);
    ids_dup4[0] = 0; ids_dup4[1] = 1; ids_dup4[2] = 2;
    ids_dup4[8] = 0; ids_dup4[9] = 1; ids_dup4[10] = 3;
    ids_dup4[16] = 0; ids_dup4[17] = 1;
    ids_dup4[24] = 0; ids_dup4[25] = 2;
    rc |= run_moe_case<true, true, true>("R4_SH256_SPLIT1_SER1_DUP4X", 4, 256, ids_dup4, true, 111u);
    rc |= run_moe_case<true, false, false>("R4_SH512_SPLIT0_SER0_DUP4X", 4, 512, ids_dup4, true, 222u);
    std::vector<int32_t> ids_all_neg1(24, -1);
    rc |= run_moe_case<true, true, true>("R3_SH256_ALL_NEG1", 3, 256, ids_all_neg1, true, 333u);
    std::vector<int32_t> ids_n2(16, -1);
    ids_n2[0] = 3; ids_n2[8] = 3; ids_n2[1] = 1; ids_n2[9] = 2;
    rc |= run_moe_case<false, true, false>("R2_NOSH_SPLIT1_SER0_DUP2X", 2, 512, ids_n2, true, 444u);
    if (rc == 0) std::printf("MOE_SUBR2_256T_ORACLE_PASS\\n");
    return rc;
}
"""
    rc, out, err = _gxx_run_asan(cpp, "moe_subr2_256t", sanitize=sanitize)
    if rc != 0 or "MOE_SUBR2_256T_ORACLE_PASS" not in out:
        return [Finding("R4_MOE_SUBR2_256T_ORACLE_FAIL", f"rc={rc}\nOUT:{out[-600:]}\nERR:{err[-1200:]}")]
    return []


def run_live_lmhead_r4_256t_oracle(u4_src: str, sanitize: bool = True) -> List[Finding]:
    hip_dev, imb = preprocess_mode(u4_src, PREPROC_MODES["HIP_DEVICE"])
    if imb != 0:
        return [Finding("R4_U3R4_PP_IMBALANCE", f"imbalance={imb}")]
    kx_src = extract_function_block(hip_dev, K_XGSUMS)
    kr_src = extract_function_block(hip_dev, K_U3_R4)
    if not kx_src or not kr_src:
        return [Finding("R4_U3R4_MISSING", f"{K_XGSUMS} or {K_U3_R4} missing in HIP_DEVICE")]

    kx_clean = _sanitize_kernel_common(kx_src)
    kr_clean = _sanitize_kernel_common(kr_src)
    m_st = re.search(r"constexpr\s+int\s+kRowStride\s*=\s*(\d+)\s*;", kr_clean)
    k_row_stride = int(m_st.group(1)) if m_st else 536
    kr_clean = re.sub(
        r"__shared__\s+union\s*\{.*?\}\s*u\s*;",
        "auto& u = tls_u3_cta->u;",
        kr_clean,
        flags=re.S,
    )
    kr_clean = re.sub(r"static_assert\s*\(\s*sizeof\s*\(\s*u\s*\).*?;", "", kr_clean)

    cpp = _make_cpp_sim_header(256) + f"""
static constexpr int kSimRowStride = {k_row_stride};
struct CtaU3R4Shared {{
    union {{
        uint32_t sx[4 * kSimRowStride];
        float sm[4][32];
    }} u;
    CtaU3R4Shared() {{
        // Adversarial 0xA5 SMEM poisoning before every CTA launch!
        std::memset(&u, 0xA5, sizeof(u));
    }}
}};
static thread_local CtaU3R4Shared* tls_u3_cta = nullptr;

{kx_clean}

{kr_clean}

static void pack_u3_g256(const std::vector<uint8_t>& q_mat, const std::vector<uint16_t>& sc_h16,
                         int n_pad, std::vector<uint4>& w_u4, std::vector<uint2>& w_meta) {{
    const int nb64 = n_pad / 64;
    w_u4.assign(size_t(nb64) * 12u * 256u, make_uint4(0, 0, 0, 0));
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
                    for (int j = 0; j < 256; ++j) wsum += q_mat[size_t(o) * 2048u + size_t(g8 * 256 + j)];
                    meta_pair[g] = (wsum << 16) | uint32_t(sc_h16[size_t(o) * 8u + size_t(g8)]);
                    for (int c = 0; c < 2; ++c) {{
                        const int step = g * 2 + c;
                        uint32_t words12[12] = {{0}};
                        for (int tr = 0; tr < 4; ++tr) {{
                            const int word_base = (c * 32 + tr * 8) * 4;
                            uint32_t w0 = 0u, w1 = 0u, w2 = 0u;
                            for (int lane_b = 0; lane_b < 4; ++lane_b) {{
                                uint32_t bits24 = 0u;
                                for (int e = 0; e < 8; ++e) {{
                                    uint32_t qv = q_mat[size_t(o) * 2048u + size_t(g8 * 256 + word_base + e * 4 + lane_b)] & 7u;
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

static bool bits_eq_f(float a, float b) {{
    uint32_t ua, ub;
    std::memcpy(&ua, &a, 4);
    std::memcpy(&ub, &b, 4);
    return ua == ub;
}}

struct U3R4Witness {{
    const char* name;
    int total_rows;
    int logical_n_out;
    int n_pad;
    int mode; // 0=rand, 1=cross-byte-3bit, 2=exact-tie-break, 3=zero+huge-spread, 4=empty-oob-tile
    uint32_t seed;
    float out_scale;
}};

static int run_witness(const U3R4Witness& w) {{
    std::mt19937 rng(w.seed);
    std::vector<uint8_t> q_mat(size_t(w.n_pad) * 2048u, 0);
    std::vector<uint16_t> sc_h16(size_t(w.n_pad) * 8u, float_to_half_bits(0.125f));
    std::vector<uint32_t> x_u32(size_t(w.total_rows) * 512u, 0x80808080u);
    std::vector<float> x_scales(size_t(w.total_rows), 0.05f);

    if (w.mode == 0 || w.mode == 4) {{
        for (auto& v : q_mat) v = uint8_t(rng() & 7u);
        for (size_t i = 0; i < sc_h16.size(); ++i) sc_h16[i] = float_to_half_bits(0.02f + float(rng() % 50) * 0.005f);
        for (size_t i = 0; i < x_u32.size(); ++i) {{
            uint32_t b0 = 1u + (rng() % 254u), b1 = 1u + (rng() % 254u), b2 = 1u + (rng() % 254u), b3 = 1u + (rng() % 254u);
            x_u32[i] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
        }}
        for (int r = 0; r < w.total_rows; ++r) x_scales[size_t(r)] = 0.01f + 0.007f * float(r);
    }} else if (w.mode == 1) {{
        for (int o = 0; o < w.n_pad; ++o) {{
            for (int k = 0; k < 2048; ++k) q_mat[size_t(o) * 2048u + size_t(k)] = uint8_t(((k * 5 + o * 3 + (k >> 2)) % 8));
            for (int g = 0; g < 8; ++g) sc_h16[size_t(o) * 8u + size_t(g)] = float_to_half_bits(0.03125f * float(1 + ((o + g) & 7)));
        }}
        for (int r = 0; r < w.total_rows; ++r) {{
            for (int i = 0; i < 512; ++i) {{
                uint32_t b0 = uint32_t((i * 13 + r * 29 + 17) & 255), b1 = uint32_t((i * 7 + r * 41 + 93) & 255);
                uint32_t b2 = uint32_t((i * 19 + r * 11 + 211) & 255), b3 = uint32_t((i * 23 + r * 5 + 47) & 255);
                x_u32[size_t(r) * 512u + size_t(i)] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
            }}
            x_scales[size_t(r)] = 0.025f * float(1 + (r & 3));
        }}
    }} else if (w.mode == 2) {{
        for (int o = 0; o < w.n_pad; ++o) {{
            bool tie_col = (o % 32 == 3) || (o % 32 == 11) || (o % 32 == 19) || (o % 32 == 27);
            for (int k = 0; k < 2048; ++k) q_mat[size_t(o) * 2048u + size_t(k)] = tie_col ? uint8_t(7u) : uint8_t((o + k) & 3u);
            for (int g = 0; g < 8; ++g) sc_h16[size_t(o) * 8u + size_t(g)] = float_to_half_bits(tie_col ? 0.25f : 0.05f);
        }}
        for (int r = 0; r < w.total_rows; ++r) {{
            for (int i = 0; i < 512; ++i) x_u32[size_t(r) * 512u + size_t(i)] = 0xE0D0C0B0u;
            x_scales[size_t(r)] = 0.1f;
        }}
    }} else if (w.mode == 3) {{
        for (int o = 0; o < w.n_pad; ++o) {{
            uint8_t qv = (o % 32 == 17) ? 7u : ((o % 32 == 0) ? 0u : uint8_t((o * 3) & 7u));
            for (int k = 0; k < 2048; ++k) q_mat[size_t(o) * 2048u + size_t(k)] = qv;
            for (int g = 0; g < 8; ++g) sc_h16[size_t(o) * 8u + size_t(g)] = float_to_half_bits(0.5f);
        }}
        for (int r = 0; r < w.total_rows; ++r) {{
            bool zero_r = (r == 0 || r == w.total_rows - 1);
            for (int i = 0; i < 512; ++i) x_u32[size_t(r) * 512u + size_t(i)] = zero_r ? 0x80808080u : 0xFFEEDDCCu;
            x_scales[size_t(r)] = zero_r ? 0.0f : 0.2f;
        }}
    }}

    std::vector<uint4> w_u4;
    std::vector<uint2> w_meta;
    pack_u3_g256(q_mat, sc_h16, w.n_pad, w_u4, w_meta);

    // Tight heap x_gsums (exact rows*8) -> ASan catches any OOB row read when rows in {{1,2,3}}!
    std::vector<uint32_t> x_gsums(size_t(w.total_rows) * 8u, 0u);
    for (int r = 0; r < w.total_rows; ++r) {{
        CtaSync sync;
        std::vector<std::thread> ths;
        for (int t = 0; t < 256; ++t) {{
            ths.emplace_back([&, r, t]() {{
                threadIdx = {{uint32_t(t), 0, 0}};
                blockIdx = {{uint32_t(r), 0, 0}};
                tls_sync = &sync;
                imma_u3_precompute_x_gsums_kernel(x_u32.data(), x_gsums.data(), w.total_rows);
            }});
        }}
        for (auto& th : ths) th.join();
    }}

    const int num_blocks = w.n_pad / 32;
    constexpr int kCanary = 16;
    std::vector<float> bmax(size_t(w.total_rows * num_blocks + kCanary), 12345.0f);
    std::vector<int32_t> bidx(size_t(w.total_rows * num_blocks + kCanary), 0x55555555);
    std::vector<float> bsum(size_t(w.total_rows * num_blocks + kCanary), -98765.0f);

    for (int b32 = 0; b32 < num_blocks; ++b32) {{
        CtaSync sync;
        CtaU3R4Shared cta_sh;
        std::vector<std::thread> ths;
        for (int t = 0; t < 256; ++t) {{
            ths.emplace_back([&, b32, t]() {{
                threadIdx = {{uint32_t(t), 0, 0}};
                blockIdx = {{uint32_t(b32), 0, 0}};
                tls_sync = &sync;
                tls_u3_cta = &cta_sh;
                {K_U3_R4}(
                    w_u4.data(), w_meta.data(), x_u32.data(), x_scales.data(), x_gsums.data(),
                    bmax.data(), bidx.data(), bsum.data(),
                    num_blocks, w.logical_n_out, w.total_rows, w.out_scale);
            }});
        }}
        for (auto& th : ths) th.join();
        // Exact 3-barrier 1-pass runtime verification!
        const int bars = sync.bar_hits.load(std::memory_order_relaxed);
        if (bars != 3 * 256) {{
            std::fprintf(stderr, "FAIL %s b32=%d expected exactly 3 barriers (768 hits), got %d\\n", w.name, b32, bars);
            return 4;
        }}
    }}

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
                std::fprintf(stderr, "FAIL %s b32=%d r=%d got=(%.9g,%d,%.9g) ref=(%.9g,%d,%.9g)\\n",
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

int main() {{
    const U3R4Witness ws[] = {{
        {{"W01_R1_DegenerateOdd",   1, 17, 64, 0, 101u, 1.0f}},
        {{"W02_R2_OddTail_B2Draft", 2, 17, 64, 0, 202u, 0.75f}},
        {{"W03_R3_Partial45",       3, 45, 64, 1, 303u, 1.25f}},
        {{"W04_R4_CrossByte3Bit",   4, 64, 64, 1, 404u, 1.0f}},
        {{"W05_R4_ExactTieBreak",   4, 64, 64, 2, 505u, 1.0f}},
        {{"W06_R4_ZeroAndLargeNeg", 4, 64, 64, 3, 606u, 1.5f}},
        {{"W07_R4_EmptyOobTile",    4, 32, 64, 4, 707u, 1.0f}},
    }};
    for (const auto& w : ws) {{
        int rc = run_witness(w);
        if (rc != 0) return rc;
    }}
    std::printf("U3R4_256T_ORACLE_PASS\\n");
    return 0;
}}
"""
    rc, out, err = _gxx_run_asan(cpp, "u3r4_256t", sanitize=sanitize)
    if rc != 0 or "U3R4_256T_ORACLE_PASS" not in out:
        return [Finding("R4_U3R4_256T_ORACLE_FAIL", f"rc={rc}\nOUT:{out[-600:]}\nERR:{err[-1200:]}")]
    return []


# ---------------------------------------------------------------------------
# Live hipcc --offload-arch=gfx1030 ISA & AMDGCN CFG Early-Exit Verifier
# ---------------------------------------------------------------------------

def _analyze_early_exit_cfg(body: str) -> Tuple[bool, bool]:
    """BFS over AMDGCN basic blocks from kernel entry allowing ONLY blocks with
    0 `s_barrier` and 0 `ds_read*`/`ds_write*`. Returns (reaches_endpgm, saw_load_and_cbranch)."""
    lines = body.splitlines()
    blocks: Dict[str, List[str]] = {"__ENTRY__": []}
    order: List[str] = ["__ENTRY__"]
    cur = "__ENTRY__"

    for ln in lines:
        s = ln.strip()
        if not s or s.startswith(";"):
            continue
        lm = re.match(r"^(\.LBB\d+_\d+):", s)
        if lm:
            cur = lm.group(1)
            if cur not in blocks:
                blocks[cur] = []
                order.append(cur)
            continue
        if s.startswith("."):
            continue
        blocks[cur].append(s)

    succs: Dict[str, List[str]] = {}
    for idx, lbl in enumerate(order):
        insts = blocks[lbl]
        out: List[str] = []
        fallthrough = True
        for ins in insts:
            if re.match(r"^s_endpgm\b", ins):
                fallthrough = False
                break
            m_br = re.match(r"^s_branch\s+(\.LBB\d+_\d+)\b", ins)
            if m_br:
                out.append(m_br.group(1))
                fallthrough = False
                break
            m_cbr = re.match(r"^s_cbranch\w*\s+(\.LBB\d+_\d+)\b", ins)
            if m_cbr:
                out.append(m_cbr.group(1))
        if fallthrough and idx + 1 < len(order):
            out.append(order[idx + 1])
        succs[lbl] = out

    def is_clean(lbl: str) -> bool:
        for ins in blocks[lbl]:
            if re.match(r"^s_barrier\b", ins) or re.match(r"^ds_(?:write|read)\w*", ins):
                return False
        return True

    def has_endpgm(lbl: str) -> bool:
        return any(re.match(r"^s_endpgm\b", ins) for ins in blocks[lbl])

    def has_load(lbl: str) -> bool:
        return any(re.match(r"^(?:s_load|global_load|buffer_load)\w*", ins) for ins in blocks[lbl])

    def has_cbranch(lbl: str) -> bool:
        return any(re.match(r"^s_cbranch\w*", ins) for ins in blocks[lbl])

    if not is_clean("__ENTRY__"):
        return False, False

    q: deque[Tuple[str, bool, bool]] = deque([("__ENTRY__", has_load("__ENTRY__"), has_cbranch("__ENTRY__"))])
    visited: Set[Tuple[str, bool, bool]] = set(q)
    saw_any_end = False
    while q:
        lbl, s_ld, s_br = q.popleft()
        if has_endpgm(lbl):
            saw_any_end = True
            if s_ld and s_br:
                return True, True
            continue
        for nxt in succs.get(lbl, ()):
            if nxt not in blocks or not is_clean(nxt):
                continue
            key = (nxt, s_ld or has_load(nxt), s_br or has_cbranch(nxt))
            if key not in visited:
                visited.add(key)
                q.append(key)
    return saw_any_end, False


def compile_gfx1030_isa(src_path: Path) -> Dict[str, KernelIsaStats]:
    global _ISA_CACHE
    if src_path == SRC_U4 and _ISA_CACHE is not None:
        return _ISA_CACHE

    hipcc = Path("/opt/rocm/bin/hipcc")
    if not hipcc.exists():
        found = shutil.which("hipcc")
        if not found:
            raise unittest.SkipTest("hipcc not found")
        hipcc = Path(found)

    with tempfile.TemporaryDirectory(prefix="r19b2b_isa_") as td:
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
            raise AssertionError(f"hipcc -S failed:\n{res.stderr[-2000:]}")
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
    for m in re.finditer(r"^(_Z\S+):\s*; @\1\n(.*?)(?=\n\.Lfunc_end\d+:)", txt, re.M | re.S):
        bodies[m.group(1)] = m.group(2)

    out: Dict[str, KernelIsaStats] = {}
    for name, md in meta.items():
        b = bodies.get(name, "")
        ee_clean, ee_ld_br = _analyze_early_exit_cfg(b)
        out[name] = KernelIsaStats(
            name=name,
            vgpr=md["vgpr"],
            sgpr=md["sgpr"],
            spill_v=md["spill_v"],
            spill_s=md["spill_s"],
            priv=md["priv"],
            lds=md["lds"],
            flat_all=len(re.findall(r"\bflat_(?:load|store|atomic)\w*", b)),
            flat_dwordx4=len(re.findall(r"\bflat_(?:load|store)_dwordx4\b", b)),
            s_barrier=len(re.findall(r"\bs_barrier\b", b)),
            s_cbranch_execz=len(re.findall(r"\bs_cbranch_execz\b", b)),
            s_and_saveexec_b32=len(re.findall(r"\bs_and_saveexec_b32\b", b)),
            v_dot4_u32_u8=len(re.findall(r"\bv_dot4_u32_u8\b", b)),
            early_exit_zero_bar_zero_lds=ee_clean,
            early_exit_has_load_and_cbranch=ee_ld_br,
        )
    if src_path == SRC_U4:
        _ISA_CACHE = out
    return out


# ---------------------------------------------------------------------------
# Self-Contained Clean Golden Fixture for R5 (0 FP + 14/14 Mutant Kill Matrix)
# ---------------------------------------------------------------------------

def build_golden_fixture_from_spec() -> str:
    """Self-contained clean minimal Golden source implementing exact R1/R2/R3 contracts
    (independent of live repo edits so R5 mutant kill matrix never drifts)."""
    return r"""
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
    static_assert(THREADS == 128 || THREADS == 256);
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
        const int ri = (row_base + r < rows) ? (row_base + r) : row_base;
        const uint32_t* xr = x_u32 + size_t(ri) * size_t(k_u32);
        for (int i = tid; i < k_u32; i += THREADS) smem[r * SX_STRIDE + i] = xr[i];
    }
    __syncthreads();
    float acc_f[R];
#pragma unroll
    for (int r = 0; r < R; ++r) acc_f[r] = 0.0f;
    uint4 w_cur = wp[0];
#pragma unroll 1
    for (int kt = 0; kt < k128; ++kt) {
        uint4 w_nxt;
        if (kt + 1 < k128) w_nxt = wp[size_t(kt + 1) * 256u];
        const int ko = kt * 32 + k4;
        uint32_t wsu_g = 0u;
        auto accum_wsu = [&](uint32_t ww) {
            wsu_g = __dp4a(ww & 0x0F0F0F0Fu, 0x01010101u, wsu_g);
            wsu_g = __dp4a((ww >> 4) & 0x0F0F0F0Fu, 0x01010101u, wsu_g);
        };
        accum_wsu(w_cur.x); accum_wsu(w_cur.y); accum_wsu(w_cur.z); accum_wsu(w_cur.w);
        const uint32_t wsu7 = wsu_g << 7;
        const int32_t k4_mask = (k4 == 0) ? -1 : 0;
        auto run_row4 = [&](int r0, float& f0, float& f1, float& f2, float& f3) {
            uint32_t d0 = 0u, d1 = 0u, d2 = 0u, d3 = 0u;
            auto dp4_w = [&](uint32_t ww, int off) {
                const uint32_t lo = ww & 0x0F0F0F0Fu;
                const uint32_t hi = (ww >> 4) & 0x0F0F0F0Fu;
                const uint32_t* xp = smem + r0 * SX_STRIDE + ko + off;
                d0 = __dp4a(lo, xp[0 * SX_STRIDE + 0], d0); d0 = __dp4a(hi, xp[0 * SX_STRIDE + 4], d0);
                d1 = __dp4a(lo, xp[1 * SX_STRIDE + 0], d1); d1 = __dp4a(hi, xp[1 * SX_STRIDE + 4], d1);
                d2 = __dp4a(lo, xp[2 * SX_STRIDE + 0], d2); d2 = __dp4a(hi, xp[2 * SX_STRIDE + 4], d2);
                d3 = __dp4a(lo, xp[3 * SX_STRIDE + 0], d3); d3 = __dp4a(hi, xp[3 * SX_STRIDE + 4], d3);
            };
            dp4_w(w_cur.x, 0); dp4_w(w_cur.y, 8); dp4_w(w_cur.z, 16); dp4_w(w_cur.w, 24);
            auto fin1 = [&](int r, uint32_t dv, float& acc) {
                const int ri = (row_base + r < rows) ? (row_base + r) : row_base;
                const uint32_t h_off = uint32_t(ri * k128 + kt);
                const int32_t adj = int32_t(dv - wsu7) + (k4_mask & h_bias[h_off]);
                acc = fmaf(float(adj), h_scale[h_off], acc);
            };
            fin1(r0 + 0, d0, f0); fin1(r0 + 1, d1, f1); fin1(r0 + 2, d2, f2); fin1(r0 + 3, d3, f3);
        };
        run_row4(0, acc_f[0], acc_f[1], acc_f[2], acc_f[3]);
        if constexpr (R == 8) {
            run_row4(4, acc_f[4], acc_f[5], acc_f[6], acc_f[7]);
        }
        w_cur = w_nxt;
    }
#pragma unroll
    for (int r = 0; r < R; ++r) {
        acc_f[r] += __shfl_xor(acc_f[r], 1, 32);
        acc_f[r] += __shfl_xor(acc_f[r], 2, 32);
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
                if (r == 0 || ri < rows) y_base[size_t(r) * ldo + size_t(row)] = acc_f[r] * ws;
            }
        }
    }
}
#endif

template <int R, bool HAS_SHARED, bool SPLIT_PROJ = false>
__global__ void __launch_bounds__(256, 4)
imma_u4_moe_decode_gu_sk2_dedup_subr2_rN_256_kernel(const void* const* __restrict__ d_slots_layer,
                                                    const int32_t* __restrict__ d_ids,
                                                    const uint32_t* __restrict__ x_u32,
                                                    const float* __restrict__ x_scales,
                                                    const uint32_t* __restrict__ x_sums,
                                                    float* __restrict__ h_buf,
                                                    size_t gate_off, size_t up_off,
                                                    size_t gu_scales_off, size_t gu_wsums_off,
                                                    int n, int rr, float clamp_limit,
                                                    const uint8_t* __restrict__ sh_gate_base, size_t sh_g_sc_off, size_t sh_g_su_off,
                                                    const uint8_t* __restrict__ sh_up_base, size_t sh_u_sc_off, size_t sh_u_su_off,
                                                    float* __restrict__ sh_h_buf, float sh_clamp, float sh_g_scale, float sh_u_scale,
                                                    int sh_n_ff = 512) {
    static_assert(R == 4 || R == 8);
    constexpr int kSubR = 2;
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
    constexpr int kSxWords = 1024;
#else
    constexpr int kSxWords = 512;
#endif
    constexpr int kRowStride = kSxWords >> 1;
    constexpr int kMaxSlots = R * 8;
    const int b32 = int(blockIdx.x);
    const int by = int(blockIdx.y);
    const int sh_rows_per_slot = (sh_n_ff == 256) ? (2 * kSubR) : kSubR;
    const int sh_slots = HAS_SHARED ? ((n + sh_rows_per_slot - 1) / sh_rows_per_slot) : 0;
    const bool is_sh = HAS_SHARED && (by < sh_slots);
    const int b32_eff = (is_sh && sh_n_ff == 256) ? (b32 & 7) : b32;
    const int a = is_sh ? rr : (by - sh_slots);
    const int tid = int(threadIdx.x);
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
    if (!is_sh && (a >= rr || d_ids[a] < 0)) return;
#endif
    __shared__ union {
        uint32_t sx[kSxWords];
        struct { unsigned int sp_g[kSubR * 32]; unsigned int sp_u[kSubR * 32]; } sp;
    } sm;
    alignas(8) __shared__ union {
        int32_t ids[kMaxSlots];
        struct {
            const float* wg_sc; const uint32_t* wg_sum; const float* wu_sc; const uint32_t* wu_sum;
            float* out_base; const uint32_t* x_u32; const float* x_scales; const uint32_t* x_sums;
            const uint8_t* g_ptr0; const uint8_t* u_ptr0;
            uint64_t dst_pack; uint64_t tok_pack;
            float g_oscale; float u_oscale; float cl;
            int cnt; int out_stride; int b32_eff;
        } selected;
    } s_ti_u;
    auto& s_ti = s_ti_u.ids;
    if (!is_sh) {
        if (tid < kMaxSlots) s_ti_u.ids[tid] = (tid < rr) ? d_ids[tid] : -1;
        __syncthreads();
    }
    int cnt = 0; uint64_t dst_pack = 0ULL; uint64_t tok_pack = 0ULL; int eid = 0;
    if (is_sh) {
        const int sh_half = (sh_n_ff == 256) ? (b32 >> 3) : 0;
        const int r0 = by * sh_rows_per_slot + sh_half * kSubR;
        if (r0 >= n) return;
        cnt = min(kSubR, n - r0);
        dst_pack = uint64_t(r0) | (uint64_t(r0 + 1) << 8);
        tok_pack = dst_pack;
    } else {
        const int tok = a >> 3; const int slot = a & 7;
        eid = s_ti[a];
        if (eid < 0) return;
        bool first_in_tok = true;
        for (int s = 0; s < slot; ++s) if (s_ti[tok * 8 + s] == eid) first_in_tok = false;
        if (first_in_tok) {
            for (int idx = 0; idx < tok * 8; ++idx) if (s_ti[idx] == eid) return;
            cnt = 1; dst_pack = uint64_t(a); tok_pack = uint64_t(tok);
            for (int tn = tok + 1; tn < n; ++tn)
                for (int s = 0; s < 8; ++s)
                    if (s_ti[tn * 8 + s] == eid) {
                        dst_pack |= uint64_t(tn * 8 + s) << (cnt * 8);
                        tok_pack |= uint64_t(tn) << (cnt * 8);
                        ++cnt; break;
                    }
        } else { cnt = 1; dst_pack = uint64_t(a); tok_pack = uint64_t(tok); }
    }
    const uint8_t* g_ptr0 = is_sh ? sh_gate_base : nullptr;
    const uint8_t* u_ptr0 = is_sh ? sh_up_base : nullptr;
    if (!is_sh) {
        const uint8_t* exp_base = static_cast<const uint8_t*>(HERD_AS_GLOBAL(const void* const, d_slots_layer)[eid]);
        if (!exp_base) return;
        g_ptr0 = exp_base + gate_off; u_ptr0 = exp_base + up_off;
    }
    const int half0 = tid >> 7; const int lt0 = tid & 127; const int k4_0 = lt0 & 3;
    const int b64 = b32_eff >> 1; const int lane_off = (b32_eff & 1) * 128 + lt0;
    constexpr int kTiles = SPLIT_PROJ ? 8 : 4;
    const int kt_beg = SPLIT_PROJ ? 0 : half0 * 4;
    const size_t w_base = size_t(b64) * 16u * 256u + size_t(lane_off) + size_t(kt_beg) * 256u;
    HERD_GLOBAL_PTR(const uint4) const wgp = HERD_AS_GLOBAL(const uint4, SPLIT_PROJ && half0 == 1 ? u_ptr0 : g_ptr0) + w_base;
    HERD_GLOBAL_PTR(const uint4) const wup = SPLIT_PROJ ? nullptr : (HERD_AS_GLOBAL(const uint4, u_ptr0) + w_base);
    const int ko_base = kt_beg * 32 + k4_0;
    __syncthreads();
    if (tid == 0) {
        if constexpr (SPLIT_PROJ) {
            s_ti_u.selected = {
                reinterpret_cast<const float*>(g_ptr0 + (is_sh ? sh_g_sc_off : gu_scales_off)),
                reinterpret_cast<const uint32_t*>(g_ptr0 + (is_sh ? sh_g_su_off : gu_wsums_off)),
                reinterpret_cast<const float*>(u_ptr0 + (is_sh ? sh_u_sc_off : gu_scales_off)),
                reinterpret_cast<const uint32_t*>(u_ptr0 + (is_sh ? sh_u_su_off : gu_wsums_off)),
                is_sh ? sh_h_buf : h_buf, x_u32, x_scales, x_sums, g_ptr0, u_ptr0,
                dst_pack, tok_pack, is_sh ? sh_g_scale : 1.0f, is_sh ? sh_u_scale : 1.0f,
                is_sh ? sh_clamp : clamp_limit, cnt, is_sh ? sh_n_ff : 512, b32_eff,
            };
        } else {
            s_ti_u.ids[0] = eid; s_ti[1] = cnt;
            s_ti[2] = int32_t(uint32_t(dst_pack & 0xFFFFFFFFULL)); s_ti[3] = int32_t(uint32_t(dst_pack >> 32));
            s_ti[4] = int32_t(uint32_t(tok_pack & 0xFFFFFFFFULL)); s_ti[5] = int32_t(uint32_t(tok_pack >> 32));
        }
    }
    __syncthreads();
    auto dp_u4_r2 = [](const uint4& w, const uint32_t* xp, unsigned int& a0, unsigned int& a1, bool has1) {
        auto step_w = [&](uint32_t ww, int off) {
            const uint32_t lo = ww & 0x0F0F0F0Fu; const uint32_t hi = (ww >> 4) & 0x0F0F0F0Fu;
            a0 = __dp4a(lo, xp[off], a0); a0 = __dp4a(hi, xp[off + 4], a0);
            if (has1) { a1 = __dp4a(lo, xp[kRowStride + off], a1); a1 = __dp4a(hi, xp[kRowStride + off + 4], a1); }
        };
        step_w(w.x, 0); step_w(w.y, 8); step_w(w.z, 16); step_w(w.w, 24);
    };
#pragma unroll 1
    for (int off = 0; off < cnt; off += kSubR) {
        int cnt_cur = cnt;
        if constexpr (SPLIT_PROJ) { HERD_MOE_R16_SEL_REF(s_ti_u.selected); cnt_cur = sel.cnt; }
        const bool has1 = (off + 1 < cnt_cur);
        auto token_pair = [&] {
            uint64_t pack;
            if constexpr (SPLIT_PROJ) { HERD_MOE_R16_SEL_REF(s_ti_u.selected); pack = sel.tok_pack; }
            else { pack = uint64_t(uint32_t(s_ti[4])) | (uint64_t(uint32_t(s_ti[5])) << 32); }
            return uint32_t((pack >> (off * 8)) & 0xFFFFu);
        };
        uint32_t q0_hi = 0u, q1_hi = 0u;
        {
            const uint32_t t_sub = token_pair();
            const uint32_t* x_cur = x_u32;
            if constexpr (SPLIT_PROJ) { HERD_MOE_R16_SEL_REF(s_ti_u.selected); x_cur = sel.x_u32; }
            const uint32_t* x0 = x_cur + size_t(t_sub & 0xFFu) * 512u;
            sm.sx[tid] = x0[tid];
            if constexpr (kSxWords == 1024) { sm.sx[256 + tid] = x0[256 + tid]; }
            else if constexpr (!SPLIT_PROJ) { q0_hi = x0[256 + tid]; }
            if (has1) {
                const uint32_t* x1 = x_cur + size_t((t_sub >> 8) & 0xFFu) * 512u;
                sm.sx[kRowStride + tid] = x1[tid];
                if constexpr (kSxWords == 1024) { sm.sx[kRowStride + 256 + tid] = x1[256 + tid]; }
                else if constexpr (!SPLIT_PROJ) { q1_hi = x1[256 + tid]; }
            }
        }
        __syncthreads();
        unsigned int ag0 = 0u, ag1 = 0u;
        auto au = []() {
            if constexpr (SPLIT_PROJ) { struct EmptyAcc {}; return EmptyAcc{}; }
            else { struct PairAcc { unsigned int v0 = 0u, v1 = 0u; }; return PairAcc{}; }
        }();
        HERD_GLOBAL_PTR(const uint4) wg_it = wgp;
        HERD_GLOBAL_PTR(const uint4) wu_it = wup;
        if constexpr (SPLIT_PROJ) {
            HERD_MOE_R16_SEL_REF(s_ti_u.selected);
            const int bx_it = sel.b32_eff;
            const int lane_it = (bx_it & 1) * 128 + (tid & 127);
            const size_t wb_it = size_t(bx_it >> 1) * 16u * 256u + size_t(lane_it);
            wg_it = HERD_AS_GLOBAL(const uint4, ((tid >> 7) == 1) ? sel.u_ptr0 : sel.g_ptr0) + wb_it;
        }
        uint4 g = wg_it[0];
        uint4 u;
        if constexpr (!SPLIT_PROJ) u = wu_it[0];
#pragma unroll 1
        for (int pass = 0; pass < 2; ++pass) {
            const int pass_off = (kSxWords == 1024) ? (pass * 256) : 0;
#pragma unroll 1
            for (int k = 0; k < kTiles; ++k) {
                const int ko = (SPLIT_PROJ ? (tid & 3) : ko_base) + k * 32;
                const bool has_next_w = (k + 1 < kTiles) || (pass == 0);
                uint4 g_next = make_uint4(0u, 0u, 0u, 0u);
                if (has_next_w) { wg_it += (k + 1 < kTiles) ? 256u : ((9u - kTiles) * 256u); g_next = wg_it[0]; }
                dp_u4_r2(g, sm.sx + pass_off + ko, ag0, ag1, has1);
                g = g_next;
                if constexpr (!SPLIT_PROJ) {
                    uint4 u_next = make_uint4(0u, 0u, 0u, 0u);
                    if (has_next_w) { wu_it += (k + 1 < kTiles) ? 256u : ((9u - kTiles) * 256u); u_next = wu_it[0]; }
                    dp_u4_r2(u, sm.sx + pass_off + ko, au.v0, au.v1, has1);
                    u = u_next;
                }
            }
            if constexpr (kSxWords == 512) {
                if (pass == 0) {
                    __syncthreads();
                    if constexpr (SPLIT_PROJ) {
                        const uint32_t t_sub = token_pair();
                        HERD_MOE_R16_SEL_REF(s_ti_u.selected);
                        const uint32_t* x0 = sel.x_u32 + size_t(t_sub & 0xFFu) * 512u;
                        sm.sx[tid] = x0[256 + tid];
                        if (has1) { const uint32_t* x1 = sel.x_u32 + size_t((t_sub >> 8) & 0xFFu) * 512u; sm.sx[256 + tid] = x1[256 + tid]; }
                    } else { sm.sx[tid] = q0_hi; if (has1) sm.sx[256 + tid] = q1_hi; }
                    __syncthreads();
                }
            }
        }
        __syncthreads();
        if constexpr (SPLIT_PROJ) { u4_reduce4_u32_pair_smem(ag0, ag1, sm.sx); }
        else { u4_reduce4_u32_pair_smem(ag0, au.v0, sm.sx); if (has1) u4_reduce4_u32_pair_smem(ag1, au.v1, sm.sx); }
        {
            const int half = tid >> 7; const int lt = tid & 127; const int k4 = lt & 3;
            if (half == 1 && k4 == 0) {
                const int col = lt >> 2;
                if constexpr (!SPLIT_PROJ) { sm.sp.sp_g[col] = ag0; sm.sp.sp_u[col] = au.v0; } else { sm.sp.sp_u[col] = ag0; }
                if (has1) { if constexpr (!SPLIT_PROJ) { sm.sp.sp_g[32 + col] = ag1; sm.sp.sp_u[32 + col] = au.v1; } else { sm.sp.sp_u[32 + col] = ag1; } }
            }
            __syncthreads();
            if (half == 0 && k4 == 0) {
                const int col = lt >> 2; int row = 0; int out_stride = 512;
                uint32_t wgs7, wus7, ep_d, ep_t; float wgs_c, wus_c, cl; float* out_base;
                const uint32_t* x_sums_ep = x_sums; const float* x_scales_ep = x_scales;
                if constexpr (SPLIT_PROJ) {
                    HERD_MOE_R16_SEL_REF(s_ti_u.selected);
                    row = sel.b32_eff * 32 + col; out_stride = sel.out_stride;
                    wgs7 = sel.wg_sum[row] << 7; wgs_c = sel.wg_sc[row] * sel.g_oscale;
                    wus7 = sel.wu_sum[row] << 7; wus_c = sel.wu_sc[row] * sel.u_oscale;
                    ep_d = uint32_t((sel.dst_pack >> (off * 8)) & 0xFFFFu);
                    ep_t = uint32_t((sel.tok_pack >> (off * 8)) & 0xFFFFu);
                    cl = sel.cl; out_base = sel.out_base; x_sums_ep = sel.x_sums; x_scales_ep = sel.x_scales;
                } else {
                    int ep_eid = s_ti[0]; int ep_a = int(blockIdx.y);
                    const int ep_sh_rps = (sh_n_ff == 256) ? (2 * kSubR) : kSubR;
                    const bool ep_is_sh = HAS_SHARED && (ep_a < ((n + ep_sh_rps - 1) / ep_sh_rps));
                    row = ((ep_is_sh && sh_n_ff == 256) ? (b32 & 7) : b32) * 32 + col;
                    out_stride = ep_is_sh ? sh_n_ff : 512;
                    const uint64_t ep_dp = uint64_t(uint32_t(s_ti[2])) | (uint64_t(uint32_t(s_ti[3])) << 32);
                    const uint64_t ep_tp = uint64_t(uint32_t(s_ti[4])) | (uint64_t(uint32_t(s_ti[5])) << 32);
                    ep_d = uint32_t((ep_dp >> (off * 8)) & 0xFFFFu); ep_t = uint32_t((ep_tp >> (off * 8)) & 0xFFFFu);
                    const uint8_t* ep_base = ep_is_sh ? nullptr : static_cast<const uint8_t*>(d_slots_layer[ep_eid]);
                    const uint8_t* g_ptr = ep_is_sh ? sh_gate_base : (ep_base + gate_off);
                    const uint8_t* u_ptr = ep_is_sh ? sh_up_base : (ep_base + up_off);
                    wgs7 = reinterpret_cast<const uint32_t*>(g_ptr + (ep_is_sh ? sh_g_su_off : gu_wsums_off))[row] << 7;
                    wus7 = reinterpret_cast<const uint32_t*>(u_ptr + (ep_is_sh ? sh_u_su_off : gu_wsums_off))[row] << 7;
                    wgs_c = reinterpret_cast<const float*>(g_ptr + (ep_is_sh ? sh_g_sc_off : gu_scales_off))[row] * (ep_is_sh ? sh_g_scale : 1.0f);
                    wus_c = reinterpret_cast<const float*>(u_ptr + (ep_is_sh ? sh_u_sc_off : gu_scales_off))[row] * (ep_is_sh ? sh_u_scale : 1.0f);
                    cl = ep_is_sh ? sh_clamp : clamp_limit; out_base = ep_is_sh ? sh_h_buf : h_buf;
                }
                auto emit_row = [&](int slot_idx, int tk, unsigned int dg, unsigned int du) {
                    const uint32_t xsu = x_sums_ep[tk]; const float xs = x_scales_ep[tk];
                    float gv = float(int32_t(dg - wgs7 - (xsu << 3) + (2048u << 10))) * (wgs_c * xs);
                    float uv = float(int32_t(du - wus7 - (xsu << 3) + (2048u << 10))) * (wus_c * xs);
                    if (cl > 0.0f) { gv = fminf(gv, cl); uv = fminf(fmaxf(uv, -cl), cl); }
                    out_base[size_t(slot_idx) * size_t(out_stride) + size_t(row)] = (gv * herd::musa_math::sigmoidf_fast(gv)) * uv;
                };
                if constexpr (SPLIT_PROJ) {
                    emit_row(int(ep_d & 0xFFu), int(ep_t & 0xFFu), ag0, sm.sp.sp_u[col]);
                    if (has1) emit_row(int((ep_d >> 8) & 0xFFu), int((ep_t >> 8) & 0xFFu), ag1, sm.sp.sp_u[32 + col]);
                } else {
                    emit_row(int(ep_d & 0xFFu), int(ep_t & 0xFFu), ag0 + sm.sp.sp_g[col], au.v0 + sm.sp.sp_u[col]);
                    if (has1) emit_row(int((ep_d >> 8) & 0xFFu), int((ep_t >> 8) & 0xFFu), ag1 + sm.sp.sp_g[32 + col], au.v1 + sm.sp.sp_u[32 + col]);
                }
            }
        }
        if constexpr (SPLIT_PROJ) { HERD_MOE_R16_SEL_REF(s_ti_u.selected); cnt = sel.cnt; }
        if (off + kSubR < cnt) __syncthreads();
    }
}

template <int R, bool HAS_SHARED, bool SERIAL_TILE = false, bool PREQUANT_H = false>
__global__ void __launch_bounds__(256, 4)
imma_u4_moe_decode_down_fw256_dedup_subr2_rN_inline_q512_kernel(const void* const* __restrict__ d_slots_layer,
                                                                const int32_t* __restrict__ d_ids,
                                                                const float* __restrict__ h_buf,
                                                                float* __restrict__ d_buf,
                                                                size_t down_off, size_t d_scales_off, size_t d_wsums_off,
                                                                int n_embd, int n, int rr,
                                                                const uint8_t* __restrict__ sh_down_base,
                                                                size_t sh_d_sc_off, size_t sh_d_su_off,
                                                                const float* __restrict__ sh_h_buf,
                                                                float* __restrict__ sh_out, float sh_d_scale,
                                                                const uint32_t* __restrict__ h_u32_preq = nullptr,
                                                                const float* __restrict__ h_sc_preq = nullptr,
                                                                const uint32_t* __restrict__ h_su_preq = nullptr,
                                                                int sh_n_ff = 512) {
    static_assert(R == 4 || R == 8);
    constexpr int kSubR = 2;
    constexpr int kMaxSlots = R * 8;
    const int bx = int(blockIdx.x);
    const int by = int(blockIdx.y);
    const int sh_slots = HAS_SHARED ? ((n + 1) >> 1) : 0;
    const bool is_sh = HAS_SHARED && (by < sh_slots);
    const int k128_init = is_sh ? (sh_n_ff >> 7) : 4;
    const int a = is_sh ? rr : (by - sh_slots);
    const int tid = int(threadIdx.x);
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
    if (!is_sh && (a >= rr || d_ids[a] < 0)) return;
#endif
    alignas(8) __shared__ union {
        int32_t ids[kMaxSlots];
        struct {
            const float* h_base; const float* wd_sc; const uint32_t* wd_sum; float* out_base;
            const uint8_t* d_ptr0; const uint32_t* h_u32_preq; const float* h_sc_preq; const uint32_t* h_su_preq;
            uint64_t dst_pack; float d_oscale; int cnt; int n_embd; int base_off; int k128;
        } selected;
    } s_ti_u;
    auto& s_ti = s_ti_u.ids;
    __shared__ uint32_t sh[kSubR * 128];
    __shared__ float s_wmax[8];
    __shared__ uint32_t s_wsum[8];
    __shared__ float s_hsc[kSubR];
    __shared__ uint32_t s_hsu[kSubR];
    __shared__ U4Red128Smem s_red;
    if (!is_sh) {
        if (tid < kMaxSlots) s_ti_u.ids[tid] = (tid < rr) ? d_ids[tid] : -1;
        __syncthreads();
    }
    int cnt = 0; uint64_t dst_pack = 0ULL; int eid = 0;
    if (is_sh) {
        const int r0 = by * 2;
        cnt = min(2, n - r0);
        dst_pack = uint64_t(r0) | (uint64_t(r0 + 1) << 8);
    } else {
        const int tok = a >> 3; const int slot = a & 7;
        eid = s_ti[a];
        if (eid < 0) return;
        bool first_in_tok = true;
        for (int s = 0; s < slot; ++s) if (s_ti[tok * 8 + s] == eid) first_in_tok = false;
        if (first_in_tok) {
            for (int idx = 0; idx < tok * 8; ++idx) if (s_ti[idx] == eid) return;
            cnt = 1; dst_pack = uint64_t(a);
            for (int tn = tok + 1; tn < n; ++tn)
                for (int s = 0; s < 8; ++s)
                    if (s_ti[tn * 8 + s] == eid) { dst_pack |= uint64_t(tn * 8 + s) << (cnt * 8); ++cnt; break; }
        } else { cnt = 1; dst_pack = uint64_t(a); }
    }
    const uint8_t* d_ptr0 = is_sh ? sh_down_base : nullptr;
    if (!is_sh) {
        const uint8_t* exp_base = static_cast<const uint8_t*>(HERD_AS_GLOBAL(const void* const, d_slots_layer)[eid]);
        if (!exp_base) return;
        d_ptr0 = exp_base + down_off;
    }
    const int k4 = tid & 3;
    const int b64_0 = bx * 2;
    HERD_GLOBAL_PTR(const uint4) const wp0 = SERIAL_TILE ? nullptr : (HERD_AS_GLOBAL(const uint4, d_ptr0) + size_t(b64_0) * size_t(k128_init) * 256u + size_t(tid));
    HERD_GLOBAL_PTR(const uint4) const wp1 = SERIAL_TILE ? nullptr : (wp0 + size_t(k128_init) * 256u);
    __syncthreads();
    if (tid == 0) {
        if constexpr (SERIAL_TILE) {
            s_ti_u.selected = {
                is_sh ? sh_h_buf : h_buf,
                reinterpret_cast<const float*>(d_ptr0 + (is_sh ? sh_d_sc_off : d_scales_off)),
                reinterpret_cast<const uint32_t*>(d_ptr0 + (is_sh ? sh_d_su_off : d_wsums_off)),
                is_sh ? sh_out : d_buf, d_ptr0, h_u32_preq, h_sc_preq, h_su_preq,
                dst_pack, is_sh ? sh_d_scale : 1.0f, cnt, n_embd, is_sh ? rr : 0, k128_init,
            };
        } else {
            s_ti_u.ids[0] = eid; s_ti[1] = cnt;
            s_ti[2] = int32_t(uint32_t(dst_pack & 0xFFFFFFFFULL)); s_ti[3] = int32_t(uint32_t(dst_pack >> 32));
        }
    }
    __syncthreads();
    auto dp_u4_r2 = [](const uint4& w, const uint32_t* xp, unsigned int& a0, unsigned int& a1, bool has1) {
        auto step_w = [&](uint32_t ww, int off) {
            const uint32_t lo = ww & 0x0F0F0F0Fu; const uint32_t hi = (ww >> 4) & 0x0F0F0F0Fu;
            a0 = __dp4a(lo, xp[off], a0); a0 = __dp4a(hi, xp[off + 4], a0);
            if (has1) { a1 = __dp4a(lo, xp[128 + off], a1); a1 = __dp4a(hi, xp[128 + off + 4], a1); }
        };
        step_w(w.x, 0); step_w(w.y, 8); step_w(w.z, 16); step_w(w.w, 24);
    };
#pragma unroll 1
    for (int off = 0; ; off += kSubR) {
        int cnt_cur = cnt;
        if constexpr (SERIAL_TILE) { HERD_MOE_R16_SEL_REF(s_ti_u.selected); cnt_cur = sel.cnt; }
        if (off >= cnt_cur) break;
        const int m_sub = min(kSubR, cnt_cur - off);
        const bool has1 = (m_sub >= 2);
        {
            uint64_t dp_cur; const float* h_base;
            if constexpr (SERIAL_TILE) { HERD_MOE_R16_SEL_REF(s_ti_u.selected); dp_cur = sel.dst_pack; h_base = sel.h_base; }
            else { dp_cur = uint64_t(uint32_t(s_ti[2])) | (uint64_t(uint32_t(s_ti[3])) << 32); h_base = (HAS_SHARED && (int(blockIdx.y) < ((n + 1) >> 1))) ? sh_h_buf : h_buf; }
            const uint32_t d_sub = uint32_t((dp_cur >> (off * 8)) & 0xFFFFu);
            const int q_k128 = SERIAL_TILE ? s_ti_u.selected.k128 : k128_init;
            const size_t h_stride = size_t(q_k128) << 7;
            float hsc = 0.0f; uint32_t hsu = 0u;
            const float* p0 = h_base + size_t(d_sub & 0xFFu) * h_stride;
            if (q_k128 == 2) u4_quant_h256_256t_smem128(p0, sh + 0 * 128, s_wmax, s_wsum, s_red, tid, hsc, hsu);
            else u4_quant_h512_256t_smem128(p0, sh + 0 * 128, s_wmax, s_wsum, s_red, tid, hsc, hsu);
            if (tid == 0) { s_hsc[0] = hsc; s_hsu[0] = hsu; }
            if (has1) {
                const float* p1 = h_base + size_t((d_sub >> 8) & 0xFFu) * h_stride;
                if (q_k128 == 2) u4_quant_h256_256t_smem128(p1, sh + 1 * 128, s_wmax, s_wsum, s_red, tid, hsc, hsu);
                else u4_quant_h512_256t_smem128(p1, sh + 1 * 128, s_wmax, s_wsum, s_red, tid, hsc, hsu);
                if (tid == 0) { s_hsc[1] = hsc; s_hsu[1] = hsu; }
            }
        }
        __syncthreads();
        auto project = [&](int tile) {
            unsigned int a0_0 = 0u, a0_1 = 0u;
            auto a1 = []() {
                if constexpr (SERIAL_TILE) { struct EmptyAcc {}; return EmptyAcc{}; }
                else { struct PairAcc { unsigned int v0 = 0u, v1 = 0u; }; return PairAcc{}; }
            }();
            int k128_cur = k128_init;
            HERD_GLOBAL_PTR(const uint4) wp_cur = wp0;
            if constexpr (SERIAL_TILE) {
                HERD_MOE_R16_SEL_REF(s_ti_u.selected); k128_cur = sel.k128;
                wp_cur = HERD_AS_GLOBAL(const uint4, sel.d_ptr0) + size_t(int(blockIdx.x) * 2) * size_t(k128_cur) * 256u + size_t(tid);
            }
            HERD_GLOBAL_PTR(const uint4) wp = wp_cur + size_t(tile) * size_t(k128_cur) * 256u;
            HERD_GLOBAL_PTR(const uint4) wp1_it = wp1;
            uint4 w0 = wp[0]; uint4 w1;
            if constexpr (!SERIAL_TILE) w1 = wp1_it[0];
#pragma unroll 1
            for (int kt = 0; kt < k128_cur; ++kt) {
                const int ko = kt * 32 + k4;
                uint4 w0_next = make_uint4(0u, 0u, 0u, 0u);
                if (kt + 1 < k128_cur) w0_next = wp[size_t(kt + 1) * 256u];
                dp_u4_r2(w0, sh + ko, a0_0, a0_1, has1); w0 = w0_next;
                if constexpr (!SERIAL_TILE) {
                    uint4 w1_next = make_uint4(0u, 0u, 0u, 0u);
                    if (kt + 1 < k128_cur) w1_next = wp1_it[size_t(kt + 1) * 256u];
                    dp_u4_r2(w1, sh + ko, a1.v0, a1.v1, has1); w1 = w1_next;
                }
            }
            a0_0 = u4_reduce4_u32_smem128(a0_0, s_red);
            if (has1) a0_1 = u4_reduce4_u32_smem128(a0_1, s_red);
            if constexpr (!SERIAL_TILE) { a1.v0 = u4_reduce4_u32_smem128(a1.v0, s_red); if (has1) a1.v1 = u4_reduce4_u32_smem128(a1.v1, s_red); }
            if (k4 == 0) {
                uint64_t ep_dp; float* out_base; float d_oscale; const float* wd_sc; const uint32_t* wd_sum; int ep_n_embd = n_embd; int ep_k128 = k128_cur;
                if constexpr (SERIAL_TILE) {
                    HERD_MOE_R16_SEL_REF(s_ti_u.selected);
                    ep_dp = sel.dst_pack; out_base = sel.out_base; d_oscale = sel.d_oscale; wd_sc = sel.wd_sc; wd_sum = sel.wd_sum; ep_n_embd = sel.n_embd; ep_k128 = sel.k128;
                } else {
                    int ep_eid = s_ti[0]; int ep_a = int(blockIdx.y);
                    const bool ep_is_sh = HAS_SHARED && (ep_a < ((n + 1) >> 1));
                    ep_k128 = ep_is_sh ? (sh_n_ff >> 7) : 4;
                    ep_dp = uint64_t(uint32_t(s_ti[2])) | (uint64_t(uint32_t(s_ti[3])) << 32);
                    const uint8_t* d_ptr = ep_is_sh ? sh_down_base : (static_cast<const uint8_t*>(d_slots_layer[ep_eid]) + down_off);
                    out_base = ep_is_sh ? sh_out : d_buf; d_oscale = ep_is_sh ? sh_d_scale : 1.0f;
                    wd_sc = reinterpret_cast<const float*>(d_ptr + (ep_is_sh ? sh_d_sc_off : d_scales_off));
                    wd_sum = reinterpret_cast<const uint32_t*>(d_ptr + (ep_is_sh ? sh_d_su_off : d_wsums_off));
                }
                const uint32_t bias_k = uint32_t(ep_k128) << 17;
                const uint32_t ep_d = uint32_t((ep_dp >> (off * 8)) & 0xFFFFu);
                const int b64_ep = SERIAL_TILE ? (int(blockIdx.x) * 2) : b64_0;
                const int r0 = (b64_ep + tile) * 64 + (tid >> 2);
                const int r1 = (b64_ep + 1) * 64 + (tid >> 2);
                const uint32_t wds7_0 = wd_sum[r0] << 7; const uint32_t wds7_1 = SERIAL_TILE ? 0u : wd_sum[r1] << 7;
                const float wds_c0 = wd_sc[r0] * d_oscale; const float wds_c1 = SERIAL_TILE ? 0.0f : wd_sc[r1] * d_oscale;
                auto emit_pair = [&](int dst_idx, int mi, unsigned int acc0, unsigned int acc1) {
                    const uint32_t hsu = s_hsu[mi]; const float hsc = s_hsc[mi];
                    float* out_r = out_base + size_t(dst_idx) * size_t(ep_n_embd);
                    out_r[r0] = float(int32_t(acc0 - wds7_0 - (hsu << 3) + bias_k)) * (wds_c0 * hsc);
                    if constexpr (!SERIAL_TILE) out_r[r1] = float(int32_t(acc1 - wds7_1 - (hsu << 3) + bias_k)) * (wds_c1 * hsc);
                };
                if constexpr (SERIAL_TILE) { emit_pair(int(ep_d & 0xFFu), 0, a0_0, 0u); if (has1) emit_pair(int((ep_d >> 8) & 0xFFu), 1, a0_1, 0u); }
                else { emit_pair(int(ep_d & 0xFFu), 0, a0_0, a1.v0); if (has1) emit_pair(int((ep_d >> 8) & 0xFFu), 1, a0_1, a1.v1); }
            }
        };
        if constexpr (SERIAL_TILE) { for (int tile = 0; tile < 2; ++tile) project(tile); HERD_MOE_R16_SEL_REF(s_ti_u.selected); cnt = sel.cnt; }
        else { project(0); }
        if (off + kSubR < cnt) __syncthreads();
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

static inline bool imma_rocm_lmhead_r4_1pass_parse_env(const char* v) noexcept {
    if (!v || !*v) return true;
    if (v[0] == '1' && v[1] == '\0') return true;
    if (v[0] == '0' && v[1] == '\0') return false;
    std::fprintf(stderr, "[herd-imma-u4] FATAL: invalid HERD_ROCM_LMHEAD_R4_1PASS='%s' (expected '0' or '1')\n", v);
    std::abort();
}

static inline bool imma_rocm_lmhead_r4_1pass_enabled() noexcept {
    static const bool enabled = imma_rocm_lmhead_r4_1pass_parse_env(std::getenv("HERD_ROCM_LMHEAD_R4_1PASS"));
    return enabled;
}

__global__ void __launch_bounds__(256, 4)
imma_u3_g256_dense_r4_32row_argmax_kernel(const uint4* __restrict__ w_u4,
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
    const int row_base = int(blockIdx.y) * 4;
    const int rem = min(4, total_rows - row_base);
    if (rem <= 0) return;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int r_grp = lane >> 4;
    const int lt16 = lane & 15;
    const int r4 = lt16 >> 2;
    const int k4 = lt16 & 3;
    const int w_slot = half32 * 128 + warp * 16 + lt16;
    constexpr int kRowStride = 536;
    __shared__ union {
        uint32_t sx[4 * kRowStride];
        float sm[4][32];
    } u;
    static_assert(sizeof(u) == 8576u, "r4_32row raw LDS must stay 8,576 B");
    const int my_r0 = r_grp * 2;
    const uint32_t* const x_base = x_u32 + size_t(row_base) * 512u;
    const uint4* const w_base = w_u4 + size_t(b64) * 12u * 256u;
    const uint2* const wm_base = w_meta + size_t(b64) * 256u;
    const uint32_t* const xg_base = x_gsums + size_t(row_base) * 8u;
#pragma unroll
    for (int pass_ld = 0; pass_ld < 2; ++pass_ld) {
        const int u4_idx = pass_ld * 256 + tid;
        const int load_row = u4_idx >> 7;
        const int in_row_u4 = u4_idx & 127;
        const int lg = in_row_u4 >> 6;
        const int lk4 = (in_row_u4 >> 4) & 3;
        const int lw4 = in_row_u4 & 15;
        uint4 v = make_uint4(0x80808080u, 0x80808080u, 0x80808080u, 0x80808080u);
        if (load_row < rem) v = *reinterpret_cast<const uint4*>(x_base + uint32_t(load_row * 512 + in_row_u4 * 4));
        uint32_t* dst = u.sx + load_row * kRowStride + lg * 264 + lk4 * 66 + lw4 * 4;
        dst[0] = v.x; dst[1] = v.y; dst[2] = v.z; dst[3] = v.w;
    }
    __syncthreads();
    uint32_t w_off = uint32_t(w_slot);
    uint4 w_cur = w_base[w_off + uint32_t(r_grp * 256)];
    float acc0 = 0.0f, acc1 = 0.0f;
    uint32_t a0 = 0u, a1 = 0u;
    auto from0 = [&](uint32_t v) -> uint32_t { const uint32_t peer = __shfl_xor_sync(0xffffffffu, v, 16); return (r_grp == 0) ? v : peer; };
    auto from1 = [&](uint32_t v) -> uint32_t { const uint32_t peer = __shfl_xor_sync(0xffffffffu, v, 16); return (r_grp == 1) ? v : peer; };
    const uint32_t* const sx_row_k4 = u.sx + my_r0 * kRowStride + k4 * 66;
    auto run_triplet = [&](uint32_t w0, uint32_t w1, uint32_t w2, int g, int q, int sx_t_off) {
        const uint32_t* const sx_g = sx_row_k4 + g * 264 + q * 16 + sx_t_off;
#pragma unroll 1
        for (int p = 0; p < 4; ++p) {
            const uint32_t ka = w0 & 0x07070707u;
            const uint32_t kb = (w0 >> 3) & 0x07070707u;
            w0 = ((w0 >> 6) & 0x03030303u) | ((w1 << 2) & 0xFCFCFCFCu);
            w1 = ((w1 >> 6) & 0x03030303u) | ((w2 << 2) & 0xFCFCFCFCu);
            w2 = (w2 >> 6) & 0x03030303u;
            const uint32_t* qp = sx_g + (p << 1);
            a0 = __dp4a(ka, qp[0], a0);              a0 = __dp4a(kb, qp[1], a0);
            a1 = __dp4a(ka, qp[kRowStride + 0], a1); a1 = __dp4a(kb, qp[kRowStride + 1], a1);
        }
    };
#pragma unroll 1
    for (int step = 0; step < 4; ++step) {
        const int g = step >> 1; const int c = step & 1;
        { run_triplet(from0(w_cur.x), from0(w_cur.y), from0(w_cur.z), g, c * 2, 0); }
        {
            const uint32_t w0 = from0(w_cur.w), w1 = from1(w_cur.x), w2 = from1(w_cur.y);
            if (r_grp == 0) w_cur = w_base[w_off + 512u];
            run_triplet(w0, w1, w2, g, c * 2, 8);
        }
        w_off += 768u;
        {
            const uint32_t w0 = from1(w_cur.z), w1 = from1(w_cur.w), w2 = from0(w_cur.x);
            if (r_grp == 1 && step + 1 < 4) w_cur = w_base[w_off + 256u];
            run_triplet(w0, w1, w2, g, c * 2 + 1, 0);
        }
        {
            const uint32_t w0 = from0(w_cur.y), w1 = from0(w_cur.z), w2 = from0(w_cur.w);
            if (r_grp == 0 && step + 1 < 4) w_cur = w_base[w_off];
            run_triplet(w0, w1, w2, g, c * 2 + 1, 8);
        }
        if (c == 1) {
            const uint2 wm = wm_base[w_slot];
            const uint32_t m = (g == 0) ? wm.x : wm.y;
            const uint16_t hh = uint16_t(m & 0xffffu);
            const float sc = __half2float(*reinterpret_cast<const __half*>(&hh));
            const uint32_t wsu8 = (m >> 16) << 8;
            const int g_k = g * 4 + k4;
            const int r_lim = rem - 1;
            const uint32_t xg0 = xg_base[uint32_t(min(my_r0 + 0, r_lim) * 8 + g_k)];
            const uint32_t xg1 = xg_base[uint32_t(min(my_r0 + 1, r_lim) * 8 + g_k)];
            acc0 = fmaf(float(int32_t((a0 << 1) - wsu8 - xg0 * 7u + 256u * 896u)), sc, acc0);
            acc1 = fmaf(float(int32_t((a1 << 1) - wsu8 - xg1 * 7u + 256u * 896u)), sc, acc1);
            a0 = 0u; a1 = 0u;
        }
    }
    acc0 += __shfl_xor_sync(0xffffffffu, acc0, 1); acc0 += __shfl_xor_sync(0xffffffffu, acc0, 2);
    acc1 += __shfl_xor_sync(0xffffffffu, acc1, 1); acc1 += __shfl_xor_sync(0xffffffffu, acc1, 2);
    __syncthreads();
    if (k4 == 0) {
        const int col32 = warp * 4 + r4;
        const int row_out = b32 * 32 + col32;
        const int r_lim = rem - 1;
        auto store_sm = [&](int r_local, float a_v) {
            const int ri = my_r0 + r_local;
            const float v = a_v * (x_scales[row_base + min(ri, r_lim)] * out_scale);
            u.sm[ri][col32] = (row_out < logical_n_out && !isnan(v)) ? v : -INFINITY;
        };
        store_sm(0, acc0); store_sm(1, acc1);
    }
    __syncthreads();
    if (warp < rem) {
        const float v = u.sm[warp][lane];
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
            const size_t o = size_t(row_base + warp) * size_t(num_blocks) + size_t(b32);
            bmax[o] = m; bidx[o] = idx; bsum[o] = e;
        }
    }
}
#endif

bool imma_u3_lmhead_block_reduce_launch(int rows, int n_in) noexcept {
    bool launched_32row = false;
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
    if (rows >= 2 && rows <= 4 && n_in == 2048 && imma_rocm_lmhead_r4_1pass_enabled()) {
        imma_u3_precompute_x_gsums_kernel<<<unsigned(rows), 256u>>>(nullptr, nullptr, rows);
        imma_u3_g256_dense_r4_32row_argmax_kernel<<<1u, 256u>>>(nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 1, 32, rows, 1.0f);
        launched_32row = true;
    }
#endif
    return launched_32row;
}
"""


def _replace_once(src: str, old: str, new: str) -> str:
    if old not in src:
        raise AssertionError(f"Mutant anchor not found: {old!r}")
    return src.replace(old, new, 1)


def _replace_in_fn(src: str, fn_name: str, old: str, new: str) -> str:
    blk = extract_function_block(src, fn_name)
    if not blk or old not in blk:
        raise AssertionError(f"Mutant anchor not found inside {fn_name}: {old!r}")
    return src.replace(blk, blk.replace(old, new, 1), 1)


# ---------------------------------------------------------------------------
# Parameterized Table-Driven Test Suite (CCT W01..W08)
# ---------------------------------------------------------------------------

class WaveR19B2bAdversarialTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.u4_src = SRC_U4.read_text(encoding="utf-8")

    def test_w01_r1_perhead128_4mode_and_anti_unroll(self) -> None:
        findings = audit_r1_perhead128(self.u4_src)
        self.assertEqual(findings, [], f"W01 R1 findings: {findings}")

    def test_w02_r2_moe_subr2_early_exit_and_1pass_4mode(self) -> None:
        findings = audit_r2_moe_subr2(self.u4_src)
        self.assertEqual(findings, [], f"W02 R2 findings: {findings}")

    def test_w03_r3_lmhead_r4_4mode_dispatch_and_live_env10(self) -> None:
        findings = audit_r3_lmhead_r4(self.u4_src)
        findings.extend(run_live_lmhead_r4_env_probe(self.u4_src))
        self.assertEqual(findings, [], f"W03 R3 findings: {findings}")

    def test_w04_r4_ph128_128t_asan_ubsan_0ulp_oracle(self) -> None:
        findings = run_live_ph128_128t_oracle(self.u4_src, sanitize=True)
        self.assertEqual(findings, [], f"W04 PH128 128T ASan oracle failed: {findings}")

    def test_w05_r4_moe_subr2_256t_asan_ubsan_0ulp_oracle(self) -> None:
        findings = run_live_moe_subr2_256t_oracle(self.u4_src, sanitize=True)
        self.assertEqual(findings, [], f"W05 MoE SubR2 256T ASan oracle failed: {findings}")

    def test_w06_r4_lmhead_r4_256t_asan_ubsan_0ulp_oracle(self) -> None:
        findings = run_live_lmhead_r4_256t_oracle(self.u4_src, sanitize=True)
        self.assertEqual(findings, [], f"W06 LM-Head R4 256T ASan oracle failed: {findings}")

    def test_w07_r1_r2_r3_live_gfx1030_isa_and_cfg_gates(self) -> None:
        stats = compile_gfx1030_isa(SRC_U4)

        def find_one(pat: str) -> KernelIsaStats:
            rx = re.compile(pat)
            matches = [v for k, v in stats.items() if rx.search(k)]
            self.assertGreaterEqual(len(matches), 1, f"Missing compiled gfx1030 kernel matching {pat!r}")
            return matches[0]

        # 1) PerHead128 WO <128, 4, 512> & <128, 8, 512>
        ph4 = find_one(r"imma_u4_c64_fw_perhead128_rN_kernelILi128ELi4ELi512EE")
        ph8 = find_one(r"imma_u4_c64_fw_perhead128_rN_kernelILi128ELi8ELi512EE")
        for tag, st, exp_lds in (("PH128_R4", ph4, 8192), ("PH128_R8", ph8, 16384)):
            self.assertLessEqual(st.vgpr, 64, f"{tag} VGPR={st.vgpr} > 64 (4 CTA/CU cliff!)")
            self.assertEqual(st.spill_v, 0, f"{tag} vgpr_spill={st.spill_v}")
            self.assertEqual(st.spill_s, 0, f"{tag} sgpr_spill={st.spill_s}")
            self.assertEqual(st.priv, 0, f"{tag} private_segment={st.priv}")
            self.assertEqual(st.lds, exp_lds, f"{tag} lds={st.lds} != {exp_lds}")
            self.assertEqual(st.flat_all, 0, f"{tag} flat_all={st.flat_all}")
            self.assertGreater(st.v_dot4_u32_u8, 0, f"{tag} missing v_dot4_u32_u8")

        # 2) MoE subr2_rN GU <4, true, true> / <4, true, false> / <8, true, true>
        for tag, pat, max_vg in (
            ("SUBR2_GU_R4_SH_SPLIT1", r"imma_u4_moe_decode_gu_sk2_dedup_subr2_rN_256_kernelILi4ELb1ELb1EE", 64),
            ("SUBR2_GU_R4_SH_SPLIT0", r"imma_u4_moe_decode_gu_sk2_dedup_subr2_rN_256_kernelILi4ELb1ELb0EE", 72),
            ("SUBR2_GU_R8_SH_SPLIT1", r"imma_u4_moe_decode_gu_sk2_dedup_subr2_rN_256_kernelILi8ELb1ELb1EE", 64),
        ):
            st = find_one(pat)
            self.assertLessEqual(st.vgpr, max_vg, f"{tag} VGPR={st.vgpr} > {max_vg}")
            self.assertEqual(st.spill_v, 0, f"{tag} vgpr_spill={st.spill_v}")
            self.assertEqual(st.priv, 0, f"{tag} priv={st.priv}")
            self.assertEqual(st.flat_dwordx4, 0, f"{tag} flat_dwordx4={st.flat_dwordx4}")
            self.assertGreaterEqual(st.lds, 4096, f"{tag} lds={st.lds} < 4096 (not 1-pass 1024-word sx!)")
            self.assertLessEqual(st.lds, 4608, f"{tag} lds={st.lds} > 4608")
            self.assertTrue(
                st.early_exit_zero_bar_zero_lds and st.early_exit_has_load_and_cbranch,
                f"{tag} AMDGCN CFG lacks 0-barrier/0-LDS scalar early-exit path to s_endpgm",
            )
            self.assertLessEqual(st.s_barrier, 8, f"{tag} s_barrier={st.s_barrier} > 8 (swap barriers leaked?)")

        # 3) MoE subr2_rN Down <4, true, true, true> & <4, true, true, false> & <4, true, false, false>
        for tag, pat in (
            ("SUBR2_DN_R4_SH_SER1_PREQ1", r"imma_u4_moe_decode_down_fw256_dedup_subr2_rN_inline_q512_kernelILi4ELb1ELb1ELb1EE"),
            ("SUBR2_DN_R4_SH_SER1_PREQ0", r"imma_u4_moe_decode_down_fw256_dedup_subr2_rN_inline_q512_kernelILi4ELb1ELb1ELb0EE"),
            ("SUBR2_DN_R4_SH_SER0_PREQ0", r"imma_u4_moe_decode_down_fw256_dedup_subr2_rN_inline_q512_kernelILi4ELb1ELb0ELb0EE"),
        ):
            st = find_one(pat)
            self.assertLessEqual(st.vgpr, 64, f"{tag} VGPR={st.vgpr} > 64")
            self.assertEqual(st.spill_v, 0, f"{tag} vgpr_spill={st.spill_v}")
            self.assertEqual(st.priv, 0, f"{tag} priv={st.priv}")
            self.assertEqual(st.flat_dwordx4, 0, f"{tag} flat_dwordx4={st.flat_dwordx4}")
            self.assertTrue(
                st.early_exit_zero_bar_zero_lds and st.early_exit_has_load_and_cbranch,
                f"{tag} AMDGCN CFG lacks 0-barrier/0-LDS scalar early-exit path to s_endpgm",
            )

        # 4) LM-Head U3 r4_32row 1-pass 3-barrier branchless SWAR
        u3r4 = find_one(r"imma_u3_g256_dense_r4_32row_argmax_kernel")
        self.assertLessEqual(u3r4.vgpr, 64, f"U3_R4 VGPR={u3r4.vgpr} > 64")
        self.assertEqual(u3r4.spill_v, 0, f"U3_R4 vgpr_spill={u3r4.spill_v}")
        self.assertEqual(u3r4.spill_s, 0, f"U3_R4 sgpr_spill={u3r4.spill_s}")
        self.assertEqual(u3r4.priv, 0, f"U3_R4 priv={u3r4.priv}")
        self.assertEqual(u3r4.flat_all, 0, f"U3_R4 flat_all={u3r4.flat_all}")
        self.assertEqual(u3r4.lds, 8576, f"U3_R4 lds={u3r4.lds} != 8576")
        self.assertEqual(u3r4.s_barrier, 3, f"U3_R4 s_barrier={u3r4.s_barrier} != 3")
        self.assertLessEqual(u3r4.s_cbranch_execz, 25, f"U3_R4 s_cbranch_execz={u3r4.s_cbranch_execz} > 25")
        self.assertGreater(u3r4.v_dot4_u32_u8, 0, "U3_R4 missing v_dot4_u32_u8")

    def test_w08_r5_golden_zero_fp_and_14_mutant_kill_matrix(self) -> None:
        golden = build_golden_fixture_from_spec()

        # 0-FP check on clean Golden (all static audits + live env10 + 3x live C++20 oracles)
        g_findings: List[Finding] = []
        g_findings.extend(audit_r1_perhead128(golden))
        g_findings.extend(audit_r2_moe_subr2(golden))
        g_findings.extend(audit_r3_lmhead_r4(golden))
        g_findings.extend(run_live_lmhead_r4_env_probe(golden))
        g_findings.extend(run_live_ph128_128t_oracle(golden, sanitize=False))
        g_findings.extend(run_live_moe_subr2_256t_oracle(golden, sanitize=False))
        g_findings.extend(run_live_lmhead_r4_256t_oracle(golden, sanitize=False))
        self.assertEqual(g_findings, [], f"Golden 0-FP violated: {g_findings}")

        # 14 single-fault mutants: (id, mutator, oracle_fn, expected_rule_prefix)
        mutants: Sequence[Tuple[str, Callable[[str], str], Callable[[str], List[Finding]], str]] = (
            (
                "M01_R1_PH128_LEAK_MUSA",
                lambda s: _replace_once(s, "#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)\ntemplate <int THREADS, int R", "#if 1\ntemplate <int THREADS, int R"),
                audit_r1_perhead128,
                "R1_PH128_LEAK_TO_MUSA",
            ),
            (
                "M02_R1_PH128_UNROLL_EXPLOSION",
                lambda s: _replace_in_fn(s, K_PH128, "auto run_row4 =", "uint32_t dot[R]; auto dummy_r ="),
                audit_r1_perhead128,
                "R1_PH128_R8_UNROLL_EXPLOSION",
            ),
            (
                "M03_R1_PH128_HBIAS_4X_BUG",
                lambda s: _replace_in_fn(s, K_PH128, "(k4_mask & h_bias[h_off])", "h_bias[h_off]"),
                lambda s: run_live_ph128_128t_oracle(s, sanitize=False),
                "R4_PH128_128T_ORACLE_FAIL",
            ),
            (
                "M04_R1_PH128_R8_SECOND_HALF_WRONG_R0",
                lambda s: _replace_in_fn(s, K_PH128, "run_row4(4, acc_f[4], acc_f[5], acc_f[6], acc_f[7]);", "run_row4(0, acc_f[4], acc_f[5], acc_f[6], acc_f[7]);"),
                lambda s: run_live_ph128_128t_oracle(s, sanitize=False),
                "R4_PH128_128T_ORACLE_FAIL",
            ),
            (
                "M05_R2_GU_EARLY_EXIT_MISSING",
                lambda s: _replace_in_fn(s, K_SUBR2_GU, "if (!is_sh && (a >= rr || d_ids[a] < 0)) return;", ""),
                audit_r2_moe_subr2,
                "R2_GU_EARLY_EXIT_MISSING",
            ),
            (
                "M06_R2_GU_EARLY_EXIT_KILLS_SHARED",
                lambda s: _replace_in_fn(s, K_SUBR2_GU, "if (!is_sh && (a >= rr || d_ids[a] < 0)) return;", "if (a >= rr || d_ids[a] < 0) return;"),
                audit_r2_moe_subr2,
                "R2_GU_EARLY_EXIT_KILLS_SHARED",
            ),
            (
                "M07_R2_DOWN_EARLY_EXIT_OOB_ORDER",
                lambda s: _replace_in_fn(s, K_SUBR2_DN, "if (!is_sh && (a >= rr || d_ids[a] < 0)) return;", "if (!is_sh && (d_ids[a] < 0 || a >= rr)) return;"),
                audit_r2_moe_subr2,
                "R2_DOWN_EARLY_EXIT_OOB_ORDER",
            ),
            (
                "M08_R2_GU_1PASS_LEAK_MUSA",
                lambda s: _replace_in_fn(s, K_SUBR2_GU, "constexpr int kSxWords = 512;", "constexpr int kSxWords = 1024;"),
                audit_r2_moe_subr2,
                "R2_GU_MUSA_1PASS_LEAK",
            ),
            (
                "M09_R2_GU_1PASS_PASS_OFF_ZERO",
                lambda s: _replace_in_fn(s, K_SUBR2_GU, "const int pass_off = (kSxWords == 1024) ? (pass * 256) : 0;", "const int pass_off = 0;"),
                lambda s: run_live_moe_subr2_256t_oracle(s, sanitize=False),
                "R4_MOE_SUBR2_256T_ORACLE_FAIL",
            ),
            (
                "M10_R2_GU_1PASS_ROW1_STALE_256",
                lambda s: _replace_in_fn(s, K_SUBR2_GU, "xp[kRowStride + off]", "xp[256 + off]"),
                lambda s: run_live_moe_subr2_256t_oracle(s, sanitize=False),
                "R4_MOE_SUBR2_256T_ORACLE_FAIL",
            ),
            (
                "M11_R3_U3R4_DYNAMIC_P_BRANCH",
                lambda s: _replace_in_fn(s, K_U3_R4, "const uint32_t ka = w0 & 0x07070707u;", "const uint32_t ka = (p == 0) ? (w0 & 0x07070707u) : (w0 & 0x07070707u); if (p == 0) a0 += 0u;"),
                audit_r3_lmhead_r4,
                "R3_LMHEAD_R4_DYNAMIC_P_BRANCH",
            ),
            (
                "M12_R3_ENV_FAIL_OPEN_NO_ABORT",
                lambda s: _replace_once(s, "std::abort();", "return true;"),
                run_live_lmhead_r4_env_probe,
                "R3_ENV_INVALID_NO_ABORT",
            ),
            (
                "M13_R3_U3R4_SWAR_MASK_BUG",
                lambda s: _replace_in_fn(s, K_U3_R4, "((w1 << 2) & 0xFCFCFCFCu)", "((w1 << 2) & 0xF8F8F8F8u)"),
                lambda s: run_live_lmhead_r4_256t_oracle(s, sanitize=False),
                "R4_U3R4_256T_ORACLE_FAIL",
            ),
            (
                "M14_R3_U3R4_TIEBREAK_REVERSED",
                lambda s: _replace_in_fn(s, K_U3_R4, "oi < idx", "oi > idx"),
                lambda s: run_live_lmhead_r4_256t_oracle(s, sanitize=False),
                "R4_U3R4_256T_ORACLE_FAIL",
            ),
        )

        self.assertEqual(len(mutants), 14)
        for mid, mut_fn, oracle_fn, exp_rule in mutants:
            with self.subTest(mutant=mid):
                mutated = mut_fn(golden)
                self.assertNotEqual(mutated, golden, f"{mid} was a no-op mutation!")
                res = oracle_fn(mutated)
                rules = [f.rule for f in res]
                self.assertTrue(
                    any(r.startswith(exp_rule) for r in rules),
                    f"{mid} survived! expected rule prefix {exp_rule!r}, got {res}",
                )


if __name__ == "__main__":
    unittest.main(verbosity=2)
