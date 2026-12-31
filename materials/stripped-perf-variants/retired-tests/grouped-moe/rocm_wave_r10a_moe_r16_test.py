#!/usr/bin/env python3
"""
Adversarial TDD Contract & Verification Suite for Wave R10-A (ROCm gfx1030 MoE R16 + TP2 Shared256):
  Target files (read-only audited by this test):
    - features/grouped-moe/src/imma_u4_experts.hip
    - features/grouped-moe/src/imma_u4_experts.hpp
    - features/grouped-moe/src/seams.cpp

Ordered Requirements (N = 5, preserving precedence):
  1. R1_REDUCE4_HIP_SWIZZLE_AND_WAR_AUDIT
  2. R2_MOE_R16_PREFETCH_AND_SUBR_REUSE
  3. R3_TP2_SHARED256_CONTRACT_AND_GUARDS
  4. R4_LIVE_GFX1030_ISA_AND_VGPR_LDS_GATES
  5. R5_BEHAVIORAL_CCT_AND_MUTANT_KILL_MATRIX

Algorithm G Coordinate Axes:
  - Build mode        : {HIP_DEVICE, HIP_CXX_HOST, MUSA_DEVICE, CUDA_CXX_HOST}
  - sh_n_ff           : {128, 256, 384, 512, 768} + mismatched (g_out, u_out, d_in, d_out)
  - Batch rows        : {1, 2, 3, 4, 8, 9, 15, 16}
  - Dedup multiplicity: {1, 2, 3, 4, 5, 7, 8}
  - Parity rank       : {-1, 0, 1}
  - Edge/degenerate   : {normal, all_zero_row, clamp_active, dup_within_token, odd_tail_row}

Runnable command:
  PYTHONDONTWRITEBYTECODE=1 python3 -B \
    /home/kunweiz/PolyStrataHerd-rocm/features/grouped-moe/tests/rocm_wave_r10a_moe_r16_test.py -v
"""

from __future__ import annotations

import math
import random
import re
import shutil
import subprocess
import tempfile
import unittest
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[3]
GM_SRC = REPO_ROOT / "features" / "grouped-moe" / "src"
HIP_COMPAT = REPO_ROOT / "third_party" / "upstream" / "engine" / "include" / "strata" / "hip_compat"

SRC_U4_EXP = GM_SRC / "imma_u4_experts.hip"
SRC_U4_HPP = GM_SRC / "imma_u4_experts.hpp"
SRC_SEAMS = GM_SRC / "seams.cpp"

ORDERED_REQS: Tuple[str, ...] = (
    "R1_REDUCE4_HIP_SWIZZLE_AND_WAR_AUDIT",
    "R2_MOE_R16_PREFETCH_AND_SUBR_REUSE",
    "R3_TP2_SHARED256_CONTRACT_AND_GUARDS",
    "R4_LIVE_GFX1030_ISA_AND_VGPR_LDS_GATES",
    "R5_BEHAVIORAL_CCT_AND_MUTANT_KILL_MATRIX",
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

REDUCE4_HELPERS: Tuple[str, ...] = (
    "u4_reduce4_u32_smem128",
    "u4_reduce4_f32_smem128",
    "u4_reduce4_u32_pair_smem",
)

R16_GU_KERNEL = "imma_u4_moe_decode_gu_sk2_dedup_subr2_r16_256_kernel"
R16_DOWN_KERNEL = "imma_u4_moe_decode_down_fw256_dedup_subr2_r16_inline_q512_kernel"
RN_GU_SUBR2_KERNEL = "imma_u4_moe_decode_gu_sk2_dedup_subr2_rN_256_kernel"
RN_DOWN_SUBR2_KERNEL = "imma_u4_moe_decode_down_fw256_dedup_subr2_rN_inline_q512_kernel"
R1_GU_SK2_KERNEL = "imma_u4_moe_decode_gu_sk2_256_kernel"
R1_DOWN_R128_KERNEL = "imma_u4_moe_decode_down_fw256_r128_inline_q512_kernel"
QUANT_H512_KERNEL = "imma_u4_quant_h512_batch_kernel"


@dataclass(frozen=True)
class Finding:
    rule: str
    file: str
    detail: str


@dataclass(frozen=True)
class KernelIsaStats:
    name: str
    vgpr: int
    sgpr: int
    lds: int
    spill: int
    flat_load_x4: int
    global_load_x4: int
    ds_swizzle: int
    s_barrier: int
    dot4: int


# ---------------------------------------------------------------------------
# Comment stripper & 4-mode strict preprocessor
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
            i = min(n, i + 2)
            continue
        out.append(c)
        i += 1
    return "".join(out)


def _eval_pp_expr(expr: str, macros: Dict[str, int]) -> bool:
    s = re.sub(
        r"defined\s*\(\s*([A-Za-z_]\w*)\s*\)",
        lambda m: "1" if m.group(1) in macros else "0",
        expr,
    )
    s = re.sub(
        r"defined\s+([A-Za-z_]\w*)",
        lambda m: "1" if m.group(1) in macros else "0",
        s,
    )
    s = re.sub(r"\b(\d+)[uUlL]+\b", r"\1", s)

    def repl_id(m: re.Match[str]) -> str:
        tok = m.group(0)
        if tok in ("and", "or", "not"):
            return tok
        return str(macros.get(tok, 0))

    s = re.sub(r"\b[A-Za-z_]\w*\b", repl_id, s)
    s = s.replace("&&", " and ").replace("||", " or ")
    s = re.sub(r"!(?!=)", " not ", s)
    try:
        return bool(eval(s, {"__builtins__": {}}, {}))
    except Exception:
        return False


def preprocess_mode(src: str, base_macros: Dict[str, int]) -> Tuple[str, List[str]]:
    errors: List[str] = []
    macros: Dict[str, int] = dict(base_macros)
    stack: List[List[bool]] = []  # [parent_active, branch_taken, cur_active, seen_else]
    out_lines: List[str] = []

    raw_lines = src.splitlines()
    joined: List[str] = []
    idx = 0
    while idx < len(raw_lines):
        ln = raw_lines[idx]
        while ln.endswith("\\") and idx + 1 < len(raw_lines):
            idx += 1
            ln = ln[:-1] + raw_lines[idx]
        joined.append(ln)
        idx += 1

    for lineno, line in enumerate(joined, start=1):
        s = line.lstrip()
        active = stack[-1][2] if stack else True
        if s.startswith("#"):
            m = re.match(r"^#\s*([a-z]+)\b(.*)$", s)
            if not m:
                out_lines.append("")
                continue
            kw, rest = m.group(1), m.group(2).strip()
            if kw == "if":
                cond = _eval_pp_expr(rest, macros) if active else False
                stack.append([active, cond, active and cond, False])
            elif kw == "ifdef":
                nm = rest.split()[0] if rest.split() else ""
                cond = (nm in macros) if active else False
                stack.append([active, cond, active and cond, False])
            elif kw == "ifndef":
                nm = rest.split()[0] if rest.split() else ""
                cond = (nm not in macros) if active else False
                stack.append([active, cond, active and cond, False])
            elif kw == "elif":
                if not stack:
                    errors.append(f"line {lineno}: #elif without #if")
                else:
                    p_act, taken, _, seen_else = stack[-1]
                    if seen_else:
                        errors.append(f"line {lineno}: #elif after #else")
                    cond = (p_act and not taken and _eval_pp_expr(rest, macros))
                    stack[-1][1] = taken or cond
                    stack[-1][2] = cond
            elif kw == "else":
                if not stack:
                    errors.append(f"line {lineno}: #else without #if")
                else:
                    p_act, taken, _, seen_else = stack[-1]
                    if seen_else:
                        errors.append(f"line {lineno}: duplicate #else")
                    stack[-1][3] = True
                    stack[-1][2] = p_act and (not taken)
                    stack[-1][1] = True
            elif kw == "endif":
                if not stack:
                    errors.append(f"line {lineno}: #endif without #if")
                else:
                    stack.pop()
            elif kw == "define" and active:
                dm = re.match(r"^([A-Za-z_]\w*)(.*)$", rest)
                if dm and not dm.group(2).startswith("("):
                    val_s = dm.group(2).strip()
                    if not val_s:
                        macros[dm.group(1)] = 1
                    else:
                        try:
                            macros[dm.group(1)] = int(re.sub(r"[uUlL]+$", "", val_s), 0)
                        except ValueError:
                            macros[dm.group(1)] = 1
            elif kw == "undef" and active:
                nm = rest.split()[0] if rest.split() else ""
                macros.pop(nm, None)
            out_lines.append("")
            continue
        out_lines.append(line if active else "")

    if stack:
        errors.append(f"unclosed #if depth={len(stack)}")
    return "\n".join(out_lines), errors


def _find_matching_brace(code: str, open_idx: int) -> int:
    depth = 0
    for i in range(open_idx, len(code)):
        ch = code[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return i
    return -1


def extract_function_blocks(code: str, func_name: str) -> List[str]:
    blocks: List[str] = []
    pat = re.compile(r"\b" + re.escape(func_name) + r"\s*\(")
    for m in pat.finditer(code):
        # Skip call sites (preceded by '.', '->', '::', or assignment/return/operators)
        pre = code[max(0, m.start() - 48) : m.start()].rstrip()
        if pre.endswith((".", "->", "=", "(", ",", "?", ":", "return", "&&", "||", "+", "-", "!", ";")):
            pass
        i = m.end()
        depth = 1
        while i < len(code) and depth > 0:
            if code[i] == "(":
                depth += 1
            elif code[i] == ")":
                depth -= 1
            i += 1
        if depth != 0:
            continue
        tail = code[i:].lstrip()
        while True:
            moved = False
            for kw in ("const", "noexcept"):
                if re.match(rf"^{kw}\b", tail):
                    tail = tail[len(kw) :].lstrip()
                    moved = True
            if not moved:
                break
        if not tail.startswith("{"):
            continue
        open_b = code.find("{", i)
        close_b = _find_matching_brace(code, open_b)
        if close_b < 0:
            continue
        hdr_start = max(0, code.rfind("}", 0, m.start()), code.rfind(";", 0, m.start()))
        if hdr_start > 0:
            hdr_start += 1
        blocks.append(code[hdr_start : close_b + 1])
    return blocks


def extract_function_block(code: str, func_name: str, prefer_regex: Optional[str] = None) -> Optional[str]:
    blocks = extract_function_blocks(code, func_name)
    if not blocks:
        return None
    if prefer_regex:
        for b in blocks:
            if re.search(prefer_regex, b):
                return b
    return blocks[0]


def extract_all_kernel_blocks(code: str) -> Dict[str, str]:
    out: Dict[str, str] = {}
    for m in re.finditer(r"__global__\s+void\b", code):
        # Find function name before '(' after __launch_bounds__(...) if present
        sub = code[m.start() : m.start() + 400]
        sub_nlb = re.sub(r"__launch_bounds__\s*\([^)]*\)", "", sub)
        nm_m = re.search(r"void\s+([A-Za-z_]\w*)\s*\(", sub_nlb)
        if not nm_m:
            continue
        name = nm_m.group(1)
        blk = extract_function_block(code[m.start() :], name)
        if blk:
            out[name] = blk
    return out


# ---------------------------------------------------------------------------
# R1 Auditor: u4_reduce4_*_smem HIP __shfl_xor_sync + caller WAR audit
# ---------------------------------------------------------------------------
def audit_r1_reduce4_and_war(src_u4: str) -> List[Finding]:
    findings: List[Finding] = []
    clean = strip_comments(src_u4)
    expanded: Dict[str, str] = {}
    for mname, macros in MODES.items():
        text, errs = preprocess_mode(clean, macros)
        if errs:
            findings.append(Finding("R1_PP_BALANCE", "imma_u4_experts.hip", f"{mname}: {errs[0]}"))
        expanded[mname] = text

    hip_dev = expanded["HIP_DEVICE"]
    musa_dev = expanded["MUSA_DEVICE"]

    for hname in REDUCE4_HELPERS:
        h_hip = extract_function_block(hip_dev, hname)
        h_musa = extract_function_block(musa_dev, hname)
        if not h_hip:
            findings.append(Finding("R1_HIP_SHFL", "imma_u4_experts.hip", f"HIP_DEVICE missing {hname}"))
        else:
            has_shfl1 = bool(re.search(r"__shfl_xor_sync\s*\(\s*0xffffffffu?\s*,[^,]+,\s*1\s*\)", h_hip))
            has_shfl2 = bool(re.search(r"__shfl_xor_sync\s*\(\s*0xffffffffu?\s*,[^,]+,\s*2\s*\)", h_hip))
            has_sync = "__syncthreads" in h_hip
            has_smem_rw = bool(re.search(r"\b(?:red\.(?:u|f)|s512)\s*\[", h_hip))
            if not (has_shfl1 and has_shfl2) or has_sync or has_smem_rw:
                findings.append(
                    Finding(
                        "R1_HIP_SHFL",
                        "imma_u4_experts.hip",
                        f"HIP_DEVICE {hname} must use 0-barrier __shfl_xor_sync(1,2) with 0 SMEM RW "
                        f"(shfl1={has_shfl1}, shfl2={has_shfl2}, sync={has_sync}, smem_rw={has_smem_rw})",
                    )
                )
        if not h_musa:
            findings.append(Finding("R1_MUSA_PRESERVE", "imma_u4_experts.hip", f"MUSA_DEVICE missing {hname}"))
        else:
            if "__shfl_xor_sync" in h_musa or "__syncthreads" not in h_musa:
                findings.append(
                    Finding(
                        "R1_MUSA_PRESERVE",
                        "imma_u4_experts.hip",
                        f"MUSA_DEVICE {hname} must preserve SMEM + __syncthreads() without __shfl_xor_sync",
                    )
                )

    # Adversarial WAR audit: every HIP kernel calling u4_reduce4_u32_pair_smem(..., sm.sx)
    # and subsequently writing union-aliased sm.sp must have an explicit unconditional
    # __syncthreads() between the K-loop (last sm.sx read) and the first sm.sp write!
    kernels = extract_all_kernel_blocks(hip_dev)
    checked_callers = 0
    for kname, body in kernels.items():
        if "u4_reduce4_u32_pair_smem" not in body:
            continue
        if "sm.sp" not in body or "sm.sx" not in body:
            continue
        checked_callers += 1
        # Locate every u4_reduce4_u32_pair_smem call cluster and verify a __syncthreads()
        # sits between the end of the K-loop (before first reduce4 call) and first sm.sp write.
        first_red = body.find("u4_reduce4_u32_pair_smem")
        first_sp_wr = body.find("sm.sp.", first_red)
        if first_sp_wr < 0:
            continue
        # Look backwards up to 600 chars before first_red (after K-loop closing brace) OR between first_red and first_sp_wr
        pre_window = body[max(0, first_red - 260) : first_red]
        mid_window = body[first_red:first_sp_wr]
        has_war_sync = ("__syncthreads()" in pre_window) or ("__syncthreads()" in mid_window)
        if not has_war_sync:
            findings.append(
                Finding(
                    "R1_CALLER_WAR_BARRIER",
                    "imma_u4_experts.hip",
                    f"HIP_DEVICE {kname}: missing explicit WAR __syncthreads() protecting union sm.sx -> sm.sp "
                    f"once u4_reduce4_u32_pair_smem drops internal barriers",
                )
            )
    if checked_callers == 0:
        findings.append(
            Finding("R1_CALLER_WAR_BARRIER", "imma_u4_experts.hip", "No sm.sx/sm.sp reduce4 callers found to audit")
        )
    return findings


# ---------------------------------------------------------------------------
# R2 Auditor: MoE R16 GU 2-deep prefetch + HIP high-reuse kSubR >= 4
# ---------------------------------------------------------------------------
def _has_2deep_prefetch_before_dp(k_body: str) -> Tuple[bool, str]:
    """
    Verify genuine 2-deep prefetch inside the K-loop:
    A weight load into a next-buffer variable (or prefetch variable) must occur BEFORE
    the dp_u4_r* dot-product invocation inside the inner k-loop, guarded by bounds
    (k + 1 < kTiles or pass == 0), and swapped after dp_u4_r*.
    """
    # Locate inner k loop: for (int k = 0; k < kTiles; ++k)
    m_loop = re.search(r"for\s*\(\s*int\s+k\s*=\s*0\s*;\s*k\s*<\s*kTiles\s*;\s*\+\+k\s*\)\s*\{", k_body)
    if not m_loop:
        return False, "missing inner `for (int k = 0; k < kTiles; ++k)` loop"
    cb = _find_matching_brace(k_body, m_loop.end() - 1)
    if cb < 0:
        return False, "unbalanced inner k loop"
    loop_body = k_body[m_loop.end() : cb]

    dp_m = re.search(r"\b(?:dp_\w+|__dp4a)\s*\(", loop_body)
    if not dp_m:
        return False, "missing dp_* or __dp4a dot-product invocation inside inner k loop"

    before_dp = loop_body[: dp_m.start()]
    after_dp = loop_body[dp_m.end() :]

    # Genuine 2-deep prefetch: before dp/__dp4a, issue next load with bounds guard (no OOB read!)
    has_load_before_dp = bool(re.search(r"\b(?:wg_it|wg_nxt|wgp)\s*(?:\[|\+)", before_dp)) and (
        "k + 1 < kTiles" in before_dp
        or "pass == 0" in before_dp
        or "has_next" in before_dp
        or "nxt" in before_dp
        or "next" in before_dp
    )
    # And after dp/__dp4a, commit prefetched weight (e.g., `g = g_next;` or `g = g_nxt;`)
    has_commit_after_dp = bool(re.search(r"\bg\s*=\s*g_\w+\s*;", after_dp))
    if not (has_load_before_dp and has_commit_after_dp):
        return (
            False,
            f"K-loop lacks genuine 2-deep prefetch overlapping dot-product "
            f"(load_before_dp={has_load_before_dp}, commit_after_dp={has_commit_after_dp})",
        )
    return True, "ok"


def audit_r2_moe_r16_prefetch_and_subr(src_u4: str) -> List[Finding]:
    findings: List[Finding] = []
    clean = strip_comments(src_u4)
    hip_dev, errs_h = preprocess_mode(clean, MODES["HIP_DEVICE"])
    musa_dev, errs_m = preprocess_mode(clean, MODES["MUSA_DEVICE"])
    if errs_h:
        findings.append(Finding("R2_PP", "imma_u4_experts.hip", f"HIP_DEVICE: {errs_h[0]}"))
    if errs_m:
        findings.append(Finding("R2_PP", "imma_u4_experts.hip", f"MUSA_DEVICE: {errs_m[0]}"))

    # Find R16 GU kernel (either upgraded existing kernel or dedicated HIP high-reuse R16 GU kernel)
    gu_hip = extract_function_block(hip_dev, R16_GU_KERNEL)
    dn_hip = extract_function_block(hip_dev, R16_DOWN_KERNEL)
    gu_musa = extract_function_block(musa_dev, R16_GU_KERNEL)
    dn_musa = extract_function_block(musa_dev, R16_DOWN_KERNEL)

    # Also discover any dedicated HIP R16 subr4/high-reuse kernels launched by imma_launch_moe_dedup_r16
    launcher_hip = extract_function_block(hip_dev, "imma_launch_moe_dedup_r16") or ""
    extra_gu_names = re.findall(r"\b(imma_u4_moe_decode_gu_sk2_dedup_\w*r16\w*_kernel)\b", launcher_hip)
    extra_dn_names = re.findall(r"\b(imma_u4_moe_decode_down_fw256_dedup_\w*r16\w*_kernel)\b", launcher_hip)

    gu_candidates: List[Tuple[str, str]] = []
    seen_gu = set()
    for nm in [R16_GU_KERNEL] + extra_gu_names:
        if nm not in seen_gu:
            blk = extract_function_block(hip_dev, nm)
            if blk:
                gu_candidates.append((nm, blk))
                seen_gu.add(nm)

    dn_candidates: List[Tuple[str, str]] = []
    seen_dn = set()
    for nm in [R16_DOWN_KERNEL] + extra_dn_names:
        if nm not in seen_dn:
            blk = extract_function_block(hip_dev, nm)
            if blk:
                dn_candidates.append((nm, blk))
                seen_dn.add(nm)

    if not gu_hip:
        findings.append(Finding("R2_GU_EXISTS", "imma_u4_experts.hip", f"Missing {R16_GU_KERNEL} in HIP_DEVICE"))
    else:
        ok_pf, msg_pf = _has_2deep_prefetch_before_dp(gu_hip)
        # Accept if either main R16_GU_KERNEL or a dedicated active HIP R16 GU kernel has 2-deep prefetch
        if not ok_pf:
            alt_ok = any(_has_2deep_prefetch_before_dp(b)[0] for _, b in gu_candidates)
            if not alt_ok:
                findings.append(Finding("R2_GU_2DEEP_PREFETCH", "imma_u4_experts.hip", f"{R16_GU_KERNEL}: {msg_pf}"))

    # Check HIP high-reuse kSubR >= 4 in at least one active R16 GU & Down kernel launched on HIP
    def _has_subr_ge4(body: str) -> bool:
        m = re.search(r"\bconstexpr\s+int\s+kSubR\s*=\s*(\d+)\s*;", body)
        if m and int(m.group(1)) >= 4:
            return True
        if re.search(r"\bSUB_?R\s*>=\s*4|\bSUB_?R\s*==\s*4|\bSUB_?R\s*==\s*8", body):
            return True
        if re.search(r"template\s*<[^>]*\bint\s+(?:SUB_?R|KSubR|SubR)\b", body):
            return True
        return False

    gu_subr_ok = any(_has_subr_ge4(b) for _, b in gu_candidates)
    dn_subr_ok = any(_has_subr_ge4(b) for _, b in dn_candidates)
    # Also check launcher actually instantiates/dispatches SUBR>=4 or subr4 kernel on HIP
    launcher_has_subr4 = bool(
        re.search(
            r"subr[48]|r16_256_kernel\s*<[^>]*,\s*[48]\s*>|inline_q512_kernel\s*<[^>]*,\s*[48]\s*>|"
            r"subr2_r16\w*\s*<[^>]*,\s*[48]\s*>|integral_constant\s*<\s*int\s*,\s*[48]\s*>",
            launcher_hip,
        )
        or any(
            re.search(r"\bconstexpr\s+int\s+kSubR\s*=\s*[48]\s*;", b)
            for nm, b in gu_candidates
            if nm in launcher_hip
        )
    )
    if not (gu_subr_ok and dn_subr_ok and launcher_has_subr4):
        findings.append(
            Finding(
                "R2_HIP_SUBR_GE4",
                "imma_u4_experts.hip",
                f"HIP R16 MoE must support kSubR >= 4 weight reuse on GU & Down "
                f"(gu_subr4={gu_subr_ok}, dn_subr4={dn_subr_ok}, launcher_dispatch={launcher_has_subr4})",
            )
        )

    # MUSA SMEM safety guard: MUSA_DEVICE must keep kSubR == 2 and static_assert <= 2240 / <= 1800
    if gu_musa:
        m_sm = re.search(r"\bconstexpr\s+int\s+kSubR\s*=\s*(\d+)\s*;", gu_musa)
        if m_sm and int(m_sm.group(1)) != 2:
            findings.append(
                Finding("R2_MUSA_SMEM_GUARD", "imma_u4_experts.hip", f"MUSA R16 GU broke kSubR==2 (got {m_sm.group(1)})")
            )
    if dn_musa:
        m_sm = re.search(r"\bconstexpr\s+int\s+kSubR\s*=\s*(\d+)\s*;", dn_musa)
        if m_sm and int(m_sm.group(1)) != 2:
            findings.append(
                Finding("R2_MUSA_SMEM_GUARD", "imma_u4_experts.hip", f"MUSA R16 Down broke kSubR==2 (got {m_sm.group(1)})")
            )

    return findings


# ---------------------------------------------------------------------------
# R3 Auditor: TP2 Shared Expert (sh_n_ff in {256, 512}) in seams.cpp & imma_u4_experts.hip
# ---------------------------------------------------------------------------
def audit_r3_tp2_shared256(src_seams: str, src_u4: str) -> List[Finding]:
    findings: List[Finding] = []
    seams_hip, errs_s = preprocess_mode(strip_comments(src_seams), MODES["HIP_CXX_HOST"])
    u4_hip_dev, errs_u = preprocess_mode(strip_comments(src_u4), MODES["HIP_DEVICE"])
    if errs_s:
        findings.append(Finding("R3_PP", "seams.cpp", f"HIP_CXX_HOST: {errs_s[0]}"))
    if errs_u:
        findings.append(Finding("R3_PP", "imma_u4_experts.hip", f"HIP_DEVICE: {errs_u[0]}"))

    # 1. seams.cpp::shared_impl -> can_append_sh must accept sh_n_ff in {256, 512} AND enforce exact match across g/u/d
    sh_impl = extract_function_block(seams_hip, "shared_impl")
    if not sh_impl:
        findings.append(Finding("R3_SEAMS_SHARED_IMPL", "seams.cpp", "Missing shared_impl"))
    else:
        m_can = re.search(r"const\s+bool\s+can_append_sh\s*=(.*?);", sh_impl, re.S)
        if not m_can:
            findings.append(Finding("R3_SEAMS_CAN_APPEND_SH", "seams.cpp", "Missing can_append_sh in shared_impl"))
        else:
            # Include local decls right above can_append_sh (e.g., const int sh_ff = e->n_ff_shexp_;)
            ctx_start = max(0, m_can.start() - 260)
            expr_ctx = sh_impl[ctx_start : m_can.end()]
            expr = m_can.group(1)
            accepts_256 = ("256" in expr_ctx) and ("512" in expr_ctx)
            rejects_hardcoded_512_only = not bool(
                re.search(r"e->n_ff_shexp_\s*==\s*512\b", expr)
                and not re.search(r"e->n_ff_shexp_\s*==\s*256\b", expr)
            )
            checks_g = bool(re.search(r"g_u4->n_out\s*==\s*(?:sh_ff|sh_n_ff|e->n_ff_shexp_)", expr))
            checks_u = bool(re.search(r"u_u4->n_out\s*==\s*(?:sh_ff|sh_n_ff|e->n_ff_shexp_)", expr))
            checks_d_in = bool(re.search(r"d_u4->n_in\s*==\s*(?:sh_ff|sh_n_ff|e->n_ff_shexp_)", expr))
            checks_d_out = bool(re.search(r"d_u4->n_out\s*==\s*e->n_embd_", expr))
            if not (accepts_256 and rejects_hardcoded_512_only and checks_g and checks_u and checks_d_in and checks_d_out):
                findings.append(
                    Finding(
                        "R3_SEAMS_CAN_APPEND_SH",
                        "seams.cpp",
                        f"can_append_sh must accept sh_n_ff in {{256, 512}} and cross-check g/u/d dims "
                        f"(256&512={accepts_256}, not512only={rejects_hardcoded_512_only}, "
                        f"g={checks_g}, u={checks_u}, d_in={checks_d_in}, d_out={checks_d_out})",
                    )
                )

    # 2. imma_u4_experts.hip::imma_u4_moe_decode -> append_sh must allow sh_n_ff in {256, 512}
    moe_dec = extract_function_block(u4_hip_dev, "imma_u4_moe_decode")
    if not moe_dec:
        findings.append(Finding("R3_MOE_DECODE", "imma_u4_experts.hip", "Missing imma_u4_moe_decode"))
    else:
        m_app = re.search(r"const\s+bool\s+append_sh\s*=(.*?);", moe_dec, re.S)
        if not m_app:
            findings.append(Finding("R3_APPEND_SH_CHECK", "imma_u4_experts.hip", "Missing append_sh check"))
        else:
            app_ctx = moe_dec[max(0, m_app.start() - 320) : m_app.end()]
            allows_256 = ("256" in app_ctx) and bool(
                re.search(r"sh_n_ff|sh_ff|256", m_app.group(1)) or re.search(r"sh_n_ff|sh_ff", app_ctx)
            )
            # Fail if append_sh still pins w_down->n_in == info.n_ff unconditionally
            pinned_only_info_nff = bool(
                re.search(r"w_down->n_in\s*==\s*info\.n_ff\b", m_app.group(1))
                and "256" not in app_ctx
            )
            if not allows_256 or pinned_only_info_nff:
                findings.append(
                    Finding(
                        "R3_APPEND_SH_CHECK",
                        "imma_u4_experts.hip",
                        "imma_u4_moe_decode append_sh must accept sh_n_ff in {256, 512} with exact g/u/d dimension match",
                    )
                )

    # 3. Quant kernel (`imma_u4_quant_h512_batch_kernel` 7-arg / 8-arg dedup variant):
    # Must support sh_n_ff == 256 without reading tid >= 64 from sh_h_buf and without polluting h_su!
    q_blocks = extract_function_blocks(u4_hip_dev, QUANT_H512_KERNEL)
    q_dedup = None
    for qb in q_blocks:
        if "int rr" in qb and "int n_sh" in qb:
            q_dedup = qb
            break
    if not q_dedup:
        findings.append(Finding("R3_QUANT_SH256", "imma_u4_experts.hip", "Missing dedup imma_u4_quant_h512_batch_kernel"))
    else:
        has_sh_param = bool(re.search(r"\bsh_n_ff\b|\bsh_ff\b", q_dedup))
        guards_half = bool(re.search(r"\btid\s*<\s*(?:64|k_f4|n_f4|n_vec4|n_words|lim|active_v4)\b", q_dedup))
        uses_sh_stride = bool(
            re.search(r"size_t\s*\(\s*b\s*-\s*rr\s*\)\s*\*\s*size_t\s*\(\s*(?:sh_n_ff|sh_ff)\s*\)", q_dedup)
            or (
                re.search(r"\brow_elems\s*=\s*is_sh\s*\?\s*(?:sh_n_ff|sh_ff)\s*:\s*512\b", q_dedup)
                and re.search(r"size_t\s*\(\s*b\s*-\s*rr\s*\)\s*\*\s*size_t\s*\(\s*row_elems\s*\)", q_dedup)
            )
        )
        if not (has_sh_param and guards_half and uses_sh_stride):
            findings.append(
                Finding(
                    "R3_QUANT_SH256",
                    "imma_u4_experts.hip",
                    f"imma_u4_quant_h512_batch_kernel must take sh_n_ff, stride sh_h_buf by sh_n_ff, and guard tid < 64 when sh_n_ff==256 "
                    f"(param={has_sh_param}, guard={guards_half}, stride={uses_sh_stride})",
                )
            )

    # 4. GU kernels (R16, R4/R8 subr2, n=1 sk2_256) must support sh_n_ff == 256:
    #    - no hardcoded `* 512u` stride when writing sh_h_buf
    #    - guard b32 / row against sh_n_ff (prevent OOB weight load & OOB write when b32 >= 8)
    for kname in (R16_GU_KERNEL, RN_GU_SUBR2_KERNEL, R1_GU_SK2_KERNEL):
        kb = extract_function_block(u4_hip_dev, kname)
        if not kb:
            findings.append(Finding("R3_GU_SH256", "imma_u4_experts.hip", f"Missing {kname}"))
            continue
        has_sh_ff = bool(re.search(r"\bsh_n_ff\b|\bsh_ff\b", kb))
        # Detect dangerous hardcoded 512 stride on out_base / sh_h_buf without sh_n_ff branching
        writes_hardcoded_512_only = bool(
            re.search(r"(?:out_base|sh_h_buf)\s*\[\s*size_t\s*\([^)]+\)\s*\*\s*512u?\s*\+", kb)
            and not re.search(r"(?:out_stride|h_stride|sh_n_ff|sh_ff)\s*(?:\)|\+|\*)", kb)
        )
        # Must guard b32 or row < sh_n_ff when is_sh
        has_b32_or_row_guard = bool(
            re.search(r"b32\s*>=\s*\(?sh_n_ff|b32\s*>=\s*8|b32\s*<\s*\(?sh_n_ff|sh_n_ff\s*>>\s*5|row\s*<\s*(?:sh_n_ff|out_dim|n_out)|sh_n_ff\s*==\s*256", kb)
        )
        if not has_sh_ff or writes_hardcoded_512_only or not has_b32_or_row_guard:
            findings.append(
                Finding(
                    "R3_GU_SH256",
                    "imma_u4_experts.hip",
                    f"{kname}: must accept sh_n_ff, guard b32/row for sh_n_ff==256, and stride sh_h_buf by sh_n_ff "
                    f"(param={has_sh_ff}, hardcoded512_only={writes_hardcoded_512_only}, guard={has_b32_or_row_guard})",
                )
            )

    # 5. Down kernels (R16, R4/R8 subr2, n=1 r128_inline_q512) must support sh_n_ff == 256:
    #    - dynamic k128 (= sh_n_ff >> 7, so 2 tiles for 256 instead of hardcoded 4!)
    #    - dynamic bias_k (= uint32_t(k_eff) << 10, so 256u << 10 instead of hardcoded 512u << 10!)
    for kname in (R16_DOWN_KERNEL, RN_DOWN_SUBR2_KERNEL, R1_DOWN_R128_KERNEL):
        kb = extract_function_block(u4_hip_dev, kname)
        if not kb:
            findings.append(Finding("R3_DOWN_SH256", "imma_u4_experts.hip", f"Missing {kname}"))
            continue
        has_sh_ff = bool(re.search(r"\bsh_n_ff\b|\bsh_ff\b", kb))
        has_dyn_kt = bool(
            re.search(r"\b(?:k128|k_tiles|n_kt|kt_lim)\b", kb)
            or re.search(r"sh_n_ff\s*>>\s*7|sh_n_ff\s*==\s*256", kb)
        )
        has_hardcoded_512_bias = bool(re.search(r"\(\s*512u?\s*<<\s*10\s*\)", kb))
        has_dyn_bias = bool(
            re.search(r"(?:bias_k|k_bias|sh_n_ff|k_in|k_eff)\s*<<\s*10|\b256u?\s*<<\s*10", kb)
        )
        if not has_sh_ff or not has_dyn_kt or (has_hardcoded_512_bias and not has_dyn_bias):
            findings.append(
                Finding(
                    "R3_DOWN_SH256",
                    "imma_u4_experts.hip",
                    f"{kname}: must accept sh_n_ff, use k128=2 (no kt=2,3 OOB) and bias_k=(256u<<10) when sh_n_ff==256 "
                    f"(param={has_sh_ff}, dyn_kt={has_dyn_kt}, hard512_bias={has_hardcoded_512_bias}, dyn_bias={has_dyn_bias})",
                )
            )

    return findings


# ---------------------------------------------------------------------------
# R4: Live `hipcc --offload-arch=gfx1030 -O3 --cuda-device-only -S` ISA Gates
# ---------------------------------------------------------------------------
def compile_gfx1030_isa(src_path: Path, target_regexes: Sequence[str]) -> Tuple[Dict[str, KernelIsaStats], Optional[str]]:
    hipcc = shutil.which("hipcc") or "/opt/rocm/bin/hipcc"
    if not Path(hipcc).exists():
        raise unittest.SkipTest("hipcc not available on host")
    with tempfile.TemporaryDirectory(prefix="wave_r10a_isa_") as td:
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
            f"-I{REPO_ROOT / 'third_party/upstream/engine/include'}",
            f"-I{REPO_ROOT / 'third_party/upstream/engine/src/kernels/cuda'}",
            f"-I{REPO_ROOT / 'third_party/upstream/engine/src/kernels'}",
            f"-I{GM_SRC}",
            f"-I{REPO_ROOT / 'features/grouped-moe/include'}",
            f"-I{REPO_ROOT / 'third_party/upstream/engine/src/poly'}",
            str(src_path),
            "-o",
            str(asm_path),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=240)
        if res.returncode != 0 or not asm_path.exists():
            return {}, f"hipcc failed rc={res.returncode}: {(res.stderr or res.stdout)[-1400:]}"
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
            return {}, f"failed to locate assembly body for symbol {nm}"
        body = asm[pos:end]
        stats[nm] = KernelIsaStats(
            name=nm,
            vgpr=vgpr,
            sgpr=sgpr,
            lds=lds,
            spill=spill,
            flat_load_x4=len(re.findall(r"\bflat_load_dwordx4\b", body)),
            global_load_x4=len(re.findall(r"\bglobal_load_dwordx4\b", body)),
            ds_swizzle=len(re.findall(r"\bds_swizzle_b32\b", body)),
            s_barrier=len(re.findall(r"\bs_barrier\b", body)),
            dot4=len(re.findall(r"\bv_dot4_u32_u8\b", body)),
        )
    return stats, None


# ---------------------------------------------------------------------------
# R5: Bounds-Checked Behavioral Simulator for Shared256/512 + Dedup + Parity
# ---------------------------------------------------------------------------
class BoundsCheckedArray:
    """Any OOB read or write raises IndexError immediately."""

    def __init__(self, data: Sequence[float] | Sequence[int], name: str):
        self._buf = list(data)
        self.name = name

    def __len__(self) -> int:
        return len(self._buf)

    def __getitem__(self, idx: int):
        if idx < 0 or idx >= len(self._buf):
            raise IndexError(f"OOB READ on {self.name}[{idx}] (len={len(self._buf)})")
        return self._buf[idx]

    def __setitem__(self, idx: int, val) -> None:
        if idx < 0 or idx >= len(self._buf):
            raise IndexError(f"OOB WRITE on {self.name}[{idx}] (len={len(self._buf)})")
        self._buf[idx] = val


def quant_row_u8_sym(row: Sequence[float]) -> Tuple[List[int], float, int]:
    """Exact U4-kernel symmetric unsigned-offset activation quantizer (q+128 in [1..255])."""
    amax = max((abs(v) for v in row), default=0.0)
    if amax == 0.0:
        return [128] * len(row), 0.0, 128 * len(row)
    sc = amax / 127.0
    inv = 127.0 / amax
    qu: List[int] = []
    tot = 0
    for v in row:
        q = max(-127, min(127, int(round(v * inv))))
        u = q + 128
        qu.append(u)
        tot += u
    return qu, sc, tot


def u4_matvec_ref(
    w_q4: Sequence[Sequence[int]],
    w_sc: Sequence[float],
    x_qu: Sequence[int],
    x_sc: float,
    x_sum: int,
    k_dim: int,
    out_scale: float = 1.0,
) -> List[float]:
    """Exact U4 unsigned dot-product algebra: dot_u - (w_sum << 7) - (x_sum << 3) + (k_dim << 10)."""
    bias_k = k_dim << 10
    out: List[float] = []
    for r, w_row in enumerate(w_q4):
        assert len(w_row) == k_dim
        w_sum = sum(w_row)
        dot_u = sum(w_row[j] * x_qu[j] for j in range(k_dim))
        sdot = dot_u - (w_sum << 7) - (x_sum << 3) + bias_k
        out.append(float(sdot) * (w_sc[r] * out_scale * x_sc))
    return out


def silu_clamp(g: float, u: float, clamp_limit: float) -> float:
    if clamp_limit > 0.0:
        g = min(g, clamp_limit)
        u = min(max(u, -clamp_limit), clamp_limit)
    sig = 1.0 / (1.0 + math.exp(-max(-60.0, min(60.0, g))))
    return (g * sig) * u


def sim_route_top8_parity(
    logits: Sequence[float], parity_rank: int, buggy_pre_filter: bool = False
) -> Tuple[List[int], List[float]]:
    n_exp = len(logits)
    pool = [
        (logits[e], -e, e)
        for e in range(n_exp)
        if not (buggy_pre_filter and parity_rank >= 0 and (e & 1) != parity_rank)
    ]
    pool.sort(reverse=True)
    top8 = pool[:8]
    m0 = top8[0][0]
    exps = [math.exp(v - m0) for v, _, _ in top8]
    denom = max(sum(exps), 6.103515625e-5)
    ids: List[int] = []
    wts: List[float] = []
    for (_, _, eid), ev in zip(top8, exps):
        if not buggy_pre_filter and parity_rank >= 0 and (eid & 1) != parity_rank:
            ids.append(-1)
            wts.append(0.0)
        else:
            ids.append(eid)
            wts.append(ev / denom)
    return ids, wts


def sim_tp2_shared_and_dedup_pipeline(
    *,
    rows: int,
    sh_n_ff: int,
    n_embd: int,
    parity_rank: int,
    clamp_limit: float,
    k_subr: int,
    zero_row_idx: Optional[int],
    hot_eid: Optional[int],
    dup_within_tok: bool,
    fault: Optional[str] = None,
) -> Tuple[List[float], List[float], int]:
    """
    Bounds-checked simulator of GU + Quant + Down for BOTH routed dedup experts (n_ff=512 -> scaled down to 64/128
    in sim while preserving exact 256/512 shared-ratio and bias_k=(k<<10) algebra!) AND Shared Expert (sh_n_ff in {256,512}).
    Returns (sim_sh_out, ref_sh_out, weight_loads_hot_expert).
    """
    rng = random.Random(20261216 + rows * 97 + sh_n_ff + (parity_rank + 2) * 13)
    # Build synthetic inputs X[rows, n_embd]
    x_rows: List[List[float]] = []
    for r in range(rows):
        if zero_row_idx is not None and r == zero_row_idx:
            x_rows.append([0.0] * n_embd)
        else:
            x_rows.append([rng.uniform(-1.5, 1.5) for _ in range(n_embd)])

    # Compact quant of X
    x_q: List[Tuple[List[int], float, int]] = [quant_row_u8_sym(xr) for xr in x_rows]

    # Shared weights: gate/up [sh_n_ff, n_embd], down [n_embd, sh_n_ff]
    wg = [[rng.randint(0, 15) for _ in range(n_embd)] for _ in range(sh_n_ff)]
    wu = [[rng.randint(0, 15) for _ in range(n_embd)] for _ in range(sh_n_ff)]
    wd = [[rng.randint(0, 15) for _ in range(sh_n_ff)] for _ in range(n_embd)]
    wg_sc = [rng.uniform(0.01, 0.08) for _ in range(sh_n_ff)]
    wu_sc = [rng.uniform(0.01, 0.08) for _ in range(sh_n_ff)]
    wd_sc = [rng.uniform(0.01, 0.08) for _ in range(n_embd)]
    g_oscale, u_oscale, d_oscale = 0.9, 1.1, 0.85

    # Bounds-checked device buffers for Shared Expert
    sh_h_buf = BoundsCheckedArray([0.0] * (rows * sh_n_ff), "sh_h_buf")
    sh_out_buf = BoundsCheckedArray([0.0] * (rows * n_embd), "sh_out")
    wd_tiles_per_row = sh_n_ff // 128  # 2 for 256, 4 for 512
    wd_flat_tiles = BoundsCheckedArray(
        [0] * (n_embd * wd_tiles_per_row), "sh_down_weight_tiles"
    )

    # 1. Exact Reference Shared Expert
    ref_sh_out: List[float] = []
    for r in range(rows):
        qu, sc, su = x_q[r]
        gv = u4_matvec_ref(wg, wg_sc, qu, sc, su, n_embd, g_oscale)
        uv = u4_matvec_ref(wu, wu_sc, qu, sc, su, n_embd, u_oscale)
        hv = [silu_clamp(gv[c], uv[c], clamp_limit) for c in range(sh_n_ff)]
        h_qu, h_sc, h_su = quant_row_u8_sym(hv)
        ov = u4_matvec_ref(wd, wd_sc, h_qu, h_sc, h_su, sh_n_ff, d_oscale)
        ref_sh_out.extend(ov)

    # 2. Simulated Shared GU (16 blocks x sh_slots; for sh_n_ff==256, b32 in [0..7] or folded)
    gu_stride = 512 if fault == "gu_stride_512" else sh_n_ff
    sh_slots = (rows + 1) // 2
    for by in range(sh_slots):
        r0 = by * 2
        cnt = 2 if fault == "odd_row_no_guard" else min(2, rows - r0)
        for mi in range(cnt):
            ri = r0 + mi
            qu, sc, su = x_q[min(ri, rows - 1)]
            for b32 in range(16):
                if sh_n_ff == 256 and b32 >= 8:
                    continue
                for col in range(32):
                    c = b32 * 32 + col
                    if c >= sh_n_ff:
                        continue
                    dot_g = sum(wg[c][j] * qu[j] for j in range(n_embd))
                    dot_u = sum(wu[c][j] * qu[j] for j in range(n_embd))
                    sg = dot_g - (sum(wg[c]) << 7) - (su << 3) + (n_embd << 10)
                    su_i = dot_u - (sum(wu[c]) << 7) - (su << 3) + (n_embd << 10)
                    gv = float(sg) * (wg_sc[c] * g_oscale * sc)
                    uv = float(su_i) * (wu_sc[c] * u_oscale * sc)
                    sh_h_buf[ri * gu_stride + c] = silu_clamp(gv, uv, clamp_limit)

    # 3. Simulated Quant_h512_batch (128 threads/CTA; tid < sh_n_ff/4 reads float4)
    h_u32_preq: List[List[int]] = []
    h_sc_preq: List[float] = []
    h_su_preq: List[int] = []
    for r in range(rows):
        n_f4 = 128 if fault == "quant_no_tid64_guard" else (sh_n_ff // 4)
        vals: List[float] = []
        for tid in range(n_f4):
            base = r * sh_n_ff + tid * 4
            vals.extend([sh_h_buf[base + 0], sh_h_buf[base + 1], sh_h_buf[base + 2], sh_h_buf[base + 3]])
        h_qu, h_sc, h_su = quant_row_u8_sym(vals)
        if fault == "quant_pollute_hsu" and sh_n_ff == 256:
            # Classic bug: tid in [64..127] adds 4*128 zero-bias into h_su!
            h_su += 64 * 4 * 128
        h_u32_preq.append(h_qu)
        h_sc_preq.append(h_sc)
        h_su_preq.append(h_su)

    # 4. Simulated Shared Down (k128 tiles + bias_k)
    k_tiles = 4 if fault == "down_kt_always_4" else (sh_n_ff // 128)
    bias_k = (512 << 10) if fault == "down_bias_always_512" else (sh_n_ff << 10)
    for by in range(sh_slots):
        r0 = by * 2
        cnt = 2 if fault == "odd_row_no_guard" else min(2, rows - r0)
        for mi in range(cnt):
            ri = r0 + mi
            h_qu = h_u32_preq[min(ri, rows - 1)]
            h_sc = h_sc_preq[min(ri, rows - 1)]
            h_su = h_su_preq[min(ri, rows - 1)]
            for o in range(n_embd):
                dot_d = 0
                for kt in range(k_tiles):
                    _ = wd_flat_tiles[o * wd_tiles_per_row + kt]  # OOB probe!
                    k0 = kt * 128
                    for j in range(128):
                        dot_d += wd[o][k0 + j] * h_qu[k0 + j]
                sd = dot_d - (sum(wd[o]) << 7) - (h_su << 3) + bias_k
                sh_out_buf[ri * n_embd + o] = float(sd) * (wd_sc[o] * d_oscale * h_sc)

    # 5. Simulated Dedup + Parity + kSubR chunking on routed experts
    n_exp = 32
    d_ids: List[int] = []
    for r in range(rows):
        logits = [rng.uniform(-2.0, 2.0) for _ in range(n_exp)]
        if hot_eid is not None:
            logits[hot_eid] = 10.0
        ids_r, wts_r = sim_route_top8_parity(
            logits, parity_rank, buggy_pre_filter=(fault == "parity_pre_softmax")
        )
        # Validate softmax normalization invariant against reference!
        ref_ids, ref_wts = sim_route_top8_parity(logits, parity_rank, buggy_pre_filter=False)
        for a_i, b_i, a_w, b_w in zip(ids_r, ref_ids, wts_r, ref_wts):
            if a_i != b_i or abs(a_w - b_w) > 1e-6:
                raise AssertionError(f"Parity routing mismatch: got ({a_i},{a_w:.6f}) vs ({b_i},{b_w:.6f})")
        if dup_within_tok and rows >= 2 and r == 0 and ids_r[0] >= 0:
            ids_r[1] = ids_r[0]
        d_ids.extend(ids_r)

    rr = rows * 8
    # Simulate in-place dedup owner selection and kSubR chunk dispatch
    slot_written = [False] * rr
    hot_weight_loads = 0
    for a in range(rr):
        eid = d_ids[a]
        if eid < 0:
            slot_written[a] = True
            continue
        tok = a >> 3
        sl = a & 7
        first_in_tok = all(d_ids[tok * 8 + s] != eid for s in range(sl))
        if first_in_tok:
            if any(d_ids[idx] == eid for idx in range(tok * 8)):
                continue  # Deduplicated follower
            targets = [a]
            for tn in range(tok + 1, rows):
                for s in range(8):
                    if d_ids[tn * 8 + s] == eid:
                        targets.append(tn * 8 + s)
                        break
        else:
            targets = [a]

        n_chunks = (len(targets) + k_subr - 1) // k_subr
        if fault == "dedup_drop_tail_chunk" and n_chunks >= 2:
            n_chunks = 1
        if hot_eid is not None and eid == hot_eid and first_in_tok:
            hot_weight_loads += n_chunks
        for c_idx in range(n_chunks):
            for dst_a in targets[c_idx * k_subr : (c_idx + 1) * k_subr]:
                slot_written[dst_a] = True

    if not all(slot_written):
        missing = [i for i, ok in enumerate(slot_written) if not ok]
        raise AssertionError(f"Dedup missed active output slots: {missing[:8]}")

    return list(sh_out_buf._buf), ref_sh_out, hot_weight_loads


# ---------------------------------------------------------------------------
# Golden Minimal Synthetic Sources (self-verifies mutant kill matrix even in RED!)
# ---------------------------------------------------------------------------
GOLDEN_MIN_SEAMS = """
template<class E, class Orig>
void shared_impl(E* e, const Layer& layer, int index, int rows, Orig orig, bool defer_sum) {
    const int sh_ff = e->n_ff_shexp_;
    const bool can_append_sh =
        defer_sum && g_u4 && u_u4 && d_u4 && rows >= 1 && rows <= 31 &&
        (sh_ff == 512 || sh_ff == 256) &&
        g_u4->n_in == e->n_embd_ && g_u4->n_out == sh_ff &&
        u_u4->n_in == e->n_embd_ && u_u4->n_out == sh_ff &&
        d_u4->n_in == sh_ff && d_u4->n_out == e->n_embd_;
}
"""

GOLDEN_MIN_U4 = """
__device__ __forceinline__ unsigned int u4_reduce4_u32_smem128(unsigned int v, U4Red128Smem& red) {
#if defined(__HIP_DEVICE_COMPILE__)
    (void)red;
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    return v;
#else
    const int tid = int(threadIdx.x);
    if ((tid & 1) == 0) red.u[tid >> 1] = v;
    __syncthreads();
    if ((tid & 1) == 1) red.u[tid >> 1] += v;
    __syncthreads();
    if ((tid & 3) == 0) v = red.u[tid >> 1] + red.u[(tid >> 1) + 1];
    __syncthreads();
    return v;
#endif
}

__device__ __forceinline__ float u4_reduce4_f32_smem128(float v, U4Red128Smem& red) {
#if defined(__HIP_DEVICE_COMPILE__)
    (void)red;
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    return v;
#else
    const int tid = int(threadIdx.x);
    if ((tid & 1) == 0) red.f[tid >> 1] = v;
    __syncthreads();
    if ((tid & 1) == 1) red.f[tid >> 1] += v;
    __syncthreads();
    if ((tid & 3) == 0) v = red.f[tid >> 1] + red.f[(tid >> 1) + 1];
    __syncthreads();
    return v;
#endif
}

__device__ __forceinline__ void u4_reduce4_u32_pair_smem(unsigned int& a, unsigned int& b, uint32_t* s512) {
#if defined(__HIP_DEVICE_COMPILE__)
    (void)s512;
    a += __shfl_xor_sync(0xffffffffu, a, 1);
    a += __shfl_xor_sync(0xffffffffu, a, 2);
    b += __shfl_xor_sync(0xffffffffu, b, 1);
    b += __shfl_xor_sync(0xffffffffu, b, 2);
#else
    const int tid = int(threadIdx.x);
    s512[tid] = a;
    s512[256 + tid] = b;
    __syncthreads();
    if ((tid & 3) == 0) {
        a = (s512[tid] + s512[tid + 1]) + (s512[tid + 2] + s512[tid + 3]);
        b = (s512[256 + tid] + s512[256 + tid + 1]) + (s512[256 + tid + 2] + s512[256 + tid + 3]);
    }
    __syncthreads();
#endif
}

__global__ void imma_u4_quant_h512_batch_kernel(const float* h_buf, const float* sh_h_buf,
                                                int rr, int n_sh, uint32_t* h_u32_out,
                                                float* h_sc_out, uint32_t* h_su_out,
                                                int sh_n_ff = 512) {
    const int b = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    const bool is_sh = (b >= rr);
    const int n_f4 = is_sh ? (sh_n_ff >> 2) : 128;
    const float* src = is_sh ? (sh_h_buf + size_t(b - rr) * size_t(sh_n_ff)) : (h_buf + size_t(b) * 512u);
    if (tid < n_f4) { h_u32_out[size_t(b) * 128u + size_t(tid)] = 0u; }
}

template <bool HAS_SHARED, bool INLINE_TOP8 = false>
__global__ void imma_u4_moe_decode_gu_sk2_256_kernel(int sh_n_ff = 512) {
    const int b32 = int(blockIdx.x);
    if (HAS_SHARED && is_sh && b32 >= (sh_n_ff >> 5)) return;
    const int out_stride = is_sh ? sh_n_ff : 512;
    out_base[size_t(slot_idx) * size_t(out_stride) + size_t(row)] = 0.0f;
}

template <bool HAS_SHARED>
__global__ void imma_u4_moe_decode_down_fw256_r128_inline_q512_kernel(int sh_n_ff = 512) {
    const int k_eff = is_sh ? sh_n_ff : 512;
    const int k_tiles = k_eff >> 7;
    const uint32_t bias_k = uint32_t(k_eff) << 10;
    (void)k_tiles; (void)bias_k;
}

template <int R, bool HAS_SHARED, bool SPLIT_PROJ = false>
__global__ void imma_u4_moe_decode_gu_sk2_dedup_subr2_rN_256_kernel(int sh_n_ff = 512) {
    if (is_sh && b32 >= (sh_n_ff >> 5)) return;
    const int out_stride = is_sh ? sh_n_ff : 512;
    __syncthreads();
    u4_reduce4_u32_pair_smem(ag0, ag1, sm.sx);
    sm.sp.sp_u[col] = ag0;
    out_base[size_t(slot_idx) * size_t(out_stride) + size_t(row)] = 0.0f;
}

template <int R, bool HAS_SHARED, bool SERIAL_TILE = true, bool PREQUANT_H = true>
__global__ void imma_u4_moe_decode_down_fw256_dedup_subr2_rN_inline_q512_kernel(int sh_n_ff = 512) {
    const int k_eff = is_sh ? sh_n_ff : 512;
    const int k_tiles = k_eff >> 7;
    const uint32_t bias_k = uint32_t(k_eff) << 10;
    (void)k_tiles; (void)bias_k;
}

template <bool HAS_SHARED, bool SPLIT_PROJ = false>
__global__ void imma_u4_moe_decode_gu_sk2_dedup_subr2_r16_256_kernel(int sh_n_ff = 512) {
#if defined(__HIP_DEVICE_COMPILE__)
    constexpr int kSubR = 4;
#else
    constexpr int kSubR = 2;
#endif
    if (is_sh && b32 >= (sh_n_ff >> 5)) return;
    for (int pass = 0; pass < 2; ++pass) {
        for (int k = 0; k < kTiles; ++k) {
            uint4 g_next = make_uint4(0u, 0u, 0u, 0u);
            if (k + 1 < kTiles) { wg_it += 256u; g_next = wg_it[0]; }
            else if (pass == 0) { wg_it += (9u - kTiles) * 256u; g_next = wg_it[0]; }
            dp_u4_r4(g, sm.sx + ko, ag0, ag1, ag2, ag3, m_sub);
            g = g_next;
        }
    }
    __syncthreads();
    u4_reduce4_u32_pair_smem(ag0, ag1, sm.sx);
    sm.sp.sp_u[col] = ag0;
    const int out_stride = is_sh ? sh_n_ff : 512;
    out_base[size_t(slot_idx) * size_t(out_stride) + size_t(row)] = 0.0f;
}

template <bool HAS_SHARED, bool SERIAL_TILE = true, bool PREQUANT_H = true>
__global__ void imma_u4_moe_decode_down_fw256_dedup_subr2_r16_inline_q512_kernel(int sh_n_ff = 512) {
#if defined(__HIP_DEVICE_COMPILE__)
    constexpr int kSubR = 4;
#else
    constexpr int kSubR = 2;
#endif
    const int k_eff = is_sh ? sh_n_ff : 512;
    const int k_tiles = k_eff >> 7;
    const uint32_t bias_k = uint32_t(k_eff) << 10;
    (void)k_tiles; (void)bias_k;
}

static inline void imma_launch_moe_dedup_r16() {
    imma_u4_moe_decode_gu_sk2_dedup_subr2_r16_256_kernel<true, true><<<dim3(16, 1), 256>>>(256);
    imma_u4_moe_decode_down_fw256_dedup_subr2_r16_inline_q512_kernel<true, true, true><<<dim3(16, 1), 256>>>(256);
}

bool imma_u4_moe_decode() {
    const int sh_n_ff = shared_append ? shared_append->w_down->n_in : 512;
    const bool append_sh = shared_append && (sh_n_ff == 512 || sh_n_ff == 256) &&
        shared_append->w_gate->n_out == sh_n_ff && shared_append->w_up->n_out == sh_n_ff &&
        shared_append->w_down->n_in == sh_n_ff;
    return append_sh;
}
"""


# ---------------------------------------------------------------------------
# Unittest Suite (Table-Driven CCT over 2^5 Meaningful Subsets)
# ---------------------------------------------------------------------------
class WaveR10AMoeR16Test(unittest.TestCase):
    _isa_cache: Optional[Tuple[Dict[str, KernelIsaStats], Optional[str]]] = None

    @classmethod
    def setUpClass(cls) -> None:
        cls.src_u4 = SRC_U4_EXP.read_text(encoding="utf-8")
        cls.src_seams = SRC_SEAMS.read_text(encoding="utf-8")

    @classmethod
    def _get_live_isa(cls) -> Tuple[Dict[str, KernelIsaStats], Optional[str]]:
        if cls._isa_cache is None:
            cls._isa_cache = compile_gfx1030_isa(
                SRC_U4_EXP,
                target_regexes=(
                    r"imma_u4_moe_decode_gu_sk2_dedup_\w*r16",
                    r"imma_u4_moe_decode_down_fw256_dedup_\w*r16",
                    r"imma_u4_moe_decode_gu_sk2_dedup_subr2_rN_256_kernel",
                    r"imma_u4_moe_decode_down_fw256_dedup_subr2_rN_inline_q512_kernel",
                    r"imma_u4_quant_h512_batch_kernel",
                ),
            )
        return cls._isa_cache

    # Subset {R1}: u4_reduce4_*_smem HIP 0-barrier swizzle + caller WAR audit + 4-mode balance
    def test_01_r1_reduce4_hip_swizzle_and_war_audit(self) -> None:
        findings = audit_r1_reduce4_and_war(self.src_u4)
        self.assertEqual(
            findings,
            [],
            "R1 violations:\n" + "\n".join(f"  [{f.rule}] {f.file}: {f.detail}" for f in findings),
        )

    # Subset {R2}: MoE R16 GU 2-deep prefetch + HIP kSubR>=4 weight reuse + MUSA SMEM guard
    def test_02_r2_moe_r16_prefetch_and_subr_reuse(self) -> None:
        findings = audit_r2_moe_r16_prefetch_and_subr(self.src_u4)
        self.assertEqual(
            findings,
            [],
            "R2 violations:\n" + "\n".join(f"  [{f.rule}] {f.file}: {f.detail}" for f in findings),
        )

    # Subset {R3}: Sym-TP2 Shared Expert (sh_n_ff in {256, 512}) contract in seams.cpp & imma_u4_experts.hip
    def test_03_r3_tp2_shared256_contract_and_guards(self) -> None:
        findings = audit_r3_tp2_shared256(self.src_seams, self.src_u4)
        self.assertEqual(
            findings,
            [],
            "R3 violations:\n" + "\n".join(f"  [{f.rule}] {f.file}: {f.detail}" for f in findings),
        )

    # Subset {R1, R2, R4}: Live gfx1030 ISA gates (0 spill, VGPR <= 64, LDS <= 8192, 0 flat_load_x4, ds_swizzle >= 2)
    def test_04_r4_live_gfx1030_isa_gates(self) -> None:
        stats, err = self._get_live_isa()
        self.assertIsNone(err, f"Live hipcc gfx1030 compile failed:\n{err}")

        r16_gu = [s for nm, s in stats.items() if "moe_decode_gu_sk2_dedup_" in nm and "r16" in nm]
        r16_dn = [s for nm, s in stats.items() if "moe_decode_down_fw256_dedup_" in nm and "r16" in nm]
        rn_gu = [s for nm, s in stats.items() if "moe_decode_gu_sk2_dedup_subr2_rN_256_kernel" in nm]
        rn_dn = [s for nm, s in stats.items() if "moe_decode_down_fw256_dedup_subr2_rN_inline_q512_kernel" in nm]
        q_h512 = [s for nm, s in stats.items() if "imma_u4_quant_h512_batch_kernel" in nm]

        self.assertTrue(r16_gu, "No R16 GU kernel symbols emitted in gfx1030 ISA")
        self.assertTrue(r16_dn, "No R16 Down kernel symbols emitted in gfx1030 ISA")
        self.assertTrue(rn_gu, "No R4/R8 subr2 GU kernel symbols emitted in gfx1030 ISA")
        self.assertTrue(rn_dn, "No R4/R8 subr2 Down kernel symbols emitted in gfx1030 ISA")
        self.assertTrue(q_h512, "No imma_u4_quant_h512_batch_kernel symbols emitted in gfx1030 ISA")

        def _is_legacy_fallback(sym: str) -> bool:
            # Legacy opt-out layouts (default layout=3u uses SPLIT_PROJ=true & SERIAL_TILE=true):
            # - GU SPLIT_PROJ=false:   256_kernelI[Li<R>E]Lb<HAS_SH>ELb0E
            # - DOWN SERIAL_TILE=false: inline_q512_kernelI[Li<R>E]Lb<HAS_SH>ELb0E
            return bool(re.search(r"(?:256_kernel|inline_q512_kernel)I(?:Li\d+E)?Lb[01]ELb0E", sym))

        # Table-driven ISA gate contract: (label, group, max_vgpr_active, max_vgpr_fallback, max_lds, min_swizzle, req_no_flat)
        isa_table = (
            ("R16_GU", r16_gu, 64, 80, 8192, 2, True),
            ("R16_DOWN", r16_dn, 64, 80, 8192, 2, True),
            ("RN_GU_SUBR2", rn_gu, 64, 80, 8192, 2, True),
            ("RN_DOWN_SUBR2", rn_dn, 64, 80, 8192, 2, True),
            ("QUANT_H512", q_h512, 48, 48, 2048, 2, False),
        )
        failures: List[str] = []
        for label, group, max_vgpr_act, max_vgpr_fb, max_lds, min_swizzle, req_no_flat in isa_table:
            for st in group:
                vg_lim = max_vgpr_fb if _is_legacy_fallback(st.name) else max_vgpr_act
                if st.spill != 0:
                    failures.append(f"[{label}] {st.name}: spill={st.spill} != 0")
                if st.vgpr > vg_lim:
                    failures.append(f"[{label}] {st.name}: vgpr={st.vgpr} > {vg_lim}")
                if st.lds > max_lds:
                    failures.append(f"[{label}] {st.name}: lds={st.lds} > {max_lds}")
                if st.ds_swizzle < min_swizzle:
                    failures.append(f"[{label}] {st.name}: ds_swizzle={st.ds_swizzle} < {min_swizzle}")
                if req_no_flat and st.flat_load_x4 != 0:
                    failures.append(f"[{label}] {st.name}: flat_load_x4={st.flat_load_x4} != 0")
                if req_no_flat and st.global_load_x4 == 0:
                    failures.append(f"[{label}] {st.name}: global_load_x4==0")
        self.assertEqual(failures, [], "gfx1030 ISA gate failures:\n  " + "\n  ".join(failures))

    # Subset {R2, R3, R5}: Table-driven CCT behavioral & bounds-checked verification
    def test_05_r5_cct_behavioral_shared256_and_dedup_matrix(self) -> None:
        # Compact CCT rows covering Algorithm G axes:
        # (case_id, rows, sh_n_ff, parity_rank, clamp, k_subr, zero_row, hot_eid, dup_in_tok, max_hot_loads)
        cct_rows = (
            ("g1_sh256_even",        1, 256,  0, 0.0, 4, None, 2,  False, 1),
            ("g1_sh256_odd_zero",    1, 256,  1, 7.0, 4, 0,    3,  False, 1),
            ("b2_sh256_dup_tok",     2, 256,  0, 7.0, 4, None, 4,  True,  1),
            ("b4_sh256_all_parity",  4, 256, -1, 0.0, 4, 2,    5,  False, 1),
            ("b4_sh512_single_card", 4, 512, -1, 7.0, 4, 3,    6,  False, 1),
            ("b8_r8_sh256_even",     8, 256,  0, 7.0, 4, 7,    8,  False, 2),
            ("b8_r15_odd_tail_sh256",15, 256, 1, 7.0, 4, 14,   9,  True,  4),
            ("b8_r16_sh256_even",   16, 256,  0, 7.0, 4, 0,   10,  False, 4),
            ("b8_r16_sh512_full",   16, 512, -1, 0.0, 4, 15,  11,  True,  4),
        )
        for (cid, rows, sh_n_ff, parity, clamp, k_subr, zrow, hot_eid, dup_tok, max_loads) in cct_rows:
            with self.subTest(case=cid):
                sim_y, ref_y, hot_loads = sim_tp2_shared_and_dedup_pipeline(
                    rows=rows,
                    sh_n_ff=sh_n_ff,
                    n_embd=256,
                    parity_rank=parity,
                    clamp_limit=clamp,
                    k_subr=k_subr,
                    zero_row_idx=zrow,
                    hot_eid=hot_eid,
                    dup_within_tok=dup_tok,
                )
                self.assertEqual(len(sim_y), len(ref_y))
                max_err = max((abs(a - b) for a, b in zip(sim_y, ref_y)), default=0.0)
                self.assertLessEqual(max_err, 1e-5, f"{cid}: max_err={max_err}")
                self.assertLessEqual(
                    hot_loads,
                    max_loads,
                    f"{cid}: kSubR={k_subr} hot expert weight loads={hot_loads} > {max_loads}",
                )

    # Subset {R1, R2, R3, R5}: 16-Mutant Kill Matrix (0 FP on golden + 16/16 single-fault kills!)
    def test_06_r5_adversarial_16_mutant_kill_matrix(self) -> None:
        # Step A: Golden minimal reference must yield 0 false positives across R1/R2/R3 auditors
        self.assertEqual(audit_r1_reduce4_and_war(GOLDEN_MIN_U4), [], "Golden R1 false positive!")
        self.assertEqual(audit_r2_moe_r16_prefetch_and_subr(GOLDEN_MIN_U4), [], "Golden R2 false positive!")
        self.assertEqual(audit_r3_tp2_shared256(GOLDEN_MIN_SEAMS, GOLDEN_MIN_U4), [], "Golden R3 false positive!")

        # Step B: 8 source-level single-fault mutants
        def _sub_once(text: str, old: str, new: str) -> str:
            self.assertIn(old, text, f"Mutant anchor missing: {old!r}")
            return text.replace(old, new, 1)

        src_mutants: Tuple[Tuple[str, Callable[[], List[Finding]]], ...] = (
            (
                "M01_drop_hip_shfl_pair",
                lambda: audit_r1_reduce4_and_war(
                    _sub_once(
                        GOLDEN_MIN_U4,
                        "a += __shfl_xor_sync(0xffffffffu, a, 2);",
                        "__syncthreads();",
                    )
                ),
            ),
            (
                "M02_drop_hip_shfl_u32_smem128",
                lambda: audit_r1_reduce4_and_war(
                    _sub_once(
                        GOLDEN_MIN_U4,
                        "v += __shfl_xor_sync(0xffffffffu, v, 2);\n    return v;",
                        "red.u[0] = v; __syncthreads(); return v;",
                    )
                ),
            ),
            (
                "M03_drop_war_sync_before_sp_write",
                lambda: audit_r1_reduce4_and_war(
                    _sub_once(
                        GOLDEN_MIN_U4,
                        "    __syncthreads();\n    u4_reduce4_u32_pair_smem(ag0, ag1, sm.sx);\n    sm.sp.sp_u[col] = ag0;",
                        "    u4_reduce4_u32_pair_smem(ag0, ag1, sm.sx);\n    sm.sp.sp_u[col] = ag0;",
                    )
                ),
            ),
            (
                "M04_serial_load_after_dp_in_r16_gu",
                lambda: audit_r2_moe_r16_prefetch_and_subr(
                    _sub_once(
                        GOLDEN_MIN_U4,
                        "            uint4 g_next = make_uint4(0u, 0u, 0u, 0u);\n"
                        "            if (k + 1 < kTiles) { wg_it += 256u; g_next = wg_it[0]; }\n"
                        "            else if (pass == 0) { wg_it += (9u - kTiles) * 256u; g_next = wg_it[0]; }\n"
                        "            dp_u4_r4(g, sm.sx + ko, ag0, ag1, ag2, ag3, m_sub);\n"
                        "            g = g_next;",
                        "            dp_u4_r4(g, sm.sx + ko, ag0, ag1, ag2, ag3, m_sub);\n"
                        "            if (k + 1 < kTiles) { wg_it += 256u; g = wg_it[0]; }",
                    )
                ),
            ),
            (
                "M05_seams_can_append_sh_512_only",
                lambda: audit_r3_tp2_shared256(
                    _sub_once(GOLDEN_MIN_SEAMS, "(sh_ff == 512 || sh_ff == 256)", "e->n_ff_shexp_ == 512"),
                    GOLDEN_MIN_U4,
                ),
            ),
            (
                "M06_seams_skip_down_n_in_check",
                lambda: audit_r3_tp2_shared256(
                    _sub_once(GOLDEN_MIN_SEAMS, "d_u4->n_in == sh_ff && ", ""),
                    GOLDEN_MIN_U4,
                ),
            ),
            (
                "M07_gu_hardcode_512_stride",
                lambda: audit_r3_tp2_shared256(
                    GOLDEN_MIN_SEAMS,
                    _sub_once(
                        GOLDEN_MIN_U4,
                        "    const int out_stride = is_sh ? sh_n_ff : 512;\n"
                        "    out_base[size_t(slot_idx) * size_t(out_stride) + size_t(row)] = 0.0f;",
                        "    out_base[size_t(slot_idx) * 512u + size_t(row)] = 0.0f;",
                    ),
                ),
            ),
            (
                "M08_down_hardcode_512_bias",
                lambda: audit_r3_tp2_shared256(
                    GOLDEN_MIN_SEAMS,
                    _sub_once(
                        GOLDEN_MIN_U4,
                        "    const int k_eff = is_sh ? sh_n_ff : 512;\n"
                        "    const int k_tiles = k_eff >> 7;\n"
                        "    const uint32_t bias_k = uint32_t(k_eff) << 10;",
                        "    const int k_tiles = 4;\n"
                        "    const uint32_t bias_k = (512u << 10);",
                    ),
                ),
            ),
        )
        for mname, fn in src_mutants:
            with self.subTest(mutant=mname):
                res = fn()
                self.assertTrue(res, f"Source mutant {mname} survived unaudited!")

        # Step C: 8 behavioral/bounds-probe single-fault mutants (all MUST fail!)
        beh_mutants = (
            ("M09_sh256_bias_512",      dict(rows=4,  sh_n_ff=256, parity_rank=0, fault="down_bias_always_512")),
            ("M10_sh256_gu_stride_512", dict(rows=4,  sh_n_ff=256, parity_rank=0, fault="gu_stride_512")),
            ("M11_sh256_down_kt4_oob",  dict(rows=4,  sh_n_ff=256, parity_rank=0, fault="down_kt_always_4")),
            ("M12_sh256_quant_no_t64",  dict(rows=4,  sh_n_ff=256, parity_rank=0, fault="quant_no_tid64_guard")),
            ("M13_sh256_quant_hsu_bug", dict(rows=4,  sh_n_ff=256, parity_rank=0, fault="quant_pollute_hsu")),
            ("M14_odd_rows15_oob",      dict(rows=15, sh_n_ff=256, parity_rank=1, fault="odd_row_no_guard")),
            ("M15_parity_pre_softmax",  dict(rows=4,  sh_n_ff=256, parity_rank=0, fault="parity_pre_softmax")),
            ("M16_dedup_drop_tail",     dict(rows=8,  sh_n_ff=256, parity_rank=0, fault="dedup_drop_tail_chunk")),
        )
        for mname, kw in beh_mutants:
            with self.subTest(mutant=mname):
                killed = False
                try:
                    sim_y, ref_y, _ = sim_tp2_shared_and_dedup_pipeline(
                        n_embd=256,
                        clamp_limit=7.0,
                        k_subr=4,
                        zero_row_idx=None,
                        hot_eid=2,
                        dup_within_tok=False,
                        **kw,
                    )
                    max_err = max((abs(a - b) for a, b in zip(sim_y, ref_y)), default=0.0)
                    if max_err > 1e-3:
                        killed = True
                except (IndexError, AssertionError):
                    killed = True
                self.assertTrue(killed, f"Behavioral mutant {mname} survived!")


if __name__ == "__main__":
    unittest.main()
