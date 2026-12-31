#!/usr/bin/env python3
"""
Adversarial TDD Contract & Verification Suite for Wave R10-C:
  - `features/grouped-moe/src/imma_repack.hip`:
      * Unlock `imma_mixed_u4u8_decode_prequant` for `cx.rows in [1..16]` via 2D grid
        `dim3(total_nb, (cx.rows + R - 1) / R)` and `row_base = int(blockIdx.y) * R`
        shifting in `exec_c64_fw256_tile_2048_prequant_rN<R>` + all 4
        `imma_mixed{2,3,4,5}_u4u8_prequant_rN_kernel<R>` entry points.
      * Replace SMEM+barrier 4-lane reductions in `imma_reduce4_u32_smem` and
        `imma_reduce4_u32_pair_smem` with 0-barrier `__shfl_xor_sync(..., 1/2)` under
        `__HIP_DEVICE_COMPILE__` while preserving MUSA SMEM path verbatim AND proving
        explicit convergent WAR `__syncthreads()` on every union-SMEM caller across
        the entire file (including both `do_ba` true/false paths).
      * Cut `imma_u8_c64_fw_rN_kernel<128, true, 8, 512>` and `<256, true, 16, 512>`
        VGPR pressure on gfx1030 from 120 down to <= 80 with 0 register spill.
  - `features/grouped-moe/src/seams.cpp`:
      * Unlock HIP mixed prequant dispatch up to `n <= 16` (covering `b8_r16` Attn
        5-matrix U4+4xU8 and GDN 2-matrix U4+U8 in 1 launch, eliminating 70 serial
        micro-kernels/beat) while preserving `!any_smooth`, `is_u3`, and MUSA guards.

Ordered Requirements (N = 5, preserving precedence):
  1. R1_MIXED_PREQUANT_R16_HOST_AND_KERNEL (`imma_repack.hip`)
  2. R2_SEAMS_HIP_MIXED_PREQUANT_R16_DISPATCH (`seams.cpp`)
  3. R3_REDUCE4_HIP_SHFL_AND_UNION_WAR_BARRIERS (`imma_repack.hip`)
  4. R4_U8_DENSE_VGPR_AND_LIVE_GFX1030_ISA (live `hipcc --offload-arch=gfx1030 -O3 -S`)
  5. R5_ORACLE_CCT_AND_ADVERSARIAL_MUTANT_KILL_MATRIX (0-ULP oracle + 20/20 mutant kills)

Algorithm G Coordinate Axes:
  - Build mode axis   : {HIP_DEVICE, HIP_CXX_HOST, MUSA_DEVICE, CUDA_CXX_HOST}
  - Matrix count axis : {1, 2, 3, 4, 5, 6}
  - Row count axis    : {0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 12, 13, 15, 16, 17}
  - Output shape axis : {GDN_6144_64, ATTN_4096_256_256_512_128, TRUNC_100_128_190_192,
                         UNALIGNED_65, NP_LT_NOUT, IS_U3, NULL_PTR}
  - Seams guard axis  : {normal, any_smooth, n_in_neq_2048, min_rows_override, preq_fail_fallback}
  - WAR path axis     : {single_path_union, do_ba_true_exit, do_ba_false_skip, non_union_sx}

Runnable command:
  PYTHONDONTWRITEBYTECODE=1 python3 -B -m unittest \
    /home/kunweiz/PolyStrataHerd-rocm/features/grouped-moe/tests/rocm_wave_r10c_mixed_repack_test.py -v
"""

from __future__ import annotations

import math
import random
import re
import shutil
import struct
import subprocess
import tempfile
import unittest
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[3]
GM_SRC = REPO_ROOT / "features" / "grouped-moe" / "src"
HIP_COMPAT = REPO_ROOT / "third_party" / "upstream" / "engine" / "include" / "strata" / "hip_compat"

SRC_REPACK = GM_SRC / "imma_repack.hip"
SRC_SEAMS = GM_SRC / "seams.cpp"

ORDERED_REQS: Tuple[str, ...] = (
    "R1_MIXED_PREQUANT_R16_HOST_AND_KERNEL",
    "R2_SEAMS_HIP_MIXED_PREQUANT_R16_DISPATCH",
    "R3_REDUCE4_HIP_SHFL_AND_UNION_WAR_BARRIERS",
    "R4_U8_DENSE_VGPR_AND_LIVE_GFX1030_ISA",
    "R5_ORACLE_CCT_AND_ADVERSARIAL_MUTANT_KILL_MATRIX",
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
        "HERD_IMMA_REPACK_ENGINE": 1,
    },
}

MIXED_PREQ_HOST = "imma_mixed_u4u8_decode_prequant"
MIXED_PREQ_EXEC = "exec_c64_fw256_tile_2048_prequant_rN"
MIXED_PREQ_KERNELS: Tuple[str, ...] = (
    "imma_mixed2_u4u8_prequant_rN_kernel",
    "imma_mixed3_u4u8_prequant_rN_kernel",
    "imma_mixed4_u4u8_prequant_rN_kernel",
    "imma_mixed5_u4u8_prequant_rN_kernel",
)
REDUCE4_SINGLE = "imma_reduce4_u32_smem"
REDUCE4_PAIR = "imma_reduce4_u32_pair_smem"


@dataclass(frozen=True)
class Finding:
    rule: str
    file: str
    detail: str


# ---------------------------------------------------------------------------
# Comment Stripper, Strict 4-Mode C Preprocessor, and Balanced Block Parsers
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
    s = re.sub(r"\bdefined\s*\(\s*([A-Za-z_]\w*)\s*\)", lambda m: "1" if m.group(1) in macros else "0", expr)
    s = re.sub(r"\bdefined\s+([A-Za-z_]\w*)", lambda m: "1" if m.group(1) in macros else "0", s)
    s = re.sub(r"\b([A-Za-z_]\w*)\b", lambda m: str(macros.get(m.group(1), 0)), s)
    s = s.replace("&&", " and ").replace("||", " or ")
    s = re.sub(r"!(?!=)", " not ", s)
    try:
        return bool(eval(s, {"__builtins__": {}}, {}))
    except Exception:
        return False


def preprocess_mode(clean_src: str, base_macros: Dict[str, int]) -> Tuple[str, List[str]]:
    macros = dict(base_macros)
    # Stack entries: (parent_active, branch_taken, cur_active, seen_else)
    stack: List[Tuple[bool, bool, bool, bool]] = []
    out_lines: List[str] = []
    errors: List[str] = []
    lines = clean_src.splitlines()
    i = 0
    n = len(lines)
    while i < n:
        raw = lines[i]
        joined = raw
        while joined.rstrip().endswith("\\") and i + 1 < n:
            joined = joined.rstrip()[:-1] + " " + lines[i + 1].lstrip()
            i += 1
        s = joined.lstrip()
        active = stack[-1][2] if stack else True
        if s.startswith("#"):
            m = re.match(r"^#\s*([a-zA-Z_]\w*)(.*)$", s)
            if m:
                kw, rest = m.group(1), m.group(2).strip()
                if kw == "ifdef":
                    name = rest.split()[0] if rest else ""
                    cond = name in macros
                    cur = active and cond
                    stack.append((active, cur, cur, False))
                    out_lines.append("")
                    i += 1
                    continue
                if kw == "ifndef":
                    name = rest.split()[0] if rest else ""
                    cond = name not in macros
                    cur = active and cond
                    stack.append((active, cur, cur, False))
                    out_lines.append("")
                    i += 1
                    continue
                if kw == "if":
                    cond = _eval_pp_expr(rest, macros) if active else False
                    cur = active and cond
                    stack.append((active, cur, cur, False))
                    out_lines.append("")
                    i += 1
                    continue
                if kw == "elif":
                    if not stack:
                        errors.append(f"line {i + 1}: unmatched #elif")
                    else:
                        parent, taken, _, seen_else = stack.pop()
                        if seen_else:
                            errors.append(f"line {i + 1}: #elif after #else")
                        cond = _eval_pp_expr(rest, macros) if (parent and not taken) else False
                        cur = parent and not taken and cond
                        stack.append((parent, taken or cur, cur, seen_else))
                    out_lines.append("")
                    i += 1
                    continue
                if kw == "else":
                    if not stack:
                        errors.append(f"line {i + 1}: unmatched #else")
                    else:
                        parent, taken, _, seen_else = stack.pop()
                        if seen_else:
                            errors.append(f"line {i + 1}: duplicate #else")
                        cur = parent and not taken
                        stack.append((parent, True, cur, True))
                    out_lines.append("")
                    i += 1
                    continue
                if kw == "endif":
                    if not stack:
                        errors.append(f"line {i + 1}: unmatched #endif")
                    else:
                        stack.pop()
                    out_lines.append("")
                    i += 1
                    continue
                if kw == "define" and active:
                    dm = re.match(r"^([A-Za-z_]\w*)(?:\s+(.*))?$", rest)
                    if dm and not re.match(r"^[A-Za-z_]\w*\(", rest):
                        val_s = (dm.group(2) or "1").strip()
                        macros[dm.group(1)] = int(val_s, 0) if re.fullmatch(r"(?:0x[0-9a-fA-F]+|\d+)", val_s) else 1
                elif kw == "undef" and active:
                    uname = rest.split()[0] if rest else ""
                    macros.pop(uname, None)
            out_lines.append("")
            i += 1
            continue
        out_lines.append(joined if active else "")
        i += 1
    if stack:
        errors.append(f"unclosed #if/#ifdef stack depth={len(stack)}")
    return "\n".join(out_lines), errors


def find_matching_delim(text: str, open_idx: int, open_ch: str = "{", close_ch: str = "}") -> int:
    depth = 0
    in_str = False
    in_chr = False
    i = open_idx
    n = len(text)
    while i < n:
        c = text[i]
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
        elif c == open_ch:
            depth += 1
        elif c == close_ch:
            depth -= 1
            if depth == 0:
                return i
        i += 1
    return -1


def extract_function_block(code: str, fn_name: str) -> Optional[str]:
    pat = re.compile(rf"\b{re.escape(fn_name)}\s*\(")
    for m in pat.finditer(code):
        # Reject call sites where token before name is '.', '->', '::', or assignment/return/paren
        prefix_ws = code[max(0, m.start() - 32) : m.start()].rstrip()
        if prefix_ws.endswith((".", "->", "(", ",", "=", "return", "!", "&&", "||", "?", ":")):
            continue
        close_p = find_matching_delim(code, m.end() - 1, "(", ")")
        if close_p < 0:
            continue
        rest = code[close_p + 1 :]
        hm = re.match(r"^\s*(?:const\s*)?(?:noexcept\s*)?\{", rest)
        if not hm:
            continue
        open_b = close_p + 1 + hm.end() - 1
        close_b = find_matching_delim(code, open_b, "{", "}")
        if close_b < 0:
            continue
        hdr_start = max(0, code.rfind("}", 0, m.start()), code.rfind(";", 0, m.start()))
        if hdr_start > 0:
            hdr_start += 1
        return code[hdr_start : close_b + 1]
    return None


def iter_all_function_blocks(code: str) -> List[Tuple[str, int, str]]:
    """Extract all top-level/namespace function definitions containing a call to imma_reduce4_u32_*."""
    call_pat = re.compile(r"\bimma_reduce4_u32_(?:pair_)?smem\s*\(")
    fn_hdr_pat = re.compile(
        r"(?:__global__|__device__)\s+[^{;]*?\b([A-Za-z_]\w*)\s*\("
    )
    results: List[Tuple[str, int, str]] = []
    seen_spans: set[Tuple[int, int]] = set()
    for m in fn_hdr_pat.finditer(code):
        fname = m.group(1)
        if fname in (REDUCE4_SINGLE, REDUCE4_PAIR):
            continue
        open_p = code.find("(", m.start() + m.group(0).rfind(fname))
        if open_p < 0:
            continue
        close_p = find_matching_delim(code, open_p, "(", ")")
        if close_p < 0:
            continue
        rest = code[close_p + 1 :]
        hm = re.match(r"^\s*(?:const\s*)?(?:noexcept\s*)?\{", rest)
        if not hm:
            continue
        open_b = close_p + 1 + hm.end() - 1
        close_b = find_matching_delim(code, open_b, "{", "}")
        if close_b < 0:
            continue
        span = (open_b, close_b)
        if span in seen_spans:
            continue
        body = code[open_b + 1 : close_b]
        if call_pat.search(body):
            seen_spans.add(span)
            line_no = code.count("\n", 0, m.start()) + 1
            results.append((fname, line_no, body))
    return results


# ---------------------------------------------------------------------------
# R1 Auditor: `imma_mixed_u4u8_decode_prequant` + `exec_c64` + 4 kernels (rows<=16)
# ---------------------------------------------------------------------------
def audit_r1_mixed_prequant_r16(repack_src: str) -> List[Finding]:
    findings: List[Finding] = []
    clean = strip_comments(repack_src)
    expanded: Dict[str, str] = {}
    for mname, macros in MODES.items():
        text, errs = preprocess_mode(clean, macros)
        if errs:
            findings.append(Finding("R1_PP_BALANCE", "imma_repack.hip", f"{mname}: {errs[0]}"))
        expanded[mname] = text

    for mname in ("HIP_DEVICE", "HIP_CXX_HOST"):
        code = expanded[mname]

        # 1. Host launcher `imma_mixed_u4u8_decode_prequant`
        host_blk = extract_function_block(code, MIXED_PREQ_HOST)
        if not host_blk:
            findings.append(Finding("R1_HOST_MISSING", "imma_repack.hip", f"{mname}: missing {MIXED_PREQ_HOST}"))
            continue

        # Must unlock cx.rows up to 16 and keep fail-closed upper bound <= 16 (not 8, not unbounded!)
        if re.search(r"cx\.rows\s*>\s*8\b", host_blk):
            findings.append(
                Finding("R1_ROWS_CAP_STILL_8", "imma_repack.hip", f"{mname}: {MIXED_PREQ_HOST} still rejects cx.rows > 8")
            )
        if not re.search(r"cx\.rows\s*<\s*1\s*\|\|\s*cx\.rows\s*>\s*16\b", host_blk):
            findings.append(
                Finding(
                    "R1_ROWS_BOUNDS_GUARD",
                    "imma_repack.hip",
                    f"{mname}: {MIXED_PREQ_HOST} must enforce `cx.rows < 1 || cx.rows > 16` fail-closed",
                )
            )
        # Preserve mandatory fail-closed guards (n_in==2048, count in [2..5], !is_u3, (np&63)==0, np>=n_out)
        mandatory_guards = [
            (r"cx\.n_in\s*!=\s*2048\b", "cx.n_in != 2048"),
            (r"count\s*<\s*2\s*\|\|\s*count\s*>\s*5\b", "count < 2 || count > 5"),
            (r"m\.is_u3\b", "m.is_u3 rejection"),
            (r"\(\s*np\s*&\s*63\s*\)\s*!=\s*0\b", "(np & 63) != 0 alignment guard"),
            (r"np\s*<\s*m\.n_out\b", "np < m.n_out guard"),
        ]
        for pat, desc in mandatory_guards:
            if not re.search(pat, host_blk):
                findings.append(
                    Finding("R1_FAIL_CLOSED_GUARD", "imma_repack.hip", f"{mname}: {MIXED_PREQ_HOST} lost {desc}")
                )

        # Must launch 2D grid dim3(unsigned(total_nb), unsigned((cx.rows + R - 1) / R)) (never 1D unsigned(total_nb)!)
        has_2d_grid_var = bool(
            re.search(
                r"dim3\s+\w+\s*\(\s*unsigned\s*\(\s*total_nb\s*\)\s*,\s*unsigned\s*\(\s*\(\s*cx\.rows\s*\+\s*R\s*-\s*1\s*\)\s*/\s*R\s*\)\s*\)",
                host_blk,
            )
            or re.search(
                r"dim3\s*\(\s*unsigned\s*\(\s*total_nb\s*\)\s*,\s*unsigned\s*\(\s*\(\s*cx\.rows\s*\+\s*R\s*-\s*1\s*\)\s*/\s*R\s*\)\s*\)",
                host_blk,
            )
        )
        if not has_2d_grid_var:
            findings.append(
                Finding(
                    "R1_2D_GRID_LAUNCH",
                    "imma_repack.hip",
                    f"{mname}: {MIXED_PREQ_HOST} must compute 2D dim3(unsigned(total_nb), unsigned((cx.rows + R - 1) / R))",
                )
            )
        # Ensure all 4 kernels (count=2,3,4,5) use 2D grid rather than bare `<<<unsigned(total_nb), 256`
        for kn in MIXED_PREQ_KERNELS:
            if re.search(rf"\b{kn}\s*<\s*R\s*>\s*<<<\s*unsigned\s*\(\s*total_nb\s*\)\s*,", host_blk):
                findings.append(
                    Finding(
                        "R1_1D_GRID_LEAK",
                        "imma_repack.hip",
                        f"{mname}: {kn}<R> still launched with 1D grid `unsigned(total_nb)` instead of 2D grid",
                    )
                )
            if kn not in host_blk:
                findings.append(
                    Finding("R1_KERNEL_CALL_MISSING", "imma_repack.hip", f"{mname}: {MIXED_PREQ_HOST} missing call to {kn}")
                )

        # 2. Device execution core `exec_c64_fw256_tile_2048_prequant_rN`
        if mname != "HIP_DEVICE":
            continue
        exec_blk = extract_function_block(code, MIXED_PREQ_EXEC)
        if not exec_blk:
            findings.append(Finding("R1_EXEC_MISSING", "imma_repack.hip", f"HIP_DEVICE: missing {MIXED_PREQ_EXEC}"))
            continue

        # Must compute row_base = int(blockIdx.y) * R and early-return when row_base >= rows
        has_row_base = bool(re.search(r"\brow_base\s*=\s*(?:int\s*\(\s*blockIdx\.y\s*\)|blockIdx\.y)\s*\*\s*R\b", exec_blk))
        has_row_base_guard = bool(re.search(r"\bif\s*\(\s*row_base\s*>=\s*rows\s*\)\s*return\s*;", exec_blk))
        if not (has_row_base and has_row_base_guard):
            findings.append(
                Finding(
                    "R1_ROW_BASE_MISSING",
                    "imma_repack.hip",
                    f"{MIXED_PREQ_EXEC} must compute `row_base = int(blockIdx.y) * R` and early-return on `row_base >= rows`",
                )
            )

        # Must shift x_u32 (+ row_base * 512), x_scales (+ row_base), x_sums (+ row_base), and y (+ row_base * logical_n_out)
        # Accept either pointer re-basing (`x_u32 += ...; rem = min(R, rows - row_base)`) OR explicit `row_base + r` indexing.
        has_rem = bool(
            re.search(r"\brem\s*=\s*min\s*\(\s*R\s*,\s*rows\s*-\s*row_base\s*\)", exec_blk)
            or re.search(r"\brows\s*=\s*min\s*\(\s*R\s*,\s*rows\s*-\s*row_base\s*\)", exec_blk)
            or re.search(r"\b(?:ri|r)\s*\+\s*row_base\s*<\s*rows\b|\brow_base\s*\+\s*(?:ri|r)\s*<\s*rows\b", exec_blk)
        )
        if not has_rem:
            findings.append(
                Finding(
                    "R1_REM_GUARD_MISSING",
                    "imma_repack.hip",
                    f"{MIXED_PREQ_EXEC} missing `rem = min(R, rows - row_base)` or `row_base + r < rows` tail-row guard",
                )
            )

        x_u32_shifted = bool(
            re.search(r"x_u32\s*\+=\s*size_t\s*\(\s*row_base\s*\)\s*\*\s*512u?\b", exec_blk)
            or re.search(r"x_u32\s*\+\s*size_t\s*\(\s*row_base\s*\)\s*\*\s*512u?\b", exec_blk)
            or re.search(r"size_t\s*\(\s*row_base\s*\+\s*(?:ri|0|1|ri\s*\+\s*\d+)\s*\)\s*\*\s*512u?\b", exec_blk)
        )
        x_sc_shifted = bool(
            re.search(r"x_scales\s*\+=\s*(?:size_t\s*\(\s*)?row_base\b", exec_blk)
            or re.search(r"x_scales\s*\+\s*(?:size_t\s*\(\s*)?row_base\b", exec_blk)
            or re.search(r"x_scales\s*\[\s*row_base\s*\+\s*\w+\s*\]", exec_blk)
        )
        x_su_shifted = bool(
            re.search(r"x_sums\s*\+=\s*(?:size_t\s*\(\s*)?row_base\b", exec_blk)
            or re.search(r"x_sums\s*\+\s*(?:size_t\s*\(\s*)?row_base\b", exec_blk)
            or re.search(r"x_sums\s*\[\s*row_base\s*\+\s*\w+\s*\]", exec_blk)
        )
        y_shifted_logical = bool(
            re.search(r"y\s*\+=\s*size_t\s*\(\s*row_base\s*\)\s*\*\s*size_t\s*\(\s*logical_n_out\s*\)", exec_blk)
            or re.search(r"y\s*\+\s*size_t\s*\(\s*row_base\s*\)\s*\*\s*(?:size_t\s*\(\s*logical_n_out\s*\)|ldo)\b", exec_blk)
            or re.search(r"y\s*\[\s*size_t\s*\(\s*row_base\s*\+\s*\w+\s*\)\s*\*\s*(?:ldo|size_t\s*\(\s*logical_n_out\s*\))", exec_blk)
        )
        if not x_u32_shifted:
            findings.append(
                Finding("R1_PTR_SHIFT_X", "imma_repack.hip", f"{MIXED_PREQ_EXEC} missing row_base * 512 shift on x_u32")
            )
        if not x_sc_shifted:
            findings.append(
                Finding("R1_PTR_SHIFT_SC", "imma_repack.hip", f"{MIXED_PREQ_EXEC} missing row_base shift on x_scales")
            )
        if not x_su_shifted:
            findings.append(
                Finding("R1_PTR_SHIFT_SU", "imma_repack.hip", f"{MIXED_PREQ_EXEC} missing row_base shift on x_sums")
            )
        if not y_shifted_logical:
            findings.append(
                Finding(
                    "R1_PTR_SHIFT_Y_LOGICAL",
                    "imma_repack.hip",
                    f"{MIXED_PREQ_EXEC} missing row_base * logical_n_out shift on y (never n_out_padded!)",
                )
            )
        # Adversarial check: reject accidental use of n_out_padded / nb * 64 for y stride
        if re.search(r"y\s*(?:\+=|\+|\[)[^\n;]*(?:n_out_padded|\bnb\d*\s*\*\s*64)", exec_blk):
            findings.append(
                Finding(
                    "R1_Y_STRIDE_PADDED_BUG",
                    "imma_repack.hip",
                    f"{MIXED_PREQ_EXEC} used padded width instead of logical_n_out for y row stride",
                )
            )
        # Must preserve `mr < logical_n_out` column guard and OOB 0x80808080u zero-point fill
        if not re.search(r"\bif\s*\(\s*mr\s*<\s*logical_n_out\s*\)", exec_blk):
            findings.append(
                Finding("R1_COL_GUARD_MISSING", "imma_repack.hip", f"{MIXED_PREQ_EXEC} missing `mr < logical_n_out` guard")
            )
        if "0x80808080u" not in exec_blk:
            findings.append(
                Finding("R1_OOB_X_FILL_MISSING", "imma_repack.hip", f"{MIXED_PREQ_EXEC} missing 0x80808080u OOB fill")
            )

        # Verify all 4 entry kernels forward cleanly with per-matrix (ym, nom) pairing (no cross-matrix copy-paste mixup)
        for idx_k, kn in enumerate(MIXED_PREQ_KERNELS, start=2):
            kblk = extract_function_block(code, kn)
            if not kblk or MIXED_PREQ_EXEC not in kblk:
                findings.append(
                    Finding("R1_KERNEL_WRAPPER", "imma_repack.hip", f"HIP_DEVICE: {kn} missing or broken call to {MIXED_PREQ_EXEC}")
                )
                continue
            for mi in range(idx_k):
                if f"y{mi}" not in kblk or f"no{mi}" not in kblk:
                    findings.append(
                        Finding("R1_KERNEL_MAT_PAIRING", "imma_repack.hip", f"HIP_DEVICE: {kn} missing matrix {mi} y{mi}/no{mi} binding")
                    )

    return findings


# ---------------------------------------------------------------------------
# R2 Auditor: `seams.cpp` HIP mixed prequant dispatch widened to `n <= 16`
# ---------------------------------------------------------------------------
def _extract_seams_mixed_dispatch_block(code: str) -> Optional[str]:
    m = re.search(r"imma_mixed_u4u8_decode_prequant\s*\(", code)
    if not m:
        return None
    # Enclosing `if (ok_m && !any_smooth && ...)` block
    start = code.rfind("if (ok_m && !any_smooth", 0, m.start())
    if start < 0:
        start = max(0, m.start() - 1800)
    open_b = code.find("{", start)
    if open_b < 0 or open_b > m.start():
        return code[start : min(len(code), m.end() + 600)]
    close_b = find_matching_delim(code, open_b, "{", "}")
    if close_b < 0:
        return None
    # Include preceding `max_inline_rows` declaration lines for full context
    ctx_start = max(0, code.rfind("mixed_r4_on", 0, start) - 60)
    return code[ctx_start : close_b + 1]


def audit_r2_seams_mixed_r16(seams_src: str) -> List[Finding]:
    findings: List[Finding] = []
    clean = strip_comments(seams_src)
    expanded: Dict[str, str] = {}
    for mname, macros in MODES.items():
        text, errs = preprocess_mode(clean, macros)
        if errs:
            findings.append(Finding("R2_PP_BALANCE", "seams.cpp", f"{mname}: {errs[0]}"))
        expanded[mname] = text

    for mname in ("HIP_DEVICE", "HIP_CXX_HOST"):
        blk = _extract_seams_mixed_dispatch_block(expanded[mname])
        if not blk:
            findings.append(
                Finding("R2_SEAMS_BLOCK_MISSING", "seams.cpp", f"{mname}: cannot locate mixed prequant dispatch block")
            )
            continue

        # Outer guard must keep `!any_smooth`, `n_in == 2048`, `count >= 2 && count <= 5`, and allow n up to 16!
        outer_m = re.search(r"\bif\s*\(([^)]*!any_smooth[^)]*)\)", blk)
        if not outer_m:
            findings.append(
                Finding("R2_SEAMS_SMOOTH_GUARD", "seams.cpp", f"{mname}: missing `!any_smooth` outer guard on mixed dispatch")
            )
        else:
            cond = outer_m.group(1)
            if "n_in == 2048" not in cond or not re.search(r"count\s*>=\s*2\s*&&\s*count\s*<=\s*5", cond):
                findings.append(
                    Finding("R2_SEAMS_SHAPE_GUARD", "seams.cpp", f"{mname}: outer guard lost n_in==2048 or count in [2..5]")
                )

        def _var_reaches_16(scope_text: str, token: str) -> bool:
            if token == "16":
                return True
            if re.fullmatch(r"\d+", token):
                return int(token) >= 16
            decls = list(re.finditer(rf"\b{re.escape(token)}\s*=\s*([^;]+);", scope_text))
            if not decls:
                return False
            rhs = decls[-1].group(1)
            return bool(re.search(r"\b16\b", rhs))

        # Check effective max rows for outer guard AND inner prequant guard independently (never let inner mask outer!)
        preq_pos = blk.find("imma_mixed_u4u8_decode_prequant")
        outer_cap_tok = None
        if outer_m:
            oc = re.search(r"\bn\s*<=\s*([A-Za-z_]\w*|\d+)\b", outer_m.group(1))
            if oc:
                outer_cap_tok = oc.group(1)
            preamble = blk[: outer_m.start()]
            if not (outer_cap_tok and _var_reaches_16(preamble, outer_cap_tok)):
                findings.append(
                    Finding(
                        "R2_SEAMS_OUTER_CAP_8",
                        "seams.cpp",
                        f"{mname}: outer mixed dispatch cap `{outer_cap_tok}` does not reach 16",
                    )
                )

        # Locate enclosing inner `if (...mixed_preq_min...)` anywhere between outer_m and preq_pos (no fragile 600-byte cutoff)
        search_start = outer_m.end() if outer_m else 0
        inner_guards = list(re.finditer(r"\bif\s*\(([^)]*mixed_preq_min[^)]*)\)", blk[search_start:preq_pos]))
        if not inner_guards:
            findings.append(
                Finding(
                    "R2_SEAMS_PREQ_CAP_MISSING",
                    "seams.cpp",
                    f"{mname}: missing inner `mixed_preq_min` dispatch guard before imma_mixed_u4u8_decode_prequant",
                )
            )
        else:
            inner_cond = inner_guards[-1].group(1)
            ic = re.search(r"\bn\s*<=\s*([A-Za-z_]\w*|\d+)\b", inner_cond)
            inner_cap_tok = ic.group(1) if ic else None
            scope_before_inner = blk[: search_start + inner_guards[-1].start()]
            if inner_cap_tok == "8":
                findings.append(
                    Finding(
                        "R2_SEAMS_PREQ_CAP_8",
                        "seams.cpp",
                        f"{mname}: inner `mixed_preq_min` guard still restricts `n <= 8` instead of `n <= 16`",
                    )
                )
            elif not (inner_cap_tok and _var_reaches_16(scope_before_inner, inner_cap_tok)):
                findings.append(
                    Finding(
                        "R2_SEAMS_PREQ_CAP_8",
                        "seams.cpp",
                        f"{mname}: inner `mixed_preq_min` cap `{inner_cap_tok}` does not reach 16",
                    )
                )

        # Safety: `imma_mixed_u4u8_decode_prequant` return value MUST gate `return true;`
        if not re.search(r"imma_mixed_u4u8_decode_prequant\s*\([^;]*\)\s*\)\s*\{\s*return\s+true\s*;", blk, re.S):
            findings.append(
                Finding(
                    "R2_SEAMS_FALLBACK_CONTRACT",
                    "seams.cpp",
                    f"{mname}: must only `return true` when `imma_mixed_u4u8_decode_prequant(...)` succeeds",
                )
            )

    # MUSA zero-regression: MUSA_DEVICE must NOT widen outer or inner mixed prequant cap to 16
    musa_blk = _extract_seams_mixed_dispatch_block(expanded["MUSA_DEVICE"])
    if musa_blk:
        preq_pos = musa_blk.find("imma_mixed_u4u8_decode_prequant")
        if preq_pos >= 0:
            if re.search(r"\b16\b", musa_blk[:preq_pos]):
                findings.append(
                    Finding(
                        "R2_SEAMS_MUSA_LEAK",
                        "seams.cpp",
                        "MUSA_DEVICE leaked HIP 16-row mixed prequant cap (must remain <= 8 on MUSA)",
                    )
                )

    return findings


# ---------------------------------------------------------------------------
# R3 Auditor: `imma_reduce4_u32_*_smem` HIP __shfl_xor_sync + Full-File WAR Audit
# ---------------------------------------------------------------------------
def _extract_shared_unions(body: str) -> List[Tuple[str, List[str]]]:
    """Return list of (union_var_name, [member_names]) for `__shared__ union { ... } var;`."""
    unions: List[Tuple[str, List[str]]] = []
    for m in re.finditer(r"__shared__\s+union\s*\{", body):
        open_b = m.end() - 1
        close_b = find_matching_delim(body, open_b, "{", "}")
        if close_b < 0:
            continue
        vm = re.match(r"\s*([A-Za-z_]\w*)\s*;", body[close_b + 1 :])
        if not vm:
            continue
        var_name = vm.group(1)
        ucontent = body[open_b + 1 : close_b]
        # Extract top-level field names inside union body
        fields: List[str] = []
        depth = 0
        cur_stmt: List[str] = []
        for ch in ucontent:
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
            elif ch == ";" and depth == 0:
                stmt = "".join(cur_stmt).strip()
                cur_stmt = []
                fm = re.search(r"([A-Za-z_]\w*)\s*(?:\[[^\]]*\]\s*)*$", stmt)
                if fm:
                    fields.append(fm.group(1))
                continue
            if depth == 0:
                cur_stmt.append(ch)
        if len(fields) >= 2:
            unions.append((var_name, fields))
    return unions


def _has_sync_between(segment: str) -> bool:
    """True if `segment` contains an unconditional top-level `__syncthreads()` (not buried inside `if (...)`)."""
    # Remove any `if (...) { ... }` blocks from segment so conditional syncs cannot masquerade as unconditional!
    i = 0
    n = len(segment)
    top_level: List[str] = []
    while i < n:
        m = re.match(r"\bif\s*\(", segment[i:])
        if m:
            open_p = i + m.end() - 1
            close_p = find_matching_delim(segment, open_p, "(", ")")
            if close_p < 0:
                break
            j = close_p + 1
            while j < n and segment[j].isspace():
                j += 1
            if j < n and segment[j] == "{":
                close_b = find_matching_delim(segment, j, "{", "}")
                if close_b < 0:
                    break
                i = close_b + 1
                # Also skip optional `else { ... }` / `else stmt;`
                while i < n:
                    em = re.match(r"\s*else\b", segment[i:])
                    if not em:
                        break
                    k = i + em.end()
                    while k < n and segment[k].isspace():
                        k += 1
                    if k < n and segment[k] == "{":
                        cb = find_matching_delim(segment, k, "{", "}")
                        if cb < 0:
                            break
                        i = cb + 1
                    else:
                        semi = segment.find(";", k)
                        i = (semi + 1) if semi >= 0 else n
                continue
            else:
                semi = segment.find(";", j)
                i = (semi + 1) if semi >= 0 else n
                continue
        top_level.append(segment[i])
        i += 1
    return bool(re.search(r"\b__syncthreads\s*\(\s*\)", "".join(top_level)))


def audit_r3_reduce4_shfl_and_war(repack_src: str) -> List[Finding]:
    findings: List[Finding] = []
    clean = strip_comments(repack_src)
    expanded: Dict[str, str] = {}
    for mname, macros in MODES.items():
        text, errs = preprocess_mode(clean, macros)
        if errs:
            findings.append(Finding("R3_PP_BALANCE", "imma_repack.hip", f"{mname}: {errs[0]}"))
        expanded[mname] = text

    # 1. Helper definitions in HIP_DEVICE vs MUSA_DEVICE
    hip_dev = expanded["HIP_DEVICE"]
    musa_dev = expanded["MUSA_DEVICE"]

    for fn_name, expected_vars in ((REDUCE4_SINGLE, ("v",)), (REDUCE4_PAIR, ("a", "b"))):
        hblk = extract_function_block(hip_dev, fn_name)
        if not hblk:
            findings.append(Finding("R3_HIP_HELPER_MISSING", "imma_repack.hip", f"HIP_DEVICE: missing {fn_name}"))
        else:
            if "__syncthreads()" in hblk or re.search(r"\bs(?:256|512)\s*\[", hblk):
                findings.append(
                    Finding(
                        "R3_HIP_STILL_SMEM",
                        "imma_repack.hip",
                        f"HIP_DEVICE {fn_name} still uses SMEM or __syncthreads() instead of 0-barrier __shfl_xor_sync",
                    )
                )
            for v in expected_vars:
                has_1 = bool(re.search(rf"__shfl_xor_sync\s*\([^,]+,\s*{v}\s*,\s*1\s*\)", hblk))
                has_2 = bool(re.search(rf"__shfl_xor_sync\s*\([^,]+,\s*{v}\s*,\s*2\s*\)", hblk))
                if not (has_1 and has_2):
                    findings.append(
                        Finding(
                            "R3_HIP_SHFL_MASKS",
                            "imma_repack.hip",
                            f"HIP_DEVICE {fn_name} missing __shfl_xor_sync mask 1 ({has_1}) or 2 ({has_2}) on `{v}`",
                        )
                    )

        mblk = extract_function_block(musa_dev, fn_name)
        if not mblk:
            findings.append(Finding("R3_MUSA_HELPER_MISSING", "imma_repack.hip", f"MUSA_DEVICE: missing {fn_name}"))
        else:
            if "__shfl_xor_sync" in mblk:
                findings.append(
                    Finding(
                        "R3_MUSA_SHFL_LEAK",
                        "imma_repack.hip",
                        f"MUSA_DEVICE {fn_name} leaked __shfl_xor_sync (must preserve SMEM+barrier on MUSA)",
                    )
                )
            if len(re.findall(r"\b__syncthreads\s*\(\s*\)", mblk)) < 2:
                findings.append(
                    Finding(
                        "R3_MUSA_SMEM_BROKEN",
                        "imma_repack.hip",
                        f"MUSA_DEVICE {fn_name} lost its 2 SMEM reduction __syncthreads() barriers",
                    )
                )

    # 2. Full-file adversarial union-SMEM WAR barrier audit in HIP_DEVICE!
    # Because imma_reduce4_u32_*_smem no longer provides __syncthreads() on HIP,
    # EVERY kernel that:
    #   (a) reads/uses union member A (e.g. sm.sx / buf.s_lo) before reduce4, AND
    #   (b) writes union member B != A (e.g. sm.sv / sm.sr_a / buf.s_mix) after reduce4
    # MUST have an explicit convergent WAR __syncthreads() protecting EVERY execution path
    # between the last access to member A and the first write to member B:
    #   - Top-level (non-do_ba) path: unconditional __syncthreads() between last K-loop/member-A access and member-B write.
    #   - Conditional `if (do_ba) { ... }` path: if `do_ba` reads/writes member A (e.g. `imma_tree32_sum_u(sm.sx)`),
    #     the end of `if (do_ba)` MUST execute `__syncthreads()` BEFORE leaving the block (or an unconditional
    #     `__syncthreads()` MUST appear between `if (do_ba)` and the first write to member B)!
    call_pat = re.compile(r"\bimma_reduce4_u32_(?:pair_)?smem\s*\([^;]*\)\s*;")
    for fname, line_no, body in iter_all_function_blocks(hip_dev):
        unions = _extract_shared_unions(body)
        if not unions:
            continue
        calls = list(call_pat.finditer(body))
        if not calls:
            continue
        first_call = calls[0].start()
        last_call = calls[-1].end()
        pre_code = body[:first_call]
        post_code = body[last_call:]

        for uvar, members in unions:
            # Find which union member(s) are WRITTEN after reduce4 (before any post-reduce4 __syncthreads)
            post_sync_m = re.search(r"\b__syncthreads\s*\(\s*\)", post_code)
            post_before_sync = post_code[: post_sync_m.start()] if post_sync_m else post_code
            written_post: List[Tuple[str, int]] = []
            for mem in members:
                wm = re.search(rf"\b{re.escape(uvar)}\.{re.escape(mem)}\s*(?:\[[^\]]*\]\s*)*=(?!=)", post_before_sync)
                if wm:
                    written_post.append((mem, wm.start()))
            if not written_post:
                continue

            # Find last use of ANY OTHER union member before reduce4
            other_mems = [m for m in members if all(m != wp[0] for wp in written_post)]
            if not other_mems:
                continue
            other_pat = re.compile(rf"\b{re.escape(uvar)}\.(?:{'|'.join(re.escape(m) for m in other_mems)})\b")
            pre_uses = list(other_pat.finditer(pre_code))
            if not pre_uses:
                continue

            # Case 1: Check `if (do_ba) { ... }` blocks touching `other_mems` in pre_code!
            for dm in re.finditer(r"\bif\s*\(\s*do_ba\s*\)\s*\{", pre_code):
                db_open = dm.end() - 1
                db_close = find_matching_delim(pre_code, db_open, "{", "}")
                if db_close < 0:
                    continue
                do_ba_body = pre_code[db_open + 1 : db_close]
                ba_uses = list(other_pat.finditer(do_ba_body))
                if not ba_uses:
                    continue
                # Between last other_mem access inside do_ba and end of do_ba, OR between end of do_ba and post write,
                # there MUST be a convergent __syncthreads()!
                tail_in_doba = do_ba_body[ba_uses[-1].end() :]
                between_doba_and_write = pre_code[db_close + 1 :]
                if not (_has_sync_between(tail_in_doba) or _has_sync_between(between_doba_and_write)):
                    findings.append(
                        Finding(
                            "R3_WAR_DOBA_RACE",
                            "imma_repack.hip",
                            f"{fname} (L{line_no}): `if (do_ba)` accesses {uvar}.{other_mems} without trailing WAR "
                            f"__syncthreads() before writing {uvar}.{[w[0] for w in written_post]} after 0-barrier reduce4!",
                        )
                    )

            # Case 2: Check top-level (non-do_ba) path: find last access OUTSIDE `if (do_ba) { ... }`
            doba_spans: List[Tuple[int, int]] = []
            for dm in re.finditer(r"\bif\s*\(\s*do_ba\s*\)\s*\{", pre_code):
                dc = find_matching_delim(pre_code, dm.end() - 1, "{", "}")
                if dc >= 0:
                    doba_spans.append((dm.start(), dc + 1))

            def _in_doba(pos: int) -> bool:
                return any(a <= pos < b for a, b in doba_spans)

            non_doba_uses = [u for u in pre_uses if not _in_doba(u.start())]
            if non_doba_uses:
                seg_after_last = pre_code[non_doba_uses[-1].end() :]
                if not _has_sync_between(seg_after_last):
                    findings.append(
                        Finding(
                            "R3_WAR_UNION_RACE",
                            "imma_repack.hip",
                            f"{fname} (L{line_no}): missing unconditional WAR __syncthreads() between last "
                            f"{uvar}.{other_mems} access and {uvar}.{[w[0] for w in written_post]} write after 0-barrier reduce4!",
                        )
                    )

    return findings


# ---------------------------------------------------------------------------
# R4 Auditor: Live `hipcc --offload-arch=gfx1030 -O3 --cuda-device-only -S`
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class KernelIsaStats:
    name: str
    vgpr: int
    sgpr: int
    lds: int
    spill: int
    ds_swizzle: int
    dot4: int
    s_barrier: int


def compile_gfx1030_isa(src_path: Path, target_regexes: Sequence[str]) -> Tuple[Dict[str, KernelIsaStats], Optional[str]]:
    hipcc = shutil.which("hipcc") or "/opt/rocm/bin/hipcc"
    if not Path(hipcc).exists():
        raise unittest.SkipTest("hipcc not available on host")
    with tempfile.TemporaryDirectory(prefix="wave_r10c_isa_") as td:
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
            return {}, f"hipcc failed rc={res.returncode}: {(res.stderr or res.stdout)[-1600:]}"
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
            ds_swizzle=len(re.findall(r"\bds_swizzle_b32\b", body)),
            dot4=len(re.findall(r"\bv_dot4_u32_u8\b", body)),
            s_barrier=len(re.findall(r"\bs_barrier\b", body)),
        )
    return stats, None


# ---------------------------------------------------------------------------
# R5 Oracles: Constrained Combinatorial Contract Table + 0-ULP Numerical Model
# ---------------------------------------------------------------------------
def f32(x: float) -> float:
    if math.isnan(x) or math.isinf(x):
        return x
    if abs(x) > 3.4028234663852886e38:
        return math.copysign(float("inf"), x)
    return struct.unpack("<f", struct.pack("<f", x))[0]


@dataclass(frozen=True)
class MockMat:
    n_in: int
    n_out: int
    n_out_padded: int
    is_u4: bool
    is_u3: bool = False
    out_scale: float = 1.0
    has_base: bool = True
    has_y: bool = True


def mixed_preq_dispatch_oracle(
    mats: Sequence[MockMat],
    cx_rows: int,
    cx_n_in: int = 2048,
    cx_valid: bool = True,
    stream_valid: bool = True,
    u8_first: bool = True,
) -> Tuple[bool, Optional[Tuple[int, int, int, Tuple[int, ...]]]]:
    """
    Contract outcome signature for `imma_mixed_u4u8_decode_prequant`:
      Returns `(accepted, (R, total_nb, grid_y, ordered_matrix_indices))` or `(False, None)`.
    """
    if not cx_valid or not stream_valid:
        return (False, None)
    if cx_n_in != 2048 or cx_rows < 1 or cx_rows > 16:
        return (False, None)
    count = len(mats)
    if count < 2 or count > 5:
        return (False, None)
    nb: List[int] = []
    for m in mats:
        if not m.has_base or not m.has_y or m.n_in != 2048 or m.n_out < 1 or m.is_u3:
            return (False, None)
        np = m.n_out_padded if m.n_out_padded > 0 else m.n_out
        if (np & 63) != 0 or np < m.n_out:
            return (False, None)
        nb.append(np >> 6)
    total_nb = sum(nb)
    if total_nb <= 0:
        return (False, None)
    if u8_first:
        order = tuple([i for i, m in enumerate(mats) if not m.is_u4] + [i for i, m in enumerate(mats) if m.is_u4])
    else:
        order = tuple(range(count))
    if cx_rows >= 5:
        r = 8
    elif cx_rows >= 3:
        r = 4
    else:
        r = 2
    gy = (cx_rows + r - 1) // r
    return (True, (r, total_nb, gy, order))


def simulate_mixed_prequant_kernel(
    mats_data: Sequence[dict],
    x_u8: List[List[int]],
    x_scales: List[float],
    rows: int,
    r_tile: int,
    fault_mode: str = "none",
) -> Tuple[List[List[float]], List[int]]:
    """
    Exact bit-level simulator of 2D-grid `imma_mixed{N}_u4u8_prequant_rN_kernel<R>`.
    Allocates canary guard rows `[rows .. rows + 3]` and padded cols `[n_out .. n_out_padded - 1]`
    to detect any OOB write, missing row_base shift, or padded-vs-logical stride bug.
    """
    k_len = 2048
    x_sums = [sum(row) for row in x_u8]
    grid_y = (rows + r_tile - 1) // r_tile

    canary_val = -99999.25
    outputs: List[List[float]] = []
    canary_starts: List[int] = []
    for md in mats_data:
        ldo = md["n_out"]
        # Allocate (rows + 4) * max(n_out, n_out_padded) with distinct canary sentinels
        stride_alloc = max(ldo, md["n_out_padded"])
        buf = [canary_val] * ((rows + 4) * stride_alloc)
        outputs.append(buf)
        canary_starts.append(rows * ldo)

    for mi, md in enumerate(mats_data):
        is_u4 = md["is_u4"]
        n_out = md["n_out"]
        n_pad = md["n_out_padded"]
        w_q = md["w_q"]
        w_sc = md["w_scales"]
        w_su = md["w_sums"]
        os_val = md["out_scale"]
        nb = n_pad // 64
        out_buf = outputs[mi]

        for by in range(grid_y):
            row_base = 0 if fault_mode == "drop_row_base" else by * r_tile
            if row_base >= rows:
                continue
            rem = min(r_tile, rows - row_base)
            # Load chunked x with 0x80 OOB fill
            sx_rows: List[List[int]] = []
            for r in range(r_tile):
                if r < rem:
                    sx_rows.append(x_u8[row_base + r])
                else:
                    sx_rows.append([128] * k_len)

            for b64 in range(nb):
                for r64 in range(64):
                    mr = b64 * 64 + r64
                    if mr >= n_out:
                        continue
                    ws = f32(w_sc[mr] * os_val)
                    wsu = w_su[mr]
                    ldo = n_pad if fault_mode == "use_padded_stride" else n_out
                    for r in range(r_tile):
                        if fault_mode != "drop_rem_guard" and r >= rem:
                            continue
                        ri = row_base + r
                        if ri >= len(x_scales):
                            # Simulates OOB read/write into canary space when rem guard dropped
                            out_buf[ri * ldo + mr] = 12345.0
                            continue
                        dot_u = 0
                        w_row = w_q[mr]
                        xr = sx_rows[r]
                        for kk in range(k_len):
                            dot_u += w_row[kk] * xr[kk]
                        xsu = x_sums[ri]
                        if is_u4:
                            sd = dot_u - (wsu << 7) - (xsu << 3) + (k_len << 10)
                        else:
                            sd = dot_u - ((wsu + xsu) << 7) + k_len * 16384
                        val = f32(f32(float(sd)) * f32(ws * x_scales[ri]))
                        out_buf[ri * ldo + mr] = val
    return outputs, canary_starts


def reference_mixed_gemm(mats_data: Sequence[dict], x_u8: List[List[int]], x_scales: List[float]) -> List[List[float]]:
    k_len = 2048
    x_sums = [sum(row) for row in x_u8]
    ref_all: List[List[float]] = []
    for md in mats_data:
        is_u4 = md["is_u4"]
        n_out = md["n_out"]
        w_q = md["w_q"]
        w_sc = md["w_scales"]
        w_su = md["w_sums"]
        os_val = md["out_scale"]
        out = [0.0] * (len(x_u8) * n_out)
        for ri, xr in enumerate(x_u8):
            xsu = x_sums[ri]
            for mr in range(n_out):
                dot_u = sum(w_q[mr][kk] * xr[kk] for kk in range(k_len))
                ws = f32(w_sc[mr] * os_val)
                wsu = w_su[mr]
                if is_u4:
                    sd = dot_u - (wsu << 7) - (xsu << 3) + (k_len << 10)
                else:
                    sd = dot_u - ((wsu + xsu) << 7) + k_len * 16384
                out[ri * n_out + mr] = f32(f32(float(sd)) * f32(ws * x_scales[ri]))
        ref_all.append(out)
    return ref_all


# ---------------------------------------------------------------------------
# Golden Minimal Fixtures for 0-FP & 18-Mutant Kill Matrix Verification
# ---------------------------------------------------------------------------
GOLDEN_REPACK_FIXTURE = r"""
#if defined(__HIP_DEVICE_COMPILE__)
__device__ __forceinline__ void imma_reduce4_u32_smem(unsigned int& v, uint32_t* s256) {
    (void)s256;
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
}
__device__ __forceinline__ void imma_reduce4_u32_pair_smem(unsigned int& a, unsigned int& b, uint32_t* s512) {
    (void)s512;
    a += __shfl_xor_sync(0xffffffffu, a, 1);
    a += __shfl_xor_sync(0xffffffffu, a, 2);
    b += __shfl_xor_sync(0xffffffffu, b, 1);
    b += __shfl_xor_sync(0xffffffffu, b, 2);
}
#else
__device__ __forceinline__ void imma_reduce4_u32_smem(unsigned int& v, uint32_t* s256) {
    const int tid = int(threadIdx.x);
    s256[tid] = v;
    __syncthreads();
    if ((tid & 3) == 0) v = (s256[tid] + s256[tid + 1]) + (s256[tid + 2] + s256[tid + 3]);
    __syncthreads();
}
__device__ __forceinline__ void imma_reduce4_u32_pair_smem(unsigned int& a, unsigned int& b, uint32_t* s512) {
    const int tid = int(threadIdx.x);
    s512[tid] = a;
    s512[256 + tid] = b;
    __syncthreads();
    if ((tid & 3) == 0) {
        a = (s512[tid] + s512[tid + 1]) + (s512[tid + 2] + s512[tid + 3]);
        b = (s512[256 + tid] + s512[256 + tid + 1]) + (s512[256 + tid + 2] + s512[256 + tid + 3]);
    }
    __syncthreads();
}
#endif

template <int R>
__device__ __forceinline__ void
exec_c64_fw256_tile_2048_prequant_rN(bool is_u4, const void* base, size_t scales_off, size_t wsums_off,
                                     float* y, int logical_n_out, float out_scale, int b64, int rows,
                                     uint32_t* sx,
                                     const uint32_t* x_u32, const float* x_scales, const uint32_t* x_sums) {
    const int row_base = int(blockIdx.y) * R;
    if (row_base >= rows) return;
    const int rem = min(R, rows - row_base);
    x_u32 += size_t(row_base) * 512u;
    x_scales += row_base;
    x_sums += row_base;
    y += size_t(row_base) * size_t(logical_n_out);
    const int tid = int(threadIdx.x);
    const int k4 = tid & 3;
    sx[tid] = (0 < rem) ? x_u32[tid] : 0x80808080u;
    __syncthreads();
    unsigned int acc0 = 0u, acc1 = 0u;
    __syncthreads();
    imma_reduce4_u32_pair_smem(acc0, acc1, sx);
    if (k4 == 0) {
        const int mr = b64 * 64 + (tid >> 2);
        if (mr < logical_n_out) {
            if (0 < rem) y[size_t(0) * size_t(logical_n_out) + size_t(mr)] = float(acc0) * x_scales[0] + float(x_sums[0]);
        }
    }
}

template <int R>
__global__ void sample_union_doba_kernel(bool do_ba, float* out) {
    __shared__ union {
        uint32_t sx[512];
        float sv[R][64];
    } sm;
    const int tid = int(threadIdx.x);
    unsigned int acc0 = sm.sx[tid], acc1 = 0u;
    __syncthreads();
    if (do_ba) {
        if (tid < 32) sm.sx[tid] = acc0;
        __syncthreads();
        if (tid == 0) out[0] = float(sm.sx[0]);
        __syncthreads();
    }
    imma_reduce4_u32_pair_smem(acc0, acc1, sm.sx);
    if ((tid & 3) == 0) sm.sv[0][tid >> 2] = float(acc0);
    __syncthreads();
}

template <int R>
__global__ void imma_mixed2_u4u8_prequant_rN_kernel(const uint32_t* x_u32, const float* x_scales, const uint32_t* x_sums, int rows,
                                                    const void* b0, size_t sc0, size_t ws0, float* y0, int no0, int nb0, float os0, bool u4_0,
                                                    const void* b1, size_t sc1, size_t ws1, float* y1, int no1, int nb1, float os1, bool u4_1) {
    __shared__ uint32_t sx[512];
    exec_c64_fw256_tile_2048_prequant_rN<R>(u4_0, b0, sc0, ws0, y0, no0, os0, 0, rows, sx, x_u32, x_scales, x_sums);
}
template <int R>
__global__ void imma_mixed3_u4u8_prequant_rN_kernel(const uint32_t* x_u32, const float* x_scales, const uint32_t* x_sums, int rows,
                                                    const void* b0, size_t sc0, size_t ws0, float* y0, int no0, int nb0, float os0, bool u4_0,
                                                    const void* b1, size_t sc1, size_t ws1, float* y1, int no1, int nb1, float os1, bool u4_1,
                                                    const void* b2, size_t sc2, size_t ws2, float* y2, int no2, int nb2, float os2, bool u4_2) {
    __shared__ uint32_t sx[512];
    exec_c64_fw256_tile_2048_prequant_rN<R>(u4_0, b0, sc0, ws0, y0, no0, os0, 0, rows, sx, x_u32, x_scales, x_sums);
}
template <int R>
__global__ void imma_mixed4_u4u8_prequant_rN_kernel(const uint32_t* x_u32, const float* x_scales, const uint32_t* x_sums, int rows,
                                                    const void* b0, size_t sc0, size_t ws0, float* y0, int no0, int nb0, float os0, bool u4_0,
                                                    const void* b1, size_t sc1, size_t ws1, float* y1, int no1, int nb1, float os1, bool u4_1,
                                                    const void* b2, size_t sc2, size_t ws2, float* y2, int no2, int nb2, float os2, bool u4_2,
                                                    const void* b3, size_t sc3, size_t ws3, float* y3, int no3, int nb3, float os3, bool u4_3) {
    __shared__ uint32_t sx[512];
    exec_c64_fw256_tile_2048_prequant_rN<R>(u4_0, b0, sc0, ws0, y0, no0, os0, 0, rows, sx, x_u32, x_scales, x_sums);
}
template <int R>
__global__ void imma_mixed5_u4u8_prequant_rN_kernel(const uint32_t* x_u32, const float* x_scales, const uint32_t* x_sums, int rows,
                                                    const void* b0, size_t sc0, size_t ws0, float* y0, int no0, int nb0, float os0, bool u4_0,
                                                    const void* b1, size_t sc1, size_t ws1, float* y1, int no1, int nb1, float os1, bool u4_1,
                                                    const void* b2, size_t sc2, size_t ws2, float* y2, int no2, int nb2, float os2, bool u4_2,
                                                    const void* b3, size_t sc3, size_t ws3, float* y3, int no3, int nb3, float os3, bool u4_3,
                                                    const void* b4, size_t sc4, size_t ws4, float* y4, int no4, int nb4, float os4, bool u4_4) {
    __shared__ uint32_t sx[512];
    exec_c64_fw256_tile_2048_prequant_rN<R>(u4_0, b0, sc0, ws0, y0, no0, os0, 0, rows, sx, x_u32, x_scales, x_sums);
}

bool imma_mixed_u4u8_decode_prequant(const ImmaGrMatDesc* mats, float* const* ys, int count,
                                     const ImmaCompactX& cx, void* stream) {
    if (!mats || !ys || !cx.x_u32 || !cx.x_scales || !cx.x_sums || !stream) return false;
    if (cx.n_in != 2048 || cx.rows < 1 || cx.rows > 16) return false;
    if (count < 2 || count > 5) return false;
    int total_nb = 0;
    for (int i = 0; i < count; ++i) {
        const auto& m = mats[i];
        if (!m.base || !ys[i] || m.n_in != 2048 || m.n_out < 1 || m.is_u3) return false;
        const int np = (m.n_out_padded > 0) ? m.n_out_padded : m.n_out;
        if ((np & 63) != 0 || np < m.n_out) return false;
        total_nb += (np >> 6);
    }
    auto launch_preq = [&](auto r_tag) {
        constexpr int R = decltype(r_tag)::value;
        const dim3 grid_p(unsigned(total_nb), unsigned((cx.rows + R - 1) / R));
        if (count == 2) { imma_mixed2_u4u8_prequant_rN_kernel<R><<<grid_p, 256, 0, s>>>(); return true; }
        if (count == 3) { imma_mixed3_u4u8_prequant_rN_kernel<R><<<grid_p, 256, 0, s>>>(); return true; }
        if (count == 4) { imma_mixed4_u4u8_prequant_rN_kernel<R><<<grid_p, 256, 0, s>>>(); return true; }
        imma_mixed5_u4u8_prequant_rN_kernel<R><<<grid_p, 256, 0, s>>>();
        return true;
    };
    if (cx.rows >= 5) return launch_preq(std::integral_constant<int, 8>{});
    if (cx.rows >= 3) return launch_preq(std::integral_constant<int, 4>{});
    return launch_preq(std::integral_constant<int, 2>{});
}
"""

GOLDEN_SEAMS_FIXTURE = r"""
bool dummy_mixed_dispatch() {
    static const bool mixed_r4_on = true;
    static const bool mixed_r8_on = true;
#if defined(STRATA_USE_HIP)
    const int max_mixed_rows = 16;
#else
    const int max_mixed_rows = mixed_r8_on ? 8 : (mixed_r4_on ? 4 : 2);
#endif
    if (ok_m && !any_smooth && n >= 1 && n <= max_mixed_rows && n_in == 2048 && count >= 2 && count <= 5 && e->xn_) {
        static const int mixed_preq_min = 2;
#if defined(STRATA_USE_HIP)
        if (n >= mixed_preq_min && n <= 16) {
#else
        if (n >= mixed_preq_min && n <= 8) {
#endif
            if (have_cx && gm::imma_mixed_u4u8_decode_prequant(mats, ys, count, cx, e->st_)) {
                return true;
            }
        }
        if (n <= 8 && gm::imma_mixed_u4u8_decode(mats, ys, count, e->xn_, n, e->st_)) {
            return true;
        }
    }
    return false;
}
"""


# ---------------------------------------------------------------------------
# Unit Test Suite (Constrained Combinatorial Table-Driven + Live ISA + Mutants)
# ---------------------------------------------------------------------------
class WaveR10CMixedRepackAdversarialTest(unittest.TestCase):
    repack_src: str
    seams_src: str

    @classmethod
    def setUpClass(cls) -> None:
        cls.repack_src = SRC_REPACK.read_text(encoding="utf-8")
        cls.seams_src = SRC_SEAMS.read_text(encoding="utf-8")

    # Subset {R1}: Mixed Prequant R16 Host Guards, 2D Grid, Pointer Shifting & MUSA Balance
    def test_r1_mixed_prequant_r16_contract(self) -> None:
        findings = audit_r1_mixed_prequant_r16(self.repack_src)
        self.assertEqual(
            findings,
            [],
            "R1 violations in imma_repack.hip:\n" + "\n".join(f"  [{f.rule}] {f.detail}" for f in findings),
        )

    # Subset {R2}: Seams HIP Mixed Prequant Dispatch up to n <= 16 + MUSA Isolation
    def test_r2_seams_hip_mixed_prequant_r16_dispatch(self) -> None:
        findings = audit_r2_seams_mixed_r16(self.seams_src)
        self.assertEqual(
            findings,
            [],
            "R2 violations in seams.cpp:\n" + "\n".join(f"  [{f.rule}] {f.detail}" for f in findings),
        )

    # Subset {R3}: imma_reduce4_u32_* HIP 0-Barrier __shfl_xor_sync + Full-File Union-SMEM WAR Audit
    def test_r3_reduce4_hip_shfl_and_union_war_barriers(self) -> None:
        findings = audit_r3_reduce4_shfl_and_war(self.repack_src)
        self.assertEqual(
            findings,
            [],
            "R3 violations in imma_repack.hip:\n" + "\n".join(f"  [{f.rule}] {f.detail}" for f in findings),
        )

    # Subset {R1, R3, R4}: Live gfx1030 hipcc ISA & VGPR/Spill/LDS/ds_swizzle Gate
    def test_r4_live_gfx1030_isa_and_vgpr_gate(self) -> None:
        targets = (
            r"imma_mixed2_u4u8_prequant_rN_kernelILi[48]E",
            r"imma_mixed5_u4u8_prequant_rN_kernelILi[48]E",
            r"imma_u8_c64_fw_rN_kernelILi128ELb1ELi8ELi512E(?:Lb0)?E",
            r"imma_u8_c64_fw_rN_kernelILi256ELb1ELi16ELi512E(?:Lb0)?E",
        )
        stats, err = compile_gfx1030_isa(SRC_REPACK, targets)
        self.assertIsNone(err, f"Live hipcc compile failed for imma_repack.hip:\n{err}")

        # Compact table-driven ISA contract assertions:
        # (regex, label, max_vgpr, max_lds, require_ds_swizzle)
        isa_table: Tuple[Tuple[str, str, int, int, bool], ...] = (
            # Wave R17-C + R19-B2a2: HIP R==4 uses 1-pass 8 KiB LDS, R==8 uses 1-pass 16 KiB LDS (0 swap-barriers, 4 CTA/CU).
            (r"imma_mixed2_u4u8_prequant_rN_kernelILi4E", "mixed2_preq<4>", 64, 8192, True),
            (r"imma_mixed2_u4u8_prequant_rN_kernelILi8E", "mixed2_preq<8>", 64, 16384, True),
            (r"imma_mixed5_u4u8_prequant_rN_kernelILi4E", "mixed5_preq<4>", 64, 8192, True),
            (r"imma_mixed5_u4u8_prequant_rN_kernelILi8E", "mixed5_preq<8>", 64, 16384, True),
            (r"imma_u8_c64_fw_rN_kernelILi128ELb1ELi8ELi512E(?:Lb0)?E", "u8_c64_fw<128,true,8,512>", 80, 16384, False),
            (r"imma_u8_c64_fw_rN_kernelILi256ELb1ELi16ELi512E(?:Lb0)?E", "u8_c64_fw<256,true,16,512>", 80, 32768, False),
        )
        failures: List[str] = []
        for rx, label, max_vgpr, max_lds, req_swizzle in isa_table:
            matches = [st for nm, st in stats.items() if re.search(rx, nm)]
            if not matches:
                failures.append(f"{label}: kernel symbol NOT emitted in gfx1030 ISA")
                continue
            for st in matches:
                if st.spill != 0:
                    failures.append(f"{label}: private_segment_fixed_size={st.spill} != 0 (VGPR spill!)")
                if st.vgpr > max_vgpr:
                    failures.append(f"{label}: vgpr={st.vgpr} > {max_vgpr}")
                if st.lds > max_lds:
                    failures.append(f"{label}: lds={st.lds} > {max_lds}")
                if st.dot4 <= 0:
                    failures.append(f"{label}: v_dot4_u32_u8 count == 0")
                if req_swizzle and st.ds_swizzle <= 0:
                    failures.append(f"{label}: ds_swizzle_b32 == 0 (HIP reduce4 failed to lower to warp swizzle!)")
        self.assertEqual(failures, [], "R4 live gfx1030 ISA violations:\n  " + "\n  ".join(failures))

    # Subset {R1, R5}: Constrained Combinatorial Dispatch Table (Algorithm G axes)
    def test_r5_cct_dispatch_table_and_0ulp_numerical_oracle(self) -> None:
        gdn_mats = [MockMat(2048, 6144, 6144, True), MockMat(2048, 64, 64, False)]
        attn_mats = [
            MockMat(2048, 4096, 4096, True),
            MockMat(2048, 256, 256, False),
            MockMat(2048, 256, 256, False),
            MockMat(2048, 512, 512, False),
            MockMat(2048, 128, 128, False),
        ]
        trunc_mats = [MockMat(2048, 100, 128, True), MockMat(2048, 190, 192, False)]

        # Compact table: (case_id, mats, rows, n_in, cx_ok, st_ok, u8_first, expected_sig)
        cct_rows = [
            # Valid R16 boundaries (including odd/non-divisible 9, 10, 12, 13, 15, 16)
            ("gdn_r1", gdn_mats, 1, 2048, True, True, True, (True, (2, 97, 1, (1, 0)))),
            ("gdn_r2", gdn_mats, 2, 2048, True, True, True, (True, (2, 97, 1, (1, 0)))),
            ("gdn_r3", gdn_mats, 3, 2048, True, True, True, (True, (4, 97, 1, (1, 0)))),
            ("gdn_r8", gdn_mats, 8, 2048, True, True, True, (True, (8, 97, 1, (1, 0)))),
            ("gdn_r9_odd", gdn_mats, 9, 2048, True, True, True, (True, (8, 97, 2, (1, 0)))),
            ("gdn_r15_odd", gdn_mats, 15, 2048, True, True, True, (True, (8, 97, 2, (1, 0)))),
            ("gdn_r16_b8", gdn_mats, 16, 2048, True, True, True, (True, (8, 97, 2, (1, 0)))),
            ("attn5_r9_odd", attn_mats, 9, 2048, True, True, True, (True, (8, 82, 2, (1, 2, 3, 4, 0)))),
            ("attn5_r13_odd", attn_mats, 13, 2048, True, True, True, (True, (8, 82, 2, (1, 2, 3, 4, 0)))),
            ("attn5_r16_b8", attn_mats, 16, 2048, True, True, True, (True, (8, 82, 2, (1, 2, 3, 4, 0)))),
            ("attn5_r16_orig_order", attn_mats, 16, 2048, True, True, False, (True, (8, 82, 2, (0, 1, 2, 3, 4)))),
            ("trunc_r15_odd", trunc_mats, 15, 2048, True, True, True, (True, (8, 5, 2, (1, 0)))),
            # Adversarial fail-closed rejections
            ("reject_rows_0", gdn_mats, 0, 2048, True, True, True, (False, None)),
            ("reject_rows_17", gdn_mats, 17, 2048, True, True, True, (False, None)),
            ("reject_n_in_4096", gdn_mats, 16, 4096, True, True, True, (False, None)),
            ("reject_count_1", [gdn_mats[0]], 16, 2048, True, True, True, (False, None)),
            ("reject_count_6", attn_mats + [gdn_mats[1]], 16, 2048, True, True, True, (False, None)),
            ("reject_is_u3", [MockMat(2048, 256, 256, False, is_u3=True), gdn_mats[1]], 16, 2048, True, True, True, (False, None)),
            ("reject_unaligned_np", [MockMat(2048, 65, 65, True), gdn_mats[1]], 16, 2048, True, True, True, (False, None)),
            ("reject_np_lt_nout", [MockMat(2048, 128, 64, True), gdn_mats[1]], 16, 2048, True, True, True, (False, None)),
            ("reject_null_y", [MockMat(2048, 128, 128, True, has_y=False), gdn_mats[1]], 16, 2048, True, True, True, (False, None)),
            ("reject_null_cx", gdn_mats, 16, 2048, False, True, True, (False, None)),
            ("reject_null_stream", gdn_mats, 16, 2048, True, False, True, (False, None)),
        ]
        for cid, mats, rows, n_in, cx_ok, st_ok, u8_first, expected in cct_rows:
            with self.subTest(case=cid):
                got = mixed_preq_dispatch_oracle(mats, rows, n_in, cx_ok, st_ok, u8_first)
                self.assertEqual(got, expected)

        # 0-ULP bit-exact numerical + canary OOB verification across odd & full R16 shapes
        rng = random.Random(20261215)
        mats_data = [
            {
                "is_u4": True,
                "n_out": 70,  # deliberately non-multiple of 64 (padded to 128)!
                "n_out_padded": 128,
                "w_q": [[rng.randint(0, 15) for _ in range(2048)] for _ in range(70)],
                "w_scales": [f32(rng.uniform(0.01, 0.25)) for _ in range(70)],
                "w_sums": [],
                "out_scale": f32(0.75),
            },
            {
                "is_u4": False,
                "n_out": 95,  # deliberately non-multiple of 64 (padded to 128) & different logical_n_out!
                "n_out_padded": 128,
                "w_q": [[rng.randint(1, 255) for _ in range(2048)] for _ in range(95)],
                "w_scales": [f32(rng.uniform(0.005, 0.15)) for _ in range(95)],
                "w_sums": [],
                "out_scale": f32(1.25),
            },
        ]
        for md in mats_data:
            md["w_sums"] = [sum(row) for row in md["w_q"]]

        for rows in (9, 13, 15, 16):
            x_u8 = [[rng.randint(1, 255) for _ in range(2048)] for _ in range(rows)]
            x_scales = [f32(rng.uniform(0.01, 0.2)) for _ in range(rows)]
            ref = reference_mixed_gemm(mats_data, x_u8, x_scales)
            got, canary_starts = simulate_mixed_prequant_kernel(mats_data, x_u8, x_scales, rows, r_tile=8)
            for mi, md in enumerate(mats_data):
                active_len = rows * md["n_out"]
                self.assertEqual(got[mi][:active_len], ref[mi], f"0-ULP mismatch rows={rows} mat={mi}")
                self.assertTrue(
                    all(v == -99999.25 for v in got[mi][canary_starts[mi] :]),
                    f"Canary tail corrupted rows={rows} mat={mi}",
                )

            # Verify oracle falsifies classic DevOps shortcut faults on odd rows=13
            if rows == 13:
                for fault in ("drop_row_base", "use_padded_stride", "drop_rem_guard"):
                    bad_got, cstarts = simulate_mixed_prequant_kernel(
                        mats_data, x_u8, x_scales, rows, r_tile=8, fault_mode=fault
                    )
                    corrupted = any(
                        bad_got[mi][: rows * mats_data[mi]["n_out"]] != ref[mi]
                        or any(v != -99999.25 for v in bad_got[mi][cstarts[mi] :])
                        for mi in range(len(mats_data))
                    )
                    self.assertTrue(corrupted, f"Oracle failed to catch injected kernel fault: {fault}")

    # Subset {R1, R2, R3, R5}: 0-FP Golden Baseline + 18-Mutant Adversarial Kill Matrix
    def test_r5_golden_zero_fp_and_20_mutant_kill_matrix(self) -> None:
        # 1. Confirm 0 false positives on clean golden fixtures
        self.assertEqual(audit_r1_mixed_prequant_r16(GOLDEN_REPACK_FIXTURE), [])
        self.assertEqual(audit_r3_reduce4_shfl_and_war(GOLDEN_REPACK_FIXTURE), [])
        self.assertEqual(audit_r2_seams_mixed_r16(GOLDEN_SEAMS_FIXTURE), [])

        # 2. 18 targeted single-fault adversarial mutants (table-driven)
        mutants: List[Tuple[str, str, Callable[[str], str], str]] = [
            # R1 mutants (1..9)
            ("M01_cap_still_8", "repack", lambda s: s.replace("cx.rows > 16", "cx.rows > 8"), "R1_ROWS_CAP_STILL_8"),
            ("M02_unbounded_rows", "repack", lambda s: s.replace("cx.rows < 1 || cx.rows > 16", "cx.rows < 1"), "R1_ROWS_BOUNDS_GUARD"),
            ("M03_allow_u3", "repack", lambda s: s.replace(" || m.is_u3", ""), "R1_FAIL_CLOSED_GUARD"),
            ("M04_drop_np_align", "repack", lambda s: s.replace("(np & 63) != 0 || ", ""), "R1_FAIL_CLOSED_GUARD"),
            ("M05_1d_grid_launch", "repack", lambda s: s.replace("grid_p, 256", "unsigned(total_nb), 256"), "R1_1D_GRID_LEAK"),
            ("M06_drop_row_base", "repack", lambda s: s.replace("const int row_base = int(blockIdx.y) * R;", "const int row_base = 0;"), "R1_ROW_BASE_MISSING"),
            ("M07_drop_x_u32_shift", "repack", lambda s: s.replace("x_u32 += size_t(row_base) * 512u;", ""), "R1_PTR_SHIFT_X"),
            ("M08_y_padded_stride", "repack", lambda s: s.replace("size_t(logical_n_out)", "size_t(n_out_padded)", 1), "R1_PTR_SHIFT_Y_LOGICAL"),
            ("M09_drop_rem_guard", "repack", lambda s: s.replace("const int rem = min(R, rows - row_base);", "const int rem = R;"), "R1_REM_GUARD_MISSING"),
            # R2 mutants (10..13)
            ("M10_seams_outer_8", "seams", lambda s: s.replace("const int max_mixed_rows = 16;", "const int max_mixed_rows = 8;"), "R2_SEAMS_OUTER_CAP_8"),
            ("M11_seams_preq_8", "seams", lambda s: s.replace("if (n >= mixed_preq_min && n <= 16)", "if (n >= mixed_preq_min && n <= 8)"), "R2_SEAMS_PREQ_CAP_8"),
            ("M12_seams_drop_smooth", "seams", lambda s: s.replace("&& !any_smooth ", ""), "R2_SEAMS_SMOOTH_GUARD"),
            ("M13_seams_musa_leak", "seams", lambda s: s.replace("if (n >= mixed_preq_min && n <= 8)", "if (n >= mixed_preq_min && n <= 16)"), "R2_SEAMS_MUSA_LEAK"),
            ("M19_seams_inner_via_var_8", "seams", lambda s: s.replace("if (n >= mixed_preq_min && n <= 16)", "const int inner8 = 8; if (n >= mixed_preq_min && n <= inner8)"), "R2_SEAMS_PREQ_CAP_8"),
            # R3 mutants (14..18)
            ("M14_hip_still_smem", "repack", lambda s: s.replace("v += __shfl_xor_sync(0xffffffffu, v, 1);", "s256[0] = v; __syncthreads();"), "R3_HIP_STILL_SMEM"),
            ("M15_hip_drop_mask2", "repack", lambda s: s.replace("b += __shfl_xor_sync(0xffffffffu, b, 2);", ""), "R3_HIP_SHFL_MASKS"),
            ("M16_musa_shfl_leak", "repack", lambda s: s.replace("s256[tid] = v;", "v += __shfl_xor_sync(0xffffffffu, v, 1);"), "R3_MUSA_SHFL_LEAK"),
            ("M17_drop_doba_war_sync", "repack", lambda s: s.replace("if (tid == 0) out[0] = float(sm.sx[0]);\n        __syncthreads();", "if (tid == 0) out[0] = float(sm.sx[0]);"), "R3_WAR_DOBA_RACE"),
            ("M18_drop_union_war_sync", "repack", lambda s: s.replace("unsigned int acc0 = sm.sx[tid], acc1 = 0u;\n    __syncthreads();", "unsigned int acc0 = sm.sx[tid], acc1 = 0u;"), "R3_WAR_UNION_RACE"),
            ("M20_kernel5_cross_mat_bug", "repack", lambda s: s.replace("float* y4, int no4", "float* y_bad, int no_bad"), "R1_KERNEL_MAT_PAIRING"),
        ]
        for mid, kind, mutate, expected_rule in mutants:
            with self.subTest(mutant=mid):
                if kind == "repack":
                    mut = mutate(GOLDEN_REPACK_FIXTURE)
                    self.assertNotEqual(mut, GOLDEN_REPACK_FIXTURE, f"{mid}: mutation was a no-op")
                    res = audit_r1_mixed_prequant_r16(mut) + audit_r3_reduce4_shfl_and_war(mut)
                else:
                    mut = mutate(GOLDEN_SEAMS_FIXTURE)
                    self.assertNotEqual(mut, GOLDEN_SEAMS_FIXTURE, f"{mid}: mutation was a no-op")
                    res = audit_r2_seams_mixed_r16(mut)
                rules = [f.rule for f in res]
                self.assertIn(expected_rule, rules, f"{mid}: expected rule {expected_rule}, got {rules}")


if __name__ == "__main__":
    unittest.main()
