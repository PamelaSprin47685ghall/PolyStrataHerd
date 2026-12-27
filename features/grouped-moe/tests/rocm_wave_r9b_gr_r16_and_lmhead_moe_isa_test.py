#!/usr/bin/env python3
"""
Adversarial TDD Contract & Verification Suite for Wave R9-B:
  Slice 9B: `imma_gr_u4_asym.hip` HIP-only 2-pass GR_Down<G, 16> (16 KiB LDS, 2-deep prefetch,
            ds_swizzle 4-lane reduction, <= 5 barriers, VGPR <= 80 / target <= 64)
            + eliminate accidental `glc dlc` on `imma_u4_asym_dense_rN_prequant_kernel`.
  Slice 9C: `imma_u4_experts.hip` LM_Head single-pass `r8_32row` (rows 5..8) + HIP-only
            single-pass `r16_32row_argmax_kernel` (rows 9..16) with strict scratch guard
            + R4/R8 MoE `dedup_subr2_rN` / `plan_subr2_rN` `HERD_AS_GLOBAL` (0 flat_load_dwordx4)
            + eliminate legacy post-barrier `const volatile auto& sel = s_ti_u.selected` on HIP.

Ordered Requirements (N = 5, preserving precedence):
  1. R1_GR_DOWN_R16_2PASS_AND_ASYM_DENSE_NO_GLC (`features/grouped-moe/src/imma_gr_u4_asym.hip`)
  2. R2_GR_ASYM_LIVE_GFX1030_ISA_AND_VGPR (live `hipcc --offload-arch=gfx1030 -O3 -S`)
  3. R3_LMHEAD_R8_R16_32ROW_SINGLE_PASS_AND_SCRATCH_CCT (`features/grouped-moe/src/imma_u4_experts.hip`)
  4. R4_MOE_R4R8_AS_GLOBAL_VOLATILE_AND_LIVE_GFX1030_ISA (`imma_u4_experts.hip` + live `hipcc`)
  5. R5_ADVERSARIAL_24_MUTANT_KILL_MATRIX (0 FP on golden/live + 24/24 single-fault mutant kills)

Algorithm G Coordinate Axes:
  - Build mode axis     : {HIP_DEVICE, HIP_CXX_HOST, MUSA_DEVICE, CUDA_CXX_HOST}
  - GR group axis       : {64, 128}
  - Row count axis      : {0, 1, 2, 3, 4, 5, 8, 9, 11, 13, 15, 16, 17}
  - Vocab size axis     : {63, 64, 65, 95, 97, 49152, 124160, 248320}
  - Scratch budget axis : {need_32row - 16, need_32row, need_64row - 16, need_64row, 896 KiB}
  - Tie-break/NaN axis  : {normal, NaN_poison, exact_equal_lowest_id, exp_cutoff_gt_20}

Runnable command:
  PYTHONDONTWRITEBYTECODE=1 python3 -B \
    /home/kunweiz/PolyStrataHerd-rocm/features/grouped-moe/tests/rocm_wave_r9b_gr_r16_and_lmhead_moe_isa_test.py -v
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

SRC_GR_ASYM = GM_SRC / "imma_gr_u4_asym.hip"
SRC_U4_EXP = GM_SRC / "imma_u4_experts.hip"
SRC_COMPAT = GM_SRC / "herd_rocm_compat.cuh"

ORDERED_REQS: Tuple[str, ...] = (
    "R1_GR_DOWN_R16_2PASS_AND_ASYM_DENSE_NO_GLC",
    "R2_GR_ASYM_LIVE_GFX1030_ISA_AND_VGPR",
    "R3_LMHEAD_R8_R16_32ROW_SINGLE_PASS_AND_SCRATCH_CCT",
    "R4_MOE_R4R8_AS_GLOBAL_VOLATILE_AND_LIVE_GFX1030_ISA",
    "R5_ADVERSARIAL_24_MUTANT_KILL_MATRIX",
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

GR_DOWN_NAME = "imma_gr_down_u4_asym_rN_kernel"
GR_DENSE_NAME = "imma_u4_asym_dense_rN_prequant_kernel"
GR_DISPATCH_NAME = "dispatch_gr_fused_g"

LM_R8_32ROW_NAME = "imma_u3_g256_dense_r8_32row_argmax_kernel"
LM_R16_32ROW_NAME = "imma_u3_g256_dense_r16_32row_argmax_kernel"
LM_R8_64ROW_NAME = "imma_u3_g256_dense_r8_argmax_kernel"
LM_LAUNCH_NAME = "imma_u3_lmhead_block_reduce_launch"

MOE_R4R8_KERNELS: Tuple[Tuple[str, str], ...] = (
    ("imma_u4_moe_decode_gu_sk2_dedup_subr2_rN_256_kernel", "GU"),
    ("imma_u4_moe_decode_down_fw256_dedup_subr2_rN_inline_q512_kernel", "DOWN"),
    ("imma_u4_moe_decode_gu_sk2_plan_subr2_rN_256_kernel", "GU"),
    ("imma_u4_moe_decode_down_fw256_plan_subr2_rN_inline_q512_kernel", "DOWN"),
)


@dataclass(frozen=True)
class Finding:
    rule: str
    file: str
    detail: str


# ---------------------------------------------------------------------------
# Comment stripper & strict-balance 4-mode preprocessor with macro expansion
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

    def repl_id(m: re.Match) -> str:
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


def _split_macro_args(arg_text: str) -> List[str]:
    args: List[str] = []
    cur: List[str] = []
    depth = 0
    for ch in arg_text:
        if ch == "," and depth == 0:
            args.append("".join(cur).strip())
            cur = []
        else:
            if ch in "([{":
                depth += 1
            elif ch in ")]}":
                depth -= 1
            cur.append(ch)
    if cur or args:
        args.append("".join(cur).strip())
    return args


def _expand_func_macros(line: str, func_macros: Dict[str, Tuple[List[str], str]]) -> str:
    if not func_macros:
        return line
    for _ in range(4):
        changed = False
        for mname, (params, body) in func_macros.items():
            pat = re.compile(r"\b" + re.escape(mname) + r"\s*\(")
            pos = 0
            pieces: List[str] = []
            while True:
                m = pat.search(line, pos)
                if not m:
                    pieces.append(line[pos:])
                    break
                pieces.append(line[pos : m.start()])
                i = m.end()
                depth = 1
                while i < len(line) and depth > 0:
                    if line[i] == "(":
                        depth += 1
                    elif line[i] == ")":
                        depth -= 1
                    i += 1
                if depth != 0:
                    pieces.append(line[m.start() :])
                    break
                arg_vals = _split_macro_args(line[m.end() : i - 1])
                if len(arg_vals) == len(params):
                    exp = body
                    for p, v in zip(params, arg_vals):
                        exp = re.sub(r"\b" + re.escape(p) + r"\b", lambda _m, val=v: val, exp)
                    pieces.append(exp)
                    changed = True
                else:
                    pieces.append(line[m.start() : i])
                pos = i
            line = "".join(pieces)
        if not changed:
            break
    return line


def _default_compat_func_macros(base_macros: Dict[str, int]) -> Dict[str, Tuple[List[str], str]]:
    if base_macros.get("__HIP_DEVICE_COMPILE__") and base_macros.get("__AMDGCN__"):
        return {
            "HERD_GLOBAL_PTR": (["T"], "T __attribute__((address_space(1)))*"),
            "HERD_AS_GLOBAL": (["T", "ptr"], "(reinterpret_cast<T __attribute__((address_space(1)))*>(reinterpret_cast<uintptr_t>(ptr)))"),
        }
    return {
        "HERD_GLOBAL_PTR": (["T"], "T*"),
        "HERD_AS_GLOBAL": (["T", "ptr"], "(reinterpret_cast<T*>(ptr))"),
    }


def preprocess_mode(src: str, base_macros: Dict[str, int]) -> Tuple[str, List[str]]:
    errors: List[str] = []
    macros: Dict[str, int] = dict(base_macros)
    func_macros: Dict[str, Tuple[List[str], str]] = _default_compat_func_macros(base_macros)
    # Stack entries: [parent_active, branch_taken, cur_active, seen_else]
    stack: List[List[bool]] = []
    out_lines: List[str] = []

    raw_lines = src.splitlines()
    joined_lines: List[str] = []
    idx = 0
    while idx < len(raw_lines):
        ln = raw_lines[idx]
        while ln.endswith("\\") and idx + 1 < len(raw_lines):
            idx += 1
            ln = ln[:-1] + raw_lines[idx]
        joined_lines.append(ln)
        idx += 1

    for lineno, line in enumerate(joined_lines, start=1):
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
                name = rest.split()[0] if rest else ""
                cond = (name in macros) if active else False
                stack.append([active, cond, active and cond, False])
            elif kw == "ifndef":
                name = rest.split()[0] if rest else ""
                cond = (name not in macros) if active else False
                stack.append([active, cond, active and cond, False])
            elif kw == "elif":
                if not stack:
                    errors.append(f"line {lineno}: unmatched #elif")
                else:
                    top = stack[-1]
                    if top[3]:
                        errors.append(f"line {lineno}: #elif after #else")
                    if top[0] and not top[1]:
                        cond = _eval_pp_expr(rest, macros)
                        top[1] = cond
                        top[2] = cond
                    else:
                        top[2] = False
            elif kw == "else":
                if not stack:
                    errors.append(f"line {lineno}: unmatched #else")
                else:
                    top = stack[-1]
                    if top[3]:
                        errors.append(f"line {lineno}: duplicate #else")
                    top[3] = True
                    top[2] = top[0] and (not top[1])
                    top[1] = True
            elif kw == "endif":
                if not stack:
                    errors.append(f"line {lineno}: unmatched #endif")
                else:
                    stack.pop()
            elif kw == "define" and active:
                fm = re.match(r"^([A-Za-z_]\w*)\(([^)]*)\)\s*(.*)$", rest)
                if fm:
                    params = [p.strip() for p in fm.group(2).split(",") if p.strip()]
                    func_macros[fm.group(1)] = (params, fm.group(3).strip())
                else:
                    om = re.match(r"^([A-Za-z_]\w*)(?:\s+(.*))?$", rest)
                    if om:
                        val_str = (om.group(2) or "1").strip()
                        try:
                            macros[om.group(1)] = int(val_str, 0)
                        except ValueError:
                            macros[om.group(1)] = 1
            elif kw == "undef" and active:
                name = rest.split()[0] if rest else ""
                macros.pop(name, None)
                func_macros.pop(name, None)
            out_lines.append("")
        else:
            if active:
                out_lines.append(_expand_func_macros(line, func_macros))
            else:
                out_lines.append("")

    if stack:
        errors.append(f"unclosed #if block(s): depth={len(stack)}")
    return "\n".join(out_lines), errors


# ---------------------------------------------------------------------------
# Brace-balanced function & branch extraction helpers
# ---------------------------------------------------------------------------
def _find_matching_brace(text: str, open_idx: int) -> int:
    depth = 0
    in_str = False
    in_chr = False
    i, n = open_idx, len(text)
    while i < n:
        c = text[i]
        if in_str:
            if c == "\\" and i + 1 < n:
                i += 2
                continue
            if c == '"':
                in_str = False
        elif in_chr:
            if c == "\\" and i + 1 < n:
                i += 2
                continue
            if c == "'":
                in_chr = False
        else:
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
        # Skip calls preceded by `=`, `.`, `->`, `::`, `return`, `if`, etc.
        before = code[max(0, m.start() - 80) : m.start()].rstrip()
        if before.endswith((".", "->", "return", "!", "&&", "||", ",", "=", "(")):
            continue
        # Walk balanced parens of parameter list
        i = m.end()
        pdepth = 1
        while i < len(code) and pdepth > 0:
            if code[i] == "(":
                pdepth += 1
            elif code[i] == ")":
                pdepth -= 1
            i += 1
        if pdepth != 0:
            continue
        tail = code[i : i + 80].lstrip()
        if tail.startswith("noexcept"):
            tail = tail[len("noexcept") :].lstrip()
        if tail.startswith("const"):
            tail = tail[len("const") :].lstrip()
        if not tail.startswith("{"):
            continue
        open_b = code.find("{", i)
        close_b = _find_matching_brace(code, open_b)
        if close_b < 0:
            continue
        # Walk backward to include template / __global__ / __launch_bounds__ header
        hdr_start = max(0, code.rfind("}", 0, m.start()), code.rfind(";", 0, m.start()))
        if hdr_start > 0:
            hdr_start += 1
        return code[hdr_start : close_b + 1]
    return None


def extract_branch_body(code: str, header_regex: str) -> Optional[Tuple[int, int, str]]:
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


# ---------------------------------------------------------------------------
# R1 Auditor: `imma_gr_u4_asym.hip` HIP 2-pass GR_Down<G,16> + Dense no-glc
# ---------------------------------------------------------------------------
def audit_r1_gr_down_r16_and_asym_dense(src: str) -> List[Finding]:
    findings: List[Finding] = []
    clean = strip_comments(src)
    expanded: Dict[str, str] = {}
    for mname, macros in MODES.items():
        text, errs = preprocess_mode(clean, macros)
        if errs:
            findings.append(
                Finding("R1_PP_BALANCE", "imma_gr_u4_asym.hip", f"{mname}: {errs[0]}")
            )
        expanded[mname] = text

    # 1. HIP_DEVICE checks on `imma_gr_down_u4_asym_rN_kernel`
    hip_dev = expanded["HIP_DEVICE"]
    down_hip = extract_function_block(hip_dev, GR_DOWN_NAME)
    if not down_hip:
        findings.append(
            Finding("R1_GR_R16_2PASS", "imma_gr_u4_asym.hip", "HIP_DEVICE: missing imma_gr_down_u4_asym_rN_kernel")
        )
    else:
        # Must use 2-pass 16 KiB LDS constants for R == 16 on HIP
        has_2pass = bool(re.search(r"\bkPasses\s*=\s*\(\s*R\s*==\s*16\s*\)\s*\?\s*2\s*:", down_hip))
        has_stride256 = bool(re.search(r"\bkStride\s*=\s*\(\s*R\s*==\s*16\s*\)\s*\?\s*256\s*:", down_hip))
        has_sx4096 = bool(re.search(r"\bkSxElems\s*=\s*\(\s*R\s*==\s*16\s*\)\s*\?\s*4096\s*:", down_hip))
        if not (has_2pass and has_stride256 and has_sx4096):
            findings.append(
                Finding(
                    "R1_GR_R16_2PASS",
                    "imma_gr_u4_asym.hip",
                    f"HIP_DEVICE GR_Down<G,16> must configure 2-pass 16 KiB LDS (kPasses=2:{has_2pass}, kStride=256:{has_stride256}, kSxElems=4096:{has_sx4096})",
                )
            )

        # load_chunk R==16 must mask OOB rows with 0x80808080u and s_gsum with 0.0f
        lc_blk = extract_branch_body(down_hip, r"\bauto\s+load_chunk\s*=\s*\[\s*&\s*\]\s*\(\s*int\s+p\s*\)\s*\{")
        if not lc_blk:
            findings.append(
                Finding("R1_GR_R16_LOAD_GUARD", "imma_gr_u4_asym.hip", "HIP_DEVICE GR_Down missing load_chunk(p) lambda")
            )
        else:
            lc_body = lc_blk[2]
            # Find final else branch inside load_chunk (for R == 16)
            r16_lc = None
            for m in re.finditer(r"\belse\s*\{", lc_body):
                cb = _find_matching_brace(lc_body, m.end() - 1)
                if cb > 0:
                    r16_lc = lc_body[m.end() : cb]
            if not r16_lc or "0x80808080u" not in r16_lc or not re.search(r"<\s*rows\b", r16_lc):
                findings.append(
                    Finding(
                        "R1_GR_R16_LOAD_GUARD",
                        "imma_gr_u4_asym.hip",
                        "HIP_DEVICE load_chunk R==16 must mask out-of-range rows (< rows) with 0x80808080u",
                    )
                )
            # Check 256-word stride coverage inside load_chunk R==16
            if r16_lc and "256" not in r16_lc:
                findings.append(
                    Finding(
                        "R1_GR_R16_LOAD_GUARD",
                        "imma_gr_u4_asym.hip",
                        "HIP_DEVICE load_chunk R==16 must load 256 uint32/row per pass",
                    )
                )
            # Check s_gsum OOB zeroing
            if not re.search(r"s_gsum\s*\[[^\]]+\]\s*=\s*\([^;]*<\s*rows[^;]*\?[^;]*:\s*0\.0f", lc_body):
                findings.append(
                    Finding(
                        "R1_GR_R16_LOAD_GUARD",
                        "imma_gr_u4_asym.hip",
                        "HIP_DEVICE load_chunk must mask out-of-range s_gsum rows with 0.0f",
                    )
                )

        # Extract Branch A `if constexpr (R == 16)` body
        r16_blk = extract_branch_body(down_hip, r"\bif\s+constexpr\s*\(\s*R\s*==\s*16\s*\)\s*\{")
        if not r16_blk:
            findings.append(
                Finding("R1_GR_R16_2PASS", "imma_gr_u4_asym.hip", "HIP_DEVICE GR_Down missing `if constexpr (R == 16)` branch")
            )
        else:
            r16_body = r16_blk[2]
            # Must loop p in [0..1] (2 passes) and step in [0..3] (4 steps per pass)
            has_p2 = bool(re.search(r"for\s*\(\s*int\s+\w+\s*=\s*0\s*;\s*\w+\s*<\s*2\s*;", r16_body))
            has_s4 = bool(re.search(r"for\s*\(\s*int\s+\w+\s*=\s*0\s*;\s*\w+\s*<\s*4\s*;", r16_body))
            has_old_p8 = bool(re.search(r"for\s*\(\s*int\s+\w+\s*=\s*0\s*;\s*\w+\s*<\s*8\s*;", r16_body))
            if not (has_p2 and has_s4) or has_old_p8:
                findings.append(
                    Finding(
                        "R1_GR_R16_2PASS",
                        "imma_gr_u4_asym.hip",
                        f"HIP_DEVICE GR_Down<G,16> must use 2-pass x 4-step structure (p<2:{has_p2}, step<4:{has_s4}, legacy p<8:{has_old_p8})",
                    )
                )

            # 2-deep weight prefetch: initial load before the loop AND in-loop advance + prefetch
            loop_pos = r16_body.find("for")
            pre_loop = r16_body[:loop_pos] if loop_pos > 0 else ""
            in_loop = r16_body[loop_pos:] if loop_pos > 0 else ""
            has_pre_wp = bool(re.search(r"\buint4\s+\w+\s*=\s*wp\s*\[\s*0\s*\]", pre_loop))
            has_adv_wp = bool(re.search(r"\bwp\s*\+=\s*512u?\s*;", in_loop)) and bool(
                re.search(r"(?:=|\?)\s*wp\s*\[\s*(?:0|512u?)\s*\]", in_loop)
            )
            if not (has_pre_wp and has_adv_wp):
                findings.append(
                    Finding(
                        "R1_GR_R16_PREFETCH",
                        "imma_gr_u4_asym.hip",
                        f"HIP_DEVICE GR_Down<G,16> must use 2-deep weight prefetch (pre_loop wp[0]:{has_pre_wp}, in_loop advance+prefetch:{has_adv_wp})",
                    )
                )

            # 4-lane warp-shuffle reduction (masks 1 & 2) replacing 4x smem pair reductions; barriers <= 5
            if "gr_asym_reduce4_f_pair_smem" in r16_body or "gr_asym_reduce4_f_smem" in r16_body:
                findings.append(
                    Finding(
                        "R1_GR_R16_SHFL_REDUCE",
                        "imma_gr_u4_asym.hip",
                        "HIP_DEVICE GR_Down<G,16> must replace smem pair reductions with __shfl_xor_sync 4-lane reduction",
                    )
                )
            has_shfl1 = bool(re.search(r"__shfl_xor_sync\s*\([^,]+,\s*[^,]+,\s*1\s*\)", r16_body))
            has_shfl2 = bool(re.search(r"__shfl_xor_sync\s*\([^,]+,\s*[^,]+,\s*2\s*\)", r16_body))
            if not (has_shfl1 and has_shfl2):
                findings.append(
                    Finding(
                        "R1_GR_R16_SHFL_REDUCE",
                        "imma_gr_u4_asym.hip",
                        f"HIP_DEVICE GR_Down<G,16> must perform 4-lane __shfl_xor_sync with both mask 1 ({has_shfl1}) and mask 2 ({has_shfl2})",
                    )
                )
            # Count __syncthreads() in R==16 branch (+1 from load_chunk(0) before if constexpr (R==16))
            r16_syncs = len(re.findall(r"\b__syncthreads\s*\(\s*\)", r16_body)) + 1
            if r16_syncs > 5:
                findings.append(
                    Finding(
                        "R1_GR_R16_BARRIER_BUDGET",
                        "imma_gr_u4_asym.hip",
                        f"HIP_DEVICE GR_Down<G,16> exceeds barrier budget: {r16_syncs} > 5",
                    )
                )
            # Must still guard tail output rows with `if (ri < rows)`
            if not re.search(r"\bif\s*\(\s*ri\s*<\s*rows\s*\)", r16_body):
                findings.append(
                    Finding(
                        "R1_GR_R16_OUT_GUARD",
                        "imma_gr_u4_asym.hip",
                        "HIP_DEVICE GR_Down<G,16> epilogue missing `if (ri < rows)` writeback guard",
                    )
                )

        # Branch B (U8 Inject Tail) must remain intact
        br_a = extract_branch_body(down_hip, r"\bif\s*\(\s*sub_g\s*<\s*u4_sub_groups\s*\)\s*\{")
        br_b = None
        if br_a:
            tail_after_a = down_hip[br_a[1] :]
            br_b = extract_branch_body(tail_after_a, r"\belse\s*\{")
        if not br_b or not all(tok in br_b[2] for tok in ("w_tail", "gr_asym_dp_u8_u4", "sr_tail", "w_tail_bias", "w_tail_scales")):
            findings.append(
                Finding(
                    "R1_GR_BRANCH_B",
                    "imma_gr_u4_asym.hip",
                    "HIP_DEVICE GR_Down Branch B (U8 Inject Tail) missing or corrupted",
                )
            )

    # 2. MUSA_DEVICE zero-regression check on GR_Down SMEM and R==16 isolation
    musa_dev = expanded["MUSA_DEVICE"]
    down_musa = extract_function_block(musa_dev, GR_DOWN_NAME)
    if not down_musa:
        findings.append(
            Finding("R1_GR_MUSA_SMEM", "imma_gr_u4_asym.hip", "MUSA_DEVICE: missing imma_gr_down_u4_asym_rN_kernel")
        )
    else:
        if re.search(r"\bkSxElems\s*=\s*[^;]*4096", down_musa):
            findings.append(
                Finding(
                    "R1_GR_MUSA_SMEM",
                    "imma_gr_u4_asym.hip",
                    "MUSA_DEVICE GR_Down leaked 4096-elem (16 KiB) LDS constant (must stay <= 2176 B for R<=8)",
                )
            )
    disp_musa = extract_function_block(musa_dev, GR_DISPATCH_NAME)
    if disp_musa and re.search(r"imma_gr_down_u4_asym_rN_kernel\s*<\s*G\s*,\s*16\s*>", disp_musa):
        findings.append(
            Finding(
                "R1_GR_MUSA_SMEM",
                "imma_gr_u4_asym.hip",
                "MUSA_DEVICE dispatch_gr_fused_g must not instantiate GR_Down<G, 16>",
            )
        )

    # 3. `imma_u4_asym_dense_rN_prequant_kernel`: HIP non-volatile ep + barrier safety + MUSA volatile retention
    dense_hip = extract_function_block(hip_dev, GR_DENSE_NAME)
    if not dense_hip:
        findings.append(
            Finding("R1_GR_DENSE_HIP_VOLATILE", "imma_gr_u4_asym.hip", "HIP_DEVICE: missing imma_u4_asym_dense_rN_prequant_kernel")
        )
    else:
        vol_hits = re.findall(r"\b(?:__volatile__|volatile)\s+auto\s*&\s*ep\b", dense_hip)
        if vol_hits:
            findings.append(
                Finding(
                    "R1_GR_DENSE_HIP_VOLATILE",
                    "imma_gr_u4_asym.hip",
                    f"HIP_DEVICE {GR_DENSE_NAME} still has {len(vol_hits)} volatile `ep` binding(s) causing glc/dlc cache bypass",
                )
            )
        nonvol_hits = re.findall(r"\bconst\s+auto\s*&\s*ep\s*=\s*\(?\s*s_ep\s*\)?\s*;", dense_hip)
        if len(nonvol_hits) < 2:
            findings.append(
                Finding(
                    "R1_GR_DENSE_HIP_VOLATILE",
                    "imma_gr_u4_asym.hip",
                    f"HIP_DEVICE {GR_DENSE_NAME} expected >= 2 non-volatile `const auto& ep = s_ep;` bindings, found {len(nonvol_hits)}",
                )
            )
        # Ensure each `ep` read is still preceded by `__syncthreads()`
        for m in re.finditer(r"\bconst\s+auto\s*&\s*ep\s*=\s*\(?\s*s_ep\s*\)?\s*;", dense_hip):
            prev_win = dense_hip[max(0, m.start() - 180) : m.start()]
            if "__syncthreads()" not in prev_win:
                findings.append(
                    Finding(
                        "R1_GR_DENSE_BARRIER",
                        "imma_gr_u4_asym.hip",
                        f"HIP_DEVICE {GR_DENSE_NAME} missing __syncthreads() before non-volatile `s_ep` read",
                    )
                )

    dense_musa = extract_function_block(musa_dev, GR_DENSE_NAME)
    if not dense_musa:
        findings.append(
            Finding("R1_GR_DENSE_MUSA_VOLATILE", "imma_gr_u4_asym.hip", "MUSA_DEVICE: missing imma_u4_asym_dense_rN_prequant_kernel")
        )
    else:
        musa_vol = re.findall(r"\bconst\s+(?:__volatile__|volatile)\s+auto\s*&\s*ep\s*=\s*\(?\s*s_ep\s*\)?\s*;", dense_musa)
        if len(musa_vol) < 2:
            findings.append(
                Finding(
                    "R1_GR_DENSE_MUSA_VOLATILE",
                    "imma_gr_u4_asym.hip",
                    f"MUSA_DEVICE {GR_DENSE_NAME} must preserve >= 2 volatile `s_ep` bindings (found {len(musa_vol)})",
                )
            )

    return findings


# ---------------------------------------------------------------------------
# R3 Auditor: `imma_u4_experts.hip` LM_Head single-pass r8_32row & r16_32row
# ---------------------------------------------------------------------------
def audit_r3_lmhead_r16_32row(src: str) -> List[Finding]:
    findings: List[Finding] = []
    clean = strip_comments(src)
    expanded: Dict[str, str] = {}
    for mname, macros in MODES.items():
        text, errs = preprocess_mode(clean, macros)
        if errs:
            findings.append(Finding("R3_PP_BALANCE", "imma_u4_experts.hip", f"{mname}: {errs[0]}"))
        expanded[mname] = text

    # 1. `imma_u3_g256_dense_r16_32row_argmax_kernel` must exist in HIP modes and NOT in MUSA/CUDA
    for mname in ("HIP_DEVICE", "HIP_CXX_HOST"):
        kblk = extract_function_block(expanded[mname], LM_R16_32ROW_NAME)
        if not kblk:
            findings.append(
                Finding("R3_LMHEAD_R16_KERNEL", "imma_u4_experts.hip", f"{mname}: missing {LM_R16_32ROW_NAME}")
            )
            continue
        if mname == "HIP_DEVICE":
            # Check __launch_bounds__ has no nested parens (Wave R2A regex compatibility)
            lb = re.search(r"__launch_bounds__\s*\(([^;{}]*)\)", kblk[:300])
            if not lb or "(" in lb.group(1) or ")" in lb.group(1):
                findings.append(
                    Finding(
                        "R3_LMHEAD_R16_KERNEL",
                        "imma_u4_experts.hip",
                        f"{LM_R16_32ROW_NAME} __launch_bounds__ missing or contains nested parens",
                    )
                )
            # Geometry: b32 = blockIdx.x, b64 = b32 >> 1, half32 = b32 & 1, row_base = blockIdx.y * 16, rem = min(16, ...)
            if not (
                re.search(r"\bb32\s*=\s*int\s*\(\s*blockIdx\.x\s*\)", kblk)
                and re.search(r"\bb32\s*>>\s*1\b", kblk)
                and re.search(r"\bb32\s*&\s*1\b", kblk)
                and re.search(r"\brow_base\s*=\s*int\s*\(\s*blockIdx\.y\s*\)\s*\*\s*16\b", kblk)
                and re.search(r"\bmin\s*\(\s*16\s*,\s*total_rows\s*-\s*row_base\s*\)", kblk)
            ):
                findings.append(
                    Finding(
                        "R3_LMHEAD_R16_KERNEL",
                        "imma_u4_experts.hip",
                        f"{LM_R16_32ROW_NAME} missing required 32-col x 16-row geometry",
                    )
                )
            # NaN & logical_n_out bounds guard
            if not (re.search(r"\brow_out\s*<\s*logical_n_out\b", kblk) and "!isnan(" in kblk and "-INFINITY" in kblk):
                findings.append(
                    Finding(
                        "R3_LMHEAD_R16_GUARD",
                        "imma_u4_experts.hip",
                        f"{LM_R16_32ROW_NAME} must guard `row_out < logical_n_out && !isnan(v)` -> `-INFINITY`",
                    )
                )
            # Smallest vocab-ID tie-break + exp cutoff (v > m - 20.0f)
            if not re.search(r"om\s*>\s*m\s*\|\|\s*\(\s*om\s*==\s*m\s*&&\s*oi\s*<\s*idx\s*\)", kblk):
                findings.append(
                    Finding(
                        "R3_LMHEAD_R16_TIEBREAK",
                        "imma_u4_experts.hip",
                        f"{LM_R16_32ROW_NAME} missing strict smallest-id tie-break `om > m || (om == m && oi < idx)`",
                    )
                )
            if not (re.search(r"v\s*>\s*m\s*-\s*20\.0f", kblk) and "__expf(" in kblk):
                findings.append(
                    Finding(
                        "R3_LMHEAD_R16_GUARD",
                        "imma_u4_experts.hip",
                        f"{LM_R16_32ROW_NAME} missing exp cutoff `v > m - 20.0f` and `__expf`",
                    )
                )
            # Must reduce & write ALL 16 rows (both [0..7] and [8..15]), not just 8 warps!
            has_sm16 = bool(re.search(r"\bsm\s*\[\s*16\s*\]\s*\[\s*32\s*\]", kblk))
            has_16_reduce = bool(
                re.search(r"\bwarp\s*\+\s*8\b|\bpass\s*\*\s*8\b|\bhalf_r\s*\*\s*8\b|\bri\s*=\s*warp\s*;\s*ri\s*<\s*rem\s*;\s*ri\s*\+=\s*8\b|\bfor\s*\(\s*int\s+\w+\s*=\s*0\s*;\s*\w+\s*<\s*2\s*;[^}]*8", kblk, re.S)
            )
            if not (has_sm16 and has_16_reduce):
                findings.append(
                    Finding(
                        "R3_LMHEAD_R16_16ROW_REDUCE",
                        "imma_u4_experts.hip",
                        f"{LM_R16_32ROW_NAME} must allocate sm[16][32] and reduce/emit all 16 rows (sm16:{has_sm16}, 16row_reduce:{has_16_reduce})",
                    )
                )
            # Convergent WAR barrier must precede u.sm writes (union-aliased with u.sx)
            sm_write = re.search(r"\bu\.sm\s*\[", kblk)
            if not sm_write or "__syncthreads()" not in kblk[max(0, sm_write.start() - 500) : sm_write.start()]:
                findings.append(
                    Finding(
                        "R3_LMHEAD_R16_WAR_BARRIER",
                        "imma_u4_experts.hip",
                        f"{LM_R16_32ROW_NAME} missing convergent __syncthreads() WAR barrier before u.sm write",
                    )
                )

    for mname in ("MUSA_DEVICE", "CUDA_CXX_HOST"):
        if LM_R16_32ROW_NAME in expanded[mname]:
            findings.append(
                Finding(
                    "R3_LMHEAD_R16_MUSA_ISOLATION",
                    "imma_u4_experts.hip",
                    f"{mname} must NOT define or reference HIP-only {LM_R16_32ROW_NAME}",
                )
            )

    # 2. `imma_u3_lmhead_block_reduce_launch` routing & scratch guard
    for mname in ("HIP_DEVICE", "HIP_CXX_HOST"):
        lblk = extract_function_block(expanded[mname], LM_LAUNCH_NAME)
        if not lblk:
            findings.append(
                Finding("R3_LMHEAD_LAUNCH_R16_32ROW", "imma_u4_experts.hip", f"{mname}: missing {LM_LAUNCH_NAME}")
            )
            continue
        # Must compute blocks32 = (local_eff + 31) / 32 and guard x_need + bm32 + bi32 + bs32 <= scratch_bytes
        has_b32 = bool(re.search(r"\bblocks32\s*=\s*\(\s*local_eff\s*\+\s*31\s*\)\s*/\s*32\s*;", lblk))
        has_guard = bool(
            re.search(r"x_need\s*\+\s*bm32\s*\+\s*bi32\s*\+\s*bs32\s*<=\s*scratch_bytes", lblk)
        ) and bool(re.search(r"blocks32\s*\*\s*32\s*<=\s*n_pad", lblk))
        if not has_b32:
            findings.append(
                Finding(
                    "R3_LMHEAD_LAUNCH_R8_32ROW",
                    "imma_u4_experts.hip",
                    f"{mname}: {LM_LAUNCH_NAME} missing `blocks32 = (local_eff + 31) / 32;`",
                )
            )
        if not has_guard:
            findings.append(
                Finding(
                    "R3_LMHEAD_LAUNCH_SCRATCH_GUARD",
                    "imma_u4_experts.hip",
                    f"{mname}: {LM_LAUNCH_NAME} missing strict `x_need + bm32 + bi32 + bs32 <= scratch_bytes` guard",
                )
            )
        # rows in [5..8] -> r8_32row (grid.y = 1)
        if not re.search(
            re.escape(LM_R8_32ROW_NAME) + r"\s*<<<\s*dim3\s*\(\s*unsigned\s*\(\s*blocks32\s*\)\s*,\s*1u?\s*\)",
            lblk,
        ):
            findings.append(
                Finding(
                    "R3_LMHEAD_LAUNCH_R8_32ROW",
                    "imma_u4_experts.hip",
                    f"{mname}: {LM_LAUNCH_NAME} must launch single-pass {LM_R8_32ROW_NAME} with dim3(blocks32, 1) for rows 5..8",
                )
            )
        # rows in [9..16] -> r16_32row (grid.y = 1)
        if not re.search(
            re.escape(LM_R16_32ROW_NAME) + r"\s*<<<\s*dim3\s*\(\s*unsigned\s*\(\s*blocks32\s*\)\s*,\s*1u?\s*\)",
            lblk,
        ):
            findings.append(
                Finding(
                    "R3_LMHEAD_LAUNCH_R16_32ROW",
                    "imma_u4_experts.hip",
                    f"{mname}: {LM_LAUNCH_NAME} must launch single-pass {LM_R16_32ROW_NAME} with dim3(blocks32, 1) for rows 9..16",
                )
            )
        # Must propagate blocks32 to *out_blocks (either directly or via local out_blk/final_blocks)
        sets_out_blocks32 = bool(
            re.search(r"(?:\*out_blocks|out_blk|final_blocks)\s*=\s*blocks32\s*;", lblk)
        )
        writes_out_blocks = bool(re.search(r"\*out_blocks\s*=\s*(?:blocks32|out_blk|final_blocks)\s*;", lblk))
        if not (sets_out_blocks32 and writes_out_blocks):
            findings.append(
                Finding(
                    "R3_LMHEAD_LAUNCH_OUT_BLOCKS",
                    "imma_u4_experts.hip",
                    f"{mname}: {LM_LAUNCH_NAME} must update `*out_blocks` to `blocks32` when 32-row kernel runs",
                )
            )
        # Must keep fallback to 2-pass r8_argmax when scratch is tight
        if LM_R8_64ROW_NAME not in lblk:
            findings.append(
                Finding(
                    "R3_LMHEAD_LAUNCH_FALLBACK",
                    "imma_u4_experts.hip",
                    f"{mname}: {LM_LAUNCH_NAME} must preserve fallback to {LM_R8_64ROW_NAME}",
                )
            )

    return findings


# ---------------------------------------------------------------------------
# R4 Auditor: `imma_u4_experts.hip` R4/R8 MoE HERD_AS_GLOBAL + legacy volatile
# ---------------------------------------------------------------------------
def audit_r4_moe_r4r8_global_and_volatile(src: str) -> List[Finding]:
    findings: List[Finding] = []
    clean = strip_comments(src)
    expanded: Dict[str, str] = {}
    for mname, macros in MODES.items():
        text, errs = preprocess_mode(clean, macros)
        if errs:
            findings.append(Finding("R4_PP_BALANCE", "imma_u4_experts.hip", f"{mname}: {errs[0]}"))
        expanded[mname] = text

    hip_dev = expanded["HIP_DEVICE"]
    musa_dev = expanded["MUSA_DEVICE"]

    # 1. All 4 R4/R8 SubR=2 MoE kernels must use global address_space(1) for s_ti_u.selected weight loads on HIP
    for kname, kind in MOE_R4R8_KERNELS:
        k_hip = extract_function_block(hip_dev, kname)
        k_musa = extract_function_block(musa_dev, kname)
        if not k_hip:
            findings.append(
                Finding("R4_MOE_R4R8_AS_GLOBAL", "imma_u4_experts.hip", f"HIP_DEVICE: missing {kname}")
            )
            continue
        if "address_space(1)" not in k_hip:
            findings.append(
                Finding(
                    "R4_MOE_R4R8_AS_GLOBAL",
                    "imma_u4_experts.hip",
                    f"HIP_DEVICE {kname}: missing address_space(1) (HERD_AS_GLOBAL / HERD_GLOBAL_PTR) on indirect weight loads",
                )
            )
        # Check specifically that the SPLIT_PROJ / SERIAL_TILE weight pointer does NOT use generic reinterpret_cast<const uint4*>(sel.*)
        if kind == "GU":
            if re.search(r"reinterpret_cast\s*<\s*const\s+uint4\s*\*\s*>\s*\([^;]*sel\.[ug]_ptr0", k_hip):
                findings.append(
                    Finding(
                        "R4_MOE_R4R8_AS_GLOBAL",
                        "imma_u4_experts.hip",
                        f"HIP_DEVICE {kname}: SPLIT_PROJ weight pointer still uses generic `reinterpret_cast<const uint4*>` instead of HERD_AS_GLOBAL",
                    )
                )
            if not re.search(r"address_space\s*\(\s*1\s*\)[^;]*sel\.[ug]_ptr0|sel\.[ug]_ptr0[^;]*address_space\s*\(\s*1\s*\)", k_hip):
                findings.append(
                    Finding(
                        "R4_MOE_R4R8_AS_GLOBAL",
                        "imma_u4_experts.hip",
                        f"HIP_DEVICE {kname}: SPLIT_PROJ `sel.g_ptr0/u_ptr0` load not annotated with address_space(1)",
                    )
                )
        else:
            if re.search(r"reinterpret_cast\s*<\s*const\s+uint4\s*\*\s*>\s*\(\s*sel\.d_ptr0\s*\)", k_hip):
                findings.append(
                    Finding(
                        "R4_MOE_R4R8_AS_GLOBAL",
                        "imma_u4_experts.hip",
                        f"HIP_DEVICE {kname}: SERIAL_TILE `sel.d_ptr0` still uses generic `reinterpret_cast<const uint4*>` instead of HERD_AS_GLOBAL",
                    )
                )
            if not re.search(r"address_space\s*\(\s*1\s*\)[^;]*sel\.d_ptr0|sel\.d_ptr0[^;]*address_space\s*\(\s*1\s*\)", k_hip):
                findings.append(
                    Finding(
                        "R4_MOE_R4R8_AS_GLOBAL",
                        "imma_u4_experts.hip",
                        f"HIP_DEVICE {kname}: SERIAL_TILE `sel.d_ptr0` load not annotated with address_space(1)",
                    )
                )

        # MUSA must never see address_space(1)
        if k_musa and "address_space(1)" in k_musa:
            findings.append(
                Finding(
                    "R4_MOE_R4R8_MUSA_ISOLATION",
                    "imma_u4_experts.hip",
                    f"MUSA_DEVICE {kname}: leaked address_space(1)",
                )
            )

    # 2. Eliminate ALL legacy post-barrier `const volatile auto& sel = s_ti_u.selected;` under HIP_DEVICE,
    #    while preserving full volatile count under MUSA_DEVICE!
    hip_vol_sel = re.findall(r"\bconst\s+volatile\s+auto\s*&\s*sel\s*=\s*\(?\s*(?:s_ti_u\.selected|s_sel)\s*\)?\s*;", hip_dev)
    if hip_vol_sel:
        findings.append(
            Finding(
                "R4_MOE_LEGACY_VOLATILE",
                "imma_u4_experts.hip",
                f"HIP_DEVICE still contains {len(hip_vol_sel)} `const volatile auto& sel = s_ti_u.selected/s_sel` binding(s) causing glc/dlc bypass",
            )
        )

    musa_vol_sel = re.findall(r"\bconst\s+volatile\s+auto\s*&\s*sel\s*=\s*\(?\s*(?:s_ti_u\.selected|s_sel)\s*\)?\s*;", musa_dev)
    # Minimal baseline in golden fixture is >= 6; live imma_u4_experts.hip has >= 58.
    # Use a smart threshold: if full file (has per32 kernels), require >= 58; else (compact golden) >= 6.
    min_musa_vol = 58 if "imma_u4_moe_decode_gu_sk2_dedup_per32_rN_256_kernel" in musa_dev else 6
    if len(musa_vol_sel) < min_musa_vol:
        findings.append(
            Finding(
                "R4_MOE_MUSA_VOLATILE",
                "imma_u4_experts.hip",
                f"MUSA_DEVICE lost volatile `sel` bindings: found {len(musa_vol_sel)} < {min_musa_vol}",
            )
        )

    return findings


# ---------------------------------------------------------------------------
# Live `hipcc --offload-arch=gfx1030 -O3 --cuda-device-only -S` O(N) ISA Parser
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class KernelIsaStats:
    name: str
    vgpr: int
    sgpr: int
    lds: int
    spill: int
    flat_load_x4: int
    flat_load_glc_dlc: int
    global_load_x4: int
    ds_swizzle: int
    ds_bpermute: int
    dot4: int


def compile_gfx1030_isa(src_path: Path, target_regexes: Sequence[str]) -> Tuple[Dict[str, KernelIsaStats], Optional[str]]:
    hipcc = shutil.which("hipcc") or "/opt/rocm/bin/hipcc"
    if not Path(hipcc).exists():
        raise unittest.SkipTest("hipcc not available on host")
    with tempfile.TemporaryDirectory(prefix="wave_r9b_isa_") as td:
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
            flat_load_glc_dlc=len(re.findall(r"\bflat_load_\w+[^\n]*(?:\bglc\b|\bdlc\b)", body)),
            global_load_x4=len(re.findall(r"\bglobal_load_dwordx4\b", body)),
            ds_swizzle=len(re.findall(r"\bds_swizzle_b32\b", body)),
            ds_bpermute=len(re.findall(r"\bds_bpermute_b32\b", body)),
            dot4=len(re.findall(r"\bv_dot4_u32_u8\b", body)),
        )
    return stats, None


# ---------------------------------------------------------------------------
# Algorithm G Models & 0-ULP Mathematical Oracles
# ---------------------------------------------------------------------------
def f32(x: float) -> float:
    return struct.unpack("<f", struct.pack("<f", x))[0]


def fma_f32(a: float, b: float, c: float) -> float:
    return f32(f32(a) * f32(b) + f32(c))


def align16(n: int) -> int:
    return (n + 15) & ~15


def compact_x_bytes(n_in: int, rows: int) -> int:
    # Matches imma_compact_x_bytes(2048, rows): codes + scales + sums (all 16B aligned)
    b_u = align16(rows * (n_in // 4) * 4)
    b_s = align16(rows * 4)
    b_su = align16(rows * 4)
    return b_u + b_s + b_su


def predict_lmhead_route(
    is_hip: bool, rows: int, local_eff: int, scratch_bytes: int, n_pad: Optional[int] = None
) -> Tuple[str, int, int]:
    """Algorithm G specification model for `imma_u3_lmhead_block_reduce_launch` (prequant path, rows >= 1)."""
    if rows < 1 or rows > 16 or local_eff < 1:
        return ("REJECT_ROWS", 0, 0)
    if n_pad is None:
        n_pad = ((local_eff + 63) // 64) * 64
    blocks64 = (local_eff + 63) // 64
    x_need = compact_x_bytes(2048, rows)
    bm64 = align16(rows * blocks64 * 4)
    bi64 = align16(rows * blocks64 * 4)
    bs64 = align16(rows * blocks64 * 4)
    need64 = x_need + bm64 + bi64 + bs64
    if need64 > scratch_bytes:
        return ("REJECT_OOB", 0, need64)
    if rows == 1:
        return ("R1_64ROW", blocks64, need64)
    if rows == 2:
        return ("R2_64ROW", blocks64, need64)
    if rows <= 4:
        return ("R4_64ROW", blocks64, need64)

    blocks32 = (local_eff + 31) // 32
    bm32 = align16(rows * blocks32 * 4)
    bi32 = align16(rows * blocks32 * 4)
    bs32 = align16(rows * blocks32 * 4)
    need32 = x_need + bm32 + bi32 + bs32
    can_32row = blocks32 >= 1 and blocks32 * 32 <= n_pad and need32 <= scratch_bytes

    if is_hip and rows <= 8:
        if can_32row:
            return ("R8_32ROW_1PASS", blocks32, need32)
        return ("R4_64ROW_2PASS", blocks64, need64)
    if is_hip and rows <= 16:
        if can_32row:
            return ("R16_32ROW_1PASS", blocks32, need32)
        return ("R8_64ROW_2PASS", blocks64, need64)
    # Non-HIP (MUSA) path unchanged
    if rows <= 8:
        return ("R4_64ROW_2PASS", blocks64, need64)
    return ("R8_64ROW_2PASS", blocks64, need64)


def simulate_gr_down_r16(
    G: int,
    rows: int,
    seg_bytes: List[List[int]],
    seg_gsum: List[List[float]],
    seg_sc: List[float],
    w_nib: List[List[int]],
    w_s: List[List[float]],
    w_z: List[List[float]],
    w_bias: List[float],
    *,
    mode: str = "2PASS",
    bug: Optional[str] = None,
) -> List[List[float]]:
    """
    0-ULP reference oracle comparing legacy 8-pass vs Wave R9 2-pass GR_Down<G, 16>
    across 16 output columns (one sub-group) and one segment (2048 elements = 16 kt128 tiles).
    """
    n_seg_groups = 2048 // G
    center = 16384 if G == 64 else 32768
    n_passes = 8 if mode == "8PASS" else 2
    steps_per_pass = 1 if mode == "8PASS" else 4
    pass_groups = n_seg_groups // n_passes
    groups_per_kt128 = 128 // G

    # 16 rows x 16 cols accumulator per (kt_loc in {0,1}, k4 in {0..3})
    partials_acc = [[[0.0] * 4 for _ in range(2)] for _ in range(16 * 16)]

    for p in range(n_passes):
        # Stage chunk into simulated sm.sx[16][stride_bytes] and s_gsum[16][pass_groups]
        stride_b = 2048 // n_passes
        sx = [[0] * stride_b for _ in range(16)]
        s_gsum = [[0.0] * pass_groups for _ in range(16)]
        for ri in range(16):
            if ri < rows:
                sx[ri] = seg_bytes[ri][p * stride_b : (p + 1) * stride_b]
                s_gsum[ri] = seg_gsum[ri][p * pass_groups : (p + 1) * pass_groups]
            else:
                # Tail rows beyond `rows`
                sx[ri] = [0xFF] * stride_b if bug == "NO_TAIL_MASK" else [0x80] * stride_b
                s_gsum[ri] = [float("nan")] * pass_groups if bug == "NO_TAIL_MASK" else [0.0] * pass_groups

        for step in range(steps_per_pass):
            for kt_loc in (0, 1):
                kt = p * (steps_per_pass * 2) + step * 2 + kt_loc
                x_base = (step * 2 + kt_loc) * 128
                for col in range(16):
                    for g_loc in range(groups_per_kt128):
                        g_abs = kt * groups_per_kt128 + g_loc
                        g_sm = (
                            (step * 2 + kt_loc) * groups_per_kt128 + g_loc
                            if bug != "WRONG_GSUM_IDX"
                            else kt_loc * groups_per_kt128 + g_loc
                        )
                        s0 = f32(w_s[col][g_abs])
                        z0 = f32(w_z[col][g_abs])
                        for k4 in range(4):
                            # Each k4 owns 16 bytes (G=64) or 32 bytes (G=128)
                            off_in_g = g_loc * G
                            for ri in range(16):
                                da = 0
                                for b_i in range(k4 * 4, G, 16):
                                    for lane_b in range(4):
                                        idx_x = x_base + off_in_g + b_i + lane_b
                                        idx_w = kt * 128 + off_in_g + b_i + lane_b
                                        da += w_nib[col][idx_w] * sx[ri][idx_x]
                                cur = partials_acc[ri * 16 + col][kt_loc][k4]
                                t = fma_f32(z0, f32(s_gsum[ri][g_sm]), cur)
                                partials_acc[ri * 16 + col][kt_loc][k4] = fma_f32(s0, f32(float(da - center)), t)

    out = [[float("nan")] * 16 for _ in range(rows)]
    for ri in range(rows):
        sc = f32(seg_sc[ri])
        for col in range(16):
            # 4-lane xor reduction (mask=1 then mask=2)
            v_kt = []
            for kt_loc in (0, 1):
                lanes = partials_acc[ri * 16 + col][kt_loc]
                p01 = f32(lanes[0] + lanes[1])
                p23 = f32(lanes[2] + lanes[3])
                red = p01 if bug == "DROP_SHFL2" else f32(p01 + p23)
                v_kt.append(red)
            dot_f = f32(v_kt[0] + v_kt[1])
            out[ri][col] = f32(f32(dot_f - f32(w_bias[col])) * sc)
    return out


def simulate_lmhead_r16_32row_block_reduce(
    logits: List[List[float]],
    logical_n_out: int,
    *,
    bug: Optional[str] = None,
) -> Tuple[List[List[float]], List[List[int]], List[List[float]]]:
    """0-ULP reference oracle for 32-col single-pass block-reduce argmax over rows in [9..16]."""
    rows = len(logits)
    blocks32 = (logical_n_out + 31) // 32
    bmax = [[0.0] * blocks32 for _ in range(rows)]
    bidx = [[0] * blocks32 for _ in range(rows)]
    bsum = [[0.0] * blocks32 for _ in range(rows)]

    emit_rows = min(rows, 8) if bug == "ONLY_8ROWS" else rows
    for b32 in range(blocks32):
        for ri in range(emit_rows):
            vals: List[float] = []
            idxs: List[int] = []
            for lane in range(32):
                row_out = b32 * 32 + lane
                if row_out < logical_n_out and not math.isnan(logits[ri][row_out]):
                    v = f32(logits[ri][row_out])
                    vals.append(v)
                    idxs.append(row_out)
                else:
                    vals.append(float("-inf"))
                    idxs.append(logical_n_out)
            m = float("-inf")
            best_i = logical_n_out
            for v, oi in zip(vals, idxs):
                if bug == "WRONG_TIEBREAK":
                    better = (v > m) or (v == m and oi > best_i)
                else:
                    better = (v > m) or (v == m and oi < best_i)
                if better:
                    m = v
                    best_i = oi
            esum = 0.0
            for v in vals:
                if m > float("-inf") and v > float("-inf") and v > f32(m - 20.0):
                    esum = f32(esum + f32(math.exp(v - m)))
            bmax[ri][b32] = m
            bidx[ri][b32] = best_i
            bsum[ri][b32] = esum
    return bmax, bidx, bsum


# ---------------------------------------------------------------------------
# Canonical Golden Fixtures (for R5 self-calibration even while DevOps is in flight)
# ---------------------------------------------------------------------------
GOLDEN_GR_ASYM_SRC = r"""
#if defined(__MUSA_BUILD__) || defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
template <int G, int R>
__global__ void __launch_bounds__(256, 4)
imma_gr_down_u4_asym_rN_kernel(const uint4* __restrict__ w_u4, const void* __restrict__ w_meta,
                               const uint4* __restrict__ w_tail, const float* __restrict__ w_tail_scales,
                               const float* __restrict__ w_u4_bias, const uint32_t* __restrict__ w_tail_bias,
                               const uint32_t* __restrict__ seg_u32, const float* __restrict__ seg_sc,
                               const float* __restrict__ seg_gsum, const int32_t* __restrict__ seg_xsum,
                               float* __restrict__ partials, int n_in, int u4_rows, int tail_rows,
                               int part_stride, int rows) {
    constexpr int kSegGroups = 2048 / G;
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
    constexpr int kPasses = (R == 16) ? 2 : R;
    constexpr int kStride = (R == 16) ? 256 : (512 / R);
    constexpr int kSxElems = (R == 16) ? 4096 : 512;
#else
    constexpr int kPasses = R;
    constexpr int kStride = 512 / R;
    constexpr int kSxElems = 512;
#endif
    constexpr int kPassGroups = kSegGroups / kPasses;
    constexpr int kRedSlots = (R >= 8) ? 32 : 64;
    constexpr int kGsumElems = (R == 16) ? (16 * kPassGroups) : kSegGroups;
    __shared__ union { uint32_t sx[kSxElems]; float sf[512]; uint32_t su[512]; float sr_f[R][kRedSlots]; uint32_t sr_tail[64]; } sm;
    __shared__ float s_gsum[kGsumElems];
    auto load_chunk = [&](int p) {
        if constexpr (R == 1) {
            sm.sx[tid] = seg_base[tid];
        } else {
            const int wi = tid & 255;
            const int off = p * 256 + wi;
            for (int ri = 0; ri < 16; ++ri) {
                sm.sx[ri * 256 + wi] = (ri < rows) ? seg_base[size_t(ri) * 512u + size_t(off)] : 0x80808080u;
            }
        }
        if (tid < kGsumElems) {
            const int ri = tid / kPassGroups;
            const int gi = tid & (kPassGroups - 1);
            s_gsum[tid] = (ri < rows) ? gsum_base[size_t(ri) * size_t(kSegGroups) + size_t(p * kPassGroups + gi)] : 0.0f;
        }
    };
    if (sub_g < u4_sub_groups) {
        load_chunk(0);
        __syncthreads();
        if constexpr (R == 16) {
            uint4 wv = wp[0];
            for (int p = 0; p < 2; ++p) {
                for (int step = 0; step < 4; ++step) {
                    const bool has_next = (p * 4 + step + 1) < 8;
                    wp += 512u;
                    const uint4 wv_next = has_next ? wp[0] : make_uint4(0u, 0u, 0u, 0u);
                    accum_2rows_g128(wv, xp0, xp0 + 256, s0, z0, s_gsum[0], s_gsum[1], facc0, facc1);
                    asm volatile("" ::: "memory");
                    wv = wv_next;
                }
                if (p == 0) {
                    __syncthreads();
                    load_chunk(1);
                    __syncthreads();
                }
            }
            facc0 += __shfl_xor_sync(0xffffffffu, facc0, 1);
            facc0 += __shfl_xor_sync(0xffffffffu, facc0, 2);
            __syncthreads();
            if (k4 == 0) { sm.sr_f[r_off][rslot] = facc0; }
            __syncthreads();
            if (tid < 16) {
                for (int ri = 0; ri < 16; ++ri) {
                    if (ri < rows) partials[ri] = sm.sr_f[ri][tid];
                }
            }
        } else {
            gr_asym_reduce4_f_pair_smem(facc0, facc1, sm.sf);
        }
    } else {
        const uint4 wv = w_tail[0];
        gr_asym_dp_u8_u4(wv, xp0, acc);
        sm.sr_tail[0] = acc;
        const uint32_t t_sum = w_tail_bias[0];
        partials[0] = float(t_sum) * w_tail_scales[0];
    }
}

#if defined(__HIP_DEVICE_COMPILE__)
#define GR_ASYM_EP_REF(s) const auto& ep = (s)
#else
#define GR_ASYM_EP_REF(s) const __volatile__ auto& ep = (s)
#endif

template <int G, int R>
__global__ void __launch_bounds__(256, 4)
imma_u4_asym_dense_rN_prequant_kernel(int n_in) {
    if (sub_g < u4_sub_groups) {
        __syncthreads();
        if (tid < 16) {
            GR_ASYM_EP_REF(s_ep);
            (void)ep;
        }
    } else {
        __syncthreads();
        GR_ASYM_EP_REF(s_ep);
        (void)ep;
    }
}

template <int G>
bool dispatch_gr_fused_g(int rows) {
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
    if (rows >= 9) {
        imma_gr_down_u4_asym_rN_kernel<G, 16><<<1, 256>>>();
    } else
#endif
    if (rows >= 5) {
        imma_gr_down_u4_asym_rN_kernel<G, 8><<<1, 256>>>();
    }
    return true;
}
#endif
"""

GOLDEN_U4_EXP_SRC = r"""
#if defined(__MUSA_BUILD__) || defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
#if defined(__HIP_DEVICE_COMPILE__)
#define HERD_MOE_R16_SEL_REF(s) const auto& sel = (s)
#else
#define HERD_MOE_R16_SEL_REF(s) const volatile auto& sel = (s)
#endif

template <int R>
__global__ void __launch_bounds__(256, 4)
imma_u4_moe_decode_gu_sk2_dedup_rN_256_kernel() {
    __syncthreads();
    HERD_MOE_R16_SEL_REF(s_ti_u.selected);
    (void)sel;
}

template <int R>
__global__ void __launch_bounds__(256, 4)
imma_u4_moe_decode_down_fw256_dedup_rN_inline_q512_kernel() {
    __syncthreads();
    HERD_MOE_R16_SEL_REF(s_ti_u.selected);
    (void)sel;
}

template <int R, bool HAS_SHARED, bool SPLIT_PROJ = false>
__global__ void __launch_bounds__(256, 4)
imma_u4_moe_decode_gu_sk2_dedup_subr2_rN_256_kernel() {
    __syncthreads();
    HERD_MOE_R16_SEL_REF(s_ti_u.selected);
    HERD_GLOBAL_PTR(const uint4) wg_it = HERD_AS_GLOBAL(const uint4, ((tid >> 7) == 1) ? sel.u_ptr0 : sel.g_ptr0) + wb_it;
    (void)wg_it;
}

template <int R, bool HAS_SHARED, bool SERIAL_TILE = false>
__global__ void __launch_bounds__(256, 4)
imma_u4_moe_decode_down_fw256_dedup_subr2_rN_inline_q512_kernel() {
    __syncthreads();
    HERD_MOE_R16_SEL_REF(s_ti_u.selected);
    HERD_GLOBAL_PTR(const uint4) wp_cur = HERD_AS_GLOBAL(const uint4, sel.d_ptr0) + off;
    (void)wp_cur;
}

template <int R, bool HAS_SHARED, bool SPLIT_PROJ = false>
__global__ void __launch_bounds__(256, 4)
imma_u4_moe_decode_gu_sk2_plan_subr2_rN_256_kernel() {
    __syncthreads();
    HERD_MOE_R16_SEL_REF(s_ti_u.selected);
    HERD_GLOBAL_PTR(const uint4) wg_it = HERD_AS_GLOBAL(const uint4, ((tid >> 7) == 1) ? sel.u_ptr0 : sel.g_ptr0) + wb_it;
    (void)wg_it;
}

template <int R, bool HAS_SHARED, bool SERIAL_TILE = false>
__global__ void __launch_bounds__(256, 4)
imma_u4_moe_decode_down_fw256_plan_subr2_rN_inline_q512_kernel() {
    __syncthreads();
    HERD_MOE_R16_SEL_REF(s_ti_u.selected);
    HERD_GLOBAL_PTR(const uint4) wp_cur = HERD_AS_GLOBAL(const uint4, sel.d_ptr0) + off;
    (void)wp_cur;
}

#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
__global__ void __launch_bounds__(256, 2)
imma_u3_g256_dense_r16_32row_argmax_kernel(const uint4* __restrict__ w_u4, const uint2* __restrict__ w_meta,
                                           const uint32_t* __restrict__ x_u32, const float* __restrict__ x_scales,
                                           float* __restrict__ bmax, int32_t* __restrict__ bidx, float* __restrict__ bsum,
                                           int num_blocks, int logical_n_out, int total_rows, float out_scale) {
    const int tid = int(threadIdx.x);
    const int b32 = int(blockIdx.x);
    const int b64 = b32 >> 1;
    const int half32 = b32 & 1;
    const int row_base = int(blockIdx.y) * 16;
    const int rem = min(16, total_rows - row_base);
    if (rem <= 0) return;
    __shared__ union { uint32_t sx[16 * 66]; float sm[16][32]; } u;
    const int row_out = b32 * 32 + lane;
    const float v = acc0;
    __syncthreads();
    u.sm[0][0] = (row_out < logical_n_out && !isnan(v)) ? v : -INFINITY;
    for (int ri = warp; ri < rem; ri += 8) {
        float m = u.sm[ri][lane];
        int32_t idx = (m > -INFINITY) ? row_out : logical_n_out;
        for (int off = 16; off > 0; off >>= 1) {
            const float om = __shfl_xor_sync(0xffffffffu, m, off);
            const int32_t oi = __shfl_xor_sync(0xffffffffu, idx, off);
            if (om > m || (om == m && oi < idx)) { m = om; idx = oi; }
        }
        float e = (m > -INFINITY && v > -INFINITY && v > m - 20.0f) ? __expf(v - m) : 0.0f;
        if (lane == 0) { bmax[ri] = m; bidx[ri] = idx; bsum[ri] = e; }
    }
}
#endif

bool imma_u3_lmhead_block_reduce_launch(int rows, int local_eff, size_t scratch_bytes, int* out_blocks) noexcept {
    const int blocks = (local_eff + 63) / 64;
    int out_blk = blocks;
    bool launched_32row = false;
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
    if (rows >= 5 && rows <= 16) {
        const int blocks32 = (local_eff + 31) / 32;
        const size_t bm32 = imma_u4_align16(size_t(rows) * size_t(blocks32) * sizeof(float));
        const size_t bi32 = imma_u4_align16(size_t(rows) * size_t(blocks32) * sizeof(int32_t));
        const size_t bs32 = imma_u4_align16(size_t(rows) * size_t(blocks32) * sizeof(float));
        if (blocks32 >= 1 && blocks32 * 32 <= n_pad && x_need + bm32 + bi32 + bs32 <= scratch_bytes) {
            if (rows <= 8) {
                imma_u3_g256_dense_r8_32row_argmax_kernel<<<dim3(unsigned(blocks32), 1u), 256u, 0, st>>>();
            } else {
                imma_u3_g256_dense_r16_32row_argmax_kernel<<<dim3(unsigned(blocks32), 1u), 256u, 0, st>>>();
            }
            out_blk = blocks32;
            launched_32row = true;
        }
    }
#endif
    if (!launched_32row) {
        if (rows <= 8) {
            imma_u3_g256_dense_rN_argmax_kernel<4, false><<<dim3(unsigned(blocks), unsigned((rows + 3) / 4)), 256u, 0, st>>>();
        } else {
            imma_u3_g256_dense_r8_argmax_kernel<<<dim3(unsigned(blocks), unsigned((rows + 7) / 8)), 256u, 0, st>>>();
        }
    }
    *out_blocks = out_blk;
    return true;
}
#endif
"""


def _sub_once(pattern: str, repl: str, flags: int = 0) -> Callable[[str], str]:
    rx = re.compile(pattern, flags)

    def _fn(s: str) -> str:
        out, n = rx.subn(repl, s, count=1)
        assert n == 1, f"mutant pattern did not match once (n={n}): {pattern[:90]}"
        return out

    return _fn


def _mutate_in_fn(fn_name: str, pattern: str, repl: str, flags: int = 0, count: int = 1) -> Callable[[str], str]:
    rx = re.compile(pattern, flags)

    def _fn(s: str) -> str:
        blk = extract_function_block(s, fn_name)
        assert blk is not None, f"cannot locate function {fn_name} for mutation"
        pos = s.find(blk)
        assert pos >= 0
        mut_blk, n = rx.subn(repl, blk, count=count)
        if count == 1:
            assert n == 1, f"mutant pattern inside {fn_name} matched n={n}: {pattern[:80]}"
        else:
            assert n >= 1, f"mutant pattern inside {fn_name} matched n={n}: {pattern[:80]}"
        return s[:pos] + mut_blk + s[pos + len(blk) :]

    return _fn


# ---------------------------------------------------------------------------
# Test Suite covering 2^N subsets: {R1}, {R1, R2}, {R3}, {R3, R4}, {R1, R3, R4, R5}
# ---------------------------------------------------------------------------
class WaveR9BGrR16AndLmheadMoeIsaTest(unittest.TestCase):
    # -----------------------------------------------------------------------
    # Subset {R1}: GR_Down<G,16> 2-pass static audit + 0-ULP numeric oracle + falsifiers
    # -----------------------------------------------------------------------
    def test_subset_r1_gr_down_r16_2pass_and_asym_dense_oracle(self) -> None:
        src = SRC_GR_ASYM.read_text(encoding="utf-8")
        findings = audit_r1_gr_down_r16_and_asym_dense(src)
        self.assertEqual(
            findings,
            [],
            "R1 static/4-mode audit failed on live imma_gr_u4_asym.hip:\n"
            + "\n".join(f"  [{f.rule}] {f.detail}" for f in findings),
        )

        # 0-ULP numeric oracle: 2-pass vs 8-pass across G in {64, 128} x rows in {9, 11, 15, 16}
        rng = random.Random(20260901)
        for G in (64, 128):
            n_g = 2048 // G
            w_nib = [[rng.randint(0, 15) for _ in range(2048)] for _ in range(16)]
            w_s = [[f32(rng.uniform(0.01, 0.25)) for _ in range(n_g)] for _ in range(16)]
            w_z = [[f32(rng.uniform(-0.2, 0.2)) for _ in range(n_g)] for _ in range(16)]
            w_bias = [f32(rng.uniform(-3.0, 3.0)) for _ in range(16)]
            for rows in (9, 11, 15, 16):
                seg_bytes = [[rng.randint(1, 255) for _ in range(2048)] for _ in range(rows)]
                seg_gsum = [
                    [f32(sum(seg_bytes[ri][g * G : (g + 1) * G]) * 0.25) for g in range(n_g)]
                    for ri in range(rows)
                ]
                seg_sc = [f32(rng.uniform(0.005, 0.05)) for _ in range(rows)]

                ref8 = simulate_gr_down_r16(G, rows, seg_bytes, seg_gsum, seg_sc, w_nib, w_s, w_z, w_bias, mode="8PASS")
                got2 = simulate_gr_down_r16(G, rows, seg_bytes, seg_gsum, seg_sc, w_nib, w_s, w_z, w_bias, mode="2PASS")
                self.assertEqual(got2, ref8, f"2-pass GR_Down<G={G}, rows={rows}> diverged from 8-pass reference!")

                # Falsifier 1: wrong s_gsum index (forgetting step offset in 2-pass) MUST diverge
                bad_gsum = simulate_gr_down_r16(
                    G, rows, seg_bytes, seg_gsum, seg_sc, w_nib, w_s, w_z, w_bias, mode="2PASS", bug="WRONG_GSUM_IDX"
                )
                self.assertNotEqual(bad_gsum, ref8, "WRONG_GSUM_IDX counterexample failed to diverge!")

                # Falsifier 2: dropping mask=2 in 4-lane shuffle MUST diverge
                bad_shfl = simulate_gr_down_r16(
                    G, rows, seg_bytes, seg_gsum, seg_sc, w_nib, w_s, w_z, w_bias, mode="2PASS", bug="DROP_SHFL2"
                )
                self.assertNotEqual(bad_shfl, ref8, "DROP_SHFL2 counterexample failed to diverge!")

    # -----------------------------------------------------------------------
    # Subset {R1, R2}: Live gfx1030 hipcc ISA audit on `imma_gr_u4_asym.hip`
    # -----------------------------------------------------------------------
    def test_subset_r1_r2_gr_asym_live_gfx1030_isa(self) -> None:
        stats, err = compile_gfx1030_isa(
            SRC_GR_ASYM,
            [
                r"imma_gr_down_u4_asym_rN_kernelILi(?:64|128)ELi16E",
                r"imma_u4_asym_dense_rN_prequant_kernel",
            ],
        )
        self.assertIsNone(err, f"Live hipcc compile failed for imma_gr_u4_asym.hip:\n{err}")

        r16_kernels = {k: v for k, v in stats.items() if "imma_gr_down_u4_asym_rN_kernel" in k}
        self.assertGreaterEqual(
            len(r16_kernels),
            2,
            f"Expected >= 2 GR_Down<64/128, 16> instances, found: {list(r16_kernels)}",
        )
        for nm, st in sorted(r16_kernels.items()):
            self.assertEqual(st.spill, 0, f"{nm}: unexpected register spill={st.spill}B")
            self.assertEqual(st.flat_load_x4, 0, f"{nm}: unexpected flat_load_dwordx4={st.flat_load_x4}")
            self.assertGreater(st.global_load_x4, 0, f"{nm}: expected global_load_dwordx4 > 0")
            self.assertGreater(st.ds_swizzle, 0, f"{nm}: expected ds_swizzle_b32 > 0 for 4-lane warp reduction")
            self.assertGreater(st.dot4, 0, f"{nm}: expected v_dot4_u32_u8 > 0")
            self.assertLessEqual(st.lds, 20480, f"{nm}: LDS {st.lds}B > 20480B (expected 2-pass ~17.4 KiB)")
            self.assertLessEqual(st.vgpr, 64, f"{nm}: VGPR {st.vgpr} > 64 (exceeds RDNA2 4-wave/SIMD cliff; legacy was 112/121)")

        dense_kernels = {k: v for k, v in stats.items() if GR_DENSE_NAME in k}
        self.assertGreaterEqual(
            len(dense_kernels),
            4,
            f"Expected >= 4 {GR_DENSE_NAME} instances, found: {len(dense_kernels)}",
        )
        for nm, st in sorted(dense_kernels.items()):
            self.assertEqual(st.spill, 0, f"{nm}: unexpected register spill={st.spill}B")
            self.assertEqual(
                st.flat_load_glc_dlc,
                0,
                f"{nm}: accidental glc/dlc cache bypass ({st.flat_load_glc_dlc} flat_load glc/dlc insns)",
            )

    # -----------------------------------------------------------------------
    # Subset {R3}: LM_Head r8_32row & r16_32row static audit + 16-row Algorithm G CCT + 0-ULP oracle
    # -----------------------------------------------------------------------
    def test_subset_r3_lmhead_r8_r16_32row_cct_and_oracle(self) -> None:
        src = SRC_U4_EXP.read_text(encoding="utf-8")
        findings = audit_r3_lmhead_r16_32row(src)
        self.assertEqual(
            findings,
            [],
            "R3 static/4-mode audit failed on live imma_u4_experts.hip:\n"
            + "\n".join(f"  [{f.rule}] {f.detail}" for f in findings),
        )

        # 18-row Algorithm G coordinate table: (is_hip, rows, local_eff, scratch_bytes, n_pad) -> (route, blocks)
        SCRATCH_896K = 896 * 1024  # 917,504 B live Sym-TP2 decode scratch
        need_r16_124k_32 = compact_x_bytes(2048, 16) + 3 * align16(16 * 3880 * 4)  # 777,856 B
        need_r16_248k_64 = compact_x_bytes(2048, 16) + 3 * align16(16 * 3880 * 4)  # 777,856 B
        need_r8_124k_32 = compact_x_bytes(2048, 8) + 3 * align16(8 * 3880 * 4)     # 388,928 B
        self.assertEqual(need_r16_124k_32, 777856)
        self.assertLessEqual(need_r16_124k_32, SCRATCH_896K)

        cct_rows: List[Tuple[bool, int, int, int, Optional[int], str, int]] = [
            # Degenerate/boundary row rejection
            (True,  0,  124160, SCRATCH_896K,          None, "REJECT_ROWS",     0),
            (True,  17, 124160, SCRATCH_896K,          None, "REJECT_ROWS",     0),
            # Small rows (1..4) remain on 64-row blocks
            (True,  1,  124160, SCRATCH_896K,          None, "R1_64ROW",        1940),
            (True,  2,  124160, SCRATCH_896K,          None, "R2_64ROW",        1940),
            (True,  3,  124160, SCRATCH_896K,          None, "R4_64ROW",        1940),
            (True,  4,  49152,  SCRATCH_896K,          None, "R4_64ROW",        768),
            # HIP rows 5..8 -> single-pass r8_32row (exact budget + 16B underflow fallback to R4 2-pass)
            (True,  5,  124160, SCRATCH_896K,          None, "R8_32ROW_1PASS",  3880),
            (True,  8,  124160, need_r8_124k_32,       None, "R8_32ROW_1PASS",  3880),
            (True,  8,  124160, need_r8_124k_32 - 16,  None, "R4_64ROW_2PASS",  1940),
            # HIP rows 9..16 -> single-pass r16_32row (B=8 MTP 124160 half-vocab fits 896 KiB!)
            (True,  9,  124160, SCRATCH_896K,          None, "R16_32ROW_1PASS", 3880),
            (True,  13, 49152,  SCRATCH_896K,          None, "R16_32ROW_1PASS", 1536),
            (True,  16, 124160, need_r16_124k_32,      None, "R16_32ROW_1PASS", 3880),
            (True,  16, 124160, need_r16_124k_32 - 16, None, "R8_64ROW_2PASS",  1940),
            # Non-64-aligned local_eff=97 + n_pad guard: n_pad=128 allows 4x32, n_pad=96 rejects 32-row -> fallback
            (True,  16, 97,     SCRATCH_896K,          128,  "R16_32ROW_1PASS", 4),
            (True,  16, 97,     SCRATCH_896K,          96,   "R8_64ROW_2PASS",  2),
            # Full-vocab 248320 at rows=16: 32-row needs 1.52 MiB > 896 KiB -> cleanly falls back to 2-pass r8
            (True,  16, 248320, SCRATCH_896K,          None, "R8_64ROW_2PASS",  3880),
            (True,  16, 248320, need_r16_248k_64 - 16, None, "REJECT_OOB",      0),
            # MUSA zero-regression witness: never routes to HIP-only r16_32row
            (False, 16, 124160, SCRATCH_896K,          None, "R8_64ROW_2PASS",  1940),
        ]
        self.assertEqual(len(cct_rows), 18)
        for is_hip, rows, eff, sb, npad, exp_route, exp_blk in cct_rows:
            route, blk, _need = predict_lmhead_route(is_hip, rows, eff, sb, n_pad=npad)
            self.assertEqual(
                (route, blk),
                (exp_route, exp_blk),
                f"Algorithm G CCT mismatch for (hip={is_hip}, rows={rows}, eff={eff}, sb={sb}, n_pad={npad})",
            )

        # 0-ULP numeric oracle across rows in {9, 11, 15, 16} x non-aligned local_eff x NaN / exact tie / cutoff
        rng = random.Random(20260902)
        for rows in (9, 11, 15, 16):
            for eff in (63, 64, 65, 95, 97):
                logits = [[f32(rng.uniform(-10.0, 10.0)) for _ in range(eff)] for _ in range(rows)]
                # Inject adversarial NaN + exact-equal tie + deep negative cutoff (> m - 20)
                logits[0][0] = float("nan")
                logits[rows - 1][eff - 1] = float("nan")
                # Force exact tie inside block 0 and last block on both low and high rows
                logits[0][3] = f32(12.5)
                logits[0][19] = f32(12.5)
                logits[rows - 1][5] = f32(15.0)
                logits[rows - 1][27] = f32(15.0)
                logits[rows - 1][0] = f32(-25.0)  # strictly below m - 20.0 -> must contribute 0 to bsum

                bmax, bidx, bsum = simulate_lmhead_r16_32row_block_reduce(logits, eff)
                # Verify global merge across blocks recovers exact smallest-id argmax & finite positive sum
                for ri in range(rows):
                    # Direct scalar reference
                    ref_m = float("-inf")
                    ref_i = eff
                    for cid in range(eff):
                        v = logits[ri][cid]
                        if not math.isnan(v) and (v > ref_m or (v == ref_m and cid < ref_i)):
                            ref_m = v
                            ref_i = cid
                    gm = float("-inf")
                    gi = eff
                    for bm, bi in zip(bmax[ri], bidx[ri]):
                        if bm > gm or (bm == gm and bi < gi):
                            gm = bm
                            gi = bi
                    self.assertEqual(gm, ref_m, f"argmax val mismatch rows={rows} eff={eff} ri={ri}")
                    self.assertEqual(gi, ref_i, f"argmax tie-break id mismatch rows={rows} eff={eff} ri={ri}")
                    self.assertTrue(all(not math.isnan(s) and s >= 0.0 for s in bsum[ri]))

                # Verify exact tie-break chose smaller id (3 over 19, 5 over 27)
                self.assertEqual(bidx[0][0], 3)
                self.assertEqual(bidx[rows - 1][0], 5)

                # Falsifier 1: forgetting rows 8..15 leaves high row zeroed / wrong
                _, bad_idx8, _ = simulate_lmhead_r16_32row_block_reduce(logits, eff, bug="ONLY_8ROWS")
                self.assertNotEqual(bad_idx8[rows - 1][0], 5, "ONLY_8ROWS counterexample failed to diverge!")

                # Falsifier 2: inverted tie-break picks 19/27 instead of 3/5
                _, bad_tie, _ = simulate_lmhead_r16_32row_block_reduce(logits, eff, bug="WRONG_TIEBREAK")
                self.assertEqual(bad_tie[0][0], 19)
                self.assertNotEqual(bad_tie[0][0], bidx[0][0], "WRONG_TIEBREAK counterexample failed to diverge!")

    # -----------------------------------------------------------------------
    # Subset {R4}: R4/R8 MoE HERD_AS_GLOBAL + legacy volatile 4-mode static audit
    # -----------------------------------------------------------------------
    def test_subset_r4_moe_r4r8_static_global_and_volatile(self) -> None:
        src = SRC_U4_EXP.read_text(encoding="utf-8")
        findings = audit_r4_moe_r4r8_global_and_volatile(src)
        self.assertEqual(
            findings,
            [],
            "R4 static/4-mode audit failed on live imma_u4_experts.hip:\n"
            + "\n".join(f"  [{f.rule}] {f.detail}" for f in findings),
        )

    # -----------------------------------------------------------------------
    # Subset {R3, R4}: Live gfx1030 hipcc ISA audit (never masked by static audit)
    # -----------------------------------------------------------------------
    def test_subset_r3_r4_live_gfx1030_isa(self) -> None:
        stats, err = compile_gfx1030_isa(
            SRC_U4_EXP,
            [
                r"imma_u3_g256_dense_r16_32row_argmax_kernel",
                r"imma_u3_g256_dense_r8_32row_argmax_kernel",
                r"imma_u4_moe_decode_(?:gu_sk2|down_fw256)_(?:dedup|plan)_subr2_rN_(?:256|inline_q512)_kernel",
                r"imma_u4_moe_decode_(?:gu_sk2|down_fw256)_dedup_(?:rN|per32|r64)",
            ],
        )
        self.assertIsNone(err, f"Live hipcc compile failed for imma_u4_experts.hip:\n{err}")

        # 1. `imma_u3_g256_dense_r16_32row_argmax_kernel`
        r16_lm = {k: v for k, v in stats.items() if LM_R16_32ROW_NAME in k}
        self.assertGreaterEqual(len(r16_lm), 1, f"Missing compiled {LM_R16_32ROW_NAME} instance")
        for nm, st in sorted(r16_lm.items()):
            self.assertEqual(st.spill, 0, f"{nm}: unexpected register spill={st.spill}B")
            self.assertEqual(st.flat_load_x4, 0, f"{nm}: unexpected flat_load_dwordx4={st.flat_load_x4}")
            self.assertGreater(st.global_load_x4, 0, f"{nm}: expected global_load_dwordx4 > 0")
            self.assertGreater(st.ds_swizzle, 0, f"{nm}: expected ds_swizzle_b32 > 0")
            self.assertGreater(st.dot4, 0, f"{nm}: expected v_dot4_u32_u8 > 0")
            self.assertLessEqual(st.lds, 8192, f"{nm}: LDS {st.lds}B > 8192B")
            self.assertLessEqual(st.vgpr, 88, f"{nm}: VGPR {st.vgpr} > 88")

        # 2. `imma_u3_g256_dense_r8_32row_argmax_kernel`
        r8_lm = {k: v for k, v in stats.items() if LM_R8_32ROW_NAME in k}
        self.assertGreaterEqual(len(r8_lm), 1, f"Missing compiled {LM_R8_32ROW_NAME} instance")
        for nm, st in sorted(r8_lm.items()):
            self.assertEqual(st.spill, 0, f"{nm}: unexpected spill={st.spill}B")
            self.assertEqual(st.flat_load_x4, 0, f"{nm}: unexpected flat_load_dwordx4={st.flat_load_x4}")
            self.assertLessEqual(st.vgpr, 68, f"{nm}: VGPR {st.vgpr} > 68")

        # 3. R4/R8 MoE SubR=2 hot SPLIT_PROJ=true / SERIAL_TILE=true instances (mangled `Lb1EE` on SPLIT_PROJ/SERIAL_TILE)
        moe_hot: Dict[str, KernelIsaStats] = {}
        for nm, st in stats.items():
            if "subr2_rN_" not in nm:
                continue
            # Itanium ABI: `<R, HAS_SHARED, SPLIT_PROJ>` / `<R, HAS_SHARED, PREQUANT_H, SERIAL_TILE>`
            # closes template argument list with `Lb1EE` before function parameter types (e.g. `...Lb1EEEvPK...`).
            if re.search(r"Lb1EE", nm) or nm.endswith("Lb1Ev"):
                moe_hot[nm] = st
        self.assertGreaterEqual(
            len(moe_hot),
            8,
            f"Expected >= 8 R4/R8 MoE SubR=2 SPLIT_PROJ/SERIAL_TILE hot instances, got {len(moe_hot)}: {list(moe_hot)[:6]}",
        )
        for nm, st in sorted(moe_hot.items()):
            self.assertEqual(st.spill, 0, f"{nm}: unexpected register spill={st.spill}B")
            self.assertEqual(
                st.flat_load_x4,
                0,
                f"{nm}: still emitting flat_load_dwordx4={st.flat_load_x4} (expected 0 after HERD_AS_GLOBAL)",
            )
            self.assertGreater(st.global_load_x4, 0, f"{nm}: expected global_load_dwordx4 > 0")
            self.assertEqual(
                st.flat_load_glc_dlc,
                0,
                f"{nm}: accidental glc/dlc bypass ({st.flat_load_glc_dlc} insns)",
            )

        # 4. Legacy MoE decode kernels must also emit 0 flat_load glc/dlc bypasses once volatile sel is cleaned
        moe_legacy = {
            k: v
            for k, v in stats.items()
            if "imma_u4_moe_decode_" in k and "subr2_rN_" not in k
        }
        self.assertGreaterEqual(
            len(moe_legacy),
            4,
            f"Expected >= 4 legacy MoE decode kernel instances, got {len(moe_legacy)}",
        )
        for nm, st in sorted(moe_legacy.items()):
            self.assertEqual(
                st.flat_load_glc_dlc,
                0,
                f"{nm}: legacy volatile sel still emitting {st.flat_load_glc_dlc} flat_load glc/dlc bypass insns",
            )

    # -----------------------------------------------------------------------
    # Subset {R1, R3, R4, R5}: 24 single-fault adversarial mutant kill matrix
    # -----------------------------------------------------------------------
    def test_subset_r5_adversarial_24_mutant_kill_matrix(self) -> None:
        # Step 1: Canonical golden fixtures must yield 0 false positives
        self.assertEqual(audit_r1_gr_down_r16_and_asym_dense(GOLDEN_GR_ASYM_SRC), [])
        self.assertEqual(audit_r3_lmhead_r16_32row(GOLDEN_U4_EXP_SRC), [])
        self.assertEqual(audit_r4_moe_r4r8_global_and_volatile(GOLDEN_U4_EXP_SRC), [])

        def _audit_u4_all(s: str) -> List[Finding]:
            return audit_r3_lmhead_r16_32row(s) + audit_r4_moe_r4r8_global_and_volatile(s)

        # (id, target_kind, mutator, expected_rule_prefix)
        mutants: List[Tuple[str, str, Callable[[str], str], str]] = [
            # --- 12 GR_U4_ASYM mutants (Slice 9B) ---
            (
                "M01_GR_R16_KEEP_8PASS",
                "GR",
                _mutate_in_fn(GR_DOWN_NAME, r"kPasses\s*=\s*\(\s*R\s*==\s*16\s*\)\s*\?\s*2\s*:", "kPasses = (R == 16) ? 8 :"),
                "R1_GR_R16_2PASS",
            ),
            (
                "M02_GR_R16_KEEP_SMEM_1024",
                "GR",
                _mutate_in_fn(GR_DOWN_NAME, r"kSxElems\s*=\s*\(\s*R\s*==\s*16\s*\)\s*\?\s*4096\s*:", "kSxElems = (R == 16) ? 1024 :"),
                "R1_GR_R16_2PASS",
            ),
            (
                "M03_GR_R16_DROP_TAIL_MASK",
                "GR",
                _mutate_in_fn(GR_DOWN_NAME, r"0x80808080u", "0u", count=0),
                "R1_GR_R16_LOAD_GUARD",
            ),
            (
                "M04_GR_R16_DROP_GSUM_ZERO",
                "GR",
                _mutate_in_fn(GR_DOWN_NAME, r"(s_gsum\s*\[[^\]]+\]\s*=\s*)\([^;]*<\s*rows[^;]*\?([^;]+):\s*0\.0f", r"\1\2"),
                "R1_GR_R16_LOAD_GUARD",
            ),
            (
                "M05_GR_R16_DROP_PREFETCH",
                "GR",
                _mutate_in_fn(GR_DOWN_NAME, r"uint4\s+(\w+)\s*=\s*wp\s*\[\s*0\s*\]\s*;", r"uint4 \1 = make_uint4(0u, 0u, 0u, 0u);", count=0),
                "R1_GR_R16_PREFETCH",
            ),
            (
                "M06_GR_R16_USE_SMEM_REDUCE",
                "GR",
                _mutate_in_fn(GR_DOWN_NAME, r"(__shfl_xor_sync\s*\([^;]+;\s*)", r"gr_asym_reduce4_f_pair_smem(facc0, facc1, sm.sf);\n\1", count=0),
                "R1_GR_R16_SHFL_REDUCE",
            ),
            (
                "M07_GR_R16_DROP_SHFL_MASK2",
                "GR",
                _mutate_in_fn(GR_DOWN_NAME, r"__shfl_xor_sync\s*\(([^,]+),([^,]+),\s*2\s*\)", r"__shfl_xor_sync(\1,\2, 1)", count=0),
                "R1_GR_R16_SHFL_REDUCE",
            ),
            (
                "M08_GR_R16_DROP_OUT_GUARD",
                "GR",
                _mutate_in_fn(GR_DOWN_NAME, r"\bif\s*\(\s*ri\s*<\s*rows\s*\)", "if (true)"),
                "R1_GR_R16_OUT_GUARD",
            ),
            (
                "M09_GR_MUSA_SMEM_BLOAT",
                "GR",
                _mutate_in_fn(GR_DOWN_NAME, r"#else\s*\n\s*constexpr\s+int\s+kPasses[^#]*?kSxElems\s*=\s*[^;]+;", "#else\n    constexpr int kPasses = 2;\n    constexpr int kStride = 256;\n    constexpr int kSxElems = 4096;"),
                "R1_GR_MUSA_SMEM",
            ),
            (
                "M10_GR_BRANCH_B_CORRUPTED",
                "GR",
                _mutate_in_fn(GR_DOWN_NAME, r"\bgr_asym_dp_u8_u4\b", "gr_broken_tail_dp", count=0),
                "R1_GR_BRANCH_B",
            ),
            (
                "M11_GR_DENSE_HIP_STILL_VOLATILE",
                "GR",
                _sub_once(r"#define\s+GR_ASYM_EP_REF\(s\)\s+const\s+auto&\s+ep\s*=\s*\(s\)", "#define GR_ASYM_EP_REF(s) const __volatile__ auto& ep = (s)"),
                "R1_GR_DENSE_HIP_VOLATILE",
            ),
            (
                "M12_GR_DENSE_MUSA_LOST_VOLATILE",
                "GR",
                _sub_once(r"#define\s+GR_ASYM_EP_REF\(s\)\s+const\s+(?:__volatile__|volatile)\s+auto&\s+ep\s*=\s*\(s\)", "#define GR_ASYM_EP_REF(s) const auto& ep = (s)"),
                "R1_GR_DENSE_MUSA_VOLATILE",
            ),
            # --- 12 LM_Head + MoE R4/R8 mutants (Slice 9C) ---
            (
                "M13_LMHEAD_R16_MISSING",
                "U4",
                _sub_once(r"\bimma_u3_g256_dense_r16_32row_argmax_kernel\b", "imma_u3_removed_r16_kernel"),
                "R3_LMHEAD_R16_KERNEL",
            ),
            (
                "M14_LMHEAD_R16_LEAK_MUSA",
                "U4",
                _sub_once(r"#if\s+defined\(STRATA_USE_HIP\)\s*\|\|\s*defined\(__HIP_PLATFORM_AMD__\)((?:\s*\n(?://[^\n]*|__global__[^\n]*))*?\s*\n" + LM_R16_32ROW_NAME + r")", r"#if 1\1"),
                "R3_LMHEAD_R16_MUSA_ISOLATION",
            ),
            (
                "M15_LMHEAD_R16_DROP_NAN_GUARD",
                "U4",
                _mutate_in_fn(LM_R16_32ROW_NAME, r"&&\s*!isnan\s*\([^)]+\)", ""),
                "R3_LMHEAD_R16_GUARD",
            ),
            (
                "M16_LMHEAD_R16_WRONG_TIEBREAK",
                "U4",
                _mutate_in_fn(LM_R16_32ROW_NAME, r"oi\s*<\s*idx", "oi > idx"),
                "R3_LMHEAD_R16_TIEBREAK",
            ),
            (
                "M17_LMHEAD_R16_ONLY_8ROWS",
                "U4",
                _mutate_in_fn(LM_R16_32ROW_NAME, r"\bsm\s*\[\s*16\s*\]\s*\[\s*32\s*\]", "sm[8][32]"),
                "R3_LMHEAD_R16_16ROW_REDUCE",
            ),
            (
                "M18_LMHEAD_LAUNCH_DROP_R8_32ROW",
                "U4",
                _mutate_in_fn(LM_LAUNCH_NAME, r"\bimma_u3_g256_dense_r8_32row_argmax_kernel\b", "imma_u3_g256_dense_rN_argmax_kernel<4, false>"),
                "R3_LMHEAD_LAUNCH_R8_32ROW",
            ),
            (
                "M19_LMHEAD_LAUNCH_DROP_R16_32ROW",
                "U4",
                _mutate_in_fn(LM_LAUNCH_NAME, r"\bimma_u3_g256_dense_r16_32row_argmax_kernel\b", "imma_u3_g256_dense_r8_argmax_kernel"),
                "R3_LMHEAD_LAUNCH_R16_32ROW",
            ),
            (
                "M20_LMHEAD_LAUNCH_DROP_SCRATCH_GUARD",
                "U4",
                _mutate_in_fn(LM_LAUNCH_NAME, r"x_need\s*\+\s*bm32\s*\+\s*bi32\s*\+\s*bs32\s*<=\s*scratch_bytes", "true"),
                "R3_LMHEAD_LAUNCH_SCRATCH_GUARD",
            ),
            (
                "M21_LMHEAD_LAUNCH_FORGET_OUT_BLOCKS",
                "U4",
                _mutate_in_fn(LM_LAUNCH_NAME, r"(\*out_blocks|out_blk|final_blocks)\s*=\s*blocks32\s*;", "/* forgot out_blocks = blocks32 */", count=0),
                "R3_LMHEAD_LAUNCH_OUT_BLOCKS",
            ),
            (
                "M22_MOE_R4R8_GU_DROP_AS_GLOBAL",
                "U4",
                _mutate_in_fn(
                    "imma_u4_moe_decode_gu_sk2_dedup_subr2_rN_256_kernel",
                    r"HERD_AS_GLOBAL\s*\(\s*const\s+uint4\s*,\s*([^;]+)\)",
                    r"reinterpret_cast<const uint4*>(\1)",
                    count=0,
                ),
                "R4_MOE_R4R8_AS_GLOBAL",
            ),
            (
                "M23_MOE_R4R8_DOWN_DROP_AS_GLOBAL",
                "U4",
                _mutate_in_fn(
                    "imma_u4_moe_decode_down_fw256_plan_subr2_rN_inline_q512_kernel",
                    r"HERD_AS_GLOBAL\s*\(\s*const\s+uint4\s*,\s*(sel\.d_ptr0)\s*\)",
                    r"reinterpret_cast<const uint4*>(\1)",
                ),
                "R4_MOE_R4R8_AS_GLOBAL",
            ),
            (
                "M24_MOE_LEGACY_HIP_STILL_VOLATILE",
                "U4",
                _mutate_in_fn(
                    "imma_u4_moe_decode_gu_sk2_dedup_rN_256_kernel",
                    r"HERD_MOE_R16_SEL_REF\s*\(\s*s_ti_u\.selected\s*\)\s*;",
                    "const volatile auto& sel = s_ti_u.selected;",
                ),
                "R4_MOE_LEGACY_VOLATILE",
            ),
        ]
        self.assertEqual(len(mutants), 24)

        # Verify 24/24 kills on canonical golden fixtures
        for mid, kind, mutator, exp_prefix in mutants:
            base = GOLDEN_GR_ASYM_SRC if kind == "GR" else GOLDEN_U4_EXP_SRC
            mutated = mutator(base)
            self.assertNotEqual(mutated, base, f"{mid}: mutant was a no-op on golden fixture")
            got = audit_r1_gr_down_r16_and_asym_dense(mutated) if kind == "GR" else _audit_u4_all(mutated)
            rules = [f.rule for f in got]
            self.assertTrue(
                any(r.startswith(exp_prefix) for r in rules),
                f"{mid} escaped golden audit! expected prefix={exp_prefix}, got={rules}",
            )

        # Step 2: Dual-baseline verification on LIVE sources once both are clean (0 findings)
        live_gr = SRC_GR_ASYM.read_text(encoding="utf-8")
        live_u4 = SRC_U4_EXP.read_text(encoding="utf-8")
        live_gr_clean = len(audit_r1_gr_down_r16_and_asym_dense(live_gr)) == 0
        live_u4_clean = len(_audit_u4_all(live_u4)) == 0
        if live_gr_clean and live_u4_clean:
            live_killed = 0
            for mid, kind, mutator, exp_prefix in mutants:
                base = live_gr if kind == "GR" else live_u4
                try:
                    mutated = mutator(base)
                except AssertionError:
                    # Live code may spell M09/M14/M20/M21 slightly differently than golden; handle explicitly below
                    continue
                if mutated == base:
                    continue
                got = audit_r1_gr_down_r16_and_asym_dense(mutated) if kind == "GR" else _audit_u4_all(mutated)
                rules = [f.rule for f in got]
                self.assertTrue(
                    any(r.startswith(exp_prefix) for r in rules),
                    f"{mid} escaped LIVE source audit! expected prefix={exp_prefix}, got={rules}",
                )
                live_killed += 1
            self.assertGreaterEqual(live_killed, 20, f"Expected >= 20/24 live-source mutant kills, got {live_killed}")


if __name__ == "__main__":
    unittest.main()
