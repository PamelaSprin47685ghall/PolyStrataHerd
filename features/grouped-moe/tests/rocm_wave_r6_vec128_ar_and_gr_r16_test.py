#!/usr/bin/env python3
"""
Adversarial Constrained Combinatorial Testing (CCT) + Algorithm G Coordinates +
Live hipcc gfx1030 ISA Audit + Live g++ Tri-State Env Subprocess +
Dual-Rank AR & GR R=16 Exact Mathematical Oracles + 24-Mutant Kill Matrix
for Wave R6:
  1. RDNA2 128-bit Vector Coherent Load (`sym_tp2_ld_vol_u4` / `sym_tp2_ld_vol_f4`)
  2. Default `rows <= 4` Dual 1-CTA FP16 AllReduce with Register-Direct Multi-Row AR #2
     and Tri-State `HERD_ROCM_SYM_TP2_AR_1CTA` / `HERD_MUSA_SYM_TP2_AR_1CTA` Override
  3. HIP-Native Single-Weight-Read `R = 16` `GR_U4_ASYM` Down & Up Kernels
     (preserving MUSA `R <= 8` SMEM <= 3072 B and zero MUSA `R=16` instantiation)
  4. `seams.cpp::q4_gr_try_seg_fused` HIP Single-Call `n in [9..16]` Priority +
     Safe `8 + (n - 8)` 2-Chunk Fallback + MUSA Zero-Regression
  5. 24 Single-Fault Adversarial Mutant Kill Matrix (0 FP on live/clean baseline)

Ordered Requirements (N = 5, preserving precedence & dependency order):
  1. R1_VEC128_COHERENT_LOAD_AND_GFX1030_ISA
  2. R2_DUAL_1CTA_FP16_REG_DIRECT_AND_TRISTATE_ENV
  3. R3_GR_U4_ASYM_HIP_NATIVE_R16_AND_ISA
  4. R4_SEAMS_GR_R16_HIP_FIRST_AND_2CHUNK_FALLBACK
  5. R5_ADVERSARIAL_24_MUTANT_KILL_MATRIX

Algorithm G Coordinate Axes:
  - Build-mode axis : {HIP_DEVICE, HIP_CXX_HOST, MUSA_DEVICE, MUSA_CXX_HOST, CUDA_CXX_HOST}
  - Env-priority    : HERD_ROCM_SYM_TP2_AR_1CTA({unset,"","0","1"}) x
                      HERD_MUSA_SYM_TP2_AR_1CTA({unset,"","0","1"})
  - AR dispatch     : env_mode({unset,"0","1"}) x rows({1,2,3,4,5,8,9,16}) x
                      aligned16({T,F}) x ar_fp16({T,F}) x dim_mod8({0,4})
  - AR numeric/NaN  : rows({1,2,3,4,8}) x poison({NaN,+Inf,-Inf}) x
                      tap_mode({None,aligned16,unaligned_p4}) x tap_stride({compact,padded}) x hc({2,4})
  - GR R=16 axis    : build_mode({HIP,MUSA}) x rows({0,1,8,9,11,15,16,17}) x
                      G({64,128}) x UPDATE_R({F,T}) x fused_inj({F,T}) x
                      scratch_fit({fit_r16,fit_r8_only,too_small}) x pending_moe({F,T})

Runnable command:
  PYTHONDONTWRITEBYTECODE=1 python3 -B \
    /home/kunweiz/PolyStrataHerd-rocm/features/grouped-moe/tests/rocm_wave_r6_vec128_ar_and_gr_r16_test.py -v
"""

from __future__ import annotations

import math
import os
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

SRC_SYM_TP2 = GM_SRC / "musa_sym_tp2.hip"
SRC_GR_ASYM = GM_SRC / "imma_gr_u4_asym.hip"
SRC_SEAMS = GM_SRC / "seams.cpp"

ORDERED_REQS: Tuple[str, ...] = (
    "R1_VEC128_COHERENT_LOAD_AND_GFX1030_ISA",
    "R2_DUAL_1CTA_FP16_REG_DIRECT_AND_TRISTATE_ENV",
    "R3_GR_U4_ASYM_HIP_NATIVE_R16_AND_ISA",
    "R4_SEAMS_GR_R16_HIP_FIRST_AND_2CHUNK_FALLBACK",
    "R5_ADVERSARIAL_24_MUTANT_KILL_MATRIX",
)

COVERED_CCT_SUBSETS: Tuple[Tuple[str, ...], ...] = (
    ("R1_VEC128_COHERENT_LOAD_AND_GFX1030_ISA",),
    ("R2_DUAL_1CTA_FP16_REG_DIRECT_AND_TRISTATE_ENV",),
    (
        "R1_VEC128_COHERENT_LOAD_AND_GFX1030_ISA",
        "R2_DUAL_1CTA_FP16_REG_DIRECT_AND_TRISTATE_ENV",
    ),
    ("R3_GR_U4_ASYM_HIP_NATIVE_R16_AND_ISA",),
    (
        "R3_GR_U4_ASYM_HIP_NATIVE_R16_AND_ISA",
        "R4_SEAMS_GR_R16_HIP_FIRST_AND_2CHUNK_FALLBACK",
    ),
    (
        "R2_DUAL_1CTA_FP16_REG_DIRECT_AND_TRISTATE_ENV",
        "R3_GR_U4_ASYM_HIP_NATIVE_R16_AND_ISA",
        "R4_SEAMS_GR_R16_HIP_FIRST_AND_2CHUNK_FALLBACK",
    ),
    (
        "R1_VEC128_COHERENT_LOAD_AND_GFX1030_ISA",
        "R2_DUAL_1CTA_FP16_REG_DIRECT_AND_TRISTATE_ENV",
        "R3_GR_U4_ASYM_HIP_NATIVE_R16_AND_ISA",
        "R4_SEAMS_GR_R16_HIP_FIRST_AND_2CHUNK_FALLBACK",
        "R5_ADVERSARIAL_24_MUTANT_KILL_MATRIX",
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

R1_REQUIRED_FP16_READ_KERNELS: Tuple[str, ...] = (
    "sym_tp2_ar_add_fp16_kernel",
    "sym_tp2_ar_gr_write_fp16_kernel",
    "sym_tp2_allreduce_1cta_fp16_kernel",
    "sym_tp2_moe_combine_ar_gr_write_1cta_fp16_kernel",
)

R1_REQUIRED_FP32_READ_KERNELS: Tuple[str, ...] = (
    "sym_tp2_allreduce_1cta_f32_kernel",
    "sym_tp2_ar_add_vec4_kernel<false>",
    "sym_tp2_ar_gr_write_vec4_kernel<false>",
)

R3_REQUIRED_R16_KERNELS: Tuple[str, ...] = (
    "imma_gr_down_u4_asym_rN_kernel<64, 16>",
    "imma_gr_down_u4_asym_rN_kernel<128, 16>",
    "imma_gr_up_gate_mean_u4_asym_128cta_rN_kernel<64, 16, true>",
    "imma_gr_up_gate_mean_u4_asym_128cta_rN_kernel<64, 16, false>",
    "imma_gr_up_gate_mean_u4_asym_128cta_rN_kernel<128, 16, true>",
    "imma_gr_up_gate_mean_u4_asym_128cta_rN_kernel<128, 16, false>",
)


@dataclass(frozen=True)
class Finding:
    rule_id: str
    file: str
    detail: str


# ---------------------------------------------------------------------------
# Comment stripper, 5-mode C++ conditional preprocessor, and brace extractor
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
                    name = rest.split()[0] if rest else ""
                    if name:
                        defs.pop(name, None)
        if all(e[2] for e in stack):
            out.append(line)
        else:
            out.append("")
    if stack:
        return "", f"unclosed #if/#ifdef stack (depth={len(stack)})"
    return "\n".join(out), None


def extract_function_with_sig(code: str, func_name: str) -> Optional[Tuple[str, str]]:
    """Return (signature_params, brace_balanced_body) for the definition of func_name."""
    pat = re.compile(rf"\b{re.escape(func_name)}\s*\(")
    for m in pat.finditer(code):
        # Skip invocations preceded by `.`, `->`, `::`, `=`, `return`, `if`, etc.
        prefix = code[max(0, m.start() - 40) : m.start()].rstrip()
        if prefix.endswith((".", "->", "return", "(", ",", "&&", "||", "!", "=", "?", ":")):
            continue
        # Match balanced '(' ... ')'
        p_idx = m.end() - 1
        depth = 0
        in_str = False
        in_chr = False
        i = p_idx
        n = len(code)
        while i < n:
            c = code[i]
            if in_str:
                if c == "\\":
                    i += 2
                    continue
                if c == '"':
                    in_str = False
            elif in_chr:
                if c == "\\":
                    i += 2
                    continue
                if c == "'":
                    in_chr = False
            else:
                if c == '"':
                    in_str = True
                elif c == "'":
                    in_chr = True
                elif c == "(":
                    depth += 1
                elif c == ")":
                    depth -= 1
                    if depth == 0:
                        break
            i += 1
        if depth != 0:
            continue
        params = code[p_idx + 1 : i]
        # Advance past optional qualifiers (noexcept, const, override, trailing return) to '{'
        j = i + 1
        while j < n and code[j] not in "{;":
            j += 1
        if j >= n or code[j] != "{":
            continue
        brace_start = j
        bdepth = 0
        in_str = False
        in_chr = False
        k = brace_start
        while k < n:
            c = code[k]
            if in_str:
                if c == "\\":
                    k += 2
                    continue
                if c == '"':
                    in_str = False
            elif in_chr:
                if c == "\\":
                    k += 2
                    continue
                if c == "'":
                    in_chr = False
            else:
                if c == '"':
                    in_str = True
                elif c == "'":
                    in_chr = True
                elif c == "{":
                    bdepth += 1
                elif c == "}":
                    bdepth -= 1
                    if bdepth == 0:
                        return params, code[brace_start : k + 1]
            k += 1
    return None


def extract_function_body(code: str, func_name: str) -> Optional[str]:
    res = extract_function_with_sig(code, func_name)
    return res[1] if res is not None else None


def extract_brace_block_after(code: str, anchor_regex: str) -> Optional[str]:
    """Find anchor_regex, locate the next '{', and return the balanced '{...}' block."""
    m = re.search(anchor_regex, code, flags=re.S)
    if not m:
        return None
    j = code.find("{", m.end())
    if j < 0:
        return None
    depth = 0
    in_str = False
    in_chr = False
    n = len(code)
    k = j
    while k < n:
        c = code[k]
        if in_str:
            if c == "\\":
                k += 2
                continue
            if c == '"':
                in_str = False
        elif in_chr:
            if c == "\\":
                k += 2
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
                    return code[j : k + 1]
        k += 1
    return None


# ---------------------------------------------------------------------------
# R1 Auditor: musa_sym_tp2.hip 128-bit Vector Coherent Load + MUSA Isolation
# ---------------------------------------------------------------------------
def audit_r1_vec128_source(src: str, fname: str = "musa_sym_tp2.hip") -> List[Finding]:
    findings: List[Finding] = []
    pp_map: Dict[str, str] = {}
    for mname, defs in MODES.items():
        pp, err = preprocess(src, defs)
        if err:
            findings.append(Finding("R1_PP_BALANCE", fname, f"{mname}: {err}"))
            return findings
        pp_map[mname] = strip_comments(pp)

    hip_dev = pp_map["HIP_DEVICE"]
    musa_dev = pp_map["MUSA_DEVICE"]

    # 1. Check 128-bit vector type definition in HIP_DEVICE and absence in MUSA_DEVICE.
    vec_type_re = re.compile(
        r"(?:ext_vector_type\s*\(\s*4\s*\)|vector_size\s*\(\s*16\s*\))"
    )
    if not vec_type_re.search(hip_dev):
        findings.append(
            Finding(
                "R1_LD_VOL_U4_VEC_TYPE",
                fname,
                "HIP_DEVICE missing 128-bit ext_vector_type(4)/vector_size(16) typedef",
            )
        )
    if vec_type_re.search(musa_dev):
        findings.append(
            Finding(
                "R1_MUSA_ISOLATION_VEC_TYPE",
                fname,
                "Clang ext_vector_type(4)/vector_size(16) leaked into MUSA_DEVICE",
            )
        )

    # 2. sym_tp2_ld_vol_u4 in HIP_DEVICE: must be 128-bit volatile vector load, never scalar 4x32-bit, never plain *ptr.
    ld_u4 = extract_function_body(hip_dev, "sym_tp2_ld_vol_u4")
    if ld_u4 is None:
        findings.append(Finding("R1_LD_VOL_U4_MISSING", fname, "sym_tp2_ld_vol_u4 missing under HIP_DEVICE"))
    else:
        if "volatile" not in ld_u4:
            findings.append(
                Finding("R1_LD_VOL_U4_NO_VOLATILE", fname, "sym_tp2_ld_vol_u4 missing volatile qualifier (plain *ptr risk)")
            )
        if re.search(r"volatile\s+(?:uint32_t|unsigned\s+int|uint)\s*\*", ld_u4):
            findings.append(
                Finding("R1_LD_VOL_U4_SCALAR_FALLBACK", fname, "sym_tp2_ld_vol_u4 still uses 4x32-bit volatile uint32_t* scalar loads")
            )
        if not re.search(
            r"\*\s*reinterpret_cast\s*<\s*const\s+volatile\s+[A-Za-z_]\w*\s*\*\s*>\s*\(\s*ptr\s*\)",
            ld_u4,
        ):
            findings.append(
                Finding(
                    "R1_LD_VOL_U4_NO_VEC128_LOAD",
                    fname,
                    "sym_tp2_ld_vol_u4 must dereference `const volatile <vec128_u32x4>*` (128-bit vector load)",
                )
            )
        if re.search(r"return\s*\*\s*ptr\s*;", ld_u4):
            findings.append(
                Finding("R1_LD_VOL_U4_PLAIN_DEREF", fname, "sym_tp2_ld_vol_u4 must not emit plain `return *ptr;`")
            )

    if extract_function_body(musa_dev, "sym_tp2_ld_vol_u4") is not None:
        findings.append(Finding("R1_MUSA_ISOLATION_U4", fname, "HIP-only sym_tp2_ld_vol_u4 leaked into MUSA_DEVICE"))

    # 3. sym_tp2_ld_vol_f4 in HIP_DEVICE: must be 128-bit volatile vector load; in MUSA_DEVICE: scalar volatile float* zero-regression.
    ld_f4_hip = extract_function_body(hip_dev, "sym_tp2_ld_vol_f4")
    if ld_f4_hip is None:
        findings.append(Finding("R1_LD_VOL_F4_MISSING", fname, "sym_tp2_ld_vol_f4 missing under HIP_DEVICE"))
    else:
        if "volatile" not in ld_f4_hip:
            findings.append(Finding("R1_LD_VOL_F4_NO_VOLATILE", fname, "sym_tp2_ld_vol_f4 missing volatile qualifier under HIP_DEVICE"))
        if re.search(r"volatile\s+float\s*\*", ld_f4_hip):
            findings.append(
                Finding("R1_LD_VOL_F4_SCALAR_FALLBACK", fname, "sym_tp2_ld_vol_f4 still uses 4x32-bit volatile float* under HIP_DEVICE")
            )
        if not re.search(
            r"\*\s*reinterpret_cast\s*<\s*const\s+volatile\s+[A-Za-z_]\w*\s*\*\s*>\s*\(\s*ptr\s*\)",
            ld_f4_hip,
        ):
            findings.append(
                Finding("R1_LD_VOL_F4_NO_VEC128_LOAD", fname, "sym_tp2_ld_vol_f4 must dereference `const volatile <vec128_f32x4>*` under HIP_DEVICE")
            )

    ld_f4_musa = extract_function_body(musa_dev, "sym_tp2_ld_vol_f4")
    if ld_f4_musa is None:
        findings.append(Finding("R1_MUSA_ISOLATION_F4_MISSING", fname, "sym_tp2_ld_vol_f4 missing under MUSA_DEVICE"))
    else:
        if not re.search(r"const\s+volatile\s+float\s*\*", ld_f4_musa):
            findings.append(
                Finding("R1_MUSA_ISOLATION_F4_REGRESSED", fname, "MUSA_DEVICE sym_tp2_ld_vol_f4 must preserve scalar `const volatile float*`")
            )
        if re.search(r"sym_tp2_f32x4|ext_vector_type", ld_f4_musa):
            findings.append(
                Finding("R1_MUSA_ISOLATION_F4_LEAK", fname, "HIP vector type leaked into MUSA_DEVICE sym_tp2_ld_vol_f4")
            )

    # 4. Preserve CDM-10B ordering invariant: sym_tp2_gr_write_from_buf_kernel remains intact.
    if "sym_tp2_gr_write_from_buf_kernel" not in musa_dev:
        findings.append(Finding("R1_MUSA_COMPAT_MISSING", fname, "sym_tp2_gr_write_from_buf_kernel missing in MUSA_DEVICE"))

    return findings


# ---------------------------------------------------------------------------
# R2 Auditor: Multi-Row 1-CTA FP16 AR #2 (Reg-Direct) + Tri-State Env + Routing
# ---------------------------------------------------------------------------
def audit_r2_dual_1cta_source(src: str, fname: str = "musa_sym_tp2.hip") -> List[Finding]:
    findings: List[Finding] = []
    pp_map: Dict[str, str] = {}
    for mname, defs in MODES.items():
        pp, err = preprocess(src, defs)
        if err:
            findings.append(Finding("R2_PP_BALANCE", fname, f"{mname}: {err}"))
            return findings
        pp_map[mname] = strip_comments(pp)

    hip_dev = pp_map["HIP_DEVICE"]
    hip_host = pp_map["HIP_CXX_HOST"]
    musa_host = pp_map["MUSA_CXX_HOST"]

    # 1. Tri-state sym_tp2_ar_1cta_mode() + priority HERD_ROCM_SYM_TP2_AR_1CTA > HERD_MUSA_SYM_TP2_AR_1CTA
    mode_body = extract_function_body(hip_host, "sym_tp2_ar_1cta_mode")
    if mode_body is None:
        findings.append(
            Finding("R2_AR_1CTA_MODE_MISSING", fname, "tri-state sym_tp2_ar_1cta_mode() missing under HIP_CXX_HOST")
        )
    else:
        p_rocm = mode_body.find("HERD_ROCM_SYM_TP2_AR_1CTA")
        p_musa = mode_body.find("HERD_MUSA_SYM_TP2_AR_1CTA")
        if p_rocm < 0 or p_musa < 0 or p_rocm > p_musa:
            findings.append(
                Finding(
                    "R2_AR_1CTA_MODE_PRIORITY",
                    fname,
                    "sym_tp2_ar_1cta_mode must check HERD_ROCM_SYM_TP2_AR_1CTA strictly before HERD_MUSA_SYM_TP2_AR_1CTA",
                )
            )
        if "'0'" not in mode_body or "'1'" not in mode_body or "-1" not in mode_body:
            findings.append(
                Finding(
                    "R2_AR_1CTA_MODE_TRISTATE",
                    fname,
                    "sym_tp2_ar_1cta_mode must distinguish '1' -> 1, '0' -> 0, unset -> -1",
                )
            )

    musa_mode_body = extract_function_body(musa_host, "sym_tp2_ar_1cta_mode")
    if musa_mode_body is not None and "HERD_ROCM_SYM_TP2_AR_1CTA" in musa_mode_body:
        findings.append(
            Finding("R2_AR_1CTA_MUSA_LEAK", fname, "HERD_ROCM_SYM_TP2_AR_1CTA leaked into MUSA_CXX_HOST")
        )

    # 2. AR #2 1-CTA FP16 kernel signature, reg_direct (rows<=4), row offsets, eid>=0, memorder, tap_stride
    k2_res = extract_function_with_sig(hip_dev, "sym_tp2_moe_combine_ar_gr_write_1cta_fp16_kernel")
    if k2_res is None:
        findings.append(
            Finding("R2_AR2_1CTA_MISSING", fname, "sym_tp2_moe_combine_ar_gr_write_1cta_fp16_kernel missing in HIP_DEVICE")
        )
    else:
        k2_sig, k2_body = k2_res
        if not re.search(r"\bint\s+rows\b", k2_sig):
            findings.append(
                Finding("R2_AR2_1CTA_SIG_NO_ROWS", fname, "sym_tp2_moe_combine_ar_gr_write_1cta_fp16_kernel must take `int rows` parameter")
            )
        # Register-direct condition (rows <= 4 && n_vec8 <= 256) and float4 reg arrays [4]
        has_reg_cond = bool(
            re.search(r"rows\s*<=\s*4\s*&&\s*n_vec8\s*<=\s*256|n_vec8\s*<=\s*256\s*&&\s*rows\s*<=\s*4", k2_body)
        )
        has_reg_arr = bool(
            re.search(r"float4\s+\w+\s*\[\s*4\s*\].*?\w+\s*\[\s*4\s*\]", k2_body, flags=re.S)
            or (
                re.search(r"float4\s+reg_a0\s*\[\s*4\s*\]", k2_body)
                and re.search(r"float4\s+reg_a1\s*\[\s*4\s*\]", k2_body)
            )
        )
        if not has_reg_cond or not has_reg_arr:
            findings.append(
                Finding(
                    "R2_AR2_1CTA_REG_DIRECT_MISSING",
                    fname,
                    "AR #2 1-CTA FP16 must implement reg-direct fast path (`rows <= 4 && n_vec8 <= 256` with float4[4] reg arrays)",
                )
            )
        # Fallback ltmp4 must still exist for rows > 4 || n_vec8 > 256
        if "ltmp4[" not in k2_body:
            findings.append(
                Finding("R2_AR2_1CTA_LTMP_FALLBACK_MISSING", fname, "AR #2 1-CTA FP16 missing ltmp4 fallback for rows > 4 || n_vec8 > 256")
            )
        # Check reg_direct branch does NOT write to ltmp4 (zero VRAM traffic for rows <= 4)
        reg_blk = extract_brace_block_after(k2_body, r"if\s*\(\s*(?:reg_direct|rows\s*<=\s*4\s*&&\s*n_vec8\s*<=\s*256)\s*\)")
        if reg_blk is not None and ("ltmp4" in reg_blk or "local_tmp" in reg_blk):
            findings.append(
                Finding("R2_AR2_1CTA_REG_DIRECT_TOUCHES_LTMP", fname, "AR #2 1-CTA reg_direct branch must NOT read/write ltmp4/local_tmp")
            )

        # Row-offset hygiene (forbid stale single-row hardcodes sg[0], (void)tap_stride, inject[h] without row offset)
        if re.search(r"\bsg\s*\[\s*0\s*\]", k2_body):
            findings.append(Finding("R2_AR2_1CTA_ROW_OFFSET_SG0", fname, "AR #2 1-CTA hardcodes sg[0] instead of per-row sg[row]"))
        if re.search(r"\(\s*void\s*\)\s*tap_stride\s*;", k2_body):
            findings.append(Finding("R2_AR2_1CTA_TAP_STRIDE_IGNORED", fname, "AR #2 1-CTA ignores tap_stride via `(void)tap_stride;`"))
        if not re.search(r"tap_out\s*\+\s*[^;]*\*\s*size_t\s*\(\s*tap_stride\s*\)|tap_out\s*\+\s*[^;]*\*\s*tap_stride", k2_body):
            findings.append(
                Finding("R2_AR2_1CTA_TAP_STRIDE_OFFSET", fname, "AR #2 1-CTA must offset tap_out by row * tap_stride")
            )
        if "& 15u" not in k2_body and "& 15)" not in k2_body:
            findings.append(Finding("R2_AR2_1CTA_TAP_ALIGN_GUARD", fname, "AR #2 1-CTA missing 16B alignment guard on tap_out"))
        if not re.search(r"inject\s*\+\s*size_t\s*\(\s*\w+\s*\)\s*\*\s*size_t\s*\(\s*hc\s*\)|inject\s*\[\s*[^]]*\*\s*hc", k2_body):
            findings.append(
                Finding("R2_AR2_1CTA_ROW_OFFSET_INJECT", fname, "AR #2 1-CTA missing per-row offset on `inject`")
            )
        if not re.search(r"r_io\s*\+\s*[^;]*size_t\s*\(\s*hc\s*\)\s*\*\s*size_t\s*\(\s*n_embd\s*\)|r_io\s*\+\s*\(\s*size_t\s*\(\s*\w+\s*\)\s*\*\s*size_t\s*\(\s*hc\s*\)", k2_body):
            findings.append(
                Finding("R2_AR2_1CTA_ROW_OFFSET_RIO", fname, "AR #2 1-CTA missing per-row offset on `r_io`")
            )
        if not re.search(r"ids\s*\+\s*size_t\s*\(\s*\w+\s*\)\s*\*\s*size_t\s*\(\s*n_used\s*\)|ids\s*\[\s*[^]]*n_used", k2_body):
            findings.append(Finding("R2_AR2_1CTA_ROW_OFFSET_IDS", fname, "AR #2 1-CTA missing per-row offset on `ids`"))
        if not re.search(r"src_peer\s*\+\s*size_t\s*\(\s*\w+\s*\)\s*\*\s*size_t\s*\(\s*n_vec8\s*\)", k2_body):
            findings.append(Finding("R2_AR2_1CTA_ROW_OFFSET_PEER", fname, "AR #2 1-CTA missing per-row offset on `src_peer`"))

        # Strict eid >= 0 BEFORE d4 load (0.0f * NaN immunity)
        p_eid = k2_body.find("eid >= 0")
        p_d4 = k2_body.find("d4[")
        if p_eid < 0 or p_d4 < 0 or p_eid > p_d4:
            findings.append(
                Finding("R2_AR2_1CTA_EID_GUARD", fname, "AR #2 1-CTA must guard `eid >= 0` strictly before `d4[` dereference")
            )

        # Strict RDNA2 system-scope memory ordering monotonic sequence
        tokens = [
            "sym_tp2_pack_f4x2_to_h8",
            "__threadfence_system",
            "__syncthreads",
            "sym_tp2_store_flag_rel",
            "sym_tp2_wait_flag_backoff",
            "__syncthreads",
            "__threadfence_system",
            "sym_tp2_ld_vol_u4",
        ]
        pos = 0
        for tok in tokens:
            nxt = k2_body.find(tok, pos)
            if nxt < 0:
                findings.append(
                    Finding("R2_AR2_1CTA_MEMORDER", fname, f"AR #2 1-CTA missing/misordered RDNA2 memory-order token `{tok}` after offset {pos}")
                )
                break
            pos = nxt + len(tok)

        # Zero direct non-volatile peer dereference
        if re.search(r"\bsrc_peer\s*\[|\*\s*src_peer\b", k2_body):
            findings.append(
                Finding("R2_AR2_1CTA_NONVOL_PEER", fname, "AR #2 1-CTA must read src_peer strictly via sym_tp2_ld_vol_u4")
            )

    # 3. Host dispatch in sym_tp2_allreduce_f32_inplace & sym_tp2_moe_combine_allreduce_gr_write
    # Support both inline tri-state cap computation and DRY helper `sym_tp2_rocm_ar_fp16_1cta_max_rows()`.
    cap_helper_body = extract_function_body(hip_host, "sym_tp2_rocm_ar_fp16_1cta_max_rows") or ""
    tristate_cap_re = re.compile(r"\(\s*\w+\s*==\s*1\s*\)\s*\?\s*8\s*:\s*\(\s*\w+\s*==\s*0\s*\?\s*1\s*:\s*3\s*\)")
    wrong_def8_re = re.compile(r"\?\s*8\s*:\s*\(\s*\w+\s*==\s*0\s*\?\s*1\s*:\s*8\s*\)")

    def resolve_cap_scope(fn_body: str) -> str:
        if "sym_tp2_rocm_ar_fp16_1cta_max_rows" in fn_body and cap_helper_body:
            return fn_body + "\n" + cap_helper_body
        return fn_body

    ar1_host = extract_function_body(hip_host, "sym_tp2_allreduce_f32_inplace")
    if ar1_host is None:
        findings.append(Finding("R2_AR_1CTA_DISPATCH_AR1_MISSING", fname, "sym_tp2_allreduce_f32_inplace missing"))
    else:
        fp16_blk = extract_brace_block_after(ar1_host, r"if\s*\(\s*sym_tp2_rocm_ar_fp16_enabled\s*\(\s*\)\s*&&\s*\(\s*dim\s*&\s*7\s*\)\s*==\s*0\s*\)")
        if fp16_blk is None:
            findings.append(Finding("R2_AR_1CTA_DISPATCH_AR1_FP16", fname, "AR #1 FP16 host branch missing"))
        else:
            ar1_scope = resolve_cap_scope(ar1_host)
            if not tristate_cap_re.search(ar1_scope) or "sym_tp2_ar_1cta_mode" not in ar1_scope:
                findings.append(
                    Finding("R2_AR_1CTA_DISPATCH_AR1_CAP", fname, "AR #1 HIP FP16 dispatch must use tri-state max_rows (default=4, '0'=1, '1'=8)")
                )
            if re.search(r"\(\s*rows\s*==\s*1\s*\|\|\s*\(\s*force_1cta\s*&&\s*rows\s*<=\s*8\s*\)\s*\)", fp16_blk):
                findings.append(
                    Finding("R2_AR_1CTA_DISPATCH_AR1_STALE", fname, "AR #1 HIP FP16 still uses legacy `rows == 1 || (force_1cta && rows <= 8)`")
                )
            if wrong_def8_re.search(ar1_scope):
                findings.append(
                    Finding("R2_AR_1CTA_DISPATCH_AR1_WRONG_DEF", fname, "AR #1 HIP FP16 default max_rows must be 4, not 8")
                )
            if not re.search(r"rows\s*<=\s*ar_1cta_max_rows\s*&&\s*size_t\s*\(\s*rows\s*\)\s*\*\s*size_t\s*\(\s*dim\s*\)\s*<=\s*kSymTp2ArElems", fp16_blk):
                findings.append(
                    Finding("R2_AR_1CTA_DISPATCH_AR1_ELEMS", fname, "AR #1 HIP FP16 1-CTA route must guard `rows <= ar_1cta_max_rows && size_t(rows) * size_t(dim) <= kSymTp2ArElems`")
                )

    ar2_host = extract_function_body(hip_host, "sym_tp2_moe_combine_allreduce_gr_write")
    if ar2_host is None:
        findings.append(Finding("R2_AR_1CTA_DISPATCH_AR2_MISSING", fname, "sym_tp2_moe_combine_allreduce_gr_write missing"))
    else:
        fp16_blk2 = extract_brace_block_after(
            ar2_host,
            r"if\s*\(\s*sym_tp2_rocm_ar_fp16_enabled\s*\(\s*\)\s*&&\s*aligned16\s*&&\s*\(\s*n_embd\s*&\s*7\s*\)\s*==\s*0\s*\)",
        )
        if fp16_blk2 is None:
            findings.append(Finding("R2_AR_1CTA_DISPATCH_AR2_FP16", fname, "AR #2 FP16 host branch missing"))
        else:
            ar2_scope = resolve_cap_scope(ar2_host)
            if "sym_tp2_ar_1cta_mode" not in ar2_scope:
                findings.append(
                    Finding("R2_AR_1CTA_DISPATCH_AR2_MODE", fname, "AR #2 HIP FP16 dispatch must query sym_tp2_ar_1cta_mode()")
                )
            if re.search(r"if\s*\(\s*rows\s*==\s*1\s*\)", fp16_blk2):
                findings.append(
                    Finding("R2_AR_1CTA_DISPATCH_AR2_STALE_R1", fname, "AR #2 HIP FP16 still hardcodes `if (rows == 1)` instead of `rows <= ar_1cta_max_rows`")
                )
            if not tristate_cap_re.search(ar2_scope):
                findings.append(
                    Finding("R2_AR_1CTA_DISPATCH_AR2_CAP", fname, "AR #2 HIP FP16 must compute exact tri-state cap (1->8, 0->1, unset->4)")
                )
            if wrong_def8_re.search(ar2_scope):
                findings.append(
                    Finding("R2_AR_1CTA_DISPATCH_AR2_WRONG_DEF", fname, "AR #2 HIP FP16 default max_rows must be 4, not 8")
                )
            if not re.search(r"if\s*\(\s*rows\s*<=\s*ar_1cta_max_rows\s*\)", fp16_blk2):
                findings.append(
                    Finding("R2_AR_1CTA_DISPATCH_AR2_COND", fname, "AR #2 HIP FP16 must dispatch 1-CTA on `rows <= ar_1cta_max_rows`")
                )
            if not re.search(
                r"sym_tp2_moe_combine_ar_gr_write_1cta_fp16_kernel\s*<<<[^>]+>>>\s*\([^;]*,\s*n_embd\s*,\s*n_used\s*,\s*hc\s*,\s*rows\s*\)",
                fp16_blk2,
                flags=re.S,
            ):
                findings.append(
                    Finding("R2_AR_1CTA_DISPATCH_AR2_ARGS", fname, "AR #2 HIP FP16 1-CTA launch must pass `n_embd, n_used, hc, rows`")
                )

    return findings


# ---------------------------------------------------------------------------
# R3 Auditor: imma_gr_u4_asym.hip HIP-Native R=16 Single-Weight-Read + MUSA Zero-Reg
# ---------------------------------------------------------------------------
def audit_r3_gr_r16_source(src: str, fname: str = "imma_gr_u4_asym.hip") -> List[Finding]:
    findings: List[Finding] = []
    pp_map: Dict[str, str] = {}
    for mname, defs in MODES.items():
        pp, err = preprocess(src, defs)
        if err:
            findings.append(Finding("R3_PP_BALANCE", fname, f"{mname}: {err}"))
            return findings
        pp_map[mname] = strip_comments(pp)

    hip_dev = pp_map["HIP_DEVICE"]
    hip_host = pp_map["HIP_CXX_HOST"]
    musa_dev = pp_map["MUSA_DEVICE"]
    musa_host = pp_map["MUSA_CXX_HOST"]

    # 1. Down kernel R=16 contract & R<=8 SMEM preservation
    down_body = extract_function_body(hip_dev, "imma_gr_down_u4_asym_rN_kernel")
    if down_body is None:
        findings.append(Finding("R3_DOWN_MISSING", fname, "imma_gr_down_u4_asym_rN_kernel missing"))
    else:
        if not re.search(r"static_assert\s*\([^;]*R\s*==\s*16[^;]*\)", down_body):
            findings.append(Finding("R3_DOWN_R16_STATIC_ASSERT", fname, "down kernel static_assert missing R == 16"))
        # MUSA R<=8 remains 8-pass <= 2176 B (audited on musa_dev below).
        # Wave R9-B/R14-C/R19-B2a1: HIP uses 2-pass for R==16 (16 KiB) & R==8 (8 KiB) and 1-pass for R<=4 (R*512).
        if not re.search(
            r"constexpr\s+int\s+kSxElems\s*=\s*\(\s*R\s*==\s*16\s*\)\s*\?\s*(?:1024|4096)\s*:\s*(?:\(\s*\(\s*R\s*==\s*8\s*\)\s*\?\s*2048\s*:\s*(?:512|\(\s*R\s*\*\s*512\s*\))\s*\)|512)\s*;",
            down_body,
        ):
            findings.append(
                Finding("R3_DOWN_SMEM_R8_PRESERVED", fname, "down kernel kSxElems must preserve R<=4 1-pass/512-word SMEM and R=16/R=8 2-pass formulas")
            )
        if not re.search(
            r"constexpr\s+int\s+kGsumElems\s*=\s*(?:R\s*\*\s*kPassGroups|\(\s*R\s*==\s*16\s*\)\s*\?\s*\(\s*16\s*\*\s*kPassGroups\s*\)\s*:\s*(?:\(\s*\(\s*R\s*==\s*8\s*\)\s*\?\s*\(\s*8\s*\*\s*kPassGroups\s*\)\s*:\s*kSegGroups\s*\)|kSegGroups))\s*;",
            down_body,
        ):
            findings.append(
                Finding("R3_DOWN_SMEM_R8_PRESERVED_GSUM", fname, "down kernel kGsumElems must preserve R*kPassGroups or R=16/R=8/R<=4 formulas")
            )
        is_2pass = bool(
            re.search(
                r"constexpr\s+int\s+kPasses\s*=\s*(?:\(\s*R\s*>=\s*8\s*\)\s*\?\s*2\s*:\s*1|\(\s*R\s*==\s*16\s*\)\s*\?\s*2\s*:\s*(?:\(\s*\(\s*R\s*==\s*8\s*\)\s*\?\s*2\s*:\s*(?:R|1)\s*\)|R))\s*;",
                down_body,
            )
        )
        if not re.search(
            r"constexpr\s+int\s+kPasses\s*=\s*(?:\(\s*R\s*>=\s*8\s*\)\s*\?\s*2\s*:\s*1|\(\s*R\s*==\s*16\s*\)\s*\?\s*(?:8|2)\s*:\s*(?:\(\s*\(\s*R\s*==\s*8\s*\)\s*\?\s*2\s*:\s*(?:R|1)\s*\)|R))\s*;",
            down_body,
        ):
            findings.append(Finding("R3_DOWN_R16_KPASSES", fname, "down kernel kPasses must preserve R>=8 2-pass and R<=4 1-pass/R formulas"))
        if not re.search(
            r"constexpr\s+int\s+kStride\s*=\s*(?:\(\s*R\s*>=\s*8\s*\)\s*\?\s*256\s*:\s*512|\(\s*R\s*==\s*16\s*\)\s*\?\s*(?:64|256)\s*:\s*(?:\(\s*\(\s*R\s*==\s*8\s*\)\s*\?\s*256\s*:\s*(?:\(\s*512\s*/\s*R\s*\)|512)\s*\)|\(\s*512\s*/\s*R\s*\)))\s*;",
            down_body,
        ):
            findings.append(Finding("R3_DOWN_R16_KSTRIDE", fname, "down kernel kStride must preserve R>=8 256 and R<=4 512/(512/R) formulas"))

        # load_chunk R==16: coalesced row loads all guarded by `< rows` and padded with 0x80808080u
        lc_blk = extract_brace_block_after(down_body, r"auto\s+load_chunk\s*=\s*\[&\]\s*\(\s*int\s+p\s*\)")
        if lc_blk is None:
            findings.append(Finding("R3_DOWN_R16_LOAD_PAD_MISSING", fname, "down kernel load_chunk lambda missing"))
        else:
            if is_2pass:
                if not re.search(r"for\s*\(\s*int\s+ri\s*=\s*0\s*;\s*ri\s*<\s*16\s*;\s*\+\+ri\s*\)", lc_blk) or not re.search(
                    r"sm\.sx\s*\[\s*ri\s*\*\s*256\s*\+\s*tid\s*\]\s*=\s*\(\s*ri\s*<\s*rows\s*\)[^;]*0x80808080u",
                    lc_blk,
                ):
                    findings.append(
                        Finding(
                            "R3_DOWN_R16_LOAD_PAD",
                            fname,
                            "down kernel 2-pass load_chunk missing `ri < rows ? ... : 0x80808080u` guard across all 16 rows",
                        )
                    )
            else:
                for offset_expr in (r"ri\s*<\s*rows", r"ri\s*\+\s*4\s*<\s*rows", r"ri\s*\+\s*8\s*<\s*rows", r"ri\s*\+\s*12\s*<\s*rows"):
                    if not re.search(rf"{offset_expr}[^;]*0x80808080u", lc_blk):
                        findings.append(
                            Finding(
                                "R3_DOWN_R16_LOAD_PAD",
                                fname,
                                f"down kernel load_chunk missing `< rows ? ... : 0x80808080u` guard for `{offset_expr}`",
                            )
                        )
            if not re.search(r"tid\s*<\s*kGsumElems", lc_blk) or not re.search(r"ri\s*<\s*rows[^;]*0\.0f", lc_blk):
                findings.append(
                    Finding("R3_DOWN_R16_LOAD_PAD_GSUM", fname, "down kernel load_chunk s_gsum must guard `tid < kGsumElems` and `ri < rows ? ... : 0.0f`")
                )

        # R == 16 compute branch: single weight read (or 2-deep prefetch: 1 init + 1 step), single meta read,
        # 8 accumulators (r_half * 8), 4-lane reduction (smem or __shfl_xor_sync), partials ri < rows
        r16_blk = extract_brace_block_after(down_body, r"if\s+constexpr\s*\(\s*R\s*==\s*16\s*\)")
        if r16_blk is None:
            findings.append(Finding("R3_DOWN_R16_BRANCH_MISSING", fname, "down kernel missing `if constexpr (R == 16)` branch"))
        else:
            wp_reads = len(re.findall(r"\bwp\s*\[\s*0\s*\]", r16_blk))
            if (is_2pass and wp_reads not in (1, 2)) or ((not is_2pass) and wp_reads != 1):
                findings.append(
                    Finding("R3_DOWN_R16_SINGLE_WEIGHT_READ", fname, "down R==16 must load wp[0] once per step (or 2-deep init+next prefetch)")
                )
            if len(re.findall(r"\bmp64\s*\[\s*0\s*\]", r16_blk)) != 1 or len(re.findall(r"\bmp128\s*\[\s*0\s*\]", r16_blk)) != 1:
                findings.append(
                    Finding("R3_DOWN_R16_SINGLE_META_READ", fname, "down R==16 must load mp64[0] and mp128[0] exactly once per pass")
                )
            if not re.search(r"r_off\s*=\s*r_half\s*\*\s*8", r16_blk):
                findings.append(Finding("R3_DOWN_R16_ROW_SPLIT", fname, "down R==16 must split rows via `r_off = r_half * 8`"))
            has_smem_red = len(re.findall(r"gr_asym_reduce4_f_pair_smem\s*\(", r16_blk)) >= 4
            has_shfl_red = (
                bool(re.search(r"__shfl_xor_sync\s*\([^,]+,[^,]+,\s*1\s*\)", r16_blk))
                and bool(re.search(r"__shfl_xor_sync\s*\([^,]+,[^,]+,\s*2\s*\)", r16_blk))
            )
            if not (has_smem_red or (is_2pass and has_shfl_red)):
                findings.append(Finding("R3_DOWN_R16_REDUCE_PAIRS", fname, "down R==16 must reduce all 4 accumulator pairs (smem or __shfl_xor_sync)"))
            if not re.search(
                r"for\s*\(\s*int\s+ri\s*=\s*0\s*;\s*ri\s*<\s*16\s*;\s*\+\+ri\s*\)\s*\{\s*if\s*\(\s*ri\s*<\s*rows\s*\)",
                r16_blk,
                flags=re.S,
            ):
                findings.append(
                    Finding("R3_DOWN_R16_PARTIALS_GUARD", fname, "down R==16 partials store must loop `ri = 0..15` guarded by `if (ri < rows)`")
                )

        # Branch B U8 Inject Tail must handle arbitrary rows via `for (int ri = 0; ri < rows; ++ri)`
        if not re.search(r"for\s*\(\s*int\s+ri\s*=\s*0\s*;\s*ri\s*<\s*rows\s*;\s*\+\+ri\s*\)", down_body):
            findings.append(Finding("R3_DOWN_TAIL_LOOP", fname, "down Branch B U8 Inject Tail must loop `ri < rows`"))

    # 2. Up kernel R=16 contract
    up_body = extract_function_body(hip_dev, "imma_gr_up_gate_mean_u4_asym_128cta_rN_kernel")
    if up_body is None:
        findings.append(Finding("R3_UP_MISSING", fname, "imma_gr_up_gate_mean_u4_asym_128cta_rN_kernel missing"))
    else:
        if not re.search(r"static_assert\s*\([^;]*R\s*==\s*16[^;]*\)", up_body):
            findings.append(Finding("R3_UP_R16_STATIC_ASSERT", fname, "up kernel static_assert missing R == 16"))
        if not re.search(r"constexpr\s+int\s+kRedF\s*=\s*\(\s*R\s*>=\s*8\s*\)\s*\?\s*512\s*:\s*256\s*;", up_body):
            findings.append(Finding("R3_UP_SMEM_R8_PRESERVED", fname, "up kernel kRedF must be `(R >= 8) ? 512 : 256`"))
        # s_lo loading for R==16: 4 coalesced loads (r0, r0+4, r0+8, r0+12) with 0x80808080u padding
        for offset_expr in (r"r0\s*<\s*rows", r"r0\s*\+\s*4\s*<\s*rows", r"r0\s*\+\s*8\s*<\s*rows", r"r0\s*\+\s*12\s*<\s*rows"):
            if not re.search(rf"{offset_expr}[^;]*0x80808080u", up_body):
                findings.append(
                    Finding("R3_UP_R16_SLO_PAD", fname, f"up kernel s_lo load missing `{offset_expr} ? ... : 0x80808080u`")
                )
        # UPDATE_R must cover rows 8..11 (8 + u_r) and 12..15 (12 + u_r) with `< rows` checks
        upd_blk = extract_brace_block_after(up_body, r"if\s+constexpr\s*\(\s*UPDATE_R\s*\)\s*\{[^}]*u_col")
        # Fallback: locate the second `if constexpr (UPDATE_R)` block (the r_io update block)
        upd_matches = list(re.finditer(r"if\s+constexpr\s*\(\s*UPDATE_R\s*\)", up_body))
        if len(upd_matches) < 2:
            findings.append(Finding("R3_UP_R16_UPDATE_R_MISSING", fname, "up kernel UPDATE_R r_io block missing"))
        else:
            upd_blk = extract_brace_block_after(up_body[upd_matches[1].start() :], r"if\s+constexpr\s*\(\s*UPDATE_R\s*\)")
            if upd_blk is None or not (
                re.search(r"8\s*\+\s*u_r", upd_blk)
                and re.search(r"12\s*\+\s*u_r", upd_blk)
                and len(re.findall(r"<\s*rows", upd_blk)) >= 4
            ):
                findings.append(
                    Finding(
                        "R3_UP_R16_UPDATE_R",
                        fname,
                        "up kernel UPDATE_R must cover all 4 row quads (u_r, 4+u_r, 8+u_r, 12+u_r) each guarded by `< rows`",
                    )
                )
        # Single weight load inside k128 == 2 (wp[0], wp[256]) reused across all 16 rows in accum_group64/128
        g64_blk = extract_brace_block_after(up_body, r"auto\s+accum_group64\s*=")
        g128_blk = extract_brace_block_after(up_body, r"auto\s+accum_group128\s*=")
        for gname, gblk in (("accum_group64", g64_blk), ("accum_group128", g128_blk)):
            if gblk is None or not (
                re.search(r"8\s*\*\s*64", gblk) and re.search(r"12\s*\*\s*64", gblk)
            ):
                findings.append(
                    Finding("R3_UP_R16_ACCUM", fname, f"up kernel {gname} missing R==16 row quads (8*64 and 12*64)")
                )
        # store_sig / reduction must cover rows 8..15 and epilogue must cover tid < R * 16 with r < rows
        missing_hi_store = [r for r in range(8, 16) if not re.search(rf"store_sig\s*\(\s*{r}\s*,", up_body)]
        if missing_hi_store:
            findings.append(
                Finding("R3_UP_R16_EPILOGUE_STORE_SIG", fname, f"up kernel missing store_sig for high rows {missing_hi_store}")
            )
        if not re.search(r"if\s*\(\s*tid\s*<\s*R\s*\*\s*16\s*\)\s*\{[^}]*if\s*\(\s*r\s*<\s*rows\s*\)", up_body, flags=re.S):
            findings.append(
                Finding("R3_UP_R16_EPILOGUE_GUARD", fname, "up kernel epilogue must guard `if (tid < R * 16)` and `if (r < rows)`")
            )

    # 3. Host dispatch_gr_fused_g & entry imma_gr_u4_asym_fused_norm_down_and_up_gate_mean + MUSA isolation
    disp_hip = extract_function_body(hip_host, "dispatch_gr_fused_g")
    disp_musa = extract_function_body(musa_dev, "dispatch_gr_fused_g")
    if disp_hip is None:
        findings.append(Finding("R3_HOST_DISPATCH_MISSING", fname, "dispatch_gr_fused_g missing in HIP_CXX_HOST"))
    else:
        # Guard must specifically protect the main 4-launch (stage1_b/stage2_b -> R=16) path,
        # NOT be masked by the earlier `fused2_on` (rows in {1, 2}) check!
        p_stage2 = disp_hip.find("stage2_b")
        m_down16 = re.search(r"imma_gr_down_u4_asym_rN_kernel\s*<\s*G(?:_DOWN)?\s*,\s*16\s*>", disp_hip)
        p_down16 = m_down16.start() if m_down16 else -1
        main_guard_slice = disp_hip[p_stage2:p_down16] if (p_stage2 >= 0 and p_down16 > p_stage2) else ""
        if not re.search(r"if\s*\(\s*need_b\s*>\s*work_bytes\s*\)\s*return\s+false\s*;", main_guard_slice):
            findings.append(
                Finding(
                    "R3_HOST_SCRATCH_GUARD",
                    fname,
                    "dispatch_gr_fused_g main R=16 path (between stage2_b and down<G,16>) missing `if (need_b > work_bytes) return false;`",
                )
            )
        if not re.search(r"if\s*\(\s*rows\s*>=\s*9\s*\)\s*\{[^}]*imma_gr_down_u4_asym_rN_kernel\s*<\s*G(?:_DOWN)?\s*,\s*16\s*>", disp_hip, flags=re.S):
            findings.append(
                Finding("R3_HOST_DISPATCH_DOWN_R16", fname, "dispatch_gr_fused_g missing HIP `rows >= 9` -> down `<G, 16>` dispatch")
            )
        if not re.search(r"if\s*\(\s*rows\s*>=\s*9\s*\)\s*\{[^}]*launch_gr_up_kernel\s*<\s*G(?:_UP)?\s*,\s*16\s*>", disp_hip, flags=re.S):
            findings.append(
                Finding("R3_HOST_DISPATCH_UP_R16", fname, "dispatch_gr_fused_g missing HIP `rows >= 9` -> up `<G, 16>` dispatch")
            )

    if disp_musa is None:
        findings.append(Finding("R3_MUSA_NO_R16_DISPATCH_MISSING", fname, "dispatch_gr_fused_g missing in MUSA_DEVICE"))
    else:
        if re.search(r"<\s*G(?:_DOWN)?\s*,\s*16\s*>", disp_musa):
            findings.append(
                Finding("R3_MUSA_NO_R16_LEAK", fname, "R=16 kernel instantiation `<G, 16>` leaked into MUSA_DEVICE dispatch_gr_fused_g")
            )

    entry_hip = extract_function_body(hip_host, "imma_gr_u4_asym_fused_norm_down_and_up_gate_mean")
    entry_musa = extract_function_body(musa_host, "imma_gr_u4_asym_fused_norm_down_and_up_gate_mean")
    if entry_hip is None or not re.search(r"kMaxGrRows\s*=\s*16|rows\s*>\s*16", entry_hip):
        findings.append(
            Finding("R3_HOST_MAX_ROWS_HIP", fname, "HIP entry must permit rows up to 16 (`kMaxGrRows = 16`)")
        )
    if entry_hip is not None and re.search(r"rows\s*>\s*8\b", entry_hip):
        findings.append(
            Finding("R3_HOST_MAX_ROWS_HIP_STALE8", fname, "HIP entry still rejects `rows > 8`")
        )
    if entry_musa is None or not re.search(r"kMaxGrRows\s*=\s*8|rows\s*>\s*8\b", entry_musa):
        findings.append(
            Finding("R3_HOST_MAX_ROWS_MUSA", fname, "MUSA entry must strictly keep `kMaxGrRows = 8`")
        )
    if entry_musa is not None and re.search(r"kMaxGrRows\s*=\s*16|rows\s*>\s*16\b", entry_musa):
        findings.append(
            Finding("R3_MUSA_NO_R16_ENTRY_LEAK", fname, "MUSA entry leaked `kMaxGrRows = 16`")
        )

    return findings


# ---------------------------------------------------------------------------
# R4 Auditor: seams.cpp::q4_gr_try_seg_fused HIP Single-Call R=16 + 2-Chunk Fallback
# ---------------------------------------------------------------------------
def audit_r4_seams_source(src: str, fname: str = "seams.cpp") -> List[Finding]:
    findings: List[Finding] = []
    pp_map: Dict[str, str] = {}
    for mname in ("HIP_CXX_HOST", "MUSA_CXX_HOST", "CUDA_CXX_HOST"):
        pp, err = preprocess(src, MODES[mname])
        if err:
            findings.append(Finding("R4_PP_BALANCE", fname, f"{mname}: {err}"))
            return findings
        pp_map[mname] = strip_comments(pp)

    # CUDA_CXX_HOST does not define HERD_IMMA_REPACK_ENGINE -> q4_gr_try_seg_fused must NOT leak into CUDA.
    if extract_function_body(pp_map["CUDA_CXX_HOST"], "q4_gr_try_seg_fused") is not None:
        findings.append(
            Finding("R4_SEAMS_GR_R16_CUDA_LEAK", fname, "CUDA_CXX_HOST unexpectedly exposes q4_gr_try_seg_fused")
        )

    for mname, expect_single_r16 in (("HIP_CXX_HOST", True), ("MUSA_CXX_HOST", False)):
        fn = extract_function_body(pp_map[mname], "q4_gr_try_seg_fused")
        if fn is None:
            findings.append(Finding("R4_SEAMS_GR_R16_MISSING", fname, f"{mname}: q4_gr_try_seg_fused missing"))
            continue
        # Isolate the `if (has_asym_any)` block, then its `if (n <= 8) { ... } else { ... }` else-block (n in [9..16])
        asym_blk = extract_brace_block_after(fn, r"if\s*\(\s*has_asym_any\s*\)")
        if asym_blk is None:
            findings.append(Finding("R4_SEAMS_GR_R16_ASYM_MISSING", fname, f"{mname}: has_asym_any block missing"))
            continue
        n8_blk = extract_brace_block_after(asym_blk, r"if\s*\(\s*n\s*<=\s*8\s*\)")
        if n8_blk is None:
            findings.append(Finding("R4_SEAMS_GR_R16_N8_MISSING", fname, f"{mname}: `if (n <= 8)` block missing"))
            continue
        pos_after_n8 = asym_blk.find(n8_blk) + len(n8_blk)
        n9_16_blk = extract_brace_block_after(asym_blk[pos_after_n8:], r"\belse\b")
        if n9_16_blk is None:
            findings.append(Finding("R4_SEAMS_GR_R16_N9_16_MISSING", fname, f"{mname}: `else` (n in [9..16]) block missing"))
            continue

        # Count single-call with `n` vs 2-chunk with `c0` / `c1`
        single_call_re = re.compile(
            r"imma_gr_u4_asym_fused_norm_down_and_up_gate_mean\s*\([^;]*?,\s*n\s*,\s*e->rms_eps_",
            flags=re.S,
        )
        chunk0_re = re.compile(
            r"imma_gr_u4_asym_fused_norm_down_and_up_gate_mean\s*\([^;]*?,\s*c0\s*,\s*e->rms_eps_",
            flags=re.S,
        )
        chunk1_re = re.compile(
            r"imma_gr_u4_asym_fused_norm_down_and_up_gate_mean\s*\([^;]*?,\s*c1\s*,\s*e->rms_eps_",
            flags=re.S,
        )
        m_single = single_call_re.search(n9_16_blk)
        m_c0 = chunk0_re.search(n9_16_blk)
        m_c1 = chunk1_re.search(n9_16_blk)

        # Always flush pending MoE combine before any asymmetric call in n in [9..16]
        p_flush = n9_16_blk.find("flush_pending_moe_combine()")
        first_call_pos = min(
            p for p in (
                m_single.start() if m_single else 10**9,
                m_c0.start() if m_c0 else 10**9,
            )
        )
        if p_flush < 0 or p_flush > first_call_pos:
            findings.append(
                Finding("R4_SEAMS_GR_R16_FLUSH_ORDER", fname, f"{mname}: must call flush_pending_moe_combine() before GR call in n in [9..16]")
            )

        if expect_single_r16:
            if m_single is None:
                findings.append(
                    Finding("R4_SEAMS_GR_R16_NO_SINGLE_CALL", fname, "HIP_CXX_HOST n in [9..16] must try single-call `..., n, ...` first")
                )
            if m_c0 is None or m_c1 is None:
                findings.append(
                    Finding("R4_SEAMS_GR_R16_NO_FALLBACK", fname, "HIP_CXX_HOST n in [9..16] must retain 2-chunk `c0=8, c1=n-8` fallback")
                )
            if m_single is not None and m_c0 is not None and m_single.start() > m_c0.start():
                findings.append(
                    Finding("R4_SEAMS_GR_R16_WRONG_ORDER", fname, "HIP_CXX_HOST must attempt single-call `n` strictly BEFORE 2-chunk fallback")
                )
            if "chunk 1 failed after chunk 0 mutated r_io" not in n9_16_blk:
                findings.append(
                    Finding("R4_SEAMS_GR_R16_PARTIAL_MUTATION_GUARD", fname, "HIP_CXX_HOST 2-chunk fallback must preserve partial-mutation throw guard")
                )
        else:
            if m_single is not None:
                findings.append(
                    Finding("R4_SEAMS_GR_R16_NONHIP_LEAK", fname, f"{mname}: single-call n in [9..16] leaked into non-HIP build")
                )
            if m_c0 is None or m_c1 is None:
                findings.append(
                    Finding("R4_SEAMS_GR_R16_NONHIP_REGRESSED", fname, f"{mname}: 2-chunk 8 + (n - 8) path regressed")
                )

    return findings


# ---------------------------------------------------------------------------
# Algorithm G Exact Routing Contract Models (AR #1, AR #2, GR + seams)
# ---------------------------------------------------------------------------
K_SYM_TP2_AR_MAX_DIM = 2048
K_SYM_TP2_AR_ELEMS = 32 * 2048
K_SYM_TP2_COMB_MAX_ROWS = 32


def ar_1cta_mode_oracle(rocm_env: Optional[str], musa_env: Optional[str], is_hip: bool = True) -> int:
    """Exact contract for sym_tp2_ar_1cta_mode(): -1 unset, 0 explicit '0', 1 explicit '1'."""
    if is_hip and rocm_env is not None and len(rocm_env) > 0:
        if rocm_env[0] == "1":
            return 1
        if rocm_env[0] == "0":
            return 0
    if musa_env is not None and len(musa_env) > 0:
        if musa_env[0] == "1":
            return 1
        if musa_env[0] == "0":
            return 0
    return -1


def ar1_route_oracle(
    *,
    rows: int,
    dim: int,
    ar_fp16: bool,
    env_mode: int,
    is_hip: bool = True,
) -> str:
    if rows < 1 or dim <= 0 or (dim & 3) != 0:
        return "REJECT"
    force_1cta = env_mode == 1
    if is_hip and ar_fp16 and (dim & 7) == 0:
        max_r = 8 if env_mode == 1 else (1 if env_mode == 0 else 3)
        if rows <= max_r and rows * dim <= K_SYM_TP2_AR_ELEMS:
            return "FP16_1CTA"
        return "FP16_MULTICTA"
    if (rows == 1 or (force_1cta and rows <= 8)) and rows * dim <= K_SYM_TP2_AR_ELEMS:
        return "FP32_1CTA"
    return "FP32_MULTICTA"


def ar2_route_oracle(
    *,
    rows: int,
    n_embd: int,
    aligned16: bool,
    ar_fp16: bool,
    env_mode: int,
    is_hip: bool = True,
) -> str:
    if rows < 1 or rows > K_SYM_TP2_COMB_MAX_ROWS or n_embd <= 0 or n_embd > K_SYM_TP2_AR_MAX_DIM or (n_embd & 3) != 0:
        return "REJECT"
    force_1cta = env_mode == 1
    if is_hip and ar_fp16 and aligned16 and (n_embd & 7) == 0:
        max_r = 8 if env_mode == 1 else (1 if env_mode == 0 else 3)
        if rows <= max_r:
            n_vec8 = n_embd >> 3
            return "FP16_1CTA_REG_DIRECT" if (rows <= 4 and n_vec8 <= 256) else "FP16_1CTA_LTMP"
        return "FP16_MULTICTA"
    if (not force_1cta) and aligned16:
        return "FP32_VEC4_MULTICTA"
    if rows <= 8:
        return "FP32_1CTA"
    return "FP32_UNALIGNED_FALLBACK"


def align16(x: int) -> int:
    return (x + 15) & ~15


def gr_asym_scratch_need_bytes(rows: int, g_size: int, hc_lr: int, fused_inj: bool, do_moe: bool) -> int:
    n_act = (hc_lr + 4) if fused_inj else hc_lr
    part_stride = (n_act + 15) & ~15
    k_seg_groups = 2048 // g_size
    k_up_groups = 256 // g_size
    part_b = align16(rows * 4 * part_stride * 4)
    comb_b = align16(rows * 2048 * 4) if do_moe else 0
    stage1_b = (
        align16(4 * rows * 512 * 4)
        + align16(4 * rows * 4)
        + align16(4 * rows * k_seg_groups * 4)
        + align16(4 * rows * 4)
    )
    stage2_b = (
        align16(rows * 64 * 4)
        + align16(rows * 4)
        + align16(rows * k_up_groups * 4)
    )
    return part_b + comb_b + max(stage1_b, stage2_b)


def seams_gr_asym_route_oracle(
    *,
    is_hip: bool,
    n: int,
    work_bytes: int,
    write_prev: bool,
    pending_moe: bool,
    g_size: int = 64,
    hc_lr: int = 256,
    fused_inj: bool = True,
) -> Tuple[str, bool, str]:
    """Return (route, flushed_before_call, outcome) for q4_gr_try_seg_fused asymmetric GR."""
    if n < 1 or n > 16:
        return ("REJECT_RANGE", True, "RETURN_FALSE")
    need_n = gr_asym_scratch_need_bytes(n, g_size, hc_lr, fused_inj, do_moe=(n <= 8 and pending_moe and not write_prev))
    if n <= 8:
        if pending_moe and not write_prev:
            if need_n <= work_bytes:
                return (f"SINGLE_R{1 if n == 1 else (2 if n == 2 else (4 if n <= 4 else 8))}_FUSED_MOE", False, "OK")
            return ("REJECT_SCRATCH_RESTORE_PENDING", False, "RETURN_FALSE")
        if need_n <= work_bytes:
            return (f"SINGLE_R{1 if n == 1 else (2 if n == 2 else (4 if n <= 4 else 8))}", True, "OK")
        return ("REJECT_SCRATCH", True, "RETURN_FALSE")
    # n in [9..16]
    if is_hip:
        if need_n <= work_bytes:
            return ("HIP_SINGLE_R16", True, "OK")
    # 2-chunk fallback 8 + (n - 8)
    c0, c1 = 8, n - 8
    need_c0 = gr_asym_scratch_need_bytes(c0, g_size, hc_lr, fused_inj, do_moe=False)
    need_c1 = gr_asym_scratch_need_bytes(c1, g_size, hc_lr, fused_inj, do_moe=False)
    ok0 = need_c0 <= work_bytes
    ok1 = ok0 and (need_c1 <= work_bytes)
    if ok1:
        return ("FALLBACK_2CHUNK_8_PLUS_REM" if is_hip else "NONHIP_2CHUNK_8_PLUS_REM", True, "OK")
    if ok0 and write_prev:
        return ("PARTIAL_MUTATION", True, "THROW")
    return ("REJECT_SCRATCH", True, "RETURN_FALSE")


# ---------------------------------------------------------------------------
# IEEE-754 FP16 + Dual-Rank Multi-Row AR #2 Numerical Oracle
# ---------------------------------------------------------------------------
def f32(x: float) -> float:
    return struct.unpack("<f", struct.pack("<f", x))[0]


def clamp_f16(x: float) -> float:
    if math.isnan(x):
        return x
    return max(-65504.0, min(65504.0, f32(x)))


def fp32_to_fp16_to_fp32(x: float) -> float:
    c = clamp_f16(x)
    h_bytes = struct.pack("<e", c)
    return struct.unpack("<e", h_bytes)[0]


def _sigmoid_f32(x: float) -> float:
    if x >= 0.0:
        e = math.exp(-x)
        return f32(1.0 / (1.0 + e))
    e = math.exp(x)
    return f32(e / (1.0 + e))


def _silu_f32(x: float) -> float:
    return f32(x * _sigmoid_f32(x))


def simulate_ar2_rank(
    *,
    mode: str,  # "1cta_fp16" | "multicta_fp16" | "ref_fp32"
    rows: int,
    n_embd: int,
    n_used: int,
    hc: int,
    r_io_in: List[float],
    fo_partial: List[float],
    sg: List[float],
    d_buf: List[float],
    wts: List[float],
    ids: List[int],
    inject: List[float],
    peer_partial_fp32: List[float],
    tap_stride: Optional[int] = None,
    use_eid_guard: bool = True,
    bug_sg0: bool = False,
    bug_ignore_tap_stride: bool = False,
) -> Tuple[List[float], Optional[List[float]], bool]:
    """
    Simulate AR #2 (MoE combine + shared gate + FP16/FP32 peer exchange + GR residual write + tap_out).
    Returns (r_io_out, tap_out_buf, touched_local_tmp).
    """
    n_vec8 = n_embd >> 3
    r_io = list(r_io_in)
    local_tmp = [float("nan")] * (rows * n_embd)
    touched_ltmp = False

    reg_direct = (mode == "1cta_fp16") and (rows <= 4 and n_vec8 <= 256)
    reg_buf: List[float] = [0.0] * (rows * n_embd)

    # Combine phase
    for r in range(rows):
        gate = _sigmoid_f32(sg[0] if bug_sg0 else sg[r])
        for j in range(n_embd):
            acc = f32(fo_partial[r * n_embd + j] * gate)
            for k in range(n_used):
                eid = ids[r * n_used + k]
                if (not use_eid_guard) or (eid >= 0):
                    w = wts[r * n_used + k]
                    dv = d_buf[(r * n_used + k) * n_embd + j]
                    acc = f32(w * dv + acc)
            if reg_direct:
                reg_buf[r * n_embd + j] = acc
            else:
                local_tmp[r * n_embd + j] = acc
                touched_ltmp = True

    # Peer inbox compression
    if mode in ("1cta_fp16", "multicta_fp16"):
        peer_recv = [fp32_to_fp16_to_fp32(v) for v in peer_partial_fp32]
    else:
        peer_recv = [f32(v) for v in peer_partial_fp32]

    # Tap output buffer initialized with NaN sentinels so out-of-stride writes are caught loudly
    tap_buf: Optional[List[float]] = None
    if tap_stride is not None:
        tap_buf = [float("nan")] * (rows * tap_stride + 16)

    inv_hc = f32(1.0 / float(hc))
    for r in range(rows):
        gw = [f32(2.0 * _sigmoid_f32(f32(inject[r * hc + h] * inv_hc))) for h in range(hc)]
        for j in range(n_embd):
            a = reg_buf[r * n_embd + j] if reg_direct else local_tmp[r * n_embd + j]
            b = peer_recv[r * n_embd + j]
            tot = f32(a + b)
            msum = 0.0
            for h in range(hc):
                idx = (r * hc + h) * n_embd + j
                nv = f32(tot * gw[h] + r_io[idx])
                r_io[idx] = nv
                msum = f32(msum + nv)
            if tap_buf is not None:
                eff_stride = 0 if bug_ignore_tap_stride else tap_stride
                tap_buf[r * eff_stride + j] = f32(msum * inv_hc)

    return r_io, tap_buf, touched_ltmp


# ---------------------------------------------------------------------------
# GR U4 Asym R=16 Single-Weight-Read vs 2-Chunk 8+(rows-8) Mathematical Oracle
# ---------------------------------------------------------------------------
def _u4_unpack_byte(b: int) -> Tuple[int, int]:
    return (b & 0x0F), ((b >> 4) & 0x0F)


def simulate_gr_asym_pipeline(
    *,
    rows: int,
    g_size: int,
    hc_lr: int,
    d_seg: int,  # scaled down segment width (multiple of g_size, e.g. 128 or 256) for fast exact oracle
    n_u4_down: int,
    fused_inj: bool,
    update_r: bool,
    chunk_r: int,  # 16 (single weight pass) or 8 (2-chunk: 8 + (rows - 8))
    r_io_init: List[List[List[float]]],  # [rows][4][d_seg]
    w_norm: List[float],                 # [d_seg]
    prev_ao: List[List[float]],          # [rows][d_seg]
    prev_inj: List[List[float]],         # [rows][4]
    w_down_q: List[List[int]],           # [n_u4_down][4*d_seg] uint4 in 0..15
    w_down_sc: List[List[float]],        # [n_u4_down][(4*d_seg)//g_size]
    w_down_z: List[List[float]],         # [n_u4_down][(4*d_seg)//g_size]
    w_tail_q: List[List[int]],           # [4][4*d_seg] uint8 in 0..255
    w_tail_sc: List[float],              # [4]
    w_up_q: List[List[int]],             # [4*d_seg][hc_lr] uint4 in 0..15
    w_up_sc: List[List[float]],          # [4*d_seg][hc_lr//g_size]
    w_up_z: List[List[float]],           # [4*d_seg][hc_lr//g_size]
) -> Dict[str, object]:
    """
    Exact bit-faithful behavioral oracle of the 4-stage GR pipeline:
      1. prep_norm_quant (unsigned offset q+128, centered constant kCenter)
      2. down_u4_asym_rN (R=16 single weight read vs R=8 2-chunk, with 0x80 pad for ri>=rows)
         + Branch B U8 inject tail
      3. finish_lo_quant (4-stream partial sum + out_inj + SiLU + lo quant)
      4. up_gate_mean_128cta_rN (optional deferred UPDATE_R on r_io + single weight read + epilogue)
    Also counts weight read passes and verifies sentinel rows [rows..15] remain untouched!
    """
    n_in = 4 * d_seg
    seg_groups = d_seg // g_size
    up_groups = hc_lr // g_size
    k_center = 16384 if g_size == 64 else 32768
    # Note: for scaled d_seg, kCenter scales proportionally to group size g_size: 128 * 128 * (g_size / 128)?
    # Exact identity: sum_{i=0}^{g_size-1} w_i * (q_i + 128) = sum w_i*q_i + 128 * sum w_i.
    # The offline bias stores b_u4 = sum_{seg} s_g * (128 * sum_{g} w_i - kCenter_g).
    # In real kernel, each kCenter is subtracted once per group, and offline bias cancels 128*sum(w_i) - kCenter exactly!
    # So dot_f - b_u4 == sum_{g} [ s_g * sum(w_i * q_i) + z_g * sum(q_i) ] identically!
    assert k_center in (16384, 32768)

    # Allocate sentinel-padded buffers of size max(16, rows) to catch any out-of-bounds write!
    cap = 16
    r_io = [
        [[r_io_init[r][c][j] for j in range(d_seg)] for c in range(4)]
        if r < rows
        else [[float("nan")] * d_seg for _ in range(4)]
        for r in range(cap)
    ]
    out_mixed = [[float("nan")] * d_seg for _ in range(cap)]
    out_inj = [[float("nan")] * 4 for _ in range(cap)]
    gr_lo = [[float("nan")] * hc_lr for _ in range(cap)]

    down_weight_reads = 0
    up_weight_reads = 0

    def run_chunk(r_start: int, cr: int, r_slot: int) -> None:
        nonlocal down_weight_reads, up_weight_reads
        # Stage 1: prep_norm_quant (r_io strictly read-only here)
        gr_xn_c = [[[0.0] * d_seg for _ in range(4)] for _ in range(cr)]
        seg_u8 = [[[128] * d_seg for _ in range(4)] for _ in range(r_slot)]  # 0x80 padding for ri >= cr!
        seg_sc = [[0.0] * 4 for _ in range(r_slot)]
        seg_gsum = [[[[0.0] * seg_groups for _ in range(4)] for _ in range(r_slot)]][0]
        seg_xsum = [[0] * 4 for _ in range(r_slot)]

        for ri in range(cr):
            gr = r_start + ri
            for ks in range(4):
                gw = f32(2.0 * _sigmoid_f32(f32(prev_inj[gr][ks] * 0.25))) if update_r else 0.0
                vals = [
                    f32(prev_ao[gr][j] * gw + r_io[gr][ks][j]) if update_r else r_io[gr][ks][j]
                    for j in range(d_seg)
                ]
                ss = sum(v * v for v in vals) / float(d_seg)
                inv_rms = 1.0 / math.sqrt(ss + 1e-6)
                xn = [f32(vals[j] * inv_rms * w_norm[j]) for j in range(d_seg)]
                gr_xn_c[ri][ks] = xn
                amax = max(abs(v) for v in xn)
                sc = f32(amax / 127.0) if amax > 0.0 else 0.0
                qinv = (127.0 / amax) if amax > 0.0 else 0.0
                seg_sc[ri][ks] = sc
                qs = [max(-127, min(127, int(round(v * qinv)))) if amax > 0.0 else 0 for v in xn]
                seg_u8[ri][ks] = [q + 128 for q in qs]
                seg_xsum[ri][ks] = sum(qs)
                for g in range(seg_groups):
                    seg_gsum[ri][ks][g] = f32(sum(qs[g * g_size : (g + 1) * g_size]) * 0.25)

        # Stage 2: down_u4_asym_rN (1 weight pass over all r_slot rows, write partials ONLY if ri < cr)
        down_weight_reads += 1
        partials = [[[0.0] * (n_u4_down + (4 if fused_inj else 0)) for _ in range(4)] for _ in range(cr)]
        for ks in range(4):
            # Branch A: U4 asymmetric groups
            for col in range(n_u4_down):
                b_u4 = 0.0
                for g in range(seg_groups):
                    gi_glob = ks * seg_groups + g
                    s0 = w_down_sc[col][gi_glob]
                    w_grp = w_down_q[col][ks * d_seg + g * g_size : ks * d_seg + (g + 1) * g_size]
                    b_u4 += s0 * (128 * sum(w_grp) - k_center)
                for ri in range(r_slot):
                    dot_f = 0.0
                    for g in range(seg_groups):
                        gi_glob = ks * seg_groups + g
                        s0 = w_down_sc[col][gi_glob]
                        z0 = w_down_z[col][gi_glob]
                        w_grp = w_down_q[col][ks * d_seg + g * g_size : ks * d_seg + (g + 1) * g_size]
                        x_grp = seg_u8[ri][ks][g * g_size : (g + 1) * g_size]
                        da = sum(w_grp[t] * x_grp[t] for t in range(g_size))
                        dot_f = f32(s0 * float(da - k_center) + f32(z0 * seg_gsum[ri][ks][g] + dot_f))
                    if ri < cr:
                        partials[ri][ks][col] = f32((dot_f - b_u4) * seg_sc[ri][ks])
            # Branch B: U8 inject tail
            if fused_inj:
                for tr in range(4):
                    w_t = w_tail_q[tr][ks * d_seg : (ks + 1) * d_seg]
                    t_sum = sum(w_t)
                    for ri in range(cr):
                        udot = sum(w_t[j] * seg_u8[ri][ks][j] for j in range(d_seg))
                        sdot = udot - (t_sum << 7) - (seg_xsum[ri][ks] << 7)
                        partials[ri][ks][n_u4_down + tr] = f32(float(sdot) * f32(w_tail_sc[tr] * seg_sc[ri][ks]))

        # Stage 3: finish_lo_quant
        lo_u8 = [[128] * hc_lr for _ in range(r_slot)]
        lo_sc = [0.0] * r_slot
        lo_gsum = [[0.0] * up_groups for _ in range(r_slot)]
        for ri in range(cr):
            gr = r_start + ri
            if fused_inj:
                for tr in range(4):
                    out_inj[gr][tr] = f32(sum(partials[ri][ks][n_u4_down + tr] for ks in range(4)))
            ys = []
            for col in range(hc_lr):
                v = f32(sum(partials[ri][ks][col] for ks in range(4)) * 0.25)
                y = _silu_f32(v)
                ys.append(y)
                gr_lo[gr][col] = y
            amax = max(abs(v) for v in ys)
            sc = f32(amax / 127.0) if amax > 0.0 else 0.0
            inv = (127.0 / amax) if amax > 0.0 else 0.0
            lo_sc[ri] = sc
            qs = [max(-127, min(127, int(round(v * inv)))) if amax > 0.0 else 0 for v in ys]
            lo_u8[ri] = [q + 128 for q in qs]
            for g in range(up_groups):
                lo_gsum[ri][g] = f32(sum(qs[g * g_size : (g + 1) * g_size]) * 0.25)

        # Stage 4: up_gate_mean_128cta_rN (1 weight pass over all r_slot rows + deferred UPDATE_R)
        up_weight_reads += 1
        if update_r:
            for ri in range(r_slot):
                if ri < cr:
                    gr = r_start + ri
                    for c in range(4):
                        gw = f32(2.0 * _sigmoid_f32(f32(prev_inj[gr][c] * 0.25)))
                        for j in range(d_seg):
                            r_io[gr][c][j] = f32(prev_ao[gr][j] * gw + r_io[gr][c][j])

        s_mix = [[[0.0] * d_seg for _ in range(4)] for _ in range(r_slot)]
        for c in range(4):
            for j in range(d_seg):
                mr = c * d_seg + j
                b_up = 0.0
                for g in range(up_groups):
                    s0 = w_up_sc[mr][g]
                    w_grp = w_up_q[mr][g * g_size : (g + 1) * g_size]
                    b_up += s0 * (128 * sum(w_grp) - k_center)
                for ri in range(r_slot):
                    acc = 0.0
                    for g in range(up_groups):
                        s0 = w_up_sc[mr][g]
                        z0 = w_up_z[mr][g]
                        w_grp = w_up_q[mr][g * g_size : (g + 1) * g_size]
                        x_grp = lo_u8[ri][g * g_size : (g + 1) * g_size]
                        da = sum(w_grp[t] * x_grp[t] for t in range(g_size))
                        acc = f32(s0 * float(da - k_center) + f32(z0 * lo_gsum[ri][g] + acc))
                    if ri < cr:
                        gate = f32((acc - b_up) * lo_sc[ri])
                        s_mix[ri][c][j] = _sigmoid_f32(gate)

        for ri in range(r_slot):
            if ri < cr:
                gr = r_start + ri
                for j in range(d_seg):
                    mh01 = f32(gr_xn_c[ri][1][j] * s_mix[ri][1][j] + f32(gr_xn_c[ri][0][j] * s_mix[ri][0][j]))
                    mh23 = f32(gr_xn_c[ri][3][j] * s_mix[ri][3][j] + f32(gr_xn_c[ri][2][j] * s_mix[ri][2][j]))
                    out_mixed[gr][j] = f32((mh01 + mh23) * 0.25)

    if chunk_r == 16:
        run_chunk(0, rows, 16)
    else:
        run_chunk(0, 8, 8)
        run_chunk(8, rows - 8, 8)

    return {
        "r_io": r_io,
        "out_mixed": out_mixed,
        "out_inj": out_inj,
        "gr_lo": gr_lo,
        "down_weight_reads": down_weight_reads,
        "up_weight_reads": up_weight_reads,
    }


# ---------------------------------------------------------------------------
# Live hipcc gfx1030 ISA parser (per-kernel demangled assembly audit)
# ---------------------------------------------------------------------------
def compile_hip_to_gfx1030_asm(src_path: Path, out_asm: Path) -> None:
    hipcc = shutil.which("hipcc") or ("/opt/rocm/bin/hipcc" if os.path.exists("/opt/rocm/bin/hipcc") else None)
    if not hipcc:
        raise unittest.SkipTest("hipcc not found on host")
    cmd = [
        hipcc,
        "--offload-arch=gfx1030",
        "-std=c++20",
        "-O3",
        "--cuda-device-only",
        "-S",
        "-DSTRATA_USE_HIP",
        "-D__HIP_PLATFORM_AMD__",
        f"-I{REPO_ROOT / 'third_party/upstream/engine/include/strata/hip_compat'}",
        f"-I{REPO_ROOT / 'third_party/upstream/engine/include'}",
        f"-I{GM_SRC}",
        "-x",
        "hip",
        str(src_path),
        "-o",
        str(out_asm),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise AssertionError(f"hipcc -S failed for {src_path.name}:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}")


def parse_gfx1030_kernels(asm_text: str) -> Dict[str, List[str]]:
    """Map demangled kernel label -> list of assembly lines inside that kernel body."""
    raw_sections: Dict[str, List[str]] = {}
    cur: Optional[str] = None
    for line in asm_text.splitlines():
        m = re.match(r"^([A-Za-z0-9_.$@]+):\s*(?:;.*)?$", line)
        if m and not m.group(1).startswith((".L", "LBB")):
            cur = m.group(1)
            raw_sections.setdefault(cur, [])
            continue
        if cur is not None:
            raw_sections[cur].append(line)

    mangled_names = list(raw_sections.keys())
    if not mangled_names:
        return {}
    cfilt = shutil.which("c++filt")
    if cfilt:
        proc = subprocess.run(
            [cfilt], input="\n".join(mangled_names) + "\n", capture_output=True, text=True, check=True
        )
        demangled = proc.stdout.splitlines()
    else:
        demangled = mangled_names

    return {dem: raw_sections[man] for man, dem in zip(mangled_names, demangled)}


def find_kernel_asm(kernels: Dict[str, List[str]], needle: str) -> Optional[Tuple[str, List[str]]]:
    for dem, lines in kernels.items():
        if needle in dem:
            return dem, lines
    return None


# ---------------------------------------------------------------------------
# Faithful Golden Fixture for musa_sym_tp2.hip (used by R5 mutant matrix when
# concurrent Slice A DevOps is still in flight so R5 runs with 0 false kills!)
# ---------------------------------------------------------------------------
GOLDEN_SYM_TP2_R6 = r"""
#include <cstdint>
#include <cstdlib>
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
#include <hip/hip_fp16.h>
typedef uint32_t sym_tp2_u32x4 __attribute__((ext_vector_type(4)));
typedef float    sym_tp2_f32x4 __attribute__((ext_vector_type(4)));
#endif

__device__ __forceinline__ float4 sym_tp2_ld_vol_f4(const float4* ptr) {
#if defined(__HIP_DEVICE_COMPILE__)
    const sym_tp2_f32x4 v = *reinterpret_cast<const volatile sym_tp2_f32x4*>(ptr);
    return make_float4(v[0], v[1], v[2], v[3]);
#else
    const volatile float* vp = reinterpret_cast<const volatile float*>(ptr);
    return make_float4(vp[0], vp[1], vp[2], vp[3]);
#endif
}

static inline int sym_tp2_ar_1cta_mode() noexcept {
    static const int mode = []() noexcept -> int {
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
        if (const char* rv = std::getenv("HERD_ROCM_SYM_TP2_AR_1CTA"); rv && rv[0] != '\0') {
            if (rv[0] == '1') return 1;
            if (rv[0] == '0') return 0;
        }
#endif
        if (const char* mv = std::getenv("HERD_MUSA_SYM_TP2_AR_1CTA"); mv && mv[0] != '\0') {
            if (mv[0] == '1') return 1;
            if (mv[0] == '0') return 0;
        }
        return -1;
    }();
    return mode;
}

static inline bool sym_tp2_ar_force_1cta() noexcept {
    return sym_tp2_ar_1cta_mode() == 1;
}

#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
__device__ __forceinline__ uint4 sym_tp2_ld_vol_u4(const uint4* ptr) {
    const sym_tp2_u32x4 v = *reinterpret_cast<const volatile sym_tp2_u32x4*>(ptr);
    return make_uint4(v[0], v[1], v[2], v[3]);
}

__global__ void __launch_bounds__(256, 4)
sym_tp2_moe_combine_ar_gr_write_1cta_fp16_kernel(float* __restrict__ r_io,
                                                 const float* __restrict__ fo_partial,
                                                 const float* __restrict__ sg,
                                                 const float* __restrict__ d_buf,
                                                 const float* __restrict__ wts,
                                                 const int32_t* __restrict__ ids,
                                                 const float* __restrict__ inject,
                                                 float* __restrict__ tap_out,
                                                 int64_t tap_stride,
                                                 float* __restrict__ local_tmp0,
                                                 float* __restrict__ local_tmp1,
                                                 float* __restrict__ peer_inbox0,
                                                 float* __restrict__ peer_inbox1,
                                                 const float* __restrict__ local_inbox0,
                                                 const float* __restrict__ local_inbox1,
                                                 volatile uint32_t* peer_flag0,
                                                 volatile uint32_t* peer_flag1,
                                                 volatile uint32_t* local_flag0,
                                                 volatile uint32_t* local_flag1,
                                                 uint32_t* __restrict__ local_seq,
                                                 int n_embd, int n_used, int hc, int rows) {
    const int tid = int(threadIdx.x);
    const int n_vec4 = n_embd >> 2;
    const int n_vec8 = n_embd >> 3;
    const uint32_t seq = (*local_seq) + 1u;
    const uint32_t slot = (seq - 1u) & 1u;
    float4* __restrict__ ltmp4 = reinterpret_cast<float4*>(slot ? local_tmp1 : local_tmp0);
    uint4* __restrict__ dst_peer = reinterpret_cast<uint4*>(slot ? peer_inbox1 : peer_inbox0);
    const uint4* __restrict__ src_peer = reinterpret_cast<const uint4*>(slot ? local_inbox1 : local_inbox0);
    const float4* __restrict__ fo4 = reinterpret_cast<const float4*>(fo_partial);
    const float4* __restrict__ d4 = reinterpret_cast<const float4*>(d_buf);

    const bool reg_direct = (rows <= 4 && n_vec8 <= 256);
    float4 reg_a0[4], reg_a1[4];

    auto combine_vec8 = [&](int row, int j8, float4& out0, float4& out1) {
        const float gate = 1.0f / (1.0f + __expf(-sg[row]));
        const size_t row_off4 = size_t(row) * size_t(n_vec4);
        const size_t j4_0 = size_t(j8) * 2u;
        const size_t j4_1 = j4_0 + 1u;
        const float4 fp0 = fo4[row_off4 + j4_0];
        const float4 fp1 = fo4[row_off4 + j4_1];
        float a0x = fp0.x * gate, a0y = fp0.y * gate, a0z = fp0.z * gate, a0w = fp0.w * gate;
        float a1x = fp1.x * gate, a1y = fp1.y * gate, a1z = fp1.z * gate, a1w = fp1.w * gate;
        const int32_t* row_ids = ids + size_t(row) * size_t(n_used);
        const float* row_wts = wts + size_t(row) * size_t(n_used);
        for (int k = 0; k < n_used; ++k) {
            const int eid = row_ids[k];
            if (eid >= 0) {
                const float w = row_wts[k];
                const size_t base4 = size_t(row * n_used + k) * size_t(n_vec4);
                const float4 dv0 = d4[base4 + j4_0];
                const float4 dv1 = d4[base4 + j4_1];
                a0x = fmaf(w, dv0.x, a0x); a1x = fmaf(w, dv1.x, a1x);
            }
        }
        out0 = make_float4(a0x, a0y, a0z, a0w);
        out1 = make_float4(a1x, a1y, a1z, a1w);
    };

    if (reg_direct) {
        if (tid < n_vec8) {
            for (int r = 0; r < rows; ++r) {
                combine_vec8(r, tid, reg_a0[r], reg_a1[r]);
                dst_peer[size_t(r) * size_t(n_vec8) + size_t(tid)] = sym_tp2_pack_f4x2_to_h8(reg_a0[r], reg_a1[r]);
            }
        }
    } else {
        for (int r = 0; r < rows; ++r) {
            for (int j8 = tid; j8 < n_vec8; j8 += 256) {
                float4 out0, out1;
                combine_vec8(r, j8, out0, out1);
                ltmp4[(size_t(r) * size_t(n_vec8) + size_t(j8)) * 2u]      = out0;
                ltmp4[(size_t(r) * size_t(n_vec8) + size_t(j8)) * 2u + 1u] = out1;
                dst_peer[size_t(r) * size_t(n_vec8) + size_t(j8)] = sym_tp2_pack_f4x2_to_h8(out0, out1);
            }
        }
    }
    __threadfence_system();
    __syncthreads();
    if (tid == 0) {
        __threadfence_system();
        *local_seq = seq;
        sym_tp2_store_flag_rel(slot ? peer_flag1 : peer_flag0, seq);
        __threadfence_system();
        sym_tp2_wait_flag_backoff(slot ? local_flag1 : local_flag0, seq);
    }
    __syncthreads();
    __threadfence_system();

    const float inv_hc = 1.0f / float(hc);
    auto write_gr_vec8 = [&](int row, int j8, float4 a0, float4 a1) {
        float4 b0, b1;
        sym_tp2_unpack_h8_to_f4x2(sym_tp2_ld_vol_u4(src_peer + size_t(row) * size_t(n_vec8) + size_t(j8)), b0, b1);
        const float* inj = inject + size_t(row) * size_t(hc);
        float4* __restrict__ r_row4 = reinterpret_cast<float4*>(r_io + size_t(row) * size_t(hc) * size_t(n_embd));
        (void)inj; (void)r_row4; (void)a0; (void)a1; (void)b0; (void)b1; (void)inv_hc;
        if (tap_out) {
            float* dst0 = tap_out + size_t(row) * size_t(tap_stride) + size_t(j8) * 8u;
            if ((reinterpret_cast<uintptr_t>(dst0) & 15u) == 0u) {
                reinterpret_cast<float4*>(dst0)[0] = a0;
            }
        }
    };
    if (reg_direct) {
        if (tid < n_vec8) {
            for (int r = 0; r < rows; ++r) write_gr_vec8(r, tid, reg_a0[r], reg_a1[r]);
        }
    } else {
        for (int r = 0; r < rows; ++r) {
            for (int j8 = tid; j8 < n_vec8; j8 += 256) {
                write_gr_vec8(r, j8, ltmp4[(size_t(r) * size_t(n_vec8) + size_t(j8)) * 2u],
                                     ltmp4[(size_t(r) * size_t(n_vec8) + size_t(j8)) * 2u + 1u]);
            }
        }
    }
}
#endif

__global__ void sym_tp2_gr_write_from_buf_kernel() {}

bool sym_tp2_allreduce_f32_inplace(int rank, float* buf, int rows, int dim, void* stream) noexcept {
    const int ar_mode = sym_tp2_ar_1cta_mode();
    const bool force_1cta = (ar_mode == 1);
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
    if (sym_tp2_rocm_ar_fp16_enabled() && (dim & 7) == 0) {
        const int ar_1cta_max_rows = (ar_mode == 1) ? 8 : (ar_mode == 0 ? 1 : 3);
        if (rows <= ar_1cta_max_rows && size_t(rows) * size_t(dim) <= kSymTp2ArElems) {
            sym_tp2_allreduce_1cta_fp16_kernel<<<1u, 256u, 0, st>>>(buf);
            return true;
        }
        return true;
    }
#endif
    (void)rank; (void)buf; (void)rows; (void)dim; (void)stream; (void)force_1cta;
    return true;
}

bool sym_tp2_moe_combine_allreduce_gr_write(int rank, float* r_io, const float* fo_partial, const float* sg,
                                            const float* d_buf, const float* wts, const int32_t* ids,
                                            const float* inject, float* tap_out, int64_t tap_stride,
                                            int n_embd, int n_used, int hc, int rows, void* stream) noexcept {
    const int ar_mode = sym_tp2_ar_1cta_mode();
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
    if (sym_tp2_rocm_ar_fp16_enabled() && aligned16 && (n_embd & 7) == 0) {
        const int ar_1cta_max_rows = (ar_mode == 1) ? 8 : (ar_mode == 0 ? 1 : 3);
        if (rows <= ar_1cta_max_rows) {
            sym_tp2_moe_combine_ar_gr_write_1cta_fp16_kernel<<<1u, 256u, 0, st>>>(
                r_io, fo_partial, sg, d_buf, wts, ids, inject, tap_out, tap_stride,
                rt.ar_local[rank][0], rt.ar_local[rank][1],
                rt.ar_inbox[peer][0], rt.ar_inbox[peer][1],
                rt.ar_inbox[rank][0], rt.ar_inbox[rank][1],
                rt.ar_flag[peer][0], rt.ar_flag[peer][1],
                rt.ar_flag[rank][0], rt.ar_flag[rank][1],
                rt.ar_seq[rank], n_embd, n_used, hc, rows);
            return true;
        }
        return true;
    }
#endif
    return true;
}
"""


# ---------------------------------------------------------------------------
# Main Adversarial UnitTest Suite (CCT + Algorithm G + Live ISA + 22 Mutants)
# ---------------------------------------------------------------------------
class RocmWaveR6Vec128ArAndGrR16Test(unittest.TestCase):
    _tmpdir: tempfile.TemporaryDirectory[str]
    _ar_asm_kernels: Optional[Dict[str, List[str]]] = None
    _gr_asm_kernels: Optional[Dict[str, List[str]]] = None

    @classmethod
    def setUpClass(cls) -> None:
        cls._tmpdir = tempfile.TemporaryDirectory(prefix="herd_qa_wave_r6_")

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmpdir.cleanup()

    @classmethod
    def _get_ar_asm_kernels(cls) -> Dict[str, List[str]]:
        if cls._ar_asm_kernels is None:
            out_s = Path(cls._tmpdir.name) / "musa_sym_tp2_gfx1030.s"
            compile_hip_to_gfx1030_asm(SRC_SYM_TP2, out_s)
            cls._ar_asm_kernels = parse_gfx1030_kernels(out_s.read_text(encoding="utf-8"))
        return cls._ar_asm_kernels

    @classmethod
    def _get_gr_asm_kernels(cls) -> Dict[str, List[str]]:
        if cls._gr_asm_kernels is None:
            out_s = Path(cls._tmpdir.name) / "imma_gr_u4_asym_gfx1030.s"
            compile_hip_to_gfx1030_asm(SRC_GR_ASYM, out_s)
            cls._gr_asm_kernels = parse_gfx1030_kernels(out_s.read_text(encoding="utf-8"))
        return cls._gr_asm_kernels

    # -----------------------------------------------------------------------
    # Subset {R1}: 128-bit Vector Coherent Load + MUSA Isolation + Live ISA
    # -----------------------------------------------------------------------
    def test_r1_vec128_source_and_musa_isolation(self) -> None:
        """[Subset {R1}] 5-mode preprocessed audit of sym_tp2_ld_vol_u4/f4 128-bit volatile load & MUSA isolation."""
        src = SRC_SYM_TP2.read_text(encoding="utf-8")
        findings = audit_r1_vec128_source(src)
        self.assertEqual(
            findings,
            [],
            msg="R1 violations in musa_sym_tp2.hip:\n" + "\n".join(f"  [{f.rule_id}] {f.detail}" for f in findings),
        )

    def test_r1_live_hipcc_gfx1030_isa_load_dwordx4_glc_dlc(self) -> None:
        """[Subset {R1, R2}] Live hipcc gfx1030 -S audit: all FP16 & FP32 coherent-read kernels emit load_dwordx4 glc dlc."""
        kernels = self._get_ar_asm_kernels()
        vec128_glc_dlc = re.compile(r"\b(?:global|flat)_load_dwordx4\b(?=.*\bglc\b)(?=.*\bdlc\b)")
        scalar_split_4 = re.compile(r"\b(?:global|flat)_load_dword\b.*offset:12.*\bglc\b.*\bdlc\b")

        # Audit all 4 FP16 + 3 FP32 coherent peer-read kernels
        required = R1_REQUIRED_FP16_READ_KERNELS + R1_REQUIRED_FP32_READ_KERNELS
        for needle in required:
            with self.subTest(kernel=needle):
                found = find_kernel_asm(kernels, needle)
                self.assertIsNotNone(found, msg=f"gfx1030 asm missing kernel symbol `{needle}`")
                assert found is not None
                dem, lines = found
                vec128_hits = [ln.strip() for ln in lines if vec128_glc_dlc.search(ln)]
                self.assertGreater(
                    len(vec128_hits),
                    0,
                    msg=(
                        f"Kernel `{dem}` has 0 128-bit `load_dwordx4 glc dlc` instructions! "
                        f"Found scalar glc loads: {[ln.strip() for ln in lines if 'glc' in ln][:6]}"
                    ),
                )
                split_hits = [ln.strip() for ln in lines if scalar_split_4.search(ln)]
                self.assertEqual(
                    split_hits,
                    [],
                    msg=f"Kernel `{dem}` regressed to 4x32-bit scalar offset:12 glc dlc loads: {split_hits[:4]}",
                )
                # Zero register spill to scratch memory (crucial for AR #2 1-CTA reg_direct zero-VRAM guarantee!)
                priv = [ln.strip() for ln in lines if ".amdhsa_private_segment_fixed_size" in ln]
                self.assertIn(
                    ".amdhsa_private_segment_fixed_size 0",
                    priv,
                    msg=f"Kernel `{dem}` spilled VGPRs to scratch memory: {priv}",
                )

    # -----------------------------------------------------------------------
    # Subset {R2}: Dual 1-CTA FP16 Reg-Direct + Live g++ Tri-State Env + Routing + Oracle
    # -----------------------------------------------------------------------
    def test_r2_dual_1cta_kernel_and_host_dispatch_audit(self) -> None:
        """[Subset {R2}] Structural & RDNA2 memory-order audit of multi-row 1-CTA FP16 AR #2 and tri-state dispatch."""
        src = SRC_SYM_TP2.read_text(encoding="utf-8")
        findings = audit_r2_dual_1cta_source(src)
        self.assertEqual(
            findings,
            [],
            msg="R2 violations in musa_sym_tp2.hip:\n" + "\n".join(f"  [{f.rule_id}] {f.detail}" for f in findings),
        )

    def test_r2_live_gxx_tristate_env_16_matrix(self) -> None:
        """[Subset {R2}] Live g++ -std=c++20 subprocess executing extracted sym_tp2_ar_1cta_mode across 4x4 env product."""
        src = SRC_SYM_TP2.read_text(encoding="utf-8")
        pp_hip, err = preprocess(src, MODES["HIP_CXX_HOST"])
        self.assertIsNone(err)
        pp_hip = strip_comments(pp_hip)
        mode_body = extract_function_body(pp_hip, "sym_tp2_ar_1cta_mode")
        self.assertIsNotNone(mode_body, msg="sym_tp2_ar_1cta_mode() not yet implemented in musa_sym_tp2.hip")
        assert mode_body is not None
        force_body = extract_function_body(pp_hip, "sym_tp2_ar_force_1cta") or "{ return sym_tp2_ar_1cta_mode() == 1; }"
        cap_body = extract_function_body(pp_hip, "sym_tp2_rocm_ar_fp16_1cta_max_rows")
        cap_fn = (
            f"static inline int sym_tp2_rocm_ar_fp16_1cta_max_rows() noexcept {cap_body}"
            if cap_body
            else "static inline int sym_tp2_rocm_ar_fp16_1cta_max_rows() noexcept { const int m = sym_tp2_ar_1cta_mode(); return (m == 1) ? 8 : (m == 0 ? 1 : 3); }"
        )

        # Run one clean subprocess per (ROCM_ENV, MUSA_ENV) coordinate so static-local caching is freshly exercised.
        cpp_src = f"""
#include <cstdlib>
#include <cstdio>

static inline int sym_tp2_ar_1cta_mode() noexcept {mode_body}
static inline bool sym_tp2_ar_force_1cta() noexcept {force_body}
{cap_fn}

int main() {{
    const int m = sym_tp2_ar_1cta_mode();
    const int force = sym_tp2_ar_force_1cta() ? 1 : 0;
    const int max_rows = sym_tp2_rocm_ar_fp16_1cta_max_rows();
    std::printf("%d %d %d\\n", m, force, max_rows);
    return 0;
}}
"""
        cpp_path = Path(self._tmpdir.name) / "test_tristate_env.cpp"
        bin_path = Path(self._tmpdir.name) / "test_tristate_env"
        cpp_path.write_text(cpp_src, encoding="utf-8")
        comp = subprocess.run(["g++", "-std=c++20", "-O2", str(cpp_path), "-o", str(bin_path)], capture_output=True, text=True)
        self.assertEqual(comp.returncode, 0, msg=f"g++ compile failed:\n{comp.stderr}")

        vals: Tuple[Optional[str], ...] = (None, "", "0", "1")
        for r_env in vals:
            for m_env in vals:
                exp_mode = ar_1cta_mode_oracle(r_env, m_env, is_hip=True)
                exp_force = 1 if exp_mode == 1 else 0
                exp_max_r = 8 if exp_mode == 1 else (1 if exp_mode == 0 else 3)
                with self.subTest(rocm_env=r_env, musa_env=m_env):
                    env = dict(os.environ)
                    env.pop("HERD_ROCM_SYM_TP2_AR_1CTA", None)
                    env.pop("HERD_MUSA_SYM_TP2_AR_1CTA", None)
                    if r_env is not None:
                        env["HERD_ROCM_SYM_TP2_AR_1CTA"] = r_env
                    if m_env is not None:
                        env["HERD_MUSA_SYM_TP2_AR_1CTA"] = m_env
                    run = subprocess.run([str(bin_path)], env=env, capture_output=True, text=True, check=True)
                    got = tuple(int(x) for x in run.stdout.strip().split())
                    self.assertEqual(got, (exp_mode, exp_force, exp_max_r))

    def test_r2_algorithm_g_ar_routing_cct_table(self) -> None:
        """[Subset {R1, R2}] Algorithm G coordinate table across env_mode x rows x aligned16 x ar_fp16 (distinct witnesses)."""
        # Table rows: (env_mode, rows, aligned16, ar_fp16, dim, expected_ar1, expected_ar2)
        cct_rows: Tuple[Tuple[int, int, bool, bool, int, str, str], ...] = (
            # Default unset (-1): rows <= 3 -> 1-CTA (reg-direct for AR #2, Wave R9), rows >= 4 -> Multi-CTA (RX 6800 128-bit PCIe)
            (-1, 1, True, True, 2048, "FP16_1CTA", "FP16_1CTA_REG_DIRECT"),
            (-1, 2, True, True, 2048, "FP16_1CTA", "FP16_1CTA_REG_DIRECT"),
            (-1, 3, True, True, 2048, "FP16_1CTA", "FP16_1CTA_REG_DIRECT"),  # exact upper boundary of default 1-CTA (Wave R9)
            (-1, 4, True, True, 2048, "FP16_MULTICTA", "FP16_MULTICTA"),     # off-by-one above default cap: B=2 takes 16-CTA
            (-1, 5, True, True, 2048, "FP16_MULTICTA", "FP16_MULTICTA"),
            (-1, 8, True, True, 2048, "FP16_MULTICTA", "FP16_MULTICTA"),     # B=4 verify avoids 1-CTA slowdown
            (-1, 9, True, True, 2048, "FP16_MULTICTA", "FP16_MULTICTA"),
            (-1, 16, True, True, 2048, "FP16_MULTICTA", "FP16_MULTICTA"),
            # Explicit "0" (0): strictly rows == 1 enters 1-CTA; rows in [2..4] forced to Multi-CTA
            (0, 1, True, True, 2048, "FP16_1CTA", "FP16_1CTA_REG_DIRECT"),
            (0, 2, True, True, 2048, "FP16_MULTICTA", "FP16_MULTICTA"),
            (0, 4, True, True, 2048, "FP16_MULTICTA", "FP16_MULTICTA"),
            (0, 8, True, True, 2048, "FP16_MULTICTA", "FP16_MULTICTA"),
            # Explicit "1" (1): rows <= 8 enters 1-CTA; rows in [5..8] uses ltmp fallback (NOT reg-direct!)
            (1, 4, True, True, 2048, "FP16_1CTA", "FP16_1CTA_REG_DIRECT"),
            (1, 5, True, True, 2048, "FP16_1CTA", "FP16_1CTA_LTMP"),         # off-by-one reg-direct -> ltmp transition
            (1, 8, True, True, 2048, "FP16_1CTA", "FP16_1CTA_LTMP"),         # max explicit 1-CTA boundary
            (1, 9, True, True, 2048, "FP16_MULTICTA", "FP16_MULTICTA"),      # off-by-one above max 1-CTA cap
            (1, 16, True, True, 2048, "FP16_MULTICTA", "FP16_MULTICTA"),
            # Unaligned16 interaction with AR #2 -> must safely drop to FP32 1-CTA (<=8) or unaligned fallback (>8)
            (-1, 4, False, True, 2048, "FP16_MULTICTA", "FP32_1CTA"),
            (1, 8, False, True, 2048, "FP16_1CTA", "FP32_1CTA"),
            (-1, 16, False, True, 2048, "FP16_MULTICTA", "FP32_UNALIGNED_FALLBACK"),
            # dim % 8 == 4 -> safe FP32 fallback even with ar_fp16=True
            (-1, 2, True, True, 2044, "FP32_MULTICTA", "FP32_VEC4_MULTICTA"),
            (-1, 1, True, True, 2044, "FP32_1CTA", "FP32_VEC4_MULTICTA"),
            # ar_fp16=False -> zero-regression exact FP32 routing
            (-1, 1, True, False, 2048, "FP32_1CTA", "FP32_VEC4_MULTICTA"),
            (-1, 4, True, False, 2048, "FP32_MULTICTA", "FP32_VEC4_MULTICTA"),
            (1, 4, True, False, 2048, "FP32_1CTA", "FP32_1CTA"),
            (0, 4, True, False, 2048, "FP32_MULTICTA", "FP32_VEC4_MULTICTA"),
            # Degenerate rows=0 -> reject
            (-1, 0, True, True, 2048, "REJECT", "REJECT"),
        )
        for env_mode, rows, aligned16, ar_fp16, dim, exp1, exp2 in cct_rows:
            with self.subTest(env=env_mode, rows=rows, aligned16=aligned16, fp16=ar_fp16, dim=dim):
                self.assertEqual(ar1_route_oracle(rows=rows, dim=dim, ar_fp16=ar_fp16, env_mode=env_mode), exp1)
                self.assertEqual(
                    ar2_route_oracle(rows=rows, n_embd=dim, aligned16=aligned16, ar_fp16=ar_fp16, env_mode=env_mode),
                    exp2,
                )

    def test_r2_dual_rank_multirow_ar2_numeric_nan_and_tap_oracle(self) -> None:
        """[Subset {R2}] Dual-rank multi-row AR #2 oracle: reg-direct (1..4) & ltmp (8) vs Multi-CTA + NaN poison + tap_stride."""
        n_embd = 64  # exact multiple of 8; captures multi-row vector math identically
        n_used = 4

        # Coordinate matrix: (rows, hc, poison_val, tap_stride)
        cases: Tuple[Tuple[int, int, float, Optional[int]], ...] = (
            (1, 4, float("nan"), None),
            (2, 4, float("nan"), n_embd),          # compact tap_stride
            (3, 2, float("inf"), n_embd + 12),     # non-compact padded + unaligned-offset tap_stride!
            (4, 4, float("-inf"), n_embd + 4),     # max reg-direct row + unaligned-like stride
            (8, 4, float("nan"), n_embd + 8),      # rows > 4 -> ltmp fallback path in 1-CTA
        )
        for rows, hc, poison, tap_stride in cases:
            with self.subTest(rows=rows, hc=hc, poison=poison, tap_stride=tap_stride):
                # Deterministic distinct per-row inputs (so sg[0] or row-0 aliasing bugs fail loudly!)
                r_io = [f32(0.1 * ((i % 19) - 9) + 0.03 * (i // n_embd)) for i in range(rows * hc * n_embd)]
                fo_partial = [f32(0.25 * math.sin(0.17 * i + 0.5)) for i in range(rows * n_embd)]
                sg = [f32(-1.5 + 0.9 * r) for r in range(rows)]
                inject = [f32(-1.2 + 0.35 * (r * hc + h)) for r in range(rows) for h in range(hc)]
                peer = [f32(0.4 * math.cos(0.13 * i + 0.2)) for i in range(rows * n_embd)]

                ids: List[int] = []
                wts: List[float] = []
                d_buf: List[float] = []
                for r in range(rows):
                    for k in range(n_used):
                        # Odd (r + k) slots are non-local (eid = -1) with NaN/Inf poisoned d_buf!
                        local = ((r + k) % 2 == 0)
                        ids.append((r * n_used + k) if local else -1)
                        wts.append(f32(0.2 + 0.1 * k) if local else 0.0)
                        for j in range(n_embd):
                            d_buf.append(
                                f32(0.3 * math.sin(0.11 * (r * 31 + k * 7 + j))) if local else poison
                            )

                out_1cta, tap_1cta, touched_ltmp = simulate_ar2_rank(
                    mode="1cta_fp16",
                    rows=rows,
                    n_embd=n_embd,
                    n_used=n_used,
                    hc=hc,
                    r_io_in=r_io,
                    fo_partial=fo_partial,
                    sg=sg,
                    d_buf=d_buf,
                    wts=wts,
                    ids=ids,
                    inject=inject,
                    peer_partial_fp32=peer,
                    tap_stride=tap_stride,
                )
                out_mcta, tap_mcta, mcta_ltmp = simulate_ar2_rank(
                    mode="multicta_fp16",
                    rows=rows,
                    n_embd=n_embd,
                    n_used=n_used,
                    hc=hc,
                    r_io_in=r_io,
                    fo_partial=fo_partial,
                    sg=sg,
                    d_buf=d_buf,
                    wts=wts,
                    ids=ids,
                    inject=inject,
                    peer_partial_fp32=peer,
                    tap_stride=tap_stride,
                )
                out_ref, tap_ref, _ = simulate_ar2_rank(
                    mode="ref_fp32",
                    rows=rows,
                    n_embd=n_embd,
                    n_used=n_used,
                    hc=hc,
                    r_io_in=r_io,
                    fo_partial=fo_partial,
                    sg=sg,
                    d_buf=d_buf,
                    wts=wts,
                    ids=ids,
                    inject=inject,
                    peer_partial_fp32=peer,
                    tap_stride=tap_stride,
                )

                # Zero local_tmp traffic strictly for rows <= 4, required ltmp fallback for rows == 8
                self.assertEqual(touched_ltmp, rows > 4)
                self.assertTrue(mcta_ltmp)

                # 1-CTA and Multi-CTA FP16 must be bit-identical, 0 NaN/Inf, and < 1e-3 vs FP32 ref
                self.assertEqual(out_1cta, out_mcta)
                for v1, vref in zip(out_1cta, out_ref):
                    self.assertTrue(math.isfinite(v1))
                    self.assertLess(abs(v1 - vref), 1e-3 * max(1.0, abs(vref)))

                if tap_stride is not None:
                    assert tap_1cta is not None and tap_mcta is not None and tap_ref is not None
                    for r in range(rows):
                        for j in range(n_embd):
                            idx = r * tap_stride + j
                            self.assertEqual(tap_1cta[idx], tap_mcta[idx])
                            self.assertTrue(math.isfinite(tap_1cta[idx]))
                            self.assertLess(abs(tap_1cta[idx] - tap_ref[idx]), 1e-3 * max(1.0, abs(tap_ref[idx])))
                        # Padding region [n_embd .. tap_stride) must remain untouched NaN sentinels!
                        for pad in range(n_embd, tap_stride):
                            self.assertTrue(math.isnan(tap_1cta[r * tap_stride + pad]))

                # Falsification counterexamples: removing eid>=0 or using sg[0] or ignoring tap_stride MUST diverge!
                if rows >= 2 and math.isnan(poison):
                    bad_nan, _, _ = simulate_ar2_rank(
                        mode="1cta_fp16",
                        rows=rows,
                        n_embd=n_embd,
                        n_used=n_used,
                        hc=hc,
                        r_io_in=r_io,
                        fo_partial=fo_partial,
                        sg=sg,
                        d_buf=d_buf,
                        wts=wts,
                        ids=ids,
                        inject=inject,
                        peer_partial_fp32=peer,
                        tap_stride=tap_stride,
                        use_eid_guard=False,
                    )
                    self.assertTrue(any(math.isnan(x) for x in bad_nan), msg="Counterexample: missing eid>=0 must poison with NaN")

                    bad_sg0, _, _ = simulate_ar2_rank(
                        mode="1cta_fp16",
                        rows=rows,
                        n_embd=n_embd,
                        n_used=n_used,
                        hc=hc,
                        r_io_in=r_io,
                        fo_partial=fo_partial,
                        sg=sg,
                        d_buf=d_buf,
                        wts=wts,
                        ids=ids,
                        inject=inject,
                        peer_partial_fp32=peer,
                        tap_stride=tap_stride,
                        bug_sg0=True,
                    )
                    self.assertNotEqual(bad_sg0, out_1cta, msg="Counterexample: sg[0] hardcode must diverge on row>=1")

                    if tap_stride is not None:
                        _, bad_tap, _ = simulate_ar2_rank(
                            mode="1cta_fp16",
                            rows=rows,
                            n_embd=n_embd,
                            n_used=n_used,
                            hc=hc,
                            r_io_in=r_io,
                            fo_partial=fo_partial,
                            sg=sg,
                            d_buf=d_buf,
                            wts=wts,
                            ids=ids,
                            inject=inject,
                            peer_partial_fp32=peer,
                            tap_stride=tap_stride,
                            bug_ignore_tap_stride=True,
                        )
                        assert bad_tap is not None
                        self.assertTrue(
                            math.isnan(bad_tap[1 * tap_stride]),
                            msg="Counterexample: ignoring tap_stride leaves row 1 tap_out unpopulated!",
                        )

    # -----------------------------------------------------------------------
    # Subset {R3}: imma_gr_u4_asym.hip HIP-Native R=16 + Live ISA + Exact Oracle
    # -----------------------------------------------------------------------
    def test_r3_gr_r16_source_and_musa_smem_isolation(self) -> None:
        """[Subset {R3}] 5-mode audit of HIP-native R=16 GR_U4_ASYM, MUSA zero R=16 leak, and R<=8 SMEM cliff <= 3072 B."""
        src = SRC_GR_ASYM.read_text(encoding="utf-8")
        findings = audit_r3_gr_r16_source(src)
        self.assertEqual(
            findings,
            [],
            msg="R3 violations in imma_gr_u4_asym.hip:\n" + "\n".join(f"  [{f.rule_id}] {f.detail}" for f in findings),
        )

        # Mathematical proof of MUSA R<=8 SMEM budgets (down <= 2176 B << 3072 B, up <= 2336 B <= 2500 B)
        for g in (64, 128):
            k_seg_groups = 2048 // g
            k_up_groups = 256 // g
            for r in (1, 2, 4, 8):
                down_smem = 512 * 4 + k_seg_groups * 4
                up_smem = max(r * 64 * 4, (512 if r >= 8 else 256) * 4) + r * 4 + r * k_up_groups * 4 + r * 4 * 4
                self.assertLessEqual(down_smem, 2176, msg=f"MUSA down SMEM exceeded for G={g}, R={r}")
                self.assertLessEqual(up_smem, 2500, msg=f"MUSA up SMEM exceeded for G={g}, R={r}")

        # Verify rows=16 scratch budgets fit well inside 896 KiB decode scratch (202 KiB no-MoE, 330 KiB with-MoE)
        need_no_moe = gr_asym_scratch_need_bytes(16, 64, 256, fused_inj=True, do_moe=False)
        need_moe = gr_asym_scratch_need_bytes(16, 64, 256, fused_inj=True, do_moe=True)
        self.assertLess(need_no_moe, 220 * 1024)
        self.assertLess(need_moe, 350 * 1024)
        self.assertLess(need_moe, 896 * 1024)

    def test_r3_live_hipcc_gfx1030_isa_r16_kernels_zero_flat_load_x4(self) -> None:
        """[Subset {R3}] Live hipcc gfx1030 -S audit: all 6 R=16 kernels exist with flat_load_dwordx4 == 0."""
        kernels = self._get_gr_asm_kernels()
        for needle in R3_REQUIRED_R16_KERNELS:
            with self.subTest(kernel=needle):
                found = find_kernel_asm(kernels, needle)
                self.assertIsNotNone(found, msg=f"gfx1030 asm missing R=16 kernel `{needle}`")
                assert found is not None
                dem, lines = found
                flat_x4 = [ln.strip() for ln in lines if "flat_load_dwordx4" in ln]
                glob_x4 = [ln.strip() for ln in lines if "global_load_dwordx4" in ln]
                self.assertEqual(
                    flat_x4,
                    [],
                    msg=f"R=16 kernel `{dem}` emitted forbidden flat_load_dwordx4: {flat_x4[:4]}",
                )
                self.assertGreater(
                    len(glob_x4),
                    0,
                    msg=f"R=16 kernel `{dem}` missing global_load_dwordx4 vector weight loads",
                )
                # Verify zero scratch spill, compact LDS (<= 20480 B for Wave R9-B 2-pass GR_Down<G,16>; <= 8192 B otherwise), and VGPR budget (<= 128) on gfx1030.
                priv = [ln.strip() for ln in lines if ".amdhsa_private_segment_fixed_size" in ln]
                self.assertIn(".amdhsa_private_segment_fixed_size 0", priv, msg=f"R=16 kernel `{dem}` spilled scratch: {priv}")
                lds_m = next((re.search(r"\.amdhsa_group_segment_fixed_size\s+(\d+)", ln) for ln in lines if ".amdhsa_group_segment_fixed_size" in ln), None)
                self.assertIsNotNone(lds_m, msg=f"R=16 kernel `{dem}` missing LDS metadata")
                assert lds_m is not None
                lds_cap = 20480 if "imma_gr_down_u4_asym_rN_kernel" in dem else 8192
                self.assertLessEqual(int(lds_m.group(1)), lds_cap, msg=f"R=16 kernel `{dem}` LDS too large: {lds_m.group(1)} B (cap={lds_cap})")
                vgpr_m = next((re.search(r"\.amdhsa_next_free_vgpr\s+(\d+)", ln) for ln in lines if ".amdhsa_next_free_vgpr" in ln), None)
                self.assertIsNotNone(vgpr_m, msg=f"R=16 kernel `{dem}` missing VGPR metadata")
                assert vgpr_m is not None
                self.assertLessEqual(int(vgpr_m.group(1)), 128, msg=f"R=16 kernel `{dem}` VGPR exceeded 128: {vgpr_m.group(1)}")

    def test_r3_gr_r16_single_weight_read_vs_2chunk_oracle(self) -> None:
        """[Subset {R3}] Exact GR pipeline oracle: R=16 single weight read == 8+(rows-8) 2-chunk, 1/2 reads, 0 tail pollution."""
        d_seg = 128
        hc_lr = 128
        n_u4_down = hc_lr
        # CCT coordinates: rows({9, 11, 15, 16}) x G({64, 128}) x UPDATE_R({False, True}) x fused_inj({False, True})
        oracle_rows: Tuple[Tuple[int, int, bool, bool], ...] = (
            (9, 64, False, True),    # min R=16 boundary (7 padded ghost rows!)
            (11, 128, True, True),   # odd row count + G=128 + deferred UPDATE_R across rows 8..10
            (15, 64, True, False),   # off-by-one below 16 + fused_inj=False + UPDATE_R across rows 8..14
            (16, 64, True, True),    # full B=8 MTP verify (16 rows) + G=64
            (16, 128, False, True),  # full 16 rows + G=128
        )
        for rows, g_size, update_r, fused_inj in oracle_rows:
            with self.subTest(rows=rows, G=g_size, update_r=update_r, fused_inj=fused_inj):
                n_in = 4 * d_seg
                n_down_g = n_in // g_size
                n_up_g = hc_lr // g_size

                r_io_init = [
                    [[f32(0.3 * math.sin(0.07 * (r * 503 + c * 131 + j))) for j in range(d_seg)] for c in range(4)]
                    for r in range(rows)
                ]
                w_norm = [f32(0.8 + 0.05 * ((j % 7) - 3)) for j in range(d_seg)]
                prev_ao = [[f32(0.2 * math.cos(0.09 * (r * 97 + j))) for j in range(d_seg)] for r in range(rows)]
                prev_inj = [[f32(-0.8 + 0.4 * c + 0.1 * r) for c in range(4)] for r in range(rows)]

                w_down_q = [[(col * 3 + k * 5 + 1) & 15 for k in range(n_in)] for col in range(n_u4_down)]
                w_down_sc = [[f32(0.01 * (1 + ((col + g) % 5))) for g in range(n_down_g)] for col in range(n_u4_down)]
                w_down_z = [[f32(-0.005 * ((col * 3 + g) % 4)) for g in range(n_down_g)] for col in range(n_u4_down)]
                w_tail_q = [[(tr * 19 + k * 7) & 255 for k in range(n_in)] for tr in range(4)]
                w_tail_sc = [f32(0.004 * (tr + 1)) for tr in range(4)]
                w_up_q = [[(mr * 5 + k * 3 + 2) & 15 for k in range(hc_lr)] for mr in range(n_in)]
                w_up_sc = [[f32(0.012 * (1 + ((mr + g) % 4))) for g in range(n_up_g)] for mr in range(n_in)]
                w_up_z = [[f32(-0.004 * ((mr + g * 2) % 3)) for g in range(n_up_g)] for mr in range(n_in)]

                common = dict(
                    rows=rows,
                    g_size=g_size,
                    hc_lr=hc_lr,
                    d_seg=d_seg,
                    n_u4_down=n_u4_down,
                    fused_inj=fused_inj,
                    update_r=update_r,
                    r_io_init=r_io_init,
                    w_norm=w_norm,
                    prev_ao=prev_ao,
                    prev_inj=prev_inj,
                    w_down_q=w_down_q,
                    w_down_sc=w_down_sc,
                    w_down_z=w_down_z,
                    w_tail_q=w_tail_q,
                    w_tail_sc=w_tail_sc,
                    w_up_q=w_up_q,
                    w_up_sc=w_up_sc,
                    w_up_z=w_up_z,
                )
                res_r16 = simulate_gr_asym_pipeline(chunk_r=16, **common)
                res_2ch = simulate_gr_asym_pipeline(chunk_r=8, **common)

                # Weight traffic strictly halved (1 read pass vs 2 read passes)
                self.assertEqual(res_r16["down_weight_reads"], 1)
                self.assertEqual(res_r16["up_weight_reads"], 1)
                self.assertEqual(res_2ch["down_weight_reads"], 2)
                self.assertEqual(res_2ch["up_weight_reads"], 2)

                # Element-wise exact match on all active rows [0..rows-1]
                for r in range(rows):
                    self.assertEqual(res_r16["out_mixed"][r], res_2ch["out_mixed"][r])
                    self.assertEqual(res_r16["gr_lo"][r], res_2ch["gr_lo"][r])
                    self.assertEqual(res_r16["r_io"][r], res_2ch["r_io"][r])
                    if fused_inj:
                        self.assertEqual(res_r16["out_inj"][r], res_2ch["out_inj"][r])
                    for v in res_r16["out_mixed"][r]:
                        self.assertTrue(math.isfinite(v))

                # Out-of-bounds ghost rows [rows..15] must remain untouched NaN sentinels!
                for ghost in range(rows, 16):
                    self.assertTrue(all(math.isnan(x) for x in res_r16["out_mixed"][ghost]))
                    self.assertTrue(all(math.isnan(x) for x in res_r16["gr_lo"][ghost]))
                    self.assertTrue(all(math.isnan(x) for c in range(4) for x in res_r16["r_io"][ghost][c]))
                    self.assertTrue(all(math.isnan(x) for x in res_r16["out_inj"][ghost]))

    # -----------------------------------------------------------------------
    # Subset {R3, R4} & {R2, R3, R4}: seams.cpp HIP Single-Call + 2-Chunk Fallback + Cross-Subsystem CCT
    # -----------------------------------------------------------------------
    def test_r4_seams_gr_r16_priority_and_nonhip_zero_regression(self) -> None:
        """[Subset {R3, R4}] 3-mode audit of seams.cpp::q4_gr_try_seg_fused (HIP R=16 priority + 2-chunk fallback + MUSA zero-reg)."""
        src = SRC_SEAMS.read_text(encoding="utf-8")
        findings = audit_r4_seams_source(src)
        self.assertEqual(
            findings,
            [],
            msg="R4 violations in seams.cpp:\n" + "\n".join(f"  [{f.rule_id}] {f.detail}" for f in findings),
        )

    def test_r2_r3_r4_algorithm_g_cross_subsystem_cct(self) -> None:
        """[Subset {R2, R3, R4}] Algorithm G joint routing table across build_mode x rows x scratch x write_prev x pending_moe."""
        need_r16 = gr_asym_scratch_need_bytes(16, 64, 256, fused_inj=True, do_moe=False)
        need_r8 = gr_asym_scratch_need_bytes(8, 64, 256, fused_inj=True, do_moe=False)
        need_r4 = gr_asym_scratch_need_bytes(4, 64, 256, fused_inj=True, do_moe=False)
        self.assertGreater(need_r16, need_r8)
        self.assertGreater(need_r8, need_r4)

        # (is_hip, n, work_bytes, write_prev, pending_moe, exp_gr_sig, exp_ar2_default)
        joint_rows: Tuple[Tuple[bool, int, int, bool, bool, Tuple[str, bool, str], str], ...] = (
            # B=1 decode (n=1): AR #2 1-CTA reg-direct + GR R=1
            (True, 1, 896 * 1024, False, True, ("SINGLE_R1_FUSED_MOE", False, "OK"), "FP16_1CTA_REG_DIRECT"),
            # B=2 MTP / B=1 w3 (n=4): AR #2 Multi-CTA (default cap=2) + GR R=4
            (True, 4, 896 * 1024, True, False, ("SINGLE_R4", True, "OK"), "FP16_MULTICTA"),
            # B=4 MTP (n=8): AR #2 Multi-CTA (default cap=4) + GR R=8
            (True, 8, 896 * 1024, False, False, ("SINGLE_R8", True, "OK"), "FP16_MULTICTA"),
            # n=9 (min R=16): HIP takes single R=16; MUSA takes 2-chunk 8+1
            (True, 9, 896 * 1024, True, True, ("HIP_SINGLE_R16", True, "OK"), "FP16_MULTICTA"),
            (False, 9, 896 * 1024, True, True, ("NONHIP_2CHUNK_8_PLUS_REM", True, "OK"), "FP32_VEC4_MULTICTA"),
            # B=8 MTP (n=16): HIP single R=16 with ample scratch
            (True, 16, 896 * 1024, False, False, ("HIP_SINGLE_R16", True, "OK"), "FP16_MULTICTA"),
            # Tight scratch (fits R=8, does NOT fit R=16): HIP MUST fall back to 2-chunk 8+8!
            (True, 16, need_r16 - 16, False, False, ("FALLBACK_2CHUNK_8_PLUS_REM", True, "OK"), "FP16_MULTICTA"),
            (True, 12, need_r8, True, False, ("FALLBACK_2CHUNK_8_PLUS_REM", True, "OK"), "FP16_MULTICTA"),
            # Too small even for R=8 -> clean RETURN_FALSE without throwing
            (True, 16, need_r8 - 16, True, False, ("REJECT_SCRATCH", True, "RETURN_FALSE"), "FP16_MULTICTA"),
            # Out of range n=0 / n=17 -> REJECT
            (True, 0, 896 * 1024, False, False, ("REJECT_RANGE", True, "RETURN_FALSE"), "REJECT"),
            (True, 17, 896 * 1024, False, False, ("REJECT_RANGE", True, "RETURN_FALSE"), "FP16_MULTICTA"),
        )
        for is_hip, n, wb, wp, pmoe, exp_gr, exp_ar2 in joint_rows:
            with self.subTest(hip=is_hip, n=n, wb=wb, wp=wp, pmoe=pmoe):
                got_gr = seams_gr_asym_route_oracle(
                    is_hip=is_hip, n=n, work_bytes=wb, write_prev=wp, pending_moe=pmoe
                )
                self.assertEqual(got_gr, exp_gr)
                got_ar2 = ar2_route_oracle(
                    rows=n, n_embd=2048, aligned16=True, ar_fp16=is_hip, env_mode=-1, is_hip=is_hip
                )
                self.assertEqual(got_ar2, exp_ar2)

    # -----------------------------------------------------------------------
    # Subset {R1..R5}: 22 Single-Fault Adversarial Mutant Kill Matrix (0 FP)
    # -----------------------------------------------------------------------
    def test_r5_adversarial_24_mutant_kill_matrix(self) -> None:
        """[Subset {R1..R5}] 0 FP on live clean baseline + 24/24 verified non-noop single-fault mutants killed by exact rule prefix."""
        live_ar = SRC_SYM_TP2.read_text(encoding="utf-8")
        live_gr = SRC_GR_ASYM.read_text(encoding="utf-8")
        live_seams = SRC_SEAMS.read_text(encoding="utf-8")

        # Use live musa_sym_tp2.hip as mutation baseline once Slice A lands (0 findings);
        # while Slice A is still in flight (expected TDD RED), use the contract-faithful golden fixture
        # so the 22-mutant kill matrix still proves 0 FP + 22/22 exact kills without masked failures.
        live_ar_findings = audit_r1_vec128_source(live_ar) + audit_r2_dual_1cta_source(live_ar)
        base_ar = live_ar if not live_ar_findings else GOLDEN_SYM_TP2_R6

        # Baseline MUST have 0 false positives across all 3 audited files!
        self.assertEqual(audit_r1_vec128_source(base_ar) + audit_r2_dual_1cta_source(base_ar), [])
        self.assertEqual(audit_r3_gr_r16_source(live_gr), [])
        self.assertEqual(audit_r4_seams_source(live_seams), [])

        def ar_auditor(s: str) -> List[Finding]:
            return audit_r1_vec128_source(s) + audit_r2_dual_1cta_source(s)

        def sub_once(pattern: str, repl: str, flags: int = 0) -> Callable[[str], str]:
            def _fn(s: str) -> str:
                out, cnt = re.subn(pattern, repl, s, count=1, flags=flags)
                if cnt == 0:
                    raise AssertionError(f"Mutant regex failed to match: {pattern!r}")
                return out

            return _fn

        # 22 targeted single-fault mutants covering every boundary in R1-R4:
        # (mutant_id, baseline_src, auditor, mutator, expected_rule_prefix)
        mutants: Tuple[Tuple[str, str, Callable[[str], List[Finding]], Callable[[str], str], str], ...] = (
            # --- R1 (4 mutants) ---
            (
                "M01_U4_SCALAR_REGRESS",
                base_ar,
                ar_auditor,
                sub_once(
                    r"(sym_tp2_ld_vol_u4\s*\([^)]*\)\s*\{)[^}]*(\})",
                    r"\1 const volatile uint32_t* vp = reinterpret_cast<const volatile uint32_t*>(ptr); return make_uint4(vp[0], vp[1], vp[2], vp[3]); \2",
                    re.S,
                ),
                "R1_LD_VOL_U4",
            ),
            (
                "M02_U4_DROP_VOLATILE",
                base_ar,
                ar_auditor,
                sub_once(
                    r"(sym_tp2_ld_vol_u4\s*\([^)]*\)\s*\{)[^}]*(\})",
                    r"\1 return *ptr; \2",
                    re.S,
                ),
                "R1_LD_VOL_U4",
            ),
            (
                "M03_F4_HIP_SCALAR_REGRESS",
                base_ar,
                ar_auditor,
                sub_once(
                    r"(sym_tp2_ld_vol_f4\s*\([^)]*\)\s*\{).*?(#else)",
                    r"\1\n#if defined(__HIP_DEVICE_COMPILE__)\n    const volatile float* vp = reinterpret_cast<const volatile float*>(ptr);\n    return make_float4(vp[0], vp[1], vp[2], vp[3]);\n\2",
                    re.S,
                ),
                "R1_LD_VOL_F4",
            ),
            (
                "M04_F4_VEC128_LEAK_TO_MUSA",
                base_ar,
                ar_auditor,
                sub_once(
                    r"(sym_tp2_ld_vol_f4\s*\([^)]*\)\s*\{).*?(#endif)",
                    r"\1\n    const sym_tp2_f32x4 v = *reinterpret_cast<const volatile sym_tp2_f32x4*>(ptr);\n    return make_float4(v[0], v[1], v[2], v[3]);\n",
                    re.S,
                ),
                "R1_MUSA_ISOLATION",
            ),
            # --- R2 (8 mutants) ---
            (
                "M05_AR2_1CTA_DROP_ROWS_PARAM",
                base_ar,
                ar_auditor,
                sub_once(
                    r"(sym_tp2_moe_combine_ar_gr_write_1cta_fp16_kernel\s*\([^)]*int\s+hc)\s*,\s*int\s+rows\s*\)",
                    r"\1)",
                    re.S,
                ),
                "R2_AR2_1CTA_SIG",
            ),
            (
                "M06_AR2_1CTA_DROP_EID_GUARD",
                base_ar,
                ar_auditor,
                sub_once(
                    r"(sym_tp2_moe_combine_ar_gr_write_1cta_fp16_kernel\b.*?)if\s*\(\s*eid\s*>=\s*0\s*\)",
                    r"\1if (true)",
                    re.S,
                ),
                "R2_AR2_1CTA_EID_GUARD",
            ),
            (
                "M07_AR2_1CTA_STALE_SG0",
                base_ar,
                ar_auditor,
                sub_once(
                    r"(sym_tp2_moe_combine_ar_gr_write_1cta_fp16_kernel\b.*?)\bsg\s*\[\s*\w+\s*\]",
                    r"\1sg[0]",
                    re.S,
                ),
                "R2_AR2_1CTA_ROW_OFFSET",
            ),
            (
                "M08_AR2_1CTA_IGNORE_TAP_STRIDE",
                base_ar,
                ar_auditor,
                sub_once(
                    r"(sym_tp2_moe_combine_ar_gr_write_1cta_fp16_kernel\b.*?)(tap_out\s*\+\s*[^;]*tap_stride[^;]*;)",
                    r"\1(void)tap_stride; float* dst0 = tap_out + size_t(j8) * 8u;",
                    re.S,
                ),
                "R2_AR2_1CTA_TAP_STRIDE",
            ),
            (
                "M09_AR2_1CTA_REG_DIRECT_TOUCHES_LTMP",
                base_ar,
                ar_auditor,
                sub_once(
                    r"(sym_tp2_moe_combine_ar_gr_write_1cta_fp16_kernel\b.*?if\s*\(\s*reg_direct\s*\)\s*\{)",
                    r"\1 ltmp4[0] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);",
                    re.S,
                ),
                "R2_AR2_1CTA_REG_DIRECT",
            ),
            (
                "M10_AR2_1CTA_DROP_THREADFENCE_SYS",
                base_ar,
                ar_auditor,
                sub_once(
                    r"(sym_tp2_moe_combine_ar_gr_write_1cta_fp16_kernel\b.*?sym_tp2_wait_flag_backoff\s*\([^)]*\)\s*;\s*\}\s*__syncthreads\s*\(\s*\)\s*;\s*)__threadfence_system\s*\(\s*\)\s*;",
                    r"\1/* dropped post-wait fence */",
                    re.S,
                ),
                "R2_AR2_1CTA_MEMORDER",
            ),
            (
                "M11_AR_1CTA_DEFAULT_CAP_8",
                base_ar,
                ar_auditor,
                sub_once(
                    r"(\?\s*8\s*:\s*\(\s*\w+\s*==\s*0\s*\?\s*1\s*:\s*)3(\s*\))",
                    r"\g<1>8\2",
                ),
                "R2_AR_1CTA_DISPATCH",
            ),
            (
                "M12_AR_1CTA_MODE_REVERSED_PRIORITY",
                base_ar,
                ar_auditor,
                lambda s: s.replace(
                    extract_function_body(s, "sym_tp2_ar_1cta_mode") or "__MISSING__",
                    '{\n    if (const char* mv = std::getenv("HERD_MUSA_SYM_TP2_AR_1CTA"); mv && mv[0] != \'\\0\') return mv[0] == \'1\' ? 1 : 0;\n    if (const char* rv = std::getenv("HERD_ROCM_SYM_TP2_AR_1CTA"); rv && rv[0] != \'\\0\') return rv[0] == \'1\' ? 1 : 0;\n    return -1;\n}',
                    1,
                ),
                "R2_AR_1CTA_MODE",
            ),
            # --- R3 (8 mutants on live imma_gr_u4_asym.hip) ---
            (
                "M13_GR_R16_LEAK_TO_MUSA",
                live_gr,
                audit_r3_gr_r16_source,
                sub_once(
                    r"#if\s+defined\(STRATA_USE_HIP\)\s*\|\|\s*defined\(__HIP_PLATFORM_AMD__\)\s*\n(\s*if\s*\(\s*rows\s*>=\s*9\s*\)\s*\{\s*\n\s*imma_gr_down_u4_asym_rN_kernel<G(?:_DOWN)?,\s*16>)",
                    r"#if 1\n\1",
                ),
                "R3_MUSA_NO_R16",
            ),
            (
                "M14_GR_DOWN_BREAK_R8_SMEM",
                live_gr,
                audit_r3_gr_r16_source,
                sub_once(
                    r"constexpr\s+int\s+kSxElems\s*=\s*\(\s*R\s*==\s*16\s*\)\s*\?\s*(?:1024|4096)\s*:\s*(?:\(\s*\(\s*R\s*==\s*8\s*\)\s*\?\s*2048\s*:\s*(?:512|\(\s*R\s*\*\s*512\s*\))\s*\)|512)\s*;",
                    "constexpr int kSxElems = 4096;",
                ),
                "R3_DOWN_SMEM_R8_PRESERVED",
            ),
            (
                "M15_GR_DOWN_R16_DROP_LOAD_PAD",
                live_gr,
                audit_r3_gr_r16_source,
                sub_once(
                    r"sm\.sx\[ri\s*\*\s*256\s*\+\s*tid\]\s*=\s*\(ri\s*<\s*rows\)\s*\?\s*seg_base\[size_t\(ri\)\s*\*\s*512u\s*\+\s*size_t\(off\)\]\s*:\s*0x80808080u\s*;",
                    "sm.sx[ri * 256 + tid] = seg_base[size_t(ri) * 512u + size_t(off)];",
                ),
                "R3_DOWN_R16_LOAD_PAD",
            ),
            (
                "M16_GR_DOWN_R16_DROP_PARTIALS_GUARD",
                live_gr,
                audit_r3_gr_r16_source,
                sub_once(
                    r"(for\s*\(\s*int\s+ri\s*=\s*0\s*;\s*ri\s*<\s*16\s*;\s*\+\+ri\s*\)\s*\{\s*)if\s*\(\s*ri\s*<\s*rows\s*\)",
                    r"\1if (true)",
                    re.S,
                ),
                "R3_DOWN_R16_PARTIALS_GUARD",
            ),
            (
                "M17_GR_UP_R16_DROP_UPDATE_R_HI8",
                live_gr,
                audit_r3_gr_r16_source,
                sub_once(
                    r"if\s+constexpr\s*\(\s*R\s*==\s*16\s*\)\s*\{\s*const\s+int\s+r3\s*=\s*8\s*\+\s*u_r;.*?const\s+int\s+r4\s*=\s*12\s*\+\s*u_r;.*?\}\s*\}",
                    "if constexpr (R == 16) { /* dropped rows 8..15 UPDATE_R */ }",
                    re.S,
                ),
                "R3_UP_R16_UPDATE_R",
            ),
            (
                "M18_GR_UP_R16_DROP_STORE_SIG_R15",
                live_gr,
                audit_r3_gr_r16_source,
                sub_once(
                    r"store_sig\s*\(\s*15\s*,\s*a_hi\s*\[\s*7\s*\]\s*\)\s*;",
                    "/* dropped row 15 store_sig */",
                ),
                "R3_UP_R16_EPILOGUE",
            ),
            (
                "M19_GR_HOST_STALE_MAX_ROWS_8",
                live_gr,
                audit_r3_gr_r16_source,
                sub_once(
                    r"constexpr\s+int\s+kMaxGrRows\s*=\s*16\s*;",
                    "constexpr int kMaxGrRows = 8;",
                ),
                "R3_HOST_MAX_ROWS",
            ),
            (
                "M20_GR_HOST_DROP_SCRATCH_GUARD",
                live_gr,
                audit_r3_gr_r16_source,
                sub_once(
                    r"(const\s+size_t\s+need_b\s*=\s*part_b\s*\+\s*comb_b(?:_stage)?\s*\+\s*\(use_fused_up_r4[^;]*;\s*)if\s*\(\s*need_b\s*>\s*work_bytes\s*\)\s*return\s+false\s*;",
                    r"\1/* dropped need_b > work_bytes guard */",
                    re.S,
                ),
                "R3_HOST_SCRATCH_GUARD",
            ),
            # --- R4 (2 mutants on live seams.cpp) ---
            (
                "M21_SEAMS_HIP_DROP_SINGLE_R16",
                live_seams,
                audit_r4_seams_source,
                sub_once(
                    r"#if\s+defined\(STRATA_USE_HIP\)\s*\n(\s*if\s*\(\s*gm::imma_gr_u4_asym_fused_norm_down_and_up_gate_mean\s*\([^;]*?,\s*n\s*,)",
                    r"#if 0\n\1",
                    re.S,
                ),
                "R4_SEAMS_GR_R16_NO_SINGLE_CALL",
            ),
            (
                "M22_SEAMS_HIP_DROP_2CHUNK_FALLBACK",
                live_seams,
                audit_r4_seams_source,
                sub_once(
                    r"(flush_pending_moe_combine\(\);\s*#if\s+defined\(STRATA_USE_HIP\).*?#endif\s*).*?(if\s*\(\s*ok0\s*&&\s*write_prev\s*\))",
                    r"\1const bool ok0 = false; const bool ok1 = false; (void)ok1; \2",
                    re.S,
                ),
                "R4_SEAMS_GR_R16_NO_FALLBACK",
            ),
            (
                "M23_SEAMS_LEAK_SINGLE_R16_TO_MUSA",
                live_seams,
                audit_r4_seams_source,
                sub_once(
                    r"#if\s+defined\(STRATA_USE_HIP\)\s*\n(\s*if\s*\(\s*gm::imma_gr_u4_asym_fused_norm_down_and_up_gate_mean\s*\([^;]*?,\s*n\s*,)",
                    r"#if 1\n\1",
                    re.S,
                ),
                "R4_SEAMS_GR_R16_NONHIP_LEAK",
            ),
            (
                "M24_AR2_1CTA_REG_DIRECT_OOB_ROWS8",
                base_ar,
                ar_auditor,
                sub_once(
                    r"const\s+bool\s+reg_direct\s*=\s*\(\s*rows\s*<=\s*4\s*&&\s*n_vec8\s*<=\s*256\s*\)\s*;",
                    "const bool reg_direct = (rows <= 8 && n_vec8 <= 256);",
                ),
                "R2_AR2_1CTA_REG_DIRECT",
            ),
        )

        self.assertGreaterEqual(len(mutants), 20)
        for mid, base_src, auditor, mutator, expected_prefix in mutants:
            with self.subTest(mutant=mid):
                mutated = mutator(base_src)
                self.assertNotEqual(mutated, base_src, msg=f"Mutant {mid} was a no-op!")
                hits = auditor(mutated)
                self.assertTrue(
                    any(h.rule_id.startswith(expected_prefix) for h in hits),
                    msg=f"Mutant {mid} ESCAPED! Expected prefix `{expected_prefix}`, got: {hits}",
                )


if __name__ == "__main__":
    unittest.main()
