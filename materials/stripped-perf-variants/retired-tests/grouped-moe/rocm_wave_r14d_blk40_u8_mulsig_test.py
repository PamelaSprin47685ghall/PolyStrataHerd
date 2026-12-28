#!/usr/bin/env python3
"""
Wave R14-D Adversarial Acceptance & Regression Suite
====================================================
Target:
  - features/grouped-moe/src/imma_repack.hip (HIP-only `w.n_in == 2048 && rows in [1..32]`
    extension inside `imma_u8_dense_decode_mulsig` for blk.40 U8 QSA wo, plus dedicated
    1-CTA-per-row 256T mulsig compact kernel forwarding to `imma_u8_decode_prequant`).

Compressed Ordered Requirements (N = 5, precedence preserved):
  R1_4MODE_ISOLATION_AND_MUSA_SK4_ZERO_REGRESSION:
    - 4-mode preprocessing (`HIP_DEVICE`, `HIP_CXX_HOST`, `MUSA_DEVICE`, `MUSA_CXX_HOST`)
      strictly balanced with zero preprocessor errors.
    - Zero HIP-only 2048 mulsig kernel / 2048 branch leak into `MUSA_DEVICE` or `MUSA_CXX_HOST`.
    - MUSA `w.n_in == 4096` SK4 path (`HERD_MUSA_U8_MULSIG_SK4`, `rows <= 4`, `r1/r2/r4` kernels)
      preserved 100% verbatim without regression.
  R2_DISPATCH_GUARDS_AND_NO_RCPF:
    - Under `HIP_CXX_HOST`, `imma_u8_dense_decode_mulsig` handles `w.n_in == 2048 && rows in [1..32]`
      independently of `imma_musa_u8_mulsig_sk4_enabled()` and `rows <= 4`, enforcing all guards:
      `w.base`, `att`, `qg`, `y`, `stream`, `rows in [1..32]`, `n_pad >= 1024`, `(n_pad & 63) == 0`,
      `n_pad >= w.n_out`, 16B alignment of `(att | qg)`, `x_scratch != nullptr`, and
      `codes_b + sc_b + su_b <= x_scratch_bytes`, launching 1-CTA-per-row 256T mulsig compact kernel
      and forwarding `ImmaCompactX{..., 2048, rows}` to `imma_u8_decode_prequant(w, cx, y, stream, out_scale)`.
    - Accuracy redline: zero `__builtin_amdgcn_rcpf` / `rcpf_fast` / `__frcp_rn` / `__fdividef`
      in the 2048 mulsig device kernel (and verified absent in HIP `herd_musa_fast_math.cuh::sigmoidf_fast`).
  R3_LIVE_CPP20_256T_ASAN_UBSAN_PARITY:
    - Extracts the REAL 2048 mulsig compact kernel (`HIP_DEVICE`) and REAL `imma_u8_dense_decode_mulsig`
      host dispatcher (`HIP_CXX_HOST`) from `imma_repack.hip`, compiles with
      `g++ -std=c++20 -O2 -ffp-contract=off -pthread -fsanitize=address,undefined`, and drives
      28 table-driven Algorithm G CCT witnesses (real 256T CTA barrier + Wave32 shuffles +
      0xA5/0x5A scratch poisoning + 64B canaries + cross-call dirty SMEM reuse + end-to-end
      U8 dequant dot-product oracle + partial-failure `prequant==false` propagation).
  R4_LIVE_GFX1030_ISA_HARD_GATES:
    - Real `/opt/rocm/bin/hipcc -O3 -std=c++20 --offload-arch=gfx1030 -S --cuda-device-only` on
      `imma_repack.hip`: 2048 mulsig compact kernel MUST satisfy
      `vgpr <= 32, vgpr_spill == 0, sgpr_spill == 0, priv == 0, flat == 0, lds <= 256,
       g4_load >= 1, div_fixup >= 2, rcp_f32 <= div_fixup` (ISA-level zero-bare-rcp redline).
  R5_ADVERSARIAL_13_MUTANT_KILL_MATRIX:
    - 0 false positives on clean fixture (static R1+R2 + live 256T ASan+UBSan 28-witness CCT),
      and 13/13 single-fault mutants killed (6 static + 7 live 256T ASan+UBSan runtime).

Algorithm G Coordinates:
  build_mode(4) x w_n_in(3) x rows(9) x n_pad_shape(5) x ptr_align_null(7) x
  input_dist(5) x sk4_toggle(2) x downstream_prequant(2).
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import tempfile
import unittest
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple


REPO_ROOT = Path(__file__).resolve().parents[3]
GM_SRC = REPO_ROOT / "features" / "grouped-moe" / "src"
GM_INC = REPO_ROOT / "features" / "grouped-moe" / "include"
MUSA_COMPAT_INC = REPO_ROOT / "features" / "musa-compat" / "include"
UPSTREAM_INC = REPO_ROOT / "third_party" / "upstream" / "engine" / "include"
HIP_COMPAT_INC = UPSTREAM_INC / "strata" / "hip_compat"

SRC_REPACK = GM_SRC / "imma_repack.hip"
SRC_FAST_MATH = MUSA_COMPAT_INC / "herd_musa_fast_math.cuh"

FN_HOST = "imma_u8_dense_decode_mulsig"
FN_PREQUANT = "imma_u8_decode_prequant"

ORDERED_REQS: Tuple[str, ...] = (
    "R1_4MODE_ISOLATION_AND_MUSA_SK4_ZERO_REGRESSION",
    "R2_DISPATCH_GUARDS_AND_NO_RCPF",
    "R3_LIVE_CPP20_256T_ASAN_UBSAN_PARITY",
    "R4_LIVE_GFX1030_ISA_HARD_GATES",
    "R5_ADVERSARIAL_13_MUTANT_KILL_MATRIX",
)

MEANINGFUL_SUBSETS: Tuple[Tuple[str, ...], ...] = (
    ("R1_4MODE_ISOLATION_AND_MUSA_SK4_ZERO_REGRESSION",),
    ("R1_4MODE_ISOLATION_AND_MUSA_SK4_ZERO_REGRESSION", "R2_DISPATCH_GUARDS_AND_NO_RCPF"),
    (
        "R1_4MODE_ISOLATION_AND_MUSA_SK4_ZERO_REGRESSION",
        "R2_DISPATCH_GUARDS_AND_NO_RCPF",
        "R3_LIVE_CPP20_256T_ASAN_UBSAN_PARITY",
    ),
    (
        "R1_4MODE_ISOLATION_AND_MUSA_SK4_ZERO_REGRESSION",
        "R2_DISPATCH_GUARDS_AND_NO_RCPF",
        "R4_LIVE_GFX1030_ISA_HARD_GATES",
    ),
    ORDERED_REQS,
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
        "HERD_IMMA_REPACK_ENGINE": 1,
    },
    "MUSA_DEVICE": {
        "__MUSA_BUILD__": 1,
        "__MUSA_ARCH__": 210,
        "STRATA_ENABLE_MUSA": 1,
    },
    "MUSA_CXX_HOST": {
        "__MUSA_BUILD__": 1,
        "STRATA_ENABLE_MUSA": 1,
        "HERD_IMMA_REPACK_ENGINE": 1,
    },
}


@dataclass(frozen=True)
class Finding:
    rule: str
    detail: str


@dataclass(frozen=True)
class CctSpecRow:
    witness_id: str
    coords: Tuple[str, str, str, str, str, str, str, str]
    reqs: Tuple[str, ...]
    expected_sig: str


# Compact table-driven Algorithm G CCT specification:
# coords = (build_mode, w_n_in, rows, n_pad_shape, ptr_align_null, input_dist, sk4_toggle, prequant_rc)
CCT_SPEC_TABLE: Tuple[CctSpecRow, ...] = (
    CctSpecRow(
        "STATIC_4MODE_ISOLATION",
        ("ALL_4_MODES", "2048+4096", "1..32", "n_pad>=1024", "aligned", "any", "SK4=0|1", "n/a"),
        ("R1_4MODE_ISOLATION_AND_MUSA_SK4_ZERO_REGRESSION",),
        "pp_err=0, musa_leak=0, musa_sk4_r1_r2_r4=preserved",
    ),
    CctSpecRow(
        "STATIC_HIP_DISPATCH_AND_NO_RCPF",
        ("HIP_DEV+HOST", "2048", "1..32", "n_pad%64==0", "align16+scratch", "any", "SK4_indep", "forward"),
        ("R1_4MODE_ISOLATION_AND_MUSA_SK4_ZERO_REGRESSION", "R2_DISPATCH_GUARDS_AND_NO_RCPF"),
        "findings=0, launch=(rows,256), rcpf=0, zero_neutral=0x80808080",
    ),
    CctSpecRow(
        "POS_R1_NORMAL",
        ("HIP_LIVE_256T", "2048", "1", "2048", "aligned+slack", "normal", "SK4=1", "true"),
        ("R1_4MODE_ISOLATION_AND_MUSA_SK4_ZERO_REGRESSION", "R2_DISPATCH_GUARDS_AND_NO_RCPF", "R3_LIVE_CPP20_256T_ASAN_UBSAN_PARITY"),
        "ok=1, k2048=1(g=1,b=256), preq=1, byte_diff=0, u8_dot_ulp=0, canary=ok",
    ),
    CctSpecRow(
        "POS_R2_ZERO_OUTLIER_SK4OFF",
        ("HIP_LIVE_256T", "2048", "2", "0->n_out", "aligned+slack", "zero_negzero+outlier+subnorm", "SK4=0", "true"),
        ("R1_4MODE_ISOLATION_AND_MUSA_SK4_ZERO_REGRESSION", "R2_DISPATCH_GUARDS_AND_NO_RCPF", "R3_LIVE_CPP20_256T_ASAN_UBSAN_PARITY"),
        "ok=1, k2048=1(g=2,b=256), zero_row=0x80808080/sum=262144/dot_int=0, byte_diff=0",
    ),
    CctSpecRow(
        "POS_R7_ODD_NEG_OUTSCALE_EXACT",
        ("HIP_LIVE_256T", "2048", "7", "1999->2048", "aligned+exact", "neg_out_scale(-0.25)", "SK4=0", "true"),
        ("R1_4MODE_ISOLATION_AND_MUSA_SK4_ZERO_REGRESSION", "R2_DISPATCH_GUARDS_AND_NO_RCPF", "R3_LIVE_CPP20_256T_ASAN_UBSAN_PARITY"),
        "ok=1, k2048=1(g=7,b=256), out_scale=-0.25, byte_diff=0, canary=ok",
    ),
    CctSpecRow(
        "POS_R8_BLK40_EXTREME_GATE",
        ("HIP_LIVE_256T", "2048", "8", "2048", "aligned+slack", "extreme_qg(+-88,+-50,0)", "SK4=0", "true"),
        ("R1_4MODE_ISOLATION_AND_MUSA_SK4_ZERO_REGRESSION", "R2_DISPATCH_GUARDS_AND_NO_RCPF", "R3_LIVE_CPP20_256T_ASAN_UBSAN_PARITY"),
        "ok=1, k2048=1(g=8,b=256), qg=-88_underflow_zero_row=exact, byte_diff=0",
    ),
    CctSpecRow(
        "POS_R16_EXACT_SCRATCH",
        ("HIP_LIVE_256T", "2048", "16", "2048", "aligned+exact", "normal", "SK4=1", "true"),
        ("R1_4MODE_ISOLATION_AND_MUSA_SK4_ZERO_REGRESSION", "R2_DISPATCH_GUARDS_AND_NO_RCPF", "R3_LIVE_CPP20_256T_ASAN_UBSAN_PARITY"),
        "ok=1, k2048=1(g=16,b=256), byte_diff=0, canary=ok",
    ),
    CctSpecRow(
        "POS_R32_MAX_ROWS_OUTSCALE",
        ("HIP_LIVE_256T", "2048", "32", "1500->1536", "aligned+exact", "out_scale=0.375", "SK4=0", "true"),
        ("R1_4MODE_ISOLATION_AND_MUSA_SK4_ZERO_REGRESSION", "R2_DISPATCH_GUARDS_AND_NO_RCPF", "R3_LIVE_CPP20_256T_ASAN_UBSAN_PARITY"),
        "ok=1, k2048=1(g=32,b=256), byte_diff=0, canary=ok",
    ),
    CctSpecRow(
        "POS_MULTI_CALL_SMEM_DIRTY_REUSE",
        ("HIP_LIVE_256T", "2048", "8->4", "2048", "reused_0xA5_scratch", "1e4_then_zero_and_1e-5", "SK4=0", "true"),
        ("R1_4MODE_ISOLATION_AND_MUSA_SK4_ZERO_REGRESSION", "R2_DISPATCH_GUARDS_AND_NO_RCPF", "R3_LIVE_CPP20_256T_ASAN_UBSAN_PARITY"),
        "ok=1, dirty_smem_leak=0, byte_diff=0, canary=ok",
    ),
    CctSpecRow(
        "POS_4096_SK4_TOGGLE_PAIR",
        ("HIP_LIVE_256T", "4096", "4", "2048", "aligned+no_scratch", "normal", "SK4=1_vs_0", "n/a"),
        ("R1_4MODE_ISOLATION_AND_MUSA_SK4_ZERO_REGRESSION", "R2_DISPATCH_GUARDS_AND_NO_RCPF", "R3_LIVE_CPP20_256T_ASAN_UBSAN_PARITY"),
        "SK4=1->ok=1,sk4=1,k2048=0; SK4=0->ok=0,sk4=0",
    ),
    CctSpecRow(
        "NEG_FAIL_CLOSED_18_GUARDS",
        ("HIP_LIVE_256T", "2048|1024", "-1|0|33|8", "lt1024|mod64|lt_nout", "misalign4B|null|short1B|0", "any", "SK4=1", "true"),
        ("R1_4MODE_ISOLATION_AND_MUSA_SK4_ZERO_REGRESSION", "R2_DISPATCH_GUARDS_AND_NO_RCPF", "R3_LIVE_CPP20_256T_ASAN_UBSAN_PARITY"),
        "ok=0, k2048=0, sk4=0, preq=0, scratch_sentinel_0x5A=untouched",
    ),
    CctSpecRow(
        "NEG_PREQUANT_PARTIAL_FAIL_PROPAGATION",
        ("HIP_LIVE_256T", "2048", "4", "2048", "aligned+exact", "normal", "SK4=1", "false"),
        ("R1_4MODE_ISOLATION_AND_MUSA_SK4_ZERO_REGRESSION", "R2_DISPATCH_GUARDS_AND_NO_RCPF", "R3_LIVE_CPP20_256T_ASAN_UBSAN_PARITY"),
        "ok=0, k2048=1, preq=1 (false return strictly propagated)",
    ),
    CctSpecRow(
        "GFX1030_LIVE_ISA_GATES",
        ("HIPCC_GFX1030", "2048", "1..32", "any", "aligned", "any", "SK4_indep", "n/a"),
        ("R1_4MODE_ISOLATION_AND_MUSA_SK4_ZERO_REGRESSION", "R2_DISPATCH_GUARDS_AND_NO_RCPF", "R4_LIVE_GFX1030_ISA_HARD_GATES"),
        "vgpr<=32, spill=0, priv=0, flat=0, lds<=256, g4_load>=1, rcp<=div_fixup>=2",
    ),
    CctSpecRow(
        "ADVERSARIAL_13_MUTANT_KILL_MATRIX",
        ("ALL_4_MODES+LIVE_256T", "2048+4096", "1..33", "all", "all", "all", "SK4=0|1", "true|false"),
        ORDERED_REQS,
        "clean_fp=0, static_killed=6/6, live_256t_killed=7/7",
    ),
)


# ============================================================================
# Comment-Safe C/C++ Preprocessor & Parser Utilities
# ============================================================================

def strip_comments(src: str) -> str:
    out: List[str] = []
    i = 0
    n = len(src)
    in_str: Optional[str] = None
    while i < n:
        ch = src[i]
        if in_str is not None:
            out.append(ch)
            if ch == "\\" and i + 1 < n:
                out.append(src[i + 1])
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
        if ch == "/" and i + 1 < n and src[i + 1] == "/":
            while i < n and src[i] != "\n":
                i += 1
            continue
        if ch == "/" and i + 1 < n and src[i + 1] == "*":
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
    s = re.sub(r"//.*$", "", expr)
    s = re.sub(r"/\*.*?\*/", "", s).strip()

    def _sub_defined(m: re.Match[str]) -> str:
        name = m.group(1) or m.group(2)
        return "1" if name in macros else "0"

    s = re.sub(r"\bdefined\s*\(\s*([A-Za-z_]\w*)\s*\)|\bdefined\s+([A-Za-z_]\w*)", _sub_defined, s)
    s = re.sub(r"\b([A-Za-z_]\w*)\b", lambda m: str(macros.get(m.group(1), 0)), s)
    s = s.replace("&&", " and ").replace("||", " or ")
    s = re.sub(r"!(?!=)", " not ", s)
    s = re.sub(r"\b(\d+)[uUlL]+\b", r"\1", s)
    try:
        return 1 if bool(eval(s, {"__builtins__": {}}, {})) else 0
    except Exception:
        return 0


def preprocess_source(src: str, macros: Dict[str, int]) -> Tuple[str, List[str]]:
    raw_lines = src.splitlines()
    lines: List[str] = []
    i = 0
    while i < len(raw_lines):
        ln = raw_lines[i]
        if ln.lstrip().startswith("#"):
            while ln.endswith("\\") and i + 1 < len(raw_lines):
                ln = ln[:-1] + raw_lines[i + 1]
                i += 1
        lines.append(ln)
        i += 1

    out: List[str] = []
    errors: List[str] = []
    stack: List[Tuple[bool, bool, bool, bool]] = []

    def is_active() -> bool:
        return stack[-1][2] if stack else True

    for lno, line in enumerate(lines, 1):
        stripped = line.lstrip()
        if not stripped.startswith("#"):
            if is_active():
                out.append(line)
            continue
        m = re.match(r"^#\s*([A-Za-z_]\w*)(.*)$", stripped)
        if not m:
            if is_active():
                out.append(line)
            continue
        kw, rest = m.group(1), m.group(2).strip()
        if kw == "ifdef":
            par = is_active()
            tok = rest.split()[0] if rest.split() else ""
            cond = par and (tok in macros)
            stack.append((par, cond, cond, False))
        elif kw == "ifndef":
            par = is_active()
            tok = rest.split()[0] if rest.split() else ""
            cond = par and (tok not in macros)
            stack.append((par, cond, cond, False))
        elif kw == "if":
            par = is_active()
            cond = par and bool(_eval_pp_expr(rest, macros))
            stack.append((par, cond, cond, False))
        elif kw == "elif":
            if not stack:
                errors.append(f"line {lno}: #elif without #if")
                continue
            par, taken, _, saw_else = stack.pop()
            if saw_else:
                errors.append(f"line {lno}: #elif after #else")
            cond = par and (not taken) and bool(_eval_pp_expr(rest, macros))
            stack.append((par, taken or cond, cond, saw_else))
        elif kw == "else":
            if not stack:
                errors.append(f"line {lno}: #else without #if")
                continue
            par, taken, _, saw_else = stack.pop()
            if saw_else:
                errors.append(f"line {lno}: duplicate #else")
            cond = par and (not taken)
            stack.append((par, True, cond, True))
        elif kw == "endif":
            if not stack:
                errors.append(f"line {lno}: #endif without #if")
                continue
            stack.pop()
        else:
            if is_active():
                out.append(line)
    if stack:
        errors.append(f"EOF: {len(stack)} unclosed #if block(s)")
    return "\n".join(out), errors


def find_balanced_block(src: str, open_idx: int, open_ch: str = "{", close_ch: str = "}") -> int:
    depth = 0
    in_str: Optional[str] = None
    i = open_idx
    n = len(src)
    while i < n:
        ch = src[i]
        if in_str is not None:
            if ch == "\\" and i + 1 < n:
                i += 2
                continue
            if ch == in_str:
                in_str = None
            i += 1
            continue
        if ch in ('"', "'"):
            in_str = ch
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


def extract_function_def(src: str, name: str) -> Optional[str]:
    pat = re.compile(rf"\b{re.escape(name)}\s*\(")
    for m in pat.finditer(src):
        lp = m.end() - 1
        rp = find_balanced_block(src, lp, "(", ")")
        if rp < 0:
            continue
        tail = src[rp + 1:min(len(src), rp + 120)]
        m_br = re.match(
            r"^(?:\s*(?:const|noexcept|override|final|__host__|__device__|\b\w+\s*\([^)]*\)))*\s*\{",
            tail,
        )
        if not m_br:
            continue
        line_start = src.rfind("\n", 0, m.start()) + 1
        prefix = src[line_start:m.start()].strip()
        if prefix.startswith(("if", "while", "for", "switch", "return", "else")):
            continue
        if prefix.endswith(("=", "(", ",", "&&", "||", "!", "?", ":", "->", ".")):
            continue
        hdr_start = line_start
        prev_nl = src.rfind("\n", 0, max(0, line_start - 1))
        for _ in range(4):
            if prev_nl < 0:
                break
            prev_ln = src[prev_nl + 1:hdr_start].strip()
            if prev_ln.startswith(
                ("template", "__global__", "__device__", "__host__", "static", "inline", "bool", "void", "extern")
            ):
                hdr_start = prev_nl + 1
                prev_nl = src.rfind("\n", 0, max(0, hdr_start - 1))
            else:
                break
        open_brace = rp + 1 + m_br.end() - 1
        close_brace = find_balanced_block(src, open_brace, "{", "}")
        if close_brace < 0:
            continue
        return src[hdr_start:close_brace + 1]
    return None


def find_mulsig_2048_kernel_name(hip_dev_clean: str) -> Optional[str]:
    """Identify the HIP-only 2048 mulsig compact kernel regardless of token ordering."""
    candidates = re.findall(
        r"\b(imma_\w*(?:mulsig\w*2048|2048\w*mulsig)\w*_kernel)\b",
        hip_dev_clean,
    )
    for cand in dict.fromkeys(candidates):
        fdef = extract_function_def(hip_dev_clean, cand)
        if fdef and "__global__" in fdef:
            return cand
    return None


# ============================================================================
# Static Contract Auditors (R1 & R2)
# ============================================================================

def audit_r1_isolation_and_musa_sk4(repack_src: str) -> List[Finding]:
    findings: List[Finding] = []
    views: Dict[str, str] = {}
    for mname, macros in MODES.items():
        pp, errs = preprocess_source(repack_src, macros)
        if errs:
            findings.append(Finding("R1_PP_ERROR", f"{mname}: {errs}"))
        views[mname] = strip_comments(pp)

    hip_dev = views["HIP_DEVICE"]
    musa_dev = views["MUSA_DEVICE"]
    musa_host = views["MUSA_CXX_HOST"]

    kname = find_mulsig_2048_kernel_name(hip_dev)
    if kname is None:
        findings.append(
            Finding(
                "R1_HIP_2048_KERNEL_MISSING",
                "HIP_DEVICE: missing 2048 mulsig compact kernel (e.g. imma_u8_quant_compact_mulsig_2048_kernel)",
            )
        )
    elif kname in musa_dev or kname in musa_host:
        findings.append(
            Finding("R1_MUSA_LEAK", f"{kname} leaked into MUSA_DEVICE or MUSA_CXX_HOST build")
        )

    m_host_fn = extract_function_def(musa_host, FN_HOST)
    if m_host_fn is None:
        findings.append(Finding("R1_MUSA_HOST_FN_MISSING", f"MUSA_CXX_HOST: missing {FN_HOST}"))
    else:
        if "imma_musa_u8_mulsig_sk4_enabled" not in m_host_fn:
            findings.append(
                Finding("R1_MUSA_SK4_REGRESSION", f"MUSA_CXX_HOST {FN_HOST}: missing imma_musa_u8_mulsig_sk4_enabled() guard")
            )
        if not re.search(r"w\.n_in\s*!=\s*4096", m_host_fn):
            findings.append(
                Finding("R1_MUSA_SK4_REGRESSION", f"MUSA_CXX_HOST {FN_HOST}: missing w.n_in != 4096 guard")
            )
        if not re.search(r"rows\s*>\s*4\b", m_host_fn):
            findings.append(
                Finding("R1_MUSA_SK4_REGRESSION", f"MUSA_CXX_HOST {FN_HOST}: missing rows > 4 SK4 guard")
            )
        for sk4_k in (
            "imma_u8_c64_fw512_sk4_inline_mulsig_4096_r1_kernel",
            "imma_u8_c64_fw512_sk4_inline_mulsig_4096_r2_kernel",
            "imma_u8_c64_fw512_sk4_inline_mulsig_4096_r4_kernel",
        ):
            if sk4_k not in m_host_fn:
                findings.append(
                    Finding("R1_MUSA_SK4_REGRESSION", f"MUSA_CXX_HOST {FN_HOST}: missing SK4 kernel call {sk4_k}")
                )
        if re.search(r"w\.n_in\s*==\s*2048", m_host_fn) or "mulsig_2048" in m_host_fn:
            findings.append(
                Finding("R1_MUSA_LEAK", f"MUSA_CXX_HOST {FN_HOST}: HIP-only w.n_in == 2048 branch leaked into MUSA")
            )

    return findings


def audit_r2_dispatch_guards_and_no_rcpf(
    repack_src: str, fast_math_src: Optional[str] = None
) -> List[Finding]:
    findings: List[Finding] = []
    hip_dev_pp, e_hd = preprocess_source(repack_src, MODES["HIP_DEVICE"])
    hip_host_pp, e_hh = preprocess_source(repack_src, MODES["HIP_CXX_HOST"])
    if e_hd or e_hh:
        findings.append(Finding("R2_PP_ERROR", f"hip_dev={e_hd} hip_host={e_hh}"))
    hip_dev = strip_comments(hip_dev_pp)
    hip_host = strip_comments(hip_host_pp)

    kname = find_mulsig_2048_kernel_name(hip_dev)
    if kname is None:
        findings.append(Finding("R2_KERNEL_MISSING", "HIP_DEVICE: missing 2048 mulsig compact kernel"))
    else:
        kdef = extract_function_def(hip_dev, kname) or ""
        if not re.search(r"__launch_bounds__\s*\(\s*256\b", kdef):
            findings.append(Finding("R2_KERNEL_LAUNCH_BOUNDS", f"{kname}: missing __launch_bounds__(256, ...)"))
        for bad_op in ("__builtin_amdgcn_rcpf", "rcpf_fast", "__frcp_rn", "__fdividef"):
            if bad_op in kdef:
                findings.append(
                    Finding("R2_FORBIDDEN_RCPF", f"{kname}: forbidden reciprocal approximation `{bad_op}` found")
                )
        if "0x80808080" not in kdef:
            findings.append(
                Finding("R2_KERNEL_NO_ZERO_NEUTRAL", f"{kname}: missing 0x80808080u neutral packing for row_amax == 0")
            )
        if "sigmoid" not in kdef and "expf" not in kdef:
            findings.append(
                Finding("R2_KERNEL_NO_SIGMOID", f"{kname}: missing sigmoid activation")
            )

    if fast_math_src is not None:
        fm_pp, fm_err = preprocess_source(fast_math_src, MODES["HIP_DEVICE"])
        if fm_err:
            findings.append(Finding("R2_FAST_MATH_PP_ERR", f"herd_musa_fast_math.cuh: {fm_err}"))
        else:
            fm_clean = strip_comments(fm_pp)
            for fn_chk in ("sigmoidf_fast", "rcpf_fast"):
                f_def = extract_function_def(fm_clean, fn_chk) or ""
                if "__builtin_amdgcn_rcpf" in f_def:
                    findings.append(
                        Finding("R2_FORBIDDEN_RCPF", f"HIP herd_musa_fast_math.cuh::{fn_chk} uses __builtin_amdgcn_rcpf")
                    )

    hdef = extract_function_def(hip_host, FN_HOST)
    if hdef is None:
        findings.append(Finding("R2_HOST_FN_MISSING", f"HIP_CXX_HOST: missing {FN_HOST}"))
        return findings

    m_2048 = re.search(r"w\.n_in\s*==\s*2048", hdef)
    if not m_2048:
        findings.append(Finding("R2_HOST_NO_2048_BRANCH", f"HIP_CXX_HOST {FN_HOST}: missing w.n_in == 2048 branch"))
        return findings

    m_sk4 = re.search(r"imma_musa_u8_mulsig_sk4_enabled\s*\(", hdef)
    if m_sk4 and m_sk4.start() < m_2048.start():
        findings.append(
            Finding(
                "R2_2048_BLOCKED_BY_SK4_TOGGLE",
                f"HIP_CXX_HOST {FN_HOST}: w.n_in == 2048 branch must appear BEFORE imma_musa_u8_mulsig_sk4_enabled()",
            )
        )
    m_r4 = re.search(r"rows\s*>\s*4\b", hdef)
    if m_r4 and m_r4.start() < m_2048.start():
        findings.append(
            Finding(
                "R2_2048_BLOCKED_BY_ROWS4_CAP",
                f"HIP_CXX_HOST {FN_HOST}: w.n_in == 2048 branch must appear BEFORE SK4 `rows > 4` check",
            )
        )

    if FN_PREQUANT not in hdef:
        findings.append(
            Finding("R2_HOST_MISSING_PREQUANT_FORWARD", f"HIP_CXX_HOST {FN_HOST}: missing forward to {FN_PREQUANT}")
        )
    if kname and kname not in hdef:
        findings.append(
            Finding("R2_HOST_KERNEL_NOT_LAUNCHED", f"HIP_CXX_HOST {FN_HOST}: does not launch {kname}")
        )
    if kname:
        m_l = re.search(rf"{re.escape(kname)}\s*<<<\s*([^,]+)\s*,\s*([^,>]+)", hdef)
        if not m_l:
            findings.append(Finding("R2_HOST_LAUNCH_SYNTAX", f"{FN_HOST}: could not parse launch config for {kname}"))
        else:
            grid_e = m_l.group(1).strip()
            blk_e = m_l.group(2).strip()
            if "rows" not in grid_e:
                findings.append(Finding("R2_HOST_BAD_GRID", f"{kname} grid={grid_e!r} must be 1-CTA-per-row (rows)"))
            if blk_e not in ("256", "256u", "256U"):
                findings.append(Finding("R2_HOST_BAD_BLOCK", f"{kname} block={blk_e!r} must be 256"))

    pre_sk4 = hdef[:m_sk4.start()] if (m_sk4 and m_sk4.start() > m_2048.start()) else hdef
    if "x_scratch_bytes" not in pre_sk4 or "x_scratch" not in pre_sk4:
        findings.append(
            Finding("R2_HOST_MISSING_SCRATCH_GUARD", f"{FN_HOST}: 2048 branch missing x_scratch / x_scratch_bytes guard")
        )
    if not re.search(r"&\s*(?:15u?|0x[fF]u?)\b", pre_sk4):
        findings.append(
            Finding("R2_HOST_MISSING_ALIGN16_GUARD", f"{FN_HOST}: 2048 branch missing 16B alignment guard on att/qg")
        )
    if not re.search(r"rows\s*>\s*32\b", pre_sk4):
        findings.append(
            Finding("R2_HOST_MISSING_ROWS32_GUARD", f"{FN_HOST}: 2048 branch missing rows <= 32 upper bound")
        )

    return findings


# ============================================================================
# Live C++20 256T ASan+UBSan Table-Driven CCT Harness (R3 & R5)
# ============================================================================

def _rewrite_launches_for_sim(host_def: str, kname_2048: str) -> str:
    out = host_def
    pat_2048 = re.compile(rf"\b{re.escape(kname_2048)}\s*<<<(.*?)>>>\s*\(", re.S)
    m = pat_2048.search(out)
    if m:
        cfg_parts = [p.strip() for p in m.group(1).split(",")]
        grid_e = cfg_parts[0] if len(cfg_parts) >= 1 else "1u"
        blk_e = cfg_parts[1] if len(cfg_parts) >= 2 else "256u"
        lp = m.end() - 1
        rp = find_balanced_block(out, lp, "(", ")")
        if rp > lp:
            args = out[lp + 1:rp]
            repl = (
                f"sim_launch_1d(unsigned({grid_e}), unsigned({blk_e}), [&]() {{\n"
                f"    {kname_2048}({args});\n"
                f"}})"
            )
            out = out[:m.start()] + repl + out[rp + 1:]

    for sk4_k in (
        "imma_u8_c64_fw512_sk4_inline_mulsig_4096_r1_kernel",
        "imma_u8_c64_fw512_sk4_inline_mulsig_4096_r2_kernel",
        "imma_u8_c64_fw512_sk4_inline_mulsig_4096_r4_kernel",
    ):
        pat_sk4 = re.compile(rf"\b{sk4_k}\s*<<<(.*?)>>>\s*\(", re.S)
        while True:
            ms = pat_sk4.search(out)
            if not ms:
                break
            lp = ms.end() - 1
            rp = find_balanced_block(out, lp, "(", ")")
            if rp <= lp:
                break
            out = out[:ms.start()] + "sim_record_sk4_launch()" + out[rp + 1:]
    return out


def _sanitize_device_kernel_for_cpp20(kdef: str) -> str:
    code = kdef
    code = re.sub(r"__global__\s+void\s+__launch_bounds__\s*\([^)]*\)", "static void", code)
    code = re.sub(r"__global__\s+void", "static void", code)
    code = code.replace("__restrict__", "")
    # Static shared storage intentionally persists across CTAs/calls so dirty SMEM reuse bugs surface loudly
    code = re.sub(r"\b__shared__\b", "static", code)
    code = re.sub(r"\bblockIdx\.x\b", "g_tls_bx", code)
    code = re.sub(r"\bthreadIdx\.x\b", "g_tls_tx", code)
    code = re.sub(r"\bblockDim\.x\b", "g_tls_bdx", code)
    code = re.sub(r"\bgridDim\.x\b", "g_tls_gx", code)
    return code


CPP20_256T_HARNESS_TEMPLATE = r"""
#include <algorithm>
#include <barrier>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <thread>
#include <vector>

struct alignas(16) float4 { float x, y, z, w; };
struct alignas(16) uint4 { uint32_t x, y, z, w; };
using cudaStream_t = void*;

struct ImmaU8Meta {
    const void* base = nullptr;
    int n_in = 0;
    int n_out = 0;
    size_t scales_off = 0;
    size_t wsums_off = 0;
    size_t total_bytes = 0;
    uint32_t orig_type = 0;
    int n_out_padded = 0;
};

struct ImmaCompactX {
    const uint32_t* x_u32 = nullptr;
    const float* x_scales = nullptr;
    const uint32_t* x_sums = nullptr;
    int n_in = 0;
    int rows = 0;
};

static inline size_t imma_align16(size_t n) noexcept { return (n + 15u) & ~size_t(15u); }

namespace herd::musa_math {
static inline float sigmoidf_fast(float x) noexcept {
    return 1.0f / (1.0f + std::exp(-x));
}
}

using std::max;
using std::min;
using std::fabsf;
using std::fmaxf;
using std::expf;
using std::nearbyintf;
using std::rintf;

static inline int __float2int_rn(float x) noexcept { return int(std::nearbyintf(x)); }

struct CtaSync256 {
    std::barrier<> bar{256};
    float shfl_f32[256]{};
    uint32_t shfl_u32[256]{};
    int shfl_i32[256]{};
    std::barrier<> wbar[8] = {
        std::barrier<>(32), std::barrier<>(32), std::barrier<>(32), std::barrier<>(32),
        std::barrier<>(32), std::barrier<>(32), std::barrier<>(32), std::barrier<>(32),
    };
};
static CtaSync256* g_cta = nullptr;
static thread_local unsigned g_tls_bx = 0, g_tls_tx = 0, g_tls_bdx = 256, g_tls_gx = 1;

static inline void __syncthreads() { g_cta->bar.arrive_and_wait(); }

static inline float __shfl_xor_sync(uint32_t, float v, int mask) {
    const int t = int(g_tls_tx);
    const int w = t >> 5;
    const int lane = t & 31;
    g_cta->shfl_f32[t] = v;
    g_cta->wbar[w].arrive_and_wait();
    const float r = g_cta->shfl_f32[(w << 5) | (lane ^ mask)];
    g_cta->wbar[w].arrive_and_wait();
    return r;
}
static inline uint32_t __shfl_xor_sync(uint32_t, uint32_t v, int mask) {
    const int t = int(g_tls_tx);
    const int w = t >> 5;
    const int lane = t & 31;
    g_cta->shfl_u32[t] = v;
    g_cta->wbar[w].arrive_and_wait();
    const uint32_t r = g_cta->shfl_u32[(w << 5) | (lane ^ mask)];
    g_cta->wbar[w].arrive_and_wait();
    return r;
}
static inline int __shfl_xor_sync(uint32_t, int v, int mask) {
    const int t = int(g_tls_tx);
    const int w = t >> 5;
    const int lane = t & 31;
    g_cta->shfl_i32[t] = v;
    g_cta->wbar[w].arrive_and_wait();
    const int r = g_cta->shfl_i32[(w << 5) | (lane ^ mask)];
    g_cta->wbar[w].arrive_and_wait();
    return r;
}

static inline float imma_block_max_256_shfl(float v, float* sw) {
    const int tid = int(g_tls_tx);
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 16));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 8));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 4));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
    if ((tid & 31) == 0) sw[tid >> 5] = v;
    __syncthreads();
    return fmaxf(fmaxf(fmaxf(sw[0], sw[1]), fmaxf(sw[2], sw[3])),
                 fmaxf(fmaxf(sw[4], sw[5]), fmaxf(sw[6], sw[7])));
}

static inline uint32_t imma_block_sum_u_256_shfl(uint32_t v, uint32_t* sw) {
    const int tid = int(g_tls_tx);
    v += __shfl_xor_sync(0xffffffffu, v, 16);
    v += __shfl_xor_sync(0xffffffffu, v, 8);
    v += __shfl_xor_sync(0xffffffffu, v, 4);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    if ((tid & 31) == 0) sw[tid >> 5] = v;
    __syncthreads();
    return ((sw[0] + sw[1]) + (sw[2] + sw[3])) + ((sw[4] + sw[5]) + (sw[6] + sw[7]));
}

static inline uint32_t pack4_u8_from_f4(float4 v, float inv, uint32_t& lsum) {
    int q0 = __float2int_rn(v.x * inv); q0 = max(-127, min(127, q0));
    int q1 = __float2int_rn(v.y * inv); q1 = max(-127, min(127, q1));
    int q2 = __float2int_rn(v.z * inv); q2 = max(-127, min(127, q2));
    int q3 = __float2int_rn(v.w * inv); q3 = max(-127, min(127, q3));
    const uint32_t u0 = uint32_t(q0 + 128);
    const uint32_t u1 = uint32_t(q1 + 128);
    const uint32_t u2 = uint32_t(q2 + 128);
    const uint32_t u3 = uint32_t(q3 + 128);
    lsum += u0 + u1 + u2 + u3;
    return u0 | (u1 << 8) | (u2 << 16) | (u3 << 24);
}

struct ThreadPool256 {
    std::barrier<> start_bar{257};
    std::barrier<> done_bar{257};
    std::vector<std::thread> workers;
    std::function<void()> cur_fn;
    unsigned cur_bx = 0, cur_gx = 1, cur_bdx = 256;
    bool stop = false;
    CtaSync256 sync;

    ThreadPool256() {
        g_cta = &sync;
        workers.reserve(256);
        for (unsigned tx = 0; tx < 256; ++tx) {
            workers.emplace_back([this, tx]() {
                while (true) {
                    start_bar.arrive_and_wait();
                    if (stop) break;
                    g_tls_tx = tx;
                    g_tls_bx = cur_bx;
                    g_tls_gx = cur_gx;
                    g_tls_bdx = cur_bdx;
                    if (tx < cur_bdx) cur_fn();
                    done_bar.arrive_and_wait();
                }
            });
        }
    }
    ~ThreadPool256() {
        stop = true;
        start_bar.arrive_and_wait();
        for (auto& th : workers) th.join();
    }
    void run_grid(unsigned grid_x, unsigned block_x, const std::function<void()>& fn) {
        cur_fn = fn;
        cur_gx = grid_x;
        cur_bdx = block_x;
        for (unsigned bx = 0; bx < grid_x; ++bx) {
            cur_bx = bx;
            start_bar.arrive_and_wait();
            done_bar.arrive_and_wait();
        }
    }
};
static ThreadPool256* g_pool = nullptr;

// Spy state for host dispatcher & partial-failure propagation verification
static bool g_sk4_enabled = true;
static bool g_preq_ret = true;
static int g_k2048_launches = 0;
static unsigned g_k2048_last_grid = 0;
static unsigned g_k2048_last_block = 0;
static int g_sk4_launches = 0;
static int g_preq_calls = 0;
static ImmaCompactX g_preq_cx{};
static float g_preq_out_scale = 0.0f;
static void* g_preq_stream = nullptr;
static float* g_preq_y = nullptr;

static inline bool imma_musa_u8_mulsig_sk4_enabled() noexcept { return g_sk4_enabled; }
static inline void sim_record_sk4_launch() noexcept { ++g_sk4_launches; }

static void sim_launch_1d(unsigned grid_x, unsigned block_x, const std::function<void()>& fn) {
    ++g_k2048_launches;
    g_k2048_last_grid = grid_x;
    g_k2048_last_block = block_x;
    g_pool->run_grid(grid_x, block_x, fn);
}

static bool imma_u8_decode_prequant(const ImmaU8Meta& w, const ImmaCompactX& cx, float* y,
                                    void* stream, float out_scale) {
    (void)w;
    ++g_preq_calls;
    g_preq_cx = cx;
    g_preq_out_scale = out_scale;
    g_preq_stream = stream;
    g_preq_y = y;
    return g_preq_ret;
}

static void reset_spies(bool sk4_on, bool preq_ret = true) {
    g_sk4_enabled = sk4_on;
    g_preq_ret = preq_ret;
    g_k2048_launches = 0;
    g_k2048_last_grid = 0;
    g_k2048_last_block = 0;
    g_sk4_launches = 0;
    g_preq_calls = 0;
    g_preq_cx = ImmaCompactX{};
    g_preq_out_scale = 0.0f;
    g_preq_stream = nullptr;
    g_preq_y = nullptr;
}

// ---- Extracted REAL imma_repack.hip code ----
__EXTRACTED_CODE__
// ---- End extracted code ----

static uint32_t splitmix32(uint32_t& state) {
    uint32_t z = (state += 0x9E3779B9u);
    z = (z ^ (z >> 16)) * 0x85EBCA6Bu;
    z = (z ^ (z >> 13)) * 0xC2B2AE35u;
    return z ^ (z >> 16);
}
static float rand_sym(uint32_t& st, float amp) {
    uint32_t u = splitmix32(st);
    float f = (float(u & 0xFFFFFFu) / float(0x800000u)) - 1.0f;
    return f * amp;
}
static float* align16_f(float* p) {
    uintptr_t a = reinterpret_cast<uintptr_t>(p);
    uintptr_t rem = (16u - (a & 15u)) & 15u;
    return reinterpret_cast<float*>(a + rem);
}

enum DistMode { DIST_NORMAL = 0, DIST_ZERO_OUTLIER = 1, DIST_EXTREME_GATE = 2, DIST_HIGH_AMP = 3, DIST_TINY_AND_ZERO = 4 };

struct PosWitness {
    const char* tag;
    int rows;
    int n_out;
    int n_out_padded;
    bool sk4_on;
    float out_scale;
    int dist_mode;
    bool exact_scratch;
};

static bool verify_pos_case(const PosWitness& c) {
    const size_t att_n = size_t(c.rows) * 2048u;
    const size_t qg_n = size_t(c.rows) * 4096u;
    std::vector<float> att_buf(att_n + 32, 0.0f);
    std::vector<float> qg_buf(qg_n + 32, 0.0f);
    float* att = align16_f(att_buf.data() + 4);
    float* qg = align16_f(qg_buf.data() + 4);

    // Deterministic synthetic U8 weight row for end-to-end U8 dequant dot-product oracle
    uint32_t wrng = 0xCAFEBABEu;
    uint8_t w_u8[2048];
    uint32_t w_sum = 0u;
    for (int i = 0; i < 2048; ++i) {
        int wq = int(splitmix32(wrng) % 255u) - 127; // [-127..127]
        w_u8[i] = uint8_t(wq + 128);
        w_sum += uint32_t(w_u8[i]);
    }
    const float w_scale = 0.015625f;

    uint32_t rng = 0x12345678u + uint32_t(c.rows * 97 + c.dist_mode * 13);
    for (int r = 0; r < c.rows; ++r) {
        for (int h = 0; h < 8; ++h) {
            for (int d = 0; d < 256; ++d) {
                // Poison Q half with large garbage to catch missing +256 gate offset
                qg[size_t(r) * 4096u + size_t(h) * 512u + size_t(d)] = 37.5f - 0.3f * float(d);
                float av = rand_sym(rng, 3.0f);
                float gv = rand_sym(rng, 4.0f);
                if (c.dist_mode == DIST_ZERO_OUTLIER) {
                    if (r == 0) { av = (d & 1) ? -0.0f : 0.0f; gv = 2.0f; }
                    else if (r == 1 && h == 0 && d == 17) { av = 45.0f; gv = 12.0f; }
                    else if (r == 1 && h == 4 && d == 5) { av = -33.0f; gv = -0.2f; }
                    else if (r == 1 && h == 7 && d == 255) { av = 1e-40f; gv = 0.0f; }
                } else if (c.dist_mode == DIST_EXTREME_GATE) {
                    if (r == 0) gv = -88.0f; // sigmoid underflows -> exact 0.0f whole row!
                    else if (r == 1) gv = 50.0f;
                    else if (r == 2) gv = -50.0f;
                    else if (r == 3) gv = 88.0f;
                    else if (r == 4) gv = 0.0f;
                } else if (c.dist_mode == DIST_HIGH_AMP) {
                    av = rand_sym(rng, 10000.0f);
                    gv = 10.0f;
                } else if (c.dist_mode == DIST_TINY_AND_ZERO) {
                    if (r == 0 || r == 2) { av = 0.0f; gv = 5.0f; }
                    else { av = rand_sym(rng, 1e-5f); gv = rand_sym(rng, 2.0f); }
                }
                att[size_t(r) * 2048u + size_t(h) * 256u + size_t(d)] = av;
                qg[size_t(r) * 4096u + size_t(h) * 512u + 256u + size_t(d)] = gv;
            }
        }
    }

    const size_t codes_b = imma_align16(size_t(c.rows) * 2048u);
    const size_t sc_b = imma_align16(size_t(c.rows) * sizeof(float));
    const size_t su_b = imma_align16(size_t(c.rows) * sizeof(uint32_t));
    const size_t need_b = codes_b + sc_b + su_b;
    const size_t sc_bytes = c.exact_scratch ? need_b : (need_b + 256u);

    constexpr size_t kCanaryB = 64u;
    std::vector<uint8_t> sc_raw(kCanaryB + sc_bytes + kCanaryB + 64u, 0xCCu);
    uintptr_t base_a = reinterpret_cast<uintptr_t>(sc_raw.data() + kCanaryB);
    size_t pad_off = (16u - (base_a & 15u)) & 15u;
    uint8_t* sc_ptr = sc_raw.data() + kCanaryB + pad_off;
    std::memset(sc_ptr, 0xA5, sc_bytes);

    std::vector<uint8_t> dummy_w(4096, 0);
    std::vector<float> y(size_t(c.rows) * size_t(c.n_out), 0.0f);
    ImmaU8Meta w{};
    w.base = dummy_w.data();
    w.n_in = 2048;
    w.n_out = c.n_out;
    w.n_out_padded = c.n_out_padded;
    int fake_st = 1;

    reset_spies(c.sk4_on, true);
    const bool ok = imma_u8_dense_decode_mulsig(w, att, qg, y.data(), c.rows, &fake_st, c.out_scale, sc_ptr, sc_bytes);
    if (!ok || g_k2048_launches != 1 || g_k2048_last_grid != unsigned(c.rows) || g_k2048_last_block != 256u ||
        g_sk4_launches != 0 || g_preq_calls != 1 || g_preq_cx.n_in != 2048 || g_preq_cx.rows != c.rows ||
        g_preq_out_scale != c.out_scale || g_preq_stream != &fake_st || g_preq_y != y.data()) {
        std::fprintf(stderr,
                     "FAIL[%s]: dispatch mismatch ok=%d k2048=%d grid=%u blk=%u sk4=%d preq=%d cx=(%d,%d) sc=%.4f\n",
                     c.tag, int(ok), g_k2048_launches, g_k2048_last_grid, g_k2048_last_block,
                     g_sk4_launches, g_preq_calls, g_preq_cx.n_in, g_preq_cx.rows, g_preq_out_scale);
        return false;
    }

    for (size_t i = 0; i < kCanaryB + pad_off; ++i) {
        if (sc_raw[i] != 0xCCu) {
            std::fprintf(stderr, "FAIL[%s]: pre-canary corrupted at %zu\n", c.tag, i);
            return false;
        }
    }
    for (size_t i = kCanaryB + pad_off + sc_bytes; i < sc_raw.size(); ++i) {
        if (sc_raw[i] != 0xCCu) {
            std::fprintf(stderr, "FAIL[%s]: post-canary corrupted at %zu\n", c.tag, i);
            return false;
        }
    }

    for (int r = 0; r < c.rows; ++r) {
        float prod[2048];
        float amax = 0.0f;
        for (int h = 0; h < 8; ++h) {
            for (int d = 0; d < 256; ++d) {
                const float av = att[size_t(r) * 2048u + size_t(h) * 256u + size_t(d)];
                const float gv = qg[size_t(r) * 4096u + size_t(h) * 512u + 256u + size_t(d)];
                const float sig = 1.0f / (1.0f + std::exp(-gv));
                const float yv = av * sig;
                prod[h * 256 + d] = yv;
                amax = std::fmax(amax, std::fabs(yv));
            }
        }
        const float exp_sc = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 0.0f;
        const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        uint32_t exp_sum = 0u;
        uint32_t dot_u_got = 0u;
        int32_t dot_i_ref = 0;
        int byte_diffs = 0;
        const uint32_t* got_u32 = g_preq_cx.x_u32 + size_t(r) * 512u;
        for (int i = 0; i < 2048; ++i) {
            int exp_q = 0;
            uint32_t exp_u = 128u;
            if (amax > 0.0f) {
                exp_q = std::max(-127, std::min(127, int(std::nearbyintf(prod[i] * inv))));
                exp_u = uint32_t(exp_q + 128);
            }
            exp_sum += exp_u;
            const uint32_t got_u = (got_u32[i >> 2] >> (8 * (i & 3))) & 0xFFu;
            if (got_u != exp_u) ++byte_diffs;
            dot_u_got += uint32_t(w_u8[i]) * got_u;
            dot_i_ref += (int32_t(w_u8[i]) - 128) * int32_t(exp_q);
        }
        const float got_sc = g_preq_cx.x_scales[r];
        const uint32_t got_sum = g_preq_cx.x_sums[r];
        uint32_t exp_sc_bits = 0, got_sc_bits = 0;
        std::memcpy(&exp_sc_bits, &exp_sc, 4);
        std::memcpy(&got_sc_bits, &got_sc, 4);
        if (byte_diffs != 0 || got_sum != exp_sum || got_sc_bits != exp_sc_bits) {
            std::fprintf(stderr,
                         "FAIL[%s] row=%d: byte_diffs=%d sum=%u(exp=%u) sc=%.8g(0x%08x) exp_sc=%.8g(0x%08x)\n",
                         c.tag, r, byte_diffs, got_sum, exp_sum, got_sc, got_sc_bits, exp_sc, exp_sc_bits);
            return false;
        }
        // End-to-end U8 dequant formula parity check (matches imma_u8_decode_prequant exact integer identity)
        const int32_t dot_i_got = static_cast<int32_t>(dot_u_got - ((w_sum + got_sum) << 7) + 2048u * 16384u);
        const float y_got = float(dot_i_got) * (w_scale * got_sc * c.out_scale);
        const float y_ref = float(dot_i_ref) * (w_scale * exp_sc * c.out_scale);
        if (dot_i_got != dot_i_ref || y_got != y_ref) {
            std::fprintf(stderr, "FAIL[%s] row=%d: U8 dot oracle mismatch dot_i=%d(ref=%d) y=%.8g(ref=%.8g)\n",
                         c.tag, r, dot_i_got, dot_i_ref, y_got, y_ref);
            return false;
        }
        if (amax == 0.0f) {
            if (got_sum != 2048u * 128u || dot_i_got != 0) {
                std::fprintf(stderr, "FAIL[%s] row=%d zero-row sum=%u dot_i=%d\n", c.tag, r, got_sum, dot_i_got);
                return false;
            }
            for (int wi = 0; wi < 512; ++wi) {
                if (got_u32[wi] != 0x80808080u) {
                    std::fprintf(stderr, "FAIL[%s] row=%d zero-row word[%d]=0x%08x != 0x80808080\n",
                                 c.tag, r, wi, got_u32[wi]);
                    return false;
                }
            }
        }
    }
    return true;
}

enum NegKind {
    NK_BASE = 0, NK_ATT_MIS4, NK_QG_MIS4, NK_NULL_SCRATCH, NK_NULL_BASE,
    NK_NULL_ATT, NK_NULL_QG, NK_NULL_Y, NK_NULL_STREAM, NK_PREQ_FALSE
};

struct NegWitness {
    const char* tag;
    int n_in;
    int n_out;
    int n_out_padded;
    int rows;
    bool sk4_on;
    size_t sc_bytes_override; // SIZE_MAX = full buffer
    NegKind kind;
    int exp_k2048;
    int exp_preq;
};

int main() {
    ThreadPool256 pool;
    g_pool = &pool;

    // 1. Positive table-driven CCT witnesses (6 primary + 2-step dirty SMEM reuse = 8 runs)
    const PosWitness kPosTable[] = {
        {"POS_R1_NORMAL",                 1, 2048, 2048, true,   1.0f,   DIST_NORMAL,       false},
        {"POS_R2_ZERO_OUTLIER_SK4OFF",    2, 2048,    0, false,  1.0f,   DIST_ZERO_OUTLIER, false},
        {"POS_R7_ODD_NEG_OUTSCALE_EXACT", 7, 1999, 2048, false, -0.25f,  DIST_NORMAL,       true },
        {"POS_R8_BLK40_EXTREME_GATE",     8, 2048, 2048, false,  0.5f,   DIST_EXTREME_GATE, false},
        {"POS_R16_EXACT_SCRATCH",        16, 2048, 2048, true,   1.0f,   DIST_NORMAL,       true },
        {"POS_R32_MAX_ROWS_OUTSCALE",    32, 1500, 1536, false,  0.375f, DIST_NORMAL,       true },
        {"POS_SMEM_DIRTY_PRIME_1E4",      8, 2048, 2048, false,  1.0f,   DIST_HIGH_AMP,     false},
        {"POS_SMEM_DIRTY_REUSE_TINY",     4, 2048, 2048, false,  1.0f,   DIST_TINY_AND_ZERO,true },
    };
    for (const auto& c : kPosTable) {
        if (!verify_pos_case(c)) return 1;
    }

    // 2. Verify original w.n_in == 4096 SK4 path preserved (SK4=1 passes, SK4=0 fails closed)
    {
        std::vector<float> a4_b(4 * 4096 + 16, 0.0f), g4_b(4 * 8192 + 16, 0.0f), y4_b(4 * 2048 + 16, 0.0f);
        uint8_t dummy_w[4096]{};
        ImmaU8Meta w{};
        w.base = dummy_w; w.n_in = 4096; w.n_out = 2048; w.n_out_padded = 2048;
        int st = 1;
        reset_spies(true, true);
        if (!imma_u8_dense_decode_mulsig(w, align16_f(a4_b.data()), align16_f(g4_b.data()), y4_b.data(), 4, &st, 1.0f, nullptr, 0) ||
            g_sk4_launches != 1 || g_k2048_launches != 0 || g_preq_calls != 0) {
            std::fprintf(stderr, "FAIL[POS_4096_SK4]: sk4=%d k2048=%d preq=%d\n", g_sk4_launches, g_k2048_launches, g_preq_calls);
            return 2;
        }
    }

    // 3. Negative fail-closed & partial-failure table (19 witnesses, full 33-row legal input buffers)
    {
        constexpr size_t kMaxNegRows = 33u;
        std::vector<float> att_b(kMaxNegRows * 2048u + 32u, 0.0f);
        std::vector<float> qg_b(kMaxNegRows * 4096u + 32u, 0.0f);
        std::vector<float> y_b(kMaxNegRows * 2048u + 32u, 0.0f);
        float* att = align16_f(att_b.data() + 4);
        float* qg = align16_f(qg_b.data() + 4);
        float* y = align16_f(y_b.data() + 4);

        const size_t full_sc_bytes = imma_align16(kMaxNegRows * 2048u) +
                                     imma_align16(kMaxNegRows * sizeof(float)) +
                                     imma_align16(kMaxNegRows * sizeof(uint32_t)) + 256u;
        std::vector<uint8_t> sc_raw(full_sc_bytes + 64u, 0x5Au);
        uintptr_t sa = reinterpret_cast<uintptr_t>(sc_raw.data());
        uint8_t* sc = sc_raw.data() + ((16u - (sa & 15u)) & 15u);
        uint8_t dummy_w[4096]{};
        int st = 1;
        const size_t need_r8 = imma_align16(8u * 2048u) + imma_align16(8u * sizeof(float)) + imma_align16(8u * sizeof(uint32_t));
        const size_t kFull = ~size_t(0);

        const NegWitness kNegTable[] = {
            {"NEG_ROWS_NEG1",              2048, 2048, 2048, -1, true,  kFull,       NK_BASE,         0, 0},
            {"NEG_ROWS_0",                 2048, 2048, 2048,  0, true,  kFull,       NK_BASE,         0, 0},
            {"NEG_ROWS_33",                2048, 2048, 2048, 33, true,  kFull,       NK_BASE,         0, 0},
            {"NEG_ATT_MISALIGN_4B",        2048, 2048, 2048,  8, true,  kFull,       NK_ATT_MIS4,     0, 0},
            {"NEG_QG_MISALIGN_4B",         2048, 2048, 2048,  8, true,  kFull,       NK_QG_MIS4,      0, 0},
            {"NEG_SCRATCH_NULL",           2048, 2048, 2048,  8, true,  kFull,       NK_NULL_SCRATCH, 0, 0},
            {"NEG_SCRATCH_ZERO",           2048, 2048, 2048,  8, true,  0u,          NK_BASE,         0, 0},
            {"NEG_SCRATCH_SHORT1B",        2048, 2048, 2048,  8, true,  need_r8 - 1, NK_BASE,         0, 0},
            {"NEG_NPAD_LT_1024",           2048,  512,  512,  8, true,  kFull,       NK_BASE,         0, 0},
            {"NEG_NPAD_MOD64",             2048, 1056, 1056,  8, true,  kFull,       NK_BASE,         0, 0},
            {"NEG_NPAD_LT_NOUT",           2048, 2048, 1984,  8, true,  kFull,       NK_BASE,         0, 0},
            {"NEG_NIN_1024",               1024, 2048, 2048,  8, true,  kFull,       NK_BASE,         0, 0},
            {"NEG_NULL_BASE",              2048, 2048, 2048,  8, true,  kFull,       NK_NULL_BASE,    0, 0},
            {"NEG_NULL_ATT",               2048, 2048, 2048,  8, true,  kFull,       NK_NULL_ATT,     0, 0},
            {"NEG_NULL_QG",                2048, 2048, 2048,  8, true,  kFull,       NK_NULL_QG,      0, 0},
            {"NEG_NULL_Y",                 2048, 2048, 2048,  8, true,  kFull,       NK_NULL_Y,       0, 0},
            {"NEG_NULL_STREAM",            2048, 2048, 2048,  8, true,  kFull,       NK_NULL_STREAM,  0, 0},
            {"NEG_4096_SK4_OFF",           4096, 2048, 2048,  4, false, 0u,          NK_NULL_SCRATCH, 0, 0},
            {"NEG_PREQUANT_RETURNS_FALSE", 2048, 2048, 2048,  4, true,  kFull,       NK_PREQ_FALSE,   1, 1},
        };

        for (const auto& c : kNegTable) {
            std::memset(sc, 0x5A, full_sc_bytes);
            ImmaU8Meta w{};
            w.base = (c.kind == NK_NULL_BASE) ? nullptr : dummy_w;
            w.n_in = c.n_in;
            w.n_out = c.n_out;
            w.n_out_padded = c.n_out_padded;

            const float* pa = (c.kind == NK_NULL_ATT) ? nullptr : ((c.kind == NK_ATT_MIS4) ? (att + 1) : att);
            const float* pg = (c.kind == NK_NULL_QG)  ? nullptr : ((c.kind == NK_QG_MIS4)  ? (qg + 1)  : qg);
            float* py = (c.kind == NK_NULL_Y) ? nullptr : y;
            void* pst = (c.kind == NK_NULL_STREAM) ? nullptr : &st;
            void* psc = (c.kind == NK_NULL_SCRATCH) ? nullptr : sc;
            size_t scb = (c.sc_bytes_override == kFull) ? full_sc_bytes : c.sc_bytes_override;

            reset_spies(c.sk4_on, c.kind != NK_PREQ_FALSE);
            const bool ok = imma_u8_dense_decode_mulsig(w, pa, pg, py, c.rows, pst, 1.0f, psc, scb);
            if (ok || g_k2048_launches != c.exp_k2048 || g_sk4_launches != 0 || g_preq_calls != c.exp_preq) {
                std::fprintf(stderr, "FAIL[%s]: ok=%d k2048=%d(exp=%d) sk4=%d preq=%d(exp=%d)\n",
                             c.tag, int(ok), g_k2048_launches, c.exp_k2048, g_sk4_launches, g_preq_calls, c.exp_preq);
                return 3;
            }
            if (c.exp_k2048 == 0) {
                for (size_t i = 0; i < full_sc_bytes; ++i) {
                    if (sc[i] != 0x5Au) {
                        std::fprintf(stderr, "FAIL[%s]: fail-closed guard mutated x_scratch at byte %zu\n", c.tag, i);
                        return 3;
                    }
                }
            }
        }
    }

    std::printf("LIVE_R14D_256T_CCT_OK pos=9 neg=19 total=28\n");
    return 0;
}
"""


def run_live_cpp20_256t_cct(
    repack_src: str,
    mutate_combined: Optional[Callable[[str], str]] = None,
) -> Tuple[bool, str]:
    gxx = shutil.which("g++")
    if not gxx:
        return False, "g++ not found"

    hip_dev_pp, e_d = preprocess_source(repack_src, MODES["HIP_DEVICE"])
    hip_host_pp, e_h = preprocess_source(repack_src, MODES["HIP_CXX_HOST"])
    if e_d or e_h:
        return False, f"Preprocess errors: dev={e_d} host={e_h}"

    hip_dev = strip_comments(hip_dev_pp)
    hip_host = strip_comments(hip_host_pp)
    kname = find_mulsig_2048_kernel_name(hip_dev)
    if not kname:
        return False, "R3_EXTRACT_MISSING: 2048 mulsig compact kernel not found under HIP_DEVICE"
    kdef = extract_function_def(hip_dev, kname)
    hdef = extract_function_def(hip_host, FN_HOST)
    if not kdef or not hdef:
        return False, f"R3_EXTRACT_MISSING: kdef={bool(kdef)} hdef={bool(hdef)}"

    kcode = _sanitize_device_kernel_for_cpp20(kdef)
    hcode = _rewrite_launches_for_sim(hdef, kname)
    combined = kcode + "\n\n" + hcode + "\n"
    if mutate_combined is not None:
        combined = mutate_combined(combined)

    harness = CPP20_256T_HARNESS_TEMPLATE.replace("__EXTRACTED_CODE__", combined)
    with tempfile.TemporaryDirectory(prefix="r14d_live_") as td:
        cpp_p = Path(td) / "sim.cpp"
        bin_p = Path(td) / "sim"
        cpp_p.write_text(harness)
        cproc = subprocess.run(
            [
                gxx, "-std=c++20", "-O2", "-ffp-contract=off", "-pthread",
                "-fsanitize=address,undefined", "-fno-omit-frame-pointer",
                str(cpp_p), "-o", str(bin_p),
            ],
            capture_output=True, text=True, timeout=60,
        )
        if cproc.returncode != 0:
            return False, f"g++ compile failed:\n{cproc.stderr}"
        env = dict(os.environ)
        env.setdefault("ASAN_OPTIONS", "detect_leaks=0:halt_on_error=1")
        env.setdefault("UBSAN_OPTIONS", "halt_on_error=1:print_stacktrace=1")
        rproc = subprocess.run([str(bin_p)], env=env, capture_output=True, text=True, timeout=45)
        if rproc.returncode != 0:
            return False, f"rc={rproc.returncode} stdout={rproc.stdout!r} stderr={rproc.stderr!r}"
        return True, rproc.stdout.strip()


# ============================================================================
# Live gfx1030 ISA Hard Gates (R4)
# ============================================================================

@dataclass
class KernelIsaStats:
    name: str
    vgpr: int
    sgpr: int
    vgpr_spill: int
    sgpr_spill: int
    priv: int
    lds: int
    flat_all: int
    g4_load: int
    rcp_f32: int
    div_fixup_f32: int


def compile_gfx1030_isa(src_path: Path) -> Tuple[Dict[str, KernelIsaStats], str]:
    hipcc = Path("/opt/rocm/bin/hipcc")
    if not hipcc.exists():
        found = shutil.which("hipcc")
        if not found:
            return {}, "hipcc not found"
        hipcc = Path(found)

    with tempfile.TemporaryDirectory(prefix="r14d_isa_") as td:
        asm_p = Path(td) / "imma_repack.s"
        cmd = [
            str(hipcc), "-O3", "-std=c++20", "--offload-arch=gfx1030",
            "-DSTRATA_USE_HIP", "-D__HIP_PLATFORM_AMD__",
            f"-I{HIP_COMPAT_INC}", f"-I{GM_SRC}", f"-I{GM_INC}",
            f"-I{MUSA_COMPAT_INC}", f"-I{UPSTREAM_INC}",
            "-S", "--cuda-device-only", str(src_path), "-o", str(asm_p),
        ]
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
        if p.returncode != 0:
            return {}, f"hipcc failed rc={p.returncode}:\n{p.stderr}"
        txt = asm_p.read_text()

    meta: Dict[str, Dict[str, int]] = {}
    ym = re.search(r"amdhsa\.kernels:\s*\n(.*?)\namdhsa\.target:", txt, re.S)
    if ym:
        for blk in re.split(r"\n\s*-\s+\.", "\n" + ym.group(1))[1:]:
            blk = "." + blk
            nm = re.search(r"\.name:\s+(\S+)", blk)
            if not nm:
                continue
            def _g(k: str) -> int:
                mm = re.search(rf"\.{k}:\s+(\d+)", blk)
                return int(mm.group(1)) if mm else -1
            meta[nm.group(1)] = {
                "vgpr": _g("vgpr_count"),
                "sgpr": _g("sgpr_count"),
                "vgpr_spill": _g("vgpr_spill_count"),
                "sgpr_spill": _g("sgpr_spill_count"),
                "priv": _g("private_segment_fixed_size"),
                "lds": _g("group_segment_fixed_size"),
            }

    stats: Dict[str, KernelIsaStats] = {}
    for m in re.finditer(r"^(_Z\S+):\s*; @\1\n(.*?)(?=\n\.Lfunc_end\d+:)", txt, re.M | re.S):
        kname, body = m.group(1), m.group(2)
        if "mulsig" not in kname or "2048" not in kname:
            continue
        md = meta.get(kname)
        if not md:
            continue
        stats[kname] = KernelIsaStats(
            name=kname,
            vgpr=md["vgpr"],
            sgpr=md["sgpr"],
            vgpr_spill=md["vgpr_spill"],
            sgpr_spill=md["sgpr_spill"],
            priv=md["priv"],
            lds=md["lds"],
            flat_all=len(re.findall(r"\bflat_(?:load|store)\w*", body)),
            g4_load=len(re.findall(r"\bglobal_load_dwordx4\b", body)),
            rcp_f32=len(re.findall(r"\bv_rcp_f32\w*\b", body)),
            div_fixup_f32=len(re.findall(r"\bv_div_fixup_f32\w*\b", body)),
        )
    return stats, ""


# ============================================================================
# Clean Synthetic Fixture for Zero-FP + 13-Mutant Adversarial Matrix (R5)
# ============================================================================

CLEAN_REPACK_FIXTURE = r"""
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
__global__ void __launch_bounds__(256, 4)
imma_u8_quant_compact_mulsig_2048_kernel(const float* __restrict__ att,
                                         const float* __restrict__ qg,
                                         uint32_t* __restrict__ x_u32_out,
                                         float* __restrict__ x_scales,
                                         uint32_t* __restrict__ x_sums) {
    const int r = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    const int head = tid >> 5;
    const int lane = tid & 31;

    __shared__ float s_wmax[8];
    __shared__ uint32_t s_wsum[8];

    const float4* a4 = reinterpret_cast<const float4*>(att + size_t(r) * 2048u + size_t(head) * 256u);
    const float4* g4 = reinterpret_cast<const float4*>(qg + size_t(r) * 4096u + size_t(head) * 512u + 256u);
    const float4 av0 = a4[lane], av1 = a4[32 + lane];
    const float4 gv0 = g4[lane], gv1 = g4[32 + lane];
    auto sig = [](float v) -> float { return herd::musa_math::sigmoidf_fast(v); };
    const float4 y0 = {av0.x * sig(gv0.x), av0.y * sig(gv0.y), av0.z * sig(gv0.z), av0.w * sig(gv0.w)};
    const float4 y1 = {av1.x * sig(gv1.x), av1.y * sig(gv1.y), av1.z * sig(gv1.z), av1.w * sig(gv1.w)};
    float am = fmaxf(fmaxf(fabsf(y0.x), fabsf(y0.y)), fmaxf(fabsf(y0.z), fabsf(y0.w)));
    am = fmaxf(am, fmaxf(fmaxf(fabsf(y1.x), fabsf(y1.y)), fmaxf(fabsf(y1.z), fabsf(y1.w))));

    const float row_amax = imma_block_max_256_shfl(am, s_wmax);
    const float xsc = (row_amax > 0.0f) ? (row_amax * (1.0f / 127.0f)) : 0.0f;
    const float inv = (row_amax > 0.0f) ? (127.0f / row_amax) : 0.0f;

    uint32_t* dst = x_u32_out + size_t(r) * 512u;
    const int s0 = head * 64 + lane;
    uint32_t lsum = 0u;
    if (row_amax > 0.0f) {
        dst[s0] = pack4_u8_from_f4(y0, inv, lsum);
        dst[s0 + 32] = pack4_u8_from_f4(y1, inv, lsum);
    } else {
        dst[s0] = 0x80808080u;
        dst[s0 + 32] = 0x80808080u;
        lsum = 8u * 128u;
    }

    const uint32_t xsu = imma_block_sum_u_256_shfl(lsum, s_wsum);
    if (tid == 0) {
        x_scales[r] = xsc;
        x_sums[r] = xsu;
    }
}
#endif

static inline bool imma_musa_u8_mulsig_sk4_enabled() noexcept {
    static const bool on = [] {
        const char* v = std::getenv("HERD_MUSA_U8_MULSIG_SK4");
        return !(v && v[0] == '0');
    }();
    return on;
}

bool imma_u8_dense_decode_mulsig(const ImmaU8Meta& w, const float* att, const float* qg,
                                 float* y, int rows, void* stream, float out_scale,
                                 void* x_scratch, size_t x_scratch_bytes) {
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
    if (w.n_in == 2048) {
        if (!w.base || !att || !qg || !y || !stream || rows < 1 || rows > 32) return false;
        const int n_pad = (w.n_out_padded > 0) ? w.n_out_padded : w.n_out;
        if (n_pad < 1024 || (n_pad & 63) != 0 || n_pad < w.n_out) return false;
        if (((reinterpret_cast<uintptr_t>(att) | reinterpret_cast<uintptr_t>(qg)) & 15u) != 0u) return false;
        const size_t codes_b = imma_align16(size_t(rows) * 2048u);
        const size_t sc_b = imma_align16(size_t(rows) * sizeof(float));
        const size_t su_b = imma_align16(size_t(rows) * sizeof(uint32_t));
        if (!x_scratch || codes_b + sc_b + su_b > x_scratch_bytes) return false;
        auto* sb = static_cast<uint8_t*>(x_scratch);
        auto* xu = reinterpret_cast<uint32_t*>(sb);
        auto* xsc = reinterpret_cast<float*>(sb + codes_b);
        auto* xsu = reinterpret_cast<uint32_t*>(sb + codes_b + sc_b);
        auto st = static_cast<cudaStream_t>(stream);
        imma_u8_quant_compact_mulsig_2048_kernel<<<unsigned(rows), 256, 0, st>>>(att, qg, xu, xsc, xsu);
        ImmaCompactX cx{xu, xsc, xsu, 2048, rows};
        return imma_u8_decode_prequant(w, cx, y, stream, out_scale);
    }
#else
    (void)x_scratch;
    (void)x_scratch_bytes;
#endif
    if (!imma_musa_u8_mulsig_sk4_enabled()) return false;
    if (!w.base || !att || !qg || !y || !stream || rows < 1 || rows > 4) return false;
    const int n_pad = (w.n_out_padded > 0) ? w.n_out_padded : w.n_out;
    if (w.n_in != 4096 || n_pad < 1024 || (n_pad & 63) != 0 || n_pad < w.n_out) return false;
    if (((reinterpret_cast<uintptr_t>(att) | reinterpret_cast<uintptr_t>(qg)) & 15u) != 0u) return false;

    const auto* wb = static_cast<const uint8_t*>(w.base);
    const auto* w64 = reinterpret_cast<const uint4*>(wb);
    const auto* w_sc = reinterpret_cast<const float*>(wb + w.scales_off);
    const auto* w_su = reinterpret_cast<const uint32_t*>(wb + w.wsums_off);
    auto st = static_cast<cudaStream_t>(stream);
    if (rows == 1) {
        imma_u8_c64_fw512_sk4_inline_mulsig_4096_r1_kernel<<<unsigned(n_pad / 32), 512, 0, st>>>(
            w64, w_sc, w_su, att, qg, y, w.n_out, out_scale);
    } else if (rows == 2) {
        imma_u8_c64_fw512_sk4_inline_mulsig_4096_r2_kernel<<<unsigned(n_pad / 32), 512, 0, st>>>(
            w64, w_sc, w_su, att, qg, y, w.n_out, rows, out_scale);
    } else {
        imma_u8_c64_fw512_sk4_inline_mulsig_4096_r4_kernel<<<unsigned(n_pad / 32), 512, 0, st>>>(
            w64, w_sc, w_su, att, qg, y, w.n_out, rows, out_scale);
    }
    return true;
}
"""


# ============================================================================
# Unit Test Suite
# ============================================================================

class TestWaveR14DBlk40U8Mulsig(unittest.TestCase):
    def test_00_cct_table_completeness_and_distinct_witnesses(self) -> None:
        """Verify Algorithm G CCT table covers every meaningful ordered subset with distinct witnesses."""
        ids = [r.witness_id for r in CCT_SPEC_TABLE]
        self.assertEqual(len(ids), len(set(ids)), "Duplicate witness_id in CCT_SPEC_TABLE")
        coords = [r.coords for r in CCT_SPEC_TABLE]
        self.assertEqual(len(coords), len(set(coords)), "Duplicate Algorithm G coordinates in CCT_SPEC_TABLE")
        covered = {r.reqs for r in CCT_SPEC_TABLE}
        for sub in MEANINGFUL_SUBSETS:
            self.assertIn(sub, covered, f"Meaningful requirement subset missing from CCT_SPEC_TABLE: {sub}")

    def test_01_r1_4mode_isolation_and_musa_sk4_zero_regression(self) -> None:
        """{R1}: 4-mode preprocess balance, zero MUSA leak, and MUSA 4096 SK4 zero regression."""
        src = SRC_REPACK.read_text()
        findings = audit_r1_isolation_and_musa_sk4(src)
        self.assertEqual(findings, [], f"R1 violations: {findings}")

    def test_02_r2_dispatch_guards_and_no_rcpf(self) -> None:
        """{R1, R2}: HIP 2048 dispatch guards, prequant forward, SK4 independence, and zero rcpf."""
        src = SRC_REPACK.read_text()
        fm_src = SRC_FAST_MATH.read_text() if SRC_FAST_MATH.exists() else None
        findings = audit_r2_dispatch_guards_and_no_rcpf(src, fm_src)
        self.assertEqual(findings, [], f"R2 violations: {findings}")

    def test_03_r3_live_cpp20_256t_asan_ubsan_parity(self) -> None:
        """{R1, R2, R3}: Live 256T ASan+UBSan execution across 28 table-driven Algorithm G witnesses."""
        src = SRC_REPACK.read_text()
        ok, out = run_live_cpp20_256t_cct(src)
        self.assertTrue(ok, f"R3 live 256T CCT failed:\n{out}")
        self.assertIn("LIVE_R14D_256T_CCT_OK pos=9 neg=19 total=28", out)

    def test_04_r4_live_gfx1030_isa_hard_gates(self) -> None:
        """{R1, R2, R4}: Live hipcc gfx1030 ISA hard gates + hardware zero-bare-rcp redline."""
        stats, err = compile_gfx1030_isa(SRC_REPACK)
        self.assertEqual(err, "", f"R4 hipcc compile failed: {err}")
        self.assertTrue(stats, "R4: no 2048 mulsig kernel found in gfx1030 ISA output!")
        for kname, st in stats.items():
            self.assertLessEqual(st.vgpr, 32, f"{kname}: vgpr={st.vgpr} > 32")
            self.assertEqual(st.vgpr_spill, 0, f"{kname}: vgpr_spill={st.vgpr_spill} != 0")
            self.assertEqual(st.sgpr_spill, 0, f"{kname}: sgpr_spill={st.sgpr_spill} != 0")
            self.assertEqual(st.priv, 0, f"{kname}: priv={st.priv} != 0")
            self.assertEqual(st.flat_all, 0, f"{kname}: flat_all={st.flat_all} != 0")
            self.assertLessEqual(st.lds, 256, f"{kname}: lds={st.lds} > 256")
            self.assertGreaterEqual(st.g4_load, 1, f"{kname}: expected >=1 global_load_dwordx4")
            self.assertGreaterEqual(
                st.div_fixup_f32, 2,
                f"{kname}: expected >=2 IEEE v_div_fixup_f32 (sigmoid + inv), got {st.div_fixup_f32}",
            )
            self.assertLessEqual(
                st.rcp_f32, st.div_fixup_f32,
                f"{kname}: bare approximate v_rcp_f32 detected (rcp={st.rcp_f32} > fixup={st.div_fixup_f32})",
            )

    def test_05_r5_adversarial_13_mutant_kill_matrix(self) -> None:
        """{R1..R5}: 0 false positives on clean fixture + 13/13 static & live 256T mutant kills."""
        self.assertEqual(audit_r1_isolation_and_musa_sk4(CLEAN_REPACK_FIXTURE), [], "Clean fixture R1 FP!")
        self.assertEqual(audit_r2_dispatch_guards_and_no_rcpf(CLEAN_REPACK_FIXTURE), [], "Clean fixture R2 FP!")
        ok_clean, out_clean = run_live_cpp20_256t_cct(CLEAN_REPACK_FIXTURE)
        self.assertTrue(ok_clean, f"Clean fixture R3 live 256T FP:\n{out_clean}")

        static_mutants: List[Tuple[str, Callable[[str], str], str]] = [
            (
                "M01_MUSA_LEAK_2048_KERNEL",
                lambda s: s.replace(
                    "#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)",
                    "#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__) || defined(__MUSA_BUILD__)",
                    1,
                ),
                "R1_MUSA_LEAK",
            ),
            (
                "M02_MUSA_DROP_SK4_GUARD",
                lambda s: s.replace("if (!imma_musa_u8_mulsig_sk4_enabled()) return false;", "/* dropped */", 1),
                "R1_MUSA_SK4_REGRESSION",
            ),
            (
                "M03_KERNEL_FORBIDDEN_RCPF",
                lambda s: s.replace(
                    "127.0f / row_amax",
                    "127.0f * __builtin_amdgcn_rcpf(row_amax)",
                    1,
                ),
                "R2_FORBIDDEN_RCPF",
            ),
            (
                "M04_HOST_SKIP_PREQUANT_FORWARD",
                lambda s: s.replace(
                    "return imma_u8_decode_prequant(w, cx, y, stream, out_scale);",
                    "return true;",
                    1,
                ),
                "R2_HOST_MISSING_PREQUANT_FORWARD",
            ),
            (
                "M05_2048_BLOCKED_BY_SK4_TOGGLE",
                lambda s: s.replace(
                    "bool imma_u8_dense_decode_mulsig(const ImmaU8Meta& w, const float* att, const float* qg,\n"
                    "                                 float* y, int rows, void* stream, float out_scale,\n"
                    "                                 void* x_scratch, size_t x_scratch_bytes) {\n"
                    "#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)",
                    "bool imma_u8_dense_decode_mulsig(const ImmaU8Meta& w, const float* att, const float* qg,\n"
                    "                                 float* y, int rows, void* stream, float out_scale,\n"
                    "                                 void* x_scratch, size_t x_scratch_bytes) {\n"
                    "    if (!imma_musa_u8_mulsig_sk4_enabled()) return false;\n"
                    "#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)",
                    1,
                ),
                "R2_2048_BLOCKED_BY_SK4_TOGGLE",
            ),
            (
                "M06_2048_BLOCKED_BY_ROWS4_CAP",
                lambda s: s.replace(
                    "bool imma_u8_dense_decode_mulsig(const ImmaU8Meta& w, const float* att, const float* qg,\n"
                    "                                 float* y, int rows, void* stream, float out_scale,\n"
                    "                                 void* x_scratch, size_t x_scratch_bytes) {\n"
                    "#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)",
                    "bool imma_u8_dense_decode_mulsig(const ImmaU8Meta& w, const float* att, const float* qg,\n"
                    "                                 float* y, int rows, void* stream, float out_scale,\n"
                    "                                 void* x_scratch, size_t x_scratch_bytes) {\n"
                    "    if (rows > 4) return false;\n"
                    "#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)",
                    1,
                ),
                "R2_2048_BLOCKED_BY_ROWS4_CAP",
            ),
        ]
        for mname, mut, exp_rule in static_mutants:
            msrc = mut(CLEAN_REPACK_FIXTURE)
            self.assertNotEqual(msrc, CLEAN_REPACK_FIXTURE, f"Mutant {mname} was a no-op!")
            res = audit_r1_isolation_and_musa_sk4(msrc) + audit_r2_dispatch_guards_and_no_rcpf(msrc)
            rules = [f.rule for f in res]
            self.assertTrue(
                any(r == exp_rule for r in rules),
                f"Static mutant {mname} ESCAPED! expected {exp_rule!r}, got {rules}",
            )

        live_mutants: List[Tuple[str, Callable[[str], str], Tuple[str, ...]]] = [
            (
                "M07_LIVE_WRONG_QG_GATE_OFFSET",
                lambda s: s.replace("size_t(head) * 512u + 256u", "size_t(head) * 512u", 1),
                ("byte_diffs=",),
            ),
            (
                "M08_LIVE_ZERO_ROW_WRONG_XSUM",
                lambda s: s.replace("lsum = 8u * 128u;", "lsum = 0u;", 1),
                ("sum=0(exp=262144)",),
            ),
            (
                "M09_LIVE_ONLY_ZERO_SCRATCH_BYTES_CHECK",
                lambda s: s.replace("codes_b + sc_b + su_b > x_scratch_bytes", "x_scratch_bytes == 0u", 1),
                ("FAIL[NEG_SCRATCH_SHORT1B]",),
            ),
            (
                "M10_LIVE_DROP_ALIGN16_CHECK",
                lambda s: s.replace(
                    "if (((reinterpret_cast<uintptr_t>(att) | reinterpret_cast<uintptr_t>(qg)) & 15u) != 0u) return false;",
                    "/* align16 dropped */",
                    1,
                ),
                ("FAIL[NEG_ATT_MISALIGN_4B]", "misaligned address"),
            ),
            (
                "M11_LIVE_WRONG_ROW_STRIDE_DST",
                lambda s: s.replace("x_u32_out + size_t(r) * 512u", "x_u32_out + size_t(r) * 256u", 1),
                ("byte_diffs=",),
            ),
            (
                "M12_LIVE_SWALLOW_PREQUANT_FALSE",
                lambda s: s.replace(
                    "return imma_u8_decode_prequant(w, cx, y, stream, out_scale);",
                    "imma_u8_decode_prequant(w, cx, y, stream, out_scale); return true;",
                    1,
                ),
                ("FAIL[NEG_PREQUANT_RETURNS_FALSE]",),
            ),
            (
                "M13_LIVE_WRONG_SCALE_128_OFF_BY_ONE",
                lambda s: s.replace("1.0f / 127.0f", "1.0f / 128.0f", 1),
                ("exp_sc=",),
            ),
        ]
        for mname, mut, exp_substrs in live_mutants:
            ok_m, out_m = run_live_cpp20_256t_cct(CLEAN_REPACK_FIXTURE, mutate_combined=mut)
            self.assertFalse(ok_m, f"Live mutant {mname} ESCAPED 256T ASan+UBSan oracle!\n{out_m}")
            self.assertTrue(
                any(sub in out_m for sub in exp_substrs),
                f"Live mutant {mname} failed for wrong reason (expected one of {exp_substrs}):\n{out_m}",
            )


if __name__ == "__main__":
    unittest.main()
