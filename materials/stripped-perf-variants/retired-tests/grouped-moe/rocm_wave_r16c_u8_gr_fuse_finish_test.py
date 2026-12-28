#!/usr/bin/env python3
"""
Wave R16-C Adversarial Acceptance & Regression Test Suite:
  Enable HIP 128-CTA Fused finish+up (`imma_gr_finish_up_128cta_rN_kernel`) for U8 GR
  in `features/grouped-moe/src/imma_repack.hip` (0 new kernels, 100% 0-ULP, eliminates
  6x `imma_gr_finish_lo_quant_kernel` launches on `d_hc_head_` + `blk.40`).

Ordered Requirements (N = 5, strict precedence):
  R1: R1_4MODE_ENV_FAILCLOSED_AND_MUSA_ZERO_REGRESSION
      - 4-mode preprocessor balance (`HIP_DEVICE`, `HIP_CXX_HOST`, `MUSA_DEVICE`, `MUSA_CXX_HOST`).
      - Zero leakage of `HERD_ROCM_U8_GR_FUSE_FINISH` (or ROCm parse/enable helpers) into MUSA views.
      - Live g++ subprocess probe on MUSA_CXX_HOST `gr_fuse_finish`: unset -> 0 (protects S80!).
      - Live g++ subprocess 10-coord probe on HIP_CXX_HOST `HERD_ROCM_U8_GR_FUSE_FINISH`:
        unset / "" / "1" -> 1; "0" -> 0; "2" / "-1" / "01" / "1 " / "true" / "abc" -> SIGABRT
        with `HERD_ROCM_U8_GR_FUSE_FINISH` in stderr.
      - `imma_gr_fused_norm_down_and_up_gate_mean` uses `HERD_ROCM_U8_GR_FUSE_FINISH` under HIP
        to dispatch `imma_gr_finish_up_128cta_rN_kernel<8/4/2, ...>` and bypass `finish_lo_quant`.
  R2: R2_STRUCTURAL_NO_MULTICTA_RACE_AND_ZERO_RCPF
      - `imma_gr_finish_up_128cta_rN_kernel` guards global `gr_lo` and `out_inj` writes with `b16 == 0`.
      - Partial-row tail `rows < R` fills `0x80808080u` / `s_lo_sc=0` / `s_lo_su=0` cleanly.
      - Zero forbidden approximate reciprocals (`__builtin_amdgcn_rcpf`, `rcpf_fast`, `__frcp_rn`).
  R3: R3_LIVE_CPP20_256T_ASAN_UBSAN_0ULP_PARITY
      - Verbatim extracted HIP_DEVICE `imma_block_max_256_shfl`, `imma_block_sum_u_256_shfl`, and
        `imma_gr_finish_up_128cta_rN_kernel`, compiled with
        `g++ -std=c++20 -O2 -ffp-contract=off -pthread -fsanitize=address,undefined`.
      - True 256-thread CTA (`std::barrier(256)` + true Wave32 `__shfl_xor_sync`) across CCT rows
        covering `R in {2,4,8} x rows in {1,2,3,5,8} x hc_lr in {128,256} x fused_inj in {false,true}
        x UPDATE_R in {false,true} x IS_U4_UP in {false,true} x ValueRegime (normal/all_zero/extreme/
        signed_cancel/null_gr_lo) x b16 in {0,1,127}`.
      - Exact 0-ULP bit-for-bit match against independent 2-stage reference (`finish_lo_quant` +
        `up_128cta`) on `out_mixed`, `gr_lo`, `out_inj`, `r_io`, plus multi-CTA sentinel proving
        `b16 != 0` NEVER touches `gr_lo` or `out_inj`, plus tight-size allocations catching OOB writes.
  R4: R4_LIVE_GFX1030_ISA_HARD_GATES
      - Real `/opt/rocm/bin/hipcc -O3 -std=c++20 --offload-arch=gfx1030 -S --cuda-device-only`
        compiling live `imma_repack.hip`.
      - Production instantiations `<2,false,false>`, `<4,false,false>`, `<8,false,false>`, `<8,false,true>`:
        `vgpr <= 64`, `vgpr_spill == 0`, `sgpr_spill == 0`, `priv == 0`, `flat_all == 0`,
        `lds <= 2560`, `v_rcp_f32 <= v_div_fixup_f32`.
  R5: R5_ADVERSARIAL_14_MUTANT_KILL_MATRIX
      - 0 false positives on independent clean golden fixture (static + live env + live 256T ASan/UBSan).
      - 14/14 non-equivalent single-fault static & live runtime mutants killed by exact rule prefix.

Algorithm G Orthogonal Coordinate Axes:
  BuildMode(4) x EnvVal(10) x R(3: 2,4,8) x Rows(5: 1,2,3,5,8) x HcLr(2: 128,256)
  x FusedInj(2: F,T) x UpdateR(2: F,T) x IsU4Up(2: F,T) x CtaB16(3: 0,1,127)
  x ValueRegime(5: normal,all_zero,extreme_mag,signed_cancel,null_gr_lo)
"""

from __future__ import annotations

import os
import re
import shutil
import signal
import subprocess
import tempfile
import unittest
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

THIS_FILE = Path(__file__).resolve()
REPO_ROOT = THIS_FILE.parents[3]
GM_SRC = REPO_ROOT / "features" / "grouped-moe" / "src"
GM_INC = REPO_ROOT / "features" / "grouped-moe" / "include"
MUSA_COMPAT_INC = REPO_ROOT / "features" / "musa-compat" / "include"
UPSTREAM_INC = REPO_ROOT / "third_party" / "upstream" / "engine" / "include"
HIP_COMPAT_INC = UPSTREAM_INC / "strata" / "hip_compat"

IMMA_REPACK_HIP = GM_SRC / "imma_repack.hip"

ORDERED_REQS: Tuple[str, ...] = (
    "R1_4MODE_ENV_FAILCLOSED_AND_MUSA_ZERO_REGRESSION",
    "R2_STRUCTURAL_NO_MULTICTA_RACE_AND_ZERO_RCPF",
    "R3_LIVE_CPP20_256T_ASAN_UBSAN_0ULP_PARITY",
    "R4_LIVE_GFX1030_ISA_HARD_GATES",
    "R5_ADVERSARIAL_14_MUTANT_KILL_MATRIX",
)

BUILD_MODES: Dict[str, Dict[str, int]] = {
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
    cid: str
    subset: Tuple[str, ...]
    coords: str
    expected_signature: str


CCT_SPEC_TABLE: Tuple[CctSpecRow, ...] = (
    CctSpecRow(
        cid="CCT_01_R1_4MODE_ENV_AND_MUSA_GUARD",
        subset=("R1_4MODE_ENV_FAILCLOSED_AND_MUSA_ZERO_REGRESSION",),
        coords="BuildMode={HIP_DEV,HIP_HOST,MUSA_DEV,MUSA_HOST} x Env={unset,'',1,0,2,-1,01,'1 ',true,abc}",
        expected_signature="4-mode balanced, 0 MUSA leak, MUSA default=0, HIP default=1, 6 invalid -> SIGABRT",
    ),
    CctSpecRow(
        cid="CCT_02_R1R2_STRUCTURAL_AND_RACE_GUARDS",
        subset=(
            "R1_4MODE_ENV_FAILCLOSED_AND_MUSA_ZERO_REGRESSION",
            "R2_STRUCTURAL_NO_MULTICTA_RACE_AND_ZERO_RCPF",
        ),
        coords="CtaB16={0,1,127} x TailFill(rows<R) x NoApproxRcp",
        expected_signature="b16==0 guards gr_lo/out_inj, rows<R fills 0x80808080u/0/0, 0 forbidden rcp",
    ),
    CctSpecRow(
        cid="CCT_03_R1R2R3_LIVE_256T_ASAN_0ULP_MATRIX",
        subset=(
            "R1_4MODE_ENV_FAILCLOSED_AND_MUSA_ZERO_REGRESSION",
            "R2_STRUCTURAL_NO_MULTICTA_RACE_AND_ZERO_RCPF",
            "R3_LIVE_CPP20_256T_ASAN_UBSAN_0ULP_PARITY",
        ),
        coords="12 distinct witnesses spanning R={2,4,8} x rows={1,2,3,5,8} x hc_lr={128,256} x inj/upd/u4/zero/allneg/singlezero/b16!=0",
        expected_signature="0-ULP bit-exact vs 2-stage ref + b16!=0 sentinel untouched + 0 ASan/UBSan",
    ),
    CctSpecRow(
        cid="CCT_04_R1R2R4_LIVE_GFX1030_ISA_GATES",
        subset=(
            "R1_4MODE_ENV_FAILCLOSED_AND_MUSA_ZERO_REGRESSION",
            "R2_STRUCTURAL_NO_MULTICTA_RACE_AND_ZERO_RCPF",
            "R4_LIVE_GFX1030_ISA_HARD_GATES",
        ),
        coords="hipcc gfx1030: all 6 U8 imma_gr_finish_up_128cta_rN_kernel<{2,4,8},false,{false,true}>",
        expected_signature="vgpr<=64, spill=0/0, priv=0, flat_all=0, s_trap=0, lds<=2560, v_rcp<=v_div_fixup",
    ),
    CctSpecRow(
        cid="CCT_05_R1_TO_R5_14_MUTANT_KILL_MATRIX",
        subset=ORDERED_REQS,
        coords="Clean golden (0 FP) + 14 non-equivalent single-fault static & live runtime mutants",
        expected_signature="0 golden FP, 14/14 mutants killed by exact rule prefix",
    ),
)

# ---------------------------------------------------------------------------
# Lightweight C/C++ preprocessor evaluator & AST/brace extractors
# ---------------------------------------------------------------------------

def _eval_pp_expr(expr: str, defs: Dict[str, int]) -> bool:
    s = re.sub(r"//.*", "", expr)
    s = re.sub(r"/\*.*?\*/", "", s).strip()

    def repl_defined(m: re.Match[str]) -> str:
        name = m.group(1) or m.group(2)
        return "1" if name in defs else "0"

    s = re.sub(r"\bdefined\s*\(\s*([A-Za-z_]\w*)\s*\)|\bdefined\s+([A-Za-z_]\w*)", repl_defined, s)
    s = re.sub(r"\b([A-Za-z_]\w*)\b", lambda m: str(defs.get(m.group(1), 0)), s)
    s = s.replace("&&", " and ").replace("||", " or ")
    s = re.sub(r"!(?!=)", " not ", s)
    try:
        return bool(eval(s, {"__builtins__": {}}, {}))
    except Exception:
        return False


def preprocess_source(src: str, defs: Dict[str, int]) -> Tuple[str, List[str]]:
    out: List[str] = []
    errors: List[str] = []
    # Stack entries: (parent_active, branch_taken, cur_active, line_no)
    stack: List[List[object]] = []
    lines = src.splitlines()
    i = 0
    while i < len(lines):
        ln = i + 1
        line = lines[i]
        while line.rstrip().endswith("\\") and i + 1 < len(lines):
            line = line.rstrip()[:-1] + " " + lines[i + 1].lstrip()
            i += 1
        stripped = line.lstrip()
        if stripped.startswith("#"):
            m = re.match(r"#\s*(ifdef|ifndef|if|elif|else|endif)\b(.*)", stripped)
            if m:
                kw, rest = m.group(1), m.group(2).strip()
                parent_active = True if not stack else bool(stack[-1][2])
                if kw == "ifdef":
                    tok = re.match(r"([A-Za-z_]\w*)", rest)
                    cond = bool(tok and tok.group(1) in defs)
                    cur = parent_active and cond
                    stack.append([parent_active, cond, cur, ln])
                elif kw == "ifndef":
                    tok = re.match(r"([A-Za-z_]\w*)", rest)
                    cond = not bool(tok and tok.group(1) in defs)
                    cur = parent_active and cond
                    stack.append([parent_active, cond, cur, ln])
                elif kw == "if":
                    cond = _eval_pp_expr(rest, defs) if parent_active else False
                    cur = parent_active and cond
                    stack.append([parent_active, cond, cur, ln])
                elif kw == "elif":
                    if not stack:
                        errors.append(f"unmatched #elif at L{ln}")
                    else:
                        p_act, taken, _, _ = stack[-1]
                        if p_act and not taken:
                            cond = _eval_pp_expr(rest, defs)
                            stack[-1][1] = cond
                            stack[-1][2] = cond
                        else:
                            stack[-1][2] = False
                elif kw == "else":
                    if not stack:
                        errors.append(f"unmatched #else at L{ln}")
                    else:
                        p_act, taken, _, _ = stack[-1]
                        stack[-1][2] = bool(p_act and not taken)
                        stack[-1][1] = True
                elif kw == "endif":
                    if not stack:
                        errors.append(f"unmatched #endif at L{ln}")
                    else:
                        stack.pop()
                out.append("")
                i += 1
                continue
        if not stack or bool(stack[-1][2]):
            out.append(line)
        else:
            out.append("")
        i += 1
    for entry in stack:
        errors.append(f"unclosed #if starting at L{entry[3]}")
    return "\n".join(out), errors


def strip_comments_and_strings(src: str, keep_strings: bool = True) -> str:
    res: List[str] = []
    i, n = 0, len(src)
    while i < n:
        c = src[i]
        if c == "/" and i + 1 < n and src[i + 1] == "/":
            while i < n and src[i] != "\n":
                res.append(" ")
                i += 1
        elif c == "/" and i + 1 < n and src[i + 1] == "*":
            res.append("  ")
            i += 2
            while i < n and not (src[i] == "*" and i + 1 < n and src[i + 1] == "/"):
                res.append("\n" if src[i] == "\n" else " ")
                i += 1
            if i < n:
                res.append("  ")
                i += 2
        elif c in ('"', "'"):
            q = c
            res.append(c if keep_strings else " ")
            i += 1
            while i < n:
                ch = src[i]
                if ch == "\\" and i + 1 < n:
                    res.append((ch + src[i + 1]) if keep_strings else "  ")
                    i += 2
                    continue
                if ch == q:
                    res.append(ch if keep_strings else " ")
                    i += 1
                    break
                res.append(ch if keep_strings else ("\n" if ch == "\n" else " "))
                i += 1
        else:
            res.append(c)
            i += 1
    return "".join(res)


def _find_matching_brace(code: str, open_idx: int) -> int:
    depth = 0
    for idx in range(open_idx, len(code)):
        ch = code[idx]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return idx
    return -1


def extract_function_def(src: str, fn_name: str, include_template: bool = True) -> Optional[str]:
    clean = strip_comments_and_strings(src, keep_strings=False)
    pat = re.compile(rf"\b{re.escape(fn_name)}\s*\(")
    for m in pat.finditer(clean):
        pos = m.end() - 1
        pdepth = 0
        end_paren = -1
        for k in range(pos, len(clean)):
            if clean[k] == "(":
                pdepth += 1
            elif clean[k] == ")":
                pdepth -= 1
                if pdepth == 0:
                    end_paren = k
                    break
        if end_paren < 0:
            continue
        tail = clean[end_paren + 1 :]
        tm = re.match(r"\s*(?:const\b|noexcept\b|override\b|final\b|\s)*\{", tail)
        if not tm:
            continue
        brace_open = end_paren + 1 + tm.end() - 1
        brace_close = _find_matching_brace(clean, brace_open)
        if brace_close < 0:
            continue
        line_start = src.rfind("\n", 0, m.start()) + 1
        if include_template:
            # Walk back over template / __global__ / __device__ / static / inline lines
            cur_ls = line_start
            while cur_ls > 0:
                prev_end = cur_ls - 1
                prev_start = src.rfind("\n", 0, prev_end) + 1
                prev_line = src[prev_start:prev_end].strip()
                if not prev_line or prev_line.startswith("//"):
                    break
                if re.match(
                    r"^(template\s*<|__global__|__device__|__host__|__forceinline__|static\b|inline\b|void\b|bool\b|int\b|float\b|uint\w+\b|__launch_bounds__)",
                    prev_line,
                ):
                    cur_ls = prev_start
                else:
                    break
            line_start = cur_ls
        return src[line_start : brace_close + 1]
    return None


def extract_var_init_stmt(fn_src: str, var_name: str) -> Optional[str]:
    """Extract statement `static const bool <var_name> = ...;` (including lambda body)."""
    clean = strip_comments_and_strings(fn_src, keep_strings=False)
    m = re.search(rf"\b(?:static\s+)?const\s+bool\s+{re.escape(var_name)}\s*=", clean)
    if not m:
        return None
    start = fn_src.rfind("\n", 0, m.start()) + 1
    bdepth = 0
    pdepth = 0
    for k in range(m.end(), len(clean)):
        ch = clean[k]
        if ch == "{":
            bdepth += 1
        elif ch == "}":
            bdepth -= 1
        elif ch == "(":
            pdepth += 1
        elif ch == ")":
            pdepth -= 1
        elif ch == ";" and bdepth == 0 and pdepth == 0:
            return fn_src[start : k + 1]
    return None


# ---------------------------------------------------------------------------
# R1: 4-mode preprocessing, MUSA isolation, live g++ env probes & dispatch
# ---------------------------------------------------------------------------

ROCM_ENV_NAME = "HERD_ROCM_U8_GR_FUSE_FINISH"
MUSA_ENV_NAME = "HERD_MUSA_GR_FUSE_FINISH"

ROCM_ENV_COORDS: Tuple[Tuple[str, Optional[str], str], ...] = (
    ("unset", None, "1"),
    ("empty", "", "1"),
    ("one", "1", "1"),
    ("zero", "0", "0"),
    ("bad_2", "2", "ABORT"),
    ("bad_neg1", "-1", "ABORT"),
    ("bad_01", "01", "ABORT"),
    ("bad_trailing_space", "1 ", "ABORT"),
    ("bad_true", "true", "ABORT"),
    ("bad_abc", "abc", "ABORT"),
)

MUSA_ENV_COORDS: Tuple[Tuple[str, Optional[str], str], ...] = (
    ("musa_unset", None, "0"),
    ("musa_zero", "0", "0"),
    ("musa_one", "1", "1"),
    ("musa_bad_2", "2", "ABORT"),
)

CROSS_ENV_COORDS: Tuple[Tuple[str, Optional[str], Optional[str], str], ...] = (
    ("cross_musa0_rocm1", "0", "1", "0"),
    ("cross_musa0_rocm_bogus", "0", "bogus", "ABORT"),
    ("cross_musa1_rocm0", "1", "0", "0"),
    ("cross_musa1_rocm1", "1", "1", "1"),
    ("cross_musa1_rocm_bogus", "1", "bogus", "ABORT"),
    ("cross_musa_bogus_rocm1", "bogus", "1", "ABORT"),
)


def audit_r1_static(raw_src: str) -> Tuple[List[Finding], Dict[str, str]]:
    findings: List[Finding] = []
    pp: Dict[str, str] = {}
    for mode, defs in BUILD_MODES.items():
        txt, errs = preprocess_source(raw_src, defs)
        if errs:
            findings.append(Finding("R1_PP_UNBALANCED", f"imma_repack.hip [{mode}]: {errs}"))
        pp[mode] = txt

    # MUSA views must NEVER see HERD_ROCM_U8_GR_FUSE_FINISH or ROCm helpers
    musa_forbidden = (
        ROCM_ENV_NAME,
        "imma_rocm_parse_u8_gr_fuse_finish_env",
        "imma_rocm_u8_gr_fuse_finish_enabled",
    )
    for mode in ("MUSA_DEVICE", "MUSA_CXX_HOST"):
        txt_code = strip_comments_and_strings(pp[mode], keep_strings=True)
        for sym in musa_forbidden:
            if sym in txt_code:
                findings.append(Finding("R1_MUSA_LEAK", f"[{mode}] leaked HIP-only symbol `{sym}`"))

    # HIP host view must reference HERD_ROCM_U8_GR_FUSE_FINISH and wire it into fused GR
    hip_host = pp["HIP_CXX_HOST"]
    hip_code = strip_comments_and_strings(hip_host, keep_strings=True)
    if ROCM_ENV_NAME not in hip_code:
        findings.append(Finding("R1_ROCM_ENV_MISSING", f"HIP_CXX_HOST missing `{ROCM_ENV_NAME}`"))

    fused_fn = extract_function_def(hip_host, "imma_gr_fused_norm_down_and_up_gate_mean")
    if not fused_fn:
        findings.append(Finding("R1_DISPATCH_FN_MISSING", "imma_gr_fused_norm_down_and_up_gate_mean missing"))
    else:
        ff_code = strip_comments_and_strings(fused_fn, keep_strings=True)
        gstmt = extract_var_init_stmt(fused_fn, "gr_fuse_finish")
        if not gstmt:
            findings.append(Finding("R1_GR_FUSE_FINISH_VAR_MISSING", "gr_fuse_finish init missing in fused GR"))
        else:
            if ROCM_ENV_NAME not in gstmt and "imma_rocm_u8_gr_fuse_finish_enabled" not in gstmt:
                findings.append(
                    Finding(
                        "R1_DISPATCH_NOT_WIRED_TO_ROCM_ENV",
                        f"HIP gr_fuse_finish init does not use {ROCM_ENV_NAME} / imma_rocm_u8_gr_fuse_finish_enabled()",
                    )
                )
        if not re.search(r"\bif\s*\(\s*gr_fuse_finish\s*\)", ff_code):
            findings.append(Finding("R1_DISPATCH_MISSING_FUSED_BRANCH", "missing `if (gr_fuse_finish)` branch"))
        for r_val in (8, 4, 2):
            if not re.search(rf"imma_gr_finish_up_128cta_rN_kernel<\s*{r_val}\s*,\s*false\s*,\s*false\b", ff_code):
                findings.append(
                    Finding(
                        "R1_DISPATCH_MISSING_FUSED_CALL",
                        f"imma_gr_fused_norm_down_and_up_gate_mean missing U8 fused launch <{r_val}, false, false>",
                    )
                )
        if "imma_gr_finish_lo_quant_kernel" not in ff_code:
            findings.append(
                Finding("R1_FALLBACK_MISSING", "fallback `imma_gr_finish_lo_quant_kernel` path missing")
            )

    # MUSA host view must retain HERD_MUSA_GR_FUSE_FINISH
    musa_host = pp["MUSA_CXX_HOST"]
    musa_fused = extract_function_def(musa_host, "imma_gr_fused_norm_down_and_up_gate_mean")
    if not musa_fused:
        findings.append(Finding("R1_MUSA_DISPATCH_MISSING", "MUSA imma_gr_fused_norm_down_and_up_gate_mean missing"))
    else:
        mgstmt = extract_var_init_stmt(musa_fused, "gr_fuse_finish")
        if not mgstmt or MUSA_ENV_NAME not in mgstmt:
            findings.append(Finding("R1_MUSA_ENV_MISSING", f"MUSA gr_fuse_finish missing `{MUSA_ENV_NAME}`"))

    return findings, pp


def _run_env_binary(
    bin_path: Path,
    env_name: str,
    val: Optional[str],
    extra_unset: Sequence[str] = (),
    extra_set: Optional[Dict[str, Optional[str]]] = None,
) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    env.pop(env_name, None)
    for k in extra_unset:
        env.pop(k, None)
    if val is not None:
        env[env_name] = val
    if extra_set:
        for k, v in extra_set.items():
            if v is None:
                env.pop(k, None)
            else:
                env[k] = v
    return subprocess.run([str(bin_path)], env=env, capture_output=True, text=True, timeout=10)


def run_live_env_probes(pp: Dict[str, str]) -> List[Finding]:
    findings: List[Finding] = []
    hip_host = pp["HIP_CXX_HOST"]
    musa_host = pp["MUSA_CXX_HOST"]

    # 1. HIP live 10-coord probe on extracted parser / enabled helper + gr_fuse_finish initializer
    parse_fn = extract_function_def(hip_host, "imma_rocm_parse_u8_gr_fuse_finish_env")
    enabled_fn = extract_function_def(hip_host, "imma_rocm_u8_gr_fuse_finish_enabled")
    hip_fused = extract_function_def(hip_host, "imma_gr_fused_norm_down_and_up_gate_mean")
    hip_gstmt = extract_var_init_stmt(hip_fused, "gr_fuse_finish") if hip_fused else None

    if not hip_gstmt:
        findings.append(Finding("R1_ENV_PROBE_MISSING", "cannot extract HIP gr_fuse_finish init"))
        return findings

    with tempfile.TemporaryDirectory(prefix="r16c_env_") as td:
        tdp = Path(td)

        # Build HIP probe
        hip_helpers = "\n".join(x for x in (parse_fn, enabled_fn) if x)
        hip_cpp = f"""
#include <cstdio>
#include <cstdlib>
#include <cstring>
{hip_helpers}
int main() {{
    {hip_gstmt}
    std::printf("%d\\n", gr_fuse_finish ? 1 : 0);
    return 0;
}}
"""
        hip_src = tdp / "hip_env_probe.cpp"
        hip_bin = tdp / "hip_env_probe"
        hip_src.write_text(hip_cpp)
        cp = subprocess.run(
            ["g++", "-std=c++20", "-O2", str(hip_src), "-o", str(hip_bin)],
            capture_output=True, text=True, timeout=30,
        )
        if cp.returncode != 0:
            findings.append(Finding("R1_HIP_ENV_COMPILE_FAIL", cp.stderr.strip()[:600]))
        else:
            for label, val, expect in ROCM_ENV_COORDS:
                rp = _run_env_binary(hip_bin, ROCM_ENV_NAME, val, extra_unset=(MUSA_ENV_NAME,))
                if expect == "ABORT":
                    aborted = rp.returncode != 0 and (
                        rp.returncode == -signal.SIGABRT or rp.returncode == 128 + signal.SIGABRT
                    )
                    if not aborted:
                        findings.append(
                            Finding(
                                "R1_ENV_INVALID_NO_ABORT",
                                f"HIP coord {label} ({ROCM_ENV_NAME}={val!r}) rc={rp.returncode}, expected SIGABRT",
                            )
                        )
                    elif ROCM_ENV_NAME not in rp.stderr:
                        findings.append(
                            Finding(
                                "R1_ENV_ABORT_NO_VARNAME",
                                f"HIP coord {label} aborted without naming {ROCM_ENV_NAME} in stderr={rp.stderr!r}",
                            )
                        )
                else:
                    if rp.returncode != 0 or rp.stdout.strip() != expect:
                        findings.append(
                            Finding(
                                "R1_ENV_VALUE_MISMATCH",
                                f"HIP coord {label} ({ROCM_ENV_NAME}={val!r}) got rc={rp.returncode} out={rp.stdout.strip()!r}, expected {expect!r}",
                            )
                        )

            # Cross-product probe: HERD_MUSA_GR_FUSE_FINISH x HERD_ROCM_U8_GR_FUSE_FINISH
            for clabel, mval, rval, cexpect in CROSS_ENV_COORDS:
                rp = _run_env_binary(
                    hip_bin,
                    ROCM_ENV_NAME,
                    rval,
                    extra_unset=(MUSA_ENV_NAME,),
                    extra_set={MUSA_ENV_NAME: mval},
                )
                if cexpect == "ABORT":
                    aborted = rp.returncode != 0 and (
                        rp.returncode == -signal.SIGABRT or rp.returncode == 128 + signal.SIGABRT
                    )
                    if not aborted:
                        findings.append(
                            Finding(
                                "R1_CROSS_ENV_INVALID_NO_ABORT",
                                f"HIP cross {clabel} (MUSA={mval!r}, ROCM={rval!r}) rc={rp.returncode}, expected SIGABRT",
                            )
                        )
                else:
                    if rp.returncode != 0 or rp.stdout.strip() != cexpect:
                        findings.append(
                            Finding(
                                "R1_CROSS_ENV_MISMATCH",
                                f"HIP cross {clabel} (MUSA={mval!r}, ROCM={rval!r}) rc={rp.returncode} out={rp.stdout.strip()!r}, expected {cexpect!r}",
                            )
                        )

        # Build MUSA probe (must default to 0 when unset — S80 zero regression!)
        musa_fused = extract_function_def(musa_host, "imma_gr_fused_norm_down_and_up_gate_mean")
        musa_gstmt = extract_var_init_stmt(musa_fused, "gr_fuse_finish") if musa_fused else None
        if not musa_gstmt:
            findings.append(Finding("R1_MUSA_ENV_PROBE_MISSING", "cannot extract MUSA gr_fuse_finish init"))
        else:
            musa_cpp = f"""
#include <cstdio>
#include <cstdlib>
#include <cstring>
int main() {{
    {musa_gstmt}
    std::printf("%d\\n", gr_fuse_finish ? 1 : 0);
    return 0;
}}
"""
            musa_src = tdp / "musa_env_probe.cpp"
            musa_bin = tdp / "musa_env_probe"
            musa_src.write_text(musa_cpp)
            mp = subprocess.run(
                ["g++", "-std=c++20", "-O2", str(musa_src), "-o", str(musa_bin)],
                capture_output=True, text=True, timeout=30,
            )
            if mp.returncode != 0:
                findings.append(Finding("R1_MUSA_ENV_COMPILE_FAIL", mp.stderr.strip()[:600]))
            else:
                for label, val, expect in MUSA_ENV_COORDS:
                    rp = _run_env_binary(musa_bin, MUSA_ENV_NAME, val, extra_unset=(ROCM_ENV_NAME,))
                    if expect == "ABORT":
                        aborted = rp.returncode != 0 and (
                            rp.returncode == -signal.SIGABRT or rp.returncode == 128 + signal.SIGABRT
                        )
                        if not aborted:
                            findings.append(
                                Finding(
                                    "R1_MUSA_ENV_INVALID_NO_ABORT",
                                    f"MUSA coord {label} rc={rp.returncode}, expected SIGABRT",
                                )
                            )
                    else:
                        if rp.returncode != 0 or rp.stdout.strip() != expect:
                            rule = "R1_MUSA_DEFAULT_REGRESSION" if val is None else "R1_MUSA_ENV_MISMATCH"
                            findings.append(
                                Finding(
                                    rule,
                                    f"MUSA coord {label} ({MUSA_ENV_NAME}={val!r}) got rc={rp.returncode} out={rp.stdout.strip()!r}, expected {expect!r}",
                                )
                            )

    return findings


# ---------------------------------------------------------------------------
# R2: Structural multi-CTA write-race guards, tail fill, zero forbidden rcp
# ---------------------------------------------------------------------------

def audit_r2_structural(hip_dev_pp: str) -> List[Finding]:
    findings: List[Finding] = []
    kdef = extract_function_def(hip_dev_pp, "imma_gr_finish_up_128cta_rN_kernel")
    if not kdef:
        findings.append(Finding("R2_KERNEL_MISSING", "imma_gr_finish_up_128cta_rN_kernel missing in HIP_DEVICE"))
        return findings

    code = strip_comments_and_strings(kdef, keep_strings=False)

    # Zero forbidden approximate reciprocals
    for bad in ("__builtin_amdgcn_rcpf", "rcpf_fast", "__frcp_rn"):
        if bad in code:
            findings.append(Finding("R2_FORBIDDEN_RCPF", f"imma_gr_finish_up_128cta_rN_kernel contains `{bad}`"))

    # Global gr_lo and out_inj writes MUST be guarded by b16 == 0 (prevent 128-CTA write race)
    gr_lo_writes = list(re.finditer(r"\bgr_lo\s*\[[^\]]+\]\s*=", code))
    if not gr_lo_writes:
        findings.append(Finding("R2_GR_LO_WRITE_MISSING", "kernel never writes gr_lo"))
    for m in gr_lo_writes:
        ctx = code[max(0, m.start() - 320) : m.start()]
        if "b16 == 0" not in ctx and "0 == b16" not in ctx:
            findings.append(Finding("R2_GR_LO_NO_B16_ZERO_GUARD", "gr_lo write is not guarded by b16 == 0"))

    out_inj_writes = list(re.finditer(r"\bout_inj\s*\[[^\]]+\]\s*=", code))
    if not out_inj_writes:
        findings.append(Finding("R2_OUT_INJ_WRITE_MISSING", "kernel never writes out_inj"))
    for m in out_inj_writes:
        ctx = code[max(0, m.start() - 960) : m.start()]
        if "b16 == 0" not in ctx and "0 == b16" not in ctx:
            findings.append(Finding("R2_OUT_INJ_NO_B16_ZERO_GUARD", "out_inj write is not guarded by b16 == 0"))

    # Partial-row tail fill for rows < R
    if "0x80808080u" not in code or "s_lo_sc" not in code or "s_lo_su" not in code:
        findings.append(Finding("R2_PARTIAL_ROW_TAIL_FILL_MISSING", "missing 0x80808080u / s_lo_sc / s_lo_su tail fill"))
    if not re.search(r"\bif\s*\(\s*rows\s*<\s*R\s*\)", code):
        findings.append(Finding("R2_ROWS_LT_R_GUARD_MISSING", "missing `if (rows < R)` tail padding block"))

    # Launch bounds check
    if "__launch_bounds__" not in code:
        findings.append(Finding("R2_LAUNCH_BOUNDS_MISSING", "missing __launch_bounds__ on fused kernel"))

    # Union WAR/RAW barrier checks: buf.s_lo reads -> __syncthreads() -> buf.s_mix writes -> __syncthreads() -> buf.s_mix reads
    idx_dp_end = max(code.rfind("buf.s_lo"), 0)
    mix_tok = "s_mix_ptr[" if "s_mix_ptr[" in code[idx_dp_end:] else "buf.s_mix["
    mix_ref_tok = "&s_mix_ptr[" if "&s_mix_ptr[" in code[idx_dp_end:] else "&buf.s_mix["
    idx_mix_write = code.find(mix_tok, idx_dp_end)
    idx_mix_read = code.find(mix_ref_tok, idx_mix_write if idx_mix_write >= 0 else 0)
    if idx_dp_end <= 0 or idx_mix_write <= idx_dp_end or "__syncthreads()" not in code[idx_dp_end:idx_mix_write]:
        findings.append(Finding("R2_MISSING_UNION_BARRIER", "missing WAR __syncthreads() between buf.s_lo read and buf.s_mix write"))
    if idx_mix_write <= 0 or idx_mix_read <= idx_mix_write or "__syncthreads()" not in code[idx_mix_write:idx_mix_read]:
        findings.append(Finding("R2_MISSING_UNION_BARRIER", "missing RAW __syncthreads() between buf.s_mix write and buf.s_mix read"))

    return findings


# ---------------------------------------------------------------------------
# R3: Live C++20 256-Thread ASan+UBSan 0-ULP Oracle (verbatim extracted kernel)
# ---------------------------------------------------------------------------

def _transform_device_code_for_host_256t(src: str) -> str:
    """Transform extracted HIP_DEVICE kernel/helpers into real 256-thread C++20 host code."""
    s = src
    s = re.sub(r"\b__launch_bounds__\s*\([^)]*\)", "", s)
    s = re.sub(r"\b__global__\b", "", s)
    s = re.sub(r"\b__device__\b", "", s)
    s = re.sub(r"\b__forceinline__\b", "inline", s)
    s = re.sub(r"\b__restrict__\b", "", s)
    # Replace __shared__ declarations with static storage inside CTA scope
    s = re.sub(r"\b__shared__\b", "static", s)
    # Rename __expf to sim_expf to avoid any host macro clash
    s = re.sub(r"\b__expf\b", "sim_expf", s)
    return s


def build_r3_cpp_harness(hip_dev_pp: str) -> Tuple[Optional[str], List[Finding]]:
    findings: List[Finding] = []
    h_max = extract_function_def(hip_dev_pp, "imma_block_max_256_shfl")
    h_sum = extract_function_def(hip_dev_pp, "imma_block_sum_u_256_shfl")
    k_fn = extract_function_def(hip_dev_pp, "imma_gr_finish_up_128cta_rN_kernel")
    if not h_max or not h_sum or not k_fn:
        findings.append(
            Finding(
                "R3_EXTRACT_FAILED",
                f"missing functions: max={bool(h_max)} sum={bool(h_sum)} kernel={bool(k_fn)}",
            )
        )
        return None, findings

    code_block = "\n\n".join(
        _transform_device_code_for_host_256t(x) for x in (h_max, h_sum, k_fn)
    )

    harness = r"""
#include <algorithm>
#include <array>
#include <barrier>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <thread>
#include <vector>

struct dim3 { unsigned x = 0, y = 0, z = 0; };
struct uint4 { uint32_t x, y, z, w; };
struct float4 { float x, y, z, w; };
static inline uint4 make_uint4(uint32_t x, uint32_t y, uint32_t z, uint32_t w) { return {x, y, z, w}; }
static inline float4 make_float4(float x, float y, float z, float w) { return {x, y, z, w}; }

#ifndef HERD_AS_GLOBAL
#define HERD_AS_GLOBAL(T, ptr) (reinterpret_cast<T*>(ptr))
#endif
#ifndef HERD_GLOBAL_PTR
#define HERD_GLOBAL_PTR(T) T*
#endif

static inline float sim_expf(float x) { return std::exp(x); }
static inline int __float2int_rn(float x) { return static_cast<int>(std::nearbyintf(x)); }
static inline uint32_t __dp4a(uint32_t a, uint32_t b, uint32_t c) {
    uint32_t acc = c;
    for (int i = 0; i < 4; ++i) {
        acc += ((a >> (i * 8)) & 0xFFu) * ((b >> (i * 8)) & 0xFFu);
    }
    return acc;
}
using std::min;
using std::max;

struct SimCtaCtx {
    std::barrier<> bar{256};
    std::array<std::unique_ptr<std::barrier<>>, 8> wbar;
    alignas(64) uint32_t shfl_buf[256]{};
    SimCtaCtx() {
        for (int w = 0; w < 8; ++w) wbar[w] = std::make_unique<std::barrier<>>(32);
    }
};

static thread_local dim3 threadIdx{};
static thread_local dim3 blockIdx{};
static thread_local SimCtaCtx* g_cta = nullptr;

static inline void __syncthreads() { g_cta->bar.arrive_and_wait(); }

static inline float __shfl_xor_sync(uint32_t, float v, int lane_mask) {
    const int tid = int(threadIdx.x);
    const int w = tid >> 5;
    uint32_t bits = 0;
    std::memcpy(&bits, &v, sizeof(bits));
    g_cta->shfl_buf[tid] = bits;
    g_cta->wbar[w]->arrive_and_wait();
    const uint32_t rbits = g_cta->shfl_buf[tid ^ lane_mask];
    g_cta->wbar[w]->arrive_and_wait();
    float out = 0.0f;
    std::memcpy(&out, &rbits, sizeof(out));
    return out;
}

static inline uint32_t __shfl_xor_sync(uint32_t, uint32_t v, int lane_mask) {
    const int tid = int(threadIdx.x);
    const int w = tid >> 5;
    g_cta->shfl_buf[tid] = v;
    g_cta->wbar[w]->arrive_and_wait();
    const uint32_t out = g_cta->shfl_buf[tid ^ lane_mask];
    g_cta->wbar[w]->arrive_and_wait();
    return out;
}

static inline int __shfl_xor_sync(uint32_t, int v, int lane_mask) {
    return static_cast<int>(__shfl_xor_sync(0xffffffffu, static_cast<uint32_t>(v), lane_mask));
}

// ===== VERBATIM EXTRACTED HIP_DEVICE KERNEL & HELPERS =====
""" + code_block + r"""
// ===== END EXTRACTED CODE =====

static inline uint32_t fbits(float x) {
    uint32_t u = 0;
    std::memcpy(&u, &x, sizeof(u));
    return u;
}

// Independent 2-stage CPU reference reproducing imma_gr_finish_lo_quant_kernel + imma_gr_up_gate_mean_128cta_rN_kernel
template <bool IS_U4_UP, bool UPDATE_R>
static void ref_two_stage(
    const float* partials, const float* wd_scales, float down_out_scale, int down_n_pad,
    float* gr_lo_ref, float* out_inj_ref, bool fused_inj,
    const uint4* w_up, const float* wu_scales, const uint32_t* wu_sums,
    const float* gr_xn, float* out_mixed_ref,
    float* r_io_ref, const float* prev_ao, const float* prev_inj,
    float up_out_scale, int hc_lr, int rows, int b16_only) {

    std::vector<uint32_t> lo_u32(size_t(rows) * 64u, 0x80808080u);
    std::vector<float> lo_sc(size_t(rows), 0.0f);
    std::vector<uint32_t> lo_su(size_t(rows), 0u);

    // Stage 1: exact imma_gr_finish_lo_quant_kernel semantics
    for (int r = 0; r < rows; ++r) {
        const float* pbase = partials + size_t(r) * 4u * size_t(down_n_pad);
        if (fused_inj && out_inj_ref) {
            for (int t = 0; t < 4; ++t) {
                const int mr = hc_lr + t;
                const float sum4 = pbase[0 * size_t(down_n_pad) + size_t(mr)]
                                 + pbase[1 * size_t(down_n_pad) + size_t(mr)]
                                 + pbase[2 * size_t(down_n_pad) + size_t(mr)]
                                 + pbase[3 * size_t(down_n_pad) + size_t(mr)];
                out_inj_ref[size_t(r) * 4u + size_t(t)] = sum4 * (wd_scales[mr] * down_out_scale);
            }
        }
        std::vector<float> yv(size_t(hc_lr), 0.0f);
        float amax = 0.0f;
        for (int t = 0; t < hc_lr; ++t) {
            const float sum4 = pbase[0 * size_t(down_n_pad) + size_t(t)]
                             + pbase[1 * size_t(down_n_pad) + size_t(t)]
                             + pbase[2 * size_t(down_n_pad) + size_t(t)]
                             + pbase[3 * size_t(down_n_pad) + size_t(t)];
            const float v = (sum4 * (wd_scales[t] * down_out_scale)) * 0.25f;
            const float y = v / (1.0f + sim_expf(-v));
            yv[size_t(t)] = y;
            if (gr_lo_ref) gr_lo_ref[size_t(r) * size_t(hc_lr) + size_t(t)] = y;
            amax = std::fmax(amax, std::fabs(y));
        }
        lo_sc[size_t(r)] = ((amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 0.0f) * up_out_scale;
        const float lo_inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        uint32_t su = 0u;
        for (int g = 0; g < hc_lr / 4; ++g) {
            uint32_t w = 0u;
            for (int k = 0; k < 4; ++k) {
                const float y = yv[size_t(g * 4 + k)];
                const uint32_t u = (amax > 0.0f)
                    ? uint32_t(std::max(-127, std::min(127, __float2int_rn(y * lo_inv))) + 128)
                    : 128u;
                su += u;
                w |= (u & 0xFFu) << (k * 8);
            }
            lo_u32[size_t(r) * 64u + size_t(g)] = w;
        }
        lo_su[size_t(r)] = su;
    }

    // Stage 2: exact imma_gr_up_gate_mean_128cta_rN_kernel semantics for CTA b16_only
    const int b64 = b16_only >> 2;
    const int sub16 = b16_only & 3;
    if constexpr (UPDATE_R) {
        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < 4; ++c) {
                const float gw = 2.0f * (1.0f / (1.0f + std::exp(-prev_inj[size_t(r) * 4u + size_t(c)] * 0.25f)));
                for (int row16 = 0; row16 < 16; ++row16) {
                    const int d = b16_only * 16 + row16;
                    const float ao = prev_ao[size_t(r) * 2048u + size_t(d)];
                    const size_t r_off = (size_t(r) * 4u + size_t(c)) * 2048u + size_t(d);
                    r_io_ref[r_off] = std::fma(ao, gw, r_io_ref[r_off]);
                }
            }
        }
    }

    for (int r = 0; r < rows; ++r) {
        for (int row16 = 0; row16 < 16; ++row16) {
            const int d = b16_only * 16 + row16;
            float m4[4]{};
            for (int c = 0; c < 4; ++c) {
                uint32_t acc_k4[4]{0, 0, 0, 0};
                if constexpr (IS_U4_UP) {
                    const int k128 = hc_lr >> 7;
                    for (int k4 = 0; k4 < 4; ++k4) {
                        const int l64 = row16 * 4 + k4;
                        const int loff = sub16 * 64 + l64;
                        const uint4* wp = w_up + size_t(c * 32 + b64) * size_t(k128) * 256u + size_t(loff);
                        uint32_t a = 0u;
                        for (int kt = 0; kt < k128; ++kt) {
                            const uint4 wv = wp[size_t(kt) * 256u];
                            const uint32_t* xp = lo_u32.data() + size_t(r) * 64u + kt * 32 + k4;
                            a = __dp4a(wv.x & 0x0F0F0F0Fu, xp[0],  a); a = __dp4a((wv.x >> 4) & 0x0F0F0F0Fu, xp[4],  a);
                            a = __dp4a(wv.y & 0x0F0F0F0Fu, xp[8],  a); a = __dp4a((wv.y >> 4) & 0x0F0F0F0Fu, xp[12], a);
                            a = __dp4a(wv.z & 0x0F0F0F0Fu, xp[16], a); a = __dp4a((wv.z >> 4) & 0x0F0F0F0Fu, xp[20], a);
                            a = __dp4a(wv.w & 0x0F0F0F0Fu, xp[24], a); a = __dp4a((wv.w >> 4) & 0x0F0F0F0Fu, xp[28], a);
                        }
                        acc_k4[k4] = a;
                    }
                } else {
                    const int k64 = hc_lr >> 6;
                    for (int k4 = 0; k4 < 4; ++k4) {
                        const int l64 = row16 * 4 + k4;
                        const int loff = sub16 * 64 + l64;
                        const uint4* wp = w_up + size_t(c * 32 + b64) * size_t(k64) * 256u + size_t(loff);
                        uint32_t a = 0u;
                        for (int kt = 0; kt < k64; ++kt) {
                            const uint4 wv = wp[size_t(kt) * 256u];
                            const uint32_t* xp = lo_u32.data() + size_t(r) * 64u + kt * 16 + k4;
                            a = __dp4a(wv.x, xp[0], a); a = __dp4a(wv.y, xp[4],  a);
                            a = __dp4a(wv.z, xp[8], a); a = __dp4a(wv.w, xp[12], a);
                        }
                        acc_k4[k4] = a;
                    }
                }
                const uint32_t dot = (acc_k4[0] + acc_k4[1]) + (acc_k4[2] + acc_k4[3]);
                const int mr = c * 2048 + d;
                const uint32_t wu_su = wu_sums[mr];
                const float wu_sc = wu_scales[mr];
                int32_t sd;
                if constexpr (IS_U4_UP) {
                    sd = int32_t(dot - (wu_su << 7) - (lo_su[size_t(r)] << 3) + (uint32_t(hc_lr) << 10));
                } else {
                    sd = int32_t(dot - ((wu_su + lo_su[size_t(r)]) << 7) + uint32_t(hc_lr) * 16384u);
                }
                const float gate = float(sd) * (wu_sc * lo_sc[size_t(r)]);
                const float sig = 1.0f / (1.0f + sim_expf(-gate));
                if ((c & 1) == 0) {
                    const float xv = gr_xn[(size_t(r) * 4u + size_t(c)) * 2048u + size_t(d)];
                    m4[c] = std::fma(xv, sig, 0.0f);
                } else {
                    m4[c] = sig;
                }
            }
            const float xv1 = gr_xn[(size_t(r) * 4u + 1u) * 2048u + size_t(d)];
            const float xv3 = gr_xn[(size_t(r) * 4u + 3u) * 2048u + size_t(d)];
            const float mh01 = std::fma(xv1, m4[1], m4[0]);
            const float mh23 = std::fma(xv3, m4[3], m4[2]);
            out_mixed_ref[size_t(r) * 2048u + size_t(d)] = (mh01 + mh23) * 0.25f;
        }
    }
}

struct Lcg {
    uint64_t s;
    explicit Lcg(uint64_t seed) : s(seed) {}
    uint32_t next_u32() {
        s = s * 6364136223846793005ULL + 1442695040888963407ULL;
        return uint32_t(s >> 32);
    }
    float next_f(float lo, float hi) {
        const float u = float(next_u32() & 0xFFFFFFu) / float(0x1000000u);
        return lo + u * (hi - lo);
    }
};

enum class Regime { Normal, AllZero, ExtremeMag, SignedCancel, NullGrLo, AllNeg, SingleZeroRow };

template <int R, bool IS_U4_UP, bool UPDATE_R>
static bool run_witness(const char* name, int rows, int hc_lr, bool fused_inj, int b16, Regime reg, uint64_t seed) {
    Lcg rng(seed);
    const int n_act = fused_inj ? (hc_lr + 4) : hc_lr;
    const int down_n_pad = (n_act + 15) & ~15;
    const float down_out_scale = (reg == Regime::ExtremeMag) ? 16.0f : 0.75f;
    const float up_out_scale = 0.875f;

    // Tight allocations (ASan catches any rows..R-1 OOB write!)
    std::vector<float> partials(size_t(rows) * 4u * size_t(down_n_pad), 0.0f);
    std::vector<float> wd_scales(size_t(down_n_pad), 0.125f);
    for (int i = 0; i < n_act; ++i) {
        wd_scales[size_t(i)] = (reg == Regime::ExtremeMag) ? rng.next_f(1.0f, 8.0f) : rng.next_f(0.02f, 0.35f);
    }
    for (int r = 0; r < rows; ++r) {
        for (int s = 0; s < 4; ++s) {
            for (int c = 0; c < n_act; ++c) {
                float v = 0.0f;
                if (reg == Regime::AllZero) {
                    v = (r == 0 || r == rows - 1) ? 0.0f : rng.next_f(-0.5f, 0.5f);
                } else if (reg == Regime::ExtremeMag) {
                    v = rng.next_f(-40.0f, 40.0f);
                } else if (reg == Regime::SignedCancel) {
                    v = (s & 1) ? -1.25f * float((c % 7) + 1) : 1.25f * float((c % 7) + 1) + (s == 0 ? 0.01f * float(r + 1) : 0.0f);
                } else if (reg == Regime::AllNeg) {
                    v = rng.next_f(-18.0f, -0.25f);
                } else if (reg == Regime::SingleZeroRow) {
                    v = (r == 0) ? 0.0f : rng.next_f(-2.5f, 2.5f);
                } else {
                    v = rng.next_f(-3.0f, 3.0f);
                }
                partials[(size_t(r) * 4u + size_t(s)) * size_t(down_n_pad) + size_t(c)] = v;
            }
        }
    }

    const int k_tiles = IS_U4_UP ? (hc_lr >> 7) : (hc_lr >> 6);
    std::vector<uint4> w_up(size_t(4 * 32) * size_t(k_tiles) * 256u);
    std::vector<float> wu_scales(4u * 2048u);
    std::vector<uint32_t> wu_sums(4u * 2048u, 0u);
    for (size_t i = 0; i < w_up.size(); ++i) {
        w_up[i] = make_uint4(rng.next_u32(), rng.next_u32(), rng.next_u32(), rng.next_u32());
    }
    for (int mr = 0; mr < 4 * 2048; ++mr) {
        wu_scales[size_t(mr)] = rng.next_f(0.005f, 0.04f);
        wu_sums[size_t(mr)] = IS_U4_UP ? (uint32_t(hc_lr) * 8u + (rng.next_u32() & 255u))
                                       : (uint32_t(hc_lr) * 128u + (rng.next_u32() & 511u));
    }

    std::vector<float> gr_xn(size_t(rows) * 4u * 2048u);
    for (float& x : gr_xn) x = rng.next_f(-2.5f, 2.5f);

    std::vector<float> prev_ao(size_t(rows) * 2048u);
    std::vector<float> prev_inj(size_t(rows) * 4u);
    std::vector<float> r_io_init(size_t(rows) * 4u * 2048u);
    for (float& x : prev_ao) x = rng.next_f(-1.5f, 1.5f);
    for (float& x : prev_inj) x = rng.next_f(-4.0f, 4.0f);
    for (float& x : r_io_init) x = rng.next_f(-2.0f, 2.0f);

    const float kSentinel = -987654.25f;
    std::vector<float> gr_lo_got(size_t(rows) * size_t(hc_lr), kSentinel);
    std::vector<float> out_inj_got(size_t(rows) * 4u, kSentinel);
    std::vector<float> out_mixed_got(size_t(rows) * 2048u, kSentinel);
    std::vector<float> r_io_got = r_io_init;

    std::vector<float> gr_lo_ref(size_t(rows) * size_t(hc_lr), kSentinel);
    std::vector<float> out_inj_ref(size_t(rows) * 4u, kSentinel);
    std::vector<float> out_mixed_ref(size_t(rows) * 2048u, kSentinel);
    std::vector<float> r_io_ref = r_io_init;

    float* gr_lo_ptr_got = (reg == Regime::NullGrLo) ? nullptr : gr_lo_got.data();
    float* gr_lo_ptr_ref = (reg == Regime::NullGrLo) ? nullptr : gr_lo_ref.data();
    float* out_inj_ptr_got = fused_inj ? out_inj_got.data() : nullptr;
    float* out_inj_ptr_ref = fused_inj ? out_inj_ref.data() : nullptr;

    ref_two_stage<IS_U4_UP, UPDATE_R>(
        partials.data(), wd_scales.data(), down_out_scale, down_n_pad,
        gr_lo_ptr_ref, out_inj_ptr_ref, fused_inj,
        w_up.data(), wu_scales.data(), wu_sums.data(),
        gr_xn.data(), out_mixed_ref.data(),
        r_io_ref.data(), prev_ao.data(), prev_inj.data(),
        up_out_scale, hc_lr, rows, b16);

    SimCtaCtx cta;
    std::vector<std::thread> threads;
    threads.reserve(256);
    for (int t = 0; t < 256; ++t) {
        threads.emplace_back([&, t]() {
            g_cta = &cta;
            threadIdx = {unsigned(t), 0, 0};
            blockIdx = {unsigned(b16), 0, 0};
            imma_gr_finish_up_128cta_rN_kernel<R, IS_U4_UP, UPDATE_R>(
                partials.data(), wd_scales.data(), down_out_scale, down_n_pad,
                gr_lo_ptr_got, out_inj_ptr_got, fused_inj,
                w_up.data(), wu_scales.data(), wu_sums.data(),
                gr_xn.data(), out_mixed_got.data(),
                UPDATE_R ? r_io_got.data() : nullptr,
                UPDATE_R ? prev_ao.data() : nullptr,
                UPDATE_R ? prev_inj.data() : nullptr,
                up_out_scale, hc_lr, rows);
        });
    }
    for (auto& th : threads) th.join();

    // 1. Check out_mixed on CTA slice [b16*16 .. b16*16+15] bit-exact 0-ULP, and untouched elsewhere!
    for (int r = 0; r < rows; ++r) {
        for (int d = 0; d < 2048; ++d) {
            const size_t idx = size_t(r) * 2048u + size_t(d);
            if (d >= b16 * 16 && d < b16 * 16 + 16) {
                if (fbits(out_mixed_got[idx]) != fbits(out_mixed_ref[idx])) {
                    std::fprintf(stderr, "FAIL[%s] out_mixed mismatch r=%d d=%d got=%.9g(0x%x) ref=%.9g(0x%x)\n",
                                 name, r, d, out_mixed_got[idx], fbits(out_mixed_got[idx]),
                                 out_mixed_ref[idx], fbits(out_mixed_ref[idx]));
                    return false;
                }
            } else if (fbits(out_mixed_got[idx]) != fbits(kSentinel)) {
                std::fprintf(stderr, "FAIL[%s] out_mixed OOB slice write r=%d d=%d\n", name, r, d);
                return false;
            }
        }
    }

    // 2. Check gr_lo & out_inj: b16 == 0 -> exact match; b16 != 0 -> MUST NOT BE TOUCHED (multi-CTA race guard!)
    if (reg != Regime::NullGrLo) {
        for (size_t i = 0; i < gr_lo_got.size(); ++i) {
            const float expected = (b16 == 0) ? gr_lo_ref[i] : kSentinel;
            if (fbits(gr_lo_got[i]) != fbits(expected)) {
                std::fprintf(stderr, "FAIL[%s] gr_lo %s at idx=%zu got=%.9g exp=%.9g (b16=%d)\n",
                             name, (b16 == 0) ? "mismatch" : "MULTI_CTA_RACE_WRITE",
                             i, gr_lo_got[i], expected, b16);
                return false;
            }
        }
    }
    if (fused_inj) {
        for (size_t i = 0; i < out_inj_got.size(); ++i) {
            const float expected = (b16 == 0) ? out_inj_ref[i] : kSentinel;
            if (fbits(out_inj_got[i]) != fbits(expected)) {
                std::fprintf(stderr, "FAIL[%s] out_inj %s at idx=%zu got=%.9g exp=%.9g (b16=%d)\n",
                             name, (b16 == 0) ? "mismatch" : "MULTI_CTA_RACE_WRITE",
                             i, out_inj_got[i], expected, b16);
                return false;
            }
        }
    }

    // 3. Check r_io update on UPDATE_R=true
    if constexpr (UPDATE_R) {
        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < 4; ++c) {
                for (int d = 0; d < 2048; ++d) {
                    const size_t idx = (size_t(r) * 4u + size_t(c)) * 2048u + size_t(d);
                    if (fbits(r_io_got[idx]) != fbits(r_io_ref[idx])) {
                        std::fprintf(stderr, "FAIL[%s] r_io mismatch r=%d c=%d d=%d got=%.9g ref=%.9g\n",
                                     name, r, c, d, r_io_got[idx], r_io_ref[idx]);
                        return false;
                    }
                }
            }
        }
    }
    return true;
}

int main() {
    bool ok = true;
    // 12 distinct Algorithm G witnesses spanning R x rows x hc_lr x fused_inj x UPDATE_R x IS_U4_UP x b16 x ValueRegime
    ok &= run_witness<8, false, false>("W01_R8_rows8_h256_u8_injT_b0",      8, 256, true,  0,   Regime::Normal,       101);
    ok &= run_witness<8, false, false>("W02_R8_rows5_h128_u8_injF_b1",      5, 128, false, 1,   Regime::Normal,       202);
    ok &= run_witness<8, false, true> ("W03_R8_rows5_h256_u8_updR_b127",    5, 256, true,  127, Regime::Normal,       303);
    ok &= run_witness<8, false, false>("W04_R8_rows8_h256_u8_allzero_b0",   8, 256, true,  0,   Regime::AllZero,      404);
    ok &= run_witness<4, false, false>("W05_R4_rows3_h128_u8_extreme_b0",   3, 128, true,  0,   Regime::ExtremeMag,   505);
    ok &= run_witness<4, false, true> ("W06_R4_rows4_h256_u8_cancel_b63",   4, 256, false, 63,  Regime::SignedCancel, 606);
    ok &= run_witness<2, false, false>("W07_R2_rows1_h128_u8_nullgrlo_b0",  1, 128, false, 0,   Regime::NullGrLo,     707);
    ok &= run_witness<2, false, true> ("W08_R2_rows2_h256_u8_updR_b1",      2, 256, true,  1,   Regime::Normal,       808);
    ok &= run_witness<8, true,  false>("W09_R8_rows6_h256_u4_injT_b0",      6, 256, true,  0,   Regime::Normal,        909);
    ok &= run_witness<4, true,  true> ("W10_R4_rows3_h128_u4_updR_b127",    3, 128, true,  127, Regime::AllZero,      1010);
    ok &= run_witness<8, false, false>("W11_R8_rows8_h256_u8_allneg_b0",    8, 256, true,  0,   Regime::AllNeg,       1111);
    ok &= run_witness<4, false, true> ("W12_R4_rows2_h128_u8_1zero_b127",   2, 128, true,  127, Regime::SingleZeroRow, 1212);
    if (!ok) return 1;
    std::printf("LIVE_256T_0ULP_R16C_OK witnesses=12\n");
    return 0;
}
"""
    return harness, findings


def run_live_256t_parity(hip_dev_pp: str) -> List[Finding]:
    harness, findings = build_r3_cpp_harness(hip_dev_pp)
    if findings or harness is None:
        return findings
    with tempfile.TemporaryDirectory(prefix="r16c_256t_") as td:
        src_p = Path(td) / "r3_256t.cpp"
        bin_p = Path(td) / "r3_256t"
        src_p.write_text(harness)
        cp = subprocess.run(
            [
                "g++", "-std=c++20", "-O2", "-ffp-contract=off", "-pthread",
                "-fsanitize=address,undefined,float-divide-by-zero,float-cast-overflow",
                "-fno-omit-frame-pointer",
                str(src_p), "-o", str(bin_p),
            ],
            capture_output=True, text=True, timeout=60,
        )
        if cp.returncode != 0:
            return [Finding("R3_COMPILE_FAIL", cp.stderr.strip()[:900])]
        run_env = os.environ.copy()
        run_env["UBSAN_OPTIONS"] = "halt_on_error=1:print_stacktrace=1"
        rp = subprocess.run([str(bin_p)], env=run_env, capture_output=True, text=True, timeout=120)
        if rp.returncode != 0 or "LIVE_256T_0ULP_R16C_OK" not in rp.stdout:
            return [Finding("R3_256T_PARITY_FAIL", f"rc={rp.returncode}\nout={rp.stdout[-400:]}\nerr={rp.stderr[-800:]}")]
    return []


# ---------------------------------------------------------------------------
# R4: Live hipcc --offload-arch=gfx1030 ISA Hard Gates
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class IsaStats:
    name: str
    vgpr: int
    sgpr: int
    vgpr_spill: int
    sgpr_spill: int
    priv: int
    lds: int
    flat_all: int
    s_trap: int
    v_rcp_f32: int
    v_div_fixup_f32: int


def compile_gfx1030_isa(src_path: Path) -> Tuple[Dict[str, IsaStats], str]:
    hipcc = Path("/opt/rocm/bin/hipcc")
    if not hipcc.exists():
        found = shutil.which("hipcc")
        if not found:
            return {}, "hipcc not found"
        hipcc = Path(found)

    with tempfile.TemporaryDirectory(prefix="r16c_isa_") as td:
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
            return {}, f"hipcc failed rc={p.returncode}:\n{p.stderr[-1200:]}"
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

    stats: Dict[str, IsaStats] = {}
    for m in re.finditer(r"^(_Z\S+):\s*; @\1\n(.*?)(?=\n\.Lfunc_end\d+:)", txt, re.M | re.S):
        kname, body = m.group(1), m.group(2)
        if "imma_gr_finish_up_128cta_rN_kernel" not in kname:
            continue
        md = meta.get(kname)
        if not md:
            continue
        insns = [ln.strip() for ln in body.splitlines() if ln.strip() and not ln.strip().startswith((".", ";"))]
        flat_all = sum(1 for ln in insns if re.match(r"^flat_(?:load|store|atomic)\w*\b", ln))
        s_trap = sum(1 for ln in insns if re.match(r"^s_trap\b", ln))
        v_rcp = sum(1 for ln in insns if re.match(r"^v_rcp_f32(?:_e32|_e64)?\b", ln))
        v_div_fix = sum(1 for ln in insns if re.match(r"^v_div_fixup_f32\b", ln))
        stats[kname] = IsaStats(
            name=kname,
            vgpr=md["vgpr"],
            sgpr=md["sgpr"],
            vgpr_spill=md["vgpr_spill"],
            sgpr_spill=md["sgpr_spill"],
            priv=md["priv"],
            lds=md["lds"],
            flat_all=flat_all,
            s_trap=s_trap,
            v_rcp_f32=v_rcp,
            v_div_fixup_f32=v_div_fix,
        )
    return stats, ""


# ---------------------------------------------------------------------------
# R5: Self-contained clean golden fixture + 12 adversarial single-fault mutants
# ---------------------------------------------------------------------------

GOLDEN_IMMA_REPACK = r"""
#if defined(__MUSA_BUILD__) || defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
__device__ __forceinline__ float imma_block_max_256_shfl(float v, float* sw) {
    const int tid = int(threadIdx.x);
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

__device__ __forceinline__ uint32_t imma_block_sum_u_256_shfl(uint32_t v, uint32_t* sw) {
    const int tid = int(threadIdx.x);
    v += __shfl_xor_sync(0xffffffffu, v, 16);
    v += __shfl_xor_sync(0xffffffffu, v, 8);
    v += __shfl_xor_sync(0xffffffffu, v, 4);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    if ((tid & 31) == 0) sw[tid >> 5] = v;
    __syncthreads();
    return ((sw[0] + sw[1]) + (sw[2] + sw[3])) + ((sw[4] + sw[5]) + (sw[6] + sw[7]));
}

template <int R, bool IS_U4_UP, bool UPDATE_R>
__global__ void __launch_bounds__(256, 4)
imma_gr_finish_up_128cta_rN_kernel(const float* __restrict__ partials,
                                   const float* __restrict__ wd_scales,
                                   float down_out_scale, int down_n_pad,
                                   float* __restrict__ gr_lo,
                                   float* __restrict__ out_inj, bool fused_inj,
                                   const uint4* __restrict__ w_up,
                                   const float* __restrict__ wu_scales,
                                   const uint32_t* __restrict__ wu_sums,
                                   const float* __restrict__ gr_xn,
                                   float* __restrict__ out_mixed,
                                   float* __restrict__ r_io,
                                   const float* __restrict__ prev_ao,
                                   const float* __restrict__ prev_inj,
                                   float up_out_scale, int hc_lr, int rows) {
    static_assert(R == 2 || R == 4 || R == 8);
    const int b16 = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    __shared__ union {
        uint32_t s_lo[R * 64];
        float s_mix[R * 64];
    } buf;
    __shared__ float s_lo_sc[R];
    __shared__ uint32_t s_lo_su[R];
    __shared__ float s_wmax[8];
    __shared__ uint32_t s_wsum[8];

    const float wds_tid = (tid < hc_lr) ? (wd_scales[tid] * down_out_scale) : 0.0f;
    const float wds_inj = (b16 == 0 && fused_inj && out_inj && tid < 4)
                              ? (wd_scales[hc_lr + tid] * down_out_scale)
                              : 0.0f;
    for (int r = 0; r < rows; ++r) {
        const float* pbase = partials + size_t(r) * 4u * size_t(down_n_pad);
        if (b16 == 0 && fused_inj && out_inj && tid < 4) {
            const int mr_inj = hc_lr + tid;
            const float sum4_inj = pbase[0 * size_t(down_n_pad) + size_t(mr_inj)]
                                 + pbase[1 * size_t(down_n_pad) + size_t(mr_inj)]
                                 + pbase[2 * size_t(down_n_pad) + size_t(mr_inj)]
                                 + pbase[3 * size_t(down_n_pad) + size_t(mr_inj)];
            out_inj[size_t(r) * 4u + size_t(tid)] = sum4_inj * wds_inj;
        }
        float y = 0.0f;
        if (tid < hc_lr) {
            const float sum4 = pbase[0 * size_t(down_n_pad) + size_t(tid)]
                             + pbase[1 * size_t(down_n_pad) + size_t(tid)]
                             + pbase[2 * size_t(down_n_pad) + size_t(tid)]
                             + pbase[3 * size_t(down_n_pad) + size_t(tid)];
            const float v = (sum4 * wds_tid) * 0.25f;
            y = v / (1.0f + __expf(-v));
            if (b16 == 0 && gr_lo) gr_lo[size_t(r) * size_t(hc_lr) + size_t(tid)] = y;
        }
        const float row_amax = imma_block_max_256_shfl(fabsf(y), s_wmax);
        const float lo_sc = ((row_amax > 0.0f) ? (row_amax * (1.0f / 127.0f)) : 0.0f) * up_out_scale;
        const float lo_inv = (row_amax > 0.0f) ? (127.0f / row_amax) : 0.0f;
        uint32_t u = 0u;
        if (tid < hc_lr) {
            u = (row_amax > 0.0f) ? uint32_t(max(-127, min(127, __float2int_rn(y * lo_inv))) + 128) : 128u;
        }
        const uint32_t b0 = u & 0xFFu;
        const uint32_t b1 = __shfl_xor_sync(0xffffffffu, b0, 1);
        const uint32_t b2 = __shfl_xor_sync(0xffffffffu, b0, 2);
        const uint32_t b3 = __shfl_xor_sync(0xffffffffu, b0, 3);
        if (tid < hc_lr && (tid & 3) == 0) {
            buf.s_lo[r * 64 + (tid >> 2)] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
        }
        const uint32_t lo_su = imma_block_sum_u_256_shfl(u, s_wsum);
        if (tid == 0) {
            s_lo_sc[r] = lo_sc;
            s_lo_su[r] = lo_su;
        }
    }
    if (rows < R) {
        for (int r = rows; r < R; ++r) {
            if (tid < 64) buf.s_lo[r * 64 + tid] = 0x80808080u;
        }
        if (tid < R && tid >= rows) {
            s_lo_sc[tid] = 0.0f;
            s_lo_su[tid] = 0u;
        }
    }
    const int c = tid >> 6;
    const int l64 = tid & 63;
    const int row16 = l64 >> 2;
    const int k4 = l64 & 3;
    const int b64 = b16 >> 2;
    const int sub16 = b16 & 3;
    const int loff = sub16 * 64 + l64;
    const int d = b16 * 16 + row16;
    if constexpr (UPDATE_R) {
        if (k4 < rows) {
            const float gw = 2.0f * (1.0f / (1.0f + expf(-prev_inj[size_t(k4) * 4u + size_t(c)] * 0.25f)));
            const float ao = prev_ao[size_t(k4) * 2048u + size_t(d)];
            const size_t r_off = (size_t(k4) * 4u + size_t(c)) * 2048u + size_t(d);
            r_io[r_off] = fmaf(ao, gw, r_io[r_off]);
        }
        if constexpr (R == 8) {
            const int r2 = 4 + k4;
            if (r2 < rows) {
                const float gw = 2.0f * (1.0f / (1.0f + expf(-prev_inj[size_t(r2) * 4u + size_t(c)] * 0.25f)));
                const float ao = prev_ao[size_t(r2) * 2048u + size_t(d)];
                const size_t r_off = (size_t(r2) * 4u + size_t(c)) * 2048u + size_t(d);
                r_io[r_off] = fmaf(ao, gw, r_io[r_off]);
            }
        }
    }
    __syncthreads();
    unsigned int a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
    unsigned int a4 = 0u, a5 = 0u, a6 = 0u, a7 = 0u;
    if constexpr (IS_U4_UP) {
        const int k128 = hc_lr >> 7;
        if (k128 > 0) {
            const uint4* wp = w_up + size_t(c * 32 + b64) * size_t(k128) * 256u + size_t(loff);
            auto dp_u4_row = [](uint4 wv, const uint32_t* xp, unsigned int& a) {
                a = __dp4a(wv.x & 0x0F0F0F0Fu, xp[0],  a); a = __dp4a((wv.x >> 4) & 0x0F0F0F0Fu, xp[4],  a);
                a = __dp4a(wv.y & 0x0F0F0F0Fu, xp[8],  a); a = __dp4a((wv.y >> 4) & 0x0F0F0F0Fu, xp[12], a);
                a = __dp4a(wv.z & 0x0F0F0F0Fu, xp[16], a); a = __dp4a((wv.z >> 4) & 0x0F0F0F0Fu, xp[20], a);
                a = __dp4a(wv.w & 0x0F0F0F0Fu, xp[24], a); a = __dp4a((wv.w >> 4) & 0x0F0F0F0Fu, xp[28], a);
            };
            uint4 w_cur = wp[0];
            for (int kt = 0; kt < k128; ++kt) {
                const uint4 w_nxt = (kt + 1 < k128) ? wp[size_t(kt + 1) * 256u] : make_uint4(0u, 0u, 0u, 0u);
                const int off = kt * 32 + k4;
                dp_u4_row(w_cur, buf.s_lo + 0 * 64 + off, a0);
                dp_u4_row(w_cur, buf.s_lo + 1 * 64 + off, a1);
                if constexpr (R >= 4) { dp_u4_row(w_cur, buf.s_lo + 2 * 64 + off, a2); dp_u4_row(w_cur, buf.s_lo + 3 * 64 + off, a3); }
                if constexpr (R == 8) {
                    dp_u4_row(w_cur, buf.s_lo + 4 * 64 + off, a4); dp_u4_row(w_cur, buf.s_lo + 5 * 64 + off, a5);
                    dp_u4_row(w_cur, buf.s_lo + 6 * 64 + off, a6); dp_u4_row(w_cur, buf.s_lo + 7 * 64 + off, a7);
                }
                w_cur = w_nxt;
            }
        }
    } else {
        const int k64 = hc_lr >> 6;
        if (k64 > 0) {
            const uint4* wp = w_up + size_t(c * 32 + b64) * size_t(k64) * 256u + size_t(loff);
            auto dp_u8_row = [](uint4 wv, const uint32_t* xp, unsigned int& a) {
                a = __dp4a(wv.x, xp[0], a); a = __dp4a(wv.y, xp[4],  a);
                a = __dp4a(wv.z, xp[8], a); a = __dp4a(wv.w, xp[12], a);
            };
            uint4 w_cur = wp[0];
            for (int kt = 0; kt < k64; ++kt) {
                const uint4 w_nxt = (kt + 1 < k64) ? wp[size_t(kt + 1) * 256u] : make_uint4(0u, 0u, 0u, 0u);
                const int off = kt * 16 + k4;
                dp_u8_row(w_cur, buf.s_lo + 0 * 64 + off, a0);
                dp_u8_row(w_cur, buf.s_lo + 1 * 64 + off, a1);
                if constexpr (R >= 4) { dp_u8_row(w_cur, buf.s_lo + 2 * 64 + off, a2); dp_u8_row(w_cur, buf.s_lo + 3 * 64 + off, a3); }
                if constexpr (R == 8) {
                    dp_u8_row(w_cur, buf.s_lo + 4 * 64 + off, a4); dp_u8_row(w_cur, buf.s_lo + 5 * 64 + off, a5);
                    dp_u8_row(w_cur, buf.s_lo + 6 * 64 + off, a6); dp_u8_row(w_cur, buf.s_lo + 7 * 64 + off, a7);
                }
                w_cur = w_nxt;
            }
        }
    }
    auto shfl4 = [](unsigned int& v) {
        v += __shfl_xor_sync(0xffffffffu, v, 1);
        v += __shfl_xor_sync(0xffffffffu, v, 2);
    };
    shfl4(a0); shfl4(a1);
    if constexpr (R >= 4) { shfl4(a2); shfl4(a3); }
    if constexpr (R == 8) { shfl4(a4); shfl4(a5); shfl4(a6); shfl4(a7); }
    __syncthreads();
    if (k4 == 0) {
        const int mr = c * 2048 + d;
        const uint32_t wu_su = wu_sums[mr];
        const float wu_sc = wu_scales[mr];
        auto store_stream = [&](int r, uint32_t dot) {
            if (r >= rows) return;
            const float lo_sc = s_lo_sc[r];
            const uint32_t lo_su = s_lo_su[r];
            int32_t sd;
            if constexpr (IS_U4_UP) {
                sd = int32_t(dot - (wu_su << 7) - (lo_su << 3) + (uint32_t(hc_lr) << 10));
            } else {
                sd = int32_t(dot - ((wu_su + lo_su) << 7) + uint32_t(hc_lr) * 16384u);
            }
            const float gate = float(sd) * (wu_sc * lo_sc);
            const float sig = 1.0f / (1.0f + __expf(-gate));
            if ((c & 1) == 0) {
                const float xv = gr_xn[(size_t(r) * 4u + size_t(c)) * 2048u + size_t(d)];
                buf.s_mix[(r * 16 + row16) * 4 + c] = fmaf(xv, sig, 0.0f);
            } else {
                buf.s_mix[(r * 16 + row16) * 4 + c] = sig;
            }
        };
        store_stream(0, a0); store_stream(1, a1);
        if constexpr (R >= 4) { store_stream(2, a2); store_stream(3, a3); }
        if constexpr (R == 8) { store_stream(4, a4); store_stream(5, a5); store_stream(6, a6); store_stream(7, a7); }
    }
    __syncthreads();
    if (c == 0 && k4 == 0) {
        for (int r = 0; r < R; ++r) {
            if (r < rows) {
                const float* m4 = &buf.s_mix[(r * 16 + row16) * 4];
                const float xv1 = gr_xn[(size_t(r) * 4u + 1u) * 2048u + size_t(d)];
                const float xv3 = gr_xn[(size_t(r) * 4u + 3u) * 2048u + size_t(d)];
                const float mh01 = fmaf(xv1, m4[1], m4[0]);
                const float mh23 = fmaf(xv3, m4[3], m4[2]);
                out_mixed[size_t(r) * 2048u + size_t(d)] = (mh01 + mh23) * 0.25f;
            }
        }
    }
}

#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
static inline bool imma_rocm_parse_u8_gr_fuse_finish_env(const char* v) noexcept {
    if (!v || !*v) return true;
    if (v[0] == '1' && v[1] == '\0') return true;
    if (v[0] == '0' && v[1] == '\0') return false;
    std::fprintf(stderr, "FATAL: invalid HERD_ROCM_U8_GR_FUSE_FINISH='%s' (expected '0' or '1')\n", v);
    std::abort();
}

static inline bool imma_rocm_u8_gr_fuse_finish_enabled() noexcept {
    static const bool enabled = imma_rocm_parse_u8_gr_fuse_finish_env(std::getenv("HERD_ROCM_U8_GR_FUSE_FINISH"));
    return enabled;
}
#endif

bool imma_gr_fused_norm_down_and_up_gate_mean(int rows) {
    static const bool gr_fuse_finish = []() noexcept -> bool {
        const char* v = std::getenv("HERD_MUSA_GR_FUSE_FINISH");
        if (!v) {
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
            return imma_rocm_u8_gr_fuse_finish_enabled();
#else
            return false;
#endif
        }
        if (v[0] == '0' && v[1] == '\0') {
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
            (void)imma_rocm_u8_gr_fuse_finish_enabled();
#endif
            return false;
        }
        if (v[0] == '1' && v[1] == '\0') {
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
            return imma_rocm_u8_gr_fuse_finish_enabled();
#else
            return true;
#endif
        }
        std::fprintf(stderr, "FATAL: invalid HERD_MUSA_GR_FUSE_FINISH='%s' (expected '0' or '1')\n", v);
        std::abort();
    }();
    if (gr_fuse_finish) {
        imma_gr_finish_up_128cta_rN_kernel<8, false, false><<<128u, 256>>>();
        imma_gr_finish_up_128cta_rN_kernel<4, false, false><<<128u, 256>>>();
        imma_gr_finish_up_128cta_rN_kernel<2, false, false><<<128u, 256>>>();
    } else {
        imma_gr_finish_lo_quant_kernel<<<unsigned(rows), 256>>>();
    }
    return true;
}
#endif
"""


def _sub_once(text: str, pattern: str, repl: str) -> str:
    out, n = re.subn(pattern, repl, text, count=1, flags=re.S)
    assert n == 1, f"mutant pattern did not match exactly once: {pattern!r} (matched {n})"
    return out


class TestWaveR16CU8GrFuseFinish(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.raw_src = IMMA_REPACK_HIP.read_text()

    def test_00_cct_table_integrity(self) -> None:
        """Audit CCT spec table covers all ordered requirements with distinct non-empty subsets."""
        seen_subsets = set()
        covered = set()
        for row in CCT_SPEC_TABLE:
            self.assertTrue(row.subset)
            self.assertNotIn(row.subset, seen_subsets, f"duplicate subset in {row.cid}")
            seen_subsets.add(row.subset)
            # Enforce order matches ORDERED_REQS
            idxs = [ORDERED_REQS.index(r) for r in row.subset]
            self.assertEqual(idxs, sorted(idxs), f"subset out of precedence order in {row.cid}")
            covered.update(row.subset)
        self.assertEqual(covered, set(ORDERED_REQS))

    def test_01_r1_4mode_env_failclosed_and_musa_zero_regression(self) -> None:
        """[CCT_01 {R1}]: 4-mode balance, 0 MUSA leak, live 10-coord HIP + 4-coord MUSA env probes."""
        findings, pp = audit_r1_static(self.raw_src)
        findings.extend(run_live_env_probes(pp))
        self.assertEqual(
            findings, [],
            "R1 findings:\n" + "\n".join(f"  {f.rule}: {f.detail}" for f in findings),
        )

    def test_02_r2_structural_no_multicta_race_and_zero_rcpf(self) -> None:
        """[CCT_02 {R1, R2}]: b16==0 global write guards, rows<R padding, zero forbidden rcp."""
        _, pp = audit_r1_static(self.raw_src)
        findings = audit_r2_structural(pp["HIP_DEVICE"])
        self.assertEqual(
            findings, [],
            "R2 findings:\n" + "\n".join(f"  {f.rule}: {f.detail}" for f in findings),
        )

    def test_03_r3_live_cpp20_256t_asan_ubsan_0ulp_parity(self) -> None:
        """[CCT_03 {R1, R2, R3}]: Live 256T ASan+UBSan 0-ULP parity across 12 Algorithm G witnesses."""
        _, pp = audit_r1_static(self.raw_src)
        findings = run_live_256t_parity(pp["HIP_DEVICE"])
        self.assertEqual(
            findings, [],
            "R3 findings:\n" + "\n".join(f"  {f.rule}: {f.detail}" for f in findings),
        )

    def test_04_r4_live_gfx1030_isa_hard_gates(self) -> None:
        """[CCT_04 {R1, R2, R4}]: Live hipcc gfx1030 ISA gates on all 6 production U8 fused finish+up kernels."""
        stats, err = compile_gfx1030_isa(IMMA_REPACK_HIP)
        self.assertEqual(err, "", f"R4 hipcc compile error:\n{err}")
        targets = (
            ("U8_R2_UPD0", r"ILi2ELb0ELb0(?:ELb0)*EE$"),
            ("U8_R2_UPD1", r"ILi2ELb0ELb1(?:ELb0)*EE$"),
            ("U8_R4_UPD0", r"ILi4ELb0ELb0(?:ELb0)*EE$"),
            ("U8_R4_UPD1", r"ILi4ELb0ELb1(?:ELb0)*EE$"),
            ("U8_R8_UPD0", r"ILi8ELb0ELb0(?:ELb0)*EE$"),
            ("U8_R8_UPD1", r"ILi8ELb0ELb1(?:ELb0)*EE$"),
        )
        for label, suffix in targets:
            matched = [(k, v) for k, v in stats.items() if re.search(suffix, k.split("EvPK")[0] if "EvPK" in k else k)]
            self.assertEqual(
                len(matched), 1,
                f"R4 missing/ambiguous kernel {label} ({suffix}), found={list(stats.keys())}",
            )
            _, st = matched[0]
            with self.subTest(kernel=label, mangled=st.name):
                self.assertLessEqual(st.vgpr, 64, f"{label}: vgpr={st.vgpr} > 64")
                self.assertEqual(st.vgpr_spill, 0, f"{label}: vgpr_spill={st.vgpr_spill}")
                self.assertEqual(st.sgpr_spill, 0, f"{label}: sgpr_spill={st.sgpr_spill}")
                self.assertEqual(st.priv, 0, f"{label}: priv={st.priv}")
                self.assertEqual(st.flat_all, 0, f"{label}: flat_all={st.flat_all}")
                self.assertEqual(st.s_trap, 0, f"{label}: s_trap={st.s_trap}")
                self.assertLessEqual(st.lds, 2560, f"{label}: lds={st.lds} > 2560")
                self.assertLessEqual(
                    st.v_rcp_f32, st.v_div_fixup_f32,
                    f"{label}: bare v_rcp_f32={st.v_rcp_f32} > v_div_fixup_f32={st.v_div_fixup_f32}",
                )

    def test_05_r5_adversarial_14_mutant_kill_matrix(self) -> None:
        """[CCT_05 {R1..R5}]: 0 FP on clean golden fixture + 14/14 non-equivalent static & live mutants killed."""
        # 1. Verify clean golden fixture has 0 false positives across R1 + live env + R2 + live 256T
        g_r1, g_pp = audit_r1_static(GOLDEN_IMMA_REPACK)
        self.assertEqual(g_r1, [], f"Golden R1 FP: {g_r1}")
        self.assertEqual(run_live_env_probes(g_pp), [], "Golden live env FP")
        self.assertEqual(audit_r2_structural(g_pp["HIP_DEVICE"]), [], "Golden R2 FP")
        self.assertEqual(run_live_256t_parity(g_pp["HIP_DEVICE"]), [], "Golden R3 256T FP")

        def eval_r1_all(src: str) -> List[Finding]:
            fs, pp = audit_r1_static(src)
            fs.extend(run_live_env_probes(pp))
            return fs

        def eval_r2(src: str) -> List[Finding]:
            _, pp = audit_r1_static(src)
            return audit_r2_structural(pp["HIP_DEVICE"])

        def eval_r2_and_r3(src: str) -> List[Finding]:
            _, pp = audit_r1_static(src)
            fs = audit_r2_structural(pp["HIP_DEVICE"])
            fs.extend(run_live_256t_parity(pp["HIP_DEVICE"]))
            return fs

        def eval_r3(src: str) -> List[Finding]:
            _, pp = audit_r1_static(src)
            return run_live_256t_parity(pp["HIP_DEVICE"])

        mutants: Sequence[Tuple[str, Callable[[], List[Finding]], str]] = (
            (
                "M01_LIVE_ROCM_ENV_INVALID_NO_ABORT",
                lambda: eval_r1_all(_sub_once(GOLDEN_IMMA_REPACK, r"std::fprintf\(stderr, \"FATAL: invalid HERD_ROCM_U8_GR_FUSE_FINISH[^;]+;\s*std::abort\(\);", "return false;")),
                "R1_ENV_INVALID_NO_ABORT",
            ),
            (
                "M02_LIVE_ROCM_ENV_DEFAULT_FALSE",
                lambda: eval_r1_all(_sub_once(GOLDEN_IMMA_REPACK, r"if \(!v \|\| !\*v\) return true;", "if (!v || !*v) return false;")),
                "R1_ENV_VALUE_MISMATCH",
            ),
            (
                "M03_LIVE_MUSA_DEFAULT_FLIPPED_TRUE",
                lambda: eval_r1_all(_sub_once(GOLDEN_IMMA_REPACK, r"#else\n            return false;\n#endif", "#else\n            return true;\n#endif")),
                "R1_MUSA_DEFAULT_REGRESSION",
            ),
            (
                "M04_ROCM_ENV_LEAKED_TO_MUSA",
                lambda: eval_r1_all(_sub_once(GOLDEN_IMMA_REPACK, r"#if defined\(STRATA_USE_HIP\) \|\| defined\(__HIP_PLATFORM_AMD__\)", "#if 1")),
                "R1_MUSA_LEAK",
            ),
            (
                "M05_DISPATCH_FORGETS_FUSE_FINISH_BRANCH",
                lambda: eval_r1_all(_sub_once(GOLDEN_IMMA_REPACK, r"imma_gr_finish_up_128cta_rN_kernel<8, false, false><<<128u, 256>>>\(\);", "imma_gr_finish_lo_quant_kernel<<<1, 256>>>();")),
                "R1_DISPATCH_MISSING_FUSED_CALL",
            ),
            (
                "M06_LIVE_256T_DROP_B16_ZERO_GUARD_GR_LO",
                lambda: eval_r2_and_r3(_sub_once(GOLDEN_IMMA_REPACK, r"if \(b16 == 0 && gr_lo\)", "if (gr_lo)")),
                "R3_256T_PARITY_FAIL",
            ),
            (
                "M07_LIVE_256T_DROP_B16_ZERO_GUARD_OUT_INJ",
                lambda: eval_r2_and_r3(
                    _sub_once(
                        _sub_once(GOLDEN_IMMA_REPACK, r"\(b16 == 0 && fused_inj && out_inj && tid < 4\)", "(fused_inj && out_inj && tid < 4)"),
                        r"if \(b16 == 0 && fused_inj && out_inj && tid < 4\)",
                        "if (fused_inj && out_inj && tid < 4)",
                    )
                ),
                "R3_256T_PARITY_FAIL",
            ),
            (
                "M08_LIVE_256T_ZERO_ROW_DIV_BY_ZERO",
                lambda: eval_r3(_sub_once(GOLDEN_IMMA_REPACK, r"const float lo_inv = \(row_amax > 0\.0f\) \? \(127\.0f / row_amax\) : 0\.0f;", "const float lo_inv = 127.0f / row_amax;")),
                "R3_256T_PARITY_FAIL",
            ),
            (
                "M09_LIVE_256T_DROP_OUT_INJ_WRITE",
                lambda: eval_r3(_sub_once(GOLDEN_IMMA_REPACK, r"out_inj\[size_t\(r\) \* 4u \+ size_t\(tid\)\] = sum4_inj \* wds_inj;", "(void)sum4_inj;")),
                "R3_256T_PARITY_FAIL",
            ),
            (
                "M10_LIVE_256T_DROP_UPDATE_R_HIGH4",
                lambda: eval_r3(_sub_once(GOLDEN_IMMA_REPACK, r"const int r2 = 4 \+ k4;\s*if \(r2 < rows\) \{[^}]+\}", "const int r2 = 4 + k4; (void)r2;")),
                "R3_256T_PARITY_FAIL",
            ),
            (
                "M11_LIVE_256T_WRONG_U8_BIAS_CONST",
                lambda: eval_r3(_sub_once(GOLDEN_IMMA_REPACK, r"uint32_t\(hc_lr\) \* 16384u", "uint32_t(hc_lr) * 1024u")),
                "R3_256T_PARITY_FAIL",
            ),
            (
                "M12_KERNEL_INJECT_RCPF_APPROX",
                lambda: eval_r2(_sub_once(GOLDEN_IMMA_REPACK, r"1\.0f / \(1\.0f \+ __expf\(-gate\)\)", "__builtin_amdgcn_rcpf(1.0f + __expf(-gate))")),
                "R2_FORBIDDEN_RCPF",
            ),
            (
                "M13_LIVE_CROSS_ENV_SWALLOWS_INVALID_ROCM",
                lambda: eval_r1_all(_sub_once(GOLDEN_IMMA_REPACK, r"\(void\)imma_rocm_u8_gr_fuse_finish_enabled\(\);", "/* swallowed invalid ROCm env */")),
                "R1_CROSS_ENV_INVALID_NO_ABORT",
            ),
            (
                "M14_KERNEL_DROP_UNION_WAR_BARRIER",
                lambda: eval_r2(_sub_once(GOLDEN_IMMA_REPACK, r"if constexpr \(R == 8\) \{ shfl4\(a4\); shfl4\(a5\); shfl4\(a6\); shfl4\(a7\); \}\n    __syncthreads\(\);", "if constexpr (R == 8) { shfl4(a4); shfl4(a5); shfl4(a6); shfl4(a7); }\n    /* dropped WAR barrier */")),
                "R2_MISSING_UNION_BARRIER",
            ),
        )
        self.assertEqual(len(mutants), 14)
        for mid, fn, exp_rule in mutants:
            with self.subTest(mutant=mid):
                res = fn()
                rules = [f.rule for f in res]
                self.assertTrue(
                    any(r == exp_rule for r in rules),
                    f"Mutant {mid} NOT killed by {exp_rule}; got={res}",
                )


if __name__ == "__main__":
    unittest.main()
