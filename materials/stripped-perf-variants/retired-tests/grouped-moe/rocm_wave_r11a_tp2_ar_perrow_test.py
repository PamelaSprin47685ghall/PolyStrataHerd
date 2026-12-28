#!/usr/bin/env python3
"""
Adversarial Constrained Combinatorial Testing (CCT) + Algorithm G Coordinates +
Live g++ Subprocess Fail-Closed Env Probe + Live hipcc gfx1030 ISA Audit +
Dual-Rank Per-Row Ping-Pong / Out-of-Order CTA / 0*NaN Mathematical Oracle +
14-Mutant Kill Matrix for Wave R11-A (`musa_sym_tp2.hip` Per-Row 1-Launch FP16 AllReduce).

Ordered Requirements (N = 5, preserving precedence & dependency order):
  1. R1_RUNTIME_LIFECYCLE_AND_ENV_FAILCLOSED
     - `SymTp2Runtime` holds `ar_done_cnt[2]`, `kSymTp2PerRowMaxRows == 16`,
       `kSymTp2PerRowFlagStride >= 16` (64B cacheline stride, zero false sharing).
     - `sym_tp2_init_runtime` allocates HIP `ar_flag[d][s]` >= 16 * 64 = 1024 B coherent host
       memory and initializes `ar_done_cnt[d]` (cudaMalloc + cudaMemset 0, rollback on failure).
     - `sym_tp2_cleanup_impl` frees and nulls `ar_done_cnt[d]` on BOTH HIP and non-HIP paths.
     - `HERD_ROCM_SYM_TP2_AR_PERROW_MAX_ROWS` fail-closed parser verified via live `g++`
       subprocess probe: unset/"" -> 16, "0" -> 0, "1".."16" -> N, invalid values
       ("-1", "17", "abc", "01", "00", "4x", " 4") -> SIGABRT.
  2. R2_PERROW_KERNELS_CONCURRENCY_AND_ZERO_DEADLOCK
     - Both `sym_tp2_allreduce_perrow_fp16_kernel` and
       `sym_tp2_moe_combine_ar_gr_write_perrow_fp16_kernel` exist under HIP_DEVICE and stay
       isolated from MUSA_DEVICE.
     - Read `seq = (*local_seq) + 1u` & `slot = (seq - 1u) & 1u` at kernel entry before writes.
     - Per-row flag offset uses `row * stride` (stride >= 16 uint32 = 64B) with ping-pong slot.
     - Full-CTA `__threadfence_system()` + convergent `__syncthreads()` AFTER peer_inbox write
       and BEFORE `sym_tp2_store_flag_rel`.
     - Convergent `__syncthreads()` AFTER `sym_tp2_wait_flag_backoff` and BEFORE peer pull,
       which MUST use 128-bit coherent/volatile `sym_tp2_ld_vol_u4`.
     - Register-resident local values: combine kernel uses ZERO `local_tmp` VRAM traffic and
       explicitly guards `eid >= 0` (immune to `0 * NaN`).
     - Post-output convergent `__syncthreads()` followed by Last-CTA
       `atomicAdd(local_done_cnt, 1u) == uint32_t(rows - 1)` (with optional `rows == 1` fast
       path) that resets `*local_done_cnt = 0u` and advances `*local_seq = seq`.
       Strictly forbids early CTA-0 `*local_seq = seq` updates (startup race!).
  3. R3_HOST_DISPATCH_GATES_AND_PINGPONG_CCT
     - `sym_tp2_allreduce_f32_inplace` and `sym_tp2_moe_combine_allreduce_gr_write` dispatch
       Per-Row 1-launch (`grid = rows, block = 256`) ONLY when HIP FP16 is active,
       `perrow_max > 0`, `rows <= perrow_max`, `n_vec8 <= 256` (`dim <= 2048`),
       `rt.ar_done_cnt[rank]` is non-null, and (for combine) `aligned16` holds.
     - Preserves `sym_tp2_rocm_ar_fp16_1cta_max_rows()` and legacy 1-CTA / 3-launch fallback
       for `rows == 17`, `dim == 4096`, `perrow_max == 0`, `aligned16 == False`, or `ar_fp16 == False`.
     - Verified by Algorithm G CCT dispatch matrix + dual-rank mixed-path Ping-Pong / OOO-CTA /
       Graph-Replay / `0 * NaN` / unaligned `tap_out` oracle.
  4. R4_LIVE_GFX1030_ISA_BUDGET
     - Live `/opt/rocm/bin/hipcc -O3 -std=c++20 --offload-arch=gfx1030 -S --cuda-device-only`
       audit confirms both Per-Row kernels exist and meet:
       `vgpr <= 48`, `spill == 0`, `priv == 0`, `lds == 0`, 128-bit coherent `glc` load,
       `global_load_dwordx4 > 0`, `global_atomic_add` present, `s_barrier >= 3`, and
       `buffer_gl0_inv` / `buffer_gl1_inv` present.
  5. R5_ADVERSARIAL_14_MUTANT_KILL_MATRIX
     - 14 single-fault adversarial mutants targeting classic DevOps shortcuts MUST achieve
       14/14 kills with 0 false positives on clean contract-compliant input.

Algorithm G Coordinate Axes:
  - Build mode   : {HIP_DEVICE, HIP_CXX_HOST, MUSA_DEVICE, MUSA_CXX_HOST}
  - Env values   : {unset, "", "0", "1", "4", "8", "16", "-1", "17", "abc", "01", "00", "4x", " 4"}
  - Dispatch CCT : rows({1,2,3,4,8,16,17}) x dim({1024,2048,4096}) x aligned16({T,F}) x
                   perrow_max({0,4,16}) x ar_fp16({F,T})
  - Runtime sim  : mixed sequence [perrow(16), 1cta(1), 3launch(17), perrow(8), perrow(16), perrow(3)]
                   x CTA completion order {asc, desc, interleaved} x Graph replay rounds (5x)
                   x NaN poison on eid=-1 x tap_out {None, aligned16, unaligned_p4}

Runnable command:
  PYTHONDONTWRITEBYTECODE=1 python3 -B \
    /home/kunweiz/PolyStrataHerd-rocm/features/grouped-moe/tests/rocm_wave_r11a_tp2_ar_perrow_test.py -v
"""

from __future__ import annotations

import math
import os
import re
import shutil
import signal
import struct
import subprocess
import tempfile
import unittest
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[3]
GM_SRC = REPO_ROOT / "features" / "grouped-moe" / "src"
UPSTREAM_INC = REPO_ROOT / "third_party" / "upstream" / "engine" / "include"
HIP_COMPAT_INC = UPSTREAM_INC / "strata" / "hip_compat"

SRC_SYM_TP2 = GM_SRC / "musa_sym_tp2.hip"

ORDERED_REQS: Tuple[str, ...] = (
    "R1_RUNTIME_LIFECYCLE_AND_ENV_FAILCLOSED",
    "R2_PERROW_KERNELS_CONCURRENCY_AND_ZERO_DEADLOCK",
    "R3_HOST_DISPATCH_GATES_AND_PINGPONG_CCT",
    "R4_LIVE_GFX1030_ISA_BUDGET",
    "R5_ADVERSARIAL_14_MUTANT_KILL_MATRIX",
)

COVERED_CCT_SUBSETS: Tuple[Tuple[str, ...], ...] = (
    ("R1_RUNTIME_LIFECYCLE_AND_ENV_FAILCLOSED",),
    ("R2_PERROW_KERNELS_CONCURRENCY_AND_ZERO_DEADLOCK",),
    ("R1_RUNTIME_LIFECYCLE_AND_ENV_FAILCLOSED", "R2_PERROW_KERNELS_CONCURRENCY_AND_ZERO_DEADLOCK"),
    ("R3_HOST_DISPATCH_GATES_AND_PINGPONG_CCT",),
    ("R1_RUNTIME_LIFECYCLE_AND_ENV_FAILCLOSED", "R3_HOST_DISPATCH_GATES_AND_PINGPONG_CCT"),
    ("R2_PERROW_KERNELS_CONCURRENCY_AND_ZERO_DEADLOCK", "R4_LIVE_GFX1030_ISA_BUDGET"),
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
}

K_AR_PERROW = "sym_tp2_allreduce_perrow_fp16_kernel"
K_COMB_PERROW = "sym_tp2_moe_combine_ar_gr_write_perrow_fp16_kernel"
ENV_PERROW = "HERD_ROCM_SYM_TP2_AR_PERROW_MAX_ROWS"


@dataclass(frozen=True)
class Finding:
    rule: str
    detail: str


# ---------------------------------------------------------------------------
# Comment stripper & strict build-mode preprocessor
# ---------------------------------------------------------------------------
def strip_comments(src: str) -> str:
    out: List[str] = []
    i, n = 0, len(src)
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


def _eval_pp_expr(expr: str, defines: Dict[str, int]) -> bool:
    expr = expr.strip()

    def repl_defined(m: re.Match[str]) -> str:
        name = m.group(1) or m.group(2)
        return "1" if name in defines else "0"

    s = re.sub(r"\bdefined\s*\(\s*(\w+)\s*\)|\bdefined\s+(\w+)", repl_defined, expr)
    s = re.sub(r"\b([A-Za-z_]\w*)\b", lambda m: str(defines.get(m.group(1), 0)), s)
    s = s.replace("&&", " and ").replace("||", " or ")
    s = re.sub(r"!(?!=)", " not ", s)
    try:
        return bool(eval(s, {"__builtins__": {}}, {}))
    except Exception:
        return False


def preprocess_mode(src: str, defines: Dict[str, int]) -> Tuple[str, List[str]]:
    lines = src.splitlines(keepends=True)
    # stack entries: (parent_active, branch_taken, cur_active)
    stack: List[Tuple[bool, bool, bool]] = []
    out: List[str] = []
    errors: List[str] = []
    for lineno, line in enumerate(lines, 1):
        m = re.match(r"^\s*#\s*(if|ifdef|ifndef|elif|else|endif)\b(.*)$", line)
        if not m:
            if not stack or stack[-1][2]:
                out.append(line)
            else:
                out.append("\n")
            continue
        kw, rest = m.group(1), m.group(2).strip()
        parent_active = True if not stack else stack[-1][2]
        if kw == "if":
            cond = _eval_pp_expr(rest, defines) if parent_active else False
            stack.append((parent_active, cond, parent_active and cond))
        elif kw == "ifdef":
            tok = rest.split()[0] if rest else ""
            cond = (tok in defines) if parent_active else False
            stack.append((parent_active, cond, parent_active and cond))
        elif kw == "ifndef":
            tok = rest.split()[0] if rest else ""
            cond = (tok not in defines) if parent_active else False
            stack.append((parent_active, cond, parent_active and cond))
        elif kw == "elif":
            if not stack:
                errors.append(f"L{lineno}: unmatched #elif")
                continue
            p_act, taken, _ = stack.pop()
            cond = (not taken and _eval_pp_expr(rest, defines)) if p_act else False
            stack.append((p_act, taken or cond, p_act and cond))
        elif kw == "else":
            if not stack:
                errors.append(f"L{lineno}: unmatched #else")
                continue
            p_act, taken, _ = stack.pop()
            cur = p_act and (not taken)
            stack.append((p_act, True, cur))
        elif kw == "endif":
            if not stack:
                errors.append(f"L{lineno}: unmatched #endif")
                continue
            stack.pop()
        out.append("\n")
    if stack:
        errors.append(f"unclosed preprocessor conditionals: depth={len(stack)}")
    return "".join(out), errors


def extract_braced_block(text: str, open_brace_idx: int) -> str:
    assert text[open_brace_idx] == "{"
    depth = 0
    in_str = False
    in_chr = False
    i = open_brace_idx
    n = len(text)
    while i < n:
        ch = text[i]
        if in_str:
            if ch == "\\" and i + 1 < n:
                i += 2
                continue
            if ch == '"':
                in_str = False
        elif in_chr:
            if ch == "\\" and i + 1 < n:
                i += 2
                continue
            if ch == "'":
                in_chr = False
        else:
            if ch == '"':
                in_str = True
            elif ch == "'":
                in_chr = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    return text[open_brace_idx : i + 1]
        i += 1
    raise ValueError("unbalanced braces")


def extract_function(code: str, name: str) -> Optional[Tuple[str, str]]:
    """Return (full_signature_plus_body, body_only) for function/kernel `name`."""
    pat = re.compile(rf"\b{re.escape(name)}\s*\(")
    for m in pat.finditer(code):
        # Match balanced parameter list
        i = m.end() - 1
        pdepth = 0
        while i < len(code):
            if code[i] == "(":
                pdepth += 1
            elif code[i] == ")":
                pdepth -= 1
                if pdepth == 0:
                    break
            i += 1
        if pdepth != 0:
            continue
        # Skip trailing qualifiers (noexcept, const, attributes)
        j = i + 1
        while j < len(code) and code[j] in " \t\r\n":
            j += 1
        rest = code[j:]
        m_qual = re.match(r"^(?:(?:noexcept|const|override|final)\s*)*\{", rest)
        if not m_qual:
            continue
        brace_idx = j + m_qual.end() - 1
        body = extract_braced_block(code, brace_idx)
        # Walk back to start of line/declaration
        line_start = code.rfind("\n", 0, m.start()) + 1
        full = code[line_start : brace_idx + len(body)]
        return full, body
    return None


def extract_struct_body(code: str, struct_name: str) -> Optional[str]:
    m = re.search(rf"\bstruct\s+{re.escape(struct_name)}\s*\{{", code)
    if not m:
        return None
    return extract_braced_block(code, m.end() - 1)


def find_constexpr_int(code: str, name: str) -> Optional[int]:
    m = re.search(rf"\bconstexpr\s+(?:int|size_t|uint32_t)\s+{re.escape(name)}\s*=\s*(\d+)\s*;", code)
    return int(m.group(1)) if m else None


# ---------------------------------------------------------------------------
# R1 Auditor: Runtime Struct, Lifecycle (init/cleanup), Flag Stride, Env Helper
# ---------------------------------------------------------------------------
def audit_r1_runtime_and_env(raw_src: str) -> List[Finding]:
    findings: List[Finding] = []
    clean = strip_comments(raw_src)
    hip_host, errs_h = preprocess_mode(clean, MODES["HIP_CXX_HOST"])
    musa_host, errs_m = preprocess_mode(clean, MODES["MUSA_CXX_HOST"])
    for e in errs_h:
        findings.append(Finding("R1_PP_HIP_HOST", e))
    for e in errs_m:
        findings.append(Finding("R1_PP_MUSA_HOST", e))
    if findings:
        return findings

    # 1. Constants & Runtime struct
    max_rows_c = find_constexpr_int(hip_host, "kSymTp2PerRowMaxRows")
    if max_rows_c is not None and max_rows_c != 16:
        findings.append(Finding("R1_PERROW_MAX_ROWS_CONST", f"kSymTp2PerRowMaxRows={max_rows_c}, expected 16"))

    stride_c = find_constexpr_int(hip_host, "kSymTp2PerRowFlagStride")
    if stride_c is None:
        findings.append(Finding("R1_FLAG_STRIDE_CONST_MISSING", "missing constexpr kSymTp2PerRowFlagStride (>= 16)"))
    elif stride_c < 16:
        findings.append(Finding("R1_FLAG_STRIDE_TOO_SMALL", f"kSymTp2PerRowFlagStride={stride_c} < 16 (64B cacheline)"))

    rt_body = extract_struct_body(hip_host, "SymTp2Runtime")
    if not rt_body:
        findings.append(Finding("R1_RUNTIME_STRUCT_MISSING", "SymTp2Runtime not found"))
    elif not re.search(r"\buint32_t\s*\*\s*ar_done_cnt\s*\[\s*2\s*\]", rt_body):
        findings.append(Finding("R1_AR_DONE_CNT_FIELD_MISSING", "SymTp2Runtime missing uint32_t* ar_done_cnt[2]"))

    # 2. sym_tp2_init_runtime: ar_flag >= 1024B & ar_done_cnt alloc + memset 0
    init_fn = extract_function(hip_host, "sym_tp2_init_runtime")
    if not init_fn:
        findings.append(Finding("R1_INIT_MISSING", "sym_tp2_init_runtime not found"))
    else:
        _, ibody = init_fn
        # Check ar_flag allocation size >= 1024 B (must NOT be bare sizeof(uint32_t))
        m_flag_alloc = re.search(
            r"sym_tp2_alloc_coherent_host\s*\(\s*&rt\.ar_flag_host\s*\[\s*d\s*\]\s*\[\s*s\s*\]\s*,\s*&\w+\s*,\s*(sizeof\s*\([^)]+\)|[^,)]+)\s*\)",
            ibody,
        )
        if not m_flag_alloc:
            findings.append(Finding("R1_AR_FLAG_ALLOC_MISSING", "HIP ar_flag coherent host alloc not found"))
        else:
            sz_expr = m_flag_alloc.group(1).strip()
            # Resolve variable if assigned right before
            resolved_expr = sz_expr
            m_var = re.search(rf"\b{re.escape(sz_expr)}\s*=\s*([^;]+);", ibody) if re.fullmatch(r"\w+", sz_expr) else None
            if m_var:
                resolved_expr = m_var.group(1).strip()
            if re.fullmatch(r"sizeof\s*\(\s*uint32_t\s*\)", resolved_expr):
                findings.append(
                    Finding(
                        "R1_AR_FLAG_ALLOC_TOO_SMALL",
                        f"ar_flag allocated with `{resolved_expr}` (4 B), need >= 16*64=1024 B for per-row flags",
                    )
                )
            else:
                # Statically evaluate expression substituting known constants
                eval_s = resolved_expr
                eval_s = re.sub(r"sizeof\s*\(\s*uint32_t\s*\)", "4", eval_s)
                eval_s = re.sub(r"\bsize_t\s*\(([^)]+)\)", r"(\1)", eval_s)
                if max_rows_c is not None:
                    eval_s = re.sub(r"\bkSymTp2PerRowMaxRows\b", str(max_rows_c), eval_s)
                if stride_c is not None:
                    eval_s = re.sub(r"\bkSymTp2PerRowFlagStride\b", str(stride_c), eval_s)
                try:
                    nbytes = int(eval(eval_s, {"__builtins__": {}}, {}))
                    if nbytes < 1024:
                        findings.append(
                            Finding("R1_AR_FLAG_ALLOC_TOO_SMALL", f"ar_flag size evaluates to {nbytes} B < 1024 B")
                        )
                except Exception:
                    # Must at least reference PerRow stride/max_rows or >= 1024 literal
                    if not (
                        "kSymTp2PerRowFlagStride" in resolved_expr
                        or re.search(r"\b(?:1024|2048|4096)\b", resolved_expr)
                    ):
                        findings.append(
                            Finding(
                                "R1_AR_FLAG_ALLOC_UNVERIFIED",
                                f"ar_flag alloc size `{resolved_expr}` does not clearly allocate >= 1024 B",
                            )
                        )

        if not re.search(r"cudaMalloc\s*\(\s*&rt\.ar_done_cnt\s*\[\s*d\s*\]\s*,\s*sizeof\s*\(\s*uint32_t\s*\)\s*\)", ibody):
            findings.append(Finding("R1_AR_DONE_CNT_MALLOC_MISSING", "missing cudaMalloc(&rt.ar_done_cnt[d], sizeof(uint32_t))"))
        if not re.search(r"cudaMemset\s*\(\s*rt\.ar_done_cnt\s*\[\s*d\s*\]\s*,\s*0\s*,\s*sizeof\s*\(\s*uint32_t\s*\)\s*\)", ibody):
            findings.append(Finding("R1_AR_DONE_CNT_MEMSET_MISSING", "missing cudaMemset(rt.ar_done_cnt[d], 0, sizeof(uint32_t))"))

    # 3. sym_tp2_cleanup_impl: freed & nulled on BOTH HIP and MUSA paths
    for label, code_mode in (("HIP", hip_host), ("MUSA", musa_host)):
        cl_fn = extract_function(code_mode, "sym_tp2_cleanup_impl")
        if not cl_fn:
            findings.append(Finding(f"R1_CLEANUP_MISSING_{label}", f"sym_tp2_cleanup_impl missing in {label}"))
            continue
        _, cbody = cl_fn
        if not re.search(
            r"if\s*\(\s*rt\.ar_done_cnt\s*\[\s*d\s*\]\s*\)\s*\{[^}]*cudaFree\s*\(\s*rt\.ar_done_cnt\s*\[\s*d\s*\]\s*\)[^}]*rt\.ar_done_cnt\s*\[\s*d\s*\]\s*=\s*nullptr\s*;",
            cbody,
            re.S,
        ):
            findings.append(
                Finding(
                    f"R1_AR_DONE_CNT_CLEANUP_MISSING_{label}",
                    f"sym_tp2_cleanup_impl ({label}) missing cudaFree + nullptr reset for rt.ar_done_cnt[d]",
                )
            )

    # 4. Env helper present in HIP host, isolated from MUSA host
    if ENV_PERROW not in hip_host:
        findings.append(Finding("R1_ENV_VAR_MISSING", f"{ENV_PERROW} not referenced in HIP host code"))
    if ENV_PERROW in musa_host:
        findings.append(Finding("R1_ENV_LEAK_MUSA", f"{ENV_PERROW} leaked into MUSA build"))

    env_fn = extract_function(hip_host, "sym_tp2_rocm_ar_perrow_max_rows")
    if not env_fn:
        findings.append(Finding("R1_ENV_HELPER_MISSING", "sym_tp2_rocm_ar_perrow_max_rows() not found in HIP host"))
    else:
        _, ebody = env_fn
        parse_fn = extract_function(hip_host, "sym_tp2_parse_rocm_ar_perrow_max_rows_env_value")
        combined_env = (parse_fn[0] if parse_fn else "") + "\n" + ebody
        if "abort(" not in combined_env:
            findings.append(Finding("R1_ENV_NOT_FAIL_CLOSED", f"{ENV_PERROW} parser missing std::abort() on invalid value"))

    return findings


# ---------------------------------------------------------------------------
# Live g++ Subprocess Fail-Closed Env Probe
# ---------------------------------------------------------------------------
def run_live_perrow_env_probe(raw_src: str) -> List[str]:
    """Extract the real C++ env helper from musa_sym_tp2.hip, compile with g++, and test 14 env cases."""
    clean = strip_comments(raw_src)
    hip_host, pp_errs = preprocess_mode(clean, MODES["HIP_CXX_HOST"])
    if pp_errs:
        return [f"PP error: {e}" for e in pp_errs]

    parse_fn = extract_function(hip_host, "sym_tp2_parse_rocm_ar_perrow_max_rows_env_value")
    env_fn = extract_function(hip_host, "sym_tp2_rocm_ar_perrow_max_rows")
    if not env_fn:
        return ["sym_tp2_rocm_ar_perrow_max_rows() not found in musa_sym_tp2.hip"]

    max_rows_c = find_constexpr_int(hip_host, "kSymTp2PerRowMaxRows")
    const_decl = f"constexpr int kSymTp2PerRowMaxRows = {max_rows_c if max_rows_c is not None else 16};\n"

    snippet = const_decl
    if parse_fn:
        snippet += parse_fn[0] + "\n"
    snippet += env_fn[0] + "\n"

    harness = f"""
#include <cstdio>
#include <cstdlib>
#include <cstring>

{snippet}

int main() {{
    int v = sym_tp2_rocm_ar_perrow_max_rows();
    std::printf("%d\\n", v);
    return 0;
}}
"""
    gxx = shutil.which("g++") or shutil.which("clang++")
    if not gxx:
        return ["No host C++ compiler (g++/clang++) found"]

    cases: Tuple[Tuple[Optional[str], Optional[int], bool], ...] = (
        # (env_value, expected_int, expect_abort)
        (None, 16, False),
        ("", 16, False),
        ("0", 0, False),
        ("1", 1, False),
        ("4", 4, False),
        ("8", 8, False),
        ("16", 16, False),
        ("-1", None, True),
        ("17", None, True),
        ("abc", None, True),
        ("01", None, True),
        ("00", None, True),
        ("4x", None, True),
        (" 4", None, True),
    )

    errs: List[str] = []
    with tempfile.TemporaryDirectory(prefix="r11a_env_probe_") as td:
        cpp = Path(td) / "probe.cpp"
        exe = Path(td) / "probe"
        cpp.write_text(harness, encoding="utf-8")
        p = subprocess.run([gxx, "-std=c++20", "-O2", str(cpp), "-o", str(exe)], capture_output=True, text=True)
        if p.returncode != 0:
            return [f"Failed to compile env probe:\n{p.stderr}"]

        for val, exp_int, exp_abort in cases:
            env = os.environ.copy()
            env.pop(ENV_PERROW, None)
            if val is not None:
                env[ENV_PERROW] = val
            r = subprocess.run([str(exe)], env=env, capture_output=True, text=True, timeout=5)
            aborted = (r.returncode == -signal.SIGABRT) or (r.returncode == 128 + signal.SIGABRT)
            if exp_abort:
                if not aborted:
                    errs.append(
                        f"env={val!r}: expected SIGABRT, got rc={r.returncode} stdout={r.stdout!r} stderr={r.stderr!r}"
                    )
            else:
                if r.returncode != 0:
                    errs.append(f"env={val!r}: expected rc=0 & {exp_int}, got rc={r.returncode} stderr={r.stderr!r}")
                else:
                    try:
                        got = int(r.stdout.strip())
                    except ValueError:
                        errs.append(f"env={val!r}: non-integer stdout={r.stdout!r}")
                        continue
                    if got != exp_int:
                        errs.append(f"env={val!r}: expected {exp_int}, got {got}")
    return errs


# ---------------------------------------------------------------------------
# R2 Auditor: Per-Row Kernel Concurrency, Memory Ordering, Zero-Deadlock
# ---------------------------------------------------------------------------
def _audit_single_perrow_kernel(kname: str, full: str, body: str, is_combine: bool) -> List[Finding]:
    findings: List[Finding] = []

    # 1. Entry checks: row = blockIdx.x, bounds guard, seq & slot at top
    if not re.search(r"\bblockIdx\.x\b", body):
        findings.append(Finding("R2_ROW_FROM_BLOCKIDX", f"{kname}: must map row from blockIdx.x"))
    if not re.search(r"if\s*\(\s*row\s*>=\s*rows\s*\)\s*return\s*;", body):
        findings.append(Finding("R2_ROW_OOB_GUARD", f"{kname}: missing `if (row >= rows) return;`"))

    m_seq = re.search(r"\bseq\s*=\s*\(\s*\*local_seq\s*\)\s*\+\s*1u?\s*;", body)
    if not m_seq:
        findings.append(Finding("R2_ENTRY_SEQ_READ", f"{kname}: missing `seq = (*local_seq) + 1u;` at kernel entry"))
    m_slot = re.search(r"\bslot\s*=\s*\(\s*seq\s*-\s*1u?\s*\)\s*&\s*1u?\s*;", body)
    if not m_slot:
        findings.append(Finding("R2_PINGPONG_SLOT", f"{kname}: missing `slot = (seq - 1u) & 1u;`"))

    # 2. Combine-specific: ZERO local_tmp + explicit eid >= 0 guard (0 * NaN immunity)
    if is_combine:
        if re.search(r"\blocal_tmp\d?\b|\bltmp4?\b", full):
            findings.append(Finding("R2_COMBINE_LOCAL_TMP_FORBIDDEN", f"{kname}: must be register-resident with ZERO local_tmp"))
        if not re.search(r"if\s*\(\s*(?:eid|row_ids\s*\[\s*k\s*\])\s*>=\s*0\s*\)", body):
            findings.append(Finding("R2_COMBINE_EID_NEG_GUARD", f"{kname}: missing `if (eid >= 0)` NaN-immunity guard"))
    else:
        # Allreduce-perrow must keep local a0/a1 in registers (only 1 read of io before fence, 1 write after)
        m_fence_idx = body.find("__threadfence_system()")
        if m_fence_idx != -1:
            after_fence = body[m_fence_idx:]
            # Ensure no re-read `= io[` after wait
            m_wait_idx = after_fence.find("sym_tp2_wait_flag_backoff")
            if m_wait_idx != -1:
                post_wait = after_fence[m_wait_idx:]
                if re.search(r"=\s*io\s*\[", post_wait):
                    findings.append(
                        Finding("R2_AR_REREADS_BUF", f"{kname}: re-reads `io[...]` after wait instead of register-cached a0/a1")
                    )

    # 3. Pre-flag ordering: dst_peer write -> full-CTA __threadfence_system() + __syncthreads() -> tid==0 store_flag_rel
    m_push = re.search(r"\bdst_peer\s*\[", body)
    m_store_flag = re.search(r"sym_tp2_store_flag_rel\s*\(", body)
    m_wait_flag = re.search(r"sym_tp2_wait_flag_backoff\s*\(", body)
    m_vol_ld = re.search(r"sym_tp2_ld_vol_u4\s*\(", body)

    if not m_push:
        findings.append(Finding("R2_PUSH_MISSING", f"{kname}: missing dst_peer[...] FP16 push"))
    if not m_store_flag:
        findings.append(Finding("R2_STORE_FLAG_MISSING", f"{kname}: missing sym_tp2_store_flag_rel(...)"))
    if not m_wait_flag:
        findings.append(Finding("R2_WAIT_FLAG_MISSING", f"{kname}: missing sym_tp2_wait_flag_backoff(...)"))
    if not m_vol_ld:
        findings.append(Finding("R2_COHERENT_VOL_LOAD_MISSING", f"{kname}: missing 128-bit coherent sym_tp2_ld_vol_u4(...)"))

    # Find the `if (tid == 0)` block that holds store_flag_rel & wait_flag_backoff
    m_tid0_handshake = None
    for m_t0 in re.finditer(r"if\s*\(\s*tid\s*==\s*0\s*\)\s*\{", body):
        blk = extract_braced_block(body, m_t0.end() - 1)
        if "sym_tp2_store_flag_rel" in blk and "sym_tp2_wait_flag_backoff" in blk:
            m_tid0_handshake = (m_t0.start(), m_t0.end() - 1 + len(blk), blk)
            break

    if m_tid0_handshake is None:
        findings.append(Finding("R2_TID0_HANDSHAKE_MISSING", f"{kname}: missing `if (tid == 0)` handshake block"))
    else:
        hs_start, hs_end, hs_blk = m_tid0_handshake
        if m_push:
            between_push_hs = body[m_push.end() : hs_start]
            if "__threadfence_system()" not in between_push_hs:
                findings.append(
                    Finding(
                        "R2_PRE_FLAG_THREADFENCE_MISSING",
                        f"{kname}: missing full-CTA __threadfence_system() between dst_peer write and tid==0 flag publish",
                    )
                )
            if "__syncthreads()" not in between_push_hs:
                findings.append(
                    Finding(
                        "R2_PRE_FLAG_SYNCTHREADS_MISSING",
                        f"{kname}: missing convergent __syncthreads() between dst_peer write and tid==0 flag publish",
                    )
                )
        # Per-row flag 64B cacheline stride inside handshake block (or computed before + added to pf/lf)
        stride_pat = (
            r"(?:size_t\s*\(\s*row\s*\)|\brow\b)\s*\*\s*"
            r"(?:size_t\s*\(\s*kSymTp2PerRowFlagStride\s*\)|\bkSymTp2PerRowFlagStride\b|\b16u?\b)"
            r"|\brow\s*<<\s*4\b"
        )
        has_row_stride = bool(
            re.search(stride_pat, hs_blk)
            or (
                re.search(stride_pat, body[:hs_end])
                and re.search(r"peer_flag1\s*:\s*peer_flag0\s*\)\s*\+\s*\w+", hs_blk)
                and re.search(r"local_flag1\s*:\s*local_flag0\s*\)\s*\+\s*\w+", hs_blk)
            )
        )
        if not has_row_stride:
            findings.append(
                Finding(
                    "R2_PERROW_FLAG_STRIDE_MISSING",
                    f"{kname}: handshake block does not offset peer/local flag by row * kSymTp2PerRowFlagStride (64B stride)",
                )
            )
        if not (re.search(r"peer_flag1\s*:\s*peer_flag0", hs_blk) and re.search(r"local_flag1\s*:\s*local_flag0", hs_blk)):
            findings.append(Finding("R2_FLAG_PINGPONG_SLOT_MISSING", f"{kname}: handshake must select flag0/flag1 by slot"))
        # CRITICAL ANTI-RACE: NEVER write *local_seq inside the handshake block (before all CTAs finished reading old *local_seq!)
        if re.search(r"\*local_seq\s*=", hs_blk):
            findings.append(
                Finding(
                    "R2_EARLY_LOCAL_SEQ_RACE",
                    f"{kname}: MUST NOT update *local_seq inside handshake block (races with unstarted CTAs reading *local_seq!)",
                )
            )
        # Post-wait convergent __syncthreads() before sym_tp2_ld_vol_u4
        if m_vol_ld:
            if m_vol_ld.start() < hs_end:
                findings.append(Finding("R2_LOAD_BEFORE_WAIT", f"{kname}: sym_tp2_ld_vol_u4 appears before handshake completes"))
            else:
                between_hs_ld = body[hs_end : m_vol_ld.start()]
                if "__syncthreads()" not in between_hs_ld:
                    findings.append(
                        Finding(
                            "R2_POST_WAIT_SYNCTHREADS_MISSING",
                            f"{kname}: missing convergent __syncthreads() after handshake before sym_tp2_ld_vol_u4",
                        )
                    )

    # 4. Tail Last-CTA atomicAdd(local_done_cnt, 1u) == rows - 1 -> reset counter + advance *local_seq
    m_tail_tid0 = None
    for m_t0 in re.finditer(r"if\s*\(\s*tid\s*==\s*0\s*\)\s*\{", body):
        blk = extract_braced_block(body, m_t0.end() - 1)
        if "*local_seq" in blk or "local_done_cnt" in blk:
            m_tail_tid0 = (m_t0.start(), m_t0.end() - 1 + len(blk), blk)
    if m_tail_tid0 is None:
        findings.append(Finding("R2_TAIL_SEQ_UPDATE_MISSING", f"{kname}: missing tail tid==0 *local_seq update block"))
    else:
        t_start, _, t_blk = m_tail_tid0
        if m_vol_ld and t_start < m_vol_ld.end():
            findings.append(Finding("R2_TAIL_BEFORE_PULL", f"{kname}: *local_seq update appears before peer pull/writeback"))
        elif m_vol_ld:
            between_pull_tail = body[m_vol_ld.end() : t_start]
            if "__syncthreads()" not in between_pull_tail:
                findings.append(
                    Finding("R2_PRE_DONE_CNT_SYNCTHREADS_MISSING", f"{kname}: missing convergent __syncthreads() before tail atomicAdd")
                )
        # Must forbid naive CTA-0 direct write
        if re.search(r"blockIdx\.x\s*==\s*0", t_blk):
            findings.append(
                Finding(
                    "R2_CTA0_EARLY_SEQ_RACE",
                    f"{kname}: tail uses `blockIdx.x == 0` instead of Last-CTA atomicAdd(local_done_cnt, 1u) == rows - 1",
                )
            )
        if not re.search(
            r"atomicAdd\s*\(\s*local_done_cnt\s*,\s*1u?\s*\)\s*==\s*(?:uint32_t\s*\(\s*rows\s*-\s*1\s*\)|\(\s*rows\s*-\s*1\s*\)|rows\s*-\s*1)",
            t_blk,
        ):
            findings.append(
                Finding(
                    "R2_LAST_CTA_ATOMIC_MISSING",
                    f"{kname}: missing Last-CTA check `atomicAdd(local_done_cnt, 1u) == uint32_t(rows - 1)`",
                )
            )
        has_reset = bool(
            re.search(r"\*local_done_cnt\s*=\s*0u?\s*;", t_blk)
            or re.search(r"local_done_cnt\s*\[\s*0\s*\]\s*=\s*0u?\s*;", t_blk)
            or re.search(r"atomicExch\s*\(\s*local_done_cnt\s*,\s*0u?\s*\)", t_blk)
        )
        if not has_reset:
            findings.append(
                Finding(
                    "R2_DONE_CNT_RESET_MISSING",
                    f"{kname}: Last-CTA must reset *local_done_cnt = 0u for HIP Graph replayability",
                )
            )
        if not re.search(r"\*local_seq\s*=\s*seq\s*;", t_blk):
            findings.append(Finding("R2_LOCAL_SEQ_ADVANCE_MISSING", f"{kname}: Last-CTA missing `*local_seq = seq;`"))

    return findings


def audit_r2_perrow_kernels(raw_src: str) -> List[Finding]:
    findings: List[Finding] = []
    clean = strip_comments(raw_src)
    hip_dev, errs_h = preprocess_mode(clean, MODES["HIP_DEVICE"])
    musa_dev, errs_m = preprocess_mode(clean, MODES["MUSA_DEVICE"])
    for e in errs_h:
        findings.append(Finding("R2_PP_HIP_DEV", e))
    for e in errs_m:
        findings.append(Finding("R2_PP_MUSA_DEV", e))
    if findings:
        return findings

    for kname, is_comb in ((K_AR_PERROW, False), (K_COMB_PERROW, True)):
        if kname in musa_dev:
            findings.append(Finding("R2_KERNEL_LEAK_MUSA", f"{kname} must not be compiled in MUSA_DEVICE"))
        res = extract_function(hip_dev, kname)
        if not res:
            findings.append(Finding("R2_KERNEL_MISSING", f"{kname} not found in HIP_DEVICE"))
            continue
        findings.extend(_audit_single_perrow_kernel(kname, res[0], res[1], is_comb))
    return findings


# ---------------------------------------------------------------------------
# R3 Auditor: Host Dispatch Gates + Fallback Preservation
# ---------------------------------------------------------------------------
def audit_r3_host_dispatch(raw_src: str) -> List[Finding]:
    findings: List[Finding] = []
    clean = strip_comments(raw_src)
    hip_host, errs_h = preprocess_mode(clean, MODES["HIP_CXX_HOST"])
    musa_host, errs_m = preprocess_mode(clean, MODES["MUSA_CXX_HOST"])
    for e in errs_h + errs_m:
        findings.append(Finding("R3_PP_ERR", e))
    if findings:
        return findings

    # Preserve sym_tp2_rocm_ar_fp16_1cta_max_rows untouched
    fn_1cta_max = extract_function(hip_host, "sym_tp2_rocm_ar_fp16_1cta_max_rows")
    if not fn_1cta_max or "(ar_mode == 1) ? 8 : (ar_mode == 0 ? 1 : 3)" not in fn_1cta_max[1]:
        findings.append(
            Finding(
                "R3_1CTA_MAX_ROWS_REGRESSION",
                "sym_tp2_rocm_ar_fp16_1cta_max_rows() missing or altered (must preserve R6/R9 tri-state contract)",
            )
        )

    # MUSA must never reference perrow kernels
    for kname in (K_AR_PERROW, K_COMB_PERROW):
        if kname in musa_host:
            findings.append(Finding("R3_MUSA_DISPATCH_LEAK", f"{kname} referenced in MUSA_CXX_HOST"))

    # Check sym_tp2_allreduce_f32_inplace
    ar_fn = extract_function(hip_host, "sym_tp2_allreduce_f32_inplace")
    if not ar_fn:
        findings.append(Finding("R3_AR_HOST_MISSING", "sym_tp2_allreduce_f32_inplace not found"))
    else:
        _, body = ar_fn
        m_fp16 = re.search(r"if\s*\(\s*sym_tp2_rocm_ar_fp16_enabled\s*\(\s*\)\s*&&\s*\(\s*dim\s*&\s*7\s*\)\s*==\s*0\s*\)\s*\{", body)
        if not m_fp16:
            findings.append(Finding("R3_AR_FP16_BLOCK_MISSING", "HIP FP16 block missing in sym_tp2_allreduce_f32_inplace"))
        else:
            fp16_blk = extract_braced_block(body, m_fp16.end() - 1)
            if K_AR_PERROW not in fp16_blk:
                findings.append(Finding("R3_AR_PERROW_LAUNCH_MISSING", f"{K_AR_PERROW} launch missing in allreduce FP16 block"))
            else:
                if "sym_tp2_rocm_ar_perrow_max_rows()" not in fp16_blk:
                    findings.append(Finding("R3_AR_PERROW_ENV_GATE_MISSING", "allreduce missing sym_tp2_rocm_ar_perrow_max_rows() gate"))
                # Must guard rows <= perrow_max, n_vec8 <= 256 (or dim <= 2048), ar_done_cnt, elems bound
                if not re.search(r"perrow_max\s*>\s*0\s*&&\s*rows\s*<=\s*perrow_max", fp16_blk):
                    findings.append(Finding("R3_AR_ROWS_BOUND_MISSING", "allreduce missing `perrow_max > 0 && rows <= perrow_max` gate"))
                if not re.search(r"(?:row_vec8|n_vec8|\(\s*dim\s*>>\s*3\s*\))\s*<=\s*256|dim\s*<=\s*(?:2048|kSymTp2ArMaxDim)", fp16_blk):
                    findings.append(Finding("R3_AR_DIM_BOUND_MISSING", "allreduce missing dim <= 2048 / n_vec8 <= 256 gate"))
                if not re.search(r"rt\.ar_done_cnt\s*\[\s*rank\s*\]", fp16_blk):
                    findings.append(Finding("R3_AR_DONE_CNT_PASS_MISSING", "allreduce missing rt.ar_done_cnt[rank] guard/argument"))
                if not re.search(rf"{K_AR_PERROW}\s*<<<\s*unsigned\s*\(\s*rows\s*\)\s*,\s*256u?\s*,", fp16_blk):
                    findings.append(Finding("R3_AR_GRID_SHAPE", f"{K_AR_PERROW} must launch with <<<unsigned(rows), 256u, ...>>>"))
            # Legacy 1cta and 3-launch fallback must remain intact
            for legacy in ("sym_tp2_allreduce_1cta_fp16_kernel", "sym_tp2_ar_push_fp16_kernel", "sym_tp2_ar_signal_wait_kernel", "sym_tp2_ar_add_fp16_kernel"):
                if legacy not in fp16_blk:
                    findings.append(Finding("R3_AR_FALLBACK_BROKEN", f"allreduce FP16 fallback missing {legacy}"))

    # Check sym_tp2_moe_combine_allreduce_gr_write
    cb_fn = extract_function(hip_host, "sym_tp2_moe_combine_allreduce_gr_write")
    if not cb_fn:
        findings.append(Finding("R3_COMB_HOST_MISSING", "sym_tp2_moe_combine_allreduce_gr_write not found"))
    else:
        _, body = cb_fn
        m_fp16 = re.search(
            r"if\s*\(\s*sym_tp2_rocm_ar_fp16_enabled\s*\(\s*\)\s*&&\s*aligned16\s*&&\s*\(\s*n_embd\s*&\s*7\s*\)\s*==\s*0\s*\)\s*\{",
            body,
        )
        if not m_fp16:
            findings.append(Finding("R3_COMB_FP16_BLOCK_MISSING", "HIP FP16 aligned16 block missing in combine"))
        else:
            fp16_blk = extract_braced_block(body, m_fp16.end() - 1)
            if K_COMB_PERROW not in fp16_blk:
                findings.append(Finding("R3_COMB_PERROW_LAUNCH_MISSING", f"{K_COMB_PERROW} launch missing in combine FP16 block"))
            else:
                if "sym_tp2_rocm_ar_perrow_max_rows()" not in fp16_blk:
                    findings.append(Finding("R3_COMB_PERROW_ENV_GATE_MISSING", "combine missing sym_tp2_rocm_ar_perrow_max_rows() gate"))
                if not re.search(r"perrow_max\s*>\s*0\s*&&\s*rows\s*<=\s*perrow_max", fp16_blk):
                    findings.append(Finding("R3_COMB_ROWS_BOUND_MISSING", "combine missing `perrow_max > 0 && rows <= perrow_max` gate"))
                if not re.search(r"(?:row_vec8|n_vec8|\(\s*n_embd\s*>>\s*3\s*\))\s*<=\s*256|n_embd\s*<=\s*(?:2048|kSymTp2ArMaxDim)", fp16_blk):
                    findings.append(Finding("R3_COMB_DIM_BOUND_MISSING", "combine missing n_embd <= 2048 / n_vec8 <= 256 gate"))
                if not re.search(r"rt\.ar_done_cnt\s*\[\s*rank\s*\]", fp16_blk):
                    findings.append(Finding("R3_COMB_DONE_CNT_PASS_MISSING", "combine missing rt.ar_done_cnt[rank] guard/argument"))
                if not re.search(rf"{K_COMB_PERROW}\s*<<<\s*unsigned\s*\(\s*rows\s*\)\s*,\s*256u?\s*,", fp16_blk):
                    findings.append(Finding("R3_COMB_GRID_SHAPE", f"{K_COMB_PERROW} must launch with <<<unsigned(rows), 256u, ...>>>"))
            for legacy in (
                "sym_tp2_moe_combine_ar_gr_write_1cta_fp16_kernel",
                "sym_tp2_moe_combine_push_fp16_kernel",
                "sym_tp2_ar_signal_wait_kernel",
                "sym_tp2_ar_gr_write_fp16_kernel",
            ):
                if legacy not in fp16_blk:
                    findings.append(Finding("R3_COMB_FALLBACK_BROKEN", f"combine FP16 fallback missing {legacy}"))

    return findings


def audit_all_static(raw_src: str) -> List[Finding]:
    return (
        audit_r1_runtime_and_env(raw_src)
        + audit_r2_perrow_kernels(raw_src)
        + audit_r3_host_dispatch(raw_src)
    )


# ---------------------------------------------------------------------------
# R4 Live hipcc gfx1030 ISA Audit
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class KernelIsaStats:
    mangled: str
    vgpr: int
    sgpr: int
    spill: int
    priv: int
    lds: int
    glob_x4: int
    coherent_x4: int
    atom_add: int
    barriers: int
    gl_inv: int


def compile_and_audit_gfx1030_isa(src_path: Path) -> Tuple[Dict[str, KernelIsaStats], List[str]]:
    hipcc = Path("/opt/rocm/bin/hipcc")
    if not hipcc.exists():
        found = shutil.which("hipcc")
        if not found:
            return {}, ["hipcc not found in /opt/rocm/bin or PATH"]
        hipcc = Path(found)

    inc_flags = [
        f"-I{GM_SRC}",
        f"-I{REPO_ROOT / 'core' / 'include'}",
        f"-I{UPSTREAM_INC}",
        f"-I{HIP_COMPAT_INC}",
        f"-I{REPO_ROOT / 'third_party' / 'upstream' / 'engine' / 'src' / 'poly'}",
        f"-I{REPO_ROOT / 'third_party' / 'upstream' / 'engine' / 'src' / 'kernels' / 'cuda'}",
        f"-I{REPO_ROOT / 'features' / 'batch-copy-draft' / 'src'}",
    ]

    with tempfile.TemporaryDirectory(prefix="r11a_isa_") as td:
        asm_path = Path(td) / "musa_sym_tp2.s"
        cmd = [
            str(hipcc),
            "-O3",
            "-std=c++20",
            "--offload-arch=gfx1030",
            "-DSTRATA_USE_HIP",
            "-D__HIP_PLATFORM_AMD__",
            "-S",
            "--cuda-device-only",
            *inc_flags,
            str(src_path),
            "-o",
            str(asm_path),
        ]
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
        if p.returncode != 0:
            return {}, [f"hipcc -S failed (rc={p.returncode}):\n{p.stderr[-2500:]}"]

        text = asm_path.read_text(encoding="utf-8", errors="replace")

    yaml_m = re.search(r"\.amdgpu_metadata(.*?)\.end_amdgpu_metadata", text, re.S)
    if not yaml_m:
        return {}, ["No .amdgpu_metadata block emitted in gfx1030 assembly"]

    meta: Dict[str, Tuple[int, int, int, int, int]] = {}
    for blk in re.split(r"(?=- \.agpr_count:|- \.args:)", yaml_m.group(1)):
        nm = re.search(r"\.name:\s+(\S+)", blk)
        if not nm:
            continue

        def _g(k: str) -> int:
            m = re.search(rf"\.{k}:\s+(\d+)", blk)
            return int(m.group(1)) if m else -1

        meta[nm.group(1)] = (
            _g("vgpr_count"),
            _g("sgpr_count"),
            _g("vgpr_spill_count"),
            _g("private_segment_fixed_size"),
            _g("group_segment_fixed_size"),
        )

    bodies: Dict[str, str] = {}
    for sec in re.split(r"(?=^\s*\.globl\s+_Z)", text, flags=re.M):
        m = re.match(r"\s*\.globl\s+(\S+)", sec)
        if m:
            bodies[m.group(1)] = sec.split(".Lfunc_end")[0]

    stats: Dict[str, KernelIsaStats] = {}
    for target in (K_AR_PERROW, K_COMB_PERROW):
        matches = [nm for nm in meta if target in nm]
        if not matches:
            continue
        nm = matches[0]
        vg, sg, sp, priv, lds = meta[nm]
        body = bodies.get(nm, "")
        stats[target] = KernelIsaStats(
            mangled=nm,
            vgpr=vg,
            sgpr=sg,
            spill=sp,
            priv=priv,
            lds=lds,
            glob_x4=len(re.findall(r"\bglobal_load_dwordx4\b", body)),
            coherent_x4=len(re.findall(r"\b(?:global|flat)_load_dwordx4\b[^\n]*\bglc\b", body)),
            atom_add=len(re.findall(r"\b(?:global|flat)_atomic_add\b", body)),
            barriers=len(re.findall(r"\bs_barrier\b", body)),
            gl_inv=len(re.findall(r"\bbuffer_gl[01]_inv\b", body)),
        )
    return stats, []


# ---------------------------------------------------------------------------
# Algorithm G CCT Dispatch & Dual-Rank Ping-Pong / OOO-CTA / 0*NaN Oracle
# ---------------------------------------------------------------------------
def _f32(x: float) -> float:
    return struct.unpack("<f", struct.pack("<f", x))[0]


def _fp16_roundtrip_clamp(x: float) -> float:
    xc = min(max(x, -65504.0), 65504.0)
    return struct.unpack("<e", struct.pack("<e", xc))[0]


def reference_dispatch_ar(rows: int, dim: int, ar_fp16: bool, perrow_max: int, ar_1cta_max: int = 3) -> str:
    if not ar_fp16 or (dim & 7) != 0:
        return "fp32_1cta" if rows == 1 else "fp32_3launch"
    if perrow_max > 0 and rows <= perrow_max and (dim >> 3) <= 256 and rows * dim <= 512 * 2048:
        return "fp16_perrow_1launch"
    if rows <= ar_1cta_max and rows * dim <= 512 * 2048:
        return "fp16_1cta"
    return "fp16_3launch"


def reference_dispatch_combine(
    rows: int, n_embd: int, aligned16: bool, ar_fp16: bool, perrow_max: int, ar_1cta_max: int = 3
) -> str:
    if not (ar_fp16 and aligned16 and (n_embd & 7) == 0):
        return "fp32_3launch" if aligned16 else "fp32_1cta_or_fallback"
    if perrow_max > 0 and rows <= perrow_max and (n_embd >> 3) <= 256:
        return "fp16_perrow_1launch"
    if rows <= ar_1cta_max:
        return "fp16_1cta"
    return "fp16_3launch"


class DualRankPingPongSimulator:
    """Exact state-machine simulator for 2-GPU Ping-Pong Per-Row + 1-CTA + 3-Launch interoperability."""

    def __init__(self, flag_stride: int = 16) -> None:
        self.flag_stride = flag_stride
        self.seq = [0, 0]
        self.done_cnt = [0, 0]
        # 2 ranks x 2 slots x (16 * flag_stride) uint32
        self.flags = [[[0] * (16 * flag_stride) for _ in range(2)] for _ in range(2)]
        self.inboxes: List[List[Dict[int, List[float]]]] = [[{}, {}], [{}, {}]]

    def step_perrow_combine(
        self,
        rows: int,
        n_embd: int,
        cta_order_r0: Sequence[int],
        cta_order_r1: Sequence[int],
        fo_pair: Tuple[List[List[float]], List[List[float]]],
        sg_pair: Tuple[List[float], List[float]],
        d_pair: Tuple[List[List[List[float]]], List[List[List[float]]]],
        ids_pair: Tuple[List[List[int]], List[List[int]]],
        wts_pair: Tuple[List[List[float]], List[List[float]]],
        r_io_init: List[List[List[float]]],
        inject: List[List[float]],
        hc: int,
    ) -> Tuple[List[List[List[float]]], List[List[float]]]:
        """Simulate both GPUs executing sym_tp2_moe_combine_ar_gr_write_perrow_fp16_kernel with arbitrary CTA order."""
        assert len(cta_order_r0) == rows and len(cta_order_r1) == rows
        assert self.done_cnt == [0, 0], f"Leaked done_cnt before launch: {self.done_cnt}"

        # Phase A: every CTA reads (*local_seq) + 1 at entry BEFORE any CTA finishes.
        # Also test worst-case serial/staggered launch where earlier CTAs finish BEFORE later CTAs start!
        # Because ONLY the last CTA updates *local_seq, even staggered starts MUST observe identical seq.
        seen_seq = [[], []]
        local_regs: List[Dict[int, List[float]]] = [{}, {}]

        def compute_local_row(rank: int, row: int) -> List[float]:
            gate = 1.0 / (1.0 + math.exp(-sg_pair[rank][row]))
            out = [fo_pair[rank][row][j] * gate for j in range(n_embd)]
            for k, eid in enumerate(ids_pair[rank][row]):
                if eid >= 0:
                    w = wts_pair[rank][row][k]
                    dk = d_pair[rank][row][k]
                    for j in range(n_embd):
                        out[j] = out[j] + w * dk[j]
            return out

        # Push & publish flag per row in rank's CTA order
        for rank, order in ((0, cta_order_r0), (1, cta_order_r1)):
            peer = 1 - rank
            for row in order:
                seq = self.seq[rank] + 1
                seen_seq[rank].append(seq)
                slot = (seq - 1) & 1
                local_regs[rank][row] = compute_local_row(rank, row)
                packed = [_fp16_roundtrip_clamp(v) for v in local_regs[rank][row]]
                self.inboxes[peer][slot][row] = packed
                f_idx = row * self.flag_stride
                # Monotonicity invariant: previous value in this slot/row MUST be strictly < seq!
                prev_f = self.flags[peer][slot][f_idx]
                assert prev_f < seq, f"Flag overwrite/non-monotonic on peer={peer} slot={slot} row={row}: prev={prev_f} seq={seq}"
                self.flags[peer][slot][f_idx] = seq

        # Wait, pull, write GR + tap, and execute Last-CTA done_cnt advance
        out_r_io = [[[[v for v in stream] for stream in row_s] for row_s in r_io_init] for _ in range(2)]
        out_tap = [[[0.0] * n_embd for _ in range(rows)] for _ in range(2)]

        for rank, order in ((0, cta_order_r0), (1, cta_order_r1)):
            for idx_pos, row in enumerate(order):
                seq = seen_seq[rank][idx_pos]
                slot = (seq - 1) & 1
                f_idx = row * self.flag_stride
                assert self.flags[rank][slot][f_idx] >= seq, f"Deadlock/missing flag rank={rank} row={row}"
                peer_vals = self.inboxes[rank][slot][row]
                a = local_regs[rank][row]
                tot = [a[j] + peer_vals[j] for j in range(n_embd)]
                inv_hc = 1.0 / float(hc)
                mean = [0.0] * n_embd
                for h in range(hc):
                    g = 2.0 / (1.0 + math.exp(-inject[row][h] * inv_hc))
                    for j in range(n_embd):
                        nv = tot[j] * g + out_r_io[rank][row][h][j]
                        out_r_io[rank][row][h][j] = nv
                        mean[j] += nv
                out_tap[rank][row] = [m * inv_hc for m in mean]

                # Last-CTA update
                if rows == 1:
                    self.seq[rank] = seq
                else:
                    old = self.done_cnt[rank]
                    self.done_cnt[rank] = old + 1
                    if old == rows - 1:
                        self.done_cnt[rank] = 0
                        self.seq[rank] = seq
                    else:
                        # Before the last CTA arrives, *local_seq MUST remain untouched!
                        assert self.seq[rank] == seq - 1

        assert all(s == seen_seq[0][0] for s in seen_seq[0])
        assert all(s == seen_seq[1][0] for s in seen_seq[1])
        assert self.done_cnt == [0, 0]
        assert self.seq[0] == self.seq[1]
        return out_r_io[0], out_tap[0]

    def step_legacy_single_flag(self) -> None:
        """Simulate legacy 1-CTA or 3-launch using slot flag index 0."""
        for rank in (0, 1):
            peer = 1 - rank
            seq = self.seq[rank] + 1
            slot = (seq - 1) & 1
            assert self.flags[peer][slot][0] < seq
            self.flags[peer][slot][0] = seq
        for rank in (0, 1):
            seq = self.seq[rank] + 1
            slot = (seq - 1) & 1
            assert self.flags[rank][slot][0] >= seq
            self.seq[rank] = seq


# ---------------------------------------------------------------------------
# Clean Contract-Compliant Reference Fixture (for 0-FP verification of mutants)
# ---------------------------------------------------------------------------
CLEAN_REFERENCE_FIXTURE = r"""
#if defined(__MUSA_BUILD__) || defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
constexpr int kSymTp2Slots = 2;
constexpr int kSymTp2ArMaxRows = 512;
constexpr int kSymTp2ArMaxDim = 2048;
constexpr size_t kSymTp2ArElems = size_t(kSymTp2ArMaxRows) * size_t(kSymTp2ArMaxDim);
constexpr int kSymTp2PerRowMaxRows = 16;
constexpr int kSymTp2PerRowFlagStride = 16;

struct SymTp2Runtime {
    volatile uint32_t* ar_flag[2][kSymTp2Slots] = {};
    uint32_t* ar_seq[2] = {};
    uint32_t* ar_done_cnt[2] = {};
};

#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
static inline int sym_tp2_rocm_ar_fp16_1cta_max_rows() noexcept {
    const int ar_mode = sym_tp2_ar_1cta_mode();
    return (ar_mode == 1) ? 8 : (ar_mode == 0 ? 1 : 3);
}

static inline int sym_tp2_parse_rocm_ar_perrow_max_rows_env_value(const char* v) noexcept {
    if (!v || v[0] == '\0') return kSymTp2PerRowMaxRows;
    if (v[0] == '0' && v[1] == '\0') return 0;
    if (v[0] >= '1' && v[0] <= '9') {
        int val = 0;
        for (const char* p = v; *p != '\0'; ++p) {
            if (*p < '0' || *p > '9') { val = -1; break; }
            val = val * 10 + int(*p - '0');
            if (val > kSymTp2PerRowMaxRows) { val = -1; break; }
        }
        if (val >= 1 && val <= kSymTp2PerRowMaxRows) return val;
    }
    std::fprintf(stderr, "FATAL invalid HERD_ROCM_SYM_TP2_AR_PERROW_MAX_ROWS='%s'\n", v);
    std::abort();
}

static inline int sym_tp2_rocm_ar_perrow_max_rows() noexcept {
    static const int max_rows =
        sym_tp2_parse_rocm_ar_perrow_max_rows_env_value(std::getenv("HERD_ROCM_SYM_TP2_AR_PERROW_MAX_ROWS"));
    return max_rows;
}

__global__ void __launch_bounds__(256, 4)
sym_tp2_allreduce_perrow_fp16_kernel(float* __restrict__ buf,
                                     float* __restrict__ peer_inbox0, float* __restrict__ peer_inbox1,
                                     const float* __restrict__ local_inbox0, const float* __restrict__ local_inbox1,
                                     volatile uint32_t* peer_flag0, volatile uint32_t* peer_flag1,
                                     volatile uint32_t* local_flag0, volatile uint32_t* local_flag1,
                                     uint32_t* __restrict__ local_seq, uint32_t* __restrict__ local_done_cnt,
                                     int n_vec8, int rows) {
    const int row = int(blockIdx.x);
    if (row >= rows) return;
    const int tid = int(threadIdx.x);
    const uint32_t seq = (*local_seq) + 1u;
    const uint32_t slot = (seq - 1u) & 1u;
    uint4* __restrict__ dst_peer = reinterpret_cast<uint4*>(slot ? peer_inbox1 : peer_inbox0);
    const uint4* __restrict__ src_local = reinterpret_cast<const uint4*>(slot ? local_inbox1 : local_inbox0);
    float4* __restrict__ io = reinterpret_cast<float4*>(buf);
    float4 a0{}, a1{};
    if (tid < n_vec8) {
        const size_t idx8 = size_t(row) * size_t(n_vec8) + size_t(tid);
        a0 = io[idx8 * 2u]; a1 = io[idx8 * 2u + 1u];
        dst_peer[idx8] = sym_tp2_pack_f4x2_to_h8(a0, a1);
    }
    __threadfence_system();
    __syncthreads();
    if (tid == 0) {
        __threadfence_system();
        const size_t f_off = size_t(row) * size_t(kSymTp2PerRowFlagStride);
        volatile uint32_t* pf = (slot ? peer_flag1 : peer_flag0) + f_off;
        volatile uint32_t* lf = (slot ? local_flag1 : local_flag0) + f_off;
        sym_tp2_store_flag_rel(pf, seq);
        __threadfence_system();
        sym_tp2_wait_flag_backoff(lf, seq);
    }
    __syncthreads();
    __threadfence_system();
    if (tid < n_vec8) {
        const size_t idx8 = size_t(row) * size_t(n_vec8) + size_t(tid);
        float4 b0, b1;
        sym_tp2_unpack_h8_to_f4x2(sym_tp2_ld_vol_u4(src_local + idx8), b0, b1);
        io[idx8 * 2u] = make_float4(a0.x + b0.x, a0.y + b0.y, a0.z + b0.z, a0.w + b0.w);
        io[idx8 * 2u + 1u] = make_float4(a1.x + b1.x, a1.y + b1.y, a1.z + b1.z, a1.w + b1.w);
    }
    __syncthreads();
    if (tid == 0) {
        if (rows == 1) {
            *local_seq = seq;
        } else if (atomicAdd(local_done_cnt, 1u) == uint32_t(rows - 1)) {
            *local_done_cnt = 0u;
            *local_seq = seq;
        }
    }
}

__global__ void __launch_bounds__(256, 4)
sym_tp2_moe_combine_ar_gr_write_perrow_fp16_kernel(float* __restrict__ r_io,
                                                   const float* __restrict__ fo_partial, const float* __restrict__ sg,
                                                   const float* __restrict__ d_buf, const float* __restrict__ wts,
                                                   const int32_t* __restrict__ ids, const float* __restrict__ inject,
                                                   float* __restrict__ tap_out, int64_t tap_stride,
                                                   float* __restrict__ peer_inbox0, float* __restrict__ peer_inbox1,
                                                   const float* __restrict__ local_inbox0, const float* __restrict__ local_inbox1,
                                                   volatile uint32_t* peer_flag0, volatile uint32_t* peer_flag1,
                                                   volatile uint32_t* local_flag0, volatile uint32_t* local_flag1,
                                                   uint32_t* __restrict__ local_seq, uint32_t* __restrict__ local_done_cnt,
                                                   int n_embd, int n_used, int hc, int rows) {
    const int row = int(blockIdx.x);
    if (row >= rows) return;
    const int tid = int(threadIdx.x);
    const int n_vec8 = n_embd >> 3;
    const uint32_t seq = (*local_seq) + 1u;
    const uint32_t slot = (seq - 1u) & 1u;
    uint4* __restrict__ dst_peer = reinterpret_cast<uint4*>(slot ? peer_inbox1 : peer_inbox0);
    const uint4* __restrict__ src_local = reinterpret_cast<const uint4*>(slot ? local_inbox1 : local_inbox0);
    float4 out0{}, out1{};
    if (tid < n_vec8) {
        for (int k = 0; k < n_used; ++k) {
            const int eid = ids[row * n_used + k];
            if (eid >= 0) { out0.x += wts[k]; }
        }
        dst_peer[size_t(row) * size_t(n_vec8) + size_t(tid)] = sym_tp2_pack_f4x2_to_h8(out0, out1);
    }
    __threadfence_system();
    __syncthreads();
    if (tid == 0) {
        __threadfence_system();
        const size_t f_off = size_t(row) * size_t(kSymTp2PerRowFlagStride);
        volatile uint32_t* pf = (slot ? peer_flag1 : peer_flag0) + f_off;
        volatile uint32_t* lf = (slot ? local_flag1 : local_flag0) + f_off;
        sym_tp2_store_flag_rel(pf, seq);
        __threadfence_system();
        sym_tp2_wait_flag_backoff(lf, seq);
    }
    __syncthreads();
    __threadfence_system();
    if (tid < n_vec8) {
        float4 b0, b1;
        sym_tp2_unpack_h8_to_f4x2(sym_tp2_ld_vol_u4(src_local + size_t(row) * size_t(n_vec8) + size_t(tid)), b0, b1);
        r_io[tid] = out0.x + b0.x;
    }
    __syncthreads();
    if (tid == 0) {
        if (rows == 1) {
            *local_seq = seq;
        } else if (atomicAdd(local_done_cnt, 1u) == uint32_t(rows - 1)) {
            *local_done_cnt = 0u;
            *local_seq = seq;
        }
    }
}
#endif

void sym_tp2_cleanup_impl() noexcept {
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
    for (int d = 0; d < 2; ++d) {
        if (rt.ar_seq[d]) { (void)cudaFree(rt.ar_seq[d]); rt.ar_seq[d] = nullptr; }
        if (rt.ar_done_cnt[d]) { (void)cudaFree(rt.ar_done_cnt[d]); rt.ar_done_cnt[d] = nullptr; }
    }
#else
    for (int d = 0; d < 2; ++d) {
        if (rt.ar_seq[d]) { (void)cudaFree(rt.ar_seq[d]); rt.ar_seq[d] = nullptr; }
        if (rt.ar_done_cnt[d]) { (void)cudaFree(rt.ar_done_cnt[d]); rt.ar_done_cnt[d] = nullptr; }
    }
#endif
}

bool sym_tp2_init_runtime() noexcept {
    for (int d = 0; d < 2; ++d) {
        for (int s = 0; s < kSymTp2Slots; ++s) {
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
            uint32_t* f = nullptr;
            const size_t ar_flag_bytes =
                size_t(kSymTp2PerRowMaxRows) * size_t(kSymTp2PerRowFlagStride) * sizeof(uint32_t);
            if (sym_tp2_alloc_coherent_host(&rt.ar_flag_host[d][s], &f, ar_flag_bytes) != cudaSuccess) return rollback();
            rt.ar_flag[d][s] = f;
#endif
        }
        if (cudaMalloc(&rt.ar_seq[d], sizeof(uint32_t)) != cudaSuccess) return rollback();
        if (cudaMalloc(&rt.ar_done_cnt[d], sizeof(uint32_t)) != cudaSuccess) return rollback();
        (void)cudaMemset(rt.ar_seq[d], 0, sizeof(uint32_t));
        (void)cudaMemset(rt.ar_done_cnt[d], 0, sizeof(uint32_t));
    }
    return true;
}

bool sym_tp2_allreduce_f32_inplace(int rank, float* buf, int rows, int dim, void* stream) noexcept {
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
    if (sym_tp2_rocm_ar_fp16_enabled() && (dim & 7) == 0) {
        const int perrow_max = sym_tp2_rocm_ar_perrow_max_rows();
        const int row_vec8 = dim >> 3;
        if (perrow_max > 0 && rows <= perrow_max && row_vec8 <= 256 &&
            rt.ar_done_cnt[rank] != nullptr && size_t(rows) * size_t(dim) <= kSymTp2ArElems) {
            sym_tp2_allreduce_perrow_fp16_kernel<<<unsigned(rows), 256u, 0, st>>>(
                buf, rt.ar_inbox[peer][0], rt.ar_inbox[peer][1], rt.ar_inbox[rank][0], rt.ar_inbox[rank][1],
                rt.ar_flag[peer][0], rt.ar_flag[peer][1], rt.ar_flag[rank][0], rt.ar_flag[rank][1],
                rt.ar_seq[rank], rt.ar_done_cnt[rank], row_vec8, rows);
            return true;
        }
        const int ar_1cta_max_rows = sym_tp2_rocm_ar_fp16_1cta_max_rows();
        if (rows <= ar_1cta_max_rows) { sym_tp2_allreduce_1cta_fp16_kernel<<<1u, 256u, 0, st>>>(); return true; }
        sym_tp2_ar_push_fp16_kernel<<<grid, bdim, 0, st>>>();
        sym_tp2_ar_signal_wait_kernel<<<1u, 32u, 0, st>>>();
        sym_tp2_ar_add_fp16_kernel<<<grid, bdim, 0, st>>>();
        return true;
    }
#endif
    return true;
}

bool sym_tp2_moe_combine_allreduce_gr_write(int rank, float* r_io, int n_embd, int rows, void* stream) noexcept {
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
    if (sym_tp2_rocm_ar_fp16_enabled() && aligned16 && (n_embd & 7) == 0) {
        const int perrow_max = sym_tp2_rocm_ar_perrow_max_rows();
        if (perrow_max > 0 && rows <= perrow_max && (n_embd >> 3) <= 256 && rt.ar_done_cnt[rank] != nullptr) {
            sym_tp2_moe_combine_ar_gr_write_perrow_fp16_kernel<<<unsigned(rows), 256u, 0, st>>>(
                r_io, fo_partial, sg, d_buf, wts, ids, inject, tap_out, tap_stride,
                rt.ar_inbox[peer][0], rt.ar_inbox[peer][1], rt.ar_inbox[rank][0], rt.ar_inbox[rank][1],
                rt.ar_flag[peer][0], rt.ar_flag[peer][1], rt.ar_flag[rank][0], rt.ar_flag[rank][1],
                rt.ar_seq[rank], rt.ar_done_cnt[rank], n_embd, n_used, hc, rows);
            return true;
        }
        const int ar_1cta_max_rows = sym_tp2_rocm_ar_fp16_1cta_max_rows();
        if (rows <= ar_1cta_max_rows) { sym_tp2_moe_combine_ar_gr_write_1cta_fp16_kernel<<<1u, 256u, 0, st>>>(); return true; }
        sym_tp2_moe_combine_push_fp16_kernel<<<g, 128u, 0, st>>>();
        sym_tp2_ar_signal_wait_kernel<<<1u, 32u, 0, st>>>();
        sym_tp2_ar_gr_write_fp16_kernel<<<g, 128u, 0, st>>>();
        return true;
    }
#endif
    return true;
}
#endif
"""


def _sub_once(pattern: str, repl: str) -> Callable[[str], str]:
    def fn(s: str) -> str:
        out, n = re.subn(pattern, repl, s, count=1, flags=re.S)
        assert n == 1, f"Mutant pattern did not match once: {pattern}"
        return out

    return fn


# ---------------------------------------------------------------------------
# Unit Test Suite
# ---------------------------------------------------------------------------
class TestWaveR11aTp2ArPerRowAdversarial(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.src = SRC_SYM_TP2.read_text(encoding="utf-8")

    # Subset {R1}: Runtime lifecycle, 64B per-row flag alloc, live g++ fail-closed env probe
    def test_01_r1_runtime_lifecycle_and_failclosed_env(self) -> None:
        findings = audit_r1_runtime_and_env(self.src)
        self.assertEqual(
            findings,
            [],
            "R1 static lifecycle/env violations:\n" + "\n".join(f"  [{f.rule}] {f.detail}" for f in findings),
        )
        env_errs = run_live_perrow_env_probe(self.src)
        self.assertEqual(
            env_errs,
            [],
            "R1 live g++ env probe violations:\n" + "\n".join(f"  {e}" for e in env_errs),
        )

    # Subset {R2}: Per-Row kernel concurrency, zero local_tmp, 0*NaN, Last-CTA atomicAdd
    def test_02_r2_perrow_kernels_concurrency_and_zero_deadlock(self) -> None:
        findings = audit_r2_perrow_kernels(self.src)
        self.assertEqual(
            findings,
            [],
            "R2 Per-Row kernel concurrency/ordering violations:\n"
            + "\n".join(f"  [{f.rule}] {f.detail}" for f in findings),
        )

    # Subset {R3, R1+R3}: Host dispatch gates + Algorithm G CCT matrix + Ping-Pong OOO-CTA oracle
    def test_03_r3_host_dispatch_gates_and_pingpong_cct(self) -> None:
        findings = audit_r3_host_dispatch(self.src)
        self.assertEqual(
            findings,
            [],
            "R3 host dispatch violations:\n" + "\n".join(f"  [{f.rule}] {f.detail}" for f in findings),
        )

        # Table-driven Algorithm G CCT dispatch matrix:
        # (rows, dim, aligned16, ar_fp16, perrow_max, exp_ar, exp_comb)
        cct_dispatch_table: Tuple[Tuple[int, int, bool, bool, int, str, str], ...] = (
            (1, 2048, True, True, 16, "fp16_perrow_1launch", "fp16_perrow_1launch"),
            (2, 2048, True, True, 16, "fp16_perrow_1launch", "fp16_perrow_1launch"),
            (3, 2048, True, True, 16, "fp16_perrow_1launch", "fp16_perrow_1launch"),
            (4, 2048, True, True, 16, "fp16_perrow_1launch", "fp16_perrow_1launch"),
            (8, 2048, True, True, 16, "fp16_perrow_1launch", "fp16_perrow_1launch"),
            (16, 2048, True, True, 16, "fp16_perrow_1launch", "fp16_perrow_1launch"),
            (16, 1024, True, True, 16, "fp16_perrow_1launch", "fp16_perrow_1launch"),
            # Boundary off-by-one: rows == 17 MUST fall back to 3-launch!
            (17, 2048, True, True, 16, "fp16_3launch", "fp16_3launch"),
            # Boundary dim == 4096 (n_vec8 == 512 > 256): MUST fall back!
            (4, 4096, True, True, 16, "fp16_3launch", "fp16_3launch"),
            (2, 4096, True, True, 16, "fp16_1cta", "fp16_1cta"),
            # Explicit cap perrow_max == 4: rows=4 uses perrow, rows=5 falls back to 3-launch
            (4, 2048, True, True, 4, "fp16_perrow_1launch", "fp16_perrow_1launch"),
            (5, 2048, True, True, 4, "fp16_3launch", "fp16_3launch"),
            # Opt-out perrow_max == 0: rows<=3 -> 1cta, rows>=4 -> 3-launch
            (3, 2048, True, True, 0, "fp16_1cta", "fp16_1cta"),
            (4, 2048, True, True, 0, "fp16_3launch", "fp16_3launch"),
            # Combine unaligned16 MUST bypass FP16 perrow & 1cta
            (4, 2048, False, True, 16, "fp16_perrow_1launch", "fp32_1cta_or_fallback"),
            # FP16 disabled
            (1, 2048, True, False, 16, "fp32_1cta", "fp32_3launch"),
            (8, 2048, True, False, 16, "fp32_3launch", "fp32_3launch"),
        )
        for rows, dim, aligned16, ar_fp16, perrow_max, exp_ar, exp_comb in cct_dispatch_table:
            with self.subTest(rows=rows, dim=dim, aligned16=aligned16, ar_fp16=ar_fp16, perrow_max=perrow_max):
                self.assertEqual(reference_dispatch_ar(rows, dim, ar_fp16, perrow_max), exp_ar)
                self.assertEqual(reference_dispatch_combine(rows, dim, aligned16, ar_fp16, perrow_max), exp_comb)

        # Dual-Rank mixed-path Ping-Pong + Out-of-Order CTA + Graph Replay (5 rounds) + 0*NaN immunity oracle
        sim = DualRankPingPongSimulator(flag_stride=16)
        n_embd = 16
        hc = 4
        mixed_schedule: Tuple[Tuple[str, int, str], ...] = (
            ("perrow", 16, "desc"),
            ("legacy", 1, "asc"),
            ("legacy", 17, "asc"),
            ("perrow", 8, "interleaved"),
            ("perrow", 16, "interleaved"),
            ("perrow", 3, "desc"),
            ("perrow", 1, "asc"),
        )
        for _replay_round in range(5):
            for kind, rows, order_kind in mixed_schedule:
                if kind == "legacy":
                    sim.step_legacy_single_flag()
                    continue
                if order_kind == "asc":
                    ord0 = list(range(rows))
                    ord1 = list(range(rows))
                elif order_kind == "desc":
                    ord0 = list(range(rows - 1, -1, -1))
                    ord1 = list(range(rows))
                else:
                    ord0 = [r for r in range(0, rows, 2)] + [r for r in range(1, rows, 2)]
                    ord1 = list(reversed(ord0))

                fo0 = [[0.25 * (r + 1) + 0.01 * j for j in range(n_embd)] for r in range(rows)]
                fo1 = [[-0.15 * (r + 1) + 0.02 * j for j in range(n_embd)] for r in range(rows)]
                sg0 = [0.3 * (r - 2) for r in range(rows)]
                sg1 = [-0.2 * (r - 1) for r in range(rows)]
                # Poison slots with eid == -1 using NaN/Inf to verify strict 0*NaN immunity!
                ids0 = [[(0 if k % 2 == 0 else -1) for k in range(4)] for _ in range(rows)]
                ids1 = [[(-1 if k % 2 == 0 else 1) for k in range(4)] for _ in range(rows)]
                wts0 = [[(0.5 if k % 2 == 0 else 0.0) for k in range(4)] for _ in range(rows)]
                wts1 = [[(0.0 if k % 2 == 0 else 0.5) for k in range(4)] for _ in range(rows)]
                d0 = [
                    [[(0.1 * (r + j + 1) if k % 2 == 0 else float("nan")) for j in range(n_embd)] for k in range(4)]
                    for r in range(rows)
                ]
                d1 = [
                    [[(float("inf") if k % 2 == 0 else -0.05 * (r + j + 1)) for j in range(n_embd)] for k in range(4)]
                    for r in range(rows)
                ]
                r_io = [[[0.02 * (h + 1) + 0.001 * j for j in range(n_embd)] for h in range(hc)] for _ in range(rows)]
                inj = [[0.1 * (h - 1.5) + 0.05 * r for h in range(hc)] for r in range(rows)]

                out_r, out_tap = sim.step_perrow_combine(
                    rows, n_embd, ord0, ord1, (fo0, fo1), (sg0, sg1), (d0, d1), (ids0, ids1), (wts0, wts1), r_io, inj, hc
                )
                for r in range(rows):
                    for j in range(n_embd):
                        self.assertTrue(math.isfinite(out_tap[r][j]), f"NaN/Inf leaked into tap_out[{r}][{j}]")
                        for h in range(hc):
                            self.assertTrue(math.isfinite(out_r[r][h][j]), f"NaN/Inf leaked into r_io[{r}][{h}][{j}]")

    # Subset {R2, R4}: Live hipcc gfx1030 ISA & resource budget gate
    def test_04_r4_live_gfx1030_isa_budget(self) -> None:
        stats, errs = compile_and_audit_gfx1030_isa(SRC_SYM_TP2)
        self.assertEqual(errs, [], "hipcc gfx1030 compilation failed:\n" + "\n".join(errs))

        # Table-driven ISA gate: (kernel_name, max_vgpr, max_lds, min_barriers)
        isa_contract: Tuple[Tuple[str, int, int, int], ...] = (
            (K_AR_PERROW, 48, 0, 3),
            (K_COMB_PERROW, 48, 0, 3),
        )
        failures: List[str] = []
        for kname, max_vgpr, max_lds, min_bar in isa_contract:
            if kname not in stats:
                failures.append(f"[{kname}] symbol missing from gfx1030 .amdgpu_metadata")
                continue
            st = stats[kname]
            if st.vgpr > max_vgpr:
                failures.append(f"[{kname}] vgpr={st.vgpr} > {max_vgpr}")
            if st.spill != 0:
                failures.append(f"[{kname}] vgpr_spill_count={st.spill} != 0")
            if st.priv != 0:
                failures.append(f"[{kname}] private_segment_fixed_size={st.priv} != 0")
            if st.lds > max_lds:
                failures.append(f"[{kname}] group_segment_fixed_size={st.lds} > {max_lds}")
            if st.glob_x4 <= 0:
                failures.append(f"[{kname}] global_load_dwordx4={st.glob_x4} == 0")
            if st.coherent_x4 <= 0:
                failures.append(f"[{kname}] coherent 128-bit load_dwordx4 glc count={st.coherent_x4} == 0")
            if st.atom_add <= 0:
                failures.append(f"[{kname}] global/flat_atomic_add count={st.atom_add} == 0 (Last-CTA counter missing!)")
            if st.barriers < min_bar:
                failures.append(f"[{kname}] s_barrier={st.barriers} < {min_bar}")
            if st.gl_inv <= 0:
                failures.append(f"[{kname}] buffer_gl0/1_inv count={st.gl_inv} == 0 (missing system-scope fence/acq)")
        self.assertEqual(failures, [], "R4 gfx1030 ISA gate failures:\n" + "\n".join(f"  {x}" for x in failures))

    # Subset {R1..R5}: 14 single-fault adversarial mutants -> 14/14 killed, 0 false positives
    def test_05_r5_adversarial_14_mutant_kill_matrix(self) -> None:
        # Use live source if it already satisfies R1..R3, otherwise validate our auditor on clean reference fixture
        live_findings = audit_all_static(self.src)
        base_src = self.src if not live_findings else CLEAN_REFERENCE_FIXTURE

        base_findings = audit_all_static(base_src)
        self.assertEqual(
            base_findings,
            [],
            "Baseline fixture had false positives:\n" + "\n".join(f"  [{f.rule}] {f.detail}" for f in base_findings),
        )

        mutants: Tuple[Tuple[str, Callable[[str], str], str], ...] = (
            (
                "M01_DROP_AR_DONE_CNT_FIELD",
                _sub_once(r"uint32_t\*\s*ar_done_cnt\s*\[\s*2\s*\]\s*=\s*\{\s*\}\s*;", "/* dropped ar_done_cnt */"),
                "R1_AR_DONE_CNT_FIELD_MISSING",
            ),
            (
                "M02_SHRINK_AR_FLAG_ALLOC_TO_4B",
                _sub_once(
                    r"sym_tp2_alloc_coherent_host\s*\(\s*&rt\.ar_flag_host\s*\[\s*d\s*\]\s*\[\s*s\s*\]\s*,\s*&f\s*,\s*ar_flag_bytes\s*\)",
                    "sym_tp2_alloc_coherent_host(&rt.ar_flag_host[d][s], &f, sizeof(uint32_t))",
                ),
                "R1_AR_FLAG_ALLOC_TOO_SMALL",
            ),
            (
                "M03_DROP_AR_DONE_CNT_CLEANUP_HIP",
                _sub_once(
                    r"if\s*\(\s*rt\.ar_done_cnt\s*\[\s*d\s*\]\s*\)\s*\{\s*\(void\)cudaFree\s*\(\s*rt\.ar_done_cnt\s*\[\s*d\s*\]\s*\)\s*;\s*rt\.ar_done_cnt\s*\[\s*d\s*\]\s*=\s*nullptr\s*;\s*\}",
                    "/* leaked ar_done_cnt */",
                ),
                "R1_AR_DONE_CNT_CLEANUP_MISSING_HIP",
            ),
            (
                "M04_ENV_INVALID_SILENT_FALLBACK",
                _sub_once(r"(HERD_ROCM_SYM_TP2_AR_PERROW_MAX_ROWS[\s\S]*?)std::abort\s*\(\s*\)\s*;", r"\1return 0;"),
                "R1_ENV_NOT_FAIL_CLOSED",
            ),
            (
                "M05_CTA0_EARLY_SEQ_WRITE",
                _sub_once(
                    r"if\s*\(\s*rows\s*==\s*1\s*\)\s*\{\s*\*local_seq\s*=\s*seq\s*;\s*\}\s*else\s+if\s*\(\s*atomicAdd\s*\(\s*local_done_cnt\s*,\s*1u?\s*\)\s*==\s*uint32_t\s*\(\s*rows\s*-\s*1\s*\)\s*\)\s*\{\s*\*local_done_cnt\s*=\s*0u?\s*;\s*\*local_seq\s*=\s*seq\s*;\s*\}",
                    "if (blockIdx.x == 0) { *local_seq = seq; }",
                ),
                "R2_CTA0_EARLY_SEQ_RACE",
            ),
            (
                "M06_DROP_DONE_CNT_RESET_GRAPH_DEADLOCK",
                _sub_once(r"\*local_done_cnt\s*=\s*0u?\s*;", "/* forgot reset -> Graph replay deadlock */"),
                "R2_DONE_CNT_RESET_MISSING",
            ),
            (
                "M07_DROP_PERROW_FLAG_STRIDE",
                _sub_once(r"size_t\s*\(\s*row\s*\)\s*\*\s*size_t\s*\(\s*kSymTp2PerRowFlagStride\s*\)", "size_t(0)"),
                "R2_PERROW_FLAG_STRIDE_MISSING",
            ),
            (
                "M08_DROP_PRE_FLAG_THREADFENCE",
                _sub_once(
                    r"(\bdst_peer\s*\[[^\n]+\n\s*\}\s*\n\s*)__threadfence_system\s*\(\s*\)\s*;",
                    r"\1/* dropped pre-flag fence */",
                ),
                "R2_PRE_FLAG_THREADFENCE_MISSING",
            ),
            (
                "M09_DROP_PRE_FLAG_SYNCTHREADS",
                _sub_once(
                    r"(\bdst_peer\s*\[[^\n]+\n\s*\}\s*\n\s*__threadfence_system\s*\(\s*\)\s*;\s*\n\s*)__syncthreads\s*\(\s*\)\s*;",
                    r"\1/* dropped pre-flag sync */",
                ),
                "R2_PRE_FLAG_SYNCTHREADS_MISSING",
            ),
            (
                "M10_REPLACE_VOL_LD_WITH_PLAIN_DEREF",
                _sub_once(r"sym_tp2_ld_vol_u4\s*\(\s*src_local\s*\+\s*idx8\s*\)", "src_local[idx8]"),
                "R2_COHERENT_VOL_LOAD_MISSING",
            ),
            (
                "M11_COMBINE_USE_LOCAL_TMP",
                _sub_once(
                    r"(sym_tp2_moe_combine_ar_gr_write_perrow_fp16_kernel[\s\S]*?const int row = int\(blockIdx\.x\);)",
                    r"\1 float* local_tmp = nullptr; (void)local_tmp;",
                ),
                "R2_COMBINE_LOCAL_TMP_FORBIDDEN",
            ),
            (
                "M12_DROP_EID_NEG_GUARD",
                _sub_once(
                    r"(sym_tp2_moe_combine_ar_gr_write_perrow_fp16_kernel[\s\S]*?)if\s*\(\s*eid\s*>=\s*0\s*\)",
                    r"\1if (true)",
                ),
                "R2_COMBINE_EID_NEG_GUARD",
            ),
            (
                "M13_DISPATCH_DROP_ROWS_BOUND",
                lambda s: re.sub(r"perrow_max\s*>\s*0\s*&&\s*rows\s*<=\s*perrow_max", "perrow_max > 0", s),
                "R3_AR_ROWS_BOUND_MISSING",
            ),
            (
                "M14_BREAK_1CTA_HELPER_REGRESSION",
                _sub_once(
                    r"\(ar_mode == 1\) \? 8 : \(ar_mode == 0 \? 1 : 3\)",
                    "(ar_mode == 1) ? 8 : 1",
                ),
                "R3_1CTA_MAX_ROWS_REGRESSION",
            ),
        )

        survived: List[str] = []
        for mname, mutator, expected_rule in mutants:
            mutated = mutator(base_src)
            m_findings = audit_all_static(mutated)
            rules = {f.rule for f in m_findings}
            if expected_rule not in rules:
                survived.append(f"{mname}: expected `{expected_rule}`, got {sorted(rules)}")
        self.assertEqual(survived, [], "Mutants survived:\n" + "\n".join(f"  {s}" for s in survived))


if __name__ == "__main__":
    unittest.main()
