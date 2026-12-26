#!/usr/bin/env python3
"""
Wave R20-2B Independent Adversarial TDD RED Suite:
  Full-Attention `mixed{2..5}` R=16 Single-Load on ROCm gfx1030 (`imma_repack.hip`)
===================================================================================

Target:
  ../PolyStrataHerd-rocm/features/grouped-moe/src/imma_repack.hip
    - `exec_c64_fw256_tile_2048_prequant_rN<R>`: extend to R==16 on HIP/ROCm
      (1-pass `kStride=512, kPasses=1`, 32 KiB LDS matching 2 CTA/CU @ VGPR<=64,
      0 swap barriers), while keeping MUSA strictly `R in {2,4,8}` & 2 KiB SMEM.
    - `imma_mixed{2,3,4,5}_u4u8_prequant_rN_kernel<16>`: instantiated on HIP/ROCm
      with `__shared__ uint32_t sx[16 * 512]` (32,768 B); MUSA stays `sx[512]`.
    - `imma_mixed_u4u8_decode_prequant`: on HIP/ROCm dispatches `rows in [9..16]`
      to single-launch `R=16` (`grid=(total_nb, 1)`, eliminating 2x QKV/Gate weight
      re-read!), while keeping `rows in [5..8]->R=8`, `[3..4]->R=4`, `[1..2]->R=2`,
      and keeping MUSA `rows in [9..16]->R=8 (grid.y=2)` completely untouched.

Ordered Requirements (N = 5, precedence & dependency order):
  R1_4MODE_ISOLATION_AND_MUSA_GUARD
  R2_HOST_DISPATCH_TABLE_AND_SINGLELOAD_GRID
  R3_LIVE_GFX1030_ISA_HARD_GATES
  R4_LIVE_CPP20_256T_ASAN_UBSAN_GOLDEN_PARITY
  R5_ADVERSARIAL_12_MUTANT_KILL_MATRIX

Algorithm G Case Coordinates:
  build_mode(4) x kernel_family(4) x rows(12) x dtype_mix(3) x
  n_out_align(3) x u8_first_env(2) x input_dist(4) x out_scale_sign(3).

Runnable command:
  PYTHONDONTWRITEBYTECODE=1 python3 -B \
    /home/kunweiz/PolyStrataHerd-rocm/features/grouped-moe/tests/rocm_wave_r20_mixed_r16_singleload_test.py -v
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
from typing import Callable, Dict, List, Optional, Sequence, Tuple


REPO_ROOT = Path(__file__).resolve().parents[3]
GM_SRC = REPO_ROOT / "features" / "grouped-moe" / "src"
GM_INC = REPO_ROOT / "features" / "grouped-moe" / "include"
CORE_INC = REPO_ROOT / "features" / "core" / "include"
MUSA_COMPAT_INC = REPO_ROOT / "features" / "musa-compat" / "include"
UPSTREAM_INC = REPO_ROOT / "third_party" / "upstream" / "engine" / "include"
HIP_COMPAT_INC = UPSTREAM_INC / "strata" / "hip_compat"

SRC_REPACK = GM_SRC / "imma_repack.hip"

FN_REDUCE4 = "imma_reduce4_u32_pair_smem"
FN_EXEC_PREQ = "exec_c64_fw256_tile_2048_prequant_rN"
FN_MIXED_PREQ_ALL: Tuple[str, ...] = (
    "imma_mixed2_u4u8_prequant_rN_kernel",
    "imma_mixed3_u4u8_prequant_rN_kernel",
    "imma_mixed4_u4u8_prequant_rN_kernel",
    "imma_mixed5_u4u8_prequant_rN_kernel",
)
FN_HOST_DISPATCH = "imma_mixed_u4u8_decode_prequant"

ORDERED_REQS: Tuple[str, ...] = (
    "R1_4MODE_ISOLATION_AND_MUSA_GUARD",
    "R2_HOST_DISPATCH_TABLE_AND_SINGLELOAD_GRID",
    "R3_LIVE_GFX1030_ISA_HARD_GATES",
    "R4_LIVE_CPP20_256T_ASAN_UBSAN_GOLDEN_PARITY",
    "R5_ADVERSARIAL_12_MUTANT_KILL_MATRIX",
)

# Meaningful CCT subsets from 2^5 power set, ordered highest defect-interaction risk first.
CCT_SUBSETS: Tuple[Tuple[Tuple[str, ...], str], ...] = (
    (
        ("R1_4MODE_ISOLATION_AND_MUSA_GUARD",),
        "4-mode preprocessor balance + HIP R=16 1-pass contract + MUSA 2 KiB / no-R16 isolation",
    ),
    (
        ("R1_4MODE_ISOLATION_AND_MUSA_GUARD", "R2_HOST_DISPATCH_TABLE_AND_SINGLELOAD_GRID"),
        "Live C++20 host dispatch matrix across HIP vs MUSA x rows(0..17) x count(2..5) x u8_first(0,1) x invalid guards",
    ),
    (
        ("R1_4MODE_ISOLATION_AND_MUSA_GUARD", "R2_HOST_DISPATCH_TABLE_AND_SINGLELOAD_GRID", "R3_LIVE_GFX1030_ISA_HARD_GATES"),
        "Real hipcc --offload-arch=gfx1030 -O3 -S ISA gates on all 4 mixed{2..5}<16> kernels + <8> regression",
    ),
    (
        ("R1_4MODE_ISOLATION_AND_MUSA_GUARD", "R4_LIVE_CPP20_256T_ASAN_UBSAN_GOLDEN_PARITY"),
        "Real C++20 256T ASan+UBSan golden 0-ULP parity on mixed{2..5}<16> x rows{9,11,15,16} + exact-size OOB + poison LDS + dyn_bar",
    ),
    (
        ORDERED_REQS,
        "Zero-FP canonical golden fixture + 12/12 adversarial single-fault mutant kill matrix",
    ),
)

COMPILE_MODES: Dict[str, Dict[str, int]] = {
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
    },
    "MUSA_CXX_HOST": {
        "__MUSA_BUILD__": 1,
        "HERD_IMMA_REPACK_ENGINE": 1,
    },
}


@dataclass(frozen=True)
class Finding:
    rule: str
    target: str
    detail: str


@dataclass(frozen=True)
class KernelIsaStats:
    name: str
    vgpr: int
    sgpr: int
    vgpr_spill: int
    sgpr_spill: int
    priv: int
    lds: int
    flat_all: int
    barriers: int
    udot4: int
    sdot4: int
    ds_swizzle: int
    traps: int


# ============================================================================
# Comment stripping, exact conditional preprocessing, and braced extraction
# ============================================================================


def strip_comments_keep_lines(src: str) -> str:
    out: List[str] = []
    i = 0
    n = len(src)
    while i < n:
        c = src[i]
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
        if c in ('"', "'"):
            q = c
            out.append(c)
            i += 1
            while i < n:
                ch = src[i]
                out.append(ch)
                if ch == "\\" and i + 1 < n:
                    out.append(src[i + 1])
                    i += 2
                    continue
                i += 1
                if ch == q:
                    break
            continue
        out.append(c)
        i += 1
    return "".join(out)


def _eval_pp_expr(expr: str, defs: Dict[str, int]) -> bool:
    e = expr.strip()

    def _repl_def(m: re.Match[str]) -> str:
        nm = m.group(1) or m.group(2)
        return "1" if nm in defs else "0"

    e = re.sub(r"\bdefined\s*\(\s*([A-Za-z_]\w*)\s*\)|\bdefined\s+([A-Za-z_]\w*)", _repl_def, e)
    e = e.replace("&&", " and ").replace("||", " or ")
    e = re.sub(r"!(?!=)", " not ", e)
    e = re.sub(r"\b(\d+)[uUlL]+\b", r"\1", e)

    def _repl_id(m: re.Match[str]) -> str:
        tok = m.group(0)
        if tok in ("and", "or", "not"):
            return tok
        return str(defs.get(tok, 0))

    e = re.sub(r"\b[A-Za-z_]\w*\b", _repl_id, e)
    try:
        return bool(eval(e, {"__builtins__": {}}, {}))
    except Exception:
        return False


def preprocess_mode(src: str, defs: Dict[str, int]) -> Tuple[str, List[str]]:
    clean = strip_comments_keep_lines(src)
    lines = clean.splitlines(keepends=True)
    out: List[str] = []
    errs: List[str] = []
    # Stack entries: [parent_active, any_branch_taken, current_active, seen_else]
    stack: List[List[bool]] = []
    i = 0
    while i < len(lines):
        raw_ln = lines[i]
        ln = raw_ln
        while ln.rstrip("\r\n").endswith("\\") and i + 1 < len(lines):
            i += 1
            ln = ln.rstrip("\r\n")[:-1] + " " + lines[i]
        s = ln.lstrip()
        if s.startswith("#"):
            m_if = re.match(r"#\s*(ifdef|ifndef|if|elif|else|endif)\b(.*)$", s)
            if m_if:
                kw, rest = m_if.group(1), m_if.group(2).strip()
                parent_act = all(st[2] for st in stack)
                if kw == "ifdef":
                    cond = rest.split()[0] in defs if rest else False
                    cur = parent_act and cond
                    stack.append([parent_act, cur, cur, False])
                elif kw == "ifndef":
                    cond = (rest.split()[0] not in defs) if rest else False
                    cur = parent_act and cond
                    stack.append([parent_act, cur, cur, False])
                elif kw == "if":
                    cond = _eval_pp_expr(rest, defs)
                    cur = parent_act and cond
                    stack.append([parent_act, cur, cur, False])
                elif kw == "elif":
                    if not stack or stack[-1][3]:
                        errs.append(f"line {i + 1}: stray #elif")
                    else:
                        top = stack[-1]
                        cond = (not top[1]) and _eval_pp_expr(rest, defs)
                        top[2] = top[0] and cond
                        top[1] = top[1] or top[2]
                elif kw == "else":
                    if not stack or stack[-1][3]:
                        errs.append(f"line {i + 1}: stray #else")
                    else:
                        top = stack[-1]
                        top[3] = True
                        top[2] = top[0] and (not top[1])
                        top[1] = True
                elif kw == "endif":
                    if not stack:
                        errs.append(f"line {i + 1}: stray #endif")
                    else:
                        stack.pop()
                out.append("\n")
                i += 1
                continue
        if all(st[2] for st in stack):
            out.append(ln)
        else:
            out.append("\n")
        i += 1
    if stack:
        errs.append(f"unclosed #if stack depth={len(stack)}")
    return "".join(out), errs


def find_matching_paren(text: str, open_pos: int) -> int:
    depth = 0
    for i in range(open_pos, len(text)):
        if text[i] == "(":
            depth += 1
        elif text[i] == ")":
            depth -= 1
            if depth == 0:
                return i
    return -1


def extract_launch_bounds_args(code: str) -> Optional[List[str]]:
    m = re.search(r"__launch_bounds__\s*\(", code)
    if not m:
        return None
    p_open = code.find("(", m.start())
    p_close = find_matching_paren(code, p_open)
    if p_close < 0:
        return None
    inner = code[p_open + 1 : p_close]
    args: List[str] = []
    depth = 0
    cur: List[str] = []
    for ch in inner:
        if ch == "(":
            depth += 1
            cur.append(ch)
        elif ch == ")":
            depth -= 1
            cur.append(ch)
        elif ch == "," and depth == 0:
            args.append("".join(cur).strip())
            cur = []
        else:
            cur.append(ch)
    if cur:
        args.append("".join(cur).strip())
    return args


def strip_launch_bounds(code: str) -> str:
    out: List[str] = []
    pos = 0
    while True:
        m = re.search(r"__launch_bounds__\s*\(", code[pos:])
        if not m:
            out.append(code[pos:])
            break
        start = pos + m.start()
        p_open = pos + m.end() - 1
        p_close = find_matching_paren(code, p_open)
        if p_close < 0:
            out.append(code[pos:])
            break
        out.append(code[pos:start])
        pos = p_close + 1
    return "".join(out)


def find_matching_brace(text: str, open_pos: int) -> int:
    depth = 0
    i = open_pos
    n = len(text)
    while i < n:
        c = text[i]
        if c in ('"', "'"):
            q = c
            i += 1
            while i < n:
                if text[i] == "\\" and i + 1 < n:
                    i += 2
                    continue
                if text[i] == q:
                    i += 1
                    break
                i += 1
            continue
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                return i
        i += 1
    return -1


def extract_function_block(text: str, fn_name: str) -> Optional[str]:
    pat = re.compile(rf"\b{re.escape(fn_name)}\s*\(", re.M)
    for m in pat.finditer(text):
        # Walk backwards to line start / template<...> header
        pos = m.start()
        line_start = text.rfind("\n", 0, pos) + 1
        prefix_chunk = text[max(0, line_start - 400) : pos]
        # Skip calls inside other functions (must have return type or template before it)
        header_seg = text[line_start:pos].strip()
        if any(tok in header_seg for tok in ("return ", "=", "if ", "else ", ";")):
            continue
        # Find matching ')' of parameter list
        p_open = text.find("(", m.start())
        depth = 0
        p_close = -1
        for k in range(p_open, len(text)):
            if text[k] == "(":
                depth += 1
            elif text[k] == ")":
                depth -= 1
                if depth == 0:
                    p_close = k
                    break
        if p_close < 0:
            continue
        # Next non-whitespace after qualifiers (noexcept/const) must be '{' (not ';')
        tail = text[p_close + 1 : p_close + 120]
        m_brace = re.match(r"\s*(?:noexcept\s*)?\{", tail)
        if not m_brace:
            continue
        ob = p_close + 1 + m_brace.end() - 1
        cb = find_matching_brace(text, ob)
        if cb < 0:
            continue
        # Walk back up to include template<...> and __global__/__device__ lines
        start = line_start
        while start > 0:
            prev_nl = text.rfind("\n", 0, start - 1)
            prev_line = text[prev_nl + 1 : start].strip()
            if prev_line == "":
                break
            if re.match(
                r"^(?:template\s*<|__global__|__device__|__host__|__forceinline__|static\s|inline\s|bool\s|void\s)",
                prev_line,
            ):
                start = prev_nl + 1
            else:
                break
        return text[start : cb + 1]
    return None


def eval_cpp_int_expr(expr: str, env_vars: Dict[str, int]) -> Optional[int]:
    """Evaluate simple C++ integer/ternary constexpr expression with given bindings."""
    s = expr.strip()
    s = re.sub(r"\b(\d+)[uUlL]+\b", r"\1", s)
    # Translate nested C++ ternary `cond ? a : b` recursively into Python `(a if cond else b)`
    def _split_ternary(e: str) -> str:
        e = e.strip()
        while e.startswith("(") and e.endswith(")"):
            depth = 0
            ok = True
            for idx, ch in enumerate(e):
                if ch == "(":
                    depth += 1
                elif ch == ")":
                    depth -= 1
                    if depth == 0 and idx != len(e) - 1:
                        ok = False
                        break
            if ok:
                e = e[1:-1].strip()
            else:
                break
        depth = 0
        q_pos = -1
        for idx, ch in enumerate(e):
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
            elif ch == "?" and depth == 0:
                q_pos = idx
                break
        if q_pos < 0:
            return e
        depth = 0
        q_depth = 0
        c_pos = -1
        for idx in range(q_pos + 1, len(e)):
            ch = e[idx]
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
            elif ch == "?" and depth == 0:
                q_depth += 1
            elif ch == ":" and depth == 0:
                if q_depth == 0:
                    c_pos = idx
                    break
                q_depth -= 1
        if c_pos < 0:
            return e
        cond = _split_ternary(e[:q_pos])
        t_br = _split_ternary(e[q_pos + 1 : c_pos])
        f_br = _split_ternary(e[c_pos + 1 :])
        return f"(({t_br}) if ({cond}) else ({f_br}))"

    py_e = _split_ternary(s)
    py_e = py_e.replace("&&", " and ").replace("||", " or ").replace("/", "//")
    try:
        val = eval(py_e, {"__builtins__": {}}, dict(env_vars))
        return int(val)
    except Exception:
        return None


def eval_cpp_bool_expr(expr: str, env_vars: Dict[str, int]) -> Optional[bool]:
    s = expr.strip()
    s = re.sub(r"\b(\d+)[uUlL]+\b", r"\1", s)
    s = s.replace("&&", " and ").replace("||", " or ")
    s = re.sub(r"!(?!=)", " not ", s)
    try:
        return bool(eval(s, {"__builtins__": {}}, dict(env_vars)))
    except Exception:
        return None


# ============================================================================
# R1 Auditor: 4-Mode Preprocessing Isolation & MUSA 2 KiB Guard
# ============================================================================


def audit_r1_static(raw_src: str) -> List[Finding]:
    findings: List[Finding] = []
    views: Dict[str, str] = {}
    for mname, defs in COMPILE_MODES.items():
        v, errs = preprocess_mode(raw_src, defs)
        for e in errs:
            findings.append(Finding("R1_PP_UNBALANCED", mname, e))
        views[mname] = v
    if findings:
        return findings

    hip_dev = views["HIP_DEVICE"]
    musa_dev = views["MUSA_DEVICE"]
    hip_host = views["HIP_CXX_HOST"]
    musa_host = views["MUSA_CXX_HOST"]

    # 1. exec_c64_fw256_tile_2048_prequant_rN contract on HIP_DEVICE vs MUSA_DEVICE
    exec_hip = extract_function_block(hip_dev, FN_EXEC_PREQ)
    exec_musa = extract_function_block(musa_dev, FN_EXEC_PREQ)
    if not exec_hip:
        findings.append(Finding("R1_HIP_EXEC_MISSING", FN_EXEC_PREQ, "missing in HIP_DEVICE"))
        return findings
    if not exec_musa:
        findings.append(Finding("R1_MUSA_EXEC_MISSING", FN_EXEC_PREQ, "missing in MUSA_DEVICE"))
        return findings

    # 1a. static_assert(R == ...) check: HIP must allow R in {2,4,8,16}; MUSA must allow {2,4,8} and REJECT 16
    sa_hip = re.search(r"static_assert\s*\(([^;]+?)(?:,[^;]+)?\)\s*;", exec_hip)
    if not sa_hip:
        findings.append(Finding("R1_HIP_STATIC_ASSERT_MISSING", FN_EXEC_PREQ, "missing static_assert on R in HIP_DEVICE"))
    else:
        for r_ok in (2, 4, 8, 16):
            if eval_cpp_bool_expr(sa_hip.group(1), {"R": r_ok}) is not True:
                findings.append(
                    Finding(
                        "R1_HIP_R16_NOT_ENABLED",
                        FN_EXEC_PREQ,
                        f"HIP static_assert({sa_hip.group(1).strip()}) rejects R={r_ok}",
                    )
                )

    sa_musa = re.search(r"static_assert\s*\(([^;]+?)(?:,[^;]+)?\)\s*;", exec_musa)
    if not sa_musa:
        findings.append(Finding("R1_MUSA_STATIC_ASSERT_MISSING", FN_EXEC_PREQ, "missing static_assert on R in MUSA_DEVICE"))
    else:
        for r_ok in (2, 4, 8):
            if eval_cpp_bool_expr(sa_musa.group(1), {"R": r_ok}) is not True:
                findings.append(
                    Finding(
                        "R1_MUSA_REGRESSION",
                        FN_EXEC_PREQ,
                        f"MUSA static_assert({sa_musa.group(1).strip()}) rejects R={r_ok}",
                    )
                )
        if eval_cpp_bool_expr(sa_musa.group(1), {"R": 16}) is not False:
            findings.append(
                Finding(
                    "R1_MUSA_R16_LEAK",
                    FN_EXEC_PREQ,
                    f"MUSA static_assert({sa_musa.group(1).strip()}) must reject R=16 (2 KiB SMEM guard)",
                )
            )

    # 1b. Table-driven constexpr evaluation of kStride & kPasses across (mode x R)
    def _extract_k_pair(body: str) -> Tuple[Optional[str], Optional[str]]:
        ms = re.search(r"constexpr\s+int\s+kStride\s*=\s*([^;]+);", body)
        mp = re.search(r"constexpr\s+int\s+kPasses\s*=\s*([^;]+);", body)
        return (ms.group(1) if ms else None, mp.group(1) if mp else None)

    ks_h, kp_h = _extract_k_pair(exec_hip)
    ks_m, kp_m = _extract_k_pair(exec_musa)
    constexpr_specs: Tuple[Tuple[str, Optional[str], Optional[str], int, Tuple[int, int], str], ...] = (
        ("HIP_DEVICE", ks_h, kp_h, 2, (512, 1), "R1_HIP_1PASS_CONTRACT"),
        ("HIP_DEVICE", ks_h, kp_h, 4, (512, 1), "R1_HIP_1PASS_CONTRACT"),
        ("HIP_DEVICE", ks_h, kp_h, 8, (512, 1), "R1_HIP_1PASS_CONTRACT"),
        ("HIP_DEVICE", ks_h, kp_h, 16, (512, 1), "R1_HIP_1PASS_CONTRACT"),
        ("MUSA_DEVICE", ks_m, kp_m, 2, (256, 2), "R1_MUSA_SMEM_REGRESSION"),
        ("MUSA_DEVICE", ks_m, kp_m, 4, (128, 4), "R1_MUSA_SMEM_REGRESSION"),
        ("MUSA_DEVICE", ks_m, kp_m, 8, (64, 8), "R1_MUSA_SMEM_REGRESSION"),
    )
    for mtag, s_expr, p_expr, r_val, exp, rule in constexpr_specs:
        if not s_expr or not p_expr:
            findings.append(Finding(rule, f"{mtag}:{FN_EXEC_PREQ}", "missing kStride or kPasses constexpr"))
            continue
        got = (eval_cpp_int_expr(s_expr, {"R": r_val}), eval_cpp_int_expr(p_expr, {"R": r_val}))
        if got != exp:
            findings.append(
                Finding(
                    rule,
                    f"{mtag}:{FN_EXEC_PREQ}<R={r_val}>",
                    f"(kStride, kPasses)={got}, expected {exp}",
                )
            )

    # 2. All 4 wrapper kernels: sx sizing + __launch_bounds__ on HIP_DEVICE vs MUSA_DEVICE
    for kname in FN_MIXED_PREQ_ALL:
        kh = extract_function_block(hip_dev, kname)
        km = extract_function_block(musa_dev, kname)
        if not kh:
            findings.append(Finding("R1_HIP_WRAPPER_MISSING", kname, "missing in HIP_DEVICE"))
            continue
        if not km:
            findings.append(Finding("R1_MUSA_WRAPPER_MISSING", kname, "missing in MUSA_DEVICE"))
            continue

        # HIP sx size must evaluate to R * 512 uint32_t across R in {2,4,8,16} (32,768 B for R=16)
        m_sx_h = re.search(r"__shared__\s+uint32_t\s+sx\s*\[\s*([^\]]+)\s*\]\s*;", kh)
        if not m_sx_h:
            findings.append(Finding("R1_HIP_SX_MISSING", kname, "missing __shared__ uint32_t sx[...] in HIP_DEVICE"))
        else:
            for r_val in (2, 4, 8, 16):
                sz = eval_cpp_int_expr(m_sx_h.group(1), {"R": r_val})
                if sz != r_val * 512:
                    findings.append(
                        Finding(
                            "R1_HIP_SX_SIZE_BAD",
                            f"{kname}<{r_val}>",
                            f"HIP sx[{m_sx_h.group(1).strip()}] evaluates to {sz} u32, expected {r_val * 512}",
                        )
                    )

        # HIP __launch_bounds__(256, min_blocks): for R==16, 32 KiB LDS fits at most 2 CTA/CU on 64 KiB CU!
        lb_args = extract_launch_bounds_args(kh)
        if lb_args and len(lb_args) >= 2:
            lb_r16 = eval_cpp_int_expr(lb_args[1], {"R": 16})
            if lb_r16 is not None and lb_r16 > 2:
                findings.append(
                    Finding(
                        "R1_HIP_LAUNCH_BOUNDS_R16_OVERCONSTRAINED",
                        kname,
                        f"__launch_bounds__({lb_args[0]}, {lb_args[1]}) evaluates to {lb_r16} > 2 for R=16 (32 KiB LDS max 2 CTA/CU; forces VGPR spill!)",
                    )
                )

        # MUSA sx size must strictly stay 512 u32 (2,048 B) with zero R*512 or 16*512 leak
        m_sx_m = re.search(r"__shared__\s+uint32_t\s+sx\s*\[\s*([^\]]+)\s*\]\s*;", km)
        if not m_sx_m:
            findings.append(Finding("R1_MUSA_SX_MISSING", kname, "missing __shared__ uint32_t sx[...] in MUSA_DEVICE"))
        else:
            for r_val in (2, 4, 8):
                sz = eval_cpp_int_expr(m_sx_m.group(1), {"R": r_val})
                if sz != 512:
                    findings.append(
                        Finding(
                            "R1_MUSA_SX_LEAK",
                            f"{kname}<{r_val}>",
                            f"MUSA sx[{m_sx_m.group(1).strip()}] evaluates to {sz} u32 (must stay 512 = 2 KiB)",
                        )
                    )

    # 3. Host dispatch presence check (detailed behavior verified live in R2)
    dh_hip = extract_function_block(hip_host, FN_HOST_DISPATCH)
    dh_musa = extract_function_block(musa_host, FN_HOST_DISPATCH)
    if not dh_hip:
        findings.append(Finding("R1_HIP_DISPATCH_MISSING", FN_HOST_DISPATCH, "missing in HIP_CXX_HOST"))
    if not dh_musa:
        findings.append(Finding("R1_MUSA_DISPATCH_MISSING", FN_HOST_DISPATCH, "missing in MUSA_CXX_HOST"))
    elif re.search(r"integral_constant\s*<\s*int\s*,\s*16\s*>|prequant_rN_kernel\s*<\s*16\s*>", dh_musa):
        findings.append(
            Finding(
                "R1_MUSA_DISPATCH_R16_LEAK",
                FN_HOST_DISPATCH,
                "MUSA_CXX_HOST must never instantiate or dispatch R=16",
            )
        )

    return findings


# ============================================================================
# R2 Live C++20 Host Dispatch Matrix Runner (HIP_CXX_HOST & MUSA_CXX_HOST)
# ============================================================================


def _hostify_dispatch_fn(fn_src: str) -> str:
    """Rewrite CUDA/HIP triple-chevron kernel launches inside imma_mixed_u4u8_decode_prequant
    into direct calls to mock host template functions recording exact (count, R, grid, block, args)."""
    def _repl_launch(m: re.Match[str]) -> str:
        k_cnt = m.group(1)
        r_tpl = m.group(2).strip()
        grid_expr = m.group(3).strip()
        blk_expr = m.group(4).strip()
        return f"mock_launch_mixed<{k_cnt}, {r_tpl}>({grid_expr}, {blk_expr}, "

    out = re.sub(
        r"imma_mixed([2345])_u4u8_prequant_rN_kernel\s*<\s*([^>]+?)\s*>\s*<<<\s*([^,]+)\s*,\s*([^,]+)\s*,[^>]+>>>\s*\(",
        _repl_launch,
        fn_src,
    )
    out = re.sub(
        r"imma_mixed([234])_u4u8_souter_n8_2_kernel\s*<\s*([^>]+?)\s*>\s*<<<[^>]+>>>\s*\(",
        lambda m: f"mock_launch_extra({m.group(1)}, ",
        out,
    )
    out = re.sub(
        r"imma_mixed4_u4u8_prequant_(?:pxsum_r2_persist128|pxsum_r2|r2_persist128|r2_1pass4k)_kernel\s*<<<[^>]+>>>\s*\(",
        "mock_launch_extra(4, ",
        out,
    )
    return out


def run_live_r2_dispatch_matrix(raw_src: str, tmpdir: Path) -> List[Finding]:
    findings: List[Finding] = []
    mode_specs = (
        ("HIP_CXX_HOST", True),
        ("MUSA_CXX_HOST", False),
    )
    for mode_name, expect_r16_on_9_16 in mode_specs:
        view, errs = preprocess_mode(raw_src, COMPILE_MODES[mode_name])
        if errs:
            findings.append(Finding("R2_DISPATCH_PP_ERR", mode_name, "; ".join(errs)))
            continue
        fn_src = extract_function_block(view, FN_HOST_DISPATCH)
        if not fn_src:
            findings.append(Finding("R2_DISPATCH_EXTRACT_FAIL", mode_name, f"{FN_HOST_DISPATCH} not found"))
            continue
        host_fn = _hostify_dispatch_fn(fn_src)
        # Ensure no unrewritten <<< remains
        if "<<<" in host_fn:
            findings.append(Finding("R2_DISPATCH_UNREWRITTEN_LAUNCH", mode_name, "unhandled <<< launch syntax in dispatch"))
            continue

        has_musa_r3 = ("if (cx.rows == 3)" in host_fn)
        cpp_code = f"""
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <type_traits>
#include <vector>

struct dim3 {{
    unsigned x = 1, y = 1, z = 1;
    dim3() = default;
    dim3(unsigned ax, unsigned ay = 1, unsigned az = 1) : x(ax), y(ay), z(az) {{}}
}};
using cudaStream_t = void*;

struct ImmaGrMatDesc {{
    const void* base = nullptr;
    size_t scales_off = 0;
    size_t wsums_off = 0;
    int n_in = 0;
    int n_out = 0;
    int n_out_padded = 0;
    bool is_u4 = false;
    float out_scale = 1.0f;
    bool is_u3 = false;
}};

struct ImmaCompactX {{
    const uint32_t* x_u32 = nullptr;
    const float* x_scales = nullptr;
    const uint32_t* x_sums = nullptr;
    const float* x_part_sums = nullptr;
    int n_part_sums = 0;
    int n_in = 0;
    int rows = 0;
}};

static inline bool imma_musa_mixed_r16_souter_enabled() noexcept {{ return false; }}
static inline bool imma_mixed_persist128_enabled() noexcept {{ return false; }}
static inline bool imma_mixed4_1pass_4k_r2_enabled() noexcept {{ return false; }}

template <typename... Args>
static void mock_launch_extra(int, Args&&...) {{}}

struct LaunchRec {{
    int count = 0;
    int R = 0;
    unsigned gx = 0, gy = 0, gz = 0;
    unsigned bx = 0;
    int rows = 0;
    bool u4_order[5] = {{}};
}};

static std::vector<LaunchRec> g_launches;

template <int COUNT, int R, typename... Args>
static void mock_launch_mixed(dim3 grid, unsigned block,
                              const uint32_t*, const float*, const uint32_t*, int rows,
                              Args... args) {{
    LaunchRec rec{{}};
    rec.count = COUNT;
    rec.R = R;
    rec.gx = grid.x;
    rec.gy = grid.y;
    rec.gz = grid.z;
    rec.bx = block;
    rec.rows = rows;
    // Capture is_u4 flags (every 8th arg of each matrix tuple: b, sc, ws, y, no, nb, os, u4)
    auto capture = [&](auto&&... rest) {{
        int idx = 0;
        auto push_u4 = [&](auto v) {{
            if ((idx & 7) == 7) {{
                const int mi = idx >> 3;
                if (mi < 5) rec.u4_order[mi] = static_cast<bool>(v);
            }}
            ++idx;
        }};
        (push_u4(rest), ...);
    }};
    capture(args...);
    g_launches.push_back(rec);
}}

{host_fn}

int main() {{
    constexpr bool kHipR16 = {"true" if expect_r16_on_9_16 else "false"};
    constexpr bool kMusaR3 = {"true" if has_musa_r3 else "false"};
    uint32_t dummy_u32[4] = {{}};
    float dummy_f32[4] = {{}};
    uint8_t dummy_w[5][16] = {{}};
    float dummy_y[5][16] = {{}};
    void* dummy_st = reinterpret_cast<void*>(0x1234);

    // Table-driven CCT over count(2..5) x rows(1..16)
    const int n_outs[5] = {{67, 64, 131, 61, 128}};
    const int n_pads[5] = {{128, 64, 192, 64, 128}};
    const bool is_u4s[5] = {{true, false, true, false, true}};
    ImmaGrMatDesc mats[5];
    float* ys[5];
    for (int i = 0; i < 5; ++i) {{
        mats[i] = {{dummy_w[i], 0u, 0u, 2048, n_outs[i], n_pads[i], is_u4s[i], 1.0f, false}};
        ys[i] = dummy_y[i];
    }}

    for (int count = 2; count <= 5; ++count) {{
        int exp_nb = 0;
        for (int i = 0; i < count; ++i) exp_nb += (n_pads[i] >> 6);
        for (int rows = 1; rows <= 16; ++rows) {{
            g_launches.clear();
            ImmaCompactX cx{{dummy_u32, dummy_f32, dummy_u32, nullptr, 0, 2048, rows}};
            const bool ok = imma_mixed_u4u8_decode_prequant(mats, ys, count, cx, dummy_st);
            if (!ok || g_launches.size() != 1u) {{
                std::fprintf(stderr, "R2_DISPATCH_CALL_FAIL[%s] count=%d rows=%d ok=%d n=%zu\\n",
                             "{mode_name}", count, rows, int(ok), g_launches.size());
                return 1;
            }}
            const auto& r = g_launches[0];
            int exp_R = 2;
            if (rows >= 9) exp_R = kHipR16 ? 16 : 8;
            else if (rows >= 5) exp_R = 8;
            else if (!kHipR16 && kMusaR3 && rows == 3) exp_R = 3;
            else if (rows >= 3) exp_R = 4;
            const unsigned exp_gy = unsigned((rows + exp_R - 1) / exp_R);
            if (r.count != count || r.R != exp_R || r.gx != unsigned(exp_nb) ||
                r.gy != exp_gy || r.gz != 1u || r.bx != 256u || r.rows != rows) {{
                std::fprintf(stderr,
                             "R2_DISPATCH_GRID_MISMATCH[%s] count=%d rows=%d got=(cnt=%d,R=%d,gx=%u,gy=%u,bx=%u) exp=(cnt=%d,R=%d,gx=%d,gy=%u,bx=256)\\n",
                             "{mode_name}", count, rows, r.count, r.R, r.gx, r.gy, r.bx, count, exp_R, exp_nb, exp_gy);
                return 2;
            }}
            // Verify default U8-first ordering preserved (all false before true)
            bool seen_u4 = false;
            for (int i = 0; i < count; ++i) {{
                if (r.u4_order[i]) seen_u4 = true;
                else if (seen_u4) {{
                    std::fprintf(stderr, "R2_DISPATCH_U8_FIRST_BROKEN[%s] count=%d rows=%d\\n", "{mode_name}", count, rows);
                    return 3;
                }}
            }}
        }}
    }}

    // Negative / boundary rejection table (must fail closed with 0 launches)
    struct BadCase {{ const char* tag; int count; int n_in; int rows; bool is_u3; int n_pad0; }};
    const BadCase bads[] = {{
        {{"rows_0", 2, 2048, 0, false, 128}},
        {{"rows_17", 5, 2048, 17, false, 128}},
        {{"count_1", 1, 2048, 16, false, 128}},
        {{"count_6", 6, 2048, 16, false, 128}},
        {{"n_in_1024", 2, 1024, 16, false, 128}},
        {{"is_u3", 2, 2048, 16, true, 128}},
        {{"unaligned_pad", 2, 2048, 16, false, 70}},
    }};
    for (const auto& bc : bads) {{
        g_launches.clear();
        ImmaGrMatDesc bm[5];
        for (int i = 0; i < 5; ++i) bm[i] = mats[i];
        bm[0].is_u3 = bc.is_u3;
        bm[0].n_out_padded = bc.n_pad0;
        ImmaCompactX cx{{dummy_u32, dummy_f32, dummy_u32, nullptr, 0, bc.n_in, bc.rows}};
        const bool ok = imma_mixed_u4u8_decode_prequant(bm, ys, bc.count, cx, dummy_st);
        if (ok || !g_launches.empty()) {{
            std::fprintf(stderr, "R2_DISPATCH_BAD_CASE_ACCEPTED[%s:%s] ok=%d launches=%zu\\n",
                         "{mode_name}", bc.tag, int(ok), g_launches.size());
            return 4;
        }}
    }}

    std::printf("R2_DISPATCH_OK[%s]\\n", "{mode_name}");
    return 0;
}}
"""
        tmpdir.mkdir(parents=True, exist_ok=True)
        cpp_p = tmpdir / f"r2_dispatch_{mode_name.lower()}.cpp"
        bin_p = tmpdir / f"r2_dispatch_{mode_name.lower()}"
        cpp_p.write_text(cpp_code, encoding="utf-8")
        cproc = subprocess.run(
            ["g++", "-std=c++20", "-O2", str(cpp_p), "-o", str(bin_p)],
            capture_output=True, text=True, timeout=30,
        )
        if cproc.returncode != 0:
            findings.append(Finding("R2_DISPATCH_COMPILE_FAIL", mode_name, cproc.stderr[-1200:]))
            continue
        rproc = subprocess.run([str(bin_p)], capture_output=True, text=True, timeout=15)
        if rproc.returncode != 0 or f"R2_DISPATCH_OK[{mode_name}]" not in rproc.stdout:
            findings.append(
                Finding(
                    "R2_DISPATCH_BEHAVIOR_FAIL",
                    mode_name,
                    (rproc.stderr or rproc.stdout).strip()[:1200],
                )
            )
    return findings


# ============================================================================
# R3 Live hipcc --offload-arch=gfx1030 -O3 -S ISA Hard Gates
# ============================================================================


def compile_gfx1030_isa(src_path: Path) -> Tuple[Dict[str, KernelIsaStats], str]:
    hipcc = Path("/opt/rocm/bin/hipcc")
    if not hipcc.exists():
        found = shutil.which("hipcc")
        if not found:
            return {}, "hipcc not found"
        hipcc = Path(found)

    with tempfile.TemporaryDirectory(prefix="r20_mixed_r16_isa_") as td:
        asm_p = Path(td) / "imma_repack.s"
        cmd = [
            str(hipcc), "-O3", "-std=c++20", "--offload-arch=gfx1030",
            "-DSTRATA_USE_HIP=1", "-D__HIP_PLATFORM_AMD__=1",
            f"-I{HIP_COMPAT_INC}", f"-I{UPSTREAM_INC}", f"-I{CORE_INC}",
            f"-I{MUSA_COMPAT_INC}", f"-I{GM_INC}", f"-I{GM_SRC}",
            "-S", "--cuda-device-only", str(src_path), "-o", str(asm_p),
        ]
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
        if p.returncode != 0:
            return {}, f"hipcc failed rc={p.returncode}:\n{p.stderr[-1500:]}"
        txt = asm_p.read_text(encoding="utf-8", errors="ignore")

    meta: Dict[str, Dict[str, int]] = {}
    ym = re.search(r"amdhsa\.kernels:\s*\n(.*?)\n\.\.\.", txt, re.S)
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

    wanted_tokens = (
        "imma_mixed2_u4u8_prequant_rN_kernelILi16EE",
        "imma_mixed3_u4u8_prequant_rN_kernelILi16EE",
        "imma_mixed4_u4u8_prequant_rN_kernelILi16EE",
        "imma_mixed5_u4u8_prequant_rN_kernelILi16EE",
        "imma_mixed2_u4u8_prequant_rN_kernelILi8EE",
        "imma_mixed3_u4u8_prequant_rN_kernelILi8EE",
        "imma_mixed4_u4u8_prequant_rN_kernelILi8EE",
        "imma_mixed5_u4u8_prequant_rN_kernelILi8EE",
    )
    stats: Dict[str, KernelIsaStats] = {}
    for kname, md in meta.items():
        if not any(tok in kname for tok in wanted_tokens):
            continue
        pos = txt.find("\n" + kname + ":")
        if pos < 0:
            pos = txt.find(kname + ":")
        end = txt.find("\n.Lfunc_end", pos) if pos >= 0 else -1
        body = txt[pos:end] if (pos >= 0 and end > pos) else ""
        stats[kname] = KernelIsaStats(
            name=kname,
            vgpr=md["vgpr"],
            sgpr=md["sgpr"],
            vgpr_spill=md["vgpr_spill"],
            sgpr_spill=md["sgpr_spill"],
            priv=md["priv"],
            lds=md["lds"],
            flat_all=len(re.findall(r"\bflat_(?:load|store)\w*", body)),
            barriers=len(re.findall(r"\bs_barrier\b", body)),
            udot4=len(re.findall(r"\bv_dot4_u32_u8\b", body)),
            sdot4=len(re.findall(r"\bv_dot4_i32_i8\b", body)),
            ds_swizzle=len(re.findall(r"\bds_swizzle_b32\b", body)),
            traps=len(re.findall(r"\bs_trap\b", body)),
        )
    return stats, ""


def audit_r3_isa(stats: Dict[str, KernelIsaStats]) -> List[Finding]:
    findings: List[Finding] = []
    # (symbol_token, label, expected_lds, min_udot4, max_bar)
    gate_table: Tuple[Tuple[str, str, int, int, int], ...] = (
        ("imma_mixed2_u4u8_prequant_rN_kernelILi16EE", "mixed2<16>", 32768, 16, 2),
        ("imma_mixed3_u4u8_prequant_rN_kernelILi16EE", "mixed3<16>", 32768, 16, 2),
        ("imma_mixed4_u4u8_prequant_rN_kernelILi16EE", "mixed4<16>", 32768, 16, 2),
        ("imma_mixed5_u4u8_prequant_rN_kernelILi16EE", "mixed5<16>", 32768, 16, 2),
        ("imma_mixed2_u4u8_prequant_rN_kernelILi8EE", "mixed2<8>", 16384, 8, 2),
        ("imma_mixed3_u4u8_prequant_rN_kernelILi8EE", "mixed3<8>", 16384, 8, 2),
        ("imma_mixed4_u4u8_prequant_rN_kernelILi8EE", "mixed4<8>", 16384, 8, 2),
        ("imma_mixed5_u4u8_prequant_rN_kernelILi8EE", "mixed5<8>", 16384, 8, 2),
    )
    for tok, label, exp_lds, min_udot4, max_bar in gate_table:
        matches = [st for nm, st in stats.items() if tok in nm]
        if not matches:
            findings.append(Finding("R3_ISA_KERNEL_MISSING", label, f"symbol matching '{tok}' not emitted in gfx1030 asm"))
            continue
        st = matches[0]
        if st.vgpr <= 0 or st.vgpr > 64:
            findings.append(Finding("R3_ISA_VGPR_CLIFF", label, f"vgpr={st.vgpr} > 64 (breaks 2 CTA/CU)"))
        if st.vgpr_spill != 0 or st.sgpr_spill != 0:
            findings.append(Finding("R3_ISA_SPILL", label, f"vgpr_spill={st.vgpr_spill}, sgpr_spill={st.sgpr_spill}"))
        if st.priv != 0:
            findings.append(Finding("R3_ISA_PRIV", label, f"priv={st.priv} != 0"))
        if st.flat_all != 0:
            findings.append(Finding("R3_ISA_FLAT_LEAK", label, f"flat_all={st.flat_all} != 0"))
        if st.lds != exp_lds:
            findings.append(Finding("R3_ISA_LDS_MISMATCH", label, f"lds={st.lds} != expected {exp_lds}"))
        if st.barriers > max_bar:
            findings.append(Finding("R3_ISA_BARRIER_EXCESS", label, f"s_barrier={st.barriers} > {max_bar} (swap barrier leak!)"))
        if st.udot4 < min_udot4:
            findings.append(Finding("R3_ISA_UDOT4_LOW", label, f"v_dot4_u32_u8={st.udot4} < {min_udot4}"))
        if st.sdot4 != 0:
            findings.append(Finding("R3_ISA_SDOT4_LEAK", label, f"v_dot4_i32_i8={st.sdot4} != 0"))
        if st.ds_swizzle < 4:
            findings.append(Finding("R3_ISA_SWIZZLE_LOW", label, f"ds_swizzle_b32={st.ds_swizzle} < 4"))
        if st.traps != 0:
            findings.append(Finding("R3_ISA_TRAP_LEAK", label, f"s_trap={st.traps} != 0"))
    return findings


# ============================================================================
# R4 Live C++20 256-Thread ASan+UBSan Concurrent Golden 0-ULP Simulation
# ============================================================================


def _hostify_device_kernel(code: str) -> str:
    """Adapt extracted HIP_DEVICE kernel code for real 256-thread C++20 CPU ASan+UBSan execution.
    Replaces `__shared__ uint32_t sx[EXPR];` with an exact-sized, 0xA5-poisoned ASan heap buffer
    so undersized sx declarations immediately crash with heap-buffer-overflow!"""
    c = strip_launch_bounds(code)
    c = re.sub(
        r"__shared__\s+uint32_t\s+sx\s*\[\s*([^\]]+)\s*\]\s*;",
        r"constexpr size_t _qa_sx_len = static_cast<size_t>(\1); uint32_t* sx = g_pool->acquire_sx(_qa_sx_len);",
        c,
    )
    return c


def run_live_r4_256t_parity(raw_src: str, tmpdir: Path, sanitize: bool = True, fast_mode: bool = False) -> List[Finding]:
    findings: List[Finding] = []
    hip_dev, errs = preprocess_mode(raw_src, COMPILE_MODES["HIP_DEVICE"])
    if errs:
        findings.append(Finding("R4_SIM_PP_ERR", "HIP_DEVICE", "; ".join(errs)))
        return findings

    blocks: List[str] = []
    red_blk = extract_function_block(hip_dev, FN_REDUCE4)
    if red_blk:
        blocks.append(_hostify_device_kernel(red_blk))
    else:
        # Synthetic fixtures may omit imma_reduce4_u32_pair_smem; provide exact Wave32 definition
        blocks.append(
            "__device__ __forceinline__ void imma_reduce4_u32_pair_smem(unsigned int& a, unsigned int& b, uint32_t* s512) {\n"
            "    (void)s512;\n"
            "    a += __shfl_xor_sync(0xffffffffu, a, 1);\n"
            "    a += __shfl_xor_sync(0xffffffffu, a, 2);\n"
            "    b += __shfl_xor_sync(0xffffffffu, b, 1);\n"
            "    b += __shfl_xor_sync(0xffffffffu, b, 2);\n"
            "}\n"
        )

    exec_blk = extract_function_block(hip_dev, FN_EXEC_PREQ)
    if not exec_blk:
        findings.append(Finding("R4_SIM_EXTRACT_FAIL", FN_EXEC_PREQ, "missing in HIP_DEVICE"))
        return findings
    blocks.append(_hostify_device_kernel(exec_blk))

    for kname in FN_MIXED_PREQ_ALL:
        kb = extract_function_block(hip_dev, kname)
        if not kb:
            findings.append(Finding("R4_SIM_EXTRACT_FAIL", kname, "missing in HIP_DEVICE"))
            return findings
        blocks.append(_hostify_device_kernel(kb))

    extracted_code = "\n\n".join(blocks)
    fast_flag = "true" if fast_mode else "false"

    harness_cpp = f"""
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <thread>
#include <vector>

#define __global__
#define __device__
#define __host__
#define __forceinline__ inline
#define __restrict__
#define __HIP_DEVICE_COMPILE__ 1
#define __AMDGCN__ 1
#define HERD_GLOBAL_PTR(T) T*
#define HERD_AS_GLOBAL(T, ptr) (reinterpret_cast<T*>(ptr))
#define HERD_KEEP_REG_1(a) ((void)0)
#define HERD_KEEP_REG_2(a, b) ((void)0)
#define HERD_KEEP_REG_3(a, b, c) ((void)0)
#define HERD_KEEP_REG_4(a, b, c, d) ((void)0)
#define HERD_KEEP_REG_5(a, b, c, d, e) ((void)0)
#define HERD_KEEP_REG_6(a, b, c, d, e, f) ((void)0)
#ifndef __builtin_amdgcn_sched_barrier
#define __builtin_amdgcn_sched_barrier(x) ((void)(x))
#endif

struct dim3 {{ unsigned x, y, z; }};
struct uint4 {{ uint32_t x, y, z, w; }};
static inline uint4 make_uint4(uint32_t x, uint32_t y, uint32_t z, uint32_t w) {{ return {{x, y, z, w}}; }}
template <typename T> static inline T min(T a, T b) {{ return a < b ? a : b; }}
template <typename T> static inline T max(T a, T b) {{ return a > b ? a : b; }}

static thread_local dim3 threadIdx{{0, 0, 0}};
static thread_local dim3 blockIdx{{0, 0, 0}};
static thread_local dim3 gridDim{{1, 1, 1}};
static thread_local dim3 blockDim{{256, 1, 1}};

static inline uint32_t __dp4a(uint32_t a, uint32_t b, uint32_t c) {{
    uint32_t acc = c;
    for (int i = 0; i < 4; ++i) {{
        acc += ((a >> (i * 8)) & 0xFFu) * ((b >> (i * 8)) & 0xFFu);
    }}
    return acc;
}}

struct CtaPool {{
    static constexpr int kThreads = 256;
    static constexpr int kWarps = 8;

    std::atomic<uint32_t> bar_arrived{{0}};
    std::atomic<uint32_t> bar_gen{{0}};
    std::atomic<uint64_t> total_barriers{{0}};

    alignas(64) uint32_t shfl_buf[kWarps][32]{{}};
    std::atomic<uint32_t> w_arr[kWarps];
    std::atomic<uint32_t> w_gen[kWarps];

    // Exact-size ASan-checked dynamic shared memory buffer (fresh heap allocation per CTA so redzones hug exact n_u32!)
    std::unique_ptr<uint32_t[]> sx_buf;
    std::atomic<bool> sx_ready{{false}};

    std::vector<std::thread> workers;
    std::atomic<uint64_t> job_seq{{0}};
    std::atomic<uint32_t> job_done{{0}};
    std::atomic<bool> stop{{false}};
    std::function<void()> cur_fn;
    dim3 cur_bid{{}}, cur_gdim{{}};

    CtaPool() {{
        for (int w = 0; w < kWarps; ++w) {{
            w_arr[w].store(0);
            w_gen[w].store(0);
        }}
        workers.reserve(kThreads);
        for (int t = 0; t < kThreads; ++t) {{
            workers.emplace_back([this, t]() {{
                uint64_t seen = 0;
                while (true) {{
                    uint64_t s = job_seq.load(std::memory_order_acquire);
                    while (s == seen) {{
                        if (stop.load(std::memory_order_acquire)) return;
                        std::this_thread::yield();
                        s = job_seq.load(std::memory_order_acquire);
                    }}
                    seen = s;
                    if (stop.load(std::memory_order_acquire)) return;
                    threadIdx = {{unsigned(t), 0u, 0u}};
                    blockIdx = cur_bid;
                    gridDim = cur_gdim;
                    blockDim = {{unsigned(kThreads), 1u, 1u}};
                    cur_fn();
                    job_done.fetch_add(1u, std::memory_order_release);
                }}
            }});
        }}
    }}

    ~CtaPool() {{
        stop.store(true, std::memory_order_release);
        job_seq.fetch_add(1u, std::memory_order_release);
        for (auto& th : workers) th.join();
    }}

    uint64_t run_cta(dim3 bid, dim3 gdim, const std::function<void()>& fn) {{
        total_barriers.store(0, std::memory_order_relaxed);
        sx_ready.store(false, std::memory_order_relaxed);
        cur_bid = bid;
        cur_gdim = gdim;
        cur_fn = fn;
        job_done.store(0u, std::memory_order_release);
        job_seq.fetch_add(1u, std::memory_order_release);
        while (job_done.load(std::memory_order_acquire) < unsigned(kThreads)) {{
            std::this_thread::yield();
        }}
        return total_barriers.load(std::memory_order_relaxed);
    }}

    uint32_t* acquire_sx(size_t n_u32) {{
        // Single-threaded exact-size fresh heap allocation + 0xA5 dirty poison before any CTA thread touches sx.
        if (threadIdx.x == 0u) {{
            sx_buf = std::make_unique<uint32_t[]>(n_u32);
            std::fill_n(sx_buf.get(), n_u32, 0xA5A5A5A5u);
            sx_ready.store(true, std::memory_order_release);
        }} else {{
            while (!sx_ready.load(std::memory_order_acquire)) {{
                std::this_thread::yield();
            }}
        }}
        // Internal sync (NOT counted as kernel __syncthreads())
        uint32_t g = bar_gen.load(std::memory_order_acquire);
        if (bar_arrived.fetch_add(1u, std::memory_order_acq_rel) + 1u == unsigned(kThreads)) {{
            bar_arrived.store(0u, std::memory_order_relaxed);
            bar_gen.store(g + 1u, std::memory_order_release);
        }} else {{
            while (bar_gen.load(std::memory_order_acquire) == g) {{
                std::this_thread::yield();
            }}
        }}
        return sx_buf.get();
    }}

    void barrier() {{
        uint32_t g = bar_gen.load(std::memory_order_acquire);
        if (bar_arrived.fetch_add(1u, std::memory_order_acq_rel) + 1u == unsigned(kThreads)) {{
            bar_arrived.store(0u, std::memory_order_relaxed);
            total_barriers.fetch_add(1u, std::memory_order_relaxed);
            bar_gen.store(g + 1u, std::memory_order_release);
        }} else {{
            while (bar_gen.load(std::memory_order_acquire) == g) {{
                std::this_thread::yield();
            }}
        }}
    }}

    void warp_barrier(int w) {{
        uint32_t g = w_gen[w].load(std::memory_order_acquire);
        if (w_arr[w].fetch_add(1u, std::memory_order_acq_rel) + 1u == 32u) {{
            w_arr[w].store(0u, std::memory_order_relaxed);
            w_gen[w].store(g + 1u, std::memory_order_release);
        }} else {{
            while (w_gen[w].load(std::memory_order_acquire) == g) {{
                std::this_thread::yield();
            }}
        }}
    }}

    uint32_t shfl_xor_u32(uint32_t val, int mask) {{
        const int tid = int(threadIdx.x);
        const int w = tid >> 5;
        const int lane = tid & 31;
        shfl_buf[w][lane] = val;
        warp_barrier(w);
        const uint32_t res = shfl_buf[w][lane ^ mask];
        warp_barrier(w);
        return res;
    }}
}};

static CtaPool* g_pool = nullptr;
static inline void __syncthreads() {{ g_pool->barrier(); }}
template <typename T>
static inline T __shfl_xor_sync(unsigned, T val, int mask, int = 32) {{
    uint32_t u = 0u;
    std::memcpy(&u, &val, 4);
    uint32_t r = g_pool->shfl_xor_u32(u, mask);
    T out;
    std::memcpy(&out, &r, 4);
    return out;
}}
template <typename T>
static inline T __shfl_xor(T val, int mask, int width = 32) {{
    return __shfl_xor_sync(0xffffffffu, val, mask, width);
}}

// ---- Extracted REAL HIP_DEVICE kernels ----
{extracted_code}
// ---- End extracted kernels ----

static uint32_t splitmix32(uint32_t& st) {{
    uint32_t z = (st += 0x9E3779B9u);
    z = (z ^ (z >> 16)) * 0x85EBCA6Bu;
    z = (z ^ (z >> 13)) * 0xC2B2AE35u;
    return z ^ (z >> 16);
}}
static float rand_sym(uint32_t& st, float amp) {{
    return (float(splitmix32(st) & 0xFFFFFFu) / float(0x800000u) - 1.0f) * amp;
}}
static bool bits_eq_f(float a, float b) {{
    uint32_t ua, ub;
    std::memcpy(&ua, &a, 4);
    std::memcpy(&ub, &b, 4);
    return ua == ub;
}}
static float u32_as_f32(uint32_t u) {{
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}}

struct PackedMat {{
    std::vector<uint8_t> buf;
    size_t scales_off = 0;
    size_t wsums_off = 0;
    int n_out = 0;
    int n_pad = 0;
    bool is_u4 = false;
    std::vector<uint8_t> ref_codes;
    std::vector<float> ref_scales;
    std::vector<uint32_t> ref_wsums;
}};

static PackedMat make_packed_u4(int n_out, uint32_t& rng) {{
    PackedMat m;
    m.n_out = n_out;
    m.n_pad = ((n_out + 63) / 64) * 64;
    m.is_u4 = true;
    const int nb = m.n_pad / 64;
    const size_t codes_b = size_t(nb) * 16u * 256u * 16u;
    m.scales_off = (codes_b + 15u) & ~size_t(15u);
    m.wsums_off = (m.scales_off + size_t(m.n_pad) * 4u + 15u) & ~size_t(15u);
    m.buf.assign(m.wsums_off + size_t(m.n_pad) * 4u, 0u);
    m.ref_codes.assign(size_t(m.n_pad) * 2048u, 8u);
    m.ref_scales.assign(size_t(m.n_pad), 0.0f);
    m.ref_wsums.assign(size_t(m.n_pad), 0u);

    auto* u4 = reinterpret_cast<uint4*>(m.buf.data());
    auto* sc = reinterpret_cast<float*>(m.buf.data() + m.scales_off);
    auto* ws = reinterpret_cast<uint32_t*>(m.buf.data() + m.wsums_off);
    for (int r = 0; r < m.n_pad; ++r) {{
        sc[r] = (r < n_out) ? (0.01f + 0.03f * std::fabs(rand_sym(rng, 1.0f))) : 99.0f;
        m.ref_scales[r] = sc[r];
        uint32_t wsu = 0u;
        for (int c = 0; c < 2048; ++c) {{
            uint8_t q = uint8_t(splitmix32(rng) & 15u);
            m.ref_codes[size_t(r) * 2048u + size_t(c)] = q;
            wsu += q;
        }}
        ws[r] = wsu;
        m.ref_wsums[r] = wsu;
    }}
    for (int blk = 0; blk < nb; ++blk) {{
        for (int kt = 0; kt < 16; ++kt) {{
            for (int r64 = 0; r64 < 64; ++r64) {{
                const int r = blk * 64 + r64;
                for (int k4 = 0; k4 < 4; ++k4) {{
                    const int tid = r64 * 4 + k4;
                    uint32_t words[4] = {{}};
                    for (int j = 0; j < 4; ++j) {{
                        const int wlo = kt * 32 + j * 8 + k4;
                        const int whi = wlo + 4;
                        uint32_t ww = 0u;
                        for (int b = 0; b < 4; ++b) {{
                            uint32_t qlo = m.ref_codes[size_t(r) * 2048u + size_t(wlo * 4 + b)];
                            uint32_t qhi = m.ref_codes[size_t(r) * 2048u + size_t(whi * 4 + b)];
                            ww |= ((qlo & 15u) | ((qhi & 15u) << 4)) << (b * 8);
                        }}
                        words[j] = ww;
                    }}
                    u4[(size_t(blk) * 16u + size_t(kt)) * 256u + size_t(tid)] =
                        make_uint4(words[0], words[1], words[2], words[3]);
                }}
            }}
        }}
    }}
    return m;
}}

static PackedMat make_packed_u8(int n_out, uint32_t& rng) {{
    PackedMat m;
    m.n_out = n_out;
    m.n_pad = ((n_out + 63) / 64) * 64;
    m.is_u4 = false;
    const int nb = m.n_pad / 64;
    const size_t codes_b = size_t(nb) * 32u * 256u * 16u;
    m.scales_off = (codes_b + 15u) & ~size_t(15u);
    m.wsums_off = (m.scales_off + size_t(m.n_pad) * 4u + 15u) & ~size_t(15u);
    m.buf.assign(m.wsums_off + size_t(m.n_pad) * 4u, 0u);
    m.ref_codes.assign(size_t(m.n_pad) * 2048u, 128u);
    m.ref_scales.assign(size_t(m.n_pad), 0.0f);
    m.ref_wsums.assign(size_t(m.n_pad), 0u);

    auto* u4 = reinterpret_cast<uint4*>(m.buf.data());
    auto* sc = reinterpret_cast<float*>(m.buf.data() + m.scales_off);
    auto* ws = reinterpret_cast<uint32_t*>(m.buf.data() + m.wsums_off);
    for (int r = 0; r < m.n_pad; ++r) {{
        sc[r] = (r < n_out) ? (0.005f + 0.02f * std::fabs(rand_sym(rng, 1.0f))) : 99.0f;
        m.ref_scales[r] = sc[r];
        uint32_t wsu = 0u;
        for (int c = 0; c < 2048; ++c) {{
            uint8_t q = uint8_t(1u + (splitmix32(rng) % 255u));
            m.ref_codes[size_t(r) * 2048u + size_t(c)] = q;
            wsu += q;
        }}
        ws[r] = wsu;
        m.ref_wsums[r] = wsu;
    }}
    for (int blk = 0; blk < nb; ++blk) {{
        for (int kt = 0; kt < 32; ++kt) {{
            for (int r64 = 0; r64 < 64; ++r64) {{
                const int r = blk * 64 + r64;
                for (int k4 = 0; k4 < 4; ++k4) {{
                    const int tid = r64 * 4 + k4;
                    uint32_t words[4] = {{}};
                    for (int j = 0; j < 4; ++j) {{
                        const int w_idx = kt * 16 + j * 4 + k4;
                        uint32_t ww = 0u;
                        for (int b = 0; b < 4; ++b) {{
                            uint32_t q = m.ref_codes[size_t(r) * 2048u + size_t(w_idx * 4 + b)];
                            ww |= q << (b * 8);
                        }}
                        words[j] = ww;
                    }}
                    u4[(size_t(blk) * 32u + size_t(kt)) * 256u + size_t(tid)] =
                        make_uint4(words[0], words[1], words[2], words[3]);
                }}
            }}
        }}
    }}
    return m;
}}

static void make_adversarial_prequant_x(int rows, uint32_t& rng,
                                        std::vector<uint32_t>& x_u32,
                                        std::vector<float>& x_sc,
                                        std::vector<uint32_t>& x_su) {{
    // Exact allocation length == rows (no slack!), so any OOB read at row >= rows crashes ASan!
    x_u32.resize(size_t(rows) * 512u);
    x_sc.resize(size_t(rows));
    x_su.resize(size_t(rows));
    for (int r = 0; r < rows; ++r) {{
        if (r == 2 && rows > 2) {{
            // All-zero quantized row (center 128, scale 0)
            x_sc[r] = 0.0f;
            x_su[r] = 2048u * 128u;
            for (int w = 0; w < 512; ++w) x_u32[size_t(r) * 512u + size_t(w)] = 0x80808080u;
        }} else if (r == 8 && rows > 8) {{
            // Max-saturation row (255 everywhere) right on high-half boundary (row 8!)
            x_sc[r] = 0.0375f;
            x_su[r] = 2048u * 255u;
            for (int w = 0; w < 512; ++w) x_u32[size_t(r) * 512u + size_t(w)] = 0xFFFFFFFFu;
        }} else if (r == 14 && rows > 14) {{
            // Min-saturation row (1 everywhere) near tail row 14
            x_sc[r] = 0.02125f;
            x_su[r] = 2048u * 1u;
            for (int w = 0; w < 512; ++w) x_u32[size_t(r) * 512u + size_t(w)] = 0x01010101u;
        }} else {{
            x_sc[r] = 0.008f + 0.05f * std::fabs(rand_sym(rng, 1.0f));
            uint32_t su = 0u;
            for (int w = 0; w < 512; ++w) {{
                uint32_t ww = 0u;
                for (int b = 0; b < 4; ++b) {{
                    uint32_t q = 1u + (splitmix32(rng) % 255u);
                    su += q;
                    ww |= q << (b * 8);
                }}
                x_u32[size_t(r) * 512u + size_t(w)] = ww;
            }}
            x_su[r] = su;
        }}
    }}
}}

static float ref_dot(const PackedMat& m, int mr, const uint32_t* x_u32_row, float x_sc, uint32_t x_su, float out_scale) {{
    uint32_t dot_u = 0u;
    const uint8_t* w_row = &m.ref_codes[size_t(mr) * 2048u];
    for (int w = 0; w < 512; ++w) {{
        const uint32_t xw = x_u32_row[w];
        for (int b = 0; b < 4; ++b) {{
            dot_u += uint32_t(w_row[w * 4 + b]) * ((xw >> (b * 8)) & 0xFFu);
        }}
    }}
    const uint32_t wsu = m.ref_wsums[mr];
    const int32_t sd = m.is_u4
        ? int32_t(dot_u - (wsu << 7) - (x_su << 3) + (2048u << 10))
        : int32_t(dot_u - ((wsu + x_su) << 7) + 2048u * 16384u);
    return float(sd) * ((m.ref_scales[mr] * out_scale) * x_sc);
}}

template <int R>
static int run_mixed_case(int count, int rows, const PackedMat* const mats[5],
                          const float oscales[5], const int nbs[5], uint32_t& rng) {{
    int total_nb = 0;
    for (int i = 0; i < count; ++i) total_nb += nbs[i];

    std::vector<uint32_t> x_u32, x_su;
    std::vector<float> x_sc;
    make_adversarial_prequant_x(rows, rng, x_u32, x_sc, x_su);

    constexpr size_t kCanary = 64u;
    const float kSent = u32_as_f32(0x5A5A5A5Au);
    std::vector<std::vector<float>> ys(static_cast<size_t>(count));
    for (int i = 0; i < count; ++i) {{
        ys[i].assign(size_t(rows) * size_t(mats[i]->n_out) + 2u * kCanary, kSent);
    }}

    const int grid_y = (rows + R - 1) / R;
    uint64_t max_bar = 0;
    // Also launch 1 extra out-of-range blk == total_nb CTA to verify safe early return!
    for (int gy = 0; gy < grid_y; ++gy) {{
        for (int blk = 0; blk <= total_nb; ++blk) {{
            uint64_t nb = g_pool->run_cta(
                {{unsigned(blk), unsigned(gy), 0u}},
                {{unsigned(total_nb), unsigned(grid_y), 1u}},
                [&]() {{
                    if (count == 2) {{
                        imma_mixed2_u4u8_prequant_rN_kernel<R>(
                            x_u32.data(), x_sc.data(), x_su.data(), rows,
                            mats[0]->buf.data(), mats[0]->scales_off, mats[0]->wsums_off, ys[0].data() + kCanary, mats[0]->n_out, nbs[0], oscales[0], mats[0]->is_u4,
                            mats[1]->buf.data(), mats[1]->scales_off, mats[1]->wsums_off, ys[1].data() + kCanary, mats[1]->n_out, nbs[1], oscales[1], mats[1]->is_u4);
                    }} else if (count == 3) {{
                        imma_mixed3_u4u8_prequant_rN_kernel<R>(
                            x_u32.data(), x_sc.data(), x_su.data(), rows,
                            mats[0]->buf.data(), mats[0]->scales_off, mats[0]->wsums_off, ys[0].data() + kCanary, mats[0]->n_out, nbs[0], oscales[0], mats[0]->is_u4,
                            mats[1]->buf.data(), mats[1]->scales_off, mats[1]->wsums_off, ys[1].data() + kCanary, mats[1]->n_out, nbs[1], oscales[1], mats[1]->is_u4,
                            mats[2]->buf.data(), mats[2]->scales_off, mats[2]->wsums_off, ys[2].data() + kCanary, mats[2]->n_out, nbs[2], oscales[2], mats[2]->is_u4);
                    }} else if (count == 4) {{
                        imma_mixed4_u4u8_prequant_rN_kernel<R>(
                            x_u32.data(), x_sc.data(), x_su.data(), rows,
                            mats[0]->buf.data(), mats[0]->scales_off, mats[0]->wsums_off, ys[0].data() + kCanary, mats[0]->n_out, nbs[0], oscales[0], mats[0]->is_u4,
                            mats[1]->buf.data(), mats[1]->scales_off, mats[1]->wsums_off, ys[1].data() + kCanary, mats[1]->n_out, nbs[1], oscales[1], mats[1]->is_u4,
                            mats[2]->buf.data(), mats[2]->scales_off, mats[2]->wsums_off, ys[2].data() + kCanary, mats[2]->n_out, nbs[2], oscales[2], mats[2]->is_u4,
                            mats[3]->buf.data(), mats[3]->scales_off, mats[3]->wsums_off, ys[3].data() + kCanary, mats[3]->n_out, nbs[3], oscales[3], mats[3]->is_u4);
                    }} else {{
                        imma_mixed5_u4u8_prequant_rN_kernel<R>(
                            x_u32.data(), x_sc.data(), x_su.data(), rows,
                            mats[0]->buf.data(), mats[0]->scales_off, mats[0]->wsums_off, ys[0].data() + kCanary, mats[0]->n_out, nbs[0], oscales[0], mats[0]->is_u4,
                            mats[1]->buf.data(), mats[1]->scales_off, mats[1]->wsums_off, ys[1].data() + kCanary, mats[1]->n_out, nbs[1], oscales[1], mats[1]->is_u4,
                            mats[2]->buf.data(), mats[2]->scales_off, mats[2]->wsums_off, ys[2].data() + kCanary, mats[2]->n_out, nbs[2], oscales[2], mats[2]->is_u4,
                            mats[3]->buf.data(), mats[3]->scales_off, mats[3]->wsums_off, ys[3].data() + kCanary, mats[3]->n_out, nbs[3], oscales[3], mats[3]->is_u4,
                            mats[4]->buf.data(), mats[4]->scales_off, mats[4]->wsums_off, ys[4].data() + kCanary, mats[4]->n_out, nbs[4], oscales[4], mats[4]->is_u4);
                    }}
                }});
            if (blk < total_nb) max_bar = std::max(max_bar, nb);
        }}
    }}

    if (max_bar > 2u) {{
        std::fprintf(stderr, "R4_DYN_BAR_EXCESS[mixed%d<R=%d>,rows=%d]: bar=%llu (must be <=2 for 1-pass)\\n",
                     count, R, rows, static_cast<unsigned long long>(max_bar));
        return 1;
    }}

    for (int i = 0; i < count; ++i) {{
        for (size_t c = 0; c < kCanary; ++c) {{
            if (!bits_eq_f(ys[i][c], kSent) || !bits_eq_f(ys[i][ys[i].size() - 1u - c], kSent)) {{
                std::fprintf(stderr, "R4_CANARY_STOMP[mixed%d<R=%d>,rows=%d,m=%d,c=%zu]\\n", count, R, rows, i, c);
                return 2;
            }}
        }}
        for (int r = 0; r < rows; ++r) {{
            for (int mr = 0; mr < mats[i]->n_out; ++mr) {{
                const float exp_v = ref_dot(*mats[i], mr, &x_u32[size_t(r) * 512u], x_sc[r], x_su[r], oscales[i]);
                const float got_v = ys[i][kCanary + size_t(r) * size_t(mats[i]->n_out) + size_t(mr)];
                if (!bits_eq_f(got_v, exp_v)) {{
                    std::fprintf(stderr, "R4_0ULP_MISMATCH[mixed%d<R=%d>,rows=%d,m=%d,is_u4=%d,r=%d,mr=%d]: got=%.9g exp=%.9g\\n",
                                 count, R, rows, i, int(mats[i]->is_u4), r, mr, got_v, exp_v);
                    return 3;
                }}
            }}
        }}
    }}
    return 0;
}}

int main() {{
    CtaPool pool;
    g_pool = &pool;
    constexpr bool kFast = {fast_flag};
    uint32_t rng = 0x202B1601u;

    // Adversarial heterogeneous matrix bank: interleaved U4 & U8, non-64-multiple n_out + minimal n_out=1
    PackedMat m0 = make_packed_u4(67, rng);   // non-64-multiple U4 (nb=2)
    PackedMat m1 = make_packed_u8(64, rng);   // exact-64 U8 (nb=1)
    PackedMat m2 = make_packed_u4(131, rng);  // non-64-multiple U4 (nb=3)
    PackedMat m3 = make_packed_u8(61, rng);   // non-64-multiple U8 (nb=1)
    PackedMat m4 = make_packed_u4(1, rng);    // minimal n_out=1 U4 (nb=1, extreme tail truncation!)
    const PackedMat* mats[5] = {{&m0, &m1, &m2, &m3, &m4}};
    const float oscales[5] = {{1.0f, -0.5f, 0.25f, -1.25f, 0.0f}};
    const int nbs[5] = {{m0.n_pad / 64, m1.n_pad / 64, m2.n_pad / 64, m3.n_pad / 64, m4.n_pad / 64}};

    if (kFast) {{
        // Compact mutant-kill witness table exercising all 4 kernels, U4+U8, non-64 n_out, rows=11 & 16
        if (run_mixed_case<16>(5, 11, mats, oscales, nbs, rng) != 0) return 1;
        if (run_mixed_case<16>(5, 16, mats, oscales, nbs, rng) != 0) return 1;
        if (run_mixed_case<16>(3, 9, mats, oscales, nbs, rng) != 0) return 1;
        std::printf("R4_256T_PARITY_OK\\n");
        return 0;
    }}

    // Full CCT witness matrix:
    //   mixed5<16>: rows in {{9, 11, 15, 16}} (non-divisible tails + full 16)
    //   mixed2<16>, mixed3<16>, mixed4<16>: rows in {{9, 15, 16}}
    //   regression: mixed5<8> rows={{5, 8}} & mixed2<4> rows=3
    const int r16_full[] = {{9, 11, 15, 16}};
    for (int rows : r16_full) {{
        if (run_mixed_case<16>(5, rows, mats, oscales, nbs, rng) != 0) return 1;
    }}
    const int r16_sub[] = {{9, 15, 16}};
    for (int count = 2; count <= 4; ++count) {{
        for (int rows : r16_sub) {{
            if (run_mixed_case<16>(count, rows, mats, oscales, nbs, rng) != 0) return 1;
        }}
    }}
    // Also verify U8-only pair (m1, m3) with positive scale on mixed2<16> rows=16
    const PackedMat* u8_pair[5] = {{&m1, &m3, &m1, &m3, &m1}};
    const float u8_sc[5] = {{0.75f, 1.5f, 1.0f, 1.0f, 1.0f}};
    const int u8_nb[5] = {{nbs[1], nbs[3], nbs[1], nbs[3], nbs[1]}};
    if (run_mixed_case<16>(2, 16, u8_pair, u8_sc, u8_nb, rng) != 0) return 1;

    // Regression checks on R=8 and R=4
    if (run_mixed_case<8>(5, 8, mats, oscales, nbs, rng) != 0) return 1;
    if (run_mixed_case<4>(2, 3, mats, oscales, nbs, rng) != 0) return 1;

    std::printf("R4_256T_PARITY_OK\\n");
    return 0;
}}
"""
    tmpdir.mkdir(parents=True, exist_ok=True)
    cpp_p = tmpdir / "r4_256t_parity.cpp"
    bin_p = tmpdir / "r4_256t_parity"
    cpp_p.write_text(harness_cpp, encoding="utf-8")
    flags = ["g++", "-std=c++20", "-O2", "-ffp-contract=off", "-pthread"]
    if sanitize:
        flags += ["-fsanitize=address,undefined", "-fno-omit-frame-pointer"]
    cproc = subprocess.run(flags + [str(cpp_p), "-o", str(bin_p)], capture_output=True, text=True, timeout=60)
    if cproc.returncode != 0:
        err_msg = cproc.stderr[:1200] + ("\n...\n" + cproc.stderr[-800:] if len(cproc.stderr) > 2000 else "")
        findings.append(Finding("R4_SIM_COMPILE_FAIL", "r4_256t_parity.cpp", err_msg))
        return findings
    rproc = subprocess.run([str(bin_p)], capture_output=True, text=True, timeout=120)
    if rproc.returncode != 0 or "R4_256T_PARITY_OK" not in rproc.stdout:
        findings.append(
            Finding(
                "R4_SIM_EXEC_FAIL",
                "r4_256t_parity",
                f"rc={rproc.returncode} err={(rproc.stderr or rproc.stdout)[-1500:]}",
            )
        )
    return findings


# ============================================================================
# R5 Canonical Clean Golden Reference Fixture + 12-Mutant Adversarial Matrix
# ============================================================================

CLEAN_GOLDEN_FIXTURE = r"""
template <int R>
__device__ __forceinline__ void
exec_c64_fw256_tile_2048_prequant_rN(bool is_u4, const void* base, size_t scales_off, size_t wsums_off,
                                     float* y, int logical_n_out, float out_scale, int b64, int rows,
                                     uint32_t* sx,
                                     const uint32_t* x_u32, const float* x_scales, const uint32_t* x_sums) {
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
    static_assert(R == 2 || R == 4 || R == 8 || R == 16);
#else
    static_assert(R == 2 || R == 4 || R == 8);
#endif
    const int row_base = int(blockIdx.y) * R;
    if (row_base >= rows) return;
    const int rem = min(R, rows - row_base);
    x_u32    += size_t(row_base) * 512u;
    x_scales += row_base;
    x_sums   += row_base;
    y        += size_t(row_base) * size_t(logical_n_out);

    const int tid = int(threadIdx.x);
    const int k4 = tid & 3;
    const auto* wb = static_cast<const uint8_t*>(base);
    const auto* w_u4 = reinterpret_cast<const uint4*>(wb);

#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
    constexpr int kStride = 512;
    constexpr int kPasses = 1;
#else
    constexpr int kStride = (R == 2) ? 256 : ((R == 4) ? 128 : 64);
    constexpr int kPasses = (R == 2) ? 2 : ((R == 4) ? 4 : 8);
#endif

    auto load_chunk = [&](int p) {
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
        (void)p;
#pragma unroll 1
        for (int ri = 0; ri < R; ++ri) {
            const bool inb = (ri < rem);
            const uint32_t* src = inb ? (x_u32 + size_t(ri) * 512u) : nullptr;
            sx[ri * 512 + tid]       = inb ? src[tid]       : 0x80808080u;
            sx[ri * 512 + 256 + tid] = inb ? src[256 + tid] : 0x80808080u;
        }
#else
        if constexpr (R == 2) {
            const int off = p * 256 + tid;
            sx[tid]       = (0 < rem) ? x_u32[size_t(off)]        : 0x80808080u;
            sx[256 + tid] = (1 < rem) ? x_u32[512u + size_t(off)] : 0x80808080u;
        } else if constexpr (R == 4) {
            const int ri = tid >> 7;
            const int wi = tid & 127;
            const int off = p * 128 + wi;
            sx[ri * 128 + wi]       = (ri < rem)     ? x_u32[size_t(ri) * 512u + size_t(off)]     : 0x80808080u;
            sx[(ri + 2) * 128 + wi] = (ri + 2 < rem) ? x_u32[size_t(ri + 2) * 512u + size_t(off)] : 0x80808080u;
        } else {
            const int ri = tid >> 6;
            const int wi = tid & 63;
            const int off = p * 64 + wi;
            sx[ri * 64 + wi]       = (ri < rem)     ? x_u32[size_t(ri) * 512u + size_t(off)]     : 0x80808080u;
            sx[(ri + 4) * 64 + wi] = (ri + 4 < rem) ? x_u32[size_t(ri + 4) * 512u + size_t(off)] : 0x80808080u;
        }
#endif
    };

    load_chunk(0);
    __syncthreads();

    unsigned int acc[R];
#pragma unroll
    for (int r = 0; r < R; ++r) acc[r] = 0u;

    if (is_u4) {
        constexpr int k128 = 16;
        constexpr int k_p = k128 / kPasses;
        const uint4* wp = w_u4 + size_t(b64) * size_t(k128) * 256u + size_t(tid);
        uint4 w_cur = wp[0];
        auto dp_word4 = [&](uint32_t lo, uint32_t hi, int ko_off, int r0) {
            acc[r0 + 0] = __dp4a(lo, sx[(r0 + 0) * kStride + ko_off], acc[r0 + 0]);
            acc[r0 + 0] = __dp4a(hi, sx[(r0 + 0) * kStride + ko_off + 4], acc[r0 + 0]);
            acc[r0 + 1] = __dp4a(lo, sx[(r0 + 1) * kStride + ko_off], acc[r0 + 1]);
            acc[r0 + 1] = __dp4a(hi, sx[(r0 + 1) * kStride + ko_off + 4], acc[r0 + 1]);
            if constexpr (R >= 4) {
                acc[r0 + 2] = __dp4a(lo, sx[(r0 + 2) * kStride + ko_off], acc[r0 + 2]);
                acc[r0 + 2] = __dp4a(hi, sx[(r0 + 2) * kStride + ko_off + 4], acc[r0 + 2]);
                acc[r0 + 3] = __dp4a(lo, sx[(r0 + 3) * kStride + ko_off], acc[r0 + 3]);
                acc[r0 + 3] = __dp4a(hi, sx[(r0 + 3) * kStride + ko_off + 4], acc[r0 + 3]);
            }
        };
        auto dp_word = [&](uint32_t ww, int ko_off) {
            const uint32_t lo = ww & 0x0F0F0F0Fu;
            const uint32_t hi = (ww >> 4) & 0x0F0F0F0Fu;
            dp_word4(lo, hi, ko_off, 0);
            if constexpr (R >= 8) {
                __builtin_amdgcn_sched_barrier(0);
                dp_word4(lo, hi, ko_off, 4);
            }
            if constexpr (R == 16) {
                __builtin_amdgcn_sched_barrier(0);
                dp_word4(lo, hi, ko_off, 8);
                __builtin_amdgcn_sched_barrier(0);
                dp_word4(lo, hi, ko_off, 12);
            }
        };
#pragma unroll 1
        for (int p = 0; p < kPasses; ++p) {
#pragma unroll 1
            for (int kt = 0; kt < k_p; ++kt) {
                const int kt_nxt = p * k_p + kt + 1;
                const uint4 w_nxt = (kt_nxt < k128) ? wp[size_t(kt_nxt) * 256u] : make_uint4(0u, 0u, 0u, 0u);
                const int ko = kt * 32 + k4;
                dp_word(w_cur.x, ko + 0);
                dp_word(w_cur.y, ko + 8);
                dp_word(w_cur.z, ko + 16);
                dp_word(w_cur.w, ko + 24);
                w_cur = w_nxt;
            }
            if (p + 1 < kPasses) {
                __syncthreads();
                load_chunk(p + 1);
                __syncthreads();
            }
        }
    } else {
        constexpr int k64 = 32;
        constexpr int k_p = k64 / kPasses;
        const uint4* wp = w_u4 + size_t(b64) * size_t(k64) * 256u + size_t(tid);
        uint4 w_cur = wp[0];
        auto dp_u8_word4 = [&](uint32_t ww, int ko_off, int r0) {
            acc[r0 + 0] = __dp4a(ww, sx[(r0 + 0) * kStride + ko_off], acc[r0 + 0]);
            acc[r0 + 1] = __dp4a(ww, sx[(r0 + 1) * kStride + ko_off], acc[r0 + 1]);
            if constexpr (R >= 4) {
                acc[r0 + 2] = __dp4a(ww, sx[(r0 + 2) * kStride + ko_off], acc[r0 + 2]);
                acc[r0 + 3] = __dp4a(ww, sx[(r0 + 3) * kStride + ko_off], acc[r0 + 3]);
            }
        };
        auto dp_u8_word = [&](uint32_t ww, int ko_off) {
            dp_u8_word4(ww, ko_off, 0);
            if constexpr (R >= 8) {
                __builtin_amdgcn_sched_barrier(0);
                dp_u8_word4(ww, ko_off, 4);
            }
            if constexpr (R == 16) {
                __builtin_amdgcn_sched_barrier(0);
                dp_u8_word4(ww, ko_off, 8);
                __builtin_amdgcn_sched_barrier(0);
                dp_u8_word4(ww, ko_off, 12);
            }
        };
#pragma unroll 1
        for (int p = 0; p < kPasses; ++p) {
#pragma unroll 1
            for (int kt = 0; kt < k_p; ++kt) {
                const int kt_nxt = p * k_p + kt + 1;
                const uint4 w_nxt = (kt_nxt < k64) ? wp[size_t(kt_nxt) * 256u] : make_uint4(0u, 0u, 0u, 0u);
                const int ko = kt * 16 + k4;
                dp_u8_word(w_cur.x, ko + 0);
                dp_u8_word(w_cur.y, ko + 4);
                dp_u8_word(w_cur.z, ko + 8);
                dp_u8_word(w_cur.w, ko + 12);
                w_cur = w_nxt;
            }
            if (p + 1 < kPasses) {
                __syncthreads();
                load_chunk(p + 1);
                __syncthreads();
            }
        }
    }

#if !defined(__HIP_DEVICE_COMPILE__)
    __syncthreads();
#endif
    imma_reduce4_u32_pair_smem(acc[0], acc[1], sx);
    if constexpr (R >= 4) { imma_reduce4_u32_pair_smem(acc[2], acc[3], sx); }
    if constexpr (R >= 8) {
        imma_reduce4_u32_pair_smem(acc[4], acc[5], sx);
        imma_reduce4_u32_pair_smem(acc[6], acc[7], sx);
    }
    if constexpr (R == 16) {
        imma_reduce4_u32_pair_smem(acc[8], acc[9], sx);
        imma_reduce4_u32_pair_smem(acc[10], acc[11], sx);
        imma_reduce4_u32_pair_smem(acc[12], acc[13], sx);
        imma_reduce4_u32_pair_smem(acc[14], acc[15], sx);
    }

    if (k4 == 0) {
        const int mr = b64 * 64 + (tid >> 2);
        if (mr < logical_n_out) {
            const auto* w_sc = reinterpret_cast<const float*>(wb + scales_off);
            const auto* w_su = reinterpret_cast<const uint32_t*>(wb + wsums_off);
            const float ws = w_sc[mr] * out_scale;
            const uint32_t wsu = w_su[mr];
            const size_t ldo = size_t(logical_n_out);
            auto emit = [&](uint32_t dot_u, int r) {
                if (r < rem) {
                    const uint32_t xsu = x_sums[r];
                    const int32_t sd = is_u4
                        ? int32_t(dot_u - (wsu << 7) - (xsu << 3) + (2048u << 10))
                        : int32_t(dot_u - ((wsu + xsu) << 7) + 2048u * 16384u);
                    y[size_t(r) * ldo + size_t(mr)] = float(sd) * (ws * x_scales[r]);
                }
            };
#pragma unroll
            for (int r = 0; r < R; ++r) {
                emit(acc[r], r);
            }
        }
    }
}

template <int R>
__global__ void __launch_bounds__(256, (R == 16) ? 2 : 4)
imma_mixed2_u4u8_prequant_rN_kernel(const uint32_t* __restrict__ x_u32,
                                    const float* __restrict__ x_scales,
                                    const uint32_t* __restrict__ x_sums, int rows,
                                    const void* b0, size_t sc0, size_t ws0, float* y0, int no0, int nb0, float os0, bool u4_0,
                                    const void* b1, size_t sc1, size_t ws1, float* y1, int no1, int nb1, float os1, bool u4_1) {
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
    __shared__ uint32_t sx[R * 512];
#else
    __shared__ uint32_t sx[512];
#endif
    int blk = int(blockIdx.x);
    const void* bm = nullptr; size_t scm = 0u, wsm = 0u; float* ym = nullptr; int nom = 0; float osm = 0.0f; bool u4m = false;
    if (blk < nb0) {
        bm = b0; scm = sc0; wsm = ws0; ym = y0; nom = no0; osm = os0; u4m = u4_0;
    } else if ((blk -= nb0) < nb1) {
        bm = b1; scm = sc1; wsm = ws1; ym = y1; nom = no1; osm = os1; u4m = u4_1;
    } else {
        return;
    }
    exec_c64_fw256_tile_2048_prequant_rN<R>(u4m, bm, scm, wsm, ym, nom, osm, blk, rows, sx, x_u32, x_scales, x_sums);
}

template <int R>
__global__ void __launch_bounds__(256, (R == 16) ? 2 : 4)
imma_mixed3_u4u8_prequant_rN_kernel(const uint32_t* __restrict__ x_u32,
                                    const float* __restrict__ x_scales,
                                    const uint32_t* __restrict__ x_sums, int rows,
                                    const void* b0, size_t sc0, size_t ws0, float* y0, int no0, int nb0, float os0, bool u4_0,
                                    const void* b1, size_t sc1, size_t ws1, float* y1, int no1, int nb1, float os1, bool u4_1,
                                    const void* b2, size_t sc2, size_t ws2, float* y2, int no2, int nb2, float os2, bool u4_2) {
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
    __shared__ uint32_t sx[R * 512];
#else
    __shared__ uint32_t sx[512];
#endif
    int blk = int(blockIdx.x);
    const void* bm = nullptr; size_t scm = 0u, wsm = 0u; float* ym = nullptr; int nom = 0; float osm = 0.0f; bool u4m = false;
    if (blk < nb0) {
        bm = b0; scm = sc0; wsm = ws0; ym = y0; nom = no0; osm = os0; u4m = u4_0;
    } else if ((blk -= nb0) < nb1) {
        bm = b1; scm = sc1; wsm = ws1; ym = y1; nom = no1; osm = os1; u4m = u4_1;
    } else if ((blk -= nb1) < nb2) {
        bm = b2; scm = sc2; wsm = ws2; ym = y2; nom = no2; osm = os2; u4m = u4_2;
    } else {
        return;
    }
    exec_c64_fw256_tile_2048_prequant_rN<R>(u4m, bm, scm, wsm, ym, nom, osm, blk, rows, sx, x_u32, x_scales, x_sums);
}

template <int R>
__global__ void __launch_bounds__(256, (R == 16) ? 2 : 4)
imma_mixed4_u4u8_prequant_rN_kernel(const uint32_t* __restrict__ x_u32,
                                    const float* __restrict__ x_scales,
                                    const uint32_t* __restrict__ x_sums, int rows,
                                    const void* b0, size_t sc0, size_t ws0, float* y0, int no0, int nb0, float os0, bool u4_0,
                                    const void* b1, size_t sc1, size_t ws1, float* y1, int no1, int nb1, float os1, bool u4_1,
                                    const void* b2, size_t sc2, size_t ws2, float* y2, int no2, int nb2, float os2, bool u4_2,
                                    const void* b3, size_t sc3, size_t ws3, float* y3, int no3, int nb3, float os3, bool u4_3) {
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
    __shared__ uint32_t sx[R * 512];
#else
    __shared__ uint32_t sx[512];
#endif
    int blk = int(blockIdx.x);
    const void* bm = nullptr; size_t scm = 0u, wsm = 0u; float* ym = nullptr; int nom = 0; float osm = 0.0f; bool u4m = false;
    if (blk < nb0) {
        bm = b0; scm = sc0; wsm = ws0; ym = y0; nom = no0; osm = os0; u4m = u4_0;
    } else if ((blk -= nb0) < nb1) {
        bm = b1; scm = sc1; wsm = ws1; ym = y1; nom = no1; osm = os1; u4m = u4_1;
    } else if ((blk -= nb1) < nb2) {
        bm = b2; scm = sc2; wsm = ws2; ym = y2; nom = no2; osm = os2; u4m = u4_2;
    } else if ((blk -= nb2) < nb3) {
        bm = b3; scm = sc3; wsm = ws3; ym = y3; nom = no3; osm = os3; u4m = u4_3;
    } else {
        return;
    }
    exec_c64_fw256_tile_2048_prequant_rN<R>(u4m, bm, scm, wsm, ym, nom, osm, blk, rows, sx, x_u32, x_scales, x_sums);
}

template <int R>
__global__ void __launch_bounds__(256, (R == 16) ? 2 : 4)
imma_mixed5_u4u8_prequant_rN_kernel(const uint32_t* __restrict__ x_u32,
                                    const float* __restrict__ x_scales,
                                    const uint32_t* __restrict__ x_sums, int rows,
                                    const void* b0, size_t sc0, size_t ws0, float* y0, int no0, int nb0, float os0, bool u4_0,
                                    const void* b1, size_t sc1, size_t ws1, float* y1, int no1, int nb1, float os1, bool u4_1,
                                    const void* b2, size_t sc2, size_t ws2, float* y2, int no2, int nb2, float os2, bool u4_2,
                                    const void* b3, size_t sc3, size_t ws3, float* y3, int no3, int nb3, float os3, bool u4_3,
                                    const void* b4, size_t sc4, size_t ws4, float* y4, int no4, int nb4, float os4, bool u4_4) {
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
    __shared__ uint32_t sx[R * 512];
#else
    __shared__ uint32_t sx[512];
#endif
    int blk = int(blockIdx.x);
    const void* bm = nullptr; size_t scm = 0u, wsm = 0u; float* ym = nullptr; int nom = 0; float osm = 0.0f; bool u4m = false;
    if (blk < nb0) {
        bm = b0; scm = sc0; wsm = ws0; ym = y0; nom = no0; osm = os0; u4m = u4_0;
    } else if ((blk -= nb0) < nb1) {
        bm = b1; scm = sc1; wsm = ws1; ym = y1; nom = no1; osm = os1; u4m = u4_1;
    } else if ((blk -= nb1) < nb2) {
        bm = b2; scm = sc2; wsm = ws2; ym = y2; nom = no2; osm = os2; u4m = u4_2;
    } else if ((blk -= nb2) < nb3) {
        bm = b3; scm = sc3; wsm = ws3; ym = y3; nom = no3; osm = os3; u4m = u4_3;
    } else if ((blk -= nb3) < nb4) {
        bm = b4; scm = sc4; wsm = ws4; ym = y4; nom = no4; osm = os4; u4m = u4_4;
    } else {
        return;
    }
    exec_c64_fw256_tile_2048_prequant_rN<R>(u4m, bm, scm, wsm, ym, nom, osm, blk, rows, sx, x_u32, x_scales, x_sums);
}

bool imma_mixed_u4u8_decode_prequant(const ImmaGrMatDesc* mats, float* const* ys, int count,
                                     const ImmaCompactX& cx, void* stream) {
    if (!mats || !ys || !cx.x_u32 || !cx.x_scales || !cx.x_sums || !stream) return false;
    if (cx.n_in != 2048 || cx.rows < 1 || cx.rows > 16) return false;
    if (count < 2 || count > 5) return false;
    int nb[5]{};
    int total_nb = 0;
    for (int i = 0; i < count; ++i) {
        const auto& m = mats[i];
        if (!m.base || !ys[i] || m.n_in != 2048 || m.n_out < 1 || m.is_u3) return false;
        const int np = (m.n_out_padded > 0) ? m.n_out_padded : m.n_out;
        if ((np & 63) != 0 || np < m.n_out) return false;
        nb[i] = np >> 6;
        total_nb += nb[i];
    }
    if (total_nb <= 0) return false;
    static const bool u8_first = []() noexcept -> bool {
        const char* v = std::getenv("HERD_MUSA_MIXED_U8_FIRST");
        return !v || v[0] != '0';
    }();
    ImmaGrMatDesc om[5]{};
    float* oy[5]{};
    int onb[5]{};
    if (u8_first) {
        int k = 0;
        for (int i = 0; i < count; ++i) {
            if (!mats[i].is_u4) { om[k] = mats[i]; oy[k] = ys[i]; onb[k] = nb[i]; ++k; }
        }
        for (int i = 0; i < count; ++i) {
            if (mats[i].is_u4) { om[k] = mats[i]; oy[k] = ys[i]; onb[k] = nb[i]; ++k; }
        }
    } else {
        for (int i = 0; i < count; ++i) { om[i] = mats[i]; oy[i] = ys[i]; onb[i] = nb[i]; }
    }
    auto s = static_cast<cudaStream_t>(stream);
    auto launch_preq = [&](auto r_tag) {
        constexpr int R = decltype(r_tag)::value;
        const dim3 grid(unsigned(total_nb), unsigned((cx.rows + R - 1) / R));
        if (count == 2) {
            imma_mixed2_u4u8_prequant_rN_kernel<R><<<grid, 256, 0, s>>>(
                cx.x_u32, cx.x_scales, cx.x_sums, cx.rows,
                om[0].base, om[0].scales_off, om[0].wsums_off, oy[0], om[0].n_out, onb[0], om[0].out_scale, om[0].is_u4,
                om[1].base, om[1].scales_off, om[1].wsums_off, oy[1], om[1].n_out, onb[1], om[1].out_scale, om[1].is_u4);
            return true;
        }
        if (count == 3) {
            imma_mixed3_u4u8_prequant_rN_kernel<R><<<grid, 256, 0, s>>>(
                cx.x_u32, cx.x_scales, cx.x_sums, cx.rows,
                om[0].base, om[0].scales_off, om[0].wsums_off, oy[0], om[0].n_out, onb[0], om[0].out_scale, om[0].is_u4,
                om[1].base, om[1].scales_off, om[1].wsums_off, oy[1], om[1].n_out, onb[1], om[1].out_scale, om[1].is_u4,
                om[2].base, om[2].scales_off, om[2].wsums_off, oy[2], om[2].n_out, onb[2], om[2].out_scale, om[2].is_u4);
            return true;
        }
        if (count == 4) {
            imma_mixed4_u4u8_prequant_rN_kernel<R><<<grid, 256, 0, s>>>(
                cx.x_u32, cx.x_scales, cx.x_sums, cx.rows,
                om[0].base, om[0].scales_off, om[0].wsums_off, oy[0], om[0].n_out, onb[0], om[0].out_scale, om[0].is_u4,
                om[1].base, om[1].scales_off, om[1].wsums_off, oy[1], om[1].n_out, onb[1], om[1].out_scale, om[1].is_u4,
                om[2].base, om[2].scales_off, om[2].wsums_off, oy[2], om[2].n_out, onb[2], om[2].out_scale, om[2].is_u4,
                om[3].base, om[3].scales_off, om[3].wsums_off, oy[3], om[3].n_out, onb[3], om[3].out_scale, om[3].is_u4);
            return true;
        }
        imma_mixed5_u4u8_prequant_rN_kernel<R><<<grid, 256, 0, s>>>(
            cx.x_u32, cx.x_scales, cx.x_sums, cx.rows,
            om[0].base, om[0].scales_off, om[0].wsums_off, oy[0], om[0].n_out, onb[0], om[0].out_scale, om[0].is_u4,
            om[1].base, om[1].scales_off, om[1].wsums_off, oy[1], om[1].n_out, onb[1], om[1].out_scale, om[1].is_u4,
            om[2].base, om[2].scales_off, om[2].wsums_off, oy[2], om[2].n_out, onb[2], om[2].out_scale, om[2].is_u4,
            om[3].base, om[3].scales_off, om[3].wsums_off, oy[3], om[3].n_out, onb[3], om[3].out_scale, om[3].is_u4,
            om[4].base, om[4].scales_off, om[4].wsums_off, oy[4], om[4].n_out, onb[4], om[4].out_scale, om[4].is_u4);
        return true;
    };
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
    if (cx.rows >= 9) return launch_preq(std::integral_constant<int, 16>{});
#endif
    if (cx.rows >= 5) return launch_preq(std::integral_constant<int, 8>{});
    if (cx.rows >= 3) return launch_preq(std::integral_constant<int, 4>{});
    return launch_preq(std::integral_constant<int, 2>{});
}
"""


def _sub_once(src: str, old: str, new: str, tag: str) -> str:
    if old not in src:
        raise AssertionError(f"Mutant {tag}: anchor not found: {old!r}")
    out = src.replace(old, new, 1)
    if out == src:
        raise AssertionError(f"Mutant {tag}: replacement was a no-op")
    return out


# ============================================================================
# unittest TestCase
# ============================================================================


class WaveR20MixedR16SingleLoadTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.live_src = SRC_REPACK.read_text(encoding="utf-8")

    def test_01_r1_4mode_isolation_and_musa_2k_guard(self) -> None:
        """{R1}: 4-mode preprocessor balance + HIP R=16 1-pass contract + MUSA 2 KiB / no-R16 isolation."""
        findings = audit_r1_static(self.live_src)
        self.assertEqual(
            findings,
            [],
            "R1 failures on live imma_repack.hip:\n" + "\n".join(f"  {f.rule} [{f.target}]: {f.detail}" for f in findings),
        )

    def test_02_r1_r2_live_cpp20_host_dispatch_matrix(self) -> None:
        """{R1, R2}: Live C++20 dispatch matrix on HIP_CXX_HOST (single-launch R=16 grid.y=1) & MUSA_CXX_HOST (R=8 grid.y=2)."""
        with tempfile.TemporaryDirectory(prefix="r20_mixed_r2_") as td:
            findings = run_live_r2_dispatch_matrix(self.live_src, Path(td))
        self.assertEqual(
            findings,
            [],
            "R2 live dispatch failures:\n" + "\n".join(f"  {f.rule} [{f.target}]: {f.detail}" for f in findings),
        )

    def test_03_r1_r2_r3_live_gfx1030_isa_hard_gates(self) -> None:
        """{R1, R2, R3}: Real hipcc --offload-arch=gfx1030 -O3 -S ISA gates on mixed{2..5}<16> & <8>."""
        stats, err = compile_gfx1030_isa(SRC_REPACK)
        self.assertEqual(err, "", f"R3 hipcc compile error:\n{err}")
        findings = audit_r3_isa(stats)
        summary = "\n".join(
            f"  {k}: vgpr={v.vgpr} sgpr={v.sgpr} spill=({v.vgpr_spill},{v.sgpr_spill}) priv={v.priv} "
            f"lds={v.lds} flat={v.flat_all} bar={v.barriers} udot4={v.udot4} swz={v.ds_swizzle}"
            for k, v in sorted(stats.items())
        )
        self.assertEqual(
            findings,
            [],
            f"R3 gfx1030 ISA failures:\n"
            + "\n".join(f"  {f.rule} [{f.target}]: {f.detail}" for f in findings)
            + f"\nObserved kernels:\n{summary}",
        )

    def test_04_r1_r4_live_cpp20_256t_asan_ubsan_golden_parity(self) -> None:
        """{R1, R4}: Real C++20 256T ASan+UBSan golden 0-ULP parity on mixed{2..5}<16> x rows{9,11,15,16} + OOB/canary/bar."""
        with tempfile.TemporaryDirectory(prefix="r20_mixed_r4_") as td:
            findings = run_live_r4_256t_parity(self.live_src, Path(td), sanitize=True, fast_mode=False)
        self.assertEqual(
            findings,
            [],
            "R4 256T ASan+UBSan parity failures:\n"
            + "\n".join(f"  {f.rule} [{f.target}]: {f.detail}" for f in findings),
        )

    def test_05_r5_golden_zero_fp_and_12_mutant_kill_matrix(self) -> None:
        """{R1..R5}: Canonical golden fixture (0 FP across R1+R2+R4) + 12/12 adversarial mutant kill matrix."""
        with tempfile.TemporaryDirectory(prefix="r20_mixed_r5_") as td:
            td_p = Path(td)
            # 1. Zero false positives on canonical golden fixture
            g_r1 = audit_r1_static(CLEAN_GOLDEN_FIXTURE)
            self.assertEqual(g_r1, [], f"Golden R1 false positive: {g_r1}")
            g_r2 = run_live_r2_dispatch_matrix(CLEAN_GOLDEN_FIXTURE, td_p / "golden_r2")
            self.assertEqual(g_r2, [], f"Golden R2 false positive: {g_r2}")
            g_r4 = run_live_r4_256t_parity(CLEAN_GOLDEN_FIXTURE, td_p / "golden_r4", sanitize=True, fast_mode=True)
            self.assertEqual(g_r4, [], f"Golden R4 false positive: {g_r4}")

            # 2. 12-Mutant single-fault kill matrix
            # (name, mutator, run_r1, run_r2, run_r4, expected_rule_prefix)
            mutants: Tuple[Tuple[str, Callable[[str], str], bool, bool, bool, str], ...] = (
                (
                    "M01_DISPATCH_FALLBACK_R8_GRIDY2",
                    lambda s: _sub_once(
                        s,
                        "    if (cx.rows >= 9) return launch_preq(std::integral_constant<int, 16>{});",
                        "    if (cx.rows >= 9) return launch_preq(std::integral_constant<int, 8>{});",
                        "M01",
                    ),
                    False, True, False, "R2_DISPATCH_BEHAVIOR_FAIL",
                ),
                (
                    "M02_MUSA_LEAK_R16_DISPATCH",
                    lambda s: _sub_once(
                        s,
                        "#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)\n"
                        "    if (cx.rows >= 9) return launch_preq(std::integral_constant<int, 16>{});\n"
                        "#endif",
                        "    if (cx.rows >= 9) return launch_preq(std::integral_constant<int, 16>{});",
                        "M02",
                    ),
                    True, True, False, "R1_MUSA_DISPATCH_R16_LEAK",
                ),
                (
                    "M03_MUSA_SX_LEAK_16X512",
                    lambda s: _sub_once(
                        s,
                        "#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)\n"
                        "    __shared__ uint32_t sx[R * 512];\n"
                        "#else\n"
                        "    __shared__ uint32_t sx[512];\n"
                        "#endif",
                        "    __shared__ uint32_t sx[R * 512];",
                        "M03",
                    ),
                    True, False, False, "R1_MUSA_SX_LEAK",
                ),
                (
                    "M04_HIP_MIXED3_STALE_SX_4096",
                    lambda s: _sub_once(
                        s,
                        "imma_mixed3_u4u8_prequant_rN_kernel(const uint32_t* __restrict__ x_u32,\n"
                        "                                    const float* __restrict__ x_scales,\n"
                        "                                    const uint32_t* __restrict__ x_sums, int rows,\n"
                        "                                    const void* b0, size_t sc0, size_t ws0, float* y0, int no0, int nb0, float os0, bool u4_0,\n"
                        "                                    const void* b1, size_t sc1, size_t ws1, float* y1, int no1, int nb1, float os1, bool u4_1,\n"
                        "                                    const void* b2, size_t sc2, size_t ws2, float* y2, int no2, int nb2, float os2, bool u4_2) {\n"
                        "#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)\n"
                        "    __shared__ uint32_t sx[R * 512];",
                        "imma_mixed3_u4u8_prequant_rN_kernel(const uint32_t* __restrict__ x_u32,\n"
                        "                                    const float* __restrict__ x_scales,\n"
                        "                                    const uint32_t* __restrict__ x_sums, int rows,\n"
                        "                                    const void* b0, size_t sc0, size_t ws0, float* y0, int no0, int nb0, float os0, bool u4_0,\n"
                        "                                    const void* b1, size_t sc1, size_t ws1, float* y1, int no1, int nb1, float os1, bool u4_1,\n"
                        "                                    const void* b2, size_t sc2, size_t ws2, float* y2, int no2, int nb2, float os2, bool u4_2) {\n"
                        "#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)\n"
                        "    __shared__ uint32_t sx[4096];",
                        "M04",
                    ),
                    True, False, True, "R1_HIP_SX_SIZE_BAD",
                ),
                (
                    "M05_HIP_WRONG_KSTRIDE_64",
                    lambda s: _sub_once(
                        s,
                        "    constexpr int kStride = 512;\n    constexpr int kPasses = 1;",
                        "    constexpr int kStride = 64;\n    constexpr int kPasses = 1;",
                        "M05",
                    ),
                    True, False, True, "R1_HIP_1PASS_CONTRACT",
                ),
                (
                    "M06_HIP_FALLBACK_2PASS_SWAP_BARRIER",
                    lambda s: _sub_once(
                        s,
                        "    constexpr int kStride = 512;\n    constexpr int kPasses = 1;",
                        "    constexpr int kStride = 256;\n    constexpr int kPasses = 2;",
                        "M06",
                    ),
                    True, False, True, "R1_HIP_1PASS_CONTRACT",
                ),
                (
                    "M07_DROP_REM_GUARD_OOB_WRITE",
                    lambda s: _sub_once(
                        s,
                        "            auto emit = [&](uint32_t dot_u, int r) {\n                if (r < rem) {",
                        "            auto emit = [&](uint32_t dot_u, int r) {\n                if (true) {",
                        "M07",
                    ),
                    False, False, True, "R4_SIM_EXEC_FAIL",
                ),
                (
                    "M08_DROP_LOAD_INB_OOB_READ",
                    lambda s: _sub_once(
                        s,
                        "            const bool inb = (ri < rem);\n"
                        "            const uint32_t* src = inb ? (x_u32 + size_t(ri) * 512u) : nullptr;\n"
                        "            sx[ri * 512 + tid]       = inb ? src[tid]       : 0x80808080u;\n"
                        "            sx[ri * 512 + 256 + tid] = inb ? src[256 + tid] : 0x80808080u;",
                        "            const uint32_t* src = x_u32 + size_t(ri) * 512u;\n"
                        "            sx[ri * 512 + tid]       = src[tid];\n"
                        "            sx[ri * 512 + 256 + tid] = src[256 + tid];",
                        "M08",
                    ),
                    False, False, True, "R4_SIM_EXEC_FAIL",
                ),
                (
                    "M09_WRONG_U8_BIAS_FORMULA",
                    lambda s: _sub_once(
                        s,
                        ": int32_t(dot_u - ((wsu + xsu) << 7) + 2048u * 16384u);",
                        ": int32_t(dot_u - ((wsu + xsu) << 7) + (2048u << 10));",
                        "M09",
                    ),
                    False, False, True, "R4_SIM_EXEC_FAIL",
                ),
                (
                    "M10_HI8_ROW_ACC_OFFSET_BUG",
                    lambda s: _sub_once(
                        s,
                        "                dp_word4(lo, hi, ko_off, 12);",
                        "                dp_word4(lo, hi, ko_off, 8);",
                        "M10",
                    ),
                    False, False, True, "R4_SIM_EXEC_FAIL",
                ),
                (
                    "M11_DROP_LOGICAL_N_OUT_GUARD",
                    lambda s: _sub_once(
                        s,
                        "        if (mr < logical_n_out) {",
                        "        if (true) {",
                        "M11",
                    ),
                    False, False, True, "R4_SIM_EXEC_FAIL",
                ),
                (
                    "M12_SKIP_HI8_REDUCE_PAIR",
                    lambda s: _sub_once(
                        s,
                        "        imma_reduce4_u32_pair_smem(acc[14], acc[15], sx);",
                        "        // dropped hi-2 reduce",
                        "M12",
                    ),
                    False, False, True, "R4_SIM_EXEC_FAIL",
                ),
            )

            for idx, (mname, mut_fn, do_r1, do_r2, do_r4, exp_prefix) in enumerate(mutants, 1):
                with self.subTest(mutant=mname):
                    msrc = mut_fn(CLEAN_GOLDEN_FIXTURE)
                    fnds: List[Finding] = []
                    if do_r1:
                        fnds.extend(audit_r1_static(msrc))
                    if do_r2:
                        fnds.extend(run_live_r2_dispatch_matrix(msrc, td_p / f"m{idx:02d}_r2"))
                    if do_r4:
                        fnds.extend(run_live_r4_256t_parity(msrc, td_p / f"m{idx:02d}_r4", sanitize=True, fast_mode=True))
                    hit_rules = [f.rule for f in fnds]
                    self.assertTrue(
                        any(r.startswith(exp_prefix) for r in hit_rules),
                        f"Mutant {mname} ESCAPED! wanted prefix {exp_prefix!r}, got {hit_rules}",
                    )
                    # Extra check: M04 & M06 must ALSO be caught dynamically by R4 ASan/dyn_bar!
                    if mname in ("M04_HIP_MIXED3_STALE_SX_4096", "M06_HIP_FALLBACK_2PASS_SWAP_BARRIER"):
                        self.assertTrue(
                            any(r.startswith("R4_SIM_EXEC_FAIL") for r in hit_rules),
                            f"Mutant {mname} escaped dynamic R4 ASan/barrier check! got {hit_rules}",
                        )


if __name__ == "__main__":
    unittest.main()
