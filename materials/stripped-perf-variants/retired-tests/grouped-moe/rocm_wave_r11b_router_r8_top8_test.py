#!/usr/bin/env python3
"""
Adversarial TDD Contract & Verification Suite for Wave R11-B:
  - `features/grouped-moe/src/imma_repack.hpp` & `imma_repack.hip`:
      * Backward-compatible `imma_u8_router_and_shgate` (12 original + 4 optional trailing
        params `d_ids_out=nullptr, d_wts_out=nullptr, parity_rank=-1, out_routed=nullptr`)
        with fail-closed `*out_routed = false` initialization.
      * Fail-closed env toggles `HERD_ROCM_ROUTER_R8` and `HERD_ROCM_ROUTER_FUSE_TOP8`
        (default=1 on unset/""/"1", 0 on "0", SIGABRT on any invalid token).
      * `imma_u8_router_shgate_fast_rN_kernel<SHGATE_BF16, R>` widened to `R in {2, 4, 8}`:
          - `R == 8`: 1-barrier 8x32T (1 Wave32/row) quantization, OOB/zero-row `0x80808080u`
            and `64u * 128u` sum, 8-row distributed CompactX writeback + K-loop + epilogue.
          - Phase 4 Last-CTA 8-Wave32 fused Top-8 + global softmax + strictly POST-softmax
            `parity_rank` filter: `__syncthreads()` -> `__threadfence()` ->
            per-`blockIdx.y` `atomicAdd(&d_done_cnt[by], 1u)` vs `gridDim.x` ->
            immediate `d_done_cnt[by] = 0u` reset (HIP Graph replayable) ->
            `const volatile float*` L2 reads of `rl_out` -> IEEE-754 sortable u32 (`+ 0.0f`) +
            smaller-id tie-break (`255 - id`) + global Top-8 softmax (`6.103515625e-5f`) +
            post-softmax `parity_rank` mask + `row_base`-offset writeback.
          - Graph-capture-safe `imma_router_top8_done_cnt` (pre-allocated on registration,
            refuses `cudaMalloc` while capturing, freed on `imma_release_repack_scratch`).
  - `features/grouped-moe/src/seams.cpp`:
      * `MoePreQuantXn` sentinels `routed_done_layer = -1` and `routed_parity_rank = -2`
        (distinct from valid `parity_rank in {-1, 0, 1}` so short aggregate initializers in
        `lin_pair`, `router_shgu`, and `sym_pp_window_moe_layer` chunking fail closed).
      * `lin` router interception gates fused Top-8 on all 8 preconditions (`2 <= rows <= 16`,
        `n_used == 8`, `8 <= n_expert <= 256`, `d_ids_/d_wts_ != nullptr`, `!opt_.dump`) and
        marks `routed_done_layer`/`routed_parity_rank` ONLY when `out_routed == true`.
      * `moe_card` skips `musa_route_top8` (and disables `can_inline_route`) ONLY when ALL 5
        stale-cache guards hold (`valid`, `eng == e`, `rows`, `routed_done_layer == index`,
        `routed_parity_rank == parity_rank_mc`).

Ordered Requirements (N = 6, preserving precedence):
  1. R1_API_COMPAT_AND_ENV_FAILCLOSED
  2. R2_KERNEL_R8_QUANT_AND_LAST_CTA_TOP8_PARITY
  3. R3_SEAMS_STALE_GUARD_AND_WIRING
  4. R4_LIVE_256T_KERNEL_EXEC_AND_CCT
  5. R5_LIVE_GFX1030_ISA_AND_HEADER_GATES
  6. R6_ADVERSARIAL_18_MUTANT_KILL_MATRIX

Algorithm G Coordinate Axes:
  - Build mode axis     : {HIP_DEVICE, HIP_CXX_HOST, MUSA_DEVICE}
  - Template axis       : {SHGATE_BF16 in {false, true}} x {R in {2, 4, 8}}
  - Row count axis      : {1, 2, 3, 4, 5, 7, 8, 9, 13, 16, 17}
  - Expert count axis   : {8, 64, 128, 256}
  - Parity rank axis    : {-1, 0, 1}
  - Env toggle axis     : {HERD_ROCM_ROUTER_FUSE_TOP8, HERD_ROCM_ROUTER_R8} x {unset, "", "0", "1", invalid}
  - Logit pathology axis: {tie_all_equal, neg_zero_pos_zero, all_negative_large, all_zero,
                           extreme_underflow, all_top8_peer_parity, single_top8_own_parity}
  - CTA finish / Graph  : {forward, reverse, interleaved_multi_by} x {1..5x Graph replay without host reset}
  - Cache stale axis    : {fresh_match, wrong_layer, wrong_parity, wrong_rows, wrong_eng,
                           invalid_flag, routed_ok_false, dump_true, chunk_reset, capture_no_alloc}

Runnable command:
  PYTHONDONTWRITEBYTECODE=1 python3 -B \
    /home/kunweiz/PolyStrataHerd-rocm/features/grouped-moe/tests/rocm_wave_r11b_router_r8_top8_test.py -v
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

REPO_ROOT = Path(__file__).resolve().parents[3]
GM_SRC = REPO_ROOT / "features" / "grouped-moe" / "src"
UPSTREAM_INC = REPO_ROOT / "third_party" / "upstream" / "engine"
HIP_COMPAT = UPSTREAM_INC / "include" / "strata" / "hip_compat"

SRC_REPACK_HPP = GM_SRC / "imma_repack.hpp"
SRC_REPACK_HIP = GM_SRC / "imma_repack.hip"
SRC_SEAMS = GM_SRC / "seams.cpp"

ORDERED_REQS: Tuple[str, ...] = (
    "R1_API_COMPAT_AND_ENV_FAILCLOSED",
    "R2_KERNEL_R8_QUANT_AND_LAST_CTA_TOP8_PARITY",
    "R3_SEAMS_STALE_GUARD_AND_WIRING",
    "R4_LIVE_256T_KERNEL_EXEC_AND_CCT",
    "R5_LIVE_GFX1030_ISA_AND_HEADER_GATES",
    "R6_ADVERSARIAL_18_MUTANT_KILL_MATRIX",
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
}

ROUTER_HOST_FN = "imma_u8_router_and_shgate"
ROUTER_FAST_KERNEL = "imma_u8_router_shgate_fast_rN_kernel"
ENV_FUSE_TOP8 = "HERD_ROCM_ROUTER_FUSE_TOP8"
ENV_ROUTER_R8 = "HERD_ROCM_ROUTER_R8"

EXPECTED_ORIG_PARAM_COUNT = 12
EXPECTED_NEW_PARAMS: Tuple[Tuple[str, str, str], ...] = (
    ("d_ids_out", r"int32_t\s*\*", "nullptr"),
    ("d_wts_out", r"float\s*\*", "nullptr"),
    ("parity_rank", r"\bint\b", "-1"),
    ("out_routed", r"bool\s*\*", "nullptr"),
    ("pre_router_fn", r"bool\s*\(\s*\*\s*pre_router_fn\s*\)", "nullptr"),
    ("pre_router_user", r"void\s*\*", "nullptr"),
    ("pre_router_kfn", r"const\s+void\s*\*", "nullptr"),
    ("out_pre_router_ok", r"bool\s*\*", "nullptr"),
    ("fast_top8", r"\bbool\b", "false"),
    ("plan", r"RocmRouteSlot\s*\*", "nullptr"),
    ("wrote_plan", r"bool\s*\*", "nullptr"),
)


@dataclass(frozen=True)
class Finding:
    rule: str
    file: str
    detail: str


# ---------------------------------------------------------------------------
# Comment Stripper, Strict C Preprocessor, and Balanced Block Parsers
# ---------------------------------------------------------------------------
def strip_comments(src: str) -> str:
    out: List[str] = []
    i, n = 0, len(src)
    in_str = in_chr = False
    while i < n:
        c = src[i]
        if in_str or in_chr:
            out.append(c)
            if c == "\\" and i + 1 < n:
                out.append(src[i + 1])
                i += 2
                continue
            if (in_str and c == '"') or (in_chr and c == "'"):
                in_str = in_chr = False
            i += 1
            continue
        if c == '"':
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
    e = re.sub(
        r"\bdefined\s*\(\s*(\w+)\s*\)|\bdefined\s+(\w+)",
        lambda m: "1" if (m.group(1) or m.group(2)) in macros else "0",
        expr.strip(),
    )
    e = re.sub(
        r"\b[A-Za-z_]\w*\b",
        lambda m: m.group(0) if m.group(0) in ("and", "or", "not") else str(macros.get(m.group(0), 0)),
        e,
    )
    e = re.sub(r"!(?!=)", " not ", e.replace("&&", " and ").replace("||", " or "))
    try:
        return bool(eval(e, {"__builtins__": {}}, {}))
    except Exception:
        return False


def preprocess_mode(src: str, macros: Dict[str, int]) -> Tuple[str, List[str]]:
    lines = src.splitlines(keepends=True)
    merged: List[str] = []
    i = 0
    while i < len(lines):
        ln = lines[i]
        if re.match(r"^\s*#", ln):
            while ln.rstrip("\r\n").endswith("\\") and i + 1 < len(lines):
                ln = ln.rstrip("\r\n")[:-1] + " " + lines[i + 1].lstrip()
                i += 1
        merged.append(ln)
        i += 1

    out: List[str] = []
    stack: List[Tuple[bool, bool, bool, bool]] = []
    errors: List[str] = []
    for lineno, line in enumerate(merged, 1):
        m = re.match(r"^\s*#\s*(if|ifdef|ifndef|elif|else|endif)\b(.*)$", line)
        if not m:
            out.append(line if (not stack or stack[-1][2]) else "\n")
            continue
        kind, rest = m.group(1), m.group(2).strip()
        pa = stack[-1][2] if stack else True
        if kind == "if":
            cond = _eval_pp_expr(rest, macros) if pa else False
            stack.append((pa, cond, pa and cond, False))
        elif kind == "ifdef":
            cond = ((rest.split()[0] if rest else "") in macros) if pa else False
            stack.append((pa, cond, pa and cond, False))
        elif kind == "ifndef":
            cond = ((rest.split()[0] if rest else "") not in macros) if pa else False
            stack.append((pa, cond, pa and cond, False))
        elif kind == "elif":
            if not stack or stack[-1][3]:
                errors.append(f"L{lineno}: unexpected #elif")
            else:
                pa0, taken, _, _ = stack.pop()
                cond = (not taken) and pa0 and _eval_pp_expr(rest, macros)
                stack.append((pa0, taken or cond, cond, False))
        elif kind == "else":
            if not stack or stack[-1][3]:
                errors.append(f"L{lineno}: unexpected #else")
            else:
                pa0, taken, _, _ = stack.pop()
                stack.append((pa0, True, pa0 and (not taken), True))
        elif kind == "endif":
            if not stack:
                errors.append(f"L{lineno}: unexpected #endif")
            else:
                stack.pop()
        out.append("\n")
    if stack:
        errors.append(f"unclosed #if depth={len(stack)}")
    return "".join(out), errors


def find_matching_delim(s: str, open_idx: int, open_ch: str, close_ch: str) -> int:
    depth = 0
    in_str = in_chr = False
    i, n = open_idx, len(s)
    while i < n:
        c = s[i]
        if in_str or in_chr:
            if c == "\\" and i + 1 < n:
                i += 2
                continue
            if (in_str and c == '"') or (in_chr and c == "'"):
                in_str = in_chr = False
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


def extract_function_def(src: str, name: str) -> Optional[Tuple[str, str, str]]:
    """Return (header_including_template, params, braced_body) for a C++ function definition."""
    pat = re.compile(rf"\b{re.escape(name)}\s*\(")
    for m in pat.finditer(src):
        line_start = src.rfind("\n", 0, m.start()) + 1
        prefix_line = src[line_start:m.start()].strip()
        if prefix_line.endswith((".", "->", "=", ",", "(", "!", "&&", "||")):
            continue
        if re.search(r"\b(if|while|for|return|else)\b\s*$", prefix_line):
            continue
        open_p = m.end() - 1
        close_p = find_matching_delim(src, open_p, "(", ")")
        if close_p < 0:
            continue
        after = src[close_p + 1 :]
        m_brace = re.match(r"^\s*(?:const\s*)?(?:noexcept\s*)?(?:->\s*[^{\n;]+)?\{", after)
        if not m_brace:
            continue
        brace_open = close_p + 1 + m_brace.end() - 1
        brace_close = find_matching_delim(src, brace_open, "{", "}")
        if brace_close < 0:
            continue
        # Walk up to capture template / __global__ / __device__ lines
        hdr_start = line_start
        while hdr_start > 0:
            prev_end = hdr_start - 1
            prev_start = src.rfind("\n", 0, prev_end) + 1
            prev_ln = src[prev_start:prev_end].strip()
            if prev_ln == "" or prev_ln.endswith((";", "}", "{", ":")):
                break
            hdr_start = prev_start
        return (src[hdr_start:open_p], src[open_p + 1 : close_p], src[brace_open : brace_close + 1])
    return None


def extract_function_decl_params(src: str, name: str) -> Optional[str]:
    for m in re.finditer(rf"\b{re.escape(name)}\s*\(", src):
        open_p = m.end() - 1
        close_p = find_matching_delim(src, open_p, "(", ")")
        if close_p > 0 and re.match(r"^\s*(?:noexcept\s*)?;", src[close_p + 1 :]):
            return src[open_p + 1 : close_p]
    return None


def extract_struct_body(src: str, struct_name: str) -> Optional[str]:
    m = re.search(rf"\bstruct\s+{re.escape(struct_name)}\s*\{{", src)
    if not m:
        return None
    open_b = m.end() - 1
    close_b = find_matching_delim(src, open_b, "{", "}")
    return src[open_b : close_b + 1] if close_b > open_b else None


def split_top_level_csv(s: str) -> List[str]:
    parts: List[str] = []
    cur: List[str] = []
    p_d = b_d = a_d = 0
    in_str = False
    i, n = 0, len(s)
    while i < n:
        c = s[i]
        if in_str:
            cur.append(c)
            if c == "\\" and i + 1 < n:
                cur.append(s[i + 1])
                i += 2
                continue
            if c == '"':
                in_str = False
            i += 1
            continue
        if c == '"':
            in_str = True
            cur.append(c)
        elif c == "(":
            p_d += 1
            cur.append(c)
        elif c == ")":
            p_d = max(0, p_d - 1)
            cur.append(c)
        elif c == "{":
            b_d += 1
            cur.append(c)
        elif c == "}":
            b_d = max(0, b_d - 1)
            cur.append(c)
        elif c == "<":
            a_d += 1
            cur.append(c)
        elif c == ">":
            a_d = max(0, a_d - 1)
            cur.append(c)
        elif c == "," and p_d == 0 and b_d == 0 and a_d == 0:
            parts.append("".join(cur).strip())
            cur = []
        else:
            cur.append(c)
        i += 1
    tail = "".join(cur).strip()
    if tail:
        parts.append(tail)
    return parts


def extract_phase1_r8_quant_block(kbody: str) -> Optional[str]:
    """
    Precisely locate Phase 1 quantization `if constexpr (R == 2) { ... } else if constexpr (R == 4) { ... } else { ... }`
    (or `else if constexpr (R == 8) { ... }`) and return the R == 8 quantization block only,
    never confusing it with Phase 1D / Phase 2 / Phase 3 `if constexpr (R == 8)` blocks.
    """
    m2 = re.search(r"\bif\s+constexpr\s*\(\s*R\s*==\s*2\s*\)\s*\{", kbody)
    if not m2:
        return None
    b2_open = kbody.find("{", m2.start())
    b2_close = find_matching_delim(kbody, b2_open, "{", "}")
    if b2_close < 0:
        return None
    rest = kbody[b2_close + 1 :]
    m4 = re.match(r"^\s*else\s+if\s+constexpr\s*\(\s*R\s*==\s*4\s*\)\s*\{", rest)
    if not m4:
        return None
    b4_open = b2_close + 1 + rest.find("{", m4.start())
    b4_close = find_matching_delim(kbody, b4_open, "{", "}")
    if b4_close < 0:
        return None
    rest8 = kbody[b4_close + 1 :]
    m8 = re.match(r"^\s*else(?:\s+if\s+constexpr\s*\(\s*R\s*==\s*8\s*\))?\s*\{", rest8)
    if not m8:
        return None
    b8_open = b4_close + 1 + rest8.find("{", m8.start())
    b8_close = find_matching_delim(kbody, b8_open, "{", "}")
    return kbody[b8_open : b8_close + 1] if b8_close > b8_open else None


# ---------------------------------------------------------------------------
# Live g++ Subprocess Probe for Fail-Closed Environment Toggles
# ---------------------------------------------------------------------------
def extract_env_parser_snippet(hip_code: str, env_name: str) -> Optional[Tuple[str, str]]:
    needle = f'"{env_name}"'
    pos = hip_code.find(needle)
    if pos < 0:
        return None
    fn_matches = list(
        re.finditer(
            r"(?:static\s+)?(?:inline\s+)?(?:bool|int)\s+(\w+)\s*\(\s*\)\s*(?:noexcept\s*)?\{",
            hip_code[:pos],
        )
    )
    for m in reversed(fn_matches):
        fname = m.group(1)
        open_b = m.end() - 1
        close_b = find_matching_delim(hip_code, open_b, "{", "}")
        if open_b < pos < close_b:
            hdr_and_body = hip_code[m.start() : close_b + 1]
            return (fname, f"{hdr_and_body}\nstatic int probe_{env_name}() {{ return int({fname}()); }}\n")
    lam_matches = list(
        re.finditer(r"\[\s*\]\s*(?:\(\s*\))?\s*(?:noexcept\s*)?(?:->\s*(?:bool|int)\s*)?\{", hip_code[:pos])
    )
    for m in reversed(lam_matches):
        open_b = m.end() - 1
        close_b = find_matching_delim(hip_code, open_b, "{", "}")
        if open_b < pos < close_b:
            lam_code = hip_code[m.start() : close_b + 1]
            return (f"lambda_{env_name}", f"static int probe_{env_name}() {{ auto fn = {lam_code}; return int(fn()); }}\n")
    return None


def run_live_env_matrix_probe(
    env_name: str,
    probe_cpp: str,
    cases: Sequence[Tuple[Dict[str, Optional[str]], Optional[int], bool]],
) -> List[str]:
    gxx = shutil.which("g++")
    if not gxx:
        return ["g++ not found in PATH"]
    driver = (
        "#include <cstdio>\n#include <cstdlib>\n#include <cstring>\n"
        + probe_cpp
        + f'\nint main() {{ std::printf("%d\\n", probe_{env_name}()); return 0; }}\n'
    )
    errs: List[str] = []
    with tempfile.TemporaryDirectory(prefix="r11b_env_") as td:
        src_p, bin_p = Path(td) / "probe.cpp", Path(td) / "probe_bin"
        src_p.write_text(driver, encoding="utf-8")
        c_res = subprocess.run([gxx, "-std=c++20", "-O2", str(src_p), "-o", str(bin_p)], capture_output=True, text=True, timeout=30)
        if c_res.returncode != 0:
            return [f"g++ compile failed for {env_name}: {(c_res.stderr or c_res.stdout)[-1000:]}"]
        for env_overrides, expected_val, expect_abort in cases:
            sub_env = os.environ.copy()
            for k in (ENV_FUSE_TOP8, ENV_ROUTER_R8):
                sub_env.pop(k, None)
            for k, v in env_overrides.items():
                if v is None:
                    sub_env.pop(k, None)
                else:
                    sub_env[k] = v
            r = subprocess.run([str(bin_p)], env=sub_env, capture_output=True, text=True, timeout=10)
            if expect_abort:
                if r.returncode not in (-signal.SIGABRT, 128 + signal.SIGABRT):
                    errs.append(f"{env_name}({env_overrides}): expected SIGABRT, got rc={r.returncode} out={r.stdout.strip()!r}")
            else:
                if r.returncode != 0:
                    errs.append(f"{env_name}({env_overrides}): expected rc=0, got rc={r.returncode} err={r.stderr.strip()!r}")
                else:
                    got = int(r.stdout.strip())
                    if expected_val is not None and got != expected_val:
                        errs.append(f"{env_name}({env_overrides}): got {got}, expected {expected_val}")
    return errs


# ---------------------------------------------------------------------------
# R1 / R2 / R3 Contract Auditors
# ---------------------------------------------------------------------------
def audit_r1_api_and_env(hpp_src: str, hip_src: str) -> List[Finding]:
    findings: List[Finding] = []
    hpp_clean = strip_comments(hpp_src)
    hip_clean = strip_comments(hip_src)

    decl_params = extract_function_decl_params(hpp_clean, ROUTER_HOST_FN)
    if decl_params is None:
        findings.append(Finding("R1_HPP_DECL_MISSING", "imma_repack.hpp", f"{ROUTER_HOST_FN} declaration not found"))
    else:
        plist = split_top_level_csv(decl_params)
        expected_total = EXPECTED_ORIG_PARAM_COUNT + len(EXPECTED_NEW_PARAMS)
        if len(plist) != expected_total:
            findings.append(Finding("R1_HPP_PARAM_COUNT", "imma_repack.hpp", f"expected {expected_total} params, got {len(plist)}"))
        else:
            if "router_scale" not in plist[10] or "1.0f" not in plist[10]:
                findings.append(Finding("R1_HPP_ORIG_PARAM_BROKEN", "imma_repack.hpp", f"param[10] altered: {plist[10]}"))
            if "out_cx" not in plist[11] or "nullptr" not in plist[11]:
                findings.append(Finding("R1_HPP_ORIG_PARAM_BROKEN", "imma_repack.hpp", f"param[11] altered: {plist[11]}"))
            for idx, (pname, type_rx, def_val) in enumerate(EXPECTED_NEW_PARAMS, start=EXPECTED_ORIG_PARAM_COUNT):
                p = plist[idx]
                if not re.search(type_rx, p) or pname not in p:
                    findings.append(Finding("R1_HPP_NEW_PARAM_SIG", "imma_repack.hpp", f"param[{idx}] `{p}` != `{type_rx} {pname}`"))
                if not re.search(rf"=\s*{re.escape(def_val)}\b", p):
                    findings.append(Finding("R1_HPP_NEW_PARAM_DEFAULT", "imma_repack.hpp", f"param[{idx}] `{p}` missing default `= {def_val}`"))

    hip_host, pp_errs = preprocess_mode(hip_clean, MODES["HIP_CXX_HOST"])
    for e in pp_errs:
        findings.append(Finding("R1_PP_ERROR", "imma_repack.hip", e))

    fn_def = extract_function_def(hip_host, ROUTER_HOST_FN)
    if fn_def is None:
        findings.append(Finding("R1_HIP_DEF_MISSING", "imma_repack.hip", f"{ROUTER_HOST_FN} definition not found"))
        return findings

    _, def_params, def_body = fn_def
    dlist = split_top_level_csv(def_params)
    if len(dlist) != EXPECTED_ORIG_PARAM_COUNT + len(EXPECTED_NEW_PARAMS):
        expected_total = EXPECTED_ORIG_PARAM_COUNT + len(EXPECTED_NEW_PARAMS)
        findings.append(Finding("R1_HIP_PARAM_COUNT", "imma_repack.hip", f"expected {expected_total} params, got {len(dlist)}"))
    else:
        for idx, (pname, type_rx, _) in enumerate(EXPECTED_NEW_PARAMS, start=EXPECTED_ORIG_PARAM_COUNT):
            if not re.search(type_rx, dlist[idx]) or pname not in dlist[idx]:
                findings.append(Finding("R1_HIP_NEW_PARAM_SIG", "imma_repack.hip", f"def param[{idx}] `{dlist[idx]}` mismatch"))

    first_ret = def_body.find("return false")
    preamble = def_body[:first_ret] if first_ret > 0 else def_body[:400]
    if not re.search(r"if\s*\(\s*out_routed\s*\)\s*\*out_routed\s*=\s*false\s*;", preamble):
        findings.append(Finding("R1_OUT_ROUTED_FAILCLOSED_INIT", "imma_repack.hip", "missing fail-closed `*out_routed = false;` before first return"))

    for ename in (ENV_FUSE_TOP8, ENV_ROUTER_R8):
        sn = extract_env_parser_snippet(hip_host, ename)
        if sn is None:
            findings.append(Finding("R1_ENV_TOGGLE_MISSING", "imma_repack.hip", f"missing env parser for {ename}"))
        elif "abort(" not in sn[1]:
            findings.append(Finding("R1_ENV_NOT_FAILCLOSED", "imma_repack.hip", f"{ename} parser lacks std::abort()"))
    return findings


def audit_r2_kernel_and_dispatch(hip_src: str) -> List[Finding]:
    findings: List[Finding] = []
    hip_clean = strip_comments(hip_src)

    for mname in ("HIP_DEVICE", "HIP_CXX_HOST", "MUSA_DEVICE"):
        _, pp_errs = preprocess_mode(hip_clean, MODES[mname])
        for e in pp_errs:
            findings.append(Finding(f"R2_PP_ERROR_{mname}", "imma_repack.hip", e))

    hip_dev, _ = preprocess_mode(hip_clean, MODES["HIP_DEVICE"])
    hip_host, _ = preprocess_mode(hip_clean, MODES["HIP_CXX_HOST"])
    musa_dev, _ = preprocess_mode(hip_clean, MODES["MUSA_DEVICE"])

    # MUSA build hygiene: Phase 4 HIP Top-8 block must not leak into MUSA_DEVICE
    kdef_musa = extract_function_def(musa_dev, ROUTER_FAST_KERNEL)
    if kdef_musa is None:
        findings.append(Finding("R2_MUSA_KERNEL_BROKEN", "imma_repack.hip", f"{ROUTER_FAST_KERNEL} missing under MUSA_DEVICE"))
    elif "atomicAdd" in kdef_musa[2]:
        findings.append(Finding("R2_MUSA_PHASE4_LEAK", "imma_repack.hip", "HIP Phase 4 Last-CTA atomicAdd leaked into MUSA_DEVICE build"))

    kdef = extract_function_def(hip_dev, ROUTER_FAST_KERNEL)
    if kdef is None:
        findings.append(Finding("R2_KERNEL_MISSING", "imma_repack.hip", f"{ROUTER_FAST_KERNEL} not found"))
        return findings
    _, kparams, kbody = kdef

    if not re.search(r"static_assert\s*\([^;]*\bR\s*==\s*2[^;]*\bR\s*==\s*4[^;]*\bR\s*==\s*8", kbody):
        findings.append(Finding("R2_R8_STATIC_ASSERT", "imma_repack.hip", "static_assert must allow R in {2, 4, 8}"))

    kp_list = split_top_level_csv(kparams)
    if not (
        any("int32_t" in p and "*" in p for p in kp_list[-5:])
        and any("float" in p and "*" in p and "out" in p for p in kp_list[-5:])
        and any(re.search(r"\bint\b.*parity", p) for p in kp_list[-5:])
        and any(re.search(r"uint32_t\s*\*", p) for p in kp_list[-4:])
    ):
        findings.append(Finding("R2_KERNEL_TOP8_PARAMS", "imma_repack.hip", f"missing Top-8 tail params: {kp_list[-5:]}"))

    # Phase 1 R == 8 quantization block (exact AST branch, never Phase 1D)
    r8_q = extract_phase1_r8_quant_block(kbody)
    if r8_q is None:
        findings.append(Finding("R2_R8_QUANT_BLOCK_MISSING", "imma_repack.hip", "Phase 1 R==8 quantization branch not found"))
    else:
        n_sync = len(re.findall(r"\b__syncthreads\s*\(\s*\)", r8_q))
        if n_sync != 1:
            findings.append(Finding("R2_R8_QUANT_BARRIER_COUNT", "imma_repack.hip", f"R==8 quant must use strictly 1 __syncthreads(), found {n_sync}"))
        if "0x80808080u" not in r8_q or not re.search(r"64u?\s*\*\s*128u?", r8_q):
            findings.append(Finding("R2_R8_QUANT_ZERO_FILL", "imma_repack.hip", "R==8 quant missing 0x80808080u or 64u*128u zero-row sum"))
        if not re.search(r"\b(?:warp|tid\s*>>\s*5)\b", r8_q):
            findings.append(Finding("R2_R8_QUANT_WARP_PER_ROW", "imma_repack.hip", "R==8 quant must map 1 Wave32 (warp) per row"))
        if len(re.findall(r"__shfl_xor_sync", r8_q)) < 10:
            findings.append(Finding("R2_R8_QUANT_SHFL", "imma_repack.hip", "R==8 quant needs 10 warp-xor shuffles (5 amax + 5 sum)"))

    if not re.search(r"sm\.sx\s*\[\s*(?:3584|7\s*\*\s*512)", kbody):
        findings.append(Finding("R2_R8_KLOOP_MISSING", "imma_repack.hip", "R==8 K-loop rows 4..7 missing"))
    if not re.search(r"sm\.(?:p3\.)?sr\s*\[\s*(?:448|7\s*\*\s*64)", kbody):
        findings.append(Finding("R2_R8_EPILOGUE_MISSING", "imma_repack.hip", "R==8 epilogue sm.sr rows 4..7 missing"))

    # Phase 4 Last-CTA Top-8 + global softmax + post-softmax parity
    m_atomic = re.search(r"\batomicAdd\s*\(\s*([^,]+),\s*1u?\s*\)", kbody)
    if not m_atomic:
        findings.append(Finding("R2_LAST_CTA_ATOMIC_MISSING", "imma_repack.hip", "Phase 4 atomicAdd(..., 1u) missing"))
        return findings

    atomic_idx = m_atomic.start()
    atomic_arg = m_atomic.group(1).strip()
    by_aliases = {"blockIdx.y", "int(blockIdx.y)", "unsigned(blockIdx.y)"}
    for bm in re.finditer(r"\b(?:const\s+)?(?:int|unsigned|uint32_t)\s+(\w+)\s*=\s*(?:int|unsigned)?\s*\(?\s*blockIdx\.y\s*\)?\s*;", kbody[:atomic_idx]):
        by_aliases.add(bm.group(1))
    if not any(re.search(rf"\[\s*{re.escape(al)}\s*\]", atomic_arg) or re.search(rf"\+\s*{re.escape(al)}\b", atomic_arg) for al in by_aliases):
        findings.append(Finding("R2_LAST_CTA_PER_BY_COUNTER", "imma_repack.hip", f"atomicAdd target `{atomic_arg}` must index per-blockIdx.y slot"))

    rl_stores = [m.end() for m in re.finditer(r"\brl_out\s*\[[^\]]+\]\s*=", kbody[:atomic_idx])]
    if not rl_stores:
        findings.append(Finding("R2_RL_OUT_STORE_MISSING", "imma_repack.hip", "no rl_out store before Phase 4"))
    else:
        pre_win = kbody[rl_stores[-1] : atomic_idx]
        ms = re.search(r"__syncthreads\s*\(\s*\)\s*;", pre_win)
        mf = re.search(r"__threadfence(?:_system)?\s*\(\s*\)\s*;", pre_win)
        if not ms:
            findings.append(Finding("R2_PRE_FENCE_SYNCTHREADS_MISSING", "imma_repack.hip", "missing __syncthreads() before __threadfence()"))
        if not mf:
            findings.append(Finding("R2_PRE_ATOMIC_THREADFENCE_MISSING", "imma_repack.hip", "missing __threadfence() before atomicAdd"))
        elif ms and ms.start() > mf.start():
            findings.append(Finding("R2_SYNC_FENCE_ORDER", "imma_repack.hip", "__syncthreads() must precede __threadfence()"))

    phase4 = kbody[atomic_idx:]
    if not re.search(r"\bgridDim\.x\b", phase4):
        findings.append(Finding("R2_LAST_CTA_GRIDDIM_CHECK", "imma_repack.hip", "Last-CTA check must compare against gridDim.x"))

    cnt_var_m = re.match(r"&?\s*(\w+)", atomic_arg)
    cnt_var = cnt_var_m.group(1) if cnt_var_m else ""
    reset_ok = bool(cnt_var) and (
        any(re.search(rf"\b{re.escape(cnt_var)}\s*\[\s*{re.escape(al)}\s*\]\s*=\s*0u?\s*;", phase4) for al in by_aliases)
        or bool(re.search(rf"atomicExch\s*\(\s*&?\s*{re.escape(cnt_var)}\s*\[[^\]]+\]\s*,\s*0u?\s*\)", phase4))
    )
    if not reset_ok:
        findings.append(Finding("R2_DONE_CNT_RESET_MISSING", "imma_repack.hip", "missing `d_done_cnt[blockIdx.y] = 0u;` Graph-replay reset"))
    if not re.search(r"__syncthreads\s*\(\s*\)\s*;", phase4):
        findings.append(Finding("R2_BROADCAST_IS_LAST_BARRIER", "imma_repack.hip", "missing __syncthreads() after Last-CTA election"))
    if not re.search(r"\bvolatile\s+float\b|\bfloat\s+volatile\b", phase4):
        findings.append(Finding("R2_LAST_CTA_VOLATILE_RL_READ", "imma_repack.hip", "Last-CTA rl_out reads must use `const volatile float*`"))

    sortable_region = phase4
    for hname in re.findall(r"\b(\w*sortable\w*)\s*\(", phase4):
        hdef = extract_function_def(hip_dev, hname)
        if hdef:
            sortable_region += "\n" + hdef[2]
    if "0x80000000u" not in sortable_region:
        findings.append(Finding("R2_TOP8_SORTABLE_U32", "imma_repack.hip", "missing IEEE-754 sortable u32 conversion"))
    if not re.search(r"\+\s*0\.0f", sortable_region):
        findings.append(Finding("R2_TOP8_NEG_ZERO_CANON", "imma_repack.hip", "sortable u32 missing `-0.0f` canonicalization `+ 0.0f`"))
    if not re.search(r"255\s*-\s*\w+", phase4):
        findings.append(Finding("R2_TOP8_TIE_BREAK_SMALLER_ID", "imma_repack.hip", "Top-8 missing `255 - id` smaller-id tie-break"))
    if "6.103515625e-5f" not in phase4:
        findings.append(Finding("R2_TOP8_SOFTMAX_DENOM_CLAMP", "imma_repack.hip", "Top-8 missing softmax denom clamp `6.103515625e-5f`"))

    m_exp = re.search(r"\bexpf\s*\(", phase4)
    m_den = re.search(r"6\.103515625e-5f", phase4)
    m_par_inline = re.search(r"parity_rank\s*>=\s*0", phase4)
    m_par_helper = re.search(r"!\s*imma_expert_owned_by_rank\s*\(\s*\w+\s*,\s*parity_rank\s*\)", phase4)
    par_helper_def = extract_function_def(hip_dev, "imma_expert_owned_by_rank") if m_par_helper else None
    par_helper_ok = bool(
        par_helper_def
        and re.search(r"if\s*\(\s*parity_rank\s*<\s*0\s*\)\s*return\s+true\s*;", par_helper_def[2])
        and re.search(r"\(\s*eid\s*&\s*1\s*\)\s*==\s*parity_rank", par_helper_def[2])
        and re.search(r"parity_rank\s*>=\s*16", par_helper_def[2])
    )
    m_par_cands = [m for m in (m_par_inline, m_par_helper if par_helper_ok else None) if m is not None]
    m_par = min(m_par_cands, key=lambda m: m.start()) if m_par_cands else None
    if not m_par:
        findings.append(Finding("R2_TOP8_PARITY_FILTER_MISSING", "imma_repack.hip", "Phase 4 missing `parity_rank >= 0` post-softmax filter"))
    else:
        if (m_exp and m_par.start() < m_exp.start()) or (m_den and m_par.start() < m_den.start()):
            findings.append(Finding("R2_PARITY_BEFORE_SOFTMAX", "imma_repack.hip", "FATAL: parity filter appears BEFORE global softmax!"))
        par_tail = phase4[m_par.start() : m_par.start() + 300]
        if not (re.search(r"=\s*-1\s*;", par_tail) and re.search(r"=\s*0\.0f\s*;", par_tail)):
            findings.append(Finding("R2_PARITY_ZERO_OUT", "imma_repack.hip", "parity mismatch must zero weight and set id = -1"))

    # row_base * 8 offset check: top pointer shift OR direct/indirect `out_off = ... row_base ... * 8 ...`
    ids_shifted = bool(re.search(r"\bd_ids_out\s*\+=\s*size_t\s*\(\s*row_base\s*\)\s*\*\s*8u?", kbody[:atomic_idx]))
    wts_shifted = bool(re.search(r"\bd_wts_out\s*\+=\s*size_t\s*\(\s*row_base\s*\)\s*\*\s*8u?", kbody[:atomic_idx]))
    off_vars = {
        m.group(1)
        for m in re.finditer(r"\b(?:const\s+)?(?:size_t|int|unsigned)\s+(\w+)\s*=\s*[^;]*\brow_base\b[^;]*\*\s*8u?[^;]*;", phase4)
    }
    ids_idx = bool(re.search(r"\bd_ids_out\s*\[\s*[^\]]*\brow_base\b[^\]]*\]", phase4)) or any(
        re.search(rf"\bd_ids_out\s*\[\s*{re.escape(v)}\s*\]", phase4) for v in off_vars
    )
    wts_idx = bool(re.search(r"\bd_wts_out\s*\[\s*[^\]]*\brow_base\b[^\]]*\]", phase4)) or any(
        re.search(rf"\bd_wts_out\s*\[\s*{re.escape(v)}\s*\]", phase4) for v in off_vars
    )
    if not ((ids_shifted or ids_idx) and (wts_shifted or wts_idx)):
        findings.append(Finding("R2_TOP8_ROW_BASE_OFFSET", "imma_repack.hip", "d_ids_out/d_wts_out missing `row_base * 8` offset"))

    # Graph-capture safety of done_cnt allocator + release cleanup
    dc_def = extract_function_def(hip_host, "imma_router_top8_done_cnt")
    if dc_def is None:
        findings.append(Finding("R2_DONE_CNT_ALLOC_MISSING", "imma_repack.hip", "imma_router_top8_done_cnt helper missing"))
    else:
        if "cudaStreamIsCapturing" not in dc_def[2]:
            findings.append(Finding("R2_DONE_CNT_CAPTURE_GUARD", "imma_repack.hip", "imma_router_top8_done_cnt must refuse cudaMalloc during stream capture"))
        if "cudaMemset" not in dc_def[2]:
            findings.append(Finding("R2_DONE_CNT_ZERO_INIT", "imma_repack.hip", "imma_router_top8_done_cnt must zero-init counter buffer"))

    rel_def = extract_function_def(hip_host, "imma_release_repack_scratch")
    if rel_def is None or "g_router_top8_done_cnt" not in rel_def[2]:
        findings.append(Finding("R2_DONE_CNT_CLEANUP_MISSING", "imma_repack.hip", "imma_release_repack_scratch must free g_router_top8_done_cnt[dev]"))

    # Host launcher dispatch
    hdef = extract_function_def(hip_host, ROUTER_HOST_FN)
    if hdef is not None:
        hbody = hdef[2]
        if not re.search(r"imma_u8_router_shgate_fast_rN_kernel\s*<\s*true\s*,\s*8\s*>", hbody):
            findings.append(Finding("R2_HOST_R8_BF16_LAUNCH", "imma_repack.hip", "host missing fast_rN_kernel<true, 8>"))
        if not re.search(r"imma_u8_router_shgate_fast_rN_kernel\s*<\s*false\s*,\s*8\s*>", hbody):
            findings.append(Finding("R2_HOST_R8_F32_LAUNCH", "imma_repack.hip", "host missing fast_rN_kernel<false, 8>"))
        if not re.search(r"\(\s*rows\s*\+\s*7\s*\)\s*/\s*8|\(\s*rows\s*\+\s*7\s*\)\s*>>\s*3", hbody):
            findings.append(Finding("R2_HOST_R8_GRID_Y", "imma_repack.hip", "host missing `(rows + 7) / 8` grid_y"))
        if not re.search(r"\*out_routed\s*=\s*true\s*;", hbody):
            findings.append(Finding("R2_HOST_OUT_ROUTED_TRUE", "imma_repack.hip", "host never sets `*out_routed = true;`"))

    return findings


def audit_r3_seams_wiring(seams_src: str) -> List[Finding]:
    findings: List[Finding] = []
    hip_seams, pp_errs = preprocess_mode(strip_comments(seams_src), MODES["HIP_CXX_HOST"])
    for e in pp_errs:
        findings.append(Finding("R3_PP_ERROR", "seams.cpp", e))

    sbody = extract_struct_body(hip_seams, "MoePreQuantXn")
    if sbody is None:
        findings.append(Finding("R3_STRUCT_MISSING", "seams.cpp", "struct MoePreQuantXn not found"))
    else:
        if not re.search(r"\bint\s+routed_done_layer\s*=\s*-1\s*;", sbody):
            findings.append(Finding("R3_STRUCT_ROUTED_LAYER", "seams.cpp", "MoePreQuantXn missing `int routed_done_layer = -1;`"))
        if not re.search(r"\bint\s+routed_parity_rank\s*=\s*-2\s*;", sbody):
            findings.append(Finding("R3_STRUCT_ROUTED_PARITY_SENTINEL", "seams.cpp", "MoePreQuantXn missing `int routed_parity_rank = -2;`"))

    m_call = re.search(r"gm::imma_u8_router_and_shgate\s*\([^;]*q4->sg_", hip_seams)
    if not m_call:
        findings.append(Finding("R3_SEAMS_LIN_ROUTER_CALL_MISSING", "seams.cpp", "lin router call not found"))
    else:
        lin_win = hip_seams[max(0, m_call.start() - 1600) : min(len(hip_seams), m_call.end() + 1200)]
        if not re.search(r"sym_tp2_lookup_engine\s*\(\s*e\s*\)", lin_win):
            findings.append(Finding("R3_LIN_PARITY_LOOKUP", "seams.cpp", "lin missing sym_tp2_lookup_engine(e)"))
        for gname, rx in (
            ("rows_ge_2", r"rows\s*>=\s*2"),
            ("rows_le_16", r"rows\s*<=\s*16"),
            ("n_used_8", r"n_used_\s*==\s*8"),
            ("n_expert_8", r"n_expert_\s*>=\s*8"),
            ("n_expert_256", r"n_expert_\s*<=\s*256"),
            ("d_ids_nonnull", r"d_ids_"),
            ("d_wts_nonnull", r"d_wts_"),
            ("not_dump", r"!\s*(?:q4|e)->opt_\.dump"),
        ):
            if not re.search(rx, lin_win):
                findings.append(Finding("R3_LIN_FUSE_GUARD_MISSING", "seams.cpp", f"lin missing guard `{gname}`"))

        open_p = hip_seams.find("(", m_call.start())
        close_p = find_matching_delim(hip_seams, open_p, "(", ")")
        call_args = split_top_level_csv(hip_seams[open_p + 1 : close_p]) if close_p > open_p else []
        if len(call_args) < 16:
            findings.append(Finding("R3_LIN_ROUTER_CALL_ARGC", "seams.cpp", f"expected 16 args, got {len(call_args)}"))
        else:
            m_rv = re.search(r"&\s*(\w+)", call_args[15])
            if not m_rv:
                findings.append(Finding("R3_LIN_OUT_ROUTED_ARG", "seams.cpp", f"arg[15] `{call_args[15]}` must pass &routed_ok"))
            else:
                rv = m_rv.group(1)
                after_call = hip_seams[close_p : min(len(hip_seams), close_p + 800)]
                # Accept either `if (rv) { ... routed_done_layer ... routed_parity_rank ... }`
                # OR aggregate initializer `{ ..., rv ? il : -1, rv ? parity : -2 }`
                # OR direct ternary assignments.
                cond_if = bool(re.search(rf"if\s*\(\s*{re.escape(rv)}\s*\)\s*\{{[^}}]*routed_done_layer[^}}]*routed_parity_rank", after_call, re.S))
                cond_agg = bool(
                    re.search(
                        rf"g_moe_xn_cache\s*=\s*\{{[^}}]*\b{re.escape(rv)}\s*\?\s*\w+\s*:\s*-1\s*,\s*\b{re.escape(rv)}\s*\?\s*\w+\s*:\s*-2",
                        after_call,
                        re.S,
                    )
                )
                cond_tern = bool(
                    re.search(rf"routed_done_layer\s*=\s*{re.escape(rv)}\s*\?\s*\w+\s*:\s*-1", after_call)
                    and re.search(rf"routed_parity_rank\s*=\s*{re.escape(rv)}\s*\?\s*\w+\s*:\s*-2", after_call)
                )
                if not (cond_if or cond_agg or cond_tern):
                    findings.append(
                        Finding(
                            "R3_LIN_CONDITIONAL_CACHE_MARK",
                            "seams.cpp",
                            f"lin must conditionally mark routed_done_layer(-1)/routed_parity_rank(-2) gated by `{rv}`",
                        )
                    )

    m_mc = re.search(r"const\s+int\s+parity_rank_mc\s*=", hip_seams)
    if not m_mc:
        findings.append(Finding("R3_MOE_CARD_ANCHOR_MISSING", "seams.cpp", "moe_card parity_rank_mc anchor missing"))
    else:
        mc_win = hip_seams[m_mc.start() : min(len(hip_seams), m_mc.start() + 2600)]
        m_ar = re.search(r"const\s+bool\s+(\w+)\s*=\s*([^;]*routed_done_layer[^;]*);", mc_win, re.S)
        if not m_ar:
            findings.append(Finding("R3_MOE_CARD_ALREADY_ROUTED_MISSING", "seams.cpp", "moe_card missing `already_routed`"))
        else:
            ar_var, ar_expr = m_ar.group(1), m_ar.group(2)
            for tname, rx in (
                ("valid", r"g_moe_xn_cache\.valid"),
                ("eng", r"g_moe_xn_cache\.eng\s*==\s*e"),
                ("rows", r"g_moe_xn_cache\.rows\s*==\s*rows"),
                ("layer", r"g_moe_xn_cache\.routed_done_layer\s*==\s*index"),
                ("parity", r"g_moe_xn_cache\.routed_parity_rank\s*==\s*parity_rank_mc"),
            ):
                if not re.search(rx, ar_expr):
                    findings.append(Finding("R3_MOE_CARD_STALE_GUARD_INCOMPLETE", "seams.cpp", f"moe_card `{ar_var}` missing `{tname}`"))
            if not (
                re.search(rf"!\s*{re.escape(ar_var)}\b", mc_win)
                and re.search(rf"\brouted_ok\s*=\s*[^;]*\b{re.escape(ar_var)}\b", mc_win)
            ):
                findings.append(Finding("R3_MOE_CARD_SKIP_ROUTE_WIRING", "seams.cpp", f"moe_card must wire !{ar_var} and routed_ok={ar_var}||..."))

    # Verify chunked MoE path never forwards stale routed_done_layer across shifted sub-chunks
    sw_def = extract_function_def(hip_seams, "sym_pp_window_moe_layer")
    if sw_def is not None and "base_cache.routed_done_layer" in sw_def[2]:
        findings.append(Finding("R3_CHUNK_STALE_ROUTED_FORWARD", "seams.cpp", "sym_pp_window_moe_layer must not forward base_cache.routed_done_layer across sub-chunks"))

    return findings


# ---------------------------------------------------------------------------
# R4 Live 256-Thread C++20 Execution Harness for Real `imma_repack.hip` Kernel!
# ---------------------------------------------------------------------------
LIVE_256T_HARNESS_PRELUDE = r"""
#include <algorithm>
#include <atomic>
#include <barrier>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <random>
#include <thread>
#include <vector>

using std::min;
using std::max;

#define __global__
#define __device__
#define __host__
#define __forceinline__ inline
#define __launch_bounds__(...)
#define __restrict__
#define __shared__ static
#ifndef HERD_AS_GLOBAL
#define HERD_AS_GLOBAL(T, ptr) (reinterpret_cast<T*>(ptr))
#endif

struct Dim3 { unsigned x = 0, y = 0, z = 0; };
struct alignas(16) uint4 { uint32_t x, y, z, w; };
struct alignas(16) float4 { float x, y, z, w; };
static inline uint4 make_uint4(uint32_t x, uint32_t y, uint32_t z, uint32_t w) { return {x, y, z, w}; }

static thread_local Dim3 threadIdx{0, 0, 0};
static thread_local Dim3 blockIdx{0, 0, 0};
static thread_local Dim3 gridDim{1, 1, 1};

struct SimRuntime {
    std::barrier<> cta_bar{256};
    std::barrier<> warp_bar[8]{
        std::barrier<>(32), std::barrier<>(32), std::barrier<>(32), std::barrier<>(32),
        std::barrier<>(32), std::barrier<>(32), std::barrier<>(32), std::barrier<>(32)
    };
    uint32_t shfl_buf[8][32]{};
};
static SimRuntime* g_rt = nullptr;

static inline void __syncthreads() { g_rt->cta_bar.arrive_and_wait(); }
static inline void __threadfence() { std::atomic_thread_fence(std::memory_order_seq_cst); }
static inline uint32_t atomicAdd(uint32_t* addr, uint32_t val) {
    return __atomic_fetch_add(addr, val, __ATOMIC_SEQ_CST);
}

static inline uint32_t __float_as_uint(float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; }
static inline float __uint_as_float(uint32_t u) { float f; std::memcpy(&f, &u, 4); return f; }
static inline int __float2int_rn(float f) { return static_cast<int>(std::lrintf(f)); }

static inline uint32_t __dp4a(uint32_t a, uint32_t b, uint32_t c) {
    uint32_t s = c;
    s += (a & 0xffu) * (b & 0xffu);
    s += ((a >> 8) & 0xffu) * ((b >> 8) & 0xffu);
    s += ((a >> 16) & 0xffu) * ((b >> 16) & 0xffu);
    s += ((a >> 24) & 0xffu) * ((b >> 24) & 0xffu);
    return s;
}

template <typename T>
static inline T __shfl_xor_sync(unsigned /*mask*/, T val, int lane_mask) {
    const int w = int(threadIdx.x >> 5);
    const int l = int(threadIdx.x & 31);
    uint32_t raw = 0;
    std::memcpy(&raw, &val, 4);
    g_rt->shfl_buf[w][l] = raw;
    g_rt->warp_bar[w].arrive_and_wait();
    uint32_t out_raw = g_rt->shfl_buf[w][l ^ lane_mask];
    g_rt->warp_bar[w].arrive_and_wait();
    T out{};
    std::memcpy(&out, &out_raw, 4);
    return out;
}

// Persistent 256-thread pool executing one CTA at a time with full barrier/shuffle fidelity.
struct CtaPool256 {
    std::barrier<> start_bar{257};
    std::barrier<> done_bar{257};
    std::function<void()> fn;
    Dim3 cur_blk{0, 0, 0};
    Dim3 cur_grid{1, 1, 1};
    bool stop = false;
    std::vector<std::thread> workers;

    CtaPool256() {
        workers.reserve(256);
        for (unsigned t = 0; t < 256; ++t) {
            workers.emplace_back([this, t]() {
                while (true) {
                    start_bar.arrive_and_wait();
                    if (stop) break;
                    threadIdx = {t, 0, 0};
                    blockIdx = cur_blk;
                    gridDim = cur_grid;
                    fn();
                    done_bar.arrive_and_wait();
                }
            });
        }
    }
    void run_cta(Dim3 blk, Dim3 grd, std::function<void()> f) {
        cur_blk = blk;
        cur_grid = grd;
        fn = std::move(f);
        start_bar.arrive_and_wait();
        done_bar.arrive_and_wait();
    }
    ~CtaPool256() {
        stop = true;
        start_bar.arrive_and_wait();
        for (auto& th : workers) th.join();
    }
};
"""

LIVE_256T_HARNESS_MAIN = r"""
// Reference oracle mirroring grouped.hip::musa_route_top8_kernel (0-ULP bit-exact!)
static void ref_route_top8_row(const float* lg, int n_expert, int parity_rank,
                               int32_t* out_ids, float* out_wts) {
    uint64_t keys[32][8];
    for (int tid = 0; tid < 32; ++tid) {
        for (int s = 0; s < 8; ++s) {
            int id = tid + s * 32;
            keys[tid][s] = (id < n_expert)
                ? ((uint64_t(imma_route_float_to_sortable_u32(lg[id])) << 32) | uint32_t(255 - id))
                : 0ULL;
        }
    }
    int32_t mids[8]{};
    float mvs[8]{};
    float top0_v = -3.4e38f;
    for (int j = 0; j < 8; ++j) {
        uint64_t bk = 0ULL;
        for (int tid = 0; tid < 32; ++tid)
            for (int s = 0; s < 8; ++s)
                if (keys[tid][s] > bk) bk = keys[tid][s];
        uint32_t b_hi = uint32_t(bk >> 32), b_lo = uint32_t(bk & 0xffffffffu);
        int wid = 255 - int(b_lo & 0xFFu);
        float wv = ((b_hi | b_lo) != 0u) ? imma_route_sortable_u32_to_float(b_hi) : -3.4e38f;
        if (j == 0) top0_v = wv;
        mids[j] = wid;
        mvs[j] = wv;
        keys[wid & 31][wid >> 5] = 0ULL;
    }
    float ev[8];
    for (int j = 0; j < 8; ++j) ev[j] = expf(mvs[j] - top0_v);
    float sum = ((ev[0] + ev[1]) + (ev[2] + ev[3])) + ((ev[4] + ev[5]) + (ev[6] + ev[7]));
    float denom = fmaxf(sum, 6.103515625e-5f);
    for (int j = 0; j < 8; ++j) {
        int32_t oid = mids[j];
        float ow = ev[j] / denom;
        if (parity_rank >= 0 && ((oid & 1) != parity_rank)) {
            oid = -1;
            ow = 0.0f;
        }
        out_ids[j] = oid;
        out_wts[j] = ow;
    }
}

// Pack dense U8 matrix W[n_expert, 2048] into exact Contig64 uint4 layout consumed by fast_rN_kernel.
static std::vector<uint4> pack_u8_contig64(const std::vector<uint8_t>& w_u8, int n_expert) {
    int n_b64 = (n_expert + 63) / 64;
    std::vector<uint4> w64(size_t(n_b64) * 8192u, make_uint4(0u, 0u, 0u, 0u));
    auto pack4 = [&](int mr, int u32_idx) -> uint32_t {
        if (mr >= n_expert) return 0x80808080u;
        const uint8_t* p = &w_u8[size_t(mr) * 2048u + size_t(u32_idx) * 4u];
        return uint32_t(p[0]) | (uint32_t(p[1]) << 8) | (uint32_t(p[2]) << 16) | (uint32_t(p[3]) << 24);
    };
    for (int b64 = 0; b64 < n_b64; ++b64) {
        for (int sub16 = 0; sub16 < 4; ++sub16) {
            for (int sub8 = 0; sub8 < 2; ++sub8) {
                for (int lane32 = 0; lane32 < 32; ++lane32) {
                    int mr = b64 * 64 + sub16 * 16 + sub8 * 8 + (lane32 >> 2);
                    int k4 = lane32 & 3;
                    size_t base = (size_t(b64) * 128u + size_t(sub16)) * 64u + size_t(sub8) * 32u + size_t(lane32);
                    for (int kt = 0; kt < 32; ++kt) {
                        int ko = kt * 16 + k4;
                        w64[base + size_t(kt) * 256u] = make_uint4(
                            pack4(mr, ko + 0), pack4(mr, ko + 4), pack4(mr, ko + 8), pack4(mr, ko + 12));
                    }
                }
            }
        }
    }
    return w64;
}

enum class OrderMode { Forward = 0, Reverse = 1, Interleaved = 2 };
enum class CaseKind { Random = 0, ZeroRow = 1, Ties = 2, NegZero = 3, AllNegLarge = 4, Underflow = 5, AllPeer = 6, SingleOwn = 7 };

struct TestRow {
    const char* name;
    bool shgate_bf16;
    int R;
    int rows;
    int n_expert;
    int parity_rank;
    bool fuse_top8;
    OrderMode order;
    int replays;
    CaseKind kind;
};

template <bool BF16, int R>
static int run_one_case(CtaPool256& pool, const TestRow& tc, int seed_idx) {
    const int rows = tc.rows;
    const int ne = tc.n_expert;
    const unsigned grid_x = unsigned((ne + 7) >> 3);
    const unsigned grid_y = unsigned((rows + R - 1) / R);
    const int CANARY_N = 16;
    const uint32_t U32_CANARY = 0xA55AA55Au;
    const int32_t I32_CANARY = -777777;
    const float F32_CANARY = -12345.625f;

    std::mt19937 rng(20261216u + uint32_t(seed_idx) * 10007u);
    std::uniform_real_distribution<float> udist(-1.5f, 1.5f);

    // Prepare persistent d_done_cnt[4] with surrounding canaries (NOT reset between replays!)
    std::vector<uint32_t> done_buf(4 + 2 * CANARY_N, U32_CANARY);
    uint32_t* d_done_cnt = done_buf.data() + CANARY_N;
    for (int i = 0; i < 4; ++i) d_done_cnt[i] = 0u;

    // Shared gate weights (BF16 or F32)
    std::vector<float> w_sg_f32(2048);
    std::vector<uint16_t> w_sg_bf16(2048);
    for (int k = 0; k < 2048; ++k) {
        float v = udist(rng);
        uint32_t bits = __float_as_uint(v) & 0xffff0000u;
        w_sg_bf16[k] = uint16_t(bits >> 16);
        w_sg_f32[k] = BF16 ? __uint_as_float(bits) : v;
    }
    const void* w_shgate_ptr = BF16 ? static_cast<const void*>(w_sg_bf16.data())
                                    : static_cast<const void*>(w_sg_f32.data());

    for (int rep = 0; rep < tc.replays; ++rep) {
        std::vector<float> xn(size_t(rows) * 2048u, 0.0f);
        std::vector<uint8_t> w_u8(size_t(ne) * 2048u, 128u);
        std::vector<float> w_scales(ne, 0.01f);
        std::vector<uint32_t> w_sums(ne, 0u);
        const float router_scale = (rep % 2 == 0) ? 1.0f : 0.75f;

        // Build inputs & weights targeting specific adversarial pathologies while exercising the full kernel!
        for (int r = 0; r < rows; ++r) {
            if (tc.kind == CaseKind::ZeroRow && (r == 0 || r == rows - 1)) {
                // Keep all-zero row!
                continue;
            }
            for (int k = 0; k < 2048; ++k) {
                xn[size_t(r) * 2048u + k] = (tc.kind == CaseKind::Random || tc.kind == CaseKind::ZeroRow)
                    ? udist(rng)
                    : ((k == 0) ? 1.0f : 0.0f);
            }
        }
        for (int e = 0; e < ne; ++e) {
            if (tc.kind == CaseKind::Random || tc.kind == CaseKind::ZeroRow) {
                w_scales[e] = 0.005f + 0.001f * float((e + rep) % 17);
                for (int k = 0; k < 2048; ++k) {
                    int q = int((rng() % 255u)) - 127;
                    w_u8[size_t(e) * 2048u + k] = uint8_t(q + 128);
                }
            } else {
                // Single nonzero coordinate k=0 -> rl_out[r, e] = exact controlled logit!
                // With xn[r, 0] = 1.0f -> x_sc = 1/127, q_x[0] = 255 (q=+127), q_x[1..] = 128 (q=0).
                // With w_u8[e, 0] = 128 + qw, others 128 -> dot_centered = 127 * qw.
                // So rl_out[r, e] = (127 * qw) * (w_scales[e] * router_scale * (1/127)) = qw * w_scales[e] * router_scale!
                int qw = 1;
                float target = 0.0f;
                if (tc.kind == CaseKind::Ties) {
                    target = 1.25f;
                } else if (tc.kind == CaseKind::NegZero) {
                    qw = 0;
                    w_scales[e] = ((e & 1) == 0) ? -1.0f : 1.0f; // produces -0.0f on even, +0.0f on odd!
                } else if (tc.kind == CaseKind::AllNegLarge) {
                    target = -1.0e6f - float(((e * 13 + rep) % ne) * 10);
                } else if (tc.kind == CaseKind::Underflow) {
                    target = (e == ((rep * 7 + 3) % ne)) ? 100.0f : -100.0f;
                } else if (tc.kind == CaseKind::AllPeer) {
                    // All top-8 on even indices while parity_rank=1
                    target = ((e & 1) == 0 && (e / 2) < 8) ? (10.0f - 0.1f * float(e / 2)) : -5.0f;
                } else if (tc.kind == CaseKind::SingleOwn) {
                    // 7 even experts + 1 odd expert (id=1) all tied at +3.0f -> surviving odd expert weight MUST be 0.125!
                    target = (((e & 1) == 0 && (e / 2) < 7) || e == 1) ? 3.0f : -10.0f;
                }
                if (tc.kind != CaseKind::NegZero) {
                    qw = (target >= 0.0f) ? 1 : -1;
                    w_scales[e] = std::fabs(target) / router_scale;
                }
                w_u8[size_t(e) * 2048u + 0] = uint8_t(128 + qw);
            }
            uint32_t s = 0u;
            for (int k = 0; k < 2048; ++k) s += w_u8[size_t(e) * 2048u + k];
            w_sums[e] = s;
        }

        auto w64 = pack_u8_contig64(w_u8, ne);

        // Allocate all outputs with front+back canaries and NaN/poison interiors!
        std::vector<uint32_t> xu_buf(size_t(rows) * 512u + 2 * CANARY_N, U32_CANARY);
        std::vector<float> xsc_buf(size_t(rows) + 2 * CANARY_N, F32_CANARY);
        std::vector<uint32_t> xsu_buf(size_t(rows) + 2 * CANARY_N, U32_CANARY);
        std::vector<float> rl_buf(size_t(rows) * size_t(ne) + 2 * CANARY_N, F32_CANARY);
        std::vector<float> sg_buf(size_t(rows) + 2 * CANARY_N, F32_CANARY);
        std::vector<int32_t> ids_buf(size_t(rows) * 8u + 2 * CANARY_N, I32_CANARY);
        std::vector<float> wts_buf(size_t(rows) * 8u + 2 * CANARY_N, F32_CANARY);

        // Poison rl_out interior with quiet NaN so premature Last-CTA reads fail loudly!
        for (size_t i = 0; i < size_t(rows) * size_t(ne); ++i)
            rl_buf[CANARY_N + i] = std::numeric_limits<float>::quiet_NaN();

        uint32_t* xu_out = xu_buf.data() + CANARY_N;
        float* xsc_out = xsc_buf.data() + CANARY_N;
        uint32_t* xsu_out = xsu_buf.data() + CANARY_N;
        float* rl_out = rl_buf.data() + CANARY_N;
        float* sg_out = sg_buf.data() + CANARY_N;
        int32_t* ids_out = ids_buf.data() + CANARY_N;
        float* wts_out = wts_buf.data() + CANARY_N;

        // Build CTA launch order
        std::vector<std::pair<unsigned, unsigned>> ctas;
        ctas.reserve(grid_x * grid_y);
        for (unsigned by = 0; by < grid_y; ++by)
            for (unsigned bx = 0; bx < grid_x; ++bx)
                ctas.emplace_back(bx, by);
        if (tc.order == OrderMode::Reverse) {
            std::reverse(ctas.begin(), ctas.end());
        } else if (tc.order == OrderMode::Interleaved) {
            std::shuffle(ctas.begin(), ctas.end(), rng);
        }

        // Launch ALL CTAs on real 256-thread SIMT pool running verbatim imma_repack.hip kernel!
        for (auto [bx, by] : ctas) {
            pool.run_cta(Dim3{bx, by, 0}, Dim3{grid_x, grid_y, 1}, [&]() {
                imma_u8_router_shgate_fast_rN_kernel<BF16, R>(
                    w64.data(), w_scales.data(), w_sums.data(), w_shgate_ptr,
                    xn.data(), xu_out, xsc_out, xsu_out, rl_out, sg_out,
                    router_scale, ne, rows,
                    tc.fuse_top8 ? ids_out : nullptr,
                    tc.fuse_top8 ? wts_out : nullptr,
                    tc.parity_rank,
                    tc.fuse_top8 ? d_done_cnt : nullptr);
            });
        }

        // 1. Check ALL front/back canaries (zero OOB writes on tail rem < R or by > 0!)
        auto check_u32_can = [&](const std::vector<uint32_t>& v, const char* tag) -> bool {
            for (int i = 0; i < CANARY_N; ++i) {
                if (v[i] != U32_CANARY || v[v.size() - 1 - i] != U32_CANARY) {
                    std::fprintf(stderr, "FAIL[%s rep=%d]: %s canary corrupted!\n", tc.name, rep, tag);
                    return false;
                }
            }
            return true;
        };
        auto check_f32_can = [&](const std::vector<float>& v, const char* tag) -> bool {
            for (int i = 0; i < CANARY_N; ++i) {
                if (__float_as_uint(v[i]) != __float_as_uint(F32_CANARY) ||
                    __float_as_uint(v[v.size() - 1 - i]) != __float_as_uint(F32_CANARY)) {
                    std::fprintf(stderr, "FAIL[%s rep=%d]: %s canary corrupted!\n", tc.name, rep, tag);
                    return false;
                }
            }
            return true;
        };
        auto check_i32_can = [&](const std::vector<int32_t>& v, const char* tag) -> bool {
            for (int i = 0; i < CANARY_N; ++i) {
                if (v[i] != I32_CANARY || v[v.size() - 1 - i] != I32_CANARY) {
                    std::fprintf(stderr, "FAIL[%s rep=%d]: %s canary corrupted!\n", tc.name, rep, tag);
                    return false;
                }
            }
            return true;
        };
        if (!check_u32_can(done_buf, "done_cnt") || !check_u32_can(xu_buf, "xu_out") ||
            !check_f32_can(xsc_buf, "xsc_out") || !check_u32_can(xsu_buf, "xsu_out") ||
            !check_f32_can(rl_buf, "rl_out") || !check_f32_can(sg_buf, "sg_out") ||
            !check_i32_can(ids_buf, "ids_out") || !check_f32_can(wts_buf, "wts_out")) {
            return 1;
        }

        // 2. Graph replayability invariant: ALL 4 d_done_cnt slots MUST be strictly 0 after every replay!
        for (int slot = 0; slot < 4; ++slot) {
            if (d_done_cnt[slot] != 0u) {
                std::fprintf(stderr, "FAIL[%s rep=%d]: d_done_cnt[%d]=%u != 0 (Graph replay broken!)\n",
                             tc.name, rep, slot, d_done_cnt[slot]);
                return 2;
            }
        }

        // 3. Verify Phase 0 (sg_out), Phase 1+1D (CompactX), Phase 2+3 (rl_out) against CPU gold oracle!
        for (int r = 0; r < rows; ++r) {
            // 3a. sg_out
            double ref_sg = 0.0;
            for (int k = 0; k < 2048; ++k) ref_sg += double(w_sg_f32[k]) * double(xn[size_t(r) * 2048u + k]);
            if (std::fabs(double(sg_out[r]) - ref_sg) > 1e-3 * (1.0 + std::fabs(ref_sg))) {
                std::fprintf(stderr, "FAIL[%s rep=%d r=%d]: sg_out=%g ref=%g\n", tc.name, rep, r, sg_out[r], ref_sg);
                return 3;
            }

            // 3b. CompactX quant (exact 0-ULP on codes, scales, sums!)
            float am = 0.0f;
            for (int k = 0; k < 2048; ++k) am = fmaxf(am, fabsf(xn[size_t(r) * 2048u + k]));
            float ref_sc = (am > 0.0f) ? (am * (1.0f / 127.0f)) : 0.0f;
            uint32_t ref_su = 0u;
            std::vector<uint8_t> ref_q(2048, 128u);
            if (am > 0.0f) {
                float inv = 127.0f / am;
                for (int k = 0; k < 2048; ++k) {
                    int q = max(-127, min(127, __float2int_rn(xn[size_t(r) * 2048u + k] * inv)));
                    uint8_t u = uint8_t(q + 128);
                    ref_q[k] = u;
                    ref_su += u;
                }
            } else {
                ref_su = 2048u * 128u;
            }
            if (__float_as_uint(xsc_out[r]) != __float_as_uint(ref_sc) || xsu_out[r] != ref_su) {
                std::fprintf(stderr, "FAIL[%s rep=%d r=%d]: xsc/xsu got=(%g,%u) ref=(%g,%u)\n",
                             tc.name, rep, r, xsc_out[r], xsu_out[r], ref_sc, ref_su);
                return 4;
            }
            for (int u = 0; u < 512; ++u) {
                uint32_t ref_pk = uint32_t(ref_q[u * 4 + 0]) | (uint32_t(ref_q[u * 4 + 1]) << 8) |
                                  (uint32_t(ref_q[u * 4 + 2]) << 16) | (uint32_t(ref_q[u * 4 + 3]) << 24);
                if (xu_out[size_t(r) * 512u + u] != ref_pk) {
                    std::fprintf(stderr, "FAIL[%s rep=%d r=%d u=%d]: xu=0x%08x ref=0x%08x\n",
                                 tc.name, rep, r, u, xu_out[size_t(r) * 512u + u], ref_pk);
                    return 5;
                }
            }

            // 3c. rl_out (exact 0-ULP!)
            for (int e = 0; e < ne; ++e) {
                uint32_t dr = 0u;
                for (int k = 0; k < 2048; ++k) dr += uint32_t(w_u8[size_t(e) * 2048u + k]) * uint32_t(ref_q[k]);
                int32_t centered = static_cast<int32_t>(dr - ((w_sums[e] + ref_su) << 7) + 2048u * 16384u);
                float ref_rl = float(centered) * ((w_scales[e] * router_scale) * ref_sc);
                float got_rl = rl_out[size_t(r) * size_t(ne) + size_t(e)];
                if (__float_as_uint(got_rl) != __float_as_uint(ref_rl)) {
                    std::fprintf(stderr, "FAIL[%s rep=%d r=%d e=%d]: rl got=%g(0x%08x) ref=%g(0x%08x)\n",
                                 tc.name, rep, r, e, got_rl, __float_as_uint(got_rl), ref_rl, __float_as_uint(ref_rl));
                    return 6;
                }
            }

            // 4. Verify Phase 4 Top-8 + global softmax + post-softmax parity (0-ULP bit-exact!)
            if (!tc.fuse_top8) {
                for (int j = 0; j < 8; ++j) {
                    if (ids_out[size_t(r) * 8u + j] != I32_CANARY ||
                        __float_as_uint(wts_out[size_t(r) * 8u + j]) != __float_as_uint(F32_CANARY)) {
                        std::fprintf(stderr, "FAIL[%s rep=%d r=%d]: fuse_top8=false touched d_ids/d_wts!\n", tc.name, rep, r);
                        return 7;
                    }
                }
            } else {
                int32_t ref_ids[8];
                float ref_wts[8];
                ref_route_top8_row(rl_out + size_t(r) * size_t(ne), ne, tc.parity_rank, ref_ids, ref_wts);
                for (int j = 0; j < 8; ++j) {
                    int32_t gid = ids_out[size_t(r) * 8u + j];
                    float gw = wts_out[size_t(r) * 8u + j];
                    if (gid != ref_ids[j] || __float_as_uint(gw) != __float_as_uint(ref_wts[j])) {
                        std::fprintf(stderr, "FAIL[%s rep=%d r=%d j=%d]: top8 got=(%d, %g/0x%08x) ref=(%d, %g/0x%08x)\n",
                                     tc.name, rep, r, j, gid, gw, __float_as_uint(gw),
                                     ref_ids[j], ref_wts[j], __float_as_uint(ref_wts[j]));
                        return 8;
                    }
                }
                // Extra semantic witnesses on pathological rows
                if ((tc.kind == CaseKind::Ties || tc.kind == CaseKind::NegZero) && tc.parity_rank == -1) {
                    for (int j = 0; j < 8; ++j) {
                        if (ids_out[size_t(r) * 8u + j] != j) {
                            std::fprintf(stderr, "FAIL[%s]: tie-break violated at j=%d got=%d\n", tc.name, j, ids_out[size_t(r) * 8u + j]);
                            return 9;
                        }
                    }
                }
                if (tc.kind == CaseKind::SingleOwn && tc.parity_rank == 1) {
                    int nz = 0;
                    float w_own = 0.0f;
                    for (int j = 0; j < 8; ++j) {
                        if (ids_out[size_t(r) * 8u + j] >= 0) { ++nz; w_own = wts_out[size_t(r) * 8u + j]; }
                    }
                    if (nz != 1 || __float_as_uint(w_own) != __float_as_uint(0.125f)) {
                        std::fprintf(stderr, "FAIL[%s]: POST-softmax parity witness broken! nz=%d w=%g (expected 0.125)\n",
                                     tc.name, nz, w_own);
                        return 10;
                    }
                }
                if (tc.kind == CaseKind::AllPeer && tc.parity_rank == 1) {
                    for (int j = 0; j < 8; ++j) {
                        if (ids_out[size_t(r) * 8u + j] != -1 || __float_as_uint(wts_out[size_t(r) * 8u + j]) != 0u) {
                            std::fprintf(stderr, "FAIL[%s]: AllPeer parity witness not masked!\n", tc.name);
                            return 11;
                        }
                    }
                }
            }
        }
    }
    return 0;
}

int main() {
    SimRuntime rt;
    g_rt = &rt;
    CtaPool256 pool;

    const TestRow table[] = {
        {"R2_bf16_b2_ties_pM1",        true,  2,  2, 256, -1, true,  OrderMode::Forward,     3, CaseKind::Ties},
        {"R2_f32_b2_negzero_pM1",      false, 2,  2,  64, -1, true,  OrderMode::Reverse,     3, CaseKind::NegZero},
        {"R4_bf16_r3_tail_zero_p0",    true,  4,  3, 256,  0, true,  OrderMode::Reverse,     3, CaseKind::ZeroRow},
        {"R4_f32_r4_allneg_p1",        false, 4,  4, 128,  1, true,  OrderMode::Interleaved, 3, CaseKind::AllNegLarge},
        {"R4_bf16_r16_4yblk_p0",       true,  4, 16, 256,  0, true,  OrderMode::Interleaved, 3, CaseKind::Random},
        {"R8_bf16_r5_tail_zero_p0",    true,  8,  5, 256,  0, true,  OrderMode::Reverse,     4, CaseKind::ZeroRow},
        {"R8_f32_r7_tail_uflow_p1",    false, 8,  7,  64,  1, true,  OrderMode::Interleaved, 4, CaseKind::Underflow},
        {"R8_bf16_r8_n64_fallback_pM1",true,  8,  8,  64, -1, true,  OrderMode::Interleaved, 3, CaseKind::Random},
        {"R8_bf16_r8_allpeer_p1",      true,  8,  8, 256,  1, true,  OrderMode::Interleaved, 4, CaseKind::AllPeer},
        {"R8_bf16_r9_tail_rand_p0",    true,  8,  9, 128,  0, true,  OrderMode::Interleaved, 4, CaseKind::Random},
        {"R8_f32_r13_tail_rand_p1",    false, 8, 13, 256,  1, true,  OrderMode::Reverse,     4, CaseKind::Random},
        {"R8_bf16_r16_singleown_p1",   true,  8, 16, 256,  1, true,  OrderMode::Interleaved, 5, CaseKind::SingleOwn},
        {"R8_bf16_r16_negzero_pM1",    true,  8, 16, 256, -1, true,  OrderMode::Interleaved, 5, CaseKind::NegZero},
        {"R8_bf16_r16_unfused_null",   true,  8, 16, 256,  0, false, OrderMode::Interleaved, 2, CaseKind::Random},
    };

    int idx = 0;
    for (const auto& tc : table) {
        int rc = 0;
        if (tc.shgate_bf16) {
            if (tc.R == 2) rc = run_one_case<true, 2>(pool, tc, idx);
            else if (tc.R == 4) rc = run_one_case<true, 4>(pool, tc, idx);
            else rc = run_one_case<true, 8>(pool, tc, idx);
        } else {
            if (tc.R == 2) rc = run_one_case<false, 2>(pool, tc, idx);
            else if (tc.R == 4) rc = run_one_case<false, 4>(pool, tc, idx);
            else rc = run_one_case<false, 8>(pool, tc, idx);
        }
        if (rc != 0) return rc;
        ++idx;
    }
    std::printf("PASS_256T_CASES=%d\n", idx);
    return 0;
}
"""


def build_and_run_live_256t_kernel_probe(hip_src: str) -> Tuple[bool, str]:
    """
    Extract real unmodified device functions + `imma_u8_router_shgate_fast_rN_kernel`
    from `hip_src`, compile with `g++ -std=c++20 -O2 -pthread -D__HIP_DEVICE_COMPILE__=1`,
    and run all 14 live 256-thread CCT cases with canary/Graph-replay/0-ULP checks.
    """
    gxx = shutil.which("g++")
    if not gxx:
        return False, "g++ not found in PATH"
    hip_dev, pp_errs = preprocess_mode(strip_comments(hip_src), MODES["HIP_DEVICE"])
    if pp_errs:
        return False, f"preprocess errors: {pp_errs}"

    needed = (
        "imma_block_sum_f_256_shfl",
        "pack4_u8_from_f4",
        "imma_route_float_to_sortable_u32",
        "imma_route_sortable_u32_to_float",
        "imma_expert_owned_by_rank",
        ROUTER_FAST_KERNEL,
    )
    chunks: List[str] = [LIVE_256T_HARNESS_PRELUDE]
    for fn in needed:
        d = extract_function_def(hip_dev, fn)
        if d is None:
            return False, f"failed to extract `{fn}` from imma_repack.hip"
        hdr, params, body = d
        chunks.append(f"{hdr}({params}) {body}\n")
    chunks.append(LIVE_256T_HARNESS_MAIN)
    cpp_src = "\n".join(chunks)

    with tempfile.TemporaryDirectory(prefix="r11b_256t_") as td:
        src_p, bin_p = Path(td) / "kernel_256t.cpp", Path(td) / "kernel_256t"
        src_p.write_text(cpp_src, encoding="utf-8")
        c_res = subprocess.run(
            [gxx, "-std=c++20", "-O2", "-ffp-contract=off", "-pthread", "-D__HIP_DEVICE_COMPILE__=1", str(src_p), "-o", str(bin_p)],
            capture_output=True,
            text=True,
            timeout=60,
        )
        if c_res.returncode != 0:
            return False, f"g++ compile failed:\n{(c_res.stderr or c_res.stdout)[-1800:]}"
        try:
            r_res = subprocess.run([str(bin_p)], capture_output=True, text=True, timeout=60)
        except subprocess.TimeoutExpired:
            return False, "DEADLOCK/TIMEOUT: 256-thread kernel execution timed out (divergent __syncthreads or __shfl_xor_sync!)"
        if r_res.returncode != 0:
            return False, f"256T runtime FAIL rc={r_res.returncode}: {(r_res.stderr or r_res.stdout)[-1500:]}"
        return True, r_res.stdout.strip()


def seams_cache_contract_oracle(
    rows: int,
    n_used: int,
    n_expert: int,
    has_ids_wts: bool,
    dump: bool,
    fuse_env_on: bool,
    r8_env_on: bool,
    router_fast_on: bool,
    done_cnt_ready: bool,
    lin_layer: int,
    lin_parity: int,
    mc_layer: int,
    mc_parity: int,
    mc_rows: int,
    same_eng: bool,
    cache_valid: bool,
    chunk_reset: bool,
) -> Tuple[bool, bool, Optional[int]]:
    """
    End-to-end table-driven outcome signature for {R1, R2, R3}:
      Returns `(router_ran_fused_top8, moe_card_skips_musa_route, chosen_R_or_None)`.
    """
    lin_eligible = (
        (2 <= rows <= 16)
        and (n_used == 8)
        and (8 <= n_expert <= 256)
        and has_ids_wts
        and (not dump)
    )
    if rows == 1:
        chosen_r: Optional[int] = 1
        out_routed = False
    elif 2 <= rows <= 16:
        if rows == 2:
            chosen_r = 2
        elif router_fast_on and rows >= 5 and r8_env_on:
            chosen_r = 8
        else:
            chosen_r = 4
        grid_y = (rows + chosen_r - 1) // chosen_r
        out_routed = bool(
            lin_eligible
            and router_fast_on
            and fuse_env_on
            and done_cnt_ready
            and (n_expert & 63) == 0
            and grid_y <= 4
        )
    else:
        chosen_r = None
        out_routed = False

    routed_done_layer = lin_layer if out_routed else -1
    routed_parity_rank = lin_parity if out_routed else -2
    if chunk_reset:
        routed_done_layer = -1
        routed_parity_rank = -2

    already_routed = (
        cache_valid
        and same_eng
        and (rows == mc_rows)
        and (routed_done_layer == mc_layer)
        and (routed_parity_rank == mc_parity)
    )
    return (out_routed, already_routed, chosen_r)


# ---------------------------------------------------------------------------
# R5 Live gfx1030 ISA Auditor + Live Header Backward-Compat Compile Probe
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class KernelIsaStats:
    name: str
    vgpr: int
    sgpr: int
    lds: int
    vgpr_spill: int
    priv_bytes: int
    flat_load_x4: int
    ds_swizzle: int
    s_barrier: int
    atomic_add: int
    glc_dlc_loads: int
    fence_before_atomic_ok: bool


def _find_hipcc() -> Optional[Path]:
    p = Path("/opt/rocm/bin/hipcc")
    if p.exists():
        return p
    w = shutil.which("hipcc")
    return Path(w) if w else None


def _hip_include_flags() -> List[str]:
    return [
        f"-I{GM_SRC}",
        f"-I{REPO_ROOT / 'core' / 'include'}",
        f"-I{UPSTREAM_INC / 'include'}",
        f"-I{HIP_COMPAT}",
        f"-I{UPSTREAM_INC / 'src' / 'poly'}",
        f"-I{UPSTREAM_INC / 'src' / 'kernels' / 'cuda'}",
        f"-I{REPO_ROOT / 'features' / 'batch-copy-draft' / 'src'}",
    ]


def compile_header_backward_compat_probe() -> Optional[str]:
    hipcc = _find_hipcc()
    if not hipcc:
        return "hipcc not found"
    probe = r"""
#include "imma_repack.hpp"
#include <cstdint>
#include <type_traits>

void check_all_arities(const herd::grouped_moe::ImmaU8Meta& m, const void* wsg, const float* xn,
                       float* rl, float* sg, void* sc, void* st, herd::grouped_moe::ImmaCompactX* cx,
                       int32_t* ids, float* wts, bool* routed) {
    using herd::grouped_moe::imma_u8_router_and_shgate;
    // Exact 10..16-argument backward-compatible call sites (incl. seams.cpp::lin_pair 12-arg caller!)
    (void)imma_u8_router_and_shgate(m, wsg, true, xn, rl, sg, 2, sc, 65536, st);
    (void)imma_u8_router_and_shgate(m, wsg, true, xn, rl, sg, 2, sc, 65536, st, 1.0f);
    (void)imma_u8_router_and_shgate(m, wsg, true, xn, rl, sg, 2, sc, 65536, st, 1.0f, cx);
    (void)imma_u8_router_and_shgate(m, wsg, true, xn, rl, sg, 8, sc, 65536, st, 1.0f, cx, ids);
    (void)imma_u8_router_and_shgate(m, wsg, true, xn, rl, sg, 8, sc, 65536, st, 1.0f, cx, ids, wts);
    (void)imma_u8_router_and_shgate(m, wsg, true, xn, rl, sg, 8, sc, 65536, st, 1.0f, cx, ids, wts, 0);
    (void)imma_u8_router_and_shgate(m, wsg, false, xn, rl, sg, 16, sc, 65536, st, 1.0f, cx, ids, wts, 1, routed);
    using ExpectedFn = bool(*)(const herd::grouped_moe::ImmaU8Meta&, const void*, bool,
                               const float*, float*, float*, int, void*, size_t, void*,
                               float, herd::grouped_moe::ImmaCompactX*,
                               int32_t*, float*, int, bool*,
                               bool (*)(void*, const herd::grouped_moe::ImmaCompactX&, void*),
                               void*, const void*, bool*, bool,
                               herd::grouped_moe::RocmRouteSlot*, bool*);
    static_assert(std::is_same_v<decltype(&imma_u8_router_and_shgate), ExpectedFn>);
}
"""
    with tempfile.TemporaryDirectory(prefix="r11b_hdr_") as td:
        p = Path(td) / "hdr_probe.cpp"
        p.write_text(probe, encoding="utf-8")
        res = subprocess.run(
            [str(hipcc), "-std=c++20", "-fsyntax-only", "-DSTRATA_USE_HIP", "-D__HIP_PLATFORM_AMD__", *_hip_include_flags(), str(p)],
            capture_output=True,
            text=True,
            timeout=60,
        )
        return None if res.returncode == 0 else (res.stderr or res.stdout)[-1500:]


def compile_repack_gfx1030_isa() -> Tuple[Dict[str, KernelIsaStats], Optional[str]]:
    hipcc = _find_hipcc()
    if not hipcc:
        return {}, "hipcc not found"
    with tempfile.TemporaryDirectory(prefix="r11b_isa_") as td:
        asm_path = Path(td) / "imma_repack.s"
        cmd = [
            str(hipcc), "-O3", "-std=c++20", "--offload-arch=gfx1030",
            "-DSTRATA_USE_HIP", "-D__HIP_PLATFORM_AMD__", "-S", "--cuda-device-only",
            *_hip_include_flags(), str(SRC_REPACK_HIP), "-o", str(asm_path),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
        if res.returncode != 0:
            return {}, f"hipcc failed rc={res.returncode}: {(res.stderr or res.stdout)[-1800:]}"
        asm = asm_path.read_text(encoding="utf-8", errors="replace")

    meta: Dict[str, Tuple[int, int, int, int, int]] = {}
    yaml_m = re.search(r"\.amdgpu_metadata(.*?)\.end_amdgpu_metadata", asm, re.S)
    ksec = yaml_m.group(1) if yaml_m else asm
    for blk in re.split(r"(?=- \.agpr_count:|- \.args:)", ksec):
        nm_m = re.search(r"\.name:\s+(\S+)", blk)
        if not nm_m:
            continue
        gi = lambda k: int(m.group(1)) if (m := re.search(rf"\.{k}:\s+(\d+)", blk)) else 0
        meta[nm_m.group(1)] = (
            gi("vgpr_count"), gi("sgpr_count"), gi("group_segment_fixed_size"),
            gi("vgpr_spill_count"), gi("private_segment_fixed_size"),
        )

    stats: Dict[str, KernelIsaStats] = {}
    for nm, (vgpr, sgpr, lds, vspill, priv) in meta.items():
        if ROUTER_FAST_KERNEL not in nm:
            continue
        pos = asm.find("\n" + nm + ":")
        end = asm.find("\n.Lfunc_end", pos) if pos >= 0 else -1
        if pos < 0 or end <= pos:
            return {}, f"missing assembly body for {nm}"
        body = asm[pos:end]
        m_at = re.search(r"\b(?:global|flat)_atomic_add\b", body)
        pre_at = body[max(0, m_at.start() - 1500) : m_at.start()] if m_at else ""
        fence_ok = bool(
            m_at
            and "s_waitcnt_vscnt" in pre_at
            and "buffer_gl0_inv" in pre_at
            and "buffer_gl1_inv" in pre_at
        )
        stats[nm] = KernelIsaStats(
            name=nm, vgpr=vgpr, sgpr=sgpr, lds=lds, vgpr_spill=vspill, priv_bytes=priv,
            flat_load_x4=len(re.findall(r"\bflat_load_dwordx4\b", body)),
            ds_swizzle=len(re.findall(r"\bds_swizzle_b32\b", body)),
            s_barrier=len(re.findall(r"\bs_barrier\b", body)),
            atomic_add=len(re.findall(r"\b(?:global|flat)_atomic_add\b", body)),
            glc_dlc_loads=len(re.findall(r"\b(?:global|flat)_load_\w+[^\n]*\bglc\b[^\n]*\bdlc\b", body)),
            fence_before_atomic_ok=fence_ok,
        )
    return stats, None


# ---------------------------------------------------------------------------
# R6 Mutant Helpers
# ---------------------------------------------------------------------------
def _drop_top8_row_base(s: str) -> Optional[str]:
    """Mutator supporting both top pointer shift (`d_ids_out += size_t(row_base) * 8u`) and Phase 4 indexing."""
    if re.search(r"d_ids_out\s*\+=\s*size_t\s*\(\s*row_base\s*\)\s*\*\s*8u?", s):
        out = re.sub(r"if\s*\(\s*d_ids_out\s*\)\s*d_ids_out\s*\+=\s*size_t\s*\(\s*row_base\s*\)\s*\*\s*8u?\s*;", "/* dropped ids row_base */", s, count=1)
        out = re.sub(r"if\s*\(\s*d_wts_out\s*\)\s*d_wts_out\s*\+=\s*size_t\s*\(\s*row_base\s*\)\s*\*\s*8u?\s*;", "/* dropped wts row_base */", out, count=1)
        return out if out != s else None
    out, n = re.subn(r"size_t\s*\(\s*row_base\s*\+\s*warp\s*\)\s*\*\s*8u", "size_t(warp) * 8u", s, count=1)
    return out if n == 1 else None


def _sub_once(pattern: str, repl: str, flags: int = 0) -> Callable[[str], Optional[str]]:
    def _apply(s: str) -> Optional[str]:
        out, n = re.subn(pattern, repl, s, count=1, flags=flags)
        return out if n == 1 else None
    return _apply


def run_all_static_audits(hpp: str, hip: str, seams: str) -> List[Finding]:
    return audit_r1_api_and_env(hpp, hip) + audit_r2_kernel_and_dispatch(hip) + audit_r3_seams_wiring(seams)


# ---------------------------------------------------------------------------
# Test Suite
# ---------------------------------------------------------------------------
class TestWaveR11bRouterR8Top8Adversarial(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.hpp = SRC_REPACK_HPP.read_text(encoding="utf-8")
        cls.hip = SRC_REPACK_HIP.read_text(encoding="utf-8")
        cls.seams = SRC_SEAMS.read_text(encoding="utf-8")

    # Subset {R1}: API backward compat (static + live hipcc 10..16-arg compile) + live g++ env probes
    def test_01_r1_api_compat_header_compile_and_failclosed_env_probes(self) -> None:
        findings = audit_r1_api_and_env(self.hpp, self.hip)
        self.assertEqual(findings, [], "\n".join(f"[{f.rule}] {f.file}: {f.detail}" for f in findings))

        hdr_err = compile_header_backward_compat_probe()
        self.assertIsNone(hdr_err, f"Header 10..16-arg backward-compat compile failed:\n{hdr_err}")

        hip_host, pp_errs = preprocess_mode(strip_comments(self.hip), MODES["HIP_CXX_HOST"])
        self.assertEqual(pp_errs, [])

        env_table = [
            (ENV_FUSE_TOP8, [
                ({ENV_FUSE_TOP8: None}, 1, False),
                ({ENV_FUSE_TOP8: ""}, 1, False),
                ({ENV_FUSE_TOP8: "1"}, 1, False),
                ({ENV_FUSE_TOP8: "0"}, 0, False),
                ({ENV_FUSE_TOP8: "2"}, None, True),
                ({ENV_FUSE_TOP8: "-1"}, None, True),
                ({ENV_FUSE_TOP8: "abc"}, None, True),
                ({ENV_FUSE_TOP8: "01"}, None, True),
                ({ENV_FUSE_TOP8: "1 "}, None, True),
            ]),
            (ENV_ROUTER_R8, [
                ({ENV_ROUTER_R8: None}, 1, False),
                ({ENV_ROUTER_R8: ""}, 1, False),
                ({ENV_ROUTER_R8: "1"}, 1, False),
                ({ENV_ROUTER_R8: "0"}, 0, False),
                ({ENV_ROUTER_R8: "2"}, None, True),
                ({ENV_ROUTER_R8: "-1"}, None, True),
                ({ENV_ROUTER_R8: "abc"}, None, True),
                ({ENV_ROUTER_R8: "01"}, None, True),
                ({ENV_ROUTER_R8: "true"}, None, True),
            ]),
        ]
        for ename, cases in env_table:
            with self.subTest(env=ename):
                sn = extract_env_parser_snippet(hip_host, ename)
                self.assertIsNotNone(sn, f"cannot extract env parser for {ename}")
                errs = run_live_env_matrix_probe(ename, sn[1], cases)
                self.assertEqual(errs, [], "\n".join(errs))

    # Subset {R2}: R=8 1-barrier quant + Last-CTA 8-Wave32 Top-8 & post-softmax parity + capture/MUSA hygiene
    def test_02_r2_kernel_r8_and_last_cta_top8_parity_contract(self) -> None:
        findings = audit_r2_kernel_and_dispatch(self.hip)
        self.assertEqual(findings, [], "\n".join(f"[{f.rule}] {f.file}: {f.detail}" for f in findings))

    # Subset {R3}: seams.cpp anti-stale MoePreQuantXn & moe_card fail-closed wiring
    def test_03_r3_seams_stale_guard_and_wiring(self) -> None:
        findings = audit_r3_seams_wiring(self.seams)
        self.assertEqual(findings, [], "\n".join(f"[{f.rule}] {f.file}: {f.detail}" for f in findings))

    # Subset {R1, R2, R3, R4}: Live 256-thread C++20 execution of verbatim `imma_repack.hip` kernel
    # across 14 CCT rows + 15-row seams/host anti-stale outcome signature table
    def test_04_r4_live_256t_kernel_exec_and_cct_matrix(self) -> None:
        ok, msg = build_and_run_live_256t_kernel_probe(self.hip)
        self.assertTrue(ok, f"Live 256-thread kernel execution failed:\n{msg}")
        self.assertIn("PASS_256T_CASES=14", msg)

        # Table-driven seams.cpp + host dispatch + anti-stale cache outcome signature matrix
        # Row -> expected `(router_ran_fused_top8, moe_card_skips_musa_route, chosen_R)`
        cache_table = [
            ("happy_b8r16_tp2_r0",
             dict(rows=16, n_used=8, n_expert=256, has_ids_wts=True, dump=False, fuse_env_on=True, r8_env_on=True,
                  router_fast_on=True, done_cnt_ready=True, lin_layer=5, lin_parity=0, mc_layer=5, mc_parity=0,
                  mc_rows=16, same_eng=True, cache_valid=True, chunk_reset=False),
             (True, True, 8)),
            ("happy_b8r16_r8_off_falls_r4",
             dict(rows=16, n_used=8, n_expert=256, has_ids_wts=True, dump=False, fuse_env_on=True, r8_env_on=False,
                  router_fast_on=True, done_cnt_ready=True, lin_layer=5, lin_parity=1, mc_layer=5, mc_parity=1,
                  mc_rows=16, same_eng=True, cache_valid=True, chunk_reset=False),
             (True, True, 4)),
            ("happy_b2_r2_single_card",
             dict(rows=2, n_used=8, n_expert=256, has_ids_wts=True, dump=False, fuse_env_on=True, r8_env_on=True,
                  router_fast_on=True, done_cnt_ready=True, lin_layer=0, lin_parity=-1, mc_layer=0, mc_parity=-1,
                  mc_rows=2, same_eng=True, cache_valid=True, chunk_reset=False),
             (True, True, 2)),
            ("r1_never_fuses_top8",
             dict(rows=1, n_used=8, n_expert=256, has_ids_wts=True, dump=False, fuse_env_on=True, r8_env_on=True,
                  router_fast_on=True, done_cnt_ready=True, lin_layer=0, lin_parity=-1, mc_layer=0, mc_parity=-1,
                  mc_rows=1, same_eng=True, cache_valid=True, chunk_reset=False),
             (False, False, 1)),
            ("rows17_oob_failclosed",
             dict(rows=17, n_used=8, n_expert=256, has_ids_wts=True, dump=False, fuse_env_on=True, r8_env_on=True,
                  router_fast_on=True, done_cnt_ready=True, lin_layer=0, lin_parity=0, mc_layer=0, mc_parity=0,
                  mc_rows=17, same_eng=True, cache_valid=True, chunk_reset=False),
             (False, False, None)),
            ("fuse_env_off_no_skip",
             dict(rows=16, n_used=8, n_expert=256, has_ids_wts=True, dump=False, fuse_env_on=False, r8_env_on=True,
                  router_fast_on=True, done_cnt_ready=True, lin_layer=5, lin_parity=0, mc_layer=5, mc_parity=0,
                  mc_rows=16, same_eng=True, cache_valid=True, chunk_reset=False),
             (False, False, 8)),
            ("router_fast_off_no_fuse",
             dict(rows=16, n_used=8, n_expert=256, has_ids_wts=True, dump=False, fuse_env_on=True, r8_env_on=True,
                  router_fast_on=False, done_cnt_ready=True, lin_layer=5, lin_parity=0, mc_layer=5, mc_parity=0,
                  mc_rows=16, same_eng=True, cache_valid=True, chunk_reset=False),
             (False, False, 4)),
            ("capture_without_prealloc_failclosed",
             dict(rows=16, n_used=8, n_expert=256, has_ids_wts=True, dump=False, fuse_env_on=True, r8_env_on=True,
                  router_fast_on=True, done_cnt_ready=False, lin_layer=5, lin_parity=0, mc_layer=5, mc_parity=0,
                  mc_rows=16, same_eng=True, cache_valid=True, chunk_reset=False),
             (False, False, 8)),
            ("dump_mode_disables_fusion",
             dict(rows=16, n_used=8, n_expert=256, has_ids_wts=True, dump=True, fuse_env_on=True, r8_env_on=True,
                  router_fast_on=True, done_cnt_ready=True, lin_layer=5, lin_parity=-1, mc_layer=5, mc_parity=-1,
                  mc_rows=16, same_eng=True, cache_valid=True, chunk_reset=False),
             (False, False, 8)),
            ("stale_wrong_layer",
             dict(rows=16, n_used=8, n_expert=256, has_ids_wts=True, dump=False, fuse_env_on=True, r8_env_on=True,
                  router_fast_on=True, done_cnt_ready=True, lin_layer=5, lin_parity=0, mc_layer=6, mc_parity=0,
                  mc_rows=16, same_eng=True, cache_valid=True, chunk_reset=False),
             (True, False, 8)),
            ("stale_wrong_parity_rank",
             dict(rows=16, n_used=8, n_expert=256, has_ids_wts=True, dump=False, fuse_env_on=True, r8_env_on=True,
                  router_fast_on=True, done_cnt_ready=True, lin_layer=5, lin_parity=0, mc_layer=5, mc_parity=1,
                  mc_rows=16, same_eng=True, cache_valid=True, chunk_reset=False),
             (True, False, 8)),
            ("stale_wrong_rows",
             dict(rows=16, n_used=8, n_expert=256, has_ids_wts=True, dump=False, fuse_env_on=True, r8_env_on=True,
                  router_fast_on=True, done_cnt_ready=True, lin_layer=5, lin_parity=0, mc_layer=5, mc_parity=0,
                  mc_rows=8, same_eng=True, cache_valid=True, chunk_reset=False),
             (True, False, 8)),
            ("stale_wrong_engine",
             dict(rows=16, n_used=8, n_expert=256, has_ids_wts=True, dump=False, fuse_env_on=True, r8_env_on=True,
                  router_fast_on=True, done_cnt_ready=True, lin_layer=5, lin_parity=0, mc_layer=5, mc_parity=0,
                  mc_rows=16, same_eng=False, cache_valid=True, chunk_reset=False),
             (True, False, 8)),
            ("stale_cache_invalidated",
             dict(rows=16, n_used=8, n_expert=256, has_ids_wts=True, dump=False, fuse_env_on=True, r8_env_on=True,
                  router_fast_on=True, done_cnt_ready=True, lin_layer=5, lin_parity=0, mc_layer=5, mc_parity=0,
                  mc_rows=16, same_eng=True, cache_valid=False, chunk_reset=False),
             (True, False, 8)),
            ("stale_chunk_reset",
             dict(rows=16, n_used=8, n_expert=256, has_ids_wts=True, dump=False, fuse_env_on=True, r8_env_on=True,
                  router_fast_on=True, done_cnt_ready=True, lin_layer=5, lin_parity=0, mc_layer=5, mc_parity=0,
                  mc_rows=16, same_eng=True, cache_valid=True, chunk_reset=True),
             (True, False, 8)),
        ]
        for label, kw, expected in cache_table:
            with self.subTest(cache_case=label):
                self.assertEqual(seams_cache_contract_oracle(**kw), expected)

    # Subset {R5}: Live gfx1030 ISA gates on all 6 fast_rN_kernel<{true,false},{2,4,8}> instantiations
    def test_05_r5_live_gfx1030_isa_gates(self) -> None:
        stats, err = compile_repack_gfx1030_isa()
        self.assertIsNone(err, f"gfx1030 hipcc compile failed: {err}")

        # Verify all 6 instantiations exist: {BF16=true,false} x {R=2,4,8}
        by_key: Dict[Tuple[int, int], KernelIsaStats] = {}
        for nm, st in stats.items():
            m = re.search(r"fast_rN_kernelILb([01])ELi([248])E", nm)
            if m:
                by_key[(int(m.group(1)), int(m.group(2)))] = st
        for bf16 in (0, 1):
            for r_val in (2, 4, 8):
                self.assertIn((bf16, r_val), by_key, f"Missing gfx1030 ISA for SHGATE_BF16={bf16}, R={r_val}")

        isa_errs: List[str] = []
        for (bf16, r_val), st in sorted(by_key.items()):
            tag = f"BF16={bf16},R={r_val}"
            if st.vgpr > 64:
                isa_errs.append(f"{tag}: vgpr={st.vgpr} > 64")
            if st.vgpr_spill != 0 or st.priv_bytes != 0:
                isa_errs.append(f"{tag}: spill={st.vgpr_spill}, priv={st.priv_bytes} (must be 0)")
            if st.lds > 16640:
                isa_errs.append(f"{tag}: lds={st.lds} > 16640")
            if st.flat_load_x4 != 0:
                isa_errs.append(f"{tag}: flat_load_dwordx4={st.flat_load_x4} != 0")
            if st.ds_swizzle < 10:
                isa_errs.append(f"{tag}: ds_swizzle_b32={st.ds_swizzle} < 10")
            if st.atomic_add < 1:
                isa_errs.append(f"{tag}: missing global_atomic_add")
            if st.glc_dlc_loads < 1:
                isa_errs.append(f"{tag}: missing `glc dlc` coherent L2 loads for volatile rl_out")
            if not st.fence_before_atomic_ok:
                isa_errs.append(f"{tag}: missing s_waitcnt_vscnt + buffer_gl0_inv + buffer_gl1_inv before atomic_add")

        # Hard ISA proof that R=8 eliminates 1 cross-warp quant barrier compared to R=4!
        for bf16 in (0, 1):
            b4 = by_key[(bf16, 4)].s_barrier
            b8 = by_key[(bf16, 8)].s_barrier
            if not (b8 < b4):
                isa_errs.append(f"BF16={bf16}: R=8 s_barrier={b8} not strictly less than R=4 s_barrier={b4}")

        self.assertEqual(isa_errs, [], "gfx1030 ISA violations:\n" + "\n".join(isa_errs))

    # Subset {R6}: 18 Adversarial Mutants (14 static contract + 4 live 256T runtime kills)
    def test_06_r6_adversarial_18_mutant_kill_matrix(self) -> None:
        base = run_all_static_audits(self.hpp, self.hip, self.seams)
        self.assertEqual(base, [], "Baseline must be clean:\n" + "\n".join(f"[{f.rule}] {f.file}: {f.detail}" for f in base))

        static_mutants: List[Tuple[str, str, Callable[[str], Optional[str]], str]] = [
            ("M01_DROP_HPP_DEFAULT_ARGS", "hpp",
             _sub_once(r"(bool\s*\*\s*out_routed)\s*=\s*nullptr", r"\1"),
             "R1_HPP_NEW_PARAM_DEFAULT"),
            ("M02_DROP_OUT_ROUTED_RESET", "hip",
             _sub_once(r"if\s*\(\s*out_routed\s*\)\s*\*out_routed\s*=\s*false\s*;", "/* dropped */"),
             "R1_OUT_ROUTED_FAILCLOSED_INIT"),
            ("M03_SILENT_ENV_FUSE_TOP8", "hip",
             _sub_once(r'(HERD_ROCM_ROUTER_FUSE_TOP8[\s\S]{0,600}?)std::abort\s*\(\s*\)\s*;', r"\1return true;"),
             "R1_ENV_NOT_FAILCLOSED"),
            ("M04_SILENT_ENV_R8", "hip",
             _sub_once(r'(HERD_ROCM_ROUTER_R8[\s\S]{0,600}?)std::abort\s*\(\s*\)\s*;', r"\1return true;"),
             "R1_ENV_NOT_FAILCLOSED"),
            ("M05_R8_TWO_BARRIER_QUANT", "hip",
             _sub_once(r"((?:s_xsu\[q_row\]\s*=\s*lsum\s*;\s*\}|xsu0\s*=\s*lsum\s*;)\s*)(__syncthreads\s*\(\s*\)\s*;)", r"\1__syncthreads(); \2"),
             "R2_R8_QUANT_BARRIER_COUNT"),
            ("M06_DROP_THREADFENCE", "hip",
             _sub_once(r"(imma_u8_router_shgate_fast_rN_kernel[\s\S]*?rl_out\s*\[[^\]]+\]\s*=[\s\S]*?)__threadfence\s*\(\s*\)\s*;", r"\1/* dropped */"),
             "R2_PRE_ATOMIC_THREADFENCE_MISSING"),
            ("M07_DROP_VOLATILE_RL_READ", "hip",
             _sub_once(r"(imma_u8_router_shgate_fast_rN_kernel[\s\S]*?atomicAdd[\s\S]*?)\bvolatile\s+float\b", r"\1float"),
             "R2_LAST_CTA_VOLATILE_RL_READ"),
            ("M08_DROP_DONE_CNT_RESET", "hip",
             _sub_once(r"(imma_u8_router_shgate_fast_rN_kernel[\s\S]*?atomicAdd[\s\S]*?)d_done_cnt\s*\[\s*blockIdx\.y\s*\]\s*=\s*0u?\s*;", r"\1/* dropped */"),
             "R2_DONE_CNT_RESET_MISSING"),
            ("M09_SCALAR_DONE_CNT_NO_BY", "hip",
             _sub_once(r"(imma_u8_router_shgate_fast_rN_kernel[\s\S]*?atomicAdd\s*\(\s*&?\s*d_done_cnt)\s*\[\s*blockIdx\.y\s*\]", r"\1[0]"),
             "R2_LAST_CTA_PER_BY_COUNTER"),
            ("M10_PRE_SOFTMAX_PARITY", "hip",
             _sub_once(r"(imma_u8_router_shgate_fast_rN_kernel[\s\S]*?atomicAdd[\s\S]*?)(expf\s*\()", r"\1if (parity_rank >= 0) {} \2"),
             "R2_PARITY_BEFORE_SOFTMAX"),
            ("M11_DROP_ROW_BASE_OUT_OFF", "hip",
             _drop_top8_row_base,
             "R2_TOP8_ROW_BASE_OFFSET"),
            ("M12_DROP_CAPTURE_GUARD", "hip",
             _sub_once(r"(imma_router_top8_done_cnt[\s\S]{0,400}?)cudaStreamIsCapturing\s*\([^)]*\)", r"\1(false)"),
             "R2_DONE_CNT_CAPTURE_GUARD"),
            ("M13_WRONG_SEAMS_PARITY_SENTINEL", "seams",
             _sub_once(r"(int\s+routed_parity_rank\s*=\s*)-2(\s*;)", r"\1-1\2"),
             "R3_STRUCT_ROUTED_PARITY_SENTINEL"),
            ("M14_DROP_SEAMS_PARITY_CHECK", "seams",
             _sub_once(r"&&\s*g_moe_xn_cache\.routed_parity_rank\s*==\s*parity_rank_mc", ""),
             "R3_MOE_CARD_STALE_GUARD_INCOMPLETE"),
        ]
        for mid, target, mutator, expected_rule in static_mutants:
            with self.subTest(mutant=mid):
                h, c, sm = self.hpp, self.hip, self.seams
                if target == "hpp":
                    h = mutator(h)
                    self.assertIsNotNone(h, f"{mid}: mutator did not match")
                elif target == "hip":
                    c = mutator(c)
                    self.assertIsNotNone(c, f"{mid}: mutator did not match")
                else:
                    sm = mutator(sm)
                    self.assertIsNotNone(sm, f"{mid}: mutator did not match")
                rules = {f.rule for f in run_all_static_audits(h, c, sm)}
                self.assertIn(expected_rule, rules, f"{mid} SURVIVED! got {sorted(rules)}")

        # Live 256-thread runtime mutant kills (prove the live C++20 executor catches silent runtime corruption!)
        runtime_mutants: List[Tuple[str, Callable[[str], Optional[str]], str]] = [
            ("M15_LIVE_256T_DROP_DONE_CNT_RESET",
             _sub_once(r"(imma_u8_router_shgate_fast_rN_kernel[\s\S]*?atomicAdd[\s\S]*?)d_done_cnt\s*\[\s*blockIdx\.y\s*\]\s*=\s*0u?\s*;", r"\1/* no reset */"),
             "d_done_cnt"),
            ("M16_LIVE_256T_DROP_ROW_BASE_WRITEBACK",
             _drop_top8_row_base,
             "top8 got="),
            ("M17_LIVE_256T_PRE_SOFTMAX_PARITY",
             _sub_once(
                 r"(imma_u8_router_shgate_fast_rN_kernel[\s\S]*?atomicAdd[\s\S]*?)if\s*\(\s*id\s*<\s*n_expert\s*\)",
                 r"\1if (id < n_expert && (parity_rank < 0 || ((id & 1) == parity_rank)))",
             ),
             "top8 got="),
            ("M18_LIVE_256T_SCALAR_DONE_CNT",
             lambda s: (
                 lambda t: re.sub(
                     r"(imma_u8_router_shgate_fast_rN_kernel[\s\S]*?atomicAdd[\s\S]*?)d_done_cnt\s*\[\s*blockIdx\.y\s*\]\s*=\s*0u?\s*;",
                     r"\1d_done_cnt[0] = 0u;",
                     t,
                     count=1,
                 )
             )(
                 re.sub(
                     r"(imma_u8_router_shgate_fast_rN_kernel[\s\S]*?atomicAdd\s*\(\s*&?\s*d_done_cnt)\s*\[\s*blockIdx\.y\s*\]",
                     r"\1[0]",
                     s,
                     count=1,
                 )
             )
             if re.search(r"atomicAdd\s*\(\s*&?\s*d_done_cnt\s*\[\s*blockIdx\.y\s*\]", s)
             else None,
             "top8 got="),
        ]
        for mid, mutator, expected_diag in runtime_mutants:
            with self.subTest(mutant=mid):
                mut_hip = mutator(self.hip)
                self.assertIsNotNone(mut_hip, f"{mid}: mutator did not match")
                ok, msg = build_and_run_live_256t_kernel_probe(mut_hip)
                self.assertFalse(ok, f"{mid} SURVIVED live 256T kernel execution!")
                self.assertIn(expected_diag, msg, f"{mid} failed with unexpected diagnostic:\n{msg}")


if __name__ == "__main__":
    unittest.main()
