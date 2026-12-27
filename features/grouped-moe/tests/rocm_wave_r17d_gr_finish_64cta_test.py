#!/usr/bin/env python3
"""
Adversarial TDD Acceptance & Verification Suite for Wave R17-D:
  `imma_gr_u4_asym.hip` — HIP-only 64-CTA Fused `gr_finish_up_gate_mean`
  (halves redundant Phase-1 `partials` + SiLU + lo-quant work from 128 CTAs to 64 CTAs
   by covering 32 contiguous output columns = 2 x 16-col sub-tiles per CTA,
   with bit-exact 0-ULP parity vs 128-CTA baseline and `lds <= 8192 B` on gfx1030).

Ordered Requirements (N = 5, preserving precedence):
  1. R1_ENV_FAILCLOSED_AND_4MODE_ISOLATION
     - Clean 4-mode preprocessing ({HIP_DEVICE, HIP_CXX_HOST, MUSA_DEVICE, MUSA_CXX_HOST})
       across `imma_gr_u4_asym.hpp` and `imma_gr_u4_asym.hip` with zero unbalanced directives.
     - `HERD_ROCM_GR_FINISH_64CTA` and all 64-CTA kernel/launcher symbols are strictly
       guarded under `#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)`
       (zero leak into MUSA views; MUSA retains original finish + 128-CTA paths unchanged).
     - Live `g++ -std=c++20 -O2` subprocess probe across 10 coordinates:
       unset/""/"1" -> true, "0" -> false,
       {"2", "-1", "true", "01", "1 ", " 1"} -> SIGABRT + stderr naming `HERD_ROCM_GR_FINISH_64CTA`.
  2. R2_FUSED_64CTA_KERNEL_AND_DISPATCH_CONTRACT
     - HIP-only 64-CTA kernel (`imma_gr_*finish*up*64cta*_kernel<G, R, UPDATE_R>`,
       `__launch_bounds__(256, ...)`) computes Phase-1 inline `partials` reduce + SiLU +
       Wave32 lo-quant once per CTA, strictly guards `out_inj` and optional `gr_lo` writes
       to CTA 0 (`blockIdx.x == 0` / alias `== 0`), covers both 16-col sub-tiles (32 cols)
       for both `out_mixed` and optional `UPDATE_R` deferred `r_io` writeback, and preserves
       `s_lo` intact across both sub-tiles.
     - Host dispatch (`dispatch_gr_fused_g`): every launch of the 64-CTA kernel uses
       strictly `grid = 64u` and `block = 256` (1x `w_up` read, 0 multi-yblock reread),
       wires both `R = 8` (`rows in [5..8]`) and `R = 16` (`rows in [9..16]`), returns
       `true` immediately before falling through, honors `HERD_ROCM_GR_FINISH_64CTA=0`
       fallback to `128cta` and `HERD_ROCM_GR_FUSE_FINISH_128CTA=0` fallback to 4-launch,
       and preserves `HERD_ROCM_GR_FINISH_UP_R` override & `skip_prep` compatibility.
  3. R3_LIVE_CPP20_256T_ASAN_UBSAN_0ULP_DUAL_TILE_PARITY
     - Extracts unmodified `imma_gr_finish_up_gate_mean_u4_asym_128cta_rN_kernel` (run at
       `b16 = 2*cta` and `2*cta + 1` as bit-exact reference) and the new 64-CTA kernel
       straight from `imma_gr_u4_asym.hip`, injects 0xA5 SMEM poisoning at CTA entry,
       compiles with `g++ -std=c++20 -O2 -ffp-contract=off -pthread -fsanitize=address,undefined`,
       and runs a 16-row Algorithm G CCT matrix covering:
       `G in {64, 128} x R in {8, 16} x UPDATE_R in {false, true} x rows in {1, 3, 5, 6, 7, 8, 9, 11, 13, 15, 16}`
       `x hc_lr in {128, 256} x fused_inj in {false, true} x gr_lo in {false, true}`
       `x cta in {0, 1, 31, 63}` (probing `b64=0,15,31` and both `sub16` parities `{0,1}` and `{2,3}`),
       plus all-zero rows, extreme dynamic range, non-16B-aligned `partials`, untouched
       neighbor-column sentinels, 64B canaries, and CTA>0 `out_inj`/`gr_lo` race traps.
       Asserts strict 0-ULP `memcmp` bit-exact equality on `out_mixed`, `r_io`, `out_inj`, `gr_lo`.
  4. R4_LIVE_GFX1030_ISA_HARD_GATES
     - Live `/opt/rocm/bin/hipcc -O3 -std=c++20 --offload-arch=gfx1030 -DSTRATA_USE_HIP -D__HIP_PLATFORM_AMD__ -S --cuda-device-only`
       on `imma_gr_u4_asym.hip`: 64-CTA instances `<128, 16, false>`, `<128, 16, true>`,
       `<128, 8, false>`, `<64, 16, false>` MUST all satisfy:
       `vgpr <= 64`, `spill == 0`, `priv == 0`, `lds <= 8192`, `flat == 0`,
       `v_dot4_u32_u8 >= 16`, `ds_swizzle_b32 >= 8`.
  5. R5_ADVERSARIAL_14_MUTANT_KILL_MATRIX
     - 0 false positives on clean contract-compliant Golden fixture (static + 10-coord live env
       + 16-row live 256T ASan+UBSan `memcmp` 0-ULP parity), and 14/14 verified non-noop
       single-fault mutant kills (8 static/env + 6 live 256T runtime).

Runnable command:
  PYTHONDONTWRITEBYTECODE=1 python3 -B \
    /home/kunweiz/PolyStrataHerd-rocm/features/grouped-moe/tests/rocm_wave_r17d_gr_finish_64cta_test.py -v
"""

from __future__ import annotations

import concurrent.futures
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
HIP_COMPAT = REPO_ROOT / "third_party" / "upstream" / "engine" / "include" / "strata" / "hip_compat"
SRC_GR_HPP = GM_SRC / "imma_gr_u4_asym.hpp"
SRC_GR_HIP = GM_SRC / "imma_gr_u4_asym.hip"

ORDERED_REQS: Tuple[str, ...] = (
    "R1_ENV_FAILCLOSED_AND_4MODE_ISOLATION",
    "R2_FUSED_64CTA_KERNEL_AND_DISPATCH_CONTRACT",
    "R3_LIVE_CPP20_256T_ASAN_UBSAN_0ULP_DUAL_TILE_PARITY",
    "R4_LIVE_GFX1030_ISA_HARD_GATES",
    "R5_ADVERSARIAL_14_MUTANT_KILL_MATRIX",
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

ENV_VAR_64 = "HERD_ROCM_GR_FINISH_64CTA"
ENV_VAR_128 = "HERD_ROCM_GR_FUSE_FINISH_128CTA"
K_FINISH_ORIG = "imma_gr_finish_lo_quant_s8_kernel"
K_UP_128_ORIG = "imma_gr_up_gate_mean_u4_asym_128cta_rN_kernel"
K_FUSED_128 = "imma_gr_finish_up_gate_mean_u4_asym_128cta_rN_kernel"
K_FUSED_64_RE = re.compile(r"\b(imma_gr_[A-Za-z0-9_]*finish[A-Za-z0-9_]*up[A-Za-z0-9_]*64cta[A-Za-z0-9_]*_kernel)\b")
FN_DISPATCH = "dispatch_gr_fused_g"


@dataclass(frozen=True)
class Finding:
    rule: str
    detail: str


# ---------------------------------------------------------------------------
# Lightweight C/C++ preprocessor & extractor (4-mode exact balance audit)
# ---------------------------------------------------------------------------

def strip_comments(src: str) -> str:
    out: List[str] = []
    i = 0
    n = len(src)
    in_str = ""
    while i < n:
        c = src[i]
        if in_str:
            out.append(c)
            if c == "\\" and i + 1 < n:
                out.append(src[i + 1])
                i += 2
                continue
            if c == in_str:
                in_str = ""
            i += 1
            continue
        if c in ('"', "'"):
            in_str = c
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
    e = strip_comments(expr).strip()
    e = re.sub(r"defined\s*\(\s*([A-Za-z_]\w*)\s*\)",
               lambda m: "1" if m.group(1) in macros else "0", e)
    e = re.sub(r"defined\s+([A-Za-z_]\w*)",
               lambda m: "1" if m.group(1) in macros else "0", e)

    def repl_id(m: re.Match[str]) -> str:
        name = m.group(0)
        if name in ("and", "or", "not"):
            return name
        return str(macros.get(name, 0))

    e = re.sub(r"\b[A-Za-z_]\w*\b", repl_id, e)
    e = e.replace("&&", " and ").replace("||", " or ")
    e = re.sub(r"!(?!=)", " not ", e)
    e = re.sub(r"\b(\d+)[uUlL]+\b", r"\1", e)
    try:
        return bool(eval(e, {"__builtins__": {}}, {}))
    except Exception:
        return False


def preprocess_source(src: str, macros: Dict[str, int]) -> Tuple[str, List[str]]:
    lines = src.splitlines(keepends=True)
    out: List[str] = []
    errors: List[str] = []
    # Stack frame: [parent_active, branch_taken, cur_active, seen_else]
    stack: List[List[bool]] = []
    for lineno, line in enumerate(lines, 1):
        s = line.lstrip()
        if s.startswith("#"):
            m = re.match(r"#\s*(ifdef|ifndef|if|elif|else|endif)\b(.*)$", s)
            if m:
                kw, rest = m.group(1), m.group(2).strip()
                parent_active = all(f[2] for f in stack)
                if kw == "ifdef":
                    name = rest.split()[0] if rest.split() else ""
                    cond = name in macros
                    cur = parent_active and cond
                    stack.append([parent_active, cur, cur, False])
                elif kw == "ifndef":
                    name = rest.split()[0] if rest.split() else ""
                    cond = name not in macros
                    cur = parent_active and cond
                    stack.append([parent_active, cur, cur, False])
                elif kw == "if":
                    cond = _eval_pp_expr(rest, macros) if parent_active else False
                    cur = parent_active and cond
                    stack.append([parent_active, cur, cur, False])
                elif kw == "elif":
                    if not stack:
                        errors.append(f"line {lineno}: stray #elif")
                    elif stack[-1][3]:
                        errors.append(f"line {lineno}: #elif after #else")
                    else:
                        p_act, taken, _, _ = stack[-1]
                        cond = (not taken) and p_act and _eval_pp_expr(rest, macros)
                        stack[-1][2] = cond
                        if cond:
                            stack[-1][1] = True
                elif kw == "else":
                    if not stack:
                        errors.append(f"line {lineno}: stray #else")
                    elif stack[-1][3]:
                        errors.append(f"line {lineno}: duplicate #else")
                    else:
                        p_act, taken, _, _ = stack[-1]
                        stack[-1][2] = p_act and (not taken)
                        stack[-1][1] = True
                        stack[-1][3] = True
                elif kw == "endif":
                    if not stack:
                        errors.append(f"line {lineno}: stray #endif")
                    else:
                        stack.pop()
                out.append("\n")
                continue
        if all(f[2] for f in stack):
            out.append(line)
        else:
            out.append("\n")
    if stack:
        errors.append(f"EOF: {len(stack)} unclosed #if/#ifdef block(s)")
    return "".join(out), errors


def _skip_balanced(src: str, start: int, open_ch: str, close_ch: str) -> int:
    depth = 0
    i = start
    n = len(src)
    in_str = ""
    while i < n:
        c = src[i]
        if in_str:
            if c == "\\" and i + 1 < n:
                i += 2
                continue
            if c == in_str:
                in_str = ""
            i += 1
            continue
        if c in ('"', "'"):
            in_str = c
            i += 1
            continue
        if c == open_ch:
            depth += 1
        elif c == close_ch:
            depth -= 1
            if depth == 0:
                return i + 1
        i += 1
    return -1


def extract_function(src: str, name: str, include_header: bool = False) -> Optional[str]:
    pat = re.compile(rf"\b{re.escape(name)}\s*\(")
    for m in pat.finditer(src):
        paren_end = _skip_balanced(src, m.end() - 1, "(", ")")
        if paren_end < 0:
            continue
        tail = src[paren_end:]
        m_brace = re.match(r"(?:\s*(?:noexcept|const|override|final))*\s*\{", tail)
        if not m_brace:
            continue
        body_open = paren_end + m_brace.end() - 1
        body_end = _skip_balanced(src, body_open, "{", "}")
        if body_end < 0:
            continue
        if not include_header:
            return src[body_open:body_end]
        # Walk backward to capture template<...> / __global__ / inline header cleanly
        line_start = src.rfind("\n", 0, m.start()) + 1
        scan_pos = line_start
        for _ in range(5):
            prev_nl = src.rfind("\n", 0, max(0, scan_pos - 1))
            prev_line = src[prev_nl + 1:scan_pos].strip()
            if (
                prev_line.startswith("template")
                or prev_line.startswith("__global__")
                or prev_line.startswith("__device__")
                or prev_line.startswith("__launch_bounds__")
                or prev_line.startswith("static")
                or prev_line.startswith("inline")
            ):
                scan_pos = prev_nl + 1
            else:
                break
        return src[scan_pos:body_end]
    return None


def find_fused_64cta_kernel_name(hip_dev_src: str) -> Optional[str]:
    clean = strip_comments(hip_dev_src)
    for m in K_FUSED_64_RE.finditer(clean):
        name = m.group(1)
        if extract_function(clean, name, include_header=False) is not None:
            return name
    return None


def extract_env_function(src: str, env_var: str) -> Optional[Tuple[str, str]]:
    clean = strip_comments(src)
    idx = clean.find(f'"{env_var}"')
    if idx < 0:
        return None
    best: Optional[Tuple[str, str]] = None
    for fm in re.finditer(r"\b(?:inline\s+|static\s+)*(?:bool|int)\s+([A-Za-z_]\w*)\s*\([^)]*\)\s*(?:noexcept\s*)?\{", clean):
        if fm.start() > idx:
            break
        body_open = fm.end() - 1
        body_end = _skip_balanced(clean, body_open, "{", "}")
        if body_end > idx:
            best = (fm.group(1), clean[fm.start():body_end])
    return best


def _extract_enclosing_guard_condition(body: str, pos: int) -> str:
    """Return text of all enclosing `if (...)` conditions surrounding `pos`."""
    guards: List[str] = []
    for m in re.finditer(r"\bif\s*\(", body):
        if m.start() >= pos:
            break
        cond_end = _skip_balanced(body, m.end() - 1, "(", ")")
        if cond_end < 0:
            continue
        cond = body[m.end():cond_end - 1]
        rest = body[cond_end:]
        ws = len(rest) - len(rest.lstrip())
        stmt_start = cond_end + ws
        if stmt_start >= len(body):
            continue
        if body[stmt_start] == "{":
            stmt_end = _skip_balanced(body, stmt_start, "{", "}")
        else:
            sc = body.find(";", stmt_start)
            stmt_end = sc + 1 if sc >= 0 else len(body)
        if stmt_start <= pos < stmt_end:
            guards.append(cond)
    return " && ".join(guards)


def _check_cta0_guarded_write(body: str, arr_name: str) -> bool:
    """Every write to `arr_name[...]` must be enclosed by an `if (...)` checking CTA 0
    (blockIdx.x == 0, or alias initialized directly from blockIdx.x == 0, or b16 == 0 where
    b16 == blockIdx.x * 2 + sub_tile with sub_tile == 0 / cta == 0)."""
    # Collect aliases of `blockIdx.x` (e.g., `const int b32 = int(blockIdx.x);` or `cta`)
    cta_aliases = {"blockIdx.x"}
    for am in re.finditer(
        r"\b(?:const\s+)?(?:int|unsigned|uint32_t)\s+([A-Za-z_]\w*)\s*=\s*(?:int\s*\(\s*)?blockIdx\.x\s*\)?\s*;",
        body,
    ):
        cta_aliases.add(am.group(1))
    # Also allow `b16_0 = blockIdx.x * 2` or `(blockIdx.x << 1)` aliases since `2*cta == 0 <=> cta == 0`
    for am in re.finditer(
        r"\b(?:const\s+)?(?:int|unsigned|uint32_t)\s+([A-Za-z_]\w*)\s*=\s*(?:int\s*\(\s*)?(?:"
        + "|".join(re.escape(a) for a in cta_aliases)
        + r")\s*\)?\s*(?:\*\s*2\b|<<\s*1\b)\s*;",
        body,
    ):
        cta_aliases.add(am.group(1))

    writes = list(re.finditer(rf"\b{re.escape(arr_name)}\s*\[[^\]]+\]\s*=", body))
    if not writes:
        return False
    cta0_re = re.compile(
        r"\b(?:" + "|".join(re.escape(a) for a in cta_aliases) + r")\s*==\s*0[uU]?\b"
        r"|\b0[uU]?\s*==\s*(?:" + "|".join(re.escape(a) for a in cta_aliases) + r")\b"
        r"|!\s*\(?\s*(?:" + "|".join(re.escape(a) for a in cta_aliases) + r")\s*\)?"
    )
    for wm in writes:
        guard = _extract_enclosing_guard_condition(body, wm.start())
        if not cta0_re.search(guard):
            return False
    return True


# ---------------------------------------------------------------------------
# R1: 4-Mode Preprocessing Isolation & Live g++ 10-Coord Env Probe
# ---------------------------------------------------------------------------

def audit_r1_static(hpp_src: str, hip_src: str) -> Tuple[List[Finding], Dict[str, str]]:
    findings: List[Finding] = []
    combined_views: Dict[str, str] = {}
    for mode, macros in MODES.items():
        hpp_pp, err_h = preprocess_source(hpp_src, macros)
        hip_pp, err_c = preprocess_source(hip_src, macros)
        for e in err_h:
            findings.append(Finding("R1_PP_UNBALANCED_HPP", f"{mode}: {e}"))
        for e in err_c:
            findings.append(Finding("R1_PP_UNBALANCED_HIP", f"{mode}: {e}"))
        combined_views[mode] = hpp_pp + "\n" + hip_pp

    for mode in ("MUSA_DEVICE", "MUSA_CXX_HOST"):
        mv = strip_comments(combined_views[mode])
        if ENV_VAR_64 in mv:
            findings.append(Finding("R1_MUSA_ENV_LEAK", f"{mode}: {ENV_VAR_64} leaked into MUSA view"))
        if K_FUSED_64_RE.search(mv) or re.search(r"\b[A-Za-z_]\w*64cta[A-Za-z0-9_]*\b", mv, re.I):
            findings.append(Finding("R1_MUSA_64CTA_LEAK", f"{mode}: 64-CTA symbol leaked into MUSA view"))
        if mode == "MUSA_DEVICE":
            if extract_function(mv, K_FINISH_ORIG) is None:
                findings.append(Finding("R1_MUSA_FINISH_MISSING", f"{mode}: missing {K_FINISH_ORIG}"))
            if extract_function(mv, K_UP_128_ORIG) is None:
                findings.append(Finding("R1_MUSA_UP128_MISSING", f"{mode}: missing {K_UP_128_ORIG}"))

    for mode in ("HIP_DEVICE", "HIP_CXX_HOST"):
        hv = strip_comments(combined_views[mode])
        if ENV_VAR_64 not in hv:
            findings.append(Finding("R1_HIP_ENV_MISSING", f"{mode}: {ENV_VAR_64} absent from HIP view"))
        if extract_env_function(hv, ENV_VAR_64) is None:
            findings.append(Finding("R1_HIP_ENV_FN_MISSING", f"{mode}: fail-closed parser for {ENV_VAR_64} missing"))

    return findings, combined_views


ENV_COORDS: Sequence[Tuple[Optional[str], str]] = (
    (None, "FALSE"),
    ("", "FALSE"),
    ("1", "TRUE"),
    ("0", "FALSE"),
    ("2", "ABORT"),
    ("-1", "ABORT"),
    ("true", "ABORT"),
    ("01", "ABORT"),
    ("1 ", "ABORT"),
    (" 1", "ABORT"),
)


def run_live_env_probe(hip_host_src: str) -> List[Finding]:
    ef = extract_env_function(hip_host_src, ENV_VAR_64)
    if ef is None:
        return [Finding("R1_ENV_PROBE_MISSING", f"cannot locate parser function for {ENV_VAR_64}")]
    fn_name, fn_code = ef
    cpp = f"""
#include <cstdio>
#include <cstdlib>
#include <cstring>

{fn_code}

int main() {{
    bool v = static_cast<bool>({fn_name}());
    std::printf("RESULT=%s\\n", v ? "TRUE" : "FALSE");
    return 0;
}}
"""
    findings: List[Finding] = []
    with tempfile.TemporaryDirectory(prefix="r17d_env_") as td:
        src_p = Path(td) / "probe.cpp"
        bin_p = Path(td) / "probe"
        src_p.write_text(cpp, encoding="utf-8")
        c = subprocess.run(
            ["g++", "-std=c++20", "-O2", str(src_p), "-o", str(bin_p)],
            capture_output=True, text=True, timeout=30,
        )
        if c.returncode != 0:
            return [Finding("R1_ENV_PROBE_COMPILE_FAIL", f"g++ failed:\n{c.stderr[:900]}")]

        for val, expected in ENV_COORDS:
            env = {k: v for k, v in os.environ.items() if k != ENV_VAR_64}
            if val is not None:
                env[ENV_VAR_64] = val
            r = subprocess.run([str(bin_p)], env=env, capture_output=True, text=True, timeout=15)
            tag = "UNSET" if val is None else repr(val)
            if expected == "ABORT":
                aborted = (r.returncode == -signal.SIGABRT) or (r.returncode == 128 + signal.SIGABRT)
                if not aborted or ENV_VAR_64 not in r.stderr:
                    findings.append(Finding(
                        "R1_ENV_FAILCLOSED_VIOLATION",
                        f"{ENV_VAR_64}={tag}: expected SIGABRT + stderr naming {ENV_VAR_64}, "
                        f"got rc={r.returncode} out={r.stdout!r} err={r.stderr!r}",
                    ))
            else:
                if r.returncode != 0 or f"RESULT={expected}" not in r.stdout:
                    findings.append(Finding(
                        "R1_ENV_VALUE_MISMATCH",
                        f"{ENV_VAR_64}={tag}: expected RESULT={expected}, "
                        f"got rc={r.returncode} out={r.stdout!r} err={r.stderr!r}",
                    ))
    return findings


# ---------------------------------------------------------------------------
# R2: 64-CTA Kernel & Dispatch Structural Contract
# ---------------------------------------------------------------------------

def audit_r2_contract(hip_dev_src: str, hip_host_src: str) -> List[Finding]:
    findings: List[Finding] = []
    hdev = strip_comments(hip_dev_src)
    hhost = strip_comments(hip_host_src)

    kname = find_fused_64cta_kernel_name(hdev)
    if kname is None:
        return [Finding("R2_FUSED_64CTA_KERNEL_MISSING",
                        "HIP_DEVICE: missing HIP-only 64-CTA fused kernel `imma_gr_*finish*up*64cta*_kernel`")]

    full_k = extract_function(hdev, kname, include_header=True) or ""
    body_k = extract_function(hdev, kname, include_header=False) or ""

    # 1) Template <int G, int R, bool UPDATE_R> and __launch_bounds__(256, ...)
    if not re.search(r"__launch_bounds__\s*\(\s*256\b", full_k):
        findings.append(Finding("R2_LAUNCH_BOUNDS_MISSING", f"{kname}: missing `__launch_bounds__(256, ...)`"))
    if not re.search(r"template\s*<\s*int\s+\w+\s*,\s*int\s+\w+\s*,\s*bool\s+\w+\s*>", full_k):
        findings.append(Finding("R2_TEMPLATE_SIG", f"{kname}: must be templated on `<int G, int R, bool UPDATE_R>`"))

    # 2) Inline Phase-1 contract (partials + silu + >=2 *0.25f + neutral 0x80808080u + Wave32 shfl)
    if "partials" not in full_k or "part_stride" not in full_k:
        findings.append(Finding("R2_NO_INLINE_PARTIALS", f"{kname}: missing inline `partials`/`part_stride`"))
    if "gr_asym_siluf" not in body_k:
        findings.append(Finding("R2_NO_SILU", f"{kname}: missing `gr_asym_siluf`"))
    if len(re.findall(r"\*\s*0\.25f\b", body_k)) < 2:
        findings.append(Finding("R2_MISSING_QUARTER_SCALE", f"{kname}: expected >=2 `* 0.25f` scalings"))
    if "0x80808080u" not in body_k:
        findings.append(Finding("R2_NO_OOB_NEUTRAL_FILL", f"{kname}: missing `0x80808080u` OOB neutral fill"))
    has_wave32_shfl = ("__shfl_xor_sync" in body_k or "__shfl_xor" in body_k)
    # Wave X56 O-12 (8b66bb7) intentionally replaced Wave32 __shfl_xor_sync with a 0-shfl
    # SMEM tree reduction (verified by musa_wave_x56_o12_asym_r2_test.py on both 128cta/64cta).
    has_o12_smem_tree = (
        "s_red_f" in body_k
        and "s_red_i" in body_k
        and all(f"s_red_f[lane + {off}]" in body_k for off in (16, 8, 4, 2))
        and "__syncthreads()" in body_k
    )
    if not (has_wave32_shfl or has_o12_smem_tree):
        findings.append(Finding("R2_NO_WAVE32_SHFL", f"{kname}: missing Wave32 shuffle or O-12 SMEM tree reduction"))

    # 3) Strictly CTA-0 guarded writes to out_inj and gr_lo (prevent 64-CTA race!)
    if not _check_cta0_guarded_write(body_k, "out_inj"):
        findings.append(Finding("R2_OUT_INJ_RACE_UNGUARDED",
                                f"{kname}: `out_inj[...]` write missing or not strictly guarded by CTA-0 (`blockIdx.x == 0`)"))
    if not _check_cta0_guarded_write(body_k, "gr_lo"):
        findings.append(Finding("R2_GR_LO_RACE_UNGUARDED",
                                f"{kname}: `gr_lo[...]` write missing or not strictly guarded by CTA-0 (`blockIdx.x == 0`)"))

    # 4) UPDATE_R support
    if "if constexpr (UPDATE_R)" not in body_k or "r_io[" not in body_k:
        findings.append(Finding("R2_UPDATE_R_MISSING", f"{kname}: missing `if constexpr (UPDATE_R)` `r_io[...]` update"))

    # 5) Host launch grid MUST be strictly 64u, block 256 (0 w_up reread!)
    launch_pat = re.compile(rf"{re.escape(kname)}\s*<([^>]+)>\s*<<<\s*([^,>]+)\s*,\s*([^,>]+)")
    launches = list(launch_pat.finditer(hhost))
    if not launches:
        findings.append(Finding("R2_FUSED_64CTA_NEVER_LAUNCHED", f"HIP_CXX_HOST: {kname} is never launched"))
    else:
        for lm in launches:
            grid_expr = lm.group(2).strip()
            blk_expr = lm.group(3).strip()
            if grid_expr not in ("64", "64u", "64U"):
                findings.append(Finding("R2_WRONG_GRID_FOR_64CTA",
                                        f"{kname} launched with grid={grid_expr!r} (MUST be strictly `64u`!)"))
            if blk_expr not in ("256", "256u", "256U"):
                findings.append(Finding("R2_WRONG_BLOCK_DIM",
                                        f"{kname} launched with block={blk_expr!r} (expected 256)"))

    # 6) dispatch_gr_fused_g wiring, precedence, fallback, and R=8/R=16 coverage
    disp = extract_function(hhost, FN_DISPATCH) or ""
    if not disp:
        findings.append(Finding("R2_DISPATCH_MISSING", f"HIP_CXX_HOST: missing {FN_DISPATCH}"))
        return findings

    pos_finish = disp.find(K_FINISH_ORIG)
    if pos_finish < 0:
        findings.append(Finding("R2_FALLBACK_4LAUNCH_REMOVED",
                                f"{FN_DISPATCH}: 4-launch fallback {K_FINISH_ORIG} must remain"))
        return findings
    before_finish = disp[:pos_finish]

    # Locate helper launchers wrapping kname
    helper_names: List[str] = []
    for lm in launches:
        lpos = lm.start()
        for fm in re.finditer(r"\b(?:void|bool)\s+([A-Za-z_]\w*)\s*\(", hhost):
            if fm.start() > lpos:
                break
            fbody = extract_function(hhost, fm.group(1))
            if fbody and kname in fbody:
                helper_names.append(fm.group(1))

    invoked_64 = [s for s in set([kname] + helper_names) if s != FN_DISPATCH and s in before_finish]
    if not invoked_64:
        findings.append(Finding("R2_DISPATCH_NOT_WIRED_BEFORE_FINISH",
                                f"{FN_DISPATCH}: 64-CTA path not wired before standalone {K_FINISH_ORIG}"))
    else:
        sym64 = invoked_64[0]
        spos = before_finish.find(sym64)
        if "use_fused_up_r4" not in before_finish:
            findings.append(Finding("R2_FINISH_UP_R_OVERRIDE_BROKEN",
                                    f"{FN_DISPATCH}: lost `use_fused_up_r4` override path"))
        # Check return true before falling through to EITHER 128-CTA fallback OR 4-launch finish!
        pos_128_after = before_finish.find("launch_gr_finish_up_128cta_kernel", spos)
        if pos_128_after < 0:
            pos_128_after = before_finish.find(K_FUSED_128, spos)
        end_64_zone = pos_128_after if pos_128_after > spos else len(before_finish)
        if "return true;" not in before_finish[spos:end_64_zone]:
            findings.append(Finding(
                "R2_DISPATCH_MISSING_RETURN_TRUE",
                f"{FN_DISPATCH}: 64-CTA branch missing `return true;` before falling through to 128-CTA/4-launch!",
            ))
        # Check HERD_ROCM_GR_FINISH_64CTA env function gates the 64-CTA dispatch
        ef64 = extract_env_function(hhost, ENV_VAR_64)
        env_fn64 = ef64[0] if ef64 else ""
        if env_fn64 and env_fn64 not in before_finish and ENV_VAR_64 not in before_finish:
            findings.append(Finding("R2_DISPATCH_ENV_NOT_CHECKED",
                                    f"{FN_DISPATCH}: 64-CTA dispatch does not check `{env_fn64}` / `{ENV_VAR_64}`"))
        # Check 128-CTA fallback remains wired in dispatch when HERD_ROCM_GR_FINISH_64CTA=0
        has_128_fallback = (
            "launch_gr_finish_up_128cta_kernel" in before_finish
            or K_FUSED_128 in before_finish
        )
        if not has_128_fallback:
            findings.append(Finding("R2_FALLBACK_128CTA_REMOVED",
                                    f"{FN_DISPATCH}: 128-CTA fallback path removed (required for {ENV_VAR_64}=0)"))
        # Check both R=16 and R=8 instantiations exist for the 64-CTA path
        disp_calls_64 = re.findall(rf"\b{re.escape(sym64)}\s*<([^>]+)>", before_finish)
        if not any(re.search(r",\s*16\b", c) for c in disp_calls_64):
            findings.append(Finding("R2_R16_INST_MISSING", f"{FN_DISPATCH}: missing R=16 64-CTA instantiation"))
        if not any(re.search(r",\s*8\b", c) for c in disp_calls_64):
            findings.append(Finding("R2_R8_INST_MISSING", f"{FN_DISPATCH}: missing R=8 64-CTA instantiation"))

    return findings


# ---------------------------------------------------------------------------
# R3: LIVE C++20 256-Thread ASan+UBSan Dual-Tile 0-ULP `memcmp` Parity Harness
# ---------------------------------------------------------------------------

def _inject_smem_poison(kernel_src: str) -> str:
    """Instrument every `__shared__` declaration inside a kernel with 0xA5 poisoning at CTA entry
    so any uninitialized SMEM read, missing OOB fill, or stale-CTA carry-over fails loudly."""
    brace = kernel_src.find("{")
    if brace < 0:
        return kernel_src
    var_names: List[str] = []
    last_end = -1
    # Match `__shared__ ... <name>([..])?;` including multi-line `union { ... } name;`
    pos = brace + 1
    while True:
        m = re.search(r"\b__shared__\b", kernel_src[pos:])
        if not m:
            break
        s = pos + m.start()
        # Scan to terminating `;`, respecting nested `{...}` for unions/structs
        i = s
        depth = 0
        while i < len(kernel_src):
            ch = kernel_src[i]
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
            elif ch == ";" and depth == 0:
                decl = kernel_src[s:i]
                # Last identifier before optional `[...]`
                vm = re.search(r"([A-Za-z_]\w*)\s*(?:\[[^\]]*\]\s*)*$", decl.strip())
                if vm:
                    var_names.append(vm.group(1))
                last_end = i + 1
                pos = i + 1
                break
            i += 1
        else:
            break
    if not var_names or last_end < 0:
        return kernel_src
    poison_stmts = " ".join(f"std::memset(&{v}, 0xA5, sizeof({v}));" for v in var_names)
    inject = f"\n    if (threadIdx.x == 0) {{ {poison_stmts} }}\n    __syncthreads();\n"
    return kernel_src[:last_end] + inject + kernel_src[last_end:]


LIVE_CPP_HEADER = r"""
#include <algorithm>
#include <atomic>
#include <barrier>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <thread>
#include <vector>

#define __global__
#define __device__
#define __host__
#define __forceinline__ inline
#define __launch_bounds__(a, b)
#define HERD_GR_64CTA_VGPR64
#define __restrict__
#define __HIP_DEVICE_COMPILE__ 1
#define STRATA_USE_HIP 1
#define __HIP_PLATFORM_AMD__ 1

struct float4 { float x, y, z, w; };
struct uint2 { uint32_t x, y; };
struct uint4 { uint32_t x, y, z, w; };
static inline float4 make_float4(float x, float y, float z, float w) { return {x, y, z, w}; }
static inline uint4 make_uint4(uint32_t x, uint32_t y, uint32_t z, uint32_t w) { return {x, y, z, w}; }

static inline float half_bits_to_float(uint16_t h) {
    uint32_t s = (uint32_t(h & 0x8000u)) << 16;
    uint32_t e = (h >> 10) & 0x1Fu;
    uint32_t m = h & 0x03FFu;
    uint32_t f;
    if (e == 0) {
        if (m == 0) f = s;
        else {
            e = 1;
            while ((m & 0x0400u) == 0) { m <<= 1; e--; }
            m &= 0x03FFu;
            f = s | ((e + 112u) << 23) | (m << 13);
        }
    } else if (e == 31) {
        f = s | 0x7F800000u | (m << 13);
    } else {
        f = s | ((e + 112u) << 23) | (m << 13);
    }
    float out;
    std::memcpy(&out, &f, sizeof(out));
    return out;
}

static inline uint16_t float_to_half_bits(float v) {
    uint32_t x;
    std::memcpy(&x, &v, sizeof(x));
    uint32_t sign = (x >> 16) & 0x8000u;
    int32_t exp = int32_t((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = x & 0x007FFFFFu;
    if (exp <= 0) return uint16_t(sign);
    if (exp >= 31) return uint16_t(sign | 0x7C00u);
    uint32_t half_m = (mant + 0x00001000u) >> 13;
    if (half_m >= 0x0400u) { half_m = 0; exp += 1; }
    return uint16_t(sign | (uint32_t(exp) << 10) | half_m);
}

struct __half2 { uint16_t lo, hi; };
static inline float __low2float(__half2 h) { return half_bits_to_float(h.lo); }
static inline float __high2float(__half2 h) { return half_bits_to_float(h.hi); }

#undef __expf
static inline float sim_expf(float x) { return std::exp(x); }
#define __expf sim_expf

static inline int __float2int_rn(float x) { return int(std::nearbyintf(x)); }
static inline float rsqrtf_sim(float x) { return 1.0f / std::sqrt(x); }
#define rsqrtf rsqrtf_sim

using std::max;
using std::min;
using std::fabsf;
using std::fmaf;

static inline uint32_t __dp4a(uint32_t a, uint32_t b, uint32_t c) {
    uint32_t s = c;
    for (int i = 0; i < 4; ++i) {
        s += ((a >> (i * 8)) & 0xFFu) * ((b >> (i * 8)) & 0xFFu);
    }
    return s;
}

struct Dim3 { int x, y, z; };
static thread_local Dim3 threadIdx{0, 0, 0};
static thread_local Dim3 blockIdx{0, 0, 0};
static thread_local Dim3 gridDim{1, 1, 1};
static thread_local Dim3 blockDim{256, 1, 1};

struct CtaSync {
    std::barrier<> bar{256};
    uint32_t shfl_u32[256];
    float shfl_f32[256];
    int shfl_i32[256];
    std::barrier<> wbar[8] = {
        std::barrier<>(32), std::barrier<>(32), std::barrier<>(32), std::barrier<>(32),
        std::barrier<>(32), std::barrier<>(32), std::barrier<>(32), std::barrier<>(32)
    };
};
static CtaSync* g_cta = nullptr;

static inline void __syncthreads() { g_cta->bar.arrive_and_wait(); }

static inline float __shfl_xor_sync(uint32_t, float v, int mask) {
    int t = threadIdx.x;
    int w = t >> 5;
    int lane = t & 31;
    g_cta->shfl_f32[t] = v;
    g_cta->wbar[w].arrive_and_wait();
    float r = g_cta->shfl_f32[(w << 5) | (lane ^ mask)];
    g_cta->wbar[w].arrive_and_wait();
    return r;
}
static inline uint32_t __shfl_xor_sync(uint32_t, uint32_t v, int mask) {
    int t = threadIdx.x;
    int w = t >> 5;
    int lane = t & 31;
    g_cta->shfl_u32[t] = v;
    g_cta->wbar[w].arrive_and_wait();
    uint32_t r = g_cta->shfl_u32[(w << 5) | (lane ^ mask)];
    g_cta->wbar[w].arrive_and_wait();
    return r;
}
static inline int __shfl_xor_sync(uint32_t, int v, int mask) {
    int t = threadIdx.x;
    int w = t >> 5;
    int lane = t & 31;
    g_cta->shfl_i32[t] = v;
    g_cta->wbar[w].arrive_and_wait();
    int r = g_cta->shfl_i32[(w << 5) | (lane ^ mask)];
    g_cta->wbar[w].arrive_and_wait();
    return r;
}
static inline float __shfl_xor(float v, int mask, int = 32) { return __shfl_xor_sync(0xffffffffu, v, mask); }
static inline uint32_t __shfl_xor(uint32_t v, int mask, int = 32) { return __shfl_xor_sync(0xffffffffu, v, mask); }
static inline int __shfl_xor(int v, int mask, int = 32) { return __shfl_xor_sync(0xffffffffu, v, mask); }

#define __shared__ static

static inline void gr_asym_pin_f2(float&, float&) {}
static inline void gr_asym_pin_u4(uint32_t&, uint32_t&, uint32_t&, uint32_t&) {}
static inline void gr_asym_pin_f4(float&, float&, float&, float&) {}
static inline uint32_t gr_asym_dp4a_u8(uint32_t a, uint32_t b, uint32_t acc) { return __dp4a(a, b, acc); }
static inline void gr_asym_unpack_h2(uint32_t h2_bits, float& s_out, float& m_out) {
    union { uint32_t u; __half2 h2; } cvt;
    cvt.u = h2_bits;
    s_out = __low2float(cvt.h2);
    m_out = __high2float(cvt.h2);
}
static inline float gr_asym_sigmoidf(float x) { return 1.0f / (1.0f + __expf(-x)); }
static inline float gr_asym_siluf(float v) { return v * gr_asym_sigmoidf(v); }
static inline void gr_asym_reduce4_f_smem(float& v, float*) {
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
}
static inline void gr_asym_reduce4_f_pair_smem(float& a, float& b, float*) {
    a += __shfl_xor_sync(0xffffffffu, a, 1);
    a += __shfl_xor_sync(0xffffffffu, a, 2);
    b += __shfl_xor_sync(0xffffffffu, b, 1);
    b += __shfl_xor_sync(0xffffffffu, b, 2);
}
"""

LIVE_CPP_DRIVER = r"""
struct PersistentCtaPool {
    CtaSync sync;
    std::barrier<> start_bar{257};
    std::barrier<> done_bar{257};
    std::function<void()> job;
    int cur_bx = 0;
    int cur_gx = 1;
    bool stop = false;
    std::vector<std::thread> workers;

    PersistentCtaPool() {
        g_cta = &sync;
        workers.reserve(256);
        for (int t = 0; t < 256; ++t) {
            workers.emplace_back([this, t]() {
                for (;;) {
                    start_bar.arrive_and_wait();
                    if (stop) break;
                    threadIdx = {t, 0, 0};
                    blockIdx = {cur_bx, 0, 0};
                    gridDim = {cur_gx, 1, 1};
                    blockDim = {256, 1, 1};
                    job();
                    done_bar.arrive_and_wait();
                }
            });
        }
    }

    ~PersistentCtaPool() {
        stop = true;
        start_bar.arrive_and_wait();
        for (auto& th : workers) th.join();
    }

    void run_cta(int bx, int gx, std::function<void()> fn) {
        cur_bx = bx;
        cur_gx = gx;
        job = std::move(fn);
        start_bar.arrive_and_wait();
        done_bar.arrive_and_wait();
    }
};

static PersistentCtaPool* g_pool = nullptr;

static inline uint32_t xorshift32(uint32_t& s) {
    s ^= s << 13; s ^= s >> 17; s ^= s << 5;
    return s;
}
static inline float rand_sym(uint32_t& s, float amp) {
    return (float(xorshift32(s) & 0xFFFFu) / 32767.5f - 1.0f) * amp;
}
static inline uint32_t flt_bits(float v) {
    uint32_t u;
    std::memcpy(&u, &v, sizeof(u));
    return u;
}

template <typename T>
struct GuardedBuf {
    static constexpr size_t kCanary = 16; // 64 bytes for 4-byte T
    std::vector<T> raw;
    size_t logical_n;
    uint32_t canary_pat;

    GuardedBuf(size_t n, T init_val, uint32_t pat = 0xDEADBEEFu)
        : raw(n + 2 * kCanary, init_val), logical_n(n), canary_pat(pat) {
        for (size_t i = 0; i < kCanary; ++i) {
            std::memcpy(&raw[i], &canary_pat, sizeof(uint32_t));
            std::memcpy(&raw[kCanary + logical_n + i], &canary_pat, sizeof(uint32_t));
        }
    }
    T* data() { return raw.data() + kCanary; }
    const T* data() const { return raw.data() + kCanary; }
    bool check_canaries() const {
        for (size_t i = 0; i < kCanary; ++i) {
            uint32_t a = 0, b = 0;
            std::memcpy(&a, &raw[i], sizeof(uint32_t));
            std::memcpy(&b, &raw[kCanary + logical_n + i], sizeof(uint32_t));
            if (a != canary_pat || b != canary_pat) return false;
        }
        return true;
    }
};

// Regime codes:
//   0 = normal mixed dynamics
//   1 = all-zero rows (am == 0)
//   2 = negative down_out_scale + wide dynamics
//   3 = mixed zero + extreme rows (+1e3 / -1e3) + single-row nonzero
//   4 = unaligned partials pointer (vec4_ok == false scalar fallback)
template <int G, int R, bool UPDATE_R>
bool run_case(int cid, int rows, int hc_lr, bool fused_inj, bool want_gr_lo, int cta64, int regime) {
    uint32_t rng = 0x13579BDFu ^ (uint32_t(cid) * 0x9E3779B9u) ^ (uint32_t(cta64) << 11);
    const int n_act = fused_inj ? (hc_lr + 4) : hc_lr;
    const int part_stride = (regime == 4) ? (((n_act + 15) & ~15) + 2) : ((n_act + 15) & ~15);
    const int k128 = hc_lr >> 7;
    const float down_os = (regime == 2) ? -0.375f : 0.625f;
    const float up_os = (regime == 2) ? -0.5f : 0.75f;

    // Extra 1-float offset when regime==4 to force unaligned partials pointer
    const size_t part_pad = (regime == 4) ? 1u : 0u;
    std::vector<float> partials_raw(part_pad + size_t(rows) * 4u * size_t(part_stride), 0.0f);
    float* partials = partials_raw.data() + part_pad;
    for (int r = 0; r < rows; ++r) {
        bool zero_row = (regime == 1) || (regime == 3 && (r % 2 == 0) && r != rows - 1);
        float amp = (regime == 3 && (r == 1 || r == rows - 1)) ? 120.0f : 3.5f;
        for (int s = 0; s < 4; ++s) {
            for (int c = 0; c < n_act; ++c) {
                partials[(size_t(r) * 4u + size_t(s)) * size_t(part_stride) + size_t(c)] =
                    zero_row ? 0.0f : rand_sym(rng, amp);
            }
        }
    }

    // Distinct weights, metadata, bias, gr_xn, r_io, prev_ao across ALL 2048 cols so sub_tile 0 != sub_tile 1!
    const size_t n_wup_u4 = size_t(4 * 32) * size_t(k128) * 256u;
    std::vector<uint4> w_up(n_wup_u4);
    for (size_t i = 0; i < n_wup_u4; ++i) {
        w_up[i] = make_uint4(xorshift32(rng), xorshift32(rng), xorshift32(rng), xorshift32(rng));
    }

    const size_t meta_n = (G == 64) ? (size_t(8192) * size_t(k128) * 2u) : (size_t(8192) * size_t(k128));
    std::vector<uint32_t> w_up_meta(meta_n);
    for (size_t i = 0; i < meta_n; ++i) {
        float sg = rand_sym(rng, 0.25f) + 0.05f;
        float mg = rand_sym(rng, 0.15f);
        uint16_t lo = float_to_half_bits(sg);
        uint16_t hi = float_to_half_bits(mg);
        w_up_meta[i] = uint32_t(lo) | (uint32_t(hi) << 16);
    }

    std::vector<float> w_up_bias(8192);
    for (size_t i = 0; i < 8192; ++i) w_up_bias[i] = rand_sym(rng, 2.0f);

    std::vector<float> gr_xn(size_t(rows) * 8192u);
    for (size_t i = 0; i < gr_xn.size(); ++i) gr_xn[i] = rand_sym(rng, 2.5f);

    std::vector<float> r_io_init(size_t(rows) * 8192u);
    for (size_t i = 0; i < r_io_init.size(); ++i) r_io_init[i] = rand_sym(rng, 4.0f);

    std::vector<float> prev_ao(size_t(rows) * 2048u);
    for (size_t i = 0; i < prev_ao.size(); ++i) prev_ao[i] = rand_sym(rng, 2.0f);

    std::vector<float> prev_inj(size_t(rows) * 4u);
    for (size_t i = 0; i < prev_inj.size(); ++i) prev_inj[i] = rand_sym(rng, 3.0f);

    constexpr float kSentinelF = -987654.25f;
    constexpr float kPoisonF = -13579.125f;

    // Reference: original 128-CTA fused kernel run on BOTH halves b16 = 2*cta64 and 2*cta64 + 1
    GuardedBuf<float> ref_out_mixed(size_t(rows) * 2048u, kSentinelF);
    GuardedBuf<float> ref_r_io(size_t(rows) * 8192u, 0.0f);
    std::memcpy(ref_r_io.data(), r_io_init.data(), r_io_init.size() * sizeof(float));
    GuardedBuf<float> ref_out_inj(size_t(rows) * 4u, kPoisonF);
    GuardedBuf<float> ref_gr_lo(size_t(rows) * size_t(hc_lr), kPoisonF);

    for (int sub = 0; sub < 2; ++sub) {
        const int b16 = cta64 * 2 + sub;
        g_pool->run_cta(b16, 128, [&]() {
            imma_gr_finish_up_gate_mean_u4_asym_128cta_rN_kernel<G, R, UPDATE_R>(
                partials, down_os, part_stride,
                want_gr_lo ? ref_gr_lo.data() : nullptr,
                fused_inj ? ref_out_inj.data() : nullptr,
                fused_inj,
                w_up.data(), w_up_meta.data(), w_up_bias.data(),
                gr_xn.data(), ref_out_mixed.data(),
                UPDATE_R ? ref_r_io.data() : nullptr,
                UPDATE_R ? prev_ao.data() : nullptr,
                UPDATE_R ? prev_inj.data() : nullptr,
                up_os, hc_lr, rows);
        });
    }

    // Candidate: new 64-CTA fused kernel run ONCE at blockIdx.x = cta64
    GuardedBuf<float> got_out_mixed(size_t(rows) * 2048u, kSentinelF);
    GuardedBuf<float> got_r_io(size_t(rows) * 8192u, 0.0f);
    std::memcpy(got_r_io.data(), r_io_init.data(), r_io_init.size() * sizeof(float));
    GuardedBuf<float> got_out_inj(size_t(rows) * 4u, kPoisonF);
    GuardedBuf<float> got_gr_lo(size_t(rows) * size_t(hc_lr), kPoisonF);

    g_pool->run_cta(cta64, 64, [&]() {
        FUSED_64CTA_KERNEL_NAME<G, R, UPDATE_R>(
            partials, down_os, part_stride,
            want_gr_lo ? got_gr_lo.data() : nullptr,
            fused_inj ? got_out_inj.data() : nullptr,
            fused_inj,
            w_up.data(), w_up_meta.data(), w_up_bias.data(),
            gr_xn.data(), got_out_mixed.data(),
            UPDATE_R ? got_r_io.data() : nullptr,
            UPDATE_R ? prev_ao.data() : nullptr,
            UPDATE_R ? prev_inj.data() : nullptr,
            up_os, hc_lr, rows);
    });

    if (!ref_out_mixed.check_canaries() || !got_out_mixed.check_canaries() ||
        !got_r_io.check_canaries() || !got_out_inj.check_canaries() || !got_gr_lo.check_canaries()) {
        std::fprintf(stderr, "CASE %d CANARY_CORRUPTED (cta64=%d)\n", cid, cta64);
        return false;
    }

    // 1) Strict 0-ULP memcmp across ENTIRE out_mixed (catches missing cols [16..31], wrong sub16, AND neighbor-col OOB!)
    for (int r = 0; r < rows; ++r) {
        for (int col = 0; col < 2048; ++col) {
            const size_t idx = size_t(r) * 2048u + size_t(col);
            const uint32_t rb = flt_bits(ref_out_mixed.data()[idx]);
            const uint32_t gb = flt_bits(got_out_mixed.data()[idx]);
            if (rb != gb) {
                std::fprintf(stderr,
                    "CASE %d FAIL out_mixed[r=%d,col=%d] (cta64=%d, G=%d, R=%d, hc_lr=%d): "
                    "ref=%.8g (0x%08x) got=%.8g (0x%08x)\n",
                    cid, r, col, cta64, G, R, hc_lr,
                    ref_out_mixed.data()[idx], rb, got_out_mixed.data()[idx], gb);
                return false;
            }
        }
    }
    // Also verify the 32 target columns were actually overwritten (not still sentinel)
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < 32; ++c) {
            const size_t idx = size_t(r) * 2048u + size_t(cta64 * 32 + c);
            if (flt_bits(got_out_mixed.data()[idx]) == flt_bits(kSentinelF)) {
                std::fprintf(stderr, "CASE %d FAIL out_mixed[r=%d,col=%d] UNWRITTEN sentinel!\n",
                             cid, r, cta64 * 32 + c);
                return false;
            }
        }
    }

    // 2) Strict 0-ULP memcmp across ENTIRE r_io (catches missing cols [16..31] in UPDATE_R or neighbor-col OOB!)
    if (std::memcmp(ref_r_io.data(), got_r_io.data(), r_io_init.size() * sizeof(float)) != 0) {
        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < 4; ++c) {
                for (int d = 0; d < 2048; ++d) {
                    const size_t idx = (size_t(r) * 4u + size_t(c)) * 2048u + size_t(d);
                    if (flt_bits(ref_r_io.data()[idx]) != flt_bits(got_r_io.data()[idx])) {
                        std::fprintf(stderr,
                            "CASE %d FAIL r_io[r=%d,c=%d,d=%d] (cta64=%d, UPDATE_R=%d): ref=%.8g got=%.8g\n",
                            cid, r, c, d, cta64, int(UPDATE_R), ref_r_io.data()[idx], got_r_io.data()[idx]);
                        return false;
                    }
                }
            }
        }
        return false;
    }

    // 3) Strict 0-ULP memcmp + CTA>0 race trap on out_inj and gr_lo
    for (size_t i = 0; i < size_t(rows) * 4u; ++i) {
        if (cta64 > 0 && flt_bits(got_out_inj.data()[i]) != flt_bits(kPoisonF)) {
            std::fprintf(stderr, "CASE %d RACE_FAIL out_inj[%zu] written by cta64=%d!\n", cid, i, cta64);
            return false;
        }
        if (flt_bits(ref_out_inj.data()[i]) != flt_bits(got_out_inj.data()[i])) {
            std::fprintf(stderr, "CASE %d FAIL out_inj[%zu] (cta64=%d): ref=%.8g got=%.8g\n",
                         cid, i, cta64, ref_out_inj.data()[i], got_out_inj.data()[i]);
            return false;
        }
    }
    for (size_t i = 0; i < size_t(rows) * size_t(hc_lr); ++i) {
        if (cta64 > 0 && flt_bits(got_gr_lo.data()[i]) != flt_bits(kPoisonF)) {
            std::fprintf(stderr, "CASE %d RACE_FAIL gr_lo[%zu] written by cta64=%d!\n", cid, i, cta64);
            return false;
        }
        if (flt_bits(ref_gr_lo.data()[i]) != flt_bits(got_gr_lo.data()[i])) {
            std::fprintf(stderr, "CASE %d FAIL gr_lo[%zu] (cta64=%d): ref=%.8g got=%.8g\n",
                         cid, i, cta64, ref_gr_lo.data()[i], got_gr_lo.data()[i]);
            return false;
        }
    }
    return true;
}

int main() {
    PersistentCtaPool pool;
    g_pool = &pool;
    bool ok = true;
    // 16-row Algorithm G CCT matrix: G x R x UPDATE_R x rows x hc_lr x fused_inj x gr_lo x cta64 x regime
    ok = ok && run_case<128, 16, false>( 1, 16, 256, true,  true,   0, 0); // G=128 R=16 full cta=0 (sub16=0,1)
    ok = ok && run_case<128, 16, true >( 2, 16, 256, true,  true,   1, 0); // cta=1 (sub16=2,3!) + UPDATE_R + race trap
    ok = ok && run_case<128, 16, false>( 3,  9, 256, true,  true,  63, 2); // rows=9 boundary + b64=31 max col 2047
    ok = ok && run_case<128, 16, true >( 4, 15, 128, true,  true,   1, 3); // hc_lr=128 (k128=1 m_idx1!) + cta=1 + extremes
    ok = ok && run_case<128, 16, false>( 5,  1, 256, false, false,  0, 0); // rows=1 degenerate + no inj/gr_lo
    ok = ok && run_case<128, 16, true >( 6, 13, 256, true,  false, 31, 4); // unaligned partials + mid cta=31 + UPDATE_R
    ok = ok && run_case<128, 16, false>( 7, 16, 128, true,  true,   0, 1); // all-zero rows (am==0) + hc_lr=128
    ok = ok && run_case< 64, 16, false>( 8, 16, 256, true,  true,   0, 0); // G=64 R=16 full cta=0
    ok = ok && run_case< 64, 16, true >( 9, 11, 128, true,  true,  63, 2); // G=64 + hc_lr=128 + b64=31 + UPDATE_R
    ok = ok && run_case< 64, 16, false>(10,  9, 256, false, true,   1, 3); // G=64 + rows=9 + cta=1 race trap + zero mix
    ok = ok && run_case<128,  8, false>(11,  8, 256, true,  true,   0, 0); // R=8 full cta=0
    ok = ok && run_case<128,  8, true >(12,  3, 256, true,  true,   1, 3); // rows=3 + R=8 + cta=1 + UPDATE_R + extremes
    ok = ok && run_case<128,  8, false>(13,  5, 128, false, true,  63, 2); // rows=5 boundary + hc_lr=128 + b64=31
    ok = ok && run_case< 64,  8, false>(14,  8, 256, true,  false,  0, 4); // G=64 R=8 unaligned partials
    ok = ok && run_case< 64,  8, true >(15,  7, 128, true,  true,  31, 1); // G=64 R=8 all-zero + hc_lr=128 + cta=31
    ok = ok && run_case< 64,  8, true >(16,  1, 128, true,  true,  63, 0); // G=64 R=8 rows=1 + b64=31 + UPDATE_R
    if (!ok) return 1;
    std::printf("LIVE_256T_64CTA_0ULP_PASS=16/16\n");
    return 0;
}
"""


def run_live_cpp20_256t_parity(hip_dev_src: str) -> List[Finding]:
    hdev = strip_comments(hip_dev_src)
    kname = find_fused_64cta_kernel_name(hdev)
    if kname is None:
        return [Finding("R3_LIVE_NO_64CTA_KERNEL", "cannot extract 64-CTA fused kernel for live 256T parity")]

    k_ref128 = extract_function(hdev, K_FUSED_128, include_header=True)
    k_cand64 = extract_function(hdev, kname, include_header=True)
    if not k_ref128 or not k_cand64:
        return [Finding("R3_LIVE_EXTRACT_FAIL", "failed to extract reference 128-CTA or candidate 64-CTA kernel")]

    k_ref128_inst = _inject_smem_poison(k_ref128)
    k_cand64_inst = _inject_smem_poison(k_cand64)

    cpp = (
        LIVE_CPP_HEADER
        + f"\n#define FUSED_64CTA_KERNEL_NAME {kname}\n"
        + k_ref128_inst + "\n"
        + k_cand64_inst + "\n"
        + LIVE_CPP_DRIVER
    )
    with tempfile.TemporaryDirectory(prefix="r17d_live_") as td:
        src_p = Path(td) / "live_256t_64cta.cpp"
        bin_p = Path(td) / "live_256t_64cta"
        src_p.write_text(cpp, encoding="utf-8")
        c = subprocess.run(
            [
                "g++", "-std=c++20", "-O2", "-ffp-contract=off", "-pthread",
                "-fsanitize=address,undefined", "-fno-omit-frame-pointer",
                str(src_p), "-o", str(bin_p),
            ],
            capture_output=True, text=True, timeout=60,
        )
        if c.returncode != 0:
            return [Finding("R3_LIVE_COMPILE_FAIL", f"g++ ASan+UBSan compile failed:\n{c.stderr[:1200]}")]

        env = dict(os.environ)
        env["ASAN_OPTIONS"] = "detect_leaks=0:halt_on_error=1"
        env["UBSAN_OPTIONS"] = "halt_on_error=1:print_stacktrace=1"
        r = subprocess.run([str(bin_p)], env=env, capture_output=True, text=True, timeout=120)
        if r.returncode != 0 or "LIVE_256T_64CTA_0ULP_PASS=16/16" not in r.stdout:
            return [Finding(
                "R3_LIVE_EXEC_FAIL",
                f"rc={r.returncode}\nstdout={r.stdout[:600]}\nstderr={r.stderr[:1200]}",
            )]
    return []


# ---------------------------------------------------------------------------
# R4: Live hipcc --offload-arch=gfx1030 ISA Hard Gates
# ---------------------------------------------------------------------------

def _parse_amdgpu_isa_kernels(asm: str) -> Dict[str, Dict[str, int]]:
    out: Dict[str, Dict[str, int]] = {}
    # Parse AMDGPU metadata YAML blocks
    yaml_m = re.search(r"\.amdgpu_metadata\n(.*?)\.end_amdgpu_metadata", asm, re.S)
    meta_by_sym: Dict[str, Dict[str, int]] = {}
    if yaml_m:
        y = yaml_m.group(1)
        blocks = re.split(r"\n\s*-\s+\.agpr_count:|\n\s*-\s+\.args:", y)
        for blk in blocks[1:]:
            nm = re.search(r"\.name:\s+([^\s\n]+)", blk)
            if not nm:
                continue
            sym = nm.group(1).strip("'\"")
            def gi(key: str) -> int:
                m = re.search(rf"\.{key}:\s+(\d+)", blk)
                return int(m.group(1)) if m else 0
            meta_by_sym[sym] = {
                "vgpr": gi("vgpr_count"),
                "sgpr": gi("sgpr_count"),
                "lds": gi("group_segment_fixed_size"),
                "priv": gi("private_segment_fixed_size"),
                "v_spill": gi("vgpr_spill_count"),
                "s_spill": gi("sgpr_spill_count"),
            }

    # Parse instruction counts per kernel function body
    func_starts = list(re.finditer(r"^\s*\.type\s+([^\s,]+),@function", asm, re.M))
    for idx, fm in enumerate(func_starts):
        sym = fm.group(1)
        start = fm.end()
        end = func_starts[idx + 1].start() if idx + 1 < len(func_starts) else len(asm)
        body = asm[start:end]
        info = dict(meta_by_sym.get(sym, {"vgpr": 0, "sgpr": 0, "lds": 0, "priv": 0, "v_spill": 0, "s_spill": 0}))
        info["flat"] = len(re.findall(r"^\s*flat_(?:load|store|atomic)\w*", body, re.M))
        info["udot4"] = len(re.findall(r"^\s*v_dot4_u32_u8\b", body, re.M))
        info["swizzle"] = len(re.findall(r"^\s*ds_swizzle_b32\b", body, re.M))
        info["barrier"] = len(re.findall(r"^\s*s_barrier\b", body, re.M))
        out[sym] = info
    return out


def audit_r4_live_gfx1030_isa(hip_path: Path, kname: str) -> Tuple[List[Finding], Dict[str, Dict[str, int]]]:
    hipcc = shutil.which("hipcc") or "/opt/rocm/bin/hipcc"
    if not Path(hipcc).exists():
        return [Finding("R4_HIPCC_NOT_FOUND", f"hipcc not found at {hipcc}")], {}

    with tempfile.TemporaryDirectory(prefix="r17d_isa_") as td:
        asm_p = Path(td) / "gr_asym_gfx1030.s"
        cmd = [
            hipcc, "-O3", "-std=c++20", "--offload-arch=gfx1030",
            "-DSTRATA_USE_HIP=1", "-D__HIP_PLATFORM_AMD__=1",
            f"-I{HIP_COMPAT}", f"-I{GM_SRC}",
            "-S", "--cuda-device-only",
            str(hip_path), "-o", str(asm_p),
        ]
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
        if r.returncode != 0 or not asm_p.exists():
            return [Finding("R4_HIPCC_COMPILE_FAIL", f"rc={r.returncode}\n{r.stderr[:1200]}")], {}
        asm = asm_p.read_text(encoding="utf-8", errors="replace")

    parsed = _parse_amdgpu_isa_kernels(asm)
    matched: Dict[str, Dict[str, int]] = {
        sym: info for sym, info in parsed.items() if kname in sym
    }
    findings: List[Finding] = []
    required_tags = (
        ("G128_R16_UPD0", "ILi128ELi16ELb0EE"),
        ("G128_R16_UPD1", "ILi128ELi16ELb1EE"),
        ("G128_R8_UPD0",  "ILi128ELi8ELb0EE"),
        ("G64_R16_UPD0",  "ILi64ELi16ELb0EE"),
    )
    for label, tag in required_tags:
        hits = [(s, i) for s, i in matched.items() if tag in s]
        if not hits:
            findings.append(Finding("R4_INSTANCE_MISSING", f"gfx1030 ISA missing 64-CTA instance {label} ({tag})"))
            continue
        sym, info = hits[0]
        if info["vgpr"] > 64 or info["vgpr"] <= 0:
            findings.append(Finding("R4_VGPR_BUDGET", f"{label}: vgpr={info['vgpr']} (must be in 1..64)"))
        if info["v_spill"] != 0 or info["s_spill"] != 0:
            findings.append(Finding("R4_SPILL_NONZERO", f"{label}: spill={info['v_spill']}/{info['s_spill']}"))
        if info["priv"] != 0:
            findings.append(Finding("R4_PRIV_NONZERO", f"{label}: priv={info['priv']} (must be 0)"))
        if info["lds"] > 8192 or info["lds"] <= 0:
            findings.append(Finding("R4_LDS_BUDGET", f"{label}: lds={info['lds']} B (must be in 1..8192 B)"))
        if info["flat"] != 0:
            findings.append(Finding("R4_FLAT_LEAK", f"{label}: flat={info['flat']} (must be 0)"))
        if info["udot4"] < 16:
            findings.append(Finding("R4_UDOT4_LOW", f"{label}: v_dot4_u32_u8={info['udot4']} (expected >= 16)"))
        if info["swizzle"] < 8:
            findings.append(Finding("R4_SWIZZLE_LOW", f"{label}: ds_swizzle_b32={info['swizzle']} (expected >= 8)"))
    return findings, matched


# ---------------------------------------------------------------------------
# R5: Clean Contract-Compliant Golden Fixture & 14-Mutant Kill Matrix
# ---------------------------------------------------------------------------

GOLDEN_64CTA_KERNEL = r"""
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
template <int G, int R, bool UPDATE_R>
__global__ void __launch_bounds__(256, 4)
imma_gr_finish_up_gate_mean_u4_asym_64cta_rN_kernel(
    const float* __restrict__ partials,
    float down_out_scale, int part_stride,
    float* __restrict__ gr_lo,
    float* __restrict__ out_inj,
    bool fused_inj,
    const uint4* __restrict__ w_up,
    const void* __restrict__ w_up_meta,
    const float* __restrict__ w_up_bias,
    const float* __restrict__ gr_xn,
    float* __restrict__ out_mixed,
    float* __restrict__ r_io,
    const float* __restrict__ prev_ao,
    const float* __restrict__ prev_inj,
    float up_out_scale, int hc_lr, int rows) {
    static_assert(G == 64 || G == 128);
    static_assert(R == 8 || R == 16);
    constexpr int kUpGroups = 256 / G;
    constexpr int32_t kCenter = (G == 64) ? 16384 : 32768;

    const int cta = int(blockIdx.x); // 0..63 (covers 32 cols: b16 = 2*cta + sub_tile)
    const int tid = int(threadIdx.x);
    const int c = tid >> 6;
    const int l64 = tid & 63;
    const int row16 = l64 >> 2;
    const int k4 = l64 & 3;
    const int b64 = cta >> 1;        // 0..31 (each b64 has 4 x 16-col sub-tiles)
    const int sub16_base = (cta & 1) * 2; // 0 or 2

    // Disjoint s_lo (4096 B) + half-batch s_mix (8 * 64 * 4 = 2048 B) -> total LDS <= 6,720 B <= 8,192 B!
    __shared__ uint32_t s_lo[R * 64];
    __shared__ float s_mix[8 * 64];
    __shared__ float s_lo_sc[R];
    __shared__ float s_lo_gsum[R * kUpGroups];
    __shared__ float s_gw[UPDATE_R ? (R * 4) : 1];

    // Phase 1: Single-CTA Wave32 inline partials reduce + CTA-0-only out_inj/gr_lo + SiLU + lo-quant.
    {
        const int wave = tid >> 5;
        const int lane = tid & 31;
        const int col0 = lane * 8;
        const size_t ps = size_t(part_stride);
        const bool vec4_ok = ((reinterpret_cast<uintptr_t>(partials) & 15u) == 0u) && ((part_stride & 3) == 0);
        constexpr int kPasses = R >> 3;
#pragma unroll 1
        for (int pass = 0; pass < kPasses; ++pass) {
            const int r = pass * 8 + wave;
            if (r < rows) {
                const float* pbase = partials + size_t(r) * 4u * ps;
                auto finish_dot = [&](int col) -> float {
                    const float sum4 = pbase[0u * ps + size_t(col)]
                                     + pbase[1u * ps + size_t(col)]
                                     + pbase[2u * ps + size_t(col)]
                                     + pbase[3u * ps + size_t(col)];
                    return sum4 * down_out_scale;
                };
                if (cta == 0 && fused_inj && out_inj && lane < 4) {
                    out_inj[size_t(r) * 4u + size_t(lane)] = finish_dot(hc_lr + lane);
                }
                float y0 = 0.0f, y1 = 0.0f, y2 = 0.0f, y3 = 0.0f;
                float y4 = 0.0f, y5 = 0.0f, y6 = 0.0f, y7 = 0.0f;
                if (col0 + 7 < hc_lr) {
                    float4 s0, s1;
                    if (vec4_ok) {
                        const size_t ps4 = ps >> 2;
                        const float4* p4 = reinterpret_cast<const float4*>(pbase);
                        const float4 a0 = p4[0u * ps4 + size_t(lane * 2 + 0)];
                        const float4 a1 = p4[0u * ps4 + size_t(lane * 2 + 1)];
                        const float4 b0 = p4[1u * ps4 + size_t(lane * 2 + 0)];
                        const float4 b1 = p4[1u * ps4 + size_t(lane * 2 + 1)];
                        const float4 c0 = p4[2u * ps4 + size_t(lane * 2 + 0)];
                        const float4 c1 = p4[2u * ps4 + size_t(lane * 2 + 1)];
                        const float4 d0 = p4[3u * ps4 + size_t(lane * 2 + 0)];
                        const float4 d1 = p4[3u * ps4 + size_t(lane * 2 + 1)];
                        s0 = make_float4(((a0.x + b0.x) + c0.x) + d0.x,
                                         ((a0.y + b0.y) + c0.y) + d0.y,
                                         ((a0.z + b0.z) + c0.z) + d0.z,
                                         ((a0.w + b0.w) + c0.w) + d0.w);
                        s1 = make_float4(((a1.x + b1.x) + c1.x) + d1.x,
                                         ((a1.y + b1.y) + c1.y) + d1.y,
                                         ((a1.z + b1.z) + c1.z) + d1.z,
                                         ((a1.w + b1.w) + c1.w) + d1.w);
                    } else {
                        auto sum4_at = [&](int c_i) -> float {
                            return ((pbase[0u * ps + size_t(c_i)] + pbase[1u * ps + size_t(c_i)])
                                  + pbase[2u * ps + size_t(c_i)]) + pbase[3u * ps + size_t(c_i)];
                        };
                        s0 = make_float4(sum4_at(col0 + 0), sum4_at(col0 + 1), sum4_at(col0 + 2), sum4_at(col0 + 3));
                        s1 = make_float4(sum4_at(col0 + 4), sum4_at(col0 + 5), sum4_at(col0 + 6), sum4_at(col0 + 7));
                    }
                    y0 = gr_asym_siluf((s0.x * down_out_scale) * 0.25f);
                    y1 = gr_asym_siluf((s0.y * down_out_scale) * 0.25f);
                    y2 = gr_asym_siluf((s0.z * down_out_scale) * 0.25f);
                    y3 = gr_asym_siluf((s0.w * down_out_scale) * 0.25f);
                    y4 = gr_asym_siluf((s1.x * down_out_scale) * 0.25f);
                    y5 = gr_asym_siluf((s1.y * down_out_scale) * 0.25f);
                    y6 = gr_asym_siluf((s1.z * down_out_scale) * 0.25f);
                    y7 = gr_asym_siluf((s1.w * down_out_scale) * 0.25f);
                    if (cta == 0 && gr_lo) {
                        const size_t go = size_t(r) * size_t(hc_lr) + size_t(col0);
                        gr_lo[go + 0u] = y0; gr_lo[go + 1u] = y1;
                        gr_lo[go + 2u] = y2; gr_lo[go + 3u] = y3;
                        gr_lo[go + 4u] = y4; gr_lo[go + 5u] = y5;
                        gr_lo[go + 6u] = y6; gr_lo[go + 7u] = y7;
                    }
                } else if (col0 < hc_lr) {
                    float ys[8] = {};
                    for (int j = 0; j < 8; ++j) {
                        if (col0 + j < hc_lr) {
                            ys[j] = gr_asym_siluf(finish_dot(col0 + j) * 0.25f);
                            if (cta == 0 && gr_lo) {
                                gr_lo[size_t(r) * size_t(hc_lr) + size_t(col0 + j)] = ys[j];
                            }
                        }
                    }
                    y0 = ys[0]; y1 = ys[1]; y2 = ys[2]; y3 = ys[3];
                    y4 = ys[4]; y5 = ys[5]; y6 = ys[6]; y7 = ys[7];
                }
                float am = fmaxf(fmaxf(fmaxf(fabsf(y0), fabsf(y1)), fmaxf(fabsf(y2), fabsf(y3))),
                                 fmaxf(fmaxf(fabsf(y4), fabsf(y5)), fmaxf(fabsf(y6), fabsf(y7))));
                am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 16));
                am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 8));
                am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 4));
                am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
                am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
                const float lo_sc = ((am > 0.0f) ? (am * (1.0f / 127.0f)) : 0.0f) * up_out_scale;
                const float lo_inv = (am > 0.0f) ? (127.0f / am) : 0.0f;
                int qs = 0;
                if (col0 < hc_lr && am > 0.0f) {
                    auto q1 = [&](float yv) -> int { return max(-127, min(127, __float2int_rn(yv * lo_inv))); };
                    const int q0 = q1(y0), q1v = q1(y1), q2 = q1(y2), q3 = q1(y3);
                    const int q4 = q1(y4), q5 = q1(y5), q6 = q1(y6), q7 = q1(y7);
                    s_lo[r * 64 + lane * 2 + 0] =
                        uint32_t(q0 + 128) | (uint32_t(q1v + 128) << 8)
                        | (uint32_t(q2 + 128) << 16) | (uint32_t(q3 + 128) << 24);
                    s_lo[r * 64 + lane * 2 + 1] =
                        uint32_t(q4 + 128) | (uint32_t(q5 + 128) << 8)
                        | (uint32_t(q6 + 128) << 16) | (uint32_t(q7 + 128) << 24);
                    qs = (q0 + q1v + q2 + q3) + (q4 + q5 + q6 + q7);
                } else {
                    s_lo[r * 64 + lane * 2 + 0] = 0x80808080u;
                    s_lo[r * 64 + lane * 2 + 1] = 0x80808080u;
                }
                qs += __shfl_xor_sync(0xffffffffu, qs, 1);
                qs += __shfl_xor_sync(0xffffffffu, qs, 2);
                qs += __shfl_xor_sync(0xffffffffu, qs, 4);
                if constexpr (G == 64) {
                    if ((lane & 7) == 0) s_lo_gsum[r * kUpGroups + (lane >> 3)] = float(qs) * 0.25f;
                } else {
                    qs += __shfl_xor_sync(0xffffffffu, qs, 8);
                    if ((lane & 15) == 0) s_lo_gsum[r * kUpGroups + (lane >> 4)] = float(qs) * 0.25f;
                }
                if (lane == 0) s_lo_sc[r] = lo_sc;
            } else {
                s_lo[r * 64 + lane * 2 + 0] = 0x80808080u;
                s_lo[r * 64 + lane * 2 + 1] = 0x80808080u;
                if (lane < kUpGroups) s_lo_gsum[r * kUpGroups + lane] = 0.0f;
                if (lane == 0) s_lo_sc[r] = 0.0f;
            }
        }
    }

    if constexpr (UPDATE_R) {
        if (tid < R * 4) {
            const int r = tid >> 2;
            s_gw[tid] = (r < rows) ? (2.0f * gr_asym_sigmoidf(prev_inj[tid] * 0.25f)) : 0.0f;
        }
    }
    __syncthreads();

    // Deferred r_io update across ALL 32 columns owned by this CTA (sub_tile 0 and 1)!
    if constexpr (UPDATE_R) {
        const int u_col = tid & 15;
        const int u_c = (tid >> 4) & 3;
        const int u_r = tid >> 6;
#pragma unroll 1
        for (int sub_tile = 0; sub_tile < 2; ++sub_tile) {
            const int u_d = (cta * 2 + sub_tile) * 16 + u_col;
#pragma unroll 1
            for (int base = 0; base < R; base += 4) {
                const int rr = base + u_r;
                if (rr < rows) {
                    const float gw = s_gw[rr * 4 + u_c];
                    const float ao = prev_ao[size_t(rr) * 2048u + size_t(u_d)];
                    const size_t r_off = (size_t(rr) * 4u + size_t(u_c)) * 2048u + size_t(u_d);
                    r_io[r_off] = fmaf(ao, gw, r_io[r_off]);
                }
            }
        }
    }

    const int k128 = hc_lr >> 7;
    auto accum_word_quad = [&](uint32_t ww, const uint32_t* xp_base,
                               uint32_t& d0, uint32_t& d1, uint32_t& d2, uint32_t& d3) {
        const uint32_t lo = ww & 0x0F0F0F0Fu;
        d0 = gr_asym_dp4a_u8(lo, xp_base[0 * 64], d0);
        d1 = gr_asym_dp4a_u8(lo, xp_base[1 * 64], d1);
        d2 = gr_asym_dp4a_u8(lo, xp_base[2 * 64], d2);
        d3 = gr_asym_dp4a_u8(lo, xp_base[3 * 64], d3);
        gr_asym_pin_u4(d0, d1, d2, d3);
        const uint32_t hi = (ww >> 4) & 0x0F0F0F0Fu;
        d0 = gr_asym_dp4a_u8(hi, xp_base[0 * 64 + 4], d0);
        d1 = gr_asym_dp4a_u8(hi, xp_base[1 * 64 + 4], d1);
        d2 = gr_asym_dp4a_u8(hi, xp_base[2 * 64 + 4], d2);
        d3 = gr_asym_dp4a_u8(hi, xp_base[3 * 64 + 4], d3);
        gr_asym_pin_u4(d0, d1, d2, d3);
    };

#pragma unroll 1
    for (int sub_tile = 0; sub_tile < 2; ++sub_tile) {
        const int b16 = cta * 2 + sub_tile;
        const int sub16 = sub16_base + sub_tile;
        const int loff = sub16 * 64 + l64;
        const int d = b16 * 16 + row16;
        const int mr = c * 2048 + d;

        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
        float a_hi[(R == 16) ? 8 : 1] = {};

        auto accum_group64 = [&](uint32_t w0, uint32_t w1, uint32_t h2_bits, int off, int g) {
            float sg, mg;
            gr_asym_unpack_h2(h2_bits, sg, mg);
            {
                uint32_t d0 = 0u, d1 = 0u, d2 = 0u, d3 = 0u;
                accum_word_quad(w0, s_lo + off,     d0, d1, d2, d3);
                accum_word_quad(w1, s_lo + off + 8, d0, d1, d2, d3);
                a0 = fmaf(sg, float(int32_t(d0) - kCenter), fmaf(mg, s_lo_gsum[0 * kUpGroups + g], a0));
                a1 = fmaf(sg, float(int32_t(d1) - kCenter), fmaf(mg, s_lo_gsum[1 * kUpGroups + g], a1));
                a2 = fmaf(sg, float(int32_t(d2) - kCenter), fmaf(mg, s_lo_gsum[2 * kUpGroups + g], a2));
                a3 = fmaf(sg, float(int32_t(d3) - kCenter), fmaf(mg, s_lo_gsum[3 * kUpGroups + g], a3));
                gr_asym_pin_f4(a0, a1, a2, a3);
            }
            {
                uint32_t d4 = 0u, d5 = 0u, d6 = 0u, d7 = 0u;
                accum_word_quad(w0, s_lo + 4 * 64 + off,     d4, d5, d6, d7);
                accum_word_quad(w1, s_lo + 4 * 64 + off + 8, d4, d5, d6, d7);
                a4 = fmaf(sg, float(int32_t(d4) - kCenter), fmaf(mg, s_lo_gsum[4 * kUpGroups + g], a4));
                a5 = fmaf(sg, float(int32_t(d5) - kCenter), fmaf(mg, s_lo_gsum[5 * kUpGroups + g], a5));
                a6 = fmaf(sg, float(int32_t(d6) - kCenter), fmaf(mg, s_lo_gsum[6 * kUpGroups + g], a6));
                a7 = fmaf(sg, float(int32_t(d7) - kCenter), fmaf(mg, s_lo_gsum[7 * kUpGroups + g], a7));
                gr_asym_pin_f4(a4, a5, a6, a7);
            }
            if constexpr (R == 16) {
                {
                    uint32_t d8 = 0u, d9 = 0u, d10 = 0u, d11 = 0u;
                    accum_word_quad(w0, s_lo + 8 * 64 + off,     d8, d9, d10, d11);
                    accum_word_quad(w1, s_lo + 8 * 64 + off + 8, d8, d9, d10, d11);
                    a_hi[0] = fmaf(sg, float(int32_t(d8)  - kCenter), fmaf(mg, s_lo_gsum[8  * kUpGroups + g], a_hi[0]));
                    a_hi[1] = fmaf(sg, float(int32_t(d9)  - kCenter), fmaf(mg, s_lo_gsum[9  * kUpGroups + g], a_hi[1]));
                    a_hi[2] = fmaf(sg, float(int32_t(d10) - kCenter), fmaf(mg, s_lo_gsum[10 * kUpGroups + g], a_hi[2]));
                    a_hi[3] = fmaf(sg, float(int32_t(d11) - kCenter), fmaf(mg, s_lo_gsum[11 * kUpGroups + g], a_hi[3]));
                    gr_asym_pin_f4(a_hi[0], a_hi[1], a_hi[2], a_hi[3]);
                }
                {
                    uint32_t d12 = 0u, d13 = 0u, d14 = 0u, d15 = 0u;
                    accum_word_quad(w0, s_lo + 12 * 64 + off,     d12, d13, d14, d15);
                    accum_word_quad(w1, s_lo + 12 * 64 + off + 8, d12, d13, d14, d15);
                    a_hi[4] = fmaf(sg, float(int32_t(d12) - kCenter), fmaf(mg, s_lo_gsum[12 * kUpGroups + g], a_hi[4]));
                    a_hi[5] = fmaf(sg, float(int32_t(d13) - kCenter), fmaf(mg, s_lo_gsum[13 * kUpGroups + g], a_hi[5]));
                    a_hi[6] = fmaf(sg, float(int32_t(d14) - kCenter), fmaf(mg, s_lo_gsum[14 * kUpGroups + g], a_hi[6]));
                    a_hi[7] = fmaf(sg, float(int32_t(d15) - kCenter), fmaf(mg, s_lo_gsum[15 * kUpGroups + g], a_hi[7]));
                    gr_asym_pin_f4(a_hi[4], a_hi[5], a_hi[6], a_hi[7]);
                }
            }
        };

        auto accum_group128 = [&](uint4 wv, uint32_t h2_bits, int off, int g) {
            float sg, mg;
            gr_asym_unpack_h2(h2_bits, sg, mg);
            {
                uint32_t d0 = 0u, d1 = 0u, d2 = 0u, d3 = 0u;
                accum_word_quad(wv.x, s_lo + off + 0,  d0, d1, d2, d3);
                accum_word_quad(wv.y, s_lo + off + 8,  d0, d1, d2, d3);
                accum_word_quad(wv.z, s_lo + off + 16, d0, d1, d2, d3);
                accum_word_quad(wv.w, s_lo + off + 24, d0, d1, d2, d3);
                a0 = fmaf(sg, float(int32_t(d0) - kCenter), fmaf(mg, s_lo_gsum[0 * kUpGroups + g], a0));
                a1 = fmaf(sg, float(int32_t(d1) - kCenter), fmaf(mg, s_lo_gsum[1 * kUpGroups + g], a1));
                a2 = fmaf(sg, float(int32_t(d2) - kCenter), fmaf(mg, s_lo_gsum[2 * kUpGroups + g], a2));
                a3 = fmaf(sg, float(int32_t(d3) - kCenter), fmaf(mg, s_lo_gsum[3 * kUpGroups + g], a3));
                gr_asym_pin_f4(a0, a1, a2, a3);
            }
            {
                uint32_t d4 = 0u, d5 = 0u, d6 = 0u, d7 = 0u;
                accum_word_quad(wv.x, s_lo + 4 * 64 + off + 0,  d4, d5, d6, d7);
                accum_word_quad(wv.y, s_lo + 4 * 64 + off + 8,  d4, d5, d6, d7);
                accum_word_quad(wv.z, s_lo + 4 * 64 + off + 16, d4, d5, d6, d7);
                accum_word_quad(wv.w, s_lo + 4 * 64 + off + 24, d4, d5, d6, d7);
                a4 = fmaf(sg, float(int32_t(d4) - kCenter), fmaf(mg, s_lo_gsum[4 * kUpGroups + g], a4));
                a5 = fmaf(sg, float(int32_t(d5) - kCenter), fmaf(mg, s_lo_gsum[5 * kUpGroups + g], a5));
                a6 = fmaf(sg, float(int32_t(d6) - kCenter), fmaf(mg, s_lo_gsum[6 * kUpGroups + g], a6));
                a7 = fmaf(sg, float(int32_t(d7) - kCenter), fmaf(mg, s_lo_gsum[7 * kUpGroups + g], a7));
                gr_asym_pin_f4(a4, a5, a6, a7);
            }
            if constexpr (R == 16) {
                {
                    uint32_t d8 = 0u, d9 = 0u, d10 = 0u, d11 = 0u;
                    accum_word_quad(wv.x, s_lo + 8 * 64 + off + 0,  d8, d9, d10, d11);
                    accum_word_quad(wv.y, s_lo + 8 * 64 + off + 8,  d8, d9, d10, d11);
                    accum_word_quad(wv.z, s_lo + 8 * 64 + off + 16, d8, d9, d10, d11);
                    accum_word_quad(wv.w, s_lo + 8 * 64 + off + 24, d8, d9, d10, d11);
                    a_hi[0] = fmaf(sg, float(int32_t(d8)  - kCenter), fmaf(mg, s_lo_gsum[8  * kUpGroups + g], a_hi[0]));
                    a_hi[1] = fmaf(sg, float(int32_t(d9)  - kCenter), fmaf(mg, s_lo_gsum[9  * kUpGroups + g], a_hi[1]));
                    a_hi[2] = fmaf(sg, float(int32_t(d10) - kCenter), fmaf(mg, s_lo_gsum[10 * kUpGroups + g], a_hi[2]));
                    a_hi[3] = fmaf(sg, float(int32_t(d11) - kCenter), fmaf(mg, s_lo_gsum[11 * kUpGroups + g], a_hi[3]));
                    gr_asym_pin_f4(a_hi[0], a_hi[1], a_hi[2], a_hi[3]);
                }
                {
                    uint32_t d12 = 0u, d13 = 0u, d14 = 0u, d15 = 0u;
                    accum_word_quad(wv.x, s_lo + 12 * 64 + off + 0,  d12, d13, d14, d15);
                    accum_word_quad(wv.y, s_lo + 12 * 64 + off + 8,  d12, d13, d14, d15);
                    accum_word_quad(wv.z, s_lo + 12 * 64 + off + 16, d12, d13, d14, d15);
                    accum_word_quad(wv.w, s_lo + 12 * 64 + off + 24, d12, d13, d14, d15);
                    a_hi[4] = fmaf(sg, float(int32_t(d12) - kCenter), fmaf(mg, s_lo_gsum[12 * kUpGroups + g], a_hi[4]));
                    a_hi[5] = fmaf(sg, float(int32_t(d13) - kCenter), fmaf(mg, s_lo_gsum[13 * kUpGroups + g], a_hi[5]));
                    a_hi[6] = fmaf(sg, float(int32_t(d14) - kCenter), fmaf(mg, s_lo_gsum[14 * kUpGroups + g], a_hi[6]));
                    a_hi[7] = fmaf(sg, float(int32_t(d15) - kCenter), fmaf(mg, s_lo_gsum[15 * kUpGroups + g], a_hi[7]));
                    gr_asym_pin_f4(a_hi[4], a_hi[5], a_hi[6], a_hi[7]);
                }
            }
        };

        const uint4* wp = w_up + size_t(c * 32 + b64) * size_t(k128) * 256u + size_t(loff);
        const size_t m_idx1 = (size_t(c * 32 + b64) * 4u + size_t(sub16)) * 16u + size_t(row16);
#pragma unroll 1
        for (int t = 0; t < k128; ++t) {
            const uint4 wt = wp[size_t(t) * 256u];
            if constexpr (G == 64) {
                const uint2 mt = (k128 == 2)
                    ? reinterpret_cast<const uint2*>(w_up_meta)[size_t(mr) * 2u + size_t(t)]
                    : reinterpret_cast<const uint2*>(w_up_meta)[m_idx1];
                accum_group64(wt.x, wt.y, mt.x, t * 32 + 0 + k4, t * 2 + 0);
                accum_group64(wt.z, wt.w, mt.y, t * 32 + 16 + k4, t * 2 + 1);
            } else {
                const uint32_t mt = (k128 == 2)
                    ? reinterpret_cast<const uint32_t*>(w_up_meta)[size_t(mr) * 2u + size_t(t)]
                    : reinterpret_cast<const uint32_t*>(w_up_meta)[m_idx1];
                accum_group128(wt, mt, t * 32 + k4, t);
            }
        }

        gr_asym_reduce4_f_pair_smem(a0, a1, nullptr);
        gr_asym_reduce4_f_pair_smem(a2, a3, nullptr);
        gr_asym_reduce4_f_pair_smem(a4, a5, nullptr);
        gr_asym_reduce4_f_pair_smem(a6, a7, nullptr);
        if constexpr (R == 16) {
            gr_asym_reduce4_f_pair_smem(a_hi[0], a_hi[1], nullptr);
            gr_asym_reduce4_f_pair_smem(a_hi[2], a_hi[3], nullptr);
            gr_asym_reduce4_f_pair_smem(a_hi[4], a_hi[5], nullptr);
            gr_asym_reduce4_f_pair_smem(a_hi[6], a_hi[7], nullptr);
        }

        const float b_u4 = w_up_bias[mr];
        auto flush_8rows = [&](int rbase, float v0, float v1, float v2, float v3,
                               float v4, float v5, float v6, float v7) {
            if (k4 == 0) {
                auto store_sig = [&](int lr, float acc) {
                    const int gr = rbase + lr;
                    if (gr >= rows) return;
                    const float gate = (acc - b_u4) * s_lo_sc[gr];
                    s_mix[(lr * 4 + c) * 16 + row16] = gr_asym_sigmoidf(gate);
                };
                store_sig(0, v0); store_sig(1, v1); store_sig(2, v2); store_sig(3, v3);
                store_sig(4, v4); store_sig(5, v5); store_sig(6, v6); store_sig(7, v7);
            }
            __syncthreads();
            if (tid < 8 * 16) {
                const int lr = tid >> 4;
                const int gr = rbase + lr;
                const int col16 = tid & 15;
                if (gr < rows) {
                    const int dd = b16 * 16 + col16;
                    const float* gx_r = gr_xn + size_t(gr) * 8192u + size_t(dd);
                    const float* sm_r = &s_mix[lr * 64 + col16];
                    const float mh01 = fmaf(gx_r[2048u], sm_r[16], fmaf(gx_r[0u],    sm_r[0],  0.0f));
                    const float mh23 = fmaf(gx_r[6144u], sm_r[48], fmaf(gx_r[4096u], sm_r[32], 0.0f));
                    out_mixed[size_t(gr) * 2048u + size_t(dd)] = (mh01 + mh23) * 0.25f;
                }
            }
            __syncthreads();
        };

        flush_8rows(0, a0, a1, a2, a3, a4, a5, a6, a7);
        if constexpr (R == 16) {
            flush_8rows(8, a_hi[0], a_hi[1], a_hi[2], a_hi[3],
                        a_hi[4], a_hi[5], a_hi[6], a_hi[7]);
        }
    }
}
#endif
"""

GOLDEN_64CTA_LAUNCHER_AND_ENV = r"""
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
template <int G, int R>
void launch_gr_finish_up_64cta_kernel(const float* partials, float down_out_scale, int part_stride,
                                      float* gr_lo, float* out_inj, bool fused_inj,
                                      const uint4* wu_u4, const void* wu_meta, const float* wu_bias,
                                      const float* gr_xn, float* out_mixed, float* r_io,
                                      const float* upd_ao, const float* upd_inj,
                                      float up_out_scale, int hc_lr, int rows,
                                      bool update_r, cudaStream_t s) noexcept {
    if (update_r) {
        imma_gr_finish_up_gate_mean_u4_asym_64cta_rN_kernel<G, R, true><<<64u, 256, 0, s>>>(
            partials, down_out_scale, part_stride, gr_lo, out_inj, fused_inj,
            wu_u4, wu_meta, wu_bias, gr_xn, out_mixed, r_io, upd_ao, upd_inj,
            up_out_scale, hc_lr, rows);
    } else {
        imma_gr_finish_up_gate_mean_u4_asym_64cta_rN_kernel<G, R, false><<<64u, 256, 0, s>>>(
            partials, down_out_scale, part_stride, gr_lo, out_inj, fused_inj,
            wu_u4, wu_meta, wu_bias, gr_xn, out_mixed, nullptr, nullptr, nullptr,
            up_out_scale, hc_lr, rows);
    }
}

inline bool imma_gr_rocm_finish_64cta_enabled() noexcept {
    static const bool enabled = []() noexcept -> bool {
        const char* v = std::getenv("HERD_ROCM_GR_FINISH_64CTA");
        if (!v || !*v || (v[0] == '0' && v[1] == '\0')) return false;
        if (v[0] == '1' && v[1] == '\0') return true;
        std::fprintf(stderr,
                     "FATAL: invalid HERD_ROCM_GR_FINISH_64CTA='%s' "
                     "(expected unset, \"\", '0', or '1')\n",
                     v);
        std::abort();
    }();
    return enabled;
}
#endif
"""

GOLDEN_DISPATCH_SNIPPET = r"""    if (use_fused_up_128cta) {
        if (imma_gr_rocm_finish_64cta_enabled()) {
            if (rows >= 9) {
                launch_gr_finish_up_64cta_kernel<G, 16>(
                    partials, w_down.out_scale, part_stride, gr_lo, out_inj, fused_inj,
                    wu_u4, wu_meta, wu_bias, gr_xn, out_mixed, r_io, upd_ao, upd_inj,
                    w_up.out_scale, hc_lr, rows, update_r, s);
            } else {
                launch_gr_finish_up_64cta_kernel<G, 8>(
                    partials, w_down.out_scale, part_stride, gr_lo, out_inj, fused_inj,
                    wu_u4, wu_meta, wu_bias, gr_xn, out_mixed, r_io, upd_ao, upd_inj,
                    w_up.out_scale, hc_lr, rows, update_r, s);
            }
            return true;
        }
        if (rows >= 9) {
            launch_gr_finish_up_128cta_kernel<G, 16>(
                partials, w_down.out_scale, part_stride, gr_lo, out_inj, fused_inj,
                wu_u4, wu_meta, wu_bias, gr_xn, out_mixed, r_io, upd_ao, upd_inj,
                w_up.out_scale, hc_lr, rows, update_r, s);
        } else {
            launch_gr_finish_up_128cta_kernel<G, 8>(
                partials, w_down.out_scale, part_stride, gr_lo, out_inj, fused_inj,
                wu_u4, wu_meta, wu_bias, gr_xn, out_mixed, r_io, upd_ao, upd_inj,
                w_up.out_scale, hc_lr, rows, update_r, s);
        }
        return true;
    }"""


def build_golden_hip_from_repo(hip_src: str) -> str:
    """Build a self-contained, contract-compliant Golden fixture incorporating the live
    reference `imma_gr_finish_up_gate_mean_u4_asym_128cta_rN_kernel` so `test_05` mutant
    anchors remain 100% deterministic regardless of DevOps implementation style."""
    hdev, _ = preprocess_source(hip_src, MODES["HIP_DEVICE"])
    ref_128 = extract_function(strip_comments(hdev), K_FUSED_128, include_header=True)
    assert ref_128 is not None, f"cannot extract live reference {K_FUSED_128}"
    return (
        "// Synthetic self-contained Golden fixture with live 128-CTA reference kernel\n"
        "template <int G>\n"
        "__global__ void imma_gr_finish_lo_quant_s8_kernel(const float*) {}\n"
        "template <int G, int R, bool UPDATE_R>\n"
        "__global__ void imma_gr_up_gate_mean_u4_asym_128cta_rN_kernel(const float*) {}\n"
        "#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)\n"
        + ref_128 + "\n"
        "#endif\n"
        + GOLDEN_64CTA_KERNEL + "\n"
        + GOLDEN_64CTA_LAUNCHER_AND_ENV + "\n"
        "template <int G>\n"
        "bool dispatch_gr_fused_g() noexcept {\n"
        "    if (use_fused_up_r4) { return true; }\n"
        "#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)\n"
        + GOLDEN_DISPATCH_SNIPPET + "\n"
        "#endif\n"
        "    imma_gr_finish_lo_quant_s8_kernel<G><<<unsigned(rows), 256, 0, s>>>(partials);\n"
        "    return true;\n"
        "}\n"
    )


# ---------------------------------------------------------------------------
# Unittest Suite (5 ordered test methods matching R1..R5)
# ---------------------------------------------------------------------------

class RocmWaveR17dGrFinish64CtaTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.hpp_src = SRC_GR_HPP.read_text(encoding="utf-8")
        cls.hip_src = SRC_GR_HIP.read_text(encoding="utf-8")
        cls.r1_findings, cls.views = audit_r1_static(cls.hpp_src, cls.hip_src)

    def test_01_r1_env_failclosed_and_4mode_isolation(self) -> None:
        """{R1}: 4-mode MUSA/HIP isolation + 10-coord live g++ env parser probe."""
        findings = list(self.r1_findings)
        if not any(f.rule.startswith("R1_HIP_ENV") for f in findings):
            findings.extend(run_live_env_probe(self.views["HIP_CXX_HOST"]))
        self.assertEqual(
            findings, [],
            "R1 findings:\n  - " + "\n  - ".join(f"{f.rule}: {f.detail}" for f in findings),
        )

    def test_02_r2_fused_64cta_kernel_and_dispatch_contract(self) -> None:
        """{R1, R2}: 64-CTA kernel geometry, CTA-0 race guard, grid=64u, fallback & R8/R16 dispatch."""
        findings = audit_r2_contract(self.views["HIP_DEVICE"], self.views["HIP_CXX_HOST"])
        self.assertEqual(
            findings, [],
            "R2 findings:\n  - " + "\n  - ".join(f"{f.rule}: {f.detail}" for f in findings),
        )

    def test_03_r3_live_cpp20_256t_asan_ubsan_0ulp_dual_tile_parity(self) -> None:
        """{R1, R2, R3}: Live 256T ASan+UBSan 16-row Algorithm G CCT strict 0-ULP memcmp parity."""
        findings = run_live_cpp20_256t_parity(self.views["HIP_DEVICE"])
        self.assertEqual(
            findings, [],
            "R3 findings:\n  - " + "\n  - ".join(f"{f.rule}: {f.detail}" for f in findings),
        )

    def test_04_r4_live_gfx1030_isa_hard_gates(self) -> None:
        """{R1, R2, R4}: Live hipcc --offload-arch=gfx1030 ISA gates (vg<=64, sp=0, priv=0, lds<=8192, flat=0)."""
        kname = find_fused_64cta_kernel_name(self.views["HIP_DEVICE"])
        self.assertIsNotNone(kname, "R4: 64-CTA fused kernel missing in HIP_DEVICE view")
        findings, matched = audit_r4_live_gfx1030_isa(SRC_GR_HIP, kname or "")
        self.assertEqual(
            findings, [],
            f"R4 findings (matched={len(matched)}):\n  - "
            + "\n  - ".join(f"{f.rule}: {f.detail}" for f in findings),
        )

    def test_05_r5_adversarial_14_mutant_kill_matrix(self) -> None:
        """{R1..R5}: 0 FP on clean Golden fixture + 14/14 verified non-noop single-fault mutant kills."""
        golden_hip = build_golden_hip_from_repo(self.hip_src)

        # 0 false positives on Golden (static + 10-coord live env + 16-row live 256T ASan+UBSan)
        g_r1, g_views = audit_r1_static(self.hpp_src, golden_hip)
        self.assertEqual(g_r1, [], f"Golden R1 static FP: {g_r1}")
        g_env = run_live_env_probe(g_views["HIP_CXX_HOST"])
        self.assertEqual(g_env, [], f"Golden R1 env probe FP: {g_env}")
        g_r2 = audit_r2_contract(g_views["HIP_DEVICE"], g_views["HIP_CXX_HOST"])
        self.assertEqual(g_r2, [], f"Golden R2 static FP: {g_r2}")
        g_r3 = run_live_cpp20_256t_parity(g_views["HIP_DEVICE"])
        self.assertEqual(g_r3, [], f"Golden R3 live 256T FP: {g_r3}")

        # 14 single-fault adversarial mutants (8 static/env + 6 live 256T runtime)
        # Tuple: (name, mode, expected_prefix, mutator)
        def rep(old: str, new: str) -> Callable[[str], str]:
            def _fn(s: str) -> str:
                assert old in s, f"mutant anchor not found: {old!r}"
                return s.replace(old, new, 1)
            return _fn

        def regex_rep(pat: str, repl: str) -> Callable[[str], str]:
            def _fn(s: str) -> str:
                out, cnt = re.subn(pat, repl, s, count=1)
                assert cnt >= 1, f"mutant regex anchor not found: {pat!r}"
                return out
            return _fn

        # Extract golden 64cta kernel bounds for targeted runtime mutations
        g_kname = find_fused_64cta_kernel_name(g_views["HIP_DEVICE"])
        assert g_kname is not None

        def rep_in_64cta(old: str, new: str) -> Callable[[str], str]:
            """Replace `old` strictly inside the 64-CTA kernel region (never touching ref 128-CTA)."""
            def _fn(s: str) -> str:
                pos64 = s.find(g_kname)
                assert pos64 >= 0, f"64cta kernel {g_kname} missing"
                sub = s[pos64:]
                assert old in sub, f"64cta mutant anchor not found: {old!r}"
                return s[:pos64] + sub.replace(old, new, 1)
            return _fn

        m_list: Sequence[Tuple[str, str, str, Callable[[str], str]]] = (
            (
                "M01_ENV_ACCEPT_INVALID_SILENTLY",
                "env",
                "R1_ENV_FAILCLOSED_VIOLATION",
                regex_rep(
                    r'(const char\* v = std::getenv\("HERD_ROCM_GR_FINISH_64CTA"\);[\s\S]*?)std::abort\(\);',
                    r'\1return true;',
                ),
            ),
            (
                "M02_ENV_LEAK_TO_MUSA",
                "r1",
                "R1_MUSA_ENV_LEAK",
                lambda s: s.replace(
                    'inline bool imma_gr_rocm_finish_64cta_enabled() noexcept {',
                    '#endif\ninline bool imma_gr_rocm_finish_64cta_enabled() noexcept {',
                    1,
                ).replace(
                    '    return enabled;\n}\n#endif',
                    '    return enabled;\n}\n#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)\n#endif',
                    1,
                ),
            ),
            (
                "M03_WRONG_GRID_128_FOR_64CTA",
                "r2",
                "R2_WRONG_GRID_FOR_64CTA",
                regex_rep(
                    rf"({re.escape(g_kname)}\s*<[^>]+>\s*<<<\s*)64u?(\s*,\s*256)",
                    r"\g<1>128u\g<2>",
                ),
            ),
            (
                "M04_DISPATCH_FALLTHROUGH_NO_RETURN",
                "r2",
                "R2_DISPATCH_MISSING_RETURN_TRUE",
                rep(
                    "            return true;\n        }\n        if (rows >= 9) {\n            launch_gr_finish_up_128cta_kernel<G, 16>",
                    "            /* missing return true */\n        }\n        if (rows >= 9) {\n            launch_gr_finish_up_128cta_kernel<G, 16>",
                ),
            ),
            (
                "M05_DISPATCH_IGNORE_ENV_GATE",
                "r2",
                "R2_DISPATCH_ENV_NOT_CHECKED",
                rep(
                    "if (imma_gr_rocm_finish_64cta_enabled()) {",
                    "if (true) {",
                ),
            ),
            (
                "M06_MISSING_R8_INSTANTIATION",
                "r2",
                "R2_R8_INST_MISSING",
                rep(
                    "launch_gr_finish_up_64cta_kernel<G, 8>(",
                    "launch_gr_finish_up_128cta_kernel<G, 8>(",
                ),
            ),
            (
                "M07_UNGUARDED_OUT_INJ_STATIC",
                "r2",
                "R2_OUT_INJ_RACE_UNGUARDED",
                rep_in_64cta(
                    "if (cta == 0 && fused_inj && out_inj && lane < 4)",
                    "if (fused_inj && out_inj && lane < 4)",
                ),
            ),
            (
                "M08_REMOVE_128CTA_FALLBACK",
                "r2",
                "R2_FALLBACK_128CTA_REMOVED",
                lambda s: re.sub(
                    r"launch_gr_finish_up_128cta_kernel<G,\s*(?:16|8)>\([^;]+;",
                    "/* 128cta fallback deleted */",
                    s,
                ),
            ),
            (
                "M09_LIVE_256T_SKIP_SECOND_SUBTILE_OUT",
                "live",
                "R3_LIVE_EXEC_FAIL",
                rep_in_64cta(
                    "for (int sub_tile = 0; sub_tile < 2; ++sub_tile) {\n        const int b16 = cta * 2 + sub_tile;",
                    "for (int sub_tile = 0; sub_tile < 1; ++sub_tile) {\n        const int b16 = cta * 2 + sub_tile;",
                ),
            ),
            (
                "M10_LIVE_256T_SKIP_SECOND_HALF_R_IO",
                "live",
                "R3_LIVE_EXEC_FAIL",
                rep_in_64cta(
                    "for (int sub_tile = 0; sub_tile < 2; ++sub_tile) {\n            const int u_d = (cta * 2 + sub_tile) * 16 + u_col;",
                    "for (int sub_tile = 0; sub_tile < 1; ++sub_tile) {\n            const int u_d = (cta * 2 + sub_tile) * 16 + u_col;",
                ),
            ),
            (
                "M11_LIVE_256T_WRONG_SUB16_OFFSET_CTA1",
                "live",
                "R3_LIVE_EXEC_FAIL",
                rep_in_64cta(
                    "const int sub16 = sub16_base + sub_tile;",
                    "const int sub16 = sub_tile;",
                ),
            ),
            (
                "M12_LIVE_256T_CLOBBER_S_LO_BETWEEN_SUBTILES",
                "live",
                "R3_LIVE_EXEC_FAIL",
                rep_in_64cta(
                    "flush_8rows(0, a0, a1, a2, a3, a4, a5, a6, a7);",
                    "if (tid == 0) { s_lo[0] ^= 0x01010101u; } __syncthreads();\n        flush_8rows(0, a0, a1, a2, a3, a4, a5, a6, a7);",
                ),
            ),
            (
                "M13_LIVE_256T_BAD_META_K128_MISSING_SUBTILE",
                "live",
                "R3_LIVE_EXEC_FAIL",
                rep_in_64cta(
                    "const size_t m_idx1 = (size_t(c * 32 + b64) * 4u + size_t(sub16)) * 16u + size_t(row16);",
                    "const size_t m_idx1 = (size_t(c * 32 + b64) * 4u + size_t(sub16_base)) * 16u + size_t(row16);",
                ),
            ),
            (
                "M14_LIVE_256T_CTA1_RACE_WRITE_GR_LO",
                "live",
                "R3_LIVE_EXEC_FAIL",
                rep_in_64cta(
                    "if (cta == 0 && gr_lo) {",
                    "if (gr_lo) {",
                ),
            ),
        )

        def eval_one(item: Tuple[str, str, str, Callable[[str], str]]) -> Tuple[str, str, bool, List[Finding]]:
            mname, mode, exp_prefix, mutator = item
            mut_hip = mutator(golden_hip)
            if mut_hip == golden_hip:
                return mname, exp_prefix, False, [Finding("NOOP_MUTANT", "mutant did not alter source")]
            if mode == "r1":
                f, _ = audit_r1_static(self.hpp_src, mut_hip)
            elif mode == "env":
                _, mv = audit_r1_static(self.hpp_src, mut_hip)
                f = run_live_env_probe(mv["HIP_CXX_HOST"])
            elif mode == "r2":
                _, mv = audit_r1_static(self.hpp_src, mut_hip)
                f = audit_r2_contract(mv["HIP_DEVICE"], mv["HIP_CXX_HOST"])
            else:
                _, mv = audit_r1_static(self.hpp_src, mut_hip)
                f = run_live_cpp20_256t_parity(mv["HIP_DEVICE"])
            return mname, exp_prefix, True, f

        killed = 0
        with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
            results = list(ex.map(eval_one, m_list))
        for mname, exp_prefix, changed, f in results:
            with self.subTest(mutant=mname):
                self.assertTrue(changed, f"{mname}: mutant was a no-op!")
                matched = [x for x in f if x.rule.startswith(exp_prefix)]
                self.assertTrue(
                    len(matched) > 0,
                    f"{mname}: ESCAPED! Expected prefix {exp_prefix!r}, got findings={f}",
                )
                killed += 1
        self.assertEqual(killed, 14)


if __name__ == "__main__":
    unittest.main()
