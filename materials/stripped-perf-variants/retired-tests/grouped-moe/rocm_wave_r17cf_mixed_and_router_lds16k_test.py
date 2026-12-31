#!/usr/bin/env python3
"""
Wave R17-C + R17-F Adversarial Acceptance & TDD RED Suite
=========================================================
Target:
  - features/grouped-moe/src/imma_repack.hip:
    * Wave R17-C: Lift MUSA 2,048 B SMEM legacy constraint on HIP for R==8 in
      `imma_mixed2_u4u8_prequant_gdn_conv_seqs8_hip_kernel<8>` and
      `exec_c64_fw256_tile_2048_prequant_rN<8>` + all 4 callers
      (`imma_mixed{2,3,4,5}_u4u8_prequant_rN_kernel<8>`) to 1-pass (16 KiB, kPasses==1)
      or 2-pass (8 KiB, kPasses==2), eliminating 12-14 dynamic swap barriers/CTA while
      keeping MUSA 2,048 B / kPasses==8 100% untouched.
    * Wave R17-F: Eliminate the 16,484 B > 16 KiB LDS cliff (restoring 4 CTA/CU on gfx1030)
      AND eliminate all 8 `flat_load_dword` instructions in
      `imma_u8_router_shgate_fast_rN_kernel<SHGATE_BF16, 8>` WITHOUT dropping L0/L1-bypass
      global cache-coherency (`glc`) semantics on cross-CTA `rl_out` reads, preserving
      strict 0-ULP bit-exact outputs (`rl_out`, `sg_out`, `xn_u32/sc/su`, `d_ids/d_wts`).

Compressed Ordered Requirements (N = 5, precedence preserved):
  R1_4MODE_ISOLATION_AND_MUSA_2K_PRESERVED:
    - 4-mode conditional preprocessing (`HIP_DEVICE`, `HIP_CXX_HOST`, `MUSA_DEVICE`, `MUSA_CXX_HOST`)
      is balanced with 0 errors.
    - MUSA views have ZERO leak of HIP-only `imma_mixed2_u4u8_prequant_gdn_conv_seqs8_hip_kernel`
      or HIP-only router Phase 4 helpers, AND strictly retain `sx[512]` (2,048 B) and `kPasses == 8`
      for `R == 8` across `exec_c64_fw256_tile_2048_prequant_rN` and all `imma_mixed{2..5}_prequant`.
    - HIP device view lifts `R == 8` to `kPasses in {1, 2}` (`kStride in {512, 256}`) in both
      `mixed2_seqs8` and `exec_c64_prequant`, AND enlarges `sx` across ALL 4 callers
      (`mixed2`, `mixed3`, `mixed4`, `mixed5`) to `>= 8 * kStride` uint32_t (`<= 4096` uint32_t).
  R2_ROUTER_LDS16K_AND_GLOBAL_GLC_CONTRACT:
    - Under `HIP_DEVICE`, `imma_u8_router_shgate_fast_rN_kernel<*, 8>` static SMEM footprint
      must stay `<= 16,384 B` (never 16 KiB `sx[4096]` + separate `s_sf/s_wmax/s_wsum/s_xsc/s_xsu/s_is_last`),
      preserving safe WAR barriers if `s_sf` or `s_is_last` aliases `sm`.
    - Phase 4 cross-CTA `rl_out` load must NOT use bare generic `*reinterpret_cast<const volatile float*>(...)`
      (which lowers to `flat_load_dword`), AND must NOT drop L0/L1-bypass coherency (`volatile`+global
      address space / `HERD_AS_GLOBAL(const volatile float, ...)` / nontemporal / `global_load_dword ... glc`).
  R3_LIVE_CPP20_256T_ASAN_UBSAN_PARITY_AND_DYN_BARRIER:
    - Extracts the REAL `HIP_DEVICE` kernels from `imma_repack.hip`, compiles under
      `g++ -std=c++20 -O2 -ffp-contract=off -pthread -fsanitize=address,undefined` with a real
      256-thread CTA pool, Wave32 XOR shuffles, dynamic `__syncthreads()` counter, 0xA5 dirty SMEM
      poisoning, and 0x5A output canaries, verifying:
      * 0-ULP bit-exact `memcmp` parity on `mixed2_seqs8<8>` (wqkv U4 + conv4 + SiLU + parity flip
        + gate + ba U8 + softplus>20/<=20, `grp_rows in {1,5,8}`) AND `dyn_bar_wqkv <= 5, dyn_bar_ba <= 3`.
      * 0-ULP bit-exact `memcmp` parity on ALL FOUR `mixed{2,3,4,5}_prequant<8>` (U4 & U8,
        `rows in {1,5,8,13,16}`, odd `logical_n_out`, negative scale, zero row) AND `dyn_bar <= 4`.
      * 0-ULP bit-exact `memcmp` parity on `router_shgate_fast<{true,false}, 8>` (`rows in {1,5,8,13,16}`,
        `xn_u32_out in {null, non-null}`, `d_ids_out in {null, non-null}`, `parity_rank in {-1,0,1}`,
        `n_expert in {256, 200, 16}` hitting `blk==0` fallback, exact tie-break + `-0.0f`, mixed zero row,
        high-entropy SMEM alias probe, and 2-round HIP Graph `d_done_cnt` replay).
  R4_LIVE_GFX1030_ISA_HARD_GATES:
    - Real `/opt/rocm/bin/hipcc -O3 -std=c++20 --offload-arch=gfx1030 -S --cuda-device-only` on
      `imma_repack.hip`:
      * `imma_mixed2_u4u8_prequant_gdn_conv_seqs8_hip_kernel<8>`:
        `vgpr <= 64, sp == 0, priv == 0, flat == 0, trap == 0, udot4 >= 1, sdot4 == 0,
         8192 <= lds <= 16384` (and `bar <= 4` if 1-pass `lds == 16384`).
      * `imma_mixed{2,3,4,5}_u4u8_prequant_rN_kernel<8>` (ALL 4):
        `vgpr <= 64, sp == 0, priv == 0, flat == 0, trap == 0, udot4 >= 1, sdot4 == 0,
         8192 <= lds <= 16384` (and `bar <= 2` if 1-pass `lds == 16384`).
      * `imma_u8_router_shgate_fast_rN_kernel<{true,false}, 8>` (BOTH):
        `lds <= 16384, flat == 0, glc_global_load >= 1, vgpr <= 64, sp == 0, priv == 0,
         trap == 0, udot4 >= 1, sdot4 == 0`.
  R5_ADVERSARIAL_14_MUTANT_KILL_MATRIX:
    - 0 false positives on clean 1-pass & 2-pass reference fixtures (static R1+R2 + live 256T ASan+UBSan),
      and 14/14 verified non-noop single-fault mutants killed by exact rule prefix.

Algorithm G Coordinates:
  build_mode(4) x kernel_family(6) x rows(5) x dtype_mode(2) x parity_rank(3) x
  n_expert(3) x xn_writeback(2) x input_dist(5) x replay_round(2).
"""

from __future__ import annotations

import concurrent.futures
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
CORE_INC = REPO_ROOT / "features" / "core" / "include"
MUSA_COMPAT_INC = REPO_ROOT / "features" / "musa-compat" / "include"
UPSTREAM_INC = REPO_ROOT / "third_party" / "upstream" / "engine" / "include"
HIP_COMPAT_INC = UPSTREAM_INC / "strata" / "hip_compat"

SRC_REPACK = GM_SRC / "imma_repack.hip"

FN_MIXED2_SEQS8 = "imma_mixed2_u4u8_prequant_gdn_conv_seqs8_hip_kernel"
FN_EXEC_PREQUANT = "exec_c64_fw256_tile_2048_prequant_rN"
FN_MIXED_PREQUANT_ALL = (
    "imma_mixed2_u4u8_prequant_rN_kernel",
    "imma_mixed3_u4u8_prequant_rN_kernel",
    "imma_mixed4_u4u8_prequant_rN_kernel",
    "imma_mixed5_u4u8_prequant_rN_kernel",
)
FN_ROUTER_FAST = "imma_u8_router_shgate_fast_rN_kernel"

ORDERED_REQS: Tuple[str, ...] = (
    "R1_4MODE_ISOLATION_AND_MUSA_2K_PRESERVED",
    "R2_ROUTER_LDS16K_AND_GLOBAL_GLC_CONTRACT",
    "R3_LIVE_CPP20_256T_ASAN_UBSAN_PARITY_AND_DYN_BARRIER",
    "R4_LIVE_GFX1030_ISA_HARD_GATES",
    "R5_ADVERSARIAL_14_MUTANT_KILL_MATRIX",
)

MEANINGFUL_SUBSETS: Tuple[Tuple[str, ...], ...] = (
    ("R1_4MODE_ISOLATION_AND_MUSA_2K_PRESERVED",),
    ("R1_4MODE_ISOLATION_AND_MUSA_2K_PRESERVED", "R2_ROUTER_LDS16K_AND_GLOBAL_GLC_CONTRACT"),
    (
        "R1_4MODE_ISOLATION_AND_MUSA_2K_PRESERVED",
        "R2_ROUTER_LDS16K_AND_GLOBAL_GLC_CONTRACT",
        "R3_LIVE_CPP20_256T_ASAN_UBSAN_PARITY_AND_DYN_BARRIER",
    ),
    (
        "R1_4MODE_ISOLATION_AND_MUSA_2K_PRESERVED",
        "R2_ROUTER_LDS16K_AND_GLOBAL_GLC_CONTRACT",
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
    coords: Tuple[str, str, str, str, str, str, str]
    reqs: Tuple[str, ...]
    expected_sig: str


# Compact table-driven Algorithm G CCT specification:
# coords = (build_mode, kernel_family, rows, dtype_or_shgate, parity_nexp, xn_wb_or_conv, input_dist_replay)
CCT_SPEC_TABLE: Tuple[CctSpecRow, ...] = (
    CctSpecRow(
        "STATIC_4MODE_MUSA_2K_AND_HIP_CALLER_CAPACITY",
        ("ALL_4_MODES", "mixed2_seqs8+mixed2..5", "R=8", "U4+U8", "n/a", "all_4_callers", "musa=2K,hip=8K|16K"),
        ("R1_4MODE_ISOLATION_AND_MUSA_2K_PRESERVED",),
        "pp_err=0, musa_leak=0, musa_sx=512/kPasses=8, hip_kPasses in {1,2}, all_4_sx>=8*kStride",
    ),
    CctSpecRow(
        "STATIC_ROUTER_LDS16K_AND_GLOBAL_GLC",
        ("HIP_DEV+MUSA_DEV", "router_shgate_fast", "R=8", "BF16|F32", "nexp<=256", "phase0..4", "lds<=16384+glc"),
        ("R1_4MODE_ISOLATION_AND_MUSA_2K_PRESERVED", "R2_ROUTER_LDS16K_AND_GLOBAL_GLC_CONTRACT"),
        "est_lds<=16384, bare_volatile_flat=0, glc_coherency=preserved, war_sync=ok",
    ),
    CctSpecRow(
        "LIVE_MIXED2_SEQS8_WQKV_AND_BA_R8_PARITY_FLIP",
        ("HIP_256T_ASAN", "mixed2_seqs8<8>", "grp_rows=1,5,8", "U4_wqkv+U8_ba", "gy=0,1", "conv4+parity0/1+gate", "softplus>20&<=20+zero"),
        (
            "R1_4MODE_ISOLATION_AND_MUSA_2K_PRESERVED",
            "R2_ROUTER_LDS16K_AND_GLOBAL_GLC_CONTRACT",
            "R3_LIVE_CPP20_256T_ASAN_UBSAN_PARITY_AND_DYN_BARRIER",
        ),
        "ulp=0, canary=ok, dyn_bar_wqkv<=5, dyn_bar_ba<=3",
    ),
    CctSpecRow(
        "LIVE_MIXED2_3_4_5_PREQUANT_ALL4_CALLERS",
        ("HIP_256T_ASAN", "mixed{2,3,4,5}<8>", "rows=1,5,8,13,16", "U4+U8", "gy=0,1", "odd_nout=67,131", "neg_scale+zero+dirty_smem"),
        (
            "R1_4MODE_ISOLATION_AND_MUSA_2K_PRESERVED",
            "R2_ROUTER_LDS16K_AND_GLOBAL_GLC_CONTRACT",
            "R3_LIVE_CPP20_256T_ASAN_UBSAN_PARITY_AND_DYN_BARRIER",
        ),
        "all4_callers_asan=ok, ulp=0, canary=ok, dyn_bar<=4",
    ),
    CctSpecRow(
        "LIVE_ROUTER_R8_BF16_F32_SMEM_ALIAS_AND_TIEBREAK",
        ("HIP_256T_ASAN", "router_fast<{T,F},8>", "rows=1,5,8,13,16", "BF16+F32", "p=-1,0,1;ne=256,200,16", "xn_wb=T/F;blk0_fb", "ties+-0.0+zero+2round_replay"),
        (
            "R1_4MODE_ISOLATION_AND_MUSA_2K_PRESERVED",
            "R2_ROUTER_LDS16K_AND_GLOBAL_GLC_CONTRACT",
            "R3_LIVE_CPP20_256T_ASAN_UBSAN_PARITY_AND_DYN_BARRIER",
        ),
        "rl/sg/xn/ids/wts_ulp=0, post_softmax_parity=exact, done_cnt_reset=0, 2round_replay=exact",
    ),
    CctSpecRow(
        "GFX1030_LIVE_ISA_HARD_GATES",
        ("HIPCC_GFX1030", "mixed2_seqs8+mixed2..5+router", "R=8", "U4+U8+BF16+F32", "all", "all", "hw_yaml+asm"),
        (
            "R1_4MODE_ISOLATION_AND_MUSA_2K_PRESERVED",
            "R2_ROUTER_LDS16K_AND_GLOBAL_GLC_CONTRACT",
            "R4_LIVE_GFX1030_ISA_HARD_GATES",
        ),
        "mixed_lds in [8192,16384]; router_lds<=16384, flat=0, glc_global_load>=1; all vg<=64, sp=0, priv=0",
    ),
    CctSpecRow(
        "ADVERSARIAL_14_MUTANT_KILL_MATRIX",
        ("ALL_4_MODES+LIVE_256T", "all_6_kernels", "1..16", "all", "all", "all", "clean_1p_2p+14_mutants"),
        ORDERED_REQS,
        "clean_1p_fp=0, clean_2p_fp=0, static_killed=7/7, live_256t_killed=7/7",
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


def _eval_pp_expr(expr: str, macros: Dict[str, int]) -> bool:
    s = strip_comments(expr).strip()

    def repl_defined(m: re.Match[str]) -> str:
        name = m.group(1) or m.group(2)
        return "1" if name in macros else "0"

    s = re.sub(r"\bdefined\s*\(\s*([A-Za-z_]\w*)\s*\)|\bdefined\s+([A-Za-z_]\w*)", repl_defined, s)
    s = re.sub(r"&&", " and ", s)
    s = re.sub(r"\|\|", " or ", s)
    s = re.sub(r"!(?!=)", " not ", s)

    def repl_ident(m: re.Match[str]) -> str:
        tok = m.group(0)
        if tok in ("and", "or", "not"):
            return tok
        return str(macros.get(tok, 0))

    s = re.sub(r"\b[A-Za-z_]\w*\b", repl_ident, s)
    s = re.sub(r"\b(\d+)[uUlL]+\b", r"\1", s)
    try:
        return bool(eval(s, {"__builtins__": {}}, {}))
    except Exception:
        return False


def preprocess_conditionals(src: str, macros: Dict[str, int]) -> Tuple[str, List[str]]:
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

    out: List[str] = []
    errors: List[str] = []
    # stack entries: [parent_active, branch_taken, cur_active, seen_else]
    stack: List[List[bool]] = []
    for lno, ln in enumerate(joined, 1):
        m = re.match(r"^\s*#\s*(if|ifdef|ifndef|elif|else|endif)\b(.*)$", ln)
        if m:
            kw, rest = m.group(1), m.group(2).strip()
            parent_act = all(st[2] for st in stack)
            if kw in ("if", "ifdef", "ifndef"):
                if kw == "if":
                    cond = _eval_pp_expr(rest, macros) if parent_act else False
                elif kw == "ifdef":
                    sym = rest.split()[0] if rest.split() else ""
                    cond = (sym in macros) if parent_act else False
                else:
                    sym = rest.split()[0] if rest.split() else ""
                    cond = (sym not in macros) if parent_act else False
                cur = parent_act and cond
                stack.append([parent_act, cur, cur, False])
            elif kw == "elif":
                if not stack:
                    errors.append(f"line {lno}: stray #elif")
                elif stack[-1][3]:
                    errors.append(f"line {lno}: #elif after #else")
                else:
                    p_act, taken, _, _ = stack[-1]
                    cond = _eval_pp_expr(rest, macros) if (p_act and not taken) else False
                    cur = p_act and (not taken) and cond
                    stack[-1][1] = taken or cur
                    stack[-1][2] = cur
            elif kw == "else":
                if not stack:
                    errors.append(f"line {lno}: stray #else")
                elif stack[-1][3]:
                    errors.append(f"line {lno}: duplicate #else")
                else:
                    p_act, taken, _, _ = stack[-1]
                    cur = p_act and (not taken)
                    stack[-1][1] = True
                    stack[-1][2] = cur
                    stack[-1][3] = True
            elif kw == "endif":
                if not stack:
                    errors.append(f"line {lno}: stray #endif")
                else:
                    stack.pop()
            out.append("")
            continue
        if all(st[2] for st in stack):
            out.append(ln)
        else:
            out.append("")
    if stack:
        errors.append(f"unterminated #if stack depth={len(stack)}")
    return "\n".join(out), errors


def extract_function_def(src: str, name: str) -> Optional[str]:
    pat = re.compile(rf"\b{re.escape(name)}\s*\(")
    for m in pat.finditer(src):
        # Skip calls (preceded by '.', '->', '::', or assignment/return/etc. without signature context)
        line_start = src.rfind("\n", 0, m.start()) + 1
        prefix_line = src[line_start:m.start()].strip()
        if prefix_line.endswith(".") or prefix_line.endswith("->"):
            continue
        # Walk balanced (...) from '('
        i = m.end() - 1
        depth = 0
        n = len(src)
        while i < n:
            if src[i] == "(":
                depth += 1
            elif src[i] == ")":
                depth -= 1
                if depth == 0:
                    i += 1
                    break
            i += 1
        if depth != 0:
            continue
        # Skip trailing qualifiers (noexcept, const, override, etc.) until '{' or ';'
        j = i
        while j < n and src[j] not in "{;":
            j += 1
        if j >= n or src[j] != "{":
            continue
        # Walk balanced {...}
        k = j
        bdepth = 0
        while k < n:
            if src[k] == "{":
                bdepth += 1
            elif src[k] == "}":
                bdepth -= 1
                if bdepth == 0:
                    k += 1
                    break
            k += 1
        if bdepth != 0:
            continue
        # Capture preceding template/qualifiers up to 6 lines before
        scan_start = line_start
        for _ in range(6):
            prev_nl = src.rfind("\n", 0, max(0, scan_start - 1))
            prev_line = src[prev_nl + 1 : scan_start].strip()
            if not prev_line:
                break
            if any(
                kw in prev_line
                for kw in (
                    "template",
                    "__global__",
                    "__device__",
                    "__forceinline__",
                    "__launch_bounds__",
                    "static",
                    "inline",
                    "void",
                    "uint32_t",
                    "float",
                    "bool",
                )
            ):
                scan_start = prev_nl + 1
            else:
                break
        return src[scan_start:k]
    return None


def _eval_int_const_expr(expr: str, env: Dict[str, int]) -> Optional[int]:
    s = strip_comments(expr).strip()
    if not s:
        return None
    s = re.sub(r"\b(\d+)[uUlL]+\b", r"\1", s)
    # Translate C ternary `cond ? a : b` recursively (right-to-left)
    def _conv_ternary(txt: str) -> str:
        # Handle innermost parens / simple ternaries iteratively
        txt = txt.strip()
        # Find top-level '?' and matching ':'
        depth = 0
        q_pos = -1
        for idx, ch in enumerate(txt):
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
            elif ch == "?" and depth == 0:
                q_pos = idx
                break
        if q_pos < 0:
            # Recurse into parenthesized subexpressions
            out = []
            i = 0
            while i < len(txt):
                if txt[i] == "(":
                    d = 1
                    j = i + 1
                    while j < len(txt) and d > 0:
                        if txt[j] == "(":
                            d += 1
                        elif txt[j] == ")":
                            d -= 1
                        j += 1
                    inner = _conv_ternary(txt[i + 1 : j - 1])
                    out.append("(" + inner + ")")
                    i = j
                else:
                    out.append(txt[i])
                    i += 1
            return "".join(out)
        # Find matching ':' for this '?'
        depth = 0
        tern = 0
        c_pos = -1
        for idx in range(q_pos + 1, len(txt)):
            ch = txt[idx]
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
            elif ch == "?" and depth == 0:
                tern += 1
            elif ch == ":" and depth == 0:
                if tern == 0:
                    c_pos = idx
                    break
                tern -= 1
        if c_pos < 0:
            return txt
        cond = _conv_ternary(txt[:q_pos])
        t_br = _conv_ternary(txt[q_pos + 1 : c_pos])
        f_br = _conv_ternary(txt[c_pos + 1 :])
        return f"(({t_br}) if ({cond}) else ({f_br}))"

    py_expr = _conv_ternary(s)
    py_expr = py_expr.replace("/", "//")
    py_expr = re.sub(r"&&", " and ", py_expr)
    py_expr = re.sub(r"\|\|", " or ", py_expr)
    try:
        val = eval(py_expr, {"__builtins__": {}}, dict(env))
        return int(val)
    except Exception:
        return None


def _parse_constexpr_ints(body: str, r_val: int) -> Dict[str, int]:
    env: Dict[str, int] = {"R": r_val, "sizeof_u32": 4, "sizeof_f32": 4}
    clean = strip_comments(body)
    for m in re.finditer(
        r"\bconstexpr\s+(?:unsigned\s+|const\s+)?(?:int|size_t|uint32_t)\s+([A-Za-z_]\w*)\s*=\s*([^;]+);",
        clean,
    ):
        name, expr = m.group(1), m.group(2)
        v = _eval_int_const_expr(expr, env)
        if v is not None:
            env[name] = v
    return env


def _parse_shared_sx_elems(body: str, r_val: int, env: Optional[Dict[str, int]] = None) -> Optional[int]:
    local_env = dict(env or _parse_constexpr_ints(body, r_val))
    clean = strip_comments(body)
    # Match either `__shared__ uint32_t sx[EXPR];` or `uint32_t sx[EXPR];` inside `__shared__ union`
    m = re.search(r"\buint32_t\s+sx\s*\[\s*([^\]]+)\s*\]", clean)
    if not m:
        return None
    return _eval_int_const_expr(m.group(1), local_env)


def _estimate_shared_bytes_in_func(body: str, r_val: int) -> Tuple[int, List[str]]:
    """Estimate static __shared__ bytes of a kernel body for template parameter R=r_val."""
    clean = strip_comments(body)
    env = _parse_constexpr_ints(clean, r_val)
    type_sizes = {
        "uint32_t": 4,
        "int32_t": 4,
        "int": 4,
        "unsigned": 4,
        "unsigned int": 4,
        "float": 4,
        "uint64_t": 8,
        "int64_t": 8,
        "uint16_t": 2,
        "uint8_t": 1,
    }
    total = 0
    notes: List[str] = []
    pos = 0
    while True:
        m = re.search(r"\b__shared__\b", clean[pos:])
        if not m:
            break
        start = pos + m.start()
        rest = clean[start + len("__shared__") :].lstrip()
        if rest.startswith("union") or rest.startswith("struct"):
            is_union = rest.startswith("union")
            b0 = clean.find("{", start)
            if b0 < 0:
                break
            depth = 0
            k = b0
            while k < len(clean):
                if clean[k] == "{":
                    depth += 1
                elif clean[k] == "}":
                    depth -= 1
                    if depth == 0:
                        break
                k += 1
            inner = clean[b0 + 1 : k]
            # Parse member declarations
            member_sizes: List[int] = []
            for dm in re.finditer(
                r"\b(unsigned\s+int|uint32_t|int32_t|uint64_t|int64_t|uint16_t|uint8_t|float|int)\s+"
                r"([A-Za-z_]\w*)\s*((?:\[\s*[^\]]+\s*\])*)\s*;",
                inner,
            ):
                ty = re.sub(r"\s+", " ", dm.group(1))
                mname = dm.group(2)
                dims = re.findall(r"\[\s*([^\]]+)\s*\]", dm.group(3))
                elems = 1
                ok = True
                for d in dims:
                    dv = _eval_int_const_expr(d, env)
                    if dv is None:
                        ok = False
                        break
                    elems *= dv
                if ok:
                    sz = elems * type_sizes.get(ty, 4)
                    member_sizes.append(sz)
                    notes.append(f"union.{mname}={sz}B")
            if member_sizes:
                total += max(member_sizes) if is_union else sum(member_sizes)
            end_semi = clean.find(";", k)
            pos = (end_semi + 1) if end_semi >= 0 else (k + 1)
        else:
            semi = clean.find(";", start)
            if semi < 0:
                break
            decl = clean[start + len("__shared__") : semi].strip()
            dm = re.match(
                r"(unsigned\s+int|uint32_t|int32_t|uint64_t|int64_t|uint16_t|uint8_t|float|int)\s+"
                r"([A-Za-z_]\w*)\s*((?:\[\s*[^\]]+\s*\])*)$",
                decl,
            )
            if dm:
                ty = re.sub(r"\s+", " ", dm.group(1))
                vname = dm.group(2)
                dims = re.findall(r"\[\s*([^\]]+)\s*\]", dm.group(3))
                elems = 1
                ok = True
                for d in dims:
                    dv = _eval_int_const_expr(d, env)
                    if dv is None:
                        ok = False
                        break
                    elems *= dv
                if ok:
                    sz = elems * type_sizes.get(ty, 4)
                    total += sz
                    notes.append(f"{vname}={sz}B")
            pos = semi + 1
    return total, notes


# ============================================================================
# R1 & R2 Static / Structural Audits (4-Mode Preprocessed)
# ============================================================================

def audit_r1_4mode_and_musa_2k(src: str) -> List[Finding]:
    findings: List[Finding] = []
    views: Dict[str, str] = {}
    for mode, macros in MODES.items():
        pp, errs = preprocess_conditionals(src, macros)
        if errs:
            findings.append(Finding(f"R1_PP_ERR_{mode}", "; ".join(errs[:5])))
        views[mode] = pp

    # 1. MUSA strict isolation & 2 KiB legacy budget preservation
    for mmode in ("MUSA_DEVICE", "MUSA_CXX_HOST"):
        mv = views[mmode]
        if FN_MIXED2_SEQS8 in mv:
            findings.append(
                Finding(
                    f"R1_MUSA_LEAK_MIXED2_SEQS8_{mmode}",
                    f"HIP-only {FN_MIXED2_SEQS8} leaked into {mmode} view",
                )
            )
        if "imma_route_float_to_sortable_u32" in mv:
            findings.append(
                Finding(
                    f"R1_MUSA_LEAK_ROUTER_PHASE4_{mmode}",
                    f"HIP-only router Phase 4 helper leaked into {mmode} view",
                )
            )

    mdev = views["MUSA_DEVICE"]
    m_exec = extract_function_def(mdev, FN_EXEC_PREQUANT)
    if not m_exec:
        findings.append(Finding("R1_MUSA_EXEC_MISSING", f"{FN_EXEC_PREQUANT} missing from MUSA_DEVICE view"))
    else:
        menv = _parse_constexpr_ints(m_exec, 8)
        if menv.get("kPasses") != 8 or menv.get("kStride") != 64:
            findings.append(
                Finding(
                    "R1_MUSA_EXEC_2K_BROKEN",
                    f"MUSA_DEVICE {FN_EXEC_PREQUANT}<8> must preserve kPasses==8, kStride==64 (got {menv})",
                )
            )
    for kname in FN_MIXED_PREQUANT_ALL:
        kdef = extract_function_def(mdev, kname)
        if not kdef:
            findings.append(Finding("R1_MUSA_MIXED_MISSING", f"{kname} missing from MUSA_DEVICE view"))
            continue
        sx_n = _parse_shared_sx_elems(kdef, 8)
        if sx_n != 512:
            findings.append(
                Finding(
                    "R1_MUSA_MIXED_SX_NOT_2K",
                    f"MUSA_DEVICE {kname}<8> must preserve sx[512] (2048 B), got sx[{sx_n}]",
                )
            )

    # 2. HIP device view: lift R==8 out of 2,048 B (8-pass) to 1-pass (16 KiB) or 2-pass (8 KiB)
    hdev = views["HIP_DEVICE"]

    # 2a. mixed2_seqs8<8>
    h_m2s8 = extract_function_def(hdev, FN_MIXED2_SEQS8)
    if not h_m2s8:
        findings.append(Finding("R1_HIP_MIXED2_SEQS8_MISSING", f"{FN_MIXED2_SEQS8} missing from HIP_DEVICE"))
    else:
        henv2 = _parse_constexpr_ints(h_m2s8, 8)
        kp2 = henv2.get("kPasses")
        ks2 = henv2.get("kStride")
        sx2 = _parse_shared_sx_elems(h_m2s8, 8, henv2)
        if kp2 not in (1, 2):
            findings.append(
                Finding(
                    "R1_HIP_MIXED2_SEQS8_KPASSES",
                    f"HIP {FN_MIXED2_SEQS8}<8> must use kPasses in {{1, 2}} (got kPasses={kp2}, kStride={ks2})",
                )
            )
        if ks2 not in (256, 512) or (kp2 is not None and ks2 is not None and kp2 * ks2 != 512):
            findings.append(
                Finding(
                    "R1_HIP_MIXED2_SEQS8_KSTRIDE",
                    f"HIP {FN_MIXED2_SEQS8}<8> requires kPasses*kStride==512 with kStride in {{256, 512}} (got {kp2}*{ks2})",
                )
            )
        if sx2 is None or (ks2 is not None and sx2 < 8 * ks2) or sx2 > 4096:
            findings.append(
                Finding(
                    "R1_HIP_MIXED2_SEQS8_SX_CAP",
                    f"HIP {FN_MIXED2_SEQS8}<8> sx[{sx2}] must satisfy 8*kStride <= sx <= 4096 uint32_t (<=16 KiB)",
                )
            )

    # 2b. exec_c64_fw256_tile_2048_prequant_rN<8> + ALL 4 callers (mixed2/3/4/5)
    h_exec = extract_function_def(hdev, FN_EXEC_PREQUANT)
    if not h_exec:
        findings.append(Finding("R1_HIP_EXEC_MISSING", f"{FN_EXEC_PREQUANT} missing from HIP_DEVICE"))
    else:
        henv = _parse_constexpr_ints(h_exec, 8)
        kp = henv.get("kPasses")
        ks = henv.get("kStride")
        if kp not in (1, 2):
            findings.append(
                Finding(
                    "R1_HIP_EXEC_KPASSES",
                    f"HIP {FN_EXEC_PREQUANT}<8> must use kPasses in {{1, 2}} (got kPasses={kp}, kStride={ks})",
                )
            )
        if ks not in (256, 512) or (kp is not None and ks is not None and kp * ks != 512):
            findings.append(
                Finding(
                    "R1_HIP_EXEC_KSTRIDE",
                    f"HIP {FN_EXEC_PREQUANT}<8> requires kPasses*kStride==512 with kStride in {{256, 512}} (got {kp}*{ks})",
                )
            )
        need_sx = (8 * ks) if ks is not None else 2048
        for kname in FN_MIXED_PREQUANT_ALL:
            kdef = extract_function_def(hdev, kname)
            if not kdef:
                findings.append(Finding("R1_HIP_MIXED_MISSING", f"{kname} missing from HIP_DEVICE"))
                continue
            sx_n = _parse_shared_sx_elems(kdef, 8)
            if sx_n is None or sx_n < need_sx or sx_n > 4096:
                findings.append(
                    Finding(
                        "R1_HIP_MIXED_CALLER_SX_MISMATCH",
                        f"HIP {kname}<8> declares sx[{sx_n}] but {FN_EXEC_PREQUANT}<8> requires "
                        f">= {need_sx} and <= 4096 uint32_t (SMEM OOB or >16 KiB risk!)",
                    )
                )

    return findings


def audit_r2_router_lds_and_glc(src: str) -> List[Finding]:
    findings: List[Finding] = []
    hdev, errs = preprocess_conditionals(src, MODES["HIP_DEVICE"])
    if errs:
        findings.append(Finding("R2_PP_ERR", "; ".join(errs[:5])))
        return findings

    rdef = extract_function_def(hdev, FN_ROUTER_FAST)
    if not rdef:
        findings.append(Finding("R2_ROUTER_MISSING", f"{FN_ROUTER_FAST} missing from HIP_DEVICE"))
        return findings

    clean = strip_comments(rdef)

    # 1. Static SMEM estimate for R == 8 must be <= 16,384 B (no 16 KiB + extra 100 B cliff!)
    est_bytes, notes = _estimate_shared_bytes_in_func(clean, 8)
    if est_bytes == 0 or est_bytes > 16384:
        findings.append(
            Finding(
                "R2_ROUTER_LDS_EXCEEDS_16K",
                f"HIP {FN_ROUTER_FAST}<*, 8> estimated static LDS={est_bytes} B > 16,384 B "
                f"(4->3 CTA/CU cliff! breakdown: {', '.join(notes)})",
            )
        )

    # 2. Phase 4 cross-CTA rl_out read: forbid bare generic volatile cast (flat=8) AND forbid dropping glc/volatile!
    m_p4 = re.search(r"d_ids_out\s*&&\s*d_wts_out\s*&&\s*d_done_cnt", clean)
    if not m_p4:
        findings.append(Finding("R2_ROUTER_PHASE4_MISSING", "Phase 4 fused Top-8 block missing"))
    else:
        p4 = clean[m_p4.start() :]
        if re.search(r"reinterpret_cast\s*<\s*const\s+volatile\s+float\s*\*\s*>", p4):
            findings.append(
                Finding(
                    "R2_ROUTER_BARE_VOLATILE_FLAT_LEAK",
                    "Phase 4 still uses bare generic `reinterpret_cast<const volatile float*>(...)` "
                    "which lowers to 8x flat_load_dword on gfx1030; use global address space + volatile/glc",
                )
            )
        has_global_coherency = bool(
            re.search(r"HERD_AS_GLOBAL\s*\(\s*const\s+volatile\s+float", p4)
            or re.search(r"address_space\s*\(\s*1\s*\)[^;\n]*volatile|volatile[^;\n]*address_space\s*\(\s*1\s*\)", p4)
            or re.search(r"__builtin_nontemporal_load\s*\(", p4)
            or re.search(r"global_load_dword[^\n]*glc", p4)
            or re.search(r"\b(?:imma|rocm|herd)_[A-Za-z0-9_]*(?:glc|global_volatile|ld_global)[A-Za-z0-9_]*\s*\(", p4)
        )
        if not has_global_coherency:
            findings.append(
                Finding(
                    "R2_ROUTER_MISSING_GLOBAL_GLC_LOAD",
                    "Phase 4 rl_out cross-CTA load lacks global-address-space volatile/glc/nontemporal "
                    "coherency (dropping volatile risks stale L0/L1 reads across CTAs!)",
                )
            )

    # 3. If s_sf was merged into `sm` union (`sm.sf` or `sm.sx`), Phase 0 must retire its reads
    #    with a convergent __syncthreads() before Phase 1 writes `sm.sx` (WAR hazard guard).
    m_sh = re.search(r"imma_block_sum_f_256_shfl\s*\([^,]+,\s*([^)]+)\)", clean)
    if m_sh:
        sf_arg = m_sh.group(1).strip()
        if "sm." in sf_arg:
            # Find text between imma_block_sum_f_256_shfl(...) and first write to `sm.sx[`
            after_sh = clean[m_sh.end() :]
            m_first_sx_write = re.search(r"sm\.sx\s*\[[^\]]+\]\s*=", after_sh)
            if m_first_sx_write:
                between = after_sh[: m_first_sx_write.start()]
                if "__syncthreads()" not in between:
                    findings.append(
                        Finding(
                            "R2_ROUTER_SF_ALIAS_WAR_MISSING",
                            f"imma_block_sum_f_256_shfl aliases `{sf_arg}` inside `sm`, but no "
                            "__syncthreads() WAR barrier separates its reads from Phase 1 `sm.sx` writes",
                        )
                    )

    return findings


# ============================================================================
# R3 Live 256-Thread C++20 ASan+UBSan 0-ULP + Dynamic Barrier Simulator
# ============================================================================

def _collect_extra_device_helpers(hdev: str, extracted_bodies: str, known: set[str]) -> str:
    """Auto-collect any new small __device__ helper functions referenced by extracted kernels."""
    extras: List[str] = []
    seen = set(known)
    queue = re.findall(r"\b((?:imma|rocm|herd)_[A-Za-z0-9_]+)\s*(?:<[^>]+>)?\s*\(", extracted_bodies)
    while queue:
        fn = queue.pop(0)
        if fn in seen:
            continue
        seen.add(fn)
        fdef = extract_function_def(hdev, fn)
        if not fdef or "__global__" in fdef:
            continue
        extras.append(fdef)
        for sub in re.findall(r"\b((?:imma|rocm|herd)_[A-Za-z0-9_]+)\s*(?:<[^>]+>)?\s*\(", fdef):
            if sub not in seen:
                queue.append(sub)
    return "\n\n".join(extras)


def _rewrite_for_cpp20_sim(code: str) -> str:
    """Adapt HIP device attributes & per-CTA __shared__ declarations for multi-thread C++20 CTA sim."""
    s = code
    # Remove address_space(1) attribute only for host g++ simulation (already audited in R2 & R4!)
    s = re.sub(r"__attribute__\s*\(\s*\(\s*address_space\s*\(\s*1\s*\)\s*\)\s*\)", "", s)
    s = re.sub(r"\b__launch_bounds__\s*\([^)]*\)", "", s)
    s = re.sub(r"\b__global__\b", "", s)
    s = re.sub(r"\b__host__\b", "", s)
    s = re.sub(r"\b__device__\b", "", s)
    s = re.sub(r"\b__forceinline__\b", "inline", s)
    s = re.sub(r"\b__restrict__\b", "", s)
    # Turn `__shared__` inside kernels into `static` (shared across all 256 host threads in a CTA!)
    s = re.sub(r"\b__shared__\b", "static", s)
    # Strip #pragma unroll
    s = re.sub(r"(?m)^\s*#\s*pragma\s+unroll[^\n]*$", "", s)
    return s


CPP20_SIM_HARNESS = r"""
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

struct dim3 { unsigned int x = 1, y = 1, z = 1; };
struct uint4 { uint32_t x, y, z, w; };
struct float4 { float x, y, z, w; };
static inline uint4 make_uint4(uint32_t x, uint32_t y, uint32_t z, uint32_t w) { return {x, y, z, w}; }
static inline float4 make_float4(float x, float y, float z, float w) { return {x, y, z, w}; }

#define HERD_AS_GLOBAL(T, ptr) (reinterpret_cast<T*>(ptr))
#define HERD_GLOBAL_PTR(T) T*

#if !defined(__clang__)
template <typename T>
static inline T __builtin_nontemporal_load(const T* p) { return *p; }
#endif

static inline int __float2int_rn(float x) {
    // IEEE round-to-nearest-even matching GPU __float2int_rn
    return static_cast<int>(std::nearbyintf(x));
}
static inline uint32_t __float_as_uint(float f) {
    uint32_t u;
    std::memcpy(&u, &f, sizeof(u));
    return u;
}
static inline float __uint_as_float(uint32_t u) {
    float f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

static inline uint32_t __dp4a(uint32_t a, uint32_t b, uint32_t c) {
    uint32_t s = c;
    s += ((a >>  0) & 0xFFu) * ((b >>  0) & 0xFFu);
    s += ((a >>  8) & 0xFFu) * ((b >>  8) & 0xFFu);
    s += ((a >> 16) & 0xFFu) * ((b >> 16) & 0xFFu);
    s += ((a >> 24) & 0xFFu) * ((b >> 24) & 0xFFu);
    return s;
}

using std::min;
using std::max;

struct ImmaGdnSeqConv4 {
    int n_seq = 0;
    int first0 = 0, rows0 = 0;
    int first1 = 0, rows1 = 0;
    int first2 = 0, rows2 = 0;
    int first3 = 0, rows3 = 0;
    float* past0 = nullptr; float* snap0 = nullptr;
    float* past1 = nullptr; float* snap1 = nullptr;
    float* past2 = nullptr; float* snap2 = nullptr;
    float* past3 = nullptr; float* snap3 = nullptr;
    const uint8_t* d_parity = nullptr;
};

struct ImmaGdnSeqConv8Groups {
    int n_groups = 0;
    int row_base0 = 0, grp_rows0 = 0;
    int row_base1 = 0, grp_rows1 = 0;
    ImmaGdnSeqConv4 grp0{};
    ImmaGdnSeqConv4 grp1{};
};

// Real 256-thread CTA simulator with Wave32 shuffles and dynamic barrier counter.
static thread_local dim3 threadIdx{};
static thread_local dim3 blockIdx{};
static thread_local dim3 gridDim{};
static thread_local dim3 blockDim{};

struct CtaPool {
    static constexpr int kThreads = 256;
    static constexpr int kWarps = 8;

    std::atomic<uint32_t> bar_arrived{0};
    std::atomic<uint32_t> bar_gen{0};
    std::atomic<uint64_t> total_barriers{0};

    // Per-warp Wave32 shuffle mailboxes (two-phase barrier within each 32-lane warp)
    alignas(64) uint32_t shfl_buf[kWarps][32]{};
    std::atomic<uint32_t> w_arr[kWarps];
    std::atomic<uint32_t> w_gen[kWarps];

    // Persistent 256-thread pool
    std::vector<std::thread> workers;
    std::atomic<uint64_t> job_seq{0};
    std::atomic<uint32_t> job_done{0};
    std::atomic<bool> stop{false};
    std::function<void()> cur_fn;
    dim3 cur_bid{}, cur_gdim{};

    CtaPool() {
        for (int w = 0; w < kWarps; ++w) {
            w_arr[w].store(0);
            w_gen[w].store(0);
        }
        workers.reserve(kThreads);
        for (int t = 0; t < kThreads; ++t) {
            workers.emplace_back([this, t]() {
                uint64_t seen = 0;
                while (true) {
                    uint64_t s = job_seq.load(std::memory_order_acquire);
                    while (s == seen) {
                        if (stop.load(std::memory_order_acquire)) return;
                        std::this_thread::yield();
                        s = job_seq.load(std::memory_order_acquire);
                    }
                    seen = s;
                    if (stop.load(std::memory_order_acquire)) return;
                    threadIdx = {unsigned(t), 0u, 0u};
                    blockIdx = cur_bid;
                    gridDim = cur_gdim;
                    blockDim = {unsigned(kThreads), 1u, 1u};
                    cur_fn();
                    job_done.fetch_add(1u, std::memory_order_release);
                }
            });
        }
    }

    ~CtaPool() {
        stop.store(true, std::memory_order_release);
        job_seq.fetch_add(1u, std::memory_order_release);
        for (auto& th : workers) th.join();
    }

    uint64_t run_cta(dim3 bid, dim3 gdim, const std::function<void()>& fn) {
        total_barriers.store(0, std::memory_order_relaxed);
        cur_bid = bid;
        cur_gdim = gdim;
        cur_fn = fn;
        job_done.store(0u, std::memory_order_release);
        job_seq.fetch_add(1u, std::memory_order_release);
        while (job_done.load(std::memory_order_acquire) < unsigned(kThreads)) {
            std::this_thread::yield();
        }
        return total_barriers.load(std::memory_order_relaxed);
    }

    void barrier() {
        uint32_t g = bar_gen.load(std::memory_order_acquire);
        if (bar_arrived.fetch_add(1u, std::memory_order_acq_rel) + 1u == unsigned(kThreads)) {
            bar_arrived.store(0u, std::memory_order_relaxed);
            total_barriers.fetch_add(1u, std::memory_order_relaxed);
            bar_gen.store(g + 1u, std::memory_order_release);
        } else {
            while (bar_gen.load(std::memory_order_acquire) == g) {
                std::this_thread::yield();
            }
        }
    }

    void warp_barrier(int w) {
        uint32_t g = w_gen[w].load(std::memory_order_acquire);
        if (w_arr[w].fetch_add(1u, std::memory_order_acq_rel) + 1u == 32u) {
            w_arr[w].store(0u, std::memory_order_relaxed);
            w_gen[w].store(g + 1u, std::memory_order_release);
        } else {
            while (w_gen[w].load(std::memory_order_acquire) == g) {
                std::this_thread::yield();
            }
        }
    }

    uint32_t shfl_xor_u32(uint32_t val, int mask) {
        const int tid = int(threadIdx.x);
        const int w = tid >> 5;
        const int lane = tid & 31;
        shfl_buf[w][lane] = val;
        warp_barrier(w);
        const uint32_t res = shfl_buf[w][lane ^ mask];
        warp_barrier(w);
        return res;
    }
};

static CtaPool* g_pool = nullptr;

static inline void __syncthreads() { g_pool->barrier(); }
static inline void __threadfence() { std::atomic_thread_fence(std::memory_order_seq_cst); }
static inline uint32_t atomicAdd(uint32_t* addr, uint32_t val) {
    return __atomic_fetch_add(addr, val, __ATOMIC_SEQ_CST);
}

static inline uint32_t __shfl_xor_sync(uint32_t, uint32_t v, int mask, int = 32) {
    return g_pool->shfl_xor_u32(v, mask);
}
static inline int __shfl_xor_sync(uint32_t, int v, int mask, int = 32) {
    return static_cast<int>(g_pool->shfl_xor_u32(static_cast<uint32_t>(v), mask));
}
static inline float __shfl_xor_sync(uint32_t, float v, int mask, int = 32) {
    return __uint_as_float(g_pool->shfl_xor_u32(__float_as_uint(v), mask));
}
static inline uint32_t __shfl_xor(uint32_t v, int mask, int = 32) { return __shfl_xor_sync(0xffffffffu, v, mask); }
static inline int __shfl_xor(int v, int mask, int = 32) { return __shfl_xor_sync(0xffffffffu, v, mask); }
static inline float __shfl_xor(float v, int mask, int = 32) { return __shfl_xor_sync(0xffffffffu, v, mask); }

static inline float imma_block_sum_f_256_shfl(float v, float* sw) {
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

static inline void imma_reduce4_u32_pair_smem(unsigned int& a, unsigned int& b, uint32_t* s512) {
    (void)s512;
    a += __shfl_xor_sync(0xffffffffu, a, 1);
    a += __shfl_xor_sync(0xffffffffu, a, 2);
    b += __shfl_xor_sync(0xffffffffu, b, 1);
    b += __shfl_xor_sync(0xffffffffu, b, 2);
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

static inline uint32_t imma_route_float_to_sortable_u32(float f) {
    const uint32_t u = __float_as_uint(f + 0.0f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

static inline float imma_route_sortable_u32_to_float(uint32_t s) {
    const uint32_t u = (s & 0x80000000u) ? (s & 0x7fffffffu) : ~s;
    return __uint_as_float(u);
}

// ---- Extracted REAL imma_repack.hip kernels ----
__EXTRACTED_KERNELS__
// ---- End extracted kernels ----

static uint32_t splitmix32(uint32_t& st) {
    uint32_t z = (st += 0x9E3779B9u);
    z = (z ^ (z >> 16)) * 0x85EBCA6Bu;
    z = (z ^ (z >> 13)) * 0xC2B2AE35u;
    return z ^ (z >> 16);
}
static float rand_sym(uint32_t& st, float amp) {
    return (float(splitmix32(st) & 0xFFFFFFu) / float(0x800000u) - 1.0f) * amp;
}
static bool bits_eq_f(float a, float b) {
    uint32_t ua, ub;
    std::memcpy(&ua, &a, 4);
    std::memcpy(&ub, &b, 4);
    return ua == ub;
}

// Pack Contig64 U4 matrix (n_in=2048, n_out=n_pad) into exact layout read by kernels.
struct PackedMat {
    std::vector<uint8_t> buf;
    size_t scales_off = 0;
    size_t wsums_off = 0;
    int n_out = 0;
    int n_pad = 0;
    bool is_u4 = false;
    // Reference integer codes [row][2048] (0..15 for U4, 0..255 for U8)
    std::vector<uint8_t> ref_codes;
    std::vector<float> ref_scales;
    std::vector<uint32_t> ref_wsums;
};

static PackedMat make_packed_u4(int n_out, uint32_t& rng) {
    PackedMat m;
    m.n_out = n_out;
    m.n_pad = ((n_out + 63) / 64) * 64;
    m.is_u4 = true;
    const int nb = m.n_pad / 64;
    const size_t codes_b = size_t(nb) * 16u * 256u * 16u; // nb * k128(16) * 256 * sizeof(uint4)
    m.scales_off = (codes_b + 15u) & ~size_t(15u);
    m.wsums_off = (m.scales_off + size_t(m.n_pad) * 4u + 15u) & ~size_t(15u);
    const size_t total_b = m.wsums_off + size_t(m.n_pad) * 4u;
    m.buf.assign(total_b, 0u);
    m.ref_codes.assign(size_t(m.n_pad) * 2048u, 8u);
    m.ref_scales.assign(size_t(m.n_pad), 0.0f);
    m.ref_wsums.assign(size_t(m.n_pad), 0u);

    auto* u4 = reinterpret_cast<uint4*>(m.buf.data());
    auto* sc = reinterpret_cast<float*>(m.buf.data() + m.scales_off);
    auto* ws = reinterpret_cast<uint32_t*>(m.buf.data() + m.wsums_off);

    for (int r = 0; r < m.n_pad; ++r) {
        sc[r] = (r < n_out) ? (0.01f + 0.03f * std::fabs(rand_sym(rng, 1.0f))) : 0.0f;
        m.ref_scales[r] = sc[r];
        uint32_t wsu = 0u;
        for (int c = 0; c < 2048; ++c) {
            uint8_t q = uint8_t(splitmix32(rng) & 15u);
            m.ref_codes[size_t(r) * 2048u + size_t(c)] = q;
            wsu += q;
        }
        ws[r] = wsu;
        m.ref_wsums[r] = wsu;
    }
    // Pack into U4 layout: blk=r/64, r64=r%64, kt=0..15, tid=r64*4+k4, word j=0..3:
    // lo nibble -> sx[kt*32 + j*8 + k4] (bytes c = (kt*32 + j*8 + k4)*4 + b)
    // hi nibble -> sx[kt*32 + j*8 + k4 + 4] (bytes c = (kt*32 + j*8 + k4 + 4)*4 + b)
    for (int blk = 0; blk < nb; ++blk) {
        for (int kt = 0; kt < 16; ++kt) {
            for (int r64 = 0; r64 < 64; ++r64) {
                const int r = blk * 64 + r64;
                for (int k4 = 0; k4 < 4; ++k4) {
                    const int tid = r64 * 4 + k4;
                    uint32_t words[4] = {};
                    for (int j = 0; j < 4; ++j) {
                        const int wlo_idx = kt * 32 + j * 8 + k4;
                        const int whi_idx = wlo_idx + 4;
                        uint32_t ww = 0u;
                        for (int b = 0; b < 4; ++b) {
                            uint32_t qlo = m.ref_codes[size_t(r) * 2048u + size_t(wlo_idx * 4 + b)];
                            uint32_t qhi = m.ref_codes[size_t(r) * 2048u + size_t(whi_idx * 4 + b)];
                            ww |= ((qlo & 15u) | ((qhi & 15u) << 4)) << (b * 8);
                        }
                        words[j] = ww;
                    }
                    u4[(size_t(blk) * 16u + size_t(kt)) * 256u + size_t(tid)] =
                        make_uint4(words[0], words[1], words[2], words[3]);
                }
            }
        }
    }
    return m;
}

static PackedMat make_packed_u8(int n_out, uint32_t& rng, bool make_ties = false) {
    PackedMat m;
    m.n_out = n_out;
    m.n_pad = ((n_out + 63) / 64) * 64;
    m.is_u4 = false;
    const int nb = m.n_pad / 64;
    const size_t codes_b = size_t(nb) * 32u * 256u * 16u; // nb * k64(32) * 256 * sizeof(uint4)
    m.scales_off = (codes_b + 15u) & ~size_t(15u);
    m.wsums_off = (m.scales_off + size_t(m.n_pad) * 4u + 15u) & ~size_t(15u);
    const size_t total_b = m.wsums_off + size_t(m.n_pad) * 4u;
    m.buf.assign(total_b, 0u);
    m.ref_codes.assign(size_t(m.n_pad) * 2048u, 128u);
    m.ref_scales.assign(size_t(m.n_pad), 0.0f);
    m.ref_wsums.assign(size_t(m.n_pad), 0u);

    auto* u4 = reinterpret_cast<uint4*>(m.buf.data());
    auto* sc = reinterpret_cast<float*>(m.buf.data() + m.scales_off);
    auto* ws = reinterpret_cast<uint32_t*>(m.buf.data() + m.wsums_off);

    for (int r = 0; r < m.n_pad; ++r) {
        sc[r] = (r < n_out) ? (0.005f + 0.02f * std::fabs(rand_sym(rng, 1.0f))) : 0.0f;
        m.ref_scales[r] = sc[r];
        uint32_t wsu = 0u;
        for (int c = 0; c < 2048; ++c) {
            uint8_t q = uint8_t(1u + (splitmix32(rng) % 255u));
            m.ref_codes[size_t(r) * 2048u + size_t(c)] = q;
            wsu += q;
        }
        ws[r] = wsu;
        m.ref_wsums[r] = wsu;
    }
    if (make_ties && n_out >= 16) {
        // Force exact ties across groups of experts (even & odd IDs, high & low IDs)
        // so tie-break (smaller ID wins) and post-softmax parity filter are maximally stressed.
        int tie_groups[3][3] = {{3, 19, 131}, {6, 42, 198}, {11, 77, 145}};
        for (int g = 0; g < 3; ++g) {
            int src = tie_groups[g][0];
            if (src >= n_out) continue;
            // Boost src scale so tied experts land inside Top-8!
            sc[src] = 0.09f - 0.01f * float(g);
            m.ref_scales[src] = sc[src];
            for (int t = 1; t < 3; ++t) {
                int dst = tie_groups[g][t];
                if (dst >= n_out) continue;
                sc[dst] = sc[src];
                m.ref_scales[dst] = sc[src];
                ws[dst] = ws[src];
                m.ref_wsums[dst] = ws[src];
                std::memcpy(&m.ref_codes[size_t(dst) * 2048u], &m.ref_codes[size_t(src) * 2048u], 2048u);
            }
        }
    }
    // Pack into U8 layout: blk=r/64, r64=r%64, kt=0..31, tid=r64*4+k4, word j=0..3 -> sx[kt*16 + j*4 + k4]
    for (int blk = 0; blk < nb; ++blk) {
        for (int kt = 0; kt < 32; ++kt) {
            for (int r64 = 0; r64 < 64; ++r64) {
                const int r = blk * 64 + r64;
                for (int k4 = 0; k4 < 4; ++k4) {
                    const int tid = r64 * 4 + k4;
                    uint32_t words[4] = {};
                    for (int j = 0; j < 4; ++j) {
                        const int w_idx = kt * 16 + j * 4 + k4;
                        uint32_t ww = 0u;
                        for (int b = 0; b < 4; ++b) {
                            uint32_t q = m.ref_codes[size_t(r) * 2048u + size_t(w_idx * 4 + b)];
                            ww |= q << (b * 8);
                        }
                        words[j] = ww;
                    }
                    u4[(size_t(blk) * 32u + size_t(kt)) * 256u + size_t(tid)] =
                        make_uint4(words[0], words[1], words[2], words[3]);
                }
            }
        }
    }
    return m;
}

static float ref_dot(const PackedMat& m, int mr, const uint32_t* x_u32_row, float x_sc, uint32_t x_su, float out_scale) {
    uint32_t dot_u = 0u;
    for (int w = 0; w < 512; ++w) {
        uint32_t xw = x_u32_row[w];
        for (int b = 0; b < 4; ++b) {
            uint32_t xv = (xw >> (b * 8)) & 0xFFu;
            uint32_t wv = m.ref_codes[size_t(mr) * 2048u + size_t(w * 4 + b)];
            dot_u += xv * wv;
        }
    }
    const float ws = m.ref_scales[mr] * out_scale;
    const uint32_t wsu = m.ref_wsums[mr];
    const int32_t sd = m.is_u4
        ? int32_t(dot_u - (wsu << 7) - (x_su << 3) + (2048u << 10))
        : int32_t(dot_u - ((wsu + x_su) << 7) + 2048u * 16384u);
    return float(sd) * (ws * x_sc);
}

static void make_prequant_x(int rows, uint32_t& rng, int zero_row,
                            std::vector<uint32_t>& x_u32,
                            std::vector<float>& x_sc,
                            std::vector<uint32_t>& x_su) {
    x_u32.assign(size_t(rows) * 512u, 0x80808080u);
    x_sc.assign(size_t(rows), 0.0f);
    x_su.assign(size_t(rows), 2048u * 128u);
    for (int r = 0; r < rows; ++r) {
        if (r == zero_row) continue;
        x_sc[r] = 0.02f + 0.05f * std::fabs(rand_sym(rng, 1.0f));
        uint32_t su = 0u;
        for (int w = 0; w < 512; ++w) {
            uint32_t packed = 0u;
            for (int b = 0; b < 4; ++b) {
                int q = int(splitmix32(rng) % 255u) - 127;
                uint32_t u = uint32_t(q + 128);
                su += u;
                packed |= u << (b * 8);
            }
            x_u32[size_t(r) * 512u + size_t(w)] = packed;
        }
        x_su[r] = su;
    }
}

// ---- Test Group A: imma_mixed2_u4u8_prequant_gdn_conv_seqs8_hip_kernel<8> ----
static int test_mixed2_seqs8() {
    uint32_t rng = 0x17C00001u;
    const int conv_dim = 128;  // 2 blocks of 64 -> tests conv_dim & gate blocks (nb_wqkv=3 -> blk 0,1 conv, blk 2 gate, blk 3 ba)
    const int wqkv_n_out = 192;
    const int nb_wqkv = 3;
    const int v_heads = 16;
    const int ba_n_out = 32; // 16 beta + 16 alpha

    PackedMat wqkv = make_packed_u4(wqkv_n_out, rng);
    PackedMat ba = make_packed_u8(ba_n_out, rng);
    const float wqkv_os = -0.375f;
    const float ba_os = 0.625f;

    std::vector<float> conv_w(size_t(conv_dim) * 4u);
    for (auto& v : conv_w) v = rand_sym(rng, 0.5f);
    std::vector<float> dt(static_cast<size_t>(v_heads)), a_vec(static_cast<size_t>(v_heads));
    for (int h = 0; h < v_heads; ++h) {
        // Force half heads into g > 20.0f softplus saturation and half into g <= 20.0f!
        dt[h] = (h & 1) ? 24.5f : rand_sym(rng, 2.0f);
        a_vec[h] = -0.1f - 0.3f * std::fabs(rand_sym(rng, 1.0f));
    }

    // 2 groups: grp0 has 5 rows (2 seqs: 2+3 rows, parity flip 0/1), grp1 has 8 rows (4 seqs: 2+2+2+2, parity flip 1/0/1/0)
    // Plus a degenerate grp_rows=1 run!
    struct Case { const char* tag; int total_rows; int n_groups; int rb0; int gr0; int rb1; int gr1; int zero_row; };
    Case cases[] = {
        {"M2S8_2GRP_5_8", 13, 2, 0, 5, 5, 8, 2},
        {"M2S8_1GRP_1ROW", 1, 1, 0, 1, 0, 0, -1},
    };
    for (const auto& c : cases) {
        std::vector<uint32_t> x_u32, x_su;
        std::vector<float> x_sc;
        make_prequant_x(c.total_rows, rng, c.zero_row, x_u32, x_sc, x_su);

        const size_t kCanary = 16;
        const float kSent = __uint_as_float(0x5A5A5A5Au);
        std::vector<float> qkv_gate(size_t(c.total_rows) * wqkv_n_out + 2 * kCanary, kSent);
        std::vector<float> qkv_out(size_t(c.total_rows) * conv_dim + 2 * kCanary, kSent);
        std::vector<float> alpha_out(size_t(c.total_rows) * v_heads + 2 * kCanary, kSent);
        std::vector<float> beta_out(size_t(c.total_rows) * v_heads + 2 * kCanary, kSent);

        // Past & snap states for up to 8 seqs
        std::vector<std::vector<float>> past(8, std::vector<float>(size_t(conv_dim) * 3u));
        std::vector<std::vector<float>> snap(8, std::vector<float>(size_t(conv_dim) * 3u));
        for (int s = 0; s < 8; ++s) {
            for (auto& v : past[s]) v = rand_sym(rng, 1.2f);
            for (auto& v : snap[s]) v = rand_sym(rng, 1.2f);
        }
        auto past_ref = past;
        auto snap_ref = snap;
        uint8_t par0[4] = {0, 1, 0, 0};
        uint8_t par1[4] = {1, 0, 1, 0};

        ImmaGdnSeqConv8Groups groups{};
        groups.n_groups = c.n_groups;
        groups.row_base0 = c.rb0; groups.grp_rows0 = c.gr0;
        groups.row_base1 = c.rb1; groups.grp_rows1 = c.gr1;
        if (c.gr0 == 1) {
            groups.grp0.n_seq = 1;
            groups.grp0.first0 = 0; groups.grp0.rows0 = 1;
            groups.grp0.past0 = past[0].data(); groups.grp0.snap0 = snap[0].data();
            groups.grp0.d_parity = par0;
        } else {
            groups.grp0.n_seq = 2;
            groups.grp0.first0 = 0; groups.grp0.rows0 = 2; groups.grp0.past0 = past[0].data(); groups.grp0.snap0 = snap[0].data();
            groups.grp0.first1 = 2; groups.grp0.rows1 = 3; groups.grp0.past1 = past[1].data(); groups.grp0.snap1 = snap[1].data();
            groups.grp0.d_parity = par0;
            groups.grp1.n_seq = 4;
            groups.grp1.first0 = 0; groups.grp1.rows0 = 2; groups.grp1.past0 = past[2].data(); groups.grp1.snap0 = snap[2].data();
            groups.grp1.first1 = 2; groups.grp1.rows1 = 2; groups.grp1.past1 = past[3].data(); groups.grp1.snap1 = snap[3].data();
            groups.grp1.first2 = 4; groups.grp1.rows2 = 2; groups.grp1.past2 = past[4].data(); groups.grp1.snap2 = snap[4].data();
            groups.grp1.first3 = 6; groups.grp1.rows3 = 2; groups.grp1.past3 = past[5].data(); groups.grp1.snap3 = snap[5].data();
            groups.grp1.d_parity = par1;
        }

        uint64_t max_bar_wqkv = 0, max_bar_ba = 0;
        for (int gy = 0; gy < c.n_groups; ++gy) {
            for (int blk = 0; blk <= nb_wqkv; ++blk) {
                uint64_t nb = g_pool->run_cta(
                    {unsigned(blk), unsigned(gy), 0u},
                    {unsigned(nb_wqkv + 1), unsigned(c.n_groups), 1u},
                    [&]() {
                        imma_mixed2_u4u8_prequant_gdn_conv_seqs8_hip_kernel<8>(
                            x_u32.data(), x_sc.data(), x_su.data(),
                            wqkv.buf.data(), wqkv.scales_off, wqkv.wsums_off, wqkv_n_out, nb_wqkv, wqkv_os,
                            ba.buf.data(), ba.scales_off, ba.wsums_off, ba_n_out, ba_os,
                            qkv_gate.data() + kCanary,
                            conv_w.data(), groups,
                            qkv_out.data() + kCanary,
                            dt.data(), a_vec.data(),
                            alpha_out.data() + kCanary, beta_out.data() + kCanary,
                            conv_dim, v_heads);
                    });
                if (blk == nb_wqkv) max_bar_ba = std::max(max_bar_ba, nb);
                else max_bar_wqkv = std::max(max_bar_wqkv, nb);
            }
        }

        // Dynamic barrier hard gate (baseline 8-pass is wqkv=17, ba=15; 1-pass is 3/1, 2-pass is 5/3)
        if (max_bar_wqkv > 5 || max_bar_ba > 3) {
            std::fprintf(stderr, "R3_MIXED2_SEQS8_DYN_BAR[%s]: wqkv_bar=%llu (need<=5), ba_bar=%llu (need<=3)\n",
                         c.tag, (unsigned long long)max_bar_wqkv, (unsigned long long)max_bar_ba);
            return 1;
        }

        // Verify output canaries untouched
        auto check_canary = [&](const std::vector<float>& v, const char* nm) -> bool {
            for (size_t i = 0; i < kCanary; ++i) {
                if (!bits_eq_f(v[i], kSent) || !bits_eq_f(v[v.size() - 1 - i], kSent)) {
                    std::fprintf(stderr, "R3_MIXED2_SEQS8_CANARY[%s]: %s corrupted at %zu\n", c.tag, nm, i);
                    return false;
                }
            }
            return true;
        };
        if (!check_canary(qkv_gate, "qkv_gate") || !check_canary(qkv_out, "qkv_out") ||
            !check_canary(alpha_out, "alpha_out") || !check_canary(beta_out, "beta_out")) return 1;

        // Golden reference check (0-ULP bit-exact!)
        for (int gr = 0; gr < c.total_rows; ++gr) {
            // beta & alpha
            for (int r64 = 0; r64 < ba_n_out; ++r64) {
                float vb = ref_dot(ba, r64, &x_u32[size_t(gr) * 512u], x_sc[gr], x_su[gr], ba_os);
                if (r64 < v_heads) {
                    float exp_b = 1.0f / (1.0f + std::exp(-vb));
                    float got_b = beta_out[kCanary + size_t(gr) * v_heads + r64];
                    if (!bits_eq_f(got_b, exp_b)) {
                        std::fprintf(stderr, "R3_MIXED2_SEQS8_BETA_ULP[%s]: r=%d h=%d got=%.9g exp=%.9g\n",
                                     c.tag, gr, r64, got_b, exp_b);
                        return 1;
                    }
                } else {
                    int h = r64 - v_heads;
                    float g = vb + dt[h];
                    float exp_a = std::exp((g > 20.0f ? g : std::log(1.0f + std::exp(g))) * a_vec[h]);
                    float got_a = alpha_out[kCanary + size_t(gr) * v_heads + h];
                    if (!bits_eq_f(got_a, exp_a)) {
                        std::fprintf(stderr, "R3_MIXED2_SEQS8_ALPHA_ULP[%s]: r=%d h=%d got=%.9g exp=%.9g\n",
                                     c.tag, gr, h, got_a, exp_a);
                        return 1;
                    }
                }
            }
            // gate region [conv_dim .. wqkv_n_out)
            for (int mr = conv_dim; mr < wqkv_n_out; ++mr) {
                float exp_v = ref_dot(wqkv, mr, &x_u32[size_t(gr) * 512u], x_sc[gr], x_su[gr], wqkv_os);
                float got_v = qkv_gate[kCanary + size_t(gr) * wqkv_n_out + mr];
                if (!bits_eq_f(got_v, exp_v)) {
                    std::fprintf(stderr, "R3_MIXED2_SEQS8_GATE_ULP[%s]: r=%d mr=%d got=%.9g exp=%.9g\n",
                                 c.tag, gr, mr, got_v, exp_v);
                    return 1;
                }
            }
        }
        // conv4 + SiLU + past/snap check
        auto check_group_conv = [&](int rb, const ImmaGdnSeqConv4& gsc, int s_off) -> bool {
            int firsts[4] = {gsc.first0, gsc.first1, gsc.first2, gsc.first3};
            int cnts[4] = {gsc.rows0, gsc.rows1, gsc.rows2, gsc.rows3};
            for (int s = 0; s < gsc.n_seq; ++s) {
                bool flip = (gsc.d_parity != nullptr) && (gsc.d_parity[s] != 0u);
                auto& cur_p = flip ? snap_ref[s_off + s] : past_ref[s_off + s];
                auto& alt_p = flip ? past_ref[s_off + s] : snap_ref[s_off + s];
                auto& got_past = past[s_off + s];
                auto& got_snap = snap[s_off + s];
                for (int mr = 0; mr < conv_dim; ++mr) {
                    float wc0 = conv_w[mr * 4 + 0], wc1 = conv_w[mr * 4 + 1], wc2 = conv_w[mr * 4 + 2], wc3 = conv_w[mr * 4 + 3];
                    float s0 = cur_p[mr * 3 + 0], s1 = cur_p[mr * 3 + 1], s2 = cur_p[mr * 3 + 2];
                    for (int r = 0; r < cnts[s]; ++r) {
                        int gr = rb + firsts[s] + r;
                        float vr = ref_dot(wqkv, mr, &x_u32[size_t(gr) * 512u], x_sc[gr], x_su[gr], wqkv_os);
                        float sum = s0 * wc0 + s1 * wc1 + s2 * wc2 + vr * wc3;
                        s0 = s1; s1 = s2; s2 = vr;
                        if (r == 0 && (gsc.d_parity == nullptr || cnts[s] == 2)) {
                            alt_p[mr * 3 + 0] = s0; alt_p[mr * 3 + 1] = s1; alt_p[mr * 3 + 2] = s2;
                        }
                        float exp_q = sum * (1.0f / (1.0f + std::exp(-sum)));
                        float got_q = qkv_out[kCanary + size_t(gr) * conv_dim + mr];
                        if (!bits_eq_f(got_q, exp_q)) {
                            std::fprintf(stderr, "R3_MIXED2_SEQS8_CONV_ULP[%s]: r=%d mr=%d got=%.9g exp=%.9g\n",
                                         c.tag, gr, mr, got_q, exp_q);
                            return false;
                        }
                    }
                    cur_p[mr * 3 + 0] = s0; cur_p[mr * 3 + 1] = s1; cur_p[mr * 3 + 2] = s2;
                }
                if (std::memcmp(got_past.data(), past_ref[s_off + s].data(), got_past.size() * 4u) != 0 ||
                    std::memcmp(got_snap.data(), snap_ref[s_off + s].data(), got_snap.size() * 4u) != 0) {
                    std::fprintf(stderr, "R3_MIXED2_SEQS8_STATE_MISMATCH[%s]: seq=%d\n", c.tag, s_off + s);
                    return false;
                }
            }
            return true;
        };
        if (!check_group_conv(c.rb0, groups.grp0, 0)) return 1;
        if (c.n_groups > 1 && !check_group_conv(c.rb1, groups.grp1, 2)) return 1;
    }
    return 0;
}

// ---- Test Group B: ALL FOUR imma_mixed{2,3,4,5}_u4u8_prequant_rN_kernel<8> ----
static int test_mixed2345_prequant() {
    uint32_t rng = 0x17C00002u;
    PackedMat m0 = make_packed_u4(67, rng);   // non-64-multiple logical_n_out (2 blocks)
    PackedMat m1 = make_packed_u8(64, rng);   // U8 (1 block)
    PackedMat m2 = make_packed_u4(131, rng);  // non-64-multiple (3 blocks)
    PackedMat m3 = make_packed_u8(61, rng);   // non-64-multiple U8 (1 block)
    PackedMat m4 = make_packed_u4(64, rng);   // U4 (1 block)
    const PackedMat* mats[5] = {&m0, &m1, &m2, &m3, &m4};
    const float oscales[5] = {1.0f, -0.5f, 0.25f, -1.25f, 0.75f};
    const int nbs[5] = {m0.n_pad / 64, m1.n_pad / 64, m2.n_pad / 64, m3.n_pad / 64, m4.n_pad / 64};

    int row_list[] = {1, 5, 8, 13, 16};
    const size_t kCanary = 16;
    const float kSent = __uint_as_float(0x5A5A5A5Au);

    for (int count = 2; count <= 5; ++count) {
        int total_nb = 0;
        for (int i = 0; i < count; ++i) total_nb += nbs[i];
        // Exercise all row counts for mixed5, and boundary row counts {5, 13} for mixed2/3/4
        for (int ri = 0; ri < 5; ++ri) {
            int rows = row_list[ri];
            if (count < 5 && rows != 5 && rows != 13) continue;
            std::vector<uint32_t> x_u32, x_su;
            std::vector<float> x_sc;
            make_prequant_x(rows, rng, (rows >= 5) ? 3 : -1, x_u32, x_sc, x_su);

            std::vector<std::vector<float>> ys(count);
            for (int i = 0; i < count; ++i) {
                ys[i].assign(size_t(rows) * size_t(mats[i]->n_out) + 2 * kCanary, kSent);
            }
            const int grid_y = (rows + 7) / 8;
            uint64_t max_bar = 0;
            for (int gy = 0; gy < grid_y; ++gy) {
                for (int blk = 0; blk < total_nb; ++blk) {
                    uint64_t nb = g_pool->run_cta(
                        {unsigned(blk), unsigned(gy), 0u},
                        {unsigned(total_nb), unsigned(grid_y), 1u},
                        [&]() {
                            if (count == 2) {
                                imma_mixed2_u4u8_prequant_rN_kernel<8>(
                                    x_u32.data(), x_sc.data(), x_su.data(), rows,
                                    m0.buf.data(), m0.scales_off, m0.wsums_off, ys[0].data() + kCanary, m0.n_out, nbs[0], oscales[0], m0.is_u4,
                                    m1.buf.data(), m1.scales_off, m1.wsums_off, ys[1].data() + kCanary, m1.n_out, nbs[1], oscales[1], m1.is_u4);
                            } else if (count == 3) {
                                imma_mixed3_u4u8_prequant_rN_kernel<8>(
                                    x_u32.data(), x_sc.data(), x_su.data(), rows,
                                    m0.buf.data(), m0.scales_off, m0.wsums_off, ys[0].data() + kCanary, m0.n_out, nbs[0], oscales[0], m0.is_u4,
                                    m1.buf.data(), m1.scales_off, m1.wsums_off, ys[1].data() + kCanary, m1.n_out, nbs[1], oscales[1], m1.is_u4,
                                    m2.buf.data(), m2.scales_off, m2.wsums_off, ys[2].data() + kCanary, m2.n_out, nbs[2], oscales[2], m2.is_u4);
                            } else if (count == 4) {
                                imma_mixed4_u4u8_prequant_rN_kernel<8>(
                                    x_u32.data(), x_sc.data(), x_su.data(), rows,
                                    m0.buf.data(), m0.scales_off, m0.wsums_off, ys[0].data() + kCanary, m0.n_out, nbs[0], oscales[0], m0.is_u4,
                                    m1.buf.data(), m1.scales_off, m1.wsums_off, ys[1].data() + kCanary, m1.n_out, nbs[1], oscales[1], m1.is_u4,
                                    m2.buf.data(), m2.scales_off, m2.wsums_off, ys[2].data() + kCanary, m2.n_out, nbs[2], oscales[2], m2.is_u4,
                                    m3.buf.data(), m3.scales_off, m3.wsums_off, ys[3].data() + kCanary, m3.n_out, nbs[3], oscales[3], m3.is_u4);
                            } else {
                                imma_mixed5_u4u8_prequant_rN_kernel<8>(
                                    x_u32.data(), x_sc.data(), x_su.data(), rows,
                                    m0.buf.data(), m0.scales_off, m0.wsums_off, ys[0].data() + kCanary, m0.n_out, nbs[0], oscales[0], m0.is_u4,
                                    m1.buf.data(), m1.scales_off, m1.wsums_off, ys[1].data() + kCanary, m1.n_out, nbs[1], oscales[1], m1.is_u4,
                                    m2.buf.data(), m2.scales_off, m2.wsums_off, ys[2].data() + kCanary, m2.n_out, nbs[2], oscales[2], m2.is_u4,
                                    m3.buf.data(), m3.scales_off, m3.wsums_off, ys[3].data() + kCanary, m3.n_out, nbs[3], oscales[3], m3.is_u4,
                                    m4.buf.data(), m4.scales_off, m4.wsums_off, ys[4].data() + kCanary, m4.n_out, nbs[4], oscales[4], m4.is_u4);
                            }
                        });
                    max_bar = std::max(max_bar, nb);
                }
            }
            // Baseline 8-pass has 16 dynamic barriers; 1-pass has <=2, 2-pass has <=4.
            if (max_bar > 4) {
                std::fprintf(stderr, "R3_MIXED%d_PREQUANT_DYN_BAR[rows=%d]: bar=%llu (need<=4)\n",
                             count, rows, (unsigned long long)max_bar);
                return 1;
            }
            for (int i = 0; i < count; ++i) {
                for (size_t c = 0; c < kCanary; ++c) {
                    if (!bits_eq_f(ys[i][c], kSent) || !bits_eq_f(ys[i][ys[i].size() - 1 - c], kSent)) {
                        std::fprintf(stderr, "R3_MIXED%d_CANARY[rows=%d,m=%d]\n", count, rows, i);
                        return 1;
                    }
                }
                for (int r = 0; r < rows; ++r) {
                    for (int mr = 0; mr < mats[i]->n_out; ++mr) {
                        float exp_v = ref_dot(*mats[i], mr, &x_u32[size_t(r) * 512u], x_sc[r], x_su[r], oscales[i]);
                        float got_v = ys[i][kCanary + size_t(r) * size_t(mats[i]->n_out) + size_t(mr)];
                        if (!bits_eq_f(got_v, exp_v)) {
                            std::fprintf(stderr, "R3_MIXED%d_ULP[rows=%d,m=%d,r=%d,mr=%d]: got=%.9g exp=%.9g\n",
                                         count, rows, i, r, mr, got_v, exp_v);
                            return 1;
                        }
                    }
                }
            }
        }
    }
    return 0;
}

// ---- Test Group C: imma_u8_router_shgate_fast_rN_kernel<{true,false}, 8> ----
static void ref_router_row(const PackedMat& w_router, const std::vector<float>& w_shgate_f32,
                           const float* xn_row, float router_scale, int n_expert, int parity_rank,
                           std::vector<uint32_t>& exp_xu, float& exp_xsc, uint32_t& exp_xsu,
                           float& exp_sg, std::vector<float>& exp_rl,
                           int32_t exp_ids[8], float exp_wts[8]) {
    // ShGate matching kernel reduction tree (8 warps x 32 lanes, exact float addition order)
    float wsum[8] = {};
    for (int w = 0; w < 8; ++w) {
        float lane_acc[32] = {};
        for (int l = 0; l < 32; ++l) {
            int tid = w * 32 + l;
            // BF16 path sums contiguous 8 floats [8*tid .. 8*tid+7]; F32 path sums [4*tid..4*tid+3] + [1024+4*tid..+3]
            (void)tid;
        }
        (void)lane_acc;
        (void)wsum;
    }
    (void)w_shgate_f32;
    (void)exp_sg;

    float am = 0.0f;
    for (int i = 0; i < 2048; ++i) am = std::fmax(am, std::fabs(xn_row[i]));
    exp_xsc = (am > 0.0f) ? (am * (1.0f / 127.0f)) : 0.0f;
    exp_xu.assign(512, 0x80808080u);
    uint32_t lsum = 0u;
    if (am > 0.0f) {
        const float inv = 127.0f / am;
        for (int w = 0; w < 512; ++w) {
            float4 v = make_float4(xn_row[w * 4 + 0], xn_row[w * 4 + 1], xn_row[w * 4 + 2], xn_row[w * 4 + 3]);
            exp_xu[w] = pack4_u8_from_f4(v, inv, lsum);
        }
    } else {
        lsum = 2048u * 128u;
    }
    exp_xsu = lsum;

    exp_rl.resize(size_t(n_expert));
    for (int mr = 0; mr < n_expert; ++mr) {
        exp_rl[mr] = ref_dot(w_router, mr, exp_xu.data(), exp_xsc, exp_xsu, router_scale);
    }

    // Exact Top-8 using sortable u32 + smaller-id tie-break + post-softmax parity filter
    std::vector<uint64_t> keys(static_cast<size_t>(n_expert), 0ULL);
    for (int id = 0; id < n_expert; ++id) {
        keys[id] = (uint64_t(imma_route_float_to_sortable_u32(exp_rl[id])) << 32) | uint32_t(255 - id);
    }
    int32_t win_ids[8] = {};
    float win_vs[8] = {};
    for (int j = 0; j < 8; ++j) {
        uint64_t bk = 0ULL;
        int best_idx = -1;
        for (int id = 0; id < n_expert; ++id) {
            if (keys[id] > bk) { bk = keys[id]; best_idx = id; }
        }
        win_ids[j] = 255 - int(bk & 0xFFu);
        win_vs[j] = (bk != 0ULL) ? imma_route_sortable_u32_to_float(uint32_t(bk >> 32)) : -3.4e38f;
        if (best_idx >= 0) keys[best_idx] = 0ULL;
    }
    float evs[8] = {};
    for (int j = 0; j < 8; ++j) evs[j] = std::exp(win_vs[j] - win_vs[0]);
    // Match exact 3-step xor reduction order: ((0+1)+(2+3)) + ((4+5)+(6+7))
    float s01 = evs[0] + evs[1], s23 = evs[2] + evs[3];
    float s45 = evs[4] + evs[5], s67 = evs[6] + evs[7];
    float sum = (s01 + s23) + (s45 + s67);
    float denom = std::fmax(sum, 6.103515625e-5f);
    for (int j = 0; j < 8; ++j) {
        int32_t oid = win_ids[j];
        float ow = evs[j] / denom;
        if (parity_rank >= 0 && ((oid & 1) != parity_rank)) {
            oid = -1;
            ow = 0.0f;
        }
        exp_ids[j] = oid;
        exp_wts[j] = ow;
    }
}

static float ref_shgate_bf16(const uint16_t* w_bf16, const float* xn) {
    float wsums[8] = {};
    for (int w = 0; w < 8; ++w) {
        float vals[32] = {};
        for (int l = 0; l < 32; ++l) {
            int tid = w * 32 + l;
            float acc = 0.0f;
            for (int k = 0; k < 8; ++k) {
                float wf = __uint_as_float(uint32_t(w_bf16[tid * 8 + k]) << 16);
                acc = std::fmaf(wf, xn[tid * 8 + k], acc);
            }
            vals[l] = acc;
        }
        for (int off : {16, 8, 4, 2, 1}) {
            float nxt[32];
            for (int l = 0; l < 32; ++l) nxt[l] = vals[l] + vals[l ^ off];
            std::memcpy(vals, nxt, sizeof(vals));
        }
        wsums[w] = vals[0];
    }
    return ((wsums[0] + wsums[1]) + (wsums[2] + wsums[3])) + ((wsums[4] + wsums[5]) + (wsums[6] + wsums[7]));
}

static float ref_shgate_f32(const float* w_f32, const float* xn) {
    float wsums[8] = {};
    for (int w = 0; w < 8; ++w) {
        float vals[32] = {};
        for (int l = 0; l < 32; ++l) {
            int tid = w * 32 + l;
            float acc = 0.0f;
            for (int k = 0; k < 4; ++k) acc = std::fmaf(w_f32[tid * 4 + k], xn[tid * 4 + k], acc);
            for (int k = 0; k < 4; ++k) acc = std::fmaf(w_f32[1024 + tid * 4 + k], xn[1024 + tid * 4 + k], acc);
            vals[l] = acc;
        }
        for (int off : {16, 8, 4, 2, 1}) {
            float nxt[32];
            for (int l = 0; l < 32; ++l) nxt[l] = vals[l] + vals[l ^ off];
            std::memcpy(vals, nxt, sizeof(vals));
        }
        wsums[w] = vals[0];
    }
    return ((wsums[0] + wsums[1]) + (wsums[2] + wsums[3])) + ((wsums[4] + wsums[5]) + (wsums[6] + wsums[7]));
}

// Re-pack packed U8 router weights into router kernel's exact w64 indexing:
// b64 = blk >> 3, sub16 = (blk >> 1) & 3, sub8 = blk & 1, lane32 = tid & 31, k_sub = tid >> 5
// wp = w64 + ((b64*32*4 + sub16)*64 + sub8*32 + lane32); wp[kt * 256]
//Wait: compare with make_packed_u8: in make_packed_u8, u4[(blk*32 + kt)*256 + (r64*4 + k4)]
// Wait: in router kernel, r_in_b64 = sub16*16 + sub8*8 + (lane32 >> 2) => lane = (sub16*16 + sub8*8 + (lane32>>2))*4 + k4
// = sub16*64 + sub8*32 + lane32! And kt*256 is identical! Wait: ((b64*32*4 + sub16)*64 + sub8*32 + lane32) + kt*256
// = b64*32*256 + kt*256 + sub16*64 + sub8*32 + lane32 = (b64*32 + kt)*256 + r64*4 + k4! EXACT SAME LAYOUT!

static int test_router_shgate() {
    uint32_t rng = 0x17F00003u;
    struct RCase {
        const char* tag;
        bool bf16;
        int rows;
        int n_expert;
        int parity_rank;
        bool write_xn;
        bool fuse_top8;
        int zero_row;
        int rounds;
    };
    RCase cases[] = {
        // High-entropy full-256 tie-break + parity=-1 + xn_wb + 2-round HIP Graph replay
        {"RTR_BF16_R16_NE256_P-1_WB_2R", true,  16, 256, -1, true,  true,  2,  2},
        // Post-softmax parity_rank=0 and parity_rank=1 on identical 256-expert ties
        {"RTR_BF16_R8_NE256_P0_WB",      true,   8, 256,  0, true,  true,  5,  1},
        {"RTR_F32_R13_NE256_P1_WB",      false, 13, 256,  1, true,  true,  9,  2},
        // Non-256 n_expert=200 + no xn_wb
        {"RTR_F32_R5_NE200_P0_NOWB",     false,  5, 200,  0, false, true, -1,  1},
        // n_expert=64 (n_blks=8 >= rows=8 for Phase 0 sh_gate, and 8 < 2*rows=16 -> forces blk==0 fallback xn_u32_out!)
        {"RTR_BF16_R8_NE64_BLK0FB",      true,   8,  64,  1, true,  true,  0,  1},
        // Degenerate rows=1, fuse_top8=false
        {"RTR_F32_R1_NE256_NOTOP8",      false,  1, 256, -1, true,  false,-1,  1},
    };

    const size_t kCanary = 16;
    const float kSent = __uint_as_float(0x5A5A5A5Au);

    for (const auto& c : cases) {
        PackedMat wr = make_packed_u8(c.n_expert, rng, c.n_expert >= 200);
        const float rscale = 0.5f;

        std::vector<uint16_t> w_sg_bf16(2048);
        std::vector<float> w_sg_f32(2048);
        for (int i = 0; i < 2048; ++i) {
            float v = rand_sym(rng, 1.5f);
            w_sg_f32[i] = v;
            w_sg_bf16[i] = uint16_t(__float_as_uint(v) >> 16);
        }

        std::vector<float> xn(size_t(c.rows) * 2048u, 0.0f);
        for (int r = 0; r < c.rows; ++r) {
            if (r == c.zero_row) {
                // Mix +0.0f and -0.0f to verify canonical zero handling!
                for (int i = 0; i < 2048; ++i) xn[size_t(r) * 2048u + i] = (i & 1) ? -0.0f : 0.0f;
                continue;
            }
            for (int i = 0; i < 2048; ++i) {
                // Inject high-magnitude asymmetric pattern in first 64 cols to instantly catch SMEM alias corruption!
                float amp = (i < 64) ? 12.0f : 1.5f;
                xn[size_t(r) * 2048u + i] = rand_sym(rng, amp);
            }
        }

        const int grid_x = (c.n_expert + 7) / 8;
        const int grid_y = (c.rows + 7) / 8;
        std::vector<uint32_t> d_done_cnt(static_cast<size_t>(grid_y), 0u);

        for (int round = 0; round < c.rounds; ++round) {
            std::vector<float> rl_out(size_t(c.rows) * size_t(c.n_expert) + 2 * kCanary, kSent);
            std::vector<float> sg_out(size_t(c.rows) + 2 * kCanary, kSent);
            std::vector<uint32_t> xn_u32(size_t(c.rows) * 512u + 2 * kCanary, 0x5A5A5A5Au);
            std::vector<float> xn_sc(size_t(c.rows) + 2 * kCanary, kSent);
            std::vector<uint32_t> xn_su(size_t(c.rows) + 2 * kCanary, 0x5A5A5A5Au);
            std::vector<int32_t> d_ids(size_t(c.rows) * 8u + 2 * kCanary, 0x5A5A5A5A);
            std::vector<float> d_wts(size_t(c.rows) * 8u + 2 * kCanary, kSent);

            const auto* w64 = reinterpret_cast<const uint4*>(wr.buf.data());
            const auto* w_sc = reinterpret_cast<const float*>(wr.buf.data() + wr.scales_off);
            const auto* w_su = reinterpret_cast<const uint32_t*>(wr.buf.data() + wr.wsums_off);
            const void* w_sg = c.bf16 ? static_cast<const void*>(w_sg_bf16.data())
                                      : static_cast<const void*>(w_sg_f32.data());

            for (int gy = 0; gy < grid_y; ++gy) {
                // Run CTAs in reverse/scrambled order on round 1 to prove last-CTA invariance!
                for (int step = 0; step < grid_x; ++step) {
                    int blk = (round == 0) ? step : (grid_x - 1 - step);
                    g_pool->run_cta(
                        {unsigned(blk), unsigned(gy), 0u},
                        {unsigned(grid_x), unsigned(grid_y), 1u},
                        [&]() {
                            if (c.bf16) {
                                imma_u8_router_shgate_fast_rN_kernel<true, 8>(
                                    w64, w_sc, w_su, w_sg, xn.data(),
                                    c.write_xn ? (xn_u32.data() + kCanary) : nullptr,
                                    c.write_xn ? (xn_sc.data() + kCanary) : nullptr,
                                    c.write_xn ? (xn_su.data() + kCanary) : nullptr,
                                    rl_out.data() + kCanary,
                                    sg_out.data() + kCanary,
                                    rscale, c.n_expert, c.rows,
                                    c.fuse_top8 ? (d_ids.data() + kCanary) : nullptr,
                                    c.fuse_top8 ? (d_wts.data() + kCanary) : nullptr,
                                    c.parity_rank,
                                    c.fuse_top8 ? d_done_cnt.data() : nullptr);
                            } else {
                                imma_u8_router_shgate_fast_rN_kernel<false, 8>(
                                    w64, w_sc, w_su, w_sg, xn.data(),
                                    c.write_xn ? (xn_u32.data() + kCanary) : nullptr,
                                    c.write_xn ? (xn_sc.data() + kCanary) : nullptr,
                                    c.write_xn ? (xn_su.data() + kCanary) : nullptr,
                                    rl_out.data() + kCanary,
                                    sg_out.data() + kCanary,
                                    rscale, c.n_expert, c.rows,
                                    c.fuse_top8 ? (d_ids.data() + kCanary) : nullptr,
                                    c.fuse_top8 ? (d_wts.data() + kCanary) : nullptr,
                                    c.parity_rank,
                                    c.fuse_top8 ? d_done_cnt.data() : nullptr);
                            }
                        });
                }
            }

            // Verify d_done_cnt auto-reset to 0 for HIP Graph replayability!
            if (c.fuse_top8) {
                for (int gy = 0; gy < grid_y; ++gy) {
                    if (d_done_cnt[gy] != 0u) {
                        std::fprintf(stderr, "R3_ROUTER_DONE_CNT_NOT_RESET[%s,r%d]: gy=%d val=%u\n",
                                     c.tag, round, gy, d_done_cnt[gy]);
                        return 1;
                    }
                }
            }

            // Verify canaries
            for (size_t i = 0; i < kCanary; ++i) {
                if (!bits_eq_f(rl_out[i], kSent) || !bits_eq_f(rl_out[rl_out.size() - 1 - i], kSent) ||
                    !bits_eq_f(sg_out[i], kSent) || !bits_eq_f(sg_out[sg_out.size() - 1 - i], kSent)) {
                    std::fprintf(stderr, "R3_ROUTER_CANARY[%s,r%d]\n", c.tag, round);
                    return 1;
                }
            }

            // 0-ULP bit-exact verification across all rows
            for (int r = 0; r < c.rows; ++r) {
                const float* xr = &xn[size_t(r) * 2048u];
                std::vector<uint32_t> exp_xu;
                float exp_xsc = 0.0f;
                uint32_t exp_xsu = 0u;
                float dummy_sg = 0.0f;
                std::vector<float> exp_rl;
                int32_t exp_ids[8] = {};
                float exp_wts[8] = {};
                ref_router_row(wr, w_sg_f32, xr, rscale, c.n_expert, c.parity_rank,
                               exp_xu, exp_xsc, exp_xsu, dummy_sg, exp_rl, exp_ids, exp_wts);

                float exp_sg = c.bf16 ? ref_shgate_bf16(w_sg_bf16.data(), xr)
                                      : ref_shgate_f32(w_sg_f32.data(), xr);
                float got_sg = sg_out[kCanary + size_t(r)];
                if (!bits_eq_f(got_sg, exp_sg)) {
                    std::fprintf(stderr, "R3_ROUTER_SG_ULP[%s,r%d,row=%d]: got=%.9g exp=%.9g\n",
                                 c.tag, round, r, got_sg, exp_sg);
                    return 1;
                }

                if (c.write_xn) {
                    if (!bits_eq_f(xn_sc[kCanary + r], exp_xsc) || xn_su[kCanary + r] != exp_xsu ||
                        std::memcmp(&xn_u32[kCanary + size_t(r) * 512u], exp_xu.data(), 512u * 4u) != 0) {
                        std::fprintf(stderr, "R3_ROUTER_XN_WB_MISMATCH[%s,r%d,row=%d]: sc got=%.9g exp=%.9g su got=%u exp=%u\n",
                                     c.tag, round, r, xn_sc[kCanary + r], exp_xsc, xn_su[kCanary + r], exp_xsu);
                        return 1;
                    }
                }

                for (int e = 0; e < c.n_expert; ++e) {
                    float got_r = rl_out[kCanary + size_t(r) * size_t(c.n_expert) + size_t(e)];
                    if (!bits_eq_f(got_r, exp_rl[e])) {
                        std::fprintf(stderr, "R3_ROUTER_RL_ULP[%s,r%d,row=%d,e=%d]: got=%.9g exp=%.9g\n",
                                     c.tag, round, r, e, got_r, exp_rl[e]);
                        return 1;
                    }
                }

                if (c.fuse_top8) {
                    for (int j = 0; j < 8; ++j) {
                        int32_t gid = d_ids[kCanary + size_t(r) * 8u + j];
                        float gw = d_wts[kCanary + size_t(r) * 8u + j];
                        if (gid != exp_ids[j] || !bits_eq_f(gw, exp_wts[j])) {
                            std::fprintf(stderr,
                                         "R3_ROUTER_TOP8_MISMATCH[%s,r%d,row=%d,j=%d]: got=(%d,%.9g) exp=(%d,%.9g)\n",
                                         c.tag, round, r, j, gid, gw, exp_ids[j], exp_wts[j]);
                            return 1;
                        }
                    }
                }
            }
        }
    }
    return 0;
}

int main() {
    CtaPool pool;
    g_pool = &pool;
    if (test_mixed2_seqs8() != 0) return 1;
    if (test_mixed2345_prequant() != 0) return 2;
    if (test_router_shgate() != 0) return 3;
    std::printf("R3_LIVE_256T_ALL_PASS\n");
    return 0;
}
"""


def run_live_cpp20_256t_sim(src: str, extra_tag: str = "live") -> List[Finding]:
    findings: List[Finding] = []
    hdev, errs = preprocess_conditionals(src, MODES["HIP_DEVICE"])
    if errs:
        return [Finding("R3_PP_ERR", "; ".join(errs[:5]))]

    fn_names = [FN_MIXED2_SEQS8, FN_EXEC_PREQUANT, *FN_MIXED_PREQUANT_ALL, FN_ROUTER_FAST]
    extracted: List[str] = []
    own_def = extract_function_def(hdev, "imma_expert_owned_by_rank")
    if own_def:
        extracted.append(own_def)
    for nm in fn_names:
        fdef = extract_function_def(hdev, nm)
        if not fdef:
            findings.append(Finding("R3_EXTRACT_MISSING", f"Could not extract {nm} from HIP_DEVICE view"))
            return findings
        extracted.append(fdef)

    joined = "\n\n".join(extracted)
    known = set(fn_names) | {
        "imma_expert_owned_by_rank",
        "imma_block_sum_f_256_shfl",
        "imma_reduce4_u32_pair_smem",
        "pack4_u8_from_f4",
        "imma_route_float_to_sortable_u32",
        "imma_route_sortable_u32_to_float",
    }
    extra_helpers = _collect_extra_device_helpers(hdev, joined, known)
    sim_code = _rewrite_for_cpp20_sim((extra_helpers + "\n\n" if extra_helpers else "") + joined)
    cpp_src = CPP20_SIM_HARNESS.replace("__EXTRACTED_KERNELS__", sim_code)

    with tempfile.TemporaryDirectory(prefix=f"r17cf_{extra_tag}_") as td:
        cpp_p = Path(td) / "sim.cpp"
        bin_p = Path(td) / "sim"
        cpp_p.write_text(cpp_src)
        cmd = [
            "g++", "-std=c++20", "-O2", "-ffp-contract=off", "-pthread",
            "-fsanitize=address,undefined", "-fno-omit-frame-pointer",
            "-Wno-unused-function", "-Wno-unused-variable",
            str(cpp_p), "-o", str(bin_p),
        ]
        cp = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
        if cp.returncode != 0:
            findings.append(Finding("R3_COMPILE_FAIL", cp.stderr[-1500:]))
            return findings

        env = os.environ.copy()
        env["ASAN_OPTIONS"] = "detect_leaks=0:halt_on_error=1:abort_on_error=0"
        env["UBSAN_OPTIONS"] = "halt_on_error=1:print_stacktrace=1"
        rp = subprocess.run([str(bin_p)], capture_output=True, text=True, env=env, timeout=90)
        if rp.returncode != 0 or "R3_LIVE_256T_ALL_PASS" not in rp.stdout:
            findings.append(
                Finding(
                    "R3_RUNTIME_FAIL",
                    f"rc={rp.returncode}\nstdout={rp.stdout[-500:]}\nstderr={rp.stderr[-1200:]}",
                )
            )
    return findings


# ============================================================================
# R4 Live hipcc --offload-arch=gfx1030 ISA Hard Gates
# ============================================================================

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
    traps: int
    glc_global_load: int


def compile_gfx1030_isa(src_path: Path) -> Tuple[Dict[str, KernelIsaStats], str]:
    hipcc = Path("/opt/rocm/bin/hipcc")
    if not hipcc.exists():
        found = shutil.which("hipcc")
        if not found:
            return {}, "hipcc not found"
        hipcc = Path(found)

    with tempfile.TemporaryDirectory(prefix="r17cf_isa_") as td:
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
        txt = asm_p.read_text()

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
        "imma_mixed2_u4u8_prequant_gdn_conv_seqs8_hip_kernelILi8EE",
        "imma_mixed2_u4u8_prequant_rN_kernelILi8EE",
        "imma_mixed3_u4u8_prequant_rN_kernelILi8EE",
        "imma_mixed4_u4u8_prequant_rN_kernelILi8EE",
        "imma_mixed5_u4u8_prequant_rN_kernelILi8EE",
        "imma_u8_router_shgate_fast_rN_kernelILb1ELi8ELb0ELb0EE",
        "imma_u8_router_shgate_fast_rN_kernelILb0ELi8ELb0ELb0EE",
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
            traps=len(re.findall(r"\bs_trap\b", body)),
            glc_global_load=len(re.findall(r"\bglobal_load_\w+[^\n]*\bglc\b", body)),
        )
    return stats, ""


# ============================================================================
# Clean Synthetic Reference Fixtures (1-Pass & 2-Pass) + 14-Mutant Matrix (R5)
# ============================================================================

CLEAN_FIXTURE_1PASS = r"""
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
template <int R>
__global__ void __launch_bounds__(256, 16)
imma_mixed2_u4u8_prequant_gdn_conv_seqs8_hip_kernel(
    const uint32_t* __restrict__ x_u32,
    const float* __restrict__ x_scales,
    const uint32_t* __restrict__ x_sums,
    const void* wqkv_base, size_t wqkv_sc_off, size_t wqkv_ws_off, int wqkv_n_out, int nb_wqkv, float wqkv_os,
    const void* ba_base, size_t ba_sc_off, size_t ba_ws_off, int ba_n_out, float ba_os,
    float* __restrict__ qkv_gate_out,
    const float* __restrict__ conv_w,
    ImmaGdnSeqConv8Groups groups,
    float* __restrict__ qkv_out,
    const float* __restrict__ dt, const float* __restrict__ a,
    float* __restrict__ alpha_out, float* __restrict__ beta_out,
    int conv_dim, int v_heads) {
    static_assert(R == 4 || R == 8);
    const int blk = int(blockIdx.x);
    const int gy = int(blockIdx.y);
    if (blk > nb_wqkv || gy >= groups.n_groups) return;

    const ImmaGdnSeqConv4 g_sc = (gy == 0) ? groups.grp0 : groups.grp1;
    const int row_base = (gy == 0) ? groups.row_base0 : groups.row_base1;
    const int grp_rows = (gy == 0) ? groups.grp_rows0 : groups.grp_rows1;

    constexpr int kStride = (R == 4) ? 128 : 512;
    constexpr int kPasses = (R == 4) ? 4 : 1;
    constexpr int kSxElems = (R == 4) ? 512 : 4096;

    __shared__ union {
        uint32_t sx[kSxElems];
        float sv[R][64];
    } sm;

    const int tid = int(threadIdx.x);
    const int k4 = tid & 3;
    const int r64 = tid >> 2;

    auto load_chunk = [&](int p) {
        if constexpr (R == 4) {
            const int ri = tid >> 7;
            const int wi = tid & 127;
            const int off = p * 128 + wi;
            sm.sx[ri * 128 + wi] =
                (ri < grp_rows) ? x_u32[size_t(row_base + ri) * 512u + size_t(off)] : 0x80808080u;
            sm.sx[(ri + 2) * 128 + wi] =
                (ri + 2 < grp_rows) ? x_u32[size_t(row_base + ri + 2) * 512u + size_t(off)] : 0x80808080u;
        } else {
            (void)p;
            for (int r = 0; r < 8; ++r) {
                const bool ok = (r < grp_rows);
                const uint32_t* xr = ok ? (x_u32 + size_t(row_base + r) * 512u) : nullptr;
                sm.sx[r * 512 + tid]       = ok ? xr[tid]       : 0x80808080u;
                sm.sx[r * 512 + 256 + tid] = ok ? xr[256 + tid] : 0x80808080u;
            }
        }
    };

    load_chunk(0);
    __syncthreads();

    if (blk == nb_wqkv) {
        unsigned int acc0 = 0u, acc1 = 0u, acc2 = 0u, acc3 = 0u;
        unsigned int acc4 = 0u, acc5 = 0u, acc6 = 0u, acc7 = 0u;
        constexpr int k64 = 32;
        constexpr int k_p_ba = k64 / kPasses;
        const auto* ba_wb = static_cast<const uint8_t*>(ba_base);
        const uint4* bwp = reinterpret_cast<const uint4*>(ba_wb) + size_t(tid);
        uint4 bw_cur = bwp[0];
        auto dp_u8_word = [&](uint32_t ww, int ko_off) {
            acc0 = __dp4a(ww, sm.sx[0 * kStride + ko_off], acc0);
            acc1 = __dp4a(ww, sm.sx[1 * kStride + ko_off], acc1);
            acc2 = __dp4a(ww, sm.sx[2 * kStride + ko_off], acc2);
            acc3 = __dp4a(ww, sm.sx[3 * kStride + ko_off], acc3);
            if constexpr (R == 8) {
                acc4 = __dp4a(ww, sm.sx[4 * kStride + ko_off], acc4);
                acc5 = __dp4a(ww, sm.sx[5 * kStride + ko_off], acc5);
                acc6 = __dp4a(ww, sm.sx[6 * kStride + ko_off], acc6);
                acc7 = __dp4a(ww, sm.sx[7 * kStride + ko_off], acc7);
            }
        };
        for (int p = 0; p < kPasses; ++p) {
            for (int kt = 0; kt < k_p_ba; ++kt) {
                const int kt_nxt = p * k_p_ba + kt + 1;
                const uint4 bw_nxt = (kt_nxt < k64) ? bwp[size_t(kt_nxt) * 256u] : make_uint4(0u, 0u, 0u, 0u);
                const int ko = kt * 16 + k4;
                dp_u8_word(bw_cur.x, ko + 0);
                dp_u8_word(bw_cur.y, ko + 4);
                dp_u8_word(bw_cur.z, ko + 8);
                dp_u8_word(bw_cur.w, ko + 12);
                bw_cur = bw_nxt;
            }
            if constexpr (kPasses > 1) {
                if (p + 1 < kPasses) { __syncthreads(); load_chunk(p + 1); __syncthreads(); }
            }
        }
        auto red4 = [](unsigned int& v) {
            v += __shfl_xor_sync(0xffffffffu, v, 1);
            v += __shfl_xor_sync(0xffffffffu, v, 2);
        };
        red4(acc0); red4(acc1); red4(acc2); red4(acc3);
        if constexpr (R == 8) { red4(acc4); red4(acc5); red4(acc6); red4(acc7); }
        if (k4 == 0 && r64 < ba_n_out) {
            const float ws = reinterpret_cast<const float*>(ba_wb + ba_sc_off)[r64] * ba_os;
            const uint32_t wsu = reinterpret_cast<const uint32_t*>(ba_wb + ba_ws_off)[r64];
            auto emit_ba = [&](unsigned int dot_u, int r) {
                if (r < grp_rows) {
                    const int gr = row_base + r;
                    const float vb = float(int32_t(dot_u - ((wsu + x_sums[gr]) << 7) + 2048u * 16384u)) *
                                     (ws * x_scales[gr]);
                    if (r64 < v_heads) {
                        beta_out[size_t(gr) * size_t(v_heads) + size_t(r64)] = 1.0f / (1.0f + expf(-vb));
                    } else {
                        const int h = r64 - v_heads;
                        const float g = vb + dt[h];
                        alpha_out[size_t(gr) * size_t(v_heads) + size_t(h)] =
                            expf((g > 20.0f ? g : logf(1.0f + expf(g))) * a[h]);
                    }
                }
            };
            emit_ba(acc0, 0); emit_ba(acc1, 1); emit_ba(acc2, 2); emit_ba(acc3, 3);
            if constexpr (R == 8) { emit_ba(acc4, 4); emit_ba(acc5, 5); emit_ba(acc6, 6); emit_ba(acc7, 7); }
        }
        return;
    }

    unsigned int acc0 = 0u, acc1 = 0u, acc2 = 0u, acc3 = 0u;
    unsigned int acc4 = 0u, acc5 = 0u, acc6 = 0u, acc7 = 0u;
    constexpr int k128 = 16;
    constexpr int k_p = k128 / kPasses;
    const auto* wb = static_cast<const uint8_t*>(wqkv_base);
    const uint4* wp = reinterpret_cast<const uint4*>(wb) + size_t(blk) * size_t(k128) * 256u + size_t(tid);
    uint4 w_cur = wp[0];
    auto dp_word = [&](uint32_t ww, int ko_off) {
        const uint32_t lo = ww & 0x0F0F0F0Fu;
        const uint32_t hi = (ww >> 4) & 0x0F0F0F0Fu;
        acc0 = __dp4a(lo, sm.sx[0 * kStride + ko_off], acc0); acc0 = __dp4a(hi, sm.sx[0 * kStride + ko_off + 4], acc0);
        acc1 = __dp4a(lo, sm.sx[1 * kStride + ko_off], acc1); acc1 = __dp4a(hi, sm.sx[1 * kStride + ko_off + 4], acc1);
        acc2 = __dp4a(lo, sm.sx[2 * kStride + ko_off], acc2); acc2 = __dp4a(hi, sm.sx[2 * kStride + ko_off + 4], acc2);
        acc3 = __dp4a(lo, sm.sx[3 * kStride + ko_off], acc3); acc3 = __dp4a(hi, sm.sx[3 * kStride + ko_off + 4], acc3);
        if constexpr (R == 8) {
            acc4 = __dp4a(lo, sm.sx[4 * kStride + ko_off], acc4); acc4 = __dp4a(hi, sm.sx[4 * kStride + ko_off + 4], acc4);
            acc5 = __dp4a(lo, sm.sx[5 * kStride + ko_off], acc5); acc5 = __dp4a(hi, sm.sx[5 * kStride + ko_off + 4], acc5);
            acc6 = __dp4a(lo, sm.sx[6 * kStride + ko_off], acc6); acc6 = __dp4a(hi, sm.sx[6 * kStride + ko_off + 4], acc6);
            acc7 = __dp4a(lo, sm.sx[7 * kStride + ko_off], acc7); acc7 = __dp4a(hi, sm.sx[7 * kStride + ko_off + 4], acc7);
        }
    };
    for (int p = 0; p < kPasses; ++p) {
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
        if constexpr (kPasses > 1) {
            if (p + 1 < kPasses) { __syncthreads(); load_chunk(p + 1); __syncthreads(); }
        }
    }
    auto red4 = [](unsigned int& v) {
        v += __shfl_xor_sync(0xffffffffu, v, 1);
        v += __shfl_xor_sync(0xffffffffu, v, 2);
    };
    red4(acc0); red4(acc1); red4(acc2); red4(acc3);
    if constexpr (R == 8) { red4(acc4); red4(acc5); red4(acc6); red4(acc7); }
    __syncthreads();
    if (k4 == 0) {
        const int mr = blk * 64 + r64;
        if (mr < wqkv_n_out) {
            const float ws = reinterpret_cast<const float*>(wb + wqkv_sc_off)[mr] * wqkv_os;
            const uint32_t wsu = reinterpret_cast<const uint32_t*>(wb + wqkv_ws_off)[mr];
            auto store_u4 = [&](unsigned int dot_u, int r) {
                if (r < grp_rows) {
                    const int gr = row_base + r;
                    const uint32_t xsu = x_sums[gr];
                    const int32_t sd = int32_t(dot_u - (wsu << 7) - (xsu << 3) + (2048u << 10));
                    sm.sv[r][r64] = float(sd) * (ws * x_scales[gr]);
                }
            };
            store_u4(acc0, 0); store_u4(acc1, 1); store_u4(acc2, 2); store_u4(acc3, 3);
            if constexpr (R == 8) { store_u4(acc4, 4); store_u4(acc5, 5); store_u4(acc6, 6); store_u4(acc7, 7); }
        }
    }
    __syncthreads();
    const int s = tid >> 6;
    const int col = tid & 63;
    const int mr = blk * 64 + col;
    if (mr < conv_dim) {
        if (s < g_sc.n_seq) {
            const float4 w4 = reinterpret_cast<const float4*>(conv_w)[mr];
            const float wc0 = w4.x, wc1 = w4.y, wc2 = w4.z, wc3 = w4.w;
            const int loc_first = (s == 0) ? g_sc.first0 : (s == 1) ? g_sc.first1 : (s == 2) ? g_sc.first2 : g_sc.first3;
            const int cnt       = (s == 0) ? g_sc.rows0  : (s == 1) ? g_sc.rows1  : (s == 2) ? g_sc.rows2  : g_sc.rows3;
            float* past_s       = (s == 0) ? g_sc.past0  : (s == 1) ? g_sc.past1  : (s == 2) ? g_sc.past2  : g_sc.past3;
            float* snap_s       = (s == 0) ? g_sc.snap0  : (s == 1) ? g_sc.snap1  : (s == 2) ? g_sc.snap2  : g_sc.snap3;
            const bool flip = (g_sc.d_parity != nullptr) && (g_sc.d_parity[s] != 0u);
            float* cur_past = (flip && snap_s) ? snap_s : past_s;
            float* alt_past = (flip && snap_s) ? past_s : snap_s;
            float* p = cur_past + size_t(mr) * 3u;
            float s0 = p[0], s1 = p[1], s2 = p[2];
            for (int r = 0; r < cnt; ++r) {
                const int loc_row = loc_first + r;
                const int glob_row = row_base + loc_row;
                const float vr = sm.sv[loc_row][col];
                const float sum = s0 * wc0 + s1 * wc1 + s2 * wc2 + vr * wc3;
                s0 = s1; s1 = s2; s2 = vr;
                if (r == 0 && alt_past && (g_sc.d_parity == nullptr || cnt == 2)) {
                    float* ps = alt_past + size_t(mr) * 3u;
                    ps[0] = s0; ps[1] = s1; ps[2] = s2;
                }
                qkv_out[size_t(glob_row) * size_t(conv_dim) + size_t(mr)] = sum * (1.0f / (1.0f + expf(-sum)));
            }
            p[0] = s0; p[1] = s1; p[2] = s2;
        }
    } else if (mr < wqkv_n_out) {
        for (int r = s; r < grp_rows; r += 4) {
            qkv_gate_out[size_t(row_base + r) * size_t(wqkv_n_out) + size_t(mr)] = sm.sv[r][col];
        }
    }
}
#endif

template <int R>
__device__ __forceinline__ void
exec_c64_fw256_tile_2048_prequant_rN(bool is_u4, const void* base, size_t scales_off, size_t wsums_off,
                                     float* y, int logical_n_out, float out_scale, int b64, int rows,
                                     uint32_t* sx,
                                     const uint32_t* x_u32, const float* x_scales, const uint32_t* x_sums) {
    static_assert(R == 2 || R == 4 || R == 8);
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

#if defined(__HIP_DEVICE_COMPILE__)
    constexpr int kStride = (R == 2) ? 256 : ((R == 4) ? 128 : 256);
    constexpr int kPasses = (R == 2) ? 2 : ((R == 4) ? 4 : 2);
#else
    constexpr int kStride = (R == 2) ? 256 : ((R == 4) ? 128 : 64);
    constexpr int kPasses = (R == 2) ? 2 : ((R == 4) ? 4 : 8);
#endif

    auto load_chunk = [&](int p) {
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
            if constexpr (kPasses == 2) {
                const int off = p * 256 + tid;
                for (int r = 0; r < 8; ++r) {
                    sx[r * 256 + tid] = (r < rem) ? x_u32[size_t(r) * 512u + size_t(off)] : 0x80808080u;
                }
            } else {
                const int ri = tid >> 6;
                const int wi = tid & 63;
                const int off = p * 64 + wi;
                sx[ri * 64 + wi]       = (ri < rem)     ? x_u32[size_t(ri) * 512u + size_t(off)]     : 0x80808080u;
                sx[(ri + 4) * 64 + wi] = (ri + 4 < rem) ? x_u32[size_t(ri + 4) * 512u + size_t(off)] : 0x80808080u;
            }
        }
    };

    load_chunk(0);
    __syncthreads();

    unsigned int acc0 = 0u, acc1 = 0u, acc2 = 0u, acc3 = 0u;
    unsigned int acc4 = 0u, acc5 = 0u, acc6 = 0u, acc7 = 0u;

    if (is_u4) {
        constexpr int k128 = 16;
        constexpr int k_p = k128 / kPasses;
        const uint4* wp = w_u4 + size_t(b64) * size_t(k128) * 256u + size_t(tid);
        uint4 w_cur = wp[0];
        auto dp_word = [&](uint32_t ww, int ko_off) {
            const uint32_t lo = ww & 0x0F0F0F0Fu;
            const uint32_t hi = (ww >> 4) & 0x0F0F0F0Fu;
            acc0 = __dp4a(lo, sx[0 * kStride + ko_off], acc0); acc0 = __dp4a(hi, sx[0 * kStride + ko_off + 4], acc0);
            acc1 = __dp4a(lo, sx[1 * kStride + ko_off], acc1); acc1 = __dp4a(hi, sx[1 * kStride + ko_off + 4], acc1);
            if constexpr (R >= 4) {
                acc2 = __dp4a(lo, sx[2 * kStride + ko_off], acc2); acc2 = __dp4a(hi, sx[2 * kStride + ko_off + 4], acc2);
                acc3 = __dp4a(lo, sx[3 * kStride + ko_off], acc3); acc3 = __dp4a(hi, sx[3 * kStride + ko_off + 4], acc3);
            }
            if constexpr (R == 8) {
                acc4 = __dp4a(lo, sx[4 * kStride + ko_off], acc4); acc4 = __dp4a(hi, sx[4 * kStride + ko_off + 4], acc4);
                acc5 = __dp4a(lo, sx[5 * kStride + ko_off], acc5); acc5 = __dp4a(hi, sx[5 * kStride + ko_off + 4], acc5);
                acc6 = __dp4a(lo, sx[6 * kStride + ko_off], acc6); acc6 = __dp4a(hi, sx[6 * kStride + ko_off + 4], acc6);
                acc7 = __dp4a(lo, sx[7 * kStride + ko_off], acc7); acc7 = __dp4a(hi, sx[7 * kStride + ko_off + 4], acc7);
            }
        };
        for (int p = 0; p < kPasses; ++p) {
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
            if (p + 1 < kPasses) { __syncthreads(); load_chunk(p + 1); __syncthreads(); }
        }
    } else {
        constexpr int k64 = 32;
        constexpr int k_p = k64 / kPasses;
        const uint4* wp = w_u4 + size_t(b64) * size_t(k64) * 256u + size_t(tid);
        uint4 w_cur = wp[0];
        auto dp_u8_word = [&](uint32_t ww, int ko_off) {
            acc0 = __dp4a(ww, sx[0 * kStride + ko_off], acc0);
            acc1 = __dp4a(ww, sx[1 * kStride + ko_off], acc1);
            if constexpr (R >= 4) {
                acc2 = __dp4a(ww, sx[2 * kStride + ko_off], acc2);
                acc3 = __dp4a(ww, sx[3 * kStride + ko_off], acc3);
            }
            if constexpr (R == 8) {
                acc4 = __dp4a(ww, sx[4 * kStride + ko_off], acc4);
                acc5 = __dp4a(ww, sx[5 * kStride + ko_off], acc5);
                acc6 = __dp4a(ww, sx[6 * kStride + ko_off], acc6);
                acc7 = __dp4a(ww, sx[7 * kStride + ko_off], acc7);
            }
        };
        for (int p = 0; p < kPasses; ++p) {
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
            if (p + 1 < kPasses) { __syncthreads(); load_chunk(p + 1); __syncthreads(); }
        }
    }
#if !defined(__HIP_DEVICE_COMPILE__)
    __syncthreads();
#endif
    imma_reduce4_u32_pair_smem(acc0, acc1, sx);
    if constexpr (R >= 4) { imma_reduce4_u32_pair_smem(acc2, acc3, sx); }
    if constexpr (R == 8) {
        imma_reduce4_u32_pair_smem(acc4, acc5, sx);
        imma_reduce4_u32_pair_smem(acc6, acc7, sx);
    }
    if (k4 == 0) {
        const int mr = b64 * 64 + (tid >> 2);
        if (mr < logical_n_out) {
            const float ws = reinterpret_cast<const float*>(wb + scales_off)[mr] * out_scale;
            const uint32_t wsu = reinterpret_cast<const uint32_t*>(wb + wsums_off)[mr];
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
            emit(acc0, 0); emit(acc1, 1);
            if constexpr (R >= 4) { emit(acc2, 2); emit(acc3, 3); }
            if constexpr (R == 8) { emit(acc4, 4); emit(acc5, 5); emit(acc6, 6); emit(acc7, 7); }
        }
    }
}

template <int R>
__global__ void __launch_bounds__(256, 4)
imma_mixed2_u4u8_prequant_rN_kernel(const uint32_t* __restrict__ x_u32,
                                    const float* __restrict__ x_scales,
                                    const uint32_t* __restrict__ x_sums, int rows,
                                    const void* b0, size_t sc0, size_t ws0, float* y0, int no0, int nb0, float os0, bool u4_0,
                                    const void* b1, size_t sc1, size_t ws1, float* y1, int no1, int nb1, float os1, bool u4_1) {
#if defined(__HIP_DEVICE_COMPILE__)
    __shared__ uint32_t sx[(R == 8) ? 2048 : 512];
#else
    __shared__ uint32_t sx[512];
#endif
    int blk = int(blockIdx.x);
    const void* bm = nullptr; size_t scm = 0u, wsm = 0u; float* ym = nullptr; int nom = 0; float osm = 0.0f; bool u4m = false;
    if (blk < nb0) { bm = b0; scm = sc0; wsm = ws0; ym = y0; nom = no0; osm = os0; u4m = u4_0; }
    else if ((blk -= nb0) < nb1) { bm = b1; scm = sc1; wsm = ws1; ym = y1; nom = no1; osm = os1; u4m = u4_1; }
    else return;
    exec_c64_fw256_tile_2048_prequant_rN<R>(u4m, bm, scm, wsm, ym, nom, osm, blk, rows, sx, x_u32, x_scales, x_sums);
}

template <int R>
__global__ void __launch_bounds__(256, 4)
imma_mixed3_u4u8_prequant_rN_kernel(const uint32_t* __restrict__ x_u32,
                                    const float* __restrict__ x_scales,
                                    const uint32_t* __restrict__ x_sums, int rows,
                                    const void* b0, size_t sc0, size_t ws0, float* y0, int no0, int nb0, float os0, bool u4_0,
                                    const void* b1, size_t sc1, size_t ws1, float* y1, int no1, int nb1, float os1, bool u4_1,
                                    const void* b2, size_t sc2, size_t ws2, float* y2, int no2, int nb2, float os2, bool u4_2) {
#if defined(__HIP_DEVICE_COMPILE__)
    __shared__ uint32_t sx[(R == 8) ? 2048 : 512];
#else
    __shared__ uint32_t sx[512];
#endif
    int blk = int(blockIdx.x);
    const void* bm = nullptr; size_t scm = 0u, wsm = 0u; float* ym = nullptr; int nom = 0; float osm = 0.0f; bool u4m = false;
    if (blk < nb0) { bm = b0; scm = sc0; wsm = ws0; ym = y0; nom = no0; osm = os0; u4m = u4_0; }
    else if ((blk -= nb0) < nb1) { bm = b1; scm = sc1; wsm = ws1; ym = y1; nom = no1; osm = os1; u4m = u4_1; }
    else if ((blk -= nb1) < nb2) { bm = b2; scm = sc2; wsm = ws2; ym = y2; nom = no2; osm = os2; u4m = u4_2; }
    else return;
    exec_c64_fw256_tile_2048_prequant_rN<R>(u4m, bm, scm, wsm, ym, nom, osm, blk, rows, sx, x_u32, x_scales, x_sums);
}

template <int R>
__global__ void __launch_bounds__(256, 4)
imma_mixed4_u4u8_prequant_rN_kernel(const uint32_t* __restrict__ x_u32,
                                    const float* __restrict__ x_scales,
                                    const uint32_t* __restrict__ x_sums, int rows,
                                    const void* b0, size_t sc0, size_t ws0, float* y0, int no0, int nb0, float os0, bool u4_0,
                                    const void* b1, size_t sc1, size_t ws1, float* y1, int no1, int nb1, float os1, bool u4_1,
                                    const void* b2, size_t sc2, size_t ws2, float* y2, int no2, int nb2, float os2, bool u4_2,
                                    const void* b3, size_t sc3, size_t ws3, float* y3, int no3, int nb3, float os3, bool u4_3) {
#if defined(__HIP_DEVICE_COMPILE__)
    __shared__ uint32_t sx[(R == 8) ? 2048 : 512];
#else
    __shared__ uint32_t sx[512];
#endif
    int blk = int(blockIdx.x);
    const void* bm = nullptr; size_t scm = 0u, wsm = 0u; float* ym = nullptr; int nom = 0; float osm = 0.0f; bool u4m = false;
    if (blk < nb0) { bm = b0; scm = sc0; wsm = ws0; ym = y0; nom = no0; osm = os0; u4m = u4_0; }
    else if ((blk -= nb0) < nb1) { bm = b1; scm = sc1; wsm = ws1; ym = y1; nom = no1; osm = os1; u4m = u4_1; }
    else if ((blk -= nb1) < nb2) { bm = b2; scm = sc2; wsm = ws2; ym = y2; nom = no2; osm = os2; u4m = u4_2; }
    else if ((blk -= nb2) < nb3) { bm = b3; scm = sc3; wsm = ws3; ym = y3; nom = no3; osm = os3; u4m = u4_3; }
    else return;
    exec_c64_fw256_tile_2048_prequant_rN<R>(u4m, bm, scm, wsm, ym, nom, osm, blk, rows, sx, x_u32, x_scales, x_sums);
}

template <int R>
__global__ void __launch_bounds__(256, 4)
imma_mixed5_u4u8_prequant_rN_kernel(const uint32_t* __restrict__ x_u32,
                                    const float* __restrict__ x_scales,
                                    const uint32_t* __restrict__ x_sums, int rows,
                                    const void* b0, size_t sc0, size_t ws0, float* y0, int no0, int nb0, float os0, bool u4_0,
                                    const void* b1, size_t sc1, size_t ws1, float* y1, int no1, int nb1, float os1, bool u4_1,
                                    const void* b2, size_t sc2, size_t ws2, float* y2, int no2, int nb2, float os2, bool u4_2,
                                    const void* b3, size_t sc3, size_t ws3, float* y3, int no3, int nb3, float os3, bool u4_3,
                                    const void* b4, size_t sc4, size_t ws4, float* y4, int no4, int nb4, float os4, bool u4_4) {
#if defined(__HIP_DEVICE_COMPILE__)
    __shared__ uint32_t sx[(R == 8) ? 2048 : 512];
#else
    __shared__ uint32_t sx[512];
#endif
    int blk = int(blockIdx.x);
    const void* bm = nullptr; size_t scm = 0u, wsm = 0u; float* ym = nullptr; int nom = 0; float osm = 0.0f; bool u4m = false;
    if (blk < nb0) { bm = b0; scm = sc0; wsm = ws0; ym = y0; nom = no0; osm = os0; u4m = u4_0; }
    else if ((blk -= nb0) < nb1) { bm = b1; scm = sc1; wsm = ws1; ym = y1; nom = no1; osm = os1; u4m = u4_1; }
    else if ((blk -= nb1) < nb2) { bm = b2; scm = sc2; wsm = ws2; ym = y2; nom = no2; osm = os2; u4m = u4_2; }
    else if ((blk -= nb2) < nb3) { bm = b3; scm = sc3; wsm = ws3; ym = y3; nom = no3; osm = os3; u4m = u4_3; }
    else if ((blk -= nb3) < nb4) { bm = b4; scm = sc4; wsm = ws4; ym = y4; nom = no4; osm = os4; u4m = u4_4; }
    else return;
    exec_c64_fw256_tile_2048_prequant_rN<R>(u4m, bm, scm, wsm, ym, nom, osm, blk, rows, sx, x_u32, x_scales, x_sums);
}

template <bool SHGATE_BF16, int R>
__global__ void __launch_bounds__(256, 4)
imma_u8_router_shgate_fast_rN_kernel(const uint4* __restrict__ w64,
                                     const float* __restrict__ w_scales,
                                     const uint32_t* __restrict__ w_sums,
                                     const void* __restrict__ w_shgate,
                                     const float* __restrict__ xn_f32,
                                     uint32_t* __restrict__ xn_u32_out,
                                     float* __restrict__ xn_sc_out,
                                     uint32_t* __restrict__ xn_su_out,
                                     float* __restrict__ rl_out,
                                     float* __restrict__ sg_out,
                                     float router_scale, int n_expert, int rows,
                                     int32_t* __restrict__ d_ids_out = nullptr,
                                     float* __restrict__ d_wts_out = nullptr,
                                     int parity_rank = -1,
                                     uint32_t* __restrict__ d_done_cnt = nullptr) {
    static_assert(R == 2 || R == 4 || R == 8);
    const int row_base = int(blockIdx.y) * R;
    const int rem = min(R, rows - row_base);
    if (rem <= 0) return;
    xn_f32 += size_t(row_base) * 2048u;
    if (xn_u32_out) xn_u32_out += size_t(row_base) * 512u;
    if (xn_sc_out) xn_sc_out += row_base;
    if (xn_su_out) xn_su_out += row_base;
    rl_out += size_t(row_base) * size_t(n_expert);
    sg_out += row_base;
    if (d_ids_out) d_ids_out += size_t(row_base) * 8u;
    if (d_wts_out) d_wts_out += size_t(row_base) * 8u;
    rows = rem;

    const int blk = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;

    // 2-pass R==8 layout (8,192 B sx + 100 B meta = 8,292 B <= 16,384 B, 4 CTA/CU!)
    constexpr int kR8Passes = (R == 8) ? 2 : 1;
    constexpr int kR8Stride = (R == 8) ? 256 : 512;
    __shared__ union {
        uint32_t sx[R * kR8Stride];
        unsigned int sr[R * 64];
        float sf[8];
        uint32_t is_last;
    } sm;
    __shared__ float s_xsc[8];
    __shared__ uint32_t s_xsu[8];

    if (blk < rows) {
        const float4* x4 = reinterpret_cast<const float4*>(xn_f32 + size_t(blk) * 2048u);
        float acc = 0.0f;
        if constexpr (SHGATE_BF16) {
            const uint4 p = reinterpret_cast<const uint4*>(w_shgate)[tid];
            const float4 xa = x4[tid * 2];
            const float4 xb = x4[tid * 2 + 1];
            acc = fmaf(__uint_as_float((p.x & 0xffffu) << 16), xa.x, 0.0f);
            acc = fmaf(__uint_as_float(p.x & 0xffff0000u),     xa.y, acc);
            acc = fmaf(__uint_as_float((p.y & 0xffffu) << 16), xa.z, acc);
            acc = fmaf(__uint_as_float(p.y & 0xffff0000u),     xa.w, acc);
            acc = fmaf(__uint_as_float((p.z & 0xffffu) << 16), xb.x, acc);
            acc = fmaf(__uint_as_float(p.z & 0xffff0000u),     xb.y, acc);
            acc = fmaf(__uint_as_float((p.w & 0xffffu) << 16), xb.z, acc);
            acc = fmaf(__uint_as_float(p.w & 0xffff0000u),     xb.w, acc);
        } else {
            const float4* w4 = reinterpret_cast<const float4*>(w_shgate);
            const float4 wa = w4[tid], wb = w4[256 + tid];
            const float4 xa = x4[tid], xb = x4[256 + tid];
            acc = fmaf(wa.x, xa.x, 0.0f);
            acc = fmaf(wa.y, xa.y, acc); acc = fmaf(wa.z, xa.z, acc); acc = fmaf(wa.w, xa.w, acc);
            acc = fmaf(wb.x, xb.x, acc); acc = fmaf(wb.y, xb.y, acc); acc = fmaf(wb.z, xb.z, acc);
            acc = fmaf(wb.w, xb.w, acc);
        }
        const float tot = imma_block_sum_f_256_shfl(acc, sm.sf);
        if (tid == 0) sg_out[blk] = tot;
        __syncthreads();
    }

    // R==8 2-pass quant + dot (strictly 0-ULP, <= 8.3 KiB LDS)
    const int q_row = warp;
    float am = 0.0f;
    if (q_row < rows) {
        const float4* x4 = reinterpret_cast<const float4*>(xn_f32 + size_t(q_row) * 2048u);
        for (int c = 0; c < 16; ++c) {
            const float4 v = x4[c * 32 + lane];
            am = fmaxf(am, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
        }
    }
    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 16));
    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 8));
    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 4));
    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
    const float q_inv = (q_row < rows && am > 0.0f) ? (127.0f / am) : 0.0f;
    if (lane == 0) {
        s_xsc[q_row] = (q_row < rows && am > 0.0f) ? (am * (1.0f / 127.0f)) : 0.0f;
    }

    const int b64 = blk >> 3;
    const int sub16 = (blk >> 1) & 3;
    const int sub8 = blk & 1;
    const int lane32 = tid & 31;
    const int k_sub = tid >> 5;
    const int k4 = tid & 3;
    const uint4* wp = w64 + ((size_t(b64) * 32u * 4u + size_t(sub16)) * 64u + size_t(sub8) * 32u + size_t(lane32));
    unsigned int acc0 = 0u, acc1 = 0u, acc2 = 0u, acc3 = 0u;
    unsigned int acc4 = 0u, acc5 = 0u, acc6 = 0u, acc7 = 0u;
    uint32_t lsum = 0u;

    const int n_blks = (n_expert + 7) >> 3;
    const bool dist_wb = (n_blks >= 2 * rows);

    for (int pass = 0; pass < kR8Passes; ++pass) {
        const int sx_base = q_row * 256 + lane;
        const int x4_base = pass * 256;
        if (q_row < rows && am > 0.0f) {
            const float4* x4 = reinterpret_cast<const float4*>(xn_f32 + size_t(q_row) * 2048u) + x4_base;
            for (int c = 0; c < 8; ++c) {
                sm.sx[sx_base + c * 32] = pack4_u8_from_f4(x4[c * 32 + lane], q_inv, lsum);
            }
        } else {
            for (int c = 0; c < 8; ++c) sm.sx[sx_base + c * 32] = 0x80808080u;
            if (q_row < rows) lsum += 32u * 128u;
        }
        __syncthreads();
        if (xn_u32_out) {
            if (dist_wb) {
                if (blk >= rows && blk < 2 * rows) {
                    const int ri = blk - rows;
                    xn_u32_out[size_t(ri) * 512u + size_t(pass * 256 + tid)] = sm.sx[ri * 256 + tid];
                }
            } else if (blk == 0) {
                for (int ri = 0; ri < rows; ++ri) {
                    xn_u32_out[size_t(ri) * 512u + size_t(pass * 256 + tid)] = sm.sx[ri * 256 + tid];
                }
            }
        }
        const int kt_start = pass * 16 + k_sub;
        const int kt_end = (pass + 1) * 16;
        for (int kt = kt_start; kt < kt_end; kt += 8) {
            const uint4 wv = wp[size_t(kt) * 256u];
            const int ko = (kt - pass * 16) * 16 + k4;
            acc0 = __dp4a(wv.x, sm.sx[0 * 256 + ko + 0], acc0); acc0 = __dp4a(wv.y, sm.sx[0 * 256 + ko + 4], acc0);
            acc0 = __dp4a(wv.z, sm.sx[0 * 256 + ko + 8], acc0); acc0 = __dp4a(wv.w, sm.sx[0 * 256 + ko + 12], acc0);
            acc1 = __dp4a(wv.x, sm.sx[1 * 256 + ko + 0], acc1); acc1 = __dp4a(wv.y, sm.sx[1 * 256 + ko + 4], acc1);
            acc1 = __dp4a(wv.z, sm.sx[1 * 256 + ko + 8], acc1); acc1 = __dp4a(wv.w, sm.sx[1 * 256 + ko + 12], acc1);
            acc2 = __dp4a(wv.x, sm.sx[2 * 256 + ko + 0], acc2); acc2 = __dp4a(wv.y, sm.sx[2 * 256 + ko + 4], acc2);
            acc2 = __dp4a(wv.z, sm.sx[2 * 256 + ko + 8], acc2); acc2 = __dp4a(wv.w, sm.sx[2 * 256 + ko + 12], acc2);
            acc3 = __dp4a(wv.x, sm.sx[3 * 256 + ko + 0], acc3); acc3 = __dp4a(wv.y, sm.sx[3 * 256 + ko + 4], acc3);
            acc3 = __dp4a(wv.z, sm.sx[3 * 256 + ko + 8], acc3); acc3 = __dp4a(wv.w, sm.sx[3 * 256 + ko + 12], acc3);
            acc4 = __dp4a(wv.x, sm.sx[4 * 256 + ko + 0], acc4); acc4 = __dp4a(wv.y, sm.sx[4 * 256 + ko + 4], acc4);
            acc4 = __dp4a(wv.z, sm.sx[4 * 256 + ko + 8], acc4); acc4 = __dp4a(wv.w, sm.sx[4 * 256 + ko + 12], acc4);
            acc5 = __dp4a(wv.x, sm.sx[5 * 256 + ko + 0], acc5); acc5 = __dp4a(wv.y, sm.sx[5 * 256 + ko + 4], acc5);
            acc5 = __dp4a(wv.z, sm.sx[5 * 256 + ko + 8], acc5); acc5 = __dp4a(wv.w, sm.sx[5 * 256 + ko + 12], acc5);
            acc6 = __dp4a(wv.x, sm.sx[6 * 256 + ko + 0], acc6); acc6 = __dp4a(wv.y, sm.sx[6 * 256 + ko + 4], acc6);
            acc6 = __dp4a(wv.z, sm.sx[6 * 256 + ko + 8], acc6); acc6 = __dp4a(wv.w, sm.sx[6 * 256 + ko + 12], acc6);
            acc7 = __dp4a(wv.x, sm.sx[7 * 256 + ko + 0], acc7); acc7 = __dp4a(wv.y, sm.sx[7 * 256 + ko + 4], acc7);
            acc7 = __dp4a(wv.z, sm.sx[7 * 256 + ko + 8], acc7); acc7 = __dp4a(wv.w, sm.sx[7 * 256 + ko + 12], acc7);
        }
        if (pass + 1 < kR8Passes) __syncthreads();
    }

    lsum += __shfl_xor_sync(0xffffffffu, lsum, 16);
    lsum += __shfl_xor_sync(0xffffffffu, lsum, 8);
    lsum += __shfl_xor_sync(0xffffffffu, lsum, 4);
    lsum += __shfl_xor_sync(0xffffffffu, lsum, 2);
    lsum += __shfl_xor_sync(0xffffffffu, lsum, 1);
    if (lane == 0) s_xsu[q_row] = lsum;

    acc0 += __shfl_xor_sync(0xffffffffu, acc0, 1); acc0 += __shfl_xor_sync(0xffffffffu, acc0, 2);
    acc1 += __shfl_xor_sync(0xffffffffu, acc1, 1); acc1 += __shfl_xor_sync(0xffffffffu, acc1, 2);
    acc2 += __shfl_xor_sync(0xffffffffu, acc2, 1); acc2 += __shfl_xor_sync(0xffffffffu, acc2, 2);
    acc3 += __shfl_xor_sync(0xffffffffu, acc3, 1); acc3 += __shfl_xor_sync(0xffffffffu, acc3, 2);
    acc4 += __shfl_xor_sync(0xffffffffu, acc4, 1); acc4 += __shfl_xor_sync(0xffffffffu, acc4, 2);
    acc5 += __shfl_xor_sync(0xffffffffu, acc5, 1); acc5 += __shfl_xor_sync(0xffffffffu, acc5, 2);
    acc6 += __shfl_xor_sync(0xffffffffu, acc6, 1); acc6 += __shfl_xor_sync(0xffffffffu, acc6, 2);
    acc7 += __shfl_xor_sync(0xffffffffu, acc7, 1); acc7 += __shfl_xor_sync(0xffffffffu, acc7, 2);
    __syncthreads();
    if (xn_u32_out && tid == 0) {
        if (dist_wb) {
            if (blk >= rows && blk < 2 * rows) {
                const int ri = blk - rows;
                xn_sc_out[ri] = s_xsc[ri];
                xn_su_out[ri] = s_xsu[ri];
            }
        } else if (blk == 0) {
            for (int ri = 0; ri < rows; ++ri) {
                xn_sc_out[ri] = s_xsc[ri];
                xn_su_out[ri] = s_xsu[ri];
            }
        }
    }
    if (k4 == 0) {
        const int idx = k_sub * 8 + (lane32 >> 2);
        sm.sr[idx] = acc0; sm.sr[64 + idx] = acc1;
        sm.sr[128 + idx] = acc2; sm.sr[192 + idx] = acc3;
        sm.sr[256 + idx] = acc4; sm.sr[320 + idx] = acc5;
        sm.sr[384 + idx] = acc6; sm.sr[448 + idx] = acc7;
    }
    __syncthreads();
    if (tid < 8) {
        const int mr = blk * 8 + tid;
        if (mr < n_expert) {
            const float ws = w_scales[mr] * router_scale;
            const uint32_t wsu = w_sums[mr];
            const size_t ldo = size_t(n_expert);
            for (int r = 0; r < 8; ++r) {
                if (r < rows) {
                    const int base = r * 64 + tid;
                    const uint32_t dr = sm.sr[base] + sm.sr[base + 8] + sm.sr[base + 16] + sm.sr[base + 24]
                                      + sm.sr[base + 32] + sm.sr[base + 40] + sm.sr[base + 48] + sm.sr[base + 56];
                    rl_out[size_t(r) * ldo + size_t(mr)] =
                        float(static_cast<int32_t>(dr - ((wsu + s_xsu[r]) << 7) + 2048u * 16384u)) * (ws * s_xsc[r]);
                }
            }
        }
    }
#if defined(__HIP_DEVICE_COMPILE__)
    if (d_ids_out && d_wts_out && d_done_cnt && n_expert <= 256) {
        __syncthreads();
        __threadfence();
        if (tid == 0) {
            const uint32_t done = atomicAdd(&d_done_cnt[blockIdx.y], 1u) + 1u;
            const uint32_t is_last = (done == gridDim.x) ? 1u : 0u;
            sm.is_last = is_last;
            if (is_last) d_done_cnt[blockIdx.y] = 0u;
        }
        __syncthreads();
        if (sm.is_last) {
            if (warp < rows) {
                const float* lg = rl_out + size_t(warp) * size_t(n_expert);
                uint64_t keys[8];
                for (int s = 0; s < 8; ++s) {
                    const int id = lane + s * 32;
                    if (id < n_expert) {
                        const float v = *HERD_AS_GLOBAL(const volatile float, lg + id);
                        keys[s] = (uint64_t(imma_route_float_to_sortable_u32(v)) << 32) | uint32_t(255 - id);
                    } else {
                        keys[s] = 0ULL;
                    }
                }
                int32_t my_id = 0;
                float my_v = -3.4e38f;
                float top0_v = -3.4e38f;
                for (int j = 0; j < 8; ++j) {
                    uint64_t bk = keys[0];
                    for (int s = 1; s < 8; ++s) if (keys[s] > bk) bk = keys[s];
                    uint32_t b_hi = static_cast<uint32_t>(bk >> 32);
                    uint32_t b_lo = static_cast<uint32_t>(bk & 0xffffffffu);
                    for (int off = 16; off > 0; off >>= 1) {
                        const uint32_t p_hi = __shfl_xor_sync(0xffffffffu, b_hi, off);
                        const uint32_t p_lo = __shfl_xor_sync(0xffffffffu, b_lo, off);
                        if (p_hi > b_hi || (p_hi == b_hi && p_lo > b_lo)) { b_hi = p_hi; b_lo = p_lo; }
                    }
                    const int win_id = 255 - int(b_lo & 0xFFu);
                    const float win_v = ((b_hi | b_lo) != 0u) ? imma_route_sortable_u32_to_float(b_hi) : -3.4e38f;
                    if (j == 0) top0_v = win_v;
                    if (lane == j) { my_id = win_id; my_v = win_v; }
                    if ((win_id & 31) == lane) {
                        const int win_s = win_id >> 5;
                        for (int s = 0; s < 8; ++s) if (s == win_s) keys[s] = 0ULL;
                    }
                }
                const float ev = (lane < 8) ? expf(my_v - top0_v) : 0.0f;
                float sum = ev;
                sum += __shfl_xor_sync(0xffffffffu, sum, 1);
                sum += __shfl_xor_sync(0xffffffffu, sum, 2);
                sum += __shfl_xor_sync(0xffffffffu, sum, 4);
                if (lane < 8) {
                    const float denom = fmaxf(sum, 6.103515625e-5f);
                    int32_t out_id = my_id;
                    float out_w = ev / denom;
                    if (parity_rank >= 0 && ((out_id & 1) != parity_rank)) {
                        out_id = -1;
                        out_w = 0.0f;
                    }
                    const size_t out_off = size_t(warp) * 8u + size_t(lane);
                    d_ids_out[out_off] = out_id;
                    d_wts_out[out_off] = out_w;
                }
            }
        }
    }
#else
    (void)d_ids_out; (void)d_wts_out; (void)parity_rank; (void)d_done_cnt;
#endif
}
"""


@dataclass(frozen=True)
class MutantSpec:
    name: str
    mode: str  # "static" or "live"
    expected_prefix: str
    mutator: Callable[[str], str]


def _sub_once(src: str, old: str, new: str) -> str:
    assert old in src, f"Mutant anchor not found: {old[:80]!r}"
    return src.replace(old, new, 1)


MUTANT_MATRIX: Tuple[MutantSpec, ...] = (
    # --- 7 Static R1/R2 Mutants ---
    MutantSpec(
        "M01_MUSA_LEAK_MIXED2_SEQS8",
        "static",
        "R1_MUSA_LEAK_MIXED2_SEQS8",
        lambda s: _sub_once(s, "#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)", "#if 1"),
    ),
    MutantSpec(
        "M02_MUSA_BREAK_2K_BUDGET_EXEC",
        "static",
        "R1_MUSA_EXEC_2K_BROKEN",
        lambda s: _sub_once(
            s,
            "constexpr int kPasses = (R == 2) ? 2 : ((R == 4) ? 4 : 8);",
            "constexpr int kPasses = (R == 2) ? 2 : ((R == 4) ? 4 : 2);",
        ),
    ),
    MutantSpec(
        "M03_HIP_MIXED2_SEQS8_STILL_8PASS_2K",
        "static",
        "R1_HIP_MIXED2_SEQS8_KPASSES",
        lambda s: _sub_once(
            s,
            "constexpr int kStride = (R == 4) ? 128 : 512;\n    constexpr int kPasses = (R == 4) ? 4 : 1;",
            "constexpr int kStride = (R == 4) ? 128 : 64;\n    constexpr int kPasses = (R == 4) ? 4 : 8;",
        ),
    ),
    MutantSpec(
        "M04_HIP_MIXED3_FORGOT_ENLARGE_SX",
        "static",
        "R1_HIP_MIXED_CALLER_SX_MISMATCH",
        lambda s: s.replace(
            "imma_mixed3_u4u8_prequant_rN_kernel(",
            "imma_mixed3_u4u8_prequant_rN_kernel(",
            1,
        ).replace(
            "__shared__ uint32_t sx[(R == 8) ? 2048 : 512];",
            "__shared__ uint32_t sx[512];",
            2,  # hits mixed2 & mixed3; verify non-noop and kills caller mismatch
        ),
    ),
    MutantSpec(
        "M05_ROUTER_SEPARATE_SMEM_EXCEEDS_16K",
        "static",
        "R2_ROUTER_LDS_EXCEEDS_16K",
        lambda s: _sub_once(
            s,
            "constexpr int kR8Stride = (R == 8) ? 256 : 512;",
            "constexpr int kR8Stride = (R == 8) ? 512 : 512;",
        ),
    ),
    MutantSpec(
        "M06_ROUTER_BARE_VOLATILE_FLAT_LEAK",
        "static",
        "R2_ROUTER_BARE_VOLATILE_FLAT_LEAK",
        lambda s: _sub_once(
            s,
            "*HERD_AS_GLOBAL(const volatile float, lg + id)",
            "*reinterpret_cast<const volatile float*>(lg + id)",
        ),
    ),
    MutantSpec(
        "M07_ROUTER_DROP_VOLATILE_STALE_L1",
        "static",
        "R2_ROUTER_MISSING_GLOBAL_GLC_LOAD",
        lambda s: _sub_once(
            s,
            "*HERD_AS_GLOBAL(const volatile float, lg + id)",
            "lg[id]",
        ),
    ),
    # --- 7 Live 256T ASan+UBSan Runtime Mutants ---
    MutantSpec(
        "M08_LIVE_MIXED2_HALF_K_LOOP_BUG",
        "live",
        "R3_RUNTIME_FAIL",
        lambda s: _sub_once(s, "constexpr int k128 = 16;", "constexpr int k128 = 8;"),
    ),
    MutantSpec(
        "M09_LIVE_MIXED2_EXTRA_SWAP_BARRIER_BUDGET",
        "live",
        "R3_RUNTIME_FAIL",
        lambda s: _sub_once(
            s,
            "if constexpr (kPasses > 1) {\n            if (p + 1 < kPasses) { __syncthreads(); load_chunk(p + 1); __syncthreads(); }\n        }",
            "__syncthreads(); __syncthreads(); __syncthreads(); __syncthreads();",
        ),
    ),
    MutantSpec(
        "M10_LIVE_MIXED5_WRONG_PASS2_OFFSET",
        "live",
        "R3_RUNTIME_FAIL",
        lambda s: _sub_once(
            s,
            "const int off = p * 256 + tid;\n                for (int r = 0; r < 8; ++r) {",
            "const int off = tid;\n                for (int r = 0; r < 8; ++r) {",
        ),
    ),
    MutantSpec(
        "M11_LIVE_ROUTER_SMEM_ALIAS_CORRUPT_SX",
        "live",
        "R3_RUNTIME_FAIL",
        lambda s: _sub_once(
            s,
            "__syncthreads();\n        if (xn_u32_out) {",
            "if (tid < 16) sm.sx[tid] ^= 0x01010101u;\n        __syncthreads();\n        if (xn_u32_out) {",
        ),
    ),
    MutantSpec(
        "M12_LIVE_ROUTER_BROKEN_TIE_BREAK",
        "live",
        "R3_RUNTIME_FAIL",
        lambda s: _sub_once(
            s,
            "uint32_t(255 - id);",
            "uint32_t(id);",
        ),
    ),
    MutantSpec(
        "M13_LIVE_ROUTER_PRE_SOFTMAX_PARITY_FILTER",
        "live",
        "R3_RUNTIME_FAIL",
        lambda s: _sub_once(
            s,
            "const float ev = (lane < 8) ? expf(my_v - top0_v) : 0.0f;",
            "const float ev = (lane < 8 && (parity_rank < 0 || ((my_id & 1) == parity_rank))) ? expf(my_v - top0_v) : 0.0f;",
        ),
    ),
    MutantSpec(
        "M14_LIVE_ROUTER_MISSING_DONE_CNT_RESET",
        "live",
        "R3_RUNTIME_FAIL",
        lambda s: _sub_once(
            s,
            "if (is_last) d_done_cnt[blockIdx.y] = 0u;",
            "/* intentionally omitted done_cnt reset for HIP Graph replay */",
        ),
    ),
)


# ============================================================================
# Unittest Suite
# ============================================================================

class TestWaveR17CFMixedAndRouterLds16k(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.src_text = SRC_REPACK.read_text()

    def test_00_cct_table_and_power_set_coverage(self) -> None:
        """{R1..R5}: Verify Algorithm G CCT table covers all ordered requirements and meaningful subsets."""
        covered_subsets = {row.reqs for row in CCT_SPEC_TABLE}
        for sub in MEANINGFUL_SUBSETS:
            self.assertIn(sub, covered_subsets, f"Missing CCT coverage for subset {sub}")
        covered_reqs = {r for row in CCT_SPEC_TABLE for r in row.reqs}
        self.assertEqual(covered_reqs, set(ORDERED_REQS))

    def test_01_r1_4mode_isolation_and_musa_2k_preserved(self) -> None:
        """{R1}: 4-mode isolation, MUSA 2 KiB preservation, HIP R==8 1/2-pass + all-4 caller sx match."""
        findings = audit_r1_4mode_and_musa_2k(self.src_text)
        self.assertEqual(
            findings,
            [],
            "R1 findings:\n  - " + "\n  - ".join(f"{f.rule}: {f.detail}" for f in findings),
        )

    def test_02_r1_r2_router_lds16k_and_global_glc_contract(self) -> None:
        """{R1, R2}: Router R==8 static LDS <= 16,384 B, 0 bare-volatile flat leak, global glc preserved."""
        findings = audit_r2_router_lds_and_glc(self.src_text)
        self.assertEqual(
            findings,
            [],
            "R2 findings:\n  - " + "\n  - ".join(f"{f.rule}: {f.detail}" for f in findings),
        )

    def test_03_r3_live_cpp20_256t_asan_ubsan_parity_and_dyn_barrier(self) -> None:
        """{R1, R2, R3}: Real extracted HIP kernels in 256T ASan+UBSan 0-ULP + dynamic barrier gates."""
        findings = run_live_cpp20_256t_sim(self.src_text, extra_tag="real")
        self.assertEqual(
            findings,
            [],
            "R3 live 256T ASan+UBSan findings:\n  - "
            + "\n  - ".join(f"{f.rule}: {f.detail}" for f in findings),
        )

    def test_04_r4_live_gfx1030_isa_hard_gates(self) -> None:
        """{R1, R2, R4}: Live hipcc gfx1030 ISA gates for mixed2_seqs8<8>, mixed{2..5}<8>, router<{T,F},8>."""
        stats, err = compile_gfx1030_isa(SRC_REPACK)
        self.assertEqual(err, "", f"R4 hipcc compile error: {err}")

        def _find_one(token: str) -> KernelIsaStats:
            matches = [v for k, v in stats.items() if token in k]
            self.assertEqual(
                len(matches),
                1,
                f"Expected exactly 1 gfx1030 kernel matching {token!r}, got {[m.name for m in matches]}",
            )
            return matches[0]

        errs: List[str] = []

        # 1. mixed2_seqs8<8>
        m2s8 = _find_one("imma_mixed2_u4u8_prequant_gdn_conv_seqs8_hip_kernelILi8EE")
        if not (m2s8.vgpr <= 64 and m2s8.vgpr_spill == 0 and m2s8.sgpr_spill == 0 and m2s8.priv == 0):
            errs.append(f"R4_MIXED2_SEQS8_REG: {m2s8}")
        if not (m2s8.flat_all == 0 and m2s8.traps == 0 and m2s8.udot4 >= 1 and m2s8.sdot4 == 0):
            errs.append(f"R4_MIXED2_SEQS8_ISA: {m2s8}")
        if not (8192 <= m2s8.lds <= 16384):
            errs.append(f"R4_MIXED2_SEQS8_LDS_NOT_8K_16K: lds={m2s8.lds} (must be in [8192, 16384])")
        if m2s8.lds >= 16384 and m2s8.barriers > 4:
            errs.append(f"R4_MIXED2_SEQS8_1PASS_BAR: bar={m2s8.barriers} > 4")

        # 2. ALL FOUR mixed{2,3,4,5}_prequant<8>
        for k in (2, 3, 4, 5):
            mk = _find_one(f"imma_mixed{k}_u4u8_prequant_rN_kernelILi8EE")
            if not (mk.vgpr <= 64 and mk.vgpr_spill == 0 and mk.sgpr_spill == 0 and mk.priv == 0):
                errs.append(f"R4_MIXED{k}_PREQ_REG: {mk}")
            if not (mk.flat_all == 0 and mk.traps == 0 and mk.udot4 >= 1 and mk.sdot4 == 0):
                errs.append(f"R4_MIXED{k}_PREQ_ISA: {mk}")
            if not (8192 <= mk.lds <= 16384):
                errs.append(f"R4_MIXED{k}_PREQ_LDS_NOT_8K_16K: lds={mk.lds} (must be in [8192, 16384])")
            if mk.lds >= 16384 and mk.barriers > 2:
                errs.append(f"R4_MIXED{k}_PREQ_1PASS_BAR: bar={mk.barriers} > 2")

        # 3. BOTH router_shgate_fast<{true,false}, 8>
        for bf16_tok, label in (("ILb1ELi8ELb0ELb0EE", "BF16"), ("ILb0ELi8ELb0ELb0EE", "F32")):
            rt = _find_one(f"imma_u8_router_shgate_fast_rN_kernel{bf16_tok}")
            if rt.lds > 16384:
                errs.append(f"R4_ROUTER_{label}_LDS_CLIFF: lds={rt.lds} > 16384")
            if rt.flat_all != 0:
                errs.append(f"R4_ROUTER_{label}_FLAT_LEAK: flat={rt.flat_all} != 0")
            if rt.glc_global_load < 1:
                errs.append(f"R4_ROUTER_{label}_NO_GLC_GLOBAL_LOAD: glc_global_load={rt.glc_global_load} < 1")
            if not (rt.vgpr <= 64 and rt.vgpr_spill == 0 and rt.sgpr_spill == 0 and rt.priv == 0):
                errs.append(f"R4_ROUTER_{label}_REG: {rt}")
            if not (rt.traps == 0 and rt.udot4 >= 1 and rt.sdot4 == 0):
                errs.append(f"R4_ROUTER_{label}_ISA: {rt}")

        self.assertEqual(errs, [], "R4 gfx1030 ISA hard gate failures:\n  - " + "\n  - ".join(errs))

    def test_05_r5_adversarial_14_mutant_kill_matrix(self) -> None:
        """{R1..R5}: 0 FP on clean reference fixture + 14/14 verified non-noop single-fault mutant kills."""
        # 1. Verify clean reference fixture has 0 false positives across R1, R2, and live 256T R3
        self.assertEqual(audit_r1_4mode_and_musa_2k(CLEAN_FIXTURE_1PASS), [], "Clean fixture FP in R1")
        self.assertEqual(audit_r2_router_lds_and_glc(CLEAN_FIXTURE_1PASS), [], "Clean fixture FP in R2")
        self.assertEqual(
            run_live_cpp20_256t_sim(CLEAN_FIXTURE_1PASS, extra_tag="clean"),
            [],
            "Clean fixture FP in live 256T R3",
        )

        # 2. Verify all 14 single-fault mutants are non-noop and killed by exact expected rule prefix
        def _eval_mut(mut: MutantSpec) -> Tuple[MutantSpec, bool, List[Finding]]:
            mutated = mut.mutator(CLEAN_FIXTURE_1PASS)
            if mutated == CLEAN_FIXTURE_1PASS:
                return mut, True, []
            if mut.mode == "static":
                fs = audit_r1_4mode_and_musa_2k(mutated) + audit_r2_router_lds_and_glc(mutated)
            else:
                fs = run_live_cpp20_256t_sim(mutated, extra_tag=mut.name)
            return mut, False, fs

        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
            results = list(ex.map(_eval_mut, MUTANT_MATRIX))
        for mut, is_noop, fs in results:
            with self.subTest(mutant=mut.name):
                self.assertFalse(is_noop, f"{mut.name} was a no-op")
                self.assertTrue(
                    any(f.rule.startswith(mut.expected_prefix) for f in fs),
                    f"{mut.name} escaped! Expected prefix {mut.expected_prefix!r}, got {fs}",
                )


if __name__ == "__main__":
    unittest.main()
