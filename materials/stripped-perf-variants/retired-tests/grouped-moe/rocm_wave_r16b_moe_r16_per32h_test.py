#!/usr/bin/env python3
"""
Adversarial TDD Acceptance Suite for Wave R16-B:
  ROCm gfx1030 MoE R16 PER32_H Extension (SUB_R in {2,4}, sh_n_ff in {256,512},
  tot_h <= 144 -> 92,160 B <= 128 KiB scratch, eliminating 41x quant_h512 + 11.5 MiB/step h_buf).
  Target (read-only audited):
    - features/grouped-moe/src/imma_u4_experts.hip

Ordered Requirements (N = 5, preserving precedence):
  1. R1_4MODE_ENV_FAILCLOSED_AND_DISPATCH_GUARDS
  2. R2_SCRATCH_BUDGET_EARLY_EXIT_AND_SH256_CONTRACT
  3. R3_LIVE_CPP20_256T_ASAN_UBSAN_GU_TO_DOWN_PER32_ORACLE
  4. R4_LIVE_GFX1030_ISA_VGPR64_CFG_HARD_GATES
  5. R5_ADVERSARIAL_17_MUTANT_KILL_MATRIX

Algorithm G Coordinate Axes:
  - BuildMode   : {HIP_DEVICE, HIP_CXX_HOST, MUSA_DEVICE, MUSA_CXX_HOST}
  - EnvVal      : {unset, "", "1", "0", "2", "-1", "01", "1 ", "true", "abc"}
  - Rows        : {9, 11, 12, 16} (rr = rows * 8 in {72, 88, 96, 128}, tot_h <= 144)
  - SubR        : {2, 4}
  - LayoutMode  : {SP1_ST1, SP0_ST0, SP1_ST0, SP0_ST1} (SPLIT_PROJ x SERIAL_TILE)
  - SharedCfg   : {HAS_SHARED=false, HAS_SHARED=true & sh_n_ff=512, HAS_SHARED=true & sh_n_ff=256}
  - SlotDist    : {parity_even+high_dyn, sh256_r0_ge_n, cnt16+same_tok_dup+zero_grp0+noclamp,
                   cnt11_msub3_msub1_msub2, all_neg1, oob_a_eq_rr}
  - PoisonState : {neg1_NaN_null_expert_sentinel, tight_rr_n_heap_allocs, sh256_hi256_NaN_0xdeadbeef}

Runnable command:
  PYTHONDONTWRITEBYTECODE=1 python3 -B \
    /home/kunweiz/PolyStrataHerd-rocm/features/grouped-moe/tests/rocm_wave_r16b_moe_r16_per32h_test.py -v
"""

from __future__ import annotations

import concurrent.futures
import os
import threading
import re
import shutil
import signal
import subprocess
import tempfile
import unittest
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Set, Tuple

REPO_ROOT = Path(__file__).resolve().parents[3]
GM_SRC = REPO_ROOT / "features" / "grouped-moe" / "src"
HIP_COMPAT = REPO_ROOT / "third_party" / "upstream" / "engine" / "include" / "strata" / "hip_compat"
SRC_U4_EXP = GM_SRC / "imma_u4_experts.hip"

ENV_VAR = "HERD_ROCM_MOE_R16_PER32_H"
ENV_FN = "imma_rocm_moe_r16_per32_h_enabled"
ENV_PARSE_FN = "imma_rocm_moe_r16_per32_h_parse_env"
GU_PER32_R16_KERNEL = "imma_u4_moe_decode_gu_sk2_dedup_per32_r16_256_kernel"
DOWN_PER32_R16_KERNEL = "imma_u4_moe_decode_down_fw256_dedup_per32_r16_kernel"
LAUNCHER_R16 = "imma_launch_moe_dedup_r16"

ORDERED_REQS: Tuple[str, ...] = (
    "R1_4MODE_ENV_FAILCLOSED_AND_DISPATCH_GUARDS",
    "R2_SCRATCH_BUDGET_EARLY_EXIT_AND_SH256_CONTRACT",
    "R3_LIVE_CPP20_256T_ASAN_UBSAN_GU_TO_DOWN_PER32_ORACLE",
    "R4_LIVE_GFX1030_ISA_VGPR64_CFG_HARD_GATES",
    "R5_ADVERSARIAL_17_MUTANT_KILL_MATRIX",
)

CCT_SPEC_TABLE: Tuple[Tuple[str, Tuple[str, ...], str, str], ...] = (
    (
        "W01_R1_4MODE_ENV_AND_DISPATCH",
        ("R1_4MODE_ENV_FAILCLOSED_AND_DISPATCH_GUARDS",),
        "BuildMode=all4 x EnvVal=10coords x Launcher=imma_launch_moe_dedup_r16",
        "0 pp imbalance; 0 MUSA leak; MUSA HERD_MUSA_MOE_PER32_H intact; 10-coord live g++ env probe exact; inline_route->Per32->return before quant_h512; scratch>=128KiB; no rcpf/Down mem-clobber",
    ),
    (
        "W02_R2_SCRATCH_EARLY_EXIT_SH256",
        (
            "R1_4MODE_ENV_FAILCLOSED_AND_DISPATCH_GUARDS",
            "R2_SCRATCH_BUDGET_EARLY_EXIT_AND_SH256_CONTRACT",
        ),
        "tot_h={144,205} x Kernel={GU_PER32_R16,DOWN_PER32_R16} x sh_n_ff={256,512}",
        "tot_h=144 -> 73728+9216+9216=92160<=131072 (16B aligned, 0 overlap); tot_h=205 rejected; !is_sh a>=rr & d_ids[a]<0 before ids/barrier; HERD_GLOBAL_PTR + Tag1/2/4 + b32_eff/k128_cur",
    ),
    (
        "W03_R3_LIVE_R9_SUBR4_SP1_ST1_PARITY_HIGHDYN",
        (
            "R1_4MODE_ENV_FAILCLOSED_AND_DISPATCH_GUARDS",
            "R2_SCRATCH_BUDGET_EARLY_EXIT_AND_SH256_CONTRACT",
            "R3_LIVE_CPP20_256T_ASAN_UBSAN_GU_TO_DOWN_PER32_ORACLE",
        ),
        "rows=9 x SUB_R=4 x Layout=SP1_ST1 x Shared=true(512) x parity_even+high_dyn_range",
        "neg1 barrier==0 & sentinel untouched; GU h_u32/h_sc/h_bi 0-ULP; Down 0-ULP vs 4-lane ref & >5x tighter than 512-dim single scale on dynamic-range witness",
    ),
    (
        "W04_R3_LIVE_R9_SUBR4_SP0_ST0_SH256_POISON_R0_OOB",
        (
            "R1_4MODE_ENV_FAILCLOSED_AND_DISPATCH_GUARDS",
            "R2_SCRATCH_BUDGET_EARLY_EXIT_AND_SH256_CONTRACT",
            "R3_LIVE_CPP20_256T_ASAN_UBSAN_GU_TO_DOWN_PER32_ORACLE",
        ),
        "rows=9 x SUB_R=4 x Layout=SP0_ST0 x Shared=true(256) x hi256_NaN_0xdeadbeef + r0=12>=n=9 tight x_u32",
        "sh_half=1 r0=12>=n=9 exits with 0 OOB; b32_eff & k128_cur=2 never touch hi256 poison; shared+routed 0-ULP; neg1 barrier==0",
    ),
    (
        "W05_R3_LIVE_R16_SUBR2_SP1_ST0_CNT16_SAMETOK_ZEROGRP",
        (
            "R1_4MODE_ENV_FAILCLOSED_AND_DISPATCH_GUARDS",
            "R2_SCRATCH_BUDGET_EARLY_EXIT_AND_SH256_CONTRACT",
            "R3_LIVE_CPP20_256T_ASAN_UBSAN_GU_TO_DOWN_PER32_ORACLE",
        ),
        "rows=16 x SUB_R=2 x Layout=SP1_ST0 x Shared=true(256) x cnt=16+same_tok_dup+zero_grp0+clamp=0",
        "cnt=16 crosses dst_lo/dst_hi (8 loops); same-token dup (!first_in_tok) 0-ULP; zero grp0 -> 0x80808080/+0.0f/0; neg1 barrier==0",
    ),
    (
        "W06_R3_LIVE_R11_SUBR4_SP0_ST1_CNT11_MSUB3_MSUB1_MSUB2",
        (
            "R1_4MODE_ENV_FAILCLOSED_AND_DISPATCH_GUARDS",
            "R2_SCRATCH_BUDGET_EARLY_EXIT_AND_SH256_CONTRACT",
            "R3_LIVE_CPP20_256T_ASAN_UBSAN_GU_TO_DOWN_PER32_ORACLE",
        ),
        "rows=11 x SUB_R=4 x Layout=SP0_ST1 x Shared=true(512) x cnt={11(m_sub=3),5(m_sub=1),6(m_sub=2)}+neg1",
        "SUB_R=4 exercises Tag4(m=4,m=3), Tag2(m=2), Tag1(m=1) & dst_lo/dst_hi split with 0-ULP & 0 UBSan/ASan errors",
    ),
    (
        "W07_R3_LIVE_R16_SUBR4_SP1_ST1_ALL_NEG1_DEGEN",
        (
            "R1_4MODE_ENV_FAILCLOSED_AND_DISPATCH_GUARDS",
            "R2_SCRATCH_BUDGET_EARLY_EXIT_AND_SH256_CONTRACT",
            "R3_LIVE_CPP20_256T_ASAN_UBSAN_GU_TO_DOWN_PER32_ORACLE",
        ),
        "rows=16 x SUB_R=4 x Layout=SP1_ST1 x Shared=true(512) x all_neg1 + null_slots",
        "all 128 routed CTAs exit with barrier==0, 0 writes & 0 null deref; shared CTAs 0-ULP exact",
    ),
    (
        "W08_R3_LIVE_R12_SUBR4_NOSH_OOB_A_EQ_RR",
        (
            "R1_4MODE_ENV_FAILCLOSED_AND_DISPATCH_GUARDS",
            "R2_SCRATCH_BUDGET_EARLY_EXIT_AND_SH256_CONTRACT",
            "R3_LIVE_CPP20_256T_ASAN_UBSAN_GU_TO_DOWN_PER32_ORACLE",
        ),
        "rows=12 x SUB_R=4 x Layout=SP1_ST1 x Shared=false x oob_a_eq_rr + tight_d_ids[96]",
        "CTA at a==rr exits before d_ids[a] read & before barrier (barrier==0, 0 ASan OOB)",
    ),
    (
        "W09_R4_LIVE_GFX1030_ISA_VGPR64_CFG",
        (
            "R1_4MODE_ENV_FAILCLOSED_AND_DISPATCH_GUARDS",
            "R4_LIVE_GFX1030_ISA_VGPR64_CFG_HARD_GATES",
        ),
        "arch=gfx1030 x {GU_PER32_R16,DOWN_PER32_R16} x HAS_SHARED={0,1} x SUB_R={2,4}",
        "vgpr<=64, spill=0, priv=0, flat=0, lds<=4608(Down<=3200), v_rcp<=v_div_fixup, entry 0-bar/0-lds CFG->s_endpgm",
    ),
    (
        "W10_R5_ADVERSARIAL_17_MUTANT_MATRIX",
        ORDERED_REQS,
        "clean_golden + 17 single-fault mutants (static + live g++ env + live 256T ASan+UBSan)",
        "0 FP on clean golden, 17/17 mutants killed with exact root-cause rule IDs",
    ),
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
    },
    "MUSA_DEVICE": {
        "__MUSA_BUILD__": 1,
        "__MUSA_ARCH__": 210,
    },
    "MUSA_CXX_HOST": {
        "__MUSA_BUILD__": 1,
    },
}


@dataclass(frozen=True)
class Finding:
    rule_id: str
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
    v_rcp_f32: int
    v_div_fixup_f32: int
    early_exit_zero_bar_zero_lds: bool
    early_exit_has_load_branch: bool
    early_exit_path_len: int


_ISA_CACHE: Optional[Tuple[Dict[str, KernelIsaStats], Optional[str]]] = None


# ---------------------------------------------------------------------------
# Comment/String Stripping & Exact 4-Mode C++ Preprocessor
# ---------------------------------------------------------------------------
def strip_comments(src: str) -> str:
    out: List[str] = []
    i = 0
    n = len(src)
    while i < n:
        c = src[i]
        if c == '"' or c == "'":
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


def _eval_pp_expr(expr: str, defs: Dict[str, int]) -> bool:
    s = re.sub(r"//.*", "", expr)
    s = re.sub(r"/\*.*?\*/", "", s).strip()
    s = re.sub(r"\bdefined\s*\(\s*([A-Za-z_]\w*)\s*\)", lambda m: "1" if m.group(1) in defs else "0", s)
    s = re.sub(r"\bdefined\s+([A-Za-z_]\w*)\b", lambda m: "1" if m.group(1) in defs else "0", s)
    s = re.sub(r"\b([A-Za-z_]\w*)\b", lambda m: str(defs.get(m.group(1), 0)), s)
    s = s.replace("&&", " and ").replace("||", " or ")
    s = re.sub(r"!(?!=)", " not ", s)
    try:
        return bool(eval(s, {"__builtins__": {}}, {}))
    except Exception:
        return False


def preprocess_mode(src: str, defs: Dict[str, int]) -> Tuple[str, int]:
    out: List[str] = []
    stack: List[Tuple[bool, bool, bool]] = []
    imbalance = 0
    for line in src.splitlines(keepends=True):
        st = line.lstrip()
        if st.startswith("#"):
            m = re.match(r"#\s*(ifdef|ifndef|if|elif|else|endif)\b(.*)", st)
            if m:
                kw, rest = m.group(1), m.group(2)
                if kw in ("ifdef", "ifndef", "if"):
                    parent = stack[-1][1] if stack else True
                    if kw == "ifdef":
                        sym = rest.strip().split()[0] if rest.strip() else ""
                        cond = sym in defs
                    elif kw == "ifndef":
                        sym = rest.strip().split()[0] if rest.strip() else ""
                        cond = sym not in defs
                    else:
                        cond = _eval_pp_expr(rest, defs)
                    cur = parent and cond
                    stack.append((parent, cur, cur))
                    out.append("\n")
                    continue
                if kw == "elif":
                    if not stack:
                        imbalance += 1
                    else:
                        parent, _, taken = stack[-1]
                        cond = _eval_pp_expr(rest, defs) if (parent and not taken) else False
                        cur = parent and (not taken) and cond
                        stack[-1] = (parent, cur, taken or cur)
                    out.append("\n")
                    continue
                if kw == "else":
                    if not stack:
                        imbalance += 1
                    else:
                        parent, _, taken = stack[-1]
                        cur = parent and (not taken)
                        stack[-1] = (parent, cur, True)
                    out.append("\n")
                    continue
                if kw == "endif":
                    if not stack:
                        imbalance += 1
                    else:
                        stack.pop()
                    out.append("\n")
                    continue
        out.append(line if (not stack or stack[-1][1]) else "\n")
    imbalance += len(stack)
    return "".join(out), imbalance


def _find_matching_delim(src: str, open_idx: int, open_ch: str, close_ch: str) -> int:
    depth = 0
    i = open_idx
    n = len(src)
    while i < n:
        c = src[i]
        if c == '"' or c == "'":
            q = c
            i += 1
            while i < n:
                if src[i] == "\\" and i + 1 < n:
                    i += 2
                    continue
                if src[i] == q:
                    i += 1
                    break
                i += 1
            continue
        if c == "/" and i + 1 < n and src[i + 1] == "/":
            nl = src.find("\n", i)
            i = n if nl < 0 else nl + 1
            continue
        if c == "/" and i + 1 < n and src[i + 1] == "*":
            end = src.find("*/", i + 2)
            i = n if end < 0 else end + 2
            continue
        if c == open_ch:
            depth += 1
        elif c == close_ch:
            depth -= 1
            if depth == 0:
                return i
        i += 1
    return -1


def extract_function_block(src: str, fn_name: str, include_template: bool = True) -> Optional[str]:
    pat = re.compile(rf"\b{re.escape(fn_name)}\s*\(")
    for m in pat.finditer(src):
        pre = src[max(0, m.start() - 40) : m.start()]
        if re.search(r"(?:\.|->|=|,|return|\()\s*$", pre):
            continue
        p_close = _find_matching_delim(src, m.end() - 1, "(", ")")
        if p_close < 0:
            continue
        j = p_close + 1
        while j < len(src) and src[j] in " \t\r\n":
            j += 1
        if src[j:].startswith("noexcept"):
            j += len("noexcept")
            while j < len(src) and src[j] in " \t\r\n":
                j += 1
        if j >= len(src) or src[j] != "{":
            continue
        b_close = _find_matching_delim(src, j, "{", "}")
        if b_close < 0:
            continue
        ls = src.rfind("\n", 0, m.start()) + 1
        start = ls
        lines_before = src[:ls].splitlines(keepends=True)
        k = len(lines_before) - 1
        while k >= 0:
            s = lines_before[k].strip()
            if not s or s.startswith("//") or s.startswith("#"):
                break
            if include_template and (
                s.startswith("template")
                or "__global__" in s
                or "__device__" in s
                or "__launch_bounds__" in s
                or s.startswith("static")
                or s.startswith("inline")
            ):
                start -= len(lines_before[k])
                k -= 1
                if s.startswith("template"):
                    break
            else:
                break
        return src[start : b_close + 1]
    return None


def _sub_once(text: str, pattern: str, repl: str) -> str:
    new_txt, cnt = re.subn(pattern, repl, text, count=1, flags=re.S)
    if cnt != 1:
        raise AssertionError(f"Mutant injection failed (cnt={cnt}) for pattern: {pattern!r}")
    return new_txt


# ---------------------------------------------------------------------------
# R1 & R2 Static + Live Env + Live Scratch Audits
# ---------------------------------------------------------------------------
def audit_r1_r2_static(raw_src: str) -> List[Finding]:
    findings: List[Finding] = []
    pp: Dict[str, str] = {}
    for mode, defs in BUILD_MODES.items():
        txt, imb = preprocess_mode(raw_src, defs)
        if imb != 0:
            findings.append(Finding("R1_PP_UNBALANCED", f"{mode}: #if/#endif imbalance={imb}"))
        pp[mode] = txt

    # MUSA strict isolation: zero HIP-only kernels or env var, legacy HERD_MUSA_MOE_PER32_H intact
    musa_forbidden = (ENV_VAR, GU_PER32_R16_KERNEL, DOWN_PER32_R16_KERNEL)
    for mode in ("MUSA_DEVICE", "MUSA_CXX_HOST"):
        txt_nc = strip_comments(pp[mode])
        for sym in musa_forbidden:
            if sym in txt_nc:
                findings.append(Finding("R1_MUSA_LEAK", f"[{mode}] leaked HIP-only symbol `{sym}`"))
        env_musa_blk = extract_function_block(pp[mode], ENV_FN, include_template=False)
        if env_musa_blk:
            emc = strip_comments(env_musa_blk)
            if "getenv" in emc or ENV_VAR in emc or "return true" in emc:
                findings.append(Finding("R1_MUSA_LEAK", f"[{mode}] `{ENV_FN}` active in MUSA build"))
        if "HERD_MUSA_MOE_PER32_H" not in txt_nc:
            findings.append(Finding("R1_MUSA_LEGACY_BROKEN", f"[{mode}] lost legacy HERD_MUSA_MOE_PER32_H"))

    hip_host = pp["HIP_CXX_HOST"]
    hip_dev = pp["HIP_DEVICE"]

    if not extract_function_block(hip_host, ENV_FN, include_template=False):
        findings.append(Finding("R1_ENV_FN_MISSING", f"HIP_CXX_HOST missing `{ENV_FN}`"))

    # Verify imma_moe_h_preq_scratch capacity >= 128 KiB (131,072 B)
    scratch_fn = extract_function_block(hip_host, "imma_moe_h_preq_scratch", include_template=False)
    if scratch_fn:
        sc_nc = strip_comments(scratch_fn)
        has_128k_alloc = bool(
            re.search(r"(?:size_t\s*\(\s*128\s*\)|128u?)\s*<<\s*10|\b131072u?\b", sc_nc)
        )
        if not has_128k_alloc:
            findings.append(Finding("R2_SCRATCH_ALLOC_UNDER_128K", "imma_moe_h_preq_scratch allocation < 128 KiB"))

    # Launcher R16 dispatch guards (supports both inline and 1-hop try_launch helper)
    launcher_blk = extract_function_block(hip_host, LAUNCHER_R16, include_template=False)
    if not launcher_blk:
        findings.append(Finding("R1_LAUNCHER_MISSING", f"HIP_CXX_HOST missing `{LAUNCHER_R16}`"))
    else:
        lc = strip_comments(launcher_blk)
        helper_blocks: List[str] = []
        for hm in re.finditer(r"\b(imma_(?:try_)?launch_moe_dedup_per32_r16\w*)\s*\(", lc):
            hb = extract_function_block(hip_host, hm.group(1), include_template=False)
            if hb:
                helper_blocks.append(strip_comments(hb))
        combined_dispatch = lc + "\n" + "\n".join(helper_blocks)

        pos_route = lc.find("imma_u4_route_top8_batch_kernel")
        pos_q = lc.find("imma_u4_quant_h512_batch_kernel")
        pos_old_gu = lc.find("imma_u4_moe_decode_gu_sk2_dedup_subr2_r16_256_kernel")
        # Locate Per32 R16 entry point inside launcher_blk
        m_p32_entry = re.search(
            rf"\b(?:{re.escape(ENV_FN)}|imma_(?:try_)?launch_moe_dedup_per32_r16\w*|{re.escape(GU_PER32_R16_KERNEL)})\b",
            lc,
        )
        pos_p32 = m_p32_entry.start() if m_p32_entry else -1

        if ENV_FN not in combined_dispatch:
            findings.append(Finding("R1_DISPATCH_NO_ENV_GATE", f"{LAUNCHER_R16} never checks `{ENV_FN}()`"))
        if pos_q < 0:
            findings.append(Finding("R1_DISPATCH_NO_FALLBACK", f"{LAUNCHER_R16} lost quant_h512 fallback path"))
        if pos_p32 >= 0 and pos_route >= 0 and pos_p32 < pos_route:
            findings.append(
                Finding("R1_DISPATCH_BEFORE_INLINE_ROUTE", f"Per32 R16 dispatch occurs before inline Top-8 routing!")
            )
        if pos_p32 >= 0 and pos_q >= 0 and pos_p32 > pos_q:
            findings.append(Finding("R1_DISPATCH_ORDER_BAD", f"Per32 R16 dispatch appears after quant_h512"))
        if pos_p32 >= 0 and pos_old_gu >= 0 and pos_p32 > pos_old_gu:
            findings.append(Finding("R1_DISPATCH_ORDER_BAD", f"Per32 R16 dispatch appears after legacy subr2 GU"))

        has_gu = GU_PER32_R16_KERNEL in combined_dispatch
        has_dn = DOWN_PER32_R16_KERNEL in combined_dispatch
        if not (has_gu and has_dn):
            findings.append(
                Finding(
                    "R1_DISPATCH_MISSING_PER32_KERNELS",
                    f"{LAUNCHER_R16} missing Per32 R16 kernel launches (gu={has_gu}, dn={has_dn})",
                )
            )
        elif pos_p32 >= 0 and pos_q >= 0:
            seg = lc[pos_p32:pos_q]
            if not re.search(r"\breturn\s*;", seg):
                findings.append(
                    Finding(
                        "R1_DISPATCH_MISSING_RETURN_BEFORE_QUANT",
                        f"{LAUNCHER_R16} falls through from Per32 R16 into quant_h512 without `return;`",
                    )
                )

        if not re.search(
            r"(?:u32_b\s*\+\s*sc_b\s*\+\s*bi_b|need_b|total_b|p32_b)\s*(?:<=|>)\s*(?:\(?\s*(?:size_t\s*\(\s*128\s*\)|128u?)\s*<<\s*10\s*\)?|131072u?)",
            combined_dispatch,
        ):
            findings.append(
                Finding(
                    "R2_DISPATCH_MISSING_128K_BOUND",
                    f"{LAUNCHER_R16} missing explicit 128 KiB scratch bound check for u32_b + sc_b + bi_b",
                )
            )
        if not ("256" in combined_dispatch and "512" in combined_dispatch and "sh_n_ff" in combined_dispatch):
            findings.append(
                Finding("R2_DISPATCH_MISSING_SH_NFF_CHECK", f"{LAUNCHER_R16} missing sh_n_ff in {{256,512}} guard")
            )
        if "imma_moe_h_preq_scratch" not in combined_dispatch:
            findings.append(
                Finding("R2_DISPATCH_MISSING_SCRATCH_ALLOC", f"{LAUNCHER_R16} does not use imma_moe_h_preq_scratch")
            )
        if not re.search(
            r"(?:run_sh_gu\s*==\s*append_sh|append_sh\s*==\s*run_sh_gu|append_sh\s*!=\s*run_sh_gu|run_sh_gu\s*!=\s*append_sh)",
            combined_dispatch,
        ):
            findings.append(
                Finding(
                    "R1_DISPATCH_MISSING_SHARED_SYNC_GUARD",
                    f"{LAUNCHER_R16} missing `run_sh_gu == append_sh` guard (mismatched shared GU/Down corrupts sh_h/sh_out)",
                )
            )

    # Audit Per32 GU R16 & Down R16 kernel contracts (include dp_u4_per32_exact if called)
    dp_p32_blk = extract_function_block(hip_dev, "dp_u4_per32_exact", include_template=True)
    dp_p32_nc = strip_comments(dp_p32_blk) if dp_p32_blk else ""

    for kname, is_gu in ((GU_PER32_R16_KERNEL, True), (DOWN_PER32_R16_KERNEL, False)):
        kblk = extract_function_block(hip_dev, kname, include_template=True)
        if not kblk:
            findings.append(Finding("R1_KERNEL_MISSING", f"HIP_DEVICE missing `{kname}`"))
            continue
        kc = strip_comments(kblk)
        k_audit = kc if is_gu else (kc + ("\n" + dp_p32_nc if "dp_u4_per32_exact" in kc else ""))

        if "__builtin_amdgcn_rcpf" in k_audit or "rcpf_fast" in k_audit or "__frcp_rn" in k_audit:
            findings.append(Finding("R1_FORBIDDEN_RCPF", f"{kname} contains forbidden approximate rcp"))
        if not is_gu and re.search(r'asm\s+volatile\s*\(\s*""\s*:\s*:\s*:\s*"memory"\s*\)', k_audit):
            findings.append(
                Finding("R1_DOWN_FORBIDDEN_MEM_CLOBBER", f"{kname} (or dp_u4_per32_exact) retains MUSA memory clobber")
            )
        if "__launch_bounds__" not in kc:
            findings.append(Finding("R2_MISSING_LAUNCH_BOUNDS", f"{kname} missing __launch_bounds__"))

        # Wave R15-B early-exit ordering: !is_sh { a>=rr; HERD_AS_GLOBAL(...d_ids)[a] < 0; } BEFORE ids fill & barrier
        pos_sync = kc.find("__syncthreads()")
        ids_pat = re.search(r"\b(?:sm|sh_u)\.ids\s*\[", kc)
        pos_ids = ids_pat.start() if ids_pat else -1
        cutoff = min(p for p in (pos_sync, pos_ids) if p >= 0) if (pos_sync >= 0 or pos_ids >= 0) else len(kc)
        pre_bar = kc[:cutoff]
        if not re.search(r"if\s*\(\s*!is_sh\s*\)", pre_bar):
            findings.append(Finding("R2_EARLY_EXIT_NOT_GUARDED_BY_NOT_IS_SH", f"{kname} early exit not under `if (!is_sh)`"))
        if not re.search(r"if\s*\(\s*a\s*>=\s*rr\s*\)\s*return\s*;", pre_bar):
            findings.append(Finding("R2_EARLY_EXIT_MISSING_A_GE_RR", f"{kname} missing `if (a >= rr) return;` before ids/barrier"))
        if not re.search(r"HERD_AS_GLOBAL\s*\(\s*const\s+int32_t\s*,\s*d_ids\s*\)\s*\[\s*a\s*\]", pre_bar):
            findings.append(Finding("R2_EARLY_EXIT_MISSING_SCALAR_DIDS", f"{kname} missing scalar HERD_AS_GLOBAL d_ids[a] before ids/barrier"))
        if not re.search(r"if\s*\(\s*(?:eid|d_ids\s*\[\s*a\s*\]|HERD_AS_GLOBAL[^)]+\)\s*\[\s*a\s*\])\s*<\s*0\s*\)\s*return\s*;", pre_bar):
            findings.append(Finding("R2_EARLY_EXIT_MISSING_EID_LT_0", f"{kname} missing `eid < 0` return before ids/barrier"))

        if "HERD_GLOBAL_PTR" not in kc or "HERD_MOE_R16_SEL_REF" not in kc:
            findings.append(Finding("R2_MISSING_GLOBAL_PTR_OR_SEL_REF", f"{kname} missing HERD_GLOBAL_PTR / HERD_MOE_R16_SEL_REF"))

        if is_gu:
            if not re.search(r"sh_n_ff\s*==\s*256[^;?]*\?\s*\(?\s*b32\s*(?:&\s*7|%\s*8)\s*\)?\s*:\s*b32", kc):
                findings.append(Finding("R2_GU_MISSING_B32_EFF", f"{kname} missing `sh_n_ff == 256` -> `(b32 & 7)` masking"))
            if not re.search(r"(?:32768u?|\(?\s*32u?\s*<<\s*10\s*\)?)\s*-\s*\(\s*\w+\s*<<\s*3\s*\)", kc):
                findings.append(Finding("R2_GU_MISSING_HBI_FORMULA", f"{kname} missing `32768u - (hsu_g << 3)` bias formula"))
        else:
            for tag in ("Tag1", "Tag2", "Tag4"):
                if tag not in kc:
                    findings.append(Finding("R2_DOWN_MISSING_BRANCHLESS_TAGS", f"{kname} missing Wave R13-B `{tag}` specialization"))
            if not re.search(r"sh_n_ff\s*(?:>>\s*7|/\s*128|==\s*256\s*\?\s*2\s*:\s*4)", kc):
                findings.append(Finding("R2_DOWN_MISSING_SH256_K128", f"{kname} missing `sh_n_ff >> 7` k128 bound"))
            if not re.search(r"(?:lane_k4|k4\w*)\s*==\s*0", k_audit):
                findings.append(Finding("R2_DOWN_MISSING_LANE_K4_GUARD", f"{kname} missing `lane_k4 == 0` guard for s_hbi"))

    return findings


def run_live_env_probe(raw_src: str) -> List[Finding]:
    """Compile extracted env parser/getter with g++ -std=c++20 and probe 10 Algorithm G coordinates."""
    hip_host, imb = preprocess_mode(raw_src, BUILD_MODES["HIP_CXX_HOST"])
    if imb != 0:
        return [Finding("R1_ENV_PP_FAIL", f"HIP_CXX_HOST imbalance={imb}")]
    fn_en = extract_function_block(hip_host, ENV_FN, include_template=False)
    if not fn_en:
        return [Finding("R1_ENV_FN_MISSING", f"Cannot extract `{ENV_FN}`")]
    fn_parse = extract_function_block(hip_host, ENV_PARSE_FN, include_template=False) or ""

    cpp = f"""
#include <cstdio>
#include <cstdlib>
#include <cstring>
{fn_parse}
{fn_en}
int main() {{
    std::printf("%d\\n", {ENV_FN}() ? 1 : 0);
    return 0;
}}
"""
    findings: List[Finding] = []
    with tempfile.TemporaryDirectory(prefix="qa_r16b_env_") as td:
        src_p = Path(td) / "probe.cpp"
        bin_p = Path(td) / "probe"
        src_p.write_text(cpp)
        cp = subprocess.run(
            ["g++", "-std=c++20", "-O2", str(src_p), "-o", str(bin_p)],
            capture_output=True,
            text=True,
            timeout=30,
        )
        if cp.returncode != 0:
            return [Finding("R1_ENV_COMPILE_FAIL", f"g++ failed: {cp.stderr[-600:]}")]

        coords: Sequence[Tuple[Optional[str], Optional[int]]] = (
            (None, 0),
            ("", 0),
            ("1", 1),
            ("0", 0),
            ("2", None),
            ("-1", None),
            ("01", None),
            ("1 ", None),
            ("true", None),
            ("abc", None),
        )
        for val, exp in coords:
            env = os.environ.copy()
            if val is None:
                env.pop(ENV_VAR, None)
            else:
                env[ENV_VAR] = val
            p = subprocess.run([str(bin_p)], env=env, capture_output=True, text=True, timeout=10)
            if exp is not None:
                if p.returncode != 0 or p.stdout.strip() != str(exp):
                    findings.append(
                        Finding(
                            "R1_ENV_VALID_MISMATCH",
                            f"val={val!r}: rc={p.returncode}, stdout={p.stdout.strip()!r}, expected={exp}",
                        )
                    )
            else:
                aborted = (p.returncode == -signal.SIGABRT) or (p.returncode == 128 + signal.SIGABRT) or (p.returncode < 0)
                if not aborted:
                    findings.append(
                        Finding(
                            "R1_ENV_INVALID_NO_ABORT",
                            f"val={val!r}: expected SIGABRT, got rc={p.returncode}, stdout={p.stdout.strip()!r}",
                        )
                    )
                elif ENV_VAR not in p.stderr:
                    findings.append(
                        Finding(
                            "R1_ENV_ABORT_MISSING_VARNAME",
                            f"val={val!r}: stderr missing `{ENV_VAR}`: {p.stderr.strip()!r}",
                        )
                    )
    return findings


def verify_scratch_budget_math() -> List[Finding]:
    """Exact verification of 128 KiB scratch budget for R16 PER32_H (tot_h=144 fits; tot_h=205 rejected)."""
    def align16(x: int) -> int:
        return (x + 15) & ~15

    findings: List[Finding] = []
    cap = 128 << 10
    tot_h = 144
    u32_b = align16(tot_h * 128 * 4)
    sc_b = align16(tot_h * 16 * 4)
    bi_b = align16(tot_h * 16 * 4)
    if (u32_b, sc_b, bi_b, u32_b + sc_b + bi_b) != (73728, 9216, 9216, 92160):
        findings.append(Finding("R2_SCRATCH_MATH_MISMATCH", f"got {(u32_b, sc_b, bi_b)}"))
    if u32_b + sc_b + bi_b > cap:
        findings.append(Finding("R2_SCRATCH_EXCEEDS_128K", f"{u32_b + sc_b + bi_b} > {cap}"))
    if any((x & 15) != 0 for x in (u32_b, sc_b, bi_b)):
        findings.append(Finding("R2_SCRATCH_UNALIGNED", "not 16B aligned"))
    ov = align16(205 * 128 * 4) + align16(205 * 16 * 4) + align16(205 * 16 * 4)
    if ov <= cap:
        findings.append(Finding("R2_SCRATCH_OVERFLOW_BOUND_BAD", f"tot_h=205={ov} <= {cap}"))
    return findings


# ---------------------------------------------------------------------------
# R4 Live hipcc gfx1030 ISA + Early-Exit CFG Audit
# ---------------------------------------------------------------------------
def _analyze_early_exit_cfg(body: str) -> Tuple[bool, bool, int]:
    lines = body.splitlines()
    blocks: Dict[str, List[str]] = {"__ENTRY__": []}
    order: List[str] = ["__ENTRY__"]
    cur = "__ENTRY__"
    for raw in lines:
        s = raw.split(";")[0].strip()
        if not s:
            continue
        m_lbl = re.match(r"^(\.[A-Za-z0-9_$.]+):$", s)
        if m_lbl:
            cur = m_lbl.group(1)
            if cur not in blocks:
                blocks[cur] = []
                order.append(cur)
            continue
        if s.startswith("."):
            continue
        blocks[cur].append(s)

    succs: Dict[str, List[str]] = {}
    for idx, lbl in enumerate(order):
        out: List[str] = []
        fallthrough = True
        for ins in blocks[lbl]:
            if re.match(r"^s_endpgm\b", ins):
                fallthrough = False
                break
            m_br = re.match(r"^s_branch\s+(\.[A-Za-z0-9_$.]+)", ins)
            if m_br:
                out.append(m_br.group(1))
                fallthrough = False
                break
            m_cbr = re.match(r"^s_cbranch\w*\s+(\.[A-Za-z0-9_$.]+)", ins)
            if m_cbr:
                out.append(m_cbr.group(1))
        if fallthrough and idx + 1 < len(order):
            out.append(order[idx + 1])
        succs[lbl] = out

    def is_clean(lbl: str) -> bool:
        for ins in blocks[lbl]:
            if re.match(r"^s_barrier\b", ins) or re.match(r"^ds_(?:write|read)\w*", ins):
                return False
        return True

    def has_endpgm(lbl: str) -> bool:
        return any(re.match(r"^s_endpgm\b", ins) for ins in blocks[lbl])

    def has_load(lbl: str) -> bool:
        return any(re.match(r"^(?:s_load|global_load|buffer_load)\w*", ins) for ins in blocks[lbl])

    def has_cbranch(lbl: str) -> bool:
        return any(re.match(r"^s_cbranch\w*", ins) for ins in blocks[lbl])

    if not is_clean("__ENTRY__"):
        return False, False, -1

    init = ("__ENTRY__", has_load("__ENTRY__"), has_cbranch("__ENTRY__"))
    q: deque[Tuple[str, bool, bool, int]] = deque([(init[0], init[1], init[2], 1)])
    visited: Set[Tuple[str, bool, bool]] = {init}
    best_any: Optional[Tuple[bool, bool, int]] = None
    while q:
        lbl, s_ld, s_br, dist = q.popleft()
        if has_endpgm(lbl):
            if s_ld and s_br:
                return True, True, dist
            if best_any is None:
                best_any = (True, False, dist)
            continue
        for nxt in succs.get(lbl, ()):
            if nxt not in blocks or not is_clean(nxt):
                continue
            nl = s_ld or has_load(nxt)
            nb = s_br or has_cbranch(nxt)
            key = (nxt, nl, nb)
            if key not in visited:
                visited.add(key)
                q.append((nxt, nl, nb, dist + 1))
    return best_any if best_any is not None else (False, False, -1)


def compile_and_parse_gfx1030_isa(src_path: Path = SRC_U4_EXP) -> Tuple[Dict[str, KernelIsaStats], Optional[str]]:
    global _ISA_CACHE
    if src_path == SRC_U4_EXP and _ISA_CACHE is not None:
        return _ISA_CACHE

    hipcc = Path("/opt/rocm/bin/hipcc")
    if not hipcc.exists():
        found = shutil.which("hipcc")
        if not found:
            return {}, "hipcc not found"
        hipcc = Path(found)

    with tempfile.TemporaryDirectory(prefix="qa_r16b_isa_") as td:
        asm_out = Path(td) / "imma_u4_experts.s"
        cmd = [
            str(hipcc), "-O3", "-std=c++20", "--offload-arch=gfx1030",
            "-DSTRATA_USE_HIP", "-D__HIP_PLATFORM_AMD__",
            f"-I{HIP_COMPAT}",
            f"-I{GM_SRC}",
            f"-I{REPO_ROOT / 'features' / 'grouped-moe' / 'include'}",
            f"-I{REPO_ROOT / 'third_party' / 'upstream' / 'engine' / 'include'}",
            "-S", "--cuda-device-only", str(src_path), "-o", str(asm_out),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
        if proc.returncode != 0:
            return {}, f"hipcc failed (rc={proc.returncode}): {proc.stderr[-1000:]}"
        txt = asm_out.read_text()

    ym = re.search(r"amdhsa\.kernels:\s*\n(.*?)\namdhsa\.target:", txt, re.S)
    if not ym:
        return {}, "amdhsa.kernels metadata section not found"

    meta: Dict[str, Dict[str, int]] = {}
    for blk in re.split(r"\n\s*-\s+\.", "\n" + ym.group(1))[1:]:
        blk = "." + blk
        nm_m = re.search(r"\.name:\s+(\S+)", blk)
        if not nm_m:
            continue
        nm = nm_m.group(1)
        if not any(k in nm for k in (GU_PER32_R16_KERNEL, DOWN_PER32_R16_KERNEL)):
            continue

        def _g(k: str) -> int:
            mm = re.search(rf"\.{k}:\s+(\d+)", blk)
            return int(mm.group(1)) if mm else -1

        meta[nm] = {
            "vgpr": _g("vgpr_count"),
            "sgpr": _g("sgpr_count"),
            "vgpr_spill": _g("vgpr_spill_count"),
            "sgpr_spill": _g("sgpr_spill_count"),
            "priv": _g("private_segment_fixed_size"),
            "lds": _g("group_segment_fixed_size"),
        }

    stats: Dict[str, KernelIsaStats] = {}
    for nm, md in meta.items():
        m = re.search(rf"^{re.escape(nm)}:\s*; @{re.escape(nm)}\n(.*?)(?=\n\.Lfunc_end\d+:)", txt, re.M | re.S)
        body = m.group(1) if m else ""
        flat_all = len(re.findall(r"\bflat_(?:load|store)\w*", body))
        v_rcp = len(re.findall(r"\bv_rcp_f32\w*", body))
        v_div = len(re.findall(r"\bv_div_fixup_f32\w*", body))
        reaches_clean, has_ld_br, path_len = _analyze_early_exit_cfg(body)
        stats[nm] = KernelIsaStats(
            name=nm,
            vgpr=md["vgpr"],
            sgpr=md["sgpr"],
            vgpr_spill=md["vgpr_spill"],
            sgpr_spill=md["sgpr_spill"],
            priv=md["priv"],
            lds=md["lds"],
            flat_all=flat_all,
            v_rcp_f32=v_rcp,
            v_div_fixup_f32=v_div,
            early_exit_zero_bar_zero_lds=reaches_clean,
            early_exit_has_load_branch=has_ld_br,
            early_exit_path_len=path_len,
        )

    res = (stats, None)
    if src_path == SRC_U4_EXP:
        _ISA_CACHE = res
    return res


# ---------------------------------------------------------------------------
# R3 Live C++20 256-Thread ASan+UBSan GU->Down Per32 Full-Chain Oracle
# ---------------------------------------------------------------------------
def _extract_verbatim_r16b_kernels(raw_src: str) -> Tuple[str, Optional[str]]:
    hip_dev, imb = preprocess_mode(raw_src, BUILD_MODES["HIP_DEVICE"])
    if imb != 0:
        return "", f"HIP_DEVICE preprocess imbalance={imb}"

    optional_helpers = [
        "u4_reduce4_u32_smem128",
        "u4_reduce4_f32_smem128",
        "u4_reduce4_u32_pair_smem",
        "u4_pack4_u8",
        "u4_r16_pack_put",
        "u4_r16_pack_get16",
        "dp_u4_exact",
        "dp_u4_per32_exact",
    ]
    pieces: List[str] = []
    for nm in optional_helpers:
        blk = extract_function_block(hip_dev, nm, include_template=True)
        if blk:
            pieces.append(blk)

    for kname in (GU_PER32_R16_KERNEL, DOWN_PER32_R16_KERNEL):
        blk = extract_function_block(hip_dev, kname, include_template=True)
        if not blk:
            return "", f"Missing kernel `{kname}` in HIP_DEVICE"
        pieces.append(blk)

    code = "\n\n".join(pieces)
    code = re.sub(r"__launch_bounds__\s*\([^)]*\)", "", code)
    code = re.sub(r"\basm\s+volatile\s*\([^;]*\)\s*;", "((void)0);", code)
    code = re.sub(r"\b__global__\b", "", code)
    code = re.sub(r"\b__device__\b", "", code)
    code = re.sub(r"\b__forceinline__\b", "inline", code)
    code = re.sub(r"\b__restrict__\b", "", code)
    code = re.sub(r"\b__shared__\b", "static", code)
    return code, None


_CPP20_LIVE_PER32_HARNESS = r"""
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
#include <memory>
#include <random>
#include <thread>
#include <vector>

struct dim3 { unsigned int x = 0, y = 0, z = 0; };
struct uint4 { uint32_t x, y, z, w; };
struct float2 { float x, y; };
struct float4 { float x, y, z, w; };
static inline uint4 make_uint4(uint32_t x, uint32_t y, uint32_t z, uint32_t w) { return {x, y, z, w}; }
static inline float2 make_float2(float x, float y) { return {x, y}; }
static inline float4 make_float4(float x, float y, float z, float w) { return {x, y, z, w}; }

using std::min;
using std::max;

namespace herd { namespace musa_math {
static inline float sigmoidf_fast(float x) { return 1.0f / (1.0f + std::exp(-x)); }
}} // namespace herd::musa_math

#define HERD_KEEP_REG_1(a) ((void)(a))
#define HERD_KEEP_REG_2(a, b) ((void)(a), (void)(b))
#define HERD_KEEP_REG_4(a, b, c, d) ((void)(a), (void)(b), (void)(c), (void)(d))
#define HERD_GLOBAL_PTR(T) T*
#define HERD_AS_GLOBAL(T, ptr) (reinterpret_cast<T*>(ptr))
#define HERD_MOE_R16_SEL_REF(s) const auto& sel = (s)
#define __builtin_amdgcn_sched_barrier(mask) ((void)(mask))
#define __builtin_amdgcn_s_setprio(p) ((void)(p))

union U4Red128Smem {
    float f[128];
    uint32_t u[128];
    uint16_t u16[256];
};

static inline int __float2int_rn(float x) { return int(std::nearbyintf(x)); }

static inline uint32_t __dp4a(uint32_t a, uint32_t b, uint32_t c) {
    uint32_t acc = c;
    acc += (a & 0xFFu) * (b & 0xFFu);
    acc += ((a >> 8) & 0xFFu) * ((b >> 8) & 0xFFu);
    acc += ((a >> 16) & 0xFFu) * ((b >> 16) & 0xFFu);
    acc += ((a >> 24) & 0xFFu) * ((b >> 24) & 0xFFu);
    return acc;
}

struct CtaRuntime256 {
    static constexpr int kThreads = 256;
    static constexpr int kWaves = 8;
    dim3 g_blockIdx{};
    std::barrier<> cta_bar{kThreads};
    std::unique_ptr<std::barrier<>> wave_bar[kWaves];
    uint32_t shfl_u32[kThreads]{};
    int32_t shfl_i32[kThreads]{};
    float shfl_f32[kThreads]{};

    std::atomic<uint64_t> cta_barrier_calls{0};
    std::barrier<> start_bar{kThreads + 1};
    std::barrier<> done_bar{kThreads + 1};
    std::atomic<bool> stop{false};
    std::function<void()> cur_fn;
    std::vector<std::thread> workers;

    static thread_local int tls_tid;

    CtaRuntime256() {
        for (int w = 0; w < kWaves; ++w) wave_bar[w] = std::make_unique<std::barrier<>>(32);
        workers.reserve(kThreads);
        for (int t = 0; t < kThreads; ++t) {
            workers.emplace_back([this, t]() {
                tls_tid = t;
                for (;;) {
                    start_bar.arrive_and_wait();
                    if (stop.load(std::memory_order_acquire)) break;
                    cur_fn();
                    done_bar.arrive_and_wait();
                }
            });
        }
    }
    ~CtaRuntime256() {
        stop.store(true, std::memory_order_release);
        start_bar.arrive_and_wait();
        for (auto& w : workers) w.join();
    }
    uint64_t launch_cta(dim3 bidx, std::function<void()> fn) {
        g_blockIdx = bidx;
        cta_barrier_calls.store(0, std::memory_order_relaxed);
        cur_fn = std::move(fn);
        start_bar.arrive_and_wait();
        done_bar.arrive_and_wait();
        return cta_barrier_calls.load(std::memory_order_relaxed);
    }
};

thread_local int CtaRuntime256::tls_tid = 0;
static CtaRuntime256* g_rt = nullptr;

struct ThreadIdxProxy {
    struct X { operator int() const { return CtaRuntime256::tls_tid; } } x;
};
struct BlockIdxProxy {
    struct X { operator int() const { return int(g_rt->g_blockIdx.x); } } x;
    struct Y { operator int() const { return int(g_rt->g_blockIdx.y); } } y;
};
static ThreadIdxProxy threadIdx;
static BlockIdxProxy blockIdx;

static inline void __syncthreads() {
    if (CtaRuntime256::tls_tid == 0) g_rt->cta_barrier_calls.fetch_add(1, std::memory_order_relaxed);
    g_rt->cta_bar.arrive_and_wait();
}

template <typename T>
static inline T _shfl_impl(T* buf, T val, int src_lane, int width) {
    const int tid = CtaRuntime256::tls_tid;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int seg_base = (lane & ~(width - 1));
    const int clamped = seg_base + ((src_lane >= 0 && src_lane < width) ? src_lane : (lane & (width - 1)));
    buf[tid] = val;
    g_rt->wave_bar[wid]->arrive_and_wait();
    const T res = buf[(wid << 5) + clamped];
    g_rt->wave_bar[wid]->arrive_and_wait();
    return res;
}
static inline uint32_t __shfl_xor_sync(uint32_t, uint32_t v, int m, int w = 32) { return _shfl_impl(g_rt->shfl_u32, v, (CtaRuntime256::tls_tid & (w - 1)) ^ m, w); }
static inline int __shfl_xor_sync(uint32_t, int v, int m, int w = 32) { return _shfl_impl(g_rt->shfl_i32, v, (CtaRuntime256::tls_tid & (w - 1)) ^ m, w); }
static inline float __shfl_xor_sync(uint32_t, float v, int m, int w = 32) { return _shfl_impl(g_rt->shfl_f32, v, (CtaRuntime256::tls_tid & (w - 1)) ^ m, w); }
static inline uint32_t __shfl_down_sync(uint32_t, uint32_t v, unsigned d, int w = 32) { return _shfl_impl(g_rt->shfl_u32, v, (CtaRuntime256::tls_tid & (w - 1)) + int(d), w); }
static inline float __shfl_down_sync(uint32_t, float v, unsigned d, int w = 32) { return _shfl_impl(g_rt->shfl_f32, v, (CtaRuntime256::tls_tid & (w - 1)) + int(d), w); }
static inline uint32_t __shfl_sync(uint32_t, uint32_t v, int s, int w = 32) { return _shfl_impl(g_rt->shfl_u32, v, s, w); }
static inline float __shfl_sync(uint32_t, float v, int s, int w = 32) { return _shfl_impl(g_rt->shfl_f32, v, s, w); }
static inline uint32_t __shfl_xor(uint32_t v, int m, int w = 32) { return __shfl_xor_sync(0xffffffffu, v, m, w); }
static inline int __shfl_xor(int v, int m, int w = 32) { return __shfl_xor_sync(0xffffffffu, v, m, w); }
static inline float __shfl_xor(float v, int m, int w = 32) { return __shfl_xor_sync(0xffffffffu, v, m, w); }
static inline uint32_t __shfl_down(uint32_t v, unsigned d, int w = 32) { return __shfl_down_sync(0xffffffffu, v, d, w); }
static inline float __shfl_down(float v, unsigned d, int w = 32) { return __shfl_down_sync(0xffffffffu, v, d, w); }

// ---- Verbatim extracted Wave R16-B helpers & kernels ----
@@EXTRACTED_CODE@@

static void pack_u4_contig64(const std::vector<uint8_t>& w_u4_mat, int n_out, int n_in,
                             std::vector<uint4>& w_packed, std::vector<uint32_t>& w_sums) {
    const int k128 = n_in / 128;
    const int nb64 = n_out / 64;
    w_packed.assign(size_t(nb64) * size_t(k128) * 256u, make_uint4(0, 0, 0, 0));
    w_sums.assign(size_t(n_out), 0u);
    for (int r = 0; r < n_out; ++r) {
        uint32_t s = 0u;
        for (int k = 0; k < n_in; ++k) s += w_u4_mat[size_t(r) * n_in + k];
        w_sums[r] = s;
    }
    for (int b64 = 0; b64 < nb64; ++b64) {
        for (int kt = 0; kt < k128; ++kt) {
            for (int lane = 0; lane < 256; ++lane) {
                const int r64 = lane >> 2;
                const int k4 = lane & 3;
                const int row = b64 * 64 + r64;
                auto pack_word = [&](int off_u32) -> uint32_t {
                    uint32_t ww = 0u;
                    const int base_lo = (kt * 32 + k4 + off_u32) * 4;
                    const int base_hi = (kt * 32 + k4 + off_u32 + 4) * 4;
                    for (int b = 0; b < 4; ++b) {
                        const uint32_t lo = w_u4_mat[size_t(row) * n_in + base_lo + b] & 0xFu;
                        const uint32_t hi = w_u4_mat[size_t(row) * n_in + base_hi + b] & 0xFu;
                        ww |= ((lo | (hi << 4)) << (b * 8));
                    }
                    return ww;
                };
                w_packed[(size_t(b64) * k128 + kt) * 256u + lane] =
                    make_uint4(pack_word(0), pack_word(8), pack_word(16), pack_word(24));
            }
        }
    }
}

struct ExpertBlob {
    std::vector<uint8_t> raw;
    size_t gate_off = 0, up_off = 0, gu_sc_off = 0, gu_su_off = 0;
    size_t down_off = 0, d_sc_off = 0, d_su_off = 0;
    std::vector<uint8_t> gate_w, up_w, down_w;
    std::vector<float> gate_sc, up_sc, down_sc;
    std::vector<uint32_t> gate_su, up_su, down_su;
};

static ExpertBlob make_expert_blob(std::mt19937& rng, int n_ff, int n_embd,
                                   bool zero_group0 = false, bool high_dyn_range = false) {
    ExpertBlob eb;
    auto fill_w = [&](std::vector<uint8_t>& w, int rows, int cols) {
        w.resize(size_t(rows) * cols);
        for (size_t i = 0; i < w.size(); ++i) w[i] = uint8_t(rng() & 15u);
    };
    auto fill_sc = [&](std::vector<float>& sc, int rows) {
        sc.resize(rows);
        std::uniform_real_distribution<float> dist(-0.05f, 0.05f);
        for (int i = 0; i < rows; ++i) sc[i] = dist(rng);
    };
    fill_w(eb.gate_w, n_ff, n_embd);
    fill_w(eb.up_w, n_ff, n_embd);
    fill_w(eb.down_w, n_embd, n_ff);
    fill_sc(eb.gate_sc, n_ff);
    fill_sc(eb.up_sc, n_ff);
    fill_sc(eb.down_sc, n_embd);

    if (zero_group0) {
        for (int r = 0; r < 32; ++r) {
            for (int k = 0; k < n_embd; ++k) {
                eb.gate_w[size_t(r) * n_embd + k] = 8u;
                eb.up_w[size_t(r) * n_embd + k] = 8u;
            }
        }
    }
    if (high_dyn_range) {
        for (int r = 0; r < 32; ++r) {
            eb.gate_sc[r] = 0.25f;
            eb.up_sc[r] = 0.25f;
        }
        for (int r = 32; r < n_ff; ++r) {
            eb.gate_sc[r] = 0.002f;
            eb.up_sc[r] = 0.002f;
        }
        for (int r = 0; r < n_embd; ++r) {
            for (int k = 0; k < 32; ++k) eb.down_w[size_t(r) * n_ff + k] = 8u;
            eb.down_sc[r] = 0.08f;
        }
    }

    std::vector<uint4> gp, up, dp;
    pack_u4_contig64(eb.gate_w, n_ff, n_embd, gp, eb.gate_su);
    pack_u4_contig64(eb.up_w, n_ff, n_embd, up, eb.up_su);
    pack_u4_contig64(eb.down_w, n_embd, n_ff, dp, eb.down_su);

    auto align64 = [](size_t x) { return (x + 63u) & ~size_t(63u); };
    const size_t gu_w_b = gp.size() * sizeof(uint4);
    const size_t gu_sc_b = size_t(n_ff) * sizeof(float);
    const size_t gu_su_b = size_t(n_ff) * sizeof(uint32_t);
    const size_t d_w_b = dp.size() * sizeof(uint4);
    const size_t d_sc_b = size_t(n_embd) * sizeof(float);
    const size_t d_su_b = size_t(n_embd) * sizeof(uint32_t);

    const size_t g_sz = align64(gu_w_b) + align64(gu_sc_b) + align64(gu_su_b);
    const size_t d_sz = align64(d_w_b) + align64(d_sc_b) + align64(d_su_b);
    eb.gate_off = 0;
    eb.gu_sc_off = align64(gu_w_b);
    eb.gu_su_off = eb.gu_sc_off + align64(gu_sc_b);
    eb.up_off = g_sz;
    eb.down_off = 2u * g_sz;
    eb.d_sc_off = align64(d_w_b);
    eb.d_su_off = eb.d_sc_off + align64(d_sc_b);
    eb.raw.assign(2u * g_sz + d_sz, 0u);

    std::memcpy(eb.raw.data() + eb.gate_off, gp.data(), gu_w_b);
    std::memcpy(eb.raw.data() + eb.gate_off + eb.gu_sc_off, eb.gate_sc.data(), gu_sc_b);
    std::memcpy(eb.raw.data() + eb.gate_off + eb.gu_su_off, eb.gate_su.data(), gu_su_b);
    std::memcpy(eb.raw.data() + eb.up_off, up.data(), gu_w_b);
    std::memcpy(eb.raw.data() + eb.up_off + eb.gu_sc_off, eb.up_sc.data(), gu_sc_b);
    std::memcpy(eb.raw.data() + eb.up_off + eb.gu_su_off, eb.up_su.data(), gu_su_b);
    std::memcpy(eb.raw.data() + eb.down_off, dp.data(), d_w_b);
    std::memcpy(eb.raw.data() + eb.down_off + eb.d_sc_off, eb.down_sc.data(), d_sc_b);
    std::memcpy(eb.raw.data() + eb.down_off + eb.d_su_off, eb.down_su.data(), d_su_b);
    return eb;
}

static void golden_gu_per32_row(const ExpertBlob& eb, int n_ff, int n_embd,
                                const uint32_t* x_u32_row, float xsc, uint32_t xsu,
                                float clamp_lim, float gs_scale, float us_scale,
                                std::vector<float>& h_fp32,
                                uint32_t* h_u32_out, float* h_sc_out, int32_t* h_bi_out) {
    std::vector<uint8_t> xb(static_cast<size_t>(n_embd));
    for (int i = 0; i < n_embd / 4; ++i) {
        uint32_t w = x_u32_row[i];
        xb[i * 4 + 0] = uint8_t(w & 0xFFu);
        xb[i * 4 + 1] = uint8_t((w >> 8) & 0xFFu);
        xb[i * 4 + 2] = uint8_t((w >> 16) & 0xFFu);
        xb[i * 4 + 3] = uint8_t((w >> 24) & 0xFFu);
    }
    const uint32_t bias_k = uint32_t(n_embd) << 10;
    h_fp32.assign(static_cast<size_t>(n_ff), 0.0f);
    for (int r = 0; r < n_ff; ++r) {
        uint32_t dg = 0u, du = 0u;
        for (int k = 0; k < n_embd; ++k) {
            dg += uint32_t(eb.gate_w[size_t(r) * n_embd + k]) * uint32_t(xb[k]);
            du += uint32_t(eb.up_w[size_t(r) * n_embd + k]) * uint32_t(xb[k]);
        }
        const int32_t sg = int32_t(dg - (eb.gate_su[r] << 7) - (xsu << 3) + bias_k);
        const int32_t su = int32_t(du - (eb.up_su[r] << 7) - (xsu << 3) + bias_k);
        float gv = float(sg) * ((eb.gate_sc[r] * gs_scale) * xsc);
        float uv = float(su) * ((eb.up_sc[r] * us_scale) * xsc);
        if (clamp_lim > 0.0f) {
            gv = std::fmin(gv, clamp_lim);
            uv = std::fmin(std::fmax(uv, -clamp_lim), clamp_lim);
        }
        h_fp32[r] = (gv * herd::musa_math::sigmoidf_fast(gv)) * uv;
    }
    const int n_grp = n_ff / 32;
    for (int g = 0; g < n_grp; ++g) {
        float amax = 0.0f;
        for (int i = 0; i < 32; ++i) amax = std::fmax(amax, std::fabs(h_fp32[g * 32 + i]));
        const float sc = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 0.0f;
        const float qinv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        uint32_t hsu = 0u;
        uint8_t ub[32]{};
        for (int i = 0; i < 32; ++i) {
            int q = (amax > 0.0f) ? max(-127, min(127, __float2int_rn(h_fp32[g * 32 + i] * qinv))) : 0;
            ub[i] = uint8_t(q + 128);
            hsu += uint32_t(ub[i]);
        }
        for (int w8 = 0; w8 < 8; ++w8) {
            h_u32_out[g * 8 + w8] = uint32_t(ub[w8 * 4 + 0])
                                  | (uint32_t(ub[w8 * 4 + 1]) << 8)
                                  | (uint32_t(ub[w8 * 4 + 2]) << 16)
                                  | (uint32_t(ub[w8 * 4 + 3]) << 24);
        }
        h_sc_out[g] = sc;
        h_bi_out[g] = int32_t(32768u - (hsu << 3));
    }
}

static void golden_down_per32_row(const ExpertBlob& eb, int n_ff, int n_embd,
                                  const uint32_t* h_u32, const float* h_sc, const int32_t* h_bi,
                                  float d_scale, std::vector<float>& out_4lane,
                                  std::vector<float>& out_fp32_exact,
                                  const std::vector<float>& h_fp32,
                                  std::vector<float>& out_q512_ref) {
    out_4lane.assign(static_cast<size_t>(n_embd), 0.0f);
    out_fp32_exact.assign(static_cast<size_t>(n_embd), 0.0f);
    out_q512_ref.assign(static_cast<size_t>(n_embd), 0.0f);

    float amax512 = 0.0f;
    for (int k = 0; k < n_ff; ++k) amax512 = std::fmax(amax512, std::fabs(h_fp32[k]));
    const float sc512 = (amax512 > 0.0f) ? (amax512 / 127.0f) : 0.0f;
    const float inv512 = (amax512 > 0.0f) ? (127.0f / amax512) : 0.0f;
    std::vector<float> hq512(static_cast<size_t>(n_ff), 0.0f);
    for (int k = 0; k < n_ff; ++k) {
        int q = (amax512 > 0.0f) ? max(-127, min(127, __float2int_rn(h_fp32[k] * inv512))) : 0;
        hq512[k] = float(q) * sc512;
    }

    const int k128 = n_ff / 128;
    for (int r = 0; r < n_embd; ++r) {
        float lane_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        double fp32_sum = 0.0, q512_sum = 0.0;
        for (int k = 0; k < n_ff; ++k) {
            const double w_s = double(int(eb.down_w[size_t(r) * n_ff + k]) - 8);
            fp32_sum += w_s * double(h_fp32[k]);
            q512_sum += w_s * double(hq512[k]);
        }
        for (int kt = 0; kt < k128; ++kt) {
            for (int gs = 0; gs < 4; ++gs) {
                const int g = kt * 4 + gs;
                for (int k4 = 0; k4 < 4; ++k4) {
                    const int off = kt * 32 + gs * 8 + k4;
                    const uint32_t xlo = h_u32[off];
                    const uint32_t xhi = h_u32[off + 4];
                    uint32_t wlo = 0u, whi = 0u;
                    for (int b = 0; b < 4; ++b) {
                        wlo |= uint32_t(eb.down_w[size_t(r) * n_ff + off * 4 + b] & 0xFu) << (b * 8);
                        whi |= uint32_t(eb.down_w[size_t(r) * n_ff + (off + 4) * 4 + b] & 0xFu) << (b * 8);
                    }
                    uint32_t wsu = __dp4a(wlo, 0x01010101u, 0u);
                    wsu = __dp4a(whi, 0x01010101u, wsu);
                    uint32_t d = __dp4a(wlo, xlo, 0u);
                    d = __dp4a(whi, xhi, d);
                    const int32_t c = int32_t(d - (wsu << 7)) + ((k4 == 0) ? h_bi[g] : 0);
                    lane_acc[k4] = std::fma(float(c), h_sc[g], lane_acc[k4]);
                }
            }
        }
        const float f_tot = (lane_acc[0] + lane_acc[1]) + (lane_acc[2] + lane_acc[3]);
        const float wsc = eb.down_sc[r] * d_scale;
        out_4lane[r] = f_tot * wsc;
        out_fp32_exact[r] = float(fp32_sum * double(wsc));
        out_q512_ref[r] = float(q512_sum * double(wsc));
    }
}

static bool bits_eq(float a, float b) {
    uint32_t ua, ub;
    std::memcpy(&ua, &a, 4);
    std::memcpy(&ub, &b, 4);
    return ua == ub;
}

template <bool HAS_SHARED, bool SPLIT_PROJ, bool SERIAL_TILE, int SUB_R>
static bool run_witness(const char* name, int n, int sh_n_ff, int mode,
                        bool test_oob_a_eq_rr, bool test_high_dyn, float clamp_lim) {
    // mode: 0=parity_even, 1=cnt16+same_tok_dup+zero_grp0, 2=all_neg1, 3=cnt11(m_sub=3)+cnt5(m_sub=1)+cnt6(m_sub=2)
    constexpr int kNEmbd = 2048;
    constexpr int kNFf = 512;
    const int rr = n * 8;
    const int tot_h = rr + (HAS_SHARED ? n : 0);
    std::mt19937 rng(uint32_t(10007u + n * 97 + sh_n_ff + SUB_R * 13 + mode * 31 + (SPLIT_PROJ ? 3 : 0) + (SERIAL_TILE ? 5 : 0)));

    std::vector<ExpertBlob> experts;
    experts.reserve(4);
    for (int e = 0; e < 4; ++e) {
        experts.push_back(make_expert_blob(rng, kNFf, kNEmbd,
                                           /*zero_group0=*/(mode == 1 && e == 0),
                                           /*high_dyn_range=*/(test_high_dyn && e == 0)));
    }
    ExpertBlob sh_exp = make_expert_blob(rng, sh_n_ff, kNEmbd,
                                         /*zero_group0=*/(mode == 1),
                                         /*high_dyn_range=*/false);
    const void* slots_layer[4] = {
        experts[0].raw.data(), experts[1].raw.data(),
        experts[2].raw.data(), experts[3].raw.data(),
    };
    const void* null_slots[4] = {nullptr, nullptr, nullptr, nullptr};

    // Tight heap allocations (ASan immediately traps any OOB at d_ids[rr], x_u32[n*512], etc.)
    std::unique_ptr<int32_t[]> d_ids(new int32_t[size_t(rr)]);
    for (int r = 0; r < n; ++r) {
        for (int k = 0; k < 8; ++k) {
            const int a = r * 8 + k;
            if (mode == 2) {
                d_ids[a] = -1;
            } else if (mode == 0) {
                d_ids[a] = ((a & 1) == 0) ? ((r + k) & 3) : -1;
            } else if (mode == 1) {
                // eid=0 appears in all 16 tokens (cnt=16 crossing dst_lo/dst_hi) + same-token dup at r=3,k=1
                if (k == 0) d_ids[a] = 0;
                else if (k == 1) d_ids[a] = (r == 3) ? 0 : ((r & 1) ? 1 : 2);
                else if (k == 2) d_ids[a] = (r < 5) ? 3 : -1;
                else d_ids[a] = -1;
            } else {
                // mode == 3 (n=11, SUB_R=4): eid0->cnt=11 (4+4+3), eid1->cnt=5 (4+1), eid2->cnt=6 (4+2), eid3->cnt=3 (3)
                if (k == 0) d_ids[a] = 0;
                else if (k == 1 && r < 5) d_ids[a] = 1;
                else if (k == 2 && r < 6) d_ids[a] = 2;
                else if (k == 3 && r < 3) d_ids[a] = 3;
                else d_ids[a] = -1;
            }
        }
    }

    std::unique_ptr<uint32_t[]> x_u32(new uint32_t[size_t(n) * 512u]);
    std::unique_ptr<float[]> x_sc(new float[size_t(n)]);
    std::unique_ptr<uint32_t[]> x_su(new uint32_t[size_t(n)]);
    std::uniform_int_distribution<int> qdist(-90, 90);
    for (int r = 0; r < n; ++r) {
        x_sc[r] = 0.02f + 0.003f * float(r);
        uint32_t su = 0u;
        for (int w = 0; w < 512; ++w) {
            uint32_t word = 0u;
            for (int b = 0; b < 4; ++b) {
                uint32_t u = uint32_t(qdist(rng) + 128);
                su += u;
                word |= (u << (b * 8));
            }
            x_u32[size_t(r) * 512u + w] = word;
        }
        x_su[r] = su;
    }

    const uint32_t kPoisonU32 = 0xDEADBEEFu;
    const float kPoisonNan = std::numeric_limits<float>::quiet_NaN();
    const int32_t kPoisonBi = 0x7F7F7F7F;
    const float kSentOut = -987654.25f;

    std::vector<uint32_t> h_u32(size_t(tot_h) * 128u, kPoisonU32);
    std::vector<float> h_sc(size_t(tot_h) * 16u, kPoisonNan);
    std::vector<int32_t> h_bi(size_t(tot_h) * 16u, kPoisonBi);
    std::vector<float> d_buf(size_t(rr) * kNEmbd, kSentOut);
    std::unique_ptr<float[]> sh_out(new float[size_t(n) * kNEmbd]);
    std::fill(sh_out.get(), sh_out.get() + size_t(n) * kNEmbd, kSentOut);

    const float sh_gs = 1.07f, sh_us = 0.93f, sh_ds = 1.11f;
    const int sh_rows_gu = (sh_n_ff == 256) ? (2 * SUB_R) : SUB_R;
    const int sh_slots_gu = HAS_SHARED ? ((n + sh_rows_gu - 1) / sh_rows_gu) : 0;
    const int y_gu = rr + sh_slots_gu;
    const int sh_slots_dn = HAS_SHARED ? ((n + SUB_R - 1) / SUB_R) : 0;
    const int y_dn = rr + sh_slots_dn;
    const void* const* active_slots = (mode == 2) ? null_slots : slots_layer;

    const int gu_y_end = test_oob_a_eq_rr ? (y_gu + 1) : y_gu;
    for (int by = 0; by < gu_y_end; ++by) {
        const bool is_sh = HAS_SHARED && (by < sh_slots_gu);
        const int a = by - sh_slots_gu;
        const bool expect_early_exit = (!is_sh) && (a >= rr || d_ids[a] < 0);
        for (int b32 = 0; b32 < 16; ++b32) {
            if (expect_early_exit && b32 != 0 && b32 != 15) continue;
            uint64_t bars = g_rt->launch_cta(dim3{unsigned(b32), unsigned(by), 0}, [&]() {
                imma_u4_moe_decode_gu_sk2_dedup_per32_r16_256_kernel<HAS_SHARED, SPLIT_PROJ, SUB_R>(
                    active_slots, d_ids.get(),
                    x_u32.get(), x_sc.get(), x_su.get(),
                    h_u32.data(), h_sc.data(), h_bi.data(),
                    experts[0].gate_off, experts[0].up_off, experts[0].gu_sc_off, experts[0].gu_su_off,
                    n, rr, clamp_lim,
                    HAS_SHARED ? (sh_exp.raw.data() + sh_exp.gate_off) : nullptr,
                    HAS_SHARED ? sh_exp.gu_sc_off : 0,
                    HAS_SHARED ? sh_exp.gu_su_off : 0,
                    HAS_SHARED ? (sh_exp.raw.data() + sh_exp.up_off) : nullptr,
                    HAS_SHARED ? sh_exp.gu_sc_off : 0,
                    HAS_SHARED ? sh_exp.gu_su_off : 0,
                    HAS_SHARED ? clamp_lim : 0.0f,
                    HAS_SHARED ? sh_gs : 1.0f,
                    HAS_SHARED ? sh_us : 1.0f,
                    sh_n_ff);
            });
            if (expect_early_exit && bars != 0) {
                std::fprintf(stderr, "[%s] GU early-exit CTA (by=%d a=%d b32=%d) executed %llu barriers (expected 0!)\n",
                             name, by, a, b32, (unsigned long long)bars);
                return false;
            }
        }
    }

    std::vector<std::vector<float>> ref_h_fp32(static_cast<size_t>(tot_h));
    std::vector<uint32_t> ref_hu32(128u);
    std::vector<float> ref_hsc(16u);
    std::vector<int32_t> ref_hbi(16u);

    for (int a = 0; a < rr; ++a) {
        if (d_ids[a] < 0) {
            for (int w = 0; w < 128; ++w) {
                if (h_u32[size_t(a) * 128u + w] != kPoisonU32) {
                    std::fprintf(stderr, "[%s] GU wrote neg1 slot a=%d w=%d\n", name, a, w);
                    return false;
                }
            }
            continue;
        }
        const int tok = a >> 3;
        const int eid = d_ids[a];
        golden_gu_per32_row(experts[eid], kNFf, kNEmbd,
                            x_u32.get() + size_t(tok) * 512u, x_sc[tok], x_su[tok],
                            clamp_lim, 1.0f, 1.0f,
                            ref_h_fp32[a], ref_hu32.data(), ref_hsc.data(), ref_hbi.data());
        for (int g = 0; g < 16; ++g) {
            if (!bits_eq(h_sc[size_t(a) * 16u + g], ref_hsc[g]) || h_bi[size_t(a) * 16u + g] != ref_hbi[g]) {
                std::fprintf(stderr, "[%s] GU sc/bi mismatch a=%d g=%d got=(%.8g,%d) exp=(%.8g,%d)\n",
                             name, a, g, h_sc[size_t(a) * 16u + g], h_bi[size_t(a) * 16u + g], ref_hsc[g], ref_hbi[g]);
                return false;
            }
            for (int w8 = 0; w8 < 8; ++w8) {
                const uint32_t got = h_u32[size_t(a) * 128u + g * 8 + w8];
                const uint32_t exp = ref_hu32[g * 8 + w8];
                if (got != exp) {
                    std::fprintf(stderr, "[%s] GU u32 mismatch a=%d g=%d w8=%d got=0x%08x exp=0x%08x\n",
                                 name, a, g, w8, got, exp);
                    return false;
                }
            }
        }
        if (mode == 1 && eid == 0) {
            if (!bits_eq(h_sc[size_t(a) * 16u + 0], 0.0f) || h_bi[size_t(a) * 16u + 0] != 0) {
                std::fprintf(stderr, "[%s] GU zero-group sc/bi violated a=%d sc=%g bi=%d\n",
                             name, a, h_sc[size_t(a) * 16u + 0], h_bi[size_t(a) * 16u + 0]);
                return false;
            }
            for (int w8 = 0; w8 < 8; ++w8) {
                if (h_u32[size_t(a) * 128u + w8] != 0x80808080u) {
                    std::fprintf(stderr, "[%s] GU zero-group u32 != 0x80808080 at a=%d w8=%d: 0x%08x\n",
                                 name, a, w8, h_u32[size_t(a) * 128u + w8]);
                    return false;
                }
            }
        }
    }
    if constexpr (HAS_SHARED) {
        const int sh_ng = sh_n_ff / 32;
        for (int tok = 0; tok < n; ++tok) {
            const int slot = rr + tok;
            golden_gu_per32_row(sh_exp, sh_n_ff, kNEmbd,
                                x_u32.get() + size_t(tok) * 512u, x_sc[tok], x_su[tok],
                                clamp_lim, sh_gs, sh_us,
                                ref_h_fp32[slot], ref_hu32.data(), ref_hsc.data(), ref_hbi.data());
            for (int g = 0; g < sh_ng; ++g) {
                if (!bits_eq(h_sc[size_t(slot) * 16u + g], ref_hsc[g]) || h_bi[size_t(slot) * 16u + g] != ref_hbi[g]) {
                    std::fprintf(stderr, "[%s] GU shared sc/bi mismatch tok=%d g=%d got=(%.8g,%d) exp=(%.8g,%d)\n",
                                 name, tok, g, h_sc[size_t(slot) * 16u + g], h_bi[size_t(slot) * 16u + g], ref_hsc[g], ref_hbi[g]);
                    return false;
                }
                for (int w8 = 0; w8 < 8; ++w8) {
                    if (h_u32[size_t(slot) * 128u + g * 8 + w8] != ref_hu32[g * 8 + w8]) {
                        std::fprintf(stderr, "[%s] GU shared u32 mismatch tok=%d g=%d w8=%d\n", name, tok, g, w8);
                        return false;
                    }
                }
            }
            if (sh_n_ff == 256) {
                for (int g = 8; g < 16; ++g) {
                    if (!std::isnan(h_sc[size_t(slot) * 16u + g]) || h_bi[size_t(slot) * 16u + g] != kPoisonBi) {
                        std::fprintf(stderr, "[%s] GU sh256 overwrote hi256 slot=%d g=%d!\n", name, slot, g);
                        return false;
                    }
                    for (int w8 = 0; w8 < 8; ++w8) {
                        if (h_u32[size_t(slot) * 128u + g * 8 + w8] != kPoisonU32) {
                            std::fprintf(stderr, "[%s] GU sh256 overwrote hi256 u32 slot=%d g=%d!\n", name, slot, g);
                            return false;
                        }
                    }
                }
            }
        }
    }

    const int dn_y_end = test_oob_a_eq_rr ? (y_dn + 1) : y_dn;
    const int bx_list[2] = {0, 15};
    for (int by = 0; by < dn_y_end; ++by) {
        const bool is_sh = HAS_SHARED && (by < sh_slots_dn);
        const int a = by - sh_slots_dn;
        const bool expect_early_exit = (!is_sh) && (a >= rr || d_ids[a] < 0);
        for (int bi = 0; bi < 2; ++bi) {
            const int bx = bx_list[bi];
            uint64_t bars = g_rt->launch_cta(dim3{unsigned(bx), unsigned(by), 0}, [&]() {
                imma_u4_moe_decode_down_fw256_dedup_per32_r16_kernel<HAS_SHARED, SERIAL_TILE, SUB_R>(
                    active_slots, d_ids.get(),
                    h_u32.data(), h_sc.data(), h_bi.data(), d_buf.data(),
                    experts[0].down_off, experts[0].d_sc_off, kNEmbd, n, rr,
                    HAS_SHARED ? (sh_exp.raw.data() + sh_exp.down_off) : nullptr,
                    HAS_SHARED ? sh_exp.d_sc_off : 0,
                    HAS_SHARED ? sh_out.get() : nullptr,
                    HAS_SHARED ? sh_ds : 1.0f,
                    sh_n_ff);
            });
            if (expect_early_exit && bars != 0) {
                std::fprintf(stderr, "[%s] Down early-exit CTA (by=%d a=%d bx=%d) executed %llu barriers (expected 0!)\n",
                             name, by, a, bx, (unsigned long long)bars);
                return false;
            }
        }
    }

    std::vector<float> ref_4l, ref_fp32, ref_q512;
    double err_per32_dyn = 0.0, err_q512_dyn = 0.0;
    for (int a = 0; a < rr; ++a) {
        if (d_ids[a] < 0) {
            for (int bx : bx_list) {
                for (int c = bx * 128; c < bx * 128 + 128; ++c) {
                    if (!bits_eq(d_buf[size_t(a) * kNEmbd + c], kSentOut)) {
                        std::fprintf(stderr, "[%s] Down corrupted neg1 sentinel at a=%d c=%d\n", name, a, c);
                        return false;
                    }
                }
            }
            continue;
        }
        const int eid = d_ids[a];
        golden_down_per32_row(experts[eid], kNFf, kNEmbd,
                              h_u32.data() + size_t(a) * 128u,
                              h_sc.data() + size_t(a) * 16u,
                              h_bi.data() + size_t(a) * 16u,
                              1.0f, ref_4l, ref_fp32, ref_h_fp32[a], ref_q512);
        for (int bx : bx_list) {
            for (int c = bx * 128; c < bx * 128 + 128; ++c) {
                const float got = d_buf[size_t(a) * kNEmbd + c];
                const float exp = ref_4l[c];
                if (std::isnan(got) || (!bits_eq(got, exp) && std::fabs(got - exp) > 1e-5f)) {
                    std::fprintf(stderr, "[%s] Down mismatch a=%d c=%d got=%.8g exp=%.8g\n", name, a, c, got, exp);
                    return false;
                }
                if (test_high_dyn && eid == 0) {
                    err_per32_dyn += std::fabs(double(got) - double(ref_fp32[c]));
                    err_q512_dyn += std::fabs(double(ref_q512[c]) - double(ref_fp32[c]));
                }
            }
        }
    }
    if (test_high_dyn && err_q512_dyn > 0.0) {
        if (!(err_per32_dyn * 10.0 < err_q512_dyn)) {
            std::fprintf(stderr, "[%s] Per32 dynamic-range precision advantage missing: per32=%.6g vs q512=%.6g\n",
                         name, err_per32_dyn, err_q512_dyn);
            return false;
        }
    }
    if constexpr (HAS_SHARED) {
        for (int tok = 0; tok < n; ++tok) {
            const int slot = rr + tok;
            golden_down_per32_row(sh_exp, sh_n_ff, kNEmbd,
                                  h_u32.data() + size_t(slot) * 128u,
                                  h_sc.data() + size_t(slot) * 16u,
                                  h_bi.data() + size_t(slot) * 16u,
                                  sh_ds, ref_4l, ref_fp32, ref_h_fp32[slot], ref_q512);
            for (int bx : bx_list) {
                for (int c = bx * 128; c < bx * 128 + 128; ++c) {
                    const float got = sh_out[size_t(tok) * kNEmbd + c];
                    const float exp = ref_4l[c];
                    if (std::isnan(got) || (!bits_eq(got, exp) && std::fabs(got - exp) > 1e-5f)) {
                        std::fprintf(stderr, "[%s] Down shared mismatch tok=%d c=%d got=%.8g exp=%.8g\n",
                                     name, tok, c, got, exp);
                        return false;
                    }
                }
            }
        }
    }
    return true;
}

int main(int argc, char** argv) {
    CtaRuntime256 rt;
    g_rt = &rt;
    const char* only = (argc > 1 && argv[1] && argv[1][0]) ? argv[1] : nullptr;
    auto want = [&](const char* tag) -> bool { return !only || std::strcmp(only, tag) == 0; };
    if (want("W03") && !run_witness<true,  true,  true,  4>("W03_R9_SUBR4_SP1_ST1_PARITY_HIGHDYN",    9,  512, 0, false, true,  7.0f)) return 11;
    if (want("W04") && !run_witness<true,  false, false, 4>("W04_R9_SUBR4_SP0_ST0_SH256_POISON_R0",   9,  256, 0, false, false, 7.0f)) return 12;
    if (want("W05") && !run_witness<true,  true,  false, 2>("W05_R16_SUBR2_SP1_ST0_CNT16_ZEROGRP",    16, 256, 1, false, false, 0.0f)) return 13;
    if (want("W06") && !run_witness<true,  false, true,  4>("W06_R11_SUBR4_SP0_ST1_CNT11_MSUB3",      11, 512, 3, false, false, 7.0f)) return 14;
    if (want("W07") && !run_witness<true,  true,  true,  4>("W07_R16_SUBR4_SP1_ST1_ALL_NEG1",         16, 512, 2, false, false, 7.0f)) return 15;
    if (want("W08") && !run_witness<false, true,  true,  4>("W08_R12_SUBR4_NOSH_OOB_A_EQ_RR",         12, 512, 0, true,  false, 7.0f)) return 16;
    std::printf("LIVE_256T_PER32_R16_OK\n");
    return 0;
}
"""

_LIVE_EXEC_SEM = threading.Semaphore(1)


def run_live_256t_per32_oracle(raw_src: str, only_witness: Optional[str] = None, opt_level: str = "-O2") -> List[Finding]:
    extracted, err = _extract_verbatim_r16b_kernels(raw_src)
    if err:
        return [Finding("R3_EXTRACT_FAIL", err)]
    cpp = _CPP20_LIVE_PER32_HARNESS.replace("@@EXTRACTED_CODE@@", extracted)
    with tempfile.TemporaryDirectory(prefix="qa_r16b_live_") as td:
        src_p = Path(td) / "live_per32.cpp"
        bin_p = Path(td) / "live_per32"
        src_p.write_text(cpp)
        cp = subprocess.run(
            [
                "g++", "-std=c++20", opt_level, "-ffp-contract=off", "-pthread",
                "-fsanitize=address,undefined", "-fno-omit-frame-pointer",
                str(src_p), "-o", str(bin_p),
            ],
            capture_output=True,
            text=True,
            timeout=90,
        )
        if cp.returncode != 0:
            return [Finding("R3_COMPILE_FAIL", f"g++ compile failed: {cp.stderr[-1200:]}")]
        env = os.environ.copy()
        env["ASAN_OPTIONS"] = "detect_leaks=0:halt_on_error=1"
        env["UBSAN_OPTIONS"] = "print_stacktrace=1:halt_on_error=1"
        cmd = [str(bin_p)] + ([only_witness] if only_witness else [])
        with _LIVE_EXEC_SEM:
            rp = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=180)
        if rp.returncode != 0 or "LIVE_256T_PER32_R16_OK" not in rp.stdout:
            diag = (rp.stderr[:900] + "\n" + rp.stderr[-600:]) if len(rp.stderr) > 1500 else rp.stderr
            return [Finding("R3_RUNTIME_FAIL", f"rc={rp.returncode}\nSTDOUT: {rp.stdout[-300:]}\nSTDERR: {diag}")]
    return []


# ---------------------------------------------------------------------------
# Self-Contained Faithful Golden Fixture for R5 (0 FP + 16/16 Mutant Kill)
# ---------------------------------------------------------------------------
GOLDEN_PER32_R16_SRC = r"""
#if defined(__MUSA_BUILD__)
static inline bool imma_musa_moe_per32_h_enabled() noexcept {
    const char* v = std::getenv("HERD_MUSA_MOE_PER32_H");
    return v && v[0] == '1' && v[1] == '\0';
}
#endif

static uint8_t* imma_moe_h_preq_scratch(int dev, cudaStream_t st) noexcept {
    void* p = nullptr;
    if (cudaMalloc(&p, size_t(128) << 10) == cudaSuccess && p) return static_cast<uint8_t*>(p);
    return nullptr;
}

__device__ __forceinline__ void u4_r16_pack_put(uint64_t& lo, uint64_t& hi, int pos, uint32_t val) noexcept {
    const uint64_t b = uint64_t(val & 0xFFu);
    if (pos < 8) lo |= (b << (pos * 8));
    else hi |= (b << ((pos - 8) * 8));
}
__device__ __forceinline__ uint32_t u4_r16_pack_get16(uint64_t lo, uint64_t hi, int pos) noexcept {
    if (pos < 8) return uint32_t((lo >> (pos * 8)) & 0xFFFFu);
    return uint32_t((hi >> ((pos - 8) * 8)) & 0xFFFFu);
}
__device__ __forceinline__ unsigned int u4_reduce4_u32_smem128(unsigned int v, U4Red128Smem& red) {
    (void)red;
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    return v;
}
__device__ __forceinline__ float u4_reduce4_f32_smem128(float v, U4Red128Smem& red) {
    (void)red;
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    return v;
}

#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
static inline bool imma_rocm_moe_r16_per32_h_parse_env(const char* v) noexcept {
    if (!v || !*v) return false;
    if (v[0] == '1' && v[1] == '\0') return true;
    if (v[0] == '0' && v[1] == '\0') return false;
    std::fprintf(stderr, "[herd-rocm] FATAL: invalid HERD_ROCM_MOE_R16_PER32_H='%s'\n", v);
    std::abort();
}
static inline bool imma_rocm_moe_r16_per32_h_enabled() noexcept {
    static const bool enabled = imma_rocm_moe_r16_per32_h_parse_env(std::getenv("HERD_ROCM_MOE_R16_PER32_H"));
    return enabled;
}

template <int M, int SUB_R>
__device__ __forceinline__ void dp_u4_per32_exact(const uint4& w, const uint32_t* xp,
                                                  const float (&s_hsc)[SUB_R][16],
                                                  const int32_t (&s_hbi)[SUB_R][16],
                                                  int g_base, int lane_k4,
                                                  float& f0, float& f1, float& f2, float& f3) {
    const bool add_bi = (lane_k4 == 0);
    auto step_w = [&](uint32_t ww, int off, int g) {
        const uint32_t lo = ww & 0x0F0F0F0Fu;
        const uint32_t hi = (ww >> 4) & 0x0F0F0F0Fu;
        uint32_t wsu_g = __dp4a(lo, 0x01010101u, 0u);
        wsu_g = __dp4a(hi, 0x01010101u, wsu_g);
        const uint32_t wsu7 = wsu_g << 7;
        {
            uint32_t d = __dp4a(lo, xp[off], 0u);
            d = __dp4a(hi, xp[off + 4], d);
            const int32_t c = int32_t(d - wsu7) + (add_bi ? s_hbi[0][g] : 0);
            f0 = fmaf(float(c), s_hsc[0][g], f0);
        }
        if constexpr (M >= 2) {
            uint32_t d = __dp4a(lo, xp[128 + off], 0u);
            d = __dp4a(hi, xp[128 + off + 4], d);
            const int32_t c = int32_t(d - wsu7) + (add_bi ? s_hbi[1][g] : 0);
            f1 = fmaf(float(c), s_hsc[1][g], f1);
        }
        if constexpr (M >= 4) {
            uint32_t d2 = __dp4a(lo, xp[256 + off], 0u);
            d2 = __dp4a(hi, xp[256 + off + 4], d2);
            const int32_t c2 = int32_t(d2 - wsu7) + (add_bi ? s_hbi[2][g] : 0);
            f2 = fmaf(float(c2), s_hsc[2][g], f2);
            uint32_t d3 = __dp4a(lo, xp[384 + off], 0u);
            d3 = __dp4a(hi, xp[384 + off + 4], d3);
            const int32_t c3 = int32_t(d3 - wsu7) + (add_bi ? s_hbi[3][g] : 0);
            f3 = fmaf(float(c3), s_hsc[3][g], f3);
        }
    };
    step_w(w.x, 0, g_base + 0);
    step_w(w.y, 8, g_base + 1);
    step_w(w.z, 16, g_base + 2);
    step_w(w.w, 24, g_base + 3);
}

template <bool HAS_SHARED, bool SPLIT_PROJ, int SUB_R>
__global__ void __launch_bounds__(256, 4)
imma_u4_moe_decode_gu_sk2_dedup_per32_r16_256_kernel(
    const void* const* __restrict__ d_slots_layer,
    const int32_t* __restrict__ d_ids,
    const uint32_t* __restrict__ x_u32,
    const float* __restrict__ x_scales,
    const uint32_t* __restrict__ x_sums,
    uint32_t* __restrict__ h_u32_out,
    float* __restrict__ h_sc_out,
    int32_t* __restrict__ h_bi_out,
    size_t gate_off, size_t up_off, size_t gu_scales_off, size_t gu_wsums_off,
    int n, int rr, float clamp_limit,
    const uint8_t* __restrict__ sh_gate_base, size_t sh_g_sc_off, size_t sh_g_su_off,
    const uint8_t* __restrict__ sh_up_base, size_t sh_u_sc_off, size_t sh_u_su_off,
    float sh_clamp, float sh_g_scale, float sh_u_scale,
    int sh_n_ff = 512) {
    static_assert(SUB_R == 2 || SUB_R == 4);
    constexpr int kSubR = SUB_R;
    constexpr int kMaxSlots = 128;
    const int b32 = int(blockIdx.x);
    const int by = int(blockIdx.y);
    const int sh_rows_per_slot = (sh_n_ff == 256) ? (2 * kSubR) : kSubR;
    const int sh_slots = HAS_SHARED ? ((n + sh_rows_per_slot - 1) / sh_rows_per_slot) : 0;
    const bool is_sh = HAS_SHARED && (by < sh_slots);
    const int b32_eff = (is_sh && sh_n_ff == 256) ? (b32 & 7) : b32;
    const int a = is_sh ? rr : (by - sh_slots);
    const int tid = int(threadIdx.x);

    __shared__ union {
        uint32_t sx[kSubR * 256];
        int32_t ids[kMaxSlots];
        struct {
            unsigned int sp_g[kSubR * 32];
            unsigned int sp_u[kSubR * 32];
        } sp;
        struct {
            float hf[kSubR][32];
        } p32;
    } sm;
    alignas(8) __shared__ struct {
        HERD_GLOBAL_PTR(const float) wg_sc;
        HERD_GLOBAL_PTR(const uint32_t) wg_sum;
        HERD_GLOBAL_PTR(const float) wu_sc;
        HERD_GLOBAL_PTR(const uint32_t) wu_sum;
        HERD_GLOBAL_PTR(uint32_t) h_u32_out;
        HERD_GLOBAL_PTR(float) h_sc_out;
        HERD_GLOBAL_PTR(int32_t) h_bi_out;
        HERD_GLOBAL_PTR(const uint32_t) x_u32;
        HERD_GLOBAL_PTR(const float) x_scales;
        HERD_GLOBAL_PTR(const uint32_t) x_sums;
        const uint8_t* g_ptr0;
        const uint8_t* u_ptr0;
        uint64_t dst_lo;
        uint64_t dst_hi;
        uint64_t tok_lo;
        uint64_t tok_hi;
        float g_oscale;
        float u_oscale;
        float cl;
        int cnt;
        int base_off;
        int b32_eff;
    } s_sel;

    int eid = 0;
    if (!is_sh) {
        if (a >= rr) return;
        eid = HERD_AS_GLOBAL(const int32_t, d_ids)[a];
        if (eid < 0) return;
        if (tid < kMaxSlots) sm.ids[tid] = (tid < rr) ? d_ids[tid] : -1;
        __syncthreads();
    }

    int cnt = 0;
    uint64_t dst_lo = 0ULL, dst_hi = 0ULL;
    uint64_t tok_lo = 0ULL, tok_hi = 0ULL;
    if (is_sh) {
        const int sh_half = (sh_n_ff == 256) ? (b32 >> 3) : 0;
        const int r0 = by * sh_rows_per_slot + sh_half * kSubR;
        if (r0 >= n) return;
        cnt = min(kSubR, n - r0);
        for (int i = 0; i < cnt; ++i) {
            u4_r16_pack_put(dst_lo, dst_hi, i, uint32_t(r0 + i));
            u4_r16_pack_put(tok_lo, tok_hi, i, uint32_t(r0 + i));
        }
    } else {
        const int tok = a >> 3;
        const int slot = a & 7;
        bool first_in_tok = true;
        for (int s = 0; s < slot; ++s) {
            if (sm.ids[tok * 8 + s] == eid) first_in_tok = false;
        }
        if (first_in_tok) {
            for (int idx = 0; idx < tok * 8; ++idx) {
                if (sm.ids[idx] == eid) return;
            }
            cnt = 1;
            u4_r16_pack_put(dst_lo, dst_hi, 0, uint32_t(a));
            u4_r16_pack_put(tok_lo, tok_hi, 0, uint32_t(tok));
            for (int tn = tok + 1; tn < n; ++tn) {
                for (int s = 0; s < 8; ++s) {
                    if (sm.ids[tn * 8 + s] == eid) {
                        u4_r16_pack_put(dst_lo, dst_hi, cnt, uint32_t(tn * 8 + s));
                        u4_r16_pack_put(tok_lo, tok_hi, cnt, uint32_t(tn));
                        ++cnt;
                        break;
                    }
                }
            }
        } else {
            cnt = 1;
            u4_r16_pack_put(dst_lo, dst_hi, 0, uint32_t(a));
            u4_r16_pack_put(tok_lo, tok_hi, 0, uint32_t(tok));
        }
    }

    const uint8_t* g_ptr0 = is_sh ? sh_gate_base : nullptr;
    const uint8_t* u_ptr0 = is_sh ? sh_up_base : nullptr;
    if (!is_sh) {
        const uint8_t* exp_base = static_cast<const uint8_t*>(HERD_AS_GLOBAL(const void* const, d_slots_layer)[eid]);
        if (!exp_base) return;
        g_ptr0 = exp_base + gate_off;
        u_ptr0 = exp_base + up_off;
    }

    __syncthreads();
    if (tid == 0) {
        s_sel.wg_sc = HERD_AS_GLOBAL(const float, g_ptr0 + (is_sh ? sh_g_sc_off : gu_scales_off));
        s_sel.wg_sum = HERD_AS_GLOBAL(const uint32_t, g_ptr0 + (is_sh ? sh_g_su_off : gu_wsums_off));
        s_sel.wu_sc = HERD_AS_GLOBAL(const float, u_ptr0 + (is_sh ? sh_u_sc_off : gu_scales_off));
        s_sel.wu_sum = HERD_AS_GLOBAL(const uint32_t, u_ptr0 + (is_sh ? sh_u_su_off : gu_wsums_off));
        s_sel.h_u32_out = HERD_AS_GLOBAL(uint32_t, h_u32_out);
        s_sel.h_sc_out = HERD_AS_GLOBAL(float, h_sc_out);
        s_sel.h_bi_out = HERD_AS_GLOBAL(int32_t, h_bi_out);
        s_sel.x_u32 = HERD_AS_GLOBAL(const uint32_t, x_u32);
        s_sel.x_scales = HERD_AS_GLOBAL(const float, x_scales);
        s_sel.x_sums = HERD_AS_GLOBAL(const uint32_t, x_sums);
        s_sel.g_ptr0 = g_ptr0;
        s_sel.u_ptr0 = u_ptr0;
        s_sel.dst_lo = dst_lo;
        s_sel.dst_hi = dst_hi;
        s_sel.tok_lo = tok_lo;
        s_sel.tok_hi = tok_hi;
        s_sel.g_oscale = is_sh ? sh_g_scale : 1.0f;
        s_sel.u_oscale = is_sh ? sh_u_scale : 1.0f;
        s_sel.cl = is_sh ? sh_clamp : clamp_limit;
        s_sel.cnt = cnt;
        s_sel.base_off = is_sh ? rr : 0;
        s_sel.b32_eff = b32_eff;
    }
    __syncthreads();

    const int half = tid >> 7;
    const int lt = tid & 127;
    const int col = lt >> 2;
    const int k4 = lt & 3;
    U4Red128Smem dummy_red;

    for (int off = 0; off < cnt; off += kSubR) {
        HERD_MOE_R16_SEL_REF(s_sel);
        const int m_sub = min(kSubR, sel.cnt - off);
        const int b64 = sel.b32_eff >> 1;
        const int sub32 = sel.b32_eff & 1;
        const int row = sel.b32_eff * 32 + col;
        const uint32_t ep_d = u4_r16_pack_get16(sel.dst_lo, sel.dst_hi, off);
        const uint32_t ep_t = u4_r16_pack_get16(sel.tok_lo, sel.tok_hi, off);
        const uint32_t ep_d2 = (kSubR == 4 && m_sub > 2) ? u4_r16_pack_get16(sel.dst_lo, sel.dst_hi, off + 2) : 0u;
        const uint32_t ep_t2 = (kSubR == 4 && m_sub > 2) ? u4_r16_pack_get16(sel.tok_lo, sel.tok_hi, off + 2) : 0u;
        const int toks[4] = {
            int(ep_t & 0xFFu), int((ep_t >> 8) & 0xFFu),
            int(ep_t2 & 0xFFu), int((ep_t2 >> 8) & 0xFFu)
        };
        const int dsts[4] = {
            int(ep_d & 0xFFu), int((ep_d >> 8) & 0xFFu),
            int(ep_d2 & 0xFFu), int((ep_d2 >> 8) & 0xFFu)
        };

        unsigned int ag[4] = {0u, 0u, 0u, 0u};
        unsigned int au[4] = {0u, 0u, 0u, 0u};
        HERD_GLOBAL_PTR(const uint4) wgp = HERD_AS_GLOBAL(const uint4, sel.g_ptr0) + size_t(b64) * 16u * 256u + size_t(sub32 * 128 + lt);
        HERD_GLOBAL_PTR(const uint4) wup = HERD_AS_GLOBAL(const uint4, sel.u_ptr0) + size_t(b64) * 16u * 256u + size_t(sub32 * 128 + lt);

        for (int kt = half * 8; kt < half * 8 + 8; ++kt) {
            const uint4 wg = wgp[size_t(kt) * 256u];
            const uint4 wu = wup[size_t(kt) * 256u];
            for (int mi = 0; mi < m_sub; ++mi) {
                HERD_GLOBAL_PTR(const uint32_t) xp = sel.x_u32 + size_t(toks[mi]) * 512u + size_t(kt * 32 + k4);
                ag[mi] = __dp4a(wg.x & 0x0F0F0F0Fu, xp[0], ag[mi]);
                ag[mi] = __dp4a((wg.x >> 4) & 0x0F0F0F0Fu, xp[4], ag[mi]);
                ag[mi] = __dp4a(wg.y & 0x0F0F0F0Fu, xp[8], ag[mi]);
                ag[mi] = __dp4a((wg.y >> 4) & 0x0F0F0F0Fu, xp[12], ag[mi]);
                ag[mi] = __dp4a(wg.z & 0x0F0F0F0Fu, xp[16], ag[mi]);
                ag[mi] = __dp4a((wg.z >> 4) & 0x0F0F0F0Fu, xp[20], ag[mi]);
                ag[mi] = __dp4a(wg.w & 0x0F0F0F0Fu, xp[24], ag[mi]);
                ag[mi] = __dp4a((wg.w >> 4) & 0x0F0F0F0Fu, xp[28], ag[mi]);

                au[mi] = __dp4a(wu.x & 0x0F0F0F0Fu, xp[0], au[mi]);
                au[mi] = __dp4a((wu.x >> 4) & 0x0F0F0F0Fu, xp[4], au[mi]);
                au[mi] = __dp4a(wu.y & 0x0F0F0F0Fu, xp[8], au[mi]);
                au[mi] = __dp4a((wu.y >> 4) & 0x0F0F0F0Fu, xp[12], au[mi]);
                au[mi] = __dp4a(wu.z & 0x0F0F0F0Fu, xp[16], au[mi]);
                au[mi] = __dp4a((wu.z >> 4) & 0x0F0F0F0Fu, xp[20], au[mi]);
                au[mi] = __dp4a(wu.w & 0x0F0F0F0Fu, xp[24], au[mi]);
                au[mi] = __dp4a((wu.w >> 4) & 0x0F0F0F0Fu, xp[28], au[mi]);
            }
        }
        for (int mi = 0; mi < m_sub; ++mi) {
            ag[mi] = u4_reduce4_u32_smem128(ag[mi], dummy_red);
            au[mi] = u4_reduce4_u32_smem128(au[mi], dummy_red);
        }
        if (half == 1 && k4 == 0) {
            for (int mi = 0; mi < m_sub; ++mi) {
                sm.sp.sp_g[mi * 32 + col] = ag[mi];
                sm.sp.sp_u[mi * 32 + col] = au[mi];
            }
        }
        __syncthreads();
        float vv[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if (half == 0 && k4 == 0) {
            const float wgs_c = sel.wg_sc[row] * sel.g_oscale;
            const float wus_c = sel.wu_sc[row] * sel.u_oscale;
            const uint32_t wgs7 = sel.wg_sum[row] << 7;
            const uint32_t wus7 = sel.wu_sum[row] << 7;
            for (int mi = 0; mi < m_sub; ++mi) {
                const uint32_t dg = ag[mi] + sm.sp.sp_g[mi * 32 + col];
                const uint32_t du = au[mi] + sm.sp.sp_u[mi * 32 + col];
                const float xs = sel.x_scales[toks[mi]];
                const uint32_t xsu = sel.x_sums[toks[mi]];
                const int32_t sg_i = int32_t(dg - wgs7 - (xsu << 3) + (2048u << 10));
                const int32_t su_i = int32_t(du - wus7 - (xsu << 3) + (2048u << 10));
                float gv = float(sg_i) * (wgs_c * xs);
                float uv = float(su_i) * (wus_c * xs);
                if (sel.cl > 0.0f) {
                    gv = fminf(gv, sel.cl);
                    uv = fminf(fmaxf(uv, -sel.cl), sel.cl);
                }
                vv[mi] = (gv * herd::musa_math::sigmoidf_fast(gv)) * uv;
            }
        }
        __syncthreads();
        if (half == 0 && k4 == 0) {
            for (int mi = 0; mi < m_sub; ++mi) sm.p32.hf[mi][col] = vv[mi];
        }
        __syncthreads();
        if (tid < m_sub * 32) {
            const int mi = tid >> 5;
            const int lane = tid & 31;
            const float v = sm.p32.hf[mi][lane];
            float am = fabsf(v);
            am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 16));
            am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 8));
            am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 4));
            am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
            am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
            const float xsc = (am > 0.0f) ? (am * (1.0f / 127.0f)) : 0.0f;
            const float qinv = (am > 0.0f) ? (127.0f / am) : 0.0f;
            const uint32_t q = (am > 0.0f) ? uint32_t(max(-127, min(127, __float2int_rn(v * qinv))) + 128) : 128u;
            const uint32_t b0 = q;
            const uint32_t b1 = __shfl_xor_sync(0xffffffffu, b0, 1);
            const uint32_t b2 = __shfl_xor_sync(0xffffffffu, b0, 2);
            const uint32_t b3 = __shfl_xor_sync(0xffffffffu, b1, 2);
            const int slot = sel.base_off + dsts[mi];
            if ((lane & 3) == 0) {
                sel.h_u32_out[size_t(slot) * 128u + size_t(sel.b32_eff) * 8u + size_t(lane >> 2)] =
                    b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
            }
            uint32_t hsu_g = q;
            hsu_g += __shfl_xor_sync(0xffffffffu, hsu_g, 16);
            hsu_g += __shfl_xor_sync(0xffffffffu, hsu_g, 8);
            hsu_g += __shfl_xor_sync(0xffffffffu, hsu_g, 4);
            hsu_g += __shfl_xor_sync(0xffffffffu, hsu_g, 2);
            hsu_g += __shfl_xor_sync(0xffffffffu, hsu_g, 1);
            if (lane == 0) {
                sel.h_sc_out[size_t(slot) * 16u + size_t(sel.b32_eff)] = xsc;
                sel.h_bi_out[size_t(slot) * 16u + size_t(sel.b32_eff)] = int32_t(32768u - (hsu_g << 3));
            }
        }
        if (off + kSubR < cnt) __syncthreads();
    }
}

template <bool HAS_SHARED, bool SERIAL_TILE, int SUB_R>
__global__ void __launch_bounds__(256, 4)
imma_u4_moe_decode_down_fw256_dedup_per32_r16_kernel(
    const void* const* __restrict__ d_slots_layer,
    const int32_t* __restrict__ d_ids,
    const uint32_t* __restrict__ h_u32_in,
    const float* __restrict__ h_sc_in,
    const int32_t* __restrict__ h_bi_in,
    float* __restrict__ d_buf,
    size_t down_off, size_t d_scales_off,
    int n_embd, int n, int rr,
    const uint8_t* __restrict__ sh_down_base, size_t sh_d_sc_off,
    float* __restrict__ sh_out, float sh_d_scale,
    int sh_n_ff = 512) {
    static_assert(SUB_R == 2 || SUB_R == 4);
    constexpr int kSubR = SUB_R;
    constexpr int kMaxSlots = 128;
    const int bx = int(blockIdx.x);
    const int by = int(blockIdx.y);
    const int sh_slots = HAS_SHARED ? ((n + kSubR - 1) / kSubR) : 0;
    const bool is_sh = HAS_SHARED && (by < sh_slots);
    const int k128_init = is_sh ? (sh_n_ff >> 7) : 4;
    const int a = is_sh ? rr : (by - sh_slots);
    const int tid = int(threadIdx.x);

    __shared__ union {
        uint32_t sh[kSubR * 128];
        int32_t ids[kMaxSlots];
    } sh_u;
    __shared__ float s_hsc[kSubR][16];
    __shared__ int32_t s_hbi[kSubR][16];
    alignas(8) __shared__ struct {
        HERD_GLOBAL_PTR(const float) wd_sc;
        HERD_GLOBAL_PTR(float) out_base;
        const uint8_t* d_ptr0;
        HERD_GLOBAL_PTR(const uint32_t) h_u32_in;
        HERD_GLOBAL_PTR(const float) h_sc_in;
        HERD_GLOBAL_PTR(const int32_t) h_bi_in;
        uint64_t dst_lo;
        uint64_t dst_hi;
        float d_oscale;
        int cnt;
        int n_embd;
        int base_off;
        int k128;
    } s_sel;

    int eid = 0;
    if (!is_sh) {
        if (a >= rr) return;
        eid = HERD_AS_GLOBAL(const int32_t, d_ids)[a];
        if (eid < 0) return;
        if (tid < kMaxSlots) sh_u.ids[tid] = (tid < rr) ? d_ids[tid] : -1;
        __syncthreads();
    }

    int cnt = 0;
    uint64_t dst_lo = 0ULL, dst_hi = 0ULL;
    if (is_sh) {
        const int r0 = by * kSubR;
        if (r0 >= n) return;
        cnt = min(kSubR, n - r0);
        for (int i = 0; i < cnt; ++i) u4_r16_pack_put(dst_lo, dst_hi, i, uint32_t(r0 + i));
    } else {
        const int tok = a >> 3;
        const int slot = a & 7;
        bool first_in_tok = true;
        for (int s = 0; s < slot; ++s) {
            if (sh_u.ids[tok * 8 + s] == eid) first_in_tok = false;
        }
        if (first_in_tok) {
            for (int idx = 0; idx < tok * 8; ++idx) {
                if (sh_u.ids[idx] == eid) return;
            }
            cnt = 1;
            u4_r16_pack_put(dst_lo, dst_hi, 0, uint32_t(a));
            for (int tn = tok + 1; tn < n; ++tn) {
                for (int s = 0; s < 8; ++s) {
                    if (sh_u.ids[tn * 8 + s] == eid) {
                        u4_r16_pack_put(dst_lo, dst_hi, cnt, uint32_t(tn * 8 + s));
                        ++cnt;
                        break;
                    }
                }
            }
        } else {
            cnt = 1;
            u4_r16_pack_put(dst_lo, dst_hi, 0, uint32_t(a));
        }
    }

    const uint8_t* d_ptr0 = is_sh ? sh_down_base : nullptr;
    if (!is_sh) {
        const uint8_t* exp_base = static_cast<const uint8_t*>(HERD_AS_GLOBAL(const void* const, d_slots_layer)[eid]);
        if (!exp_base) return;
        d_ptr0 = exp_base + down_off;
    }

    __syncthreads();
    if (tid == 0) {
        s_sel.wd_sc = HERD_AS_GLOBAL(const float, d_ptr0 + (is_sh ? sh_d_sc_off : d_scales_off));
        s_sel.out_base = HERD_AS_GLOBAL(float, is_sh ? sh_out : d_buf);
        s_sel.d_ptr0 = d_ptr0;
        s_sel.h_u32_in = HERD_AS_GLOBAL(const uint32_t, h_u32_in);
        s_sel.h_sc_in = HERD_AS_GLOBAL(const float, h_sc_in);
        s_sel.h_bi_in = HERD_AS_GLOBAL(const int32_t, h_bi_in);
        s_sel.dst_lo = dst_lo;
        s_sel.dst_hi = dst_hi;
        s_sel.d_oscale = is_sh ? sh_d_scale : 1.0f;
        s_sel.cnt = cnt;
        s_sel.n_embd = n_embd;
        s_sel.base_off = is_sh ? rr : 0;
        s_sel.k128 = k128_init;
    }
    __syncthreads();

    struct Tag1 { enum { value = 1 }; };
    struct Tag2 { enum { value = 2 }; };
    struct Tag4 { enum { value = 4 }; };
    const int lane_k4 = tid & 3;
    U4Red128Smem dummy_red;

    for (int off = 0; off < cnt; off += kSubR) {
        HERD_MOE_R16_SEL_REF(s_sel);
        const int m_sub = min(kSubR, sel.cnt - off);
        const int k128_cur = sel.k128;
        const int n_words = k128_cur * 32;
        const int n_grps = k128_cur * 4;
        const uint32_t ep_d = u4_r16_pack_get16(sel.dst_lo, sel.dst_hi, off);
        const uint32_t ep_d2 = (kSubR == 4 && m_sub > 2) ? u4_r16_pack_get16(sel.dst_lo, sel.dst_hi, off + 2) : 0u;
        const int dsts[4] = {
            int(ep_d & 0xFFu), int((ep_d >> 8) & 0xFFu),
            int(ep_d2 & 0xFFu), int((ep_d2 >> 8) & 0xFFu)
        };
        for (int mi = 0; mi < kSubR; ++mi) {
            if (mi < m_sub) {
                const int slot = sel.base_off + dsts[mi];
                if (tid < n_words) sh_u.sh[mi * 128 + tid] = sel.h_u32_in[size_t(slot) * 128u + size_t(tid)];
                if (tid < n_grps) {
                    s_hsc[mi][tid] = sel.h_sc_in[size_t(slot) * 16u + size_t(tid)];
                    s_hbi[mi][tid] = sel.h_bi_in[size_t(slot) * 16u + size_t(tid)];
                }
            } else if constexpr (SUB_R == 4) {
                if (tid < n_words) sh_u.sh[mi * 128 + tid] = 0x80808080u;
                if (tid < n_grps) { s_hsc[mi][tid] = 0.0f; s_hbi[mi][tid] = 0; }
            }
        }
        __syncthreads();

        for (int tile = 0; tile < 2; ++tile) {
            HERD_GLOBAL_PTR(const uint4) wp =
                HERD_AS_GLOBAL(const uint4, sel.d_ptr0) + size_t(bx * 2 + tile) * size_t(k128_cur) * 256u + size_t(tid);
            float f0 = 0.0f, f1 = 0.0f, f2 = 0.0f, f3 = 0.0f;
            auto run_k = [&](auto tag) {
                constexpr int M = decltype(tag)::value;
                for (int kt = 0; kt < k128_cur; ++kt) {
                    const uint4 wv = wp[size_t(kt) * 256u];
                    dp_u4_per32_exact<M, SUB_R>(wv, sh_u.sh + kt * 32 + lane_k4, s_hsc, s_hbi, kt * 4, lane_k4, f0, f1, f2, f3);
                }
            };
            if constexpr (SUB_R == 4) {
                if (m_sub > 2) run_k(Tag4{});
                else if (m_sub > 1) run_k(Tag2{});
                else run_k(Tag1{});
            } else {
                if (m_sub > 1) run_k(Tag2{});
                else run_k(Tag1{});
            }
            f0 = u4_reduce4_f32_smem128(f0, dummy_red);
            if (m_sub > 1) f1 = u4_reduce4_f32_smem128(f1, dummy_red);
            if constexpr (SUB_R == 4) {
                if (m_sub > 2) f2 = u4_reduce4_f32_smem128(f2, dummy_red);
                if (m_sub > 3) f3 = u4_reduce4_f32_smem128(f3, dummy_red);
            }
            if (lane_k4 == 0) {
                const int r = (bx * 2 + tile) * 64 + (tid >> 2);
                const float wsc = sel.wd_sc[r] * sel.d_oscale;
                sel.out_base[size_t(dsts[0]) * size_t(sel.n_embd) + size_t(r)] = f0 * wsc;
                if (m_sub > 1) sel.out_base[size_t(dsts[1]) * size_t(sel.n_embd) + size_t(r)] = f1 * wsc;
                if constexpr (SUB_R == 4) {
                    if (m_sub > 2) sel.out_base[size_t(dsts[2]) * size_t(sel.n_embd) + size_t(r)] = f2 * wsc;
                    if (m_sub > 3) sel.out_base[size_t(dsts[3]) * size_t(sel.n_embd) + size_t(r)] = f3 * wsc;
                }
            }
        }
        if (off + kSubR < cnt) __syncthreads();
    }
}
#endif

static inline void imma_launch_moe_dedup_r16(int n, int rr, int sh_n_ff, bool do_inline_route,
                                             bool run_sh_gu, bool append_sh) {
    if (do_inline_route) {
        imma_u4_route_top8_batch_kernel<<<unsigned(n), 256>>>();
    }
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
    if (imma_rocm_moe_r16_per32_h_enabled() && (run_sh_gu == append_sh) && (sh_n_ff == 512 || sh_n_ff == 256)) {
        const int tot_h = rr + n;
        const size_t u32_b = imma_align16(size_t(tot_h) * 128u * sizeof(uint32_t));
        const size_t sc_b = imma_align16(size_t(tot_h) * 16u * sizeof(float));
        const size_t bi_b = imma_align16(size_t(tot_h) * 16u * sizeof(int32_t));
        uint8_t* sb = imma_moe_h_preq_scratch(0, nullptr);
        if (sb && u32_b + sc_b + bi_b <= (size_t(128) << 10)) {
            imma_u4_moe_decode_gu_sk2_dedup_per32_r16_256_kernel<true, true, 4><<<1, 256>>>();
            imma_u4_moe_decode_down_fw256_dedup_per32_r16_kernel<true, true, 4><<<1, 256>>>();
            return;
        }
    }
#endif
    imma_u4_moe_decode_gu_sk2_dedup_subr2_r16_256_kernel<true, true, 4><<<1, 256>>>();
    imma_u4_quant_h512_batch_kernel<<<1, 128>>>();
}
"""


# ---------------------------------------------------------------------------
# Test Suite
# ---------------------------------------------------------------------------
class TestWaveR16BMoeR16Per32H(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.raw_src = SRC_U4_EXP.read_text()

    def test_00_cct_table_integrity(self) -> None:
        """Audit CCT spec table covers all N=5 ordered requirements with unique non-empty witnesses."""
        seen_ids: Set[str] = set()
        covered: Set[str] = set()
        for wid, reqs, coords, outcome in CCT_SPEC_TABLE:
            self.assertNotIn(wid, seen_ids, f"Duplicate witness {wid}")
            seen_ids.add(wid)
            self.assertTrue(reqs, f"Empty requirement subset on {wid}")
            self.assertTrue(coords.strip() and outcome.strip())
            for r in reqs:
                self.assertIn(r, ORDERED_REQS, f"Unknown req {r} in {wid}")
                covered.add(r)
        self.assertEqual(covered, set(ORDERED_REQS))

    def test_01_r1_4mode_env_failclosed_and_dispatch_guards(self) -> None:
        """[W01 {R1}]: 4-mode isolation, MUSA zero-leak, 10-coord live g++ env probe & R16 dispatch guards."""
        f_static = [f for f in audit_r1_r2_static(self.raw_src) if f.rule_id.startswith("R1_")]
        self.assertEqual(f_static, [], "R1 static findings:\n" + "\n".join(f"  {f.rule_id}: {f.detail}" for f in f_static))
        f_env = run_live_env_probe(self.raw_src)
        self.assertEqual(f_env, [], "R1 live env findings:\n" + "\n".join(f"  {f.rule_id}: {f.detail}" for f in f_env))

    def test_02_r2_scratch_budget_early_exit_and_sh256_contract(self) -> None:
        """[W02 {R1, R2}]: 128 KiB scratch exactness (92,160 B <= 131,072 B), early-exit ordering & sh_n_ff=256 guards."""
        f_math = verify_scratch_budget_math()
        self.assertEqual(f_math, [], f"R2 scratch math: {f_math}")
        f_r2 = [f for f in audit_r1_r2_static(self.raw_src) if f.rule_id.startswith("R2_")]
        self.assertEqual(f_r2, [], "R2 static findings:\n" + "\n".join(f"  {f.rule_id}: {f.detail}" for f in f_r2))

    def test_03_r3_live_cpp20_256t_asan_ubsan_gu_to_down_per32_oracle(self) -> None:
        """[W03..W08 {R1, R2, R3}]: Live 256T ASan+UBSan GU->Down Per32 full-chain oracle (all 4 SPxST layouts, cnt>8, m_sub=3, hi256 poison, barrier==0)."""
        findings = run_live_256t_per32_oracle(self.raw_src)
        self.assertEqual(findings, [], "R3 live 256T findings:\n" + "\n".join(f"  {f.rule_id}: {f.detail}" for f in findings))

    def test_04_r4_live_gfx1030_isa_vgpr64_cfg_hard_gates(self) -> None:
        """[W09 {R1, R4}]: Live hipcc gfx1030 ISA gates (vgpr<=64, spill=0, priv=0, flat=0, entry 0-bar/0-lds CFG)."""
        stats, err = compile_and_parse_gfx1030_isa(SRC_U4_EXP)
        self.assertIsNone(err, f"R4 hipcc compile error: {err}")

        gu_found = [st for nm, st in stats.items() if GU_PER32_R16_KERNEL in nm]
        dn_found = [st for nm, st in stats.items() if DOWN_PER32_R16_KERNEL in nm]
        self.assertGreaterEqual(len(gu_found), 4, f"Expected >=4 GU Per32 R16 instantiations, found {len(gu_found)}")
        self.assertGreaterEqual(len(dn_found), 4, f"Expected >=4 Down Per32 R16 instantiations, found {len(dn_found)}")

        for label, group, lds_cap in (("GU_PER32_R16", gu_found, 4608), ("DOWN_PER32_R16", dn_found, 3200)):
            has_sh0 = any("ILb0" in st.name for st in group)
            has_sh1 = any("ILb1" in st.name for st in group)
            has_sr2 = any("Li2E" in st.name for st in group)
            has_sr4 = any("Li4E" in st.name for st in group)
            self.assertTrue(has_sh0 and has_sh1, f"{label}: expected both HAS_SHARED=false & true, got {[s.name for s in group]}")
            self.assertTrue(has_sr2 and has_sr4, f"{label}: expected both SUB_R=2 & SUB_R=4, got {[s.name for s in group]}")
            for st in group:
                is_fallback = bool(re.search(r"ILb[01]ELb0ELi[24]E", st.name))
                vgpr_lim = 80 if is_fallback else 64
                with self.subTest(kernel=st.name):
                    errs: List[str] = []
                    if st.vgpr > vgpr_lim:
                        errs.append(f"vgpr={st.vgpr} > {vgpr_lim} ({'fallback' if is_fallback else '4 CTA/CU active cliff!'})")
                    if st.vgpr_spill != 0:
                        errs.append(f"vgpr_spill={st.vgpr_spill} != 0")
                    if st.sgpr_spill != 0:
                        errs.append(f"sgpr_spill={st.sgpr_spill} != 0")
                    if st.priv != 0:
                        errs.append(f"priv={st.priv} != 0")
                    if st.flat_all != 0:
                        errs.append(f"flat_all={st.flat_all} != 0")
                    if st.lds > lds_cap:
                        errs.append(f"lds={st.lds} > {lds_cap}")
                    if st.v_rcp_f32 > st.v_div_fixup_f32:
                        errs.append(f"bare approx v_rcp_f32={st.v_rcp_f32} > v_div_fixup_f32={st.v_div_fixup_f32}")
                    if not (st.early_exit_zero_bar_zero_lds and st.early_exit_has_load_branch):
                        errs.append(
                            f"missing 0-bar/0-lds load+cbranch early-exit CFG "
                            f"(clean={st.early_exit_zero_bar_zero_lds}, ld_br={st.early_exit_has_load_branch}, len={st.early_exit_path_len})"
                        )
                    self.assertEqual(errs, [], f"{st.name}: " + "; ".join(errs))

    def test_05_r5_adversarial_17_mutant_kill_matrix(self) -> None:
        """[W10 {R1..R5}]: 0 FP on clean golden fixture + 17/17 single-fault static & live runtime mutants killed."""
        self.assertEqual(audit_r1_r2_static(GOLDEN_PER32_R16_SRC), [], "Golden static R1/R2 FP")
        self.assertEqual(run_live_env_probe(GOLDEN_PER32_R16_SRC), [], "Golden live env FP")
        self.assertEqual(run_live_256t_per32_oracle(GOLDEN_PER32_R16_SRC), [], "Golden live 256T Per32 FP")

        mutants: Sequence[Tuple[str, Callable[[], List[Finding]], str]] = (
            (
                "M01_LIVE_ENV_INVALID_NO_ABORT",
                lambda: run_live_env_probe(_sub_once(GOLDEN_PER32_R16_SRC, r"std::abort\(\);", "return false;")),
                "R1_ENV_INVALID_NO_ABORT",
            ),
            (
                "M02_LEAK_PER32_R16_TO_MUSA",
                lambda: audit_r1_r2_static(
                    _sub_once(GOLDEN_PER32_R16_SRC, r"#if defined\(STRATA_USE_HIP\) \|\| defined\(__HIP_PLATFORM_AMD__\)", "#if 1")
                ),
                "R1_MUSA_LEAK",
            ),
            (
                "M03_DISPATCH_NO_SCRATCH_128K_GUARD",
                lambda: audit_r1_r2_static(
                    _sub_once(GOLDEN_PER32_R16_SRC, r"if \(sb && u32_b \+ sc_b \+ bi_b <= \(size_t\(128\) << 10\)\)", "if (sb)")
                ),
                "R2_DISPATCH_MISSING_128K_BOUND",
            ),
            (
                "M04_DISPATCH_FALLTHROUGH_INTO_QUANT_H512",
                lambda: audit_r1_r2_static(
                    _sub_once(
                        GOLDEN_PER32_R16_SRC,
                        r"(imma_u4_moe_decode_down_fw256_dedup_per32_r16_kernel<true, true, 4><<<1, 256>>>\(\);\s*)return;",
                        r"\1",
                    )
                ),
                "R1_DISPATCH_MISSING_RETURN_BEFORE_QUANT",
            ),
            (
                "M05_DOWN_RESIDUAL_MUSA_MEMORY_CLOBBER",
                lambda: audit_r1_r2_static(
                    _sub_once(
                        GOLDEN_PER32_R16_SRC,
                        r"(const uint32_t wsu7 = wsu_g << 7;)",
                        r'\1 asm volatile("" ::: "memory");',
                    )
                ),
                "R1_DOWN_FORBIDDEN_MEM_CLOBBER",
            ),
            (
                "M06_GU_USES_FORBIDDEN_RCPF",
                lambda: audit_r1_r2_static(
                    _sub_once(GOLDEN_PER32_R16_SRC, r"127\.0f / am", "127.0f * __builtin_amdgcn_rcpf(am)")
                ),
                "R1_FORBIDDEN_RCPF",
            ),
            (
                "M07_LIVE_GU_BAD_HBI_FORMULA",
                lambda: run_live_256t_per32_oracle(
                    _sub_once(GOLDEN_PER32_R16_SRC, r"32768u - \(hsu_g << 3\)", "32768u - (hsu_g << 4)"),
                    only_witness="W03",
                    opt_level="-O1",
                ),
                "R3_RUNTIME_FAIL",
            ),
            (
                "M08_LIVE_DOWN_MISSING_LANE_K4_GUARD",
                lambda: run_live_256t_per32_oracle(
                    _sub_once(GOLDEN_PER32_R16_SRC, r"\(add_bi \? s_hbi\[0\]\[g\] : 0\)", "s_hbi[0][g]"),
                    only_witness="W03",
                    opt_level="-O1",
                ),
                "R3_RUNTIME_FAIL",
            ),
            (
                "M09_LIVE_GU_ZERO_GROUP_BAD_PACK",
                lambda: run_live_256t_per32_oracle(
                    _sub_once(
                        GOLDEN_PER32_R16_SRC,
                        r"\? uint32_t\(max\(-127, min\(127, __float2int_rn\(v \* qinv\)\)\) \+ 128\) : 128u;",
                        "? uint32_t(max(-127, min(127, __float2int_rn(v * qinv))) + 128) : 0u;",
                    ),
                    only_witness="W05",
                    opt_level="-O1",
                ),
                "R3_RUNTIME_FAIL",
            ),
            (
                "M10_LIVE_DOWN_SH256_RUNS_K128_4_OOB_POISON",
                lambda: run_live_256t_per32_oracle(
                    _sub_once(GOLDEN_PER32_R16_SRC, r"const int k128_init = is_sh \? \(sh_n_ff >> 7\) : 4;", "const int k128_init = 4;"),
                    only_witness="W04",
                    opt_level="-O1",
                ),
                "R3_RUNTIME_FAIL",
            ),
            (
                "M11_LIVE_GU_EARLY_EXIT_AFTER_BARRIER",
                lambda: run_live_256t_per32_oracle(
                    _sub_once(
                        GOLDEN_PER32_R16_SRC,
                        r"if \(eid < 0\) return;\s*if \(tid < kMaxSlots\) sm\.ids\[tid\] = \(tid < rr\) \? d_ids\[tid\] : -1;\s*__syncthreads\(\);",
                        "if (tid < kMaxSlots) sm.ids[tid] = (tid < rr) ? d_ids[tid] : -1;\n        __syncthreads();\n        if (eid < 0) return;",
                    ),
                    only_witness="W07",
                    opt_level="-O1",
                ),
                "R3_RUNTIME_FAIL",
            ),
            (
                "M12_LIVE_DOWN_EARLY_EXIT_AFTER_BARRIER",
                lambda: run_live_256t_per32_oracle(
                    _sub_once(
                        GOLDEN_PER32_R16_SRC,
                        r"if \(eid < 0\) return;\s*if \(tid < kMaxSlots\) sh_u\.ids\[tid\] = \(tid < rr\) \? d_ids\[tid\] : -1;\s*__syncthreads\(\);",
                        "if (tid < kMaxSlots) sh_u.ids[tid] = (tid < rr) ? d_ids[tid] : -1;\n        __syncthreads();\n        if (eid < 0) return;",
                    ),
                    only_witness="W07",
                    opt_level="-O1",
                ),
                "R3_RUNTIME_FAIL",
            ),
            (
                "M13_LIVE_GU_SH256_DROP_B32_EFF_MASK",
                lambda: run_live_256t_per32_oracle(
                    _sub_once(
                        GOLDEN_PER32_R16_SRC,
                        r"const int b32_eff = \(is_sh && sh_n_ff == 256\) \? \(b32 & 7\) : b32;",
                        "const int b32_eff = b32;",
                    ),
                    only_witness="W04",
                    opt_level="-O1",
                ),
                "R3_RUNTIME_FAIL",
            ),
            (
                "M14_LIVE_DOWN_MISSING_A_GE_RR_GUARD",
                lambda: run_live_256t_per32_oracle(
                    _sub_once(
                        GOLDEN_PER32_R16_SRC,
                        r"(int eid = 0;\s*if \(!is_sh\) \{\s*)if \(a >= rr\) return;(\s*eid = HERD_AS_GLOBAL\(const int32_t, d_ids\)\[a\];\s*if \(eid < 0\) return;\s*if \(tid < kMaxSlots\) sh_u\.ids)",
                        r"\1\2",
                    ),
                    only_witness="W08",
                    opt_level="-O1",
                ),
                "R3_RUNTIME_FAIL",
            ),
            (
                "M15_LIVE_GU_CNT_OVER_8_DROPS_DST_HI",
                lambda: run_live_256t_per32_oracle(
                    _sub_once(GOLDEN_PER32_R16_SRC, r"s_sel\.dst_hi = dst_hi;", "s_sel.dst_hi = 0ULL;"),
                    only_witness="W06",
                    opt_level="-O1",
                ),
                "R3_RUNTIME_FAIL",
            ),
            (
                "M16_DISPATCH_BEFORE_INLINE_ROUTE",
                lambda: audit_r1_r2_static(
                    _sub_once(
                        GOLDEN_PER32_R16_SRC,
                        r"if \(do_inline_route\) \{\s*imma_u4_route_top8_batch_kernel<<<unsigned\(n\), 256>>>\(\);\s*\}",
                        "",
                    ).replace(
                        "imma_u4_quant_h512_batch_kernel<<<1, 128>>>();",
                        "if (do_inline_route) { imma_u4_route_top8_batch_kernel<<<unsigned(n), 256>>>(); }\n    imma_u4_quant_h512_batch_kernel<<<1, 128>>>();",
                    )
                ),
                "R1_DISPATCH_BEFORE_INLINE_ROUTE",
            ),
            (
                "M17_DISPATCH_MISSING_SHARED_SYNC_GUARD",
                lambda: audit_r1_r2_static(
                    _sub_once(GOLDEN_PER32_R16_SRC, r"\(run_sh_gu == append_sh\) && ", "")
                ),
                "R1_DISPATCH_MISSING_SHARED_SYNC_GUARD",
            ),
        )

        self.assertEqual(len(mutants), 17)
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            futs = [(mid, exp_prefix, pool.submit(fn)) for mid, fn, exp_prefix in mutants]
            for mid, exp_prefix, fut in futs:
                with self.subTest(mutant=mid):
                    res = fut.result()
                    self.assertTrue(res, f"Mutant {mid} SURVIVED (0 findings)!")
                    self.assertTrue(
                        any(f.rule_id.startswith(exp_prefix) for f in res),
                        f"Mutant {mid} killed by wrong rule: got {[f.rule_id for f in res]}, expected prefix {exp_prefix}",
                    )


if __name__ == "__main__":
    unittest.main()
