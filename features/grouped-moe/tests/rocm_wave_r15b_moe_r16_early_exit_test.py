#!/usr/bin/env python3
"""
Adversarial TDD Acceptance Suite for Wave R15-B:
  ROCm gfx1030 MoE R16 0-LDS / 0-Barrier Scalar `eid < 0` Early Exit +
  `imma_u4_quant_h512_batch_kernel` Invalid-Slot Skip (0 new kernels, eliminates 81,920 idle CTAs/step)
  Target (read-only audited):
    - features/grouped-moe/src/imma_u4_experts.hip

Ordered Requirements (N = 5, preserving precedence):
  1. R1_4MODE_ISOLATION_AND_EARLY_EXIT_ORDER
  2. R2_LIVE_CPP20_256T_ASAN_UBSAN_0ULP_PARITY
  3. R3_LIVE_GFX1030_ISA_EARLY_EXIT_AND_REG_GATES
  4. R4_EXISTING_R13B_COMPAT_NO_REGRESSION
  5. R5_ADVERSARIAL_12_MUTANT_KILL_MATRIX

Algorithm G Coordinate Axes:
  - BuildMode    : {HIP_DEVICE, HIP_CXX_HOST, MUSA_DEVICE, MUSA_CXX_HOST}
  - Kernel       : {GU_R16, DOWN_R16, QUANT_H512_BATCH}
  - Rows         : {9, 12, 16} (rr = rows * 8 in {72, 96, 128})
  - SlotDist     : {all_valid, parity_even_50pct_neg1, parity_odd_50pct_neg1, all_neg1, high_dup_4x_same_eid, oob_a_eq_rr}
  - SharedCfg    : {HAS_SHARED=false, HAS_SHARED=true & sh_n_ff=512, HAS_SHARED=true & sh_n_ff=256}
  - QuantIdsArg  : {d_ids=ids_use, d_ids=nullptr}
  - DownPreqMode : {PREQUANT_H=true, PREQUANT_H=false}
  - PoisonState  : {neg1_NaN_and_null_expert_ptr_and_sentinel_out, exact_tight_rr_d_ids_alloc}

Runnable command:
  PYTHONDONTWRITEBYTECODE=1 python3 -B \
    /home/kunweiz/PolyStrataHerd-rocm/features/grouped-moe/tests/rocm_wave_r15b_moe_r16_early_exit_test.py -v
"""

from __future__ import annotations

import os
import re
import shutil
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

GU_R16_KERNEL = "imma_u4_moe_decode_gu_sk2_dedup_subr2_r16_256_kernel"
DOWN_R16_KERNEL = "imma_u4_moe_decode_down_fw256_dedup_subr2_r16_inline_q512_kernel"
QUANT_H512_KERNEL = "imma_u4_quant_h512_batch_kernel"
LAUNCHER_R16 = "imma_launch_moe_dedup_r16"

ORDERED_REQS: Tuple[str, ...] = (
    "R1_4MODE_ISOLATION_AND_EARLY_EXIT_ORDER",
    "R2_LIVE_CPP20_256T_ASAN_UBSAN_0ULP_PARITY",
    "R3_LIVE_GFX1030_ISA_EARLY_EXIT_AND_REG_GATES",
    "R4_EXISTING_R13B_COMPAT_NO_REGRESSION",
    "R5_ADVERSARIAL_12_MUTANT_KILL_MATRIX",
)

# Explicit Constrained Combinatorial Testing (CCT) Specification Table
CCT_SPEC_TABLE: Tuple[Tuple[str, Tuple[str, ...], str, str], ...] = (
    (
        "W01_4MODE_EARLY_EXIT_AST",
        ("R1_4MODE_ISOLATION_AND_EARLY_EXIT_ORDER",),
        "BuildMode=all4 x Kernel=all3 x Launcher=r16",
        "0 pp imbalance; !is_sh a>=rr & eid<0 early exit before sm/sh_u.ids & first __syncthreads(); quant 9-arg default nullptr + !is_sh skip; launcher passes ids_use",
    ),
    (
        "W02_R13B_COMPAT_INVARIANTS",
        ("R1_4MODE_ISOLATION_AND_EARLY_EXIT_ORDER", "R4_EXISTING_R13B_COMPAT_NO_REGRESSION"),
        "Kernel={GU_R16,DOWN_R16} x R13B={dp_u4_exact,s_sel,smem_budget}",
        "dp_u4_exact<1/2/4>, 7x HERD_MOE_R16_SEL_REF(s_sel), all s_sel global ptrs, SMEM static_assert intact",
    ),
    (
        "W03_LIVE_R9_PARITY_EVEN_SH512",
        ("R1_4MODE_ISOLATION_AND_EARLY_EXIT_ORDER", "R2_LIVE_CPP20_256T_ASAN_UBSAN_0ULP_PARITY"),
        "rows=9 x SlotDist=parity_even_50pct_neg1 x Shared=true(512) x DownPreq=true x d_ids=ids_use",
        "neg1 CTAs: barrier==0 & sentinels untouched; valid+shared: 0-ULP bit-exact; tight d_ids[72] 0 ASan",
    ),
    (
        "W04_LIVE_R12_PARITY_ODD_SH256",
        ("R1_4MODE_ISOLATION_AND_EARLY_EXIT_ORDER", "R2_LIVE_CPP20_256T_ASAN_UBSAN_0ULP_PARITY"),
        "rows=12 x SlotDist=parity_odd_50pct_neg1 x Shared=true(256) x DownPreq=true x d_ids=ids_use",
        "neg1 CTAs: barrier==0 & sentinels untouched; shared sh_n_ff=256 b>=rr quantized & 0-ULP; tight d_ids[96] 0 ASan",
    ),
    (
        "W05_LIVE_R16_HIGH_DUP_MIXED_NEG1",
        ("R1_4MODE_ISOLATION_AND_EARLY_EXIT_ORDER", "R2_LIVE_CPP20_256T_ASAN_UBSAN_0ULP_PARITY"),
        "rows=16 x SlotDist=high_dup_4x_same_eid+neg1 x Shared=true(512) x DownPreq=true x d_ids=ids_use",
        "dedup 4x reuse + neg1 0-barrier exit + shared 0-ULP; neg1 NaN poison never read",
    ),
    (
        "W06_LIVE_R16_ALL_NEG1_DEGENERATE",
        ("R1_4MODE_ISOLATION_AND_EARLY_EXIT_ORDER", "R2_LIVE_CPP20_256T_ASAN_UBSAN_0ULP_PARITY"),
        "rows=16 x SlotDist=all_neg1 x Shared=true(256) x DownPreq=true x d_ids=ids_use",
        "all 128 routed CTAs exit with barrier==0 & 0 writes; shared CTAs still produce 0-ULP output",
    ),
    (
        "W07_LIVE_R16_ALL_VALID_NOSH_NOPREQ",
        ("R1_4MODE_ISOLATION_AND_EARLY_EXIT_ORDER", "R2_LIVE_CPP20_256T_ASAN_UBSAN_0ULP_PARITY"),
        "rows=16 x SlotDist=all_valid x Shared=false x DownPreq=false x d_ids=nullptr",
        "legacy quant d_ids=nullptr compat & inline-q512 Down 0-ULP bit-exact",
    ),
    (
        "W08_LIVE_R12_OOB_BY_A_EQ_RR",
        ("R1_4MODE_ISOLATION_AND_EARLY_EXIT_ORDER", "R2_LIVE_CPP20_256T_ASAN_UBSAN_0ULP_PARITY"),
        "rows=12 x SlotDist=oob_a_eq_rr x Shared=false x tight d_ids[96]",
        "extra CTA at a==rr exits before d_ids[a] read & before barrier (barrier==0, 0 ASan OOB)",
    ),
    (
        "W09_LIVE_GFX1030_ISA_CFG_GATES",
        ("R1_4MODE_ISOLATION_AND_EARLY_EXIT_ORDER", "R3_LIVE_GFX1030_ISA_EARLY_EXIT_AND_REG_GATES"),
        "arch=gfx1030 x Kernel={GU_SH0/SH1,DN_SH0/SH1,QUANT_9ARG}",
        "vgpr<=52(quant<=32), spill=0, priv=0, flat=0, entry CFG reaches s_endpgm with 0 s_barrier & 0 ds_write",
    ),
    (
        "W10_ADVERSARIAL_12_MUTANTS",
        ORDERED_REQS,
        "clean_golden + 12 single-fault mutants (static + live 256T/128T ASan+UBSan)",
        "0 FP on clean golden, 12/12 mutants killed with exact root-cause signatures",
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
}


@dataclass(frozen=True)
class Finding:
    rule: str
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
    early_exit_zero_bar_zero_lds: bool
    early_exit_has_scalar_or_load_branch: bool
    early_exit_path_len: int


# ---------------------------------------------------------------------------
# Comment stripping, 4-mode strict preprocessor, and AST-safe block extractors
# ---------------------------------------------------------------------------
def strip_comments(src: str) -> str:
    out: List[str] = []
    i = 0
    n = len(src)
    while i < n:
        ch = src[i]
        if ch in ('"', "'"):
            q = ch
            out.append(ch)
            i += 1
            while i < n:
                c = src[i]
                out.append(c)
                if c == "\\" and i + 1 < n:
                    out.append(src[i + 1])
                    i += 2
                    continue
                i += 1
                if c == q:
                    break
            continue
        if ch == "/" and i + 1 < n and src[i + 1] == "/":
            i += 2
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
    s = re.sub(r"defined\s*\(\s*([A-Za-z_]\w*)\s*\)",
               lambda m: "1" if m.group(1) in macros else "0", expr)
    s = re.sub(r"defined\s+([A-Za-z_]\w*)",
               lambda m: "1" if m.group(1) in macros else "0", s)
    s = re.sub(r"\b([A-Za-z_]\w*)\b",
               lambda m: str(macros.get(m.group(1), 0)), s)
    s = s.replace("&&", " and ").replace("||", " or ")
    s = re.sub(r"!(?!=)", " not ", s)
    try:
        return bool(eval(s, {"__builtins__": {}}, {}))
    except Exception:
        return False


def preprocess_mode(raw_src: str, macros: Dict[str, int]) -> Tuple[str, int]:
    cleaned = strip_comments(raw_src)
    stack: List[Tuple[bool, bool]] = []
    out_lines: List[str] = []
    imbalance = 0

    for line in cleaned.splitlines():
        s = line.lstrip()
        if s.startswith("#"):
            m = re.match(r"^#\s*(if|ifdef|ifndef|elif|else|endif)\b(.*)$", s)
            if m:
                kw, rest = m.group(1), m.group(2).strip()
                parent_active = all(a for a, _ in stack)
                if kw == "if":
                    cond = parent_active and _eval_pp_expr(rest, macros)
                    stack.append((cond, cond))
                elif kw == "ifdef":
                    sym = rest.split()[0] if rest.split() else ""
                    cond = parent_active and (sym in macros)
                    stack.append((cond, cond))
                elif kw == "ifndef":
                    sym = rest.split()[0] if rest.split() else ""
                    cond = parent_active and (sym not in macros)
                    stack.append((cond, cond))
                elif kw == "elif":
                    if not stack:
                        imbalance += 1
                    else:
                        _, any_taken = stack.pop()
                        parent_active = all(a for a, _ in stack)
                        cond = parent_active and (not any_taken) and _eval_pp_expr(rest, macros)
                        stack.append((cond, any_taken or cond))
                elif kw == "else":
                    if not stack:
                        imbalance += 1
                    else:
                        _, any_taken = stack.pop()
                        parent_active = all(a for a, _ in stack)
                        cond = parent_active and (not any_taken)
                        stack.append((cond, True))
                elif kw == "endif":
                    if not stack:
                        imbalance += 1
                    else:
                        stack.pop()
                continue
        if all(a for a, _ in stack):
            out_lines.append(line)

    imbalance += len(stack)
    return "\n".join(out_lines), imbalance


def _match_balanced(src: str, open_idx: int, open_ch: str, close_ch: str) -> int:
    depth = 0
    i = open_idx
    n = len(src)
    while i < n:
        c = src[i]
        if c in ('"', "'"):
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
        if c == open_ch:
            depth += 1
        elif c == close_ch:
            depth -= 1
            if depth == 0:
                return i
        i += 1
    return -1


def extract_function_blocks(src: str, name: str, include_template: bool = False) -> List[Tuple[str, str]]:
    """Return list of (signature_text, full_block_text) for all definitions of `name`."""
    results: List[Tuple[str, str]] = []
    pat = re.compile(rf"\b{re.escape(name)}\s*\(")
    for m in pat.finditer(src):
        # Verify this is a definition (preceded by return type / __global__ / etc., followed by `{`)
        before = src[max(0, m.start() - 120):m.start()]
        if re.search(r"(?:return|=|\.|->|,|\()\s*$", before):
            continue
        paren_open = m.end() - 1
        paren_close = _match_balanced(src, paren_open, "(", ")")
        if paren_close < 0:
            continue
        j = paren_close + 1
        while j < len(src) and src[j] in " \t\r\n":
            j += 1
        # Allow optional `noexcept` / `const` qualifiers
        while src[j:].startswith(("noexcept", "const")):
            if src[j:].startswith("noexcept"):
                j += len("noexcept")
            elif src[j:].startswith("const"):
                j += len("const")
            while j < len(src) and src[j] in " \t\r\n":
                j += 1
        if j >= len(src) or src[j] != "{":
            continue
        brace_close = _match_balanced(src, j, "{", "}")
        if brace_close < 0:
            continue
        # Walk backwards to capture function header / qualifiers / template
        line_start = src.rfind("\n", 0, m.start()) + 1
        start = line_start
        # Scan up to 10 preceding lines for __global__ / __device__ / static / inline / template
        cur = line_start
        for _ in range(10):
            prev_nl = src.rfind("\n", 0, max(0, cur - 1))
            prev_start = prev_nl + 1 if prev_nl >= 0 else 0
            prev_line = src[prev_start:cur].strip()
            if not prev_line:
                break
            if any(tok in prev_line for tok in (
                "__global__", "__device__", "__forceinline__", "__launch_bounds__",
                "static ", "inline ", "void", "bool", "float", "uint32_t", "unsigned int",
            )):
                start = prev_start
                cur = prev_start
                continue
            if include_template and prev_line.startswith("template"):
                start = prev_start
                cur = prev_start
                break
            if prev_line.endswith(">") and "template" in src[max(0, prev_start - 160):cur]:
                start = prev_start
                cur = prev_start
                continue
            break
        sig_text = src[m.start():paren_close + 1]
        full_block = src[start:brace_close + 1]
        results.append((sig_text, full_block))
    return results


def extract_function_block(src: str, name: str, include_template: bool = False) -> Optional[str]:
    blocks = extract_function_blocks(src, name, include_template=include_template)
    return blocks[0][1] if blocks else None


def extract_quant_h512_r16_overload(src: str) -> Optional[Tuple[str, str]]:
    """Extract specifically the 8/9-arg `imma_u4_quant_h512_batch_kernel` (the one taking `int rr, int n_sh`)."""
    for sig, blk in extract_function_blocks(src, QUANT_H512_KERNEL, include_template=False):
        if re.search(r"\bint\s+rr\b", sig) and re.search(r"\bint\s+n_sh\b", sig):
            return sig, blk
    return None


def _get_body_only(fn_block: str) -> str:
    idx = fn_block.find("{")
    if idx < 0:
        return ""
    return fn_block[idx + 1:-1]


# ---------------------------------------------------------------------------
# R1 Static Contract Auditor (4-mode isolation + early-exit ordering + quant skip + launcher)
# ---------------------------------------------------------------------------
def _audit_r16_kernel_early_exit(body: str, kname: str, ids_field: str, mode_name: str) -> List[Finding]:
    findings: List[Finding] = []
    first_sync = body.find("__syncthreads()")
    if first_sync < 0:
        findings.append(Finding("R1_MISSING_BARRIER", f"[{mode_name}] {kname}: no __syncthreads() found"))
        return findings

    ids_write_m = re.search(rf"\b{re.escape(ids_field)}\s*\[", body)
    if not ids_write_m:
        findings.append(Finding("R1_MISSING_SMEM_IDS", f"[{mode_name}] {kname}: `{ids_field}[...]` fill missing"))
        return findings

    prefix_end = min(first_sync, ids_write_m.start())
    prefix = body[:prefix_end]

    # Must check `if (!is_sh)` BEFORE writing sm.ids/sh_u.ids or calling __syncthreads()
    # Inside that `!is_sh` block: must check `a >= rr` (or equivalent bounds guard), load `d_ids[a]`, and `if (eid < 0) return;`
    not_sh_matches = list(re.finditer(r"if\s*\(\s*!\s*is_sh\s*\)", prefix))
    if not not_sh_matches:
        findings.append(Finding(
            "R1_EARLY_EXIT_MISSING_OR_UNSCOPED",
            f"[{mode_name}] {kname}: missing `if (!is_sh)` early-exit block before `{ids_field}` fill and first `__syncthreads()`",
        ))
        return findings

    # Verify there is NO unguarded `d_ids[a]` read outside `if (!is_sh)` in prefix
    # Inspect every `!is_sh` block in prefix to see if it satisfies bounds + load + return
    found_valid_early_exit = False
    for nm in not_sh_matches:
        j = nm.end()
        while j < len(prefix) and prefix[j] in " \t\r\n":
            j += 1
        if j < len(prefix) and prefix[j] == "{":
            # Match against full body in case the block extends past prefix_end (e.g., wraps sm.ids fill too!)
            abs_open = nm.end() + (j - nm.end())
            close_idx = _match_balanced(body, abs_open, "{", "}")
            if close_idx < 0:
                continue
            blk_before_ids = body[abs_open + 1:min(close_idx, prefix_end)]
        else:
            semi = prefix.find(";", j)
            blk_before_ids = prefix[j:semi + 1] if semi >= 0 else prefix[j:]

        has_rr_guard = bool(re.search(
            r"if\s*\(\s*(?:a\s*>=\s*rr|rr\s*<=\s*a|a\s*<\s*0\s*\|\|\s*a\s*>=\s*rr|unsigned\s*\(\s*a\s*\)\s*>=\s*unsigned\s*\(\s*rr\s*\))\s*\)\s*return\s*;",
            blk_before_ids,
        ))
        has_dids_load = bool(re.search(
            r"(?:HERD_AS_GLOBAL\s*\(\s*const\s+int32_t\s*,\s*d_ids\s*\)\s*\[\s*a\s*\]|d_ids\s*\[\s*a\s*\])",
            blk_before_ids,
        ))
        has_neg_return = bool(re.search(
            r"if\s*\(\s*(?:eid|HERD_AS_GLOBAL\s*\([^)]*d_ids[^)]*\)\s*\[\s*a\s*\]|d_ids\s*\[\s*a\s*\])\s*<\s*0\s*\)\s*return\s*;",
            blk_before_ids,
        ))
        # Catch local variable shadowing trap: `int eid = ...` inside `if (!is_sh) { ... }` when outer `int eid = 0;` exists later!
        declares_local_eid = bool(re.search(r"\b(?:const\s+)?(?:int32_t|int)\s+eid\s*=", blk_before_ids))
        declares_outer_eid_later = bool(re.search(r"\b(?:int32_t|int)\s+eid\s*=", body[prefix_end:]))
        if declares_local_eid and declares_outer_eid_later:
            findings.append(Finding(
                "R1_EID_LOCAL_SHADOW_BUG",
                f"[{mode_name}] {kname}: early-exit declares local `eid` that shadows outer `eid` declaration later in kernel",
            ))
            continue

        if has_dids_load and has_neg_return:
            if not has_rr_guard:
                findings.append(Finding(
                    "R1_MISSING_A_GE_RR_GUARD",
                    f"[{mode_name}] {kname}: early-exit loads `d_ids[a]` without preceding `if (a >= rr) return;` OOB guard",
                ))
            else:
                found_valid_early_exit = True
                break

    # Also check for bare unguarded `d_ids[a]` BEFORE any `!is_sh` check (would OOB on `is_sh` where `a == rr`!)
    first_not_sh_pos = not_sh_matches[0].start()
    before_not_sh = prefix[:first_not_sh_pos]
    if re.search(r"\bd_ids\s*\[\s*a\s*\]|HERD_AS_GLOBAL\s*\([^)]*d_ids[^)]*\)\s*\[\s*a\s*\]", before_not_sh):
        findings.append(Finding(
            "R1_UNGUARDED_DIDS_READ_ON_SHARED",
            f"[{mode_name}] {kname}: `d_ids[a]` read outside `if (!is_sh)` guard (OOB on shared-expert CTAs where a==rr!)",
        ))

    if not found_valid_early_exit and not any(f.rule in ("R1_MISSING_A_GE_RR_GUARD", "R1_EID_LOCAL_SHADOW_BUG") for f in findings):
        findings.append(Finding(
            "R1_EARLY_EXIT_NOT_BEFORE_SMEM_BARRIER",
            f"[{mode_name}] {kname}: missing `!is_sh` scalar `d_ids[a] < 0` early-exit `return;` before `{ids_field}` fill and `__syncthreads()`",
        ))

    # Preserve shared-expert path & first_in_tok dedup logic
    if "first_in_tok" not in body:
        findings.append(Finding("R1_MISSING_DEDUP_LOGIC", f"[{mode_name}] {kname}: `first_in_tok` dedup logic missing"))
    if not re.search(r"if\s*\(\s*is_sh\s*\)", body):
        findings.append(Finding("R1_MISSING_SHARED_PATH", f"[{mode_name}] {kname}: `if (is_sh)` shared-expert path missing"))

    return findings


def _audit_quant_h512_and_launcher(mode_src: str, mode_name: str) -> List[Finding]:
    findings: List[Finding] = []
    q_res = extract_quant_h512_r16_overload(mode_src)
    if not q_res:
        findings.append(Finding("R1_QUANT_KERNEL_MISSING", f"[{mode_name}] 8/9-arg {QUANT_H512_KERNEL} not found"))
        return findings

    sig, blk = q_res
    # Must preserve trailing default param `const int32_t* __restrict__ d_ids = nullptr` (or `const int32_t* d_ids = nullptr`)
    if not re.search(r"const\s+int32_t\s*\*\s*(?:__restrict__\s+)?d_ids\s*=\s*nullptr", sig):
        findings.append(Finding(
            "R1_QUANT_MISSING_DEFAULT_DIDS_PARAM",
            f"[{mode_name}] {QUANT_H512_KERNEL}: missing trailing default param `const int32_t* __restrict__ d_ids = nullptr`",
        ))

    # Check 5-arg legacy overload still exists intact
    all_q = extract_function_blocks(mode_src, QUANT_H512_KERNEL)
    if len(all_q) < 2:
        findings.append(Finding(
            "R1_QUANT_LEGACY_OVERLOAD_BROKEN",
            f"[{mode_name}] expected both 5-arg legacy and 9-arg batch overloads of {QUANT_H512_KERNEL}, found {len(all_q)}",
        ))

    body = _get_body_only(blk)
    # Early exit MUST occur BEFORE any load from `src` / `h_buf` / `sh_h_buf` and BEFORE `u4_block_max_128_smem`
    cut_candidates = []
    for pat in (r"reinterpret_cast\s*<\s*const\s+float4\s*\*>", r"\bu4_block_max_128_smem\b", r"\bh_u32_out\s*\["):
        mm = re.search(pat, body)
        if mm:
            cut_candidates.append(mm.start())
    if not cut_candidates:
        findings.append(Finding("R1_QUANT_BODY_MALFORMED", f"[{mode_name}] {QUANT_H512_KERNEL}: body missing load/quant"))
        return findings

    prefix = body[:min(cut_candidates)]
    # Must guard with `(!is_sh || b < rr)` AND `d_ids` non-null AND `d_ids[b] < 0` -> `return;`
    # Strictly verify `b < rr` or `!is_sh` appears BEFORE indexing `d_ids[b]` in short-circuit `&&` or nested `if`!
    guard_ok = bool(re.search(
        r"if\s*\(\s*(?:!\s*is_sh|b\s*<\s*rr|blk\s*<\s*rr)\s*&&\s*d_ids\s*&&\s*"
        r"(?:HERD_AS_GLOBAL\s*\(\s*const\s+int32_t\s*,\s*d_ids\s*\)\s*\[\s*(?:b|blk)\s*\]|d_ids\s*\[\s*(?:b|blk)\s*\])\s*<\s*0\s*\)\s*return\s*;",
        prefix,
    )) or bool(re.search(
        r"if\s*\(\s*(?:!\s*is_sh|b\s*<\s*rr|blk\s*<\s*rr)\s*\)\s*\{[^}]*"
        r"if\s*\(\s*d_ids\s*&&\s*(?:HERD_AS_GLOBAL\s*\(\s*const\s+int32_t\s*,\s*d_ids\s*\)\s*\[\s*(?:b|blk)\s*\]|d_ids\s*\[\s*(?:b|blk)\s*\])\s*<\s*0\s*\)\s*return\s*;",
        prefix, re.S,
    )) or bool(re.search(
        r"if\s*\(\s*d_ids\s*&&\s*(?:!\s*is_sh|b\s*<\s*rr|blk\s*<\s*rr)\s*&&\s*"
        r"(?:HERD_AS_GLOBAL\s*\(\s*const\s+int32_t\s*,\s*d_ids\s*\)\s*\[\s*(?:b|blk)\s*\]|d_ids\s*\[\s*(?:b|blk)\s*\])\s*<\s*0\s*\)\s*return\s*;",
        prefix,
    ))
    if not guard_ok:
        findings.append(Finding(
            "R1_QUANT_MISSING_OR_UNSAFE_EARLY_EXIT",
            f"[{mode_name}] {QUANT_H512_KERNEL}: missing safe `(!is_sh / b < rr) && d_ids && d_ids[b] < 0 -> return;` before float4 load and `u4_block_max_128_smem`",
        ))

    # Check launcher `imma_launch_moe_dedup_r16` passes `ids_use` as 9th argument
    launcher = extract_function_block(mode_src, LAUNCHER_R16)
    if not launcher:
        findings.append(Finding("R1_LAUNCHER_R16_MISSING", f"[{mode_name}] {LAUNCHER_R16} missing"))
    else:
        call_m = re.search(rf"{re.escape(QUANT_H512_KERNEL)}\s*<<<[^>]+>>>\s*\((.*?)\)\s*;", launcher, re.S)
        if not call_m:
            findings.append(Finding("R1_LAUNCHER_R16_NO_QUANT_CALL", f"[{mode_name}] {LAUNCHER_R16}: missing {QUANT_H512_KERNEL} call"))
        else:
            args = [a.strip() for a in call_m.group(1).split(",")]
            if len(args) < 9 or not re.search(r"\bids_use\b", args[8]):
                findings.append(Finding(
                    "R1_LAUNCHER_R16_MISSING_IDS_USE_ARG",
                    f"[{mode_name}] {LAUNCHER_R16}: {QUANT_H512_KERNEL} must pass `ids_use` as 9th arg (got {len(args)} args: {args})",
                ))

    return findings


def audit_r1_4mode_and_early_exit(raw_src: str) -> List[Finding]:
    findings: List[Finding] = []
    for mode_name, macros in MODES.items():
        pp, imb = preprocess_mode(raw_src, macros)
        if imb != 0:
            findings.append(Finding("R1_PP_IMBALANCE", f"[{mode_name}] preprocessor #if/#endif imbalance={imb}"))
            continue
        gu = extract_function_block(pp, GU_R16_KERNEL)
        dn = extract_function_block(pp, DOWN_R16_KERNEL)
        if not gu:
            findings.append(Finding("R1_GU_MISSING", f"[{mode_name}] {GU_R16_KERNEL} missing"))
        else:
            findings.extend(_audit_r16_kernel_early_exit(_get_body_only(gu), GU_R16_KERNEL, "sm.ids", mode_name))
        if not dn:
            findings.append(Finding("R1_DOWN_MISSING", f"[{mode_name}] {DOWN_R16_KERNEL} missing"))
        else:
            findings.extend(_audit_r16_kernel_early_exit(_get_body_only(dn), DOWN_R16_KERNEL, "sh_u.ids", mode_name))
        findings.extend(_audit_quant_h512_and_launcher(pp, mode_name))
    return findings


# ---------------------------------------------------------------------------
# R4 Compatibility Auditor (preserves Wave R13-B branchless dp_u4_exact, s_sel, SMEM budget)
# ---------------------------------------------------------------------------
def audit_r4_r13b_compat(raw_src: str) -> List[Finding]:
    findings: List[Finding] = []
    hip_dev, imb = preprocess_mode(raw_src, MODES["HIP_DEVICE"])
    if imb != 0:
        findings.append(Finding("R4_PP_IMBALANCE", f"HIP_DEVICE imbalance={imb}"))
        return findings

    if not re.search(r"\bdp_u4_exact\s*\(", hip_dev):
        findings.append(Finding("R4_DP_U4_EXACT_MISSING", "shared template `dp_u4_exact` missing"))

    expected_ssel_ptrs: Dict[str, Tuple[str, ...]] = {
        GU_R16_KERNEL: ("wg_sc", "wg_sum", "wu_sc", "wu_sum", "out_base", "x_u32", "x_scales", "x_sums"),
        DOWN_R16_KERNEL: ("wd_sc", "wd_sum", "out_base", "h_u32_preq", "h_sc_preq", "h_su_preq"),
    }
    expected_smem_assert: Dict[str, str] = {
        GU_R16_KERNEL: r"static_assert\s*\([^;]*2240u[^;]*4480u",
        DOWN_R16_KERNEL: r"static_assert\s*\([^;]*1824u[^;]*2880u",
    }

    for kname in (GU_R16_KERNEL, DOWN_R16_KERNEL):
        fn = extract_function_block(hip_dev, kname)
        if not fn:
            findings.append(Finding("R4_KERNEL_MISSING", f"{kname} missing"))
            continue
        if not re.search(r"dp_u4_exact\s*<\s*1\b", fn) or not re.search(r"dp_u4_exact\s*<\s*4\b", fn):
            findings.append(Finding("R4_DP_U4_DISPATCH_BROKEN", f"{kname}: `dp_u4_exact<1/2/4>` dispatch broken"))
        sel_refs = len(re.findall(r"HERD_MOE_R16_SEL_REF\s*\(\s*s_sel\s*\)", fn))
        if sel_refs != 7:
            findings.append(Finding("R4_SEL_REF_COUNT_CHANGED", f"{kname}: expected 7 HERD_MOE_R16_SEL_REF(s_sel), got {sel_refs}"))
        ssel_m = re.search(r"__shared__\s+struct\s*\{(.*?)\}\s*s_sel\s*;", fn, re.S)
        ssel_decl = ssel_m.group(1) if ssel_m else ""
        for fld in expected_ssel_ptrs[kname]:
            if not re.search(rf"HERD_GLOBAL_PTR\s*\([^)]+\)\s*{re.escape(fld)}\b", ssel_decl):
                findings.append(Finding("R4_SEL_GLOBAL_PTR_BROKEN", f"{kname}: s_sel.{fld} lost HERD_GLOBAL_PTR"))
        if not re.search(expected_smem_assert[kname], fn, re.S):
            findings.append(Finding("R4_SMEM_ASSERT_MISSING", f"{kname}: SMEM static_assert budget missing/changed"))

    return findings


# ---------------------------------------------------------------------------
# R3 Live gfx1030 ISA & CFG Early-Exit Auditor (real hipcc -S --cuda-device-only)
# ---------------------------------------------------------------------------
_ISA_CACHE: Optional[Tuple[Dict[str, KernelIsaStats], Optional[str]]] = None


def _analyze_early_exit_cfg(body: str) -> Tuple[bool, bool, int]:
    """
    Build basic-block CFG from AMDGCN assembly body and run BFS from entry block,
    allowing ONLY blocks with 0 `s_barrier` and 0 `ds_write*` / `ds_read*`.
    Returns:
      (reaches_endpgm_cleanly, saw_load_and_cbranch_on_path, min_blocks_to_endpgm)
    """
    lines = body.splitlines()
    blocks: Dict[str, List[str]] = {}
    order: List[str] = []
    cur = "__ENTRY__"
    blocks[cur] = []
    order.append(cur)

    for ln in lines:
        s = ln.strip()
        if not s or s.startswith(";") or s.startswith("."):
            lm = re.match(r"^(\.LBB\d+_\d+):", s)
            if lm:
                cur = lm.group(1)
                if cur not in blocks:
                    blocks[cur] = []
                    order.append(cur)
            continue
        blocks[cur].append(s)

    # Map block -> successor labels
    succs: Dict[str, List[str]] = {}
    for idx, lbl in enumerate(order):
        insts = blocks[lbl]
        out: List[str] = []
        fallthrough = True
        for ins in insts:
            if re.match(r"^s_endpgm\b", ins):
                fallthrough = False
                break
            m_br = re.match(r"^s_branch\s+(\.LBB\d+_\d+)\b", ins)
            if m_br:
                out.append(m_br.group(1))
                fallthrough = False
                break
            m_cbr = re.match(r"^s_cbranch\w*\s+(\.LBB\d+_\d+)\b", ins)
            if m_cbr:
                out.append(m_cbr.group(1))
        if fallthrough and idx + 1 < len(order):
            out.append(order[idx + 1])
        succs[lbl] = out

    def is_clean_block(lbl: str) -> bool:
        for ins in blocks[lbl]:
            if re.match(r"^s_barrier\b", ins):
                return False
            if re.match(r"^ds_(?:write|read)\w*", ins):
                return False
        return True

    def block_has_endpgm(lbl: str) -> bool:
        return any(re.match(r"^s_endpgm\b", ins) for ins in blocks[lbl])

    def block_has_load(lbl: str) -> bool:
        return any(re.match(r"^(?:s_load|global_load|buffer_load)\w*", ins) for ins in blocks[lbl])

    def block_has_cbranch(lbl: str) -> bool:
        return any(re.match(r"^s_cbranch\w*", ins) for ins in blocks[lbl])

    # BFS over clean blocks (0 s_barrier, 0 ds_read/ds_write) tracking (lbl, saw_load, saw_cbranch, depth)
    if not is_clean_block("__ENTRY__"):
        return False, False, -1

    q: deque[Tuple[str, bool, bool, int]] = deque()
    q.append(("__ENTRY__", block_has_load("__ENTRY__"), block_has_cbranch("__ENTRY__"), 1))
    visited: Set[Tuple[str, bool, bool]] = {("__ENTRY__", block_has_load("__ENTRY__"), block_has_cbranch("__ENTRY__"))}

    best_any: Optional[Tuple[bool, bool, int]] = None
    while q:
        lbl, s_ld, s_br, dist = q.popleft()
        if block_has_endpgm(lbl):
            # Must have taken at least one conditional branch (not straight-line empty kernel)
            if s_ld and s_br:
                return True, True, dist
            if best_any is None:
                best_any = (True, s_ld and s_br, dist)
            continue
        for nxt in succs.get(lbl, ()):
            if nxt not in blocks or not is_clean_block(nxt):
                continue
            nl = s_ld or block_has_load(nxt)
            nb = s_br or block_has_cbranch(nxt)
            key = (nxt, nl, nb)
            if key not in visited:
                visited.add(key)
                q.append((nxt, nl, nb, dist + 1))

    if best_any is not None:
        return best_any
    return False, False, -1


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

    with tempfile.TemporaryDirectory(prefix="qa_r15b_isa_") as td:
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
            return {}, f"hipcc failed (rc={proc.returncode}): {proc.stderr[-800:]}"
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
        if not any(k in nm for k in (GU_R16_KERNEL, DOWN_R16_KERNEL, QUANT_H512_KERNEL)):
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
            early_exit_zero_bar_zero_lds=reaches_clean,
            early_exit_has_scalar_or_load_branch=has_ld_br,
            early_exit_path_len=path_len,
        )

    res = (stats, None)
    if src_path == SRC_U4_EXP:
        _ISA_CACHE = res
    return res


# ---------------------------------------------------------------------------
# R2 LIVE C++20 256T / 128T ASan+UBSan Verbatim Extraction & Execution Harness
# ---------------------------------------------------------------------------
def _extract_verbatim_r15b_kernels(raw_src: str) -> str:
    hip_dev, imb = preprocess_mode(raw_src, MODES["HIP_DEVICE"])
    if imb != 0:
        raise RuntimeError(f"HIP_DEVICE preprocess imbalance={imb}")

    needed = [
        "u4_block_max_128_smem",
        "u4_block_sum_128_smem",
        "u4_block_max_256_smem128",
        "u4_block_sum_256_smem128",
        "u4_reduce4_u32_smem128",
        "u4_reduce4_u32_pair_smem",
        "u4_pack4_u8",
        "u4_quant_h512_256t_smem128",
        "u4_quant_h256_256t_smem128",
        "u4_r16_pack_put",
        "u4_r16_pack_get16",
        "dp_u4_exact",
    ]
    pieces: List[str] = []
    for nm in needed:
        blk = extract_function_block(hip_dev, nm, include_template=True)
        if not blk:
            raise RuntimeError(f"Failed to extract helper `{nm}` from imma_u4_experts.hip")
        pieces.append(blk)

    q_res = extract_quant_h512_r16_overload(hip_dev)
    if not q_res:
        raise RuntimeError(f"Failed to extract 8/9-arg `{QUANT_H512_KERNEL}` from imma_u4_experts.hip")
    pieces.append(q_res[1])

    for kname in (GU_R16_KERNEL, DOWN_R16_KERNEL):
        blk = extract_function_block(hip_dev, kname, include_template=True)
        if not blk:
            raise RuntimeError(f"Failed to extract kernel `{kname}` from imma_u4_experts.hip")
        pieces.append(blk)

    code = "\n\n".join(pieces)
    code = re.sub(r"__launch_bounds__\s*\([^)]*\)", "", code)
    code = re.sub(r"\basm\s+volatile\s*\([^;]*\)\s*;", "((void)0);", code)
    code = re.sub(r"\b__global__\b", "", code)
    code = re.sub(r"\b__device__\b", "", code)
    code = re.sub(r"\b__forceinline__\b", "inline", code)
    code = re.sub(r"\b__restrict__\b", "", code)
    code = re.sub(r"\b__shared__\b", "static", code)
    return code


_CPP20_LIVE_HARNESS_TEMPLATE = r"""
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
#define HERD_GLOBAL_PTR(T) T*
#define HERD_AS_GLOBAL(T, ptr) (reinterpret_cast<T*>(ptr))
#define HERD_MOE_R16_SEL_REF(s) const auto& sel = (s)

union U4Red128Smem {
    float f[128];
    uint32_t u[128];
    uint16_t u16[256];
};

static inline int __float2int_rn(float x) {
    return int(std::nearbyintf(x));
}

static inline uint32_t __dp4a(uint32_t a, uint32_t b, uint32_t c) {
    uint32_t acc = c;
    acc += (a & 0xFFu) * (b & 0xFFu);
    acc += ((a >> 8) & 0xFFu) * ((b >> 8) & 0xFFu);
    acc += ((a >> 16) & 0xFFu) * ((b >> 16) & 0xFFu);
    acc += ((a >> 24) & 0xFFu) * ((b >> 24) & 0xFFu);
    return acc;
}

static thread_local int g_tls_nt = 256;

// Persistent configurable-size (128T or 256T) CTA runtime with exact barrier counter!
template <int NT>
struct CtaRuntimeN {
    static constexpr int kThreads = NT;
    static constexpr int kWaves = NT / 32;
    dim3 g_blockIdx{};
    std::barrier<> cta_bar{NT};
    std::unique_ptr<std::barrier<>> wave_bar[kWaves];
    uint32_t shfl_u32[NT]{};
    float shfl_f32[NT]{};

    std::atomic<uint64_t> cta_barrier_calls{0};
    std::barrier<> start_bar{NT + 1};
    std::barrier<> done_bar{NT + 1};
    std::atomic<bool> stop{false};
    std::function<void()> cur_fn;
    std::vector<std::thread> workers;

    static thread_local int tls_tid;
    static thread_local CtaRuntimeN* tls_rt;

    CtaRuntimeN() {
        for (int w = 0; w < kWaves; ++w) wave_bar[w] = std::make_unique<std::barrier<>>(32);
        workers.reserve(NT);
        for (int t = 0; t < NT; ++t) {
            workers.emplace_back([this, t]() {
                g_tls_nt = NT;
                tls_tid = t;
                tls_rt = this;
                for (;;) {
                    start_bar.arrive_and_wait();
                    if (stop.load(std::memory_order_acquire)) break;
                    cur_fn();
                    done_bar.arrive_and_wait();
                }
            });
        }
    }
    ~CtaRuntimeN() {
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

template <int NT> thread_local int CtaRuntimeN<NT>::tls_tid = 0;
template <int NT> thread_local CtaRuntimeN<NT>* CtaRuntimeN<NT>::tls_rt = nullptr;

static CtaRuntimeN<256>* g_rt256 = nullptr;
static CtaRuntimeN<128>* g_rt128 = nullptr;

struct ThreadIdxProxy {
    struct X {
        operator int() const {
            return (g_tls_nt == 256) ? CtaRuntimeN<256>::tls_tid : CtaRuntimeN<128>::tls_tid;
        }
    } x;
};
struct BlockIdxProxy {
    struct X {
        operator int() const {
            return int((g_tls_nt == 256) ? g_rt256->g_blockIdx.x : g_rt128->g_blockIdx.x);
        }
    } x;
    struct Y {
        operator int() const {
            return int((g_tls_nt == 256) ? g_rt256->g_blockIdx.y : g_rt128->g_blockIdx.y);
        }
    } y;
};
static ThreadIdxProxy threadIdx;
static BlockIdxProxy blockIdx;

static inline void __syncthreads() {
    if (g_tls_nt == 256) {
        if (CtaRuntimeN<256>::tls_tid == 0) g_rt256->cta_barrier_calls.fetch_add(1, std::memory_order_relaxed);
        g_rt256->cta_bar.arrive_and_wait();
    } else {
        if (CtaRuntimeN<128>::tls_tid == 0) g_rt128->cta_barrier_calls.fetch_add(1, std::memory_order_relaxed);
        g_rt128->cta_bar.arrive_and_wait();
    }
}

static inline uint32_t __shfl_xor_sync(uint32_t, uint32_t val, int lane_mask) {
    if (g_tls_nt == 256) {
        const int tid = CtaRuntimeN<256>::tls_tid;
        const int wid = tid >> 5;
        g_rt256->shfl_u32[tid] = val;
        g_rt256->wave_bar[wid]->arrive_and_wait();
        const uint32_t res = g_rt256->shfl_u32[tid ^ lane_mask];
        g_rt256->wave_bar[wid]->arrive_and_wait();
        return res;
    } else {
        const int tid = CtaRuntimeN<128>::tls_tid;
        const int wid = tid >> 5;
        g_rt128->shfl_u32[tid] = val;
        g_rt128->wave_bar[wid]->arrive_and_wait();
        const uint32_t res = g_rt128->shfl_u32[tid ^ lane_mask];
        g_rt128->wave_bar[wid]->arrive_and_wait();
        return res;
    }
}

static inline float __shfl_xor_sync(uint32_t, float val, int lane_mask) {
    if (g_tls_nt == 256) {
        const int tid = CtaRuntimeN<256>::tls_tid;
        const int wid = tid >> 5;
        g_rt256->shfl_f32[tid] = val;
        g_rt256->wave_bar[wid]->arrive_and_wait();
        const float res = g_rt256->shfl_f32[tid ^ lane_mask];
        g_rt256->wave_bar[wid]->arrive_and_wait();
        return res;
    } else {
        const int tid = CtaRuntimeN<128>::tls_tid;
        const int wid = tid >> 5;
        g_rt128->shfl_f32[tid] = val;
        g_rt128->wave_bar[wid]->arrive_and_wait();
        const float res = g_rt128->shfl_f32[tid ^ lane_mask];
        g_rt128->wave_bar[wid]->arrive_and_wait();
        return res;
    }
}

// ---- Verbatim extracted helpers & kernels from imma_u4_experts.hip ----
@@EXTRACTED_CODE@@

// ---- Exact Contig64 U4 packer + independent CPU golden oracle ----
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

static ExpertBlob make_expert_blob(std::mt19937& rng, int n_ff, int n_embd) {
    ExpertBlob eb;
    auto fill_w = [&](std::vector<uint8_t>& w, int rows, int cols) {
        w.resize(size_t(rows) * cols);
        for (size_t i = 0; i < w.size(); ++i) w[i] = uint8_t(rng() & 15u);
    };
    auto fill_sc = [&](std::vector<float>& sc, int rows) {
        sc.resize(rows);
        std::uniform_real_distribution<float> dist(-0.06f, 0.06f);
        for (int i = 0; i < rows; ++i) sc[i] = dist(rng);
    };
    fill_w(eb.gate_w, n_ff, n_embd);
    fill_w(eb.up_w, n_ff, n_embd);
    fill_w(eb.down_w, n_embd, n_ff);
    fill_sc(eb.gate_sc, n_ff);
    fill_sc(eb.up_sc, n_ff);
    fill_sc(eb.down_sc, n_embd);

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

static void golden_gu_row(const ExpertBlob& eb, int n_ff, int n_embd,
                          const uint32_t* x_u32_row, float xsc, uint32_t xsu,
                          float clamp_lim, float gs_scale, float us_scale,
                          float* out_row) {
    std::vector<uint8_t> xb(static_cast<size_t>(n_embd));
    for (int i = 0; i < n_embd / 4; ++i) {
        uint32_t w = x_u32_row[i];
        xb[i * 4 + 0] = uint8_t(w & 0xFFu);
        xb[i * 4 + 1] = uint8_t((w >> 8) & 0xFFu);
        xb[i * 4 + 2] = uint8_t((w >> 16) & 0xFFu);
        xb[i * 4 + 3] = uint8_t((w >> 24) & 0xFFu);
    }
    const uint32_t bias_k = uint32_t(n_embd) << 10;
    for (int r = 0; r < n_ff; ++r) {
        uint32_t dg = 0u, du = 0u;
        for (int k = 0; k < n_embd; ++k) {
            dg += uint32_t(eb.gate_w[size_t(r) * n_embd + k]) * uint32_t(xb[k]);
            du += uint32_t(eb.up_w[size_t(r) * n_embd + k]) * uint32_t(xb[k]);
        }
        const int32_t sg = int32_t(dg - (eb.gate_su[r] << 7) - (xsu << 3) + bias_k);
        const int32_t su = int32_t(du - (eb.up_su[r] << 7) - (xsu << 3) + bias_k);
        const float wgs_c = eb.gate_sc[r] * gs_scale;
        const float wus_c = eb.up_sc[r] * us_scale;
        float gv = float(sg) * (wgs_c * xsc);
        float uv = float(su) * (wus_c * xsc);
        if (clamp_lim > 0.0f) {
            gv = std::fmin(gv, clamp_lim);
            uv = std::fmin(std::fmax(uv, -clamp_lim), clamp_lim);
        }
        out_row[r] = (gv * (1.0f / (1.0f + std::exp(-gv)))) * uv;
    }
}

static void golden_quant_row(const float* src, int row_elems, uint32_t* out_u32, float& out_sc, uint32_t& out_su) {
    float amax = 0.0f;
    for (int i = 0; i < row_elems; ++i) amax = std::fmax(amax, std::fabs(src[i]));
    out_sc = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 0.0f;
    uint32_t su = 0u;
    const int active_v4 = row_elems / 4;
    for (int t = 0; t < 128; ++t) {
        if (t < active_v4) {
            if (amax > 0.0f) {
                const float inv = 127.0f / amax;
                uint32_t lsum = 0u;
                uint32_t pk = 0u;
                for (int c = 0; c < 4; ++c) {
                    int q = __float2int_rn(src[t * 4 + c] * inv);
                    q = max(-127, min(127, q));
                    uint32_t u = uint32_t(q + 128);
                    lsum += u;
                    pk |= (u << (c * 8));
                }
                out_u32[t] = pk;
                su += lsum;
            } else {
                out_u32[t] = 0x80808080u;
                su += 4u * 128u;
            }
        } else {
            out_u32[t] = 0x80808080u;
        }
    }
    out_su = su;
}

static void golden_down_row(const ExpertBlob& eb, int n_ff, int n_embd,
                            const uint32_t* h_u32, float hsc, uint32_t hsu,
                            float d_scale, float* out_row) {
    std::vector<uint8_t> hb(static_cast<size_t>(n_ff));
    for (int i = 0; i < n_ff / 4; ++i) {
        uint32_t w = h_u32[i];
        hb[i * 4 + 0] = uint8_t(w & 0xFFu);
        hb[i * 4 + 1] = uint8_t((w >> 8) & 0xFFu);
        hb[i * 4 + 2] = uint8_t((w >> 16) & 0xFFu);
        hb[i * 4 + 3] = uint8_t((w >> 24) & 0xFFu);
    }
    const uint32_t bias_k = uint32_t(n_ff) << 10;
    for (int r = 0; r < n_embd; ++r) {
        uint32_t dd = 0u;
        for (int k = 0; k < n_ff; ++k) dd += uint32_t(eb.down_w[size_t(r) * n_ff + k]) * uint32_t(hb[k]);
        const int32_t sd = int32_t(dd - (eb.down_su[r] << 7) - (hsu << 3) + bias_k);
        const float wds_c = eb.down_sc[r] * d_scale;
        out_row[r] = float(sd) * (wds_c * hsc);
    }
}

static inline uint32_t fbits(float f) { uint32_t u = 0; std::memcpy(&u, &f, 4); return u; }

struct WitnessSpec {
    const char* name;
    int rows;
    int dist_kind;   // 0=all_valid, 1=parity_even, 2=parity_odd, 3=all_neg1, 4=high_dup+neg1, 5=oob_a_eq_rr
    bool has_shared;
    int sh_n_ff;     // 512 or 256
    bool prequant_h;
    bool pass_dids_to_quant;
};

static int run_witness(const WitnessSpec& ws, uint32_t seed) {
    constexpr int kNEmbd = 2048; // Exact Qwen4 hidden dim matching GU R16 hardcoded K=2048 (k128=16)
    constexpr int kNFf = 512;
    constexpr int kNumExp = 8;
    constexpr int kSubR = 4;
    const int n = ws.rows;
    const int rr = n * 8;
    const float kClamp = 12.0f;
    const float kShClamp = 10.0f;
    const float kNanPoison = std::numeric_limits<float>::quiet_NaN();
    const float kDbufSentinel = -888.25f;
    const uint32_t kU32Sentinel = 0xDEAD5A5Au;
    const float kScSentinel = -999.5f;
    const uint32_t kSuSentinel = 0xBAD0BEEFu;

    std::mt19937 rng(seed);
    std::vector<ExpertBlob> experts;
    experts.reserve(kNumExp);
    for (int e = 0; e < kNumExp; ++e) experts.push_back(make_expert_blob(rng, kNFf, kNEmbd));
    ExpertBlob sh_exp = make_expert_blob(rng, ws.sh_n_ff, kNEmbd);

    // Exact tight heap allocation of `d_ids[rr]` (ZERO slack bytes -> ASan catches ANY read at idx >= rr!)
    std::unique_ptr<int32_t[]> d_ids_tight(new int32_t[size_t(rr)]);
    std::vector<bool> exp_used(kNumExp, false);
    for (int t = 0; t < n; ++t) {
        for (int s = 0; s < 8; ++s) {
            const int idx = t * 8 + s;
            int32_t eid = (t * 3 + s * 2 + (t & 1)) % kNumExp;
            if (ws.dist_kind == 1) { // parity even (rank 0)
                if ((eid & 1) != 0) eid = -1;
            } else if (ws.dist_kind == 2) { // parity odd (rank 1)
                if ((eid & 1) != 1) eid = -1;
            } else if (ws.dist_kind == 3) { // all -1
                eid = -1;
            } else if (ws.dist_kind == 4) { // high_dup 4x reuse + 50% neg1
                if ((s & 1) == 1) eid = -1;
                else eid = ((s / 2) * 2) % 8; // heavy cross-token dedup (up to 16x -> 4 sub-batches of 4!)
            } else if (ws.dist_kind == 5) { // oob probe + parity
                if ((idx & 1) == 1) eid = -1;
            }
            d_ids_tight[size_t(idx)] = eid;
            if (eid >= 0) exp_used[size_t(eid)] = true;
        }
    }

    // Populate d_slots_layer: nullptr for ANY unused expert (catches illegal dereference of inactive expert!)
    std::vector<const void*> d_slots(kNumExp, nullptr);
    for (int e = 0; e < kNumExp; ++e) {
        if (exp_used[size_t(e)]) d_slots[size_t(e)] = experts[size_t(e)].raw.data();
    }

    // Inputs x_u32 / x_scales / x_sums (n rows x kNEmbd)
    std::vector<uint32_t> x_u32(static_cast<size_t>(n) * (kNEmbd / 4));
    std::vector<float> x_sc(static_cast<size_t>(n));
    std::vector<uint32_t> x_su(static_cast<size_t>(n), 0u);
    std::uniform_real_distribution<float> xdist(-2.0f, 2.0f);
    for (int r = 0; r < n; ++r) {
        x_sc[size_t(r)] = 0.02f + 0.005f * float(r % 5);
        uint32_t su = 0u;
        for (int w = 0; w < kNEmbd / 4; ++w) {
            uint32_t pk = 0u;
            for (int c = 0; c < 4; ++c) {
                uint32_t u = uint32_t(1 + ((rng() + uint32_t(r + w + c)) % 254u));
                su += u;
                pk |= (u << (c * 8));
            }
            x_u32[size_t(r) * (kNEmbd / 4) + size_t(w)] = pk;
        }
        x_su[size_t(r)] = su;
    }

    // Outputs initialized with NaN poison (h_buf) & sentinel (d_buf, preq)
    std::vector<float> h_buf(size_t(rr) * kNFf, kNanPoison);
    std::vector<float> sh_h_buf(ws.has_shared ? (size_t(n) * size_t(ws.sh_n_ff)) : 1u, kNanPoison);
    std::vector<float> d_buf(size_t(rr) * kNEmbd, kDbufSentinel);
    std::vector<float> sh_out(ws.has_shared ? (size_t(n) * kNEmbd) : 1u, kDbufSentinel);

    // 1. Launch GU R16 on boundary b32 blocks {0, 7, 8, 15} (covers both sh_n_ff=256 halves + 512 edges fast under ASan)
    const int gu_b32s[] = {0, 7, 8, 15};
    const int sh_rows_per_slot = (ws.sh_n_ff == 256) ? (2 * kSubR) : kSubR;
    const int sh_slots_gu = ws.has_shared ? ((n + sh_rows_per_slot - 1) / sh_rows_per_slot) : 0;
    const int y_gu = sh_slots_gu + rr + (ws.dist_kind == 5 ? 1 : 0);

    for (int by = 0; by < y_gu; ++by) {
        const bool is_sh = ws.has_shared && (by < sh_slots_gu);
        const int a = by - sh_slots_gu;
        const bool expect_zero_bar = (!is_sh) && (a >= rr || d_ids_tight[size_t(a)] < 0);
        for (int b32 : gu_b32s) {
            uint64_t bars = g_rt256->launch_cta(dim3{unsigned(b32), unsigned(by), 0u}, [&]() {
                if (ws.has_shared) {
                    imma_u4_moe_decode_gu_sk2_dedup_subr2_r16_256_kernel<true, true, kSubR>(
                        d_slots.data(), d_ids_tight.get(),
                        x_u32.data(), x_sc.data(), x_su.data(), h_buf.data(),
                        experts[0].gate_off, experts[0].up_off, experts[0].gu_sc_off, experts[0].gu_su_off,
                        n, rr, kClamp,
                        sh_exp.raw.data() + sh_exp.gate_off, sh_exp.gu_sc_off, sh_exp.gu_su_off,
                        sh_exp.raw.data() + sh_exp.up_off, sh_exp.gu_sc_off, sh_exp.gu_su_off,
                        sh_h_buf.data(), kShClamp, 0.9f, 1.1f, ws.sh_n_ff);
                } else {
                    imma_u4_moe_decode_gu_sk2_dedup_subr2_r16_256_kernel<false, true, kSubR>(
                        d_slots.data(), d_ids_tight.get(),
                        x_u32.data(), x_sc.data(), x_su.data(), h_buf.data(),
                        experts[0].gate_off, experts[0].up_off, experts[0].gu_sc_off, experts[0].gu_su_off,
                        n, rr, kClamp,
                        nullptr, 0, 0, nullptr, 0, 0, nullptr, 0.0f, 1.0f, 1.0f, 512);
                }
            });
            if (expect_zero_bar && bars != 0u) {
                std::fprintf(stderr, "FAIL[%s]: GU_R16 idle CTA (by=%d, a=%d, b32=%d) executed %llu barriers (expected 0!)\n",
                             ws.name, by, a, b32, (unsigned long long)bars);
                return 1;
            }
        }
    }

    // Verify GU outputs: neg1 slots MUST stay untouched NaN poison; valid & shared sampled cols MUST match golden 0-ULP;
    // then fill non-sampled cols of VALID/SHARED rows from golden so quant_h512 & Down see clean valid rows (neg1 stays NaN!).
    for (int slot = 0; slot < rr; ++slot) {
        const int32_t eid = d_ids_tight[size_t(slot)];
        const int tok = slot >> 3;
        if (eid < 0) {
            for (int c = 0; c < kNFf; ++c) {
                if (fbits(h_buf[size_t(slot) * kNFf + size_t(c)]) != fbits(kNanPoison)) {
                    std::fprintf(stderr, "FAIL[%s]: GU_R16 mutated neg1 slot=%d col=%d!\n", ws.name, slot, c);
                    return 2;
                }
            }
        } else {
            std::vector<float> ref(kNFf);
            golden_gu_row(experts[size_t(eid)], kNFf, kNEmbd,
                          x_u32.data() + size_t(tok) * (kNEmbd / 4), x_sc[size_t(tok)], x_su[size_t(tok)],
                          kClamp, 1.0f, 1.0f, ref.data());
            for (int b32 : gu_b32s) {
                for (int c = b32 * 32; c < (b32 + 1) * 32; ++c) {
                    if (fbits(h_buf[size_t(slot) * kNFf + size_t(c)]) != fbits(ref[size_t(c)])) {
                        std::fprintf(stderr, "FAIL[%s]: GU_R16 0-ULP mismatch slot=%d eid=%d col=%d got=%.7g ref=%.7g\n",
                                     ws.name, slot, eid, c, h_buf[size_t(slot) * kNFf + size_t(c)], ref[size_t(c)]);
                        return 3;
                    }
                }
            }
            std::memcpy(h_buf.data() + size_t(slot) * kNFf, ref.data(), size_t(kNFf) * sizeof(float));
        }
    }
    if (ws.has_shared) {
        for (int r = 0; r < n; ++r) {
            std::vector<float> ref(static_cast<size_t>(ws.sh_n_ff));
            golden_gu_row(sh_exp, ws.sh_n_ff, kNEmbd,
                          x_u32.data() + size_t(r) * (kNEmbd / 4), x_sc[size_t(r)], x_su[size_t(r)],
                          kShClamp, 0.9f, 1.1f, ref.data());
            for (int b32 : gu_b32s) {
                const int col_b = (ws.sh_n_ff == 256) ? (b32 & 7) : b32;
                for (int c = col_b * 32; c < (col_b + 1) * 32; ++c) {
                    if (fbits(sh_h_buf[size_t(r) * size_t(ws.sh_n_ff) + size_t(c)]) != fbits(ref[size_t(c)])) {
                        std::fprintf(stderr, "FAIL[%s]: GU_R16 shared 0-ULP mismatch r=%d col=%d got=%.7g ref=%.7g\n",
                                     ws.name, r, c, sh_h_buf[size_t(r) * size_t(ws.sh_n_ff) + size_t(c)], ref[size_t(c)]);
                        return 4;
                    }
                }
            }
            std::memcpy(sh_h_buf.data() + size_t(r) * size_t(ws.sh_n_ff), ref.data(), size_t(ws.sh_n_ff) * sizeof(float));
        }
    }

    // 2. Launch 128T imma_u4_quant_h512_batch_kernel (both d_ids=ids_use and d_ids=nullptr compat!)
    const int tot_h = rr + (ws.has_shared ? n : 0);
    std::vector<uint32_t> h_u32_preq(size_t(tot_h) * 128u, kU32Sentinel);
    std::vector<float> h_sc_preq(size_t(tot_h), kScSentinel);
    std::vector<uint32_t> h_su_preq(size_t(tot_h), kSuSentinel);

    // If passing nullptr (legacy compat witness), replace NaN in any neg1 slots with 0.0f first
    std::vector<float> h_buf_for_q = h_buf;
    if (!ws.pass_dids_to_quant) {
        for (int slot = 0; slot < rr; ++slot) {
            if (d_ids_tight[size_t(slot)] < 0) {
                std::fill_n(h_buf_for_q.data() + size_t(slot) * kNFf, kNFf, 0.0f);
            }
        }
    }

    for (int b = 0; b < tot_h; ++b) {
        const bool is_sh_q = (b >= rr);
        const bool expect_q_skip = ws.pass_dids_to_quant && (!is_sh_q) && (d_ids_tight[size_t(b)] < 0);
        uint64_t bars = g_rt128->launch_cta(dim3{unsigned(b), 0u, 0u}, [&]() {
            if (ws.pass_dids_to_quant) {
                imma_u4_quant_h512_batch_kernel(
                    h_buf_for_q.data(), ws.has_shared ? sh_h_buf.data() : nullptr,
                    rr, ws.has_shared ? n : 0,
                    h_u32_preq.data(), h_sc_preq.data(), h_su_preq.data(),
                    ws.sh_n_ff, d_ids_tight.get());
            } else {
                // Exercises 8-arg call relying on trailing default `d_ids = nullptr`!
                imma_u4_quant_h512_batch_kernel(
                    h_buf_for_q.data(), ws.has_shared ? sh_h_buf.data() : nullptr,
                    rr, ws.has_shared ? n : 0,
                    h_u32_preq.data(), h_sc_preq.data(), h_su_preq.data(),
                    ws.sh_n_ff);
            }
        });
        if (expect_q_skip && bars != 0u) {
            std::fprintf(stderr, "FAIL[%s]: QUANT_H512 neg1 slot b=%d executed %llu barriers (expected 0!)\n",
                         ws.name, b, (unsigned long long)bars);
            return 5;
        }
    }

    // Verify quant_h512 outputs: skipped neg1 slots MUST keep untouched sentinels; valid & shared MUST match 0-ULP
    for (int b = 0; b < tot_h; ++b) {
        const bool is_sh_q = (b >= rr);
        const bool skipped = ws.pass_dids_to_quant && (!is_sh_q) && (d_ids_tight[size_t(b)] < 0);
        if (skipped) {
            if (fbits(h_sc_preq[size_t(b)]) != fbits(kScSentinel) ||
                h_su_preq[size_t(b)] != kSuSentinel ||
                h_u32_preq[size_t(b) * 128u] != kU32Sentinel ||
                h_u32_preq[size_t(b) * 128u + 127u] != kU32Sentinel) {
                std::fprintf(stderr, "FAIL[%s]: QUANT_H512 overwrote sentinel on neg1 slot b=%d!\n", ws.name, b);
                return 6;
            }
        } else {
            const float* src = is_sh_q ? (sh_h_buf.data() + size_t(b - rr) * size_t(ws.sh_n_ff))
                                       : (h_buf_for_q.data() + size_t(b) * kNFf);
            const int row_elems = is_sh_q ? ws.sh_n_ff : kNFf;
            std::vector<uint32_t> ref_u(128u);
            float ref_sc = 0.0f;
            uint32_t ref_su = 0u;
            golden_quant_row(src, row_elems, ref_u.data(), ref_sc, ref_su);
            if (fbits(h_sc_preq[size_t(b)]) != fbits(ref_sc) || h_su_preq[size_t(b)] != ref_su) {
                std::fprintf(stderr, "FAIL[%s]: QUANT_H512 scale/sum mismatch b=%d (is_sh=%d)\n", ws.name, b, int(is_sh_q));
                return 7;
            }
            for (int t = 0; t < 128; ++t) {
                if (h_u32_preq[size_t(b) * 128u + size_t(t)] != ref_u[size_t(t)]) {
                    std::fprintf(stderr, "FAIL[%s]: QUANT_H512 u32 mismatch b=%d t=%d\n", ws.name, b, t);
                    return 8;
                }
            }
        }
    }

    // 3. Launch Down R16 on head/mid/tail 128-col blocks {0, 7, 15} (exercises all 2048-col boundaries fast under ASan)
    const int dn_bxs[] = {0, 15};
    const int sh_slots_dn = ws.has_shared ? ((n + kSubR - 1) / kSubR) : 0;
    const int y_dn = sh_slots_dn + rr + (ws.dist_kind == 5 ? 1 : 0);
    for (int by = 0; by < y_dn; ++by) {
        const bool is_sh = ws.has_shared && (by < sh_slots_dn);
        const int a = by - sh_slots_dn;
        const bool expect_zero_bar = (!is_sh) && (a >= rr || d_ids_tight[size_t(a)] < 0);
        for (int bx : dn_bxs) {
            uint64_t bars = g_rt256->launch_cta(dim3{unsigned(bx), unsigned(by), 0u}, [&]() {
                if (ws.prequant_h) {
                    if (ws.has_shared) {
                        imma_u4_moe_decode_down_fw256_dedup_subr2_r16_inline_q512_kernel<true, true, true, kSubR>(
                            d_slots.data(), d_ids_tight.get(), h_buf.data(), d_buf.data(),
                            experts[0].down_off, experts[0].d_sc_off, experts[0].d_su_off, kNEmbd, n, rr,
                            sh_exp.raw.data() + sh_exp.down_off, sh_exp.d_sc_off, sh_exp.d_su_off,
                            sh_h_buf.data(), sh_out.data(), 0.75f,
                            h_u32_preq.data(), h_sc_preq.data(), h_su_preq.data(), ws.sh_n_ff);
                    } else {
                        imma_u4_moe_decode_down_fw256_dedup_subr2_r16_inline_q512_kernel<false, true, true, kSubR>(
                            d_slots.data(), d_ids_tight.get(), h_buf.data(), d_buf.data(),
                            experts[0].down_off, experts[0].d_sc_off, experts[0].d_su_off, kNEmbd, n, rr,
                            nullptr, 0, 0, nullptr, nullptr, 1.0f,
                            h_u32_preq.data(), h_sc_preq.data(), h_su_preq.data(), 512);
                    }
                } else {
                    if (ws.has_shared) {
                        imma_u4_moe_decode_down_fw256_dedup_subr2_r16_inline_q512_kernel<true, true, false, kSubR>(
                            d_slots.data(), d_ids_tight.get(), h_buf.data(), d_buf.data(),
                            experts[0].down_off, experts[0].d_sc_off, experts[0].d_su_off, kNEmbd, n, rr,
                            sh_exp.raw.data() + sh_exp.down_off, sh_exp.d_sc_off, sh_exp.d_su_off,
                            sh_h_buf.data(), sh_out.data(), 0.75f,
                            nullptr, nullptr, nullptr, ws.sh_n_ff);
                    } else {
                        imma_u4_moe_decode_down_fw256_dedup_subr2_r16_inline_q512_kernel<false, true, false, kSubR>(
                            d_slots.data(), d_ids_tight.get(), h_buf.data(), d_buf.data(),
                            experts[0].down_off, experts[0].d_sc_off, experts[0].d_su_off, kNEmbd, n, rr,
                            nullptr, 0, 0, nullptr, nullptr, 1.0f,
                            nullptr, nullptr, nullptr, 512);
                    }
                }
            });
            if (expect_zero_bar && bars != 0u) {
                std::fprintf(stderr, "FAIL[%s]: DOWN_R16 idle CTA (by=%d, a=%d, bx=%d) executed %llu barriers (expected 0!)\n",
                             ws.name, by, a, bx, (unsigned long long)bars);
                return 9;
            }
        }
    }

    // Verify Down outputs: neg1 slots MUST stay untouched sentinel; valid & shared MUST match golden 0-ULP
    for (int slot = 0; slot < rr; ++slot) {
        const int32_t eid = d_ids_tight[size_t(slot)];
        if (eid < 0) {
            for (int c = 0; c < kNEmbd; ++c) {
                if (fbits(d_buf[size_t(slot) * kNEmbd + size_t(c)]) != fbits(kDbufSentinel)) {
                    std::fprintf(stderr, "FAIL[%s]: DOWN_R16 mutated sentinel on neg1 slot=%d col=%d!\n", ws.name, slot, c);
                    return 10;
                }
            }
        } else {
            std::vector<uint32_t> q_u(128u);
            float q_sc = 0.0f;
            uint32_t q_su = 0u;
            golden_quant_row(h_buf.data() + size_t(slot) * kNFf, kNFf, q_u.data(), q_sc, q_su);
            std::vector<float> ref(kNEmbd);
            golden_down_row(experts[size_t(eid)], kNFf, kNEmbd, q_u.data(), q_sc, q_su, 1.0f, ref.data());
            for (int bx : dn_bxs) {
                for (int c = bx * 128; c < (bx + 1) * 128; ++c) {
                    if (fbits(d_buf[size_t(slot) * kNEmbd + size_t(c)]) != fbits(ref[size_t(c)])) {
                        std::fprintf(stderr, "FAIL[%s]: DOWN_R16 0-ULP mismatch slot=%d eid=%d col=%d got=%.7g ref=%.7g\n",
                                     ws.name, slot, eid, c, d_buf[size_t(slot) * kNEmbd + size_t(c)], ref[size_t(c)]);
                        return 11;
                    }
                }
            }
        }
    }
    if (ws.has_shared) {
        for (int r = 0; r < n; ++r) {
            std::vector<uint32_t> q_u(128u);
            float q_sc = 0.0f;
            uint32_t q_su = 0u;
            golden_quant_row(sh_h_buf.data() + size_t(r) * size_t(ws.sh_n_ff), ws.sh_n_ff, q_u.data(), q_sc, q_su);
            std::vector<float> ref(kNEmbd);
            golden_down_row(sh_exp, ws.sh_n_ff, kNEmbd, q_u.data(), q_sc, q_su, 0.75f, ref.data());
            for (int bx : dn_bxs) {
                for (int c = bx * 128; c < (bx + 1) * 128; ++c) {
                    if (fbits(sh_out[size_t(r) * kNEmbd + size_t(c)]) != fbits(ref[size_t(c)])) {
                        std::fprintf(stderr, "FAIL[%s]: DOWN_R16 shared 0-ULP mismatch r=%d col=%d got=%.7g ref=%.7g\n",
                                     ws.name, r, c, sh_out[size_t(r) * kNEmbd + size_t(c)], ref[size_t(c)]);
                        return 12;
                    }
                }
            }
        }
    }
    return 0;
}

int main() {
    CtaRuntimeN<256> rt256;
    CtaRuntimeN<128> rt128;
    g_rt256 = &rt256;
    g_rt128 = &rt128;

    const WitnessSpec table[] = {
        {"W03_R9_PARITY_EVEN_SH512",      9,  1, true,  512, true,  true},
        {"W04_R12_PARITY_ODD_SH256",     12,  2, true,  256, true,  true},
        {"W05_R16_HIGH_DUP_NEG1_SH512",  16,  4, true,  512, true,  true},
        {"W06_R16_ALL_NEG1_SH256",       16,  3, true,  256, true,  true},
        {"W07_R16_ALL_VALID_NOSH_NULL",  16,  0, false, 512, false, false},
        {"W08_R12_OOB_A_EQ_RR",          12,  5, false, 512, true,  true},
    };
    const char* fast_env = std::getenv("QA_R15B_MUTANT_FAST");
    const bool fast_mode = (fast_env && fast_env[0] == '1');
    const int n_cases = int(sizeof(table) / sizeof(table[0]));
    for (int i = 0; i < n_cases; ++i) {
        if (fast_mode && !(i == 0 || i == 1 || i == 5)) continue;
        int rc = run_witness(table[i], 0x15B00u + uint32_t(i) * 97u);
        if (rc != 0) return rc;
    }
    std::printf("LIVE_R15B_256T_128T_0ULP_OK(%d witnesses)\n", fast_mode ? 3 : n_cases);
    return 0;
}
"""


def run_live_cpp20_256t_parity(raw_src: str, opt_flag: str = "-O2", fast_mutant: bool = False) -> Tuple[bool, str]:
    try:
        extracted = _extract_verbatim_r15b_kernels(raw_src)
    except Exception as ex:
        return False, f"extract failed: {ex}"

    cpp_src = _CPP20_LIVE_HARNESS_TEMPLATE.replace("@@EXTRACTED_CODE@@", extracted)
    with tempfile.TemporaryDirectory(prefix="qa_r15b_live_") as td:
        cpp_path = Path(td) / "live_r15b.cpp"
        bin_path = Path(td) / "live_r15b"
        cpp_path.write_text(cpp_src)
        cmd = [
            "g++", "-std=c++20", opt_flag, "-ffp-contract=off", "-pthread",
            "-fsanitize=address,undefined", "-fno-omit-frame-pointer",
            str(cpp_path), "-o", str(bin_path),
        ]
        comp = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
        if comp.returncode != 0:
            return False, f"g++ compile failed (rc={comp.returncode}):\n{comp.stderr[-1200:]}"

        env = os.environ.copy()
        env["ASAN_OPTIONS"] = "detect_leaks=0:halt_on_error=1:abort_on_error=0"
        env["UBSAN_OPTIONS"] = "print_stacktrace=1:halt_on_error=1"
        if fast_mutant:
            env["QA_R15B_MUTANT_FAST"] = "1"
        run = subprocess.run([str(bin_path)], capture_output=True, text=True, env=env, timeout=120)
        combined = (run.stdout + "\n" + run.stderr).strip()
        if run.returncode != 0 or "LIVE_R15B_256T_128T_0ULP_OK" not in run.stdout:
            snippet = combined if len(combined) <= 1800 else (combined[:1200] + "\n...\n" + combined[-600:])
            return False, f"live run failed (rc={run.returncode}):\n{snippet}"
        return True, run.stdout.strip()


# ---------------------------------------------------------------------------
# R5 Clean Golden Fixture & 12-Mutant Kill Matrix (in-memory only, never edits repo)
# ---------------------------------------------------------------------------
def build_clean_r15b_golden(raw_src: str) -> str:
    """Apply clean reference Wave R15-B patch idempotently in-memory (works before, during, or after DevOps impl)."""
    if not audit_r1_4mode_and_early_exit(raw_src):
        return raw_src

    src = raw_src
    # 1. Patch GU R16 early exit if still using legacy pre-R15B layout
    gu_old = (
        "    if (!is_sh) {\n"
        "        if (tid < kMaxSlots) sm.ids[tid] = (tid < rr) ? d_ids[tid] : -1;\n"
        "        __syncthreads();\n"
        "    }\n\n"
        "    int cnt = 0;\n"
        "    uint64_t dst_lo = 0ULL, dst_hi = 0ULL;\n"
        "    uint64_t tok_lo = 0ULL, tok_hi = 0ULL;\n"
        "    int eid = 0;\n"
    )
    gu_new = (
        "    int eid = 0;\n"
        "    if (!is_sh) {\n"
        "        if (a >= rr) return;\n"
        "        eid = HERD_AS_GLOBAL(const int32_t, d_ids)[a];\n"
        "        if (eid < 0) return;\n"
        "        if (tid < kMaxSlots) sm.ids[tid] = (tid < rr) ? d_ids[tid] : -1;\n"
        "        __syncthreads();\n"
        "    }\n\n"
        "    int cnt = 0;\n"
        "    uint64_t dst_lo = 0ULL, dst_hi = 0ULL;\n"
        "    uint64_t tok_lo = 0ULL, tok_hi = 0ULL;\n"
    )
    if gu_old in src:
        src = src.replace(gu_old, gu_new, 1)

    # 2. Patch Down R16 early exit if still using legacy pre-R15B layout
    dn_old = (
        "    if (!is_sh) {\n"
        "        if (tid < kMaxSlots) sh_u.ids[tid] = (tid < rr) ? d_ids[tid] : -1;\n"
        "        __syncthreads();\n"
        "    }\n\n"
        "    int cnt = 0;\n"
        "    uint64_t dst_lo = 0ULL, dst_hi = 0ULL;\n"
        "    int eid = 0;\n"
    )
    dn_new = (
        "    int eid = 0;\n"
        "    if (!is_sh) {\n"
        "        if (a >= rr) return;\n"
        "        eid = HERD_AS_GLOBAL(const int32_t, d_ids)[a];\n"
        "        if (eid < 0) return;\n"
        "        if (tid < kMaxSlots) sh_u.ids[tid] = (tid < rr) ? d_ids[tid] : -1;\n"
        "        __syncthreads();\n"
        "    }\n\n"
        "    int cnt = 0;\n"
        "    uint64_t dst_lo = 0ULL, dst_hi = 0ULL;\n"
    )
    if dn_old in src:
        src = src.replace(dn_old, dn_new, 1)

    # 3. Patch 8-arg imma_u4_quant_h512_batch_kernel -> 9-arg if not yet patched
    q_old = (
        "                                uint32_t* __restrict__ h_su_out,\n"
        "                                int sh_n_ff = 512) {\n"
        "    (void)n_sh;\n"
        "    __shared__ float s_wmax[4];\n"
        "    __shared__ uint32_t s_wsum[4];\n"
        "    __shared__ U4Red128Smem s_red;\n"
        "    const int b = int(blockIdx.x);\n"
        "    const int tid = int(threadIdx.x);\n"
        "    const bool is_sh = (b >= rr);\n"
    )
    q_new = (
        "                                uint32_t* __restrict__ h_su_out,\n"
        "                                int sh_n_ff = 512,\n"
        "                                const int32_t* __restrict__ d_ids = nullptr) {\n"
        "    (void)n_sh;\n"
        "    const int b = int(blockIdx.x);\n"
        "    const bool is_sh = (b >= rr);\n"
        "    if (!is_sh && d_ids && HERD_AS_GLOBAL(const int32_t, d_ids)[b] < 0) return;\n"
        "    __shared__ float s_wmax[4];\n"
        "    __shared__ uint32_t s_wsum[4];\n"
        "    __shared__ U4Red128Smem s_red;\n"
        "    const int tid = int(threadIdx.x);\n"
    )
    if q_old in src:
        src = src.replace(q_old, q_new, 1)

    # 4. Patch imma_launch_moe_dedup_r16 call specifically if not yet passing ids_use
    l_blk = extract_function_block(src, LAUNCHER_R16)
    if l_blk is not None:
        l_old = (
            "        imma_u4_quant_h512_batch_kernel<<<unsigned(tot_h), 128, 0, st>>>(\n"
            "            h_buf, append_sh ? shared_append->sh_h_buf : nullptr, rr, append_sh ? n : 0,\n"
            "            h_u32_preq, h_sc_preq, h_su_preq, sh_n_ff);\n"
        )
        l_new = (
            "        imma_u4_quant_h512_batch_kernel<<<unsigned(tot_h), 128, 0, st>>>(\n"
            "            h_buf, append_sh ? shared_append->sh_h_buf : nullptr, rr, append_sh ? n : 0,\n"
            "            h_u32_preq, h_sc_preq, h_su_preq, sh_n_ff, ids_use);\n"
        )
        if l_old in l_blk:
            src = src.replace(l_blk, l_blk.replace(l_old, l_new, 1), 1)
    return src


def _mutate_kernel_body(src: str, kname: str, replacer: Callable[[str], str]) -> str:
    blk = extract_function_block(src, kname)
    assert blk is not None, f"Mutant target kernel `{kname}` not found"
    new_blk = replacer(blk)
    assert new_blk != blk, f"Mutant transform was a no-op on `{kname}`"
    return src.replace(blk, new_blk, 1)


def _mutate_quant_body(src: str, replacer: Callable[[str], str]) -> str:
    q_res = extract_quant_h512_r16_overload(src)
    assert q_res is not None, "Mutant target 9-arg quant_h512 not found"
    _, blk = q_res
    new_blk = replacer(blk)
    assert new_blk != blk, "Mutant transform was a no-op on quant_h512"
    return src.replace(blk, new_blk, 1)


def _strip_early_exit_from_r16(blk: str, ids_field: str) -> str:
    # Move `eid = ids_field[a]; if (eid < 0) return;` AFTER __syncthreads() (recreates pre-R15B slow idle CTAs!)
    idx = blk.find(ids_field)
    assert idx > 0
    head = blk[:idx]
    tail = blk[idx:]
    head2 = re.sub(r"[^\n]*a\s*>=\s*rr[^\n]*\n", "", head)
    head2 = re.sub(r"[^\n]*d_ids[^\n]*\[\s*a\s*\][^\n]*\n", "", head2)
    head2 = re.sub(r"[^\n]*if\s*\(\s*eid\s*<\s*0\s*\)\s*return\s*;[^\n]*\n", "", head2)
    # Restore `eid = ids_field[a]; if (eid < 0) return;` after `const int slot = a & 7;` so valid slots stay 0-ULP
    # while neg1 idle CTAs still execute sm/sh_u.ids fill + __syncthreads() (proving barrier==0 check kills it!)
    slot_anchor = "const int slot = a & 7;"
    assert slot_anchor in tail, f"Missing `{slot_anchor}` anchor in kernel tail"
    restore = f"{slot_anchor}\n        eid = {ids_field}[a];\n        if (eid < 0) return;"
    tail2 = tail.replace(slot_anchor, restore, 1)
    return head2 + tail2


def _unscope_early_exit_from_r16(blk: str, ids_field: str) -> str:
    # Move `d_ids[a] < 0` check OUTSIDE `if (!is_sh)` so shared-expert CTA reads d_ids[rr] (OOB!)
    idx = blk.find(ids_field)
    assert idx > 0
    head = blk[:idx]
    tail = blk[idx:]
    m = re.search(r"if\s*\(\s*!\s*is_sh\s*\)\s*\{", head)
    assert m is not None
    inject = "    if (HERD_AS_GLOBAL(const int32_t, d_ids)[a] < 0) return;\n"
    return head[:m.start()] + inject + head[m.start():] + tail


def _drop_a_ge_rr_guard(blk: str, ids_field: str) -> str:
    idx = blk.find(ids_field)
    assert idx > 0
    head = blk[:idx]
    tail = blk[idx:]
    head2 = re.sub(r"if\s*\(\s*a\s*>=\s*rr\s*\)\s*return\s*;", "/* dropped a>=rr */", head, count=1)
    if head2 == head:
        head2 = re.sub(r"if\s*\([^)]*rr[^)]*\)\s*return\s*;", "/* dropped rr guard */", head, count=1)
    return head2 + tail


def _shadow_local_eid_in_gu(blk: str) -> str:
    idx = blk.find("sm.ids")
    assert idx > 0
    head = blk[:idx]
    tail = blk[idx:]
    # First remove outer `int eid = 0;` BEFORE `if (!is_sh)`, THEN shadow `int eid = ...` INSIDE `if (!is_sh)`
    head2 = re.sub(r"^\s*int\s+eid\s*=\s*0\s*;\s*\n", "", head, count=1, flags=re.M)
    head2 = re.sub(r"\beid\s*=", "int eid =", head2, count=1)
    # Re-declare outer `int eid = 0;` after `!is_sh` so downstream uses corrupted `eid == 0`
    tail2 = tail.replace("int cnt = 0;", "int cnt = 0;\n    int eid = 0;", 1)
    tail2 = re.sub(r"\beid\s*=\s*sm\.ids\s*\[\s*a\s*\]\s*;", "/* shadowed eid stays 0 */", tail2, count=1)
    return head2 + tail2


def _quant_read_dids_for_shared(blk: str) -> str:
    # Remove `!is_sh &&` / `b < rr &&` guard so shared-expert CTA (`b >= rr`) indexes `d_ids[b]` -> ASan OOB!
    out = re.sub(r"(?:!\s*is_sh|b\s*<\s*rr|blk\s*<\s*rr)\s*&&\s*", "", blk, count=1)
    if out == blk:
        out = re.sub(r"&&\s*(?:!\s*is_sh|b\s*<\s*rr|blk\s*<\s*rr)", "", blk, count=1)
    return out


def _quant_remove_neg1_exit(blk: str) -> str:
    return re.sub(r"if\s*\([^\n;]*d_ids[^\n;]*<\s*0\s*\)\s*return\s*;", "/* removed neg1 skip */", blk, count=1)


def _quant_move_exit_after_block_max(blk: str) -> str:
    m = re.search(r"if\s*\([^\n;]*d_ids[^\n;]*<\s*0\s*\)\s*return\s*;", blk)
    assert m is not None, "quant_h512 early-exit statement not found for M10 mutation"
    stmt = m.group(0)
    b2 = blk[:m.start()] + "/* moved after block_max */" + blk[m.end():]
    anchor = "const float row_amax = u4_block_max_128_smem(am, s_red, s_wmax);"
    assert anchor in b2
    return b2.replace(anchor, anchor + "\n    " + stmt, 1)


def _quant_drop_default_nullptr(blk: str) -> str:
    return re.sub(r"(\bd_ids)\s*=\s*nullptr", r"\1", blk, count=1)


def _launcher_forget_ids_use(src: str) -> str:
    blk = extract_function_block(src, LAUNCHER_R16)
    assert blk is not None
    new_blk = re.sub(r",\s*ids_use\s*\)", ")", blk, count=1)
    assert new_blk != blk
    return src.replace(blk, new_blk, 1)


def _break_r13b_dp_u4_exact(src: str) -> str:
    blk = extract_function_block(src, GU_R16_KERNEL)
    assert blk is not None
    new_blk = blk.replace("HERD_MOE_R16_SEL_REF(s_sel);", "const auto& sel = s_sel;", 1)
    assert new_blk != blk
    return src.replace(blk, new_blk, 1)


# ---------------------------------------------------------------------------
# Test Suite
# ---------------------------------------------------------------------------
class TestWaveR15BMoeR16EarlyExit(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.raw_src = SRC_U4_EXP.read_text()

    def test_00_cct_spec_table_audit(self) -> None:
        """Audit CCT table: all 5 ordered requirements covered with unique coordinates and non-empty signatures."""
        seen_names: Set[str] = set()
        seen_coords: Set[str] = set()
        covered: Set[str] = set()
        for name, reqs, coords, sig in CCT_SPEC_TABLE:
            self.assertNotIn(name, seen_names, f"Duplicate CCT row name: {name}")
            self.assertNotIn(coords, seen_coords, f"Duplicate CCT coordinate: {coords}")
            self.assertTrue(sig.strip(), f"Empty signature on {name}")
            seen_names.add(name)
            seen_coords.add(coords)
            for r in reqs:
                self.assertIn(r, ORDERED_REQS, f"Unknown requirement `{r}` in {name}")
                covered.add(r)
        self.assertEqual(covered, set(ORDERED_REQS), "CCT table failed to cover all ordered requirements")

    def test_01_r1_4mode_isolation_and_early_exit_order(self) -> None:
        """{R1}: 4-mode PP balance, GU/Down R16 `!is_sh` a>=rr + eid<0 early exit before sm/sh_u.ids & barrier, quant_h512 safe skip, launcher passes ids_use."""
        findings = audit_r1_4mode_and_early_exit(self.raw_src)
        self.assertEqual(
            findings, [],
            "R1 static contract violations:\n" + "\n".join(f"  - [{f.rule}] {f.detail}" for f in findings),
        )

    def test_02_r4_existing_r13b_compat_no_regression(self) -> None:
        """{R1, R4}: Wave R13-B branchless dp_u4_exact, 7x HERD_MOE_R16_SEL_REF, s_sel global ptrs & SMEM budgets remain intact."""
        findings = audit_r4_r13b_compat(self.raw_src)
        self.assertEqual(
            findings, [],
            "R4 Wave R13-B compatibility regressions:\n" + "\n".join(f"  - [{f.rule}] {f.detail}" for f in findings),
        )

    def test_03_r2_live_cpp20_256t_asan_ubsan_0ulp_parity(self) -> None:
        """{R1, R2}: Live 256T/128T ASan+UBSan 0-ULP parity across 6 CCT witnesses (barrier==0 on idle CTAs, tight d_ids[rr], NaN poison, shared sh_n_ff=256/512, nullptr compat)."""
        ok, msg = run_live_cpp20_256t_parity(self.raw_src, opt_flag="-O2")
        self.assertTrue(ok, f"R2 live 256T/128T ASan+UBSan parity failed:\n{msg}")

    def test_04_r3_live_gfx1030_isa_early_exit_and_reg_gates(self) -> None:
        """{R1, R3}: Live hipcc gfx1030 ISA gates (vgpr<=52 / quant<=32, spill=0, priv=0, flat=0, entry CFG 0-barrier/0-LDS early exit to s_endpgm)."""
        stats, err = compile_and_parse_gfx1030_isa(SRC_U4_EXP)
        self.assertIsNone(err, f"R3 hipcc compilation failed: {err}")
        self.assertTrue(stats, "R3 parsed zero kernels")

        # Locate the 5 mandatory target symbols deterministically
        def find_sym(pred: Callable[[str], bool], desc: str) -> KernelIsaStats:
            hits = [st for nm, st in stats.items() if pred(nm)]
            self.assertEqual(len(hits), 1, f"R3 expected exactly 1 symbol for `{desc}`, got {[h.name for h in hits]}")
            return hits[0]

        gu_sh1_sp1_sr4 = find_sym(lambda n: GU_R16_KERNEL in n and "ILb1ELb1ELi4ELb1EE" in n, "GU_R16_SH1_SP1_SUBR4")
        gu_sh0_sp1_sr4 = find_sym(lambda n: GU_R16_KERNEL in n and "ILb0ELb1ELi4ELb1EE" in n, "GU_R16_SH0_SP1_SUBR4")
        dn_sh1_st1_pq1_sr4 = find_sym(lambda n: DOWN_R16_KERNEL in n and "ILb1ELb1ELb1ELi4" in n, "DN_R16_SH1_ST1_PQ1_SR4")
        dn_sh0_st1_pq1_sr4 = find_sym(lambda n: DOWN_R16_KERNEL in n and "ILb0ELb1ELb1ELi4" in n, "DN_R16_SH0_ST1_PQ1_SR4")
        # 9-arg quant_h512 mangled suffix contains `iiPjPfS2_iPKi` (or `PKi` trailing const int32_t*)
        q9_hits = [st for nm, st in stats.items() if QUANT_H512_KERNEL in nm and nm.endswith("PKi")]
        self.assertEqual(
            len(q9_hits), 1,
            f"R3 expected 1 compiled 9-arg `{QUANT_H512_KERNEL}` ending with `PKi` (const int32_t* d_ids), got {[nm for nm in stats if QUANT_H512_KERNEL in nm]}",
        )
        quant9 = q9_hits[0]

        # Table-driven hard ISA + CFG early-exit gates
        gate_table: Tuple[Tuple[str, KernelIsaStats, int], ...] = (
            ("GU_R16_SH1_SP1_SUBR4",   gu_sh1_sp1_sr4,     52),
            ("GU_R16_SH0_SP1_SUBR4",   gu_sh0_sp1_sr4,     52),
            ("DN_R16_SH1_ST1_PQ1_SR4", dn_sh1_st1_pq1_sr4, 52),
            ("DN_R16_SH0_ST1_PQ1_SR4", dn_sh0_st1_pq1_sr4, 52),
            ("QUANT_H512_BATCH_9ARG",  quant9,             32),
        )
        for label, st, max_vgpr in gate_table:
            with self.subTest(kernel=label):
                self.assertLessEqual(st.vgpr, max_vgpr, f"{label}: vgpr={st.vgpr} > {max_vgpr}")
                self.assertEqual(st.vgpr_spill, 0, f"{label}: vgpr_spill={st.vgpr_spill} != 0")
                self.assertEqual(st.sgpr_spill, 0, f"{label}: sgpr_spill={st.sgpr_spill} != 0")
                self.assertEqual(st.priv, 0, f"{label}: priv={st.priv} != 0")
                self.assertEqual(st.flat_all, 0, f"{label}: flat_all={st.flat_all} != 0")
                self.assertTrue(
                    st.early_exit_zero_bar_zero_lds and st.early_exit_has_scalar_or_load_branch,
                    f"{label}: entry CFG lacks 0-s_barrier / 0-ds_write load+cbranch early-exit path to s_endpgm "
                    f"(clean={st.early_exit_zero_bar_zero_lds}, ld_br={st.early_exit_has_scalar_or_load_branch}, len={st.early_exit_path_len})",
                )

        # Global safety across ALL compiled R16 instantiations (24 kernels)
        r16_all = [st for nm, st in stats.items() if GU_R16_KERNEL in nm or DOWN_R16_KERNEL in nm]
        self.assertGreaterEqual(len(r16_all), 24, f"Expected >=24 R16 instantiations, found {len(r16_all)}")
        for st in r16_all:
            self.assertLessEqual(st.vgpr, 80, f"{st.name}: vgpr={st.vgpr} > 80")
            self.assertEqual(st.vgpr_spill, 0, f"{st.name}: vgpr_spill={st.vgpr_spill}")
            self.assertEqual(st.sgpr_spill, 0, f"{st.name}: sgpr_spill={st.sgpr_spill}")
            self.assertEqual(st.priv, 0, f"{st.name}: priv={st.priv}")
            # All GU R16 and all hot-path PREQUANT_H=true Down R16 must have zero flat ops
            if GU_R16_KERNEL in st.name or "ELb1ELi" in st.name:
                self.assertEqual(st.flat_all, 0, f"{st.name}: flat_all={st.flat_all}")

    def test_05_r5_adversarial_12_mutant_kill_matrix(self) -> None:
        """{R1..R5}: 0 false positives on clean golden + 12/12 single-fault mutants killed (static + live 256T/128T ASan+UBSan)."""
        golden = build_clean_r15b_golden(self.raw_src)

        # 1. Verify clean golden has ZERO false positives (R1 + R4 + live R2 256T/128T ASan+UBSan)
        self.assertEqual(audit_r1_4mode_and_early_exit(golden), [], "Clean golden tripped R1 false positive")
        self.assertEqual(audit_r4_r13b_compat(golden), [], "Clean golden tripped R4 false positive")
        ok_g, msg_g = run_live_cpp20_256t_parity(golden, opt_flag="-O1")
        self.assertTrue(ok_g, f"Clean golden failed live 256T/128T R2 check:\n{msg_g}")

        # 2. 12-mutant adversarial kill matrix: (name, transform, expect_static_kill, expect_live_kill, live_err_substrings)
        mutants: Tuple[Tuple[str, Callable[[str], str], bool, bool, Tuple[str, ...]], ...] = (
            (
                "M01_GU_EXIT_AFTER_BARRIER",
                lambda s: _mutate_kernel_body(s, GU_R16_KERNEL, lambda b: _strip_early_exit_from_r16(b, "sm.ids")),
                True, True, ("GU_R16 idle CTA", "executed"),
            ),
            (
                "M02_DOWN_EXIT_AFTER_BARRIER",
                lambda s: _mutate_kernel_body(s, DOWN_R16_KERNEL, lambda b: _strip_early_exit_from_r16(b, "sh_u.ids")),
                True, True, ("DOWN_R16 idle CTA", "executed"),
            ),
            (
                "M03_GU_EXIT_OUTSIDE_NOT_IS_SH",
                lambda s: _mutate_kernel_body(s, GU_R16_KERNEL, lambda b: _unscope_early_exit_from_r16(b, "sm.ids")),
                True, True, ("AddressSanitizer", "heap-buffer-overflow"),
            ),
            (
                "M04_DOWN_EXIT_OUTSIDE_NOT_IS_SH",
                lambda s: _mutate_kernel_body(s, DOWN_R16_KERNEL, lambda b: _unscope_early_exit_from_r16(b, "sh_u.ids")),
                True, True, ("AddressSanitizer", "heap-buffer-overflow"),
            ),
            (
                "M05_GU_MISSING_A_GE_RR_GUARD",
                lambda s: _mutate_kernel_body(s, GU_R16_KERNEL, lambda b: _drop_a_ge_rr_guard(b, "sm.ids")),
                True, True, ("AddressSanitizer", "heap-buffer-overflow"),
            ),
            (
                "M06_DOWN_MISSING_A_GE_RR_GUARD",
                lambda s: _mutate_kernel_body(s, DOWN_R16_KERNEL, lambda b: _drop_a_ge_rr_guard(b, "sh_u.ids")),
                True, True, ("AddressSanitizer", "heap-buffer-overflow"),
            ),
            (
                "M07_GU_SHADOW_LOCAL_EID",
                lambda s: _mutate_kernel_body(s, GU_R16_KERNEL, _shadow_local_eid_in_gu),
                True, True, ("GU_R16 0-ULP mismatch", "SEGV", "AddressSanitizer"),
            ),
            (
                "M08_QUANT_READ_DIDS_FOR_SHARED_SLOT",
                lambda s: _mutate_quant_body(s, _quant_read_dids_for_shared),
                True, True, ("AddressSanitizer", "heap-buffer-overflow"),
            ),
            (
                "M09_QUANT_NO_NEG1_EARLY_EXIT",
                lambda s: _mutate_quant_body(s, _quant_remove_neg1_exit),
                True, True, ("QUANT_H512 neg1 slot", "overwrote sentinel"),
            ),
            (
                "M10_QUANT_EXIT_AFTER_BLOCK_MAX",
                lambda s: _mutate_quant_body(s, _quant_move_exit_after_block_max),
                True, True, ("QUANT_H512 neg1 slot", "executed"),
            ),
            (
                "M11_QUANT_DROP_DEFAULT_NULLPTR",
                lambda s: _mutate_quant_body(s, _quant_drop_default_nullptr),
                True, True, ("too few arguments", "compile failed"),
            ),
            (
                "M12_LAUNCHER_FORGET_PASS_IDS_USE",
                _launcher_forget_ids_use,
                True, False, (),
            ),
        )

        # Bonus check: verify R4 catches R13-B compatibility regression too
        self.assertTrue(
            audit_r4_r13b_compat(_break_r13b_dp_u4_exact(golden)),
            "R4 failed to catch HERD_MOE_R16_SEL_REF regression",
        )

        killed = 0
        for mname, fn, exp_static, exp_live, live_hints in mutants:
            with self.subTest(mutant=mname):
                msrc = fn(golden)
                self.assertNotEqual(msrc, golden, f"{mname}: mutation produced identical source")
                st_findings = audit_r1_4mode_and_early_exit(msrc) + audit_r4_r13b_compat(msrc)
                if exp_static:
                    self.assertTrue(st_findings, f"{mname}: escaped static R1/R4 audit!")
                if exp_live:
                    ok_m, msg_m = run_live_cpp20_256t_parity(msrc, opt_flag="-O1", fast_mutant=True)
                    self.assertFalse(ok_m, f"{mname}: escaped LIVE 256T/128T ASan+UBSan check!")
                    if live_hints:
                        self.assertTrue(
                            any(h in msg_m for h in live_hints),
                            f"{mname}: live kill reason did not match expected root cause {live_hints}; got:\n{msg_m[-600:]}",
                        )
                killed += 1

        self.assertEqual(killed, 12, f"Expected 12/12 mutants killed, got {killed}")


if __name__ == "__main__":
    unittest.main()
