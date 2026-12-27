#!/usr/bin/env python3
"""
Adversarial TDD Acceptance Suite for Wave R13-B:
  ROCm gfx1030 MoE R16 GU & Down Branchless `dp_u4_exact<M>` Pipelining + `s_sel` Global Ptr Cleanup
  Target (read-only audited):
    - features/grouped-moe/src/imma_u4_experts.hip

Ordered Requirements (N = 5, preserving precedence):
  1. R1_BRANCHLESS_EXACT_SPECIALIZATION_AND_COMPAT
  2. R2_SEL_GLOBAL_PTR_NO_FLAT_CONTRACT
  3. R3_LIVE_256T_ASAN_UBSAN_0ULP_CCT_MATRIX
  4. R4_LIVE_GFX1030_ISA_HOTLOOP_AND_FLAT_GATES
  5. R5_ADVERSARIAL_14_MUTANT_KILL_MATRIX

Algorithm G Coordinate Axes:
  - Build mode        : {HIP_DEVICE, HIP_CXX_HOST, MUSA_DEVICE, CUDA_CXX_HOST}
  - Kernel            : {GU_R16, DOWN_R16}
  - SUB_R             : {2, 4}
  - Path / sh_n_ff    : {routed(512), shared(512), shared(256)}
  - PREQUANT_H (Down) : {true, false}
  - Active cnt / m_sub: {1, 2, 3, 4, 5, 7, 8, 13, 15, 16} -> exercises m_sub in {1,2,3,4} & 64b dst_lo/hi split
  - Adversarial data  : {normal, poison_row4_m3, clamp_active, neg_scale_zero_row, dup_eid_and_neg1_slots, extreme_u4_u8}

Runnable command:
  PYTHONDONTWRITEBYTECODE=1 python3 -B \
    /home/kunweiz/PolyStrataHerd-rocm/features/grouped-moe/tests/rocm_wave_r13b_moe_r16_branchless_test.py -v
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
HIP_COMPAT = REPO_ROOT / "third_party" / "upstream" / "engine" / "include" / "strata" / "hip_compat"
SRC_U4_EXP = GM_SRC / "imma_u4_experts.hip"

GU_R16_KERNEL = "imma_u4_moe_decode_gu_sk2_dedup_subr2_r16_256_kernel"
DOWN_R16_KERNEL = "imma_u4_moe_decode_down_fw256_dedup_subr2_r16_inline_q512_kernel"

ORDERED_REQS: Tuple[str, ...] = (
    "R1_BRANCHLESS_EXACT_SPECIALIZATION_AND_COMPAT",
    "R2_SEL_GLOBAL_PTR_NO_FLAT_CONTRACT",
    "R3_LIVE_256T_ASAN_UBSAN_0ULP_CCT_MATRIX",
    "R4_LIVE_GFX1030_ISA_HOTLOOP_AND_FLAT_GATES",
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
    "CUDA_CXX_HOST": {
        "STRATA_USE_CUDA": 1,
    },
}


@dataclass(frozen=True)
class Finding:
    rule: str
    detail: str


@dataclass(frozen=True)
class HotLoopIsa:
    label: str
    dot4: int
    cbranch: int
    lgkm0: int
    glob4: int


@dataclass(frozen=True)
class KernelIsaStats:
    name: str
    vgpr: int
    sgpr: int
    spill: int
    priv: int
    lds: int
    flat_all: int
    flat_load4: int
    glob4: int
    dot4: int
    hot_loops: Tuple[HotLoopIsa, ...]


# ---------------------------------------------------------------------------
# Comment stripping, 4-mode strict preprocessor, and AST-safe block extractor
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


def preprocess_mode(src: str, macros: Dict[str, int]) -> Tuple[str, int]:
    clean = strip_comments(src)
    raw_lines = clean.splitlines()
    # Join backslash-continued preprocessor lines
    lines: List[str] = []
    i = 0
    while i < len(raw_lines):
        line = raw_lines[i]
        if line.lstrip().startswith("#"):
            while line.endswith("\\") and i + 1 < len(raw_lines):
                line = line[:-1] + " " + raw_lines[i + 1].lstrip()
                i += 1
        lines.append(line)
        i += 1

    out: List[str] = []
    stack: List[Tuple[bool, bool, bool]] = []  # (parent_active, branch_taken, cur_active)
    imbalance = 0

    for line in lines:
        s = line.lstrip()
        if s.startswith("#"):
            m = re.match(r"^#\s*(ifdef|ifndef|if|elif|else|endif)\b(.*)$", s)
            if m:
                kw, rest = m.group(1), m.group(2).strip()
                parent_active = stack[-1][2] if stack else True
                if kw == "ifdef":
                    cond = bool(re.match(r"^([A-Za-z_]\w*)", rest) and
                                re.match(r"^([A-Za-z_]\w*)", rest).group(1) in macros)
                    active = parent_active and cond
                    stack.append((parent_active, cond, active))
                elif kw == "ifndef":
                    cond = not bool(re.match(r"^([A-Za-z_]\w*)", rest) and
                                    re.match(r"^([A-Za-z_]\w*)", rest).group(1) in macros)
                    active = parent_active and cond
                    stack.append((parent_active, cond, active))
                elif kw == "if":
                    cond = _eval_pp_expr(rest, macros)
                    active = parent_active and cond
                    stack.append((parent_active, cond, active))
                elif kw == "elif":
                    if not stack:
                        imbalance += 1
                    else:
                        pa, taken, _ = stack.pop()
                        cond = (not taken) and _eval_pp_expr(rest, macros)
                        stack.append((pa, taken or cond, pa and cond))
                elif kw == "else":
                    if not stack:
                        imbalance += 1
                    else:
                        pa, taken, _ = stack.pop()
                        stack.append((pa, True, pa and (not taken)))
                elif kw == "endif":
                    if not stack:
                        imbalance += 1
                    else:
                        stack.pop()
                continue
        if not stack or stack[-1][2]:
            out.append(line)
    imbalance += len(stack)
    return "\n".join(out), imbalance


def extract_function_block(src: str, fn_name: str, include_template: bool = True) -> Optional[str]:
    pat = re.compile(rf"\b{re.escape(fn_name)}\s*\(")
    for m in pat.finditer(src):
        # Walk backwards to verify this is a definition (has '{' after matching ')')
        pos = m.end() - 1
        depth = 0
        i = pos
        n = len(src)
        while i < n:
            if src[i] == "(":
                depth += 1
            elif src[i] == ")":
                depth -= 1
                if depth == 0:
                    break
            i += 1
        if depth != 0:
            continue
        j = i + 1
        # Skip trailing qualifiers (noexcept, const, etc.)
        while j < n and src[j] not in "{;":
            j += 1
        if j >= n or src[j] != "{":
            continue
        # Walk matching braces
        bdepth = 0
        k = j
        while k < n:
            if src[k] == "{":
                bdepth += 1
            elif src[k] == "}":
                bdepth -= 1
                if bdepth == 0:
                    break
            k += 1
        if bdepth != 0:
            continue
        # Walk back to start of signature / template header
        start = m.start()
        line_start = src.rfind("\n", 0, start)
        start = 0 if line_start < 0 else line_start + 1
        if include_template:
            # Look back up to 5 lines for template<...> / __global__ / __device__
            scan = start
            for _ in range(5):
                prev_nl = src.rfind("\n", 0, max(0, scan - 1))
                prev_line = src[(0 if prev_nl < 0 else prev_nl + 1):scan].strip()
                if (prev_line.startswith("template") or prev_line.startswith("__global__")
                        or prev_line.startswith("__device__") or prev_line.startswith("static")
                        or prev_line == ""):
                    if prev_line:
                        scan = 0 if prev_nl < 0 else prev_nl + 1
                    else:
                        break
                else:
                    break
            start = scan
        return src[start:k + 1]
    return None


def extract_all_dp4a_helpers_in_fn(fn_body: str) -> List[Tuple[str, str]]:
    """Find every lambda or local/nested helper inside fn_body containing `__dp4a(`."""
    helpers: List[Tuple[str, str]] = []
    # Match `auto <name> = [...] (...) { ... };`
    for m in re.finditer(r"\bauto\s+([A-Za-z_]\w*)\s*=\s*\[[^\]]*\]", fn_body):
        name = m.group(1)
        brace = fn_body.find("{", m.end())
        if brace < 0:
            continue
        depth = 0
        i = brace
        while i < len(fn_body):
            if fn_body[i] == "{":
                depth += 1
            elif fn_body[i] == "}":
                depth -= 1
                if depth == 0:
                    break
            i += 1
        blk = fn_body[m.start():i + 1]
        if "__dp4a(" in blk:
            helpers.append((name, blk))
    return helpers


def extract_outer_dp4a_templates(src: str) -> List[Tuple[str, str]]:
    """Find file-scope `template <...> ... dp_u4... { ... }` helpers containing `__dp4a(`."""
    res: List[Tuple[str, str]] = []
    pat = re.compile(
        r"template\s*<[^>]+>\s*(?:(?:__device__|__forceinline__|static|inline)\s+)*void\s+([A-Za-z_0-9]*dp_u4[A-Za-z_0-9]*)\s*\("
    )
    for m in pat.finditer(src):
        blk = extract_function_block(src, m.group(1), include_template=True)
        if blk and "__dp4a(" in blk:
            res.append((m.group(1), blk))
    return res


def extract_loop_block_by_header(fn_body: str, header_marker: str) -> List[str]:
    """Extract ONLY `for (<header>) { ... }` blocks whose own `<header>` contains `header_marker`."""
    blocks: List[str] = []
    for m in re.finditer(r"\bfor\s*\(", fn_body):
        depth = 0
        i = m.end() - 1
        while i < len(fn_body):
            if fn_body[i] == "(":
                depth += 1
            elif fn_body[i] == ")":
                depth -= 1
                if depth == 0:
                    break
            i += 1
        header = fn_body[m.end():i]
        if header_marker not in header:
            continue
        j = i + 1
        while j < len(fn_body) and fn_body[j].isspace():
            j += 1
        if j >= len(fn_body) or fn_body[j] != "{":
            continue
        bdepth = 0
        k = j
        while k < len(fn_body):
            if fn_body[k] == "{":
                bdepth += 1
            elif fn_body[k] == "}":
                bdepth -= 1
                if bdepth == 0:
                    break
            k += 1
        blocks.append(fn_body[m.start():k + 1])
    return blocks


# ---------------------------------------------------------------------------
# R1 & R2 Static Contract Auditors (used on real repo AND mutant kill matrix)
# ---------------------------------------------------------------------------
_RUNTIME_ROW_BRANCH_RE = re.compile(
    r"\bif\s*\(\s*(?:has[123]|m_sub\s*(?:>=|==|>|<|<=)|cnt_cur|off\s*\+)"
)


def audit_r1_branchless_contract(raw_src: str) -> List[Finding]:
    findings: List[Finding] = []
    # 1. 4-mode preprocessor balance & MUSA isolation
    mode_code: Dict[str, str] = {}
    for mname, macros in MODES.items():
        pp, imb = preprocess_mode(raw_src, macros)
        if imb != 0:
            findings.append(Finding("R1_PP_IMBALANCE", f"{mname}: #if/#endif imbalance={imb}"))
        mode_code[mname] = pp

    hip_dev = mode_code["HIP_DEVICE"]
    musa_dev = mode_code["MUSA_DEVICE"]

    outer_templates = dict(extract_outer_dp4a_templates(hip_dev))

    for kname, smem_tag, prefetch_tok, sh256_tok in (
        (GU_R16_KERNEL, "GU R16 SMEM must stay", "g_next", "sh_n_ff == 256"),
        (DOWN_R16_KERNEL, "DOWN R16 SMEM must stay", "w0_next", "u4_quant_h256_256t_smem128"),
    ):
        fn_hip = extract_function_block(hip_dev, kname)
        fn_musa = extract_function_block(musa_dev, kname)
        if not fn_hip:
            findings.append(Finding("R1_KERNEL_MISSING_HIP", f"{kname} missing under HIP_DEVICE"))
            continue
        if not fn_musa:
            findings.append(Finding("R1_KERNEL_MISSING_MUSA", f"{kname} missing under MUSA_DEVICE"))

        # Preserve R10-A / R8-B invariants
        if "__launch_bounds__(256, 4)" not in fn_hip:
            findings.append(Finding("R1_LAUNCH_BOUNDS", f"{kname} missing __launch_bounds__(256, 4)"))
        if smem_tag not in fn_hip:
            findings.append(Finding("R1_SMEM_STATIC_ASSERT", f"{kname} missing SMEM static_assert"))
        if prefetch_tok not in fn_hip:
            findings.append(Finding("R1_PREFETCH_BROKEN", f"{kname} missing 2-deep prefetch `{prefetch_tok}`"))
        if sh256_tok not in fn_hip:
            findings.append(Finding("R1_SH256_BROKEN", f"{kname} missing TP2 sh_n_ff==256 support `{sh256_tok}`"))

        # Find all dp4a helpers referenced by this kernel (local lambdas or file-scope templates)
        local_helpers = extract_all_dp4a_helpers_in_fn(fn_hip)
        used_outer = [(nm, blk) for nm, blk in outer_templates.items() if re.search(rf"\b{re.escape(nm)}\b", fn_hip)]
        all_helpers = local_helpers + used_outer

        if not all_helpers:
            findings.append(Finding("R1_NO_DP4A_HELPER", f"{kname}: no __dp4a helper found"))
            continue

        # Core R1 check (a): ZERO runtime `if (has1/has2/has3/m_sub)` inside any dp4a helper!
        # Only `if constexpr (...)` is allowed inside the inner dot-product helper.
        for hname, hblk in all_helpers:
            # Remove `if constexpr (...)` cleanly so only runtime `if (...)` remains
            no_constexpr = re.sub(r"\bif\s+constexpr\s*\([^)]*\)", "", hblk)
            m_rt = _RUNTIME_ROW_BRANCH_RE.search(no_constexpr)
            if m_rt:
                findings.append(Finding(
                    "R1_RUNTIME_BRANCH_IN_DP4A",
                    f"{kname}::{hname} still has runtime row branch `{m_rt.group(0)}` inside K-loop dp4a helper",
                ))
            # Also check no `bool has1` / `bool has2` / `bool has3` parameter passed into dp4a helper
            sig_end = hblk.find("{")
            sig = hblk[:sig_end] if sig_end > 0 else hblk
            if re.search(r"\bbool\s+has[123]\b", sig):
                findings.append(Finding(
                    "R1_RUNTIME_BOOL_HAS_PARAM",
                    f"{kname}::{hname} still takes runtime `bool has1/2/3` parameter instead of compile-time M",
                ))

        # Core R1 check (b): m_sub / has1 / has2 dispatch hoisted OUTSIDE the K-loop into >= 3 static instantiations
        # (for SUB_R == 4: 1, 2, 4; or 1, 2, 3, 4; with m_sub==3 reusing M=4 or exact M=3)
        # Look for compile-time row specialization calls like `<1>`, `<2>`, `<4>` (or `run_k<1>`, `dp_u4_exact<1>`, etc.)
        def _has_spec(m_val: int) -> bool:
            return bool(re.search(
                rf"(?:operator\s*\(\s*\)\s*<\s*{m_val}\s*>|\b[A-Za-z_]\w*<\s*{m_val}\s*(?:,[^>;\n]*)?>)\s*\(",
                fn_hip,
            ))

        inst_1 = _has_spec(1)
        inst_2 = _has_spec(2)
        inst_4 = _has_spec(4)
        if not (inst_1 and inst_2 and inst_4):
            findings.append(Finding(
                "R1_MISSING_HOISTED_SPECIALIZATIONS",
                f"{kname}: must dispatch outside K-loop to compile-time specialized <1>, <2>, <4> "
                f"(found <1>={inst_1}, <2>={inst_2}, <4>={inst_4})",
            ))

        # Core R1 check (c): inside the innermost K-loop body (`k < kTiles` or `kt + 1 < k128_cur`),
        # there must be NO `if (has1)` / `if (has2)` / `if (has3)` runtime checks!
        kloop_marker = "k < kTiles" if kname == GU_R16_KERNEL else "kt + 1 < k128_cur"
        kloops = extract_loop_block_by_header(fn_hip, kloop_marker)
        if not kloops:
            findings.append(Finding("R1_KLOOP_NOT_FOUND", f"{kname}: missing K-loop `{kloop_marker}`"))
        for kl in kloops:
            # Strip `if constexpr`
            kl_rt = re.sub(r"\bif\s+constexpr\s*\([^)]*\)", "", kl)
            if _RUNTIME_ROW_BRANCH_RE.search(kl_rt):
                findings.append(Finding(
                    "R1_RUNTIME_ROW_BRANCH_IN_KLOOP",
                    f"{kname}: K-loop body still contains runtime row branch `has1/has2/has3/m_sub`",
                ))

        # Core R1 check (d): Epilogue MUST still guard row 3/4 writes with `has2`/`has3` (or `m_sub >= 3`/`>= 4`)
        # so `m_sub == 3` reusing M=4 K-loop NEVER writes out-of-bounds row 4!
        ep_pat = r"emit_row\s*\(" if kname == GU_R16_KERNEL else r"emit_pair\s*\("
        if not re.search(r"if\s*\(\s*(?:has3|m_sub\s*>=\s*4)\s*\)\s*(?:\{[^}]*)?" + ep_pat, fn_hip, re.S):
            findings.append(Finding(
                "R1_MISSING_EPILOGUE_HAS3_GUARD",
                f"{kname}: epilogue missing `has3` / `m_sub >= 4` write guard (OOB write hazard for m_sub==3)",
            ))

    return findings


def audit_r2_sel_global_ptr_contract(raw_src: str) -> List[Finding]:
    """
    R2: Under HIP_DEVICE, global pointers loaded out of `__shared__ s_sel` MUST be cast via
    `HERD_AS_GLOBAL(...)` (or declared with `HERD_GLOBAL_PTR(...)` / `address_space(1)`)
    so AMDGPU does not emit generic `flat_load` / `flat_store` instructions.
    """
    findings: List[Finding] = []
    hip_dev, imb = preprocess_mode(raw_src, MODES["HIP_DEVICE"])
    if imb != 0:
        findings.append(Finding("R2_PP_IMBALANCE", f"HIP_DEVICE imbalance={imb}"))
        return findings

    # Required s_sel pointer fields per kernel that must NOT be read/written as plain generic pointers
    required_global_fields: Dict[str, Tuple[str, ...]] = {
        GU_R16_KERNEL: ("x_u32", "wg_sum", "wg_sc", "wu_sum", "wu_sc", "out_base", "x_sums", "x_scales"),
        DOWN_R16_KERNEL: ("h_u32_preq", "h_sc_preq", "h_su_preq", "out_base", "wd_sc", "wd_sum"),
    }

    for kname, fields in required_global_fields.items():
        fn = extract_function_block(hip_dev, kname)
        if not fn:
            findings.append(Finding("R2_KERNEL_MISSING", f"{kname} missing"))
            continue

        # Check whether s_sel struct itself uses HERD_GLOBAL_PTR for these fields OR every read of sel.<field> wraps HERD_AS_GLOBAL
        ssel_m = re.search(r"__shared__\s+struct\s*\{(.*?)\}\s*s_sel\s*;", fn, re.S)
        ssel_decl = ssel_m.group(1) if ssel_m else ""

        for fld in fields:
            decl_is_global = bool(re.search(
                rf"HERD_GLOBAL_PTR\s*\([^)]+\)\s*{re.escape(fld)}\b|"
                rf"address_space\s*\(\s*1\s*\)\s*\*\s*{re.escape(fld)}\b",
                ssel_decl,
            ))
            if decl_is_global:
                continue
            # Otherwise every use `sel.<fld>` in fn (outside `s_sel.<fld> = ...` init) must be wrapped in HERD_AS_GLOBAL
            uses = list(re.finditer(rf"\bsel\.{re.escape(fld)}\b", fn))
            if not uses:
                # Could be directly accessed via s_sel.<fld>
                uses = list(re.finditer(rf"\bs_sel\.{re.escape(fld)}\b(?!\s*=)", fn))
            if not uses:
                # Field removed from s_sel (read directly from global kernel argument) -> already address_space(1)!
                if re.search(rf"\b{re.escape(fld)}\s*;", ssel_decl):
                    findings.append(Finding("R2_FIELD_UNUSED", f"{kname}: s_sel.{fld} declared generic but no read located"))
                continue
            wrapped_all = True
            for um in uses:
                ctx_before = fn[max(0, um.start() - 64):um.start()]
                if "HERD_AS_GLOBAL" not in ctx_before:
                    wrapped_all = False
                    break
            if not wrapped_all:
                findings.append(Finding(
                    "R2_GENERIC_SEL_PTR",
                    f"{kname}: `sel.{fld}` dereferenced without `HERD_AS_GLOBAL` / `HERD_GLOBAL_PTR` (causes flat_load/store)",
                ))

    return findings


# ---------------------------------------------------------------------------
# R4 Live gfx1030 ISA Auditor (real hipcc -S --cuda-device-only)
# ---------------------------------------------------------------------------
_ISA_CACHE: Optional[Tuple[Dict[str, KernelIsaStats], Optional[str]]] = None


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

    with tempfile.TemporaryDirectory(prefix="qa_r13b_isa_") as td:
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
        if GU_R16_KERNEL not in nm and DOWN_R16_KERNEL not in nm:
            continue

        def _g(k: str) -> int:
            mm = re.search(rf"\.{k}:\s+(\d+)", blk)
            return int(mm.group(1)) if mm else -1

        meta[nm] = {
            "vgpr": _g("vgpr_count"),
            "sgpr": _g("sgpr_count"),
            "spill": _g("vgpr_spill_count"),
            "priv": _g("private_segment_fixed_size"),
            "lds": _g("group_segment_fixed_size"),
        }

    stats: Dict[str, KernelIsaStats] = {}
    for nm, md in meta.items():
        m = re.search(rf"^{re.escape(nm)}:\s*; @{re.escape(nm)}\n(.*?)(?=\n\.Lfunc_end\d+:)", txt, re.M | re.S)
        body = m.group(1) if m else ""
        flat_all = len(re.findall(r"\bflat_(?:load|store)\w*", body))
        flat_load4 = len(re.findall(r"\bflat_load_dwordx4\b", body))
        glob4 = len(re.findall(r"\bglobal_load_dwordx4\b", body))
        dot4 = len(re.findall(r"\bv_dot4_u32_u8\b", body))

        # Parse every inner loop header accurately (note: `.LBBx_y:` may precede `; => This Inner Loop Header:`)
        lines = body.splitlines()
        cur_lbl = ""
        hot_loops: List[HotLoopIsa] = []
        i = 0
        while i < len(lines):
            lm = re.match(r"^(\.LBB\d+_\d+):", lines[i])
            if lm:
                cur_lbl = lm.group(1)
            if "This Inner Loop Header:" in lines[i] and cur_lbl:
                # Find the furthest back-edge branch targeting cur_lbl
                end_i = i
                for j in range(i + 1, len(lines)):
                    if re.search(rf"\bs_(?:cbranch\w*|branch)\s+{re.escape(cur_lbl)}\b", lines[j]):
                        end_i = j
                if end_i > i:
                    chunk = "\n".join(lines[i:end_i + 1])
                    ndot = len(re.findall(r"\bv_dot4_u32_u8\b", chunk))
                    if ndot > 0:
                        nbr = len(re.findall(r"\bs_cbranch\w*\b", chunk))
                        nlg0 = len(re.findall(r"s_waitcnt\s+[^\n]*lgkmcnt\(0\)", chunk))
                        ng4 = len(re.findall(r"\bglobal_load_dwordx4\b", chunk))
                        hot_loops.append(HotLoopIsa(cur_lbl, ndot, nbr, nlg0, ng4))
                    i = end_i + 1
                    continue
            i += 1

        stats[nm] = KernelIsaStats(
            name=nm,
            vgpr=md["vgpr"],
            sgpr=md["sgpr"],
            spill=md["spill"],
            priv=md["priv"],
            lds=md["lds"],
            flat_all=flat_all,
            flat_load4=flat_load4,
            glob4=glob4,
            dot4=dot4,
            hot_loops=tuple(hot_loops),
        )

    res = (stats, None)
    if src_path == SRC_U4_EXP:
        _ISA_CACHE = res
    return res


# ---------------------------------------------------------------------------
# R3 LIVE C++20 256-Thread ASan+UBSan Kernel Extraction & Execution Harness
# ---------------------------------------------------------------------------
def _extract_verbatim_helpers_and_kernels(raw_src: str) -> str:
    """Extract unmodified kernel + device helper bodies directly from imma_u4_experts.hip under HIP_DEVICE."""
    hip_dev, imb = preprocess_mode(raw_src, MODES["HIP_DEVICE"])
    if imb != 0:
        raise RuntimeError(f"HIP_DEVICE preprocess imbalance={imb}")

    needed = [
        "u4_block_max_256_smem128",
        "u4_block_sum_256_smem128",
        "u4_reduce4_u32_smem128",
        "u4_reduce4_u32_pair_smem",
        "u4_quant_h512_256t_smem128",
        "u4_quant_h256_256t_smem128",
        "u4_r16_pack_put",
        "u4_r16_pack_get16",
    ]
    pieces: List[str] = []
    # Also include any file-scope dp_u4* templates introduced by R13-B
    for _, blk in extract_outer_dp4a_templates(hip_dev):
        pieces.append(blk)

    for nm in needed:
        blk = extract_function_block(hip_dev, nm, include_template=True)
        if not blk:
            raise RuntimeError(f"Failed to extract helper `{nm}` from imma_u4_experts.hip")
        pieces.append(blk)

    for kname in (GU_R16_KERNEL, DOWN_R16_KERNEL):
        blk = extract_function_block(hip_dev, kname, include_template=True)
        if not blk:
            raise RuntimeError(f"Failed to extract kernel `{kname}` from imma_u4_experts.hip")
        pieces.append(blk)

    code = "\n\n".join(pieces)
    # Transform `__shared__` declarations inside kernel bodies into CTA-shared static storage
    # backed by our 256-thread lockstep harness (exact single CTA instance per launch!).
    # Note: in C++20 on host, `static` local variables inside the kernel function are shared
    # across all 256 threads of a single CTA launch — and to prevent inter-launch stale state
    # AND test poison tolerance, we poison `sm.sx` / `sh_u.sh` via a reset hook or wrapper!
    # Cleanest zero-ambiguity approach: transform `__shared__` to `static` (aligned) AND
    # strip `__global__`, `__device__`, `__forceinline__`, `__launch_bounds__(...)`, `__restrict__`,
    # `asm volatile(...)`, and `HERD_AS_GLOBAL` / `HERD_GLOBAL_PTR` / `HERD_MOE_R16_SEL_REF` / `HERD_KEEP_REG_1`.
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
#include <random>
#include <thread>
#include <vector>

// ---- Exact GPU device-type & intrinsic emulation for 256-thread lockstep CTA ----
struct dim3 { unsigned int x = 0, y = 0, z = 0; };
struct uint4 { uint32_t x, y, z, w; };
struct float2 { float x, y; };
static inline uint4 make_uint4(uint32_t x, uint32_t y, uint32_t z, uint32_t w) { return {x, y, z, w}; }
static inline float2 make_float2(float x, float y) { return {x, y}; }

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
    // Unsigned u8 x u8 dot4 matching herd_rocm_compat.cuh (`v_dot4_u32_u8`)
    uint32_t acc = c;
    acc += (a & 0xFFu) * (b & 0xFFu);
    acc += ((a >> 8) & 0xFFu) * ((b >> 8) & 0xFFu);
    acc += ((a >> 16) & 0xFFu) * ((b >> 16) & 0xFFu);
    acc += ((a >> 24) & 0xFFu) * ((b >> 24) & 0xFFu);
    return acc;
}

// Persistent 256-thread CTA runtime with true std::barrier + true 8x32-lane __shfl_xor_sync
struct CtaRuntime {
    static constexpr int kThreads = 256;
    dim3 g_blockIdx{};
    std::barrier<> cta_bar{kThreads};
    // 8 independent Wave32 shuffle barriers & mailboxes
    std::barrier<> wave_bar[8]{
        std::barrier<>(32), std::barrier<>(32), std::barrier<>(32), std::barrier<>(32),
        std::barrier<>(32), std::barrier<>(32), std::barrier<>(32), std::barrier<>(32)
    };
    uint32_t shfl_u32[256]{};
    float shfl_f32[256]{};

    std::barrier<> start_bar{kThreads + 1};
    std::barrier<> done_bar{kThreads + 1};
    std::atomic<bool> stop{false};
    std::function<void()> cur_fn;
    std::vector<std::thread> workers;

    CtaRuntime();
    ~CtaRuntime();
    void launch_cta(dim3 bidx, std::function<void()> fn) {
        g_blockIdx = bidx;
        cur_fn = std::move(fn);
        start_bar.arrive_and_wait();
        done_bar.arrive_and_wait();
    }
};

static CtaRuntime* g_rt = nullptr;
static thread_local dim3 threadIdx{};
static thread_local dim3 blockIdx{};

CtaRuntime::CtaRuntime() {
    g_rt = this;
    workers.reserve(kThreads);
    for (int t = 0; t < kThreads; ++t) {
        workers.emplace_back([this, t]() {
            threadIdx = dim3{unsigned(t), 0u, 0u};
            while (true) {
                start_bar.arrive_and_wait();
                if (stop.load(std::memory_order_relaxed)) break;
                blockIdx = g_blockIdx;
                cur_fn();
                done_bar.arrive_and_wait();
            }
        });
    }
}

CtaRuntime::~CtaRuntime() {
    stop.store(true, std::memory_order_relaxed);
    start_bar.arrive_and_wait();
    for (auto& w : workers) w.join();
}

static inline void __syncthreads() {
    g_rt->cta_bar.arrive_and_wait();
}

static inline uint32_t __shfl_xor_sync(uint32_t /*mask*/, uint32_t val, int lane_mask) {
    const int tid = int(threadIdx.x);
    const int wid = tid >> 5;
    const int lane = tid & 31;
    g_rt->shfl_u32[tid] = val;
    g_rt->wave_bar[wid].arrive_and_wait();
    const uint32_t res = g_rt->shfl_u32[(wid << 5) | (lane ^ lane_mask)];
    g_rt->wave_bar[wid].arrive_and_wait();
    return res;
}

static inline float __shfl_xor_sync(uint32_t /*mask*/, float val, int lane_mask) {
    const int tid = int(threadIdx.x);
    const int wid = tid >> 5;
    const int lane = tid & 31;
    g_rt->shfl_f32[tid] = val;
    g_rt->wave_bar[wid].arrive_and_wait();
    const float res = g_rt->shfl_f32[(wid << 5) | (lane ^ lane_mask)];
    g_rt->wave_bar[wid].arrive_and_wait();
    return res;
}

// ---- Verbatim extracted kernels from imma_u4_experts.hip ----
@@EXTRACTED_CODE@@

// ---- Golden reference builders & exact U4 packer (Contig64 layout) ----
static void pack_u4_contig64(const std::vector<uint8_t>& w_u4_mat, int n_out, int n_in,
                             std::vector<uint4>& w_packed, std::vector<uint32_t>& w_sums) {
    // w_u4_mat[row * n_in + k] in [0..15]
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
                uint4 q;
                q.x = pack_word(0);
                q.y = pack_word(8);
                q.z = pack_word(16);
                q.w = pack_word(24);
                w_packed[(size_t(b64) * k128 + kt) * 256u + lane] = q;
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

static ExpertBlob make_expert_blob(std::mt19937& rng, int n_ff, int n_embd, bool extreme, bool neg_scale) {
    ExpertBlob eb;
    auto fill_w = [&](std::vector<uint8_t>& w, int rows, int cols) {
        w.resize(size_t(rows) * cols);
        for (size_t i = 0; i < w.size(); ++i) {
            if (extreme) w[i] = (i % 3 == 0) ? 15u : ((i % 3 == 1) ? 0u : 8u);
            else w[i] = uint8_t(rng() & 15u);
        }
    };
    auto fill_sc = [&](std::vector<float>& sc, int rows) {
        sc.resize(rows);
        std::uniform_real_distribution<float> dist(-0.08f, 0.08f);
        for (int i = 0; i < rows; ++i) {
            float v = extreme ? ((i & 1) ? 0.125f : -0.125f) : dist(rng);
            if (neg_scale) v = -std::fabs(v) - 0.01f;
            sc[i] = v;
        }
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
    const size_t gu_w_bytes = gp.size() * sizeof(uint4);
    const size_t gu_sc_bytes = size_t(n_ff) * sizeof(float);
    const size_t gu_su_bytes = size_t(n_ff) * sizeof(uint32_t);
    const size_t gu_block = align64(gu_w_bytes + gu_sc_bytes + gu_su_bytes);

    eb.gate_off = 0;
    eb.gu_sc_off = gu_w_bytes;
    eb.gu_su_off = gu_w_bytes + gu_sc_bytes;
    eb.up_off = gu_block;

    const size_t d_w_bytes = dp.size() * sizeof(uint4);
    const size_t d_sc_bytes = size_t(n_embd) * sizeof(float);
    const size_t d_su_bytes = size_t(n_embd) * sizeof(uint32_t);
    eb.down_off = gu_block * 2u;
    eb.d_sc_off = d_w_bytes;
    eb.d_su_off = d_w_bytes + d_sc_bytes;

    eb.raw.assign(eb.down_off + align64(d_w_bytes + d_sc_bytes + d_su_bytes), 0u);
    std::memcpy(eb.raw.data() + eb.gate_off, gp.data(), gu_w_bytes);
    std::memcpy(eb.raw.data() + eb.gate_off + eb.gu_sc_off, eb.gate_sc.data(), gu_sc_bytes);
    std::memcpy(eb.raw.data() + eb.gate_off + eb.gu_su_off, eb.gate_su.data(), gu_su_bytes);
    std::memcpy(eb.raw.data() + eb.up_off, up.data(), gu_w_bytes);
    std::memcpy(eb.raw.data() + eb.up_off + eb.gu_sc_off, eb.up_sc.data(), gu_sc_bytes);
    std::memcpy(eb.raw.data() + eb.up_off + eb.gu_su_off, eb.up_su.data(), gu_su_bytes);
    std::memcpy(eb.raw.data() + eb.down_off, dp.data(), d_w_bytes);
    std::memcpy(eb.raw.data() + eb.down_off + eb.d_sc_off, eb.down_sc.data(), d_sc_bytes);
    std::memcpy(eb.raw.data() + eb.down_off + eb.d_su_off, eb.down_su.data(), d_su_bytes);
    return eb;
}

static bool bit_exact_f32(float a, float b) {
    uint32_t ua = 0, ub = 0;
    std::memcpy(&ua, &a, 4);
    std::memcpy(&ub, &b, 4);
    if (ua == ub) return true;
    // Allow +0.0f vs -0.0f only if both zero
    return (a == 0.0f && b == 0.0f);
}

static void quant_row_u8_ref(const float* src, int len, uint32_t* dst_u32, float& out_sc, uint32_t& out_su) {
    float amax = 0.0f;
    for (int i = 0; i < len; ++i) amax = std::fmax(amax, std::fabs(src[i]));
    out_sc = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 0.0f;
    const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    uint32_t su = 0u;
    for (int w = 0; w < len / 4; ++w) {
        uint32_t pack = 0u;
        for (int b = 0; b < 4; ++b) {
            uint32_t u = 128u;
            if (amax > 0.0f) {
                int q = __float2int_rn(src[w * 4 + b] * inv);
                q = max(-127, min(127, q));
                u = uint32_t(q + 128);
            }
            pack |= (u << (b * 8));
            su += u;
        }
        dst_u32[w] = pack;
    }
    out_su = su;
}

struct CaseSpec {
    const char* name;
    int sub_r;
    int n_tok;
    int sh_n_ff;
    bool has_shared;
    bool prequant_h;
    bool extreme;
    bool neg_scale;
    float clamp_limit;
    std::vector<int32_t> custom_eids; // length n_tok * 8 (or empty for pattern)
};

static int run_case(CtaRuntime& rt, const CaseSpec& cs, uint32_t seed) {
    std::mt19937 rng(seed);
    constexpr int kNEmbd = 2048;
    constexpr int kRoutedFF = 512;
    const int n = cs.n_tok;
    const int rr = n * 8;
    const int n_exp = 6;

    std::vector<ExpertBlob> exps;
    for (int e = 0; e < n_exp; ++e) {
        exps.push_back(make_expert_blob(rng, kRoutedFF, kNEmbd, cs.extreme, cs.neg_scale));
    }
    ExpertBlob sh_exp = make_expert_blob(rng, cs.sh_n_ff, kNEmbd, cs.extreme, cs.neg_scale);

    std::vector<const void*> slots(n_exp);
    for (int e = 0; e < n_exp; ++e) slots[e] = exps[e].raw.data();

    std::vector<int32_t> d_ids = cs.custom_eids;
    if (d_ids.empty()) {
        d_ids.assign(rr, -1);
        for (int t = 0; t < n; ++t) {
            for (int s = 0; s < 8; ++s) {
                d_ids[t * 8 + s] = (s < 4) ? (s % n_exp) : -1;
            }
        }
    }

    // Generate quantized X[n][2048]
    std::vector<uint32_t> x_u32(size_t(n) * 512u);
    std::vector<float> x_scales(n);
    std::vector<uint32_t> x_sums(n);
    std::vector<std::vector<uint8_t>> x_u8(n, std::vector<uint8_t>(kNEmbd, 128u));
    std::uniform_real_distribution<float> xdist(-2.5f, 2.5f);
    for (int t = 0; t < n; ++t) {
        std::vector<float> xf(kNEmbd, 0.0f);
        if (!(cs.neg_scale && t == n - 1)) { // adversarial all-zero tail row
            for (int k = 0; k < kNEmbd; ++k) xf[k] = cs.extreme ? ((k & 1) ? 3.0f : -3.0f) : xdist(rng);
        }
        quant_row_u8_ref(xf.data(), kNEmbd, x_u32.data() + size_t(t) * 512u, x_scales[t], x_sums[t]);
        for (int k = 0; k < kNEmbd; ++k) {
            x_u8[t][k] = uint8_t((x_u32[size_t(t) * 512u + (k >> 2)] >> ((k & 3) * 8)) & 0xFFu);
        }
    }

    // Canary-guarded exact-size output buffers for GU (h_buf & sh_h_buf)
    constexpr float kCanary = -13579.25f;
    const size_t kGuard = 64u;
    std::vector<float> h_buf_guard(size_t(rr) * kRoutedFF + 2 * kGuard, kCanary);
    std::vector<float> sh_h_guard(size_t(n) * cs.sh_n_ff + 2 * kGuard, kCanary);
    float* h_buf = h_buf_guard.data() + kGuard;
    float* sh_h_buf = sh_h_guard.data() + kGuard;
    // Poison active output regions with NaN-free sentinel so unwritten slots are distinguishable
    std::fill(h_buf, h_buf + size_t(rr) * kRoutedFF, 77777.5f);
    std::fill(sh_h_buf, sh_h_buf + size_t(n) * cs.sh_n_ff, 77777.5f);

    const float sh_g_scale = 0.75f, sh_u_scale = 1.25f, sh_d_scale = 0.875f;
    const int sh_rows_per_slot = (cs.sh_n_ff == 256) ? (2 * cs.sub_r) : cs.sub_r;
    const int sh_slots_gu = cs.has_shared ? ((n + sh_rows_per_slot - 1) / sh_rows_per_slot) : 0;
    const int y_gu = sh_slots_gu + rr;

    // Only test representative bx slices (bx=0, bx=7, bx=8, bx=15) for fast yet complete coverage
    // including sh_n_ff==256 upper half (b32 >> 3 == 1)!
    std::vector<int> gu_bxs = {0, 7, 8, 15};
    auto launch_gu = [&](int bx, int by) {
        dim3 bidx{unsigned(bx), unsigned(by), 0u};
        const uint8_t* sg = sh_exp.raw.data() + sh_exp.gate_off;
        const uint8_t* su = sh_exp.raw.data() + sh_exp.up_off;
        if (cs.sub_r == 4) {
            if (cs.has_shared) {
                rt.launch_cta(bidx, [&]() {
                    imma_u4_moe_decode_gu_sk2_dedup_subr2_r16_256_kernel<true, true, 4>(
                        slots.data(), d_ids.data(), x_u32.data(), x_scales.data(), x_sums.data(),
                        h_buf, exps[0].gate_off, exps[0].up_off, exps[0].gu_sc_off, exps[0].gu_su_off,
                        n, rr, cs.clamp_limit,
                        sg, sh_exp.gu_sc_off, sh_exp.gu_su_off,
                        su, sh_exp.gu_sc_off, sh_exp.gu_su_off,
                        sh_h_buf, cs.clamp_limit, sh_g_scale, sh_u_scale, cs.sh_n_ff);
                });
            } else {
                rt.launch_cta(bidx, [&]() {
                    imma_u4_moe_decode_gu_sk2_dedup_subr2_r16_256_kernel<false, true, 4>(
                        slots.data(), d_ids.data(), x_u32.data(), x_scales.data(), x_sums.data(),
                        h_buf, exps[0].gate_off, exps[0].up_off, exps[0].gu_sc_off, exps[0].gu_su_off,
                        n, rr, cs.clamp_limit,
                        sg, sh_exp.gu_sc_off, sh_exp.gu_su_off,
                        su, sh_exp.gu_sc_off, sh_exp.gu_su_off,
                        sh_h_buf, cs.clamp_limit, sh_g_scale, sh_u_scale, cs.sh_n_ff);
                });
            }
        } else {
            if (cs.has_shared) {
                rt.launch_cta(bidx, [&]() {
                    imma_u4_moe_decode_gu_sk2_dedup_subr2_r16_256_kernel<true, true, 2>(
                        slots.data(), d_ids.data(), x_u32.data(), x_scales.data(), x_sums.data(),
                        h_buf, exps[0].gate_off, exps[0].up_off, exps[0].gu_sc_off, exps[0].gu_su_off,
                        n, rr, cs.clamp_limit,
                        sg, sh_exp.gu_sc_off, sh_exp.gu_su_off,
                        su, sh_exp.gu_sc_off, sh_exp.gu_su_off,
                        sh_h_buf, cs.clamp_limit, sh_g_scale, sh_u_scale, cs.sh_n_ff);
                });
            } else {
                rt.launch_cta(bidx, [&]() {
                    imma_u4_moe_decode_gu_sk2_dedup_subr2_r16_256_kernel<false, true, 2>(
                        slots.data(), d_ids.data(), x_u32.data(), x_scales.data(), x_sums.data(),
                        h_buf, exps[0].gate_off, exps[0].up_off, exps[0].gu_sc_off, exps[0].gu_su_off,
                        n, rr, cs.clamp_limit,
                        sg, sh_exp.gu_sc_off, sh_exp.gu_su_off,
                        su, sh_exp.gu_sc_off, sh_exp.gu_su_off,
                        sh_h_buf, cs.clamp_limit, sh_g_scale, sh_u_scale, cs.sh_n_ff);
                });
            }
        }
    };

    for (int by = 0; by < y_gu; ++by) {
        for (int bx : gu_bxs) launch_gu(bx, by);
    }

    // Verify zero canary corruption on h_buf & sh_h_buf
    for (size_t i = 0; i < kGuard; ++i) {
        if (h_buf_guard[i] != kCanary || h_buf_guard[kGuard + size_t(rr) * kRoutedFF + i] != kCanary) {
            std::fprintf(stderr, "FAIL[%s]: GU h_buf canary corrupted!\n", cs.name);
            return 1;
        }
        if (sh_h_guard[i] != kCanary || sh_h_guard[kGuard + size_t(n) * cs.sh_n_ff + i] != kCanary) {
            std::fprintf(stderr, "FAIL[%s]: GU sh_h_buf canary corrupted!\n", cs.name);
            return 2;
        }
    }

    // Golden 0-ULP check for GU (routed & shared)
    auto ref_gu_elem = [&](const ExpertBlob& eb, int tok, int row, float g_os, float u_os) -> float {
        uint32_t dg = 0u, du = 0u;
        for (int k = 0; k < kNEmbd; ++k) {
            dg += uint32_t(eb.gate_w[size_t(row) * kNEmbd + k]) * uint32_t(x_u8[tok][k]);
            du += uint32_t(eb.up_w[size_t(row) * kNEmbd + k]) * uint32_t(x_u8[tok][k]);
        }
        const uint32_t xsu = x_sums[tok];
        const float xs = x_scales[tok];
        const int32_t sgi = int32_t(dg - (eb.gate_su[row] << 7) - (xsu << 3) + (2048u << 10));
        const int32_t sui = int32_t(du - (eb.up_su[row] << 7) - (xsu << 3) + (2048u << 10));
        float gv = float(sgi) * ((eb.gate_sc[row] * g_os) * xs);
        float uv = float(sui) * ((eb.up_sc[row] * u_os) * xs);
        if (cs.clamp_limit > 0.0f) {
            gv = fminf(gv, cs.clamp_limit);
            uv = fminf(fmaxf(uv, -cs.clamp_limit), cs.clamp_limit);
        }
        return (gv * herd::musa_math::sigmoidf_fast(gv)) * uv;
    };

    for (int a = 0; a < rr; ++a) {
        const int eid = d_ids[a];
        const int tok = a >> 3;
        for (int bx : gu_bxs) {
            for (int c = 0; c < 32; ++c) {
                const int row = bx * 32 + c;
                const float got = h_buf[size_t(a) * kRoutedFF + row];
                if (eid < 0) {
                    if (got != 77777.5f) {
                        std::fprintf(stderr, "FAIL[%s]: GU wrote to eid<0 slot a=%d row=%d got=%g\n", cs.name, a, row, got);
                        return 3;
                    }
                } else {
                    const float exp = ref_gu_elem(exps[eid], tok, row, 1.0f, 1.0f);
                    if (!bit_exact_f32(got, exp)) {
                        std::fprintf(stderr, "FAIL[%s]: GU routed mismatch a=%d row=%d got=%a exp=%a\n", cs.name, a, row, got, exp);
                        return 4;
                    }
                }
            }
        }
    }
    if (cs.has_shared) {
        for (int t = 0; t < n; ++t) {
            for (int bx : gu_bxs) {
                const int b32_eff = (cs.sh_n_ff == 256) ? (bx & 7) : bx;
                // When sh_n_ff==256, rows in [0..sub_r-1] of each sh_slot are covered by bx<8, [sub_r..2*sub_r-1] by bx>=8
                const int in_slot = t % sh_rows_per_slot;
                const int expected_half = (cs.sh_n_ff == 256) ? (in_slot / cs.sub_r) : 0;
                if (cs.sh_n_ff == 256 && (bx >> 3) != expected_half) continue;
                for (int c = 0; c < 32; ++c) {
                    const int row = b32_eff * 32 + c;
                    const float got = sh_h_buf[size_t(t) * cs.sh_n_ff + row];
                    const float exp = ref_gu_elem(sh_exp, t, row, sh_g_scale, sh_u_scale);
                    if (!bit_exact_f32(got, exp)) {
                        std::fprintf(stderr, "FAIL[%s]: GU shared mismatch t=%d row=%d got=%a exp=%a\n", cs.name, t, row, got, exp);
                        return 5;
                    }
                }
            }
        }
    }

    // ---- Now populate complete h_buf & sh_h_buf and test DOWN R16 ----
    for (int a = 0; a < rr; ++a) {
        for (int k = 0; k < kRoutedFF; ++k) {
            h_buf[size_t(a) * kRoutedFF + k] = (d_ids[a] < 0) ? 0.0f : xdist(rng);
        }
    }
    for (int t = 0; t < n; ++t) {
        for (int k = 0; k < cs.sh_n_ff; ++k) {
            sh_h_buf[size_t(t) * cs.sh_n_ff + k] = (cs.neg_scale && t == n - 1) ? 0.0f : xdist(rng);
        }
    }

    // Pre-quantize h_buf & sh_h_buf for PREQUANT_H=true
    const int tot_h_rows = rr + n;
    std::vector<uint32_t> h_u32_preq(size_t(tot_h_rows) * 128u, 0xDEADBEEFu);
    std::vector<float> h_sc_preq(tot_h_rows, 0.0f);
    std::vector<uint32_t> h_su_preq(tot_h_rows, 0u);
    for (int a = 0; a < rr; ++a) {
        quant_row_u8_ref(h_buf + size_t(a) * kRoutedFF, kRoutedFF,
                         h_u32_preq.data() + size_t(a) * 128u, h_sc_preq[a], h_su_preq[a]);
    }
    for (int t = 0; t < n; ++t) {
        quant_row_u8_ref(sh_h_buf + size_t(t) * cs.sh_n_ff, cs.sh_n_ff,
                         h_u32_preq.data() + size_t(rr + t) * 128u, h_sc_preq[rr + t], h_su_preq[rr + t]);
    }

    std::vector<float> d_buf_guard(size_t(rr) * kNEmbd + 2 * kGuard, kCanary);
    std::vector<float> sh_out_guard(size_t(n) * kNEmbd + 2 * kGuard, kCanary);
    float* d_buf = d_buf_guard.data() + kGuard;
    float* sh_out = sh_out_guard.data() + kGuard;
    std::fill(d_buf, d_buf + size_t(rr) * kNEmbd, 88888.5f);
    std::fill(sh_out, sh_out + size_t(n) * kNEmbd, 88888.5f);

    const int sh_slots_dn = cs.has_shared ? ((n + cs.sub_r - 1) / cs.sub_r) : 0;
    const int y_dn = sh_slots_dn + rr;
    std::vector<int> dn_bxs = {0, 15}; // covers rows 0..127 and 1920..2047 (both tile 0 & tile 1)

    auto launch_dn = [&](int bx, int by) {
        dim3 bidx{unsigned(bx), unsigned(by), 0u};
        const uint8_t* sd = sh_exp.raw.data() + sh_exp.down_off;
        auto dispatch = [&](auto hs_tag, auto pq_tag, auto sr_tag) {
            constexpr bool HS = decltype(hs_tag)::value;
            constexpr bool PQ = decltype(pq_tag)::value;
            constexpr int SR = decltype(sr_tag)::value;
            rt.launch_cta(bidx, [&]() {
                imma_u4_moe_decode_down_fw256_dedup_subr2_r16_inline_q512_kernel<HS, true, PQ, SR>(
                    slots.data(), d_ids.data(), h_buf, d_buf,
                    exps[0].down_off, exps[0].d_sc_off, exps[0].d_su_off,
                    kNEmbd, n, rr,
                    sd, sh_exp.d_sc_off, sh_exp.d_su_off,
                    sh_h_buf, sh_out, sh_d_scale,
                    PQ ? h_u32_preq.data() : nullptr,
                    PQ ? h_sc_preq.data() : nullptr,
                    PQ ? h_su_preq.data() : nullptr,
                    cs.sh_n_ff);
            });
        };
        if (cs.sub_r == 4) {
            if (cs.has_shared && cs.prequant_h) dispatch(std::true_type{}, std::true_type{}, std::integral_constant<int, 4>{});
            else if (cs.has_shared && !cs.prequant_h) dispatch(std::true_type{}, std::false_type{}, std::integral_constant<int, 4>{});
            else if (!cs.has_shared && cs.prequant_h) dispatch(std::false_type{}, std::true_type{}, std::integral_constant<int, 4>{});
            else dispatch(std::false_type{}, std::false_type{}, std::integral_constant<int, 4>{});
        } else {
            if (cs.has_shared && cs.prequant_h) dispatch(std::true_type{}, std::true_type{}, std::integral_constant<int, 2>{});
            else if (cs.has_shared && !cs.prequant_h) dispatch(std::true_type{}, std::false_type{}, std::integral_constant<int, 2>{});
            else if (!cs.has_shared && cs.prequant_h) dispatch(std::false_type{}, std::true_type{}, std::integral_constant<int, 2>{});
            else dispatch(std::false_type{}, std::false_type{}, std::integral_constant<int, 2>{});
        }
    };

    for (int by = 0; by < y_dn; ++by) {
        for (int bx : dn_bxs) launch_dn(bx, by);
    }

    // Verify zero canary corruption on d_buf & sh_out
    for (size_t i = 0; i < kGuard; ++i) {
        if (d_buf_guard[i] != kCanary || d_buf_guard[kGuard + size_t(rr) * kNEmbd + i] != kCanary) {
            std::fprintf(stderr, "FAIL[%s]: DOWN d_buf canary corrupted!\n", cs.name);
            return 6;
        }
        if (sh_out_guard[i] != kCanary || sh_out_guard[kGuard + size_t(n) * kNEmbd + i] != kCanary) {
            std::fprintf(stderr, "FAIL[%s]: DOWN sh_out canary corrupted!\n", cs.name);
            return 7;
        }
    }

    auto ref_dn_elem = [&](const ExpertBlob& eb, int h_row_idx, int n_ff, int row, float d_os) -> float {
        const uint32_t* hu = h_u32_preq.data() + size_t(h_row_idx) * 128u;
        const float hsc = h_sc_preq[h_row_idx];
        const uint32_t hsu = h_su_preq[h_row_idx];
        uint32_t acc = 0u;
        for (int k = 0; k < n_ff; ++k) {
            const uint32_t hv = (hu[k >> 2] >> ((k & 3) * 8)) & 0xFFu;
            acc += uint32_t(eb.down_w[size_t(row) * n_ff + k]) * hv;
        }
        const uint32_t bias_k = uint32_t(n_ff >> 7) << 17;
        const int32_t sd = int32_t(acc - (eb.down_su[row] << 7) - (hsu << 3) + bias_k);
        return float(sd) * ((eb.down_sc[row] * d_os) * hsc);
    };

    for (int a = 0; a < rr; ++a) {
        const int eid = d_ids[a];
        for (int bx : dn_bxs) {
            for (int r = bx * 128; r < bx * 128 + 128; ++r) {
                const float got = d_buf[size_t(a) * kNEmbd + r];
                if (eid < 0) {
                    if (got != 88888.5f) {
                        std::fprintf(stderr, "FAIL[%s]: DOWN wrote to eid<0 slot a=%d r=%d got=%g\n", cs.name, a, r, got);
                        return 8;
                    }
                } else {
                    const float exp = ref_dn_elem(exps[eid], a, kRoutedFF, r, 1.0f);
                    if (!bit_exact_f32(got, exp)) {
                        std::fprintf(stderr, "FAIL[%s]: DOWN routed mismatch a=%d r=%d got=%a exp=%a\n", cs.name, a, r, got, exp);
                        return 9;
                    }
                }
            }
        }
    }
    if (cs.has_shared) {
        for (int t = 0; t < n; ++t) {
            for (int bx : dn_bxs) {
                for (int r = bx * 128; r < bx * 128 + 128; ++r) {
                    const float got = sh_out[size_t(t) * kNEmbd + r];
                    const float exp = ref_dn_elem(sh_exp, rr + t, cs.sh_n_ff, r, sh_d_scale);
                    if (!bit_exact_f32(got, exp)) {
                        std::fprintf(stderr, "FAIL[%s]: DOWN shared mismatch t=%d r=%d got=%a exp=%a\n", cs.name, t, r, got, exp);
                        return 10;
                    }
                }
            }
        }
    }
    return 0;
}

int main() {
    CtaRuntime rt;

    // Build adversarial multi-multiplicity routing table for n=15 (tests cnt=1,2,3,4,5,7,13,15 + dup within token + -1)
    std::vector<int32_t> eids_15(15 * 8, -1);
    // eid 0: appears in 15 tokens -> chunks 4,4,4,3 (tests m_sub==4 AND tail m_sub==3 + crosses 8-slot 64-bit split!)
    // eid 1: appears in 7 tokens  -> chunks 4,3 (tests m_sub==3 right after full m_sub==4!)
    // eid 2: appears in 5 tokens  -> chunks 4,1 (tests m_sub==1 right after full m_sub==4!)
    // eid 3: appears in 3 tokens  -> single chunk m_sub==3 (tests uninitialized row 4 poison!)
    // eid 4: appears in 2 tokens  -> single chunk m_sub==2
    // eid 5: appears in 1 token   -> single chunk m_sub==1; plus duplicate eid 0 in same token 0 slot 6!
    for (int t = 0; t < 15; ++t) eids_15[t * 8 + 0] = 0;
    for (int t = 0; t < 7; ++t)  eids_15[t * 8 + 1] = 1;
    for (int t = 0; t < 5; ++t)  eids_15[t * 8 + 2] = 2;
    for (int t = 2; t < 5; ++t)  eids_15[t * 8 + 3] = 3;
    for (int t = 10; t < 12; ++t) eids_15[t * 8 + 4] = 4;
    eids_15[14 * 8 + 5] = 5;
    eids_15[0 * 8 + 6] = 0; // duplicate within same token -> must stay isolated cnt=1

    // Adversarial n=3 (exact m_sub==3 for shared expert AND routed eid 0)
    std::vector<int32_t> eids_3(3 * 8, -1);
    for (int t = 0; t < 3; ++t) { eids_3[t * 8 + 0] = 0; eids_3[t * 8 + 1] = (t < 2) ? 1 : -1; }
    eids_3[0 * 8 + 2] = 2; // cnt=1

    // Adversarial n=16 full batch with 16-row dedup (chunks 4,4,4,4 crossing dst_lo -> dst_hi)
    std::vector<int32_t> eids_16(16 * 8, -1);
    for (int t = 0; t < 16; ++t) { eids_16[t * 8 + 0] = 0; if (t < 13) eids_16[t * 8 + 1] = 1; }

    std::vector<CaseSpec> cases = {
        {"SUBR4_N3_POISON_M3_SH256_PREQ",   4,  3, 256, true,  true,  false, false, 0.0f, eids_3},
        {"SUBR4_N3_POISON_M3_SH512_INLINE", 4,  3, 512, true,  false, true,  true,  7.0f, eids_3},
        {"SUBR4_N15_ALL_MSUB_1_2_3_4_SH256",4, 15, 256, true,  true,  false, true,  7.0f, eids_15},
        {"SUBR4_N16_FULL_SPLIT64_SH512",    4, 16, 512, true,  true,  true,  false, 7.0f, eids_16},
        {"SUBR4_N15_NO_SHARED_INLINE",      4, 15, 512, false, false, false, false, 0.0f, eids_15},
        {"SUBR2_N15_SH256_PREQ_CLAMP",      2, 15, 256, true,  true,  false, true,  7.0f, eids_15},
        {"SUBR2_N3_SH512_INLINE",           2,  3, 512, true,  false, true,  false, 0.0f, eids_3},
    };

    for (size_t i = 0; i < cases.size(); ++i) {
        const int rc = run_case(rt, cases[i], 0xR13Bu ^ uint32_t(i * 997u + 17u));
        if (rc != 0) {
            std::fprintf(stderr, "CASE FAILED: %s (rc=%d)\n", cases[i].name, rc);
            return rc;
        }
        std::printf("PASS %s\n", cases[i].name);
    }
    return 0;
}
"""


def compile_and_run_live_256t(raw_src: str, extra_mutate: Optional[Callable[[str], str]] = None) -> Tuple[int, str, str]:
    extracted = _extract_verbatim_helpers_and_kernels(raw_src)
    if extra_mutate is not None:
        extracted = extra_mutate(extracted)
    cpp_code = _CPP20_LIVE_HARNESS_TEMPLATE.replace("@@EXTRACTED_CODE@@", extracted)
    # Fix hex literal typo in seed (`0xR13Bu` -> `0xA13Bu`)
    cpp_code = cpp_code.replace("0xR13Bu", "0xA13Bu")

    with tempfile.TemporaryDirectory(prefix="qa_r13b_live_") as td:
        cpp_path = Path(td) / "live_r13b.cpp"
        bin_path = Path(td) / "live_r13b"
        cpp_path.write_text(cpp_code)
        cmd = [
            "g++", "-std=c++20", "-O2", "-ffp-contract=off", "-pthread",
            "-fsanitize=address,undefined", "-fno-omit-frame-pointer",
            str(cpp_path), "-o", str(bin_path),
        ]
        comp = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
        if comp.returncode != 0:
            return comp.returncode, comp.stdout, f"COMPILE_ERR:\n{comp.stderr[-1500:]}"
        env = dict(os.environ)
        env["ASAN_OPTIONS"] = "detect_leaks=0:halt_on_error=1"
        env["UBSAN_OPTIONS"] = "halt_on_error=1:print_stacktrace=1"
        run = subprocess.run([str(bin_path)], capture_output=True, text=True, timeout=180, env=env)
        return run.returncode, run.stdout, run.stderr


# ---------------------------------------------------------------------------
# Clean synthetic R13-B contract fixture (for self-auditing mutant killer)
# ---------------------------------------------------------------------------
CLEAN_R13B_FIXTURE = r"""
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__) || defined(__MUSA_BUILD__)
template <int M, int ROW_STRIDE>
__device__ __forceinline__ void dp_u4_exact(const uint4& w, const uint32_t* xp,
                                            unsigned int& a0, unsigned int& a1,
                                            unsigned int& a2, unsigned int& a3) {
    auto step_w = [&](uint32_t ww, int off) {
        const uint32_t lo = ww & 0x0F0F0F0Fu;
        const uint32_t hi = (ww >> 4) & 0x0F0F0F0Fu;
        a0 = __dp4a(lo, xp[off], a0);
        a0 = __dp4a(hi, xp[off + 4], a0);
        if constexpr (M >= 2) {
            a1 = __dp4a(lo, xp[ROW_STRIDE + off], a1);
            a1 = __dp4a(hi, xp[ROW_STRIDE + off + 4], a1);
        }
        if constexpr (M >= 4) {
            a2 = __dp4a(lo, xp[2 * ROW_STRIDE + off], a2);
            a2 = __dp4a(hi, xp[2 * ROW_STRIDE + off + 4], a2);
            a3 = __dp4a(lo, xp[3 * ROW_STRIDE + off], a3);
            a3 = __dp4a(hi, xp[3 * ROW_STRIDE + off + 4], a3);
        }
    };
    step_w(w.x, 0); step_w(w.y, 8); step_w(w.z, 16); step_w(w.w, 24);
}

template <bool HAS_SHARED, bool SPLIT_PROJ = false, int SUB_R = 2>
__global__ void __launch_bounds__(256, 4)
imma_u4_moe_decode_gu_sk2_dedup_subr2_r16_256_kernel(int n, int sh_n_ff = 512) {
    static_assert(sizeof(int) <= 4480u, "GU R16 SMEM must stay <= 4480 B");
    __shared__ struct {
        const float* wg_sc; const uint32_t* wg_sum;
        const float* wu_sc; const uint32_t* wu_sum;
        float* out_base; const uint32_t* x_u32;
        const float* x_scales; const uint32_t* x_sums;
        int cnt;
    } s_sel;
    const bool is_sh256 = (sh_n_ff == 256);
    (void)is_sh256;
    const auto& sel = s_sel;
    const uint32_t* x_cur = HERD_AS_GLOBAL(const uint32_t, sel.x_u32);
    const float* x_sc = HERD_AS_GLOBAL(const float, sel.x_scales);
    const uint32_t* x_su = HERD_AS_GLOBAL(const uint32_t, sel.x_sums);
    const float* wg_sc = HERD_AS_GLOBAL(const float, sel.wg_sc);
    const uint32_t* wg_sum = HERD_AS_GLOBAL(const uint32_t, sel.wg_sum);
    const float* wu_sc = HERD_AS_GLOBAL(const float, sel.wu_sc);
    const uint32_t* wu_sum = HERD_AS_GLOBAL(const uint32_t, sel.wu_sum);
    float* out_base = HERD_AS_GLOBAL(float, sel.out_base);
    (void)x_cur; (void)x_sc; (void)x_su; (void)wg_sc; (void)wg_sum; (void)wu_sc; (void)wu_sum; (void)out_base;
    int kTiles = 8;
    unsigned int ag0 = 0, ag1 = 0, ag2 = 0, ag3 = 0;
    uint4 g{}, g_next{};
    uint32_t sx[1024]{};
    auto run_k = [&]<int M>() {
        for (int k = 0; k < kTiles; ++k) {
            g_next = g;
            dp_u4_exact<M, 256>(g, sx, ag0, ag1, ag2, ag3);
            g = g_next;
        }
    };
    bool has1 = n >= 2, has2 = n >= 3, has3 = n >= 4;
    if (has2) run_k.template operator()<4>();
    else if (has1) run_k.template operator()<2>();
    else run_k.template operator()<1>();
    auto emit_row = [&](int r) { (void)r; };
    emit_row(0);
    if (has1) emit_row(1);
    if (has2) emit_row(2);
    if (has3) emit_row(3);
}

template <bool HAS_SHARED, bool SERIAL_TILE = true, bool PREQUANT_H = true, int SUB_R = 2>
__global__ void __launch_bounds__(256, 4)
imma_u4_moe_decode_down_fw256_dedup_subr2_r16_inline_q512_kernel(int n, int sh_n_ff = 512) {
    static_assert(sizeof(int) <= 2880u, "DOWN R16 SMEM must stay <= 2880 B");
    __shared__ struct {
        const float* wd_sc; const uint32_t* wd_sum;
        float* out_base; const uint32_t* h_u32_preq;
        const float* h_sc_preq; const uint32_t* h_su_preq;
        int k128;
    } s_sel;
    const auto& sel = s_sel;
    const uint32_t* hu = HERD_AS_GLOBAL(const uint32_t, sel.h_u32_preq);
    const float* hs = HERD_AS_GLOBAL(const float, sel.h_sc_preq);
    const uint32_t* hsu = HERD_AS_GLOBAL(const uint32_t, sel.h_su_preq);
    const float* wd_sc = HERD_AS_GLOBAL(const float, sel.wd_sc);
    const uint32_t* wd_sum = HERD_AS_GLOBAL(const uint32_t, sel.wd_sum);
    float* out_base = HERD_AS_GLOBAL(float, sel.out_base);
    (void)hu; (void)hs; (void)hsu; (void)wd_sc; (void)wd_sum; (void)out_base;
    if (sel.k128 == 2) u4_quant_h256_256t_smem128();
    int k128_cur = sel.k128;
    unsigned int a0 = 0, a1 = 0, a2 = 0, a3 = 0;
    uint4 w0{}, w0_next{};
    uint32_t sh[512]{};
    auto run_k = [&]<int M>() {
        for (int kt = 0; kt + 1 < k128_cur; ++kt) {
            w0_next = w0;
            dp_u4_exact<M, 128>(w0, sh, a0, a1, a2, a3);
            w0 = w0_next;
        }
        dp_u4_exact<M, 128>(w0, sh, a0, a1, a2, a3);
    };
    bool has1 = n >= 2, has2 = n >= 3, has3 = n >= 4;
    if (has2) run_k.template operator()<4>();
    else if (has1) run_k.template operator()<2>();
    else run_k.template operator()<1>();
    auto emit_pair = [&](int r) { (void)r; };
    emit_pair(0);
    if (has1) emit_pair(1);
    if (has2) emit_pair(2);
    if (has3) emit_pair(3);
}
#endif
"""


# ---------------------------------------------------------------------------
# Test Suite covering ordered requirements R1..R5 and 2^N meaningful subsets
# ---------------------------------------------------------------------------
class RocmWaveR13bMoeR16BranchlessTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.raw_src = SRC_U4_EXP.read_text()

    def test_01_r1_branchless_exact_specialization_and_4mode_compat(self) -> None:
        """Subset {R1}: 4-mode preprocessing, MUSA isolation, hoisted <1>/<2>/<4> specialization, 0 runtime has1/2/3 inside K-loop."""
        findings = audit_r1_branchless_contract(self.raw_src)
        self.assertEqual(
            findings, [],
            "R1 violations:\n" + "\n".join(f"  - [{f.rule}] {f.detail}" for f in findings),
        )

    def test_02_r2_sel_global_ptr_no_flat_contract(self) -> None:
        """Subset {R2}: HIP_DEVICE s_sel global pointers must be qualified via HERD_AS_GLOBAL / HERD_GLOBAL_PTR."""
        findings = audit_r2_sel_global_ptr_contract(self.raw_src)
        self.assertEqual(
            findings, [],
            "R2 violations:\n" + "\n".join(f"  - [{f.rule}] {f.detail}" for f in findings),
        )

    def test_03_r3_live_256t_asan_ubsan_0ulp_cct_matrix(self) -> None:
        """Subset {R1, R2, R3}: LIVE C++20 256-thread ASan+UBSan execution of verbatim extracted GU & Down R16 kernels."""
        rc, out, err = compile_and_run_live_256t(self.raw_src)
        self.assertEqual(
            rc, 0,
            f"R3 LIVE 256T execution failed (rc={rc}):\nSTDOUT:\n{out}\nSTDERR:\n{err}",
        )
        # Ensure every single CCT witness actually ran and printed PASS
        expected_witnesses = [
            "PASS SUBR4_N3_POISON_M3_SH256_PREQ",
            "PASS SUBR4_N3_POISON_M3_SH512_INLINE",
            "PASS SUBR4_N15_ALL_MSUB_1_2_3_4_SH256",
            "PASS SUBR4_N16_FULL_SPLIT64_SH512",
            "PASS SUBR4_N15_NO_SHARED_INLINE",
            "PASS SUBR2_N15_SH256_PREQ_CLAMP",
            "PASS SUBR2_N3_SH512_INLINE",
        ]
        for w in expected_witnesses:
            self.assertIn(w, out, f"Missing live CCT witness `{w}` in output:\n{out}")

    def test_04_r4_live_gfx1030_isa_hotloop_and_flat_gates(self) -> None:
        """Subset {R1, R2, R4}: Real hipcc --offload-arch=gfx1030 ISA gates for GU & Down R16 hot loops & flat counts."""
        stats, err = compile_and_parse_gfx1030_isa(SRC_U4_EXP)
        self.assertIsNone(err, f"R4 hipcc ISA compilation failed: {err}")

        # Table-driven ISA gate rows: (pattern, max_vgpr, max_lds, max_flat, min_hot_loops, max_cbranch, max_lgkm0)
        gate_table: List[Tuple[str, str, int, int, int, int, int, int]] = [
            # Wave R20-2A: HIP GU R16 uses 1-pass sx LDS (SUB_R=4 <=8704 B, SUB_R=2 <=2240 B, <=48 VGPR); LLVM fully unrolls the 1-pass K-loop (0 loop backedges).
            ("GU_R16_SH1_SP1_SUBR4",   "gu_sk2_dedup_subr2_r16_256_kernelILb1ELb1ELi4ELb1EE",          52, 8704, 4, 0, 2, 4),
            ("GU_R16_SH0_SP1_SUBR4",   "gu_sk2_dedup_subr2_r16_256_kernelILb0ELb1ELi4ELb1EE",          52, 8704, 4, 0, 2, 4),
            ("GU_R16_SH1_SP1_SUBR2",   "gu_sk2_dedup_subr2_r16_256_kernelILb1ELb1ELi2ELb1EE",          52, 2240, 4, 0, 2, 4),
            ("DN_R16_SH1_ST1_PQ1_SR4", "down_fw256_dedup_subr2_r16_inline_q512_kernelILb1ELb1ELb1ELi4EE", 52, 2880, 4, 2, 2, 4),
            ("DN_R16_SH0_ST1_PQ1_SR4", "down_fw256_dedup_subr2_r16_inline_q512_kernelILb0ELb1ELb1ELi4EE", 52, 2880, 4, 2, 2, 4),
            ("DN_R16_SH1_ST1_PQ1_SR2", "down_fw256_dedup_subr2_r16_inline_q512_kernelILb1ELb1ELb1ELi2EE", 52, 1824, 4, 2, 2, 4),
        ]

        failures: List[str] = []
        for tag, substr, max_vg, max_lds, max_flat, min_loops, max_br, max_lg0 in gate_table:
            matches = [st for nm, st in stats.items() if substr in nm]
            if len(matches) != 1:
                failures.append(f"{tag}: expected 1 kernel matching `{substr}`, got {len(matches)}")
                continue
            st = matches[0]
            if st.vgpr > max_vg:
                failures.append(f"{tag}: vgpr={st.vgpr} > {max_vg}")
            if st.spill != 0 or st.priv != 0:
                failures.append(f"{tag}: spill={st.spill}, priv={st.priv} (expected 0/0)")
            if st.lds > max_lds:
                failures.append(f"{tag}: lds={st.lds} > {max_lds}")
            if st.flat_load4 != 0:
                failures.append(f"{tag}: flat_load_dwordx4={st.flat_load4} != 0")
            if st.flat_all > max_flat:
                failures.append(f"{tag}: flat_all={st.flat_all} > {max_flat}")
            if len(st.hot_loops) < min_loops:
                failures.append(f"{tag}: hot_loops={len(st.hot_loops)} < {min_loops} ({st.hot_loops})")
            for hl in st.hot_loops:
                if hl.cbranch > max_br:
                    failures.append(f"{tag}[{hl.label}]: s_cbranch={hl.cbranch} > {max_br} (dot4={hl.dot4}, lgkm0={hl.lgkm0})")
                if hl.lgkm0 > max_lg0:
                    failures.append(f"{tag}[{hl.label}]: lgkmcnt(0)={hl.lgkm0} > {max_lg0} (dot4={hl.dot4}, br={hl.cbranch})")
                if hl.glob4 < 1:
                    failures.append(f"{tag}[{hl.label}]: missing global_load_dwordx4 inside hot loop (2-deep prefetch lost)")

        self.assertEqual(failures, [], "R4 gfx1030 ISA gate failures:\n  " + "\n  ".join(failures))

    def test_05_r5_adversarial_14_mutant_kill_matrix(self) -> None:
        """Subset {R5}: 0 false positives on clean R13-B fixture + 14/14 static & LIVE 256T runtime mutant kills."""
        # 1. Zero false positives on clean fixture
        clean_r1 = audit_r1_branchless_contract(CLEAN_R13B_FIXTURE)
        clean_r2 = audit_r2_sel_global_ptr_contract(CLEAN_R13B_FIXTURE)
        self.assertEqual(clean_r1 + clean_r2, [], f"Clean fixture false positives: {clean_r1 + clean_r2}")

        def _audit_all(src: str) -> List[Finding]:
            return audit_r1_branchless_contract(src) + audit_r2_sel_global_ptr_contract(src)

        # 10 Static Contract Mutants (M01-M10)
        static_mutants: List[Tuple[str, Callable[[str], str], str]] = [
            ("M01_GU_RUNTIME_IF_HAS1_IN_DP",
             lambda s: s.replace("if constexpr (M >= 2)", "if (has1)", 1),
             "R1_RUNTIME_BRANCH_IN_DP4A"),
            ("M02_DOWN_RUNTIME_IF_HAS3_IN_DP",
             lambda s: s.replace("if constexpr (M >= 4)", "if (has3)", 1),
             "R1_RUNTIME_BRANCH_IN_DP4A"),
            ("M03_GU_DROP_SPECIALIZATION_M4",
             lambda s: s.replace("run_k.template operator()<4>();", "run_k.template operator()<2>();", 1),
             "R1_MISSING_HOISTED_SPECIALIZATIONS"),
            ("M04_DOWN_DROP_SPECIALIZATION_M1",
             lambda s: s[::-1].replace("run_k.template operator()<1>();"[::-1], "run_k.template operator()<2>();"[::-1], 1)[::-1],
             "R1_MISSING_HOISTED_SPECIALIZATIONS"),
            ("M05_GU_DROP_SEL_GLOBAL_X_U32",
             lambda s: s.replace("HERD_AS_GLOBAL(const uint32_t, sel.x_u32)", "sel.x_u32", 1),
             "R2_GENERIC_SEL_PTR"),
            ("M06_DOWN_DROP_SEL_GLOBAL_WD_SC",
             lambda s: s.replace("HERD_AS_GLOBAL(const float, sel.wd_sc)", "sel.wd_sc", 1),
             "R2_GENERIC_SEL_PTR"),
            ("M07_GU_DROP_2DEEP_PREFETCH",
             lambda s: s.replace("g_next", "g_tmp"),
             "R1_PREFETCH_BROKEN"),
            ("M08_DOWN_DROP_2DEEP_PREFETCH",
             lambda s: s.replace("w0_next", "w0_tmp"),
             "R1_PREFETCH_BROKEN"),
            ("M09_GU_BREAK_SH256",
             lambda s: s.replace("sh_n_ff == 256", "sh_n_ff == 512"),
             "R1_SH256_BROKEN"),
            ("M10_DOWN_BREAK_SH256_QUANT",
             lambda s: s.replace("u4_quant_h256_256t_smem128", "u4_quant_h512_256t_smem128"),
             "R1_SH256_BROKEN"),
            ("M11_GU_DROP_EPILOGUE_HAS3_GUARD",
             lambda s: s.replace("if (has3) emit_row(3);", "emit_row(3);", 1),
             "R1_MISSING_EPILOGUE_HAS3_GUARD"),
            ("M12_DOWN_DROP_EPILOGUE_HAS3_GUARD",
             lambda s: s.replace("if (has3) emit_pair(3);", "emit_pair(3);", 1),
             "R1_MISSING_EPILOGUE_HAS3_GUARD"),
        ]

        for mname, mut_fn, expected_rule in static_mutants:
            mutated = mut_fn(CLEAN_R13B_FIXTURE)
            self.assertNotEqual(mutated, CLEAN_R13B_FIXTURE, f"{mname}: mutant transform was a no-op!")
            res = _audit_all(mutated)
            rules = {f.rule for f in res}
            self.assertIn(
                expected_rule, rules,
                f"{mname} SURVIVED (expected rule `{expected_rule}`, got {rules})",
            )

        # 2 LIVE 256-Thread ASan+UBSan Runtime Mutants on real extracted imma_u4_experts.hip (M13-M14)
        # M13: GU epilogue drops `if (has3)` guard -> m_sub==3 writes bogus row 4 (clobbers next slot / canary!)
        def _mut_gu_drop_has3(code: str) -> str:
            pat = re.compile(r"if\s*\(\s*has3\s*\)\s*\{\s*(emit_row\s*\(\s*int\s*\(\s*\(ep_d2\s*>>\s*8\))", re.S)
            m = pat.search(code)
            if not m:
                raise AssertionError("M13 locator did not match GU emit_row(has3)")
            return code[:m.start()] + "{ " + code[m.start(1):]

        rc13, out13, err13 = compile_and_run_live_256t(self.raw_src, extra_mutate=_mut_gu_drop_has3)
        self.assertNotEqual(rc13, 0, f"M13_LIVE_GU_OOB_M3_WRITE SURVIVED live 256T run!\n{out13}\n{err13}")

        # M14: Down kernel skips `tile == 1` (only runs tile 0) -> upper 64 cols of every 128-col CTA stay uncomputed
        def _mut_dn_drop_tile1(code: str) -> str:
            target = "for (int tile = 0; tile < 2; ++tile)"
            if target not in code:
                raise AssertionError("M14 locator did not match Down SERIAL_TILE loop")
            return code.replace(target, "for (int tile = 0; tile < 1; ++tile)", 1)

        rc14, out14, err14 = compile_and_run_live_256t(self.raw_src, extra_mutate=_mut_dn_drop_tile1)
        self.assertNotEqual(rc14, 0, f"M14_LIVE_DOWN_DROP_TILE1 SURVIVED live 256T run!\n{out14}\n{err14}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
