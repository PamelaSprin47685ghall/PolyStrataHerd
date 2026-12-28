#!/usr/bin/env python3
"""Wave X37-B + Wave X37-C Independent Adversarial TDD Verification Suite.

Targets `features/grouped-moe/src/imma_u4_experts.hip`:
  Wave X37-B: U4 MoE R=16 kSubR=4 4-Cluster path (`HERD_MUSA_MOE_R16_SUBR4`, fail-closed default ON)
    - `u4_r16_pack_get32(uint64_t lo, uint64_t hi, int off)`: 4-byte quad extractor (off in {0,4,8,12})
    - `imma_u4_moe_decode_gu_sk2_dedup_subr4_r16_256_kernel<HAS_SHARED, PREFETCH_W>`
      (256T `__launch_bounds__(256, 4)`, 0 shfl/atomic/local array, SMEM <= 2240 B, `sh_slots=(n+3)>>2`,
       direct `d_ids`, 4-row chunks, m_sub tail safety, 0-ULP vs legacy subr2_r16)
    - `imma_u4_moe_decode_down_fw256_dedup_subr4_r16_preq_kernel<HAS_SHARED>`
      (256T `__launch_bounds__(256, 4)`, 0 shfl/atomic/local array, SMEM <= 1800 B, direct `d_ids`,
       prequant-only inputs, SERIAL_TILE 2-tile loop preserved, 0-ULP vs legacy subr2_r16)
    - Host `imma_try_launch_moe_dedup_subr4_r16` (16-CTA parallel `imma_u4_route_top8_batch_kernel`,
      `imma_u4_quant_h512_batch_kernel`, `imma_moe_h_preq_scratch`, layout==3u, 0 cudaMalloc),
      intercepted AFTER opt-in plan_r16 and BEFORE legacy subr2_r16 in `imma_launch_moe_dedup_r16`
  Wave X37-C: `HERD_MUSA_U3_SPLIT_SH` default 1 -> 0 (fail-closed invalid values still abort)

Ordered requirements (N = 4):
  R1_STATIC_ENV_PACK32_KERNELS_DISPATCH_AND_X37C_DEFAULT
  R2_ENV_FAILCLOSED_CCT_SUBR4_AND_U3_SPLIT_SH
  R3_PACK32_AND_SUBR4_R16_0ULP_ORACLE_WITH_GUARD_AND_NEG_WITNESS
  R4_ADVERSARIAL_SINGLE_FAULT_MUTANTS

Pure local CPU (g++ -std=c++20 UBSan 256-fiber ucontext + GuardedBuf PROT_NONE guard pages).
Never modifies source files; never touches remote GPU.
"""
from __future__ import annotations

import importlib.util
import os
import pathlib
import re
import subprocess
import sys
import unittest
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple

HERE = pathlib.Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[2]
U4_SRC_PATH = HERE.parent / "src" / "imma_u4_experts.hip"

# Reuse proven 256-fiber C++20 UBSan prelude and source-slicing helpers from Wave X36-B suite (DRY).
_SPEC = importlib.util.spec_from_file_location(
    "x36b_helper_mod", HERE / "musa_wave_x36b_moe_r16_compact_plan_test.py"
)
assert _SPEC is not None
X36B = importlib.util.module_from_spec(_SPEC)
sys.modules["x36b_helper_mod"] = X36B
_SPEC.loader.exec_module(X36B)

X12 = X36B.X12
strip_comments = X12.strip_comments
preprocess_view = X12.preprocess_view
MUSA_DEV_MACROS = X12.MUSA_DEV_MACROS
MUSA_HOST_MACROS = X12.MUSA_HOST_MACROS
extract_function_def = X12.extract_function_def
find_local_stack_arrays = X12.find_local_stack_arrays
measure_kernel_smem_gpp = X12.measure_kernel_smem_gpp
compile_cached_cpp = X12.compile_cached_cpp
find_matching_delim = X12.find_matching_delim
SHFL_RE = X12.SHFL_RE
BALLOT_RE = X12.BALLOT_RE
ATOMIC_RE = X12.ATOMIC_RE
FIBER_PRELUDE = X36B.FIBER_PRELUDE
HOST_VIEW_HERD_MACROS = (
    "#define HERD_KEEP_REG_1(a) ((void)0)\n"
    "#define HERD_GLOBAL_PTR(T) T*\n"
    "#define HERD_AS_GLOBAL(T, ptr) (reinterpret_cast<T*>(ptr))\n"
    "#define HERD_MOE_R16_SEL_REF(s) const volatile auto& sel = (s)\n"
    "static inline float4 make_float4(float x, float y, float z, float w) { return {x, y, z, w}; }\n"
)
compile_ubsan = X36B.compile_ubsan
rewrite_for_oracle = X36B._rewrite_for_oracle

# ---------------------------------------------------------------------------
# Symbol names (contract-pinned)
# ---------------------------------------------------------------------------
K_ENV_FN = "imma_musa_moe_r16_subr4_enabled"
ENV_VAR = "HERD_MUSA_MOE_R16_SUBR4"
K_PACK32 = "u4_r16_pack_get32"
K_SUBR4_GU = "imma_u4_moe_decode_gu_sk2_dedup_subr4_r16_256_kernel"
K_SUBR4_DN = "imma_u4_moe_decode_down_fw256_dedup_subr4_r16_preq_kernel"
K_TRY_SUBR4 = "imma_try_launch_moe_dedup_subr4_r16"
K_LAUNCH16 = "imma_launch_moe_dedup_r16"
K_TRY_PLAN16 = "imma_try_launch_moe_dedup_plan_r16"
LEGACY_GU16 = "imma_u4_moe_decode_gu_sk2_dedup_subr2_r16_256_kernel"
LEGACY_DN16 = "imma_u4_moe_decode_down_fw256_dedup_subr2_r16_inline_q512_kernel"
LEGACY_ROUTE_BATCH = "imma_u4_route_top8_batch_kernel"
LEGACY_QUANT_H512 = "imma_u4_quant_h512_batch_kernel"
K_PACK_PUT = "u4_r16_pack_put"
K_PACK_GET16 = "u4_r16_pack_get16"
U3_SPLIT_SH_ENV = "HERD_MUSA_U3_SPLIT_SH"

MUSA_INTRINSIC_RE = re.compile(r"\b__musa_[A-Za-z0-9_]+\b")


# ============================================================================
# C++ signature introspection -> robust call generation for the fiber oracle
# ============================================================================
def split_top_level(s: str, sep: str = ",") -> List[str]:
    parts: List[str] = []
    depth = 0
    cur: List[str] = []
    for ch in s:
        if ch in "<([{":
            depth += 1
        elif ch in ">)]}":
            depth -= 1
        if ch == sep and depth == 0:
            parts.append("".join(cur))
            cur = []
        else:
            cur.append(ch)
    if "".join(cur).strip():
        parts.append("".join(cur))
    return parts


def parse_template_params(fn_src: str) -> List[Tuple[str, Optional[str]]]:
    m = re.search(r"\btemplate\s*<", fn_src)
    if not m:
        return []
    op = fn_src.find("<", m.start())
    cl = find_matching_delim(fn_src, op, "<", ">")
    inner = fn_src[op + 1 : cl]
    out: List[Tuple[str, Optional[str]]] = []
    for p in split_top_level(inner, ","):
        p = p.strip()
        if not p:
            continue
        if "=" in p:
            lhs, rhs = p.split("=", 1)
            nm = re.search(r"([A-Za-z_]\w*)\s*$", lhs).group(1)
            out.append((nm, rhs.strip()))
        else:
            nm = re.search(r"([A-Za-z_]\w*)\s*$", p).group(1)
            out.append((nm, None))
    return out


def parse_kernel_params(fn_src: str, kname: str) -> List[Tuple[str, str, bool]]:
    m = re.search(re.escape(kname) + r"\s*\(", fn_src)
    if not m:
        raise KeyError(f"kernel {kname} not found in source")
    op = fn_src.find("(", m.start())
    cl = find_matching_delim(fn_src, op, "(", ")")
    inner = fn_src[op + 1 : cl]
    out: List[Tuple[str, str, bool]] = []
    for p in split_top_level(inner, ","):
        p = p.strip()
        if not p:
            continue
        has_def = False
        depth = 0
        for i, ch in enumerate(p):
            if ch in "<([{":
                depth += 1
            elif ch in ">)]}":
                depth -= 1
            elif ch == "=" and depth == 0:
                has_def = True
                p = p[:i].strip()
                break
        p = re.sub(r"\[[^\]]*\]\s*$", "", p).strip()
        mm = re.search(r"([A-Za-z_]\w*)\s*$", p)
        if not mm:
            raise KeyError(f"cannot parse param `{p}` in {kname}")
        name = mm.group(1)
        ctype = p[: mm.start()].strip()
        out.append((ctype, name, has_def))
    return out


def build_template_args(fn_src: str, mapping: Dict[str, Optional[str]], tag: str) -> str:
    tps = parse_template_params(fn_src)
    vals: List[str] = []
    for nm, dflt in tps:
        if nm in mapping and mapping[nm] is not None:
            vals.append(str(mapping[nm]))
        elif dflt is not None:
            vals.append(dflt)
        else:
            raise KeyError(f"{tag}: template parameter `{nm}` missing mapping and default")
    return ", ".join(vals)


def build_kernel_call(
    fn_src: str,
    kname: str,
    tmap: Dict[str, Optional[str]],
    arg_map: Dict[str, str],
    tag: str,
) -> str:
    targs = build_template_args(fn_src, tmap, tag)
    params = parse_kernel_params(fn_src, kname)
    args: List[Optional[str]] = []
    for ctype, nm, has_def in params:
        if nm in arg_map:
            args.append(arg_map[nm])
        elif has_def:
            args.append(None)
        else:
            raise KeyError(f"{tag}: unknown non-default param `{nm}` ({ctype}) in {kname}")
    while args and args[-1] is None:
        args.pop()
    if any(a is None for a in args):
        raise KeyError(f"{tag}: non-trailing omitted param in {kname}")
    tpart = f"<{targs}>" if targs else ""
    return f"{kname}{tpart}({', '.join(a for a in args if a is not None)})"


# ============================================================================
# Wave X37-C parser extraction (HERD_MUSA_U3_SPLIT_SH)
# ============================================================================
def extract_split_sh_statement(src: str) -> Optional[str]:
    view = strip_comments(preprocess_view(src, MUSA_HOST_MACROS))
    m = re.search(r'getenv\s*\(\s*"HERD_MUSA_U3_SPLIT_SH"\s*\)', view)
    if not m:
        return None
    # Locate the enclosing lambda declaration `static const int split_sh_mode = []() { ... }();`
    decl = view.rfind("static const int split_sh_mode", 0, m.start())
    lam = view.rfind("[]", 0, m.start())
    start = decl if decl >= 0 else lam
    if start < 0:
        return None
    ob = view.find("{", start, m.start())
    if ob < 0:
        return None
    cb = find_matching_delim(view, ob, "{", "}")
    semi = view.find(";", cb)
    if semi < 0:
        return None
    return view[start : semi + 1].strip()


def extract_split_sh_lambda_expr(src: str) -> Optional[str]:
    stmt = extract_split_sh_statement(src)
    if stmt is None:
        return None
    eq = stmt.find("=")
    if eq < 0:
        return None
    expr = stmt[eq + 1 :].strip()
    if expr.endswith(";"):
        expr = expr[:-1].strip()
    return expr


# ============================================================================
# R1 Static Safety / Resource / Dispatch Audit
# ============================================================================
def audit_r1_static(u4_src: str) -> List[Tuple[str, str]]:
    errs: List[Tuple[str, str]] = []
    dev = strip_comments(preprocess_view(u4_src, MUSA_DEV_MACROS))
    host = strip_comments(preprocess_view(u4_src, MUSA_HOST_MACROS))

    # --- 1. Fail-closed env toggle (default ON) ---
    env_fn = extract_function_def(host, K_ENV_FN, required=False) or extract_function_def(dev, K_ENV_FN, required=False)
    if env_fn is None:
        errs.append(("R1_ENV_FN_MISSING", f"{K_ENV_FN}() missing"))
    else:
        ws = re.sub(r"\s+", " ", env_fn)
        if not re.search(rf'\bgetenv\s*\(\s*"{re.escape(ENV_VAR)}"\s*\)', env_fn):
            errs.append(("R1_ENV_VAR_MISSING", f"{K_ENV_FN} missing getenv(\"{ENV_VAR}\")"))
        if not re.search(r"\b(?:std::)?abort\s*\(\s*\)", env_fn):
            errs.append(("R1_ENV_ABORT_MISSING", f"{K_ENV_FN} missing fail-closed abort()"))
        has_stderr = (
            re.search(rf"(?:std::)?fprintf\s*\(\s*stderr[^;]*{re.escape(ENV_VAR)}", env_fn, re.S) is not None
            or re.search(rf"(?:std::)?fputs\s*\([^;]*{re.escape(ENV_VAR)}[^;]*stderr", env_fn, re.S) is not None
        )
        if not has_stderr:
            errs.append(("R1_ENV_STDERR_MISSING", f"{K_ENV_FN} missing stderr diagnostic with {ENV_VAR}"))
        if not re.search(r"if\s*\(\s*!\s*v\b[^;{]*?\)\s*(?:\{\s*)?return\s+true\s*;", ws):
            errs.append(("R1_ENV_DEFAULT_TRUE_MISSING", f"{K_ENV_FN} must default true for unset/empty {ENV_VAR}"))
        if not re.search(r"==\s*'1'[^;]*return\s+true\s*;", ws) and not re.search(r"v\s*\[\s*0\s*\]\s*==\s*'1'[^;]*return\s+true", ws):
            errs.append(("R1_ENV_ONE_TRUE_MISSING", f"{K_ENV_FN} must return true for '1'"))
        if not re.search(r"==\s*'0'[^;]*return\s+false\s*;", ws) and not re.search(r"v\s*\[\s*0\s*\]\s*==\s*'0'[^;]*return\s+false", ws):
            errs.append(("R1_ENV_ZERO_FALSE_MISSING", f"{K_ENV_FN} must return false for '0'"))

    # --- 2. u4_r16_pack_get32 signature & boundary structure ---
    pack32 = extract_function_def(dev, K_PACK32, required=False) or extract_function_def(host, K_PACK32, required=False)
    if pack32 is None:
        errs.append(("R1_PACK32_MISSING", f"{K_PACK32} missing"))
    else:
        sig_norm = re.sub(r"\s+", " ", pack32)
        if not re.search(r"\buint64_t\s+lo\b", sig_norm) or not re.search(r"\buint64_t\s+hi\b", sig_norm) or not re.search(r"\bint\s+off\b", sig_norm):
            errs.append(("R1_PACK32_SIG", f"{K_PACK32} must take (uint64_t lo, uint64_t hi, int off)"))
        if not re.search(r"off\s*<\s*8", sig_norm):
            errs.append(("R1_PACK32_BOUNDARY", f"{K_PACK32} missing `off < 8` hi-word boundary"))
        if not re.search(r"off\s*-\s*8", sig_norm):
            errs.append(("R1_PACK32_HI_SHIFT", f"{K_PACK32} missing `(off - 8)` hi-word shift"))
        if not re.search(r"lo\s*>>", sig_norm) or not re.search(r"hi\s*>>", sig_norm):
            errs.append(("R1_PACK32_SHIFTS", f"{K_PACK32} must shift both lo and hi"))

    # --- 3. Wave X37-B GU subr4 kernel ---
    gu4 = extract_function_def(dev, K_SUBR4_GU, required=False)
    if gu4 is None:
        errs.append(("R1_SUBR4_GU_MISSING", f"{K_SUBR4_GU} missing"))
    else:
        tps = [nm for nm, _ in parse_template_params(gu4)]
        if "HAS_SHARED" not in tps:
            errs.append(("R1_SUBR4_GU_TPL_HAS_SHARED", f"{K_SUBR4_GU} missing HAS_SHARED template param"))
        if "PREFETCH_W" not in tps:
            errs.append(("R1_SUBR4_GU_TPL_PREFETCH_W", f"{K_SUBR4_GU} missing PREFETCH_W template param"))
        if "__launch_bounds__(256, 4)" not in gu4:
            errs.append(("R1_SUBR4_GU_LAUNCH_BOUNDS", f"{K_SUBR4_GU} must declare __launch_bounds__(256, 4)"))
        if SHFL_RE.search(gu4):
            errs.append(("R1_SUBR4_GU_SHFL", f"{K_SUBR4_GU} uses forbidden __shfl*"))
        if BALLOT_RE.search(gu4):
            errs.append(("R1_SUBR4_GU_BALLOT", f"{K_SUBR4_GU} uses forbidden __ballot/__all/__any"))
        if ATOMIC_RE.search(gu4):
            errs.append(("R1_SUBR4_GU_ATOMIC", f"{K_SUBR4_GU} uses forbidden atomic*"))
        if find_local_stack_arrays(gu4):
            errs.append(("R1_SUBR4_GU_LOCAL_ARRAY", f"{K_SUBR4_GU} declares local stack array(s)"))
        try:
            pnames = {nm for _, nm, _ in parse_kernel_params(gu4, K_SUBR4_GU)}
        except KeyError:
            pnames = set()
        if "d_ids" not in pnames:
            errs.append(("R1_SUBR4_GU_NO_DIDS", f"{K_SUBR4_GU} must eat `d_ids` directly (16-CTA parallel route)"))
        if "plan" in pnames or "plan->" in gu4:
            errs.append(("R1_SUBR4_GU_PLAN_POLLUTED", f"{K_SUBR4_GU} must not be a plan consumer"))
        norm = re.sub(r"\s+", " ", gu4)
        if not re.search(r"HAS_SHARED\s*\?[^;]*?\(\s*n\s*\+\s*3\s*\)\s*>>\s*2[^;]*?:\s*0", norm):
            errs.append(("R1_SUBR4_GU_SH_SLOTS", f"{K_SUBR4_GU} must compute sh_slots = HAS_SHARED ? ((n + 3) >> 2) : 0"))
        if not re.search(r"\bkSubR\s*=\s*4\b", norm):
            errs.append(("R1_SUBR4_GU_KSUBR4", f"{K_SUBR4_GU} must set kSubR = 4"))
        if "m_sub" not in norm and not ("min(" in norm and "kSubR" in norm):
            errs.append(("R1_SUBR4_GU_M_SUB", f"{K_SUBR4_GU} missing m_sub tail guard"))
        try:
            sm = measure_kernel_smem_gpp(gu4, "x37b_gu_subr4")
            if sm.get(0, 999999) > 2240:
                errs.append(("R1_SUBR4_GU_SMEM_CAP", f"{K_SUBR4_GU} SMEM={sm} B > 2240 B"))
        except Exception as exc:
            errs.append(("R1_SUBR4_GU_SMEM_PROBE_FAIL", str(exc)))

    # --- 4. Wave X37-B DOWN subr4 prequant kernel ---
    dn4 = extract_function_def(dev, K_SUBR4_DN, required=False)
    if dn4 is None:
        errs.append(("R1_SUBR4_DN_MISSING", f"{K_SUBR4_DN} missing"))
    else:
        tps = [nm for nm, _ in parse_template_params(dn4)]
        if "HAS_SHARED" not in tps:
            errs.append(("R1_SUBR4_DN_TPL_HAS_SHARED", f"{K_SUBR4_DN} missing HAS_SHARED template param"))
        if "__launch_bounds__(256, 4)" not in dn4:
            errs.append(("R1_SUBR4_DN_LAUNCH_BOUNDS", f"{K_SUBR4_DN} must declare __launch_bounds__(256, 4)"))
        if SHFL_RE.search(dn4):
            errs.append(("R1_SUBR4_DN_SHFL", f"{K_SUBR4_DN} uses forbidden __shfl*"))
        if BALLOT_RE.search(dn4):
            errs.append(("R1_SUBR4_DN_BALLOT", f"{K_SUBR4_DN} uses forbidden __ballot/__all/__any"))
        if ATOMIC_RE.search(dn4):
            errs.append(("R1_SUBR4_DN_ATOMIC", f"{K_SUBR4_DN} uses forbidden atomic*"))
        if find_local_stack_arrays(dn4):
            errs.append(("R1_SUBR4_DN_LOCAL_ARRAY", f"{K_SUBR4_DN} declares local stack array(s)"))
        try:
            pnames = {nm for _, nm, _ in parse_kernel_params(dn4, K_SUBR4_DN)}
        except KeyError:
            pnames = set()
        if "d_ids" not in pnames:
            errs.append(("R1_SUBR4_DN_NO_DIDS", f"{K_SUBR4_DN} must eat `d_ids` directly"))
        for req in ("h_u32_preq", "h_sc_preq", "h_su_preq"):
            if req not in pnames and req not in dn4:
                errs.append(("R1_SUBR4_DN_NO_PREQ", f"{K_SUBR4_DN} missing prequant input `{req}`"))
        if "plan" in pnames or "plan->" in dn4:
            errs.append(("R1_SUBR4_DN_PLAN_POLLUTED", f"{K_SUBR4_DN} must not be a plan consumer"))
        norm = re.sub(r"\s+", " ", dn4)
        if not re.search(r"HAS_SHARED\s*\?[^;]*?\(\s*n\s*\+\s*3\s*\)\s*>>\s*2[^;]*?:\s*0", norm):
            errs.append(("R1_SUBR4_DN_SH_SLOTS", f"{K_SUBR4_DN} must compute sh_slots = HAS_SHARED ? ((n + 3) >> 2) : 0"))
        if not re.search(r"\bkSubR\s*=\s*4\b", norm):
            errs.append(("R1_SUBR4_DN_KSUBR4", f"{K_SUBR4_DN} must set kSubR = 4"))
        if "SERIAL_TILE" not in dn4 and not re.search(r"for\s*\(\s*int\s+tile\s*=\s*0\s*;\s*tile\s*<\s*2\s*;\s*\+\+tile\s*\)", norm):
            errs.append(("R1_SUBR4_DN_SERIAL_TILE", f"{K_SUBR4_DN} must preserve SERIAL_TILE 2-tile loop"))
        if not re.search(r"for\s*\(\s*int\s+tile\s*=\s*0\s*;\s*tile\s*<\s*2\s*;\s*\+\+tile\s*\)", norm):
            errs.append(("R1_SUBR4_DN_TILE_LOOP", f"{K_SUBR4_DN} missing `for (int tile = 0; tile < 2; ++tile)`"))
        if not (re.search(r'"\+R"\s*\(\s*tile\s*\)', norm)
                or re.search(r"\bHERD_KEEP_REG_1\s*\(\s*tile\s*\)", norm)):
            errs.append(("R1_SUBR4_DN_TILE_PIN", f"{K_SUBR4_DN} missing tile pin (literal \"+R\"(tile) or HERD_KEEP_REG_1(tile) macro)"))
        if "m_sub" not in norm and not ("min(" in norm and "kSubR" in norm):
            errs.append(("R1_SUBR4_DN_M_SUB", f"{K_SUBR4_DN} missing m_sub tail guard"))
        try:
            sm = measure_kernel_smem_gpp(dn4, "x37b_dn_subr4")
            if sm.get(0, 999999) > 1800:
                errs.append(("R1_SUBR4_DN_SMEM_CAP", f"{K_SUBR4_DN} SMEM={sm} B > 1800 B"))
        except Exception as exc:
            errs.append(("R1_SUBR4_DN_SMEM_PROBE_FAIL", str(exc)))

    # --- 5. Host dispatcher imma_try_launch_moe_dedup_subr4_r16 ---
    try_fn = extract_function_def(host, K_TRY_SUBR4, required=False) or extract_function_def(dev, K_TRY_SUBR4, required=False)
    if try_fn is None:
        errs.append(("R1_TRY_SUBR4_MISSING", f"{K_TRY_SUBR4} missing"))
    else:
        for tok, rid in (
            (K_ENV_FN, "R1_TRY_NO_ENV_TOGGLE"),
            ("imma_musa_moe_down_prequant_enabled", "R1_TRY_NO_PREQ_TOGGLE"),
            (LEGACY_ROUTE_BATCH, "R1_TRY_NO_ROUTE_BATCH"),
            (LEGACY_QUANT_H512, "R1_TRY_NO_H512"),
            ("imma_moe_h_preq_scratch", "R1_TRY_NO_SCRATCH"),
            (K_SUBR4_GU, "R1_TRY_NO_GU_LAUNCH"),
            (K_SUBR4_DN, "R1_TRY_NO_DN_LAUNCH"),
        ):
            if tok not in try_fn:
                errs.append((rid, f"{K_TRY_SUBR4} missing `{tok}`"))
        if "cudaMalloc" in try_fn:
            errs.append(("R1_TRY_CUDAMALLOC", f"{K_TRY_SUBR4} must not call cudaMalloc"))
        if not re.search(r"\bn\s*(?:>=|<)\s*9\b", try_fn):
            errs.append(("R1_TRY_N_MIN", f"{K_TRY_SUBR4} missing n >= 9 / n < 9 guard"))
        if not re.search(r"\bn\s*(?:<=|>)\s*16\b", try_fn):
            errs.append(("R1_TRY_N_MAX", f"{K_TRY_SUBR4} missing n <= 16 / n > 16 guard"))
        if not re.search(r"\brr\s*(?:==|!=)\s*n\s*\*\s*8\b", try_fn):
            errs.append(("R1_TRY_RR_GUARD", f"{K_TRY_SUBR4} missing rr == n * 8 guard"))
        if "do_inline_route" not in try_fn:
            errs.append(("R1_TRY_NO_INLINE_ROUTE", f"{K_TRY_SUBR4} missing do_inline_route gate"))
        if not re.search(r"\(\s*n\s*\+\s*3\s*\)\s*>>\s*2", re.sub(r"\s+", " ", try_fn)):
            errs.append(("R1_TRY_SH_SLOTS_NEW", f"{K_TRY_SUBR4} must compute sh_slots = (n + 3) >> 2"))
        if not re.search(r"\b3u\b", try_fn) and "layout == 3" not in try_fn and "layout != 3" not in try_fn:
            errs.append(("R1_TRY_LAYOUT3", f"{K_TRY_SUBR4} missing layout == 3u guard"))

    # --- 6. imma_launch_moe_dedup_r16 ordering & legacy fallback integrity ---
    launch16 = extract_function_def(host, K_LAUNCH16, required=False) or extract_function_def(dev, K_LAUNCH16, required=False)
    if launch16 is None:
        errs.append(("R1_LAUNCH16_MISSING", f"{K_LAUNCH16} missing"))
    else:
        m_plan = re.search(rf"\b{re.escape(K_TRY_PLAN16)}\s*\(", launch16)
        m_subr4 = re.search(rf"\b{re.escape(K_TRY_SUBR4)}\s*\(", launch16)
        p_plan = m_plan.start() if m_plan else -1
        p_subr4 = m_subr4.start() if m_subr4 else -1
        p_leg_gu = launch16.find(LEGACY_GU16)
        p_leg_dn = launch16.find(LEGACY_DN16)
        if p_plan < 0:
            errs.append(("R1_LAUNCH16_NO_PLAN", f"{K_LAUNCH16} dropped {K_TRY_PLAN16}"))
        if p_subr4 < 0:
            errs.append(("R1_LAUNCH16_NO_SUBR4", f"{K_LAUNCH16} missing {K_TRY_SUBR4}"))
        if p_leg_gu < 0 or p_leg_dn < 0:
            errs.append(("R1_LAUNCH16_DROP_LEGACY", f"{K_LAUNCH16} dropped legacy subr2 launches"))
        if p_plan >= 0 and p_subr4 >= 0 and not (p_plan < p_subr4):
            errs.append(("R1_LAUNCH16_PLAN_AFTER_SUBR4", f"{K_TRY_SUBR4} must come after {K_TRY_PLAN16}"))
        if p_subr4 >= 0 and p_leg_gu >= 0 and not (p_subr4 < p_leg_gu):
            errs.append(("R1_LAUNCH16_SUBR4_AFTER_LEGACY", f"{K_TRY_SUBR4} must come before legacy subr2 GU"))
        if p_subr4 >= 0 and p_leg_dn >= 0 and not (p_subr4 < p_leg_dn):
            errs.append(("R1_LAUNCH16_SUBR4_AFTER_LEGACY_DN", f"{K_TRY_SUBR4} must come before legacy subr2 DN"))
        for tok, rid in (
            (LEGACY_ROUTE_BATCH, "R1_LAUNCH16_DROP_ROUTE_BATCH"),
            (LEGACY_QUANT_H512, "R1_LAUNCH16_DROP_H512"),
        ):
            if tok not in launch16:
                errs.append((rid, f"{K_LAUNCH16} fallback missing `{tok}`"))

    # --- 7. Wave X37-C: HERD_MUSA_U3_SPLIT_SH default 0 ---
    stmt = extract_split_sh_statement(u4_src)
    if stmt is None:
        errs.append(("R1_SPLIT_SH_MISSING", f"cannot locate {U3_SPLIT_SH_ENV} parser statement"))
    else:
        sn = re.sub(r"\s+", " ", stmt)
        if f'"{U3_SPLIT_SH_ENV}"' not in stmt:
            errs.append(("R1_SPLIT_SH_VAR", f"parser missing getenv(\"{U3_SPLIT_SH_ENV}\")"))
        if not re.search(r"if\s*\([^;]*!\s*v\b[^;]*\)\s*(?:\{\s*)?return\s+0\s*;", sn):
            errs.append(("R1_SPLIT_SH_DEFAULT_NOT_ZERO", f"{U3_SPLIT_SH_ENV} parser must default to 0 for unset/empty"))

    return errs


# ============================================================================
# R2 Fail-Closed Env CCT (X37-B subr4 + X37-C U3_SPLIT_SH)
# ============================================================================
ENV_CCT_CASES: Tuple[Tuple[str, Optional[str], Optional[int]], ...] = (
    ("unset", None, 1),
    ("empty", "", 1),
    ("one", "1", 1),
    ("zero", "0", 0),
    ("bad_2", "2", None),
    ("bad_true", "true", None),
    ("bad_space", " 1", None),
    ("bad_10", "10", None),
    ("bad_neg1", "-1", None),
    ("bad_yes", "yes", None),
)

SPLIT_SH_CASES: Tuple[Tuple[str, Optional[str], Optional[int]], ...] = (
    ("unset", None, 0),
    ("empty", "", 0),
    ("zero", "0", 0),
    ("one", "1", 1),
    ("two", "2", 2),
    ("three", "3", 3),
    ("bad_4", "4", None),
    ("bad_neg1", "-1", None),
    ("bad_abc", "abc", None),
    ("bad_01", "01", None),
    ("bad_space", "1 ", None),
)


def run_env_cct(u4_src: str) -> List[Tuple[str, str]]:
    errs: List[Tuple[str, str]] = []
    dev = strip_comments(preprocess_view(u4_src, MUSA_DEV_MACROS))
    host = strip_comments(preprocess_view(u4_src, MUSA_HOST_MACROS))

    env_fn = extract_function_def(host, K_ENV_FN, required=False) or extract_function_def(dev, K_ENV_FN, required=False)
    if env_fn is None:
        errs.append(("R2_ENV_FN_MISSING", f"{K_ENV_FN}() missing"))
    else:
        cpp = (
            "#include <cstdio>\n#include <cstdlib>\n#include <cstring>\n#include <string>\n"
            + env_fn
            + f'\nint main() {{ std::printf("%d\\n", {K_ENV_FN}() ? 1 : 0); return 0; }}\n'
        )
        try:
            exe = compile_cached_cpp(cpp, "x37b_env_cct")
            for label, val, exp in ENV_CCT_CASES:
                env = dict(os.environ)
                env.pop(ENV_VAR, None)
                if val is not None:
                    env[ENV_VAR] = val
                res = subprocess.run([str(exe)], env=env, text=True, capture_output=True, timeout=30)
                if exp is None:
                    if res.returncode == 0:
                        errs.append(("R2_ENV_DID_NOT_ABORT", f"[{label}] val={val!r} returned 0"))
                    elif ENV_VAR not in res.stderr:
                        errs.append(("R2_ENV_STDERR_MISSING", f"[{label}] stderr={res.stderr!r} missing {ENV_VAR}"))
                else:
                    if res.returncode != 0 or res.stdout.strip() != str(exp):
                        errs.append(("R2_ENV_WRONG_VALUE", f"[{label}] val={val!r} exp={exp} rc={res.returncode} out={res.stdout!r}"))
        except Exception as exc:
            errs.append(("R2_ENV_CCT_COMPILE_FAIL", str(exc)))

    lam = extract_split_sh_lambda_expr(u4_src)
    if lam is None:
        errs.append(("R2_SPLIT_SH_MISSING", f"cannot extract {U3_SPLIT_SH_ENV} lambda"))
    else:
        cpp2 = (
            "#include <cstdio>\n#include <cstdlib>\n#include <cstring>\n"
            "int main() {\n"
            f"    static const int split_sh_mode = {lam};\n"
            '    std::printf("%d\\n", split_sh_mode);\n'
            "    return 0;\n}\n"
        )
        try:
            exe2 = compile_cached_cpp(cpp2, "x37b_split_sh_cct")
            for label, val, exp in SPLIT_SH_CASES:
                env = dict(os.environ)
                env.pop(U3_SPLIT_SH_ENV, None)
                if val is not None:
                    env[U3_SPLIT_SH_ENV] = val
                res = subprocess.run([str(exe2)], env=env, text=True, capture_output=True, timeout=30)
                if exp is None:
                    if res.returncode == 0:
                        errs.append(("R2_SPLIT_SH_DID_NOT_ABORT", f"[{label}] val={val!r} returned 0"))
                    elif not res.stderr.strip():
                        errs.append(("R2_SPLIT_SH_STDERR_EMPTY", f"[{label}] aborted without stderr"))
                else:
                    if res.returncode != 0 or res.stdout.strip() != str(exp):
                        errs.append(("R2_SPLIT_SH_WRONG_VALUE", f"[{label}] val={val!r} exp={exp} rc={res.returncode} out={res.stdout!r} err={res.stderr[:120]!r}"))
        except Exception as exc:
            errs.append(("R2_SPLIT_SH_CCT_COMPILE_FAIL", str(exc)))
    return errs


# ============================================================================
# Pack32 runtime probe (also used as negative-witness gate for R4)
# ============================================================================
def run_pack32_probe(u4_src: str) -> Tuple[bool, str]:
    dev = strip_comments(preprocess_view(u4_src, MUSA_DEV_MACROS))
    host = strip_comments(preprocess_view(u4_src, MUSA_HOST_MACROS))
    fn = extract_function_def(dev, K_PACK32, required=False) or extract_function_def(host, K_PACK32, required=False)
    if fn is None:
        return False, "PACK32_FN_MISSING"
    fn_clean = re.sub(r"\b(?:__device__|__forceinline__|__restrict__)\b", "", fn)
    cpp = (
        "#include <cstdint>\n#include <cstdio>\n"
        + fn_clean + "\n"
        "static uint32_t ref_get32(uint64_t lo, uint64_t hi, int off) {\n"
        "    if (off < 8) return uint32_t((lo >> (off * 8)) & 0xFFFFFFFFULL);\n"
        "    return uint32_t((hi >> ((off - 8) * 8)) & 0xFFFFFFFFULL);\n"
        "}\n"
        "int main() {\n"
        "    uint64_t lo0 = 0x0706050403020100ULL, hi0 = 0x0F0E0D0C0B0A0908ULL;\n"
        "    const int offs[4] = {0, 4, 8, 12};\n"
        "    for (int i = 0; i < 4; ++i) {\n"
        "        uint32_t got = u4_r16_pack_get32(lo0, hi0, offs[i]);\n"
        "        uint32_t exp = ref_get32(lo0, hi0, offs[i]);\n"
        "        if (got != exp) {\n"
        "            std::printf(\"BAD off=%d got=0x%08x exp=0x%08x\\n\", offs[i], got, exp);\n"
        "            return 1;\n"
        "        }\n"
        "    }\n"
        "    uint64_t s = 0x123456789ABCDEF0ULL;\n"
        "    for (int i = 0; i < 1000; ++i) {\n"
        "        s ^= s << 13; s ^= s >> 7; s ^= s << 17;\n"
        "        uint64_t lo = s; s ^= s >> 11; uint64_t hi = s;\n"
        "        for (int k = 0; k < 4; ++k) {\n"
        "            uint32_t got = u4_r16_pack_get32(lo, hi, offs[k]);\n"
        "            uint32_t exp = ref_get32(lo, hi, offs[k]);\n"
        "            if (got != exp) {\n"
        "                std::printf(\"BAD_RAND off=%d\\n\", offs[k]);\n"
        "                return 2;\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    std::printf(\"PACK32_PROBE_OK\\n\");\n"
        "    return 0;\n}\n"
    )
    try:
        res = compile_ubsan(cpp, "x37b_pack32_probe")
    except Exception as exc:
        return False, f"PACK32_COMPILE_EXC:{exc}"
    if res.returncode != 0:
        return False, f"PACK32_OR_RUN_FAIL rc={res.returncode} out={res.stdout[-200:]} err={res.stderr[-600:]}"
    return ("PACK32_PROBE_OK" in res.stdout), f"rc={res.returncode} out={res.stdout.strip()!r}"


# ============================================================================
# R3 E2E 256-fiber 0-ULP oracle (subr4 vs legacy subr2, GU + DOWN)
# ============================================================================
E2E_DRIVER_TEMPLATE = r'''
#include <sys/wait.h>
#include <signal.h>

struct E2eCase {
    const char* name;
    int n;
    int pattern; // 1=spectrum, 2=disjoint_u128, 3=random_mix, 4=null_expert, 5=dup_in_tok, 6=neg_eid
    float clamp_lim;
    float sh_clamp;
    float sh_gs;
    float sh_us;
    uint32_t seed;
};

static uint32_t rng32(uint32_t& s) { s ^= s << 13; s ^= s >> 17; s ^= s << 5; return s; }
static float rng_f(uint32_t& s) { return (float(rng32(s) & 0xFFFFu) / 32768.0f - 1.0f) * 1.5f; }

static void pack_contig64_u4_16(const std::vector<uint8_t>& q4, int n_out, int n_in,
                                std::vector<uint8_t>& w_out, std::vector<uint32_t>& wsums) {
    require((n_out % 64) == 0 && (n_in % 128) == 0, "pack_contig64_u4_16 alignment");
    const int nb64 = n_out / 64;
    const int k128 = n_in / 128;
    w_out.assign(size_t(nb64) * size_t(k128) * 256u * 16u, 0u);
    wsums.assign(size_t(n_out), 0u);
    uint4* dst4 = reinterpret_cast<uint4*>(w_out.data());
    for (int b64 = 0; b64 < nb64; ++b64) {
        for (int r = 0; r < 64; ++r) {
            uint32_t s = 0u;
            for (int c = 0; c < n_in; ++c) s += q4[size_t(b64 * 64 + r) * size_t(n_in) + size_t(c)];
            wsums[size_t(b64 * 64 + r)] = s;
        }
        for (int kt = 0; kt < k128; ++kt) {
            for (int tid = 0; tid < 256; ++tid) {
                const int r = tid >> 2;
                const int k4 = tid & 3;
                const int row = b64 * 64 + r;
                uint32_t words[4] = {0, 0, 0, 0};
                for (int wi = 0; wi < 4; ++wi) {
                    const int col_lo = kt * 128 + wi * 32 + k4 * 4;
                    const int col_hi = col_lo + 16;
                    uint32_t wv = 0u;
                    for (int b = 0; b < 4; ++b) {
                        uint32_t lo = q4[size_t(row) * size_t(n_in) + size_t(col_lo + b)] & 15u;
                        uint32_t hi = q4[size_t(row) * size_t(n_in) + size_t(col_hi + b)] & 15u;
                        wv |= (lo | (hi << 4)) << (b * 8);
                    }
                    words[wi] = wv;
                }
                dst4[(size_t(b64) * size_t(k128) + size_t(kt)) * 256u + size_t(tid)] =
                    make_uint4(words[0], words[1], words[2], words[3]);
            }
        }
    }
}

static void fill_spectrum_ids(std::vector<int32_t>& d_ids, int n) {
    const int rr = n * 8;
    const int wanted[] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 11, 13, 15, 16};
    std::vector<int> cnts;
    for (int c : wanted) if (c <= n) cnts.push_back(c);
    std::sort(cnts.rbegin(), cnts.rend());
    int sum = 0;
    for (int c : cnts) sum += c;
    while (!cnts.empty() && sum > rr) { sum -= cnts.back(); cnts.pop_back(); }
    d_ids.assign(size_t(rr), -1);
    std::vector<int> load(size_t(n), 0);
    int eid = 10;
    for (int c : cnts) {
        std::vector<int> ord(static_cast<size_t>(n));
        for (int i = 0; i < n; ++i) ord[size_t(i)] = i;
        std::stable_sort(ord.begin(), ord.end(), [&](int a, int b) { return load[size_t(a)] < load[size_t(b)]; });
        for (int k = 0; k < c; ++k) {
            const int t = ord[size_t(k)];
            const int s = load[size_t(t)]++;
            require(s < 8, "fill_spectrum_ids token load > 8");
            d_ids[size_t(t) * 8u + size_t(s)] = eid;
        }
        ++eid;
    }
    int uniq = 100;
    for (int i = 0; i < rr; ++i) {
        if (d_ids[size_t(i)] < 0) d_ids[size_t(i)] = uniq++;
    }
    require(uniq <= 256, "fill_spectrum_ids expert overflow");
}

static void compare_f32_bits(const char* tag, const float* ref, const float* got, size_t cnt) {
    for (size_t i = 0; i < cnt; ++i) {
        if (!eq_f32_bits(got[i], ref[i])) {
            std::ostringstream os;
            os << tag << " idx=" << i << " got=" << got[i] << " ref=" << ref[i];
            throw std::runtime_error(os.str());
        }
    }
}

static void negative_witness_comparator() {
    float a[4] = {1.0f, 2.0f, 3.0f, 4.0f};
    float b[4] = {1.0f, 2.0f, std::nextafter(3.0f, 4.0f), 4.0f};
    bool threw = false;
    try { compare_f32_bits("NEG_WITNESS_1ULP", a, b, 4); } catch (...) { threw = true; }
    if (!threw) throw std::runtime_error("NEG_WITNESS_COMPARATOR_MISSED_1ULP");
}

static void verify_prot_none_guard() {
    GuardedBuf g;
    g.alloc(1024);
    pid_t pid = fork();
    if (pid == 0) {
        volatile uint32_t x = g.as<uint32_t>()[256];
        (void)x;
        _exit(0);
    }
    int status = 0;
    waitpid(pid, &status, 0);
    if (!(WIFSIGNALED(status) && WTERMSIG(status) == SIGSEGV))
        throw std::runtime_error("PROT_NONE_GUARD_READ_NOT_ENGAGED");
}

static void negative_witness_guard_write() {
    GuardedBuf g;
    g.alloc(512);
    pid_t pid = fork();
    if (pid == 0) {
        g.as<float>()[128] = 1.0f;
        _exit(0);
    }
    int status = 0;
    waitpid(pid, &status, 0);
    if (!(WIFSIGNALED(status) && WTERMSIG(status) == SIGSEGV))
        throw std::runtime_error("NEG_WITNESS_GUARD_WRITE_NOT_CAUGHT");
}

template <bool HAS_SHARED, bool PREFETCH_W>
static void run_case(const E2eCase& tc) {
    constexpr int kGuIn = 2048;
    constexpr int kNFF = 512;
    constexpr int kNEmbd = 128;
    const int n = tc.n;
    const int rr = n * 8;
    const int sh_slots_ref = HAS_SHARED ? ((n + 1) >> 1) : 0;
    const int sh_slots_new = HAS_SHARED ? ((n + 3) >> 2) : 0;
    const int y_ref = rr + sh_slots_ref;
    const int y_new = rr + sh_slots_new;
    const int E = 256;
    uint32_t rng = tc.seed;

    std::vector<int32_t> d_ids(size_t(rr), -1);
    int null_eid = -1;
    if (tc.pattern == 2) {
        for (int i = 0; i < rr; ++i) d_ids[size_t(i)] = i;
    } else if (tc.pattern == 3) {
        for (int i = 0; i < rr; ++i) d_ids[size_t(i)] = int32_t(rng32(rng) % unsigned(E));
        for (int t = 0; t < (n < 6 ? n : 6); ++t) d_ids[size_t(t * 8)] = 33;
        d_ids[size_t(3 * 8 + 4)] = -1;
    } else {
        fill_spectrum_ids(d_ids, n);
        if (tc.pattern == 4) {
            null_eid = d_ids[0];
        } else if (tc.pattern == 5) {
            d_ids[0] = 5; d_ids[1] = 5; d_ids[8] = 5; d_ids[16] = 5;
        } else if (tc.pattern == 6) {
            d_ids[size_t(3 * 8 + 7)] = -1;
            d_ids[size_t(5 * 8 + 6)] = -1;
            d_ids[size_t(5 * 8 + 7)] = -1;
            d_ids[size_t(7 * 8 + 3)] = -1;
        }
    }

    constexpr int kNumSlabs = 4;
    std::vector<std::vector<uint8_t>> slabs(kNumSlabs);
    size_t gate_off = 0, up_off = 0, gu_sc_off = 0, gu_su_off = 0, down_off = 0, d_sc_off = 0, d_su_off = 0;
    for (int s = 0; s < kNumSlabs; ++s) {
        std::vector<uint8_t> g_q(size_t(kNFF) * kGuIn), u_q(size_t(kNFF) * kGuIn), d_q(size_t(kNEmbd) * kNFF);
        for (auto& v : g_q) v = uint8_t(rng32(rng) & 15u);
        for (auto& v : u_q) v = uint8_t(rng32(rng) & 15u);
        for (auto& v : d_q) v = uint8_t(rng32(rng) & 15u);
        std::vector<uint8_t> gw, uw, dw;
        std::vector<uint32_t> gsu, usu, dsu;
        pack_contig64_u4_16(g_q, kNFF, kGuIn, gw, gsu);
        pack_contig64_u4_16(u_q, kNFF, kGuIn, uw, usu);
        pack_contig64_u4_16(d_q, kNEmbd, kNFF, dw, dsu);
        std::vector<float> gsc(kNFF), usc(kNFF), dsc(kNEmbd);
        for (int i = 0; i < kNFF; ++i) {
            gsc[size_t(i)] = 0.01f + 0.02f * std::fabs(rng_f(rng));
            usc[size_t(i)] = 0.01f + 0.02f * std::fabs(rng_f(rng));
        }
        for (int i = 0; i < kNEmbd; ++i) dsc[size_t(i)] = 0.01f + 0.03f * std::fabs(rng_f(rng));
        gate_off = 0;
        gu_sc_off = gw.size();
        gu_su_off = gu_sc_off + gsc.size() * sizeof(float);
        const size_t block_gu = gu_su_off + gsu.size() * sizeof(uint32_t);
        up_off = block_gu;
        down_off = up_off + block_gu;
        d_sc_off = dw.size();
        d_su_off = d_sc_off + dsc.size() * sizeof(float);
        const size_t total_b = down_off + d_su_off + dsu.size() * sizeof(uint32_t);
        slabs[size_t(s)].assign(total_b, 0u);
        uint8_t* p = slabs[size_t(s)].data();
        std::memcpy(p + gate_off, gw.data(), gw.size());
        std::memcpy(p + gate_off + gu_sc_off, gsc.data(), gsc.size() * sizeof(float));
        std::memcpy(p + gate_off + gu_su_off, gsu.data(), gsu.size() * sizeof(uint32_t));
        std::memcpy(p + up_off, uw.data(), uw.size());
        std::memcpy(p + up_off + gu_sc_off, usc.data(), usc.size() * sizeof(float));
        std::memcpy(p + up_off + gu_su_off, usu.data(), usu.size() * sizeof(uint32_t));
        std::memcpy(p + down_off, dw.data(), dw.size());
        std::memcpy(p + down_off + d_sc_off, dsc.data(), dsc.size() * sizeof(float));
        std::memcpy(p + down_off + d_su_off, dsu.data(), dsu.size() * sizeof(uint32_t));
    }
    std::vector<const void*> slots_layer(size_t(E), nullptr);
    for (int e = 0; e < E; ++e) slots_layer[size_t(e)] = slabs[size_t(e % kNumSlabs)].data();
    if (null_eid >= 0 && null_eid < E) slots_layer[size_t(null_eid)] = nullptr;
    const uint8_t* sh_g = slabs[0].data() + gate_off;
    const uint8_t* sh_u = slabs[0].data() + up_off;
    const uint8_t* sh_d = slabs[0].data() + down_off;

    GuardedBuf x_u32_g, x_sc_g, x_su_g;
    x_u32_g.alloc(size_t(n) * 512u * sizeof(uint32_t));
    x_sc_g.alloc(size_t(n) * sizeof(float));
    x_su_g.alloc(size_t(n) * sizeof(uint32_t));
    for (int t = 0; t < n; ++t) {
        x_sc_g.as<float>()[t] = 0.02f + 0.02f * std::fabs(rng_f(rng));
        uint32_t s = 0u;
        for (int w = 0; w < 512; ++w) {
            uint32_t b0 = 1u + (rng32(rng) % 254u), b1 = 1u + (rng32(rng) % 254u);
            uint32_t b2 = 1u + (rng32(rng) % 254u), b3 = 1u + (rng32(rng) % 254u);
            x_u32_g.as<uint32_t>()[size_t(t) * 512u + size_t(w)] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
            s += b0 + b1 + b2 + b3;
        }
        x_su_g.as<uint32_t>()[t] = s;
    }

    const size_t h_cnt = size_t(rr) * kNFF;
    const size_t sh_h_cnt = size_t(n) * kNFF;
    const size_t d_cnt = size_t(rr) * kNEmbd;
    const size_t sh_d_cnt = size_t(n) * kNEmbd;
    GuardedBuf h_ref_g, h_got_g, sh_h_ref_g, sh_h_got_g, d_ref_g, d_got_g, sh_d_ref_g, sh_d_got_g;
    h_ref_g.alloc(h_cnt * sizeof(float));
    h_got_g.alloc(h_cnt * sizeof(float));
    sh_h_ref_g.alloc(sh_h_cnt * sizeof(float));
    sh_h_got_g.alloc(sh_h_cnt * sizeof(float));
    d_ref_g.alloc(d_cnt * sizeof(float));
    d_got_g.alloc(d_cnt * sizeof(float));
    sh_d_ref_g.alloc(sh_d_cnt * sizeof(float));
    sh_d_got_g.alloc(sh_d_cnt * sizeof(float));
    std::fill_n(h_ref_g.as<float>(), h_cnt, -77.0f);
    std::fill_n(h_got_g.as<float>(), h_cnt, -77.0f);
    std::fill_n(sh_h_ref_g.as<float>(), sh_h_cnt, -88.0f);
    std::fill_n(sh_h_got_g.as<float>(), sh_h_cnt, -88.0f);
    std::fill_n(d_ref_g.as<float>(), d_cnt, -55.0f);
    std::fill_n(d_got_g.as<float>(), d_cnt, -55.0f);
    std::fill_n(sh_d_ref_g.as<float>(), sh_d_cnt, -66.0f);
    std::fill_n(sh_d_got_g.as<float>(), sh_d_cnt, -66.0f);

    // Legacy subr2_r16 GU reference
    for (int bx = 0; bx < 16; ++bx) {
        for (int by = 0; by < y_ref; ++by) {
            execute_cta_n(256, {unsigned(bx), unsigned(by), 0}, {16u, unsigned(y_ref), 1u}, [&]() {
                @@LEGACY_GU_CALL@@;
            }, int(tc.seed) + bx * 3 + by);
        }
    }
    // New subr4_r16 GU
    for (int bx = 0; bx < 16; ++bx) {
        for (int by = 0; by < y_new; ++by) {
            execute_cta_n(256, {unsigned(bx), unsigned(by), 0}, {16u, unsigned(y_new), 1u}, [&]() {
                @@SUBR4_GU_CALL@@;
            }, int(tc.seed) + bx * 3 + by);
        }
    }
    {
        std::string tag = std::string("R3_X37B_GU_0ULP_MISMATCH[") + tc.name + "]";
        compare_f32_bits(tag.c_str(), h_ref_g.as<float>(), h_got_g.as<float>(), h_cnt);
    }
    if (HAS_SHARED) {
        std::string tag = std::string("R3_X37B_SH_H_0ULP_MISMATCH[") + tc.name + "]";
        compare_f32_bits(tag.c_str(), sh_h_ref_g.as<float>(), sh_h_got_g.as<float>(), sh_h_cnt);
    }

    // Prequantize h -> (u32, sc, su) for both ref and got
    const int tot_h = rr + (HAS_SHARED ? n : 0);
    GuardedBuf h_u32_ref_g, h_sc_ref_g, h_su_ref_g, h_u32_got_g, h_sc_got_g, h_su_got_g;
    h_u32_ref_g.alloc(size_t(tot_h) * 128u * sizeof(uint32_t));
    h_sc_ref_g.alloc(size_t(tot_h) * sizeof(float));
    h_su_ref_g.alloc(size_t(tot_h) * sizeof(uint32_t));
    h_u32_got_g.alloc(size_t(tot_h) * 128u * sizeof(uint32_t));
    h_sc_got_g.alloc(size_t(tot_h) * sizeof(float));
    h_su_got_g.alloc(size_t(tot_h) * sizeof(uint32_t));
    for (int b = 0; b < tot_h; ++b) {
        execute_cta_n(128, {unsigned(b), 0, 0}, {unsigned(tot_h), 1, 1}, [&]() {
            imma_u4_quant_h512_batch_kernel(
                h_ref_g.as<float>(), HAS_SHARED ? sh_h_ref_g.as<float>() : nullptr, rr, HAS_SHARED ? n : 0,
                h_u32_ref_g.as<uint32_t>(), h_sc_ref_g.as<float>(), h_su_ref_g.as<uint32_t>());
        }, int(tc.seed) + 1000 + b);
        execute_cta_n(128, {unsigned(b), 0, 0}, {unsigned(tot_h), 1, 1}, [&]() {
            imma_u4_quant_h512_batch_kernel(
                h_got_g.as<float>(), HAS_SHARED ? sh_h_got_g.as<float>() : nullptr, rr, HAS_SHARED ? n : 0,
                h_u32_got_g.as<uint32_t>(), h_sc_got_g.as<float>(), h_su_got_g.as<uint32_t>());
        }, int(tc.seed) + 2000 + b);
    }
    for (size_t i = 0; i < size_t(tot_h) * 128u; ++i) {
        if (h_u32_got_g.as<uint32_t>()[i] != h_u32_ref_g.as<uint32_t>()[i]) {
            std::ostringstream os;
            os << "R3_X37B_PREQ_U32_MISMATCH[" << tc.name << "] idx=" << i;
            throw std::runtime_error(os.str());
        }
    }
    {
        char tag[128];
        std::snprintf(tag, sizeof(tag), "R3_X37B_PREQ_SC_SU_MISMATCH[%s]", tc.name);
        compare_f32_bits(tag, h_sc_ref_g.as<float>(), h_sc_got_g.as<float>(), size_t(tot_h));
        for (int i = 0; i < tot_h; ++i) {
            if (h_su_got_g.as<uint32_t>()[i] != h_su_ref_g.as<uint32_t>()[i])
                throw std::runtime_error(std::string(tag) + " sum");
        }
    }

    // Legacy subr2_r16 DOWN reference
    const int n_bx = kNEmbd / 128;
    for (int bx = 0; bx < n_bx; ++bx) {
        for (int by = 0; by < y_ref; ++by) {
            execute_cta_n(256, {unsigned(bx), unsigned(by), 0}, {unsigned(n_bx), unsigned(y_ref), 1u}, [&]() {
                @@LEGACY_DN_CALL@@;
            }, int(tc.seed) + bx * 17 + by);
        }
    }
    // New subr4_r16 DOWN
    for (int bx = 0; bx < n_bx; ++bx) {
        for (int by = 0; by < y_new; ++by) {
            execute_cta_n(256, {unsigned(bx), unsigned(by), 0}, {unsigned(n_bx), unsigned(y_new), 1u}, [&]() {
                @@SUBR4_DN_CALL@@;
            }, int(tc.seed) + bx * 17 + by);
        }
    }
    {
        std::string tag = std::string("R3_X37B_DN_0ULP_MISMATCH[") + tc.name + "]";
        compare_f32_bits(tag.c_str(), d_ref_g.as<float>(), d_got_g.as<float>(), d_cnt);
    }
    if (HAS_SHARED) {
        std::string tag = std::string("R3_X37B_SH_D_0ULP_MISMATCH[") + tc.name + "]";
        compare_f32_bits(tag.c_str(), sh_d_ref_g.as<float>(), sh_d_got_g.as<float>(), sh_d_cnt);
    }
}

int main() {
    static CtaRuntime rt;
    cta = &rt;
    negative_witness_comparator();
    verify_prot_none_guard();
    negative_witness_guard_write();
    run_case<true,  true >({"c01_n16_spectrum_sh1_pf1", 16, 1, 3.0f,  2.5f,  0.9f,  1.1f,  11u});
    run_case<false, false>({"c02_n16_u128_sh0_pf0",     16, 2, 3.0f,  3.0f,  1.0f,  1.0f,  22u});
    run_case<true,  false>({"c03_n9_tail1_sh1_pf0",      9, 1, 2.75f, 2.0f,  0.85f, 1.05f, 33u});
    run_case<false, true >({"c04_n10_tail2_neg_sh0_pf1",10, 6, 3.25f, 3.25f, 1.0f,  1.0f,  44u});
    run_case<true,  true >({"c05_n11_tail3_dup_sh1_pf1",11, 5, 2.5f,  1.75f, 0.95f, 1.15f, 55u});
    run_case<true,  false>({"c06_n13_tail1_mix_sh1_pf0",13, 3, 3.0f,  2.25f, 0.9f,  1.1f,  66u});
    run_case<false, false>({"c07_n16_null_sh0_pf0",     16, 4, 3.0f,  3.0f,  1.0f,  1.0f,  77u});
    run_case<false, true >({"c08_n16_spectrum_sh0_pf1", 16, 1, 3.0f,  3.0f,  1.0f,  1.0f,  88u});
    std::printf("R3_X37B_ORACLE_ALL_OK count=8\n");
    return 0;
}
'''


def _strip_dev_kw(fn_src: str) -> str:
    return re.sub(r"\b(?:__device__|__forceinline__|__restrict__)\b", "", fn_src)


def build_e2e_oracle_cpp(u4_src: str) -> Tuple[Optional[str], str]:
    dev = strip_comments(preprocess_view(u4_src, MUSA_DEV_MACROS))
    needed_helpers = {
        "put": extract_function_def(dev, K_PACK_PUT, required=False),
        "get16": extract_function_def(dev, K_PACK_GET16, required=False),
        "get32": extract_function_def(dev, K_PACK32, required=False),
        "dp4a": extract_function_def(dev, "dp_u4_exact", required=False),
    }
    missing_h = [k for k, v in needed_helpers.items() if not v]
    if missing_h:
        return None, f"R3B_MISSING_HELPERS:{missing_h}"
    kernels_raw = {
        "leg_gu": extract_function_def(dev, LEGACY_GU16, required=False),
        "leg_dn": extract_function_def(dev, LEGACY_DN16, required=False),
        "new_gu": extract_function_def(dev, K_SUBR4_GU, required=False),
        "new_dn": extract_function_def(dev, K_SUBR4_DN, required=False),
        "h512": extract_function_def(dev, LEGACY_QUANT_H512, required=False, param_substr="int rr"),
    }
    missing_k = [k for k, v in kernels_raw.items() if not v]
    if missing_k:
        return None, f"R3B_MISSING_KERNELS:{missing_k}"

    helpers = "\n".join([
        _strip_dev_kw(needed_helpers["put"]),
        _strip_dev_kw(needed_helpers["get16"]),
        _strip_dev_kw(needed_helpers["get32"]),
        re.sub(r"const\s+uint32_t\s*\*\s*xp\b", "BPtr<uint32_t> xp",
               _strip_dev_kw(needed_helpers["dp4a"])),
    ])

    gu_arg_map = {
        "d_slots_layer": "slots_layer.data()",
        "d_ids": "d_ids.data()",
        "x_u32": "x_u32_g.as<uint32_t>()",
        "x_scales": "x_sc_g.as<float>()",
        "x_sums": "x_su_g.as<uint32_t>()",
        "h_buf": "h_got_g.as<float>()",
        "gate_off": "gate_off",
        "up_off": "up_off",
        "gu_scales_off": "gu_sc_off",
        "gu_wsums_off": "gu_su_off",
        "gu_sc_off": "gu_sc_off",
        "gu_su_off": "gu_su_off",
        "n": "n",
        "rr": "rr",
        "clamp_limit": "tc.clamp_lim",
        "sh_gate_base": "sh_g",
        "sh_g_sc_off": "gu_sc_off",
        "sh_g_su_off": "gu_su_off",
        "sh_up_base": "sh_u",
        "sh_u_sc_off": "gu_sc_off",
        "sh_u_su_off": "gu_su_off",
        "sh_g_scales_off": "gu_sc_off",
        "sh_g_wsums_off": "gu_su_off",
        "sh_u_scales_off": "gu_sc_off",
        "sh_u_wsums_off": "gu_su_off",
        "sh_h_buf": "sh_h_got_g.as<float>()",
        "sh_clamp": "tc.sh_clamp",
        "sh_g_scale": "tc.sh_gs",
        "sh_u_scale": "tc.sh_us",
    }
    gu_arg_map_ref = dict(gu_arg_map)
    gu_arg_map_ref["h_buf"] = "h_ref_g.as<float>()"
    gu_arg_map_ref["sh_h_buf"] = "sh_h_ref_g.as<float>()"

    dn_arg_map = {
        "d_slots_layer": "slots_layer.data()",
        "d_ids": "d_ids.data()",
        "h_buf": "h_got_g.as<float>()",
        "d_buf": "d_got_g.as<float>()",
        "down_off": "down_off",
        "d_scales_off": "d_sc_off",
        "d_wsums_off": "d_su_off",
        "n_embd": "kNEmbd",
        "n": "n",
        "rr": "rr",
        "sh_down_base": "sh_d",
        "sh_d_sc_off": "d_sc_off",
        "sh_d_su_off": "d_su_off",
        "sh_h_buf": "sh_h_got_g.as<float>()",
        "sh_out": "sh_d_got_g.as<float>()",
        "sh_d_out": "sh_d_got_g.as<float>()",
        "sh_d_buf": "sh_d_got_g.as<float>()",
        "sh_d_scale": "0.85f",
        "h_u32_preq": "h_u32_got_g.as<uint32_t>()",
        "h_sc_preq": "h_sc_got_g.as<float>()",
        "h_su_preq": "h_su_got_g.as<uint32_t>()",
    }
    dn_arg_map_ref = dict(dn_arg_map)
    dn_arg_map_ref["h_buf"] = "h_ref_g.as<float>()"
    dn_arg_map_ref["d_buf"] = "d_ref_g.as<float>()"
    dn_arg_map_ref["sh_h_buf"] = "sh_h_ref_g.as<float>()"
    dn_arg_map_ref["sh_out"] = "sh_d_ref_g.as<float>()"
    dn_arg_map_ref["sh_d_out"] = "sh_d_ref_g.as<float>()"
    dn_arg_map_ref["sh_d_buf"] = "sh_d_ref_g.as<float>()"
    dn_arg_map_ref["h_u32_preq"] = "h_u32_ref_g.as<uint32_t>()"
    dn_arg_map_ref["h_sc_preq"] = "h_sc_ref_g.as<float>()"
    dn_arg_map_ref["h_su_preq"] = "h_su_ref_g.as<uint32_t>()"

    try:
        leg_gu_call = build_kernel_call(
            kernels_raw["leg_gu"], LEGACY_GU16,
            {"HAS_SHARED": "HAS_SHARED", "SPLIT_PROJ": "true", "PREFETCH_W": "PREFETCH_W"},
            gu_arg_map_ref, "leg_gu_ref")
        new_gu_call = build_kernel_call(
            kernels_raw["new_gu"], K_SUBR4_GU,
            {"HAS_SHARED": "HAS_SHARED", "PREFETCH_W": "PREFETCH_W", "SPLIT_PROJ": "true"},
            gu_arg_map, "subr4_gu_got")
        leg_dn_call = build_kernel_call(
            kernels_raw["leg_dn"], LEGACY_DN16,
            {"HAS_SHARED": "HAS_SHARED", "SERIAL_TILE": "true", "PREQUANT_H": "true"},
            dn_arg_map_ref, "leg_dn_ref")
        new_dn_call = build_kernel_call(
            kernels_raw["new_dn"], K_SUBR4_DN,
            {"HAS_SHARED": "HAS_SHARED", "SERIAL_TILE": "true", "PREQUANT_H": "true"},
            dn_arg_map, "subr4_dn_got")
    except KeyError as exc:
        return None, f"R3B_SIGNATURE_MISMATCH:{exc}"

    parts: List[str] = [FIBER_PRELUDE, HOST_VIEW_HERD_MACROS, helpers]
    aid = 0
    for key in ("leg_gu", "leg_dn", "new_gu", "new_dn", "h512"):
        rw, aid = rewrite_for_oracle(kernels_raw[key], aid)
        parts.append(rw)
    drv = (E2E_DRIVER_TEMPLATE
           .replace("@@LEGACY_GU_CALL@@", leg_gu_call)
           .replace("@@SUBR4_GU_CALL@@", new_gu_call)
           .replace("@@LEGACY_DN_CALL@@", leg_dn_call)
           .replace("@@SUBR4_DN_CALL@@", new_dn_call))
    parts.append(drv)
    return "\n".join(parts), "OK"


def run_e2e16_oracle(u4_src: str) -> Tuple[bool, str]:
    try:
        cpp, msg = build_e2e_oracle_cpp(u4_src)
    except Exception as exc:
        return False, f"R3B_BUILD_EXC:{exc}"
    if cpp is None:
        return False, msg
    try:
        res = compile_ubsan(cpp, "x37b_r3_e2e16")
    except Exception as exc:
        return False, f"R3B_COMPILE_EXC:{exc}"
    if res.returncode != 0:
        return False, f"R3B_COMPILE_OR_RUN_FAIL rc={res.returncode} out={res.stdout[-400:]} err={res.stderr[-1500:]}"
    ok = "R3_X37B_ORACLE_ALL_OK count=8" in res.stdout
    return ok, f"rc={res.returncode} out={res.stdout.strip()!r}"


# ============================================================================
# R4 Adversarial Single-Fault Mutants (>= 20, 100% killed)
# ============================================================================
def _replace_in_fn(src: str, fn_name: str, tr: Callable[[str], str], label: str) -> str:
    fn = extract_function_def(src, fn_name, required=False)
    if fn is None:
        raise AssertionError(f"Mutant {label}: function {fn_name} not found")
    mut = tr(fn)
    if mut == fn:
        raise AssertionError(f"Mutant {label}: transform no-op in {fn_name}")
    return src.replace(fn, mut, 1)


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s)


@dataclass(frozen=True)
class MutantSpec:
    name: str
    desc: str
    mutate: Callable[[str], str]
    gate: str  # "r1" | "env" | "split" | "pack32"


def _mut_split_sh(src: str, replace_default_with_one: bool) -> str:
    stmt = extract_split_sh_statement(src)
    if stmt is None:
        raise AssertionError("split_sh statement not found")
    if replace_default_with_one:
        pat = re.compile(r"(if\s*\([^;]*!\s*v\b[^;]*\)\s*\{?\s*return\s+)0(\s*;)")
        if not pat.search(stmt):
            raise AssertionError("split_sh default return 0 not found")
        mut = pat.sub(r"\g<1>1\2", stmt, count=1)
    else:
        mut = stmt.replace(f'"{U3_SPLIT_SH_ENV}"', '"HERD_WRONG_SPLIT_SH"')
        if mut == stmt:
            raise AssertionError("split_sh env string not found")
    return src.replace(stmt, mut, 1)


def _mut_env_fn(src: str, kind: str) -> str:
    fn = extract_function_def(src, K_ENV_FN, required=False)
    if fn is None:
        raise AssertionError(f"{K_ENV_FN} missing")
    if kind == "default_true":
        # In either common default-ON pattern the first `return true;` is the unset/empty default.
        mut = re.sub(r"\breturn\s+true\s*;", "return false;", fn, count=1)
        if mut == fn:
            raise AssertionError("env default return true not found")
        return src.replace(fn, mut, 1)
    if kind == "no_abort":
        if not re.search(r"\b(?:std::)?abort\s*\(\s*\)\s*;", fn):
            raise AssertionError("env abort() not found")
        mut = re.sub(r"\b(?:std::)?abort\s*\(\s*\)\s*;", "return false;", fn, count=1)
        return src.replace(fn, mut, 1)
    if kind == "wrong_var":
        mut = fn.replace(f'"{ENV_VAR}"', '"HERD_WRONG_R16_SUBR4"')
        if mut == fn:
            raise AssertionError("env var name not found")
        return src.replace(fn, mut, 1)
    if kind == "no_stderr":
        mut = fn.replace("stderr", "stdout", 1)
        if mut == fn:
            raise AssertionError("stderr token not found in env fn")
        return src.replace(fn, mut, 1)
    raise AssertionError(f"unknown env mutation {kind}")


MUTANTS: Tuple[MutantSpec, ...] = (
    MutantSpec(
        "M01_ENV_DEFAULT_TRUE",
        "X37-B env default false -> true",
        lambda s: _mut_env_fn(s, "default_true"),
        "r1",
    ),
    MutantSpec(
        "M02_ENV_NO_ABORT",
        "Remove abort() from X37-B env parser",
        lambda s: _mut_env_fn(s, "no_abort"),
        "env",
    ),
    MutantSpec(
        "M03_ENV_WRONG_VAR",
        "X37-B env var name typo",
        lambda s: _mut_env_fn(s, "wrong_var"),
        "r1",
    ),
    MutantSpec(
        "M04_ENV_NO_STDERR",
        "Redirect X37-B env diagnostic to stdout",
        lambda s: _mut_env_fn(s, "no_stderr"),
        "r1",
    ),
    MutantSpec(
        "M05_PACK32_BOUNDARY_BUG",
        "u4_r16_pack_get32 boundary off < 8 -> off <= 8",
        lambda s: _replace_in_fn(
            s, K_PACK32, lambda f: f.replace("off < 8", "off <= 8"), "M05"),
        "pack32",
    ),
    MutantSpec(
        "M06_PACK32_WRONG_HI_SHIFT",
        "u4_r16_pack_get32 hi shift (off - 8) -> off",
        lambda s: _replace_in_fn(
            s, K_PACK32, lambda f: re.sub(r"\(?\s*off\s*-\s*8\s*\)?", "off", f, count=1), "M06"),
        "pack32",
    ),
    MutantSpec(
        "M07_GU_DROP_LAUNCH_BOUNDS",
        "Remove __launch_bounds__(256, 4) from subr4 GU",
        lambda s: _replace_in_fn(
            s, K_SUBR4_GU, lambda f: f.replace("__launch_bounds__(256, 4)", "", 1), "M07"),
        "r1",
    ),
    MutantSpec(
        "M08_GU_INJECT_SHFL",
        "Inject __shfl_xor_sync into subr4 GU",
        lambda s: _replace_in_fn(
            s, K_SUBR4_GU,
            lambda f: f.replace("__syncthreads();", "(void)__shfl_xor_sync(0xffffffffu, tid, 1);\n    __syncthreads();", 1),
            "M08"),
        "r1",
    ),
    MutantSpec(
        "M09_GU_SMEM_BLOAT",
        "Add 200-float __shared__ to subr4 GU (SMEM > 2240)",
        lambda s: _replace_in_fn(
            s, K_SUBR4_GU, lambda f: f.replace("{", "{\n    __shared__ float s_bloat[200];", 1), "M09"),
        "r1",
    ),
    MutantSpec(
        "M10_GU_WRONG_SH_SLOTS",
        "subr4 GU sh_slots ((n + 3) >> 2) -> ((n + 1) >> 1)",
        lambda s: _replace_in_fn(
            s, K_SUBR4_GU,
            lambda f: re.sub(r"\(\s*n\s*\+\s*3\s*\)\s*>>\s*2", "((n + 1) >> 1)", f, count=1)
            if re.search(r"\(\s*n\s*\+\s*3\s*\)\s*>>\s*2", f) else f,
            "M10"),
        "r1",
    ),
    MutantSpec(
        "M11_GU_DROP_PREFETCH_W_PARAM",
        "Remove PREFETCH_W template param from subr4 GU",
        lambda s: _replace_in_fn(
            s, K_SUBR4_GU,
            lambda f: re.sub(r",\s*bool\s+PREFETCH_W\s*=\s*false", "", f, count=1)
            if "bool PREFETCH_W" in f else f,
            "M11"),
        "r1",
    ),
    MutantSpec(
        "M12_DN_DROP_LAUNCH_BOUNDS",
        "Remove __launch_bounds__(256, 4) from subr4 DOWN",
        lambda s: _replace_in_fn(
            s, K_SUBR4_DN, lambda f: f.replace("__launch_bounds__(256, 4)", "", 1), "M12"),
        "r1",
    ),
    MutantSpec(
        "M13_DN_SMEM_BLOAT",
        "Add 300-float __shared__ to subr4 DOWN (SMEM > 1800)",
        lambda s: _replace_in_fn(
            s, K_SUBR4_DN, lambda f: f.replace("{", "{\n    __shared__ float s_bloat[300];", 1), "M13"),
        "r1",
    ),
    MutantSpec(
        "M14_DN_DROP_SERIAL_TILE_LOOP",
        "subr4 DOWN SERIAL_TILE loop tile < 2 -> tile < 1",
        lambda s: _replace_in_fn(
            s, K_SUBR4_DN,
            lambda f: f.replace("tile < 2", "tile < 1", 1),
            "M14"),
        "r1",
    ),
    MutantSpec(
        "M15_DN_INJECT_SHFL",
        "Inject __shfl_xor_sync into subr4 DOWN",
        lambda s: _replace_in_fn(
            s, K_SUBR4_DN,
            lambda f: f.replace("__syncthreads();", "(void)__shfl_xor_sync(0xffffffffu, tid, 1);\n    __syncthreads();", 1),
            "M15"),
        "r1",
    ),
    MutantSpec(
        "M16_DN_DROP_PREQUANT_ARG",
        "Rename h_u32_preq param in subr4 DOWN",
        lambda s: _replace_in_fn(
            s, K_SUBR4_DN, lambda f: f.replace("h_u32_preq", "h_wrong_preq"), "M16"),
        "r1",
    ),
    MutantSpec(
        "M17_TRY_DROP_ENV_GUARD",
        "Bypass imma_musa_moe_r16_subr4_enabled in dispatcher",
        lambda s: _replace_in_fn(
            s, K_TRY_SUBR4,
            lambda f: f.replace(K_ENV_FN + "()", "true")
            if (K_ENV_FN + "()") in f else f.replace(K_ENV_FN, "true"),
            "M17"),
        "r1",
    ),
    MutantSpec(
        "M18_TRY_DROP_ROUTE_BATCH",
        "Remove 16-CTA route_top8_batch_kernel from dispatcher",
        lambda s: _replace_in_fn(
            s, K_TRY_SUBR4,
            lambda f: f.replace(LEGACY_ROUTE_BATCH, "imma_route_off"),
            "M18"),
        "r1",
    ),
    MutantSpec(
        "M19_TRY_CUDAMALLOC",
        "Inject cudaMalloc into dispatcher",
        lambda s: _replace_in_fn(
            s, K_TRY_SUBR4,
            lambda f: f.replace("{", "{\n    (void)cudaMalloc(nullptr, 1024);", 1),
            "M19"),
        "r1",
    ),
    MutantSpec(
        "M20_TRY_DROP_N_GUARD",
        "Relax n <= 16 guard in dispatcher",
        lambda s: _replace_in_fn(
            s, K_TRY_SUBR4,
            lambda f: re.sub(r"\bn\s*>\s*16\b", "n > 99", re.sub(r"\bn\s*<=\s*16\b", "n <= 99", f, count=1), count=1),
            "M20"),
        "r1",
    ),
    MutantSpec(
        "M21_LAUNCH_DROP_SUBR4",
        "Remove subr4 interception from imma_launch_moe_dedup_r16",
        lambda s: _replace_in_fn(
            s, K_LAUNCH16, lambda f: f.replace(K_TRY_SUBR4, K_TRY_SUBR4 + "_off"), "M21"),
        "r1",
    ),
    MutantSpec(
        "M22_SPLIT_SH_DEFAULT_ONE",
        "HERD_MUSA_U3_SPLIT_SH unset default 0 -> 1",
        lambda s: _mut_split_sh(s, True),
        "split",
    ),
    MutantSpec(
        "M23_SPLIT_SH_WRONG_VAR",
        "HERD_MUSA_U3_SPLIT_SH env string typo",
        lambda s: _mut_split_sh(s, False),
        "split",
    ),
    MutantSpec(
        "M24_DN_DROP_TILE_PIN",
        "Remove tile pin (HERD_KEEP_REG_1(tile) or literal \"+R\"(tile)) from subr4 DOWN",
        lambda s: _replace_in_fn(
            s, K_SUBR4_DN,
            lambda f: re.sub(r"HERD_KEEP_REG_1\s*\(\s*tile\s*\)\s*;", "", f, count=1)
            if re.search(r"HERD_KEEP_REG_1\s*\(\s*tile\s*\)", f)
            else re.sub(r'asm\s+volatile\s*\(\s*""\s*:\s*"\+R"\s*\(\s*tile\s*\)[^;]*;', "", f, count=1),
            "M24"),
        "r1",
    ),
)


# ============================================================================
# Unittest Suite
# ============================================================================
class TestWaveX37bMoeR16Subr4(unittest.TestCase):
    maxDiff = None

    @classmethod
    def setUpClass(cls) -> None:
        cls.raw_src = U4_SRC_PATH.read_text(encoding="utf-8")

    def test_r1_static_env_pack32_kernels_dispatch_and_x37c_default(self) -> None:
        errs = audit_r1_static(self.raw_src)
        ok32, msg32 = run_pack32_probe(self.raw_src)
        if not ok32:
            errs.append(("R1_PACK32_PROBE_FAIL", msg32))
        if errs:
            self.fail("Wave X37-B/C R1 static audit failed:\n" +
                      "\n".join(f"  [{rid}] {msg}" for rid, msg in errs))

    def test_r2_env_fail_closed_cct_subr4_and_u3_split_sh(self) -> None:
        errs = run_env_cct(self.raw_src)
        if errs:
            self.fail("Wave X37-B/C env CCT failed:\n" +
                      "\n".join(f"  [{rid}] {msg}" for rid, msg in errs))

    def test_r3_pack32_and_subr4_r16_0ulp_oracle_with_guard_and_neg_witness(self) -> None:
        ok32, msg32 = run_pack32_probe(self.raw_src)
        self.assertTrue(ok32, f"pack32 runtime probe failed: {msg32}")
        ok, msg = run_e2e16_oracle(self.raw_src)
        self.assertTrue(ok, f"R3 subr4_r16 vs legacy subr2_r16 0-ULP oracle failed: {msg}")

    def test_r4_adversarial_single_fault_mutants(self) -> None:
        self.assertGreaterEqual(len(MUTANTS), 20, f"expected >=20 mutants, got {len(MUTANTS)}")
        base_errs = audit_r1_static(self.raw_src) + run_env_cct(self.raw_src)
        if base_errs:
            self.fail("Baseline R1/R2 must be GREEN before mutant hunt:\n" +
                      "\n".join(f"  [{rid}] {msg}" for rid, msg in base_errs))
        survivors: List[str] = []
        for m in MUTANTS:
            try:
                mut_src = m.mutate(self.raw_src)
            except AssertionError as exc:
                survivors.append(f"{m.name}: mutation failed: {exc}")
                continue
            if mut_src == self.raw_src:
                survivors.append(f"{m.name}: no-op mutation")
                continue
            if m.gate == "r1":
                killed = bool(audit_r1_static(mut_src))
            elif m.gate == "env":
                killed = bool(run_env_cct(mut_src))
            elif m.gate == "split":
                killed = bool(run_env_cct(mut_src))
            elif m.gate == "pack32":
                okp, _ = run_pack32_probe(mut_src)
                killed = not okp
            else:
                raise AssertionError(f"unknown gate {m.gate}")
            if not killed:
                survivors.append(f"{m.name} ({m.desc})")
        self.assertEqual([], survivors, "Surviving mutants:\n" + "\n".join(survivors))


if __name__ == "__main__":
    unittest.main(verbosity=2)
