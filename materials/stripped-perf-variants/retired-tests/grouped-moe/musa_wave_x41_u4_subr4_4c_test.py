#!/usr/bin/env python3
"""Wave X41-C1 Independent Adversarial TDD Verification Suite.

Target: `features/grouped-moe/src/imma_u4_experts.hip`
  - R1: `imma_u4_moe_decode_gu_sk2_dedup_subr4_r16_256_kernel<HAS_SHARED, PREFETCH_W>`
        4-Cluster VGPR reduction (V=52 -> <=48):
        * single-operand `#if defined(__MUSA_ARCH__)` LICM fences (`"+R"(pass)`, `"+R"(tid)`, `"+R"(k)`)
          at loop heads of BOTH fast (`m_sub <= 2`) and slow (`else`, `m_sub in {3, 4}`) branches,
          with zero multi-`+R` operand merging (mp_21 erratum redline);
        * slow branch (`m_sub in {3, 4}`) removes 4-VGPR `g_next` double-buffer regardless of `PREFETCH_W`;
        * fast branch (`m_sub <= 2`) retains `if constexpr (PREFETCH_W)` double-buffer;
        * zero regression against X37-B / X38-1 static & resource locks.
  - R2: Legacy `imma_u4_moe_decode_down_fw256_dedup_subr4_r16_preq_kernel` strictly untouched
        (SMEM <= 1800 B, `sh[kSubR * 64]`, `ep_a`, `kp` 2-pass reload preserved) +
        parallel 1-Pass `imma_u4_moe_decode_down_fw256_dedup_subr4_1p_r16_preq_kernel<bool HAS_SHARED>`
        (`__launch_bounds__(256, 4)`, `static_assert <= 2752u`, 0-shfl/ballot/atomic/local-array,
         `sh_u.sh[kSubR * 128]` (2048 B) strictly disjoint from standalone `U4Red128Smem s_red` (512 B),
         0 `h_u32_preq` reloads inside `tile` loop, 0 `ep_a`, single-operand `"+R"(tid)` + `"+R"(tile)`) +
        fail-closed `imma_musa_moe_r16_subr4_dn1p_enabled()` (`HERD_MUSA_MOE_R16_SUBR4_DN1P`, default OFF).
  - R3: B=16 1x-weight-read Shared IMMA path:
        * fail-closed `imma_musa_moe_r16_sh_imma1x_enabled()` (`HERD_MUSA_MOE_R16_SH_IMMA1X`, default OFF);
        * `imma_u4_shared_gate_up_swiglu_kernel` aligns MUSA epilogue to `herd::musa_math::sigmoidf_fast(gv)`;
        * `imma_try_launch_moe_dedup_subr4_r16` dispatches 1x Shared GU (`shared_gate_up_swiglu<false, 2>`,
          32 CTA x 128T) + Routed GU `<false, PREFETCH_W>` (`y_gu = rr`) + `quant_h512<<<rr+n, 128>>>` +
          1x Shared DOWN (`souter_decode_n8<2, n==16>`, `blocks = n_embd>>4`, 128T, `h_u32_preq + rr*128`,
          `h_sc_preq + rr`, `h_su_preq + rr`) + Routed DOWN `<false>` (`y_dn = rr`, `subr4_1p` iff DN1P)
          strictly when `SH_IMMA1X && run_sh_gu && append_sh && (n_embd & 15) == 0 && aligned16(cx.x_u32)`.
  - R4: 256-fiber ucontext 0-ULP cross-kernel oracle (0x5A tri-state SMEM poison, Barrier-Epoch
        RAW/WAR/WAW detector, Forward / Reverse / Prime schedulers, GuardedBuf `mprotect(PROT_NONE)` on
        inputs, outputs, AND weight slabs, positive SIGSEGV + 1-ULP negative witnesses, `tile=0` vs
        `tile=1` distinct-weight anti-clobber & runtime barrier-reduction witness).
  - R5: Host dispatch CCT table (`DN1P x SH_IMMA1X x n x run_sh_gu x append_sh x align x PREFETCH_W x route`
        + fail-closed rejection table).
  - R6: Single-fault static (10) + real-compiled dynamic (9) adversarial mutation kill matrix (19 mutants).

Pure local CPU (g++ -std=c++20 UBSan). Never modifies source files; never touches remote GPU.
"""
from __future__ import annotations

import hashlib
import importlib.util
import os
import pathlib
import re
import signal
import subprocess
import sys
import unittest
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple

HERE = pathlib.Path(__file__).resolve().parent
U4_SRC_PATH = HERE.parent / "src" / "imma_u4_experts.hip"

# DRY reuse of proven C++20 parsing & 256-fiber helpers from X37-B / X36-B / X12-B2.
_SPEC = importlib.util.spec_from_file_location(
    "x37b_helper_mod_x41", HERE / "musa_wave_x37b_moe_r16_subr4_test.py"
)
assert _SPEC is not None
X37B = importlib.util.module_from_spec(_SPEC)
sys.modules["x37b_helper_mod_x41"] = X37B
_SPEC.loader.exec_module(X37B)

X12 = X37B.X12
BUILD_CACHE = X12.BUILD_CACHE
strip_comments = X37B.strip_comments
preprocess_view = X37B.preprocess_view
MUSA_DEV_MACROS = X37B.MUSA_DEV_MACROS
MUSA_HOST_MACROS = X37B.MUSA_HOST_MACROS
extract_function_def = X37B.extract_function_def
find_local_stack_arrays = X37B.find_local_stack_arrays
measure_kernel_smem_gpp = X37B.measure_kernel_smem_gpp
compile_cached_cpp = X37B.compile_cached_cpp
find_matching_delim = X37B.find_matching_delim
SHFL_RE = X37B.SHFL_RE
BALLOT_RE = X37B.BALLOT_RE
ATOMIC_RE = X37B.ATOMIC_RE
FIBER_PRELUDE = X37B.FIBER_PRELUDE
compile_ubsan = X37B.compile_ubsan
parse_template_params = X37B.parse_template_params
parse_kernel_params = X37B.parse_kernel_params
build_kernel_call = X37B.build_kernel_call

# ---------------------------------------------------------------------------
# Contract-pinned symbols & environment variables
# ---------------------------------------------------------------------------
K_GU_SUBR4 = "imma_u4_moe_decode_gu_sk2_dedup_subr4_r16_256_kernel"
K_GU_SUBR2 = "imma_u4_moe_decode_gu_sk2_dedup_subr2_r16_256_kernel"
K_DN_SUBR4 = "imma_u4_moe_decode_down_fw256_dedup_subr4_r16_preq_kernel"
K_DN_SUBR4_1P = "imma_u4_moe_decode_down_fw256_dedup_subr4_1p_r16_preq_kernel"
K_SH_GU = "imma_u4_shared_gate_up_swiglu_kernel"
K_SH_DN_SOUTER = "imma_u4_c64_souter_decode_n8_kernel"
K_QUANT_H512 = "imma_u4_quant_h512_batch_kernel"
K_ROUTE_BATCH = "imma_u4_route_top8_batch_kernel"
K_TRY_SUBR4 = "imma_try_launch_moe_dedup_subr4_r16"
K_ENV_DN1P_FN = "imma_musa_moe_r16_subr4_dn1p_enabled"
K_ENV_SH1X_FN = "imma_musa_moe_r16_sh_imma1x_enabled"
ENV_DN1P = "HERD_MUSA_MOE_R16_SUBR4_DN1P"
ENV_SH1X = "HERD_MUSA_MOE_R16_SH_IMMA1X"
K_PACK_PUT = "u4_r16_pack_put"
K_PACK_GET16 = "u4_r16_pack_get16"
K_PACK_GET32 = "u4_r16_pack_get32"

MULTI_R_ASM_RE = re.compile(
    r'asm\s+volatile\s*\([^;]*?"\+[Rr]"[^;]*?"\+[Rr]"[^;]*?\)\s*;', re.S
)
SINGLE_R_VAR_RE = lambda v: re.compile(
    rf'asm\s+volatile\s*\(\s*""\s*:\s*"\+[Rr]"\s*\(\s*{re.escape(v)}\s*\)\s*(?::\s*:\s*"memory"\s*)?\)\s*;'
)


# ============================================================================
# Shared-memory union rewriter supporting U4Red128Smem inside union (for DM01)
# ============================================================================
def rewrite_for_x41_oracle(fn_src: str, aid: int) -> Tuple[str, int]:
    """Rewrite a kernel for 256-fiber ByteArena execution; also handles `U4Red128Smem` inside unions."""
    s = re.sub(r"static_assert\s*\([^;]*\bsizeof\b[^;]*\)\s*;", "", fn_src)
    s = re.sub(r"static_assert\s*\([^;]*\bs_ti_u\b[^;]*\)\s*;", "", s)
    # Check if a __shared__ union contains a U4Red128Smem field (DM01 mutant aliasing test).
    if not re.search(r"__shared__\s+union\b[^{]*\{[^}]*U4Red128Smem\b", s, re.S):
        return X12._rewrite_shared_block_generic(s, aid)

    # Custom rewrite when U4Red128Smem sits inside a union: bind it to the exact same ByteArena `a`!
    s2 = re.sub(r"__launch_bounds__\s*\([^)]*\)", "", s)
    s2 = re.sub(r"\b(?:__global__|__device__|__forceinline__|__restrict__)\b", "", s2)
    s2 = re.sub(r"^\s*#\s*pragma\s+unroll[^\n]*$", "", s2, flags=re.M)
    s2 = re.sub(r'asm\s+volatile\s*\([^;]*\)\s*;', "(void)0;", s2)
    s2 = re.sub(r"const\s+uint32_t\s*\*\s*xp\b", "BPtr<uint32_t> xp", s2)

    m = re.search(r"(?:alignas\s*\([^)]*\)\s*)?\b__shared__\s+union\b[^{]*\{", s2)
    assert m is not None
    ob = m.end() - 1
    cb = find_matching_delim(s2, ob, "{", "}")
    semi = s2.find(";", cb)
    assert semi > cb
    inner = s2[ob + 1 : cb]
    vname = s2[cb + 1 : semi].strip()

    members: List[str] = []
    inits: List[str] = []
    sizes: List[str] = ["1"]
    for raw_item in inner.split(";"):
        item = raw_item.strip()
        if not item:
            continue
        m_red = re.match(r"U4Red128Smem\s+([A-Za-z_]\w*)$", item)
        m_arr = re.match(
            r"(uint32_t|int32_t|unsigned\s+int|float|uint64_t|int64_t|uint16_t|int16_t|uint8_t)\s+"
            r"([A-Za-z_]\w*)\s*\[\s*([^\]]+)\s*\]$",
            item,
        )
        if m_red:
            nm = m_red.group(1)
            members.append(f"U4Red128Smem {nm};")
            inits.append(f"{nm}(a)")
            sizes.append("512u")
        elif m_arr:
            ct, nm, dm = m_arr.group(1), m_arr.group(2), m_arr.group(3).strip()
            members.append(f"TrackedSmem1D<{ct}, ({dm})> {nm};")
            inits.append(f"{nm}(a, 0)")
            sizes.append(f"(sizeof({ct}) * ({dm}))")
        else:
            raise AssertionError(f"Unsupported aliased union member: {item}")

    max_expr = sizes[0]
    for t in sizes[1:]:
        max_expr = f"((size_t({max_expr}) > size_t({t})) ? size_t({max_expr}) : size_t({t}))"
    rep = (
        f"struct _AliasUnion_{aid} {{\n    " + "\n    ".join(members) + "\n"
        f"    explicit _AliasUnion_{aid}(ByteArena* a) : {', '.join(inits)} {{}}\n"
        f"}} {vname}(cta->slot({aid}, \"{vname}\", int({max_expr})));"
    )
    s2 = s2[: m.start()] + rep + s2[semi + 1 :]
    aid += 1
    return X12._rewrite_shared_block_generic(s2, aid)


# ============================================================================
# R1 / R2 / R3 Static Audit Helpers
# ============================================================================
def _extract_musa_arch_regions(src_segment: str) -> str:
    """Return concatenation of code guarded by `#if defined(__MUSA_ARCH__)` (or `#ifdef __MUSA_ARCH__`)."""
    out: List[str] = []
    pos = 0
    pat = re.compile(r"#\s*(?:if\s+defined\s*\(\s*__MUSA_ARCH__\s*\)|ifdef\s+__MUSA_ARCH__\b)")
    while True:
        m = pat.search(src_segment, pos)
        if not m:
            break
        cur = m.end()
        depth = 1
        end_pos = len(src_segment)
        for d in re.finditer(r"#\s*(if\b|ifdef\b|ifndef\b|else\b|elif\b|endif\b)", src_segment[cur:]):
            kw = d.group(1)
            if kw in ("if", "ifdef", "ifndef"):
                depth += 1
            elif kw == "endif":
                depth -= 1
                if depth == 0:
                    end_pos = cur + d.start()
                    break
            elif kw in ("else", "elif") and depth == 1:
                end_pos = cur + d.start()
                break
        out.append(src_segment[cur:end_pos])
        pos = end_pos
    return "\n".join(out)


def _extract_fast_slow_branches(gu_src: str) -> Tuple[Optional[str], Optional[str], Optional[str], Optional[str]]:
    m_br = re.search(r"\bif\s*\(\s*m_sub\s*<=\s*2\s*\)\s*\{", gu_src)
    if not m_br:
        return None, None, None, None
    fast_open = m_br.end() - 1
    fast_close = find_matching_delim(gu_src, fast_open, "{", "}")
    m_else = re.match(r"\s*else\s*\{", gu_src[fast_close + 1 :])
    if not m_else:
        return gu_src[: m_br.start()], gu_src[fast_open + 1 : fast_close], None, None
    slow_open = fast_close + 1 + m_else.end() - 1
    slow_close = find_matching_delim(gu_src, slow_open, "{", "}")
    return (
        gu_src[: m_br.start()],
        gu_src[fast_open + 1 : fast_close],
        gu_src[slow_open + 1 : slow_close],
        gu_src[slow_close + 1 :],
    )


def _audit_env_switch_static(
    errs: List[Tuple[str, str]],
    fn_src: Optional[str],
    fn_name: str,
    env_var: str,
    prefix: str,
    default_false: bool = True,
) -> None:
    if fn_src is None:
        errs.append((f"{prefix}_FN_MISSING", f"{fn_name}() missing"))
        return
    ws = re.sub(r"\s+", " ", fn_src)
    if not re.search(rf'\bgetenv\s*\(\s*"{re.escape(env_var)}"\s*\)', fn_src):
        errs.append((f"{prefix}_VAR_MISSING", f"{fn_name} missing getenv(\"{env_var}\")"))
    if not re.search(r"\b(?:std::)?abort\s*\(\s*\)", fn_src):
        errs.append((f"{prefix}_ABORT_MISSING", f"{fn_name} missing fail-closed std::abort()"))
    has_stderr = (
        re.search(rf"(?:std::)?fprintf\s*\(\s*stderr[^;]*{re.escape(env_var)}", fn_src, re.S) is not None
        or re.search(rf"(?:std::)?fputs\s*\([^;]*{re.escape(env_var)}[^;]*stderr", fn_src, re.S) is not None
    )
    if not has_stderr:
        errs.append((f"{prefix}_STDERR_MISSING", f"{fn_name} stderr diagnostic must name {env_var}"))
    exp_ret = "false" if default_false else "true"
    if not re.search(rf"if\s*\(\s*!\s*v\b[^;{{]*?\)\s*(?:\{{\s*)?return\s+{exp_ret}\s*;", ws):
        errs.append((f"{prefix}_DEFAULT_WRONG", f"{fn_name} must default {exp_ret} for unset/empty {env_var}"))
    if not re.search(r"==\s*'1'[^;]*return\s+true\s*;", ws):
        errs.append((f"{prefix}_ONE_MISSING", f"{fn_name} must return true for '1'"))
    if not re.search(r"==\s*'0'[^;]*return\s+false\s*;", ws):
        errs.append((f"{prefix}_ZERO_MISSING", f"{fn_name} must return false for '0'"))


def audit_static(u4_src: str) -> List[Tuple[str, str]]:
    errs: List[Tuple[str, str]] = []
    raw_nc = strip_comments(u4_src)
    dev = strip_comments(preprocess_view(u4_src, MUSA_DEV_MACROS))
    host = strip_comments(preprocess_view(u4_src, MUSA_HOST_MACROS))

    # =========================================================================
    # R1: subr4 GU 4-Cluster (V=52 -> <=48) + X37-B / X38-1 non-regression
    # =========================================================================
    gu_dev = extract_function_def(dev, K_GU_SUBR4, required=False)
    gu_raw = extract_function_def(raw_nc, K_GU_SUBR4, required=False)
    if gu_dev is None or gu_raw is None:
        errs.append(("R1_GU_MISSING", f"{K_GU_SUBR4} missing"))
    else:
        tps = [nm for nm, _ in parse_template_params(gu_dev)]
        if "HAS_SHARED" not in tps or "PREFETCH_W" not in tps:
            errs.append(("R1_GU_TEMPLATE", f"{K_GU_SUBR4} must keep HAS_SHARED and PREFETCH_W"))
        if "__launch_bounds__(256, 4)" not in gu_dev[: gu_dev.find("{")]:
            errs.append(("R1_GU_LAUNCH_BOUNDS", f"{K_GU_SUBR4} must declare __launch_bounds__(256, 4)"))
        if SHFL_RE.search(gu_dev):
            errs.append(("R1_GU_SHFL_FORBIDDEN", f"{K_GU_SUBR4} uses forbidden __shfl*"))
        if BALLOT_RE.search(gu_dev):
            errs.append(("R1_GU_BALLOT_FORBIDDEN", f"{K_GU_SUBR4} uses forbidden ballot/all/any"))
        if ATOMIC_RE.search(gu_dev):
            errs.append(("R1_GU_ATOMIC_FORBIDDEN", f"{K_GU_SUBR4} uses forbidden atomic*"))
        if find_local_stack_arrays(gu_dev):
            errs.append(("R1_GU_LOCAL_ARRAY_FORBIDDEN", f"{K_GU_SUBR4} declares local stack array"))
        if MULTI_R_ASM_RE.search(gu_dev) or MULTI_R_ASM_RE.search(gu_raw):
            errs.append(("R1_MULTI_R_ASM_FORBIDDEN", f"{K_GU_SUBR4} merges multiple +R operands in one asm"))
        try:
            sm = measure_kernel_smem_gpp(gu_dev, "x41_gu_subr4")
            if sm.get(0, 999999) > 2240:
                errs.append(("R1_GU_SMEM_EXCEEDED", f"{K_GU_SUBR4} SMEM={sm.get(0)} B > 2240 B"))
        except Exception as exc:
            errs.append(("R1_GU_SMEM_PROBE_FAIL", str(exc)))

        pre, fast_d, slow_d, after_d = _extract_fast_slow_branches(gu_dev)
        _, fast_r, slow_r, _ = _extract_fast_slow_branches(gu_raw)
        if fast_d is None or slow_d is None or fast_r is None or slow_r is None:
            errs.append(("R1_GU_BRANCHES_MISSING", f"{K_GU_SUBR4} missing if(m_sub<=2)/else split"))
        else:
            if pre and (re.search(r"\bag[0-3]\b", pre) or re.search(r"\bwg_it\b", pre)):
                errs.append(("R1_GU_PREBRANCH_LIVE", "ag0..3 or wg_it live before if(m_sub<=2)"))
            if after_d is None or not re.match(r"\s*__syncthreads\s*\(\s*\)\s*;", after_d):
                errs.append(("R1_GU_POST_BRANCH_SYNC_MISSING", "missing convergent __syncthreads() after branch"))

            # Fast branch: must retain PREFETCH_W double-buffer + single-operand LICM fences under __MUSA_ARCH__.
            if not re.search(r"if\s+constexpr\s*\(\s*PREFETCH_W\s*\)", fast_d) or not re.search(r"\bg_next\b", fast_d):
                errs.append(("R1_GU_FAST_PREFETCH_MISSING", "fast branch (m_sub<=2) must preserve PREFETCH_W g_next"))
            fast_guarded = _extract_musa_arch_regions(fast_r)
            for v in ("pass", "tid", "k"):
                if not SINGLE_R_VAR_RE(v).search(fast_guarded):
                    errs.append(("R1_GU_FAST_LICM_MISSING", f"fast branch missing #if defined(__MUSA_ARCH__) single +R({v})"))

            # Slow branch: MUST eliminate g_next double-buffer and add single-operand LICM fences.
            if re.search(r"\bg_next\b", slow_d) or re.search(r"\bPREFETCH_W\b", slow_d):
                errs.append(("R1_GU_SLOW_G_NEXT_FORBIDDEN", "slow branch (m_sub in {3,4}) must drop g_next / PREFETCH_W"))
            slow_guarded = _extract_musa_arch_regions(slow_r)
            for v in ("pass", "tid", "k"):
                if not SINGLE_R_VAR_RE(v).search(slow_guarded):
                    errs.append(("R1_GU_SLOW_LICM_MISSING", f"slow branch missing #if defined(__MUSA_ARCH__) single +R({v})"))

    # =========================================================================
    # R2: Legacy subr4 DOWN untouched + Parallel 1-Pass subr4_1p DOWN + Env
    # =========================================================================
    dn_leg = extract_function_def(dev, K_DN_SUBR4, required=False)
    if dn_leg is None:
        errs.append(("R2_LEGACY_DN_MISSING", f"{K_DN_SUBR4} missing"))
    else:
        if not re.search(r"sh\s*\[\s*kSubR\s*\*\s*64\s*\]", dn_leg):
            errs.append(("R2_LEGACY_DN_MODIFIED", f"{K_DN_SUBR4} must preserve sh[kSubR * 64]"))
        if "ep_a" not in dn_leg or not re.search(r"for\s*\(\s*int\s+kp\s*=\s*0\s*;\s*kp\s*<\s*2\s*;\s*\+\+kp\s*\)", dn_leg):
            errs.append(("R2_LEGACY_DN_MODIFIED", f"{K_DN_SUBR4} must preserve ep_a and kp 2-pass loop"))
        try:
            sm_leg = measure_kernel_smem_gpp(dn_leg, "x41_dn_legacy")
            if sm_leg.get(0, 999999) > 1800:
                errs.append(("R2_LEGACY_DN_SMEM_EXCEEDED", f"{K_DN_SUBR4} SMEM={sm_leg.get(0)} B > 1800 B"))
        except Exception as exc:
            errs.append(("R2_LEGACY_DN_SMEM_PROBE_FAIL", str(exc)))

    env_dn1p = extract_function_def(host, K_ENV_DN1P_FN, required=False) or extract_function_def(dev, K_ENV_DN1P_FN, required=False)
    _audit_env_switch_static(errs, env_dn1p, K_ENV_DN1P_FN, ENV_DN1P, "R2_ENV_DN1P", default_false=True)

    dn1p_dev = extract_function_def(dev, K_DN_SUBR4_1P, required=False)
    dn1p_raw = extract_function_def(raw_nc, K_DN_SUBR4_1P, required=False)
    if dn1p_dev is None or dn1p_raw is None:
        errs.append(("R2_DN1P_MISSING", f"{K_DN_SUBR4_1P} missing"))
    else:
        tps = [nm for nm, _ in parse_template_params(dn1p_dev)]
        if "HAS_SHARED" not in tps:
            errs.append(("R2_DN1P_TEMPLATE", f"{K_DN_SUBR4_1P} missing HAS_SHARED template param"))
        if "__launch_bounds__(256, 4)" not in dn1p_dev[: dn1p_dev.find("{")]:
            errs.append(("R2_DN1P_LAUNCH_BOUNDS", f"{K_DN_SUBR4_1P} must declare __launch_bounds__(256, 4)"))
        if SHFL_RE.search(dn1p_dev):
            errs.append(("R2_DN1P_SHFL_FORBIDDEN", f"{K_DN_SUBR4_1P} uses forbidden __shfl*"))
        if BALLOT_RE.search(dn1p_dev):
            errs.append(("R2_DN1P_BALLOT_FORBIDDEN", f"{K_DN_SUBR4_1P} uses forbidden ballot/all/any"))
        if ATOMIC_RE.search(dn1p_dev):
            errs.append(("R2_DN1P_ATOMIC_FORBIDDEN", f"{K_DN_SUBR4_1P} uses forbidden atomic*"))
        if find_local_stack_arrays(dn1p_dev):
            errs.append(("R2_DN1P_LOCAL_ARRAY_FORBIDDEN", f"{K_DN_SUBR4_1P} declares local stack array"))
        if MULTI_R_ASM_RE.search(dn1p_dev) or MULTI_R_ASM_RE.search(dn1p_raw):
            errs.append(("R1_MULTI_R_ASM_FORBIDDEN", f"{K_DN_SUBR4_1P} merges multiple +R operands in one asm"))

        # Must have static_assert <= 2752u and measured raw SMEM in [2560, 2752] B.
        if not re.search(r"static_assert\s*\([^;]*<=\s*2752[uU]?\b", dn1p_dev):
            errs.append(("R2_DN1P_STATIC_ASSERT_MISSING", f"{K_DN_SUBR4_1P} missing static_assert <= 2752u"))
        try:
            sm1p = measure_kernel_smem_gpp(dn1p_dev, "x41_dn1p")
            sm_val = sm1p.get(0, 999999)
            if sm_val > 2752:
                errs.append(("R2_DN1P_SMEM_EXCEEDED", f"{K_DN_SUBR4_1P} raw SMEM={sm_val} B > 2752 B"))
            elif sm_val < 2560:
                errs.append(("R2_DN1P_SMEM_SUSPICIOUS_ALIAS", f"{K_DN_SUBR4_1P} raw SMEM={sm_val} B < 2560 B (sh[4*128]=2048 + s_red=512 must not alias)"))
        except Exception as exc:
            errs.append(("R2_DN1P_SMEM_PROBE_FAIL", str(exc)))

        # sh_u union check: must hold sh[kSubR * 128] (or 512), NO ep_a, NO U4Red128Smem inside union.
        m_u = re.search(r"__shared__\s+union\s*\{", dn1p_dev)
        if not m_u:
            errs.append(("R2_DN1P_UNION_MISSING", f"{K_DN_SUBR4_1P} missing __shared__ union sh_u"))
        else:
            u_ob = m_u.end() - 1
            u_cb = find_matching_delim(dn1p_dev, u_ob, "{", "}")
            u_inner = dn1p_dev[u_ob + 1 : u_cb]
            if not re.search(r"uint32_t\s+sh\s*\[\s*(?:kSubR\s*\*\s*128|512)\s*\]\s*;", u_inner):
                errs.append(("R2_DN1P_SH_SIZE_WRONG", f"{K_DN_SUBR4_1P} sh_u must declare uint32_t sh[kSubR * 128]"))
            if "U4Red128Smem" in u_inner or "s_red" in u_inner:
                errs.append(("R2_DN1P_SRED_ALIASED_IN_UNION", f"{K_DN_SUBR4_1P} must NOT alias s_red inside sh_u union"))
            if "ep_a" in u_inner or re.search(r"\bep_a\b", dn1p_dev):
                errs.append(("R2_DN1P_EP_A_FORBIDDEN", f"{K_DN_SUBR4_1P} must delete ep_a and emit directly from registers"))
        if not re.search(r"__shared__\s+U4Red128Smem\s+s_red\s*;", dn1p_dev):
            errs.append(("R2_DN1P_SRED_STANDALONE_MISSING", f"{K_DN_SUBR4_1P} missing standalone __shared__ U4Red128Smem s_red;"))

        # Must have zero kp reload loop & zero h_u32_preq reads inside `for (int tile = 0; tile < 2; ++tile)`.
        if re.search(r"for\s*\(\s*int\s+kp\s*=", dn1p_dev):
            errs.append(("R2_DN1P_KP_RELOAD_FORBIDDEN", f"{K_DN_SUBR4_1P} must not have kp 2-pass reload loop"))
        m_tile = re.search(r"for\s*\(\s*int\s+tile\s*=\s*0\s*;\s*tile\s*<\s*2\s*;\s*\+\+tile\s*\)\s*\{", dn1p_dev)
        if not m_tile:
            errs.append(("R2_DN1P_TILE_LOOP_MISSING", f"{K_DN_SUBR4_1P} missing 2-tile loop"))
        else:
            t_ob = m_tile.end() - 1
            t_cb = find_matching_delim(dn1p_dev, t_ob, "{", "}")
            tile_body = dn1p_dev[t_ob + 1 : t_cb]
            if "h_u32_preq" in tile_body:
                errs.append(("R2_DN1P_RELOAD_IN_TILE_LOOP", f"{K_DN_SUBR4_1P} must not read h_u32_preq inside tile loop"))
            if not SINGLE_R_VAR_RE("tile").search(tile_body):
                errs.append(("R2_DN1P_TILE_PIN_MISSING", f"{K_DN_SUBR4_1P} missing single +R(tile) pin"))
        dn1p_guarded = _extract_musa_arch_regions(dn1p_raw)
        if not SINGLE_R_VAR_RE("tile").search(dn1p_guarded):
            errs.append(("R2_DN1P_TILE_PIN_GUARD_MISSING", f"{K_DN_SUBR4_1P} +R(tile) must be guarded by #if defined(__MUSA_ARCH__)"))
        if not SINGLE_R_VAR_RE("tid").search(dn1p_guarded):
            errs.append(("R2_DN1P_TID_PIN_MISSING", f"{K_DN_SUBR4_1P} missing #if defined(__MUSA_ARCH__) single +R(tid)"))

    # =========================================================================
    # R3: SH_IMMA1X switch + sigmoidf_fast alignment + host wiring
    # =========================================================================
    env_sh1x = extract_function_def(host, K_ENV_SH1X_FN, required=False) or extract_function_def(dev, K_ENV_SH1X_FN, required=False)
    _audit_env_switch_static(errs, env_sh1x, K_ENV_SH1X_FN, ENV_SH1X, "R3_ENV_SH1X", default_false=True)

    sh_gu_dev = extract_function_def(dev, K_SH_GU, required=False)
    sh_gu_raw = extract_function_def(raw_nc, K_SH_GU, required=False)
    if sh_gu_dev is None or sh_gu_raw is None:
        errs.append(("R3_SHARED_GU_MISSING", f"{K_SH_GU} missing"))
    else:
        if "herd::musa_math::sigmoidf_fast" not in sh_gu_dev:
            errs.append(("R3_SHARED_GU_SIGMOIDF_FAST_MISSING", f"{K_SH_GU} MUSA path must use herd::musa_math::sigmoidf_fast(gv)"))
        if "herd::musa_math::sigmoidf_fast" not in _extract_musa_arch_regions(sh_gu_raw):
            errs.append(("R3_SHARED_GU_MUSA_ARCH_GUARD", f"{K_SH_GU} sigmoidf_fast must be guarded by #if defined(__MUSA_ARCH__)"))

    try_fn = extract_function_def(host, K_TRY_SUBR4, required=False) or extract_function_def(dev, K_TRY_SUBR4, required=False)
    if try_fn is None:
        errs.append(("R3_TRY_SUBR4_MISSING", f"{K_TRY_SUBR4} missing"))
    else:
        for tok, rid in (
            (K_ENV_DN1P_FN, "R3_TRY_NO_DN1P_ENV"),
            (K_ENV_SH1X_FN, "R3_TRY_NO_SH1X_ENV"),
            (K_DN_SUBR4_1P, "R3_TRY_NO_DN1P_LAUNCH"),
            (K_DN_SUBR4, "R3_TRY_NO_LEGACY_DN_LAUNCH"),
            (K_SH_GU, "R3_TRY_NO_SH_GU_LAUNCH"),
            (K_SH_DN_SOUTER, "R3_TRY_NO_SH_DN_LAUNCH"),
        ):
            if tok not in try_fn:
                errs.append((rid, f"{K_TRY_SUBR4} missing `{tok}`"))
        if "cudaMalloc" in try_fn:
            errs.append(("R3_TRY_CUDAMALLOC", f"{K_TRY_SUBR4} must not call cudaMalloc"))

    return errs


# ============================================================================
# R2/R3 Dual Fail-Closed Env Subprocess CCT
# ============================================================================
ENV_CCT_TABLE: Tuple[Tuple[str, Optional[str], Optional[int]], ...] = (
    ("unset", None, 0),
    ("empty", "", 0),
    ("zero", "0", 0),
    ("one", "1", 1),
    ("bad_2", "2", None),
    ("bad_neg1", "-1", None),
    ("bad_true", "true", None),
    ("bad_false", "false", None),
    ("bad_01", "01", None),
    ("bad_10", "10", None),
    ("bad_lead_sp", " 1", None),
    ("bad_trail_sp", "1 ", None),
    ("bad_yes", "yes", None),
    ("bad_zero_sp", "0 ", None),
)


def run_dual_env_cct(u4_src: str) -> List[Tuple[str, str]]:
    errs: List[Tuple[str, str]] = []
    dev = strip_comments(preprocess_view(u4_src, MUSA_DEV_MACROS))
    host = strip_comments(preprocess_view(u4_src, MUSA_HOST_MACROS))

    fn_dn1p = extract_function_def(host, K_ENV_DN1P_FN, required=False) or extract_function_def(dev, K_ENV_DN1P_FN, required=False)
    fn_sh1x = extract_function_def(host, K_ENV_SH1X_FN, required=False) or extract_function_def(dev, K_ENV_SH1X_FN, required=False)
    if fn_dn1p is None:
        errs.append(("R2_ENV_DN1P_FN_MISSING", f"{K_ENV_DN1P_FN}() missing"))
    if fn_sh1x is None:
        errs.append(("R3_ENV_SH1X_FN_MISSING", f"{K_ENV_SH1X_FN}() missing"))
    if errs:
        return errs

    cpp = (
        "#include <cstdio>\n#include <cstdlib>\n#include <cstring>\n"
        + fn_dn1p + "\n"
        + fn_sh1x + "\n"
        "int main(int argc, char** argv) {\n"
        "    if (argc < 2) return 2;\n"
        f'    if (std::strcmp(argv[1], "dn1p") == 0) {{ std::printf("%d\\n", {K_ENV_DN1P_FN}() ? 1 : 0); return 0; }}\n'
        f'    if (std::strcmp(argv[1], "sh1x") == 0) {{ std::printf("%d\\n", {K_ENV_SH1X_FN}() ? 1 : 0); return 0; }}\n'
        "    return 3;\n}\n"
    )
    digest = hashlib.sha256(cpp.encode("utf-8")).hexdigest()[:16]
    src = BUILD_CACHE / f"x41_dual_env_{digest}.cpp"
    exe = BUILD_CACHE / f"x41_dual_env_{digest}.ubsan.exe"
    if not exe.exists():
        src.write_text(cpp, encoding="utf-8")
        c = subprocess.run(
            ["g++", "-std=c++20", "-O1", "-fsanitize=undefined", "-fno-sanitize-recover=all",
             str(src), "-o", str(exe)],
            text=True, capture_output=True,
        )
        if c.returncode != 0:
            return [("R2_ENV_COMPILE_FAIL", c.stderr[:800])]

    for mode, var, other_var in (
        ("dn1p", ENV_DN1P, ENV_SH1X),
        ("sh1x", ENV_SH1X, ENV_DN1P),
    ):
        for label, val, exp in ENV_CCT_TABLE:
            env = dict(os.environ)
            env.pop(ENV_DN1P, None)
            env.pop(ENV_SH1X, None)
            if val is not None:
                env[var] = val
            res = subprocess.run([str(exe), mode], env=env, text=True, capture_output=True, timeout=15)
            if exp is None:
                if res.returncode == 0:
                    errs.append((f"ENV_{mode.upper()}_NO_ABORT", f"[{label}] {var}={val!r} returned 0"))
                elif res.returncode != -signal.SIGABRT:
                    errs.append((f"ENV_{mode.upper()}_BAD_SIG", f"[{label}] {var}={val!r} rc={res.returncode} (exp -SIGABRT)"))
                elif var not in res.stderr:
                    errs.append((f"ENV_{mode.upper()}_STDERR_VAR", f"[{label}] stderr={res.stderr!r} missing {var}"))
            else:
                if res.returncode != 0 or res.stdout.strip() != str(exp):
                    errs.append((f"ENV_{mode.upper()}_WRONG_VAL", f"[{label}] {var}={val!r} exp={exp} rc={res.returncode} out={res.stdout!r}"))

        # Cross-variable isolation witness: garbage in `other_var` must NOT abort `var`!
        env_iso = dict(os.environ)
        env_iso[var] = "1"
        env_iso[other_var] = "TOTALLY_INVALID_GARBAGE"
        res_iso = subprocess.run([str(exe), mode], env=env_iso, text=True, capture_output=True, timeout=15)
        if res_iso.returncode != 0 or res_iso.stdout.strip() != "1":
            errs.append((f"ENV_{mode.upper()}_CROSS_POLLUTION", f"{other_var}=GARBAGE broke {var}=1: rc={res_iso.returncode} out={res_iso.stdout!r}"))

    return errs


# ============================================================================
# R4 256-Fiber ucontext 0-ULP Oracle (0x5A Poison, 3 Schedulers, GuardedBuf)
# ============================================================================
def build_x41_poisoned_prelude() -> str:
    """Extend X12/X36B prelude with:
      1) lethal 0x5A tri-state SMEM poison (u8=90!=128, u32=0x5A5A5A5A, f32=+1.5365e16);
      2) MUSA SFU sigmoidf_fast(x) = 1/(1+exp2(x*-1.44269504f)) so fallback 1/(1+expf(-x)) differs by >=1 ULP;
      3) 3 adversarial thread schedulers: Forward (0..N-1), Reverse (N-1..0), Prime ((t*173+37)%N)."""
    p = FIBER_PRELUDE
    old_sig = "static inline float sigmoidf_fast(float x) { return 1.0f / (1.0f + std::exp(-x)); }"
    new_sig = (
        "static inline float sigmoidf_fast(float x) {\n"
        "    return 1.0f / (1.0f + std::exp2(x * -1.4426950408889634f));\n"
        "}\n"
        "static inline float expf_host_ref(float x) { return std::exp(x); }"
    )
    assert old_sig in p, "sigmoidf_fast anchor missing"
    p = p.replace(old_sig, new_sig, 1)

    old_alloc = "data.assign(static_cast<size_t>(nbytes), 0xCDu);"
    new_alloc = "data.assign(static_cast<size_t>(nbytes), 0x5Au);"
    assert old_alloc in p, "ByteArena::reset allocation anchor missing"
    p = p.replace(old_alloc, new_alloc, 1)

    old_slot = "            arenas[id].reset(lbl, nbytes, &smem_writes);"
    new_slot = (
        "            arenas[id].reset(lbl, nbytes, &smem_writes);\n"
        "            if (g_prepoison_smem_init) {\n"
        "                for (size_t bi = 0; bi < arenas[id].init.size(); ++bi) arenas[id].init[bi] = 1u;\n"
        "            }"
    )
    assert old_slot in p, "CtaRuntime::slot reset anchor missing"
    p = p.replace(old_slot, new_slot, 1)
    assert "struct CtaRuntime {" in p
    p = p.replace(
        "struct CtaRuntime {",
        "static bool g_prepoison_smem_init = false;\nstruct CtaRuntime {",
        1,
    )
    return p


EXEC_3SCHED_SRC = r'''
// sched_mode: 0 = Forward (0..N-1), 1 = Reverse (N-1..0), 2 = Prime coprime stride ((t * 173 + 37) % N)
static CtaStats execute_cta_3sched(int n_threads, dim3 bx, dim3 gd,
                                   std::function<void()> fn, int sched_mode) {
    require(n_threads == 128 || n_threads == 256, "n_threads must be 128 or 256");
    blockDim = dim3{unsigned(n_threads), 1, 1};
    blockIdx = bx;
    gridDim = gd;
    cta->reset_all();
    cta->error = {};
    cta->step = std::move(fn);
    for (int i = 0; i < n_threads; ++i) {
        auto& l = cta->lanes[i];
        require(getcontext(&l.ctx) == 0, "getcontext failed");
        l.phase = Phase::ready;
        l.ctx.uc_stack.ss_sp = l.stack;
        l.ctx.uc_stack.ss_size = sizeof(l.stack);
        l.ctx.uc_link = &cta->host;
        makecontext(&l.ctx, lane_entry, 0);
    }
    int round = 0;
    for (;;) {
        for (int idx = 0; idx < n_threads; ++idx) {
            int t = idx;
            if (sched_mode == 1) {
                t = n_threads - 1 - idx;
            } else if (sched_mode == 2) {
                t = ((idx * 173) + 37 + round * 19) & (n_threads - 1);
            }
            if (cta->lanes[t].phase != Phase::ready) continue;
            threadIdx = {unsigned(t), 0, 0};
            require(swapcontext(&cta->host, &cta->lanes[t].ctx) == 0, "swapcontext host->lane failed");
            if (cta->error) std::rethrow_exception(cta->error);
        }
        int n_done = 0, n_bar = 0, bkey = -1;
        for (int t = 0; t < n_threads; ++t) {
            if (cta->lanes[t].phase == Phase::done) ++n_done;
            else if (cta->lanes[t].phase == Phase::barrier) {
                if (bkey < 0) bkey = cta->lanes[t].key;
                else if (cta->lanes[t].key != bkey) throw std::runtime_error("DIVERGENT_BARRIER_SITE");
                ++n_bar;
            }
        }
        if (n_done == n_threads) return {cta->barrier_count, cta->smem_writes, cta->sel_raw_untouched()};
        if (n_bar == n_threads) {
            ++cta->barrier_count;
            ++cta->epoch;
            for (int t = 0; t < n_threads; ++t) cta->lanes[t].phase = Phase::ready;
            ++round;
            continue;
        }
        if (n_bar > 0 && n_done > 0) throw std::runtime_error("DIVERGENT_PARTIAL_BARRIER");
        throw std::runtime_error("DEADLOCK_IN_CTA");
    }
}

// Exact 128-lane mp_21 imma_u8_m16n8k16 model for 128-fiber execution (supports Forward/Reverse/Prime schedulers).
static uint32_t g_imma_a[64];
static uint32_t g_imma_b[32];
static void imma_u8_m16n8k16(uint32_t a, uint32_t b, int32_t& c) {
    const int lane = int(threadIdx.x);
    if (lane < 64) g_imma_a[lane] = a;
    if (lane < 32) g_imma_b[lane] = b;
    __syncthreads();
    const int r = lane >> 3;
    const int col = lane & 7;
    uint32_t sum = 0u;
    for (int k4 = 0; k4 < 4; ++k4) {
        sum = __dp4a(g_imma_a[r * 4 + k4], g_imma_b[col * 4 + k4], sum);
    }
    c += static_cast<int32_t>(sum);
    __syncthreads();
}
'''

ORACLE_DRIVER_SRC = r'''
#include <sys/wait.h>
#include <signal.h>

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

struct GuardedWeightBank {
    static constexpr int kNumSlabs = 4;
    static constexpr int kGuIn = 2048;
    static constexpr int kNFF = 512;
    static constexpr int kNEmbd = 128; // Exactly 1 bx -> tile=0 (cols 0..63) vs tile=1 (cols 64..127)
    GuardedBuf slabs[kNumSlabs];
    size_t gate_off = 0, up_off = 0, gu_sc_off = 0, gu_su_off = 0;
    size_t down_off = 0, d_sc_off = 0, d_su_off = 0;
};
static GuardedWeightBank g_wb;

static void init_guarded_weights() {
    uint32_t rng = 0x5A41C101u;
    for (int s = 0; s < GuardedWeightBank::kNumSlabs; ++s) {
        std::vector<uint8_t> gq(size_t(GuardedWeightBank::kNFF) * GuardedWeightBank::kGuIn);
        std::vector<uint8_t> uq(size_t(GuardedWeightBank::kNFF) * GuardedWeightBank::kGuIn);
        std::vector<uint8_t> dq(size_t(GuardedWeightBank::kNEmbd) * GuardedWeightBank::kNFF);
        for (auto& v : gq) v = uint8_t(rng32(rng) & 15u);
        for (auto& v : uq) v = uint8_t(rng32(rng) & 15u);
        // Deliberately craft strongly contrasting weights between tile=0 (rows 0..63) and tile=1 (rows 64..127)!
        for (int r = 0; r < GuardedWeightBank::kNEmbd; ++r) {
            for (int c = 0; c < GuardedWeightBank::kNFF; ++c) {
                uint8_t base_v = uint8_t(rng32(rng) & 15u);
                if (r < 64) {
                    dq[size_t(r) * GuardedWeightBank::kNFF + size_t(c)] = uint8_t((base_v + 11u) & 15u);
                } else {
                    dq[size_t(r) * GuardedWeightBank::kNFF + size_t(c)] = uint8_t((15u - base_v) ^ ((c & 3) * 3u)) & 15u;
                }
            }
        }
        std::vector<uint8_t> gw, uw, dw;
        std::vector<uint32_t> gsu, usu, dsu;
        pack_contig64_u4_16(gq, GuardedWeightBank::kNFF, GuardedWeightBank::kGuIn, gw, gsu);
        pack_contig64_u4_16(uq, GuardedWeightBank::kNFF, GuardedWeightBank::kGuIn, uw, usu);
        pack_contig64_u4_16(dq, GuardedWeightBank::kNEmbd, GuardedWeightBank::kNFF, dw, dsu);
        std::vector<float> gsc(GuardedWeightBank::kNFF), usc(GuardedWeightBank::kNFF), dsc(GuardedWeightBank::kNEmbd);
        for (int i = 0; i < GuardedWeightBank::kNFF; ++i) {
            gsc[size_t(i)] = 0.015f + 0.025f * std::fabs(rng_f(rng));
            usc[size_t(i)] = 0.015f + 0.025f * std::fabs(rng_f(rng));
        }
        for (int i = 0; i < GuardedWeightBank::kNEmbd; ++i) {
            dsc[size_t(i)] = (i < 64 ? 0.02f : 0.07f) + 0.03f * std::fabs(rng_f(rng));
        }
        g_wb.gate_off = 0;
        g_wb.gu_sc_off = gw.size();
        g_wb.gu_su_off = g_wb.gu_sc_off + gsc.size() * sizeof(float);
        const size_t block_gu = g_wb.gu_su_off + gsu.size() * sizeof(uint32_t);
        g_wb.up_off = block_gu;
        g_wb.down_off = g_wb.up_off + block_gu;
        g_wb.d_sc_off = dw.size();
        g_wb.d_su_off = g_wb.d_sc_off + dsc.size() * sizeof(float);
        const size_t total_b = g_wb.down_off + g_wb.d_su_off + dsu.size() * sizeof(uint32_t);
        // Tight PROT_NONE guard page directly after each weight slab catches slow-path wg_it OOB read!
        g_wb.slabs[s].alloc(total_b);
        uint8_t* p = g_wb.slabs[s].as<uint8_t>();
        std::memcpy(p + g_wb.gate_off, gw.data(), gw.size());
        std::memcpy(p + g_wb.gate_off + g_wb.gu_sc_off, gsc.data(), gsc.size() * sizeof(float));
        std::memcpy(p + g_wb.gate_off + g_wb.gu_su_off, gsu.data(), gsu.size() * sizeof(uint32_t));
        std::memcpy(p + g_wb.up_off, uw.data(), uw.size());
        std::memcpy(p + g_wb.up_off + g_wb.gu_sc_off, usc.data(), usc.size() * sizeof(float));
        std::memcpy(p + g_wb.up_off + g_wb.gu_su_off, usu.data(), usu.size() * sizeof(uint32_t));
        std::memcpy(p + g_wb.down_off, dw.data(), dw.size());
        std::memcpy(p + g_wb.down_off + g_wb.d_sc_off, dsc.data(), dsc.size() * sizeof(float));
        std::memcpy(p + g_wb.down_off + g_wb.d_su_off, dsu.data(), dsu.size() * sizeof(uint32_t));
    }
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

static void verify_witnesses() {
    // 1-ULP negative comparator witness
    float a[2] = {1.0f, 3.0f};
    float b[2] = {1.0f, std::nextafter(3.0f, 4.0f)};
    bool threw = false;
    try { compare_f32_bits("NEG_1ULP", a, b, 2); } catch (...) { threw = true; }
    if (!threw) throw std::runtime_error("NEG_WITNESS_1ULP_MISSED");

    // Positive SIGSEGV mprotect(PROT_NONE) guard page witness
    GuardedBuf g;
    g.alloc(512);
    pid_t pid = fork();
    if (pid == 0) {
        volatile uint32_t v = g.as<uint32_t>()[128];
        (void)v;
        _exit(0);
    }
    int st = 0;
    waitpid(pid, &st, 0);
    if (!(WIFSIGNALED(st) && WTERMSIG(st) == SIGSEGV))
        throw std::runtime_error("POS_WITNESS_PROT_NONE_NOT_ENGAGED");
}

struct CaseSpec {
    const char* name;
    int n;
    std::vector<int> cnts; // expert multiplicities
    int null_eid;          // optional null slot expert id (-1 = none)
    bool dup_in_tok;
    float clamp_lim;
    float sh_clamp;
    float sh_gs;
    float sh_us;
    float sh_ds;
    uint32_t seed;
};

static void build_dids(const CaseSpec& tc, std::vector<int32_t>& d_ids) {
    const int n = tc.n;
    const int rr = n * 8;
    d_ids.assign(size_t(rr), -1);
    int base = 0;
    for (size_t e = 0; e < tc.cnts.size(); ++e) {
        const int eid = int(e) + 1;
        const int cnt = tc.cnts[e];
        for (int k = 0; k < cnt; ++k) {
            int tok = -1;
            for (int off = 0; off < n; ++off) {
                const int cand = (base + k + off) % n;
                bool has_free = false, has_same = false;
                for (int s = 0; s < 8; ++s) {
                    const int32_t v = d_ids[size_t(cand * 8 + s)];
                    if (v == -1) has_free = true;
                    if (v == eid) has_same = true;
                }
                if (has_free && !has_same) { tok = cand; break; }
            }
            require(tok >= 0, "build_dids: no free slot");
            for (int s = 0; s < 8; ++s) {
                if (d_ids[size_t(tok * 8 + s)] == -1) { d_ids[size_t(tok * 8 + s)] = eid; break; }
            }
        }
        base = (base + 1) % n;
    }
    if (tc.dup_in_tok) {
        d_ids[0] = 31;
        d_ids[1] = 31;
    }
}

static std::vector<int> pick_active_routed_a(const std::vector<int32_t>& d_ids, int rr) {
    std::vector<int> out;
    std::vector<bool> seen(64, false);
    int dups = 0, negs = 0;
    for (int a = 0; a < rr; ++a) {
        int eid = d_ids[size_t(a)];
        if (eid < 0) {
            if (negs < 2) { out.push_back(a); ++negs; }
            continue;
        }
        if (!seen[size_t(eid)]) {
            seen[size_t(eid)] = true;
            out.push_back(a);
        } else if (dups < 3) {
            out.push_back(a);
            ++dups;
        }
    }
    return out;
}

template <bool HAS_SHARED, bool PREFETCH_W>
static void run_e2e_case(const CaseSpec& tc, bool check_gu, bool check_dn, int& dn1p_bar_savings_seen) {
    const int n = tc.n;
    const int rr = n * 8;
    const int sh_slots_ref2 = HAS_SHARED ? ((n + 1) >> 1) : 0;
    const int sh_slots_new4 = HAS_SHARED ? ((n + 3) >> 2) : 0;
    const int y_ref2 = rr + sh_slots_ref2;
    const int y_new4 = rr + sh_slots_new4;

    std::vector<int32_t> d_ids_vec;
    build_dids(tc, d_ids_vec);
    GuardedBuf d_ids_g;
    d_ids_g.alloc(size_t(rr) * sizeof(int32_t));
    std::memcpy(d_ids_g.as<int32_t>(), d_ids_vec.data(), size_t(rr) * sizeof(int32_t));

    std::vector<const void*> slots_layer(64, nullptr);
    for (int e = 1; e < 64; ++e)
        slots_layer[size_t(e)] = g_wb.slabs[(e - 1) % GuardedWeightBank::kNumSlabs].as<uint8_t>();
    if (tc.null_eid > 0 && tc.null_eid < 64) slots_layer[size_t(tc.null_eid)] = nullptr;

    const uint8_t* sh_g = g_wb.slabs[0].as<uint8_t>() + g_wb.gate_off;
    const uint8_t* sh_u = g_wb.slabs[0].as<uint8_t>() + g_wb.up_off;
    const uint8_t* sh_d = g_wb.slabs[0].as<uint8_t>() + g_wb.down_off;
    const size_t gate_off = g_wb.gate_off, up_off = g_wb.up_off;
    const size_t gu_sc_off = g_wb.gu_sc_off, gu_su_off = g_wb.gu_su_off;
    const size_t down_off = g_wb.down_off, d_sc_off = g_wb.d_sc_off, d_su_off = g_wb.d_su_off;
    constexpr int kNEmbd = GuardedWeightBank::kNEmbd;

    GuardedBuf x_u32_g, x_sc_g, x_su_g;
    x_u32_g.alloc(size_t(n) * 512u * sizeof(uint32_t));
    x_sc_g.alloc(size_t(n) * sizeof(float));
    x_su_g.alloc(size_t(n) * sizeof(uint32_t));
    uint32_t rng = tc.seed;
    for (int t = 0; t < n; ++t) {
        x_sc_g.as<float>()[t] = 0.02f + 0.02f * std::fabs(rng_f(rng));
        uint32_t s = 0u;
        for (int w = 0; w < 512; ++w) {
            uint32_t b0 = 1u + (rng32(rng) % 254u);
            uint32_t b1 = 1u + (rng32(rng) % 254u);
            uint32_t b2 = 1u + (rng32(rng) % 254u);
            uint32_t b3 = 1u + (rng32(rng) % 254u);
            x_u32_g.as<uint32_t>()[size_t(t) * 512u + size_t(w)] =
                b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
            s += b0 + b1 + b2 + b3;
        }
        x_su_g.as<uint32_t>()[t] = s;
    }

    const size_t h_cnt = size_t(rr) * 512u;
    const size_t sh_h_cnt = size_t(n) * 512u;
    const size_t d_cnt = size_t(rr) * size_t(kNEmbd);
    const size_t sh_d_cnt = size_t(n) * size_t(kNEmbd);
    GuardedBuf h_ref_g, h_got_g, sh_h_ref_g, sh_h_got_g;
    GuardedBuf d_ref_g, d_got_g, sh_d_ref_g, sh_d_got_g;
    h_ref_g.alloc(h_cnt * sizeof(float));
    h_got_g.alloc(h_cnt * sizeof(float));
    sh_h_ref_g.alloc(sh_h_cnt * sizeof(float));
    sh_h_got_g.alloc(sh_h_cnt * sizeof(float));
    d_ref_g.alloc(d_cnt * sizeof(float));
    d_got_g.alloc(d_cnt * sizeof(float));
    sh_d_ref_g.alloc(sh_d_cnt * sizeof(float));
    sh_d_got_g.alloc(sh_d_cnt * sizeof(float));

    const std::vector<int> routed_a = pick_active_routed_a(d_ids_vec, rr);

    if (check_gu) {
        const int bx_list[] = {0, 1, 7, 15};
        g_prepoison_smem_init = false;
        std::fill_n(h_ref_g.as<float>(), h_cnt, -77.0f);
        std::fill_n(sh_h_ref_g.as<float>(), sh_h_cnt, -88.0f);
        for (int bx : bx_list) {
            for (int by = 0; by < sh_slots_ref2; ++by) {
                execute_cta_3sched(256, {unsigned(bx), unsigned(by), 0}, {16u, unsigned(y_ref2), 1u}, [&]() {
                    @@LEG_GU_CALL@@;
                }, 0);
            }
            for (int a : routed_a) {
                execute_cta_3sched(256, {unsigned(bx), unsigned(sh_slots_ref2 + a), 0}, {16u, unsigned(y_ref2), 1u}, [&]() {
                    @@LEG_GU_CALL@@;
                }, 0);
            }
        }
        // Test all 3 schedulers (Forward, Reverse, Prime) + 0x5A strict init=0 and prepoison init=1
        for (int smode = 0; smode < 3; ++smode) {
            for (int prep = 0; prep < 2; ++prep) {
                if (smode == 2 && prep == 1) continue; // 5 distinct schedule/poison points per case
                g_prepoison_smem_init = (prep != 0);
                std::fill_n(h_got_g.as<float>(), h_cnt, -77.0f);
                std::fill_n(sh_h_got_g.as<float>(), sh_h_cnt, -88.0f);
                for (int bx : bx_list) {
                    for (int by = 0; by < sh_slots_new4; ++by) {
                        execute_cta_3sched(256, {unsigned(bx), unsigned(by), 0}, {16u, unsigned(y_new4), 1u}, [&]() {
                            @@NEW_GU_CALL@@;
                        }, smode);
                    }
                    for (int a : routed_a) {
                        execute_cta_3sched(256, {unsigned(bx), unsigned(sh_slots_new4 + a), 0}, {16u, unsigned(y_new4), 1u}, [&]() {
                            @@NEW_GU_CALL@@;
                        }, smode);
                    }
                }
                std::ostringstream tag;
                tag << "R4_GU_0ULP[" << tc.name << ",sh=" << HAS_SHARED << ",pf=" << PREFETCH_W
                    << ",sched=" << smode << ",prep=" << prep << "]";
                compare_f32_bits((tag.str() + "_h").c_str(), h_ref_g.as<float>(), h_got_g.as<float>(), h_cnt);
                if (HAS_SHARED) {
                    compare_f32_bits((tag.str() + "_sh").c_str(), sh_h_ref_g.as<float>(), sh_h_got_g.as<float>(), sh_h_cnt);
                }
            }
        }
        g_prepoison_smem_init = false;
    }

    if (!check_dn) return;

    // Build tightly guarded high-entropy non-zero prequantized H512 buffers (both routed [0..rr) and shared [rr..rr+n)).
    const int tot_h = rr + (HAS_SHARED ? n : 0);
    GuardedBuf h_u32_g, h_sc_g, h_su_g;
    h_u32_g.alloc(size_t(tot_h) * 128u * sizeof(uint32_t));
    h_sc_g.alloc(size_t(tot_h) * sizeof(float));
    h_su_g.alloc(size_t(tot_h) * sizeof(uint32_t));
    for (int row = 0; row < tot_h; ++row) {
        h_sc_g.as<float>()[row] = 0.01f + 0.03f * std::fabs(rng_f(rng));
        uint32_t s = 0u;
        for (int w = 0; w < 128; ++w) {
            uint32_t b0 = 1u + ((rng32(rng) + uint32_t(row * 7 + w * 3)) % 253u);
            uint32_t b1 = 1u + ((rng32(rng) + uint32_t(row * 11 + w * 5)) % 253u);
            uint32_t b2 = 1u + ((rng32(rng) + uint32_t(row * 13 + w * 7)) % 253u);
            uint32_t b3 = 1u + ((rng32(rng) + uint32_t(row * 17 + w * 9)) % 253u);
            h_u32_g.as<uint32_t>()[size_t(row) * 128u + size_t(w)] =
                b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
            s += b0 + b1 + b2 + b3;
        }
        h_su_g.as<uint32_t>()[row] = s;
    }

    // Reference legacy subr4 DOWN (strict init=0, Forward)
    g_prepoison_smem_init = false;
    std::fill_n(d_ref_g.as<float>(), d_cnt, -55.0f);
    std::fill_n(sh_d_ref_g.as<float>(), sh_d_cnt, -66.0f);
    std::vector<int> ref_routed_bar(routed_a.size(), 0);
    for (int by = 0; by < sh_slots_new4; ++by) {
        execute_cta_3sched(256, {0u, unsigned(by), 0u}, {1u, unsigned(y_new4), 1u}, [&]() {
            @@LEG_DN_CALL@@;
        }, 0);
    }
    for (size_t i = 0; i < routed_a.size(); ++i) {
        const int a = routed_a[i];
        CtaStats st = execute_cta_3sched(256, {0u, unsigned(sh_slots_new4 + a), 0u}, {1u, unsigned(y_new4), 1u}, [&]() {
            @@LEG_DN_CALL@@;
        }, 0);
        ref_routed_bar[i] = st.barriers;
    }

    // New parallel subr4_1p DOWN across 3 schedulers x strict/prepoison 0x5A
    for (int smode = 0; smode < 3; ++smode) {
        for (int prep = 0; prep < 2; ++prep) {
            g_prepoison_smem_init = (prep != 0);
            std::fill_n(d_got_g.as<float>(), d_cnt, -55.0f);
            std::fill_n(sh_d_got_g.as<float>(), sh_d_cnt, -66.0f);
            for (int by = 0; by < sh_slots_new4; ++by) {
                execute_cta_3sched(256, {0u, unsigned(by), 0u}, {1u, unsigned(y_new4), 1u}, [&]() {
                    @@NEW_DN_CALL@@;
                }, smode);
            }
            for (size_t i = 0; i < routed_a.size(); ++i) {
                const int a = routed_a[i];
                CtaStats st = execute_cta_3sched(256, {0u, unsigned(sh_slots_new4 + a), 0u}, {1u, unsigned(y_new4), 1u}, [&]() {
                    @@NEW_DN_CALL@@;
                }, smode);
                // Verify real 1-pass barrier reduction on m_sub in {3, 4} (legacy uses +5 extra barriers per 3/4-row chunk)
                if (smode == 0 && prep == 0 && ref_routed_bar[i] >= st.barriers + 5) {
                    ++dn1p_bar_savings_seen;
                }
            }
            std::ostringstream tag;
            tag << "R4_DN1P_0ULP[" << tc.name << ",sh=" << HAS_SHARED
                << ",sched=" << smode << ",prep=" << prep << "]";
            compare_f32_bits((tag.str() + "_d").c_str(), d_ref_g.as<float>(), d_got_g.as<float>(), d_cnt);
            if (HAS_SHARED) {
                compare_f32_bits((tag.str() + "_sh").c_str(), sh_d_ref_g.as<float>(), sh_d_got_g.as<float>(), sh_d_cnt);
            }
        }
    }
    g_prepoison_smem_init = false;
}

static void run_sh_imma1x_suite() {
    struct ShRow {
        const char* name;
        int n;
        float clamp_lim;
        float gs, us, ds;
        uint32_t seed;
    };
    const ShRow rows[] = {
        {"sh_n09_cl2.0",  9, 2.0f, 0.85f, 1.05f, 0.95f, 701u},
        {"sh_n11_cl0.0", 11, 0.0f, 1.00f, 1.00f, 1.00f, 702u},
        {"sh_n15_cl1.75",15, 1.75f,0.95f, 1.15f, 0.80f, 703u},
        {"sh_n16_cl2.5", 16, 2.5f, 0.90f, 1.10f, 0.85f, 704u},
    };
    const uint8_t* sh_g = g_wb.slabs[0].as<uint8_t>() + g_wb.gate_off;
    const uint8_t* sh_u = g_wb.slabs[0].as<uint8_t>() + g_wb.up_off;
    const uint8_t* sh_d = g_wb.slabs[0].as<uint8_t>() + g_wb.down_off;
    const size_t gate_off = g_wb.gate_off, up_off = g_wb.up_off;
    const size_t gu_sc_off = g_wb.gu_sc_off, gu_su_off = g_wb.gu_su_off;
    const size_t down_off = g_wb.down_off, d_sc_off = g_wb.d_sc_off, d_su_off = g_wb.d_su_off;
    constexpr int kNEmbd = GuardedWeightBank::kNEmbd;
    constexpr int kNFF = GuardedWeightBank::kNFF;
    constexpr int kGuIn = GuardedWeightBank::kGuIn;

    for (const auto& r : rows) {
        const int n = r.n;
        const int rr = n * 8;
        const int sh_slots = (n + 3) >> 2;
        const int y_tot = rr + sh_slots;
        uint32_t rng = r.seed;

        // Tightly guarded n-row inputs (PROT_NONE immediately after row n-1!)
        GuardedBuf x_u32_g, x_sc_g, x_su_g, sh_h_ref_g, sh_h_got_g;
        x_u32_g.alloc(size_t(n) * 512u * sizeof(uint32_t));
        x_sc_g.alloc(size_t(n) * sizeof(float));
        x_su_g.alloc(size_t(n) * sizeof(uint32_t));
        sh_h_ref_g.alloc(size_t(n) * size_t(kNFF) * sizeof(float));
        sh_h_got_g.alloc(size_t(n) * size_t(kNFF) * sizeof(float));
        for (int t = 0; t < n; ++t) {
            x_sc_g.as<float>()[t] = 0.02f + 0.02f * std::fabs(rng_f(rng));
            uint32_t s = 0u;
            for (int w = 0; w < 512; ++w) {
                uint32_t b0 = 1u + (rng32(rng) % 254u);
                uint32_t b1 = 1u + (rng32(rng) % 254u);
                uint32_t b2 = 1u + (rng32(rng) % 254u);
                uint32_t b3 = 1u + (rng32(rng) % 254u);
                x_u32_g.as<uint32_t>()[size_t(t) * 512u + size_t(w)] =
                    b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
                s += b0 + b1 + b2 + b3;
            }
            x_su_g.as<uint32_t>()[t] = s;
        }

        // Reference shared GU via subr4 GU <true, false> (shared CTAs by = 0..sh_slots-1, all 16 bx)
        GuardedBuf d_ids_dummy, h_dummy;
        d_ids_dummy.alloc(size_t(rr) * sizeof(int32_t));
        h_dummy.alloc(size_t(rr) * size_t(kNFF) * sizeof(float));
        std::fill_n(d_ids_dummy.as<int32_t>(), rr, -1);
        std::vector<const void*> slots_dummy(64, nullptr);
        std::fill_n(sh_h_ref_g.as<float>(), size_t(n) * size_t(kNFF), -91.0f);
        g_prepoison_smem_init = false;
        CaseSpec tc{};
        tc.clamp_lim = r.clamp_lim; tc.sh_clamp = r.clamp_lim;
        tc.sh_gs = r.gs; tc.sh_us = r.us; tc.sh_ds = r.ds;
        for (int bx = 0; bx < 16; ++bx) {
            for (int by = 0; by < sh_slots; ++by) {
                execute_cta_3sched(256, {unsigned(bx), unsigned(by), 0u}, {16u, unsigned(y_tot), 1u}, [&]() {
                    constexpr bool HAS_SHARED = true;
                    constexpr bool PREFETCH_W = false;
                    auto& slots_layer = slots_dummy;
                    auto& d_ids_g = d_ids_dummy;
                    auto& h_got_g = h_dummy;
                    auto& sh_h_got_g = sh_h_ref_g;
                    @@NEW_GU_CALL@@;
                }, 0);
            }
        }

        // 1x-weight-read native IMMA Shared GU (32 CTAs x 128T) across Forward/Reverse/Prime schedulers
        for (int smode = 0; smode < 3; ++smode) {
            std::fill_n(sh_h_got_g.as<float>(), size_t(n) * size_t(kNFF), -92.0f);
            for (int bx = 0; bx < (kNFF >> 4); ++bx) {
                execute_cta_3sched(128, {unsigned(bx), 0u, 0u}, {unsigned(kNFF >> 4), 1u, 1u}, [&]() {
                    imma_u4_shared_gate_up_swiglu_kernel<false, 2>(
                        reinterpret_cast<const uint4*>(sh_g),
                        reinterpret_cast<const float*>(sh_g + gu_sc_off),
                        reinterpret_cast<const uint32_t*>(sh_g + gu_su_off),
                        reinterpret_cast<const uint4*>(sh_u),
                        reinterpret_cast<const float*>(sh_u + gu_sc_off),
                        reinterpret_cast<const uint32_t*>(sh_u + gu_su_off),
                        x_u32_g.as<uint32_t>(), x_sc_g.as<float>(), x_su_g.as<uint32_t>(),
                        sh_h_got_g.as<float>(), kGuIn, kNFF, n, r.clamp_lim, r.gs, r.us);
                }, smode);
            }
            std::ostringstream tag;
            tag << "R3C_SH_IMMA1X_GU_0ULP[" << r.name << ",sched=" << smode << "]";
            compare_f32_bits(tag.str().c_str(), sh_h_ref_g.as<float>(), sh_h_got_g.as<float>(), size_t(n) * size_t(kNFF));
        }

        // Tightly guarded n-row prequantized H512 for Shared DOWN (PROT_NONE immediately after row n-1!)
        GuardedBuf h_u32_sh_g, h_sc_sh_g, h_su_sh_g, sh_d_ref_g, sh_d_got_g;
        h_u32_sh_g.alloc(size_t(n) * 128u * sizeof(uint32_t));
        h_sc_sh_g.alloc(size_t(n) * sizeof(float));
        h_su_sh_g.alloc(size_t(n) * sizeof(uint32_t));
        sh_d_ref_g.alloc(size_t(n) * size_t(kNEmbd) * sizeof(float));
        sh_d_got_g.alloc(size_t(n) * size_t(kNEmbd) * sizeof(float));

        // Combined buffer for legacy subr4 DOWN reference (shared rows sit at [rr .. rr+n))
        GuardedBuf h_u32_all_g, h_sc_all_g, h_su_all_g, d_dummy;
        h_u32_all_g.alloc(size_t(rr + n) * 128u * sizeof(uint32_t));
        h_sc_all_g.alloc(size_t(rr + n) * sizeof(float));
        h_su_all_g.alloc(size_t(rr + n) * sizeof(uint32_t));
        d_dummy.alloc(size_t(rr) * size_t(kNEmbd) * sizeof(float));
        for (int row = 0; row < n; ++row) {
            const float sc = 0.01f + 0.03f * std::fabs(rng_f(rng));
            h_sc_sh_g.as<float>()[row] = sc;
            h_sc_all_g.as<float>()[rr + row] = sc;
            uint32_t s = 0u;
            for (int w = 0; w < 128; ++w) {
                uint32_t b0 = 1u + ((rng32(rng) + uint32_t(row * 7 + w * 3)) % 253u);
                uint32_t b1 = 1u + ((rng32(rng) + uint32_t(row * 11 + w * 5)) % 253u);
                uint32_t b2 = 1u + ((rng32(rng) + uint32_t(row * 13 + w * 7)) % 253u);
                uint32_t b3 = 1u + ((rng32(rng) + uint32_t(row * 17 + w * 9)) % 253u);
                uint32_t pk = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
                h_u32_sh_g.as<uint32_t>()[size_t(row) * 128u + size_t(w)] = pk;
                h_u32_all_g.as<uint32_t>()[size_t(rr + row) * 128u + size_t(w)] = pk;
                s += b0 + b1 + b2 + b3;
            }
            h_su_sh_g.as<uint32_t>()[row] = s;
            h_su_all_g.as<uint32_t>()[rr + row] = s;
        }

        // Reference legacy subr4 DOWN <true> for shared CTAs
        std::fill_n(sh_d_ref_g.as<float>(), size_t(n) * size_t(kNEmbd), -93.0f);
        for (int by = 0; by < sh_slots; ++by) {
            execute_cta_3sched(256, {0u, unsigned(by), 0u}, {1u, unsigned(y_tot), 1u}, [&]() {
                constexpr bool HAS_SHARED = true;
                auto& slots_layer = slots_dummy;
                auto& d_ids_g = d_ids_dummy;
                auto& d_ref_g = d_dummy;
                auto& h_u32_g = h_u32_all_g;
                auto& h_sc_g = h_sc_all_g;
                auto& h_su_g = h_su_all_g;
                @@LEG_DN_CALL@@;
            }, 0);
        }

        // 1x-weight-read native IMMA Shared DOWN (n_embd>>4 = 8 CTAs x 128T) across 3 schedulers
        for (int smode = 0; smode < 3; ++smode) {
            std::fill_n(sh_d_got_g.as<float>(), size_t(n) * size_t(kNEmbd), -94.0f);
            for (int bx = 0; bx < (kNEmbd >> 4); ++bx) {
                execute_cta_3sched(128, {unsigned(bx), 0u, 0u}, {unsigned(kNEmbd >> 4), 1u, 1u}, [&]() {
                    if (n == 16) {
                        imma_u4_c64_souter_decode_n8_kernel<2, true>(
                            reinterpret_cast<const uint4*>(sh_d),
                            reinterpret_cast<const float*>(sh_d + d_sc_off),
                            reinterpret_cast<const uint32_t*>(sh_d + d_su_off),
                            h_u32_sh_g.as<uint32_t>(), h_sc_sh_g.as<float>(), h_su_sh_g.as<uint32_t>(),
                            sh_d_got_g.as<float>(), kNFF, kNEmbd, n, r.ds);
                    } else {
                        imma_u4_c64_souter_decode_n8_kernel<2, false>(
                            reinterpret_cast<const uint4*>(sh_d),
                            reinterpret_cast<const float*>(sh_d + d_sc_off),
                            reinterpret_cast<const uint32_t*>(sh_d + d_su_off),
                            h_u32_sh_g.as<uint32_t>(), h_sc_sh_g.as<float>(), h_su_sh_g.as<uint32_t>(),
                            sh_d_got_g.as<float>(), kNFF, kNEmbd, n, r.ds);
                    }
                }, smode);
            }
            std::ostringstream tag;
            tag << "R3C_SH_IMMA1X_DN_0ULP[" << r.name << ",sched=" << smode << "]";
            compare_f32_bits(tag.str().c_str(), sh_d_ref_g.as<float>(), sh_d_got_g.as<float>(), size_t(n) * size_t(kNEmbd));
        }

        // Positive SIGSEGV witness: wrongly dispatching FIXED_FULL=true for n==15 MUST crash on PROT_NONE!
        if (n == 15) {
            pid_t pid = fork();
            if (pid == 0) {
                execute_cta_3sched(128, {0u, 0u, 0u}, {unsigned(kNEmbd >> 4), 1u, 1u}, [&]() {
                    imma_u4_c64_souter_decode_n8_kernel<2, true>(
                        reinterpret_cast<const uint4*>(sh_d),
                        reinterpret_cast<const float*>(sh_d + d_sc_off),
                        reinterpret_cast<const uint32_t*>(sh_d + d_su_off),
                        h_u32_sh_g.as<uint32_t>(), h_sc_sh_g.as<float>(), h_su_sh_g.as<uint32_t>(),
                        sh_d_got_g.as<float>(), kNFF, kNEmbd, n, r.ds);
                }, 0);
                _exit(0);
            }
            int st = 0;
            waitpid(pid, &st, 0);
            if (!(WIFSIGNALED(st) && WTERMSIG(st) == SIGSEGV)) {
                throw std::runtime_error("R3C_POS_WITNESS_FIXED_FULL_N15_DID_NOT_SIGSEGV");
            }
        }
    }
}

int main(int argc, char** argv) {
    static CtaRuntime rt;
    cta = &rt;
    const std::string mode = (argc >= 2) ? std::string(argv[1]) : std::string("all");
    verify_witnesses();
    init_guarded_weights();

    // Algorithm G cases covering cnt in {1,2,3,4,5,7,13,16} x n in {9,11,15,16} + null/dup/neg_eid
    // + dedicated tile=0 vs tile=1 distinct-weight full-4-row non-zero m_sub=4 anti-clobber case.
    std::vector<CaseSpec> full_cases = {
        {"c01_tile01_m4_n16",   16, {4, 8, 16, 3, 7, 13, 5, 2, 1}, -1, false, 3.0f,  2.5f, 0.9f,  1.1f,  0.85f, 101u},
        {"c02_n9_tail1_null",    9, {1, 2, 3, 4, 5, 7, 9},          2, false, 2.75f, 2.0f, 0.85f, 1.05f, 0.95f, 202u},
        {"c03_n11_tail3_dup",   11, {3, 4, 7, 11},                 -1, true,  0.0f,  0.0f, 1.0f,  1.0f,  1.0f,  303u},
        {"c04_n15_tail3_mix",   15, {1, 2, 3, 4, 5, 7, 13, 15},     4, false, 3.25f, 1.75f,0.95f, 1.15f, 0.80f, 404u},
    };
    // Strictly m_sub in {1, 2, 4} cases (cnt % 4 != 3 and n % 4 != 3) for orthogonal baseline / mutant gating.
    std::vector<CaseSpec> m124_cases = {
        {"m124_n16_tile01",     16, {4, 8, 16, 5, 6, 9, 2, 1},     -1, false, 3.0f,  2.5f, 0.9f,  1.1f,  0.85f, 501u},
        {"m124_n12_null_dup",   12, {1, 2, 4, 5, 8, 12},            2, true,  2.25f, 1.5f, 0.85f, 1.05f, 0.90f, 502u},
    };

    int dn1p_bar_savings = 0;
    if (mode == "gu") {
        for (const auto& tc : full_cases) {
            run_e2e_case<false, false>(tc, true, false, dn1p_bar_savings);
            run_e2e_case<false, true >(tc, true, false, dn1p_bar_savings);
            run_e2e_case<true,  false>(tc, true, false, dn1p_bar_savings);
            run_e2e_case<true,  true >(tc, true, false, dn1p_bar_savings);
        }
        std::printf("R4_X41_GU_OK\n");
        return 0;
    }
    if (mode == "dn1p_m124") {
        for (const auto& tc : m124_cases) {
            run_e2e_case<false, false>(tc, false, true, dn1p_bar_savings);
            run_e2e_case<true,  false>(tc, false, true, dn1p_bar_savings);
        }
        if (dn1p_bar_savings <= 0) throw std::runtime_error("R4_DN1P_NO_BARRIER_REDUCTION_OBSERVED");
        std::printf("R4_X41_DN1P_M124_OK bar_savings=%d\n", dn1p_bar_savings);
        return 0;
    }
    if (mode == "dn1p_full") {
        for (const auto& tc : full_cases) {
            run_e2e_case<false, false>(tc, false, true, dn1p_bar_savings);
            run_e2e_case<true,  false>(tc, false, true, dn1p_bar_savings);
        }
        if (dn1p_bar_savings <= 0) throw std::runtime_error("R4_DN1P_NO_BARRIER_REDUCTION_OBSERVED");
        std::printf("R4_X41_DN1P_FULL_OK bar_savings=%d\n", dn1p_bar_savings);
        return 0;
    }
    if (mode == "sh_imma1x") {
        run_sh_imma1x_suite();
        std::printf("R4_X41_SH_IMMA1X_OK\n");
        return 0;
    }
    throw std::runtime_error("UNKNOWN_ORACLE_MODE:" + mode);
}
'''


def _strip_dev_kw(fn_src: str) -> str:
    return re.sub(r"\b(?:__device__|__forceinline__|__restrict__)\b", "", fn_src)


def _rewrite_imma_kernel_for_128fiber(fn_src: str) -> str:
    """Rewrite native 128T IMMA kernels (USE_SMEM=false) for 128-fiber CPU execution without turning global `xp` into BPtr."""
    s = re.sub(r"__launch_bounds__\s*\([^)]*\)", "", fn_src)
    s = re.sub(r"\b(?:__global__|__device__|__forceinline__|__restrict__)\b", "", s)
    s = re.sub(r"^\s*#\s*pragma\s+unroll[^\n]*$", "", s, flags=re.M)
    s = re.sub(r"\b__shared__\s+uint32_t\s+sx\s*\[[^\]]+\]\s*;", "uint32_t sx[USE_SMEM ? 1024 : 1]{};", s)
    return s


def build_x41_oracle_cpp(u4_src: str) -> Tuple[Optional[str], str]:
    dev = strip_comments(preprocess_view(u4_src, MUSA_DEV_MACROS))
    helpers_raw = {
        "put": extract_function_def(dev, K_PACK_PUT, required=False),
        "get16": extract_function_def(dev, K_PACK_GET16, required=False),
        "get32": extract_function_def(dev, K_PACK_GET32, required=False),
    }
    missing_h = [k for k, v in helpers_raw.items() if not v]
    if missing_h:
        return None, f"ORACLE_MISSING_HELPERS:{missing_h}"

    kernels_raw = {
        "leg_gu": extract_function_def(dev, K_GU_SUBR2, required=False),
        "new_gu": extract_function_def(dev, K_GU_SUBR4, required=False),
        "leg_dn": extract_function_def(dev, K_DN_SUBR4, required=False),
        "new_dn": extract_function_def(dev, K_DN_SUBR4_1P, required=False),
        "sh_gu": extract_function_def(dev, K_SH_GU, required=False),
        "sh_dn": extract_function_def(dev, K_SH_DN_SOUTER, required=False),
    }
    missing_k = [k for k, v in kernels_raw.items() if not v]
    if missing_k:
        return None, f"ORACLE_MISSING_KERNELS:{missing_k}"

    gu_arg_map = {
        "d_slots_layer": "slots_layer.data()",
        "d_ids": "d_ids_g.as<int32_t>()",
        "x_u32": "x_u32_g.as<uint32_t>()",
        "x_scales": "x_sc_g.as<float>()",
        "x_sums": "x_su_g.as<uint32_t>()",
        "h_buf": "h_got_g.as<float>()",
        "gate_off": "gate_off",
        "up_off": "up_off",
        "gu_scales_off": "gu_sc_off",
        "gu_wsums_off": "gu_su_off",
        "n": "n",
        "rr": "rr",
        "clamp_limit": "tc.clamp_lim",
        "sh_gate_base": "sh_g",
        "sh_g_sc_off": "gu_sc_off",
        "sh_g_su_off": "gu_su_off",
        "sh_up_base": "sh_u",
        "sh_u_sc_off": "gu_sc_off",
        "sh_u_su_off": "gu_su_off",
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
        "d_ids": "d_ids_g.as<int32_t>()",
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
        "sh_out": "sh_d_got_g.as<float>()",
        "sh_d_scale": "tc.sh_ds",
        "h_u32_preq": "h_u32_g.as<uint32_t>()",
        "h_sc_preq": "h_sc_g.as<float>()",
        "h_su_preq": "h_su_g.as<uint32_t>()",
    }
    dn_arg_map_ref = dict(dn_arg_map)
    dn_arg_map_ref["d_buf"] = "d_ref_g.as<float>()"
    dn_arg_map_ref["sh_out"] = "sh_d_ref_g.as<float>()"

    try:
        leg_gu_call = build_kernel_call(
            kernels_raw["leg_gu"], K_GU_SUBR2,
            {"HAS_SHARED": "HAS_SHARED", "SPLIT_PROJ": "true", "PREFETCH_W": "PREFETCH_W"},
            gu_arg_map_ref, "leg_gu",
        )
        new_gu_call = build_kernel_call(
            kernels_raw["new_gu"], K_GU_SUBR4,
            {"HAS_SHARED": "HAS_SHARED", "PREFETCH_W": "PREFETCH_W"},
            gu_arg_map, "new_gu",
        )
        leg_dn_call = build_kernel_call(
            kernels_raw["leg_dn"], K_DN_SUBR4,
            {"HAS_SHARED": "HAS_SHARED"},
            dn_arg_map_ref, "leg_dn",
        )
        new_dn_call = build_kernel_call(
            kernels_raw["new_dn"], K_DN_SUBR4_1P,
            {"HAS_SHARED": "HAS_SHARED"},
            dn_arg_map, "new_dn",
        )
    except KeyError as exc:
        return None, f"ORACLE_SIGNATURE_MISMATCH:{exc}"

    helpers = "\n".join(_strip_dev_kw(helpers_raw[k]) for k in ("put", "get16", "get32"))
    parts: List[str] = [build_x41_poisoned_prelude(), EXEC_3SCHED_SRC, helpers]
    aid = 0
    for key in ("leg_gu", "new_gu", "leg_dn", "new_dn"):
        rw, aid = rewrite_for_x41_oracle(kernels_raw[key], aid)
        parts.append(rw)
    parts.append(_rewrite_imma_kernel_for_128fiber(kernels_raw["sh_gu"]))
    parts.append(_rewrite_imma_kernel_for_128fiber(kernels_raw["sh_dn"]))

    drv = (
        ORACLE_DRIVER_SRC
        .replace("@@LEG_GU_CALL@@", leg_gu_call)
        .replace("@@NEW_GU_CALL@@", new_gu_call)
        .replace("@@LEG_DN_CALL@@", leg_dn_call)
        .replace("@@NEW_DN_CALL@@", new_dn_call)
    )
    parts.append(drv)
    return "\n".join(parts), "OK"


def _compile_oracle_ubsan(cpp_src: str, tag: str) -> Tuple[Optional[pathlib.Path], str]:
    digest = hashlib.sha256(cpp_src.encode("utf-8")).hexdigest()[:16]
    src = BUILD_CACHE / f"{tag}_{digest}.cpp"
    exe = BUILD_CACHE / f"{tag}_{digest}.ubsan.exe"
    if not exe.exists():
        src.write_text(cpp_src, encoding="utf-8")
        c = subprocess.run(
            ["g++", "-std=c++20", "-O2", "-fsanitize=undefined", "-fno-sanitize-recover=all",
             "-Wno-unused-function", "-Wno-unused-parameter", str(src), "-o", str(exe)],
            text=True, capture_output=True,
        )
        if c.returncode != 0:
            return None, f"ORACLE_COMPILE_FAIL:\n{c.stderr[:1400]}"
    return exe, "OK"


_ORACLE_OK_MARKERS = {
    "gu": "R4_X41_GU_OK",
    "dn1p_m124": "R4_X41_DN1P_M124_OK",
    "dn1p_full": "R4_X41_DN1P_FULL_OK",
    "sh_imma1x": "R4_X41_SH_IMMA1X_OK",
}


def run_x41_oracle(u4_src: str, mode: str, tag: str = "x41_r3_oracle") -> Tuple[bool, str]:
    cpp, msg = build_x41_oracle_cpp(u4_src)
    if cpp is None:
        return False, msg
    exe, cmsg = _compile_oracle_ubsan(cpp, tag)
    if exe is None:
        return False, cmsg
    res = subprocess.run([str(exe), mode], text=True, capture_output=True, timeout=180)
    marker = _ORACLE_OK_MARKERS[mode]
    if res.returncode != 0 or marker not in res.stdout:
        return False, f"ORACLE_FAIL(mode={mode}) rc={res.returncode} out={res.stdout[-400:]} err={res.stderr[-1500:]}"
    return True, f"rc=0 out={res.stdout.strip()!r}"


# ============================================================================
# R5 Host Dispatch CCT Harness (real extracted imma_try_launch_moe_dedup_subr4_r16)
# ============================================================================
def _split_paren_args(s: str) -> List[str]:
    """Split comma-separated C++ expressions tracking ()[]{} only (never misreading >> or << as template brackets)."""
    parts: List[str] = []
    depth = 0
    cur: List[str] = []
    for ch in s:
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth -= 1
        if ch == "," and depth == 0:
            parts.append("".join(cur))
            cur = []
        else:
            cur.append(ch)
    if "".join(cur).strip():
        parts.append("".join(cur))
    return parts


def _rewrite_cuda_launches_to_recorder(fn_src: str) -> str:
    """Rewrite CUDA `kern<T...><<<grid, block, shmem, st>>>(args...)` to `rec_kern<T...>(grid, block, st, args...)`."""
    out: List[str] = []
    pos = 0
    pat = re.compile(r"([A-Za-z_]\w*(?:\s*<[^<>]+>)?)\s*<<<")
    while True:
        m = pat.search(fn_src, pos)
        if not m:
            out.append(fn_src[pos:])
            break
        out.append(fn_src[pos : m.start()])
        callee = m.group(1).strip()
        cfg_start = m.end()
        cfg_end = fn_src.find(">>>", cfg_start)
        assert cfg_end > cfg_start, f"Unterminated <<< near {callee}"
        cfg = fn_src[cfg_start:cfg_end].strip()
        lp = fn_src.find("(", cfg_end + 3)
        assert lp >= 0
        rp = find_matching_delim(fn_src, lp, "(", ")")
        args = fn_src[lp + 1 : rp].strip()
        lt = callee.find("<")
        if lt >= 0:
            kbase = callee[:lt].strip()
            ktargs = callee[lt:].strip()
        else:
            kbase = callee
            ktargs = ""
        cfg_parts = _split_paren_args(cfg)
        grid_e = cfg_parts[0].strip()
        block_e = cfg_parts[1].strip() if len(cfg_parts) > 1 else "1"
        st_e = cfg_parts[3].strip() if len(cfg_parts) > 3 else "nullptr"
        out.append(f"rec_{kbase}{ktargs}(to_dim3({grid_e}), to_dim3({block_e}), {st_e}, {args})")
        pos = rp + 1
    return "".join(out)


HOST_CCT_HARNESS = r'''
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

struct dim3 {
    unsigned x, y, z;
    dim3(unsigned x_ = 1, unsigned y_ = 1, unsigned z_ = 1) : x(x_), y(y_), z(z_) {}
};
static inline dim3 to_dim3(unsigned x) { return dim3(x, 1, 1); }
static inline dim3 to_dim3(int x) { return dim3(unsigned(x), 1, 1); }
static inline dim3 to_dim3(dim3 d) { return d; }

struct uint4 { uint32_t x, y, z, w; };
using cudaStream_t = void*;
enum cudaError_t { cudaSuccess = 0, cudaErrorInvalidValue = 1 };

static inline size_t imma_align16(size_t n) noexcept { return (n + 15u) & ~size_t(15u); }

struct ImmaCompactX {
    const uint32_t* x_u32 = nullptr;
    const float* x_scales = nullptr;
    const uint32_t* x_sums = nullptr;
    int n_in = 0;
    int rows = 0;
};
struct ImmaU4DenseMeta {
    const void* base = nullptr;
    int n_in = 0, n_out = 0;
    size_t scales_off = 0, wsums_off = 0;
};
struct ImmaU4ExpertLayer {
    int n_embd = 2048, n_ff = 512, n_expert = 256;
    size_t gate_off = 0x100, up_off = 0x200, down_off = 0x300;
    size_t gu_scales_off = 0x40, gu_wsums_off = 0x80;
    size_t d_scales_off = 0x50, d_wsums_off = 0x90;
};
struct ImmaU4InlineRoute {
    const float* rl = nullptr;
    int n_expert = 256;
    int32_t* d_ids = nullptr;
    float* d_wts = nullptr;
};
struct ImmaU4SharedAppend {
    const ImmaU4DenseMeta* w_gate = nullptr;
    const ImmaU4DenseMeta* w_up = nullptr;
    const ImmaU4DenseMeta* w_down = nullptr;
    float* sh_h_buf = nullptr;
    float* sh_out = nullptr;
    float clamp_limit = 0.0f, gate_scale = 1.0f, up_scale = 1.0f, down_scale = 1.0f;
};

// Controllable stubs
static bool g_subr4_on = true;
static unsigned g_layout = 3u;
static bool g_down_preq = true;
static bool g_gu_prefetch = true;
static bool g_scratch_ok = true;
static bool g_dev_ok = true;
alignas(64) static uint8_t g_preq_buf[131072];

static inline bool imma_musa_moe_r16_subr4_enabled() noexcept { return g_subr4_on; }
static inline unsigned imma_musa_moe_subr2_layout() noexcept { return g_layout; }
static inline bool imma_musa_moe_down_prequant_enabled() noexcept { return g_down_preq; }
static inline bool imma_musa_moe_gu_r16_prefetch_enabled() noexcept { return g_gu_prefetch; }
static inline cudaError_t cudaGetDevice(int* dev) { *dev = 0; return g_dev_ok ? cudaSuccess : cudaErrorInvalidValue; }
static inline uint8_t* imma_moe_h_preq_scratch(int, cudaStream_t) { return g_scratch_ok ? g_preq_buf : nullptr; }

struct LaunchRec {
    std::string kind;
    unsigned gx = 0, gy = 0, bx = 0;
    int t_a = 0, t_b = 0;
    int p_rr = 0, p_n = 0, p_nin = 0, p_nout = 0;
    uintptr_t ptr_u32 = 0, ptr_sc = 0, ptr_su = 0, ptr_out = 0;
    float scale = 0.0f;
};
static std::vector<LaunchRec> g_log;

static void rec_imma_u4_route_top8_batch_kernel(
    dim3 g, dim3 b, cudaStream_t,
    const float*, int, int32_t*, float*) {
    LaunchRec r; r.kind = "route"; r.gx = g.x; r.gy = g.y; r.bx = b.x;
    g_log.push_back(r);
}

template <bool USE_SMEM, int N8>
static void rec_imma_u4_shared_gate_up_swiglu_kernel(
    dim3 g, dim3 b, cudaStream_t,
    const uint4*, const float*, const uint32_t*,
    const uint4*, const float*, const uint32_t*,
    const uint32_t* x_u32, const float* x_sc, const uint32_t* x_su,
    float* h_buf, int n_in, int n_ff, int rows, float, float, float) {
    LaunchRec r;
    r.kind = "sh_gu_imma1x";
    r.gx = g.x; r.gy = g.y; r.bx = b.x;
    r.t_a = USE_SMEM ? 1 : 0; r.t_b = N8;
    r.p_nin = n_in; r.p_nout = n_ff; r.p_n = rows;
    r.ptr_u32 = reinterpret_cast<uintptr_t>(x_u32);
    r.ptr_sc = reinterpret_cast<uintptr_t>(x_sc);
    r.ptr_su = reinterpret_cast<uintptr_t>(x_su);
    r.ptr_out = reinterpret_cast<uintptr_t>(h_buf);
    g_log.push_back(r);
}

template <bool HAS_SHARED, bool PREFETCH_W>
static void rec_imma_u4_moe_decode_gu_sk2_dedup_subr4_r16_256_kernel(
    dim3 g, dim3 b, cudaStream_t,
    const void* const*, const int32_t*,
    const uint32_t*, const float*, const uint32_t*, float*,
    size_t, size_t, size_t, size_t, int n, int rr, float,
    const uint8_t*, size_t, size_t, const uint8_t*, size_t, size_t,
    float*, float, float, float) {
    LaunchRec r;
    r.kind = "gu_subr4";
    r.gx = g.x; r.gy = g.y; r.bx = b.x;
    r.t_a = HAS_SHARED ? 1 : 0; r.t_b = PREFETCH_W ? 1 : 0;
    r.p_n = n; r.p_rr = rr;
    g_log.push_back(r);
}

static void rec_imma_u4_quant_h512_batch_kernel(
    dim3 g, dim3 b, cudaStream_t,
    const float*, const float*, int rr, int n_sh,
    uint32_t* out_u32, float* out_sc, uint32_t* out_su) {
    LaunchRec r;
    r.kind = "quant_h512";
    r.gx = g.x; r.gy = g.y; r.bx = b.x;
    r.p_rr = rr; r.p_n = n_sh;
    r.ptr_u32 = reinterpret_cast<uintptr_t>(out_u32);
    r.ptr_sc = reinterpret_cast<uintptr_t>(out_sc);
    r.ptr_su = reinterpret_cast<uintptr_t>(out_su);
    g_log.push_back(r);
}

template <int N8, bool FIXED_FULL>
static void rec_imma_u4_c64_souter_decode_n8_kernel(
    dim3 g, dim3 b, cudaStream_t,
    const uint4*, const float*, const uint32_t*,
    const uint32_t* x_u32, const float* x_sc, const uint32_t* x_su,
    float* y, int n_in, int logical_n_out, int rows, float out_scale) {
    LaunchRec r;
    r.kind = "sh_dn_imma1x";
    r.gx = g.x; r.gy = g.y; r.bx = b.x;
    r.t_a = N8; r.t_b = FIXED_FULL ? 1 : 0;
    r.p_nin = n_in; r.p_nout = logical_n_out; r.p_n = rows;
    r.ptr_u32 = reinterpret_cast<uintptr_t>(x_u32);
    r.ptr_sc = reinterpret_cast<uintptr_t>(x_sc);
    r.ptr_su = reinterpret_cast<uintptr_t>(x_su);
    r.ptr_out = reinterpret_cast<uintptr_t>(y);
    r.scale = out_scale;
    g_log.push_back(r);
}

template <bool HAS_SHARED>
static void rec_imma_u4_moe_decode_down_fw256_dedup_subr4_r16_preq_kernel(
    dim3 g, dim3 b, cudaStream_t,
    const void* const*, const int32_t*, float*,
    size_t, size_t, size_t, int n_embd, int n, int rr,
    const uint8_t*, size_t, size_t, float*, float,
    const uint32_t*, const float*, const uint32_t*) {
    LaunchRec r;
    r.kind = "dn_subr4_leg";
    r.gx = g.x; r.gy = g.y; r.bx = b.x;
    r.t_a = HAS_SHARED ? 1 : 0;
    r.p_nout = n_embd; r.p_n = n; r.p_rr = rr;
    g_log.push_back(r);
}

template <bool HAS_SHARED>
static void rec_imma_u4_moe_decode_down_fw256_dedup_subr4_1p_r16_preq_kernel(
    dim3 g, dim3 b, cudaStream_t,
    const void* const*, const int32_t*, float*,
    size_t, size_t, size_t, int n_embd, int n, int rr,
    const uint8_t*, size_t, size_t, float*, float,
    const uint32_t*, const float*, const uint32_t*) {
    LaunchRec r;
    r.kind = "dn_subr4_1p";
    r.gx = g.x; r.gy = g.y; r.bx = b.x;
    r.t_a = HAS_SHARED ? 1 : 0;
    r.p_nout = n_embd; r.p_n = n; r.p_rr = rr;
    g_log.push_back(r);
}

@@ENV_FNS@@
@@TRY_FN@@

static void fail(const std::string& msg) {
    std::fprintf(stderr, "HOST_CCT_FAIL: %s\n", msg.c_str());
    std::exit(1);
}

int main() {
    const bool env_dn1p = imma_musa_moe_r16_subr4_dn1p_enabled();
    const bool env_sh1x = imma_musa_moe_r16_sh_imma1x_enabled();

    alignas(64) uint8_t x_storage[4096];
    alignas(64) uint8_t w_storage[4096];
    float x_sc[16]{};
    uint32_t x_su[16]{};
    int32_t ids[128]{};
    float rl[256]{}, d_wts[128]{}, h_buf[16]{}, d_buf[16]{}, sh_h[16]{}, sh_out[16]{};
    const void* slots[4] = {w_storage, w_storage, w_storage, w_storage};

    ImmaU4DenseMeta w_down{};
    w_down.base = w_storage; w_down.n_in = 512; w_down.n_out = 2048;
    w_down.scales_off = 0x100; w_down.wsums_off = 0x200;

    ImmaU4SharedAppend sh_app{};
    sh_app.w_down = &w_down;
    sh_app.sh_h_buf = sh_h;
    sh_app.sh_out = sh_out;
    sh_app.down_scale = 0.75f;

    ImmaU4InlineRoute inl_rt{rl, 256, ids, d_wts};

    struct DispatchRow {
        const char* name;
        int n;
        bool run_sh_gu;
        bool append_sh;
        int x_align_off; // 0 or 4
        bool prefetch_w;
        bool inline_rt;
    };
    const DispatchRow rows[] = {
        {"n16_sh11_al0_pf1_rt1", 16, true,  true,  0, true,  true },
        {"n15_sh11_al0_pf0_rt0", 15, true,  true,  0, false, false},
        {"n09_sh11_al0_pf1_rt0",  9, true,  true,  0, true,  false},
        {"n16_sh11_al4_pf1_rt0", 16, true,  true,  4, true,  false},
        {"n15_sh11_al4_pf0_rt1", 15, true,  true,  4, false, true },
        {"n16_sh01_al0_pf1_rt0", 16, false, true,  0, true,  false},
        {"n16_sh10_al0_pf0_rt0", 16, true,  false, 0, false, false},
        {"n09_sh00_al0_pf1_rt1",  9, false, false, 0, true,  true },
    };

    for (const auto& tc : rows) {
        g_subr4_on = true; g_layout = 3u; g_down_preq = true;
        g_gu_prefetch = tc.prefetch_w; g_scratch_ok = true; g_dev_ok = true;
        g_log.clear();

        ImmaU4ExpertLayer info{};
        ImmaCompactX cx{};
        cx.x_u32 = reinterpret_cast<const uint32_t*>(x_storage + tc.x_align_off);
        cx.x_scales = x_sc; cx.x_sums = x_su; cx.n_in = 2048; cx.rows = tc.n;
        const int rr = tc.n * 8;

        bool ok = imma_try_launch_moe_dedup_subr4_r16(
            slots, info, cx, ids, tc.inline_rt ? &inl_rt : nullptr, tc.inline_rt,
            tc.append_sh ? &sh_app : nullptr, tc.append_sh, tc.run_sh_gu,
            h_buf, d_buf, tc.n, rr, 3.0f,
            w_storage, 0x40, 0x80, w_storage + 0x400, 0x40, 0x80,
            sh_h, 2.5f, 0.9f, 1.1f, nullptr);
        if (!ok) fail(std::string(tc.name) + ": expected true");

        const bool exp_imma1x = env_sh1x && tc.run_sh_gu && tc.append_sh && (tc.x_align_off == 0);
        const int sh_slots = (tc.n + 3) >> 2;
        const bool exp_fused_gu = tc.run_sh_gu && !exp_imma1x;
        const bool exp_fused_dn = tc.append_sh && !exp_imma1x;
        const unsigned exp_y_gu = unsigned(exp_fused_gu ? (rr + sh_slots) : rr);
        const unsigned exp_y_dn = unsigned(exp_fused_dn ? (rr + sh_slots) : rr);
        const std::string exp_dn_kind = env_dn1p ? "dn_subr4_1p" : "dn_subr4_leg";

        std::vector<std::string> exp_seq;
        if (tc.inline_rt) exp_seq.push_back("route");
        if (exp_imma1x) exp_seq.push_back("sh_gu_imma1x");
        exp_seq.push_back("gu_subr4");
        exp_seq.push_back("quant_h512");
        if (exp_imma1x) exp_seq.push_back("sh_dn_imma1x");
        exp_seq.push_back(exp_dn_kind);

        if (g_log.size() != exp_seq.size()) {
            std::ostringstream os;
            os << tc.name << " launch count got=" << g_log.size() << " exp=" << exp_seq.size();
            fail(os.str());
        }
        size_t idx = 0;
        if (tc.inline_rt) {
            if (g_log[idx].kind != "route" || g_log[idx].gx != unsigned(tc.n) || g_log[idx].bx != 256u)
                fail(std::string(tc.name) + ": bad route launch");
            ++idx;
        }
        if (exp_imma1x) {
            const auto& r = g_log[idx++];
            if (r.kind != "sh_gu_imma1x" || r.t_a != 0 || r.t_b != 2 || r.gx != 32u || r.bx != 128u ||
                r.p_nin != 2048 || r.p_nout != 512 || r.p_n != tc.n ||
                r.ptr_u32 != reinterpret_cast<uintptr_t>(cx.x_u32) ||
                r.ptr_out != reinterpret_cast<uintptr_t>(sh_h))
                fail(std::string(tc.name) + ": bad sh_gu_imma1x launch");
        }
        {
            const auto& r = g_log[idx++];
            if (r.kind != "gu_subr4" || r.gx != 16u || r.gy != exp_y_gu || r.bx != 256u ||
                r.t_a != (exp_fused_gu ? 1 : 0) || r.t_b != (tc.prefetch_w ? 1 : 0))
                fail(std::string(tc.name) + ": bad gu_subr4 launch");
        }
        const LaunchRec& qrec = g_log[idx++];
        {
            const int exp_tot = rr + (tc.append_sh ? tc.n : 0);
            if (qrec.kind != "quant_h512" || qrec.gx != unsigned(exp_tot) || qrec.bx != 128u ||
                qrec.p_rr != rr || qrec.p_n != (tc.append_sh ? tc.n : 0))
                fail(std::string(tc.name) + ": bad quant_h512 launch");
        }
        if (exp_imma1x) {
            const auto& r = g_log[idx++];
            const uintptr_t exp_u32 = qrec.ptr_u32 + size_t(rr) * 128u * sizeof(uint32_t);
            const uintptr_t exp_sc  = qrec.ptr_sc  + size_t(rr) * sizeof(float);
            const uintptr_t exp_su  = qrec.ptr_su  + size_t(rr) * sizeof(uint32_t);
            const int exp_fixed_full = (tc.n == 16) ? 1 : 0;
            if (r.kind != "sh_dn_imma1x" || r.t_a != 2 || r.t_b != exp_fixed_full ||
                r.gx != unsigned(info.n_embd >> 4) || r.bx != 128u ||
                r.p_nin != 512 || r.p_nout != 2048 || r.p_n != tc.n ||
                r.ptr_u32 != exp_u32 || r.ptr_sc != exp_sc || r.ptr_su != exp_su ||
                r.ptr_out != reinterpret_cast<uintptr_t>(sh_out) || r.scale != 0.75f)
                fail(std::string(tc.name) + ": bad sh_dn_imma1x launch or rr offset");
        }
        {
            const auto& r = g_log[idx++];
            if (r.kind != exp_dn_kind || r.gx != unsigned(info.n_embd / 128) || r.gy != exp_y_dn ||
                r.bx != 256u || r.t_a != (exp_fused_dn ? 1 : 0))
                fail(std::string(tc.name) + ": bad down launch");
        }
    }

    // Fail-closed rejection table (must return false and emit 0 launches)
    auto check_reject = [&](const char* label, ImmaU4ExpertLayer info, int n, int rr,
                            bool append_sh, const ImmaU4SharedAppend* sh_ptr,
                            bool subr4_on, unsigned layout, bool preq, bool scratch_ok) {
        g_subr4_on = subr4_on; g_layout = layout; g_down_preq = preq; g_scratch_ok = scratch_ok;
        g_log.clear();
        ImmaCompactX cx{reinterpret_cast<const uint32_t*>(x_storage), x_sc, x_su, 2048, n};
        bool ok = imma_try_launch_moe_dedup_subr4_r16(
            slots, info, cx, ids, nullptr, false, sh_ptr, append_sh, append_sh,
            h_buf, d_buf, n, rr, 3.0f, w_storage, 0x40, 0x80, w_storage + 0x400, 0x40, 0x80,
            sh_h, 2.5f, 0.9f, 1.1f, nullptr);
        if (ok || !g_log.empty()) fail(std::string("REJECT_FAILED:") + label);
    };
    ImmaU4ExpertLayer base_info{};
    check_reject("subr4_off", base_info, 16, 128, true, &sh_app, false, 3u, true, true);
    check_reject("layout_2",  base_info, 16, 128, true, &sh_app, true,  2u, true, true);
    check_reject("preq_off",  base_info, 16, 128, true, &sh_app, true,  3u, false, true);
    check_reject("n_8",       base_info,  8,  64, true, &sh_app, true,  3u, true, true);
    check_reject("n_17",      base_info, 17, 136, true, &sh_app, true,  3u, true, true);
    check_reject("rr_bad",    base_info, 16, 120, true, &sh_app, true,  3u, true, true);
    check_reject("sh_null",   base_info, 16, 128, true, nullptr, true,  3u, true, true);
    check_reject("scratch0",  base_info, 16, 128, true, &sh_app, true,  3u, true, false);
    { ImmaU4ExpertLayer b = base_info; b.n_ff = 256;   check_reject("nff_256",   b, 16, 128, true, &sh_app, true, 3u, true, true); }
    { ImmaU4ExpertLayer b = base_info; b.n_embd = 192; check_reject("nembd_192", b, 16, 128, true, &sh_app, true, 3u, true, true); }

    std::printf("HOST_CCT_OK dn1p=%d sh1x=%d\n", env_dn1p ? 1 : 0, env_sh1x ? 1 : 0);
    return 0;
}
'''


def run_host_dispatch_cct(u4_src: str, tag: str = "x41_host_cct") -> Tuple[bool, str]:
    dev = strip_comments(preprocess_view(u4_src, MUSA_DEV_MACROS))
    host = strip_comments(preprocess_view(u4_src, MUSA_HOST_MACROS))
    fn_dn1p = extract_function_def(host, K_ENV_DN1P_FN, required=False) or extract_function_def(dev, K_ENV_DN1P_FN, required=False)
    fn_sh1x = extract_function_def(host, K_ENV_SH1X_FN, required=False) or extract_function_def(dev, K_ENV_SH1X_FN, required=False)
    try_fn = extract_function_def(host, K_TRY_SUBR4, required=False) or extract_function_def(dev, K_TRY_SUBR4, required=False)
    if not fn_dn1p or not fn_sh1x or not try_fn:
        return False, "HOST_CCT_MISSING_FNS"

    rw_try = _rewrite_cuda_launches_to_recorder(try_fn)
    cpp = (
        HOST_CCT_HARNESS
        .replace("@@ENV_FNS@@", fn_dn1p + "\n" + fn_sh1x)
        .replace("@@TRY_FN@@", rw_try)
    )
    digest = hashlib.sha256(cpp.encode("utf-8")).hexdigest()[:16]
    src = BUILD_CACHE / f"{tag}_{digest}.cpp"
    exe = BUILD_CACHE / f"{tag}_{digest}.ubsan.exe"
    if not exe.exists():
        src.write_text(cpp, encoding="utf-8")
        c = subprocess.run(
            ["g++", "-std=c++20", "-O1", "-fsanitize=undefined", "-fno-sanitize-recover=all",
             "-Wno-unused-function", "-Wno-unused-parameter", str(src), "-o", str(exe)],
            text=True, capture_output=True,
        )
        if c.returncode != 0:
            return False, f"HOST_CCT_COMPILE_FAIL:\n{c.stderr[:1200]}"

    for dn1p_v in ("0", "1"):
        for sh1x_v in ("0", "1"):
            env = dict(os.environ)
            env[ENV_DN1P] = dn1p_v
            env[ENV_SH1X] = sh1x_v
            res = subprocess.run([str(exe)], env=env, text=True, capture_output=True, timeout=20)
            exp = f"HOST_CCT_OK dn1p={dn1p_v} sh1x={sh1x_v}"
            if res.returncode != 0 or exp not in res.stdout:
                return False, f"HOST_CCT_RUN_FAIL(dn1p={dn1p_v},sh1x={sh1x_v}): rc={res.returncode} out={res.stdout!r} err={res.stderr[:600]!r}"
    return True, "HOST_CCT_ALL_4_ENV_MODES_OK"


# ============================================================================
# R6 Single-Fault Static + Dynamic Mutation Kill Matrices
# ============================================================================
def _replace_in_fn(src: str, fn_name: str, tr: Callable[[str], str], label: str) -> str:
    fn = extract_function_def(src, fn_name, required=False)
    if fn is None:
        raise AssertionError(f"{label}: function {fn_name} not found")
    mut = tr(fn)
    if mut == fn:
        raise AssertionError(f"{label}: no-op transform in {fn_name}")
    return src.replace(fn, mut, 1)


def _mut_gu_slow(src: str, tr: Callable[[str], str], label: str) -> str:
    def _fn(gu: str) -> str:
        _, _, slow, _ = _extract_fast_slow_branches(gu)
        if slow is None:
            raise AssertionError(f"{label}: slow branch missing")
        ms = tr(slow)
        if ms == slow:
            raise AssertionError(f"{label}: slow transform no-op")
        return gu.replace(slow, ms, 1)
    return _replace_in_fn(src, K_GU_SUBR4, _fn, label)


def _mut_gu_fast(src: str, tr: Callable[[str], str], label: str) -> str:
    def _fn(gu: str) -> str:
        _, fast, _, _ = _extract_fast_slow_branches(gu)
        if fast is None:
            raise AssertionError(f"{label}: fast branch missing")
        mf = tr(fast)
        if mf == fast:
            raise AssertionError(f"{label}: fast transform no-op")
        return gu.replace(fast, mf, 1)
    return _replace_in_fn(src, K_GU_SUBR4, _fn, label)


def _mut_dn1p_alias_sred(src: str) -> str:
    """Move standalone `__shared__ U4Red128Smem s_red;` INSIDE `sh_u` union so tile=0 s_red clobbers sh_u.sh!"""
    def _fn(dn: str) -> str:
        if "__shared__ U4Red128Smem s_red;" not in dn:
            raise AssertionError("standalone s_red missing")
        d1 = dn.replace("__shared__ U4Red128Smem s_red;", "", 1)
        m = re.search(r"__shared__\s+union\s*\{", d1)
        if not m:
            raise AssertionError("sh_u union missing")
        d2 = d1[: m.end()] + "\n        U4Red128Smem s_red;" + d1[m.end() :]
        d3 = re.sub(r"\bs_red\b(?!\s*;)", "sh_u.s_red", d2)
        # Restore the field name inside union declaration (first occurrence became `U4Red128Smem s_red;`)
        return d3
    return _replace_in_fn(src, K_DN_SUBR4_1P, _fn, "DM01_DN1P_SRED_UNION_ALIAS")


def _mut_dn1p_drop_msub34_barrier(src: str) -> str:
    """Remove the __syncthreads() at the end of the m_sub in {3,4} pre-tile h_u32_preq load block."""
    def _fn(dn: str) -> str:
        m_tile = re.search(r"for\s*\(\s*int\s+tile\s*=\s*0\s*;\s*tile\s*<\s*2\s*;\s*\+\+tile\s*\)", dn)
        if not m_tile:
            raise AssertionError("tile loop missing")
        before = dn[: m_tile.start()]
        idx = before.rfind("__syncthreads();")
        if idx < 0:
            raise AssertionError("pre-tile __syncthreads missing")
        return before[:idx] + "/* MUTANT_DROPPED_SYNC */" + before[idx + len("__syncthreads();") :] + dn[m_tile.start() :]
    return _replace_in_fn(src, K_DN_SUBR4_1P, _fn, "DM02_DN1P_DROP_PRE_TILE_BARRIER")


def _mut_dn1p_drop_inter_chunk_barrier(src: str) -> str:
    def _fn(dn: str) -> str:
        pat = re.compile(r"if\s*\(\s*off\s*\+\s*kSubR\s*<\s*cnt_cur\s*\)\s*__syncthreads\s*\(\s*\)\s*;")
        if not pat.search(dn):
            raise AssertionError("inter-chunk WAR barrier missing")
        return pat.sub("/* MUTANT_DROPPED_INTER_CHUNK_WAR */", dn, count=1)
    return _replace_in_fn(src, K_DN_SUBR4_1P, _fn, "DM03_DN1P_DROP_INTER_CHUNK_WAR")


def _mut_dn1p_skip_msub3_lane3_fill(src: str) -> str:
    """In m_sub==3, leave sh_u.sh[3*128+c] uninitialized while dp_u4_r4 still reads row 3 -> SMEM_UNINIT_READ!"""
    def _fn(dn: str) -> str:
        m_tile = re.search(r"for\s*\(\s*int\s+tile\s*=\s*0\s*;\s*tile\s*<\s*2\s*;\s*\+\+tile\s*\)", dn)
        if not m_tile:
            raise AssertionError("tile loop missing")
        head = dn[: m_tile.start()]
        # Case 1: explicit `else { sh_u.sh[...] = 0u; }` or `else if (...) sh_u.sh[...] = ...;` tail zero-fill
        m_else = re.search(r"\belse\s*(?:if\s*\([^)]*\)\s*)?(\{[^}]*sh_u\.sh\s*\[[^\]]+\]\s*=[^}]*\}|sh_u\.sh\s*\[[^\]]+\]\s*=[^;]+;)", head, re.S)
        if m_else:
            return head[: m_else.start()] + "/* DM04_SKIP_ROW3 */" + head[m_else.end() :] + dn[m_tile.start() :]
        # Case 2: clamped row-2/3 load (e.g. `r23_safe = (r23 < m_sub) ? r23 : 0;`) -> guard last sh_u.sh write
        matches = list(re.finditer(r"sh_u\.sh\s*\[[^\]]+\]\s*=\s*[^;]+;", head))
        if not matches:
            raise AssertionError("sh_u.sh assignment missing before tile loop")
        last = matches[-1]
        guarded = f"if (((tid >> 7) + 2) < m_sub) {{ {last.group(0)} }}"
        return head[: last.start()] + guarded + head[last.end() :] + dn[m_tile.start() :]
    return _replace_in_fn(src, K_DN_SUBR4_1P, _fn, "DM04_DN1P_SKIP_MSUB3_LANE3_FILL")


@dataclass(frozen=True)
class StaticMutant:
    name: str
    expected_rule: str
    mutate: Callable[[str], str]


STATIC_MUTANTS: Tuple[StaticMutant, ...] = (
    StaticMutant(
        "SM01_GU_SLOW_KEEPS_G_NEXT",
        "R1_GU_SLOW_G_NEXT_FORBIDDEN",
        lambda s: _mut_gu_slow(s, lambda b: b.replace("uint4 g =", "uint4 g_next = make_uint4(0,0,0,0); uint4 g =", 1), "SM01"),
    ),
    StaticMutant(
        "SM02_GU_MULTI_R_ASM_MERGED",
        "R1_MULTI_R_ASM_FORBIDDEN",
        lambda s: _mut_gu_slow(s, lambda b: b.replace('asm volatile("" : "+R"(tid));', 'asm volatile("" : "+R"(pass), "+R"(tid));', 1), "SM02"),
    ),
    StaticMutant(
        "SM03_GU_SLOW_DROP_TID_LICM",
        "R1_GU_SLOW_LICM_MISSING",
        lambda s: _mut_gu_slow(s, lambda b: b.replace('asm volatile("" : "+R"(tid));', "/* dropped */", 1), "SM03"),
    ),
    StaticMutant(
        "SM04_GU_FAST_DROP_PREFETCH_W",
        "R1_GU_FAST_PREFETCH_MISSING",
        lambda s: _mut_gu_fast(s, lambda b: b.replace("if constexpr (PREFETCH_W)", "if constexpr (false)", 1), "SM04"),
    ),
    StaticMutant(
        "SM05_LEGACY_DN_SMEM_BLOAT",
        "R2_LEGACY_DN_SMEM_EXCEEDED",
        lambda s: _replace_in_fn(s, K_DN_SUBR4, lambda f: f.replace("{", "{\n    __shared__ float s_bloat[300];", 1), "SM05"),
    ),
    StaticMutant(
        "SM06_DN1P_SMEM_OVER_2752",
        "R2_DN1P_SMEM_EXCEEDED",
        lambda s: _replace_in_fn(s, K_DN_SUBR4_1P, lambda f: f.replace("{", "{\n    __shared__ float s_bloat[64];", 1), "SM06"),
    ),
    StaticMutant(
        "SM07_DN1P_REINTRODUCE_KP_RELOAD",
        "R2_DN1P_KP_RELOAD_FORBIDDEN",
        lambda s: _replace_in_fn(s, K_DN_SUBR4_1P, lambda f: f.replace("for (int tile = 0; tile < 2; ++tile) {", "for (int tile = 0; tile < 2; ++tile) {\n        for (int kp = 0; kp < 1; ++kp) {}", 1), "SM07"),
    ),
    StaticMutant(
        "SM08_DN1P_REINTRODUCE_EP_A",
        "R2_DN1P_EP_A_FORBIDDEN",
        lambda s: _replace_in_fn(s, K_DN_SUBR4_1P, lambda f: f.replace("int32_t ids[kMaxSlots];", "int32_t ids[kMaxSlots];\n        unsigned int ep_a[kSubR * 64];", 1), "SM08"),
    ),
    StaticMutant(
        "SM09_DN1P_SRED_INSIDE_SH_UNION",
        "R2_DN1P_SRED_ALIASED_IN_UNION",
        _mut_dn1p_alias_sred,
    ),
    StaticMutant(
        "SM10_SHARED_GU_DROP_SIGMOIDF_FAST",
        "R3_SHARED_GU_SIGMOIDF_FAST_MISSING",
        lambda s: _replace_in_fn(s, K_SH_GU, lambda f: f.replace("herd::musa_math::sigmoidf_fast(gv)", "(1.0f / (1.0f + expf(-gv)))", 1), "SM10"),
    ),
)


@dataclass(frozen=True)
class DynamicMutant:
    name: str
    gate: str  # "gu" | "dn1p_m124" | "dn1p_full" | "sh_imma1x" | "host" | "env"
    mutate: Callable[[str], str]


DYNAMIC_MUTANTS_CORE: Tuple[DynamicMutant, ...] = (
    DynamicMutant("DM01_DN1P_SRED_UNION_ALIAS", "dn1p_m124", _mut_dn1p_alias_sred),
    DynamicMutant("DM02_DN1P_DROP_PRE_TILE_BARRIER", "dn1p_m124", _mut_dn1p_drop_msub34_barrier),
    DynamicMutant("DM03_DN1P_DROP_INTER_CHUNK_WAR", "dn1p_m124", _mut_dn1p_drop_inter_chunk_barrier),
    DynamicMutant(
        "DM05_HOST_WRONG_SH_DOWN_RR_OFFSET",
        "host",
        lambda s: _replace_in_fn(
            s, K_TRY_SUBR4,
            lambda f: f.replace("size_t(rr) * 128u", "size_t(rr) * 64u"),
            "DM05",
        ),
    ),
    DynamicMutant(
        "DM06_HOST_SH_IMMA1X_IGNORE_ALIGN",
        "host",
        lambda s: _replace_in_fn(
            s, K_TRY_SUBR4,
            lambda f: re.sub(r"\(\s*reinterpret_cast\s*<\s*uintptr_t\s*>\s*\(\s*cx\.x_u32\s*\)\s*&\s*15[uU]?\s*\)\s*==\s*0[uU]?", "true", f, count=1),
            "DM06",
        ),
    ),
    DynamicMutant(
        "DM07_HOST_SH_IMMA1X_FIXED_FULL_FOR_N15",
        "host",
        lambda s: _replace_in_fn(
            s, K_TRY_SUBR4,
            lambda f: f.replace("if (n == 16)", "if (n >= 15)", 1),
            "DM07",
        ),
    ),
    DynamicMutant(
        "DM08_ENV_DN1P_DEFAULT_TRUE",
        "env",
        lambda s: _replace_in_fn(
            s, K_ENV_DN1P_FN,
            lambda f: re.sub(r"\breturn\s+false\s*;", "return true;", f, count=1),
            "DM08",
        ),
    ),
    DynamicMutant(
        "DM09_ENV_SH_IMMA1X_NO_ABORT",
        "env",
        lambda s: _replace_in_fn(
            s, K_ENV_SH1X_FN,
            lambda f: re.sub(r"\b(?:std::)?abort\s*\(\s*\)\s*;", "return false;", f, count=1),
            "DM09",
        ),
    ),
    DynamicMutant(
        "DM10_GU_SLOW_DROP_W_STEP",
        "gu",
        lambda s: _mut_gu_slow(s, lambda b: b.replace("wg_it += 256u;", "/* DM10_NO_STEP */", 1), "DM10"),
    ),
    DynamicMutant(
        "DM11_SH_GU_DROP_SIGMOIDF_FAST",
        "sh_imma1x",
        lambda s: _replace_in_fn(
            s, K_SH_GU,
            lambda f: f.replace("herd::musa_math::sigmoidf_fast(gv)", "(1.0f / (1.0f + expf_host_ref(-gv)))", 1),
            "DM11",
        ),
    ),
    DynamicMutant(
        "DM12_SH_DN_OOB_N15_READ",
        "sh_imma1x",
        lambda s: _replace_in_fn(
            s, K_SH_DN_SOUTER,
            lambda f: f.replace("if (xr < rows)", "if (true)", 1),
            "DM12",
        ),
    ),
)

DM04_MSUB3_MUTANT = DynamicMutant("DM04_DN1P_SKIP_MSUB3_LANE3_FILL", "dn1p_full", _mut_dn1p_skip_msub3_lane3_fill)


def _eval_dynamic_gate(src: str, gate: str, tag: str) -> Tuple[bool, str]:
    if gate in ("gu", "dn1p_m124", "dn1p_full", "sh_imma1x"):
        return run_x41_oracle(src, mode=gate, tag=tag)
    if gate == "host":
        return run_host_dispatch_cct(src, tag=tag)
    if gate == "env":
        errs = run_dual_env_cct(src)
        return (not errs), str(errs)
    raise AssertionError(f"unknown gate {gate}")


# ============================================================================
# Unittest Suite
# ============================================================================
class TestWaveX41U4Subr44C(unittest.TestCase):
    maxDiff = None

    @classmethod
    def setUpClass(cls) -> None:
        cls.raw_src = U4_SRC_PATH.read_text(encoding="utf-8")

    def test_r1_static_contract_and_legacy_locks(self) -> None:
        errs = audit_static(self.raw_src)
        if errs:
            self.fail(
                "Wave X41-C1 static contract audit failed:\n"
                + "\n".join(f"  [{rid}] {msg}" for rid, msg in errs)
            )

    def test_r2_dual_env_fail_closed_cct(self) -> None:
        errs = run_dual_env_cct(self.raw_src)
        if errs:
            self.fail(
                "Wave X41-C1 dual env fail-closed CCT failed:\n"
                + "\n".join(f"  [{rid}] {msg}" for rid, msg in errs)
            )

    def test_r3a_gu_subr4_4c_256fiber_0ulp_oracle(self) -> None:
        ok, msg = run_x41_oracle(self.raw_src, mode="gu", tag="x41_r3_base")
        self.assertTrue(ok, f"Wave X41-C1 GU 4-Cluster 256-fiber 0-ULP oracle failed: {msg}")

    def test_r3b_dn1p_msub_1_2_4_256fiber_0ulp_and_barrier_oracle(self) -> None:
        ok, msg = run_x41_oracle(self.raw_src, mode="dn1p_m124", tag="x41_r3_base")
        self.assertTrue(ok, f"Wave X41-C1 DN1P (m_sub in {{1,2,4}}) 256-fiber 0-ULP oracle failed: {msg}")

    def test_r3c_dn1p_full_msub3_tail_256fiber_0ulp_oracle(self) -> None:
        ok, msg = run_x41_oracle(self.raw_src, mode="dn1p_full", tag="x41_r3_base")
        self.assertTrue(ok, f"Wave X41-C1 DN1P full (incl. m_sub==3) 256-fiber 0-ULP oracle failed: {msg}")

    def test_r3d_sh_imma1x_128fiber_0ulp_and_mprotect_oracle(self) -> None:
        ok, msg = run_x41_oracle(self.raw_src, mode="sh_imma1x", tag="x41_r3_base")
        self.assertTrue(ok, f"Wave X41-C1 SH_IMMA1X 128-fiber 0-ULP + PROT_NONE oracle failed: {msg}")

    def test_r4_host_dispatch_cct(self) -> None:
        ok, msg = run_host_dispatch_cct(self.raw_src, tag="x41_r4_host")
        self.assertTrue(ok, f"Wave X41-C1 host dispatch CCT failed: {msg}")

    def test_r5_static_mutation_kill_matrix(self) -> None:
        base_errs = audit_static(self.raw_src)
        self.assertEqual([], base_errs, f"Baseline static audit must be green before mutant hunt: {base_errs}")
        survivors: List[str] = []
        for m in STATIC_MUTANTS:
            try:
                mut_src = m.mutate(self.raw_src)
            except AssertionError as exc:
                survivors.append(f"{m.name}: mutation setup failed: {exc}")
                continue
            errs = audit_static(mut_src)
            rids = {rid for rid, _ in errs}
            if m.expected_rule not in rids:
                survivors.append(f"{m.name}: expected {m.expected_rule}, got {sorted(rids)}")
        self.assertEqual([], survivors, "Surviving static mutants:\n" + "\n".join(survivors))

    def test_r6a_dynamic_mutation_kill_matrix_core_11(self) -> None:
        # Anti-false-kill guard: every gate used below MUST have a verified GREEN baseline first.
        checked_gates: Dict[str, bool] = {}
        survivors: List[str] = []
        for m in DYNAMIC_MUTANTS_CORE:
            if m.gate not in checked_gates:
                base_ok, base_msg = _eval_dynamic_gate(self.raw_src, m.gate, f"x41_base_{m.gate}")
                self.assertTrue(
                    base_ok,
                    f"Anti-false-kill guard: baseline gate={m.gate} must be GREEN before testing {m.name}: {base_msg}",
                )
                checked_gates[m.gate] = True
            try:
                mut_src = m.mutate(self.raw_src)
            except AssertionError as exc:
                survivors.append(f"{m.name}: mutation setup failed: {exc}")
                continue
            ok, msg = _eval_dynamic_gate(mut_src, m.gate, f"x41_mut_{m.name}")
            if ok:
                survivors.append(f"{m.name} (gate={m.gate}) survived! ({msg})")
        self.assertEqual([], survivors, "Surviving dynamic mutants:\n" + "\n".join(survivors))

    def test_r6b_dynamic_mutation_dm04_dn1p_msub3_gate(self) -> None:
        base_ok, base_msg = _eval_dynamic_gate(self.raw_src, "dn1p_full", "x41_base_dn1p_full")
        self.assertTrue(
            base_ok,
            f"Anti-false-kill guard: baseline dn1p_full must be GREEN before testing DM04 (currently catches real m_sub==3 bug): {base_msg}",
        )
        mut_src = DM04_MSUB3_MUTANT.mutate(self.raw_src)
        ok, msg = _eval_dynamic_gate(mut_src, "dn1p_full", "x41_mut_DM04")
        self.assertFalse(ok, f"DM04_DN1P_SKIP_MSUB3_LANE3_FILL survived! ({msg})")


if __name__ == "__main__":
    unittest.main(verbosity=2)
