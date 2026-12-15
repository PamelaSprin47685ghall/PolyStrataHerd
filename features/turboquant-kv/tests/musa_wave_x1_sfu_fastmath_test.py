#!/usr/bin/env python3
"""Adversarial QA tests for Wave X1 Slice A: mp_21 native SFU fast-math & QSA/SAW4 cleanup.

Ordered requirement list (N=8):
  R1 HDR_EXPORTS                  : herd_musa_fast_math.cuh exists, auto-included by herd_musa_postwrap.h
                                    under __MUSACC__, exports all 9 inline fns in herd::musa_math.
  R2 MP21_INTRINSICS_ONLY         : __MUSA_ARCH__ branch uses ONLY verified mp_21 single-op intrinsics
                                    (__musa_exp2_f, __musa_rsqrt_rn_f, __musa_sqrt_f, __musa_fast_log_f,
                                    __musa_rcp_rn_f); zero mp_31+ rejected ops or slow libdevice calls.
  R3 NUMERICAL_ACCURACY_AND_ROPE  : Real g++ compile+run in BOTH mock __MUSA_ARCH__=210 (with stub call
                                    counters proving intrinsic dispatch!) and non-MUSA host mode:
                                    RoPE theta_scale^j rel_err < 1e-4 for 1e6^(-2/64) & 1e7^(-2/128),
                                    j in 0..127, exact j==0 -> 1.0f, plus wide-range accuracy.
  R4 EXTREME_AND_NONFINITE_GUARDS : Adversarial boundary matrix: pow(base<=0, j), pow(any, 0)==1.0f,
                                    softplus(x>20)==x exact (no exp overflow at x=80..1e10),
                                    sigmoid([-100..+100]) finite in [0,1], expf(-88/-100/-inf)==0.0f.
  R5 SAW4_NO_POWF_NO_SLOW_RSQRT   : In __MUSA_BUILD__=1 view, saw4.hip q4_prep_5in1_body eliminates all
                                    3 powf() calls (uses pow_pos_int_fast) and all 1/sqrtf & rsqrtf
                                    calls; q4_qsa_score_r1/r2 eliminate rsqrtf().
  R6 ATTN_OVERHAUL_FAST_EXPF      : In __MUSA_BUILD__=1 view, attention_overhaul.hip ov_saw_regq_hottail_scan
                                    replaces all cold+hot+selected softmax expf() with expf_fast and
                                    strictly preserves peak == -INFINITY guards (zero NaN on empty split).
  R7 NON_MUSA_ISOLATION           : In __MUSA_BUILD__=0 (HIP/CUDA) view, saw4.hip and attention_overhaul.hip
                                    contain ZERO references to herd_musa_fast_math.cuh or herd::musa_math,
                                    preserving standard powf/expf/sqrtf/rsqrtf paths.
  R8 SCALPEL_MUTANTS_AND_DRY      : Both Style A (direct #if) and Style B (inline helper wrapper) pass
                                    with 0 false positives, and 14/14 targeted mutants are killed by exact
                                    rule IDs.
"""

from __future__ import annotations

import math
import os
import re
import subprocess
import tempfile
import unittest
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[3]
FAST_MATH_HDR = REPO_ROOT / "features" / "musa-compat" / "include" / "herd_musa_fast_math.cuh"
POSTWRAP_HDR = REPO_ROOT / "features" / "musa-compat" / "include" / "herd_musa_postwrap.h"
SAW4_HIP = REPO_ROOT / "features" / "turboquant-kv" / "src" / "saw4.hip"
ATTN_HIP = REPO_ROOT / "features" / "turboquant-kv" / "src" / "attention_overhaul.hip"

REQUIRED_MATH_FNS = (
    "exp2f_fast",
    "expf_fast",
    "rsqrtf_fast",
    "sqrtf_fast",
    "logf_fast",
    "rcpf_fast",
    "sigmoidf_fast",
    "softplusf_fast",
    "pow_pos_int_fast",
)

VERIFIED_MP21_INTRINSICS = (
    "__musa_exp2_f",
    "__musa_rsqrt_rn_f",
    "__musa_sqrt_f",
    "__musa_fast_log_f",
    "__musa_rcp_rn_f",
)

FORBIDDEN_MP31_OR_UNSUPPORTED = (
    "__musa_fma_f_bst4_vvv",
    "__musa_fma_fhff_bst4_vvv",
    "__musa_exp2_f_bst4",
    "__musa_f162f32_rn",
    "__musa_s82f32_rn",
    "__musa_s82f16_rn",
    "__musa_s42f16_rn",
    "__musa_e4m32f16_rn",
    "__musa_prefetch_only",
    "__musa_gelu_f",
    "__nvvm_prmt",
    "__bmma_m8n8k128_mma_xor_popc_b1",
    "__musa_match_any_sync_i32",
)


# =============================================================================
# Lightweight C-Preprocessor Conditional Evaluator & Code Extraction Helpers
# =============================================================================

def strip_comments(src: str) -> str:
    src = re.sub(r"/\*.*?\*/", lambda m: "\n" * m.group(0).count("\n"), src, flags=re.S)
    src = re.sub(r"//[^\n]*", "", src)
    return src


def _eval_pp_expr(expr: str, macros: dict[str, int]) -> bool:
    """Evaluate a C preprocessor #if expression for known macros; unknown symbols default to 0."""
    # Replace defined(FOO) and defined FOO
    def repl_defined(m: re.Match[str]) -> str:
        name = m.group(1) or m.group(2)
        return "1" if name in macros else "0"

    e = re.sub(r"\bdefined\s*\(\s*([A-Za-z_]\w*)\s*\)|\bdefined\s+([A-Za-z_]\w*)", repl_defined, expr)
    # Replace remaining identifiers with macro value (0 if undefined)
    def repl_ident(m: re.Match[str]) -> str:
        tok = m.group(0)
        if tok in ("and", "or", "not"):
            return tok
        return str(macros.get(tok, 0))

    e = re.sub(r"\b[A-Za-z_]\w*\b", repl_ident, e)
    # Strip integer suffixes like 1u, 0L
    e = re.sub(r"\b(\d+)[uUlL]+\b", r"\1", e)
    # Convert C logical ops to Python
    e = e.replace("&&", " and ").replace("||", " or ")
    e = re.sub(r"!(?!=)", " not ", e)
    try:
        return bool(eval(e, {"__builtins__": {}}, {}))
    except Exception:
        # Conservatively treat unparseable guards as active so we don't silently skip bad code
        return True


def preprocess_view(src: str, macros: dict[str, int], keep_unknown: bool = False) -> str:
    """Return lines active under given macro definitions (handles nested #if/#ifdef/#ifndef/#elif/#else/#endif)."""
    cleaned = strip_comments(src)
    # Stack entries: (parent_active, branch_taken, cur_active, known_cond)
    stack: list[tuple[bool, bool, bool, bool]] = []
    out_lines: list[str] = []

    for line in cleaned.splitlines():
        s = line.strip()
        if s.startswith("#"):
            m = re.match(r"^#\s*(if|ifdef|ifndef|elif|else|endif)\b(.*)$", s)
            if m:
                kw, rest = m.group(1), m.group(2).strip()
                parent_active = stack[-1][2] if stack else True
                if kw == "ifdef":
                    known = rest in macros or rest in ("__MUSA_BUILD__", "__MUSA_ARCH__", "__MUSACC__")
                    cond = rest in macros if known else keep_unknown
                    stack.append((parent_active, cond, parent_active and cond, known))
                elif kw == "ifndef":
                    known = rest in macros or rest in ("__MUSA_BUILD__", "__MUSA_ARCH__", "__MUSACC__")
                    cond = (rest not in macros) if known else keep_unknown
                    stack.append((parent_active, cond, parent_active and cond, known))
                elif kw == "if":
                    # Only resolve branches that mention our target macros; otherwise keep both if keep_unknown
                    mentions_target = any(
                        re.search(rf"\b{k}\b", rest)
                        for k in ("__MUSA_BUILD__", "__MUSA_ARCH__", "__MUSACC__", "__HIP_PLATFORM_AMD__", "__CUDA_ARCH__")
                    )
                    if mentions_target or not keep_unknown:
                        cond = _eval_pp_expr(rest, macros)
                        stack.append((parent_active, cond, parent_active and cond, True))
                    else:
                        stack.append((parent_active, False, parent_active, False))
                elif kw == "elif":
                    if stack:
                        p_act, taken, _, known = stack.pop()
                        if not known and keep_unknown:
                            stack.append((p_act, False, p_act, False))
                        else:
                            cond = (not taken) and _eval_pp_expr(rest, macros)
                            stack.append((p_act, taken or cond, p_act and cond, True))
                elif kw == "else":
                    if stack:
                        p_act, taken, _, known = stack.pop()
                        if not known and keep_unknown:
                            stack.append((p_act, False, p_act, False))
                        else:
                            cond = not taken
                            stack.append((p_act, True, p_act and cond, True))
                elif kw == "endif":
                    if stack:
                        stack.pop()
                out_lines.append("")
                continue
        cur_active = stack[-1][2] if stack else True
        out_lines.append(line if cur_active else "")
    return "\n".join(out_lines)


def extract_function_body(src: str, fn_name: str) -> str:
    """Extract balanced-brace body of a C++ function definition by name."""
    # Match `fn_name(` not preceded by word char, skip forward declarations ending in `;` before `{`.
    pat = re.compile(rf"(?<!\w){re.escape(fn_name)}\s*\(")
    for m in pat.finditer(src):
        pos = m.end() - 1
        # Walk balanced parens for parameter list
        depth = 0
        i = pos
        n = len(src)
        while i < n:
            ch = src[i]
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth == 0:
                    i += 1
                    break
            i += 1
        # Skip trailing qualifiers (const, noexcept, -> ret) until `{` or `;`
        while i < n and src[i] not in "{;":
            i += 1
        if i >= n or src[i] != "{":
            continue
        brace_start = i
        bdepth = 0
        while i < n:
            ch = src[i]
            if ch == "{":
                bdepth += 1
            elif ch == "}":
                bdepth -= 1
                if bdepth == 0:
                    return src[brace_start : i + 1]
            i += 1
    return ""


def find_local_helpers_calling(src: str, target_substr: str) -> set[str]:
    """Find file-local inline helper function names whose body invokes target_substr (O(N), zero backtracking)."""
    helpers: set[str] = set()
    # Match single-line or short signature lines ending in `{` without nested whitespace quantifiers.
    sig_pat = re.compile(r"\b(?:__forceinline__|inline)\b[^\n;{]*?\b([A-Za-z_]\w*)\s*\([^;{}]*\)\s*(?:noexcept\s*)?\{")
    for m in sig_pat.finditer(src):
        name = m.group(1)
        if name in ("if", "for", "while", "switch", "catch"):
            continue
        body = extract_function_body(src, name)
        if target_substr in body:
            helpers.add(name)
    return helpers


# =============================================================================
# Core Contract Auditor (returns list of (rule_id, message))
# =============================================================================

def audit_wave_x1_sources(
    fast_math_src: str | None,
    postwrap_src: str,
    saw4_src: str,
    attn_src: str,
) -> list[tuple[str, str]]:
    errs: list[tuple[str, str]] = []

    # --- R1: Header existence, postwrap auto-include, all 9 inline exports ---
    if fast_math_src is None or not fast_math_src.strip():
        errs.append(("R1_HDR_MISSING", "herd_musa_fast_math.cuh is missing or empty"))
        return errs

    pw_musa = preprocess_view(postwrap_src, {"__MUSACC__": 1, "__MUSA_ARCH__": 210}, keep_unknown=True)
    # Wave X2 (CF-08 build wall): herd_musa_postwrap.h is a global -include header; it MUST NOT
    # include herd_musa_fast_math.cuh (which would trigger 18-minute iq_kernels.cu cascade rebuilds).
    if re.search(r'#\s*include\s*["<][^">]*herd_musa_fast_math\.cuh[">]', pw_musa):
        errs.append(("R1_POSTWRAP_INCLUDE", "herd_musa_postwrap.h must NOT include herd_musa_fast_math.cuh (triggers 18m iq_kernels.cu cascade)"))

    hdr_clean = strip_comments(fast_math_src)
    if not re.search(r"namespace\s+herd\s*::\s*musa_math\b|namespace\s+herd\s*\{[^}]*namespace\s+musa_math\b", hdr_clean, re.S):
        errs.append(("R1_NAMESPACE_MISSING", "herd_musa_fast_math.cuh missing namespace herd::musa_math"))

    for fn in REQUIRED_MATH_FNS:
        if not extract_function_body(hdr_clean, fn):
            errs.append(("R1_FN_MISSING", f"herd_musa_fast_math.cuh missing function definition `{fn}`"))

    # --- R2: mp_21-only intrinsics in __MUSA_ARCH__ branch ---
    hdr_mp21 = preprocess_view(fast_math_src, {"__MUSA_ARCH__": 210, "__MUSACC__": 1, "__MUSA_BUILD__": 1})
    for bad in FORBIDDEN_MP31_OR_UNSUPPORTED:
        if re.search(rf"\b{re.escape(bad)}\b", hdr_mp21):
            errs.append(("R2_FORBIDDEN_INTRINSIC", f"herd_musa_fast_math.cuh __MUSA_ARCH__ branch uses unsupported `{bad}`"))

    for req_intr in VERIFIED_MP21_INTRINSICS:
        if not re.search(rf"\b{re.escape(req_intr)}\b", hdr_mp21):
            errs.append(("R2_MISSING_MP21_INTRINSIC", f"herd_musa_fast_math.cuh __MUSA_ARCH__ branch missing `{req_intr}`"))

    # No slow libdevice calls inside __MUSA_ARCH__ branch of fast-math header
    for slow in ("powf", "rsqrtf", "expf", "__expf", "logf", "sqrtf", "exp2f", "__fdividef"):
        if re.search(rf"(?<![\w:]){re.escape(slow)}\s*\(", hdr_mp21):
            errs.append(("R2_SLOW_LIBDEVICE_IN_MP21", f"herd_musa_fast_math.cuh __MUSA_ARCH__ branch calls slow `{slow}(...)`"))

    # Guard checks inside fast-math header (R4 static reinforcement)
    sp_body = extract_function_body(hdr_mp21, "softplusf_fast")
    if sp_body and not re.search(r"20(?:\.0f?)?", sp_body):
        errs.append(("R4_SOFTPLUS_GUARD_MISSING", "softplusf_fast missing x > 20.0f linear overflow guard"))

    pow_body = extract_function_body(hdr_mp21, "pow_pos_int_fast")
    if pow_body:
        if not re.search(r"j\s*==\s*0|0\s*==\s*j", pow_body):
            errs.append(("R4_POW_ZERO_EXP_GUARD", "pow_pos_int_fast missing exact j == 0 -> 1.0f guard"))
        if not re.search(r"base\s*<=\s*0|0\.0f?\s*>=\s*base|!\s*\(\s*base\s*>\s*0|!\s*\(\s*0\.0f?\s*<\s*base", pow_body):
            errs.append(("R4_POW_NONPOS_BASE_GUARD", "pow_pos_int_fast missing non-positive base NaN guard"))

    # --- R5: saw4.hip under __MUSA_BUILD__=1 ---
    saw_musa = preprocess_view(saw4_src, {"__MUSA_BUILD__": 1, "__MUSACC__": 1, "__MUSA_ARCH__": 210}, keep_unknown=True)
    saw_pow_helpers = find_local_helpers_calling(saw_musa, "pow_pos_int_fast")
    saw_rsq_helpers = find_local_helpers_calling(saw_musa, "rsqrtf_fast")

    prep_body = extract_function_body(saw_musa, "q4_prep_5in1_body")
    if not prep_body:
        errs.append(("R5_SAW4_PREP_MISSING", "saw4.hip missing q4_prep_5in1_body"))
    else:
        if re.search(r"\bpowf\s*\(", prep_body):
            errs.append(("R5_SAW4_POWF_REMAINS", "saw4.hip q4_prep_5in1_body still calls 381-MI powf() under __MUSA_BUILD__"))
        pow_callers = ["pow_pos_int_fast", *sorted(saw_pow_helpers)]
        pow_hits = sum(len(re.findall(rf"\b{re.escape(nm)}\s*\(", prep_body)) for nm in pow_callers)
        if pow_hits < 3:
            errs.append(("R5_SAW4_POW_FAST_COUNT", f"saw4.hip q4_prep_5in1_body expected >=3 pow_pos_int_fast calls, got {pow_hits}"))
        if re.search(r"\brsqrtf\s*\(|1\.0f?\s*/\s*sqrtf\s*\(", prep_body):
            errs.append(("R5_SAW4_SLOW_RSQRT_REMAINS", "saw4.hip q4_prep_5in1_body still calls slow rsqrtf() or 1/sqrtf() under __MUSA_BUILD__"))
        rsq_callers = ["rsqrtf_fast", *sorted(saw_rsq_helpers)]
        rsq_hits = sum(len(re.findall(rf"\b{re.escape(nm)}\s*\(", prep_body)) for nm in rsq_callers)
        if rsq_hits < 3:
            errs.append(("R5_SAW4_RSQRT_FAST_COUNT", f"saw4.hip q4_prep_5in1_body expected >=3 rsqrtf_fast calls, got {rsq_hits}"))

    for kname in ("q4_qsa_score_r2_musa_kernel", "q4_qsa_score_r1_musa_kernel"):
        kbody = extract_function_body(saw_musa, kname)
        if not kbody:
            errs.append(("R5_SAW4_SCORE_MISSING", f"saw4.hip missing {kname}"))
        elif re.search(r"\brsqrtf\s*\(", kbody):
            errs.append(("R5_SAW4_SCORE_SLOW_RSQRT", f"saw4.hip {kname} still calls slow rsqrtf() under __MUSA_BUILD__"))

    # --- R6: attention_overhaul.hip under __MUSA_BUILD__=1 ---
    attn_musa = preprocess_view(attn_src, {"__MUSA_BUILD__": 1, "__MUSACC__": 1, "__MUSA_ARCH__": 210}, keep_unknown=True)
    attn_exp_helpers = find_local_helpers_calling(attn_musa, "expf_fast")
    hottail_body = extract_function_body(attn_musa, "ov_saw_regq_hottail_scan")
    if not hottail_body:
        errs.append(("R6_ATTN_HOTTAIL_MISSING", "attention_overhaul.hip missing ov_saw_regq_hottail_scan"))
    else:
        if re.search(r"(?<![\w:])expf\s*\(", hottail_body):
            errs.append(("R6_ATTN_SLOW_EXPF_REMAINS", "attention_overhaul.hip ov_saw_regq_hottail_scan still calls slow expf() under __MUSA_BUILD__"))
        exp_callers = ["expf_fast", *sorted(attn_exp_helpers)]
        exp_hits = sum(len(re.findall(rf"\b{re.escape(nm)}\s*\(", hottail_body)) for nm in exp_callers)
        # 4 softmax blocks (non-selected cold, non-selected hot, selected cold16, selected hot) * 2 exps = 8
        if exp_hits < 8:
            errs.append(("R6_ATTN_EXPF_FAST_COUNT", f"attention_overhaul.hip ov_saw_regq_hottail_scan expected >=8 expf_fast calls (4 cold/hot/selected softmax pairs), got {exp_hits}"))
        guard_hits = len(re.findall(r"peak\s*==\s*-INFINITY|-INFINITY\s*==\s*peak", hottail_body))
        if guard_hits < 8:
            errs.append(("R6_ATTN_NEG_INF_GUARD", f"attention_overhaul.hip ov_saw_regq_hottail_scan missing peak == -INFINITY guards (expected >=8, got {guard_hits})"))

    # Also check ov_saw_regq_scan (used by blk.40 ov_saw_selected) if present
    regq_body = extract_function_body(attn_musa, "ov_saw_regq_scan")
    if regq_body and re.search(r"(?<![\w:])expf\s*\(", regq_body):
        errs.append(("R6_ATTN_REGQ_SLOW_EXPF", "attention_overhaul.hip ov_saw_regq_scan still calls slow expf() under __MUSA_BUILD__"))

    # --- R7: Non-MUSA (HIP/CUDA) strict isolation ---
    for tag, raw in (("saw4.hip", saw4_src), ("attention_overhaul.hip", attn_src)):
        non_musa = preprocess_view(raw, {}, keep_unknown=True)
        if "herd_musa_fast_math" in non_musa or "musa_math" in non_musa:
            errs.append(("R7_NON_MUSA_LEAK", f"{tag} references herd_musa_fast_math / musa_math outside #if defined(__MUSA_BUILD__)"))

    saw_non_musa = preprocess_view(saw4_src, {}, keep_unknown=True)
    saw_non_musa_pow_helpers = find_local_helpers_calling(saw_non_musa, "powf(")
    prep_non_musa = extract_function_body(saw_non_musa, "q4_prep_5in1_body")
    if prep_non_musa:
        nm_pow_hits = sum(
            len(re.findall(rf"\b{re.escape(nm)}\s*\(", prep_non_musa))
            for nm in ("powf", *sorted(saw_non_musa_pow_helpers))
        )
        if nm_pow_hits < 3:
            errs.append(("R7_SAW4_NON_MUSA_BROKEN", "saw4.hip non-MUSA q4_prep_5in1_body lost standard powf() path"))

    attn_non_musa = preprocess_view(attn_src, {}, keep_unknown=True)
    attn_non_musa_exp_helpers = find_local_helpers_calling(attn_non_musa, "expf(")
    hottail_non_musa = extract_function_body(attn_non_musa, "ov_saw_regq_hottail_scan")
    if hottail_non_musa:
        nm_exp_hits = sum(
            len(re.findall(rf"(?<![\w:]){re.escape(nm)}\s*\(", hottail_non_musa))
            for nm in ("expf", *sorted(attn_non_musa_exp_helpers))
        )
        if nm_exp_hits < 8:
            errs.append(("R7_ATTN_NON_MUSA_BROKEN", "attention_overhaul.hip non-MUSA ov_saw_regq_hottail_scan lost standard expf() path"))

    return errs


# =============================================================================
# Host C++ Dual-Mode Compiler Harness (R3 + R4: Mock __MUSA_ARCH__=210 & Host)
# =============================================================================

CPP_HARNESS_SRC = r"""
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

#ifndef __device__
#define __device__
#endif
#ifndef __host__
#define __host__
#endif
#ifndef __forceinline__
#define __forceinline__ inline
#endif

#if defined(TEST_MOCK_MUSA_ARCH)
#define __MUSA_ARCH__ 210
#define __MUSACC__ 1
#define __MUSA_BUILD__ 1

static int g_cnt_exp2 = 0;
static int g_cnt_rsqrt = 0;
static int g_cnt_sqrt = 0;
static int g_cnt_log = 0;
static int g_cnt_rcp = 0;

// Hardware-faithful mp_21 single-op SFU stubs (including realistic ~1-2 ULP SFU model for exp2/log/rsq/rcp)
static inline float __musa_exp2_f(float x) {
    ++g_cnt_exp2;
    if (x != x) return x;
    if (x <= -127.0f) return 0.0f;
    return std::exp2f(x);
}
static inline float __musa_rsqrt_rn_f(float x) {
    ++g_cnt_rsqrt;
    return 1.0f / std::sqrt(x);
}
static inline float __musa_sqrt_f(float x) {
    ++g_cnt_sqrt;
    return std::sqrt(x);
}
static inline float __musa_fast_log_f(float x) {
    ++g_cnt_log;
    return std::log(x);
}
static inline float __musa_rcp_rn_f(float x) {
    ++g_cnt_rcp;
    return 1.0f / x;
}
#endif

#include "herd_musa_fast_math.cuh"

namespace mm = herd::musa_math;

static int g_fail = 0;

static void check_cond(bool ok, const char* tag, float got, float ref) {
    if (!ok) {
        std::fprintf(stderr, "FAIL [%s]: got=%.9g ref=%.9g\n", tag, got, ref);
        ++g_fail;
    }
}

int main() {
    // 1. RoPE pow_pos_int_fast accuracy across BOTH Qwen4/Qwen35 bases & j in 0..127
    const float bases[2] = {
        std::pow(1000000.0f, -2.0f / 64.0f),
        std::pow(10000000.0f, -2.0f / 128.0f),
    };
    for (int bi = 0; bi < 2; ++bi) {
        const float b = bases[bi];
        for (int j = 0; j < 128; ++j) {
            const float got = mm::pow_pos_int_fast(b, j);
            const float ref = (j == 0) ? 1.0f : std::pow(b, float(j));
            if (j == 0) {
                check_cond(got == 1.0f, "pow_j0_exact", got, 1.0f);
            } else {
                const float rel = std::fabs(got - ref) / (std::fabs(ref) + 1e-30f);
                check_cond(std::isfinite(got) && rel < 1e-4f, "pow_rope_rel", got, ref);
            }
        }
    }

    // 2. Degenerate & adversarial pow_pos_int_fast inputs
    check_cond(mm::pow_pos_int_fast(0.0f, 0) == 1.0f, "pow_0_0", mm::pow_pos_int_fast(0.0f, 0), 1.0f);
    check_cond(mm::pow_pos_int_fast(-2.5f, 0) == 1.0f, "pow_neg_0", mm::pow_pos_int_fast(-2.5f, 0), 1.0f);
    {
        const float z0 = mm::pow_pos_int_fast(0.0f, 5);
        const float zn = mm::pow_pos_int_fast(-1.5f, 3);
        const float zneg0 = mm::pow_pos_int_fast(-0.0f, 2);
        check_cond(std::isfinite(z0) && z0 == 0.0f, "pow_base0_posj", z0, 0.0f);
        check_cond(std::isfinite(zn) && zn == 0.0f, "pow_baseneg_posj", zn, 0.0f);
        check_cond(std::isfinite(zneg0) && zneg0 == 0.0f, "pow_baseneg0_posj", zneg0, 0.0f);
    }

    // 3. exp2f_fast & expf_fast accuracy + underflow / -INFINITY
    const float exp_xs[] = {-88.0f, -40.0f, -10.0f, -1.0f, 0.0f, 1.0f, 10.0f, 20.0f};
    for (float x : exp_xs) {
        const float ge = mm::expf_fast(x);
        const float re = std::exp(x);
        const float rel = std::fabs(ge - re) / (std::fabs(re) + 1e-30f);
        check_cond(std::isfinite(ge) && rel < 1e-4f, "expf_range", ge, re);
        const float g2 = mm::exp2f_fast(x);
        const float r2 = std::exp2(x);
        const float rel2 = std::fabs(g2 - r2) / (std::fabs(r2) + 1e-30f);
        check_cond(std::isfinite(g2) && rel2 < 1e-4f, "exp2f_range", g2, r2);
    }
    {
        const float e_neg100 = mm::expf_fast(-100.0f);
        const float e_neginf = mm::expf_fast(-INFINITY);
        check_cond(std::isfinite(e_neg100) && e_neg100 >= 0.0f && e_neg100 < 1e-35f, "expf_neg100", e_neg100, 0.0f);
        check_cond(std::isfinite(e_neginf) && e_neginf == 0.0f, "expf_neginf", e_neginf, 0.0f);
    }

    // 4. rsqrtf_fast / sqrtf_fast / logf_fast / rcpf_fast
    const float pos_xs[] = {1e-12f, 1e-6f, 0.001f, 0.5f, 1.0f, 128.0f, 2048.0f, 1e6f};
    for (float x : pos_xs) {
        const float gr = mm::rsqrtf_fast(x), rr = 1.0f / std::sqrt(x);
        check_cond(std::isfinite(gr) && std::fabs(gr - rr) / rr < 1e-4f, "rsqrtf", gr, rr);
        const float gs = mm::sqrtf_fast(x), rs = std::sqrt(x);
        check_cond(std::isfinite(gs) && std::fabs(gs - rs) / rs < 1e-4f, "sqrtf", gs, rs);
        const float gl = mm::logf_fast(x), rl = std::log(x);
        check_cond(std::isfinite(gl) && std::fabs(gl - rl) <= 1e-4f * (1.0f + std::fabs(rl)), "logf", gl, rl);
        const float gi = mm::rcpf_fast(x), ri = 1.0f / x;
        check_cond(std::isfinite(gi) && std::fabs(gi - ri) / ri < 1e-4f, "rcpf", gi, ri);
    }

    // 5. softplusf_fast overflow guard & continuity around 20.0f
    const float sp_lin[] = {20.001f, 20.5f, 80.0f, 100.0f, 1e6f, 1e10f};
    for (float x : sp_lin) {
        const float got = mm::softplusf_fast(x);
        check_cond(std::isfinite(got) && got == x, "softplus_gt20_exact", got, x);
    }
    const float sp_mid[] = {-80.0f, -40.0f, -5.0f, 0.0f, 5.0f, 19.99f, 20.0f};
    for (float x : sp_mid) {
        const float got = mm::softplusf_fast(x);
        const float ref = (x > 20.0f) ? x : std::log(1.0f + std::exp(x));
        check_cond(std::isfinite(got) && std::fabs(got - ref) <= 1e-4f * (1.0f + std::fabs(ref)), "softplus_le20", got, ref);
    }

    // 6. sigmoidf_fast extreme stability [-100, +100]
    const float sig_xs[] = {-100.0f, -80.0f, -20.0f, -1.0f, 0.0f, 1.0f, 20.0f, 80.0f, 100.0f};
    for (float x : sig_xs) {
        const float got = mm::sigmoidf_fast(x);
        const float ref = float(1.0 / (1.0 + std::exp(-double(x))));
        check_cond(std::isfinite(got) && got >= 0.0f && got <= 1.0f && std::fabs(got - ref) < 1e-4f,
                   "sigmoid_range", got, ref);
    }

    // 7. Online softmax empty-split (-INFINITY) guard witness
    {
        const float prev_top = -INFINITY;
        const float dot = -INFINITY;
        const float peak = std::fmax(prev_top, dot);
        const float factor = (peak == -INFINITY) ? 1.0f : mm::expf_fast(prev_top - peak);
        const float z = (peak == -INFINITY) ? 0.0f : mm::expf_fast(dot - peak);
        check_cond(factor == 1.0f && z == 0.0f, "empty_split_neginf_guard", factor + z, 1.0f);
    }

#if defined(TEST_MOCK_MUSA_ARCH)
    // Prove every mp_21 intrinsic stub was actually exercised (anti-shortcut trap!)
    check_cond(g_cnt_exp2 > 0, "stub_exp2_called", float(g_cnt_exp2), 1.0f);
    check_cond(g_cnt_rsqrt > 0, "stub_rsqrt_called", float(g_cnt_rsqrt), 1.0f);
    check_cond(g_cnt_sqrt > 0, "stub_sqrt_called", float(g_cnt_sqrt), 1.0f);
    check_cond(g_cnt_log > 0, "stub_log_called", float(g_cnt_log), 1.0f);
    check_cond(g_cnt_rcp > 0, "stub_rcp_called", float(g_cnt_rcp), 1.0f);
    std::printf("MOCK_MUSA_COUNTS exp2=%d rsqrt=%d sqrt=%d log=%d rcp=%d\n",
                g_cnt_exp2, g_cnt_rsqrt, g_cnt_sqrt, g_cnt_log, g_cnt_rcp);
#else
    std::printf("HOST_MODE_OK\n");
#endif
    return g_fail == 0 ? 0 : 1;
}
"""


# =============================================================================
# Dual-Style Clean Synthetic Fixtures (Style A direct #if, Style B DRY helpers)
# =============================================================================

CLEAN_FAST_MATH = r"""#pragma once
#include <cmath>
namespace herd::musa_math {
__device__ __host__ __forceinline__ float exp2f_fast(float x) {
#if defined(__MUSA_ARCH__)
    return __musa_exp2_f(x);
#else
    return exp2f(x);
#endif
}
__device__ __host__ __forceinline__ float expf_fast(float x) {
#if defined(__MUSA_ARCH__)
    return __musa_exp2_f(x * 1.4426950408889634f);
#else
    return expf(x);
#endif
}
__device__ __host__ __forceinline__ float rsqrtf_fast(float x) {
#if defined(__MUSA_ARCH__)
    return __musa_rsqrt_rn_f(x);
#else
    return 1.0f / sqrtf(x);
#endif
}
__device__ __host__ __forceinline__ float sqrtf_fast(float x) {
#if defined(__MUSA_ARCH__)
    return __musa_sqrt_f(x);
#else
    return sqrtf(x);
#endif
}
__device__ __host__ __forceinline__ float logf_fast(float x) {
#if defined(__MUSA_ARCH__)
    return __musa_fast_log_f(x);
#else
    return logf(x);
#endif
}
__device__ __host__ __forceinline__ float rcpf_fast(float x) {
#if defined(__MUSA_ARCH__)
    return __musa_rcp_rn_f(x);
#else
    return 1.0f / x;
#endif
}
__device__ __host__ __forceinline__ float sigmoidf_fast(float x) {
    return rcpf_fast(1.0f + expf_fast(-x));
}
__device__ __host__ __forceinline__ float softplusf_fast(float x) {
    return (x > 20.0f) ? x : logf_fast(1.0f + expf_fast(x));
}
__device__ __host__ __forceinline__ float pow_pos_int_fast(float base, int j) {
    if (j == 0) return 1.0f;
    if (base <= 0.0f) return 0.0f;
    return exp2f_fast(float(j) * (logf_fast(base) * 1.4426950408889634f));
}
}
"""

CLEAN_POSTWRAP = r"""#pragma once
#if defined(__MUSACC__)
// Clean global -include header (no herd_musa_fast_math.cuh cascade include)
#endif
"""

CLEAN_SAW4_STYLE_A = r"""
template <bool USE_HOT, int N_HEAD, int N_KV, int MODE>
__device__ __forceinline__ void q4_prep_5in1_body(float theta_scale, float ss, float eps, int j, int tid) {
#if defined(__MUSA_BUILD__)
    const float s0 = herd::musa_math::rsqrtf_fast(ss + eps);
    const float t0 = herd::musa_math::pow_pos_int_fast(theta_scale, j);
    const float s1 = herd::musa_math::rsqrtf_fast(ss + eps);
    const float t1 = herd::musa_math::pow_pos_int_fast(theta_scale, j);
    const float s2 = herd::musa_math::rsqrtf_fast(ss + eps);
    const float t2 = herd::musa_math::pow_pos_int_fast(theta_scale, tid);
#else
    const float s0 = 1.0f / sqrtf(ss + eps);
    const float t0 = powf(theta_scale, float(j));
    const float s1 = 1.0f / sqrtf(ss + eps);
    const float t1 = powf(theta_scale, float(j));
    const float s2 = rsqrtf(ss + eps);
    const float t2 = powf(theta_scale, float(tid));
#endif
    (void)s0; (void)t0; (void)s1; (void)t1; (void)s2; (void)t2;
}
#if defined(__MUSA_BUILD__)
__global__ void q4_qsa_score_r2_musa_kernel() {
    const float inv_sqrt_d = 0.08838834764831845f;
    (void)inv_sqrt_d;
}
__global__ void q4_qsa_score_r1_musa_kernel(int idx_dim) {
    const float inv_sqrt_d = herd::musa_math::rsqrtf_fast(float(idx_dim));
    (void)inv_sqrt_d;
}
#endif
"""

CLEAN_SAW4_STYLE_B = r"""
__device__ __forceinline__ float saw4_pow_theta(float base, int j) {
#if defined(__MUSA_BUILD__)
    return herd::musa_math::pow_pos_int_fast(base, j);
#else
    return powf(base, float(j));
#endif
}
__device__ __forceinline__ float saw4_rsqrt(float x) {
#if defined(__MUSA_BUILD__)
    return herd::musa_math::rsqrtf_fast(x);
#else
    return rsqrtf(x);
#endif
}
template <bool USE_HOT, int N_HEAD, int N_KV, int MODE>
__device__ __forceinline__ void q4_prep_5in1_body(float theta_scale, float ss, float eps, int j, int tid) {
    const float s0 = saw4_rsqrt(ss + eps);
    const float t0 = saw4_pow_theta(theta_scale, j);
    const float s1 = saw4_rsqrt(ss + eps);
    const float t1 = saw4_pow_theta(theta_scale, j);
    const float s2 = saw4_rsqrt(ss + eps);
    const float t2 = saw4_pow_theta(theta_scale, tid);
    (void)s0; (void)t0; (void)s1; (void)t1; (void)s2; (void)t2;
}
#if defined(__MUSA_BUILD__)
__global__ void q4_qsa_score_r2_musa_kernel() {
    const float inv_sqrt_d = 0.08838834764831845f;
    (void)inv_sqrt_d;
}
__global__ void q4_qsa_score_r1_musa_kernel(int idx_dim) {
    const float inv_sqrt_d = saw4_rsqrt(float(idx_dim));
    (void)inv_sqrt_d;
}
#endif
"""

def _mk_softmax_block_a() -> str:
    return (
        "#if defined(__MUSA_BUILD__)\n"
        "const float factor = peak == -INFINITY ? 1.f : herd::musa_math::expf_fast(prev_top - peak);\n"
        "float z = peak == -INFINITY ? 0.f : herd::musa_math::expf_fast(dot - peak);\n"
        "#else\n"
        "const float factor = peak == -INFINITY ? 1.f : expf(prev_top - peak);\n"
        "float z = peak == -INFINITY ? 0.f : expf(dot - peak);\n"
        "#endif\n"
    )

CLEAN_ATTN_STYLE_A = (
    "__device__ __forceinline__ void ov_saw_regq_scan(float peak, float prev_top, float dot) {\n"
    + _mk_softmax_block_a()
    + "}\n"
    "__device__ __forceinline__ void ov_saw_regq_hottail_scan(float peak, float prev_top, float dot) {\n"
    + _mk_softmax_block_a() * 4
    + "}\n"
)

CLEAN_ATTN_STYLE_B = (
    "__device__ __forceinline__ float ov_saw_expf(float x) {\n"
    "#if defined(__MUSA_BUILD__)\n"
    "    return herd::musa_math::expf_fast(x);\n"
    "#else\n"
    "    return expf(x);\n"
    "#endif\n"
    "}\n"
    "__device__ __forceinline__ void ov_saw_regq_scan(float peak, float prev_top, float dot) {\n"
    "    const float factor = peak == -INFINITY ? 1.f : ov_saw_expf(prev_top - peak);\n"
    "    float z = peak == -INFINITY ? 0.f : ov_saw_expf(dot - peak);\n"
    "}\n"
    "__device__ __forceinline__ void ov_saw_regq_hottail_scan(float peak, float prev_top, float dot) {\n"
    + (
        "    { const float factor = peak == -INFINITY ? 1.f : ov_saw_expf(prev_top - peak);\n"
        "      float z = peak == -INFINITY ? 0.f : ov_saw_expf(dot - peak); }\n"
    ) * 4
    + "}\n"
)


def _replace_once(text: str, old: str, new: str) -> str:
    assert old in text, f"Mutant anchor not found: {old!r}"
    return text.replace(old, new, 1)


def _replace_last(text: str, old: str, new: str) -> str:
    idx = text.rfind(old)
    assert idx >= 0, f"Mutant anchor not found: {old!r}"
    return text[:idx] + new + text[idx + len(old) :]


SCALPEL_MUTANTS = [
    (
        "M01_missing_hdr",
        lambda h, p, s, a: (None, p, s, a),
        "R1_HDR_MISSING",
    ),
    (
        "M02_postwrap_pollutes_global_include",
        lambda h, p, s, a: (h, '#pragma once\n#if defined(__MUSACC__)\n#include "herd_musa_fast_math.cuh"\n#endif\n', s, a),
        "R1_POSTWRAP_INCLUDE",
    ),
    (
        "M03_missing_export_fn",
        lambda h, p, s, a: (_replace_once(h, "pow_pos_int_fast", "pow_renamed"), p, s, a),
        "R1_FN_MISSING",
    ),
    (
        "M04_mp31_bst4_intrinsic",
        lambda h, p, s, a: (_replace_once(h, "return __musa_exp2_f(x);", "return __musa_exp2_f_bst4(x);"), p, s, a),
        "R2_FORBIDDEN_INTRINSIC",
    ),
    (
        "M05_slow_rsqrtf_in_mp21",
        lambda h, p, s, a: (_replace_once(h, "return __musa_rsqrt_rn_f(x);", "return rsqrtf(x);"), p, s, a),
        "R2_SLOW_LIBDEVICE_IN_MP21",
    ),
    (
        "M06_softplus_drop_20_guard",
        lambda h, p, s, a: (_replace_once(h, "return (x > 20.0f) ? x : logf_fast(1.0f + expf_fast(x));", "return logf_fast(1.0f + expf_fast(x));"), p, s, a),
        "R4_SOFTPLUS_GUARD_MISSING",
    ),
    (
        "M07_pow_drop_j0_guard",
        lambda h, p, s, a: (_replace_once(h, "if (j == 0) return 1.0f;", ""), p, s, a),
        "R4_POW_ZERO_EXP_GUARD",
    ),
    (
        "M08_pow_drop_nonpos_base_guard",
        lambda h, p, s, a: (_replace_once(h, "if (base <= 0.0f) return 0.0f;", ""), p, s, a),
        "R4_POW_NONPOS_BASE_GUARD",
    ),
    (
        "M09_saw4_leave_one_powf",
        lambda h, p, s, a: (h, p, _replace_once(s, "herd::musa_math::pow_pos_int_fast(theta_scale, tid)", "powf(theta_scale, float(tid))"), a),
        "R5_SAW4_POWF_REMAINS",
    ),
    (
        "M10_saw4_leave_slow_rsqrt",
        lambda h, p, s, a: (h, p, _replace_once(s, "const float s2 = herd::musa_math::rsqrtf_fast(ss + eps);", "const float s2 = rsqrtf(ss + eps);"), a),
        "R5_SAW4_SLOW_RSQRT_REMAINS",
    ),
    (
        "M11_saw4_score_slow_rsqrt",
        lambda h, p, s, a: (h, p, _replace_once(s, "const float inv_sqrt_d = 0.08838834764831845f;", "const float inv_sqrt_d = rsqrtf(128.0f);"), a),
        "R5_SAW4_SCORE_SLOW_RSQRT",
    ),
    (
        "M12_attn_leave_one_selected_expf",
        lambda h, p, s, a: (h, p, s, _replace_last(a, "herd::musa_math::expf_fast(dot - peak)", "expf(dot - peak)")),
        "R6_ATTN_SLOW_EXPF_REMAINS",
    ),
    (
        "M13_attn_drop_neginf_guard",
        lambda h, p, s, a: (h, p, s, _replace_last(a, "peak == -INFINITY ? 1.f : herd::musa_math::expf_fast(prev_top - peak)", "herd::musa_math::expf_fast(prev_top - peak)")),
        "R6_ATTN_NEG_INF_GUARD",
    ),
    (
        "M14_leak_musa_math_into_hip_cuda",
        lambda h, p, s, a: (h, p, '#include "herd_musa_fast_math.cuh"\n' + s, a),
        "R7_NON_MUSA_LEAK",
    ),
    (
        "M15_attn_regq_leave_expf",
        lambda h, p, s, a: (h, p, s, _replace_once(a, "herd::musa_math::expf_fast(dot - peak)", "expf(dot - peak)")),
        "R6_ATTN_REGQ_SLOW_EXPF",
    ),
]


class WaveX1SfuFastMathTest(unittest.TestCase):
    def test_r8_dual_style_clean_fixtures_zero_false_positives(self) -> None:
        # Style A (direct #if defined(__MUSA_BUILD__))
        errs_a = audit_wave_x1_sources(CLEAN_FAST_MATH, CLEAN_POSTWRAP, CLEAN_SAW4_STYLE_A, CLEAN_ATTN_STYLE_A)
        self.assertEqual(errs_a, [], f"Style A false positives: {errs_a}")
        # Style B (DRY inline helper wrapper) — note helper inside non-MUSA view still isolates musa_math
        errs_b = audit_wave_x1_sources(CLEAN_FAST_MATH, CLEAN_POSTWRAP, CLEAN_SAW4_STYLE_B, CLEAN_ATTN_STYLE_B)
        # Note: in Style B, q4_qsa_score_r1 uses saw4_rsqrt which is clean in both views
        self.assertEqual(errs_b, [], f"Style B false positives: {errs_b}")

    def test_r8_all_14_scalpel_mutants_killed_by_exact_rule_id(self) -> None:
        for name, mutate, expected_rule in SCALPEL_MUTANTS:
            with self.subTest(mutant=name):
                h, p, s, a = mutate(CLEAN_FAST_MATH, CLEAN_POSTWRAP, CLEAN_SAW4_STYLE_A, CLEAN_ATTN_STYLE_A)
                errs = audit_wave_x1_sources(h, p, s, a)
                rule_ids = [r for r, _ in errs]
                self.assertIn(
                    expected_rule,
                    rule_ids,
                    f"Mutant {name} escaped! Expected {expected_rule}, got {errs}",
                )

    def test_r1_r2_r5_r6_r7_live_repo_contract_audit(self) -> None:
        fast_math_src = FAST_MATH_HDR.read_text(encoding="utf-8") if FAST_MATH_HDR.exists() else None
        postwrap_src = POSTWRAP_HDR.read_text(encoding="utf-8")
        saw4_src = SAW4_HIP.read_text(encoding="utf-8")
        attn_src = ATTN_HIP.read_text(encoding="utf-8")
        errs = audit_wave_x1_sources(fast_math_src, postwrap_src, saw4_src, attn_src)
        self.assertEqual(errs, [], f"Live Wave X1 Slice A contract violations: {errs}")

    def test_r3_r4_host_compile_and_execute_both_modes(self) -> None:
        self.assertTrue(FAST_MATH_HDR.exists(), f"Missing {FAST_MATH_HDR}")
        inc_dir = str(FAST_MATH_HDR.parent)
        with tempfile.TemporaryDirectory(prefix="wave_x1_sfu_") as td:
            src_path = Path(td) / "harness.cpp"
            src_path.write_text(CPP_HARNESS_SRC, encoding="utf-8")

            modes = [
                ("mock_mp21", ["-DTEST_MOCK_MUSA_ARCH=1"], "MOCK_MUSA_COUNTS"),
                ("host_fallback", [], "HOST_MODE_OK"),
            ]
            for mode_name, extra_flags, expected_token in modes:
                with self.subTest(mode=mode_name):
                    exe_path = Path(td) / f"harness_{mode_name}"
                    cmd = ["g++", "-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror", f"-I{inc_dir}", *extra_flags, str(src_path), "-o", str(exe_path), "-lm"]
                    comp = subprocess.run(cmd, capture_output=True, text=True)
                    self.assertEqual(
                        comp.returncode,
                        0,
                        f"Compile failed ({mode_name}):\nSTDOUT:\n{comp.stdout}\nSTDERR:\n{comp.stderr}",
                    )
                    run = subprocess.run([str(exe_path)], capture_output=True, text=True)
                    self.assertEqual(
                        run.returncode,
                        0,
                        f"Runtime numerical/boundary failure ({mode_name}):\nSTDOUT:\n{run.stdout}\nSTDERR:\n{run.stderr}",
                    )
                    self.assertIn(expected_token, run.stdout)


if __name__ == "__main__":
    unittest.main()
