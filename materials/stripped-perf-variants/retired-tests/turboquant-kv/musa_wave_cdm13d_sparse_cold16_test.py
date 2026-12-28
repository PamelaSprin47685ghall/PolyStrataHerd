"""Wave CDM-13D Adversarial TDD Suite: Sparse QSA Cold-16 Fast Path & Merge<4,2> SMEM Fix.

Adversarial Constrained Combinatorial Testing (CCT) for Wave CDM-13D in
`features/turboquant-kv/src/attention_overhaul.hip`:

Ordered Requirements (N = 8):
  R1 MERGE_WORKERS_TEMPLATE   : `ov_saw_selected_merge` generalized to
                                `template<int Parts, int Workers = Parts>` delegating to
                                `ov_saw_skinny_merge_row<Parts, Workers>(...)`.
  R2 MERGE_MUSA_128T_CLIFF    : Under `__MUSA_BUILD__`, both `attend_selected_turbo3` and
                                `ov_launch_saw4_selected_hot_tail_musa` launch
                                `ov_saw_selected_merge<4, 2><<<dim3(heads, n), 128, 0, st>>>`
                                for `splits >= 32` (static SMEM 2056 B / ELF <= 3072 B, 0-ULP);
                                non-MUSA branch preserves `<1><<<dim3(heads, n), 64, 0, st>>>`.
  R3 ENV_COLD16_FAILCLOSED    : `ov_musa_qsa_selected_cold16_enabled()` under `__MUSA_BUILD__`
                                parses `HERD_MUSA_QSA_SELECTED_COLD16`:
                                unset / "" / "1" -> true; "0" -> false; any other token ->
                                diagnostic to stderr + `std::abort()`.
  R4 SCAN_TEMPLATE_AND_DP4A   : `ov_saw_regq_hottail_scan` adds 6th template parameter
                                `bool Cold16Fast = false`; relaxes `kUseColdDp4a` to
                                `ColdDp4a && (!Selected || Cold16Fast) && !QrSmem`;
                                quantizes `q16 = ov_saw_quant_q128_u16_pair(qh, scale)` once
                                before the `Selected=true` loop when `Cold16Fast && kUseColdDp4a`.
  R5 SELECTED_COLD16_ALL16    : `Selected=true` loop becomes `for (int base = begin; base < sa.end; )`.
                                When `Cold16Fast && base + Tile <= sa.end`, wave 0 runs
                                `__all_sync(0xffffffffu, lane_ok)` verifying EVERY lane in `[0, Tile)`:
                                `p0 >= 0`, 64-bit `int64_t(pi) == int64_t(p0) + int64_t(lane)`,
                                and 64-bit `(int64_t(p0) + int64_t(Tile - 1)) < sa.sel_cold_end`,
                                publishes via reused `__shared__ int s_is_last` (0 extra SMEM),
                                followed by a convergent CTA `__syncthreads()` outside `if (wave == 0)`.
  R6 COLD16_FAST_AND_ADVANCE  : When `s_is_last != 0`, runs Tile=16 (2xSubTile=8) `smem_u.cold`
                                path (both `kUseColdDp4a` and FP32 `ov_saw_dot_s4_f4_half`) and
                                advances `base += Tile; continue;`; otherwise runs HotTile=4
                                path and advances `base += count;`, with convergent trailing
                                `__syncthreads()` on both arms (zero `s_is_last` WAR hazard).
  R7 HOT_KERNEL_DISPATCH      : `ov_saw_selected_hot` becomes
                                `template<bool ColdDp4a = false, bool Cold16Fast = false>`,
                                preserves `ov_saw_regq_hottail_scan<true>(...)` when
                                `!Cold16Fast && !ColdDp4a` (legacy audit parity), and
                                `ov_launch_saw4_selected_hot_tail_musa` dispatches exact 2x2
                                combinations: `(1,1)-><true,true>`, `(1,0)-><false,true>`,
                                `(0,0|1)-><false,false>`.
  R8 MUSA_HARDWARE_INVARIANTS : 0 extra `__shared__` variables in `ov_saw_regq_hottail_scan`,
                                0 divergent `__syncthreads()`, 0 `__shfl_down_sync`,
                                0 `atomicAdd` in `Selected=true` path (`kSplit`).

Verification Pillars:
  1. Preprocessor-aware (`MUSA=1` / `MUSA=0`) structural & hardware-redline static auditor.
  2. Real `g++ -O2 -std=c++17` compiled subprocess CCT for `HERD_MUSA_QSA_SELECTED_COLD16`
     and `ov_launch_saw4_selected_hot_tail_musa` / `attend_selected_turbo3` routing.
  3. High-fidelity compiled C++17 128-thread mathematical & semantic oracle comparing
     `Selected=true` cold16 fast path (both FP32 and ColdDp4a) against reference per-key
     exact online softmax across adversarial CCT witnesses (mid-tile corruption, INT32_MAX
     overflow, `sel_cold_end` off-by-one, irregular hot->cold16->hot transitions,
     non-multiple-of-16 tails, all-negative sentinels, and 32-split b2_2200 end-to-end).
  4. Heterogeneous Golden self-test (0 false positives) + 15 single-fault adversarial mutants
     proven 100% killed.
"""

from __future__ import annotations

import os
import pathlib
import re
import subprocess
import tempfile
import unittest
from typing import Dict, List, Optional, Sequence, Tuple

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
SRC_ATTN_HIP = REPO_ROOT / "features" / "turboquant-kv" / "src" / "attention_overhaul.hip"


# =============================================================================
# 1. Comment-Safe C++ Lexer, Conditional Preprocessor & Balanced Extractors
# =============================================================================


def strip_cpp_comments_preserve_strings(src: str) -> str:
    """Strip // and /* */ comments while preserving string/char literals and newlines."""
    out: List[str] = []
    i = 0
    n = len(src)
    while i < n:
        ch = src[i]
        if ch in ('"', "'"):
            quote = ch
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
                if c == quote:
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


def preprocess_musa_conditionals(src: str, musa_build: bool) -> str:
    """Evaluate #if defined(__MUSA_BUILD__) / #ifdef __MUSA_BUILD__ / #ifndef __MUSA_BUILD__
    directives while leaving unrelated #if blocks intact.
    """
    lines = src.splitlines(keepends=True)
    out: List[str] = []
    # Each stack item: (is_musa_cond, active_branch, seen_true, parent_active)
    stack: List[Tuple[bool, bool, bool, bool]] = []

    def cur_active() -> bool:
        return all(item[1] for item in stack)

    re_if = re.compile(r"^\s*#\s*(if|ifdef|ifndef)\b(.*)$")
    re_elif = re.compile(r"^\s*#\s*elif\b(.*)$")
    re_else = re.compile(r"^\s*#\s*else\b")
    re_endif = re.compile(r"^\s*#\s*endif\b")

    def eval_musa_expr(kind: str, expr: str) -> Optional[bool]:
        s = expr.strip()
        if kind == "ifdef" and s == "__MUSA_BUILD__":
            return musa_build
        if kind == "ifndef" and s == "__MUSA_BUILD__":
            return not musa_build
        if kind == "if":
            if re.fullmatch(r"defined\s*\(\s*__MUSA_BUILD__\s*\)", s):
                return musa_build
            if re.fullmatch(r"!\s*defined\s*\(\s*__MUSA_BUILD__\s*\)", s):
                return not musa_build
        return None

    for line in lines:
        m = re_if.match(line)
        if m:
            kind, expr = m.group(1), m.group(2)
            parent = cur_active()
            val = eval_musa_expr(kind, expr)
            if val is not None:
                active = parent and val
                stack.append((True, active, val, parent))
                continue
            stack.append((False, parent, True, parent))
            if parent:
                out.append(line)
            continue

        m = re_elif.match(line)
        if m and stack:
            is_musa, _, seen_true, parent = stack.pop()
            if is_musa:
                val = eval_musa_expr("if", m.group(1))
                cond = (not seen_true) and (bool(val) if val is not None else False)
                stack.append((True, parent and cond, seen_true or cond, parent))
                continue
            stack.append((False, parent, True, parent))
            if parent:
                out.append(line)
            continue

        if re_else.match(line) and stack:
            is_musa, _, seen_true, parent = stack.pop()
            if is_musa:
                cond = not seen_true
                stack.append((True, parent and cond, True, parent))
                continue
            stack.append((False, parent, True, parent))
            if parent:
                out.append(line)
            continue

        if re_endif.match(line) and stack:
            is_musa, _, _, parent = stack.pop()
            if is_musa:
                continue
            if parent:
                out.append(line)
            continue

        if cur_active():
            out.append(line)

    return "".join(out)


def find_matching_delim(src: str, open_pos: int, open_ch: str, close_ch: str) -> int:
    """Return index of matching close_ch for open_ch at open_pos, skipping literals."""
    depth = 0
    i = open_pos
    n = len(src)
    while i < n:
        ch = src[i]
        if ch in ('"', "'"):
            q = ch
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
        if ch == open_ch:
            depth += 1
        elif ch == close_ch:
            depth -= 1
            if depth == 0:
                return i
        i += 1
    return -1


def extract_function_def(src: str, name: str) -> Optional[Tuple[str, str, str]]:
    """Extract (template_header, full_function_text, body_inside_braces) for `name`.

    Matches definitions (with `{...}` body) rather than forward declarations or calls.
    Supports `__launch_bounds__(...)` both before and after the return type.
    """
    qual = (
        r"(?:static|inline|__global__|__device__|__host__|__forceinline__|constexpr|"
        r"__launch_bounds__\s*\([^)]*\)|__attribute__\s*\(\([^)]*\)\))"
    )
    pat = re.compile(
        r"(?:template\s*<[^;{}>]*(?:<[^;{}>]*>[^;{}>]*)*>\s*)?"
        + r"(?:" + qual + r"\s+)*"
        r"(?:void|bool|int|float|uint4|size_t|int64_t)\s+"
        + r"(?:" + qual + r"\s+)*"
        + re.escape(name)
        + r"\s*\(",
        re.S,
    )
    for m in pat.finditer(src):
        paren_open = m.end() - 1
        paren_close = find_matching_delim(src, paren_open, "(", ")")
        if paren_close < 0:
            continue
        # Skip trailing qualifiers (noexcept, const, etc.) up to '{' or ';'
        j = paren_close + 1
        while j < len(src) and src[j] not in "{;":
            j += 1
        if j >= len(src) or src[j] != "{":
            continue
        brace_close = find_matching_delim(src, j, "{", "}")
        if brace_close < 0:
            continue
        full_text = src[m.start() : brace_close + 1]
        tpl_m = re.match(r"^\s*template\s*<((?:[^<>]|<[^<>]*>)*)>", full_text, re.S)
        tpl_hdr = tpl_m.group(1).strip() if tpl_m else ""
        body = src[j + 1 : brace_close]
        return tpl_hdr, full_text, body
    return None


def split_top_level(text: str, sep: str = ",") -> List[str]:
    """Split text on `sep` at nesting depth 0 across (), <>, {}, []."""
    parts: List[str] = []
    buf: List[str] = []
    d_par = d_ang = d_brc = d_brk = 0
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if ch in ('"', "'"):
            q = ch
            buf.append(ch)
            i += 1
            while i < n:
                buf.append(text[i])
                if text[i] == "\\" and i + 1 < n:
                    buf.append(text[i + 1])
                    i += 2
                    continue
                if text[i] == q:
                    i += 1
                    break
                i += 1
            continue
        if ch == "(":
            d_par += 1
        elif ch == ")":
            d_par = max(0, d_par - 1)
        elif ch == "<":
            d_ang += 1
        elif ch == ">":
            d_ang = max(0, d_ang - 1)
        elif ch == "{":
            d_brc += 1
        elif ch == "}":
            d_brc = max(0, d_brc - 1)
        elif ch == "[":
            d_brk += 1
        elif ch == "]":
            d_brk = max(0, d_brk - 1)
        elif ch == sep and d_par == 0 and d_ang == 0 and d_brc == 0 and d_brk == 0:
            parts.append("".join(buf).strip())
            buf = []
            i += 1
            continue
        buf.append(ch)
        i += 1
    tail = "".join(buf).strip()
    if tail:
        parts.append(tail)
    return parts


def extract_selected_branch(scan_body: str) -> Optional[str]:
    """Extract the `else { ... }` branch of `if constexpr (!Selected) { ... } else { ... }`."""
    m = re.search(r"if\s+constexpr\s*\(\s*!\s*Selected\s*\)\s*\{", scan_body)
    if not m:
        return None
    if_close = find_matching_delim(scan_body, m.end() - 1, "{", "}")
    if if_close < 0:
        return None
    rest = scan_body[if_close + 1 :]
    em = re.match(r"\s*else\s*\{", rest)
    if not em:
        return None
    else_open = if_close + 1 + em.end() - 1
    else_close = find_matching_delim(scan_body, else_open, "{", "}")
    if else_close < 0:
        return None
    return scan_body[else_open + 1 : else_close]


def find_divergent_syncthreads(code_block: str) -> List[str]:
    """Walk nested `if (...) { ... }` blocks and flag any `__syncthreads()` nested under
    a non-CTA-uniform predicate (referencing wave/tid/lane/threadIdx/l16/i0/sub/h).
    Also flags single-statement `if (non_uniform) __syncthreads();`.
    """
    non_uniform_tok = re.compile(
        r"\b(?:wave|tid|lane|threadIdx|l16|i0|sub|half_id|hh)\b"
    )
    violations: List[str] = []

    # First check single-statement `if (cond) __syncthreads();`
    for m in re.finditer(r"\bif\s*\(", code_block):
        if re.match(r"^\s*constexpr\b", code_block[m.start() + 2 :]):
            continue
        p_close = find_matching_delim(code_block, m.end() - 1, "(", ")")
        if p_close < 0:
            continue
        cond = code_block[m.end() : p_close]
        if not non_uniform_tok.search(cond):
            continue
        after = code_block[p_close + 1 :].lstrip()
        if after.startswith("{"):
            b_open = code_block.find("{", p_close + 1)
            b_close = find_matching_delim(code_block, b_open, "{", "}")
            if b_close > b_open:
                inner = code_block[b_open + 1 : b_close]
                if "__syncthreads" in inner:
                    violations.append(f"__syncthreads() inside non-uniform if ({cond.strip()})")
        else:
            stmt_end = after.find(";")
            stmt = after[:stmt_end] if stmt_end >= 0 else after[:80]
            if "__syncthreads" in stmt:
                violations.append(f"__syncthreads() in single-stmt non-uniform if ({cond.strip()})")
    return violations


# =============================================================================
# 2. Structural & Hardware-Redline Auditor (R1, R2, R3, R4, R5, R6, R7, R8)
# =============================================================================


def audit_cdm13d_source(raw_src: str) -> List[str]:
    """Audit raw `attention_overhaul.hip` source against all CDM-13D contracts (R1..R8)."""
    errs: List[str] = []
    clean = strip_cpp_comments_preserve_strings(raw_src)
    musa_src = preprocess_musa_conditionals(clean, musa_build=True)
    non_musa_src = preprocess_musa_conditionals(clean, musa_build=False)

    # --- R1: ov_saw_selected_merge<Parts, Workers = Parts> ---
    merge_def = extract_function_def(musa_src, "ov_saw_selected_merge")
    if merge_def is None:
        errs.append("R1_MERGE_MISSING: ov_saw_selected_merge definition not found")
    else:
        tpl_hdr, _, merge_body = merge_def
        tparams = split_top_level(tpl_hdr)
        if len(tparams) != 2:
            errs.append(
                f"R1_MERGE_WORKERS_TEMPLATE: expected 2 template params "
                f"`int Parts, int Workers = Parts`, got `{tpl_hdr}`"
            )
        else:
            if not re.fullmatch(r"int\s+Parts", tparams[0]):
                errs.append(f"R1_MERGE_PARAM0: expected `int Parts`, got `{tparams[0]}`")
            if not re.fullmatch(r"int\s+Workers\s*=\s*Parts", tparams[1]):
                errs.append(
                    f"R1_MERGE_PARAM1: expected `int Workers = Parts`, got `{tparams[1]}`"
                )
        if not re.search(r"\bov_saw_skinny_merge_row\s*<\s*Parts\s*,\s*Workers\s*>", merge_body):
            errs.append(
                "R1_MERGE_DELEGATE_MISSING_WORKERS: ov_saw_selected_merge must forward "
                "`ov_saw_skinny_merge_row<Parts, Workers>(...)`"
            )

    # --- R2: MUSA 128T <4, 2> cliff fix at BOTH call sites + non-MUSA <1> 64T intact ---
    for site in ("attend_selected_turbo3", "ov_launch_saw4_selected_hot_tail_musa"):
        f_musa = extract_function_def(musa_src, site)
        if f_musa is None:
            errs.append(f"R2_SITE_MISSING: `{site}` not found under __MUSA_BUILD__")
            continue
        _, _, sbody = f_musa
        launches = re.findall(
            r"ov_saw_selected_merge\s*<([^>]+)>\s*<<<([^>]+)>>>", sbody
        )
        if not launches:
            errs.append(f"R2_NO_MERGE_LAUNCH: `{site}` has no ov_saw_selected_merge launch")
            continue
        has_4_2_128 = False
        for targs_s, cfg_s in launches:
            targs = [a.strip() for a in split_top_level(targs_s)]
            cfg = [a.strip() for a in split_top_level(cfg_s)]
            threads = cfg[1] if len(cfg) >= 2 else ""
            if targs == ["4", "2"] and threads == "128":
                has_4_2_128 = True
            if targs == ["4"] or threads == "256":
                errs.append(
                    f"R2_MUSA_SMEM_CLIFF_VIOLATION: `{site}` still launches "
                    f"ov_saw_selected_merge<{targs_s}><<<{cfg_s}>>> (>3072 B SMEM cliff)"
                )
        if not has_4_2_128:
            errs.append(
                f"R2_MISSING_MERGE_4_2_128: `{site}` under __MUSA_BUILD__ must launch "
                f"ov_saw_selected_merge<4, 2><<<dim3(heads, n), 128, 0, st>>>"
            )

    f_non_musa = extract_function_def(non_musa_src, "attend_selected_turbo3")
    if f_non_musa is None:
        errs.append("R2_NON_MUSA_SITE_MISSING: attend_selected_turbo3 missing in non-MUSA build")
    else:
        _, _, nm_body = f_non_musa
        if not re.search(
            r"ov_saw_selected_merge\s*<\s*1\s*>\s*<<<\s*dim3\s*\(\s*heads\s*,\s*n\s*\)\s*,\s*64\s*,\s*0\s*,\s*st\s*>>>",
            nm_body,
        ):
            errs.append(
                "R2_NON_MUSA_CONTRACT_BROKEN: non-MUSA attend_selected_turbo3 must keep "
                "`ov_saw_selected_merge<1><<<dim3(heads, n), 64, 0, st>>>`"
            )

    # --- R3: HERD_MUSA_QSA_SELECTED_COLD16 helper presence ---
    env_def = extract_function_def(musa_src, "ov_musa_qsa_selected_cold16_enabled")
    if env_def is None:
        errs.append(
            "R3_ENV_HELPER_MISSING: `ov_musa_qsa_selected_cold16_enabled()` not found under __MUSA_BUILD__"
        )
    else:
        _, _, ebody = env_def
        if '"HERD_MUSA_QSA_SELECTED_COLD16"' not in ebody:
            errs.append("R3_ENV_NAME_MISSING: helper does not read `HERD_MUSA_QSA_SELECTED_COLD16`")
        if "abort" not in ebody:
            errs.append("R3_ENV_NOT_FAILCLOSED: helper must call `std::abort()` on invalid env value")

    # --- R4, R5, R6, R8: ov_saw_regq_hottail_scan ---
    scan_def = extract_function_def(musa_src, "ov_saw_regq_hottail_scan")
    if scan_def is None:
        errs.append("R4_SCAN_MISSING: `ov_saw_regq_hottail_scan` not found")
    else:
        scan_tpl, scan_full, scan_body = scan_def
        stparams = split_top_level(scan_tpl)
        if len(stparams) < 6 or not re.fullmatch(r"bool\s+Cold16Fast\s*=\s*false", stparams[5]):
            errs.append(
                f"R4_SCAN_TEMPLATE_COLD16FAST: expected 6th template param "
                f"`bool Cold16Fast = false`, got `{scan_tpl}`"
            )

        # R4: kUseColdDp4a must allow Selected && Cold16Fast
        dp4a_m = re.search(r"constexpr\s+bool\s+kUseColdDp4a\s*=\s*([^;]+);", scan_body)
        if not dp4a_m:
            errs.append("R4_KUSE_DP4A_MISSING: `kUseColdDp4a` declaration missing")
        else:
            expr = re.sub(r"\s+", "", dp4a_m.group(1))
            if "Cold16Fast" not in expr:
                errs.append(
                    f"R4_KUSE_DP4A_BLOCKS_SELECTED: `kUseColdDp4a = {dp4a_m.group(1).strip()}` "
                    "still hardcodes `!Selected` without `Cold16Fast`"
                )
            if "ColdDp4a" not in expr or "!QrSmem" not in expr:
                errs.append(
                    f"R4_KUSE_DP4A_BROKEN_GUARDS: `kUseColdDp4a = {dp4a_m.group(1).strip()}` "
                    "must retain `ColdDp4a` and `!QrSmem`"
                )

        # R8: Zero extra __shared__ declarations in ov_saw_regq_hottail_scan
        # Exact original set: smem_u, shrink, s_ts, sq, s_is_last, s_args (6 declarations).
        shared_decls = re.findall(r"\b__shared__\b", scan_body)
        if len(shared_decls) > 6:
            errs.append(
                f"R8_EXTRA_SMEM_VAR: `ov_saw_regq_hottail_scan` has {len(shared_decls)} "
                "__shared__ declarations (expected <= 6; must reuse `s_is_last` & `smem_u.cold` "
                "for 0 B extra SMEM)"
            )

        # R8: No __shfl_down_sync anywhere in scan or merge
        if "__shfl_down_sync" in scan_full or "__shfl_down(" in scan_full:
            errs.append("R8_BANNED_SHFL_DOWN: `__shfl_down_sync` is forbidden on MTT S80")

        sel_branch = extract_selected_branch(scan_body)
        if sel_branch is None:
            errs.append("R5_SELECTED_BRANCH_MISSING: could not locate Selected=true branch")
        else:
            # R8: Selected branch must have zero atomics and zero divergent __syncthreads()
            if re.search(r"\batomic\w*\s*\(", sel_branch):
                errs.append("R8_SELECTED_ATOMIC: Selected=true branch must stay strictly 0-atomic")
            div_errs = find_divergent_syncthreads(sel_branch)
            for de in div_errs:
                errs.append(f"R8_DIVERGENT_BARRIER: {de}")

            # R4: q16 quantization before loop under Cold16Fast && kUseColdDp4a
            # Accepts both legacy ov_saw_quant_q128_u16_pair(qh, scale) and Wave X3.5 0-shfl
            # ov_saw_quant_q128_u16_pair_smem(qh, scale, s_args.red, tid).
            if not re.search(r"ov_saw_quant_q128_u16_pair(?:_smem)?\s*\(\s*qh\s*,\s*(?:sa\.)?scale\b", sel_branch):
                errs.append(
                    "R4_SELECTED_Q16_QUANT_MISSING: Selected=true branch must quantize "
                    "`q16 = ov_saw_quant_q128_u16_pair[_smem](qh, scale, ...)` for ColdDp4a fast path"
                )

            # R5: Variable-stride loop (not fixed `base += HotTile` in header)
            loop_m = re.search(r"for\s*\(\s*int\s+base\s*=\s*begin\s*;\s*base\s*<\s*sa\.end\s*;([^)]*)\)", sel_branch)
            if not loop_m:
                errs.append(
                    "R5_LOOP_HEADER: expected `for (int base = begin; base < sa.end; )` in Selected branch"
                )
            elif "HotTile" in loop_m.group(1):
                errs.append(
                    f"R5_FIXED_HOTTILE_LOOP_STEP: loop header still hardcodes `{loop_m.group(1).strip()}`"
                )

            # R5: Full Tile-lane verification (allows Wave X2 0-ballot full-Tile loop OR legacy __all_sync;
            # endpoints-only shortcut remains strictly forbidden!).
            if not re.search(r"if\s+constexpr\s*\(\s*Cold16Fast\s*\)", sel_branch):
                errs.append("R5_COLD16FAST_GUARD_MISSING: missing `if constexpr (Cold16Fast)` in Selected branch")
            if not re.search(r"\bbase\s*\+\s*Tile\s*<=\s*sa\.end\b", sel_branch):
                errs.append("R5_END_BOUND_MISSING: missing `base + Tile <= sa.end` guard")
            has_all_sync = bool(re.search(r"__all_sync\s*\(\s*0xffffffffu?\s*,", sel_branch))
            has_full_tile_loop = bool(
                re.search(r"for\s*\(\s*int\s+(\w+)\s*=\s*0\s*;\s*\1\s*<\s*Tile\s*;\s*\+\+\1\s*\)", sel_branch)
                and re.search(r"sel_p\s*\[\s*base\s*\+\s*\w+\s*\]", sel_branch)
            )
            if not (has_all_sync or has_full_tile_loop):
                errs.append(
                    "R5_ALL_SYNC_MISSING: must verify all 16 lanes via `__all_sync(0xffffffffu, ...)` "
                    "or full 0-ballot `for (int k = 0; k < Tile; ++k)` loop (endpoints-only check is forbidden)"
                )
            if not re.search(r"\bs_is_last\s*=", sel_branch):
                errs.append("R5_REUSE_S_IS_LAST_MISSING: must publish probe verdict through reused `s_is_last`")

            # R5: 64-bit overflow-safe cold16 probe checks.
            # Supports two strictly verified modes:
            #   (A) Contiguous-16 mode (CDM-13D): 64-bit contiguity + `(int64_t(p0) + (Tile-1)) < sa.sel_cold_end`
            #   (B) Gather-any-16 mode (CDM-15B Cold16Any): every lane checks `pi >= 0 && int64_t(pi) < sa.sel_cold_end`
            #       AND all 4 K/V code & scale inner loads explicitly gather via `sel_p[base + sub_off + ...]`.
            gather_loads = re.findall(r"sel_p\s*\[\s*base\s*\+\s*sub_off\s*\+", sel_branch)
            has_64_per_lane_cold = bool(
                re.search(
                    r"\bpi\s*>=\s*0\s*&&\s*(?:int64_t\s*\(\s*pi\s*\)|static_cast<int64_t>\s*\(\s*pi\s*\))\s*<\s*sa\.sel_cold_end",
                    sel_branch,
                )
                or re.search(
                    r"\bint64_t\s+pi\s*=.*?pi\s*>=\s*0\s*&&\s*pi\s*<\s*sa\.sel_cold_end",
                    sel_branch,
                    re.S,
                )
            )
            is_cold16_any = (len(gather_loads) >= 4) and has_64_per_lane_cold

            if not is_cold16_any:
                i64_base_vars = re.findall(
                    r"\bint64_t\s+(\w+)\s*=\s*(?:static_cast<int64_t>\s*\()?\s*sel_p\s*\[\s*base\s*\]",
                    sel_branch,
                )
                has_64_contig = bool(
                    re.search(
                        r"(?:int64_t\s*\([^)]+\)|static_cast<int64_t>\s*\([^)]+\))\s*==\s*"
                        r"(?:int64_t\s*\([^)]+\)|static_cast<int64_t>\s*\([^)]+\))\s*\+\s*"
                        r"(?:(?:int64_t|static_cast<int64_t>)\s*\()?\s*lane",
                        sel_branch,
                    )
                    or re.search(
                        r"(?:int64_t\s*\([^)]+\)|static_cast<int64_t>\s*\([^)]+\))\s*\+\s*"
                        r"(?:int64_t|static_cast<int64_t>)\s*\(\s*lane\s*\)",
                        sel_branch,
                    )
                    or any(
                        re.search(
                            rf"==\s*{re.escape(v)}\s*\+\s*(?:(?:int64_t|static_cast<int64_t>)\s*\()?\s*lane",
                            sel_branch,
                        )
                        for v in i64_base_vars
                    )
                )
                has_64_cold_end = bool(
                    re.search(
                        r"(?:int64_t\s*\([^)]+\)|static_cast<int64_t>\s*\([^)]+\))\s*\+\s*"
                        r"(?:(?:int64_t|static_cast<int64_t>)\s*\()?\s*\(?\s*Tile\s*-\s*1\s*\)?\s*\)?\s*\)?\s*<\s*sa\.sel_cold_end",
                        sel_branch,
                    )
                    or any(
                        re.search(
                            rf"\b{re.escape(v)}\s*\+\s*(?:(?:int64_t|static_cast<int64_t>)\s*\()?\s*\(?\s*Tile\s*-\s*1\s*\)?\s*\)?\s*\)?\s*<\s*sa\.sel_cold_end",
                            sel_branch,
                        )
                        for v in i64_base_vars
                    )
                )
                if not has_64_contig:
                    errs.append(
                        "R5_INT64_CONTIG_MISSING: lane contiguity check must use 64-bit `int64_t` "
                        "arithmetic (`int64_t(pi) == int64_t(p0) + int64_t(lane)` or `const int64_t p0 = sel_p[base];`)"
                    )
                if not has_64_cold_end:
                    errs.append(
                        "R5_INT64_COLD_END_MISSING: cold-end bound must use 64-bit `int64_t` "
                        "arithmetic (`(int64_t(p0) + int64_t(Tile - 1)) < sa.sel_cold_end`) to prevent INT32_MAX overflow"
                    )
            # Detect endpoints-only shortcut explicitly
            if re.search(r"sel_p\s*\[\s*base\s*\+\s*(?:Tile\s*-\s*1|15)\s*\]", sel_branch):
                errs.append(
                    "R5_ENDPOINTS_SHORTCUT_DETECTED: found `sel_p[base + Tile - 1]` / `sel_p[base + 15]` "
                    "endpoint shortcut; must validate every lane `sel_p[base + lane]` via `__all_sync`"
                )

            # R5: Convergent __syncthreads() must occur AFTER `s_is_last = ...` write and BEFORE reading `s_is_last`
            write_m = re.search(r"\bs_is_last\s*=", sel_branch)
            if write_m:
                after_w = sel_branch[write_m.end() :]
                sync_pos = after_w.find("__syncthreads()")
                read_m = re.search(r"\bs_is_last\b", after_w)
                if sync_pos < 0 or (read_m and read_m.start() < sync_pos):
                    errs.append(
                        "R5_BARRIER_ORDER: missing convergent `__syncthreads()` between writing "
                        "`s_is_last` in wave 0 and reading `s_is_last` across all waves"
                    )

            # R6: Tile=16 cold fast path uses smem_u.cold, supports both ColdDp4a and FP32,
            # advances `base += Tile` and HotTile path advances `base += count`
            if "smem_u.cold.sk" not in sel_branch or "smem_u.cold.weights" not in sel_branch:
                errs.append("R6_COLD_SMEM_PATH_MISSING: Selected fast path must use `smem_u.cold.{sk,weights}`")
            if "ov_saw_dot_u4_dp4a_half" not in sel_branch or "ov_saw_xor_and_sum_u4" not in sel_branch:
                errs.append("R6_COLD_DP4A_PATH_MISSING: Selected fast path must support `kUseColdDp4a`")
            if "ov_saw_dot_s4_f4_half" not in sel_branch:
                errs.append("R6_COLD_FP32_PATH_MISSING: Selected fast path must support FP32 `ov_saw_dot_s4_f4_half`")
            if not re.search(r"\bbase\s*\+=\s*Tile\s*;", sel_branch):
                errs.append("R6_BASE_ADVANCE_TILE_MISSING: fast cold16 arm must advance `base += Tile;`")
            if not re.search(r"\bbase\s*\+=\s*(?:count|HotTile)\s*;", sel_branch):
                errs.append("R6_BASE_ADVANCE_COUNT_MISSING: HotTile fallback arm must advance `base += count;` (or `base += HotTile;`)")

    # --- R7: ov_saw_selected_hot template & legacy parity ---
    hot_def = extract_function_def(musa_src, "ov_saw_selected_hot")
    if hot_def is None:
        errs.append("R7_SELECTED_HOT_MISSING: `ov_saw_selected_hot` not found")
    else:
        htpl, hfull, hbody = hot_def
        htparams = split_top_level(htpl)
        if len(htparams) != 2 or not (
            re.fullmatch(r"bool\s+ColdDp4a\s*=\s*false", htparams[0])
            and re.fullmatch(r"bool\s+Cold16Fast\s*=\s*false", htparams[1])
        ):
            errs.append(
                f"R7_SELECTED_HOT_TEMPLATE: expected `template<bool ColdDp4a = false, bool Cold16Fast = false>`, "
                f"got `{htpl}`"
            )
        if "ov_saw_regq_hottail_scan<true>(" not in re.sub(r"\s+", "", hbody):
            errs.append(
                "R7_LEGACY_AUDIT_PARITY_MISSING: `ov_saw_selected_hot` must keep "
                "`ov_saw_regq_hottail_scan<true>(...)` in `!Cold16Fast && !ColdDp4a` branch "
                "(required by legacy musa_wave_m3_o04 / m4a tests)"
            )
        if not re.search(
            r"ov_saw_regq_hottail_scan\s*<\s*true\s*,\s*QsaFuseMode::kSplit\s*,\s*false\s*,\s*ColdDp4a\s*,\s*0\s*,\s*Cold16Fast\s*>",
            hbody,
        ):
            errs.append(
                "R7_SELECTED_HOT_FORWARD_MISSING: `ov_saw_selected_hot` must forward "
                "`ov_saw_regq_hottail_scan<true, QsaFuseMode::kSplit, false, ColdDp4a, 0, Cold16Fast>(...)`"
            )
        if "__shfl_down_sync" in hfull:
            errs.append("R8_BANNED_SHFL_DOWN: `__shfl_down_sync` found in ov_saw_selected_hot")

    return errs


# =============================================================================
# 3. Real g++ -std=c++17 Subprocess Harnesses (R2, R3, R7)
# =============================================================================


def rewrite_kernel_launches_for_host(body: str) -> str:
    """Rewrite `kernel<T...><<<grid, block, smem, st>>>(args)` to
    `kernel_launch<T...>(grid, block, smem, st, args)` for host g++ execution.
    """
    out: List[str] = []
    i = 0
    n = len(body)
    pat = re.compile(r"\b(ov_saw_selected_hot|ov_saw_selected_merge|ov_saw_selected|ov_split_selected|ov_merge)\b")
    while i < n:
        m = pat.search(body, i)
        if not m:
            out.append(body[i:])
            break
        kname = m.group(1)
        j = m.end()
        while j < n and body[j].isspace():
            j += 1
        targs = ""
        if j < n and body[j] == "<" and not body[j : j + 3] == "<<<":
            t_close = find_matching_delim(body, j, "<", ">")
            if t_close > j:
                targs = body[j : t_close + 1]
                j = t_close + 1
                while j < n and body[j].isspace():
                    j += 1
        if body[j : j + 3] != "<<<":
            out.append(body[i : m.end()])
            i = m.end()
            continue
        cfg_end = body.find(">>>", j + 3)
        if cfg_end < 0:
            out.append(body[i:])
            break
        cfg_str = body[j + 3 : cfg_end].strip()
        p = cfg_end + 3
        while p < n and body[p].isspace():
            p += 1
        if p >= n or body[p] != "(":
            out.append(body[i : cfg_end + 3])
            i = cfg_end + 3
            continue
        p_close = find_matching_delim(body, p, "(", ")")
        if p_close < 0:
            out.append(body[i:])
            break
        args_str = body[p + 1 : p_close].strip()
        out.append(body[i : m.start()])
        out.append(f"{kname}_launch{targs}({cfg_str}, {args_str})")
        i = p_close + 1
    return "".join(out)


def run_env_failclosed_cct(raw_src: str) -> List[str]:
    """Compile extracted `ov_musa_qsa_selected_cold16_enabled()` with g++ -std=c++17
    and verify 10 CCT env witnesses in real subprocesses (fail-closed abort on invalid).
    """
    clean = strip_cpp_comments_preserve_strings(raw_src)
    musa_src = preprocess_musa_conditionals(clean, musa_build=True)
    env_def = extract_function_def(musa_src, "ov_musa_qsa_selected_cold16_enabled")
    if env_def is None:
        return ["R3_CCT_NO_FUNC: ov_musa_qsa_selected_cold16_enabled not found"]

    _, full_fn, _ = env_def
    cpp = f"""
#include <cstdio>
#include <cstdlib>
#include <cstring>

{full_fn}

int main() {{
    const bool en = ov_musa_qsa_selected_cold16_enabled();
    std::printf("%d\\n", en ? 1 : 0);
    return 0;
}}
"""
    errs: List[str] = []
    # Table-driven CCT witness matrix: (env_value_or_None, expected_result_or_"ABORT")
    cases: List[Tuple[Optional[str], str]] = [
        (None, "1"),
        ("", "1"),
        ("1", "1"),
        ("0", "0"),
        ("2", "ABORT"),
        ("true", "ABORT"),
        ("false", "ABORT"),
        ("01", "ABORT"),
        ("-1", "ABORT"),
        ("1 ", "ABORT"),
    ]
    with tempfile.TemporaryDirectory(prefix="cdm13d_env_") as td:
        src_p = pathlib.Path(td) / "env_test.cpp"
        bin_p = pathlib.Path(td) / "env_test"
        src_p.write_text(cpp, encoding="utf-8")
        c = subprocess.run(
            ["g++", "-O2", "-std=c++17", str(src_p), "-o", str(bin_p)],
            capture_output=True,
            text=True,
        )
        if c.returncode != 0:
            return [f"R3_CCT_COMPILE_FAIL:\n{c.stderr}"]
        for val, expect in cases:
            env = dict(os.environ)
            if val is None:
                env.pop("HERD_MUSA_QSA_SELECTED_COLD16", None)
            else:
                env["HERD_MUSA_QSA_SELECTED_COLD16"] = val
            r = subprocess.run([str(bin_p)], env=env, capture_output=True, text=True)
            if expect == "ABORT":
                if r.returncode == 0:
                    errs.append(
                        f"R3_CCT_NO_ABORT: HERD_MUSA_QSA_SELECTED_COLD16={val!r} "
                        f"returned rc=0 stdout={r.stdout.strip()!r} (expected non-zero abort)"
                    )
                elif not r.stderr.strip():
                    errs.append(
                        f"R3_CCT_SILENT_ABORT: HERD_MUSA_QSA_SELECTED_COLD16={val!r} "
                        "aborted without stderr diagnostic"
                    )
            else:
                if r.returncode != 0 or r.stdout.strip() != expect:
                    errs.append(
                        f"R3_CCT_MISMATCH: HERD_MUSA_QSA_SELECTED_COLD16={val!r} "
                        f"-> rc={r.returncode} out={r.stdout.strip()!r} (expected rc=0 out={expect!r})"
                    )
    return errs


def run_launcher_dispatch_cct(raw_src: str) -> List[str]:
    """Compile extracted `ov_launch_saw4_selected_hot_tail_musa` + `attend_selected_turbo3`
    (with MUSA=1) using g++ -std=c++17 and verify 2x2 env dispatch, merge<4,2> 128T cliff,
    null hot-tail fallback, chunking, and invalid-shape throws.
    """
    clean = strip_cpp_comments_preserve_strings(raw_src)
    musa_src = preprocess_musa_conditionals(clean, musa_build=True)

    fn_cold16 = extract_function_def(musa_src, "ov_musa_qsa_selected_cold16_enabled")
    fn_dp4a = extract_function_def(musa_src, "ov_musa_qsa_cold_dp4a_enabled")
    fn_turbo3 = extract_function_def(musa_src, "attend_selected_turbo3")
    fn_hot = extract_function_def(musa_src, "ov_launch_saw4_selected_hot_tail_musa")

    missing = [
        name
        for name, fn in [
            ("ov_musa_qsa_selected_cold16_enabled", fn_cold16),
            ("ov_musa_qsa_cold_dp4a_enabled", fn_dp4a),
            ("attend_selected_turbo3", fn_turbo3),
            ("ov_launch_saw4_selected_hot_tail_musa", fn_hot),
        ]
        if fn is None
    ]
    if missing:
        return [f"R7_CCT_MISSING_FUNCS: {', '.join(missing)}"]

    turbo3_rewritten = rewrite_kernel_launches_for_host(fn_turbo3[1])
    hot_rewritten = rewrite_kernel_launches_for_host(fn_hot[1])

    cpp = f"""
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

using hipStream_t = void*;
struct dim3 {{
    unsigned x = 1, y = 1, z = 1;
    dim3(unsigned a = 1, unsigned b = 1, unsigned c = 1) : x(a), y(b), z(c) {{}}
}};

enum class KvCodec {{ kSaw4K4V = 0, kOther = 1 }};
static constexpr int kHeadsPerKvMax = 8;
static constexpr int kRecord = 258;
static constexpr int kSkinnySplits = 256;

static int saw_splits(int room, int capacity) {{
    const int requested = (room - 1) / 64 + 1;
    const int capped = requested < kSkinnySplits ? requested : kSkinnySplits;
    return capped < capacity ? capped : capacity;
}}
static int ov_splits_for(int cap) {{ return std::max(1, std::min(32, (cap + 63) / 64)); }}
static void ov_check(const char*) {{}}

struct Event {{
    std::string kind;
    int a = 0, b = 0, threads = 0, splits = 0, first = 0, n = 0;
}};
static std::vector<Event> g_events;

template<bool ColdDp4a = false, bool Cold16Fast = false>
static void ov_saw_selected_hot_launch(
    dim3 grid, int threads, size_t, hipStream_t,
    const float*, const uint8_t*, const uint16_t*, const uint8_t*, const uint16_t*,
    const uint16_t*, const uint16_t*, const int32_t*, const int32_t*, int,
    int64_t, int, const long long*, float*, int, int, int first, int splits, int, float) {{
    g_events.push_back({{"hot", ColdDp4a ? 1 : 0, Cold16Fast ? 1 : 0, threads, splits, first, int(grid.z)}});
}}

template<int Parts, int Workers = Parts>
static void ov_saw_selected_merge_launch(
    dim3 grid, int threads, size_t, hipStream_t,
    const float*, float*, int, int, int first, int splits,
    const float* = nullptr, void* = nullptr, int = 1) {{
    g_events.push_back({{"merge", Parts, Workers, threads, splits, first, int(grid.y)}});
}}

template<bool ColdDp4a = false>
static void ov_saw_selected_launch(
    dim3 grid, int threads, size_t, hipStream_t,
    const float*, const uint8_t*, const uint16_t*, const uint8_t*, const uint16_t*,
    const int32_t*, const int32_t*, int, float*, int, int, int first, int splits, int, float) {{
    g_events.push_back({{"selected", ColdDp4a ? 1 : 0, 0, threads, splits, first, int(grid.z)}});
}}

static void ov_split_selected_launch(
    dim3 grid, int threads, size_t, hipStream_t,
    const float*, const int8_t*, const uint16_t*, const uint8_t*, const uint16_t*,
    int, const int32_t*, const int32_t*, int, float*, int, int, int, int first, int, float) {{
    g_events.push_back({{"split_sel", 0, 0, threads, int(grid.x), first, int(grid.z)}});
}}

static void ov_merge_launch(
    dim3 grid, int threads, size_t, hipStream_t,
    const float*, float*, int, int, int first, int splits, bool) {{
    g_events.push_back({{"ov_merge", 0, 0, threads, splits, first, int(grid.y)}});
}}

{fn_dp4a[1]}
{fn_cold16[1]}
{turbo3_rewritten}
{hot_rewritten}

int main(int argc, char** argv) {{
    const std::string mode = argc > 1 ? argv[1] : "hot";
    const int capacity = argc > 2 ? std::atoi(argv[2]) : 2048;
    const int tokens = argc > 3 ? std::atoi(argv[3]) : 2;
    const int heads = 16, kv_heads = 2;
    const size_t score_floats = size_t(heads) * kRecord * 64 * 4;
    float dummy_f = 0.f;
    int8_t dummy_i8 = 0;
    uint8_t dummy_u8 = 0;
    uint16_t dummy_u16 = 0;
    int32_t dummy_i32 = 0;

    if (mode == "hot") {{
        ov_launch_saw4_selected_hot_tail_musa(
            &dummy_f, &dummy_i8, &dummy_u16, &dummy_u8, &dummy_u16,
            &dummy_u16, &dummy_u16, &dummy_i32, &dummy_i32, capacity,
            2200, tokens, nullptr, &dummy_f, heads, kv_heads, tokens, 0.1f,
            &dummy_f, score_floats, nullptr);
    }} else if (mode == "null_hot") {{
        ov_launch_saw4_selected_hot_tail_musa(
            &dummy_f, &dummy_i8, &dummy_u16, &dummy_u8, &dummy_u16,
            nullptr, nullptr, &dummy_i32, &dummy_i32, capacity,
            2200, tokens, nullptr, &dummy_f, heads, kv_heads, tokens, 0.1f,
            &dummy_f, score_floats, nullptr);
    }} else if (mode == "bad_shape") {{
        try {{
            ov_launch_saw4_selected_hot_tail_musa(
                &dummy_f, &dummy_i8, &dummy_u16, &dummy_u8, &dummy_u16,
                &dummy_u16, &dummy_u16, &dummy_i32, &dummy_i32, 0,
                2200, tokens, nullptr, &dummy_f, heads, kv_heads, tokens, 0.1f,
                &dummy_f, score_floats, nullptr);
            std::printf("NO_THROW\\n");
            return 1;
        }} catch (const std::invalid_argument&) {{
            std::printf("THREW_INVALID_ARG\\n");
            return 0;
        }}
    }}
    for (const auto& e : g_events) {{
        std::printf("%s:%d:%d:%d:%d:%d:%d\\n", e.kind.c_str(), e.a, e.b, e.threads, e.splits, e.first, e.n);
    }}
    return 0;
}}
"""
    errs: List[str] = []
    with tempfile.TemporaryDirectory(prefix="cdm13d_launch_") as td:
        src_p = pathlib.Path(td) / "launch_test.cpp"
        bin_p = pathlib.Path(td) / "launch_test"
        src_p.write_text(cpp, encoding="utf-8")
        c = subprocess.run(
            ["g++", "-O2", "-std=c++17", str(src_p), "-o", str(bin_p)],
            capture_output=True,
            text=True,
        )
        if c.returncode != 0:
            return [f"R7_CCT_COMPILE_FAIL:\n{c.stderr}"]

        # Table-driven 2x2 env x splits dispatch matrix
        # (cold16_env, dp4a_env, mode, capacity, tokens, expected_hot_ab, expected_merge_ab_t)
        matrix = [
            (None, "0", "hot", 2048, 2, (0, 1), (4, 2, 128)),
            ("1", "0", "hot", 2048, 2, (0, 1), (4, 2, 128)),
            ("1", "1", "hot", 2048, 2, (1, 1), (4, 2, 128)),
            ("0", "0", "hot", 2048, 2, (0, 0), (4, 2, 128)),
            # Critical anti-shortcut: COLD16=0 with DP4A=1 MUST NOT leak <true, false>!
            ("0", "1", "hot", 2048, 2, (0, 0), (4, 2, 128)),
            # Small capacity (splits=1): merge<1, 1> 128T
            ("1", "0", "hot", 64, 2, (0, 1), (1, 1, 128)),
            # Fallback to attend_selected_turbo3 when hot_k == nullptr (splits=32 -> merge<4,2> 128T)
            ("1", "0", "null_hot", 2048, 2, None, (4, 2, 128)),
        ]
        for cold16_v, dp4a_v, mode, cap, toks, exp_hot, exp_merge in matrix:
            env = dict(os.environ)
            if cold16_v is None:
                env.pop("HERD_MUSA_QSA_SELECTED_COLD16", None)
            else:
                env["HERD_MUSA_QSA_SELECTED_COLD16"] = cold16_v
            env["HERD_MUSA_QSA_COLD_DP4A"] = dp4a_v
            r = subprocess.run([str(bin_p), mode, str(cap), str(toks)], env=env, capture_output=True, text=True)
            if r.returncode != 0:
                errs.append(f"R7_CCT_RUN_FAIL({cold16_v},{dp4a_v},{mode},{cap}): rc={r.returncode} {r.stderr}")
                continue
            lines = [ln.strip() for ln in r.stdout.splitlines() if ln.strip()]
            parsed = [ln.split(":") for ln in lines]
            if exp_hot is not None:
                hot_ev = [p for p in parsed if p[0] == "hot"]
                if not hot_ev:
                    errs.append(f"R7_NO_HOT_LAUNCH({cold16_v},{dp4a_v},{cap}): got {lines}")
                else:
                    got_ab = (int(hot_ev[0][1]), int(hot_ev[0][2]))
                    if got_ab != exp_hot:
                        errs.append(
                            f"R7_DISPATCH_MISMATCH(COLD16={cold16_v!r},DP4A={dp4a_v!r}): "
                            f"got ov_saw_selected_hot<{got_ab[0]},{got_ab[1]}>, "
                            f"expected <{exp_hot[0]},{exp_hot[1]}>"
                        )
            merge_ev = [p for p in parsed if p[0] == "merge"]
            if not merge_ev:
                errs.append(f"R2_NO_MERGE_EVENT({mode},{cap}): got {lines}")
            else:
                got_m = (int(merge_ev[0][1]), int(merge_ev[0][2]), int(merge_ev[0][3]))
                if got_m != exp_merge:
                    errs.append(
                        f"R2_MERGE_DISPATCH_MISMATCH({mode},cap={cap}): "
                        f"got merge<Parts={got_m[0]},Workers={got_m[1]}>@{got_m[2]}T, "
                        f"expected <{exp_merge[0]},{exp_merge[1]}>@{exp_merge[2]}T"
                    )

        # Bad shape guard check
        r_bad = subprocess.run([str(bin_p), "bad_shape", "0", "2"], capture_output=True, text=True)
        if r_bad.returncode != 0 or "THREW_INVALID_ARG" not in r_bad.stdout:
            errs.append(f"R7_BAD_SHAPE_NO_THROW: rc={r_bad.returncode} out={r_bad.stdout!r}")

    return errs


# =============================================================================
# 4. High-Fidelity C++17 Mathematical & Adversarial Semantic Oracle (R5, R6)
# =============================================================================

CPP_ORACLE_SRC = r"""
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <string>
#include <vector>

static constexpr int kTile = 16;
static constexpr int kSubTile = 8;
static constexpr int kHotTile = 4;
static constexpr int kDim = 256;
static constexpr int kHeads = 8;

static inline uint16_t float_to_fp16(float x) {
    uint32_t bits;
    std::memcpy(&bits, &x, sizeof(bits));
    uint32_t sign = (bits >> 16) & 0x8000u;
    int32_t exp = int32_t((bits >> 23) & 0xffu) - 127 + 15;
    uint32_t mant = bits & 0x7fffffu;
    if (exp <= 0) {
        if (exp < -10) return uint16_t(sign);
        mant |= 0x800000u;
        uint32_t shift = uint32_t(14 - exp);
        uint32_t round_bit = 1u << (shift - 1u);
        uint32_t half_m = (mant + round_bit) >> shift;
        return uint16_t(sign | half_m);
    }
    if (exp >= 31) return uint16_t(sign | 0x7c00u);
    uint32_t half_m = (mant + 0x1000u) >> 13;
    if (half_m == 0x400u) {
        half_m = 0;
        exp += 1;
        if (exp >= 31) return uint16_t(sign | 0x7c00u);
    }
    return uint16_t(sign | (uint32_t(exp) << 10) | half_m);
}

static inline float fp16_to_float(uint16_t h) {
    uint32_t sign = uint32_t(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1fu;
    uint32_t mant = h & 0x3ffu;
    uint32_t bits = 0;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            exp = 127 - 14;
            while ((mant & 0x400u) == 0) {
                mant <<= 1;
                exp -= 1;
            }
            mant &= 0x3ffu;
            bits = sign | (exp << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7f800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float out;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

static inline int s4_unpack_nib(uint32_t nib) {
    const int v = int(nib & 0xfu);
    return (v >= 8) ? (v - 16) : v;
}

struct KvStore {
    int cold_rows = 0;
    int hot_ring = 128;
    // Cold SAW4: [row][128 bytes] (256 nibbles), scales [row][2] fp16
    std::vector<uint8_t> kc, vc;
    std::vector<uint16_t> ks, vs;
    // Hot FP16: [p & 127][256] fp16
    std::vector<uint16_t> hot_k, hot_v;

    void init(int n_cold, uint32_t seed) {
        cold_rows = n_cold;
        kc.resize(size_t(n_cold) * 128u);
        vc.resize(size_t(n_cold) * 128u);
        ks.resize(size_t(n_cold) * 2u);
        vs.resize(size_t(n_cold) * 2u);
        hot_k.resize(size_t(hot_ring) * kDim);
        hot_v.resize(size_t(hot_ring) * kDim);
        std::mt19937 rng(seed);
        std::uniform_int_distribution<int> nib_d(-7, 7);
        std::uniform_real_distribution<float> sc_d(0.03f, 0.25f);
        std::uniform_real_distribution<float> hf_d(-1.2f, 1.2f);
        for (int r = 0; r < n_cold; ++r) {
            for (int b = 0; b < 128; ++b) {
                uint8_t lo = uint8_t(nib_d(rng) & 0xf);
                uint8_t hi = uint8_t(nib_d(rng) & 0xf);
                kc[size_t(r) * 128u + b] = uint8_t(lo | (hi << 4));
                uint8_t vlo = uint8_t(nib_d(rng) & 0xf);
                uint8_t vhi = uint8_t(nib_d(rng) & 0xf);
                vc[size_t(r) * 128u + b] = uint8_t(vlo | (vhi << 4));
            }
            ks[size_t(r) * 2u + 0] = float_to_fp16(sc_d(rng));
            ks[size_t(r) * 2u + 1] = float_to_fp16(sc_d(rng));
            vs[size_t(r) * 2u + 0] = float_to_fp16(sc_d(rng));
            vs[size_t(r) * 2u + 1] = float_to_fp16(sc_d(rng));
        }
        for (size_t i = 0; i < hot_k.size(); ++i) {
            hot_k[i] = float_to_fp16(hf_d(rng));
            hot_v[i] = float_to_fp16(hf_d(rng));
        }
    }

    float cold_k_elem(int64_t p, int d) const {
        const uint8_t byte = kc[size_t(p) * 128u + size_t(d >> 1)];
        const int q = s4_unpack_nib((d & 1) ? (byte >> 4) : byte);
        return float(q) * fp16_to_float(ks[size_t(p) * 2u + size_t(d >> 7)]);
    }
    float cold_v_elem(int64_t p, int d) const {
        const uint8_t byte = vc[size_t(p) * 128u + size_t(d >> 1)];
        const int q = s4_unpack_nib((d & 1) ? (byte >> 4) : byte);
        return float(q) * fp16_to_float(vs[size_t(p) * 2u + size_t(d >> 7)]);
    }
    float selected_k_elem(int64_t p, int64_t sel_cold_end, int d, bool fp16_round_cold) const {
        if (p < 0) return 0.f;
        if (p >= sel_cold_end) return fp16_to_float(hot_k[size_t(p & 127) * kDim + size_t(d)]);
        const float v = cold_k_elem(p, d);
        return fp16_round_cold ? fp16_to_float(float_to_fp16(v)) : v;
    }
    float selected_v_elem(int64_t p, int64_t sel_cold_end, int d, bool fp16_round_cold) const {
        if (p < 0) return 0.f;
        if (p >= sel_cold_end) return fp16_to_float(hot_v[size_t(p & 127) * kDim + size_t(d)]);
        const float v = cold_v_elem(p, d);
        return fp16_round_cold ? fp16_to_float(float_to_fp16(v)) : v;
    }
};

// Exact mirror of attention_overhaul.hip ov_saw_quant_q128_u16_pair + ov_saw_dot_u4_dp4a_half
struct Q16Half {
    uint16_t u[128];
    uint32_t sum = 0;
    float scale = 0.f;
};

static Q16Half quant_q128_u16(const float* q, float attn_scale) {
    Q16Half r{};
    float am = 0.f;
    float qf[128];
    for (int i = 0; i < 128; ++i) {
        qf[i] = std::isfinite(q[i]) ? q[i] : 0.f;
        am = std::fmax(am, std::fabs(qf[i]));
    }
    r.scale = (am * (1.f / 32767.f)) * attn_scale;
    float am_use = am;
    if (am_use > 0.f && am_use < 0x1p-112f) {
        for (int i = 0; i < 128; ++i) qf[i] *= 0x1p64f;
        am_use *= 0x1p64f;
    }
    const float inv = am_use > 0.f ? 32767.f / am_use : 0.f;
    uint32_t s = 0;
    for (int i = 0; i < 128; ++i) {
        int qi = int(std::lrintf(qf[i] * inv));
        qi = std::max(-32767, std::min(32767, qi));
        uint16_t u = uint16_t(qi + 32768);
        r.u[i] = u;
        s += u;
    }
    r.sum = s;
    return r;
}

static float cold_dp4a_dot(const KvStore& kv, int64_t p, const Q16Half qh[2]) {
    float total = 0.f;
    for (int half = 0; half < 2; ++half) {
        uint32_t du = 0;
        uint32_t ksum_u = 0;
        for (int i = 0; i < 128; ++i) {
            const int d = half * 128 + i;
            const uint8_t byte = kv.kc[size_t(p) * 128u + size_t(d >> 1)];
            const uint32_t nib = ((d & 1) ? (byte >> 4) : (byte & 0xfu)) ^ 0x8u;
            ksum_u += nib;
            du += nib * uint32_t(qh[half].u[i]);
        }
        const int32_t sd = int32_t(du) - int32_t(qh[half].sum << 3)
                         - int32_t(ksum_u << 15) + 128 * 8 * 32768;
        const float ks = fp16_to_float(kv.ks[size_t(p) * 2u + size_t(half)]);
        total += float(sd) * (qh[half].scale * ks);
    }
    return total;
}

struct SplitRec {
    float top[kHeads];
    float sum[kHeads];
    float acc[kHeads][kDim];
    int cold16_hits = 0;
    int hot4_iters = 0;
};

enum class ProbeMode {
    kExactAll16,         // Contract: all 16 lanes, int64_t safe
    kBugEndpointsOnly,   // Lazy DevOps bug: checks only sel_p[base] and sel_p[base+15]
    kBugInt32Overflow,   // Lazy DevOps bug: int32_t(p0) + 15 < sel_cold_end
    kBugWrongAdvance,    // Lazy DevOps bug: base += HotTile after cold16
};

static bool probe_cold16(const int32_t* sel_p, int base, int end, int64_t sel_cold_end, ProbeMode mode) {
    if (base + kTile > end) return false;
    const int32_t p0 = sel_p[base];
    if (mode == ProbeMode::kBugEndpointsOnly) {
        return p0 >= 0
            && int64_t(sel_p[base + kTile - 1]) == int64_t(p0) + int64_t(kTile - 1)
            && (int64_t(p0) + int64_t(kTile - 1)) < sel_cold_end;
    }
    if (mode == ProbeMode::kBugInt32Overflow) {
        for (int lane = 0; lane < kTile; ++lane) {
            const int32_t pi = sel_p[base + lane];
            // Signed 32-bit wraparound UB emulated via two's complement uint32->int32
            const int32_t p_end32 = int32_t(uint32_t(p0) + uint32_t(kTile - 1));
            const int32_t p_l32 = int32_t(uint32_t(p0) + uint32_t(lane));
            if (!(p0 >= 0 && pi == p_l32 && int64_t(p_end32) < sel_cold_end)) return false;
        }
        return true;
    }
    // Exact contract: wave-0 32-lane __all_sync with 64-bit arithmetic
    bool all_ok = true;
    for (int lane = 0; lane < 32; ++lane) {
        const int32_t pi = (lane < kTile) ? sel_p[base + lane] : 0;
        const bool lane_ok = (lane >= kTile) ||
            (p0 >= 0 && int64_t(pi) == int64_t(p0) + int64_t(lane) &&
             (int64_t(p0) + int64_t(kTile - 1)) < sel_cold_end);
        all_ok = all_ok && lane_ok;
    }
    return all_ok;
}

static SplitRec run_selected_scan(
    const float q[kHeads][kDim], const KvStore& kv, const int32_t* sel_p,
    int begin, int end, int64_t sel_cold_end, float scale,
    bool cold16_fast, bool cold_dp4a, ProbeMode pmode) {
    SplitRec rec{};
    for (int h = 0; h < kHeads; ++h) {
        rec.top[h] = -std::numeric_limits<float>::infinity();
        rec.sum[h] = 0.f;
        for (int d = 0; d < kDim; ++d) rec.acc[h][d] = 0.f;
    }
    Q16Half q16[kHeads][2];
    if (cold16_fast && cold_dp4a) {
        for (int h = 0; h < kHeads; ++h) {
            q16[h][0] = quant_q128_u16(q[h], scale);
            q16[h][1] = quant_q128_u16(q[h] + 128, scale);
        }
    }

    for (int base = begin; base < end; ) {
        const bool fast = cold16_fast && probe_cold16(sel_p, base, end, sel_cold_end, pmode);
        if (fast) {
            rec.cold16_hits++;
            const int64_t p0 = int64_t(sel_p[base]);
            float scores[kTile][kHeads];
            for (int i = 0; i < kTile; ++i) {
                const int64_t p = p0 + i;
                for (int h = 0; h < kHeads; ++h) {
                    if (cold_dp4a) {
                        scores[i][h] = cold_dp4a_dot(kv, p, q16[h]);
                    } else {
                        float d0 = 0.f, d1 = 0.f;
                        for (int d = 0; d < 128; ++d) d0 += kv.cold_k_elem(p, d) * (q[h][d] * scale);
                        for (int d = 128; d < 256; ++d) d1 += kv.cold_k_elem(p, d) * (q[h][d] * scale);
                        scores[i][h] = d0 + d1;
                    }
                }
            }
            for (int h = 0; h < kHeads; ++h) {
                float peak = rec.top[h];
                for (int i = 0; i < kTile; ++i) peak = std::fmax(peak, scores[i][h]);
                const float fac = (peak == -std::numeric_limits<float>::infinity()) ? 1.f : std::exp(rec.top[h] - peak);
                float zsum = 0.f;
                float w[kTile];
                for (int i = 0; i < kTile; ++i) {
                    w[i] = (peak == -std::numeric_limits<float>::infinity()) ? 0.f : std::exp(scores[i][h] - peak);
                    zsum += w[i];
                }
                rec.sum[h] = rec.sum[h] * fac + zsum;
                rec.top[h] = peak;
                if (fac != 1.f) {
                    for (int d = 0; d < kDim; ++d) rec.acc[h][d] *= fac;
                }
                for (int i = 0; i < kTile; ++i) {
                    const int64_t p = p0 + i;
                    for (int d = 0; d < kDim; ++d) rec.acc[h][d] += w[i] * kv.cold_v_elem(p, d);
                }
            }
            base += (pmode == ProbeMode::kBugWrongAdvance) ? kHotTile : kTile;
            continue;
        }
        rec.hot4_iters++;
        const int count = std::min(kHotTile, end - base);
        float scores[kHotTile][kHeads];
        for (int i = 0; i < count; ++i) {
            const int64_t p = int64_t(sel_p[base + i]);
            for (int h = 0; h < kHeads; ++h) {
                if (p < 0) {
                    scores[i][h] = -std::numeric_limits<float>::infinity();
                } else {
                    float acc = 0.f;
                    for (int d = 0; d < kDim; ++d) {
                        acc += kv.selected_k_elem(p, sel_cold_end, d, true) * (q[h][d] * scale);
                    }
                    scores[i][h] = acc;
                }
            }
        }
        for (int h = 0; h < kHeads; ++h) {
            float peak = rec.top[h];
            for (int i = 0; i < count; ++i) peak = std::fmax(peak, scores[i][h]);
            const float fac = (peak == -std::numeric_limits<float>::infinity()) ? 1.f : std::exp(rec.top[h] - peak);
            float zsum = 0.f;
            float w[kHotTile];
            for (int i = 0; i < count; ++i) {
                w[i] = (peak == -std::numeric_limits<float>::infinity()) ? 0.f : std::exp(scores[i][h] - peak);
                zsum += w[i];
            }
            rec.sum[h] = rec.sum[h] * fac + zsum;
            rec.top[h] = peak;
            if (fac != 1.f) {
                for (int d = 0; d < kDim; ++d) rec.acc[h][d] *= fac;
            }
            for (int i = 0; i < count; ++i) {
                const int64_t p = int64_t(sel_p[base + i]);
                if (p < 0) continue;
                for (int d = 0; d < kDim; ++d) {
                    rec.acc[h][d] += w[i] * kv.selected_v_elem(p, sel_cold_end, d, true);
                }
            }
        }
        base += count;
    }
    return rec;
}

// Exact reference: per-key double-precision softmax (zero tiling shortcuts)
static void run_reference_exact(
    const float q[kHeads][kDim], const KvStore& kv, const std::vector<int32_t>& sel_ids,
    int64_t sel_cold_end, float scale, float out[kHeads][kDim]) {
    for (int h = 0; h < kHeads; ++h) {
        std::vector<double> scores(sel_ids.size(), -std::numeric_limits<double>::infinity());
        double peak = -std::numeric_limits<double>::infinity();
        for (size_t i = 0; i < sel_ids.size(); ++i) {
            const int64_t p = int64_t(sel_ids[i]);
            if (p < 0) continue;
            double dot = 0.0;
            for (int d = 0; d < kDim; ++d) {
                dot += double(kv.selected_k_elem(p, sel_cold_end, d, false)) * double(q[h][d]) * double(scale);
            }
            scores[i] = dot;
            peak = std::fmax(peak, dot);
        }
        double denom = 0.0;
        std::vector<double> w(sel_ids.size(), 0.0);
        if (peak > -std::numeric_limits<double>::infinity()) {
            for (size_t i = 0; i < sel_ids.size(); ++i) {
                if (sel_ids[i] < 0) continue;
                w[i] = std::exp(scores[i] - peak);
                denom += w[i];
            }
        }
        for (int d = 0; d < kDim; ++d) {
            double acc = 0.0;
            if (denom > 0.0) {
                for (size_t i = 0; i < sel_ids.size(); ++i) {
                    const int64_t p = int64_t(sel_ids[i]);
                    if (p < 0) continue;
                    acc += w[i] * double(kv.selected_v_elem(p, sel_cold_end, d, false));
                }
                acc /= denom;
            }
            out[h][d] = float(acc);
        }
    }
}

// Mirror ov_saw_skinny_merge_row<Parts=4, Workers=2> exact split reduction
static void merge_splits_4_2(const std::vector<SplitRec>& recs, float out[kHeads][kDim]) {
    const int splits = int(recs.size());
    for (int h = 0; h < kHeads; ++h) {
        float m = -std::numeric_limits<float>::infinity();
        for (int s = 0; s < splits; ++s) m = std::fmax(m, recs[s].top[h]);
        std::vector<float> fac(splits, 0.f);
        float total = 0.f;
        for (int s = 0; s < splits; ++s) {
            fac[s] = recs[s].sum[h] > 0.f ? std::exp(recs[s].top[h] - m) : 0.f;
            total += fac[s] * recs[s].sum[h];
        }
        const float inv = total > 0.f ? 1.f / total : 0.f;
        // 4 partial buckets (Parts=4, Workers=2 -> Local=2 per worker) matching merge<4,2>
        float part_sum[4][kDim]{};
        for (int p = 0; p < 2; ++p) {
            for (int s = p * 2; s < splits; s += 4) {
                for (int k = 0; k < 2; ++k) {
                    if (s + k < splits && fac[s + k] != 0.f) {
                        const int bucket = p * 2 + k;
                        for (int d = 0; d < kDim; ++d) {
                            part_sum[bucket][d] += fac[s + k] * recs[s + k].acc[h][d];
                        }
                    }
                }
            }
        }
        for (int d = 0; d < kDim; ++d) {
            const float v = part_sum[0][d] + part_sum[1][d] + part_sum[2][d] + part_sum[3][d];
            out[h][d] = v * inv;
        }
    }
}

static float max_abs_diff(const float a[kHeads][kDim], const float b[kHeads][kDim]) {
    float mx = 0.f;
    for (int h = 0; h < kHeads; ++h) {
        for (int d = 0; d < kDim; ++d) {
            if (!std::isfinite(a[h][d]) || !std::isfinite(b[h][d])) return 1e9f;
            mx = std::fmax(mx, std::fabs(a[h][d] - b[h][d]));
        }
    }
    return mx;
}

static void split_range(int n, int split, int splits, int& begin, int& end) {
    const int tiles = (n + kHotTile - 1) / kHotTile;
    const int base = tiles / splits;
    const int rem = tiles % splits;
    const int first = split * base + std::min(split, rem);
    const int last = first + base + (split < rem ? 1 : 0);
    begin = first < tiles ? first * kHotTile : n;
    end = last < tiles ? last * kHotTile : n;
}

int main() {
    KvStore kv;
    kv.init(2176, 1337u);
    float q[kHeads][kDim];
    std::mt19937 qrng(42u);
    std::uniform_real_distribution<float> qd(-0.8f, 0.8f);
    for (int h = 0; h < kHeads; ++h)
        for (int d = 0; d < kDim; ++d)
            q[h][d] = qd(qrng);
    const float scale = 1.f / std::sqrt(float(kDim));

    struct CaseSpec {
        std::string name;
        std::vector<int32_t> sel;
        int64_t sel_cold_end;
        int splits;
        int exp_cold16_hits;
        float tol_fp32;
        float tol_dp4a;
    };
    std::vector<CaseSpec> cases;

    // 1. Pure contiguous cold 64 keys -> 4/4 fast_cold16 hits
    {
        std::vector<int32_t> v(64);
        for (int i = 0; i < 64; ++i) v[i] = 128 + i;
        cases.push_back({"pure_cold_64", v, 512, 1, 4, 2e-5f, 3e-3f});
    }
    // 2. Lazy-DevOps killer A: endpoints [64..79] match p[15]==p[0]+15, but lane 7 jumps to 200!
    {
        std::vector<int32_t> v(16);
        for (int i = 0; i < 16; ++i) v[i] = 64 + i;
        v[7] = 200;
        cases.push_back({"killer_mid_jump", v, 512, 1, 0, 2e-3f, 2e-3f});
    }
    // 3. Lazy-DevOps killer B: endpoints match, but lane 7 is -1 sentinel!
    {
        std::vector<int32_t> v(16);
        for (int i = 0; i < 16; ++i) v[i] = 64 + i;
        v[7] = -1;
        cases.push_back({"killer_mid_neg1", v, 512, 1, 0, 2e-3f, 2e-3f});
    }
    // 4. Lazy-DevOps killer C: endpoints match in cold [0..15], but lane 8 points into hot zone (>=64)!
    {
        std::vector<int32_t> v(16);
        for (int i = 0; i < 16; ++i) v[i] = i;
        v[8] = 70;
        cases.push_back({"killer_mid_hot", v, 64, 1, 0, 2e-3f, 2e-3f});
    }
    // 5. Lazy-DevOps killer D: endpoints match, duplicate index inside tile
    {
        std::vector<int32_t> v(16);
        for (int i = 0; i < 16; ++i) v[i] = 32 + i;
        v[3] = v[2];
        cases.push_back({"killer_mid_dup", v, 512, 1, 0, 2e-3f, 2e-3f});
    }
    // 6. sel_cold_end exact knife-edge HIT: p0=48, p0+15=63 < 64
    {
        std::vector<int32_t> v(16);
        for (int i = 0; i < 16; ++i) v[i] = 48 + i;
        cases.push_back({"cold_end_exact_hit", v, 64, 1, 1, 2e-5f, 3e-3f});
    }
    // 7. sel_cold_end off-by-one MISS: p0=49, p0+15=64 == sel_cold_end (lane 15 is hot!)
    {
        std::vector<int32_t> v(16);
        for (int i = 0; i < 16; ++i) v[i] = 49 + i;
        cases.push_back({"cold_end_off_by_one_miss", v, 64, 1, 0, 2e-3f, 2e-3f});
    }
    // 8. Unaligned transition: 4 hot/unordered -> 16 contiguous cold -> 5 mixed tail (1 cold16 hit!)
    {
        std::vector<int32_t> v = {200, 195, -1, 199};
        for (int i = 0; i < 16; ++i) v.push_back(32 + i);
        v.push_back(192); v.push_back(193); v.push_back(194); v.push_back(196); v.push_back(197);
        cases.push_back({"hot4_cold16_tail5", v, 192, 1, 1, 2e-3f, 3e-3f});
    }
    // 9. Non-multiple-of-16 visible lengths (0, 1, 15, 17, 31, 63, 65)
    for (int vis : {0, 1, 15, 17, 31, 63, 65}) {
        std::vector<int32_t> v(vis);
        for (int i = 0; i < vis; ++i) v[i] = 64 + i;
        cases.push_back({"vis_" + std::to_string(vis), v, 512, 1, vis / 16, 2e-3f, 3e-3f});
    }
    // 10. All negative sentinels -> exact zero output, no NaN, 0 hits
    {
        std::vector<int32_t> v(32, -1);
        cases.push_back({"all_neg_sentinels", v, 512, 1, 0, 0.f, 0.f});
    }
    // 11. Realistic b2_2200: 2048 selected keys (62x32 cold blocks + 64 hot tail), 32 splits + merge<4,2>
    {
        std::vector<int32_t> v;
        v.reserve(2048);
        for (int blk = 0; blk < 62; ++blk) {
            const int p0 = blk * 32 + (blk >= 30 ? 64 : 0); // gap after block 29
            for (int j = 0; j < 32; ++j) v.push_back(p0 + j);
        }
        // Last 64 keys sit in hot tail [2112..2175] with sel_cold_end = 2112
        for (int j = 0; j < 64; ++j) v.push_back(2112 + j);
        // 62 * 2 = 124 cold16 hits across 32 splits!
        cases.push_back({"b2_2200_32splits", v, 2112, 32, 124, 5e-4f, 3e-3f});
    }

    int failures = 0;
    for (const auto& tc : cases) {
        float ref_out[kHeads][kDim];
        run_reference_exact(q, kv, tc.sel, tc.sel_cold_end, scale, ref_out);

        for (int dp4a = 0; dp4a <= 1; ++dp4a) {
            std::vector<SplitRec> recs(tc.splits);
            int total_hits = 0;
            for (int s = 0; s < tc.splits; ++s) {
                int b = 0, e = 0;
                split_range(int(tc.sel.size()), s, tc.splits, b, e);
                recs[s] = run_selected_scan(
                    q, kv, tc.sel.data(), b, e, tc.sel_cold_end, scale,
                    true, dp4a != 0, ProbeMode::kExactAll16);
                total_hits += recs[s].cold16_hits;
            }
            float got_out[kHeads][kDim];
            merge_splits_4_2(recs, got_out);
            const float diff = max_abs_diff(got_out, ref_out);
            const float tol = dp4a ? tc.tol_dp4a : tc.tol_fp32;
            if (total_hits != tc.exp_cold16_hits || diff > tol) {
                std::fprintf(stderr,
                    "ORACLE_FAIL case=%s dp4a=%d hits=%d(exp=%d) diff=%.6g(tol=%.6g)\n",
                    tc.name.c_str(), dp4a, total_hits, tc.exp_cold16_hits, diff, tol);
                failures++;
            }
        }
    }

    // Direct negative witnesses proving buggy probes ARE caught by these adversarial inputs:
    // (a) Endpoints-only bug falsely triggers cold16 on killer_mid_jump
    {
        std::vector<int32_t> v(16);
        for (int i = 0; i < 16; ++i) v[i] = 64 + i;
        v[7] = 200;
        if (!probe_cold16(v.data(), 0, 16, 512, ProbeMode::kBugEndpointsOnly) ||
             probe_cold16(v.data(), 0, 16, 512, ProbeMode::kExactAll16)) {
            std::fprintf(stderr, "NEG_WITNESS_FAIL: endpoints-only discrimination broken\n");
            failures++;
        }
    }
    // (b) INT32_MAX - 7 overflow witness: exact 64-bit rejects, buggy 32-bit wraps negative and ACCEPTS!
    {
        const int32_t p0 = 2147483640; // INT32_MAX - 7
        std::vector<int32_t> v(16);
        for (int i = 0; i < 16; ++i) v[i] = int32_t(uint32_t(p0) + uint32_t(i));
        const int64_t cold_end = 4096;
        const bool exact_ok = probe_cold16(v.data(), 0, 16, cold_end, ProbeMode::kExactAll16);
        const bool buggy32_ok = probe_cold16(v.data(), 0, 16, cold_end, ProbeMode::kBugInt32Overflow);
        if (exact_ok || !buggy32_ok) {
            std::fprintf(stderr, "NEG_WITNESS_FAIL: INT32_MAX overflow exact=%d buggy32=%d\n",
                         int(exact_ok), int(buggy32_ok));
            failures++;
        }
    }
    // (c) Wrong advance (`base += HotTile` instead of `base += Tile`) causes huge softmax/hit error!
    {
        std::vector<int32_t> v(64);
        for (int i = 0; i < 64; ++i) v[i] = 128 + i;
        auto bad = run_selected_scan(q, kv, v.data(), 0, 64, 512, scale, true, false, ProbeMode::kBugWrongAdvance);
        if (bad.cold16_hits == 4) {
            std::fprintf(stderr, "NEG_WITNESS_FAIL: wrong advance did not diverge (hits=%d)\n", bad.cold16_hits);
            failures++;
        }
    }

    if (failures == 0) std::printf("ORACLE_ALL_PASS cases=%zu\n", cases.size());
    return failures == 0 ? 0 : 1;
}
"""


def run_cpp_math_oracle() -> List[str]:
    """Compile and execute the high-fidelity C++17 semantic & numerical oracle."""
    with tempfile.TemporaryDirectory(prefix="cdm13d_oracle_") as td:
        src_p = pathlib.Path(td) / "oracle.cpp"
        bin_p = pathlib.Path(td) / "oracle"
        src_p.write_text(CPP_ORACLE_SRC, encoding="utf-8")
        c = subprocess.run(
            ["g++", "-O2", "-std=c++17", str(src_p), "-o", str(bin_p)],
            capture_output=True,
            text=True,
        )
        if c.returncode != 0:
            return [f"ORACLE_COMPILE_FAIL:\n{c.stderr}"]
        r = subprocess.run([str(bin_p)], capture_output=True, text=True)
        if r.returncode != 0 or "ORACLE_ALL_PASS" not in r.stdout:
            return [f"ORACLE_RUN_FAIL rc={r.returncode}:\n{r.stdout}\n{r.stderr}"]
    return []


# =============================================================================
# 5. Heterogeneous Golden C++ Reference & 15 Single-Fault Adversarial Mutants (R4)
# =============================================================================

GOLDEN_MINIMAL_CPP = r"""
#if defined(__MUSA_BUILD__)
static inline bool ov_musa_qsa_cold_dp4a_enabled() {
    static const bool en = []() -> bool {
        const char* val = std::getenv("HERD_MUSA_QSA_COLD_DP4A");
        return val && val[0] == '1' && val[1] == '\0';
    }();
    return en;
}

static inline bool ov_musa_qsa_selected_cold16_enabled() noexcept {
    static const bool en = []() noexcept -> bool {
        const char* val = std::getenv("HERD_MUSA_QSA_SELECTED_COLD16");
        if (!val || !*val || (val[0] == '1' && val[1] == '\0')) return true;
        if (val[0] == '0' && val[1] == '\0') return false;
        std::fprintf(stderr, "[herd-musa] invalid HERD_MUSA_QSA_SELECTED_COLD16='%s'\n", val);
        std::abort();
    }();
    return en;
}
#endif

template<bool Selected = false, QsaFuseMode FuseMode = QsaFuseMode::kSplit, bool QrSmem = false,
         bool ColdDp4a = false, int Phase = 0, bool Cold16Fast = false>
__device__ __forceinline__ void ov_saw_regq_hottail_scan(
    const float* query, const uint8_t* kc, const uint16_t* ks, const uint8_t* vc,
    const uint16_t* vs, const uint16_t* hot_k, const uint16_t* hot_v,
    float* rec, int kv_heads, int64_t pos, int room, int delta, float scale,
    int splits, int stride, int kh, int split,
    int64_t sel_cold_end = 0, const int32_t* sel_ids = nullptr) {
    alignas(16) __shared__ union { int a; } smem_u;
    __shared__ float shrink[8];
    __shared__ float2 s_ts[8];
    __shared__ OvSmemSqStorage<QrSmem> sq;
    __shared__ int s_is_last;
    __shared__ struct { uint64_t sel_ids; int64_t sel_cold_end; int end; } s_args;
    const __volatile__ auto& sa = s_args;
#if defined(__MUSA_BUILD__)
    constexpr bool kUseColdDp4a = ColdDp4a && (!Selected || Cold16Fast) && !QrSmem;
#else
    constexpr bool kUseColdDp4a = false;
#endif
    if constexpr (!Selected) {
        (void)smem_u;
    } else {
        OvSawQ16 q16{};
        if constexpr (Cold16Fast && kUseColdDp4a) {
            q16 = ov_saw_quant_q128_u16_pair(qh, scale);
        }
        for (int base = begin; base < sa.end; ) {
            bool take_fast = false;
            if constexpr (Cold16Fast) {
                if (base + Tile <= sa.end) {
                    if (wave == 0) {
                        const auto* sel_p = reinterpret_cast<const int32_t*>(static_cast<size_t>(sa.sel_ids));
                        const int32_t p0 = sel_p[base];
                        const int32_t pi = (lane < Tile) ? sel_p[base + lane] : 0;
                        const bool ok = (lane >= Tile) ||
                            (p0 >= 0 && int64_t(pi) == int64_t(p0) + int64_t(lane) &&
                             (int64_t(p0) + int64_t(Tile - 1)) < sa.sel_cold_end);
                        const int all_ok = (__all_sync(0xffffffffu, ok) != 0) ? 1 : 0;
                        if (lane == 0) s_is_last = all_ok;
                    }
                    __syncthreads();
                    take_fast = (s_is_last != 0);
                }
            }
            if (take_fast) {
                smem_u.cold.sk[0][0] = kv;
                if constexpr (kUseColdDp4a) {
                    (void)ov_saw_xor_and_sum_u4(kv);
                    (void)ov_saw_dot_u4_dp4a_half(0, 0, q16, 0, 1.f);
                } else {
                    (void)ov_saw_dot_s4_f4_half(0, q0, q1, 0.f);
                }
                smem_u.cold.weights[0][0] = 1.f;
                __syncthreads();
                base += Tile;
                continue;
            }
            const int count = min(HotTile, sa.end - base);
            __syncthreads();
            base += count;
        }
    }
}

template<bool ColdDp4a = false, bool Cold16Fast = false>
__global__ void __launch_bounds__(128, 8) ov_saw_selected_hot(
    const float* query, const uint8_t* kc, const uint16_t* ks, const uint8_t* vc,
    const uint16_t* vs, const uint16_t* hot_k, const uint16_t* hot_v,
    const int32_t* ids, const int32_t* counts, int capacity,
    int64_t total_pos, int total_rows, const long long* at,
    float* rec, int heads, int kv_heads, int first_tok,
    int splits, int stride, float scale) {
    if constexpr (!Cold16Fast && !ColdDp4a) {
        ov_saw_regq_hottail_scan<true>(
            query, kc, ks, vc, vs, hot_k, hot_v, rec, kv_heads,
            0, capacity, capacity, scale, splits, stride, 0, 0, 0, ids);
    } else {
        ov_saw_regq_hottail_scan<true, QsaFuseMode::kSplit, false, ColdDp4a, 0, Cold16Fast>(
            query, kc, ks, vc, vs, hot_k, hot_v, rec, kv_heads,
            0, capacity, capacity, scale, splits, stride, 0, 0, 0, ids);
    }
}

template<int Parts, int Workers = Parts>
__global__ void ov_saw_selected_merge(const float* rec, float* out, int heads, int stride,
                                      int first_tok, int splits) {
    const int row = blockIdx.y;
    ov_saw_skinny_merge_row<Parts, Workers>(
        rec + size_t(row) * heads * stride,
        out + size_t(first_tok + row) * heads * 256,
        stride, splits, blockIdx.x);
}

void attend_selected_turbo3(const float* query, const int8_t* k_codes, const uint16_t* k_scales,
                            const uint8_t* v_blocks, const uint16_t* v_scales, KvCodec codec,
                            const int32_t* ids, const int32_t* counts, int capacity,
                            float* output, int heads, int kv_heads, int tokens, float scale,
                            float* score, size_t score_floats, void* stream) {
    if (heads <= 0 || kv_heads <= 0 || heads % kv_heads || heads / kv_heads > kHeadsPerKvMax ||
        capacity <= 0 || tokens <= 0 || score_floats < size_t(heads) * kRecord)
        throw std::invalid_argument("invalid");
    const auto st = reinterpret_cast<hipStream_t>(stream);
    if (codec == KvCodec::kSaw4K4V && v_scales && heads == kv_heads * 8) {
        const int splits = int(std::min<size_t>(saw_splits(capacity, kSkinnySplits), score_floats / heads / kRecord));
        const int stride = splits * kRecord;
        const int chunk = int(std::min<size_t>(tokens, score_floats / heads / stride));
        for (int first = 0; first < tokens; first += chunk) {
            const int n = std::min(chunk, tokens - first);
            ov_saw_selected<<<dim3(kv_heads, splits, n), 128, 0, st>>>(
                query, reinterpret_cast<const uint8_t*>(k_codes), k_scales, v_blocks, v_scales,
                ids, counts, capacity, score, heads, kv_heads, first, splits, stride, scale);
            if (splits >= 32)
#if defined(__MUSA_BUILD__)
                ov_saw_selected_merge<4, 2><<<dim3(heads, n), 128, 0, st>>>(score, output, heads, stride, first, splits);
#else
                ov_saw_selected_merge<4><<<dim3(heads, n), 256, 0, st>>>(score, output, heads, stride, first, splits);
#endif
            else
#if defined(__MUSA_BUILD__)
                ov_saw_selected_merge<1><<<dim3(heads, n), 128, 0, st>>>(score, output, heads, stride, first, splits);
#else
                ov_saw_selected_merge<1><<<dim3(heads, n), 64, 0, st>>>(score, output, heads, stride, first, splits);
#endif
        }
        ov_check("attend_selected_turbo3");
        return;
    }
}

#if defined(__MUSA_BUILD__)
static void ov_launch_saw4_selected_hot_tail_musa(
    const float* query, const int8_t* k_codes, const uint16_t* k_scales,
    const uint8_t* v_blocks, const uint16_t* v_scales,
    const uint16_t* hot_k, const uint16_t* hot_v,
    const int32_t* ids, const int32_t* counts, int capacity,
    int64_t total_pos, int total_rows, const long long* at,
    float* output, int heads, int kv_heads, int tokens, float scale,
    float* score, size_t score_floats, void* stream) {
    if (!hot_k || !hot_v) {
        attend_selected_turbo3(query, k_codes, k_scales, v_blocks, v_scales, KvCodec::kSaw4K4V,
                               ids, counts, capacity, output, heads, kv_heads, tokens, scale,
                               score, score_floats, stream);
        return;
    }
    if (heads <= 0 || kv_heads <= 0 || heads != kv_heads * 8 ||
        capacity <= 0 || tokens <= 0 || score_floats < size_t(heads) * kRecord)
        throw std::invalid_argument("invalid");
    const auto st = reinterpret_cast<hipStream_t>(stream);
    const int splits = std::max(1, int(std::min<size_t>(saw_splits(capacity, kSkinnySplits),
                                                        score_floats / heads / kRecord)));
    const int stride = splits * kRecord;
    const int chunk = std::max(1, int(std::min<size_t>(tokens, score_floats / heads / stride)));
    const bool use_cold16 = ov_musa_qsa_selected_cold16_enabled();
    const bool use_dp4a = ov_musa_qsa_cold_dp4a_enabled();
    for (int first = 0; first < tokens; first += chunk) {
        const int n = std::min(chunk, tokens - first);
        if (use_cold16 && use_dp4a) {
            ov_saw_selected_hot<true, true><<<dim3(kv_heads, splits, n), 128, 0, st>>>(
                query, reinterpret_cast<const uint8_t*>(k_codes), k_scales, v_blocks, v_scales,
                hot_k, hot_v, ids, counts, capacity, total_pos, total_rows, at,
                score, heads, kv_heads, first, splits, stride, scale);
        } else if (use_cold16) {
            ov_saw_selected_hot<false, true><<<dim3(kv_heads, splits, n), 128, 0, st>>>(
                query, reinterpret_cast<const uint8_t*>(k_codes), k_scales, v_blocks, v_scales,
                hot_k, hot_v, ids, counts, capacity, total_pos, total_rows, at,
                score, heads, kv_heads, first, splits, stride, scale);
        } else {
            ov_saw_selected_hot<false, false><<<dim3(kv_heads, splits, n), 128, 0, st>>>(
                query, reinterpret_cast<const uint8_t*>(k_codes), k_scales, v_blocks, v_scales,
                hot_k, hot_v, ids, counts, capacity, total_pos, total_rows, at,
                score, heads, kv_heads, first, splits, stride, scale);
        }
        if (splits >= 32)
            ov_saw_selected_merge<4, 2><<<dim3(heads, n), 128, 0, st>>>(score, output, heads, stride, first, splits);
        else
            ov_saw_selected_merge<1><<<dim3(heads, n), 128, 0, st>>>(score, output, heads, stride, first, splits);
    }
    ov_check("attend_saw4_selected_hot_tail_musa");
}
#endif
"""


# Second heterogeneous valid reference (different coding style: int64_t p0 local,
# tid==0 write, nested cold16/dp4a branches, `base += HotTile;` fallback) to ensure
# zero false positives across legitimate DevOps implementation styles.
GOLDEN_STYLE_B_CPP = (
    GOLDEN_MINIMAL_CPP
    .replace(
        "const int32_t p0 = sel_p[base];\n"
        "                        const int32_t pi = (lane < Tile) ? sel_p[base + lane] : 0;\n"
        "                        const bool ok = (lane >= Tile) ||\n"
        "                            (p0 >= 0 && int64_t(pi) == int64_t(p0) + int64_t(lane) &&\n"
        "                             (int64_t(p0) + int64_t(Tile - 1)) < sa.sel_cold_end);\n"
        "                        const int all_ok = (__all_sync(0xffffffffu, ok) != 0) ? 1 : 0;\n"
        "                        if (lane == 0) s_is_last = all_ok;",
        "const int64_t p0 = sel_p[base];\n"
        "                        const int64_t pi = (lane < Tile) ? sel_p[base + lane] : 0;\n"
        "                        const bool ok = (lane >= Tile) ||\n"
        "                            (p0 >= 0 && pi == p0 + lane && (p0 + (Tile - 1)) < sa.sel_cold_end);\n"
        "                        const int all_ok = __all_sync(0xffffffffu, ok) ? 1 : 0;\n"
        "                        if (tid == 0) s_is_last = all_ok;",
        1,
    )
    .replace(
        "            base += count;",
        "            base += HotTile;",
        1,
    )
    .replace(
        "        if (use_cold16 && use_dp4a) {\n"
        "            ov_saw_selected_hot<true, true><<<dim3(kv_heads, splits, n), 128, 0, st>>>(\n"
        "                query, reinterpret_cast<const uint8_t*>(k_codes), k_scales, v_blocks, v_scales,\n"
        "                hot_k, hot_v, ids, counts, capacity, total_pos, total_rows, at,\n"
        "                score, heads, kv_heads, first, splits, stride, scale);\n"
        "        } else if (use_cold16) {\n"
        "            ov_saw_selected_hot<false, true><<<dim3(kv_heads, splits, n), 128, 0, st>>>(\n"
        "                query, reinterpret_cast<const uint8_t*>(k_codes), k_scales, v_blocks, v_scales,\n"
        "                hot_k, hot_v, ids, counts, capacity, total_pos, total_rows, at,\n"
        "                score, heads, kv_heads, first, splits, stride, scale);\n"
        "        } else {\n"
        "            ov_saw_selected_hot<false, false><<<dim3(kv_heads, splits, n), 128, 0, st>>>(\n"
        "                query, reinterpret_cast<const uint8_t*>(k_codes), k_scales, v_blocks, v_scales,\n"
        "                hot_k, hot_v, ids, counts, capacity, total_pos, total_rows, at,\n"
        "                score, heads, kv_heads, first, splits, stride, scale);\n"
        "        }",
        "        if (use_cold16) {\n"
        "            if (use_dp4a) {\n"
        "                ov_saw_selected_hot<true, true><<<dim3(kv_heads, splits, n), 128, 0, st>>>(\n"
        "                    query, reinterpret_cast<const uint8_t*>(k_codes), k_scales, v_blocks, v_scales,\n"
        "                    hot_k, hot_v, ids, counts, capacity, total_pos, total_rows, at,\n"
        "                    score, heads, kv_heads, first, splits, stride, scale);\n"
        "            } else {\n"
        "                ov_saw_selected_hot<false, true><<<dim3(kv_heads, splits, n), 128, 0, st>>>(\n"
        "                    query, reinterpret_cast<const uint8_t*>(k_codes), k_scales, v_blocks, v_scales,\n"
        "                    hot_k, hot_v, ids, counts, capacity, total_pos, total_rows, at,\n"
        "                    score, heads, kv_heads, first, splits, stride, scale);\n"
        "            }\n"
        "        } else {\n"
        "            ov_saw_selected_hot<false, false><<<dim3(kv_heads, splits, n), 128, 0, st>>>(\n"
        "                query, reinterpret_cast<const uint8_t*>(k_codes), k_scales, v_blocks, v_scales,\n"
        "                hot_k, hot_v, ids, counts, capacity, total_pos, total_rows, at,\n"
        "                score, heads, kv_heads, first, splits, stride, scale);\n"
        "        }",
        1,
    )
)


def build_single_fault_mutants() -> List[Tuple[str, str, str, str]]:
    """Return 16 single-fault mutants: (name, verifier_kind, expected_tag, mutated_source).

    verifier_kind in {"audit", "env_cct", "launch_cct"}.
    """
    muts: List[Tuple[str, str, str, str]] = []

    def add(name: str, kind: str, expected_tag: str, old: str, new: str) -> None:
        assert old in GOLDEN_MINIMAL_CPP, f"Mutant anchor missing for {name}: {old!r}"
        muts.append((name, kind, expected_tag, GOLDEN_MINIMAL_CPP.replace(old, new, 1)))

    # M01: ov_saw_selected_merge forgets Workers template param
    add(
        "M01_merge_drop_workers_param",
        "audit",
        "R1_MERGE_WORKERS_TEMPLATE",
        "template<int Parts, int Workers = Parts>\n__global__ void ov_saw_selected_merge",
        "template<int Parts>\n__global__ void ov_saw_selected_merge",
    )
    # M02: ov_saw_selected_merge fails to forward Workers to skinny_merge_row
    add(
        "M02_merge_drop_workers_forward",
        "audit",
        "R1_MERGE_DELEGATE_MISSING_WORKERS",
        "ov_saw_skinny_merge_row<Parts, Workers>(",
        "ov_saw_skinny_merge_row<Parts>(",
    )
    # M03: ov_launch_saw4_selected_hot_tail_musa keeps 256T <4> SMEM cliff violation
    add(
        "M03_hot_tail_merge_256t_cliff",
        "launch_cct",
        "R2_MERGE_DISPATCH_MISMATCH",
        "        if (splits >= 32)\n"
        "            ov_saw_selected_merge<4, 2><<<dim3(heads, n), 128, 0, st>>>",
        "        if (splits >= 32)\n"
        "            ov_saw_selected_merge<4><<<dim3(heads, n), 256, 0, st>>>",
    )
    # M04: attend_selected_turbo3 under MUSA keeps 256T <4> SMEM cliff violation
    add(
        "M04_turbo3_merge_256t_cliff",
        "audit",
        "R2_MUSA_SMEM_CLIFF_VIOLATION",
        "#if defined(__MUSA_BUILD__)\n"
        "                ov_saw_selected_merge<4, 2><<<dim3(heads, n), 128, 0, st>>>",
        "#if defined(__MUSA_BUILD__)\n"
        "                ov_saw_selected_merge<4><<<dim3(heads, n), 256, 0, st>>>",
    )
    # M05: Non-MUSA attend_selected_turbo3 accidentally changed 64T -> 128T
    add(
        "M05_non_musa_merge_64t_broken",
        "audit",
        "R2_NON_MUSA_CONTRACT_BROKEN",
        "                ov_saw_selected_merge<1><<<dim3(heads, n), 64, 0, st>>>",
        "                ov_saw_selected_merge<1><<<dim3(heads, n), 128, 0, st>>>",
    )
    # M06: HERD_MUSA_QSA_SELECTED_COLD16 defaults OFF instead of ON
    add(
        "M06_env_default_off",
        "env_cct",
        "R3_CCT_MISMATCH",
        "if (!val || !*val || (val[0] == '1' && val[1] == '\\0')) return true;",
        "if (!val || !*val) return false;\n        if (val[0] == '1' && val[1] == '\\0') return true;",
    )
    # M07: HERD_MUSA_QSA_SELECTED_COLD16 silently ignores invalid tokens instead of aborting
    add(
        "M07_env_invalid_no_abort",
        "env_cct",
        "R3_CCT_NO_ABORT",
        "        std::fprintf(stderr, \"[herd-musa] invalid HERD_MUSA_QSA_SELECTED_COLD16='%s'\\n\", val);\n"
        "        std::abort();",
        "        return true;",
    )
    # M08: kUseColdDp4a still hardcodes !Selected
    add(
        "M08_kuse_dp4a_still_not_selected",
        "audit",
        "R4_KUSE_DP4A_BLOCKS_SELECTED",
        "constexpr bool kUseColdDp4a = ColdDp4a && (!Selected || Cold16Fast) && !QrSmem;",
        "constexpr bool kUseColdDp4a = ColdDp4a && !Selected && !QrSmem;",
    )
    # M09: Lazy DevOps endpoints-only check instead of full 16-lane __all_sync
    add(
        "M09_probe_endpoints_only_shortcut",
        "audit",
        "R5_ENDPOINTS_SHORTCUT_DETECTED",
        "const int32_t pi = (lane < Tile) ? sel_p[base + lane] : 0;\n"
        "                        const bool ok = (lane >= Tile) ||\n"
        "                            (p0 >= 0 && int64_t(pi) == int64_t(p0) + int64_t(lane) &&\n"
        "                             (int64_t(p0) + int64_t(Tile - 1)) < sa.sel_cold_end);\n"
        "                        const int all_ok = (__all_sync(0xffffffffu, ok) != 0) ? 1 : 0;",
        "const int all_ok = (p0 >= 0 && sel_p[base + 15] == p0 + 15 && "
        "(int64_t(p0) + 15) < sa.sel_cold_end) ? 1 : 0;",
    )
    # M10: 32-bit overflow vulnerability in cold_end check
    add(
        "M10_probe_int32_overflow",
        "audit",
        "R5_INT64_COLD_END_MISSING",
        "(int64_t(p0) + int64_t(Tile - 1)) < sa.sel_cold_end",
        "(p0 + (Tile - 1)) < sa.sel_cold_end",
    )
    # M11: Divergent __syncthreads() placed inside `if (wave == 0)` (deadlocks waves 1..3!)
    add(
        "M11_divergent_syncthreads_wave0",
        "audit",
        "R8_DIVERGENT_BARRIER",
        "                        if (lane == 0) s_is_last = all_ok;\n"
        "                    }\n"
        "                    __syncthreads();",
        "                        if (lane == 0) s_is_last = all_ok;\n"
        "                        __syncthreads();\n"
        "                    }",
    )
    # M12: Extra __shared__ variable violates 0 B SMEM budget
    add(
        "M12_extra_shared_smem_var",
        "audit",
        "R8_EXTRA_SMEM_VAR",
        "    __shared__ int s_is_last;",
        "    __shared__ int s_is_last;\n    __shared__ int s_cold16_ok;",
    )
    # M13: Fast cold16 arm advances by HotTile instead of Tile
    add(
        "M13_wrong_advance_hottile",
        "audit",
        "R6_BASE_ADVANCE_TILE_MISSING",
        "                base += Tile;\n                continue;",
        "                base += HotTile;\n                continue;",
    )
    # M14: COLD16=0 with DP4A=1 mistakenly dispatches <true, false>
    add(
        "M14_cold16_off_leaks_dp4a",
        "launch_cct",
        "R7_DISPATCH_MISMATCH",
        "        } else {\n"
        "            ov_saw_selected_hot<false, false><<<dim3(kv_heads, splits, n), 128, 0, st>>>(",
        "        } else if (use_dp4a) {\n"
        "            ov_saw_selected_hot<true, false><<<dim3(kv_heads, splits, n), 128, 0, st>>>(",
    )
    # M15: Legacy ov_saw_regq_hottail_scan<true>(...) parity removed
    add(
        "M15_selected_hot_breaks_legacy_parity",
        "audit",
        "R7_LEGACY_AUDIT_PARITY_MISSING",
        "    if constexpr (!Cold16Fast && !ColdDp4a) {\n"
        "        ov_saw_regq_hottail_scan<true>(\n"
        "            query, kc, ks, vc, vs, hot_k, hot_v, rec, kv_heads,\n"
        "            0, capacity, capacity, scale, splits, stride, 0, 0, 0, ids);\n"
        "    } else {",
        "    if constexpr (true) {",
    )
    # M16: Banned __shfl_down_sync introduced in scan
    add(
        "M16_banned_shfl_down_sync",
        "audit",
        "R8_BANNED_SHFL_DOWN",
        "const int all_ok = (__all_sync(0xffffffffu, ok) != 0) ? 1 : 0;",
        "const int all_ok = (__all_sync(0xffffffffu, ok) != 0) ? 1 : 0; (void)__shfl_down_sync(0xffffffffu, all_ok, 1);",
    )

    return muts


# =============================================================================
# 6. UnitTest Entry Points
# =============================================================================


class WaveCdm13dSparseCold16Test(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.live_src = SRC_ATTN_HIP.read_text(encoding="utf-8")

    def test_r1_r8_live_structural_and_hardware_audit(self) -> None:
        """Audit live `attention_overhaul.hip` against R1..R8 structural & MUSA hardware contracts."""
        errs = audit_cdm13d_source(self.live_src)
        self.assertEqual(errs, [], "CDM-13D structural/hardware audit failed:\n" + "\n".join(errs))

    def test_r3_live_env_cold16_failclosed_cct(self) -> None:
        """Real g++ -std=c++17 subprocess CCT for `HERD_MUSA_QSA_SELECTED_COLD16`."""
        errs = run_env_failclosed_cct(self.live_src)
        self.assertEqual(errs, [], "CDM-13D env fail-closed CCT failed:\n" + "\n".join(errs))

    def test_r2_r7_live_launcher_dispatch_cct(self) -> None:
        """Real g++ -std=c++17 CCT for 2x2 env dispatch & merge<4,2> 128T cliff fix."""
        errs = run_launcher_dispatch_cct(self.live_src)
        self.assertEqual(errs, [], "CDM-13D launcher dispatch CCT failed:\n" + "\n".join(errs))

    def test_r5_r6_cpp_math_and_adversarial_oracle(self) -> None:
        """High-fidelity C++17 numerical & semantic oracle (killer mid-tile, INT32_MAX, b2_2200 32-split)."""
        errs = run_cpp_math_oracle()
        self.assertEqual(errs, [], "CDM-13D C++ math/semantic oracle failed:\n" + "\n".join(errs))

    def test_r4_golden_zero_false_positives(self) -> None:
        """Verify two heterogeneous Golden references pass all 3 verifiers cleanly (0 false positives)."""
        for label, src in (("GOLDEN_MINIMAL_CPP", GOLDEN_MINIMAL_CPP), ("GOLDEN_STYLE_B_CPP", GOLDEN_STYLE_B_CPP)):
            a_errs = audit_cdm13d_source(src)
            self.assertEqual(a_errs, [], f"{label} failed static audit:\n" + "\n".join(a_errs))
            e_errs = run_env_failclosed_cct(src)
            self.assertEqual(e_errs, [], f"{label} failed env CCT:\n" + "\n".join(e_errs))
            l_errs = run_launcher_dispatch_cct(src)
            self.assertEqual(l_errs, [], f"{label} failed launcher CCT:\n" + "\n".join(l_errs))

    def test_r4_single_fault_mutants_all_killed(self) -> None:
        """All 16 adversarial single-fault mutants MUST be caught by their exact expected rule."""
        mutants = build_single_fault_mutants()
        self.assertGreaterEqual(len(mutants), 12)
        failures: List[str] = []
        for name, kind, expected_tag, msrc in mutants:
            if kind == "audit":
                errs = audit_cdm13d_source(msrc)
            elif kind == "env_cct":
                errs = run_env_failclosed_cct(msrc)
            elif kind == "launch_cct":
                errs = run_launcher_dispatch_cct(msrc)
            else:
                raise AssertionError(f"Unknown verifier kind {kind}")
            if not errs:
                failures.append(f"{name} ({kind}): SURVIVED UNDETECTED")
            elif not any(expected_tag in e for e in errs):
                failures.append(
                    f"{name} ({kind}): killed by wrong rule (expected {expected_tag!r}, got {errs!r})"
                )
        self.assertEqual(failures, [], "Adversarial mutant verification failures:\n" + "\n".join(failures))


if __name__ == "__main__":
    unittest.main(verbosity=2)
