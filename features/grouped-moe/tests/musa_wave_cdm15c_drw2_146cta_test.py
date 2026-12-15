#!/usr/bin/env python3
"""Wave CDM-15C adversarial TDD suite: DRW2 Phase A+B 146-CTA merge.

Covers ordered requirements R1..R5:
  R1: 146-CTA full-wave `lin_mixed` (4-matrix dense / 5-matrix sparse, n=2) +
      `q4_prep_5in1_window_musa(..., rows=2, hot_k=nullptr, hot_v=nullptr)` +
      sparse row-1 `head_norm_rope(idx_qraw_+iq, ..., at+3)` with zero CF-04
      18-CTA `herd_imma_qsa_mixed_prep_rN` usage.
  R2: Zero-coupling weak C ABI (`herd_q4_drw2_prep_pair`, `herd_q4_drw2_attend_row1`),
      null-checked dispatch + fallback, zero cross-module includes/CMake deps,
      zero `__MUSA_BUILD__==0` leakage.
  R3: Exception-safe RAII pointer shift of ONLY `e->q_` (+hq) & `e->qg_` (+2*hq)
      (never `e->att_`), `q4apply(..., row=0, n=1, q_rotated=true)` +
      `q4project_out(..., 1)`, and full preservation of `m10a4` DRW2 locks.
  R4: Fail-closed `HERD_MUSA_DRW2_FUSE_PREP` env parser (compiled C++17 subprocess)
      + table-driven C++17 CCT behavioral oracle & negative controls.
  R5: Meta-QA: 2 heterogeneous Goldens (0% FP) + 15 single-fault mutants (100% kill).
"""

from __future__ import annotations

import os
import re
import signal
import subprocess
import tempfile
import unittest
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[3]
SEAMS_CPP = REPO_ROOT / "features" / "grouped-moe" / "src" / "seams.cpp"
SEAMS_CUDA_CPP = REPO_ROOT / "features" / "turboquant-kv" / "src" / "seams_cuda.cpp"
GROUPED_MOE_DIR = REPO_ROOT / "features" / "grouped-moe"
GROUPED_MOE_CMAKE = GROUPED_MOE_DIR / "CMakeLists.txt"

_PREP_SYM = "herd_q4_drw2_prep_pair"
_ATTEND_SYM = "herd_q4_drw2_attend_row1"
_ENV_NAME = "HERD_MUSA_DRW2_FUSE_PREP"


# ---------------------------------------------------------------------------
# Lexical / preprocessor / balanced-delimiter helpers
# ---------------------------------------------------------------------------

def strip_cpp_comments(src: str) -> str:
    """Strip C/C++ comments while preserving string/char literals and line count."""
    out: List[str] = []
    i, n = 0, len(src)
    while i < n:
        c = src[i]
        nxt = src[i + 1] if i + 1 < n else ""
        if c in ('"', "'"):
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
        if c == "/" and nxt == "/":
            i += 2
            while i < n and src[i] != "\n":
                i += 1
            continue
        if c == "/" and nxt == "*":
            i += 2
            while i + 1 < n and not (src[i] == "*" and src[i + 1] == "/"):
                if src[i] == "\n":
                    out.append("\n")
                i += 1
            i = min(n, i + 2)
            continue
        out.append(c)
        i += 1
    return "".join(out)


def preprocess_musa(src: str, musa_enabled: bool) -> str:
    """Evaluate `#if`/`#ifdef`/`#ifndef` blocks testing `__MUSA_BUILD__`."""
    # Stack entries: (is_musa_cond, active_branch, taken_any)
    stack: List[Tuple[bool, bool, bool]] = []
    out: List[str] = []

    def all_active() -> bool:
        return all(act for _, act, _ in stack)

    def eval_musa_expr(expr: str) -> Optional[bool]:
        e = expr.strip()
        if re.fullmatch(r"(?:defined\s*\(\s*__MUSA_BUILD__\s*\)|defined\s+__MUSA_BUILD__|__MUSA_BUILD__)", e):
            return musa_enabled
        if re.fullmatch(r"!\s*(?:defined\s*\(\s*__MUSA_BUILD__\s*\)|defined\s+__MUSA_BUILD__|__MUSA_BUILD__)", e):
            return not musa_enabled
        return None

    for line in src.splitlines(keepends=True):
        s = line.lstrip()
        m_if = re.match(r"#\s*(ifdef|ifndef|if)\b(.*)", s)
        m_elif = re.match(r"#\s*elif\b(.*)", s)
        m_else = re.match(r"#\s*else\b", s)
        m_end = re.match(r"#\s*endif\b", s)

        if m_if:
            kind, rest = m_if.group(1), m_if.group(2).strip()
            val: Optional[bool] = None
            if kind == "ifdef" and re.match(r"__MUSA_BUILD__\b", rest):
                val = musa_enabled
            elif kind == "ifndef" and re.match(r"__MUSA_BUILD__\b", rest):
                val = not musa_enabled
            elif kind == "if":
                val = eval_musa_expr(rest)
            if val is not None:
                stack.append((True, val, val))
                out.append("\n")
            else:
                stack.append((False, True, True))
                out.append(line if all_active() else "\n")
        elif m_elif and stack:
            is_m, _, taken = stack[-1]
            if is_m:
                val = eval_musa_expr(m_elif.group(1))
                act = (not taken) and (True if val is None else val)
                stack[-1] = (True, act, taken or act)
                out.append("\n")
            else:
                out.append(line if all_active() else "\n")
        elif m_else and stack:
            is_m, _, taken = stack[-1]
            if is_m:
                stack[-1] = (True, not taken, True)
                out.append("\n")
            else:
                out.append(line if all_active() else "\n")
        elif m_end and stack:
            is_m, _, _ = stack.pop()
            out.append("\n" if is_m else (line if all_active() else "\n"))
        else:
            out.append(line if all_active() else "\n")
    return "".join(out)


def find_matching(s: str, open_idx: int, open_ch: str = "{", close_ch: str = "}") -> int:
    """Return index of delimiter matching `s[open_idx]`, skipping string/char literals."""
    depth = 0
    i, n = open_idx, len(s)
    while i < n:
        c = s[i]
        if c in ('"', "'"):
            q = c
            i += 1
            while i < n:
                if s[i] == "\\" and i + 1 < n:
                    i += 2
                    continue
                ch = s[i]
                i += 1
                if ch == q:
                    break
            continue
        if c == open_ch:
            depth += 1
        elif c == close_ch:
            depth -= 1
            if depth == 0:
                return i
        i += 1
    return -1


def extract_function_def(src: str, name: str) -> Optional[Tuple[str, str]]:
    """Extract `(signature, body)` for a C++ function definition named `name`."""
    pat = re.compile(rf"(?<![\w~]){re.escape(name)}\s*\(")
    for m in pat.finditer(src):
        # Skip member calls (`->name`, `.name`) or control keywords.
        line_start = src.rfind("\n", 0, m.start()) + 1
        prefix_same_line = src[line_start:m.start()]
        if re.search(r"(?:->|\.|::)\s*$", prefix_same_line):
            # Allow qualified definitions like `ns::name` only if a return type precedes it.
            if not re.search(r"\b(?:bool|void|int|auto|float|size_t)\b", prefix_same_line):
                continue
        if re.search(r"\b(?:return|if|while|for|switch)\s*$", prefix_same_line):
            continue
        p_open = m.end() - 1
        p_close = find_matching(src, p_open, "(", ")")
        if p_close < 0:
            continue
        tail = src[p_close + 1:]
        m_brace = re.match(
            r"\s*(?:const\b\s*)?(?:noexcept(?:\s*\([^)]*\))?\s*)?"
            r"(?:__attribute__\s*\(\([^)]*\)\)\s*)*(\{|;)",
            tail,
        )
        if not m_brace or m_brace.group(1) != "{":
            continue
        b_open = p_close + 1 + m_brace.start(1)
        b_close = find_matching(src, b_open, "{", "}")
        if b_close < 0:
            continue
        sig_start = max(0, src.rfind("\n", 0, max(0, line_start - 1)))
        sig = src[sig_start:b_open].strip()
        return sig, src[b_open + 1:b_close]
    return None


def split_top_level_args(arg_str: str) -> List[str]:
    """Split a C++ argument list on top-level commas."""
    if not arg_str.strip():
        return []
    args: List[str] = []
    cur: List[str] = []
    dp = db = ds = 0
    i, n = 0, len(arg_str)
    while i < n:
        c = arg_str[i]
        if c in ('"', "'"):
            q = c
            cur.append(c)
            i += 1
            while i < n:
                ch = arg_str[i]
                cur.append(ch)
                if ch == "\\" and i + 1 < n:
                    cur.append(arg_str[i + 1])
                    i += 2
                    continue
                i += 1
                if ch == q:
                    break
            continue
        if c == "(":
            dp += 1
        elif c == ")":
            dp -= 1
        elif c == "{":
            db += 1
        elif c == "}":
            db -= 1
        elif c == "[":
            ds += 1
        elif c == "]":
            ds -= 1
        elif c == "," and dp == 0 and db == 0 and ds == 0:
            args.append("".join(cur).strip())
            cur = []
            i += 1
            continue
        cur.append(c)
        i += 1
    args.append("".join(cur).strip())
    return args


def extract_calls_with_args(body: str, callee_regex: str) -> List[Tuple[int, str, List[str]]]:
    """Find all calls matching `callee_regex(...)`, returning `(pos, text, args)`."""
    pat = re.compile(rf"(?:{callee_regex})\s*\(")
    calls: List[Tuple[int, str, List[str]]] = []
    for m in pat.finditer(body):
        p_open = m.end() - 1
        p_close = find_matching(body, p_open, "(", ")")
        if p_close < 0:
            continue
        args = split_top_level_args(body[p_open + 1:p_close])
        calls.append((m.start(), body[m.start():p_close + 1], args))
    return calls


def _is_null_arg(expr: str) -> bool:
    s = re.sub(r"\s+", "", expr)
    return s in ("nullptr", "NULL", "0", "static_cast<uint16_t*>(nullptr)", "(uint16_t*)nullptr")


# ---------------------------------------------------------------------------
# R1..R4 static & subprocess auditors
# ---------------------------------------------------------------------------

def audit_r1_146cta_no_cf04(seams_cuda_src: str) -> List[str]:
    """R1: 146-CTA full-wave `lin_mixed` + `q4_prep_5in1_window_musa(rows=2, null hot)` + sparse `at+3`."""
    errs: List[str] = []
    musa_src = preprocess_musa(strip_cpp_comments(seams_cuda_src), True)
    fn = extract_function_def(musa_src, _PREP_SYM)
    if not fn:
        return [f"R1_PREP_MISSING: `{_PREP_SYM}` definition not found under __MUSA_BUILD__"]
    _, body = fn

    # CF-04 hard ban: never call 18-CTA fused mixed prep kernel on blk.40 all-U8 weights.
    if re.search(r"\bherd_imma_qsa_mixed_prep_rN\b", body):
        errs.append("R1_CF04_FORBIDDEN_MIXED_PREP_RN: must not invoke 18-CTA `herd_imma_qsa_mixed_prep_rN`")

    # Full-wave `lin_mixed` with dense 4-matrix and sparse 5-matrix (rows == 2) + failure fallback.
    lm_calls = extract_calls_with_args(body, r"\blin_mixed\b")
    if not lm_calls:
        errs.append("R1_LIN_MIXED_MISSING: missing full-wave `e->lin_mixed(...)` call")
    else:
        has_n2 = any(any(re.fullmatch(r"2u?", a.strip()) for a in args) for _, _, args in lm_calls)
        if not has_n2:
            errs.append("R1_LIN_MIXED_NOT_N2: `lin_mixed` must execute with `n = 2`")
        has_dense_4 = (
            all(re.search(rf"\b{k}\b", body) for k in ("wq", "wk", "wv", "idx_k_proj"))
            and all(re.search(rf"\b{k}\b", body) for k in ("qg_", "kraw_", "v_", "idx_kraw_"))
        )
        has_sparse_5 = (
            bool(re.search(r"\bidx_q_proj\b", body))
            and bool(re.search(r"\bidx_qraw_\b", body))
            and bool(re.search(r"\bsparse\b", body))
            and bool(re.search(r"\b5\b|idx_q_proj.*idx_k_proj|idx_k_proj.*idx_q_proj", body, re.S))
        )
        if not has_dense_4:
            errs.append("R1_LIN_MIXED_DENSE_INCOMPLETE: missing 4-matrix dense `{wq, wk, wv, idx_k_proj}` projection")
        if not has_sparse_5:
            errs.append("R1_LIN_MIXED_SPARSE_MISSING: missing 5-matrix sparse `idx_q_proj -> idx_qraw_` projection")

        # Every `lin_mixed` result must be checked and return false on failure.
        checked_direct = bool(re.search(r"if\s*\(\s*!\s*[^;{]*\blin_mixed\s*\(", body))
        assigned_vars = set(re.findall(r"\b(\w+)\s*=\s*[^;=]*\blin_mixed\s*\(", body))
        checked_var = any(
            re.search(rf"\bif\s*\([^)]*(?:!\s*{re.escape(v)}\b|\b{re.escape(v)}\s*==\s*false\b)", body)
            for v in assigned_vars
        )
        has_ret_false = bool(re.search(r"\breturn\s+false\s*;", body))
        if not ((checked_direct or checked_var) and has_ret_false):
            errs.append("R1_LIN_MIXED_NO_FAIL_FALLBACK: `lin_mixed` false return must trigger `return false` fallback")

    # 1x `q4_prep_5in1_window_musa(..., rows=2, ..., hot_k=nullptr, hot_v=nullptr)`
    prep_calls = extract_calls_with_args(body, r"\bq4_prep_5in1_window_musa\b")
    if len(prep_calls) != 1:
        errs.append(f"R1_PREP_5IN1_COUNT: expected exactly 1 `q4_prep_5in1_window_musa` call, found {len(prep_calls)}")
    else:
        _, _, pargs = prep_calls[0]
        if len(pargs) < 23 or len(pargs) > 27:
            errs.append(f"R1_PREP_5IN1_ARITY: unexpected argument count {len(pargs)} (expected 23..27)")
        else:
            if not re.fullmatch(r"2u?", pargs[19].strip()):
                errs.append(f"R1_PREP_5IN1_ROWS_NOT_2: arg[19] `rows` must be `2`, got `{pargs[19]}`")
            if len(pargs) >= 24 and not _is_null_arg(pargs[23]):
                errs.append(f"R1_PREP_5IN1_HOT_K_NONNULL: blk.40 has no hot-tail; `hot_k` must be nullptr, got `{pargs[23]}`")
            if len(pargs) >= 25 and not _is_null_arg(pargs[24]):
                errs.append(f"R1_PREP_5IN1_HOT_V_NONNULL: blk.40 has no hot-tail; `hot_v` must be nullptr, got `{pargs[24]}`")

    # Sparse row-1 `head_norm_rope(idx_qraw_ + iq, ..., idx_q_, ..., n=1, ..., at ? at + 3 : nullptr)`
    hnr_calls = extract_calls_with_args(body, r"\bhead_norm_rope\b")
    if not hnr_calls:
        errs.append("R1_SPARSE_IDXQ_ROPE_MISSING: sparse branch must run `head_norm_rope` on row-1 `idx_qraw_ + iq`")
    else:
        _, _, hargs = hnr_calls[0]
        joined = ", ".join(hargs)
        has_row1_src = any(
            ("idx_qraw_" in a) and ("+" in a) for a in hargs[:2]
        ) or bool(re.search(r"\bidx_qraw_\s*\+", body))
        has_dst = any("idx_q_" in a for a in hargs)
        has_turn_at3 = any(re.search(r"\bat\s*\+\s*3\b", a) for a in hargs) or bool(
            re.search(r"\bat\s*\+\s*3\b", body)
            and any(re.search(r"\bturn\w*\b|\bat\w*\b", a) for a in hargs[4:])
        )
        bad_turn_offset = any(re.search(r"\bat\s*\+\s*[12]\b", a) for a in hargs) or bool(
            re.search(r"\bturn\w*\s*=\s*[^;]*\bat\s*\+\s*[12]\b", body)
        )
        has_n1 = any(re.fullmatch(r"1u?", a.strip()) for a in hargs)
        if not has_row1_src:
            errs.append(f"R1_SPARSE_IDXQ_ROW1_OFFSET_MISSING: `head_norm_rope` must read row-1 `idx_qraw_ + iq` (got `{joined}`)")
        if not has_dst:
            errs.append("R1_SPARSE_IDXQ_DST_MISSING: `head_norm_rope` must write `e->idx_q_`")
        if bad_turn_offset or not has_turn_at3:
            errs.append(
                f"R1_SPARSE_IDXQ_TURN_NOT_AT3: row-1 turn pointer must use `at + 3` (`h_at[3] == turn_next`), got `{joined}`"
            )
        if not has_n1:
            errs.append(f"R1_SPARSE_IDXQ_N_NOT_1: sparse `head_norm_rope` must process `n = 1` row, got `{joined}`")
    return errs


def audit_r2_weak_abi_and_decoupling(
    seams_src: str,
    seams_cuda_src: str,
    grouped_moe_files: Dict[str, str],
    grouped_moe_cmake: str,
) -> List[str]:
    """R2: Weak C ABI zero-coupling, null checks, zero cross-module includes/CMake deps, zero MUSA=0 leak."""
    errs: List[str] = []

    # 1) Zero cross-module `#include` inside features/grouped-moe/{src,include}
    forbidden_inc = re.compile(
        r'#\s*include\s*[<"][^>"]*(?:turboquant-kv|saw4_gpu\.hpp|turbo3_gpu\.hpp|turbo4_gpu\.hpp)[^>"]*[>"]'
    )
    for rel_path, text in grouped_moe_files.items():
        clean = strip_cpp_comments(text)
        if forbidden_inc.search(clean):
            errs.append(f"R2_FORBIDDEN_CROSS_MODULE_INCLUDE: `{rel_path}` includes turboquant-kv header")

    # 2) Zero turboquant-kv dependency in features/grouped-moe/CMakeLists.txt
    cmake_clean = "\n".join(ln.split("#", 1)[0] for ln in grouped_moe_cmake.splitlines())
    if re.search(r"\bturboquant-kv\b|\bturboquant_kv\b", cmake_clean):
        errs.append("R2_FORBIDDEN_CMAKE_DEP: `features/grouped-moe/CMakeLists.txt` references turboquant-kv")

    # 3) Weak `extern "C"` declarations in seams.cpp (supports prefix or suffix `__attribute__((weak))`)
    seams_clean = strip_cpp_comments(seams_src)
    for sym in (_PREP_SYM, _ATTEND_SYM):
        decl_pat = re.compile(
            rf'extern\s+"C"\s*(?:\{{[^}}]*\b{sym}\b[^}}]*\}}|[^;]*\b{sym}\s*\([^;]*;)',
            re.S,
        )
        m = decl_pat.search(seams_clean)
        if not m:
            errs.append(f"R2_WEAK_DECL_MISSING: `extern \"C\"` declaration for `{sym}` missing in seams.cpp")
        elif not re.search(r"__attribute__\s*\(\(\s*(?:[^)]*,\s*)?weak(?:\s*,[^)]*)?\s*\)\)", m.group(0)):
            errs.append(f"R2_WEAK_ATTR_MISSING: declaration for `{sym}` in seams.cpp lacks `__attribute__((weak))`")

    # 4) Null-checked dispatch of both weak symbols in `sym_pp_draft_rows1_step0_fused_argmax`
    drw2 = extract_function_def(seams_clean, "sym_pp_draft_rows1_step0_fused_argmax")
    if not drw2:
        errs.append("R2_DRW2_FN_MISSING: `sym_pp_draft_rows1_step0_fused_argmax` not found in seams.cpp")
    else:
        _, dbody = drw2
        for sym in (_PREP_SYM, _ATTEND_SYM):
            if not re.search(rf"\b{sym}\s*\(", dbody):
                errs.append(f"R2_DRW2_CALL_MISSING: `{sym}` not called in DRW2")
                continue
            null_checked = bool(
                re.search(rf"&\s*{sym}\b", dbody)
                or re.search(rf"\b{sym}\s*(?:!=|==)\s*(?:nullptr|NULL|0)\b", dbody)
                or re.search(rf"(?:if\s*\(|&&|\|\|)\s*!?\s*{sym}(?!\s*\()", dbody)
                or re.search(rf"\bauto\s*\*\s*\w+\s*=\s*&?\s*{sym}\b", dbody)
            )
            if not null_checked:
                errs.append(f"R2_WEAK_CALL_UNCHECKED: weak symbol `{sym}` called in DRW2 without null check")

    # 5) `seams_cuda.cpp`: exported under MUSA=1 with `extern "C"`, zero leakage under MUSA=0
    cuda_clean = strip_cpp_comments(seams_cuda_src)
    cuda_musa = preprocess_musa(cuda_clean, True)
    cuda_nomusa = preprocess_musa(cuda_clean, False)
    for sym in (_PREP_SYM, _ATTEND_SYM):
        if re.search(rf"\b{sym}\b", cuda_nomusa):
            errs.append(f"R2_MUSA0_LEAK: `{sym}` leaks into non-MUSA (`__MUSA_BUILD__ == 0`) build in seams_cuda.cpp")
        fn = extract_function_def(cuda_musa, sym)
        if not fn:
            errs.append(f"R2_EXPORT_DEF_MISSING: `{sym}` definition missing under MUSA=1 in seams_cuda.cpp")
        else:
            # Must be inside `extern "C"` linkage (either direct prefix or enclosing `extern "C" { ... }`).
            sig, _ = fn
            has_direct = bool(re.search(r'extern\s+"C"', sig))
            has_block = False
            if not has_direct:
                idx = cuda_musa.find(sym + "(")
                for em in re.finditer(r'extern\s+"C"\s*\{', cuda_musa):
                    end = find_matching(cuda_musa, em.end() - 1, "{", "}")
                    if em.start() < idx < end:
                        has_block = True
                        break
            if not (has_direct or has_block):
                errs.append(f"R2_EXPORT_NOT_EXTERN_C: `{sym}` in seams_cuda.cpp must have `extern \"C\"` linkage")
    return errs


def audit_r3_raii_isolation_and_m10a4(seams_src: str, seams_cuda_src: str) -> List[str]:
    """R3: Exception-safe RAII shift of ONLY `q_` & `qg_` (never `att_`), plus `m10a4` DRW2 preservation."""
    errs: List[str] = []
    cuda_musa = preprocess_musa(strip_cpp_comments(seams_cuda_src), True)
    att_fn = extract_function_def(cuda_musa, _ATTEND_SYM)
    if not att_fn:
        errs.append(f"R3_ATTEND_MISSING: `{_ATTEND_SYM}` definition not found under __MUSA_BUILD__")
    else:
        _, abody = att_fn
        # Never mutate `e->att_` (`q4project_out` reads `e->att_[0]`).
        if re.search(r"->\s*att_\s*(?:\+=|-=|=)(?!=)", abody):
            errs.append("R3_ATT_PTR_MUTATED: `herd_q4_drw2_attend_row1` must NEVER shift/modify `e->att_`")

        # Must shift both `q_` (+hq) and `qg_` (+2*hq) and restore both inside a RAII destructor.
        if not re.search(r"->\s*q_\s*(?:\+=|=[^=]*\+)", abody):
            errs.append("R3_Q_SHIFT_MISSING: must shift `e->q_` by `+ hq`")
        if not re.search(r"->\s*qg_\s*(?:\+=|=[^=]*\+)", abody):
            errs.append("R3_QG_SHIFT_MISSING: must shift `e->qg_` by `+ 2 * hq`")

        dtor_matches = list(re.finditer(r"~\s*(\w+)\s*\(\s*\)\s*(?:noexcept\s*)?\{", abody))
        raii_ok = False
        for dm in dtor_matches:
            b_open = dm.end() - 1
            b_close = find_matching(abody, b_open, "{", "}")
            if b_close < 0:
                continue
            dbody = abody[b_open + 1:b_close]
            restores_direct = bool(re.search(r"\bq_\s*=", dbody) and re.search(r"\bqg_\s*=", dbody))
            restores_ref = bool(
                re.search(r"\bq_ref\s*=|\bq_ptr\s*=", dbody)
                and re.search(r"\bqg_ref\s*=|\bqg_ptr\s*=", dbody)
                and re.search(r"e->q_\b", abody)
                and re.search(r"e->qg_\b", abody)
            )
            if restores_direct or restores_ref:
                raii_ok = True
                break
        if not raii_ok:
            errs.append(
                "R3_RAII_GUARD_MISSING: `herd_q4_drw2_attend_row1` must restore `q_` & `qg_` inside a RAII destructor"
            )

        # Must call `q4apply(..., row=0, ..., n=1, ..., q_rotated=true)` and `q4project_out(..., 1)`.
        apply_calls = extract_calls_with_args(abody, r"\bq4apply\b")
        if len(apply_calls) != 1:
            errs.append(f"R3_Q4APPLY_COUNT: expected 1 `q4apply` call, found {len(apply_calls)}")
        else:
            _, _, aargs = apply_calls[0]
            if len(aargs) < 14:
                errs.append(f"R3_Q4APPLY_ARITY: `q4apply` must pass `q_rotated=true` (need >=14 args, got {len(aargs)})")
            else:
                if not re.fullmatch(r"0u?", aargs[5].strip()):
                    errs.append(f"R3_Q4APPLY_ROW_NOT_0: `q4apply` arg[5] `row` must be `0`, got `{aargs[5]}`")
                if not re.fullmatch(r"1u?", aargs[7].strip()):
                    errs.append(f"R3_Q4APPLY_N_NOT_1: `q4apply` arg[7] `n` must be `1`, got `{aargs[7]}`")
                if aargs[13].strip() != "true":
                    errs.append(f"R3_Q4APPLY_QROTATED_NOT_TRUE: `q4apply` arg[13] `q_rotated` must be `true`, got `{aargs[13]}`")

        proj_calls = extract_calls_with_args(abody, r"\bq4project_out\b")
        if len(proj_calls) != 1 or len(proj_calls[0][2]) < 3 or not re.fullmatch(r"1u?", proj_calls[0][2][2].strip()):
            errs.append("R3_Q4PROJECT_OUT_BAD: expected 1 `q4project_out(e, b, 1)` call")

    # Preserve all `m10a4` DRW2 locks in `sym_pp_draft_rows1_step0_fused_argmax`
    seams_clean = strip_cpp_comments(seams_src)
    drw2 = extract_function_def(seams_clean, "sym_pp_draft_rows1_step0_fused_argmax")
    if not drw2:
        errs.append("R3_DRW2_MISSING: `sym_pp_draft_rows1_step0_fused_argmax` not found")
        return errs
    _, dbody = drw2

    eh_calls = extract_calls_with_args(dbody, r"\bq4_mtp_eh_concat\b")
    if len(eh_calls) != 1 or len(eh_calls[0][2]) < 8 or not re.fullmatch(r"2u?", eh_calls[0][2][7].strip()):
        errs.append("R3_M10A4_EH_CONCAT_BROKEN: DRW2 must keep exactly 1 `q4_mtp_eh_concat(..., 2, ...)`")
    if not re.search(r"\brun_d_proj\s*\(\s*2\s*\*\s*e->hc_\s*\)", dbody):
        errs.append("R3_M10A4_DPROJ_BROKEN: DRW2 must keep `run_d_proj(2 * e->hc_)`")
    gr_calls = extract_calls_with_args(dbody, r"e->gr_read\b")
    hc_attn_gr = [c for c in gr_calls if c[2] and "hc_attn" in c[2][0]]
    if len(hc_attn_gr) != 1 or len(hc_attn_gr[0][2]) < 6 or not re.fullmatch(r"2u?", hc_attn_gr[0][2][5].strip()):
        errs.append("R3_M10A4_GR_READ_BROKEN: DRW2 must keep 1 `e->gr_read(B.hc_attn, ..., 2)`")

    br_calls = extract_calls_with_args(dbody, r"e->block_rows\b")
    ba_calls = extract_calls_with_args(dbody, r"e->block_attend\b")
    m_shift_at = re.search(r"e->at_\s*=\s*pb_guard\.saved_at\s*\+\s*2\s*;", dbody)
    m_pb = re.search(r"struct\s+PhaseBShiftGuard\b", dbody)
    if not m_pb or not m_shift_at:
        errs.append("R3_M10A4_PHASEB_GUARD_BROKEN: `PhaseBShiftGuard` or `e->at_ = pb_guard.saved_at + 2;` missing")
    else:
        for fld in ("at_", "r_", "xn_", "gr_inj_attn_"):
            if not re.search(rf"->\s*{fld}\s*=\s*saved_", dbody):
                errs.append(f"R3_M10A4_PHASEB_RESTORE_MISSING: `PhaseBShiftGuard` must restore `{fld}`")
        if not br_calls or br_calls[0][0] >= m_shift_at.start():
            errs.append("R3_M10A4_FALLBACK_BLOCK_ROWS_BROKEN: fallback `e->block_rows(pos_keep, 1)` must precede Phase B shift")
        if not ba_calls or ba_calls[0][0] <= m_shift_at.start():
            errs.append("R3_M10A4_FALLBACK_BLOCK_ATTEND_BROKEN: fallback `e->block_attend(pos_next, 1)` must follow Phase B shift")
    return errs


def _extract_env_helper_fn(seams_clean: str) -> Optional[Tuple[str, str, str]]:
    """Locate the standalone `bool fn()` or inline lambda parsing `HERD_MUSA_DRW2_FUSE_PREP`."""
    idx = seams_clean.find(f'"{_ENV_NAME}"')
    if idx < 0:
        return None
    # 1) Prefer innermost immediately-invoked lambda `[...](...) [-> bool] { ... }()`
    best_lam: Optional[Tuple[int, str, str]] = None
    for m in re.finditer(r"\[\s*\]\s*(?:\(\s*\))?\s*(?:noexcept\s*)?(?:->\s*bool\s*)?\{", seams_clean[:idx]):
        b_open = m.end() - 1
        b_close = find_matching(seams_clean, b_open, "{", "}")
        if b_open < idx < b_close:
            span = b_close - b_open
            if best_lam is None or span < best_lam[0]:
                lbody = seams_clean[b_open + 1:b_close]
                wrapped = f"static bool _cdm15c_env_probe() {{\n{lbody}\n}}"
                best_lam = (span, wrapped, lbody)
    # 2) Also check standalone `bool helper() [noexcept] { ... }`
    best_fn: Optional[Tuple[int, str, str, str]] = None
    for m in re.finditer(r"\bbool\s+(\w+)\s*\(\s*\)\s*(?:noexcept\s*)?\{", seams_clean[:idx]):
        b_open = m.end() - 1
        b_close = find_matching(seams_clean, b_open, "{", "}")
        if b_open < idx < b_close:
            span = b_close - b_open
            if best_fn is None or span < best_fn[0]:
                best_fn = (span, m.group(1), seams_clean[m.start():b_close + 1], seams_clean[b_open + 1:b_close])
    if best_fn and (best_lam is None or best_fn[0] < best_lam[0] + 64):
        return best_fn[1], best_fn[2], best_fn[3]
    if best_lam:
        return "_cdm15c_env_probe", best_lam[1], best_lam[2]
    return None


def audit_r4_env_failclosed(seams_src: str, run_cpp: bool = True) -> List[str]:
    """R4a: Fail-closed `HERD_MUSA_DRW2_FUSE_PREP` env parser (static + compiled C++17 subprocess)."""
    errs: List[str] = []
    seams_clean = strip_cpp_comments(seams_src)
    if f'"{_ENV_NAME}"' not in seams_clean:
        return [f"R4_ENV_MISSING: `{_ENV_NAME}` not found in seams.cpp"]

    fn = _extract_env_helper_fn(seams_clean)
    if not fn:
        return [f"R4_ENV_HELPER_MISSING: no `bool ...()` parser helper enclosing `{_ENV_NAME}`"]
    fn_name, fn_code, fn_body = fn

    if not re.search(r"\b(?:std::)?abort\s*\(", fn_body):
        errs.append(f"R4_ENV_NO_ABORT: `{fn_name}` must fail-closed via `std::abort()` on invalid `{_ENV_NAME}`")
    if not re.search(r"\b(?:std::)?fprintf\s*\(\s*stderr\b|\b(?:std::)?cerr\b", fn_body):
        errs.append(f"R4_ENV_NO_STDERR: `{fn_name}` must emit a stderr diagnostic before aborting")
    if errs or not run_cpp:
        return errs

    # Compile extracted live parser in a C++17 subprocess and exhaustively test valid + invalid values.
    harness = (
        "#include <cstdio>\n#include <cstdlib>\n#include <cstring>\n#include <iostream>\n#include <string>\n\n"
        f"{fn_code}\n\n"
        f"int main() {{ std::printf(\"%d\\n\", {fn_name}() ? 1 : 0); return 0; }}\n"
    )
    with tempfile.TemporaryDirectory(prefix="cdm15c_env_") as td:
        cpp_p = Path(td) / "env_test.cpp"
        bin_p = Path(td) / "env_test"
        cpp_p.write_text(harness, encoding="utf-8")
        c = subprocess.run(["g++", "-O2", "-std=c++17", str(cpp_p), "-o", str(bin_p)], capture_output=True, text=True)
        if c.returncode != 0:
            errs.append(f"R4_ENV_COMPILE_FAIL: failed to compile `{fn_name}` standalone: {c.stderr.strip()}")
            return errs

        valid_cases: Sequence[Tuple[Optional[str], int]] = [
            (None, 1),
            ("", 1),
            ("1", 1),
            ("0", 0),
        ]
        for val, expected in valid_cases:
            env = {k: v for k, v in os.environ.items() if k != _ENV_NAME}
            if val is not None:
                env[_ENV_NAME] = val
            r = subprocess.run([str(bin_p)], env=env, capture_output=True, text=True)
            if r.returncode != 0 or r.stdout.strip() != str(expected):
                errs.append(
                    f"R4_ENV_VALID_MISMATCH: {_ENV_NAME}={val!r} expected rc=0 out={expected}, "
                    f"got rc={r.returncode} out={r.stdout.strip()!r} err={r.stderr.strip()!r}"
                )

        invalid_vals = ["2", "true", "false", "01", "-1", "1 ", " 0", "yes", "off"]
        for bad in invalid_vals:
            env = {k: v for k, v in os.environ.items() if k != _ENV_NAME}
            env[_ENV_NAME] = bad
            r = subprocess.run([str(bin_p)], env=env, capture_output=True, text=True)
            aborted = (r.returncode == -signal.SIGABRT) or (r.returncode == 128 + signal.SIGABRT)
            if not aborted:
                errs.append(f"R4_ENV_INVALID_NOT_ABORTED: {_ENV_NAME}={bad!r} must SIGABRT, got rc={r.returncode}")
            if not r.stderr.strip():
                errs.append(f"R4_ENV_INVALID_EMPTY_STDERR: {_ENV_NAME}={bad!r} aborted with empty stderr")
    return errs


# ---------------------------------------------------------------------------
# R4b: Compiled C++17 CCT behavioral oracle + 4 negative controls
# ---------------------------------------------------------------------------

_CCT_ORACLE_CPP = r"""
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>

enum FaultMode { F_NONE = 0, F_THROW_APPLY = 1, F_THROW_PROJ = 2 };
enum BugMode {
    B_NONE = 0,
    B_SHIFT_ATT = 1,
    B_TURN_AT1 = 2,
    B_QROT_FALSE = 3,
    B_NO_RAII = 4,
};

struct Trace {
    int lin_mats = 0;
    int lin_n = 0;
    int prep_rows = 0;
    int prep_hot_null = -1;
    int rope_calls = 0;
    int rope_src_off = -1;
    int rope_turn_off = -1;
    int rope_n = 0;
    int apply_calls = 0;
    int apply_row = -1;
    int apply_n = 0;
    int apply_qrot = -1;
    int proj_calls = 0;
    int proj_n = 0;
    int fb_rows = 0;
    int fb_attend = 0;
    int threw = 0;
    bool used_fused = false;
    bool q_restored = false;
    bool qg_restored = false;
    bool att_unchanged = false;
    bool apply_saw_q_row1 = false;
    bool apply_saw_att0 = false;
    bool proj_saw_qg_row1 = false;
    bool proj_saw_att0 = false;
};

struct MockEngine {
    static constexpr size_t kHq = 4096;
    float q_buf[2 * kHq] = {};
    float qg_buf[4 * kHq] = {};
    float att_buf[2 * kHq] = {};
    float idx_qraw_buf[2 * 512] = {};
    float idx_q_buf[512] = {};
    long long at_buf[4] = {100, 1000, 101, 1001};

    float* q_ = q_buf;
    float* qg_ = qg_buf;
    float* att_ = att_buf;
    float* idx_qraw_ = idx_qraw_buf;
    float* idx_q_ = idx_q_buf;
    long long* at_ = at_buf;
    int idx_heads_ = 4;
    int idx_dim_ = 128;

    bool lin_ok = true;
    FaultMode fault = F_NONE;
    BugMode bug = B_NONE;
    Trace tr;

    bool lin_mixed(int mats, int n) {
        tr.lin_mats = mats;
        tr.lin_n = n;
        return lin_ok;
    }
    void q4_prep_5in1_window(int rows, void* hot_k, void* hot_v) {
        tr.prep_rows = rows;
        tr.prep_hot_null = (hot_k == nullptr && hot_v == nullptr) ? 1 : 0;
    }
    void head_norm_rope(const float* src, float* dst, int n, const long long* turn_ptr) {
        (void)dst;
        tr.rope_calls++;
        tr.rope_src_off = int(src - idx_qraw_buf);
        tr.rope_turn_off = turn_ptr ? int(turn_ptr - at_buf) : -1;
        tr.rope_n = n;
    }
    void q4apply(int row, int n, bool q_rotated) {
        tr.apply_calls++;
        tr.apply_row = row;
        tr.apply_n = n;
        tr.apply_qrot = q_rotated ? 1 : 0;
        tr.apply_saw_q_row1 = (q_ + size_t(row) * kHq == q_buf + kHq);
        tr.apply_saw_att0 = (att_ + size_t(row) * kHq == att_buf);
        if (fault == F_THROW_APPLY) throw std::runtime_error("apply_fail");
    }
    void q4project_out(int n) {
        tr.proj_calls++;
        tr.proj_n = n;
        tr.proj_saw_qg_row1 = (qg_ == qg_buf + 2 * kHq);
        tr.proj_saw_att0 = (att_ == att_buf);
        if (fault == F_THROW_PROJ) throw std::runtime_error("proj_fail");
    }
    void block_rows(int64_t, int) { tr.fb_rows++; }
    void block_attend(int64_t, int) { tr.fb_attend++; }
};

static bool drw2_prep_pair(MockEngine* e, bool sparse) {
    const int mats = sparse ? 5 : 4;
    if (!e->lin_mixed(mats, 2)) return false;
    e->q4_prep_5in1_window(2, nullptr, nullptr);
    if (sparse) {
        const size_t iq = size_t(e->idx_heads_) * size_t(e->idx_dim_);
        const long long* turn_ptr = (e->bug == B_TURN_AT1) ? (e->at_ + 1) : (e->at_ + 3);
        e->head_norm_rope(e->idx_qraw_ + iq, e->idx_q_, 1, turn_ptr);
    }
    return true;
}

static void drw2_attend_row1(MockEngine* e) {
    struct Guard {
        MockEngine* m;
        float* sq;
        float* sqg;
        bool active;
        ~Guard() {
            if (active) {
                m->q_ = sq;
                m->qg_ = sqg;
            }
        }
    } g{e, e->q_, e->qg_, e->bug != B_NO_RAII};

    e->q_ = g.sq + MockEngine::kHq;
    e->qg_ = g.sqg + 2u * MockEngine::kHq;
    if (e->bug == B_SHIFT_ATT) e->att_ += MockEngine::kHq;

    const bool qrot = (e->bug != B_QROT_FALSE);
    e->q4apply(0, 1, qrot);
    e->q4project_out(1);

    if (e->bug == B_NO_RAII) {
        e->q_ = g.sq;
        e->qg_ = g.sqg;
    }
}

struct Case {
    const char* name;
    bool sparse;
    bool env_on;
    bool has_prep;
    bool has_attend;
    bool lin_ok;
    FaultMode fault;
    // Expected contract signature
    bool exp_fused;
    int exp_lin_mats;
    int exp_prep_rows;
    int exp_rope_calls;
    int exp_apply_calls;
    int exp_proj_calls;
    int exp_fb_rows;
    int exp_fb_attend;
    int exp_threw;
};

static bool run_case(const Case& c, BugMode bug, std::string& diag) {
    MockEngine e;
    e.lin_ok = c.lin_ok;
    e.fault = c.fault;
    e.bug = bug;

    float* const orig_q = e.q_;
    float* const orig_qg = e.qg_;
    float* const orig_att = e.att_;

    try {
        bool fused = false;
        if (c.env_on && c.has_prep && c.has_attend) {
            fused = drw2_prep_pair(&e, c.sparse);
        }
        e.tr.used_fused = fused;
        if (!fused) {
            e.block_rows(100, 1);
            e.block_attend(101, 1);
        } else {
            drw2_attend_row1(&e);
        }
    } catch (const std::runtime_error&) {
        e.tr.threw = 1;
    }

    e.tr.q_restored = (e.q_ == orig_q);
    e.tr.qg_restored = (e.qg_ == orig_qg);
    e.tr.att_unchanged = (e.att_ == orig_att);

    auto fail = [&](const char* why) {
        diag = std::string(c.name) + ": " + why;
        return false;
    };
    if (e.tr.used_fused != c.exp_fused) return fail("used_fused mismatch");
    if (e.tr.lin_mats != c.exp_lin_mats) return fail("lin_mats mismatch");
    if (e.tr.prep_rows != c.exp_prep_rows) return fail("prep_rows mismatch");
    if (c.exp_prep_rows == 2 && e.tr.prep_hot_null != 1) return fail("hot_k/v not null");
    if (e.tr.rope_calls != c.exp_rope_calls) return fail("rope_calls mismatch");
    if (c.exp_rope_calls == 1) {
        if (e.tr.rope_src_off != 512) return fail("rope src != idx_qraw_+iq");
        if (e.tr.rope_turn_off != 3) return fail("rope turn != at+3");
        if (e.tr.rope_n != 1) return fail("rope n != 1");
    }
    if (e.tr.apply_calls != c.exp_apply_calls) return fail("apply_calls mismatch");
    if (c.exp_apply_calls == 1) {
        if (e.tr.apply_row != 0 || e.tr.apply_n != 1) return fail("apply row/n != 0/1");
        if (e.tr.apply_qrot != 1) return fail("apply q_rotated != true");
        if (!e.tr.apply_saw_q_row1) return fail("apply did not see q_+hq");
        if (!e.tr.apply_saw_att0) return fail("apply did not write att_[0]");
    }
    if (e.tr.proj_calls != c.exp_proj_calls) return fail("proj_calls mismatch");
    if (c.exp_proj_calls == 1) {
        if (e.tr.proj_n != 1) return fail("proj n != 1");
        if (!e.tr.proj_saw_qg_row1) return fail("proj did not see qg_+2*hq");
        if (!e.tr.proj_saw_att0) return fail("proj did not read att_[0]");
    }
    if (e.tr.fb_rows != c.exp_fb_rows || e.tr.fb_attend != c.exp_fb_attend) return fail("fallback mismatch");
    if (e.tr.threw != c.exp_threw) return fail("throw flag mismatch");
    if (!e.tr.q_restored || !e.tr.qg_restored) return fail("q_/qg_ leaked (not restored)");
    if (!e.tr.att_unchanged) return fail("att_ mutated");
    return true;
}

int main() {
    // 12 table-driven Algorithm-G CCT rows covering feasible interactions (error-prone first):
    const Case kRows[] = {
        // name,                 sparse, env,  prep, att,  lin,  fault,         fused, mats, prows, rope, app, proj, fbr, fba, thr
        {"R01_sparse_fused_ok",   true,  true, true, true, true, F_NONE,        true,  5,    2,     1,    1,   1,    0,   0,   0},
        {"R02_dense_fused_ok",    false, true, true, true, true, F_NONE,        true,  4,    2,     0,    1,   1,    0,   0,   0},
        {"R03_sparse_lin_fail",   true,  true, true, true, false,F_NONE,        false, 5,    0,     0,    0,   0,    1,   1,   0},
        {"R04_dense_lin_fail",    false, true, true, true, false,F_NONE,        false, 4,    0,     0,    0,   0,    1,   1,   0},
        {"R05_env_off_sparse",    true,  false,true, true, true, F_NONE,        false, 0,    0,     0,    0,   0,    1,   1,   0},
        {"R06_env_off_dense",     false, false,true, true, true, F_NONE,        false, 0,    0,     0,    0,   0,    1,   1,   0},
        {"R07_weak_no_prep",      true,  true, false,true, true, F_NONE,        false, 0,    0,     0,    0,   0,    1,   1,   0},
        {"R08_weak_no_attend",    false, true, true, false,true, F_NONE,        false, 0,    0,     0,    0,   0,    1,   1,   0},
        {"R09_weak_both_null",    true,  true, false,false,true, F_NONE,        false, 0,    0,     0,    0,   0,    1,   1,   0},
        {"R10_throw_in_apply",    true,  true, true, true, true, F_THROW_APPLY, true,  5,    2,     1,    1,   0,    0,   0,   1},
        {"R11_throw_in_proj",     false, true, true, true, true, F_THROW_PROJ,  true,  4,    2,     0,    1,   1,    0,   0,   1},
        {"R12_sparse_throw_proj", true,  true, true, true, true, F_THROW_PROJ,  true,  5,    2,     1,    1,   1,    0,   0,   1},
    };
    std::string diag;
    for (const auto& c : kRows) {
        if (!run_case(c, B_NONE, diag)) {
            std::fprintf(stderr, "CCT_FAIL %s\n", diag.c_str());
            return 1;
        }
    }
    // 4 negative controls MUST be caught by the oracle:
    struct Neg { const char* id; const Case& row; BugMode bug; };
    const Neg kNegs[] = {
        {"NC1_SHIFT_ATT",   kRows[1], B_SHIFT_ATT},
        {"NC2_TURN_AT1",    kRows[0], B_TURN_AT1},
        {"NC3_QROT_FALSE",  kRows[1], B_QROT_FALSE},
        {"NC4_NO_RAII_EXC", kRows[9], B_NO_RAII},
    };
    for (const auto& nc : kNegs) {
        if (run_case(nc.row, nc.bug, diag)) {
            std::fprintf(stderr, "NEG_CTRL_ESCAPED %s\n", nc.id);
            return 2;
        }
    }
    std::printf("CCT_ORACLE_OK rows=%zu negs=%zu\n",
                sizeof(kRows) / sizeof(kRows[0]), sizeof(kNegs) / sizeof(kNegs[0]));
    return 0;
}
"""


def run_r4_cpp17_cct_oracle() -> Tuple[bool, str]:
    with tempfile.TemporaryDirectory(prefix="cdm15c_cct_") as td:
        cpp_p = Path(td) / "cct_oracle.cpp"
        bin_p = Path(td) / "cct_oracle"
        cpp_p.write_text(_CCT_ORACLE_CPP, encoding="utf-8")
        c = subprocess.run(["g++", "-O2", "-std=c++17", str(cpp_p), "-o", str(bin_p)], capture_output=True, text=True)
        if c.returncode != 0:
            return False, f"compile failed: {c.stderr}"
        r = subprocess.run([str(bin_p)], capture_output=True, text=True)
        if r.returncode != 0:
            return False, f"rc={r.returncode} stdout={r.stdout!r} stderr={r.stderr!r}"
        return True, r.stdout.strip()


# ---------------------------------------------------------------------------
# R5: Meta-QA — 2 heterogeneous Goldens (0% FP) + 15 single-fault mutants
# ---------------------------------------------------------------------------

def _build_golden_a() -> Dict[str, object]:
    """Golden A: prefix weak attr, standalone env helper, two-branch lin_mixed, explicit null hot_k/v."""
    seams_cpp = r'''
extern "C" __attribute__((weak)) bool herd_q4_drw2_prep_pair(void* e, int il, long long pos_keep, long long pos_next) noexcept;
extern "C" __attribute__((weak)) void herd_q4_drw2_attend_row1(void* e, int il, long long pos_next) noexcept;

bool musa_drw2_fuse_prep_enabled() noexcept {
    static const bool on = [] {
        const char* v = std::getenv("HERD_MUSA_DRW2_FUSE_PREP");
        if (!v || !v[0] || (v[0] == '1' && v[1] == '\0')) return true;
        if (v[0] == '0' && v[1] == '\0') return false;
        std::fprintf(stderr, "[herd] invalid HERD_MUSA_DRW2_FUSE_PREP='%s' (expected 0|1)\n", v);
        std::abort();
    }();
    return on;
}

bool sym_pp_draft_rows1_step0_fused_argmax(Qwen4* e, int32_t tok_keep, int32_t tok_next) {
    struct PhaseBShiftGuard {
        Qwen4* q4;
        long long* saved_at;
        float* saved_r;
        float* saved_xn;
        float* saved_inj_attn;
        ~PhaseBShiftGuard() {
            q4->at_ = saved_at;
            q4->r_ = saved_r;
            q4->xn_ = saved_xn;
            q4->gr_inj_attn_ = saved_inj_attn;
        }
    } pb_guard{e, e->at_, e->r_, e->xn_, e->gr_inj_attn_};

    q4_mtp_eh_concat(e->cur_, e->hn_ + dh, enorm, hnorm, e->gr_xn_, e->n_embd_, e->hc_, 2, e->rms_eps_, e->st_);
    run_d_proj(2 * e->hc_);
    e->gr_read(B.hc_attn, e->r_, e->xn_, e->xq_, e->gr_inj_attn_, 2);

    const bool fused_ok = musa_drw2_fuse_prep_enabled()
        && (&herd_q4_drw2_prep_pair != nullptr)
        && (&herd_q4_drw2_attend_row1 != nullptr)
        && herd_q4_drw2_prep_pair(e, il, pos_keep, pos_next);
    if (!fused_ok) {
        e->block_rows(pos_keep, 1);
    }

    e->at_ = pb_guard.saved_at + 2;
    e->r_ = pb_guard.saved_r + dh;
    e->xn_ = pb_guard.saved_xn + e_row;
    e->gr_inj_attn_ = pb_guard.saved_inj_attn + e->hc_;

    if (fused_ok) {
        herd_q4_drw2_attend_row1(e, il, pos_next);
    } else {
        e->block_attend(pos_next, 1);
    }
    return true;
}
'''
    seams_cuda_cpp = r'''
#if defined(__MUSA_BUILD__)
extern "C" bool herd_q4_drw2_prep_pair(Qwen4* e, int il, int64_t pos_keep, int64_t pos_next) noexcept {
    auto& b = e->blocks_[size_t(il)];
    const auto* at = e->recording_ ? e->at_ : nullptr;
    const int room = at ? e->room(2) : 0;
    const bool sparse = b.idx_block > 0 && (at ? room : pos_next + 1) > e->qsa_dense_limit(b.idx_block);
    bool lm_ok = false;
    if (sparse) {
        const Weight* ws[5] = {&b.wq, &b.wk, &b.wv, &b.idx_q_proj, &b.idx_k_proj};
        float* ys[5] = {e->qg_, e->kraw_, e->v_, e->idx_qraw_, e->idx_kraw_};
        lm_ok = e->lin_mixed(ws, ys, 5, 2);
    } else {
        const Weight* ws[4] = {&b.wq, &b.wk, &b.wv, &b.idx_k_proj};
        float* ys[4] = {e->qg_, e->kraw_, e->v_, e->idx_kraw_};
        lm_ok = e->lin_mixed(ws, ys, 4, 2);
    }
    if (!lm_ok) return false;
    const Cache c = q4cache(e, b, e->bound());
    herd::saw4::q4_prep_5in1_window_musa(
        e->qg_, e->kraw_, e->v_, b.q_norm.p, b.k_norm.p, e->q_,
        c.k, c.ks, c.v, c.vs, e->idx_kraw_, b.idx_k_norm.p,
        b.idx_raw_ring, b.idx_pool, b.idx_block,
        e->n_rot_, e->theta_scale_, pos_keep, turn0, 2, e->rms_eps_, at, e->st_,
        nullptr, nullptr, e->n_head_, e->n_kv_);
    if (sparse) {
        const size_t iq = size_t(e->idx_heads_) * size_t(e->idx_dim_);
        head_norm_rope(e->idx_qraw_ + iq, b.idx_q_norm.p, e->idx_q_,
                       e->idx_heads_, e->idx_dim_, e->n_rot_, e->theta_scale_,
                       pos_next, 1, e->rms_eps_, e->st_, at ? at + 3 : nullptr);
    }
    return true;
}

extern "C" void herd_q4_drw2_attend_row1(Qwen4* e, int il, int64_t pos_next) noexcept {
    auto& b = e->blocks_[size_t(il)];
    const size_t hq = size_t(e->n_head_) * size_t(e->head_dim_);
    struct QShiftGuard {
        Qwen4* q4;
        float* saved_q;
        float* saved_qg;
        ~QShiftGuard() noexcept {
            q4->q_ = saved_q;
            q4->qg_ = saved_qg;
        }
    } qg_guard{e, e->q_, e->qg_};
    e->q_ = qg_guard.saved_q + hq;
    e->qg_ = qg_guard.saved_qg + 2u * hq;
    const Cache c = q4cache(e, b, e->bound());
    q4apply(e, b, c, e->bound(), il, 0, pos_next, 1, at, room, pool, sparse, false, true, nullptr, nullptr);
    q4project_out(e, b, 1);
}
#endif
'''
    return {
        "seams_cpp": seams_cpp,
        "seams_cuda_cpp": seams_cuda_cpp,
        "grouped_moe_files": {"src/seams.cpp": seams_cpp, "include/imma.hpp": "#pragma once\n"},
        "cmake": "herd_add_feature(grouped-moe DEPENDS core)\n",
    }


def _build_golden_b() -> Dict[str, object]:
    """Golden B: suffix weak attr, inline lambda env parser, single dynamic `nmat` lin_mixed,
    `extern "C" { ... }` visibility export, default hot_k/v omitted, reference-member RAII."""
    seams_cpp = r'''
extern "C" {
bool herd_q4_drw2_prep_pair(void* e, int il, long long pos_keep, long long pos_next) __attribute__((weak));
void herd_q4_drw2_attend_row1(void* e, int il, long long pos_next) __attribute__((weak));
}

bool sym_pp_draft_rows1_step0_fused_argmax(Qwen4* e, int32_t tok_keep, int32_t tok_next) {
    static const bool kFusePrep = []() -> bool {
        const char* val = std::getenv("HERD_MUSA_DRW2_FUSE_PREP");
        if (!val || val[0] == '\0' || std::strcmp(val, "1") == 0) return true;
        if (std::strcmp(val, "0") == 0) return false;
        std::fprintf(stderr, "fatal: bad HERD_MUSA_DRW2_FUSE_PREP=%s\n", val);
        std::abort();
    }();
    struct PhaseBShiftGuard {
        Qwen4* q4;
        long long* saved_at;
        float* saved_r;
        float* saved_xn;
        float* saved_inj_attn;
        ~PhaseBShiftGuard() {
            q4->at_ = saved_at;
            q4->r_ = saved_r;
            q4->xn_ = saved_xn;
            q4->gr_inj_attn_ = saved_inj_attn;
        }
    } pb_guard{e, e->at_, e->r_, e->xn_, e->gr_inj_attn_};

    q4_mtp_eh_concat(e->cur_, e->hn_ + dh, enorm, hnorm, e->gr_xn_, e->n_embd_, e->hc_, 2, e->rms_eps_, e->st_);
    run_d_proj(2 * e->hc_);
    e->gr_read(B.hc_attn, e->r_, e->xn_, e->xq_, e->gr_inj_attn_, 2);

    auto* prep_fn = &herd_q4_drw2_prep_pair;
    auto* att_fn = &herd_q4_drw2_attend_row1;
    bool ok = false;
    if (kFusePrep && prep_fn && att_fn) {
        ok = herd_q4_drw2_prep_pair(e, il, pos_keep, pos_next);
    }
    if (!ok) e->block_rows(pos_keep, 1);

    e->at_ = pb_guard.saved_at + 2;
    e->r_ = pb_guard.saved_r + dh;
    e->xn_ = pb_guard.saved_xn + e_row;
    e->gr_inj_attn_ = pb_guard.saved_inj_attn + e->hc_;

    if (ok) herd_q4_drw2_attend_row1(e, il, pos_next);
    else e->block_attend(pos_next, 1);
    return true;
}
'''
    seams_cuda_cpp = r'''
#ifdef __MUSA_BUILD__
extern "C" {
__attribute__((visibility("default")))
bool herd_q4_drw2_prep_pair(Qwen4* e, int il, int64_t pos_keep, int64_t pos_next) {
    auto& b = e->blocks_[size_t(il)];
    const bool sparse = b.idx_block > 0 && room > e->qsa_dense_limit(b.idx_block);
    const Weight* ws[5] = {&b.wq, &b.wk, &b.wv, &b.idx_k_proj, &b.idx_q_proj};
    float* ys[5] = {e->qg_, e->kraw_, e->v_, e->idx_kraw_, e->idx_qraw_};
    const int nmat = sparse ? 5 : 4;
    if (!e->lin_mixed(ws, ys, nmat, 2)) return false;
    herd::saw4::q4_prep_5in1_window_musa(
        e->qg_, e->kraw_, e->v_, b.q_norm.p, b.k_norm.p, e->q_,
        c.k, c.ks, c.v, c.vs, e->idx_kraw_, b.idx_k_norm.p,
        b.idx_raw_ring, b.idx_pool, b.idx_block,
        e->n_rot_, e->theta_scale_, pos_keep, turn0, 2, e->rms_eps_, at, e->st_);
    if (sparse) {
        const size_t iq = size_t(e->idx_heads_) * size_t(e->idx_dim_);
        const long long* turn1 = at ? at + 3 : nullptr;
        head_norm_rope(e->idx_qraw_ + iq, b.idx_q_norm.p, e->idx_q_,
                       e->idx_heads_, e->idx_dim_, e->n_rot_, e->theta_scale_,
                       pos_next, 1, e->rms_eps_, e->st_, turn1);
    }
    return true;
}

__attribute__((visibility("default")))
void herd_q4_drw2_attend_row1(Qwen4* e, int il, int64_t pos_next) {
    auto& b = e->blocks_[size_t(il)];
    const size_t hq = size_t(e->n_head_) * size_t(e->head_dim_);
    struct Row1PtrGuard {
        float*& q_ref;
        float*& qg_ref;
        float* orig_q;
        float* orig_qg;
        ~Row1PtrGuard() { q_ref = orig_q; qg_ref = orig_qg; }
    } guard{e->q_, e->qg_, e->q_, e->qg_};
    e->q_ += hq;
    e->qg_ += 2u * hq;
    q4apply(e, b, c, e->bound(), il, 0, pos_next, 1, at, room, pool, sparse, false, true);
    q4project_out(e, b, 1);
}
}
#endif
'''
    return {
        "seams_cpp": seams_cpp,
        "seams_cuda_cpp": seams_cuda_cpp,
        "grouped_moe_files": {"src/seams.cpp": seams_cpp},
        "cmake": "herd_add_feature(grouped-moe DEPENDS core)\n",
    }


def _audit_all(bundle: Dict[str, object], run_cpp: bool = True) -> List[str]:
    return (
        audit_r1_146cta_no_cf04(str(bundle["seams_cuda_cpp"]))
        + audit_r2_weak_abi_and_decoupling(
            str(bundle["seams_cpp"]),
            str(bundle["seams_cuda_cpp"]),
            dict(bundle["grouped_moe_files"]),
            str(bundle["cmake"]),
        )
        + audit_r3_raii_isolation_and_m10a4(str(bundle["seams_cpp"]), str(bundle["seams_cuda_cpp"]))
        + audit_r4_env_failclosed(str(bundle["seams_cpp"]), run_cpp=run_cpp)
    )


def _load_grouped_moe_sources() -> Dict[str, str]:
    out: Dict[str, str] = {}
    for sub in ("src", "include"):
        root = GROUPED_MOE_DIR / sub
        if not root.exists():
            continue
        for p in sorted(root.rglob("*")):
            if p.is_file() and p.suffix in (".c", ".cc", ".cpp", ".cu", ".h", ".hip", ".hpp"):
                out[str(p.relative_to(GROUPED_MOE_DIR))] = p.read_text(encoding="utf-8", errors="ignore")
    return out


class TestWaveCDM15CDrw2146Cta(unittest.TestCase):
    def test_r1_live_146cta_no_cf04(self) -> None:
        errs = audit_r1_146cta_no_cf04(SEAMS_CUDA_CPP.read_text(encoding="utf-8"))
        self.assertEqual(errs, [], "R1 violations:\n  " + "\n  ".join(errs))

    def test_r2_live_weak_abi_and_decoupling(self) -> None:
        errs = audit_r2_weak_abi_and_decoupling(
            SEAMS_CPP.read_text(encoding="utf-8"),
            SEAMS_CUDA_CPP.read_text(encoding="utf-8"),
            _load_grouped_moe_sources(),
            GROUPED_MOE_CMAKE.read_text(encoding="utf-8"),
        )
        self.assertEqual(errs, [], "R2 violations:\n  " + "\n  ".join(errs))

    def test_r3_live_raii_isolation_and_m10a4(self) -> None:
        errs = audit_r3_raii_isolation_and_m10a4(
            SEAMS_CPP.read_text(encoding="utf-8"),
            SEAMS_CUDA_CPP.read_text(encoding="utf-8"),
        )
        self.assertEqual(errs, [], "R3 violations:\n  " + "\n  ".join(errs))

    def test_r4_live_env_failclosed(self) -> None:
        errs = audit_r4_env_failclosed(SEAMS_CPP.read_text(encoding="utf-8"), run_cpp=True)
        self.assertEqual(errs, [], "R4 env violations:\n  " + "\n  ".join(errs))

    def test_r4_cct_cpp17_behavioral_oracle_and_negative_controls(self) -> None:
        ok, msg = run_r4_cpp17_cct_oracle()
        self.assertTrue(ok, f"R4 C++17 CCT oracle failed: {msg}")
        self.assertIn("CCT_ORACLE_OK", msg)

    def test_r5_meta_qa_heterogeneous_goldens_and_15_mutants(self) -> None:
        # 1) Two heterogeneous Goldens MUST pass with 0% false positives.
        for gname, gfn in (("GoldenA", _build_golden_a), ("GoldenB", _build_golden_b)):
            gerrs = _audit_all(gfn(), run_cpp=True)
            self.assertEqual(gerrs, [], f"{gname} false positive(s):\n  " + "\n  ".join(gerrs))

        # 2) 15 single-fault adversarial mutants MUST be killed with exact expected rule prefix.
        mutants: List[Tuple[str, str, str, str, str, bool]] = [
            # (id, field, old, new, expected_rule_prefix, need_cpp)
            ("M01_CF04_MIXED_PREP_RN", "seams_cuda_cpp",
             "if (!lm_ok) return false;",
             "if (!lm_ok) return false;\n    herd_imma_qsa_mixed_prep_rN();",
             "R1_CF04_FORBIDDEN_MIXED_PREP_RN", False),
            ("M02_MISSING_SPARSE_5MAT", "seams_cuda_cpp",
             "if (sparse) {\n        const Weight* ws[5] = {&b.wq, &b.wk, &b.wv, &b.idx_q_proj, &b.idx_k_proj};\n        float* ys[5] = {e->qg_, e->kraw_, e->v_, e->idx_qraw_, e->idx_kraw_};\n        lm_ok = e->lin_mixed(ws, ys, 5, 2);\n    } else {",
             "if (false) {\n    } else {",
             "R1_LIN_MIXED_SPARSE_MISSING", False),
            ("M03_NO_LIN_MIXED_FALLBACK", "seams_cuda_cpp",
             "if (!lm_ok) return false;",
             "(void)lm_ok;",
             "R1_LIN_MIXED_NO_FAIL_FALLBACK", False),
            ("M04_HOT_K_NONNULL", "seams_cuda_cpp",
             "nullptr, nullptr, e->n_head_, e->n_kv_);",
             "hot_k, hot_v, e->n_head_, e->n_kv_);",
             "R1_PREP_5IN1_HOT_K_NONNULL", False),
            ("M05_SPARSE_TURN_AT1", "seams_cuda_cpp",
             "at ? at + 3 : nullptr",
             "at ? at + 1 : nullptr",
             "R1_SPARSE_IDXQ_TURN_NOT_AT3", False),
            ("M06_CROSS_MODULE_INCLUDE", "grouped_moe_files",
             "#pragma once\n",
             '#pragma once\n#include "saw4_gpu.hpp"\n',
             "R2_FORBIDDEN_CROSS_MODULE_INCLUDE", False),
            ("M07_CMAKE_TURBOQUANT_DEP", "cmake",
             "DEPENDS core",
             "DEPENDS core turboquant-kv",
             "R2_FORBIDDEN_CMAKE_DEP", False),
            ("M08_MISSING_WEAK_ATTR", "seams_cpp",
             'extern "C" __attribute__((weak)) bool herd_q4_drw2_prep_pair',
             'extern "C" bool herd_q4_drw2_prep_pair',
             "R2_WEAK_ATTR_MISSING", False),
            ("M09_UNCHECKED_WEAK_CALL", "seams_cpp",
             "&& (&herd_q4_drw2_prep_pair != nullptr)\n        && (&herd_q4_drw2_attend_row1 != nullptr)",
             "&& true",
             "R2_WEAK_CALL_UNCHECKED", False),
            ("M10_MUSA0_LEAK", "seams_cuda_cpp",
             "#if defined(__MUSA_BUILD__)",
             "#if 1",
             "R2_MUSA0_LEAK", False),
            ("M11_SHIFT_ATT_PTR", "seams_cuda_cpp",
             "e->qg_ = qg_guard.saved_qg + 2u * hq;",
             "e->qg_ = qg_guard.saved_qg + 2u * hq;\n    e->att_ += hq;",
             "R3_ATT_PTR_MUTATED", False),
            ("M12_NO_RAII_MANUAL_RESTORE", "seams_cuda_cpp",
             "~QShiftGuard() noexcept {\n            q4->q_ = saved_q;\n            q4->qg_ = saved_qg;\n        }",
             "~QShiftGuard() noexcept {}",
             "R3_RAII_GUARD_MISSING", False),
            ("M13_QROTATED_FALSE", "seams_cuda_cpp",
             "sparse, false, true, nullptr, nullptr);",
             "sparse, false, false, nullptr, nullptr);",
             "R3_Q4APPLY_QROTATED_NOT_TRUE", False),
            ("M14_BREAK_M10A4_BLOCK_ROWS", "seams_cpp",
             "if (!fused_ok) {\n        e->block_rows(pos_keep, 1);\n    }",
             "if (!fused_ok) {}",
             "R3_M10A4_FALLBACK_BLOCK_ROWS_BROKEN", False),
            ("M15_ENV_NO_ABORT_ON_INVALID", "seams_cpp",
             "std::abort();",
             "return true;",
             "R4_ENV_NO_ABORT", False),
            ("M16_ENV_DEFAULT_FALSE", "seams_cpp",
             "if (!v || !v[0] || (v[0] == '1' && v[1] == '\\0')) return true;",
             "if (!v || !v[0]) return false;\n        if (v[0] == '1' && v[1] == '\\0') return true;",
             "R4_ENV_VALID_MISMATCH", True),
        ]

        escaped: List[str] = []
        for mid, field, old, new, exp_rule, need_cpp in mutants:
            b = _build_golden_a()
            if field == "grouped_moe_files":
                files = dict(b["grouped_moe_files"])
                self.assertIn(old, files["include/imma.hpp"], f"{mid}: anchor missing")
                files["include/imma.hpp"] = files["include/imma.hpp"].replace(old, new, 1)
                b["grouped_moe_files"] = files
            else:
                src = str(b[field])
                self.assertIn(old, src, f"{mid}: anchor missing in {field}")
                b[field] = src.replace(old, new, 1)
            errs = _audit_all(b, run_cpp=need_cpp)
            if not any(e.startswith(exp_rule) for e in errs):
                escaped.append(f"{mid}: expected {exp_rule}, got {errs}")
        self.assertEqual(escaped, [], "Escaped mutants:\n  " + "\n  ".join(escaped))


if __name__ == "__main__":
    unittest.main(verbosity=2)

