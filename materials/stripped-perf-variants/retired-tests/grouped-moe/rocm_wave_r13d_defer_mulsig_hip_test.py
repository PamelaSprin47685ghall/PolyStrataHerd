#!/usr/bin/env python3
"""
Adversarial TDD Acceptance & Verification Suite for Wave R13-D:
  `seams.cpp` — Unlock HIP `g_allow_defer_mulsig` in Sym-TP2 execution paths
  (eliminates 11 QSA `q4_mul_sigmoid_q8_1` + `fast_quant_compact_u8<true>` double-quant
  launches/step across 10 backbone QSA layers + 1 blk.40 draft QSA layer).

Ordered Requirements (N = 5, preserving precedence):
  1. R1_THREAD_LOCAL_DUAL_GPU_ISOLATION
     - All deferred mulsig / eh_concat / moe_combine state variables in `seams.cpp`
       (`g_allow_defer_mulsig`, `g_pending_mulsig`, `g_pending_eh_concat`,
       `g_allow_defer_moe_combine`, `g_pending_moe_combine`, and any separate
       `g_allow_defer_eh_concat`) MUST have `thread_local` storage duration in both
       `HIP_CXX_HOST` and `MUSA_CXX_HOST` so dual-GPU Sym-TP2 rank 0 / rank 1 threads
       never race or corrupt each other's pending state.
     - Engine teardown resets `g_pending_mulsig` and `g_pending_eh_concat`.
  2. R2_FAILCLOSED_ENV_HERD_ROCM_DEFER_MULSIG
     - Extracts the real `HERD_ROCM_DEFER_MULSIG` parser straight from `HIP_CXX_HOST`-
       preprocessed `seams.cpp`, compiles it with `g++ -std=c++20 -O2`, and executes a
       9-coordinate subprocess probe:
         unset / "" / "1" -> true (1)
         "0"              -> false (0)
         "2" / "-1" / "abc" / "01" / "1 " -> SIGABRT + non-empty stderr diagnostic.
  3. R3_HIP_RAII_GUARD_ZERO_LEAK_AND_4MODE_ISOLATION
     - Clean 4-mode preprocessing (`HIP_CXX_HOST`, `HIP_MINIMAL`, `MUSA_CXX_HOST`,
       `CUDA_CXX_HOST`) with zero `#if/#endif` imbalance and zero MUSA/CUDA regression.
     - HIP Sym-TP2 `make_win_body` & `make_draft_body` (and any other Sym-TP2 lambda that
       enables defer-mulsig) MUST enable `g_allow_defer_mulsig` strictly through an RAII
       guard gated by `HERD_ROCM_DEFER_MULSIG` (never hardcoded `true`, never raw assignment,
       NEVER setting `g_allow_defer_moe_combine = true`), and its destructor MUST call
       `flush_pending_mulsig()` and restore `prev_mulsig`.
     - `q4_mul_sigmoid_q8_1_seam` & `lin_raw` retain all safety guards under HIP
       (`head_dim == 256`, `n_head in {8, 16}`, `rows in [1..31]`, non-null pointers,
       16B alignment on `att|qg`, pre-overwrite flush, `!xq_is_half`,
       `rows_per_x == 0 || rows_per_x == w.n_out`, `att == x`, `q8 == xq`,
       `rows == rows`, `stream == e->st_`, restore-before-flush on decode failure).
     - `q4_mtp_eh_concat_seam` MUST NOT be hijacked into `g_pending_eh_concat` / MUSA-only
       `imma_u8_eh_concat_compact_4096` when `g_allow_defer_mulsig` is enabled under HIP
       (isolated via `#if defined(__MUSA_BUILD__)` / `#if !defined(STRATA_USE_HIP)` or a
       separate `thread_local` flag never enabled by the HIP mulsig guard), while preserving
       MUSA behavior 100%.
     - Precision guardrail: `imma_quant_compact_mulsig_2048_kernel` and
       `imma_quant_compact_mulsig_4096_kernel` in `imma_u4_experts.hip` under `HIP_DEVICE`
       MUST contain zero `__builtin_amdgcn_rcpf`.
  4. R4_LIVE_CPP20_DUAL_THREAD_TSAN_ASAN_CCT
     - Extracts the real `PendingMulSigmoid`, `PendingEhConcat`, state variable declarations
       (preserving verbatim storage class), `flush_pending_mulsig`, `flush_pending_eh_concat`,
       env parser, HIP RAII guard, `q4_mul_sigmoid_q8_1_seam`, `q4_mtp_eh_concat_seam`, and
       `lin_raw`'s `if (g_pending_mulsig.valid)` consumer block directly from `seams.cpp`.
     - Compiles and runs under BOTH `g++ -std=c++20 -O2 -pthread -fsanitize=thread` (TSan)
       and `g++ -std=c++20 -O2 -pthread -fsanitize=address,undefined` (ASan+UBSan):
         * 16-row Algorithm G CCT outcome-signature table x 2 env states (`ENV=1`, `ENV=0`).
         * 1000-round barrier-synchronized dual-thread (rank 0 stream 0 vs rank 1 stream 1)
           interleaved stress test verifying 0 TSan data races, 0 cross-stream misconsumes,
           0 leaked pending states, and `g_allow_defer_moe_combine == false` throughout.
  5. R5_ADVERSARIAL_14_MUTANT_KILL_MATRIX
     - 0 false positives on TWO faithful contract-compliant golden styles patched onto the
       real `seams.cpp` (Style A: dedicated `HipDeferMulsigGuard` + separate parse/enabled
       + `#if defined(__MUSA_BUILD__)` eh_concat isolation; Style B: cross-platform guard
       + inline lambda getenv + separate `thread_local` eh_concat flag), passing static
       + 9-coord live `g++` env probe + live TSan dual-thread stress.
     - 14/14 kills across single-fault mutants M01-M14 (including live TSan data-race kill
       for M01, live 9-coord env probe kill for M05, and live runtime kills for M02-M04,
       M06-M09, M11-M12).

Runnable command:
  PYTHONDONTWRITEBYTECODE=1 python3 -B \
    /home/kunweiz/PolyStrataHerd-rocm/features/grouped-moe/tests/rocm_wave_r13d_defer_mulsig_hip_test.py -v
"""

from __future__ import annotations

import os
import re
import signal
import subprocess
import tempfile
import unittest
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Set, Tuple

REPO_ROOT = Path(__file__).resolve().parents[3]
GM_SRC = REPO_ROOT / "features" / "grouped-moe" / "src"
SRC_SEAMS = GM_SRC / "seams.cpp"
SRC_U4_EXPERTS = GM_SRC / "imma_u4_experts.hip"

ORDERED_REQS: Tuple[str, ...] = (
    "R1_THREAD_LOCAL_DUAL_GPU_ISOLATION",
    "R2_FAILCLOSED_ENV_HERD_ROCM_DEFER_MULSIG",
    "R3_HIP_RAII_GUARD_ZERO_LEAK_AND_4MODE_ISOLATION",
    "R4_LIVE_CPP20_DUAL_THREAD_TSAN_ASAN_CCT",
    "R5_ADVERSARIAL_14_MUTANT_KILL_MATRIX",
)

HOST_MODES: Dict[str, Dict[str, int]] = {
    "HIP_CXX_HOST": {
        "STRATA_USE_HIP": 1,
        "__HIP_PLATFORM_AMD__": 1,
        "__cplusplus": 202002,
        "__GNUC__": 12,
    },
    "HIP_MINIMAL": {
        "STRATA_USE_HIP": 1,
        "__cplusplus": 202002,
        "__GNUC__": 12,
    },
    "MUSA_CXX_HOST": {
        "__MUSA_BUILD__": 1,
        "STRATA_ENABLE_MUSA": 1,
        "__cplusplus": 202002,
        "__GNUC__": 12,
    },
    "CUDA_CXX_HOST": {
        "STRATA_USE_CUDA": 1,
        "__cplusplus": 202002,
        "__GNUC__": 12,
    },
}

DEVICE_MODES: Dict[str, Dict[str, int]] = {
    "HIP_DEVICE": {
        "STRATA_USE_HIP": 1,
        "__HIPCC__": 1,
        "__HIP_PLATFORM_AMD__": 1,
        "__HIP_DEVICE_COMPILE__": 1,
        "__AMDGCN__": 1,
        "__cplusplus": 202002,
    },
    "MUSA_DEVICE": {
        "__MUSA_BUILD__": 1,
        "__MUSA_ARCH__": 210,
        "STRATA_ENABLE_MUSA": 1,
        "__cplusplus": 202002,
    },
}

ENV_VAR = "HERD_ROCM_DEFER_MULSIG"

# 9-coordinate Algorithm G env table: (coord_id, env_val_or_None, expect_abort, expect_bool)
ENV_CCT_TABLE: Tuple[Tuple[str, Optional[str], bool, Optional[int]], ...] = (
    ("E01_UNSET", None, False, 1),
    ("E02_EMPTY", "", False, 1),
    ("E03_ONE", "1", False, 1),
    ("E04_ZERO", "0", False, 0),
    ("E05_TWO", "2", True, None),
    ("E06_NEG1", "-1", True, None),
    ("E07_ABC", "abc", True, None),
    ("E08_LEADING_ZERO", "01", True, None),
    ("E09_TRAILING_SPACE", "1 ", True, None),
)

CORE_TLS_VARS: Tuple[str, ...] = (
    "g_allow_defer_mulsig",
    "g_pending_mulsig",
    "g_pending_eh_concat",
    "g_allow_defer_moe_combine",
    "g_pending_moe_combine",
)


@dataclass(frozen=True)
class Finding:
    rule: str
    detail: str


@dataclass(frozen=True)
class GuardInfo:
    name: str
    definition: str
    ctor_takes_bool: bool
    ctor_uses_env_fn: Optional[str]


# =============================================================================
# Strict length-preserving comment/string stripper & 4-mode C/C++ preprocessor
# =============================================================================

def strip_comments_and_strings_preserve_len(src: str, keep_strings: bool = False) -> str:
    n = len(src)
    out: List[str] = []
    i = 0
    while i < n:
        ch = src[i]
        nxt = src[i + 1] if i + 1 < n else ""
        if ch == "/" and nxt == "/":
            out.append("  ")
            i += 2
            while i < n and src[i] != "\n":
                out.append(" ")
                i += 1
        elif ch == "/" and nxt == "*":
            out.append("  ")
            i += 2
            while i < n:
                if src[i] == "*" and i + 1 < n and src[i + 1] == "/":
                    out.append("  ")
                    i += 2
                    break
                out.append("\n" if src[i] == "\n" else " ")
                i += 1
        elif ch in ('"', "'"):
            quote = ch
            out.append(ch if keep_strings else " ")
            i += 1
            while i < n:
                c = src[i]
                if c == "\\" and i + 1 < n:
                    if keep_strings:
                        out.append(c)
                        out.append(src[i + 1])
                    else:
                        out.append(" ")
                        out.append("\n" if src[i + 1] == "\n" else " ")
                    i += 2
                    continue
                if c == quote:
                    out.append(c if keep_strings else " ")
                    i += 1
                    break
                out.append(c if keep_strings else ("\n" if c == "\n" else " "))
                i += 1
        else:
            out.append(ch)
            i += 1
    res = "".join(out)
    assert len(res) == n
    return res


def _strip_line_comment(expr: str) -> str:
    expr = re.sub(r"/\*.*?\*/", " ", expr)
    idx = expr.find("//")
    if idx != -1:
        expr = expr[:idx]
    return expr.strip()


def _eval_pp_expr(expr: str, macros: Dict[str, int]) -> bool:
    s = _strip_line_comment(expr)
    if not s:
        return False

    s = re.sub(
        r"\bdefined\s*\(\s*([A-Za-z_][A-Za-z0-9_]*)\s*\)",
        lambda m: "1" if m.group(1) in macros else "0",
        s,
    )
    s = re.sub(
        r"\bdefined\s+([A-Za-z_][A-Za-z0-9_]*)",
        lambda m: "1" if m.group(1) in macros else "0",
        s,
    )
    s = re.sub(r"\b(\d+)[uUlL]+\b", r"\1", s)

    def _ident(m: re.Match[str]) -> str:
        tok = m.group(0)
        if tok in ("and", "or", "not"):
            return tok
        return str(macros.get(tok, 0))

    s = re.sub(r"\b[A-Za-z_][A-Za-z0-9_]*\b", _ident, s)
    s = s.replace("&&", " and ").replace("||", " or ")
    s = re.sub(r"!(?!=)", " not ", s)
    try:
        return bool(eval(s, {"__builtins__": {}}, {}))
    except Exception:
        return False


def preprocess_cpp(src: str, initial_macros: Dict[str, int]) -> Tuple[str, List[str]]:
    """Exact line-preserving #if/#ifdef/#ifndef/#elif/#else/#endif + simple #define/#undef."""
    macros = dict(initial_macros)
    lines = src.splitlines()
    # stack frames: [parent_active, cur_active, any_taken, seen_else]
    stack: List[List[bool]] = []
    out: List[str] = []
    errors: List[str] = []

    def is_active() -> bool:
        return all(frame[1] for frame in stack)

    i = 0
    n = len(lines)
    while i < n:
        raw = lines[i]
        stripped = raw.lstrip()
        if stripped.startswith("#"):
            start_i = i
            joined = stripped[1:].lstrip()
            while joined.endswith("\\") and i + 1 < n:
                i += 1
                joined = joined[:-1] + " " + lines[i].lstrip()
            span = i - start_i + 1
            m = re.match(r"([A-Za-z_][A-Za-z0-9_]*)\b(.*)$", joined)
            if not m:
                out.extend([""] * span)
                i += 1
                continue
            directive, rest = m.group(1), m.group(2).strip()
            if directive == "if":
                parent = is_active()
                cond = _eval_pp_expr(rest, macros) if parent else False
                stack.append([parent, parent and cond, cond, False])
            elif directive == "ifdef":
                parent = is_active()
                toks = _strip_line_comment(rest).split()
                name = toks[0] if toks else ""
                cond = (name in macros) if parent else False
                stack.append([parent, parent and cond, cond, False])
            elif directive == "ifndef":
                parent = is_active()
                toks = _strip_line_comment(rest).split()
                name = toks[0] if toks else ""
                cond = (name not in macros) if parent else False
                stack.append([parent, parent and cond, cond, False])
            elif directive == "elif":
                if not stack:
                    errors.append(f"line {start_i + 1}: stray #elif")
                elif stack[-1][3]:
                    errors.append(f"line {start_i + 1}: #elif after #else")
                else:
                    parent, _, any_taken, _ = stack[-1]
                    if parent and not any_taken and _eval_pp_expr(rest, macros):
                        stack[-1][1] = True
                        stack[-1][2] = True
                    else:
                        stack[-1][1] = False
            elif directive == "else":
                if not stack:
                    errors.append(f"line {start_i + 1}: stray #else")
                elif stack[-1][3]:
                    errors.append(f"line {start_i + 1}: duplicate #else")
                else:
                    parent, _, any_taken, _ = stack[-1]
                    stack[-1][1] = parent and (not any_taken)
                    stack[-1][2] = True
                    stack[-1][3] = True
            elif directive == "endif":
                if not stack:
                    errors.append(f"line {start_i + 1}: stray #endif")
                else:
                    stack.pop()
            elif directive == "define" and is_active():
                dm = re.match(r"([A-Za-z_][A-Za-z0-9_]*)(\s+(.*))?$", rest)
                if dm and not rest.startswith(dm.group(1) + "("):
                    val_s = _strip_line_comment(dm.group(3) or "1")
                    try:
                        macros[dm.group(1)] = int(re.sub(r"[uUlL]+$", "", val_s), 0)
                    except ValueError:
                        macros[dm.group(1)] = 1
            elif directive == "undef" and is_active():
                um = re.match(r"([A-Za-z_][A-Za-z0-9_]*)", rest)
                if um:
                    macros.pop(um.group(1), None)
            out.extend([""] * span)
            i += 1
            continue

        out.append(raw if is_active() else "")
        i += 1

    if stack:
        errors.append(f"EOF: {len(stack)} unclosed #if block(s)")
    return "\n".join(out), errors


# =============================================================================
# Comment/string-safe C++ syntax extractors
# =============================================================================

def _find_matching_delim(masked: str, open_idx: int, open_ch: str, close_ch: str) -> int:
    depth = 0
    n = len(masked)
    for idx in range(open_idx, n):
        c = masked[idx]
        if c == open_ch:
            depth += 1
        elif c == close_ch:
            depth -= 1
            if depth == 0:
                return idx
    return -1


def extract_struct_def(src: str, name: str) -> Optional[str]:
    masked = strip_comments_and_strings_preserve_len(src, keep_strings=False)
    pat = re.compile(rf"\b(?:struct|class)\s+{re.escape(name)}\b\s*(?::[^{{;]+)?\{{")
    m = pat.search(masked)
    if not m:
        return None
    brace_open = masked.find("{", m.start())
    brace_close = _find_matching_delim(masked, brace_open, "{", "}")
    if brace_close == -1:
        return None
    semi = masked.find(";", brace_close + 1)
    end = (semi + 1) if semi != -1 else (brace_close + 1)
    return src[m.start():end]


def extract_function_def(src: str, name: str) -> Optional[str]:
    masked = strip_comments_and_strings_preserve_len(src, keep_strings=False)
    pat = re.compile(
        rf"(?:^|\n)[ \t]*(?:(?:template\s*<[^;{{}}]+>\s*)?"
        rf"(?:(?:static|inline|constexpr|__global__|__device__|__host__|extern\s+\"C\")\s+)*"
        rf"(?:__launch_bounds__\s*\([^)]*\)\s*)*"
        rf"[A-Za-z_][A-Za-z0-9_:*&<> \t]*?\s+"
        rf"(?:__launch_bounds__\s*\([^)]*\)\s*)*"
        rf"{re.escape(name)}\s*\()",
        re.MULTILINE,
    )
    for m in pat.finditer(masked):
        start = m.start()
        if start < len(src) and src[start] == "\n":
            start += 1
        lparen = masked.find("(", m.end() - 1)
        rparen = _find_matching_delim(masked, lparen, "(", ")")
        if rparen == -1:
            continue
        tail = masked[rparen + 1:]
        tm = re.match(r"\s*(?:const\b|noexcept(?:\s*\([^)]*\))?|->\s*[^;{]+)*\s*([{;])", tail)
        if not tm or tm.group(1) != "{":
            continue
        brace_open = rparen + 1 + tm.start(1)
        brace_close = _find_matching_delim(masked, brace_open, "{", "}")
        if brace_close == -1:
            continue
        return src[start:brace_close + 1]
    return None


def extract_lambda_decl(src: str, var_name: str) -> Optional[str]:
    masked = strip_comments_and_strings_preserve_len(src, keep_strings=False)
    pat = re.compile(rf"\bauto\s+{re.escape(var_name)}\s*=\s*\[")
    m = pat.search(masked)
    if not m:
        return None
    lb = masked.find("[", m.start())
    rb = _find_matching_delim(masked, lb, "[", "]")
    if rb == -1:
        return None
    idx = rb + 1
    while idx < len(masked) and masked[idx].isspace():
        idx += 1
    if idx < len(masked) and masked[idx] == "(":
        rp = _find_matching_delim(masked, idx, "(", ")")
        if rp == -1:
            return None
        idx = rp + 1
    brace_open = masked.find("{", idx)
    if brace_open == -1:
        return None
    brace_close = _find_matching_delim(masked, brace_open, "{", "}")
    if brace_close == -1:
        return None
    semi = masked.find(";", brace_close + 1)
    end = (semi + 1) if semi != -1 else (brace_close + 1)
    return src[m.start():end]


def extract_inner_returned_lambda(lambda_decl: str) -> Optional[str]:
    masked = strip_comments_and_strings_preserve_len(lambda_decl, keep_strings=False)
    m = re.search(r"\breturn\s*\[", masked)
    if not m:
        return None
    lb = masked.find("[", m.start())
    rb = _find_matching_delim(masked, lb, "[", "]")
    if rb == -1:
        return None
    idx = rb + 1
    while idx < len(masked) and masked[idx].isspace():
        idx += 1
    if idx < len(masked) and masked[idx] == "(":
        rp = _find_matching_delim(masked, idx, "(", ")")
        if rp == -1:
            return None
        idx = rp + 1
    brace_open = masked.find("{", idx)
    if brace_open == -1:
        return None
    brace_close = _find_matching_delim(masked, brace_open, "{", "}")
    if brace_close == -1:
        return None
    return lambda_decl[brace_open:brace_close + 1]


def extract_if_block_in_fn(fn_src: str, cond_substring: str) -> Optional[str]:
    masked = strip_comments_and_strings_preserve_len(fn_src, keep_strings=False)
    for m in re.finditer(r"\bif\s*\(", masked):
        lp = masked.find("(", m.start())
        rp = _find_matching_delim(masked, lp, "(", ")")
        if rp == -1:
            continue
        cond = masked[lp + 1:rp]
        if cond_substring not in cond:
            continue
        idx = rp + 1
        while idx < len(masked) and masked[idx].isspace():
            idx += 1
        if idx < len(masked) and masked[idx] == "{":
            bc = _find_matching_delim(masked, idx, "{", "}")
            if bc != -1:
                return fn_src[m.start():bc + 1]
    return None


def find_global_var_decl_lines(src: str, var_name: str) -> List[str]:
    """Find top-level / namespace-level declaration statements defining `var_name`."""
    masked = strip_comments_and_strings_preserve_len(src, keep_strings=False)
    pat = re.compile(
        rf"(?:^|\n)[ \t]*([^\n;{{}}]*\b{re.escape(var_name)}\b[ \t]*(?:=|\{{|;))"
    )
    decls: List[str] = []
    for m in pat.finditer(masked):
        line_start = m.start() + (1 if masked[m.start()] == "\n" else 0)
        line_end = masked.find("\n", m.end())
        if line_end == -1:
            line_end = len(masked)
        stmt = masked[line_start:line_end].strip()
        prefix = stmt.split(var_name)[0].strip()
        if not prefix:
            continue
        if prefix.endswith((".", "->", ":", "(", ",", "=", "!", "&", "|", "?", "return")):
            continue
        if re.search(
            r"\b(?:bool|int|float|Pending[A-Za-z0-9_]+|MoeCombine[A-Za-z0-9_]+|thread_local|static|extern)\b",
            prefix,
        ):
            decls.append(src[line_start:line_end].strip())
    return decls


def find_enclosing_function_for_offset(src: str, offset: int) -> Optional[Tuple[str, str]]:
    masked = strip_comments_and_strings_preserve_len(src, keep_strings=False)
    pat = re.compile(
        r"(?:^|\n)[ \t]*(?:(?:static|inline|constexpr|extern\s+\"C\")\s+)*"
        r"[A-Za-z_][A-Za-z0-9_:*&<> \t]*?\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(",
        re.MULTILINE,
    )
    best: Optional[Tuple[str, str]] = None
    for m in pat.finditer(masked):
        if m.start() > offset:
            break
        fn_name = m.group(1)
        if fn_name in ("if", "for", "while", "switch", "catch"):
            continue
        lp = masked.find("(", m.end() - 1)
        rp = _find_matching_delim(masked, lp, "(", ")")
        if rp == -1:
            continue
        tail = masked[rp + 1:]
        tm = re.match(r"\s*(?:const\b|noexcept(?:\s*\([^)]*\))?|->\s*[^;{]+)*\s*([{;])", tail)
        if not tm or tm.group(1) != "{":
            continue
        bo = rp + 1 + tm.start(1)
        bc = _find_matching_delim(masked, bo, "{", "}")
        if bc == -1:
            continue
        if bo <= offset <= bc:
            start = m.start() + (1 if src[m.start()] == "\n" else 0)
            best = (fn_name, src[start:bc + 1])
    return best


def extract_env_parser_bundle(hip_src: str) -> Tuple[Optional[str], Optional[str]]:
    """Extract the `HERD_ROCM_DEFER_MULSIG` env toggle function + any local parse helper
    it calls from `HIP_CXX_HOST`-preprocessed `seams.cpp`.
    Returns `(entry_fn_name, combined_cpp_code)` or `(None, None)`."""
    masked_keep = strip_comments_and_strings_preserve_len(hip_src, keep_strings=True)
    m = re.search(rf'"{ENV_VAR}"', masked_keep)
    if not m:
        return None, None
    enc = find_enclosing_function_for_offset(hip_src, m.start())
    if not enc:
        return None, None
    entry_name, entry_code = enc
    code_parts: List[str] = []
    seen: Set[str] = {entry_name}

    entry_masked = strip_comments_and_strings_preserve_len(entry_code, keep_strings=False)
    for cm in re.finditer(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*\(", entry_masked):
        callee = cm.group(1)
        if callee in seen or callee in (
            "getenv", "fprintf", "abort", "strcmp", "strncmp", "strlen", "if", "return", "bool"
        ):
            continue
        hdef = extract_function_def(hip_src, callee)
        if hdef:
            seen.add(callee)
            code_parts.append(hdef)
    code_parts.append(entry_code)
    return entry_name, "\n\n".join(code_parts)


def discover_hip_mulsig_guards(hip_src: str, env_fn_name: Optional[str]) -> List[GuardInfo]:
    """Find all RAII structs in `HIP_CXX_HOST` that manage `g_allow_defer_mulsig`."""
    masked = strip_comments_and_strings_preserve_len(hip_src, keep_strings=False)
    guards: List[GuardInfo] = []
    for m in re.finditer(r"\b(?:struct|class)\s+([A-Za-z_][A-Za-z0-9_]*)\s*(?::[^{;]+)?\{", masked):
        name = m.group(1)
        bo = masked.find("{", m.start())
        bc = _find_matching_delim(masked, bo, "{", "}")
        if bc == -1:
            continue
        semi = masked.find(";", bc + 1)
        end = (semi + 1) if semi != -1 else (bc + 1)
        body = masked[bo:bc + 1]
        if "g_allow_defer_mulsig" not in body or f"~{name}" not in body:
            continue
        raw_def = hip_src[m.start():end]
        ctor_m = re.search(rf"\b{re.escape(name)}\s*\(([^)]*)\)", body)
        ctor_params = ctor_m.group(1).strip() if ctor_m else ""
        ctor_takes_bool = bool(re.search(r"\bbool\b", ctor_params)) and ("=" not in ctor_params)
        ctor_uses_env = (
            env_fn_name
            if (env_fn_name and re.search(rf"\b{re.escape(env_fn_name)}\s*\(", body))
            else None
        )
        guards.append(GuardInfo(
            name=name,
            definition=raw_def,
            ctor_takes_bool=ctor_takes_bool,
            ctor_uses_env_fn=ctor_uses_env,
        ))
    return guards


def _guard_instantiation_in_top_scope(
    body_block: str,
    guard_names: Sequence[str],
    before_tokens: Sequence[str],
) -> Optional[Tuple[str, str]]:
    """Verify a guard is declared in the top-level scope of `body_block` (depth == 1,
    not prematurely closed in a nested `{ ... }` sub-block) and BEFORE any of `before_tokens`."""
    masked = strip_comments_and_strings_preserve_len(body_block, keep_strings=False)
    depth = 0
    depths: List[int] = [0] * len(masked)
    for idx, ch in enumerate(masked):
        if ch == "{":
            depth += 1
            depths[idx] = depth
        elif ch == "}":
            depths[idx] = depth
            depth = max(0, depth - 1)
        else:
            depths[idx] = depth

    earliest_use = len(masked)
    for tok in before_tokens:
        pos = masked.find(tok)
        if pos != -1 and pos < earliest_use:
            earliest_use = pos

    for gname in guard_names:
        pat = re.compile(
            rf"\b{re.escape(gname)}\s+([A-Za-z_][A-Za-z0-9_]*)\s*(?:\{{[^;]*\}}|\([^;]*\))?\s*;"
        )
        for m in pat.finditer(masked):
            if depths[m.start()] == 1 and m.start() < earliest_use:
                return gname, body_block[m.start():m.end()].strip()
    return None


# =============================================================================
# Static Contract Auditors (R1, R3, plus u4_experts precision gate)
# =============================================================================

def audit_r1_thread_local(seams_src: str) -> List[Finding]:
    findings: List[Finding] = []
    for mode in ("HIP_CXX_HOST", "MUSA_CXX_HOST"):
        exp, errs = preprocess_cpp(seams_src, HOST_MODES[mode])
        if errs:
            findings.append(Finding("R1_PP_ERROR", f"{mode}: {errs[:3]}"))
            continue
        vars_to_check = list(CORE_TLS_VARS)
        if re.search(r"\bg_allow_defer_eh_concat\b", strip_comments_and_strings_preserve_len(exp)):
            vars_to_check.append("g_allow_defer_eh_concat")
        for var in vars_to_check:
            decls = find_global_var_decl_lines(exp, var)
            if not decls:
                findings.append(Finding("R1_VAR_DECL_MISSING", f"{mode}: missing declaration for {var}"))
                continue
            for d in decls:
                if not re.search(r"\bthread_local\b", d):
                    findings.append(Finding("R1_NOT_THREAD_LOCAL", f"{mode}: `{d}` lacks thread_local"))
        # Verify HIP teardown function resets pending mulsig & eh_concat
        if mode == "HIP_CXX_HOST":
            destroy_fn = extract_function_def(exp, "rocm_engine_destroy")
            if not destroy_fn:
                findings.append(Finding("R1_DESTROY_FN_MISSING", f"{mode}: missing rocm_engine_destroy"))
            else:
                dm = strip_comments_and_strings_preserve_len(destroy_fn)
                if not re.search(r"\bg_pending_mulsig\s*=\s*\{\s*\}\s*;", dm):
                    findings.append(Finding("R1_DESTROY_NO_CLEAR_MULSIG", f"{mode}: rocm_engine_destroy does not reset g_pending_mulsig"))
                if not re.search(r"\bg_pending_eh_concat\s*=\s*\{\s*\}\s*;", dm):
                    findings.append(Finding("R1_DESTROY_NO_CLEAR_EH", f"{mode}: rocm_engine_destroy does not reset g_pending_eh_concat"))
    return findings


def audit_r3_hip_guard_and_isolation(
    seams_src: str,
    u4_experts_src: Optional[str] = None,
) -> List[Finding]:
    findings: List[Finding] = []
    expanded: Dict[str, str] = {}
    for mode, macros in HOST_MODES.items():
        exp, errs = preprocess_cpp(seams_src, macros)
        if errs:
            findings.append(Finding("R3_PP_UNBALANCED", f"{mode}: {errs[:3]}"))
        expanded[mode] = exp

    hip_src = expanded["HIP_CXX_HOST"]
    musa_src = expanded["MUSA_CXX_HOST"]
    cuda_src = expanded["CUDA_CXX_HOST"]

    # 1. Zero ROCm env leakage into CUDA_CXX_HOST
    if ENV_VAR in strip_comments_and_strings_preserve_len(cuda_src, keep_strings=True):
        findings.append(Finding("R3_CUDA_ENV_LEAK", f"CUDA_CXX_HOST leaks {ENV_VAR}"))

    # 2. Discover env parser & HIP RAII guard(s)
    env_fn_name, _ = extract_env_parser_bundle(hip_src)
    if not env_fn_name:
        findings.append(Finding("R3_ENV_FN_MISSING", f"HIP_CXX_HOST missing {ENV_VAR} parser function"))

    guards = discover_hip_mulsig_guards(hip_src, env_fn_name)
    if not guards:
        findings.append(Finding("R3_HIP_RAII_GUARD_MISSING", "HIP_CXX_HOST has no RAII guard managing g_allow_defer_mulsig"))
        return findings

    guard_by_name: Dict[str, GuardInfo] = {g.name: g for g in guards}
    valid_guard_names: List[str] = []

    for g in guards:
        gm = strip_comments_and_strings_preserve_len(g.definition, keep_strings=False)
        dtor_m = re.search(rf"~{re.escape(g.name)}\s*\(\s*\)\s*(?:noexcept(?:\s*\([^)]*\))?\s*)?\{{", gm)
        if not dtor_m:
            findings.append(Finding("R3_GUARD_NO_DTOR", f"{g.name}: missing destructor body"))
            continue
        bo = gm.find("{", dtor_m.start())
        bc = _find_matching_delim(gm, bo, "{", "}")
        dtor_body = gm[bo:bc + 1] if bc != -1 else ""
        ctor_area = gm[:dtor_m.start()]

        prev_m = re.search(
            r"\b([A-Za-z_][A-Za-z0-9_]*)\s*(?:\(\s*g_allow_defer_mulsig\s*\)|=\s*g_allow_defer_mulsig\b)",
            ctor_area,
        )
        if not prev_m:
            findings.append(Finding("R3_GUARD_NO_SAVE_PREV", f"{g.name}: constructor does not save previous g_allow_defer_mulsig"))
            continue
        prev_var = prev_m.group(1)

        if re.search(r"\bg_allow_defer_moe_combine\s*=\s*true\b", gm):
            findings.append(Finding("R3_GUARD_ENABLES_MOE_COMBINE", f"{g.name}: sets g_allow_defer_moe_combine = true under HIP"))
            continue

        # Check every `g_allow_defer_mulsig = true` in ctor is gated by an `if (<env_fn or bool param>)`
        ungated_true = False
        gated_spans: List[Tuple[int, int]] = []
        for im in re.finditer(r"\bif\s*\(", ctor_area):
            lp = ctor_area.find("(", im.start())
            rp = _find_matching_delim(ctor_area, lp, "(", ")")
            if rp == -1:
                continue
            cond = ctor_area[lp + 1:rp]
            cond_gates = (
                bool(env_fn_name and re.search(rf"\b{re.escape(env_fn_name)}\s*\(", cond))
                or (g.ctor_takes_bool and bool(re.search(r"\b[A-Za-z_][A-Za-z0-9_]*\b", cond)))
            )
            if not cond_gates:
                continue
            idx = rp + 1
            while idx < len(ctor_area) and ctor_area[idx].isspace():
                idx += 1
            if idx < len(ctor_area) and ctor_area[idx] == "{":
                bc2 = _find_matching_delim(ctor_area, idx, "{", "}")
                if bc2 != -1:
                    gated_spans.append((idx, bc2 + 1))
            else:
                semi2 = ctor_area.find(";", idx)
                if semi2 != -1:
                    gated_spans.append((idx, semi2 + 1))
        for tm in re.finditer(r"\bg_allow_defer_mulsig\s*=\s*true\b", ctor_area):
            if not any(lo <= tm.start() < hi for lo, hi in gated_spans):
                ungated_true = True
                break
        if ungated_true:
            findings.append(Finding("R3_GUARD_HARDCODES_TRUE", f"{g.name}: unconditionally hardcodes g_allow_defer_mulsig = true (ignores {ENV_VAR}=0)"))
            continue

        if not g.ctor_uses_env_fn and not g.ctor_takes_bool:
            findings.append(Finding("R3_GUARD_NOT_ENV_GATED", f"{g.name}: constructor neither calls {env_fn_name} nor takes a bool enable parameter"))
            continue

        if not re.search(r"\bflush_pending_mulsig\s*\(\s*\)", dtor_body):
            findings.append(Finding("R3_GUARD_DTOR_NO_FLUSH", f"{g.name}: destructor omits flush_pending_mulsig()"))
            continue

        if not re.search(rf"\bg_allow_defer_mulsig\s*=\s*{re.escape(prev_var)}\s*;", dtor_body):
            findings.append(Finding("R3_GUARD_DTOR_NO_RESTORE_PREV", f"{g.name}: destructor does not restore g_allow_defer_mulsig = {prev_var}"))
            continue

        if re.search(r"\bg_allow_defer_eh_concat\s*=\s*true\b", gm):
            findings.append(Finding("R3_GUARD_ENABLES_EH_CONCAT", f"{g.name}: must not enable g_allow_defer_eh_concat under HIP"))
            continue

        valid_guard_names.append(g.name)

    # 3. Verify Sym-TP2 make_win_body & make_draft_body instantiate a valid RAII guard
    required_sites = (
        ("make_win_body", ("layer_head",)),
        ("make_draft_body", ("block_attend",)),
    )
    for site_name, before_toks in required_sites:
        decl = extract_lambda_decl(hip_src, site_name)
        if not decl:
            findings.append(Finding("R3_SITE_MISSING", f"HIP_CXX_HOST missing {site_name}"))
            continue
        inner = extract_inner_returned_lambda(decl)
        if not inner:
            findings.append(Finding("R3_SITE_INNER_MISSING", f"HIP_CXX_HOST {site_name} missing returned lambda body"))
            continue
        inner_masked = strip_comments_and_strings_preserve_len(inner, keep_strings=False)
        if re.search(r"\bg_allow_defer_moe_combine\s*=\s*true\b", inner_masked):
            findings.append(Finding("R3_SITE_ENABLES_MOE_COMBINE", f"{site_name} sets g_allow_defer_moe_combine = true"))
        if re.search(r"\bg_allow_defer_mulsig\s*=", inner_masked):
            findings.append(Finding("R3_SITE_RAW_MULSIG_ASSIGN", f"{site_name} mutates g_allow_defer_mulsig directly instead of using RAII guard"))
        hit = _guard_instantiation_in_top_scope(inner, valid_guard_names, before_toks)
        if not hit:
            findings.append(Finding("R3_SITE_GUARD_MISSING", f"{site_name} does not instantiate a valid RAII mulsig guard in top lambda scope before {before_toks}"))
        else:
            gname, stmt = hit
            ginfo = guard_by_name[gname]
            if ginfo.ctor_takes_bool:
                if not (env_fn_name and re.search(rf"\b{re.escape(env_fn_name)}\s*\(", stmt)):
                    findings.append(Finding("R3_SITE_GUARD_ARG_NOT_ENV", f"{site_name}: `{stmt}` does not gate {gname} with {env_fn_name}()"))

    # Also audit optional Sym-TP2 execution bodies (build_body / finish_one): never raw-assign or enable moe_combine
    for opt_site in ("build_body", "finish_one"):
        decl = extract_lambda_decl(hip_src, opt_site)
        if not decl:
            continue
        inner = extract_inner_returned_lambda(decl) or decl
        im = strip_comments_and_strings_preserve_len(inner, keep_strings=False)
        if re.search(r"\bg_allow_defer_moe_combine\s*=\s*true\b", im):
            findings.append(Finding("R3_OPT_SITE_ENABLES_MOE_COMBINE", f"{opt_site} sets g_allow_defer_moe_combine = true"))
        if re.search(r"\bg_allow_defer_mulsig\s*=", im):
            findings.append(Finding("R3_OPT_SITE_RAW_MULSIG_ASSIGN", f"{opt_site} mutates g_allow_defer_mulsig directly without RAII guard"))

    # 4. Audit q4_mul_sigmoid_q8_1_seam safety guards in HIP_CXX_HOST
    seam_ms = extract_function_def(hip_src, "q4_mul_sigmoid_q8_1_seam")
    if not seam_ms:
        findings.append(Finding("R3_MULSIG_SEAM_MISSING", "HIP_CXX_HOST missing q4_mul_sigmoid_q8_1_seam"))
    else:
        sm = strip_comments_and_strings_preserve_len(seam_ms, keep_strings=False)
        checks = (
            ("R3_SEAM_NO_REPACK_GATE", r"\bimma_repack_active\s*\(\s*\)"),
            ("R3_SEAM_NO_ALLOW_CHECK", r"\bg_allow_defer_mulsig\b"),
            ("R3_SEAM_NO_HDIM256", r"\bhead_dim\s*==\s*256\b"),
            ("R3_SEAM_NO_NHEAD16", r"\bn_head\s*==\s*16\b"),
            ("R3_SEAM_NO_NHEAD8", r"\bn_head\s*==\s*8\b"),
            ("R3_SEAM_NO_ROWS_MIN1", r"\brows\s*>=\s*1\b"),
            ("R3_SEAM_NO_ROWS_MAX31", r"\brows\s*<=\s*31\b"),
            ("R3_SEAM_NO_ALIGN16", r"(?:&\s*(?:15u?|0x[fF]u?)\s*\)\s*==\s*0u?|%\s*16u?\s*==\s*0u?)"),
        )
        for code, pat in checks:
            if not re.search(pat, sm):
                findings.append(Finding(code, f"q4_mul_sigmoid_q8_1_seam missing guard `{pat}`"))
        defer_blk = extract_if_block_in_fn(seam_ms, "g_allow_defer_mulsig")
        if not defer_blk:
            findings.append(Finding("R3_SEAM_DEFER_BLOCK_MISSING", "q4_mul_sigmoid_q8_1_seam missing defer if-block"))
        else:
            dm = strip_comments_and_strings_preserve_len(defer_blk, keep_strings=False)
            p_flush = dm.find("flush_pending_mulsig")
            p_assign = dm.find("g_pending_mulsig =")
            if p_flush == -1 or (p_assign != -1 and p_flush > p_assign):
                findings.append(Finding("R3_SEAM_NO_PRE_OVERWRITE_FLUSH", "q4_mul_sigmoid_q8_1_seam overwrites g_pending_mulsig without prior flush_pending_mulsig()"))

    # 5. Audit lin_raw mulsig consumer guards in HIP_CXX_HOST
    lin_raw_fn = extract_function_def(hip_src, "lin_raw")
    if not lin_raw_fn:
        findings.append(Finding("R3_LIN_RAW_MISSING", "HIP_CXX_HOST missing lin_raw"))
    else:
        ms_blk = extract_if_block_in_fn(lin_raw_fn, "g_pending_mulsig.valid")
        if not ms_blk:
            findings.append(Finding("R3_LIN_RAW_MULSIG_BLOCK_MISSING", "lin_raw missing if (g_pending_mulsig.valid) block"))
        else:
            lm = strip_comments_and_strings_preserve_len(ms_blk, keep_strings=False)
            lin_checks = (
                ("R3_LIN_NO_XQ_HALF_GUARD", r"!\s*xq_is_half\b"),
                ("R3_LIN_NO_ROWS_PER_X_GUARD", r"\brows_per_x\s*==\s*0\b.*?\brows_per_x\s*==\s*w\.n_out\b"),
                ("R3_LIN_NO_ATT_EQ_X", r"\bg_pending_mulsig\.att\s*==\s*x\b"),
                ("R3_LIN_NO_Q8_EQ_XQ", r"\bg_pending_mulsig\.q8\s*==\s*xq\b"),
                ("R3_LIN_NO_ROWS_EQ", r"\bg_pending_mulsig\.rows\s*==\s*rows\b"),
                ("R3_LIN_NO_STREAM_EQ", r"\bg_pending_mulsig\.stream\s*==\s*e->st_\b"),
                ("R3_LIN_NO_U4_DECODE_MULSIG", r"\bimma_u4_dense_decode_mulsig\s*\("),
                ("R3_LIN_NO_FALLBACK_FLUSH", r"\bflush_pending_mulsig\s*\(\s*\)\s*;"),
            )
            for code, pat in lin_checks:
                if not re.search(pat, lm, re.DOTALL):
                    findings.append(Finding(code, f"lin_raw mulsig consumer missing `{pat}`"))
            u4_blk = extract_if_block_in_fn(ms_blk, "imma_lookup_u4_dense")
            if not u4_blk or not re.search(
                r"\bg_pending_mulsig\s*=\s*p\s*;",
                strip_comments_and_strings_preserve_len(u4_blk, keep_strings=False),
            ):
                findings.append(Finding(
                    "R3_LIN_U4_NO_RESTORE_PENDING",
                    "lin_raw U4 mulsig branch does not restore `g_pending_mulsig = p;` before fallback flush",
                ))
            u8_blk = extract_if_block_in_fn(ms_blk, "imma_lookup_u8")
            if u8_blk and not re.search(
                r"\bg_pending_mulsig\s*=\s*p\s*;",
                strip_comments_and_strings_preserve_len(u8_blk, keep_strings=False),
            ):
                findings.append(Finding(
                    "R3_LIN_U8_NO_RESTORE_PENDING",
                    "lin_raw U8 mulsig branch does not restore `g_pending_mulsig = p;` before fallback flush",
                ))

    # 6. Audit q4_mtp_eh_concat_seam HIP isolation & MUSA preservation
    hip_eh = extract_function_def(hip_src, "q4_mtp_eh_concat_seam")
    if not hip_eh:
        findings.append(Finding("R3_HIP_EH_SEAM_MISSING", "HIP_CXX_HOST missing q4_mtp_eh_concat_seam"))
    else:
        ehm = strip_comments_and_strings_preserve_len(hip_eh, keep_strings=False)
        if re.search(r"\bg_pending_eh_concat\s*=\s*\{", ehm):
            if re.search(r"\bg_allow_defer_mulsig\b", ehm):
                findings.append(Finding(
                    "R3_HIP_EH_CONCAT_HIJACKED",
                    "HIP q4_mtp_eh_concat_seam is still gated by g_allow_defer_mulsig (would hijack into MUSA-only g_pending_eh_concat)",
                ))
            elif not re.search(r"\bg_allow_defer_eh_concat\b", ehm):
                findings.append(Finding(
                    "R3_HIP_EH_CONCAT_UNGATED",
                    "HIP q4_mtp_eh_concat_seam defers into g_pending_eh_concat without dedicated isolation flag",
                ))

    # MUSA zero-regression audit
    musa_eh = extract_function_def(musa_src, "q4_mtp_eh_concat_seam")
    if not musa_eh or not re.search(r"\bg_pending_eh_concat\s*=\s*\{", strip_comments_and_strings_preserve_len(musa_eh)):
        findings.append(Finding("R3_MUSA_EH_REGRESSION", "MUSA_CXX_HOST lost q4_mtp_eh_concat_seam defer path"))
    musa_dmcg = extract_struct_def(musa_src, "DeferMoeCombineGuard")
    if not musa_dmcg:
        findings.append(Finding("R3_MUSA_DMCG_MISSING", "MUSA_CXX_HOST lost DeferMoeCombineGuard"))
    else:
        mm = strip_comments_and_strings_preserve_len(musa_dmcg, keep_strings=False)
        for req_tok in (
            "g_allow_defer_moe_combine = false",
            "g_allow_defer_mulsig = true",
            "clear_pending_ph128()",
            "flush_pending_eh_concat()",
            "flush_pending_mulsig()",
            "flush_pending_moe_combine()",
            "g_allow_defer_moe_combine = prev_allow",
            "g_allow_defer_mulsig = prev_mulsig",
        ):
            if req_tok not in mm:
                findings.append(Finding("R3_MUSA_DMCG_REGRESSION", f"MUSA DeferMoeCombineGuard missing `{req_tok}`"))

    # 7. Precision guardrail on imma_u4_experts.hip (if provided)
    if u4_experts_src is not None:
        dev_hip, dev_errs = preprocess_cpp(u4_experts_src, DEVICE_MODES["HIP_DEVICE"])
        if dev_errs:
            findings.append(Finding("R3_U4_PP_UNBALANCED", f"imma_u4_experts.hip HIP_DEVICE: {dev_errs[:3]}"))
        else:
            for kname in ("imma_quant_compact_mulsig_2048_kernel", "imma_quant_compact_mulsig_4096_kernel"):
                kfn = extract_function_def(dev_hip, kname)
                if not kfn:
                    findings.append(Finding("R3_U4_MULSIG_KERNEL_MISSING", f"HIP_DEVICE missing {kname}"))
                elif "__builtin_amdgcn_rcpf" in strip_comments_and_strings_preserve_len(kfn):
                    findings.append(Finding("R3_U4_MULSIG_RCPF_FORBIDDEN", f"{kname} uses forbidden __builtin_amdgcn_rcpf under HIP_DEVICE"))

    return findings


# =============================================================================
# R2 Live g++ -std=c++20 -O2 9-Coordinate Fail-Closed Env Probe
# =============================================================================

def run_live_env_probe(seams_src: str) -> Tuple[List[Finding], List[str]]:
    findings: List[Finding] = []
    trace: List[str] = []
    hip_src, pp_errs = preprocess_cpp(seams_src, HOST_MODES["HIP_CXX_HOST"])
    if pp_errs:
        return [Finding("R2_PP_ERROR", str(pp_errs[:3]))], trace

    entry_fn, bundle = extract_env_parser_bundle(hip_src)
    if not entry_fn or not bundle:
        return [Finding("R2_ENV_PARSER_MISSING", f"cannot locate {ENV_VAR} parser in HIP_CXX_HOST seams.cpp")], trace

    cpp_code = f"""
#include <cstdio>
#include <cstdlib>
#include <cstring>

{bundle}

int main() {{
    const bool enabled = {entry_fn}();
    std::printf("RESULT=%d\\n", enabled ? 1 : 0);
    std::fflush(stdout);
    return 0;
}}
"""
    with tempfile.TemporaryDirectory(prefix="r13d_env_") as td:
        src_p = Path(td) / "probe_env.cpp"
        bin_p = Path(td) / "probe_env"
        src_p.write_text(cpp_code, encoding="utf-8")
        comp = subprocess.run(
            ["g++", "-std=c++20", "-O2", "-Wall", "-Wextra", str(src_p), "-o", str(bin_p)],
            capture_output=True,
            text=True,
            timeout=60,
        )
        if comp.returncode != 0:
            return [Finding("R2_ENV_COMPILE_FAIL", comp.stderr.strip()[:600])], trace

        for coord, val, expect_abort, expect_bool in ENV_CCT_TABLE:
            env = dict(os.environ)
            if val is None:
                env.pop(ENV_VAR, None)
            else:
                env[ENV_VAR] = val
            run = subprocess.run(
                [str(bin_p)],
                env=env,
                capture_output=True,
                text=True,
                timeout=15,
            )
            aborted = (run.returncode == -signal.SIGABRT) or (run.returncode == 128 + signal.SIGABRT)
            if expect_abort:
                if not aborted or not run.stderr.strip():
                    findings.append(Finding(
                        "R2_ENV_NOT_FAILCLOSED",
                        f"{coord} ({ENV_VAR}={val!r}): expected SIGABRT+stderr, got rc={run.returncode}, "
                        f"stdout={run.stdout.strip()!r}, stderr={run.stderr.strip()!r}",
                    ))
                else:
                    trace.append(f"{coord}: ABORT+stderr OK")
            else:
                want_line = f"RESULT={expect_bool}"
                if run.returncode != 0 or run.stdout.strip() != want_line:
                    findings.append(Finding(
                        "R2_ENV_WRONG_VALUE",
                        f"{coord} ({ENV_VAR}={val!r}): expected rc=0 & {want_line!r}, got rc={run.returncode}, "
                        f"stdout={run.stdout.strip()!r}, stderr={run.stderr.strip()!r}",
                    ))
                else:
                    trace.append(f"{coord}: {want_line} OK")
    return findings, trace


# =============================================================================
# R4 Live C++20 Dual-Thread Concurrent State-Machine CCT Harness (TSan + ASan/UBSan)
# =============================================================================

def _extract_r4_real_slices(seams_src: str) -> Tuple[Optional[Dict[str, str]], List[Finding]]:
    findings: List[Finding] = []
    hip_src, pp_errs = preprocess_cpp(seams_src, HOST_MODES["HIP_CXX_HOST"])
    if pp_errs:
        return None, [Finding("R4_PP_ERROR", str(pp_errs[:3]))]

    env_fn, env_bundle = extract_env_parser_bundle(hip_src)
    if not env_fn or not env_bundle:
        findings.append(Finding("R4_NO_ENV_BUNDLE", f"missing {ENV_VAR} parser"))

    guards = discover_hip_mulsig_guards(hip_src, env_fn)
    if not guards:
        findings.append(Finding("R4_NO_HIP_GUARD", "missing HIP RAII guard for g_allow_defer_mulsig"))

    st_ms = extract_struct_def(hip_src, "PendingMulSigmoid")
    st_eh = extract_struct_def(hip_src, "PendingEhConcat")
    fn_flush_ms = extract_function_def(hip_src, "flush_pending_mulsig")
    fn_flush_eh = extract_function_def(hip_src, "flush_pending_eh_concat")
    fn_seam_ms = extract_function_def(hip_src, "q4_mul_sigmoid_q8_1_seam")
    fn_seam_eh = extract_function_def(hip_src, "q4_mtp_eh_concat_seam")
    fn_lin_raw = extract_function_def(hip_src, "lin_raw")
    blk_lin_ms = extract_if_block_in_fn(fn_lin_raw, "g_pending_mulsig.valid") if fn_lin_raw else None

    for tag, val in (
        ("PendingMulSigmoid", st_ms),
        ("PendingEhConcat", st_eh),
        ("flush_pending_mulsig", fn_flush_ms),
        ("flush_pending_eh_concat", fn_flush_eh),
        ("q4_mul_sigmoid_q8_1_seam", fn_seam_ms),
        ("q4_mtp_eh_concat_seam", fn_seam_eh),
        ("lin_raw::g_pending_mulsig", blk_lin_ms),
    ):
        if not val:
            findings.append(Finding("R4_EXTRACT_MISSING", f"cannot extract {tag} from HIP_CXX_HOST seams.cpp"))

    # Extract verbatim declarations of the state variables (NEVER synthesize thread_local!)
    decl_lines: List[str] = []
    for var in ("g_allow_defer_moe_combine", "g_pending_mulsig", "g_allow_defer_mulsig", "g_pending_eh_concat"):
        d = find_global_var_decl_lines(hip_src, var)
        if not d:
            findings.append(Finding("R4_VAR_DECL_MISSING", f"cannot extract verbatim decl for {var}"))
        else:
            decl_lines.append(d[0])
    if re.search(r"\bg_allow_defer_eh_concat\b", strip_comments_and_strings_preserve_len(hip_src)):
        d_eh = find_global_var_decl_lines(hip_src, "g_allow_defer_eh_concat")
        if d_eh:
            decl_lines.append(d_eh[0])

    if findings:
        return None, findings

    chosen_guard = guards[0]
    win_decl = extract_lambda_decl(hip_src, "make_win_body") or ""
    for g in guards:
        if re.search(rf"\b{re.escape(g.name)}\b", win_decl):
            chosen_guard = g
            break

    guard_ctor_args = f"({env_fn}())" if chosen_guard.ctor_takes_bool else "{}"

    return {
        "env_fn": env_fn,
        "env_bundle": env_bundle,
        "guard_name": chosen_guard.name,
        "guard_def": chosen_guard.definition,
        "guard_ctor_args": guard_ctor_args,
        "struct_ms": st_ms,
        "struct_eh": st_eh,
        "var_decls": "\n".join(decl_lines),
        "flush_ms": fn_flush_ms,
        "flush_eh": fn_flush_eh,
        "seam_ms": fn_seam_ms,
        "seam_eh": fn_seam_eh,
        "lin_ms_block": blk_lin_ms,
    }, []


def build_r4_harness_cpp(slices: Dict[str, str], rounds: int = 1000) -> str:
    return f"""
#include <atomic>
#include <barrier>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {{

struct Dev {{
    void* p = nullptr;
    int n_out = 2048;
    float scale = 1.0f;
}};

struct Engine {{
    void* st_ = nullptr;
}};

struct ThreadObs {{
    int rank = -1;
    void* own_stream = nullptr;
    int u4_mulsig_calls = 0;
    int u8_mulsig_calls = 0;
    int q4_mulsig_musa_calls = 0;
    int orig_mulsig_calls = 0;
    int orig_eh_calls = 0;
    int fell_through_lin = 0;
    int cross_stream_err = 0;
    int unaligned_u4_err = 0;
    bool force_u4_fail = false;
    bool force_musa_mulsig_fail = false;
    bool use_u8_weight = false;
    void* last_flush_stream = nullptr;
    const float* last_u4_att = nullptr;
    const float* last_u4_qg = nullptr;
}};

thread_local ThreadObs g_obs{{}};
std::atomic<int> g_global_failures{{0}};

void record_fail(const char* tag, const char* detail) {{
    g_global_failures.fetch_add(1, std::memory_order_relaxed);
    std::fprintf(stderr, "[R4_FAIL] %s: %s\\n", tag, detail);
}}

// Minimal stubs matching seams.cpp helper calls
bool imma_repack_active() noexcept {{ return true; }}
size_t imma_work_scratch_bytes(size_t b) noexcept {{ return b; }}
inline void clear_pending_ph128() noexcept {{}}
inline void flush_pending_moe_combine() noexcept {{}}
struct PendingMoeCombineStub {{ bool valid = false; }};
thread_local PendingMoeCombineStub g_pending_moe_combine{{}};
thread_local PendingMoeCombineStub g_moe_combine_already_done{{}};

void original_q4_mul_sigmoid_q8_1(const float* att, const float* qg, void* q8,
                                  int head_dim, int n_head, int rows, void* stream) {{
    (void)att; (void)qg; (void)q8; (void)head_dim; (void)n_head; (void)rows;
    if (g_obs.own_stream && stream != g_obs.own_stream) {{
        g_obs.cross_stream_err++;
    }}
    g_obs.last_flush_stream = stream;
    g_obs.orig_mulsig_calls++;
}}

void original_q4_mtp_eh_concat(const float* e, const float* h,
                               const float* w_enorm, const float* w_hnorm,
                               float* eh_in, int n_embd, int hc, int rows, float eps, void* stream) {{
    (void)e; (void)h; (void)w_enorm; (void)w_hnorm; (void)eh_in;
    (void)n_embd; (void)hc; (void)rows; (void)eps; (void)stream;
    g_obs.orig_eh_calls++;
}}

namespace gm {{
struct ImmaU4DenseMeta {{ int tag = 4; }};
struct ImmaU8Meta {{ int tag = 8; }};

ImmaU4DenseMeta g_u4_meta{{}};
ImmaU8Meta g_u8_meta{{}};

bool q4_mul_sigmoid_q8_1_musa(const float* att, const float* qg, void* q8,
                              int head_dim, int n_head, int rows, void* stream) {{
    (void)att; (void)qg; (void)q8; (void)head_dim; (void)n_head; (void)rows;
    if (g_obs.own_stream && stream != g_obs.own_stream) {{
        g_obs.cross_stream_err++;
    }}
    g_obs.last_flush_stream = stream;
    if (g_obs.force_musa_mulsig_fail) return false;
    g_obs.q4_mulsig_musa_calls++;
    return true;
}}

const ImmaU4DenseMeta* imma_lookup_u4_dense(const void* p) {{
    if (!p || g_obs.use_u8_weight) return nullptr;
    return &g_u4_meta;
}}

const ImmaU8Meta* imma_lookup_u8(const void* p) {{
    if (!p || !g_obs.use_u8_weight) return nullptr;
    return &g_u8_meta;
}}

void* imma_lookup_decode_scratch(const Engine*, size_t* bytes) {{
    alignas(64) static uint8_t scratch[4096];
    if (bytes) *bytes = sizeof(scratch);
    return scratch;
}}

bool imma_u4_dense_decode_mulsig(const ImmaU4DenseMeta&, const float* att, const float* qg,
                                 float* y, int rows, void* stream, float scale,
                                 void* ds, size_t work_bytes) {{
    (void)y; (void)rows; (void)scale; (void)ds; (void)work_bytes;
    if (g_obs.own_stream && stream != g_obs.own_stream) {{
        g_obs.cross_stream_err++;
    }}
    if (((reinterpret_cast<uintptr_t>(att) | reinterpret_cast<uintptr_t>(qg)) & 15u) != 0u) {{
        g_obs.unaligned_u4_err++;
    }}
    g_obs.last_u4_att = att;
    g_obs.last_u4_qg = qg;
    g_obs.u4_mulsig_calls++;
    return !g_obs.force_u4_fail;
}}

bool imma_u8_dense_decode_mulsig(const ImmaU8Meta&, const float* att, const float* qg,
                                 float* y, int rows, void* stream, float scale,
                                 void* ds, size_t work_bytes) {{
    (void)att; (void)qg; (void)y; (void)rows; (void)scale; (void)ds; (void)work_bytes;
    if (g_obs.own_stream && stream != g_obs.own_stream) {{
        g_obs.cross_stream_err++;
    }}
    g_obs.u8_mulsig_calls++;
    return true;
}}
}} // namespace gm

// === REAL EXTRACTED CODE FROM seams.cpp (HIP_CXX_HOST) ===
{slices["env_bundle"]}

{slices["struct_ms"]}

{slices["struct_eh"]}

{slices["var_decls"]}

{slices["flush_eh"]}

{slices["flush_ms"]}

{slices["guard_def"]}

{slices["seam_ms"]}

{slices["seam_eh"]}

void sim_lin_raw(Engine* e, const Dev& w, const float* x, float* y, int rows, const void* xq,
                 int rows_per_x, bool xq_is_half) {{
{slices["lin_ms_block"]}
    g_obs.fell_through_lin++;
}}
// === END REAL EXTRACTED CODE ===

struct RankArena {{
    alignas(64) float att_a[256];
    alignas(64) float att_b[256];
    alignas(64) float qg_a[256];
    alignas(64) float qg_b[256];
    alignas(64) float y_buf[64];
    alignas(64) float eh_e[64];
    alignas(64) float eh_h[64];
    alignas(64) float eh_we[64];
    alignas(64) float eh_wh[64];
    alignas(64) float eh_out[128];
    alignas(64) uint8_t q8_a[256];
    alignas(64) uint8_t q8_b[256];
    int weight_tok = 1;
    int stream_tok = 0;
}};

struct OutcomeSig {{
    int u4_calls;
    int flush_musa;
    int orig_eh;
    int fell_lin;
    int cross_stream;
    int unaligned_u4;
    int pending_ms_after;
    int pending_eh_after;
    int allow_ms_after;
    int moe_allow_seen;
}};

enum class Scenario : int {{
    NORMAL_TP2_H8_R1 = 0,
    NORMAL_TP2_H8_R31,
    NORMAL_SINGLE_H16_R8,
    U4_FAIL_RESTORE_FLUSH,
    CROSS_STREAM_MISMATCH,
    ATT_PTR_MISMATCH,
    Q8_PTR_MISMATCH,
    ROWS_MISMATCH,
    XQ_IS_HALF_TRUE,
    ROWS_PER_X_MISMATCH,
    ATT_MISALIGNED_4B,
    QG_MISALIGNED_4B,
    EDGE_BAD_ARGS_4X,
    BACK_TO_BACK_DEFER,
    THROW_AND_NESTED_GUARD,
    EARLY_RETURN_NO_LIN,
    EH_CONCAT_NO_HIJACK,
    COUNT
}};

struct CctRow {{
    Scenario sc;
    const char* name;
    OutcomeSig want_enabled;
    OutcomeSig want_disabled;
}};

static constexpr CctRow kCctTable[] = {{
    {{Scenario::NORMAL_TP2_H8_R1,      "R01_NORMAL_TP2_H8_R1",      {{1, 0, 0, 0, 0, 0, 0, 0, 0, 0}}, {{0, 1, 0, 1, 0, 0, 0, 0, 0, 0}}}},
    {{Scenario::NORMAL_TP2_H8_R31,     "R02_NORMAL_TP2_H8_R31",     {{1, 0, 0, 0, 0, 0, 0, 0, 0, 0}}, {{0, 1, 0, 1, 0, 0, 0, 0, 0, 0}}}},
    {{Scenario::NORMAL_SINGLE_H16_R8,  "R03_NORMAL_SINGLE_H16_R8",  {{1, 0, 0, 0, 0, 0, 0, 0, 0, 0}}, {{0, 1, 0, 1, 0, 0, 0, 0, 0, 0}}}},
    {{Scenario::U4_FAIL_RESTORE_FLUSH, "R04_U4_FAIL_RESTORE_FLUSH", {{1, 1, 0, 1, 0, 0, 0, 0, 0, 0}}, {{0, 1, 0, 1, 0, 0, 0, 0, 0, 0}}}},
    {{Scenario::CROSS_STREAM_MISMATCH, "R05_CROSS_STREAM_MISMATCH", {{0, 1, 0, 1, 0, 0, 0, 0, 0, 0}}, {{0, 1, 0, 1, 0, 0, 0, 0, 0, 0}}}},
    {{Scenario::ATT_PTR_MISMATCH,      "R06_ATT_PTR_MISMATCH",      {{0, 1, 0, 1, 0, 0, 0, 0, 0, 0}}, {{0, 1, 0, 1, 0, 0, 0, 0, 0, 0}}}},
    {{Scenario::Q8_PTR_MISMATCH,       "R07_Q8_PTR_MISMATCH",       {{0, 1, 0, 1, 0, 0, 0, 0, 0, 0}}, {{0, 1, 0, 1, 0, 0, 0, 0, 0, 0}}}},
    {{Scenario::ROWS_MISMATCH,         "R08_ROWS_MISMATCH",         {{0, 1, 0, 1, 0, 0, 0, 0, 0, 0}}, {{0, 1, 0, 1, 0, 0, 0, 0, 0, 0}}}},
    {{Scenario::XQ_IS_HALF_TRUE,       "R09_XQ_IS_HALF_TRUE",       {{0, 1, 0, 1, 0, 0, 0, 0, 0, 0}}, {{0, 1, 0, 1, 0, 0, 0, 0, 0, 0}}}},
    {{Scenario::ROWS_PER_X_MISMATCH,   "R10_ROWS_PER_X_MISMATCH",   {{0, 1, 0, 1, 0, 0, 0, 0, 0, 0}}, {{0, 1, 0, 1, 0, 0, 0, 0, 0, 0}}}},
    {{Scenario::ATT_MISALIGNED_4B,     "R11_ATT_MISALIGNED_4B",     {{0, 1, 0, 1, 0, 0, 0, 0, 0, 0}}, {{0, 1, 0, 1, 0, 0, 0, 0, 0, 0}}}},
    {{Scenario::QG_MISALIGNED_4B,      "R12_QG_MISALIGNED_4B",      {{0, 1, 0, 1, 0, 0, 0, 0, 0, 0}}, {{0, 1, 0, 1, 0, 0, 0, 0, 0, 0}}}},
    {{Scenario::EDGE_BAD_ARGS_4X,      "R13_EDGE_BAD_ARGS_4X",      {{0, 4, 0, 0, 0, 0, 0, 0, 0, 0}}, {{0, 4, 0, 0, 0, 0, 0, 0, 0, 0}}}},
    {{Scenario::BACK_TO_BACK_DEFER,    "R14_BACK_TO_BACK_DEFER",    {{1, 1, 0, 0, 0, 0, 0, 0, 0, 0}}, {{0, 2, 0, 1, 0, 0, 0, 0, 0, 0}}}},
    {{Scenario::THROW_AND_NESTED_GUARD,"R15_THROW_AND_NESTED_GUARD",{{0, 0, 0, 0, 0, 0, 0, 0, 0, 0}}, {{0, 1, 0, 0, 0, 0, 0, 0, 0, 0}}}},
    {{Scenario::EARLY_RETURN_NO_LIN,   "R16_EARLY_RETURN_NO_LIN",   {{0, 1, 0, 0, 0, 0, 0, 0, 0, 0}}, {{0, 1, 0, 0, 0, 0, 0, 0, 0, 0}}}},
    {{Scenario::EH_CONCAT_NO_HIJACK,   "R17_EH_CONCAT_NO_HIJACK",   {{0, 0, 1, 0, 0, 0, 0, 0, 0, 0}}, {{0, 0, 1, 0, 0, 0, 0, 0, 0, 0}}}},
}};

OutcomeSig exec_scenario(int rank, RankArena& own, RankArena& peer, Scenario sc, bool yield_mid) {{
    g_obs = {{}};
    g_obs.rank = rank;
    g_obs.own_stream = &own.stream_tok;
    Engine eng{{&own.stream_tok}};
    Engine peer_eng{{&peer.stream_tok}};
    Dev w{{&own.weight_tok, 2048, 1.0f}};

    int moe_allow_seen = 0;
    bool outer_prev_broken = false;

    auto check_moe = [&]() {{
        if (g_allow_defer_moe_combine) moe_allow_seen = 1;
    }};

    switch (sc) {{
    case Scenario::NORMAL_TP2_H8_R1: {{
        {slices["guard_name"]} guard{slices["guard_ctor_args"]};
        check_moe();
        q4_mul_sigmoid_q8_1_seam(own.att_a, own.qg_a, own.q8_a, 256, 8, 1, eng.st_);
        if (yield_mid) std::this_thread::yield();
        sim_lin_raw(&eng, w, own.att_a, own.y_buf, 1, own.q8_a, 0, false);
        break;
    }}
    case Scenario::NORMAL_TP2_H8_R31: {{
        {slices["guard_name"]} guard{slices["guard_ctor_args"]};
        check_moe();
        q4_mul_sigmoid_q8_1_seam(own.att_a, own.qg_a, own.q8_a, 256, 8, 31, eng.st_);
        if (yield_mid) std::this_thread::yield();
        sim_lin_raw(&eng, w, own.att_a, own.y_buf, 31, own.q8_a, 2048, false);
        break;
    }}
    case Scenario::NORMAL_SINGLE_H16_R8: {{
        {slices["guard_name"]} guard{slices["guard_ctor_args"]};
        check_moe();
        q4_mul_sigmoid_q8_1_seam(own.att_a, own.qg_a, own.q8_a, 256, 16, 8, eng.st_);
        if (yield_mid) std::this_thread::yield();
        sim_lin_raw(&eng, w, own.att_a, own.y_buf, 8, own.q8_a, 0, false);
        break;
    }}
    case Scenario::U4_FAIL_RESTORE_FLUSH: {{
        g_obs.force_u4_fail = true;
        {slices["guard_name"]} guard{slices["guard_ctor_args"]};
        check_moe();
        q4_mul_sigmoid_q8_1_seam(own.att_a, own.qg_a, own.q8_a, 256, 8, 4, eng.st_);
        if (yield_mid) std::this_thread::yield();
        sim_lin_raw(&eng, w, own.att_a, own.y_buf, 4, own.q8_a, 0, false);
        break;
    }}
    case Scenario::CROSS_STREAM_MISMATCH: {{
        {slices["guard_name"]} guard{slices["guard_ctor_args"]};
        check_moe();
        q4_mul_sigmoid_q8_1_seam(own.att_a, own.qg_a, own.q8_a, 256, 8, 4, eng.st_);
        if (yield_mid) std::this_thread::yield();
        sim_lin_raw(&peer_eng, w, own.att_a, own.y_buf, 4, own.q8_a, 0, false);
        break;
    }}
    case Scenario::ATT_PTR_MISMATCH: {{
        {slices["guard_name"]} guard{slices["guard_ctor_args"]};
        check_moe();
        q4_mul_sigmoid_q8_1_seam(own.att_a, own.qg_a, own.q8_a, 256, 8, 4, eng.st_);
        if (yield_mid) std::this_thread::yield();
        sim_lin_raw(&eng, w, own.att_b, own.y_buf, 4, own.q8_a, 0, false);
        break;
    }}
    case Scenario::Q8_PTR_MISMATCH: {{
        {slices["guard_name"]} guard{slices["guard_ctor_args"]};
        check_moe();
        q4_mul_sigmoid_q8_1_seam(own.att_a, own.qg_a, own.q8_a, 256, 8, 4, eng.st_);
        if (yield_mid) std::this_thread::yield();
        sim_lin_raw(&eng, w, own.att_a, own.y_buf, 4, own.q8_b, 0, false);
        break;
    }}
    case Scenario::ROWS_MISMATCH: {{
        {slices["guard_name"]} guard{slices["guard_ctor_args"]};
        check_moe();
        q4_mul_sigmoid_q8_1_seam(own.att_a, own.qg_a, own.q8_a, 256, 8, 8, eng.st_);
        if (yield_mid) std::this_thread::yield();
        sim_lin_raw(&eng, w, own.att_a, own.y_buf, 4, own.q8_a, 0, false);
        break;
    }}
    case Scenario::XQ_IS_HALF_TRUE: {{
        {slices["guard_name"]} guard{slices["guard_ctor_args"]};
        check_moe();
        q4_mul_sigmoid_q8_1_seam(own.att_a, own.qg_a, own.q8_a, 256, 8, 4, eng.st_);
        if (yield_mid) std::this_thread::yield();
        sim_lin_raw(&eng, w, own.att_a, own.y_buf, 4, own.q8_a, 0, true);
        break;
    }}
    case Scenario::ROWS_PER_X_MISMATCH: {{
        {slices["guard_name"]} guard{slices["guard_ctor_args"]};
        check_moe();
        q4_mul_sigmoid_q8_1_seam(own.att_a, own.qg_a, own.q8_a, 256, 8, 4, eng.st_);
        if (yield_mid) std::this_thread::yield();
        sim_lin_raw(&eng, w, own.att_a, own.y_buf, 4, own.q8_a, 128, false);
        break;
    }}
    case Scenario::ATT_MISALIGNED_4B: {{
        {slices["guard_name"]} guard{slices["guard_ctor_args"]};
        check_moe();
        const float* unaligned_att = own.att_a + 1;
        q4_mul_sigmoid_q8_1_seam(unaligned_att, own.qg_a, own.q8_a, 256, 8, 4, eng.st_);
        if (yield_mid) std::this_thread::yield();
        sim_lin_raw(&eng, w, unaligned_att, own.y_buf, 4, own.q8_a, 0, false);
        break;
    }}
    case Scenario::QG_MISALIGNED_4B: {{
        {slices["guard_name"]} guard{slices["guard_ctor_args"]};
        check_moe();
        const float* unaligned_qg = own.qg_a + 1;
        q4_mul_sigmoid_q8_1_seam(own.att_a, unaligned_qg, own.q8_a, 256, 8, 4, eng.st_);
        if (yield_mid) std::this_thread::yield();
        sim_lin_raw(&eng, w, own.att_a, own.y_buf, 4, own.q8_a, 0, false);
        break;
    }}
    case Scenario::EDGE_BAD_ARGS_4X: {{
        {slices["guard_name"]} guard{slices["guard_ctor_args"]};
        check_moe();
        q4_mul_sigmoid_q8_1_seam(own.att_a, own.qg_a, own.q8_a, 256, 8, 0, eng.st_);
        q4_mul_sigmoid_q8_1_seam(own.att_a, own.qg_a, own.q8_a, 256, 8, 32, eng.st_);
        q4_mul_sigmoid_q8_1_seam(own.att_a, own.qg_a, own.q8_a, 128, 8, 4, eng.st_);
        q4_mul_sigmoid_q8_1_seam(own.att_a, own.qg_a, own.q8_a, 256, 4, 4, eng.st_);
        break;
    }}
    case Scenario::BACK_TO_BACK_DEFER: {{
        {slices["guard_name"]} guard{slices["guard_ctor_args"]};
        check_moe();
        q4_mul_sigmoid_q8_1_seam(own.att_a, own.qg_a, own.q8_a, 256, 8, 4, eng.st_);
        if (yield_mid) std::this_thread::yield();
        q4_mul_sigmoid_q8_1_seam(own.att_b, own.qg_b, own.q8_b, 256, 8, 4, eng.st_);
        if (yield_mid) std::this_thread::yield();
        sim_lin_raw(&eng, w, own.att_b, own.y_buf, 4, own.q8_b, 0, false);
        break;
    }}
    case Scenario::THROW_AND_NESTED_GUARD: {{
        {slices["guard_name"]} outer{slices["guard_ctor_args"]};
        check_moe();
        const bool expected_outer = g_allow_defer_mulsig;
        try {{
            {slices["guard_name"]} inner{slices["guard_ctor_args"]};
            check_moe();
            q4_mul_sigmoid_q8_1_seam(own.att_a, own.qg_a, own.q8_a, 256, 8, 4, eng.st_);
            if (yield_mid) std::this_thread::yield();
            throw std::runtime_error("simulated_mid_layer_error");
        }} catch (const std::runtime_error&) {{
            if (g_allow_defer_mulsig != expected_outer) {{
                outer_prev_broken = true;
            }}
        }}
        break;
    }}
    case Scenario::EARLY_RETURN_NO_LIN: {{
        auto early_step = [&]() {{
            {slices["guard_name"]} guard{slices["guard_ctor_args"]};
            check_moe();
            q4_mul_sigmoid_q8_1_seam(own.att_a, own.qg_a, own.q8_a, 256, 8, 4, eng.st_);
            if (yield_mid) std::this_thread::yield();
            return; // early return without calling lin_raw -> dtor MUST flush!
        }};
        early_step();
        break;
    }}
    case Scenario::EH_CONCAT_NO_HIJACK: {{
        {slices["guard_name"]} guard{slices["guard_ctor_args"]};
        check_moe();
        q4_mtp_eh_concat_seam(own.eh_e, own.eh_h, own.eh_we, own.eh_wh,
                              own.eh_out, 2048, 4, 1, 1e-6f, eng.st_);
        if (yield_mid) std::this_thread::yield();
        break;
    }}
    default:
        break;
    }}

    OutcomeSig out{{
        g_obs.u4_mulsig_calls,
        g_obs.q4_mulsig_musa_calls,
        g_obs.orig_eh_calls,
        g_obs.fell_through_lin,
        g_obs.cross_stream_err,
        g_obs.unaligned_u4_err,
        g_pending_mulsig.valid ? 1 : 0,
        g_pending_eh_concat.valid ? 1 : 0,
        (g_allow_defer_mulsig || outer_prev_broken) ? 1 : 0,
        moe_allow_seen,
    }};
    return out;
}}

bool sig_equal(const OutcomeSig& a, const OutcomeSig& b) {{
    return a.u4_calls == b.u4_calls &&
           a.flush_musa == b.flush_musa &&
           a.orig_eh == b.orig_eh &&
           a.fell_lin == b.fell_lin &&
           a.cross_stream == b.cross_stream &&
           a.unaligned_u4 == b.unaligned_u4 &&
           a.pending_ms_after == b.pending_ms_after &&
           a.pending_eh_after == b.pending_eh_after &&
           a.allow_ms_after == b.allow_ms_after &&
           a.moe_allow_seen == b.moe_allow_seen;
}}

void report_mismatch(const char* tag, int rank, int round, const OutcomeSig& got, const OutcomeSig& want) {{
    char buf[384];
    std::snprintf(
        buf, sizeof(buf),
        "rank=%d round=%d got=(u4=%d,fl=%d,eh=%d,lin=%d,xst=%d,unal=%d,pms=%d,peh=%d,ams=%d,moe=%d) "
        "want=(u4=%d,fl=%d,eh=%d,lin=%d,xst=%d,unal=%d,pms=%d,peh=%d,ams=%d,moe=%d)",
        rank, round,
        got.u4_calls, got.flush_musa, got.orig_eh, got.fell_lin, got.cross_stream,
        got.unaligned_u4, got.pending_ms_after, got.pending_eh_after, got.allow_ms_after, got.moe_allow_seen,
        want.u4_calls, want.flush_musa, want.orig_eh, want.fell_lin, want.cross_stream,
        want.unaligned_u4, want.pending_ms_after, want.pending_eh_after, want.allow_ms_after, want.moe_allow_seen);
    record_fail(tag, buf);
}}

}} // namespace

int main() {{
    const char* raw_env = std::getenv("{ENV_VAR}");
    const bool env_on = (!raw_env || !*raw_env || std::strcmp(raw_env, "1") == 0);
    RankArena arena0{{}}, arena1{{}};

    // Phase 1: Barrier-synchronized dual-thread stress FIRST so even cold static init of
    // `{slices["env_fn"]}()` races across rank 0 and rank 1 under TSan!
    constexpr int kRounds = {rounds};
    constexpr int kCases = static_cast<int>(Scenario::COUNT);
    std::barrier sync_pt(2);
    std::atomic<bool> stop_flag{{false}};

    auto worker = [&](int rank, RankArena& own, RankArena& peer) {{
        for (int r = 0; r < kRounds; ++r) {{
            sync_pt.arrive_and_wait();
            if (stop_flag.load(std::memory_order_acquire)) break;
            const int idx = (rank == 0) ? (r % kCases) : ((r * 7 + 5) % kCases);
            const auto& row = kCctTable[idx];
            const OutcomeSig got = exec_scenario(rank, own, peer, row.sc, true);
            const OutcomeSig& want = env_on ? row.want_enabled : row.want_disabled;
            if (!sig_equal(got, want)) {{
                report_mismatch(row.name, rank, r, got, want);
                stop_flag.store(true, std::memory_order_release);
            }}
        }}
    }};

    std::thread t0(worker, 0, std::ref(arena0), std::ref(arena1));
    std::thread t1(worker, 1, std::ref(arena1), std::ref(arena0));
    t0.join();
    t1.join();

    // Phase 2: Deterministic single-thread sweep over all 17 Algorithm G CCT rows
    for (const auto& row : kCctTable) {{
        const OutcomeSig got = exec_scenario(0, arena0, arena1, row.sc, false);
        const OutcomeSig& want = env_on ? row.want_enabled : row.want_disabled;
        if (!sig_equal(got, want)) {{
            report_mismatch(row.name, 0, -1, got, want);
        }}
    }}

    if (g_global_failures.load() != 0) {{
        return 1;
    }}
    std::printf("R4_PASS env=%d cct_rows=%d dual_rounds=%d\\n", env_on ? 1 : 0, kCases, kRounds);
    return 0;
}}
"""


def run_live_r4_concurrency(
    seams_src: str,
    sanitizers: Sequence[str] = ("-fsanitize=thread", "-fsanitize=address,undefined"),
    rounds: int = 1000,
    env_modes: Sequence[str] = ("1", "0"),
) -> Tuple[List[Finding], List[str]]:
    slices, ext_findings = _extract_r4_real_slices(seams_src)
    if ext_findings or not slices:
        return ext_findings, []

    cpp_code = build_r4_harness_cpp(slices, rounds=rounds)
    findings: List[Finding] = []
    trace: List[str] = []

    with tempfile.TemporaryDirectory(prefix="r13d_r4_") as td:
        src_p = Path(td) / "r4_live_dual_thread.cpp"
        src_p.write_text(cpp_code, encoding="utf-8")

        for san_idx, san_flag in enumerate(sanitizers):
            bin_p = Path(td) / f"r4_bin_{san_idx}"
            comp = subprocess.run(
                ["g++", "-std=c++20", "-O2", "-pthread", san_flag, str(src_p), "-o", str(bin_p)],
                capture_output=True,
                text=True,
                timeout=90,
            )
            if comp.returncode != 0:
                findings.append(Finding("R4_COMPILE_FAIL", f"{san_flag}: {comp.stderr.strip()[:600]}"))
                continue
            for env_val in env_modes:
                env = dict(os.environ)
                env[ENV_VAR] = env_val
                if "thread" in san_flag:
                    env["TSAN_OPTIONS"] = "halt_on_error=1:second_deadlock_stack=1"
                else:
                    env["ASAN_OPTIONS"] = "detect_leaks=0:halt_on_error=1"
                    env["UBSAN_OPTIONS"] = "print_stacktrace=1:halt_on_error=1"
                run = subprocess.run(
                    [str(bin_p)],
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=60,
                )
                if run.returncode != 0 or f"R4_PASS env={env_val}" not in run.stdout:
                    findings.append(Finding(
                        "R4_LIVE_FAIL",
                        f"{san_flag} {ENV_VAR}={env_val}: rc={run.returncode}\n"
                        f"STDOUT: {run.stdout.strip()[:400]}\nSTDERR: {run.stderr.strip()[:600]}",
                    ))
                else:
                    trace.append(f"{san_flag} {ENV_VAR}={env_val}: {run.stdout.strip()}")
    return findings, trace


# =============================================================================
# Golden Fixture Builders (2 faithful styles patched onto real seams.cpp)
# =============================================================================

def _replace_once(src: str, old: str, new: str, label: str) -> str:
    cnt = src.count(old)
    if cnt != 1:
        raise RuntimeError(f"golden/mutant patch `{label}` expected 1 match, found {cnt}")
    return src.replace(old, new, 1)


def build_golden_style_a(base_seams: str) -> str:
    """Faithful Style A: dedicated HipDeferMulsigGuard + parse/enabled helpers +
    #if defined(__MUSA_BUILD__) isolation in q4_mtp_eh_concat_seam."""
    s = base_seams
    env_anchor = "bool sym_tp2_rocm_par_graph_launch_enabled() noexcept {"
    env_patch = (
        "bool rocm_parse_defer_mulsig_env_value(const char* v) noexcept {\n"
        "    if (!v || !*v) return true;\n"
        "    if (v[0] == '1' && v[1] == '\\0') return true;\n"
        "    if (v[0] == '0' && v[1] == '\\0') return false;\n"
        "    std::fprintf(stderr,\n"
        "                 \"[herd-sym-tp2] FATAL: invalid HERD_ROCM_DEFER_MULSIG='%s' \"\n"
        "                 \"(expected unset, \\\"\\\", '0', or '1')\\n\",\n"
        "                 v);\n"
        "    std::abort();\n"
        "}\n\n"
        "bool rocm_defer_mulsig_enabled() noexcept {\n"
        "    static const bool enabled =\n"
        "        rocm_parse_defer_mulsig_env_value(std::getenv(\"HERD_ROCM_DEFER_MULSIG\"));\n"
        "    return enabled;\n"
        "}\n\n"
        + env_anchor
    )
    s = _replace_once(s, env_anchor, env_patch, "styleA_env")

    guard_anchor = (
        "#if defined(__MUSA_BUILD__)\n"
        "struct DeferMoeCombineGuard {\n"
        "    bool prev_allow;\n"
        "    bool prev_mulsig;\n"
        "    explicit DeferMoeCombineGuard() noexcept\n"
        "        : prev_allow(g_allow_defer_moe_combine), prev_mulsig(g_allow_defer_mulsig) {\n"
        "        g_allow_defer_moe_combine = false;\n"
        "        g_allow_defer_mulsig = true;\n"
        "    }\n"
        "    ~DeferMoeCombineGuard() {\n"
        "        clear_pending_ph128();\n"
        "        flush_pending_eh_concat();\n"
        "        flush_pending_mulsig();\n"
        "        flush_pending_moe_combine();\n"
        "        g_allow_defer_moe_combine = prev_allow;\n"
        "        g_allow_defer_mulsig = prev_mulsig;\n"
        "    }\n"
        "};\n"
        "#endif"
    )
    guard_patch = (
        guard_anchor[:-6]
        + "#elif defined(STRATA_USE_HIP)\n"
        "struct HipDeferMulsigGuard {\n"
        "    bool prev_mulsig;\n"
        "    explicit HipDeferMulsigGuard() noexcept\n"
        "        : prev_mulsig(g_allow_defer_mulsig) {\n"
        "        g_allow_defer_moe_combine = false;\n"
        "        g_allow_defer_mulsig = rocm_defer_mulsig_enabled();\n"
        "    }\n"
        "    ~HipDeferMulsigGuard() {\n"
        "        flush_pending_mulsig();\n"
        "        g_allow_defer_mulsig = prev_mulsig;\n"
        "    }\n"
        "};\n"
        "#endif"
    )
    s = _replace_once(s, guard_anchor, guard_patch, "styleA_guard")

    eh_anchor = (
        "    flush_pending_eh_concat();\n"
        "    if (g_allow_defer_mulsig && n_embd == 2048 && hc >= 1 && rows >= 1 && rows * hc <= 32 &&\n"
        "        e && h && w_enorm && w_hnorm && eh_in && stream) {\n"
        "        g_pending_eh_concat = {e, h, w_enorm, w_hnorm, eh_in, n_embd, hc, rows, eps, stream, true};\n"
        "        return;\n"
        "    }"
    )
    eh_patch = (
        "    flush_pending_eh_concat();\n"
        "#if defined(__MUSA_BUILD__)\n"
        "    if (g_allow_defer_mulsig && n_embd == 2048 && hc >= 1 && rows >= 1 && rows * hc <= 32 &&\n"
        "        e && h && w_enorm && w_hnorm && eh_in && stream) {\n"
        "        g_pending_eh_concat = {e, h, w_enorm, w_hnorm, eh_in, n_embd, hc, rows, eps, stream, true};\n"
        "        return;\n"
        "    }\n"
        "#endif"
    )
    s = _replace_once(s, eh_anchor, eh_patch, "styleA_eh_iso")

    draft_anchor = (
        "            q4->whole_rec_ = q4->recording_;\n"
        "            g_allow_defer_moe_combine = false;\n"
        "            g_moe_xn_cache = {};"
    )
    draft_patch = (
        "            q4->whole_rec_ = q4->recording_;\n"
        "            g_allow_defer_moe_combine = false;\n"
        "#if defined(STRATA_USE_HIP)\n"
        "            HipDeferMulsigGuard mulsig_guard{};\n"
        "#endif\n"
        "            g_moe_xn_cache = {};"
    )
    s = _replace_once(s, draft_anchor, draft_patch, "styleA_draft")

    win_anchor = (
        "                    e->whole_rec_ = true;\n"
        "                    e->moe_left_ = false;\n"
        "                    e->moe_left_scale_ = nullptr;\n"
        "                    g_allow_defer_moe_combine = false;\n"
        "                    for (int il = e->lo_; il < e->hi_; il = e->next_layer(il)) {"
    )
    win_patch = (
        "                    e->whole_rec_ = true;\n"
        "                    e->moe_left_ = false;\n"
        "                    e->moe_left_scale_ = nullptr;\n"
        "                    g_allow_defer_moe_combine = false;\n"
        "#if defined(STRATA_USE_HIP)\n"
        "                    HipDeferMulsigGuard mulsig_guard{};\n"
        "#endif\n"
        "                    for (int il = e->lo_; il < e->hi_; il = e->next_layer(il)) {"
    )
    s = _replace_once(s, win_anchor, win_patch, "styleA_win")
    return s


def build_golden_style_b(base_seams: str) -> str:
    """Faithful Style B: inline lambda getenv + bool-parameterized DeferMulsigGuard +
    dedicated thread_local g_allow_defer_eh_concat."""
    s = base_seams
    env_anchor = "bool sym_tp2_rocm_par_graph_launch_enabled() noexcept {"
    env_patch = (
        "bool rocm_defer_mulsig_env() noexcept {\n"
        "    static const bool on = []() noexcept -> bool {\n"
        "        const char* v = std::getenv(\"HERD_ROCM_DEFER_MULSIG\");\n"
        "        if (!v || v[0] == '\\0' || std::strcmp(v, \"1\") == 0) return true;\n"
        "        if (std::strcmp(v, \"0\") == 0) return false;\n"
        "        std::fprintf(stderr, \"[herd-rocm] invalid HERD_ROCM_DEFER_MULSIG='%s'\\n\", v);\n"
        "        std::abort();\n"
        "    }();\n"
        "    return on;\n"
        "}\n\n"
        + env_anchor
    )
    s = _replace_once(s, env_anchor, env_patch, "styleB_env")

    s = _replace_once(
        s,
        "thread_local PendingEhConcat g_pending_eh_concat{};",
        "thread_local PendingEhConcat g_pending_eh_concat{};\nthread_local bool g_allow_defer_eh_concat = false;",
        "styleB_eh_tls",
    )

    guard_anchor = (
        "#if defined(__MUSA_BUILD__)\n"
        "struct DeferMoeCombineGuard {\n"
        "    bool prev_allow;\n"
        "    bool prev_mulsig;\n"
        "    explicit DeferMoeCombineGuard() noexcept\n"
        "        : prev_allow(g_allow_defer_moe_combine), prev_mulsig(g_allow_defer_mulsig) {\n"
        "        g_allow_defer_moe_combine = false;\n"
        "        g_allow_defer_mulsig = true;\n"
        "    }\n"
        "    ~DeferMoeCombineGuard() {\n"
        "        clear_pending_ph128();\n"
        "        flush_pending_eh_concat();\n"
        "        flush_pending_mulsig();\n"
        "        flush_pending_moe_combine();\n"
        "        g_allow_defer_moe_combine = prev_allow;\n"
        "        g_allow_defer_mulsig = prev_mulsig;\n"
        "    }\n"
        "};\n"
        "#endif"
    )
    guard_patch = (
        "#if defined(__MUSA_BUILD__)\n"
        "struct DeferMoeCombineGuard {\n"
        "    bool prev_allow;\n"
        "    bool prev_mulsig;\n"
        "    bool prev_eh;\n"
        "    explicit DeferMoeCombineGuard() noexcept\n"
        "        : prev_allow(g_allow_defer_moe_combine), prev_mulsig(g_allow_defer_mulsig),\n"
        "          prev_eh(g_allow_defer_eh_concat) {\n"
        "        g_allow_defer_moe_combine = false;\n"
        "        g_allow_defer_mulsig = true;\n"
        "        g_allow_defer_eh_concat = true;\n"
        "    }\n"
        "    ~DeferMoeCombineGuard() {\n"
        "        clear_pending_ph128();\n"
        "        flush_pending_eh_concat();\n"
        "        flush_pending_mulsig();\n"
        "        flush_pending_moe_combine();\n"
        "        g_allow_defer_moe_combine = prev_allow;\n"
        "        g_allow_defer_mulsig = prev_mulsig;\n"
        "        g_allow_defer_eh_concat = prev_eh;\n"
        "    }\n"
        "};\n"
        "#elif defined(STRATA_USE_HIP)\n"
        "struct DeferMulsigGuard {\n"
        "    bool prev_mulsig;\n"
        "    explicit DeferMulsigGuard(bool allow) noexcept\n"
        "        : prev_mulsig(g_allow_defer_mulsig) {\n"
        "        g_allow_defer_mulsig = allow;\n"
        "    }\n"
        "    ~DeferMulsigGuard() {\n"
        "        flush_pending_mulsig();\n"
        "        g_allow_defer_mulsig = prev_mulsig;\n"
        "    }\n"
        "};\n"
        "#endif"
    )
    s = _replace_once(s, guard_anchor, guard_patch, "styleB_guard")

    s = _replace_once(
        s,
        "    if (g_allow_defer_mulsig && n_embd == 2048 && hc >= 1 && rows >= 1 && rows * hc <= 32 &&",
        "    if (g_allow_defer_eh_concat && n_embd == 2048 && hc >= 1 && rows >= 1 && rows * hc <= 32 &&",
        "styleB_eh_gate",
    )

    draft_anchor = (
        "            q4->whole_rec_ = q4->recording_;\n"
        "            g_allow_defer_moe_combine = false;\n"
        "            g_moe_xn_cache = {};"
    )
    s = _replace_once(
        s,
        draft_anchor,
        "            q4->whole_rec_ = q4->recording_;\n"
        "            g_allow_defer_moe_combine = false;\n"
        "#if defined(STRATA_USE_HIP)\n"
        "            DeferMulsigGuard dmg(rocm_defer_mulsig_env());\n"
        "#endif\n"
        "            g_moe_xn_cache = {};",
        "styleB_draft",
    )

    win_anchor = (
        "                    e->whole_rec_ = true;\n"
        "                    e->moe_left_ = false;\n"
        "                    e->moe_left_scale_ = nullptr;\n"
        "                    g_allow_defer_moe_combine = false;\n"
        "                    for (int il = e->lo_; il < e->hi_; il = e->next_layer(il)) {"
    )
    s = _replace_once(
        s,
        win_anchor,
        "                    e->whole_rec_ = true;\n"
        "                    e->moe_left_ = false;\n"
        "                    e->moe_left_scale_ = nullptr;\n"
        "                    g_allow_defer_moe_combine = false;\n"
        "#if defined(STRATA_USE_HIP)\n"
        "                    DeferMulsigGuard dmg(rocm_defer_mulsig_env());\n"
        "#endif\n"
        "                    for (int il = e->lo_; il < e->hi_; il = e->next_layer(il)) {",
        "styleB_win",
    )
    return s


# =============================================================================
# Unit Test Suite (R1..R5)
# =============================================================================

class RocmWaveR13dDeferMulsigHipTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.seams_src = SRC_SEAMS.read_text(encoding="utf-8")
        cls.u4_src = SRC_U4_EXPERTS.read_text(encoding="utf-8")

    def test_01_r1_thread_local_dual_gpu_isolation(self) -> None:
        """{R1}: All deferred mulsig/eh_concat/moe_combine globals are thread_local + destroy resets."""
        findings = audit_r1_thread_local(self.seams_src)
        self.assertEqual(findings, [], f"R1 findings: {findings}")

    def test_02_r2_failclosed_env_herd_rocm_defer_mulsig_live_9coord(self) -> None:
        """{R2}: Live g++ -std=c++20 -O2 9-coordinate subprocess probe for HERD_ROCM_DEFER_MULSIG."""
        findings, trace = run_live_env_probe(self.seams_src)
        self.assertEqual(findings, [], f"R2 findings: {findings}\ntrace: {trace}")
        self.assertEqual(len(trace), len(ENV_CCT_TABLE))

    def test_03_r3_hip_raii_guard_zero_leak_and_4mode_isolation(self) -> None:
        """{R1, R2, R3}: 4-mode preprocessing, RAII guard, make_win/draft wiring, eh_concat isolation & no-rcpf."""
        findings = audit_r3_hip_guard_and_isolation(self.seams_src, self.u4_src)
        self.assertEqual(findings, [], f"R3 findings: {findings}")

    def test_04_r4_live_cpp20_dual_thread_tsan_asan_cct(self) -> None:
        """{R1, R2, R3, R4}: Live C++20 TSan + ASan/UBSan 17-row CCT + 1000-round dual-thread stress."""
        findings, trace = run_live_r4_concurrency(
            self.seams_src,
            sanitizers=("-fsanitize=thread", "-fsanitize=address,undefined"),
            rounds=1000,
            env_modes=("1", "0"),
        )
        self.assertEqual(findings, [], f"R4 findings: {findings}\ntrace: {trace}")
        self.assertEqual(len(trace), 4)

    def test_05_r5_adversarial_14_mutant_kill_matrix(self) -> None:
        """{R1..R5}: 0 false positives on faithful golden styles + 14/14 mutant kills (static + live TSan/env/runtime)."""
        real_r3 = audit_r3_hip_guard_and_isolation(self.seams_src, self.u4_src)
        real_r2, _ = run_live_env_probe(self.seams_src)
        if not real_r3 and not real_r2:
            golden_a = self.seams_src
            golden_styles: List[Tuple[str, str]] = [("REAL_SEAMS_GREEN", golden_a)]
        else:
            golden_a = build_golden_style_a(self.seams_src)
            golden_b = build_golden_style_b(self.seams_src)
            golden_styles = [("GOLDEN_STYLE_A", golden_a), ("GOLDEN_STYLE_B", golden_b)]

        # 1. Verify 0 false positives across faithful golden implementation style(s)
        for label, gsrc in golden_styles:
            f1 = audit_r1_thread_local(gsrc)
            self.assertEqual(f1, [], f"{label} false positive in R1: {f1}")
            f2, t2 = run_live_env_probe(gsrc)
            self.assertEqual(f2, [], f"{label} false positive in R2: {f2} trace={t2}")
            f3 = audit_r3_hip_guard_and_isolation(gsrc, self.u4_src)
            self.assertEqual(f3, [], f"{label} false positive in R3: {f3}")
            f4, t4 = run_live_r4_concurrency(
                gsrc,
                sanitizers=("-fsanitize=thread",),
                rounds=1000 if label != "GOLDEN_STYLE_B" else 300,
                env_modes=("1", "0"),
            )
            self.assertEqual(f4, [], f"{label} false positive in R4(TSan): {f4} trace={t4}")

        # 2. Build 14 single-fault adversarial mutants on golden_a
        hip_ga, _ = preprocess_cpp(golden_a, HOST_MODES["HIP_CXX_HOST"])
        ga_env_fn, _ = extract_env_parser_bundle(hip_ga)
        ga_guards = discover_hip_mulsig_guards(hip_ga, ga_env_fn)
        self.assertTrue(ga_guards, "golden_a must have a HIP guard")
        ga_guard = ga_guards[0]
        win_decl_ga = extract_lambda_decl(hip_ga, "make_win_body") or ""
        for g in ga_guards:
            if re.search(rf"\b{re.escape(g.name)}\b", win_decl_ga):
                ga_guard = g
                break

        def _mut_m01(s: str) -> str:
            s2 = _replace_once(
                s,
                "thread_local PendingMulSigmoid g_pending_mulsig{};",
                "PendingMulSigmoid g_pending_mulsig{};",
                "M01_pending",
            )
            return _replace_once(
                s2,
                "thread_local bool g_allow_defer_mulsig = false;",
                "bool g_allow_defer_mulsig = false;",
                "M01_allow",
            )

        def _mut_m02(s: str) -> str:
            gdef = ga_guard.definition
            gmut = gdef.replace("flush_pending_mulsig();", "/* mutant: leaked pending */", 1)
            return _replace_once(s, gdef, gmut, "M02")

        def _mut_m03(s: str) -> str:
            gdef = ga_guard.definition
            if "g_allow_defer_moe_combine = false;" in gdef:
                gmut = gdef.replace("g_allow_defer_moe_combine = false;", "g_allow_defer_moe_combine = true;", 1)
            else:
                gmut = gdef.replace(
                    "g_allow_defer_mulsig =",
                    "g_allow_defer_moe_combine = true; g_allow_defer_mulsig =",
                    1,
                )
            return _replace_once(s, gdef, gmut, "M03")

        def _mut_m04(s: str) -> str:
            gdef = ga_guard.definition
            gmut = re.sub(
                r"g_allow_defer_mulsig\s*=\s*prev_mulsig\s*;",
                "g_allow_defer_mulsig = false;",
                gdef,
                count=1,
            )
            if gmut == gdef:
                raise RuntimeError("M04 did not modify guard")
            return _replace_once(s, gdef, gmut, "M04")

        def _mut_m05(s: str) -> str:
            env_idx = s.find(f'"{ENV_VAR}"')
            self.assertNotEqual(env_idx, -1)
            lo = max(0, env_idx - 600)
            hi = min(len(s), env_idx + 900)
            win = s[lo:hi]
            if "std::abort();" not in win:
                raise RuntimeError("M05 cannot locate std::abort() near env var")
            mut_win = win.replace("std::abort();", "return true;", 1)
            return s[:lo] + mut_win + s[hi:]

        def _mut_m06(s: str) -> str:
            gdef = ga_guard.definition
            # Handle both `if (env_fn()) { g_allow_defer_mulsig = true; }` and `g_allow_defer_mulsig = env_fn();`
            gmut = re.sub(
                r"if\s*\([^;{}]+\)\s*\{\s*g_allow_defer_mulsig\s*=\s*true\s*;\s*\}",
                "g_allow_defer_mulsig = true;",
                gdef,
                count=1,
            )
            if gmut == gdef:
                gmut = re.sub(
                    r"g_allow_defer_mulsig\s*=\s*(?!true\s*;)[^;]+;",
                    "g_allow_defer_mulsig = true;",
                    gdef,
                    count=1,
                )
            if gmut == gdef:
                raise RuntimeError("M06 did not modify guard")
            return _replace_once(s, gdef, gmut, "M06")

        def _mut_m07(s: str) -> str:
            return _replace_once(s, "&& g_pending_mulsig.stream == e->st_", "&& true", "M07")

        def _mut_m08(s: str) -> str:
            return _replace_once(
                s,
                "(((reinterpret_cast<uintptr_t>(att) | reinterpret_cast<uintptr_t>(qg)) & 15u) == 0u)",
                "true",
                "M08",
            )

        def _mut_m09(s: str) -> str:
            eh_fn = extract_function_def(s, "q4_mtp_eh_concat_seam")
            self.assertIsNotNone(eh_fn)
            unisolated = (
                "void q4_mtp_eh_concat_seam(const float* e, const float* h,\n"
                "                           const float* w_enorm, const float* w_hnorm,\n"
                "                           float* eh_in, int n_embd, int hc, int rows, float eps, void* stream) {\n"
                "#if defined(STRATA_USE_HIP)\n"
                "    if (!imma_repack_active()) {\n"
                "        original_q4_mtp_eh_concat(e, h, w_enorm, w_hnorm, eh_in, n_embd, hc, rows, eps, stream);\n"
                "        return;\n"
                "    }\n"
                "#endif\n"
                "    flush_pending_eh_concat();\n"
                "    if (g_allow_defer_mulsig && n_embd == 2048 && hc >= 1 && rows >= 1 && rows * hc <= 32 &&\n"
                "        e && h && w_enorm && w_hnorm && eh_in && stream) {\n"
                "        g_pending_eh_concat = {e, h, w_enorm, w_hnorm, eh_in, n_embd, hc, rows, eps, stream, true};\n"
                "        return;\n"
                "    }\n"
                "    original_q4_mtp_eh_concat(e, h, w_enorm, w_hnorm, eh_in, n_embd, hc, rows, eps, stream);\n"
                "}"
            )
            return _replace_once(s, eh_fn, unisolated, "M09")

        def _mut_m10(s: str) -> str:
            win_decl = extract_lambda_decl(s, "make_win_body")
            self.assertIsNotNone(win_decl)
            wmut = re.sub(
                rf"\b{re.escape(ga_guard.name)}\s+[A-Za-z_][A-Za-z0-9_]*\s*(?:\{{[^;]*\}}|\([^;]*\))?\s*;",
                "g_allow_defer_mulsig = true;",
                win_decl,
                count=1,
            )
            if wmut == win_decl:
                raise RuntimeError("M10 did not modify make_win_body")
            return _replace_once(s, win_decl, wmut, "M10")

        def _mut_m11(s: str) -> str:
            target = (
                "                if (gm::imma_u4_dense_decode_mulsig(*u4, p.att, p.qg, y, rows, e->st_, w.scale, ds, work_bytes)) {\n"
                "                    return;\n"
                "                }\n"
                "                g_pending_mulsig = p;"
            )
            repl = (
                "                if (gm::imma_u4_dense_decode_mulsig(*u4, p.att, p.qg, y, rows, e->st_, w.scale, ds, work_bytes)) {\n"
                "                    return;\n"
                "                }\n"
                "                /* mutant: dropped restore */"
            )
            return _replace_once(s, target, repl, "M11")

        def _mut_m12(s: str) -> str:
            target = (
                "        flush_pending_mulsig();\n"
                "        g_pending_mulsig = {att, qg, q8, head_dim, n_head, rows, stream, true};"
            )
            repl = (
                "        /* mutant: dropped pre-overwrite flush */\n"
                "        g_pending_mulsig = {att, qg, q8, head_dim, n_head, rows, stream, true};"
            )
            return _replace_once(s, target, repl, "M12")

        def _mut_m13(s: str) -> str:
            target = (
                "        flush_pending_eh_concat();\n"
                "        flush_pending_mulsig();\n"
                "        flush_pending_moe_combine();"
            )
            repl = (
                "        flush_pending_eh_concat();\n"
                "        /* mutant: broke MUSA dtor */\n"
                "        flush_pending_moe_combine();"
            )
            return _replace_once(s, target, repl, "M13")

        def _mut_m14_u4(u4s: str) -> str:
            k2048 = extract_function_def(u4s, "imma_quant_compact_mulsig_2048_kernel")
            self.assertIsNotNone(k2048)
            kmut = re.sub(
                r"auto\s+sig\s*=\s*\[[^\]]*\]\s*\(float\s+v\)\s*(?:->\s*float\s*)?\{[^}]+\};",
                "auto sig = [](float v) -> float { return __builtin_amdgcn_rcpf(1.0f + __expf(-v)); };",
                k2048,
                count=1,
            )
            if kmut == k2048:
                raise RuntimeError("M14 did not modify imma_quant_compact_mulsig_2048_kernel")
            return _replace_once(u4s, k2048, kmut, "M14")

        mutants: Sequence[Tuple[str, str, Callable[[str], str], str, Optional[str]]] = (
            ("M01_DROP_THREAD_LOCAL",           "seams", _mut_m01,    "R1",    "R4_TSAN"),
            ("M02_DROP_DTOR_FLUSH",             "seams", _mut_m02,    "R3",    "R4_ASAN"),
            ("M03_ENABLE_MOE_COMBINE_HIP",      "seams", _mut_m03,    "R3",    "R4_ASAN"),
            ("M04_DTOR_HARDCODE_FALSE",         "seams", _mut_m04,    "R3",    "R4_ASAN"),
            ("M05_RELAX_ENV_FAILCLOSED",        "seams", _mut_m05,    "NONE",  "R2_ENV"),
            ("M06_GUARD_IGNORES_ENV_ZERO",      "seams", _mut_m06,    "R3",    "R4_ENV0"),
            ("M07_DROP_STREAM_EQ_CHECK",        "seams", _mut_m07,    "R3",    "R4_ASAN"),
            ("M08_DROP_16B_ALIGN_CHECK",        "seams", _mut_m08,    "R3",    "R4_ASAN"),
            ("M09_HIP_EH_CONCAT_HIJACKED",      "seams", _mut_m09,    "R3",    "R4_ASAN"),
            ("M10_WIN_BODY_RAW_ASSIGN",         "seams", _mut_m10,    "R3",    None),
            ("M11_LIN_RAW_FAIL_NO_RESTORE",     "seams", _mut_m11,    "R3",    "R4_ASAN"),
            ("M12_SEAM_NO_PRE_OVERWRITE_FLUSH", "seams", _mut_m12,    "R3",    "R4_ASAN"),
            ("M13_MUSA_DMCG_REGRESSION",        "seams", _mut_m13,    "R3",    None),
            ("M14_U4_MULSIG2048_AMDGCN_RCPF",   "u4",    _mut_m14_u4, "R3_U4", None),
        )

        killed = 0
        for mid, kind, mfn, static_gate, live_gate in mutants:
            if kind == "seams":
                msrc = mfn(golden_a)
                self.assertNotEqual(msrc, golden_a, f"{mid}: mutation was a no-op")
                if static_gate == "R1":
                    sf = audit_r1_thread_local(msrc)
                    self.assertTrue(sf, f"{mid}: escaped static R1 audit!")
                elif static_gate == "R3":
                    sf = audit_r3_hip_guard_and_isolation(msrc, self.u4_src)
                    self.assertTrue(sf, f"{mid}: escaped static R3 audit!")

                if live_gate == "R2_ENV":
                    lf, _ = run_live_env_probe(msrc)
                    self.assertTrue(lf, f"{mid}: escaped live R2 9-coord env probe!")
                elif live_gate == "R4_TSAN":
                    lf, _ = run_live_r4_concurrency(
                        msrc, sanitizers=("-fsanitize=thread",), rounds=400, env_modes=("1",),
                    )
                    self.assertTrue(lf, f"{mid}: escaped live R4 TSan dual-thread race detector!")
                elif live_gate == "R4_ASAN":
                    lf, _ = run_live_r4_concurrency(
                        msrc, sanitizers=("-fsanitize=address,undefined",), rounds=10, env_modes=("1",),
                    )
                    self.assertTrue(lf, f"{mid}: escaped live R4 runtime CCT!")
                elif live_gate == "R4_ENV0":
                    lf, _ = run_live_r4_concurrency(
                        msrc, sanitizers=("-fsanitize=address,undefined",), rounds=10, env_modes=("0",),
                    )
                    self.assertTrue(lf, f"{mid}: escaped live R4 HERD_ROCM_DEFER_MULSIG=0 CCT!")
            else:
                mu4 = mfn(self.u4_src)
                self.assertNotEqual(mu4, self.u4_src, f"{mid}: u4 mutation was a no-op")
                sf = audit_r3_hip_guard_and_isolation(golden_a, mu4)
                self.assertTrue(sf, f"{mid}: escaped R3 u4 precision audit!")
            killed += 1

        self.assertEqual(killed, 14)


if __name__ == "__main__":
    unittest.main(verbosity=2)
