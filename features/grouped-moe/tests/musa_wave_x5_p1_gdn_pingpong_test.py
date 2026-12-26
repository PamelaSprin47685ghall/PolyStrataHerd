#!/usr/bin/env python3
"""Adversarial QA Suite (Algorithm G + Constrained Combinatorial Testing) for Wave X5-P1:
0-ULP 2-Bank Zero-Copy GDN/PLE State Ping-Pong (`HERD_MUSA_GDN_PINGPONG=0|1`).

Target production files (read-only audit):
  - features/grouped-moe/src/seams.cpp
  - features/leapquant-v3/src/seams_qwen4.cpp

Ordered Requirements (N = 5, preserving precedence & sequence):
  O1 (Fail-Closed Config + Zero-Coupling Bidirectional C ABI + Non-MUSA Isolation):
      - `HERD_MUSA_GDN_PINGPONG` strict parser in `grouped-moe/src/seams.cpp`:
        unset / "" / "0" -> false; "1" -> true; ANY invalid value ("2", "true", "01",
        "yes", " 1", "1 ", "-1", "false") prints `[herd-musa] invalid HERD_MUSA_GDN_PINGPONG=`
        to stderr and calls `std::abort()` (compiled & subprocess-SIGABRT verified).
      - Zero cross-module `#include` between `grouped-moe` and `leapquant-v3`; all ping-pong
        declarations, exports, TLS guards, and branches strictly guarded under
        `#if defined(__MUSA_BUILD__)` (0 leakage in non-MUSA preprocessed view).
      - Bidirectional weak + `dlsym(RTLD_DEFAULT, ...)` handshake:
          * `grouped-moe/src/seams.cpp` exports
            `extern "C" __attribute__((visibility("default"))) bool herd_imma_rec_state_banks(const void*, float**, float**) noexcept`
            backed by `thread_local` struct + RAII guard validating
            `active && engine != nullptr && engine == ... && cur != nullptr && alt != nullptr`.
          * `leapquant-v3/src/seams_qwen4.cpp` exports
            `extern "C" __attribute__((visibility("default"))) bool herd_leapquant_qwen4_rec_pingpong_ready() noexcept`
            backed by `std::atomic<bool>` flipped to `true` ONLY after `install_qwen4_seams()`
            registers all Qwen4 seams (remains `false` when `HERD_LEAPQUANT=0` or unhooked).
      - `use_pingpong` requires ALL 7 preconditions simultaneously (fail-closed otherwise):
        `gdn_pingpong_env && !use_multi_snap && e0.rec_n_ > 0 && e1->rec_n_ > 0 &&
         Qwen4(e0) && Qwen4(e1) && leapquant_pingpong_ready()`.
  O2 (`seams_qwen4.cpp` `ple_q4` + `gdn` Complete `!e->rows_of_` Coverage & `rows_of_` Isolation):
      - Queries `herd_imma_rec_state_banks` ONLY under `!e->rows_of_`; `e->rows_of_ != nullptr`
        (batch/cohort/V1/V2 verifier) NEVER consumes ping-pong banks.
      - Pointer mapping helper guards `nullptr` (never performs `nullptr - e->state_` UB).
      - `ple_q4()`: under MUSA when `!chain_rows && !graph_verifier && !cohort && !e->rows_of_ &&
        b.ple_hist && overridden`, intercepts instead of delegating to upstream `ple_orig`
        (which hardcodes Bank 0 `B.ple_hist`), executing prepare sync + `lin_pair` +
        `q4_ple_gate_norm` + `q4_ple_conv_res(..., cur_ple_hist, ..., snap_ple_hist, ...)`.
      - `gdn()`: ALL 8 `!e->rows_of_` branches (`gdn_mixed2_conv_r1/r2`, `rN`, `splitv_scaled_rN`,
        `state_only_r1`, `state_only_rN`, `raw_fp16_decode_fused`, `decode_fused`, and bottom
        `conv4_silu` + prefill + `raw_fp16_step` + `step`) redirect `b.past`/`b.s` & `snap`
        with ZERO raw `b.past`/`b.s` or raw `e->snap_at_ + (b.past|b.s - e->state_)` leaks.
  O3 (`seams.cpp` Zero-Regression Anchors + Per-GPU Parity + Graph Key `0x1000` Isolation + Reconcile):
      - `sym_pp_window_stage0` and `sym_pp_window_stage1` keep exact ZERO-POLLUTION signatures
        (protecting `musa_wave_n8` host compile witness).
      - `TikMtpSlot` stores INDEPENDENT per-GPU parity (`parity0` & `parity1`, or `parity[2]`),
        NEVER a single shared `parity` (prevents double-flip across GPU0/GPU1 keep orderings).
      - Zero `cudaMalloc(` inside `musa_sym_pp_bgen_mtp_tiktok`.
      - `parity == 0` preserves original `snap_key` (`0x100 + s`) & `snap_dst = S[idx].snap{0,1}`;
        `parity == 1` sets `snap_key | 0x1000` & `snap_dst = e->state_` (Bank 0 = alt) while
        arming RAII bank guard `(e, S[idx].snap{0,1}, e->state_)`.
      - ALL `sym_pp_window_stage0` (>=5) and `sym_pp_window_stage1` (>=6) call sites wired to
        ping-pong `snap_dst`/`snap_key` and RAII bank guard.
      - `keep_gpu1_main_only`, `keep_gpu0`, `keep_gpu1` flip only their own GPU parity (0 D2D;
        `keep_gpu1` does not populate `defer_state` when `use_pingpong`).
      - Idempotent Bank-0 reconcile runs in `finish_profile()` BEFORE `cudaStreamSynchronize`
        AND in `CleanupGuard::~CleanupGuard()` BEFORE `hold(h1)`/`hold(h0)` (with TLS clear).
      - Existing hard anchors preserved verbatim: `l3b` M12/M13/M14/M15 (including exact 16/20-space
        indent on `keep_gpu1`'s `} else {`), and `m6b` R2.3 `if (!stage0_with_profile([&] { return sym_pp_window_stage0(`.
  O4 (Standalone C++20 `g++ -std=c++20 -O2 -Wall -Wextra -Werror` Real-Source & 0-ULP State-Machine Witnesses):
      - Witness A: Compiles extracted `HERD_MUSA_GDN_PINGPONG` parser + `RecStateBanks` /
        `RecStateBanksGuard` / `herd_imma_rec_state_banks` from real `seams.cpp`, asserting
        full env table (including subprocess `SIGABRT` + stderr message) and RAII/exception/null/wrong-engine invariants.
      - Witness B: Full dual-GPU 2-bank simulator (`past` + `s` + `ple_hist` + adjacent `hn_` canary)
        across `{N=2 default, N=2+gpu0_draft, N=2+split_draft, N=3 ring}` x long mixed
        `{HIT+DRW2, HIT+fallback, MISS(1/2), wlen=1}` streams, proving strict 0-ULP bit equality,
        0 hot-loop D2D copies, `hn_` canary integrity, full `wkey` collision-freedom, 4x4=16
        early/abnormal exit reconciliation matrix + idempotency, plus 2 embedded counterexamples
        (shared-parity double-flip & missing `ple_q4` intercept) proving falsification power.
  O5 (Meta-QA Self-Audit + Clean Upstream):
      - 2 heterogeneous compliant fixtures (Style A standalone helper + Style B inline lambda) => 0 false positives.
      - 12 single-fault scalpel mutants => 100% killed by exact expected rule ID.
      - `third_party/upstream/` remains completely clean.

Algorithm G Coordinate Axes:
  - Axis 1 (Config x Handshake):
      `HERD_MUSA_GDN_PINGPONG in {UNSET, "", "0", "1", "2", "true", "01", "yes", " 1", "1 ", "-1", "false"}`
      x `leapquant_ready in {true, false}` x `model in {Qwen4, non-Qwen4}` x `use_multi_snap in {false, true}`
  - Axis 2 (Recurrent Subsystem x Path):
      `subsystem in {GDN_past, GDN_s, PLE_hist}` x `path in {!rows_of_ (8 GDN + 1 PLE), rows_of_ (cohort/verifier)}`
  - Axis 3 (Graph Key & Parity Space):
      `seq in {1..8}` x `t in {1, 2}` x `parity in {0, 1}` x `use_multi_snap in {false, true}`
  - Axis 4 (Topology x Beat Sequence x Exit Matrix):
      `topo in {N=2 default, N=2+gpu0_draft, N=2+split_draft, N=3 ring}`
      x `event in {HIT+DRW2, HIT+fallback, MISS(1/2), wlen=1}`
      x `exit in {clean_drain, prime_s1_fail, mid_stage0_fail, exception_cleanup}`
      x `(parity0, parity1) in {(0,0), (1,0), (0,1), (1,1)}`
  - Axis 5 (Meta-QA Adversarial Self-Verification):
      `fixture in {compliant_A, compliant_B}` + 12 targeted single-fault mutants.

Run:
  PYTHONDONTWRITEBYTECODE=1 python3 features/grouped-moe/tests/musa_wave_x5_p1_gdn_pingpong_test.py -v
"""

from __future__ import annotations

import os
import re
import signal
import subprocess
import tempfile
import textwrap
import unittest
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[3]
GM_SEAMS = REPO_ROOT / "features" / "grouped-moe" / "src" / "seams.cpp"
LQ_SEAMS = REPO_ROOT / "features" / "leapquant-v3" / "src" / "seams_qwen4.cpp"
UPSTREAM_DIR = REPO_ROOT / "third_party" / "upstream"

MUSA_DEFS: Dict[str, int] = {"__MUSA_BUILD__": 1, "__MUSACC__": 1, "__MUSA_ARCH__": 210}
NON_MUSA_DEFS: Dict[str, int] = {
    "__MUSA_BUILD__": 0,
    "__MUSACC__": 0,
    "__MUSA_ARCH__": 0,
    "__HIPCC__": 1,
    "STRATA_USE_HIP": 0,
}

# Exact hard anchors from existing regression suites (l3b M12-M15 + m6b R2.3)
L3B_M12_ANCHOR = "if (ev) (void)cudaEventDestroy(ev);"
L3B_M13_ANCHOR = "try { e0p->hold(h0); } catch (...) {}"
L3B_M14_ANCHOR = "keep_gpu1(nxt, kept_nxt);\n            keep_gpu0(nxt, kept_nxt);"
L3B_M15_ANCHOR = (
    "} else {\n"
    "                    bgen_check_cuda(cudaMemcpyAsync(e1->state_, snap_src, "
    "size_t(e1->rec_n_) * sizeof(float),"
)


@dataclass(frozen=True)
class Violation:
    rule: str
    msg: str


@dataclass(frozen=True)
class MutantRow:
    case_id: str
    target_file: str  # "gm" or "lq"
    mutate_fn: Callable[[str], str]
    expected_rule: str


# ---------------------------------------------------------------------------
# C++ Comment Stripping, Preprocessor View & Structural Extraction Helpers
# ---------------------------------------------------------------------------

def strip_cpp_comments(src: str) -> str:
    """Strip C/C++ comments while preserving string literals and newlines."""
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
        elif ch == "/" and i + 1 < n and src[i + 1] == "/":
            i += 2
            while i < n and src[i] != "\n":
                i += 1
        elif ch == "/" and i + 1 < n and src[i + 1] == "*":
            i += 2
            while i + 1 < n and not (src[i] == "*" and src[i + 1] == "/"):
                if src[i] == "\n":
                    out.append("\n")
                i += 1
            i += 2
        else:
            out.append(ch)
            i += 1
    return "".join(out)


def _eval_pp_expr(expr: str, defs: Dict[str, int]) -> Optional[bool]:
    """Evaluate common `#if` expressions for known macros; None if unknown macro controls outcome."""
    e = expr.strip()
    if not e:
        return None
    if e == "0":
        return False
    if e == "1":
        return True

    def repl_defined(m: re.Match[str]) -> str:
        name = m.group(1) or m.group(2)
        if name in defs:
            return "1" if defs[name] != 0 else "0"
        return "__UNK__"

    e2 = re.sub(r"\bdefined\s*\(\s*(\w+)\s*\)|\bdefined\s+(\w+)", repl_defined, e)

    def repl_ident(m: re.Match[str]) -> str:
        tok = m.group(0)
        if tok in ("__UNK__",):
            return tok
        if tok in defs:
            return str(defs[tok])
        return "__UNK__"

    e2 = re.sub(r"\b[A-Za-z_]\w*\b", repl_ident, e2)
    if "__UNK__" in e2:
        # Handle short-circuit `0 && __UNK__` / `1 || __UNK__`
        if re.fullmatch(r"\(?0\s*&&.*", e2) or re.search(r"&&\s*0\b", e2):
            return False
        if re.fullmatch(r"\(?1\s*\|\|.*", e2) or re.search(r"\|\|\s*1\b", e2):
            return True
        return None

    py_expr = e2.replace("&&", " and ").replace("||", " or ")
    py_expr = re.sub(r"!(?!=)", " not ", py_expr)
    if not re.fullmatch(r"[0-9\s\(\)<>!=+\-*/&|^a-zA-Z]+", py_expr):
        return None
    try:
        return bool(eval(py_expr, {"__builtins__": {}}, {}))
    except Exception:
        return None


def preprocess_view(src: str, defs: Dict[str, int], keep_unknown: bool = True) -> str:
    """Filter `#if/#ifdef/#ifndef/#elif/#else/#endif` blocks for a macro configuration."""
    # Stack entries: (parent_active, any_taken, current_active, is_unknown)
    stack: List[List[object]] = []
    out_lines: List[str] = []

    for line in src.splitlines(keepends=True):
        s = line.lstrip()
        if s.startswith("#"):
            m_ifdef = re.match(r"#\s*ifdef\s+(\w+)", s)
            m_ifndef = re.match(r"#\s*ifndef\s+(\w+)", s)
            m_if = re.match(r"#\s*if\b(.*)", s)
            m_elif = re.match(r"#\s*elif\b(.*)", s)
            m_else = re.match(r"#\s*else\b", s)
            m_endif = re.match(r"#\s*endif\b", s)

            parent_active = all(bool(frame[2]) for frame in stack)
            if m_ifdef:
                name = m_ifdef.group(1)
                val: Optional[bool] = (defs[name] != 0) if name in defs else None
                if val is None:
                    stack.append([parent_active, False, parent_active and keep_unknown, True])
                else:
                    stack.append([parent_active, val, parent_active and val, False])
                out_lines.append("\n")
                continue
            if m_ifndef:
                name = m_ifndef.group(1)
                val = (defs[name] == 0) if name in defs else None
                if val is None:
                    stack.append([parent_active, False, parent_active and keep_unknown, True])
                else:
                    stack.append([parent_active, val, parent_active and val, False])
                out_lines.append("\n")
                continue
            if m_if:
                cond = strip_cpp_comments(m_if.group(1))
                val = _eval_pp_expr(cond, defs)
                if val is None:
                    stack.append([parent_active, False, parent_active and keep_unknown, True])
                else:
                    stack.append([parent_active, val, parent_active and val, False])
                out_lines.append("\n")
                continue
            if m_elif and stack:
                frame = stack[-1]
                p_act = bool(frame[0])
                taken = bool(frame[1])
                if taken:
                    frame[2] = False
                else:
                    cond = strip_cpp_comments(m_elif.group(1))
                    val = _eval_pp_expr(cond, defs)
                    if val is None:
                        frame[2] = p_act and keep_unknown
                        frame[3] = True
                    else:
                        frame[1] = val
                        frame[2] = p_act and val
                        frame[3] = False
                out_lines.append("\n")
                continue
            if m_else and stack:
                frame = stack[-1]
                p_act = bool(frame[0])
                taken = bool(frame[1])
                unk = bool(frame[3])
                if unk:
                    frame[2] = p_act and keep_unknown
                else:
                    frame[2] = p_act and (not taken)
                    frame[1] = True
                out_lines.append("\n")
                continue
            if m_endif and stack:
                stack.pop()
                out_lines.append("\n")
                continue

        if all(bool(frame[2]) for frame in stack):
            out_lines.append(line)
        else:
            out_lines.append("\n")

    return "".join(out_lines)


def find_matching_delim(src: str, open_idx: int, open_ch: str = "{", close_ch: str = "}") -> int:
    depth = 0
    i = open_idx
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


def extract_function_def(
    code: str, fn_name: str, ret_hint: Optional[str] = None
) -> Optional[Tuple[str, str, str]]:
    """Return `(header, params, body_inner)` for a C++ function definition, skipping calls/decls."""
    prefix = (rf"(?:{ret_hint})\s+" if ret_hint else r"")
    pat = re.compile(rf"{prefix}\b{re.escape(fn_name)}\s*\(")
    for m in pat.finditer(code):
        # Reject member calls or expressions immediately before the function name
        name_pos = code.rfind(fn_name, m.start(), m.end())
        prev_idx = name_pos - 1
        while prev_idx >= 0 and code[prev_idx].isspace():
            prev_idx -= 1
        if prev_idx >= 0 and code[prev_idx] in (".", ">", "(", ",", "=", "!", "&", "|", "?", ":", "+", "-"):
            continue
        # Reject `return fn(...)`
        before_tok = code[max(0, name_pos - 16) : name_pos].strip()
        if re.search(r"\b(?:return|if|while|for|switch|else)\s*$", before_tok):
            continue

        p_open = m.end() - 1
        p_close = find_matching_delim(code, p_open, "(", ")")
        if p_close < 0:
            continue
        # Check qualifiers between `)` and `{`
        rest = code[p_close + 1 :]
        qm = re.match(r"(?:\s*(?:const|noexcept(?:\([^)]*\))?|override|final))*\s*\{", rest)
        if not qm:
            continue
        b_open = p_close + 1 + qm.end() - 1
        b_close = find_matching_delim(code, b_open, "{", "}")
        if b_close < 0:
            continue
        line_start = code.rfind("\n", 0, m.start()) + 1
        header = code[line_start : b_open].strip()
        params = code[p_open + 1 : p_close].strip()
        body = code[b_open + 1 : b_close]
        return header, params, body
    return None


def extract_all_call_args(code: str, fn_name: str) -> List[Tuple[int, List[str]]]:
    """Return `[(match_start, [arg0, arg1, ...])]` for every call `fn_name(...)`."""
    results: List[Tuple[int, List[str]]] = []
    pat = re.compile(rf"\b{re.escape(fn_name)}\s*\(")
    for m in pat.finditer(code):
        p_open = m.end() - 1
        p_close = find_matching_delim(code, p_open, "(", ")")
        if p_close < 0:
            continue
        # Skip function definition headers (`fn(...) {`)
        after = code[p_close + 1 :].lstrip()
        if after.startswith("{") or re.match(r"^(?:const|noexcept)\b[^{;]*\{", after):
            continue
        raw_args = code[p_open + 1 : p_close]
        args: List[str] = []
        cur: List[str] = []
        depth_p = depth_b = depth_k = 0
        i = 0
        n = len(raw_args)
        while i < n:
            ch = raw_args[i]
            if ch in ('"', "'"):
                q = ch
                cur.append(ch)
                i += 1
                while i < n:
                    cur.append(raw_args[i])
                    if raw_args[i] == "\\" and i + 1 < n:
                        cur.append(raw_args[i + 1])
                        i += 2
                        continue
                    if raw_args[i] == q:
                        i += 1
                        break
                    i += 1
                continue
            if ch == "(":
                depth_p += 1
            elif ch == ")":
                depth_p -= 1
            elif ch == "{":
                depth_b += 1
            elif ch == "}":
                depth_b -= 1
            elif ch == "[":
                depth_k += 1
            elif ch == "]":
                depth_k -= 1
            elif ch == "," and depth_p == 0 and depth_b == 0 and depth_k == 0:
                args.append("".join(cur).strip())
                cur = []
                i += 1
                continue
            cur.append(ch)
            i += 1
        tail = "".join(cur).strip()
        if tail or args:
            args.append(tail)
        results.append((m.start(), args))
    return results


def extract_if_block(code: str, cond_regex: str, start: int = 0) -> Optional[Tuple[int, int, str]]:
    """Find `if (<matching cond_regex>) { ... }` and return `(if_start, brace_close, inner)`."""
    pat = re.compile(r"\bif\s*\(")
    for m in pat.finditer(code, start):
        p_open = m.end() - 1
        p_close = find_matching_delim(code, p_open, "(", ")")
        if p_close < 0:
            continue
        cond = code[p_open + 1 : p_close]
        if not re.search(cond_regex, cond, re.S):
            continue
        rest = code[p_close + 1 :]
        bm = re.match(r"\s*\{", rest)
        if not bm:
            continue
        b_open = p_close + 1 + bm.end() - 1
        b_close = find_matching_delim(code, b_open, "{", "}")
        if b_close < 0:
            continue
        return m.start(), b_close, code[b_open + 1 : b_close]
    return None


def extract_struct_body(code: str, struct_name: str) -> Optional[str]:
    m = re.search(rf"\bstruct\s+{re.escape(struct_name)}\s*\{{", code)
    if not m:
        return None
    b_open = m.end() - 1
    b_close = find_matching_delim(code, b_open, "{", "}")
    if b_close < 0:
        return None
    return code[b_open + 1 : b_close]


def extract_lambda_body(code: str, var_name: str) -> Optional[str]:
    m = re.search(rf"\b(?:auto|bool)\s+{re.escape(var_name)}\s*=\s*\[[^\]]*\]", code)
    if not m:
        return None
    idx = m.end()
    while idx < len(code) and code[idx].isspace():
        idx += 1
    if idx < len(code) and code[idx] == "(":
        p_close = find_matching_delim(code, idx, "(", ")")
        if p_close < 0:
            return None
        idx = p_close + 1
    bm = re.match(r"(?:\s*(?:mutable|noexcept|->\s*[^{]+))*\s*\{", code[idx:])
    if not bm:
        return None
    b_open = idx + bm.end() - 1
    b_close = find_matching_delim(code, b_open, "{", "}")
    if b_close < 0:
        return None
    return code[b_open + 1 : b_close]


def extract_env_parser_body(gm_musa: str) -> Optional[str]:
    """Locate the enclosing function or lambda body that reads `HERD_MUSA_GDN_PINGPONG`."""
    m_env = re.search(r'std::getenv\s*\(\s*"HERD_MUSA_GDN_PINGPONG"\s*\)', gm_musa)
    if not m_env:
        return None
    # Walk backwards to find the nearest `{` that opens the enclosing function or lambda
    idx = m_env.start()
    depth = 0
    while idx >= 0:
        ch = gm_musa[idx]
        if ch == "}":
            depth += 1
        elif ch == "{":
            if depth == 0:
                b_close = find_matching_delim(gm_musa, idx, "{", "}")
                if b_close > idx:
                    return gm_musa[idx + 1 : b_close]
                return None
            depth -= 1
        idx -= 1
    return None


# ---------------------------------------------------------------------------
# O1: Config Strict Parsing + Bidirectional Zero-Coupling Handshake + Isolation
# ---------------------------------------------------------------------------

def audit_o1_config_and_handshake(gm_raw: str, lq_raw: str) -> List[Violation]:
    errs: List[Violation] = []
    gm_musa = strip_cpp_comments(preprocess_view(gm_raw, MUSA_DEFS))
    gm_non = strip_cpp_comments(preprocess_view(gm_raw, NON_MUSA_DEFS))
    lq_musa = strip_cpp_comments(preprocess_view(lq_raw, MUSA_DEFS))
    lq_non = strip_cpp_comments(preprocess_view(lq_raw, NON_MUSA_DEFS))

    # 1. Zero cross-module #include
    if re.search(r'#\s*include\s*[<"][^>"]*(?:leapquant|gdn_leap)[^>"]*[>"]', gm_raw):
        errs.append(Violation("O1_CROSS_MODULE_INCLUDE", "`grouped-moe/src/seams.cpp` must not #include leapquant headers"))
    if re.search(r'#\s*include\s*[<"][^>"]*(?:grouped[-_]moe|imma_)[^>"]*[>"]', lq_raw):
        errs.append(Violation("O1_CROSS_MODULE_INCLUDE", "`leapquant-v3/src/seams_qwen4.cpp` must not #include grouped-moe/imma headers"))

    # 2. Non-MUSA isolation (0 leakage of MUSA C ABI / TLS / env / guard outside __MUSA_BUILD__)
    non_musa_forbidden = (
        "HERD_MUSA_GDN_PINGPONG",
        "herd_imma_rec_state_banks",
        "herd_leapquant_qwen4_rec_pingpong_ready",
        "g_rec_state_banks",
        "RecStateBanksGuard",
    )
    for tok in non_musa_forbidden:
        pat = re.compile(rf"\b{re.escape(tok)}\b")
        if pat.search(gm_non):
            errs.append(Violation("O1_NON_MUSA_LEAK", f"`grouped-moe/src/seams.cpp` leaks `{tok}` into non-MUSA build"))
        if pat.search(lq_non):
            errs.append(Violation("O1_NON_MUSA_LEAK", f"`leapquant-v3/src/seams_qwen4.cpp` leaks `{tok}` into non-MUSA build"))

    # 3. Strict HERD_MUSA_GDN_PINGPONG parser
    env_body = extract_env_parser_body(gm_musa)
    if env_body is None:
        errs.append(Violation("O1_ENV_PARSER_MISSING", "`seams.cpp` missing `std::getenv(\"HERD_MUSA_GDN_PINGPONG\")`"))
    else:
        has_0 = bool(re.search(r"'0'|\"0\"", env_body))
        has_1 = bool(re.search(r"'1'|\"1\"", env_body))
        has_nul = bool(re.search(r"'\\0'|std::strcmp|==\s*0|strlen", env_body))
        has_msg = "[herd-musa] invalid HERD_MUSA_GDN_PINGPONG" in env_body
        has_abort = bool(re.search(r"\b(?:std::)?abort\s*\(\s*\)", env_body))
        if not (has_0 and has_1 and has_nul and has_msg and has_abort):
            errs.append(Violation(
                "O1_ENV_NOT_FAIL_CLOSED",
                "`HERD_MUSA_GDN_PINGPONG` parser must strictly accept unset/''/'0'/'1' (checking NUL terminator) "
                "and print `[herd-musa] invalid HERD_MUSA_GDN_PINGPONG` + `std::abort()` on invalid values",
            ))

    # 4. grouped-moe exports `herd_imma_rec_state_banks` + TLS + RAII guard
    banks_def = extract_function_def(gm_musa, "herd_imma_rec_state_banks")
    if banks_def is None:
        errs.append(Violation("O1_BANKS_EXPORT_MISSING", "`seams.cpp` missing `herd_imma_rec_state_banks` export"))
    else:
        hdr, params, body = banks_def
        if 'extern "C"' not in hdr or 'visibility("default")' not in hdr:
            errs.append(Violation("O1_BANKS_EXPORT_MISSING", "`herd_imma_rec_state_banks` must be `extern \"C\" __attribute__((visibility(\"default\")))`"))
        if not re.search(r"const\s+void\s*\*", params) or len(re.findall(r"float\s*\*\*", params)) < 2:
            errs.append(Violation("O1_BANKS_EXPORT_MISSING", "`herd_imma_rec_state_banks` signature must take `(const void*, float**, float**)`"))
        has_active = bool(re.search(r"\bactive\b", body))
        has_eng_cmp = bool(re.search(r"(?:==|!=)\s*[\w.]*engine\b|\b[\w.]*engine\s*(?:==|!=)", body))
        has_cur_alt = bool(re.search(r"\bcur\b", body) and re.search(r"\balt\b", body))
        if not (has_active and has_eng_cmp and has_cur_alt):
            errs.append(Violation(
                "O1_BANKS_GUARD_CONTRACT",
                "`herd_imma_rec_state_banks` must verify active flag, matching non-null engine pointer, and non-null cur/alt pointers",
            ))

    if not re.search(r"\bthread_local\b[^\n;]*\bg_rec_state_banks\b", gm_musa):
        errs.append(Violation("O1_BANKS_GUARD_CONTRACT", "`seams.cpp` missing `thread_local ... g_rec_state_banks`"))
    guard_body = extract_struct_body(gm_musa, "RecStateBanksGuard")
    if guard_body is None or "~RecStateBanksGuard" not in guard_body:
        errs.append(Violation("O1_BANKS_GUARD_CONTRACT", "`seams.cpp` missing RAII `RecStateBanksGuard` with destructor"))
    elif "g_rec_state_banks" not in guard_body:
        errs.append(Violation("O1_BANKS_GUARD_CONTRACT", "`RecStateBanksGuard` must manage and clear `g_rec_state_banks`"))

    # 5. leapquant-v3 exports `herd_leapquant_qwen4_rec_pingpong_ready` backed by atomic set only after install
    ready_def = extract_function_def(lq_musa, "herd_leapquant_qwen4_rec_pingpong_ready")
    if ready_def is None:
        errs.append(Violation("O1_READY_EXPORT_MISSING", "`seams_qwen4.cpp` missing `herd_leapquant_qwen4_rec_pingpong_ready` export"))
    else:
        rhdr, _, rbody = ready_def
        if 'extern "C"' not in rhdr or 'visibility("default")' not in rhdr:
            errs.append(Violation("O1_READY_EXPORT_MISSING", "`herd_leapquant_qwen4_rec_pingpong_ready` must be `extern \"C\" __attribute__((visibility(\"default\")))`"))
        m_atom_load = re.search(r"\b(\w+)\.load\s*\(", rbody)
        if not m_atom_load:
            errs.append(Violation("O1_READY_ATOMIC_INSTALL_ORDER", "`herd_leapquant_qwen4_rec_pingpong_ready` must load a `std::atomic<bool>` readiness flag"))
        else:
            flag_name = m_atom_load.group(1)
            if not re.search(rf"std::atomic\s*<\s*bool\s*>\s+{re.escape(flag_name)}\s*\{{?\s*false", lq_musa):
                errs.append(Violation("O1_READY_ATOMIC_INSTALL_ORDER", f"`{flag_name}` must be default-initialized to `false`"))
            inst_def = extract_function_def(lq_musa, "install_qwen4_seams", ret_hint="int")
            if inst_def is None:
                errs.append(Violation("O1_READY_ATOMIC_INSTALL_ORDER", "`install_qwen4_seams` not found in `seams_qwen4.cpp`"))
            else:
                _, _, ibody = inst_def
                m_early = re.search(r"parse_config_from_env\s*\(\s*\)\.enabled\)\s*return\s+0\s*;", ibody)
                m_loop = re.search(r"for\s*\(\s*const\s+auto\s*&\s*entry\s*:\s*entries\s*\)\s*\{", ibody)
                m_store = re.search(rf"\b{re.escape(flag_name)}\.store\s*\(\s*true\b", ibody)
                if not m_store:
                    errs.append(Violation("O1_READY_ATOMIC_INSTALL_ORDER", f"`install_qwen4_seams` must store `true` into `{flag_name}`"))
                elif m_early and m_store.start() < m_early.end():
                    errs.append(Violation("O1_READY_ATOMIC_INSTALL_ORDER", f"`{flag_name}.store(true)` placed before `HERD_LEAPQUANT` enabled check"))
                elif m_loop:
                    loop_close = find_matching_delim(ibody, m_loop.end() - 1, "{", "}")
                    if loop_close >= 0 and m_store.start() < loop_close:
                        errs.append(Violation("O1_READY_ATOMIC_INSTALL_ORDER", f"`{flag_name}.store(true)` must happen AFTER all Qwen4 seams finish registering"))

    # 6. Bidirectional weak + dlsym(RTLD_DEFAULT, ...) resolution
    gm_has_weak = bool(re.search(r"__attribute__\s*\(\s*\(\s*weak\s*\)\s*\)[^;]*herd_leapquant_qwen4_rec_pingpong_ready|herd_leapquant_qwen4_rec_pingpong_ready[^;]*__attribute__\s*\(\s*\(\s*weak\s*\)\s*\)", gm_musa))
    gm_has_dlsym = bool(re.search(r'dlsym\s*\(\s*RTLD_DEFAULT\s*,\s*"herd_leapquant_qwen4_rec_pingpong_ready"\s*\)', gm_musa))
    if not (gm_has_weak and gm_has_dlsym):
        errs.append(Violation("O1_WEAK_DLSYM_MISSING", "`seams.cpp` must resolve `herd_leapquant_qwen4_rec_pingpong_ready` via weak symbol + `dlsym(RTLD_DEFAULT, ...)` fallback"))

    lq_has_weak = bool(re.search(r"__attribute__\s*\(\s*\(\s*weak\s*\)\s*\)[^;]*herd_imma_rec_state_banks|herd_imma_rec_state_banks[^;]*__attribute__\s*\(\s*\(\s*weak\s*\)\s*\)", lq_musa))
    lq_has_dlsym = bool(re.search(r'dlsym\s*\(\s*RTLD_DEFAULT\s*,\s*"herd_imma_rec_state_banks"\s*\)', lq_musa))
    if not (lq_has_weak and lq_has_dlsym):
        errs.append(Violation("O1_WEAK_DLSYM_MISSING", "`seams_qwen4.cpp` must resolve `herd_imma_rec_state_banks` via weak symbol + `dlsym(RTLD_DEFAULT, ...)` fallback"))

    # 7. `use_pingpong` complete 7-way fail-closed guard inside `musa_sym_pp_bgen_mtp_tiktok`
    tik_def = extract_function_def(gm_musa, "musa_sym_pp_bgen_mtp_tiktok", ret_hint="bool")
    if tik_def is None:
        errs.append(Violation("O1_USE_PINGPONG_GUARD_INCOMPLETE", "`musa_sym_pp_bgen_mtp_tiktok` not found"))
    else:
        _, _, tbody = tik_def
        m_up = re.search(r"\bconst\s+bool\s+use_pingpong\s*=\s*([^;]+);", tbody)
        if not m_up:
            errs.append(Violation("O1_USE_PINGPONG_GUARD_INCOMPLETE", "`musa_sym_pp_bgen_mtp_tiktok` missing `const bool use_pingpong = ...;`"))
        else:
            expr = m_up.group(1)
            # Check all 7 preconditions (allowing either direct expression or pre-bound bools like q4_0 / ready)
            pre_ctx = tbody[: m_up.start()]
            # Collect any local variables bound via dynamic_cast<Qwen4*>(&e0) or dynamic_cast<Qwen4*>(e1)
            q4_0_vars = set(re.findall(
                r"\b(\w+)\s*=\s*dynamic_cast\s*<\s*(?:(?:strata::poly::)?Qwen4)\s*\*\s*>\s*\(\s*&\s*e0\s*\)",
                pre_ctx,
            ))
            q4_1_vars = set(re.findall(
                r"\b(\w+)\s*=\s*dynamic_cast\s*<\s*(?:(?:strata::poly::)?Qwen4)\s*\*\s*>\s*\(\s*e1\s*\)",
                pre_ctx,
            ))
            # Collect all helper functions (brace-balanced) whose body resolves `herd_leapquant_qwen4_rec_pingpong_ready`
            ready_helpers = {"herd_leapquant_qwen4_rec_pingpong_ready"}
            for fm in re.finditer(r"\bbool\s+(\w+)\s*\(\s*\)\s*(?:noexcept\s*)?\{", gm_musa):
                bc = find_matching_delim(gm_musa, fm.end() - 1, "{", "}")
                if bc > fm.end() and "herd_leapquant_qwen4_rec_pingpong_ready" in gm_musa[fm.end() : bc]:
                    ready_helpers.add(fm.group(1))
            ready_vars = set(re.findall(
                r"\b(?:const\s+)?bool\s+(\w+)\s*=\s*[^;]*(?:" + "|".join(re.escape(h) for h in ready_helpers) + r")[^;]*;",
                pre_ctx,
            ))
            has_real_ready = any(re.search(rf"\b{re.escape(tok)}\b", expr) for tok in (ready_helpers | ready_vars))

            checks = [
                ("env", bool(re.search(r"pingpong_env|musa_gdn_pingpong_enabled", expr))),
                ("!use_multi_snap_or_wlen_guard", bool(
                    re.search(r"!\s*use_multi_snap\b", expr)
                    or (re.search(r"!\s*b2_wlen3_ready", expr) and re.search(r"!\s*b2_suffix_mtp_ready", expr))
                    or (re.search(r"reconcile_pingpong_to_bank0", tbody) and re.search(r"wlen\s*<=\s*2", tbody))
                )),
                ("e0.rec_n_ > 0", bool(re.search(r"\be0\.rec_n_\s*>\s*0\b", expr))),
                ("e1->rec_n_ > 0", bool(re.search(r"\be1->rec_n_\s*>\s*0\b", expr))),
                ("Qwen4(e0)", bool(
                    re.search(r"dynamic_cast\s*<\s*(?:(?:strata::poly::)?Qwen4)\s*\*\s*>\s*\(\s*&\s*e0\s*\)", expr)
                    or any(re.search(rf"\b{re.escape(v)}\b", expr) for v in q4_0_vars)
                )),
                ("Qwen4(e1)", bool(
                    re.search(r"dynamic_cast\s*<\s*(?:(?:strata::poly::)?Qwen4)\s*\*\s*>\s*\(\s*e1\s*\)", expr)
                    or any(re.search(rf"\b{re.escape(v)}\b", expr) for v in q4_1_vars)
                )),
                ("leapquant_ready", has_real_ready),
            ]
            missing = [name for name, ok in checks if not ok]
            if missing:
                errs.append(Violation(
                    "O1_USE_PINGPONG_GUARD_INCOMPLETE",
                    f"`use_pingpong` missing fail-closed guard(s): {', '.join(missing)}",
                ))

    return errs


# ---------------------------------------------------------------------------
# O2: `seams_qwen4.cpp` `ple_q4` + `gdn` Complete `!e->rows_of_` Coverage
# ---------------------------------------------------------------------------

def _find_raw_gdn_state_or_snap_leaks(snippet: str) -> List[str]:
    """Detect raw `b.past` / `b.s` or unredirected `e->snap_at_ + (b.past|b.s - e->state_)` arguments."""
    leaks: List[str] = []
    # 1. Unredirected snap expressions referencing `e->snap_at_ + (b.past|b.s - e->state_)`
    for m in re.finditer(r"e->snap_at_\s*\+\s*\(\s*b\.(?:past|s)\s*-\s*e->state_\s*\)", snippet):
        leaks.append(f"raw snap expression `{m.group(0)}`")

    # 2. Raw `b.past` or `b.s` passed directly as call argument (not inside a bank helper call)
    target_callees = (
        "fn",
        "leap_q4_gdn_raw_fp16_state_only_splitv_scaled_rN",
        "leap_q4_gdn_raw_fp16_state_only_r1",
        "leap_q4_gdn_raw_fp16_state_only_rN",
        "leap_q4_gdn_raw_fp16_decode_fused",
        "leap_q4_gdn_decode_fused",
        "conv4_silu",
        "leap_gdn_raw_fp16_to_fp32",
        "leap_gdn_fp32_to_raw_fp16",
        "leap_gdn_materialize",
        "leap_gdn_upgrade_from_fp32",
        "leap_gdn_prefill_with_workspace",
        "leap_gdn_raw_fp16_step",
        "step",
    )
    for callee in target_callees:
        for _, args in extract_all_call_args(snippet, callee):
            for arg in args:
                if re.fullmatch(r"b\.(?:past|s)", arg):
                    leaks.append(f"`{callee}(...)` passes raw `{arg}`")
    return leaks


def audit_o2_leapquant_redirection(lq_raw: str) -> List[Violation]:
    errs: List[Violation] = []
    lq_musa = strip_cpp_comments(preprocess_view(lq_raw, MUSA_DEFS))

    # 1. Check bank query / pointer helper null safety & !e->rows_of_ gating
    m_call = re.search(r"herd_imma_rec_state_banks", lq_musa)
    if not m_call:
        errs.append(Violation("O2_BANK_HELPER_NULL_UNSAFE", "`seams_qwen4.cpp` never queries `herd_imma_rec_state_banks`"))
    else:
        # Find every pointer-mapping helper function that computes `(<param> - e->state_)` and
        # verify EACH ONE guards that exact `<param>` against `nullptr` BEFORE pointer subtraction.
        helper_defs: List[Tuple[str, str, str]] = []
        for fm in re.finditer(r"\bfloat\s*\*\s*(\w+)\s*\(([^)]*)\)\s*(?:const\s*)?(?:noexcept\s*)?\{", lq_musa):
            bc = find_matching_delim(lq_musa, fm.end() - 1, "{", "}")
            if bc <= fm.end():
                continue
            fbody = lq_musa[fm.end() : bc]
            if re.search(r"\b\w+\s*-\s*e->state_", fbody):
                helper_defs.append((fm.group(1), fm.group(2), fbody))
        if not helper_defs:
            errs.append(Violation(
                "O2_BANK_HELPER_NULL_UNSAFE",
                "`seams_qwen4.cpp` missing bank pointer-mapping helper(s) computing `p - e->state_`",
            ))
        for fname, fparams, fbody in helper_defs:
            # Identify the `float* <param>` pointer parameter subtracted from `e->state_`
            sub_m = re.search(r"\b(\w+)\s*-\s*e->state_", fbody)
            if not sub_m:
                continue
            pvar = sub_m.group(1)
            p_guard_re = re.compile(
                rf"if\s*\(\s*(?:!\s*{re.escape(pvar)}\b|{re.escape(pvar)}\s*==\s*nullptr\b)"
                rf"|\b{re.escape(pvar)}\s*\?\s*[^:;]*-\s*e->state_[^:;]*:\s*nullptr"
            )
            gm = p_guard_re.search(fbody)
            if not gm or gm.start() > sub_m.start():
                errs.append(Violation(
                    "O2_BANK_HELPER_NULL_UNSAFE",
                    f"bank pointer helper `{fname}` must guard parameter `{pvar}` against `nullptr` before `{pvar} - e->state_`",
                ))

    # 2. `ple_q4()` non-cohort/verifier ping-pong interception & rows_of_ isolation
    ple_def = extract_function_def(lq_musa, "ple_q4", ret_hint="void")
    if ple_def is None:
        errs.append(Violation("O2_PLE_PINGPONG_INTERCEPT_MISSING", "`ple_q4` not found in `seams_qwen4.cpp`"))
    else:
        _, _, pbody = ple_def
        fast_blk = extract_if_block(pbody, r"!\s*chain_rows\s*&&\s*!\s*graph_verifier\s*&&\s*!\s*cohort")
        if fast_blk is None:
            errs.append(Violation("O2_PLE_PINGPONG_INTERCEPT_MISSING", "`ple_q4` missing `!chain_rows && !graph_verifier && !cohort` block"))
        else:
            _, fast_end, f_inner = fast_blk
            has_bank_check = bool(
                re.search(r"rec_state_banks|pingpong|overridden|banks", f_inner, re.IGNORECASE)
                and re.search(r"!\s*e->rows_of_", f_inner)
                and re.search(r"\bb\.ple_hist\b", f_inner)
            )
            has_gate_norm = "q4_ple_gate_norm" in f_inner
            has_conv_res = "q4_ple_conv_res" in f_inner
            has_lin_pair = "lin_pair" in f_inner
            # Ensure `q4_ple_conv_res` inside the intercepted block does NOT pass raw `b.ple_hist` or raw `e->snap_at_ + (b.ple_hist - e->state_)`
            conv_calls = extract_all_call_args(f_inner, "q4_ple_conv_res")
            raw_ple_leak = False
            for _, args in conv_calls:
                if any(re.fullmatch(r"b\.ple_hist", a) for a in args):
                    raw_ple_leak = True
                if any(re.search(r"e->snap_at_\s*\+\s*\(\s*b\.ple_hist\s*-\s*e->state_\s*\)", a) for a in args):
                    raw_ple_leak = True
            if not (has_bank_check and has_lin_pair and has_gate_norm and has_conv_res) or raw_ple_leak:
                errs.append(Violation(
                    "O2_PLE_PINGPONG_INTERCEPT_MISSING",
                    "`ple_q4` non-cohort block must intercept `!e->rows_of_ && b.ple_hist && overridden` "
                    "and run `lin_pair` + `q4_ple_gate_norm` + `q4_ple_conv_res` with redirected cur/snap `ple_hist`",
                ))
            # After fast_blk is the cohort/verifier (`rows_of_`) region: must NEVER touch ping-pong banks!
            cohort_tail = pbody[fast_end + 1 :]
            if re.search(r"herd_imma_rec_state_banks|resolve_rec_state_banks", cohort_tail):
                errs.append(Violation("O2_GDN_ROWS_OF_CONTAMINATED", "`ple_q4` cohort/verifier (`rows_of_`) path must not query ping-pong banks"))

    # 3. `gdn()` all 8 `!e->rows_of_` branches redirected & `e->rows_of_` isolated
    gdn_def = extract_function_def(lq_musa, "gdn", ret_hint="void")
    if gdn_def is None:
        errs.append(Violation("O2_GDN_RAW_STATE_OR_SNAP_REMAINS", "`gdn` not found in `seams_qwen4.cpp`"))
    else:
        _, _, gbody = gdn_def
        top_blk = extract_if_block(gbody, r"!\s*e->rows_of_\s*&&\s*b\.wqkv_gate\.p")
        rows_blk = extract_if_block(gbody, r"^\s*e->rows_of_\s*$")
        if top_blk is None or rows_blk is None:
            errs.append(Violation("O2_GDN_RAW_STATE_OR_SNAP_REMAINS", "`gdn` missing expected `!e->rows_of_` or `if (e->rows_of_)` structure"))
        else:
            _, top_end, top_inner = top_blk
            rows_start, rows_end, rows_inner = rows_blk
            bottom_tail = gbody[rows_end + 1 :]

            # Verify bank resolution is present in both top `!e->rows_of_` fast path and bottom fallback (or lifted before top_blk gated by `!e->rows_of_`)
            pre_top = gbody[: top_blk[0]]
            has_gdn_bank = bool(
                re.search(r"rec_state_banks|banks", pre_top + top_inner, re.IGNORECASE)
                and re.search(r"rec_state_banks|banks", pre_top + bottom_tail, re.IGNORECASE)
            )
            if not has_gdn_bank:
                errs.append(Violation("O2_GDN_RAW_STATE_OR_SNAP_REMAINS", "`gdn` must resolve ping-pong banks for both fast and generic `!e->rows_of_` paths"))

            # Verify all 7 top fast-path call families still exist and have 0 raw `b.past`/`b.s`/snap leaks
            required_top_markers = (
                "gdn_mixed2_conv_r1",
                "gdn_mixed2_conv_rN",
                "leap_q4_gdn_raw_fp16_state_only_splitv_scaled_rN",
                "leap_q4_gdn_raw_fp16_state_only_r1",
                "leap_q4_gdn_raw_fp16_state_only_rN",
                "leap_q4_gdn_raw_fp16_decode_fused",
                "leap_q4_gdn_decode_fused",
            )
            for mk in required_top_markers:
                if mk not in top_inner:
                    errs.append(Violation("O2_GDN_RAW_STATE_OR_SNAP_REMAINS", f"`gdn` fast path missing expected branch `{mk}`"))
            top_leaks = _find_raw_gdn_state_or_snap_leaks(top_inner)
            for lk in top_leaks:
                errs.append(Violation("O2_GDN_RAW_STATE_OR_SNAP_REMAINS", f"`gdn` fast `!e->rows_of_` leak: {lk}"))

            # Verify bottom generic `!e->rows_of_` path has 0 raw `b.past`/`b.s`/snap leaks
            if "conv4_silu" not in bottom_tail or "leap_gdn_raw_fp16_step" not in bottom_tail:
                errs.append(Violation("O2_GDN_RAW_STATE_OR_SNAP_REMAINS", "`gdn` bottom `!e->rows_of_` fallback missing expected calls"))
            bot_leaks = _find_raw_gdn_state_or_snap_leaks(bottom_tail)
            for lk in bot_leaks:
                errs.append(Violation("O2_GDN_RAW_STATE_OR_SNAP_REMAINS", f"`gdn` bottom `!e->rows_of_` leak: {lk}"))

            # Verify `e->rows_of_` path (between top_end and rows_end) NEVER queries ping-pong banks
            mid_and_rows = gbody[top_end + 1 : rows_end + 1]
            if re.search(r"herd_imma_rec_state_banks|resolve_rec_state_banks", mid_and_rows):
                errs.append(Violation("O2_GDN_ROWS_OF_CONTAMINATED", "`gdn` `e->rows_of_` batch/cohort path must not query ping-pong banks"))

    return errs


# ---------------------------------------------------------------------------
# O3: `seams.cpp` Zero-Regression Anchors + Dual-GPU Parity + Graph Key + Exit
# ---------------------------------------------------------------------------

def audit_o3_seams_tiktok_invariants(gm_raw: str) -> List[Violation]:
    errs: List[Violation] = []
    gm_musa = strip_cpp_comments(preprocess_view(gm_raw, MUSA_DEFS))

    # 1. `sym_pp_window_stage0` and `sym_pp_window_stage1` zero signature/body pollution (n8 witness!)
    s0_def = extract_function_def(gm_musa, "sym_pp_window_stage0", ret_hint="bool")
    s1_def = extract_function_def(gm_musa, "sym_pp_window_stage1", ret_hint="bool")
    if s0_def is None or s1_def is None:
        errs.append(Violation("O3_STAGE01_SIGNATURE_POLLUTED", "`sym_pp_window_stage0` or `sym_pp_window_stage1` missing"))
    else:
        s0_params = [p.strip() for p in s0_def[1].split(",") if p.strip()]
        s1_params = [p.strip() for p in s1_def[1].split(",") if p.strip()]
        if len(s0_params) != 10 or re.search(r"pingpong|parity|rec_state_banks", s0_def[1] + s0_def[2], re.IGNORECASE):
            errs.append(Violation(
                "O3_STAGE01_SIGNATURE_POLLUTED",
                f"`sym_pp_window_stage0` must remain 10 params (no pingpong pollution; got {len(s0_params)} params)",
            ))
        if len(s1_params) != 12 or re.search(r"pingpong|parity|rec_state_banks", s1_def[1] + s1_def[2], re.IGNORECASE):
            errs.append(Violation(
                "O3_STAGE01_SIGNATURE_POLLUTED",
                f"`sym_pp_window_stage1` must remain 12 params (no pingpong pollution; got {len(s1_params)} params)",
            ))

    tik_def = extract_function_def(gm_musa, "musa_sym_pp_bgen_mtp_tiktok", ret_hint="bool")
    if tik_def is None:
        errs.append(Violation("O3_STAGE_CALL_NOT_PINGPONG_WIRED", "`musa_sym_pp_bgen_mtp_tiktok` not found"))
        return errs
    _, _, tbody = tik_def

    # 2. Zero `cudaMalloc(` inside `musa_sym_pp_bgen_mtp_tiktok`
    if re.search(r"\bcudaMalloc\s*\(", tbody):
        errs.append(Violation("O3_CUDA_MALLOC_FORBIDDEN", "`musa_sym_pp_bgen_mtp_tiktok` must not call `cudaMalloc(`"))

    # 3. `TikMtpSlot` independent per-GPU parity (`parity0` & `parity1` or `parity[2]`), never single scalar
    slot_body = extract_struct_body(tbody, "TikMtpSlot")
    if slot_body is None:
        errs.append(Violation("O3_SINGLE_SHARED_PARITY", "`TikMtpSlot` struct missing"))
    else:
        has_pair = bool(re.search(r"\bparity0\b", slot_body) and re.search(r"\bparity1\b", slot_body))
        has_arr2 = bool(re.search(r"\bparity\s*\[\s*2\s*\]", slot_body))
        if not (has_pair or has_arr2):
            errs.append(Violation(
                "O3_SINGLE_SHARED_PARITY",
                "`TikMtpSlot` must store independent per-GPU parity (`parity0` & `parity1`, or `parity[2]`), never a single shared scalar",
            ))

    # 4. Graph key `0x1000` bitmask + Bank 0 `state_` as `snap_dst` when `parity == 1`
    has_0x1000 = bool(re.search(r"\|\s*0x1000u?\b|0x1000u?\s*\|", tbody))
    has_state_alt = bool(re.search(r"\be0\.state_\b", tbody) and re.search(r"\be1->state_\b", tbody))
    if not (has_0x1000 and has_state_alt):
        errs.append(Violation(
            "O3_GRAPH_KEY_0X1000_MISSING",
            "`musa_sym_pp_bgen_mtp_tiktok` must OR `0x1000` into `snap_key` and pass `e0.state_`/`e1->state_` as `snap_dst` when parity == 1",
        ))

    # 5. ALL `sym_pp_window_stage0` (>=5) and `sym_pp_window_stage1` (>=6) calls wired to ping-pong
    s0_calls = extract_all_call_args(tbody, "sym_pp_window_stage0")
    s1_calls = extract_all_call_args(tbody, "sym_pp_window_stage1")
    if len(s0_calls) < 5:
        errs.append(Violation("O3_STAGE_CALL_NOT_PINGPONG_WIRED", f"expected >=5 `sym_pp_window_stage0` calls, found {len(s0_calls)}"))
    if len(s1_calls) < 6:
        errs.append(Violation("O3_STAGE_CALL_NOT_PINGPONG_WIRED", f"expected >=6 `sym_pp_window_stage1` calls, found {len(s1_calls)}"))

    for pos, args in s0_calls:
        if len(args) < 8:
            errs.append(Violation("O3_STAGE_CALL_NOT_PINGPONG_WIRED", "`sym_pp_window_stage0` call missing snap_dst/snap_key args"))
            continue
        snap_arg, key_arg = args[6], args[7]
        if re.fullmatch(r"S\s*\[[^\]]+\]\.snap0", snap_arg) or re.fullmatch(r"S\s*\[[^\]]+\]\.snap_key", key_arg):
            errs.append(Violation(
                "O3_STAGE_CALL_NOT_PINGPONG_WIRED",
                f"`sym_pp_window_stage0` still hardcodes static `{snap_arg}, {key_arg}` instead of parity-aware ping-pong values",
            ))
        # Check RAII bank guard is armed in the local window around this stage0 call
        win_before = tbody[max(0, pos - 900) : pos]
        if not re.search(r"RecStateBanksGuard|arm_pp0|pp0_guard|pp0\b", win_before):
            errs.append(Violation("O3_STAGE_CALL_NOT_PINGPONG_WIRED", "`sym_pp_window_stage0` call site missing nearby RAII bank guard"))

    st1_prof_body = extract_lambda_body(tbody, "stage1_with_profile") or ""
    st1_guard_central = bool(re.search(r"RecStateBanksGuard|arm_pp1|pp1_guard|pp1\b", st1_prof_body))
    for pos, args in s1_calls:
        if len(args) < 8:
            errs.append(Violation("O3_STAGE_CALL_NOT_PINGPONG_WIRED", "`sym_pp_window_stage1` call missing snap_dst/snap_key args"))
            continue
        snap_arg, key_arg = args[6], args[7]
        if re.fullmatch(r"S\s*\[[^\]]+\]\.snap1", snap_arg) or re.fullmatch(r"S\s*\[[^\]]+\]\.snap_key", key_arg):
            errs.append(Violation(
                "O3_STAGE_CALL_NOT_PINGPONG_WIRED",
                f"`sym_pp_window_stage1` still hardcodes static `{snap_arg}, {key_arg}` instead of parity-aware ping-pong values",
            ))
        if not st1_guard_central:
            win_before = tbody[max(0, pos - 350) : pos]
            if not re.search(r"RecStateBanksGuard|arm_pp1|pp1_guard|pp1\b", win_before):
                errs.append(Violation("O3_STAGE_CALL_NOT_PINGPONG_WIRED", "`sym_pp_window_stage1` call site missing RAII bank guard"))

    # 6. `keep_gpu1_main_only`, `keep_gpu0`, `keep_gpu1` independent parity flips & zero D2D
    keep_checks = [
        ("keep_gpu1_main_only", r"parity1|parity\s*\[\s*1\s*\]", r"parity0|parity\s*\[\s*0\s*\]"),
        ("keep_gpu0", r"parity0|parity\s*\[\s*0\s*\]", r"parity1|parity\s*\[\s*1\s*\]"),
        ("keep_gpu1", r"parity1|parity\s*\[\s*1\s*\]", r"parity0|parity\s*\[\s*0\s*\]"),
    ]
    for kname, own_pat, other_pat in keep_checks:
        kbody = extract_lambda_body(tbody, kname)
        if kbody is None:
            errs.append(Violation("O3_KEEP_FLIP_OR_DEFER_BROKEN", f"`{kname}` lambda not found"))
            continue
        has_pp = "use_pingpong" in kbody
        has_own_flip = bool(re.search(rf"(?:{own_pat})\s*\^=\s*1u?|(?:{own_pat})\s*=\s*!?\s*(?:1u?\s*-\s*)?(?:{own_pat})", kbody))
        touches_other = bool(re.search(other_pat, kbody))
        if not (has_pp and has_own_flip) or touches_other:
            errs.append(Violation(
                "O3_KEEP_FLIP_OR_DEFER_BROKEN",
                f"`{kname}` must flip only its own GPU parity under `use_pingpong` without touching the peer GPU parity",
            ))
        if kname == "keep_gpu1":
            # Ensure `if (use_pingpong)` precedes `else if (defer_state)` so defer_state stays empty under ping-pong
            m_pp = re.search(r"\bif\s*\(\s*use_pingpong(?:\s*&&[^)]+)?\s*\)", kbody)
            m_df = re.search(r"\belse\s+if\s*\(\s*defer_state\s*\)", kbody)
            if not (m_pp and m_df and m_pp.start() < m_df.start()):
                errs.append(Violation(
                    "O3_KEEP_FLIP_OR_DEFER_BROKEN",
                    "`keep_gpu1` must flatten `if (use_pingpong) { ... } else if (defer_state) { ... } else { ... }` "
                    "so `defer_state` is skipped under ping-pong and M15 indent is preserved",
                ))

    # 7. `finish_profile()` Bank-0 reconcile before `cudaStreamSynchronize`
    fp_body = extract_lambda_body(tbody, "finish_profile")
    if fp_body is None:
        errs.append(Violation("O3_FINISH_PROFILE_RECONCILE_MISSING", "`finish_profile` lambda not found"))
    else:
        m_sync = re.search(r"\bcudaStreamSynchronize\s*\(", fp_body)
        m_rec = re.search(r"reconcile|pingpong_to_bank0|parity0|parity1|parity\s*\[\s*[01]\s*\]", fp_body, re.IGNORECASE)
        if not m_rec or (m_sync and m_rec.start() > m_sync.start()):
            errs.append(Violation(
                "O3_FINISH_PROFILE_RECONCILE_MISSING",
                "`finish_profile` must reconcile ping-pong Bank 1 -> Bank 0 BEFORE `cudaStreamSynchronize`",
            ))

    # 8. `CleanupGuard::~CleanupGuard()` fallback Bank-0 reconcile + TLS clear before `hold(h1)`/`hold(h0)`
    cg_body = extract_struct_body(tbody, "CleanupGuard")
    if cg_body is None:
        errs.append(Violation("O3_CLEANUP_GUARD_RECONCILE_MISSING", "`CleanupGuard` struct missing"))
    else:
        m_dtor = re.search(r"~CleanupGuard\s*\(\s*\)\s*\{", cg_body)
        if not m_dtor:
            errs.append(Violation("O3_CLEANUP_GUARD_RECONCILE_MISSING", "`~CleanupGuard()` destructor missing"))
        else:
            d_close = find_matching_delim(cg_body, m_dtor.end() - 1, "{", "}")
            dtor_body = cg_body[m_dtor.end() : d_close] if d_close > m_dtor.end() else ""
            m_hold1 = re.search(r"e1p->hold\s*\(\s*h1\s*\)", dtor_body)
            has_tls_clear = bool(re.search(r"g_rec_state_banks\s*=\s*\{\s*\}|clear_rec_state_banks", dtor_body))
            has_bank_rec = bool(re.search(r"parity0|parity1|parity\s*\[\s*[01]\s*\]|reconcile|cudaMemcpyAsync", dtor_body))
            if not (has_tls_clear and has_bank_rec):
                errs.append(Violation(
                    "O3_CLEANUP_GUARD_RECONCILE_MISSING",
                    "`~CleanupGuard()` must perform fallback Bank-0 reconcile and clear `g_rec_state_banks`",
                ))
            elif m_hold1:
                m_first_rec = re.search(r"parity0|parity1|parity\s*\[\s*[01]\s*\]|reconcile|cudaMemcpyAsync", dtor_body)
                if m_first_rec and m_first_rec.start() > m_hold1.start():
                    errs.append(Violation(
                        "O3_CLEANUP_GUARD_RECONCILE_MISSING",
                        "`~CleanupGuard()` fallback Bank-0 reconcile must execute BEFORE `e1p->hold(h1)`",
                    ))

    # 9. Existing regression hard anchors (`l3b` M12-M15 verbatim + `m6b` R2.3 regex)
    raw_tik_def = extract_function_def(gm_raw, "musa_sym_pp_bgen_mtp_tiktok", ret_hint="bool")
    raw_tbody = raw_tik_def[2] if raw_tik_def else gm_raw
    if L3B_M15_ANCHOR not in raw_tbody:
        errs.append(Violation(
            "O3_L3B_M15_ANCHOR_BROKEN",
            "`keep_gpu1` broke `musa_wave_l3b` M15 verbatim literal anchor (exact 16/20-space indent required)",
        ))
    for tag, anchor in (("M12", L3B_M12_ANCHOR), ("M13", L3B_M13_ANCHOR), ("M14", L3B_M14_ANCHOR)):
        if anchor not in raw_tbody:
            errs.append(Violation(
                "O3_L3B_M12_M15_OR_M6B_ANCHOR_BROKEN",
                f"`musa_sym_pp_bgen_mtp_tiktok` broke `musa_wave_l3b` {tag} literal anchor: `{anchor}`",
            ))
    if not re.search(
        r"if\s*\(\s*!\s*stage0_with_profile\s*\(\s*\[&\]\s*\{\s*return\s+sym_pp_window_stage0\s*\(",
        tbody,
    ):
        errs.append(Violation(
            "O3_L3B_M12_M15_OR_M6B_ANCHOR_BROKEN",
            "`musa_sym_pp_bgen_mtp_tiktok` broke `musa_wave_m6b` R2.3 regex `if (!stage0_with_profile([&] { return sym_pp_window_stage0(`",
        ))
    st0_prof_hdr = re.search(r"auto\s+stage0_with_profile\s*=\s*\[&\]\s*\(([^)]*)\)", tbody)
    if not st0_prof_hdr or "," in st0_prof_hdr.group(1):
        errs.append(Violation(
            "O3_L3B_M12_M15_OR_M6B_ANCHOR_BROKEN",
            "`stage0_with_profile` must preserve its 1-parameter signature",
        ))

    return errs


def audit_all(gm_raw: str, lq_raw: str) -> List[Violation]:
    return (
        audit_o1_config_and_handshake(gm_raw, lq_raw)
        + audit_o2_leapquant_redirection(lq_raw)
        + audit_o3_seams_tiktok_invariants(gm_raw)
    )


# ---------------------------------------------------------------------------
# O4: Standalone C++20 Compilation & Execution Witnesses (`g++ -Werror`)
# ---------------------------------------------------------------------------

def _compile_cpp20(src: str, out_bin: Path) -> None:
    src_path = out_bin.with_suffix(".cpp")
    src_path.write_text(src, encoding="utf-8")
    proc = subprocess.run(
        ["g++", "-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror", str(src_path), "-o", str(out_bin)],
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        raise AssertionError(
            f"C++20 witness failed to compile (rc={proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )


def _extract_banks_abi_cpp(gm_musa: str) -> Optional[str]:
    """Extract real `RecStateBanks`, `g_rec_state_banks`, `RecStateBanksGuard`, and `herd_imma_rec_state_banks`."""
    rs_body = extract_struct_body(gm_musa, "RecStateBanks")
    rg_body = extract_struct_body(gm_musa, "RecStateBanksGuard")
    fn_def = extract_function_def(gm_musa, "herd_imma_rec_state_banks")
    if rs_body is None or rg_body is None or fn_def is None:
        return None
    m_tls = re.search(r"thread_local\s+RecStateBanks\s+g_rec_state_banks[^;]*;", gm_musa)
    if not m_tls:
        return None
    clear_helper = ""
    ch_def = extract_function_def(gm_musa, "clear_rec_state_banks")
    if ch_def is not None:
        clear_helper = f"{ch_def[0]} {{\n{ch_def[2]}\n}}\n"
    return (
        f"struct RecStateBanks {{\n{rs_body}\n}};\n"
        f"{m_tls.group(0)}\n"
        f"{clear_helper}"
        f"struct RecStateBanksGuard {{\n{rg_body}\n}};\n"
        f"{fn_def[0]} {{\n{fn_def[2]}\n}}\n"
    )


def _extract_env_parser_cpp(gm_musa: str) -> Optional[str]:
    """Extract the real `HERD_MUSA_GDN_PINGPONG` parsing logic into a fresh non-caching C++ function."""
    body = extract_env_parser_body(gm_musa)
    if body is None:
        return None
    # Strip any inner `static const bool ... = []...` wrapper if the outer function cached via a lambda
    if re.search(r"\bstatic\s+const\s+bool\b", body):
        m_env = re.search(r'std::getenv\s*\(\s*"HERD_MUSA_GDN_PINGPONG"\s*\)', body)
        if m_env:
            idx = m_env.start()
            depth = 0
            while idx >= 0:
                if body[idx] == "}":
                    depth += 1
                elif body[idx] == "{":
                    if depth == 0:
                        bc = find_matching_delim(body, idx, "{", "}")
                        if bc > idx:
                            body = body[idx + 1 : bc]
                        break
                    depth -= 1
                idx -= 1
    return f"static bool parse_gdn_pingpong_env_real() {{\n{body}\n}}\n"


# Standalone C++20 Dual-GPU 2-Bank GDN(past+s) + PLE(ple_hist) + hn_ Canary 0-ULP Simulator
STATE_MACHINE_CPP = r"""
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <stdexcept>
#include <unordered_set>
#include <vector>

namespace {

// Layout per sequence: [ple_hist(16) | gdn_past(16) | gdn_s(32)] = 64 floats (rec_n_ = 64),
// immediately followed by HN_CANARY[16] in Bank 0 (mimicking `hn_ = state_ + rec_n_`),
// and guarded by sentinel words around Bank 1 (`step_snap_[s]`).
constexpr int kPleN = 16;
constexpr int kPastN = 16;
constexpr int kStateN = 32;
constexpr int kRecN = kPleN + kPastN + kStateN; // 64
constexpr int kHnN = 16;
constexpr int kGuardN = 8;
constexpr uint32_t kHnMagic = 0x5A3C91E7u;
constexpr uint32_t kGuardMagic = 0xC0FFEE42u;

static inline float u32_to_f(uint32_t u) {
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

static inline uint32_t f_to_u32(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    return u;
}

struct BankTLS {
    const void* engine = nullptr;
    float* cur = nullptr;
    float* alt = nullptr;
    bool active = false;
};

static thread_local BankTLS g_tls{};

static bool query_banks(const void* engine, float** out_cur, float** out_alt) noexcept {
    if (!g_tls.active || !engine || engine != g_tls.engine || !g_tls.cur || !g_tls.alt) return false;
    if (out_cur) *out_cur = g_tls.cur;
    if (out_alt) *out_alt = g_tls.alt;
    return true;
}

struct BankGuard {
    BankTLS prev{};
    bool armed = false;
    BankGuard() = default;
    BankGuard(const void* engine, float* cur, float* alt) noexcept {
        if (engine && cur && alt) {
            prev = g_tls;
            g_tls = {engine, cur, alt, true};
            armed = true;
        }
    }
    ~BankGuard() noexcept {
        if (armed) g_tls = prev;
    }
    BankGuard(const BankGuard&) = delete;
    BankGuard& operator=(const BankGuard&) = delete;
};

// Non-commutative, nonlinear single-token step for PLE + GDN(past, s)
static void apply_token_step(int gpu_id, int32_t tok, int64_t pos, float* rec_cur) {
    const float tf = float((tok * 37 + int(pos) * 13 + gpu_id * 97) % 251) * 0.01f - 1.25f;
    // 1. PLE ring/conv history update (offset [0, kPleN))
    float* ple = rec_cur;
    float prev_ple = ple[kPleN - 1];
    for (int i = kPleN - 1; i > 0; --i) {
        ple[i] = ple[i - 1] * 0.9375f + 0.0625f * std::sin(tf + float(i) * 0.17f);
    }
    ple[0] = prev_ple * 0.5f + tf * 0.75f + 0.125f;

    // 2. GDN conv4 past shift register (offset [kPleN, kPleN + kPastN))
    float* past = rec_cur + kPleN;
    for (int i = kPastN - 1; i > 0; --i) {
        past[i] = past[i - 1];
    }
    past[0] = tf * 1.125f - ple[3] * 0.25f;

    // 3. GDN recurrent state matrix s (offset [kPleN + kPastN, kRecN))
    float* s = rec_cur + kPleN + kPastN;
    const float decay = 0.875f + 0.05f * std::cos(tf);
    const float drive = past[0] * 0.3f + past[3] * 0.2f + ple[0] * 0.1f;
    for (int i = 0; i < kStateN; ++i) {
        const float k = std::sin(tf + float(i) * 0.29f);
        const float v = std::cos(tf * 0.7f - float(i) * 0.19f);
        s[i] = s[i] * decay + (v - s[i] * k) * (0.125f * (1.0f + 0.1f * drive));
    }
}

struct SimEngine {
    int gpu_id = 0;
    int n_seqs = 0;
    int bound = 0;
    int64_t pos = 0;
    std::vector<std::vector<float>> bank0_buf; // [kGuardN | kRecN | kHnN | kGuardN]
    std::vector<std::vector<float>> bank1_buf; // [kGuardN | kRecN | kGuardN]
    std::vector<int64_t> seq_pos;
    uint64_t d2d_copies = 0;

    void init(int gid, int nseq, uint32_t seed) {
        gpu_id = gid;
        n_seqs = nseq;
        bound = 0;
        pos = 0;
        d2d_copies = 0;
        bank0_buf.assign(size_t(nseq), std::vector<float>(kGuardN + kRecN + kHnN + kGuardN, 0.0f));
        bank1_buf.assign(size_t(nseq), std::vector<float>(kGuardN + kRecN + kGuardN, 0.0f));
        seq_pos.assign(size_t(nseq), 0);
        for (int s = 0; s < nseq; ++s) {
            for (int i = 0; i < kGuardN; ++i) {
                bank0_buf[size_t(s)][size_t(i)] = u32_to_f(kGuardMagic ^ uint32_t(s * 17 + i));
                bank0_buf[size_t(s)][size_t(kGuardN + kRecN + kHnN + i)] = u32_to_f(kGuardMagic ^ uint32_t(s * 31 + i));
                bank1_buf[size_t(s)][size_t(i)] = u32_to_f(kGuardMagic ^ uint32_t(s * 43 + i));
                bank1_buf[size_t(s)][size_t(kGuardN + kRecN + i)] = u32_to_f(kGuardMagic ^ uint32_t(s * 59 + i));
            }
            for (int i = 0; i < kHnN; ++i) {
                bank0_buf[size_t(s)][size_t(kGuardN + kRecN + i)] = u32_to_f(kHnMagic ^ uint32_t((gid << 16) | (s << 8) | i));
            }
            float* b0 = state_bank0(s);
            for (int i = 0; i < kRecN; ++i) {
                b0[i] = float(((int(seed) + gid * 101 + s * 53 + i * 19) % 199) - 99) * 0.015625f;
            }
            // Poison bank1 initially to catch any accidental read before snapshot write!
            float* b1 = state_bank1(s);
            for (int i = 0; i < kRecN; ++i) {
                b1[i] = u32_to_f(0xDEADBEEFu);
            }
        }
    }

    float* state_bank0(int s) noexcept { return bank0_buf[size_t(s)].data() + kGuardN; }
    float* state_bank1(int s) noexcept { return bank1_buf[size_t(s)].data() + kGuardN; }
    float* cur_bound_bank0() noexcept { return state_bank0(bound); }

    void hold(int s) noexcept {
        seq_pos[size_t(bound)] = pos;
        bound = s;
        pos = seq_pos[size_t(s)];
    }

    void check_canaries() const {
        for (int s = 0; s < n_seqs; ++s) {
            for (int i = 0; i < kGuardN; ++i) {
                if (f_to_u32(bank0_buf[size_t(s)][size_t(i)]) != (kGuardMagic ^ uint32_t(s * 17 + i)))
                    throw std::runtime_error("bank0 leading guard corrupted");
                if (f_to_u32(bank0_buf[size_t(s)][size_t(kGuardN + kRecN + kHnN + i)]) != (kGuardMagic ^ uint32_t(s * 31 + i)))
                    throw std::runtime_error("bank0 trailing guard corrupted");
                if (f_to_u32(bank1_buf[size_t(s)][size_t(i)]) != (kGuardMagic ^ uint32_t(s * 43 + i)))
                    throw std::runtime_error("bank1 leading guard corrupted");
                if (f_to_u32(bank1_buf[size_t(s)][size_t(kGuardN + kRecN + i)]) != (kGuardMagic ^ uint32_t(s * 59 + i)))
                    throw std::runtime_error("bank1 trailing guard corrupted");
            }
            for (int i = 0; i < kHnN; ++i) {
                const uint32_t exp = kHnMagic ^ uint32_t((gpu_id << 16) | (s << 8) | i);
                if (f_to_u32(bank0_buf[size_t(s)][size_t(kGuardN + kRecN + i)]) != exp)
                    throw std::runtime_error("hn_ canary adjacent to rec_n_ corrupted");
            }
        }
    }

    // Simulates forward window (t in {1,2}) consuming `query_banks(this, ...)`.
    // Mirrors exact GDN+PLE kernel contract:
    //   - read/write `cur_base`
    //   - if t==2 (snap_bits==1u), save post-row-0 snapshot into `alt_base` (snap_dst)
    //   - if bug_skip_ple_redirect is true, PLE reads/writes bank0 instead of cur_base (fault injection).
    void run_window(const int32_t* toks, int t, float* snap_dst, bool bug_skip_ple_redirect = false) {
        float* cur_base = cur_bound_bank0();
        float* alt_base = snap_dst;
        float* ov_cur = nullptr;
        float* ov_alt = nullptr;
        const bool overridden = query_banks(this, &ov_cur, &ov_alt);
        if (overridden) {
            cur_base = ov_cur;
            alt_base = ov_alt;
        }
        const unsigned snap_bits = (t > 1) ? 1u : 0u;
        for (int r = 0; r < t; ++r) {
            if (!bug_skip_ple_redirect) {
                apply_token_step(gpu_id, toks[r], pos + r, cur_base);
                if (snap_bits && r == 0 && alt_base) {
                    std::memcpy(alt_base, cur_base, size_t(kRecN) * sizeof(float));
                }
            } else {
                // Faulty implementation: PLE stays on bank0 while GDN uses cur_base
                std::array<float, kRecN> tmp{};
                std::memcpy(tmp.data(), cur_base, size_t(kRecN) * sizeof(float));
                std::memcpy(tmp.data(), cur_bound_bank0(), size_t(kPleN) * sizeof(float));
                apply_token_step(gpu_id, toks[r], pos + r, tmp.data());
                std::memcpy(cur_bound_bank0(), tmp.data(), size_t(kPleN) * sizeof(float));
                std::memcpy(cur_base + kPleN, tmp.data() + kPleN, size_t(kRecN - kPleN) * sizeof(float));
                if (snap_bits && r == 0 && alt_base) {
                    std::memcpy(alt_base + kPleN, cur_base + kPleN, size_t(kRecN - kPleN) * sizeof(float));
                    if (snap_dst) std::memcpy(snap_dst, cur_bound_bank0(), size_t(kPleN) * sizeof(float));
                }
            }
        }
    }

    void copy_d2d(float* dst, const float* src) {
        std::memcpy(dst, src, size_t(kRecN) * sizeof(float));
        ++d2d_copies;
    }
};

enum class Topo { kN2Default, kN2Gpu0Draft, kN2SplitDraft, kN3Ring };
enum class ExitKind { kNormalDrain, kPrimeS1Fail, kMidStage0Fail, kExceptionCleanup };

struct Slot {
    int seq = 0;
    int32_t toks[2] = {0, 0};
    int wlen = 1;
    int snap_key = 0;
    uint8_t parity0 = 0;
    uint8_t parity1 = 0;
};

static bool bit_eq(const float* a, const float* b, int n) {
    return std::memcmp(a, b, size_t(n) * sizeof(float)) == 0;
}

static void verify_active_eq_ref(
    const std::vector<Slot>& S, SimEngine& pp0, SimEngine& pp1,
    SimEngine& ref0, SimEngine& ref1, const char* ctx) {
    pp0.check_canaries();
    pp1.check_canaries();
    for (const auto& sl : S) {
        const float* act0 = sl.parity0 ? pp0.state_bank1(sl.seq) : pp0.state_bank0(sl.seq);
        const float* act1 = sl.parity1 ? pp1.state_bank1(sl.seq) : pp1.state_bank0(sl.seq);
        if (!bit_eq(act0, ref0.state_bank0(sl.seq), kRecN)) {
            std::fprintf(stderr, "FAIL GPU0 0-ULP mismatch at %s seq=%d p0=%u\n", ctx, sl.seq, sl.parity0);
            std::exit(10);
        }
        if (!bit_eq(act1, ref1.state_bank0(sl.seq), kRecN)) {
            std::fprintf(stderr, "FAIL GPU1 0-ULP mismatch at %s seq=%d p1=%u\n", ctx, sl.seq, sl.parity1);
            std::exit(11);
        }
    }
}

static void run_topology_suite(
    Topo topo, bool bug_shared_parity = false, bool bug_skip_ple = false) {
    const int N = (topo == Topo::kN3Ring) ? 3 : 2;
    SimEngine pp0, pp1, ref0, ref1;
    pp0.init(0, N + 1, 1337u + uint32_t(topo));
    pp1.init(1, N + 1, 7331u + uint32_t(topo));
    ref0.init(0, N + 1, 1337u + uint32_t(topo));
    ref1.init(1, N + 1, 7331u + uint32_t(topo));

    std::vector<Slot> S(static_cast<size_t>(N));
    for (int i = 0; i < N; ++i) {
        S[size_t(i)].seq = i + 1;
        S[size_t(i)].snap_key = 0x100 + (i + 1);
    }

    auto stage0 = [&](int idx) {
        auto& sl = S[size_t(idx)];
        pp0.hold(sl.seq);
        ref0.hold(sl.seq);
        float* b0 = pp0.state_bank0(sl.seq);
        float* b1 = pp0.state_bank1(sl.seq);
        const bool p = (sl.parity0 != 0);
        float* snap_dst = p ? b0 : b1;
        const int key = p ? (sl.snap_key | 0x1000) : sl.snap_key;
        if (p && (key & 0x1000) == 0) std::exit(20);
        if (!p && (key & 0x1000) != 0) std::exit(21);
        {
            BankGuard guard = p ? BankGuard(&pp0, b1, b0) : BankGuard();
            pp0.run_window(sl.toks, sl.wlen, snap_dst, bug_skip_ple);
        }
        if (g_tls.active) std::exit(22);
        ref0.run_window(sl.toks, sl.wlen, ref0.state_bank1(sl.seq), false);
    };

    auto stage1 = [&](int idx) {
        auto& sl = S[size_t(idx)];
        pp1.hold(sl.seq);
        ref1.hold(sl.seq);
        float* b0 = pp1.state_bank0(sl.seq);
        float* b1 = pp1.state_bank1(sl.seq);
        const bool p = (sl.parity1 != 0);
        float* snap_dst = p ? b0 : b1;
        const int key = p ? (sl.snap_key | 0x1000) : sl.snap_key;
        if (p && (key & 0x1000) == 0) std::exit(23);
        if (!p && (key & 0x1000) != 0) std::exit(24);
        {
            BankGuard guard = p ? BankGuard(&pp1, b1, b0) : BankGuard();
            pp1.run_window(sl.toks, sl.wlen, snap_dst, bug_skip_ple);
        }
        if (g_tls.active) std::exit(25);
        ref1.run_window(sl.toks, sl.wlen, ref1.state_bank1(sl.seq), false);
    };

    auto keep0 = [&](int idx, int kept) {
        auto& sl = S[size_t(idx)];
        pp0.hold(sl.seq);
        ref0.hold(sl.seq);
        if (kept < sl.wlen) {
            sl.parity0 ^= 1u;
            if (bug_shared_parity) sl.parity1 = sl.parity0;
            ref0.copy_d2d(ref0.state_bank0(sl.seq), ref0.state_bank1(sl.seq));
        }
        pp0.pos += kept;
        ref0.pos += kept;
    };

    auto keep1 = [&](int idx, int kept, bool drw2_hit) {
        auto& sl = S[size_t(idx)];
        pp1.hold(sl.seq);
        ref1.hold(sl.seq);
        if (!drw2_hit && kept < sl.wlen) {
            sl.parity1 ^= 1u;
            if (bug_shared_parity) sl.parity0 = sl.parity1;
            ref1.copy_d2d(ref1.state_bank0(sl.seq), ref1.state_bank1(sl.seq));
        }
        pp1.pos += kept;
        ref1.pos += kept;
    };

    auto reconcile = [&]() {
        for (int i = 0; i < N; ++i) {
            auto& sl = S[size_t(i)];
            if (sl.parity1) {
                pp1.copy_d2d(pp1.state_bank0(sl.seq), pp1.state_bank1(sl.seq));
                sl.parity1 = 0;
            }
            if (sl.parity0) {
                pp0.copy_d2d(pp0.state_bank0(sl.seq), pp0.state_bank1(sl.seq));
                sl.parity0 = 0;
            }
        }
        g_tls = {};
    };

    // Deterministic event schedule hitting every transition:
    // 0: MISS(1/2), 1: HIT+DRW2(2/2), 2: HIT+fallback(2/2), 3: wlen=1(1/1)
    const int events[] = {
        0, 0, 1, 3, 0, 2, 0, 0, 1, 0, 3, 0, 1, 2, 0, 3,
        0, 1, 0, 0, 2, 3, 0, 1, 0, 2, 0, 0, 3, 1, 0, 0,
        2, 0, 1, 0, 3, 0, 2, 0, 0, 1, 3, 0, 0, 1, 2, 0,
    };
    constexpr int kBeats = int(sizeof(events) / sizeof(events[0]));

    // Prime beat
    for (int i = 0; i < N; ++i) {
        S[size_t(i)].toks[0] = 100 + i * 7;
        S[size_t(i)].toks[1] = 200 + i * 11;
        S[size_t(i)].wlen = 2;
    }
    stage0(0);
    stage1(0);
    stage0(1);

    int cur = 0, nxt = 1;
    for (int b = 0; b < kBeats; ++b) {
        const int nxt2 = (nxt + 1) % N;
        const int ev = events[b];
        const int kept = (S[size_t(cur)].wlen == 1) ? 1 : ((ev == 0) ? 1 : 2);
        const bool drw2_hit = (topo == Topo::kN2Default && ev == 1 && kept == 2 && S[size_t(cur)].wlen == 2);

        if (topo == Topo::kN2SplitDraft) {
            keep0(cur, kept);
            keep1(cur, kept, false);
            stage1(nxt);
        } else if (topo == Topo::kN2Gpu0Draft) {
            keep1(cur, kept, false);
            stage1(nxt);
            keep0(cur, kept);
        } else if (topo == Topo::kN2Default) {
            keep1(cur, kept, drw2_hit);
            stage1(nxt);
            keep0(cur, kept);
        } else {
            keep1(cur, kept, false);
            stage1(nxt);
            keep0(cur, kept);
        }

        // Next window for cur
        const int next_ev = events[(b + 1) % kBeats];
        S[size_t(cur)].toks[0] = 300 + b * 13 + cur;
        S[size_t(cur)].toks[1] = 500 + b * 17 + cur;
        S[size_t(cur)].wlen = (next_ev == 3) ? 1 : 2;

        // Verify hot-loop zero-D2D invariant before launching next stage0
        if (pp0.d2d_copies != 0 || pp1.d2d_copies != 0) {
            std::fprintf(stderr, "FAIL hot-loop performed D2D copy (pp0=%llu pp1=%llu)\n",
                         (unsigned long long)pp0.d2d_copies, (unsigned long long)pp1.d2d_copies);
            std::exit(30);
        }
        // Check active states of the completed `cur` slot match ref 0-ULP!
        {
            const auto& sl = S[size_t(cur)];
            const float* a0 = sl.parity0 ? pp0.state_bank1(sl.seq) : pp0.state_bank0(sl.seq);
            const float* a1 = sl.parity1 ? pp1.state_bank1(sl.seq) : pp1.state_bank0(sl.seq);
            if (!bit_eq(a0, ref0.state_bank0(sl.seq), kRecN) ||
                !bit_eq(a1, ref1.state_bank0(sl.seq), kRecN)) {
                throw std::runtime_error("hot-loop 0-ULP divergence detected");
            }
        }

        if (b + 1 < kBeats) {
            const int next_st0 = (topo == Topo::kN3Ring) ? nxt2 : cur;
            stage0(next_st0);
            cur = nxt;
            nxt = nxt2;
        }
    }

    // Final clean drain on in-flight `nxt` (already finished stage0(nxt) + stage1(nxt))
    const int kept_nxt = (S[size_t(nxt)].wlen == 2) ? 1 : 1;
    keep1(nxt, kept_nxt, false);
    keep0(nxt, kept_nxt);
    if (pp0.d2d_copies != 0 || pp1.d2d_copies != 0) std::exit(31);
    verify_active_eq_ref(S, pp0, pp1, ref0, ref1, "pre_reconcile");

    reconcile();
    if (g_tls.active) std::exit(32);
    for (const auto& sl : S) {
        if (sl.parity0 != 0 || sl.parity1 != 0) std::exit(33);
        if (!bit_eq(pp0.state_bank0(sl.seq), ref0.state_bank0(sl.seq), kRecN) ||
            !bit_eq(pp1.state_bank0(sl.seq), ref1.state_bank0(sl.seq), kRecN)) {
            throw std::runtime_error("post-reconcile Bank 0 0-ULP mismatch");
        }
    }
    // Idempotency check: second reconcile must perform 0 additional D2D copies
    const uint64_t c0 = pp0.d2d_copies;
    const uint64_t c1 = pp1.d2d_copies;
    reconcile();
    if (pp0.d2d_copies != c0 || pp1.d2d_copies != c1) std::exit(34);
    pp0.check_canaries();
    pp1.check_canaries();
}

static void run_exit_matrix_case(ExitKind ek, uint8_t target_p0, uint8_t target_p1) {
    SimEngine pp0, pp1, ref0, ref1;
    pp0.init(0, 3, 9001u + uint32_t(ek) * 16u + target_p0 * 4u + target_p1);
    pp1.init(1, 3, 9901u + uint32_t(ek) * 16u + target_p0 * 4u + target_p1);
    ref0.init(0, 3, 9001u + uint32_t(ek) * 16u + target_p0 * 4u + target_p1);
    ref1.init(1, 3, 9901u + uint32_t(ek) * 16u + target_p0 * 4u + target_p1);

    std::vector<Slot> S(2);
    S[0].seq = 1; S[0].snap_key = 0x101;
    S[1].seq = 2; S[1].snap_key = 0x102;

    auto reconcile = [&]() {
        for (auto& sl : S) {
            if (sl.parity1) {
                pp1.copy_d2d(pp1.state_bank0(sl.seq), pp1.state_bank1(sl.seq));
                sl.parity1 = 0;
            }
            if (sl.parity0) {
                pp0.copy_d2d(pp0.state_bank0(sl.seq), pp0.state_bank1(sl.seq));
                sl.parity0 = 0;
            }
        }
        g_tls = {};
    };

    struct SimCleanupGuard {
        std::function<void()> fn;
        ~SimCleanupGuard() noexcept {
            if (fn) fn();
        }
    };

    // Drive slot 0 and slot 1 into exact target (parity0, parity1) state via real transitions
    auto drive_slot = [&](int idx, uint8_t want_p0, uint8_t want_p1) {
        auto& sl = S[size_t(idx)];
        sl.toks[0] = 40 + idx * 10 + want_p0;
        sl.toks[1] = 80 + idx * 10 + want_p1;
        sl.wlen = 2;
        pp0.hold(sl.seq); ref0.hold(sl.seq);
        pp1.hold(sl.seq); ref1.hold(sl.seq);
        pp0.run_window(sl.toks, 2, pp0.state_bank1(sl.seq));
        ref0.run_window(sl.toks, 2, ref0.state_bank1(sl.seq));
        pp1.run_window(sl.toks, 2, pp1.state_bank1(sl.seq));
        ref1.run_window(sl.toks, 2, ref1.state_bank1(sl.seq));
        if (want_p0) {
            sl.parity0 ^= 1u;
            ref0.copy_d2d(ref0.state_bank0(sl.seq), ref0.state_bank1(sl.seq));
        }
        if (want_p1) {
            sl.parity1 ^= 1u;
            ref1.copy_d2d(ref1.state_bank0(sl.seq), ref1.state_bank1(sl.seq));
        }
    };

    bool caught_exc = false;
    try {
        SimCleanupGuard cg{[&] { reconcile(); }};
        if (ek == ExitKind::kPrimeS1Fail) {
            // Only S[0] ran; S[1] stage0 failed before launch -> keep(0) + finish_profile()
            drive_slot(0, target_p0, target_p1);
            reconcile();
        } else if (ek == ExitKind::kMidStage0Fail) {
            drive_slot(0, target_p0, target_p1);
            drive_slot(1, uint8_t(target_p0 ^ 1u), uint8_t(target_p1 ^ 1u));
            // Stage0 fails -> break -> drain nxt -> finish_profile()
            reconcile();
        } else if (ek == ExitKind::kNormalDrain) {
            drive_slot(0, target_p0, target_p1);
            drive_slot(1, target_p1, target_p0);
            reconcile();
        } else {
            // Exception mid-flight while BankGuard is even armed!
            drive_slot(0, target_p0, target_p1);
            drive_slot(1, target_p1, target_p0);
            {
                BankGuard inner_guard(&pp0, pp0.state_bank1(1), pp0.state_bank0(1));
                throw std::runtime_error("simulated stage1 failure");
            }
        }
    } catch (const std::runtime_error&) {
        caught_exc = true;
    }
    if ((ek == ExitKind::kExceptionCleanup) != caught_exc) std::exit(40);
    if (g_tls.active) std::exit(41);
    for (const auto& sl : S) {
        if (sl.parity0 != 0 || sl.parity1 != 0) std::exit(42);
        if (!bit_eq(pp0.state_bank0(sl.seq), ref0.state_bank0(sl.seq), kRecN) ||
            !bit_eq(pp1.state_bank0(sl.seq), ref1.state_bank0(sl.seq), kRecN)) {
            std::fprintf(stderr, "FAIL exit_matrix ek=%d p0=%u p1=%u seq=%d\n",
                         int(ek), target_p0, target_p1, sl.seq);
            std::exit(43);
        }
    }
    pp0.check_canaries();
    pp1.check_canaries();
}

static void verify_wkey_collision_matrix() {
    // Axis 3: (seq in 1..8) x (t in {1,2}) x (parity in {0,1}) x (multi_snap in {false, true})
    std::unordered_set<uint64_t> keys;
    for (int s = 1; s <= 8; ++s) {
        for (int t = 1; t <= 2; ++t) {
            for (int p = 0; p <= 1; ++p) {
                const int base_key = 0x100 + s;
                const int snap_key = p ? (base_key | 0x1000) : base_key;
                if (p == 0 && snap_key != 0x100 + s) std::exit(50);
                // Pack (t, bound=s, snap_key) as unique Graph key tuple
                const uint64_t tuple = (uint64_t(t) << 40) | (uint64_t(s) << 20) | uint64_t(snap_key & 0xFFFFF);
                if (!keys.insert(tuple).second) std::exit(51);
                // Multi-snap keys (0x200 + idx) and single-stream (0) must never collide
                for (int idx = 0; idx < 2; ++idx) {
                    const uint64_t ms = (uint64_t(t) << 40) | (uint64_t(s) << 20) | uint64_t(0x200 + idx);
                    if (ms == tuple) std::exit(52);
                }
                const uint64_t single = (uint64_t(t) << 40) | (uint64_t(s) << 20);
                if (single == tuple) std::exit(53);
            }
        }
    }
}

} // namespace

int main() {
    verify_wkey_collision_matrix();

    // 1. All 4 topologies strictly pass 0-ULP + 0 hot-loop D2D + canary + idempotent reconcile
    for (Topo tp : {Topo::kN2Default, Topo::kN2Gpu0Draft, Topo::kN2SplitDraft, Topo::kN3Ring}) {
        run_topology_suite(tp, false, false);
    }

    // 2. Full 4 x 4 = 16 exit reconciliation matrix
    for (ExitKind ek : {ExitKind::kNormalDrain, ExitKind::kPrimeS1Fail,
                        ExitKind::kMidStage0Fail, ExitKind::kExceptionCleanup}) {
        for (uint8_t p0 = 0; p0 <= 1; ++p0) {
            for (uint8_t p1 = 0; p1 <= 1; ++p1) {
                run_exit_matrix_case(ek, p0, p1);
            }
        }
    }

    // 3. Adversarial self-falsification counterexamples: simulator MUST catch both classic bugs!
    bool caught_shared = false;
    try {
        run_topology_suite(Topo::kN2SplitDraft, /*bug_shared_parity=*/true, false);
    } catch (const std::runtime_error&) {
        caught_shared = true;
    }
    if (!caught_shared) {
        std::fprintf(stderr, "FAIL simulator did not catch shared-parity double-flip bug\n");
        return 60;
    }

    bool caught_ple = false;
    try {
        run_topology_suite(Topo::kN2Default, false, /*bug_skip_ple=*/true);
    } catch (const std::runtime_error&) {
        caught_ple = true;
    }
    if (!caught_ple) {
        std::fprintf(stderr, "FAIL simulator did not catch missing ple_q4 bank redirection bug\n");
        return 61;
    }

    std::printf("PASS_STATE_MACHINE_0ULP_ALL\n");
    return 0;
}
"""


# ---------------------------------------------------------------------------
# O5: Meta-QA Heterogeneous Compliant Fixtures & Single-Fault Scalpel Mutants
# ---------------------------------------------------------------------------

def _make_compliant_gm_fixture(style: str) -> str:
    """Build a minimal, realistic, compliant `grouped-moe/src/seams.cpp` fixture in Style A or B."""
    env_block = (
        """
static bool musa_gdn_pingpong_enabled() noexcept {
    static const bool on = []() noexcept -> bool {
        const char* v = std::getenv("HERD_MUSA_GDN_PINGPONG");
        if (!v || v[0] == '\\0' || (v[0] == '0' && v[1] == '\\0')) return false;
        if (v[0] == '1' && v[1] == '\\0') return true;
        std::fprintf(stderr, "[herd-musa] invalid HERD_MUSA_GDN_PINGPONG='%s' (expected 0|1)\\n", v);
        std::abort();
    }();
    return on;
}
"""
        if style == "A"
        else ""
    )
    inline_env = (
        "const bool gdn_pingpong_env = musa_gdn_pingpong_enabled();"
        if style == "A"
        else """
    static const bool gdn_pingpong_env = []() noexcept -> bool {
        const char* v = std::getenv("HERD_MUSA_GDN_PINGPONG");
        if (!v || v[0] == '\\0' || (v[0] == '0' && v[1] == '\\0')) return false;
        if (v[0] == '1' && v[1] == '\\0') return true;
        std::fprintf(stderr, "[herd-musa] invalid HERD_MUSA_GDN_PINGPONG='%s'\\n", v);
        std::abort();
    }();"""
    )
    slot_parity = "uint8_t parity0 = 0;\n        uint8_t parity1 = 0;" if style == "A" else "uint8_t parity[2] = {0, 0};"
    p0_acc = "S[size_t(idx)].parity0" if style == "A" else "S[size_t(idx)].parity[0]"
    p1_acc = "S[size_t(idx)].parity1" if style == "A" else "S[size_t(idx)].parity[1]"

    return f"""
#include <cstdio>
#include <cstdlib>
#if defined(__MUSA_BUILD__)
#include <dlfcn.h>

extern "C" __attribute__((weak)) bool herd_leapquant_qwen4_rec_pingpong_ready() noexcept;

static bool leapquant_pingpong_ready() noexcept {{
    using Fn = bool (*)() noexcept;
    static const Fn fn = []() noexcept -> Fn {{
        if (herd_leapquant_qwen4_rec_pingpong_ready != nullptr) return &herd_leapquant_qwen4_rec_pingpong_ready;
        return reinterpret_cast<Fn>(dlsym(RTLD_DEFAULT, "herd_leapquant_qwen4_rec_pingpong_ready"));
    }}();
    return fn != nullptr && fn();
}}

struct RecStateBanks {{
    const void* engine = nullptr;
    float* cur = nullptr;
    float* alt = nullptr;
    bool active = false;
}};

thread_local RecStateBanks g_rec_state_banks{{}};

struct RecStateBanksGuard {{
    RecStateBanks prev{{}};
    bool armed = false;
    RecStateBanksGuard() = default;
    RecStateBanksGuard(const void* engine, float* cur, float* alt) noexcept {{
        if (engine && cur && alt) {{
            prev = g_rec_state_banks;
            g_rec_state_banks = {{engine, cur, alt, true}};
            armed = true;
        }}
    }}
    ~RecStateBanksGuard() noexcept {{
        if (armed) g_rec_state_banks = prev;
    }}
}};

{env_block}

bool sym_pp_window_stage0(Engine* e0, const int32_t* tokens, int t, float* host_pass_dst,
                          int slot = 0, int prev_slot = -1, float* snap_dst = nullptr, int snap_key = 0,
                          bool row0_preloaded = false, bool sibling_tree = false) {{
    return true;
}}

bool sym_pp_window_stage1(Engine* e1, const int32_t* tokens, int t, bool picks,
                          int slot = 0, int out_row_off = 0, float* snap_dst = nullptr, int snap_key = 0,
                          bool split_lmhead = false,
                          int push_hn_slot = -1, int prev_hn_slot = -1,
                          bool sibling_tree = false) {{
    return true;
}}

bool musa_sym_pp_bgen_mtp_tiktok(Engine& e0, void* session, SymSlotLayout* slots, const std::vector<int>& active_b) {{
    struct TikMtpSlot {{
        int b = 0;
        int seq = 0;
        int32_t toks[4] = {{0, 0, 0, 0}};
        int wlen = 1;
        float* snap0 = nullptr;
        float* snap1 = nullptr;
        int snap_key = 0;
        {slot_parity}
    }};
    {inline_env}
    const bool use_multi_snap = false;
    std::vector<TikMtpSlot> S(2);
    auto* q4_1 = dynamic_cast<strata::poly::Qwen4*>(e1);
    const bool use_pingpong =
        gdn_pingpong_env && !use_multi_snap && (e0.rec_n_ > 0) && (e1->rec_n_ > 0) &&
        (dynamic_cast<strata::poly::Qwen4*>(&e0) != nullptr) && (q4_1 != nullptr) &&
        leapquant_pingpong_ready();

    auto reconcile_pingpong_to_bank0 = [&](bool sync_streams) {{
        if (!use_pingpong) return;
        for (int idx = 0; idx < N; ++idx) {{
            const int s = S[size_t(idx)].seq;
            if ({p1_acc} && e1->rec_n_ > 0 && S[size_t(idx)].snap1) {{
                cudaMemcpyAsync(seq_state_ptr(e1, s), S[size_t(idx)].snap1, size_t(e1->rec_n_) * sizeof(float), cudaMemcpyDeviceToDevice, st1);
                {p1_acc} = 0;
            }}
            if ({p0_acc} && e0.rec_n_ > 0 && S[size_t(idx)].snap0) {{
                cudaMemcpyAsync(seq_state_ptr(&e0, s), S[size_t(idx)].snap0, size_t(e0.rec_n_) * sizeof(float), cudaMemcpyDeviceToDevice, st0);
                {p0_acc} = 0;
            }}
        }}
        if (sync_streams) {{
            cudaStreamSynchronize(st1);
            cudaStreamSynchronize(st0);
        }}
    }};

    struct CleanupGuard {{
        Engine* e0p;
        Engine* e1p;
        int h0, h1;
        std::vector<TikMtpSlot>* sp;
        bool use_pp;
        cudaEvent_t ev;
        ~CleanupGuard() {{
            g_rec_state_banks = {{}};
            if (use_pp && sp) {{
                for (auto& sl : *sp) {{
                    if (sl.{"parity1" if style == "A" else "parity[1]"}) {{
                        cudaMemcpyAsync(seq_state_ptr(e1p, sl.seq), sl.snap1, size_t(e1p->rec_n_) * sizeof(float), cudaMemcpyDeviceToDevice, st1);
                        sl.{"parity1" if style == "A" else "parity[1]"} = 0;
                    }}
                    if (sl.{"parity0" if style == "A" else "parity[0]"}) {{
                        cudaMemcpyAsync(seq_state_ptr(e0p, sl.seq), sl.snap0, size_t(e0p->rec_n_) * sizeof(float), cudaMemcpyDeviceToDevice, st0);
                        sl.{"parity0" if style == "A" else "parity[0]"} = 0;
                    }}
                }}
            }}
            if (ev) (void)cudaEventDestroy(ev);
            try {{ e1p->hold(h1); }} catch (...) {{}}
            try {{ e0p->hold(h0); }} catch (...) {{}}
        }}
    }} cg;

    auto pp0_snap = [&](int idx) -> float* {{ return (use_pingpong && {p0_acc}) ? e0.state_ : S[size_t(idx)].snap0; }};
    auto pp0_key = [&](int idx) -> int {{ return (use_pingpong && {p0_acc}) ? (S[size_t(idx)].snap_key | 0x1000) : S[size_t(idx)].snap_key; }};
    auto arm_pp0 = [&](int idx) -> RecStateBanksGuard {{
        return (use_pingpong && {p0_acc}) ? RecStateBanksGuard(&e0, S[size_t(idx)].snap0, e0.state_) : RecStateBanksGuard();
    }};
    auto pp1_snap = [&](int idx) -> float* {{ return (use_pingpong && {p1_acc}) ? e1->state_ : S[size_t(idx)].snap1; }};
    auto pp1_key = [&](int idx) -> int {{ return (use_pingpong && {p1_acc}) ? (S[size_t(idx)].snap_key | 0x1000) : S[size_t(idx)].snap_key; }};
    auto arm_pp1 = [&](int idx) -> RecStateBanksGuard {{
        return (use_pingpong && {p1_acc}) ? RecStateBanksGuard(e1, S[size_t(idx)].snap1, e1->state_) : RecStateBanksGuard();
    }};

    auto stage0_with_profile = [&](auto&& launch) {{ return launch(); }};
    auto stage1_with_profile = [&](int idx, int mailbox, auto&& launch) {{
        auto pp1 = arm_pp1(idx);
        return launch();
    }};
    auto finish_profile = [&] {{
        reconcile_pingpong_to_bank0(false);
        cudaStreamSynchronize(st1);
        cudaStreamSynchronize(st0);
    }};

    auto keep_gpu1_main_only = [&](int idx, int kept) {{
        if (kept < S[size_t(idx)].wlen) {{
            if (e1->rec_n_ > 0 && S[size_t(idx)].snap1) {{
                if (use_pingpong) {{
                    {p1_acc} ^= 1u;
                }} else {{
                    const float* snap_src = S[size_t(idx)].snap1 + size_t(kept - 1) * size_t(e1->rec_n_);
                    bgen_check_cuda(cudaMemcpyAsync(e1->state_, snap_src, size_t(e1->rec_n_) * sizeof(float), cudaMemcpyDeviceToDevice, st1), "restore");
                }}
            }}
        }}
    }};
    auto keep_gpu0 = [&](int idx, int kept) {{
        if (kept < S[size_t(idx)].wlen) {{
            if (e0.rec_n_ > 0 && S[size_t(idx)].snap0) {{
                if (use_pingpong) {{
                    {p0_acc} ^= 1u;
                }} else {{
                    const float* snap_src = S[size_t(idx)].snap0 + size_t(kept - 1) * size_t(e0.rec_n_);
                    bgen_check_cuda(cudaMemcpyAsync(e0.state_, snap_src, size_t(e0.rec_n_) * sizeof(float), cudaMemcpyDeviceToDevice, st0), "restore");
                }}
            }}
        }}
    }};
    auto keep_gpu1 = [&](int idx, int kept, DeferredStateRestore* defer_state = nullptr) {{
        if (kept < S[size_t(idx)].wlen) {{
            if (e1->rec_n_ > 0 && S[size_t(idx)].snap1) {{
                const float* snap_src = S[size_t(idx)].snap1 + size_t(kept - 1) * size_t(e1->rec_n_);
                if (use_pingpong) {{
                    {p1_acc} ^= 1u;
                }} else if (defer_state) {{
                    defer_state->dst = e1->state_;
                    defer_state->src = snap_src;
                    defer_state->bytes = size_t(e1->rec_n_) * sizeof(float);
                }} else {{
                    bgen_check_cuda(cudaMemcpyAsync(e1->state_, snap_src, size_t(e1->rec_n_) * sizeof(float),
                                                    cudaMemcpyDeviceToDevice, st1), "restore GPU1 snapshot");
                }}
            }}
        }}
    }};

    {{ auto pp0 = arm_pp0(0); if (!stage0_with_profile([&] {{ return sym_pp_window_stage0(&e0, S[0].toks, S[0].wlen, nullptr, 0, -1, pp0_snap(0), pp0_key(0)); }})) return false; }}
    stage1_with_profile(0, 0, [&] {{ return sym_pp_window_stage1(e1, S[0].toks, S[0].wlen, true, 0, 0, pp1_snap(0), pp1_key(0)); }});
    {{ auto pp0 = arm_pp0(1); if (!stage0_with_profile([&] {{ return sym_pp_window_stage0(&e0, S[1].toks, S[1].wlen, nullptr, 1, 0, pp0_snap(1), pp0_key(1)); }})) {{ finish_profile(); return true; }} }}
    stage1_with_profile(nxt, mb_nxt, [&] {{ return sym_pp_window_stage1(e1, S[nxt].toks, S[nxt].wlen, true, mb_nxt, 0, pp1_snap(nxt), pp1_key(nxt)); }});
    {{ auto pp0 = arm_pp0(cur); if (!stage0_with_profile([&] {{ return sym_pp_window_stage0(&e0, S[cur].toks, S[cur].wlen, nullptr, mb_cur, mb_nxt, pp0_snap(cur), pp0_key(cur), row0); }})) return false; }}
    stage1_with_profile(nxt, mb_nxt, [&] {{ return sym_pp_window_stage1(e1, S[nxt].toks, S[nxt].wlen, true, mb_nxt, 0, pp1_snap(nxt), pp1_key(nxt)); }});
    stage1_with_profile(nxt, mb_nxt, [&] {{ return sym_pp_window_stage1(e1, S[nxt].toks, S[nxt].wlen, true, mb_nxt, 0, pp1_snap(nxt), pp1_key(nxt)); }});
    stage1_with_profile(nxt, mb_nxt, [&] {{ return sym_pp_window_stage1(e1, S[nxt].toks, S[nxt].wlen, true, mb_nxt, 0, pp1_snap(nxt), pp1_key(nxt)); }});
    {{ auto pp0 = arm_pp0(cur); if (!stage0_with_profile([&] {{ return sym_pp_window_stage0(&e0, S[cur].toks, S[cur].wlen, nullptr, mb_cur, mb_nxt, pp0_snap(cur), pp0_key(cur), row0); }})) return false; }}
    stage1_with_profile(nxt, mb_nxt, [&] {{ return sym_pp_window_stage1(e1, S[nxt].toks, S[nxt].wlen, true, mb_nxt, 0, pp1_snap(nxt), pp1_key(nxt)); }});
    {{ auto pp0 = arm_pp0(nxt2); if (!stage0_with_profile([&] {{ return sym_pp_window_stage0(&e0, S[nxt2].toks, S[nxt2].wlen, nullptr, mb_cur, mb_nxt, pp0_snap(nxt2), pp0_key(nxt2)); }})) return false; }}

    keep_gpu1(nxt, kept_nxt);
            keep_gpu0(nxt, kept_nxt);
    finish_profile();
    return true;
}}

extern "C" __attribute__((visibility("default"))) bool herd_imma_rec_state_banks(
    const void* engine, float** out_cur_base, float** out_alt_base) noexcept {{
    if (!g_rec_state_banks.active || !engine || engine != g_rec_state_banks.engine ||
        !g_rec_state_banks.cur || !g_rec_state_banks.alt) {{
        return false;
    }}
    if (out_cur_base) *out_cur_base = g_rec_state_banks.cur;
    if (out_alt_base) *out_alt_base = g_rec_state_banks.alt;
    return true;
}}
#endif
"""


def _make_compliant_lq_fixture() -> str:
    return r"""
#include <atomic>
#include <cstdio>
#if defined(__MUSA_BUILD__)
#include <dlfcn.h>
extern "C" __attribute__((weak)) bool herd_imma_rec_state_banks(
    const void* engine, float** out_cur_base, float** out_alt_base) noexcept;

namespace {
std::atomic<bool> g_q4_seams_installed{false};

struct RecStateBanksView {
    float* cur_base = nullptr;
    float* alt_base = nullptr;
    bool overridden = false;

    float* cur_ptr(const Qwen4* e, float* p) const noexcept {
        if (!p) return nullptr;
        return overridden ? (cur_base + (p - e->state_)) : p;
    }
    float* snap_ptr(const Qwen4* e, float* p) const noexcept {
        if (!p || !e->snap_bits_) return nullptr;
        float* base = overridden ? alt_base : e->snap_at_;
        return base ? (base + (p - e->state_)) : nullptr;
    }
};

RecStateBanksView resolve_rec_state_banks(const Qwen4* e) noexcept {
    RecStateBanksView v{};
    if (!e || e->rows_of_) return v;
    using Fn = bool (*)(const void*, float**, float**) noexcept;
    static const Fn fn = []() noexcept -> Fn {
        if (herd_imma_rec_state_banks != nullptr) return &herd_imma_rec_state_banks;
        return reinterpret_cast<Fn>(dlsym(RTLD_DEFAULT, "herd_imma_rec_state_banks"));
    }();
    if (fn && fn(e, &v.cur_base, &v.alt_base) && v.cur_base && v.alt_base) {
        v.overridden = true;
    }
    return v;
}
} // namespace

extern "C" __attribute__((visibility("default"))) bool herd_leapquant_qwen4_rec_pingpong_ready() noexcept {
    return g_q4_seams_installed.load(std::memory_order_acquire);
}
#endif

void ple_q4(Qwen4* e, Qwen4::Block& b, int n) {
    if (!chain_rows && !graph_verifier && !cohort) {
#if defined(__MUSA_BUILD__)
        const auto banks = resolve_rec_state_banks(e);
        if (!e->rows_of_ && b.ple_hist != nullptr && banks.overridden) {
            e->lin_pair(b.ple_key, b.ple_value, e->ple_emb_, e->ple_k_, e->ple_v_, n, nullptr);
            strata::poly::q4_ple_gate_norm(e->ple_k_, e->ple_v_, e->r_, nullptr, nullptr, nullptr,
                e->ple_gated_, e->ple_conv_in_, e->n_embd_, e->hc_, n, e->rms_eps_, e->st_);
            strata::poly::q4_ple_conv_res(e->ple_conv_in_, e->ple_gated_, nullptr,
                banks.cur_ptr(e, b.ple_hist), e->r_, e->hc_dim_, e->ple_conv_k_, e->ple_dil_, n, e->st_,
                banks.snap_ptr(e, b.ple_hist), e->rec_n_, e->snap_bits_);
            return;
        }
#endif
        ple_orig(e, b, n);
        return;
    }
    e->lin_pair(b.ple_key, b.ple_value, e->ple_emb_, e->ple_k_, e->ple_v_, n, nullptr);
}

void gdn(Qwen4* e, Qwen4::Block& b, int n) {
#if defined(__MUSA_BUILD__)
    const auto banks = resolve_rec_state_banks(e);
    float* const cur_past = banks.cur_ptr(e, b.past);
    float* const snap_past = banks.snap_ptr(e, b.past);
    float* const cur_s = banks.cur_ptr(e, b.s);
    float* const snap_s = banks.snap_ptr(e, b.s);
#else
    float* const cur_past = b.past;
    float* const snap_past = e->snap_bits_ ? e->snap_at_ + (b.past - e->state_) : nullptr;
    float* const cur_s = b.s;
    float* const snap_s = e->snap_bits_ ? e->snap_at_ + (b.s - e->state_) : nullptr;
#endif
    if (!e->rows_of_ && b.wqkv_gate.p && b.beta_alpha.p && n < 16) {
#if defined(__MUSA_BUILD__)
        if (raw_fp16) {
            auto gdn_mixed2_conv_r1 = nullptr;
            auto gdn_mixed2_conv_rN = nullptr;
            fn(cur_past, snap_past);
            leap_q4_gdn_raw_fp16_state_only_splitv_scaled_rN(cur_s, snap_s);
            leap_q4_gdn_raw_fp16_state_only_r1(cur_s, snap_s);
            leap_q4_gdn_raw_fp16_state_only_rN(cur_s, snap_s);
            return;
        }
        leap_q4_gdn_raw_fp16_decode_fused(cur_past, cur_s, snap_past, snap_s);
#endif
        leap_q4_gdn_decode_fused(cur_past, cur_s, snap_past, snap_s);
        return;
    }
    if (e->rows_of_) {
        conv4_silu(proj, e->seq_state(seq, b.past), snap);
        return;
    }
    strata::poly::conv4_silu(proj, cur_past, nullptr, e->qkv_, e->conv_dim_, n, e->st_, snap_past, e->rec_n_, e->snap_bits_);
    leap_gdn_raw_fp16_to_fp32(cur_s, state_fp32);
    leap_gdn_fp32_to_raw_fp16(state_fp32, cur_s);
    leap_gdn_materialize(cur_s, state_fp32);
    leap_gdn_upgrade_from_fp32(state_fp32, cur_s);
    leap_gdn_prefill_with_workspace(cur_s);
    leap_gdn_raw_fp16_step(cur_s, snap_s);
    step(cur_s, snap_s);
}

int install_qwen4_seams() {
    if (!herd::leapquant::parse_config_from_env().enabled) return 0;
    const int entries[] = {1, 2};
    for (const auto& entry : entries) {
        (void)entry;
    }
#if defined(__MUSA_BUILD__)
    g_q4_seams_installed.store(true, std::memory_order_release);
#endif
    return 2;
}
"""


SCALPEL_MUTANTS: Sequence[MutantRow] = (
    MutantRow(
        "M01_allow_invalid_env",
        "gm",
        lambda s: s.replace("std::abort();", "return false;"),
        "O1_ENV_NOT_FAIL_CLOSED",
    ),
    MutantRow(
        "M02_drop_leapquant_ready_handshake",
        "gm",
        lambda s: s.replace("leapquant_pingpong_ready();", "true;"),
        "O1_USE_PINGPONG_GUARD_INCOMPLETE",
    ),
    MutantRow(
        "M03_leak_non_musa_symbol",
        "gm",
        lambda s: "#endif\nbool leak_ref = (std::getenv(\"HERD_MUSA_GDN_PINGPONG\") != nullptr);\n#if defined(__MUSA_BUILD__)\n" + s,
        "O1_NON_MUSA_LEAK",
    ),
    MutantRow(
        "M04_drop_ple_q4_intercept",
        "lq",
        lambda s: re.sub(
            r"if\s*\(!e->rows_of_\s*&&\s*b\.ple_hist\s*!=\s*nullptr\s*&&\s*banks\.overridden\)\s*\{.*?\n        \}",
            "/* dropped ple_q4 intercept */",
            s,
            flags=re.S,
        ),
        "O2_PLE_PINGPONG_INTERCEPT_MISSING",
    ),
    MutantRow(
        "M05_miss_gdn_bottom_branch",
        "lq",
        lambda s: s.replace("leap_gdn_raw_fp16_step(cur_s, snap_s);", "leap_gdn_raw_fp16_step(b.s, snap_s);"),
        "O2_GDN_RAW_STATE_OR_SNAP_REMAINS",
    ),
    MutantRow(
        "M06_single_shared_parity",
        "gm",
        lambda s: s.replace("uint8_t parity0 = 0;\n        uint8_t parity1 = 0;", "uint8_t parity = 0;"),
        "O3_SINGLE_SHARED_PARITY",
    ),
    MutantRow(
        "M07_drop_graph_key_0x1000",
        "gm",
        lambda s: s.replace("| 0x1000", ""),
        "O3_GRAPH_KEY_0X1000_MISSING",
    ),
    MutantRow(
        "M08_break_l3b_m15_indent",
        "gm",
        lambda s: s.replace(
            "} else {\n                    bgen_check_cuda(cudaMemcpyAsync(e1->state_, snap_src,",
            "    } else {\n                        bgen_check_cuda(cudaMemcpyAsync(e1->state_, snap_src,",
        ),
        "O3_L3B_M15_ANCHOR_BROKEN",
    ),
    MutantRow(
        "M09_drop_finish_profile_reconcile",
        "gm",
        lambda s: s.replace("reconcile_pingpong_to_bank0(false);", "/* dropped reconcile */"),
        "O3_FINISH_PROFILE_RECONCILE_MISSING",
    ),
    MutantRow(
        "M10_drop_cleanup_guard_reconcile",
        "gm",
        lambda s: s.replace("g_rec_state_banks = {};", "/* leaked tls */"),
        "O3_CLEANUP_GUARD_RECONCILE_MISSING",
    ),
    MutantRow(
        "M11_pollute_stage0_signature",
        "gm",
        lambda s: s.replace("bool row0_preloaded = false, bool sibling_tree = false)", "bool row0_preloaded = false, bool sibling_tree = false, bool pingpong = false)"),
        "O3_STAGE01_SIGNATURE_POLLUTED",
    ),
    MutantRow(
        "M12_skip_null_check_in_bank_helper",
        "lq",
        lambda s: s.replace("if (!p) return nullptr;", "").replace("if (!p || !e->snap_bits_) return nullptr;", "if (!e->snap_bits_) return nullptr;"),
        "O2_BANK_HELPER_NULL_UNSAFE",
    ),
)


# ---------------------------------------------------------------------------
# Unittest Suite (Table-Driven Across O1..O5 & Algorithm G Axes)
# ---------------------------------------------------------------------------

class MusaWaveX5P1GdnPingPongTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.gm_raw = GM_SEAMS.read_text(encoding="utf-8")
        cls.lq_raw = LQ_SEAMS.read_text(encoding="utf-8")

    def _assert_no_violations(self, errs: Sequence[Violation], label: str) -> None:
        if errs:
            detail = "\n".join(f"  [{v.rule}] {v.msg}" for v in errs)
            self.fail(f"{label} failed with {len(errs)} violation(s):\n{detail}")

    def test_o1_config_handshake_and_isolation(self) -> None:
        self._assert_no_violations(audit_o1_config_and_handshake(self.gm_raw, self.lq_raw), "O1")

    def test_o2_leapquant_ple_and_gdn_redirection(self) -> None:
        self._assert_no_violations(audit_o2_leapquant_redirection(self.lq_raw), "O2")

    def test_o3_seams_tiktok_invariants_and_anchors(self) -> None:
        self._assert_no_violations(audit_o3_seams_tiktok_invariants(self.gm_raw), "O3")

    def test_o4a_real_env_parser_and_banks_abi_compiled(self) -> None:
        gm_musa = strip_cpp_comments(preprocess_view(self.gm_raw, MUSA_DEFS))
        parser_cpp = _extract_env_parser_cpp(gm_musa)
        banks_cpp = _extract_banks_abi_cpp(gm_musa)
        self.assertIsNotNone(parser_cpp, "Failed to extract real HERD_MUSA_GDN_PINGPONG parser from seams.cpp")
        self.assertIsNotNone(banks_cpp, "Failed to extract real RecStateBanks/Guard/herd_imma_rec_state_banks from seams.cpp")

        assert banks_cpp is not None
        has_4arg_ctor = bool(re.search(
            r"RecStateBanksGuard\s*\([^)]*float\s*\*[^)]*float\s*\*[^)]*bool\b", banks_cpp
        ))
        has_move_ctor = bool(re.search(r"RecStateBanksGuard\s*\(\s*RecStateBanksGuard\s*&&", banks_cpp))
        make_guard = (
            "auto make_guard = [](const void* e, float* c, float* a) { return RecStateBanksGuard(e, c, a, true); };"
            if has_4arg_ctor
            else "auto make_guard = [](const void* e, float* c, float* a) { return RecStateBanksGuard(e, c, a); };"
        )
        extra_4arg_test = (
            """
                // 6. 4-arg ctor with enable=false must stay completely inactive
                {
                    RecStateBanksGuard g_off(&engA, b1, b0, false);
                    if (herd_imma_rec_state_banks(&engA, &cur, &alt)) return 22;
                }
            """
            if has_4arg_ctor
            else ""
        )
        extra_move_test = (
            """
                // 7. Move constructor transfers ownership without premature TLS clear
                {
                    RecStateBanksGuard g_dst;
                    {
                        auto g_src = make_guard(&engA, b1, b0);
                        g_dst = std::move(g_src);
                    }
                    // g_src destroyed; g_dst must still keep TLS active!
                    if (!herd_imma_rec_state_banks(&engA, &cur, &alt)) return 23;
                    if (cur != b1 || alt != b0) return 24;
                }
                if (herd_imma_rec_state_banks(&engA, &cur, &alt)) return 25;
            """
            if (has_move_ctor and "operator=(RecStateBanksGuard&&" in banks_cpp)
            else (
                """
                // 7. Move constructor transfers ownership without premature TLS clear
                {
                    auto g_src = make_guard(&engA, b1, b0);
                    {
                        RecStateBanksGuard g_dst(std::move(g_src));
                        if (!herd_imma_rec_state_banks(&engA, &cur, &alt)) return 23;
                    }
                    // g_dst destroyed -> TLS cleared; g_src destruction must be no-op
                    if (herd_imma_rec_state_banks(&engA, &cur, &alt)) return 24;
                }
                if (herd_imma_rec_state_banks(&engA, &cur, &alt)) return 25;
                """
                if has_move_ctor
                else ""
            )
        )
        # Ensure harness works cleanly even when guard is non-movable (construct directly in place)
        ctor_args = "(&engA, b1, b0, true)" if has_4arg_ctor else "(&engA, b1, b0)"
        ctor_null1 = "(&engA, nullptr, b0, true)" if has_4arg_ctor else "(&engA, nullptr, b0)"
        ctor_null2 = "(&engA, b1, nullptr, true)" if has_4arg_ctor else "(&engA, b1, nullptr)"
        ctor_null_eng = "(nullptr, b1, b0, true)" if has_4arg_ctor else "(nullptr, b1, b0)"

        harness = textwrap.dedent(
            """\
            #include <cstdio>
            #include <cstdlib>
            #include <cstring>
            #include <stdexcept>
            #include <utility>

            {PARSER_CPP}
            {BANKS_CPP}

            int main(int argc, char** argv) {{
                if (argc >= 2 && std::strcmp(argv[1], "env") == 0) {{
                    const bool v = parse_gdn_pingpong_env_real();
                    std::printf("ENV_VAL=%d\\n", v ? 1 : 0);
                    return 0;
                }}

                // Adversarial ABI + RAII + exception + null/wrong-engine contract tests
                int engA = 1, engB = 2;
                float b0[8] = {{}}, b1[8] = {{}};
                float* cur = reinterpret_cast<float*>(0x1234);
                float* alt = reinterpret_cast<float*>(0x5678);
                {MAKE_GUARD}
                (void)make_guard;

                // 1. Inactive returns false and does not clobber outputs
                if (herd_imma_rec_state_banks(&engA, &cur, &alt)) return 10;
                if (cur != reinterpret_cast<float*>(0x1234) || alt != reinterpret_cast<float*>(0x5678)) return 11;

                // 2. Active guard matches exact engine only; rejects nullptr & wrong engine
                {{
                    RecStateBanksGuard g{CTOR_ARGS};
                    if (herd_imma_rec_state_banks(nullptr, &cur, &alt)) return 12;
                    if (herd_imma_rec_state_banks(&engB, &cur, &alt)) return 13;
                    if (!herd_imma_rec_state_banks(&engA, &cur, &alt)) return 14;
                    if (cur != b1 || alt != b0) return 15;
                    // Null output pointers must not crash
                    if (!herd_imma_rec_state_banks(&engA, nullptr, nullptr)) return 16;
                }}
                // 3. Scope exit clears TLS cleanly
                if (herd_imma_rec_state_banks(&engA, &cur, &alt)) return 17;

                // 4. Null engine/cur/alt must NOT arm active banks
                {{
                    RecStateBanksGuard g0{CTOR_NULL_ENG};
                    if (herd_imma_rec_state_banks(&engA, &cur, &alt)) return 26;
                    RecStateBanksGuard g1{CTOR_NULL1};
                    if (herd_imma_rec_state_banks(&engA, &cur, &alt)) return 18;
                    RecStateBanksGuard g2{CTOR_NULL2};
                    if (herd_imma_rec_state_banks(&engA, &cur, &alt)) return 19;
                }}

                // 5. Exception unwinding clears TLS cleanly
                try {{
                    RecStateBanksGuard g{CTOR_ARGS};
                    if (!herd_imma_rec_state_banks(&engA, &cur, &alt)) return 20;
                    throw std::runtime_error("unwind");
                }} catch (const std::runtime_error&) {{
                }}
                if (herd_imma_rec_state_banks(&engA, &cur, &alt)) return 21;
                {EXTRA_4ARG}
                {EXTRA_MOVE}

                std::printf("PASS_REAL_ABI_AND_RAII\\n");
                return 0;
            }}
            """
        ).format(
            PARSER_CPP=parser_cpp,
            BANKS_CPP=banks_cpp,
            MAKE_GUARD=make_guard,
            CTOR_ARGS=ctor_args,
            CTOR_NULL1=ctor_null1,
            CTOR_NULL2=ctor_null2,
            CTOR_NULL_ENG=ctor_null_eng,
            EXTRA_4ARG=extra_4arg_test,
            EXTRA_MOVE=extra_move_test,
        )

        with tempfile.TemporaryDirectory(prefix="x5p1_abi_") as td:
            bin_path = Path(td) / "x5p1_abi"
            _compile_cpp20(harness, bin_path)

            # ABI + RAII contract check
            p_abi = subprocess.run([str(bin_path), "abi"], capture_output=True, text=True)
            self.assertEqual(p_abi.returncode, 0, f"ABI witness failed: {p_abi.stdout}\n{p_abi.stderr}")
            self.assertIn("PASS_REAL_ABI_AND_RAII", p_abi.stdout)

            # Algorithm G Axis 1 full env table (valid + invalid SIGABRT)
            env_cases: Sequence[Tuple[Optional[str], Optional[int]]] = (
                (None, 0),
                ("", 0),
                ("0", 0),
                ("1", 1),
                ("2", None),
                ("true", None),
                ("01", None),
                ("yes", None),
                (" 1", None),
                ("1 ", None),
                ("-1", None),
                ("false", None),
                ("10", None),
            )
            for raw_val, expected in env_cases:
                env = dict(os.environ)
                if raw_val is None:
                    env.pop("HERD_MUSA_GDN_PINGPONG", None)
                else:
                    env["HERD_MUSA_GDN_PINGPONG"] = raw_val
                pr = subprocess.run([str(bin_path), "env"], env=env, capture_output=True, text=True)
                if expected is not None:
                    self.assertEqual(
                        pr.returncode, 0, f"valid env={raw_val!r} failed: rc={pr.returncode}, err={pr.stderr}"
                    )
                    self.assertIn(f"ENV_VAL={expected}", pr.stdout, f"env={raw_val!r} wrong result: {pr.stdout}")
                else:
                    self.assertNotEqual(pr.returncode, 0, f"invalid env={raw_val!r} must abort, got rc=0")
                    self.assertEqual(
                        pr.returncode, -signal.SIGABRT,
                        f"invalid env={raw_val!r} expected SIGABRT (-6), got rc={pr.returncode}, err={pr.stderr}",
                    )
                    self.assertIn(
                        "[herd-musa] invalid HERD_MUSA_GDN_PINGPONG",
                        pr.stderr,
                        f"invalid env={raw_val!r} missing required diagnostic on stderr: {pr.stderr!r}",
                    )

    def test_o4b_dual_gpu_2bank_state_machine_0ulp_and_exits(self) -> None:
        with tempfile.TemporaryDirectory(prefix="x5p1_sim_") as td:
            bin_path = Path(td) / "x5p1_sim"
            _compile_cpp20(STATE_MACHINE_CPP, bin_path)
            pr = subprocess.run([str(bin_path)], capture_output=True, text=True)
            self.assertEqual(pr.returncode, 0, f"State-machine witness failed (rc={pr.returncode}):\n{pr.stdout}\n{pr.stderr}")
            self.assertIn("PASS_STATE_MACHINE_0ULP_ALL", pr.stdout)

    def test_o5_meta_qa_fixtures_and_scalpel_mutants(self) -> None:
        lq_clean = _make_compliant_lq_fixture()
        for style in ("A", "B"):
            gm_clean = _make_compliant_gm_fixture(style)
            errs = audit_all(gm_clean, lq_clean)
            self._assert_no_violations(errs, f"Meta-QA compliant fixture style {style}")

        gm_base = _make_compliant_gm_fixture("A")
        for row in SCALPEL_MUTANTS:
            if row.target_file == "gm":
                gm_mut = row.mutate_fn(gm_base)
                self.assertNotEqual(gm_mut, gm_base, f"Mutant {row.case_id} failed to mutate gm fixture")
                errs = audit_all(gm_mut, lq_clean)
            else:
                lq_mut = row.mutate_fn(lq_clean)
                self.assertNotEqual(lq_mut, lq_clean, f"Mutant {row.case_id} failed to mutate lq fixture")
                errs = audit_all(gm_base, lq_mut)
            rules = {v.rule for v in errs}
            self.assertIn(
                row.expected_rule,
                rules,
                f"Mutant {row.case_id} was NOT killed by `{row.expected_rule}` (got rules={sorted(rules)})",
            )

    def test_o5_upstream_clean(self) -> None:
        if not (UPSTREAM_DIR / ".git").exists():
            return
        pr = subprocess.run(["git", "-C", str(UPSTREAM_DIR), "status", "--short"], capture_output=True, text=True)
        self.assertEqual(pr.returncode, 0, pr.stderr)
        self.assertEqual(pr.stdout.strip(), "", f"third_party/upstream must remain clean:\n{pr.stdout}")


if __name__ == "__main__":
    unittest.main()
