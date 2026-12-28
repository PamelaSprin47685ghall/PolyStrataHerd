#!/usr/bin/env python3
"""Wave R1-B adversarial contract, preprocessor, C++20 host oracle, and mutant-kill tests.

Independently derived from the Slice R1-B specification:
  30L 0-KL GDN Raw-FP16 + FIXED_ROWS=1..4 + wave32 native shuffle + VerifyBatch fail-closed
  for ROCm / HIP (gfx1030) in /home/kunweiz/PolyStrataHerd-rocm.

Strictly read-only against repository sources; writes only temporary compile probes in tempfile.

Usage:
  python3 -B /home/kunweiz/PolyStrataHerd-rocm/features/leapquant-v3/tests/rocm_wave_r1b_gdn_raw_fp16_test.py -v
"""

from __future__ import annotations

import dataclasses
import math
import os
import re
import signal
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any, Sequence

WORKTREE_REPO = Path(
    os.environ.get("HERD_ROCM_WORKTREE", "/home/kunweiz/PolyStrataHerd-rocm")
).resolve()
LEAP_DIR = WORKTREE_REPO / "features" / "leapquant-v3"
HPP_PATH = LEAP_DIR / "include" / "leapquant" / "gdn_leap_gpu.hpp"
HIP_PATH = LEAP_DIR / "src" / "gdn_leap.hip"
SEAMS_Q4_PATH = LEAP_DIR / "src" / "seams_qwen4.cpp"
SEAMS_ROOT_PATH = LEAP_DIR / "src" / "seams.cpp"

# Ordered requirement specification (R1..R12) for Constrained Combinatorial Testing (CCT).
REQUIREMENTS = (
    "R1_ENV_PARSER_FAIL_CLOSED",
    "R2_INSTALL_INDEPENDENT_ACTIVATION",
    "R3_GEOMETRY_AND_BATCH_SPLIT_GUARD",
    "R4_VERIFY_BATCH_FAIL_CLOSED",
    "R5_HPP_HIP_RAW_FP16_DECLS",
    "R6_SEAMS_Q4_SEVEN_PATHS_AND_MUSA_ISOLATION",
    "R7_Q8_1_FINITE_VISIBLE_IN_HIP",
    "R8_HIP_ZERO_FORBIDDEN_INTRINSICS",
    "R9_HIP_FOUR_SEGMENTS_FIXED_ROWS_AND_WRAPPERS",
    "R10_UNIFIED_WAVE32_SHFL_HELPER_AND_ORACLE",
    "R11_MUSA_CUDA_ZERO_REGRESSION_AND_BALANCE",
    "R12_ADVERSARIAL_MUTANT_KILL_MATRIX",
)

# Algorithm G compilation-mode axis coordinates.
COMPILE_MODES: dict[str, dict[str, int]] = {
    "HIP_GFX1030_DEV": {
        "STRATA_USE_HIP": 1,
        "__HIP_PLATFORM_AMD__": 1,
        "__HIPCC__": 1,
        "__HIP_DEVICE_COMPILE__": 1,
    },
    "HIP_HOST": {
        "STRATA_USE_HIP": 1,
        "__HIP_PLATFORM_AMD__": 1,
    },
    "HIP_MINIMAL": {
        "__HIP_PLATFORM_AMD__": 1,
    },
    "MUSA_MP21_DEV": {
        "__CUDACC__": 1,
        "__MUSA_BUILD__": 1,
        "__MUSA_ARCH__": 210,
        "HERD_LEAP_CUDA": 1,
    },
    "CUDA_SM86_DEV": {
        "__CUDACC__": 1,
        "__CUDA_ARCH__": 860,
        "HERD_LEAP_CUDA": 1,
    },
}

REQUIRED_HPP_HIP_FUNCS: dict[str, int] = {
    "leap_gdn_raw_fp16_to_fp32": 5,
    "leap_gdn_fp32_to_raw_fp16": 5,
    "leap_q4_gdn_raw_fp16_decode_fused": 24,
    "leap_q4_gdn_raw_fp16_step_seqs_fused": 21,
    "leap_gdn_raw_fp16_step": 20,
}

FORBIDDEN_HIP_SHFL_SYNC_RE = re.compile(
    r"\b(__shfl(?:_xor|_down|_up)?_sync|__ballot_sync|__all_sync|__any_sync|__activemask)\b"
)
FORBIDDEN_HIP_MUSA_INTRINSIC_RE = re.compile(
    r"\b(__musa_[A-Za-z0-9_]+|__musa_barrier_slc|__musa_imma_m16n8k16_mma)\b"
)
FORBIDDEN_HIP_MUSA_MATH_RE = re.compile(
    r"(\bherd::musa_math::|herd_musa_fast_math\.cuh|<\s*mma\.h\s*>)"
)
FORBIDDEN_HIP_MTGPU_ASM_RE = re.compile(r'asm\s*(?:volatile)?\s*\([^;]*["\'][^"\']*\+R')

FORBIDDEN_HIP_WRAPPER_MUSA_CALLS = (
    "musa_gdn_mega_fused_enabled",
    "musa_gdn_pair_barrier",
    "leap_q4_gdn_raw_fp16_mega_head32_512_musa_kernel",
    "musa_gdn_split_v_mode",
    "musa_gdn_split_mega_enabled",
    "musa_gdn_split_ws",
    "launch_musa_gdn_splitv_mega",
    "launch_musa_gdn_splitv",
    "leap_q4_gdn_fp16_splitv_musa_kernel",
)

# Wave R4 unlocked O-07 fusion and Wave R18-B1 unlocked herd_imma_can_perhead128_wo
# for ROCm HIP; keep all remaining MUSA-only symbols strictly isolated.
FORBIDDEN_SEAMS_Q4_HIP_MUSA_SYMBOLS = (
    "leap_gdn_raw_fp16_prewarm_barrier",
    "leap_q4_gdn_raw_fp16_state_only_seqs4_dparity",
    "leap_q4_gdn_raw_fp16_state_only_splitv_scaled_rN",
    "g_q4_rec_pingpong_ready",
)


# ---------------------------------------------------------------------------
# Strict C/C++ comment/string sanitizer & conditional preprocessor evaluator
# ---------------------------------------------------------------------------

def strip_c_comments_and_strings(text: str, keep_strings: bool = False) -> str:
    """Replace C/C++ comments (and optionally strings/chars) with spaces, keeping line count."""
    out: list[str] = []
    i = 0
    n = len(text)
    while i < n:
        c = text[i]
        nxt = text[i + 1] if i + 1 < n else ""
        if c == "/" and nxt == "/":
            out.append("  ")
            i += 2
            while i < n and text[i] != "\n":
                out.append(" ")
                i += 1
            continue
        if c == "/" and nxt == "*":
            out.append("  ")
            i += 2
            while i < n and not (text[i] == "*" and i + 1 < n and text[i + 1] == "/"):
                out.append("\n" if text[i] == "\n" else " ")
                i += 1
            if i < n:
                out.append("  ")
                i += 2
            continue
        if not keep_strings and c in ('"', "'"):
            quote = c
            out.append(" ")
            i += 1
            while i < n:
                ch = text[i]
                if ch == "\\" and i + 1 < n:
                    out.append("  ")
                    i += 2
                    continue
                if ch == quote:
                    out.append(" ")
                    i += 1
                    break
                out.append("\n" if ch == "\n" else " ")
                i += 1
            continue
        out.append(c)
        i += 1
    return "".join(out)


class _PPExprParser:
    """Recursive-descent evaluator for C/C++ #if/#elif integer expressions."""

    _TOKEN_RE = re.compile(
        r"\s*(?:(defined)\b|(0[xX][0-9a-fA-F]+[uUlL]*|[0-9]+[uUlL]*)|([A-Za-z_][A-Za-z0-9_]*)"
        r"|(<<|>>|<=|>=|==|!=|&&|\|\||[()!~+\-*/%&^|<>?:]))"
    )

    def __init__(self, expr: str, macros: dict[str, int]) -> None:
        self.macros = macros
        self.tokens: list[tuple[str, str]] = []
        pos = 0
        while pos < len(expr):
            if expr[pos].isspace():
                pos += 1
                continue
            m = self._TOKEN_RE.match(expr, pos)
            if not m:
                raise ValueError(f"Unparseable preprocessor expression token at {expr[pos:]!r}")
            if m.group(1):
                self.tokens.append(("DEFINED", m.group(1)))
            elif m.group(2):
                self.tokens.append(("NUM", m.group(2)))
            elif m.group(3):
                self.tokens.append(("ID", m.group(3)))
            else:
                self.tokens.append(("OP", m.group(4)))
            pos = m.end()
        self.idx = 0

    def peek(self) -> tuple[str, str] | None:
        return self.tokens[self.idx] if self.idx < len(self.tokens) else None

    def eat(self, expected: str | None = None) -> tuple[str, str]:
        tok = self.peek()
        if tok is None:
            raise ValueError(f"Unexpected end of expression (expected {expected!r})")
        if expected is not None and tok[1] != expected:
            raise ValueError(f"Expected {expected!r}, got {tok!r}")
        self.idx += 1
        return tok

    def parse(self) -> int:
        val = self._ternary()
        if self.peek() is not None:
            raise ValueError(f"Trailing tokens in #if expr: {self.tokens[self.idx:]}")
        return int(val)

    def _ternary(self) -> int:
        cond = self._log_or()
        if self.peek() == ("OP", "?"):
            self.eat("?")
            t_val = self._ternary()
            self.eat(":")
            f_val = self._ternary()
            return t_val if cond else f_val
        return cond

    def _log_or(self) -> int:
        v = self._log_and()
        while self.peek() == ("OP", "||"):
            self.eat("||")
            rhs = self._log_and()
            v = int(bool(v) or bool(rhs))
        return v

    def _log_and(self) -> int:
        v = self._bit_or()
        while self.peek() == ("OP", "&&"):
            self.eat("&&")
            rhs = self._bit_or()
            v = int(bool(v) and bool(rhs))
        return v

    def _bit_or(self) -> int:
        v = self._bit_xor()
        while self.peek() == ("OP", "|"):
            self.eat("|")
            v = v | self._bit_xor()
        return v

    def _bit_xor(self) -> int:
        v = self._bit_and()
        while self.peek() == ("OP", "^"):
            self.eat("^")
            v = v ^ self._bit_and()
        return v

    def _bit_and(self) -> int:
        v = self._equality()
        while self.peek() == ("OP", "&"):
            self.eat("&")
            v = v & self._equality()
        return v

    def _equality(self) -> int:
        v = self._relational()
        while self.peek() in (("OP", "=="), ("OP", "!=")):
            op = self.eat()[1]
            rhs = self._relational()
            v = int(v == rhs) if op == "==" else int(v != rhs)
        return v

    def _relational(self) -> int:
        v = self._shift()
        while self.peek() in (("OP", "<"), ("OP", "<="), ("OP", ">"), ("OP", ">=")):
            op = self.eat()[1]
            rhs = self._shift()
            if op == "<":
                v = int(v < rhs)
            elif op == "<=":
                v = int(v <= rhs)
            elif op == ">":
                v = int(v > rhs)
            else:
                v = int(v >= rhs)
        return v

    def _shift(self) -> int:
        v = self._additive()
        while self.peek() in (("OP", "<<"), ("OP", ">>")):
            op = self.eat()[1]
            rhs = self._additive()
            v = (v << rhs) if op == "<<" else (v >> rhs)
        return v

    def _additive(self) -> int:
        v = self._multiplicative()
        while self.peek() in (("OP", "+"), ("OP", "-")):
            op = self.eat()[1]
            rhs = self._multiplicative()
            v = (v + rhs) if op == "+" else (v - rhs)
        return v

    def _multiplicative(self) -> int:
        v = self._unary()
        while self.peek() in (("OP", "*"), ("OP", "/"), ("OP", "%")):
            op = self.eat()[1]
            rhs = self._unary()
            if op == "*":
                v = v * rhs
            elif op == "/":
                v = 0 if rhs == 0 else int(v / rhs)
            else:
                v = 0 if rhs == 0 else (v % rhs)
        return v

    def _unary(self) -> int:
        tok = self.peek()
        if tok == ("OP", "!"):
            self.eat("!")
            return int(not self._unary())
        if tok == ("OP", "~"):
            self.eat("~")
            return ~self._unary()
        if tok == ("OP", "+"):
            self.eat("+")
            return +self._unary()
        if tok == ("OP", "-"):
            self.eat("-")
            return -self._unary()
        if tok and tok[0] == "DEFINED":
            self.eat()
            if self.peek() == ("OP", "("):
                self.eat("(")
                ident = self.eat()[1]
                self.eat(")")
            else:
                ident = self.eat()[1]
            return 1 if ident in self.macros else 0
        return self._primary()

    def _primary(self) -> int:
        tok = self.peek()
        if tok is None:
            raise ValueError("Unexpected end in primary")
        if tok == ("OP", "("):
            self.eat("(")
            val = self._ternary()
            self.eat(")")
            return val
        if tok[0] == "NUM":
            self.eat()
            raw = tok[1].rstrip("uUlL")
            return int(raw, 0)
        if tok[0] == "ID":
            self.eat()
            ident = tok[1]
            if self.peek() == ("OP", "("):
                # Function-like builtin macro such as __has_builtin(...): consume parens conservatively as 0.
                depth = 0
                while self.peek() is not None:
                    t = self.eat()[1]
                    if t == "(":
                        depth += 1
                    elif t == ")":
                        depth -= 1
                        if depth == 0:
                            break
                return 0
            return int(self.macros.get(ident, 0))
        raise ValueError(f"Unexpected token in primary: {tok!r}")


def preprocess_conditionals(source: str, defines: dict[str, int]) -> tuple[str, dict[str, int]]:
    """Evaluate #if/#ifdef/#ifndef/#elif/#else/#endif + simple #define/#undef.

    Returns (active_code_preserving_line_numbers, final_macros).
    Raises ValueError on unbalanced directives.
    """
    macros = dict(defines)
    cleaned = strip_c_comments_and_strings(source, keep_strings=True)
    raw_lines = source.splitlines()
    clean_lines = cleaned.splitlines()
    # Join backslash-continued directive lines while keeping line numbers aligned.
    out_lines: list[str] = [""] * len(raw_lines)
    # Stack entries: [parent_active, branch_taken, current_active, seen_else, start_lineno]
    stack: list[list[Any]] = []
    i = 0
    total = len(clean_lines)
    while i < total:
        line = clean_lines[i]
        stripped = line.lstrip()
        if stripped.startswith("#"):
            # Collect backslash-continued logical directive line.
            logical = stripped
            start_i = i
            while logical.rstrip().endswith("\\") and i + 1 < total:
                logical = logical.rstrip()[:-1] + " " + clean_lines[i + 1].lstrip()
                i += 1
            m = re.match(r"^#\s*([A-Za-z_][A-Za-z0-9_]*)\b(.*)$", logical)
            if not m:
                i += 1
                continue
            directive = m.group(1)
            rest = m.group(2).strip()
            parent_active = stack[-1][2] if stack else True

            if directive == "if":
                cond = bool(_PPExprParser(rest, macros).parse()) if parent_active else False
                stack.append([parent_active, cond, parent_active and cond, False, start_i + 1])
            elif directive == "ifdef":
                ident = rest.split()[0] if rest else ""
                cond = (ident in macros) if parent_active else False
                stack.append([parent_active, cond, parent_active and cond, False, start_i + 1])
            elif directive == "ifndef":
                ident = rest.split()[0] if rest else ""
                cond = (ident not in macros) if parent_active else False
                stack.append([parent_active, cond, parent_active and cond, False, start_i + 1])
            elif directive == "elif":
                if not stack:
                    raise ValueError(f"Line {start_i + 1}: #elif without matching #if")
                frame = stack[-1]
                if frame[3]:
                    raise ValueError(f"Line {start_i + 1}: #elif after #else")
                if frame[0] and not frame[1]:
                    cond = bool(_PPExprParser(rest, macros).parse())
                    frame[1] = cond
                    frame[2] = cond
                else:
                    frame[2] = False
            elif directive == "else":
                if not stack:
                    raise ValueError(f"Line {start_i + 1}: #else without matching #if")
                frame = stack[-1]
                if frame[3]:
                    raise ValueError(f"Line {start_i + 1}: duplicate #else")
                frame[3] = True
                frame[2] = frame[0] and not frame[1]
                frame[1] = True
            elif directive == "endif":
                if not stack:
                    raise ValueError(f"Line {start_i + 1}: #endif without matching #if")
                stack.pop()
            elif directive == "define" and parent_active:
                dm = re.match(r"^([A-Za-z_][A-Za-z0-9_]*)(.*)$", rest)
                if dm and not dm.group(2).startswith("("):
                    name = dm.group(1)
                    val_s = dm.group(2).strip()
                    if not val_s:
                        macros[name] = 1
                    else:
                        try:
                            macros[name] = int(val_s.rstrip("uUlL"), 0)
                        except ValueError:
                            macros[name] = 1
                out_lines[start_i] = raw_lines[start_i]
            elif directive == "undef" and parent_active:
                ident = rest.split()[0] if rest else ""
                macros.pop(ident, None)
                out_lines[start_i] = raw_lines[start_i]
            elif parent_active:
                # Keep active #include / #pragma / #error lines visible for auditing.
                for k in range(start_i, i + 1):
                    out_lines[k] = raw_lines[k]
            i += 1
            continue

        if not stack or stack[-1][2]:
            out_lines[i] = raw_lines[i]
        i += 1

    if stack:
        unclosed = [f"line {f[4]}" for f in stack]
        raise ValueError(f"Unclosed conditional directive(s): {', '.join(unclosed)}")
    return "\n".join(out_lines), macros


# ---------------------------------------------------------------------------
# C++ extraction helpers (brace-balanced function & declaration inspection)
# ---------------------------------------------------------------------------

def extract_function_block(text: str, name: str) -> str | None:
    """Return full signature + brace-balanced body of function `name` (or None)."""
    clean = strip_c_comments_and_strings(text, keep_strings=False)
    pat = re.compile(rf"\b{re.escape(name)}\s*\(")
    for m in pat.finditer(clean):
        # Walk backwards to start of declaration line.
        line_start = text.rfind("\n", 0, m.start()) + 1
        # Find matching ')' for parameter list.
        i = m.end() - 1
        pdepth = 0
        while i < len(clean):
            ch = clean[i]
            if ch == "(":
                pdepth += 1
            elif ch == ")":
                pdepth -= 1
                if pdepth == 0:
                    i += 1
                    break
            i += 1
        else:
            continue
        # Skip trailing qualifiers (const, noexcept, -> ret) until '{' or ';'.
        while i < len(clean) and clean[i] not in "{;":
            i += 1
        if i >= len(clean) or clean[i] != "{":
            continue
        bdepth = 0
        j = i
        while j < len(clean):
            if clean[j] == "{":
                bdepth += 1
            elif clean[j] == "}":
                bdepth -= 1
                if bdepth == 0:
                    return text[line_start : j + 1]
            j += 1
    return None


def find_decl_or_def_param_counts(text: str, func_name: str, want_body: bool) -> list[int]:
    """Return parameter counts for declarations (want_body=False) or definitions (want_body=True)."""
    clean = strip_c_comments_and_strings(text, keep_strings=False)
    counts: list[int] = []
    pat = re.compile(rf"\b(?:void|bool|int|float|std::size_t|size_t)\s+{re.escape(func_name)}\s*\(")
    for m in pat.finditer(clean):
        i = m.end()
        depth = 1
        start = i
        while i < len(clean) and depth > 0:
            if clean[i] == "(":
                depth += 1
            elif clean[i] == ")":
                depth -= 1
            i += 1
        if depth != 0:
            continue
        param_str = clean[start : i - 1].strip()
        tail = clean[i:]
        m_end = re.match(r"[\sA-Za-z0-9_:<>]*([;{])", tail)
        if not m_end:
            continue
        has_body = m_end.group(1) == "{"
        if has_body != want_body:
            continue
        if not param_str or param_str == "void":
            counts.append(0)
        else:
            # Count top-level commas (outside angle/paren brackets).
            top_commas = 0
            b = 0
            for ch in param_str:
                if ch in "(<":
                    b += 1
                elif ch in ")>":
                    b = max(0, b - 1)
                elif ch == "," and b == 0:
                    top_commas += 1
            counts.append(top_commas + 1)
    return counts


# ---------------------------------------------------------------------------
# Modular rule auditor (reused verbatim by live tests AND mutant-kill matrix)
# ---------------------------------------------------------------------------

@dataclasses.dataclass(frozen=True)
class AuditBundle:
    hpp_src: str
    hip_src: str
    seams_q4_src: str
    seams_root_src: str | None = None


def audit_r1b_contract(bundle: AuditBundle) -> dict[str, list[str]]:
    """Run all Slice R1-B static/preprocessor rules and return {rule_id: [violations]}."""
    violations: dict[str, list[str]] = {}

    def fail(rule_id: str, msg: str) -> None:
        violations.setdefault(rule_id, []).append(msg)

    # ---- Preprocessor balance across ALL 5 compile modes ----
    expanded: dict[str, dict[str, str]] = {}
    for fname, src in (
        ("hpp", bundle.hpp_src),
        ("hip", bundle.hip_src),
        ("seams_q4", bundle.seams_q4_src),
    ):
        expanded[fname] = {}
        for mode_name, macros in COMPILE_MODES.items():
            try:
                text, _ = preprocess_conditionals(src, macros)
                expanded[fname][mode_name] = text
            except ValueError as exc:
                fail("R11_PP_BALANCE", f"{fname} [{mode_name}]: {exc}")
                expanded[fname][mode_name] = ""

    hpp_hip = expanded["hpp"]["HIP_HOST"]
    hip_dev = expanded["hip"]["HIP_GFX1030_DEV"]
    hip_host = expanded["hip"]["HIP_HOST"]
    hip_min = expanded["hip"]["HIP_MINIMAL"]
    seams_hip = expanded["seams_q4"]["HIP_HOST"]
    seams_musa = expanded["seams_q4"]["MUSA_MP21_DEV"]
    hip_musa = expanded["hip"]["MUSA_MP21_DEV"]
    hpp_musa = expanded["hpp"]["MUSA_MP21_DEV"]

    # ---- R1: HERD_ROCM_GDN_RAW_FP16 strict fail-closed parser ----
    seams_hip_nocomment = strip_c_comments_and_strings(seams_hip, keep_strings=True)
    if '"HERD_ROCM_GDN_RAW_FP16"' not in seams_hip_nocomment:
        fail("R1_ENV_PARSER_FAIL_CLOSED", "seams_qwen4.cpp [HIP] does not read HERD_ROCM_GDN_RAW_FP16")
    else:
        # Locate the function that calls getenv("HERD_ROCM_GDN_RAW_FP16").
        env_idx = seams_hip_nocomment.find('"HERD_ROCM_GDN_RAW_FP16"')
        fn_match = None
        for m in re.finditer(r"\bbool\s+([A-Za-z_][A-Za-z0-9_]*)\s*\([^)]*\)\s*(?:noexcept)?\s*\{", seams_hip):
            if m.start() < env_idx:
                fn_match = m
        if not fn_match:
            fail("R1_ENV_PARSER_FAIL_CLOSED", "Could not locate parser function around HERD_ROCM_GDN_RAW_FP16")
        else:
            env_fn_body = extract_function_block(seams_hip, fn_match.group(1)) or ""
            # Must reject invalid values via stderr + abort(), and must check exact string equality ("0"/"1"),
            # NOT lax prefix check `v[0] == '1'` without checking `v[1] == '\0'` or `strcmp`.
            has_abort = bool(re.search(r"\b(?:std::)?abort\s*\(\s*\)", env_fn_body))
            has_stderr = "stderr" in env_fn_body
            has_exact_zero = (
                bool(re.search(r'strcmp\s*\([^,]+,\s*"0"\s*\)\s*==\s*0', env_fn_body))
                or bool(re.search(r'==\s*"0"', env_fn_body))
                or bool(re.search(r"\[\s*0\s*\]\s*==\s*'0'\s*&&[^;]*\[\s*1\s*\]\s*==\s*'\\0'", env_fn_body))
            )
            has_exact_one = (
                bool(re.search(r'strcmp\s*\([^,]+,\s*"1"\s*\)\s*==\s*0', env_fn_body))
                or bool(re.search(r'==\s*"1"', env_fn_body))
                or bool(re.search(r"\[\s*0\s*\]\s*==\s*'1'\s*&&[^;]*\[\s*1\s*\]\s*==\s*'\\0'", env_fn_body))
            )
            if not (has_abort and has_stderr):
                fail("R1_ENV_PARSER_FAIL_CLOSED", "HERD_ROCM_GDN_RAW_FP16 parser lacks fail-closed stderr + abort()")
            if not (has_exact_zero and has_exact_one):
                fail(
                    "R1_ENV_PARSER_FAIL_CLOSED",
                    "HERD_ROCM_GDN_RAW_FP16 parser must validate exact '0' and '1' strings (not lax v[0]=='1')",
                )

    # ---- R2: install_qwen4_seams() independent HIP activation ----
    install_body = extract_function_block(seams_hip, "install_qwen4_seams")
    if not install_body:
        fail("R2_INSTALL_INDEPENDENT_ACTIVATION", "install_qwen4_seams() missing in HIP mode")
    else:
        install_clean = strip_c_comments_and_strings(install_body, keep_strings=True)
        # Must check BOTH parse_config_from_env().enabled AND the ROCm raw_fp16 env switch
        # so that HERD_ROCM_GDN_RAW_FP16=1 activates seams without requiring HERD_LEAP=1,
        # while both off returns 0.
        if re.search(r"if\s*\(\s*!\s*herd::leapquant::parse_config_from_env\s*\(\s*\)\.enabled\s*\)\s*return\s+0\s*;", install_clean):
            fail(
                "R2_INSTALL_INDEPENDENT_ACTIVATION",
                "install_qwen4_seams() still gates exclusively on HERD_LEAP (blocks HERD_ROCM_GDN_RAW_FP16=1 alone)",
            )
        if not ("return 0;" in install_clean and "parse_config_from_env" in install_clean):
            fail(
                "R2_INSTALL_INDEPENDENT_ACTIVATION",
                "install_qwen4_seams() must still return 0 when both HERD_LEAP and HERD_ROCM_GDN_RAW_FP16 are disabled",
            )

    # ---- R2b (cross-file integration gate): seams.cpp outer register_seams / preflight ----
    if bundle.seams_root_src is not None:
        root_hip, _ = preprocess_conditionals(bundle.seams_root_src, COMPILE_MODES["HIP_HOST"])
        reg_body = extract_function_block(root_hip, "register_seams") or ""
        reg_clean = strip_c_comments_and_strings(reg_body, keep_strings=True)
        m_gate = re.search(r"if\s*\(\s*!\s*leap_cfg\s*\(\s*\)\.enabled\s*\)\s*\{([^}]*)\}", reg_clean, re.S)
        if m_gate:
            gb = m_gate.group(1)
            ret0_pos = gb.find("return 0;")
            inst_pos = gb.find("install_qwen4_seams")
            if ret0_pos >= 0 and (inst_pos < 0 or inst_pos > ret0_pos):
                fail(
                    "R2B_SEAMS_ROOT_OUTER_GATE",
                    "features/leapquant-v3/src/seams.cpp::register_seams() returns 0 before calling "
                    "install_qwen4_seams() when HERD_LEAP is unset (end-to-end HERD_ROCM_GDN_RAW_FP16=1 alone is unreachable)",
                )

    # ---- R3: raw_fp16 geometry & batch/split guard ----
    raw_fn_body = (
        extract_function_block(seams_hip, "gdn_raw_fp16_enabled")
        or extract_function_block(seams_hip, "musa_gdn_raw_fp16_enabled")
        or ""
    )
    if not raw_fn_body:
        fail("R3_BATCH_SPLIT_GUARD", "Could not locate gdn_raw_fp16_enabled / musa_gdn_raw_fp16_enabled in HIP mode")
    else:
        rc = strip_c_comments_and_strings(raw_fn_body, keep_strings=False)
        required_guards = [
            ("s_dim_ == herd::leapquant::kHeadDim", r"s_dim_\s*==\s*(?:herd::leapquant::)?kHeadDim"),
            ("v_heads_ >= 16", r"v_heads_\s*>=\s*16"),
            ("k_heads_ > 0", r"k_heads_\s*>\s*0"),
            ("v_heads_ % k_heads_ == 0", r"v_heads_\s*%\s*(?:[A-Za-z_][A-Za-z0-9_]*->)?k_heads_\s*==\s*0"),
            ("opt_.batch <= 16", r"opt_\.batch\s*<=\s*16"),
            ("batch<=1 || split_", r"opt_\.batch\s*<=\s*1\s*\|\|\s*(?:[A-Za-z_][A-Za-z0-9_]*->)?split_"),
        ]
        for label, pat in required_guards:
            if not re.search(pat, rc):
                fail("R3_BATCH_SPLIT_GUARD", f"raw_fp16 geometry/batch guard missing `{label}` in HIP mode")

    # ---- R4: prepare_batch_verifier / prepare_batch_verifier_v2 fail-closed on raw_fp16 ----
    for vfn, rule_id in (
        ("prepare_batch_verifier", "R4_VERIFY_BATCH_V1_GUARD"),
        ("prepare_batch_verifier_v2", "R4_VERIFY_BATCH_V2_GUARD"),
    ):
        vbody = extract_function_block(seams_hip, vfn)
        if not vbody:
            fail(rule_id, f"{vfn} missing in HIP mode")
            continue
        vc = strip_c_comments_and_strings(vbody, keep_strings=False)
        # Guard must check raw_fp16 enabled on &e and call abort() BEFORE touching host[]/copy2/prepare_batch_verifier.
        m_guard = re.search(
            r"(?:gdn_raw_fp16_enabled|musa_gdn_raw_fp16_enabled)\s*\(\s*&e\s*\)[\s\S]{0,220}?(?:std::)?abort\s*\(\s*\)",
            vc,
        )
        if not m_guard:
            fail(rule_id, f"{vfn} lacks fail-closed abort() guard when raw_fp16 is active")
        else:
            first_mut = min(
                [p for p in (vc.find("copy2("), vc.find("host["), vc.find("set_batch_verifier_state(")) if p != -1]
                or [len(vc)]
            )
            if m_guard.start() > first_mut:
                fail(rule_id, f"{vfn} raw_fp16 fail-closed guard runs AFTER state mutation/copy2")

    # ---- R5: gdn_leap_gpu.hpp HIP declarations ----
    hpp_hip_clean = strip_c_comments_and_strings(hpp_hip, keep_strings=False)
    if not re.search(r"constexpr\s+std::size_t\s+kRawFp16HeadFloats\s*=\s*kHeadDim\s*\*\s*kHeadDim\s*/\s*2\s*;", hpp_hip_clean):
        fail("R5_HPP_HIP_DECLS", "kRawFp16HeadFloats missing or wrong formula in gdn_leap_gpu.hpp [HIP]")
    for fn, expected_arity in REQUIRED_HPP_HIP_FUNCS.items():
        arities = find_decl_or_def_param_counts(hpp_hip, fn, want_body=False)
        if expected_arity not in arities:
            fail(
                "R5_HPP_HIP_DECLS",
                f"gdn_leap_gpu.hpp [HIP] missing declaration `{fn}` with {expected_arity} params (found {arities})",
            )

    # ---- R6: seams_qwen4.cpp 7 raw_fp16 paths active in HIP + MUSA-only symbols isolated ----
    q4_floats_body = extract_function_block(seams_hip, "q4_layer_gdn_floats") or ""
    if "kRawFp16HeadFloats" not in strip_c_comments_and_strings(q4_floats_body):
        fail("R6_Q4_LAYER_GDN_FLOATS", "q4_layer_gdn_floats() does not return kRawFp16HeadFloats in HIP mode")

    gdn_body = extract_function_block(seams_hip, "gdn") or ""
    gdn_clean = strip_c_comments_and_strings(gdn_body, keep_strings=False)
    # Count required raw_fp16 call sites in gdn() under HIP:
    # 1x decode_fused, 1x step_seqs_fused, >=3x raw_fp16_step (non-packed seqs, >kMax fallback, tail),
    # 1x raw_fp16_to_fp32 + 1x fp32_to_raw_fp16 (prefill n>=32).
    required_gdn_calls = (
        ("leap_q4_gdn_raw_fp16_decode_fused", 1),
        ("leap_q4_gdn_raw_fp16_step_seqs_fused", 1),
        ("leap_gdn_raw_fp16_step", 3),
        ("leap_gdn_raw_fp16_to_fp32", 1),
        ("leap_gdn_fp32_to_raw_fp16", 1),
    )
    for callee, min_cnt in required_gdn_calls:
        cnt = len(re.findall(rf"\b{re.escape(callee)}\s*\(", gdn_clean))
        if cnt < min_cnt:
            fail(
                "R6_SEAMS_Q4_PATHS",
                f"seams_qwen4.cpp::gdn() [HIP] calls `{callee}` {cnt} time(s), expected >= {min_cnt}",
            )

    seams_hip_nostr = strip_c_comments_and_strings(seams_hip, keep_strings=False)
    for forbidden_sym in FORBIDDEN_SEAMS_Q4_HIP_MUSA_SYMBOLS:
        if re.search(rf"\b{re.escape(forbidden_sym)}\b", seams_hip_nostr):
            fail(
                "R6_MUSA_ONLY_ISOLATION",
                f"seams_qwen4.cpp [HIP] leaks MUSA-only symbol `{forbidden_sym}`",
            )

    # ---- R7: gdn_leap.hip #include <strata/kernels/q8_1_finite.hpp> visible in HIP ----
    if not re.search(r"#\s*include\s*<strata/kernels/q8_1_finite\.hpp>", hip_dev):
        fail("R7_Q8_1_FINITE_IN_HIP", "gdn_leap.hip [HIP] missing active `#include <strata/kernels/q8_1_finite.hpp>`")
    else:
        inc_pos = re.search(r"#\s*include\s*<strata/kernels/q8_1_finite\.hpp>", hip_dev).start()
        use_m = re.search(r"\bq8_1_finite\b|\bq8_1_quant\b", strip_c_comments_and_strings(hip_dev))
        if use_m and inc_pos > use_m.start():
            fail("R7_Q8_1_FINITE_IN_HIP", "q8_1_finite.hpp included AFTER first use in gdn_leap.hip [HIP]")

    # ---- R8: gdn_leap.hip ZERO forbidden CUDA/MUSA intrinsics across all 3 HIP modes ----
    for mode_name, hip_text in (
        ("HIP_GFX1030_DEV", hip_dev),
        ("HIP_HOST", hip_host),
        ("HIP_MINIMAL", hip_min),
    ):
        nostr = strip_c_comments_and_strings(hip_text, keep_strings=False)
        keepstr = strip_c_comments_and_strings(hip_text, keep_strings=True)
        m_shfl = FORBIDDEN_HIP_SHFL_SYNC_RE.search(nostr)
        if m_shfl:
            ln = nostr[: m_shfl.start()].count("\n") + 1
            fail("R8_FORBIDDEN_SHFL_SYNC", f"gdn_leap.hip:{ln} [{mode_name}] forbidden `{m_shfl.group(1)}`")
        m_musa = FORBIDDEN_HIP_MUSA_INTRINSIC_RE.search(nostr)
        if m_musa:
            ln = nostr[: m_musa.start()].count("\n") + 1
            fail("R8_FORBIDDEN_MUSA_INTRINSIC", f"gdn_leap.hip:{ln} [{mode_name}] forbidden `{m_musa.group(1)}`")
        m_math = FORBIDDEN_HIP_MUSA_MATH_RE.search(keepstr)
        if m_math:
            ln = keepstr[: m_math.start()].count("\n") + 1
            fail("R8_FORBIDDEN_MUSA_MATH", f"gdn_leap.hip:{ln} [{mode_name}] forbidden `{m_math.group(1)}`")
        m_asm = FORBIDDEN_HIP_MTGPU_ASM_RE.search(keepstr)
        if m_asm:
            ln = keepstr[: m_asm.start()].count("\n") + 1
            fail("R8_FORBIDDEN_MTGPU_ASM", f"gdn_leap.hip:{ln} [{mode_name}] forbidden MTGPU +R asm")

    # ---- R9: gdn_leap.hip 4 raw_fp16 segments + FIXED_ROWS=1..4 + clean HIP host wrappers ----
    hip_dev_nostr = strip_c_comments_and_strings(hip_dev, keep_strings=False)
    required_hip_kernels = (
        "leap_q4_conv_l2_gates_shfl_musa_kernel",
        "leap_q4_conv_l2_gates_shfl_window_musa_kernel",
        "leap_gdn_raw_fp16_to_fp32_musa_kernel",
        "leap_gdn_fp32_to_raw_fp16_musa_kernel",
        "leap_q4_gdn_raw_fp16_head32_512_musa_body",
        "leap_q4_gdn_raw_fp16_head32_512_musa_kernel",
        "leap_q4_gdn_fp16_head32_512_seqs4_musa_kernel",
        "leap_q4_gdn_fp16_head32_512_seqs8_musa_kernel",
        "leap_q4_conv_norm_gates_seqs4_kernel",
        "leap_q4_conv_norm_gates_seqs8_kernel",
    )
    for kname in required_hip_kernels:
        if not extract_function_block(hip_dev, kname):
            fail("R9_HIP_KERNELS_MISSING", f"gdn_leap.hip [HIP] missing kernel `{kname}`")

    # Verify FIXED_ROWS=1..4 support inside head32_512 kernel.
    h32_body = extract_function_block(hip_dev, "leap_q4_gdn_raw_fp16_head32_512_musa_kernel") or ""
    if h32_body:
        h32_c = strip_c_comments_and_strings(h32_body, keep_strings=False)
        if not re.search(r"FIXED_ROWS\s*>=\s*1\s*&&\s*FIXED_ROWS\s*<=\s*4", h32_c):
            fail("R9_FIXED_ROWS_1_4", "head32_512_musa_kernel [HIP] missing FIXED_ROWS 1..4 static_assert")

    # Verify all 5 host wrappers exist with exact matching arity and ZERO calls to MUSA-only mega/split symbols.
    for wname, expected_arity in REQUIRED_HPP_HIP_FUNCS.items():
        arities = find_decl_or_def_param_counts(hip_dev, wname, want_body=True)
        if expected_arity not in arities:
            fail(
                "R9_HIP_WRAPPER_ARITY",
                f"gdn_leap.hip [HIP] missing host wrapper `{wname}` with {expected_arity} params (found {arities})",
            )
            continue
        wbody = extract_function_block(hip_dev, wname) or ""
        wclean = strip_c_comments_and_strings(wbody, keep_strings=False)
        for bad_call in FORBIDDEN_HIP_WRAPPER_MUSA_CALLS:
            if re.search(rf"\b{re.escape(bad_call)}\b", wclean):
                fail(
                    "R9_HIP_WRAPPER_MUSA_LEAK",
                    f"gdn_leap.hip [HIP] wrapper `{wname}` calls MUSA-only `{bad_call}`",
                )

    # ---- R10: Unified wave32 shuffle helpers (xor32 + down32) ----
    for hname, hip_builtin, cuda_builtin in (
        ("leap_shfl_xor32", "__shfl_xor", "__shfl_xor_sync"),
        ("leap_shfl_down32", "__shfl_down", "__shfl_down_sync"),
    ):
        h_hip = extract_function_block(hip_dev, hname)
        h_musa = extract_function_block(hip_musa, hname)
        if not h_hip:
            fail("R10_SHFL_HELPER_MISSING", f"gdn_leap.hip [HIP] missing unified helper `{hname}`")
        else:
            hc = strip_c_comments_and_strings(h_hip, keep_strings=False)
            if not re.search(rf"\b{hip_builtin}\s*\([^,]+,\s*[^,]+,\s*32\s*\)", hc):
                fail(
                    "R10_SHFL_HELPER_WIDTH_32",
                    f"`{hname}` [HIP] must call `{hip_builtin}(v, off, 32)` with exact wave32 width=32",
                )
        if not h_musa:
            fail("R10_SHFL_HELPER_MISSING", f"gdn_leap.hip [MUSA/CUDA] missing unified helper `{hname}`")
        else:
            mc = strip_c_comments_and_strings(h_musa, keep_strings=False)
            if not re.search(rf"\b{cuda_builtin}\s*\(\s*0xffffffffu?\s*,", mc):
                fail(
                    "R10_SHFL_HELPER_CUDA_SYNC",
                    f"`{hname}` [MUSA/CUDA] must call `{cuda_builtin}(0xffffffffu, ...)`",
                )

    # Confirm unified helper is actually invoked in raw_fp16 kernels AND ple_block_sum_256.
    if "leap_shfl_xor32(" not in hip_dev_nostr:
        fail("R10_SHFL_HELPER_UNUSED", "leap_shfl_xor32() is never called in HIP-expanded gdn_leap.hip")
    ple_body = extract_function_block(hip_dev, "ple_block_sum_256") or ""
    if ple_body and "leap_shfl_xor32(" not in ple_body and "ple_shfl_xor32(" not in ple_body:
        fail("R10_SHFL_HELPER_UNUSED", "ple_block_sum_256 [HIP] does not call wave32 shuffle helper")

    # ---- R11: MUSA & CUDA zero-regression checks ----
    hip_musa_nostr = strip_c_comments_and_strings(hip_musa, keep_strings=False)
    for musa_sym in (
        "__musa_barrier_slc",
        "__musa_imma_m16n8k16_mma",
        "leap_q4_gdn_raw_fp16_mega_head32_512_musa_kernel",
        "leap_gdn_raw_fp16_prewarm_barrier",
    ):
        if musa_sym not in hip_musa_nostr:
            fail("R11_MUSA_REGRESSION", f"gdn_leap.hip [MUSA] lost `{musa_sym}`")
    if "leap_gdn_raw_fp16_prewarm_barrier" not in hpp_musa:
        fail("R11_MUSA_REGRESSION", "gdn_leap_gpu.hpp [MUSA] lost leap_gdn_raw_fp16_prewarm_barrier")
    if "musa_gdn_skip_wo_q8" not in seams_musa or "g_q4_rec_pingpong_ready" not in seams_musa:
        fail("R11_MUSA_REGRESSION", "seams_qwen4.cpp [MUSA] lost MUSA-only paths")

    return violations


# ---------------------------------------------------------------------------
# Strict IEEE-754 binary32 Wave32 shuffle simulator (for R10)
# ---------------------------------------------------------------------------

def f32(x: float) -> float:
    return struct.unpack("<f", struct.pack("<f", float(x)))[0]


def f32_bits(x: float) -> int:
    return struct.unpack("<I", struct.pack("<f", float(x)))[0]


def sim_shfl_xor(lanes: Sequence[float], offset: int, width: int = 32) -> list[float]:
    assert len(lanes) == 32 and width in (2, 4, 8, 16, 32)
    out = [0.0] * 32
    for tid in range(32):
        base = (tid // width) * width
        sub = tid % width
        src = base + (sub ^ offset)
        out[tid] = f32(lanes[src]) if src < base + width else f32(lanes[tid])
    return out


def sim_shfl_down(lanes: Sequence[float], offset: int, width: int = 32) -> list[float]:
    assert len(lanes) == 32 and width in (2, 4, 8, 16, 32)
    out = [0.0] * 32
    for tid in range(32):
        base = (tid // width) * width
        sub = tid % width
        src = base + sub + offset
        out[tid] = f32(lanes[src]) if (sub + offset) < width else f32(lanes[tid])
    return out


def sim_wave32_xor_reduce_sum(lanes: Sequence[float], sub_width: int = 32) -> list[float]:
    cur = [f32(x) for x in lanes]
    off = sub_width // 2
    while off > 0:
        peer = sim_shfl_xor(cur, off, 32)
        cur = [f32(a + b) for a, b in zip(cur, peer)]
        off //= 2
    return cur


def sim_wave32_down_reduce_sum(lanes: Sequence[float], sub_width: int = 32) -> list[float]:
    cur = [f32(x) for x in lanes]
    off = sub_width // 2
    while off > 0:
        peer = sim_shfl_down(cur, off, 32)
        cur = [f32(a + b) for a, b in zip(cur, peer)]
        off //= 2
    return cur


# ---------------------------------------------------------------------------
# Reference compliant synthetic bundle (used for 16/16 mutant-kill self-proof)
# ---------------------------------------------------------------------------

def build_compliant_reference_bundle() -> AuditBundle:
    """Minimal self-contained bundle satisfying every Slice R1-B rule cleanly."""
    hpp = """
#pragma once
#include <cstddef>
#include <cstdint>
namespace herd::leapquant {
constexpr int kHeadDim = 128;
struct SeqBatch {};
#if defined(__MUSA_BUILD__) || defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
constexpr std::size_t kRawFp16HeadFloats = kHeadDim * kHeadDim / 2;
void leap_gdn_raw_fp16_to_fp32(const float* a, float* b, int c, int d, void* e);
void leap_gdn_fp32_to_raw_fp16(const float* a, float* b, int c, int d, void* e);
void leap_q4_gdn_raw_fp16_decode_fused(
    const float* a1, const float* a2, const float* a3, float* a4, float* a5, float* a6,
    float* a7, const float* a8, const float* a9, float* a10, const float* a11, float* a12,
    void* a13, int a14, int a15, int a16, int a17, float a18, void* a19, float* a20,
    float* a21, std::size_t a22, unsigned a23, bool a24);
void leap_q4_gdn_raw_fp16_step_seqs_fused(
    const float* a1, const float* a2, const float* a3, float* const* a4, float* const* a5,
    float* a6, float* a7, float* a8, const float* a9, const float* a10, const SeqBatch& a11,
    const float* a12, float* a13, int a14, int a15, int a16, int a17, float a18, void* a19,
    bool a20, void* a21 = nullptr);
void leap_gdn_raw_fp16_step(
    float* a1, float* a2, float* a3, const float* a4, const float* a5, float* a6,
    const float* a7, const float* a8, float* a9, int a10, int a11, int a12, int a13,
    float a14, void* a15, float* a16, std::size_t a17, unsigned a18, bool a19,
    void* a20 = nullptr);
#endif
#if defined(__MUSA_BUILD__)
void leap_gdn_raw_fp16_prewarm_barrier(int k_heads, void* stream = nullptr);
#endif
}
"""
    hip = """
#include "leapquant/gdn_leap_gpu.hpp"
#if defined(__CUDACC__)
#if defined(__MUSA_BUILD__)
#include <mma.h>
#include "herd_musa_fast_math.cuh"
#endif
#endif
#if !defined(__MUSA_BUILD__)
#define STRATA_Q81_FASTMATH_DIV 1
#endif
#include <strata/kernels/q8_1_finite.hpp>

template <typename T>
__device__ __forceinline__ T leap_shfl_xor32(T v, int off) {
#if defined(__CUDACC__)
    return __shfl_xor_sync(0xffffffffu, v, off);
#else
    return __shfl_xor(v, off, 32);
#endif
}

template <typename T>
__device__ __forceinline__ T leap_shfl_down32(T v, int off) {
#if defined(__CUDACC__)
    return __shfl_down_sync(0xffffffffu, v, off);
#else
    return __shfl_down(v, off, 32);
#endif
}

#if defined(__MUSA_BUILD__) || defined(__HIP_PLATFORM_AMD__)
template <bool InitHead>
__global__ void leap_q4_conv_l2_gates_shfl_musa_kernel(float v) {
    v += leap_shfl_xor32(v, 16);
}
template <bool InitHead>
__global__ void leap_q4_conv_l2_gates_shfl_window_musa_kernel(float v) {
    v += leap_shfl_down32(v, 16);
}
__global__ void leap_gdn_raw_fp16_to_fp32_musa_kernel() {}
__global__ void leap_gdn_fp32_to_raw_fp16_musa_kernel() {}
template <bool INLINE_L2_QK, bool WRITE_Q8, bool EXACT_SQRT = false, int FIXED_ROWS = 0>
__device__ void leap_q4_gdn_raw_fp16_head32_512_musa_body(float v) {
    v += leap_shfl_xor32(v, 1);
    (void)q8_1_finite(v);
}
template <bool USE_SEQS, bool INLINE_L2_QK = false, bool WRITE_Q8 = false, int FIXED_ROWS = 0>
__global__ void leap_q4_gdn_raw_fp16_head32_512_musa_kernel() {
    static_assert(FIXED_ROWS == 0 || ((FIXED_ROWS >= 1 && FIXED_ROWS <= 4) && !USE_SEQS && INLINE_L2_QK && !WRITE_Q8),
                  "FIXED_ROWS requires single-sequence inline-L2 no-Q8 rows 1..4");
    leap_q4_gdn_raw_fp16_head32_512_musa_body<INLINE_L2_QK, WRITE_Q8, false, FIXED_ROWS>(1.0f);
}
__global__ void leap_q4_gdn_fp16_head32_512_seqs4_musa_kernel() {}
__global__ void leap_q4_gdn_fp16_head32_512_seqs8_musa_kernel() {}
__global__ void leap_q4_conv_norm_gates_seqs4_kernel() {}
__global__ void leap_q4_conv_norm_gates_seqs8_kernel() {}
#endif

#if defined(__MUSA_BUILD__)
__global__ void leap_q4_gdn_raw_fp16_mega_head32_512_musa_kernel() {
    __musa_barrier_slc();
}
void leap_wy_imma() { __musa_imma_m16n8k16_mma(); }
void leap_gdn_raw_fp16_prewarm_barrier(int, void*) {}
#endif

__device__ float ple_block_sum_256(float v, float* part) {
    v += leap_shfl_xor32(v, 16);
    part[0] = v;
    __syncthreads();
    return part[0];
}

#if defined(__MUSA_BUILD__) || defined(__HIP_PLATFORM_AMD__)
void leap_gdn_raw_fp16_to_fp32(const float* a, float* b, int c, int d, void* e) {
    (void)a; (void)b; (void)c; (void)d; (void)e;
}
void leap_gdn_fp32_to_raw_fp16(const float* a, float* b, int c, int d, void* e) {
    (void)a; (void)b; (void)c; (void)d; (void)e;
}
void leap_q4_gdn_raw_fp16_decode_fused(
    const float* a1, const float* a2, const float* a3, float* a4, float* a5, float* a6,
    float* a7, const float* a8, const float* a9, float* a10, const float* a11, float* a12,
    void* a13, int a14, int a15, int a16, int a17, float a18, void* a19, float* a20,
    float* a21, std::size_t a22, unsigned a23, bool a24) {
#if defined(__MUSA_BUILD__)
    if (musa_gdn_mega_fused_enabled()) { (void)musa_gdn_pair_barrier(a16, a19); }
#endif
    (void)a1;(void)a2;(void)a3;(void)a4;(void)a5;(void)a6;(void)a7;(void)a8;(void)a9;(void)a10;(void)a11;(void)a12;
    (void)a13;(void)a14;(void)a15;(void)a16;(void)a17;(void)a18;(void)a19;(void)a20;(void)a21;(void)a22;(void)a23;(void)a24;
}
void leap_q4_gdn_raw_fp16_step_seqs_fused(
    const float* a1, const float* a2, const float* a3, float* const* a4, float* const* a5,
    float* a6, float* a7, float* a8, const float* a9, const float* a10, const SeqBatch& a11,
    const float* a12, float* a13, int a14, int a15, int a16, int a17, float a18, void* a19,
    bool a20, void* a21) {
    (void)a1;(void)a2;(void)a3;(void)a4;(void)a5;(void)a6;(void)a7;(void)a8;(void)a9;(void)a10;(void)a11;
    (void)a12;(void)a13;(void)a14;(void)a15;(void)a16;(void)a17;(void)a18;(void)a19;(void)a20;(void)a21;
}
void leap_gdn_raw_fp16_step(
    float* a1, float* a2, float* a3, const float* a4, const float* a5, float* a6,
    const float* a7, const float* a8, float* a9, int a10, int a11, int a12, int a13,
    float a14, void* a15, float* a16, std::size_t a17, unsigned a18, bool a19,
    void* a20) {
    (void)a1;(void)a2;(void)a3;(void)a4;(void)a5;(void)a6;(void)a7;(void)a8;(void)a9;(void)a10;
    (void)a11;(void)a12;(void)a13;(void)a14;(void)a15;(void)a16;(void)a17;(void)a18;(void)a19;(void)a20;
}
#endif
"""
    seams_q4 = """
#if defined(__MUSA_BUILD__)
bool musa_gdn_skip_wo_q8() { return true; }
std::atomic<bool> g_q4_rec_pingpong_ready{false};
#endif

#if defined(STRATA_USE_HIP)
bool rocm_gdn_raw_fp16_env() {
    static const bool env_on = [] {
        const char* v = std::getenv("HERD_ROCM_GDN_RAW_FP16");
        if (!v || !*v || std::strcmp(v, "0") == 0) return false;
        if (std::strcmp(v, "1") == 0) return true;
        std::fprintf(stderr, "leapquant-v3: invalid HERD_ROCM_GDN_RAW_FP16='%s'\\n", v);
        std::abort();
    }();
    return env_on;
}
#endif

bool gdn_raw_fp16_enabled(const Qwen4* e) {
#if defined(__MUSA_BUILD__)
    static const bool env_on = [] {
        const char* v = std::getenv("HERD_MUSA_GDN_RAW_FP16");
        return !(v && v[0] == '0');
    }();
#elif defined(STRATA_USE_HIP)
    const bool env_on = rocm_gdn_raw_fp16_env();
#else
    (void)e;
    return false;
#endif
#if defined(__MUSA_BUILD__) || defined(STRATA_USE_HIP)
    if (!env_on || !e) return false;
    return e->s_dim_ == herd::leapquant::kHeadDim &&
           e->v_heads_ >= 16 && e->k_heads_ > 0 &&
           (e->v_heads_ % e->k_heads_ == 0) &&
           e->opt_.batch <= 16 &&
           (e->opt_.batch <= 1 || e->split_);
#endif
}

std::size_t q4_layer_gdn_floats(const Qwen4* e) {
#if defined(__MUSA_BUILD__) || defined(STRATA_USE_HIP)
    if (gdn_raw_fp16_enabled(e)) {
        return std::size_t(3) * e->conv_dim_ + std::size_t(e->v_heads_) * herd::leapquant::kRawFp16HeadFloats;
    }
#endif
    return std::size_t(3) * e->conv_dim_ + std::size_t(e->v_heads_) * kPackedHeadFloats;
}

void gdn(Qwen4* e, Qwen4::Block& b, int n) {
    const bool raw_fp16 = gdn_raw_fp16_enabled(e);
#if defined(__MUSA_BUILD__) || defined(STRATA_USE_HIP)
    if (raw_fp16) {
        leap_q4_gdn_raw_fp16_decode_fused();
        leap_q4_gdn_raw_fp16_step_seqs_fused();
        leap_gdn_raw_fp16_step();
        leap_gdn_raw_fp16_step();
        leap_gdn_raw_fp16_to_fp32();
        leap_gdn_prefill_fp32();
        leap_gdn_fp32_to_raw_fp16();
        leap_gdn_raw_fp16_step();
    }
#endif
}

void prepare_batch_verifier(Qwen4& e, VerifyBatch* host, VerifyBatch* device,
                            const int* seqs, int slots, unsigned offers) {
    if (gdn_raw_fp16_enabled(&e)) {
        std::fprintf(stderr, "leapquant-v3: VerifyBatch incompatible with raw_fp16\\n");
        std::abort();
    }
    copy2(host, device);
}

void prepare_batch_verifier_v2(Qwen4& e, VerifyBatch* host, VerifyBatch* device,
    const int* slots, int count, std::uint32_t offers_packed) {
    if (gdn_raw_fp16_enabled(&e)) {
        std::fprintf(stderr, "leapquant-v3: VerifyBatch v2 incompatible with raw_fp16\\n");
        std::abort();
    }
    prepare_batch_verifier(e, host, device, slots, count, offers_packed);
}

int install_qwen4_seams() {
    const bool leap_on = herd::leapquant::parse_config_from_env().enabled;
#if defined(STRATA_USE_HIP)
    const bool rocm_raw = rocm_gdn_raw_fp16_env();
#else
    const bool rocm_raw = false;
#endif
    if (!leap_on && !rocm_raw) return 0;
#if defined(__MUSA_BUILD__)
    g_q4_rec_pingpong_ready.store(true, std::memory_order_release);
#endif
    return 6;
}
"""
    seams_root = """
int register_seams() {
    if (!leap_cfg().enabled && !rocm_raw_enabled()) {
        return 0;
    }
    return install_qwen4_seams();
}
"""
    return AuditBundle(hpp_src=hpp, hip_src=hip, seams_q4_src=seams_q4, seams_root_src=seams_root)


# ---------------------------------------------------------------------------
# Host C++20 compilation harness for live behavioral proof (R1, R3, R5)
# ---------------------------------------------------------------------------

def compile_and_run_cpp(code: str, extra_flags: Sequence[str] = (), env_overrides: dict[str, str | None] | None = None) -> tuple[int, str, str]:
    with tempfile.TemporaryDirectory(prefix="rocm_r1b_qa_") as td:
        src = Path(td) / "probe.cpp"
        exe = Path(td) / "probe"
        src.write_text(code, encoding="utf-8")
        comp = subprocess.run(
            ["g++", "-std=c++20", "-O2", "-Wall", "-Wextra", *extra_flags, str(src), "-o", str(exe)],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            check=False,
        )
        if comp.returncode != 0:
            raise AssertionError(f"Host C++20 probe failed to compile:\n{comp.stderr}\n--- SOURCE ---\n{code}")
        run_env = os.environ.copy()
        if env_overrides:
            for k, v in env_overrides.items():
                if v is None:
                    run_env.pop(k, None)
                else:
                    run_env[k] = v
        res = subprocess.run(
            [str(exe)],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            env=run_env,
            check=False,
        )
        return res.returncode, res.stdout, res.stderr


# ---------------------------------------------------------------------------
# Adversarial Test Suite
# ---------------------------------------------------------------------------

class WaveR1BGdnRawFp16ContractTest(unittest.TestCase):
    """Constrained Combinatorial Testing (CCT) suite for Slice R1-B."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.hpp_src = HPP_PATH.read_text(encoding="utf-8")
        cls.hip_src = HIP_PATH.read_text(encoding="utf-8")
        cls.seams_q4_src = SEAMS_Q4_PATH.read_text(encoding="utf-8")
        cls.seams_root_src = SEAMS_ROOT_PATH.read_text(encoding="utf-8")
        cls.live_bundle = AuditBundle(
            hpp_src=cls.hpp_src,
            hip_src=cls.hip_src,
            seams_q4_src=cls.seams_q4_src,
            seams_root_src=cls.seams_root_src,
        )
        cls.live_violations = audit_r1b_contract(cls.live_bundle)

    def _assert_rules_clean(self, rule_ids: Sequence[str]) -> None:
        hits = {r: self.live_violations[r] for r in rule_ids if r in self.live_violations}
        if hits:
            lines = [f"  [{r}] {m}" for r, msgs in hits.items() for m in msgs]
            self.fail("Slice R1-B contract violations:\n" + "\n".join(lines))

    # ---- Subset {R1}: HERD_ROCM_GDN_RAW_FP16 fail-closed env matrix (static + real C++20 exec) ----

    def test_r1_rocm_env_parser_fail_closed_cct_table(self) -> None:
        self._assert_rules_clean(["R1_ENV_PARSER_FAIL_CLOSED"])

        seams_hip, _ = preprocess_conditionals(self.seams_q4_src, COMPILE_MODES["HIP_HOST"])
        env_idx = seams_hip.find('"HERD_ROCM_GDN_RAW_FP16"')
        self.assertGreater(env_idx, -1, "HERD_ROCM_GDN_RAW_FP16 not found in HIP-expanded seams_qwen4.cpp")

        fn_match = None
        for m in re.finditer(r"\bbool\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(\s*\)\s*(?:noexcept)?\s*\{", seams_hip):
            if m.start() < env_idx:
                fn_match = m
        self.assertIsNotNone(fn_match, "Expected zero-arg bool parser function for HERD_ROCM_GDN_RAW_FP16")
        fn_name = fn_match.group(1)
        fn_code = extract_function_block(seams_hip, fn_name)
        self.assertIsNotNone(fn_code)

        # Strip static caching in the extracted probe copy? No — each subprocess runs once,
        # so real static init is tested faithfully in isolation!
        harness = f"""
#include <cstdio>
#include <cstdlib>
#include <cstring>
{fn_code}
int main() {{
    const bool v = {fn_name}();
    std::printf("RESULT=%d\\n", v ? 1 : 0);
    return 0;
}}
"""
        # Compact CCT table: (env_value_or_None, expected_outcome)
        # expected_outcome in {"FALSE", "TRUE", "ABORT"}
        cct_rows: list[tuple[str | None, str]] = [
            (None, "FALSE"),
            ("", "FALSE"),
            ("0", "FALSE"),
            ("1", "TRUE"),
            # Adversarial malformed / prefix-trap strings:
            ("true", "ABORT"),
            ("false", "ABORT"),
            ("2", "ABORT"),
            ("-1", "ABORT"),
            ("1 ", "ABORT"),
            (" 1", "ABORT"),
            ("01", "ABORT"),
            ("10", "ABORT"),
            ("1abc", "ABORT"),
            ("0 ", "ABORT"),
        ]
        with tempfile.TemporaryDirectory(prefix="rocm_r1b_env_") as td:
            src = Path(td) / "env_probe.cpp"
            exe = Path(td) / "env_probe"
            src.write_text(harness, encoding="utf-8")
            comp = subprocess.run(
                ["g++", "-std=c++20", "-O2", str(src), "-o", str(exe)],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                check=False,
            )
            self.assertEqual(comp.returncode, 0, f"Failed to compile extracted {fn_name}:\n{comp.stderr}")
            for raw_val, expected in cct_rows:
                with self.subTest(HERD_ROCM_GDN_RAW_FP16=raw_val, expected=expected):
                    env = os.environ.copy()
                    if raw_val is None:
                        env.pop("HERD_ROCM_GDN_RAW_FP16", None)
                    else:
                        env["HERD_ROCM_GDN_RAW_FP16"] = raw_val
                    res = subprocess.run(
                        [str(exe)],
                        stdout=subprocess.PIPE,
                        stderr=subprocess.PIPE,
                        text=True,
                        env=env,
                        check=False,
                    )
                    if expected == "ABORT":
                        aborted = (res.returncode == -signal.SIGABRT) or (res.returncode == 128 + signal.SIGABRT)
                        self.assertTrue(
                            aborted,
                            f"Value {raw_val!r} must std::abort(), got rc={res.returncode} stdout={res.stdout!r} stderr={res.stderr!r}",
                        )
                        self.assertNotEqual(res.stderr.strip(), "", f"Value {raw_val!r} aborted silently without stderr diagnostic")
                    elif expected == "TRUE":
                        self.assertEqual(res.returncode, 0, res.stderr)
                        self.assertEqual(res.stdout.strip(), "RESULT=1")
                    else:
                        self.assertEqual(res.returncode, 0, res.stderr)
                        self.assertEqual(res.stdout.strip(), "RESULT=0")

    # ---- Subset {R2}: Independent activation in install_qwen4_seams() & outer seams.cpp gate ----

    def test_r2_install_qwen4_seams_independent_activation_and_outer_gate(self) -> None:
        # Check both seams_qwen4.cpp::install_qwen4_seams() AND outer seams.cpp::register_seams().
        with self.subTest(scope="seams_qwen4.cpp::install_qwen4_seams"):
            self._assert_rules_clean(["R2_INSTALL_INDEPENDENT_ACTIVATION"])
        with self.subTest(scope="seams.cpp::register_seams_outer_gate"):
            self._assert_rules_clean(["R2B_SEAMS_ROOT_OUTER_GATE"])

    # ---- Subset {R3}: Geometry + batch/split guard CCT truth table (real C++20 exec) ----

    def test_r3_raw_fp16_geometry_and_batch_split_guard_cct(self) -> None:
        self._assert_rules_clean(["R3_BATCH_SPLIT_GUARD"])

        seams_hip, _ = preprocess_conditionals(self.seams_q4_src, COMPILE_MODES["HIP_HOST"])
        env_idx = seams_hip.find('"HERD_ROCM_GDN_RAW_FP16"')
        env_fn_m = None
        for m in re.finditer(r"\bbool\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(\s*\)\s*(?:noexcept)?\s*\{", seams_hip):
            if m.start() < env_idx:
                env_fn_m = m
        self.assertIsNotNone(env_fn_m)
        env_fn_code = extract_function_block(seams_hip, env_fn_m.group(1))
        guard_fn_name = (
            "gdn_raw_fp16_enabled"
            if extract_function_block(seams_hip, "gdn_raw_fp16_enabled")
            else "musa_gdn_raw_fp16_enabled"
        )
        guard_fn_code = extract_function_block(seams_hip, guard_fn_name)
        self.assertIsNotNone(guard_fn_code)

        # Build a standalone C++20 driver exercising the exact extracted guard across 14 CCT coordinates.
        probe_cpp = f"""
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace herd::leapquant {{ constexpr int kHeadDim = 128; }}
struct Opt {{ int batch = 0; }};
struct Qwen4 {{
    int s_dim_ = 128;
    int v_heads_ = 32;
    int k_heads_ = 16;
    Opt opt_{{}};
    bool split_ = false;
}};

{env_fn_code}
{guard_fn_code}

int main() {{
    struct Case {{
        const char* name;
        bool is_null;
        int s_dim, v_heads, k_heads, batch;
        bool split;
        bool want_when_env1;
    }};
    const Case cases[] = {{
        {{"null_engine",            true,  128, 32, 16,  0, false, false}},
        {{"single_b0_nosplit",      false, 128, 32, 16,  0, false, true}},
        {{"single_b1_nosplit",      false, 128, 32, 16,  1, false, true}},
        {{"single_b2_nosplit_BLK",  false, 128, 32, 16,  2, false, false}},
        {{"single_b4_nosplit_BLK",  false, 128, 32, 16,  4, false, false}},
        {{"multi_b2_split_OK",      false, 128, 32, 16,  2, true,  true}},
        {{"multi_b16_split_OK",     false, 128, 32, 16, 16, true,  true}},
        {{"multi_b17_split_BLK",    false, 128, 32, 16, 17, true,  false}},
        {{"bad_sdim_64",            false,  64, 32, 16,  0, false, false}},
        {{"bad_sdim_256",           false, 256, 32, 16,  0, false, false}},
        {{"bad_vheads_8",           false, 128,  8,  8,  0, false, false}},
        {{"edge_vheads_16_OK",      false, 128, 16, 16,  0, false, true}},
        {{"bad_kheads_0",           false, 128, 32,  0,  0, false, false}},
        {{"bad_nondiv_v30_k16",     false, 128, 30, 16,  0, false, false}},
    }};
    const bool env_on = std::getenv("HERD_ROCM_GDN_RAW_FP16") &&
                        std::strcmp(std::getenv("HERD_ROCM_GDN_RAW_FP16"), "1") == 0;
    int fails = 0;
    for (const auto& c : cases) {{
        Qwen4 q{{c.s_dim, c.v_heads, c.k_heads, {{c.batch}}, c.split}};
        const bool got = {guard_fn_name}(c.is_null ? nullptr : &q);
        const bool want = env_on ? c.want_when_env1 : false;
        if (got != want) {{
            std::fprintf(stderr, "MISMATCH %s (env=%d): got=%d want=%d\\n", c.name, env_on, got, want);
            ++fails;
        }}
    }}
    return fails == 0 ? 0 : 1;
}}
"""
        for env_val in ("0", "1"):
            with self.subTest(HERD_ROCM_GDN_RAW_FP16=env_val):
                rc, _, err = compile_and_run_cpp(
                    probe_cpp,
                    extra_flags=["-DSTRATA_USE_HIP=1", "-D__HIP_PLATFORM_AMD__=1"],
                    env_overrides={"HERD_ROCM_GDN_RAW_FP16": env_val},
                )
                self.assertEqual(rc, 0, f"Geometry/batch CCT failed (env={env_val}):\n{err}")

    # ---- Subset {R4}: VerifyBatch V1 & V2 fail-closed on raw_fp16 ----

    def test_r4_verify_batch_v1_v2_fail_closed_on_raw_fp16(self) -> None:
        self._assert_rules_clean(["R4_VERIFY_BATCH_V1_GUARD", "R4_VERIFY_BATCH_V2_GUARD"])

    # ---- Subset {R5}: gdn_leap_gpu.hpp HIP declarations + host C++20 syntax compile ----

    def test_r5_gdn_leap_gpu_hpp_hip_declarations_and_syntax(self) -> None:
        self._assert_rules_clean(["R5_HPP_HIP_DECLS"])

        # Real g++ -std=c++20 -fsyntax-only check of gdn_leap_gpu.hpp under HIP defines.
        probe = """
#include <leapquant/gdn_leap_gpu.hpp>
static_assert(herd::leapquant::kRawFp16HeadFloats == 8192u, "kRawFp16HeadFloats must be 128*128/2");
int main() {
    auto* f1 = &herd::leapquant::leap_gdn_raw_fp16_to_fp32;
    auto* f2 = &herd::leapquant::leap_gdn_fp32_to_raw_fp16;
    auto* f3 = &herd::leapquant::leap_q4_gdn_raw_fp16_decode_fused;
    auto* f4 = &herd::leapquant::leap_q4_gdn_raw_fp16_step_seqs_fused;
    auto* f5 = &herd::leapquant::leap_gdn_raw_fp16_step;
    return (f1 && f2 && f3 && f4 && f5) ? 0 : 1;
}
"""
        with tempfile.TemporaryDirectory(prefix="rocm_r1b_hpp_") as td:
            src = Path(td) / "hpp_check.cpp"
            src.write_text(probe, encoding="utf-8")
            res = subprocess.run(
                [
                    "g++",
                    "-std=c++20",
                    "-fsyntax-only",
                    "-Wall",
                    "-Wextra",
                    f"-I{LEAP_DIR / 'include'}",
                    "-DSTRATA_USE_HIP=1",
                    "-D__HIP_PLATFORM_AMD__=1",
                    str(src),
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                check=False,
            )
            self.assertEqual(res.returncode, 0, f"gdn_leap_gpu.hpp failed HIP C++20 syntax check:\n{res.stderr}")

    # ---- Subset {R6}: seams_qwen4.cpp 7 raw_fp16 paths + MUSA-only symbol isolation ----

    def test_r6_seams_qwen4_seven_paths_and_musa_isolation(self) -> None:
        self._assert_rules_clean(
            ["R6_Q4_LAYER_GDN_FLOATS", "R6_SEAMS_Q4_PATHS", "R6_MUSA_ONLY_ISOLATION"]
        )

    # ---- Subset {R7, R8, R9}: gdn_leap.hip HIP preprocessor, q8_1_finite, 0 forbidden, 4 segments ----

    def test_r7_r8_r9_gdn_leap_hip_full_audit_all_hip_modes(self) -> None:
        self._assert_rules_clean(
            [
                "R7_Q8_1_FINITE_IN_HIP",
                "R8_FORBIDDEN_SHFL_SYNC",
                "R8_FORBIDDEN_MUSA_INTRINSIC",
                "R8_FORBIDDEN_MUSA_MATH",
                "R8_FORBIDDEN_MTGPU_ASM",
                "R9_HIP_KERNELS_MISSING",
                "R9_FIXED_ROWS_1_4",
                "R9_HIP_WRAPPER_ARITY",
                "R9_HIP_WRAPPER_MUSA_LEAK",
            ]
        )

    # ---- Subset {R10}: Unified wave32 shuffle helpers + IEEE-754 wave32 bit-exact oracle ----

    def test_r10_unified_wave32_shuffle_helpers_and_ieee754_oracle(self) -> None:
        self._assert_rules_clean(
            ["R10_SHFL_HELPER_MISSING", "R10_SHFL_HELPER_WIDTH_32", "R10_SHFL_HELPER_CUDA_SYNC", "R10_SHFL_HELPER_UNUSED"]
        )

        # Table-driven wave32 IEEE-754 binary32 reduction oracle across adversarial vectors & sub-widths.
        vectors: list[tuple[str, list[float]]] = [
            ("all_zeros", [0.0] * 32),
            ("unit_ramp", [float(i + 1) for i in range(32)]),
            ("alt_cancel", [1e6 if (i & 1) == 0 else -1e6 for i in range(32)]),
            ("single_hot_lane31", [0.0] * 31 + [3.1415927]),
            ("subnormals", [1e-40 * (i + 1) for i in range(32)]),
            ("mixed_mag", [1e4 if i == 0 else (-1e4 if i == 16 else 1e-3 * (i + 1)) for i in range(32)]),
        ]
        for vec_name, vec in vectors:
            for sub_w in (4, 8, 16, 32):
                with self.subTest(vector=vec_name, sub_width=sub_w):
                    xor_res = sim_wave32_xor_reduce_sum(vec, sub_width=sub_w)
                    down_res = sim_wave32_down_reduce_sum(vec, sub_width=sub_w)
                    # Every lane in a sub_w group must agree identically under butterfly xor reduction,
                    # and lane 0 of each sub_w group must match down reduction on the exact same tree order.
                    for base in range(0, 32, sub_w):
                        ref_bits = f32_bits(xor_res[base])
                        for j in range(sub_w):
                            self.assertEqual(f32_bits(xor_res[base + j]), ref_bits)
                        self.assertEqual(
                            f32_bits(down_res[base]),
                            ref_bits,
                            f"down32 lane {base} diverged from xor32 butterfly on {vec_name} w={sub_w}",
                        )
                        # Verify wrong width (e.g. width=16 on sub_w=32) would diverge on non-symmetric inputs.
                        if sub_w == 32 and vec_name == "single_hot_lane31":
                            bad_peer = sim_shfl_xor(vec, 16, width=16)
                            self.assertNotEqual(f32_bits(bad_peer[15]), f32_bits(vec[31]))

    # ---- Subset {R11}: MUSA & CUDA zero-regression and preprocessor balance ----

    def test_r11_musa_and_cuda_zero_regression(self) -> None:
        self._assert_rules_clean(["R11_PP_BALANCE", "R11_MUSA_REGRESSION"])

    # ---- Subset {R12}: 16-mutant adversarial kill matrix (proves auditor has 0 blind spots) ----

    def test_r12_adversarial_mutant_kill_matrix(self) -> None:
        base = build_compliant_reference_bundle()
        base_v = audit_r1b_contract(base)
        self.assertEqual(base_v, {}, f"Reference compliant bundle had false-positive violations: {base_v}")

        # Each row: (mutant_id, field, old_sub, new_sub, expected_rule_id)
        mutants: list[tuple[str, str, str, str, str]] = [
            (
                "M01_HIDE_Q8_1_FINITE_IN_CUDACC",
                "hip_src",
                "#include <strata/kernels/q8_1_finite.hpp>",
                "#if defined(__CUDACC__)\n#include <strata/kernels/q8_1_finite.hpp>\n#endif",
                "R7_Q8_1_FINITE_IN_HIP",
            ),
            (
                "M02_RAW_SHFL_XOR_SYNC_IN_HIP",
                "hip_src",
                "v += leap_shfl_xor32(v, 16);",
                "v += __shfl_xor_sync(0xffffffffu, v, 16);",
                "R8_FORBIDDEN_SHFL_SYNC",
            ),
            (
                "M03_RAW_SHFL_DOWN_SYNC_IN_HIP",
                "hip_src",
                "v += leap_shfl_down32(v, 16);",
                "v += __shfl_down_sync(0xffffffffu, v, 16);",
                "R8_FORBIDDEN_SHFL_SYNC",
            ),
            (
                "M04_LEAK_MUSA_BARRIER_SLC_TO_HIP",
                "hip_src",
                "__global__ void leap_gdn_raw_fp16_to_fp32_musa_kernel() {}",
                "__global__ void leap_gdn_raw_fp16_to_fp32_musa_kernel() { __musa_barrier_slc(); }",
                "R8_FORBIDDEN_MUSA_INTRINSIC",
            ),
            (
                "M05_LEAK_MUSA_IMMA_TO_HIP",
                "hip_src",
                "__global__ void leap_gdn_fp32_to_raw_fp16_musa_kernel() {}",
                "__global__ void leap_gdn_fp32_to_raw_fp16_musa_kernel() { __musa_imma_m16n8k16_mma(); }",
                "R8_FORBIDDEN_MUSA_INTRINSIC",
            ),
            (
                "M06_LEAK_MUSA_MATH_TO_HIP",
                "hip_src",
                "(void)q8_1_finite(v);",
                "(void)q8_1_finite(herd::musa_math::rsqrtf_fast(v));",
                "R8_FORBIDDEN_MUSA_MATH",
            ),
            (
                "M07_DROP_RAW_FP16_FROM_Q4_LAYER_FLOATS",
                "seams_q4_src",
                "#if defined(__MUSA_BUILD__) || defined(STRATA_USE_HIP)\n    if (gdn_raw_fp16_enabled(e)) {\n        return std::size_t(3) * e->conv_dim_ + std::size_t(e->v_heads_) * herd::leapquant::kRawFp16HeadFloats;",
                "#if defined(__MUSA_BUILD__)\n    if (gdn_raw_fp16_enabled(e)) {\n        return std::size_t(3) * e->conv_dim_ + std::size_t(e->v_heads_) * herd::leapquant::kRawFp16HeadFloats;",
                "R6_Q4_LAYER_GDN_FLOATS",
            ),
            (
                "M08_DROP_VERIFY_BATCH_V1_GUARD",
                "seams_q4_src",
                '    if (gdn_raw_fp16_enabled(&e)) {\n        std::fprintf(stderr, "leapquant-v3: VerifyBatch incompatible with raw_fp16\\n");\n        std::abort();\n    }',
                "    // removed V1 guard",
                "R4_VERIFY_BATCH_V1_GUARD",
            ),
            (
                "M09_DROP_VERIFY_BATCH_V2_GUARD",
                "seams_q4_src",
                '    if (gdn_raw_fp16_enabled(&e)) {\n        std::fprintf(stderr, "leapquant-v3: VerifyBatch v2 incompatible with raw_fp16\\n");\n        std::abort();\n    }',
                "    // removed V2 guard",
                "R4_VERIFY_BATCH_V2_GUARD",
            ),
            (
                "M10_LAX_ENV_PARSER_PREFIX_ONLY",
                "seams_q4_src",
                '        if (!v || !*v || std::strcmp(v, "0") == 0) return false;\n        if (std::strcmp(v, "1") == 0) return true;\n        std::fprintf(stderr, "leapquant-v3: invalid HERD_ROCM_GDN_RAW_FP16=\'%s\'\\n", v);\n        std::abort();',
                "        return v && v[0] == '1';",
                "R1_ENV_PARSER_FAIL_CLOSED",
            ),
            (
                "M11_DROP_BATCH_SPLIT_GUARD",
                "seams_q4_src",
                "           (e->opt_.batch <= 1 || e->split_);",
                "           true;",
                "R3_BATCH_SPLIT_GUARD",
            ),
            (
                "M12_MISSING_HPP_HIP_DECL",
                "hpp_src",
                "#if defined(__MUSA_BUILD__) || defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)",
                "#if defined(__MUSA_BUILD__)",
                "R5_HPP_HIP_DECLS",
            ),
            (
                "M13_HIP_WRAPPER_CALLS_MEGA_FUSED",
                "hip_src",
                "#if defined(__MUSA_BUILD__)\n    if (musa_gdn_mega_fused_enabled()) { (void)musa_gdn_pair_barrier(a16, a19); }\n#endif",
                "    if (musa_gdn_mega_fused_enabled()) { (void)musa_gdn_pair_barrier(a16, a19); }",
                "R9_HIP_WRAPPER_MUSA_LEAK",
            ),
            (
                "M14_WRONG_SHFL_WIDTH_64",
                "hip_src",
                "return __shfl_xor(v, off, 32);",
                "return __shfl_xor(v, off, 64);",
                "R10_SHFL_HELPER_WIDTH_32",
            ),
            (
                "M15_INSTALL_SEAMS_REQUIRES_HERD_LEAP",
                "seams_q4_src",
                "    if (!leap_on && !rocm_raw) return 0;",
                "    if (!herd::leapquant::parse_config_from_env().enabled) return 0;",
                "R2_INSTALL_INDEPENDENT_ACTIVATION",
            ),
            (
                "M16_LEAK_IMMA_WEAK_TO_HIP",
                "seams_q4_src",
                "        leap_q4_gdn_raw_fp16_decode_fused();",
                "        (void)leap_gdn_raw_fp16_prewarm_barrier;\n        leap_q4_gdn_raw_fp16_decode_fused();",
                "R6_MUSA_ONLY_ISOLATION",
            ),
            (
                "M17_SEAMS_ROOT_BLOCKS_INDEPENDENT_ACTIVATION",
                "seams_root_src",
                "    if (!leap_cfg().enabled && !rocm_raw_enabled()) {",
                "    if (!leap_cfg().enabled) {",
                "R2B_SEAMS_ROOT_OUTER_GATE",
            ),
        ]

        for mid, field_name, old_s, new_s, expected_rule in mutants:
            with self.subTest(mutant=mid, expected_rule=expected_rule):
                orig_text = getattr(base, field_name)
                self.assertIn(old_s, orig_text, f"Mutant anchor missing in synthetic fixture for {mid}")
                mutated = dataclasses.replace(base, **{field_name: orig_text.replace(old_s, new_s, 1)})
                v = audit_r1b_contract(mutated)
                self.assertIn(
                    expected_rule,
                    v,
                    f"Mutant {mid} ESCAPED expected rule {expected_rule}! Got violations: {v}",
                )


if __name__ == "__main__":
    unittest.main()
