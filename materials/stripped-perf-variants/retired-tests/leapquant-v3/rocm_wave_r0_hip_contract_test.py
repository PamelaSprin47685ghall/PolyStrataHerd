#!/usr/bin/env python3
"""Wave R0 adversarial contract, preprocessor, mutation, and wave32 IEEE-754 oracle tests.

Independently derived from the Wave R0 specification (worktree + rocm-gfx1030 preset +
gdn_leap.hip HIP compatibility). Never modifies repository or worktree files.

Usage:
  python3 /tmp/rocm_wave_r0_hip_contract_test.py -v
  HERD_ROCM_WORKTREE=/path/to/PolyStrataHerd-rocm python3 /tmp/rocm_wave_r0_hip_contract_test.py -v
"""

from __future__ import annotations

import dataclasses
import itertools
import json
import math
import os
import random
import re
import struct
import subprocess
import sys
import unittest
from pathlib import Path
from typing import Any, Callable, Sequence

MAIN_REPO = Path(os.environ.get("HERD_MAIN_REPO", "/home/kunweiz/PolyStrataHerd")).resolve()
WORKTREE_REPO = Path(
    os.environ.get("HERD_ROCM_WORKTREE", "/home/kunweiz/PolyStrataHerd-rocm")
).resolve()
EXPECTED_BASE_COMMIT = "6a6be9e8b8cb9baa728a9ec258ca63720f85cbe5"
EXPECTED_HIP_FEATURES = {
    "turboquant-kv",
    "yarn-rope",
    "stable-checkpoint",
    "resident-trim",
    "kv-p1-trace",
    "leapquant-v3",
    "batch-copy-draft",
    "grouped-moe",
    "inkling-expert-handoff",
}

# Ordered requirement specification (R1..R11) for Constrained Combinatorial Testing (CCT).
REQUIREMENTS = (
    "R1_WORKTREE_IS_REAL_LINKED_WORKTREE",
    "R2_ROCM_BRANCH_CONTAINS_MAIN_6A6BE9E",
    "R3_MAIN_REPO_CLEAN_AND_ON_MAIN",
    "R4_UPSTREAM_SUBMODULE_PINNED_AND_CLEAN",
    "R5_ROCM_GFX1030_CONFIGURE_AND_BUILD_PRESETS",
    "R6_WIP_SAGE_AND_CANONICAL_GUARD_INTACT",
    "R7_HERD_ROCM_BUILD_ENTRY_AND_CPU_REF_MUTEX",
    "R8_VERIFY_MODULES_21_OF_21",
    "R9_GDN_LEAP_HIP_PP_NO_CUDA_OR_MUSA_INTRINSICS",
    "R10_PLE_BLOCK_SUM_256_CONTRACT_AND_MUTANTS",
    "R11_PLE_BLOCK_SUM_256_WAVE32_IEEE754_ORACLE",
)


# ---------------------------------------------------------------------------
# Subprocess helpers
# ---------------------------------------------------------------------------

def run_cmd(cmd: Sequence[str], cwd: Path | None = None) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        list(cmd),
        cwd=str(cwd) if cwd else None,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        check=False,
    )


# ---------------------------------------------------------------------------
# Strict C/C++ preprocessor evaluator (for R9 & R10)
# ---------------------------------------------------------------------------

def strip_c_comments_and_strings(text: str, keep_strings: bool = False) -> str:
    """Replace comments (and optionally string/char literals) with spaces, preserving newlines."""
    out: list[str] = []
    i = 0
    n = len(text)
    while i < n:
        c = text[i]
        nxt = text[i + 1] if i + 1 < n else ""
        if c == "/" and nxt == "/":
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


def _strip_directive_comments(expr: str) -> str:
    expr = re.sub(r"/\*.*?\*/", " ", expr)
    expr = re.sub(r"//.*$", "", expr)
    return expr.strip()


class _PPExprParser:
    """Recursive-descent evaluator for C/C++ #if / #elif constant expressions."""

    _TOKEN_RE = re.compile(
        r"\s*(?:"
        r"(0[xX][0-9a-fA-F]+[uUlL]*|[0-9]+[uUlL]*)"
        r"|(\|\||&&|==|!=|<=|>=|<<|>>)"
        r"|([A-Za-z_][A-Za-z0-9_]*)"
        r"|([()!~+\-*/%&|^<>?:])"
        r")"
    )

    def __init__(self, expr: str, macros: dict[str, int]):
        self.macros = macros
        self.tokens: list[tuple[str, str]] = []
        pos = 0
        while pos < len(expr):
            m = self._TOKEN_RE.match(expr, pos)
            if not m:
                if expr[pos].isspace():
                    pos += 1
                    continue
                raise ValueError(f"Unsupported preprocessor token at {expr[pos:]!r} in {expr!r}")
            pos = m.end()
            num, op2, ident, op1 = m.groups()
            if num is not None:
                self.tokens.append(("NUM", num))
            elif op2 is not None:
                self.tokens.append(("OP", op2))
            elif ident is not None:
                self.tokens.append(("ID", ident))
            elif op1 is not None:
                self.tokens.append(("OP", op1))
        self.idx = 0

    def peek(self) -> tuple[str, str] | None:
        return self.tokens[self.idx] if self.idx < len(self.tokens) else None

    def consume(self, expected: str | None = None) -> tuple[str, str]:
        tok = self.peek()
        if tok is None:
            raise ValueError("Unexpected end of preprocessor expression")
        if expected is not None and tok[1] != expected:
            raise ValueError(f"Expected {expected!r}, got {tok!r}")
        self.idx += 1
        return tok

    def parse(self) -> int:
        val = self.parse_ternary()
        if self.peek() is not None:
            raise ValueError(f"Trailing tokens in preprocessor expression: {self.tokens[self.idx:]}")
        return val

    def parse_ternary(self) -> int:
        cond = self.parse_or()
        if self.peek() == ("OP", "?"):
            self.consume("?")
            tval = self.parse_ternary()
            self.consume(":")
            fval = self.parse_ternary()
            return tval if cond else fval
        return cond

    def parse_or(self) -> int:
        val = self.parse_and()
        while self.peek() == ("OP", "||"):
            self.consume("||")
            rhs = self.parse_and()
            val = 1 if (val or rhs) else 0
        return val

    def parse_and(self) -> int:
        val = self.parse_bitor()
        while self.peek() == ("OP", "&&"):
            self.consume("&&")
            rhs = self.parse_bitor()
            val = 1 if (val and rhs) else 0
        return val

    def parse_bitor(self) -> int:
        val = self.parse_bitxor()
        while self.peek() == ("OP", "|"):
            self.consume("|")
            val |= self.parse_bitxor()
        return val

    def parse_bitxor(self) -> int:
        val = self.parse_bitand()
        while self.peek() == ("OP", "^"):
            self.consume("^")
            val ^= self.parse_bitand()
        return val

    def parse_bitand(self) -> int:
        val = self.parse_eq()
        while self.peek() == ("OP", "&"):
            self.consume("&")
            val &= self.parse_eq()
        return val

    def parse_eq(self) -> int:
        val = self.parse_rel()
        while self.peek() in (("OP", "=="), ("OP", "!=")):
            op = self.consume()[1]
            rhs = self.parse_rel()
            val = int(val == rhs) if op == "==" else int(val != rhs)
        return val

    def parse_rel(self) -> int:
        val = self.parse_shift()
        while self.peek() in (("OP", "<"), ("OP", "<="), ("OP", ">"), ("OP", ">=")):
            op = self.consume()[1]
            rhs = self.parse_shift()
            if op == "<":
                val = int(val < rhs)
            elif op == "<=":
                val = int(val <= rhs)
            elif op == ">":
                val = int(val > rhs)
            else:
                val = int(val >= rhs)
        return val

    def parse_shift(self) -> int:
        val = self.parse_add()
        while self.peek() in (("OP", "<<"), ("OP", ">>")):
            op = self.consume()[1]
            rhs = self.parse_add()
            val = (val << rhs) if op == "<<" else (val >> rhs)
        return val

    def parse_add(self) -> int:
        val = self.parse_mul()
        while self.peek() in (("OP", "+"), ("OP", "-")):
            op = self.consume()[1]
            rhs = self.parse_mul()
            val = (val + rhs) if op == "+" else (val - rhs)
        return val

    def parse_mul(self) -> int:
        val = self.parse_unary()
        while self.peek() in (("OP", "*"), ("OP", "/"), ("OP", "%")):
            op = self.consume()[1]
            rhs = self.parse_unary()
            if op == "*":
                val *= rhs
            elif op == "/":
                val = 0 if rhs == 0 else int(val / rhs)
            else:
                val = 0 if rhs == 0 else val % rhs
        return val

    def parse_unary(self) -> int:
        tok = self.peek()
        if tok == ("OP", "!"):
            self.consume("!")
            return 0 if self.parse_unary() else 1
        if tok == ("OP", "~"):
            self.consume("~")
            return ~self.parse_unary()
        if tok == ("OP", "+"):
            self.consume("+")
            return +self.parse_unary()
        if tok == ("OP", "-"):
            self.consume("-")
            return -self.parse_unary()
        return self.parse_primary()

    def parse_primary(self) -> int:
        tok = self.peek()
        if tok is None:
            raise ValueError("Expected primary expression")
        if tok == ("OP", "("):
            self.consume("(")
            val = self.parse_ternary()
            self.consume(")")
            return val
        if tok[0] == "NUM":
            self.consume()
            raw = tok[1].rstrip("uUlL")
            return int(raw, 0)
        if tok == ("ID", "defined"):
            self.consume()
            if self.peek() == ("OP", "("):
                self.consume("(")
                ident = self.consume()[1]
                self.consume(")")
            else:
                ident = self.consume()[1]
            return 1 if ident in self.macros else 0
        if tok[0] == "ID":
            self.consume()
            name = tok[1]
            if name == "true":
                return 1
            if name == "false":
                return 0
            # Function-like macro invocation (e.g. __has_builtin(...)): skip args -> 0.
            if self.peek() == ("OP", "("):
                self.consume("(")
                depth = 1
                while depth > 0:
                    t = self.consume()
                    if t[1] == "(":
                        depth += 1
                    elif t[1] == ")":
                        depth -= 1
                return 0
            return self.macros.get(name, 0)
        raise ValueError(f"Unexpected token {tok!r}")


def eval_pp_expr(expr: str, macros: dict[str, int]) -> bool:
    clean = _strip_directive_comments(expr)
    if not clean:
        raise ValueError("Empty preprocessor condition")
    return _PPExprParser(clean, macros).parse() != 0


def preprocess_active_lines(source: str, initial_macros: dict[str, int]) -> list[tuple[int, str]]:
    """Expand conditional directives (#if/#ifdef/#ifndef/#elif/#else/#endif + simple #define/#undef).

    Returns list of (1-based line_no, active_line_text). Raises AssertionError on unbalanced directives.
    """
    macros = dict(initial_macros)
    raw_lines = source.splitlines()
    # Track logical lines while keeping 1-based origin line number.
    logical_lines: list[tuple[int, str]] = []
    i = 0
    while i < len(raw_lines):
        start_no = i + 1
        line = raw_lines[i]
        while line.endswith("\\") and i + 1 < len(raw_lines):
            i += 1
            line = line[:-1] + raw_lines[i]
        logical_lines.append((start_no, line))
        i += 1

    # Stack entries: (parent_active, branch_taken, current_active, seen_else, origin_line)
    stack: list[list[Any]] = []
    active_out: list[tuple[int, str]] = []

    def is_active() -> bool:
        return all(frame[2] for frame in stack)

    dir_re = re.compile(r"^\s*#\s*([a-zA-Z_]+)\b(.*)$")
    def_re = re.compile(r"^([A-Za-z_][A-Za-z0-9_]*)(?:\s+(.*))?$")

    for lineno, line in logical_lines:
        m = dir_re.match(line)
        if m:
            kw, rest = m.group(1), m.group(2).strip()
            if kw == "if":
                parent = is_active()
                cond = eval_pp_expr(rest, macros) if parent else False
                stack.append([parent, cond, parent and cond, False, lineno])
                continue
            if kw == "ifdef":
                parent = is_active()
                ident = _strip_directive_comments(rest).split()[0]
                cond = (ident in macros) if parent else False
                stack.append([parent, cond, parent and cond, False, lineno])
                continue
            if kw == "ifndef":
                parent = is_active()
                ident = _strip_directive_comments(rest).split()[0]
                cond = (ident not in macros) if parent else False
                stack.append([parent, cond, parent and cond, False, lineno])
                continue
            if kw == "elif":
                if not stack or stack[-1][3]:
                    raise AssertionError(f"Unmatched or post-#else #elif at line {lineno}")
                parent, taken, _, _, _ = stack[-1]
                cond = (not taken) and eval_pp_expr(rest, macros) if parent else False
                stack[-1][1] = taken or cond
                stack[-1][2] = parent and cond
                continue
            if kw == "else":
                if not stack or stack[-1][3]:
                    raise AssertionError(f"Unmatched or duplicate #else at line {lineno}")
                parent, taken, _, _, _ = stack[-1]
                stack[-1][2] = parent and (not taken)
                stack[-1][1] = True
                stack[-1][3] = True
                continue
            if kw == "endif":
                if not stack:
                    raise AssertionError(f"Unmatched #endif at line {lineno}")
                stack.pop()
                continue
            if is_active():
                if kw == "define":
                    dm = def_re.match(_strip_directive_comments(rest))
                    if dm:
                        name, val_s = dm.group(1), (dm.group(2) or "").strip()
                        if not rest.startswith(name + "("):
                            if val_s == "":
                                macros[name] = 1
                            else:
                                try:
                                    macros[name] = int(val_s.rstrip("uUlL"), 0)
                                except ValueError:
                                    macros[name] = 1
                elif kw == "undef":
                    ident = _strip_directive_comments(rest).split()[0]
                    macros.pop(ident, None)
            continue

        if is_active():
            active_out.append((lineno, line))

    if stack:
        raise AssertionError(f"Unclosed preprocessor #if opened at line {stack[-1][4]}")
    return active_out


# ---------------------------------------------------------------------------
# Strict CMake boolean expression evaluator (for R7)
# ---------------------------------------------------------------------------

class _CMakeCondParser:
    def __init__(self, expr: str, env: dict[str, bool]):
        self.env = env
        self.tokens = re.findall(r"\(|\)|AND|OR|NOT|[A-Za-z_][A-Za-z0-9_]*", expr)
        self.idx = 0

    def peek(self) -> str | None:
        return self.tokens[self.idx] if self.idx < len(self.tokens) else None

    def consume(self, expected: str | None = None) -> str:
        tok = self.peek()
        if tok is None:
            raise ValueError("Unexpected EOF in CMake condition")
        if expected is not None and tok != expected:
            raise ValueError(f"Expected {expected!r}, got {tok!r}")
        self.idx += 1
        return tok

    def parse(self) -> bool:
        val = self.parse_or()
        if self.peek() is not None:
            raise ValueError(f"Unparsed CMake condition tokens: {self.tokens[self.idx:]}")
        return val

    def parse_or(self) -> bool:
        val = self.parse_and()
        while self.peek() == "OR":
            self.consume("OR")
            rhs = self.parse_and()
            val = val or rhs
        return val

    def parse_and(self) -> bool:
        val = self.parse_not()
        while self.peek() == "AND":
            self.consume("AND")
            rhs = self.parse_not()
            val = val and rhs
        return val

    def parse_not(self) -> bool:
        if self.peek() == "NOT":
            self.consume("NOT")
            return not self.parse_not()
        return self.parse_primary()

    def parse_primary(self) -> bool:
        tok = self.peek()
        if tok == "(":
            self.consume("(")
            val = self.parse_or()
            self.consume(")")
            return val
        ident = self.consume()
        if ident not in self.env:
            raise ValueError(f"Unknown CMake flag in condition: {ident!r}")
        return self.env[ident]


def eval_cmake_bool_condition(expr: str, env: dict[str, bool]) -> bool:
    return _CMakeCondParser(expr, env).parse()


def strip_cmake_comments(text: str) -> str:
    return "\n".join(re.sub(r"#.*$", "", line) for line in text.splitlines())


# ---------------------------------------------------------------------------
# ple_block_sum_256 extractor, structural analyzer & IEEE-754 wave32 simulator
# ---------------------------------------------------------------------------

@dataclasses.dataclass
class ShflStep:
    kind: str  # "hip" or "cuda"
    var: str
    offset: int
    width: int | None  # None -> implicit wave width (32 on gfx1030)
    mask: int | None   # CUDA sync mask


@dataclasses.dataclass
class PleSumPlan:
    stage1: list[ShflStep]
    stage2: list[ShflStep]
    has_leader_guard: bool
    has_sync1: bool
    has_tot_zero_init: bool
    has_tid_lt_8_load: bool
    has_tid0_store: bool
    has_sync2: bool
    returns_part0: bool
    violations: list[tuple[str, str]]  # (rule_id, message)


def f32(x: float) -> float:
    return struct.unpack("<f", struct.pack("<f", x))[0]


def f32_add(a: float, b: float) -> float:
    return f32(f32(a) + f32(b))


def f32_bits(x: float) -> int:
    return struct.unpack("<I", struct.pack("<f", x))[0]


def extract_function_block(source: str, func_name: str) -> str:
    """Extract a function definition (signature + balanced braces) from raw source."""
    m = re.search(rf"[^\n]*\b{re.escape(func_name)}\s*\([^)]*\)\s*\{{", source)
    if not m:
        raise ValueError(f"Function {func_name!r} not found")
    start = m.start()
    brace_pos = source.find("{", m.start())
    depth = 0
    i = brace_pos
    while i < len(source):
        ch = source[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return source[start : i + 1]
        i += 1
    raise ValueError(f"Unbalanced braces in function {func_name!r}")


def _extract_shfl_helpers(active_code: str) -> dict[str, tuple[str, int | None]]:
    """Detect optional single-expression __device__ wrappers around __shfl_xor / __shfl_xor_sync.

    Maps helper_name -> ("hip"|"cuda", fixed_width_or_None).
    """
    helpers: dict[str, tuple[str, int | None]] = {}
    pat = re.compile(
        r"__device__[^{;]*\bfloat\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(([^)]*)\)\s*\{([^}]*)\}",
        re.S,
    )
    for m in pat.finditer(active_code):
        name, _params, body = m.group(1), m.group(2), m.group(3)
        if name == "ple_block_sum_256":
            continue
        sm_cuda = re.search(r"__shfl_xor_sync\s*\(\s*([^,]+)\s*,", body)
        if sm_cuda:
            helpers[name] = ("cuda", 32)
            continue
        sm_hip = re.search(r"__shfl_xor\s*\(\s*[^,]+\s*,\s*[^,)]+(?:,\s*([^)]+))?\)", body)
        if sm_hip:
            w_raw = (sm_hip.group(1) or "").strip()
            helpers[name] = ("hip", _parse_width_expr(w_raw))
    return helpers


def _parse_width_expr(raw: str) -> int | None:
    raw = raw.strip()
    if not raw:
        return None
    if raw in ("LEAP_WARP_SIZE", "warpSize"):
        return 32
    try:
        return int(raw, 0)
    except ValueError:
        return -1


def _parse_shfl_steps(segment: str, var_name: str, helpers: dict[str, tuple[str, int | None]],
                      expected_kind: str) -> tuple[list[ShflStep], list[tuple[str, str]]]:
    steps: list[ShflStep] = []
    violations: list[tuple[str, str]] = []

    # Expand simple power-of-2 countdown loops: for (int off = N; off > 0; off >>= 1) var += ...
    loop_re = re.compile(
        r"for\s*\(\s*(?:int|unsigned)\s+([A-Za-z_]\w*)\s*=\s*(\d+)\s*;\s*"
        r"\1\s*>\s*0\s*;\s*(?:\1\s*>>=\s*1|\1\s*/=\s*2)\s*\)\s*"
        r"\{?\s*" + re.escape(var_name) + r"\s*\+=\s*([^;]+);\s*\}?",
        re.S,
    )

    def expand_loop(m: re.Match[str]) -> str:
        ivar, start_v, call_expr = m.group(1), int(m.group(2)), m.group(3)
        expanded: list[str] = []
        off = start_v
        while off > 0:
            expanded.append(
                f"{var_name} += {re.sub(rf'\\b{re.escape(ivar)}\\b', str(off), call_expr)};"
            )
            off >>= 1
        return "\n".join(expanded)

    seg = loop_re.sub(expand_loop, segment)

    # Parse every accumulation assignment to var_name.
    stmt_re = re.compile(
        rf"\b{re.escape(var_name)}\s*\+=\s*([A-Za-z_]\w*)\s*\(([^;)]*)\)\s*;"
    )
    for m in stmt_re.finditer(seg):
        fn, args_s = m.group(1), m.group(2)
        args = [a.strip() for a in args_s.split(",") if a.strip()]
        if fn == "__shfl_xor_sync":
            if expected_kind == "hip":
                violations.append(("R9_BARE_SHFL_SYNC", f"HIP path invokes {fn}({args_s})"))
            if len(args) >= 3:
                mask = int(args[0].rstrip("uUlL"), 0)
                off = int(args[2].rstrip("uUlL"), 0)
                steps.append(ShflStep("cuda", var_name, off, 32, mask))
        elif fn == "__shfl_xor":
            if expected_kind == "cuda":
                violations.append(("R10_CUDA_LOST_SHFL_SYNC", f"CUDA path invokes {fn}({args_s})"))
            if len(args) >= 2:
                off = int(args[1].rstrip("uUlL"), 0)
                width = _parse_width_expr(args[2]) if len(args) >= 3 else None
                steps.append(ShflStep("hip", var_name, off, width, None))
        elif fn in helpers:
            hkind, hwidth = helpers[fn]
            if hkind != expected_kind:
                violations.append(
                    ("R9_BARE_SHFL_SYNC" if expected_kind == "hip" else "R10_CUDA_LOST_SHFL_SYNC",
                     f"{expected_kind} path calls helper {fn} backed by {hkind}")
                )
            if len(args) >= 2:
                off = int(args[1].rstrip("uUlL"), 0)
                width = _parse_width_expr(args[2]) if len(args) >= 3 else hwidth
                steps.append(ShflStep(hkind, var_name, off, width, 0xFFFFFFFF if hkind == "cuda" else None))
    return steps, violations


def analyze_ple_block_sum_256(
    full_source: str,
    macros: dict[str, int],
    expected_kind: str = "hip",
) -> PleSumPlan:
    """Preprocess source under macros and structurally audit ple_block_sum_256."""
    active_lines = preprocess_active_lines(full_source, macros)
    active_text = strip_c_comments_and_strings("\n".join(line for _, line in active_lines))
    helpers = _extract_shfl_helpers(active_text)
    fn_text = extract_function_block(active_text, "ple_block_sum_256")
    body = fn_text[fn_text.find("{") + 1 : fn_text.rfind("}")]

    violations: list[tuple[str, str]] = []

    if expected_kind == "hip":
        for forbidden in ("__shfl_xor_sync", "__shfl_down_sync", "__ballot_sync", "__musa_"):
            if forbidden in body:
                violations.append(("R9_BARE_SHFL_SYNC", f"Forbidden token {forbidden} active in HIP ple_block_sum_256"))

    # Locate structural anchors in order:
    #   stage1 -> leader write part[tid >> 5] = v -> sync1 -> tot load -> stage2 -> tid==0 write -> sync2 -> return
    leader_m = re.search(
        r"if\s*\(\s*\(?\s*tid\s*&\s*31\s*\)?\s*==\s*0\s*\)\s*part\s*\[\s*tid\s*>>\s*5\s*\]\s*=\s*v\s*;"
        r"|if\s*\(\s*\(?\s*tid\s*%\s*32\s*\)?\s*==\s*0\s*\)\s*part\s*\[\s*tid\s*/\s*32\s*\]\s*=\s*v\s*;",
        body,
    )
    has_leader_guard = leader_m is not None
    if not has_leader_guard:
        violations.append(("R10_BAD_LEADER_WRITE", "Missing valid 32-lane warp leader write to part[tid >> 5]"))

    stage1_seg = body[: leader_m.start()] if leader_m else body
    after_leader = body[leader_m.end() :] if leader_m else ""

    tot_decl_m = re.search(r"\bfloat\s+tot\s*=\s*0(?:\.0f?)?\s*;", after_leader)
    has_tot_zero_init = tot_decl_m is not None
    if not has_tot_zero_init:
        violations.append(("R10_MISSING_TOT_ZERO_INIT", "Missing `float tot = 0.0f;` initialization"))

    tot_load_m = re.search(r"if\s*\(\s*tid\s*<\s*8\s*\)\s*tot\s*=\s*part\s*\[\s*tid\s*\]\s*;", after_leader)
    has_tid_lt_8_load = tot_load_m is not None
    if not has_tid_lt_8_load:
        violations.append(("R10_MISSING_TID_LT_8_LOAD", "Missing guarded `if (tid < 8) tot = part[tid];`"))

    before_tot_load = after_leader[: tot_load_m.start()] if tot_load_m else after_leader
    has_sync1 = "__syncthreads()" in before_tot_load
    if not has_sync1:
        violations.append(("R10_MISSING_SYNC1", "Missing __syncthreads() between warp write and cross-warp read"))

    after_tot_load = after_leader[tot_load_m.end() :] if tot_load_m else ""
    tid0_m = re.search(r"if\s*\(\s*tid\s*==\s*0\s*\)\s*part\s*\[\s*0\s*\]\s*=\s*tot\s*;", after_tot_load)
    has_tid0_store = tid0_m is not None
    if not has_tid0_store:
        violations.append(("R10_MISSING_TID0_STORE", "Missing `if (tid == 0) part[0] = tot;`"))

    stage2_seg = after_tot_load[: tid0_m.start()] if tid0_m else after_tot_load
    after_tid0 = after_tot_load[tid0_m.end() :] if tid0_m else ""

    ret_m = re.search(r"return\s+part\s*\[\s*0\s*\]\s*;", after_tid0)
    returns_part0 = ret_m is not None
    if not returns_part0:
        violations.append(("R10_MISSING_RETURN_PART0", "Missing `return part[0];`"))

    before_ret = after_tid0[: ret_m.start()] if ret_m else after_tid0
    has_sync2 = "__syncthreads()" in before_ret
    if not has_sync2:
        violations.append(("R10_MISSING_SYNC2", "Missing __syncthreads() between part[0] = tot and return part[0]"))

    stage1, v1 = _parse_shfl_steps(stage1_seg, "v", helpers, expected_kind)
    stage2, v2 = _parse_shfl_steps(stage2_seg, "tot", helpers, expected_kind)
    violations.extend(v1)
    violations.extend(v2)

    # Validate stage1 & stage2 shuffle widths and completeness.
    for st in stage1:
        eff_w = 32 if st.width is None else st.width
        if eff_w != 32:
            violations.append(("R10_BAD_STAGE1_WIDTH", f"Stage1 offset {st.offset} has illegal width {st.width}"))
    if [s.offset for s in stage1] != [16, 8, 4, 2, 1]:
        violations.append(("R10_BAD_STAGE1_OFFSETS", f"Stage1 offsets {[s.offset for s in stage1]} != [16,8,4,2,1]"))

    for st in stage2:
        eff_w = 32 if st.width is None else st.width
        if eff_w not in (8, 16, 32):
            violations.append(("R10_BAD_STAGE2_WIDTH", f"Stage2 offset {st.offset} has illegal width {st.width}"))
    if [s.offset for s in stage2] != [4, 2, 1]:
        violations.append(("R10_BAD_STAGE2_OFFSETS", f"Stage2 offsets {[s.offset for s in stage2]} != [4,2,1]"))

    return PleSumPlan(
        stage1=stage1,
        stage2=stage2,
        has_leader_guard=has_leader_guard,
        has_sync1=has_sync1,
        has_tot_zero_init=has_tot_zero_init,
        has_tid_lt_8_load=has_tid_lt_8_load,
        has_tid0_store=has_tid0_store,
        has_sync2=has_sync2,
        returns_part0=returns_part0,
        violations=violations,
    )


def _sim_wave32_shfl_xor(vals: list[float], lane_mask: int, width: int | None) -> list[float]:
    """Exact wave32 __shfl_xor(val, lane_mask, width) semantics across 8 independent wave32 warps."""
    w = 32 if width is None else width
    if w <= 0 or w > 32 or (w & (w - 1)) != 0:
        raise ValueError(f"Invalid wave32 shuffle width: {w}")
    out = [0.0] * 256
    for warp in range(8):
        base = warp * 32
        for lane in range(32):
            seg = lane // w
            sub = lane % w
            src_lane = seg * w + (sub ^ lane_mask)
            if src_lane >= (seg + 1) * w or src_lane < seg * w:
                src_lane = lane
            out[base + lane] = vals[base + src_lane]
    return out


def simulate_ple_plan_wave32(
    plan: PleSumPlan,
    inputs: Sequence[float],
    race_mode: str = "synchronous",
) -> list[float]:
    """Simulate 256-thread 8-warp (wave32) execution of extracted PleSumPlan in IEEE-754 float32."""
    assert len(inputs) == 256
    v = [f32(x) for x in inputs]
    for st in plan.stage1:
        peer = _sim_wave32_shfl_xor(v, st.offset, st.width)
        v = [f32_add(v[i], peer[i]) for i in range(256)]

    # Poisoned uninitialized shared memory catches missing __syncthreads() in race_mode.
    part = [math.nan] * 8
    if plan.has_leader_guard:
        if race_mode == "warp0_ahead_no_sync1" and not plan.has_sync1:
            # Warp 0 finishes and reads part[0..7] before warps 1..7 store.
            part[0] = v[0]
        else:
            for warp in range(8):
                part[warp] = v[warp * 32]

    tot = [0.0 if plan.has_tot_zero_init else math.nan] * 256
    if plan.has_tid_lt_8_load:
        for tid in range(8):
            tot[tid] = part[tid]
    else:
        for tid in range(256):
            tot[tid] = part[tid % 8]

    for st in plan.stage2:
        peer = _sim_wave32_shfl_xor(tot, st.offset, st.width)
        tot = [f32_add(tot[i], peer[i]) for i in range(256)]

    stale_part0 = part[0]
    if plan.has_tid0_store:
        part[0] = tot[0]

    if not plan.returns_part0:
        return [math.nan] * 256
    if race_mode == "warp7_early_no_sync2" and not plan.has_sync2:
        # Warps 1..7 return stale part[0] before warp 0 commits tot[0].
        return [part[0] if tid < 32 else stale_part0 for tid in range(256)]
    return [part[0]] * 256


def reference_ieee754_wave32_tree_sum(inputs: Sequence[float]) -> float:
    """Independent IEEE-754 binary32 8x32 butterfly tree reduction oracle."""
    assert len(inputs) == 256
    warp_sums: list[float] = []
    for w in range(8):
        lanes = [f32(x) for x in inputs[w * 32 : (w + 1) * 32]]
        for off in (16, 8, 4, 2, 1):
            lanes = [f32_add(lanes[i], lanes[i ^ off]) for i in range(32)]
        warp_sums.append(lanes[0])
    # Cross-warp butterfly over 8 lanes.
    lanes8 = list(warp_sums)
    for off in (4, 2, 1):
        lanes8 = [f32_add(lanes8[i], lanes8[i ^ off]) for i in range(8)]
    return lanes8[0]


# ---------------------------------------------------------------------------
# Canonical reference snippet for mutant self-verification during RED phase
# ---------------------------------------------------------------------------

CANONICAL_PLE_REF = """
namespace {
__device__ __forceinline__ float ple_block_sum_256(float v, float* part) {
#if defined(__CUDACC__)
    v += __shfl_xor_sync(0xffffffffu, v, 16);
    v += __shfl_xor_sync(0xffffffffu, v, 8);
    v += __shfl_xor_sync(0xffffffffu, v, 4);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    v += __shfl_xor_sync(0xffffffffu, v, 1);
#else
    v += __shfl_xor(v, 16, 32);
    v += __shfl_xor(v, 8, 32);
    v += __shfl_xor(v, 4, 32);
    v += __shfl_xor(v, 2, 32);
    v += __shfl_xor(v, 1, 32);
#endif
    const int tid = int(threadIdx.x);
    if ((tid & 31) == 0) part[tid >> 5] = v;
    __syncthreads();
    float tot = 0.0f;
    if (tid < 8) tot = part[tid];
#if defined(__CUDACC__)
    tot += __shfl_xor_sync(0xffffffffu, tot, 4);
    tot += __shfl_xor_sync(0xffffffffu, tot, 2);
    tot += __shfl_xor_sync(0xffffffffu, tot, 1);
#else
    tot += __shfl_xor(tot, 4, 32);
    tot += __shfl_xor(tot, 2, 32);
    tot += __shfl_xor(tot, 1, 32);
#endif
    if (tid == 0) part[0] = tot;
    __syncthreads();
    return part[0];
}
}
"""

# ---------------------------------------------------------------------------
# Algorithm G axes & CCT tables
# ---------------------------------------------------------------------------

PP_MODES: dict[str, tuple[dict[str, int], str]] = {
    "HIP_GFX1030_DEV": (
        {"__HIP_PLATFORM_AMD__": 1, "__HIP_DEVICE_COMPILE__": 1, "__HIP__": 1, "STRATA_USE_HIP": 1, "__gfx1030__": 1},
        "hip",
    ),
    "HIP_HOST": (
        {"__HIP_PLATFORM_AMD__": 1, "__HIP__": 1, "STRATA_USE_HIP": 1},
        "hip",
    ),
    "HIP_MINIMAL": (
        {"__HIP_PLATFORM_AMD__": 1},
        "hip",
    ),
    "CUDA_SM86_DEV": (
        {"__CUDACC__": 1, "__CUDA_ARCH__": 860},
        "cuda",
    ),
    "MUSA_MP21_DEV": (
        {"__CUDACC__": 1, "__MUSA_BUILD__": 1, "__MUSA_ARCH__": 210},
        "cuda",
    ),
}

FORBIDDEN_HIP_RE = re.compile(
    r"\b(__shfl_xor_sync|__shfl_down_sync|__shfl_up_sync|__shfl_sync"
    r"|__ballot_sync|__all_sync|__any_sync|__activemask|__musa_[A-Za-z0-9_]+)\b"
)


def build_oracle_vectors() -> list[tuple[str, list[float]]]:
    rng1 = random.Random(20261215)
    rng2 = random.Random(68001030)
    return [
        ("all_zero", [0.0] * 256),
        ("all_neg_zero", [-0.0] * 256),
        ("positive_ramp", [f32(1.0 + i * 0.0125) for i in range(256)]),
        ("impulse_tid0", [1.0 if i == 0 else 0.0 for i in range(256)]),
        ("impulse_tid31", [3.5 if i == 31 else 0.0 for i in range(256)]),
        ("impulse_tid32", [-7.25 if i == 32 else 0.0 for i in range(256)]),
        ("impulse_tid128", [11.5 if i == 128 else 0.0 for i in range(256)]),
        ("impulse_tid255", [-19.75 if i == 255 else 0.0 for i in range(256)]),
        ("alternating_cancel_in_warp", [f32(1e6 if (i & 1) == 0 else -1e6) for i in range(256)]),
        ("cross_warp_cancel", [f32(1e6 if (i >> 5) < 4 else -1e6) for i in range(256)]),
        ("extreme_large_safe", [f32(1e35) for _ in range(256)]),
        ("subnormal_min", [struct.unpack("<f", struct.pack("<I", 1))[0]] * 256),
        ("subnormal_gradient", [struct.unpack("<f", struct.pack("<I", i + 1))[0] for i in range(256)]),
        ("huge_plus_tiny_cancellation", [f32(1e7) if i == 0 else f32(1e-2) for i in range(256)]),
        ("random_mixed_seed1", [f32(rng1.uniform(-100.0, 100.0)) for _ in range(256)]),
        ("random_heavy_tail_seed2", [f32(((-1.0) ** i) * (2.0 ** rng2.randint(-20, 18))) for i in range(256)]),
    ]


# ---------------------------------------------------------------------------
# Test Suite
# ---------------------------------------------------------------------------

class WaveR0ContractTest(unittest.TestCase):
    maxDiff = None

    # ---- Subset {R1, R2, R3, R4}: Worktree, branch, main cleanliness, read-only upstream ----

    def test_r1_r2_r3_r4_worktree_branch_and_upstream_isolation(self) -> None:
        # R1: real linked git worktree, not a raw copy or independent clone.
        self.assertTrue(WORKTREE_REPO.is_dir(), f"Missing worktree directory: {WORKTREE_REPO}")
        dot_git = WORKTREE_REPO / ".git"
        self.assertTrue(
            dot_git.is_file(),
            f"{dot_git} must be a gitdir pointer file (real git worktree), not a directory/clone",
        )
        gitdir_line = dot_git.read_text(encoding="utf-8").strip()
        self.assertTrue(
            gitdir_line.startswith("gitdir:") and str(MAIN_REPO / ".git" / "worktrees") in gitdir_line,
            f"Unexpected .git pointer in worktree: {gitdir_line!r}",
        )

        wt_list = run_cmd(["git", "worktree", "list", "--porcelain"], cwd=MAIN_REPO)
        self.assertEqual(wt_list.returncode, 0, wt_list.stderr)
        entries: dict[str, dict[str, str]] = {}
        cur_path = ""
        for line in wt_list.stdout.splitlines():
            if line.startswith("worktree "):
                cur_path = str(Path(line.split(" ", 1)[1]).resolve())
                entries[cur_path] = {}
            elif cur_path and " " in line:
                k, v = line.split(" ", 1)
                entries[cur_path][k] = v
        self.assertIn(str(WORKTREE_REPO), entries, f"Worktree {WORKTREE_REPO} not registered in git worktree list")
        self.assertEqual(entries[str(WORKTREE_REPO)].get("branch"), "refs/heads/rocm")

        # R2: branch is strictly rocm and descends from main @ 6a6be9e.
        branch_res = run_cmd(["git", "symbolic-ref", "--short", "HEAD"], cwd=WORKTREE_REPO)
        self.assertEqual(branch_res.returncode, 0, branch_res.stderr)
        self.assertEqual(branch_res.stdout.strip(), "rocm")
        anc_res = run_cmd(
            ["git", "merge-base", "--is-ancestor", EXPECTED_BASE_COMMIT, "HEAD"],
            cwd=WORKTREE_REPO,
        )
        self.assertEqual(
            anc_res.returncode,
            0,
            f"rocm HEAD does not contain base main commit {EXPECTED_BASE_COMMIT}",
        )

        # R3: main repo stays strictly on main with 0 Wave R0 contamination on its target files
        # (other concurrent work on main outside Wave R0 targets must not be touched or cause false RED).
        main_branch = run_cmd(["git", "symbolic-ref", "--short", "HEAD"], cwd=MAIN_REPO)
        self.assertEqual(main_branch.stdout.strip(), "main")
        r0_isolated_files = ["CMakeLists.txt", "CMakePresets.json"]
        main_r0_diff = run_cmd(["git", "diff", "--name-only", "--", *r0_isolated_files], cwd=MAIN_REPO)
        self.assertEqual(main_r0_diff.returncode, 0, main_r0_diff.stderr)
        self.assertEqual(
            main_r0_diff.stdout.strip(),
            "",
            f"Main repository must not receive Wave R0 edits, found:\n{main_r0_diff.stdout}",
        )
        main_gdn_src = (MAIN_REPO / "features" / "leapquant-v3" / "src" / "gdn_leap.hip").read_text(encoding="utf-8")
        self.assertNotIn(
            "ple_shfl_xor32",
            main_gdn_src,
            "Wave R0 HIP helper ple_shfl_xor32 leaked into main repository",
        )

        # R4: third_party/upstream initialized at exact pinned SHA and 0 dirty lines.
        upstream = WORKTREE_REPO / "third_party" / "upstream"
        self.assertTrue((upstream / "engine" / "CMakeLists.txt").is_file(), "third_party/upstream not initialized")
        pin_res = run_cmd(["git", "ls-tree", "HEAD", "third_party/upstream"], cwd=MAIN_REPO)
        self.assertEqual(pin_res.returncode, 0, pin_res.stderr)
        pinned_sha = pin_res.stdout.split()[2]
        wt_up_head = run_cmd(["git", "-C", str(upstream), "rev-parse", "HEAD"])
        self.assertEqual(wt_up_head.returncode, 0, wt_up_head.stderr)
        self.assertEqual(wt_up_head.stdout.strip(), pinned_sha, "Worktree upstream SHA drifted from pin")
        wt_up_dirty = run_cmd(["git", "-C", str(upstream), "status", "--porcelain"])
        self.assertEqual(wt_up_dirty.returncode, 0, wt_up_dirty.stderr)
        self.assertEqual(wt_up_dirty.stdout.strip(), "", f"Upstream must be read-only (0 dirty): {wt_up_dirty.stdout}")

    # ---- Subset {R5, R6, R7, R8}: CMakePresets, CMakeLists guards, truth tables, verify_modules ----

    def test_r5_r6_cmake_presets_contract_and_wip_sage_preservation(self) -> None:
        presets_path = WORKTREE_REPO / "CMakePresets.json"
        self.assertTrue(presets_path.is_file(), f"Missing {presets_path}")
        cur = json.loads(presets_path.read_text(encoding="utf-8"))

        base_raw = run_cmd(["git", "show", f"{EXPECTED_BASE_COMMIT}:CMakePresets.json"], cwd=MAIN_REPO)
        self.assertEqual(base_raw.returncode, 0, base_raw.stderr)
        base = json.loads(base_raw.stdout)

        cfg_by_name = {p["name"]: p for p in cur.get("configurePresets", [])}
        bld_by_name = {p["name"]: p for p in cur.get("buildPresets", [])}
        base_cfg_by_name = {p["name"]: p for p in base.get("configurePresets", [])}
        base_bld_by_name = {p["name"]: p for p in base.get("buildPresets", [])}

        # R6: wip-sage configure & build presets byte/structurally untouched.
        self.assertEqual(cfg_by_name.get("wip-sage"), base_cfg_by_name["wip-sage"])
        self.assertEqual(bld_by_name.get("wip-sage"), base_bld_by_name["wip-sage"])
        self.assertEqual(bld_by_name.get("wip-sage-tests"), base_bld_by_name["wip-sage-tests"])

        # R5: rocm-gfx1030 configure & build preset exact contract.
        self.assertIn("rocm-gfx1030", cfg_by_name, "Missing configurePreset 'rocm-gfx1030'")
        rcfg = cfg_by_name["rocm-gfx1030"]
        self.assertEqual(rcfg.get("generator"), "Ninja")
        self.assertEqual(rcfg.get("binaryDir"), "${sourceDir}/build/rocm-gfx1030")
        cv = rcfg.get("cacheVariables", {})
        expected_exact = {
            "HERD_ROCM_BUILD": "ON",
            "STRATA_ENABLE_HIP": "ON",
            "CMAKE_HIP_ARCHITECTURES": "gfx1030",
            "CMAKE_PREFIX_PATH": "/opt/rocm",
            "CMAKE_HIP_COMPILER": "/opt/rocm/lib/llvm/bin/clang++",
            "CMAKE_BUILD_TYPE": "Release",
            "HERD_ATTACH_SEAMS": "ON",
            "HERD_BUILD_UPSTREAM": "ON",
            "STRATA_BUILD_POLY": "ON",
            "STRATA_BUILD_TESTS": "OFF",
        }
        for k, v in expected_exact.items():
            self.assertEqual(cv.get(k), v, f"rocm-gfx1030 cacheVariable {k!r} mismatch")
        self.assertNotEqual(cv.get("HERD_CANONICAL_SAGE"), "ON", "rocm-gfx1030 must not set HERD_CANONICAL_SAGE=ON")
        self.assertNotEqual(cv.get("STRATA_ENABLE_CUDA"), "ON", "rocm-gfx1030 must not enable CUDA alongside HIP")

        raw_feats = [f.strip() for f in cv.get("HERD_FEATURES", "").split(",") if f.strip()]
        self.assertEqual(len(raw_feats), len(set(raw_feats)), f"Duplicate entries in HERD_FEATURES: {raw_feats}")
        self.assertEqual(
            set(raw_feats),
            EXPECTED_HIP_FEATURES,
            f"rocm-gfx1030 HERD_FEATURES mismatch: got {set(raw_feats)}, expected {EXPECTED_HIP_FEATURES}",
        )

        self.assertIn("rocm-gfx1030", bld_by_name, "Missing buildPreset 'rocm-gfx1030'")
        rbld = bld_by_name["rocm-gfx1030"]
        self.assertEqual(rbld.get("configurePreset"), "rocm-gfx1030")
        self.assertIn("strata-poly", rbld.get("targets", []))

    def test_r6_r7_cmakelists_truth_tables_and_canonical_guard(self) -> None:
        cm_path = WORKTREE_REPO / "CMakeLists.txt"
        self.assertTrue(cm_path.is_file(), f"Missing {cm_path}")
        cur_txt = cm_path.read_text(encoding="utf-8")
        base_res = run_cmd(["git", "show", f"{EXPECTED_BASE_COMMIT}:CMakeLists.txt"], cwd=MAIN_REPO)
        self.assertEqual(base_res.returncode, 0, base_res.stderr)
        base_txt = base_res.stdout

        # R6: HERD_CANONICAL_SAGE guards verbatim intact.
        for pattern in (
            r'if\(HERD_CANONICAL_SAGE AND NOT CMAKE_BINARY_DIR STREQUAL "\$\{CMAKE_CURRENT_SOURCE_DIR\}/build/wip-sage"\)\s*message\(FATAL_ERROR "Use the wip-sage build directory"\)\s*endif\(\)',
            r'set\(_herd_sage_features "[^"]+"\)\s*if\(HERD_CANONICAL_SAGE AND \(.*?\)\)\s*message\(FATAL_ERROR "The wip-sage preset\'s toolchain, feature graph and tests are one configuration"\)\s*endif\(\)',
        ):
            m_base = re.search(pattern, base_txt, re.S)
            m_cur = re.search(pattern, cur_txt, re.S)
            self.assertIsNotNone(m_base, "Sanity: base pattern missing")
            self.assertIsNotNone(m_cur, f"HERD_CANONICAL_SAGE guard missing or altered: {pattern}")
            self.assertEqual(m_cur.group(0), m_base.group(0), "HERD_CANONICAL_SAGE guard must remain verbatim")

        # R7a: Top-level entry gate evaluated exhaustively over 2^5 = 32 combinations.
        clean = strip_cmake_comments(cur_txt)
        entry_m = re.search(
            r"cmake_minimum_required\([^)]*\)\s*if\(([^)]+)\)\s*message\(\s*FATAL_ERROR",
            clean,
            re.S,
        )
        self.assertIsNotNone(entry_m, "Top-level build mode guard not found in CMakeLists.txt")
        entry_expr = entry_m.group(1)
        flags5 = (
            "HERD_CANONICAL_SAGE",
            "HERD_CUDA_BUILD",
            "HERD_MUSA_BUILD",
            "HERD_ROCM_BUILD",
            "HERD_CPU_REFERENCE",
        )
        for bits in itertools.product((False, True), repeat=5):
            env = dict(zip(flags5, bits))
            actual_fatal = eval_cmake_bool_condition(entry_expr, env)
            expected_fatal = not any(bits)
            self.assertEqual(
                actual_fatal,
                expected_fatal,
                f"Entry gate truth-table mismatch for {env}: expr={entry_expr!r}",
            )

        # R7b: HERD_CPU_REFERENCE mutual exclusion evaluated over all 2^4 = 16 product-flag combinations.
        cpu_m = re.search(
            r"if\(\s*HERD_CPU_REFERENCE\s*\)\s*if\(([^)]+)\)\s*message\(\s*FATAL_ERROR",
            clean,
            re.S,
        )
        self.assertIsNotNone(cpu_m, "HERD_CPU_REFERENCE mutual-exclusion block not found")
        mutex_expr = cpu_m.group(1)
        flags4 = ("HERD_CANONICAL_SAGE", "HERD_CUDA_BUILD", "HERD_MUSA_BUILD", "HERD_ROCM_BUILD")
        for bits in itertools.product((False, True), repeat=4):
            env = dict(zip(flags4, bits))
            actual_fatal = eval_cmake_bool_condition(mutex_expr, env)
            expected_fatal = any(bits)
            self.assertEqual(
                actual_fatal,
                expected_fatal,
                f"HERD_CPU_REFERENCE mutex truth-table mismatch for {env}: expr={mutex_expr!r}",
            )

    def test_r8_verify_modules_21_of_21(self) -> None:
        script = WORKTREE_REPO / "tools" / "verify_modules.py"
        self.assertTrue(script.is_file(), f"Missing {script}")
        res = run_cmd([sys.executable, "-B", str(script), "--root", str(WORKTREE_REPO)])
        self.assertEqual(
            res.returncode,
            0,
            f"verify_modules.py failed (rc={res.returncode}):\n{res.stdout}\n{res.stderr}",
        )
        self.assertIn("21/21 checks passed", res.stdout)

    # ---- Subset {R9, R10, R11}: gdn_leap.hip preprocessor, ple_block_sum_256 contract, mutants, oracle ----

    def test_r9_gdn_leap_hip_preprocessor_all_modes_no_forbidden_intrinsics(self) -> None:
        gdn_path = WORKTREE_REPO / "features" / "leapquant-v3" / "src" / "gdn_leap.hip"
        self.assertTrue(gdn_path.is_file(), f"Missing {gdn_path}")
        src = gdn_path.read_text(encoding="utf-8")

        # Table-driven check across Algorithm G compile-mode coordinates.
        for mode_name, (macros, family) in PP_MODES.items():
            with self.subTest(mode=mode_name):
                active = preprocess_active_lines(src, macros)
                self.assertGreater(len(active), 100, f"{mode_name} unexpectedly expanded to empty file")
                if family == "hip":
                    hits: list[str] = []
                    for lineno, line in active:
                        cleaned = strip_c_comments_and_strings(line)
                        for m in FORBIDDEN_HIP_RE.finditer(cleaned):
                            hits.append(f"L{lineno}: {m.group(1)} in `{line.strip()}`")
                    self.assertEqual(
                        hits,
                        [],
                        f"HIP mode {mode_name} exposed forbidden CUDA/MUSA intrinsics:\n" + "\n".join(hits[:25]),
                    )

    def test_r10_r11_live_ple_block_sum_256_contract_and_wave32_ieee754_oracle(self) -> None:
        gdn_path = WORKTREE_REPO / "features" / "leapquant-v3" / "src" / "gdn_leap.hip"
        self.assertTrue(gdn_path.is_file(), f"Missing {gdn_path}")
        src = gdn_path.read_text(encoding="utf-8")

        # Verify both HIP and CUDA branches remain structurally valid and faithful.
        for mode_name, (macros, family) in PP_MODES.items():
            with self.subTest(mode=mode_name):
                plan = analyze_ple_block_sum_256(src, macros, expected_kind=family)
                self.assertEqual(
                    plan.violations,
                    [],
                    f"ple_block_sum_256 failed contract in {mode_name}: {plan.violations}",
                )

        # Drive the parsed HIP plan through the strict 256-thread 8-warp wave32 IEEE-754 oracle.
        hip_plan = analyze_ple_block_sum_256(src, PP_MODES["HIP_GFX1030_DEV"][0], expected_kind="hip")
        self.assertEqual(hip_plan.violations, [])

        for vec_name, vec in build_oracle_vectors():
            with self.subTest(vector=vec_name):
                expected = reference_ieee754_wave32_tree_sum(vec)
                expected_bits = f32_bits(expected)
                for race_mode in ("synchronous", "warp0_ahead_no_sync1", "warp7_early_no_sync2"):
                    got_all = simulate_ple_plan_wave32(hip_plan, vec, race_mode=race_mode)
                    self.assertEqual(len(got_all), 256)
                    for tid, val in enumerate(got_all):
                        self.assertEqual(
                            f32_bits(val),
                            expected_bits,
                            f"{vec_name} ({race_mode}) tid={tid}: got {val!r} (0x{f32_bits(val):08x}) "
                            f"!= oracle {expected!r} (0x{expected_bits:08x})",
                        )

    def test_r10_adversarial_mutant_kill_matrix(self) -> None:
        """Verify our static + wave32 simulator kills 13/13 targeted ple_block_sum_256 mutants by exact cause."""
        # Prefer live worktree ple_block_sum_256 if already green; fall back to CANONICAL_PLE_REF in RED phase.
        base_src = CANONICAL_PLE_REF
        gdn_path = WORKTREE_REPO / "features" / "leapquant-v3" / "src" / "gdn_leap.hip"
        if gdn_path.is_file():
            try:
                live_fn = extract_function_block(gdn_path.read_text(encoding="utf-8"), "ple_block_sum_256")
                live_plan = analyze_ple_block_sum_256(live_fn, PP_MODES["HIP_GFX1030_DEV"][0], expected_kind="hip")
                if not live_plan.violations:
                    base_src = live_fn
            except ValueError:
                pass

        # Sanity: baseline itself must have zero violations and pass oracle across all race modes.
        hip_macros = PP_MODES["HIP_GFX1030_DEV"][0]
        cuda_macros = PP_MODES["CUDA_SM86_DEV"][0]
        base_hip = analyze_ple_block_sum_256(base_src, hip_macros, expected_kind="hip")
        base_cuda = analyze_ple_block_sum_256(base_src, cuda_macros, expected_kind="cuda")
        self.assertEqual(base_hip.violations, [], f"Baseline HIP invalid: {base_hip.violations}")
        self.assertEqual(base_cuda.violations, [], f"Baseline CUDA invalid: {base_cuda.violations}")

        # Table: (mutant_id, transform, target_mode, expected_rule_id, requires_oracle_falsification)
        mutants: list[tuple[str, Callable[[str], str], str, str, bool]] = [
            (
                "M01_DROP_CUDACC_GUARD",
                lambda s: re.sub(
                    r"#if\s+defined\(__CUDACC__\)(.*?)#else.*?#endif",
                    r"\1",
                    s,
                    flags=re.S,
                ),
                "HIP_GFX1030_DEV",
                "R9_BARE_SHFL_SYNC",
                False,
            ),
            (
                "M02_INVERT_CUDACC_GUARD",
                lambda s: s.replace("#if defined(__CUDACC__)", "#if !defined(__CUDACC__)"),
                "HIP_GFX1030_DEV",
                "R9_BARE_SHFL_SYNC",
                False,
            ),
            (
                "M03_DROP_STAGE1_OFF16",
                lambda s: re.sub(r"[^\n]*__shfl_xor\(\s*v\s*,\s*16[^\n]*\n", "", s),
                "HIP_GFX1030_DEV",
                "R10_BAD_STAGE1_OFFSETS",
                True,
            ),
            (
                "M04_DROP_STAGE1_OFF1",
                lambda s: re.sub(r"[^\n]*__shfl_xor\(\s*v\s*,\s*1\b[^\n]*\n", "", s),
                "HIP_GFX1030_DEV",
                "R10_BAD_STAGE1_OFFSETS",
                True,
            ),
            (
                "M05_BAD_STAGE1_WIDTH_16",
                lambda s: re.sub(r"__shfl_xor\(\s*v\s*,\s*16\s*(?:,\s*[^)]+)?\)", "__shfl_xor(v, 16, 16)", s),
                "HIP_GFX1030_DEV",
                "R10_BAD_STAGE1_WIDTH",
                True,
            ),
            (
                "M06_BAD_STAGE1_WIDTH_64",
                lambda s: re.sub(r"__shfl_xor\(\s*v\s*,\s*16\s*(?:,\s*[^)]+)?\)", "__shfl_xor(v, 16, 64)", s),
                "HIP_GFX1030_DEV",
                "R10_BAD_STAGE1_WIDTH",
                True,
            ),
            (
                "M07_DROP_STAGE2_CROSS_WARP",
                lambda s: re.sub(r"[^\n]*__shfl_xor\(\s*tot\s*,[^\n]*\n", "", s),
                "HIP_GFX1030_DEV",
                "R10_BAD_STAGE2_OFFSETS",
                True,
            ),
            (
                "M08_DROP_STAGE2_OFF4",
                lambda s: re.sub(r"[^\n]*__shfl_xor\(\s*tot\s*,\s*4[^\n]*\n", "", s),
                "HIP_GFX1030_DEV",
                "R10_BAD_STAGE2_OFFSETS",
                True,
            ),
            (
                "M09_BAD_STAGE2_WIDTH_4",
                lambda s: re.sub(r"__shfl_xor\(\s*tot\s*,\s*4\s*(?:,\s*[^)]+)?\)", "__shfl_xor(tot, 4, 4)", s),
                "HIP_GFX1030_DEV",
                "R10_BAD_STAGE2_WIDTH",
                True,
            ),
            (
                "M10_DROP_FIRST_SYNCTHREADS",
                lambda s: s.replace("__syncthreads();", "", 1),
                "HIP_GFX1030_DEV",
                "R10_MISSING_SYNC1",
                True,
            ),
            (
                "M11_DROP_SECOND_SYNCTHREADS",
                lambda s: s[::-1].replace("__syncthreads();"[::-1], "", 1)[::-1],
                "HIP_GFX1030_DEV",
                "R10_MISSING_SYNC2",
                True,
            ),
            (
                "M12_MISSING_ZERO_INIT_TOT",
                lambda s: s.replace("float tot = 0.0f;", "float tot;"),
                "HIP_GFX1030_DEV",
                "R10_MISSING_TOT_ZERO_INIT",
                False,
            ),
            (
                "M13_WRONG_LEADER_MASK",
                lambda s: s.replace("(tid & 31) == 0", "(tid & 15) == 0"),
                "HIP_GFX1030_DEV",
                "R10_BAD_LEADER_WRITE",
                True,
            ),
        ]

        probe_vecs = [
            ("impulse_tid31", [3.5 if i == 31 else 0.0 for i in range(256)]),
            ("impulse_tid255", [-19.75 if i == 255 else 0.0 for i in range(256)]),
            ("positive_ramp", [f32(1.0 + i * 0.0125) for i in range(256)]),
        ]

        for mid, mutator, mode_name, expected_rule, check_sim in mutants:
            with self.subTest(mutant=mid):
                mutated = mutator(base_src)
                self.assertNotEqual(mutated, base_src, f"Mutant {mid} produced no diff against baseline")
                macros, family = PP_MODES[mode_name]
                plan = analyze_ple_block_sum_256(mutated, macros, expected_kind=family)
                rule_ids = {rid for rid, _ in plan.violations}
                self.assertIn(
                    expected_rule,
                    rule_ids,
                    f"Mutant {mid} escaped static rule {expected_rule}; got {plan.violations}",
                )
                if check_sim:
                    # Also prove behavioral falsification in the wave32 IEEE-754 simulator.
                    falsified = False
                    for _, vec in probe_vecs:
                        expected_bits = f32_bits(reference_ieee754_wave32_tree_sum(vec))
                        for rmode in ("synchronous", "warp0_ahead_no_sync1", "warp7_early_no_sync2"):
                            try:
                                got = simulate_ple_plan_wave32(plan, vec, race_mode=rmode)
                            except ValueError:
                                falsified = True
                                break
                            if any(math.isnan(x) or f32_bits(x) != expected_bits for x in got):
                                falsified = True
                                break
                        if falsified:
                            break
                    self.assertTrue(
                        falsified,
                        f"Mutant {mid} was NOT behaviorally falsified by the wave32 IEEE-754 simulator",
                    )


if __name__ == "__main__":
    unittest.main(verbosity=2)
