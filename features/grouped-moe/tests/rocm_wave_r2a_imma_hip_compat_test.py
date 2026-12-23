#!/usr/bin/env python3
"""Wave R2-A adversarial contract, C++20 overload/trap oracle, and mutant-kill suite.

Verifies the ROCm gfx1030 udot4 compatibility layer (`herd_rocm_compat.cuh`),
0-IMMA pure-dot4 HIP porting of `imma_repack`, `imma_u4_experts`, and
`imma_gr_u4_asym`, `features/grouped-moe/CMakeLists.txt` wiring, MUSA
non-regression, and `tools/verify_modules.py` 21/21 integrity.

Run:
    python3 -B /home/kunweiz/PolyStrataHerd-rocm/features/grouped-moe/tests/rocm_wave_r2a_imma_hip_compat_test.py -v
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
import tempfile
import unittest
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

WORKTREE_REPO = Path(
    os.environ.get("HERD_ROCM_WORKTREE", "/home/kunweiz/PolyStrataHerd-rocm")
).resolve()
MAIN_REPO = Path(
    os.environ.get("HERD_MAIN_REPO", "/home/kunweiz/PolyStrataHerd")
).resolve()
EXPECTED_BASE_COMMIT = "6a6be9e8b8cb9baa728a9ec258ca63720f85cbe5"

GROUPED_MOE_DIR = WORKTREE_REPO / "features" / "grouped-moe"
SRC_DIR = GROUPED_MOE_DIR / "src"
COMPAT_HEADER = SRC_DIR / "herd_rocm_compat.cuh"
CMAKE_FILE = GROUPED_MOE_DIR / "CMakeLists.txt"

IMMA_MODULES = (
    ("imma_repack", SRC_DIR / "imma_repack.hpp", SRC_DIR / "imma_repack.hip"),
    ("imma_u4_experts", SRC_DIR / "imma_u4_experts.hpp", SRC_DIR / "imma_u4_experts.hip"),
    ("imma_gr_u4_asym", SRC_DIR / "imma_gr_u4_asym.hpp", SRC_DIR / "imma_gr_u4_asym.hip"),
)

# Algorithm G compilation-mode coordinate axis (5 distinct build passes):
#  - HIP_CXX_HOST: g++ compiling host .cpp (seams.cpp) with STRATA_USE_HIP=1 only
#  - HIP_GFX1030_DEV: hipcc/clang++ compiling .hip device pass for gfx1030
#  - HIP_HOST_PASS: hipcc/clang++ compiling .hip host pass
#  - MUSA_MP21_DEV: musa-nvcc/mcc compiling .hip for mp_21 (non-regression)
#  - CUDA_SM86_DEV: nvcc compiling CUDA build (must stay isolated from HIP/MUSA)
COMPILE_MODES: dict[str, dict[str, int]] = {
    "HIP_CXX_HOST": {
        "STRATA_USE_HIP": 1,
    },
    "HIP_GFX1030_DEV": {
        "STRATA_USE_HIP": 1,
        "__HIPCC__": 1,
        "__HIP_PLATFORM_AMD__": 1,
        "__HIP_DEVICE_COMPILE__": 1,
        "__gfx1030__": 1,
    },
    "HIP_HOST_PASS": {
        "STRATA_USE_HIP": 1,
        "__HIPCC__": 1,
        "__HIP_PLATFORM_AMD__": 1,
    },
    "MUSA_MP21_DEV": {
        "__MUSA_BUILD__": 1,
        "__MUSA_ARCH__": 210,
        "__CUDACC__": 1,
        "__CUDA_ARCH__": 800,
    },
    "CUDA_SM86_DEV": {
        "__CUDACC__": 1,
        "__CUDA_ARCH__": 860,
    },
}

# Known MUSA-only IMMA kernels (must be absent in HIP, intact in MUSA).
KNOWN_IMMA_KERNELS = (
    "imma_u8_c64_direct_decode_kernel",
    "imma_u4_c64_direct_decode_kernel",
    "imma_u4_shared_gate_up_swiglu_kernel",
    "imma_u4_dense_prefill_128x128_kernel",
    "imma_u4_moe_decode_down_compact_kernel",
    "imma_u4_moe_prefill_gate_up_swiglu_kernel",
    "imma_u4_moe_prefill_down_scatter_kernel",
)


def run_cmd(cmd: list[str], cwd: Path | None = None, timeout: int = 120) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        cmd,
        cwd=str(cwd) if cwd else None,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        timeout=timeout,
    )


# ---------------------------------------------------------------------------
# Lightweight exact C/C++ conditional-compilation preprocessor
# ---------------------------------------------------------------------------

def _strip_comments_preserve_lines(text: str) -> str:
    """Strip /* ... */ and // ... comments while preserving line structure and strings."""
    out: list[str] = []
    i = 0
    n = len(text)
    in_str = ""
    while i < n:
        c = text[i]
        if in_str:
            out.append(c)
            if c == "\\" and i + 1 < n:
                out.append(text[i + 1])
                i += 2
                continue
            if c == in_str:
                in_str = ""
            i += 1
            continue
        if c in ('"', "'"):
            in_str = c
            out.append(c)
            i += 1
            continue
        if c == "/" and i + 1 < n and text[i + 1] == "/":
            while i < n and text[i] != "\n":
                i += 1
            continue
        if c == "/" and i + 1 < n and text[i + 1] == "*":
            i += 2
            while i + 1 < n and not (text[i] == "*" and text[i + 1] == "/"):
                if text[i] == "\n":
                    out.append("\n")
                i += 1
            i += 2
            continue
        out.append(c)
        i += 1
    return "".join(out)


def _join_continued_directives(text: str) -> list[tuple[int, str]]:
    """Join backslash-continued preprocessor lines, keeping 1-based starting line numbers."""
    raw_lines = text.splitlines()
    result: list[tuple[int, str]] = []
    i = 0
    while i < len(raw_lines):
        start_ln = i + 1
        line = raw_lines[i]
        if line.lstrip().startswith("#"):
            buf = line
            while buf.endswith("\\") and i + 1 < len(raw_lines):
                i += 1
                buf = buf[:-1] + " " + raw_lines[i]
            result.append((start_ln, buf))
        else:
            result.append((start_ln, line))
        i += 1
    return result


class _ExprParser:
    """Recursive-descent evaluator for C preprocessor #if / #elif integer expressions."""

    TOKEN_RE = re.compile(
        r"\s*(?:(defined)\s*\(\s*([A-Za-z_]\w*)\s*\)"
        r"|(defined)\s+([A-Za-z_]\w*)"
        r"|(__has_builtin)\s*\(\s*([A-Za-z_]\w*)\s*\)"
        r"|(0[xX][0-9a-fA-F]+[uUlL]*|\d+[uUlL]*)"
        r"|(<<|>>|<=|>=|==|!=|&&|\|\|)"
        r"|([A-Za-z_]\w*)"
        r"|([()!~+\-*/%&|^?:]))"
    )

    def __init__(self, expr: str, macros: dict[str, int], builtins: set[str]) -> None:
        self.macros = macros
        self.builtins = builtins
        self.tokens: list[tuple[str, str]] = []
        pos = 0
        while pos < len(expr):
            if expr[pos].isspace():
                pos += 1
                continue
            m = self.TOKEN_RE.match(expr, pos)
            if not m:
                raise ValueError(f"Unrecognized preprocessor token near: {expr[pos:pos+30]!r}")
            pos = m.end()
            if m.group(1):
                self.tokens.append(("NUM", "1" if m.group(2) in macros else "0"))
            elif m.group(3):
                self.tokens.append(("NUM", "1" if m.group(4) in macros else "0"))
            elif m.group(5):
                self.tokens.append(("NUM", "1" if m.group(6) in builtins else "0"))
            elif m.group(7):
                self.tokens.append(("NUM", m.group(7).rstrip("uUlL")))
            elif m.group(8):
                self.tokens.append(("OP", m.group(8)))
            elif m.group(9):
                val = macros.get(m.group(9), 0)
                self.tokens.append(("NUM", str(val)))
            elif m.group(10):
                self.tokens.append(("OP", m.group(10)))
        self.idx = 0

    def peek(self) -> tuple[str, str] | None:
        return self.tokens[self.idx] if self.idx < len(self.tokens) else None

    def consume(self, expected: str | None = None) -> tuple[str, str]:
        tok = self.tokens[self.idx]
        if expected is not None and tok[1] != expected:
            raise ValueError(f"Expected {expected!r}, got {tok!r}")
        self.idx += 1
        return tok

    def parse(self) -> int:
        if not self.tokens:
            return 0
        return self._ternary()

    def _ternary(self) -> int:
        cond = self._or()
        if self.peek() == ("OP", "?"):
            self.consume("?")
            tval = self._ternary()
            self.consume(":")
            fval = self._ternary()
            return tval if cond else fval
        return cond

    def _or(self) -> int:
        v = self._and()
        while self.peek() == ("OP", "||"):
            self.consume()
            rhs = self._and()
            v = 1 if (v or rhs) else 0
        return v

    def _and(self) -> int:
        v = self._bitor()
        while self.peek() == ("OP", "&&"):
            self.consume()
            rhs = self._bitor()
            v = 1 if (v and rhs) else 0
        return v

    def _bitor(self) -> int:
        v = self._bitxor()
        while self.peek() == ("OP", "|"):
            self.consume()
            v |= self._bitxor()
        return v

    def _bitxor(self) -> int:
        v = self._bitand()
        while self.peek() == ("OP", "^"):
            self.consume()
            v ^= self._bitand()
        return v

    def _bitand(self) -> int:
        v = self._eq()
        while self.peek() == ("OP", "&"):
            self.consume()
            v &= self._eq()
        return v

    def _eq(self) -> int:
        v = self._rel()
        while self.peek() in (("OP", "=="), ("OP", "!=")):
            op = self.consume()[1]
            r = self._rel()
            v = 1 if ((v == r) if op == "==" else (v != r)) else 0
        return v

    def _rel(self) -> int:
        v = self._shift()
        while self.peek() in (("OP", "<"), ("OP", ">"), ("OP", "<="), ("OP", ">=")):
            op = self.consume()[1]
            r = self._shift()
            v = 1 if (
                (v < r) if op == "<" else
                (v > r) if op == ">" else
                (v <= r) if op == "<=" else
                (v >= r)
            ) else 0
        return v

    def _shift(self) -> int:
        v = self._add()
        while self.peek() in (("OP", "<<"), ("OP", ">>")):
            op = self.consume()[1]
            r = self._add()
            v = (v << r) if op == "<<" else (v >> r)
        return v

    def _add(self) -> int:
        v = self._mul()
        while self.peek() in (("OP", "+"), ("OP", "-")):
            op = self.consume()[1]
            r = self._mul()
            v = (v + r) if op == "+" else (v - r)
        return v

    def _mul(self) -> int:
        v = self._unary()
        while self.peek() in (("OP", "*"), ("OP", "/"), ("OP", "%")):
            op = self.consume()[1]
            r = self._unary()
            if op == "*":
                v *= r
            elif op == "/":
                v = 0 if r == 0 else int(v / r)
            else:
                v = 0 if r == 0 else v % r
        return v

    def _unary(self) -> int:
        tok = self.peek()
        if tok == ("OP", "!"):
            self.consume()
            return 0 if self._unary() else 1
        if tok == ("OP", "~"):
            self.consume()
            return ~self._unary()
        if tok == ("OP", "-"):
            self.consume()
            return -self._unary()
        if tok == ("OP", "+"):
            self.consume()
            return +self._unary()
        if tok == ("OP", "("):
            self.consume("(")
            v = self._ternary()
            self.consume(")")
            return v
        if tok and tok[0] == "NUM":
            self.consume()
            return int(tok[1], 0)
        raise ValueError(f"Unexpected token in preprocessor expression: {tok!r}")


def _extract_cmake_hip_defines(cmake_text: str) -> dict[str, int]:
    """Extract extra compile definitions passed to herd_feature_grouped-moe in HIP mode."""
    defs: dict[str, int] = {}
    for m in re.finditer(
        r"target_compile_definitions\s*\(\s*herd_feature_grouped-moe\b([^)]*)\)",
        cmake_text,
        re.S,
    ):
        body = m.group(1)
        for dm in re.finditer(r"\b([A-Z][A-Z0-9_]+)(?:=(\d+))?\b", body):
            key = dm.group(1)
            if key in {"PRIVATE", "PUBLIC", "INTERFACE"}:
                continue
            defs[key] = int(dm.group(2)) if dm.group(2) else 1
    return defs


def preprocess_active_code(
    text: str,
    base_macros: dict[str, int],
    *,
    include_dir: Path | None = None,
    builtins: set[str] | None = None,
    follow_local_macros: tuple[str, ...] = ("herd_rocm_compat.cuh", "imma_repack.hpp", "imma_u4_experts.hpp", "imma_gr_u4_asym.hpp"),
    _visited: set[str] | None = None,
) -> tuple[str, dict[str, int]]:
    """Return active lines (with original line-number spacing) and final macro table."""
    macros = dict(base_macros)
    if builtins is None:
        builtins = (
            {"__builtin_amdgcn_udot4", "__builtin_amdgcn_sdot4", "__builtin_amdgcn_sudot4"}
            if macros.get("__HIP_PLATFORM_AMD__") or macros.get("__HIPCC__")
            else set()
        )
    visited = set(_visited) if _visited else set()

    stripped = _strip_comments_preserve_lines(text)
    entries = _join_continued_directives(stripped)
    # Stack frames: [parent_active, branch_taken, current_active]
    stack: list[list[bool]] = []
    active_lines: list[str] = []

    def is_active() -> bool:
        return all(frame[2] for frame in stack)

    for _ln, line in entries:
        s = line.lstrip()
        if s.startswith("#"):
            m = re.match(r"^#\s*([a-zA-Z_]\w*)(.*)$", s)
            if not m:
                continue
            directive = m.group(1)
            rest = m.group(2).strip()
            if directive == "ifdef":
                name = rest.split()[0] if rest else ""
                p_act = is_active()
                cond = (name in macros) if p_act else False
                stack.append([p_act, cond, p_act and cond])
            elif directive == "ifndef":
                name = rest.split()[0] if rest else ""
                p_act = is_active()
                cond = (name not in macros) if p_act else False
                stack.append([p_act, cond, p_act and cond])
            elif directive == "if":
                p_act = is_active()
                cond = bool(_ExprParser(rest, macros, builtins).parse()) if p_act else False
                stack.append([p_act, cond, p_act and cond])
            elif directive == "elif":
                if not stack:
                    raise ValueError("Unmatched #elif")
                p_act, taken, _ = stack[-1]
                cond = (bool(_ExprParser(rest, macros, builtins).parse()) if (p_act and not taken) else False)
                stack[-1][1] = taken or cond
                stack[-1][2] = p_act and cond
            elif directive == "else":
                if not stack:
                    raise ValueError("Unmatched #else")
                p_act, taken, _ = stack[-1]
                stack[-1][2] = p_act and (not taken)
                stack[-1][1] = True
            elif directive == "endif":
                if not stack:
                    raise ValueError("Unmatched #endif")
                stack.pop()
            elif is_active():
                active_lines.append(line)
                if directive == "define":
                    dm = re.match(r"^([A-Za-z_]\w*)(?:\s+(.*))?$", rest)
                    if dm and not re.match(r"^[A-Za-z_]\w*\(", rest):
                        mname = dm.group(1)
                        mval = (dm.group(2) or "1").strip()
                        try:
                            macros[mname] = int(mval.rstrip("uUlL"), 0)
                        except ValueError:
                            macros[mname] = 1
                elif directive == "undef":
                    uname = rest.split()[0] if rest else ""
                    macros.pop(uname, None)
                elif directive == "include" and include_dir is not None:
                    im = re.match(r'^"([^"]+)"$', rest)
                    if im and im.group(1) in follow_local_macros and im.group(1) not in visited:
                        inc_path = include_dir / im.group(1)
                        if inc_path.is_file():
                            visited.add(im.group(1))
                            _, inc_macros = preprocess_active_code(
                                inc_path.read_text(encoding="utf-8"),
                                macros,
                                include_dir=include_dir,
                                builtins=builtins,
                                follow_local_macros=follow_local_macros,
                                _visited=visited,
                            )
                            macros.update(inc_macros)
        else:
            if is_active():
                active_lines.append(line)

    if stack:
        raise ValueError(f"Unclosed preprocessor conditionals: depth={len(stack)}")
    return "\n".join(active_lines), macros


# ---------------------------------------------------------------------------
# Code structural extraction helpers
# ---------------------------------------------------------------------------

def extract_brace_block(text: str, open_brace_idx: int) -> str:
    """Extract balanced {...} block starting at open_brace_idx."""
    depth = 0
    in_str = ""
    i = open_brace_idx
    n = len(text)
    while i < n:
        c = text[i]
        if in_str:
            if c == "\\" and i + 1 < n:
                i += 2
                continue
            if c == in_str:
                in_str = ""
            i += 1
            continue
        if c in ('"', "'"):
            in_str = c
            i += 1
            continue
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                return text[open_brace_idx : i + 1]
        i += 1
    raise ValueError("Unbalanced braces")


def extract_function_body(text: str, func_name: str) -> str | None:
    """Extract the full body {...} of a top-level / namespace-level C++ function definition."""
    pat = re.compile(
        rf"(?:^|\n)[ \t]*(?:template\s*<[^;{{}}]*>\s*)?"
        rf"(?:(?:inline|static|extern\s+\"C\"|__global__|__device__|__host__|__forceinline__|constexpr)\s+)*"
        rf"[A-Za-z_][\w:*&<>\s]*?\b{re.escape(func_name)}\s*\(",
        re.M,
    )
    for m in pat.finditer(text):
        # Scan matching ')'
        i = m.end() - 1
        depth = 0
        n = len(text)
        while i < n:
            if text[i] == "(":
                depth += 1
            elif text[i] == ")":
                depth -= 1
                if depth == 0:
                    i += 1
                    break
            i += 1
        # Skip trailing qualifiers (const, noexcept)
        tail = text[i : min(n, i + 120)]
        tm = re.match(r"\s*(?:const\s*)?(?:noexcept(?:\s*\([^)]*\))?\s*)?([;{])", tail)
        if tm and tm.group(1) == "{":
            brace_pos = i + tm.start(1)
            return extract_brace_block(text, brace_pos)
    return None


def extract_non_inline_decls(hpp_active: str) -> set[str]:
    """Extract non-inline free function declarations inside namespace herd::grouped_moe."""
    decls: set[str] = set()
    # Strip struct/class bodies so member functions don't pollute free-function checks.
    cleaned = re.sub(r"\b(?:struct|class)\s+\w+[^{;]*\{[^{}]*\}\s*;", "", hpp_active, flags=re.S)
    for m in re.finditer(
        r"(?:^|\n)[ \t]*((?:(?:inline|static|constexpr|extern)\s+)*)"
        r"((?:bool|void|size_t|std::size_t|int|const\s+Imma\w+\*|void\*))\s+"
        r"(imma_[A-Za-z0-9_]+)\s*\([^;{}]*\)\s*(?:const\s*)?(?:noexcept\s*)?([;{])",
        cleaned,
        re.M,
    ):
        quals = m.group(1)
        fname = m.group(3)
        term = m.group(4)
        if term == ";" and "inline" not in quals and "constexpr" not in quals:
            decls.add(fname)
    return decls


def extract_defined_global_kernels(hip_active: str) -> set[str]:
    """Return every __global__ kernel name defined in active HIP source (handles launch_bounds before or after void)."""
    kernels: set[str] = set()
    for m in re.finditer(
        r"__global__\s+(?:(?:static|inline)\s+)*"
        r"(?:__launch_bounds__\s*\([^)]*\)\s*)?"
        r"void\s+"
        r"(?:__launch_bounds__\s*\([^)]*\)\s*)?"
        r"([A-Za-z_]\w*)\s*\(",
        hip_active,
        re.S,
    ):
        kernels.add(m.group(1))
    return kernels


def extract_launched_kernels(code_block: str) -> list[str]:
    """Return every kernel name invoked via name<...><<<...>>> or name<<<...>>>."""
    found: list[str] = []
    for m in re.finditer(
        r"\b([A-Za-z_]\w*)(?:\s*<[^;{}()]*?>)?\s*<<<",
        code_block,
    ):
        found.append(m.group(1))
    return found


# ---------------------------------------------------------------------------
# Pure validators (shared between live repo checks and adversarial mutant matrix)
# ---------------------------------------------------------------------------

def audit_compat_header_static(header_text: str) -> list[tuple[str, str]]:
    """Return list of (rule_id, message) violations for herd_rocm_compat.cuh."""
    violations: list[tuple[str, str]] = []
    # Simulate upstream -include hip_compat/intrinsics.hpp pre-defined macros so #ifdef __dp4a -> #undef works identically.
    upstream_hip_macros = {
        **COMPILE_MODES["HIP_GFX1030_DEV"],
        "__dp4a": 1,
        "__shfl_xor_sync": 1,
        "__shfl_down_sync": 1,
        "__shfl_up_sync": 1,
        "__shfl_sync": 1,
        "__ballot_sync": 1,
        "__all_sync": 1,
        "__any_sync": 1,
    }
    hip_active, _ = preprocess_active_code(header_text, upstream_hip_macros)
    musa_active, _ = preprocess_active_code(header_text, COMPILE_MODES["MUSA_MP21_DEV"])

    # R1: __dp4a undef + unsigned udot4 + signed sdot4
    if not re.search(r"^\s*#\s*undef\s+__dp4a\b", hip_active, re.M):
        violations.append(("R1_DP4A_UNDEF_OVERRIDE", "Missing #undef __dp4a in HIP mode"))
    if not re.search(r"^\s*#\s*define\s+__dp4a\s*\(", hip_active, re.M):
        violations.append(("R1_DP4A_REDEFINE", "Missing #define __dp4a(...) dispatch macro in HIP mode"))
    if "__builtin_amdgcn_udot4" not in hip_active:
        violations.append(("R1_DP4A_UNSIGNED_UDOT4", "Missing __builtin_amdgcn_udot4 in HIP mode"))
    if "__builtin_amdgcn_sdot4" not in hip_active:
        violations.append(("R1_DP4A_SIGNED_SDOT4", "Missing __builtin_amdgcn_sdot4 in HIP mode"))

    # Verify unsigned overload body actually invokes udot4 (not sdot4) and signed invokes sdot4 (not udot4).
    u_ty = r"(?:uint32_t|std::uint32_t|unsigned(?:\s+int)?)"
    s_ty = r"(?:int32_t|std::int32_t|int)"
    u_match = re.search(
        rf"\b{u_ty}\s+\w+\s*\(\s*{u_ty}\b[^)]*{u_ty}\b[^)]*{u_ty}\b[^)]*\)\s*(?:noexcept\s*)?\{{([^}}]*)\}}",
        hip_active,
        re.S,
    )
    if not u_match or "__builtin_amdgcn_udot4" not in u_match.group(1) or "__builtin_amdgcn_sdot4" in u_match.group(1):
        violations.append(("R1_DP4A_UNSIGNED_UDOT4", "uint32_t dp4a overload must dispatch exclusively to __builtin_amdgcn_udot4"))
    s_match = re.search(
        rf"\b{s_ty}\s+\w+\s*\(\s*{s_ty}\b[^)]*{s_ty}\b[^)]*{s_ty}\b[^)]*\)\s*(?:noexcept\s*)?\{{([^}}]*)\}}",
        hip_active,
        re.S,
    )
    if not s_match or "__builtin_amdgcn_sdot4" not in s_match.group(1) or "__builtin_amdgcn_udot4" in s_match.group(1):
        violations.append(("R1_DP4A_SIGNED_SDOT4", "int/int32_t dp4a overload must dispatch exclusively to __builtin_amdgcn_sdot4"))

    # R2: warp sync undefs + zero trap on partial mask (0xffffu)
    for macro in ("__shfl_xor_sync", "__shfl_down_sync", "__shfl_sync"):
        if not re.search(rf"^\s*#\s*undef\s+{macro}\b", hip_active, re.M):
            violations.append(("R2_SHFL_UNDEF_NO_TRAP", f"Missing #undef {macro} in HIP mode"))
        if not re.search(rf"^\s*#\s*define\s+{macro}\s*\(", hip_active, re.M):
            violations.append(("R2_SHFL_UNDEF_NO_TRAP", f"Missing #define {macro}(...) in HIP mode"))
    if not re.search(r"^\s*#\s*undef\s+__ballot_sync\b", hip_active, re.M):
        violations.append(("R2_BALLOT_UNDEF_NO_TRAP", "Missing #undef __ballot_sync in HIP mode"))
    if not re.search(r"^\s*#\s*define\s+__ballot_sync\s*\(", hip_active, re.M):
        violations.append(("R2_BALLOT_UNDEF_NO_TRAP", "Missing #define __ballot_sync(...) in HIP mode"))
    if "require_full_wave_mask" in hip_active or "__builtin_trap" in hip_active:
        violations.append(("R2_SHFL_HALF_WAVE_0XFFFF_SAFE", "Compat header must never call require_full_wave_mask or __builtin_trap"))

    # R3: HERD_KEEP_REG_* macros
    if not re.search(r"^\s*#\s*define\s+HERD_KEEP_REG", hip_active, re.M):
        violations.append(("R3_KEEP_REG_HIP_NO_PLUS_R", "Missing HERD_KEEP_REG* macro definitions in HIP mode"))
    if re.search(r'["\']\+R["\']|"\+R"', hip_active):
        violations.append(("R3_KEEP_REG_HIP_NO_PLUS_R", 'HIP mode expands forbidden "+R" MTGPU asm constraint'))
    if not re.search(r"^\s*#\s*define\s+HERD_KEEP_REG", musa_active, re.M):
        violations.append(("R3_KEEP_REG_MUSA_PRESERVES_PLUS_R", "Missing HERD_KEEP_REG* macro definitions in MUSA mode"))
    if '"+R"' not in musa_active:
        violations.append(("R3_KEEP_REG_MUSA_PRESERVES_PLUS_R", 'MUSA mode must preserve "+R" constraint in HERD_KEEP_REG*'))

    return violations


def run_gpp_compat_harness(header_text: str) -> list[tuple[str, str]]:
    """Compile and run a real g++ -std=c++20 -Wall -Wextra -Werror harness against header_text.

    Simulates upstream strata/hip_compat/intrinsics.hpp macro pollution BEFORE including
    herd_rocm_compat.cuh, proving:
      1. __dp4a(u32, u32, u32) routes 100% to udot4 with exact unsigned math (high-bit 0xFF test).
      2. __dp4a(int, int, int) routes 100% to sdot4 with exact signed math (negative byte test).
      3. Mixed-type calls like __dp4a(u32, u32, 0) NEVER silently route to sdot4.
      4. __shfl_xor_sync(0xffffu, ...), __shfl_down_sync, __shfl_sync, __ballot_sync bypass
         upstream require_full_wave_mask(__builtin_trap) with 0 traps.
      5. HERD_KEEP_REG* compiles cleanly in HIP mode without "+R" and expands to "+R" under -D__MUSA_ARCH__=210.
    """
    violations: list[tuple[str, str]] = []

    # Discover which HERD_KEEP_REG* macros the header defines.
    keep_macros = sorted(set(re.findall(r"#\s*define\s+(HERD_KEEP_REG\w*)\s*\(([^)]*)\)", header_text)))

    with tempfile.TemporaryDirectory(prefix="herd_r2a_compat_") as tmp:
        tmp_path = Path(tmp)
        stub_hip = tmp_path / "hip"
        stub_hip.mkdir()
        (tmp_path / "herd_rocm_compat.cuh").write_text(header_text, encoding="utf-8")
        # Empty HIP stub headers in case herd_rocm_compat.cuh includes <hip/hip_runtime.h>.
        (stub_hip / "hip_runtime.h").write_text("#pragma once\n", encoding="utf-8")
        (stub_hip / "hip_fp16.h").write_text("#pragma once\n", encoding="utf-8")

        keep_invocations_hip = []
        keep_invocations_musa = []
        for idx, (mname, params) in enumerate(keep_macros):
            if "..." in params:
                keep_invocations_hip.append(f"    int kr_{idx} = 7; {mname}(kr_{idx}); (void)kr_{idx};")
                keep_invocations_musa.append(f"int MUSA_KEEP_PROBE_{idx} = 0; {mname}(MUSA_KEEP_PROBE_{idx});")
            else:
                plist = [p.strip() for p in params.split(",") if p.strip()]
                nargs = len(plist)
                if nargs == 0:
                    keep_invocations_hip.append(f"    {mname}();")
                    keep_invocations_musa.append(f"{mname}();")
                else:
                    decls = "; ".join(f"int kr_{idx}_{k} = {k + 1}" for k in range(nargs))
                    args = ", ".join(f"kr_{idx}_{k}" for k in range(nargs))
                    voids = "; ".join(f"(void)kr_{idx}_{k}" for k in range(nargs))
                    keep_invocations_hip.append(f"    {decls}; {mname}({args}); {voids};")
                    m_args = ", ".join(f"MUSA_REG_{idx}_{k}" for k in range(nargs))
                    keep_invocations_musa.append(f"{mname}({m_args});")

        harness_cpp = f"""
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <type_traits>

#define __HIPCC__ 1
#define __HIP_PLATFORM_AMD__ 1
#define __HIP_DEVICE_COMPILE__ 1
#define __gfx1030__ 1
#define STRATA_USE_HIP 1
#define __device__
#define __host__
#define __forceinline__ inline

static int g_udot4_calls = 0;
static int g_sdot4_calls = 0;
static int g_upstream_dp4a_calls = 0;
static int g_upstream_trap_calls = 0;
static int g_hip_shfl_xor_calls = 0;
static int g_hip_shfl_down_calls = 0;
static int g_hip_shfl_up_calls = 0;
static int g_hip_shfl_calls = 0;
static int g_hip_ballot_calls = 0;
static int g_last_width = -1;

// Exact hardware-semantics stubs for RDNA2 v_dot4_u32_u8 and v_dot4_i32_i8.
inline uint32_t __builtin_amdgcn_udot4(uint32_t a, uint32_t b, uint32_t c, bool clamp) {{
    ++g_udot4_calls;
    if (clamp) {{ std::fprintf(stderr, "FAIL: udot4 clamp must be false\\n"); std::exit(11); }}
    uint32_t sum = c;
    for (int lane = 0; lane < 4; ++lane) {{
        const uint32_t ba = (a >> (lane * 8)) & 0xffu;
        const uint32_t bb = (b >> (lane * 8)) & 0xffu;
        sum += ba * bb;
    }}
    return sum;
}}

inline int __builtin_amdgcn_sdot4(int a, int b, int c, bool clamp) {{
    ++g_sdot4_calls;
    if (clamp) {{ std::fprintf(stderr, "FAIL: sdot4 clamp must be false\\n"); std::exit(12); }}
    const uint32_t ua = static_cast<uint32_t>(a);
    const uint32_t ub = static_cast<uint32_t>(b);
    uint32_t sum = static_cast<uint32_t>(c);
    for (int lane = 0; lane < 4; ++lane) {{
        const int ba = static_cast<int>(static_cast<int8_t>((ua >> (lane * 8)) & 0xffu));
        const int bb = static_cast<int>(static_cast<int8_t>((ub >> (lane * 8)) & 0xffu));
        sum += static_cast<uint32_t>(ba * bb);
    }}
    return static_cast<int>(sum);
}}

template <typename T>
inline T __shfl_xor(T v, int lane_mask, int width = 32) {{
    ++g_hip_shfl_xor_calls;
    g_last_width = width;
    (void)lane_mask;
    return v;
}}
template <typename T>
inline T __shfl_down(T v, unsigned delta, int width = 32) {{
    ++g_hip_shfl_down_calls;
    g_last_width = width;
    (void)delta;
    return v;
}}
template <typename T>
inline T __shfl_up(T v, unsigned delta, int width = 32) {{
    ++g_hip_shfl_up_calls;
    g_last_width = width;
    (void)delta;
    return v;
}}
template <typename T>
inline T __shfl(T v, int src_lane, int width = 32) {{
    ++g_hip_shfl_calls;
    g_last_width = width;
    (void)src_lane;
    return v;
}}
inline unsigned long long __ballot(int pred) {{
    ++g_hip_ballot_calls;
    return pred ? 0xffffffffull : 0ull;
}}
inline int __all(int pred) {{ return pred ? 1 : 0; }}
inline int __any(int pred) {{ return pred ? 1 : 0; }}
inline void __threadfence() {{}}

// Simulate exact upstream third_party/upstream/engine/include/strata/hip_compat/intrinsics.hpp
// macro pollution BEFORE including herd_rocm_compat.cuh!
namespace strata::hip_compat {{
inline int dp4a(int a, int b, int c) {{
    ++g_upstream_dp4a_calls;
    return __builtin_amdgcn_sdot4(a, b, c, false);
}}
inline void require_full_wave_mask(uint32_t mask) {{
    if (mask != 0xffffffffu) ++g_upstream_trap_calls;
}}
template <typename T>
inline T shfl_xor_sync(uint32_t mask, T value, int lane_mask, int width = 32) {{
    require_full_wave_mask(mask);
    return __shfl_xor(value, lane_mask, width);
}}
template <typename T>
inline T shfl_down_sync(uint32_t mask, T value, unsigned delta, int width = 32) {{
    require_full_wave_mask(mask);
    return __shfl_down(value, delta, width);
}}
template <typename T>
inline T shfl_up_sync(uint32_t mask, T value, unsigned delta, int width = 32) {{
    require_full_wave_mask(mask);
    return __shfl_up(value, delta, width);
}}
template <typename T>
inline T shfl_sync(uint32_t mask, T value, int src_lane, int width = 32) {{
    require_full_wave_mask(mask);
    return __shfl(value, src_lane, width);
}}
inline unsigned ballot_sync(uint32_t mask, int pred) {{
    require_full_wave_mask(mask);
    return static_cast<unsigned>(__ballot(pred));
}}
}} // namespace strata::hip_compat

#define __dp4a(a, b, c) (::strata::hip_compat::dp4a((a), (b), (c)))
#define __shfl_xor_sync(...) (::strata::hip_compat::shfl_xor_sync(__VA_ARGS__))
#define __shfl_down_sync(...) (::strata::hip_compat::shfl_down_sync(__VA_ARGS__))
#define __shfl_up_sync(...) (::strata::hip_compat::shfl_up_sync(__VA_ARGS__))
#define __shfl_sync(...) (::strata::hip_compat::shfl_sync(__VA_ARGS__))
#define __ballot_sync(mask, predicate) (::strata::hip_compat::ballot_sync((mask), (predicate)))

// Override trap builtin inside compat header if mistakenly written directly.
#define __builtin_trap() (++g_upstream_trap_calls)

#include "herd_rocm_compat.cuh"

// C++20 concept probe for mixed-type safety: if __dp4a(u32, u32, int_zero) compiles,
// it MUST route to udot4 and NEVER silently route to sdot4!
template <typename A, typename B, typename C>
concept CanCallDp4a = requires(A a, B b, C c) {{ __dp4a(a, b, c); }};

int main() {{
    // 1. Unsigned dp4a with high-bit 0xFF (distinguishes udot4=1030 vs sdot4=6).
    const uint32_t r_u1 = __dp4a(0xffffffffu, 0x01010101u, 10u);
    if (r_u1 != 1030u || g_udot4_calls != 1 || g_sdot4_calls != 0 || g_upstream_dp4a_calls != 0) {{
        std::fprintf(stderr, "RULE=R1_DP4A_UNSIGNED_UDOT4 r_u1=%u u=%d s=%d up=%d\\n",
                     r_u1, g_udot4_calls, g_sdot4_calls, g_upstream_dp4a_calls);
        return 21;
    }}
    const uint32_t r_u2 = __dp4a(0xff807f00u, 0xfe810203u, 0x12345678u);
    const uint32_t exp_u2 = 0x12345678u + (0xffu * 0xfeu) + (0x80u * 0x81u) + (0x7fu * 0x02u) + (0x00u * 0x03u);
    if (r_u2 != exp_u2 || g_udot4_calls != 2 || g_sdot4_calls != 0) {{
        std::fprintf(stderr, "RULE=R1_DP4A_UNSIGNED_UDOT4 r_u2=%u exp=%u\\n", r_u2, exp_u2);
        return 22;
    }}

    // 2. Signed dp4a with negative int8 lanes (distinguishes sdot4=-20 vs udot4).
    const int r_s1 = __dp4a(static_cast<int>(0xfe02ff01u), static_cast<int>(0x03fd0504u), -7);
    // lanes: 1*4 + (-1)*5 + 2*(-3) + (-2)*3 + (-7) = 4 - 5 - 6 - 6 - 7 = -20
    if (r_s1 != -20 || g_sdot4_calls != 1 || g_udot4_calls != 2 || g_upstream_dp4a_calls != 0) {{
        std::fprintf(stderr, "RULE=R1_DP4A_SIGNED_SDOT4 r_s1=%d s=%d u=%d up=%d\\n",
                     r_s1, g_sdot4_calls, g_udot4_calls, g_upstream_dp4a_calls);
        return 23;
    }}

    // 3. Mixed-type safety check (generic lambda creates dependent context for if constexpr):
    //    __dp4a(uint32_t, uint32_t, 0) must NOT silently hit sdot4!
    auto check_mixed_uui = [](auto a, auto b, auto c) -> int {{
        if constexpr (CanCallDp4a<decltype(a), decltype(b), decltype(c)>) {{
            const int prev_s = g_sdot4_calls;
            const int prev_u = g_udot4_calls;
            const auto r_mix = __dp4a(a, b, c);
            if (g_sdot4_calls != prev_s || g_udot4_calls != prev_u + 1 || static_cast<uint32_t>(r_mix) != 1020u) {{
                std::fprintf(stderr, "RULE=R1_DP4A_MIXED_TYPE_SAFETY mixed(u32,u32,int) misrouted to sdot4!\\n");
                return 24;
            }}
        }}
        return 0;
    }};
    if (int rc = check_mixed_uui(0xffffffffu, 0x01010101u, 0); rc != 0) return rc;
    // And signed/unsigned mismatch (int, uint32_t, int) must not silently coerce without ambiguity or rejection.
    if constexpr (CanCallDp4a<int, uint32_t, int>) {{
        std::fprintf(stderr, "RULE=R1_DP4A_MIXED_TYPE_SAFETY mixed(int,u32,int) should be rejected as ambiguous\\n");
        return 25;
    }}

    // 4. Half-wave mask 0xffffu + full-wave 0xffffffffu warp shuffles & ballot MUST NOT TRAP!
    const float fx = __shfl_xor_sync(0xffffu, 3.25f, 8);
    const uint32_t ux = __shfl_xor_sync(0xffffu, 42u, 4);
    const int ix = __shfl_xor_sync(0xffffffffu, -9, 16);
    const float fxw = __shfl_xor_sync(0xffffffffu, 1.5f, 8, 16);
    const float fd1 = __shfl_down_sync(0xffffffffu, 2.5f, 1);
    const uint32_t fd2 = __shfl_down_sync(0xffffu, 7u, 2);
    const int fs1 = __shfl_sync(0xffffffffu, 11, 0);
    const float fs2 = __shfl_sync(0xffffu, 9.0f, 3);
    const unsigned b1 = __ballot_sync(0xffffffffu, 1);
    const unsigned b2 = __ballot_sync(0xffffu, 1);
    (void)fx; (void)ux; (void)ix; (void)fxw; (void)fd1; (void)fd2; (void)fs1; (void)fs2; (void)b1; (void)b2;
    if (g_upstream_trap_calls != 0) {{
        std::fprintf(stderr, "RULE=R2_SHFL_HALF_WAVE_0XFFFF_SAFE traps=%d\\n", g_upstream_trap_calls);
        return 31;
    }}
    if (g_hip_shfl_xor_calls != 4 || g_hip_shfl_down_calls != 2 || g_hip_shfl_calls != 2) {{
        std::fprintf(stderr, "RULE=R2_SHFL_UNDEF_NO_TRAP xor=%d down=%d shfl=%d\\n",
                     g_hip_shfl_xor_calls, g_hip_shfl_down_calls, g_hip_shfl_calls);
        return 32;
    }}
    if (g_hip_ballot_calls != 2) {{
        std::fprintf(stderr, "RULE=R2_BALLOT_UNDEF_NO_TRAP ballot=%d\\n", g_hip_ballot_calls);
        return 33;
    }}

    // 5. HERD_KEEP_REG* compiles cleanly in HIP mode without "+R".
{chr(10).join(keep_invocations_hip) if keep_invocations_hip else "    // no HERD_KEEP_REG* macros discovered"}

    std::printf("ROCM_COMPAT_HARNESS_PASS\\n");
    return 0;
}}
"""
        src_file = tmp_path / "harness.cpp"
        exe_file = tmp_path / "harness"
        src_file.write_text(harness_cpp, encoding="utf-8")

        comp = run_cmd(
            ["g++", "-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror", f"-I{tmp_path}", str(src_file), "-o", str(exe_file)],
            timeout=60,
        )
        if comp.returncode != 0:
            err = (comp.stderr or comp.stdout).strip()
            if "+R" in err or "matching constraint" in err or "output constraint" in err:
                violations.append(("R3_KEEP_REG_HIP_NO_PLUS_R", f"g++ rejected +R in HIP mode:\n{err}"))
            else:
                violations.append(("R4_GPP_HARNESS_COMPILE", f"g++ -std=c++20 -Werror failed:\n{err}"))
            return violations

        run_res = run_cmd([str(exe_file)], timeout=30)
        if run_res.returncode != 0 or "ROCM_COMPAT_HARNESS_PASS" not in run_res.stdout:
            err = (run_res.stderr or run_res.stdout).strip()
            rm = re.search(r"RULE=([A-Z0-9_]+)", err)
            rule = rm.group(1) if rm else "R4_GPP_HARNESS_RUN"
            violations.append((rule, f"Harness rc={run_res.returncode}: {err}"))

        # 6. Verify MUSA -E macro expansion preserves asm volatile("" : "+R"(...) :: "memory").
        if keep_invocations_musa:
            musa_probe = tmp_path / "musa_keep_probe.cpp"
            musa_probe.write_text(
                '#include "herd_rocm_compat.cuh"\n' + "\n".join(keep_invocations_musa) + "\n",
                encoding="utf-8",
            )
            pp = run_cmd(
                ["g++", "-std=c++20", "-E", "-P", "-D__MUSA_BUILD__=1", "-D__MUSA_ARCH__=210", f"-I{tmp_path}", str(musa_probe)],
                timeout=30,
            )
            if pp.returncode != 0:
                violations.append(("R3_KEEP_REG_MUSA_PRESERVES_PLUS_R", f"g++ -E MUSA probe failed: {pp.stderr}"))
            else:
                if '"+R"' not in pp.stdout or "asm volatile" not in pp.stdout:
                    violations.append(("R3_KEEP_REG_MUSA_PRESERVES_PLUS_R", f"MUSA macro expansion lost asm volatile +R:\n{pp.stdout}"))

    return violations


def audit_hip_source_invariants(
    module_name: str,
    hpp_text: str,
    hip_text: str,
    cmake_defs: dict[str, int],
    *,
    include_dir: Path | None = None,
) -> list[tuple[str, str]]:
    """Audit one imma_* module (.hpp + .hip) across HIP_CXX_HOST, HIP_GFX1030_DEV, HIP_HOST_PASS, MUSA_MP21_DEV."""
    violations: list[tuple[str, str]] = []

    hip_dev_macros = {**COMPILE_MODES["HIP_GFX1030_DEV"], **cmake_defs}
    hip_host_macros = {**COMPILE_MODES["HIP_HOST_PASS"], **cmake_defs}
    hip_cxx_macros = {**COMPILE_MODES["HIP_CXX_HOST"], **cmake_defs}
    musa_macros = dict(COMPILE_MODES["MUSA_MP21_DEV"])

    hpp_cxx_active, _ = preprocess_active_code(hpp_text, hip_cxx_macros, include_dir=include_dir)
    hpp_dev_active, _ = preprocess_active_code(hpp_text, hip_dev_macros, include_dir=include_dir)
    hip_dev_active, _ = preprocess_active_code(hip_text, hip_dev_macros, include_dir=include_dir)
    hip_host_active, _ = preprocess_active_code(hip_text, hip_host_macros, include_dir=include_dir)
    musa_hip_active, _ = preprocess_active_code(hip_text, musa_macros, include_dir=include_dir)

    # R5: Compat header inclusion in .hip under HIP mode.
    if not re.search(r'#\s*include\s+"herd_rocm_compat\.cuh"', hip_dev_active):
        violations.append(("R5_INCLUDE_COMPAT_HEADER", f"{module_name}.hip does not include herd_rocm_compat.cuh in HIP mode"))

    # R6: Zero forbidden MTGPU constructs in both HIP device and HIP host passes.
    for pass_name, active in (("HIP_GFX1030_DEV", hip_dev_active), ("HIP_HOST_PASS", hip_host_active)):
        if re.search(r"#\s*include\s*<mma\.h>", active):
            violations.append(("R6_HIP_NO_MMA_HEADER", f"{module_name}.hip ({pass_name}) leaks #include <mma.h>"))
        if "__musa_imma_m16n8k16_mma" in active:
            violations.append(("R6_HIP_NO_MUSA_IMMA", f"{module_name}.hip ({pass_name}) leaks __musa_imma_m16n8k16_mma"))
        if "__musa_barrier_slc" in active:
            violations.append(("R6_HIP_NO_MUSA_SLC", f"{module_name}.hip ({pass_name}) leaks __musa_barrier_slc"))
        if re.search(r'asm\s+(?:volatile\s*)?\([^;]*["\']\+R["\']', active):
            violations.append(("R6_HIP_NO_RAW_PLUS_R", f'{module_name}.hip ({pass_name}) leaks raw asm "+R" constraint'))
        if re.search(r"\b__musa_(?:dot8|exp2|rsqrt|sqrt|fast_log|rcp|tanh)\w*\b", active):
            violations.append(("R6_HIP_NO_MUSA_INTRINSICS", f"{module_name}.hip ({pass_name}) leaks __musa_* device intrinsic"))

    # R7: Every non-inline declaration in .hpp must be visible in BOTH HIP_CXX_HOST (g++ seams.cpp)
    # and HIP_GFX1030_DEV (hipcc .hip), AND must have a real definition in .hip (no undefined reference).
    decls_cxx = extract_non_inline_decls(hpp_cxx_active)
    decls_dev = extract_non_inline_decls(hpp_dev_active)
    if not decls_cxx:
        violations.append(("R7_HPP_VISIBLE_IN_HIP_CXX_HOST", f"{module_name}.hpp declares 0 host functions under HIP_CXX_HOST (STRATA_USE_HIP=1)"))
    if decls_cxx != decls_dev:
        diff = sorted(decls_cxx.symmetric_difference(decls_dev))
        violations.append(("R7_HPP_CXX_DEV_MISMATCH", f"{module_name}.hpp decl mismatch between HIP_CXX_HOST and HIP_GFX1030_DEV: {diff[:6]}"))

    # Specifically catch imma_gr_u4_asym.hpp falling into the #else inline return false stub in HIP!
    if module_name == "imma_gr_u4_asym":
        for fn in (
            "imma_gr_u4_asym_fused_norm_down_and_up_gate_mean",
            "imma_u4_asym_dense_decode",
            "imma_u4_asym_dense_prefill",
        ):
            if fn not in decls_cxx:
                violations.append(("R7_NO_STUB_FALLBACK_IN_HIP", f"imma_gr_u4_asym.hpp fell into inline stub for {fn} in HIP_CXX_HOST"))

    missing_defs = [fn for fn in sorted(decls_dev) if extract_function_body(hip_dev_active, fn) is None]
    if missing_defs:
        violations.append(("R7_LINK_COMPLETENESS", f"{module_name}.hip missing HIP definitions for declared APIs: {missing_defs[:8]}"))

    # R8: Cross-check every kernel launch <<<...>>> in HIP_GFX1030_DEV targets an actually defined __global__ kernel!
    defined_kernels = extract_defined_global_kernels(hip_dev_active)
    launched_all = set(extract_launched_kernels(hip_dev_active))
    undef_launches = sorted(k for k in launched_all if k not in defined_kernels)
    if undef_launches:
        violations.append(("R8_NO_UNDEFINED_KERNEL_LAUNCH", f"{module_name}.hip launches undefined/gated kernel(s) in HIP: {undef_launches[:8]}"))

    # Check the 4 exact former-IMMA host entry paths have real pure-dot4 launches (not stub `return false;`).
    if module_name == "imma_repack":
        # (a1) imma_u8_decode_prequant: rows>=3 fallback (must not launch IMMA kernel or return false)
        body = extract_function_body(hip_dev_active, "imma_u8_decode_prequant") or ""
        if "imma_u8_c64_direct_decode_kernel" in body:
            violations.append(("R8_U8_DECODE_NO_IMMA", "imma_u8_decode_prequant still references IMMA kernel in HIP"))
        # Look for the tail path after `cx.rows == 2`
        r2_pos = body.find("cx.rows == 2")
        tail = body[r2_pos:] if r2_pos >= 0 else body
        tail_launches = extract_launched_kernels(tail)
        # Expect at least one launch after the cx.rows == 2 branch for rows >= 3
        if len(tail_launches) < 2:
            violations.append(("R8_U8_DECODE_RN_DOT4", "imma_u8_decode_prequant lacks pure-dot4 kernel launch for rows>=3 in HIP"))

        # (a2) imma_u8_prefill / imma_u8_prefill_multi
        pbody = extract_function_body(hip_dev_active, "imma_u8_prefill_multi") or ""
        lbody = extract_function_body(hip_dev_active, "launch_prefill_one") or ""
        combined_prefill = pbody + "\n" + lbody
        prefill_launches = [
            k for k in extract_launched_kernels(combined_prefill)
            if "quantize" not in k.lower() and "quant" not in k.lower()
        ]
        if not prefill_launches:
            violations.append(("R8_U8_PREFILL_DOT4", "imma_u8_prefill_multi lacks non-quant pure-dot4 GEMM kernel launch in HIP"))

    elif module_name == "imma_u4_experts":
        # (b1) imma_u4_dense_decode_prequant: non-u3 rows>=3 fallback
        body = extract_function_body(hip_dev_active, "imma_u4_dense_decode_prequant") or ""
        if "imma_u4_c64_direct_decode_kernel" in body:
            violations.append(("R8_U4_DENSE_DECODE_NO_IMMA", "imma_u4_dense_decode_prequant still references IMMA kernel in HIP"))
        r2_pos = body.find("cx.rows == 2")
        tail = body[r2_pos:] if r2_pos >= 0 else body
        if len(extract_launched_kernels(tail)) < 2:
            violations.append(("R8_U4_DENSE_DECODE_RN_DOT4", "imma_u4_dense_decode_prequant lacks pure-dot4 launch for rows>=3 in HIP"))

        # (b2) imma_u4_dense_prefill: non-u3, asym_group==0 path
        pbody = extract_function_body(hip_dev_active, "imma_u4_dense_prefill") or ""
        if "imma_u4_dense_prefill_128x128_kernel" in pbody:
            violations.append(("R8_U4_DENSE_PREFILL_NO_IMMA", "imma_u4_dense_prefill still references IMMA 128x128 kernel in HIP"))
        u3_pos = pbody.find("if (w.is_u3)")
        non_u3_tail = ""
        if u3_pos >= 0:
            brace = pbody.find("{", u3_pos)
            u3_blk = extract_brace_block(pbody, brace)
            non_u3_tail = pbody[brace + len(u3_blk) :]
        else:
            non_u3_tail = pbody
        non_u3_launches = [
            k for k in extract_launched_kernels(non_u3_tail)
            if "quantize" not in k.lower() and "quant" not in k.lower()
        ]
        if not non_u3_launches:
            violations.append(("R8_U4_DENSE_PREFILL_DOT4", "imma_u4_dense_prefill lacks pure-dot4 launch for non-U3 U4 matrices in HIP"))

        # (c) imma_u4_shared_gate_up_swiglu: rows >= 2 path
        sbody = extract_function_body(hip_dev_active, "imma_u4_shared_gate_up_swiglu") or ""
        if "imma_u4_shared_gate_up_swiglu_kernel" in sbody:
            violations.append(("R8_U4_SHARED_GU_NO_IMMA", "imma_u4_shared_gate_up_swiglu still references IMMA kernel in HIP"))
        r1_pos = sbody.find("if (rows == 1")
        r2_tail = ""
        if r1_pos >= 0:
            brace = sbody.find("{", r1_pos)
            r1_blk = extract_brace_block(sbody, brace)
            r2_tail = sbody[brace + len(r1_blk) :]
        else:
            r2_tail = sbody
        if not extract_launched_kernels(r2_tail):
            violations.append(("R8_U4_SHARED_GU_RN_DOT4", "imma_u4_shared_gate_up_swiglu lacks pure-dot4 kernel launch for rows>=2 in HIP"))

        # (d) imma_u4_moe_prefill: non-U3 U4 path
        mbody = extract_function_body(hip_dev_active, "imma_u4_moe_prefill") or ""
        u3_mpos = mbody.find("if (info.is_u3)")
        non_u3_mtail = ""
        if u3_mpos >= 0:
            brace = mbody.find("{", u3_mpos)
            u3_mblk = extract_brace_block(mbody, brace)
            non_u3_mtail = mbody[brace + len(u3_mblk) :]
        else:
            non_u3_mtail = mbody
        u4_moe_launches = [
            k for k in extract_launched_kernels(non_u3_mtail)
            if "quant" not in k.lower() and "sort" not in k.lower()
        ]
        if len(u4_moe_launches) < 2:
            violations.append(("R8_U4_MOE_PREFILL_DOT4", "imma_u4_moe_prefill lacks pure-dot4 GU+Down kernel launches for non-U3 U4 experts in HIP"))

    # R9: MUSA non-regression
    if module_name in ("imma_repack", "imma_u4_experts"):
        if "#include <mma.h>" not in musa_hip_active:
            violations.append(("R9_MUSA_PRESERVES_IMMA", f"{module_name}.hip lost #include <mma.h> in MUSA mode"))
        if "__musa_imma_m16n8k16_mma" not in musa_hip_active:
            violations.append(("R9_MUSA_PRESERVES_IMMA", f"{module_name}.hip lost __musa_imma_m16n8k16_mma in MUSA mode"))

    return violations


def audit_grouped_moe_cmake(cmake_text: str, base_cmake_text: str) -> list[tuple[str, str]]:
    """Validate features/grouped-moe/CMakeLists.txt HIP sources, includes, hook pads, and SHA256 pins."""
    violations: list[tuple[str, str]] = []
    # Strip CMake line comments
    clean = re.sub(r"#[^\n]*", "", cmake_text)

    # R10a: HIP_SOURCES contains the 3 new .hip files
    hip_src_m = re.search(r"\bHIP_SOURCES\b(.*?)\b(?:CUDA_SOURCES|PRIVATE_INCLUDE_DIRS|LINK_PRIVATE|HOOK_UPSTREAM_TUS|\))", clean, re.S)
    hip_src_block = hip_src_m.group(1) if hip_src_m else ""
    for f in ("src/imma_repack.hip", "src/imma_u4_experts.hip", "src/imma_gr_u4_asym.hip"):
        if f not in hip_src_block:
            violations.append(("R10_CMAKE_HIP_SOURCES_AND_LANG", f"HIP_SOURCES missing {f}"))

    # R10b: set_source_files_properties(... PROPERTIES LANGUAGE HIP) contains the 3 new .hip files
    lang_blocks = re.findall(
        r"set_source_files_properties\s*\(([^)]*?)PROPERTIES\s+LANGUAGE\s+HIP\s*\)",
        clean,
        re.S,
    )
    lang_combined = "\n".join(lang_blocks)
    for f in ("src/imma_repack.hip", "src/imma_u4_experts.hip", "src/imma_gr_u4_asym.hip"):
        if f not in lang_combined:
            violations.append(("R10_CMAKE_HIP_SOURCES_AND_LANG", f"PROPERTIES LANGUAGE HIP missing {f}"))

    # R10c (anti-header-hijack invariant): PRIVATE_INCLUDE_DIRS must NOT unconditionally expose
    # features/musa-compat/include (which carries MUSA cuda_runtime.h / <compare> shims that hijack HIP);
    # HIP TUs instead include ../../musa-compat/include/herd_musa_*.cuh explicitly.
    inc_m = re.search(r"\bPRIVATE_INCLUDE_DIRS\b(.*?)\b(?:LINK_PRIVATE|HOOK_UPSTREAM_TUS|\))", clean, re.S)
    inc_block = inc_m.group(1) if inc_m else ""
    if "features/musa-compat/include" in inc_block:
        violations.append(
            ("R10_CMAKE_NO_MUSA_COMPAT_HIJACK", "PRIVATE_INCLUDE_DIRS must not expose features/musa-compat/include to HIP (hijacks <cuda_runtime.h>)")
        )

    # R10d: HOOK_UPSTREAM_TUS and _herd_grouped_moe_hip_hook_file include src/poly/qwen4.cu
    hook_m = re.search(r"\bHOOK_UPSTREAM_TUS\b(.*?)\)", clean, re.S)
    hook_block = hook_m.group(1) if hook_m else ""
    if "src/poly/qwen4.cu" not in hook_block:
        violations.append(("R10_CMAKE_QWEN4_CU_HOOK_PAD", "HOOK_UPSTREAM_TUS missing src/poly/qwen4.cu"))

    fn_m = re.search(r"function\s*\(\s*_herd_grouped_moe_hip_hook_file\s*\)(.*?)endfunction\s*\(\s*\)", clean, re.S)
    fn_block = fn_m.group(1) if fn_m else ""
    if "src/poly/qwen4.cu" not in fn_block:
        violations.append(("R10_CMAKE_QWEN4_CU_HOOK_PAD", "_herd_grouped_moe_hip_hook_file missing src/poly/qwen4.cu"))
    for flag in ("-fpatchable-function-entry=16", "-fno-inline-functions", "-fcf-protection=none"):
        if flag not in fn_block:
            violations.append(("R10_CMAKE_QWEN4_CU_HOOK_PAD", f"_herd_grouped_moe_hip_hook_file missing {flag}"))

    # R10e: keep every original pin. verify_modules checks the exact set
    # and recomputes the digests, including newly hooked translation units.
    cur_pins = re.findall(r'"([^";]+;[a-f0-9]{64})"', cmake_text)
    base_pins = re.findall(r'"([^";]+;[a-f0-9]{64})"', base_cmake_text)
    paths = [pin.split(';', 1)[0] for pin in cur_pins]
    if len(paths) != len(set(paths)) or not set(base_pins).issubset(cur_pins):
        violations.append(("R10_CMAKE_SHA256_PINS_INTACT", "duplicate path or original upstream SHA256 pin changed"))

    return violations


# ---------------------------------------------------------------------------
# Reference golden fixtures for the mutant-kill matrix (independent of live code)
# ---------------------------------------------------------------------------

GOLDEN_COMPAT_HEADER = r"""#pragma once

#if defined(__HIPCC__) && defined(__HIP_PLATFORM_AMD__)
#include <cstdint>

namespace herd::rocm_compat {

__device__ __forceinline__ uint32_t dp4a(uint32_t a, uint32_t b, uint32_t c) {
    return __builtin_amdgcn_udot4(a, b, c, false);
}

__device__ __forceinline__ int dp4a(int a, int b, int c) {
    return __builtin_amdgcn_sdot4(a, b, c, false);
}

template <typename T>
__device__ __forceinline__ T shfl_xor_sync(uint32_t, T value, int lane_mask, int width = 32) {
    return __shfl_xor(value, lane_mask, width);
}

template <typename T>
__device__ __forceinline__ T shfl_down_sync(uint32_t, T value, unsigned delta, int width = 32) {
    return __shfl_down(value, delta, width);
}

template <typename T>
__device__ __forceinline__ T shfl_up_sync(uint32_t, T value, unsigned delta, int width = 32) {
    return __shfl_up(value, delta, width);
}

template <typename T>
__device__ __forceinline__ T shfl_sync(uint32_t, T value, int src_lane, int width = 32) {
    return __shfl(value, src_lane, width);
}

__device__ __forceinline__ unsigned ballot_sync(uint32_t, int pred) {
    return static_cast<unsigned>(__ballot(pred));
}

} // namespace herd::rocm_compat

#undef __dp4a
#define __dp4a(a, b, c) (::herd::rocm_compat::dp4a((a), (b), (c)))
#undef __shfl_xor_sync
#define __shfl_xor_sync(...) (::herd::rocm_compat::shfl_xor_sync(__VA_ARGS__))
#undef __shfl_down_sync
#define __shfl_down_sync(...) (::herd::rocm_compat::shfl_down_sync(__VA_ARGS__))
#undef __shfl_up_sync
#define __shfl_up_sync(...) (::herd::rocm_compat::shfl_up_sync(__VA_ARGS__))
#undef __shfl_sync
#define __shfl_sync(...) (::herd::rocm_compat::shfl_sync(__VA_ARGS__))
#undef __ballot_sync
#define __ballot_sync(mask, pred) (::herd::rocm_compat::ballot_sync((mask), (pred)))

#endif

#if defined(__MUSA_ARCH__)
#define HERD_KEEP_REG_1(a) asm volatile("" : "+R"(a) :: "memory")
#define HERD_KEEP_REG_2(a, b) asm volatile("" : "+R"(a), "+R"(b) :: "memory")
#else
#define HERD_KEEP_REG_1(a) ((void)0)
#define HERD_KEEP_REG_2(a, b) ((void)0)
#endif
"""

GOLDEN_U4_HPP = r"""#pragma once
#if defined(__MUSA_BUILD__) || defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
bool imma_u4_dense_decode_prequant(const ImmaU4DenseMeta& w, const ImmaCompactX& cx, float* y, void* stream, float out_scale = 1.0f);
bool imma_u4_shared_gate_up_swiglu(const ImmaU4DenseMeta& w_gate, const ImmaU4DenseMeta& w_up, const float* x, const void* xq, float* h_buf, int rows, float clamp_limit, void* x_scratch, size_t x_scratch_bytes, void* stream, float gate_scale = 1.0f, float up_scale = 1.0f, const ImmaCompactX* prequant_x = nullptr);
bool imma_u4_dense_prefill(const ImmaU4DenseMeta& w, const float* x, float* y, int rows, void* scratch, size_t scratch_bytes, void* stream, float out_scale = 1.0f);
bool imma_u4_moe_prefill(const ImmaU4ExpertLayer& info, const void* const* d_slots_layer, const int32_t* d_ids, const float* xn, float* hx_buf, float* dx_buf, void* mq_buf, size_t mq_bytes, void* mq2_buf, size_t mq2_bytes, int32_t* tab_scratch, size_t tab_ints, int n, int n_used, float clamp_limit, void* stream);
#endif
"""

GOLDEN_U4_HIP = r"""#include "imma_u4_experts.hpp"
#if defined(__MUSA_BUILD__) || defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
#include "herd_rocm_compat.cuh"
#if defined(__MUSA_BUILD__)
#include <mma.h>
__device__ void imma_helper(int32_t& c, int32_t a, int32_t b) { __musa_imma_m16n8k16_mma(&c, &a, &b, &c, 0, 0, 0, false, 0, 1); }
__global__ void imma_u4_dense_prefill_128x128_kernel() {}
__global__ void imma_u4_shared_gate_up_swiglu_kernel() {}
#endif
__global__ void imma_u4_c64_fw_rN_kernel() { int r = 0; HERD_KEEP_REG_1(r); }
__global__ void imma_u4_shared_gu_swiglu_fw128_r1_kernel() {}
__global__ void imma_u4_shared_gu_swiglu_fw128_rN_kernel() {}
__global__ void imma_u3_g256_dense_rN_prequant_kernel() {}
__global__ void imma_u3_moe_prefill_gu_kernel() {}
__global__ void imma_u3_moe_prefill_down_kernel() {}
__global__ void imma_u4_moe_prefill_gu_dp4a_kernel() {}
__global__ void imma_u4_moe_prefill_down_dp4a_kernel() {}

bool imma_u4_dense_decode_prequant(const ImmaU4DenseMeta& w, const ImmaCompactX& cx, float* y, void* stream, float out_scale) {
    if (cx.rows == 2) { imma_u4_c64_fw_rN_kernel<<<1, 128>>>(); return true; }
    imma_u4_c64_fw_rN_kernel<<<2, 128>>>();
    return true;
}
bool imma_u4_shared_gate_up_swiglu(const ImmaU4DenseMeta& w_gate, const ImmaU4DenseMeta& w_up, const float* x, const void* xq, float* h_buf, int rows, float clamp_limit, void* x_scratch, size_t x_scratch_bytes, void* stream, float gate_scale, float up_scale, const ImmaCompactX* prequant_x) {
    if (rows == 1) { imma_u4_shared_gu_swiglu_fw128_r1_kernel<<<1, 128>>>(); return true; }
#if defined(__MUSA_BUILD__)
    imma_u4_shared_gate_up_swiglu_kernel<<<1, 128>>>();
#else
    imma_u4_shared_gu_swiglu_fw128_rN_kernel<<<dim3(1, rows), 128>>>();
#endif
    return true;
}
bool imma_u4_dense_prefill(const ImmaU4DenseMeta& w, const float* x, float* y, int rows, void* scratch, size_t scratch_bytes, void* stream, float out_scale) {
    if (w.is_u3) { imma_u3_g256_dense_rN_prequant_kernel<<<1, 256>>>(); return true; }
#if defined(__MUSA_BUILD__)
    imma_u4_dense_prefill_128x128_kernel<<<1, 512>>>();
#else
    imma_u4_c64_fw_rN_kernel<<<dim3(1, (rows + 3) / 4), 256>>>();
#endif
    return true;
}
bool imma_u4_moe_prefill(const ImmaU4ExpertLayer& info, const void* const* d_slots_layer, const int32_t* d_ids, const float* xn, float* hx_buf, float* dx_buf, void* mq_buf, size_t mq_bytes, void* mq2_buf, size_t mq2_bytes, int32_t* tab_scratch, size_t tab_ints, int n, int n_used, float clamp_limit, void* stream) {
    if (info.is_u3) {
        imma_u3_moe_prefill_gu_kernel<<<1, 256>>>();
        imma_u3_moe_prefill_down_kernel<<<1, 512>>>();
        return true;
    }
    imma_u4_moe_prefill_gu_dp4a_kernel<<<1, 256>>>();
    imma_u4_moe_prefill_down_dp4a_kernel<<<1, 256>>>();
    return true;
}
#endif
"""

GOLDEN_GR_ASYM_HPP = r"""#pragma once
#if defined(__MUSA_BUILD__) || defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
bool imma_gr_u4_asym_fused_norm_down_and_up_gate_mean(int a);
bool imma_u4_asym_dense_decode(int a);
bool imma_u4_asym_dense_prefill(int a);
#else
inline bool imma_gr_u4_asym_fused_norm_down_and_up_gate_mean(int) { return false; }
inline bool imma_u4_asym_dense_decode(int) { return false; }
inline bool imma_u4_asym_dense_prefill(int) { return false; }
#endif
"""

GOLDEN_GR_ASYM_HIP = r"""#include "imma_gr_u4_asym.hpp"
#if defined(__MUSA_BUILD__) || defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
#include "herd_rocm_compat.cuh"
__global__ void gr_asym_k() {}
bool imma_gr_u4_asym_fused_norm_down_and_up_gate_mean(int a) { gr_asym_k<<<1, 256>>>(); return true; }
bool imma_u4_asym_dense_decode(int a) { gr_asym_k<<<1, 256>>>(); return true; }
bool imma_u4_asym_dense_prefill(int a) { gr_asym_k<<<1, 256>>>(); return true; }
#endif
"""


@dataclass(frozen=True)
class MutantCase:
    name: str
    expected_rule: str
    kind: str  # "compat_static_and_gpp" | "hip_u4" | "hip_gr_asym" | "cmake"
    mutate: Callable[[str], str]


class WaveR2AImmaHipCompatTest(unittest.TestCase):
    """Constrained Combinatorial Testing (CCT) for Wave R2-A ROCm udot4 + 0-IMMA port."""

    # ---- Subset {R1, R2, R3, R4}: herd_rocm_compat.cuh static + real g++ C++20 harness ----

    def test_r1_r2_r3_r4_compat_header_static_and_gpp_overload_trap_oracle(self) -> None:
        self.assertTrue(COMPAT_HEADER.is_file(), f"Missing {COMPAT_HEADER}")
        text = COMPAT_HEADER.read_text(encoding="utf-8")

        static_v = audit_compat_header_static(text)
        self.assertEqual(static_v, [], f"Static compat header violations: {static_v}")

        gpp_v = run_gpp_compat_harness(text)
        self.assertEqual(gpp_v, [], f"Real g++ C++20 overload/trap harness violations: {gpp_v}")

    # ---- Subset {R5, R6, R7, R8, R9}: 3 imma_* modules across 5 compile-mode coordinates ----

    def test_r5_r6_r7_r8_r9_three_imma_modules_hip_and_musa_preprocessor_matrix(self) -> None:
        self.assertTrue(CMAKE_FILE.is_file(), f"Missing {CMAKE_FILE}")
        cmake_defs = _extract_cmake_hip_defines(CMAKE_FILE.read_text(encoding="utf-8"))

        all_violations: list[tuple[str, str]] = []
        for mod_name, hpp_path, hip_path in IMMA_MODULES:
            self.assertTrue(hpp_path.is_file(), f"Missing {hpp_path}")
            self.assertTrue(hip_path.is_file(), f"Missing {hip_path}")
            hpp_text = hpp_path.read_text(encoding="utf-8")
            hip_text = hip_path.read_text(encoding="utf-8")
            all_violations.extend(
                audit_hip_source_invariants(
                    mod_name,
                    hpp_text,
                    hip_text,
                    cmake_defs,
                    include_dir=SRC_DIR,
                )
            )
            # Also verify CUDA_SM86_DEV stays isolated (neither MUSA nor HIP IMMA code leaks into CUDA).
            cuda_active, _ = preprocess_active_code(hip_text, COMPILE_MODES["CUDA_SM86_DEV"], include_dir=SRC_DIR)
            if "__musa_imma_m16n8k16_mma" in cuda_active or "__builtin_amdgcn_udot4" in cuda_active:
                all_violations.append(("R6_CUDA_ISOLATION", f"{mod_name}.hip leaked MUSA/HIP intrinsic into CUDA_SM86_DEV"))

        self.assertEqual(all_violations, [], f"IMMA module HIP/MUSA invariant violations:\n" + "\n".join(f"  [{r}] {m}" for r, m in all_violations))

    # ---- Subset {R10, R11}: grouped-moe CMakeLists.txt + pins + verify_modules + upstream ----

    def test_r10_r11_cmake_contract_pins_and_verify_modules(self) -> None:
        self.assertTrue(CMAKE_FILE.is_file(), f"Missing {CMAKE_FILE}")
        cur_cmake = CMAKE_FILE.read_text(encoding="utf-8")
        base_res = run_cmd(["git", "show", f"{EXPECTED_BASE_COMMIT}:features/grouped-moe/CMakeLists.txt"], cwd=MAIN_REPO)
        self.assertEqual(base_res.returncode, 0, base_res.stderr)

        cmake_v = audit_grouped_moe_cmake(cur_cmake, base_res.stdout)
        self.assertEqual(cmake_v, [], f"grouped-moe CMakeLists.txt violations: {cmake_v}")

        # R11a: verify_modules.py 21/21 PASS
        vm_res = run_cmd(
            [sys.executable, "-B", str(WORKTREE_REPO / "tools" / "verify_modules.py"), "--root", str(WORKTREE_REPO)],
            cwd=WORKTREE_REPO,
        )
        self.assertEqual(vm_res.returncode, 0, f"verify_modules.py failed:\n{vm_res.stdout}\n{vm_res.stderr}")
        self.assertIn("21/21 checks passed", vm_res.stdout)

        # R11b: third_party/upstream 0 dirty lines
        up_dirty = run_cmd(["git", "-C", str(WORKTREE_REPO / "third_party" / "upstream"), "status", "--porcelain"])
        self.assertEqual(up_dirty.returncode, 0, up_dirty.stderr)
        self.assertEqual(up_dirty.stdout.strip(), "", f"third_party/upstream must remain read-only: {up_dirty.stdout}")

    # ---- Subset {R12}: 16-mutant adversarial kill matrix (table-driven, exact rule IDs) ----

    def test_r12_adversarial_16_mutant_kill_matrix(self) -> None:
        base_res = run_cmd(["git", "show", f"{EXPECTED_BASE_COMMIT}:features/grouped-moe/CMakeLists.txt"], cwd=MAIN_REPO)
        self.assertEqual(base_res.returncode, 0, base_res.stderr)
        base_cmake = base_res.stdout
        golden_cmake = (
            base_cmake
            .replace(
                "HIP_SOURCES src/grouped.hip src/decode.hip src/prefill.hip",
                "HIP_SOURCES src/grouped.hip src/decode.hip src/prefill.hip src/imma_repack.hip src/imma_u4_experts.hip src/imma_gr_u4_asym.hip",
            )

            .replace(
                "src/poly/qwen4.cpp src/poly/inkling2.cpp src/poly/kernels.cu)",
                "src/poly/qwen4.cpp src/poly/qwen4.cu src/poly/inkling2.cpp src/poly/kernels.cu)",
            )
            .replace(
                '"${HERD_UPSTREAM_ENGINE_DIR}/src/poly/kernels.cu"',
                '"${HERD_UPSTREAM_ENGINE_DIR}/src/poly/kernels.cu"\n                            "${HERD_UPSTREAM_ENGINE_DIR}/src/poly/qwen4.cu"',
            )
            .replace(
                "set_source_files_properties(src/grouped.hip src/decode.hip src/prefill.hip",
                "set_source_files_properties(src/grouped.hip src/decode.hip src/prefill.hip src/imma_repack.hip src/imma_u4_experts.hip src/imma_gr_u4_asym.hip",
            )
        )

        # Sanity: golden fixtures must have 0 violations (proves 0 false positives).
        self.assertEqual(audit_compat_header_static(GOLDEN_COMPAT_HEADER), [])
        self.assertEqual(run_gpp_compat_harness(GOLDEN_COMPAT_HEADER), [])
        self.assertEqual(audit_hip_source_invariants("imma_u4_experts", GOLDEN_U4_HPP, GOLDEN_U4_HIP, {}), [])
        self.assertEqual(audit_hip_source_invariants("imma_gr_u4_asym", GOLDEN_GR_ASYM_HPP, GOLDEN_GR_ASYM_HIP, {}), [])
        self.assertEqual(audit_grouped_moe_cmake(golden_cmake, base_cmake), [])

        mutants: tuple[MutantCase, ...] = (
            MutantCase(
                "M01_DP4A_UNSIGNED_MISROUTED_TO_SDOT4",
                "R1_DP4A_UNSIGNED_UDOT4",
                "compat_static_and_gpp",
                lambda s: s.replace("__builtin_amdgcn_udot4(a, b, c, false)", "static_cast<uint32_t>(__builtin_amdgcn_sdot4(int(a), int(b), int(c), false))"),
            ),
            MutantCase(
                "M02_DP4A_SIGNED_MISROUTED_TO_UDOT4",
                "R1_DP4A_SIGNED_SDOT4",
                "compat_static_and_gpp",
                lambda s: s.replace("__builtin_amdgcn_sdot4(a, b, c, false)", "static_cast<int>(__builtin_amdgcn_udot4(uint32_t(a), uint32_t(b), uint32_t(c), false))"),
            ),
            MutantCase(
                "M03_DP4A_MISSING_UNDEF",
                "R1_DP4A_UNDEF_OVERRIDE",
                "compat_static_and_gpp",
                lambda s: s.replace("#undef __dp4a\n#define __dp4a(a, b, c) (::herd::rocm_compat::dp4a((a), (b), (c)))", "// dropped __dp4a override"),
            ),
            MutantCase(
                "M04_SHFL_MISSING_UNDEF_XOR",
                "R2_SHFL_UNDEF_NO_TRAP",
                "compat_static_and_gpp",
                lambda s: s.replace("#undef __shfl_xor_sync\n#define __shfl_xor_sync(...) (::herd::rocm_compat::shfl_xor_sync(__VA_ARGS__))", "// dropped shfl_xor override"),
            ),
            MutantCase(
                "M05_SHFL_KEEP_FULL_MASK_TRAP",
                "R2_SHFL_HALF_WAVE_0XFFFF_SAFE",
                "compat_static_and_gpp",
                lambda s: s.replace("T shfl_xor_sync(uint32_t, T value,", "T shfl_xor_sync(uint32_t mask, T value,").replace(
                    "return __shfl_xor(value, lane_mask, width);",
                    "if (mask != 0xffffffffu) __builtin_trap(); return __shfl_xor(value, lane_mask, width);",
                ),
            ),
            MutantCase(
                "M06_BALLOT_MISSING_UNDEF",
                "R2_BALLOT_UNDEF_NO_TRAP",
                "compat_static_and_gpp",
                lambda s: s.replace("#undef __ballot_sync\n#define __ballot_sync(mask, pred) (::herd::rocm_compat::ballot_sync((mask), (pred)))", "// dropped ballot override"),
            ),
            MutantCase(
                "M07_KEEP_REG_LEAKS_PLUS_R_IN_HIP",
                "R3_KEEP_REG_HIP_NO_PLUS_R",
                "compat_static_and_gpp",
                lambda s: s.replace('#define HERD_KEEP_REG_1(a) ((void)0)', '#define HERD_KEEP_REG_1(a) asm volatile("" : "+R"(a) :: "memory")'),
            ),
            MutantCase(
                "M08_KEEP_REG_DROPS_PLUS_R_IN_MUSA",
                "R3_KEEP_REG_MUSA_PRESERVES_PLUS_R",
                "compat_static_and_gpp",
                lambda s: s.replace('#define HERD_KEEP_REG_1(a) asm volatile("" : "+R"(a) :: "memory")', '#define HERD_KEEP_REG_1(a) ((void)0)').replace(
                    '#define HERD_KEEP_REG_2(a, b) asm volatile("" : "+R"(a), "+R"(b) :: "memory")', '#define HERD_KEEP_REG_2(a, b) ((void)0)'
                ),
            ),
            MutantCase(
                "M09_HIP_LEAKS_MMA_HEADER",
                "R6_HIP_NO_MMA_HEADER",
                "hip_u4",
                lambda s: s.replace('#include "herd_rocm_compat.cuh"', '#include "herd_rocm_compat.cuh"\n#include <mma.h>'),
            ),
            MutantCase(
                "M10_HIP_LEAKS_MUSA_IMMA",
                "R6_HIP_NO_MUSA_IMMA",
                "hip_u4",
                lambda s: s.replace("HERD_KEEP_REG_1(r);", "int32_t c=0,a=0,b=0; __musa_imma_m16n8k16_mma(&c,&a,&b,&c,0,0,0,false,0,1);"),
            ),
            MutantCase(
                "M11_HIP_LEAKS_RAW_PLUS_R",
                "R6_HIP_NO_RAW_PLUS_R",
                "hip_u4",
                lambda s: s.replace("HERD_KEEP_REG_1(r);", 'asm volatile("" : "+R"(r) :: "memory");'),
            ),
            MutantCase(
                "M12_HIP_SHARED_GU_ROWS2_SHORTCUT_FALSE",
                "R8_U4_SHARED_GU_RN_DOT4",
                "hip_u4",
                lambda s: s.replace("imma_u4_shared_gu_swiglu_fw128_rN_kernel<<<dim3(1, rows), 128>>>();", "return false;"),
            ),
            MutantCase(
                "M13_HIP_CALLS_GATED_IMMA_KERNEL",
                "R8_NO_UNDEFINED_KERNEL_LAUNCH",
                "hip_u4",
                lambda s: s.replace("imma_u4_c64_fw_rN_kernel<<<dim3(1, (rows + 3) / 4), 256>>>();", "imma_u4_dense_prefill_128x128_kernel<<<1, 512>>>();"),
            ),
            MutantCase(
                "M14_CMAKE_MISSING_QWEN4_CU_HOOK_PAD",
                "R10_CMAKE_QWEN4_CU_HOOK_PAD",
                "cmake",
                lambda s: s.replace('"${HERD_UPSTREAM_ENGINE_DIR}/src/poly/qwen4.cu"', ""),
            ),
            MutantCase(
                "M15_CMAKE_MISSING_HIP_SOURCE_GR_ASYM",
                "R10_CMAKE_HIP_SOURCES_AND_LANG",
                "cmake",
                lambda s: s.replace(" src/imma_gr_u4_asym.hip", ""),
            ),
            MutantCase(
                "M15B_CMAKE_MUSA_COMPAT_INCLUDE_HIJACK",
                "R10_CMAKE_NO_MUSA_COMPAT_HIJACK",
                "cmake",
                lambda s: s.replace(
                    "${CMAKE_SOURCE_DIR}/features/batch-copy-draft/src",
                    "${CMAKE_SOURCE_DIR}/features/batch-copy-draft/src\n        ${CMAKE_SOURCE_DIR}/features/musa-compat/include",
                ),
            ),
            MutantCase(
                "M16_GR_ASYM_STILL_STUBBED_IN_HIP",
                "R7_NO_STUB_FALLBACK_IN_HIP",
                "hip_gr_asym",
                lambda s: s.replace("defined(__MUSA_BUILD__) || defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)", "defined(__MUSA_BUILD__)"),
            ),
        )

        for m in mutants:
            with self.subTest(mutant=m.name):
                if m.kind == "compat_static_and_gpp":
                    mutated = m.mutate(GOLDEN_COMPAT_HEADER)
                    self.assertNotEqual(mutated, GOLDEN_COMPAT_HEADER, f"{m.name}: mutation was a no-op")
                    rules = {r for r, _ in audit_compat_header_static(mutated)}
                    rules |= {r for r, _ in run_gpp_compat_harness(mutated)}
                    self.assertIn(m.expected_rule, rules, f"{m.name} escaped! Got rules={sorted(rules)}")
                elif m.kind == "hip_u4":
                    mutated = m.mutate(GOLDEN_U4_HIP)
                    self.assertNotEqual(mutated, GOLDEN_U4_HIP, f"{m.name}: mutation was a no-op")
                    rules = {r for r, _ in audit_hip_source_invariants("imma_u4_experts", GOLDEN_U4_HPP, mutated, {})}
                    self.assertIn(m.expected_rule, rules, f"{m.name} escaped! Got rules={sorted(rules)}")
                elif m.kind == "hip_gr_asym":
                    mutated = m.mutate(GOLDEN_GR_ASYM_HPP)
                    self.assertNotEqual(mutated, GOLDEN_GR_ASYM_HPP, f"{m.name}: mutation was a no-op")
                    rules = {r for r, _ in audit_hip_source_invariants("imma_gr_u4_asym", mutated, GOLDEN_GR_ASYM_HIP, {})}
                    self.assertIn(m.expected_rule, rules, f"{m.name} escaped! Got rules={sorted(rules)}")
                elif m.kind == "cmake":
                    mutated = m.mutate(golden_cmake)
                    self.assertNotEqual(mutated, golden_cmake, f"{m.name}: mutation was a no-op")
                    rules = {r for r, _ in audit_grouped_moe_cmake(mutated, base_cmake)}
                    self.assertIn(m.expected_rule, rules, f"{m.name} escaped! Got rules={sorted(rules)}")


if __name__ == "__main__":
    unittest.main()
