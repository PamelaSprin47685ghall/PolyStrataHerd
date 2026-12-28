#!/usr/bin/env python3
"""Adversarial TDD contract & verification suite for ROCm Wave R1-A:
10L 0-KL FP16 QSA + gfx1030 native wave32 __shfl_xor + full HIP Graph preservation.

Independent specification-derived tests (no implementation edits):
  Ordered requirements R1..R12 with Algorithm G axes & Constrained Combinatorial Testing (CCT),
  live C++20 g++ compile-and-fork behavioral verification of env/preflight guards,
  full C/C++ conditional preprocessor audit across 5 target modes,
  IEEE-754 binary32 wave32 shuffle equivalence oracle, and a 14-mutant exact-rule kill matrix.

Usage:
  python3 -B /home/kunweiz/PolyStrataHerd-rocm/features/turboquant-kv/tests/rocm_wave_r1a_qsa_fp16_test.py -v
"""

from __future__ import annotations

import math
import os
import re
import shutil
import signal
import struct
import subprocess
import tempfile
import unittest
from dataclasses import dataclass
from pathlib import Path

WORKTREE_ROOT = Path(
    os.environ.get("HERD_ROCM_WORKTREE", "/home/kunweiz/PolyStrataHerd-rocm")
).resolve()
TQ_SRC = WORKTREE_ROOT / "features" / "turboquant-kv" / "src"

FILE_HIP = "qsa_fp16_musa.hip"
FILE_HPP = "qwen4_hip.hpp"
FILE_SEAMS = "seams.cpp"
FILE_Q4 = "qwen4_hip.cpp"

# Ordered requirement IDs (precedence preserved).
RULES = (
    "R1_ENV_PARSE_FAIL_CLOSED",
    "R2_PREFLIGHT_EXCLUSIVITY_MATRIX",
    "R3_CONFIG_PROPAGATION",
    "R4_FP16_PLANES_AND_GEOMETRY",
    "R5_ARCHIVE_TAG_ISOLATION",
    "R6_FORWARD_PATHS_WIRED_ZERO_ROTATION",
    "R7_HIP_GRAPH_PRESERVATION",
    "R8_QSA_HIP_ENV_PRECEDENCE_AND_FAIL_CLOSED",
    "R9_HIP_PREPROCESSOR_HYGIENE",
    "R10_HIP_NATIVE_WAVE32_SHFL_REDUCTIONS",
)

# Algorithm G axis: target compile modes for preprocessor expansion.
COMPILE_MODES: dict[str, dict[str, int]] = {
    "HIP_GFX1030_DEV": {
        "__HIP_PLATFORM_AMD__": 1,
        "__HIPCC__": 1,
        "__HIP_DEVICE_COMPILE__": 1,
        "STRATA_USE_HIP": 1,
    },
    "HIP_HOST": {
        "__HIP_PLATFORM_AMD__": 1,
        "__HIPCC__": 1,
        "STRATA_USE_HIP": 1,
    },
    "HIP_MINIMAL": {
        "__HIP_PLATFORM_AMD__": 1,
        "STRATA_USE_HIP": 1,
    },
    "MUSA_MP21_DEV": {
        "__MUSA_BUILD__": 1,
        "__MUSA_ARCH__": 210,
        "__CUDACC__": 1,
    },
    "CUDA_SM86_DEV": {
        "__CUDACC__": 1,
        "__CUDA_ARCH__": 860,
    },
}

HIP_FORBIDDEN_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("bare __shfl_*_sync", re.compile(r"\b__shfl(?:_up|_down|_xor)?_sync\s*\(")),
    ("bare __ballot_sync", re.compile(r"\b__ballot_sync\s*\(")),
    ("bare __all_sync", re.compile(r"\b__all_sync\s*\(")),
    ("bare __any_sync", re.compile(r"\b__any_sync\s*\(")),
    ("bare __activemask", re.compile(r"\b__activemask\s*\(")),
    ("MUSA intrinsic __musa_*", re.compile(r"\b__musa_[A-Za-z0-9_]+\b")),
    ("MUSA reduce namespace", re.compile(r"\bherd::musa_reduce::")),
    ("MUSA fast math namespace", re.compile(r"\bherd::musa_math::")),
    ("MTGPU +R asm constraint", re.compile(r'"[^"]*\+R[^"]*"')),
)


# ---------------------------------------------------------------------------
# Lexical & C/C++ conditional preprocessor helpers
# ---------------------------------------------------------------------------


def strip_comments(src: str) -> str:
    """Strip // and /* */ comments while preserving line breaks and string/char literals."""
    out: list[str] = []
    i = 0
    n = len(src)
    while i < n:
        ch = src[i]
        nxt = src[i + 1] if i + 1 < n else ""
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
        if ch == "/" and nxt == "/":
            i += 2
            while i < n and src[i] != "\n":
                i += 1
            continue
        if ch == "/" and nxt == "*":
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


def strip_comments_and_strings(src: str) -> str:
    """Replace comments with spaces/newlines and string literals with empty quotes."""
    clean = strip_comments(src)
    out: list[str] = []
    i = 0
    n = len(clean)
    while i < n:
        ch = clean[i]
        if ch in ('"', "'"):
            quote = ch
            out.append(quote)
            i += 1
            while i < n:
                c = clean[i]
                if c == "\\" and i + 1 < n:
                    i += 2
                    continue
                i += 1
                if c == quote:
                    break
            out.append(quote)
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def _eval_pp_expr(expr: str, defines: dict[str, int]) -> bool:
    """Evaluate a C/C++ #if/#elif integer constant expression safely."""
    e = strip_comments(expr).strip()

    def repl_defined(m: re.Match[str]) -> str:
        ident = m.group(1) or m.group(2)
        return " 1 " if ident in defines else " 0 "

    e = re.sub(
        r"\bdefined\s*\(\s*([A-Za-z_][A-Za-z0-9_]*)\s*\)|\bdefined\s+([A-Za-z_][A-Za-z0-9_]*)",
        repl_defined,
        e,
    )
    # Strip integer suffixes (e.g. 0u, 210UL)
    e = re.sub(r"\b(0[xX][0-9a-fA-F]+|\d+)[uUlL]+\b", r"\1", e)

    def repl_ident(m: re.Match[str]) -> str:
        tok = m.group(0)
        if tok in ("and", "or", "not"):
            return tok
        return str(defines.get(tok, 0))

    e = re.sub(r"\b[A-Za-z_][A-Za-z0-9_]*\b", repl_ident, e)
    e = e.replace("&&", " and ").replace("||", " or ")
    e = re.sub(r"!(?!=)", " not ", e)
    e = e.replace("/", "//")
    try:
        return bool(eval(e, {"__builtins__": {}}, {}))
    except Exception as exc:
        raise ValueError(f"Failed to evaluate preprocessor expr {expr!r} -> {e!r}: {exc}") from exc


def preprocess_cpp(src: str, defines: dict[str, int]) -> str:
    """Expand conditional compilation directives (#if/#ifdef/#ifndef/#elif/#else/#endif)."""
    raw_lines = src.splitlines()
    # Join backslash-continued directive lines while preserving line count with blank lines.
    joined: list[tuple[int, str]] = []
    i = 0
    while i < len(raw_lines):
        line = raw_lines[i]
        if re.match(r"^\s*#", line):
            start_i = i
            acc = line
            while acc.endswith("\\") and i + 1 < len(raw_lines):
                acc = acc[:-1] + raw_lines[i + 1]
                i += 1
            joined.append((start_i, acc))
            for _ in range(start_i + 1, i + 1):
                joined.append((_, ""))
        else:
            joined.append((i, line))
        i += 1

    # Stack entries: [parent_active, branch_taken, cur_active]
    stack: list[list[bool]] = []
    out: list[str] = []
    for _, line in joined:
        m = re.match(r"^\s*#\s*(if|ifdef|ifndef|elif|else|endif)\b(.*)$", line)
        if m:
            kw, rest = m.group(1), m.group(2)
            parent_active = all(frame[2] for frame in stack)
            if kw == "if":
                cond = _eval_pp_expr(rest, defines) if parent_active else False
                stack.append([parent_active, cond, parent_active and cond])
            elif kw == "ifdef":
                ident = rest.strip().split()[0]
                cond = ident in defines
                stack.append([parent_active, cond, parent_active and cond])
            elif kw == "ifndef":
                ident = rest.strip().split()[0]
                cond = ident not in defines
                stack.append([parent_active, cond, parent_active and cond])
            elif kw == "elif":
                if not stack:
                    raise ValueError("Unmatched #elif")
                p_act, taken, _ = stack[-1]
                if p_act and not taken:
                    cond = _eval_pp_expr(rest, defines)
                    stack[-1][1] = cond
                    stack[-1][2] = cond
                else:
                    stack[-1][2] = False
            elif kw == "else":
                if not stack:
                    raise ValueError("Unmatched #else")
                p_act, taken, _ = stack[-1]
                stack[-1][2] = p_act and (not taken)
                stack[-1][1] = True
            elif kw == "endif":
                if not stack:
                    raise ValueError("Unmatched #endif")
                stack.pop()
            out.append("")
            continue
        if all(frame[2] for frame in stack):
            out.append(line)
        else:
            out.append("")
    if stack:
        raise ValueError(f"Unclosed #if blocks remaining: {len(stack)}")
    return "\n".join(out)


def find_matching_brace(src: str, open_idx: int) -> int:
    """Find matching '}' for '{' at open_idx, ignoring strings and comments."""
    depth = 0
    i = open_idx
    n = len(src)
    while i < n:
        ch = src[i]
        nxt = src[i + 1] if i + 1 < n else ""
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
        if ch == "/" and nxt == "/":
            i += 2
            while i < n and src[i] != "\n":
                i += 1
            continue
        if ch == "/" and nxt == "*":
            i += 2
            while i + 1 < n and not (src[i] == "*" and src[i + 1] == "/"):
                i += 1
            i += 2
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return i
        i += 1
    raise ValueError(f"Unmatched '{{' at index {open_idx}")


def extract_function(src: str, func_name: str) -> tuple[str, str] | None:
    """Return (full_definition, body_inside_braces) for a C/C++ function definition."""
    clean = strip_comments(src)
    pat = re.compile(
        rf"(?:^|\n)([^\n;{{}}]*\b{re.escape(func_name)}\s*\([^;{{}}]*\)\s*(?:noexcept\b)?\s*(?:const\b)?\s*\{{)",
        re.M | re.S,
    )
    for m in pat.finditer(clean):
        header = m.group(1)
        # Skip control statements or lambda/call false matches
        if re.match(r"^\s*(?:if|for|while|switch|else|return)\b", header):
            continue
        brace_open = m.end() - 1
        brace_close = find_matching_brace(clean, brace_open)
        full_def = clean[m.start(1) : brace_close + 1]
        body = clean[brace_open + 1 : brace_close]
        return full_def, body
    return None


def extract_function_containing_literal(src: str, literal: str) -> tuple[str, str, str] | None:
    """Find the top-level / namespace-level function definition whose body contains `literal`.

    Returns (func_name, full_def, body). Works regardless of what identifier DevOps chooses.
    """
    clean = strip_comments(src)
    idx = clean.find(literal)
    if idx < 0:
        return None
    # Scan backwards to find the outermost function brace containing idx (not a lambda brace).
    # Walk from top tracking braces and candidate function headers.
    best: tuple[str, str, str] | None = None
    pat = re.compile(
        r"(?:^|\n)([ \t]*(?:static\s+|inline\s+|const\s+|constexpr\s+)*"
        r"[A-Za-z_][A-Za-z0-9_:<>&*\s]*?\b([A-Za-z_][A-Za-z0-9_]*)\s*\([^;{}]*\)\s*"
        r"(?:const\s*)?(?:noexcept\s*)?)\{",
        re.M,
    )
    for m in pat.finditer(clean):
        fname = m.group(2)
        if fname in ("if", "for", "while", "switch", "catch", "namespace", "struct", "class"):
            continue
        bopen = m.end() - 1
        if bopen > idx:
            break
        try:
            bclose = find_matching_brace(clean, bopen)
        except ValueError:
            continue
        if bopen < idx < bclose:
            best = (fname, clean[m.start(1) : bclose + 1], clean[bopen + 1 : bclose])
            # Prefer outermost enclosing function over nested lambdas
            break
    return best


def collect_device_helpers(expanded_hip: str) -> dict[str, str]:
    """Map every __device__ function name to its body for transitive call-graph inspection."""
    clean = strip_comments(expanded_hip)
    helpers: dict[str, str] = {}
    pat = re.compile(
        r"__device__[^{;]*?\b([A-Za-z_][A-Za-z0-9_]*)\s*\([^;{}]*\)\s*(?:noexcept\s*)?\{",
        re.S,
    )
    for m in pat.finditer(clean):
        name = m.group(1)
        if name in ("if", "for", "while", "switch"):
            continue
        bopen = m.end() - 1
        try:
            bclose = find_matching_brace(clean, bopen)
        except ValueError:
            continue
        helpers[name] = clean[bopen + 1 : bclose]
    return helpers


def expand_callee_text(body: str, helpers: dict[str, str], max_depth: int = 5) -> str:
    """Concatenate `body` with bodies of all transitively called __device__ helpers."""
    seen: set[str] = set()
    chunks = [body]
    frontier = [body]
    for _ in range(max_depth):
        next_frontier: list[str] = []
        for chunk in frontier:
            for call in re.findall(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*(?:<[^;{}()]*>)?\s*\(", chunk):
                if call in helpers and call not in seen:
                    seen.add(call)
                    hbody = helpers[call]
                    chunks.append(hbody)
                    next_frontier.append(hbody)
        if not next_frontier:
            break
        frontier = next_frontier
    return "\n".join(chunks)


def extract_if_guards_for_index(code: str, target_idx: int) -> list[str]:
    """Collect enclosing `if (...)` condition expressions active at `target_idx` in `code`.

    Also handles single-statement `if (cond) stmt;` without braces on the same or next line.
    """
    guards: list[str] = []
    # 1. Brace-scoped if blocks
    for m in re.finditer(r"\bif\s*\(", code):
        if m.start() >= target_idx:
            break
        # Find matching ')'
        pdepth = 0
        j = m.end() - 1
        while j < len(code):
            if code[j] == "(":
                pdepth += 1
            elif code[j] == ")":
                pdepth -= 1
                if pdepth == 0:
                    break
            j += 1
        cond = code[m.end() : j]
        k = j + 1
        while k < len(code) and code[k].isspace():
            k += 1
        if k < len(code) and code[k] == "{":
            try:
                end_b = find_matching_brace(code, k)
            except ValueError:
                continue
            if k < target_idx < end_b:
                guards.append(cond)
        else:
            # Single-statement if (...) stmt;
            semi = code.find(";", k)
            if semi != -1 and k <= target_idx <= semi:
                guards.append(cond)
    return guards


# ---------------------------------------------------------------------------
# Live C++20 g++ behavioral verification harnesses
# ---------------------------------------------------------------------------


def _run_forked_exe(exe: Path, env_overrides: dict[str, str | None], args: list[str]) -> tuple[int, str, str]:
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith("HERD_")
    }
    for k, v in env_overrides.items():
        if v is None:
            env.pop(k, None)
        else:
            env[k] = v
    res = subprocess.run(
        [str(exe), *args],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        timeout=10,
    )
    return res.returncode, res.stdout.strip(), res.stderr.strip()


def verify_seams_env_and_preflight_cpp(seams_src: str) -> list[str]:
    """Compile the actual HERD_ROCM_QSA_FP16_KV parser + preflight() from seams.cpp
    and execute the full CCT exclusivity & fail-closed matrix using real g++ + child processes.
    """
    errs: list[str] = []
    if shutil.which("g++") is None:
        return ["host g++ not available to execute live C++ env/preflight harness"]

    expanded = preprocess_cpp(seams_src, COMPILE_MODES["HIP_HOST"])
    env_fn_info = extract_function_containing_literal(expanded, '"HERD_ROCM_QSA_FP16_KV"')
    if env_fn_info is None:
        return ["R1: missing parser function referencing HERD_ROCM_QSA_FP16_KV in seams.cpp"]
    env_fn_name, env_fn_def, _ = env_fn_info

    tq_fn_info = extract_function(expanded, "tq_kv")
    if tq_fn_info is None:
        return ["R2: missing tq_kv() in seams.cpp"]
    tq_fn_def, _ = tq_fn_info

    preflight_info = extract_function(expanded, "preflight")
    if preflight_info is None:
        return ["R2: missing preflight() in seams.cpp"]
    preflight_def, _ = preflight_info

    # Also grab helper wrappers like is_saw4/is_turbo4 if preflight calls them.
    extra_helpers: list[str] = []
    for hname in ("is_turbo4", "is_saw4"):
        h = extract_function(expanded, hname)
        if h is not None:
            extra_helpers.append(h[0])

    # Extract enum TqKv definition
    enum_m = re.search(r"enum\s+class\s+TqKv\s*\{[^}]*\}\s*;", expanded)
    enum_def = enum_m.group(0) if enum_m else "enum class TqKv { kUnset, kTurbo3V, kTurbo4K3V, kSaw4K4V };"

    harness_cpp = f"""
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

struct StubCfg {{ bool enabled = false; }};
static StubCfg bfla_cfg() {{
    const char* v = std::getenv("HERD_BFLA");
    return StubCfg{{v && std::strcmp(v, "1") == 0}};
}}
static StubCfg hachi_cfg() {{
    const char* v = std::getenv("HERD_HACHI");
    return StubCfg{{v && std::strcmp(v, "1") == 0}};
}}
static bool diag_q8() {{
    const char* v = std::getenv("HERD_TURBOQUANT_DIAG_Q8");
    return v && std::strcmp(v, "1") == 0;
}}

{enum_def}
{tq_fn_def}
{chr(10).join(extra_helpers)}
{env_fn_def}
{preflight_def}

int main(int argc, char** argv) {{
    if (argc > 1 && std::strcmp(argv[1], "parse_only") == 0) {{
        bool on = static_cast<bool>({env_fn_name}());
        std::printf("FP16=%d\\n", on ? 1 : 0);
        return 0;
    }}
    preflight();
    bool on = static_cast<bool>({env_fn_name}());
    std::printf("PREFLIGHT_OK FP16=%d\\n", on ? 1 : 0);
    return 0;
}}
"""
    with tempfile.TemporaryDirectory(prefix="herd_r1a_seams_") as td:
        cpp_path = Path(td) / "harness.cpp"
        exe_path = Path(td) / "harness"
        cpp_path.write_text(harness_cpp, encoding="utf-8")
        comp = subprocess.run(
            ["g++", "-std=c++20", "-O2", "-Wall", "-Wextra", str(cpp_path), "-o", str(exe_path)],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        if comp.returncode != 0:
            return [f"R1/R2 harness failed to compile extracted seams.cpp logic:\n{comp.stderr}"]

        # CCT Table 1 (R1): HERD_ROCM_QSA_FP16_KV parsing & fail-closed validation
        r1_rows: list[tuple[str, str | None, str]] = [
            ("unset", None, "FP16=0"),
            ("empty", "", "FP16=0"),
            ("zero", "0", "FP16=0"),
            ("one", "1", "FP16=1"),
            ("true_invalid", "true", "ABORT"),
            ("two_invalid", "2", "ABORT"),
            ("trailing_space", "1 ", "ABORT"),
            ("leading_space", " 1", "ABORT"),
            ("leading_zero", "01", "ABORT"),
            ("negative", "-1", "ABORT"),
            ("yes_invalid", "yes", "ABORT"),
            ("false_invalid", "false", "ABORT"),
        ]
        for label, val, expected in r1_rows:
            rc, out, err = _run_forked_exe(
                exe_path,
                {"HERD_ROCM_QSA_FP16_KV": val, "HERD_TQ_KV": "saw4k4v"},
                ["parse_only"],
            )
            if expected == "ABORT":
                if rc != -signal.SIGABRT and rc != 128 + signal.SIGABRT:
                    errs.append(
                        f"R1[{label}] HERD_ROCM_QSA_FP16_KV={val!r}: expected SIGABRT, got rc={rc} out={out!r}"
                    )
                elif not err:
                    errs.append(
                        f"R1[{label}] HERD_ROCM_QSA_FP16_KV={val!r}: aborted without stderr diagnostic"
                    )
            else:
                if rc != 0 or out != expected:
                    errs.append(
                        f"R1[{label}] HERD_ROCM_QSA_FP16_KV={val!r}: expected rc=0 {expected!r}, got rc={rc} out={out!r} err={err!r}"
                    )

        # CCT Table 2 (R2): preflight() exclusivity product
        # (case_name, fp16_env, tq_kv, bfla, hachi, diag_q8, expect_abort)
        r2_rows: list[tuple[str, str | None, str | None, str | None, str | None, str | None, bool]] = [
            # Invalid fp16 value must abort in preflight even when HERD_TQ_KV is unset/none!
            ("preflight_invalid_env_unset_tq", "true", None, None, None, None, True),
            ("preflight_trailing_space_saw4", "1 ", "saw4k4v", None, None, None, True),
            # Valid FP16 + saw4k4v + no conflicting modules -> PASS
            ("fp16_saw4_clean", "1", "saw4k4v", "0", "0", "0", False),
            ("fp16_saw4_unset_others", "1", "saw4k4v", None, None, None, False),
            # FP16 + wrong HERD_TQ_KV -> ABORT
            ("fp16_tq_unset", "1", None, None, None, None, True),
            ("fp16_tq_none", "1", "none", None, None, None, True),
            ("fp16_tq_turbo3v", "1", "turbo3v", None, None, None, True),
            ("fp16_tq_turbo4k3v", "1", "turbo4k3v", None, None, None, True),
            # FP16 + saw4k4v + single conflict -> ABORT
            ("fp16_with_bfla", "1", "saw4k4v", "1", "0", "0", True),
            ("fp16_with_hachi", "1", "saw4k4v", "0", "1", "0", True),
            ("fp16_with_diag_q8", "1", "saw4k4v", "0", "0", "1", True),
            # FP16 + saw4k4v + multi-conflict -> ABORT
            ("fp16_with_bfla_hachi", "1", "saw4k4v", "1", "1", "0", True),
            ("fp16_with_all_three", "1", "saw4k4v", "1", "1", "1", True),
            # FP16 OFF (0 / unset / "") -> legacy combinations MUST keep passing!
            ("off_none", "0", "none", None, None, None, False),
            ("off_turbo3v", None, "turbo3v", None, None, None, False),
            ("off_turbo4k3v_diag", "", "turbo4k3v", None, None, "1", False),
            ("off_saw4_bfla_hachi", "0", "saw4k4v", "1", "1", "0", False),
            # Legacy saw4 + diag_q8 must still abort
            ("off_saw4_diag_q8_legacy_abort", "0", "saw4k4v", "0", "0", "1", True),
        ]
        for cname, fp16_v, tq_v, bfla_v, hachi_v, diag_v, exp_abort in r2_rows:
            rc, out, err = _run_forked_exe(
                exe_path,
                {
                    "HERD_ROCM_QSA_FP16_KV": fp16_v,
                    "HERD_TQ_KV": tq_v,
                    "HERD_BFLA": bfla_v,
                    "HERD_HACHI": hachi_v,
                    "HERD_TURBOQUANT_DIAG_Q8": diag_v,
                },
                [],
            )
            aborted = rc == -signal.SIGABRT or rc == 128 + signal.SIGABRT
            if exp_abort and not aborted:
                errs.append(
                    f"R2[{cname}] expected SIGABRT, got rc={rc} out={out!r} err={err!r}"
                )
            elif not exp_abort and rc != 0:
                errs.append(
                    f"R2[{cname}] expected rc=0, got rc={rc} out={out!r} err={err!r}"
                )
    return errs


def verify_qsa_env_precedence_cpp(hip_src: str) -> list[str]:
    """Compile extracted fp16_split_step_env() & fp16_direct1_max_env() under HIP_HOST
    and MUSA_MP21_DEV modes and execute the full precedence + boundary + fail-closed matrix.
    """
    errs: list[str] = []
    if shutil.which("g++") is None:
        return ["host g++ not available to execute live C++ QSA env harness"]

    for mode_name, is_hip in (("HIP_HOST", True), ("MUSA_MP21_DEV", False)):
        expanded = preprocess_cpp(hip_src, COMPILE_MODES[mode_name])
        split_fn = extract_function(expanded, "fp16_split_step_env")
        dir_fn = extract_function(expanded, "fp16_direct1_max_env")
        if split_fn is None or dir_fn is None:
            errs.append(f"R8[{mode_name}]: missing fp16_split_step_env or fp16_direct1_max_env")
            continue

        # Also extract any host-side static helper called by those two env functions.
        extra_defs: list[str] = []
        seen_helpers = {"fp16_split_step_env", "fp16_direct1_max_env"}
        for body in (split_fn[1], dir_fn[1]):
            for callee in re.findall(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*\(", body):
                if callee in seen_helpers or callee in ("getenv", "strtol", "fprintf", "abort", "strcmp"):
                    continue
                h = extract_function(expanded, callee)
                if h is not None and "__device__" not in h[0] and "__global__" not in h[0]:
                    seen_helpers.add(callee)
                    extra_defs.append(h[0])

        harness = f"""
#include <cstdio>
#include <cstdlib>
#include <cstring>

{chr(10).join(extra_defs)}
{split_fn[0]}
{dir_fn[0]}

int main(int argc, char** argv) {{
    if (argc > 1 && std::strcmp(argv[1], "split") == 0) {{
        std::printf("%d\\n", fp16_split_step_env());
        return 0;
    }}
    std::printf("%d\\n", fp16_direct1_max_env());
    return 0;
}}
"""
        with tempfile.TemporaryDirectory(prefix=f"herd_r1a_qsaenv_{mode_name}_") as td:
            cpp_path = Path(td) / "env_harness.cpp"
            exe_path = Path(td) / "env_harness"
            cpp_path.write_text(harness, encoding="utf-8")
            comp = subprocess.run(
                ["g++", "-std=c++20", "-O2", "-Wall", "-Wextra", str(cpp_path), "-o", str(exe_path)],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            if comp.returncode != 0:
                errs.append(f"R8[{mode_name}] failed to compile env harness:\n{comp.stderr}")
                continue

            if is_hip:
                # (name, which, rocm_split, musa_split, rocm_dir, musa_dir, expected)
                rows: list[tuple[str, str, str | None, str | None, str | None, str | None, str]] = [
                    # SPLIT_STEP precedence & clamping
                    ("split_both_unset", "split", None, None, None, None, "0"),
                    ("split_rocm_wins", "split", "128", "64", None, None, "128"),
                    ("split_rocm_empty_falls_back_musa", "split", "", "96", None, None, "96"),
                    ("split_rocm_unset_falls_back_musa", "split", None, "256", None, None, "256"),
                    ("split_clamp_low", "split", "4", None, None, None, "16"),
                    ("split_clamp_high", "split", "9999", None, None, None, "4096"),
                    ("split_invalid_zero", "split", "abc", "128", None, None, "0"),
                    # DIRECT1_MAX precedence, explicit "0" override (CRITICAL!), boundaries, fail-closed
                    ("dir_both_unset", "dir", None, None, None, None, "0"),
                    ("dir_rocm_wins", "dir", None, None, "512", "1024", "512"),
                    ("dir_rocm_zero_must_NOT_fallback_musa", "dir", None, None, "0", "512", "0"),
                    ("dir_rocm_empty_falls_back_musa", "dir", None, None, "", "512", "512"),
                    ("dir_rocm_unset_falls_back_musa", "dir", None, None, None, "256", "256"),
                    ("dir_min_boundary_64", "dir", None, None, "64", None, "64"),
                    ("dir_max_boundary_2048", "dir", None, None, "2048", None, "2048"),
                    ("dir_below_min_63_abort", "dir", None, None, "63", "512", "ABORT"),
                    ("dir_above_max_2049_abort", "dir", None, None, "2049", None, "ABORT"),
                    ("dir_leading_zero_064_abort", "dir", None, None, "064", None, "ABORT"),
                    ("dir_trailing_junk_abort", "dir", None, None, "128x", None, "ABORT"),
                    ("dir_trailing_space_abort", "dir", None, None, "128 ", None, "ABORT"),
                    ("dir_negative_abort", "dir", None, None, "-64", None, "ABORT"),
                    ("dir_musa_fallback_invalid_abort", "dir", None, None, "", "63", "ABORT"),
                ]
            else:
                # Non-HIP (MUSA) preserves HERD_MUSA_QSA_* behavior and ignores HERD_ROCM_QSA_*
                rows = [
                    ("musa_split_reads_musa", "split", "128", "64", None, None, "64"),
                    ("musa_dir_reads_musa", "dir", None, None, "512", "256", "256"),
                    ("musa_dir_ignores_bad_rocm", "dir", None, None, "bad", "128", "128"),
                    ("musa_dir_invalid_musa_abort", "dir", None, None, "512", "63", "ABORT"),
                ]

            for cname, which, rs, ms, rd, md, exp in rows:
                rc, out, err = _run_forked_exe(
                    exe_path,
                    {
                        "HERD_ROCM_QSA_SPLIT_STEP": rs,
                        "HERD_MUSA_QSA_SPLIT_STEP": ms,
                        "HERD_ROCM_QSA_FP16_DIRECT1_MAX": rd,
                        "HERD_MUSA_QSA_FP16_DIRECT1_MAX": md,
                    },
                    [which],
                )
                aborted = rc == -signal.SIGABRT or rc == 128 + signal.SIGABRT
                if exp == "ABORT":
                    if not aborted:
                        errs.append(f"R8[{mode_name}:{cname}] expected SIGABRT, got rc={rc} out={out!r}")
                else:
                    if rc != 0 or out != exp:
                        errs.append(
                            f"R8[{mode_name}:{cname}] expected rc=0 {exp!r}, got rc={rc} out={out!r} err={err!r}"
                        )
    return errs


# ---------------------------------------------------------------------------
# Unified contract auditor (drives both live worktree tests and 14-mutant matrix)
# ---------------------------------------------------------------------------


def audit_r1a_tree(sources: dict[str, str], run_cpp: bool = True) -> dict[str, list[str]]:
    """Audit all R1..R10 contracts on a 4-file source map; returns {rule_id: [errors]}."""
    v: dict[str, list[str]] = {r: [] for r in RULES}
    hip_src = sources[FILE_HIP]
    hpp_src = sources[FILE_HPP]
    seams_src = sources[FILE_SEAMS]
    q4_src = sources[FILE_Q4]

    # ---- R1 & R2: Env parsing & preflight exclusivity (live g++ + static backup) ----
    if run_cpp:
        cpp_errs = verify_seams_env_and_preflight_cpp(seams_src)
        for e in cpp_errs:
            if e.startswith("R2"):
                v["R2_PREFLIGHT_EXCLUSIVITY_MATRIX"].append(e)
            else:
                v["R1_ENV_PARSE_FAIL_CLOSED"].append(e)
    else:
        exp_seams = preprocess_cpp(seams_src, COMPILE_MODES["HIP_HOST"])
        if '"HERD_ROCM_QSA_FP16_KV"' not in exp_seams:
            v["R1_ENV_PARSE_FAIL_CLOSED"].append("missing HERD_ROCM_QSA_FP16_KV in seams.cpp")

    # ---- R3: Config struct & seams.cpp -> qwen4_hip::register_seams propagation ----
    exp_hpp = strip_comments(preprocess_cpp(hpp_src, COMPILE_MODES["HIP_HOST"]))
    cfg_m = re.search(r"struct\s+Config\s*\{([^}]*)\}", exp_hpp, re.S)
    if not cfg_m:
        v["R3_CONFIG_PROPAGATION"].append("qwen4_hip.hpp missing struct Config")
    elif not re.search(r"\bbool\s+fp16_kv\s*=\s*false\s*;", cfg_m.group(1)):
        v["R3_CONFIG_PROPAGATION"].append("qwen4_hip.hpp struct Config missing `bool fp16_kv = false;`")

    exp_seams_clean = strip_comments(preprocess_cpp(seams_src, COMPILE_MODES["HIP_HOST"]))
    reg_call = re.search(
        r"qwen4_hip::register_seams\s*\(\s*\{([^}]*)\}\s*\)", exp_seams_clean, re.S
    )
    if not reg_call:
        v["R3_CONFIG_PROPAGATION"].append("seams.cpp missing qwen4_hip::register_seams({...}) call")
    else:
        args = [a.strip() for a in reg_call.group(1).split(",") if a.strip()]
        if len(args) < 4:
            v["R3_CONFIG_PROPAGATION"].append(
                f"seams.cpp passes only {len(args)} fields to qwen4_hip::Config (expected 4 incl. fp16_kv)"
            )

    # ---- R4: FP16 planes (width*2, 0, width*2, 0) & geometry guard (head_dim==256, (16,2)|(8,1)) ----
    exp_q4 = preprocess_cpp(q4_src, COMPILE_MODES["HIP_HOST"])
    exp_q4_clean = strip_comments(exp_q4)

    if "#include <qsa_fp16_musa.hpp>" not in exp_q4_clean and '#include "qsa_fp16_musa.hpp"' not in exp_q4_clean:
        v["R4_FP16_PLANES_AND_GEOMETRY"].append("qwen4_hip.cpp does not include qsa_fp16_musa.hpp")

    fp16_act = extract_function(exp_q4, "fp16_kv_active")
    if fp16_act is None:
        v["R4_FP16_PLANES_AND_GEOMETRY"].append("qwen4_hip.cpp missing fp16_kv_active(const Qwen4*)")
    else:
        if "g_cfg.fp16_kv" not in fp16_act[1] or "q4compressed" not in fp16_act[1]:
            v["R4_FP16_PLANES_AND_GEOMETRY"].append(
                "fp16_kv_active must require both g_cfg.fp16_kv and q4compressed(e)"
            )

    q4p_fn = extract_function(exp_q4, "q4_planes")
    if q4p_fn is None:
        v["R4_FP16_PLANES_AND_GEOMETRY"].append("qwen4_hip.cpp missing q4_planes(const Qwen4*)")
    else:
        # Must return {size_t(width) * 2, 0, size_t(width) * 2, 0} (or equivalent 2 * width, 0, 2 * width, 0)
        body = q4p_fn[1]
        fp16_plane_ok = bool(
            re.search(
                r"\{\s*(?:size_t\s*\([^)]+\)|[A-Za-z_][A-Za-z0-9_]*)\s*\*\s*(?:2u?|sizeof\s*\(\s*uint16_t\s*\))\s*,\s*0u?\s*,\s*"
                r"(?:size_t\s*\([^)]+\)|[A-Za-z_][A-Za-z0-9_]*)\s*\*\s*(?:2u?|sizeof\s*\(\s*uint16_t\s*\))\s*,\s*0u?\s*\}"
                r"|\{\s*(?:2u?|sizeof\s*\(\s*uint16_t\s*\))\s*\*\s*(?:size_t\s*\([^)]+\)|[A-Za-z_][A-Za-z0-9_]*)\s*,\s*0u?\s*,\s*"
                r"(?:2u?|sizeof\s*\(\s*uint16_t\s*\))\s*\*\s*(?:size_t\s*\([^)]+\)|[A-Za-z_][A-Za-z0-9_]*)\s*,\s*0u?\s*\}",
                body,
            )
            or (
                re.search(r"size_t\s+(\w+)\s*=\s*[^;]*\*\s*(?:2u?|sizeof\s*\(\s*uint16_t\s*\))", body)
                and re.search(r"\{\s*(\w+)\s*,\s*0u?\s*,\s*\1\s*,\s*0u?\s*\}", body)
            )
        )
        if not fp16_plane_ok or "fp16_kv_active" not in body:
            v["R4_FP16_PLANES_AND_GEOMETRY"].append(
                "q4_planes() must check fp16_kv_active(e) and return {width*2, 0, width*2, 0} (0 scales)"
            )

    for caller in ("q4alloc", "q4planes"):
        cfn = extract_function(exp_q4, caller)
        if cfn is None or "q4_planes(" not in cfn[1]:
            v["R4_FP16_PLANES_AND_GEOMETRY"].append(
                f"{caller}() must call q4_planes(e) so alloc and save/load plane strides stay identical"
            )

    geom_fn = extract_function(exp_q4, "q4geometry")
    if geom_fn is None:
        v["R4_FP16_PLANES_AND_GEOMETRY"].append("qwen4_hip.cpp missing q4geometry")
    else:
        gb = geom_fn[1]
        geom_check_text = gb
        if "q4_prep_fp16_heads_ok" in gb:
            helper_fn = extract_function(exp_q4, "q4_prep_fp16_heads_ok")
            if helper_fn is not None:
                geom_check_text = gb + "\n" + helper_fn[1]
        pair_16_2 = bool(
            re.search(r"n_head_?\s*==\s*16\s*&&\s*(?:e->)?n_kv_?\s*==\s*2", geom_check_text)
            or re.search(r"n_kv_?\s*==\s*2\s*&&\s*(?:e->)?n_head_?\s*==\s*16", geom_check_text)
        )
        pair_8_1 = bool(
            re.search(r"n_head_?\s*==\s*8\s*&&\s*(?:e->)?n_kv_?\s*==\s*1", geom_check_text)
            or re.search(r"n_kv_?\s*==\s*1\s*&&\s*(?:e->)?n_head_?\s*==\s*8", geom_check_text)
        )
        has_fp16_geom = (
            ("fp16_kv_active" in gb or "g_cfg.fp16_kv" in gb)
            and "256" in gb
            and pair_16_2
            and pair_8_1
        )
        if not has_fp16_geom:
            v["R4_FP16_PLANES_AND_GEOMETRY"].append(
                "q4geometry() must enforce head_dim_==256 and (n_head_,n_kv_) in {(16,2),(8,1)} when FP16 QSA is active"
            )

    # ---- R5: Archive layout tag isolation (0x80u vs 1u/2u/3u) ----
    tag_fn = extract_function(exp_q4, "layout_tag_bits")
    if tag_fn is None:
        v["R5_ARCHIVE_TAG_ISOLATION"].append("qwen4_hip.cpp missing layout_tag_bits")
    else:
        tb = tag_fn[1]
        if not (re.search(r"0x80u?\b", tb) and ("fp16_kv_active" in tb or "g_cfg.fp16_kv" in tb)):
            v["R5_ARCHIVE_TAG_ISOLATION"].append(
                "layout_tag_bits must return 0x80u when FP16 QSA is active (disjoint from 1u/2u/3u)"
            )
        if not all(x in tb for x in ("3u", "2u", "1u")):
            v["R5_ARCHIVE_TAG_ISOLATION"].append("layout_tag_bits lost legacy 1u/2u/3u tags")
    for sfn_name in ("q4save", "q4load"):
        sfn = extract_function(exp_q4, sfn_name)
        if sfn is None or "layout_tag_bits(" not in sfn[1]:
            v["R5_ARCHIVE_TAG_ISOLATION"].append(f"{sfn_name}() must stamp/check layout_tag_bits")

    # ---- R6: All 4 forward paths wired to herd::qsa_fp16::* with ZERO query rotation ----
    # 6a. q4store
    store_fn = extract_function(exp_q4, "q4store")
    if store_fn is None or "store_fp16_musa" not in store_fn[1] or "fp16_kv_active" not in store_fn[1]:
        v["R6_FORWARD_PATHS_WIRED_ZERO_ROTATION"].append(
            "q4store() must dispatch fp16_kv_active(e) to herd::qsa_fp16::store_fp16_musa"
        )

    # 6b. q4attn: fused prep (n==1 -> q4_prep_fp16_musa, n>1 -> q4_prep_fp16_window_musa under !axes && n<=16)
    attn_fn = extract_function(exp_q4, "q4attn")
    if attn_fn is None:
        v["R6_FORWARD_PATHS_WIRED_ZERO_ROTATION"].append("qwen4_hip.cpp missing q4attn")
    else:
        ab = attn_fn[1]
        for sym in ("fp16_kv_active", "q4_prep_fp16_musa", "q4_prep_fp16_window_musa"):
            if sym not in ab:
                v["R6_FORWARD_PATHS_WIRED_ZERO_ROTATION"].append(
                    f"q4attn() missing {sym} fused FP16 prep dispatch"
                )
        # Ensure !axes and n <= 8 guard fused prep (matches q4_prep_fp16_window_musa rows <= 8 contract)
        if "!axes" not in ab or not re.search(r"\bn\s*<=\s*8\b", ab):
            v["R6_FORWARD_PATHS_WIRED_ZERO_ROTATION"].append(
                "q4attn() fused FP16 prep must be guarded by `!axes` and `n <= 8`"
            )

    # 6c. q4apply: sparse -> q4_qsa_score + q4_qsa_topk + attend_fp16_selected_musa;
    #              dense -> attend_fp16_dense_musa; prefill -> attend_batch or attend_fp16_dense_musa;
    #              NEVER rotate_query_h128 / rotate_query on FP16 path!
    apply_fn = extract_function(exp_q4, "q4apply")
    if apply_fn is None:
        v["R6_FORWARD_PATHS_WIRED_ZERO_ROTATION"].append("qwen4_hip.cpp missing q4apply")
    else:
        apb = apply_fn[1]
        for sym in ("fp16_kv_active", "attend_fp16_selected_musa", "attend_fp16_dense_musa"):
            if sym not in apb:
                v["R6_FORWARD_PATHS_WIRED_ZERO_ROTATION"].append(f"q4apply() missing {sym}")
        # Locate the fp16_kv_active(e) block in q4apply and verify zero rotation + early return
        fp16_if = re.search(r"\bif\s*\([^;\n{}]*fp16_kv_active\s*\([^)]*\)[^;\n{}]*\)\s*\{", apb)
        if not fp16_if:
            v["R6_FORWARD_PATHS_WIRED_ZERO_ROTATION"].append(
                "q4apply() must isolate fp16_kv_active(e) in a dedicated early-return block (0 rotation)"
            )
        else:
            bclose = find_matching_brace(apb, fp16_if.end() - 1)
            fp16_blk = apb[fp16_if.end() : bclose]
            for forbidden in ("rotate_query_h128", "rotate_query(", "attend_prefill_turbo3", "attend_selected_turbo3"):
                if forbidden in fp16_blk:
                    v["R6_FORWARD_PATHS_WIRED_ZERO_ROTATION"].append(
                        f"q4apply() FP16 block illegally calls {forbidden}"
                    )
            for req_sym in ("q4_qsa_score", "q4_qsa_topk", "attend_fp16_selected_musa", "attend_fp16_dense_musa"):
                if req_sym not in fp16_blk:
                    v["R6_FORWARD_PATHS_WIRED_ZERO_ROTATION"].append(
                        f"q4apply() FP16 block missing {req_sym}"
                    )
            if "return;" not in fp16_blk:
                v["R6_FORWARD_PATHS_WIRED_ZERO_ROTATION"].append(
                    "q4apply() FP16 block must return before falling through to SAW4/Turbo4 rotation"
                )

    # 6d. q4rows: wired to q4_prep_fp16_rows_host_musa + attend_fp16_seqs_musa (or store_fp16_rows_musa)
    rows_fn = extract_function(exp_q4, "q4rows")
    if rows_fn is None:
        v["R6_FORWARD_PATHS_WIRED_ZERO_ROTATION"].append("qwen4_hip.cpp missing q4rows")
    else:
        rb = rows_fn[1]
        fp16_rows_if = re.search(r"\bif\s*\([^;\n{}]*fp16_kv_active\s*\([^)]*\)[^;\n{}]*\)\s*\{", rb)
        if not fp16_rows_if:
            v["R6_FORWARD_PATHS_WIRED_ZERO_ROTATION"].append(
                "q4rows() must handle fp16_kv_active(e) in a dedicated block"
            )
        else:
            bclose = find_matching_brace(rb, fp16_rows_if.end() - 1)
            rblk = rb[fp16_rows_if.end() : bclose]
            for req_sym in ("q4_prep_fp16_rows_host_musa", "attend_fp16_seqs_musa", "q4project_out"):
                if req_sym not in rblk:
                    v["R6_FORWARD_PATHS_WIRED_ZERO_ROTATION"].append(
                        f"q4rows() FP16 block missing {req_sym}"
                    )
            if "q4apply(" not in rblk:
                v["R6_FORWARD_PATHS_WIRED_ZERO_ROTATION"].append(
                    "q4rows() FP16 block must fall back sparse slots to q4apply(...)"
                )
            for forbidden in ("rotate_query_h128", "rotate_query(", "attend_seqs_turbo3"):
                if forbidden in rblk:
                    v["R6_FORWARD_PATHS_WIRED_ZERO_ROTATION"].append(
                        f"q4rows() FP16 block illegally calls {forbidden}"
                    )
            if "return;" not in rblk:
                v["R6_FORWARD_PATHS_WIRED_ZERO_ROTATION"].append(
                    "q4rows() FP16 block must return before legacy SAW4/Turbo3 rows path"
                )

    # ---- R7: HIP Graph preservation (zero unguarded graph drops under FP16 QSA) ----
    # Inspect every occurrence of trim_step_graphs / drop_recordings / rec_off_ in qwen4_hip.cpp.
    # Every call site must be enclosed by a guard referencing g_cfg.hachi (or live in a hachi-only helper).
    hachi_only_funcs = {
        "try_hachi_decode",
        "prepare_hachi_batch_step",
        "plan_batch_graph",
        "q4keep",
        "q4load_state",
        "q4dtor",
    }
    for m in re.finditer(r"\b(trim_step_graphs|drop_recordings|rec_off_)\b", exp_q4_clean):
        pos = m.start()
        tok = m.group(1)
        # Find enclosing function name & body
        enc_name = "<unknown>"
        enc_body = exp_q4_clean
        enc_rel = pos
        for fm in re.finditer(
            r"(?:^|\n)[^\n;{}]*\b([A-Za-z_][A-Za-z0-9_]*)\s*\([^;{}]*\)\s*(?:noexcept\s*)?\{",
            exp_q4_clean,
        ):
            fn = fm.group(1)
            if fn in ("if", "for", "while", "switch", "else", "catch", "namespace", "struct"):
                continue
            bo = fm.end() - 1
            if bo > pos:
                break
            try:
                bc = find_matching_brace(exp_q4_clean, bo)
            except ValueError:
                continue
            if bo < pos < bc:
                enc_name = fn
                enc_body = exp_q4_clean[bo + 1 : bc]
                enc_rel = pos - (bo + 1)
                break
        if enc_name in hachi_only_funcs:
            # Verify hachi-only lifecycle functions are guarded by g_cfg.hachi or only registered under cfg.bfla||cfg.hachi
            if enc_name in ("q4keep", "q4load_state"):
                guards = extract_if_guards_for_index(enc_body, enc_rel)
                if not any("g_cfg.hachi" in g for g in guards):
                    v["R7_HIP_GRAPH_PRESERVATION"].append(
                        f"{enc_name}: {tok} not guarded by g_cfg.hachi (guards={guards})"
                    )
            continue
        guards = extract_if_guards_for_index(enc_body, enc_rel)
        # Also recognize top-level early-return guard clauses of the form:
        #   if (!g_cfg.hachi [|| ...]) return ...;
        # appearing before enc_rel at brace depth 0 (provably unreachable when g_cfg.hachi==false).
        has_top_level_early_return_guard = False
        prefix_text = enc_body[:enc_rel]
        depth = 0
        for idx_ch, ch in enumerate(prefix_text):
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth = max(0, depth - 1)
            elif depth == 0 and prefix_text.startswith("if", idx_ch):
                if idx_ch > 0 and (prefix_text[idx_ch - 1].isalnum() or prefix_text[idx_ch - 1] == "_"):
                    continue
                after_if = prefix_text[idx_ch + 2 :].lstrip()
                if not after_if.startswith("("):
                    continue
                m_er = re.match(
                    r"if\s*\(\s*!g_cfg\.hachi(?:\s*\|\|(?:[^;{}()]|\([^()]*\))*)?\)\s*(?:return\b[^;{}]*;|\{\s*return\b[^;{}]*;\s*\})",
                    prefix_text[idx_ch:],
                )
                if m_er:
                    has_top_level_early_return_guard = True
                    break
        if not any("g_cfg.hachi" in g for g in guards) and not has_top_level_early_return_guard:
            v["R7_HIP_GRAPH_PRESERVATION"].append(
                f"{enc_name}: {tok} reachable when g_cfg.hachi==false (FP16 QSA would drop HIP Graph; guards={guards})"
            )

    # ---- R8: qsa_fp16_musa.hip env precedence (ROCM > MUSA) + strict fail-closed ----
    if run_cpp:
        v["R8_QSA_HIP_ENV_PRECEDENCE_AND_FAIL_CLOSED"].extend(verify_qsa_env_precedence_cpp(hip_src))
    else:
        exp_hip_host = preprocess_cpp(hip_src, COMPILE_MODES["HIP_HOST"])
        for env_name in ("HERD_ROCM_QSA_SPLIT_STEP", "HERD_ROCM_QSA_FP16_DIRECT1_MAX"):
            if env_name not in exp_hip_host:
                v["R8_QSA_HIP_ENV_PRECEDENCE_AND_FAIL_CLOSED"].append(f"missing {env_name} in HIP_HOST")

    # ---- R9: Preprocessor hygiene across all 5 compile modes ----
    expanded_modes: dict[str, str] = {}
    for mode_name, defs in COMPILE_MODES.items():
        try:
            exp = preprocess_cpp(hip_src, defs)
        except ValueError as exc:
            v["R9_HIP_PREPROCESSOR_HYGIENE"].append(f"[{mode_name}] preprocessor error: {exc}")
            continue
        expanded_modes[mode_name] = exp
        if mode_name.startswith("HIP_"):
            code_no_comments = strip_comments(exp)
            for label, pat in HIP_FORBIDDEN_PATTERNS:
                m = pat.search(code_no_comments)
                if m:
                    line_no = code_no_comments[: m.start()].count("\n") + 1
                    v["R9_HIP_PREPROCESSOR_HYGIENE"].append(
                        f"[{mode_name}] forbidden {label} at line {line_no}: {m.group(0)!r}"
                    )
        elif mode_name == "MUSA_MP21_DEV":
            code_no_comments = strip_comments(exp)
            for must_keep in ("herd::musa_reduce::", "herd::musa_math::", '"+R"'):
                if must_keep not in code_no_comments:
                    v["R9_HIP_PREPROCESSOR_HYGIENE"].append(
                        f"[MUSA_MP21_DEV] regression: lost {must_keep!r} in MUSA build"
                    )

    # ---- R10: Native wave32 __shfl_xor reductions in HIP_GFX1030_DEV (no scalar SMEM fallback) ----
    if "HIP_GFX1030_DEV" in expanded_modes:
        hip_dev = expanded_modes["HIP_GFX1030_DEV"]
        helpers = collect_device_helpers(hip_dev)

        def check_shfl_no_scalar(
            func_label: str,
            region_code: str,
            forbidden_scalar: tuple[str, ...],
            require_width_hint: str,
        ) -> None:
            expanded_call = expand_callee_text(region_code, helpers)
            if "__shfl_xor(" not in expanded_call:
                v["R10_HIP_NATIVE_WAVE32_SHFL_REDUCTIONS"].append(
                    f"{func_label}: HIP_GFX1030_DEV does not reach native __shfl_xor(...) ({require_width_hint})"
                )
            for bad in forbidden_scalar:
                if bad in region_code:
                    v["R10_HIP_NATIVE_WAVE32_SHFL_REDUCTIONS"].append(
                        f"{func_label}: HIP_GFX1030_DEV still calls scalar SMEM reducer `{bad}`"
                    )

        # 10a. q4_prep_fp16_body: all 4 RMSNorm branches (MODE 1/2/3/4)
        prep_fn = extract_function(hip_dev, "q4_prep_fp16_body")
        if prep_fn is None:
            v["R10_HIP_NATIVE_WAVE32_SHFL_REDUCTIONS"].append("q4_prep_fp16_body missing in HIP_GFX1030_DEV")
        else:
            pbody = prep_fn[1]
            mode_blocks = list(re.finditer(r"if\s+constexpr\s*\(\s*MODE\s*==", pbody))
            if len(mode_blocks) < 4:
                v["R10_HIP_NATIVE_WAVE32_SHFL_REDUCTIONS"].append(
                    f"q4_prep_fp16_body expected 4 MODE branches, found {len(mode_blocks)}"
                )
            else:
                for idx_m, mm in enumerate(mode_blocks[:4], 1):
                    bo = pbody.find("{", mm.end())
                    bc = find_matching_brace(pbody, bo)
                    mchunk = pbody[bo + 1 : bc]
                    check_shfl_no_scalar(
                        f"q4_prep_fp16_body[MODE={idx_m}]",
                        mchunk,
                        ("fp16_reduce32_sum(",),
                        "wave32 5-step __shfl_xor(..., 32)",
                    )
                    # Must not stage xval*xval through sm.sv[itid] + double barrier for RMSNorm
                    if re.search(r"sm\.sv\s*\[\s*itid\s*\]\s*=\s*(?:xval\s*\*\s*xval|m\s*\*\s*m)", mchunk):
                        v["R10_HIP_NATIVE_WAVE32_SHFL_REDUCTIONS"].append(
                            f"q4_prep_fp16_body[MODE={idx_m}]: HIP still stages sq into sm.sv[itid] instead of warp __shfl_xor"
                        )

        # 10b. ov_fp16_scan_core: K-phase 16-lane dot + 16-key softmax max/sum
        scan_fn = extract_function(hip_dev, "ov_fp16_scan_core")
        if scan_fn is None:
            v["R10_HIP_NATIVE_WAVE32_SHFL_REDUCTIONS"].append("ov_fp16_scan_core missing in HIP_GFX1030_DEV")
        else:
            check_shfl_no_scalar(
                "ov_fp16_scan_core",
                scan_fn[1],
                ("fp16_reduce16_sum_f4(", "fp16_reduce16_max_strided<", "fp16_reduce16_sum_strided<"),
                "16-lane K-phase dot & 16-key softmax __shfl_xor",
            )

        # 10c. ov_fp16_merge_core: PerHead128 max & u32 sum
        merge_fn = extract_function(hip_dev, "ov_fp16_merge_core")
        if merge_fn is None:
            v["R10_HIP_NATIVE_WAVE32_SHFL_REDUCTIONS"].append("ov_fp16_merge_core missing in HIP_GFX1030_DEV")
        else:
            check_shfl_no_scalar(
                "ov_fp16_merge_core(PerHead128)",
                merge_fn[1],
                ("fp16_reduce32_max(", "fp16_reduce32_sum_u32("),
                "wave32 PerHead128 max & sum_u32 __shfl_xor",
            )

        # 10d. Direct1 QHead 128T kernel: 128-lane dot + 16-key softmax + PerHead128
        # Locate function containing direct1 half2 scan (k_u32[k_off] and v_u32[v_off]).
        d1_info = extract_function_containing_literal(hip_dev, "k_u32[k_off]")
        if d1_info is None:
            v["R10_HIP_NATIVE_WAVE32_SHFL_REDUCTIONS"].append(
                "Direct1 QHead 128T kernel missing in HIP_GFX1030_DEV"
            )
        else:
            d1_name, _, d1_body = d1_info
            check_shfl_no_scalar(
                f"Direct1({d1_name})",
                d1_body,
                ("fp16_reduce32_sum(", "fp16_reduce32_max(", "fp16_reduce32_sum_u32("),
                "128-lane dot + 16-key softmax + PerHead128 __shfl_xor",
            )
            # Also catch residual tid==0 serial 16-key softmax loop in Direct1 under HIP
            if re.search(
                r"if\s*\(\s*tid\s*==\s*0\s*\)\s*\{[^}]*for\s*\(\s*int\s+k\s*=\s*0\s*;\s*k\s*<\s*n_tile",
                d1_body,
                re.S,
            ):
                v["R10_HIP_NATIVE_WAVE32_SHFL_REDUCTIONS"].append(
                    f"Direct1({d1_name}): HIP still uses tid==0 serial 16-key softmax loop instead of __shfl_xor"
                )

    return v


# ---------------------------------------------------------------------------
# IEEE-754 binary32 wave32 shuffle simulation & numerical oracle (R11)
# ---------------------------------------------------------------------------


def f32(x: float) -> float:
    return struct.unpack("<f", struct.pack("<f", x))[0]


def f32_add(a: float, b: float) -> float:
    return f32(f32(a) + f32(b))


def f32_mul(a: float, b: float) -> float:
    return f32(f32(a) * f32(b))


def f32_max(a: float, b: float) -> float:
    if math.isnan(a):
        return f32(b)
    if math.isnan(b):
        return f32(a)
    return f32(a if a >= b else b)


def sim_shfl_xor_f32(vals: list[float], lane_mask: int, width: int = 32) -> list[float]:
    """Simulate AMD wave32 __shfl_xor(val, lane_mask, width) faithfully."""
    assert len(vals) % width == 0
    out = [0.0] * len(vals)
    for base in range(0, len(vals), width):
        for lane in range(width):
            src = lane ^ (lane_mask & (width - 1))
            out[base + lane] = vals[base + src]
    return out


def sim_shfl_xor_u32(vals: list[int], lane_mask: int, width: int = 32) -> list[int]:
    assert len(vals) % width == 0
    out = [0] * len(vals)
    for base in range(0, len(vals), width):
        for lane in range(width):
            src = lane ^ (lane_mask & (width - 1))
            out[base + lane] = vals[base + src]
    return out


def sim_wave32_rmsnorm_ss_256(xs: list[float]) -> float:
    """256T (8x wave32) __shfl_xor RMSNorm sum-of-squares reduction."""
    assert len(xs) == 256
    sq = [f32_mul(x, x) for x in xs]
    for off in (16, 8, 4, 2, 1):
        sh = sim_shfl_xor_f32(sq, off, 32)
        sq = [f32_add(a, b) for a, b in zip(sq, sh)]
    sw = [sq[w * 32] for w in range(8)]
    return f32_add(
        f32_add(f32_add(sw[0], sw[1]), f32_add(sw[2], sw[3])),
        f32_add(f32_add(sw[4], sw[5]), f32_add(sw[6], sw[7])),
    )


def sim_smem_tree_rmsnorm_ss_256(xs: list[float]) -> float:
    """Baseline SMEM 32-element tree reduction used on MUSA."""
    assert len(xs) == 256
    sq = [f32_mul(x, x) for x in xs]
    sw = []
    for w in range(8):
        p = sq[w * 32 : (w + 1) * 32]
        def g4(j: int) -> float:
            return f32_add(f32_add(p[j], p[j + 16]), f32_add(p[j + 8], p[j + 24]))
        even = f32_add(f32_add(g4(0), g4(4)), f32_add(g4(2), g4(6)))
        odd = f32_add(f32_add(g4(1), g4(5)), f32_add(g4(3), g4(7)))
        sw.append(f32_add(even, odd))
    return f32_add(
        f32_add(f32_add(sw[0], sw[1]), f32_add(sw[2], sw[3])),
        f32_add(f32_add(sw[4], sw[5]), f32_add(sw[6], sw[7])),
    )


def sim_16lane_dot_shfl(partials16: list[float]) -> float:
    assert len(partials16) == 16
    v = [f32(x) for x in partials16]
    for off in (8, 4, 2, 1):
        sh = sim_shfl_xor_f32(v, off, 16)
        v = [f32_add(a, b) for a, b in zip(v, sh)]
    return v[0]


def sim_online_softmax_16_shfl(scores: list[float], valid_mask: list[bool], n_tile: int) -> tuple[float, float, list[float]]:
    """Wave32/16-lane online softmax with -INFINITY masked keys (zero NaN guarantee)."""
    assert 1 <= n_tile <= 16
    lanes = [f32(scores[k]) if (k < n_tile and valid_mask[k]) else float("-inf") for k in range(16)]
    m = list(lanes)
    for off in (8, 4, 2, 1):
        sh = sim_shfl_xor_f32(m, off, 16)
        m = [f32_max(a, b) for a, b in zip(m, sh)]
    tmax = m[0]
    w = [
        f32(math.exp(f32(lanes[k] - tmax))) if (math.isfinite(tmax) and math.isfinite(lanes[k])) else 0.0
        for k in range(16)
    ]
    s = list(w)
    for off in (8, 4, 2, 1):
        sh = sim_shfl_xor_f32(s, off, 16)
        s = [f32_add(a, b) for a, b in zip(s, sh)]
    return tmax, s[0], w[:n_tile]


def sim_perhead128_shfl(vals256: list[float]) -> tuple[list[float], list[int], list[int]]:
    """Simulate 256T PerHead128 (2 x 128 sub-heads) via wave32 __shfl_xor max & u32 sum."""
    assert len(vals256) == 256
    am_lane = [f32(abs(x)) for x in vals256]
    for off in (16, 8, 4, 2, 1):
        sh = sim_shfl_xor_f32(am_lane, off, 32)
        am_lane = [f32_max(a, b) for a, b in zip(am_lane, sh)]
    sub_am = [
        f32_max(f32_max(am_lane[0], am_lane[32]), f32_max(am_lane[64], am_lane[96])),
        f32_max(f32_max(am_lane[128], am_lane[160]), f32_max(am_lane[192], am_lane[224])),
    ]
    codes: list[int] = []
    for i, x in enumerate(vals256):
        am = sub_am[i >> 7]
        if am > 0.0:
            q = int(round(f32(x) * f32(127.0 / am)))
            q = max(-127, min(127, q))
            codes.append(q + 128)
        else:
            codes.append(128)
    u_lane = list(codes)
    for off in (16, 8, 4, 2, 1):
        sh = sim_shfl_xor_u32(u_lane, off, 32)
        u_lane = [(a + b) & 0xFFFFFFFF for a, b in zip(u_lane, sh)]
    h_scale = [f32(am * f32(1.0 / 127.0)) if am > 0.0 else 0.0 for am in sub_am]
    h_bias = []
    for sub in range(2):
        tot_u = (u_lane[sub * 128 + 0] + u_lane[sub * 128 + 32]) + (
            u_lane[sub * 128 + 64] + u_lane[sub * 128 + 96]
        )
        # Signed 32-bit exact identity: 131072 - 8 * sum(q + 128) = -8 * sum(q)
        raw = (131072 - (tot_u << 3)) & 0xFFFFFFFF
        h_bias.append(raw - 0x100000000 if raw >= 0x80000000 else raw)
    return h_scale, h_bias, codes


# ---------------------------------------------------------------------------
# Canonical reference fixture + 14 targeted single-defect mutants (R12)
# ---------------------------------------------------------------------------


def build_canonical_r1a_fixture() -> dict[str, str]:
    """Self-contained minimal specification-compliant 4-file fixture for mutant kill-matrix validation."""
    seams_cpp = r'''
enum class TqKv { kUnset, kTurbo3V, kTurbo4K3V, kSaw4K4V };
TqKv tq_kv() {
    static const TqKv mode = [] {
        const char* v = std::getenv("HERD_TQ_KV");
        if (!v || !*v || std::strcmp(v, "none") == 0) return TqKv::kUnset;
        if (std::strcmp(v, "turbo3v") == 0) return TqKv::kTurbo3V;
        if (std::strcmp(v, "turbo4k3v") == 0) return TqKv::kTurbo4K3V;
        if (std::strcmp(v, "saw4k4v") == 0) return TqKv::kSaw4K4V;
        std::fprintf(stderr, "invalid HERD_TQ_KV\n");
        std::abort();
    }();
    return mode;
}
bool is_turbo4() { return tq_kv() == TqKv::kTurbo4K3V; }
bool is_saw4() { return tq_kv() == TqKv::kSaw4K4V; }
bool rocm_qsa_fp16_kv() {
    static const bool on = [] {
        const char* v = std::getenv("HERD_ROCM_QSA_FP16_KV");
        if (!v || !*v || std::strcmp(v, "0") == 0) return false;
        if (std::strcmp(v, "1") == 0) return true;
        std::fprintf(stderr, "invalid HERD_ROCM_QSA_FP16_KV='%s'\n", v);
        std::abort();
    }();
    return on;
}
int register_seams() {
    const auto q4_mode = is_saw4() ? herd::turbo_kv::qwen4_hip::Mode::kSaw4K4V
                       : is_turbo4() ? herd::turbo_kv::qwen4_hip::Mode::kTurbo4K3V
                                     : herd::turbo_kv::qwen4_hip::Mode::kTurbo3V;
    return herd::turbo_kv::qwen4_hip::register_seams(
        {q4_mode, bfla_cfg().enabled, hachi_cfg().enabled, rocm_qsa_fp16_kv()});
}
void preflight() {
    (void)tq_kv();
    (void)bfla_cfg();
    (void)hachi_cfg();
    const bool fp16 = rocm_qsa_fp16_kv();
    if (tq_kv() == TqKv::kSaw4K4V && diag_q8()) {
        std::fprintf(stderr, "saw4 incompatible with diag_q8\n");
        std::abort();
    }
    if (fp16) {
        if (tq_kv() != TqKv::kSaw4K4V) {
            std::fprintf(stderr, "HERD_ROCM_QSA_FP16_KV=1 requires HERD_TQ_KV=saw4k4v\n");
            std::abort();
        }
        if (bfla_cfg().enabled) {
            std::fprintf(stderr, "HERD_ROCM_QSA_FP16_KV=1 incompatible with BFLA\n");
            std::abort();
        }
        if (hachi_cfg().enabled) {
            std::fprintf(stderr, "HERD_ROCM_QSA_FP16_KV=1 incompatible with Hachi\n");
            std::abort();
        }
        if (diag_q8()) {
            std::fprintf(stderr, "HERD_ROCM_QSA_FP16_KV=1 incompatible with diag_q8\n");
            std::abort();
        }
    }
}
'''
    qwen4_hpp = r'''
#pragma once
namespace herd::turbo_kv::qwen4_hip {
enum class Mode { kUnset, kTurbo3V, kTurbo4K3V, kSaw4K4V };
struct Config {
    Mode mode = Mode::kUnset;
    bool bfla = false;
    bool hachi = false;
    bool fp16_kv = false;
};
}
'''
    qwen4_cpp = r'''
#include <qsa_fp16_musa.hpp>
bool fp16_kv_active(const Qwen4* e) {
    return g_cfg.fp16_kv && q4compressed(e);
}
herd::turbo_kv::Planes q4_planes(const Qwen4* e) {
    const int width = e->n_kv_ * e->head_dim_;
    if (fp16_kv_active(e)) return {size_t(width) * 2u, 0, size_t(width) * 2u, 0};
    return planes(width);
}
void q4geometry(Qwen4* e) {
    original_q4geometry(e);
    if (fp16_kv_active(e)) {
        if (e->head_dim_ != 256 || !((e->n_head_ == 16 && e->n_kv_ == 2) || (e->n_head_ == 8 && e->n_kv_ == 1)))
            fail("FP16 QSA geometry mismatch");
    }
}
void q4alloc(Qwen4* e) {
    const auto p = q4_planes(e);
    (void)p;
}
void q4store(Qwen4* e, Qwen4::Block& b, int64_t pos, int n, bool projected) {
    if (fp16_kv_active(e)) {
        herd::qsa_fp16::store_fp16_musa(e->k_, e->v_, nullptr, nullptr, 512, pos, n, nullptr, e->st_);
        return;
    }
    store(q4cache(e, b, e->bound()), e->k_, e->v_, 512, pos, n, nullptr, e->st_);
}
void q4apply(Qwen4* e, const Qwen4::Block& b, Cache c, int seq, int il, int row, int64_t pos, int n,
             const long long* at, int room, const float* idx_pool, bool sparse, bool batch, bool q_rotated = false) {
    if (fp16_kv_active(e)) {
        if (sparse) {
            q4_qsa_score(nullptr, idx_pool, e->score_, 0, 0, 0, 0, 0, pos, n, e->st_, at);
            q4_qsa_topk(e->score_, 0, nullptr, 0, nullptr, 0, 0, pos, n, e->st_, at);
            herd::qsa_fp16::attend_fp16_selected_musa(nullptr, nullptr, nullptr, nullptr, nullptr, 0, 0, 0, at,
                nullptr, 16, 2, n, 1.0f, e->score_, 0, e->st_);
            return;
        }
        herd::qsa_fp16::attend_fp16_dense_musa(nullptr, nullptr, nullptr, nullptr, 16, 2, pos, n, false, 1.0f,
            e->st_, e->score_, 0, at, room);
        return;
    }
    if (!q_rotated && is_saw4()) herd::saw4::rotate_query_h128(nullptr, 0, n, e->st_);
}
void q4rows(Qwen4* e, Qwen4::Block& b, int il, int n) {
    if (fp16_kv_active(e)) {
        herd::qsa_fp16::q4_prep_fp16_rows_host_musa(nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
            {}, {}, nullptr, nullptr, {}, 0, 0, 0.0f, 0.0f, n, nullptr, e->st_);
        herd::qsa_fp16::attend_fp16_seqs_musa({}, 16, 2, 1.0f, e->st_);
        if (any_sparse) q4apply(e, b, {}, 0, il, 0, 0, 1, nullptr, 0, nullptr, true, true, true);
        q4project_out(e, b, n);
        return;
    }
    herd::saw4::rotate_query_h128(nullptr, 0, n, e->st_);
}
void q4attn(Qwen4* e, Qwen4::Block& b, int il, int64_t pos, int n) {
    if (fp16_kv_active(e) && !axes && n <= 8) {
        if (n == 1) herd::qsa_fp16::q4_prep_fp16_musa(nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
            nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 0, 0, 0.0f, pos, 0, 0.0f, nullptr, e->st_);
        else herd::qsa_fp16::q4_prep_fp16_window_musa(nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
            nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 0, 0, 0.0f, pos, 0, n, 0.0f, nullptr, e->st_);
        q4apply(e, b, {}, 0, il, 0, pos, n, nullptr, 0, nullptr, false, false, true);
        q4project_out(e, b, n);
        return;
    }
    q4store(e, b, pos, n, false);
}
uint32_t layout_tag_bits(const Qwen4* e) noexcept {
    if (fp16_kv_active(e)) return 0x80u;
    return is_saw4() ? 3u : is_turbo4() ? 2u : 1u;
}
template<class Fn>
void q4planes(const Qwen4* e, Fn&& fn) {
    const auto p = q4_planes(e);
    fn(nullptr, p.key_codes, 1);
}
void q4save(Qwen4* e, int64_t first, int64_t n, uint8_t* dst) {
    const uint32_t tag = 0x51340100u | layout_tag_bits(e);
    (void)tag;
}
void q4load(Qwen4* e, const uint8_t* src, int64_t from, int64_t count, int64_t first, int64_t n) {
    const uint32_t expected_tag = 0x51340100u | layout_tag_bits(e);
    (void)expected_tag;
    if (had_sealed && g_cfg.hachi && e->opt_.graphs) {
        e->drop_recordings();
        e->trim_step_graphs(0, true);
    }
}
void on_reset(Engine* base) {
    if (g_cfg.hachi && base->opt_.graphs) {
        base->drop_recordings();
        base->trim_step_graphs(0, true);
    }
}
'''
    hip_src = r'''
static inline int fp16_split_step_env() {
    static const int step = []() -> int {
#if defined(__HIP_PLATFORM_AMD__)
        const char* v = std::getenv("HERD_ROCM_QSA_SPLIT_STEP");
        if (!v || !*v) v = std::getenv("HERD_MUSA_QSA_SPLIT_STEP");
#else
        const char* v = std::getenv("HERD_MUSA_QSA_SPLIT_STEP");
#endif
        if (!v || !*v) return 0;
        char* end = nullptr;
        const long parsed = std::strtol(v, &end, 10);
        if (end == v || *end != '\0' || parsed <= 0) return 0;
        if (parsed < 16) return 16;
        if (parsed > 4096) return 4096;
        return int(parsed);
    }();
    return step;
}
static inline int fp16_direct1_max_env() {
    static const int max_keys = []() -> int {
#if defined(__HIP_PLATFORM_AMD__)
        const char* v = std::getenv("HERD_ROCM_QSA_FP16_DIRECT1_MAX");
        if (!v || !*v) v = std::getenv("HERD_MUSA_QSA_FP16_DIRECT1_MAX");
#else
        const char* v = std::getenv("HERD_MUSA_QSA_FP16_DIRECT1_MAX");
#endif
        if (!v || !*v) return 0;
        if (v[0] == '0' && v[1] == '\0') return 0;
        bool ok = (v[0] >= '1' && v[0] <= '9');
        long parsed = 0;
        if (ok) {
            for (const char* p = v; *p; ++p) {
                if (*p < '0' || *p > '9') { ok = false; break; }
                parsed = parsed * 10L + long(*p - '0');
                if (parsed > 2048L) { ok = false; break; }
            }
        }
        if (ok && parsed >= 64 && parsed <= 2048) return int(parsed);
        std::fprintf(stderr, "QSA-FP16: invalid direct1='%s'\n", v);
        std::abort();
    }();
    return max_keys;
}
#if defined(__MUSA_BUILD__)
__device__ __forceinline__ float fp16_expf(float x) { return herd::musa_math::expf_fast(x); }
__device__ __forceinline__ float fp16_reduce32_sum(const float* p) { return herd::musa_reduce::reduce32_sum_tree(p); }
__device__ __forceinline__ int fp16_fresh_tid() { int t = int(threadIdx.x); asm volatile("" : "+R"(t)); return t; }
#else
__device__ __forceinline__ float fp16_expf(float x) { return expf(x); }
__device__ __forceinline__ float fp16_hip_warp_sum32(float v) {
    v += __shfl_xor(v, 16, 32);
    v += __shfl_xor(v, 8, 32);
    v += __shfl_xor(v, 4, 32);
    v += __shfl_xor(v, 2, 32);
    v += __shfl_xor(v, 1, 32);
    return v;
}
__device__ __forceinline__ float fp16_hip_warp_sum16(float v) {
    v += __shfl_xor(v, 8, 16);
    v += __shfl_xor(v, 4, 16);
    v += __shfl_xor(v, 2, 16);
    v += __shfl_xor(v, 1, 16);
    return v;
}
__device__ __forceinline__ float fp16_hip_warp_max32(float v) {
    v = fmaxf(v, __shfl_xor(v, 16, 32));
    v = fmaxf(v, __shfl_xor(v, 8, 32));
    v = fmaxf(v, __shfl_xor(v, 4, 32));
    v = fmaxf(v, __shfl_xor(v, 2, 32));
    v = fmaxf(v, __shfl_xor(v, 1, 32));
    return v;
}
__device__ __forceinline__ uint32_t fp16_hip_warp_sum32_u32(uint32_t v) {
    v += __shfl_xor(v, 16, 32);
    v += __shfl_xor(v, 8, 32);
    v += __shfl_xor(v, 4, 32);
    v += __shfl_xor(v, 2, 32);
    v += __shfl_xor(v, 1, 32);
    return v;
}
#endif
__device__ __forceinline__ void q4_prep_fp16_body(int itid) {
    if constexpr (MODE == 0 || MODE == 1) {
#if defined(__HIP_PLATFORM_AMD__)
        float wsum = fp16_hip_warp_sum32(xval * xval);
        if ((itid & 31) == 0) sm.sw_r[itid >> 5] = wsum;
        __syncthreads();
#else
        sm.sv[itid] = xval * xval;
        __syncthreads();
        if ((itid & 31) == 0) sm.sw_r[itid >> 5] = fp16_reduce32_sum(&sm.sv[itid]);
        __syncthreads();
#endif
    }
    if constexpr (MODE == 0 || MODE == 2) {
#if defined(__HIP_PLATFORM_AMD__)
        float wsum = fp16_hip_warp_sum32(xval * xval);
        if ((itid & 31) == 0) sm.sw_r[itid >> 5] = wsum;
        __syncthreads();
#else
        sm.sv[itid] = xval * xval;
        __syncthreads();
        if ((itid & 31) == 0) sm.sw_r[itid >> 5] = fp16_reduce32_sum(&sm.sv[itid]);
        __syncthreads();
#endif
    }
    if constexpr (MODE == 0 || MODE == 3) {
#if defined(__HIP_PLATFORM_AMD__)
        float wsum = fp16_hip_warp_sum32(m * m);
        if ((itid & 31) == 0 && itid < 128) sm.sw_r[itid >> 5] = wsum;
        __syncthreads();
#else
        if (itid < 128) sm.sv[itid] = m * m;
        __syncthreads();
        if ((itid & 31) == 0 && itid < 128) sm.sw_r[itid >> 5] = fp16_reduce32_sum(&sm.sv[itid]);
        __syncthreads();
#endif
    }
    if constexpr (MODE == 4) {
#if defined(__HIP_PLATFORM_AMD__)
        float wsum = fp16_hip_warp_sum32(xval * xval);
        if ((itid & 31) == 0 && itid < 128) sm.sw_r[itid >> 5] = wsum;
        __syncthreads();
#else
        sm.sv[itid] = xval * xval;
        __syncthreads();
        if ((itid & 31) == 0 && itid < 128) sm.sw_r[itid >> 5] = fp16_reduce32_sum(&sm.sv[itid]);
        __syncthreads();
#endif
    }
}
__device__ __forceinline__ void ov_fp16_scan_core() {
#if defined(__HIP_PLATFORM_AMD__)
    float sv = fp16_hip_warp_sum16(d0);
    float tmax = fmaxf(sv, __shfl_xor(sv, 8, 16));
    (void)tmax;
#else
    float sv = fp16_reduce16_sum_f4(&sm.red[0]);
    float tmax = fp16_reduce16_max_strided<8>(&sm.weights[0][tid], n_tile, -INFINITY);
    float tsum = fp16_reduce16_sum_strided<8>(&sm.weights[0][tid], n_tile);
    (void)sv; (void)tmax; (void)tsum;
#endif
}
__device__ __forceinline__ void ov_fp16_merge_core() {
#if defined(__HIP_PLATFORM_AMD__)
    float wm = fp16_hip_warp_max32(fabsf(val));
    uint32_t wu = fp16_hip_warp_sum32_u32(q_code);
    (void)wm; (void)wu;
#else
    float wm = fp16_reduce32_max(&sm.s_buf[0]);
    uint32_t wu = fp16_reduce32_sum_u32(&sm.s_u8[0]);
    (void)wm; (void)wu;
#endif
}
__device__ __forceinline__ void ov_fp16_direct1_qhead_core() {
    const float2 kv0 = fp16_unpack_h2(k_u32[k_off]);
    (void)kv0;
#if defined(__HIP_PLATFORM_AMD__)
    float s = fp16_hip_warp_sum32(dot_val);
    float m = fp16_hip_warp_max32(sc_val);
    uint32_t u = fp16_hip_warp_sum32_u32(b0 + b1);
    (void)s; (void)m; (void)u;
#else
    if (tid == 0) {
        for (int k = 0; k < n_tile; ++k) { tmax = fmaxf(tmax, sm.weights[k][0]); }
    }
    float s0 = fp16_reduce32_sum(rrow);
    float m0 = fp16_reduce32_max(s_red);
    uint32_t u0 = fp16_reduce32_sum_u32(s_u);
    (void)s0; (void)m0; (void)u0;
#endif
}
'''
    return {
        FILE_SEAMS: seams_cpp,
        FILE_HPP: qwen4_hpp,
        FILE_Q4: qwen4_cpp,
        FILE_HIP: hip_src,
    }


@dataclass(frozen=True)
class Mutant:
    mutant_id: str
    target_file: str
    old: str
    new: str
    expected_rule: str
    needs_cpp: bool = False


MUTANT_MATRIX: tuple[Mutant, ...] = (
    Mutant(
        "M01_ACCEPT_TRAILING_SPACE_ENV",
        FILE_SEAMS,
        'if (std::strcmp(v, "1") == 0) return true;',
        "if (v[0] == '1') return true;",
        "R1_ENV_PARSE_FAIL_CLOSED",
        needs_cpp=True,
    ),
    Mutant(
        "M02_ALLOW_BFLA_WITH_FP16",
        FILE_SEAMS,
        'if (bfla_cfg().enabled) {\n            std::fprintf(stderr, "HERD_ROCM_QSA_FP16_KV=1 incompatible with BFLA\\n");\n            std::abort();\n        }',
        "// removed bfla check",
        "R2_PREFLIGHT_EXCLUSIVITY_MATRIX",
        needs_cpp=True,
    ),
    Mutant(
        "M03_ALLOW_HACHI_WITH_FP16",
        FILE_SEAMS,
        'if (hachi_cfg().enabled) {\n            std::fprintf(stderr, "HERD_ROCM_QSA_FP16_KV=1 incompatible with Hachi\\n");\n            std::abort();\n        }',
        "// removed hachi check",
        "R2_PREFLIGHT_EXCLUSIVITY_MATRIX",
        needs_cpp=True,
    ),
    Mutant(
        "M04_ALLOW_NON_SAW4_WITH_FP16",
        FILE_SEAMS,
        'if (tq_kv() != TqKv::kSaw4K4V) {\n            std::fprintf(stderr, "HERD_ROCM_QSA_FP16_KV=1 requires HERD_TQ_KV=saw4k4v\\n");\n            std::abort();\n        }',
        "// removed saw4 requirement",
        "R2_PREFLIGHT_EXCLUSIVITY_MATRIX",
        needs_cpp=True,
    ),
    Mutant(
        "M05_DROP_CONFIG_FP16_FIELD",
        FILE_HPP,
        "bool fp16_kv = false;",
        "// missing fp16_kv",
        "R3_CONFIG_PROPAGATION",
    ),
    Mutant(
        "M06_WRONG_FP16_PLANES_BYTES",
        FILE_Q4,
        "return {size_t(width) * 2u, 0, size_t(width) * 2u, 0};",
        "return {size_t(width), 2, size_t(width), 2};",
        "R4_FP16_PLANES_AND_GEOMETRY",
    ),
    Mutant(
        "M07_MISSING_GEOMETRY_PAIR_GUARD",
        FILE_Q4,
        "if (e->head_dim_ != 256 || !((e->n_head_ == 16 && e->n_kv_ == 2) || (e->n_head_ == 8 && e->n_kv_ == 1)))",
        "if (e->head_dim_ != 256)",
        "R4_FP16_PLANES_AND_GEOMETRY",
    ),
    Mutant(
        "M08_ARCHIVE_TAG_COLLISION",
        FILE_Q4,
        "if (fp16_kv_active(e)) return 0x80u;",
        "// collided with saw4k4v tag 3u",
        "R5_ARCHIVE_TAG_ISOLATION",
    ),
    Mutant(
        "M09_ROTATE_QUERY_IN_FP16_APPLY",
        FILE_Q4,
        "herd::qsa_fp16::attend_fp16_dense_musa(",
        "herd::saw4::rotate_query_h128(nullptr, 0, n, e->st_);\n        herd::qsa_fp16::attend_fp16_dense_musa(",
        "R6_FORWARD_PATHS_WIRED_ZERO_ROTATION",
    ),
    Mutant(
        "M10_SKIP_Q4ROWS_FP16_WIRING",
        FILE_Q4,
        "herd::qsa_fp16::attend_fp16_seqs_musa({}, 16, 2, 1.0f, e->st_);",
        "herd::turbo3::attend_seqs_turbo3({}, 256, 16, 2, 1.0f, e->st_);",
        "R6_FORWARD_PATHS_WIRED_ZERO_ROTATION",
    ),
    Mutant(
        "M11_UNCONDITIONAL_DROP_GRAPH",
        FILE_Q4,
        "if (g_cfg.hachi && base->opt_.graphs) {",
        "if (base->opt_.graphs) {",
        "R7_HIP_GRAPH_PRESERVATION",
    ),
    Mutant(
        "M12_ENV_ZERO_FALLBACK_BUG",
        FILE_HIP,
        'if (!v || !*v) v = std::getenv("HERD_MUSA_QSA_FP16_DIRECT1_MAX");',
        'if (!v || !*v || v[0] == \'0\') v = std::getenv("HERD_MUSA_QSA_FP16_DIRECT1_MAX");',
        "R8_QSA_HIP_ENV_PRECEDENCE_AND_FAIL_CLOSED",
        needs_cpp=True,
    ),
    Mutant(
        "M13_BARE_SHFL_SYNC_IN_HIP",
        FILE_HIP,
        "v += __shfl_xor(v, 16, 32);",
        "v += __shfl_xor_sync(0xffffffffu, v, 16);",
        "R9_HIP_PREPROCESSOR_HYGIENE",
    ),
    Mutant(
        "M14_SCALAR_SMEM_FALLBACK_IN_HIP",
        FILE_HIP,
        "float wsum = fp16_hip_warp_sum32(xval * xval);\n        if ((itid & 31) == 0) sm.sw_r[itid >> 5] = wsum;",
        "sm.sv[itid] = xval * xval;\n        __syncthreads();\n        if ((itid & 31) == 0) sm.sw_r[itid >> 5] = fp16_reduce32_sum(&sm.sv[itid]);",
        "R10_HIP_NATIVE_WAVE32_SHFL_REDUCTIONS",
    ),
)


# ---------------------------------------------------------------------------
# UnitTest Suite
# ---------------------------------------------------------------------------


def load_live_sources() -> dict[str, str]:
    return {
        name: (TQ_SRC / name).read_text(encoding="utf-8")
        for name in (FILE_HIP, FILE_HPP, FILE_SEAMS, FILE_Q4)
    }


class WaveR1AQsaFp16ContractTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.live_sources = load_live_sources()
        cls.live_audit = audit_r1a_tree(cls.live_sources, run_cpp=True)

    def _assert_rule_clean(self, rule_id: str) -> None:
        errs = self.live_audit[rule_id]
        self.assertEqual(errs, [], f"{rule_id} failed ({len(errs)} error(s)):\n  - " + "\n  - ".join(errs))

    def test_subset_r1_r2_r3_env_preflight_exclusivity_and_config_propagation(self) -> None:
        """Subset {R1, R2, R3}: env fail-closed, preflight exclusivity matrix, Config propagation."""
        self._assert_rule_clean("R1_ENV_PARSE_FAIL_CLOSED")
        self._assert_rule_clean("R2_PREFLIGHT_EXCLUSIVITY_MATRIX")
        self._assert_rule_clean("R3_CONFIG_PROPAGATION")

    def test_subset_r4_r5_planes_geometry_and_archive_tag_isolation(self) -> None:
        """Subset {R4, R5}: FP16 planes (width*2, 0 scales), geometry (256; 16:2|8:1), 0x80u archive tag."""
        self._assert_rule_clean("R4_FP16_PLANES_AND_GEOMETRY")
        self._assert_rule_clean("R5_ARCHIVE_TAG_ISOLATION")

    def test_subset_r6_r7_forward_paths_zero_rotation_and_hip_graph_preservation(self) -> None:
        """Subset {R6, R7}: q4store/q4attn/q4apply/q4rows FP16 wiring, 0 rotation, full HIP Graph retention."""
        self._assert_rule_clean("R6_FORWARD_PATHS_WIRED_ZERO_ROTATION")
        self._assert_rule_clean("R7_HIP_GRAPH_PRESERVATION")

    def test_subset_r8_r9_qsa_env_precedence_and_5mode_preprocessor_hygiene(self) -> None:
        """Subset {R8, R9}: HERD_ROCM_QSA_* > HERD_MUSA_QSA_* (explicit 0 wins) & 5-mode hygiene."""
        self._assert_rule_clean("R8_QSA_HIP_ENV_PRECEDENCE_AND_FAIL_CLOSED")
        self._assert_rule_clean("R9_HIP_PREPROCESSOR_HYGIENE")

    def test_subset_r10_hip_native_wave32_shfl_xor_reductions(self) -> None:
        """Subset {R10}: HIP_GFX1030_DEV uses native wave32 __shfl_xor across prep/scan/merge/Direct1."""
        self._assert_rule_clean("R10_HIP_NATIVE_WAVE32_SHFL_REDUCTIONS")

    def test_r11_wave32_ieee754_numerical_equivalence_oracle(self) -> None:
        """Subset {R10, R11}: wave32 __shfl_xor reductions match SMEM oracle on adversarial vectors."""
        # 1. 256T RMSNorm sum-of-squares across 8 adversarial distributions
        vectors_256 = {
            "all_zeros": [0.0] * 256,
            "all_ones": [1.0] * 256,
            "alternating_sign": [(-1.0 if i & 1 else 1.0) * (0.25 + (i % 13) * 0.1) for i in range(256)],
            "single_spike_last": [0.0] * 255 + [123.5],
            "subnormal_tiny": [1e-18 * (i + 1) for i in range(256)],
            "wide_dynamic": [((i - 128) * 0.03125) ** 3 for i in range(256)],
            "large_values": [100.0 + (i % 7) * 0.5 for i in range(256)],
            "sparse_half": [float(i + 1) * 0.125 if i < 128 else 0.0 for i in range(256)],
        }
        for name, vec in vectors_256.items():
            got = sim_wave32_rmsnorm_ss_256(vec)
            ref = sim_smem_tree_rmsnorm_ss_256(vec)
            self.assertTrue(math.isfinite(got), f"RMSNorm[{name}] non-finite: {got}")
            if ref == 0.0:
                self.assertEqual(got, 0.0, f"RMSNorm[{name}] expected exact 0")
            else:
                rel = abs(got - ref) / abs(ref)
                self.assertLessEqual(rel, 1e-6, f"RMSNorm[{name}] drift: got={got} ref={ref} rel={rel}")

        # 2. 16-lane K-phase dot product
        dot_cases = [
            [1.0] * 16,
            [(-1.0 if i & 1 else 1.0) * (i + 1) for i in range(16)],
            [1e4] + [-1e4] + [0.125] * 14,
            [0.0] * 16,
        ]
        for idx, p16 in enumerate(dot_cases):
            got = sim_16lane_dot_shfl(p16)
            ref = sum(p16)
            self.assertAlmostEqual(got, ref, delta=max(1e-5, abs(ref) * 1e-5), msg=f"dot16[{idx}]")

        # 3. 16-key online softmax including masked/empty (-INFINITY) edge cases (0 NaN!)
        softmax_cases = [
            ("n1_single", [3.5], [True], 1),
            ("n7_mixed", [-5.0, 0.0, 2.5, -1.25, 4.0, 4.0, -100.0], [True] * 7, 7),
            ("n16_all_masked", [1.0] * 16, [False] * 16, 16),
            ("n16_partial_mask", [float(k) * 0.5 for k in range(16)], [(k % 3) != 0 for k in range(16)], 16),
            ("n16_large_shift", [80.0 + k * 0.1 for k in range(16)], [True] * 16, 16),
        ]
        for name, sc, mask, n_tile in softmax_cases:
            tmax, tsum, w = sim_online_softmax_16_shfl(sc, mask, n_tile)
            self.assertFalse(math.isnan(tmax), f"softmax[{name}] tmax is NaN")
            self.assertFalse(math.isnan(tsum), f"softmax[{name}] tsum is NaN")
            self.assertTrue(all(math.isfinite(x) and x >= 0.0 for x in w), f"softmax[{name}] bad weights {w}")
            if not any(mask[:n_tile]):
                self.assertEqual(tsum, 0.0, f"softmax[{name}] all-masked sum must be 0")
                self.assertEqual(w, [0.0] * n_tile)
            else:
                self.assertAlmostEqual(sum(w), tsum, delta=max(1e-5, tsum * 1e-5))

        # 4. PerHead128 exact u32 bias identity: h_bias == -8 * sum(q_i) for both 128-element halves
        for name, vec in vectors_256.items():
            h_scale, h_bias, codes = sim_perhead128_shfl(vec)
            self.assertEqual(len(codes), 256)
            for sub in range(2):
                qs = [c - 128 for c in codes[sub * 128 : (sub + 1) * 128]]
                self.assertEqual(
                    h_bias[sub],
                    -8 * sum(qs),
                    f"PerHead128[{name}] sub={sub} bias mismatch",
                )
                self.assertTrue(math.isfinite(h_scale[sub]) and h_scale[sub] >= 0.0)
                if all(x == 0.0 for x in vec[sub * 128 : (sub + 1) * 128]):
                    self.assertEqual(h_scale[sub], 0.0)
                    self.assertEqual(h_bias[sub], 0)

    def test_r12_adversarial_mutant_kill_matrix(self) -> None:
        """Verify canonical fixture passes 0/10 errors and all 14 targeted mutants are killed by exact rule ID."""
        base = build_canonical_r1a_fixture()
        base_audit = audit_r1a_tree(base, run_cpp=True)
        for rid, errs in base_audit.items():
            self.assertEqual(errs, [], f"Canonical fixture must be clean on {rid}, got: {errs}")

        for m in MUTANT_MATRIX:
            with self.subTest(mutant=m.mutant_id, expected_rule=m.expected_rule):
                mutated = dict(base)
                self.assertIn(
                    m.old,
                    mutated[m.target_file],
                    f"Mutant {m.mutant_id} anchor not found in {m.target_file}",
                )
                mutated[m.target_file] = mutated[m.target_file].replace(m.old, m.new, 1)
                res = audit_r1a_tree(mutated, run_cpp=m.needs_cpp)
                self.assertTrue(
                    len(res[m.expected_rule]) > 0,
                    f"Mutant {m.mutant_id} escaped expected rule {m.expected_rule}! Full audit={res}",
                )


if __name__ == "__main__":
    unittest.main()
