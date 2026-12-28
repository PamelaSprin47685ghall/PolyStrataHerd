#!/usr/bin/env python3
"""
Adversarial TDD contract suite for Wave R2-B:
  ROCm gfx1030 full U4/U3/U8/GR_ASYM repack & fusion wiring in
  features/grouped-moe/src/seams.cpp.

Ordered Requirements (N=12):
  R1  HERD_ROCM_IMMA_REPACK strict fail-closed env parser (14-row CCT, compiled & executed via g++ -std=c++20)
  R2  HERD_MODULE(grouped_moe, ...) binds non-null preflight() validating HERD_ROCM_IMMA_REPACK before any seam install
  R3  STRATA_USE_HIP env precedence: HERD_ROCM_U3_EXPERTS > HERD_MUSA_U3_EXPERTS and
      HERD_ROCM_U4_RESERVE_MIB > HERD_MUSA_U4_RESERVE_MIB (explicit ROCm value wins, never silently falls through)
  R4  Zero-regression default-OFF gate under STRATA_USE_HIP (unset/"0" passes through original_* with 0 repack/registry)
  R5  No duplicate musa-fp32 / musa-fp32-pair registration under STRATA_USE_HIP (already owns grouped-moe.fp32/fp32-pair)
  R6  Exact 13 core Qwen4 repack/fusion hooks registered under STRATA_USE_HIP
  R7  qwen4.cu symbols (q4_mul_sigmoid_q8_1, q4_mtp_eh_concat, q4_moe_combine_gr_write) MUST use Pad::compiler under HIP
  R8  Zero MUSA-only 2xS80 leakage in HIP modes, narrowed to *undeclared* symbols:
      hard seams (musa_engine_open/load, ...) anywhere, plus gm::<forbidden-family>
      calls absent from HIP-expanded headers. Dual-platform headers ported in
      Wave R20-PP2 (musa_sym_pp.hpp, musa_bgen_profile.hpp) are legitimate;
      TU-local definitions and local variable names are not cross-TU leakage
  R9  ROCm Engine::~Engine() teardown cleans g_draft_slots, all 4 registries + 2 scratches, chains original, NEVER nulls e->st_
  R10 MUSA_CXX_HOST 0-regression (2xS80 hooks/headers intact) & CUDA_CXX_HOST 0-pollution & 4-mode #if balance
  R11 Cross-TU gm::* symbol closure in HIP_CXX_HOST (every gm::fn(...) called in seams.cpp declared in module headers)
  R12 Adversarial 15-mutant kill matrix with 0 false positives on canonical golden fixture

Runnable command:
  PYTHONDONTWRITEBYTECODE=1 python3 -B \
    /home/kunweiz/PolyStrataHerd-rocm/features/grouped-moe/tests/rocm_wave_r2b_seams_repack_test.py -v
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
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple

REPO_ROOT = Path(__file__).resolve().parents[3]
GM_SRC = REPO_ROOT / "features" / "grouped-moe" / "src"
SEAMS_CPP = GM_SRC / "seams.cpp"

COMPILE_MODES: Dict[str, Dict[str, int]] = {
    "HIP_CXX_HOST": {"STRATA_USE_HIP": 1, "__HIP_PLATFORM_AMD__": 1},
    "HIP_MINIMAL": {"STRATA_USE_HIP": 1},
    "MUSA_CXX_HOST": {"__MUSA_BUILD__": 1, "STRATA_ENABLE_MUSA": 1},
    "CUDA_CXX_HOST": {"STRATA_USE_CUDA": 1},
}

CORE_13_QWEN4_SYMBOLS: Tuple[Tuple[str, str], ...] = (
    ("q4_gr_finish", "_ZN6strata4poly5Qwen49gr_finishERKNS1_9GrWeightsEbPfPvS5_i"),
    ("q4_gr_read", "_ZN6strata4poly5Qwen47gr_readERKNS1_9GrWeightsEPKfPfPvS7_i"),
    ("q4_gr_read_after_write", "_ZN6strata4poly5Qwen419gr_read_after_writeERKNS1_9GrWeightsEPfPKfS7_S5_PvS5_i"),
    ("q4_mul_sigmoid_q8_1", "_ZN6strata4poly19q4_mul_sigmoid_q8_1EPKfS2_PviiiS3_"),
    ("q4_mtp_eh_concat", "_ZN6strata4poly16q4_mtp_eh_concatEPKfS2_S2_S2_PfiiifPv"),
    ("q4_moe_combine_gr_write", "_ZN6strata4poly23q4_moe_combine_gr_writeEPfPKfS3_S3_S3_S3_PKiS3_S1_liiiiPv"),
    ("q4_lin_mixed", "_ZN6strata4poly5Qwen49lin_mixedEPKPKNS0_3DevEPKPfii"),
    ("q4_moe_sum_later", "_ZNK6strata4poly5Qwen413moe_sum_laterEi"),
    ("upload_as", "_ZN6strata4poly6Engine9upload_asEPKNS_10TensorInfoERKNSt7__cxx1112basic_stringIcSt11char_traitsIcESaIcEEEllNS1_4WantEPFffE"),
    ("fill_expert_cache", "_ZN6strata4poly6Engine17fill_expert_cacheEv"),
    ("moe_host", "_ZN6strata4poly6Engine3moeERNS0_5LayerEiiPKSt8functionIFvvEE"),
    ("moe_router", "_ZN6strata4poly6Engine10moe_routerERKNS0_5LayerEi"),
    ("engine_destroy", "_ZN6strata4poly6EngineD2Ev"),
)

QWEN4_CU_3_SYMBOLS: Tuple[Tuple[str, str], ...] = (
    ("q4_mul_sigmoid_q8_1", "_ZN6strata4poly19q4_mul_sigmoid_q8_1EPKfS2_PviiiS3_"),
    ("q4_mtp_eh_concat", "_ZN6strata4poly16q4_mtp_eh_concatEPKfS2_S2_S2_PfiiifPv"),
    ("q4_moe_combine_gr_write", "_ZN6strata4poly23q4_moe_combine_gr_writeEPfPKfS3_S3_S3_S3_PKiS3_S1_liiiiPv"),
)

DUPLICATE_FP32_SYMBOLS: Tuple[str, ...] = (
    "_ZN6strata4poly8gemv_f32EPKfS2_PfiiiiPv",
    "_ZN6strata4poly9gemv_pairEiPKvS2_PKfPfS5_iiiiPv",
)

FORBIDDEN_HIP_HEADERS: Tuple[str, ...] = (
    "musa_tp2.hpp",
)

# Dual-platform headers ported to ROCm in Wave R20-PP2: musa_sym_pp.hpp is
# guarded by `#if defined(__MUSA_BUILD__) || defined(STRATA_USE_HIP) ||
# defined(__HIP_PLATFORM_AMD__)` with inline stubs in the #else branch, and
# musa_bgen_profile.hpp (platform-neutral, herd::grouped_moe::bgen_prof) is
# included under the same dual-platform guard in seams.cpp. HIP TUs
# legitimately include both, so R8's include ban exempts them, and
# musa_sym_pp.hpp's active-branch declarations join the HIP declaration set.
# MUSA mode is unchanged. (Mirrors rocm_wave_r3a_sym_tp2_test.py.)
DUAL_PLATFORM_HEADERS: Tuple[str, ...] = (
    "musa_sym_pp.hpp",
    "musa_bgen_profile.hpp",
)

# Headers whose declarations never contribute gm::-qualified symbols to the
# R11 closure set: musa_tp2.hpp (MUSA-only) and musa_bgen_profile.hpp
# (bgen_prof namespace, never called as gm::). Excluded from declaration
# collection in every mode, exactly as before this fix.
DECL_EXCLUDED_HEADERS: Tuple[str, ...] = (
    "musa_tp2.hpp",
    "musa_bgen_profile.hpp",
)

# MUSA-only seams with no dual-platform declaration/stub: any occurrence in
# HIP-expanded seams.cpp is leakage regardless of gm:: qualification.
HARD_MUSA_ONLY_TOKEN_RE = re.compile(
    r"\b("
    r"musa_engine_open|"
    r"musa_engine_load|"
    r"musa_gemv_f32_seam|"
    r"musa_gemv_pair_seam|"
    r"herd_musa_pre_engine_destroy"
    r")\b"
)

FORBIDDEN_HIP_TOKEN_RE = re.compile(
    r"\b("
    r"tp2_(?!eng\b|eng_mc\b|dev\b|on\b)[A-Za-z0-9_]+|"
    r"sym_ep2_[A-Za-z0-9_]+|"
    r"sym_pp_[A-Za-z0-9_]+|"
    r"musa_engine_open|"
    r"musa_engine_load|"
    r"musa_sym_pp_(?!bgen_step\b)[A-Za-z0-9_]+|"
    r"musa_q4_draft_[A-Za-z0-9_]+|"
    r"musa_gemv_f32_seam|"
    r"musa_gemv_pair_seam|"
    r"herd_musa_pre_engine_destroy"
    r")\b"
)

MUSA_PRESERVED_TOKENS: Tuple[str, ...] = (
    "musa_sym_pp.hpp",
    "musa_sym_tp2.hpp",
    "musa_tp2.hpp",
    "musa_bgen_profile.hpp",
    "musa_sym_pp_step3",
    "musa_sym_pp_step4",
    "musa_engine_open",
    "musa_engine_load",
    "musa_generate_serve",
    "musa_gemv_f32_seam",
    "musa_gemv_pair_seam",
    "herd_musa_pre_engine_destroy",
)

REQUIRED_DESTROY_CALLS: Tuple[str, ...] = (
    "g_draft_slots",
    "imma_clear_u8_range",
    "imma_clear_u4_dense_range",
    "imma_clear_decode_scratch_range",
    "imma_clear_u4_experts",
    "imma_release_u4_scratch",
    "imma_release_repack_scratch",
    "original_musa_engine_destroy",
)


# ---------------------------------------------------------------------------
# Strict length-preserving C/C++ comment & string stripper + preprocessor
# ---------------------------------------------------------------------------

def strip_comments_and_strings_preserve_len(src: str, keep_strings: bool = False) -> str:
    """Replace C/C++ comments (and optionally string/char literals) with spaces,
    preserving exact 1:1 character length and newline positions."""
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
    assert len(res) == n, f"length drift in stripper: {len(res)} != {n}"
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

    def repl_defined_paren(m: re.Match[str]) -> str:
        return "1" if m.group(1) in macros else "0"

    def repl_defined_bare(m: re.Match[str]) -> str:
        return "1" if m.group(1) in macros else "0"

    s = re.sub(r"\bdefined\s*\(\s*([A-Za-z_][A-Za-z0-9_]*)\s*\)", repl_defined_paren, s)
    s = re.sub(r"\bdefined\s+([A-Za-z_][A-Za-z0-9_]*)", repl_defined_bare, s)
    # Strip integer literal suffixes (1u, 0LL)
    s = re.sub(r"\b(\d+)[uUlL]+\b", r"\1", s)

    def repl_ident(m: re.Match[str]) -> str:
        name = m.group(0)
        if name in ("and", "or", "not"):
            return name
        return str(macros.get(name, 0))

    s = re.sub(r"\b[A-Za-z_][A-Za-z0-9_]*\b", repl_ident, s)
    s = s.replace("&&", " and ").replace("||", " or ")
    s = re.sub(r"!(?!=)", " not ", s)
    try:
        return bool(eval(s, {"__builtins__": {}}, {}))
    except Exception:
        return False


def preprocess_cpp(src: str, initial_macros: Dict[str, int]) -> Tuple[str, List[str]]:
    """Evaluate C/C++ #if/#ifdef/#ifndef/#elif/#else/#endif + simple object #define/#undef.
    Preserves line numbering (inactive lines become empty lines).
    Returns (expanded_source, balance_errors)."""
    macros = dict(initial_macros)
    lines = src.splitlines()
    # Join backslash-continued directive lines while keeping line count aligned
    stack: List[List[bool]] = []  # [parent_active, cur_active, any_taken]
    out: List[str] = []
    errors: List[str] = []

    i = 0
    n = len(lines)
    while i < n:
        raw = lines[i]
        stripped = raw.lstrip()
        if stripped.startswith("#"):
            # Gather logical directive if line ends with backslash
            directive = stripped
            consumed = 1
            while directive.endswith("\\") and i + consumed < n:
                directive = directive[:-1] + " " + lines[i + consumed].strip()
                consumed += 1
            m = re.match(r"#\s*([a-z]+)\b(.*)$", directive)
            kw = m.group(1) if m else ""
            rest = m.group(2).strip() if m else ""
            parent_active = all(frame[1] for frame in stack)

            if kw in ("if", "ifdef", "ifndef"):
                if kw == "ifdef":
                    ident = _strip_line_comment(rest).split()[0] if _strip_line_comment(rest) else ""
                    cond = ident in macros
                elif kw == "ifndef":
                    ident = _strip_line_comment(rest).split()[0] if _strip_line_comment(rest) else ""
                    cond = ident not in macros
                else:
                    cond = _eval_pp_expr(rest, macros) if parent_active else False
                cur = parent_active and cond
                stack.append([parent_active, cur, cur])
                out.extend("" for _ in range(consumed))
            elif kw == "elif":
                if not stack:
                    errors.append(f"L{i+1}: stray #elif")
                else:
                    p_act, _, taken = stack[-1]
                    cond = _eval_pp_expr(rest, macros) if (p_act and not taken) else False
                    cur = p_act and (not taken) and cond
                    stack[-1] = [p_act, cur, taken or cur]
                out.extend("" for _ in range(consumed))
            elif kw == "else":
                if not stack:
                    errors.append(f"L{i+1}: stray #else")
                else:
                    p_act, _, taken = stack[-1]
                    cur = p_act and (not taken)
                    stack[-1] = [p_act, cur, True]
                out.extend("" for _ in range(consumed))
            elif kw == "endif":
                if not stack:
                    errors.append(f"L{i+1}: stray #endif")
                else:
                    stack.pop()
                out.extend("" for _ in range(consumed))
            elif kw == "define":
                if parent_active:
                    dm = re.match(r"([A-Za-z_][A-Za-z0-9_]*)(?:\s+(.*))?$", _strip_line_comment(rest))
                    if dm and not re.match(r"[A-Za-z_][A-Za-z0-9_]*\(", rest):
                        val_s = (dm.group(2) or "1").strip()
                        if re.fullmatch(r"\d+", val_s):
                            macros[dm.group(1)] = int(val_s)
                        else:
                            macros[dm.group(1)] = 1
                out.extend(lines[i : i + consumed] if parent_active else ["" for _ in range(consumed)])
            elif kw == "undef":
                if parent_active:
                    um = re.match(r"([A-Za-z_][A-Za-z0-9_]*)", _strip_line_comment(rest))
                    if um:
                        macros.pop(um.group(1), None)
                out.extend(lines[i : i + consumed] if parent_active else ["" for _ in range(consumed)])
            else:
                # #include, #pragma, etc.: keep if active
                out.extend(lines[i : i + consumed] if parent_active else ["" for _ in range(consumed)])
            i += consumed
            continue

        if all(frame[1] for frame in stack):
            out.append(raw)
        else:
            out.append("")
        i += 1

    if stack:
        errors.append(f"unclosed #if stack depth={len(stack)}")
    return "\n".join(out), errors


def find_matching(text: str, open_idx: int, open_ch: str = "{", close_ch: str = "}") -> int:
    depth = 0
    for idx in range(open_idx, len(text)):
        c = text[idx]
        if c == open_ch:
            depth += 1
        elif c == close_ch:
            depth -= 1
            if depth == 0:
                return idx
    raise ValueError(f"unbalanced {open_ch}{close_ch} starting at {open_idx}")


def extract_function_by_name(src: str, func_name: str) -> Optional[Tuple[str, str]]:
    """Return (full_definition_text, body_text) for a top-level/namespace function named func_name.
    Uses exact length-preserving comment/string stripping so slicing src never drifts."""
    clean = strip_comments_and_strings_preserve_len(src, keep_strings=False)
    pat = re.compile(
        r"(?:^|\n)([ \t]*(?:static\s+|inline\s+|extern\s+\"C\"\s+|constexpr\s+)*"
        r"[A-Za-z0-9_:<>,\*&\s]+?\b" + re.escape(func_name) + r"\s*\([^;{}]*\)\s*(?:const\s*)?(?:noexcept\s*)?\{)"
    )
    for m in pat.finditer(clean):
        header = m.group(1)
        if re.search(r"\b(if|for|while|switch|else|return)\b", header.split(func_name)[0]):
            continue
        open_brace = m.end() - 1
        try:
            close_brace = find_matching(clean, open_brace, "{", "}")
        except ValueError:
            continue
        start = m.start(1)
        return src[start : close_brace + 1], src[open_brace + 1 : close_brace]
    return None


def find_function_containing(src: str, needle: str) -> Optional[Tuple[str, str, str]]:
    """Find the innermost non-lambda function definition whose body mentions needle.
    Returns (func_name, full_def, body)."""
    clean = strip_comments_and_strings_preserve_len(src, keep_strings=True)
    idx = clean.find(needle)
    if idx == -1:
        return None
    # Search backwards for enclosing function definition at lowest depth
    best: Optional[Tuple[int, str, int, int]] = None
    no_str = strip_comments_and_strings_preserve_len(src, keep_strings=False)
    pat = re.compile(
        r"(?:^|\n)([ \t]*(?:(?:static|inline|constexpr|bool|void|int|size_t|Dev|auto)\s+)+"
        r"([A-Za-z_][A-Za-z0-9_]*)\s*\([^;{}]*\)\s*(?:const\s*)?(?:noexcept\s*)?\{)"
    )
    for m in pat.finditer(no_str):
        fname = m.group(2)
        if fname in ("if", "for", "while", "switch", "else", "catch", "struct", "class", "namespace"):
            continue
        bo = m.end() - 1
        if bo > idx:
            break
        try:
            bc = find_matching(no_str, bo, "{", "}")
        except ValueError:
            continue
        if bo < idx < bc:
            if best is None or bo > best[2]:
                best = (m.start(1), fname, bo, bc)
    if best is None:
        return None
    start, fname, bo, bc = best
    return fname, src[start : bc + 1], src[bo + 1 : bc]


# ---------------------------------------------------------------------------
# Requirement Auditors
# ---------------------------------------------------------------------------

def compile_and_run_rocm_env_cct(hip_src: str) -> List[Tuple[str, str]]:
    """R1: Extract the live HERD_ROCM_IMMA_REPACK parser from HIP-expanded seams.cpp,
    compile with real g++ -std=c++20 -O2 -Wall -Wextra -Werror, and run a 14-row CCT."""
    violations: List[Tuple[str, str]] = []
    if "HERD_ROCM_IMMA_REPACK" not in hip_src:
        return [("R1_ENV_FAIL_CLOSED", "HIP-expanded seams.cpp does not reference HERD_ROCM_IMMA_REPACK")]

    found = find_function_containing(hip_src, '"HERD_ROCM_IMMA_REPACK"')
    if found is None:
        return [("R1_ENV_FAIL_CLOSED", "Could not locate parser function containing HERD_ROCM_IMMA_REPACK")]

    fname, full_def, body = found
    # Ensure static caching inside parser won't prevent per-subprocess fresh evaluation (each test runs fresh process)
    harness_cpp = f"""
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cctype>
#include <cerrno>
#include <climits>

namespace test_under_audit {{
{full_def}
}}

int main() {{
    const bool v = static_cast<bool>(test_under_audit::{fname}());
    std::printf("RESULT=%d\\n", v ? 1 : 0);
    return 0;
}}
"""
    # 14-row Constrained Combinatorial Test table: (env_value_or_None, expected_kind)
    # expected_kind: "false", "true", "abort"
    cct_rows: Tuple[Tuple[Optional[str], str], ...] = (
        (None, "false"),
        ("", "false"),
        ("0", "false"),
        ("1", "true"),
        ("true", "abort"),
        ("false", "abort"),
        ("2", "abort"),
        ("-1", "abort"),
        ("1 ", "abort"),
        (" 1", "abort"),
        ("01", "abort"),
        ("10", "abort"),
        ("yes", "abort"),
        ("1abc", "abort"),
    )

    with tempfile.TemporaryDirectory(prefix="herd_r2b_env_") as td:
        src_path = Path(td) / "env_harness.cpp"
        bin_path = Path(td) / "env_harness"
        src_path.write_text(harness_cpp, encoding="utf-8")
        comp = subprocess.run(
            ["g++", "-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror", "-Wno-unused-function",
             str(src_path), "-o", str(bin_path)],
            capture_output=True,
            text=True,
        )
        if comp.returncode != 0:
            violations.append(
                ("R1_ENV_FAIL_CLOSED", f"g++ failed to compile extracted parser {fname}: {comp.stderr.strip()[:400]}")
            )
            return violations

        for val, expect in cct_rows:
            env = {k: v for k, v in os.environ.items() if k != "HERD_ROCM_IMMA_REPACK"}
            if val is not None:
                env["HERD_ROCM_IMMA_REPACK"] = val
            run = subprocess.run([str(bin_path)], env=env, capture_output=True, text=True, timeout=5)
            label = "<unset>" if val is None else repr(val)
            if expect == "abort":
                aborted = (run.returncode == -signal.SIGABRT) or (run.returncode == 128 + signal.SIGABRT)
                if not aborted or not run.stderr.strip():
                    violations.append(
                        (
                            "R1_ENV_FAIL_CLOSED",
                            f"HERD_ROCM_IMMA_REPACK={label} must abort with stderr diagnostic; "
                            f"got rc={run.returncode}, stdout={run.stdout.strip()!r}, stderr={run.stderr.strip()!r}",
                        )
                    )
            else:
                want_str = "RESULT=1" if expect == "true" else "RESULT=0"
                if run.returncode != 0 or run.stdout.strip() != want_str:
                    violations.append(
                        (
                            "R1_ENV_FAIL_CLOSED",
                            f"HERD_ROCM_IMMA_REPACK={label} expected {want_str} rc=0; "
                            f"got rc={run.returncode}, stdout={run.stdout.strip()!r}, stderr={run.stderr.strip()!r}",
                        )
                    )
    return violations


def audit_preflight_and_module(hip_src: str) -> List[Tuple[str, str]]:
    """R2: HERD_MODULE(grouped_moe, ...) binds non-null preflight_fn calling the ROCm env gate."""
    violations: List[Tuple[str, str]] = []
    clean = strip_comments_and_strings_preserve_len(hip_src, keep_strings=True)
    m = re.search(r"\bHERD_MODULE\s*\(", clean)
    if not m:
        return [("R2_PREFLIGHT_REGISTERED", "HERD_MODULE(grouped_moe, ...) macro invocation not found")]
    open_p = m.end() - 1
    close_p = find_matching(clean, open_p, "(", ")")
    args_str = clean[open_p + 1 : close_p]
    # Split top-level comma args
    args: List[str] = []
    cur: List[str] = []
    depth = 0
    in_str = False
    for ch in args_str:
        if ch == '"':
            in_str = not in_str
            cur.append(ch)
        elif not in_str and ch in "([":
            depth += 1
            cur.append(ch)
        elif not in_str and ch in ")]":
            depth -= 1
            cur.append(ch)
        elif not in_str and depth == 0 and ch == ",":
            args.append("".join(cur).strip())
            cur = []
        else:
            cur.append(ch)
    if cur:
        args.append("".join(cur).strip())

    if len(args) < 8:
        return [("R2_PREFLIGHT_REGISTERED", f"HERD_MODULE expected 8 args, got {len(args)}: {args}")]

    preflight_arg = args[5]
    if preflight_arg in ("nullptr", "NULL", "0", ""):
        violations.append(("R2_PREFLIGHT_REGISTERED", "HERD_MODULE(grouped_moe) 6th arg (preflight_fn) is nullptr"))
        return violations

    pf_fn = extract_function_by_name(hip_src, preflight_arg)
    if pf_fn is None:
        violations.append(("R2_PREFLIGHT_REGISTERED", f"preflight function '{preflight_arg}' not defined in HIP mode"))
        return violations

    _, pf_body = pf_fn
    if not any(tok in pf_body for tok in ("HERD_ROCM_IMMA_REPACK", "rocm_imma_repack", "imma_repack_active")):
        violations.append(
            ("R2_PREFLIGHT_REGISTERED", f"preflight '{preflight_arg}' does not invoke HERD_ROCM_IMMA_REPACK validation")
        )
    return violations


def audit_rocm_env_precedence(hip_src: str) -> List[Tuple[str, str]]:
    """R3: HERD_ROCM_U3_EXPERTS > HERD_MUSA_U3_EXPERTS and HERD_ROCM_U4_RESERVE_MIB > HERD_MUSA_U4_RESERVE_MIB."""
    violations: List[Tuple[str, str]] = []
    clean = strip_comments_and_strings_preserve_len(hip_src, keep_strings=True)

    for rocm_env, musa_env in (
        ("HERD_ROCM_U3_EXPERTS", "HERD_MUSA_U3_EXPERTS"),
        ("HERD_ROCM_U4_RESERVE_MIB", "HERD_MUSA_U4_RESERVE_MIB"),
    ):
        r_idx = clean.find(f'"{rocm_env}"')
        if r_idx == -1:
            violations.append(("R3_ROCM_ENV_PRECEDENCE", f"HIP-expanded seams.cpp missing {rocm_env}"))
            continue
        # Ensure ROCm env is checked BEFORE fallback to MUSA env within the same lookup expression/block
        window = clean[max(0, r_idx - 200) : r_idx + 500]
        m_idx = window.find(f'"{musa_env}"')
        local_r = window.find(f'"{rocm_env}"')
        if m_idx != -1 and m_idx < local_r:
            violations.append(
                ("R3_ROCM_ENV_PRECEDENCE", f"{musa_env} is checked before {rocm_env}; ROCm env must take precedence")
            )
    return violations


def audit_default_off_gate(hip_src: str) -> List[Tuple[str, str]]:
    """R4: Default-OFF gate under STRATA_USE_HIP protects upload_as, fill_expert_cache, and forward hooks."""
    violations: List[Tuple[str, str]] = []
    gate_tokens = ("imma_repack_active", "rocm_imma_repack")

    # 1. musa_upload_as must gate via imma_repack_active / rocm_imma_repack before repacking
    up_fn = extract_function_by_name(hip_src, "musa_upload_as")
    if up_fn is None:
        violations.append(("R4_DEFAULT_OFF_ZERO_REGRESSION", "musa_upload_as missing in HIP-expanded seams.cpp"))
    else:
        _, body = up_fn
        clean_b = strip_comments_and_strings_preserve_len(body, keep_strings=True)
        if not any(t in clean_b for t in gate_tokens):
            violations.append(
                ("R4_DEFAULT_OFF_ZERO_REGRESSION", "musa_upload_as does not gate on imma_repack_active()/rocm_imma_repack")
            )
        if "original_upload_as" not in clean_b:
            violations.append(("R4_DEFAULT_OFF_ZERO_REGRESSION", "musa_upload_as missing original_upload_as passthrough"))
        # Guard against MUSA default-ON pattern `!(v && v[0] == '0')` leaking as the HIP repack_on switch
        m_ron = re.search(r"repack_on\s*=\s*\[\][^{]*\{(.*?)\}\(\)", clean_b, re.S)
        if m_ron and "HERD_MUSA_IMMA_REPACK" in m_ron.group(1) and not any(t in m_ron.group(1) for t in gate_tokens):
            violations.append(
                ("R4_DEFAULT_OFF_ZERO_REGRESSION", "musa_upload_as repack_on still defaults ON via HERD_MUSA_IMMA_REPACK in HIP")
            )

    # 2. musa_fill_expert_cache must early-passthrough to original_fill_expert_cache when repack is inactive
    fc_fn = extract_function_by_name(hip_src, "musa_fill_expert_cache")
    if fc_fn is None:
        violations.append(("R4_DEFAULT_OFF_ZERO_REGRESSION", "musa_fill_expert_cache missing in HIP-expanded seams.cpp"))
    else:
        _, body = fc_fn
        clean_b = strip_comments_and_strings_preserve_len(body, keep_strings=True)
        if not any(t in clean_b for t in gate_tokens):
            violations.append(
                ("R4_DEFAULT_OFF_ZERO_REGRESSION", "musa_fill_expert_cache does not gate on imma_repack_active()/rocm_imma_repack")
            )
        if "original_fill_expert_cache" not in clean_b:
            violations.append(
                ("R4_DEFAULT_OFF_ZERO_REGRESSION", "musa_fill_expert_cache missing original_fill_expert_cache passthrough")
            )

    # 3. Newly exposed Qwen4 forward fusion hooks must fast-passthrough when repack is inactive
    passthrough_hooks = (
        ("musa_moe_router", "original_moe_router"),
        ("q4_gr_finish", "original_q4_gr_finish"),
        ("q4_gr_read_musa", "original_q4_gr_read"),
        ("q4_gr_read_after_write_musa", "original_q4_gr_read_after_write"),
        ("q4_mul_sigmoid_q8_1_seam", "original_q4_mul_sigmoid_q8_1"),
        ("q4_mtp_eh_concat_seam", "original_q4_mtp_eh_concat"),
        ("q4_moe_combine_gr_write_seam", "original_q4_moe_combine_gr_write"),
        ("q4_lin_mixed", "original_q4_lin_mixed"),
        ("q4_moe_sum_later", "original_q4_moe_sum_later"),
    )
    for fn_name, orig_name in passthrough_hooks:
        fn = extract_function_by_name(hip_src, fn_name)
        if fn is None:
            violations.append(("R4_DEFAULT_OFF_ZERO_REGRESSION", f"forward hook {fn_name} missing in HIP-expanded seams.cpp"))
            continue
        _, body = fn
        clean_b = strip_comments_and_strings_preserve_len(body, keep_strings=True)
        # Look at head of function (first 450 chars) for fast gate -> original_*
        head = clean_b[:450]
        if not (any(t in head for t in gate_tokens) and orig_name in head):
            violations.append(
                (
                    "R4_DEFAULT_OFF_ZERO_REGRESSION",
                    f"{fn_name} must fast-passthrough to {orig_name} when !imma_repack_active() in HIP",
                )
            )
    return violations


def _parse_seams_table(hip_src: str) -> Optional[List[Tuple[str, str]]]:
    """Extract (symbol_literal, full_entry_text) tuples from register_seams()'s `seams[] = { ... };`."""
    reg = extract_function_by_name(hip_src, "register_seams")
    if reg is None:
        return None
    _, body = reg
    clean = strip_comments_and_strings_preserve_len(body, keep_strings=True)
    m = re.search(r"\bseams\s*\[\s*\]\s*=\s*\{", clean)
    if not m:
        return None
    open_b = m.end() - 1
    close_b = find_matching(clean, open_b, "{", "}")
    tbl = clean[open_b + 1 : close_b]
    entries: List[Tuple[str, str]] = []
    i = 0
    while i < len(tbl):
        if tbl[i] == "{":
            end_i = find_matching(tbl, i, "{", "}")
            entry = tbl[i : end_i + 1]
            sm = re.search(r'"(_Z[A-Za-z0-9_]+)"', entry)
            if sm:
                entries.append((sm.group(1), entry))
            i = end_i + 1
        else:
            i += 1
    return entries


def audit_seams_table_hooks_and_pads(hip_src: str) -> List[Tuple[str, str]]:
    """R5, R6, R7: Verify no duplicate fp32 hooks, all 13 core Qwen4 hooks present, and Pad::compiler on qwen4.cu 3 hooks."""
    violations: List[Tuple[str, str]] = []
    entries = _parse_seams_table(hip_src)
    if entries is None:
        return [("R6_THIRTEEN_CORE_QWEN4_HOOKS", "Could not parse seams[] table in register_seams()")]

    by_sym: Dict[str, List[str]] = {}
    for sym, ent in entries:
        by_sym.setdefault(sym, []).append(ent)

    # R5: No duplicate registration of fp32 / fp32-pair (or musa-fp32 / musa-fp32-pair)
    for sym in DUPLICATE_FP32_SYMBOLS:
        hits = by_sym.get(sym, [])
        if len(hits) > 1:
            violations.append(
                ("R5_NO_DUPLICATE_FP32_SEAMS", f"symbol {sym} registered {len(hits)} times in HIP seams[] (duplicate hook)")
            )
        for ent in hits:
            if "musa_gemv_f32_seam" in ent or "musa_gemv_pair_seam" in ent or "musa-fp32" in ent:
                violations.append(
                    ("R5_NO_DUPLICATE_FP32_SEAMS", f"MUSA fp32 seam leaked into HIP seams[]: {ent.strip()[:120]}")
                )

    # R6: All 13 core Qwen4 hooks registered exactly once
    for label, sym in CORE_13_QWEN4_SYMBOLS:
        hits = by_sym.get(sym, [])
        if len(hits) == 0:
            violations.append(("R6_THIRTEEN_CORE_QWEN4_HOOKS", f"missing required HIP hook {label} ({sym})"))
        elif len(hits) > 1:
            violations.append(("R6_THIRTEEN_CORE_QWEN4_HOOKS", f"duplicate HIP hook {label} ({sym}) x{len(hits)}"))

    # R7: 3 qwen4.cu symbols MUST use Pad::compiler under HIP
    for label, sym in QWEN4_CU_3_SYMBOLS:
        hits = by_sym.get(sym, [])
        if not hits:
            continue  # Already reported by R6
        if "Pad::compiler" not in hits[0]:
            violations.append(
                (
                    "R7_QWEN4_CU_PAD_COMPILER",
                    f"qwen4.cu hook {label} ({sym}) must specify Pad::compiler under STRATA_USE_HIP; got: {hits[0].strip()}",
                )
            )

    return violations


def audit_hip_musa_isolation(
    hip_src: str,
    mode_name: str,
    declared_gm: Optional[Set[str]] = None,
) -> List[Tuple[str, str]]:
    """R8: Zero MUSA-only 2xS80 leakage in HIP modes, narrowed to undeclared symbols.

    A forbidden-family token is leakage only when it is not declared in the
    same preprocessor-expanded headers (declared sym_pp_*/sym_mtp_eh_concat_*
    via the dual-platform musa_sym_pp.hpp are legitimate on HIP). Two classes:
      (a) hard MUSA-only seams (musa_engine_open/load, musa_gemv_*_seam,
          herd_musa_pre_engine_destroy): any occurrence, gm::-qualified or not;
      (b) gm::<forbidden-family>(...) calls whose name is absent from the
          HIP-expanded declaration set (e.g. gm::sym_pp_bogus_only_musa).
    TU-local definitions/calls (no gm::) and local variable names are not
    cross-TU leakage and are not flagged here.
    """
    violations: List[Tuple[str, str]] = []
    # Check #include directives first (before stripping string literals).
    # DUAL_PLATFORM_HEADERS (musa_sym_pp.hpp) are exempt: see their definition.
    for hdr in FORBIDDEN_HIP_HEADERS:
        if re.search(r'#\s*include\s*["<][^">]*' + re.escape(hdr) + r'[">]', hip_src):
            violations.append(("R8_HIP_MUSA_ONLY_ISOLATION", f"[{mode_name}] forbidden MUSA-only header included: {hdr}"))

    declared: Set[str] = declared_gm if declared_gm is not None else set()
    no_str = strip_comments_and_strings_preserve_len(hip_src, keep_strings=False)
    seen_hard: Set[str] = set()
    for m in HARD_MUSA_ONLY_TOKEN_RE.finditer(no_str):
        tok = m.group(1)
        if tok not in seen_hard:
            seen_hard.add(tok)
            line_no = no_str.count("\n", 0, m.start()) + 1
            violations.append(
                ("R8_HIP_MUSA_ONLY_ISOLATION", f"[{mode_name}] L{line_no}: forbidden MUSA-only symbol '{tok}'")
            )
    seen_gm: Set[str] = set()
    for m in re.finditer(r"\bgm::([A-Za-z_][A-Za-z0-9_]*)\s*(?:<[^>]*>)?\s*\(", no_str):
        tok = m.group(1)
        if tok in declared or tok in seen_gm:
            continue
        if FORBIDDEN_HIP_TOKEN_RE.search(tok):
            seen_gm.add(tok)
            line_no = no_str.count("\n", 0, m.start()) + 1
            violations.append(
                (
                    "R8_HIP_MUSA_ONLY_ISOLATION",
                    f"[{mode_name}] L{line_no}: undeclared MUSA-only gm::{tok}(...) "
                    f"leaked into HIP mode (not declared in dual-platform headers)",
                )
            )
    return violations


def audit_rocm_engine_destroy(hip_src: str) -> List[Tuple[str, str]]:
    """R9: HIP Engine::~Engine() hook cleans g_draft_slots, 4 registries + 2 scratches, chains original, never nulls e->st_."""
    violations: List[Tuple[str, str]] = []
    entries = _parse_seams_table(hip_src) or []
    dtor_sym = "_ZN6strata4poly6EngineD2Ev"
    dtor_entries = [ent for sym, ent in entries if sym == dtor_sym]
    if not dtor_entries:
        return [("R9_ROCM_ENGINE_DESTROY_CLEANUP", "Engine::~Engine() hook not found in HIP seams[]")]

    rm = re.search(r"herd::raw\s*\(\s*&([A-Za-z_][A-Za-z0-9_]*)\s*\)", dtor_entries[0])
    if not rm:
        return [("R9_ROCM_ENGINE_DESTROY_CLEANUP", f"Could not extract Engine::~Engine() replacement from {dtor_entries[0]}")]
    dtor_name = rm.group(1)
    fn = extract_function_by_name(hip_src, dtor_name)
    if fn is None:
        return [("R9_ROCM_ENGINE_DESTROY_CLEANUP", f"Engine::~Engine() replacement '{dtor_name}' not defined in HIP mode")]

    _, body = fn
    clean_b = strip_comments_and_strings_preserve_len(body, keep_strings=False)
    for req in REQUIRED_DESTROY_CALLS:
        if req not in clean_b:
            violations.append(("R9_ROCM_ENGINE_DESTROY_CLEANUP", f"{dtor_name} missing required cleanup/chain '{req}'"))
    if re.search(r"\be->st_\s*=\s*(?:nullptr|NULL|0)\b", clean_b):
        violations.append(
            ("R9_ROCM_ENGINE_DESTROY_CLEANUP", f"{dtor_name} illegally nulls e->st_ (leaks HIP stream on ROCm)")
        )
    return violations


def audit_musa_and_cuda_regression(raw_src: str) -> List[Tuple[str, str]]:
    """R10: 4-mode preprocessor balance, MUSA 0-regression, CUDA 0-pollution."""
    violations: List[Tuple[str, str]] = []
    expanded: Dict[str, str] = {}
    for mname, defs in COMPILE_MODES.items():
        exp, errs = preprocess_cpp(raw_src, defs)
        expanded[mname] = exp
        for e in errs:
            violations.append(("R10_MUSA_AND_CUDA_ZERO_REGRESSION", f"[{mname}] preprocessor error: {e}"))

    musa_src = expanded["MUSA_CXX_HOST"]
    for tok in MUSA_PRESERVED_TOKENS:
        if tok not in musa_src:
            violations.append(("R10_MUSA_AND_CUDA_ZERO_REGRESSION", f"[MUSA_CXX_HOST] regression: missing '{tok}'"))

    cuda_no_str = strip_comments_and_strings_preserve_len(expanded["CUDA_CXX_HOST"], keep_strings=False)
    for forbidden in ("rocm_imma_repack", "musa_upload_as", "musa_fill_expert_cache", "rocm_engine_destroy"):
        if forbidden in cuda_no_str:
            violations.append(("R10_MUSA_AND_CUDA_ZERO_REGRESSION", f"[CUDA_CXX_HOST] polluted with '{forbidden}'"))
    return violations


def collect_declared_gm_symbols(header_dir: Path, macros: Dict[str, int]) -> Set[str]:
    """Collect all identifier names declared inside namespace herd::grouped_moe across module headers.

    HIP modes (macros contain STRATA_USE_HIP/__HIP_PLATFORM_AMD__) include the
    dual-platform musa_sym_pp.hpp through the same preprocessor expansion, so
    its active-branch declarations (sym_pp_*, sym_mtp_eh_concat_*, ...) count
    as declared. MUSA mode is unchanged. DECL_EXCLUDED_HEADERS (musa_tp2.hpp,
    musa_bgen_profile.hpp) never contribute gm:: declarations in any mode.
    """
    declared: Set[str] = set()
    is_hip = ("STRATA_USE_HIP" in macros) or ("__HIP_PLATFORM_AMD__" in macros)
    skip_headers = set(DECL_EXCLUDED_HEADERS)
    if not is_hip:
        skip_headers |= set(DUAL_PLATFORM_HEADERS)
    hdr_files = sorted(list(header_dir.glob("*.hpp")) + list(header_dir.glob("*.h")))
    fn_pat = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*(?:<[^;{}]*>)?\s*\(")
    struct_pat = re.compile(r"\b(?:struct|class|enum(?:\s+class)?|using)\s+([A-Za-z_][A-Za-z0-9_]*)\b")
    const_pat = re.compile(r"\b(?:constexpr|const)\s+[A-Za-z0-9_:<>\s\*&]+\b([A-Za-z_][A-Za-z0-9_]*)\s*=")
    for p in hdr_files:
        if p.name in skip_headers:
            continue
        exp, _ = preprocess_cpp(p.read_text(encoding="utf-8"), macros)
        clean = strip_comments_and_strings_preserve_len(exp, keep_strings=False)
        for m in fn_pat.finditer(clean):
            declared.add(m.group(1))
        for m in struct_pat.finditer(clean):
            declared.add(m.group(1))
        for m in const_pat.finditer(clean):
            declared.add(m.group(1))
    return declared


def audit_cross_tu_gm_closure(hip_src: str, declared_gm: Set[str]) -> List[Tuple[str, str]]:
    """R11: Every gm::<sym>(...) called in HIP-expanded seams.cpp must be declared in HIP-expanded module headers."""
    violations: List[Tuple[str, str]] = []
    no_str = strip_comments_and_strings_preserve_len(hip_src, keep_strings=False)
    missing: Set[str] = set()
    for m in re.finditer(r"\bgm::([A-Za-z_][A-Za-z0-9_]*)\s*(?:<[^>]*>)?\s*\(", no_str):
        sym = m.group(1)
        if sym not in declared_gm and sym not in missing:
            missing.add(sym)
            line_no = no_str.count("\n", 0, m.start()) + 1
            violations.append(
                (
                    "R11_CROSS_TU_GM_SYMBOL_CLOSURE",
                    f"L{line_no}: seams.cpp calls gm::{sym}(...) in HIP_CXX_HOST, "
                    f"but '{sym}' is NOT declared in HIP-expanded grouped-moe headers (would fail compile/link!)",
                )
            )
    return violations


def run_full_audit(
    raw_src: str,
    declared_gm: Optional[Set[str]] = None,
    run_cpp: bool = True,
) -> List[Tuple[str, str]]:
    violations: List[Tuple[str, str]] = []
    hip_host, _ = preprocess_cpp(raw_src, COMPILE_MODES["HIP_CXX_HOST"])
    hip_min, _ = preprocess_cpp(raw_src, COMPILE_MODES["HIP_MINIMAL"])

    if run_cpp:
        violations.extend(compile_and_run_rocm_env_cct(hip_host))
    elif "HERD_ROCM_IMMA_REPACK" not in hip_host:
        violations.append(("R1_ENV_FAIL_CLOSED", "HIP-expanded seams.cpp missing HERD_ROCM_IMMA_REPACK"))

    violations.extend(audit_preflight_and_module(hip_host))
    violations.extend(audit_rocm_env_precedence(hip_host))
    violations.extend(audit_default_off_gate(hip_host))
    violations.extend(audit_seams_table_hooks_and_pads(hip_host))
    violations.extend(audit_hip_musa_isolation(hip_host, "HIP_CXX_HOST", declared_gm=declared_gm))
    violations.extend(audit_hip_musa_isolation(hip_min, "HIP_MINIMAL", declared_gm=declared_gm))
    violations.extend(audit_rocm_engine_destroy(hip_host))
    violations.extend(audit_musa_and_cuda_regression(raw_src))
    if declared_gm is not None:
        violations.extend(audit_cross_tu_gm_closure(hip_host, declared_gm))
    return violations


# ---------------------------------------------------------------------------
# Independent Canonical Golden Fixture (for R12 15-mutant kill matrix)
# ---------------------------------------------------------------------------

GOLDEN_SEAMS_CPP = r'''
#include "grouped.hpp"
#include "decode.hpp"
#include "hook_pad.hpp"
#include "prefill.hpp"
#if defined(__MUSA_BUILD__) || defined(STRATA_USE_HIP)
#define HERD_IMMA_REPACK_ENGINE 1
#include "imma_repack.hpp"
#include "imma_gr_u4_asym.hpp"
#include "imma_u4_experts.hpp"
#endif
#if defined(__MUSA_BUILD__)
#include "musa_sym_pp.hpp"
#include "musa_sym_tp2.hpp"
#include "musa_tp2.hpp"
#include "musa_bgen_profile.hpp"
#endif

namespace {

#if defined(STRATA_USE_HIP)
bool rocm_imma_repack_env() {
    static const bool on = []() -> bool {
        const char* v = std::getenv("HERD_ROCM_IMMA_REPACK");
        if (!v || v[0] == '\0' || (v[0] == '0' && v[1] == '\0')) return false;
        if (v[0] == '1' && v[1] == '\0') return true;
        std::fprintf(stderr, "grouped-moe: invalid HERD_ROCM_IMMA_REPACK='%s' (expected 0 or 1)\n", v);
        std::abort();
    }();
    return on;
}
#endif

#if defined(HERD_IMMA_REPACK_ENGINE)
bool imma_repack_active() noexcept {
#if defined(__MUSA_BUILD__)
    static const bool on = []() -> bool {
        const char* v = std::getenv("HERD_MUSA_IMMA_REPACK");
        return !(v && v[0] == '0');
    }();
    return on;
#else
    return rocm_imma_repack_env();
#endif
}
#endif

void preflight() {
#if defined(STRATA_USE_HIP)
    (void)rocm_imma_repack_env();
#endif
}

#if defined(HERD_IMMA_REPACK_ENGINE)
struct DraftSlot { void* eng; void* dev_slots; int n_expert; };
DraftSlot g_draft_slots[8]{};

void (*original_q4_gr_finish)(void*) = nullptr;
void (*original_q4_gr_read)(void*) = nullptr;
void (*original_q4_gr_read_after_write)(void*) = nullptr;
void (*original_q4_mul_sigmoid_q8_1)(void*) = nullptr;
void (*original_q4_mtp_eh_concat)(void*) = nullptr;
void (*original_q4_moe_combine_gr_write)(void*) = nullptr;
bool (*original_q4_lin_mixed)(void*) = nullptr;
bool (*original_q4_moe_sum_later)(void*) = nullptr;
int (*original_upload_as)(void*) = nullptr;
void (*original_fill_expert_cache)(void*) = nullptr;
bool (*original_moe_host)(void*) = nullptr;
void (*original_moe_router)(void*) = nullptr;
void (*original_musa_engine_destroy)(void*) = nullptr;

int musa_upload_as(void* e) {
    if (!imma_repack_active()) return original_upload_as(e);
    return 0;
}

void musa_fill_expert_cache(void* e) {
    if (!imma_repack_active()) {
        original_fill_expert_cache(e);
        return;
    }
    const char* u3v = std::getenv("HERD_ROCM_U3_EXPERTS");
    if (!u3v) u3v = std::getenv("HERD_MUSA_U3_EXPERTS");
    const char* rv = std::getenv("HERD_ROCM_U4_RESERVE_MIB");
    if (!rv) rv = std::getenv("HERD_MUSA_U4_RESERVE_MIB");
    (void)u3v; (void)rv;
}

bool musa_moe_host(void* e) {
    if (!imma_repack_active()) return original_moe_host(e);
    return true;
}

void musa_moe_router(void* e) {
    if (!imma_repack_active()) { original_moe_router(e); return; }
}

void q4_gr_finish(void* e) {
    if (!imma_repack_active()) { original_q4_gr_finish(e); return; }
}

void q4_gr_read_musa(void* e) {
    if (!imma_repack_active()) { original_q4_gr_read(e); return; }
}

void q4_gr_read_after_write_musa(void* e) {
    if (!imma_repack_active()) { original_q4_gr_read_after_write(e); return; }
}

void q4_mul_sigmoid_q8_1_seam(void* e) {
    if (!imma_repack_active()) { original_q4_mul_sigmoid_q8_1(e); return; }
}

void q4_mtp_eh_concat_seam(void* e) {
    if (!imma_repack_active()) { original_q4_mtp_eh_concat(e); return; }
}

void q4_moe_combine_gr_write_seam(void* e) {
    if (!imma_repack_active()) { original_q4_moe_combine_gr_write(e); return; }
}

bool q4_lin_mixed(void* e) {
    if (!imma_repack_active()) return original_q4_lin_mixed(e);
    return true;
}

bool q4_moe_sum_later(void* e) {
    if (!imma_repack_active()) return original_q4_moe_sum_later(e);
    return false;
}
#endif

#if defined(__MUSA_BUILD__)
void musa_sym_pp_step3() {}
void musa_sym_pp_step4() {}
void musa_engine_open() {}
void musa_engine_load() {}
void musa_generate_serve() {}
void musa_gemv_f32_seam() {}
void musa_gemv_pair_seam() {}
extern "C" void herd_musa_pre_engine_destroy(void* e) noexcept { (void)e; }
void musa_engine_destroy(void* e) {
    herd_musa_pre_engine_destroy(e);
    original_musa_engine_destroy(e);
}
#elif defined(STRATA_USE_HIP)
void rocm_engine_destroy(void* e) {
    (void)g_draft_slots;
    gm::imma_clear_u8_range(nullptr, 0);
    gm::imma_clear_u4_dense_range(nullptr, 0);
    gm::imma_clear_decode_scratch_range(nullptr, 0);
    gm::imma_clear_u4_experts(e);
    gm::imma_release_u4_scratch(0);
    gm::imma_release_repack_scratch(0);
    original_musa_engine_destroy(e);
}
#endif

int register_seams() {
    enum class Pad { none, clang, compiler };
    const struct {
        const char* symbol;
        const char* name;
        void* replacement;
        void** original;
        Pad pad = Pad::none;
    } seams[] = {
#if defined(STRATA_USE_HIP)
        {"_ZN6strata4poly8gemv_f32EPKfS2_PfiiiiPv", "grouped-moe.fp32", herd::raw(&fp32), reinterpret_cast<void**>(&original_fp32), Pad::clang},
        {"_ZN6strata4poly9gemv_pairEiPKvS2_PKfPfS5_iiiiPv", "grouped-moe.fp32-pair", herd::raw(&fp32_pair), reinterpret_cast<void**>(&original_fp32_pair), Pad::clang},
#endif
#if defined(HERD_IMMA_REPACK_ENGINE)
        {"_ZN6strata4poly5Qwen49gr_finishERKNS1_9GrWeightsEbPfPvS5_i", "grouped-moe.qwen4-gr-finish", herd::raw(&q4_gr_finish), reinterpret_cast<void**>(&original_q4_gr_finish)},
        {"_ZN6strata4poly5Qwen47gr_readERKNS1_9GrWeightsEPKfPfPvS7_i", "grouped-moe.qwen4-gr-read", herd::raw(&q4_gr_read_musa), reinterpret_cast<void**>(&original_q4_gr_read), Pad::compiler},
        {"_ZN6strata4poly5Qwen419gr_read_after_writeERKNS1_9GrWeightsEPfPKfS7_S5_PvS5_i", "grouped-moe.qwen4-gr-read-after-write", herd::raw(&q4_gr_read_after_write_musa), reinterpret_cast<void**>(&original_q4_gr_read_after_write), Pad::compiler},
        {"_ZN6strata4poly19q4_mul_sigmoid_q8_1EPKfS2_PviiiS3_", "grouped-moe.qwen4-mul-sigmoid-q8", herd::raw(&q4_mul_sigmoid_q8_1_seam), reinterpret_cast<void**>(&original_q4_mul_sigmoid_q8_1), Pad::compiler},
        {"_ZN6strata4poly16q4_mtp_eh_concatEPKfS2_S2_S2_PfiiifPv", "grouped-moe.qwen4-mtp-eh-concat", herd::raw(&q4_mtp_eh_concat_seam), reinterpret_cast<void**>(&original_q4_mtp_eh_concat), Pad::compiler},
        {"_ZN6strata4poly23q4_moe_combine_gr_writeEPfPKfS3_S3_S3_S3_PKiS3_S1_liiiiPv", "grouped-moe.qwen4-moe-combine-gr-write", herd::raw(&q4_moe_combine_gr_write_seam), reinterpret_cast<void**>(&original_q4_moe_combine_gr_write), Pad::compiler},
        {"_ZN6strata4poly5Qwen49lin_mixedEPKPKNS0_3DevEPKPfii", "grouped-moe.qwen4-lin-mixed", herd::raw(&q4_lin_mixed), reinterpret_cast<void**>(&original_q4_lin_mixed)},
        {"_ZNK6strata4poly5Qwen413moe_sum_laterEi", "grouped-moe.qwen4-moe-sum-later", herd::raw(&q4_moe_sum_later), reinterpret_cast<void**>(&original_q4_moe_sum_later)},
        {"_ZN6strata4poly6Engine9upload_asEPKNS_10TensorInfoERKNSt7__cxx1112basic_stringIcSt11char_traitsIcESaIcEEEllNS1_4WantEPFffE", "grouped-moe.musa-imma-upload-as", herd::raw(&musa_upload_as), reinterpret_cast<void**>(&original_upload_as), Pad::compiler},
        {"_ZN6strata4poly6Engine17fill_expert_cacheEv", "grouped-moe.musa-imma-fill-experts", herd::raw(&musa_fill_expert_cache), reinterpret_cast<void**>(&original_fill_expert_cache), Pad::compiler},
        {"_ZN6strata4poly6Engine3moeERNS0_5LayerEiiPKSt8functionIFvvEE", "grouped-moe.musa-imma-moe-host", herd::raw(&musa_moe_host), reinterpret_cast<void**>(&original_moe_host), Pad::compiler},
        {"_ZN6strata4poly6Engine10moe_routerERKNS0_5LayerEi", "grouped-moe.musa-moe-router", herd::raw(&musa_moe_router), reinterpret_cast<void**>(&original_moe_router), Pad::compiler},
#endif
#if defined(__MUSA_BUILD__)
        {"_ZN6strata4poly8gemv_f32EPKfS2_PfiiiiPv", "grouped-moe.musa-fp32", herd::raw(&musa_gemv_f32_seam), reinterpret_cast<void**>(&original_musa_gemv_f32), Pad::clang},
        {"_ZN6strata4poly9gemv_pairEiPKvS2_PKfPfS5_iiiiPv", "grouped-moe.musa-fp32-pair", herd::raw(&musa_gemv_pair_seam), reinterpret_cast<void**>(&original_musa_gemv_pair), Pad::clang},
        {"_ZN6strata4poly6EngineD2Ev", "grouped-moe.musa-engine-destroy", herd::raw(&musa_engine_destroy), reinterpret_cast<void**>(&original_musa_engine_destroy), Pad::compiler},
#elif defined(STRATA_USE_HIP)
        {"_ZN6strata4poly6EngineD2Ev", "grouped-moe.rocm-engine-destroy", herd::raw(&rocm_engine_destroy), reinterpret_cast<void**>(&original_musa_engine_destroy), Pad::compiler},
#endif
    };
    return int(sizeof(seams) / sizeof(seams[0]));
}

} // namespace

HERD_MODULE(grouped_moe, "grouped-moe", "Grouped experts", nullptr, false, preflight, register_seams, nullptr)
'''


@dataclass(frozen=True)
class MutantCase:
    name: str
    expected_rule: str
    mutate: Callable[[str], str]
    run_cpp: bool = False


class WaveR2BSeamsRepackTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.live_src = SEAMS_CPP.read_text(encoding="utf-8")
        cls.hip_host, cls.hip_host_errs = preprocess_cpp(cls.live_src, COMPILE_MODES["HIP_CXX_HOST"])
        cls.hip_min, cls.hip_min_errs = preprocess_cpp(cls.live_src, COMPILE_MODES["HIP_MINIMAL"])
        cls.declared_gm_hip = collect_declared_gm_symbols(GM_SRC, COMPILE_MODES["HIP_CXX_HOST"])

    def test_r0_stripper_length_invariant(self) -> None:
        """Self-check: comment/string stripper preserves 1:1 exact length on live 15k-line seams.cpp."""
        s1 = strip_comments_and_strings_preserve_len(self.live_src, keep_strings=False)
        s2 = strip_comments_and_strings_preserve_len(self.live_src, keep_strings=True)
        self.assertEqual(len(s1), len(self.live_src))
        self.assertEqual(len(s2), len(self.live_src))
        self.assertEqual(s1.count("\n"), self.live_src.count("\n"))

    def test_r1_r2_r3_env_fail_closed_preflight_and_precedence(self) -> None:
        """Subset {R1, R2, R3}: 14-row g++ CCT env fail-closed + HERD_MODULE preflight + ROCm>MUSA precedence."""
        with self.subTest("R1_env_cct_14_rows_gpp"):
            v = compile_and_run_rocm_env_cct(self.hip_host)
            self.assertEqual(v, [], f"R1 violations:\n" + "\n".join(f"  [{r}] {m}" for r, m in v))
        with self.subTest("R2_preflight_bound"):
            v = audit_preflight_and_module(self.hip_host)
            self.assertEqual(v, [], f"R2 violations:\n" + "\n".join(f"  [{r}] {m}" for r, m in v))
        with self.subTest("R3_rocm_env_precedence"):
            v = audit_rocm_env_precedence(self.hip_host)
            self.assertEqual(v, [], f"R3 violations:\n" + "\n".join(f"  [{r}] {m}" for r, m in v))

    def test_r4_r5_default_off_zero_regression_and_no_dup_fp32(self) -> None:
        """Subset {R4, R5}: default-OFF passthrough gate and zero duplicate fp32/fp32-pair hooks."""
        with self.subTest("R4_default_off_gate"):
            v = audit_default_off_gate(self.hip_host)
            self.assertEqual(v, [], f"R4 violations:\n" + "\n".join(f"  [{r}] {m}" for r, m in v))
        with self.subTest("R5_no_duplicate_fp32"):
            v = [x for x in audit_seams_table_hooks_and_pads(self.hip_host) if x[0] == "R5_NO_DUPLICATE_FP32_SEAMS"]
            self.assertEqual(v, [], f"R5 violations:\n" + "\n".join(f"  [{r}] {m}" for r, m in v))

    def test_r6_r7_thirteen_core_hooks_and_qwen4_cu_pad_compiler(self) -> None:
        """Subset {R6, R7}: exact 13 core Qwen4 hooks in HIP + Pad::compiler on all 3 qwen4.cu symbols."""
        v = [x for x in audit_seams_table_hooks_and_pads(self.hip_host) if x[0] != "R5_NO_DUPLICATE_FP32_SEAMS"]
        self.assertEqual(v, [], f"R6/R7 violations:\n" + "\n".join(f"  [{r}] {m}" for r, m in v))

    def test_r8_r9_musa_isolation_and_rocm_engine_destroy(self) -> None:
        """Subset {R8, R9}: 0 MUSA-only leakage in HIP_CXX_HOST/HIP_MINIMAL + full ROCm teardown."""
        with self.subTest("R8_HIP_CXX_HOST_isolation"):
            v = audit_hip_musa_isolation(self.hip_host, "HIP_CXX_HOST", declared_gm=self.declared_gm_hip)
            self.assertEqual(v, [], f"R8(HIP_CXX_HOST) violations:\n" + "\n".join(f"  [{r}] {m}" for r, m in v))
        with self.subTest("R8_HIP_MINIMAL_isolation"):
            v = audit_hip_musa_isolation(self.hip_min, "HIP_MINIMAL", declared_gm=self.declared_gm_hip)
            self.assertEqual(v, [], f"R8(HIP_MINIMAL) violations:\n" + "\n".join(f"  [{r}] {m}" for r, m in v))
        with self.subTest("R9_rocm_engine_destroy"):
            v = audit_rocm_engine_destroy(self.hip_host)
            self.assertEqual(v, [], f"R9 violations:\n" + "\n".join(f"  [{r}] {m}" for r, m in v))

    def test_r10_r11_four_mode_regression_and_cross_tu_gm_closure(self) -> None:
        """Subset {R10, R11}: 4-mode balance + MUSA/CUDA 0-regression + cross-TU gm::* symbol closure."""
        with self.subTest("R10_musa_cuda_regression_and_balance"):
            v = audit_musa_and_cuda_regression(self.live_src)
            self.assertEqual(v, [], f"R10 violations:\n" + "\n".join(f"  [{r}] {m}" for r, m in v))
        with self.subTest("R11_cross_tu_gm_symbol_closure"):
            v = audit_cross_tu_gm_closure(self.hip_host, self.declared_gm_hip)
            self.assertEqual(v, [], f"R11 violations:\n" + "\n".join(f"  [{r}] {m}" for r, m in v))

    def test_r12_adversarial_15_mutant_kill_matrix(self) -> None:
        """Subset {R12}: 0 false positives on golden fixture + 15/15 targeted mutants killed by exact rule ID."""
        golden_gm = {
            "imma_clear_u8_range",
            "imma_clear_u4_dense_range",
            "imma_clear_decode_scratch_range",
            "imma_clear_u4_experts",
            "imma_release_u4_scratch",
            "imma_release_repack_scratch",
        }
        baseline = run_full_audit(GOLDEN_SEAMS_CPP, declared_gm=golden_gm, run_cpp=True)
        self.assertEqual(baseline, [], f"Golden fixture had false positives: {baseline}")

        mutants: Tuple[MutantCase, ...] = (
            MutantCase(
                "M01_LOOSE_ENV_PREFIX_1",
                "R1_ENV_FAIL_CLOSED",
                lambda s: s.replace(
                    "if (v[0] == '1' && v[1] == '\\0') return true;",
                    "if (v[0] == '1') return true;",
                ),
                run_cpp=True,
            ),
            MutantCase(
                "M02_NO_ABORT_ON_INVALID_ENV",
                "R1_ENV_FAIL_CLOSED",
                lambda s: s.replace("std::abort();", "return false;"),
                run_cpp=True,
            ),
            MutantCase(
                "M03_PREFLIGHT_NULLPTR",
                "R2_PREFLIGHT_REGISTERED",
                lambda s: s.replace("false, preflight, register_seams", "false, nullptr, register_seams"),
            ),
            MutantCase(
                "M04_PREFLIGHT_NOOP_EMPTY",
                "R2_PREFLIGHT_REGISTERED",
                lambda s: s.replace("(void)rocm_imma_repack_env();", ""),
            ),
            MutantCase(
                "M05_MISSING_ROCM_U3_ENV",
                "R3_ROCM_ENV_PRECEDENCE",
                lambda s: s.replace('std::getenv("HERD_ROCM_U3_EXPERTS")', "nullptr"),
            ),
            MutantCase(
                "M06_MUSA_RESERVE_BEFORE_ROCM",
                "R3_ROCM_ENV_PRECEDENCE",
                lambda s: s.replace(
                    'const char* rv = std::getenv("HERD_ROCM_U4_RESERVE_MIB");\n    if (!rv) rv = std::getenv("HERD_MUSA_U4_RESERVE_MIB");',
                    'const char* rv = std::getenv("HERD_MUSA_U4_RESERVE_MIB");\n    if (!rv) rv = std::getenv("HERD_ROCM_U4_RESERVE_MIB");',
                ),
            ),
            MutantCase(
                "M07_DEFAULT_ON_UPLOAD_AS",
                "R4_DEFAULT_OFF_ZERO_REGRESSION",
                lambda s: s.replace("if (!imma_repack_active()) return original_upload_as(e);", "return 0;"),
            ),
            MutantCase(
                "M08_UNGATED_Q4_GR_FINISH",
                "R4_DEFAULT_OFF_ZERO_REGRESSION",
                lambda s: s.replace("if (!imma_repack_active()) { original_q4_gr_finish(e); return; }", "return;"),
            ),
            MutantCase(
                "M09_DUP_MUSA_FP32_IN_HIP",
                "R5_NO_DUPLICATE_FP32_SEAMS",
                lambda s: s.replace(
                    '#if defined(__MUSA_BUILD__)\n        {"_ZN6strata4poly8gemv_f32EPKfS2_PfiiiiPv"',
                    '#if defined(HERD_IMMA_REPACK_ENGINE)\n        {"_ZN6strata4poly8gemv_f32EPKfS2_PfiiiiPv"',
                ),
            ),
            MutantCase(
                "M10_MISSING_CORE_HOOK_MOE_ROUTER",
                "R6_THIRTEEN_CORE_QWEN4_HOOKS",
                lambda s: s.replace(
                    '        {"_ZN6strata4poly6Engine10moe_routerERKNS0_5LayerEi", "grouped-moe.musa-moe-router", herd::raw(&musa_moe_router), reinterpret_cast<void**>(&original_moe_router), Pad::compiler},\n',
                    "",
                ),
            ),
            MutantCase(
                "M11_QWEN4_CU_MISSING_PAD_COMPILER",
                "R7_QWEN4_CU_PAD_COMPILER",
                lambda s: s.replace(
                    'reinterpret_cast<void**>(&original_q4_mul_sigmoid_q8_1), Pad::compiler}',
                    'reinterpret_cast<void**>(&original_q4_mul_sigmoid_q8_1)}',
                ),
            ),
            MutantCase(
                "M12_HIP_LEAKS_TP2_LOOKUP",
                "R8_HIP_MUSA_ONLY_ISOLATION",
                lambda s: s.replace(
                    "if (!imma_repack_active()) return original_q4_lin_mixed(e);",
                    "if (!imma_repack_active()) return original_q4_lin_mixed(e);\n    (void)gm::tp2_lookup_dense(e);",
                ),
            ),
            MutantCase(
                "M13_DESTROY_NULLS_STREAM",
                "R9_ROCM_ENGINE_DESTROY_CLEANUP",
                lambda s: s.replace(
                    "original_musa_engine_destroy(e);",
                    "e->st_ = nullptr; original_musa_engine_destroy(e);",
                ),
            ),
            MutantCase(
                "M14_DESTROY_SKIPS_U4_EXPERTS_CLEAR",
                "R9_ROCM_ENGINE_DESTROY_CLEANUP",
                lambda s: s.replace("    gm::imma_clear_u4_experts(e);\n", ""),
            ),
            MutantCase(
                "M15_UNDECLARED_CROSS_TU_GM_CALL",
                "R11_CROSS_TU_GM_SYMBOL_CLOSURE",
                lambda s: s.replace(
                    "if (!imma_repack_active()) { original_q4_gr_read(e); return; }",
                    "if (!imma_repack_active()) { original_q4_gr_read(e); return; }\n    gm::q4_gr_norm_musa(e);",
                ),
            ),
        )

        for mc in mutants:
            with self.subTest(mutant=mc.name):
                mutated = mc.mutate(GOLDEN_SEAMS_CPP)
                self.assertNotEqual(mutated, GOLDEN_SEAMS_CPP, f"{mc.name}: mutation was a no-op")
                rules = {r for r, _ in run_full_audit(mutated, declared_gm=golden_gm, run_cpp=mc.run_cpp)}
                self.assertIn(
                    mc.expected_rule,
                    rules,
                    f"{mc.name} escaped! Expected {mc.expected_rule}, got {sorted(rules)}",
                )


if __name__ == "__main__":
    unittest.main()
