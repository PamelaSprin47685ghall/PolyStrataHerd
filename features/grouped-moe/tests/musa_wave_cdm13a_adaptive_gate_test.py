#!/usr/bin/env python3
"""Adversarial TDD RED / CCT + Live C++17 Env-Subprocess + Real C++20 History/SuffixDrafter
B=2 State-Machine + Meta-QA Suite for Wave CDM-13A Adaptive Suffix Gate.

Target specification (eliminating -11% regular-text regression from 26% false 3-gram matches
while preserving +30%..+35% speedup on repetitive workloads and 0-overhead when --lookup 0):

Ordered Requirements (N = 5, precedence preserved):
  R1_MIN_MATCH_ENV :
      - `features/grouped-moe/src/seams.cpp` parses `HERD_MUSA_B2_SUFFIX_MIN_MATCH`:
        unset / "" -> default `6`; valid decimal integer clamped strictly to `[3, 16]`;
        non-numeric / trailing-garbage string MUST NOT silently degenerate to `3` via `atoi`
        (must fall back to default `6` or fail-closed via stderr + `std::abort()`).
      - Constructs `History(min_match, 64, ctx_lim)` with
        `min_match = std::max(b2_lookup_val, b2_suffix_min_match_env)` so `--lookup 3` -> `6`,
        `--lookup 8` -> `8`, and `--lookup 0` disables suffix speculation completely.
  R2_ADAPTIVE_GATE_ENV_FAILCLOSED :
      - Parses `HERD_MUSA_B2_SUFFIX_GATE`:
        unset / "" / "1" -> `true`; "0" -> `false`;
        ANY other value ("2", "true", "false", "01", "10", "1 ", "-1", "abc") ->
        diagnostic message to `stderr` + `std::abort()` (fail-closed, verified by compiling
        and executing the real extracted C++ parser in subprocesses).
  R3_PER_SLOT_EMA_COOLDOWN :
      - `struct TikMtpSlot` owns per-slot independent gate state
        (`suffix_ema`, `suffix_miss_streak`, `suffix_cooldown` — naming-tolerant across
        equivalent identifiers); zero cross-slot mutable `static` gate state.
      - `extend_with_suffix` checks `gate_on && cooldown > 0` strictly BEFORE `propose_after`:
        decrements `cooldown` and returns `0` (zero lookup cost, keeps `wlen == 2` -> `DRW2`).
      - `emit_mtp_slot` updates gate state ONLY when `b2_suffix_mtp_ready && wlen >= 3`,
        computing suffix hits from `out_kept - 2` (`suf_acc = max(0, out_kept - 2)` / `out_kept > 2`,
        NEVER misclassifying MTP-only `out_kept == 2` as a suffix hit):
          * hit (`suf_acc > 0`): raises `ema`, resets `miss_streak = 0` and `cooldown = 0`.
          * miss (`suf_acc == 0`): decays `ema`, increments `miss_streak`, and trips a
            positive bounded cooldown (`1 <= cooldown <= 16`) when `streak >= 2 || ema < 0.35f`
            (bounded so phase-shifted workloads always probe and recover).
  R4_CCT_BEHAVIOR_SIM :
      - Extracts the ACTUAL live gate state/guard/update C++ blocks from `seams.cpp` and compiles
        them with real `features/batch-copy-draft/src/history.hpp` + upstream
        `third_party/upstream/engine/src/spec/suffix_drafter.cpp` (`g++ -O2 -std=c++20`)
        into a B=2 Tik-Tok simulator, executing a 14-row Constrained Combinatorial Testing
        matrix across 6 Algorithm-G axes (scenarios A-J, including dual heterogeneous witnesses
        E1/E2 + 6 negative controls proving old min_match=3, kept>=2 bug, both directions of
        shared-slot pollution, permanent lockout, and single-miss flapping are all caught).
  R5_META_QA :
      - 3 stylistically distinct compliant Goldens -> 0 false positives across static audit,
        compiled C++17 env subprocesses, AND real C++20 History/SuffixDrafter dynamic runs.
      - 17 single-fault adversarial mutants -> 100% deterministic kill rate by exact rule ID.
"""

from __future__ import annotations

import os
import pathlib
import re
import signal
import subprocess
import tempfile
import unittest
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
SRC_SEAMS = REPO_ROOT / "features" / "grouped-moe" / "src" / "seams.cpp"
HDR_HISTORY_DIR = REPO_ROOT / "features" / "batch-copy-draft" / "src"
UPSTREAM_INC = REPO_ROOT / "third_party" / "upstream" / "engine" / "include"
UPSTREAM_SUFFIX_CPP = (
    REPO_ROOT / "third_party" / "upstream" / "engine" / "src" / "spec" / "suffix_drafter.cpp"
)

ENV_MIN_MATCH = "HERD_MUSA_B2_SUFFIX_MIN_MATCH"
ENV_GATE = "HERD_MUSA_B2_SUFFIX_GATE"

ORDERED_REQS = (
    "R1_MIN_MATCH_ENV",
    "R2_ADAPTIVE_GATE_ENV_FAILCLOSED",
    "R3_PER_SLOT_EMA_COOLDOWN",
    "R4_CCT_BEHAVIOR_SIM",
    "R5_META_QA",
)


# =============================================================================
# 1. C++ Lexical & Brace-Balanced Extraction Utilities (zero-spaghetti, DRY)
# =============================================================================


def strip_cpp_comments(src: str) -> str:
    """Strip // and /* */ comments while preserving string/char literals and line structure."""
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
                i += 1
                if c == "\\" and i < n:
                    out.append(src[i])
                    i += 1
                elif c == q:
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


def find_matching(text: str, open_idx: int, open_ch: str, close_ch: str) -> int:
    """Return matching closing delimiter index, respecting string/char literals."""
    depth = 0
    i = open_idx
    n = len(text)
    while i < n:
        ch = text[i]
        if ch in ('"', "'"):
            q = ch
            i += 1
            while i < n:
                c = text[i]
                i += 1
                if c == "\\" and i < n:
                    i += 1
                elif c == q:
                    break
            continue
        if ch == open_ch:
            depth += 1
        elif ch == close_ch:
            depth -= 1
            if depth == 0:
                return i
        i += 1
    return -1


def extract_function_body(clean: str, fn_name: str) -> Optional[str]:
    """Return `{ ... }` body of C++ function definition `fn_name(...) { ... }`."""
    for m in re.finditer(rf"\b{re.escape(fn_name)}\s*\(", clean):
        cp = find_matching(clean, m.end() - 1, "(", ")")
        if cp < 0:
            continue
        j = cp + 1
        while j < len(clean):
            ws = re.match(r"\s*(?:const|noexcept(?:\s*\([^)]*\))?|override|final)\b", clean[j:])
            if ws:
                j += ws.end()
                continue
            if clean[j].isspace():
                j += 1
                continue
            break
        if j < len(clean) and clean[j] == "{":
            rb = find_matching(clean, j, "{", "}")
            if rb > j:
                return clean[j : rb + 1]
    return None


def extract_brace_block(clean: str, header_regex: str) -> Optional[str]:
    """Match a regex ending in `{` and return the balanced `{ ... }` block."""
    m = re.search(header_regex, clean, re.S)
    if not m:
        return None
    lb = m.end() - 1
    if clean[lb] != "{":
        lb = clean.find("{", m.start())
        if lb < 0:
            return None
    rb = find_matching(clean, lb, "{", "}")
    return clean[lb : rb + 1] if rb > lb else None


def extract_env_parser_body(clean: str, env_name: str) -> Optional[str]:
    """Extract the innermost callable C++ body (`{ ... }`) containing `getenv("<env_name>")`.

    Supports both:
      - IIFE lambda: `static const T var = []() noexcept -> T { ... }();`
      - Standalone helper: `static T helper_fn() noexcept { ... }`
    """
    m = re.search(rf'\b(?:std::)?getenv\s*\(\s*"{re.escape(env_name)}"\s*\)', clean)
    if not m:
        return None
    target = m.start()
    # Collect all enclosing `{ ... }` blocks around `target` from innermost to outermost.
    stack: List[int] = []
    enclosing: List[Tuple[int, int]] = []
    i = 0
    n = len(clean)
    while i < n:
        ch = clean[i]
        if ch in ('"', "'"):
            q = ch
            i += 1
            while i < n:
                c = clean[i]
                i += 1
                if c == "\\" and i < n:
                    i += 1
                elif c == q:
                    break
            continue
        if ch == "{":
            stack.append(i)
        elif ch == "}":
            if stack:
                lb = stack.pop()
                if lb < target < i:
                    enclosing.append((lb, i))
        i += 1

    # Innermost first (smallest span)
    enclosing.sort(key=lambda pair: pair[1] - pair[0])
    for lb, rb in enclosing:
        prefix = clean[max(0, lb - 160) : lb].rstrip()
        # Case 1: Lambda introducer `[...] (...) [noexcept] [-> T]`
        if re.search(
            r"\[[^\]]*\]\s*(?:\([^)]*\))?\s*(?:mutable\s+)?(?:noexcept\s*)?(?:->\s*[a-zA-Z0-9_:\s*&]+)?\Z",
            prefix,
        ):
            return clean[lb : rb + 1]
        # Case 2: Standalone function `... fn_name() [noexcept]` (not `if`/`for`/`while`/`switch`)
        if (
            re.search(r"\)\s*(?:const\s+)?(?:noexcept\s*)?\Z", prefix)
            and not re.search(r"\b(?:if|for|while|switch|catch)\s*\([^)]*\)\s*\Z", prefix)
        ):
            return clean[lb : rb + 1]
    return None


def _strip_inner_static_cache(body: str) -> str:
    """Ensure extracted helper body evaluates getenv fresh (not cached inside a nested static)."""
    return re.sub(r"\bstatic\s+(const\s+)?", r"\1", body)


# =============================================================================
# 2. Compiled C++17 Subprocess Verification for R1 & R2 Env Parsers
# =============================================================================


_ENV_CHECK_CACHE: Dict[Tuple[Optional[str], Optional[str]], List[str]] = {}


def run_compiled_env_parser_checks(clean_src: str) -> List[str]:
    """Compile the actual extracted R1 (`MIN_MATCH`) and R2 (`GATE`) C++ parsers with g++
    and verify exact runtime semantics across valid, boundary, and malformed env values.
    """
    mm_body = extract_env_parser_body(clean_src, ENV_MIN_MATCH)
    gate_body = extract_env_parser_body(clean_src, ENV_GATE)
    cache_key = (mm_body, gate_body)
    if cache_key in _ENV_CHECK_CACHE:
        return list(_ENV_CHECK_CACHE[cache_key])

    errs: List[str] = []
    if mm_body is None:
        errs.append(f"R1_MIN_MATCH_ENV_MISSING: `{ENV_MIN_MATCH}` parser not found in seams.cpp")
    if gate_body is None:
        errs.append(f"R2_GATE_ENV_MISSING: `{ENV_GATE}` parser not found in seams.cpp")
    if mm_body is None and gate_body is None:
        _ENV_CHECK_CACHE[cache_key] = list(errs)
        return errs

    mm_code = _strip_inner_static_cache(mm_body) if mm_body is not None else "{ return -999; }"
    gate_code = _strip_inner_static_cache(gate_body) if gate_body is not None else "{ return false; }"

    harness_cpp = f"""
#include <algorithm>
#include <cerrno>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <string_view>

static int eval_min_match() {mm_code}
static bool eval_gate() {gate_code}

int main(int argc, char** argv) {{
    if (argc < 2) return 2;
    if (std::strcmp(argv[1], "min_match") == 0) {{
        const int v = eval_min_match();
        std::printf("VAL=%d\\n", v);
        return 0;
    }}
    if (std::strcmp(argv[1], "gate") == 0) {{
        const bool g = eval_gate();
        std::printf("VAL=%d\\n", g ? 1 : 0);
        return 0;
    }}
    return 2;
}}
"""
    with tempfile.TemporaryDirectory(prefix="cdm13a_env_") as td:
        src_p = pathlib.Path(td) / "env_harness.cpp"
        bin_p = pathlib.Path(td) / "env_harness"
        src_p.write_text(harness_cpp, encoding="utf-8")
        comp = subprocess.run(
            ["g++", "-O0", "-std=c++17", str(src_p), "-o", str(bin_p)],
            capture_output=True,
            text=True,
            timeout=30,
        )
        if comp.returncode != 0:
            errs.append(
                f"R1_R2_ENV_HARNESS_COMPILE_FAIL: extracted env parsers failed to compile:\n{comp.stderr[:600]}"
            )
            return errs

        def invoke(mode: str, env_key: str, env_val: Optional[str]) -> subprocess.CompletedProcess:
            env = {k: v for k, v in os.environ.items() if not k.startswith("HERD_")}
            if env_val is not None:
                env[env_key] = env_val
            return subprocess.run(
                [str(bin_p), mode],
                env=env,
                capture_output=True,
                text=True,
                timeout=10,
            )

        # --- R1: HERD_MUSA_B2_SUFFIX_MIN_MATCH runtime matrix ---
        if mm_body is not None:
            valid_mm_cases: Sequence[Tuple[str, Optional[str], int]] = (
                ("unset", None, 6),
                ("empty", "", 6),
                ("eq3", "3", 3),
                ("eq6", "6", 6),
                ("eq10", "10", 10),
                ("eq16", "16", 16),
                ("below_0", "0", 3),
                ("below_2", "2", 3),
                ("below_neg", "-5", 3),
                ("above_17", "17", 16),
                ("above_999", "999", 16),
                ("overflow_pos", "999999999999999999999999999", 16),
                ("overflow_neg", "-999999999999999999999999999", 3),
            )
            for tag, raw, expected in valid_mm_cases:
                r = invoke("min_match", ENV_MIN_MATCH, raw)
                if r.returncode != 0:
                    errs.append(
                        f"R1_MIN_MATCH_CRASH[{tag}={raw!r}]: unexpected rc={r.returncode} stderr={r.stderr.strip()!r}"
                    )
                    continue
                m_val = re.search(r"VAL=(-?\d+)", r.stdout)
                got = int(m_val.group(1)) if m_val else None
                if got != expected:
                    errs.append(
                        f"R1_MIN_MATCH_VALUE[{tag}={raw!r}]: expected {expected}, got {got}"
                    )

            # Malformed / trailing-garbage inputs: MUST NOT silently parse prefix (`0bad`->3, `0x10`->3,
            # `3xyz`->3, `12abc`->12) or degenerate via atoi("abc")==0 -> 3!
            # Legal contract allows either clean fallback to default 6 OR fail-closed abort() with stderr.
            malformed_mm_cases: Sequence[Tuple[str, str]] = (
                ("alpha", "abc"),
                ("zero_bad", "0bad"),
                ("hex_prefix", "0x10"),
                ("trail_3", "3xyz"),
                ("trail_12", "12abc"),
                ("trail_space", "4 "),
                ("space_only", "   "),
            )
            for tag, raw in malformed_mm_cases:
                r = invoke("min_match", ENV_MIN_MATCH, raw)
                if r.returncode == 0:
                    m_val = re.search(r"VAL=(-?\d+)", r.stdout)
                    got = int(m_val.group(1)) if m_val else None
                    if got != 6:
                        errs.append(
                            f"R1_MIN_MATCH_INVALID[{tag}={raw!r}]: malformed input returned {got} "
                            "(must reject trailing/non-decimal garbage via `*end != '\\0'` and either "
                            "fall back to default 6 or fail-closed abort with stderr; NEVER silently parse/clamp!)"
                        )
                else:
                    if not r.stderr.strip():
                        errs.append(
                            f"R1_MIN_MATCH_ABORT_NO_STDERR[{tag}={raw!r}]: aborted without stderr diagnostic"
                        )

        # --- R2: HERD_MUSA_B2_SUFFIX_GATE fail-closed runtime matrix ---
        if gate_body is not None:
            valid_gate_cases: Sequence[Tuple[str, Optional[str], int]] = (
                ("unset", None, 1),
                ("empty", "", 1),
                ("one", "1", 1),
                ("zero", "0", 0),
            )
            for tag, raw, expected in valid_gate_cases:
                r = invoke("gate", ENV_GATE, raw)
                if r.returncode != 0:
                    errs.append(
                        f"R2_GATE_VALID_FAILED[{tag}={raw!r}]: expected rc=0 VAL={expected}, got rc={r.returncode} stderr={r.stderr.strip()!r}"
                    )
                    continue
                m_val = re.search(r"VAL=(\d+)", r.stdout)
                got = int(m_val.group(1)) if m_val else None
                if got != expected:
                    errs.append(
                        f"R2_GATE_VALUE[{tag}={raw!r}]: expected {expected}, got {got}"
                    )

            invalid_gate_cases: Sequence[Tuple[str, str]] = (
                ("two", "2"),
                ("neg1", "-1"),
                ("true_str", "true"),
                ("false_str", "false"),
                ("yes_str", "yes"),
                ("no_str", "no"),
                ("zero_one", "01"),
                ("one_zero", "10"),
                ("trail_space", "1 "),
                ("lead_space_1", " 1"),
                ("lead_space_0", " 0"),
                ("alpha", "abc"),
            )
            for tag, raw in invalid_gate_cases:
                r = invoke("gate", ENV_GATE, raw)
                if r.returncode == 0:
                    errs.append(
                        f"R2_GATE_FAILCLOSED[{tag}={raw!r}]: invalid env exited 0 ({r.stdout.strip()!r}) instead of std::abort()"
                    )
                else:
                    if not r.stderr.strip():
                        errs.append(
                            f"R2_GATE_ABORT_NO_STDERR[{tag}={raw!r}]: aborted without stderr diagnostic"
                        )
                    # Check it actually aborted via SIGABRT (rc == -6 on POSIX) or non-zero exit
                    if r.returncode > 0 and r.returncode != 128 + signal.SIGABRT:
                        errs.append(
                            f"R2_GATE_NOT_SIGABRT[{tag}={raw!r}]: expected std::abort() (SIGABRT), got exit code {r.returncode}"
                        )
    _ENV_CHECK_CACHE[cache_key] = list(errs)
    return errs


# =============================================================================
# 3. Semantic Static Structural Auditors for R1 / R2 / R3
# =============================================================================


def audit_r1_min_match_wiring(clean_src: str) -> List[str]:
    """Verify `min_match = std::max(b2_lookup_val, <min_match_env>)` feeds `History(...)`."""
    errs: List[str] = []
    fn_body = extract_function_body(clean_src, "musa_sym_pp_bgen_mtp_tiktok")
    if fn_body is None:
        return ["R1_TIKTOK_FN_MISSING: musa_sym_pp_bgen_mtp_tiktok not found"]

    if f'"{ENV_MIN_MATCH}"' not in clean_src:
        errs.append(f"R1_MIN_MATCH_ENV_MISSING: `{ENV_MIN_MATCH}` not referenced")
        return errs

    # Identify variable or helper name carrying the min_match env result inside musa_sym_pp_bgen_mtp_tiktok
    mm_tokens: List[str] = []
    for m in re.finditer(
        rf"\b([a-zA-Z_]\w*min_match\w*)\b",
        fn_body,
    ):
        tok = m.group(1)
        if tok not in mm_tokens and tok != "min_match":
            mm_tokens.append(tok)

    # Check History construction uses std::max(b2_lookup_val, <env_var_or_helper>)
    # Explicitly reject hardcoded `std::max(b2_lookup_val, 3)` or omitting `b2_lookup_val`.
    m_mm = re.search(r"\bconst\s+int\s+min_match\s*=\s*([^;]+);", fn_body)
    if m_mm is None:
        # Also tolerate inline `emplace(std::max(...), 64, ctx_lim)`
        m_emp = re.search(r"\.emplace\s*\(\s*([^,]+),\s*64\s*,", fn_body)
        mm_expr = m_emp.group(1).strip() if m_emp else ""
    else:
        mm_expr = m_mm.group(1).strip()

    if not mm_expr:
        errs.append("R1_HISTORY_MIN_MATCH_MISSING: cannot locate `min_match` expression passed to History")
        return errs

    has_lookup = bool(re.search(r"\b[a-zA-Z_]\w*lookup\w*\b", mm_expr))
    has_env_ref = bool(
        any(re.search(rf"\b{re.escape(t)}\b", mm_expr) for t in mm_tokens)
        or re.search(r"\b\w*suffix_min_match\w*\b", mm_expr)
    )
    has_max = bool(re.search(r"\bstd::max\b|\bmax\s*\(|\?", mm_expr))
    if re.search(r"std::max\s*(?:<[^>]+>)?\s*\(\s*\w*lookup\w*\s*,\s*3\s*\)", mm_expr):
        errs.append(
            f"R1_MIN_MATCH_HARDCODED_3: History min_match still hardcodes 3 (`{mm_expr}`)"
        )
    elif not (has_lookup and has_env_ref and has_max):
        errs.append(
            f"R1_MIN_MATCH_CLI_MAX_BROKEN: History min_match (`{mm_expr}`) must combine "
            "CLI `lookup` and `HERD_MUSA_B2_SUFFIX_MIN_MATCH` via `std::max(lookup, env_min_match)`"
        )
    return errs


def audit_r3_per_slot_ema_cooldown(clean_src: str) -> List[str]:
    """Audit per-slot TikMtpSlot gate state, pre-propose cooldown short-circuit,
    wlen>=3 & out_kept-2 update semantics, hit reset, and bounded cooldown (<=16).
    """
    errs: List[str] = []
    fn_body = extract_function_body(clean_src, "musa_sym_pp_bgen_mtp_tiktok")
    if fn_body is None:
        return ["R3_TIKTOK_FN_MISSING: musa_sym_pp_bgen_mtp_tiktok not found"]

    # 1) struct TikMtpSlot must own per-slot EMA, miss_streak, and cooldown fields
    slot_blk = extract_brace_block(fn_body, r"\bstruct\s+TikMtpSlot\s*\{")
    if not slot_blk:
        return ["R3_TIKSLOT_MISSING: struct TikMtpSlot not found"]

    ema_m = re.search(
        r"\b(?:float|double)\s+((?:suffix|suf)_\w*(?:ema|rate|acc)\w*|ema_(?:suffix|suf)\w*)\b",
        slot_blk,
    )
    streak_m = re.search(
        r"\b(?:int|int32_t|uint32_t)\s+((?:suffix|suf)_\w*(?:miss|fail|streak)\w*|(?:miss|fail)_streak)\b",
        slot_blk,
    )
    cd_m = re.search(
        r"\b(?:int|int32_t|uint32_t)\s+((?:suffix|suf)_\w*(?:cool|cd|skip|pause|backoff)\w*|cooldown)\b",
        slot_blk,
    )
    if not ema_m:
        errs.append("R3_SLOT_EMA_FIELD_MISSING: TikMtpSlot missing per-slot `suffix_ema` float field")
    if not streak_m:
        errs.append("R3_SLOT_STREAK_FIELD_MISSING: TikMtpSlot missing per-slot `suffix_miss_streak` int field")
    if not cd_m:
        errs.append("R3_SLOT_COOLDOWN_FIELD_MISSING: TikMtpSlot missing per-slot `suffix_cooldown` int field")

    if errs:
        return errs

    ema_f = ema_m.group(1)
    streak_f = streak_m.group(1)
    cd_f = cd_m.group(1)

    # 2) Forbid mutable cross-slot `static` gate state anywhere inside musa_sym_pp_bgen_mtp_tiktok
    for sm in re.finditer(
        r"\bstatic\s+(?!const\b|constexpr\b)(?:float|double|int|int32_t|uint32_t|bool)\s+(\w+)",
        fn_body,
    ):
        vname = sm.group(1)
        if re.search(r"suf|suffix|cool|streak|ema|gate", vname, re.I):
            errs.append(
                f"R3_SHARED_STATIC_STATE: forbidden mutable `static` gate variable `{vname}` "
                "(state must be per-slot inside `TikMtpSlot`)"
            )

    # 3) Audit `extend_with_suffix`: gate-guarded cooldown check + decrement + return 0 BEFORE propose_after
    ext_blk = extract_brace_block(fn_body, r"\bauto\s+extend_with_suffix\s*=\s*\[[^\]]*\]\s*\([^)]*\)\s*(?:->\s*[^{]+)?\{")
    if not ext_blk:
        errs.append("R3_EXTEND_LAMBDA_MISSING: `extend_with_suffix` lambda not found")
    else:
        prop_pos = ext_blk.find("propose_after")
        if prop_pos < 0:
            errs.append("R3_EXTEND_NO_PROPOSE: `propose_after` not found in `extend_with_suffix`")
        else:
            pre_prop = ext_blk[:prop_pos]
            cd_pat = re.escape(cd_f)
            # Check gate + cooldown > 0 guard BEFORE propose_after
            has_cd_guard = bool(
                re.search(rf"\b{cd_pat}\s*>\s*0\b", pre_prop)
            )
            has_gate_in_pre = bool(
                re.search(r"\b\w*gate\w*\b", pre_prop)
            )
            if not has_cd_guard:
                errs.append(
                    f"R3_COOLDOWN_BEFORE_PROPOSE_MISSING: `extend_with_suffix` must check "
                    f"`{cd_f} > 0` strictly BEFORE `propose_after`"
                )
            elif not has_gate_in_pre:
                errs.append(
                    "R3_COOLDOWN_NOT_GATED: cooldown short-circuit in `extend_with_suffix` "
                    f"must respect `{ENV_GATE}` enable flag"
                )
            else:
                # Find the balanced `if (...)` block whose condition contains `cd_f > 0`
                # (handling nested parentheses such as `S[size_t(idx)].suffix_cooldown > 0`).
                cd_stmt_area = ""
                for im in re.finditer(r"\bif\s*\(", pre_prop):
                    cp = find_matching(pre_prop, im.end() - 1, "(", ")")
                    if cp < 0:
                        continue
                    cond_s = pre_prop[im.end() : cp]
                    if re.search(rf"\b{cd_pat}\s*>\s*0\b", cond_s):
                        after = pre_prop[cp + 1 :].lstrip()
                        if after.startswith("{"):
                            rb = find_matching(after, 0, "{", "}")
                            cd_stmt_area = after[: rb + 1] if rb > 0 else after[:240]
                        else:
                            semi = after.find(";")
                            cd_stmt_area = after[: semi + 1] if semi >= 0 else after[:120]
                        break
                has_dec = bool(
                    re.search(
                        rf"(?:--\s*[\w\[\]\(\)\.\->]*\b{cd_pat}\b|\b{cd_pat}\s*--|\b{cd_pat}\s*-=\s*1\b|\b{cd_pat}\s*=\s*[\w\[\]\(\)\.\->]*\b{cd_pat}\s*-\s*1\b)",
                        cd_stmt_area,
                    )
                )
                has_ret0 = bool(re.search(r"\breturn\s+0\s*;", cd_stmt_area))
                if not has_dec:
                    errs.append(
                        f"R3_COOLDOWN_NO_DECREMENT: cooldown branch in `extend_with_suffix` "
                        f"must decrement `{cd_f}` before returning 0 (otherwise permanent lockout!)"
                    )
                if not has_ret0:
                    errs.append(
                        "R3_COOLDOWN_NO_RETURN0: cooldown branch in `extend_with_suffix` "
                        "must `return 0;` without calling `propose_after`"
                    )

    # 4) Audit `emit_mtp_slot`: wlen>=3 guard, out_kept-2 hit/miss split, reset on hit, bounded cooldown <= 16
    emit_blk = extract_brace_block(fn_body, r"\bauto\s+emit_mtp_slot\s*=\s*\[[^\]]*\]\s*\([^)]*\)\s*\{")
    if not emit_blk:
        errs.append("R3_EMIT_LAMBDA_MISSING: `emit_mtp_slot` lambda not found")
        return errs

    # Locate the outermost `if (...) { ... } [else { ... }]` inside `emit_mtp_slot` that covers
    # the full suffix gate update (including pre-declarations like `const int suf_acc = max(0, out_kept - 2);`
    # AND both hit/miss arms), excluding unrelated outer blocks (`b2_wlen3_ready`, `ema_acc`, `h_picks_`).
    ema_pat = re.escape(ema_f)
    streak_pat = re.escape(streak_f)
    cd_pat = re.escape(cd_f)

    cand_blks: List[Tuple[int, int, str, str]] = []  # (start, end, cond, full_stmt)
    for im in re.finditer(r"\bif\s*\(", emit_blk):
        cp = find_matching(emit_blk, im.end() - 1, "(", ")")
        if cp < 0:
            continue
        cond = emit_blk[im.end() : cp]
        j = cp + 1
        while j < len(emit_blk) and emit_blk[j].isspace():
            j += 1
        if j < len(emit_blk) and emit_blk[j] == "{":
            rb = find_matching(emit_blk, j, "{", "}")
            if rb > j:
                end_pos = rb + 1
                k = end_pos
                while k < len(emit_blk) and emit_blk[k].isspace():
                    k += 1
                if emit_blk[k:].startswith("else"):
                    k2 = k + 4
                    while k2 < len(emit_blk) and emit_blk[k2].isspace():
                        k2 += 1
                    if k2 < len(emit_blk) and emit_blk[k2] == "{":
                        rb2 = find_matching(emit_blk, k2, "{", "}")
                        if rb2 > k2:
                            end_pos = rb2 + 1
                full_stmt = emit_blk[im.start() : end_pos]
                if (
                    re.search(rf"\b{ema_pat}\b", full_stmt)
                    and re.search(rf"\b{streak_pat}\b", full_stmt)
                    and re.search(rf"\b{cd_pat}\b", full_stmt)
                    and not re.search(r"\bb2_wlen3_ready\b|\bema_acc\b|\bh_picks_\b", full_stmt)
                ):
                    cand_blks.append((im.start(), end_pos, cond, full_stmt))

    if not cand_blks:
        errs.append(
            f"R3_EMIT_GATE_UPDATE_MISSING: `emit_mtp_slot` missing conditional block updating "
            f"`{ema_f}`, `{streak_f}`, and `{cd_f}`"
        )
        return errs

    # Select the outermost suffix-gate block (largest span among filtered candidates) so pre-branch
    # `suf_acc = std::max(0, out_kept - 2)` declarations and outer `wlen >= 3` guards are included whole!
    chosen = max(cand_blks, key=lambda c: len(c[3]))
    ch_start, ch_end, gate_upd_cond, gate_upd_blk = chosen

    enclosing_conds: List[str] = [gate_upd_cond]
    for c_start, c_end, c_cond, _ in cand_blks:
        if c_start < ch_start and c_end >= ch_end:
            enclosing_conds.append(c_cond)

    # 4a) Guard must require wlen >= 3 (or wlen > 2) so normal wlen==2 DRW2 beats never corrupt suffix gate!
    has_wlen3_guard = any(
        re.search(r"\bwlen\s*(?:>=\s*3|>\s*2)\b", c) for c in enclosing_conds
    )
    if not has_wlen3_guard:
        errs.append(
            f"R3_EMIT_MISSING_WLEN3_GUARD: suffix gate update in `emit_mtp_slot` must be guarded by "
            f"`wlen >= 3` (or `wlen > 2`); enclosing_conds={enclosing_conds!r}"
        )

    # 4b) Hit/miss distinction MUST subtract MTP's 2 base tokens (`out_kept - 2` / `out_kept > 2` / `out_kept >= 3`),
    # NEVER treat `out_kept >= 2` as a suffix hit!
    has_bad_kept2 = bool(
        re.search(r"\bout_kept\s*>=\s*2\b", gate_upd_blk)
        and not re.search(r"\bout_kept\s*-\s*2\b|\bout_kept\s*>\s*2\b|\bout_kept\s*>=\s*3\b", gate_upd_blk)
    )
    has_good_suf_acc = bool(
        re.search(r"\bout_kept\s*-\s*2\b|\bout_kept\s*>\s*2\b|\bout_kept\s*>=\s*3\b", gate_upd_blk)
    )
    if has_bad_kept2 or not has_good_suf_acc:
        errs.append(
            "R3_EMIT_BAD_HIT_CRITERION: suffix hit must measure `out_kept - 2 > 0` (`out_kept > 2` / `out_kept >= 3`), "
            "NEVER `out_kept >= 2` (MTP step-1 alone is not a suffix hit!)"
        )

    # 4c) Hit branch must reset both `miss_streak = 0` and `cooldown = 0`
    if not re.search(rf"\b{streak_pat}\s*=\s*0\s*;", gate_upd_blk):
        errs.append(f"R3_EMIT_NO_STREAK_RESET: hit branch must reset `{streak_f} = 0;`")
    if not re.search(rf"\b{cd_pat}\s*=\s*0\s*;", gate_upd_blk):
        errs.append(f"R3_EMIT_NO_COOLDOWN_RESET: hit branch must reset `{cd_f} = 0;`")

    # 4d) Miss branch must increment streak, decay EMA, check trip condition (streak >= 2 or ema < thr),
    # and set a positive bounded cooldown <= 16.
    has_streak_inc = bool(
        re.search(
            rf"(?:\+\+\s*[\w\.\->]*\b{streak_pat}\b|\b{streak_pat}\s*\+\+|\b{streak_pat}\s*\+=\s*1\b)",
            gate_upd_blk,
        )
    )
    if not has_streak_inc:
        errs.append(f"R3_EMIT_NO_STREAK_INC: miss branch must increment `{streak_f}`")

    has_trip_cond = bool(
        re.search(rf"\b{streak_pat}\s*(?:>=\s*2|>\s*1)\b", gate_upd_blk)
        or re.search(rf"\b{ema_pat}\s*<=?\s*0\.\d+f?\b", gate_upd_blk)
    )
    if not has_trip_cond:
        errs.append(
            f"R3_EMIT_NO_TRIP_COND: miss branch missing trip condition (`{streak_f} >= 2` / `{ema_f} < thr`)"
        )

    # Inspect all non-zero assignments to `cd_f` inside `gate_upd_blk` and verify bounded in [1, 16]
    cd_assigns = [
        m.group(1).strip()
        for m in re.finditer(rf"\b{cd_pat}\s*=\s*([^;]+);", gate_upd_blk)
        if m.group(1).strip() != "0"
    ]
    if not cd_assigns:
        errs.append(f"R3_EMIT_NO_COOLDOWN_SET: miss trip branch never assigns positive `{cd_f}`")
    else:
        for rhs in cd_assigns:
            err_msg = _audit_cooldown_rhs(cd_f, rhs)
            if err_msg:
                errs.append(err_msg)

    return errs


def _split_top_level_args(arg_str: str) -> List[str]:
    """Split a C++ argument list on top-level commas, respecting parentheses/brackets/braces
    (intentionally ignores `<`/`>` so shift operators like `4 << shift` never corrupt depth).
    """
    parts: List[str] = []
    depth = 0
    start = 0
    for idx, ch in enumerate(arg_str):
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth = max(0, depth - 1)
        elif ch == "," and depth == 0:
            parts.append(arg_str[start:idx].strip())
            start = idx + 1
    tail = arg_str[start:].strip()
    if tail:
        parts.append(tail)
    return parts


def _audit_cooldown_rhs(cd_f: str, rhs: str) -> Optional[str]:
    """Verify cooldown assignment RHS has an explicit static upper bound in [1, 16].
    Accepts commutative `std::min(cap, expr)` and `std::min(expr, cap)`, `std::clamp(expr, lo, cap)`,
    constants, and shift/mul-free pure-integer ternaries.
    """
    # Strip outer redundant parens
    s = rhs.strip()
    while s.startswith("(") and find_matching(s, 0, "(", ")") == len(s) - 1:
        s = s[1:-1].strip()

    # 1) Plain non-negative integer constant
    m_const = re.fullmatch(r"(\d+)", s)
    if m_const:
        cap = int(m_const.group(1))
        if cap < 1 or cap > 16:
            return f"R3_COOLDOWN_OUT_OF_BOUNDS: `{cd_f} = {rhs}` constant={cap} must be in [1, 16]"
        return None

    # 2) Commutative `std::min(?:<T>)?(a, b)`
    m_min = re.match(r"^(?:std::)?min\s*(?:<[^>]+>)?\s*\(", s)
    if m_min:
        lp = m_min.end() - 1
        rp = find_matching(s, lp, "(", ")")
        if rp == len(s) - 1:
            args = _split_top_level_args(s[lp + 1 : rp])
            if len(args) == 2:
                const_caps = [int(a) for a in args if re.fullmatch(r"\d+", a)]
                if const_caps:
                    cap = min(const_caps)
                    if cap < 1 or cap > 16:
                        return f"R3_COOLDOWN_OUT_OF_BOUNDS: `{cd_f} = {rhs}` cap={cap} must be in [1, 16]"
                    return None

    # 3) `std::clamp(?:<T>)?(expr, lo, hi)`
    m_clamp = re.match(r"^(?:std::)?clamp\s*(?:<[^>]+>)?\s*\(", s)
    if m_clamp:
        lp = m_clamp.end() - 1
        rp = find_matching(s, lp, "(", ")")
        if rp == len(s) - 1:
            args = _split_top_level_args(s[lp + 1 : rp])
            if len(args) == 3 and re.fullmatch(r"\d+", args[2]):
                cap = int(args[2])
                if cap < 1 or cap > 16:
                    return f"R3_COOLDOWN_OUT_OF_BOUNDS: `{cd_f} = {rhs}` cap={cap} must be in [1, 16]"
                return None

    # 4) Pure-integer ternary (no shift or multiplication)
    m_tern = re.findall(r"(?:\?|:)\s*(\d+)\b", s)
    if m_tern and not re.search(r"<<|\*", s):
        caps = [int(x) for x in m_tern]
        if max(caps) > 16 or max(caps) < 1:
            return f"R3_COOLDOWN_OUT_OF_BOUNDS: `{cd_f} = {rhs}` ternary values {caps} exceed [1, 16]"
        return None

    return (
        f"R3_COOLDOWN_UNBOUNDED: `{cd_f} = {rhs}` lacks explicit static upper bound <= 16 "
        "(use constant in [1, 16], `std::min(cap, expr)` / `std::min(expr, cap)`, or `std::clamp(..., lo, cap)` with cap <= 16)"
    )


@dataclass(frozen=True)
class LiveGateSpec:
    """Extracted real C++ gate state declarations & control blocks from seams.cpp (or a Golden)."""

    ema_field: str
    streak_field: str
    cd_field: str
    ema_decl: str
    streak_decl: str
    cd_decl: str
    cd_guard_stmt: str
    gate_upd_stmt: str
    gate_vars: Tuple[str, ...]
    ready_vars: Tuple[str, ...]
    slot_ref_var: str


def extract_live_gate_spec(clean_src: str) -> Optional[LiveGateSpec]:
    """Extract the real per-slot gate fields, `extend_with_suffix` cooldown guard, and
    `emit_mtp_slot` update block so the C++20 History/SuffixDrafter simulator runs the
    ACTUAL C++ implementation rather than a synthetic mirror!
    """
    fn_body = extract_function_body(clean_src, "musa_sym_pp_bgen_mtp_tiktok")
    if not fn_body:
        return None
    slot_blk = extract_brace_block(fn_body, r"\bstruct\s+TikMtpSlot\s*\{")
    if not slot_blk:
        return None

    ema_m = re.search(
        r"((?:float|double)\s+((?:suffix|suf)_\w*(?:ema|rate|acc)\w*|ema_(?:suffix|suf)\w*)\s*[^;]*;)",
        slot_blk,
    )
    streak_m = re.search(
        r"((?:int|int32_t|uint32_t)\s+((?:suffix|suf)_\w*(?:miss|fail|streak)\w*|(?:miss|fail)_streak)\s*[^;]*;)",
        slot_blk,
    )
    cd_m = re.search(
        r"((?:int|int32_t|uint32_t)\s+((?:suffix|suf)_\w*(?:cool|cd|skip|pause|backoff)\w*|cooldown)\s*[^;]*;)",
        slot_blk,
    )
    if not (ema_m and streak_m and cd_m):
        return None

    ema_decl, ema_f = ema_m.group(1).strip(), ema_m.group(2)
    streak_decl, streak_f = streak_m.group(1).strip(), streak_m.group(2)
    cd_decl, cd_f = cd_m.group(1).strip(), cd_m.group(2)
    ema_pat, streak_pat, cd_pat = re.escape(ema_f), re.escape(streak_f), re.escape(cd_f)

    # Extract outermost `if (...) { ... }` in extend_with_suffix before propose_after containing `cd_f > 0`
    ext_blk = extract_brace_block(fn_body, r"\bauto\s+extend_with_suffix\s*=\s*\[[^\]]*\]\s*\([^)]*\)\s*(?:->\s*[^{]+)?\{")
    if not ext_blk:
        return None
    prop_pos = ext_blk.find("propose_after")
    if prop_pos < 0:
        return None
    pre_prop = ext_blk[:prop_pos]
    cd_guards: List[Tuple[int, int, str]] = []
    for im in re.finditer(r"\bif\s*\(", pre_prop):
        cp = find_matching(pre_prop, im.end() - 1, "(", ")")
        if cp < 0:
            continue
        j = cp + 1
        while j < len(pre_prop) and pre_prop[j].isspace():
            j += 1
        if j < len(pre_prop) and pre_prop[j] == "{":
            rb = find_matching(pre_prop, j, "{", "}")
            if rb > j:
                stmt = pre_prop[im.start() : rb + 1]
                if re.search(rf"\b{cd_pat}\s*>\s*0\b", stmt):
                    cd_guards.append((im.start(), rb + 1, stmt))
        else:
            semi = pre_prop.find(";", j)
            if semi >= 0:
                stmt = pre_prop[im.start() : semi + 1]
                if re.search(rf"\b{cd_pat}\s*>\s*0\b", stmt):
                    cd_guards.append((im.start(), semi + 1, stmt))
    if not cd_guards:
        return None
    cd_guard_stmt = max(cd_guards, key=lambda x: len(x[2]))[2]

    # Extract outermost suffix gate update block in emit_mtp_slot
    emit_blk = extract_brace_block(fn_body, r"\bauto\s+emit_mtp_slot\s*=\s*\[[^\]]*\]\s*\([^)]*\)\s*\{")
    if not emit_blk:
        return None
    m_ref = re.search(r"\bauto&\s+(\w+)\s*=\s*S\[", emit_blk)
    slot_ref_var = m_ref.group(1) if m_ref else "slot_st"

    cand_blks: List[Tuple[int, int, str]] = []
    for im in re.finditer(r"\bif\s*\(", emit_blk):
        cp = find_matching(emit_blk, im.end() - 1, "(", ")")
        if cp < 0:
            continue
        j = cp + 1
        while j < len(emit_blk) and emit_blk[j].isspace():
            j += 1
        if j < len(emit_blk) and emit_blk[j] == "{":
            rb = find_matching(emit_blk, j, "{", "}")
            if rb > j:
                end_pos = rb + 1
                k = end_pos
                while k < len(emit_blk) and emit_blk[k].isspace():
                    k += 1
                if emit_blk[k:].startswith("else"):
                    k2 = k + 4
                    while k2 < len(emit_blk) and emit_blk[k2].isspace():
                        k2 += 1
                    if k2 < len(emit_blk) and emit_blk[k2] == "{":
                        rb2 = find_matching(emit_blk, k2, "{", "}")
                        if rb2 > k2:
                            end_pos = rb2 + 1
                stmt = emit_blk[im.start() : end_pos]
                if (
                    re.search(rf"\b{ema_pat}\b", stmt)
                    and re.search(rf"\b{streak_pat}\b", stmt)
                    and re.search(rf"\b{cd_pat}\b", stmt)
                    and not re.search(r"\bb2_wlen3_ready\b|\bema_acc\b|\bh_picks_\b", stmt)
                ):
                    cand_blks.append((im.start(), end_pos, stmt))
    if not cand_blks:
        return None
    gate_upd_stmt = max(cand_blks, key=lambda x: len(x[2]))[2]

    combined = cd_guard_stmt + "\n" + gate_upd_stmt
    gate_vars = tuple(
        sorted(
            v
            for v in set(re.findall(r"(?<![.\->])\b([a-zA-Z_]\w*gate\w*)\b", combined))
            if v != "gate_on"
        )
    )
    ready_vars = tuple(
        sorted(
            v
            for v in set(re.findall(r"(?<![.\->])\b([a-zA-Z_]\w*ready\w*)\b", combined))
            if v != "ready"
        )
    )
    return LiveGateSpec(
        ema_field=ema_f,
        streak_field=streak_f,
        cd_field=cd_f,
        ema_decl=ema_decl,
        streak_decl=streak_decl,
        cd_decl=cd_decl,
        cd_guard_stmt=cd_guard_stmt,
        gate_upd_stmt=gate_upd_stmt,
        gate_vars=gate_vars,
        ready_vars=ready_vars,
        slot_ref_var=slot_ref_var,
    )


def audit_all_static_and_env(src: str) -> List[str]:
    clean = strip_cpp_comments(src)
    errs: List[str] = []
    errs.extend(audit_r1_min_match_wiring(clean))
    errs.extend(audit_r3_per_slot_ema_cooldown(clean))
    errs.extend(run_compiled_env_parser_checks(clean))
    return errs


# =============================================================================
# 4. R4: Real C++20 `History` + `SuffixDrafter` B=2 State-Machine Simulator
#    (Algorithm G 6-axis CCT matrix covering adversarial scenarios A-F + controls)
# =============================================================================


def render_cpp20_sim_source(live_spec: Optional[LiveGateSpec] = None) -> str:
    """Render C++20 B=2 Tik-Tok simulator compiling real `history.hpp` + upstream `suffix_drafter.cpp`.

    When `live_spec` is provided, embeds the ACTUAL extracted C++ per-slot gate fields,
    `extend_with_suffix` cooldown guard, and `emit_mtp_slot` update block from `seams.cpp`
    (or a Golden) directly into the simulation loop.
    When `live_spec` is None, renders the fault-injectable reference simulator for negative controls.
    """
    if live_spec is not None:
        slot_gate_decls = (
            f"        {live_spec.ema_decl}\n"
            f"        {live_spec.streak_decl}\n"
            f"        {live_spec.cd_decl}\n"
        )
        gate_bindings = "\n".join(
            f"    const bool {v} = gate_on; (void){v};" for v in live_spec.gate_vars
        )
        ready_bindings = "\n".join(
            f"    const bool {v} = ready; (void){v};" for v in live_spec.ready_vars
        )
        extend_cd_code = f"""        {{
            {live_spec.cd_guard_stmt}
        }}"""
        emit_gate_code = f"""        {{
            const int idx = cur; (void)idx;
            auto& {live_spec.slot_ref_var} = S[size_t(cur)]; (void){live_spec.slot_ref_var};
            const int out_kept = kept; (void)out_kept;
            {live_spec.gate_upd_stmt}
            st.max_cd_seen = std::max(st.max_cd_seen, int(st.{live_spec.cd_field}));
            st.min_ema_seen = std::min(st.min_ema_seen, float(st.{live_spec.ema_field}));
            st.max_ema_seen = std::max(st.max_ema_seen, float(st.{live_spec.ema_field}));
        }}"""
    else:
        slot_gate_decls = (
            "        float suffix_ema = 0.50f;\n"
            "        int suffix_miss_streak = 0;\n"
            "        int suffix_cooldown = 0;\n"
        )
        gate_bindings = ""
        ready_bindings = ""
        extend_cd_code = """        {
            int& cd_ref = cfg.bug_shared_cooldown ? shared_cd : S[size_t(idx)].suffix_cooldown;
            if (gate_on && cd_ref > 0) {
                if (!cfg.bug_unbounded_lockout) --cd_ref;
                return 0;
            }
        }"""
        emit_gate_code = """        if (ready && gate_on && wlen_cur >= 3) {
            const int suf_off = wlen_cur - 2;
            const int suf_acc = cfg.bug_kept2_is_hit ? std::max(0, kept - 1) : std::max(0, kept - 2);
            float& ema_r = cfg.bug_shared_cooldown ? shared_ema : st.suffix_ema;
            int& streak_r = cfg.bug_shared_cooldown ? shared_streak : st.suffix_miss_streak;
            int& cd_r = cfg.bug_shared_cooldown ? shared_cd : st.suffix_cooldown;
            const float obs = float(suf_acc) / float(suf_off);
            ema_r = 0.70f * ema_r + 0.30f * obs;
            if (suf_acc > 0) {
                streak_r = 0;
                cd_r = 0;
            } else {
                ++streak_r;
                if (cfg.bug_flap_on_single_miss) {
                    cd_r = 16;
                    st.max_cd_seen = std::max(st.max_cd_seen, cd_r);
                } else if (streak_r >= 2 || ema_r < 0.35f) {
                    const int shift = std::min(streak_r - 1, 3);
                    cd_r = cfg.bug_unbounded_lockout ? 1000000 : std::min(4 << shift, 16);
                    st.max_cd_seen = std::max(st.max_cd_seen, cd_r);
                }
            }
            st.min_ema_seen = std::min(st.min_ema_seen, ema_r);
            st.max_ema_seen = std::max(st.max_ema_seen, ema_r);
        }"""

    return f"""
#include "history.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

struct SlotInput {{
    std::vector<int32_t> prompt;
    std::vector<int32_t> oracle;
    std::vector<uint8_t> mtp_hit;
    int max_new = 0;
    int32_t eos = 999999;
}};

struct SimCfg {{
    int cli_lookup = 3;
    int env_min_match = 6;
    int env_suffix_mtp = 1;
    int env_suffix_max = 2;
    int env_gate = 1;
    int max_context = 1024;
    // Fault-injection toggles (used only in reference negative-control binary)
    int bug_kept2_is_hit = 0;
    int bug_shared_cooldown = 0;
    int bug_unbounded_lockout = 0;
    int bug_flap_on_single_miss = 0;
    int phase_split_tok = 0;
}};

static std::vector<int32_t> parse_csv_i32(const std::string& s) {{
    std::vector<int32_t> out;
    if (s.empty() || s == "-") return out;
    std::stringstream ss(s);
    std::string tok;
    while (std::getline(ss, tok, ',')) {{
        if (!tok.empty()) out.push_back(static_cast<int32_t>(std::stol(tok)));
    }}
    return out;
}}

static std::vector<uint8_t> parse_csv_u8(const std::string& s) {{
    std::vector<uint8_t> out;
    if (s.empty() || s == "-") return out;
    std::stringstream ss(s);
    std::string tok;
    while (std::getline(ss, tok, ',')) {{
        if (!tok.empty()) out.push_back(static_cast<uint8_t>(std::stoi(tok)));
    }}
    return out;
}}

int main() {{
    SimCfg cfg;
    SlotInput in[2];

    std::string line;
    while (std::getline(std::cin, line)) {{
        if (line.empty()) continue;
        std::istringstream iss(line);
        std::string key;
        iss >> key;
        if (key == "CFG") {{
            iss >> cfg.cli_lookup >> cfg.env_min_match >> cfg.env_suffix_mtp
                >> cfg.env_suffix_max >> cfg.env_gate >> cfg.max_context
                >> cfg.bug_kept2_is_hit >> cfg.bug_shared_cooldown
                >> cfg.bug_unbounded_lockout >> cfg.bug_flap_on_single_miss
                >> cfg.phase_split_tok;
        }} else if (key == "SLOT") {{
            int idx = 0;
            std::string ps, os_s, ms;
            iss >> idx >> in[idx].max_new >> in[idx].eos >> ps >> os_s >> ms;
            in[idx].prompt = parse_csv_i32(ps);
            in[idx].oracle = parse_csv_i32(os_s);
            in[idx].mtp_hit = parse_csv_u8(ms);
        }}
    }}

    const int clamped_mm = std::clamp(cfg.env_min_match, 3, 16);
    const int clamped_max = std::clamp(cfg.env_suffix_max, 0, 2);
    const bool ready = (cfg.env_suffix_mtp != 0) && (clamped_max > 0) && (cfg.cli_lookup > 0);
    const bool gate_on = (cfg.env_gate != 0);
    const int eff_min_match = std::max(cfg.cli_lookup, clamped_mm);
{gate_bindings}
{ready_bindings}

    struct SlotState {{
        std::vector<int32_t> held;
        std::vector<int32_t> emitted;
        int32_t next_tok = 0;
        int produced = 0;
        bool active = true;
        int64_t pos = 0;
        int64_t blk40_ahead_pos = -1;
        int32_t blk40_ahead_tok = -1;
        int32_t toks[4] = {{0, 0, 0, 0}};
        int wlen = 1;
        bool in_flight = false;
        // Per-slot adaptive gate state (extracted live or reference)
{slot_gate_decls}        // Metrics
        int beats = 0;
        int beats_wlen_gt2 = 0;
        int drw2_calls = 0;
        int drw2_eligible = 0;
        int sum_wlen = 0;
        int sum_kept = 0;
        int queries = 0;
        int cd_skips = 0;
        int max_cd_seen = 0;
        float min_ema_seen = 1.0f;
        float max_ema_seen = 0.0f;
        // Phase-split metrics (for Scenario C2 & Scenario D)
        int early_beats = 0, early_gt2 = 0, early_kept = 0;
        int late_beats = 0, late_gt2 = 0, late_kept = 0;
        int steady_beats = 0, steady_kept = 0;
        int recover_beats = -1;
        std::unique_ptr<herd::batch_copy::History> hist;
    }} S[2];

    int shared_cd = 0; (void)shared_cd;
    int shared_streak = 0; (void)shared_streak;
    float shared_ema = 0.50f; (void)shared_ema;

    auto oracle_at = [&](int i, size_t held_len) -> int32_t {{
        const size_t step = held_len - in[i].prompt.size();
        if (step < in[i].oracle.size()) return in[i].oracle[step];
        return in[i].eos;
    }};

    auto mtp_guess = [&](int i, int64_t p_after_tok0) -> int32_t {{
        const size_t step = size_t(p_after_tok0) - in[i].prompt.size() + 1u;
        if (step >= in[i].oracle.size()) return -1;
        const bool hit = (step < in[i].mtp_hit.size()) ? (in[i].mtp_hit[step] != 0) : true;
        if (hit) return in[i].oracle[step];
        return (in[i].oracle[step] + 77777) % 100000 + 1;
    }};

    auto can_guess_k = [&](int i, int64_t pos_base, int k) -> bool {{
        return S[i].active &&
               (S[i].produced + k < in[i].max_new) &&
               (int64_t(S[i].held.size()) + k + 2 <= cfg.max_context) &&
               (pos_base + k + 1 <= cfg.max_context);
    }};

    auto sync_hist = [&](int i) {{
        if (!ready || !S[i].hist) return;
        const auto& held = S[i].held;
        if (S[i].hist->size() > held.size()) S[i].hist->reset();
        if (S[i].hist->size() < held.size()) {{
            S[i].hist->append(held.data() + S[i].hist->size(), held.size() - S[i].hist->size());
        }}
    }};

    auto extend_with_suffix = [&](int idx, int64_t pos_base, int32_t g_next) -> int {{
        if (!ready || idx < 0 || idx >= 2 || !S[size_t(idx)].hist) return 0;
        {{
            bool cd_bypassed = true;
            struct CdSkipGuard {{
                int& cnt;
                bool& bypassed;
                ~CdSkipGuard() {{ if (bypassed) ++cnt; }}
            }} _cd_guard{{S[size_t(idx)].cd_skips, cd_bypassed}};
{extend_cd_code}
            cd_bypassed = false;
        }}
        if (g_next < 0 || g_next == in[idx].eos) return 0;
        if (S[size_t(idx)].next_tok < 0 || S[size_t(idx)].next_tok == in[idx].eos) return 0;
        int allow_extra = 0;
        for (int e = 1; e <= clamped_max; ++e) {{
            if (!can_guess_k(idx, pos_base, 1 + e)) break;
            allow_extra = e;
        }}
        if (allow_extra <= 0) return 0;
        sync_hist(idx);
        const int32_t anchor[2] = {{S[size_t(idx)].next_tok, g_next}};
        int32_t extra[2] = {{0, 0}};
        ++S[size_t(idx)].queries;
        const int n_ext = S[size_t(idx)].hist->propose_after(anchor, 2, allow_extra, extra);
        int valid = 0;
        for (int j = 0; j < n_ext && j < allow_extra; ++j) {{
            if (extra[j] < 0 || extra[j] == in[idx].eos) break;
            S[size_t(idx)].toks[2 + valid] = extra[j];
            ++valid;
        }}
        return valid;
    }};

    // Prefill both slots (first token emitted from prompt)
    for (int i = 0; i < 2; ++i) {{
        S[i].held = in[i].prompt;
        S[i].pos = int64_t(in[i].prompt.size());
        const int32_t t0 = oracle_at(i, S[i].held.size());
        S[i].emitted.push_back(t0);
        S[i].produced = 1;
        S[i].next_tok = t0;
        if (t0 == in[i].eos || S[i].produced >= in[i].max_new || int64_t(S[i].held.size()) + 2 > cfg.max_context) {{
            S[i].active = false;
        }}
        if (ready) {{
            S[i].hist = std::make_unique<herd::batch_copy::History>(
                eff_min_match, 64, size_t(std::max(cfg.max_context, 64)));
            S[i].hist->append(S[i].held.data(), S[i].held.size());
        }}
    }}

    // Prime initial windows for both slots
    for (int i = 0; i < 2; ++i) {{
        if (!S[i].active) continue;
        int32_t g = can_guess_k(i, S[i].pos, 1) ? mtp_guess(i, S[i].pos) : -1;
        S[i].blk40_ahead_pos = (g >= 0) ? S[i].pos : -1;
        S[i].blk40_ahead_tok = (g >= 0) ? S[i].next_tok : -1;
        S[i].toks[0] = S[i].next_tok;
        S[i].toks[1] = (g >= 0) ? g : 0;
        S[i].toks[2] = 0;
        S[i].toks[3] = 0;
        int wl = (g >= 0) ? 2 : 1;
        if (ready && g >= 0) wl += extend_with_suffix(i, S[i].pos, g);
        S[i].wlen = wl;
        S[i].in_flight = true;
    }}

    int cur = 0, nxt = 1;
    int drw2_corrupt = 0;
    int total_beats = 0;

    while (S[cur].in_flight || S[nxt].in_flight) {{
        if (!S[cur].in_flight) {{ std::swap(cur, nxt); continue; }}
        auto& st = S[cur];
        const int wlen_cur = st.wlen;
        const int64_t pos_old = st.pos;

        std::vector<int32_t> picks(size_t(wlen_cur), 0);
        size_t sim_len = st.held.size();
        for (int wi = 0; wi < wlen_cur; ++wi) {{
            sim_len += 1;
            picks[size_t(wi)] = oracle_at(cur, sim_len);
        }}

        // emit_mtp_slot
        st.held.push_back(st.toks[0]);
        int kept = 1;
        int32_t t = picks[0];
        auto rec_one = [&](int32_t tok) -> bool {{
            ++st.produced;
            st.emitted.push_back(tok);
            if (tok == in[cur].eos || st.produced >= in[cur].max_new ||
                int64_t(st.held.size()) + 2 > cfg.max_context) {{
                st.active = false;
                return false;
            }}
            return true;
        }};
        bool alive = rec_one(t);
        for (int wi = 1; wi < wlen_cur; ++wi) {{
            if (!alive || t != st.toks[wi]) break;
            st.held.push_back(t);
            kept = wi + 1;
            t = picks[size_t(wi)];
            alive = rec_one(t);
        }}
        st.next_tok = t;
        sync_hist(cur);

        // Update metrics
        ++st.beats;
        ++total_beats;
        st.sum_wlen += wlen_cur;
        st.sum_kept += kept;
        if (wlen_cur > 2) ++st.beats_wlen_gt2;
        if (cfg.phase_split_tok > 0) {{
            if (st.produced <= cfg.phase_split_tok) {{
                ++st.early_beats;
                if (wlen_cur > 2) ++st.early_gt2;
                st.early_kept += kept;
            }} else {{
                ++st.late_beats;
                if (wlen_cur > 2) ++st.late_gt2;
                st.late_kept += kept;
                if (st.recover_beats < 0 && wlen_cur >= 3 && kept >= 3) {{
                    st.recover_beats = st.late_beats;
                }}
                if (st.produced > cfg.phase_split_tok + 48) {{
                    ++st.steady_beats;
                    st.steady_kept += kept;
                }}
            }}
        }}

        // Per-slot adaptive gate update (live extracted code or reference)
{emit_gate_code}

        const int64_t pos_after = pos_old + kept;
        const bool cur_alive = st.active && (pos_after + 1 <= cfg.max_context);
        const bool drw2_elig = cur_alive && (kept >= 2) &&
                               (st.blk40_ahead_pos == pos_old) && (st.toks[0] == st.blk40_ahead_tok) &&
                               can_guess_k(cur, pos_old + 2, 1);
        if (drw2_elig) ++st.drw2_eligible;
        const bool try_drw2 = drw2_elig && (kept == 2) && (wlen_cur == 2);
        int32_t g_next = -1;
        if (try_drw2) {{
            ++st.drw2_calls;
            if (wlen_cur != 2) ++drw2_corrupt;
            st.pos = pos_old + 2;
            st.blk40_ahead_pos = pos_old + 2;
            st.blk40_ahead_tok = st.next_tok;
            g_next = mtp_guess(cur, st.pos);
        }} else {{
            st.pos = pos_after;
            st.blk40_ahead_pos = -1;
            if (cur_alive && can_guess_k(cur, st.pos, 1)) {{
                st.blk40_ahead_pos = st.pos;
                st.blk40_ahead_tok = st.next_tok;
                g_next = mtp_guess(cur, st.pos);
            }}
        }}

        if (cur_alive) {{
            st.toks[0] = st.next_tok;
            st.toks[1] = (g_next >= 0) ? g_next : 0;
            st.toks[2] = 0;
            st.toks[3] = 0;
            int nwl = (g_next >= 0) ? 2 : 1;
            if (ready && g_next >= 0) nwl += extend_with_suffix(cur, st.pos, g_next);
            st.wlen = nwl;
            st.in_flight = true;
        }} else {{
            st.in_flight = false;
        }}
        std::swap(cur, nxt);
    }}

    int exact_ok = 1;
    for (int i = 0; i < 2; ++i) {{
        std::vector<int32_t> ref;
        size_t hlen = in[i].prompt.size();
        for (int32_t tok : in[i].oracle) {{
            ref.push_back(tok);
            if (tok == in[i].eos || int(ref.size()) >= in[i].max_new || int64_t(hlen) + 2 > cfg.max_context) {{
                break;
            }}
            ++hlen;
        }}
        if (S[i].emitted != ref) exact_ok = 0;
    }}

    std::printf("EXACT=%d DRW2_CORRUPT=%d TOTAL_BEATS=%d\\n", exact_ok, drw2_corrupt, total_beats);
    for (int i = 0; i < 2; ++i) {{
        const int min_ema_e4 = int(std::lround(S[i].min_ema_seen * 10000.0f));
        const int max_ema_e4 = int(std::lround(S[i].max_ema_seen * 10000.0f));
        std::printf(
            "SLOT%d beats=%d gt2=%d drw2=%d drw2_elig=%d sum_wlen=%d sum_kept=%d queries=%d cd_skips=%d max_cd=%d "
            "min_ema_e4=%d max_ema_e4=%d eb=%d egt2=%d ekept=%d lb=%d lgt2=%d lkept=%d "
            "sb=%d skept=%d rec_b=%d\\n",
            i, S[i].beats, S[i].beats_wlen_gt2, S[i].drw2_calls, S[i].drw2_eligible, S[i].sum_wlen,
            S[i].sum_kept, S[i].queries, S[i].cd_skips, S[i].max_cd_seen, min_ema_e4, max_ema_e4,
            S[i].early_beats, S[i].early_gt2, S[i].early_kept,
            S[i].late_beats, S[i].late_gt2, S[i].late_kept,
            S[i].steady_beats, S[i].steady_kept, S[i].recover_beats);
    }}
    return 0;
}}
"""


# ---- Adversarial workload generators (Algorithm G witnesses) ----


def make_false_ngram_stream(
    n_collide: int, total_gen: int, seed_base: int = 10000, every_n_beats: int = 2
) -> Tuple[List[int], List[int]]:
    """Construct a prompt + greedy oracle stream where an exact `n_collide`-gram (with match length
    STRICTLY equal to `n_collide`, bounded by unique separators) lands on B=2 beat boundaries
    every `every_n_beats` 2-token beats, followed by decoy tokens that ALWAYS diverge from the oracle.

    With `n_collide=3, every_n_beats=2`: ~50% of beats trigger false 3-gram matches under old
    `min_match=3` (reproducing the -11% regular-text DRW2 disruption), while `min_match=6` gets 0%!
    """
    oracle = [seed_base + 100000 + j for j in range(total_gen)]
    init_tail = [seed_base + j for j in range(max(8, n_collide))]
    full = init_tail + oracle
    planted: List[int] = []
    sep_id = seed_base + 400000
    decoy_id = seed_base + 700000
    stride = max(2, 2 * every_n_beats)
    # Plant exact `n_collide`-grams at 2-token beat-aligned offsets so `held + [next_tok, g_next]`
    # matches strictly `n_collide` tokens (preceded by unique `sep_id`, followed by unique decoys).
    for k in range(len(init_tail) + 2, len(full) - 1, stride):
        planted.append(sep_id)
        sep_id += 1
        planted.extend(full[k - n_collide : k])
        planted.append(decoy_id)
        planted.append(decoy_id + 1)
        decoy_id += 2
    planted.append(sep_id)
    planted.extend(init_tail)
    return planted, oracle


def make_adversarial_every_beat_6gram(total_gen: int, seed_base: int = 30000) -> Tuple[List[int], List[int]]:
    """Construct a 100%-rate adversarial 6-gram false-collision stream:
    Every sliding 6-gram in `prompt[-6:] + oracle` is pre-planted in the prompt followed by two
    unique decoy tokens, so every 2-token beat lands on an exact 6-gram match (`wlen=4`) whose
    suffix predictions ALWAYS miss against the true greedy oracle.
    """
    oracle = [seed_base + 100000 + j for j in range(total_gen)]
    prompt = [seed_base + j for j in range(12)]
    decoy_id = seed_base + 500000
    full = prompt[-6:] + oracle
    planted: List[int] = list(prompt)
    for k in range(6, len(full) - 1):
        planted.extend(full[k - 6 : k])
        planted.append(decoy_id)
        planted.append(decoy_id + 1)
        decoy_id += 2
    planted.extend(prompt[-6:])
    return planted, oracle


def make_periodic_stream(period: int, total_gen: int, in_prompt: bool, seed_base: int = 5000) -> Tuple[List[int], List[int]]:
    """Construct a periodic repeating token stream (period 16 or 32)."""
    cycle = [seed_base + j for j in range(period)]
    if in_prompt:
        prompt = [seed_base + 900 + j for j in range(16)] + cycle * 2
    else:
        prompt = [seed_base + 900 + j for j in range(32)]
    oracle = [cycle[i % period] for i in range(total_gen)]
    return prompt, oracle


def make_phase_shift_stream(
    collide_tokens: int = 60, repeat_tokens: int = 240, period: int = 16, seed_base: int = 70000
) -> Tuple[List[int], List[int]]:
    """Scenario D: First `collide_tokens` are 100% adversarial 6-gram false collisions
    (guaranteed to trip cooldown), followed immediately by `repeat_tokens` of clean period-16 repetition.
    """
    p1 = [seed_base + 10000 + j for j in range(collide_tokens)]
    cycle = [seed_base + 20000 + j for j in range(period)]
    p2 = [cycle[j % period] for j in range(repeat_tokens)]
    oracle = p1 + p2

    init6 = [seed_base + j for j in range(6)]
    full_p1 = init6 + p1
    prompt: List[int] = []
    prompt.extend(cycle * 2)
    prompt.extend([seed_base + 800, seed_base + 801])
    decoy_id = seed_base + 50000
    for k in range(6, len(full_p1)):
        prompt.extend(full_p1[k - 6 : k])
        prompt.append(decoy_id)
        prompt.append(decoy_id + 1)
        decoy_id += 2
    prompt.extend(init6)
    return prompt, oracle


def make_transient_miss_periodic_stream(
    total_gen: int = 200, period: int = 16, seed_base: int = 90000
) -> Tuple[List[int], List[int]]:
    """Scenario J: Prompt-seeded period-16 stream with isolated single-beat deviations every ~40 tokens
    after a 40-token high-EMA warmup. Tests anti-flapping hysteresis (single miss at high EMA must NOT
    trip cooldown!).
    """
    prompt, oracle = make_periodic_stream(period=period, total_gen=total_gen, in_prompt=True, seed_base=seed_base)
    mutated = list(oracle)
    for k, pos in enumerate((42, 90, 138, 178)):
        if pos < len(mutated):
            mutated[pos] = seed_base + 5000 + k
    return prompt, mutated


@dataclass(frozen=True)
class CctRow:
    name: str
    req_subset: Tuple[str, ...]
    cli_lookup: int
    env_min_match: int
    env_suffix_mtp: int
    env_suffix_max: int
    env_gate: int
    max_context: int
    slot0: Tuple[List[int], List[int], List[int], int]  # prompt, oracle, mtp_hit, max_new
    slot1: Tuple[List[int], List[int], List[int], int]
    bug_kept2_is_hit: int = 0
    bug_shared_cooldown: int = 0
    bug_unbounded_lockout: int = 0
    bug_flap_on_single_miss: int = 0
    phase_split_tok: int = 0


# =============================================================================
# 5. R5: Two Stylistically Distinct Compliant Goldens & 15 Single-Fault Mutants
# =============================================================================


GOLDEN_STYLE_A = r"""
bool musa_sym_pp_bgen_mtp_tiktok() {
    struct TikMtpSlot {
        int b = 0;
        int seq = 0;
        int32_t toks[4] = {0, 0, 0, 0};
        int wlen = 1;
        float* snap0 = nullptr;
        float* snap1 = nullptr;
        int snap_key = 0;
        float ema_acc = 0.65f;
        bool use_wlen3 = false;
        float suffix_ema = 0.50f;
        int suffix_miss_streak = 0;
        int suffix_cooldown = 0;
    };

    static const bool b2_suffix_mtp_env = [] {
        const char* v = std::getenv("HERD_MUSA_B2_SUFFIX_MTP");
        return !(v && v[0] == '0');
    }();
    static const int b2_suffix_max_env = [] {
        const char* v = std::getenv("HERD_MUSA_B2_SUFFIX_MAX");
        if (!v || v[0] == '\0') return 2;
        char* end = nullptr;
        const long parsed = std::strtol(v, &end, 10);
        if (end == v) return 2;
        return int(std::clamp<long>(parsed, 0, 2));
    }();
    static const int b2_suffix_min_match_env = [] {
        const char* v = std::getenv("HERD_MUSA_B2_SUFFIX_MIN_MATCH");
        if (!v || v[0] == '\0') return 6;
        char* end = nullptr;
        const long parsed = std::strtol(v, &end, 10);
        if (end == v || *end != '\0') return 6;
        return int(std::clamp<long>(parsed, 3, 16));
    }();
    static const bool b2_suffix_gate_env = [] {
        const char* v = std::getenv("HERD_MUSA_B2_SUFFIX_GATE");
        if (!v || v[0] == '\0' || (v[0] == '1' && v[1] == '\0')) return true;
        if (v[0] == '0' && v[1] == '\0') return false;
        std::fprintf(stderr, "[herd-musa] invalid HERD_MUSA_B2_SUFFIX_GATE='%s' (expected 0|1)\n", v);
        std::abort();
    }();

    const int b2_lookup_val = musa_b2_cli_lookup_value();
    const bool b2_suffix_mtp_ready = (b2_suffix_mtp_env && b2_suffix_max_env > 0 && b2_lookup_val > 0);
    if (b2_suffix_mtp_ready) {
        const int min_match = std::max(b2_lookup_val, b2_suffix_min_match_env);
        b2_hist[0].emplace(min_match, 64, ctx_lim);
    }

    auto extend_with_suffix = [&](int idx, int64_t pos_base, int32_t g_next) -> int {
        if (!b2_suffix_mtp_ready || idx < 0 || idx >= 2 || !b2_hist[size_t(idx)]) return 0;
        if (b2_suffix_gate_env && S[size_t(idx)].suffix_cooldown > 0) {
            --S[size_t(idx)].suffix_cooldown;
            return 0;
        }
        const int32_t anchor[2] = {sl_cur.next, g_next};
        int32_t extra[2] = {0, 0};
        const int n_ext = b2_hist[size_t(idx)]->propose_after(anchor, 2, allow_extra, extra);
        return n_ext;
    };

    auto emit_mtp_slot = [&](int idx, int& out_kept, PendingEmit* deferred = nullptr) {
        auto& slot_st = S[size_t(idx)];
        out_kept = 1;
        if (b2_suffix_mtp_ready && b2_suffix_gate_env && slot_st.wlen >= 3) {
            const int suf_off = slot_st.wlen - 2;
            const int suf_acc = std::max(0, out_kept - 2);
            const float obs = float(suf_acc) / float(suf_off);
            slot_st.suffix_ema = 0.70f * slot_st.suffix_ema + 0.30f * obs;
            if (suf_acc > 0) {
                slot_st.suffix_miss_streak = 0;
                slot_st.suffix_cooldown = 0;
            } else {
                ++slot_st.suffix_miss_streak;
                if (slot_st.suffix_miss_streak >= 2 || slot_st.suffix_ema < 0.35f) {
                    const int shift = std::min(slot_st.suffix_miss_streak - 1, 2);
                    slot_st.suffix_cooldown = std::min(4 << shift, 16);
                }
            }
        }
    };
    return true;
}
"""


GOLDEN_STYLE_B = r"""
static int b2_parse_suffix_min_match() noexcept {
    const char* raw = std::getenv("HERD_MUSA_B2_SUFFIX_MIN_MATCH");
    if (!raw || !*raw) return 6;
    char* ep = nullptr;
    errno = 0;
    const long v = std::strtol(raw, &ep, 10);
    if (ep == raw || *ep != '\0') {
        std::fprintf(stderr, "[herd-musa] bad HERD_MUSA_B2_SUFFIX_MIN_MATCH=%s\n", raw);
        std::abort();
    }
    if (errno == ERANGE) return (v > 0) ? 16 : 3;
    if (v < 3) return 3;
    if (v > 16) return 16;
    return static_cast<int>(v);
}

static bool b2_parse_suffix_gate() noexcept {
    const char* raw = std::getenv("HERD_MUSA_B2_SUFFIX_GATE");
    if (!raw || std::strcmp(raw, "") == 0 || std::strcmp(raw, "1") == 0) return true;
    if (std::strcmp(raw, "0") == 0) return false;
    std::fprintf(stderr, "[herd-musa] bad HERD_MUSA_B2_SUFFIX_GATE=%s\n", raw);
    std::abort();
}

bool musa_sym_pp_bgen_mtp_tiktok() {
    struct TikMtpSlot {
        int b = 0;
        int seq = 0;
        int32_t toks[4] = {0, 0, 0, 0};
        int wlen = 1;
        float suf_ema = 0.5f;
        int suf_miss_streak = 0;
        int suf_cooldown = 0;
    };

    const int cli_lookup = musa_b2_cli_lookup_value();
    const int env_min_match = b2_parse_suffix_min_match();
    const bool adaptive_gate = b2_parse_suffix_gate();
    if (b2_suffix_mtp_ready) {
        const int min_match = std::max(cli_lookup, env_min_match);
        b2_hist[0].emplace(min_match, 64, ctx_lim);
    }

    auto extend_with_suffix = [&](int idx, int64_t pos_base, int32_t g_next) -> int {
        if (!b2_suffix_mtp_ready) return 0;
        if (adaptive_gate) {
            if (S[idx].suf_cooldown > 0) {
                S[idx].suf_cooldown -= 1;
                return 0;
            }
        }
        const int32_t anchor[2] = {sl_cur.next, g_next};
        int32_t extra[2] = {0, 0};
        return b2_hist[idx]->propose_after(anchor, 2, allow_extra, extra);
    };

    auto emit_mtp_slot = [&](int idx, int& out_kept, PendingEmit* deferred = nullptr) {
        auto& slot_st = S[idx];
        out_kept = 1;
        if (b2_suffix_mtp_ready && slot_st.wlen > 2) {
            if (out_kept > 2) {
                slot_st.suf_ema = 0.75f * slot_st.suf_ema + 0.25f * float(out_kept - 2) / float(slot_st.wlen - 2);
                slot_st.suf_miss_streak = 0;
                slot_st.suf_cooldown = 0;
            } else {
                slot_st.suf_ema = 0.75f * slot_st.suf_ema;
                slot_st.suf_miss_streak += 1;
                if (adaptive_gate && (slot_st.suf_miss_streak >= 2 || slot_st.suf_ema < 0.35f)) {
                    slot_st.suf_cooldown = 8;
                }
            }
        }
    };
    return true;
}
"""


@dataclass(frozen=True)
class MutantSpec:
    name: str
    old: str
    new: str
    expected_rule_prefix: str


MUTANTS: Tuple[MutantSpec, ...] = (
    MutantSpec(
        "M01_R1_DEFAULT_STILL_3",
        "if (!v || v[0] == '\\0') return 6;",
        "if (!v || v[0] == '\\0') return 3;",
        "R1_MIN_MATCH_VALUE",
    ),
    MutantSpec(
        "M02_R1_UNCLAMPED_HIGH",
        "return int(std::clamp<long>(parsed, 3, 16));",
        "return int(std::max<long>(parsed, 3));",
        "R1_MIN_MATCH_VALUE",
    ),
    MutantSpec(
        "M03_R1_ATOI_INVALID_TO_3",
        "char* end = nullptr;\n        const long parsed = std::strtol(v, &end, 10);\n        if (end == v || *end != '\\0') return 6;\n        return int(std::clamp<long>(parsed, 3, 16));",
        "const long parsed = std::atoi(v);\n        return int(std::clamp<long>(parsed, 3, 16));",
        "R1_MIN_MATCH_INVALID",
    ),
    MutantSpec(
        "M04_R1_IGNORE_CLI_LOOKUP",
        "const int min_match = std::max(b2_lookup_val, b2_suffix_min_match_env);",
        "const int min_match = b2_suffix_min_match_env;",
        "R1_MIN_MATCH_CLI_MAX_BROKEN",
    ),
    MutantSpec(
        "M05_R2_GATE_MISSING",
        'std::getenv("HERD_MUSA_B2_SUFFIX_GATE")',
        'std::getenv("HERD_UNRELATED_UNUSED")',
        "R2_GATE_ENV_MISSING",
    ),
    MutantSpec(
        "M06_R2_GATE_FAIL_OPEN",
        "std::fprintf(stderr, \"[herd-musa] invalid HERD_MUSA_B2_SUFFIX_GATE='%s' (expected 0|1)\\n\", v);\n        std::abort();",
        "return true;",
        "R2_GATE_FAILCLOSED",
    ),
    MutantSpec(
        "M07_R2_GATE_ABORT_NO_STDERR",
        "std::fprintf(stderr, \"[herd-musa] invalid HERD_MUSA_B2_SUFFIX_GATE='%s' (expected 0|1)\\n\", v);\n        std::abort();",
        "std::abort();",
        "R2_GATE_ABORT_NO_STDERR",
    ),
    MutantSpec(
        "M08_R2_GATE_ZERO_BROKEN",
        "if (v[0] == '0' && v[1] == '\\0') return false;",
        "if (v[0] == '0' && v[1] == '\\0') return true;",
        "R2_GATE_VALUE",
    ),
    MutantSpec(
        "M09_R3_STATIC_SHARED_COOLDOWN",
        "if (!b2_suffix_mtp_ready || idx < 0 || idx >= 2 || !b2_hist[size_t(idx)]) return 0;",
        "static int shared_suffix_cooldown = 0; (void)shared_suffix_cooldown;\n        if (!b2_suffix_mtp_ready || idx < 0 || idx >= 2 || !b2_hist[size_t(idx)]) return 0;",
        "R3_SHARED_STATIC_STATE",
    ),
    MutantSpec(
        "M10_R3_COOLDOWN_NO_DECREMENT",
        "if (b2_suffix_gate_env && S[size_t(idx)].suffix_cooldown > 0) {\n            --S[size_t(idx)].suffix_cooldown;\n            return 0;\n        }",
        "if (b2_suffix_gate_env && S[size_t(idx)].suffix_cooldown > 0) {\n            return 0;\n        }",
        "R3_COOLDOWN_NO_DECREMENT",
    ),
    MutantSpec(
        "M11_R3_COOLDOWN_AFTER_PROPOSE",
        "if (b2_suffix_gate_env && S[size_t(idx)].suffix_cooldown > 0) {\n            --S[size_t(idx)].suffix_cooldown;\n            return 0;\n        }\n        const int32_t anchor[2] = {sl_cur.next, g_next};\n        int32_t extra[2] = {0, 0};\n        const int n_ext = b2_hist[size_t(idx)]->propose_after(anchor, 2, allow_extra, extra);",
        "const int32_t anchor[2] = {sl_cur.next, g_next};\n        int32_t extra[2] = {0, 0};\n        const int n_ext = b2_hist[size_t(idx)]->propose_after(anchor, 2, allow_extra, extra);\n        if (b2_suffix_gate_env && S[size_t(idx)].suffix_cooldown > 0) {\n            --S[size_t(idx)].suffix_cooldown;\n            return 0;\n        }",
        "R3_COOLDOWN_BEFORE_PROPOSE_MISSING",
    ),
    MutantSpec(
        "M12_R3_MISCLASSIFY_KEPT2_AS_HIT",
        "const int suf_acc = std::max(0, out_kept - 2);",
        "const int suf_acc = (out_kept >= 2) ? 1 : 0;",
        "R3_EMIT_BAD_HIT_CRITERION",
    ),
    MutantSpec(
        "M13_R3_NO_RESET_ON_HIT",
        "slot_st.suffix_miss_streak = 0;\n                slot_st.suffix_cooldown = 0;",
        "slot_st.suffix_miss_streak = 0;",
        "R3_EMIT_NO_COOLDOWN_RESET",
    ),
    MutantSpec(
        "M14_R3_UNBOUNDED_COOLDOWN",
        "slot_st.suffix_cooldown = std::min(4 << shift, 16);",
        "slot_st.suffix_cooldown = 4 << slot_st.suffix_miss_streak;",
        "R3_COOLDOWN_UNBOUNDED",
    ),
    MutantSpec(
        "M15_R3_MISSING_WLEN3_GUARD",
        "if (b2_suffix_mtp_ready && b2_suffix_gate_env && slot_st.wlen >= 3) {",
        "if (b2_suffix_mtp_ready && b2_suffix_gate_env) {",
        "R3_EMIT_MISSING_WLEN3_GUARD",
    ),
    MutantSpec(
        "M16_R1_TRAILING_GARBAGE_ACCEPTED",
        "if (end == v || *end != '\\0') return 6;",
        "if (end == v) return 6;",
        "R1_MIN_MATCH_INVALID",
    ),
    MutantSpec(
        "M17_R3_COOLDOWN_CAP_EXCEEDS_16",
        "slot_st.suffix_cooldown = std::min(4 << shift, 16);",
        "slot_st.suffix_cooldown = std::min(32, 4 << shift);",
        "R3_COOLDOWN_OUT_OF_BOUNDS",
    ),
)

# Third stylistically distinct Golden using commutative `std::min(16, 4 * streak)` and
# `std::max(0.70f, ...)` hit floor + strict `*end != '\0'` validation.
GOLDEN_STYLE_C = r"""
bool musa_sym_pp_bgen_mtp_tiktok() {
    struct TikMtpSlot {
        int b = 0;
        int seq = 0;
        int32_t toks[4] = {0, 0, 0, 0};
        int wlen = 1;
        float suffix_ema = 0.50f;
        int suffix_miss_streak = 0;
        int suffix_cooldown = 0;
    };

    static const int b2_suffix_min_match_env = [] {
        const char* v = std::getenv("HERD_MUSA_B2_SUFFIX_MIN_MATCH");
        if (!v || v[0] == '\0') return 6;
        char* end = nullptr;
        const long parsed = std::strtol(v, &end, 10);
        if (end == v || *end != '\0') return 6;
        return int(std::clamp<long>(parsed, 3, 16));
    }();
    static const bool b2_suffix_gate_env = []() noexcept -> bool {
        const char* v = std::getenv("HERD_MUSA_B2_SUFFIX_GATE");
        if (!v || v[0] == '\0' || (v[0] == '1' && v[1] == '\0')) return true;
        if (v[0] == '0' && v[1] == '\0') return false;
        std::fprintf(stderr, "[herd-musa] invalid HERD_MUSA_B2_SUFFIX_GATE='%s'\n", v);
        std::abort();
    }();

    const int b2_lookup_val = musa_b2_cli_lookup_value();
    const bool b2_suffix_mtp_ready = (b2_lookup_val > 0);
    if (b2_suffix_mtp_ready) {
        const int min_match = std::max(b2_lookup_val, b2_suffix_min_match_env);
        b2_hist[0].emplace(min_match, 64, ctx_lim);
    }

    auto extend_with_suffix = [&](int idx, int64_t pos_base, int32_t g_next) -> int {
        if (!b2_suffix_mtp_ready || idx < 0 || idx >= 2 || !b2_hist[size_t(idx)]) return 0;
        if (b2_suffix_gate_env && S[size_t(idx)].suffix_cooldown > 0) {
            --S[size_t(idx)].suffix_cooldown;
            return 0;
        }
        const int32_t anchor[2] = {sl_cur.next, g_next};
        int32_t extra[2] = {0, 0};
        return b2_hist[size_t(idx)]->propose_after(anchor, 2, allow_extra, extra);
    };

    auto emit_mtp_slot = [&](int idx, int& out_kept, PendingEmit* deferred = nullptr) {
        auto& slot_st = S[size_t(idx)];
        out_kept = 1;
        if (b2_suffix_mtp_ready && b2_suffix_gate_env && slot_st.wlen >= 3) {
            const int suf_off = slot_st.wlen - 2;
            const int suf_acc = std::max(0, out_kept - 2);
            if (suf_acc > 0) {
                const float obs = float(suf_acc) / float(suf_off);
                slot_st.suffix_ema = std::max(0.70f, 0.65f * slot_st.suffix_ema + 0.35f * obs);
                slot_st.suffix_miss_streak = 0;
                slot_st.suffix_cooldown = 0;
            } else {
                slot_st.suffix_ema = 0.65f * slot_st.suffix_ema;
                ++slot_st.suffix_miss_streak;
                if (slot_st.suffix_miss_streak >= 2 || slot_st.suffix_ema < 0.35f) {
                    slot_st.suffix_cooldown = std::min(16, 4 * slot_st.suffix_miss_streak);
                }
            }
        }
    };
    return true;
}
"""


# =============================================================================
# 6. UnitTest Suite
# =============================================================================


class WaveCDM13AAdaptiveGateTest(unittest.TestCase):
    """Adversarial TDD RED + CCT + Live C++20 Simulation + Meta-QA suite for Wave CDM-13A."""

    _sim_tmpdir: Optional[tempfile.TemporaryDirectory] = None
    _suffix_obj: Optional[pathlib.Path] = None
    _ref_sim_bin: Optional[pathlib.Path] = None
    _live_sim_bin: Optional[pathlib.Path] = None
    _live_sim_err: Optional[str] = None

    @classmethod
    def _compile_sim(cls, name: str, live_spec: Optional[LiveGateSpec]) -> pathlib.Path:
        assert cls._sim_tmpdir is not None and cls._suffix_obj is not None
        td = pathlib.Path(cls._sim_tmpdir.name)
        src = td / f"{name}.cpp"
        bin_p = td / name
        src.write_text(render_cpp20_sim_source(live_spec), encoding="utf-8")
        comp = subprocess.run(
            [
                "g++",
                "-O2",
                "-std=c++20",
                f"-I{UPSTREAM_INC}",
                f"-I{HDR_HISTORY_DIR}",
                str(src),
                str(cls._suffix_obj),
                "-o",
                str(bin_p),
            ],
            capture_output=True,
            text=True,
            timeout=60,
        )
        if comp.returncode != 0:
            raise RuntimeError(f"Failed to compile C++20 B=2 simulator ({name}):\n{comp.stderr}")
        return bin_p

    @classmethod
    def setUpClass(cls) -> None:
        assert UPSTREAM_SUFFIX_CPP.is_file(), f"Missing upstream {UPSTREAM_SUFFIX_CPP}"
        assert (HDR_HISTORY_DIR / "history.hpp").is_file(), f"Missing {HDR_HISTORY_DIR / 'history.hpp'}"
        cls._sim_tmpdir = tempfile.TemporaryDirectory(prefix="cdm13a_sim_")
        td = pathlib.Path(cls._sim_tmpdir.name)
        obj_p = td / "suffix_drafter.o"
        comp_obj = subprocess.run(
            [
                "g++",
                "-O2",
                "-std=c++20",
                f"-I{UPSTREAM_INC}",
                "-c",
                str(UPSTREAM_SUFFIX_CPP),
                "-o",
                str(obj_p),
            ],
            capture_output=True,
            text=True,
            timeout=60,
        )
        if comp_obj.returncode != 0:
            raise RuntimeError(f"Failed to compile upstream suffix_drafter.cpp:\n{comp_obj.stderr}")
        cls._suffix_obj = obj_p
        cls._ref_sim_bin = cls._compile_sim("b2_gate_ref_sim", live_spec=None)

        # Also extract and compile the REAL adaptive gate code from live seams.cpp
        clean_live = strip_cpp_comments(SRC_SEAMS.read_text(encoding="utf-8"))
        live_spec = extract_live_gate_spec(clean_live)
        if live_spec is None:
            cls._live_sim_err = (
                "R4_LIVE_GATE_EXTRACT_FAILED: live seams.cpp does not expose per-slot gate fields, "
                "extend_with_suffix cooldown guard, and emit_mtp_slot update block"
            )
        else:
            try:
                cls._live_sim_bin = cls._compile_sim("b2_gate_live_sim", live_spec=live_spec)
            except RuntimeError as exc:
                cls._live_sim_err = f"R4_LIVE_GATE_COMPILE_FAILED: {exc}"

    @classmethod
    def tearDownClass(cls) -> None:
        if cls._sim_tmpdir is not None:
            cls._sim_tmpdir.cleanup()
            cls._sim_tmpdir = None

    def _run_sim(self, row: CctRow, bin_p: Optional[pathlib.Path] = None) -> Dict[str, Dict[str, int]]:
        exe = bin_p if bin_p is not None else self._ref_sim_bin
        assert exe is not None
        lines = [
            f"CFG {row.cli_lookup} {row.env_min_match} {row.env_suffix_mtp} "
            f"{row.env_suffix_max} {row.env_gate} {row.max_context} "
            f"{row.bug_kept2_is_hit} {row.bug_shared_cooldown} "
            f"{row.bug_unbounded_lockout} {row.bug_flap_on_single_miss} "
            f"{row.phase_split_tok}"
        ]
        for idx, sl in enumerate((row.slot0, row.slot1)):
            pr, ora, mh, mn = sl
            ps = ",".join(map(str, pr)) if pr else "-"
            os_s = ",".join(map(str, ora)) if ora else "-"
            ms = ",".join(map(str, mh)) if mh else "-"
            lines.append(f"SLOT {idx} {mn} 999999 {ps} {os_s} {ms}")
        r = subprocess.run(
            [str(exe)],
            input="\n".join(lines) + "\n",
            capture_output=True,
            text=True,
            timeout=30,
        )
        self.assertEqual(r.returncode, 0, f"Sim failed on {row.name}: {r.stderr}")
        parsed: Dict[str, Dict[str, int]] = {"GLOBAL": {}, "SLOT0": {}, "SLOT1": {}}
        for ln in r.stdout.splitlines():
            parts = ln.strip().split()
            if not parts:
                continue
            if parts[0].startswith("EXACT="):
                for kv in parts:
                    k, v = kv.split("=")
                    parsed["GLOBAL"][k] = int(v)
            elif parts[0] in ("SLOT0", "SLOT1"):
                for kv in parts[1:]:
                    k, v = kv.split("=")
                    parsed[parts[0]][k] = int(v)
        return parsed

    def _assert_cct_outcome(self, row: CctRow, kind: str, res: Dict[str, Dict[str, int]]) -> None:
        self.assertEqual(res["GLOBAL"]["EXACT"], 1, f"{row.name}: diverged from greedy oracle!")
        self.assertEqual(res["GLOBAL"]["DRW2_CORRUPT"], 0, f"{row.name}: DRW2 entered with wlen>2!")
        s0, s1 = res["SLOT0"], res["SLOT1"]
        for label, s in (("SLOT0", s0), ("SLOT1", s1)):
            self.assertGreaterEqual(
                s["min_ema_e4"], 0, f"{row.name} {label}: EMA underflowed below 0.0 ({s['min_ema_e4']/1e4:.4f})!"
            )
            self.assertLessEqual(
                s["max_ema_e4"], 10010, f"{row.name} {label}: EMA overflowed above 1.0 ({s['max_ema_e4']/1e4:.4f})!"
            )

        gt2_r0 = s0["gt2"] / max(1, s0["beats"])
        avg_wl0 = s0["sum_wlen"] / max(1, s0["beats"])
        drw2_r0 = s0["drw2"] / max(1, s0["beats"])
        kept_b0 = s0["sum_kept"] / max(1, s0["beats"])
        kept_b1 = s1["sum_kept"] / max(1, s1["beats"])

        if kind == "A_3GRAM":
            drw2_elig_r0 = s0["drw2"] / max(1, s0["drw2_elig"])
            self.assertLess(gt2_r0, 0.02, f"{row.name}: false 3-gram trigger rate {gt2_r0:.3f} >= 2%")
            self.assertLessEqual(avg_wl0, 2.02, f"{row.name}: avg wlen {avg_wl0:.3f} > 2.02")
            self.assertGreaterEqual(drw2_r0, 0.98, f"{row.name}: overall DRW2 rate {drw2_r0:.3f} < 98%")
            self.assertGreaterEqual(drw2_elig_r0, 0.98, f"{row.name}: eligible DRW2 rate {drw2_elig_r0:.3f} < 98%")
        elif kind == "B_6GRAM":
            self.assertLessEqual(gt2_r0, 0.20, f"{row.name}: 6-gram surge {gt2_r0:.3f} > 20%")
            self.assertGreater(s0["max_cd"], 0, f"{row.name}: cooldown never tripped on 6-gram misses")
            self.assertLessEqual(s0["max_cd"], 16, f"{row.name}: cooldown {s0['max_cd']} exceeded 16")
        elif kind == "C_PERIODIC16":
            self.assertGreaterEqual(kept_b0, 3.5, f"{row.name}: periodic-16 kept/beat {kept_b0:.2f} < 3.5")
            self.assertEqual(s0["max_cd"], 0, f"{row.name}: spurious cooldown on periodic-16")
        elif kind == "C_PERIODIC32":
            late_kept = s0["lkept"] / max(1, s0["lb"])
            self.assertGreaterEqual(late_kept, 3.5, f"{row.name}: periodic-32 steady kept/beat {late_kept:.2f} < 3.5")
        elif kind == "D_PHASE":
            early_gt2 = s0["egt2"] / max(1, s0["eb"])
            late_kept = s0["lkept"] / max(1, s0["lb"])
            steady_kept = s0["skept"] / max(1, s0["sb"])
            self.assertLessEqual(early_gt2, 0.25, f"{row.name}: early collide surge {early_gt2:.3f} > 25%")
            self.assertGreater(s0["max_cd"], 0, f"{row.name}: phase 1 never tripped cooldown")
            self.assertLessEqual(s0["max_cd"], 16, f"{row.name}: cooldown exceeded 16")
            self.assertGreater(s0["rec_b"], 0, f"{row.name}: phase 2 NEVER recovered to wlen>=3 hit!")
            self.assertLessEqual(
                s0["rec_b"], 20, f"{row.name}: phase 2 recovery latency {s0['rec_b']} beats > 20!"
            )
            self.assertGreaterEqual(
                steady_kept, 3.5, f"{row.name}: phase 2 steady-state kept/beat {steady_kept:.2f} < 3.5"
            )
            self.assertGreaterEqual(
                late_kept, 3.25, f"{row.name}: phase 2 overall kept/beat {late_kept:.2f} < 3.25"
            )
        elif kind == "E_HETERO":
            self.assertLessEqual(gt2_r0, 0.20, f"{row.name}: slot0 collide surge {gt2_r0:.3f} > 20%")
            self.assertGreater(s0["cd_skips"], 20, f"{row.name}: slot0 did not skip via cooldown ({s0['cd_skips']})")
            self.assertGreaterEqual(kept_b1, 3.5, f"{row.name}: slot1 dragged down ({kept_b1:.2f} < 3.5)")
            self.assertEqual(s1["max_cd"], 0, f"{row.name}: slot0 cooldown leaked into slot1")
            self.assertEqual(s1["cd_skips"], 0, f"{row.name}: slot1 suffered spurious cooldown skips ({s1['cd_skips']})")
        elif kind == "E_HETERO_COLD":
            late_kept1 = s1["lkept"] / max(1, s1["lb"])
            self.assertLessEqual(gt2_r0, 0.20, f"{row.name}: slot0 collide surge {gt2_r0:.3f} > 20%")
            self.assertGreater(s0["max_cd"], 0, f"{row.name}: slot0 cooldown never tripped")
            self.assertGreater(s0["cd_skips"], 20, f"{row.name}: slot0 did not skip via cooldown ({s0['cd_skips']})")
            self.assertGreaterEqual(late_kept1, 3.5, f"{row.name}: cold slot1 steady kept/beat dragged down ({late_kept1:.2f} < 3.5)")
            self.assertEqual(s1["max_cd"], 0, f"{row.name}: slot0 cooldown leaked into cold slot1")
            self.assertEqual(s1["cd_skips"], 0, f"{row.name}: cold slot1 suffered spurious cooldown skips ({s1['cd_skips']})")
        elif kind == "F_ZERO":
            self.assertEqual(s0["queries"] + s1["queries"], 0, f"{row.name}: non-zero queries when disabled")
            self.assertEqual(s0["gt2"] + s1["gt2"], 0, f"{row.name}: wlen>2 occurred when disabled")
        elif kind == "G_LOOKUP8":
            self.assertEqual(s0["gt2"], 0, f"{row.name}: cli lookup=8 failed to suppress 6-gram collisions")
        elif kind == "H_GATE_OFF":
            self.assertEqual(s0["cd_skips"], 0, f"{row.name}: gate=0 still executed cooldown skips ({s0['cd_skips']})")
            self.assertGreaterEqual(gt2_r0, 0.75, f"{row.name}: gate=0 unexpectedly suppressed 6-gram proposals")
        elif kind == "I_BOUNDARY":
            self.assertGreater(kept_b0, 2.2, f"{row.name}: partial-hit slot0 underperformed ({kept_b0:.2f})")
        elif kind == "J_NO_FLAP":
            self.assertEqual(s0["max_cd"], 0, f"{row.name}: single isolated miss at high EMA flapped into cooldown={s0['max_cd']}!")
            self.assertEqual(s0["cd_skips"], 0, f"{row.name}: single isolated miss caused cooldown skips ({s0['cd_skips']})!")
            self.assertGreaterEqual(kept_b0, 3.2, f"{row.name}: transient-miss periodic throughput dropped ({kept_b0:.2f} < 3.2)")

    # ---- R1: Live seams.cpp HERD_MUSA_B2_SUFFIX_MIN_MATCH wiring + C++ subprocess checks ----
    def test_r1_live_min_match_env_and_cli_max(self) -> None:
        src = SRC_SEAMS.read_text(encoding="utf-8")
        clean = strip_cpp_comments(src)
        errs = audit_r1_min_match_wiring(clean)
        env_errs = [e for e in run_compiled_env_parser_checks(clean) if e.startswith("R1_")]
        all_errs = errs + env_errs
        self.assertEqual(all_errs, [], "R1_MIN_MATCH_ENV violations:\n" + "\n".join(all_errs))

    # ---- R2: Live seams.cpp HERD_MUSA_B2_SUFFIX_GATE fail-closed C++ subprocess checks ----
    def test_r2_live_adaptive_gate_env_failclosed(self) -> None:
        src = SRC_SEAMS.read_text(encoding="utf-8")
        clean = strip_cpp_comments(src)
        env_errs = [
            e
            for e in run_compiled_env_parser_checks(clean)
            if e.startswith("R2_") or e.startswith("R1_R2_")
        ]
        self.assertEqual(
            env_errs, [], "R2_ADAPTIVE_GATE_ENV_FAILCLOSED violations:\n" + "\n".join(env_errs)
        )

    # ---- R3: Live seams.cpp per-slot EMA + cooldown + hit-reset + bounded cap <= 16 ----
    def test_r3_live_per_slot_ema_cooldown_invariants(self) -> None:
        src = SRC_SEAMS.read_text(encoding="utf-8")
        clean = strip_cpp_comments(src)
        errs = audit_r3_per_slot_ema_cooldown(clean)
        self.assertEqual(
            errs, [], "R3_PER_SLOT_EMA_COOLDOWN violations:\n" + "\n".join(errs)
        )

    # ---- R4: Real C++20 History/SuffixDrafter 13-row CCT matrix on LIVE seams.cpp + 5 negative controls ----
    def test_r4_cct_real_cpp20_behavior_matrix_and_negative_controls(self) -> None:
        self.assertIsNone(self._live_sim_err, f"Live seams.cpp C++20 gate sim unavailable: {self._live_sim_err}")
        assert self._live_sim_bin is not None

        p_a, o_a = make_false_ngram_stream(n_collide=3, total_gen=240, seed_base=11000)
        p_b, o_b = make_adversarial_every_beat_6gram(total_gen=120, seed_base=31000)
        p_c16, o_c16 = make_periodic_stream(period=16, total_gen=240, in_prompt=True, seed_base=5100)
        p_c32, o_c32 = make_periodic_stream(period=32, total_gen=160, in_prompt=False, seed_base=6100)
        p_d, o_d = make_phase_shift_stream(collide_tokens=60, repeat_tokens=240, period=16, seed_base=71000)
        p_j, o_j = make_transient_miss_periodic_stream(total_gen=200, period=16, seed_base=91000)

        hit100 = [1] * 360
        hit75 = [0 if (i % 4 == 3) else 1 for i in range(360)]
        p_p3, o_p3 = make_periodic_stream(period=16, total_gen=96, in_prompt=True, seed_base=8100)
        o_p3_mut = list(o_p3)
        for j in range(20, len(o_p3_mut), 4):
            o_p3_mut[j] = 88000 + j

        # ---- Positive CCT rows (13 feasible rows across 6 Algorithm-G axes, run on LIVE seams.cpp code!) ----
        rows: List[Tuple[CctRow, str]] = [
            (
                CctRow(
                    "A_3gram_false_collide",
                    ("R1_MIN_MATCH_ENV", "R2_ADAPTIVE_GATE_ENV_FAILCLOSED", "R3_PER_SLOT_EMA_COOLDOWN", "R4_CCT_BEHAVIOR_SIM"),
                    cli_lookup=3, env_min_match=6, env_suffix_mtp=1, env_suffix_max=2, env_gate=1,
                    max_context=1024,
                    slot0=(p_a, o_a, hit100, 240), slot1=(p_a, o_a, hit100, 240),
                ),
                "A_3GRAM",
            ),
            (
                CctRow(
                    "B1_6gram_adversarial_mtp100",
                    ("R1_MIN_MATCH_ENV", "R2_ADAPTIVE_GATE_ENV_FAILCLOSED", "R3_PER_SLOT_EMA_COOLDOWN", "R4_CCT_BEHAVIOR_SIM"),
                    cli_lookup=3, env_min_match=6, env_suffix_mtp=1, env_suffix_max=2, env_gate=1,
                    max_context=2048,
                    slot0=(p_b, o_b, hit100, 120), slot1=(p_b, o_b, hit100, 120),
                ),
                "B_6GRAM",
            ),
            (
                CctRow(
                    "B2_6gram_adversarial_mtp75",
                    ("R1_MIN_MATCH_ENV", "R2_ADAPTIVE_GATE_ENV_FAILCLOSED", "R3_PER_SLOT_EMA_COOLDOWN", "R4_CCT_BEHAVIOR_SIM"),
                    cli_lookup=3, env_min_match=6, env_suffix_mtp=1, env_suffix_max=2, env_gate=1,
                    max_context=2048,
                    slot0=(p_b, o_b, hit75, 120), slot1=(p_b, o_b, hit75, 120),
                ),
                "B_6GRAM",
            ),
            (
                CctRow(
                    "C1_periodic16_prompt_seeded",
                    ("R1_MIN_MATCH_ENV", "R2_ADAPTIVE_GATE_ENV_FAILCLOSED", "R3_PER_SLOT_EMA_COOLDOWN", "R4_CCT_BEHAVIOR_SIM"),
                    cli_lookup=3, env_min_match=6, env_suffix_mtp=1, env_suffix_max=2, env_gate=1,
                    max_context=1024,
                    slot0=(p_c16, o_c16, hit100, 160), slot1=(p_c16, o_c16, hit100, 160),
                ),
                "C_PERIODIC16",
            ),
            (
                CctRow(
                    "C2_periodic32_cold_prompt",
                    ("R1_MIN_MATCH_ENV", "R2_ADAPTIVE_GATE_ENV_FAILCLOSED", "R3_PER_SLOT_EMA_COOLDOWN", "R4_CCT_BEHAVIOR_SIM"),
                    cli_lookup=3, env_min_match=6, env_suffix_mtp=1, env_suffix_max=2, env_gate=1,
                    max_context=1024,
                    slot0=(p_c32, o_c32, hit100, 160), slot1=(p_c32, o_c32, hit100, 160),
                    phase_split_tok=44,
                ),
                "C_PERIODIC32",
            ),
            (
                CctRow(
                    "D_phase_shift_collide_to_repeat",
                    ("R1_MIN_MATCH_ENV", "R2_ADAPTIVE_GATE_ENV_FAILCLOSED", "R3_PER_SLOT_EMA_COOLDOWN", "R4_CCT_BEHAVIOR_SIM"),
                    cli_lookup=3, env_min_match=6, env_suffix_mtp=1, env_suffix_max=2, env_gate=1,
                    max_context=2048,
                    slot0=(p_d, o_d, hit100, 300), slot1=(p_d, o_d, hit100, 300),
                    phase_split_tok=60,
                ),
                "D_PHASE",
            ),
            (
                CctRow(
                    "E1_heterogeneous_b2_hot_slot1",
                    ("R1_MIN_MATCH_ENV", "R2_ADAPTIVE_GATE_ENV_FAILCLOSED", "R3_PER_SLOT_EMA_COOLDOWN", "R4_CCT_BEHAVIOR_SIM"),
                    cli_lookup=3, env_min_match=6, env_suffix_mtp=1, env_suffix_max=2, env_gate=1,
                    max_context=2048,
                    slot0=(p_b, o_b, hit100, 120), slot1=(p_c16, o_c16, hit100, 160),
                ),
                "E_HETERO",
            ),
            (
                CctRow(
                    "E2_heterogeneous_b2_cold_slot1",
                    ("R1_MIN_MATCH_ENV", "R2_ADAPTIVE_GATE_ENV_FAILCLOSED", "R3_PER_SLOT_EMA_COOLDOWN", "R4_CCT_BEHAVIOR_SIM"),
                    cli_lookup=3, env_min_match=6, env_suffix_mtp=1, env_suffix_max=2, env_gate=1,
                    max_context=2048,
                    slot0=(p_b, o_b, hit100, 120), slot1=(p_c32, o_c32, hit100, 160),
                    phase_split_tok=44,
                ),
                "E_HETERO_COLD",
            ),
            (
                CctRow(
                    "F1_lookup0_zero_overhead",
                    ("R1_MIN_MATCH_ENV", "R4_CCT_BEHAVIOR_SIM"),
                    cli_lookup=0, env_min_match=6, env_suffix_mtp=1, env_suffix_max=2, env_gate=1,
                    max_context=1024,
                    slot0=(p_c16, o_c16, hit100, 128), slot1=(p_c16, o_c16, hit100, 128),
                ),
                "F_ZERO",
            ),
            (
                CctRow(
                    "F2_env_mtp0_zero_overhead",
                    ("R1_MIN_MATCH_ENV", "R2_ADAPTIVE_GATE_ENV_FAILCLOSED", "R4_CCT_BEHAVIOR_SIM"),
                    cli_lookup=3, env_min_match=6, env_suffix_mtp=0, env_suffix_max=2, env_gate=1,
                    max_context=1024,
                    slot0=(p_c16, o_c16, hit100, 128), slot1=(p_c16, o_c16, hit100, 128),
                ),
                "F_ZERO",
            ),
            (
                CctRow(
                    "G_cli_lookup8_dominates_default6",
                    ("R1_MIN_MATCH_ENV", "R4_CCT_BEHAVIOR_SIM"),
                    cli_lookup=8, env_min_match=6, env_suffix_mtp=1, env_suffix_max=2, env_gate=1,
                    max_context=2048,
                    slot0=(p_b, o_b, hit100, 120), slot1=(p_b, o_b, hit100, 120),
                ),
                "G_LOOKUP8",
            ),
            (
                CctRow(
                    "H_gate_off_explicit",
                    ("R1_MIN_MATCH_ENV", "R2_ADAPTIVE_GATE_ENV_FAILCLOSED", "R4_CCT_BEHAVIOR_SIM"),
                    cli_lookup=3, env_min_match=6, env_suffix_mtp=1, env_suffix_max=2, env_gate=0,
                    max_context=2048,
                    slot0=(p_b, o_b, hit100, 120), slot1=(p_b, o_b, hit100, 120),
                ),
                "H_GATE_OFF",
            ),
            (
                CctRow(
                    "I_partial_hit_and_ctx_boundary",
                    ("R1_MIN_MATCH_ENV", "R3_PER_SLOT_EMA_COOLDOWN", "R4_CCT_BEHAVIOR_SIM"),
                    cli_lookup=3, env_min_match=6, env_suffix_mtp=1, env_suffix_max=2, env_gate=1,
                    max_context=len(p_p3) + 60,
                    slot0=(p_p3, o_p3_mut, hit100, 96), slot1=(p_c16, o_c16, hit100, 50),
                ),
                "I_BOUNDARY",
            ),
            (
                CctRow(
                    "J_transient_single_miss_no_flap",
                    ("R1_MIN_MATCH_ENV", "R2_ADAPTIVE_GATE_ENV_FAILCLOSED", "R3_PER_SLOT_EMA_COOLDOWN", "R4_CCT_BEHAVIOR_SIM"),
                    cli_lookup=3, env_min_match=6, env_suffix_mtp=1, env_suffix_max=2, env_gate=1,
                    max_context=1024,
                    slot0=(p_j, o_j, hit100, 200), slot1=(p_j, o_j, hit100, 200),
                ),
                "J_NO_FLAP",
            ),
        ]

        for row, kind in rows:
            with self.subTest(cct_row=row.name):
                res = self._run_sim(row, bin_p=self._live_sim_bin)
                self._assert_cct_outcome(row, kind, res)

        # ---- 5 Negative Controls proving witnesses genuinely falsify broken implementations ----
        nc_old3 = self._run_sim(
            CctRow(
                "NC1_old_min_match3", (), 3, 3, 1, 2, 0, 1024,
                (p_a, o_a, hit100, 160), (p_a, o_a, hit100, 160),
            )
        )
        self.assertGreater(
            nc_old3["SLOT0"]["gt2"] / nc_old3["SLOT0"]["beats"],
            0.20,
            "Negative control NC1 failed: Scenario A did not trigger old min_match=3!",
        )

        nc_kept2 = self._run_sim(
            CctRow(
                "NC2_bug_kept2_is_hit", (), 3, 6, 1, 2, 1, 2048,
                (p_b, o_b, hit100, 120), (p_b, o_b, hit100, 120),
                bug_kept2_is_hit=1,
            )
        )
        self.assertGreater(
            nc_kept2["SLOT0"]["gt2"] / nc_kept2["SLOT0"]["beats"],
            0.75,
            "Negative control NC2 failed: Scenario B did not catch kept>=2 bug!",
        )

        # NC3a: Shared cross-slot state with hot repeating Slot 1 (240 tokens ~= 60 beats, overlapping
        # all 60 beats of Slot 0) resets Slot 0's miss streak every alternating beat, paralyzing Slot 0!
        nc_shared_hot = self._run_sim(
            CctRow(
                "NC3a_shared_paralyzes_slot0", (), 3, 6, 1, 2, 1, 2048,
                (p_b, o_b, hit100, 120), (p_c16, o_c16, hit100, 240),
                bug_shared_cooldown=1,
            )
        )
        self.assertGreater(
            nc_shared_hot["SLOT0"]["gt2"] / max(1, nc_shared_hot["SLOT0"]["beats"]),
            0.75,
            "Negative control NC3a failed: Scenario E1 did not expose hot-slot paralyzing collide-slot!",
        )

        # NC3b: Shared cross-slot state with cold-start Slot 1 lets Slot 0 trip cooldown during Slot 1's
        # warmup, leaking cross-slot cooldown skips into clean Slot 1 (which has ZERO misses of its own!).
        nc_shared_cold = self._run_sim(
            CctRow(
                "NC3b_shared_pollutes_cold_slot1", (), 3, 6, 1, 2, 1, 2048,
                (p_b, o_b, hit100, 120), (p_c32, o_c32, hit100, 160),
                bug_shared_cooldown=1,
                phase_split_tok=44,
            )
        )
        self.assertGreater(
            nc_shared_cold["SLOT1"]["cd_skips"],
            5,
            "Negative control NC3b failed: Scenario E2 did not leak Slot 0 cooldown skips into clean Slot 1!",
        )

        nc_lockout = self._run_sim(
            CctRow(
                "NC4_bug_unbounded_lockout", (), 3, 6, 1, 2, 1, 2048,
                (p_d, o_d, hit100, 300), (p_d, o_d, hit100, 300),
                bug_unbounded_lockout=1,
                phase_split_tok=60,
            )
        )
        self.assertLess(
            nc_lockout["SLOT0"]["lkept"] / max(1, nc_lockout["SLOT0"]["lb"]),
            2.1,
            "Negative control NC4 failed: Scenario D did not expose permanent lockout bug!",
        )

        nc_flap = self._run_sim(
            CctRow(
                "NC5_bug_flap_on_single_miss", (), 3, 6, 1, 2, 1, 1024,
                (p_j, o_j, hit100, 200), (p_j, o_j, hit100, 200),
                bug_flap_on_single_miss=1,
            )
        )
        self.assertGreater(
            nc_flap["SLOT0"]["max_cd"],
            0,
            "Negative control NC5 failed: Scenario J did not expose single-miss flapping bug!",
        )
        self.assertLess(
            nc_flap["SLOT0"]["sum_kept"] / max(1, nc_flap["SLOT0"]["beats"]),
            2.8,
            "Negative control NC5 failed: Scenario J flapping did not measurably degrade throughput!",
        )

    # ---- R5: Meta-QA — 3 heterogeneous Goldens (0 FP static+env+C++20 sim) + 17 mutants (100% kill) ----
    def test_r5_meta_qa_goldens_zero_fp_and_17_mutants_killed(self) -> None:
        p_b, o_b = make_adversarial_every_beat_6gram(total_gen=120, seed_base=32000)
        p_c16, o_c16 = make_periodic_stream(period=16, total_gen=160, in_prompt=True, seed_base=5200)
        p_d, o_d = make_phase_shift_stream(collide_tokens=60, repeat_tokens=240, period=16, seed_base=72000)
        p_j, o_j = make_transient_miss_periodic_stream(total_gen=200, period=16, seed_base=92000)
        hit100 = [1] * 360
        golden_dyn_rows = (
            (CctRow("G_B1", (), 3, 6, 1, 2, 1, 2048, (p_b, o_b, hit100, 120), (p_b, o_b, hit100, 120)), "B_6GRAM"),
            (CctRow("G_D", (), 3, 6, 1, 2, 1, 2048, (p_d, o_d, hit100, 300), (p_d, o_d, hit100, 300), phase_split_tok=60), "D_PHASE"),
            (CctRow("G_E", (), 3, 6, 1, 2, 1, 2048, (p_b, o_b, hit100, 120), (p_c16, o_c16, hit100, 160)), "E_HETERO"),
            (CctRow("G_H", (), 3, 6, 1, 2, 0, 2048, (p_b, o_b, hit100, 120), (p_b, o_b, hit100, 120)), "H_GATE_OFF"),
            (CctRow("G_J", (), 3, 6, 1, 2, 1, 1024, (p_j, o_j, hit100, 200), (p_j, o_j, hit100, 200)), "J_NO_FLAP"),
        )

        for label, golden in (
            ("GOLDEN_STYLE_A", GOLDEN_STYLE_A),
            ("GOLDEN_STYLE_B", GOLDEN_STYLE_B),
            ("GOLDEN_STYLE_C", GOLDEN_STYLE_C),
        ):
            with self.subTest(golden=label):
                errs = audit_all_static_and_env(golden)
                self.assertEqual(
                    errs, [], f"{label} produced false positives:\n" + "\n".join(errs)
                )
                spec = extract_live_gate_spec(strip_cpp_comments(golden))
                self.assertIsNotNone(spec, f"{label}: extract_live_gate_spec returned None")
                g_bin = self._compile_sim(f"sim_{label.lower()}", live_spec=spec)
                for row, kind in golden_dyn_rows:
                    res = self._run_sim(row, bin_p=g_bin)
                    self._assert_cct_outcome(row, kind, res)

        for mut in MUTANTS:
            with self.subTest(mutant=mut.name):
                self.assertIn(
                    mut.old,
                    GOLDEN_STYLE_A,
                    f"Mutant {mut.name}: target snippet not found in GOLDEN_STYLE_A",
                )
                mutated = GOLDEN_STYLE_A.replace(mut.old, mut.new, 1)
                errs = audit_all_static_and_env(mutated)
                self.assertTrue(
                    any(e.startswith(mut.expected_rule_prefix) for e in errs),
                    f"Mutant {mut.name} ESCAPED! Expected prefix `{mut.expected_rule_prefix}`, got: {errs}",
                )


if __name__ == "__main__":
    unittest.main()
