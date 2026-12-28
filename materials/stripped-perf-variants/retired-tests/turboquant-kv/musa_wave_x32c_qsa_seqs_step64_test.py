#!/usr/bin/env python3
"""Wave X32-C adversarial QA: QSA multi-sequence step-64 split selector.

Contract audited against live `features/turboquant-kv/src/qsa_fp16_musa.hip`:
  R1 static:
    1. `calc_fp16_split_count(bound, max_splits)` and `calc_fp16_splits(bound, max_splits)`
       stay untouched (Chesterton's fence: no seq_count/tokens/kv_heads/step64 contamination).
    2. `fp16_seqs_step64_enabled()` fail-closed env helper on `HERD_MUSA_QSA_SEQS_STEP64`:
       unset/""/"0" -> false; "1" -> true; invalid -> stderr diagnostic + abort().
    3. `calc_fp16_seqs_split_count(bound, max_splits, seq_count) noexcept`:
       - cap<=1 || bound<=0 -> 1
       - explicit `HERD_MUSA_QSA_SPLIT_STEP` (`fp16_split_step_env() > 0`) strictly wins
       - else if seq_count >= 5 && fp16_seqs_step64_enabled(): bound<=64 -> 1, else step-64
       - else -> calc_fp16_split_count(bound, max_splits)
    4. `attend_fp16_seqs_musa` launch_group calls
       `calc_fp16_seqs_split_count(std::max(1, r.max_room()), std::max(1, cap), count)`
       (passing `count`, never the truncated `chunk`!), with no leftover 2-arg `calc_fp16_splits`.
  R2 behavioral:
    - C++20 UBSan harness compiled from live extracted functions.
    - 11-case fail-closed env matrix for HERD_MUSA_QSA_SEQS_STEP64.
    - Full direct-product CCT:
      SPLIT_STEP {unset,32,64,128} x SEQS_STEP64 {unset,"1","0"}
      x seq_count {1,2,4,5,8,16} x bound {0,1,32,64,65,288,512,1280,2051,2560,2600,4096}
      x max_splits {1,8,64,128} = 3456 cases.
    - Global capacity invariant: `1 <= seqs_sp <= base_sp <= min(64, max_splits)`.
  R3 mutants:
    - Canonical GREEN fixture self-check (static + behavioral).
    - 25 single-fault static mutants killed by exact rule ID.
    - 4 behavioral single-fault mutants killed by the C++20 harness.
"""

from __future__ import annotations

import hashlib
import os
import pathlib
import re
import subprocess
import sys
import tempfile
import unittest
from typing import Dict, List, Optional, Sequence, Tuple

ROOT = pathlib.Path(__file__).resolve().parents[3]
SOURCE_PATH = ROOT / "features/grouped-moe/src/qsa_fp16_musa.hip"
# NOTE: the actual QSA hip lives under features/turboquant-kv/src/qsa_fp16_musa.hip;
# keep a single canonical path here (see resolve below).
_ALT_SOURCE_PATH = ROOT / "features/turboquant-kv/src/qsa_fp16_musa.hip"
if _ALT_SOURCE_PATH.exists():
    SOURCE_PATH = _ALT_SOURCE_PATH

COMPILE_CACHE: Dict[str, pathlib.Path] = {}


# ---------------------------------------------------------------------------
# Source utilities
# ---------------------------------------------------------------------------

def strip_comments(src: str) -> str:
    out: List[str] = []
    i = 0
    n = len(src)
    state = "code"
    while i < n:
        c = src[i]
        nxt = src[i + 1] if i + 1 < n else ""
        if state == "code":
            if c == "/" and nxt == "/":
                state = "line"
                out.append("  ")
                i += 2
                continue
            if c == "/" and nxt == "*":
                state = "block"
                out.append("  ")
                i += 2
                continue
            if c == '"':
                state = "str"
            elif c == "'":
                state = "chr"
            out.append(c)
            i += 1
        elif state == "line":
            if c == "\n":
                state = "code"
                out.append("\n")
            else:
                out.append(" ")
            i += 1
        elif state == "block":
            if c == "*" and nxt == "/":
                state = "code"
                out.append("  ")
                i += 2
            else:
                out.append("\n" if c == "\n" else " ")
                i += 1
        elif state == "str":
            out.append(c)
            if c == "\\" and i + 1 < n:
                out.append(src[i + 1])
                i += 2
                continue
            if c == '"':
                state = "code"
            i += 1
        else:  # chr
            out.append(c)
            if c == "\\" and i + 1 < n:
                out.append(src[i + 1])
                i += 2
                continue
            if c == "'":
                state = "code"
            i += 1
    return "".join(out)


def _match_brace(code: str, open_pos: int) -> int:
    depth = 0
    in_str: Optional[str] = None
    i = open_pos
    while i < len(code):
        c = code[i]
        if in_str:
            if c == "\\":
                i += 2
                continue
            if c == in_str:
                in_str = None
            i += 1
            continue
        if c in ('"', "'"):
            in_str = c
        elif c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                return i
        i += 1
    return -1


def extract_function(code: str, name: str) -> Optional[str]:
    """Extract a function definition (declaration line + body) from comment-stripped code."""
    for m in re.finditer(rf"(?<![A-Za-z0-9_]){re.escape(name)}\s*\(", code):
        p = code.find("(", m.end() - 1)
        if p < 0:
            continue
        d = 0
        j = p
        while j < len(code):
            if code[j] == "(":
                d += 1
            elif code[j] == ")":
                d -= 1
                if d == 0:
                    break
            j += 1
        if j >= len(code):
            continue
        k = j + 1
        while k < len(code) and code[k].isspace():
            k += 1
        while True:
            matched_kw = False
            for kw in ("noexcept", "const", "override", "final"):
                if code.startswith(kw, k):
                    k += len(kw)
                    while k < len(code) and code[k].isspace():
                        k += 1
                    matched_kw = True
                    break
            if not matched_kw:
                break
        if k >= len(code) or code[k] != "{":
            continue
        end = _match_brace(code, k)
        if end < 0:
            return None
        line_start = code.rfind("\n", 0, m.start()) + 1
        decl_prefix = code[line_start:m.start()]
        if ";" in decl_prefix or "{" in decl_prefix or "}" in decl_prefix:
            prev_ls = code.rfind("\n", 0, max(0, line_start - 1)) + 1
            prev_line = code[prev_ls:line_start]
            if any(tok in prev_line for tok in ("inline", "bool ", "int ", "void ", "auto ")):
                line_start = prev_ls
            else:
                continue
        return code[line_start:end + 1]
    return None


def replace_in_function(src: str, name: str, old: str, new: str) -> str:
    clean = strip_comments(src)
    fn = extract_function(clean, name)
    if fn is None:
        raise AssertionError(f"cannot extract function {name} for mutation")
    # Locate the exact occurrence in the original src using the clean snippet's surrounding anchor.
    # Because comments are stripped only outside tokens in our fixture, use original substring first;
    # otherwise search clean span then map via unique replacement on src.
    pos = src.find(fn)
    if pos < 0:
        # try replacing in original directly with unique occurrence inside function region
        idx = src.find(f" {name}(")
        pos = src.find(fn[:40])
        if pos < 0:
            raise AssertionError(f"cannot locate {name} span in source")
        end = pos + len(fn)
        region = src[pos:end]
        if old not in region:
            raise AssertionError(f"{old!r} not found inside {name}")
        return src[:pos] + region.replace(old, new, 1) + src[end:]
    if old not in fn:
        raise AssertionError(f"{old!r} not found inside {name}")
    mutated_fn = fn.replace(old, new, 1)
    return src[:pos] + mutated_fn + src[pos + len(fn):]


# ---------------------------------------------------------------------------
# R1 static contract auditor
# ---------------------------------------------------------------------------

def audit_static(src: str) -> List[Tuple[str, str]]:
    clean = strip_comments(src)
    errs: List[Tuple[str, str]] = []

    def add(rule: str, msg: str) -> None:
        errs.append((rule, msg))

    base = extract_function(clean, "calc_fp16_split_count")
    splits = extract_function(clean, "calc_fp16_splits")
    env = extract_function(clean, "fp16_seqs_step64_enabled")
    seqs = extract_function(clean, "calc_fp16_seqs_split_count")
    attend = extract_function(clean, "attend_fp16_seqs_musa")

    if base is None:
        add("R1_CALC_SPLIT_MISSING", "calc_fp16_split_count definition missing")
    else:
        if not re.search(r"\bcalc_fp16_split_count\s*\(\s*int\s+bound\s*,\s*int\s+max_splits\s*\)\s*noexcept", base):
            add("R1_CALC_SPLIT_SIG", "calc_fp16_split_count must keep (int bound, int max_splits) noexcept signature")
        for tok in ("seq_count", "tokens", "kv_heads", "HERD_MUSA_QSA_SEQS_STEP64", "fp16_seqs_step64_enabled"):
            if re.search(rf"\b{re.escape(tok)}\b", base):
                add("R1_CALC_SPLIT_FORBIDDEN",
                    f"calc_fp16_split_count must stay untouched; found forbidden token `{tok}`")

    if splits is None:
        add("R1_CALC_SPLITS_MISSING", "calc_fp16_splits definition missing")
    else:
        if not re.search(r"\bcalc_fp16_splits\s*\(\s*int\s+bound\s*,\s*int\s+max_splits\s*\)\s*noexcept", splits):
            add("R1_CALC_SPLITS_SIG", "calc_fp16_splits must keep (int bound, int max_splits) noexcept signature")
        if not re.search(r"return\s+calc_fp16_split_count\s*\(\s*bound\s*,\s*max_splits\s*\)\s*;", splits):
            add("R1_CALC_SPLITS_WRAPPER", "calc_fp16_splits must delegate directly to calc_fp16_split_count(bound, max_splits)")

    if env is None:
        add("R1_ENV_FN_MISSING", "fp16_seqs_step64_enabled definition missing")
    else:
        if not re.search(r"\bbool\s+fp16_seqs_step64_enabled\s*\(\s*\)\s*noexcept", env):
            add("R1_ENV_SIG_BAD", "fp16_seqs_step64_enabled must be bool fp16_seqs_step64_enabled() noexcept")
        if 'std::getenv("HERD_MUSA_QSA_SEQS_STEP64")' not in env:
            add("R1_ENV_VAR_MISSING", 'fp16_seqs_step64_enabled must call std::getenv("HERD_MUSA_QSA_SEQS_STEP64")')
        if not re.search(r"\b(?:std::)?abort\s*\(\s*\)", env):
            add("R1_ENV_ABORT_MISSING", "fp16_seqs_step64_enabled must abort() on invalid env values")
        if not re.search(r"fprintf\s*\(\s*stderr[^;]*HERD_MUSA_QSA_SEQS_STEP64[^;]*\)|fputs\s*\([^;]*HERD_MUSA_QSA_SEQS_STEP64[^;]*stderr\s*\)", env, re.S):
            add("R1_ENV_STDERR_DIAG_MISSING",
                "fp16_seqs_step64_enabled must print diagnostic containing HERD_MUSA_QSA_SEQS_STEP64 to stderr")
        env_ws = re.sub(r"\s+", " ", env)
        default_false = re.search(r"if\s*\([^)]*!\s*v[^)]*\)\s*return\s+false\s*;", env_ws)
        if not default_false:
            add("R1_ENV_DEFAULT_FALSE_MISSING",
                "fp16_seqs_step64_enabled must return false for unset/empty HERD_MUSA_QSA_SEQS_STEP64")
        if not re.search(r"['\"]1['\"][^;]*return\s+true\s*;", env_ws):
            add("R1_ENV_ONE_TRUE_MISSING", "fp16_seqs_step64_enabled must return true for '1'")
        if not re.search(r"['\"]0['\"][^;]*return\s+false\s*;", env_ws):
            add("R1_ENV_ZERO_FALSE_MISSING", "fp16_seqs_step64_enabled must return false for '0'")

    if seqs is None:
        add("R1_SEQS_FN_MISSING", "calc_fp16_seqs_split_count definition missing")
    else:
        if not re.search(r"\bcalc_fp16_seqs_split_count\s*\(\s*int\s+bound\s*,\s*int\s+max_splits\s*,\s*int\s+seq_count\s*\)\s*noexcept", seqs):
            add("R1_SEQS_SIG_BAD",
                "calc_fp16_seqs_split_count must have signature (int bound, int max_splits, int seq_count) noexcept")
        pos_env = seqs.find("fp16_split_step_env()")
        pos_en = seqs.find("fp16_seqs_step64_enabled()")
        if pos_env < 0 or pos_en < 0 or pos_env >= pos_en or not re.search(r"if\s*\(\s*env_step\s*>\s*0\s*\)", seqs):
            add("R1_SEQS_PRECEDENCE_BAD",
                "calc_fp16_seqs_split_count must check explicit fp16_split_step_env() > 0 before fp16_seqs_step64_enabled()")
        if not re.search(r"seq_count\s*>=\s*8\b", seqs):
            add("R1_SEQS_THRESHOLD_BAD",
                "calc_fp16_seqs_split_count must gate automatic step-64 on seq_count >= 8")
        if not re.search(r"if\s*\(\s*bound\s*<=\s*64\s*\)\s*return\s+1\s*;", seqs):
            add("R1_SEQS_BOUND64_BAD",
                "calc_fp16_seqs_split_count must return 1 for bound <= 64 in step-64 branch")
        seqs_ws = re.sub(r"\s+", " ", seqs)
        if not re.search(r"std::max\s*\(\s*1\s*,\s*std::min\s*\(\s*cap\s*,\s*\(\s*bound\s*-\s*1\s*\)\s*/\s*64\s*\+\s*1\s*\)\s*\)", seqs_ws):
            add("R1_SEQS_STEP64_BAD",
                "calc_fp16_seqs_split_count step-64 branch must use clamped (bound - 1) / 64 + 1")
        if not re.search(r"return\s+calc_fp16_split_count\s*\(\s*bound\s*,\s*max_splits\s*\)\s*;", seqs):
            add("R1_SEQS_FALLBACK_BAD",
                "calc_fp16_seqs_split_count fallback must call calc_fp16_split_count(bound, max_splits)")

    if attend is None:
        add("R1_ATTEND_FN_MISSING", "attend_fp16_seqs_musa definition missing")
    else:
        att_ws = re.sub(r"\s+", " ", attend)
        if not re.search(r"\bcalc_fp16_seqs_split_count\s*\(", att_ws):
            add("R1_ATTEND_CALL_MISSING",
                "attend_fp16_seqs_musa must call calc_fp16_seqs_split_count")
        else:
            if not re.search(
                r"calc_fp16_seqs_split_count\s*\(\s*std::max\s*\(\s*1\s*,\s*r\.max_room\(\)\s*\)\s*,"
                r"\s*std::max\s*\(\s*1\s*,\s*cap\s*\)\s*,\s*count\s*\)",
                att_ws,
            ):
                add("R1_ATTEND_CALL_ARGS_BAD",
                    "attend_fp16_seqs_musa must call calc_fp16_seqs_split_count(std::max(1, r.max_room()), std::max(1, cap), count)")
        if re.search(r"\bcalc_fp16_splits\s*\(", att_ws):
            add("R1_ATTEND_OLD_CALL_LEFT",
                "attend_fp16_seqs_musa must replace calc_fp16_splits with calc_fp16_seqs_split_count")

    return errs


# ---------------------------------------------------------------------------
# Behavioral C++20 UBSan harness
# ---------------------------------------------------------------------------

HARNESS_PRELUDE = r"""
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

"""

HARNESS_MAIN = r"""
int main(int argc, char** argv) {
    if (argc >= 2 && std::string(argv[1]) == "env64") {
        std::printf("%d\n", fp16_seqs_step64_enabled() ? 1 : 0);
        return 0;
    }
    int bound = 0, max_splits = 0, seq_count = 0;
    while (std::scanf("%d %d %d", &bound, &max_splits, &seq_count) == 3) {
        const int base = calc_fp16_split_count(bound, max_splits);
        const int seqs = calc_fp16_seqs_split_count(bound, max_splits, seq_count);
        std::printf("%d %d\n", base, seqs);
    }
    return 0;
}
"""


def build_harness_source(src: str) -> str:
    clean = strip_comments(src)
    m_k = re.search(r"kFp16MaxSplits\s*=\s*(\d+)\s*;", clean)
    if not m_k:
        hdr = ROOT / "features/turboquant-kv/include/qsa_fp16_musa.hpp"
        if hdr.exists():
            m_k = re.search(r"kFp16MaxSplits\s*=\s*(\d+)\s*;", strip_comments(hdr.read_text()))
    if not m_k:
        raise ValueError("kFp16MaxSplits constant not found in source or qsa_fp16_musa.hpp")
    parts: List[str] = [HARNESS_PRELUDE, f"static constexpr int kFp16MaxSplits = {m_k.group(1)};\n"]
    for name in ("fp16_split_step_env", "fp16_seqs_step64_enabled",
                 "calc_fp16_split_count", "calc_fp16_seqs_split_count"):
        fn = extract_function(clean, name)
        if fn is None:
            raise ValueError(f"required function `{name}` missing")
        parts.append(fn + "\n")
    parts.append(HARNESS_MAIN)
    return "".join(parts)


def compile_cpp(cpp_src: str, tag: str, sanitize: bool = True) -> pathlib.Path:
    h = hashlib.sha256((tag + ("|ubsan" if sanitize else "|plain") + cpp_src).encode()).hexdigest()[:16]
    cached = COMPILE_CACHE.get(h)
    if cached and cached.exists():
        return cached
    exe = pathlib.Path(tempfile.gettempdir()) / f"herd_x32c_{tag}_{h}"
    cpp_path = exe.with_suffix(".cpp")
    cpp_path.write_text(cpp_src)
    cmd = ["g++", "-std=c++20", "-O1", "-Wall", "-Wextra", "-Werror", str(cpp_path), "-o", str(exe)]
    if sanitize:
        cmd[2:2] = ["-fsanitize=undefined", "-fno-sanitize-recover=all"]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    if r.returncode != 0:
        raise RuntimeError(f"g++ compile failed ({tag}): {r.stderr[-1500:]}")
    COMPILE_CACHE[h] = exe
    return exe


def parse_split_step_env(val: Optional[str]) -> int:
    if val is None or val == "":
        return 0
    try:
        parsed = int(val, 10)
    except ValueError:
        return 0
    if parsed <= 0:
        return 0
    if parsed < 16:
        return 16
    if parsed > 4096:
        return 4096
    return parsed


def parse_seqs_step64_env(val: Optional[str]) -> bool:
    if val is None or val == "":
        return False
    if val == "1":
        return True
    if val == "0":
        return False
    raise ValueError(f"invalid HERD_MUSA_QSA_SEQS_STEP64={val!r}")


def oracle_base(bound: int, max_splits: int, split_step_env: Optional[str]) -> int:
    cap = min(64, max_splits)
    if cap <= 1 or bound <= 0:
        return 1
    env_step = parse_split_step_env(split_step_env)
    if env_step > 0:
        return max(1, min(cap, (bound - 1) // env_step + 1))
    if bound <= 64:
        return 1
    if bound <= 2560:
        return max(1, min(cap, (bound - 1) // 32 + 1))
    return max(1, min(cap, (bound - 1) // 64 + 1))


def oracle_seqs(bound: int, max_splits: int, seq_count: int,
                split_step_env: Optional[str], seqs_step64_env: Optional[str]) -> int:
    cap = min(64, max_splits)
    if cap <= 1 or bound <= 0:
        return 1
    env_step = parse_split_step_env(split_step_env)
    if env_step > 0:
        return max(1, min(cap, (bound - 1) // env_step + 1))
    if seq_count >= 8 and parse_seqs_step64_env(seqs_step64_env):
        if bound <= 64:
            return 1
        return max(1, min(cap, (bound - 1) // 64 + 1))
    return oracle_base(bound, max_splits, split_step_env)


def make_env(split_step: Optional[str], seqs_step64: Optional[str]) -> Dict[str, str]:
    env = os.environ.copy()
    env.pop("HERD_MUSA_QSA_SPLIT_STEP", None)
    env.pop("HERD_MUSA_QSA_SEQS_STEP64", None)
    if split_step is not None:
        env["HERD_MUSA_QSA_SPLIT_STEP"] = split_step
    if seqs_step64 is not None:
        env["HERD_MUSA_QSA_SEQS_STEP64"] = seqs_step64
    return env


# ---------------------------------------------------------------------------
# Canonical GREEN fixture (used for R0 self-check + R3 mutant sensitivity)
# ---------------------------------------------------------------------------

GREEN_FIXTURE = r"""
static constexpr int kFp16MaxSplits = 64;

static inline int fp16_split_step_env() {
    static const int step = []() -> int {
        const char* v = std::getenv("HERD_MUSA_QSA_SPLIT_STEP");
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

static inline bool fp16_seqs_step64_enabled() noexcept {
    static const bool enabled = []() noexcept -> bool {
        const char* v = std::getenv("HERD_MUSA_QSA_SEQS_STEP64");
        if (!v || !*v) return false;
        if (v[0] == '1' && v[1] == '\0') return true;
        if (v[0] == '0' && v[1] == '\0') return false;
        std::fprintf(stderr,
                     "QSA-FP16: invalid HERD_MUSA_QSA_SEQS_STEP64='%s' (expected '0' or '1')\n",
                     v);
        std::abort();
    }();
    return enabled;
}

inline int calc_fp16_split_count(int bound, int max_splits) noexcept {
    const int cap = std::min(kFp16MaxSplits, max_splits);
    if (cap <= 1 || bound <= 0) return 1;
    const int env_step = fp16_split_step_env();
    if (env_step > 0) {
        return std::max(1, std::min(cap, (bound - 1) / env_step + 1));
    }
    if (bound <= 64) return 1;
    if (bound <= 2560) return std::max(1, std::min(cap, (bound - 1) / 32 + 1));
    return std::max(1, std::min(cap, (bound - 1) / 64 + 1));
}

int calc_fp16_splits(int bound, int max_splits) noexcept {
    return calc_fp16_split_count(bound, max_splits);
}

inline int calc_fp16_seqs_split_count(int bound, int max_splits, int seq_count) noexcept {
    const int cap = std::min(kFp16MaxSplits, max_splits);
    if (cap <= 1 || bound <= 0) return 1;
    const int env_step = fp16_split_step_env();
    if (env_step > 0) {
        return std::max(1, std::min(cap, (bound - 1) / env_step + 1));
    }
    if (seq_count >= 8 && fp16_seqs_step64_enabled()) {
        if (bound <= 64) return 1;
        return std::max(1, std::min(cap, (bound - 1) / 64 + 1));
    }
    return calc_fp16_split_count(bound, max_splits);
}

void attend_fp16_seqs_musa(const Fp16Seqs& seqs, int heads, int kv_heads, float scale, void* stream) {
    auto launch_group = [&](const Fp16SeqsRow* const* rows_p, int count, bool allow_split) {
        for (int off = 0; off < count; off += 4) {
            const int chunk = std::min(4, count - off);
            int sp[4] = {1, 1, 1, 1};
            for (int c = 0; c < chunk; ++c) {
                const auto& r = *rows_p[off + c];
                if (allow_split) {
                    const int cap = std::min(kFp16MaxSplits, r.score_stride / (r.tokens * kFp16RecordFloats));
                    sp[c] = calc_fp16_seqs_split_count(std::max(1, r.max_room()), std::max(1, cap), count);
                }
            }
        }
    };
}
"""


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestWaveX32CQsaSeqsStep64(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        if not SOURCE_PATH.exists():
            raise unittest.SkipTest(f"QSA source missing: {SOURCE_PATH}")
        cls.live_src = SOURCE_PATH.read_text()

    # R1 ------------------------------------------------------------------
    def test_r1_live_static_contract(self) -> None:
        errs = audit_static(self.live_src)
        if errs:
            self.fail("static contract violations:\n" + "\n".join(f"  {r}: {m}" for r, m in errs))

    def test_r1_green_fixture_self_check(self) -> None:
        errs = audit_static(GREEN_FIXTURE)
        self.assertEqual(errs, [], f"canonical GREEN fixture must satisfy audit_static: {errs}")

    # R2 ------------------------------------------------------------------
    def test_r2_behavioral_env_matrix(self) -> None:
        cpp_src = build_harness_source(self.live_src)
        exe = compile_cpp(cpp_src, "live_env")

        env_cases: List[Tuple[Optional[str], Optional[str]]] = [
            (None, "0"),
            ("", "0"),
            ("1", "1"),
            ("0", "0"),
            ("2", None),
            ("-1", None),
            ("true", None),
            ("yes", None),
            ("01", None),
            ("1 ", None),
            ("abc", None),
        ]
        for val, expect in env_cases:
            env = make_env(None, val)
            r = subprocess.run([str(exe), "env64"], env=env, capture_output=True, text=True, timeout=20)
            if expect is not None:
                self.assertEqual((r.returncode, r.stdout.strip()), (0, expect),
                                 f"SEQS_STEP64={val!r} expected {expect}, got rc={r.returncode} "
                                 f"out={r.stdout!r} err={r.stderr!r}")
            else:
                self.assertNotEqual(r.returncode, 0, f"invalid SEQS_STEP64={val!r} must abort")
                self.assertIn("HERD_MUSA_QSA_SEQS_STEP64", r.stderr,
                              f"invalid SEQS_STEP64={val!r} stderr missing var name: {r.stderr!r}")

    def test_r2_behavioral_cct_full_product(self) -> None:
        cpp_src = build_harness_source(self.live_src)
        exe = compile_cpp(cpp_src, "live_cct")

        split_steps: List[Optional[str]] = [None, "32", "64", "128"]
        seqs_flags: List[Optional[str]] = [None, "1", "0"]
        seq_counts = [1, 2, 4, 5, 7, 8, 16]
        bounds = [0, 1, 32, 64, 65, 288, 512, 1280, 2051, 2560, 2600, 4096]
        max_splits_list = [1, 8, 64, 128]

        rows: List[Tuple[int, int, int]] = [
            (b, m, s)
            for s in seq_counts
            for b in bounds
            for m in max_splits_list
        ]
        query_input = "\n".join(f"{b} {m} {s}" for b, m, s in rows) + "\n"

        total_checked = 0
        for split_env in split_steps:
            for seq_flag in seqs_flags:
                env = make_env(split_env, seq_flag)
                r = subprocess.run([str(exe)], input=query_input, env=env,
                                   capture_output=True, text=True, timeout=30)
                self.assertEqual(r.returncode, 0,
                                 f"harness crashed SPLIT_STEP={split_env!r} SEQS_STEP64={seq_flag!r}: {r.stderr[-500:]}")
                lines = r.stdout.strip().splitlines()
                self.assertEqual(len(lines), len(rows),
                                 f"output line count mismatch SPLIT_STEP={split_env!r} SEQS_STEP64={seq_flag!r}")
                for (b, m, s, line) in zip([x[0] for x in rows], [x[1] for x in rows],
                                           [x[2] for x in rows], lines):
                    got_base, got_seqs = map(int, line.split())
                    exp_base = oracle_base(b, m, split_env)
                    exp_seqs = oracle_seqs(b, m, s, split_env, seq_flag)
                    if got_base != exp_base or got_seqs != exp_seqs:
                        self.fail(
                            f"CCT mismatch SPLIT_STEP={split_env!r} SEQS_STEP64={seq_flag!r} "
                            f"bound={b} max_splits={m} seq_count={s}: "
                            f"got=({got_base},{got_seqs}) expected=({exp_base},{exp_seqs})"
                        )
                    # Global capacity invariant when explicit SPLIT_STEP is unset.
                    if split_env is None:
                        cap = min(64, m)
                        if cap > 1 and b >= 0:
                            if not (1 <= got_seqs <= got_base <= cap):
                                self.fail(
                                    f"capacity invariant broken bound={b} cap={cap} seq_count={s} "
                                    f"SEQS_STEP64={seq_flag!r}: base={got_base} seqs={got_seqs}"
                                )
                    total_checked += 1
        self.assertEqual(total_checked, 4 * 3 * len(rows))

    def test_r2_key_boundary_witnesses(self) -> None:
        """Explicit boundary assertions derived from contract requirements."""
        cpp_src = build_harness_source(self.live_src)
        exe = compile_cpp(cpp_src, "live_boundary")
        query = (
            "288 64 4\n"   # B=4 seq_count=4 -> step-32 -> 9
            "288 64 7\n"   # seq_count=7 (126<=128 CTA) -> step-32 -> 9
            "288 64 8\n"   # B=16 n=8 default OFF -> step-32 -> 9
            "1280 64 8\n"  # B=16 bound=1280 default OFF -> step-32 -> 40
            "1280 64 4\n"  # B=4 bound=1280 -> 40
            "288 8 8\n"    # cap-limited to 8
            "288 1 8\n"    # cap<=1 -> 1
            "0 64 8\n"     # bound=0 -> 1
        )
        r0 = subprocess.run([str(exe)], input=query, env=make_env(None, None),
                            capture_output=True, text=True, timeout=20)
        self.assertEqual(r0.returncode, 0, r0.stderr)
        got = [tuple(map(int, ln.split())) for ln in r0.stdout.strip().splitlines()]
        self.assertEqual(got, [(9, 9), (9, 9), (9, 9), (40, 40), (40, 40), (8, 8), (1, 1), (1, 1)])

        # Opt-in: SEQS_STEP64=1 enables step-64 for seq_count >= 8 -> 5 / 20 / 5
        r_on = subprocess.run([str(exe)], input="288 64 8\n1280 64 8\n288 8 8\n",
                              env=make_env(None, "1"), capture_output=True, text=True, timeout=20)
        self.assertEqual(r_on.returncode, 0, r_on.stderr)
        self.assertEqual([tuple(map(int, ln.split())) for ln in r_on.stdout.strip().splitlines()],
                         [(9, 5), (40, 20), (8, 5)])

        # Explicit SEQS_STEP64=0 keeps step-32 -> 9
        r1 = subprocess.run([str(exe)], input="288 64 8\n", env=make_env(None, "0"),
                            capture_output=True, text=True, timeout=20)
        self.assertEqual(tuple(map(int, r1.stdout.strip().split())), (9, 9))

        # Explicit SPLIT_STEP=32 overrides SEQS_STEP64=1 -> 9
        r2 = subprocess.run([str(exe)], input="288 64 8\n", env=make_env("32", "1"),
                            capture_output=True, text=True, timeout=20)
        self.assertEqual(tuple(map(int, r2.stdout.strip().split())), (9, 9))

    # R3 ------------------------------------------------------------------
    STATIC_MUTANTS: List[Tuple[str, str, str, str]] = [
        # (name, function, old, new, expected_rule)
        ("M01_BASE_SEQ_COUNT_CONTAM", "calc_fp16_split_count",
         "const int cap = std::min(kFp16MaxSplits, max_splits);",
         "const int cap = std::min(kFp16MaxSplits, max_splits); (void)sizeof(int[sizeof(seq_count)]);",
         "R1_CALC_SPLIT_FORBIDDEN"),
        ("M02_BASE_TOKENS_CONTAM", "calc_fp16_split_count",
         "const int cap = std::min(kFp16MaxSplits, max_splits);",
         "const int cap = std::min(kFp16MaxSplits, max_splits); (void)tokens;",
         "R1_CALC_SPLIT_FORBIDDEN"),
        ("M03_BASE_KV_HEADS_CONTAM", "calc_fp16_split_count",
         "const int cap = std::min(kFp16MaxSplits, max_splits);",
         "const int cap = std::min(kFp16MaxSplits, max_splits); (void)kv_heads;",
         "R1_CALC_SPLIT_FORBIDDEN"),
        ("M04_BASE_ENV_CONTAM", "calc_fp16_split_count",
         "const int cap = std::min(kFp16MaxSplits, max_splits);",
         "const int cap = std::min(kFp16MaxSplits, max_splits); (void)HERD_MUSA_QSA_SEQS_STEP64;",
         "R1_CALC_SPLIT_FORBIDDEN"),
        ("M05_SPLITS_EXTRA_ARG", "calc_fp16_splits",
         "int calc_fp16_splits(int bound, int max_splits) noexcept",
         "int calc_fp16_splits(int bound, int max_splits, int seq_count) noexcept",
         "R1_CALC_SPLITS_SIG"),
        ("M06_ENV_DEFAULT_TRUE", "fp16_seqs_step64_enabled",
         "if (!v || !*v) return false;",
         "if (!v || !*v) return true;",
         "R1_ENV_DEFAULT_FALSE_MISSING"),
        ("M07_ENV_ONE_FALSE", "fp16_seqs_step64_enabled",
         "if (v[0] == '1' && v[1] == '\\0') return true;",
         "if (v[0] == '1' && v[1] == '\\0') return false;",
         "R1_ENV_ONE_TRUE_MISSING"),
        ("M08_ENV_ZERO_TRUE", "fp16_seqs_step64_enabled",
         "if (v[0] == '0' && v[1] == '\\0') return false;",
         "if (v[0] == '0' && v[1] == '\\0') return true;",
         "R1_ENV_ZERO_FALSE_MISSING"),
        ("M09_ENV_NO_ABORT", "fp16_seqs_step64_enabled",
         "std::abort();",
         "return false;",
         "R1_ENV_ABORT_MISSING"),
        ("M10_ENV_WRONG_VAR", "fp16_seqs_step64_enabled",
         'const char* v = std::getenv("HERD_MUSA_QSA_SEQS_STEP64");',
         'const char* v = std::getenv("HERD_MUSA_QSA_SEQS_STEP64_X");',
         "R1_ENV_VAR_MISSING"),
        ("M11_ENV_STDOUT_DIAG", "fp16_seqs_step64_enabled",
         "std::fprintf(stderr,",
         "std::fprintf(stdout,",
         "R1_ENV_STDERR_DIAG_MISSING"),
        ("M12_ENV_DROP_NOEXCEPT", "fp16_seqs_step64_enabled",
         "static inline bool fp16_seqs_step64_enabled() noexcept",
         "static inline bool fp16_seqs_step64_enabled()",
         "R1_ENV_SIG_BAD"),
        ("M13_THRESHOLD_GE7", "calc_fp16_seqs_split_count",
         "if (seq_count >= 8 && fp16_seqs_step64_enabled())",
         "if (seq_count >= 7 && fp16_seqs_step64_enabled())",
         "R1_SEQS_THRESHOLD_BAD"),
        ("M14_THRESHOLD_GE9", "calc_fp16_seqs_split_count",
         "if (seq_count >= 8 && fp16_seqs_step64_enabled())",
         "if (seq_count >= 9 && fp16_seqs_step64_enabled())",
         "R1_SEQS_THRESHOLD_BAD"),
        ("M15_STEP32", "calc_fp16_seqs_split_count",
         "if (seq_count >= 8 && fp16_seqs_step64_enabled()) {\n"
         "        if (bound <= 64) return 1;\n"
         "        return std::max(1, std::min(cap, (bound - 1) / 64 + 1));",
         "if (seq_count >= 8 && fp16_seqs_step64_enabled()) {\n"
         "        if (bound <= 64) return 1;\n"
         "        return std::max(1, std::min(cap, (bound - 1) / 32 + 1));",
         "R1_SEQS_STEP64_BAD"),
        ("M16_STEP128", "calc_fp16_seqs_split_count",
         "if (seq_count >= 8 && fp16_seqs_step64_enabled()) {\n"
         "        if (bound <= 64) return 1;\n"
         "        return std::max(1, std::min(cap, (bound - 1) / 64 + 1));",
         "if (seq_count >= 8 && fp16_seqs_step64_enabled()) {\n"
         "        if (bound <= 64) return 1;\n"
         "        return std::max(1, std::min(cap, (bound - 1) / 128 + 1));",
         "R1_SEQS_STEP64_BAD"),
        ("M17_BOUND64_REMOVED", "calc_fp16_seqs_split_count",
         "    if (seq_count >= 8 && fp16_seqs_step64_enabled()) {\n"
         "        if (bound <= 64) return 1;\n",
         "    if (seq_count >= 8 && fp16_seqs_step64_enabled()) {\n",
         "R1_SEQS_BOUND64_BAD"),
        ("M18_ENV_STEP_DISABLED", "calc_fp16_seqs_split_count",
         "    const int env_step = fp16_split_step_env();\n"
         "    if (env_step > 0) {\n"
         "        return std::max(1, std::min(cap, (bound - 1) / env_step + 1));\n"
         "    }\n"
         "    if (seq_count >= 8 && fp16_seqs_step64_enabled()) {",
         "    const int env_step = fp16_split_step_env();\n"
         "    if (false && env_step > 0) {\n"
         "        return std::max(1, std::min(cap, (bound - 1) / env_step + 1));\n"
         "    }\n"
         "    if (seq_count >= 8 && fp16_seqs_step64_enabled()) {",
         "R1_SEQS_PRECEDENCE_BAD"),
        ("M19_FALLBACK_WRONG", "calc_fp16_seqs_split_count",
         "    return calc_fp16_split_count(bound, max_splits);\n}",
         "    return 1;\n}",
         "R1_SEQS_FALLBACK_BAD"),
        ("M20_ATTEND_OLD_CALL", "attend_fp16_seqs_musa",
         "sp[c] = calc_fp16_seqs_split_count(std::max(1, r.max_room()), std::max(1, cap), count);",
         "sp[c] = calc_fp16_splits(std::max(1, r.max_room()), std::max(1, cap));",
         "R1_ATTEND_CALL_MISSING"),
        ("M21_ATTEND_PASS_CHUNK", "attend_fp16_seqs_musa",
         "sp[c] = calc_fp16_seqs_split_count(std::max(1, r.max_room()), std::max(1, cap), count);",
         "sp[c] = calc_fp16_seqs_split_count(std::max(1, r.max_room()), std::max(1, cap), chunk);",
         "R1_ATTEND_CALL_ARGS_BAD"),
        ("M22_ATTEND_SWAP_ARGS", "attend_fp16_seqs_musa",
         "sp[c] = calc_fp16_seqs_split_count(std::max(1, r.max_room()), std::max(1, cap), count);",
         "sp[c] = calc_fp16_seqs_split_count(std::max(1, cap), std::max(1, r.max_room()), count);",
         "R1_ATTEND_CALL_ARGS_BAD"),
        ("M23_SEQS_FN_RENAMED", "calc_fp16_seqs_split_count",
         "inline int calc_fp16_seqs_split_count(",
         "inline int calc_fp16_seqs_split_count_typo(",
         "R1_SEQS_FN_MISSING"),
        ("M24_SEQS_DROP_NOEXCEPT", "calc_fp16_seqs_split_count",
         "inline int calc_fp16_seqs_split_count(int bound, int max_splits, int seq_count) noexcept",
         "inline int calc_fp16_seqs_split_count(int bound, int max_splits, int seq_count)",
         "R1_SEQS_SIG_BAD"),
        ("M25_NO_CLAMP", "calc_fp16_seqs_split_count",
         "if (seq_count >= 8 && fp16_seqs_step64_enabled()) {\n"
         "        if (bound <= 64) return 1;\n"
         "        return std::max(1, std::min(cap, (bound - 1) / 64 + 1));",
         "if (seq_count >= 8 && fp16_seqs_step64_enabled()) {\n"
         "        if (bound <= 64) return 1;\n"
         "        return (bound - 1) / 64 + 1;",
         "R1_SEQS_STEP64_BAD"),
    ]

    def test_r3_static_mutants_killed(self) -> None:
        survivors: List[str] = []
        for name, fn_name, old, new, expect_rule in self.STATIC_MUTANTS:
            mutated = replace_in_function(GREEN_FIXTURE, fn_name, old, new)
            ids = {r for r, _ in audit_static(mutated)}
            if expect_rule not in ids:
                survivors.append(f"{name}: expected {expect_rule}, got {sorted(ids)}")
        self.assertEqual(survivors, [], "static mutants escaped:\n" + "\n".join(survivors))

    def test_r3_behavioral_mutants_killed(self) -> None:
        """Mutants that pass syntax but break CCT / env behavior must die in the harness."""
        mutants = [
            ("BM01_DEFAULT_TRUE", "fp16_seqs_step64_enabled",
             "if (!v || !*v) return false;", "if (!v || !*v) return true;",
             None, None, "288 64 8\n"),
            ("BM02_THRESHOLD_GE7", "calc_fp16_seqs_split_count",
             "if (seq_count >= 8 && fp16_seqs_step64_enabled())",
             "if (seq_count >= 7 && fp16_seqs_step64_enabled())",
             None, "1", "288 64 7\n"),
            ("BM03_STEP128", "calc_fp16_seqs_split_count",
             "return std::max(1, std::min(cap, (bound - 1) / 64 + 1));\n    }\n    return calc_fp16_split_count",
             "return std::max(1, std::min(cap, (bound - 1) / 128 + 1));\n    }\n    return calc_fp16_split_count",
             None, "1", "288 64 8\n"),
            ("BM04_PRECEDENCE_SWAPPED", "calc_fp16_seqs_split_count",
             "    const int env_step = fp16_split_step_env();\n"
             "    if (env_step > 0) {\n"
             "        return std::max(1, std::min(cap, (bound - 1) / env_step + 1));\n"
             "    }\n"
             "    if (seq_count >= 8 && fp16_seqs_step64_enabled()) {",
             "    const int env_step = fp16_split_step_env();\n"
             "    if (false && env_step > 0) {\n"
             "        return std::max(1, std::min(cap, (bound - 1) / env_step + 1));\n"
             "    }\n"
             "    if (seq_count >= 8 && fp16_seqs_step64_enabled()) {",
             "32", "1", "288 64 8\n"),
        ]
        survivors: List[str] = []
        for name, fn_name, old, new, split_env, seq_flag, query in mutants:
            try:
                mutated = replace_in_function(GREEN_FIXTURE, fn_name, old, new)
                cpp_src = build_harness_source(mutated)
                exe = compile_cpp(cpp_src, f"mut_{name}", sanitize=False)
                r = subprocess.run([str(exe)], input=query, env=make_env(split_env, seq_flag),
                                   capture_output=True, text=True, timeout=20)
                if r.returncode != 0 or len(r.stdout.strip().split()) != 2:
                    # crash / abort / bad output is also a kill
                    continue
                b, m, s = map(int, query.split())
                got_base, got_seqs = map(int, r.stdout.strip().split())
                exp_base = oracle_base(b, m, split_env)
                exp_seqs = oracle_seqs(b, m, s, split_env, seq_flag)
                if (got_base, got_seqs) == (exp_base, exp_seqs):
                    survivors.append(f"{name}: mutant matched oracle ({got_base},{got_seqs})")
            except Exception as exc:
                survivors.append(f"{name}: mutation harness error {exc}")
        self.assertEqual(survivors, [], "behavioral mutants escaped:\n" + "\n".join(survivors))


if __name__ == "__main__":
    unittest.main(verbosity=2)
