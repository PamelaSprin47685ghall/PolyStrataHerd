#!/usr/bin/env python3
"""Wave X35-A adversarial QA: 8-seq merged QSA scan+merge kernels (`qsa_fp16_musa.hip`).

Contract audited (ordered requirements N = 4):
  R1  R1_STATIC_CONTRACT_AND_FAIL_CLOSED_ENV
      - `fp16_seqs8_enabled()` on `HERD_MUSA_QSA_FP16_SEQS8`:
        unset/""/"1" -> true; "0" -> false; invalid -> stderr diagnostic + abort().
      - `struct Fp16Seqs8ScanArgs` (8 slots: q, out, kc, vc, at, sc, keys, sr, rc, toks,
        stride, splits, rb) and `struct Fp16Seqs8MergeArgs` (8 slots: out, sc, toks, stride,
        splits, rb) exist.
      - `ov_fp16_seqs8_scan_kernel<bool DirectSplit1>`: `__launch_bounds__(128, 4)`,
        0 `__shfl*`, explicit `switch (slot)` covering case 0..7, no dynamic struct
        indexing (`args.<field>[slot]`), slot/t/split guards, calls `ov_fp16_scan_core`.
      - `ov_fp16_seqs8_merge_kernel`: `__launch_bounds__(256, 4)`, 0 `__shfl*`,
        explicit `switch (slot)` covering case 0..7, no dynamic indexing, slot/t guards,
        calls `ov_fp16_merge_core`.
      - Original `ov_fp16_seqs4_scan_kernel` and `ov_fp16_seqs4_merge_kernel` intact.
      - `attend_fp16_seqs_musa` preserves `calc_fp16_seqs_split_count(std::max(1, r.max_room()),
        std::max(1, cap), count)` and gates seqs8 on `fp16_seqs8_enabled() && count > 4`
        with chunk cap 8 (`std::min(8, rem)`).
  R2  R2_ENV_FAIL_CLOSED_CCT
      - 10-point subprocess CCT for `HERD_MUSA_QSA_FP16_SEQS8` (4 valid + 6 invalid).
  R3  R3_CPP20_UBSAN_DISPATCH_AND_SLOT_MAPPING_ORACLE
      - Live-extracted `attend_fp16_seqs_musa` compiled with C++20 UBSan and stub kernels
        recording launch grid/block/name/flags/per-slot args.
      - 17 cases covering count {1,4,5,7,8,9,12,16}, token mixes, split/direct partitioning,
        varied split caps/bounds, ph128 on/off, heads (16,2)/(8,1), and direct1_max=512
        trimming + fallback. Verifies every active slot's fields 1:1 with input rows and
        strict 0-ULP slot/stride/splits equivalence between seqs8-ON and seqs8-OFF paths.
  R4  R4_ADVERSARIAL_SINGLE_FAULT_MUTANTS
      - 20 single-fault mutants (static + behavioral) each killed by exact expected rule id
        or behavioral harness diagnostic.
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
HIP_PATH = ROOT / "features/turboquant-kv/src/qsa_fp16_musa.hip"
HPP_PATH = ROOT / "features/turboquant-kv/include/qsa_fp16_musa.hpp"
CACHE_DIR = pathlib.Path(tempfile.gettempdir()) / "herd_qa_wave_x35a_qsa_seqs8_cache"
ENV_VAR = "HERD_MUSA_QSA_FP16_SEQS8"
ENV_DIRECT1 = "HERD_MUSA_QSA_FP16_DIRECT1_MAX"
ENV_STEP64 = "HERD_MUSA_QSA_SEQS_STEP64"


# ===========================================================================
# Comment stripping & brace-matching source utilities
# ===========================================================================

def strip_comments(src: str) -> str:
    out: List[str] = []
    i, n = 0, len(src)
    while i < n:
        c = src[i]
        if c == "/" and i + 1 < n and src[i + 1] == "/":
            while i < n and src[i] != "\n":
                i += 1
        elif c == "/" and i + 1 < n and src[i + 1] == "*":
            i += 2
            while i + 1 < n and not (src[i] == "*" and src[i + 1] == "/"):
                if src[i] == "\n":
                    out.append("\n")
                i += 1
            i += 2
        elif c in ('"', "'"):
            q = c
            out.append(c)
            i += 1
            while i < n:
                ch = src[i]
                out.append(ch)
                i += 1
                if ch == "\\" and i < n:
                    out.append(src[i])
                    i += 1
                elif ch == q:
                    break
        else:
            out.append(c)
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


def _match_paren(code: str, open_pos: int) -> int:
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
        elif c == "(":
            depth += 1
        elif c == ")":
            depth -= 1
            if depth == 0:
                return i
        i += 1
    return -1


def _skip_attrs(code: str, k: int) -> int:
    while k < len(code) and code[k].isspace():
        k += 1
    while True:
        matched = False
        for kw in ("noexcept", "const", "override", "final"):
            if code.startswith(kw, k):
                k += len(kw)
                while k < len(code) and code[k].isspace():
                    k += 1
                matched = True
                break
        if not matched:
            break
    return k


def extract_function(code: str, name: str, required: bool = True) -> Optional[str]:
    for m in re.finditer(rf"(?<![A-Za-z0-9_]){re.escape(name)}\s*\(", code):
        p = code.find("(", m.end() - 1)
        if p < 0:
            continue
        j = _match_paren(code, p)
        if j < 0:
            continue
        k = _skip_attrs(code, j + 1)
        if k >= len(code) or code[k] != "{":
            continue
        end = _match_brace(code, k)
        if end < 0:
            continue
        line_start = code.rfind("\n", 0, m.start()) + 1
        decl_prefix = code[line_start:m.start()]
        if ";" in decl_prefix or "{" in decl_prefix or "}" in decl_prefix:
            continue
        return code[line_start:end + 1]
    if required:
        raise AssertionError(f"extract_function: `{name}` not found")
    return None


def extract_kernel_block(code: str, name: str, required: bool = True) -> Optional[str]:
    """Extract a __global__ kernel definition along with preceding template/__launch_bounds__ lines."""
    fn = extract_function(code, name, required=False)
    if fn is None:
        if required:
            raise AssertionError(f"extract_kernel_block: `{name}` not found")
        return None
    pos = code.find(fn)
    line_start = pos
    prefix_start = line_start
    while True:
        prev_nl = code.rfind("\n", 0, prefix_start - 1)
        prev_start = 0 if prev_nl < 0 else prev_nl + 1
        prev_line = code[prev_start:prefix_start].strip()
        if (prev_line.startswith("template") or prev_line.startswith("__global__")
                or prev_line.startswith("__launch_bounds__")):
            prefix_start = prev_start
        else:
            break
    return code[prefix_start:pos + len(fn)]


def extract_struct_def(code: str, name: str, required: bool = True) -> Optional[str]:
    m = re.search(rf"\bstruct\s+{re.escape(name)}\s*\{{", code)
    if not m:
        if required:
            raise AssertionError(f"extract_struct_def: struct {name} not found")
        return None
    lb = code.find("{", m.start())
    rb = _match_brace(code, lb)
    if rb < 0:
        if required:
            raise AssertionError(f"extract_struct_def: unbalanced struct {name}")
        return None
    semi = code.find(";", rb)
    return code[m.start():semi + 1] if semi >= 0 else code[m.start():rb + 1]


def replace_in_function(src: str, name: str, old: str, new: str,
                        occurrence: int = 1) -> str:
    clean = strip_comments(src)
    fn = extract_function(clean, name)
    if fn is None:
        raise AssertionError(f"cannot extract {name}")
    idx = src.find(fn)
    if idx < 0:
        # comment-bearing source: match via start anchor
        idx = src.find(fn[:60])
        if idx < 0:
            raise AssertionError(f"cannot locate {name} in original source")
        end = idx + len(fn)
    else:
        end = idx + len(fn)
    region = src[idx:end]
    pos = -1
    start = 0
    for _ in range(occurrence):
        pos = region.find(old, start)
        if pos < 0:
            raise AssertionError(f"{old!r} occurrence {occurrence} not found inside {name}")
        start = pos + len(old)
    mutated = region[:pos] + new + region[pos + len(old):]
    return src[:idx] + mutated + src[end:]


def replace_in_kernel(src: str, name: str, old: str, new: str,
                      occurrence: int = 1) -> str:
    clean = strip_comments(src)
    blk = extract_kernel_block(clean, name)
    if blk is None:
        raise AssertionError(f"cannot extract kernel {name}")
    idx = src.find(blk)
    if idx < 0:
        idx = src.find(blk[:60])
        if idx < 0:
            raise AssertionError(f"cannot locate kernel {name} in original source")
        end = idx + len(blk)
    else:
        end = idx + len(blk)
    region = src[idx:end]
    pos = -1
    start = 0
    for _ in range(occurrence):
        pos = region.find(old, start)
        if pos < 0:
            raise AssertionError(f"{old!r} occurrence {occurrence} not found inside kernel {name}")
        start = pos + len(old)
    mutated = region[:pos] + new + region[pos + len(old):]
    return src[:idx] + mutated + src[end:]


def remove_function(src: str, name: str) -> str:
    clean = strip_comments(src)
    fn = extract_function(clean, name, required=False)
    if fn is None:
        raise AssertionError(f"cannot extract {name} for removal")
    idx = src.find(fn)
    if idx < 0:
        raise AssertionError(f"cannot locate {name} in source")
    return src[:idx] + src[idx + len(fn):]


# ===========================================================================
# R1 Static audit
# ===========================================================================

def audit_static(src: str) -> List[Tuple[str, str]]:
    clean = strip_comments(src)
    errs: List[Tuple[str, str]] = []

    def add(rule: str, msg: str) -> None:
        errs.append((rule, msg))

    env = extract_function(clean, "fp16_seqs8_enabled", required=False)
    if env is None:
        add("R1_ENV_MISSING", "fp16_seqs8_enabled definition missing")
    else:
        ws = re.sub(r"\s+", " ", env)
        if f'std::getenv("{ENV_VAR}")' not in env and f'getenv("{ENV_VAR}")' not in env:
            add("R1_ENV_VAR_MISSING", f"fp16_seqs8_enabled missing getenv(\"{ENV_VAR}\")")
        if not re.search(r"\b(?:std::)?abort\s*\(\s*\)", env):
            add("R1_ENV_ABORT_MISSING", "fp16_seqs8_enabled missing fail-closed abort()")
        has_stderr = (
            re.search(rf"(?:std::)?fprintf\s*\(\s*stderr[^;]*{re.escape(ENV_VAR)}", env, re.S) is not None
            or re.search(rf"(?:std::)?fputs\s*\([^;]*{re.escape(ENV_VAR)}[^;]*stderr\s*\)", env, re.S) is not None
        )
        if not has_stderr:
            add("R1_ENV_STDERR_MISSING", f"fp16_seqs8_enabled missing stderr diagnostic with {ENV_VAR}")
        if not re.search(r"if\s*\(\s*!\s*v\s*(?:\|\|\s*[^)]+)?\)\s*(?:\{\s*)?return\s+false\s*;", ws):
            add("R1_ENV_DEFAULT_FALSE_MISSING",
                f"fp16_seqs8_enabled must default false (opt-in) for unset/empty {ENV_VAR}")
        if not re.search(r"==\s*'1'[^;]*return\s+true\s*;", ws):
            add("R1_ENV_ONE_TRUE_MISSING", "fp16_seqs8_enabled must return true for '1'")
        if not re.search(r"==\s*'0'[^;]*return\s+false\s*;", ws):
            add("R1_ENV_ZERO_FALSE_MISSING", "fp16_seqs8_enabled must return false for '0'")

    scan_args = extract_struct_def(clean, "Fp16Seqs8ScanArgs", required=False)
    if scan_args is None:
        add("R1_SCAN_ARGS_MISSING", "struct Fp16Seqs8ScanArgs missing")
    else:
        for member in ("const float* q[8]", "float* out[8]", "const uint16_t* kc[8]",
                       "const uint16_t* vc[8]", "const long long* at[8]", "float* sc[8]",
                       "keys[8]", "sr[8]", "rc[8]", "toks[8]", "stride[8]", "splits[8]", "rb[8]"):
            if member not in scan_args:
                add("R1_SCAN_ARGS_MISSING", f"Fp16Seqs8ScanArgs missing member `{member}`")

    merge_args = extract_struct_def(clean, "Fp16Seqs8MergeArgs", required=False)
    if merge_args is None:
        add("R1_MERGE_ARGS_MISSING", "struct Fp16Seqs8MergeArgs missing")
    else:
        for member in ("float* out[8]", "const float* sc[8]", "toks[8]", "stride[8]",
                       "splits[8]", "rb[8]"):
            if member not in merge_args:
                add("R1_MERGE_ARGS_MISSING", f"Fp16Seqs8MergeArgs missing member `{member}`")

    scan_k = extract_kernel_block(clean, "ov_fp16_seqs8_scan_kernel", required=False)
    if scan_k is None:
        add("R1_SCAN8_MISSING", "ov_fp16_seqs8_scan_kernel definition missing")
    else:
        if not re.search(r"__launch_bounds__\s*\(\s*128\s*,\s*4\s*\)", scan_k):
            add("R1_SCAN8_LAUNCH_BOUNDS", "ov_fp16_seqs8_scan_kernel must use __launch_bounds__(128, 4)")
        if re.search(r"\b__shfl\w*\s*\(", scan_k):
            add("R1_SCAN8_SHFL_FORBIDDEN", "ov_fp16_seqs8_scan_kernel must contain 0 __shfl*")
        if not re.search(r"\bswitch\s*\(\s*slot\s*\)", scan_k):
            add("R1_SCAN8_SWITCH_INCOMPLETE", "ov_fp16_seqs8_scan_kernel missing switch (slot)")
        else:
            for c in range(8):
                if not re.search(rf"\bcase\s+{c}\s*:", scan_k):
                    add("R1_SCAN8_SWITCH_INCOMPLETE", f"ov_fp16_seqs8_scan_kernel missing case {c}:")
        dyn = re.search(r"args\s*\.\s*\w+\s*\[\s*(?!\d+\s*\])[^\]]+\]", scan_k)
        if dyn:
            add("R1_SCAN8_DYNAMIC_INDEX_FORBIDDEN",
                f"ov_fp16_seqs8_scan_kernel uses dynamic struct index `{dyn.group(0)}` (LLVM PRIV spill risk)")
        if "if (slot >= chunk) return;" not in re.sub(r"\s+", " ", scan_k):
            add("R1_SCAN8_MISSING_SLOT_GUARD", "ov_fp16_seqs8_scan_kernel missing `if (slot >= chunk) return;`")
        if not re.search(r"if\s*\(\s*t\s*>=\s*toks\s*\|\|\s*split\s*>=\s*splits\s*\)\s*return\s*;", scan_k):
            add("R1_SCAN8_MISSING_TSPLIT_GUARD",
                "ov_fp16_seqs8_scan_kernel missing `if (t >= toks || split >= splits) return;`")
        if ("ov_fp16_scan_core<false, true>" not in re.sub(r"\s+", " ", scan_k)
                or "ov_fp16_scan_core<false, false>" not in re.sub(r"\s+", " ", scan_k)):
            add("R1_SCAN8_CORE_CALL",
                "ov_fp16_seqs8_scan_kernel must call both ov_fp16_scan_core<false, true/false>")

    merge_k = extract_kernel_block(clean, "ov_fp16_seqs8_merge_kernel", required=False)
    if merge_k is None:
        add("R1_MERGE8_MISSING", "ov_fp16_seqs8_merge_kernel definition missing")
    else:
        if not re.search(r"__launch_bounds__\s*\(\s*256\s*,\s*4\s*\)", merge_k):
            add("R1_MERGE8_LAUNCH_BOUNDS", "ov_fp16_seqs8_merge_kernel must use __launch_bounds__(256, 4)")
        if re.search(r"\b__shfl\w*\s*\(", merge_k):
            add("R1_MERGE8_SHFL_FORBIDDEN", "ov_fp16_seqs8_merge_kernel must contain 0 __shfl*")
        if not re.search(r"\bswitch\s*\(\s*slot\s*\)", merge_k):
            add("R1_MERGE8_SWITCH_INCOMPLETE", "ov_fp16_seqs8_merge_kernel missing switch (slot)")
        else:
            for c in range(8):
                if not re.search(rf"\bcase\s+{c}\s*:", merge_k):
                    add("R1_MERGE8_SWITCH_INCOMPLETE", f"ov_fp16_seqs8_merge_kernel missing case {c}:")
        dyn = re.search(r"args\s*\.\s*\w+\s*\[\s*(?!\d+\s*\])[^\]]+\]", merge_k)
        if dyn:
            add("R1_MERGE8_DYNAMIC_INDEX_FORBIDDEN",
                f"ov_fp16_seqs8_merge_kernel uses dynamic struct index `{dyn.group(0)}`")
        if "if (slot >= chunk) return;" not in re.sub(r"\s+", " ", merge_k):
            add("R1_MERGE8_MISSING_SLOT_GUARD", "ov_fp16_seqs8_merge_kernel missing `if (slot >= chunk) return;`")
        if not re.search(r"if\s*\(\s*t\s*>=\s*toks\s*\)\s*return\s*;", merge_k):
            add("R1_MERGE8_MISSING_T_GUARD", "ov_fp16_seqs8_merge_kernel missing `if (t >= toks) return;`")
        if "ov_fp16_merge_core" not in merge_k:
            add("R1_MERGE8_CORE_CALL", "ov_fp16_seqs8_merge_kernel missing ov_fp16_merge_core call")

    # Original seqs4 kernels must stay intact.
    s4_scan = extract_kernel_block(clean, "ov_fp16_seqs4_scan_kernel", required=False)
    if s4_scan is None:
        add("R1_SEQS4_SCAN_MUTATED", "ov_fp16_seqs4_scan_kernel missing")
    elif not all(tok in s4_scan for tok in ("q0", "q1", "q2", "q3", "rb0", "rb3")):
        add("R1_SEQS4_SCAN_MUTATED", "ov_fp16_seqs4_scan_kernel signature/body lost 4-slot fields")
    s4_merge = extract_kernel_block(clean, "ov_fp16_seqs4_merge_kernel", required=False)
    if s4_merge is None:
        add("R1_SEQS4_MERGE_MUTATED", "ov_fp16_seqs4_merge_kernel missing")
    elif not all(tok in s4_merge for tok in ("o0", "o1", "o2", "o3")):
        add("R1_SEQS4_MERGE_MUTATED", "ov_fp16_seqs4_merge_kernel lost 4-slot fields")

    attend = extract_function(clean, "attend_fp16_seqs_musa", required=False)
    if attend is None:
        add("R1_ATTEND_MISSING", "attend_fp16_seqs_musa definition missing")
    else:
        att_ws = re.sub(r"\s+", " ", attend)
        if "fp16_seqs8_enabled()" not in att_ws:
            add("R1_ATTEND_MISSING_SEQS8_CALL", "attend_fp16_seqs_musa never calls fp16_seqs8_enabled()")
        if "count > 4" not in att_ws:
            add("R1_ATTEND_COUNT_GATE", "attend_fp16_seqs_musa must gate seqs8 usage on count > 4")
        if "std::min(8" not in att_ws:
            add("R1_ATTEND_CHUNK_CAP", "attend_fp16_seqs_musa must cap seqs8 chunk with std::min(8, ...)")
        if "ov_fp16_seqs8_scan_kernel" not in attend:
            add("R1_ATTEND_MISSING_SCAN8_LAUNCH", "attend_fp16_seqs_musa missing ov_fp16_seqs8_scan_kernel launch")
        if "ov_fp16_seqs8_merge_kernel" not in attend:
            add("R1_ATTEND_MISSING_MERGE8_LAUNCH", "attend_fp16_seqs_musa missing ov_fp16_seqs8_merge_kernel launch")
        if not re.search(
            r"calc_fp16_seqs_split_count\s*\(\s*std::max\s*\(\s*1\s*,\s*r\.max_room\(\)\s*\)\s*,"
            r"\s*std::max\s*\(\s*1\s*,\s*cap\s*\)\s*,\s*count\s*\)",
            att_ws,
        ):
            add("R1_ATTEND_SPLIT_COUNT_CALL",
                "attend_fp16_seqs_musa must pass `count` (not chunk) to calc_fp16_seqs_split_count")

    return errs


# ===========================================================================
# C++ compile helper
# ===========================================================================

def compile_cached_cpp(cpp_src: str, tag: str, extra_flags: Sequence[str] = (),
                       cache_dir: pathlib.Path = CACHE_DIR) -> pathlib.Path:
    cache_dir.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256((cpp_src + "|" + " ".join(extra_flags)).encode("utf-8")).hexdigest()[:16]
    cpp_path = cache_dir / f"{tag}_{digest}.cpp"
    bin_path = cache_dir / f"{tag}_{digest}.bin"
    if not bin_path.exists():
        cpp_path.write_text(cpp_src, encoding="utf-8")
        cmd = ["g++", "-std=c++20", "-O2", "-Wall", "-Wno-unused-function",
               "-Wno-unused-variable", "-Wno-unused-parameter",
               *extra_flags, str(cpp_path), "-o", str(bin_path), "-lm"]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            raise AssertionError(f"g++ compile failed for {tag} ({cpp_path}):\n{res.stderr}")
    return bin_path


# ===========================================================================
# R2 env fail-closed CCT
# ===========================================================================

ENV_TABLE: Tuple[Tuple[str, Optional[str], Optional[int]], ...] = (
    ("unset", None, 0),
    ("empty", "", 0),
    ("one", "1", 1),
    ("zero", "0", 0),
    ("bad_2", "2", None),
    ("bad_true", "true", None),
    ("bad_space", " 1", None),
    ("bad_10", "10", None),
    ("bad_neg1", "-1", None),
    ("bad_yes", "yes", None),
)


def build_env_probe(hip_src: str) -> pathlib.Path:
    clean = strip_comments(hip_src)
    env_fn = extract_function(clean, "fp16_seqs8_enabled", required=False)
    if env_fn is None:
        raise AssertionError("R1_ENV_MISSING: fp16_seqs8_enabled not found")
    cpp = r'''
#include <cstdio>
#include <cstdlib>
#include <cstring>

''' + env_fn + r'''

int main() {
    std::printf("%d\n", fp16_seqs8_enabled() ? 1 : 0);
    return 0;
}
'''
    return compile_cached_cpp(cpp, "x35a_env")


def run_env_cct(exe: pathlib.Path) -> List[str]:
    errs: List[str] = []
    base_env = {k: v for k, v in os.environ.items() if k != ENV_VAR}
    for label, val, exp in ENV_TABLE:
        env = dict(base_env)
        if val is not None:
            env[ENV_VAR] = val
        r = subprocess.run([str(exe)], env=env, capture_output=True, text=True, timeout=20)
        if exp is None:
            if r.returncode == 0:
                errs.append(f"[{label}] {ENV_VAR}={val!r} did not abort (rc=0, out={r.stdout.strip()!r})")
            elif ENV_VAR not in r.stderr:
                errs.append(f"[{label}] {ENV_VAR}={val!r} aborted without stderr containing {ENV_VAR}: {r.stderr!r}")
        else:
            if r.returncode != 0:
                errs.append(f"[{label}] valid env {val!r} failed rc={r.returncode} stderr={r.stderr!r}")
            elif r.stdout.strip() != str(exp):
                errs.append(f"[{label}] env={val!r} expected {exp}, got {r.stdout.strip()!r}")
    return errs


# ===========================================================================
# R3 C++20 UBSan host harness: live-extracted attend_fp16_seqs_musa + stubs
# ===========================================================================

KERNEL_STUB_MAP = {
    "ov_fp16_seqs4_scan_kernel": "stub_seqs4_scan",
    "ov_fp16_seqs4_scan_2cta_kernel": "stub_seqs4_scan",
    "ov_fp16_seqs4_merge_kernel": "stub_seqs4_merge",
    "ov_fp16_seqs4_direct1_qhead_kernel": "stub_seqs4_direct1",
    "ov_fp16_seqs8_scan_kernel": "stub_seqs8_scan",
    "ov_fp16_seqs8_merge_kernel": "stub_seqs8_merge",
}


def split_top_args(s: str) -> List[str]:
    args: List[str] = []
    cur: List[str] = []
    depth = 0
    in_str: Optional[str] = None
    i = 0
    while i < len(s):
        c = s[i]
        if in_str:
            cur.append(c)
            if c == "\\" and i + 1 < len(s):
                cur.append(s[i + 1])
                i += 2
                continue
            if c == in_str:
                in_str = None
            i += 1
            continue
        if c in ('"', "'"):
            in_str = c
            cur.append(c)
        elif c in "([{":
            depth += 1
            cur.append(c)
        elif c in ")]}":
            depth -= 1
            cur.append(c)
        elif c == "," and depth == 0:
            args.append("".join(cur).strip())
            cur = []
        else:
            cur.append(c)
        i += 1
    if "".join(cur).strip():
        args.append("".join(cur).strip())
    return args


def rewrite_launches(code: str) -> str:
    out: List[str] = []
    pos = 0
    pat = re.compile(r"\b(" + "|".join(KERNEL_STUB_MAP.keys()) + r")\s*(<[^<>]+>)?\s*<<<")
    while True:
        m = pat.search(code, pos)
        if not m:
            out.append(code[pos:])
            break
        kname = m.group(1)
        targs = m.group(2) or ""
        cfg_start = m.end()
        cfg_end = code.find(">>>", cfg_start)
        if cfg_end < 0:
            out.append(code[pos:])
            break
        lp = code.find("(", cfg_end + 3)
        if lp < 0:
            out.append(code[pos:])
            break
        rp = _match_paren(code, lp)
        if rp < 0:
            out.append(code[pos:])
            break
        cfg_parts = split_top_args(code[cfg_start:cfg_end])
        grid_expr = cfg_parts[0]
        block_expr = cfg_parts[1]
        call_args = code[lp + 1:rp]
        stub_name = KERNEL_STUB_MAP[kname]
        out.append(code[pos:m.start()])
        out.append(f"{stub_name}{targs}(as_dim3({grid_expr}), as_dim3({block_expr}), {call_args})")
        pos = rp + 1
    return "".join(out)


HARNESS_PRELUDE = r'''
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

''' + f'#include "{HPP_PATH}"' + r'''

using namespace herd::qsa_fp16;

using hipStream_t = void*;
using hipError_t = int;
constexpr hipError_t hipSuccess = 0;
static inline hipError_t hipGetLastError() { return hipSuccess; }
static inline const char* hipGetErrorString(hipError_t) { return "ok"; }

struct dim3 {
    unsigned x, y, z;
    constexpr dim3(unsigned x_ = 1, unsigned y_ = 1, unsigned z_ = 1) : x(x_), y(y_), z(z_) {}
};
static inline dim3 as_dim3(dim3 d) { return d; }
static inline dim3 as_dim3(unsigned x) { return dim3(x, 1, 1); }
static inline dim3 as_dim3(int x) { return dim3(unsigned(x), 1, 1); }

struct SlotRec {
    const void* q = nullptr;
    const void* out = nullptr;
    const void* k = nullptr;
    const void* v = nullptr;
    const void* at = nullptr;
    const void* sc = nullptr;
    int keys = 0, sr = 0, rc = 0, tok = 0, str = 0, sp = 0, rb = 0;
};

struct Rec {
    std::string name;
    dim3 grid, block;
    int chunk = -1, max_tok = -1, heads = -1, kv_heads = -1, ph_rows = -1;
    float scale = 0.0f;
    int qg = 0, ph = 0;
    std::vector<SlotRec> slots;
};

static std::vector<Rec> g_rec;

template <size_t I, typename Tup>
SlotRec extract_slot4_scan(const Tup& t) {
    SlotRec s;
    s.q = std::get<I + 0>(t);
    s.out = std::get<I + 1>(t);
    s.k = std::get<I + 2>(t);
    s.v = std::get<I + 3>(t);
    s.at = std::get<I + 4>(t);
    s.sc = std::get<I + 5>(t);
    s.keys = std::get<I + 6>(t);
    s.sr = std::get<I + 7>(t);
    s.rc = std::get<I + 8>(t);
    s.tok = std::get<I + 9>(t);
    s.str = std::get<I + 10>(t);
    s.sp = std::get<I + 11>(t);
    return s;
}

template <size_t I, typename Tup>
SlotRec extract_slot4_merge(const Tup& t) {
    SlotRec s;
    s.out = std::get<I + 0>(t);
    s.sc = std::get<I + 1>(t);
    s.tok = std::get<I + 2>(t);
    s.str = std::get<I + 3>(t);
    s.sp = std::get<I + 4>(t);
    return s;
}

template <size_t I, typename Tup>
SlotRec extract_slot4_direct1(const Tup& t) {
    SlotRec s;
    s.q = std::get<I + 0>(t);
    s.out = std::get<I + 1>(t);
    s.k = std::get<I + 2>(t);
    s.v = std::get<I + 3>(t);
    s.at = std::get<I + 4>(t);
    s.keys = std::get<I + 5>(t);
    s.sr = std::get<I + 6>(t);
    s.rc = std::get<I + 7>(t);
    s.tok = std::get<I + 8>(t);
    return s;
}

// __X35A_AFTER_HEAD__
template <bool D, typename... Args>
void stub_seqs4_scan(dim3 grid, dim3 block, Args&&... args) {
    auto t = std::make_tuple(std::forward<Args>(args)...);
    Rec r;
    r.name = std::string("ov_fp16_seqs4_scan_kernel<") + (D ? "true" : "false") + ">";
    r.grid = grid; r.block = block;
    r.chunk = std::get<0>(t);
    r.max_tok = std::get<1>(t);
    r.heads = std::get<2>(t);
    r.kv_heads = std::get<3>(t);
    r.scale = std::get<4>(t);
    r.slots.push_back(extract_slot4_scan<5>(t));
    r.slots.push_back(extract_slot4_scan<17>(t));
    r.slots.push_back(extract_slot4_scan<29>(t));
    r.slots.push_back(extract_slot4_scan<41>(t));
    r.qg = std::get<53>(t) != nullptr;
    r.ph = std::get<54>(t) != nullptr;
    r.ph_rows = std::get<55>(t);
    r.slots[0].rb = std::get<56>(t);
    r.slots[1].rb = std::get<57>(t);
    r.slots[2].rb = std::get<58>(t);
    r.slots[3].rb = std::get<59>(t);
    g_rec.push_back(std::move(r));
}

template <typename... Args>
void stub_seqs4_merge(dim3 grid, dim3 block, Args&&... args) {
    auto t = std::make_tuple(std::forward<Args>(args)...);
    Rec r;
    r.name = "ov_fp16_seqs4_merge_kernel";
    r.grid = grid; r.block = block;
    r.chunk = std::get<0>(t);
    r.max_tok = std::get<1>(t);
    r.heads = std::get<2>(t);
    r.slots.push_back(extract_slot4_merge<3>(t));
    r.slots.push_back(extract_slot4_merge<8>(t));
    r.slots.push_back(extract_slot4_merge<13>(t));
    r.slots.push_back(extract_slot4_merge<18>(t));
    r.qg = std::get<23>(t) != nullptr;
    r.ph = std::get<24>(t) != nullptr;
    r.ph_rows = std::get<25>(t);
    r.slots[0].rb = std::get<26>(t);
    r.slots[1].rb = std::get<27>(t);
    r.slots[2].rb = std::get<28>(t);
    r.slots[3].rb = std::get<29>(t);
    g_rec.push_back(std::move(r));
}

template <typename... Args>
void stub_seqs4_direct1(dim3 grid, dim3 block, Args&&... args) {
    auto t = std::make_tuple(std::forward<Args>(args)...);
    Rec r;
    r.name = "ov_fp16_seqs4_direct1_qhead_kernel";
    r.grid = grid; r.block = block;
    r.chunk = std::get<0>(t);
    r.max_tok = std::get<1>(t);
    r.heads = std::get<2>(t);
    r.kv_heads = std::get<3>(t);
    r.scale = std::get<4>(t);
    r.slots.push_back(extract_slot4_direct1<5>(t));
    r.slots.push_back(extract_slot4_direct1<14>(t));
    r.slots.push_back(extract_slot4_direct1<23>(t));
    r.slots.push_back(extract_slot4_direct1<32>(t));
    r.qg = std::get<41>(t) != nullptr;
    r.ph = std::get<42>(t) != nullptr;
    r.ph_rows = std::get<43>(t);
    r.slots[0].rb = std::get<44>(t);
    r.slots[1].rb = std::get<45>(t);
    r.slots[2].rb = std::get<46>(t);
    r.slots[3].rb = std::get<47>(t);
    g_rec.push_back(std::move(r));
}

template <bool D, typename... Rest>
void stub_seqs8_scan(dim3 grid, dim3 block, int chunk, int max_tok, int heads, int kv_heads,
                     float scale, const Fp16Seqs8ScanArgs& a, const float* qg, void* ph,
                     int ph_rows, Rest&&... rest) {
    Rec r;
    r.name = std::string("ov_fp16_seqs8_scan_kernel<") + (D ? "true" : "false") + ">";
    r.grid = grid; r.block = block;
    r.chunk = chunk; r.max_tok = max_tok; r.heads = heads; r.kv_heads = kv_heads; r.scale = scale;
    r.qg = qg != nullptr; r.ph = ph != nullptr; r.ph_rows = ph_rows;
    for (int i = 0; i < 8; ++i) {
        SlotRec s;
        s.q = a.q[i]; s.out = a.out[i]; s.k = a.kc[i]; s.v = a.vc[i];
        s.at = a.at[i]; s.sc = a.sc[i];
        s.keys = a.keys[i]; s.sr = a.sr[i]; s.rc = a.rc[i];
        s.tok = a.toks[i]; s.str = a.stride[i]; s.sp = a.splits[i]; s.rb = a.rb[i];
        r.slots.push_back(s);
    }
    g_rec.push_back(std::move(r));
}

template <typename... Rest>
void stub_seqs8_merge(dim3 grid, dim3 block, int chunk, int max_tok, int heads,
                      const Fp16Seqs8MergeArgs& a, const float* qg, void* ph,
                      int ph_rows, Rest&&... rest) {
    Rec r;
    r.name = "ov_fp16_seqs8_merge_kernel";
    r.grid = grid; r.block = block;
    r.chunk = chunk; r.max_tok = max_tok; r.heads = heads;
    r.qg = qg != nullptr; r.ph = ph != nullptr; r.ph_rows = ph_rows;
    for (int i = 0; i < 8; ++i) {
        SlotRec s;
        s.out = a.out[i]; s.sc = a.sc[i];
        s.tok = a.toks[i]; s.str = a.stride[i]; s.sp = a.splits[i]; s.rb = a.rb[i];
        r.slots.push_back(s);
    }
    g_rec.push_back(std::move(r));
}
// __X35A_BEFORE_ROW_MIRROR__
'''


def _build_harness_cpp(hip_src: str) -> str:
    clean = strip_comments(hip_src)
    marker_head = "// __X35A_AFTER_HEAD__"
    marker_tail = "// __X35A_BEFORE_ROW_MIRROR__"
    if marker_head not in HARNESS_PRELUDE or marker_tail not in HARNESS_PRELUDE:
        raise AssertionError("internal harness prelude markers missing")
    pre_head, rest = HARNESS_PRELUDE.split(marker_head, 1)
    stubs_part, tail = rest.split(marker_tail, 1)
    parts: List[str] = [pre_head, "namespace herd::qsa_fp16 {"]

    for sname in ("Fp16Seqs8ScanArgs", "Fp16Seqs8MergeArgs"):
        sd = extract_struct_def(clean, sname, required=False)
        if sd is None:
            raise AssertionError(f"R1_{sname.upper()}_MISSING: struct {sname} not found")
        parts.append(sd)

    fn_order = [
        ("fp16_split_step_env", False),
        ("fp16_seqs_step64_enabled", False),
        ("fp16_seqs8_enabled", False),
        ("qsa_fp16_scan_2cta_enabled", False),
        ("fp16_direct1_max_env", False),
        ("calc_fp16_split_count", False),
        ("calc_fp16_seqs_split_count", False),
        ("calc_fp16_splits", False),
        ("fp16_check", False),
        ("fp16_stream", False),
    ]
    for fname, _ in fn_order:
        fn = extract_function(clean, fname, required=False)
        if fn is None:
            if fname == "fp16_seqs8_enabled":
                raise AssertionError("R1_ENV_MISSING: fp16_seqs8_enabled not found")
            continue
        parts.append(fn)

    parts.append(stubs_part)

    attend_raw = extract_function(clean, "attend_fp16_seqs_musa", required=False)
    if attend_raw is None:
        raise AssertionError("R1_ATTEND_MISSING: attend_fp16_seqs_musa not found")
    attend_rewritten = rewrite_launches(attend_raw)
    parts.append(attend_rewritten)
    parts.append("} // namespace herd::qsa_fp16")
    parts.append(tail)

    parts.append(r'''
struct RowMirror {
    const void* q; const void* out; const void* k; const void* v; const void* at; const void* sc;
    int keys, sr, rc, tok, cap, sstride, rb;
    bool is_split;
    int max_room() const {
        return (tok > 0 && sr > 0 && (tok - 1) >= rc) ? sr : keys;
    }
};

static void print_rec(const Rec& r) {
    std::printf(
        "L %s gx=%u gy=%u gz=%u bx=%u by=%u bz=%u chunk=%d max_tok=%d heads=%d kv=%d "
        "qg=%d ph=%d phr=%d\n",
        r.name.c_str(), r.grid.x, r.grid.y, r.grid.z,
        r.block.x, r.block.y, r.block.z,
        r.chunk, r.max_tok, r.heads, r.kv_heads, r.qg, r.ph, r.ph_rows);
    for (size_t i = 0; i < r.slots.size(); ++i) {
        const auto& s = r.slots[i];
        std::printf(
            "S %zu q=%p out=%p k=%p v=%p at=%p sc=%p keys=%d sr=%d rc=%d tok=%d str=%d sp=%d rb=%d\n",
            i, s.q, s.out, s.k, s.v, s.at, s.sc,
            s.keys, s.sr, s.rc, s.tok, s.str, s.sp, s.rb);
    }
}

static void run_case(const char* cid, int count, int heads, int kv_heads, bool ph_on,
                     const std::vector<RowMirror>& specs) {
    static std::vector<float> qbuf(64 * 16 * 256, 1.0f);
    static std::vector<float> obuf(64 * 16 * 256, 0.0f);
    static std::vector<uint16_t> kbuf(64 * 16 * 256, 0u);
    static std::vector<uint16_t> vbuf(64 * 16 * 256, 0u);
    static std::vector<long long> atbuf(64 * 128, 0LL);
    static std::vector<float> scbuf(64 * 64 * 2 * kFp16RecordFloats, 0.0f);
    static std::vector<float> qgbuf(64 * 16 * 512, 0.0f);
    static std::vector<uint8_t> phbuf(64 * 16 * 512, 0u);

    Fp16Seqs seqs{};
    seqs.n = count;
    std::printf("CASE %s count=%d heads=%d kv=%d ph=%d\n", cid, count, heads, kv_heads, ph_on ? 1 : 0);
    for (int i = 0; i < count; ++i) {
        const auto& sp = specs[i];
        Fp16SeqsRow r{};
        r.q = qbuf.data() + size_t(i + 1) * 16u * 256u;
        r.out = obuf.data() + size_t(i + 1) * 16u * 256u;
        r.k_fp16 = kbuf.data() + size_t(i + 1) * 16u * 256u;
        r.v_fp16 = vbuf.data() + size_t(i + 1) * 16u * 256u;
        r.at = atbuf.data() + size_t(i + 1) * 128u;
        r.keys = sp.keys;
        r.second_room = sp.sr;
        r.room_change = sp.rc;
        r.tokens = sp.tok;
        r.score = sp.sc ? (scbuf.data() + size_t(i) * 64u * 2u * kFp16RecordFloats) : nullptr;
        r.score_stride = sp.sc ? (sp.tok * kFp16RecordFloats * sp.cap) : 0;
        r.row_base = sp.rb;
        seqs.row[i] = r;
        std::printf(
            "ROW %d q=%p out=%p k=%p v=%p at=%p sc=%p keys=%d sr=%d rc=%d tok=%d cap=%d sstride=%d rb=%d\n",
            i, r.q, r.out, r.k_fp16, r.v_fp16, r.at, r.score,
            r.keys, r.second_room, r.room_change, r.tokens, sp.cap, r.score_stride, r.row_base);
    }
    g_rec.clear();
    bool ph_done = false;
    attend_fp16_seqs_musa(seqs, heads, kv_heads, 0.125f, nullptr,
                          ph_on ? qgbuf.data() : nullptr,
                          ph_on ? static_cast<void*>(phbuf.data()) : nullptr,
                          ph_on ? 32 : 0, &ph_done);
    for (const auto& r : g_rec) print_rec(r);
    std::printf("ENDCASE %s\n", cid);
}

static std::vector<RowMirror> make_specs(
    int count, int tok_mode, int bound_mode, const std::vector<int>& caps,
    int score_mode) {
    // bound_mode:
    //   0: all 40; 1: all 288; 2: all 289; 3: varied; 4: all 200; 5: all 600;
    //   6: all 64; 7: all 100
    static const int varied_bounds[8] = {40, 64, 65, 100, 288, 289, 512, 600};
    std::vector<RowMirror> v;
    v.reserve(count);
    for (int i = 0; i < count; ++i) {
        RowMirror m{};
        m.tok = (tok_mode == 0) ? 1 : (tok_mode == 1 ? 2 : ((i & 1) ? 2 : 1));
        int b = 288;
        if (bound_mode == 0) b = 40;
        else if (bound_mode == 1) b = 288;
        else if (bound_mode == 2) b = 289;
        else if (bound_mode == 3) b = varied_bounds[i & 7];
        else if (bound_mode == 4) b = 200;
        else if (bound_mode == 5) b = 600;
        else if (bound_mode == 6) b = 64;
        else if (bound_mode == 7) b = 100;
        m.keys = b;
        m.sr = 0;
        m.rc = 1;
        if (bound_mode == 8) {
            // second_room / room_change exercise: max_room uses second_room since tok-1 >= rc
            m.keys = 100;
            m.sr = 289;
            m.rc = 2;
        }
        m.cap = caps.empty() ? 64 : caps[i % int(caps.size())];
        bool has_score = true;
        if (score_mode == 1) has_score = false;
        else if (score_mode == 2) has_score = (i < 7); // 7 split + rest direct for count=10
        m.sc = has_score ? reinterpret_cast<const void*>(uintptr_t(0x1000 + i)) : nullptr;
        m.sstride = has_score ? (m.tok * kFp16RecordFloats * m.cap) : 0;
        m.is_split = has_score;
        m.rb = 7 * i + 3;
        v.push_back(m);
    }
    return v;
}

int main() {
    run_case("c01_n1_tok2", 1, 16, 2, false, make_specs(1, 1, 1, {64}, 0));
    run_case("c02_n4_tok2", 4, 16, 2, false, make_specs(4, 1, 1, {64}, 0));
    run_case("c03_n5_tok2", 5, 16, 2, false, make_specs(5, 1, 1, {64}, 0));
    run_case("c04_n7_tok1", 7, 16, 2, false, make_specs(7, 0, 2, {64}, 0));
    run_case("c05_n8_tok2", 8, 16, 2, false, make_specs(8, 1, 1, {64}, 0));
    run_case("c06_n9_tok2", 9, 16, 2, false, make_specs(9, 1, 1, {64}, 0));
    run_case("c07_n12_tok1", 12, 16, 2, false, make_specs(12, 0, 2, {64}, 0));
    run_case("c08_n16_mix", 16, 16, 2, false,
             make_specs(16, 2, 3, {64, 8, 12, 16, 1, 64}, 0));
    run_case("c09_n8_varied_sp", 8, 16, 2, false,
             make_specs(8, 1, 3, {64, 64, 8, 12, 64, 16, 64, 64}, 0));
    run_case("c10_n8_no_score", 8, 16, 2, false, make_specs(8, 1, 1, {64}, 1));
    run_case("c11_n5_ph128", 5, 16, 2, true, make_specs(5, 1, 7, {64}, 0));
    run_case("c12_n8_ph128_600", 8, 16, 2, true, make_specs(8, 1, 5, {64}, 0));
    run_case("c13_n10_mixed_groups", 10, 16, 2, false, make_specs(10, 1, 1, {64}, 2));
    run_case("c14_n8_heads8_kv1", 8, 8, 1, false, make_specs(8, 1, 1, {64}, 0));
    run_case("c15_n8_bound64", 8, 16, 2, false, make_specs(8, 1, 6, {64}, 0));
    run_case("c16_n8_bound200", 8, 16, 2, false, make_specs(8, 1, 4, {64}, 0));
    run_case("c17_n8_second_room", 8, 16, 2, false, make_specs(8, 1, 8, {64}, 0));
    std::printf("HARNESS_DONE\n");
    return 0;
}
''')
    return "\n\n".join(parts)


# ===========================================================================
# R3 oracle parser & verifier (independent Python derivation)
# ===========================================================================

def _step32_splits(bound: int, max_splits: int, seq_count: int,
                   step64: bool, env_step: int = 0) -> int:
    cap = min(64, max_splits)
    if cap <= 1 or bound <= 0:
        return 1
    if env_step > 0:
        return max(1, min(cap, (bound - 1) // env_step + 1))
    if seq_count >= 8 and step64:
        if bound <= 64:
            return 1
        return max(1, min(cap, (bound - 1) // 64 + 1))
    if bound <= 64:
        return 1
    if bound <= 2560:
        return max(1, min(cap, (bound - 1) // 32 + 1))
    return max(1, min(cap, (bound - 1) // 64 + 1))


def parse_harness_output(txt: str) -> Dict[str, dict]:
    cases: Dict[str, dict] = {}
    cur: Optional[dict] = None
    for ln in txt.splitlines():
        if ln.startswith("CASE "):
            parts = ln.split()
            cid = parts[1]
            kv = dict(p.split("=", 1) for p in parts[2:])
            cur = {
                "id": cid,
                "count": int(kv["count"]),
                "heads": int(kv["heads"]),
                "kv": int(kv["kv"]),
                "ph": int(kv["ph"]) != 0,
                "rows": [],
                "launches": [],
            }
            cases[cid] = cur
        elif ln.startswith("ROW ") and cur is not None:
            parts = ln.split()
            idx = int(parts[1])
            kv = dict(p.split("=", 1) for p in parts[2:])
            cur["rows"].append({"idx": idx, **kv})
        elif ln.startswith("L ") and cur is not None:
            parts = ln.split()
            name = parts[1]
            kv = dict(p.split("=", 1) for p in parts[2:])
            cur["launches"].append({
                "name": name,
                "gx": int(kv["gx"]), "gy": int(kv["gy"]), "gz": int(kv["gz"]),
                "bx": int(kv["bx"]), "by": int(kv["by"]), "bz": int(kv["bz"]),
                "chunk": int(kv["chunk"]), "max_tok": int(kv["max_tok"]),
                "heads": int(kv["heads"]), "kv": int(kv["kv"]),
                "qg": int(kv["qg"]), "ph": int(kv["ph"]), "phr": int(kv["phr"]),
                "slots": [],
            })
        elif ln.startswith("S ") and cur is not None and cur["launches"]:
            parts = ln.split()
            idx = int(parts[1])
            kv = dict(p.split("=", 1) for p in parts[2:])
            cur["launches"][-1]["slots"].append({"idx": idx, **kv})
    return cases


def _row_max_room(row: dict) -> int:
    tok = int(row["tok"])
    sr = int(row["sr"])
    rc = int(row["rc"])
    keys = int(row["keys"])
    return sr if (tok > 0 and sr > 0 and (tok - 1) >= rc) else keys


def expected_for_case(case: dict, seqs8_on: bool, direct1_max: int, step64: bool) -> List[dict]:
    rows = case["rows"]
    heads = case["heads"]
    kv = case["kv"]
    ph = case["ph"]
    split_rows = [r for r in rows if r["sc"] != "0x0" and r["sc"] != "(nil)"
                  and int(r["sstride"]) >= int(r["tok"]) * 258]
    direct_rows = [r for r in rows if not (r["sc"] != "0x0" and r["sc"] != "(nil)"
                                           and int(r["sstride"]) >= int(r["tok"]) * 258)]
    groups = []
    if split_rows:
        groups.append((split_rows, True))
    if direct_rows:
        groups.append((direct_rows, False))

    launches: List[dict] = []
    for g_rows, allow_split in groups:
        count = len(g_rows)
        use_seqs8 = seqs8_on and direct1_max == 0 and count > 4
        off = 0
        while off < count:
            rem = count - off
            chunk = min(8, rem) if (use_seqs8 and rem > 4) else min(4, rem)
            crows = g_rows[off:off + chunk]
            max_tok = max(int(r["tok"]) for r in crows)
            max_room = max(_row_max_room(r) for r in crows)
            sp: List[int] = []
            strd: List[int] = []
            for r in crows:
                if allow_split:
                    cap = min(64, int(r["sstride"]) // (int(r["tok"]) * 258))
                    v = _step32_splits(max(1, _row_max_room(r)), max(1, cap), count,
                                       step64)
                else:
                    v = 1
                sp.append(v)
                strd.append(v * 258)
            max_sp = max(sp) if sp else 1

            if chunk > 4:
                if max_sp == 1:
                    launches.append({
                        "name": "ov_fp16_seqs8_scan_kernel<true>" if allow_split else "ov_fp16_seqs8_scan_kernel<true>",
                        "gx": kv, "gy": 1, "gz": chunk * max_tok, "bx": 128, "by": 1, "bz": 1,
                        "chunk": chunk, "max_tok": max_tok, "heads": heads, "kv": kv,
                        "qg": 1 if ph else 0, "ph": 1 if ph else 0, "phr": 32 if ph else 0,
                        "slots_src": list(zip(crows, sp, strd)),
                        "kind": "seqs8_scan",
                    })
                else:
                    launches.append({
                        "name": "ov_fp16_seqs8_scan_kernel<false>",
                        "gx": kv, "gy": max_sp, "gz": chunk * max_tok, "bx": 128, "by": 1, "bz": 1,
                        "chunk": chunk, "max_tok": max_tok, "heads": heads, "kv": kv,
                        "qg": 0, "ph": 0, "phr": 0,
                        "slots_src": list(zip(crows, sp, strd)),
                        "kind": "seqs8_scan",
                    })
                    launches.append({
                        "name": "ov_fp16_seqs8_merge_kernel",
                        "gx": heads, "gy": chunk * max_tok, "gz": 1, "bx": 256, "by": 1, "bz": 1,
                        "chunk": chunk, "max_tok": max_tok, "heads": heads,
                        "qg": 1 if ph else 0, "ph": 1 if ph else 0, "phr": 32 if ph else 0,
                        "slots_src": list(zip(crows, sp, strd)),
                        "kind": "seqs8_merge",
                    })
            else:
                if direct1_max > 0 and max_room <= direct1_max:
                    launches.append({
                        "name": "ov_fp16_seqs4_direct1_qhead_kernel",
                        "gx": heads, "gy": chunk * max_tok, "gz": 1, "bx": 128, "by": 1, "bz": 1,
                        "chunk": chunk, "max_tok": max_tok, "heads": heads, "kv": kv,
                        "qg": 1 if ph else 0, "ph": 1 if ph else 0, "phr": 32 if ph else 0,
                        "slots_src": list(zip(crows, sp, strd)),
                        "kind": "seqs4_direct1",
                    })
                elif max_sp == 1:
                    launches.append({
                        "name": "ov_fp16_seqs4_scan_kernel<true>",
                        "gx": kv, "gy": 1, "gz": chunk * max_tok, "bx": 128, "by": 1, "bz": 1,
                        "chunk": chunk, "max_tok": max_tok, "heads": heads, "kv": kv,
                        "qg": 1 if ph else 0, "ph": 1 if ph else 0, "phr": 32 if ph else 0,
                        "slots_src": list(zip(crows, sp, strd)),
                        "kind": "seqs4_scan",
                    })
                else:
                    launches.append({
                        "name": "ov_fp16_seqs4_scan_kernel<false>",
                        "gx": kv, "gy": max_sp, "gz": chunk * max_tok, "bx": 128, "by": 1, "bz": 1,
                        "chunk": chunk, "max_tok": max_tok, "heads": heads, "kv": kv,
                        "qg": 0, "ph": 0, "phr": 0,
                        "slots_src": list(zip(crows, sp, strd)),
                        "kind": "seqs4_scan",
                    })
                    launches.append({
                        "name": "ov_fp16_seqs4_merge_kernel",
                        "gx": heads, "gy": chunk * max_tok, "gz": 1, "bx": 256, "by": 1, "bz": 1,
                        "chunk": chunk, "max_tok": max_tok, "heads": heads,
                        "qg": 1 if ph else 0, "ph": 1 if ph else 0, "phr": 32 if ph else 0,
                        "slots_src": list(zip(crows, sp, strd)),
                        "kind": "seqs4_merge",
                    })
            off += chunk
    return launches


def _norm_ptr(v: str) -> str:
    return v.strip()


def _check_slots(case_id: str, l_exp: dict, l_got: dict) -> List[str]:
    errs: List[str] = []
    kind = l_exp["kind"]
    crows = l_exp["slots_src"]
    chunk = l_exp["chunk"]
    if len(l_got["slots"]) < 4:
        return [f"{case_id}: {l_exp['name']} emitted {len(l_got['slots'])} slots, expected >= 4"]
    for i in range(chunk):
        row, exp_sp, exp_str = crows[i]
        got = l_got["slots"][i]
        if kind in ("seqs8_scan", "seqs4_scan"):
            checks = [
                ("q", _norm_ptr(row["q"])), ("out", _norm_ptr(row["out"])),
                ("k", _norm_ptr(row["k"])), ("v", _norm_ptr(row["v"])),
                ("at", _norm_ptr(row["at"])), ("sc", _norm_ptr(row["sc"])),
                ("keys", str(int(row["keys"]))), ("sr", str(int(row["sr"]))),
                ("rc", str(int(row["rc"]))), ("tok", str(int(row["tok"]))),
                ("str", str(exp_str)), ("sp", str(exp_sp)), ("rb", str(int(row["rb"]))),
            ]
            if kind == "seqs4_scan" and l_exp["name"] == "ov_fp16_seqs4_scan_kernel<false>":
                # The legacy split scan kernel does not consume trailing rb0..3 (only merge does).
                checks = [c for c in checks if c[0] != "rb"]
        elif kind in ("seqs8_merge", "seqs4_merge"):
            checks = [
                ("out", _norm_ptr(row["out"])), ("sc", _norm_ptr(row["sc"])),
                ("tok", str(int(row["tok"]))), ("str", str(exp_str)),
                ("sp", str(exp_sp)), ("rb", str(int(row["rb"]))),
            ]
        elif kind == "seqs4_direct1":
            checks = [
                ("q", _norm_ptr(row["q"])), ("out", _norm_ptr(row["out"])),
                ("k", _norm_ptr(row["k"])), ("v", _norm_ptr(row["v"])),
                ("at", _norm_ptr(row["at"])),
                ("keys", str(int(row["keys"]))), ("sr", str(int(row["sr"]))),
                ("rc", str(int(row["rc"]))), ("tok", str(int(row["tok"]))),
                ("rb", str(int(row["rb"]))),
            ]
        else:
            checks = []
        for fld, exp in checks:
            got_v = got.get(fld)
            if fld in ("out", "sc", "at", "k", "v", "q"):
                got_v = _norm_ptr(str(got_v))
            if str(got_v) != exp:
                errs.append(
                    f"{case_id}: {l_exp['name']} slot {i} field `{fld}` mismatch: got={got_v!r} exp={exp!r}")
    return errs


def verify_harness_cases(cases: Dict[str, dict], seqs8_on: bool, direct1_max: int,
                         step64: bool) -> List[str]:
    errs: List[str] = []
    if not cases:
        return ["harness produced no cases"]
    for cid, c in cases.items():
        exp = expected_for_case(c, seqs8_on, direct1_max, step64)
        got = c["launches"]
        if len(got) != len(exp):
            errs.append(
                f"{cid}: launch count mismatch got={len(got)} exp={len(exp)}: "
                f"got_names={[g['name'] for g in got]} exp_names={[e['name'] for e in exp]}")
            continue
        for li, (e, g) in enumerate(zip(exp, got)):
            for fld in ("name", "gx", "gy", "gz", "bx", "by", "bz"):
                if g[fld] != e[fld]:
                    errs.append(
                        f"{cid}[{li}]: launch `{fld}` mismatch got={g[fld]!r} exp={e[fld]!r} "
                        f"(name got={g['name']} exp={e['name']})")
            for fld in ("qg", "ph", "phr"):
                if e["kind"] in ("seqs8_scan", "seqs8_merge", "seqs4_scan", "seqs4_merge", "seqs4_direct1"):
                    if g[fld] != e[fld]:
                        errs.append(f"{cid}[{li}]: launch `{fld}` flag mismatch got={g[fld]} exp={e[fld]} ({e['name']})")
            errs.extend(_check_slots(cid, e, g))
    return errs


def _slot_signature_by_row(case: dict) -> Dict[int, dict]:
    """Map global row index -> symbolic per-slot field values captured across launches."""
    by_q = {_norm_ptr(r["q"]): int(r["idx"]) for r in case["rows"]}
    by_out = {_norm_ptr(r["out"]): int(r["idx"]) for r in case["rows"]}
    row_by_idx = {int(r["idx"]): r for r in case["rows"]}
    out: Dict[int, dict] = {}
    for l in case["launches"]:
        kind = l["name"]
        chunk = l["chunk"]
        for s in l["slots"][:chunk]:
            idx = None
            if "scan" in kind or "direct1" in kind:
                idx = by_q.get(_norm_ptr(str(s["q"])))
            else:
                idx = by_out.get(_norm_ptr(str(s["out"])))
            if idx is None:
                continue
            rec = out.setdefault(idx, {})
            row = row_by_idx[idx]
            if "seqs8_merge" in kind or "seqs4_merge" in kind:
                fields = ["out", "sc", "tok", "str", "sp", "rb"]
            elif "direct1" in kind:
                fields = ["q", "out", "k", "v", "at", "keys", "sr", "rc", "tok", "rb"]
            else:
                fields = ["q", "out", "k", "v", "at", "sc", "keys", "sr", "rc", "tok",
                          "str", "sp", "rb"]
                if kind == "ov_fp16_seqs4_scan_kernel<false>":
                    fields = [f for f in fields if f != "rb"]
            for kf in fields:
                if kf in ("q", "out", "k", "v", "at", "sc"):
                    got_ptr = _norm_ptr(str(s[kf]))
                    val = f"row{idx}.{kf}" if got_ptr == _norm_ptr(row[kf]) else f"BADPTR:{got_ptr}"
                else:
                    val = int(s[kf])
                if kf in rec and rec[kf] != val:
                    rec[f"__conflict_{kf}"] = f"{rec[kf]} vs {val}"
                else:
                    rec[kf] = val
    return out


# ===========================================================================
# R4 mutant harness
# ===========================================================================

def _mutants(live_clean_src: str) -> List[Tuple[str, str, str, str]]:
    """Return list of (mutant_name, mutated_src, expected_rule_id, kind) where kind in {static,behavior}."""
    muts: List[Tuple[str, str, str, str]] = []

    def add_static(name: str, src: str, rule: str) -> None:
        muts.append((name, src, rule, "static"))

    def add_behavior(name: str, src: str, rule: str) -> None:
        muts.append((name, src, rule, "behavior"))

    # 1. env default true
    add_static(
        "M01_ENV_DEFAULT_TRUE",
        replace_in_function(live_clean_src, "fp16_seqs8_enabled",
                            "if (!v || !*v) return false;",
                            "if (!v || !*v) return true;"),
        "R1_ENV_DEFAULT_FALSE_MISSING")

    # 2. env remove abort
    add_static(
        "M02_ENV_NO_ABORT",
        replace_in_function(live_clean_src, "fp16_seqs8_enabled",
                            "std::abort();", "return false;"),
        "R1_ENV_ABORT_MISSING")

    # 3. env wrong getenv var
    add_static(
        "M03_ENV_WRONG_VAR",
        replace_in_function(live_clean_src, "fp16_seqs8_enabled",
                            f'std::getenv("{ENV_VAR}")',
                            'std::getenv("HERD_WRONG_SEQS8_ENV")'),
        "R1_ENV_VAR_MISSING")

    # 4. env stderr to stdout
    add_static(
        "M04_ENV_NO_STDERR",
        replace_in_function(live_clean_src, "fp16_seqs8_enabled",
                            "std::fprintf(stderr,", "std::fprintf(stdout,"),
        "R1_ENV_STDERR_MISSING")

    # 5. scan args kc[8] -> kc[7]
    add_static(
        "M05_SCAN_ARGS_BAD",
        live_clean_src.replace("const uint16_t* kc[8];", "const uint16_t* kc[7];", 1),
        "R1_SCAN_ARGS_MISSING")

    # 6. merge args drop rb[8]
    add_static(
        "M06_MERGE_ARGS_DROP_RB",
        live_clean_src.replace(
            "int toks[8], stride[8], splits[8], rb[8];\n};\n\ntemplate <bool DirectSplit1>",
            "int toks[8], stride[8], splits[8];\n};\n\ntemplate <bool DirectSplit1>", 1),
        "R1_MERGE_ARGS_MISSING")

    # 7. scan kernel missing case 7
    add_static(
        "M07_SCAN8_MISSING_CASE7",
        replace_in_kernel(live_clean_src, "ov_fp16_seqs8_scan_kernel",
                          "case 7:", "case 6:"),
        "R1_SCAN8_SWITCH_INCOMPLETE")

    # 8. merge kernel missing case 5
    add_static(
        "M08_MERGE8_MISSING_CASE5",
        replace_in_kernel(live_clean_src, "ov_fp16_seqs8_merge_kernel",
                          "case 5:", "case 4:"),
        "R1_MERGE8_SWITCH_INCOMPLETE")

    # 9. dynamic struct index in scan kernel
    add_static(
        "M09_SCAN8_DYNAMIC_INDEX",
        replace_in_kernel(live_clean_src, "ov_fp16_seqs8_scan_kernel",
                          "const float* q = args.q[0];",
                          "const float* q = args.q[slot];"),
        "R1_SCAN8_DYNAMIC_INDEX_FORBIDDEN")

    # 10. inject __shfl into scan kernel
    add_static(
        "M10_SCAN8_SHFL_INJECT",
        replace_in_kernel(live_clean_src, "ov_fp16_seqs8_scan_kernel",
                          "const int slot = z / max_tok;",
                          "const int slot = z / max_tok; (void)__shfl_xor_sync(0xffffffffu, 0u, 1);"),
        "R1_SCAN8_SHFL_FORBIDDEN")

    # 11. merge launch bounds wrong
    add_static(
        "M11_MERGE8_LAUNCH_BOUNDS",
        replace_in_kernel(live_clean_src, "ov_fp16_seqs8_merge_kernel",
                          "__launch_bounds__(256, 4)", "__launch_bounds__(256, 2)"),
        "R1_MERGE8_LAUNCH_BOUNDS")

    # 12. scan launch bounds wrong
    add_static(
        "M12_SCAN8_LAUNCH_BOUNDS",
        replace_in_kernel(live_clean_src, "ov_fp16_seqs8_scan_kernel",
                          "__launch_bounds__(128, 4)", "__launch_bounds__(256, 4)"),
        "R1_SCAN8_LAUNCH_BOUNDS")

    # 13. scan drop slot guard
    add_static(
        "M13_SCAN8_DROP_SLOT_GUARD",
        replace_in_kernel(live_clean_src, "ov_fp16_seqs8_scan_kernel",
                          "if (slot >= chunk) return;",
                          "if (slot >= 8) return;"),
        "R1_SCAN8_MISSING_SLOT_GUARD")

    # 14. scan drop split guard
    add_static(
        "M14_SCAN8_DROP_TSPLIT_GUARD",
        replace_in_kernel(live_clean_src, "ov_fp16_seqs8_scan_kernel",
                          "if (t >= toks || split >= splits) return;",
                          "if (t >= toks) return;"),
        "R1_SCAN8_MISSING_TSPLIT_GUARD")

    # 15. merge drop t guard
    add_static(
        "M15_MERGE8_DROP_T_GUARD",
        replace_in_kernel(live_clean_src, "ov_fp16_seqs8_merge_kernel",
                          "if (t >= toks) return;",
                          "if (false) return;"),
        "R1_MERGE8_MISSING_T_GUARD")

    # 16. scan wrong core specialization
    add_static(
        "M16_SCAN8_WRONG_CORE",
        replace_in_kernel(live_clean_src, "ov_fp16_seqs8_scan_kernel",
                          "ov_fp16_scan_core<false, true>",
                          "ov_fp16_scan_core<false, false>"),
        "R1_SCAN8_CORE_CALL")

    # 17. attend drop count > 4 gate
    add_static(
        "M17_ATTEND_DROP_COUNT_GATE",
        replace_in_function(live_clean_src, "attend_fp16_seqs_musa",
                            " && count > 4;",
                            ";"),
        "R1_ATTEND_COUNT_GATE")

    # 18. attend pass chunk instead of count to calc_fp16_seqs_split_count (both occurrences!)
    src_chunk = replace_in_function(
        live_clean_src, "attend_fp16_seqs_musa",
        "calc_fp16_seqs_split_count(std::max(1, r.max_room()), std::max(1, cap), count)",
        "calc_fp16_seqs_split_count(std::max(1, r.max_room()), std::max(1, cap), chunk)")
    src_chunk = replace_in_function(
        src_chunk, "attend_fp16_seqs_musa",
        "calc_fp16_seqs_split_count(std::max(1, r.max_room()), std::max(1, cap), count)",
        "calc_fp16_seqs_split_count(std::max(1, r.max_room()), std::max(1, cap), chunk)")
    add_static(
        "M18_ATTEND_PASS_CHUNK",
        src_chunk,
        "R1_ATTEND_SPLIT_COUNT_CALL")

    # 19. behavioral: swap q slot 5 and 7 in seqs8 arg fill
    src_swap = replace_in_function(
        live_clean_src, "attend_fp16_seqs_musa",
        "sa.q[c] = r.q;",
        "sa.q[(c == 5) ? 7 : ((c == 7) ? 5 : c)] = r.q;")
    add_behavior("M19_SEQS8_SWAP_SLOT5_7", src_swap, "slot 5 field `q` mismatch")

    # 20. behavioral: seqs8 merge launch grid.z drops max_tok
    src_grid = replace_in_function(
        live_clean_src, "attend_fp16_seqs_musa",
        "ov_fp16_seqs8_merge_kernel<<<dim3(unsigned(heads), unsigned(chunk * max_tok)), dim3(256), 0, st>>>(",
        "ov_fp16_seqs8_merge_kernel<<<dim3(unsigned(heads), unsigned(chunk)), dim3(256), 0, st>>>(")
    add_behavior("M20_SEQS8_MERGE_GRID_Z_BAD", src_grid, "launch `gy` mismatch")

    # 21. behavioral: seqs8 scan<true> launch grid.z drops max_tok
    src_z = replace_in_function(
        live_clean_src, "attend_fp16_seqs_musa",
        "ov_fp16_seqs8_scan_kernel<true><<<dim3(unsigned(kv_heads), 1u, unsigned(chunk * max_tok)), dim3(128), 0, st>>>(",
        "ov_fp16_seqs8_scan_kernel<true><<<dim3(unsigned(kv_heads), 1u, unsigned(chunk)), dim3(128), 0, st>>>(")
    add_behavior("M21_SEQS8_SCAN_GRID_Z_BAD", src_z, "launch `gz` mismatch")

    # 22. behavioral: seqs8 merge drops ph128 flags (passes nullptrs)
    src_ph = replace_in_function(
        live_clean_src, "attend_fp16_seqs_musa",
        "ov_fp16_seqs8_merge_kernel<<<dim3(unsigned(heads), unsigned(chunk * max_tok)), dim3(256), 0, st>>>(\n"
        "                        chunk, max_tok, heads, ma,\n"
        "                        do_ph128 ? qg_gate : nullptr, do_ph128 ? ph128_out : nullptr,\n"
        "                        do_ph128 ? ph128_total_rows : 0);",
        "ov_fp16_seqs8_merge_kernel<<<dim3(unsigned(heads), unsigned(chunk * max_tok)), dim3(256), 0, st>>>(\n"
        "                        chunk, max_tok, heads, ma,\n"
        "                        nullptr, nullptr, 0);")
    add_behavior("M22_SEQS8_MERGE_PH_FLAGS_BAD", src_ph, "flag mismatch")

    # 23. static: seqs4 merge removed (Chesterton fence)
    add_static(
        "M23_SEQS4_MERGE_REMOVED",
        remove_function(live_clean_src, "ov_fp16_seqs4_merge_kernel"),
        "R1_SEQS4_MERGE_MUTATED")

    # 24. static: seqs8 merge dynamic index
    add_static(
        "M24_MERGE8_DYNAMIC_INDEX",
        replace_in_kernel(live_clean_src, "ov_fp16_seqs8_merge_kernel",
                          "float* out = args.out[0];",
                          "float* out = args.out[slot];"),
        "R1_MERGE8_DYNAMIC_INDEX_FORBIDDEN")

    return muts


# ===========================================================================
# Unit tests
# ===========================================================================

class TestWaveX35AQsaSeqs8(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.hip_raw = HIP_PATH.read_text(encoding="utf-8")
        cls.clean = strip_comments(cls.hip_raw)
        cls.env_exe = build_env_probe(cls.hip_raw)
        cls.harness_exe = compile_cached_cpp(
            _build_harness_cpp(cls.hip_raw), "x35a_harness",
            ["-fsanitize=undefined", "-fno-sanitize-recover=all"])
        cls.base_env = {k: v for k, v in os.environ.items()
                        if k not in (ENV_VAR, ENV_DIRECT1, ENV_STEP64, "HERD_MUSA_QSA_SPLIT_STEP")}

    def _run_harness(self, extra_env: Dict[str, str]) -> Dict[str, dict]:
        env = dict(self.base_env)
        env.update(extra_env)
        r = subprocess.run([str(self.harness_exe)], env=env, capture_output=True,
                           text=True, timeout=60)
        self.assertEqual(r.returncode, 0, msg=f"harness failed rc={r.returncode} stderr={r.stderr} stdout={r.stdout[:1000]}")
        self.assertIn("HARNESS_DONE", r.stdout)
        return parse_harness_output(r.stdout)

    # ---- R1 static ----
    def test_r1_live_static_contract_audit(self) -> None:
        errs = audit_static(self.hip_raw)
        if errs:
            self.fail("live qsa_fp16_musa.hip failed Wave X35-A static audit:\n" +
                      "\n".join(f"  [{rid}] {msg}" for rid, msg in errs))

    # ---- R2 env fail-closed CCT ----
    def test_r2_env_fail_closed_cct(self) -> None:
        errs = run_env_cct(self.env_exe)
        if errs:
            self.fail("Wave X35-A env CCT failed:\n" + "\n".join("  " + e for e in errs))

    # ---- R3 C++20 UBSan oracle ----
    def test_r3_cpp20_ubsan_dispatch_and_slot_equivalence(self) -> None:
        # 1) Opt-in seqs8=1: seqs8 ON, direct1 OFF, step64 OFF
        c_on = self._run_harness({ENV_VAR: "1"})
        errs_on = verify_harness_cases(c_on, seqs8_on=True, direct1_max=0, step64=False)
        if errs_on:
            self.fail("seqs8=1 dispatch/slot verification failed:\n" +
                      "\n".join("  " + e for e in errs_on[:50]))

        # 2) Default env (opt-in OFF) and explicit seqs8=0: must fall back to seqs4 path with 100% identical per-slot fields
        c_def = self._run_harness({})
        errs_def = verify_harness_cases(c_def, seqs8_on=False, direct1_max=0, step64=False)
        if errs_def:
            self.fail("Default-env (seqs8 OFF) legacy dispatch/slot verification failed:\n" +
                      "\n".join("  " + e for e in errs_def[:50]))
        c_off = self._run_harness({ENV_VAR: "0"})
        errs_off = verify_harness_cases(c_off, seqs8_on=False, direct1_max=0, step64=False)
        if errs_off:
            self.fail("seqs8=0 legacy dispatch/slot verification failed:\n" +
                      "\n".join("  " + e for e in errs_off[:50]))

        # Compare per-row slot fields between seqs8-ON and seqs4-OFF (strict 0-ULP mapping equivalence)
        equiv_errs: List[str] = []
        for cid in sorted(c_on):
            if cid not in c_off:
                equiv_errs.append(f"case {cid} missing in seqs8=0 run")
                continue
            sig_on = _slot_signature_by_row(c_on[cid])
            sig_off = _slot_signature_by_row(c_off[cid])
            for row_idx in sorted(sig_off):
                if row_idx not in sig_on:
                    equiv_errs.append(f"{cid}: row {row_idx} missing from seqs8=ON signature")
                    continue
                for k in ("q", "out", "k", "v", "at", "sc", "keys", "sr", "rc", "tok", "str", "sp", "rb"):
                    a = sig_on[row_idx].get(k)
                    b = sig_off[row_idx].get(k)
                    if a is not None and b is not None and a != b:
                        equiv_errs.append(f"{cid} row {row_idx} field `{k}` differs seqs8={a!r} seqs4={b!r}")
            for row_idx, rec in sig_off.items():
                for ck in [x for x in rec if x.startswith("__conflict_")]:
                    equiv_errs.append(f"{cid} row {row_idx} {ck}={rec[ck]}")
        if equiv_errs:
            self.fail("seqs8 vs seqs4 0-ULP slot mapping equivalence failed:\n" +
                      "\n".join("  " + e for e in equiv_errs[:50]))

        # 3) direct1_max=512 with seqs8=1: chunk>4 trimmed to 4-slot direct1 (two launches)
        c_d1 = self._run_harness({ENV_DIRECT1: "512", ENV_VAR: "1"})
        errs_d1 = verify_harness_cases(c_d1, seqs8_on=True, direct1_max=512, step64=False)
        if errs_d1:
            self.fail("direct1=512 + seqs8 dispatch verification failed:\n" +
                      "\n".join("  " + e for e in errs_d1[:50]))

        # 4) direct1_max=512 with seqs8 OFF: identical direct1 behavior
        c_d1off = self._run_harness({ENV_DIRECT1: "512", ENV_VAR: "0"})
        errs_d1off = verify_harness_cases(c_d1off, seqs8_on=False, direct1_max=512, step64=False)
        if errs_d1off:
            self.fail("direct1=512 + seqs8=0 dispatch verification failed:\n" +
                      "\n".join("  " + e for e in errs_d1off[:50]))

        # 5) step64=1 + seqs8=1: split count must still be computed with count (not chunk)
        c_s64 = self._run_harness({ENV_STEP64: "1", ENV_VAR: "1"})
        errs_s64 = verify_harness_cases(c_s64, seqs8_on=True, direct1_max=0, step64=True)
        if errs_s64:
            self.fail("step64=1 + seqs8 split computation failed:\n" +
                      "\n".join("  " + e for e in errs_s64[:50]))

    # ---- R3 explicit negative witnesses on live harness ----
    def test_r3b_negative_witness_slot_swap_detected(self) -> None:
        muts = _mutants(self.clean)
        swap_src = [s for (n, s, r, k) in muts if n == "M19_SEQS8_SWAP_SLOT5_7"][0]
        exe = compile_cached_cpp(_build_harness_cpp(swap_src), "x35a_neg_swap",
                                 ["-fsanitize=undefined", "-fno-sanitize-recover=all"])
        env = dict(self.base_env)
        env[ENV_VAR] = "1"
        r = subprocess.run([str(exe)], env=env, capture_output=True, text=True, timeout=60)
        self.assertEqual(r.returncode, 0, msg=f"swapped harness should still run, stderr={r.stderr}")
        cases = parse_harness_output(r.stdout)
        errs = verify_harness_cases(cases, seqs8_on=True, direct1_max=0, step64=False)
        self.assertTrue(errs, "slot5/7 swap mutant MUST be caught by verifier")
        self.assertTrue(any("slot 5 field `q` mismatch" in e for e in errs),
                        msg=f"expected slot 5 q mismatch diagnostic, got:\n" + "\n".join(errs[:20]))

    # ---- R4 24 mutants ----
    def test_r4_adversarial_single_fault_mutants(self) -> None:
        muts = _mutants(self.clean)
        self.assertGreaterEqual(len(muts), 14, f"expected >=14 mutants, got {len(muts)}")
        survivors: List[str] = []
        for name, msrc, expected, kind in muts:
            if kind == "static":
                errs = audit_static(msrc)
                ids = [rid for rid, _ in errs]
                if expected not in ids:
                    survivors.append(f"{name}: expected {expected}, got ids={sorted(set(ids))}")
            else:
                try:
                    cpp = _build_harness_cpp(msrc)
                except AssertionError as e:
                    survivors.append(f"{name}: harness build failed unexpectedly: {e}")
                    continue
                try:
                    exe = compile_cached_cpp(cpp, f"x35a_mut_{name}",
                                             ["-fsanitize=undefined", "-fno-sanitize-recover=all"])
                except AssertionError as e:
                    # Compile failure is also a kill if caused by mutant; record as killed only if
                    # expected message mentions compile? Here all behavioral mutants should compile.
                    survivors.append(f"{name}: behavioral mutant failed to compile: {str(e)[:200]}")
                    continue
                env = dict(self.base_env)
                env[ENV_VAR] = "1"
                r = subprocess.run([str(exe)], env=env, capture_output=True, text=True, timeout=60)
                if r.returncode != 0:
                    # If mutant aborts/traps, verify it's not a sanitizer artifact unless expected.
                    if "runtime error" in r.stderr or "__ubsan" in r.stderr:
                        survivors.append(f"{name}: UBSan runtime error on baseline? {r.stderr[:200]}")
                    else:
                        survivors.append(f"{name}: unexpected rc={r.returncode} stderr={r.stderr[:200]}")
                    continue
                cases = parse_harness_output(r.stdout)
                errs = verify_harness_cases(cases, seqs8_on=True, direct1_max=0, step64=False)
                if not any(expected in e for e in errs):
                    survivors.append(f"{name}: expected diagnostic `{expected}`, got {errs[:3]}")
        if survivors:
            self.fail("Wave X35-A surviving/improperly-killed mutants:\n" +
                      "\n".join("  " + s for s in survivors))


if __name__ == "__main__":
    unittest.main(verbosity=2)
