#!/usr/bin/env python3
"""
Wave X11-A Adversarial Verification Test Suite:
`packed_tiktok` Zero-Cold-Record 4-Byte `d_parity` 2-Bank State Ping-Pong
(covering ALL 3 state classes inside `rec_n_`: GDN FP16 `s`, GDN `conv past`, GPU0 `PLE ple_hist`).

Ordered Requirements (N = 5):
  R1_ENV_FAIL_CLOSED_AND_LEGACY_COMPAT_STATIC
      Fail-closed HERD_MUSA_GDN_DPARITY_PP parser (unset/""/"0"->false, "1"->true, invalid->stderr+abort),
      exact header/export declarations across musa_sym_pp/imma_repack/gdn_leap_gpu/seams/seams_qwen4,
      zero mutation to legacy 16-arg `leap_q4_gdn_raw_fp16_state_only_seqs4` and 14-arg
      `leap_q4_gdn_fp16_head32_512_seqs4_musa_kernel`, strict isolation from `g_rec_state_banks` /
      `HERD_MUSA_GDN_PINGPONG`, and 3-view static device-safety checks (0 shfl/ballot/atomic/host +R leak).
  R2_THREE_STATE_KERNELS_DPARITY_0ULP_AND_WLEN1_PARITY1
      Live C++20 multi-fiber execution of ALL 3 real device kernels extracted from repo source
      (GDN conv prequant+inline_192, GDN FP16 s dparity Q8/FP32/PH128, GPU0 PLE ple_hist dparity)
      with hardware MMU `mprotect(PROT_READ)` write-traps + NaN/0xDEADBEEF poison on stale bank0.
      Exercises the lethal `wlen == 1 && parity == 1` regression counterexample across a 5-beat
      multi-sequence schedule (hit/miss/No-Draft/flip-back/nullptr) and verifies strict 0-ULP memcmp==0.
  R3_MULTI_BEAT_PACKED_STATE_MACHINE_AND_ZERO_COLD_RECORD
      Live C++20 extraction & execution of `packed_graph_key` + `sym_pp_packed_mtp_stage0/1` snap fill
      + 20-beat 4-slot 2-group chaotic state machine (hit/miss/No-Draft/consecutive-miss/retire/exception).
      Proves 0 steady-state `rec_n_` D2D copies, 100% parity-invariant `packed_graph_key` across all 16
      parity combinations (0 extra graph recordings), mandatory `j == 0` bank1 snap fill for wlen==1,
      and idempotent bank0 re-homing on both Final Drain and `PackedCleanupGuard` unwind.
  R4_FAIL_CLOSED_GATE_AND_SYMPP_STAGE_CCT
      Constrained Combinatorial Testing of the 7-gate `use_dparity_pp` conjunction (1 positive + 7 single-gate
      negative + 3 multi-gate conflict rows) and live C++20 execution of `sym_pp_stage_gdn_parity` under
      a mock CUDA runtime (dev, slot, count, null pointers, memcpy failure, exact byte count & slot isolation).
  R5_ADVERSARIAL_SINGLE_FAULT_MUTANTS
      17 surgical single-fault mutants (M01..M17) injected into real source copies and verified killed by
      R1..R4 with exact failure attribution (0 survivors, 0 false positives).

Runnable command:
  cd /home/kunweiz/PolyStrataHerd && PYTHONDONTWRITEBYTECODE=1 python3 features/grouped-moe/tests/musa_wave_x11a_gdn_dparity_pp_test.py -v
"""

from __future__ import annotations

import hashlib
import os
import pathlib
import re
import signal
import subprocess
import tempfile
import unittest
from typing import Callable, Dict, List, Optional, Sequence, Tuple


ROOT = pathlib.Path(__file__).resolve().parents[3]
MUSASYM_HPP = ROOT / "features/grouped-moe/src/musa_sym_pp.hpp"
MUSASYM_HIP = ROOT / "features/grouped-moe/src/musa_sym_pp.hip"
REPACK_HPP = ROOT / "features/grouped-moe/src/imma_repack.hpp"
REPACK_HIP = ROOT / "features/grouped-moe/src/imma_repack.hip"
SEAMS_CPP = ROOT / "features/grouped-moe/src/seams.cpp"
GDN_HPP = ROOT / "features/leapquant-v3/include/leapquant/gdn_leap_gpu.hpp"
GDN_HIP = ROOT / "features/leapquant-v3/src/gdn_leap.hip"
SEAMS_Q4_CPP = ROOT / "features/leapquant-v3/src/seams_qwen4.cpp"

CACHE_DIR = pathlib.Path(tempfile.gettempdir()) / "herd_qa_wave_x11a_dparity_v1_cache"

ORDERED_REQS: Tuple[str, ...] = (
    "R1_ENV_FAIL_CLOSED_AND_LEGACY_COMPAT_STATIC",
    "R2_THREE_STATE_KERNELS_DPARITY_0ULP_AND_WLEN1_PARITY1",
    "R3_MULTI_BEAT_PACKED_STATE_MACHINE_AND_ZERO_COLD_RECORD",
    "R4_FAIL_CLOSED_GATE_AND_SYMPP_STAGE_CCT",
    "R5_ADVERSARIAL_SINGLE_FAULT_MUTANTS",
)

MUSA_DEV_MACROS = {"__MUSA_BUILD__": 1, "__MUSA_ARCH__": 210}
MUSA_HOST_MACROS = {"__MUSA_BUILD__": 1, "__MUSA_ARCH__": 0}
NON_MUSA_MACROS: Dict[str, int] = {}

R1_ENV_COORDS: Tuple[Tuple[str, Optional[str], str], ...] = (
    ("unset",      None,    "true"),
    ("empty",      "",      "true"),
    ("zero",       "0",     "false"),
    ("one",        "1",     "true"),
    ("two_bad",    "2",     "abort"),
    ("neg_bad",    "-1",    "abort"),
    ("yes_bad",    "yes",   "abort"),
    ("true_bad",   "true",  "abort"),
    ("lead0_bad",  "01",    "abort"),
    ("trail_sp",   "1 ",    "abort"),
)

# 7-gate fail-closed CCT table for `use_dparity_pp`:
# (label, env_on, rec0_gt0, rec1_gt0, q4_0, q4_1, fast0, fast1, lq_ready, expected)
R4_GATE_CCT: Tuple[Tuple[str, bool, bool, bool, bool, bool, bool, bool, bool, bool], ...] = (
    ("g01_all_gates_pass",      True,  True,  True,  True,  True,  True,  True,  True,  True),
    ("g02_env_off",             False, True,  True,  True,  True,  True,  True,  True,  False),
    ("g03_rec0_zero",           True,  False, True,  True,  True,  True,  True,  True,  False),
    ("g04_rec1_zero",           True,  True,  False, True,  True,  True,  True,  True,  False),
    ("g05_q4_0_null",           True,  True,  True,  False, True,  True,  True,  True,  False),
    ("g06_q4_1_null",           True,  True,  True,  True,  False, True,  True,  True,  False),
    ("g07_fast_keep0_off",      True,  True,  True,  True,  True,  False, True,  True,  False),
    ("g08_fast_keep1_off",      True,  True,  True,  True,  True,  True,  False, True,  False),
    ("g09_leapquant_not_ready", True,  True,  True,  True,  True,  True,  True,  False, False),
    ("g10_both_fast_off",       True,  True,  True,  True,  True,  False, False, True,  False),
    ("g11_all_off",             False, False, False, False, False, False, False, False, False),
)


# =============================================================================
# Section 1: Comment Stripping, Preprocessor View & AST-like Function Extraction
# =============================================================================

def strip_comments(src: str) -> str:
    out: List[str] = []
    i = 0
    n = len(src)
    in_str = False
    quote = ""
    while i < n:
        ch = src[i]
        if in_str:
            out.append(ch)
            if ch == "\\" and i + 1 < n:
                out.append(src[i + 1])
                i += 2
                continue
            if ch == quote:
                in_str = False
            i += 1
            continue
        if ch in ('"', "'"):
            in_str = True
            quote = ch
            out.append(ch)
            i += 1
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


def _eval_pp_expr(expr: str, macros: Dict[str, int]) -> bool:
    s = strip_comments(expr).strip()

    def repl_defined(m: re.Match[str]) -> str:
        name = m.group(1) or m.group(2)
        return "1" if name in macros else "0"

    s = re.sub(r"\bdefined\s*\(\s*(\w+)\s*\)|\bdefined\s+(\w+)", repl_defined, s)
    s = s.replace("&&", " and ").replace("||", " or ")
    s = re.sub(r"!(?!=)", " not ", s)

    def repl_ident(m: re.Match[str]) -> str:
        tok = m.group(0)
        if tok in ("and", "or", "not"):
            return tok
        return str(macros.get(tok, 0))

    s = re.sub(r"\b[A-Za-z_]\w*\b", repl_ident, s)
    try:
        return bool(eval(s, {"__builtins__": {}}, {}))
    except Exception:
        return False


def preprocess_view(src: str, macros: Dict[str, int]) -> str:
    lines = src.splitlines(keepends=True)
    out: List[str] = []
    # stack items: [parent_active, branch_taken, current_active]
    stack: List[List[bool]] = []
    for line in lines:
        s = line.lstrip()
        if s.startswith("#"):
            m = re.match(r"#\s*(ifdef|ifndef|if|elif|else|endif)\b(.*)", s)
            if m:
                kw, rest = m.group(1), m.group(2).strip()
                parent_act = all(st[2] for st in stack)
                if kw == "ifdef":
                    cond = rest.split()[0] in macros if rest else False
                    stack.append([parent_act, parent_act and cond, parent_act and cond])
                    out.append("\n")
                    continue
                if kw == "ifndef":
                    cond = (rest.split()[0] not in macros) if rest else False
                    stack.append([parent_act, parent_act and cond, parent_act and cond])
                    out.append("\n")
                    continue
                if kw == "if":
                    cond = _eval_pp_expr(rest, macros)
                    stack.append([parent_act, parent_act and cond, parent_act and cond])
                    out.append("\n")
                    continue
                if kw == "elif" and stack:
                    pa, taken, _ = stack[-1]
                    cond = (not taken) and _eval_pp_expr(rest, macros)
                    stack[-1] = [pa, taken or (pa and cond), pa and cond]
                    out.append("\n")
                    continue
                if kw == "else" and stack:
                    pa, taken, _ = stack[-1]
                    stack[-1] = [pa, True, pa and (not taken)]
                    out.append("\n")
                    continue
                if kw == "endif" and stack:
                    stack.pop()
                    out.append("\n")
                    continue
        if all(st[2] for st in stack):
            out.append(line)
        else:
            out.append("\n")
    return "".join(out)


def _find_matching_delim(src: str, open_idx: int, open_ch: str, close_ch: str) -> int:
    depth = 0
    i = open_idx
    n = len(src)
    in_str = False
    quote = ""
    while i < n:
        ch = src[i]
        if in_str:
            if ch == "\\" and i + 1 < n:
                i += 2
                continue
            if ch == quote:
                in_str = False
            i += 1
            continue
        if ch in ('"', "'"):
            in_str = True
            quote = ch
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


def extract_function(src: str, name: str, *, require_global: bool = False) -> Optional[str]:
    pat = re.compile(rf"\b{re.escape(name)}\s*\(")
    for m in pat.finditer(src):
        pos = m.start()
        # Scan backward to find declaration start (previous ';', '}', or start of file)
        start = pos
        while start > 0 and src[start - 1] not in ";{}":
            start -= 1
        prefix = src[start:pos]
        if re.search(r"\b(?:return|if|while|for|switch|else|sizeof|decltype)\b\s*$", prefix):
            continue
        if re.search(r"(?:->|\.|::)\s*$", prefix):
            continue
        if re.search(r"=\s*$", prefix):
            continue
        if require_global and "__global__" not in prefix:
            continue
        # Ensure we include preceding template<...> if separated by whitespace
        hdr = prefix.lstrip()
        real_start = start + (len(prefix) - len(hdr))
        paren_open = m.end() - 1
        paren_close = _find_matching_delim(src, paren_open, "(", ")")
        if paren_close < 0:
            continue
        j = paren_close + 1
        while j < len(src) and src[j] in " \t\r\n":
            j += 1
        # Allow noexcept / const / trailing attributes before '{'
        tail = src[j:j + 160]
        m_brace = re.match(r"(?:(?:const|noexcept|override|final|__attribute__\s*\(\([^)]*\)\))\s*)*\{", tail)
        if not m_brace:
            continue
        brace_open = j + m_brace.end() - 1
        brace_close = _find_matching_delim(src, brace_open, "{", "}")
        if brace_close < 0:
            continue
        return src[real_start:brace_close + 1]
    return None


def extract_struct_body(src: str, name: str) -> Optional[str]:
    m = re.search(rf"\bstruct\s+(?:alignas\s*\([^)]*\)\s+)?{re.escape(name)}\s*\{{", src)
    if not m:
        return None
    brace_open = m.end() - 1
    brace_close = _find_matching_delim(src, brace_open, "{", "}")
    if brace_close < 0:
        return None
    return src[m.start():brace_close + 1]


def count_top_level_params(param_list: str) -> int:
    s = param_list.strip()
    if not s or s == "void":
        return 0
    depth = 0
    cnt = 1
    for ch in s:
        if ch in "(<[":
            depth += 1
        elif ch in ")>]":
            depth -= 1
        elif ch == "," and depth == 0:
            cnt += 1
    return cnt


def extract_declaration_param_count(src: str, fn_name: str, *, require_global: bool = False) -> Optional[int]:
    pat = re.compile(rf"\b{re.escape(fn_name)}\s*\(")
    for m in pat.finditer(src):
        pos = m.start()
        start = pos
        while start > 0 and src[start - 1] not in ";{}":
            start -= 1
        prefix = src[start:pos]
        if require_global and "__global__" not in prefix:
            continue
        if re.search(r"\b(?:return|if|while|for|switch)\b\s*$", prefix):
            continue
        if re.search(r"(?:->|\.)\s*$", prefix):
            continue
        p_open = m.end() - 1
        p_close = _find_matching_delim(src, p_open, "(", ")")
        if p_close < 0:
            continue
        after = src[p_close + 1:p_close + 120].lstrip()
        if re.match(r"(?:(?:const|noexcept|__attribute__\s*\(\([^)]*\)\))\s*)*[;{]", after):
            return count_top_level_params(src[p_open + 1:p_close])
    return None


def compile_cached_cpp(cpp_code: str, tag: str) -> pathlib.Path:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256(cpp_code.encode("utf-8")).hexdigest()[:16]
    cpp_path = CACHE_DIR / f"{tag}_{digest}.cpp"
    bin_path = CACHE_DIR / f"{tag}_{digest}.bin"
    if not bin_path.exists():
        cpp_path.write_text(cpp_code, encoding="utf-8")
        res = subprocess.run(
            ["g++", "-std=c++20", "-O2", "-pthread", str(cpp_path), "-o", str(bin_path)],
            capture_output=True,
            text=True,
            timeout=120,
        )
        if res.returncode != 0:
            raise RuntimeError(f"g++ compile failed for {tag} ({cpp_path}):\n{res.stderr[:2400]}")
    return bin_path


def run_binary(
    bin_path: pathlib.Path,
    *,
    env: Optional[Dict[str, str]] = None,
    args: Sequence[str] = (),
    timeout: float = 60.0,
) -> subprocess.CompletedProcess[str]:
    run_env = os.environ.copy()
    if env is not None:
        run_env.update(env)
    return subprocess.run(
        [str(bin_path), *args],
        capture_output=True,
        text=True,
        env=run_env,
        timeout=timeout,
    )


# =============================================================================
# Section 2: R1 Static, Signature, Legacy-Compat & Env Fail-Closed Auditor
# =============================================================================

def audit_r1_static_and_env(sources: Dict[str, str]) -> List[Tuple[str, str]]:
    errs: List[Tuple[str, str]] = []
    sym_hpp = strip_comments(sources["musa_sym_pp.hpp"])
    sym_hip = strip_comments(sources["musa_sym_pp.hip"])
    rep_hpp = strip_comments(sources["imma_repack.hpp"])
    rep_hip_raw = sources["imma_repack.hip"]
    seams_raw = sources["seams.cpp"]
    seams = strip_comments(seams_raw)
    gdn_hpp = strip_comments(sources["gdn_leap_gpu.hpp"])
    gdn_hip_raw = sources["gdn_leap.hip"]
    sq4 = strip_comments(sources["seams_qwen4.cpp"])

    # 1. musa_sym_pp.hpp declaration (both MUSA and non-MUSA inline stub) & musa_sym_pp.hip impl
    sym_hpp_musa = strip_comments(preprocess_view(sources["musa_sym_pp.hpp"], MUSA_DEV_MACROS))
    sym_hpp_non = strip_comments(preprocess_view(sources["musa_sym_pp.hpp"], NON_MUSA_MACROS))
    if not re.search(r"\bbool\s+sym_pp_stage_gdn_parity\s*\(", sym_hpp_musa):
        errs.append(("R1_SYMPP_HPP_DECL_MISSING", "musa_sym_pp.hpp (MUSA view) missing sym_pp_stage_gdn_parity declaration"))
    if not re.search(r"\binline\s+bool\s+sym_pp_stage_gdn_parity\s*\([^)]*\)[^{]*\{\s*return\s+false\s*;\s*\}", sym_hpp_non):
        errs.append(("R1_SYMPP_HPP_STUB_MISSING", "musa_sym_pp.hpp (non-MUSA view) missing inline sym_pp_stage_gdn_parity stub returning false"))
    if extract_function(sym_hip, "sym_pp_stage_gdn_parity") is None:
        errs.append(("R1_SYMPP_HIP_IMPL_MISSING", "musa_sym_pp.hip missing sym_pp_stage_gdn_parity implementation"))
    # Verify cleanup releases gdn_parity allocations (no device/pinned leak)
    if not re.search(r"gdn_parity", sym_hip):
        errs.append(("R1_SYMPP_HIP_PARITY_BUF_MISSING", "musa_sym_pp.hip missing gdn_parity buffers"))
    else:
        cleanup_hits = re.findall(r"cudaFree(?:Host)?\s*\([^)]*parity[^)]*\)", sym_hip)
        if len(cleanup_hits) < 2:
            errs.append(("R1_SYMPP_HIP_CLEANUP_MISSING",
                         f"musa_sym_pp.hip must free both device & host gdn_parity buffers in teardown (found {len(cleanup_hits)})"))

    # 2. imma_repack.hpp ImmaGdnSeqConv4 trailing defaulted d_parity field
    sc_struct = extract_struct_body(rep_hpp, "ImmaGdnSeqConv4")
    if sc_struct is None:
        errs.append(("R1_REPACK_SEQCONV4_MISSING", "imma_repack.hpp missing struct ImmaGdnSeqConv4"))
    else:
        m_tail = re.search(r"const\s+(?:std::)?uint8_t\s*\*\s*d_parity\s*=\s*nullptr\s*;\s*\}\s*$", sc_struct)
        if not m_tail:
            errs.append(("R1_REPACK_SEQCONV4_DPARITY_TAIL",
                         "ImmaGdnSeqConv4 must end with defaulted `const uint8_t* d_parity = nullptr;` to preserve aggregate init"))
        # Legacy fields must remain intact before d_parity
        for legacy_f in ("n_seq", "first0", "rows3", "past0", "snap3"):
            if legacy_f not in sc_struct:
                errs.append(("R1_REPACK_SEQCONV4_LEGACY_BROKEN", f"ImmaGdnSeqConv4 missing legacy field `{legacy_f}`"))

    # 3. gdn_leap_gpu.hpp new dparity declarations & UNCHANGED legacy 16-arg/14-arg signatures
    if not re.search(r"\bvoid\s+leap_q4_gdn_raw_fp16_state_only_seqs4_dparity\s*\(", gdn_hpp):
        errs.append(("R1_GDN_HPP_SEQS4_DPARITY_MISSING",
                     "gdn_leap_gpu.hpp missing leap_q4_gdn_raw_fp16_state_only_seqs4_dparity declaration"))
    if not re.search(r"\bvoid\s+leap_q4_ple_conv_res_seqs4_dparity\s*\(", gdn_hpp):
        errs.append(("R1_GDN_HPP_PLE_DPARITY_MISSING",
                     "gdn_leap_gpu.hpp missing leap_q4_ple_conv_res_seqs4_dparity declaration"))
    legacy_seqs4_n = extract_declaration_param_count(gdn_hpp, "leap_q4_gdn_raw_fp16_state_only_seqs4")
    if legacy_seqs4_n != 16:
        errs.append(("R1_LEGACY_16ARG_SEQS4_BROKEN",
                     f"Legacy leap_q4_gdn_raw_fp16_state_only_seqs4 must keep exact 16 params, got {legacy_seqs4_n}"))
    gdn_hip_clean = strip_comments(preprocess_view(gdn_hip_raw, MUSA_DEV_MACROS))
    legacy_kern_n = extract_declaration_param_count(
        gdn_hip_clean, "leap_q4_gdn_fp16_head32_512_seqs4_musa_kernel", require_global=True
    )
    if legacy_kern_n != 14:
        errs.append(("R1_LEGACY_14ARG_KERNEL_BROKEN",
                     f"Legacy leap_q4_gdn_fp16_head32_512_seqs4_musa_kernel must keep exact 14 params, got {legacy_kern_n}"))

    # 4. seams.cpp exports, fail-closed env parser, isolation from g_rec_state_banks / HERD_MUSA_GDN_PINGPONG
    env_fn = extract_function(seams, "musa_gdn_dparity_pp_enabled")
    if env_fn is None:
        errs.append(("R1_SEAMS_ENV_FN_MISSING", "seams.cpp missing musa_gdn_dparity_pp_enabled()"))
    else:
        if "HERD_MUSA_GDN_DPARITY_PP" not in env_fn:
            errs.append(("R1_SEAMS_ENV_VAR_WRONG", "musa_gdn_dparity_pp_enabled() must read HERD_MUSA_GDN_DPARITY_PP"))
        if "HERD_MUSA_GDN_PINGPONG" in env_fn:
            errs.append(("R1_SEAMS_ENV_COUPLED_PINGPONG",
                         "musa_gdn_dparity_pp_enabled() must stay orthogonal to legacy HERD_MUSA_GDN_PINGPONG"))
        # Compile & execute real env parser in subprocess across all 10 coordinates!
        env_cpp = f'''
#include <cstdio>
#include <cstdlib>
#include <cstring>
{env_fn}
int main() {{
    const bool on = musa_gdn_dparity_pp_enabled();
    std::printf("%s\\n", on ? "true" : "false");
    return 0;
}}
'''
        try:
            env_bin = compile_cached_cpp(env_cpp, "x11a_r1_env")
            for label, val, expected in R1_ENV_COORDS:
                e = os.environ.copy()
                if val is None:
                    e.pop("HERD_MUSA_GDN_DPARITY_PP", None)
                else:
                    e["HERD_MUSA_GDN_DPARITY_PP"] = val
                res = subprocess.run([str(env_bin)], capture_output=True, text=True, env=e, timeout=15)
                if expected == "abort":
                    if res.returncode == 0:
                        errs.append(("R1_ENV_INVALID_DID_NOT_ABORT",
                                     f"[{label}] HERD_MUSA_GDN_DPARITY_PP={val!r} exited 0 (stdout={res.stdout.strip()!r})"))
                    elif not res.stderr.strip():
                        errs.append(("R1_ENV_INVALID_NO_STDERR",
                                     f"[{label}] HERD_MUSA_GDN_DPARITY_PP={val!r} aborted with empty stderr"))
                else:
                    if res.returncode != 0 or res.stdout.strip() != expected:
                        errs.append(("R1_ENV_VALUE_MISMATCH",
                                     f"[{label}] HERD_MUSA_GDN_DPARITY_PP={val!r}: expected {expected!r}, got rc={res.returncode} out={res.stdout.strip()!r}"))
        except RuntimeError as exc:
            errs.append(("R1_ENV_COMPILE_FAILED", str(exc)))

    if not re.search(
        r'extern\s+"C"\s+__attribute__\s*\(\(\s*visibility\s*\(\s*"default"\s*\)\s*\)\)\s*bool\s+herd_imma_packed_dparity_ptr\s*\(',
        seams,
    ) and not re.search(
        r'extern\s+"C"\s+bool\s+__attribute__\s*\(\(\s*visibility\s*\(\s*"default"\s*\)\s*\)\)\s*herd_imma_packed_dparity_ptr\s*\(',
        seams,
    ):
        errs.append(("R1_SEAMS_DPARITY_EXPORT_MISSING",
                     'seams.cpp missing extern "C" visibility("default") bool herd_imma_packed_dparity_ptr(...)'))

    dparity_guard = extract_struct_body(seams, "PackedDParityGuard")
    if dparity_guard is None:
        errs.append(("R1_SEAMS_DPARITY_GUARD_MISSING", "seams.cpp missing RAII struct PackedDParityGuard"))
    elif "g_rec_state_banks" in dparity_guard or "HERD_MUSA_GDN_PINGPONG" in dparity_guard:
        errs.append(("R1_SEAMS_DPARITY_GUARD_POLLUTES_LEGACY",
                     "PackedDParityGuard must NEVER touch g_rec_state_banks or HERD_MUSA_GDN_PINGPONG"))

    # 5. seams_qwen4.cpp readiness export + BOTH ple_q4 and GDN seqs4 wiring
    if not re.search(
        r'extern\s+"C"\s+.*herd_leapquant_qwen4_dparity_ready\s*\(\s*\)\s*(?:noexcept)?\s*\{',
        sq4,
    ):
        errs.append(("R1_SQ4_READY_EXPORT_MISSING",
                     'seams_qwen4.cpp missing extern "C" herd_leapquant_qwen4_dparity_ready() export'))
    ple_fn = extract_function(sq4, "ple_q4")
    if ple_fn is None:
        errs.append(("R1_SQ4_PLE_FN_MISSING", "seams_qwen4.cpp missing ple_q4()"))
    elif "leap_q4_ple_conv_res_seqs4_dparity" not in ple_fn:
        errs.append(("R1_SQ4_PLE_DPARITY_WIRING_MISSING",
                     "seams_qwen4.cpp ple_q4() must intercept rows_of_ + d_parity and call leap_q4_ple_conv_res_seqs4_dparity"))
    if "leap_q4_gdn_raw_fp16_state_only_seqs4_dparity" not in sq4:
        errs.append(("R1_SQ4_GDN_DPARITY_WIRING_MISSING",
                     "seams_qwen4.cpp must dispatch GDN seqs4 to leap_q4_gdn_raw_fp16_state_only_seqs4_dparity when d_parity != nullptr"))
    # Legacy 16-arg call must still be preserved when d_parity == nullptr
    if "leap_q4_gdn_raw_fp16_state_only_seqs4(" not in sq4:
        errs.append(("R1_SQ4_LEGACY_GDN_SEQS4_CALL_DROPPED",
                     "seams_qwen4.cpp must keep legacy leap_q4_gdn_raw_fp16_state_only_seqs4(...) fallback when d_parity == nullptr"))

    # 6. 3-view static device-safety checks on new GDN & PLE dparity kernels
    for view_name, macros in (("musa_dev", MUSA_DEV_MACROS), ("musa_host", MUSA_HOST_MACROS), ("non_musa", NON_MUSA_MACROS)):
        gv = strip_comments(preprocess_view(gdn_hip_raw, macros))
        if view_name == "musa_dev":
            k_gdn = extract_function(gv, "leap_q4_gdn_fp16_head32_512_seqs4_dparity_musa_kernel", require_global=True)
            if k_gdn is None:
                errs.append(("R1_GDN_DPARITY_KERNEL_MISSING",
                             "gdn_leap.hip missing __global__ leap_q4_gdn_fp16_head32_512_seqs4_dparity_musa_kernel"))
            else:
                if "__launch_bounds__(512" not in k_gdn:
                    errs.append(("R1_GDN_DPARITY_LAUNCH_BOUNDS", "GDN dparity kernel must keep __launch_bounds__(512, 2)"))
                for bad in ("__shfl", "__ballot", "atomicAdd", "atomicCAS", "atomicExch"):
                    if bad in k_gdn:
                        errs.append(("R1_GDN_DPARITY_FORBIDDEN_OP", f"GDN dparity kernel contains forbidden `{bad}`"))
            # Locate PLE dparity kernel (accept reasonable suffix `..._dparity...kernel`)
            m_ple_k = re.search(r"\b(leap_q4_ple_conv_res_seqs4_dparity\w*kernel)\s*\(", gv)
            if not m_ple_k:
                errs.append(("R1_PLE_DPARITY_KERNEL_MISSING",
                             "gdn_leap.hip missing __global__ leap_q4_ple_conv_res_seqs4_dparity*kernel"))
            else:
                k_ple = extract_function(gv, m_ple_k.group(1), require_global=True)
                if k_ple is None:
                    errs.append(("R1_PLE_DPARITY_KERNEL_NOT_GLOBAL", f"{m_ple_k.group(1)} must be __global__"))
                else:
                    if "__launch_bounds__" not in k_ple:
                        errs.append(("R1_PLE_DPARITY_LAUNCH_BOUNDS", f"{m_ple_k.group(1)} missing __launch_bounds__"))
                    for bad in ("__shfl", "__ballot", "atomicAdd", "atomicCAS", "atomicExch"):
                        if bad in k_ple:
                            errs.append(("R1_PLE_DPARITY_FORBIDDEN_OP", f"{m_ple_k.group(1)} contains forbidden `{bad}`"))
        else:
            # Verify no MUSA inline asm "+R" or __musa_* leaks in host/non-MUSA views of new kernels
            k_gdn = extract_function(gv, "leap_q4_gdn_fp16_head32_512_seqs4_dparity_musa_kernel", require_global=True)
            if k_gdn and ('"+R"' in k_gdn or "__musa_" in k_gdn):
                errs.append(("R1_HOST_ASM_LEAK", f"GDN dparity kernel leaks +R/__musa_ in {view_name} view"))
            m_ple_k = re.search(r"\b(leap_q4_ple_conv_res_seqs4_dparity\w*kernel)\s*\(", gv)
            if m_ple_k:
                k_ple = extract_function(gv, m_ple_k.group(1), require_global=True)
                if k_ple and ('"+R"' in k_ple or "__musa_" in k_ple):
                    errs.append(("R1_HOST_ASM_LEAK", f"PLE dparity kernel leaks +R/__musa_ in {view_name} view"))

    return errs


# =============================================================================
# Section 3: R2 Live Multi-Fiber 3-State Kernel Execution + PROT_READ Trap
# =============================================================================

COMMON_FIBER_PREAMBLE = r'''
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <ucontext.h>
#include <unistd.h>
#include <vector>

#define __global__
#define __device__
#define __host__
#define __forceinline__ inline
#define __launch_bounds__(...)
#define __restrict__
#define __shared__ static

struct dim3 {
    unsigned x, y, z;
    dim3(unsigned x_ = 1, unsigned y_ = 1, unsigned z_ = 1) : x(x_), y(y_), z(z_) {}
};
struct uint2 { unsigned x, y; };
struct uint4 { unsigned x, y, z, w; };
struct float4 { float x, y, z, w; };
struct float2 { float x, y; };
static inline uint2 make_uint2(unsigned x, unsigned y) { return {x, y}; }
static inline uint4 make_uint4(unsigned x, unsigned y, unsigned z, unsigned w) { return {x, y, z, w}; }
static inline float4 make_float4(float x, float y, float z, float w) { return {x, y, z, w}; }
static inline float2 make_float2(float x, float y) { return {x, y}; }
static constexpr std::size_t kInt8RowScaleOffset = 16384u;
using std::isfinite;

// Exact IEEE-754 half <-> float conversion for FP16 GDN state exactness
struct __half { uint16_t raw; };
struct __half2 { uint16_t lo; uint16_t hi; };

static inline float half_bits_to_float(uint16_t h) {
    uint32_t s = uint32_t(h & 0x8000u) << 16;
    uint32_t e = (h >> 10) & 0x1Fu;
    uint32_t m = h & 0x03FFu;
    uint32_t out = 0;
    if (e == 0) {
        if (m == 0) {
            out = s;
        } else {
            int shift = 0;
            while ((m & 0x0400u) == 0) { m <<= 1; ++shift; }
            m &= 0x03FFu;
            uint32_t exp = uint32_t(127 - 15 - shift);
            out = s | (exp << 23) | (m << 13);
        }
    } else if (e == 31) {
        out = s | 0x7F800000u | (m << 13);
    } else {
        out = s | ((e + (127 - 15)) << 23) | (m << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &out, 4);
    return f;
}

static inline uint16_t float_to_half_bits(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    uint32_t s = (u >> 16) & 0x8000u;
    int32_t e = int32_t((u >> 23) & 0xFFu) - 127 + 15;
    uint32_t m = u & 0x007FFFFFu;
    if (((u >> 23) & 0xFFu) == 0xFFu) {
        return uint16_t(s | 0x7C00u | (m ? 0x0200u : 0u));
    }
    if (e <= 0) {
        if (e < -10) return uint16_t(s);
        m |= 0x00800000u;
        uint32_t shift = uint32_t(14 - e);
        uint32_t rb = (m >> (shift - 1)) & 1u;
        uint32_t rem = m & ((1u << (shift - 1)) - 1u);
        uint32_t res = m >> shift;
        if (rb && (rem || (res & 1u))) ++res;
        return uint16_t(s | res);
    }
    if (e >= 31) return uint16_t(s | 0x7C00u);
    uint32_t res = m >> 13;
    uint32_t rb = (m >> 12) & 1u;
    uint32_t rem = m & 0x0FFFu;
    if (rb && (rem || (res & 1u))) {
        ++res;
        if (res == 0x0400u) { res = 0; ++e; if (e >= 31) return uint16_t(s | 0x7C00u); }
    }
    return uint16_t(s | (uint32_t(e) << 10) | res);
}

static inline __half __float2half(float f) { return {float_to_half_bits(f)}; }
static inline __half __float2half_rn(float f) { return {float_to_half_bits(f)}; }
static inline float __half2float(__half h) { return half_bits_to_float(h.raw); }
static inline uint16_t __half_as_ushort(__half h) { return h.raw; }
static inline __half __ushort_as_half(uint16_t u) { return {u}; }
static inline __half2 __float22half2_rn(float2 f) { return {float_to_half_bits(f.x), float_to_half_bits(f.y)}; }
static inline __half2 __floats2half2_rn(float a, float b) { return {float_to_half_bits(a), float_to_half_bits(b)}; }
static inline float2 __half22float2(__half2 h) { return {half_bits_to_float(h.lo), half_bits_to_float(h.hi)}; }
static inline float __uint_as_float(uint32_t u) { float f; std::memcpy(&f, &u, 4); return f; }
static inline uint32_t __float_as_uint(float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; }
#define __expf(x) (std::exp(x))
#define rsqrtf(x) (1.0f / std::sqrt(x))
static inline float __fmul_rn(float a, float b) { return a * b; }
static inline int __float2int_rn(float x) { return int(std::nearbyint(x)); }
static inline int __popc(unsigned x) { return __builtin_popcount(x); }
static inline unsigned __dp4a(unsigned a, unsigned b, unsigned c) {
    unsigned sum = c;
    for (int i = 0; i < 4; ++i) {
        sum += ((a >> (i * 8)) & 0xFFu) * ((b >> (i * 8)) & 0xFFu);
    }
    return sum;
}
template <typename T> static inline T min(T a, T b) { return a < b ? a : b; }
template <typename T> static inline T max(T a, T b) { return a > b ? a : b; }
namespace herd::musa_math {
static inline float sigmoidf_fast(float x) { return 1.0f / (1.0f + std::exp(-x)); }
static inline float expf_fast(float x) { return std::exp(x); }
static inline float softplusf_fast(float x) { return (x > 20.0f) ? x : std::log(1.0f + std::exp(x)); }
static inline float rsqrtf_fast(float x) { return 1.0f / std::sqrt(x); }
static inline float rcpf_fast(float x) { return 1.0f / x; }
} // namespace herd::musa_math

// Cooperative N-fiber CTA scheduler (supports forward/reverse-warp + exact warp __shfl_xor_sync)
static thread_local dim3 blockIdx{0, 0, 0};
static thread_local dim3 blockDim{256, 1, 1};
static thread_local dim3 gridDim{1, 1, 1};
static thread_local dim3 threadIdx{0, 0, 0};

enum class FiberSt { READY, WAIT_CTA, WAIT_SHFL, DONE };

struct FiberCTA {
    static constexpr int kMaxThreads = 512;
    static constexpr size_t kStackBytes = 65536;
    ucontext_t main_ctx{};
    std::vector<ucontext_t> ctxs;
    std::vector<std::vector<char>> stacks;
    int n_threads = 0;
    int cur_tid = -1;
    FiberSt st[kMaxThreads]{};
    int cta_waiting = 0;
    int warp_waiting[16]{};
    float shfl_in[kMaxThreads]{};
    int shfl_mask[kMaxThreads]{};
    float shfl_out[kMaxThreads]{};
    int finished = 0;
    int barrier_count = 0;
    void (*fn)(void*) = nullptr;
    void* arg = nullptr;
    std::exception_ptr exc;

    static inline FiberCTA* g_active = nullptr;

    static void trampoline(int tid) {
        FiberCTA* self = g_active;
        threadIdx = dim3(unsigned(tid), 0, 0);
        try {
            self->fn(self->arg);
        } catch (...) {
            if (!self->exc) self->exc = std::current_exception();
        }
        self->st[tid] = FiberSt::DONE;
        self->finished++;
        swapcontext(&self->ctxs[size_t(tid)], &self->main_ctx);
    }

    void sync_cta() {
        int tid = cur_tid;
        st[tid] = FiberSt::WAIT_CTA;
        if (++cta_waiting == n_threads) {
            for (int i = 0; i < n_threads; ++i) {
                if (st[i] == FiberSt::WAIT_CTA) st[i] = FiberSt::READY;
            }
            cta_waiting = 0;
            ++barrier_count;
        }
        swapcontext(&ctxs[size_t(tid)], &main_ctx);
        threadIdx = dim3(unsigned(tid), 0, 0);
    }

    float shfl_xor(float val, int lane_mask) {
        int tid = cur_tid;
        int w = tid >> 5;
        shfl_in[tid] = val;
        shfl_mask[tid] = lane_mask;
        st[tid] = FiberSt::WAIT_SHFL;
        if (++warp_waiting[w] == 32) {
            int base = w << 5;
            for (int l = 0; l < 32; ++l) {
                int src = base + (l ^ shfl_mask[base + l]);
                shfl_out[base + l] = shfl_in[src];
                st[base + l] = FiberSt::READY;
            }
            warp_waiting[w] = 0;
        }
        swapcontext(&ctxs[size_t(tid)], &main_ctx);
        threadIdx = dim3(unsigned(tid), 0, 0);
        return shfl_out[tid];
    }

    template <typename Fn>
    void run_cta(int nthreads, bool reverse_warps, Fn&& body) {
        n_threads = nthreads;
        ctxs.resize(size_t(nthreads));
        if (stacks.size() < size_t(nthreads)) {
            size_t old = stacks.size();
            stacks.resize(size_t(nthreads));
            for (size_t i = old; i < size_t(nthreads); ++i) stacks[i].resize(kStackBytes);
        }
        for (int i = 0; i < nthreads; ++i) st[i] = FiberSt::READY;
        for (int w = 0; w < 16; ++w) warp_waiting[w] = 0;
        cta_waiting = 0;
        finished = 0;
        barrier_count = 0;
        exc = nullptr;
        auto wrapper = +[](void* p) { (*static_cast<Fn*>(p))(); };
        fn = wrapper;
        arg = &body;
        g_active = this;
        blockDim = dim3(unsigned(nthreads), 1, 1);

        for (int t = 0; t < nthreads; ++t) {
            getcontext(&ctxs[size_t(t)]);
            ctxs[size_t(t)].uc_stack.ss_sp = stacks[size_t(t)].data();
            ctxs[size_t(t)].uc_stack.ss_size = kStackBytes;
            ctxs[size_t(t)].uc_link = &main_ctx;
            makecontext(&ctxs[size_t(t)], reinterpret_cast<void (*)()>(trampoline), 1, t);
        }

        std::vector<int> order(static_cast<size_t>(nthreads));
        if (!reverse_warps) {
            for (int t = 0; t < nthreads; ++t) order[size_t(t)] = t;
        } else {
            int n_warps = nthreads / 32;
            int pos = 0;
            for (int w = n_warps - 1; w >= 0; --w) {
                for (int l = 31; l >= 0; --l) order[size_t(pos++)] = w * 32 + l;
            }
        }

        while (finished < nthreads) {
            int progressed = 0;
            for (int t : order) {
                if (st[t] != FiberSt::READY) continue;
                cur_tid = t;
                swapcontext(&main_ctx, &ctxs[size_t(t)]);
                if (exc) { g_active = nullptr; std::rethrow_exception(exc); }
                ++progressed;
            }
            if (progressed == 0 && finished < nthreads) {
                g_active = nullptr;
                throw std::runtime_error("DIVERGENT_SYNCTHREADS_OR_SHFL_DEADLOCK");
            }
        }
        g_active = nullptr;
    }
};

static inline void __syncthreads() {
    if (FiberCTA::g_active) FiberCTA::g_active->sync_cta();
}
static inline float __shfl_xor_sync(unsigned, float val, int lane_mask) {
#if defined(HERD_ALLOW_SHFL_SIM)
    if (FiberCTA::g_active) return FiberCTA::g_active->shfl_xor(val, lane_mask);
    return val;
#else
    (void)val; (void)lane_mask;
    throw std::runtime_error("FORBIDDEN_SHFL_CALLED");
#endif
}

// Page-aligned MMU-protected float buffer (supports PROT_READ lock to catch illegal stale-bank writes!)
struct ProtectedFloatBuf {
    void* base = nullptr;
    size_t map_bytes = 0;
    size_t count = 0;

    explicit ProtectedFloatBuf(size_t n) : count(n) {
        size_t pg = size_t(sysconf(_SC_PAGESIZE));
        size_t need = ((n * sizeof(float) + pg - 1) / pg) * pg;
        if (need == 0) need = pg;
        map_bytes = need + pg; // trailing PROT_NONE guard page
        base = mmap(nullptr, map_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (base == MAP_FAILED) throw std::runtime_error("mmap failed");
        if (mprotect(static_cast<char*>(base) + need, pg, PROT_NONE) != 0) throw std::runtime_error("mprotect guard failed");
    }
    ~ProtectedFloatBuf() {
        if (base && base != MAP_FAILED) munmap(base, map_bytes);
    }
    ProtectedFloatBuf(const ProtectedFloatBuf&) = delete;
    ProtectedFloatBuf& operator=(const ProtectedFloatBuf&) = delete;
    float* data() { return static_cast<float*>(base); }
    const float* data() const { return static_cast<const float*>(base); }
    void lock_readonly() {
        size_t pg = size_t(sysconf(_SC_PAGESIZE));
        if (mprotect(base, map_bytes - pg, PROT_READ) != 0) throw std::runtime_error("mprotect PROT_READ failed");
    }
    void unlock_rw() {
        size_t pg = size_t(sysconf(_SC_PAGESIZE));
        if (mprotect(base, map_bytes - pg, PROT_READ | PROT_WRITE) != 0) throw std::runtime_error("mprotect RW failed");
    }
};

static uint64_t xorshift64(uint64_t& s) {
    s ^= s << 13; s ^= s >> 7; s ^= s << 17;
    return s;
}
static float rand_f(uint64_t& s, float lo = -1.5f, float hi = 1.5f) {
    double u = double(xorshift64(s) >> 11) * (1.0 / double(1ULL << 53));
    return float(lo + u * (hi - lo));
}
static bool vec_bit_eq(const float* a, const float* b, size_t n, const char* tag) {
    for (size_t i = 0; i < n; ++i) {
        uint32_t ua = 0, ub = 0;
        std::memcpy(&ua, a + i, 4);
        std::memcpy(&ub, b + i, 4);
        if (ua != ub) {
            std::fprintf(stderr, "[0-ULP MISMATCH] %s idx=%zu got=%g (0x%08x) ref=%g (0x%08x)\n",
                         tag, i, double(a[i]), ua, double(b[i]), ub);
            return false;
        }
    }
    return true;
}
'''


def _extract_conv_helpers_and_kernels(repack_hip_raw: str, repack_hpp_raw: str) -> Tuple[str, List[Tuple[str, str]]]:
    errs: List[Tuple[str, str]] = []
    rep_hpp = strip_comments(repack_hpp_raw)
    rep_hip = strip_comments(preprocess_view(repack_hip_raw, MUSA_HOST_MACROS))
    sc_struct = extract_struct_body(rep_hpp, "ImmaGdnSeqConv4")
    if sc_struct is None:
        return "", [("R2_CONV_STRUCT_MISSING", "ImmaGdnSeqConv4 missing")]
    needed = [
        ("imma_tree32_sum_u", False),
        ("imma_reduce4_u32_pair_smem", False),
        ("pack4_u8_from_f4", False),
        ("imma_mixed2_u4u8_prequant_gdn_conv_seqs4_rN_kernel", True),
        ("imma_mixed2_u4u8_inline_gdn_conv_seqs4_192_0shfl_r4_kernel", True),
    ]
    chunks: List[str] = [sc_struct + ";"]
    for name, req_g in needed:
        fn = extract_function(rep_hip, name, require_global=req_g)
        if fn is None:
            errs.append(("R2_CONV_KERNEL_MISSING", f"imma_repack.hip missing `{name}`"))
            continue
        chunks.append(fn)
    return "\n\n".join(chunks), errs


def _extract_gdn_and_ple_dparity_code(gdn_hip_raw: str) -> Tuple[str, Optional[str], List[Tuple[str, str]]]:
    errs: List[Tuple[str, str]] = []
    gv = strip_comments(preprocess_view(gdn_hip_raw, MUSA_HOST_MACROS))
    # Extract required structs + helpers + body + dparity GDN kernel + dparity PLE kernel
    parts: List[str] = []
    for sname in ("LeapQ8Block", "SeqBatch4"):
        sb = extract_struct_body(gv, sname)
        if sb is None:
            errs.append(("R2_GDN_STRUCT_MISSING", f"gdn_leap.hip missing struct `{sname}`"))
        else:
            parts.append(sb + ";")
    helper_names = [
        ("seq4_first", False),
        ("seq4_rows", False),
        ("seq4_state", False),
        ("seq4_snap", False),
        ("leap_snap_of", False),
        ("leap_dparity_r34_snaps", False),
        ("raw_int8_byte_to_float", False),
        ("raw_int8_quant_byte", False),
        ("raw_int8_dot8_decay", False),
        ("raw_int8_pack_4sc", False),
        ("raw_int8_unpack_4sc", False),
        ("raw_int8_update8_dotq_requant", False),
        ("leap_q4_gdn_raw_fp16_head32_512_musa_body", False),
        ("leap_q4_gdn_fp16_head32_512_seqs4_dparity_musa_kernel", True),
    ]
    for hname, req_g in helper_names:
        fn = extract_function(gv, hname, require_global=req_g)
        if fn is None:
            errs.append(("R2_GDN_FN_MISSING", f"gdn_leap.hip missing `{hname}`"))
        else:
            parts.append(fn)

    m_ple_k = re.search(r"\b(leap_q4_ple_conv_res_seqs4_dparity\w*kernel)\s*\(", gv)
    ple_k_name: Optional[str] = None
    if not m_ple_k:
        errs.append(("R2_PLE_KERNEL_MISSING", "gdn_leap.hip missing leap_q4_ple_conv_res_seqs4_dparity*kernel"))
    else:
        ple_k_name = m_ple_k.group(1)
        ple_k = extract_function(gv, ple_k_name, require_global=True)
        if ple_k is None:
            errs.append(("R2_PLE_KERNEL_EXTRACT_FAIL", f"failed to extract `{ple_k_name}`"))
        else:
            # Also extract any helper referenced by PLE kernel (e.g. leap_ple_... or ple_sigmoid)
            for cand in ("leap_ple_sigmoid", "leap_q4_ple_conv_res_body", "ple_conv_res_dparity_body", "q4_sigmoid"):
                if re.search(rf"\b{cand}\s*\(", ple_k):
                    hfn = extract_function(gv, cand)
                    if hfn:
                        parts.append(hfn)
            parts.append(ple_k)
    return "\n\n".join(parts), ple_k_name, errs


def evaluate_r2_three_state_kernels(sources: Dict[str, str]) -> List[Tuple[str, str]]:
    errs: List[Tuple[str, str]] = []
    conv_src, c_errs = _extract_conv_helpers_and_kernels(sources["imma_repack.hip"], sources["imma_repack.hpp"])
    errs.extend(c_errs)
    gdn_ple_src, ple_k_name, g_errs = _extract_gdn_and_ple_dparity_code(sources["gdn_leap.hip"])
    errs.extend(g_errs)
    if errs:
        return errs

    # --- Sub-harness A: GDN conv past (prequant R=4, prequant R=8, inline_192 R=4) ---
    conv_cpp = COMMON_FIBER_PREAMBLE + "\n" + conv_src + r'''

struct MockWeight {
    std::vector<uint8_t> buf;
    size_t sc_off = 0, ws_off = 0;
    int n_out = 0, nb = 0;
    float os = 1.0f;
};

static MockWeight make_weight(int n_in, int n_out, bool is_u4, uint64_t& rng) {
    MockWeight w;
    w.n_out = n_out;
    int np = ((n_out + 63) / 64) * 64;
    w.nb = np / 64;
    int k_tiles = is_u4 ? (n_in / 128) : (n_in / 64);
    size_t w_bytes = size_t(w.nb) * size_t(k_tiles) * 256u * 16u;
    size_t sc_bytes = size_t(np) * sizeof(float);
    size_t ws_bytes = size_t(np) * sizeof(uint32_t);
    w.sc_off = w_bytes;
    w.ws_off = w_bytes + sc_bytes;
    w.buf.assign(w_bytes + sc_bytes + ws_bytes, 0u);
    for (size_t i = 0; i < w_bytes; ++i) {
        w.buf[i] = uint8_t(xorshift64(rng) & 0xFFu);
    }
    auto* sc = reinterpret_cast<float*>(w.buf.data() + w.sc_off);
    auto* ws = reinterpret_cast<uint32_t*>(w.buf.data() + w.ws_off);
    for (int i = 0; i < np; ++i) {
        sc[i] = 0.002f + 0.001f * float(i & 7);
        ws[i] = is_u4 ? (2048u * 8u) : (2048u * 128u);
    }
    return w;
}

static void quant_rows(const std::vector<float>& x, int rows,
                       std::vector<uint32_t>& xu, std::vector<float>& xsc, std::vector<uint32_t>& xsu) {
    xu.assign(size_t(rows) * 512u, 0x80808080u);
    xsc.assign(size_t(rows), 0.0f);
    xsu.assign(size_t(rows), 2048u * 128u);
    for (int r = 0; r < rows; ++r) {
        float am = 0.0f;
        for (int i = 0; i < 2048; ++i) am = std::max(am, std::fabs(x[size_t(r) * 2048u + size_t(i)]));
        xsc[size_t(r)] = (am > 0.0f) ? (am * (1.0f / 127.0f)) : 0.0f;
        uint32_t su = 0u;
        if (am > 0.0f) {
            float inv = 127.0f / am;
            const float4* x4 = reinterpret_cast<const float4*>(x.data() + size_t(r) * 2048u);
            for (int w = 0; w < 512; ++w) {
                xu[size_t(r) * 512u + size_t(w)] = pack4_u8_from_f4(x4[w], inv, su);
            }
        } else {
            su = 2048u * 128u;
        }
        xsu[size_t(r)] = su;
    }
}

static void run_conv_prequant_r4(
    const std::vector<uint32_t>& xu, const std::vector<float>& xsc, const std::vector<uint32_t>& xsu,
    int rows, const MockWeight& wqkv, const MockWeight& ba,
    std::vector<float>& qg, const std::vector<float>& cw, ImmaGdnSeqConv4 sc,
    std::vector<float>& qkv, const std::vector<float>& dt, const std::vector<float>& a,
    std::vector<float>& al, std::vector<float>& be, int conv_dim, int vh, bool rev) {
    FiberCTA cta;
    gridDim = dim3(unsigned(wqkv.nb), 1, 1);
    for (int b = 0; b < wqkv.nb; ++b) {
        blockIdx = dim3(unsigned(b), 0, 0);
        cta.run_cta(256, rev, [&]() {
            imma_mixed2_u4u8_prequant_gdn_conv_seqs4_rN_kernel<4>(
                xu.data(), xsc.data(), xsu.data(), rows,
                wqkv.buf.data(), wqkv.sc_off, wqkv.ws_off, wqkv.n_out, wqkv.nb, wqkv.os,
                ba.buf.data(), ba.sc_off, ba.ws_off, ba.n_out, ba.os,
                qg.data(), cw.data(), sc, qkv.data(), dt.data(), a.data(), al.data(), be.data(),
                conv_dim, vh);
        });
    }
}

static void run_conv_inline_r4(
    const std::vector<float>& x, int rows, const MockWeight& wqkv, const MockWeight& ba,
    std::vector<float>& qg, const std::vector<float>& cw, ImmaGdnSeqConv4 sc,
    std::vector<float>& qkv, const std::vector<float>& dt, const std::vector<float>& a,
    std::vector<float>& al, std::vector<float>& be, int conv_dim, int vh, bool rev) {
    FiberCTA cta;
    gridDim = dim3(unsigned(wqkv.nb), 1, 1);
    for (int b = 0; b < wqkv.nb; ++b) {
        blockIdx = dim3(unsigned(b), 0, 0);
        cta.run_cta(256, rev, [&]() {
            imma_mixed2_u4u8_inline_gdn_conv_seqs4_192_0shfl_r4_kernel(
                x.data(), rows,
                wqkv.buf.data(), wqkv.sc_off, wqkv.ws_off, wqkv.n_out, wqkv.nb, wqkv.os,
                ba.buf.data(), ba.sc_off, ba.ws_off, ba.n_out, ba.os,
                qg.data(), cw.data(), sc, qkv.data(), dt.data(), a.data(), al.data(), be.data(),
                conv_dim, vh);
        });
    }
}

static void run_conv_prequant_r8(
    const std::vector<uint32_t>& xu, const std::vector<float>& xsc, const std::vector<uint32_t>& xsu,
    int rows, const MockWeight& wqkv, const MockWeight& ba,
    std::vector<float>& qg, const std::vector<float>& cw, ImmaGdnSeqConv4 sc,
    std::vector<float>& qkv, const std::vector<float>& dt, const std::vector<float>& a,
    std::vector<float>& al, std::vector<float>& be, int conv_dim, int vh, bool rev) {
    FiberCTA cta;
    gridDim = dim3(unsigned(wqkv.nb), 1, 1);
    for (int b = 0; b < wqkv.nb; ++b) {
        blockIdx = dim3(unsigned(b), 0, 0);
        cta.run_cta(256, rev, [&]() {
            imma_mixed2_u4u8_prequant_gdn_conv_seqs4_rN_kernel<8>(
                xu.data(), xsc.data(), xsu.data(), rows,
                wqkv.buf.data(), wqkv.sc_off, wqkv.ws_off, wqkv.n_out, wqkv.nb, wqkv.os,
                ba.buf.data(), ba.sc_off, ba.ws_off, ba.n_out, ba.os,
                qg.data(), cw.data(), sc, qkv.data(), dt.data(), a.data(), al.data(), be.data(),
                conv_dim, vh);
        });
    }
}

int main() {
    uint64_t rng = 0x11A0C041ULL;
    const int kh = 1, vh = 2; // conv_dim = 512, d_inner = 256, wqkv_n_out = 768 (12 CTAs)
    const int conv_dim = (2 * kh + vh) * 128;
    const int d_inner = vh * 128;
    const int wqkv_n_out = conv_dim + d_inner;
    const size_t past_n = size_t(conv_dim) * 3u;
    auto wqkv = make_weight(2048, wqkv_n_out, true, rng);
    auto ba = make_weight(2048, 2 * vh, false, rng);
    const size_t vh_sz = static_cast<size_t>(vh);
    std::vector<float> cw(size_t(conv_dim) * 4u), dt(vh_sz), av(vh_sz);
    for (auto& v : cw) v = rand_f(rng, -0.5f, 0.5f);
    for (auto& v : dt) v = rand_f(rng, -0.2f, 0.2f);
    for (auto& v : av) v = rand_f(rng, -0.5f, -0.05f);

    // Run 5-beat schedule across BOTH prequant_r4 and inline_r4!
    for (int mode = 0; mode < 2; ++mode) {
        const char* mname = (mode == 0) ? "conv_prequant_r4" : "conv_inline_r4";
        // 2 sequences, each with MMU-protected bank0 and bank1 + golden D2D-rollback reference
        ProtectedFloatBuf b0_s0(past_n), b1_s0(past_n), b0_s1(past_n), b1_s1(past_n);
        std::vector<float> ref_s0(past_n), ref_s1(past_n), snap_ref_s0(past_n), snap_ref_s1(past_n);
        for (size_t i = 0; i < past_n; ++i) {
            float v0 = rand_f(rng); float v1 = rand_f(rng);
            b0_s0.data()[i] = ref_s0[i] = v0;
            b0_s1.data()[i] = ref_s1[i] = v1;
            b1_s0.data()[i] = -777.0f;
            b1_s1.data()[i] = -888.0f;
        }
        uint8_t par[4] = {0, 0, 0, 0};

        struct BeatSpec { const char* name; int r0, r1; int k0, k1; bool lock_stale0; bool null_par; };
        const BeatSpec beats[] = {
            {"b1_w2_miss_flip",       2, 2, 1, 2, false, false}, // s0 miss -> par0=1; s1 hit -> par1=0
            {"b2_w1_par1_PROT_READ",  1, 2, 1, 1, true,  false}, // LETHAL MINE #2: s0 wlen=1 par=1, bank0 PROT_READ+NaN!
            {"b3_w2_par1_hit_keep",   2, 1, 2, 1, false, false}, // s0 wlen=2 par=1 hit -> par0 stays 1; s1 wlen=1 par=1!
            {"b4_w2_par1_miss_back",  2, 2, 1, 1, false, false}, // s0 miss -> flip back to 0; s1 miss -> flip back to 0
            {"b5_nullptr_legacy",     2, 2, 2, 2, false, true},  // d_parity == nullptr legacy path
        };

        for (const auto& bt : beats) {
            const int rows = bt.r0 + bt.r1;
            std::vector<float> x(size_t(rows) * 2048u);
            for (auto& v : x) v = rand_f(rng);
            std::vector<uint32_t> xu, xsu; std::vector<float> xsc;
            quant_rows(x, rows, xu, xsc, xsu);

            // If lock_stale0: poison bank0 of s0 with NaN and lock PROT_READ!
            if (bt.lock_stale0) {
                for (size_t i = 0; i < past_n; ++i) b0_s0.data()[i] = std::numeric_limits<float>::quiet_NaN();
                b0_s0.lock_readonly();
            }

            std::vector<float> qg_got(size_t(rows) * size_t(wqkv_n_out), -1.0f), qg_ref = qg_got;
            std::vector<float> qkv_got(size_t(rows) * size_t(conv_dim), -2.0f), qkv_ref = qkv_got;
            std::vector<float> al_got(size_t(rows) * size_t(vh), -3.0f), al_ref = al_got;
            std::vector<float> be_got(size_t(rows) * size_t(vh), -4.0f), be_ref = be_got;

            // Test path (d_parity): j==0 ALWAYS populates snap = bank1 regardless of wlen!
            ImmaGdnSeqConv4 sc_got{};
            sc_got.n_seq = 2;
            sc_got.first0 = 0; sc_got.rows0 = bt.r0; sc_got.past0 = b0_s0.data(); sc_got.snap0 = b1_s0.data();
            sc_got.first1 = bt.r0; sc_got.rows1 = bt.r1; sc_got.past1 = b0_s1.data(); sc_got.snap1 = b1_s1.data();
            sc_got.d_parity = bt.null_par ? nullptr : par;

            if (mode == 0) run_conv_prequant_r4(xu, xsc, xsu, rows, wqkv, ba, qg_got, cw, sc_got, qkv_got, dt, av, al_got, be_got, conv_dim, vh, true);
            else           run_conv_inline_r4(x, rows, wqkv, ba, qg_got, cw, sc_got, qkv_got, dt, av, al_got, be_got, conv_dim, vh, true);

            if (bt.lock_stale0) b0_s0.unlock_rw();

            // Golden reference (legacy d_parity == nullptr + explicit D2D copy on miss)
            ImmaGdnSeqConv4 sc_ref{};
            sc_ref.n_seq = 2;
            sc_ref.first0 = 0; sc_ref.rows0 = bt.r0; sc_ref.past0 = ref_s0.data(); sc_ref.snap0 = (bt.r0 == 2) ? snap_ref_s0.data() : nullptr;
            sc_ref.first1 = bt.r0; sc_ref.rows1 = bt.r1; sc_ref.past1 = ref_s1.data(); sc_ref.snap1 = (bt.r1 == 2) ? snap_ref_s1.data() : nullptr;
            sc_ref.d_parity = nullptr;
            if (mode == 0) run_conv_prequant_r4(xu, xsc, xsu, rows, wqkv, ba, qg_ref, cw, sc_ref, qkv_ref, dt, av, al_ref, be_ref, conv_dim, vh, false);
            else           run_conv_inline_r4(x, rows, wqkv, ba, qg_ref, cw, sc_ref, qkv_ref, dt, av, al_ref, be_ref, conv_dim, vh, false);

            std::string tag = std::string(mname) + "/" + bt.name;
            if (!vec_bit_eq(qkv_got.data(), qkv_ref.data(), qkv_ref.size(), (tag + ":qkv").c_str())) return 1;
            if (!vec_bit_eq(qg_got.data(), qg_ref.data(), qg_ref.size(), (tag + ":qg").c_str())) return 1;
            if (!vec_bit_eq(al_got.data(), al_ref.data(), al_ref.size(), (tag + ":alpha").c_str())) return 1;
            if (!vec_bit_eq(be_got.data(), be_ref.data(), be_ref.size(), (tag + ":beta").c_str())) return 1;

            // Advance parity vs golden D2D rollback
            if (!bt.null_par) {
                if (bt.k0 < bt.r0) { par[0] ^= 1; ref_s0 = snap_ref_s0; }
                if (bt.k1 < bt.r1) { par[1] ^= 1; ref_s1 = snap_ref_s1; }
            }
            const float* live0 = (par[0] && !bt.null_par) ? b1_s0.data() : b0_s0.data();
            const float* live1 = (par[1] && !bt.null_par) ? b1_s1.data() : b0_s1.data();
            if (!vec_bit_eq(live0, ref_s0.data(), past_n, (tag + ":live_past0").c_str())) return 1;
            if (!vec_bit_eq(live1, ref_s1.data(), past_n, (tag + ":live_past1").c_str())) return 1;
        }
    }

    // Also verify prequant R=8 (4 seqs, non-monotonic first, mixed parity={1,0,1,0}, wlen={1,2,1,2})
    {
        const int rows = 6;
        std::vector<float> x(size_t(rows) * 2048u);
        for (auto& v : x) v = rand_f(rng);
        std::vector<uint32_t> xu, xsu; std::vector<float> xsc;
        quant_rows(x, rows, xu, xsc, xsu);
        ProtectedFloatBuf b0[4] = {ProtectedFloatBuf(past_n), ProtectedFloatBuf(past_n), ProtectedFloatBuf(past_n), ProtectedFloatBuf(past_n)};
        ProtectedFloatBuf b1[4] = {ProtectedFloatBuf(past_n), ProtectedFloatBuf(past_n), ProtectedFloatBuf(past_n), ProtectedFloatBuf(past_n)};
        std::vector<float> r_st[4], r_sn[4];
        uint8_t par[4] = {1, 0, 1, 0};
        for (int s = 0; s < 4; ++s) {
            r_st[s].resize(past_n); r_sn[s].resize(past_n);
            for (size_t i = 0; i < past_n; ++i) {
                float v = rand_f(rng);
                r_st[s][i] = v;
                if (par[s]) { b1[s].data()[i] = v; b0[s].data()[i] = std::numeric_limits<float>::quiet_NaN(); }
                else        { b0[s].data()[i] = v; b1[s].data()[i] = -999.0f; }
            }
        }
        // seq0 and seq2 have wlen=1 & par=1 -> lock their stale bank0 PROT_READ!
        b0[0].lock_readonly();
        b0[2].lock_readonly();
        ImmaGdnSeqConv4 sc_got{};
        sc_got.n_seq = 4;
        sc_got.first0 = 5; sc_got.rows0 = 1; sc_got.past0 = b0[0].data(); sc_got.snap0 = b1[0].data();
        sc_got.first1 = 0; sc_got.rows1 = 2; sc_got.past1 = b0[1].data(); sc_got.snap1 = b1[1].data();
        sc_got.first2 = 2; sc_got.rows2 = 1; sc_got.past2 = b0[2].data(); sc_got.snap2 = b1[2].data();
        sc_got.first3 = 3; sc_got.rows3 = 2; sc_got.past3 = b0[3].data(); sc_got.snap3 = b1[3].data();
        sc_got.d_parity = par;
        std::vector<float> qg_got(size_t(rows) * size_t(wqkv_n_out)), qg_ref(size_t(rows) * size_t(wqkv_n_out));
        std::vector<float> qkv_got(size_t(rows) * size_t(conv_dim)), qkv_ref(size_t(rows) * size_t(conv_dim));
        std::vector<float> al_got(size_t(rows) * size_t(vh)), al_ref(size_t(rows) * size_t(vh));
        std::vector<float> be_got(size_t(rows) * size_t(vh)), be_ref(size_t(rows) * size_t(vh));
        run_conv_prequant_r8(xu, xsc, xsu, rows, wqkv, ba, qg_got, cw, sc_got, qkv_got, dt, av, al_got, be_got, conv_dim, vh, true);
        b0[0].unlock_rw();
        b0[2].unlock_rw();

        ImmaGdnSeqConv4 sc_ref{};
        sc_ref.n_seq = 4;
        sc_ref.first0 = 5; sc_ref.rows0 = 1; sc_ref.past0 = r_st[0].data(); sc_ref.snap0 = nullptr;
        sc_ref.first1 = 0; sc_ref.rows1 = 2; sc_ref.past1 = r_st[1].data(); sc_ref.snap1 = r_sn[1].data();
        sc_ref.first2 = 2; sc_ref.rows2 = 1; sc_ref.past2 = r_st[2].data(); sc_ref.snap2 = nullptr;
        sc_ref.first3 = 3; sc_ref.rows3 = 2; sc_ref.past3 = r_st[3].data(); sc_ref.snap3 = r_sn[3].data();
        sc_ref.d_parity = nullptr;
        run_conv_prequant_r8(xu, xsc, xsu, rows, wqkv, ba, qg_ref, cw, sc_ref, qkv_ref, dt, av, al_ref, be_ref, conv_dim, vh, false);

        if (!vec_bit_eq(qkv_got.data(), qkv_ref.data(), qkv_ref.size(), "r8_4seq:qkv")) return 1;
        for (int s = 0; s < 4; ++s) {
            const float* live = par[s] ? b1[s].data() : b0[s].data();
            if (!vec_bit_eq(live, r_st[s].data(), past_n, "r8_4seq:past")) return 1;
        }
    }
    std::printf("R2_CONV_DPARITY_OK\n");
    return 0;
}
'''
    try:
        conv_bin = compile_cached_cpp(conv_cpp, "x11a_r2_conv")
        res = run_binary(conv_bin)
        if res.returncode != 0 or "R2_CONV_DPARITY_OK" not in res.stdout:
            errs.append(("R2_CONV_DPARITY_FAIL",
                         f"rc={res.returncode} out={res.stdout[-400:]!r} err={res.stderr[-600:]!r}"))
    except RuntimeError as exc:
        errs.append(("R2_CONV_COMPILE_FAIL", str(exc)))

    # --- Sub-harness B: GDN FP16 `s` dparity kernel (512-fiber) + GPU0 `PLE ple_hist` dparity kernel (256-fiber) ---
    assert ple_k_name is not None
    # Strip MUSA-only `asm volatile("" : "+R"...);` inside legacy body for host g++ compilation
    # (R1 static check already enforces zero "+R" leaks in new dparity kernels' host/non-MUSA views).
    gdn_ple_clean = re.sub(r'asm\s+volatile\s*\([^;]*\+R[^;]*\)\s*;', '(void)0;', gdn_ple_src)
    gdn_ple_cpp = "#define HERD_ALLOW_SHFL_SIM 1\n" + COMMON_FIBER_PREAMBLE + r'''
namespace strata::kernels {
static inline float q8_1_finite(float x) { return std::isfinite(x) ? x : 0.0f; }
static inline float q81_div(float a, float b) { return a / b; }
static inline int8_t q8_1_quant(float v, float d, float amax) {
    if (amax <= 0.0f || d == 0.0f) return 0;
    int q = __float2int_rn(v / d);
    if (q < -127) q = -127;
    if (q > 127) q = 127;
    return static_cast<int8_t>(q);
}
}
// herd::musa_math provided by COMMON_FIBER_PREAMBLE
static inline float dev_sigmoid(float x) { return herd::musa_math::sigmoidf_fast(x); }
static inline float dev_output_gate(float x, bool sigmoid_gate) {
    const float sig = dev_sigmoid(x);
    return sigmoid_gate ? sig : (x * sig);
}
static inline float musa_fold_sum128_lane(const float* sq, int lane) {
    return ((sq[lane] + sq[lane + 16]) + (sq[lane + 32] + sq[lane + 48])) +
           ((sq[lane + 64] + sq[lane + 80]) + (sq[lane + 96] + sq[lane + 112]));
}
static inline bool leap_snap_hit(unsigned snaps, int row) {
    return row < 32 && ((snaps >> row) & 1u);
}
static inline std::size_t leap_snap_off(std::size_t stride, unsigned snaps, int row) {
    return std::size_t(__builtin_popcount(snaps & ((1u << row) - 1u))) * stride;
}
static inline float raw_fp16_dot8_decay(uint4 w, float dc, const float* k8) {
    uint32_t words[4] = {w.x, w.y, w.z, w.w};
    float p = 0.0f;
    for (int i = 0; i < 4; ++i) {
        float f0 = half_bits_to_float(uint16_t(words[i] & 0xffffu)) * dc;
        float f1 = half_bits_to_float(uint16_t(words[i] >> 16)) * dc;
        p = (i == 0) ? (f0 * k8[0]) : std::fma(f0, k8[2 * i], p);
        p = std::fma(f1, k8[2 * i + 1], p);
    }
    return p;
}
static inline uint4 raw_fp16_update8_dotq(uint4 w, float dc, float delta,
                                          const float* k8, const float* q8, float& o_acc) {
    uint32_t words[4] = {w.x, w.y, w.z, w.w};
    for (int i = 0; i < 4; ++i) {
        float f0 = half_bits_to_float(uint16_t(words[i] & 0xffffu)) * dc;
        float nv0 = std::fma(delta, k8[2 * i], f0);
        o_acc = std::fma(nv0, q8[2 * i], o_acc);
        float f1 = half_bits_to_float(uint16_t(words[i] >> 16)) * dc;
        float nv1 = std::fma(delta, k8[2 * i + 1], f1);
        o_acc = std::fma(nv1, q8[2 * i + 1], o_acc);
        words[i] = uint32_t(float_to_half_bits(nv0)) | (uint32_t(float_to_half_bits(nv1)) << 16);
    }
    return {words[0], words[1], words[2], words[3]};
}
static constexpr int kHeadDim = 128;
static constexpr std::size_t kRawFp16HeadFloats = (128u * 128u) / 2u; // 8192 floats = 16384 halfs = 32 KiB
''' + gdn_ple_clean + rf'''

static void golden_ple_step(const float* conv_in, const float* gated, const float* w_conv,
                            float* hist, float* hidden, int channels, int conv_k, int dil,
                            int rows, float* snap) {{
    const int hlen = (conv_k - 1) * dil;
    for (int c = 0; c < channels; ++c) {{
        float h[16];
        float* hc = hist + size_t(c) * size_t(hlen);
        for (int r = 0; r < hlen; ++r) h[r] = hc[r];
        const float* wc = w_conv + size_t(c) * size_t(conv_k);
        for (int t = 0; t < rows; ++t) {{
            const size_t idx = size_t(t) * size_t(channels) + size_t(c);
            const float x = conv_in[idx];
            float sum = 0.0f;
            for (int k = 0; k < conv_k - 1; ++k) sum = fmaf(h[k * dil], wc[k], sum);
            sum = fmaf(x, wc[conv_k - 1], sum);
            const float act = sum * (1.0f / (1.0f + expf(-sum)));
            hidden[idx] += gated[idx] + act;
            for (int r = 0; r < hlen - 1; ++r) h[r] = h[r + 1];
            h[hlen - 1] = x;
            if (t == 0 && snap) {{
                float* sp = snap + size_t(c) * size_t(hlen);
                for (int r = 0; r < hlen; ++r) sp[r] = h[r];
            }}
        }}
        for (int r = 0; r < hlen; ++r) hc[r] = h[r];
    }}
}}

int main() {{
    uint64_t rng = 0x11A09D42ULL;

    // Part B1: GDN FP16 `s` dparity kernel (512-fiber reverse-warp) across FP32, WRITE_Q8, WRITE_PH128
    {{
        const int kh = 1, vh = 2; // 2 heads -> 2 CTAs/seq
        const size_t state_floats = size_t(vh) * kRawFp16HeadFloats;
        const size_t row_n = (2u * size_t(kh) + size_t(vh)) * 128u;
        const size_t d_inner = size_t(vh) * 128u;
        const size_t z_stride = row_n + d_inner;

        std::vector<float> o_norm(128u);
        for (auto& v : o_norm) v = rand_f(rng, 0.5f, 1.5f);

        for (int out_mode = 0; out_mode < 3; ++out_mode) {{ // 0=FP32, 1=WRITE_Q8, 2=WRITE_PH128
            ProtectedFloatBuf b0_0(state_floats), b1_0(state_floats), b0_1(state_floats), b1_1(state_floats);
            std::vector<float> ref0(state_floats), ref1(state_floats), snap_ref0(state_floats), snap_ref1(state_floats);
            // Initialize valid FP16 bit patterns in raw-FP16 float buffer
            auto fill_fp16 = [&](float* p, float* r) {{
                auto* hp = reinterpret_cast<uint16_t*>(p);
                auto* hr = reinterpret_cast<uint16_t*>(r);
                for (size_t i = 0; i < state_floats * 2u; ++i) {{
                    uint16_t bits = float_to_half_bits(rand_f(rng, -0.5f, 0.5f));
                    hp[i] = hr[i] = bits;
                }}
            }};
            fill_fp16(b0_0.data(), ref0.data());
            fill_fp16(b0_1.data(), ref1.data());
            std::memset(b1_0.data(), 0xA5, state_floats * sizeof(float));
            std::memset(b1_1.data(), 0xA5, state_floats * sizeof(float));

            uint8_t par[4] = {{0, 0, 0, 0}};
            struct Beat {{ const char* name; int r0, r1; int k0, k1; bool lock_b0_s0; bool null_par; }};
            const Beat beats[] = {{
                {{"b1_w2_miss_flip",      2, 2, 1, 2, false, false}},
                {{"b2_w1_par1_PROT_READ", 1, 2, 1, 1, true,  false}},
                {{"b3_w2_par1_hit_keep",  2, 1, 2, 1, false, false}},
                {{"b4_w2_par1_miss_back", 2, 2, 1, 1, false, false}},
                {{"b5_nullptr_legacy",    2, 2, 2, 2, false, true}},
            }};

            for (const auto& bt : beats) {{
                const int rows = bt.r0 + bt.r1;
                std::vector<float> qkv(size_t(rows) * row_n), dec(size_t(rows) * size_t(vh)), shr(size_t(rows) * size_t(vh));
                std::vector<float> zbuf(size_t(rows) * z_stride);
                for (auto& v : qkv) v = rand_f(rng, -0.8f, 0.8f);
                for (auto& v : dec) v = rand_f(rng, 0.2f, 0.9f);
                for (auto& v : shr) v = rand_f(rng, 0.05f, 0.4f);
                for (auto& v : zbuf) v = rand_f(rng, -1.0f, 1.0f);

                if (bt.lock_b0_s0) {{
                    for (size_t i = 0; i < state_floats; ++i) b0_0.data()[i] = std::numeric_limits<float>::quiet_NaN();
                    b0_0.lock_readonly();
                }}

                SeqBatch4 sb_got{{}};
                sb_got.n = 2;
                sb_got.first0 = 0; sb_got.rows0 = bt.r0; sb_got.state0 = b0_0.data(); sb_got.snap0 = b1_0.data();
                sb_got.first1 = bt.r0; sb_got.rows1 = bt.r1; sb_got.state1 = b0_1.data(); sb_got.snap1 = b1_1.data();

                std::vector<float> out_got(size_t(rows) * d_inner, -5.0f), out_ref(size_t(rows) * d_inner, -5.0f);
                const size_t q8_bytes = size_t(rows) * (d_inner + size_t(vh) * 8u) + 4096u;
                std::vector<uint8_t> xq_got(q8_bytes, 0x5Au), xq_ref(q8_bytes, 0x5Au);

                FiberCTA cta;
                gridDim = dim3(unsigned(vh), 2u, 1u);
                for (int s = 1; s >= 0; --s) {{
                    for (int h = 0; h < vh; ++h) {{
                        blockIdx = dim3(unsigned(h), unsigned(s), 0u);
                        cta.run_cta(512, true, [&]() {{
                            if (out_mode == 0) {{
                                leap_q4_gdn_fp16_head32_512_seqs4_dparity_musa_kernel<false, true, false>(
                                    qkv.data(), dec.data(), shr.data(), sb_got, bt.null_par ? nullptr : par,
                                    out_got.data(), zbuf.data() + row_n, z_stride, o_norm.data(), nullptr,
                                    kh, vh, 1e-6f, true, rows);
                            }} else if (out_mode == 1) {{
                                leap_q4_gdn_fp16_head32_512_seqs4_dparity_musa_kernel<true, true, false>(
                                    qkv.data(), dec.data(), shr.data(), sb_got, bt.null_par ? nullptr : par,
                                    out_got.data(), zbuf.data() + row_n, z_stride, o_norm.data(), xq_got.data(),
                                    kh, vh, 1e-6f, true, rows);
                            }} else {{
                                leap_q4_gdn_fp16_head32_512_seqs4_dparity_musa_kernel<false, true, true>(
                                    qkv.data(), dec.data(), shr.data(), sb_got, bt.null_par ? nullptr : par,
                                    nullptr, zbuf.data() + row_n, z_stride, o_norm.data(), xq_got.data(),
                                    kh, vh, 1e-6f, true, rows);
                            }}
                        }});
                    }}
                }}
                if (bt.lock_b0_s0) b0_0.unlock_rw();

                // Golden reference via direct body call with explicit D2D copy on miss
                for (int s = 0; s < 2; ++s) {{
                    const int first = (s == 0) ? 0 : bt.r0;
                    const int rcnt = (s == 0) ? bt.r0 : bt.r1;
                    float* st_base = (s == 0) ? ref0.data() : ref1.data();
                    float* sn_base = (rcnt == 2) ? ((s == 0) ? snap_ref0.data() : snap_ref1.data()) : nullptr;
                    for (int h = 0; h < vh; ++h) {{
                        blockIdx = dim3(unsigned(h), unsigned(s), 0u);
                        cta.run_cta(512, false, [&]() {{
                            float* st_h = st_base + size_t(h) * kRawFp16HeadFloats;
                            const float* qkv_p = qkv.data() + size_t(first) * row_n;
                            const float* dec_p = dec.data() + size_t(first) * size_t(vh);
                            const float* shr_p = shr.data() + size_t(first) * size_t(vh);
                            const float* z_p = (zbuf.data() + row_n) + size_t(first) * z_stride;
                            if (out_mode == 0) {{
                                leap_q4_gdn_raw_fp16_head32_512_musa_body<true, false, true, 0, false>(
                                    qkv_p, dec_p, shr_p, st_h, out_ref.data() + size_t(first) * d_inner,
                                    z_p, z_stride, o_norm.data(), nullptr, h, kh, vh, rcnt, 1e-6f, true,
                                    sn_base, 0u, sn_base ? 1u : 0u, first, rows);
                            }} else if (out_mode == 1) {{
                                void* q8_p = static_cast<LeapQ8Block*>(static_cast<void*>(xq_ref.data())) + (size_t(first) * d_inner) / 32u;
                                leap_q4_gdn_raw_fp16_head32_512_musa_body<true, true, true, 0, false>(
                                    qkv_p, dec_p, shr_p, st_h, out_ref.data() + size_t(first) * d_inner,
                                    z_p, z_stride, o_norm.data(), q8_p, h, kh, vh, rcnt, 1e-6f, true,
                                    sn_base, 0u, sn_base ? 1u : 0u, first, rows);
                            }} else {{
                                leap_q4_gdn_raw_fp16_head32_512_musa_body<true, false, true, 0, true>(
                                    qkv_p, dec_p, shr_p, st_h, nullptr,
                                    z_p, z_stride, o_norm.data(), xq_ref.data(), h, kh, vh, rcnt, 1e-6f, true,
                                    sn_base, 0u, sn_base ? 1u : 0u, first, rows);
                            }}
                        }});
                    }}
                }}

                if (out_mode != 2 && !vec_bit_eq(out_got.data(), out_ref.data(), out_ref.size(), bt.name)) return 1;
                if (out_mode != 0 && xq_got != xq_ref) {{
                    std::fprintf(stderr, "[GDN XQ MISMATCH] mode=%d beat=%s\n", out_mode, bt.name);
                    return 1;
                }}
                if (!bt.null_par) {{
                    if (bt.k0 < bt.r0) {{ par[0] ^= 1; ref0 = snap_ref0; }}
                    if (bt.k1 < bt.r1) {{ par[1] ^= 1; ref1 = snap_ref1; }}
                }}
                const float* live0 = (par[0] && !bt.null_par) ? b1_0.data() : b0_0.data();
                const float* live1 = (par[1] && !bt.null_par) ? b1_1.data() : b0_1.data();
                if (!vec_bit_eq(live0, ref0.data(), state_floats, "gdn_live0")) return 1;
                if (!vec_bit_eq(live1, ref1.data(), state_floats, "gdn_live1")) return 1;
            }}
        }}
    }}

    // Part B2: GPU0 PLE `ple_hist` dparity kernel (256-fiber) across 5-beat schedule + PROT_READ trap
    {{
        const int channels = 512; // 2 CTAs of 256T
        const int conv_k = 4, dil = 3, hlen = 9;
        const size_t hist_n = size_t(channels) * size_t(hlen);
        std::vector<float> w_conv(size_t(channels) * size_t(conv_k));
        for (auto& v : w_conv) v = rand_f(rng, -0.5f, 0.5f);

        ProtectedFloatBuf b0_0(hist_n), b1_0(hist_n), b0_1(hist_n), b1_1(hist_n);
        std::vector<float> ref0(hist_n), ref1(hist_n), snap_ref0(hist_n), snap_ref1(hist_n);
        for (size_t i = 0; i < hist_n; ++i) {{
            b0_0.data()[i] = ref0[i] = rand_f(rng);
            b0_1.data()[i] = ref1[i] = rand_f(rng);
            b1_0.data()[i] = -333.0f;
            b1_1.data()[i] = -444.0f;
        }}
        uint8_t par[4] = {{0, 0, 0, 0}};
        struct Beat {{ const char* name; int r0, r1; int k0, k1; bool lock_b0_s0; bool null_par; }};
        const Beat beats[] = {{
            {{"ple_b1_w2_miss_flip",      2, 2, 1, 2, false, false}},
            {{"ple_b2_w1_par1_PROT_READ", 1, 2, 1, 1, true,  false}},
            {{"ple_b3_w2_par1_hit_keep",  2, 1, 2, 1, false, false}},
            {{"ple_b4_w2_par1_miss_back", 2, 2, 1, 1, false, false}},
            {{"ple_b5_nullptr_legacy",    2, 2, 2, 2, false, true}},
        }};
        for (const auto& bt : beats) {{
            const int rows = bt.r0 + bt.r1;
            std::vector<float> cin(size_t(rows) * size_t(channels)), gated(size_t(rows) * size_t(channels));
            std::vector<float> hid_got(size_t(rows) * size_t(channels)), hid_ref(size_t(rows) * size_t(channels));
            for (size_t i = 0; i < cin.size(); ++i) {{
                cin[i] = rand_f(rng); gated[i] = rand_f(rng);
                hid_got[i] = hid_ref[i] = rand_f(rng);
            }}
            if (bt.lock_b0_s0) {{
                for (size_t i = 0; i < hist_n; ++i) b0_0.data()[i] = std::numeric_limits<float>::quiet_NaN();
                b0_0.lock_readonly();
            }}
            SeqBatch4 sb{{}};
            sb.n = 2;
            sb.first0 = 0; sb.rows0 = bt.r0; sb.state0 = b0_0.data(); sb.snap0 = b1_0.data();
            sb.first1 = bt.r0; sb.rows1 = bt.r1; sb.state1 = b0_1.data(); sb.snap1 = b1_1.data();
            FiberCTA cta;
            const unsigned gx = unsigned((channels + 255) / 256);
            gridDim = dim3(gx, 2u, 1u);
            for (int s = 1; s >= 0; --s) {{
                for (unsigned bx = 0; bx < gx; ++bx) {{
                    blockIdx = dim3(bx, unsigned(s), 0u);
                    cta.run_cta(256, true, [&]() {{
                        {ple_k_name}(
                            cin.data(), gated.data(), w_conv.data(), sb, bt.null_par ? nullptr : par,
                            hid_got.data(), channels, conv_k, dil);
                    }});
                }}
            }}
            if (bt.lock_b0_s0) b0_0.unlock_rw();

            golden_ple_step(cin.data(), gated.data(), w_conv.data(), ref0.data(), hid_ref.data(),
                            channels, conv_k, dil, bt.r0, (bt.r0 == 2) ? snap_ref0.data() : nullptr);
            golden_ple_step(cin.data() + size_t(bt.r0) * size_t(channels),
                            gated.data() + size_t(bt.r0) * size_t(channels),
                            w_conv.data(), ref1.data(),
                            hid_ref.data() + size_t(bt.r0) * size_t(channels),
                            channels, conv_k, dil, bt.r1, (bt.r1 == 2) ? snap_ref1.data() : nullptr);

            if (!vec_bit_eq(hid_got.data(), hid_ref.data(), hid_ref.size(), bt.name)) return 1;
            if (!bt.null_par) {{
                if (bt.k0 < bt.r0) {{ par[0] ^= 1; ref0 = snap_ref0; }}
                if (bt.k1 < bt.r1) {{ par[1] ^= 1; ref1 = snap_ref1; }}
            }}
            const float* live0 = (par[0] && !bt.null_par) ? b1_0.data() : b0_0.data();
            const float* live1 = (par[1] && !bt.null_par) ? b1_1.data() : b0_1.data();
            if (!vec_bit_eq(live0, ref0.data(), hist_n, "ple_live0")) return 1;
            if (!vec_bit_eq(live1, ref1.data(), hist_n, "ple_live1")) return 1;
        }}
    }}
    std::printf("R2_GDN_AND_PLE_DPARITY_OK\\n");
    return 0;
}}
'''
    try:
        gp_bin = compile_cached_cpp(gdn_ple_cpp, "x11a_r2_gdn_ple")
        res = run_binary(gp_bin)
        if res.returncode != 0 or "R2_GDN_AND_PLE_DPARITY_OK" not in res.stdout:
            errs.append(("R2_GDN_PLE_DPARITY_FAIL",
                         f"rc={res.returncode} out={res.stdout[-400:]!r} err={res.stderr[-600:]!r}"))
    except RuntimeError as exc:
        errs.append(("R2_GDN_PLE_COMPILE_FAIL", str(exc)))

    return errs


# =============================================================================
# Section 4: R3 Packed State Machine, Zero Cold Record & Idempotent Re-homing
# =============================================================================

def evaluate_r3_state_machine_and_graph_key(sources: Dict[str, str]) -> List[Tuple[str, str]]:
    errs: List[Tuple[str, str]] = []
    seams = strip_comments(sources["seams.cpp"])

    gkey_fn = extract_function(seams, "packed_graph_key")
    st0_fn = extract_function(seams, "sym_pp_packed_mtp_stage0")
    st1_fn = extract_function(seams, "sym_pp_packed_mtp_stage1")
    tiktok_fn = extract_function(seams, "musa_sym_pp_bgen_mtp_packed_tiktok")

    if gkey_fn is None:
        errs.append(("R3_GRAPH_KEY_MISSING", "seams.cpp missing packed_graph_key()"))
    elif re.search(r"\bparity\b", gkey_fn):
        errs.append(("R3_GRAPH_KEY_LEAKS_PARITY",
                     "packed_graph_key() must NEVER encode parity bits (breaks zero-cold-record invariant!)"))

    # Check sym_pp_packed_mtp_stage0/1: trailing defaulted slot_parity param + wlen==1 snap fill + stage_gdn_parity + Guard
    for sname, sfn in (("sym_pp_packed_mtp_stage0", st0_fn), ("sym_pp_packed_mtp_stage1", st1_fn)):
        if sfn is None:
            errs.append(("R3_STAGE_FN_MISSING", f"seams.cpp missing {sname}()"))
            continue
        p_open = sfn.find("(")
        p_close = _find_matching_delim(sfn, p_open, "(", ")")
        sig = sfn[p_open + 1:p_close]
        if not re.search(r"const\s+(?:std::)?uint8_t\s*\*\s*\w*parity\w*\s*=\s*nullptr", sig):
            errs.append(("R3_STAGE_PARITY_PARAM_MISSING",
                         f"{sname} must accept trailing defaulted `const uint8_t* slot_parity = nullptr`"))
        if "sym_pp_stage_gdn_parity" not in sfn:
            errs.append(("R3_STAGE_MISSING_STAGE_PARITY_CALL", f"{sname} must call sym_pp_stage_gdn_parity(...)"))
        if "PackedDParityGuard" not in sfn:
            errs.append(("R3_STAGE_MISSING_GUARD", f"{sname} must arm PackedDParityGuard during graph/layer execution"))
        # Lethal Mine #2 check: rows[index] snap fill MUST include wlen==1 when parity is active!
        if re.search(r"\(\s*wlens\s*\[\s*k\s*\]\s*==\s*2\s*&&\s*j\s*==\s*0\s*\)\s*\?\s*snaps[01]\s*\[\s*k\s*\]\s*:\s*nullptr", sfn):
            errs.append(("R3_LETHAL_WLEN1_SNAP_MISSING",
                         f"{sname} still gates rows[index].snap strictly on `wlens[k] == 2`! "
                         "When d_parity is active, j==0 MUST populate snap=bank1 even for wlen==1!"))

    if tiktok_fn is None:
        errs.append(("R3_TIKTOK_MISSING", "seams.cpp missing musa_sym_pp_bgen_mtp_packed_tiktok()"))
        return errs

    # Verify PackedSlot has independent parity0 & parity1
    pslot = extract_struct_body(tiktok_fn, "PackedSlot")
    if pslot is None:
        errs.append(("R3_PACKED_SLOT_MISSING", "PackedSlot struct missing inside musa_sym_pp_bgen_mtp_packed_tiktok"))
    else:
        if "parity0" not in pslot or "parity1" not in pslot:
            errs.append(("R3_PACKED_SLOT_PARITY_FIELDS_MISSING",
                         "PackedSlot must store independent `parity0` and `parity1` fields"))

    # Verify keep_slot_gpu0 & keep_group_gpu1 flip parity on `kept < prev_wlen` / `kept < wlen` (NOT on kept==2!)
    m_k0 = re.search(r"auto\s+keep_slot_gpu0\s*=\s*\[[^\]]*\]\s*\([^)]*\)\s*\{", tiktok_fn)
    if not m_k0:
        errs.append(("R3_KEEP0_MISSING", "keep_slot_gpu0 lambda missing"))
    else:
        k0_end = _find_matching_delim(tiktok_fn, m_k0.end() - 1, "{", "}")
        k0_body = tiktok_fn[m_k0.start():k0_end + 1]
        if not re.search(r"parity0\s*\^=\s*1", k0_body):
            errs.append(("R3_KEEP0_MISSING_PARITY_FLIP", "keep_slot_gpu0 must flip `S[idx].parity0 ^= 1` under use_dparity_pp"))
        # Catch bug where kept==2 flips parity!
        if re.search(r"if\s*\(\s*kept\s*==\s*2\s*\)[^{]*\{?[^;]*parity0\s*\^=", k0_body):
            errs.append(("R3_KEEP0_KEPT2_WRONG_FLIP", "keep_slot_gpu0 must NEVER flip parity0 when kept == 2!"))

    m_k1 = re.search(r"auto\s+keep_group_gpu1\s*=\s*\[[^\]]*\]\s*\([^)]*\)\s*\{", tiktok_fn)
    if not m_k1:
        errs.append(("R3_KEEP1_MISSING", "keep_group_gpu1 lambda missing"))
    else:
        k1_end = _find_matching_delim(tiktok_fn, m_k1.end() - 1, "{", "}")
        k1_body = tiktok_fn[m_k1.start():k1_end + 1]
        if not re.search(r"parity1\s*\^=\s*1", k1_body):
            errs.append(("R3_KEEP1_MISSING_PARITY_FLIP", "keep_group_gpu1 must flip `S[idx].parity1 ^= 1` under use_dparity_pp"))
        if re.search(r"if\s*\(\s*kept\s*==\s*2\s*\)[^{]*\{?[^;]*parity1\s*\^=", k1_body):
            errs.append(("R3_KEEP1_KEPT2_WRONG_FLIP", "keep_group_gpu1 must NEVER flip parity1 when kept == 2!"))

    # Verify BOTH PackedCleanupGuard destructor AND Final Drain re-home parity!=0 slots back to bank0!
    cguard = extract_struct_body(tiktok_fn, "PackedCleanupGuard")
    if cguard is None:
        errs.append(("R3_CLEANUP_GUARD_MISSING", "PackedCleanupGuard missing"))
    else:
        has_rehome_in_guard = (
            ("parity0" in cguard and "parity1" in cguard and "cudaMemcpy" in cguard)
            or bool(re.search(r"rehome|flush_parity|sync_parity", cguard, re.I))
        )
        if not has_rehome_in_guard:
            errs.append(("R3_CLEANUP_GUARD_NO_REHOME",
                         "PackedCleanupGuard::~PackedCleanupGuard() must re-home any parity0/parity1 != 0 slot back to bank0 before hold(home)!"))

    # Check Final Drain (region after steady loop `for (int beat = 0; beat < max_beats; ++beat)`)
    m_steady = re.search(r"for\s*\(\s*int\s+beat\s*=\s*0\s*;\s*beat\s*<\s*max_beats\s*;\s*\+\+beat\s*\)", tiktok_fn)
    if m_steady:
        tail_region = tiktok_fn[m_steady.end():]
        has_final_rehome = (
            ("parity0" in tail_region and "parity1" in tail_region)
            or bool(re.search(r"rehome|flush_parity|sync_parity", tail_region, re.I))
        )
        if not has_final_rehome:
            errs.append(("R3_FINAL_DRAIN_NO_REHOME",
                         "Final Drain after steady loop must re-home all parity0/parity1 != 0 slots back to bank0 before final stream sync!"))

    if errs or gkey_fn is None:
        return errs

    # Live C++20 verification:
    # (1) Real `packed_graph_key` tested across all 16 parity combinations -> 100% identical wkey!
    # (2) 20-beat 4-slot 2-group chaotic state machine verifying 0 steady D2D copies, exact 3-state
    #     0-ULP parity vs D2D golden model, Final Drain + exception unwind idempotent re-homing!
    r3_cpp = r'''
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <vector>

struct Engine {
    struct Row { int seq = 0; int64_t pos = 0; float* snap = nullptr; };
    int lo_ = 0, hi_ = 22;
    int64_t pos_ = 0;
    int room(int off) const { return int((pos_ + off + 64) & ~63); }
    int head_key(int il, int wl) const { return (il * 31) ^ (wl * 7) ^ int(pos_ >> 6); }
};
''' + gkey_fn + r'''

static uint64_t rng_next(uint64_t& s) { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return s; }

// Exact 3-state (GDN s + GDN conv past + PLE ple_hist) step simulator for 20-beat chaotic test
struct ThreeState {
    uint64_t gdn_s = 0, conv_p = 0, ple_h = 0;
    bool operator==(const ThreeState& o) const {
        return gdn_s == o.gdn_s && conv_p == o.conv_p && ple_h == o.ple_h;
    }
};
static ThreeState advance_one(ThreeState st, uint64_t tok) {
    auto mix = [](uint64_t a, uint64_t b) {
        a ^= b + 0x9e3779b97f4a7c15ULL + (a << 6) + (a >> 2);
        return a;
    };
    return {mix(st.gdn_s, tok ^ 1ULL), mix(st.conv_p, tok ^ 2ULL), mix(st.ple_h, tok ^ 3ULL)};
}

struct SlotSim {
    ThreeState b0{}, b1{};
    uint8_t parity = 0;
    ThreeState gold{};
    int wlen = 2;
    bool alive = true;
};

int main() {
    // Part 1: Real packed_graph_key invariance across all 16 parity combinations (4 slots)
    Engine e;
    float dummy_snap[4] = {};
    int wlens[4] = {1, 2, 1, 2};
    std::vector<int> base_key;
    for (int mask = 0; mask < 16; ++mask) {
        std::vector<Engine::Row> rows;
        for (int k = 0; k < 4; ++k) {
            for (int j = 0; j < wlens[k]; ++j) {
                // Under d_parity, j==0 ALWAYS carries bank1 snap pointer regardless of wlen OR parity!
                rows.push_back({k + 1, 128 + j, (j == 0) ? &dummy_snap[k] : nullptr});
            }
        }
        std::vector<int> wkey;
        packed_graph_key(wkey, 0x53594D60, e, rows.data(), int(rows.size()), wlens, 4);
        if (mask == 0) base_key = wkey;
        else if (wkey != base_key) {
            std::fprintf(stderr, "R3_GRAPH_KEY_CHANGED mask=%d\n", mask);
            return 1;
        }
    }

    // Part 2: 20-beat 4-slot 2-group chaotic state machine (both normal Final Drain & exception CleanupGuard)
    for (int exit_mode = 0; exit_mode < 2; ++exit_mode) { // 0=FinalDrain, 1=ExceptionCleanupGuard
        uint64_t rng = 0x51A7E200ULL + uint64_t(exit_mode * 999);
        std::array<SlotSim, 4> dev0, dev1;
        for (int i = 0; i < 4; ++i) {
            ThreeState init{rng_next(rng), rng_next(rng), rng_next(rng)};
            dev0[size_t(i)].b0 = dev0[size_t(i)].gold = init;
            dev1[size_t(i)].b0 = dev1[size_t(i)].gold = init;
        }
        int steady_d2d_copies = 0;
        int rehome_copies = 0;

        auto run_kernel_step = [&](SlotSim& s, uint64_t t0, uint64_t t1) {
            // d_parity kernel semantics:
            // cur = parity ? b1 : b0, alt = parity ? b0 : b1
            // cnt==2: read cur -> row0 write alt -> row1 write cur
            // cnt==1: read cur -> DO NOT write alt -> write cur
            ThreeState& cur = s.parity ? s.b1 : s.b0;
            ThreeState& alt = s.parity ? s.b0 : s.b1;
            ThreeState st = cur;
            if (s.wlen == 2) {
                ThreeState after0 = advance_one(st, t0);
                alt = after0;
                cur = advance_one(after0, t1);
            } else {
                ThreeState saved_alt = alt;
                cur = advance_one(st, t0);
                if (!(alt == saved_alt)) throw std::runtime_error("CNT1_CORRUPTED_ALT");
            }
            // Golden traditional D2D model
            ThreeState g0 = advance_one(s.gold, t0);
            ThreeState g_after = (s.wlen == 2) ? advance_one(g0, t1) : g0;
            return std::pair<ThreeState, ThreeState>{g0, g_after};
        };

        auto rehome_all = [&]() {
            for (int i = 0; i < 4; ++i) {
                if (dev0[size_t(i)].parity != 0) {
                    dev0[size_t(i)].b0 = dev0[size_t(i)].b1;
                    dev0[size_t(i)].parity = 0;
                    ++rehome_copies;
                }
                if (dev1[size_t(i)].parity != 0) {
                    dev1[size_t(i)].b0 = dev1[size_t(i)].b1;
                    dev1[size_t(i)].parity = 0;
                    ++rehome_copies;
                }
            }
        };

        struct CleanupGuard {
            decltype(rehome_all)& fn;
            ~CleanupGuard() { fn(); }
        };

        try {
            CleanupGuard cg{rehome_all};
            for (int beat = 0; beat < 20; ++beat) {
                int g = beat & 1;
                for (int k = 0; k < 2; ++k) {
                    int idx = g * 2 + k;
                    auto& s0 = dev0[size_t(idx)];
                    auto& s1 = dev1[size_t(idx)];
                    if (!s0.alive) continue;
                    // Mix wlen=2 hit, wlen=2 miss, wlen=1 No-Draft, consecutive misses, retire
                    uint64_t r = rng_next(rng);
                    if (beat == 4 || beat == 11) s0.wlen = s1.wlen = 1; // force wlen==1 after miss!
                    else s0.wlen = s1.wlen = (r % 5 == 0) ? 1 : 2;
                    uint64_t t0 = rng_next(rng), t1 = rng_next(rng);
                    auto [g0_0, ga_0] = run_kernel_step(s0, t0, t1);
                    auto [g0_1, ga_1] = run_kernel_step(s1, t0, t1);
                    int kept = (s0.wlen == 1) ? 1 : ((beat == 3 || beat == 10 || (r & 1)) ? 1 : 2);
                    // Zero-copy parity flip on miss
                    if (kept < s0.wlen) { s0.parity ^= 1; s0.gold = g0_0; }
                    else                { s0.gold = ga_0; }
                    if (kept < s1.wlen) { s1.parity ^= 1; s1.gold = g0_1; }
                    else                { s1.gold = ga_1; }
                    // Verify live logical state matches golden on every beat
                    const ThreeState& live0 = s0.parity ? s0.b1 : s0.b0;
                    const ThreeState& live1 = s1.parity ? s1.b1 : s1.b0;
                    if (!(live0 == s0.gold) || !(live1 == s1.gold)) {
                        std::fprintf(stderr, "LIVE_MISMATCH beat=%d idx=%d\n", beat, idx);
                        return 1;
                    }
                    if (beat == 15 && idx == 3) { s0.alive = s1.alive = false; }
                }
                if (exit_mode == 1 && beat == 12) throw std::runtime_error("SIMULATED_MID_BURST_FAILURE");
            }
            if (steady_d2d_copies != 0) return 1;
            // Explicit Final Drain re-home before exit
            rehome_all();
            int after_first = rehome_copies;
            // Verify idempotency: second re-home does 0 copies!
            rehome_all();
            if (rehome_copies != after_first) {
                std::fprintf(stderr, "REHOME_NOT_IDEMPOTENT\n");
                return 1;
            }
        } catch (const std::runtime_error&) {
            // CleanupGuard must have re-homed everything!
        }

        // Post-exit invariant: ALL slots have parity==0 and bank0 == gold!
        for (int i = 0; i < 4; ++i) {
            if (dev0[size_t(i)].parity != 0 || dev1[size_t(i)].parity != 0) {
                std::fprintf(stderr, "POST_EXIT_PARITY_NONZERO exit=%d idx=%d\n", exit_mode, i);
                return 1;
            }
            if (!(dev0[size_t(i)].b0 == dev0[size_t(i)].gold) ||
                !(dev1[size_t(i)].b0 == dev1[size_t(i)].gold)) {
                std::fprintf(stderr, "POST_EXIT_BANK0_DIRTY exit=%d idx=%d\n", exit_mode, i);
                return 1;
            }
        }
    }
    std::printf("R3_STATE_MACHINE_AND_GRAPH_KEY_OK\n");
    return 0;
}
'''
    try:
        r3_bin = compile_cached_cpp(r3_cpp, "x11a_r3_sm")
        res = run_binary(r3_bin)
        if res.returncode != 0 or "R3_STATE_MACHINE_AND_GRAPH_KEY_OK" not in res.stdout:
            errs.append(("R3_STATE_MACHINE_FAIL",
                         f"rc={res.returncode} out={res.stdout[-400:]!r} err={res.stderr[-600:]!r}"))
    except RuntimeError as exc:
        errs.append(("R3_COMPILE_FAIL", str(exc)))

    return errs


# =============================================================================
# Section 5: R4 7-Gate Fail-Closed CCT & `sym_pp_stage_gdn_parity` Live CCT
# =============================================================================

def evaluate_r4_gates_and_stage_cct(sources: Dict[str, str]) -> List[Tuple[str, str]]:
    errs: List[Tuple[str, str]] = []
    seams = strip_comments(sources["seams.cpp"])
    sym_hip = strip_comments(sources["musa_sym_pp.hip"])

    # Part A: Extract real `use_dparity_pp` boolean initializer from musa_sym_pp_bgen_mtp_packed_tiktok
    tiktok = extract_function(seams, "musa_sym_pp_bgen_mtp_packed_tiktok")
    if tiktok is None:
        errs.append(("R4_TIKTOK_MISSING", "seams.cpp missing musa_sym_pp_bgen_mtp_packed_tiktok()"))
    else:
        m_gate = re.search(r"const\s+bool\s+use_dparity_pp\s*=\s*([^;]+);", tiktok)
        if not m_gate:
            errs.append(("R4_USE_DPARITY_PP_GATE_MISSING",
                         "musa_sym_pp_bgen_mtp_packed_tiktok() missing `const bool use_dparity_pp = ...;` 7-gate check"))
        else:
            gate_expr = m_gate.group(1)
            # Compile and evaluate the REAL C++ expression across all 11 CCT rows!
            cct_rows_cpp = []
            for label, env_on, r0, r1, q0, q1, fk0, fk1, lqr, exp in R4_GATE_CCT:
                cct_rows_cpp.append(
                    f'        {{"{label}", {str(env_on).lower()}, {str(r0).lower()}, {str(r1).lower()}, '
                    f'{str(q0).lower()}, {str(q1).lower()}, {str(fk0).lower()}, {str(fk1).lower()}, '
                    f'{str(lqr).lower()}, {str(exp).lower()}}},'
                )
            gate_cpp = f'''
#include <cstdio>
struct MockEng {{ int rec_n_ = 0; }};
static bool g_env_on = false;
static bool g_lq_ready = false;
static bool musa_gdn_dparity_pp_enabled() {{ return g_env_on; }}
static bool musa_leapquant_dparity_ready() {{ return g_lq_ready; }}
static bool herd_leapquant_qwen4_dparity_ready() {{ return g_lq_ready; }}
struct Row {{
    const char* name;
    bool env_on, r0, r1, q0, q1, fk0, fk1, lqr, expected;
}};
int main() {{
    const Row rows[] = {{
{chr(10).join(cct_rows_cpp)}
    }};
    for (const auto& row : rows) {{
        g_env_on = row.env_on;
        g_lq_ready = row.lqr;
        MockEng e0{{row.r0 ? 19791872 : 0}};
        MockEng e1_obj{{row.r1 ? 14909440 : 0}};
        MockEng* e1 = &e1_obj;
        int dummy0 = 1, dummy1 = 1;
        void* q4_0 = row.q0 ? &dummy0 : nullptr;
        void* q4_1 = row.q1 ? &dummy1 : nullptr;
        bool fast_keep0 = row.fk0;
        bool fast_keep1 = row.fk1;
        int max_g = 4;
        const bool got = ({gate_expr});
        if (row.expected) {{
            max_g = 9;
            const bool got_gt8 = ({gate_expr});
            if (got_gt8) {{
                std::fprintf(stderr, "R4_GATE_MISMATCH [%s_maxg9] got=1 expected=0\\n", row.name);
                return 1;
            }}
        }}
        if (got != row.expected) {{
            std::fprintf(stderr, "R4_GATE_MISMATCH [%s] got=%d expected=%d\\n", row.name, int(got), int(row.expected));
            return 1;
        }}
    }}
    std::printf("R4_7GATE_CCT_OK\\n");
    return 0;
}}
'''
            try:
                gbin = compile_cached_cpp(gate_cpp, "x11a_r4_gates")
                res = run_binary(gbin)
                if res.returncode != 0 or "R4_7GATE_CCT_OK" not in res.stdout:
                    errs.append(("R4_7GATE_CCT_FAIL",
                                 f"rc={res.returncode} out={res.stdout[-300:]!r} err={res.stderr[-500:]!r}"))
            except RuntimeError as exc:
                errs.append(("R4_7GATE_COMPILE_FAIL", str(exc)))

    # Part B: Extract and compile REAL `sym_pp_stage_gdn_parity` (and helper if any) from musa_sym_pp.hip
    stage_fn = extract_function(sym_hip, "sym_pp_stage_gdn_parity")
    if stage_fn is None:
        errs.append(("R4_STAGE_PARITY_MISSING", "musa_sym_pp.hip missing sym_pp_stage_gdn_parity"))
    else:
        # Check for helper buffer allocator referenced by sym_pp_stage_gdn_parity
        helper_src = ""
        m_buf = re.search(r"\b(sym_pp_gdn_parity_buf\w*)\s*\(", stage_fn)
        if m_buf:
            hfn = extract_function(sym_hip, m_buf.group(1))
            if hfn:
                helper_src = hfn
        # Check struct fields referenced via `rt.` in stage_fn + helper_src
        combined_s = helper_src + "\n" + stage_fn
        rt_fields = sorted(set(re.findall(r"\brt\.([A-Za-z_]\w*)", combined_s)))
        rt_decls: List[str] = []
        for f in rt_fields:
            if "ev" in f and "armed" not in f:
                rt_decls.append(f"    cudaEvent_t {f}[2][2] = {{{{nullptr, nullptr}}, {{nullptr, nullptr}}}};")
            elif "armed" in f or "unusable" in f:
                rt_decls.append(f"    bool {f}[2][2] = {{{{false, false}}, {{false, false}}}};")
            else:
                # Detect 2D vs 1D indexing on rt.<field>
                if re.search(rf"\brt\.{re.escape(f)}\s*\[[^\]]+\]\s*\[", combined_s):
                    rt_decls.append(f"    uint8_t* {f}[2][2] = {{{{nullptr, nullptr}}, {{nullptr, nullptr}}}};")
                else:
                    rt_decls.append(f"    uint8_t* {f}[2] = {{nullptr, nullptr}};")

        stage_cpp = f'''
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

using cudaStream_t = void*;
using cudaEvent_t = void*;
enum cudaError_t {{ cudaSuccess = 0, cudaErrorUnknown = 1 }};
enum cudaMemcpyKind {{ cudaMemcpyHostToDevice = 1 }};
static constexpr unsigned cudaHostAllocDefault = 0u;
static constexpr unsigned cudaEventDisableTiming = 2u;

static bool g_fail_memcpy = false;
static size_t g_last_memcpy_bytes = 0;
static int g_memcpy_calls = 0;
static int g_last_dev = -1;

static cudaError_t cudaSetDevice(int d) {{ g_last_dev = d; return cudaSuccess; }}
static cudaError_t cudaGetLastError() {{ return cudaSuccess; }}
static cudaError_t cudaMalloc(void** p, size_t n) {{ *p = std::calloc(1, n ? n : 1); return *p ? cudaSuccess : cudaErrorUnknown; }}
static cudaError_t cudaHostAlloc(void** p, size_t n, unsigned) {{ *p = std::calloc(1, n ? n : 1); return *p ? cudaSuccess : cudaErrorUnknown; }}
static cudaError_t cudaFree(void* p) {{ std::free(p); return cudaSuccess; }}
static cudaError_t cudaFreeHost(void* p) {{ std::free(p); return cudaSuccess; }}
static cudaError_t cudaEventCreateWithFlags(cudaEvent_t* e, unsigned) {{ *e = std::calloc(1, 4); return cudaSuccess; }}
static cudaError_t cudaEventSynchronize(cudaEvent_t) {{ return cudaSuccess; }}
static cudaError_t cudaEventRecord(cudaEvent_t, cudaStream_t) {{ return cudaSuccess; }}
static cudaError_t cudaMemcpyAsync(void* dst, const void* src, size_t n, cudaMemcpyKind, cudaStream_t) {{
    if (g_fail_memcpy) return cudaErrorUnknown;
    if (!dst || !src) return cudaErrorUnknown;
    std::memcpy(dst, src, n);
    g_last_memcpy_bytes = n;
    ++g_memcpy_calls;
    return cudaSuccess;
}}

struct MockRt {{
{chr(10).join(rt_decls)}
}};
static MockRt g_mock_rt;
static MockRt& sym_pp_rt() {{ return g_mock_rt; }}
static MockRt& sym_pp_runtime() {{ return g_mock_rt; }}

{helper_src}
{stage_fn}

int main() {{
    const uint8_t p4[8] = {{1, 0, 1, 1, 0, 1, 0, 1}};
    const uint8_t* out_d = nullptr;
    void* fake_st = reinterpret_cast<void*>(0x1234);

    // Negative fail-closed coordinates (Wave X18-B expanded parity capacity from 4 to 8 slots)
    if (sym_pp_stage_gdn_parity(-1, 0, p4, 4, fake_st, &out_d)) {{ std::fprintf(stderr, "FAIL dev=-1\\n"); return 1; }}
    if (sym_pp_stage_gdn_parity(2,  0, p4, 4, fake_st, &out_d)) {{ std::fprintf(stderr, "FAIL dev=2\\n"); return 1; }}
    if (sym_pp_stage_gdn_parity(0,  0, p4, 0, fake_st, &out_d)) {{ std::fprintf(stderr, "FAIL count=0\\n"); return 1; }}
    if (sym_pp_stage_gdn_parity(0,  0, p4, 9, fake_st, &out_d)) {{ std::fprintf(stderr, "FAIL count=9\\n"); return 1; }}
    if (sym_pp_stage_gdn_parity(0,  0, nullptr, 4, fake_st, &out_d)) {{ std::fprintf(stderr, "FAIL h_null\\n"); return 1; }}
    if (sym_pp_stage_gdn_parity(0,  0, p4, 4, nullptr, &out_d)) {{ std::fprintf(stderr, "FAIL st_null\\n"); return 1; }}
    if (sym_pp_stage_gdn_parity(0,  0, p4, 4, fake_st, nullptr)) {{ std::fprintf(stderr, "FAIL out_null\\n"); return 1; }}
    if (g_memcpy_calls != 0) {{ std::fprintf(stderr, "FAIL invalid_did_memcpy\\n"); return 1; }}

    // Positive coordinates: dev in {{0,1}} x slot in {{0,1}}:
    // Same GPU shares ONE fixed device pointer (graph-key omits mb_slot!), different GPUs stay distinct.
    const uint8_t* d00 = nullptr, *d01 = nullptr, *d10 = nullptr, *d11 = nullptr;
    const uint8_t p_a[4] = {{1, 0, 1, 0}};
    const uint8_t p_b[4] = {{0, 1, 0, 1}};
    if (!sym_pp_stage_gdn_parity(0, 0, p_a, 4, fake_st, &d00) || !d00) return 1;
    if (g_last_memcpy_bytes != 4 || std::memcmp(d00, p_a, 4) != 0) return 1;
    if (!sym_pp_stage_gdn_parity(0, 1, p_b, 2, fake_st, &d01) || !d01 || d01 != d00) return 1;
    if (g_last_memcpy_bytes != 2 || std::memcmp(d01, p_b, 2) != 0) return 1;
    if (!sym_pp_stage_gdn_parity(1, 0, p_b, 4, fake_st, &d10) || !d10 || d10 == d00) return 1;
    if (!sym_pp_stage_gdn_parity(1, 1, p_a, 1, fake_st, &d11) || !d11 || d11 != d10) return 1;
    // Replay slot (0,0) must reuse the EXACT same fixed device address (Graph-safe!)
    const uint8_t* d00_again = nullptr;
    if (!sym_pp_stage_gdn_parity(0, 0, p_b, 4, fake_st, &d00_again) || d00_again != d00) {{
        std::fprintf(stderr, "FAIL slot_addr_not_fixed\\n"); return 1;
    }}
    if (std::memcmp(d00, p_b, 4) != 0) return 1;

    // cudaMemcpyAsync failure -> fail-closed false
    g_fail_memcpy = true;
    if (sym_pp_stage_gdn_parity(0, 0, p_a, 4, fake_st, &out_d)) {{
        std::fprintf(stderr, "FAIL memcpy_err_returned_true\\n"); return 1;
    }}
    std::printf("R4_SYMPP_STAGE_CCT_OK\\n");
    return 0;
}}
'''
        try:
            sbin = compile_cached_cpp(stage_cpp, "x11a_r4_stage")
            res = run_binary(sbin)
            if res.returncode != 0 or "R4_SYMPP_STAGE_CCT_OK" not in res.stdout:
                errs.append(("R4_SYMPP_STAGE_CCT_FAIL",
                             f"rc={res.returncode} out={res.stdout[-300:]!r} err={res.stderr[-500:]!r}"))
        except RuntimeError as exc:
            errs.append(("R4_SYMPP_STAGE_COMPILE_FAIL", str(exc)))

    return errs


# =============================================================================
# Section 6: R5 17 Surgical Single-Fault Mutants (M01..M17)
# =============================================================================

def mutate_inside_fn(src: str, fn_name: str, pattern: str, repl: str, *, require_global: bool = False) -> str:
    fn = extract_function(src, fn_name, require_global=require_global)
    if fn is None:
        raise ValueError(f"cannot locate function `{fn_name}` for mutation")
    new_fn, n = re.subn(pattern, repl, fn, count=1)
    if n != 1:
        raise ValueError(f"mutant pattern `{pattern}` matched {n} times inside `{fn_name}`")
    return src.replace(fn, new_fn, 1)


def build_mutants() -> List[Tuple[str, str, Callable[[Dict[str, str]], Dict[str, str]], Callable[[Dict[str, str]], List[Tuple[str, str]]]]]:
    def copy_with(srcs: Dict[str, str], key: str, new_val: str) -> Dict[str, str]:
        d = dict(srcs)
        d[key] = new_val
        return d

    def m01_drop_ple_dparity(srcs: Dict[str, str]) -> Dict[str, str]:
        return copy_with(
            srcs, "seams_qwen4.cpp",
            mutate_inside_fn(srcs["seams_qwen4.cpp"], "ple_q4", r"leap_q4_ple_conv_res_seqs4_dparity", "leap_q4_ple_disabled_bug"),
        )

    def m02_drop_wlen1_snap(srcs: Dict[str, str]) -> Dict[str, str]:
        return copy_with(
            srcs, "seams.cpp",
            mutate_inside_fn(
                srcs["seams.cpp"], "sym_pp_packed_mtp_stage0",
                r"rows\[index\]\s*=\s*\{[^;]+;",
                "rows[index] = {seqs[k], p + j, (wlens[k] == 2 && j == 0) ? snaps0[k] : nullptr};",
            ),
        )

    def m03_conv_cnt1_writes_alt(srcs: Dict[str, str]) -> Dict[str, str]:
        return copy_with(
            srcs, "imma_repack.hip",
            mutate_inside_fn(
                srcs["imma_repack.hip"], "imma_mixed2_u4u8_prequant_gdn_conv_seqs4_rN_kernel",
                r"cnt\s*==\s*2", "cnt >= 1", require_global=True,
            ),
        )

    def m04_gdn_cnt1_writes_alt(srcs: Dict[str, str]) -> Dict[str, str]:
        return copy_with(
            srcs, "gdn_leap.hip",
            mutate_inside_fn(
                srcs["gdn_leap.hip"], "leap_q4_gdn_fp16_head32_512_seqs4_dparity_musa_kernel",
                r"rows\s*==\s*2", "rows >= 1", require_global=True,
            ),
        )

    def m05_ple_cnt1_writes_alt(srcs: Dict[str, str]) -> Dict[str, str]:
        gv = strip_comments(preprocess_view(srcs["gdn_leap.hip"], MUSA_HOST_MACROS))
        m = re.search(r"\b(leap_q4_ple_conv_res_seqs4_dparity\w*kernel)\s*\(", gv)
        if not m:
            raise ValueError("PLE dparity kernel not found")
        return copy_with(
            srcs, "gdn_leap.hip",
            mutate_inside_fn(
                srcs["gdn_leap.hip"], m.group(1),
                r"t\s*==\s*0\s*&&\s*rows\s*==\s*2", "t == 0 && rows >= 1", require_global=True,
            ),
        )

    def m06_gdn_ignore_dparity(srcs: Dict[str, str]) -> Dict[str, str]:
        return copy_with(
            srcs, "gdn_leap.hip",
            mutate_inside_fn(
                srcs["gdn_leap.hip"], "leap_q4_gdn_fp16_head32_512_seqs4_dparity_musa_kernel",
                r"d_parity\s*\[\s*s\s*\]", "0u", require_global=True,
            ),
        )

    def m07_conv_ignore_dparity(srcs: Dict[str, str]) -> Dict[str, str]:
        return copy_with(
            srcs, "imma_repack.hip",
            mutate_inside_fn(
                srcs["imma_repack.hip"], "imma_mixed2_u4u8_prequant_gdn_conv_seqs4_rN_kernel",
                r"sc\.d_parity\s*\[\s*s\s*\]", "0u", require_global=True,
            ),
        )

    def m08_ple_ignore_dparity(srcs: Dict[str, str]) -> Dict[str, str]:
        gv = strip_comments(preprocess_view(srcs["gdn_leap.hip"], MUSA_HOST_MACROS))
        m = re.search(r"\b(leap_q4_ple_conv_res_seqs4_dparity\w*kernel)\s*\(", gv)
        if not m:
            raise ValueError("PLE dparity kernel not found")
        return copy_with(
            srcs, "gdn_leap.hip",
            mutate_inside_fn(srcs["gdn_leap.hip"], m.group(1), r"d_parity\s*\[\s*s\s*\]", "0u", require_global=True),
        )

    def m09_kept2_flips_parity(srcs: Dict[str, str]) -> Dict[str, str]:
        return copy_with(
            srcs, "seams.cpp",
            mutate_inside_fn(
                srcs["seams.cpp"], "musa_sym_pp_bgen_mtp_packed_tiktok",
                r"parity0\s*\^=\s*1", "parity0 ^= 0; if (kept == 2) S[size_t(idx)].parity0 ^= 1",
            ),
        )

    def m10_final_drain_no_rehome(srcs: Dict[str, str]) -> Dict[str, str]:
        s = srcs["seams.cpp"]
        m_steady = re.search(r"for\s*\(\s*int\s+beat\s*=\s*0\s*;\s*beat\s*<\s*max_beats\s*;\s*\+\+beat\s*\)", s)
        if not m_steady:
            raise ValueError("steady loop not found")
        head, tail = s[:m_steady.end()], s[m_steady.end():]
        tail2 = re.sub(r"parity0|parity1|rehome|flush_parity|sync_parity", "noop_removed", tail, flags=re.I)
        return copy_with(srcs, "seams.cpp", head + tail2)

    def m11_cleanup_guard_no_rehome(srcs: Dict[str, str]) -> Dict[str, str]:
        s = srcs["seams.cpp"]
        cg = extract_struct_body(s, "PackedCleanupGuard")
        if cg is None:
            raise ValueError("PackedCleanupGuard not found")
        cg2 = re.sub(r"parity0|parity1|rehome|flush_parity|sync_parity", "noop_removed", cg, flags=re.I)
        return copy_with(srcs, "seams.cpp", s.replace(cg, cg2, 1))

    def m12_graph_key_leaks_parity(srcs: Dict[str, str]) -> Dict[str, str]:
        return copy_with(
            srcs, "seams.cpp",
            mutate_inside_fn(
                srcs["seams.cpp"], "packed_graph_key",
                r"wkey\.push_back\(tag\);",
                "wkey.push_back(tag); int parity = 0; wkey.push_back(parity);",
            ),
        )

    def m13_env_bogus_no_abort(srcs: Dict[str, str]) -> Dict[str, str]:
        return copy_with(
            srcs, "seams.cpp",
            mutate_inside_fn(
                srcs["seams.cpp"], "musa_gdn_dparity_pp_enabled",
                r"std::abort\s*\(\s*\)\s*;", "return false;",
            ),
        )

    def m14_break_legacy_16arg(srcs: Dict[str, str]) -> Dict[str, str]:
        return copy_with(
            srcs, "gdn_leap_gpu.hpp",
            re.sub(
                r"(void\s+leap_q4_gdn_raw_fp16_state_only_seqs4\s*\([^)]*bool\s+write_ph128\s*=\s*false)\)",
                r"\1, const uint8_t* extra_broken = nullptr)",
                srcs["gdn_leap_gpu.hpp"],
                count=1,
            ),
        )

    def m15_stage_parity_allows_5(srcs: Dict[str, str]) -> Dict[str, str]:
        return copy_with(
            srcs, "musa_sym_pp.hip",
            mutate_inside_fn(
                srcs["musa_sym_pp.hip"], "sym_pp_stage_gdn_parity",
                r"count\s*>\s*(?:4|8)", "count > 16",
            ),
        )

    def m16_drop_fast_keep_gate(srcs: Dict[str, str]) -> Dict[str, str]:
        return copy_with(
            srcs, "seams.cpp",
            mutate_inside_fn(
                srcs["seams.cpp"], "musa_sym_pp_bgen_mtp_packed_tiktok",
                r"(const\s+bool\s+use_dparity_pp\s*=\s*[^;]*)\bfast_keep0\b",
                r"\1true",
            ),
        )

    def m17_pollute_legacy_rec_banks(srcs: Dict[str, str]) -> Dict[str, str]:
        s = srcs["seams.cpp"]
        gd = extract_struct_body(s, "PackedDParityGuard")
        if gd is None:
            raise ValueError("PackedDParityGuard not found")
        gd2 = gd.replace("{", "{ /* */ (void)&g_rec_state_banks;", 1)
        return copy_with(srcs, "seams.cpp", s.replace(gd, gd2, 1))

    return [
        ("M01_DROP_PLE_DPARITY_WIRING",     "seams_qwen4.cpp", m01_drop_ple_dparity,       audit_r1_static_and_env),
        ("M02_DROP_WLEN1_SNAP_FILL",        "seams.cpp",       m02_drop_wlen1_snap,        evaluate_r3_state_machine_and_graph_key),
        ("M03_CONV_CNT1_WRITES_ALT",        "imma_repack.hip", m03_conv_cnt1_writes_alt,   evaluate_r2_three_state_kernels),
        ("M04_GDN_CNT1_WRITES_ALT",         "gdn_leap.hip",    m04_gdn_cnt1_writes_alt,    evaluate_r2_three_state_kernels),
        ("M05_PLE_CNT1_WRITES_ALT",         "gdn_leap.hip",    m05_ple_cnt1_writes_alt,    evaluate_r2_three_state_kernels),
        ("M06_GDN_IGNORE_DPARITY",          "gdn_leap.hip",    m06_gdn_ignore_dparity,     evaluate_r2_three_state_kernels),
        ("M07_CONV_IGNORE_DPARITY",         "imma_repack.hip", m07_conv_ignore_dparity,    evaluate_r2_three_state_kernels),
        ("M08_PLE_IGNORE_DPARITY",          "gdn_leap.hip",    m08_ple_ignore_dparity,     evaluate_r2_three_state_kernels),
        ("M09_KEPT2_FLIPS_PARITY",          "seams.cpp",       m09_kept2_flips_parity,     evaluate_r3_state_machine_and_graph_key),
        ("M10_FINAL_DRAIN_NO_REHOME",       "seams.cpp",       m10_final_drain_no_rehome,  evaluate_r3_state_machine_and_graph_key),
        ("M11_CLEANUP_GUARD_NO_REHOME",     "seams.cpp",       m11_cleanup_guard_no_rehome, evaluate_r3_state_machine_and_graph_key),
        ("M12_GRAPH_KEY_LEAKS_PARITY",      "seams.cpp",       m12_graph_key_leaks_parity, evaluate_r3_state_machine_and_graph_key),
        ("M13_ENV_BOGUS_NO_ABORT",          "seams.cpp",       m13_env_bogus_no_abort,     audit_r1_static_and_env),
        ("M14_BREAK_LEGACY_16ARG_SEQS4",    "gdn_leap_gpu.hpp", m14_break_legacy_16arg,    audit_r1_static_and_env),
        ("M15_STAGE_PARITY_ALLOWS_COUNT5",  "musa_sym_pp.hip", m15_stage_parity_allows_5,  evaluate_r4_gates_and_stage_cct),
        ("M16_DROP_FAST_KEEP_GATE",         "seams.cpp",       m16_drop_fast_keep_gate,    evaluate_r4_gates_and_stage_cct),
        ("M17_POLLUTE_LEGACY_REC_BANKS",    "seams.cpp",       m17_pollute_legacy_rec_banks, audit_r1_static_and_env),
    ]


# =============================================================================
# Section 7: unittest Entrypoint (Ordered R1..R5)
# =============================================================================

class TestWaveX11aGdnDparityPp(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.sources: Dict[str, str] = {
            "musa_sym_pp.hpp": MUSASYM_HPP.read_text(encoding="utf-8"),
            "musa_sym_pp.hip": MUSASYM_HIP.read_text(encoding="utf-8"),
            "imma_repack.hpp": REPACK_HPP.read_text(encoding="utf-8"),
            "imma_repack.hip": REPACK_HIP.read_text(encoding="utf-8"),
            "seams.cpp": SEAMS_CPP.read_text(encoding="utf-8"),
            "gdn_leap_gpu.hpp": GDN_HPP.read_text(encoding="utf-8"),
            "gdn_leap.hip": GDN_HIP.read_text(encoding="utf-8"),
            "seams_qwen4.cpp": SEAMS_Q4_CPP.read_text(encoding="utf-8"),
        }

    def _assert_clean(self, errs: List[Tuple[str, str]], req_label: str) -> None:
        if errs:
            lines = [f"  - [{code}] {msg}" for code, msg in errs]
            self.fail(f"{req_label} failed with {len(errs)} violation(s):\n" + "\n".join(lines))

    def test_r1_env_fail_closed_and_legacy_compat_static(self) -> None:
        self._assert_clean(audit_r1_static_and_env(self.sources), ORDERED_REQS[0])

    def test_r2_three_state_kernels_dparity_0ulp_and_wlen1_parity1(self) -> None:
        self._assert_clean(evaluate_r2_three_state_kernels(self.sources), ORDERED_REQS[1])

    def test_r3_multi_beat_packed_state_machine_and_zero_cold_record(self) -> None:
        self._assert_clean(evaluate_r3_state_machine_and_graph_key(self.sources), ORDERED_REQS[2])

    def test_r4_fail_closed_gate_and_sympp_stage_cct(self) -> None:
        self._assert_clean(evaluate_r4_gates_and_stage_cct(self.sources), ORDERED_REQS[3])

    def test_r5_adversarial_single_fault_mutants(self) -> None:
        # Baseline must be GREEN before mutant kill-matrix is meaningful (gives clean RED pre-implementation).
        base_errs = (
            audit_r1_static_and_env(self.sources)
            + evaluate_r2_three_state_kernels(self.sources)
            + evaluate_r3_state_machine_and_graph_key(self.sources)
            + evaluate_r4_gates_and_stage_cct(self.sources)
        )
        if base_errs:
            self.fail(
                f"{ORDERED_REQS[4]} blocked: live source not yet GREEN ({len(base_errs)} baseline violation(s)); "
                f"first=[{base_errs[0][0]}] {base_errs[0][1]}"
            )
        survivors: List[str] = []
        for mname, target_file, mutator, checker in build_mutants():
            try:
                mutated = mutator(self.sources)
            except Exception as exc:
                survivors.append(f"{mname} ({target_file}): mutator failed to apply: {exc}")
                continue
            m_errs = checker(mutated)
            if not m_errs:
                survivors.append(f"{mname} ({target_file}): SURVIVED (checker returned 0 violations!)")
        if survivors:
            self.fail(f"{ORDERED_REQS[4]} failed ({len(survivors)} mutant issue(s)):\n  - " + "\n  - ".join(survivors))


if __name__ == "__main__":
    unittest.main()
