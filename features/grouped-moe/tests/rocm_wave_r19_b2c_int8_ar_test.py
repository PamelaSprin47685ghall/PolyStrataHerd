#!/usr/bin/env python3
"""
Wave R19-B2c Independent Adversarial QA Suite (Constrained Combinatorial Testing +
Algorithm G Coordinates + Live g++ 12-Coord Fail-Closed Env Probe +
Live Dual-Rank 256T C++20 ASan/UBSan Symmetry & Outlier-Isolation Oracle +
Live hipcc gfx1030 ISA Hard Gates + 16-Mutant Static/Runtime/ISA Kill Matrix).

Target: Wave32 Group-Quantized INT8 AllReduce (`HERD_ROCM_SYM_TP2_AR_FMT=fp16|i8g64|i8g256`)
in `features/grouped-moe/src/musa_sym_tp2.{hpp,hip}`.

Ordered Requirements (N = 5, preserving precedence & dependency order):
  1. R1_ENV_FAILCLOSED_AND_4MODE_ISOLATION
     - 4-mode preprocessing ({HIP_DEVICE, HIP_CXX_HOST, MUSA_DEVICE, MUSA_CXX_HOST}) of
       musa_sym_tp2.{hpp,hip}: zero unbalanced directives, strict MUSA zero-leakage of
       HERD_ROCM_SYM_TP2_AR_FMT, SymTp2ArFmt, sym_tp2_rocm_ar_fmt, sym_tp2_ld_vol_u2, and
       all INT8 AR kernels/helpers.
     - Live g++ -std=c++20 subprocess probing the real extracted parser across 12 Algorithm G
       coordinates:
         unset / "" / "fp16" -> kFp16 (0, default FP16 zero-regression),
         "i8g64" -> kI8G64 (1), "i8g256" -> kI8G256 (2),
         "1", "0", "int8", "i8g128", "FP16", "i8g64 ", " i8g256" -> SIGABRT + stderr naming
         HERD_ROCM_SYM_TP2_AR_FMT.
  2. R2_ZERO_BARRIER_WAVE32_I8_WIRE_AND_COHERENT_CONTRACT
     - All 4 hot-path AR launchers dispatch kFp16 / kI8G64 / kI8G256 cleanly (preserving
       legacy FP16 kernel names):
         (a) sym_tp2_allreduce_gr_prep_f32 (Link A: Attn-AR + GR-Prep)
         (b) sym_tp2_moe_combine_ar_gr_prep (Link B: MoE-Combine-AR + GR-Prep)
         (c) sym_tp2_allreduce_f32_inplace (Plain per-row Attn-AR)
         (d) sym_tp2_moe_combine_allreduce_gr_write (Plain per-row L39 MoE-Combine-AR)
     - RDNA2 coherent load primitive (`sym_tp2_ld_vol_u2` or address_space(1) volatile u2 load)
       and coherent scale loads (zero plain non-volatile peer reads).
     - Zero extra __syncthreads() in Wave32 INT8 pack/unpack helpers (pure Wave32 shuffle);
       __threadfence_system() + __syncthreads() strictly precede sym_tp2_store_flag_rel.
  3. R3_LIVE_CPP20_256T_DUAL_RANK_SYMMETRY_AND_ACCURACY
     - Live C++20 dual-rank concurrent 256T execution under ASan+UBSan of the real extracted
       HIP_DEVICE INT8 AR kernels across Algorithm G coordinates:
         kernel in {link_a_gr_prep, link_b_gr_prep, plain_ar, plain_moe_combine} x
         fmt in {i8g64, i8g256} x rows in {1, 4, 16} x
         witness in {normal_mixed, cross_group_100x_outlier, all_zero_row_and_group,
                     asymmetric_sign_skew, eid_neg1_nan_poison} x replay_round in {1, 2}.
     - Hard behavioral oracles:
         * Exact 0-ULP Rank 0 == Rank 1 output symmetry on unequal inputs (kills asymmetric
           `local_fp32 + peer_deq` shortcuts!).
         * Relative RMSE <= 0.006 (i8g64) / <= 0.008 (i8g256) against exact FP32 sum.
         * Cross-group outlier isolation: 100x outlier in group 0 MUST NOT inflate error in
           group 1 (kills per-row scale collapse!).
         * Zero-group / zero-row exact 0.0f with 0 NaN/Inf, plus eid<0 NaN immunity.
         * Multi-row stride non-overlap + 2-round monotonic local_seq / local_done_cnt reset.
  4. R4_LIVE_GFX1030_ISA_HARD_GATES
     - Live /opt/rocm/bin/hipcc -O3 -std=c++20 --offload-arch=gfx1030 -S --cuda-device-only
       on musa_sym_tp2.hip: all INT8 AR kernel instantiations satisfy
         flat_all == 0, global_load_dwordx2_glc >= 1, vgpr_spill == 0, sgpr_spill == 0,
         priv == 0, lds <= 2560, vgpr <= 88 (<= 64 for non-MoE kernels),
         v_rcp_f32 <= v_div_fixup_f32, while baseline FP16 kernels remain intact.
  5. R5_ADVERSARIAL_16_MUTANT_KILL_MATRIX
     - 0 FP on clean self-contained golden fixture (static + live env + live 256T dual-rank +
       live gfx1030 ISA) AND 16/16 single-fault mutants killed (8 static/env + 7 live 256T
       runtime + 1 live hipcc ISA flat-load).

Runnable command:
  PYTHONDONTWRITEBYTECODE=1 python3 -B \
    /home/kunweiz/PolyStrataHerd-rocm/features/grouped-moe/tests/rocm_wave_r19_b2c_int8_ar_test.py -v
"""

from __future__ import annotations

import os
import re
import shutil
import signal
import subprocess
import tempfile
import unittest
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[3]
GM_SRC = REPO_ROOT / "features" / "grouped-moe" / "src"
GM_INC = REPO_ROOT / "features" / "grouped-moe" / "include"
UPSTREAM_INC = REPO_ROOT / "third_party" / "upstream" / "engine" / "include"
HIP_COMPAT_INC = UPSTREAM_INC / "strata" / "hip_compat"

SRC_SYM_TP2_HPP = GM_SRC / "musa_sym_tp2.hpp"
SRC_SYM_TP2_HIP = GM_SRC / "musa_sym_tp2.hip"

ORDERED_REQS: Tuple[str, ...] = (
    "R1_ENV_FAILCLOSED_AND_4MODE_ISOLATION",
    "R2_ZERO_BARRIER_WAVE32_I8_WIRE_AND_COHERENT_CONTRACT",
    "R3_LIVE_CPP20_256T_DUAL_RANK_SYMMETRY_AND_ACCURACY",
    "R4_LIVE_GFX1030_ISA_HARD_GATES",
    "R5_ADVERSARIAL_16_MUTANT_KILL_MATRIX",
)

# Compact CCT subset table (meaningful subsets of 2^N, error-prone interactions first)
CCT_SPEC_TABLE: Tuple[Tuple[str, Tuple[str, ...], str], ...] = (
    (
        "CCT_01_R1_4MODE_AND_12COORD_ENV",
        ("R1_ENV_FAILCLOSED_AND_4MODE_ISOLATION",),
        "4-mode preprocess + MUSA zero-leak + live 12-coord g++ fail-closed env probe",
    ),
    (
        "CCT_02_R1R2_WIRE_FENCE_AND_4KERNEL_COVERAGE",
        (
            "R1_ENV_FAILCLOSED_AND_4MODE_ISOLATION",
            "R2_ZERO_BARRIER_WAVE32_I8_WIRE_AND_COHERENT_CONTRACT",
        ),
        "All 4 hot-path AR launchers + address_space(1) u2 coherent loads + 0-extra-barrier & fence ordering",
    ),
    (
        "CCT_03_R1R2R3_LIVE_256T_DUAL_RANK_SYMMETRY_OUTLIER",
        (
            "R1_ENV_FAILCLOSED_AND_4MODE_ISOLATION",
            "R2_ZERO_BARRIER_WAVE32_I8_WIRE_AND_COHERENT_CONTRACT",
            "R3_LIVE_CPP20_256T_DUAL_RANK_SYMMETRY_AND_ACCURACY",
        ),
        "Live dual-rank 256T ASan+UBSan execution: 0-ULP symmetry, RMSE, 100x outlier isolation, zero-group, NaN-poison, 2-round ping-pong",
    ),
    (
        "CCT_04_R1R2R4_LIVE_GFX1030_ISA_GATES",
        (
            "R1_ENV_FAILCLOSED_AND_4MODE_ISOLATION",
            "R2_ZERO_BARRIER_WAVE32_I8_WIRE_AND_COHERENT_CONTRACT",
            "R4_LIVE_GFX1030_ISA_HARD_GATES",
        ),
        "Live hipcc gfx1030 ISA: flat==0, global_load_dwordx2 glc>=1, sp=0, priv=0, lds<=2560, vgpr gates",
    ),
    (
        "CCT_05_ALL_GOLDEN_AND_16_MUTANT_MATRIX",
        ORDERED_REQS,
        "0 FP on clean golden fixture + 16/16 static/env/256T-runtime/gfx1030-ISA mutant kills",
    ),
)

BUILD_MODES: Dict[str, Dict[str, int]] = {
    "HIP_DEVICE": {
        "STRATA_USE_HIP": 1,
        "__HIP_PLATFORM_AMD__": 1,
        "__HIP_DEVICE_COMPILE__": 1,
        "__AMDGCN__": 1,
        "HERD_IMMA_REPACK_ENGINE": 1,
    },
    "HIP_CXX_HOST": {
        "STRATA_USE_HIP": 1,
        "__HIP_PLATFORM_AMD__": 1,
        "HERD_IMMA_REPACK_ENGINE": 1,
    },
    "MUSA_DEVICE": {
        "__MUSA_BUILD__": 1,
        "__MUSA_ARCH__": 210,
        "HERD_IMMA_REPACK_ENGINE": 1,
    },
    "MUSA_CXX_HOST": {
        "__MUSA_BUILD__": 1,
        "HERD_IMMA_REPACK_ENGINE": 1,
    },
}

# Algorithm G 12-coordinate table for HERD_ROCM_SYM_TP2_AR_FMT
# (env_value_or_None, expected_int_or_None_for_SIGABRT)
ENV_COORDS: Tuple[Tuple[Optional[str], Optional[int]], ...] = (
    (None, 0),
    ("", 0),
    ("fp16", 0),
    ("i8g64", 1),
    ("i8g256", 2),
    ("1", None),
    ("0", None),
    ("int8", None),
    ("i8g128", None),
    ("FP16", None),
    ("i8g64 ", None),
    (" i8g256", None),
)


@dataclass(frozen=True)
class Finding:
    rule_id: str
    detail: str


# ============================================================================
# Deterministic C/C++ Preprocessor & Source Extraction Utilities
# ============================================================================
def strip_comments_preserve_lines(src: str) -> str:
    out: List[str] = []
    i, n = 0, len(src)
    in_str: Optional[str] = None
    while i < n:
        ch = src[i]
        if in_str is not None:
            out.append(ch)
            if ch == "\\" and i + 1 < n:
                out.append(src[i + 1])
                i += 2
                continue
            if ch == in_str:
                in_str = None
            i += 1
            continue
        if ch in ('"', "'"):
            in_str = ch
            out.append(ch)
            i += 1
            continue
        if ch == "/" and i + 1 < n and src[i + 1] == "/":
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


def _eval_pp_expr(expr: str, defs: Dict[str, int]) -> bool:
    e = expr.strip()

    def repl_def(m: re.Match) -> str:
        name = m.group(1) or m.group(2)
        return "1" if name in defs else "0"

    e = re.sub(r"\bdefined\s*\(\s*(\w+)\s*\)|\bdefined\s+(\w+)", repl_def, e)
    e = re.sub(r"\b([A-Za-z_]\w*)\b", lambda m: str(defs.get(m.group(1), 0)), e)
    e = e.replace("&&", " and ").replace("||", " or ")
    e = re.sub(r"!(?!=)", " not ", e)
    try:
        return bool(eval(e, {"__builtins__": {}}, {}))
    except Exception:
        return False


def preprocess_source(src: str, defs: Dict[str, int]) -> Tuple[str, List[str]]:
    clean = strip_comments_preserve_lines(src)
    lines = clean.splitlines()
    out: List[str] = []
    errors: List[str] = []
    stack: List[Tuple[bool, bool, bool]] = []
    i = 0
    while i < len(lines):
        raw_ln = lines[i]
        joined = raw_ln
        extra_blanks = 0
        while joined.rstrip().endswith("\\") and i + 1 < len(lines):
            joined = joined.rstrip()[:-1] + " " + lines[i + 1].lstrip()
            i += 1
            extra_blanks += 1
        s = joined.lstrip()
        if s.startswith("#"):
            m = re.match(r"#\s*(ifdef|ifndef|if|elif|else|endif)\b(.*)$", s)
            if m:
                kw, rest = m.group(1), m.group(2).strip()
                parent_act = all(st[1] for st in stack)
                if kw == "ifdef":
                    cond = rest.split()[0] in defs if rest else False
                    act = parent_act and cond
                    stack.append((parent_act, act, act))
                elif kw == "ifndef":
                    cond = (rest.split()[0] not in defs) if rest else False
                    act = parent_act and cond
                    stack.append((parent_act, act, act))
                elif kw == "if":
                    cond = _eval_pp_expr(rest, defs)
                    act = parent_act and cond
                    stack.append((parent_act, act, act))
                elif kw == "elif":
                    if not stack:
                        errors.append(f"unmatched #elif at line {i + 1}")
                    else:
                        p_act, _, taken = stack.pop()
                        cond = (not taken) and _eval_pp_expr(rest, defs)
                        act = p_act and cond
                        stack.append((p_act, act, taken or act))
                elif kw == "else":
                    if not stack:
                        errors.append(f"unmatched #else at line {i + 1}")
                    else:
                        p_act, _, taken = stack.pop()
                        act = p_act and (not taken)
                        stack.append((p_act, act, True))
                elif kw == "endif":
                    if not stack:
                        errors.append(f"unmatched #endif at line {i + 1}")
                    else:
                        stack.pop()
                out.append("")
                for _ in range(extra_blanks):
                    out.append("")
                i += 1
                continue
        if all(st[1] for st in stack):
            out.append(joined)
        else:
            out.append("")
        for _ in range(extra_blanks):
            out.append("")
        i += 1
    if stack:
        errors.append(f"unclosed #if/#ifdef stack depth={len(stack)}")
    return "\n".join(out), errors


def find_matching_brace(src: str, open_idx: int) -> int:
    depth = 0
    in_str: Optional[str] = None
    i, n = open_idx, len(src)
    while i < n:
        ch = src[i]
        if in_str is not None:
            if ch == "\\" and i + 1 < n:
                i += 2
                continue
            if ch == in_str:
                in_str = None
            i += 1
            continue
        if ch in ('"', "'"):
            in_str = ch
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return i
        i += 1
    return -1


def extract_function_def(src: str, fn_name: str, include_template: bool = True) -> Optional[str]:
    pat = re.compile(rf"(?<!\w){re.escape(fn_name)}\s*\(")
    for m in pat.finditer(src):
        before = src[max(0, m.start() - 40) : m.start()].rstrip()
        if before.endswith((".", "->", "return", "=", "(", ",", "!", "&&", "||", "?", ":")):
            continue
        depth = 0
        idx = m.end() - 1
        while idx < len(src):
            if src[idx] == "(":
                depth += 1
            elif src[idx] == ")":
                depth -= 1
                if depth == 0:
                    break
            idx += 1
        if depth != 0:
            continue
        j = idx + 1
        while j < len(src) and src[j] in " \t\r\n":
            j += 1
        if src[j : j + 8] == "noexcept":
            j += 8
            while j < len(src) and src[j] in " \t\r\n":
                j += 1
        if j >= len(src) or src[j] != "{":
            continue
        close_idx = find_matching_brace(src, j)
        if close_idx < 0:
            continue
        # Walk backwards to line start of signature/template/attributes
        start = src.rfind("\n", 0, m.start()) + 1
        while start > 0:
            prev_end = start - 1
            prev_start = src.rfind("\n", 0, prev_end) + 1
            prev_ln = src[prev_start:prev_end].strip()
            if not prev_ln:
                break
            if any(
                prev_ln.startswith(tok)
                for tok in (
                    "template",
                    "__global__",
                    "__device__",
                    "__forceinline__",
                    "__launch_bounds__",
                    "static ",
                    "inline ",
                    "bool ",
                    "void ",
                    "int ",
                    "uint",
                    "float",
                    "SymTp2ArFmt",
                )
            ) or (include_template and prev_ln.startswith("template")):
                start = prev_start
            else:
                break
        return src[start : close_idx + 1]
    return None


def extract_enum_def(src: str, enum_name: str) -> Optional[str]:
    m = re.search(rf"enum\s+(?:class\s+)?{re.escape(enum_name)}\b[^{{]*\{{", src)
    if not m:
        return None
    open_idx = src.find("{", m.start())
    close_idx = find_matching_brace(src, open_idx)
    if close_idx < 0:
        return None
    semi = src.find(";", close_idx)
    if semi < 0:
        return None
    return src[m.start() : semi + 1]


def extract_all_kernel_defs(src: str) -> Dict[str, str]:
    """Return {kernel_name: full_definition} for every __global__ kernel in preprocessed src."""
    out: Dict[str, str] = {}
    for m in re.finditer(r"__global__\s+void\b", src):
        # Scan forward to identifier right before '(' (skipping __launch_bounds__(...))
        pos = m.end()
        while pos < len(src):
            ws = re.match(r"\s+", src[pos:])
            if ws:
                pos += ws.end()
                continue
            lb = re.match(r"__launch_bounds__\s*\(", src[pos:])
            if lb:
                p = pos + lb.end() - 1
                d = 0
                while p < len(src):
                    if src[p] == "(":
                        d += 1
                    elif src[p] == ")":
                        d -= 1
                        if d == 0:
                            p += 1
                            break
                    p += 1
                pos = p
                continue
            nm = re.match(r"([A-Za-z_]\w*)\s*\(", src[pos:])
            if nm:
                kname = nm.group(1)
                kdef = extract_function_def(src[max(0, m.start() - 160) :], kname)
                if kdef:
                    out[kname] = kdef
            break
    return out


# ============================================================================
# R1: 4-Mode Isolation + Live 12-Coord Fail-Closed Env Probe
# ============================================================================
FORBIDDEN_MUSA_TOKENS: Tuple[str, ...] = (
    "HERD_ROCM_SYM_TP2_AR_FMT",
    "SymTp2ArFmt",
    "sym_tp2_parse_rocm_ar_fmt_env",
    "sym_tp2_rocm_ar_fmt",
    "sym_tp2_ld_vol_u2",
    "i8g64",
    "i8g256",
)


def audit_r1_4mode_and_isolation(hpp_src: str, hip_src: str) -> Tuple[List[Finding], Dict[str, Tuple[str, str]]]:
    findings: List[Finding] = []
    views: Dict[str, Tuple[str, str]] = {}
    for mode, defs in BUILD_MODES.items():
        hpp_pp, e1 = preprocess_source(hpp_src, defs)
        hip_pp, e2 = preprocess_source(hip_src, defs)
        for err in e1:
            findings.append(Finding("R1_PP_UNBALANCED_HPP", f"{mode}: {err}"))
        for err in e2:
            findings.append(Finding("R1_PP_UNBALANCED_HIP", f"{mode}: {err}"))
        views[mode] = (hpp_pp, hip_pp)

    for mode in ("MUSA_DEVICE", "MUSA_CXX_HOST"):
        hpp_pp, hip_pp = views[mode]
        for tok in FORBIDDEN_MUSA_TOKENS:
            if tok in hpp_pp:
                findings.append(Finding("R1_MUSA_LEAK_HPP", f"{mode} musa_sym_tp2.hpp leaks '{tok}'"))
            if tok in hip_pp:
                findings.append(Finding("R1_MUSA_LEAK_HIP", f"{mode} musa_sym_tp2.hip leaks '{tok}'"))

    hpp_hip = views["HIP_CXX_HOST"][0]
    hip_host = views["HIP_CXX_HOST"][1]
    if not extract_enum_def(hpp_hip, "SymTp2ArFmt"):
        findings.append(Finding("R1_ENUM_MISSING_HPP", "SymTp2ArFmt enum missing in HIP musa_sym_tp2.hpp"))
    if "HERD_ROCM_SYM_TP2_AR_FMT" not in hip_host:
        findings.append(Finding("R1_ENV_VAR_MISSING", "HERD_ROCM_SYM_TP2_AR_FMT missing in HIP musa_sym_tp2.hip"))
    return findings, views


def _find_env_parser_name(hip_host: str) -> Optional[str]:
    for cand in (
        "sym_tp2_parse_rocm_ar_fmt_env_value",
        "sym_tp2_parse_rocm_ar_fmt_env",
    ):
        if extract_function_def(hip_host, cand):
            return cand
    return None


def run_r1_live_env_probes(hpp_hip: str, hip_host: str) -> List[Finding]:
    enum_def = extract_enum_def(hpp_hip, "SymTp2ArFmt")
    if not enum_def:
        return [Finding("R1_ENV_EXTRACT_FAIL", "SymTp2ArFmt enum missing in HIP musa_sym_tp2.hpp")]
    parser_name = _find_env_parser_name(hip_host)
    if not parser_name:
        return [Finding("R1_ENV_EXTRACT_FAIL", "sym_tp2_parse_rocm_ar_fmt_env[_value] missing in musa_sym_tp2.hip")]
    parser_def = extract_function_def(hip_host, parser_name)
    getter_def = extract_function_def(hip_host, "sym_tp2_rocm_ar_fmt")
    if not parser_def or not getter_def:
        return [Finding("R1_ENV_EXTRACT_FAIL", "failed to extract parser or sym_tp2_rocm_ar_fmt definition")]

    cpp = f"""
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace herd::grouped_moe {{
{enum_def}
{parser_def}
{getter_def}
}} // namespace herd::grouped_moe

int main(int argc, char** argv) {{
    const int mode = (argc > 1) ? std::atoi(argv[1]) : 0;
    if (mode == 0) {{
        // Probe direct parser + cached getter from environment
        const auto v = herd::grouped_moe::sym_tp2_rocm_ar_fmt();
        std::printf("FMT=%d\\n", static_cast<int>(v));
        return 0;
    }}
    // Also verify enum numeric values match contract: kFp16==0, kI8G64==1, kI8G256==2
    static_assert(static_cast<int>(herd::grouped_moe::SymTp2ArFmt::kFp16) == 0);
    static_assert(static_cast<int>(herd::grouped_moe::SymTp2ArFmt::kI8G64) == 1);
    static_assert(static_cast<int>(herd::grouped_moe::SymTp2ArFmt::kI8G256) == 2);
    std::printf("ENUM_OK\\n");
    return 0;
}}
"""
    findings: List[Finding] = []
    with tempfile.TemporaryDirectory(prefix="r19_b2c_env_") as td:
        src_p = Path(td) / "env_probe.cpp"
        bin_p = Path(td) / "env_probe"
        src_p.write_text(cpp)
        cp = subprocess.run(
            ["g++", "-std=c++20", "-O2", "-Wall", "-Wextra", str(src_p), "-o", str(bin_p)],
            capture_output=True,
            text=True,
            timeout=30,
        )
        if cp.returncode != 0:
            return [Finding("R1_ENV_COMPILE_FAIL", f"g++ failed:\n{cp.stderr[:1500]}")]

        ep = subprocess.run([str(bin_p), "1"], capture_output=True, text=True, timeout=10)
        if ep.returncode != 0 or "ENUM_OK" not in ep.stdout:
            findings.append(Finding("R1_ENUM_VALUE_MISMATCH", f"rc={ep.returncode} out={ep.stdout} err={ep.stderr}"))

        for val, expected in ENV_COORDS:
            env = os.environ.copy()
            env.pop("HERD_ROCM_SYM_TP2_AR_FMT", None)
            if val is not None:
                env["HERD_ROCM_SYM_TP2_AR_FMT"] = val
            rp = subprocess.run([str(bin_p), "0"], env=env, capture_output=True, text=True, timeout=10)
            label = "<unset>" if val is None else repr(val)
            if expected is not None:
                if rp.returncode != 0 or f"FMT={expected}" not in rp.stdout:
                    findings.append(
                        Finding(
                            "R1_ENV_VALID_MISMATCH",
                            f"HERD_ROCM_SYM_TP2_AR_FMT={label} expected FMT={expected}, got rc={rp.returncode} out={rp.stdout!r} err={rp.stderr!r}",
                        )
                    )
            else:
                aborted = (rp.returncode == -signal.SIGABRT) or (rp.returncode == 128 + signal.SIGABRT)
                if not aborted or "HERD_ROCM_SYM_TP2_AR_FMT" not in rp.stderr:
                    findings.append(
                        Finding(
                            "R1_ENV_INVALID_NO_ABORT",
                            f"HERD_ROCM_SYM_TP2_AR_FMT={label} expected SIGABRT+stderr naming var, got rc={rp.returncode} out={rp.stdout!r} err={rp.stderr!r}",
                        )
                    )
    return findings


# ============================================================================
# R2: 4-Kernel Coverage, Coherent Load Primitives, Zero-Extra-Barrier & Fence
# ============================================================================
FOUR_HOT_LAUNCHERS: Tuple[Tuple[str, str], ...] = (
    ("sym_tp2_allreduce_gr_prep_f32", "LINK_A_GR_PREP"),
    ("sym_tp2_moe_combine_ar_gr_prep", "LINK_B_GR_PREP"),
    ("sym_tp2_allreduce_f32_inplace", "PLAIN_ATTN_AR"),
    ("sym_tp2_moe_combine_allreduce_gr_write", "PLAIN_MOE_COMBINE"),
)

LEGACY_FP16_KERNELS: Tuple[str, ...] = (
    "sym_tp2_allreduce_perrow_fp16_gr_prep_kernel",
    "sym_tp2_moe_combine_ar_gr_write_perrow_fp16_gr_prep_kernel",
    "sym_tp2_allreduce_perrow_fp16_kernel",
    "sym_tp2_moe_combine_ar_gr_write_perrow_fp16_kernel",
)


def _discover_i8_kernel_calls(launcher_body: str) -> List[Tuple[str, str]]:
    """Find kernel launch calls (name, template_args) related to INT8 AR inside a launcher."""
    found: List[Tuple[str, str]] = []
    # Match kernel_name<tmpl><<<...>>> or kernel_name<<<...>>>
    for m in re.finditer(r"(\bsym_tp2_\w+)\s*(?:<([^>]+)>)?\s*<<<", launcher_body):
        kname = m.group(1)
        targs = (m.group(2) or "").strip()
        low_k = kname.lower()
        low_t = targs.lower()
        if (
            "i8" in low_k
            or "int8" in low_k
            or "ki8g64" in low_t
            or "ki8g256" in low_t
            or re.search(r"(?:^|,)\s*(?:1|2|64|256)\s*(?:,|$)", targs)
            and ("ar_fmt" in launcher_body.lower() or "i8" in low_k)
        ):
            found.append((kname, targs))
    return found


def _count_syncthreads(body: str) -> int:
    return len(re.findall(r"\b__syncthreads\s*\(\s*\)", body))


def audit_r2_wire_and_coherent_contract(hip_dev: str, hip_host: str) -> List[Finding]:
    findings: List[Finding] = []

    # 1. Coherent address_space(1) vector load primitive for uint2 (8B) and scalar/u32 scale loads
    ld_u2 = extract_function_def(hip_dev, "sym_tp2_ld_vol_u2")
    if not ld_u2:
        findings.append(
            Finding("R2_LD_VOL_U2_MISSING", "sym_tp2_ld_vol_u2 missing in HIP_DEVICE musa_sym_tp2.hip")
        )
    else:
        if "address_space(1)" not in ld_u2 or "volatile" not in ld_u2:
            findings.append(
                Finding(
                    "R2_LD_VOL_U2_NO_ADDRSPACE1",
                    "sym_tp2_ld_vol_u2 must preserve address_space(1) + volatile to emit global_load_dwordx2 glc dlc (0 flat)",
                )
            )
    # Check coherent u32 or f32/h16 scale load helper also preserves address_space(1) + volatile
    scale_ld_names = [
        nm
        for nm in (
            "sym_tp2_ld_vol_u32",
            "sym_tp2_ld_vol_f32",
            "sym_tp2_ld_vol_u16",
            "sym_tp2_ld_vol_h16",
            "sym_tp2_ld_vol_half",
        )
        if extract_function_def(hip_dev, nm)
    ]
    if not scale_ld_names:
        findings.append(
            Finding(
                "R2_LD_VOL_SCALE_MISSING",
                "coherent address_space(1) volatile scale load helper (e.g. sym_tp2_ld_vol_u32/f32/u16) missing in HIP_DEVICE",
            )
        )
    else:
        for nm in scale_ld_names:
            fn = extract_function_def(hip_dev, nm) or ""
            if "address_space(1)" not in fn or "volatile" not in fn:
                findings.append(
                    Finding(
                        "R2_LD_VOL_SCALE_NO_ADDRSPACE1",
                        f"{nm} must preserve address_space(1) + volatile (prevent L0/L1 stale scale or flat_load)",
                    )
                )

    # 2. Preserve legacy FP16 kernel symbols untouched in HIP_DEVICE
    all_kernels = extract_all_kernel_defs(hip_dev)
    for leg in LEGACY_FP16_KERNELS:
        if leg not in all_kernels:
            findings.append(Finding("R2_LEGACY_FP16_KERNEL_BROKEN", f"baseline FP16 kernel '{leg}' missing"))

    # 3. Verify all 4 hot-path launchers check sym_tp2_rocm_ar_fmt() and dispatch both kI8G64 and kI8G256
    i8_kernels_seen: Dict[str, str] = {}
    for launcher_name, tag in FOUR_HOT_LAUNCHERS:
        ldef = extract_function_def(hip_host, launcher_name)
        if not ldef:
            findings.append(Finding(f"R2_{tag}_LAUNCHER_MISSING", f"{launcher_name} missing"))
            continue
        if "sym_tp2_rocm_ar_fmt" not in ldef:
            findings.append(
                Finding(f"R2_{tag}_NO_AR_FMT_CHECK", f"{launcher_name} does not query sym_tp2_rocm_ar_fmt()")
            )
        if "kI8G64" not in ldef or "kI8G256" not in ldef:
            findings.append(
                Finding(
                    f"R2_{tag}_MISSING_I8_BRANCH",
                    f"{launcher_name} must dispatch both SymTp2ArFmt::kI8G64 and SymTp2ArFmt::kI8G256",
                )
            )
        calls = _discover_i8_kernel_calls(ldef)
        if not calls:
            findings.append(
                Finding(f"R2_{tag}_NO_I8_LAUNCH", f"{launcher_name} launches no INT8 AR kernel")
            )
        for kn, _ in calls:
            if kn in all_kernels:
                i8_kernels_seen[kn] = all_kernels[kn]

    # 4. Inspect INT8 kernels & pack/unpack device helpers for:
    #    - Wave32 shuffle usage (__shfl_xor / __shfl_xor_sync)
    #    - Zero extra __syncthreads() in pack/unpack helpers
    #    - __threadfence_system() + __syncthreads() BEFORE sym_tp2_store_flag_rel
    #    - Coherent load (sym_tp2_ld_vol_u2) on peer read path
    #    - Zero-amax guard (> 0.0f)
    if not i8_kernels_seen:
        findings.append(Finding("R2_NO_I8_KERNELS_DEFINED", "no INT8 AR __global__ kernels found in HIP_DEVICE"))
        return findings

    # Collect device helpers called by INT8 kernels (excluding gr_prep_stream_s8 & sync/flag primitives)
    helper_names: set[str] = set()
    for kbody in i8_kernels_seen.values():
        for m in re.finditer(r"\b(sym_tp2_\w+)\s*(?:<[^>]+>)?\s*\(", kbody):
            hn = m.group(1)
            if hn in all_kernels:
                continue
            if hn in (
                "sym_tp2_gr_prep_stream_s8",
                "sym_tp2_store_flag_rel",
                "sym_tp2_wait_flag_backoff",
                "sym_tp2_load_flag_rlx",
                "sym_tp2_load_flag_acq",
            ):
                continue
            helper_names.add(hn)

    # Recursively expand 1 level of helper calls
    for hn in list(helper_names):
        hdef = extract_function_def(hip_dev, hn)
        if not hdef:
            continue
        for m in re.finditer(r"\b(sym_tp2_\w+)\s*(?:<[^>]+>)?\s*\(", hdef):
            sub = m.group(1)
            if sub not in all_kernels and sub != "sym_tp2_gr_prep_stream_s8":
                helper_names.add(sub)

    i8_helper_text = ""
    for hn in sorted(helper_names):
        hdef = extract_function_def(hip_dev, hn)
        if not hdef:
            continue
        if any(tok in hn.lower() for tok in ("i8", "int8", "quant", "pack", "unpack", "deq", "ar_g")):
            i8_helper_text += "\n" + hdef
            # Zero extra barrier inside INT8 pack/unpack helpers!
            if _count_syncthreads(hdef) > 0:
                findings.append(
                    Finding(
                        "R2_EXTRA_BARRIER_IN_I8_HELPER",
                        f"INT8 helper '{hn}' calls __syncthreads(); group amax must use 0-barrier Wave32 __shfl_xor",
                    )
                )

    combined_i8_code = "\n".join(i8_kernels_seen.values()) + "\n" + i8_helper_text
    if not re.search(r"__shfl_xor(?:_sync)?\s*\(", combined_i8_code):
        findings.append(
            Finding("R2_NO_WAVE32_SHFL_AMAX", "INT8 AR path must use Wave32 __shfl_xor for 0-barrier group amax")
        )
    if "sym_tp2_ld_vol_u2" not in combined_i8_code:
        findings.append(
            Finding("R2_I8_MISSING_LD_VOL_U2", "INT8 AR peer read path must call sym_tp2_ld_vol_u2 (global_load_dwordx2 glc dlc)")
        )

    for kn, kbody in sorted(i8_kernels_seen.items()):
        flag_pos = kbody.find("sym_tp2_store_flag_rel")
        if flag_pos < 0:
            findings.append(Finding("R2_KERNEL_NO_FLAG_REL", f"{kn} missing sym_tp2_store_flag_rel"))
            continue
        pre_flag = kbody[:flag_pos]
        if "__threadfence_system" not in pre_flag:
            findings.append(
                Finding("R2_MISSING_FENCE_BEFORE_FLAG", f"{kn} missing __threadfence_system() before flag release")
            )
        if _count_syncthreads(pre_flag) < 1:
            findings.append(
                Finding("R2_MISSING_SYNC_BEFORE_FLAG", f"{kn} missing __syncthreads() before flag release")
            )
        # Zero-extra-barrier check: before flag release, there must be exactly 1 __syncthreads()
        # (matching the FP16 perrow kernels; an extra CTA barrier for per-row amax is forbidden!).
        if _count_syncthreads(pre_flag) > 1:
            findings.append(
                Finding(
                    "R2_EXTRA_BARRIER_PRE_FLAG",
                    f"{kn} has {_count_syncthreads(pre_flag)} __syncthreads() before flag release (expected 1; 0 extra barriers)",
                )
            )
        post_flag = kbody[flag_pos:]
        if _count_syncthreads(post_flag) < 1:
            findings.append(Finding("R2_MISSING_SYNC_AFTER_WAIT", f"{kn} missing __syncthreads() after flag wait"))

    return findings


# ============================================================================
# R3: Live Dual-Rank 256T C++20 ASan+UBSan Execution Oracle
# ============================================================================
@dataclass(frozen=True)
class KernelLaunchSpec:
    tag: str
    kernel_name: str
    template_args: str


def _discover_4_kernel_specs(hip_host: str) -> Tuple[Dict[Tuple[str, str], KernelLaunchSpec], str]:
    """Discover the exact kernel symbol & template args for (launcher_tag, fmt) from host launchers."""
    specs: Dict[Tuple[str, str], KernelLaunchSpec] = {}
    for launcher_name, tag in FOUR_HOT_LAUNCHERS:
        ldef = extract_function_def(hip_host, launcher_name)
        if not ldef:
            return {}, f"launcher {launcher_name} missing"
        # Scan all kernel launches in the launcher and classify by G=128 (for gr_prep) & i8g64/i8g256
        # Strategy: inspect lines/segments around each launch to identify i8g64 (64) vs i8g256 (256)
        launches = list(re.finditer(r"(\bsym_tp2_\w+)\s*(?:<([^>]+)>)?\s*<<<", ldef))
        for fmt_key, gsz in (("i8g64", "64"), ("i8g256", "256")):
            chosen: Optional[KernelLaunchSpec] = None
            for m in launches:
                kname = m.group(1)
                targs = (m.group(2) or "").strip()
                low_k = kname.lower()
                if "i8" not in low_k and "int8" not in low_k and "kI8G" not in targs:
                    # Could be templated FP16+I8 unified kernel with AR_FMT
                    if not re.search(r"kI8G64|kI8G256|SymTp2ArFmt", targs):
                        continue
                # Context window before launch to classify i8g64 vs i8g256 and G=128
                ctx = ldef[max(0, m.start() - 320) : m.start()]
                is_64 = (
                    "i8g64" in low_k
                    or "g64" in low_k
                    or "kI8G64" in targs
                    or re.search(r"(?:^|,)\s*64\s*$", targs)
                    or ("kI8G64" in ctx and "kI8G256" not in ctx[ctx.rfind("kI8G64") :])
                )
                is_256 = (
                    "i8g256" in low_k
                    or "g256" in low_k
                    or "kI8G256" in targs
                    or re.search(r"(?:^|,)\s*256\s*$", targs)
                    or ("kI8G256" in ctx and "kI8G64" not in ctx[ctx.rfind("kI8G256") :])
                )
                if fmt_key == "i8g64" and not is_64:
                    continue
                if fmt_key == "i8g256" and not is_256:
                    continue
                # For gr_prep launchers, prefer G=128 instantiation (first arg 128)
                if "GR_PREP" in tag:
                    parts = [p.strip() for p in targs.split(",") if p.strip()]
                    if parts and parts[0] == "64":
                        continue
                chosen = KernelLaunchSpec(tag=tag, kernel_name=kname, template_args=targs)
                break
            if not chosen:
                return {}, f"could not locate {fmt_key} kernel launch in {launcher_name}"
            specs[(tag, fmt_key)] = chosen
    return specs, ""


def _extract_transitive_device_code(hip_dev: str, root_kernels: Sequence[str]) -> Tuple[str, str]:
    """Transitively extract the root INT8 kernels + all sym_tp2_* device helpers they call."""
    # Helpers provided natively by our C++20 256T CPU simulator shim:
    shim_provided = {
        "sym_tp2_ld_vol_u4",
        "sym_tp2_ld_vol_u2",
        "sym_tp2_ld_vol_u32",
        "sym_tp2_ld_vol_f32",
        "sym_tp2_ld_vol_u16",
        "sym_tp2_ld_vol_h16",
        "sym_tp2_ld_vol_half",
        "sym_tp2_store_flag_rel",
        "sym_tp2_wait_flag_backoff",
        "sym_tp2_load_flag_rlx",
        "sym_tp2_load_flag_acq",
        "sym_tp2_pack_f4x2_to_h8",
        "sym_tp2_unpack_h8_to_f4x2",
        "sym_tp2_pack_h2",
        "sym_tp2_clamp_f16",
    }

    # Preserve source order by recording (pos, name, text)
    needed: List[str] = list(dict.fromkeys(root_kernels))
    extracted: Dict[str, Tuple[int, str]] = {}
    idx = 0
    while idx < len(needed):
        name = needed[idx]
        idx += 1
        if name in shim_provided or name in extracted:
            continue
        fdef = extract_function_def(hip_dev, name)
        if not fdef:
            if name in root_kernels:
                return "", f"failed to extract kernel '{name}' from HIP_DEVICE musa_sym_tp2.hip"
            continue
        pos = hip_dev.find(fdef)
        extracted[name] = (pos, fdef)
        # Discover sym_tp2_* calls inside fdef
        for m in re.finditer(r"\b(sym_tp2_\w+)\s*(?:<[^>]+>)?\s*\(", fdef):
            callee = m.group(1)
            if callee not in extracted and callee not in shim_provided and callee != name:
                needed.append(callee)

    # Also extract constexpr int / size_t constants referenced (like kSymTp2*I8*)
    consts: List[Tuple[int, str]] = []
    for m in re.finditer(r"^\s*(?:static\s+)?constexpr\s+[^;\n]*\bkSymTp2\w*\s*=[^;]+;", hip_dev, re.M):
        cname_m = re.search(r"\b(kSymTp2\w*)\s*=", m.group(0))
        if cname_m and cname_m.group(1) not in ("kSymTp2PerRowFlagStride",):
            consts.append((m.start(), m.group(0)))

    items: List[Tuple[int, str]] = list(consts) + list(extracted.values())
    items.sort(key=lambda x: x[0])
    code = "\n\n".join(text for _, text in items)
    # Strip GPU-only qualifiers for C++20 host simulation
    code = re.sub(r"__launch_bounds__\s*\([^)]*\)", "", code)
    code = re.sub(r"\b(__global__|__device__|__forceinline__|__restrict__)\b", "", code)
    code = re.sub(r"\b__shared__\b", "static", code)
    # Remove any static_assert that references hip-only internals if needed (keep functional ones)
    return code, ""


def _fmt_call(spec: KernelLaunchSpec) -> str:
    if spec.template_args:
        return f"{spec.kernel_name}<{spec.template_args}>"
    return spec.kernel_name


def build_r3_cpp20_harness(
    enum_def: str,
    device_code: str,
    specs: Dict[Tuple[str, str], KernelLaunchSpec],
) -> str:
    # Build concrete call expressions for all 8 (kernel x fmt) pairs
    call_a_64 = _fmt_call(specs[("LINK_A_GR_PREP", "i8g64")])
    call_a_256 = _fmt_call(specs[("LINK_A_GR_PREP", "i8g256")])
    call_b_64 = _fmt_call(specs[("LINK_B_GR_PREP", "i8g64")])
    call_b_256 = _fmt_call(specs[("LINK_B_GR_PREP", "i8g256")])
    call_pa_64 = _fmt_call(specs[("PLAIN_ATTN_AR", "i8g64")])
    call_pa_256 = _fmt_call(specs[("PLAIN_ATTN_AR", "i8g256")])
    call_pm_64 = _fmt_call(specs[("PLAIN_MOE_COMBINE", "i8g64")])
    call_pm_256 = _fmt_call(specs[("PLAIN_MOE_COMBINE", "i8g256")])

    return f"""
#include <algorithm>
#include <atomic>
#include <barrier>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <thread>
#include <vector>

struct Dim3 {{ unsigned int x = 0, y = 0, z = 0; }};
struct float2 {{ float x, y; }};
struct float4 {{ float x, y, z, w; }};
struct uint2 {{ uint32_t x, y; }};
struct uint4 {{ uint32_t x, y, z, w; }};

static inline float2 make_float2(float x, float y) {{ return {{x, y}}; }}
static inline float4 make_float4(float x, float y, float z, float w) {{ return {{x, y, z, w}}; }}
static inline uint2 make_uint2(uint32_t x, uint32_t y) {{ return {{x, y}}; }}
static inline uint4 make_uint4(uint32_t x, uint32_t y, uint32_t z, uint32_t w) {{ return {{x, y, z, w}}; }}

static inline float sim_gpu_expf(float x) {{ return std::exp(x); }}
static inline float sim_gpu_rsqrtf(float x) {{ return 1.0f / std::sqrt(x); }}
static inline float sim_gpu_fdividef(float a, float b) {{ return a / b; }}
static inline float sim_gpu_saturatef(float x) {{ return std::fmin(std::fmax(x, 0.0f), 1.0f); }}
static inline float sim_gpu_uint_as_float(uint32_t u) {{ float f = 0.0f; std::memcpy(&f, &u, 4); return f; }}
static inline uint32_t sim_gpu_float_as_uint(float f) {{ uint32_t u = 0u; std::memcpy(&u, &f, 4); return u; }}
static inline float sim_gpu_int_as_float(int32_t i) {{ float f = 0.0f; std::memcpy(&f, &i, 4); return f; }}
static inline int32_t sim_gpu_float_as_int(float f) {{ int32_t i = 0; std::memcpy(&i, &f, 4); return i; }}
#define __expf sim_gpu_expf
#define rsqrtf sim_gpu_rsqrtf
#define __fdividef sim_gpu_fdividef
#define __saturatef sim_gpu_saturatef
#define __uint_as_float sim_gpu_uint_as_float
#define __float_as_uint sim_gpu_float_as_uint
#define __int_as_float sim_gpu_int_as_float
#define __float_as_int sim_gpu_float_as_int
static inline int __float2int_rn(float x) {{ return static_cast<int>(std::nearbyint(x)); }}
static inline int max(int a, int b) {{ return a > b ? a : b; }}
static inline int min(int a, int b) {{ return a < b ? a : b; }}

// IEEE-754 FP32 <-> FP16 RNE
static inline uint16_t f32_to_f16_bits(float f) {{
    uint32_t bits = 0;
    std::memcpy(&bits, &f, 4);
    uint32_t sign = (bits >> 16) & 0x8000u;
    uint32_t ab = bits & 0x7fffffffu;
    if (ab > 0x7f800000u) return 0x7e00u;
    uint32_t exp = (ab >> 23) & 0xffu;
    uint32_t mant = ab & 0x7fffffu;
    if (exp > 142u) return uint16_t(sign | 0x7bffu);
    if (exp <= 101u) return uint16_t(sign);
    if (exp < 113u) {{
        uint32_t rshift = (113u - exp) + 13u;
        uint32_t sig = 0x00800000u | mant;
        uint32_t rb = 1u << (rshift - 1u);
        uint32_t lsb = (sig >> rshift) & 1u;
        return uint16_t(sign | ((sig + (rb - 1u) + lsb) >> rshift));
    }}
    uint32_t hexp = exp - 112u;
    uint32_t r = mant + 0x0fffu + ((mant >> 13) & 1u);
    if (r >= 0x00800000u) {{
        return (hexp + 1u >= 31u) ? uint16_t(sign | 0x7bffu)
                                  : uint16_t(sign | ((hexp + 1u) << 10));
    }}
    return uint16_t(sign | (hexp << 10) | (r >> 13));
}}

static inline float f16_bits_to_f32(uint16_t h) {{
    uint32_t sign = uint32_t(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1fu;
    uint32_t mant = h & 0x03ffu;
    uint32_t bits = 0;
    if (exp == 0u) {{
        if (mant == 0u) bits = sign;
        else {{
            uint32_t m = mant, e = 113u;
            while ((m & 0x0400u) == 0u) {{ m <<= 1; --e; }}
            bits = sign | (e << 23) | ((m & 0x03ffu) << 13);
        }}
    }} else if (exp == 31u) {{
        bits = sign | 0x7f800000u | (mant << 13);
    }} else {{
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }}
    float f = 0.0f;
    std::memcpy(&f, &bits, 4);
    return f;
}}

struct __half {{
    uint16_t bits = 0u;
    __half() = default;
    explicit __half(uint16_t b) : bits(b) {{}}
}};
struct __half2 {{
    uint16_t x = 0u, y = 0u;
}};
static inline __half __float2half(float f) {{ return __half{{f32_to_f16_bits(f)}}; }}
static inline __half __float2half_rn(float f) {{ return __half{{f32_to_f16_bits(f)}}; }}
static inline float __half2float(__half h) {{ return f16_bits_to_f32(h.bits); }}
static inline uint16_t __half_as_ushort(__half h) {{ return h.bits; }}
static inline __half __ushort_as_half(uint16_t u) {{ return __half{{u}}; }}
using half = __half;
using half2 = __half2;
static inline __half2 __floats2half2_rn(float a, float b) {{ return __half2{{f32_to_f16_bits(a), f32_to_f16_bits(b)}}; }}
static inline __half2 __halves2half2(__half a, __half b) {{ return __half2{{a.bits, b.bits}}; }}
static inline float2 __half22float2(__half2 h) {{ return make_float2(f16_bits_to_f32(h.x), f16_bits_to_f32(h.y)); }}
static inline float __low2float(__half2 h) {{ return f16_bits_to_f32(h.x); }}
static inline float __high2float(__half2 h) {{ return f16_bits_to_f32(h.y); }}

// Per-CTA (per rank) thread runtime context for concurrent Rank 0 + Rank 1 256T simulation
struct CtaCtx {{
    std::barrier<> cta_bar{{256}};
    std::barrier<> wave_bar[8] = {{
        std::barrier<>{{32}}, std::barrier<>{{32}}, std::barrier<>{{32}}, std::barrier<>{{32}},
        std::barrier<>{{32}}, std::barrier<>{{32}}, std::barrier<>{{32}}, std::barrier<>{{32}}
    }};
    uint32_t shfl_buf[8][32] = {{}};
}};

thread_local Dim3 blockIdx{{}};
thread_local Dim3 threadIdx{{}};
thread_local Dim3 blockDim{{256, 1, 1}};
thread_local Dim3 gridDim{{1, 1, 1}};
thread_local CtaCtx* g_cta = nullptr;

static inline void __syncthreads() {{ g_cta->cta_bar.arrive_and_wait(); }}
static inline void __threadfence_system() {{ std::atomic_thread_fence(std::memory_order_seq_cst); }}

static inline uint32_t atomicAdd(uint32_t* p, uint32_t v) {{
    return std::atomic_ref<uint32_t>(*p).fetch_add(v, std::memory_order_acq_rel);
}}

static inline uint32_t __shfl_xor_sync(uint32_t, uint32_t v, int lane_mask) {{
    const int w = int(threadIdx.x >> 5);
    const int lane = int(threadIdx.x & 31);
    g_cta->shfl_buf[w][lane] = v;
    g_cta->wave_bar[w].arrive_and_wait();
    const uint32_t r = g_cta->shfl_buf[w][lane ^ lane_mask];
    g_cta->wave_bar[w].arrive_and_wait();
    return r;
}}
static inline float __shfl_xor_sync(uint32_t mask, float v, int lane_mask) {{
    uint32_t u = 0; std::memcpy(&u, &v, 4);
    uint32_t r = __shfl_xor_sync(mask, u, lane_mask);
    float f = 0; std::memcpy(&f, &r, 4);
    return f;
}}
static inline int __shfl_xor_sync(uint32_t mask, int v, int lane_mask) {{
    return static_cast<int>(__shfl_xor_sync(mask, static_cast<uint32_t>(v), lane_mask));
}}
static inline float __shfl_xor(float v, int lane_mask, int = 32) {{ return __shfl_xor_sync(0xffffffffu, v, lane_mask); }}
static inline int __shfl_xor(int v, int lane_mask, int = 32) {{ return __shfl_xor_sync(0xffffffffu, v, lane_mask); }}
static inline uint32_t __shfl_xor(uint32_t v, int lane_mask, int = 32) {{ return __shfl_xor_sync(0xffffffffu, v, lane_mask); }}

static inline uint32_t __shfl_sync(uint32_t, uint32_t v, int src_lane) {{
    const int w = int(threadIdx.x >> 5);
    const int lane = int(threadIdx.x & 31);
    g_cta->shfl_buf[w][lane] = v;
    g_cta->wave_bar[w].arrive_and_wait();
    const uint32_t r = g_cta->shfl_buf[w][src_lane & 31];
    g_cta->wave_bar[w].arrive_and_wait();
    return r;
}}
static inline float __shfl_sync(uint32_t mask, float v, int src_lane) {{
    uint32_t u = 0; std::memcpy(&u, &v, 4);
    uint32_t r = __shfl_sync(mask, u, src_lane);
    float f = 0; std::memcpy(&f, &r, 4);
    return f;
}}
static inline float __shfl(float v, int src_lane, int = 32) {{ return __shfl_sync(0xffffffffu, v, src_lane); }}
static inline uint32_t __shfl(uint32_t v, int src_lane, int = 32) {{ return __shfl_sync(0xffffffffu, v, src_lane); }}

// Coherent load shims (synchronized via release/acquire flags)
static inline uint4 sym_tp2_ld_vol_u4(const uint4* ptr) {{
    std::atomic_thread_fence(std::memory_order_acquire);
    return *ptr;
}}
static inline uint2 sym_tp2_ld_vol_u2(const uint2* ptr) {{
    std::atomic_thread_fence(std::memory_order_acquire);
    return *ptr;
}}
static inline uint2 sym_tp2_ld_vol_u2(const void* ptr) {{
    std::atomic_thread_fence(std::memory_order_acquire);
    return *reinterpret_cast<const uint2*>(ptr);
}}
static inline uint32_t sym_tp2_ld_vol_u32(const uint32_t* ptr) {{
    std::atomic_thread_fence(std::memory_order_acquire);
    return *ptr;
}}
static inline uint32_t sym_tp2_ld_vol_u32(const void* ptr) {{
    std::atomic_thread_fence(std::memory_order_acquire);
    return *reinterpret_cast<const uint32_t*>(ptr);
}}
static inline float sym_tp2_ld_vol_f32(const float* ptr) {{
    std::atomic_thread_fence(std::memory_order_acquire);
    return *ptr;
}}
static inline uint16_t sym_tp2_ld_vol_u16(const uint16_t* ptr) {{
    std::atomic_thread_fence(std::memory_order_acquire);
    return *ptr;
}}
static inline uint16_t sym_tp2_ld_vol_h16(const void* ptr) {{
    std::atomic_thread_fence(std::memory_order_acquire);
    return *reinterpret_cast<const uint16_t*>(ptr);
}}
static inline __half sym_tp2_ld_vol_half(const __half* ptr) {{
    std::atomic_thread_fence(std::memory_order_acquire);
    return *ptr;
}}

static inline float sym_tp2_clamp_f16(float x) {{ return fminf(fmaxf(x, -65504.0f), 65504.0f); }}
static inline uint32_t sym_tp2_pack_h2(float a, float b) {{
    return uint32_t(f32_to_f16_bits(sym_tp2_clamp_f16(a))) |
           (uint32_t(f32_to_f16_bits(sym_tp2_clamp_f16(b))) << 16);
}}
static inline uint4 sym_tp2_pack_f4x2_to_h8(float4 a0, float4 a1) {{
    return make_uint4(sym_tp2_pack_h2(a0.x, a0.y), sym_tp2_pack_h2(a0.z, a0.w),
                      sym_tp2_pack_h2(a1.x, a1.y), sym_tp2_pack_h2(a1.z, a1.w));
}}
static inline void sym_tp2_unpack_h8_to_f4x2(uint4 v, float4& b0, float4& b1) {{
    b0 = make_float4(f16_bits_to_f32(uint16_t(v.x)), f16_bits_to_f32(uint16_t(v.x >> 16)),
                     f16_bits_to_f32(uint16_t(v.y)), f16_bits_to_f32(uint16_t(v.y >> 16)));
    b1 = make_float4(f16_bits_to_f32(uint16_t(v.z)), f16_bits_to_f32(uint16_t(v.z >> 16)),
                     f16_bits_to_f32(uint16_t(v.w)), f16_bits_to_f32(uint16_t(v.w >> 16)));
}}
static inline void sym_tp2_store_flag_rel(volatile uint32_t* pf, uint32_t seq) {{
    std::atomic_ref<uint32_t>(*const_cast<uint32_t*>(pf)).store(seq, std::memory_order_release);
}}
static inline void sym_tp2_wait_flag_backoff(volatile uint32_t* lf, uint32_t seq) {{
    auto ref = std::atomic_ref<uint32_t>(*const_cast<uint32_t*>(lf));
    while (ref.load(std::memory_order_acquire) < seq) std::this_thread::yield();
    std::atomic_thread_fence(std::memory_order_seq_cst);
}}

constexpr int kSymTp2PerRowFlagStride = 16;

// Rank-local __shared__ substitution: since 2 ranks execute concurrently in the same process,
// we run Rank 0 and Rank 1 inside distinct namespaces/templates? Even cleaner: each CTA uses
// function-local `static` inside extracted kernels, so running Rank 0 & Rank 1 concurrently
// on the SAME kernel with `static` shared arrays would race on `static`!
// Solution: template-instantiate extracted kernels on `int SIM_RANK` so Rank 0 and Rank 1
// have strictly isolated static SMEM arrays while sharing real lockstep inbox/flag memory!
{enum_def}

namespace rank0_sim {{
{device_code}
}} // namespace rank0_sim

namespace rank1_sim {{
{device_code}
}} // namespace rank1_sim

static uint32_t xorshift32(uint32_t& s) {{
    s ^= s << 13; s ^= s >> 17; s ^= s << 5;
    return s;
}}
static float rand_sym(uint32_t& s, float amp) {{
    return (float(int32_t(xorshift32(s) & 0xFFFFu) - 32768) / 32768.0f) * amp;
}}

static bool check_rmse_and_symmetry(const char* tag, int rows, int group_sz,
                                    const std::vector<float>& out0,
                                    const std::vector<float>& out1,
                                    const std::vector<float>& exact,
                                    double max_rmse,
                                    int zero_row,
                                    int outlier_row,
                                    int small_row = -1) {{
    const size_t n = exact.size();
    if (out0.size() != n || out1.size() != n) {{
        std::printf("FAIL[%s] size mismatch\\n", tag);
        return false;
    }}
    // 1. Strict 0-ULP Rank 0 == Rank 1 bit-exact symmetry (kills local_fp32 + peer_deq and FP16 scale mismatch!)
    for (size_t i = 0; i < n; ++i) {{
        if (!std::isfinite(out0[i]) || !std::isfinite(out1[i])) {{
            std::printf("FAIL[%s] NaN/Inf at i=%zu (r0=%g r1=%g)\\n", tag, i, out0[i], out1[i]);
            return false;
        }}
        uint32_t b0 = 0, b1 = 0;
        std::memcpy(&b0, &out0[i], 4);
        std::memcpy(&b1, &out1[i], 4);
        if (b0 != b1) {{
            std::printf("FAIL[%s] RANK ASYMMETRY at i=%zu: r0=%g (0x%08x) != r1=%g (0x%08x)\\n",
                        tag, i, out0[i], b0, out1[i], b1);
            return false;
        }}
    }}
    // 2. Zero row exact 0.0f check (no div-by-zero NaN or drift)
    if (zero_row >= 0 && zero_row < rows) {{
        for (int c = 0; c < 2048; ++c) {{
            float v = out0[size_t(zero_row) * 2048u + size_t(c)];
            if (v != 0.0f) {{
                std::printf("FAIL[%s] zero_row=%d col=%d got %g != 0\\n", tag, zero_row, c, v);
                return false;
            }}
        }}
    }}
    // 3. Cross-group 100x outlier isolation check:
    //    outlier_row has 120.0f/-80.0f in group 0 [0..group_sz-1], and tiny 0.04f signal in group 1
    //    [group_sz..2*group_sz-1]. Group 0 itself must stay within theoretical 0.5-step INT8 bound;
    //    group 1 must stay isolated (rel_rmse <= 0.015), killing per-row & 64->256 scale collapse!
    if (outlier_row >= 0 && outlier_row < rows) {{
        double max_g0_err = 0.0;
        for (int c = 0; c < group_sz; ++c) {{
            const size_t idx = size_t(outlier_row) * 2048u + size_t(c);
            max_g0_err = std::max(max_g0_err, std::fabs(double(out0[idx]) - double(exact[idx])));
        }}
        if (max_g0_err > 1.5) {{
            std::printf("FAIL[%s] outlier group0 max_err=%.6f > 1.5\\n", tag, max_g0_err);
            return false;
        }}
        double se_g1 = 0.0, ref_g1 = 0.0;
        for (int c = group_sz; c < 2 * group_sz; ++c) {{
            const size_t idx = size_t(outlier_row) * 2048u + size_t(c);
            double d = double(out0[idx]) - double(exact[idx]);
            se_g1 += d * d;
            ref_g1 += double(exact[idx]) * double(exact[idx]);
        }}
        double rmse_g1 = std::sqrt(se_g1 / std::max(ref_g1, 1e-12));
        if (rmse_g1 > 0.015) {{
            std::printf("FAIL[%s] CROSS-GROUP OUTLIER CONTAMINATION row=%d group1_rel_rmse=%.6f > 0.015\\n",
                        tag, outlier_row, rmse_g1);
            return false;
        }}
    }}
    // 4. Small-amplitude FP16-subnormal-scale group isolation (row 3, group 5: ~5e-4f signal)
    if (small_row >= 0 && small_row < rows) {{
        double se_sm = 0.0, ref_sm = 0.0, out_sm = 0.0;
        for (int c = 5 * group_sz; c < 6 * group_sz; ++c) {{
            const size_t idx = size_t(small_row) * 2048u + size_t(c);
            double d = double(out0[idx]) - double(exact[idx]);
            se_sm += d * d;
            ref_sm += double(exact[idx]) * double(exact[idx]);
            out_sm += double(out0[idx]) * double(out0[idx]);
        }}
        double rmse_sm = std::sqrt(se_sm / std::max(ref_sm, 1e-18));
        if (out_sm == 0.0 || rmse_sm > 0.025) {{
            std::printf("FAIL[%s] SMALL-SCALE SUBNORMAL GROUP row=%d rmse=%.6f out_e=%.3e\\n",
                        tag, small_row, rmse_sm, out_sm);
            return false;
        }}
    }}
    // 5. Normal-region relative RMSE (excluding only the single 120x-spike group 0 of outlier_row)
    double se = 0.0, ref2 = 0.0;
    for (int r = 0; r < rows; ++r) {{
        for (int c = 0; c < 2048; ++c) {{
            if (r == outlier_row && c < group_sz) continue;
            const size_t idx = size_t(r) * 2048u + size_t(c);
            double d = double(out0[idx]) - double(exact[idx]);
            se += d * d;
            ref2 += double(exact[idx]) * double(exact[idx]);
        }}
    }}
    double rel_rmse = std::sqrt(se / std::max(ref2, 1e-12));
    if (rel_rmse > max_rmse) {{
        std::printf("FAIL[%s] rel_rmse=%.6f > max_rmse=%.6f\\n", tag, rel_rmse, max_rmse);
        return false;
    }}
    return true;
}}

static bool verify_all_outputs_bit_equal(const char* tag,
                                         const std::vector<float>& r0, const std::vector<float>& r1,
                                         const std::vector<float>& xn0, const std::vector<float>& xn1,
                                         const std::vector<uint32_t>& u0, const std::vector<uint32_t>& u1,
                                         const std::vector<float>& sc0, const std::vector<float>& sc1,
                                         const std::vector<float>& gs0, const std::vector<float>& gs1,
                                         const std::vector<int32_t>& xs0, const std::vector<int32_t>& xs1) {{
    auto eq_f = [&](const char* nm, const std::vector<float>& a, const std::vector<float>& b) -> bool {{
        for (size_t i = 0; i < a.size(); ++i) {{
            if (!std::isfinite(a[i]) || !std::isfinite(b[i])) {{
                std::printf("FAIL[%s] %s non-finite at %zu\\n", tag, nm, i);
                return false;
            }}
            uint32_t ba = 0, bb = 0;
            std::memcpy(&ba, &a[i], 4);
            std::memcpy(&bb, &b[i], 4);
            if (ba != bb) {{
                std::printf("FAIL[%s] %s rank0!=rank1 at %zu (%g vs %g)\\n", tag, nm, i, a[i], b[i]);
                return false;
            }}
        }}
        return true;
    }};
    if (!eq_f("r_io", r0, r1)) return false;
    if (!eq_f("gr_xn", xn0, xn1)) return false;
    if (!eq_f("seg_sc", sc0, sc1)) return false;
    if (!eq_f("seg_gsum", gs0, gs1)) return false;
    if (u0 != u1) {{ std::printf("FAIL[%s] seg_u32 rank0!=rank1\\n", tag); return false; }}
    if (xs0 != xs1) {{ std::printf("FAIL[%s] seg_xsum rank0!=rank1\\n", tag); return false; }}
    return true;
}}

static void fill_adversarial_inputs(int rows, int group_sz, uint32_t seed,
                                    std::vector<float>& in0, std::vector<float>& in1,
                                    int& zero_row, int& outlier_row) {{
    in0.assign(size_t(rows) * 2048u, 0.0f);
    in1.assign(size_t(rows) * 2048u, 0.0f);
    zero_row = (rows >= 4) ? 1 : -1;
    outlier_row = (rows >= 4) ? 2 : -1;
    for (int r = 0; r < rows; ++r) {{
        if (r == zero_row) continue; // entire row == 0.0f
        for (int c = 0; c < 2048; ++c) {{
            // Deliberately asymmetric magnitudes between rank0 and rank1!
            float v0 = rand_sym(seed, 2.5f) + 0.35f;
            float v1 = rand_sym(seed, 0.9f) - 0.15f;
            // Make group 3 all-zero on row 0 to test single zero-group inside non-zero row
            if (r == 0 && c >= 3 * group_sz && c < 4 * group_sz) {{
                v0 = 0.0f; v1 = 0.0f;
            }}
            if (r == outlier_row) {{
                if (c < group_sz) {{
                    v0 = (c == 7) ? 120.0f : rand_sym(seed, 1.0f);
                    v1 = (c == 13) ? -80.0f : rand_sym(seed, 0.5f);
                }} else if (c < 2 * group_sz) {{
                    // Tiny signal in adjacent group 1 — must stay isolated from 120.0f in group 0!
                    v0 = rand_sym(seed, 0.04f) + 0.02f;
                    v1 = rand_sym(seed, 0.03f) - 0.01f;
                }}
            }}
            // Small-amplitude group on row 3 (group 5): tests FP16 subnormal scale fidelity (no FTZ zeroing)
            if (rows >= 4 && r == 3 && c >= 5 * group_sz && c < 6 * group_sz) {{
                v0 = rand_sym(seed, 6e-4f) + 2e-4f;
                v1 = rand_sym(seed, 4e-4f) - 1e-4f;
            }}
            in0[size_t(r) * 2048u + size_t(c)] = v0;
            in1[size_t(r) * 2048u + size_t(c)] = v1;
        }}
    }}
}}

// 1. Plain Attn AR (2 rounds ping-pong)
template <bool IS_G64>
static bool test_plain_ar(const char* tag, int rows, uint32_t seed) {{
    constexpr int kGrp = IS_G64 ? 64 : 256;
    const double max_rmse = IS_G64 ? 0.006 : 0.008;
    std::vector<float> inbox[2][2];
    std::vector<uint32_t> flags[2][2];
    for (int d = 0; d < 2; ++d)
        for (int s = 0; s < 2; ++s) {{
            inbox[d][s].assign(size_t(rows + 2) * 2048u, 0.0f);
            flags[d][s].assign(size_t(rows + 2) * 16u, 0u);
        }}
    uint32_t seq_arr[2] = {{0u, 0u}}, done_arr[2] = {{0u, 0u}};

    for (int round = 0; round < 2; ++round) {{
        std::vector<float> in0, in1;
        int zrow = -1, orow = -1;
        fill_adversarial_inputs(rows, kGrp, seed + uint32_t(round) * 997u, in0, in1, zrow, orow);
        std::vector<float> exact(in0.size());
        for (size_t i = 0; i < exact.size(); ++i) exact[i] = in0[i] + in1[i];
        std::vector<float> buf[2] = {{in0, in1}};

        for (int row = 0; row < rows; ++row) {{
            CtaCtx ctx0, ctx1;
            auto run_rk = [&](int rk, CtaCtx* ctx) {{
                const int peer = 1 - rk;
                std::vector<std::thread> ths;
                ths.reserve(256);
                for (int t = 0; t < 256; ++t) {{
                    ths.emplace_back([&, t]() {{
                        g_cta = ctx;
                        blockIdx = {{unsigned(row), 0, 0}};
                        threadIdx = {{unsigned(t), 0, 0}};
                        gridDim = {{unsigned(rows), 1, 1}};
                        if (rk == 0) {{
                            if constexpr (IS_G64) {{
                                rank0_sim::{call_pa_64}(
                                    buf[0].data(),
                                    inbox[peer][0].data(), inbox[peer][1].data(),
                                    inbox[0][0].data(), inbox[0][1].data(),
                                    flags[peer][0].data(), flags[peer][1].data(),
                                    flags[0][0].data(), flags[0][1].data(),
                                    &seq_arr[0], &done_arr[0], 256, rows);
                            }} else {{
                                rank0_sim::{call_pa_256}(
                                    buf[0].data(),
                                    inbox[peer][0].data(), inbox[peer][1].data(),
                                    inbox[0][0].data(), inbox[0][1].data(),
                                    flags[peer][0].data(), flags[peer][1].data(),
                                    flags[0][0].data(), flags[0][1].data(),
                                    &seq_arr[0], &done_arr[0], 256, rows);
                            }}
                        }} else {{
                            if constexpr (IS_G64) {{
                                rank1_sim::{call_pa_64}(
                                    buf[1].data(),
                                    inbox[peer][0].data(), inbox[peer][1].data(),
                                    inbox[1][0].data(), inbox[1][1].data(),
                                    flags[peer][0].data(), flags[peer][1].data(),
                                    flags[1][0].data(), flags[1][1].data(),
                                    &seq_arr[1], &done_arr[1], 256, rows);
                            }} else {{
                                rank1_sim::{call_pa_256}(
                                    buf[1].data(),
                                    inbox[peer][0].data(), inbox[peer][1].data(),
                                    inbox[1][0].data(), inbox[1][1].data(),
                                    flags[peer][0].data(), flags[peer][1].data(),
                                    flags[1][0].data(), flags[1][1].data(),
                                    &seq_arr[1], &done_arr[1], 256, rows);
                            }}
                        }}
                    }});
                }}
                for (auto& th : ths) th.join();
            }};
            std::thread t0(run_rk, 0, &ctx0), t1(run_rk, 1, &ctx1);
            t0.join(); t1.join();
        }}
        for (int rk = 0; rk < 2; ++rk) {{
            if (seq_arr[rk] != uint32_t(round + 1) || done_arr[rk] != 0u) {{
                std::printf("FAIL[%s] round=%d rk=%d seq=%u done=%u\\n", tag, round, rk, seq_arr[rk], done_arr[rk]);
                return false;
            }}
        }}
        if (!check_rmse_and_symmetry(tag, rows, kGrp, buf[0], buf[1], exact, max_rmse, zrow, orow, rows >= 4 ? 3 : -1)) return false;
        // Cross-row wire isolation check: row 1+ writes must NEVER clobber row 0's body/scale tail [0..527].
        if (rows >= 2) {{
            const uint32_t slot = uint32_t(round) & 1u;
            const uint32_t* w0 = reinterpret_cast<const uint32_t*>(inbox[1][slot].data());
            double s_err = 0.0, s_ref = 0.0;
            for (int c = 0; c < 2048; ++c) {{
                const int8_t qv = static_cast<int8_t>((w0[c >> 2] >> ((c & 3) * 8)) & 0xFFu);
                float sc = 0.0f;
                if constexpr (IS_G64) {{
                    const int g = c >> 6;
                    const uint32_t pair = w0[512 + (g >> 1)];
                    const uint16_t hb = (g & 1) ? uint16_t(pair >> 16) : uint16_t(pair & 0xFFFFu);
                    // Wave R20-2A: i8g64 stores FP16 amax on the wire and multiplies by 1/127 on decode.
                    sc = f16_bits_to_f32(hb) * (1.0f / 127.0f);
                }} else {{
                    const uint32_t bits = w0[512 + (c >> 8)];
                    std::memcpy(&sc, &bits, 4);
                }}
                const float dec = float(qv) * sc;
                if (!std::isfinite(dec)) {{
                    std::printf("FAIL[%s] round=%d row0 wire scale corrupted (non-finite) at c=%d\\n", tag, round, c);
                    return false;
                }}
                const double d = double(dec) - double(in0[size_t(c)]);
                s_err += d * d;
                s_ref += double(in0[size_t(c)]) * double(in0[size_t(c)]);
            }}
            const double w_rmse = std::sqrt(s_err / std::max(s_ref, 1e-12));
            if (w_rmse > max_rmse * 2.0) {{
                std::printf("FAIL[%s] round=%d row0 wire clobbered by subsequent row (w_rmse=%.6f > %.6f)\\n",
                            tag, round, w_rmse, max_rmse * 2.0);
                return false;
            }}
        }}
    }}
    return true;
}}

// 2. Link A: Attn-AR + GR-Prep (2 rounds ping-pong)
template <bool IS_G64>
static bool test_link_a_gr_prep(const char* tag, int rows, uint32_t seed) {{
    constexpr int kGrp = IS_G64 ? 64 : 256;
    constexpr int kSegG = 16; // G=128 -> 2048/128 = 16
    const double max_rmse = IS_G64 ? 0.006 : 0.008;
    const float eps = 1e-6f;
    std::vector<float> inbox[2][2];
    std::vector<uint32_t> flags[2][2];
    for (int d = 0; d < 2; ++d)
        for (int s = 0; s < 2; ++s) {{
            inbox[d][s].assign(size_t(rows + 2) * 2048u, 0.0f);
            flags[d][s].assign(size_t(rows + 2) * 16u, 0u);
        }}
    uint32_t seq_arr[2] = {{0u, 0u}}, done_arr[2] = {{0u, 0u}};

    for (int round = 0; round < 2; ++round) {{
        std::vector<float> bo0, bo1;
        int zrow = -1, orow = -1;
        fill_adversarial_inputs(rows, kGrp, seed + uint32_t(round) * 131u, bo0, bo1, zrow, orow);
        std::vector<float> r_init(size_t(rows) * 4u * 2048u, 0.0f);
        std::vector<float> prev_inj(size_t(rows) * 4u, 0.0f);
        std::vector<float> w_norm(4u * 2048u, 1.0f);
        uint32_t s2 = seed + 42u + uint32_t(round);
        for (int r = 0; r < rows; ++r) {{
            for (int ks = 0; ks < 4; ++ks) {{
                prev_inj[size_t(r) * 4u + size_t(ks)] = (r == zrow) ? 0.0f : rand_sym(s2, 2.0f);
                for (int c = 0; c < 2048; ++c) {{
                    r_init[(size_t(r) * 4u + size_t(ks)) * 2048u + size_t(c)] =
                        (r == zrow) ? 0.0f : rand_sym(s2, 0.5f);
                }}
            }}
        }}
        for (size_t i = 0; i < w_norm.size(); ++i) w_norm[i] = 0.75f + 0.5f * std::fabs(rand_sym(s2, 1.0f));

        std::vector<float> r_io[2] = {{r_init, r_init}};
        std::vector<float> bo[2] = {{bo0, bo1}};
        std::vector<float> gr_xn[2] = {{std::vector<float>(r_init.size(), 0.0f), std::vector<float>(r_init.size(), 0.0f)}};
        std::vector<uint32_t> seg_u32[2] = {{std::vector<uint32_t>(4u * size_t(rows) * 512u, 0u), std::vector<uint32_t>(4u * size_t(rows) * 512u, 0u)}};
        std::vector<float> seg_sc[2] = {{std::vector<float>(4u * size_t(rows), 0.0f), std::vector<float>(4u * size_t(rows), 0.0f)}};
        std::vector<float> seg_gsum[2] = {{std::vector<float>(4u * size_t(rows) * kSegG, 0.0f), std::vector<float>(4u * size_t(rows) * kSegG, 0.0f)}};
        std::vector<int32_t> seg_xsum[2] = {{std::vector<int32_t>(4u * size_t(rows), 0), std::vector<int32_t>(4u * size_t(rows), 0)}};

        for (int row = 0; row < rows; ++row) {{
            CtaCtx ctx0, ctx1;
            auto run_rk = [&](int rk, CtaCtx* ctx) {{
                const int peer = 1 - rk;
                std::vector<std::thread> ths;
                ths.reserve(256);
                for (int t = 0; t < 256; ++t) {{
                    ths.emplace_back([&, t]() {{
                        g_cta = ctx;
                        blockIdx = {{unsigned(row), 0, 0}};
                        threadIdx = {{unsigned(t), 0, 0}};
                        gridDim = {{unsigned(rows), 1, 1}};
                        if (rk == 0) {{
                            if constexpr (IS_G64) {{
                                rank0_sim::{call_a_64}(
                                    r_io[0].data(), bo[0].data(), prev_inj.data(), w_norm.data(),
                                    gr_xn[0].data(), seg_u32[0].data(), seg_sc[0].data(),
                                    seg_gsum[0].data(), seg_xsum[0].data(),
                                    inbox[peer][0].data(), inbox[peer][1].data(),
                                    inbox[0][0].data(), inbox[0][1].data(),
                                    flags[peer][0].data(), flags[peer][1].data(),
                                    flags[0][0].data(), flags[0][1].data(),
                                    &seq_arr[0], &done_arr[0], rows, eps);
                            }} else {{
                                rank0_sim::{call_a_256}(
                                    r_io[0].data(), bo[0].data(), prev_inj.data(), w_norm.data(),
                                    gr_xn[0].data(), seg_u32[0].data(), seg_sc[0].data(),
                                    seg_gsum[0].data(), seg_xsum[0].data(),
                                    inbox[peer][0].data(), inbox[peer][1].data(),
                                    inbox[0][0].data(), inbox[0][1].data(),
                                    flags[peer][0].data(), flags[peer][1].data(),
                                    flags[0][0].data(), flags[0][1].data(),
                                    &seq_arr[0], &done_arr[0], rows, eps);
                            }}
                        }} else {{
                            if constexpr (IS_G64) {{
                                rank1_sim::{call_a_64}(
                                    r_io[1].data(), bo[1].data(), prev_inj.data(), w_norm.data(),
                                    gr_xn[1].data(), seg_u32[1].data(), seg_sc[1].data(),
                                    seg_gsum[1].data(), seg_xsum[1].data(),
                                    inbox[peer][0].data(), inbox[peer][1].data(),
                                    inbox[1][0].data(), inbox[1][1].data(),
                                    flags[peer][0].data(), flags[peer][1].data(),
                                    flags[1][0].data(), flags[1][1].data(),
                                    &seq_arr[1], &done_arr[1], rows, eps);
                            }} else {{
                                rank1_sim::{call_a_256}(
                                    r_io[1].data(), bo[1].data(), prev_inj.data(), w_norm.data(),
                                    gr_xn[1].data(), seg_u32[1].data(), seg_sc[1].data(),
                                    seg_gsum[1].data(), seg_xsum[1].data(),
                                    inbox[peer][0].data(), inbox[peer][1].data(),
                                    inbox[1][0].data(), inbox[1][1].data(),
                                    flags[peer][0].data(), flags[peer][1].data(),
                                    flags[1][0].data(), flags[1][1].data(),
                                    &seq_arr[1], &done_arr[1], rows, eps);
                            }}
                        }}
                    }});
                }}
                for (auto& th : ths) th.join();
            }};
            std::thread t0(run_rk, 0, &ctx0), t1(run_rk, 1, &ctx1);
            t0.join(); t1.join();
        }}
        if (!verify_all_outputs_bit_equal(tag, r_io[0], r_io[1], gr_xn[0], gr_xn[1],
                                          seg_u32[0], seg_u32[1], seg_sc[0], seg_sc[1],
                                          seg_gsum[0], seg_gsum[1], seg_xsum[0], seg_xsum[1])) {{
            return false;
        }}
        // Reconstruct recovered tot from stream ks=0: (r_io - r_init) / gw
        std::vector<float> tot0(size_t(rows) * 2048u), tot1(size_t(rows) * 2048u), exact(size_t(rows) * 2048u);
        for (int r = 0; r < rows; ++r) {{
            const float gw = 2.0f / (1.0f + std::exp(-prev_inj[size_t(r) * 4u] * 0.25f));
            for (int c = 0; c < 2048; ++c) {{
                const size_t ro = (size_t(r) * 4u) * 2048u + size_t(c);
                tot0[size_t(r) * 2048u + size_t(c)] = (r_io[0][ro] - r_init[ro]) / gw;
                tot1[size_t(r) * 2048u + size_t(c)] = (r_io[1][ro] - r_init[ro]) / gw;
                exact[size_t(r) * 2048u + size_t(c)] = bo0[size_t(r) * 2048u + size_t(c)] + bo1[size_t(r) * 2048u + size_t(c)];
            }}
        }}
        if (!check_rmse_and_symmetry(tag, rows, kGrp, tot0, tot1, exact, max_rmse, zrow, orow, rows >= 4 ? 3 : -1)) return false;
        if (zrow >= 0) {{
            for (int ks = 0; ks < 4; ++ks) {{
                const size_t si = size_t(ks) * size_t(rows) + size_t(zrow);
                if (seg_sc[0][si] != 0.0f || seg_xsum[0][si] != 0) {{
                    std::printf("FAIL[%s] zero_row seg_sc=%g seg_xsum=%d\\n", tag, seg_sc[0][si], seg_xsum[0][si]);
                    return false;
                }}
                for (int w = 0; w < 512; ++w) {{
                    if (seg_u32[0][si * 512u + size_t(w)] != 0x80808080u) {{
                        std::printf("FAIL[%s] zero_row seg_u32[%d]=0x%08x\\n", tag, w, seg_u32[0][si * 512u + size_t(w)]);
                        return false;
                    }}
                }}
            }}
        }}
    }}
    return true;
}}

// 3. Link B (MoE Combine + AR + GR-Prep) & Plain MoE Combine with eid<0 NaN poison!
template <bool IS_G64, bool FUSED_GR_PREP>
static bool test_moe_combine(const char* tag, int rows, uint32_t seed) {{
    constexpr int kGrp = IS_G64 ? 64 : 256;
    constexpr int kSegG = 16;
    constexpr int n_used = 4;
    const double max_rmse = IS_G64 ? 0.006 : 0.008;
    const float eps = 1e-6f;
    std::vector<float> inbox[2][2];
    std::vector<uint32_t> flags[2][2];
    for (int d = 0; d < 2; ++d)
        for (int s = 0; s < 2; ++s) {{
            inbox[d][s].assign(size_t(rows + 2) * 2048u, 0.0f);
            flags[d][s].assign(size_t(rows + 2) * 16u, 0u);
        }}
    uint32_t seq_arr[2] = {{0u, 0u}}, done_arr[2] = {{0u, 0u}};

    std::vector<float> fo[2], sg[2], d_buf[2], wts[2];
    std::vector<int32_t> ids[2];
    std::vector<float> exact(size_t(rows) * 2048u, 0.0f);
    int zrow = (rows >= 4) ? 1 : -1;
    int orow = (rows >= 4) ? 2 : -1;
    const float qnan = std::nanf("");
    uint32_t s = seed;
    for (int rk = 0; rk < 2; ++rk) {{
        fo[rk].assign(size_t(rows) * 2048u, 0.0f);
        sg[rk].assign(size_t(rows), 0.0f);
        d_buf[rk].assign(size_t(rows * n_used) * 2048u, 0.0f);
        wts[rk].assign(size_t(rows * n_used), 0.0f);
        ids[rk].assign(size_t(rows * n_used), -1);
        for (int r = 0; r < rows; ++r) {{
            sg[rk][size_t(r)] = (r == zrow) ? 0.0f : rand_sym(s, 1.5f);
            float gate = 1.0f / (1.0f + std::exp(-sg[rk][size_t(r)]));
            for (int c = 0; c < 2048; ++c) {{
                float fv = (r == zrow) ? 0.0f : rand_sym(s, rk == 0 ? 1.5f : 0.7f);
                if (r == orow && c < kGrp) fv = (c == 3 && rk == 0) ? 110.0f : rand_sym(s, 0.5f);
                if (r == orow && c >= kGrp && c < 2 * kGrp) fv = rand_sym(s, 0.03f);
                fo[rk][size_t(r) * 2048u + size_t(c)] = fv;
                exact[size_t(r) * 2048u + size_t(c)] += fv * gate;
            }}
            for (int k = 0; k < n_used; ++k) {{
                const bool poison = ((k & 1) != rk); // parity-filtered slot: eid = -1 + NaN d_buf!
                ids[rk][size_t(r * n_used + k)] = poison ? -1 : (k * 2 + rk);
                wts[rk][size_t(r * n_used + k)] = poison ? 0.0f : (r == zrow ? 0.0f : (0.25f + 0.1f * k));
                for (int c = 0; c < 2048; ++c) {{
                    float dv = poison ? qnan : ((r == zrow) ? 0.0f : rand_sym(s, 0.8f));
                    if (!poison && r == orow && c >= kGrp && c < 2 * kGrp) dv = rand_sym(s, 0.02f);
                    d_buf[rk][size_t(r * n_used + k) * 2048u + size_t(c)] = dv;
                    if (!poison) exact[size_t(r) * 2048u + size_t(c)] += wts[rk][size_t(r * n_used + k)] * dv;
                }}
            }}
        }}
    }}

    std::vector<float> r_init(size_t(rows) * 4u * 2048u, 0.0f);
    std::vector<float> inject(size_t(rows) * 4u, 0.0f);
    std::vector<float> w_norm(4u * 2048u, 1.0f);
    for (int r = 0; r < rows; ++r) {{
        for (int ks = 0; ks < 4; ++ks) {{
            inject[size_t(r) * 4u + size_t(ks)] = (r == zrow) ? 0.0f : rand_sym(s, 1.0f);
            for (int c = 0; c < 2048; ++c)
                r_init[(size_t(r) * 4u + size_t(ks)) * 2048u + size_t(c)] = (r == zrow) ? 0.0f : rand_sym(s, 0.4f);
        }}
    }}

    std::vector<float> r_io[2] = {{r_init, r_init}};
    constexpr int64_t kTapStride = 2052;
    std::vector<float> tap_out[2] = {{std::vector<float>(size_t(rows) * size_t(kTapStride), -777.0f),
                                      std::vector<float>(size_t(rows) * size_t(kTapStride), -777.0f)}};
    std::vector<float> gr_xn[2] = {{std::vector<float>(r_init.size(), 0.0f), std::vector<float>(r_init.size(), 0.0f)}};
    std::vector<uint32_t> seg_u32[2] = {{std::vector<uint32_t>(4u * size_t(rows) * 512u, 0u), std::vector<uint32_t>(4u * size_t(rows) * 512u, 0u)}};
    std::vector<float> seg_sc[2] = {{std::vector<float>(4u * size_t(rows), 0.0f), std::vector<float>(4u * size_t(rows), 0.0f)}};
    std::vector<float> seg_gsum[2] = {{std::vector<float>(4u * size_t(rows) * kSegG, 0.0f), std::vector<float>(4u * size_t(rows) * kSegG, 0.0f)}};
    std::vector<int32_t> seg_xsum[2] = {{std::vector<int32_t>(4u * size_t(rows), 0), std::vector<int32_t>(4u * size_t(rows), 0)}};

    for (int row = 0; row < rows; ++row) {{
        CtaCtx ctx0, ctx1;
        auto run_rk = [&](int rk, CtaCtx* ctx) {{
            const int peer = 1 - rk;
            std::vector<std::thread> ths;
            ths.reserve(256);
            for (int t = 0; t < 256; ++t) {{
                ths.emplace_back([&, t]() {{
                    g_cta = ctx;
                    blockIdx = {{unsigned(row), 0, 0}};
                    threadIdx = {{unsigned(t), 0, 0}};
                    gridDim = {{unsigned(rows), 1, 1}};
                    if constexpr (FUSED_GR_PREP) {{
                        if (rk == 0) {{
                            if constexpr (IS_G64) {{
                                rank0_sim::{call_b_64}(
                                    r_io[0].data(), fo[0].data(), sg[0].data(), d_buf[0].data(),
                                    wts[0].data(), ids[0].data(), inject.data(), w_norm.data(),
                                    gr_xn[0].data(), seg_u32[0].data(), seg_sc[0].data(),
                                    seg_gsum[0].data(), seg_xsum[0].data(),
                                    inbox[peer][0].data(), inbox[peer][1].data(),
                                    inbox[0][0].data(), inbox[0][1].data(),
                                    flags[peer][0].data(), flags[peer][1].data(),
                                    flags[0][0].data(), flags[0][1].data(),
                                    &seq_arr[0], &done_arr[0], n_used, rows, eps);
                            }} else {{
                                rank0_sim::{call_b_256}(
                                    r_io[0].data(), fo[0].data(), sg[0].data(), d_buf[0].data(),
                                    wts[0].data(), ids[0].data(), inject.data(), w_norm.data(),
                                    gr_xn[0].data(), seg_u32[0].data(), seg_sc[0].data(),
                                    seg_gsum[0].data(), seg_xsum[0].data(),
                                    inbox[peer][0].data(), inbox[peer][1].data(),
                                    inbox[0][0].data(), inbox[0][1].data(),
                                    flags[peer][0].data(), flags[peer][1].data(),
                                    flags[0][0].data(), flags[0][1].data(),
                                    &seq_arr[0], &done_arr[0], n_used, rows, eps);
                            }}
                        }} else {{
                            if constexpr (IS_G64) {{
                                rank1_sim::{call_b_64}(
                                    r_io[1].data(), fo[1].data(), sg[1].data(), d_buf[1].data(),
                                    wts[1].data(), ids[1].data(), inject.data(), w_norm.data(),
                                    gr_xn[1].data(), seg_u32[1].data(), seg_sc[1].data(),
                                    seg_gsum[1].data(), seg_xsum[1].data(),
                                    inbox[peer][0].data(), inbox[peer][1].data(),
                                    inbox[1][0].data(), inbox[1][1].data(),
                                    flags[peer][0].data(), flags[peer][1].data(),
                                    flags[1][0].data(), flags[1][1].data(),
                                    &seq_arr[1], &done_arr[1], n_used, rows, eps);
                            }} else {{
                                rank1_sim::{call_b_256}(
                                    r_io[1].data(), fo[1].data(), sg[1].data(), d_buf[1].data(),
                                    wts[1].data(), ids[1].data(), inject.data(), w_norm.data(),
                                    gr_xn[1].data(), seg_u32[1].data(), seg_sc[1].data(),
                                    seg_gsum[1].data(), seg_xsum[1].data(),
                                    inbox[peer][0].data(), inbox[peer][1].data(),
                                    inbox[1][0].data(), inbox[1][1].data(),
                                    flags[peer][0].data(), flags[peer][1].data(),
                                    flags[1][0].data(), flags[1][1].data(),
                                    &seq_arr[1], &done_arr[1], n_used, rows, eps);
                            }}
                        }}
                    }} else {{
                        if (rk == 0) {{
                            if constexpr (IS_G64) {{
                                rank0_sim::{call_pm_64}(
                                    r_io[0].data(), fo[0].data(), sg[0].data(), d_buf[0].data(),
                                    wts[0].data(), ids[0].data(), inject.data(), tap_out[0].data(), kTapStride,
                                    inbox[peer][0].data(), inbox[peer][1].data(),
                                    inbox[0][0].data(), inbox[0][1].data(),
                                    flags[peer][0].data(), flags[peer][1].data(),
                                    flags[0][0].data(), flags[0][1].data(),
                                    &seq_arr[0], &done_arr[0], 2048, n_used, 4, rows);
                            }} else {{
                                rank0_sim::{call_pm_256}(
                                    r_io[0].data(), fo[0].data(), sg[0].data(), d_buf[0].data(),
                                    wts[0].data(), ids[0].data(), inject.data(), tap_out[0].data(), kTapStride,
                                    inbox[peer][0].data(), inbox[peer][1].data(),
                                    inbox[0][0].data(), inbox[0][1].data(),
                                    flags[peer][0].data(), flags[peer][1].data(),
                                    flags[0][0].data(), flags[0][1].data(),
                                    &seq_arr[0], &done_arr[0], 2048, n_used, 4, rows);
                            }}
                        }} else {{
                            if constexpr (IS_G64) {{
                                rank1_sim::{call_pm_64}(
                                    r_io[1].data(), fo[1].data(), sg[1].data(), d_buf[1].data(),
                                    wts[1].data(), ids[1].data(), inject.data(), tap_out[1].data(), kTapStride,
                                    inbox[peer][0].data(), inbox[peer][1].data(),
                                    inbox[1][0].data(), inbox[1][1].data(),
                                    flags[peer][0].data(), flags[peer][1].data(),
                                    flags[1][0].data(), flags[1][1].data(),
                                    &seq_arr[1], &done_arr[1], 2048, n_used, 4, rows);
                            }} else {{
                                rank1_sim::{call_pm_256}(
                                    r_io[1].data(), fo[1].data(), sg[1].data(), d_buf[1].data(),
                                    wts[1].data(), ids[1].data(), inject.data(), tap_out[1].data(), kTapStride,
                                    inbox[peer][0].data(), inbox[peer][1].data(),
                                    inbox[1][0].data(), inbox[1][1].data(),
                                    flags[peer][0].data(), flags[peer][1].data(),
                                    flags[1][0].data(), flags[1][1].data(),
                                    &seq_arr[1], &done_arr[1], 2048, n_used, 4, rows);
                            }}
                        }}
                    }}
                }});
            }}
            for (auto& th : ths) th.join();
        }};
        std::thread t0(run_rk, 0, &ctx0), t1(run_rk, 1, &ctx1);
        t0.join(); t1.join();
    }}

    if constexpr (FUSED_GR_PREP) {{
        if (!verify_all_outputs_bit_equal(tag, r_io[0], r_io[1], gr_xn[0], gr_xn[1],
                                          seg_u32[0], seg_u32[1], seg_sc[0], seg_sc[1],
                                          seg_gsum[0], seg_gsum[1], seg_xsum[0], seg_xsum[1])) {{
            return false;
        }}
    }} else {{
        // Verify non-null tap_out with non-2048 stride (2052): 0-ULP symmetry, exact mean_r/hc, and intact guard sentinel!
        for (int r = 0; r < rows; ++r) {{
            for (int c = 0; c < 2048; ++c) {{
                const size_t ti = size_t(r) * size_t(kTapStride) + size_t(c);
                uint32_t b0 = 0, b1 = 0;
                std::memcpy(&b0, &tap_out[0][ti], 4);
                std::memcpy(&b1, &tap_out[1][ti], 4);
                if (b0 != b1) {{
                    std::printf("FAIL[%s] tap_out rank asymmetry at r=%d c=%d\\n", tag, r, c);
                    return false;
                }}
                float mean_r = 0.0f;
                for (int ks = 0; ks < 4; ++ks) mean_r += r_io[0][(size_t(r) * 4u + size_t(ks)) * 2048u + size_t(c)];
                mean_r *= 0.25f;
                if (std::fabs(tap_out[0][ti] - mean_r) > 1e-4f) {{
                    std::printf("FAIL[%s] tap_out mismatch r=%d c=%d got=%g exp=%g\\n", tag, r, c, tap_out[0][ti], mean_r);
                    return false;
                }}
            }}
            for (int c = 2048; c < int(kTapStride); ++c) {{
                const size_t ti = size_t(r) * size_t(kTapStride) + size_t(c);
                if (tap_out[0][ti] != -777.0f || tap_out[1][ti] != -777.0f) {{
                    std::printf("FAIL[%s] tap_out guard sentinel stomped r=%d c=%d\\n", tag, r, c);
                    return false;
                }}
            }}
        }}
    }}
    std::vector<float> tot0(size_t(rows) * 2048u), tot1(size_t(rows) * 2048u);
    for (int r = 0; r < rows; ++r) {{
        const float gw = 2.0f / (1.0f + std::exp(-inject[size_t(r) * 4u] * 0.25f));
        for (int c = 0; c < 2048; ++c) {{
            const size_t ro = (size_t(r) * 4u) * 2048u + size_t(c);
            tot0[size_t(r) * 2048u + size_t(c)] = (r_io[0][ro] - r_init[ro]) / gw;
            tot1[size_t(r) * 2048u + size_t(c)] = (r_io[1][ro] - r_init[ro]) / gw;
        }}
    }}
    return check_rmse_and_symmetry(tag, rows, kGrp, tot0, tot1, exact, max_rmse, zrow, orow);
}}

int main() {{
    if (!test_plain_ar<true> ("PA_G64_R1",  1, 101u)) return 1;
    if (!test_plain_ar<true> ("PA_G64_R4",  4, 102u)) return 2;
    if (!test_plain_ar<false>("PA_G256_R4", 4, 103u)) return 3;
    if (!test_link_a_gr_prep<true> ("LA_G64_R4",  4, 201u)) return 4;
    if (!test_link_a_gr_prep<false>("LA_G256_R4", 4, 202u)) return 5;
    if (!test_link_a_gr_prep<true> ("LA_G64_R16", 16, 203u)) return 6;
    if (!test_moe_combine<true, true>  ("LB_G64_R4",  4, 301u)) return 7;
    if (!test_moe_combine<false, true> ("LB_G256_R4", 4, 302u)) return 8;
    if (!test_moe_combine<true, false> ("PM_G64_R4",  4, 401u)) return 9;
    if (!test_moe_combine<false, false>("PM_G256_R4", 4, 402u)) return 10;
    std::printf("LIVE_R19_B2C_256T_ALL_OK\\n");
    return 0;
}}
"""


def run_r3_live_256t_sim(hpp_hip: str, hip_dev: str, hip_host: str, sanitize: bool = True) -> List[Finding]:
    enum_def = extract_enum_def(hpp_hip, "SymTp2ArFmt")
    if not enum_def:
        return [Finding("R3_EXTRACT_FAIL", "SymTp2ArFmt missing")]
    specs, err = _discover_4_kernel_specs(hip_host)
    if err:
        return [Finding("R3_DISCOVER_FAIL", err)]
    root_kernels = list(dict.fromkeys(s.kernel_name for s in specs.values()))
    dev_code, derr = _extract_transitive_device_code(hip_dev, root_kernels)
    if derr:
        return [Finding("R3_EXTRACT_FAIL", derr)]
    cpp = build_r3_cpp20_harness(enum_def, dev_code, specs)

    with tempfile.TemporaryDirectory(prefix="r19_b2c_256t_") as td:
        src_p = Path(td) / "sim_256t.cpp"
        bin_p = Path(td) / "sim_256t"
        src_p.write_text(cpp)
        cmd = ["g++", "-std=c++20", "-O2", "-ffp-contract=off", "-pthread", str(src_p), "-o", str(bin_p)]
        if sanitize:
            cmd.insert(5, "-fsanitize=address,undefined")
        cp = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
        if cp.returncode != 0:
            return [Finding("R3_COMPILE_FAIL", f"g++ failed:\n{cp.stderr[:2200]}")]
        rp = subprocess.run([str(bin_p)], capture_output=True, text=True, timeout=90)
        if rp.returncode != 0 or "LIVE_R19_B2C_256T_ALL_OK" not in rp.stdout:
            return [
                Finding(
                    "R3_256T_SIM_FAIL",
                    f"rc={rp.returncode}\nout={rp.stdout[:1500]}\nerr={rp.stderr[:1500]}",
                )
            ]
    return []


# ============================================================================
# R4: Live hipcc gfx1030 ISA Hard Gates
# ============================================================================
@dataclass(frozen=True)
class IsaStats:
    vgpr: int
    sgpr: int
    vgpr_spill: int
    sgpr_spill: int
    priv: int
    lds: int
    flat_all: int
    g2_glc: int
    g4_glc: int
    v_rcp_f32: int
    v_div_fixup_f32: int


def compile_and_parse_gfx1030_isa(src_path: Path, extra_inc: Optional[List[Path]] = None) -> Tuple[Dict[str, IsaStats], str]:
    hipcc = Path("/opt/rocm/bin/hipcc")
    if not hipcc.exists():
        found = shutil.which("hipcc")
        if not found:
            return {}, "hipcc not found"
        hipcc = Path(found)

    with tempfile.TemporaryDirectory(prefix="r19_b2c_isa_") as td:
        asm_p = Path(td) / "out.s"
        cmd = [
            str(hipcc), "-O3", "-std=c++20", "--offload-arch=gfx1030",
            "-DSTRATA_USE_HIP", "-D__HIP_PLATFORM_AMD__",
            f"-I{HIP_COMPAT_INC}", f"-I{GM_SRC}", f"-I{GM_INC}", f"-I{UPSTREAM_INC}",
        ]
        for inc in (extra_inc or []):
            cmd.append(f"-I{inc}")
        cmd.extend(["-S", "--cuda-device-only", str(src_path), "-o", str(asm_p)])
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
        if p.returncode != 0:
            return {}, f"hipcc failed rc={p.returncode}:\n{p.stderr[:2200]}"
        txt = asm_p.read_text()

    meta: Dict[str, Dict[str, int]] = {}
    ym = re.search(r"amdhsa\.kernels:\s*\n(.*?)\namdhsa\.target:", txt, re.S)
    if ym:
        for blk in re.split(r"\n\s*-\s+\.", "\n" + ym.group(1))[1:]:
            blk = "." + blk
            nm = re.search(r"\.name:\s+(\S+)", blk)
            if not nm:
                continue

            def _g(k: str) -> int:
                mm = re.search(rf"\.{k}:\s+(\d+)", blk)
                return int(mm.group(1)) if mm else -1

            meta[nm.group(1)] = {
                "vgpr": _g("vgpr_count"),
                "sgpr": _g("sgpr_count"),
                "vgpr_spill": _g("vgpr_spill_count"),
                "sgpr_spill": _g("sgpr_spill_count"),
                "priv": _g("private_segment_fixed_size"),
                "lds": _g("group_segment_fixed_size"),
            }

    stats: Dict[str, IsaStats] = {}
    for m in re.finditer(r"^(_Z\S+):\s*; @\1\n(.*?)(?=\n\.Lfunc_end\d+:)", txt, re.M | re.S):
        kname, body = m.group(1), m.group(2)
        md = meta.get(kname)
        if not md:
            continue
        flat_all = len(re.findall(r"^\s*flat_(?:load|store|atomic)\w*", body, re.M))
        g2_glc = len(re.findall(r"^\s*global_load_dwordx2\b.*\bglc\b", body, re.M))
        g4_glc = len(re.findall(r"^\s*global_load_dwordx4\b.*\bglc\b", body, re.M))
        v_rcp = len(re.findall(r"^\s*v_rcp_f32\b", body, re.M))
        v_div = len(re.findall(r"^\s*v_div_fixup_f32\b", body, re.M))
        stats[kname] = IsaStats(
            vgpr=md["vgpr"],
            sgpr=md["sgpr"],
            vgpr_spill=md["vgpr_spill"],
            sgpr_spill=md["sgpr_spill"],
            priv=md["priv"],
            lds=md["lds"],
            flat_all=flat_all,
            g2_glc=g2_glc,
            g4_glc=g4_glc,
            v_rcp_f32=v_rcp,
            v_div_fixup_f32=v_div,
        )
    return stats, ""


def audit_r4_isa_stats(stats: Dict[str, IsaStats], require_legacy_fp16: bool = True) -> List[Finding]:
    findings: List[Finding] = []
    if require_legacy_fp16:
        for leg in LEGACY_FP16_KERNELS:
            if not any(leg in sym for sym in stats):
                findings.append(Finding("R4_LEGACY_FP16_ISA_MISSING", f"baseline FP16 symbol '{leg}' missing in ISA"))

    # Match all INT8 AR kernel symbols (either *_i8_* or template instantiations with 64/256 group size)
    i8_syms = [
        sym
        for sym in sorted(stats)
        if ("sym_tp2_" in sym)
        and (
            "_i8" in sym.lower()
            or "int8" in sym.lower()
            or "11SymTp2ArFmtELi1" in sym
            or "11SymTp2ArFmtELi2" in sym
        )
    ]
    if len(i8_syms) < 8:
        findings.append(
            Finding(
                "R4_I8_ISA_COUNT_LOW",
                f"expected >= 8 INT8 AR kernel instantiations (4 kernels x i8g64/i8g256), found {len(i8_syms)}: {i8_syms}",
            )
        )
        return findings

    # Check all 4 kernel families are represented in compiled ISA
    family_checks = (
        ("ATTN_GR_PREP", lambda s: "allreduce" in s and "gr_prep" in s),
        ("MOE_GR_PREP", lambda s: "moe_combine" in s and "gr_prep" in s),
        ("PLAIN_ATTN", lambda s: "allreduce" in s and "gr_prep" not in s),
        ("PLAIN_MOE", lambda s: "moe_combine" in s and "gr_prep" not in s),
    )
    for fam, pred in family_checks:
        hits = [s for s in i8_syms if pred(s)]
        if len(hits) < 2:
            findings.append(
                Finding(f"R4_FAMILY_{fam}_MISSING", f"expected >=2 (i8g64+i8g256) ISA symbols for {fam}, got {hits}")
            )

    for sym in i8_syms:
        st = stats[sym]
        is_moe = "moe_combine" in sym
        vgpr_cap = 88 if is_moe else 64
        if st.flat_all != 0:
            findings.append(Finding("R4_ISA_FLAT_LEAK", f"{sym}: flat_all={st.flat_all} != 0"))
        if st.g2_glc < 1:
            findings.append(Finding("R4_ISA_NO_G2_GLC", f"{sym}: global_load_dwordx2 glc={st.g2_glc} < 1"))
        if st.vgpr_spill != 0 or st.sgpr_spill != 0:
            findings.append(Finding("R4_ISA_SPILL", f"{sym}: vg_sp={st.vgpr_spill} sg_sp={st.sgpr_spill}"))
        if st.priv != 0:
            findings.append(Finding("R4_ISA_PRIV", f"{sym}: priv={st.priv} != 0"))
        if st.lds > 2560:
            findings.append(Finding("R4_ISA_LDS_CLIFF", f"{sym}: lds={st.lds} > 2560"))
        if st.vgpr > vgpr_cap:
            findings.append(Finding("R4_ISA_VGPR_HIGH", f"{sym}: vgpr={st.vgpr} > {vgpr_cap}"))
        if st.v_rcp_f32 > st.v_div_fixup_f32:
            findings.append(
                Finding("R4_ISA_BARE_RCPF", f"{sym}: v_rcp_f32={st.v_rcp_f32} > v_div_fixup_f32={st.v_div_fixup_f32}")
            )
    return findings


# ============================================================================
# R5: Self-Contained Clean Golden Fixture + 14-Mutant Kill Matrix
# ============================================================================
GOLDEN_HPP = r"""
#pragma once
#include <cstddef>
#include <cstdint>

namespace herd::grouped_moe {
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
enum class SymTp2ArFmt : int {
    kFp16 = 0,
    kI8G64 = 1,
    kI8G256 = 2,
};
SymTp2ArFmt sym_tp2_parse_rocm_ar_fmt_env_value(const char* v) noexcept;
SymTp2ArFmt sym_tp2_rocm_ar_fmt() noexcept;
#endif
} // namespace herd::grouped_moe
"""

GOLDEN_HIP = r"""
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#if defined(__MUSA_BUILD__) || defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
namespace herd::grouped_moe {

constexpr int kSymTp2PerRowFlagStride = 16;

#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
enum class SymTp2ArFmt : int {
    kFp16 = 0,
    kI8G64 = 1,
    kI8G256 = 2,
};

SymTp2ArFmt sym_tp2_parse_rocm_ar_fmt_env_value(const char* v) noexcept {
    if (!v || v[0] == '\0' || std::strcmp(v, "fp16") == 0) return SymTp2ArFmt::kFp16;
    if (std::strcmp(v, "i8g64") == 0) return SymTp2ArFmt::kI8G64;
    if (std::strcmp(v, "i8g256") == 0) return SymTp2ArFmt::kI8G256;
    std::fprintf(stderr,
                 "[herd-sym-tp2] FATAL: invalid HERD_ROCM_SYM_TP2_AR_FMT='%s' "
                 "(expected unset, \"\", \"fp16\", \"i8g64\", or \"i8g256\")\n",
                 v);
    std::abort();
}

SymTp2ArFmt sym_tp2_rocm_ar_fmt() noexcept {
    static const SymTp2ArFmt fmt =
        sym_tp2_parse_rocm_ar_fmt_env_value(std::getenv("HERD_ROCM_SYM_TP2_AR_FMT"));
    return fmt;
}

#if defined(__HIP_DEVICE_COMPILE__)
typedef uint32_t sym_tp2_u32x2 __attribute__((ext_vector_type(2)));
typedef sym_tp2_u32x2 __attribute__((address_space(1))) sym_tp2_u32x2_global;
typedef uint32_t __attribute__((address_space(1))) sym_tp2_u32_global;
#endif

__device__ __forceinline__ uint2 sym_tp2_ld_vol_u2(const void* raw_ptr) {
#if defined(__HIP_DEVICE_COMPILE__)
    const uint2 __attribute__((address_space(1)))* ptr =
        (const uint2 __attribute__((address_space(1)))*)(raw_ptr);
    const sym_tp2_u32x2 v = *reinterpret_cast<const volatile sym_tp2_u32x2_global*>(ptr);
    return make_uint2(v[0], v[1]);
#else
    const volatile uint32_t* vp = reinterpret_cast<const volatile uint32_t*>(raw_ptr);
    return make_uint2(vp[0], vp[1]);
#endif
}

__device__ __forceinline__ uint32_t sym_tp2_ld_vol_u32(const void* raw_ptr) {
#if defined(__HIP_DEVICE_COMPILE__)
    const uint32_t __attribute__((address_space(1)))* ptr =
        (const uint32_t __attribute__((address_space(1)))*)(raw_ptr);
    return *reinterpret_cast<const volatile sym_tp2_u32_global*>(ptr);
#else
    return *reinterpret_cast<const volatile uint32_t*>(raw_ptr);
#endif
}

__device__ __forceinline__ void sym_tp2_store_flag_rel(volatile uint32_t* pf, uint32_t seq) {
#if defined(__HIP_DEVICE_COMPILE__)
    __hip_atomic_store(const_cast<uint32_t*>(pf), seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
#else
    *pf = seq;
#endif
}

__device__ __forceinline__ void sym_tp2_wait_flag_backoff(volatile uint32_t* lf, uint32_t seq) {
#if defined(__HIP_DEVICE_COMPILE__)
    while (__hip_atomic_load(const_cast<uint32_t*>(lf), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM) < seq) {
        __builtin_amdgcn_s_sleep(1);
    }
    (void)__hip_atomic_load(const_cast<uint32_t*>(lf), __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
    __threadfence_system();
#else
    while (*lf < seq) {}
#endif
}

// 64B-aligned per-row wire stride: 512 u32 (2048 B i8 payload) + 16 u32 (64 B scales) = 528 u32 = 2112 B
constexpr size_t kSymTp2I8RowStrideU32 = 528u;

template <int GROUP_SZ>
__device__ __forceinline__ void sym_tp2_i8_pack_write(
    float4 a0, float4 a1, uint32_t* __restrict__ row_dst_u32, int tid,
    uint2& my_packed, float& my_sc) {
    static_assert(GROUP_SZ == 64 || GROUP_SZ == 256);
    float am = fmaxf(fmaxf(fmaxf(fabsf(a0.x), fabsf(a0.y)), fmaxf(fabsf(a0.z), fabsf(a0.w))),
                     fmaxf(fmaxf(fabsf(a1.x), fabsf(a1.y)), fmaxf(fabsf(a1.z), fabsf(a1.w))));
    am = fmaxf(am, __shfl_xor(am, 1, 32));
    am = fmaxf(am, __shfl_xor(am, 2, 32));
    am = fmaxf(am, __shfl_xor(am, 4, 32));
    if constexpr (GROUP_SZ == 256) {
        am = fmaxf(am, __shfl_xor(am, 8, 32));
        am = fmaxf(am, __shfl_xor(am, 16, 32));
    }
    const float raw_sc = (am > 0.0f) ? (am * (1.0f / 127.0f)) : 0.0f;
    const __half ham = (GROUP_SZ == 64) ? __float2half_rn(am) : __float2half_rn(0.0f);
    const float q_am = (GROUP_SZ == 64) ? __half2float(ham) : am;
    const float inv = (q_am > 0.0f) ? (127.0f / q_am) : 0.0f;
    auto q1 = [&](float v) -> uint32_t {
        const int qi = max(-127, min(127, __float2int_rn(v * inv)));
        return static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(qi)));
    };
    uint2 pk = make_uint2(0u, 0u);
    if (q_am > 0.0f) {
        pk.x = q1(a0.x) | (q1(a0.y) << 8) | (q1(a0.z) << 16) | (q1(a0.w) << 24);
        pk.y = q1(a1.x) | (q1(a1.y) << 8) | (q1(a1.z) << 16) | (q1(a1.w) << 24);
    }
    reinterpret_cast<uint2*>(row_dst_u32)[tid] = pk;
    my_packed = pk;
    if constexpr (GROUP_SZ == 256) {
        my_sc = raw_sc;
        if ((tid & 31) == 0) {
            uint32_t bits = 0u;
            std::memcpy(&bits, &raw_sc, sizeof(bits));
            row_dst_u32[512u + size_t(tid >> 5)] = bits;
        }
    } else {
        my_sc = q_am * (1.0f / 127.0f);
        // Pack 2 adjacent group FP16 amax values into one u32 word to align 32-bit coherent stores/loads
        const uint16_t hbits = __half_as_ushort(ham);
        const uint16_t partner = static_cast<uint16_t>(__shfl_xor(static_cast<uint32_t>(hbits), 8, 32));
        if ((tid & 15) == 0) {
            const uint32_t pair_u32 = uint32_t(hbits) | (uint32_t(partner) << 16);
            row_dst_u32[512u + size_t(tid >> 4)] = pair_u32;
        }
    }
}

template <int GROUP_SZ>
__device__ __forceinline__ void sym_tp2_i8_read_and_sum(
    uint2 my_pk, float my_sc, const uint32_t* __restrict__ row_src_u32, int tid,
    float4& tot0, float4& tot1) {
    const uint2 peer_pk = sym_tp2_ld_vol_u2(row_src_u32 + size_t(tid) * 2u);
    float peer_sc = 0.0f;
    if constexpr (GROUP_SZ == 256) {
        const uint32_t bits = sym_tp2_ld_vol_u32(row_src_u32 + 512u + size_t(tid >> 5));
        std::memcpy(&peer_sc, &bits, sizeof(peer_sc));
    } else {
        const uint32_t pair_u32 = sym_tp2_ld_vol_u32(row_src_u32 + 512u + size_t(tid >> 4));
        const uint16_t hb = ((tid & 8) == 0) ? uint16_t(pair_u32 & 0xFFFFu) : uint16_t(pair_u32 >> 16);
        peer_sc = __half2float(__ushort_as_half(hb)) * (1.0f / 127.0f);
    }
    auto u8_to_f = [](uint32_t w, int shift, float sc) -> float {
        return float(static_cast<int8_t>((w >> shift) & 0xFFu)) * sc;
    };
    tot0 = make_float4(
        u8_to_f(my_pk.x, 0, my_sc)  + u8_to_f(peer_pk.x, 0, peer_sc),
        u8_to_f(my_pk.x, 8, my_sc)  + u8_to_f(peer_pk.x, 8, peer_sc),
        u8_to_f(my_pk.x, 16, my_sc) + u8_to_f(peer_pk.x, 16, peer_sc),
        u8_to_f(my_pk.x, 24, my_sc) + u8_to_f(peer_pk.x, 24, peer_sc));
    tot1 = make_float4(
        u8_to_f(my_pk.y, 0, my_sc)  + u8_to_f(peer_pk.y, 0, peer_sc),
        u8_to_f(my_pk.y, 8, my_sc)  + u8_to_f(peer_pk.y, 8, peer_sc),
        u8_to_f(my_pk.y, 16, my_sc) + u8_to_f(peer_pk.y, 16, peer_sc),
        u8_to_f(my_pk.y, 24, my_sc) + u8_to_f(peer_pk.y, 24, peer_sc));
}

template <int G>
__device__ __forceinline__ void sym_tp2_gr_prep_stream_s8(
    float4 f0, float4 f1,
    const float* __restrict__ w_norm_ks,
    float* __restrict__ gr_xn_stream,
    uint32_t* __restrict__ seg_u32_row,
    float* __restrict__ seg_sc_out,
    float* __restrict__ seg_gsum_row,
    int32_t* __restrict__ seg_xsum_out,
    float* s_red_f, float* s_wrms, float* s_wmax, int* s_wsum,
    int tid, float eps) {
    constexpr int kSegGroups = 2048 / G;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    float ss = (f0.x * f0.x + f0.y * f0.y + f0.z * f0.z + f0.w * f0.w)
             + (f1.x * f1.x + f1.y * f1.y + f1.z * f1.z + f1.w * f1.w);
    ss += __shfl_xor(ss, 16, 32);
    ss += __shfl_xor(ss, 8, 32);
    ss += __shfl_xor(ss, 4, 32);
    ss += __shfl_xor(ss, 2, 32);
    ss += __shfl_xor(ss, 1, 32);
    if (lane == 0) s_wrms[wave] = ss;
    __syncthreads();
    float tot_ss = s_wrms[0] + s_wrms[1] + s_wrms[2] + s_wrms[3]
                 + s_wrms[4] + s_wrms[5] + s_wrms[6] + s_wrms[7];
    const float inv = rsqrtf(tot_ss * (1.0f / 2048.0f) + eps);
    const float4* wn4 = reinterpret_cast<const float4*>(w_norm_ks);
    const float4 wn0 = wn4[tid * 2];
    const float4 wn1 = wn4[tid * 2 + 1];
    const float4 x0 = make_float4(f0.x * inv * wn0.x, f0.y * inv * wn0.y, f0.z * inv * wn0.z, f0.w * inv * wn0.w);
    const float4 x1 = make_float4(f1.x * inv * wn1.x, f1.y * inv * wn1.y, f1.z * inv * wn1.z, f1.w * inv * wn1.w);
    float4* xn4 = reinterpret_cast<float4*>(gr_xn_stream);
    xn4[tid * 2] = x0;
    xn4[tid * 2 + 1] = x1;
    float am = fmaxf(fmaxf(fmaxf(fabsf(x0.x), fabsf(x0.y)), fmaxf(fabsf(x0.z), fabsf(x0.w))),
                     fmaxf(fmaxf(fabsf(x1.x), fabsf(x1.y)), fmaxf(fabsf(x1.z), fabsf(x1.w))));
    am = fmaxf(am, __shfl_xor(am, 16, 32));
    am = fmaxf(am, __shfl_xor(am, 8, 32));
    am = fmaxf(am, __shfl_xor(am, 4, 32));
    am = fmaxf(am, __shfl_xor(am, 2, 32));
    am = fmaxf(am, __shfl_xor(am, 1, 32));
    if (lane == 0) s_wmax[wave] = am;
    __syncthreads();
    float row_amax = fmaxf(fmaxf(fmaxf(s_wmax[0], s_wmax[1]), fmaxf(s_wmax[2], s_wmax[3])),
                           fmaxf(fmaxf(s_wmax[4], s_wmax[5]), fmaxf(s_wmax[6], s_wmax[7])));
    const float xsc = (row_amax > 0.0f) ? (row_amax * (1.0f / 127.0f)) : 0.0f;
    const float qinv = (row_amax > 0.0f) ? (127.0f / row_amax) : 0.0f;
    int qs = 0;
    if (row_amax > 0.0f) {
        auto q1 = [&](float v) -> int { return max(-127, min(127, __float2int_rn(v * qinv))); };
        int q0 = q1(x0.x), q1v = q1(x0.y), q2 = q1(x0.z), q3 = q1(x0.w);
        int q4 = q1(x1.x), q5 = q1(x1.y), q6 = q1(x1.z), q7 = q1(x1.w);
        seg_u32_row[tid * 2] = uint32_t(q0 + 128) | (uint32_t(q1v + 128) << 8)
                             | (uint32_t(q2 + 128) << 16) | (uint32_t(q3 + 128) << 24);
        seg_u32_row[tid * 2 + 1] = uint32_t(q4 + 128) | (uint32_t(q5 + 128) << 8)
                                 | (uint32_t(q6 + 128) << 16) | (uint32_t(q7 + 128) << 24);
        qs = (q0 + q1v + q2 + q3) + (q4 + q5 + q6 + q7);
    } else {
        seg_u32_row[tid * 2] = 0x80808080u;
        seg_u32_row[tid * 2 + 1] = 0x80808080u;
    }
    int gq = qs;
    gq += __shfl_xor(gq, 1, 32);
    gq += __shfl_xor(gq, 2, 32);
    gq += __shfl_xor(gq, 4, 32);
    if constexpr (G == 64) {
        if ((lane & 7) == 0) seg_gsum_row[wave * 4 + (lane >> 3)] = float(gq) * 0.25f;
        gq += __shfl_xor(gq, 8, 32);
        gq += __shfl_xor(gq, 16, 32);
    } else {
        gq += __shfl_xor(gq, 8, 32);
        if ((lane & 15) == 0) seg_gsum_row[wave * 2 + (lane >> 4)] = float(gq) * 0.25f;
        gq += __shfl_xor(gq, 16, 32);
    }
    if (lane == 0) s_wsum[wave] = gq;
    __syncthreads();
    if (tid == 0) {
        *seg_sc_out = xsc;
        *seg_xsum_out = s_wsum[0] + s_wsum[1] + s_wsum[2] + s_wsum[3]
                      + s_wsum[4] + s_wsum[5] + s_wsum[6] + s_wsum[7];
    }
    (void)s_red_f;
    (void)kSegGroups;
}

// Legacy FP16 stubs for ISA gate preservation
__global__ void __launch_bounds__(256, 4) sym_tp2_allreduce_perrow_fp16_kernel(float* x) { if (threadIdx.x == 0) x[0] = 0.0f; }
__global__ void __launch_bounds__(256, 4) sym_tp2_moe_combine_ar_gr_write_perrow_fp16_kernel(float* x) { if (threadIdx.x == 0) x[0] = 0.0f; }
template <int G> __global__ void __launch_bounds__(256, 2) sym_tp2_allreduce_perrow_fp16_gr_prep_kernel(float* x) { if (threadIdx.x == 0) x[0] = float(G); }
template <int G> __global__ void __launch_bounds__(256, 2) sym_tp2_moe_combine_ar_gr_write_perrow_fp16_gr_prep_kernel(float* x) { if (threadIdx.x == 0) x[0] = float(G); }

// 4 INT8 AR Kernels (templated on GROUP_SZ in {64, 256})
template <int GROUP_SZ>
__global__ void __launch_bounds__(256, 4)
sym_tp2_allreduce_perrow_i8_kernel(float* __restrict__ buf,
                                   float* __restrict__ peer_inbox0, float* __restrict__ peer_inbox1,
                                   const float* __restrict__ local_inbox0, const float* __restrict__ local_inbox1,
                                   volatile uint32_t* peer_flag0, volatile uint32_t* peer_flag1,
                                   volatile uint32_t* local_flag0, volatile uint32_t* local_flag1,
                                   uint32_t* __restrict__ local_seq, uint32_t* __restrict__ local_done_cnt,
                                   int n_vec8, int rows) {
    const int row = int(blockIdx.x);
    if (row >= rows || n_vec8 != 256) return;
    const int tid = int(threadIdx.x);
    const uint32_t seq = (*local_seq) + 1u;
    const uint32_t slot = (seq - 1u) & 1u;
    uint32_t* dst_row = reinterpret_cast<uint32_t*>(slot ? peer_inbox1 : peer_inbox0) + size_t(row) * kSymTp2I8RowStrideU32;
    const uint32_t* src_row = reinterpret_cast<const uint32_t*>(slot ? local_inbox1 : local_inbox0) + size_t(row) * kSymTp2I8RowStrideU32;
    float4* io = reinterpret_cast<float4*>(buf) + size_t(row) * 512u;
    const float4 a0 = io[tid * 2];
    const float4 a1 = io[tid * 2 + 1];
    uint2 my_pk; float my_sc;
    sym_tp2_i8_pack_write<GROUP_SZ>(a0, a1, dst_row, tid, my_pk, my_sc);
    __threadfence_system();
    __syncthreads();
    if (tid == 0) {
        const size_t f_off = size_t(row) * size_t(kSymTp2PerRowFlagStride);
        sym_tp2_store_flag_rel((slot ? peer_flag1 : peer_flag0) + f_off, seq);
        sym_tp2_wait_flag_backoff((slot ? local_flag1 : local_flag0) + f_off, seq);
    }
    __syncthreads();
    float4 tot0, tot1;
    sym_tp2_i8_read_and_sum<GROUP_SZ>(my_pk, my_sc, src_row, tid, tot0, tot1);
    io[tid * 2] = tot0;
    io[tid * 2 + 1] = tot1;
    __syncthreads();
    if (tid == 0) {
        if (rows == 1) *local_seq = seq;
        else if (atomicAdd(local_done_cnt, 1u) == uint32_t(rows - 1)) { *local_done_cnt = 0u; *local_seq = seq; }
    }
}

template <int GROUP_SZ>
__global__ void __launch_bounds__(256, 4)
sym_tp2_moe_combine_ar_gr_write_perrow_i8_kernel(
    float* __restrict__ r_io, const float* __restrict__ fo_partial, const float* __restrict__ sg,
    const float* __restrict__ d_buf, const float* __restrict__ wts, const int32_t* __restrict__ ids,
    const float* __restrict__ inject, float* __restrict__ tap_out, int64_t tap_stride,
    float* __restrict__ peer_inbox0, float* __restrict__ peer_inbox1,
    const float* __restrict__ local_inbox0, const float* __restrict__ local_inbox1,
    volatile uint32_t* peer_flag0, volatile uint32_t* peer_flag1,
    volatile uint32_t* local_flag0, volatile uint32_t* local_flag1,
    uint32_t* __restrict__ local_seq, uint32_t* __restrict__ local_done_cnt,
    int n_embd, int n_used, int hc, int rows) {
    const int row = int(blockIdx.x);
    if (row >= rows || n_embd != 2048) return;
    const int tid = int(threadIdx.x);
    const uint32_t seq = (*local_seq) + 1u;
    const uint32_t slot = (seq - 1u) & 1u;
    uint32_t* dst_row = reinterpret_cast<uint32_t*>(slot ? peer_inbox1 : peer_inbox0) + size_t(row) * kSymTp2I8RowStrideU32;
    const uint32_t* src_row = reinterpret_cast<const uint32_t*>(slot ? local_inbox1 : local_inbox0) + size_t(row) * kSymTp2I8RowStrideU32;
    const float4* fo4 = reinterpret_cast<const float4*>(fo_partial) + size_t(row) * 512u;
    const float4* d4 = reinterpret_cast<const float4*>(d_buf);
    const float gate = 1.0f / (1.0f + __expf(-sg[row]));
    float4 fp0 = fo4[tid * 2], fp1 = fo4[tid * 2 + 1];
    float a0x = fp0.x * gate, a0y = fp0.y * gate, a0z = fp0.z * gate, a0w = fp0.w * gate;
    float a1x = fp1.x * gate, a1y = fp1.y * gate, a1z = fp1.z * gate, a1w = fp1.w * gate;
    const int32_t* row_ids = ids + size_t(row) * size_t(n_used);
    const float* row_wts = wts + size_t(row) * size_t(n_used);
    for (int k = 0; k < n_used; ++k) {
        if (row_ids[k] >= 0) {
            const float w = row_wts[k];
            const size_t base4 = size_t(row * n_used + k) * 512u;
            const float4 dv0 = d4[base4 + size_t(tid * 2)];
            const float4 dv1 = d4[base4 + size_t(tid * 2 + 1)];
            a0x = fmaf(w, dv0.x, a0x); a0y = fmaf(w, dv0.y, a0y); a0z = fmaf(w, dv0.z, a0z); a0w = fmaf(w, dv0.w, a0w);
            a1x = fmaf(w, dv1.x, a1x); a1y = fmaf(w, dv1.y, a1y); a1z = fmaf(w, dv1.z, a1z); a1w = fmaf(w, dv1.w, a1w);
        }
    }
    uint2 my_pk; float my_sc;
    sym_tp2_i8_pack_write<GROUP_SZ>(make_float4(a0x, a0y, a0z, a0w), make_float4(a1x, a1y, a1z, a1w),
                                    dst_row, tid, my_pk, my_sc);
    __threadfence_system();
    __syncthreads();
    if (tid == 0) {
        const size_t f_off = size_t(row) * size_t(kSymTp2PerRowFlagStride);
        sym_tp2_store_flag_rel((slot ? peer_flag1 : peer_flag0) + f_off, seq);
        sym_tp2_wait_flag_backoff((slot ? local_flag1 : local_flag0) + f_off, seq);
    }
    __syncthreads();
    float4 tot0, tot1;
    sym_tp2_i8_read_and_sum<GROUP_SZ>(my_pk, my_sc, src_row, tid, tot0, tot1);
    const float* inj_row = inject + size_t(row) * size_t(hc);
    const float inv_hc = 1.0f / float(hc);
    float m0x = 0.0f, m0y = 0.0f, m0z = 0.0f, m0w = 0.0f;
    float m1x = 0.0f, m1y = 0.0f, m1z = 0.0f, m1w = 0.0f;
    for (int ks = 0; ks < hc; ++ks) {
        const float gw = 2.0f / (1.0f + __expf(-inj_row[ks] * inv_hc));
        float4* r4 = reinterpret_cast<float4*>(r_io + (size_t(row) * size_t(hc) + size_t(ks)) * 2048u);
        float4 r0 = r4[tid * 2], r1 = r4[tid * 2 + 1];
        float4 nv0 = make_float4(fmaf(tot0.x, gw, r0.x), fmaf(tot0.y, gw, r0.y), fmaf(tot0.z, gw, r0.z), fmaf(tot0.w, gw, r0.w));
        float4 nv1 = make_float4(fmaf(tot1.x, gw, r1.x), fmaf(tot1.y, gw, r1.y), fmaf(tot1.z, gw, r1.z), fmaf(tot1.w, gw, r1.w));
        r4[tid * 2] = nv0;
        r4[tid * 2 + 1] = nv1;
        m0x += nv0.x; m0y += nv0.y; m0z += nv0.z; m0w += nv0.w;
        m1x += nv1.x; m1y += nv1.y; m1z += nv1.z; m1w += nv1.w;
    }
    if (tap_out) {
        float* dst0 = tap_out + size_t(row) * size_t(tap_stride) + size_t(tid) * 8u;
        dst0[0] = m0x * inv_hc; dst0[1] = m0y * inv_hc; dst0[2] = m0z * inv_hc; dst0[3] = m0w * inv_hc;
        dst0[4] = m1x * inv_hc; dst0[5] = m1y * inv_hc; dst0[6] = m1z * inv_hc; dst0[7] = m1w * inv_hc;
    }
    __syncthreads();
    if (tid == 0) {
        if (rows == 1) *local_seq = seq;
        else if (atomicAdd(local_done_cnt, 1u) == uint32_t(rows - 1)) { *local_done_cnt = 0u; *local_seq = seq; }
    }
}

template <int G, int GROUP_SZ>
__global__ void __launch_bounds__(256, 2)
sym_tp2_allreduce_perrow_i8_gr_prep_kernel(
    float* __restrict__ r_io, const float* __restrict__ block_out, const float* __restrict__ prev_inj,
    const float* __restrict__ w_norm, float* __restrict__ gr_xn,
    uint32_t* __restrict__ seg_u32, float* __restrict__ seg_sc,
    float* __restrict__ seg_gsum, int32_t* __restrict__ seg_xsum,
    float* __restrict__ peer_inbox0, float* __restrict__ peer_inbox1,
    const float* __restrict__ local_inbox0, const float* __restrict__ local_inbox1,
    volatile uint32_t* peer_flag0, volatile uint32_t* peer_flag1,
    volatile uint32_t* local_flag0, volatile uint32_t* local_flag1,
    uint32_t* __restrict__ local_seq, uint32_t* __restrict__ local_done_cnt,
    int rows, float eps) {
    constexpr int kSegGroups = 2048 / G;
    const int row = int(blockIdx.x);
    if (row >= rows) return;
    const int tid = int(threadIdx.x);
    __shared__ float s_red_f[512];
    __shared__ float s_wrms[16];
    __shared__ float s_wmax[8];
    __shared__ int s_wsum[8];
    const uint32_t seq = (*local_seq) + 1u;
    const uint32_t slot = (seq - 1u) & 1u;
    uint32_t* dst_row = reinterpret_cast<uint32_t*>(slot ? peer_inbox1 : peer_inbox0) + size_t(row) * kSymTp2I8RowStrideU32;
    const uint32_t* src_row = reinterpret_cast<const uint32_t*>(slot ? local_inbox1 : local_inbox0) + size_t(row) * kSymTp2I8RowStrideU32;
    const float4* bo4 = reinterpret_cast<const float4*>(block_out) + size_t(row) * 512u;
    uint2 my_pk; float my_sc;
    sym_tp2_i8_pack_write<GROUP_SZ>(bo4[tid * 2], bo4[tid * 2 + 1], dst_row, tid, my_pk, my_sc);
    __threadfence_system();
    __syncthreads();
    if (tid == 0) {
        const size_t f_off = size_t(row) * size_t(kSymTp2PerRowFlagStride);
        sym_tp2_store_flag_rel((slot ? peer_flag1 : peer_flag0) + f_off, seq);
        sym_tp2_wait_flag_backoff((slot ? local_flag1 : local_flag0) + f_off, seq);
    }
    __syncthreads();
    float4 tot0, tot1;
    sym_tp2_i8_read_and_sum<GROUP_SZ>(my_pk, my_sc, src_row, tid, tot0, tot1);
    const float* inj_row = prev_inj + size_t(row) * 4u;
#pragma unroll 1
    for (int ks = 0; ks < 4; ++ks) {
        const float gw = 2.0f / (1.0f + __expf(-inj_row[ks] * 0.25f));
        const size_t stream_off = (size_t(row) * 4u + size_t(ks)) * 2048u;
        float4* r4 = reinterpret_cast<float4*>(r_io + stream_off);
        const float4 r0 = r4[tid * 2], r1 = r4[tid * 2 + 1];
        const float4 f0 = make_float4(fmaf(tot0.x, gw, r0.x), fmaf(tot0.y, gw, r0.y), fmaf(tot0.z, gw, r0.z), fmaf(tot0.w, gw, r0.w));
        const float4 f1 = make_float4(fmaf(tot1.x, gw, r1.x), fmaf(tot1.y, gw, r1.y), fmaf(tot1.z, gw, r1.z), fmaf(tot1.w, gw, r1.w));
        r4[tid * 2] = f0; r4[tid * 2 + 1] = f1;
        const size_t seg_idx = size_t(ks) * size_t(rows) + size_t(row);
        sym_tp2_gr_prep_stream_s8<G>(
            f0, f1, w_norm + size_t(ks) * 2048u, gr_xn + stream_off,
            seg_u32 + seg_idx * 512u, seg_sc + seg_idx, seg_gsum + seg_idx * size_t(kSegGroups),
            seg_xsum + seg_idx, s_red_f, s_wrms, s_wmax, s_wsum, tid, eps);
    }
    if (tid == 0) {
        if (rows == 1) *local_seq = seq;
        else if (atomicAdd(local_done_cnt, 1u) == uint32_t(rows - 1)) { *local_done_cnt = 0u; *local_seq = seq; }
    }
}

template <int G, int GROUP_SZ>
__global__ void __launch_bounds__(256, 2)
sym_tp2_moe_combine_ar_gr_write_perrow_i8_gr_prep_kernel(
    float* __restrict__ r_io, const float* __restrict__ fo_partial, const float* __restrict__ sg,
    const float* __restrict__ d_buf, const float* __restrict__ wts, const int32_t* __restrict__ ids,
    const float* __restrict__ inject, const float* __restrict__ w_norm, float* __restrict__ gr_xn,
    uint32_t* __restrict__ seg_u32, float* __restrict__ seg_sc,
    float* __restrict__ seg_gsum, int32_t* __restrict__ seg_xsum,
    float* __restrict__ peer_inbox0, float* __restrict__ peer_inbox1,
    const float* __restrict__ local_inbox0, const float* __restrict__ local_inbox1,
    volatile uint32_t* peer_flag0, volatile uint32_t* peer_flag1,
    volatile uint32_t* local_flag0, volatile uint32_t* local_flag1,
    uint32_t* __restrict__ local_seq, uint32_t* __restrict__ local_done_cnt,
    int n_used, int rows, float eps) {
    constexpr int kSegGroups = 2048 / G;
    const int row = int(blockIdx.x);
    if (row >= rows) return;
    const int tid = int(threadIdx.x);
    __shared__ float s_red_f[512];
    __shared__ float s_wrms[16];
    __shared__ float s_wmax[8];
    __shared__ int s_wsum[8];
    const uint32_t seq = (*local_seq) + 1u;
    const uint32_t slot = (seq - 1u) & 1u;
    uint32_t* dst_row = reinterpret_cast<uint32_t*>(slot ? peer_inbox1 : peer_inbox0) + size_t(row) * kSymTp2I8RowStrideU32;
    const uint32_t* src_row = reinterpret_cast<const uint32_t*>(slot ? local_inbox1 : local_inbox0) + size_t(row) * kSymTp2I8RowStrideU32;
    const float4* fo4 = reinterpret_cast<const float4*>(fo_partial) + size_t(row) * 512u;
    const float4* d4 = reinterpret_cast<const float4*>(d_buf);
    const float gate = 1.0f / (1.0f + __expf(-sg[row]));
    float4 fp0 = fo4[tid * 2], fp1 = fo4[tid * 2 + 1];
    float a0x = fp0.x * gate, a0y = fp0.y * gate, a0z = fp0.z * gate, a0w = fp0.w * gate;
    float a1x = fp1.x * gate, a1y = fp1.y * gate, a1z = fp1.z * gate, a1w = fp1.w * gate;
    const int32_t* row_ids = ids + size_t(row) * size_t(n_used);
    const float* row_wts = wts + size_t(row) * size_t(n_used);
    for (int k = 0; k < n_used; ++k) {
        if (row_ids[k] >= 0) {
            const float w = row_wts[k];
            const size_t base4 = size_t(row * n_used + k) * 512u;
            const float4 dv0 = d4[base4 + size_t(tid * 2)];
            const float4 dv1 = d4[base4 + size_t(tid * 2 + 1)];
            a0x = fmaf(w, dv0.x, a0x); a0y = fmaf(w, dv0.y, a0y); a0z = fmaf(w, dv0.z, a0z); a0w = fmaf(w, dv0.w, a0w);
            a1x = fmaf(w, dv1.x, a1x); a1y = fmaf(w, dv1.y, a1y); a1z = fmaf(w, dv1.z, a1z); a1w = fmaf(w, dv1.w, a1w);
        }
    }
    uint2 my_pk; float my_sc;
    sym_tp2_i8_pack_write<GROUP_SZ>(make_float4(a0x, a0y, a0z, a0w), make_float4(a1x, a1y, a1z, a1w),
                                    dst_row, tid, my_pk, my_sc);
    __threadfence_system();
    __syncthreads();
    if (tid == 0) {
        const size_t f_off = size_t(row) * size_t(kSymTp2PerRowFlagStride);
        sym_tp2_store_flag_rel((slot ? peer_flag1 : peer_flag0) + f_off, seq);
        sym_tp2_wait_flag_backoff((slot ? local_flag1 : local_flag0) + f_off, seq);
    }
    __syncthreads();
    float4 tot0, tot1;
    sym_tp2_i8_read_and_sum<GROUP_SZ>(my_pk, my_sc, src_row, tid, tot0, tot1);
    const float* inj_row = inject + size_t(row) * 4u;
#pragma unroll 1
    for (int ks = 0; ks < 4; ++ks) {
        const float gw = 2.0f / (1.0f + __expf(-inj_row[ks] * 0.25f));
        const size_t stream_off = (size_t(row) * 4u + size_t(ks)) * 2048u;
        float4* r4 = reinterpret_cast<float4*>(r_io + stream_off);
        const float4 r0 = r4[tid * 2], r1 = r4[tid * 2 + 1];
        const float4 f0 = make_float4(fmaf(tot0.x, gw, r0.x), fmaf(tot0.y, gw, r0.y), fmaf(tot0.z, gw, r0.z), fmaf(tot0.w, gw, r0.w));
        const float4 f1 = make_float4(fmaf(tot1.x, gw, r1.x), fmaf(tot1.y, gw, r1.y), fmaf(tot1.z, gw, r1.z), fmaf(tot1.w, gw, r1.w));
        r4[tid * 2] = f0; r4[tid * 2 + 1] = f1;
        const size_t seg_idx = size_t(ks) * size_t(rows) + size_t(row);
        sym_tp2_gr_prep_stream_s8<G>(
            f0, f1, w_norm + size_t(ks) * 2048u, gr_xn + stream_off,
            seg_u32 + seg_idx * 512u, seg_sc + seg_idx, seg_gsum + seg_idx * size_t(kSegGroups),
            seg_xsum + seg_idx, s_red_f, s_wrms, s_wmax, s_wsum, tid, eps);
    }
    if (tid == 0) {
        if (rows == 1) *local_seq = seq;
        else if (atomicAdd(local_done_cnt, 1u) == uint32_t(rows - 1)) { *local_done_cnt = 0u; *local_seq = seq; }
    }
}

// 4 Host launchers exercising all 4 families + forcing hipcc template instantiation
bool sym_tp2_allreduce_f32_inplace(float* buf, float* p0, float* p1, const float* l0, const float* l1,
                                   volatile uint32_t* pf0, volatile uint32_t* pf1, volatile uint32_t* lf0, volatile uint32_t* lf1,
                                   uint32_t* seq, uint32_t* done, int rows, hipStream_t st) noexcept {
    const auto fmt = sym_tp2_rocm_ar_fmt();
    if (fmt == SymTp2ArFmt::kI8G64) {
        sym_tp2_allreduce_perrow_i8_kernel<64><<<unsigned(rows), 256u, 0, st>>>(buf, p0, p1, l0, l1, pf0, pf1, lf0, lf1, seq, done, 256, rows);
    } else if (fmt == SymTp2ArFmt::kI8G256) {
        sym_tp2_allreduce_perrow_i8_kernel<256><<<unsigned(rows), 256u, 0, st>>>(buf, p0, p1, l0, l1, pf0, pf1, lf0, lf1, seq, done, 256, rows);
    } else {
        sym_tp2_allreduce_perrow_fp16_kernel<<<1u, 256u, 0, st>>>(buf);
    }
    return true;
}

bool sym_tp2_moe_combine_allreduce_gr_write(float* r_io, const float* fo, const float* sg, const float* d_buf,
                                            const float* wts, const int32_t* ids, const float* inject,
                                            float* p0, float* p1, const float* l0, const float* l1,
                                            volatile uint32_t* pf0, volatile uint32_t* pf1, volatile uint32_t* lf0, volatile uint32_t* lf1,
                                            uint32_t* seq, uint32_t* done, int n_used, int rows, hipStream_t st) noexcept {
    const auto fmt = sym_tp2_rocm_ar_fmt();
    if (fmt == SymTp2ArFmt::kI8G64) {
        sym_tp2_moe_combine_ar_gr_write_perrow_i8_kernel<64><<<unsigned(rows), 256u, 0, st>>>(r_io, fo, sg, d_buf, wts, ids, inject, nullptr, 0, p0, p1, l0, l1, pf0, pf1, lf0, lf1, seq, done, 2048, n_used, 4, rows);
    } else if (fmt == SymTp2ArFmt::kI8G256) {
        sym_tp2_moe_combine_ar_gr_write_perrow_i8_kernel<256><<<unsigned(rows), 256u, 0, st>>>(r_io, fo, sg, d_buf, wts, ids, inject, nullptr, 0, p0, p1, l0, l1, pf0, pf1, lf0, lf1, seq, done, 2048, n_used, 4, rows);
    } else {
        sym_tp2_moe_combine_ar_gr_write_perrow_fp16_kernel<<<1u, 256u, 0, st>>>(r_io);
    }
    return true;
}

bool sym_tp2_allreduce_gr_prep_f32(float* r_io, const float* bo, const float* inj, const float* wn, float* xn,
                                   uint32_t* u32, float* sc, float* gs, int32_t* xs,
                                   float* p0, float* p1, const float* l0, const float* l1,
                                   volatile uint32_t* pf0, volatile uint32_t* pf1, volatile uint32_t* lf0, volatile uint32_t* lf1,
                                   uint32_t* seq, uint32_t* done, int rows, float eps, hipStream_t st) noexcept {
    const auto fmt = sym_tp2_rocm_ar_fmt();
    if (fmt == SymTp2ArFmt::kI8G64) {
        sym_tp2_allreduce_perrow_i8_gr_prep_kernel<128, 64><<<unsigned(rows), 256u, 0, st>>>(r_io, bo, inj, wn, xn, u32, sc, gs, xs, p0, p1, l0, l1, pf0, pf1, lf0, lf1, seq, done, rows, eps);
    } else if (fmt == SymTp2ArFmt::kI8G256) {
        sym_tp2_allreduce_perrow_i8_gr_prep_kernel<128, 256><<<unsigned(rows), 256u, 0, st>>>(r_io, bo, inj, wn, xn, u32, sc, gs, xs, p0, p1, l0, l1, pf0, pf1, lf0, lf1, seq, done, rows, eps);
    } else {
        sym_tp2_allreduce_perrow_fp16_gr_prep_kernel<128><<<1u, 256u, 0, st>>>(r_io);
    }
    return true;
}

bool sym_tp2_moe_combine_ar_gr_prep(float* r_io, const float* fo, const float* sg, const float* d_buf,
                                    const float* wts, const int32_t* ids, const float* inj, const float* wn, float* xn,
                                    uint32_t* u32, float* sc, float* gs, int32_t* xs,
                                    float* p0, float* p1, const float* l0, const float* l1,
                                    volatile uint32_t* pf0, volatile uint32_t* pf1, volatile uint32_t* lf0, volatile uint32_t* lf1,
                                    uint32_t* seq, uint32_t* done, int n_used, int rows, float eps, hipStream_t st) noexcept {
    const auto fmt = sym_tp2_rocm_ar_fmt();
    if (fmt == SymTp2ArFmt::kI8G64) {
        sym_tp2_moe_combine_ar_gr_write_perrow_i8_gr_prep_kernel<128, 64><<<unsigned(rows), 256u, 0, st>>>(r_io, fo, sg, d_buf, wts, ids, inj, wn, xn, u32, sc, gs, xs, p0, p1, l0, l1, pf0, pf1, lf0, lf1, seq, done, n_used, rows, eps);
    } else if (fmt == SymTp2ArFmt::kI8G256) {
        sym_tp2_moe_combine_ar_gr_write_perrow_i8_gr_prep_kernel<128, 256><<<unsigned(rows), 256u, 0, st>>>(r_io, fo, sg, d_buf, wts, ids, inj, wn, xn, u32, sc, gs, xs, p0, p1, l0, l1, pf0, pf1, lf0, lf1, seq, done, n_used, rows, eps);
    } else {
        sym_tp2_moe_combine_ar_gr_write_perrow_fp16_gr_prep_kernel<128><<<1u, 256u, 0, st>>>(r_io);
    }
    return true;
}
#endif
} // namespace herd::grouped_moe
#endif
"""


def _sub_once(src: str, old: str, new: str, tag: str) -> str:
    assert old in src, f"mutant {tag} anchor not found: {old!r}"
    return src.replace(old, new, 1)


# ============================================================================
# UnitTest Suite
# ============================================================================
class TestWaveR19B2cInt8Ar(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.hpp_src = SRC_SYM_TP2_HPP.read_text()
        cls.hip_src = SRC_SYM_TP2_HIP.read_text()

    def test_00_cct_table_integrity(self) -> None:
        """{R1..R5}: Verify CCT subset table covers all 5 ordered requirements cleanly."""
        seen = set()
        for name, reqs, desc in CCT_SPEC_TABLE:
            self.assertTrue(name and desc)
            self.assertEqual(tuple(r for r in ORDERED_REQS if r in reqs), reqs, f"{name} out of order")
            seen.update(reqs)
        self.assertEqual(seen, set(ORDERED_REQS))

    def test_01_r1_4mode_isolation_and_live_12coord_env(self) -> None:
        """{R1}: 4-mode preprocess, MUSA zero-leakage & live g++ 12-coord HERD_ROCM_SYM_TP2_AR_FMT probe."""
        f1, views = audit_r1_4mode_and_isolation(self.hpp_src, self.hip_src)
        self.assertEqual(f1, [], f"R1 static/4-mode failed: {f1}")
        f_env = run_r1_live_env_probes(views["HIP_CXX_HOST"][0], views["HIP_CXX_HOST"][1])
        self.assertEqual(f_env, [], f"R1 live 12-coord env probe failed: {f_env}")

    def test_02_r2_4kernel_coverage_coherent_and_zero_extra_barrier(self) -> None:
        """{R1, R2}: All 4 hot-path AR launchers, address_space(1) u2 coherent loads, 0-extra-barrier & fence ordering."""
        f1, views = audit_r1_4mode_and_isolation(self.hpp_src, self.hip_src)
        self.assertEqual(f1, [], f"R1 failed: {f1}")
        f2 = audit_r2_wire_and_coherent_contract(views["HIP_DEVICE"][1], views["HIP_CXX_HOST"][1])
        self.assertEqual(f2, [], f"R2 wire/coherent/barrier contract failed: {f2}")

    def test_03_r3_live_256t_dual_rank_symmetry_and_accuracy(self) -> None:
        """{R1, R2, R3}: Live dual-rank 256T ASan+UBSan execution (0-ULP symmetry, RMSE, 100x outlier isolation, zero-group, eid<0 NaN)."""
        f1, views = audit_r1_4mode_and_isolation(self.hpp_src, self.hip_src)
        self.assertEqual(f1, [], f"R1 failed: {f1}")
        f3 = run_r3_live_256t_sim(views["HIP_CXX_HOST"][0], views["HIP_DEVICE"][1], views["HIP_CXX_HOST"][1], sanitize=True)
        self.assertEqual(f3, [], f"R3 live 256T dual-rank simulation failed: {f3}")

    def test_04_r4_live_gfx1030_isa_hard_gates(self) -> None:
        """{R1, R2, R4}: Live hipcc gfx1030 ISA gates (flat=0, global_load_dwordx2 glc>=1, sp=0, priv=0, lds<=2560, vgpr caps)."""
        stats, err = compile_and_parse_gfx1030_isa(SRC_SYM_TP2_HIP)
        self.assertEqual(err, "", f"R4 hipcc compile failed: {err}")
        f4 = audit_r4_isa_stats(stats, require_legacy_fp16=True)
        self.assertEqual(f4, [], f"R4 gfx1030 ISA hard gates failed: {f4}")

    def test_05_r5_golden_zero_fp_and_16_mutant_kill_matrix(self) -> None:
        """{R1..R5}: 0 FP on clean golden fixture + 16/16 static/env/256T-runtime/gfx1030-ISA mutant kills."""
        # 1. Verify 0 FP on clean golden fixture across all 4 engines (static + env + 256T + ISA)
        gf1, gviews = audit_r1_4mode_and_isolation(GOLDEN_HPP, GOLDEN_HIP)
        self.assertEqual(gf1, [], f"Golden R1 FP: {gf1}")
        gf_env = run_r1_live_env_probes(gviews["HIP_CXX_HOST"][0], gviews["HIP_CXX_HOST"][1])
        self.assertEqual(gf_env, [], f"Golden R1 env FP: {gf_env}")
        gf2 = audit_r2_wire_and_coherent_contract(gviews["HIP_DEVICE"][1], gviews["HIP_CXX_HOST"][1])
        self.assertEqual(gf2, [], f"Golden R2 FP: {gf2}")
        gf3 = run_r3_live_256t_sim(
            gviews["HIP_CXX_HOST"][0], gviews["HIP_DEVICE"][1], gviews["HIP_CXX_HOST"][1], sanitize=True
        )
        self.assertEqual(gf3, [], f"Golden R3 256T FP: {gf3}")
        with tempfile.TemporaryDirectory(prefix="r19_b2c_gold_isa_") as td:
            gp = Path(td) / "golden_sym_tp2.hip"
            gp.write_text(GOLDEN_HIP)
            gstats, gerr = compile_and_parse_gfx1030_isa(gp)
            self.assertEqual(gerr, "", f"Golden ISA compile failed: {gerr}")
            gf4 = audit_r4_isa_stats(gstats, require_legacy_fp16=True)
            self.assertEqual(gf4, [], f"Golden R4 ISA FP: {gf4}")

        # 2. 14 single-fault adversarial mutants (7 static/env + 5 live 256T runtime + 2 live ISA/barrier)
        #    (name, kind, mutator(hpp, hip)->(hpp, hip), expected_rule_prefix)
        mutants: Sequence[Tuple[str, str, Callable[[str, str], Tuple[str, str]], str]] = (
            (
                "M01_ENV_DEFAULT_NOT_FP16",
                "env",
                lambda h, c: (
                    h,
                    _sub_once(
                        c,
                        "if (!v || v[0] == '\\0' || std::strcmp(v, \"fp16\") == 0) return SymTp2ArFmt::kFp16;",
                        "if (!v || v[0] == '\\0' || std::strcmp(v, \"fp16\") == 0) return SymTp2ArFmt::kI8G64;",
                        "M01",
                    ),
                ),
                "R1_ENV_VALID_MISMATCH",
            ),
            (
                "M02_ENV_INVALID_NO_ABORT",
                "env",
                lambda h, c: (h, _sub_once(c, "std::abort();", "return SymTp2ArFmt::kFp16;", "M02")),
                "R1_ENV_INVALID_NO_ABORT",
            ),
            (
                "M03_ENV_TRAILING_SPACE_ACCEPTED",
                "env",
                lambda h, c: (
                    h,
                    _sub_once(
                        c,
                        "if (std::strcmp(v, \"i8g64\") == 0) return SymTp2ArFmt::kI8G64;",
                        "if (std::strncmp(v, \"i8g64\", 5) == 0) return SymTp2ArFmt::kI8G64;",
                        "M03",
                    ),
                ),
                "R1_ENV_INVALID_NO_ABORT",
            ),
            (
                "M04_MUSA_LEAK_AR_FMT",
                "static_r1",
                lambda h, c: (
                    _sub_once(
                        h,
                        "#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)",
                        "#if defined(__MUSA_BUILD__) || defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)",
                        "M04",
                    ),
                    c,
                ),
                "R1_MUSA_LEAK_HPP",
            ),
            (
                "M05_MISSING_LINK_B_DISPATCH",
                "static_r2",
                lambda h, c: (
                    h,
                    _sub_once(
                        c,
                        "if (fmt == SymTp2ArFmt::kI8G64) {\n        sym_tp2_moe_combine_ar_gr_write_perrow_i8_gr_prep_kernel<128, 64>",
                        "if (false) {\n        sym_tp2_moe_combine_ar_gr_write_perrow_i8_gr_prep_kernel<128, 64>",
                        "M05",
                    ),
                ),
                "R2_LINK_B_GR_PREP_MISSING_I8_BRANCH",
            ),
            (
                "M06_MISSING_PLAIN_AR_DISPATCH",
                "static_r2",
                lambda h, c: (
                    h,
                    _sub_once(
                        c,
                        "if (fmt == SymTp2ArFmt::kI8G64) {\n        sym_tp2_allreduce_perrow_i8_kernel<64>",
                        "if (false) {\n        sym_tp2_allreduce_perrow_i8_kernel<64>",
                        "M06",
                    ),
                ),
                "R2_PLAIN_ATTN_AR_MISSING_I8_BRANCH",
            ),
            (
                "M07_MISSING_THREADFENCE_BEFORE_FLAG",
                "static_r2",
                lambda h, c: (
                    h,
                    _sub_once(
                        c,
                        "sym_tp2_i8_pack_write<GROUP_SZ>(a0, a1, dst_row, tid, my_pk, my_sc);\n    __threadfence_system();",
                        "sym_tp2_i8_pack_write<GROUP_SZ>(a0, a1, dst_row, tid, my_pk, my_sc);",
                        "M07",
                    ),
                ),
                "R2_MISSING_FENCE_BEFORE_FLAG",
            ),
            (
                "M08_EXTRA_BARRIER_IN_I8_PACK",
                "static_r2",
                lambda h, c: (
                    h,
                    _sub_once(
                        c,
                        "reinterpret_cast<uint2*>(row_dst_u32)[tid] = pk;",
                        "__syncthreads();\n    reinterpret_cast<uint2*>(row_dst_u32)[tid] = pk;",
                        "M08",
                    ),
                ),
                "R2_EXTRA_BARRIER_IN_I8_HELPER",
            ),
            (
                "M09_LIVE_ASYMMETRIC_LOCAL_FP32_PLUS_PEER_I8",
                "sim_256t",
                lambda h, c: (
                    h,
                    _sub_once(
                        c,
                        "sym_tp2_i8_read_and_sum<GROUP_SZ>(my_pk, my_sc, src_row, tid, tot0, tot1);\n    io[tid * 2] = tot0;",
                        "sym_tp2_i8_read_and_sum<GROUP_SZ>(my_pk, my_sc, src_row, tid, tot0, tot1);\n    tot0.x += (a0.x - float(static_cast<int8_t>(my_pk.x & 0xFFu)) * my_sc);\n    io[tid * 2] = tot0;",
                        "M09",
                    ),
                ),
                "R3_256T_SIM_FAIL",
            ),
            (
                "M10_LIVE_ZERO_GROUP_DIV_BY_ZERO_NAN",
                "sim_256t",
                lambda h, c: (
                    h,
                    _sub_once(
                        c,
                        "const float inv = (q_am > 0.0f) ? (127.0f / q_am) : 0.0f;",
                        "const float inv = 127.0f / q_am; if (q_am == 0.0f) raw_sc = inv;",
                        "M10",
                    ).replace("const float raw_sc =", "float raw_sc =", 1),
                ),
                "R3_256T_SIM_FAIL",
            ),
            (
                "M11_LIVE_PER_ROW_SCALE_COLLAPSE",
                "sim_256t",
                lambda h, c: (
                    h,
                    _sub_once(
                        c,
                        "if constexpr (GROUP_SZ == 256) {\n        am = fmaxf(am, __shfl_xor(am, 8, 32));\n        am = fmaxf(am, __shfl_xor(am, 16, 32));\n    }",
                        "am = fmaxf(am, __shfl_xor(am, 8, 32));\n    am = fmaxf(am, __shfl_xor(am, 16, 32));",
                        "M11",
                    ),
                ),
                "R3_256T_SIM_FAIL",
            ),
            (
                "M12_LIVE_ROW_STRIDE_OVERLAP_CORRUPTS_NEXT_ROW",
                "sim_256t",
                lambda h, c: (
                    h,
                    _sub_once(
                        c,
                        "constexpr size_t kSymTp2I8RowStrideU32 = 528u;",
                        "constexpr size_t kSymTp2I8RowStrideU32 = 512u;",
                        "M12",
                    ),
                ),
                "R3_256T_SIM_FAIL",
            ),
            (
                "M13_LIVE_EID_NEG1_NAN_POISON",
                "sim_256t",
                lambda h, c: (
                    h,
                    _sub_once(
                        c,
                        "for (int k = 0; k < n_used; ++k) {\n        if (row_ids[k] >= 0) {",
                        "for (int k = 0; k < n_used; ++k) {\n        if (true) {",
                        "M13",
                    ),
                ),
                "R3_256T_SIM_FAIL",
            ),
            (
                "M14_LIVE_ISA_DROP_ADDRSPACE1_FLAT_LOAD",
                "isa",
                lambda h, c: (
                    h,
                    _sub_once(
                        c,
                        "const uint2 __attribute__((address_space(1)))* ptr =\n        (const uint2 __attribute__((address_space(1)))*)(raw_ptr);\n    const sym_tp2_u32x2 v = *reinterpret_cast<const volatile sym_tp2_u32x2_global*>(ptr);",
                        "const volatile sym_tp2_u32x2* vp = reinterpret_cast<const volatile sym_tp2_u32x2*>(raw_ptr);\n    const sym_tp2_u32x2 v = *vp;",
                        "M14",
                    ),
                ),
                "R4_ISA_",
            ),
            (
                "M15_LIVE_I8G64_MY_SC_NO_FP16_ROUNDTRIP",
                "sim_256t",
                lambda h, c: (
                    h,
                    _sub_once(
                        c,
                        "my_sc = q_am * (1.0f / 127.0f);",
                        "my_sc = raw_sc;",
                        "M15",
                    ),
                ),
                "R3_256T_SIM_FAIL",
            ),
            (
                "M16_LIVE_PLAIN_MOE_TAP_OUT_OMITTED",
                "sim_256t",
                lambda h, c: (
                    h,
                    _sub_once(
                        c,
                        "if (tap_out) {\n        float* dst0 = tap_out + size_t(row) * size_t(tap_stride) + size_t(tid) * 8u;",
                        "if (false && tap_out) {\n        float* dst0 = tap_out + size_t(row) * size_t(tap_stride) + size_t(tid) * 8u;",
                        "M16",
                    ),
                ),
                "R3_256T_SIM_FAIL",
            ),
        )

        self.assertEqual(len(mutants), 16)
        for mname, kind, mut_fn, exp_prefix in mutants:
            with self.subTest(mutant=mname):
                mh, mc = mut_fn(GOLDEN_HPP, GOLDEN_HIP)
                if kind == "static_r1":
                    mf, _ = audit_r1_4mode_and_isolation(mh, mc)
                elif kind == "env":
                    _, mv = audit_r1_4mode_and_isolation(mh, mc)
                    mf = run_r1_live_env_probes(mv["HIP_CXX_HOST"][0], mv["HIP_CXX_HOST"][1])
                elif kind == "static_r2":
                    _, mv = audit_r1_4mode_and_isolation(mh, mc)
                    mf = audit_r2_wire_and_coherent_contract(mv["HIP_DEVICE"][1], mv["HIP_CXX_HOST"][1])
                elif kind == "sim_256t":
                    _, mv = audit_r1_4mode_and_isolation(mh, mc)
                    mf = run_r3_live_256t_sim(
                        mv["HIP_CXX_HOST"][0], mv["HIP_DEVICE"][1], mv["HIP_CXX_HOST"][1], sanitize=False
                    )
                elif kind == "isa":
                    with tempfile.TemporaryDirectory(prefix=f"r19_b2c_{mname}_") as td:
                        mp = Path(td) / "mut.hip"
                        mp.write_text(mc)
                        mstats, merr = compile_and_parse_gfx1030_isa(mp)
                        self.assertEqual(merr, "", f"{mname} failed to compile: {merr}")
                        mf = audit_r4_isa_stats(mstats, require_legacy_fp16=True)
                else:
                    self.fail(f"unknown mutant kind {kind}")
                self.assertTrue(
                    any(f.rule_id.startswith(exp_prefix) for f in mf),
                    f"Mutant {mname} escaped! expected prefix {exp_prefix}, got {mf}",
                )


if __name__ == "__main__":
    unittest.main()
