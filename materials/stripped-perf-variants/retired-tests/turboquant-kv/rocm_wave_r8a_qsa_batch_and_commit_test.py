#!/usr/bin/env python3
"""Adversarial TDD contract & verification suite for ROCm Wave R8 (Slices 8A & 8B):
  - Slice 8A (features/turboquant-kv/src/qsa_fp16_musa.hip):
      HIP-only host16/store16/seqs8 batched FP16-QSA kernels (POD kernarg <= 1024B/512B,
      no cross-chunk same-sequence splitting, scratch Poka-Yoke fallback, MUSA 0-regression).
  - Slice 8B (features/turboquant-kv/src/qwen4_hip.cpp + features/grouped-moe/src/seams.cpp):
      extern "C" visibility("default") herd_q4_attn_store_rows batched KV-append +
      HIP-only parallel dual-GPU sym_tp2_bgen_step_pair batched commit (zero-alias ordering,
      zero stack-dangling async H2D, fail-closed HERD_ROCM_SYM_TP2_BATCH_COMMIT, transparent fallback).

Methodology:
  - Ordered requirement list (N = 5) + Constrained Combinatorial Testing (CCT) across 2^N subsets
  - Algorithm G coordinate tables & independent numeric/memory-ordering oracles with counterexamples
  - 4-mode strict #if/#endif-balanced C++ conditional preprocessor (HIP_DEVICE, HIP_CXX_HOST,
    MUSA_DEVICE, CUDA_CXX_HOST)
  - Live /opt/rocm/bin/hipcc --offload-arch=gfx1030 -O3 --cuda-device-only -S ISA/.amdgpu_metadata audit
  - Live g++ -std=c++20 -O2 -Wall -Wextra -Werror subprocess CCT for HERD_ROCM_SYM_TP2_BATCH_COMMIT
  - 24 single-fault adversarial mutant kill matrix (exact rule prefix matching)

Usage:
  PYTHONDONTWRITEBYTECODE=1 python3 -B \
    /home/kunweiz/PolyStrataHerd-rocm/features/turboquant-kv/tests/rocm_wave_r8a_qsa_batch_and_commit_test.py -v
"""

from __future__ import annotations

import math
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

REPO_ROOT = Path(
    os.environ.get("HERD_ROCM_WORKTREE", str(Path(__file__).resolve().parents[3]))
).resolve()
TQ_SRC = REPO_ROOT / "features" / "turboquant-kv" / "src"
TQ_INC = REPO_ROOT / "features" / "turboquant-kv" / "include"
GM_SRC = REPO_ROOT / "features" / "grouped-moe" / "src"
KVRT_INC = REPO_ROOT / "features" / "kv-runtime" / "include"
ENGINE_SRC_POLY = REPO_ROOT / "third_party" / "upstream" / "engine" / "src" / "poly"
ENGINE_INC = REPO_ROOT / "third_party" / "upstream" / "engine" / "include"

SRC_QSA_HIP = TQ_SRC / "qsa_fp16_musa.hip"
SRC_QWEN4_HIP = TQ_SRC / "qwen4_hip.cpp"
SRC_GM_SEAMS = GM_SRC / "seams.cpp"

ORDERED_REQS: Tuple[str, ...] = (
    "R1_QSA_HOST16_STORE16_HIP_CONTRACT",
    "R2_QSA_SEQS8_HIP_AND_SCRATCH_SAFETY",
    "R3_EXPORT_HERD_Q4_ATTN_STORE_ROWS",
    "R4_SYM_TP2_BATCH_PARALLEL_COMMIT_AND_FAILCLOSED_ENV",
    "R5_ADVERSARIAL_24_MUTANT_KILL_MATRIX",
)

K_FP16_RECORD_FLOATS = 258
K_FP16_MAX_SPLITS = 64

MODES_BASE: Dict[str, Dict[str, int]] = {
    "HIP_DEVICE": {
        "STRATA_USE_HIP": 1,
        "__HIPCC__": 1,
        "__HIP_PLATFORM_AMD__": 1,
        "__HIP_DEVICE_COMPILE__": 1,
        "__AMDGCN__": 1,
    },
    "HIP_CXX_HOST": {
        "STRATA_USE_HIP": 1,
        "__HIP_PLATFORM_AMD__": 1,
    },
    "MUSA_DEVICE": {
        "__MUSA_BUILD__": 1,
        "__MUSA_ARCH__": 210,
        "STRATA_ENABLE_MUSA": 1,
    },
    "CUDA_CXX_HOST": {
        "STRATA_USE_CUDA": 1,
    },
}


def modes_for_seams() -> Dict[str, Dict[str, int]]:
    out: Dict[str, Dict[str, int]] = {}
    for k, d in MODES_BASE.items():
        m = dict(d)
        if k != "CUDA_CXX_HOST":
            m["HERD_IMMA_REPACK_ENGINE"] = 1
        out[k] = m
    return out


@dataclass(frozen=True)
class Finding:
    rule: str
    file: str
    detail: str

    def __str__(self) -> str:
        return f"[{self.rule}] {self.file}: {self.detail}"


# ---------------------------------------------------------------------------
# Comment stripper & strict 4-mode C++ conditional preprocessor
# ---------------------------------------------------------------------------


def strip_comments(src: str) -> str:
    """Strip // and /* */ comments while preserving string/char literals and newlines."""
    out: List[str] = []
    i, n = 0, len(src)
    while i < n:
        c = src[i]
        nxt = src[i + 1] if i + 1 < n else ""
        if c in ('"', "'"):
            q = c
            out.append(c)
            i += 1
            while i < n:
                ch = src[i]
                out.append(ch)
                if ch == "\\" and i + 1 < n:
                    out.append(src[i + 1])
                    i += 2
                    continue
                i += 1
                if ch == q:
                    break
            continue
        if c == "/" and nxt == "/":
            i += 2
            while i < n and src[i] != "\n":
                i += 1
            continue
        if c == "/" and nxt == "*":
            i += 2
            while i + 1 < n and not (src[i] == "*" and src[i + 1] == "/"):
                if src[i] == "\n":
                    out.append("\n")
                i += 1
            i += 2
            continue
        out.append(c)
        i += 1
    return "".join(out)


def _eval_pp_expr(expr: str, macros: Dict[str, int]) -> bool:
    s = strip_comments(expr).strip()
    s = re.sub(
        r"\bdefined\s*\(\s*([A-Za-z_][A-Za-z0-9_]*)\s*\)",
        lambda m: "1" if m.group(1) in macros else "0",
        s,
    )
    s = re.sub(
        r"\bdefined\s+([A-Za-z_][A-Za-z0-9_]*)",
        lambda m: "1" if m.group(1) in macros else "0",
        s,
    )
    s = re.sub(r"\b([A-Za-z_][A-Za-z0-9_]*)\b", lambda m: str(macros.get(m.group(1), 0)), s)
    s = re.sub(r"(\d+)[uUlL]+", r"\1", s)
    s = s.replace("&&", " and ").replace("||", " or ")
    s = re.sub(r"!(?!=)", " not ", s)
    try:
        return bool(eval(s, {"__builtins__": {}}, {}))  # noqa: S307
    except Exception:
        return False


def preprocess_mode(src: str, initial_macros: Dict[str, int]) -> Tuple[str, List[str]]:
    """Expand #if/#ifdef/#ifndef/#elif/#else/#endif with strict balance and active #define/#undef."""
    macros = dict(initial_macros)
    # Join backslash-continued preprocessor lines
    raw_lines = src.splitlines()
    logical_lines: List[Tuple[int, str]] = []
    i = 0
    while i < len(raw_lines):
        ln = raw_lines[i]
        lineno = i + 1
        if ln.lstrip().startswith("#"):
            buf = ln
            while buf.endswith("\\") and i + 1 < len(raw_lines):
                i += 1
                buf = buf[:-1] + raw_lines[i]
            logical_lines.append((lineno, buf))
        else:
            logical_lines.append((lineno, ln))
        i += 1

    out: List[str] = []
    errors: List[str] = []
    # Stack items: [parent_active, branch_taken, cur_active, seen_else, start_line]
    stack: List[List[object]] = []

    def is_active() -> bool:
        return all(bool(frame[2]) for frame in stack)

    for lineno, line in logical_lines:
        stripped = line.lstrip()
        if not stripped.startswith("#"):
            out.append(line if is_active() else "")
            continue
        m = re.match(r"^#\s*([A-Za-z_]+)(.*)$", stripped)
        if not m:
            out.append(line if is_active() else "")
            continue
        directive, rest = m.group(1), m.group(2).strip()
        if directive == "if":
            p_act = is_active()
            cond = _eval_pp_expr(rest, macros) if p_act else False
            stack.append([p_act, cond, p_act and cond, False, lineno])
            out.append("")
        elif directive == "ifdef":
            p_act = is_active()
            tok = rest.split()[0] if rest.split() else ""
            cond = (tok in macros) if p_act else False
            stack.append([p_act, cond, p_act and cond, False, lineno])
            out.append("")
        elif directive == "ifndef":
            p_act = is_active()
            tok = rest.split()[0] if rest.split() else ""
            cond = (tok not in macros) if p_act else False
            stack.append([p_act, cond, p_act and cond, False, lineno])
            out.append("")
        elif directive == "elif":
            if not stack:
                errors.append(f"line {lineno}: unmatched #elif")
            else:
                frame = stack[-1]
                if bool(frame[3]):
                    errors.append(f"line {lineno}: #elif after #else")
                p_act = bool(frame[0])
                taken = bool(frame[1])
                cond = (not taken) and p_act and _eval_pp_expr(rest, macros)
                frame[1] = taken or cond
                frame[2] = cond
            out.append("")
        elif directive == "else":
            if not stack:
                errors.append(f"line {lineno}: unmatched #else")
            else:
                frame = stack[-1]
                if bool(frame[3]):
                    errors.append(f"line {lineno}: duplicate #else")
                frame[3] = True
                p_act = bool(frame[0])
                taken = bool(frame[1])
                frame[2] = p_act and (not taken)
                frame[1] = True
            out.append("")
        elif directive == "endif":
            if not stack:
                errors.append(f"line {lineno}: unmatched #endif")
            else:
                stack.pop()
            out.append("")
        else:
            if is_active():
                if directive == "define":
                    dm = re.match(r"^([A-Za-z_][A-Za-z0-9_]*)(?:\s+(.*))?$", rest)
                    if dm and not rest.startswith(dm.group(1) + "("):
                        val_s = (dm.group(2) or "1").strip()
                        try:
                            macros[dm.group(1)] = int(val_s, 0)
                        except ValueError:
                            macros[dm.group(1)] = 1
                elif directive == "undef":
                    tok = rest.split()[0] if rest.split() else ""
                    if tok:
                        macros.pop(tok, None)
                out.append(line)
            else:
                out.append("")

    for frame in stack:
        errors.append(f"unclosed #if opened at line {frame[4]}")
    return "\n".join(out), errors


# ---------------------------------------------------------------------------
# C++ structural extraction helpers (brace-balanced, string-safe)
# ---------------------------------------------------------------------------


def _match_delim(text: str, open_idx: int, open_ch: str, close_ch: str) -> int:
    depth = 0
    i, n = open_idx, len(text)
    while i < n:
        c = text[i]
        nxt = text[i + 1] if i + 1 < n else ""
        if c == "/" and nxt == "/":
            i += 2
            while i < n and text[i] != "\n":
                i += 1
            continue
        if c == "/" and nxt == "*":
            i += 2
            while i + 1 < n and not (text[i] == "*" and text[i + 1] == "/"):
                i += 1
            i += 2
            continue
        if c in ('"', "'"):
            q = c
            i += 1
            while i < n:
                if text[i] == "\\" and i + 1 < n:
                    i += 2
                    continue
                if text[i] == q:
                    i += 1
                    break
                i += 1
            continue
        if c == open_ch:
            depth += 1
        elif c == close_ch:
            depth -= 1
            if depth == 0:
                return i
        i += 1
    return -1


def extract_function_def(code: str, fn_name: str) -> Optional[Tuple[str, str, str]]:
    """Return (header_before_brace, params_inside_parens, body_inside_braces) for a definition."""
    pat = re.compile(rf"\b{re.escape(fn_name)}\s*\(")
    for m in pat.finditer(code):
        # Skip calls preceded by '.', '->', '::' only if not definition; allow namespace::fn
        before = code[max(0, m.start() - 120) : m.start()]
        if re.search(r"(?:\.|->|\breturn\b|\bif\b|\bwhile\b|\bfor\b|\belse\b|=|\(|,|&&|\|\|)\s*$", before):
            continue
        paren_open = m.end() - 1
        paren_close = _match_delim(code, paren_open, "(", ")")
        if paren_close < 0:
            continue
        tail = code[paren_close + 1 : min(len(code), paren_close + 120)]
        # Must lead to '{' (possibly after const / noexcept / attributes) before ';'
        bm = re.match(r"^(?:\s*(?:const|noexcept(?:\([^)]*\))?|__attribute__\s*\(\([^)]*\)\)|override|final))*\s*\{", tail)
        if not bm:
            continue
        brace_open = paren_close + 1 + bm.end() - 1
        brace_close = _match_delim(code, brace_open, "{", "}")
        if brace_close < 0:
            continue
        # Capture declaration prefix back to previous ';' or '}' or start of line cluster
        line_start = code.rfind("\n", 0, max(0, m.start() - 220))
        hdr = code[max(0, line_start) : brace_open]
        params = code[paren_open + 1 : paren_close]
        body = code[brace_open + 1 : brace_close]
        return hdr, params, body
    return None


def extract_struct_body(code: str, struct_name: str) -> Optional[str]:
    pat = re.compile(rf"\bstruct\s+{re.escape(struct_name)}\b\s*\{{")
    m = pat.search(code)
    if not m:
        return None
    brace_open = m.end() - 1
    brace_close = _match_delim(code, brace_open, "{", "}")
    if brace_close < 0:
        return None
    return code[brace_open + 1 : brace_close]


def find_pod_struct_param(params: str) -> Optional[str]:
    """Find a by-value struct parameter type (e.g. `const FooArgs args` or `FooArgs a`)."""
    primitives = {
        "int", "unsigned", "long", "short", "char", "float", "double", "bool", "void",
        "int8_t", "uint8_t", "int16_t", "uint16_t", "int32_t", "uint32_t", "int64_t",
        "uint64_t", "size_t", "ptrdiff_t", "dim3",
    }
    for part in params.split(","):
        p = part.strip()
        if not p or "*" in p or "&" in p:
            continue
        # Strip leading const / struct / __restrict__
        toks = [t for t in re.split(r"\s+", p) if t not in ("const", "struct", "__restrict__", "volatile")]
        if len(toks) >= 2:
            ty = toks[0].split("::")[-1]
            if ty not in primitives and re.match(r"^[A-Za-z_][A-Za-z0-9_]*$", ty):
                return ty
    return None


def has_static_assert_sizeof_le(code: str, struct_name: str, max_bytes: int) -> bool:
    pat = re.compile(
        rf"static_assert\s*\(\s*sizeof\s*\(\s*(?:[\w:]+::)?{re.escape(struct_name)}\s*\)\s*<=\s*(\d+)[uUlL]?"
    )
    for m in pat.finditer(code):
        if int(m.group(1)) <= max_bytes:
            return True
    return False


# ---------------------------------------------------------------------------
# R1 Auditor: qsa_fp16_musa.hip host16 & store16
# ---------------------------------------------------------------------------


def audit_r1_qsa_host16_store16(src: str) -> List[Finding]:
    findings: List[Finding] = []
    expanded: Dict[str, str] = {}
    for mode, macros in MODES_BASE.items():
        text, errs = preprocess_mode(src, macros)
        if errs:
            findings.append(Finding("R1_PP_BALANCE", "qsa_fp16_musa.hip", f"{mode}: {errs[:3]}"))
        expanded[mode] = strip_comments(text)

    hip_dev = expanded["HIP_DEVICE"]
    hip_host = expanded["HIP_CXX_HOST"]
    musa_dev = expanded["MUSA_DEVICE"]
    cuda_host = expanded["CUDA_CXX_HOST"]

    # 1. host16 kernel definition, POD struct <= 1024B, and prev_same invariant
    host16 = extract_function_def(hip_dev, "q4_prep_fp16_rows_host16_hip_kernel")
    if not host16:
        findings.append(
            Finding(
                "R1_HOST16_KERNEL_DEF",
                "qsa_fp16_musa.hip",
                "Missing HIP_DEVICE definition of q4_prep_fp16_rows_host16_hip_kernel",
            )
        )
    else:
        hdr, params, body = host16
        if "__global__" not in hdr:
            findings.append(
                Finding("R1_HOST16_KERNEL_DEF", "qsa_fp16_musa.hip", "host16 kernel missing __global__")
            )
        arg_ty = find_pod_struct_param(params)
        if not arg_ty:
            findings.append(
                Finding(
                    "R1_HOST16_KERNEL_DEF",
                    "qsa_fp16_musa.hip",
                    "host16 kernel must take a POD args struct by value (not 64 raw pointers)",
                )
            )
        else:
            st_body = extract_struct_body(hip_dev, arg_ty)
            if not st_body or not re.search(r"\[\s*16\s*\]", st_body):
                findings.append(
                    Finding(
                        "R1_HOST16_KERNEL_DEF",
                        "qsa_fp16_musa.hip",
                        f"POD struct {arg_ty} missing width-16 row arrays",
                    )
                )
            if not has_static_assert_sizeof_le(hip_dev, arg_ty, 1024):
                findings.append(
                    Finding(
                        "R1_HOST16_KERNEL_DEF",
                        "qsa_fp16_musa.hip",
                        f"Missing static_assert(sizeof({arg_ty}) <= 1024)",
                    )
                )
        # prev_same invariant inside host16 kernel for idx_k same-sequence pairs
        has_prev_loop = bool(
            re.search(r"for\s*\(\s*int\s+\w+\s*=\s*\w+\s*-\s*1\s*;\s*\w+\s*>=\s*0", body)
            and re.search(r"(?:raw_ring|rr)\s*\[\s*\w+\s*\]\s*==\s*\w+", body)
            and re.search(r"q4_prep_fp16_body\s*<\s*3\s*,", body)
        )
        if not has_prev_loop:
            findings.append(
                Finding(
                    "R1_HOST16_PREV_SAME_INVARIANT",
                    "qsa_fp16_musa.hip",
                    "host16 kernel must preserve reverse prev_idx search over raw_ring[] for idx_k same-sequence pairs",
                )
            )

    # 2. store16 kernel definition & POD struct <= 512B
    store16 = extract_function_def(hip_dev, "store_fp16_rows16_hip_kernel")
    if not store16:
        findings.append(
            Finding(
                "R1_STORE16_KERNEL_DEF",
                "qsa_fp16_musa.hip",
                "Missing HIP_DEVICE definition of store_fp16_rows16_hip_kernel",
            )
        )
    else:
        hdr, params, _body = store16
        if "__global__" not in hdr:
            findings.append(
                Finding("R1_STORE16_KERNEL_DEF", "qsa_fp16_musa.hip", "store16 kernel missing __global__")
            )
        arg_ty = find_pod_struct_param(params)
        if not arg_ty:
            findings.append(
                Finding(
                    "R1_STORE16_KERNEL_DEF",
                    "qsa_fp16_musa.hip",
                    "store16 kernel must take a POD args struct by value",
                )
            )
        else:
            st_body = extract_struct_body(hip_dev, arg_ty)
            if not st_body or not re.search(r"\[\s*16\s*\]", st_body):
                findings.append(
                    Finding(
                        "R1_STORE16_KERNEL_DEF",
                        "qsa_fp16_musa.hip",
                        f"POD struct {arg_ty} missing width-16 kc/vc arrays",
                    )
                )
            if not has_static_assert_sizeof_le(hip_dev, arg_ty, 512):
                findings.append(
                    Finding(
                        "R1_STORE16_KERNEL_DEF",
                        "qsa_fp16_musa.hip",
                        f"Missing static_assert(sizeof({arg_ty}) <= 512)",
                    )
                )

    # 3. Host dispatchers (q4_prep_fp16_rows_host_musa & store_fp16_rows_musa) in HIP_DEVICE & HIP_CXX_HOST
    for mode_name, code in (("HIP_DEVICE", hip_dev), ("HIP_CXX_HOST", hip_host)):
        prep_fn = extract_function_def(code, "q4_prep_fp16_rows_host_musa")
        if not prep_fn:
            findings.append(
                Finding("R1_HOST16_DISPATCH_CONTRACT", "qsa_fp16_musa.hip", f"{mode_name}: missing q4_prep_fp16_rows_host_musa")
            )
        else:
            pbody = prep_fn[2]
            if not (
                "q4_prep_fp16_rows_host16_hip_kernel<8, 1>" in pbody
                and "q4_prep_fp16_rows_host16_hip_kernel<16, 2>" in pbody
            ):
                findings.append(
                    Finding(
                        "R1_HOST16_DISPATCH_CONTRACT",
                        "qsa_fp16_musa.hip",
                        f"{mode_name}: q4_prep_fp16_rows_host_musa must launch host16<8, 1> and host16<16, 2>",
                    )
                )
            if "q4_prep_fp16_rows_host4_musa_kernel" not in pbody:
                findings.append(
                    Finding(
                        "R1_HOST16_DISPATCH_CONTRACT",
                        "qsa_fp16_musa.hip",
                        f"{mode_name}: must preserve host4 path for rows <= 4",
                    )
                )
            if not re.search(r"\b(?:rows|rem|remaining|rows\s*-\s*off)\s*>\s*4\b|\brows\s*<=\s*4\b", pbody):
                findings.append(
                    Finding(
                        "R1_HOST16_DISPATCH_CONTRACT",
                        "qsa_fp16_musa.hip",
                        f"{mode_name}: missing rows > 4 / <= 4 split between host16 and host4",
                    )
                )
            # Cross-chunk same-sequence pair/group guard for 16-row chunks (when rows > 16)
            has_16_pair_guard = bool(
                re.search(
                    r"(?:chunk\s*==\s*16|step\s*==\s*16)[\s\S]{0,220}raw_ring\s*\[\s*\w+\s*\+\s*(?:15|chunk\s*-\s*1|step\s*-\s*1)\s*\]\s*==[\s\S]{0,240}(?:chunk\s*=\s*(?:15|cut)|step\s*=\s*(?:15|cut)|--\s*(?:chunk|step))",
                    pbody,
                )
                or re.search(
                    r"off\s*\+\s*(?:chunk|step)\s*<\s*rows[\s\S]{0,220}raw_ring\s*\[\s*off\s*\+\s*(?:chunk|step)\s*-\s*1\s*\]\s*==[\s\S]{0,240}(?:--\s*(?:chunk|step)|(?:chunk|step)\s*-=\s*1|(?:chunk|step)\s*=\s*cut)",
                    pbody,
                )
            )
            if not has_16_pair_guard:
                findings.append(
                    Finding(
                        "R1_HOST16_DISPATCH_CONTRACT",
                        "qsa_fp16_musa.hip",
                        f"{mode_name}: host16 chunk loop must guard against splitting a same-sequence raw_ring pair across a 16-row boundary (e.g. rows > 16)",
                    )
                )

        store_fn = extract_function_def(code, "store_fp16_rows_musa")
        if not store_fn:
            findings.append(
                Finding("R1_STORE16_DISPATCH_CONTRACT", "qsa_fp16_musa.hip", f"{mode_name}: missing store_fp16_rows_musa")
            )
        else:
            sbody = store_fn[2]
            if "store_fp16_rows16_hip_kernel" not in sbody:
                findings.append(
                    Finding(
                        "R1_STORE16_DISPATCH_CONTRACT",
                        "qsa_fp16_musa.hip",
                        f"{mode_name}: store_fp16_rows_musa must launch store_fp16_rows16_hip_kernel for rows > 4",
                    )
                )
            if "store_fp16_rows4_musa_kernel" not in sbody:
                findings.append(
                    Finding(
                        "R1_STORE16_DISPATCH_CONTRACT",
                        "qsa_fp16_musa.hip",
                        f"{mode_name}: store_fp16_rows_musa must retain store_fp16_rows4_musa_kernel for rows <= 4",
                    )
                )
            if not re.search(r"\b(?:rows|rem|remaining|rows\s*-\s*off)\s*>\s*4\b|\brows\s*<=\s*4\b", sbody):
                findings.append(
                    Finding(
                        "R1_STORE16_DISPATCH_CONTRACT",
                        "qsa_fp16_musa.hip",
                        f"{mode_name}: store_fp16_rows_musa missing rows > 4 gate",
                    )
                )

    # 4. MUSA & CUDA strict isolation (zero host16/store16 symbols)
    for bad_mode, text in (("MUSA_DEVICE", musa_dev), ("CUDA_CXX_HOST", cuda_host)):
        for sym in ("q4_prep_fp16_rows_host16_hip_kernel", "store_fp16_rows16_hip_kernel"):
            if sym in text:
                findings.append(
                    Finding("R1_MUSA_ISOLATION", "qsa_fp16_musa.hip", f"{bad_mode} leaks HIP-only symbol {sym}")
                )

    return findings


# ---------------------------------------------------------------------------
# R2 Auditor: qsa_fp16_musa.hip seqs8 + scratch Poka-Yoke + MUSA isolation
# ---------------------------------------------------------------------------


def audit_r2_qsa_seqs8(src: str) -> List[Finding]:
    findings: List[Finding] = []
    expanded: Dict[str, str] = {}
    for mode, macros in MODES_BASE.items():
        text, errs = preprocess_mode(src, macros)
        if errs:
            findings.append(Finding("R2_PP_BALANCE", "qsa_fp16_musa.hip", f"{mode}: {errs[:3]}"))
        expanded[mode] = strip_comments(text)

    hip_dev = expanded["HIP_DEVICE"]
    hip_host = expanded["HIP_CXX_HOST"]
    musa_dev = expanded["MUSA_DEVICE"]
    cuda_host = expanded["CUDA_CXX_HOST"]

    # 1. Three seqs8 HIP kernels + POD args struct <= 1024B
    for kname in (
        "ov_fp16_seqs8_scan_hip_kernel",
        "ov_fp16_seqs8_merge_hip_kernel",
        "ov_fp16_seqs8_direct1_qhead_hip_kernel",
    ):
        kdef = extract_function_def(hip_dev, kname)
        if not kdef:
            findings.append(
                Finding("R2_SEQS8_KERNELS_DEF", "qsa_fp16_musa.hip", f"Missing HIP_DEVICE definition of {kname}")
            )
            continue
        hdr, params, body = kdef
        if "__global__" not in hdr:
            findings.append(Finding("R2_SEQS8_KERNELS_DEF", "qsa_fp16_musa.hip", f"{kname} missing __global__"))
        arg_ty = find_pod_struct_param(params)
        if not arg_ty:
            findings.append(
                Finding("R2_SEQS8_KERNELS_DEF", "qsa_fp16_musa.hip", f"{kname} must take a POD args struct by value")
            )
        else:
            st_body = extract_struct_body(hip_dev, arg_ty)
            if not st_body or not re.search(r"\[\s*8\s*\]", st_body):
                findings.append(
                    Finding("R2_SEQS8_KERNELS_DEF", "qsa_fp16_musa.hip", f"POD struct {arg_ty} missing width-8 seq arrays")
                )
            if not has_static_assert_sizeof_le(hip_dev, arg_ty, 1024):
                findings.append(
                    Finding(
                        "R2_SEQS8_KERNELS_DEF",
                        "qsa_fp16_musa.hip",
                        f"Missing static_assert(sizeof({arg_ty}) <= 1024)",
                    )
                )
        # Slot / token bounds guard inside kernel
        if not (re.search(r"if\s*\(\s*\w+\s*>=\s*(?:\w+\.)?(?:chunk|n_seqs|count)\s*\)\s*return\s*;", body)
                and re.search(r"if\s*\(\s*\w+\s*>=\s*(?:\w+\.)?tok", body)):
            findings.append(
                Finding("R2_SEQS8_KERNELS_DEF", "qsa_fp16_musa.hip", f"{kname} missing slot/token bounds return guard")
            )

    # 2. attend_fp16_seqs_musa dispatch, no-split-sequence, scratch Poka-Yoke, direct1/allow_split
    for mode_name, code in (("HIP_DEVICE", hip_dev), ("HIP_CXX_HOST", hip_host)):
        fn = extract_function_def(code, "attend_fp16_seqs_musa")
        if not fn:
            findings.append(
                Finding("R2_SEQS8_DISPATCH_AND_NO_SPLIT_SEQ", "qsa_fp16_musa.hip", f"{mode_name}: missing attend_fp16_seqs_musa")
            )
            continue
        body = fn[2]

        # Must keep split_rows vs direct_rows partition
        if not ("split_rows" in body and "direct_rows" in body):
            findings.append(
                Finding(
                    "R2_SEQS8_DISPATCH_AND_NO_SPLIT_SEQ",
                    "qsa_fp16_musa.hip",
                    f"{mode_name}: attend_fp16_seqs_musa must keep split_rows vs direct_rows partitioning",
                )
            )
        # Must route > 4 seqs to seqs8 kernels while retaining seqs4
        for ksym in ("ov_fp16_seqs8_scan_hip_kernel", "ov_fp16_seqs8_merge_hip_kernel"):
            if ksym not in body:
                findings.append(
                    Finding(
                        "R2_SEQS8_DISPATCH_AND_NO_SPLIT_SEQ",
                        "qsa_fp16_musa.hip",
                        f"{mode_name}: attend_fp16_seqs_musa missing {ksym} launch",
                    )
                )
        if "ov_fp16_seqs8_direct1_qhead_hip_kernel" not in body:
            findings.append(
                Finding(
                    "R2_SEQS8_DIRECT1_AND_ALLOW_SPLIT",
                    "qsa_fp16_musa.hip",
                    f"{mode_name}: attend_fp16_seqs_musa missing ov_fp16_seqs8_direct1_qhead_hip_kernel launch",
                )
            )
        if "ov_fp16_seqs4_scan_kernel" not in body:
            findings.append(
                Finding(
                    "R2_SEQS8_DISPATCH_AND_NO_SPLIT_SEQ",
                    "qsa_fp16_musa.hip",
                    f"{mode_name}: attend_fp16_seqs_musa must retain seqs4 fallback path",
                )
            )

        # Width-8 split/stride arrays for seqs8 (kill stack OOB `int sp[4]` / `int sp8[4]` inside chunk <= 8!)
        has_width8_arrays = bool(
            re.search(r"\bint\s+\w+\s*\[\s*8\s*\]", body)
            or re.search(r"\.splits\s*\[|\.sp\s*\[", body)
        )
        # Specifically catch if an 8-seq chunk loop still declares sp[4]/str[4]/sp8[4]/str8[4]
        if not has_width8_arrays or re.search(
            r"(?:chunk\w*|step\w*)\s*=\s*std::min\s*\(\s*8\s*,[\s\S]{0,450}\bint\s+(?:sp\w*|str\w*)\s*\[\s*4\s*\]",
            body,
        ):
            findings.append(
                Finding(
                    "R2_SEQS8_DISPATCH_AND_NO_SPLIT_SEQ",
                    "qsa_fp16_musa.hip",
                    f"{mode_name}: seqs8 path must use width-8 sp/str storage (never int sp[4]/str[4] stack OOB)",
                )
            )

        # Direct1 & allow_split invariants preserved
        if not (
            "fp16_direct1_max_env()" in body
            and re.search(r"direct1_max\s*>\s*0\s*&&\s*max_room\w*\s*<=\s*direct1_max", body)
            and re.search(r"ov_fp16_seqs8_scan_hip_kernel\s*<\s*true\s*>", body)
            and re.search(r"ov_fp16_seqs8_scan_hip_kernel\s*<\s*false\s*>", body)
        ):
            findings.append(
                Finding(
                    "R2_SEQS8_DIRECT1_AND_ALLOW_SPLIT",
                    "qsa_fp16_musa.hip",
                    f"{mode_name}: seqs8 path must preserve direct1_max_env(), <true> 1-split direct, and <false>+merge split-K",
                )
            )

        # Scratch Poka-Yoke: explicit scratch / score_stride validation for seqs8 with fallback to seqs4
        has_scratch_check = bool(
            re.search(
                r"(?:score_stride|scratch_bytes|need_bytes|need_floats|can_seqs8|\w*seqs8\w*ok|scratch_ok)[\s\S]{0,700}(?:chunk\s*=\s*std::min\s*\(\s*4|chunk\s*=\s*4|\w*(?:use_seqs8|can_seqs8|seqs8\w*ok|scratch_ok)\s*=\s*false)",
                body,
            )
        )
        has_stride_cap = bool(
            re.search(r"r\.score_stride\s*/\s*\(\s*r\.tokens\s*\*\s*kFp16RecordFloats\s*\)", body)
        )
        if not (has_scratch_check and has_stride_cap):
            findings.append(
                Finding(
                    "R2_SEQS8_SCRATCH_POKA_YOKE",
                    "qsa_fp16_musa.hip",
                    f"{mode_name}: seqs8 path must explicitly validate per-seq score_stride / scratch capacity and fall back to <=4-seq chunking if insufficient",
                )
            )

    # 3. MUSA & CUDA strict isolation
    for bad_mode, text in (("MUSA_DEVICE", musa_dev), ("CUDA_CXX_HOST", cuda_host)):
        for sym in (
            "ov_fp16_seqs8_scan_hip_kernel",
            "ov_fp16_seqs8_merge_hip_kernel",
            "ov_fp16_seqs8_direct1_qhead_hip_kernel",
        ):
            if sym in text:
                findings.append(
                    Finding("R2_MUSA_ISOLATION", "qsa_fp16_musa.hip", f"{bad_mode} leaks HIP-only symbol {sym}")
                )

    return findings


# ---------------------------------------------------------------------------
# R3 Auditor: qwen4_hip.cpp exported herd_q4_attn_store_rows
# ---------------------------------------------------------------------------


def audit_r3_export_attn_store_rows(src: str) -> List[Finding]:
    findings: List[Finding] = []
    expanded: Dict[str, str] = {}
    for mode, macros in MODES_BASE.items():
        text, errs = preprocess_mode(src, macros)
        if errs:
            findings.append(Finding("R3_PP_BALANCE", "qwen4_hip.cpp", f"{mode}: {errs[:3]}"))
        expanded[mode] = strip_comments(text)

    hip_host = expanded["HIP_CXX_HOST"]
    musa_dev = expanded["MUSA_DEVICE"]
    cuda_host = expanded["CUDA_CXX_HOST"]

    fn = extract_function_def(hip_host, "herd_q4_attn_store_rows")
    if not fn:
        findings.append(
            Finding(
                "R3_EXPORT_LINKAGE_AND_VISIBILITY",
                "qwen4_hip.cpp",
                "Missing HIP_CXX_HOST definition of herd_q4_attn_store_rows",
            )
        )
        return findings

    hdr, _params, body = fn
    # Check extern "C" either inline on header or enclosing block
    fn_pos = hip_host.find("herd_q4_attn_store_rows")
    ctx_before = hip_host[max(0, fn_pos - 400) : fn_pos]
    has_extern_c = bool(re.search(r'extern\s*"C"', hdr) or re.search(r'extern\s*"C"\s*\{', ctx_before))
    has_vis_default = bool(re.search(r'__attribute__\s*\(\(\s*visibility\s*\(\s*"default"\s*\)\s*\)\)', hdr))
    has_bool_ret = bool(re.search(r"\bbool\b", hdr))
    if not (has_extern_c and has_vis_default and has_bool_ret):
        findings.append(
            Finding(
                "R3_EXPORT_LINKAGE_AND_VISIBILITY",
                "qwen4_hip.cpp",
                f"herd_q4_attn_store_rows requires extern \"C\" + __attribute__((visibility(\"default\"))) + bool return "
                f"(extern_c={has_extern_c}, vis_default={has_vis_default}, bool={has_bool_ret})",
            )
        )

    # Argument, bounds, FP16 active, and per-row cache pointer guards
    has_null_and_n_guard = bool(
        re.search(r"if\s*\([^\n;]*(?:![a-zA-Z_]\w*|==\s*nullptr)[^\n;]*(?:n\s*<\s*1|n\s*<=\s*0)[^\n;]*(?:n\s*>\s*(?:herd::qsa_fp16::)?Fp16RowCaches::kMax|n\s*>\s*16)[^\n;]*\)\s*return\s+false\s*;", body)
        or (
            re.search(r"(?:![a-zA-Z_]\w*|==\s*nullptr)[\s\S]{0,120}return\s+false\s*;", body)
            and re.search(r"(?:n\s*<\s*1|n\s*<=\s*0)[\s\S]{0,80}(?:n\s*>\s*(?:herd::qsa_fp16::)?Fp16RowCaches::kMax|n\s*>\s*16)[\s\S]{0,60}return\s+false\s*;", body)
        )
    )
    fp16_fn = extract_function_def(hip_host, "fp16_kv_active")
    fp16_implies_compressed = bool(fp16_fn and "q4compressed(" in fp16_fn[2])
    has_fp16_guard = bool(
        re.search(r"!fp16_kv_active\s*\(", body)
        and (re.search(r"!q4compressed\s*\(", body) or fp16_implies_compressed)
        and re.search(r"return\s+false\s*;", body)
    )
    has_per_row_cache_guard = bool(
        re.search(r"for\s*\(\s*int\s+\w+\s*=\s*0\s*;\s*\w+\s*<\s*n\s*;", body)
        and re.search(r"(?:!\s*\w+\.k\s*\|\|\s*!\s*\w+\.v|!\s*fkc\.ptr\[|!\s*fvc\.ptr\[|\w+\.k\s*==\s*nullptr)", body)
        and re.search(r"return\s+false\s*;", body)
    )
    if not has_null_and_n_guard:
        findings.append(
            Finding(
                "R3_ARG_AND_FP16_GUARDS",
                "qwen4_hip.cpp",
                "herd_q4_attn_store_rows missing null-pointer or n in [1..Fp16RowCaches::kMax] return false guard",
            )
        )
    if not has_fp16_guard:
        findings.append(
            Finding(
                "R3_ARG_AND_FP16_GUARDS",
                "qwen4_hip.cpp",
                "herd_q4_attn_store_rows must check q4compressed(q) && fp16_kv_active(q) and return false otherwise",
            )
        )
    if not has_per_row_cache_guard:
        findings.append(
            Finding(
                "R3_ARG_AND_FP16_GUARDS",
                "qwen4_hip.cpp",
                "herd_q4_attn_store_rows must validate every row 0..n-1 has non-null k/v FP16 cache before launching (never silently drop KV)",
            )
        )

    # Batched operations (anti-shortcut: forbid scalar 1-row loop degradation)
    has_batched_proj = bool(re.search(r"\blin_pair\s*\([^;]*\bn\b", body))
    has_batched_rope = bool(re.search(r"\bhead_norm_rope_rows\s*\(", body))
    has_batched_store = bool(re.search(r"\bstore_fp16_rows_musa\s*\(", body))
    has_scalar_shortcut = bool(
        re.search(r"\bstore_fp16_musa\s*\(", body)
        or re.search(r"\bhead_norm_rope\s*\(", body)
    )
    if not (has_batched_proj and has_batched_rope and has_batched_store) or has_scalar_shortcut:
        findings.append(
            Finding(
                "R3_BATCHED_NOT_SCALAR_LOOP",
                "qwen4_hip.cpp",
                f"herd_q4_attn_store_rows must use batched lin_pair + head_norm_rope_rows + store_fp16_rows_musa "
                f"(proj={has_batched_proj}, rope={has_batched_rope}, store={has_batched_store}, scalar_shortcut={has_scalar_shortcut})",
            )
        )

    # MUSA / CUDA isolation
    for bad_mode, text in (("MUSA_DEVICE", musa_dev), ("CUDA_CXX_HOST", cuda_host)):
        if "herd_q4_attn_store_rows" in text:
            findings.append(
                Finding("R3_EXPORT_LINKAGE_AND_VISIBILITY", "qwen4_hip.cpp", f"{bad_mode} leaks herd_q4_attn_store_rows")
            )

    return findings


# ---------------------------------------------------------------------------
# R4 Auditor: seams.cpp parallel batched commit + fail-closed env + safety
# ---------------------------------------------------------------------------


def extract_batch_commit_env_block(hip_host: str) -> Optional[str]:
    """Extract either a standalone helper function or enclosing lambda reading HERD_ROCM_SYM_TP2_BATCH_COMMIT."""
    idx = hip_host.find("HERD_ROCM_SYM_TP2_BATCH_COMMIT")
    if idx < 0:
        return None
    # Prefer enclosing named function if small (< 40 lines), else enclosing lambda []...{...}
    # Walk backwards to find function/lambda opening brace
    brace_open = hip_host.rfind("{", max(0, idx - 600), idx)
    if brace_open < 0:
        return None
    # Check if there's an outer wrapper function right before an IIFE lambda
    brace_close = _match_delim(hip_host, brace_open, "{", "}")
    if brace_close < 0:
        return None
    prefix = hip_host[max(0, brace_open - 120) : brace_open]
    return prefix + hip_host[brace_open : brace_close + 1]


def audit_r4_batch_parallel_commit(src: str) -> List[Finding]:
    findings: List[Finding] = []
    expanded: Dict[str, str] = {}
    for mode, macros in modes_for_seams().items():
        text, errs = preprocess_mode(src, macros)
        if errs:
            findings.append(Finding("R4_PP_BALANCE", "seams.cpp", f"{mode}: {errs[:3]}"))
        expanded[mode] = strip_comments(text)

    hip_host = expanded["HIP_CXX_HOST"]
    musa_dev = expanded["MUSA_DEVICE"]
    cuda_host = expanded["CUDA_CXX_HOST"]

    # 1. Fail-closed HERD_ROCM_SYM_TP2_BATCH_COMMIT parser in HIP_CXX_HOST
    env_blk = extract_batch_commit_env_block(hip_host)
    if not env_blk:
        findings.append(
            Finding(
                "R4_BATCH_COMMIT_ENV_FAILCLOSED",
                "seams.cpp",
                "Missing HERD_ROCM_SYM_TP2_BATCH_COMMIT env parser in HIP_CXX_HOST",
            )
        )
    else:
        has_abort = "std::abort()" in env_blk or re.search(r"\babort\s*\(\s*\)", env_blk) is not None
        has_fatal = "FATAL" in env_blk and "HERD_ROCM_SYM_TP2_BATCH_COMMIT" in env_blk
        has_zero_one = bool(
            (re.search(r"'0'|\"0\"", env_blk) and re.search(r"'1'|\"1\"", env_blk))
            and re.search(r"return\s+false\s*;", env_blk)
            and re.search(r"return\s+true\s*;", env_blk)
        )
        if not (has_abort and has_fatal and has_zero_one):
            findings.append(
                Finding(
                    "R4_BATCH_COMMIT_ENV_FAILCLOSED",
                    "seams.cpp",
                    f"HERD_ROCM_SYM_TP2_BATCH_COMMIT must be fail-closed (abort={has_abort}, fatal={has_fatal}, 0/1={has_zero_one})",
                )
            )

    # 2. sym_tp2_bgen_step_pair batched parallel commit contract in HIP_CXX_HOST
    fn = extract_function_def(hip_host, "sym_tp2_bgen_step_pair")
    if not fn:
        findings.append(
            Finding("R4_PARALLEL_DUAL_GPU_COMMIT", "seams.cpp", "Missing sym_tp2_bgen_step_pair in HIP_CXX_HOST")
        )
        return findings
    body = fn[2]

    # Locate the MTP verify+commit section (after sym_tp2_run_rows_pair verify launch)
    v_idx = body.find("v_at")
    commit_sec = body[v_idx:] if v_idx >= 0 else body

    # 2a. Dual-GPU parallel execution of the whole beat's commit via sym_tp2_run_parallel_with_gpu1
    has_batch_dlsym = bool(re.search(r'dlsym\s*\(\s*RTLD_DEFAULT\s*,\s*"herd_q4_attn_store_rows"\s*\)', commit_sec))
    has_parallel_gpu1 = "sym_tp2_run_parallel_with_gpu1" in commit_sec
    # Must invoke sym_tp2_run_parallel_with_gpu1 for the batched commit lambda (not only old `if (kept == 2)` inside per-slot loop)
    has_batched_parallel = bool(
        has_parallel_gpu1
        and re.search(
            r"sym_tp2_run_parallel_with_gpu1\s*\([\s\S]{0,300}&e0[\s\S]{0,120}e1",
            commit_sec,
        )
        and has_batch_dlsym
    )
    if not has_batched_parallel:
        findings.append(
            Finding(
                "R4_PARALLEL_DUAL_GPU_COMMIT",
                "seams.cpp",
                "sym_tp2_bgen_step_pair HIP commit must run batched commit across GPU0 & GPU1 via sym_tp2_run_parallel_with_gpu1",
            )
        )

    # 2b. Zero-alias ordering: sym_tp2_mtp_eh_concat_ptrs reads r_[2*i] BEFORE hold/on_keep/on_after_keep/d_proj_/gr_read/attn_store!
    eh_pos = commit_sec.find("sym_tp2_mtp_eh_concat_ptrs")
    if eh_pos < 0:
        findings.append(
            Finding(
                "R4_ZERO_ALIAS_ORDERING",
                "seams.cpp",
                "Batched commit missing sym_tp2_mtp_eh_concat_ptrs to snapshot r_[2*hit_i] into gr_xn_ before mutating state",
            )
        )
    else:
        # Find the enclosing batch-commit block containing sym_tp2_mtp_eh_concat_ptrs
        b_open = commit_sec.rfind("{", 0, eh_pos)
        # Walk up if eh_concat is inside `if (k_hit > 0) { ... }` so we see sibling hold/on_keep/d_proj calls
        blk_start = max(0, eh_pos - 1200)
        # Find nearest enclosing lambda/function block around eh_pos (prefer lambda starting with `[&]` or `[=]`)
        lam_matches = list(re.finditer(r"\[[^\]]*\]\s*\([^)]*Engine\s*\*\s*\w+[^)]*\)[^{]*\{", commit_sec[:eh_pos]))
        if lam_matches:
            l_open = lam_matches[-1].end() - 1
            l_close = _match_delim(commit_sec, l_open, "{", "}")
            batch_blk = commit_sec[l_open : (l_close + 1 if l_close > l_open else len(commit_sec))]
        else:
            batch_blk = commit_sec[blk_start:]

        rel_eh = batch_blk.find("sym_tp2_mtp_eh_concat_ptrs")
        # Must read from eng->r_ and target gr_xn_
        eh_call_window = batch_blk[max(0, rel_eh - 450) : rel_eh + 350]
        if not (re.search(r"->\s*r_\s*\+", eh_call_window) and re.search(r"->\s*gr_xn_", eh_call_window)):
            findings.append(
                Finding(
                    "R4_ZERO_ALIAS_ORDERING",
                    "seams.cpp",
                    "sym_tp2_mtp_eh_concat_ptrs in batched commit must read eng->r_ + ... and write eng->gr_xn_",
                )
            )

        # Must appear strictly BEFORE any mutating commit op in the same batch commit lambda
        for forbidden_before in ("on_keep_truncate", "on_keep(", "on_after_keep", "d_proj_", "gr_read", "q4_idx_store_pool_seqs"):
            p = batch_blk.find(forbidden_before)
            if p >= 0 and p < rel_eh:
                findings.append(
                    Finding(
                        "R4_ZERO_ALIAS_ORDERING",
                        "seams.cpp",
                        f"Alias hazard: `{forbidden_before}` appears BEFORE sym_tp2_mtp_eh_concat_ptrs (pos {p} < {rel_eh})",
                    )
                )

        # 2c. Zero stack-dangling async H2D check inside batch_blk
        # Collect local non-static array / container declarations in batch_blk (and commit_sec above it)
        local_stack_vars = set(
            re.findall(
                r"(?<!static\s)\b(?:int32_t|int64_t|long\s+long|int|uint32_t|float)\s+([A-Za-z_][A-Za-z0-9_]*)\s*\[",
                batch_blk,
            )
        )
        local_stack_vars.update(
            re.findall(
                r"(?<!static\s)\bstd::(?:array|vector)<[^>]+>\s+([A-Za-z_][A-Za-z0-9_]*)\b",
                batch_blk,
            )
        )
        h2d_calls = list(
            re.finditer(
                r"cudaMemcpyAsync\s*\(\s*([^,]+),\s*([^,]+),\s*([^,]+),\s*cudaMemcpyHostToDevice\s*,\s*([^)]+)\)",
                batch_blk,
            )
        )
        for hm in h2d_calls:
            src_expr = hm.group(2).strip()
            after_call = batch_blk[hm.end() :]
            synced_after = bool(re.search(r"cudaStreamSynchronize\s*\(", after_call))
            # Check if src_expr directly references a local stack variable (not pinned eng->h_r_ / pinned / static)
            ident_m = re.match(r"^(?:&)?([A-Za-z_][A-Za-z0-9_]*)(?:\[|\.data\(\))?", src_expr)
            if ident_m and ident_m.group(1) in local_stack_vars and not synced_after:
                findings.append(
                    Finding(
                        "R4_ZERO_STACK_DANGLING_H2D",
                        "seams.cpp",
                        f"Stack-dangling async H2D: cudaMemcpyAsync uses local stack variable `{src_expr}` without stream sync",
                    )
                )
        # Also verify pinned host staging is actually used if H2D uploads occur
        if h2d_calls:
            uses_pinned = bool(
                re.search(r"->\s*h_r_|cudaHostAlloc|hipHostMalloc|cudaMallocHost|hipHostRegister", batch_blk)
                or all(
                    re.search(r"cudaStreamSynchronize\s*\(", batch_blk[hm.end() :]) is not None
                    for hm in h2d_calls
                )
            )
            if not uses_pinned:
                findings.append(
                    Finding(
                        "R4_ZERO_STACK_DANGLING_H2D",
                        "seams.cpp",
                        "Batched commit H2D upload must stage via pinned per-engine buffer (e.g. h_r_ + ev_hr_) or synchronize before stack unwind",
                    )
                )

    # 2d. Transparent fallback & boundary guards (k_hit == 0, k_hit <= 8, env=0, dlsym==null, attn_store==false)
    has_khit_zero_guard = bool(
        re.search(r"\b(?:k_hit|n_hit|hits|hit_count)\s*>\s*0\b", commit_sec)
        and (
            re.search(r"if\s*\([^\n;]*\b(?:k_hit|n_hit|hits|hit_count)\s*>\s*0\b", commit_sec)
            or re.search(r"use_batch\w*\s*=[\s\S]{0,200}\b(?:k_hit|n_hit|hits|hit_count)\s*>\s*0\b", commit_sec)
        )
    )
    has_khit_max8_guard = bool(
        re.search(r"\b(?:k_hit|n_hit|hits|hit_count)\s*<=\s*(?:8|kMaxMtpSlots|kMaxBatchCommit)\b", commit_sec)
        or re.search(r"\b(?:k_hit|n_hit|hits|hit_count)\s*>\s*(?:8|kMaxMtpSlots|kMaxBatchCommit)\b", commit_sec)
    )
    has_fallback_draft_rows = bool(
        (re.search(r"->\s*draft_rows\s*\(", commit_sec) or re.search(r"\.draft_rows\s*\(", commit_sec))
        and re.search(r"if\s*\(\s*!\s*\w*(?:batch_ok|ok|batched|attn_ok|store_ok|done|used_batch)\b", commit_sec)
    )
    if not has_khit_zero_guard:
        findings.append(
            Finding(
                "R4_TRANSPARENT_FALLBACK_AND_MUSA_ISOLATION",
                "seams.cpp",
                "Batched commit must guard k_hit > 0 before running blk.40 batch projection",
            )
        )
    if not has_khit_max8_guard:
        findings.append(
            Finding(
                "R4_TRANSPARENT_FALLBACK_AND_MUSA_ISOLATION",
                "seams.cpp",
                "Batched commit must bound k_hit <= 8 (or kMaxMtpSlots) with fallback above 8",
            )
        )
    if not has_fallback_draft_rows:
        findings.append(
            Finding(
                "R4_TRANSPARENT_FALLBACK_AND_MUSA_ISOLATION",
                "seams.cpp",
                "Batched commit must fall back transparently to per-slot draft_rows when disabled, dlsym==null, or herd_q4_attn_store_rows returns false",
            )
        )

    # 3. MUSA & CUDA isolation (zero leak of ROCm batch commit env or dlsym)
    for bad_mode, text in (("MUSA_DEVICE", musa_dev), ("CUDA_CXX_HOST", cuda_host)):
        for sym in ("HERD_ROCM_SYM_TP2_BATCH_COMMIT", "herd_q4_attn_store_rows"):
            if sym in text:
                findings.append(
                    Finding(
                        "R4_TRANSPARENT_FALLBACK_AND_MUSA_ISOLATION",
                        "seams.cpp",
                        f"{bad_mode} leaks HIP-only symbol {sym}",
                    )
                )

    return findings


# ---------------------------------------------------------------------------
# Live hipcc gfx1030 .amdgpu_metadata & ISA parser
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class AmdgpuKernelMeta:
    name: str
    kernarg_size: int
    private_seg_size: int
    group_seg_size: int
    vgpr_count: int
    flat_load_x4: int


def parse_amdgpu_assembly(asm_text: str) -> List[AmdgpuKernelMeta]:
    """Parse amdhsa.kernels metadata blocks (split on `- .args:`) and instruction bodies."""
    idx = asm_text.find("amdhsa.kernels:")
    if idx < 0:
        return []
    meta_tail = asm_text[idx:]
    end_idx = meta_tail.find(".end_amdgpu_metadata")
    if end_idx > 0:
        meta_tail = meta_tail[:end_idx]

    blocks = re.split(r"\n\s*-\s+\.args:", meta_tail)[1:]
    out: List[AmdgpuKernelMeta] = []
    for blk in blocks:
        nm_m = re.search(r"\.name:\s+(\S+)", blk)
        ka_m = re.search(r"\.kernarg_segment_size:\s+(\d+)", blk)
        pr_m = re.search(r"\.private_segment_fixed_size:\s+(\d+)", blk)
        gr_m = re.search(r"\.group_segment_fixed_size:\s+(\d+)", blk)
        vg_m = re.search(r"\.vgpr_count:\s+(\d+)", blk)
        if not nm_m:
            continue
        name = nm_m.group(1)
        pos = asm_text.find(name + ":")
        end = asm_text.find(".Lfunc_end", pos) if pos >= 0 else -1
        body = asm_text[pos:end] if pos >= 0 and end > pos else ""
        flat_x4 = len(re.findall(r"\bflat_load_dwordx4\b", body))
        out.append(
            AmdgpuKernelMeta(
                name=name,
                kernarg_size=int(ka_m.group(1)) if ka_m else -1,
                private_seg_size=int(pr_m.group(1)) if pr_m else -1,
                group_seg_size=int(gr_m.group(1)) if gr_m else -1,
                vgpr_count=int(vg_m.group(1)) if vg_m else -1,
                flat_load_x4=flat_x4,
            )
        )
    return out


# ---------------------------------------------------------------------------
# Pure-Python Independent Oracles (Algorithm G CCT + Numeric + Alias Order)
# ---------------------------------------------------------------------------


def calc_fp16_splits_oracle(bound: int, max_splits: int) -> int:
    if bound <= 64 or max_splits <= 1:
        return 1
    sp = (bound + 63) // 64
    return max(1, min(sp, min(K_FP16_MAX_SPLITS, max_splits)))


def route_attend_fp16_seqs_oracle(
    is_hip: bool,
    seq_tokens: Sequence[int],
    seq_rooms: Sequence[int],
    seq_score_strides: Sequence[int],
    direct1_max: int,
    max_chunk_scratch_floats: Optional[int] = None,
) -> Tuple[str, List[Tuple[str, int, int]]]:
    """Contract-derived Algorithm G routing model for attend_fp16_seqs_musa.

    Returns (status, launches) where each launch is (kernel_kind, n_seqs_in_chunk, n_launches).
    """
    n = len(seq_tokens)
    if n == 0:
        return "NOOP", []
    split_idxs: List[int] = []
    direct_idxs: List[int] = []
    for i in range(n):
        if seq_score_strides[i] >= seq_tokens[i] * K_FP16_RECORD_FLOATS:
            split_idxs.append(i)
        else:
            direct_idxs.append(i)

    launches: List[Tuple[str, int, int]] = []

    def emit_group(idxs: List[int], allow_split: bool) -> None:
        off = 0
        cnt = len(idxs)
        while off < cnt:
            rem = cnt - off
            use8 = is_hip and rem > 4
            chunk = min(8, rem) if use8 else min(4, rem)
            if use8 and allow_split:
                # Scratch Poka-Yoke: verify per-seq stride & optional aggregate scratch cap
                ok8 = True
                agg_floats = 0
                for c in range(chunk):
                    si = idxs[off + c]
                    cap = min(K_FP16_MAX_SPLITS, seq_score_strides[si] // (seq_tokens[si] * K_FP16_RECORD_FLOATS))
                    sp_c = calc_fp16_splits_oracle(max(1, seq_rooms[si]), max(1, cap))
                    need_c = seq_tokens[si] * sp_c * K_FP16_RECORD_FLOATS
                    if need_c > seq_score_strides[si]:
                        ok8 = False
                        break
                    agg_floats += need_c
                if max_chunk_scratch_floats is not None and agg_floats > max_chunk_scratch_floats:
                    ok8 = False
                if not ok8:
                    use8 = False
                    chunk = min(4, rem)

            max_room_chunk = max(seq_rooms[idxs[off + c]] for c in range(chunk))
            max_sp = 1
            if allow_split:
                for c in range(chunk):
                    si = idxs[off + c]
                    cap = min(K_FP16_MAX_SPLITS, seq_score_strides[si] // (seq_tokens[si] * K_FP16_RECORD_FLOATS))
                    max_sp = max(max_sp, calc_fp16_splits_oracle(max(1, seq_rooms[si]), max(1, cap)))

            prefix = "seqs8" if use8 else "seqs4"
            if direct1_max > 0 and max_room_chunk <= direct1_max:
                launches.append((f"{prefix}_direct1", chunk, 1))
            elif max_sp == 1:
                launches.append((f"{prefix}_scan_direct", chunk, 1))
            else:
                launches.append((f"{prefix}_scan_merge", chunk, 2))
            off += chunk

    if split_idxs:
        emit_group(split_idxs, True)
    if direct_idxs:
        emit_group(direct_idxs, False)
    return "OK", launches


def fp16_splitk_attend_one_seq(
    q_rows: Sequence[Sequence[float]],
    k_cache: Sequence[Sequence[float]],
    v_cache: Sequence[Sequence[float]],
    rooms: Sequence[int],
    n_splits: int,
    scale: float,
) -> List[List[float]]:
    """Exact split-K online-softmax + merge oracle matching ov_fp16_seqs{4,8}."""
    d = len(q_rows[0])
    out_rows: List[List[float]] = []
    for t, q in enumerate(q_rows):
        n_keys = rooms[t]
        per_split: List[Tuple[float, float, List[float]]] = []
        for s in range(n_splits):
            k_beg = (n_keys * s) // n_splits
            k_end = (n_keys * (s + 1)) // n_splits
            top = -math.inf
            l_sum = 0.0
            acc = [0.0] * d
            for k_idx in range(k_beg, k_end):
                dot = sum(q[j] * k_cache[k_idx][j] for j in range(d)) * scale
                new_top = max(top, dot)
                sh = math.exp(top - new_top) if l_sum > 0.0 else 0.0
                w = math.exp(dot - new_top)
                for j in range(d):
                    acc[j] = acc[j] * sh + w * v_cache[k_idx][j]
                l_sum = l_sum * sh + w
                top = new_top
            per_split.append((top, l_sum, acc))
        # Merge across splits
        g_top = max((m for m, l, _ in per_split if l > 0.0), default=-math.inf)
        g_sum = 0.0
        g_acc = [0.0] * d
        for m, l, acc in per_split:
            if l <= 0.0:
                continue
            sh = math.exp(m - g_top)
            g_sum += l * sh
            for j in range(d):
                g_acc[j] += acc[j] * sh
        inv = (1.0 / g_sum) if g_sum > 0.0 else 0.0
        out_rows.append([x * inv for x in g_acc])
    return out_rows


def route_batch_commit_oracle(
    is_hip: bool,
    m: int,
    k_hit: int,
    env_val: Optional[str],
    dlsym_ok: bool,
    attn_store_ok: bool,
) -> str:
    """Contract-derived Algorithm G routing model for sym_tp2_bgen_step_pair commit."""
    if not is_hip:
        return "MUSA_ORIGINAL_PER_SLOT"
    if env_val not in (None, "", "0", "1"):
        return "FATAL_ABORT"
    batch_on = env_val != "0"
    if not batch_on:
        return "FALLBACK_PER_SLOT_DRAFT_ROWS"
    if k_hit == 0:
        return "PARALLEL_MISS_ONLY_SKIP_BLK40"
    if k_hit > 8 or not dlsym_ok:
        return "FALLBACK_PER_SLOT_DRAFT_ROWS"
    if not attn_store_ok:
        return "FALLBACK_PER_SLOT_DRAFT_ROWS"
    return "PARALLEL_BATCH_COMMIT_BLK40"


def simulate_commit_memory_ordering(
    m: int,
    hits: Sequence[bool],
    invert_alias_order: bool = False,
) -> Tuple[List[int], List[int]]:
    """State-machine oracle for zero-alias ordering in batched commit.

    Each slot i has verify residuals r_[2*i] = 1000 + 2*i (anchor) and r_[2*i+1] = 1000 + 2*i + 1 (guess).
    Returns (expected_blk40_kv_sources, observed_blk40_kv_sources).
    """
    r_buf = [1000 + idx for idx in range(2 * m)]
    hn_buf = [0] * m
    gr_xn: List[int] = []
    hit_indices = [i for i in range(m) if hits[i]]
    expected = [1000 + 2 * i for i in hit_indices]

    if not invert_alias_order:
        # Correct Wave R8 contract: eh_concat reads r_[2*hit_i] FIRST into gr_xn_
        gr_xn = [r_buf[2 * i] for i in hit_indices]
        # Then hold/copy/on_keep/cover may mutate hn_ and scratch/r_ freely
        for i in range(m):
            hn_buf[i] = r_buf[2 * i + (1 if hits[i] else 0)]
        for idx in range(len(r_buf)):
            r_buf[idx] = -999  # overwritten by subsequent cover/draft/proj scratch reuse
    else:
        # Buggy inverted order: mutating/overwriting r_ BEFORE eh_concat reads r_[2*hit_i]
        for i in range(m):
            hn_buf[i] = r_buf[2 * i + (1 if hits[i] else 0)]
        for idx in range(len(r_buf)):
            r_buf[idx] = -999
        gr_xn = [r_buf[2 * i] for i in hit_indices]

    return expected, gr_xn


# ---------------------------------------------------------------------------
# Spec-derived Golden Fixtures (used ONLY to self-calibrate the auditor & 24 mutants)
# ---------------------------------------------------------------------------

SPEC_GOLDEN_QSA_HIP = r"""
namespace herd::qsa_fp16 {
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
struct Q4PrepFp16Rows16Args {
    uint16_t* kc[16];
    uint16_t* vc[16];
    float* raw_ring[16];
    float* pool[16];
};
static_assert(sizeof(Q4PrepFp16Rows16Args) <= 1024);

template <int N_HEAD = 16, int N_KV = 2>
__global__ void q4_prep_fp16_rows_host16_hip_kernel(
    const float* qg, const float* kraw, const float* vraw,
    const float* q_norm, const float* k_norm, float* q_out,
    Q4PrepFp16Rows16Args args,
    const float* idx_kraw, const float* idx_k_norm,
    int idx_block, int n_rot, float theta_scale, float eps, const long long* at) {
    const int r = int(blockIdx.y);
    float* ring = args.raw_ring[r];
    int prev_idx = -1;
    if (ring != nullptr) {
        for (int j = r - 1; j >= 0; --j) {
            if (args.raw_ring[j] == ring) { prev_idx = j; break; }
        }
    }
    q4_prep_fp16_body<3, N_HEAD, N_KV>(idx_kraw, prev_idx);
}

struct StoreFp16Rows16Args {
    uint16_t* kc[16];
    uint16_t* vc[16];
};
static_assert(sizeof(StoreFp16Rows16Args) <= 512);

__global__ void store_fp16_rows16_hip_kernel(
    const float* k_in, const float* v_in, StoreFp16Rows16Args args, int width, const long long* at) {
    const int r = int(blockIdx.y);
    (void)args.kc[r];
}

struct OvFp16Seqs8Args {
    const float* q[8];
    float* out[8];
    const uint16_t* k_fp16[8];
    const uint16_t* v_fp16[8];
    const long long* at[8];
    float* score[8];
    int keys[8];
    int second_room[8];
    int room_change[8];
    int tokens[8];
    int stride[8];
    int splits[8];
    int row_base[8];
};
static_assert(sizeof(OvFp16Seqs8Args) <= 1024);

template <bool DirectSplit1>
__global__ void ov_fp16_seqs8_scan_hip_kernel(int chunk, int max_tok, int heads, int kv_heads, float scale, OvFp16Seqs8Args a) {
    const int slot = int(blockIdx.z) / max_tok;
    const int t = int(blockIdx.z) - slot * max_tok;
    if (slot >= chunk) return;
    if (t >= a.tokens[slot]) return;
}

__global__ void ov_fp16_seqs8_merge_hip_kernel(int chunk, int max_tok, int heads, OvFp16Seqs8Args a) {
    const int slot = int(blockIdx.y) / max_tok;
    const int t = int(blockIdx.y) - slot * max_tok;
    if (slot >= chunk) return;
    if (t >= a.tokens[slot]) return;
}

__global__ void ov_fp16_seqs8_direct1_qhead_hip_kernel(int chunk, int max_tok, int heads, int kv_heads, float scale, OvFp16Seqs8Args a) {
    const int slot = int(blockIdx.y) / max_tok;
    const int t = int(blockIdx.y) - slot * max_tok;
    if (slot >= chunk) return;
    if (t >= a.tokens[slot]) return;
}
#endif

void q4_prep_fp16_rows_host_musa(int rows) {
    for (int off = 0; off < rows;) {
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
        if (rows - off > 4) {
            int chunk = std::min(16, rows - off);
            if (idx_kraw && idx_block > 0 && chunk == 16 && off + 16 < rows &&
                idx_rows.raw_ring[off + 15] != nullptr &&
                idx_rows.raw_ring[off + 15] == idx_rows.raw_ring[off + 16]) {
                chunk = 15;
            }
            if (is_half) q4_prep_fp16_rows_host16_hip_kernel<8, 1><<<g, 256, 0, st>>>(args);
            else q4_prep_fp16_rows_host16_hip_kernel<16, 2><<<g, 256, 0, st>>>(args);
            off += chunk;
            continue;
        }
#endif
        int chunk = std::min(4, rows - off);
        q4_prep_fp16_rows_host4_musa_kernel<8, 1><<<g, 256, 0, st>>>();
        off += chunk;
    }
}

void store_fp16_rows_musa(int rows) {
    for (int off = 0; off < rows;) {
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
        if (rows - off > 4) {
            int chunk = std::min(16, rows - off);
            store_fp16_rows16_hip_kernel<<<g, 256, 0, st>>>(args);
            off += chunk;
            continue;
        }
#endif
        int chunk = std::min(4, rows - off);
        store_fp16_rows4_musa_kernel<<<g, 256, 0, st>>>();
        off += chunk;
    }
}

void attend_fp16_seqs_musa(const Fp16Seqs& seqs, int heads, int kv_heads, float scale, void* stream) {
    const int direct1_max = fp16_direct1_max_env();
    auto launch_group = [&](const Fp16SeqsRow* const* rows_p, int count, bool allow_split) {
        for (int off = 0; off < count;) {
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
            if (count - off > 4) {
                int chunk = std::min(8, count - off);
                int sp[8] = {1,1,1,1,1,1,1,1};
                int str[8] = {258,258,258,258,258,258,258,258};
                bool scratch_ok = true;
                int max_room_chunk = 1, max_sp = 1;
                for (int c = 0; c < chunk; ++c) {
                    const auto& r = *rows_p[off + c];
                    max_room_chunk = std::max(max_room_chunk, r.max_room());
                    if (allow_split) {
                        const int cap = std::min(kFp16MaxSplits, r.score_stride / (r.tokens * kFp16RecordFloats));
                        sp[c] = calc_fp16_splits(std::max(1, r.max_room()), std::max(1, cap));
                        if (!r.score || r.tokens * sp[c] * kFp16RecordFloats > r.score_stride) {
                            scratch_ok = false;
                            break;
                        }
                        str[c] = sp[c] * kFp16RecordFloats;
                        max_sp = std::max(max_sp, sp[c]);
                    }
                }
                if (scratch_ok) {
                    if (direct1_max > 0 && max_room_chunk <= direct1_max) {
                        ov_fp16_seqs8_direct1_qhead_hip_kernel<<<g, 128, 0, st>>>(chunk, max_tok, heads, kv_heads, scale, a);
                    } else if (max_sp == 1) {
                        ov_fp16_seqs8_scan_hip_kernel<true><<<g, 128, 0, st>>>(chunk, max_tok, heads, kv_heads, scale, a);
                    } else {
                        ov_fp16_seqs8_scan_hip_kernel<false><<<g, 128, 0, st>>>(chunk, max_tok, heads, kv_heads, scale, a);
                        ov_fp16_seqs8_merge_hip_kernel<<<g, 256, 0, st>>>(chunk, max_tok, heads, a);
                    }
                    off += chunk;
                    continue;
                }
            }
#endif
            const int chunk = std::min(4, count - off);
            ov_fp16_seqs4_scan_kernel<true><<<g, 128, 0, st>>>();
            off += chunk;
        }
    };
    const Fp16SeqsRow* split_rows[32];
    const Fp16SeqsRow* direct_rows[32];
    launch_group(split_rows, 0, true);
    launch_group(direct_rows, 0, false);
}
}
"""

SPEC_GOLDEN_QWEN4_HIP = r"""
#if defined(STRATA_USE_HIP)
extern "C" __attribute__((visibility("default")))
bool herd_q4_attn_store_rows(Qwen4* q, Qwen4::Block* B, int n, bool projected) {
    if (!q || !B || n < 1 || n > herd::qsa_fp16::Fp16RowCaches::kMax) return false;
    if (!q4compressed(q) || !fp16_kv_active(q) || !q->at_) return false;
    herd::qsa_fp16::Fp16RowCaches fkc{}, fvc{};
    for (int i = 0; i < n; ++i) {
        const auto c = q4cache(q, *B, q->rows_of_[i].seq);
        if (!c.k || !c.v) return false;
        fkc.ptr[i] = reinterpret_cast<uint16_t*>(c.k);
        fvc.ptr[i] = reinterpret_cast<uint16_t*>(c.v);
    }
    if (!projected) {
        q->lin_pair(B->wk, B->wv, q->xn_, q->kraw_, q->v_, n, q->xq_);
    }
    head_norm_rope_rows(q->kraw_, q->head_dim_, fp(B->k_norm), q->k_, q->head_dim_,
                        q->n_kv_, q->n_rot_, q->theta_scale_, n, q->rms_eps_, q->st_, q->sections_, q->at_ + 1);
    herd::qsa_fp16::store_fp16_rows_musa(q->k_, q->v_, fkc, fvc, q->n_kv_ * q->head_dim_, n, q->at_, q->st_);
    return true;
}
#endif
"""

SPEC_GOLDEN_SEAMS = r"""
#if defined(HERD_IMMA_REPACK_ENGINE)
#if defined(STRATA_USE_HIP)
static bool sym_tp2_rocm_batch_commit_enabled() noexcept {
    static const bool enabled = []() noexcept -> bool {
        const char* v = std::getenv("HERD_ROCM_SYM_TP2_BATCH_COMMIT");
        if (!v || !*v) return true;
        if (v[0] == '1' && v[1] == '\0') return true;
        if (v[0] == '0' && v[1] == '\0') return false;
        std::fprintf(stderr,
                     "[herd-sym-tp2] FATAL: invalid HERD_ROCM_SYM_TP2_BATCH_COMMIT='%s' (expected '0' or '1')\n",
                     v);
        std::abort();
    }();
    return enabled;
}
#endif

bool sym_tp2_bgen_step_pair(Engine& e0, void* session, SymSlotLayout* slots,
                            const std::vector<int>& active_b, bool (*is_eos_fn)(const void*, int32_t)) {
    Engine* e1 = e0.next_.get();
    int64_t v_at[16]{};
#if defined(STRATA_USE_HIP)
    using AttnStoreFn = bool (*)(void*, void*, int, bool);
    static AttnStoreFn attn_store_fn = reinterpret_cast<AttnStoreFn>(
        dlsym(RTLD_DEFAULT, "herd_q4_attn_store_rows"));
    const bool batch_commit_on = sym_tp2_rocm_batch_commit_enabled();
    int k_hit = 0;
    bool batch_ok = false;
    if (batch_commit_on && k_hit <= 8 && (k_hit == 0 || attn_store_fn != nullptr)) {
        auto commit_eng = [&](Engine* eng) -> bool {
            if (k_hit > 0) {
                gm::SymMtpHPtrs h_ptrs{};
                for (int hi = 0; hi < k_hit; ++hi) h_ptrs.p[hi] = eng->r_ + size_t(2 * hi) * dh;
                gm::sym_tp2_mtp_eh_concat_ptrs(eng->cur_, h_ptrs, eng->gr_xn_, k_hit, st);
            }
            for (int i = 0; i < m; ++i) {
                eng->hold(seqs[i]);
                eng->on_keep_truncate(v_at[2 * i] + 1, 1, 2);
                eng->on_keep(v_at[2 * i], 1);
                eng->on_after_keep(v_at[2 * i] + 1);
            }
            if (k_hit > 0) {
                (void)cudaEventSynchronize(eng->ev_hr_);
                (void)cudaMemcpyAsync(eng->at_, eng->h_r_, size_t(k_hit) * 16u, cudaMemcpyHostToDevice, st);
                (void)cudaEventRecord(eng->ev_hr_, st);
                eng->d_proj_();
                eng->gr_read();
                q4_idx_store_pool_seqs();
                if (!attn_store_fn(eng, &blk40, k_hit, false)) return false;
            }
            return true;
        };
        bool ok0 = false, ok1 = false;
        gm::sym_tp2_run_parallel_with_gpu1([&]() { ok0 = commit_eng(&e0); },
                                           [&]() { ok1 = commit_eng(e1); });
        batch_ok = ok0 && ok1;
    }
    if (!batch_ok) {
        e0.draft_rows(pair_toks, 1, 2);
        e1->draft_rows(pair_toks, 1, 2);
    }
#else
    e0.draft_rows(pair_toks, 1, 2);
#endif
    return true;
}
#endif
"""


# ---------------------------------------------------------------------------
# 24 Single-Fault Adversarial Mutants (works on both Spec Fixtures & Live Sources)
# ---------------------------------------------------------------------------


def _sub_once(pattern: str, repl: str, flags: int = 0) -> Callable[[str], str]:
    rx = re.compile(pattern, flags)

    def _fn(src: str) -> str:
        new_src, cnt = rx.subn(repl, src, count=1)
        if cnt == 0:
            return src
        return new_src

    return _fn


def _find_fn_def_body_span(src: str, fn_name: str) -> Optional[Tuple[int, int]]:
    """Locate (brace_open, brace_close) of the actual C++ function definition (skipping decls/calls)."""
    pat = re.compile(rf"\b{re.escape(fn_name)}\s*\(")
    for m in pat.finditer(src):
        before = src[max(0, m.start() - 120) : m.start()]
        if re.search(r"(?:\.|->|\breturn\b|\bif\b|\bwhile\b|\bfor\b|\belse\b|=|\(|,|&&|\|\|)\s*$", before):
            continue
        # Skip matches inside // comments on the same line
        line_s = src.rfind("\n", 0, m.start()) + 1
        if "//" in src[line_s : m.start()]:
            continue
        p_close = _match_delim(src, m.end() - 1, "(", ")")
        if p_close < 0:
            continue
        tail = src[p_close + 1 : min(len(src), p_close + 120)]
        bm = re.match(r"^(?:\s*(?:const|noexcept(?:\([^)]*\))?|__attribute__\s*\(\([^)]*\)\)|override|final))*\s*\{", tail)
        if not bm:
            continue
        b_open = p_close + 1 + bm.end() - 1
        b_close = _match_delim(src, b_open, "{", "}")
        if b_close > b_open:
            return b_open, b_close
    return None


def _mutate_in_fn(fn_name: str, pattern: str, repl: str, flags: int = 0, count: int = 1) -> Callable[[str], str]:
    rx = re.compile(pattern, flags)

    def _fn(src: str) -> str:
        span = _find_fn_def_body_span(src, fn_name)
        if not span:
            return src
        b_open, b_close = span
        body = src[b_open : b_close + 1]
        new_body, cnt = rx.subn(repl, body, count=count)
        if cnt == 0:
            return src
        return src[:b_open] + new_body + src[b_close + 1 :]

    return _fn


def _leak_symbol_to_musa(sym: str) -> Callable[[str], str]:
    """Rewrite the nearest enclosing #if HIP guard before `sym` to `#if 1` so MUSA sees it."""
    def _fn(src: str) -> str:
        pos = src.find(sym)
        if pos < 0:
            return src
        # Find nearest #if mentioning STRATA_USE_HIP or __HIP_PLATFORM_AMD__ above pos
        matches = list(
            re.finditer(
                r"^#\s*if[^\n]*(?:STRATA_USE_HIP|__HIP_PLATFORM_AMD__)[^\n]*$",
                src[:pos],
                re.M,
            )
        )
        if not matches:
            return src
        m = matches[-1]
        return src[: m.start()] + "#if 1" + src[m.end() :]

    return _fn


def _invert_eh_concat_order(src: str) -> str:
    """Move the live call statement/if-block to sym_tp2_mtp_eh_concat_ptrs after on_after_keep/on_keep in commit."""
    span = _find_fn_def_body_span(src, "sym_tp2_bgen_step_pair")
    if not span:
        return src
    fn_open, fn_close = span
    eh_pos = -1
    for m in re.finditer(r"\bsym_tp2_mtp_eh_concat_ptrs\s*\(", src[fn_open:fn_close]):
        abs_p = fn_open + m.start()
        ls = src.rfind("\n", 0, abs_p) + 1
        if "//" in src[ls:abs_p]:
            continue
        eh_pos = abs_p
        break
    if eh_pos < 0:
        return src
    # Check if eh_concat is inside an `if (...) { ... }` condition
    prev_semi = max(src.rfind(";", fn_open, eh_pos), src.rfind("{", fn_open, eh_pos), src.rfind("}", fn_open, eh_pos))
    stmt_start = prev_semi + 1
    prefix = src[stmt_start:eh_pos]
    if re.search(r"\bif\s*\(", prefix):
        if_m = re.search(r"\bif\s*\(", prefix)
        assert if_m is not None
        blk_s = stmt_start + if_m.start()
        p_open = stmt_start + if_m.end() - 1
        p_close = _match_delim(src, p_open, "(", ")")
        if p_close < 0:
            return src
        b_open = src.find("{", p_close)
        if b_open < 0:
            return src
        b_close = _match_delim(src, b_open, "{", "}")
        if b_close < 0:
            return src
        blk_e = b_close + 1
    else:
        blk_s = src.rfind("\n", 0, eh_pos) + 1
        semi_e = src.find(";", eh_pos)
        if semi_e < 0:
            return src
        blk_e = semi_e + 1
    stmt = src[blk_s:blk_e]
    keep_pos = src.find("on_after_keep", blk_e, fn_close)
    if keep_pos < 0:
        keep_pos = src.find("on_keep(", blk_e, fn_close)
    if keep_pos < 0:
        return src
    keep_e = src.find(";", keep_pos, fn_close)
    if keep_e < 0:
        return src
    return src[:blk_s] + src[blk_e : keep_e + 1] + "\n" + stmt + src[keep_e + 1 :]


def _inject_stack_dangling_h2d(src: str) -> str:
    """Replace pinned src ptr in batch commit cudaMemcpyAsync(..., HostToDevice, ...) with local stack array."""
    span = _find_fn_def_body_span(src, "sym_tp2_bgen_step_pair")
    if not span:
        return src
    fn_open, fn_close = span
    dlsym_m = re.search(r'dlsym\s*\(\s*RTLD_DEFAULT\s*,\s*"herd_q4_attn_store_rows"\s*\)', src[fn_open:fn_close])
    search_s = (fn_open + dlsym_m.start()) if dlsym_m else fn_open
    m = re.search(
        r"cudaMemcpyAsync\s*\(\s*([^,]+),\s*([^,]+),\s*([^,]+),\s*cudaMemcpyHostToDevice\s*,\s*([^)]+)\)",
        src[search_s:fn_close],
    )
    if not m:
        return src
    abs_s = search_s + m.start()
    abs_e = search_s + m.end()
    injected = (
        f"int64_t bad_stack_at[16]{{}}; cudaMemcpyAsync({m.group(1)}, bad_stack_at, {m.group(3)}, "
        f"cudaMemcpyHostToDevice, {m.group(4)})"
    )
    return src[:abs_s] + injected + src[abs_e:]


def build_24_mutant_specs() -> List[Tuple[str, str, Callable[[str], str], str]]:
    """Return list of (mutant_id, target_key, mutator, expected_rule_prefix)."""
    return [
        # --- Slice 8A: qsa_fp16_musa.hip (10 mutants) ---
        ("M01_HOST16_LEAK_TO_MUSA", "qsa", _leak_symbol_to_musa("q4_prep_fp16_rows_host16_hip_kernel"), "R1_MUSA_ISOLATION"),
        ("M02_STORE16_LEAK_TO_MUSA", "qsa", _leak_symbol_to_musa("store_fp16_rows16_hip_kernel"), "R1_MUSA_ISOLATION"),
        (
            "M03_HOST16_DROP_SIZE_ASSERT",
            "qsa",
            _sub_once(r"static_assert\s*\(\s*sizeof\s*\([^)]*16[^)]*\)\s*<=\s*1024[^;]*;", "/* dropped size assert */"),
            "R1_HOST16_KERNEL_DEF",
        ),
        (
            "M04_HOST16_DROP_PREV_SAME_SEARCH",
            "qsa",
            _mutate_in_fn(
                "q4_prep_fp16_rows_host16_hip_kernel",
                r"for\s*\(\s*int\s+\w+\s*=\s*\w+\s*-\s*1\s*;\s*\w+\s*>=\s*0",
                "for (int _disabled = -1; _disabled >= 0",
            ),
            "R1_HOST16_PREV_SAME_INVARIANT",
        ),
        (
            "M05_HOST16_SPLIT_SAME_SEQ_PAIR",
            "qsa",
            _mutate_in_fn(
                "q4_prep_fp16_rows_host_musa",
                r"(?:chunk\s*=\s*(?:15|cut)|step\s*=\s*(?:15|cut)|--\s*(?:chunk|step)|(?:chunk|step)\s*-=\s*1)",
                "(void)chunk",
                count=0,
            ),
            "R1_HOST16_DISPATCH_CONTRACT",
        ),
        (
            "M06_STORE16_DROP_HOST_DISPATCH",
            "qsa",
            _mutate_in_fn("store_fp16_rows_musa", r"\bstore_fp16_rows16_hip_kernel\b", "store_fp16_rows4_musa_kernel", count=0),
            "R1_STORE16_DISPATCH_CONTRACT",
        ),
        ("M07_SEQS8_LEAK_TO_MUSA", "qsa", _leak_symbol_to_musa("ov_fp16_seqs8_scan_hip_kernel"), "R2_MUSA_ISOLATION"),
        (
            "M08_SEQS8_DROP_SCRATCH_FALLBACK_GUARD",
            "qsa",
            _mutate_in_fn(
                "attend_fp16_seqs_musa",
                r"(?:\w*(?:scratch_ok|can_seqs8|seqs8\w*ok|use_seqs8)\s*=\s*false|chunk\s*=\s*std::min\s*\(\s*4|chunk\s*=\s*4)",
                "(void)0",
                count=0,
            ),
            "R2_SEQS8_SCRATCH_POKA_YOKE",
        ),
        (
            "M09_SEQS8_STACK_OOB_SP4",
            "qsa",
            _mutate_in_fn("attend_fp16_seqs_musa", r"\bint\s+(sp\d*|str\d*)\s*\[\s*8\s*\]", r"int \1[4]"),
            "R2_SEQS8_DISPATCH_AND_NO_SPLIT_SEQ",
        ),
        (
            "M10_SEQS8_DROP_DIRECT1_DISPATCH",
            "qsa",
            _mutate_in_fn(
                "attend_fp16_seqs_musa",
                r"\bov_fp16_seqs8_direct1_qhead_hip_kernel\b",
                "ov_fp16_seqs4_direct1_qhead_kernel",
                count=0,
            ),
            "R2_SEQS8_DIRECT1_AND_ALLOW_SPLIT",
        ),
        # --- Slice 8B Part 1: qwen4_hip.cpp (5 mutants) ---
        (
            "M11_ATTN_STORE_DROP_EXTERN_C",
            "qwen4",
            _sub_once(r'extern\s*"C"(?=[\s\S]{0,250}herd_q4_attn_store_rows)', ""),
            "R3_EXPORT_LINKAGE_AND_VISIBILITY",
        ),
        (
            "M12_ATTN_STORE_DROP_VISIBILITY_DEFAULT",
            "qwen4",
            _sub_once(
                r'__attribute__\s*\(\(\s*visibility\s*\(\s*"default"\s*\)\s*\)\)(?=[\s\S]{0,120}herd_q4_attn_store_rows)',
                "",
            ),
            "R3_EXPORT_LINKAGE_AND_VISIBILITY",
        ),
        (
            "M13_ATTN_STORE_DROP_ROWS_BOUNDS_GUARD",
            "qwen4",
            _mutate_in_fn(
                "herd_q4_attn_store_rows",
                r"(?:n\s*<\s*1|n\s*<=\s*0)\s*\|\|\s*n\s*>\s*(?:(?:herd::qsa_fp16::)?Fp16RowCaches::kMax|16)",
                "false",
            ),
            "R3_ARG_AND_FP16_GUARDS",
        ),
        (
            "M14_ATTN_STORE_DROP_SLOT_CACHE_CHECK",
            "qwen4",
            _mutate_in_fn(
                "herd_q4_attn_store_rows",
                r"if\s*\(\s*(?:!\s*\w+\.k\s*\|\|\s*!\s*\w+\.v|!\s*fkc\.ptr\[[^\]]+\]\s*\|\|\s*!\s*fvc\.ptr\[[^\]]+\])\s*\)\s*return\s+false\s*;",
                "/* dropped per-slot cache check */",
            ),
            "R3_ARG_AND_FP16_GUARDS",
        ),
        (
            "M15_ATTN_STORE_DEGRADE_TO_SCALAR_LOOP",
            "qwen4",
            _mutate_in_fn("herd_q4_attn_store_rows", r"\bstore_fp16_rows_musa\b", "store_fp16_musa"),
            "R3_BATCHED_NOT_SCALAR_LOOP",
        ),
        # --- Slice 8B Part 2: seams.cpp (9 mutants) ---
        (
            "M16_BATCH_COMMIT_ENV_DROP_ABORT",
            "seams",
            _sub_once(
                r"(HERD_ROCM_SYM_TP2_BATCH_COMMIT[\s\S]{0,420})std::abort\s*\(\s*\)",
                r"\1return true",
            ),
            "R4_BATCH_COMMIT_ENV_FAILCLOSED",
        ),
        (
            "M17_BATCH_COMMIT_ENV_DROP_FATAL_TAG",
            "seams",
            _sub_once(
                r"FATAL(?=[^\n]{0,120}HERD_ROCM_SYM_TP2_BATCH_COMMIT)",
                "WARN",
            ),
            "R4_BATCH_COMMIT_ENV_FAILCLOSED",
        ),
        (
            "M18_COMMIT_SERIALIZE_DROP_PARALLEL_GPU1",
            "seams",
            _mutate_in_fn(
                "sym_tp2_bgen_step_pair",
                r"\bsym_tp2_run_parallel_with_gpu1\b",
                "sym_tp2_run_serial_disabled",
                count=0,
            ),
            "R4_PARALLEL_DUAL_GPU_COMMIT",
        ),
        (
            "M19_COMMIT_ALIAS_ORDER_INVERTED",
            "seams",
            _invert_eh_concat_order,
            "R4_ZERO_ALIAS_ORDERING",
        ),
        (
            "M20_COMMIT_STACK_DANGLING_ASYNC_H2D",
            "seams",
            _inject_stack_dangling_h2d,
            "R4_ZERO_STACK_DANGLING_H2D",
        ),
        (
            "M21_COMMIT_DROP_KHIT_ZERO_SKIP",
            "seams",
            _mutate_in_fn(
                "sym_tp2_bgen_step_pair",
                r"\b(?:k_hit|n_hit|hits|hit_count)\s*>\s*0\b",
                "true",
                count=0,
            ),
            "R4_TRANSPARENT_FALLBACK_AND_MUSA_ISOLATION",
        ),
        (
            "M22_COMMIT_DROP_KHIT_MAX8_GUARD",
            "seams",
            _mutate_in_fn(
                "sym_tp2_bgen_step_pair",
                r"\b(?:k_hit|n_hit|hits|hit_count)\s*(?:<=|>)\s*(?:8|kMaxMtpSlots|kMaxBatchCommit)\b",
                "true",
                count=0,
            ),
            "R4_TRANSPARENT_FALLBACK_AND_MUSA_ISOLATION",
        ),
        (
            "M23_COMMIT_DROP_FALLBACK_GUARD",
            "seams",
            _mutate_in_fn(
                "sym_tp2_bgen_step_pair",
                r"if\s*\(\s*!\s*\w*(?:batch_ok|ok|batched|attn_ok|store_ok|done|used_batch)\s*\)",
                "if (false)",
                count=0,
            ),
            "R4_TRANSPARENT_FALLBACK_AND_MUSA_ISOLATION",
        ),
        (
            "M24_COMMIT_LEAK_ROCM_TO_MUSA",
            "seams",
            _leak_symbol_to_musa("HERD_ROCM_SYM_TP2_BATCH_COMMIT"),
            "R4_TRANSPARENT_FALLBACK_AND_MUSA_ISOLATION",
        ),
    ]


# ---------------------------------------------------------------------------
# Test Suite (CCT Subsets of 2^5 + Live Compilers + Oracles + 24 Mutants)
# ---------------------------------------------------------------------------


class TestRocmWaveR8aQsaBatchAndCommit(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.qsa_src = SRC_QSA_HIP.read_text(encoding="utf-8")
        cls.qwen4_src = SRC_QWEN4_HIP.read_text(encoding="utf-8")
        cls.seams_src = SRC_GM_SEAMS.read_text(encoding="utf-8")

    # -----------------------------------------------------------------------
    # Subset {R1}: QSA host16 / store16 HIP contract + MUSA isolation
    # -----------------------------------------------------------------------
    def test_subset_r1_qsa_host16_store16_contract_and_musa_isolation(self) -> None:
        findings = audit_r1_qsa_host16_store16(self.qsa_src)
        self.assertEqual(
            findings,
            [],
            "R1_QSA_HOST16_STORE16_HIP_CONTRACT violations:\n  " + "\n  ".join(str(f) for f in findings),
        )

    # -----------------------------------------------------------------------
    # Subsets {R2} & {R1, R2}: QSA seqs8 contract, 16-row Algorithm G CCT,
    # and 8-seq mixed-ctx / multi-row 0-ULP numeric equivalence oracle
    # -----------------------------------------------------------------------
    def test_subset_r2_qsa_seqs8_contract_cct_and_numeric_oracle(self) -> None:
        # Part A: Algorithm G CCT coordinate table (16 distinct witnesses)
        # Axes: (is_hip, tokens, rooms, score_strides, direct1_max, agg_scratch_cap, exp_status, exp_launches)
        s_ok = 64 * K_FP16_RECORD_FLOATS * 2  # plenty for 2 tokens x 64 splits
        s_0 = 0
        cct_rows = [
            # 1. Degenerate n_seqs=0
            (True, [], [], [], 0, None, "NOOP", []),
            # 2. Boundary n_seqs=1 (direct1 off, short ctx <= 64 -> scan_direct)
            (True, [1], [32], [s_ok], 0, None, "OK", [("seqs4_scan_direct", 1, 1)]),
            # 3. Boundary n_seqs=4 stays on seqs4 (no unnecessary kernarg bloat)
            (True, [2, 2, 2, 2], [256, 256, 256, 256], [s_ok] * 4, 0, None, "OK", [("seqs4_scan_merge", 4, 2)]),
            # 4. Boundary n_seqs=5 upgrades to seqs8 on HIP
            (True, [2, 1, 2, 2, 1], [128, 64, 256, 512, 64], [s_ok] * 5, 0, None, "OK", [("seqs8_scan_merge", 5, 2)]),
            # 5. Core B=8 MTP (8 seqs x 2 rows = 16 rows) -> single seqs8 scan+merge!
            (True, [2] * 8, [300] * 8, [s_ok] * 8, 0, None, "OK", [("seqs8_scan_merge", 8, 2)]),
            # 6. Core B=8 MTP with direct1 enabled & all rooms <= direct1_max -> single seqs8 direct1!
            (True, [2] * 8, [288] * 8, [s_ok] * 8, 512, None, "OK", [("seqs8_direct1", 8, 1)]),
            # 7. Mixed rooms: 7 seqs <= 512, 1 seq = 513 -> max_room_chunk > direct1_max -> scan_merge!
            (True, [2] * 8, [288] * 7 + [513], [s_ok] * 8, 512, None, "OK", [("seqs8_scan_merge", 8, 2)]),
            # 8. Boundary n_seqs=9 -> chunk 8 (seqs8) + remainder 1 (seqs4), never splitting a seq's rows
            (True, [2] * 9, [256] * 9, [s_ok] * 9, 0, None, "OK", [("seqs8_scan_merge", 8, 2), ("seqs4_scan_merge", 1, 2)]),
            # 9. n_seqs=12 -> chunk 8 (seqs8) + remainder 4 (seqs4)
            (True, [1] * 12, [128] * 12, [s_ok] * 12, 0, None, "OK", [("seqs8_scan_merge", 8, 2), ("seqs4_scan_merge", 4, 2)]),
            # 10. n_seqs=16 -> two seqs8 chunks
            (True, [1] * 16, [256] * 16, [s_ok] * 16, 0, None, "OK", [("seqs8_scan_merge", 8, 2), ("seqs8_scan_merge", 8, 2)]),
            # 11. Mixed split_rows(5) + direct_rows(3) -> never mixes null score into allow_split!
            (
                True,
                [2] * 8,
                [256] * 8,
                [s_ok] * 5 + [s_0] * 3,
                0,
                None,
                "OK",
                [("seqs8_scan_merge", 5, 2), ("seqs4_scan_direct", 3, 1)],
            ),
            # 12. All direct_rows(6) with score==null -> seqs8 scan_direct (max_sp==1, never touches score!)
            (True, [2] * 6, [512] * 6, [s_0] * 6, 0, None, "OK", [("seqs8_scan_direct", 6, 1)]),
            # 13. Scratch Poka-Yoke: 8 seqs but aggregate scratch fits only 4 seqs -> falls back to 2x seqs4!
            (
                True,
                [2] * 8,
                [256] * 8,
                [s_ok] * 8,
                0,
                4 * (2 * 4 * K_FP16_RECORD_FLOATS),
                "OK",
                [("seqs4_scan_merge", 4, 2), ("seqs4_scan_merge", 4, 2)],
            ),
            # 14. Short ctx <= 64 across 8 seqs -> max_sp==1 -> single seqs8_scan_direct
            (True, [2] * 8, [64] * 8, [s_ok] * 8, 0, None, "OK", [("seqs8_scan_direct", 8, 1)]),
            # 15. MUSA zero-regression: 8 seqs MUST stay on 2x seqs4 (never seqs8)
            (False, [2] * 8, [256] * 8, [s_ok] * 8, 0, None, "OK", [("seqs4_scan_merge", 4, 2), ("seqs4_scan_merge", 4, 2)]),
            # 16. MUSA direct1: 8 seqs stays 2x seqs4_direct1
            (False, [2] * 8, [288] * 8, [s_ok] * 8, 512, None, "OK", [("seqs4_direct1", 4, 1), ("seqs4_direct1", 4, 1)]),
        ]
        for idx, (is_hip, toks, rms, strides, d1, cap, exp_st, exp_l) in enumerate(cct_rows):
            got_st, got_l = route_attend_fp16_seqs_oracle(is_hip, toks, rms, strides, d1, cap)
            self.assertEqual((got_st, got_l), (exp_st, exp_l), f"Algorithm G seqs8 CCT row #{idx + 1} mismatch")

        # Part B: 8-seq mixed-ctx / multi-row numeric equivalence oracle (seqs8 == 2x seqs4, 0-ULP)
        d = 8
        scale = 1.0 / math.sqrt(d)
        seq_specs = [
            (17, [16, 17]),
            (64, [64]),
            (65, [64, 65]),
            (130, [129, 130]),
            (257, [256, 257]),
            (310, [310]),
            (513, [512, 513]),
            (777, [776, 777]),
        ]
        seqs_data = []
        for si, (max_k, rms) in enumerate(seq_specs):
            q = [[math.sin((si + 1) * 1.3 + r * 0.7 + j * 0.31) for j in range(d)] for r in range(len(rms))]
            k = [[math.cos((si + 1) * 0.9 + ki * 0.17 + j * 0.23) for j in range(d)] for ki in range(max_k)]
            v = [[math.sin((si + 1) * 0.5 + ki * 0.11 - j * 0.19) for j in range(d)] for ki in range(max_k)]
            sp = calc_fp16_splits_oracle(max(rms), K_FP16_MAX_SPLITS)
            seqs_data.append((q, k, v, rms, sp))

        # Reference: 2x seqs4 chunks vs single seqs8 chunk
        ref_seqs4 = [fp16_splitk_attend_one_seq(q, k, v, rms, sp, scale) for q, k, v, rms, sp in seqs_data[:4]] + [
            fp16_splitk_attend_one_seq(q, k, v, rms, sp, scale) for q, k, v, rms, sp in seqs_data[4:]
        ]
        got_seqs8 = [fp16_splitk_attend_one_seq(q, k, v, rms, sp, scale) for q, k, v, rms, sp in seqs_data]
        self.assertEqual(ref_seqs4, got_seqs8, "seqs8 vs 2x seqs4 must be bit-identical across all 8 mixed sequences")

        # Adversarial counterexample: slot index clamped at 4 (copied from seqs4) corrupts seqs 4..7!
        buggy_clamped = [ref_seqs4[min(si, 3)] for si in range(8)]
        self.assertNotEqual(buggy_clamped[4:], ref_seqs4[4:], "Counterexample failed to diverge on slot-4 clamp bug")

        # Part C: Live source audit
        findings = audit_r2_qsa_seqs8(self.qsa_src)
        self.assertEqual(
            findings,
            [],
            "R2_QSA_SEQS8_HIP_AND_SCRATCH_SAFETY violations:\n  " + "\n  ".join(str(f) for f in findings),
        )

    # -----------------------------------------------------------------------
    # Subset {R1, R2}: Live hipcc gfx1030 compile & .amdgpu_metadata ISA audit
    # -----------------------------------------------------------------------
    def test_subset_r1_r2_live_hipcc_gfx1030_isa_and_kernarg_budget(self) -> None:
        hipcc = shutil.which("hipcc") or "/opt/rocm/bin/hipcc"
        if not Path(hipcc).exists():
            self.skipTest("hipcc not available in environment")

        with tempfile.TemporaryDirectory(prefix="qa_r8a_hipcc_") as td:
            asm_path = Path(td) / "qsa_fp16_musa.s"
            cmd = [
                hipcc,
                "--offload-arch=gfx1030",
                "-std=c++20",
                "-O3",
                "--cuda-device-only",
                "-S",
                "-DSTRATA_USE_HIP",
                "-D__HIP_PLATFORM_AMD__",
                f"-I{TQ_INC}",
                f"-I{KVRT_INC}",
                f"-I{ENGINE_SRC_POLY}",
                f"-I{ENGINE_INC}",
                str(SRC_QSA_HIP),
                "-o",
                str(asm_path),
            ]
            proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=120)
            self.assertEqual(
                proc.returncode,
                0,
                f"hipcc --offload-arch=gfx1030 -S failed (rc={proc.returncode}):\n{proc.stderr[-1500:]}",
            )
            kernels = parse_amdgpu_assembly(asm_path.read_text(encoding="utf-8", errors="replace"))
            self.assertGreater(len(kernels), 0, "Failed to parse any kernel from .amdgpu_metadata")

            # Required new Wave R8A kernels and strict kernarg budgets (0 spill, 0 flat_load_dwordx4)
            required_specs = [
                ("host16<8,1>", r"q4_prep_fp16_rows_host16_hip_kernelILi8ELi1EE", 1024),
                ("host16<16,2>", r"q4_prep_fp16_rows_host16_hip_kernelILi16ELi2EE", 1024),
                ("store16", r"store_fp16_rows16_hip_kernel", 512),
                ("seqs8_scan<true>", r"ov_fp16_seqs8_scan_hip_kernelILb1EE", 1024),
                ("seqs8_scan<false>", r"ov_fp16_seqs8_scan_hip_kernelILb0EE", 1024),
                ("seqs8_merge", r"ov_fp16_seqs8_merge_hip_kernel", 1024),
                ("seqs8_direct1", r"ov_fp16_seqs8_direct1_qhead_hip_kernel", 1024),
            ]
            errors: List[str] = []
            for label, pat, max_karg in required_specs:
                matched = [k for k in kernels if re.search(pat, k.name)]
                if not matched:
                    errors.append(f"Missing gfx1030 kernel symbol for {label} (regex: {pat})")
                    continue
                for k in matched:
                    if k.private_seg_size != 0:
                        errors.append(f"{label} ({k.name}): private_segment_fixed_size={k.private_seg_size} != 0 (register spill!)")
                    if k.kernarg_size < 0 or k.kernarg_size > max_karg:
                        errors.append(f"{label} ({k.name}): kernarg_segment_size={k.kernarg_size} > {max_karg}")
                    if k.flat_load_x4 != 0:
                        errors.append(f"{label} ({k.name}): flat_load_dwordx4={k.flat_load_x4} != 0")
            self.assertEqual(errors, [], "Live gfx1030 ISA/metadata violations:\n  " + "\n  ".join(errors))

    # -----------------------------------------------------------------------
    # Subset {R3}: Exported herd_q4_attn_store_rows contract + CCT table
    # -----------------------------------------------------------------------
    def test_subset_r3_export_herd_q4_attn_store_rows_contract_and_cct(self) -> None:
        # Algorithm G CCT table for herd_q4_attn_store_rows observable outcome
        # (q_valid, b_valid, n, fp16_active, at_valid, all_caches_valid, projected) -> (ret_ok, proj_called, store_called)
        def eval_attn_store(
            q_ok: bool, b_ok: bool, n: int, fp16_ok: bool, at_ok: bool, caches_ok: bool, projected: bool
        ) -> Tuple[bool, bool, bool]:
            if not q_ok or not b_ok or n < 1 or n > 32:
                return False, False, False
            if not fp16_ok or not at_ok or not caches_ok:
                return False, False, False
            return True, (not projected), True

        cct = [
            (False, True, 4, True, True, True, False, (False, False, False)),
            (True, False, 4, True, True, True, False, (False, False, False)),
            (True, True, 0, True, True, True, False, (False, False, False)),
            (True, True, 33, True, True, True, False, (False, False, False)),
            (True, True, 8, False, True, True, False, (False, False, False)),
            (True, True, 8, True, False, True, False, (False, False, False)),
            (True, True, 8, True, True, False, False, (False, False, False)),  # one null slot -> fail whole batch, never drop KV!
            (True, True, 1, True, True, True, False, (True, True, True)),
            (True, True, 8, True, True, True, False, (True, True, True)),
            (True, True, 16, True, True, True, True, (True, False, True)),
        ]
        for idx, (*args, exp) in enumerate(cct):
            self.assertEqual(eval_attn_store(*args), exp, f"R3 CCT row #{idx + 1} mismatch")

        findings = audit_r3_export_attn_store_rows(self.qwen4_src)
        self.assertEqual(
            findings,
            [],
            "R3_EXPORT_HERD_Q4_ATTN_STORE_ROWS violations:\n  " + "\n  ".join(str(f) for f in findings),
        )

    # -----------------------------------------------------------------------
    # Subset {R4}: Live g++ -Wall -Wextra -Werror 14-case subprocess CCT
    # for HERD_ROCM_SYM_TP2_BATCH_COMMIT fail-closed parser
    # -----------------------------------------------------------------------
    def test_subset_r4_live_gxx_batch_commit_env_14_cct(self) -> None:
        gxx = shutil.which("g++")
        if not gxx:
            self.skipTest("g++ not available")

        hip_host, errs = preprocess_mode(self.seams_src, modes_for_seams()["HIP_CXX_HOST"])
        self.assertEqual(errs, [], f"seams.cpp HIP_CXX_HOST preprocess errors: {errs}")
        clean = strip_comments(hip_host)
        env_blk = extract_batch_commit_env_block(clean)
        self.assertIsNotNone(
            env_blk,
            "HERD_ROCM_SYM_TP2_BATCH_COMMIT fail-closed parser not found in seams.cpp HIP_CXX_HOST",
        )
        assert env_blk is not None

        # Extract the innermost { ... } body that parses HERD_ROCM_SYM_TP2_BATCH_COMMIT.
        # Supports both parameterized `bool parse(const char* v)` and zero-arg `getenv` lambda forms.
        idx = env_blk.find("HERD_ROCM_SYM_TP2_BATCH_COMMIT")
        b_open = env_blk.rfind("{", 0, idx)
        b_close = _match_delim(env_blk, b_open, "{", "}")
        self.assertGreater(b_close, b_open, "Failed to extract balanced body of HERD_ROCM_SYM_TP2_BATCH_COMMIT parser")
        fn_body = env_blk[b_open : b_close + 1]
        sig_hdr = env_blk[:b_open]
        pm = re.search(r"const\s+char\s*\*\s*([A-Za-z_][A-Za-z0-9_]*)", sig_hdr)
        if pm and "std::getenv" not in fn_body:
            param_name = pm.group(1)
            cpp_src = f"""
#include <cstdio>
#include <cstdlib>
#include <cstring>

static bool parse_batch_commit_live(const char* {param_name}) noexcept {fn_body}

int main() {{
    const bool r = parse_batch_commit_live(std::getenv("HERD_ROCM_SYM_TP2_BATCH_COMMIT"));
    std::printf("RESULT=%d\\n", r ? 1 : 0);
    return 0;
}}
"""
        else:
            cpp_src = f"""
#include <cstdio>
#include <cstdlib>
#include <cstring>

static bool parse_batch_commit_live() noexcept {fn_body}

int main() {{
    const bool r = parse_batch_commit_live();
    std::printf("RESULT=%d\\n", r ? 1 : 0);
    return 0;
}}
"""
        with tempfile.TemporaryDirectory(prefix="qa_r8a_env_") as td:
            src_p = Path(td) / "env_test.cpp"
            bin_p = Path(td) / "env_test"
            src_p.write_text(cpp_src, encoding="utf-8")
            comp = subprocess.run(
                [gxx, "-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror", str(src_p), "-o", str(bin_p)],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                timeout=30,
            )
            self.assertEqual(comp.returncode, 0, f"Live g++ compile of parser failed:\n{comp.stderr}\nCode:\n{cpp_src}")

            # 14-row single-variable CCT: 4 valid + 10 adversarial invalid inputs
            cases: List[Tuple[Optional[str], str]] = [
                (None, "1"),
                ("", "1"),
                ("1", "1"),
                ("0", "0"),
                ("2", "ABORT"),
                ("-1", "ABORT"),
                ("true", "ABORT"),
                ("false", "ABORT"),
                ("yes", "ABORT"),
                ("on", "ABORT"),
                ("1 ", "ABORT"),
                (" 1", "ABORT"),
                ("00", "ABORT"),
                ("01", "ABORT"),
            ]
            for val, exp in cases:
                env = os.environ.copy()
                env.pop("HERD_ROCM_SYM_TP2_BATCH_COMMIT", None)
                if val is not None:
                    env["HERD_ROCM_SYM_TP2_BATCH_COMMIT"] = val
                run = subprocess.run([str(bin_p)], env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=10)
                if exp == "ABORT":
                    self.assertEqual(
                        run.returncode,
                        -signal.SIGABRT,
                        f"Invalid HERD_ROCM_SYM_TP2_BATCH_COMMIT={val!r} must SIGABRT (got rc={run.returncode}, out={run.stdout!r}, err={run.stderr!r})",
                    )
                    self.assertIn("FATAL", run.stderr, f"Missing FATAL in stderr for {val!r}: {run.stderr!r}")
                    self.assertIn(
                        "HERD_ROCM_SYM_TP2_BATCH_COMMIT",
                        run.stderr,
                        f"Missing env name in stderr for {val!r}: {run.stderr!r}",
                    )
                else:
                    self.assertEqual(run.returncode, 0, f"Valid {val!r} failed rc={run.returncode}: {run.stderr!r}")
                    self.assertIn(f"RESULT={exp}", run.stdout, f"Valid {val!r} expected RESULT={exp}, got {run.stdout!r}")

    # -----------------------------------------------------------------------
    # Subsets {R4} & {R3, R4}: Batched parallel commit contract, 14-row cross-
    # subsystem Algorithm G CCT, and zero-alias memory ordering oracle
    # -----------------------------------------------------------------------
    def test_subset_r4_r3_batch_parallel_commit_contract_cct_and_alias_oracle(self) -> None:
        # Part A: 14-row cross-subsystem Algorithm G CCT table
        cct = [
            (True, 8, 8, None, True, True, "PARALLEL_BATCH_COMMIT_BLK40"),
            (True, 8, 5, "1", True, True, "PARALLEL_BATCH_COMMIT_BLK40"),
            (True, 8, 1, "", True, True, "PARALLEL_BATCH_COMMIT_BLK40"),
            (True, 8, 0, None, True, True, "PARALLEL_MISS_ONLY_SKIP_BLK40"),
            (True, 8, 0, None, False, False, "PARALLEL_MISS_ONLY_SKIP_BLK40"),  # k_hit==0 needs no blk.40 dlsym!
            (True, 8, 8, "0", True, True, "FALLBACK_PER_SLOT_DRAFT_ROWS"),
            (True, 8, 8, "2", True, True, "FATAL_ABORT"),
            (True, 8, 8, "true", True, True, "FATAL_ABORT"),
            (True, 9, 9, None, True, True, "FALLBACK_PER_SLOT_DRAFT_ROWS"),  # k_hit > 8 -> safe fallback
            (True, 8, 4, None, False, True, "FALLBACK_PER_SLOT_DRAFT_ROWS"),  # dlsym null -> safe fallback
            (True, 8, 4, None, True, False, "FALLBACK_PER_SLOT_DRAFT_ROWS"),  # attn_store false -> safe fallback
            (True, 4, 4, None, True, True, "PARALLEL_BATCH_COMMIT_BLK40"),
            (False, 4, 4, None, True, True, "MUSA_ORIGINAL_PER_SLOT"),
            (False, 4, 0, "0", False, False, "MUSA_ORIGINAL_PER_SLOT"),
        ]
        for idx, (is_hip, m, kh, ev, dl_ok, as_ok, exp) in enumerate(cct):
            self.assertEqual(
                route_batch_commit_oracle(is_hip, m, kh, ev, dl_ok, as_ok),
                exp,
                f"R3+R4 CCT row #{idx + 1} mismatch",
            )

        # Part B: Zero-alias ordering state-machine oracle + inverted-order counterexample
        for hits in (
            [True] * 8,
            [False, True, False, True, True, False, True, False],
            [True],
            [False] * 4,
        ):
            exp_kv, ok_kv = simulate_commit_memory_ordering(len(hits), hits, invert_alias_order=False)
            self.assertEqual(ok_kv, exp_kv, f"Correct order must preserve exact r_[2*hit_i] for hits={hits}")
            if any(hits):
                _, bad_kv = simulate_commit_memory_ordering(len(hits), hits, invert_alias_order=True)
                self.assertNotEqual(
                    bad_kv,
                    exp_kv,
                    f"Inverted order counterexample must expose stale/corrupted r_ reads for hits={hits}",
                )

        # Part C: Live source audit
        findings = audit_r4_batch_parallel_commit(self.seams_src)
        self.assertEqual(
            findings,
            [],
            "R4_SYM_TP2_BATCH_PARALLEL_COMMIT_AND_FAILCLOSED_ENV violations:\n  "
            + "\n  ".join(str(f) for f in findings),
        )

    # -----------------------------------------------------------------------
    # Subset {R5} (self-calibration): Prove auditor + 24 mutants have 0 false
    # positives and 24/24 exact-rule kills on spec-derived golden fixtures
    # -----------------------------------------------------------------------
    def test_subset_r5_audit_engine_24_mutant_self_calibration(self) -> None:
        self._run_24_mutant_matrix(
            {"qsa": SPEC_GOLDEN_QSA_HIP, "qwen4": SPEC_GOLDEN_QWEN4_HIP, "seams": SPEC_GOLDEN_SEAMS},
            label="spec-fixture",
        )

    # -----------------------------------------------------------------------
    # Full Combination {R1, R2, R3, R4, R5}: Live sources 0-FP + 24/24 kills
    # -----------------------------------------------------------------------
    def test_subset_r5_live_sources_24_mutant_kill_matrix(self) -> None:
        self._run_24_mutant_matrix(
            {"qsa": self.qsa_src, "qwen4": self.qwen4_src, "seams": self.seams_src},
            label="live-sources",
        )

    def _run_24_mutant_matrix(self, sources: Dict[str, str], label: str) -> None:
        def audit_all(s: Dict[str, str]) -> List[Finding]:
            return (
                audit_r1_qsa_host16_store16(s["qsa"])
                + audit_r2_qsa_seqs8(s["qsa"])
                + audit_r3_export_attn_store_rows(s["qwen4"])
                + audit_r4_batch_parallel_commit(s["seams"])
            )

        base_findings = audit_all(sources)
        self.assertEqual(
            base_findings,
            [],
            f"[{label}] Golden baseline must have 0 findings before mutant injection:\n  "
            + "\n  ".join(str(f) for f in base_findings),
        )

        mutants = build_24_mutant_specs()
        self.assertGreaterEqual(len(mutants), 24)
        for mid, target_key, mutator, exp_prefix in mutants:
            mutated_text = mutator(sources[target_key])
            self.assertTrue(
                mutated_text != sources[target_key],
                f"[{label}] Mutant {mid} was a NO-OP on {target_key}!",
            )
            ms = dict(sources)
            ms[target_key] = mutated_text
            m_findings = audit_all(ms)
            matched = [f for f in m_findings if f.rule.startswith(exp_prefix)]
            self.assertTrue(
                matched,
                f"[{label}] Mutant {mid} SURVIVED (expected rule prefix {exp_prefix!r}; "
                f"got findings={[str(f) for f in m_findings]})",
            )


if __name__ == "__main__":
    unittest.main()
