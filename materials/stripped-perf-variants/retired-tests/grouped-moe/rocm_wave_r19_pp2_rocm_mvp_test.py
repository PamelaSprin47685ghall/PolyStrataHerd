#!/usr/bin/env python3
"""
Wave R19-PP2 Phase 1 Independent Adversarial QA Suite
(Constrained Combinatorial Testing + Algorithm G Coordinates +
 Live C++20 Subprocess CCT + 256T ASan/UBSan Dual-Path Mailbox Sim +
 Live hipcc gfx1030 ISA Gates + 18-Mutant Adversarial Kill Matrix).

Target: ROCm 0-AllReduce Symmetric PP2 Bidirectional Pipeline MVP on 2x RX 6800
        (gfx1030, canPeer=0, PCIe Gen3 x8/x16 Coherent-Host Mailboxes).

Ordered Requirements (N = 5, precedence & dependency order):
  R1  HERD_ROCM_SYM_PP strict fail-closed env parser (unset/""/"0" -> OFF default,
      "1" -> ON, any other token -> stderr(HERD_ROCM_SYM_PP) + std::abort()) +
      trinary preflight() matrix (PP x TP2 x REPACK: PP&&TP2 mutex abort,
      PP&&!REPACK dep abort, invalid PP never short-circuited by TP2/REPACK) +
      MUSA HERD_MUSA_SYM_PP default-ON preservation.
  R2  CMakeLists.txt HIP_SOURCES + LANGUAGE HIP wiring, ZERO musa_sym_tp2 ->
      musa_sym_pp dependency pollution, and musa_sym_pp.{hpp,hip} canPeer=0
      Coherent-Host mailbox contract:
      - No CanAccessPeer / EnablePeerAccess gate in HIP init;
      - hipHostMalloc(Portable|Mapped|Coherent) + hipHostGetDevicePointer for
        pp_inbox1[0..1], pp_flag1, pp_hn_inbox0[0..1], pp_hn_flag0;
      - Strict hipHostFree teardown (never cudaFree on coherent-host mailboxes);
      - No cross-GPU cudaMemcpyDeviceToDevice left in HIP send_r / send_hn /
        copy_r_direct_d2d (canPeer=0 fails P2P D2D!);
      - 64B cacheline flag stride (>=16 uint32_t) on BOTH wait_and_copy and
        wait_backoff kernels;
      - HIP push kernel: float4 -> __syncthreads() -> __threadfence_system() ->
        __hip_atomic_store(RELEASE, SYSTEM);
      - HIP wait kernels: __hip_atomic_load(RELAXED/ACQUIRE, SYSTEM) +
        __builtin_amdgcn_s_sleep(1) + wall_clock64() (ZERO clock64() in HIP!),
        plus address_space(1) volatile 128-bit payload load (glc dlc, 0 flat);
      - Strict __MUSA_BUILD__ isolation of sym_ep2, musaGraph_*, BAR2 split_lmhead;
      - 5-mode #if/#endif balance and MUSA/CUDA zero regression.
  R3  seams.cpp ROCm dispatch & lifecycle (discovered dynamically from
      register_seams() symbol bindings to avoid brittle helper-name FPs):
      - #include "musa_sym_pp.hpp" in HIP_HOST, preflight wired in HERD_FEATURE;
      - musa_fill_expert_cache calls sym_pp_init_runtime(false) when
        split_ && device_ == 1 && sym_pp enabled;
      - Engine::load preserves 20+20 PP split when PP=1 && TP2=0 (never forces
        TP2 e->lo_=0; e->end_=-1);
      - eval, step3, window, and musa_sym_pp_bgen_step dispatch to Sym-PP2 when
        PP=1 && !TP2 while default-OFF passes straight through to original_*;
      - Engine::~Engine cleans up Sym-PP2 when sym_pp_is_ready() and NEVER nulls
        e->st_; ZERO MUSA-only musaGraph* symbols leak into HIP_HOST.
  R4  Live C++20 ASan+UBSan 256T concurrent mailbox simulation across BOTH:
      (a) aligned fast path (push + sym_wait_flag_and_copy_r_kernel): 64 beats
          alternating slot 0/1 across {16B, 128B, 32KiB, 128KiB} + 64B OOB poison
          guards + empirical 64B cacheline stride check on flag_buf[0] vs [16..63];
      (b) unaligned fallback path (push + sym_wait_flag_backoff_kernel): 8 beats
          alternating slot 0/1 (catches forgotten flag stride deadlock on slot 1!);
      PLUS live /opt/rocm/bin/hipcc -O3 -std=c++20 --offload-arch=gfx1030 -S ISA
      hard gates (vgpr<=32, scratch==0, priv==0, lds==0, flat==0; wait_and_copy
      emits global_load_dwordx4 glc + s_sleep; wait_backoff emits s_sleep).
  R5  Canonical golden fixture (0 false positives across static + live env CCT +
      live 256T dual-path sim) + 18/18 single-fault adversarial mutant kill matrix.

Algorithm G Axes:
  - Env axis      : HERD_ROCM_SYM_PP x HERD_ROCM_SYM_TP2 x HERD_ROCM_IMMA_REPACK
  - Build axis    : {HIP_HOST, HIP_DEVICE, MUSA_HOST, MUSA_DEVICE, CUDA_HOST}
  - Memory axis   : {pp_inbox1, pp_flag1, pp_hn_inbox0, pp_hn_flag0} x {alloc, free, stride, direction}
  - Ordering axis : {float4_store, cta_barrier, sys_fence, atomic_rel, spin_rlx,
                     s_sleep, wall_clock64, atomic_acq, as1_vol_load}
  - Transfer axis : {aligned_fast, unaligned_backoff} x {slot 0, slot 1} x {16B, 128B, 32KiB, 128KiB}

Runnable command:
  PYTHONDONTWRITEBYTECODE=1 python3 -B \
    /home/kunweiz/PolyStrataHerd-rocm/features/grouped-moe/tests/rocm_wave_r19_pp2_rocm_mvp_test.py -v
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
from typing import Dict, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[3]
GM_DIR = REPO_ROOT / "features" / "grouped-moe"
GM_SRC = GM_DIR / "src"
GM_CMAKE = GM_DIR / "CMakeLists.txt"

HDR_SYM_PP = GM_SRC / "musa_sym_pp.hpp"
SRC_SYM_PP = GM_SRC / "musa_sym_pp.hip"
HDR_SYM_TP2 = GM_SRC / "musa_sym_tp2.hpp"
SRC_SYM_TP2 = GM_SRC / "musa_sym_tp2.hip"
SRC_SEAMS = GM_SRC / "seams.cpp"

HIPCC_BIN = "/opt/rocm/bin/hipcc"

ORDERED_REQS: Tuple[str, ...] = (
    "R1_ENV_AND_TRINARY_MUTEX_FAILCLOSED",
    "R2_CMAKE_COHERENT_MAILBOX_AND_ISOLATION",
    "R3_SEAMS_DISPATCH_AND_LIFECYCLE",
    "R4_LIVE_256T_MAILBOX_SIM_AND_GFX1030_ISA",
    "R5_ADVERSARIAL_18_MUTANT_KILL_MATRIX",
)

# Meaningful CCT subsets from 2^5 power set, ordered by defect risk (highest interaction risk first):
CCT_COVERED_SUBSETS: Tuple[Tuple[Tuple[str, ...], str], ...] = (
    (("R1",), "10 single-var HERD_ROCM_SYM_PP witnesses + 12 trinary PPxTP2xREPACK preflight witnesses (live C++20 subprocess)"),
    (("R1", "R2"), "HIP_HOST/HIP_DEVICE/MUSA_HOST/MUSA_DEVICE/CUDA_HOST macro & env polarity interaction + zero TP2 pollution"),
    (("R1", "R3"), "seams.cpp preflight manifest + engine_load split preservation + eval/step3/window/bgen/destroy dispatch"),
    (("R2", "R4"), "Live 256T ASan+UBSan aligned (64 beats) & backoff (8 beats) dual-slot mailbox sim + live gfx1030 ISA gates"),
    (("R1", "R2", "R3", "R4", "R5"), "Canonical golden (0 FP) + 18/18 single-fault adversarial mutant kill matrix"),
)

COMPILE_MODES: Dict[str, Dict[str, int]] = {
    "HIP_HOST": {"STRATA_USE_HIP": 1, "__HIP_PLATFORM_AMD__": 1},
    "HIP_DEVICE": {"STRATA_USE_HIP": 1, "__HIP_PLATFORM_AMD__": 1, "__HIP_DEVICE_COMPILE__": 1},
    "MUSA_HOST": {"__MUSA_BUILD__": 1, "STRATA_ENABLE_MUSA": 1},
    "MUSA_DEVICE": {"__MUSA_BUILD__": 1, "STRATA_ENABLE_MUSA": 1, "__MUSA_ARCH__": 210},
    "CUDA_HOST": {"STRATA_USE_CUDA": 1},
}

# R1 Single-variable CCT table for HERD_ROCM_SYM_PP (distinct witnesses over {R1}):
# (label, env_value_or_None, expected_kind, expected_bool_or_None, stderr_tokens)
ENV_PP_SINGLE_CCT: Tuple[Tuple[str, Optional[str], str, Optional[bool], Tuple[str, ...]], ...] = (
    ("unset", None, "ok", False, ()),
    ("empty", "", "ok", False, ()),
    ("zero", "0", "ok", False, ()),
    ("one", "1", "ok", True, ()),
    ("two", "2", "abort", None, ("HERD_ROCM_SYM_PP",)),
    ("true_word", "true", "abort", None, ("HERD_ROCM_SYM_PP",)),
    ("yes_word", "yes", "abort", None, ("HERD_ROCM_SYM_PP",)),
    ("on_word", "on", "abort", None, ("HERD_ROCM_SYM_PP",)),
    ("leading_space", " 1", "abort", None, ("HERD_ROCM_SYM_PP",)),
    ("negative_one", "-1", "abort", None, ("HERD_ROCM_SYM_PP",)),
)

# R1 Trinary interaction CCT table: PP x TP2 x REPACK -> compact outcome signature
# (label, PP, TP2, REPACK, expected_kind, stderr_tokens)
PREFLIGHT_TRINARY_CCT: Tuple[Tuple[str, Optional[str], Optional[str], Optional[str], str, Tuple[str, ...]], ...] = (
    ("all_unset_default_off", None, None, None, "ok", ()),
    ("all_zero", "0", "0", "0", "ok", ()),
    ("pp_off_tp2_on_repack_on", "0", "1", "1", "ok", ()),
    ("pp_on_tp2_unset_repack_on", "1", None, "1", "ok", ()),
    ("pp_on_tp2_zero_repack_on", "1", "0", "1", "ok", ()),
    ("mutex_pp1_tp2_1_repack1", "1", "1", "1", "abort", ("HERD_ROCM_SYM_PP", "HERD_ROCM_SYM_TP2")),
    ("mutex_pp1_tp2_1_repack0", "1", "1", "0", "abort", ("HERD_ROCM_SYM_PP",)),
    ("dep_pp1_tp2_0_repack_unset", "1", "0", None, "abort", ("HERD_ROCM_SYM_PP", "HERD_ROCM_IMMA_REPACK")),
    ("dep_pp1_tp2_0_repack_empty", "1", "0", "", "abort", ("HERD_ROCM_SYM_PP", "HERD_ROCM_IMMA_REPACK")),
    ("dep_pp1_tp2_0_repack_zero", "1", "0", "0", "abort", ("HERD_ROCM_SYM_PP", "HERD_ROCM_IMMA_REPACK")),
    ("bad_pp_with_tp2_1_no_shortcircuit", "true", "1", "1", "abort", ("HERD_ROCM_SYM_PP",)),
    ("bad_pp_with_repack_0_no_shortcircuit", "2", "0", "0", "abort", ("HERD_ROCM_SYM_PP",)),
)


@dataclass(frozen=True)
class Finding:
    rule_id: str
    file: str
    detail: str


# ---------------------------------------------------------------------------
# Comment/string sanitizer and exact conditional preprocessor evaluator
# ---------------------------------------------------------------------------


def strip_comments_preserve_newlines(src: str) -> str:
    out: List[str] = []
    i = 0
    n = len(src)
    while i < n:
        c = src[i]
        if c == "/" and i + 1 < n and src[i + 1] == "/":
            i += 2
            while i < n and src[i] != "\n":
                i += 1
            continue
        if c == "/" and i + 1 < n and src[i + 1] == "*":
            i += 2
            while i + 1 < n and not (src[i] == "*" and src[i + 1] == "/"):
                if src[i] == "\n":
                    out.append("\n")
                i += 1
            i += 2
            continue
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
        out.append(c)
        i += 1
    return "".join(out)


def _eval_pp_expr(expr: str, defs: Dict[str, int]) -> bool:
    e = expr.strip()

    def repl_defined(m: re.Match[str]) -> str:
        name = m.group(1) or m.group(2)
        return "1" if name in defs else "0"

    e = re.sub(r"\bdefined\s*\(\s*([A-Za-z_]\w*)\s*\)|\bdefined\s+([A-Za-z_]\w*)", repl_defined, e)

    def repl_ident(m: re.Match[str]) -> str:
        tok = m.group(0)
        if tok in ("and", "or", "not"):
            return tok
        return str(defs.get(tok, 0))

    e = re.sub(r"\b[A-Za-z_]\w*\b", repl_ident, e)
    e = e.replace("&&", " and ").replace("||", " or ")
    e = re.sub(r"!(?!=)", " not ", e)
    try:
        return bool(eval(e, {"__builtins__": {}}, {}))
    except Exception:
        return False


def preprocess_view(src: str, defs: Dict[str, int]) -> Tuple[str, Optional[str]]:
    clean = strip_comments_preserve_newlines(src)
    lines = clean.splitlines(keepends=True)
    local_defs: Dict[str, int] = dict(defs)
    # stack entries: (parent_active, branch_taken, cur_active)
    stack: List[Tuple[bool, bool, bool]] = []
    out: List[str] = []
    idx = 0
    while idx < len(lines):
        raw = lines[idx]
        idx += 1
        if raw.lstrip().startswith("#"):
            while raw.rstrip("\r\n").endswith("\\") and idx < len(lines):
                raw = raw.rstrip("\r\n")[:-1] + " " + lines[idx]
                idx += 1
            s = raw.lstrip()
            m_if = re.match(r"#\s*(ifdef|ifndef|if|elif|else|endif)\b(.*)$", s, re.S)
            if m_if:
                kw = m_if.group(1)
                arg = m_if.group(2).strip()
                parent_active = stack[-1][2] if stack else True
                if kw == "ifdef":
                    cond = (arg.split()[0] in local_defs) if arg else False
                    cur = parent_active and cond
                    stack.append((parent_active, cur, cur))
                elif kw == "ifndef":
                    cond = (arg.split()[0] not in local_defs) if arg else False
                    cur = parent_active and cond
                    stack.append((parent_active, cur, cur))
                elif kw == "if":
                    cond = _eval_pp_expr(arg, local_defs)
                    cur = parent_active and cond
                    stack.append((parent_active, cur, cur))
                elif kw == "elif":
                    if not stack:
                        return "", f"unmatched #elif at line {idx}"
                    p_act, taken, _ = stack.pop()
                    cond = (not taken) and _eval_pp_expr(arg, local_defs)
                    cur = p_act and cond
                    stack.append((p_act, taken or cur, cur))
                elif kw == "else":
                    if not stack:
                        return "", f"unmatched #else at line {idx}"
                    p_act, taken, _ = stack.pop()
                    cur = p_act and (not taken)
                    stack.append((p_act, True, cur))
                elif kw == "endif":
                    if not stack:
                        return "", f"unmatched #endif at line {idx}"
                    stack.pop()
                out.append("\n")
                continue
            if not stack or stack[-1][2]:
                m_def = re.match(r"#\s*define\s+([A-Za-z_]\w*)(?:\s+(\d+))?\s*$", s)
                if m_def:
                    local_defs[m_def.group(1)] = int(m_def.group(2)) if m_def.group(2) else 1
                else:
                    m_undef = re.match(r"#\s*undef\s+([A-Za-z_]\w*)\b", s)
                    if m_undef:
                        local_defs.pop(m_undef.group(1), None)
        if not stack or stack[-1][2]:
            out.append(raw)
        else:
            out.append("\n")
    if stack:
        return "", f"unclosed #if block (depth={len(stack)})"
    return "".join(out), None


def extract_braced_function(src: str, header_re: str) -> Optional[str]:
    m = re.search(header_re, src, re.M | re.S)
    if not m:
        return None
    brace_start = src.find("{", m.end() - 1)
    if brace_start < 0:
        return None
    depth = 0
    i = brace_start
    n = len(src)
    while i < n:
        ch = src[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return src[m.start() : i + 1]
        i += 1
    return None


def extract_all_global_kernels(src: str) -> Dict[str, str]:
    kernels: Dict[str, str] = {}
    pat = re.compile(
        r"(?:template\s*<[^>]*>\s*)?__global__\s+void\s+(?:__launch_bounds__\s*\([^)]*\)\s*)?([A-Za-z_]\w*)\s*\(",
        re.M | re.S,
    )
    for m in pat.finditer(src):
        name = m.group(1)
        body = extract_braced_function(src[m.start() :], r"__global__\s+void[^{;]*\{")
        if body:
            kernels[name] = body
    return kernels


def _extract_flag_stride_constants(src: str) -> Dict[str, int]:
    consts: Dict[str, int] = {}
    for m in re.finditer(r"constexpr\s+(?:int|size_t|unsigned|uint32_t)\s+([A-Za-z_]\w*)\s*=\s*(\d+)[uUlL]*\s*;", src):
        consts[m.group(1)] = int(m.group(2))
    return consts


def _has_cacheline_flag_stride_expr(code: str, consts: Dict[str, int]) -> bool:
    """True if slot is multiplied by a literal >= 16 or a constexpr >= 16."""
    for m in re.finditer(r"\bslot\s*\*\s*([A-Za-z_]\w*|\d+)|([A-Za-z_]\w*|\d+)\s*\*\s*slot\b", code):
        tok = m.group(1) or m.group(2)
        if tok.isdigit() and int(tok) >= 16:
            return True
        if tok in consts and consts[tok] >= 16:
            return True
    return False


# ---------------------------------------------------------------------------
# Static / structural auditors for R1, R2, R3
# ---------------------------------------------------------------------------


def audit_r1_static(pp_hpp: str, pp_hip: str, seams_cpp: str) -> List[Finding]:
    findings: List[Finding] = []
    for label, src, fname in (
        ("musa_sym_pp.hpp", pp_hpp, "musa_sym_pp.hpp"),
        ("musa_sym_pp.hip", pp_hip, "musa_sym_pp.hip"),
        ("seams.cpp", seams_cpp, "seams.cpp"),
    ):
        for mode, defs in COMPILE_MODES.items():
            _, err = preprocess_view(src, defs)
            if err:
                findings.append(Finding("R1_PP_UNBALANCED", fname, f"{label} {mode}: {err}"))

    pp_hip_view, _ = preprocess_view(pp_hip, COMPILE_MODES["HIP_HOST"])
    pp_hpp_view, _ = preprocess_view(pp_hpp, COMPILE_MODES["HIP_HOST"])
    seams_hip_view, _ = preprocess_view(seams_cpp, COMPILE_MODES["HIP_HOST"])

    if "sym_pp_enabled_by_env" not in pp_hpp_view:
        findings.append(Finding("R1_ENV_API_MISSING", "musa_sym_pp.hpp", "sym_pp_enabled_by_env missing in HIP_HOST view"))
    if "HERD_ROCM_SYM_PP" not in pp_hip_view:
        findings.append(Finding("R1_ENV_VAR_MISSING", "musa_sym_pp.hip", "HERD_ROCM_SYM_PP missing in HIP_HOST view"))

    en_fn = extract_braced_function(pp_hip_view, r"bool\s+sym_pp_enabled_by_env\s*\([^)]*\)[^{;]*\{")
    if not en_fn:
        findings.append(Finding("R1_ENV_PARSER_MISSING", "musa_sym_pp.hip", "HIP sym_pp_enabled_by_env() missing"))
    else:
        # Check either inline or delegated helper has abort + HERD_ROCM_SYM_PP tag
        combined = en_fn
        for call_m in re.finditer(r"\b([A-Za-z_]\w*parse\w*)\s*\(", en_fn):
            hfn = extract_braced_function(pp_hip_view, rf"bool\s+{re.escape(call_m.group(1))}\s*\([^)]*\)[^{{;]*\{{")
            if hfn:
                combined += "\n" + hfn
        if "abort(" not in combined:
            findings.append(Finding("R1_ENV_INVALID_NO_ABORT", "musa_sym_pp.hip", "HIP HERD_ROCM_SYM_PP parser must std::abort() on invalid values"))
        if "HERD_ROCM_SYM_PP" not in combined:
            findings.append(Finding("R1_ENV_STDERR_TAG_MISSING", "musa_sym_pp.hip", "HIP parser must print HERD_ROCM_SYM_PP on invalid value"))

    # Check preflight() exists, reads sym_pp_enabled_by_env() BEFORE any abort (no short-circuit bypass).
    # Exact trinary mutex/dep semantics are verified behaviorally by live C++20 subprocess CCT!
    preflight_fn = extract_braced_function(seams_hip_view, r"void\s+preflight\s*\(\s*\)[^{;]*\{")
    if not preflight_fn:
        findings.append(Finding("R1_PREFLIGHT_MISSING", "seams.cpp", "preflight() missing in HIP_HOST view"))
    else:
        pp_pos = preflight_fn.find("sym_pp_enabled_by_env")
        if pp_pos < 0:
            findings.append(Finding("R1_PREFLIGHT_PP_UNCHECKED", "seams.cpp", "preflight() must query sym_pp_enabled_by_env()"))
        else:
            first_abort = preflight_fn.find("abort(")
            if first_abort >= 0 and pp_pos > first_abort:
                findings.append(Finding("R1_PREFLIGHT_SHORTCIRCUIT", "seams.cpp", "sym_pp_enabled_by_env() must run before any abort() in preflight()"))

    return findings


def audit_r2_static(
    cmake_txt: str,
    pp_hpp: str,
    pp_hip: str,
    tp2_hpp: str,
    tp2_hip: str,
) -> List[Finding]:
    findings: List[Finding] = []

    # 1. CMakeLists.txt wiring
    hip_src_m = re.search(r"HIP_SOURCES\b(.*?)(?:CUDA_SOURCES|PRIVATE_INCLUDE_DIRS|\))", cmake_txt, re.S)
    if not hip_src_m or "src/musa_sym_pp.hip" not in hip_src_m.group(1):
        findings.append(Finding("R2_CMAKE_HIP_SOURCES_MISSING", "CMakeLists.txt", "src/musa_sym_pp.hip missing from HIP_SOURCES"))
    lang_hip_m = re.search(r"set_source_files_properties\s*\((.*?)PROPERTIES\s+LANGUAGE\s+HIP\s*\)", cmake_txt, re.S)
    if not lang_hip_m or "src/musa_sym_pp.hip" not in lang_hip_m.group(1):
        findings.append(Finding("R2_CMAKE_LANG_HIP_MISSING", "CMakeLists.txt", "src/musa_sym_pp.hip missing LANGUAGE HIP property"))

    # 2. Zero musa_sym_tp2 -> musa_sym_pp pollution
    for fname, content in (("musa_sym_tp2.hpp", tp2_hpp), ("musa_sym_tp2.hip", tp2_hip)):
        clean = strip_comments_preserve_newlines(content)
        if re.search(r"\bmusa_sym_pp\b|\bsym_pp_", clean):
            findings.append(Finding("R2_TP2_POLLUTED_BY_SYM_PP", fname, f"{fname} must have 0 dependency on musa_sym_pp"))

    # 3. Preprocess all views of musa_sym_pp.{hpp,hip}
    hip_host, _ = preprocess_view(pp_hip, COMPILE_MODES["HIP_HOST"])
    hip_dev, _ = preprocess_view(pp_hip, COMPILE_MODES["HIP_DEVICE"])
    hip_hdr, _ = preprocess_view(pp_hpp, COMPILE_MODES["HIP_HOST"])
    musa_host, _ = preprocess_view(pp_hip, COMPILE_MODES["MUSA_HOST"])
    cuda_host, _ = preprocess_view(pp_hip, COMPILE_MODES["CUDA_HOST"])

    if not hip_host.strip() or "sym_pp_init_runtime" not in hip_host:
        findings.append(Finding("R2_HIP_SYM_PP_GATED_OUT", "musa_sym_pp.hip", "musa_sym_pp.hip is still gated out in HIP_HOST view"))
        return findings

    # 4. canPeer=0 compliance: no P2P gate in HIP_HOST init + Coherent-Host allocation for both directions
    init_fn = extract_braced_function(hip_host, r"bool\s+sym_pp_init_runtime\s*\([^)]*\)[^{;]*\{")
    if not init_fn:
        findings.append(Finding("R2_HIP_INIT_MISSING", "musa_sym_pp.hip", "sym_pp_init_runtime missing in HIP_HOST"))
    else:
        if "cudaDeviceCanAccessPeer" in init_fn or "hipDeviceCanAccessPeer" in init_fn or "EnablePeerAccess" in init_fn:
            findings.append(Finding("R2_HIP_P2P_GATE_LEAK", "musa_sym_pp.hip", "HIP sym_pp_init_runtime must NOT gate on CanAccessPeer/EnablePeerAccess (canPeer=0 on RX 6800)"))
        for tok in ("hipHostMalloc", "hipHostMallocPortable", "hipHostMallocMapped", "hipHostMallocCoherent", "hipHostGetDevicePointer"):
            if tok not in hip_host:
                findings.append(Finding("R2_HIP_COHERENT_ALLOC_MISSING", "musa_sym_pp.hip", f"missing {tok} in HIP coherent-host allocator"))
        for mb_field in ("pp_inbox1", "pp_flag1", "pp_hn_inbox0", "pp_hn_flag0"):
            if mb_field not in init_fn:
                findings.append(Finding("R2_HIP_MAILBOX_INIT_MISSING", "musa_sym_pp.hip", f"{mb_field} not initialized in HIP sym_pp_init_runtime"))

    # 5. canPeer=0 cross-GPU D2D ban: send_r, send_hn, and copy_r_direct_d2d must NOT use cross-GPU cudaMemcpyDeviceToDevice!
    for fn_name in ("sym_pp_send_r_async", "sym_pp_send_hn_to_gpu0_async", "sym_pp_copy_r_direct_d2d"):
        fn_body = extract_braced_function(hip_host, rf"bool\s+{fn_name}\s*\([^)]*\)[^{{;]*\{{")
        if fn_body and re.search(r"cudaMemcpyDeviceToDevice|hipMemcpyDeviceToDevice", fn_body):
            findings.append(Finding("R2_HIP_SEND_D2D_P2P_LEAK", "musa_sym_pp.hip", f"HIP {fn_name} must NOT use cross-GPU DeviceToDevice memcpy on canPeer=0 RX 6800"))

    # 6. Cleanup must strictly use hipHostFree (NEVER cudaFree) on coherent-host mailboxes
    cleanup_fn = extract_braced_function(hip_host, r"void\s+sym_(?:pp_)?cleanup_all\s*\([^)]*\)[^{;]*\{")
    if not cleanup_fn:
        findings.append(Finding("R2_HIP_CLEANUP_MISSING", "musa_sym_pp.hip", "sym_cleanup_all / sym_pp_cleanup_all missing in HIP_HOST"))
    else:
        if "hipHostFree" not in cleanup_fn:
            findings.append(Finding("R2_HIP_COHERENT_FREE_MISMATCH", "musa_sym_pp.hip", "HIP cleanup must release coherent-host mailboxes with hipHostFree"))
        for mb_field in ("pp_inbox1", "pp_flag1", "pp_hn_inbox0", "pp_hn_flag0"):
            if re.search(rf"\bcudaFree\s*\(\s*rt\.{mb_field}\b", cleanup_fn):
                findings.append(Finding("R2_HIP_COHERENT_FREE_MISMATCH", "musa_sym_pp.hip", f"HIP cleanup must NOT call cudaFree on coherent-host {mb_field}"))

    # 7. Zero clock64() in HIP_DEVICE; require 64B cacheline stride on BOTH wait_and_copy and wait_backoff
    if re.search(r"\bclock64\s*\(", hip_dev):
        findings.append(Finding("R2_HIP_CLOCK64_LEAK", "musa_sym_pp.hip", "clock64() forbidden in HIP_DEVICE (use wall_clock64() + s_sleep(1))"))

    consts = _extract_flag_stride_constants(hip_dev)
    kernels = extract_all_global_kernels(hip_dev)
    push_kernels = {k: v for k, v in kernels.items() if ("push" in k.lower() or "send" in k.lower()) and "bar2" not in k.lower()}
    wait_kernels = {k: v for k, v in kernels.items() if "wait_flag" in k.lower()}

    if not push_kernels:
        findings.append(Finding("R2_HIP_PUSH_KERNEL_MISSING", "musa_sym_pp.hip", "HIP coherent-host push kernel missing"))
    else:
        has_valid_push = False
        for _, body in push_kernels.items():
            has_f4 = ("float4" in body or "uint4" in body)
            has_bar = "__syncthreads" in body
            has_fence = "__threadfence_system" in body
            has_rel = (
                ("__hip_atomic_store" in body and "__ATOMIC_RELEASE" in body and "__HIP_MEMORY_SCOPE_SYSTEM" in body)
                or (
                    re.search(r"store_flag_rel\s*\(", body) is not None
                    and "__hip_atomic_store" in hip_dev
                    and "__ATOMIC_RELEASE" in hip_dev
                    and "__HIP_MEMORY_SCOPE_SYSTEM" in hip_dev
                )
            )
            has_stride = _has_cacheline_flag_stride_expr(body, consts)
            if has_f4 and has_bar and has_fence and has_rel and has_stride:
                bar_pos = body.find("__syncthreads")
                rel_pos = body.find("__hip_atomic_store")
                if rel_pos < 0:
                    rel_pos = body.find("store_flag_rel")
                if bar_pos < rel_pos:
                    has_valid_push = True
        if not has_valid_push:
            findings.append(Finding("R2_HIP_PUSH_ORDERING_INVALID", "musa_sym_pp.hip", "HIP push kernel must copy float4 -> __syncthreads() -> __threadfence_system() -> __hip_atomic_store(RELEASE, SYSTEM) at 64B-strided slot"))

    if not wait_kernels:
        findings.append(Finding("R2_HIP_WAIT_KERNEL_MISSING", "musa_sym_pp.hip", "HIP wait_flag kernels missing"))
    else:
        if "__hip_atomic_load" not in hip_dev or "__ATOMIC_RELAXED" not in hip_dev or "__ATOMIC_ACQUIRE" not in hip_dev or "__HIP_MEMORY_SCOPE_SYSTEM" not in hip_dev:
            findings.append(Finding("R2_HIP_WAIT_ATOMIC_MISSING", "musa_sym_pp.hip", "HIP wait path must use __hip_atomic_load(RELAXED/ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM)"))
        if "__builtin_amdgcn_s_sleep" not in hip_dev:
            findings.append(Finding("R2_HIP_WAIT_SLEEP_MISSING", "musa_sym_pp.hip", "HIP wait loop must throttle with __builtin_amdgcn_s_sleep(1)"))
        if "wall_clock64" not in hip_dev:
            findings.append(Finding("R2_HIP_WAIT_WALLCLOCK_MISSING", "musa_sym_pp.hip", "HIP wait loop must bound spin timeout with wall_clock64()"))
        # BOTH sym_wait_flag_and_copy_r_kernel AND sym_wait_flag_backoff_kernel must apply >=16 u32 stride!
        for wk_name, wk_body in wait_kernels.items():
            if not _has_cacheline_flag_stride_expr(wk_body, consts):
                findings.append(Finding("R2_HIP_FLAG_CACHELINE_STRIDE", "musa_sym_pp.hip", f"{wk_name} missing >=16 uint32_t (64B) cacheline flag stride on slot"))
        if not ("address_space(1)" in hip_dev and "volatile" in hip_dev and "ext_vector_type(4)" in hip_dev):
            findings.append(Finding("R2_HIP_COHERENT_VOLATILE_LOAD", "musa_sym_pp.hip", "HIP wait_and_copy must read coherent-host inbox via address_space(1) volatile ext_vector_type(4) (glc dlc, 0 flat)"))
        wac_body = kernels.get("sym_wait_flag_and_copy_r_kernel", "")
        if not wac_body:
            findings.append(Finding("R2_HIP_WAIT_COPY_KERNEL_MISSING", "musa_sym_pp.hip", "sym_wait_flag_and_copy_r_kernel missing in HIP_DEVICE"))
        elif re.search(r"dst\s*\[\s*i\s*\]\s*=\s*src\s*\[\s*i\s*\]", wac_body):
            findings.append(Finding("R2_HIP_COHERENT_VOLATILE_LOAD", "musa_sym_pp.hip", "sym_wait_flag_and_copy_r_kernel must not do plain cached dst[i] = src[i] on coherent-host src"))

    # 8. Strict isolation of MUSA-only subsystems in HIP views
    forbidden_hip_tokens = (
        "musaGraph_t",
        "musaGraphExec_t",
        "musaGraphGetNodes",
        "musaGraphNodeType",
        "musaSuccess",
        "herd_musa_tp2_graph_hooks",
        "allocate_ep2_resources",
        "sym_ep2_moe_decode",
        "sym_ep2_moe_prefill",
        "sym_ep2_register",
        "sym_lmhead_split_ensure",
        "sym_quant_and_bar2_push_compact_x_kernel",
        "imma_u3_argmax_partial_and_bar2_push",
    )
    for tok in forbidden_hip_tokens:
        if re.search(rf"\b{re.escape(tok)}\b", hip_host) or re.search(rf"\b{re.escape(tok)}\b", hip_dev):
            findings.append(Finding("R2_HIP_MUSA_ONLY_LEAK", "musa_sym_pp.hip", f"MUSA-only token '{tok}' leaked into HIP view"))
    if "sym_split_lmhead_enabled_by_env" in hip_host:
        fn_slm = extract_braced_function(hip_host, r"bool\s+sym_split_lmhead_enabled_by_env\s*\([^)]*\)[^{;]*\{")
        if fn_slm and "return false;" not in fn_slm:
            findings.append(Finding("R2_HIP_MUSA_ONLY_LEAK", "musa_sym_pp.hip", "HIP Phase 1 must keep sym_split_lmhead fail-closed OFF (return false)"))

    # 9. MUSA_HOST preservation & CUDA_HOST zero pollution
    if "HERD_MUSA_SYM_PP" not in musa_host or "sym_ep2_register" not in musa_host:
        findings.append(Finding("R2_MUSA_PRESERVATION", "musa_sym_pp.hip", "MUSA_HOST view lost HERD_MUSA_SYM_PP or sym_ep2_register"))
    musa_env_fn = extract_braced_function(musa_host, r"bool\s+sym_pp_enabled_by_env\s*\([^)]*\)[^{;]*\{")
    if not musa_env_fn or "!(v && v[0] == '0')" not in musa_env_fn:
        findings.append(Finding("R2_MUSA_PRESERVATION", "musa_sym_pp.hip", "MUSA_HOST sym_pp_enabled_by_env default-ON semantics broken"))
    if "sym_pp_init_runtime" in cuda_host:
        findings.append(Finding("R2_CUDA_POLLUTION", "musa_sym_pp.hip", "musa_sym_pp.hip leaked implementation into CUDA_HOST view"))
    if "sym_pp_init_runtime" not in hip_hdr or "sym_pp_is_ready" not in hip_hdr:
        findings.append(Finding("R2_HDR_HIP_MISSING", "musa_sym_pp.hpp", "musa_sym_pp.hpp missing HIP host API declarations"))

    return findings


def _parse_registered_seam_handlers(hip_seams: str) -> Dict[str, str]:
    """Map mangled symbol -> actual C++ handler function name bound in register_seams()."""
    reg_fn = extract_braced_function(hip_seams, r"int\s+register_seams\s*\([^)]*\)[^{;]*\{")
    if not reg_fn:
        return {}
    bindings: Dict[str, str] = {}
    for m in re.finditer(r'\{\s*"([^"]+)"\s*,\s*"[^"]+"\s*,\s*herd::raw\s*\(\s*&([A-Za-z_]\w*)\s*\)', reg_fn):
        bindings[m.group(1)] = m.group(2)
    return bindings


def audit_r3_seams(seams_cpp: str) -> List[Finding]:
    findings: List[Finding] = []
    hip_host, err = preprocess_view(seams_cpp, COMPILE_MODES["HIP_HOST"])
    if err:
        findings.append(Finding("R3_SEAMS_PP_ERR", "seams.cpp", err))
        return findings

    if '#include "musa_sym_pp.hpp"' not in hip_host:
        findings.append(Finding("R3_SEAMS_HDR_MISSING", "seams.cpp", 'seams.cpp HIP_HOST view missing #include "musa_sym_pp.hpp"'))

    # MUSA-only graph audit must stay isolated from HIP_HOST
    for bad in ("musaGraphGetNodes", "musaGraphNodeType", "musaGraphNodeGetType", "musaGraph_t"):
        if re.search(rf"\b{bad}\b", hip_host):
            findings.append(Finding("R3_SEAMS_MUSA_GRAPH_LEAK", "seams.cpp", f"MUSA-only '{bad}' leaked into seams.cpp HIP_HOST view"))

    # preflight must remain wired into feature manifest alongside register_seams
    if not re.search(r"\bpreflight\s*,\s*register_seams\b", hip_host):
        findings.append(Finding("R3_SEAMS_PREFLIGHT_UNWIRED", "seams.cpp", "preflight must remain wired alongside register_seams in feature manifest"))

    # musa_fill_expert_cache initializes sym_pp_init_runtime(false) on split_ && device_ == 1
    fill_fn = extract_braced_function(hip_host, r"void\s+musa_fill_expert_cache\s*\([^)]*\)[^{;]*\{")
    if not fill_fn or "sym_pp_init_runtime" not in fill_fn:
        findings.append(Finding("R3_SEAMS_FILL_INIT_MISSING", "seams.cpp", "musa_fill_expert_cache must call sym_pp_init_runtime(false) when split_ && device_==1 && sym_pp enabled"))

    if "sym_pp_can_take_pair" not in hip_host:
        findings.append(Finding("R3_SEAMS_PP_DISPATCH_MISSING", "seams.cpp", "sym_pp_can_take_pair missing in seams.cpp HIP_HOST view"))

    # Resolve ACTUAL bound handlers dynamically from register_seams() so clean renames never false-positive!
    bindings = _parse_registered_seam_handlers(hip_host)
    sym_expectations = (
        ("eval", "_ZN6strata4poly6Engine4evalEPKiib", ("sym_pp_enabled_by_env", "musa_sym_pp_eval", "original_sym_eval")),
        ("step3", "_ZN6strata4poly6Engine4stepEPKiS3_i", ("sym_pp_enabled_by_env", "musa_sym_pp_step3", "original_sym_step3")),
        ("window", "_ZN6strata4poly6Engine6windowEPKii", ("sym_pp_enabled_by_env", "musa_sym_pp_window", "original_sym_window")),
    )
    for label, mangled, req_toks in sym_expectations:
        hname = bindings.get(mangled)
        if not hname:
            findings.append(Finding("R3_SEAMS_PP_DISPATCH_MISSING", "seams.cpp", f"ROCm register_seams missing binding for '{label}' ({mangled})"))
            continue
        fn_body = extract_braced_function(hip_host, rf"void\s+{re.escape(hname)}\s*\([^)]*\)[^{{;]*\{{")
        if not fn_body:
            findings.append(Finding("R3_SEAMS_PP_DISPATCH_MISSING", "seams.cpp", f"bound handler '{hname}' for '{label}' not defined in HIP_HOST"))
            continue
        for tok in req_toks:
            if tok not in fn_body:
                findings.append(Finding("R3_SEAMS_PP_DISPATCH_MISSING", "seams.cpp", f"bound handler '{hname}' ('{label}') missing token '{tok}'"))

    # Engine::load handler must NOT overwrite e->lo_=0 / e->end_=-1 when HERD_ROCM_SYM_PP=1 && !TP2
    load_h = bindings.get("_ZN6strata4poly6Engine4loadERKNS0_7OptionsE")
    if load_h:
        load_body = extract_braced_function(hip_host, rf"void\s+{re.escape(load_h)}\s*\([^)]*\)[^{{;]*\{{")
        if load_body and "e->lo_ = 0" in load_body and "sym_tp2_enabled_by_env()" not in load_body:
            findings.append(Finding("R3_SEAMS_LOAD_SPLIT_CORRUPTION", "seams.cpp", f"{load_h} overwrites e->lo_=0 without guarding on sym_tp2_enabled_by_env()"))

    # musa_sym_pp_bgen_step (weak ABI entry shared with batch-copy-draft) must support BOTH TP2 and PP2
    bgen_body = extract_braced_function(hip_host, r"bool\s+musa_sym_pp_bgen_step\s*\([^)]*\)[^{;]*\{")
    if not bgen_body:
        findings.append(Finding("R3_SEAMS_PP_DISPATCH_MISSING", "seams.cpp", "musa_sym_pp_bgen_step missing in seams.cpp HIP_HOST"))
    else:
        for tok in ("sym_pp_can_take_pair", "sym_tp2"):
            if tok not in bgen_body:
                findings.append(Finding("R3_SEAMS_PP_DISPATCH_MISSING", "seams.cpp", f"musa_sym_pp_bgen_step missing '{tok}'"))
        # Catch lazy early return `if (!gm::sym_tp2_enabled_by_env()) return false;` that blocks PP2!
        if re.search(r"if\s*\(\s*!\s*(?:gm::)?sym_tp2_enabled_by_env\s*\(\s*\)\s*\)\s*return\s+false\s*;", bgen_body):
            findings.append(Finding("R3_SEAMS_BGEN_PP_BLOCKED", "seams.cpp", "musa_sym_pp_bgen_step returns false whenever !sym_tp2_enabled_by_env(), blocking Sym-PP2!"))

    # Engine::~Engine handler must clean up Sym-PP2 when sym_pp_is_ready() and NEVER null e->st_
    destroy_h = bindings.get("_ZN6strata4poly6EngineD2Ev", "rocm_engine_destroy")
    destroy_fn = extract_braced_function(hip_host, rf"void\s+{re.escape(destroy_h)}\s*\([^)]*\)[^{{;]*\{{")
    if not destroy_fn:
        findings.append(Finding("R3_SEAMS_DESTROY_CLEANUP", "seams.cpp", f"{destroy_h} missing in seams.cpp HIP_HOST"))
    else:
        if "sym_pp_is_ready" not in destroy_fn or ("sym_pp_cleanup_all" not in destroy_fn and "sym_cleanup_all" not in destroy_fn):
            findings.append(Finding("R3_SEAMS_DESTROY_CLEANUP", "seams.cpp", f"{destroy_h} must check sym_pp_is_ready() and clean up Sym-PP2 runtime"))
        if re.search(r"e->st_\s*=\s*nullptr", destroy_fn):
            findings.append(Finding("R3_SEAMS_DESTROY_CLEANUP", "seams.cpp", f"{destroy_h} must NEVER null e->st_"))

    return findings


# ---------------------------------------------------------------------------
# Live C++20 subprocess CCT runner for R1 (10 single + 12 trinary rows)
# ---------------------------------------------------------------------------


def _run_subprocess_expect(cmd: List[str], env: Dict[str, str], expected_kind: str, stderr_tokens: Sequence[str], label: str) -> Optional[str]:
    proc = subprocess.run(cmd, env=env, text=True, capture_output=True, timeout=15)
    if expected_kind == "ok":
        if proc.returncode != 0:
            return f"[{label}] expected ok rc=0, got rc={proc.returncode} stdout={proc.stdout!r} stderr={proc.stderr!r}"
        return None
    aborted = (proc.returncode == -signal.SIGABRT) or (proc.returncode == 128 + signal.SIGABRT)
    if not aborted:
        return f"[{label}] expected SIGABRT, got rc={proc.returncode} stdout={proc.stdout!r} stderr={proc.stderr!r}"
    for tok in stderr_tokens:
        if tok not in proc.stderr:
            return f"[{label}] abort stderr missing '{tok}': stderr={proc.stderr!r}"
    return None


def run_live_r1_env_cct(pp_hip: str, seams_cpp: str, tmpdir: Path) -> List[Finding]:
    findings: List[Finding] = []
    hip_pp, _ = preprocess_view(pp_hip, COMPILE_MODES["HIP_HOST"])
    hip_seams, _ = preprocess_view(seams_cpp, COMPILE_MODES["HIP_HOST"])

    en_fn = extract_braced_function(hip_pp, r"bool\s+sym_pp_enabled_by_env\s*\([^)]*\)[^{;]*\{")
    preflight_fn = extract_braced_function(hip_seams, r"void\s+preflight\s*\(\s*\)[^{;]*\{")
    if not en_fn or not preflight_fn:
        findings.append(Finding("R1_LIVE_EXTRACT_FAILED", "musa_sym_pp.hip", "cannot extract sym_pp_enabled_by_env / preflight for live C++20 CCT"))
        return findings

    # Automatically pull any local helper functions called by sym_pp_enabled_by_env (no hardcoded helper name!)
    helper_fns: List[str] = []
    seen_helpers = set()
    for call_m in re.finditer(r"\b([A-Za-z_]\w*)\s*\(", en_fn):
        cname = call_m.group(1)
        if cname in ("sym_pp_enabled_by_env", "getenv", "fprintf", "abort", "strcmp", "if", "while", "for") or cname in seen_helpers:
            continue
        hfn = extract_braced_function(hip_pp, rf"(?:static\s+)?(?:inline\s+)?bool\s+{re.escape(cname)}\s*\([^)]*\)[^{{;]*\{{")
        if hfn:
            seen_helpers.add(cname)
            helper_fns.append(hfn)

    probe_cpp = f"""
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace herd::grouped_moe {{
static inline bool sym_tp2_parse_rocm_env_value(const char* v) noexcept {{
    if (!v || !*v || (v[0] == '0' && v[1] == '\\0')) return false;
    if (v[0] == '1' && v[1] == '\\0') return true;
    std::fprintf(stderr, "FATAL: invalid HERD_ROCM_SYM_TP2='%s'\\n", v);
    std::abort();
}}
static inline bool sym_tp2_enabled_by_env() noexcept {{
    return sym_tp2_parse_rocm_env_value(std::getenv("HERD_ROCM_SYM_TP2"));
}}
static inline bool sym_tp2_parse_rocm_ar_fp16_env_value(const char* v) noexcept {{
    if (!v || !*v || (v[0] == '0' && v[1] == '\\0')) return false;
    if (v[0] == '1' && v[1] == '\\0') return true;
    std::fprintf(stderr, "FATAL: invalid HERD_ROCM_SYM_TP2_AR_FP16='%s'\\n", v);
    std::abort();
}}
static inline bool sym_tp3_parse_rocm_env_value(const char* v) noexcept {{
    if (!v || !*v || (v[0] == '0' && v[1] == '\\0')) return false;
    if (v[0] == '1' && v[1] == '\\0') return true;
    std::fprintf(stderr, "FATAL: invalid HERD_ROCM_SYM_TP3='%s'\\n", v);
    std::abort();
}}
static inline bool sym_tp3_enabled_by_env() noexcept {{
    return sym_tp3_parse_rocm_env_value(std::getenv("HERD_ROCM_SYM_TP3"));
}}
static inline bool sym_tp3_pingpong_enabled_by_env() noexcept {{
    const char* v = std::getenv("HERD_ROCM_SYM_TP3_PINGPONG");
    if (!v || !*v || (v[0] == '0' && v[1] == '\\0')) return false;
    if (v[0] == '1' && v[1] == '\\0') return true;
    std::fprintf(stderr, "FATAL: invalid HERD_ROCM_SYM_TP3_PINGPONG='%s'\\n", v);
    std::abort();
}}
{"\n".join(helper_fns)}
{en_fn}
}} // namespace herd::grouped_moe

namespace gm = herd::grouped_moe;

static inline bool rocm_imma_repack_env() noexcept {{
    const char* v = std::getenv("HERD_ROCM_IMMA_REPACK");
    if (!v || !*v || (v[0] == '0' && v[1] == '\\0')) return false;
    if (v[0] == '1' && v[1] == '\\0') return true;
    std::fprintf(stderr, "FATAL: invalid HERD_ROCM_IMMA_REPACK='%s'\\n", v);
    std::abort();
}}

{preflight_fn}

int main(int argc, char** argv) {{
    if (argc >= 2 && std::strcmp(argv[1], "single") == 0) {{
        const bool on = gm::sym_pp_enabled_by_env();
        std::printf("PP=%d\\n", on ? 1 : 0);
        return 0;
    }}
    preflight();
    std::printf("PREFLIGHT_OK\\n");
    return 0;
}}
"""
    tmpdir.mkdir(parents=True, exist_ok=True)
    cpp_path = tmpdir / "r1_env_probe.cpp"
    bin_path = tmpdir / "r1_env_probe"
    cpp_path.write_text(probe_cpp, encoding="utf-8")
    comp = subprocess.run(
        ["g++", "-std=c++20", "-O2", str(cpp_path), "-o", str(bin_path)],
        text=True, capture_output=True, timeout=30,
    )
    if comp.returncode != 0:
        findings.append(Finding("R1_LIVE_COMPILE_FAILED", "r1_env_probe.cpp", comp.stderr[-1200:]))
        return findings

    base_env = {k: v for k, v in os.environ.items() if not k.startswith("HERD_")}

    for label, val, exp_kind, exp_bool, toks in ENV_PP_SINGLE_CCT:
        env = dict(base_env)
        if val is not None:
            env["HERD_ROCM_SYM_PP"] = val
        proc = subprocess.run([str(bin_path), "single"], env=env, text=True, capture_output=True, timeout=15)
        if exp_kind == "ok":
            if proc.returncode != 0 or f"PP={1 if exp_bool else 0}" not in proc.stdout:
                findings.append(Finding(
                    "R1_ENV_SINGLE_CCT_FAIL",
                    "musa_sym_pp.hip",
                    f"[{label}] val={val!r} expected PP={int(bool(exp_bool))}, got rc={proc.returncode} out={proc.stdout!r} err={proc.stderr!r}",
                ))
        else:
            aborted = (proc.returncode == -signal.SIGABRT) or (proc.returncode == 128 + signal.SIGABRT)
            if not aborted or any(t not in proc.stderr for t in toks):
                findings.append(Finding(
                    "R1_ENV_INVALID_NO_ABORT",
                    "musa_sym_pp.hip",
                    f"[{label}] val={val!r} expected SIGABRT+{toks}, got rc={proc.returncode} err={proc.stderr!r}",
                ))

    for label, pp_v, tp2_v, rep_v, exp_kind, toks in PREFLIGHT_TRINARY_CCT:
        env = dict(base_env)
        if pp_v is not None:
            env["HERD_ROCM_SYM_PP"] = pp_v
        if tp2_v is not None:
            env["HERD_ROCM_SYM_TP2"] = tp2_v
        if rep_v is not None:
            env["HERD_ROCM_IMMA_REPACK"] = rep_v
        err = _run_subprocess_expect([str(bin_path), "preflight"], env, exp_kind, toks, label)
        if err:
            rule = (
                "R1_PREFLIGHT_MISSING_MUTEX" if "mutex_" in label
                else ("R1_PREFLIGHT_MISSING_REPACK_DEP" if "dep_" in label else "R1_PREFLIGHT_TRINARY_FAIL")
            )
            findings.append(Finding(rule, "seams.cpp", err))

    return findings


# ---------------------------------------------------------------------------
# Live 256T Concurrent Dual-Path 2-Slot Mailbox Simulation (ASan + UBSan)
#   Path A: Aligned fast path (push + sym_wait_flag_and_copy_r_kernel, 64 beats)
#   Path B: Unaligned fallback path (push + sym_wait_flag_backoff_kernel, 8 beats)
# ---------------------------------------------------------------------------


def _extract_hip_mailbox_kernels_for_sim(pp_hip: str) -> Tuple[List[str], Optional[str], Optional[str], Optional[str]]:
    hip_dev, err = preprocess_view(pp_hip, COMPILE_MODES["HIP_DEVICE"])
    if err or not hip_dev.strip():
        return [], None, None, None
    consts = re.findall(r"constexpr\s+(?:int|size_t|unsigned(?:\s+long(?:\s+long)?)?|uint32_t)\s+[A-Za-z_]\w*\s*=\s*[^;]+;", hip_dev)
    kernels = extract_all_global_kernels(hip_dev)
    push_name = next((k for k in kernels if ("push" in k.lower() or "send" in k.lower()) and "bar2" not in k.lower()), None)
    wait_copy = kernels.get("sym_wait_flag_and_copy_r_kernel")
    wait_backoff = kernels.get("sym_wait_flag_backoff_kernel")
    return consts, (kernels[push_name] if push_name else None), wait_copy, wait_backoff


def run_live_r4_256t_mailbox_sim(pp_hip: str, tmpdir: Path, sanitize: bool = True) -> List[Finding]:
    findings: List[Finding] = []
    hip_dev, _ = preprocess_view(pp_hip, COMPILE_MODES["HIP_DEVICE"])
    consts, push_body, wait_copy_body, wait_backoff_body = _extract_hip_mailbox_kernels_for_sim(pp_hip)
    if not push_body or not wait_copy_body or not wait_backoff_body:
        findings.append(Finding(
            "R4_SIM_KERNEL_EXTRACT_FAILED",
            "musa_sym_pp.hip",
            "cannot extract HIP push, sym_wait_flag_and_copy_r_kernel, and sym_wait_flag_backoff_kernel for 256T sim",
        ))
        return findings

    helpers: List[str] = []
    seen_h = set()
    for m in re.finditer(
        r"__device__\s+(?:__forceinline__\s+)?(?:uint32_t|void|float4|uint4)\s+([A-Za-z_]\w*)\s*\([^)]*\)[^{;]*\{",
        hip_dev, re.M | re.S,
    ):
        hname = m.group(1)
        if hname in seen_h:
            continue
        fn = extract_braced_function(hip_dev[m.start() :], r"__device__[^{;]*\{")
        if fn:
            seen_h.add(hname)
            helpers.append(fn)

    push_name_m = re.search(r"__global__\s+void\s+(?:__launch_bounds__\s*\([^)]*\)\s*)?([A-Za-z_]\w*)\s*\(", push_body)
    assert push_name_m is not None
    push_name = push_name_m.group(1)

    def hostify(code: str) -> str:
        c = re.sub(r"__launch_bounds__\s*\([^)]*\)", "", code)
        c = re.sub(r"__attribute__\s*\(\s*\(\s*address_space\s*\(\s*1\s*\)\s*\)\s*\)", "", c)
        c = re.sub(r"__attribute__\s*\(\s*\(\s*ext_vector_type\s*\(\s*4\s*\)\s*\)\s*\)", "__attribute__((vector_size(16)))", c)
        return c

    # Also grab any local typedefs for vector types from HIP_DEVICE so custom DevOps names compile cleanly
    typedefs: List[str] = []
    for tm in re.finditer(r"typedef\s+[^;]*(?:ext_vector_type|address_space)[^;]*;", hip_dev):
        typedefs.append(hostify(tm.group(0)))

    # Deduplicate constexpr declarations cleanly
    uniq_consts: List[str] = []
    seen_c = set()
    for cd in consts:
        nm = re.search(r"\b([A-Za-z_]\w*)\s*=", cd)
        if nm and nm.group(1) not in seen_c:
            seen_c.add(nm.group(1))
            uniq_consts.append(cd)

    sim_cpp = f"""
#include <atomic>
#include <barrier>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

#define __global__
#define __device__
#define __forceinline__ inline
#define __restrict__
#define __HIP_MEMORY_SCOPE_SYSTEM 0

struct float4 {{ float x, y, z, w; }};
static inline float4 make_float4(float x, float y, float z, float w) {{ return {{x, y, z, w}}; }}
{"\n".join(typedefs) if typedefs else "typedef float sym_pp_f32x4 __attribute__((vector_size(16)));\ntypedef sym_pp_f32x4 sym_pp_f32x4_global;"}

struct Dim3 {{ int x, y, z; }};
static thread_local Dim3 threadIdx{{0, 0, 0}};
static thread_local Dim3 blockIdx{{0, 0, 0}};
static thread_local Dim3 blockDim{{256, 1, 1}};
static thread_local std::barrier<>* tl_bar = nullptr;
static std::atomic<uint64_t> g_sleep_calls{{0}};
static std::atomic<unsigned long long> g_virt_ticks{{0}};

static inline void __syncthreads() {{ if (tl_bar) tl_bar->arrive_and_wait(); }}
static inline void __threadfence_system() {{ std::atomic_thread_fence(std::memory_order_seq_cst); }}
static inline void __builtin_amdgcn_s_sleep(int) {{
    const uint64_t n = g_sleep_calls.fetch_add(1, std::memory_order_relaxed) + 1;
    // Accelerate virtual wall_clock64 only after sustained spinning so normal 512T contention never false-timeouts while deadlocks exit in <50ms
    if (n > 200000) g_virt_ticks.fetch_add(5000000ULL, std::memory_order_relaxed);
    std::this_thread::yield();
}}
static inline unsigned long long wall_clock64() {{
    auto us = std::chrono::duration_cast<std::chrono::microseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
    return static_cast<unsigned long long>(us) * 100ULL + g_virt_ticks.load(std::memory_order_relaxed);
}}
static inline uint32_t __hip_atomic_load(uint32_t* p, int mo, int) {{
    return __atomic_load_n(p, mo);
}}
static inline void __hip_atomic_store(uint32_t* p, uint32_t v, int mo, int) {{
    __atomic_store_n(p, v, mo);
}}

{"\n".join(uniq_consts)}
{"\n".join(hostify(h) for h in helpers)}
{hostify(push_body)}
{hostify(wait_copy_body)}
{hostify(wait_backoff_body)}

static constexpr uint32_t kPoison = 0xDEADBEEFu;
static constexpr size_t kGuardU32 = 16u;

template <typename Fn>
static void call_push_kernel(Fn fn, const float4* src, float4* dst, volatile uint32_t* flag,
                             uint32_t* seq_tx, int slot, size_t n_f4) {{
    if constexpr (requires {{ fn(src, dst, flag, seq_tx, slot, n_f4); }}) {{
        fn(src, dst, flag, seq_tx, slot, n_f4);
    }} else if constexpr (requires {{ fn(flag, seq_tx, slot, src, dst, n_f4); }}) {{
        fn(flag, seq_tx, slot, src, dst, n_f4);
    }} else if constexpr (requires {{ fn(src, dst, n_f4, flag, seq_tx, slot); }}) {{
        fn(src, dst, n_f4, flag, seq_tx, slot);
    }} else if constexpr (requires {{ fn(dst, src, n_f4, flag, seq_tx, slot); }}) {{
        fn(dst, src, n_f4, flag, seq_tx, slot);
    }} else {{
        static_assert(sizeof(Fn) == 0, "Unsupported push kernel signature");
    }}
}}

int main(int argc, char** argv) {{
    constexpr int kSlots = 2;
    const int kBeats = (argc >= 2) ? std::atoi(argv[1]) : 64;
    constexpr int kBackoffBeats = 8;
    constexpr int kT = 256;
    constexpr size_t kMaxF4 = 8192u; // 128 KiB
    const size_t beat_f4s[4] = {{1u, 8u, 2048u, 8192u}};

    std::vector<uint32_t> inbox_raw[kSlots];
    float4* inbox[kSlots];
    for (int s = 0; s < kSlots; ++s) {{
        inbox_raw[s].assign(kGuardU32 + kMaxF4 * 4u + kGuardU32, kPoison);
        inbox[s] = reinterpret_cast<float4*>(inbox_raw[s].data() + kGuardU32);
    }}
    std::vector<uint32_t> flag_buf(kSlots * 64, 0u);
    uint32_t seq_tx[kSlots] = {{0u, 0u}};
    uint32_t seq_rx[kSlots] = {{0u, 0u}};

    std::vector<std::vector<uint32_t>> src_raw(kBeats), dst_raw(kBeats);
    for (int b = 0; b < kBeats; ++b) {{
        const size_t nf4 = beat_f4s[b & 3];
        src_raw[b].assign(kGuardU32 + nf4 * 4u + kGuardU32, kPoison);
        dst_raw[b].assign(kGuardU32 + nf4 * 4u + kGuardU32, kPoison);
        for (size_t i = 0; i < nf4 * 4u; ++i) {{
            uint32_t bits = uint32_t((b + 1) * 2654435761u) ^ uint32_t(i * 1597334677u);
            if ((bits & 0x7F800000u) == 0x7F800000u) bits &= ~0x00800000u;
            src_raw[b][kGuardU32 + i] = bits;
        }}
    }}

    // ---- Path A (concurrent 256T aligned fast path) + Path B (deterministic backoff stride check) ----
    std::atomic<int> slot_consumed[kSlots] = {{{{-1}}, {{-1}}}};
    std::atomic<int> backoff_tx_ready{{-1}};
    std::atomic<int> backoff_done{{-1}};
    std::atomic<int> backoff_deadlock{{0}};
    std::barrier<> bar_tx(kT);
    std::barrier<> bar_rx(kT);
    std::vector<std::thread> tx_ths, rx_ths;
    tx_ths.reserve(kT);
    rx_ths.reserve(kT);

    for (int t = 0; t < kT; ++t) {{
        tx_ths.emplace_back([&, t]() {{
            tl_bar = &bar_tx;
            threadIdx = {{t, 0, 0}};
            blockDim = {{kT, 1, 1}};
            // Path A: kBeats alternating 2-slot concurrent 256T push || 256T wait_and_copy
            for (int b = 0; b < kBeats; ++b) {{
                const int slot = b & 1;
                if (t == 0 && b >= 2) {{
                    while (slot_consumed[slot].load(std::memory_order_acquire) < b - 2) {{
                        std::this_thread::yield();
                    }}
                }}
                bar_tx.arrive_and_wait();
                const size_t nf4 = beat_f4s[b & 3];
                const float4* src = reinterpret_cast<const float4*>(src_raw[b].data() + kGuardU32);
                call_push_kernel(&{push_name}, src, inbox[slot], flag_buf.data(), seq_tx, slot, nf4);
                bar_tx.arrive_and_wait();
            }}
            if (t == 0) {{
                while (slot_consumed[(kBeats - 1) & 1].load(std::memory_order_acquire) < kBeats - 1) {{
                    std::this_thread::yield();
                }}
            }}
            bar_tx.arrive_and_wait();
            // Path B: publish flag completely, then hand off to sym_wait_flag_backoff_kernel (0-spin exact contract!)
            for (int b = 0; b < kBackoffBeats; ++b) {{
                const int slot = b & 1;
                if (t == 0 && b >= 1) {{
                    while (backoff_done.load(std::memory_order_acquire) < b - 1) {{
                        std::this_thread::yield();
                    }}
                }}
                bar_tx.arrive_and_wait();
                const float4* src = reinterpret_cast<const float4*>(src_raw[b].data() + kGuardU32);
                call_push_kernel(&{push_name}, src, inbox[slot], flag_buf.data(), seq_tx, slot, 1u);
                bar_tx.arrive_and_wait();
                if (t == 0) backoff_tx_ready.store(b, std::memory_order_release);
            }}
        }});
        rx_ths.emplace_back([&, t]() {{
            tl_bar = &bar_rx;
            threadIdx = {{t, 0, 0}};
            blockDim = {{kT, 1, 1}};
            for (int b = 0; b < kBeats; ++b) {{
                const int slot = b & 1;
                const size_t nf4 = beat_f4s[b & 3];
                float4* dst = reinterpret_cast<float4*>(dst_raw[b].data() + kGuardU32);
                if (t == 0) g_sleep_calls.store(0, std::memory_order_relaxed);
                sym_wait_flag_and_copy_r_kernel(flag_buf.data(), seq_rx, slot, inbox[slot], dst, nf4);
                bar_rx.arrive_and_wait();
                if (t == 0) slot_consumed[slot].store(b, std::memory_order_release);
                bar_rx.arrive_and_wait();
            }}
            // Path B: deterministic post-publish check; correct flag stride wakes in 0 spins, wrong stride deadlocks!
            if (t == 0) {{
                for (int b = 0; b < kBackoffBeats; ++b) {{
                    const int slot = b & 1;
                    while (backoff_tx_ready.load(std::memory_order_acquire) < b) {{
                        std::this_thread::yield();
                    }}
                    g_sleep_calls.store(0, std::memory_order_relaxed);
                    sym_wait_flag_backoff_kernel(flag_buf.data(), seq_rx, slot);
                    const uint64_t spins = g_sleep_calls.load(std::memory_order_relaxed);
                    if (spins != 0u) {{
                        std::fprintf(stderr, "BACKOFF_DEADLOCK_TIMEOUT beat=%d slot=%d spins=%llu\\n",
                                     b, slot, static_cast<unsigned long long>(spins));
                        backoff_deadlock.store(1, std::memory_order_release);
                    }}
                    backoff_done.store(b, std::memory_order_release);
                }}
            }}
            bar_rx.arrive_and_wait();
        }});
    }}
    for (auto& th : tx_ths) th.join();
    for (auto& th : rx_ths) th.join();

    if (backoff_deadlock.load(std::memory_order_acquire) != 0) {{
        return 6;
    }}

    for (int b = 0; b < kBeats; ++b) {{
        const size_t nu32 = beat_f4s[b & 3] * 4u;
        for (size_t g = 0; g < kGuardU32; ++g) {{
            if (dst_raw[b][g] != kPoison || dst_raw[b][kGuardU32 + nu32 + g] != kPoison) {{
                std::fprintf(stderr, "OOB_STOMP beat=%d guard=%zu\\n", b, g);
                return 2;
            }}
        }}
        for (size_t i = 0; i < nu32; ++i) {{
            if (dst_raw[b][kGuardU32 + i] != src_raw[b][kGuardU32 + i]) {{
                std::fprintf(stderr, "BIT_MISMATCH beat=%d idx=%zu got=0x%08x exp=0x%08x\\n",
                             b, i, dst_raw[b][kGuardU32 + i], src_raw[b][kGuardU32 + i]);
                return 3;
            }}
        }}
    }}
    const uint32_t exp_slot_total = uint32_t((kBeats + kBackoffBeats) / 2);
    if (flag_buf[0] != exp_slot_total) {{
        std::fprintf(stderr, "FLAG0_BAD got=%u exp=%u\\n", flag_buf[0], exp_slot_total);
        return 4;
    }}
    int slot1_off = -1;
    for (int off = 16; off < 64; ++off) {{
        if (flag_buf[off] == exp_slot_total) {{ slot1_off = off; break; }}
    }}
    if (slot1_off < 16 || flag_buf[1] != 0u) {{
        std::fprintf(stderr, "FLAG_STRIDE_BAD flag[1]=%u slot1_off=%d\\n", flag_buf[1], slot1_off);
        return 5;
    }}

    std::printf("MAILBOX_256T_DUALPATH_OK\\n");
    return 0;
}}
"""
    tmpdir.mkdir(parents=True, exist_ok=True)
    cpp_path = tmpdir / "r4_mailbox_sim.cpp"
    bin_path = tmpdir / "r4_mailbox_sim"
    cpp_path.write_text(sim_cpp, encoding="utf-8")
    flags = ["g++", "-std=c++20", "-O2", "-pthread"]
    if sanitize:
        flags += ["-fsanitize=address,undefined", "-fno-omit-frame-pointer"]
    comp = subprocess.run(flags + [str(cpp_path), "-o", str(bin_path)], text=True, capture_output=True, timeout=60)
    if comp.returncode != 0:
        findings.append(Finding("R4_SIM_COMPILE_FAILED", "musa_sym_pp.hip", comp.stderr[-1500:]))
        return findings
    beats_arg = "64" if sanitize else "16"
    run = subprocess.run([str(bin_path), beats_arg], text=True, capture_output=True, timeout=60)
    if run.returncode != 0 or "MAILBOX_256T_DUALPATH_OK" not in run.stdout:
        findings.append(Finding("R4_SIM_EXEC_FAILED", "musa_sym_pp.hip", f"rc={run.returncode} out={run.stdout!r} err={run.stderr!r}"))
    return findings


# ---------------------------------------------------------------------------
# Live hipcc gfx1030 ISA hard gates for R4
# ---------------------------------------------------------------------------


def parse_gfx1030_isa_kernels(asm_text: str) -> Dict[str, Dict[str, int]]:
    stats: Dict[str, Dict[str, int]] = {}
    yaml_blocks = re.findall(
        r"-\s+\.(?:agpr_count|args):.*?(?=\n\s*-\s+\.(?:agpr_count|args):|\namdhsa\.target:|\namdhsa\.version:|\Z)",
        asm_text,
        re.S,
    )
    for blk in yaml_blocks:
        nm = re.search(r"\.name:\s+([^\s]+)", blk)
        if not nm:
            continue
        kname = nm.group(1).strip()

        def _gi(key: str) -> int:
            m = re.search(rf"\.{key}:\s+(\d+)", blk)
            return int(m.group(1)) if m else 0

        stats[kname] = {
            "vgpr": _gi("vgpr_count"),
            "sgpr": _gi("sgpr_count"),
            "lds": _gi("group_segment_fixed_size"),
            "priv": _gi("private_segment_fixed_size"),
            "flat": 0,
            "glc_x4": 0,
            "s_sleep": 0,
            "scratch": 0,
        }
    for kname, st in stats.items():
        pat = re.compile(rf"^{re.escape(kname)}:[ \t]*(?:;[^\n]*)?\n(.*?)(?:^\.Lfunc_end|\Z)", re.M | re.S)
        m = pat.search(asm_text)
        if not m:
            continue
        body = m.group(1)
        st["flat"] = len(re.findall(r"\bflat_(?:load|store)_\w+", body))
        st["scratch"] = len(re.findall(r"\bscratch_(?:load|store)_\w+", body))
        st["glc_x4"] = len(re.findall(r"\bglobal_load_dwordx4\b[^\n]*\bglc\b", body))
        st["s_sleep"] = len(re.findall(r"\bs_sleep\b", body))
    return stats


def run_live_r4_gfx1030_isa(tmpdir: Path) -> List[Finding]:
    findings: List[Finding] = []
    if not Path(HIPCC_BIN).exists():
        findings.append(Finding("R4_ISA_HIPCC_MISSING", "musa_sym_pp.hip", f"{HIPCC_BIN} not found"))
        return findings
    tmpdir.mkdir(parents=True, exist_ok=True)
    asm_out = tmpdir / "musa_sym_pp_gfx1030.s"
    inc_compat = REPO_ROOT / "third_party" / "upstream" / "engine" / "include" / "strata" / "hip_compat"
    inc_up = REPO_ROOT / "third_party" / "upstream" / "engine" / "include"
    cmd = [
        HIPCC_BIN, "-O3", "-std=c++20", "--offload-arch=gfx1030", "-S", "--cuda-device-only",
        "-DSTRATA_USE_HIP", "-D__HIP_PLATFORM_AMD__",
        f"-I{inc_compat}", f"-I{inc_up}", f"-I{GM_SRC}",
        str(SRC_SYM_PP), "-o", str(asm_out),
    ]
    proc = subprocess.run(cmd, text=True, capture_output=True, timeout=120)
    if proc.returncode != 0 or not asm_out.exists():
        findings.append(Finding("R4_ISA_HIPCC_COMPILE_FAILED", "musa_sym_pp.hip", proc.stderr[-1500:]))
        return findings

    stats = parse_gfx1030_isa_kernels(asm_out.read_text(encoding="utf-8", errors="ignore"))
    push_k = [k for k in stats if ("push" in k.lower() or "send" in k.lower()) and "bar2" not in k.lower()]
    wait_copy_k = [k for k in stats if "sym_wait_flag_and_copy_r_kernel" in k]
    wait_backoff_k = [k for k in stats if "sym_wait_flag_backoff_kernel" in k]

    if not push_k:
        findings.append(Finding("R4_ISA_PUSH_SYMBOL_MISSING", "musa_sym_pp.hip", f"no HIP push kernel emitted in gfx1030 asm; found={list(stats.keys())}"))
    if not wait_copy_k:
        findings.append(Finding("R4_ISA_WAIT_SYMBOL_MISSING", "musa_sym_pp.hip", f"sym_wait_flag_and_copy_r_kernel not emitted in gfx1030 asm; found={list(stats.keys())}"))
    if not wait_backoff_k:
        findings.append(Finding("R4_ISA_BACKOFF_SYMBOL_MISSING", "musa_sym_pp.hip", f"sym_wait_flag_backoff_kernel not emitted in gfx1030 asm; found={list(stats.keys())}"))

    for k in push_k + wait_copy_k + wait_backoff_k:
        st = stats[k]
        if st["vgpr"] > 32:
            findings.append(Finding("R4_ISA_VGPR_LIMIT", k, f"vgpr={st['vgpr']} > 32"))
        if st["scratch"] != 0 or st["priv"] != 0:
            findings.append(Finding("R4_ISA_SPILL_OR_PRIV", k, f"scratch={st['scratch']} priv={st['priv']}"))
        if st["lds"] != 0:
            findings.append(Finding("R4_ISA_LDS_NONZERO", k, f"lds={st['lds']} != 0"))
        if st["flat"] != 0:
            findings.append(Finding("R4_ISA_FLAT_LEAK", k, f"flat={st['flat']} != 0"))
    for k in wait_copy_k:
        st = stats[k]
        if st["glc_x4"] < 1:
            findings.append(Finding("R4_ISA_WAIT_MISSING_GLC_X4", k, f"glc_x4={st['glc_x4']} < 1"))
        if st["s_sleep"] < 1:
            findings.append(Finding("R4_ISA_WAIT_MISSING_SLEEP", k, f"s_sleep={st['s_sleep']} < 1"))
    for k in wait_backoff_k:
        st = stats[k]
        if st["s_sleep"] < 1:
            findings.append(Finding("R4_ISA_WAIT_MISSING_SLEEP", k, f"backoff s_sleep={st['s_sleep']} < 1"))
    return findings


# ---------------------------------------------------------------------------
# Canonical Golden Fixture & 18-Mutant Adversarial Kill Matrix (R5)
# ---------------------------------------------------------------------------

GOLDEN_CMAKE = """
herd_declare_feature(grouped-moe
    HIP_SOURCES src/grouped.hip src/musa_sym_tp2.hip src/musa_sym_pp.hip
    CUDA_SOURCES src/grouped.cu)
if(STRATA_ENABLE_HIP)
    set_source_files_properties(src/grouped.hip src/musa_sym_tp2.hip src/musa_sym_pp.hip
        PROPERTIES LANGUAGE HIP)
endif()
"""

GOLDEN_TP2_HPP = "#pragma once\nnamespace herd::grouped_moe { bool sym_tp2_enabled_by_env() noexcept; }\n"
GOLDEN_TP2_HIP = '#include "musa_sym_tp2.hpp"\nnamespace herd::grouped_moe { bool sym_tp2_enabled_by_env() noexcept { return false; } }\n'

GOLDEN_PP_HPP = """#pragma once
#include <cstddef>
#include <cstdint>
namespace herd::grouped_moe {
#if defined(__MUSA_BUILD__) || defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
bool sym_pp_enabled_by_env() noexcept;
bool sym_pp_init_runtime(bool with_ep2 = false) noexcept;
bool sym_pp_is_ready() noexcept;
void sym_pp_cleanup_all() noexcept;
#endif
}
"""

GOLDEN_PP_HIP = """#include "musa_sym_pp.hpp"
#if defined(__MUSA_BUILD__) || defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
#include "herd_rocm_compat.cuh"
#endif
namespace herd::grouped_moe {
namespace {
constexpr int kSymPpSlots = 2;
constexpr int kSymPpFlagStride = 16;
constexpr unsigned long long kSymPpHipSpinLimitTicks = 500000000ULL;

#if defined(__HIP_DEVICE_COMPILE__)
typedef float sym_pp_f32x4 __attribute__((ext_vector_type(4)));
typedef sym_pp_f32x4 __attribute__((address_space(1))) sym_pp_f32x4_global;
#endif

__device__ __forceinline__ uint32_t sym_pp_load_flag_rlx(volatile uint32_t* p) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __hip_atomic_load(const_cast<uint32_t*>(p), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
#else
    return *p;
#endif
}

__device__ __forceinline__ uint32_t sym_pp_load_flag_acq(volatile uint32_t* p) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __hip_atomic_load(const_cast<uint32_t*>(p), __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
#else
    return *p;
#endif
}

__device__ __forceinline__ void sym_pp_store_flag_rel(volatile uint32_t* p, uint32_t v) {
#if defined(__HIP_DEVICE_COMPILE__)
    __hip_atomic_store(const_cast<uint32_t*>(p), v, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
#else
    *p = v;
#endif
}

__device__ __forceinline__ float4 sym_pp_ld_vol_f4(const float4* raw_ptr) {
#if defined(__HIP_DEVICE_COMPILE__)
    const float4 __attribute__((address_space(1)))* ptr =
        (const float4 __attribute__((address_space(1)))*)(raw_ptr);
    const sym_pp_f32x4 v = *reinterpret_cast<const volatile sym_pp_f32x4_global*>(ptr);
    return make_float4(v[0], v[1], v[2], v[3]);
#else
    return *raw_ptr;
#endif
}

__global__ void __launch_bounds__(256)
sym_pp_push_r_coherent_kernel(const float4* __restrict__ src,
                              float4* __restrict__ dst,
                              volatile uint32_t* __restrict__ peer_flag,
                              uint32_t* __restrict__ local_seq_tx,
                              int slot,
                              size_t n_f4) {
    for (size_t i = size_t(threadIdx.x); i < n_f4; i += 256u) {
        dst[i] = src[i];
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence_system();
        const uint32_t seq = local_seq_tx[slot] + 1u;
        local_seq_tx[slot] = seq;
        sym_pp_store_flag_rel(peer_flag + slot * kSymPpFlagStride, seq);
    }
}

__global__ void __launch_bounds__(32)
sym_wait_flag_backoff_kernel(volatile uint32_t* __restrict__ my_flag,
                             uint32_t* __restrict__ local_seq_rx,
                             int slot) {
    if (threadIdx.x == 0) {
        const uint32_t want = local_seq_rx[slot] + 1u;
#if defined(__HIP_DEVICE_COMPILE__)
        volatile uint32_t* fptr = my_flag + slot * kSymPpFlagStride;
        const unsigned long long t0 = wall_clock64();
        uint32_t spin = 0u;
        while (sym_pp_load_flag_rlx(fptr) < want) {
            __builtin_amdgcn_s_sleep(1);
            if ((++spin & 15u) == 0u) {
                if (wall_clock64() - t0 > kSymPpHipSpinLimitTicks) break;
            }
        }
        (void)sym_pp_load_flag_acq(fptr);
        __threadfence_system();
#else
        uint32_t polls = 0u;
        while (my_flag[slot] < want) {
            const long long t0 = clock64();
            while ((clock64() - t0) < 8LL) {}
            if (++polls > 20000000u) break;
        }
        __threadfence_system();
#endif
        local_seq_rx[slot] = want;
    }
}

__global__ void __launch_bounds__(256)
sym_wait_flag_and_copy_r_kernel(volatile uint32_t* __restrict__ my_flag,
                                uint32_t* __restrict__ local_seq_rx,
                                int slot,
                                const float4* __restrict__ src,
                                float4* __restrict__ dst,
                                size_t n_f4) {
    if (threadIdx.x == 0) {
        const uint32_t want = local_seq_rx[slot] + 1u;
#if defined(__HIP_DEVICE_COMPILE__)
        volatile uint32_t* fptr = my_flag + slot * kSymPpFlagStride;
        const unsigned long long t0 = wall_clock64();
        uint32_t spin = 0u;
        while (sym_pp_load_flag_rlx(fptr) < want) {
            __builtin_amdgcn_s_sleep(1);
            if ((++spin & 15u) == 0u) {
                if (wall_clock64() - t0 > kSymPpHipSpinLimitTicks) break;
            }
        }
        (void)sym_pp_load_flag_acq(fptr);
        __threadfence_system();
#else
        uint32_t polls = 0u;
        while (my_flag[slot] < want) {
            const long long t0 = clock64();
            while ((clock64() - t0) < 8LL) {}
            if (++polls > 20000000u) break;
        }
        __threadfence_system();
#endif
        local_seq_rx[slot] = want;
    }
    __syncthreads();
    for (size_t i = size_t(threadIdx.x); i < n_f4; i += 256u) {
#if defined(__HIP_DEVICE_COMPILE__)
        dst[i] = sym_pp_ld_vol_f4(src + i);
#else
        dst[i] = src[i];
#endif
    }
}

void sym_cleanup_all() noexcept {
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
    hipHostFree(rt.pp_inbox1_h[0]);
    hipHostFree(rt.pp_flag1_h);
    hipHostFree(rt.pp_hn_inbox0_h[0]);
    hipHostFree(rt.pp_hn_flag0_h);
#else
    cudaFree(rt.pp_inbox1[0]);
#endif
}
} // namespace

#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
bool sym_pp_parse_rocm_env_value(const char* v) noexcept {
    if (!v || !*v || (v[0] == '0' && v[1] == '\\0')) return false;
    if (v[0] == '1' && v[1] == '\\0') return true;
    std::fprintf(stderr, "[herd-sym-pp] FATAL: invalid HERD_ROCM_SYM_PP='%s' (expected unset, 0, or 1)\\n", v);
    std::abort();
}
bool sym_pp_enabled_by_env() noexcept {
    return sym_pp_parse_rocm_env_value(std::getenv("HERD_ROCM_SYM_PP"));
}
bool sym_split_lmhead_enabled_by_env() noexcept { return false; }
#else
bool sym_pp_enabled_by_env() noexcept {
    const char* v = std::getenv("HERD_MUSA_SYM_PP");
    return !(v && v[0] == '0');
}
bool sym_ep2_register() noexcept { return true; }
#endif

bool sym_pp_init_runtime(bool with_ep2) noexcept {
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
    (void)with_ep2;
    hipHostMalloc(&rt.pp_inbox1_h[0], 1024, hipHostMallocPortable | hipHostMallocMapped | hipHostMallocCoherent);
    hipHostGetDevicePointer(&rt.pp_inbox1[0], rt.pp_inbox1_h[0], 0);
    hipHostMalloc(&rt.pp_flag1_h, kSymPpSlots * kSymPpFlagStride * sizeof(uint32_t), hipHostMallocPortable | hipHostMallocMapped | hipHostMallocCoherent);
    hipHostGetDevicePointer(&rt.pp_flag1, rt.pp_flag1_h, 0);
    hipHostMalloc(&rt.pp_hn_inbox0_h[0], 1024, hipHostMallocPortable | hipHostMallocMapped | hipHostMallocCoherent);
    hipHostGetDevicePointer(&rt.pp_hn_inbox0[0], rt.pp_hn_inbox0_h[0], 0);
    hipHostMalloc(&rt.pp_hn_flag0_h, kSymPpSlots * kSymPpFlagStride * sizeof(uint32_t), hipHostMallocPortable | hipHostMallocMapped | hipHostMallocCoherent);
    hipHostGetDevicePointer(&rt.pp_hn_flag0, rt.pp_hn_flag0_h, 0);
    return true;
#else
    int can01 = 0; cudaDeviceCanAccessPeer(&can01, 0, 1);
    return can01 != 0;
#endif
}

bool sym_pp_send_r_async(int slot, const float* r0, size_t bytes, void* st0, float* host_pass_dst) noexcept {
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
    (void)slot; (void)r0; (void)bytes; (void)st0; (void)host_pass_dst;
    return true;
#else
    return cudaMemcpyAsync(rt.pp_inbox1[slot], r0, bytes, cudaMemcpyDeviceToDevice, st0) == cudaSuccess;
#endif
}

bool sym_pp_send_hn_to_gpu0_async(int slot, const float* hn1, size_t bytes, void* st1) noexcept {
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
    (void)slot; (void)hn1; (void)bytes; (void)st1;
    return true;
#else
    return cudaMemcpyAsync(rt.pp_hn_inbox0[slot], hn1, bytes, cudaMemcpyDeviceToDevice, st1) == cudaSuccess;
#endif
}

bool sym_pp_copy_r_direct_d2d(const float* r0, void* st0, float* r1, void* st1, size_t bytes) noexcept {
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
    (void)r0; (void)st0; (void)r1; (void)st1; (void)bytes;
    return false;
#else
    return cudaMemcpyAsync(r1, r0, bytes, cudaMemcpyDeviceToDevice, st0) == cudaSuccess;
#endif
}

void sym_pp_cleanup_all() noexcept { sym_cleanup_all(); }
} // namespace herd::grouped_moe
#endif
"""

GOLDEN_SEAMS = """
#if defined(__MUSA_BUILD__) || defined(STRATA_USE_HIP)
#include "musa_sym_pp.hpp"
#endif
void preflight() {
#if defined(STRATA_USE_HIP)
    const bool repack_on = rocm_imma_repack_env();
    const bool tp2_on = gm::sym_tp2_enabled_by_env();
    const bool pp_on = gm::sym_pp_enabled_by_env();
    (void)gm::sym_tp2_parse_rocm_ar_fp16_env_value(std::getenv("HERD_ROCM_SYM_TP2_AR_FP16"));
    if (pp_on && tp2_on) {
        std::fprintf(stderr, "[herd-sym-pp] FATAL: HERD_ROCM_SYM_PP=1 and HERD_ROCM_SYM_TP2=1 are mutually exclusive\\n");
        std::abort();
    }
    if (tp2_on && !repack_on) {
        std::fprintf(stderr, "[herd-sym-tp2] FATAL: HERD_ROCM_SYM_TP2=1 requires HERD_ROCM_IMMA_REPACK=1\\n");
        std::abort();
    }
    if (pp_on && !repack_on) {
        std::fprintf(stderr, "[herd-sym-pp] FATAL: HERD_ROCM_SYM_PP=1 requires HERD_ROCM_IMMA_REPACK=1\\n");
        std::abort();
    }
#endif
}
void musa_fill_expert_cache(Engine* e) {
#if defined(__MUSA_BUILD__) || defined(STRATA_USE_HIP)
    if (e->split_ && e->device_ == 1 && gm::sym_pp_enabled_by_env()) {
        (void)gm::sym_pp_init_runtime(false);
    }
#endif
}
bool sym_pp_can_take_pair(const Engine* e0, int n) noexcept { return e0 && n >= 1; }
void rocm_sym_tp2_engine_load(Engine* e, const Options& o) {
    if (!gm::sym_tp2_enabled_by_env()) { original_engine_load(e, o); return; }
    e->lo_ = 0; e->end_ = -1;
}
void rocm_sym_tp2_eval(Engine* e0, const int32_t* tokens, int n, bool want_logits) {
    if (!gm::sym_tp2_enabled_by_env()) {
        if (gm::sym_pp_enabled_by_env()) { musa_sym_pp_eval(e0, tokens, n, want_logits); return; }
        original_sym_eval(e0, tokens, n, want_logits);
        return;
    }
}
void rocm_sym_tp2_step3(Engine* e0, const int* seqs, const int32_t* tokens, int n) {
    if (!gm::sym_tp2_enabled_by_env()) {
        if (gm::sym_pp_enabled_by_env()) { musa_sym_pp_step3(e0, seqs, tokens, n); return; }
        original_sym_step3(e0, seqs, tokens, n);
        return;
    }
}
void rocm_sym_tp2_window(Engine* e0, const int32_t* tokens, int t) {
    if (!gm::sym_tp2_enabled_by_env()) {
        if (gm::sym_pp_enabled_by_env()) { musa_sym_pp_window(e0, tokens, t); return; }
        original_sym_window(e0, tokens, t);
        return;
    }
}
bool musa_sym_pp_bgen_step(Engine& e0, void* session, const void* slots_vec, int slot_count, void* is_eos_fn) noexcept {
    const bool is_tp2 = gm::sym_tp2_enabled_by_env() && sym_tp2_can_take_pair(&e0, slot_count);
    const bool is_pp = !is_tp2 && gm::sym_pp_enabled_by_env() && sym_pp_can_take_pair(&e0, slot_count);
    return is_tp2 || is_pp;
}
void rocm_engine_destroy(Engine* e) {
    if (e && gm::sym_pp_is_ready()) { gm::sym_pp_cleanup_all(); }
}
int register_seams() {
    const struct { const char* symbol; const char* name; void* fn; } seams[] = {
        {"_ZN6strata4poly6Engine4stepEPKiS3_i", "rocm-step3", herd::raw(&rocm_sym_tp2_step3)},
        {"_ZN6strata4poly6Engine4evalEPKiib", "rocm-eval", herd::raw(&rocm_sym_tp2_eval)},
        {"_ZN6strata4poly6Engine6windowEPKii", "rocm-window", herd::raw(&rocm_sym_tp2_window)},
        {"_ZN6strata4poly6Engine4loadERKNS0_7OptionsE", "rocm-load", herd::raw(&rocm_sym_tp2_engine_load)},
        {"_ZN6strata4poly6EngineD2Ev", "rocm-destroy", herd::raw(&rocm_engine_destroy)},
    };
    return 5;
}
HERD_FEATURE("grouped-moe", false, preflight, register_seams, nullptr)
"""


def _sub_once(src: str, old: str, new: str, tag: str) -> str:
    if old not in src:
        raise AssertionError(f"Mutant {tag} anchor not found: {old!r}")
    return src.replace(old, new, 1)


def audit_bundle(
    cmake_txt: str,
    pp_hpp: str,
    pp_hip: str,
    tp2_hpp: str,
    tp2_hip: str,
    seams_cpp: str,
    tmpdir: Optional[Path] = None,
    run_live_env: bool = False,
    run_live_sim: bool = False,
) -> List[Finding]:
    out: List[Finding] = []
    out.extend(audit_r1_static(pp_hpp, pp_hip, seams_cpp))
    out.extend(audit_r2_static(cmake_txt, pp_hpp, pp_hip, tp2_hpp, tp2_hip))
    out.extend(audit_r3_seams(seams_cpp))
    if run_live_env and tmpdir is not None:
        out.extend(run_live_r1_env_cct(pp_hip, seams_cpp, tmpdir))
    if run_live_sim and tmpdir is not None:
        out.extend(run_live_r4_256t_mailbox_sim(pp_hip, tmpdir, sanitize=False))
    return out


class TestWaveR19Pp2RocmMvp(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.cmake_txt = GM_CMAKE.read_text(encoding="utf-8")
        cls.pp_hpp = HDR_SYM_PP.read_text(encoding="utf-8")
        cls.pp_hip = SRC_SYM_PP.read_text(encoding="utf-8")
        cls.tp2_hpp = HDR_SYM_TP2.read_text(encoding="utf-8")
        cls.tp2_hip = SRC_SYM_TP2.read_text(encoding="utf-8")
        cls.seams_cpp = SRC_SEAMS.read_text(encoding="utf-8")

    def test_01_r1_env_and_trinary_mutex_failclosed(self) -> None:
        """{R1}: HERD_ROCM_SYM_PP fail-closed (10 rows) + trinary PPxTP2xREPACK (12 rows) live C++20 CCT."""
        findings = audit_r1_static(self.pp_hpp, self.pp_hip, self.seams_cpp)
        with tempfile.TemporaryDirectory(prefix="r19_pp2_r1_") as td:
            findings.extend(run_live_r1_env_cct(self.pp_hip, self.seams_cpp, Path(td)))
        self.assertEqual(findings, [], "R1 failures:\n" + "\n".join(str(f) for f in findings))

    def test_02_r2_cmake_coherent_mailbox_and_isolation(self) -> None:
        """{R1, R2}: CMake HIP wiring, 0 TP2 pollution, canPeer=0 coherent mailbox, 64B stride, RDNA2 atomics & MUSA isolation."""
        findings = audit_r2_static(self.cmake_txt, self.pp_hpp, self.pp_hip, self.tp2_hpp, self.tp2_hip)
        self.assertEqual(findings, [], "R2 failures:\n" + "\n".join(str(f) for f in findings))

    def test_03_r3_seams_dispatch_and_lifecycle(self) -> None:
        """{R1, R3}: seams.cpp HIP Sym-PP2 init, split preservation, dynamic symbol dispatch & teardown lifecycle."""
        findings = audit_r3_seams(self.seams_cpp)
        self.assertEqual(findings, [], "R3 failures:\n" + "\n".join(str(f) for f in findings))

    def test_04_r4_live_256t_mailbox_sim_and_gfx1030_isa(self) -> None:
        """{R2, R4}: Real 256T ASan+UBSan dual-path (aligned 64-beat + backoff 8-beat) sim + live hipcc gfx1030 ISA gates."""
        with tempfile.TemporaryDirectory(prefix="r19_pp2_r4_") as td:
            td_p = Path(td)
            findings = run_live_r4_256t_mailbox_sim(self.pp_hip, td_p, sanitize=True)
            findings.extend(run_live_r4_gfx1030_isa(td_p))
        self.assertEqual(findings, [], "R4 failures:\n" + "\n".join(str(f) for f in findings))

    def test_05_r5_adversarial_18_mutant_kill_matrix(self) -> None:
        """{R1..R5}: 0 FP on canonical golden + 18/18 single-fault adversarial mutants killed by exact rule."""
        with tempfile.TemporaryDirectory(prefix="r19_pp2_r5_") as td:
            td_p = Path(td)
            golden_dir = td_p / "golden"
            golden_dir.mkdir(parents=True, exist_ok=True)
            golden_findings = audit_bundle(
                GOLDEN_CMAKE, GOLDEN_PP_HPP, GOLDEN_PP_HIP, GOLDEN_TP2_HPP, GOLDEN_TP2_HIP, GOLDEN_SEAMS,
                tmpdir=golden_dir, run_live_env=True, run_live_sim=True,
            )
            self.assertEqual(golden_findings, [], f"Golden false positives: {golden_findings}")

            # 18 targeted single-fault adversarial mutants:
            # (name, target_file_key, old, new, expected_rule_prefix, live_env, live_sim)
            mutants: Sequence[Tuple[str, str, str, str, str, bool, bool]] = (
                ("M01_ENV_DEFAULT_ON", "pp_hip",
                 "if (!v || !*v || (v[0] == '0' && v[1] == '\\0')) return false;",
                 "if (!v || !*v) return true; if (v[0] == '0' && v[1] == '\\0') return false;",
                 "R1_ENV_SINGLE_CCT_FAIL", True, False),
                ("M02_ENV_INVALID_NO_ABORT", "pp_hip",
                 'std::fprintf(stderr, "[herd-sym-pp] FATAL: invalid HERD_ROCM_SYM_PP=\'%s\' (expected unset, 0, or 1)\\n", v);\n    std::abort();',
                 "return false;",
                 "R1_ENV_INVALID_NO_ABORT", True, False),
                ("M03_PREFLIGHT_MISSING_MUTEX", "seams",
                 '    if (pp_on && tp2_on) {\n        std::fprintf(stderr, "[herd-sym-pp] FATAL: HERD_ROCM_SYM_PP=1 and HERD_ROCM_SYM_TP2=1 are mutually exclusive\\n");\n        std::abort();\n    }',
                 "    // mutex removed",
                 "R1_PREFLIGHT_MISSING_MUTEX", True, False),
                ("M04_PREFLIGHT_MISSING_REPACK_DEP", "seams",
                 '    if (pp_on && !repack_on) {\n        std::fprintf(stderr, "[herd-sym-pp] FATAL: HERD_ROCM_SYM_PP=1 requires HERD_ROCM_IMMA_REPACK=1\\n");\n        std::abort();\n    }',
                 "    // repack dep removed",
                 "R1_PREFLIGHT_MISSING_REPACK_DEP", True, False),
                ("M05_CMAKE_MISSING_SYM_PP_HIP", "cmake",
                 "HIP_SOURCES src/grouped.hip src/musa_sym_tp2.hip src/musa_sym_pp.hip",
                 "HIP_SOURCES src/grouped.hip src/musa_sym_tp2.hip",
                 "R2_CMAKE_HIP_SOURCES_MISSING", False, False),
                ("M06_TP2_DEPENDS_ON_SYM_PP", "tp2_hip",
                 "return false;",
                 "return sym_pp_enabled_by_env();",
                 "R2_TP2_POLLUTED_BY_SYM_PP", False, False),
                ("M07_HIP_PEER_ACCESS_GATE_LEAK", "pp_hip",
                 "    (void)with_ep2;",
                 "    (void)with_ep2; int c01=0; cudaDeviceCanAccessPeer(&c01, 0, 1); if (!c01) return false;",
                 "R2_HIP_P2P_GATE_LEAK", False, False),
                ("M08_HIP_COHERENT_WRONG_FREE", "pp_hip",
                 "    hipHostFree(rt.pp_inbox1_h[0]);",
                 "    cudaFree(rt.pp_inbox1[0]);",
                 "R2_HIP_COHERENT_FREE_MISMATCH", False, False),
                ("M09_HIP_FLAG_NO_CACHELINE_STRIDE", "pp_hip",
                 "constexpr int kSymPpFlagStride = 16;",
                 "constexpr int kSymPpFlagStride = 1;",
                 "R2_HIP_FLAG_CACHELINE_STRIDE", False, False),
                ("M10_HIP_CLOCK64_LEAK", "pp_hip",
                 "const unsigned long long t0 = wall_clock64();",
                 "const unsigned long long t0 = clock64();",
                 "R2_HIP_CLOCK64_LEAK", False, False),
                ("M11_HIP_MISSING_AS1_VOLATILE_LOAD", "pp_hip",
                 "        dst[i] = sym_pp_ld_vol_f4(src + i);",
                 "        dst[i] = src[i];",
                 "R2_HIP_COHERENT_VOLATILE_LOAD", False, False),
                ("M12_HIP_MUSA_ONLY_LEAK", "pp_hip",
                 "bool sym_split_lmhead_enabled_by_env() noexcept { return false; }",
                 "bool sym_split_lmhead_enabled_by_env() noexcept { return true; }",
                 "R2_HIP_MUSA_ONLY_LEAK", False, False),
                ("M13_SEAMS_MISSING_PP_DISPATCH", "seams",
                 "if (gm::sym_pp_enabled_by_env()) { musa_sym_pp_step3(e0, seqs, tokens, n); return; }",
                 "// pp step3 dropped",
                 "R3_SEAMS_PP_DISPATCH_MISSING", False, False),
                ("M14_SEAMS_MISSING_DESTROY_CLEANUP", "seams",
                 "if (e && gm::sym_pp_is_ready()) { gm::sym_pp_cleanup_all(); }",
                 "if (e) { e->st_ = nullptr; }",
                 "R3_SEAMS_DESTROY_CLEANUP", False, False),
                ("M15_LIVE_256T_BAD_PUSH_OFFSET", "pp_hip",
                 "        dst[i] = src[i];",
                 "        dst[i] = src[i ? i - 1 : 0];",
                 "R4_SIM_EXEC_FAILED", False, True),
                ("M16_MUSA_DEFAULT_REGRESSION", "pp_hip",
                 "return !(v && v[0] == '0');",
                 "return (v && v[0] == '1');",
                 "R2_MUSA_PRESERVATION", False, False),
                ("M17_HIP_BACKOFF_MISSING_STRIDE_DEADLOCK", "pp_hip",
                 "__global__ void __launch_bounds__(32)\nsym_wait_flag_backoff_kernel(volatile uint32_t* __restrict__ my_flag,\n                             uint32_t* __restrict__ local_seq_rx,\n                             int slot) {\n    if (threadIdx.x == 0) {\n        const uint32_t want = local_seq_rx[slot] + 1u;\n#if defined(__HIP_DEVICE_COMPILE__)\n        volatile uint32_t* fptr = my_flag + slot * kSymPpFlagStride;",
                 "__global__ void __launch_bounds__(32)\nsym_wait_flag_backoff_kernel(volatile uint32_t* __restrict__ my_flag,\n                             uint32_t* __restrict__ local_seq_rx,\n                             int slot) {\n    if (threadIdx.x == 0) {\n        const uint32_t want = local_seq_rx[slot] + 1u;\n#if defined(__HIP_DEVICE_COMPILE__)\n        volatile uint32_t* fptr = my_flag + slot;",
                 "R2_HIP_FLAG_CACHELINE_STRIDE", False, True),
                ("M18_HIP_SEND_D2D_P2P_LEAK", "pp_hip",
                 "    (void)slot; (void)hn1; (void)bytes; (void)st1;\n    return true;",
                 "    return cudaMemcpyAsync(rt.pp_hn_inbox0[slot], hn1, bytes, cudaMemcpyDeviceToDevice, st1) == cudaSuccess;",
                 "R2_HIP_SEND_D2D_P2P_LEAK", False, False),
            )

            for idx, (mname, target, old, new, exp_prefix, live_env, live_sim) in enumerate(mutants, 1):
                with self.subTest(mutant=mname):
                    bundle = {
                        "cmake": GOLDEN_CMAKE,
                        "pp_hpp": GOLDEN_PP_HPP,
                        "pp_hip": GOLDEN_PP_HIP,
                        "tp2_hpp": GOLDEN_TP2_HPP,
                        "tp2_hip": GOLDEN_TP2_HIP,
                        "seams": GOLDEN_SEAMS,
                    }
                    bundle[target] = _sub_once(bundle[target], old, new, mname)
                    mdir = td_p / f"m{idx:02d}"
                    mdir.mkdir(exist_ok=True)
                    fnds = audit_bundle(
                        bundle["cmake"], bundle["pp_hpp"], bundle["pp_hip"],
                        bundle["tp2_hpp"], bundle["tp2_hip"], bundle["seams"],
                        tmpdir=mdir, run_live_env=live_env, run_live_sim=live_sim,
                    )
                    hit_ids = [f.rule_id for f in fnds]
                    self.assertTrue(
                        any(rid.startswith(exp_prefix) for rid in hit_ids),
                        f"Mutant {mname} escaped! expected prefix {exp_prefix!r}, got {hit_ids}",
                    )
                    if mname == "M17_HIP_BACKOFF_MISSING_STRIDE_DEADLOCK":
                        # Verify BOTH static rule AND live 256T backoff sim caught slot=1 deadlock!
                        self.assertIn("R4_SIM_EXEC_FAILED", hit_ids, f"M17 live backoff sim missed slot=1 deadlock: {hit_ids}")


if __name__ == "__main__":
    unittest.main()
