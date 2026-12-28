#!/usr/bin/env python3
"""
Adversarial Constrained Combinatorial Testing (CCT) + Algorithm G Coordinates +
Live g++ Subprocess Fail-Closed Env Probe + Live Dual-Rank C++20 ASan/UBSan
Multi-Threaded Kernel Execution + Live hipcc gfx1030 ISA Basic-Block Audit +
14-Mutant Kill Matrix (10 static + 4 live 256T runtime) for Wave R13-A
(`musa_sym_tp2.hip` Per-Row AllReduce Lean Fences, Relaxed Spin, Global Vec128
Coherent Load, and Row-Group 1/2/4 A/B).

Ordered Requirements (N = 6, preserving dependency & precedence order):
  1. R1_WAIT_BACKOFF_RELAXED_SPIN_AND_ACQUIRE_EXIT
     - 4 build modes ({HIP_DEVICE, HIP_CXX_HOST, MUSA_DEVICE, MUSA_CXX_HOST})
       preprocess cleanly with zero unbalanced directives and strict MUSA isolation.
     - Under HIP_DEVICE, `sym_tp2_wait_flag_backoff`:
       * Spin loop body/condition MUST use `__ATOMIC_RELAXED` system-scope load
         and MUST NOT invoke `__ATOMIC_ACQUIRE` or `sym_tp2_load_flag_acq` inside
         the spin loop (prevents per-iteration `buffer_gl0_inv + buffer_gl1_inv`).
       * Spin loop MUST throttle `wall_clock64()` timeout checks (stride >= 8,
         e.g. every 16 iterations) while preserving `kSymTp2HipSpinLimitTicks`
         and `break` timeout fuse.
       * AFTER exiting the spin loop, MUST perform an explicit system-scope
         acquire (`__hip_atomic_load(..., __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM)`
         or `sym_tp2_load_flag_acq`) AND a post-wait `__threadfence_system()`
         (preserves Acquire-Release ordering and `rocm_wave_r3a` guardrail).
     - Under MUSA_DEVICE, `sym_tp2_wait_flag_backoff` stays strictly untouched
       (`clock64()`, `kSymTp2SpinLimitCycles`, `__threadfence_system()`, no HIP intrinsics).
  2. R2_LD_VOL_U4_GLOBAL_ADDRSPACE
     - Under HIP_DEVICE, `sym_tp2_ld_vol_u4` MUST retain 128-bit `const volatile`
       vector load semantics (compatible with `rocm_wave_r6`, zero scalar 4x32-bit
       fallback, zero bare `*ptr`) AND qualify the vector pointee with AMDGPU global
       address space (`address_space(1)` / `HERD_AS_GLOBAL` / `HERD_GLOBAL_PTR`)
       so `gfx1030` emits `global_load_dwordx4 ... glc dlc` with ZERO `flat_load_dwordx4`.
     - Stays strictly isolated from MUSA_DEVICE.
  3. R3_PERROW_LEAN_FENCES_AND_ROWGROUP_ENV_DISPATCH
     - Both `sym_tp2_allreduce_perrow_fp16_kernel` and
       `sym_tp2_moe_combine_ar_gr_write_perrow_fp16_kernel` preserve causal order:
         push -> `__threadfence_system()` -> `__syncthreads()` ->
         `if (tid == 0) { sym_tp2_store_flag_rel; sym_tp2_wait_flag_backoff; }` ->
         `__syncthreads()` -> `sym_tp2_ld_vol_u4`,
       while stripping the 3 redundant `__threadfence_system()` calls around `tid == 0`
       (at most 2 `__threadfence_system()` calls in kernel body; ideally 1 after push).
     - Fail-closed env toggle `HERD_ROCM_SYM_TP2_AR_ROWGROUP` verified via live `g++`
       subprocess probe across 13 Algorithm G coordinates:
         unset / "" / "1" -> 1; "2" -> 2; "4" -> 4;
         "0", "3", "-1", "5", "8", "01", "1 ", "abc" -> SIGABRT + stderr diagnostic.
     - Row-group dispatch & kernel contract:
       * Supports `rg in {1, 2, 4}` via either parameterized perrow kernels or dedicated
         rowgroup kernels wired in both `sym_tp2_allreduce_f32_inplace` and
         `sym_tp2_moe_combine_allreduce_gr_write`.
       * Grid uses `n_ctas = (rows + rg - 1) / rg` (or `rows / rg` when divisible,
         safely falling back to `rg = 1` otherwise); per-group flag uses 64B cacheline
         stride (`grp * kSymTp2PerRowFlagStride`); Last-CTA checks `n_ctas - 1` /
         `gridDim.x - 1` (NEVER erroneously `rows - 1` when `rg > 1`!).
  4. R4_LIVE_DUAL_RANK_CPP20_EXEC_AND_CCT
     - Live C++20 multi-threaded dual-rank (Rank 0 + Rank 1 concurrent execution with
       ASan + UBSan) running the REAL extracted kernel bodies from `musa_sym_tp2.hip`
       across Algorithm G coordinates:
         `rg in {1, 2, 4}` x `rows in {1, 2, 3, 5, 8, 13, 16}` x
         `cta_order in {asc, desc, interleaved}` x `4 consecutive HIP Graph Replays` x
         `eid = -1 with NaN poison in d_buf & wts = 0` x `FP16 +/-70000 clamp` x
         `tap_out in {null, aligned16, unaligned_p4}` x `hc in {1, 4}`,
       checking 0-ULP exact match against IEEE-754 FP16 reference oracle, 0 deadlock,
       0 OOB canary corruption.
  5. R5_LIVE_GFX1030_ISA_GATES
     - Live `/opt/rocm/bin/hipcc -O3 -std=c++20 --offload-arch=gfx1030 -DSTRATA_USE_HIP
       -D__HIP_PLATFORM_AMD__ -S --cuda-device-only` audit of `musa_sym_tp2.hip`:
       * `sym_tp2_allreduce_perrow_fp16_kernel`:
         `vgpr <= 32, spill == 0, priv == 0, lds == 0, flat == 0, flat_load_dwordx4 == 0,
          global_load_dwordx4_glc >= 1, gl0_inv + gl1_inv <= 8,
          spin_loop_gl_inv == 0, atomic_add >= 1, s_barrier >= 3`.
       * `sym_tp2_moe_combine_ar_gr_write_perrow_fp16_kernel`:
         `vgpr <= 48, spill == 0, priv == 0, lds == 0, flat == 0, flat_load_dwordx4 == 0,
          global_load_dwordx4_glc >= 1, gl0_inv + gl1_inv <= 8,
          spin_loop_gl_inv == 0, atomic_add >= 1, s_barrier >= 3`.
       * Any dedicated `rowgroup` FP16 AR / MoE combine kernels also checked against
         `spill == 0, priv == 0, flat == 0, flat_load_dwordx4 == 0, gl_inv <= 8,
          spin_loop_gl_inv == 0`.
  6. R6_ADVERSARIAL_14_MUTANT_KILL_MATRIX
     - 0 false positives on clean contract-compliant fixture; 14/14 kills across
       10 static contract mutants (M01-M10) + 4 live 256T dual-rank runtime mutants
       (M11-M14).

Runnable command:
  PYTHONDONTWRITEBYTECODE=1 python3 -B \
    /home/kunweiz/PolyStrataHerd-rocm/features/grouped-moe/tests/rocm_wave_r13a_tp2_ar_lean_test.py -v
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

SRC_SYM_TP2 = GM_SRC / "musa_sym_tp2.hip"

ORDERED_REQS: Tuple[str, ...] = (
    "R1_WAIT_BACKOFF_RELAXED_SPIN_AND_ACQUIRE_EXIT",
    "R2_LD_VOL_U4_GLOBAL_ADDRSPACE",
    "R3_PERROW_LEAN_FENCES_AND_ROWGROUP_ENV_DISPATCH",
    "R4_LIVE_DUAL_RANK_CPP20_EXEC_AND_CCT",
    "R5_LIVE_GFX1030_ISA_GATES",
    "R6_ADVERSARIAL_14_MUTANT_KILL_MATRIX",
)

COVERED_CCT_SUBSETS: Tuple[Tuple[str, ...], ...] = (
    ("R1_WAIT_BACKOFF_RELAXED_SPIN_AND_ACQUIRE_EXIT",),
    ("R2_LD_VOL_U4_GLOBAL_ADDRSPACE",),
    ("R1_WAIT_BACKOFF_RELAXED_SPIN_AND_ACQUIRE_EXIT", "R2_LD_VOL_U4_GLOBAL_ADDRSPACE"),
    ("R3_PERROW_LEAN_FENCES_AND_ROWGROUP_ENV_DISPATCH",),
    ("R1_WAIT_BACKOFF_RELAXED_SPIN_AND_ACQUIRE_EXIT", "R3_PERROW_LEAN_FENCES_AND_ROWGROUP_ENV_DISPATCH"),
    (
        "R1_WAIT_BACKOFF_RELAXED_SPIN_AND_ACQUIRE_EXIT",
        "R2_LD_VOL_U4_GLOBAL_ADDRSPACE",
        "R3_PERROW_LEAN_FENCES_AND_ROWGROUP_ENV_DISPATCH",
        "R4_LIVE_DUAL_RANK_CPP20_EXEC_AND_CCT",
    ),
    (
        "R1_WAIT_BACKOFF_RELAXED_SPIN_AND_ACQUIRE_EXIT",
        "R2_LD_VOL_U4_GLOBAL_ADDRSPACE",
        "R3_PERROW_LEAN_FENCES_AND_ROWGROUP_ENV_DISPATCH",
        "R5_LIVE_GFX1030_ISA_GATES",
    ),
    ORDERED_REQS,
)

MODES: Dict[str, Dict[str, int]] = {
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
    "MUSA_CXX_HOST": {
        "__MUSA_BUILD__": 1,
        "STRATA_ENABLE_MUSA": 1,
    },
}

K_AR_PERROW = "sym_tp2_allreduce_perrow_fp16_kernel"
K_COMB_PERROW = "sym_tp2_moe_combine_ar_gr_write_perrow_fp16_kernel"
ENV_ROWGROUP = "HERD_ROCM_SYM_TP2_AR_ROWGROUP"


@dataclass(frozen=True)
class Finding:
    rule: str
    detail: str


# ============================================================================
# C/C++ Preprocessor & Comment-Safe Parsing Utilities
# ============================================================================

def strip_comments_preserve_newlines(src: str) -> str:
    out: List[str] = []
    i, n = 0, len(src)
    while i < n:
        c = src[i]
        nxt = src[i + 1] if i + 1 < n else ""
        if c == "/" and nxt == "/":
            i += 2
            while i < n and src[i] != "\n":
                i += 1
        elif c == "/" and nxt == "*":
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


def _eval_pp_expr(expr: str, macros: Dict[str, int]) -> bool:
    e = expr.strip()
    e = re.sub(r"//.*", "", e)
    e = re.sub(r"/\*.*?\*/", "", e).strip()
    e = re.sub(
        r"\bdefined\s*\(\s*([A-Za-z_]\w*)\s*\)",
        lambda m: "1" if m.group(1) in macros else "0",
        e,
    )
    e = re.sub(
        r"\bdefined\s+([A-Za-z_]\w*)",
        lambda m: "1" if m.group(1) in macros else "0",
        e,
    )
    e = re.sub(
        r"\b([A-Za-z_]\w*)\b",
        lambda m: str(macros.get(m.group(1), 0)),
        e,
    )
    e = e.replace("&&", " and ").replace("||", " or ")
    e = re.sub(r"!(?!=)", " not ", e)
    e = re.sub(r"\b(\d+)[uUlL]+\b", r"\1", e)
    try:
        return bool(eval(e, {"__builtins__": {}}, {}))
    except Exception:
        return False


def preprocess_source(src: str, macros: Dict[str, int]) -> Tuple[str, List[str]]:
    errors: List[str] = []
    lines = src.splitlines(keepends=True)
    # stack entries: (parent_active, branch_taken, current_active)
    stack: List[Tuple[bool, bool, bool]] = []
    out: List[str] = []
    i = 0
    while i < len(lines):
        line = lines[i]
        # Join backslash-continued preprocessor lines
        m_dir = re.match(r"^\s*#\s*(if|ifdef|ifndef|elif|else|endif)\b(.*)$", line)
        if m_dir:
            joined = line
            while joined.rstrip("\r\n").endswith("\\") and i + 1 < len(lines):
                joined = joined.rstrip("\r\n")[:-1] + " " + lines[i + 1]
                i += 1
            m_dir = re.match(r"^\s*#\s*(if|ifdef|ifndef|elif|else|endif)\b(.*)$", joined, re.S)
            kind = m_dir.group(1)
            arg = m_dir.group(2).strip()
            parent_active = stack[-1][2] if stack else True
            if kind == "if":
                cond = _eval_pp_expr(arg, macros) if parent_active else False
                stack.append((parent_active, cond, parent_active and cond))
            elif kind == "ifdef":
                tok = arg.split()[0] if arg.split() else ""
                cond = (tok in macros) if parent_active else False
                stack.append((parent_active, cond, parent_active and cond))
            elif kind == "ifndef":
                tok = arg.split()[0] if arg.split() else ""
                cond = (tok not in macros) if parent_active else False
                stack.append((parent_active, cond, parent_active and cond))
            elif kind == "elif":
                if not stack:
                    errors.append(f"unmatched #elif at line {i + 1}")
                else:
                    p_act, taken, _ = stack.pop()
                    cond = (not taken and _eval_pp_expr(arg, macros)) if p_act else False
                    stack.append((p_act, taken or cond, p_act and cond))
            elif kind == "else":
                if not stack:
                    errors.append(f"unmatched #else at line {i + 1}")
                else:
                    p_act, taken, _ = stack.pop()
                    act = p_act and (not taken)
                    stack.append((p_act, True, act))
            elif kind == "endif":
                if not stack:
                    errors.append(f"unmatched #endif at line {i + 1}")
                else:
                    stack.pop()
            out.append("\n")
        else:
            if not stack or stack[-1][2]:
                out.append(line)
            else:
                out.append("\n")
        i += 1
    if stack:
        errors.append(f"unclosed #if block(s): depth={len(stack)}")
    return "".join(out), errors


def extract_function_def(src: str, name: str) -> Optional[str]:
    clean = strip_comments_preserve_newlines(src)
    # Match function definitions (skipping calls and forward declarations)
    pat = re.compile(rf"\b{re.escape(name)}\s*\(")
    for m in pat.finditer(clean):
        # Verify preceding token looks like a return type / qualifier, not '.' '->' '=' 'return' '('
        prefix = clean[max(0, m.start() - 120):m.start()]
        prev_nonws = prefix.rstrip()
        if not prev_nonws:
            continue
        if prev_nonws[-1] in (".", ">", "=", "(", ",", "!", "&", "|", "+", "-", "*", "/", "?", ":"):
            continue
        if re.search(r"\b(?:return|if|while|for|else|case)\s*$", prev_nonws):
            continue
        # Scan matching ')'
        pos = m.end() - 1
        depth = 0
        while pos < len(clean):
            if clean[pos] == "(":
                depth += 1
            elif clean[pos] == ")":
                depth -= 1
                if depth == 0:
                    pos += 1
                    break
            pos += 1
        # Skip trailing qualifiers (noexcept, const, __restrict__, attributes) up to '{' or ';'
        tail = clean[pos:pos + 160]
        m_brace = re.match(r"[\s\w\(\):,]*\{", tail)
        if not m_brace:
            continue
        brace_open = pos + m_brace.end() - 1
        # Walk back to start of declaration line (including template / __global__ / static inline)
        line_start = clean.rfind("\n", 0, m.start()) + 1
        # Include preceding attribute/template line(s)
        cand_start = line_start
        for _ in range(3):
            prev_nl = clean.rfind("\n", 0, max(0, cand_start - 1))
            prev_line = clean[prev_nl + 1:cand_start].strip()
            if re.match(r"^(?:template\s*<|__global__|__device__|static\s+inline|inline)", prev_line):
                cand_start = prev_nl + 1
            else:
                break
        # Find matching '}'
        bdepth = 0
        end = brace_open
        while end < len(clean):
            ch = clean[end]
            if ch == "{":
                bdepth += 1
            elif ch == "}":
                bdepth -= 1
                if bdepth == 0:
                    return clean[cand_start:end + 1]
            end += 1
    return None


def extract_function_body(src: str, name: str) -> Optional[str]:
    fn = extract_function_def(src, name)
    if fn is None:
        return None
    idx = fn.find("{")
    return fn[idx:] if idx >= 0 else None


def find_balanced_block(text: str, open_pos: int, open_ch: str = "{", close_ch: str = "}") -> int:
    depth = 0
    for i in range(open_pos, len(text)):
        if text[i] == open_ch:
            depth += 1
        elif text[i] == close_ch:
            depth -= 1
            if depth == 0:
                return i
    return -1


# ============================================================================
# R1 / R2 / R3 Contract Auditors (reused by real tests AND mutant matrix!)
# ============================================================================

def audit_r1_wait_flag_backoff(src: str) -> List[Finding]:
    findings: List[Finding] = []
    modes_out: Dict[str, str] = {}
    for mname, macros in MODES.items():
        pp, errs = preprocess_source(src, macros)
        if errs:
            findings.append(Finding("R1_PP_UNBALANCED", f"{mname}: {errs}"))
        modes_out[mname] = pp

    # Check HIP_DEVICE sym_tp2_wait_flag_backoff
    hip_dev = modes_out["HIP_DEVICE"]
    wait_body = extract_function_body(hip_dev, "sym_tp2_wait_flag_backoff")
    if wait_body is None:
        findings.append(Finding("R1_HIP_WAIT_MISSING", "sym_tp2_wait_flag_backoff missing under HIP_DEVICE"))
        return findings

    # Locate spin while(...) { ... }
    m_while = re.search(r"\bwhile\s*\(", wait_body)
    if not m_while:
        findings.append(Finding("R1_SPIN_WHILE_MISSING", "sym_tp2_wait_flag_backoff missing spin while loop"))
        return findings

    cond_end = find_balanced_block(wait_body, m_while.end() - 1, "(", ")")
    if cond_end < 0:
        findings.append(Finding("R1_SPIN_COND_PARSE", "unterminated while condition"))
        return findings
    spin_cond = wait_body[m_while.end():cond_end]

    brace_pos = wait_body.find("{", cond_end)
    if brace_pos < 0:
        findings.append(Finding("R1_SPIN_BODY_PARSE", "missing while loop body"))
        return findings
    body_end = find_balanced_block(wait_body, brace_pos, "{", "}")
    if body_end < 0:
        findings.append(Finding("R1_SPIN_BODY_UNCLOSED", "unterminated while body"))
        return findings

    spin_body = wait_body[brace_pos:body_end + 1]
    spin_region = spin_cond + "\n" + spin_body
    post_loop = wait_body[body_end + 1:]

    # Determine helpers using RELAXED vs ACQUIRE
    rel_helpers = set()
    acq_helpers = set()
    for hm in re.finditer(r"\b(sym_tp2_\w+)\s*\(", hip_dev):
        hname = hm.group(1)
        if hname == "sym_tp2_wait_flag_backoff":
            continue
        hb = extract_function_body(hip_dev, hname)
        if not hb:
            continue
        if re.search(r"__hip_atomic_load\s*\([^;]*__ATOMIC_RELAXED[^;]*__HIP_MEMORY_SCOPE_SYSTEM", hb, re.S):
            rel_helpers.add(hname)
        if re.search(r"__hip_atomic_load\s*\([^;]*__ATOMIC_ACQUIRE[^;]*__HIP_MEMORY_SCOPE_SYSTEM", hb, re.S):
            acq_helpers.add(hname)

    # 1a. Spin loop MUST use relaxed system-scope load (directly or via relaxed helper)
    has_relaxed_in_spin = bool(
        re.search(r"__hip_atomic_load\s*\([^;]*__ATOMIC_RELAXED[^;]*__HIP_MEMORY_SCOPE_SYSTEM", spin_region, re.S)
        or any(re.search(rf"\b{re.escape(h)}\s*\(", spin_region) for h in rel_helpers)
    )
    if not has_relaxed_in_spin:
        findings.append(
            Finding(
                "R1_SPIN_NOT_RELAXED",
                "HIP sym_tp2_wait_flag_backoff spin loop must poll flag with __ATOMIC_RELAXED + __HIP_MEMORY_SCOPE_SYSTEM",
            )
        )

    # 1b. Spin loop MUST NOT use __ATOMIC_ACQUIRE or acquire helper (causes gl0/gl1_inv every iter!)
    has_acquire_in_spin = bool(
        "__ATOMIC_ACQUIRE" in spin_region
        or any(re.search(rf"\b{re.escape(h)}\s*\(", spin_region) for h in acq_helpers)
    )
    if has_acquire_in_spin:
        findings.append(
            Finding(
                "R1_SPIN_CONTAINS_ACQUIRE",
                "HIP sym_tp2_wait_flag_backoff spin loop still uses __ATOMIC_ACQUIRE / sym_tp2_load_flag_acq inside loop (triggers per-iter gl0/gl1_inv)",
            )
        )

    # 1c. Bare volatile dereference inside spin forbidden on RDNA2
    if re.search(r"\*\s*flag_ptr\b", spin_region):
        findings.append(
            Finding("R1_SPIN_BARE_VOLATILE", "HIP spin loop must not use bare *flag_ptr")
        )

    # 1d. Timeout fuse MUST be throttled (stride >= 8) inside spin body, preserving wall_clock64 + break
    if "wall_clock64" not in spin_body or "break" not in spin_body or "kSymTp2HipSpinLimitTicks" not in spin_body:
        findings.append(
            Finding(
                "R1_SPIN_TIMEOUT_MISSING",
                "HIP spin loop must keep bounded wall_clock64() + kSymTp2HipSpinLimitTicks + break timeout fuse",
            )
        )
    else:
        # Check throttling guard before wall_clock64() inside spin_body:
        # accept bitmask `(x & 15u) == 0`, `(x & 7u) == 0`, `(x & 0xFu) == 0`, `(x & 31) == 0`,
        # modulo `(x % 16) == 0`, or counter reset `>= 8` / `== 16`.
        m_wc = re.search(r"\bwall_clock64\s*\(\s*\)", spin_body)
        before_wc = spin_body[:m_wc.start()] if m_wc else ""
        throttled = False
        for m_mask in re.finditer(r"&\s*(0x[0-9a-fA-F]+|\d+)[uUlL]*", before_wc):
            val = int(m_mask.group(1), 0)
            if val >= 7 and ((val + 1) & val) == 0:
                throttled = True
                break
        if not throttled:
            for m_mod in re.finditer(r"%\s*(\d+)[uUlL]*", before_wc):
                if int(m_mod.group(1)) >= 8:
                    throttled = True
                    break
        if not throttled:
            for m_cmp in re.finditer(r"(?:>=|==)\s*(\d+)[uUlL]*", before_wc):
                if int(m_cmp.group(1)) >= 8:
                    throttled = True
                    break
        if not throttled:
            findings.append(
                Finding(
                    "R1_SPIN_WALLCLOCK_UNTHROTTLED",
                    "HIP spin loop calls wall_clock64() every iteration instead of throttling (stride >= 8, e.g. every 16 iters)",
                )
            )

    # 1e. Post-loop MUST execute explicit acquire load (system scope) AND __threadfence_system()
    has_post_acq = bool(
        re.search(r"__hip_atomic_load\s*\([^;]*__ATOMIC_ACQUIRE[^;]*__HIP_MEMORY_SCOPE_SYSTEM", post_loop, re.S)
        or any(re.search(rf"\b{re.escape(h)}\s*\(", post_loop) for h in acq_helpers)
    )
    if not has_post_acq:
        findings.append(
            Finding(
                "R1_POST_LOOP_ACQUIRE_MISSING",
                "HIP sym_tp2_wait_flag_backoff must execute 1x system-scope __ATOMIC_ACQUIRE load AFTER spin loop exit",
            )
        )
    if "__threadfence_system" not in post_loop:
        findings.append(
            Finding(
                "R1_POST_LOOP_FENCE_MISSING",
                "HIP sym_tp2_wait_flag_backoff must execute post-wait __threadfence_system() AFTER spin loop exit",
            )
        )

    # 1f. MUSA_DEVICE zero-regression isolation
    musa_wait = extract_function_body(modes_out["MUSA_DEVICE"], "sym_tp2_wait_flag_backoff")
    if musa_wait is None:
        findings.append(Finding("R1_MUSA_WAIT_MISSING", "sym_tp2_wait_flag_backoff missing under MUSA_DEVICE"))
    else:
        if "__hip_atomic_load" in musa_wait or "__builtin_amdgcn_s_sleep" in musa_wait or "wall_clock64" in musa_wait:
            findings.append(Finding("R1_MUSA_HIP_LEAK", "HIP intrinsics leaked into MUSA_DEVICE sym_tp2_wait_flag_backoff"))
        if "clock64" not in musa_wait or "__threadfence_system" not in musa_wait:
            findings.append(Finding("R1_MUSA_WAIT_REGRESSION", "MUSA_DEVICE sym_tp2_wait_flag_backoff lost clock64/__threadfence_system"))

    return findings


def audit_r2_ld_vol_u4_global(src: str) -> List[Finding]:
    findings: List[Finding] = []
    hip_dev, errs_h = preprocess_source(src, MODES["HIP_DEVICE"])
    musa_dev, errs_m = preprocess_source(src, MODES["MUSA_DEVICE"])
    if errs_h or errs_m:
        findings.append(Finding("R2_PP_ERR", f"hip={errs_h}, musa={errs_m}"))

    ld_fn = extract_function_def(hip_dev, "sym_tp2_ld_vol_u4")
    ld_body = extract_function_body(hip_dev, "sym_tp2_ld_vol_u4")
    if ld_fn is None or ld_body is None:
        findings.append(Finding("R2_LD_VOL_U4_MISSING", "sym_tp2_ld_vol_u4 missing under HIP_DEVICE"))
        return findings

    if "volatile" not in ld_body:
        findings.append(Finding("R2_LD_VOL_U4_NO_VOLATILE", "sym_tp2_ld_vol_u4 missing volatile qualifier"))
    if re.search(r"volatile\s+(?:uint32_t|unsigned\s+int|uint)\s*\*", ld_body):
        findings.append(Finding("R2_LD_VOL_U4_SCALAR_FALLBACK", "sym_tp2_ld_vol_u4 regressed to 4x32-bit scalar load"))
    if re.search(r"return\s*\*\s*ptr\s*;", ld_body):
        findings.append(Finding("R2_LD_VOL_U4_PLAIN_DEREF", "sym_tp2_ld_vol_u4 must not emit plain `return *ptr;`"))

    # Keep compatibility with rocm_wave_r6 (`*reinterpret_cast<const volatile <vec128_ident>*>(ptr)`)
    m_cast = re.search(
        r"\*\s*reinterpret_cast\s*<\s*const\s+volatile\s+([A-Za-z_]\w*)\s*\*\s*>\s*\(\s*ptr\s*\)",
        ld_body,
    )
    has_as1_inline = bool(
        re.search(r"address_space\s*\(\s*1\s*\)", ld_fn)
        or "HERD_AS_GLOBAL" in ld_fn
        or "HERD_GLOBAL_PTR" in ld_fn
    )
    has_as1_typedef = False
    if m_cast:
        vec_type = m_cast.group(1)
        # Check typedef/using for vec_type carries address_space(1)
        if re.search(
            rf"(?:typedef|using)\b[^\n;]*address_space\s*\(\s*1\s*\)[^\n;]*\b{re.escape(vec_type)}\b"
            rf"|(?:typedef|using)\b[^\n;]*\b{re.escape(vec_type)}\b[^\n;]*address_space\s*\(\s*1\s*\)",
            hip_dev,
        ):
            has_as1_typedef = True
    if not m_cast and not has_as1_inline:
        findings.append(
            Finding(
                "R2_LD_VOL_U4_NO_VEC128_CAST",
                "sym_tp2_ld_vol_u4 must perform 128-bit const volatile vector dereference",
            )
        )
    if not (has_as1_inline or has_as1_typedef):
        findings.append(
            Finding(
                "R2_LD_VOL_U4_NOT_GLOBAL_AS1",
                "sym_tp2_ld_vol_u4 lacks AMDGPU global address space (`address_space(1)` / `HERD_AS_GLOBAL`), causing flat_load_dwordx4",
            )
        )

    if extract_function_body(musa_dev, "sym_tp2_ld_vol_u4") is not None:
        findings.append(Finding("R2_MUSA_LEAK", "sym_tp2_ld_vol_u4 leaked into MUSA_DEVICE"))
    return findings


def _check_perrow_or_rg_kernel_body(kname: str, body: str, is_combine: bool) -> List[Finding]:
    findings: List[Finding] = []
    # Causal order: push -> __threadfence_system -> __syncthreads -> store_flag_rel -> wait_flag_backoff -> __syncthreads -> ld_vol_u4
    fences = [m.start() for m in re.finditer(r"__threadfence_system\s*\(\s*\)", body)]
    if len(fences) == 0:
        findings.append(Finding("R3_FENCE_MISSING", f"{kname}: missing push-side __threadfence_system()"))
    elif len(fences) > 2:
        findings.append(
            Finding(
                "R3_REDUNDANT_FENCES",
                f"{kname}: has {len(fences)} __threadfence_system() calls (must be <= 2 after removing 3 redundant fences around tid==0)",
            )
        )

    m_push_pack = re.search(r"sym_tp2_pack_f4x2_to_h8\s*\(", body)
    m_store = re.search(r"sym_tp2_store_flag_rel\s*\(", body)
    m_wait = re.search(r"sym_tp2_wait_flag_backoff\s*\(", body)
    m_ld = re.search(r"sym_tp2_ld_vol_u4\s*\(", body)

    if not m_push_pack:
        findings.append(Finding("R3_PACK_MISSING", f"{kname}: missing sym_tp2_pack_f4x2_to_h8"))
    if not m_store:
        findings.append(Finding("R3_STORE_FLAG_MISSING", f"{kname}: missing sym_tp2_store_flag_rel"))
    if not m_wait:
        findings.append(Finding("R3_WAIT_FLAG_MISSING", f"{kname}: missing sym_tp2_wait_flag_backoff"))
    if not m_ld:
        findings.append(Finding("R3_LD_VOL_U4_MISSING", f"{kname}: missing sym_tp2_ld_vol_u4"))

    if m_push_pack and m_store and m_wait and m_ld:
        if not (m_push_pack.start() < m_store.start() < m_wait.start() < m_ld.start()):
            findings.append(Finding("R3_CAUSAL_ORDER_BROKEN", f"{kname}: broken push -> store -> wait -> pull order"))
        # Must have __threadfence_system() AND __syncthreads() between push and store_flag_rel
        between_push_store = body[m_push_pack.start():m_store.start()]
        if "__threadfence_system" not in between_push_store:
            findings.append(Finding("R3_NO_PUSH_FENCE", f"{kname}: missing __threadfence_system() between push and store_flag_rel"))
        if "__syncthreads" not in between_push_store:
            findings.append(Finding("R3_NO_PUSH_BARRIER", f"{kname}: missing __syncthreads() between push and store_flag_rel"))
        # Must have __syncthreads() between wait_flag_backoff and sym_tp2_ld_vol_u4
        between_wait_pull = body[m_wait.start():m_ld.start()]
        if "__syncthreads" not in between_wait_pull:
            findings.append(Finding("R3_NO_POST_WAIT_BARRIER", f"{kname}: missing convergent __syncthreads() between wait_flag_backoff and sym_tp2_ld_vol_u4"))

    # Combine kernel must guard eid >= 0 (0*NaN immunity)
    if is_combine and not re.search(r"\beid\s*>=\s*0\b", body):
        findings.append(Finding("R3_COMB_NO_EID_GUARD", f"{kname}: missing `eid >= 0` guard (0*NaN poison risk)"))

    # Flag stride must use kSymTp2PerRowFlagStride (64B cacheline)
    if "kSymTp2PerRowFlagStride" not in body:
        findings.append(Finding("R3_FLAG_STRIDE_MISSING", f"{kname}: missing kSymTp2PerRowFlagStride 64B cacheline stride"))

    # Must NOT advance *local_seq before atomicAdd or based on blockIdx.x == 0
    if re.search(r"blockIdx\.x\s*==\s*0[^}]*\*local_seq\s*=", body, re.S):
        findings.append(Finding("R3_EARLY_CTA0_SEQ", f"{kname}: forbidden blockIdx.x == 0 *local_seq advance"))
    if "atomicAdd" not in body or "*local_done_cnt = 0u" not in re.sub(r"\s+", " ", body):
        findings.append(Finding("R3_LAST_CTA_RESET_MISSING", f"{kname}: missing Last-CTA atomicAdd + *local_done_cnt = 0u reset"))

    return findings


def audit_r3_perrow_lean_and_rowgroup(src: str) -> List[Finding]:
    findings: List[Finding] = []
    hip_dev, errs_d = preprocess_source(src, MODES["HIP_DEVICE"])
    hip_host, errs_h = preprocess_source(src, MODES["HIP_CXX_HOST"])
    if errs_d or errs_h:
        findings.append(Finding("R3_PP_ERR", f"dev={errs_d}, host={errs_h}"))

    for kname, is_comb in ((K_AR_PERROW, False), (K_COMB_PERROW, True)):
        body = extract_function_body(hip_dev, kname)
        if body is None:
            findings.append(Finding("R3_KERNEL_MISSING", f"{kname} missing under HIP_DEVICE"))
        else:
            findings.extend(_check_perrow_or_rg_kernel_body(kname, body, is_comb))

    # Env toggle HERD_ROCM_SYM_TP2_AR_ROWGROUP
    if ENV_ROWGROUP not in hip_host:
        findings.append(Finding("R3_ENV_ROWGROUP_MISSING", f"{ENV_ROWGROUP} not referenced under HIP_CXX_HOST"))
    else:
        # Check fail-closed abort path near ENV_ROWGROUP or its parser
        m_env = re.search(re.escape(ENV_ROWGROUP), hip_host)
        win = hip_host[max(0, m_env.start() - 1600):min(len(hip_host), m_env.end() + 600)]
        if "abort" not in win or "FATAL" not in win:
            findings.append(Finding("R3_ENV_ROWGROUP_NOT_FAILCLOSED", f"{ENV_ROWGROUP} parser missing FATAL stderr + std::abort()"))

    # Check both host dispatchers wire row_group and compute n_ctas properly
    for hfn in ("sym_tp2_allreduce_f32_inplace", "sym_tp2_moe_combine_allreduce_gr_write"):
        hbody = extract_function_body(hip_host, hfn)
        if hbody is None:
            findings.append(Finding("R3_HOST_DISPATCH_MISSING", f"{hfn} missing under HIP_CXX_HOST"))
            continue
        if not re.search(r"row_?group|ar_rowgroup|rowgroup", hbody, re.I):
            findings.append(Finding("R3_HOST_ROWGROUP_UNWIRED", f"{hfn}: does not wire {ENV_ROWGROUP} row-group dispatch"))

    # Inspect any multi-row group kernel (either parameterized perrow kernel OR dedicated rowgroup kernel)
    rg_kernels: List[Tuple[str, str, bool]] = []
    for kname, is_comb in ((K_AR_PERROW, False), (K_COMB_PERROW, True)):
        kdef = extract_function_def(hip_dev, kname)
        if kdef and re.search(r"\brow_?group\b|\bROW_GROUP\b|\brg\b", kdef):
            rg_kernels.append((kname, kdef, is_comb))
    for m_rg in re.finditer(r"\b(sym_tp2_(?:allreduce|moe_combine)\w*(?:rowgroup|row_group|grp|rg)\w*_kernel)\s*\(", hip_dev):
        kn = m_rg.group(1)
        kdef = extract_function_def(hip_dev, kn)
        if kdef:
            rg_kernels.append((kn, kdef, "moe_combine" in kn))

    if not rg_kernels:
        findings.append(
            Finding(
                "R3_ROWGROUP_KERNEL_MISSING",
                "Neither parameterized row_group in perrow kernels nor dedicated rowgroup AR/Combine kernels found",
            )
        )
    else:
        # Must cover both AllReduce and MoE Combine
        has_ar_rg = any(not ic for _, _, ic in rg_kernels)
        has_comb_rg = any(ic for _, _, ic in rg_kernels)
        if not has_ar_rg:
            findings.append(Finding("R3_ROWGROUP_AR_MISSING", "Missing row-group support for AllReduce kernel"))
        if not has_comb_rg:
            findings.append(Finding("R3_ROWGROUP_COMB_MISSING", "Missing row-group support for MoE Combine+AR+GR kernel"))
        for kn, kdef, is_comb in rg_kernels:
            kb = kdef[kdef.find("{"):]
            if kn not in (K_AR_PERROW, K_COMB_PERROW):
                findings.extend(_check_perrow_or_rg_kernel_body(kn, kb, is_comb))
            # CRITICAL BUG TRAP: When row_group > 1, n_ctas = gridDim.x != rows!
            # Last-CTA check MUST compare against gridDim.x - 1 or n_ctas - 1 (NOT rows - 1!).
            m_atom = re.search(r"atomicAdd\s*\(\s*local_done_cnt\s*,\s*1u?\s*\)\s*==\s*([^)\n;]+)", kb)
            if not m_atom:
                findings.append(Finding("R3_RG_ATOMIC_MISSING", f"{kn}: missing atomicAdd(local_done_cnt, 1u) == ..."))
            else:
                rhs = m_atom.group(1)
                if re.search(r"\brows\s*-\s*1\b", rhs) and not re.search(r"gridDim\.x|n_ctas|num_ctas|n_grp|groups|rg|row_group", rhs):
                    findings.append(
                        Finding(
                            "R3_RG_LAST_CTA_USES_ROWS_NOT_NCTAS",
                            f"{kn}: Last-CTA check compares atomicAdd against `rows - 1` (`{rhs.strip()}`) instead of `n_ctas - 1` / `gridDim.x - 1` -> DEADLOCK on Graph Replay when row_group > 1!",
                        )
                    )
            # Must guard row < rows inside multi-row loop so partial tail groups (e.g. rows=13, rg=4) never OOB!
            if not re.search(r"<=?\s*rows|min\s*\([^)]*rows|rows\s*-\s*row|row_end", kb):
                findings.append(Finding("R3_RG_TAIL_GUARD_MISSING", f"{kn}: missing row < rows tail boundary guard"))

    return findings


# ============================================================================
# Live g++ Fail-Closed Env Subprocess Probe
# ============================================================================

def extract_rowgroup_env_parser_snippet(src: str) -> Optional[Tuple[str, str]]:
    """Extract the parser function and caller function name for HERD_ROCM_SYM_TP2_AR_ROWGROUP."""
    hip_host, _ = preprocess_source(src, MODES["HIP_CXX_HOST"])
    # Find function containing getenv("HERD_ROCM_SYM_TP2_AR_ROWGROUP")
    m_env = re.search(rf'std::getenv\s*\(\s*"{ENV_ROWGROUP}"\s*\)', hip_host)
    if not m_env:
        return None
    # Locate enclosing function name
    before = hip_host[:m_env.start()]
    # Find the function header before the last '{' at function scope
    fn_matches = list(re.finditer(r"\bstatic\s+inline\s+int\s+(sym_tp2_\w+)\s*\(", before))
    if not fn_matches:
        return None
    caller_name = fn_matches[-1].group(1)
    caller_def = extract_function_def(hip_host, caller_name)
    if not caller_def:
        return None
    # Check if it delegates to a parse_* helper
    m_helper = re.search(r"\b(sym_tp2_parse_\w+)\s*\(", caller_def)
    snippet = ""
    if m_helper:
        helper_def = extract_function_def(hip_host, m_helper.group(1))
        if helper_def:
            snippet += helper_def + "\n"
    snippet += caller_def + "\n"
    return snippet, caller_name


def run_live_rowgroup_env_probe(src: str) -> Tuple[List[Tuple[Optional[str], str]], List[str]]:
    """Compile and execute the real HERD_ROCM_SYM_TP2_AR_ROWGROUP parser across 13 coordinates."""
    extracted = extract_rowgroup_env_parser_snippet(src)
    if extracted is None:
        return [], [f"Could not extract {ENV_ROWGROUP} parser from musa_sym_tp2.hip"]
    snippet, caller_name = extracted
    gxx = shutil.which("g++")
    if not gxx:
        return [], ["g++ not found in PATH"]

    # Algorithm G coordinate table for HERD_ROCM_SYM_TP2_AR_ROWGROUP
    cases: List[Tuple[Optional[str], Optional[int]]] = [
        (None, 1),
        ("", 1),
        ("1", 1),
        ("2", 2),
        ("4", 4),
        ("0", None),
        ("3", None),
        ("-1", None),
        ("5", None),
        ("8", None),
        ("01", None),
        ("1 ", None),
        ("abc", None),
    ]

    cpp = f"""
#include <cstdio>
#include <cstdlib>
#include <cstring>

{snippet}

int main() {{
    int v = {caller_name}();
    std::printf("VAL=%d\\n", v);
    return 0;
}}
"""
    results: List[Tuple[Optional[str], str]] = []
    errors: List[str] = []
    with tempfile.TemporaryDirectory(prefix="r13a_env_probe_") as td:
        src_p = Path(td) / "probe.cpp"
        bin_p = Path(td) / "probe"
        src_p.write_text(cpp)
        cproc = subprocess.run(
            [gxx, "-std=c++20", "-O2", "-Wall", "-Wextra", str(src_p), "-o", str(bin_p)],
            capture_output=True,
            text=True,
            timeout=30,
        )
        if cproc.returncode != 0:
            return [], [f"g++ compile failed:\n{cproc.stderr}"]

        for env_val, expected in cases:
            env = dict(os.environ)
            if env_val is None:
                env.pop(ENV_ROWGROUP, None)
            else:
                env[ENV_ROWGROUP] = env_val
            p = subprocess.run([str(bin_p)], env=env, capture_output=True, text=True, timeout=10)
            if expected is not None:
                obs = f"rc={p.returncode},out={p.stdout.strip()}"
                results.append((env_val, obs))
                if p.returncode != 0 or p.stdout.strip() != f"VAL={expected}":
                    errors.append(
                        f"env={env_val!r}: expected VAL={expected} rc=0, got rc={p.returncode} out={p.stdout!r} err={p.stderr!r}"
                    )
            else:
                aborted = (p.returncode == -signal.SIGABRT) or (p.returncode == 128 + signal.SIGABRT)
                obs = f"rc={p.returncode},aborted={aborted}"
                results.append((env_val, obs))
                if not aborted:
                    errors.append(
                        f"env={env_val!r}: expected SIGABRT, got rc={p.returncode} out={p.stdout!r} err={p.stderr!r}"
                    )
                if not p.stderr.strip():
                    errors.append(f"env={env_val!r}: aborted without stderr diagnostic")
    return results, errors


# ============================================================================
# Live C++20 Dual-Rank Multi-Threaded Kernel Harness (ASan + UBSan)
# ============================================================================

def _sanitize_kernel_for_host_cpp(kdef: str) -> str:
    """Adapt real HIP __global__ kernel source to execute on host C++20 256T thread pool."""
    code = kdef
    code = re.sub(r"__global__\s+void\s+__launch_bounds__\s*\([^)]*\)", "static void", code)
    code = re.sub(r"__global__\s+void", "static void", code)
    code = code.replace("__restrict__", "")
    # Replace blockIdx.x / gridDim.x / threadIdx.x with thread-local sim vars
    code = re.sub(r"\bblockIdx\.x\b", "g_tls_blockIdx_x", code)
    code = re.sub(r"\bgridDim\.x\b", "g_tls_gridDim_x", code)
    code = re.sub(r"\bthreadIdx\.x\b", "g_tls_threadIdx_x", code)
    return code


def build_and_run_live_dual_rank_cpp20(
    src: str,
    mutate_fn: Optional[Callable[[str], str]] = None,
) -> Tuple[bool, str]:
    """
    Extract real AR & MoE Combine perrow / rowgroup kernels from `musa_sym_tp2.hip`,
    compile with `g++ -std=c++20 -O2 -pthread -fsanitize=address,undefined`, and run
    a full dual-rank concurrent Algorithm G CCT matrix (including OOO CTA scheduling,
    4x Graph Replay, 0*NaN poison, FP16 clamp, aligned/unaligned tap_out, and canaries).
    """
    gxx = shutil.which("g++")
    if not gxx:
        return False, "g++ not found"

    hip_dev, errs = preprocess_source(src, MODES["HIP_DEVICE"])
    if errs:
        return False, f"HIP_DEVICE preprocess errors: {errs}"

    ar_kdef = extract_function_def(hip_dev, K_AR_PERROW)
    comb_kdef = extract_function_def(hip_dev, K_COMB_PERROW)
    if not ar_kdef or not comb_kdef:
        return False, "Could not extract perrow kernels from HIP_DEVICE source"

    # Detect dedicated rowgroup kernels if separate from perrow kernels
    ar_rg_name = K_AR_PERROW
    comb_rg_name = K_COMB_PERROW
    extra_defs: List[str] = []
    ar_has_rg_param = bool(re.search(r"\brow_?group\b|\brg\b", ar_kdef[:ar_kdef.find("{")]))
    comb_has_rg_param = bool(re.search(r"\brow_?group\b|\brg\b", comb_kdef[:comb_kdef.find("{")]))

    if not ar_has_rg_param:
        m = re.search(r"\b(sym_tp2_allreduce\w*(?:rowgroup|row_group|grp|rg)\w*_kernel)\s*\(", hip_dev)
        if m:
            kd = extract_function_def(hip_dev, m.group(1))
            if kd:
                ar_rg_name = m.group(1)
                extra_defs.append(kd)
    if not comb_has_rg_param:
        m = re.search(r"\b(sym_tp2_moe_combine\w*(?:rowgroup|row_group|grp|rg)\w*_kernel)\s*\(", hip_dev)
        if m:
            kd = extract_function_def(hip_dev, m.group(1))
            if kd:
                comb_rg_name = m.group(1)
                extra_defs.append(kd)

    has_real_rg_support = (
        (ar_has_rg_param or ar_rg_name != K_AR_PERROW)
        and (comb_has_rg_param or comb_rg_name != K_COMB_PERROW)
    )
    if not has_real_rg_support and mutate_fn is None:
        return False, (
            "R4_LIVE_NO_ROWGROUP_KERNEL: neither row_group parameter on perrow kernels "
            "nor dedicated rowgroup kernels exist yet in musa_sym_tp2.hip"
        )

    ar_code = _sanitize_kernel_for_host_cpp(ar_kdef)
    comb_code = _sanitize_kernel_for_host_cpp(comb_kdef)
    extra_codes = [_sanitize_kernel_for_host_cpp(d) for d in extra_defs]

    # Inspect trailing parameter list of ar_rg / comb_rg to invoke with exact arity
    ar_rg_src = extra_codes[0] if (ar_rg_name != K_AR_PERROW and extra_codes) else ar_code
    comb_rg_src = (
        extra_codes[-1]
        if (comb_rg_name != K_COMB_PERROW and extra_codes)
        else comb_code
    )

    def _count_params(fn_src: str) -> int:
        p0 = fn_src.find("(")
        p1 = find_balanced_block(fn_src, p0, "(", ")")
        inner = fn_src[p0 + 1:p1].strip()
        return 0 if not inner else inner.count(",") + 1

    ar_rg_argc = _count_params(ar_rg_src)
    comb_rg_argc = _count_params(comb_rg_src)
    # Standard perrow AR has 13 args; with row_group it has 14 args.
    # Standard perrow Combine has 23 args; with row_group it has 24 args.
    if ar_rg_argc == 14:
        ar_call_expr = f"{ar_rg_name}(buf, peer_inbox0, peer_inbox1, local_inbox0, local_inbox1, peer_flag0, peer_flag1, local_flag0, local_flag1, local_seq, local_done_cnt, n_vec8, rows, rg);"
    elif ar_rg_argc == 13:
        ar_call_expr = f"{ar_rg_name}(buf, peer_inbox0, peer_inbox1, local_inbox0, local_inbox1, peer_flag0, peer_flag1, local_flag0, local_flag1, local_seq, local_done_cnt, n_vec8, rows);"
    else:
        return False, f"Unexpected parameter count {ar_rg_argc} for {ar_rg_name}"

    if comb_rg_argc == 24:
        comb_call_expr = (
            f"{comb_rg_name}(r_io, fo_partial, sg, d_buf, wts, ids, inject, tap_out, tap_stride, "
            f"peer_inbox0, peer_inbox1, local_inbox0, local_inbox1, peer_flag0, peer_flag1, "
            f"local_flag0, local_flag1, local_seq, local_done_cnt, n_embd, n_used, hc, rows, rg);"
        )
    elif comb_rg_argc == 23:
        comb_call_expr = (
            f"{comb_rg_name}(r_io, fo_partial, sg, d_buf, wts, ids, inject, tap_out, tap_stride, "
            f"peer_inbox0, peer_inbox1, local_inbox0, local_inbox1, peer_flag0, peer_flag1, "
            f"local_flag0, local_flag1, local_seq, local_done_cnt, n_embd, n_used, hc, rows);"
        )
    else:
        return False, f"Unexpected parameter count {comb_rg_argc} for {comb_rg_name}"

    combined_kernels = ar_code + "\n" + comb_code + "\n" + "\n".join(extra_codes)
    if mutate_fn is not None:
        combined_kernels = mutate_fn(combined_kernels)

    harness = f"""
#include <algorithm>
#include <atomic>
#include <barrier>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <thread>
#include <vector>

struct alignas(16) float4 {{ float x, y, z, w; }};
struct alignas(16) uint4 {{ uint32_t x, y, z, w; }};
static inline float4 make_float4(float x, float y, float z, float w) {{ return {{x, y, z, w}}; }}
static inline uint4 make_uint4(uint32_t x, uint32_t y, uint32_t z, uint32_t w) {{ return {{x, y, z, w}}; }}
#ifdef __expf
#undef __expf
#endif
#define __expf(x) std::exp(x)

static constexpr int kSymTp2PerRowMaxRows = 16;
static constexpr int kSymTp2PerRowFlagStride = 16;
static constexpr unsigned long long kSymTp2HipSpinLimitTicks = 200000000ULL;

// Exact IEEE-754 binary16 round-to-nearest-even (matches RDNA2 __floats2half2_rn)
static inline uint16_t f32_to_f16_rn(float f) {{
    uint32_t x;
    std::memcpy(&x, &f, 4);
    uint32_t sign = (x >> 16) & 0x8000u;
    int exp = int((x >> 23) & 0xFFu) - 127;
    uint32_t mant = x & 0x7FFFFFu;
    if (exp == 128) return uint16_t(sign | 0x7C00u | (mant ? 1u : 0u));
    if (exp > 15) return uint16_t(sign | 0x7BFFu);
    if (exp < -24) return uint16_t(sign);
    if (exp < -14) {{
        mant |= 0x800000u;
        int shift = -14 - exp + 13;
        uint32_t half_bit = 1u << (shift - 1);
        uint32_t rem = mant & ((1u << shift) - 1u);
        uint32_t q = mant >> shift;
        if (rem > half_bit || (rem == half_bit && (q & 1u))) ++q;
        return uint16_t(sign | q);
    }}
    uint32_t rem = mant & 0x1FFFu;
    uint32_t q = mant >> 13;
    if (rem > 0x1000u || (rem == 0x1000u && (q & 1u))) {{
        ++q;
        if (q == 0x400u) {{ q = 0; ++exp; if (exp > 15) return uint16_t(sign | 0x7BFFu); }}
    }}
    return uint16_t(sign | (uint32_t(exp + 15) << 10) | q);
}}

static inline float f16_to_f32(uint16_t h) {{
    uint32_t sign = uint32_t(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x3FFu;
    uint32_t out = 0;
    if (exp == 0) {{
        if (mant == 0) out = sign;
        else {{
            int e = -14;
            while ((mant & 0x400u) == 0) {{ mant <<= 1; --e; }}
            mant &= 0x3FFu;
            out = sign | (uint32_t(e + 127) << 23) | (mant << 13);
        }}
    }} else if (exp == 31) {{
        out = sign | 0x7F800000u | (mant << 13);
    }} else {{
        out = sign | ((exp + 112u) << 23) | (mant << 13);
    }}
    float f;
    std::memcpy(&f, &out, 4);
    return f;
}}

static inline float sym_tp2_clamp_f16(float x) {{
    return std::fmin(std::fmax(x, -65504.0f), 65504.0f);
}}
static inline uint32_t sym_tp2_pack_h2(float a, float b) {{
    uint16_t lo = f32_to_f16_rn(sym_tp2_clamp_f16(a));
    uint16_t hi = f32_to_f16_rn(sym_tp2_clamp_f16(b));
    return uint32_t(lo) | (uint32_t(hi) << 16);
}}
static inline uint4 sym_tp2_pack_f4x2_to_h8(float4 a, float4 b) {{
    return make_uint4(sym_tp2_pack_h2(a.x, a.y), sym_tp2_pack_h2(a.z, a.w),
                      sym_tp2_pack_h2(b.x, b.y), sym_tp2_pack_h2(b.z, b.w));
}}
static inline void sym_tp2_unpack_h8_to_f4x2(uint4 u, float4& a, float4& b) {{
    a = make_float4(f16_to_f32(uint16_t(u.x & 0xFFFFu)), f16_to_f32(uint16_t(u.x >> 16)),
                    f16_to_f32(uint16_t(u.y & 0xFFFFu)), f16_to_f32(uint16_t(u.y >> 16)));
    b = make_float4(f16_to_f32(uint16_t(u.z & 0xFFFFu)), f16_to_f32(uint16_t(u.z >> 16)),
                    f16_to_f32(uint16_t(u.w & 0xFFFFu)), f16_to_f32(uint16_t(u.w >> 16)));
}}
static inline uint4 sym_tp2_ld_vol_u4(const uint4* ptr) {{
    std::atomic_thread_fence(std::memory_order_acquire);
    const volatile uint32_t* p = reinterpret_cast<const volatile uint32_t*>(ptr);
    return make_uint4(p[0], p[1], p[2], p[3]);
}}

static inline void __threadfence_system() {{
    std::atomic_thread_fence(std::memory_order_seq_cst);
}}
static inline void __builtin_amdgcn_s_sleep(int) {{
    std::this_thread::yield();
}}
static inline unsigned long long wall_clock64() {{
    return static_cast<unsigned long long>(
        std::chrono::steady_clock::now().time_since_epoch().count());
}}
static std::atomic<int> g_timeouts{{0}};
static inline void sym_tp2_store_flag_rel(volatile uint32_t* flag_ptr, uint32_t val) {{
    __atomic_store_n(const_cast<uint32_t*>(flag_ptr), val, __ATOMIC_RELEASE);
}}
static inline uint32_t sym_tp2_load_flag_acq(volatile uint32_t* flag_ptr) {{
    return __atomic_load_n(const_cast<uint32_t*>(flag_ptr), __ATOMIC_ACQUIRE);
}}
static inline void sym_tp2_wait_flag_backoff(volatile uint32_t* flag_ptr, uint32_t target_seq) {{
    auto t0 = std::chrono::steady_clock::now();
    uint32_t iters = 0;
    while (__atomic_load_n(const_cast<uint32_t*>(flag_ptr), __ATOMIC_RELAXED) < target_seq) {{
        std::this_thread::yield();
        if ((++iters & 15u) == 0u) {{
            auto dt = std::chrono::duration_cast<std::chrono::milliseconds>(
                std::chrono::steady_clock::now() - t0).count();
            if (dt > 1500) {{
                g_timeouts.fetch_add(1, std::memory_order_relaxed);
                break;
            }}
        }}
    }}
    (void)sym_tp2_load_flag_acq(flag_ptr);
    __threadfence_system();
}}
static inline uint32_t atomicAdd(uint32_t* addr, uint32_t val) {{
    return __atomic_fetch_add(addr, val, __ATOMIC_SEQ_CST);
}}

// Thread-local CTA execution context
thread_local int g_tls_blockIdx_x = 0;
thread_local int g_tls_gridDim_x = 1;
thread_local int g_tls_threadIdx_x = 0;
thread_local std::barrier<>* g_tls_bar = nullptr;
static inline void __syncthreads() {{
    g_tls_bar->arrive_and_wait();
}}

// ---- Real extracted kernel(s) from musa_sym_tp2.hip ----
{combined_kernels}
// --------------------------------------------------------

template <typename Fn>
static void run_cta_threads(int nthreads, int bx, int gx, Fn&& fn) {{
    std::barrier<> bar(nthreads);
    std::vector<std::thread> ts;
    ts.reserve(nthreads);
    for (int t = 0; t < nthreads; ++t) {{
        ts.emplace_back([&, t, bx, gx]() {{
            g_tls_blockIdx_x = bx;
            g_tls_gridDim_x = gx;
            g_tls_threadIdx_x = t;
            g_tls_bar = &bar;
            fn();
        }});
    }}
    for (auto& th : ts) th.join();
}}

static float deterministic_val(int seed, int idx) {{
    uint32_t h = uint32_t(seed * 2654435761u) ^ uint32_t(idx * 2246822519u);
    h ^= h >> 13; h *= 3266489917u; h ^= h >> 16;
    if ((idx % 197) == 0) return (h & 1u) ? 70000.0f : -70000.0f; // FP16 clamp extremes
    float u = float(int32_t(h & 0xFFFFu) - 32768) / 4096.0f;
    return u;
}}

static inline bool bits_equal(float a, float b) {{
    uint32_t ua, ub;
    std::memcpy(&ua, &a, 4);
    std::memcpy(&ub, &b, 4);
    return ua == ub;
}}

static float fp16_roundtrip(float x) {{
    return f16_to_f32(f32_to_f16_rn(sym_tp2_clamp_f16(x)));
}}

struct DualRuntime {{
    std::vector<float> inbox[2][2];
    std::vector<uint32_t> flag[2][2];
    uint32_t seq[2] = {{0u, 0u}};
    uint32_t done_cnt[2] = {{0u, 0u}};
    DualRuntime() {{
        for (int r = 0; r < 2; ++r) {{
            for (int s = 0; s < 2; ++s) {{
                inbox[r][s].assign(16 * 2048, 0.0f);
                flag[r][s].assign(16 * kSymTp2PerRowFlagStride, 0u);
            }}
        }}
    }}
}};

static constexpr uint32_t kCanaryU32 = 0xDEADBEEFu;

static void check_canary(const std::vector<uint32_t>& raw, size_t lead, size_t body_u32, size_t trail, const char* tag) {{
    for (size_t i = 0; i < lead; ++i) {{
        if (raw[i] != kCanaryU32) {{
            std::fprintf(stderr, "CANARY_LEAD_CORRUPTED[%s] idx=%zu got=0x%x\\n", tag, i, raw[i]);
            std::exit(2);
        }}
    }}
    for (size_t i = 0; i < trail; ++i) {{
        if (raw[lead + body_u32 + i] != kCanaryU32) {{
            std::fprintf(stderr, "CANARY_TRAIL_CORRUPTED[%s] idx=%zu got=0x%x\\n", tag, i, raw[lead + body_u32 + i]);
            std::exit(2);
        }}
    }}
}}

int main() {{
    struct Case {{
        int rows;
        int rg;
        int order_mode; // 0=asc/asc, 1=desc/desc, 2=r0_asc/r1_desc (interleaved!)
        int hc;
        int tap_mode;   // 0=null, 1=aligned16, 2=unaligned_p4
        int dim;
        int nthreads;
    }};
    const Case cases[] = {{
        {{1,  1, 0, 1, 0, 2048, 256}}, // Full-width 256T x dim=2048!
        {{2,  2, 1, 4, 1, 2048, 256}}, // Full-width 256T x dim=2048 x rg=2!
        {{3,  2, 2, 4, 2, 64,   16}},  // non-divisible tail + unaligned tap_out + opposite CTA order!
        {{5,  4, 2, 4, 1, 64,   16}},  // non-divisible tail (rows=5, rg=4 -> 2 CTAs)
        {{8,  4, 1, 4, 2, 64,   16}},  // 2 CTAs desc
        {{13, 4, 2, 4, 1, 64,   16}},  // non-divisible tail (rows=13, rg=4 -> 4 CTAs, tail=1 row!)
        {{16, 1, 2, 4, 1, 64,   16}},  // full B8 16-CTA concurrent perrow
        {{16, 4, 2, 4, 2, 64,   16}},  // full B8 4-CTA x 4-row!
    }};

    DualRuntime rt;
    const int n_used = 8;
    uint32_t expected_seq = 0u;

    for (size_t ci = 0; ci < sizeof(cases) / sizeof(cases[0]); ++ci) {{
        const auto& c = cases[ci];
        const int dim = c.dim;
        const int n_vec8 = dim >> 3;
        const int n_ctas = (c.rows + c.rg - 1) / c.rg;

        // Run 4 consecutive Graph Replays (2x AR + 2x MoE Combine) without zeroing flags/done_cnt!
        for (int rep = 0; rep < 4; ++rep) {{
            const bool is_comb = (rep & 1) != 0;
            const int seed_base = int(ci) * 100 + rep * 17;
            auto make_order = [&](int rank) {{
                std::vector<int> ord;
                for (int b = 0; b < n_ctas; ++b) ord.push_back(b);
                if (c.order_mode == 1 || (c.order_mode == 2 && rank == 1)) {{
                    std::reverse(ord.begin(), ord.end());
                }}
                return ord;
            }};

            if (!is_comb) {{
                // ---- Test FP16 AllReduce ----
                const size_t elems = size_t(c.rows) * size_t(dim);
                const size_t pad = 16;
                std::vector<uint32_t> raw0(pad + elems + pad, kCanaryU32);
                std::vector<uint32_t> raw1(pad + elems + pad, kCanaryU32);
                float* b0 = reinterpret_cast<float*>(raw0.data() + pad);
                float* b1 = reinterpret_cast<float*>(raw1.data() + pad);
                std::vector<float> orig0(elems), orig1(elems);
                for (size_t i = 0; i < elems; ++i) {{
                    orig0[i] = deterministic_val(seed_base + 1, int(i));
                    orig1[i] = deterministic_val(seed_base + 2, int(i));
                    b0[i] = orig0[i];
                    b1[i] = orig1[i];
                }}

                auto launch_rank = [&](int rank, float* buf) {{
                    const int peer = 1 - rank;
                    auto ord = make_order(rank);
                    // Launch all CTAs of this rank (for OOO safety, launch concurrently in waves of up to 4)
                    // Wait: because per-group flag[g] matches peer's flag[g], running CTAs in opposite order
                    // on rank0 vs rank1 sequentially would deadlock if CTA 0 waits for peer's CTA 0 while peer
                    // is busy running CTA 3! Real GPU schedules multiple CTAs; launch all n_ctas concurrently!
                    std::vector<std::thread> ctas;
                    for (int idx = 0; idx < n_ctas; ++idx) {{
                        int bx = ord[idx];
                        ctas.emplace_back([&, rank, peer, buf, bx, idx]() {{
                            // Stagger start slightly according to ord to force out-of-order arrival
                            if (idx > 0) std::this_thread::yield();
                            run_cta_threads(c.nthreads, bx, n_ctas, [&]() {{
                                float* peer_inbox0 = rt.inbox[peer][0].data();
                                float* peer_inbox1 = rt.inbox[peer][1].data();
                                const float* local_inbox0 = rt.inbox[rank][0].data();
                                const float* local_inbox1 = rt.inbox[rank][1].data();
                                volatile uint32_t* peer_flag0 = rt.flag[peer][0].data();
                                volatile uint32_t* peer_flag1 = rt.flag[peer][1].data();
                                volatile uint32_t* local_flag0 = rt.flag[rank][0].data();
                                volatile uint32_t* local_flag1 = rt.flag[rank][1].data();
                                uint32_t* local_seq = &rt.seq[rank];
                                uint32_t* local_done_cnt = &rt.done_cnt[rank];
                                int rows = c.rows;
                                int rg = c.rg;
                                (void)rg;
                                {ar_call_expr}
                            }});
                        }});
                    }}
                    for (auto& ct : ctas) ct.join();
                }};

                std::thread t0(launch_rank, 0, b0);
                std::thread t1(launch_rank, 1, b1);
                t0.join();
                t1.join();

                expected_seq += 1u;
                if (g_timeouts.load() != 0) {{
                    std::fprintf(stderr, "DEADLOCK_TIMEOUT AR case=%zu rep=%d rows=%d rg=%d\\n", ci, rep, c.rows, c.rg);
                    return 3;
                }}
                if (rt.seq[0] != expected_seq || rt.seq[1] != expected_seq ||
                    rt.done_cnt[0] != 0u || rt.done_cnt[1] != 0u) {{
                    std::fprintf(stderr, "SEQ_OR_DONE_MISMATCH AR case=%zu rep=%d rows=%d rg=%d seq=(%u,%u) exp=%u done=(%u,%u)\\n",
                                 ci, rep, c.rows, c.rg, rt.seq[0], rt.seq[1], expected_seq, rt.done_cnt[0], rt.done_cnt[1]);
                    return 4;
                }}
                check_canary(raw0, pad, elems, pad, "AR_r0");
                check_canary(raw1, pad, elems, pad, "AR_r1");
                for (size_t i = 0; i < elems; ++i) {{
                    float exp0 = orig0[i] + fp16_roundtrip(orig1[i]);
                    float exp1 = orig1[i] + fp16_roundtrip(orig0[i]);
                    if (!bits_equal(b0[i], exp0) || !bits_equal(b1[i], exp1)) {{
                        std::fprintf(stderr, "AR_VALUE_MISMATCH case=%zu rep=%d i=%zu r0=(%g vs %g) r1=(%g vs %g)\\n",
                                     ci, rep, i, b0[i], exp0, b1[i], exp1);
                        return 5;
                    }}
                }}
            }} else {{
                // ---- Test MoE Combine + FP16 AR + GR Write (with eid=-1 + NaN poison + tap_out!) ----
                const size_t r_elems = size_t(c.rows) * size_t(c.hc) * size_t(dim);
                const size_t fo_elems = size_t(c.rows) * size_t(dim);
                const size_t d_elems = size_t(c.rows) * size_t(n_used) * size_t(dim);
                const size_t pad = 16;
                std::vector<uint32_t> r_raw0(pad + r_elems + pad, kCanaryU32);
                std::vector<uint32_t> r_raw1(pad + r_elems + pad, kCanaryU32);
                float* r_io0 = reinterpret_cast<float*>(r_raw0.data() + pad);
                float* r_io1 = reinterpret_cast<float*>(r_raw1.data() + pad);
                std::vector<float> r_init0(r_elems), r_init1(r_elems);
                for (size_t i = 0; i < r_elems; ++i) {{
                    r_init0[i] = deterministic_val(seed_base + 3, int(i));
                    r_init1[i] = r_init0[i]; // replicated residual
                    r_io0[i] = r_init0[i];
                    r_io1[i] = r_init1[i];
                }}
                std::vector<float> fo0(fo_elems), fo1(fo_elems), sg(c.rows), inj(c.rows * c.hc);
                for (size_t i = 0; i < fo_elems; ++i) {{
                    fo0[i] = deterministic_val(seed_base + 4, int(i));
                    fo1[i] = deterministic_val(seed_base + 5, int(i));
                }}
                for (int r = 0; r < c.rows; ++r) sg[r] = deterministic_val(seed_base + 6, r) * 0.25f;
                for (size_t i = 0; i < inj.size(); ++i) inj[i] = deterministic_val(seed_base + 7, int(i)) * 0.5f;

                std::vector<int32_t> ids0(c.rows * n_used), ids1(c.rows * n_used);
                std::vector<float> wts0(c.rows * n_used), wts1(c.rows * n_used);
                std::vector<float> d0(d_elems), d1(d_elems);
                const float qnan = std::numeric_limits<float>::quiet_NaN();
                for (int r = 0; r < c.rows; ++r) {{
                    for (int k = 0; k < n_used; ++k) {{
                        const int idx = r * n_used + k;
                        // Parity split + explicit eid=-1 slots with NaN poison and wts=0.0f!
                        const bool active0 = ((r + k) & 1) == 0;
                        ids0[idx] = active0 ? (k * 2) : -1;
                        ids1[idx] = active0 ? -1 : (k * 2 + 1);
                        wts0[idx] = active0 ? (0.125f * float((k % 3) + 1)) : 0.0f;
                        wts1[idx] = active0 ? 0.0f : (0.125f * float((k % 3) + 1));
                        for (int j = 0; j < dim; ++j) {{
                            d0[size_t(idx) * dim + j] = active0 ? deterministic_val(seed_base + 8, idx * dim + j) : qnan;
                            d1[size_t(idx) * dim + j] = active0 ? qnan : deterministic_val(seed_base + 9, idx * dim + j);
                        }}
                    }}
                }}

                // tap_out with optional +4B unaligned stride
                const int64_t tap_stride = (c.tap_mode == 2) ? (dim + 1) : dim;
                const size_t tap_elems = size_t(c.rows) * size_t(tap_stride);
                const size_t tap_shift = (c.tap_mode == 2) ? 1u : 0u; // forces 4B misalignment!
                std::vector<uint32_t> tap_raw0(pad + tap_shift + tap_elems + pad, kCanaryU32);
                std::vector<uint32_t> tap_raw1(pad + tap_shift + tap_elems + pad, kCanaryU32);
                float* tap0 = (c.tap_mode == 0) ? nullptr : reinterpret_cast<float*>(tap_raw0.data() + pad + tap_shift);
                float* tap1 = (c.tap_mode == 0) ? nullptr : reinterpret_cast<float*>(tap_raw1.data() + pad + tap_shift);

                auto launch_rank = [&](int rank, float* r_io, const float* fo_partial,
                                       const float* d_buf, const float* wts, const int32_t* ids, float* tap_out) {{
                    const int peer = 1 - rank;
                    auto ord = make_order(rank);
                    std::vector<std::thread> ctas;
                    for (int idx = 0; idx < n_ctas; ++idx) {{
                        int bx = ord[idx];
                        ctas.emplace_back([&, rank, peer, r_io, fo_partial, d_buf, wts, ids, tap_out, bx, idx]() {{
                            if (idx > 0) std::this_thread::yield();
                            run_cta_threads(c.nthreads, bx, n_ctas, [&]() {{
                                float* peer_inbox0 = rt.inbox[peer][0].data();
                                float* peer_inbox1 = rt.inbox[peer][1].data();
                                const float* local_inbox0 = rt.inbox[rank][0].data();
                                const float* local_inbox1 = rt.inbox[rank][1].data();
                                volatile uint32_t* peer_flag0 = rt.flag[peer][0].data();
                                volatile uint32_t* peer_flag1 = rt.flag[peer][1].data();
                                volatile uint32_t* local_flag0 = rt.flag[rank][0].data();
                                volatile uint32_t* local_flag1 = rt.flag[rank][1].data();
                                uint32_t* local_seq = &rt.seq[rank];
                                uint32_t* local_done_cnt = &rt.done_cnt[rank];
                                const float* sg_p = sg.data();
                                const float* inject = inj.data();
                                int n_embd = dim;
                                int hc = c.hc;
                                int rows = c.rows;
                                int rg = c.rg;
                                (void)rg;
                                const float* sg = sg_p;
                                {comb_call_expr}
                            }});
                        }});
                    }}
                    for (auto& ct : ctas) ct.join();
                }};

                std::thread t0(launch_rank, 0, r_io0, fo0.data(), d0.data(), wts0.data(), ids0.data(), tap0);
                std::thread t1(launch_rank, 1, r_io1, fo1.data(), d1.data(), wts1.data(), ids1.data(), tap1);
                t0.join();
                t1.join();

                expected_seq += 1u;
                if (g_timeouts.load() != 0) {{
                    std::fprintf(stderr, "DEADLOCK_TIMEOUT COMB case=%zu rep=%d rows=%d rg=%d\\n", ci, rep, c.rows, c.rg);
                    return 6;
                }}
                if (rt.seq[0] != expected_seq || rt.seq[1] != expected_seq ||
                    rt.done_cnt[0] != 0u || rt.done_cnt[1] != 0u) {{
                    std::fprintf(stderr, "SEQ_OR_DONE_MISMATCH COMB case=%zu rep=%d seq=(%u,%u) exp=%u done=(%u,%u)\\n",
                                 ci, rep, rt.seq[0], rt.seq[1], expected_seq, rt.done_cnt[0], rt.done_cnt[1]);
                    return 7;
                }}
                check_canary(r_raw0, pad, r_elems, pad, "COMB_r0");
                check_canary(r_raw1, pad, r_elems, pad, "COMB_r1");
                if (c.tap_mode != 0) {{
                    check_canary(tap_raw0, pad + tap_shift, tap_elems, pad, "TAP_r0");
                    check_canary(tap_raw1, pad + tap_shift, tap_elems, pad, "TAP_r1");
                }}

                // Verify 0-ULP exact match against reference
                for (int r = 0; r < c.rows; ++r) {{
                    const float gate = 1.0f / (1.0f + std::exp(-sg[r]));
                    const float inv_hc = 1.0f / float(c.hc);
                    for (int j = 0; j < dim; ++j) {{
                        float o0 = fo0[r * dim + j] * gate;
                        float o1 = fo1[r * dim + j] * gate;
                        for (int k = 0; k < n_used; ++k) {{
                            if (ids0[r * n_used + k] >= 0) o0 = std::fma(wts0[r * n_used + k], d0[(r * n_used + k) * dim + j], o0);
                            if (ids1[r * n_used + k] >= 0) o1 = std::fma(wts1[r * n_used + k], d1[(r * n_used + k) * dim + j], o1);
                        }}
                        const float tot0 = o0 + fp16_roundtrip(o1);
                        const float tot1 = o1 + fp16_roundtrip(o0);
                        float m0 = 0.0f, m1 = 0.0f;
                        for (int h = 0; h < c.hc; ++h) {{
                            const float g = 2.0f / (1.0f + std::exp(-inj[r * c.hc + h] * inv_hc));
                            const size_t idx = (size_t(r) * c.hc + h) * dim + j;
                            const float e0 = std::fma(tot0, g, r_init0[idx]);
                            const float e1 = std::fma(tot1, g, r_init1[idx]);
                            if (!bits_equal(r_io0[idx], e0) || !bits_equal(r_io1[idx], e1) ||
                                std::isnan(r_io0[idx]) || std::isnan(r_io1[idx])) {{
                                std::fprintf(stderr, "COMB_VALUE_MISMATCH case=%zu rep=%d r=%d h=%d j=%d r0=(%g vs %g) r1=(%g vs %g)\\n",
                                             ci, rep, r, h, j, r_io0[idx], e0, r_io1[idx], e1);
                                return 8;
                            }}
                            m0 += e0; m1 += e1;
                        }}
                        if (c.tap_mode != 0) {{
                            const size_t ti = size_t(r) * size_t(tap_stride) + size_t(j);
                            if (!bits_equal(tap0[ti], m0 * inv_hc) || !bits_equal(tap1[ti], m1 * inv_hc)) {{
                                std::fprintf(stderr, "TAP_MISMATCH case=%zu rep=%d r=%d j=%d\\n", ci, rep, r, j);
                                return 9;
                            }}
                        }}
                    }}
                }}
            }}
        }}
    }}
    std::printf("LIVE_DUAL_RANK_CCT_OK cases=%zu replays=%zu\\n", sizeof(cases) / sizeof(cases[0]), sizeof(cases) / sizeof(cases[0]) * 4);
    return 0;
}}
"""
    with tempfile.TemporaryDirectory(prefix="r13a_live_cpp20_") as td:
        cpp_p = Path(td) / "sim.cpp"
        bin_p = Path(td) / "sim"
        cpp_p.write_text(harness)
        # Try ASan + UBSan first; fail loudly if compilation fails
        cmd = [
            gxx, "-std=c++20", "-O2", "-ffp-contract=off", "-pthread",
            "-fsanitize=address,undefined", "-fno-omit-frame-pointer",
            str(cpp_p), "-o", str(bin_p),
        ]
        cproc = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
        if cproc.returncode != 0:
            return False, f"g++ compile failed:\n{cproc.stderr}"
        env = dict(os.environ)
        env.setdefault("ASAN_OPTIONS", "detect_leaks=0:halt_on_error=1")
        env.setdefault("UBSAN_OPTIONS", "halt_on_error=1:print_stacktrace=1")
        try:
            rproc = subprocess.run([str(bin_p)], env=env, capture_output=True, text=True, timeout=45)
        except subprocess.TimeoutExpired:
            return False, "DEADLOCK_PROCESS_TIMEOUT (45s)"
        if rproc.returncode != 0:
            return False, f"rc={rproc.returncode} stdout={rproc.stdout!r} stderr={rproc.stderr!r}"
        return True, rproc.stdout.strip()


# ============================================================================
# Live gfx1030 ISA Compilation & Spin-Loop Basic-Block Auditor
# ============================================================================

@dataclass
class KernelIsaStats:
    name: str
    vgpr: int
    sgpr: int
    vgpr_spill: int
    sgpr_spill: int
    priv: int
    lds: int
    flat_all: int
    flat_load_dwordx4: int
    global_load_dwordx4_glc: int
    gl0_inv: int
    gl1_inv: int
    atomic_add: int
    s_barrier: int
    s_sleep_cnt: int
    spin_loop_gl_inv: int
    spin_loop_lines: List[str]


def compile_gfx1030_isa(src_path: Path) -> Tuple[Dict[str, KernelIsaStats], str]:
    hipcc = Path("/opt/rocm/bin/hipcc")
    if not hipcc.exists():
        found = shutil.which("hipcc")
        if not found:
            return {}, "hipcc not found"
        hipcc = Path(found)

    with tempfile.TemporaryDirectory(prefix="r13a_isa_") as td:
        asm_p = Path(td) / "musa_sym_tp2.s"
        cmd = [
            str(hipcc), "-O3", "-std=c++20", "--offload-arch=gfx1030",
            "-DSTRATA_USE_HIP", "-D__HIP_PLATFORM_AMD__",
            f"-I{HIP_COMPAT_INC}", f"-I{GM_SRC}", f"-I{GM_INC}", f"-I{UPSTREAM_INC}",
            "-S", "--cuda-device-only", str(src_path), "-o", str(asm_p),
        ]
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
        if p.returncode != 0:
            return {}, f"hipcc failed rc={p.returncode}:\n{p.stderr}"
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

    stats: Dict[str, KernelIsaStats] = {}
    for m in re.finditer(r"^(_Z\S+):\s*; @\1\n(.*?)(?=\n\.Lfunc_end\d+:)", txt, re.M | re.S):
        kname, body = m.group(1), m.group(2)
        md = meta.get(kname)
        if not md:
            continue
        lines = body.splitlines()
        # Locate every basic block / back-edge loop containing `s_sleep`
        label_pos: Dict[str, int] = {}
        for idx, ln in enumerate(lines):
            ml = re.match(r"^(\.LBB\d+_\d+):", ln)
            if ml:
                label_pos[ml.group(1)] = idx

        spin_gl_inv = 0
        spin_lines: List[str] = []
        sleep_indices = [idx for idx, ln in enumerate(lines) if re.search(r"\bs_sleep\b", ln)]
        seen_ranges: set = set()
        for si in sleep_indices:
            # Walk backward to enclosing loop header (a label targeted by a branch at/after si)
            # First find closest preceding label
            hdr_idx = si
            for k in range(si, -1, -1):
                if re.match(r"^\.LBB\d+_\d+:", lines[k]):
                    hdr_idx = k
                    break
            # Find the back-edge branch at or after si that jumps to hdr_idx or an earlier loop header
            tail_idx = min(len(lines) - 1, si + 25)
            found_backedge = False
            for k in range(si, min(len(lines), si + 40)):
                mb = re.search(r"\bs_(?:cbranch_\w+|branch)\s+(\.LBB\d+_\d+)", lines[k])
                if mb:
                    tgt = label_pos.get(mb.group(1), -1)
                    if 0 <= tgt <= si:
                        hdr_idx = tgt
                        tail_idx = k
                        found_backedge = True
                        break
            if not found_backedge:
                # Fall back to end of current BB
                for k in range(si + 1, len(lines)):
                    if re.match(r"^\.LBB\d+_\d+:", lines[k]):
                        tail_idx = k - 1
                        break
            rng = (hdr_idx, tail_idx)
            if rng not in seen_ranges:
                seen_ranges.add(rng)
                seg = lines[hdr_idx:tail_idx + 1]
                spin_lines.extend(seg)
                for ln in seg:
                    if re.search(r"\bbuffer_gl[01]_inv\b", ln):
                        spin_gl_inv += 1

        stats[kname] = KernelIsaStats(
            name=kname,
            vgpr=md["vgpr"],
            sgpr=md["sgpr"],
            vgpr_spill=md["vgpr_spill"],
            sgpr_spill=md["sgpr_spill"],
            priv=md["priv"],
            lds=md["lds"],
            flat_all=len(re.findall(r"\bflat_(?:load|store)\w*", body)),
            flat_load_dwordx4=len(re.findall(r"\bflat_load_dwordx4\b", body)),
            global_load_dwordx4_glc=len(re.findall(r"\bglobal_load_dwordx4\b[^\n]*\bglc\b", body)),
            gl0_inv=len(re.findall(r"\bbuffer_gl0_inv\b", body)),
            gl1_inv=len(re.findall(r"\bbuffer_gl1_inv\b", body)),
            atomic_add=len(re.findall(r"\bglobal_atomic_add\b", body)),
            s_barrier=len(re.findall(r"\bs_barrier\b", body)),
            s_sleep_cnt=len(sleep_indices),
            spin_loop_gl_inv=spin_gl_inv,
            spin_loop_lines=spin_lines,
        )
    return stats, ""


# ============================================================================
# Clean Synthetic Fixture for Zero-False-Positive + 14-Mutant Kill Matrix
# ============================================================================

CLEAN_SYNTHETIC_FIXTURE = r"""
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
static constexpr int kSymTp2PerRowMaxRows = 16;
static constexpr int kSymTp2PerRowFlagStride = 16;
static constexpr unsigned long long kSymTp2HipSpinLimitTicks = 100000000ULL;

static inline int sym_tp2_parse_rocm_ar_rowgroup_env_value(const char* v) noexcept {
    if (!v || v[0] == '\0' || (v[0] == '1' && v[1] == '\0')) return 1;
    if (v[0] == '2' && v[1] == '\0') return 2;
    if (v[0] == '4' && v[1] == '\0') return 4;
    std::fprintf(stderr, "[herd-sym-tp2] FATAL: invalid HERD_ROCM_SYM_TP2_AR_ROWGROUP='%s'\n", v);
    std::abort();
}

static inline int sym_tp2_rocm_ar_rowgroup() noexcept {
    static const int rg = sym_tp2_parse_rocm_ar_rowgroup_env_value(
        std::getenv("HERD_ROCM_SYM_TP2_AR_ROWGROUP"));
    return rg;
}
#endif

__device__ __forceinline__ uint32_t sym_tp2_load_flag_acq(volatile uint32_t* flag_ptr) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __hip_atomic_load(const_cast<uint32_t*>(flag_ptr),
                             __ATOMIC_ACQUIRE,
                             __HIP_MEMORY_SCOPE_SYSTEM);
#else
    return *flag_ptr;
#endif
}

__device__ __forceinline__ uint32_t sym_tp2_load_flag_rlx(volatile uint32_t* flag_ptr) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __hip_atomic_load(const_cast<uint32_t*>(flag_ptr),
                             __ATOMIC_RELAXED,
                             __HIP_MEMORY_SCOPE_SYSTEM);
#else
    return *flag_ptr;
#endif
}

__device__ __forceinline__ void sym_tp2_wait_flag_backoff(volatile uint32_t* flag_ptr,
                                                          uint32_t target_seq) {
#if defined(__HIP_DEVICE_COMPILE__)
    const unsigned long long t0 = wall_clock64();
    uint32_t spin = 0u;
    while (sym_tp2_load_flag_rlx(flag_ptr) < target_seq) {
        __builtin_amdgcn_s_sleep(1);
        if ((++spin & 15u) == 0u) {
            if (wall_clock64() - t0 > kSymTp2HipSpinLimitTicks) {
                break;
            }
        }
    }
    (void)sym_tp2_load_flag_acq(flag_ptr);
    __threadfence_system();
#else
    const unsigned long long t0 = clock64();
    while (sym_tp2_load_flag_acq(flag_ptr) < target_seq) {
        const unsigned long long w0 = clock64();
        while (clock64() - w0 < 8ULL) {}
        if (clock64() - t0 > kSymTp2SpinLimitCycles) {
            break;
        }
    }
    __threadfence_system();
#endif
}

#if defined(__HIP_DEVICE_COMPILE__)
typedef uint32_t sym_tp2_u32x4 __attribute__((ext_vector_type(4)));
typedef sym_tp2_u32x4 __attribute__((address_space(1))) sym_tp2_u32x4_global;

__device__ __forceinline__ uint4 sym_tp2_ld_vol_u4(const uint4* ptr) {
    const sym_tp2_u32x4 v = *reinterpret_cast<const volatile sym_tp2_u32x4_global*>(ptr);
    return make_uint4(v[0], v[1], v[2], v[3]);
}
#endif

#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
__global__ void __launch_bounds__(256, 4)
sym_tp2_allreduce_perrow_fp16_kernel(float* __restrict__ buf,
                                     float* __restrict__ peer_inbox0,
                                     float* __restrict__ peer_inbox1,
                                     const float* __restrict__ local_inbox0,
                                     const float* __restrict__ local_inbox1,
                                     volatile uint32_t* peer_flag0,
                                     volatile uint32_t* peer_flag1,
                                     volatile uint32_t* local_flag0,
                                     volatile uint32_t* local_flag1,
                                     uint32_t* __restrict__ local_seq,
                                     uint32_t* __restrict__ local_done_cnt,
                                     int n_vec8, int rows, int row_group) {
    const int grp = int(blockIdx.x);
    const int row0 = grp * row_group;
    if (row0 >= rows) return;
    const int tid = int(threadIdx.x);
    const int n_ctas = int(gridDim.x);
    const uint32_t seq = (*local_seq) + 1u;
    const uint32_t slot = (seq - 1u) & 1u;
    uint4* __restrict__ dst_peer = reinterpret_cast<uint4*>(slot ? peer_inbox1 : peer_inbox0);
    const uint4* __restrict__ src_local = reinterpret_cast<const uint4*>(slot ? local_inbox1 : local_inbox0);
    float4* __restrict__ io = reinterpret_cast<float4*>(buf);

    float4 a0[4], a1[4];
    const int rc = (row0 + row_group <= rows) ? row_group : (rows - row0);
    if (tid < n_vec8) {
        for (int dr = 0; dr < rc; ++dr) {
            const size_t idx8 = size_t(row0 + dr) * size_t(n_vec8) + size_t(tid);
            a0[dr] = io[idx8 * 2u];
            a1[dr] = io[idx8 * 2u + 1u];
            dst_peer[idx8] = sym_tp2_pack_f4x2_to_h8(a0[dr], a1[dr]);
        }
    }
    __threadfence_system();
    __syncthreads();

    if (tid == 0) {
        const size_t f_off = size_t(grp) * size_t(kSymTp2PerRowFlagStride);
        volatile uint32_t* pf = (slot ? peer_flag1 : peer_flag0) + f_off;
        volatile uint32_t* lf = (slot ? local_flag1 : local_flag0) + f_off;
        sym_tp2_store_flag_rel(pf, seq);
        sym_tp2_wait_flag_backoff(lf, seq);
    }
    __syncthreads();

    if (tid < n_vec8) {
        for (int dr = 0; dr < rc; ++dr) {
            const size_t idx8 = size_t(row0 + dr) * size_t(n_vec8) + size_t(tid);
            float4 b0, b1;
            sym_tp2_unpack_h8_to_f4x2(sym_tp2_ld_vol_u4(src_local + idx8), b0, b1);
            io[idx8 * 2u]      = make_float4(a0[dr].x + b0.x, a0[dr].y + b0.y, a0[dr].z + b0.z, a0[dr].w + b0.w);
            io[idx8 * 2u + 1u] = make_float4(a1[dr].x + b1.x, a1[dr].y + b1.y, a1[dr].z + b1.z, a1[dr].w + b1.w);
        }
    }
    __syncthreads();
    if (tid == 0) {
        if (n_ctas == 1) {
            *local_seq = seq;
        } else if (atomicAdd(local_done_cnt, 1u) == uint32_t(n_ctas - 1)) {
            *local_done_cnt = 0u;
            *local_seq = seq;
        }
    }
}

__global__ void __launch_bounds__(256, 4)
sym_tp2_moe_combine_ar_gr_write_perrow_fp16_kernel(float* __restrict__ r_io,
                                                   const float* __restrict__ fo_partial,
                                                   const float* __restrict__ sg,
                                                   const float* __restrict__ d_buf,
                                                   const float* __restrict__ wts,
                                                   const int32_t* __restrict__ ids,
                                                   const float* __restrict__ inject,
                                                   float* __restrict__ tap_out,
                                                   int64_t tap_stride,
                                                   float* __restrict__ peer_inbox0,
                                                   float* __restrict__ peer_inbox1,
                                                   const float* __restrict__ local_inbox0,
                                                   const float* __restrict__ local_inbox1,
                                                   volatile uint32_t* peer_flag0,
                                                   volatile uint32_t* peer_flag1,
                                                   volatile uint32_t* local_flag0,
                                                   volatile uint32_t* local_flag1,
                                                   uint32_t* __restrict__ local_seq,
                                                   uint32_t* __restrict__ local_done_cnt,
                                                   int n_embd, int n_used, int hc, int rows, int row_group) {
    const int grp = int(blockIdx.x);
    const int row0 = grp * row_group;
    if (row0 >= rows) return;
    const int tid = int(threadIdx.x);
    const int n_ctas = int(gridDim.x);
    const int n_vec4 = n_embd >> 2;
    const int n_vec8 = n_embd >> 3;
    const uint32_t seq = (*local_seq) + 1u;
    const uint32_t slot = (seq - 1u) & 1u;
    uint4* __restrict__ dst_peer = reinterpret_cast<uint4*>(slot ? peer_inbox1 : peer_inbox0);
    const uint4* __restrict__ src_local = reinterpret_cast<const uint4*>(slot ? local_inbox1 : local_inbox0);

    float4 out0[4], out1[4];
    const int rc = (row0 + row_group <= rows) ? row_group : (rows - row0);
    if (tid < n_vec8) {
        const float4* __restrict__ fo4 = reinterpret_cast<const float4*>(fo_partial);
        const float4* __restrict__ d4 = reinterpret_cast<const float4*>(d_buf);
        const size_t j4_0 = size_t(tid) * 2u;
        const size_t j4_1 = j4_0 + 1u;
        for (int dr = 0; dr < rc; ++dr) {
            const int row = row0 + dr;
            const float gate = 1.0f / (1.0f + __expf(-sg[row]));
            const size_t row_off4 = size_t(row) * size_t(n_vec4);
            const float4 fp0 = fo4[row_off4 + j4_0];
            const float4 fp1 = fo4[row_off4 + j4_1];
            float a0x = fp0.x * gate, a0y = fp0.y * gate, a0z = fp0.z * gate, a0w = fp0.w * gate;
            float a1x = fp1.x * gate, a1y = fp1.y * gate, a1z = fp1.z * gate, a1w = fp1.w * gate;
            const int32_t* row_ids = ids + size_t(row) * size_t(n_used);
            const float* row_wts = wts + size_t(row) * size_t(n_used);
            for (int k = 0; k < n_used; ++k) {
                const int eid = row_ids[k];
                if (eid >= 0) {
                    const float w = row_wts[k];
                    const size_t base4 = size_t(row * n_used + k) * size_t(n_vec4);
                    const float4 dv0 = d4[base4 + j4_0];
                    const float4 dv1 = d4[base4 + j4_1];
                    a0x = fmaf(w, dv0.x, a0x); a0y = fmaf(w, dv0.y, a0y);
                    a0z = fmaf(w, dv0.z, a0z); a0w = fmaf(w, dv0.w, a0w);
                    a1x = fmaf(w, dv1.x, a1x); a1y = fmaf(w, dv1.y, a1y);
                    a1z = fmaf(w, dv1.z, a1z); a1w = fmaf(w, dv1.w, a1w);
                }
            }
            out0[dr] = make_float4(a0x, a0y, a0z, a0w);
            out1[dr] = make_float4(a1x, a1y, a1z, a1w);
            dst_peer[size_t(row) * size_t(n_vec8) + size_t(tid)] = sym_tp2_pack_f4x2_to_h8(out0[dr], out1[dr]);
        }
    }
    __threadfence_system();
    __syncthreads();

    if (tid == 0) {
        const size_t f_off = size_t(grp) * size_t(kSymTp2PerRowFlagStride);
        volatile uint32_t* pf = (slot ? peer_flag1 : peer_flag0) + f_off;
        volatile uint32_t* lf = (slot ? local_flag1 : local_flag0) + f_off;
        sym_tp2_store_flag_rel(pf, seq);
        sym_tp2_wait_flag_backoff(lf, seq);
    }
    __syncthreads();

    if (tid < n_vec8) {
        const size_t j4_0 = size_t(tid) * 2u;
        const size_t j4_1 = j4_0 + 1u;
        for (int dr = 0; dr < rc; ++dr) {
            const int row = row0 + dr;
            float4 b0, b1;
            sym_tp2_unpack_h8_to_f4x2(sym_tp2_ld_vol_u4(src_local + size_t(row) * size_t(n_vec8) + size_t(tid)), b0, b1);
            const float4 tot0 = make_float4(out0[dr].x + b0.x, out0[dr].y + b0.y, out0[dr].z + b0.z, out0[dr].w + b0.w);
            const float4 tot1 = make_float4(out1[dr].x + b1.x, out1[dr].y + b1.y, out1[dr].z + b1.z, out1[dr].w + b1.w);
            const float* inj = inject + size_t(row) * size_t(hc);
            const float inv_hc = 1.0f / float(hc);
            float4* __restrict__ r_row4 = reinterpret_cast<float4*>(r_io + size_t(row) * size_t(hc) * size_t(n_embd));
            float m0x = 0.0f, m0y = 0.0f, m0z = 0.0f, m0w = 0.0f;
            float m1x = 0.0f, m1y = 0.0f, m1z = 0.0f, m1w = 0.0f;
            for (int h = 0; h < hc; ++h) {
                const float g = 2.0f / (1.0f + __expf(-inj[h] * inv_hc));
                float4* rp0 = r_row4 + size_t(h) * size_t(n_vec4) + j4_0;
                float4* rp1 = r_row4 + size_t(h) * size_t(n_vec4) + j4_1;
                const float4 c0 = *rp0;
                const float4 c1 = *rp1;
                const float4 nv0 = make_float4(fmaf(tot0.x, g, c0.x), fmaf(tot0.y, g, c0.y), fmaf(tot0.z, g, c0.z), fmaf(tot0.w, g, c0.w));
                const float4 nv1 = make_float4(fmaf(tot1.x, g, c1.x), fmaf(tot1.y, g, c1.y), fmaf(tot1.z, g, c1.z), fmaf(tot1.w, g, c1.w));
                *rp0 = nv0; *rp1 = nv1;
                m0x += nv0.x; m0y += nv0.y; m0z += nv0.z; m0w += nv0.w;
                m1x += nv1.x; m1y += nv1.y; m1z += nv1.z; m1w += nv1.w;
            }
            if (tap_out) {
                float* dst0 = tap_out + size_t(row) * size_t(tap_stride) + size_t(tid) * 8u;
                if ((reinterpret_cast<uintptr_t>(dst0) & 15u) == 0u) {
                    reinterpret_cast<float4*>(dst0)[0] = make_float4(m0x * inv_hc, m0y * inv_hc, m0z * inv_hc, m0w * inv_hc);
                    reinterpret_cast<float4*>(dst0)[1] = make_float4(m1x * inv_hc, m1y * inv_hc, m1z * inv_hc, m1w * inv_hc);
                } else {
                    dst0[0] = m0x * inv_hc; dst0[1] = m0y * inv_hc; dst0[2] = m0z * inv_hc; dst0[3] = m0w * inv_hc;
                    dst0[4] = m1x * inv_hc; dst0[5] = m1y * inv_hc; dst0[6] = m1z * inv_hc; dst0[7] = m1w * inv_hc;
                }
            }
        }
    }
    __syncthreads();
    if (tid == 0) {
        if (n_ctas == 1) {
            *local_seq = seq;
        } else if (atomicAdd(local_done_cnt, 1u) == uint32_t(n_ctas - 1)) {
            *local_done_cnt = 0u;
            *local_seq = seq;
        }
    }
}

bool sym_tp2_allreduce_f32_inplace(int rank, float* buf, int rows, int dim, void* stream) noexcept {
    const int rg = sym_tp2_rocm_ar_rowgroup();
    const unsigned n_ctas = unsigned((rows + rg - 1) / rg);
    sym_tp2_allreduce_perrow_fp16_kernel<<<n_ctas, 256u>>>(buf, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, dim >> 3, rows, rg);
    return true;
}

bool sym_tp2_moe_combine_allreduce_gr_write(int rank, float* r_io, int n_embd, int n_used, int hc, int rows, void* stream) noexcept {
    const int rg = sym_tp2_rocm_ar_rowgroup();
    const unsigned n_ctas = unsigned((rows + rg - 1) / rg);
    sym_tp2_moe_combine_ar_gr_write_perrow_fp16_kernel<<<n_ctas, 256u>>>(r_io, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 0, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, n_embd, n_used, hc, rows, rg);
    return true;
}
#endif
"""


def audit_all_static(src: str) -> List[Finding]:
    return (
        audit_r1_wait_flag_backoff(src)
        + audit_r2_ld_vol_u4_global(src)
        + audit_r3_perrow_lean_and_rowgroup(src)
    )


# ============================================================================
# Unittest Suite
# ============================================================================

class TestWaveR13ATp2ArLean(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.src = SRC_SYM_TP2.read_text()

    def test_01_r1_wait_backoff_relaxed_spin_and_acquire_exit(self) -> None:
        """{R1}: Relaxed spin loop + throttled wall_clock64 + post-loop acquire & fence + MUSA isolation."""
        findings = audit_r1_wait_flag_backoff(self.src)
        self.assertEqual(
            findings,
            [],
            "R1 contract violations:\n" + "\n".join(f"  - [{f.rule}] {f.detail}" for f in findings),
        )

    def test_02_r2_ld_vol_u4_global_addrspace(self) -> None:
        """{R2}: 128-bit const volatile vec128 load with AMDGPU global address_space(1) & MUSA isolation."""
        findings = audit_r2_ld_vol_u4_global(self.src)
        self.assertEqual(
            findings,
            [],
            "R2 contract violations:\n" + "\n".join(f"  - [{f.rule}] {f.detail}" for f in findings),
        )

    def test_03_r3_perrow_lean_fences_and_rowgroup_env_probe(self) -> None:
        """{R1, R3}: Lean <=2 fences in Per-Row kernels + live g++ fail-closed HERD_ROCM_SYM_TP2_AR_ROWGROUP probe."""
        findings = audit_r3_perrow_lean_and_rowgroup(self.src)
        self.assertEqual(
            findings,
            [],
            "R3 static contract violations:\n" + "\n".join(f"  - [{f.rule}] {f.detail}" for f in findings),
        )
        obs, errs = run_live_rowgroup_env_probe(self.src)
        self.assertEqual(
            errs,
            [],
            f"R3 live g++ env probe failed (observed={obs}):\n" + "\n".join(errs),
        )
        self.assertEqual(len(obs), 13)

    def test_04_r4_live_dual_rank_cpp20_exec_and_cct(self) -> None:
        """{R1, R2, R3, R4}: Live 256T dual-rank ASan+UBSan execution across Algorithm G CCT matrix."""
        ok, msg = build_and_run_live_dual_rank_cpp20(self.src)
        self.assertTrue(ok, f"R4 live dual-rank C++20 execution failed:\n{msg}")

    def test_05_r5_live_gfx1030_isa_gates(self) -> None:
        """{R1, R2, R3, R5}: Live hipcc gfx1030 ISA gates (flat==0, gl_inv<=8, spin_loop gl_inv==0, global_load_dwordx4 glc)."""
        stats, err = compile_gfx1030_isa(SRC_SYM_TP2)
        self.assertEqual(err, "", f"R5 hipcc compilation failed: {err}")

        def _find_kernel(substr: str) -> List[KernelIsaStats]:
            return [st for nm, st in stats.items() if substr in nm]

        ar_ks = _find_kernel(K_AR_PERROW)
        comb_ks = _find_kernel(K_COMB_PERROW)
        self.assertTrue(ar_ks, f"R5: {K_AR_PERROW} not found in gfx1030 ISA")
        self.assertTrue(comb_ks, f"R5: {K_COMB_PERROW} not found in gfx1030 ISA")

        # Also check any dedicated rowgroup kernels
        extra_rg_ks = [
            st for nm, st in stats.items()
            if re.search(r"sym_tp2_(?:allreduce|moe_combine)\w*(?:rowgroup|row_group|grp|rg)\w*_kernel", nm)
            and K_AR_PERROW not in nm
            and K_COMB_PERROW not in nm
        ]

        failures: List[str] = []
        for group_tag, klist, vgpr_lim in (
            ("AR_PERROW", ar_ks, 32),
            ("COMB_PERROW", comb_ks, 48),
            ("RG_EXTRA", extra_rg_ks, 48),
        ):
            for st in klist:
                tot_gl_inv = st.gl0_inv + st.gl1_inv
                if st.vgpr > vgpr_lim:
                    failures.append(f"[{group_tag}] {st.name}: vgpr={st.vgpr} > {vgpr_lim}")
                if st.vgpr_spill != 0 or st.sgpr_spill != 0:
                    failures.append(f"[{group_tag}] {st.name}: spill={st.vgpr_spill}/{st.sgpr_spill} != 0")
                if st.priv != 0:
                    failures.append(f"[{group_tag}] {st.name}: priv={st.priv} != 0")
                if st.lds != 0:
                    failures.append(f"[{group_tag}] {st.name}: lds={st.lds} != 0")
                if st.flat_all != 0 or st.flat_load_dwordx4 != 0:
                    failures.append(
                        f"[{group_tag}] {st.name}: flat_all={st.flat_all} flat_load_dwordx4={st.flat_load_dwordx4} (expected 0)"
                    )
                if st.global_load_dwordx4_glc < 1:
                    failures.append(
                        f"[{group_tag}] {st.name}: global_load_dwordx4_glc={st.global_load_dwordx4_glc} < 1"
                    )
                # Exact AMDGPU gfx1030 lower bound under R3A+R11A+R13A invariants:
                # 3*__syncthreads() (3 gl0) + push __threadfence_system() (1 gl1 + 1 gl0)
                # + post-wait ACQUIRE load (1 gl1 + 1 gl0) + post-wait __threadfence_system() (1 gl1 + 1 gl0) = 9
                # (down from 15 pre-R13A, with 0 inside spin loop).
                if tot_gl_inv > 9:
                    failures.append(
                        f"[{group_tag}] {st.name}: buffer_gl0_inv({st.gl0_inv}) + buffer_gl1_inv({st.gl1_inv}) = {tot_gl_inv} > 9"
                    )
                if st.s_sleep_cnt < 1:
                    failures.append(f"[{group_tag}] {st.name}: missing s_sleep spin backoff in ISA")
                if st.spin_loop_gl_inv != 0:
                    preview = "\n    ".join(st.spin_loop_lines[:20])
                    failures.append(
                        f"[{group_tag}] {st.name}: spin loop contains {st.spin_loop_gl_inv} buffer_gl[01]_inv (expected 0):\n    {preview}"
                    )
                if st.atomic_add < 1:
                    failures.append(f"[{group_tag}] {st.name}: global_atomic_add={st.atomic_add} < 1")
                if st.s_barrier < 3:
                    failures.append(f"[{group_tag}] {st.name}: s_barrier={st.s_barrier} < 3")

        self.assertEqual(failures, [], "R5 gfx1030 ISA gate failures:\n" + "\n".join(failures))

    def test_06_r6_adversarial_14_mutant_kill_matrix(self) -> None:
        """{R1..R6}: 0 false positives on clean fixture + 14/14 mutant kills (10 static + 4 live 256T)."""
        # 1. Clean synthetic fixture MUST have 0 static findings, pass live env probe, AND pass live dual-rank 256T!
        clean_findings = audit_all_static(CLEAN_SYNTHETIC_FIXTURE)
        self.assertEqual(
            clean_findings,
            [],
            "Clean fixture had false positives:\n" + "\n".join(f"  - {f}" for f in clean_findings),
        )
        obs, env_errs = run_live_rowgroup_env_probe(CLEAN_SYNTHETIC_FIXTURE)
        self.assertEqual(env_errs, [], f"Clean fixture env probe failed: {env_errs} (obs={obs})")
        live_ok, live_msg = build_and_run_live_dual_rank_cpp20(CLEAN_SYNTHETIC_FIXTURE)
        self.assertTrue(live_ok, f"Clean fixture live dual-rank 256T failed:\n{live_msg}")

        # 2. 10 static contract mutants (M01..M10)
        static_mutants: List[Tuple[str, Callable[[str], str], str]] = [
            (
                "M01_SPIN_REGRESS_ACQUIRE",
                lambda s: s.replace("while (sym_tp2_load_flag_rlx(flag_ptr) < target_seq)",
                                    "while (sym_tp2_load_flag_acq(flag_ptr) < target_seq)", 1),
                "R1_SPIN_CONTAINS_ACQUIRE",
            ),
            (
                "M02_DROP_POST_LOOP_ACQUIRE",
                lambda s: s.replace("(void)sym_tp2_load_flag_acq(flag_ptr);", "", 1),
                "R1_POST_LOOP_ACQUIRE_MISSING",
            ),
            (
                "M03_DROP_POST_LOOP_FENCE",
                lambda s: s.replace("(void)sym_tp2_load_flag_acq(flag_ptr);\n    __threadfence_system();",
                                    "(void)sym_tp2_load_flag_acq(flag_ptr);", 1),
                "R1_POST_LOOP_FENCE_MISSING",
            ),
            (
                "M04_UNTHROTTLED_WALLCLOCK",
                lambda s: s.replace("if ((++spin & 15u) == 0u) {", "if (true) {", 1),
                "R1_SPIN_WALLCLOCK_UNTHROTTLED",
            ),
            (
                "M05_DROP_GLOBAL_ADDRSPACE1",
                lambda s: s.replace(
                    "typedef sym_tp2_u32x4 __attribute__((address_space(1))) sym_tp2_u32x4_global;",
                    "typedef sym_tp2_u32x4 sym_tp2_u32x4_global;",
                    1,
                ),
                "R2_LD_VOL_U4_NOT_GLOBAL_AS1",
            ),
            (
                "M06_LD_VOL_SCALAR_FALLBACK",
                lambda s: s.replace(
                    "const sym_tp2_u32x4 v = *reinterpret_cast<const volatile sym_tp2_u32x4_global*>(ptr);",
                    "const volatile uint32_t* p = reinterpret_cast<const volatile uint32_t*>(ptr); uint32_t v[4] = {p[0], p[1], p[2], p[3]};",
                    1,
                ),
                "R2_LD_VOL_U4_SCALAR_FALLBACK",
            ),
            (
                "M07_KEEP_REDUNDANT_3_FENCES",
                lambda s: s.replace(
                    "sym_tp2_store_flag_rel(pf, seq);\n        sym_tp2_wait_flag_backoff(lf, seq);",
                    "__threadfence_system();\n        sym_tp2_store_flag_rel(pf, seq);\n        __threadfence_system();\n        sym_tp2_wait_flag_backoff(lf, seq);",
                    1,
                ),
                "R3_REDUNDANT_FENCES",
            ),
            (
                "M08_DROP_POST_WAIT_BARRIER",
                lambda s: s.replace(
                    "sym_tp2_wait_flag_backoff(lf, seq);\n    }\n    __syncthreads();",
                    "sym_tp2_wait_flag_backoff(lf, seq);\n    }\n",
                    1,
                ),
                "R3_NO_POST_WAIT_BARRIER",
            ),
            (
                "M09_ENV_ROWGROUP_NO_ABORT",
                lambda s: s.replace(
                    'std::fprintf(stderr, "[herd-sym-tp2] FATAL: invalid HERD_ROCM_SYM_TP2_AR_ROWGROUP=\'%s\'\\n", v);\n    std::abort();',
                    "return 1;",
                    1,
                ),
                "R3_ENV_ROWGROUP_NOT_FAILCLOSED",
            ),
            (
                "M10_RG_LAST_CTA_USES_ROWS_MINUS_1",
                lambda s: s.replace("atomicAdd(local_done_cnt, 1u) == uint32_t(n_ctas - 1)",
                                    "atomicAdd(local_done_cnt, 1u) == uint32_t(rows - 1)", 1),
                "R3_RG_LAST_CTA_USES_ROWS_NOT_NCTAS",
            ),
        ]

        survived: List[str] = []
        for mname, mut, expected_rule in static_mutants:
            msrc = mut(CLEAN_SYNTHETIC_FIXTURE)
            self.assertNotEqual(msrc, CLEAN_SYNTHETIC_FIXTURE, f"Mutant {mname} failed to mutate fixture!")
            mf = audit_all_static(msrc)
            rules = {f.rule for f in mf}
            if expected_rule not in rules:
                survived.append(f"{mname}: expected {expected_rule}, got {sorted(rules)}")

        # 3. 4 live 256T dual-rank runtime mutants (M11..M14) executed against CLEAN_SYNTHETIC_FIXTURE!
        live_mutants: List[Tuple[str, Callable[[str], str]]] = [
            (
                "M11_LIVE_LAST_CTA_ROWS_MINUS_1",
                lambda c: c.replace("atomicAdd(local_done_cnt, 1u) == uint32_t(n_ctas - 1)",
                                    "atomicAdd(local_done_cnt, 1u) == uint32_t(rows - 1)", 1),
            ),
            (
                "M12_LIVE_MISSING_DONE_CNT_RESET",
                lambda c: c.replace("*local_done_cnt = 0u;", "", 1),
            ),
            (
                "M13_LIVE_DROP_EID_GUARD_0_X_NAN",
                lambda c: c.replace("if (eid >= 0) {", "if (true) {", 1),
            ),
            (
                "M14_LIVE_TAIL_ROW_OOB_WRITE",
                lambda c: c.replace(
                    "const int rc = (row0 + row_group <= rows) ? row_group : (rows - row0);",
                    "const int rc = row_group;",
                    1,
                ),
            ),
        ]
        for mname, mut in live_mutants:
            ok_m, msg_m = build_and_run_live_dual_rank_cpp20(CLEAN_SYNTHETIC_FIXTURE, mutate_fn=mut)
            if ok_m:
                survived.append(f"{mname}: SURVIVED live dual-rank 256T test ({msg_m})")

        self.assertEqual(survived, [], "Mutant kill matrix failures:\n" + "\n".join(survived))


if __name__ == "__main__":
    unittest.main(verbosity=2)
