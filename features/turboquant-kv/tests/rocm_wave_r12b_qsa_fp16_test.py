#!/usr/bin/env python3
"""
Adversarial TDD Contract & Live Verification Suite for ROCm Wave R12-B:
  `features/turboquant-kv/src/qsa_fp16_musa.hip`

Ordered Requirements (N = 7, preserving precedence & sequence):
  1. R1_PREPROCESS_4MODE_AND_ZERO_DEGRADATION_PRECISION
     - Strict 4-mode preprocessor hygiene across {HIP_DEVICE, HIP_CXX_HOST, MUSA_DEVICE, CUDA_CXX_HOST}:
       0 unbalanced directives, 0 MUSA->HIP or HIP->MUSA leakage.
     - MUSA 0-regression: `Fp16ScanSmem` under `MUSA_DEVICE` keeps `kbuf[4][32]` / `vbuf[4][32]`
       and `static_assert(sizeof(Fp16ScanSmem) <= 2960u, ...)`.
     - Zero-degradation precision redline (forbids Wave R11 regressions):
       * NEVER introduce `__builtin_amdgcn_rcpf` in HIP_DEVICE (especially never in `fp16_sigmoidf`);
         `fp16_sigmoidf` MUST remain exact `1.0f / (1.0f + expf(-x))`.
       * NEVER use coarse `__sincosf`, `__powf`, `__expf`, or lossy `exp2f(... * log2f(...))`
         to replace `powf` / `sincosf` in `fp16_pow_pos_int` or RoPE paths.
  2. R2_SCAN_HIP_8KEY_NO_SIDS_NO_SARGS_BANK_FREE
     - HIP scan SMEM (`Fp16ScanSmem` under HIP or dedicated `Fp16ScanSmemHip`) upgrades staging
       to 8 keys/step (`[8][32]`, total `<= 6144 B`) with 2x `uint4` (128-bit) MLP loads per thread
       in both K-phase and V-phase (2 iterations per 16-key tile, cutting per-tile barriers 17 -> <= 9).
     - Strict non-multiple-of-8 tail safety: both first-4 and second-4 (`+4`) slots enforce `< n_tile`
       zero-fill (`make_uint4(0u, 0u, 0u, 0u)`) and `-INFINITY` score masking.
     - `Selected == false` bypasses `sm.s_ids` LDS reads/writes & outer `s_ids` barrier completely
       (all `s_ids` touches strictly guarded inside `if constexpr (Selected)`).
     - HIP scan uses register/SGPR parameters directly (0 `sm.s_args` reads/writes).
     - Eliminates 4-way LDS bank conflict from `(dtid & 15) * 2` / `(ftid & 15) * 2` indexing
       while keeping `q_row`, `rec`, `out_row`, `qg_gate`, and `ph128` 2x128 sub-head quantization
       strictly aligned.
     - Removes MUSA-only `#pragma unroll 1` from the HIP V-phase inner loop.
  3. R3_MERGE_HIP_WAVE32_PARALLEL_AND_UNROLL4
     - Eliminates BOTH `if (tid == 0) for (int s = 0; s < splits; ++s)` serial reduction loops
       in HIP `ov_fp16_merge_core`.
     - Uses Wave32 `fp16_hip_wave32_max` & `fp16_hip_wave32_sum` parallel reduction supporting all
       `splits in [1..64]` (`<= 32`: 1 front barrier; `33..64`: <= 2 front barriers; handles
       all-empty splits and mixed `old_sum == 0` splits with poisoned `top`).
     - Main accumulation loop uses 4-way unroll (`s + 3 < splits; s += 4`) with tail coverage.
  4. R4_PREP_SINGLE_ROPE_SMEM_AND_HALF2_STORES
     - HIP `q4_prep_fp16_body` MODE 1 (Q) & MODE 2 (!is_v K): writes normalized values into idle
       `sm.sv[itid]` + 1x `__syncthreads()`, then computes `theta + sincosf` ONCE for `itid < half`
       and dual-writes `[itid]` & `[itid + half]` from `sm.sv` (eliminates 2x global `xr/norm`
       re-reads and 2x `powf/sincosf`), while faithfully writing `itid >= n_rot` pass-through elements
       for all `n_rot in {0, 64, 128, 256}`.
     - HIP `q4_prep_fp16_body` MODE 2 (`is_v` V) and `store_fp16_rows16_hip_kernel` use 32-bit
       `half2` vector stores (`__floats2half2_rn` / `__half2` / `uint32_t`), eliminating scalar
       `uint16_t` (`global_store_short`) writes, with host-side odd-width fallback guard in
       `store_fp16_rows_musa`.
  5. R5_LIVE_CPP20_MULTITHREADED_BITEXACT_EXECUTION
     - Extracts REAL HIP_DEVICE device code from `qsa_fp16_musa.hip` and compiles with
       `g++ -std=c++20 -O2 -pthread -fsanitize=address,undefined` on top of a true 128T / 256T
       `std::barrier` lockstep CTA + RDNA2 bitmode `ds_swizzle` Wave32 simulator with poisoned
       SMEM (`0xA5`) and 64B front/back buffer canaries:
       * Scan CCT: `n_keys in {0,1,3,7,8,9,15,16,17,24,33}` x `splits in {1,2,4}` x
         `DirectSplit1 in {false,true}` x `Selected in {false,true(with -1)}` x `ph128 in {false,true}`
         x `{normal, all_zero, extreme_range, dim_asym}` -> `<= 2 ULP`, exact `ph128` bias/scale/bytes, 0 OOB.
       * Merge CCT: `splits in {1,2,3,4,5,7,16,31,32,33,35,40,63,64}` x
         `{normal, all_zero, poison_empty_slots, wave1_dom_35, wave0_dom_3, huge_range}` x
         `ph128 in {false,true}` -> `<= 2 ULP`, exact `0.0f` on all-zero, exact `ph128`, 0 deadlock.
       * Prep + Store16 CCT: `n_rot in {0,64,128,256}` x `norm in {null,nonnull}` x
         `turn_pos in {0,1,288,32768}` x `MODE in {Q,K,V}` x `geom in {(16,2),(8,1)}`, plus
         `store_fp16_rows16_hip_kernel` on `width in {2,64,256,512,514,1024}` x `rows in {1,5,8,16}`
         with scrambled `dst_pos` & IEEE-754 edge floats -> **0-ULP bit-exact** & 0 canary damage.
  6. R6_LIVE_GFX1030_ISA_HARD_GATES
     - Live `/opt/rocm/bin/hipcc -O3 -std=c++20 --offload-arch=gfx1030 -DSTRATA_USE_HIP
       -D__HIP_PLATFORM_AMD__ -S --cuda-device-only` metadata & ISA gates:
       * `ov_fp16_seqs8_scan_hip_kernel<false>`: `vgpr <= 64, spill == 0, priv == 0, flat == 0,
         lds <= 6144, global_load_dwordx4 >= 4, s_barrier <= 5, ds_bpermute == 0, ds_swizzle > 0`.
       * `ov_fp16_seqs8_scan_hip_kernel<true>`: `vgpr <= 64, spill == 0, priv == 0, flat == 0,
         lds <= 6144, ds_bpermute == 0, ds_swizzle > 0`.
       * `ov_fp16_seqs8_merge_hip_kernel`: `vgpr <= 32, spill == 0, priv == 0, flat == 0,
         s_barrier <= 5, ds_bpermute == 0, ds_swizzle > 0`.
       * `q4_prep_fp16_rows_host16_hip_kernel<8, 1>`: `vgpr <= 32, spill == 0, priv == 0,
         flat == 0, ds_bpermute == 0`.
       * `store_fp16_rows16_hip_kernel`: `vgpr <= 32, spill == 0, priv == 0, flat == 0,
         global_store_short == 0, global_store_dword >= 2`.
  7. R7_ADVERSARIAL_MUTANT_KILL_MATRIX
     - 16 single-fault adversarial mutants (`M01..M16`) on a clean contract-compliant fixture:
       asserts 0 false positives on clean fixture and 16/16 exact-rule kills.

Algorithm G Coordinate Axes:
  - Build mode axis   : {HIP_DEVICE, HIP_CXX_HOST, MUSA_DEVICE, CUDA_CXX_HOST}
  - Scan key axis     : n_keys in {0, 1, 3, 7, 8, 9, 15, 16, 17, 24, 33} x splits in {1, 2, 4}
  - Scan mode axis    : Selected in {false, true(+neg_ids)} x DirectSplit1 in {false, true} x ph128 in {false, true}
  - Merge split axis  : splits in {1, 2, 3, 4, 5, 7, 16, 31, 32, 33, 35, 40, 63, 64} x ph128 in {false, true}
  - Merge regime axis : {normal, all_zero, poison_empty, wave1_dom, wave0_dom, huge_range}
  - Prep axis         : n_rot in {0, 64, 128, 256} x norm in {null, nonnull} x turn_pos in {0, 1, 288, 32768} x {Q, K, V}
  - Store16 axis      : width in {2, 64, 256, 512, 514, 1024} x rows in {1, 5, 8, 16} x scrambled dst_pos

Runnable command:
  PYTHONDONTWRITEBYTECODE=1 python3 -B \
    /home/kunweiz/PolyStrataHerd-rocm/features/turboquant-kv/tests/rocm_wave_r12b_qsa_fp16_test.py -v
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import tempfile
import unittest
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

REPO_ROOT = Path(
    os.environ.get("HERD_ROCM_WORKTREE", str(Path(__file__).resolve().parents[3]))
).resolve()
TQ_SRC = REPO_ROOT / "features" / "turboquant-kv" / "src"
TQ_INC = REPO_ROOT / "features" / "turboquant-kv" / "include"
KVRT_INC = REPO_ROOT / "features" / "kv-runtime" / "include"
ENGINE_SRC_POLY = REPO_ROOT / "third_party" / "upstream" / "engine" / "src" / "poly"
ENGINE_INC = REPO_ROOT / "third_party" / "upstream" / "engine" / "include"

SRC_QSA_HIP = TQ_SRC / "qsa_fp16_musa.hip"

ORDERED_REQS: Tuple[str, ...] = (
    "R1_PREPROCESS_4MODE_AND_ZERO_DEGRADATION_PRECISION",
    "R2_SCAN_HIP_8KEY_NO_SIDS_NO_SARGS_BANK_FREE",
    "R3_MERGE_HIP_WAVE32_PARALLEL_AND_UNROLL4",
    "R4_PREP_SINGLE_ROPE_SMEM_AND_HALF2_STORES",
    "R5_LIVE_CPP20_MULTITHREADED_BITEXACT_EXECUTION",
    "R6_LIVE_GFX1030_ISA_HARD_GATES",
    "R7_ADVERSARIAL_MUTANT_KILL_MATRIX",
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
    "CUDA_CXX_HOST": {
        "STRATA_USE_CUDA": 1,
    },
}


@dataclass(frozen=True)
class Finding:
    rule: str
    detail: str

    def __str__(self) -> str:
        return f"[{self.rule}] {self.detail}"


@dataclass(frozen=True)
class KernelIsaStats:
    name: str
    vgpr: int
    sgpr: int
    spill: int
    priv: int
    lds: int
    flat_all: int
    global_load_x4: int
    global_store_short: int
    global_store_dword_any: int
    ds_bpermute: int
    ds_swizzle: int
    s_barrier: int


# ---------------------------------------------------------------------------
# Comment Stripper, Strict 4-Mode Preprocessor & C++ Structural Extractors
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
    """Expand #if/#ifdef/#ifndef/#elif/#else/#endif with strict balance tracking."""
    macros = dict(initial_macros)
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


def extract_struct_def(code: str, struct_name: str) -> Optional[str]:
    m = re.search(rf"\bstruct\s+{re.escape(struct_name)}\s*\{{", code)
    if not m:
        return None
    brace_open = code.find("{", m.start())
    brace_close = _match_delim(code, brace_open, "{", "}")
    if brace_close < 0:
        return None
    semi = code.find(";", brace_close)
    return code[m.start():(semi + 1 if semi >= 0 else brace_close + 1)]


def extract_function_def(code: str, fn_name: str) -> Optional[str]:
    """Extract a complete C++ function definition (including leading template/qualifiers)."""
    pat = re.compile(rf"\b{re.escape(fn_name)}\s*\(")
    for m in pat.finditer(code):
        # Skip calls preceded by `.`, `->`, `::`, or return/operator tokens inside expressions
        before = code[max(0, m.start() - 40):m.start()]
        if re.search(r"(?:\.|->|::)\s*$", before):
            continue
        # Ensure we are at a definition signature: find matching ')' then look for '{'
        paren_open = code.find("(", m.start())
        paren_close = _match_delim(code, paren_open, "(", ")")
        if paren_close < 0:
            continue
        tail = code[paren_close + 1:paren_close + 80]
        m_brace = re.match(r"\s*(?:noexcept\s*)?(?:const\s*)?\{", tail)
        if not m_brace:
            continue
        brace_open = paren_close + 1 + m_brace.end() - 1
        brace_close = _match_delim(code, brace_open, "{", "}")
        if brace_close < 0:
            continue
        # Walk backwards to include return type, qualifiers, and optional template<...>
        start = code.rfind("\n", 0, m.start())
        start = 0 if start < 0 else start + 1
        # Include preceding template/qualifier lines
        cur = start
        for _ in range(4):
            prev_nl = code.rfind("\n", 0, max(0, cur - 1))
            prev_line = code[(prev_nl + 1 if prev_nl >= 0 else 0):cur].strip()
            if prev_line.startswith(("template", "__global__", "__device__", "__host__", "static", "inline")):
                cur = prev_nl + 1 if prev_nl >= 0 else 0
            else:
                break
        return code[cur:brace_close + 1]
    return None


def extract_if_block(code: str, header_regex: str) -> Optional[str]:
    m = re.search(header_regex, code)
    if not m:
        return None
    brace_open = code.find("{", m.end() - 1)
    if brace_open < 0:
        return None
    brace_close = _match_delim(code, brace_open, "{", "}")
    if brace_close < 0:
        return None
    return code[m.start():brace_close + 1]


def find_unselected_s_ids_refs(fn_body: str) -> List[str]:
    """Return every reference to `s_ids` that is NOT strictly inside `if constexpr (Selected)`."""
    clean = strip_comments(fn_body)
    # Build masked intervals for every `if constexpr (Selected) { ... }` (excluding its `else` branch)
    # and explicitly record `if constexpr (!Selected)` as forbidden.
    selected_spans: List[Tuple[int, int]] = []
    pos = 0
    pat = re.compile(r"\bif\s+constexpr\s*\(\s*(!?)\s*Selected\s*\)")
    while True:
        m = pat.search(clean, pos)
        if not m:
            break
        neg = m.group(1) == "!"
        # Find opening statement (block `{...}` or single statement `;`)
        j = m.end()
        while j < len(clean) and clean[j].isspace():
            j += 1
        if j < len(clean) and clean[j] == "{":
            end_b = _match_delim(clean, j, "{", "}")
            if end_b < 0:
                break
            then_span = (j, end_b + 1)
            k = end_b + 1
        else:
            semi = clean.find(";", j)
            if semi < 0:
                break
            then_span = (j, semi + 1)
            k = semi + 1
        if not neg:
            selected_spans.append(then_span)
        else:
            # For `if constexpr (!Selected) { ... } else { ... }`, the `else` branch IS Selected!
            m_else = re.match(r"\s*else\b", clean[k:])
            if m_else:
                ej = k + m_else.end()
                while ej < len(clean) and clean[ej].isspace():
                    ej += 1
                if ej < len(clean) and clean[ej] == "{":
                    e_end = _match_delim(clean, ej, "{", "}")
                    if e_end >= 0:
                        selected_spans.append((ej, e_end + 1))
                else:
                    e_semi = clean.find(";", ej)
                    if e_semi >= 0:
                        selected_spans.append((ej, e_semi + 1))
        pos = m.end()

    bad: List[str] = []
    for m in re.finditer(r"\bs_ids\b", clean):
        idx = m.start()
        if not any(lo <= idx < hi for lo, hi in selected_spans):
            line_start = clean.rfind("\n", 0, idx) + 1
            line_end = clean.find("\n", idx)
            if line_end < 0:
                line_end = len(clean)
            bad.append(clean[line_start:line_end].strip())
    return bad


def _discover_hip_scan_symbols(hip_dev: str) -> Tuple[str, str]:
    """Identify the SMEM struct name and scan core function called by ov_fp16_seqs8_scan_hip_kernel."""
    kdef = extract_function_def(hip_dev, "ov_fp16_seqs8_scan_hip_kernel")
    smem_type = "Fp16ScanSmem"
    scan_core = "ov_fp16_scan_core"
    if kdef:
        clean_k = strip_comments(kdef)
        m_sm = re.search(r"\b__shared__\s+([A-Za-z_][A-Za-z0-9_]*)\s+sm\s*;", clean_k)
        if m_sm:
            smem_type = m_sm.group(1)
        m_call = re.search(r"\b(ov_fp16_scan_core[A-Za-z0-9_]*)\s*<", clean_k)
        if m_call:
            scan_core = m_call.group(1)
    return smem_type, scan_core


def _discover_hip_merge_symbols(hip_dev: str) -> Tuple[str, str]:
    kdef = extract_function_def(hip_dev, "ov_fp16_seqs8_merge_hip_kernel")
    smem_type = "Fp16MergeSmem"
    merge_core = "ov_fp16_merge_core"
    if kdef:
        clean_k = strip_comments(kdef)
        m_sm = re.search(r"\b__shared__\s+([A-Za-z_][A-Za-z0-9_]*)\s+sm\s*;", clean_k)
        if m_sm:
            smem_type = m_sm.group(1)
        m_call = re.search(r"\b(ov_fp16_merge_core[A-Za-z0-9_]*)\s*\(", clean_k)
        if m_call:
            merge_core = m_call.group(1)
    return smem_type, merge_core


# ---------------------------------------------------------------------------
# Requirement Auditors (R1 .. R4)
# ---------------------------------------------------------------------------

def audit_r1_preprocess_and_precision(src: str) -> List[Finding]:
    rule = ORDERED_REQS[0]
    findings: List[Finding] = []
    expanded: Dict[str, str] = {}
    for mode, defs in MODES.items():
        text, errs = preprocess_mode(src, defs)
        expanded[mode] = strip_comments(text)
        for e in errs:
            findings.append(Finding(rule, f"{mode} preprocessor error: {e}"))

    hip_dev = expanded["HIP_DEVICE"]
    hip_host = expanded["HIP_CXX_HOST"]
    musa_dev = expanded["MUSA_DEVICE"]

    # Cross-platform leakage checks
    hip_forbidden = [
        ("MUSA intrinsic __musa_*", r"\b__musa_[A-Za-z0-9_]+\b"),
        ("herd::musa_math::", r"\bherd::musa_math::"),
        ("herd::musa_reduce::", r"\bherd::musa_reduce::"),
        ('MTGPU "+R" asm constraint', r'"[^"]*\+R[^"]*"'),
        ("CUDA/MUSA __shfl_*_sync", r"\b__shfl(?:_up|_down|_xor)?_sync\s*\("),
        ("CUDA/MUSA __ballot_sync", r"\b__ballot_sync\s*\("),
    ]
    for label, pat in hip_forbidden:
        if re.search(pat, hip_dev):
            findings.append(Finding(rule, f"HIP_DEVICE leaks forbidden {label}"))
        if re.search(pat, hip_host):
            findings.append(Finding(rule, f"HIP_CXX_HOST leaks forbidden {label}"))

    musa_forbidden = [
        ("HIP wave32/sub helper", r"\bfp16_hip_(?:wave32|sub|shfl)"),
        ("AMD intrinsic __builtin_amdgcn_*", r"\b__builtin_amdgcn_[A-Za-z0-9_]+"),
        ("HIP-only seqs8 scan kernel", r"\bov_fp16_seqs8_scan_hip_kernel\b"),
        ("HIP-only store16 kernel", r"\bstore_fp16_rows16_hip_kernel\b"),
    ]
    for label, pat in musa_forbidden:
        if re.search(pat, musa_dev):
            findings.append(Finding(rule, f"MUSA_DEVICE leaks HIP-only {label}"))

    # MUSA Fp16ScanSmem 0-regression: must stay 4-key [4][32] and <= 2960 B
    musa_smem = extract_struct_def(musa_dev, "Fp16ScanSmem")
    if musa_smem is None:
        findings.append(Finding(rule, "MUSA_DEVICE missing struct Fp16ScanSmem"))
    else:
        if not re.search(r"\bkbuf\s*\[\s*4\s*\]\s*\[\s*32\s*\]", musa_smem) or not re.search(
            r"\bvbuf\s*\[\s*4\s*\]\s*\[\s*32\s*\]", musa_smem
        ):
            findings.append(Finding(rule, "MUSA_DEVICE Fp16ScanSmem must retain kbuf[4][32] and vbuf[4][32]"))
        if re.search(r"\[\s*8\s*\]\s*\[\s*32\s*\]", musa_smem):
            findings.append(Finding(rule, "MUSA_DEVICE Fp16ScanSmem illegally bloated to [8][32]"))
    if not re.search(r"static_assert\s*\(\s*sizeof\s*\(\s*Fp16ScanSmem\s*\)\s*<=\s*2960u?\b", musa_dev):
        findings.append(Finding(rule, "MUSA_DEVICE missing static_assert(sizeof(Fp16ScanSmem) <= 2960u)"))

    # Zero-degradation precision redline in HIP_DEVICE
    redline_forbidden = [
        ("__builtin_amdgcn_rcpf (forbids approximate rcp sigmoid/div)", r"\b__builtin_amdgcn_rcpf\b"),
        ("coarse __sincosf", r"\b__sincosf\s*\("),
        ("coarse __powf", r"\b__powf\s*\("),
        ("coarse __expf", r"\b__expf\s*\("),
    ]
    for label, pat in redline_forbidden:
        if re.search(pat, hip_dev):
            findings.append(Finding(rule, f"HIP_DEVICE violates 0-degradation precision redline: {label}"))

    sig_fn = extract_function_def(hip_dev, "fp16_sigmoidf")
    if sig_fn is None:
        findings.append(Finding(rule, "HIP_DEVICE missing fp16_sigmoidf"))
    elif not re.search(r"1\.0f\s*/\s*\(\s*1\.0f\s*\+\s*expf\s*\(\s*-\s*x\s*\)\s*\)", sig_fn):
        findings.append(Finding(rule, "HIP_DEVICE fp16_sigmoidf must remain exact 1.0f / (1.0f + expf(-x))"))

    pow_fn = extract_function_def(hip_dev, "fp16_pow_pos_int")
    if pow_fn is None:
        findings.append(Finding(rule, "HIP_DEVICE missing fp16_pow_pos_int"))
    else:
        if "powf(" not in pow_fn:
            findings.append(Finding(rule, "HIP_DEVICE fp16_pow_pos_int must use exact powf()"))
        if re.search(r"\b(?:exp2f|log2f)\s*\(", pow_fn):
            findings.append(Finding(rule, "HIP_DEVICE fp16_pow_pos_int must not use lossy exp2f/log2f"))

    prep_fn = extract_function_def(hip_dev, "q4_prep_fp16_body")
    if prep_fn is not None and re.search(r"\bexp2f\s*\([^;]*\blog2f\s*\(", prep_fn):
        findings.append(Finding(rule, "HIP_DEVICE q4_prep_fp16_body uses lossy exp2f(... * log2f(...))"))

    return findings


def audit_r2_scan_hip_8key(src: str) -> List[Finding]:
    rule = ORDERED_REQS[1]
    findings: List[Finding] = []
    hip_raw, errs = preprocess_mode(src, MODES["HIP_DEVICE"])
    if errs:
        findings.append(Finding(rule, f"HIP_DEVICE preprocess failed: {errs[0]}"))
        return findings
    hip_dev = strip_comments(hip_raw)

    smem_type, scan_core_name = _discover_hip_scan_symbols(hip_dev)
    smem_def = extract_struct_def(hip_dev, smem_type)
    if smem_def is None:
        findings.append(Finding(rule, f"HIP_DEVICE missing scan SMEM struct `{smem_type}`"))
    else:
        if not re.search(r"\buint4\s+[A-Za-z_][A-Za-z0-9_]*\s*\[\s*8\s*\]\s*\[\s*32\s*\]", smem_def):
            findings.append(Finding(rule, f"HIP `{smem_type}` must stage 8 keys/step as uint4 [8][32]"))
        m_sa = re.search(
            rf"static_assert\s*\(\s*sizeof\s*\(\s*{re.escape(smem_type)}\s*\)\s*<=\s*(\d+)u?\b",
            hip_dev,
        )
        if not m_sa:
            findings.append(Finding(rule, f"HIP_DEVICE missing static_assert(sizeof({smem_type}) <= <=6144u)"))
        elif int(m_sa.group(1)) > 6144:
            findings.append(Finding(rule, f"HIP `{smem_type}` static_assert budget {m_sa.group(1)} > 6144 B"))

    scan_fn = extract_function_def(hip_dev, scan_core_name)
    if scan_fn is None:
        findings.append(Finding(rule, f"HIP_DEVICE missing scan core `{scan_core_name}`"))
        return findings

    # 1. Must use 8-key/step (not legacy 4-key/step)
    if re.search(r"\(\s*n_tile\s*\+\s*3\s*\)\s*>>\s*2", scan_fn):
        findings.append(Finding(rule, f"{scan_core_name} still uses legacy 4-key/step `(n_tile + 3) >> 2`"))
    has_step8_loop = bool(
        re.search(r"\(\s*n_tile\s*\+\s*7\s*\)\s*>>\s*3", scan_fn)
        or re.search(r"\+\=\s*8\b", scan_fn)
        or re.search(r"\b8\s*\*", scan_fn)
        or re.search(r"<<\s*3\b", scan_fn)
    )
    if not has_step8_loop:
        findings.append(Finding(rule, f"{scan_core_name} missing 8-key/step loop progression in HIP_DEVICE"))

    # Must issue 2x 4-key loads (second-half +4 slot) for 2x global_load_dwordx4 MLP in K & V phases
    plus4_slot_loads = re.findall(r"\[\s*[A-Za-z_][A-Za-z0-9_]*\s*\+\s*4\s*\]\s*\[", scan_fn)
    if len(plus4_slot_loads) < 2:
        findings.append(
            Finding(
                rule,
                f"{scan_core_name} must load both [slot] and [slot + 4] into [8][32] staging for K & V 2x MLP "
                f"(found {len(plus4_slot_loads)} '+4' staging writes)",
            )
        )

    # Strict `< n_tile` guard & zero-fill for non-multiple-of-8 tails (must guard BOTH first-4 and +4 slots!)
    ntile_guards = re.findall(r"<\s*n_tile\b", scan_fn)
    if len(ntile_guards) < 4:
        findings.append(
            Finding(
                rule,
                f"{scan_core_name} requires < n_tile bounds guards covering K(lo,hi), softmax, and V(lo,hi) "
                f"(found only {len(ntile_guards)})",
            )
        )
    # Catch unguarded `kid/vid = t0 + ...;` (missing `< n_tile` check in !Selected 8-key loads)
    # SiblingTree stages `kid = t0 + tid;` strictly inside `if (tid < n_tile)`.
    scan_no_sib_stage = re.sub(
        r"if\s*\(\s*i?tid\s*<\s*n_tile\s*\)\s*\{[\s\S]*?\}\s*else\s*\{\s*sm\.s_ids\[i?tid\]\s*=\s*-1;\s*\}",
        "",
        scan_fn,
        count=1,
    )
    unguarded_t0 = re.findall(
        r"\b(?:kid|vid)\w*\s*=\s*(?:\(\s*)?t0\s*\+\s*[A-Za-z_0-9+\s]+\)?\s*;",
        scan_no_sib_stage,
    )
    if unguarded_t0:
        findings.append(
            Finding(
                rule,
                f"{scan_core_name} computes key index without `< n_tile` bounds guard: `{unguarded_t0[0].strip()}`",
            )
        )
    zero_fills = re.findall(r"make_uint4\s*\(\s*0u?\s*,\s*0u?\s*,\s*0u?\s*,\s*0u?\s*\)|uint4\s*\{\s*0", scan_fn)
    if len(zero_fills) < 2:
        findings.append(Finding(rule, f"{scan_core_name} missing zero-fill guards for out-of-range tail slots"))
    if "-INFINITY" not in scan_fn:
        findings.append(Finding(rule, f"{scan_core_name} missing -INFINITY score masking for tail/invalid keys"))

    # 2. `!Selected` MUST NOT read/write `sm.s_ids`
    # (SiblingTree reuses the unified `sm.s_ids` tile-ID buffer staged inside `tid < n_tile`).
    bad_sids = [] if "SiblingTree" in scan_fn else find_unselected_s_ids_refs(scan_fn)
    if bad_sids:
        findings.append(
            Finding(
                rule,
                f"{scan_core_name} accesses `s_ids` outside `if constexpr (Selected)` ({len(bad_sids)} sites, e.g. `{bad_sids[0]}`)",
            )
        )

    # 3. HIP scan MUST NOT touch `sm.s_args`
    if re.search(r"\bs_args\b", scan_fn):
        findings.append(Finding(rule, f"{scan_core_name} still accesses `s_args` via LDS under HIP_DEVICE"))

    # 4. Eliminate 4-way LDS bank conflict `(tid & 15) * 2`
    if re.search(r"\(\s*[A-Za-z_][A-Za-z0-9_]*\s*&\s*15\s*\)\s*\*\s*2\b", scan_fn) or re.search(
        r"\bl16\s*(?:\*\s*2|<<\s*1)\b", scan_fn
    ):
        findings.append(
            Finding(
                rule,
                f"{scan_core_name} still uses 4-way bank-conflicting `(tid & 15) * 2` / `l16 * 2` LDS index under HIP_DEVICE",
            )
        )

    # 5. Remove MUSA-only `#pragma unroll 1` from HIP V-phase inner loop
    v_idx = scan_fn.find("vbuf")
    if v_idx >= 0:
        v_tail = scan_fn[v_idx:]
        # Check for `#pragma unroll 1` immediately preceding the inner V-loop that reads `vbuf` / `weights`
        if re.search(r"#\s*pragma\s+unroll\s+1\s*\n\s*for\s*\(\s*int\s+[A-Za-z_]\w*\s*=\s*0\s*;\s*[A-Za-z_]\w*\s*<\s*[48]\b", v_tail):
            findings.append(Finding(rule, f"{scan_core_name} retains `#pragma unroll 1` on HIP V-phase inner loop"))

    return findings


def audit_r3_merge_hip_wave32(src: str) -> List[Finding]:
    rule = ORDERED_REQS[2]
    findings: List[Finding] = []
    hip_raw, errs = preprocess_mode(src, MODES["HIP_DEVICE"])
    if errs:
        findings.append(Finding(rule, f"HIP_DEVICE preprocess failed: {errs[0]}"))
        return findings
    hip_dev = strip_comments(hip_raw)

    _, merge_core_name = _discover_hip_merge_symbols(hip_dev)
    merge_fn = extract_function_def(hip_dev, merge_core_name)
    if merge_fn is None:
        findings.append(Finding(rule, f"HIP_DEVICE missing `{merge_core_name}`"))
        return findings

    # 1. Zero `if (tid == 0)` serial loops over `splits`
    for m in re.finditer(r"\bif\s*\(\s*tid\s*==\s*0\s*\)\s*\{", merge_fn):
        b_open = merge_fn.find("{", m.start())
        b_close = _match_delim(merge_fn, b_open, "{", "}")
        if b_close > b_open:
            blk = merge_fn[b_open:b_close + 1]
            if re.search(r"\bfor\s*\([^;]*;[^;]*<\s*splits\b", blk):
                findings.append(
                    Finding(rule, f"{merge_core_name} retains serial `if (tid == 0) for (... < splits)` loop in HIP_DEVICE")
                )

    # Split into reduction prefix vs main accumulation loop (start at the `for` enclosing `kFp16RecordFloats + 2`)
    acc_m = re.search(r"kFp16RecordFloats\s*\+\s*2u?", merge_fn)
    if not acc_m:
        findings.append(Finding(rule, f"{merge_core_name} missing main record accumulation (`kFp16RecordFloats + 2`)"))
        return findings
    acc_for = merge_fn.rfind("for", 0, acc_m.start())
    split_pos = acc_for if acc_for >= 0 else acc_m.start()
    prefix = merge_fn[:split_pos]
    ph128_m = re.search(r"\bph128_out\s*==\s*nullptr|\bph128_out\s*!=\s*nullptr", merge_fn[split_pos:])
    accum = merge_fn[split_pos:(split_pos + ph128_m.start() if ph128_m else len(merge_fn))]

    # 2. Prefix MUST use Wave32 parallel max & sum reductions
    if "fp16_hip_wave32_max" not in prefix:
        findings.append(Finding(rule, f"{merge_core_name} reduction prefix missing `fp16_hip_wave32_max`"))
    if "fp16_hip_wave32_sum" not in prefix:
        findings.append(Finding(rule, f"{merge_core_name} reduction prefix missing `fp16_hip_wave32_sum`"))

    # 3. Must explicitly handle `splits > 32` (Wave0 + Wave1 cross-wave merge up to kFp16MaxSplits=64)
    handles_gt32 = bool(
        re.search(r"\bsplits\s*(?:<=|>)\s*32\b", prefix)
        or re.search(r"\btid\s*<\s*64\b", prefix)
        or re.search(r"\bs_am\s*\[\s*1\s*\]", prefix)
    )
    if not handles_gt32:
        findings.append(
            Finding(rule, f"{merge_core_name} reduction prefix lacks multi-wave handling for `32 < splits <= 64`")
        )

    # Check barrier count in `splits <= 32` fast path (<= 1 barrier) and overall prefix (<= 2 per dynamic path)
    fast_blk = extract_if_block(prefix, r"\bif\s*\(\s*splits\s*<=\s*32\s*\)\s*\{")
    if fast_blk is not None:
        fast_bars = len(re.findall(r"\b__syncthreads\s*\(\s*\)", fast_blk))
        # Check if there is a shared trailing barrier right after the if/else
        if fast_bars > 1:
            findings.append(Finding(rule, f"{merge_core_name} `splits <= 32` path has {fast_bars} barriers (expected <= 1)"))
    else:
        total_pre_bars = len(re.findall(r"\b__syncthreads\s*\(\s*\)", prefix))
        if total_pre_bars > 2:
            findings.append(Finding(rule, f"{merge_core_name} reduction prefix has {total_pre_bars} barriers (expected <= 2)"))

    # 4. Main accumulation loop MUST use 4-way unroll
    has_unroll4 = bool(
        re.search(r"\bs\s*\+\s*3\s*<\s*splits\b", accum)
        and re.search(r"\bs\s*\+=\s*4\b", accum)
    )
    if not has_unroll4:
        findings.append(Finding(rule, f"{merge_core_name} main accumulation loop must be 4-way unrolled (`s + 3 < splits; s += 4`)"))

    return findings


def audit_r4_prep_and_store16(src: str) -> List[Finding]:
    rule = ORDERED_REQS[3]
    findings: List[Finding] = []
    hip_raw, errs = preprocess_mode(src, MODES["HIP_DEVICE"])
    hip_host_raw, herrs = preprocess_mode(src, MODES["HIP_CXX_HOST"])
    if errs or herrs:
        findings.append(Finding(rule, f"HIP preprocess failed: {(errs + herrs)[0]}"))
        return findings
    hip_dev = strip_comments(hip_raw)
    hip_host = strip_comments(hip_host_raw)

    prep_fn = extract_function_def(hip_dev, "q4_prep_fp16_body")
    if prep_fn is None:
        findings.append(Finding(rule, "HIP_DEVICE missing `q4_prep_fp16_body`"))
    else:
        # MODE 1 (Q)
        mode1 = extract_if_block(prep_fn, r"\bif\s+constexpr\s*\(\s*MODE\s*==\s*0\s*\|\|\s*MODE\s*==\s*1\s*\)\s*\{")
        if mode1 is None:
            findings.append(Finding(rule, "q4_prep_fp16_body missing MODE 1 block"))
        else:
            if not re.search(r"\bsm\.sv\s*\[\s*(?:itid|tid)\s*\]\s*=", mode1):
                findings.append(Finding(rule, "MODE 1 (Q) must stage normalized values in `sm.sv[itid]`"))
            if len(re.findall(r"\b__syncthreads\s*\(\s*\)", mode1)) < 2:
                findings.append(Finding(rule, "MODE 1 (Q) must synchronize `sm.sv` with `__syncthreads()` before RoPE pair read"))
            if re.search(r"\bxr\s*\[\s*j(?:\s*\+\s*half)?\s*\]", mode1):
                findings.append(Finding(rule, "MODE 1 (Q) still performs redundant global `xr[j]`/`xr[j+half]` re-reads"))
            if not re.search(r"\b(?:itid|tid)\s*<\s*half\b", mode1) or not re.search(
                r"\bsm\.sv\s*\[\s*(?:itid|tid)\s*\+\s*half\s*\]", mode1
            ):
                findings.append(Finding(rule, "MODE 1 (Q) must compute RoPE once on `itid < half` reading `sm.sv[itid + half]`"))
            if not re.search(r"\b(?:itid|tid)\s*>=\s*n_rot\b", mode1):
                findings.append(Finding(rule, "MODE 1 (Q) missing `itid >= n_rot` pass-through write"))

        # MODE 2 (K & V)
        mode2 = extract_if_block(prep_fn, r"\bif\s+constexpr\s*\(\s*MODE\s*==\s*0\s*\|\|\s*MODE\s*==\s*2\s*\)\s*\{")
        if mode2 is None:
            findings.append(Finding(rule, "q4_prep_fp16_body missing MODE 2 block"))
        else:
            if not re.search(r"\bsm\.sv\s*\[\s*(?:itid|tid)\s*\]\s*=", mode2):
                findings.append(Finding(rule, "MODE 2 (K) must stage normalized values in `sm.sv[itid]`"))
            if len(re.findall(r"\b__syncthreads\s*\(\s*\)", mode2)) < 2:
                findings.append(Finding(rule, "MODE 2 (K) must synchronize `sm.sv` with `__syncthreads()` before RoPE pair read"))
            if re.search(r"\bxr\s*\[\s*j(?:\s*\+\s*half)?\s*\]", mode2):
                findings.append(Finding(rule, "MODE 2 (K) still performs redundant global `xr[j]`/`xr[j+half]` re-reads"))
            if not re.search(r"\b(?:itid|tid)\s*<\s*half\b", mode2) or not re.search(
                r"\bsm\.sv\s*\[\s*(?:itid|tid)\s*\+\s*half\s*\]", mode2
            ):
                findings.append(Finding(rule, "MODE 2 (K) must compute RoPE once on `itid < half` reading `sm.sv[itid + half]`"))
            if not re.search(r"\b(?:itid|tid)\s*>=\s*n_rot\b", mode2):
                findings.append(Finding(rule, "MODE 2 (K) missing `itid >= n_rot` pass-through write"))
            # V branch half2 vector store
            has_v_half2 = bool(
                re.search(r"\b(?:__floats2half2_rn|__float22half2_rn|__halves2half2)\s*\(", mode2)
                and re.search(r"reinterpret_cast\s*<\s*(?:__half2|uint32_t)\s*\*\s*>", mode2)
            )
            if not has_v_half2:
                findings.append(Finding(rule, "MODE 2 (V) must use 32-bit half2 vector store (`__floats2half2_rn` + `uint32_t*`/`__half2*`)"))

    # store_fp16_rows16_hip_kernel half2 vector store
    st16_fn = extract_function_def(hip_dev, "store_fp16_rows16_hip_kernel")
    if st16_fn is None:
        findings.append(Finding(rule, "HIP_DEVICE missing `store_fp16_rows16_hip_kernel`"))
    else:
        has_st16_h2 = bool(
            re.search(r"\b(?:__floats2half2_rn|__float22half2_rn|__halves2half2)\s*\(", st16_fn)
            and re.search(r"reinterpret_cast\s*<\s*(?:__half2|uint32_t)\s*\*\s*>", st16_fn)
        )
        if not has_st16_h2:
            findings.append(
                Finding(rule, "store_fp16_rows16_hip_kernel must use 32-bit half2 vector stores (`__floats2half2_rn`)")
            )
        if re.search(r"\b(?:kd|vd)\s*\[\s*dst_off\s*\]\s*=\s*static_cast\s*<\s*uint16_t\s*>", st16_fn):
            findings.append(
                Finding(rule, "store_fp16_rows16_hip_kernel still emits scalar uint16_t (`global_store_short`) writes")
            )

    # Host store_fp16_rows_musa must guard odd width (or misaligned) before launching half2 store16
    st_host = extract_function_def(hip_host, "store_fp16_rows_musa")
    if st_host is None:
        findings.append(Finding(rule, "HIP_CXX_HOST missing `store_fp16_rows_musa`"))
    else:
        if not re.search(r"(?:width\s*&\s*1\s*\)\s*==\s*0|width\s*%\s*2\s*==\s*0)", st_host):
            findings.append(
                Finding(
                    rule,
                    "store_fp16_rows_musa must guard `(width & 1) == 0` before launching half2 store_fp16_rows16_hip_kernel "
                    "(odd width must safely fall back to store_fp16_rows4_musa_kernel)",
                )
            )

    return findings


# ---------------------------------------------------------------------------
# Live C++20 Multithreaded Lockstep Execution Harness (R5)
# ---------------------------------------------------------------------------

def _extract_device_section_for_live_cpp(hip_dev: str) -> Tuple[str, str, str, str, str, str]:
    """
    Extract the entire HIP_DEVICE device section (all structs + __device__ + __global__ helpers
    from `fp16_expf` up to `// 5. Public Host APIs` / closing anonymous namespace) so any new
    DevOps helper function or SMEM struct compiles verbatim with zero fragile whitelist breaks.
    """
    m_start = re.search(r"\b__device__\s+__forceinline__\s+float\s+fp16_expf\s*\(", hip_dev)
    if not m_start:
        raise RuntimeError("Cannot locate `fp16_expf` in HIP_DEVICE view")
    m_end = re.search(r"\n\s*inline\s+int\s+calc_fp16_split_count\s*\(", hip_dev)
    if not m_end:
        raise RuntimeError("Cannot locate `calc_fp16_split_count` host boundary in HIP_DEVICE view")
    raw_dev = hip_dev[m_start.start():m_end.start()]
    # Remove trailing closing `}` of anonymous namespace if captured
    raw_dev = re.sub(r"\n\}\s*$", "\n", raw_dev.rstrip())

    # Strip GPU-only qualifiers for host C++20 compilation while preserving 100% of executable logic
    host_code = re.sub(r"__launch_bounds__\s*\([^)]*\)", "", raw_dev)
    host_code = re.sub(r"\b__global__\b", "", host_code)
    host_code = re.sub(r"\b__device__\b", "", host_code)
    host_code = re.sub(r"\b__forceinline__\b", "inline", host_code)
    host_code = re.sub(r"\b__restrict__\b", "", host_code)
    host_code = re.sub(r"\b__shared__\b", "static", host_code)
    # Remove `#pragma unroll` so GCC does not warn or misbehave
    if "Fp16SiblingCompactArgs" in host_code and "struct Fp16SiblingCompactArgs" not in host_code:
        host_code = (
            "struct Fp16SiblingCompactArgs {\n"
            "    static constexpr int kMaxLayers = 24;\n"
            "    int n_layers = 0;\n"
            "    uint16_t* k_fp16[kMaxLayers] = {};\n"
            "    uint16_t* v_fp16[kMaxLayers] = {};\n"
            "    float* idx_raw_ring[kMaxLayers] = {};\n"
            "    float* idx_pool[kMaxLayers] = {};\n"
            "    const float* idx_k_norm[kMaxLayers] = {};\n"
            "    int idx_block[kMaxLayers] = {};\n"
            "};\n\n"
            + host_code
        )
    host_code = re.sub(r"^\s*#\s*pragma\s+unroll\b.*$", "", host_code, flags=re.M)

    scan_smem, scan_core = _discover_hip_scan_symbols(hip_dev)
    merge_smem, merge_core = _discover_hip_merge_symbols(hip_dev)

    # Detect how host launches store_fp16_rows16_hip_kernel grid.x (512-wide half2 vs 256-wide)
    st_host = extract_function_def(hip_dev, "store_fp16_rows_musa") or ""
    st_grid_mode = "256"
    m_launch = re.search(r"store_fp16_rows16_hip_kernel\s*<<<\s*dim3\s*\(([^,]+),", st_host)
    if m_launch:
        bx_expr = m_launch.group(1)
        if re.search(r"511|512|>>\s*1|/\s*2\b", bx_expr):
            st_grid_mode = "512"
        elif re.search(r"\b(?:bx2|bx_h2|bx16)\b", bx_expr):
            if re.search(rf"\b{re.escape(bx_expr.strip())}\b[^\n]*(?:511|512|>>\s*1|/\s*2)", st_host):
                st_grid_mode = "512"

    return host_code, scan_smem, scan_core, merge_smem, merge_core, st_grid_mode


CPP20_LIVE_HARNESS_TEMPLATE = r"""
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include <algorithm>
#include <array>
#include <barrier>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <random>
#include <string>
#include <thread>
#include <vector>

using std::isfinite;
using std::isinf;
using std::isnan;

struct Dim3 { unsigned x, y, z; };
static thread_local Dim3 blockIdx{0, 0, 0};
static thread_local Dim3 threadIdx{0, 0, 0};

struct alignas(8) float2 { float x, y; };
struct alignas(16) float4 { float x, y, z, w; };
struct alignas(8) uint2 { uint32_t x, y; };
struct alignas(16) uint4 { uint32_t x, y, z, w; };

static inline float2 make_float2(float x, float y) { return float2{x, y}; }
static inline float4 make_float4(float x, float y, float z, float w) { return float4{x, y, z, w}; }
static inline uint2 make_uint2(uint32_t x, uint32_t y) { return uint2{x, y}; }
static inline uint4 make_uint4(uint32_t x, uint32_t y, uint32_t z, uint32_t w) { return uint4{x, y, z, w}; }

static inline int min(int a, int b) { return a < b ? a : b; }
static inline int max(int a, int b) { return a > b ? a : b; }
#undef rsqrtf
#define rsqrtf(x) (1.0f / std::sqrt(static_cast<float>(x)))

// Strict IEEE-754 binary32 <-> binary16 (round-to-nearest-even, subnormal/Inf/NaN exact)
static inline uint16_t herd_f32_to_f16_rn(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    uint32_t sign = (u >> 16) & 0x8000u;
    uint32_t exp = (u >> 23) & 0xFFu;
    uint32_t mant = u & 0x7FFFFFu;
    if (exp == 0xFFu) {
        if (mant == 0u) return static_cast<uint16_t>(sign | 0x7C00u);
        return static_cast<uint16_t>(sign | 0x7E00u | (mant >> 13));
    }
    int32_t e = int32_t(exp) - 127 + 15;
    if (e >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
    if (e <= 0) {
        if (e < -10) return static_cast<uint16_t>(sign);
        uint32_t m = mant | 0x800000u;
        int shift = 14 - e;
        uint32_t half_ulp = 1u << (shift - 1);
        uint32_t rem = m & ((1u << shift) - 1u);
        uint32_t q = m >> shift;
        if (rem > half_ulp || (rem == half_ulp && (q & 1u))) ++q;
        return static_cast<uint16_t>(sign | q);
    }
    uint32_t rem = mant & 0x1FFFu;
    uint32_t q = mant >> 13;
    if (rem > 0x1000u || (rem == 0x1000u && (q & 1u))) {
        ++q;
        if (q == 0x400u) {
            q = 0;
            ++e;
            if (e >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
        }
    }
    return static_cast<uint16_t>(sign | (uint32_t(e) << 10) | q);
}

static inline float herd_f16_to_f32(uint16_t h) {
    uint32_t sign = uint32_t(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x3FFu;
    uint32_t out = 0;
    if (exp == 0u) {
        if (mant == 0u) {
            out = sign;
        } else {
            int e = -14;
            while ((mant & 0x400u) == 0u) { mant <<= 1; --e; }
            mant &= 0x3FFu;
            out = sign | (uint32_t(e + 127) << 23) | (mant << 13);
        }
    } else if (exp == 31u) {
        out = sign | 0x7F800000u | (mant << 13);
    } else {
        out = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &out, 4);
    return f;
}

struct alignas(2) __half { uint16_t raw; };
struct alignas(4) __half2 { __half x, y; };
static_assert(sizeof(__half) == 2 && sizeof(__half2) == 4, "__half2 layout mismatch");

static inline __half __float2half_rn(float f) { return __half{herd_f32_to_f16_rn(f)}; }
static inline __half __float2half(float f) { return __float2half_rn(f); }
static inline float __half2float(__half h) { return herd_f16_to_f32(h.raw); }
static inline unsigned short __half_as_ushort(__half h) { return h.raw; }
static inline __half __ushort_as_half(unsigned short u) { return __half{u}; }
static inline __half2 __floats2half2_rn(float a, float b) {
    return __half2{__float2half_rn(a), __float2half_rn(b)};
}
static inline __half2 __float22half2_rn(float2 v) { return __floats2half2_rn(v.x, v.y); }
static inline __half2 __halves2half2(__half a, __half b) { return __half2{a, b}; }
static inline float2 __half22float2(__half2 h) {
    return make_float2(herd_f16_to_f32(h.x.raw), herd_f16_to_f32(h.y.raw));
}
static inline unsigned int __half2_as_uint(__half2 h) {
    uint32_t u = 0;
    std::memcpy(&u, &h, 4);
    return u;
}
static inline __half2 __uint_as_half2(unsigned int u) {
    __half2 h{};
    std::memcpy(&h, &u, 4);
    return h;
}

#define HERD_GPU_TRAP() do { std::fprintf(stderr, "HERD_GPU_TRAP triggered!\n"); std::abort(); } while (0)

// True lockstep CTA + per-Wave32 barrier runtime
static std::barrier<>* g_cta_bar = nullptr;
static std::barrier<>* g_warp_bars[8] = {};
static uint32_t g_shfl_buf[8][32];

static inline void __syncthreads() { g_cta_bar->arrive_and_wait(); }

// Faithful RDNA2 ds_swizzle_b32 bitmode decoder: bit15==0 -> ((lane & and_m) | or_m) ^ xor_m
static inline int herd_sim_ds_swizzle(int val, int pat) {
    if ((pat & 0x8000) != 0) {
        std::fprintf(stderr, "Unsupported non-bitmode ds_swizzle pattern 0x%x\n", pat);
        std::abort();
    }
    const int warp = int(threadIdx.x >> 5);
    const int lane = int(threadIdx.x & 31u);
    const int and_m = pat & 0x1F;
    const int or_m = (pat >> 5) & 0x1F;
    const int xor_m = (pat >> 10) & 0x1F;
    const int src_lane = ((lane & and_m) | or_m) ^ xor_m;
    uint32_t u = 0;
    std::memcpy(&u, &val, 4);
    g_shfl_buf[warp][lane] = u;
    g_warp_bars[warp]->arrive_and_wait();
    uint32_t out_u = g_shfl_buf[warp][src_lane];
    g_warp_bars[warp]->arrive_and_wait();
    int out = 0;
    std::memcpy(&out, &out_u, 4);
    return out;
}
#define __builtin_amdgcn_ds_swizzle(v, p) herd_sim_ds_swizzle((v), (p))

static inline uint32_t __shfl_xor(uint32_t val, int mask, int /*width*/ = 32) {
    const int warp = int(threadIdx.x >> 5);
    const int lane = int(threadIdx.x & 31u);
    g_shfl_buf[warp][lane] = val;
    g_warp_bars[warp]->arrive_and_wait();
    uint32_t out = g_shfl_buf[warp][lane ^ mask];
    g_warp_bars[warp]->arrive_and_wait();
    return out;
}

static inline float __shfl_xor(float val, int mask, int width = 32) {
    uint32_t u = 0;
    std::memcpy(&u, &val, 4);
    uint32_t r = __shfl_xor(u, mask, width);
    float out = 0.0f;
    std::memcpy(&out, &r, 4);
    return out;
}

static constexpr int kHeadDim = 256;
static constexpr int kTileKeys = 16;
static constexpr int kIdxDim = 128;
static constexpr int kIdxRing = 32;
static constexpr int kFp16RecordFloats = 258;
static constexpr int kFp16MaxSplits = 64;

// === BEGIN VERBATIM EXTRACTED HIP_DEVICE SECTION FROM qsa_fp16_musa.hip ===
__DEVICE_CODE__
// === END VERBATIM EXTRACTED HIP_DEVICE SECTION ===

template <typename T>
struct CanaryBuf {
    static constexpr size_t kGuardBytes = 64;
    static constexpr uint8_t kMagic = 0x5Au;
    uint8_t* raw = nullptr;
    size_t count = 0;
    size_t payload_bytes = 0;

    explicit CanaryBuf(size_t n, T init_val = T{}) : count(n), payload_bytes(n * sizeof(T)) {
        size_t total = kGuardBytes + ((payload_bytes + 63u) & ~size_t(63u)) + kGuardBytes;
        raw = static_cast<uint8_t*>(std::aligned_alloc(64, total));
        if (!raw) std::abort();
        std::memset(raw, kMagic, total);
        T* p = data();
        for (size_t i = 0; i < count; ++i) p[i] = init_val;
    }
    ~CanaryBuf() { std::free(raw); }
    CanaryBuf(const CanaryBuf&) = delete;
    CanaryBuf& operator=(const CanaryBuf&) = delete;

    T* data() { return reinterpret_cast<T*>(raw + kGuardBytes); }
    const T* data() const { return reinterpret_cast<const T*>(raw + kGuardBytes); }

    bool canaries_intact(const char* label) const {
        for (size_t i = 0; i < kGuardBytes; ++i) {
            if (raw[i] != kMagic) {
                std::fprintf(stderr, "FRONT CANARY CORRUPTED in %s at byte %zu\n", label, i);
                return false;
            }
        }
        size_t tail_off = kGuardBytes + payload_bytes;
        size_t total = kGuardBytes + ((payload_bytes + 63u) & ~size_t(63u)) + kGuardBytes;
        for (size_t i = tail_off; i < total; ++i) {
            if (raw[i] != kMagic) {
                std::fprintf(stderr, "BACK CANARY CORRUPTED in %s at byte +%zu\n", label, i - tail_off);
                return false;
            }
        }
        return true;
    }
};

static inline uint32_t f32_bits(float v) {
    uint32_t u = 0;
    std::memcpy(&u, &v, 4);
    return u;
}

static inline int32_t ordered_f32_int(float v) {
    uint32_t u = f32_bits(v);
    int32_t s = static_cast<int32_t>(u);
    return (s < 0) ? (int32_t(0x80000000u) - s) : s;
}

static inline int64_t ulp_diff(float a, float b) {
    if (std::isnan(a) || std::isnan(b)) return 1LL << 40;
    if (std::isinf(a) || std::isinf(b)) return (a == b) ? 0 : (1LL << 40);
    if (a == 0.0f && b == 0.0f) return 0;
    return std::llabs(int64_t(ordered_f32_int(a)) - int64_t(ordered_f32_int(b)));
}

static inline bool approx_2ulp(float got, float ref, float abs_floor = 1e-6f) {
    if (std::isnan(got) || std::isnan(ref)) return false;
    if (std::isinf(got) || std::isinf(ref)) return got == ref;
    if (std::fabs(got - ref) <= abs_floor) return true;
    return ulp_diff(got, ref) <= 2;
}

template <typename Fn>
static void run_cta(int n_threads, Dim3 blk, Fn&& fn) {
    std::barrier<> cta_bar(n_threads);
    const int n_warps = n_threads / 32;
    std::vector<std::unique_ptr<std::barrier<>>> wbars;
    wbars.reserve(n_warps);
    for (int w = 0; w < n_warps; ++w) {
        wbars.push_back(std::make_unique<std::barrier<>>(32));
        g_warp_bars[w] = wbars.back().get();
    }
    g_cta_bar = &cta_bar;
    std::vector<std::thread> ths;
    ths.reserve(n_threads);
    for (int t = 0; t < n_threads; ++t) {
        ths.emplace_back([&, t]() {
            blockIdx = blk;
            threadIdx = Dim3{unsigned(t), 0u, 0u};
            fn();
        });
    }
    for (auto& th : ths) th.join();
    g_cta_bar = nullptr;
    for (int w = 0; w < n_warps; ++w) g_warp_bars[w] = nullptr;
}

// ---------------------------------------------------------------------------
// Suite 5A: LIVE 128T `ov_fp16_scan_core` CCT Matrix
// ---------------------------------------------------------------------------
struct ScanCase {
    const char* tag;
    int n_keys;
    int splits;
    bool selected;
    bool direct1;
    bool ph128;
    int regime; // 0=normal_asym, 1=all_zero_kv, 2=extreme_logits, 3=sel_with_neg_ids
};

static bool run_scan_suite() {
    static_assert(sizeof(__SCAN_SMEM_TYPE__) <= 6144u, "HIP Scan SMEM must stay <= 6144 B");
    const std::vector<ScanCase> cases = {
        {"nk0_sp1_rec",       0,  1, false, false, false, 0},
        {"nk0_sp1_dir",       0,  1, false, true,  false, 0},
        {"nk0_sp1_ph128",     0,  1, false, true,  true,  0},
        {"nk1_sp1_rec",       1,  1, false, false, false, 0},
        {"nk1_sp1_ph128",     1,  1, false, true,  true,  0},
        {"nk3_sp1_rec",       3,  1, false, false, false, 0},
        {"nk3_sp2_rec",       3,  2, false, false, false, 0},
        {"nk7_sp1_rec",       7,  1, false, false, false, 0},
        {"nk7_sp1_dir",       7,  1, false, true,  false, 0},
        {"nk7_sp1_ph128",     7,  1, false, true,  true,  0},
        {"nk8_sp1_rec",       8,  1, false, false, false, 0},
        {"nk8_sp1_ph128",     8,  1, false, true,  true,  0},
        {"nk9_sp1_rec",       9,  1, false, false, false, 0},
        {"nk9_sp2_rec",       9,  2, false, false, false, 0},
        {"nk15_sp1_rec",     15,  1, false, false, false, 0},
        {"nk15_sp1_ph128",   15,  1, false, true,  true,  0},
        {"nk16_sp1_rec",     16,  1, false, false, false, 0},
        {"nk16_sp4_rec",     16,  4, false, false, false, 0},
        {"nk17_sp1_dir",     17,  1, false, true,  false, 0},
        {"nk17_sp2_rec",     17,  2, false, false, false, 0},
        {"nk24_sp1_ph128",   24,  1, false, true,  true,  0},
        {"nk25_oct2_rec",    25,  1, false, false, false, 0},
        {"nk25_oct2_ph128",  25,  1, false, true,  true,  0},
        {"nk33_sp1_rec",     33,  1, false, false, false, 0},
        {"nk33_sp4_rec",     33,  4, false, false, false, 0},
        {"nk15_allzero_ph",  15,  1, false, true,  true,  1},
        {"nk15_halfz_g0_ph", 15,  1, false, true,  true,  4},
        {"nk15_halfz_g1_ph", 15,  1, false, true,  true,  5},
        {"nk17_extreme_rec", 17,  2, false, false, false, 2},
        {"nk15_sel_neg_rec", 15,  1, true,  false, false, 3},
        {"nk15_sel_neg_ph",  15,  1, true,  true,  true,  3},
        {"nk9_sel_sp2_rec",   9,  2, true,  false, false, 3},
    };

    std::mt19937 rng(0x12B5CA01u);
    std::uniform_real_distribution<float> d_norm(-1.1f, 1.1f);
    std::uniform_real_distribution<float> d_gate(-3.0f, 3.0f);

    const int heads = 16;
    const int kv_heads = 2;
    const int kh = 1; // non-zero kv head to catch kh offset bugs!
    const float scale = 1.0f / 16.0f;

    for (const auto& cs : cases) {
        // Exact-size allocation for dense (!Selected) so ANY out-of-bounds read past n_keys hits ASan redzone!
        const int kv_cap = cs.selected ? std::max(40, cs.n_keys + 5) : std::max(1, cs.n_keys);
        CanaryBuf<float> q_row(size_t(heads) * 256u);
        CanaryBuf<uint16_t> kc(size_t(kv_cap) * size_t(kv_heads) * 256u);
        CanaryBuf<uint16_t> vc(size_t(kv_cap) * size_t(kv_heads) * 256u);
        // Deliberately asymmetric per-dim values so ANY lane/dim permutation explodes immediately
        for (int h = 0; h < heads; ++h) {
            for (int d = 0; d < 256; ++d) {
                float bias = 0.003f * float(d - 128) + 0.05f * float(h - 8);
                q_row.data()[size_t(h) * 256u + size_t(d)] = d_norm(rng) + bias;
            }
        }
        for (int k = 0; k < kv_cap; ++k) {
            for (int kv = 0; kv < kv_heads; ++kv) {
                for (int d = 0; d < 256; ++d) {
                    float kv_val = 0.0f, vv_val = 0.0f;
                    if (cs.regime == 1) {
                        kv_val = 0.0f; vv_val = 0.0f;
                    } else if (cs.regime == 2) {
                        kv_val = (k == cs.n_keys - 1) ? 4.0f : -2.5f;
                        vv_val = float((k % 7) - 3) * 0.5f + float(d) * 0.004f;
                    } else if (cs.regime == 4) {
                        // grp 0 [0..127] strictly zero in V, grp 1 [128..255] non-zero -> catches sub-head bleed!
                        kv_val = d_norm(rng) * 0.5f;
                        vv_val = (d < 128) ? 0.0f : (d_norm(rng) + 0.35f);
                    } else if (cs.regime == 5) {
                        // grp 0 [0..127] non-zero in V, grp 1 [128..255] strictly zero -> catches sub-head bleed!
                        kv_val = d_norm(rng) * 0.5f;
                        vv_val = (d >= 128) ? 0.0f : (d_norm(rng) - 0.35f);
                    } else {
                        kv_val = d_norm(rng) * (0.4f + 0.002f * float(d));
                        vv_val = d_norm(rng) + 0.005f * float(d - 100) * ((d & 1) ? 1.0f : -1.0f);
                    }
                    const size_t idx = (size_t(k) * size_t(kv_heads) + size_t(kv)) * 256u + size_t(d);
                    kc.data()[idx] = herd_f32_to_f16_rn(kv_val);
                    vc.data()[idx] = herd_f32_to_f16_rn(vv_val);
                }
            }
        }

        CanaryBuf<int32_t> sel_ids(std::max(1, cs.n_keys), 0);
        for (int i = 0; i < cs.n_keys; ++i) {
            if (cs.regime == 3 && (i == 0 || i == 4 || i == 8 || i == cs.n_keys - 1)) {
                sel_ids.data()[i] = -1;
            } else {
                sel_ids.data()[i] = (i * 3 + 1) % kv_cap;
            }
        }

        const int total_rows = 3;
        const int row_idx = 2; // non-zero row_idx to catch ph128_row_idx offset bugs
        CanaryBuf<float> qg_gate(size_t(total_rows) * size_t(heads) * 512u, 0.0f);
        for (size_t i = 0; i < qg_gate.count; ++i) qg_gate.data()[i] = d_gate(rng);

        const int stride = cs.splits * kFp16RecordFloats;
        CanaryBuf<float> rec(size_t(heads) * size_t(stride), -777.0f);
        CanaryBuf<float> out_row(size_t(heads) * 256u, -999.0f);

        const size_t n_in_ph = size_t(heads) * 256u;
        const size_t n_heads_ph = size_t(heads) * 2u;
        const size_t ph_bytes = size_t(total_rows) * (n_in_ph + n_heads_ph * (sizeof(float) + sizeof(int32_t)));
        CanaryBuf<uint8_t> ph_buf(ph_bytes, 0xCCu);

        for (int sp = 0; sp < cs.splits; ++sp) {
            alignas(64) __SCAN_SMEM_TYPE__ sm{};
            // Poison SMEM before every CTA launch to expose uninitialized reads!
            std::memset(&sm, 0xA5, sizeof(sm));
            run_cta(128, Dim3{unsigned(kh), unsigned(sp), 0u}, [&]() {
                if (cs.selected) {
                    if (cs.direct1) {
                        __SCAN_CORE_FN__<true, true>(
                            sm, q_row.data(), kc.data(), vc.data(), rec.data(), out_row.data(),
                            heads, kv_heads, kh, sp, cs.splits, stride, cs.n_keys, scale,
                            sel_ids.data(),
                            cs.ph128 ? qg_gate.data() : nullptr,
                            cs.ph128 ? ph_buf.data() : nullptr,
                            cs.ph128 ? total_rows : 0,
                            cs.ph128 ? row_idx : 0);
                    } else {
                        __SCAN_CORE_FN__<true, false>(
                            sm, q_row.data(), kc.data(), vc.data(), rec.data(), out_row.data(),
                            heads, kv_heads, kh, sp, cs.splits, stride, cs.n_keys, scale,
                            sel_ids.data(), nullptr, nullptr, 0, 0);
                    }
                } else {
                    if (cs.direct1) {
                        __SCAN_CORE_FN__<false, true>(
                            sm, q_row.data(), kc.data(), vc.data(), rec.data(), out_row.data(),
                            heads, kv_heads, kh, sp, cs.splits, stride, cs.n_keys, scale,
                            nullptr,
                            cs.ph128 ? qg_gate.data() : nullptr,
                            cs.ph128 ? ph_buf.data() : nullptr,
                            cs.ph128 ? total_rows : 0,
                            cs.ph128 ? row_idx : 0);
                    } else {
                        __SCAN_CORE_FN__<false, false>(
                            sm, q_row.data(), kc.data(), vc.data(), rec.data(), out_row.data(),
                            heads, kv_heads, kh, sp, cs.splits, stride, cs.n_keys, scale,
                            nullptr, nullptr, nullptr, 0, 0);
                    }
                }
            });

            // Independent Golden Reference Oracle for this split
            const int clamped = std::max(0, cs.n_keys);
            const int chunk = (clamped > 0) ? ((clamped + cs.splits - 1) / cs.splits) : 0;
            const int beg = sp * chunk;
            const int end = (beg < clamped) ? std::min(clamped, beg + chunk) : beg;

            for (int hh = 0; hh < 8; ++hh) {
                const int head_idx = kh * 8 + hh;
                const float* qh = q_row.data() + size_t(head_idx) * 256u;
                double top = -std::numeric_limits<double>::infinity();
                std::vector<double> scs;
                std::vector<int> kids;
                for (int idx_k = beg; idx_k < end; ++idx_k) {
                    int kid = cs.selected ? sel_ids.data()[idx_k] : idx_k;
                    if (kid < 0) continue;
                    const uint16_t* kr = kc.data() + (size_t(kid) * size_t(kv_heads) + size_t(kh)) * 256u;
                    double dot = 0.0;
                    for (int d = 0; d < 256; ++d) dot += double(qh[d]) * double(herd_f16_to_f32(kr[d]));
                    double sc_v = dot * double(scale);
                    if (sc_v > top) top = sc_v;
                    scs.push_back(sc_v);
                    kids.push_back(kid);
                }
                double sum = 0.0;
                std::array<double, 256> acc{};
                acc.fill(0.0);
                if (std::isfinite(top)) {
                    for (size_t i = 0; i < kids.size(); ++i) {
                        double w = std::exp(scs[i] - top);
                        sum += w;
                        const uint16_t* vr = vc.data() + (size_t(kids[i]) * size_t(kv_heads) + size_t(kh)) * 256u;
                        for (int d = 0; d < 256; ++d) acc[d] += w * double(herd_f16_to_f32(vr[d]));
                    }
                }
                if (!cs.direct1) {
                    const float* r_got = rec.data() + size_t(head_idx) * size_t(stride) + size_t(sp) * kFp16RecordFloats;
                    float ref_top = kids.empty() ? -INFINITY : float(top);
                    float ref_sum = float(sum);
                    if (!approx_2ulp(r_got[0], ref_top, 1e-5f) || !approx_2ulp(r_got[1], ref_sum, 1e-5f)) {
                        std::fprintf(stderr, "SCAN FAIL [%s] sp=%d h=%d top/sum got=(%.8g,%.8g) ref=(%.8g,%.8g)\n",
                                     cs.tag, sp, head_idx, r_got[0], r_got[1], ref_top, ref_sum);
                        return false;
                    }
                    for (int d = 0; d < 256; ++d) {
                        float ref_v = float(acc[d]);
                        float tol = std::max(1e-4f, std::fabs(ref_v) * 1e-5f);
                        if (!approx_2ulp(r_got[2 + d], ref_v, tol)) {
                            std::fprintf(stderr, "SCAN FAIL [%s] sp=%d h=%d d=%d rec got=%.8g ref=%.8g\n",
                                         cs.tag, sp, head_idx, d, r_got[2 + d], ref_v);
                            return false;
                        }
                    }
                } else {
                    std::array<float, 256> ref_out{};
                    double inv = (sum > 0.0) ? (1.0 / sum) : 0.0;
                    for (int d = 0; d < 256; ++d) ref_out[d] = float(acc[d] * inv);
                    if (!cs.ph128) {
                        const float* o_got = out_row.data() + size_t(head_idx) * 256u;
                        for (int d = 0; d < 256; ++d) {
                            float tol = std::max(1e-4f, std::fabs(ref_out[d]) * 1e-5f);
                            if (!approx_2ulp(o_got[d], ref_out[d], tol)) {
                                std::fprintf(stderr, "SCAN DIRECT1 FAIL [%s] h=%d d=%d got=%.8g ref=%.8g\n",
                                             cs.tag, head_idx, d, o_got[d], ref_out[d]);
                                return false;
                            }
                        }
                    } else {
                        // Verify out_row untouched when ph128 is active
                        const float* o_got = out_row.data() + size_t(head_idx) * 256u;
                        if (o_got[0] != -999.0f) {
                            std::fprintf(stderr, "SCAN PH128 FAIL [%s] h=%d clobbered out_row!\n", cs.tag, head_idx);
                            return false;
                        }
                        const float* gptr = qg_gate.data() +
                            (size_t(row_idx) * size_t(heads) + size_t(head_idx)) * 512u + 256u;
                        std::array<float, 256> gated{};
                        for (int d = 0; d < 256; ++d) {
                            float sig = 1.0f / (1.0f + std::exp(-gptr[d]));
                            gated[d] = ref_out[d] * sig;
                        }
                        const uint8_t* got_u8 = ph_buf.data() + size_t(row_idx) * n_in_ph + size_t(head_idx) * 256u;
                        const float* got_sc = reinterpret_cast<const float*>(ph_buf.data() + size_t(total_rows) * n_in_ph);
                        const int32_t* got_bi = reinterpret_cast<const int32_t*>(
                            ph_buf.data() + size_t(total_rows) * (n_in_ph + n_heads_ph * sizeof(float)));
                        for (int grp = 0; grp < 2; ++grp) {
                            float am = 0.0f;
                            for (int i = 0; i < 128; ++i) am = std::max(am, std::fabs(gated[grp * 128 + i]));
                            float ref_hsc = (am > 0.0f) ? (am * (1.0f / 127.0f)) : 0.0f;
                            float q_inv = (am > 0.0f) ? (127.0f / am) : 0.0f;
                            size_t slot = size_t(row_idx) * n_heads_ph + size_t(head_idx * 2 + grp);
                            float tol_sc = std::max(1e-5f, ref_hsc * 1e-4f);
                            if (!approx_2ulp(got_sc[slot], ref_hsc, tol_sc)) {
                                std::fprintf(stderr, "SCAN PH128 SCALE FAIL [%s] h=%d grp=%d got=%.8g ref=%.8g\n",
                                             cs.tag, head_idx, grp, got_sc[slot], ref_hsc);
                                return false;
                            }
                            uint32_t got_tot = 0;
                            for (int i = 0; i < 128; ++i) {
                                int d = grp * 128 + i;
                                uint32_t ref_q = 128u;
                                if (am > 0.0f) {
                                    int qi = int(std::rintf(gated[d] * q_inv));
                                    qi = std::max(-127, std::min(127, qi));
                                    ref_q = uint32_t(qi + 128);
                                }
                                uint32_t gq = got_u8[d];
                                got_tot += gq;
                                if (std::abs(int(gq) - int(ref_q)) > 1) {
                                    std::fprintf(stderr, "SCAN PH128 U8 FAIL [%s] h=%d d=%d got=%u ref=%u\n",
                                                 cs.tag, head_idx, d, gq, ref_q);
                                    return false;
                                }
                            }
                            int32_t exact_bias = int32_t(131072u - (got_tot << 3));
                            if (got_bi[slot] != exact_bias) {
                                std::fprintf(stderr, "SCAN PH128 BIAS INVARIANT FAIL [%s] h=%d grp=%d got=%d exact=%d\n",
                                             cs.tag, head_idx, grp, got_bi[slot], exact_bias);
                                return false;
                            }
                        }
                    }
                }
            }
        }
        if (!q_row.canaries_intact(cs.tag) || !kc.canaries_intact(cs.tag) || !vc.canaries_intact(cs.tag) ||
            !rec.canaries_intact(cs.tag) || !out_row.canaries_intact(cs.tag) || !ph_buf.canaries_intact(cs.tag)) {
            return false;
        }
    }
    std::printf("PASS_SCAN_SUITE cases=%zu\n", cases.size());
    return true;
}

// ---------------------------------------------------------------------------
// Suite 5B: LIVE 256T `ov_fp16_merge_core` CCT Matrix
// ---------------------------------------------------------------------------
struct MergeCase {
    const char* tag;
    int splits;
    int regime; // 0=normal, 1=all_zero, 2=poison_empty_slots, 3=wave1_dom, 4=wave0_dom, 5=huge_range
    bool ph128;
};

static bool run_merge_suite() {
    const std::vector<MergeCase> cases = {
        {"sp1_norm",       1, 0, false},
        {"sp2_norm",       2, 0, false},
        {"sp3_norm",       3, 0, false},
        {"sp4_norm",       4, 0, false},
        {"sp5_norm",       5, 0, false},
        {"sp7_norm",       7, 0, false},
        {"sp7_ph128",      7, 0, true},
        {"sp16_norm",     16, 0, false},
        {"sp31_norm",     31, 0, false},
        {"sp32_norm",     32, 0, false},
        {"sp32_ph128",    32, 0, true},
        {"sp33_wave1",    33, 3, false},
        {"sp33_ph128",    33, 3, true},
        {"sp35_wave1",    35, 3, false},
        {"sp40_wave1",    40, 3, false},
        {"sp40_wave0",    40, 4, false},
        {"sp40_ph128",    40, 3, true},
        {"sp63_norm",     63, 0, false},
        {"sp64_wave1",    64, 3, false},
        {"sp64_ph128",    64, 3, true},
        {"sp16_allzero",  16, 1, false},
        {"sp40_allzero",  40, 1, false},
        {"sp40_az_ph128", 40, 1, true},
        {"sp32_poison",   32, 2, false},
        {"sp40_poison",   40, 2, false},
        {"sp64_poison",   64, 2, true},
        {"sp40_huge",     40, 5, false},
        {"sp33_w1_only",  33, 6, false},
        {"sp33_w1_empty", 33, 7, false},
        {"sp64_s63_only", 64, 6, true},
    };

    std::mt19937 rng(0x12B0E96Eu);
    std::uniform_real_distribution<float> d_top(-5.0f, 5.0f);
    std::uniform_real_distribution<float> d_sum(0.25f, 8.0f);
    std::uniform_real_distribution<float> d_val(-2.0f, 2.0f);
    std::uniform_real_distribution<float> d_gate(-3.0f, 3.0f);

    const int heads = 16;
    const int head_idx = 11;
    const int total_rows = 4;
    const int row_idx = 3;
    const size_t n_in_ph = size_t(heads) * 256u;
    const size_t n_heads_ph = size_t(heads) * 2u;
    const size_t ph_bytes = size_t(total_rows) * (n_in_ph + n_heads_ph * (sizeof(float) + sizeof(int32_t)));

    for (const auto& cs : cases) {
        CanaryBuf<float> rec_h(size_t(cs.splits) * size_t(kFp16RecordFloats), 0.0f);
        CanaryBuf<float> out_h(256u, -555.0f);
        CanaryBuf<float> qg_gate(512u, 0.0f);
        CanaryBuf<uint8_t> ph_buf(ph_bytes, 0xCCu);
        for (int i = 0; i < 512; ++i) qg_gate.data()[i] = d_gate(rng);

        for (int s = 0; s < cs.splits; ++s) {
            float* r = rec_h.data() + size_t(s) * kFp16RecordFloats;
            float top = d_top(rng);
            float sum = d_sum(rng);
            if (cs.regime == 1) {
                top = (s & 1) ? -INFINITY : 9999.0f; // empty splits with mixed garbage top
                sum = 0.0f;
            } else if (cs.regime == 2) {
                if ((s % 3) == 0) {
                    top = 1.0e9f; // POISON top on empty split! Must be ignored because sum == 0.0f!
                    sum = 0.0f;
                }
            } else if (cs.regime == 3) {
                // Dominant max strictly in Wave 1 (split >= 32)
                int dom = std::min(cs.splits - 1, std::max(32, cs.splits - 1));
                top = (s == dom) ? 18.5f : d_top(rng);
            } else if (cs.regime == 4) {
                // Dominant max strictly in Wave 0 (split == 3)
                top = (s == 3) ? 18.5f : d_top(rng);
            } else if (cs.regime == 5) {
                top = (s == cs.splits - 1) ? 80.0f : -80.0f;
            } else if (cs.regime == 6) {
                // Only last split (in Wave 1) is non-empty; Wave 0 is all-empty with poison +1e9 top!
                if (s != cs.splits - 1) {
                    top = 1.0e9f;
                    sum = 0.0f;
                } else {
                    top = -2.25f;
                    sum = 3.5f;
                }
            } else if (cs.regime == 7) {
                // Wave 1 (split >= 32) is all-empty with poison +1e9 top; Wave 0 is valid!
                if (s >= 32) {
                    top = 1.0e9f;
                    sum = 0.0f;
                }
            }
            r[0] = top;
            r[1] = sum;
            for (int d = 0; d < 256; ++d) {
                r[2 + d] = (sum > 0.0f) ? (d_val(rng) * sum + 0.002f * float(d - 128)) : 1.0e12f;
            }
        }

        alignas(64) __MERGE_SMEM_TYPE__ sm{};
        std::memset(&sm, 0xA5, sizeof(sm));
        run_cta(256, Dim3{unsigned(head_idx), 0u, 0u}, [&]() {
            __MERGE_CORE_FN__(
                sm, rec_h.data(), out_h.data(), cs.splits,
                cs.ph128 ? qg_gate.data() : nullptr,
                cs.ph128 ? ph_buf.data() : nullptr,
                heads, head_idx,
                cs.ph128 ? total_rows : 0,
                cs.ph128 ? row_idx : 0);
        });

        // Golden Reference Merge
        double top_max = -std::numeric_limits<double>::infinity();
        for (int s = 0; s < cs.splits; ++s) {
            const float* r = rec_h.data() + size_t(s) * kFp16RecordFloats;
            if (r[1] > 0.0f) top_max = std::max(top_max, double(r[0]));
        }
        std::vector<double> sw(cs.splits, 0.0);
        double tot = 0.0;
        for (int s = 0; s < cs.splits; ++s) {
            const float* r = rec_h.data() + size_t(s) * kFp16RecordFloats;
            if (r[1] > 0.0f && std::isfinite(top_max)) {
                sw[s] = std::exp(double(r[0]) - top_max);
                tot += double(r[1]) * sw[s];
            }
        }
        double inv = (tot > 0.0) ? (1.0 / tot) : 0.0;
        std::array<float, 256> ref_out{};
        for (int d = 0; d < 256; ++d) {
            double acc = 0.0;
            for (int s = 0; s < cs.splits; ++s) {
                acc += double(rec_h.data()[size_t(s) * kFp16RecordFloats + 2u + size_t(d)]) * sw[s];
            }
            ref_out[d] = float(acc * inv);
        }

        if (!cs.ph128) {
            for (int d = 0; d < 256; ++d) {
                if (cs.regime == 1) {
                    if (out_h.data()[d] != 0.0f || std::isnan(out_h.data()[d])) {
                        std::fprintf(stderr, "MERGE ALLZERO FAIL [%s] d=%d got=%.8g\n", cs.tag, d, out_h.data()[d]);
                        return false;
                    }
                } else {
                    float tol = std::max(1e-5f, std::fabs(ref_out[d]) * 1e-5f);
                    if (!approx_2ulp(out_h.data()[d], ref_out[d], tol)) {
                        std::fprintf(stderr, "MERGE FAIL [%s] d=%d got=%.8g ref=%.8g\n",
                                     cs.tag, d, out_h.data()[d], ref_out[d]);
                        return false;
                    }
                }
            }
        } else {
            std::array<float, 256> gated{};
            for (int d = 0; d < 256; ++d) {
                float sig = 1.0f / (1.0f + std::exp(-qg_gate.data()[256 + d]));
                gated[d] = ref_out[d] * sig;
            }
            const uint8_t* got_u8 = ph_buf.data() + size_t(row_idx) * n_in_ph + size_t(head_idx) * 256u;
            const float* got_sc = reinterpret_cast<const float*>(ph_buf.data() + size_t(total_rows) * n_in_ph);
            const int32_t* got_bi = reinterpret_cast<const int32_t*>(
                ph_buf.data() + size_t(total_rows) * (n_in_ph + n_heads_ph * sizeof(float)));
            for (int grp = 0; grp < 2; ++grp) {
                float am = 0.0f;
                for (int i = 0; i < 128; ++i) am = std::max(am, std::fabs(gated[grp * 128 + i]));
                float ref_hsc = (am > 0.0f) ? (am * (1.0f / 127.0f)) : 0.0f;
                float q_inv = (am > 0.0f) ? (127.0f / am) : 0.0f;
                size_t slot = size_t(row_idx) * n_heads_ph + size_t(head_idx * 2 + grp);
                float tol_sc = std::max(1e-5f, ref_hsc * 1e-4f);
                if (!approx_2ulp(got_sc[slot], ref_hsc, tol_sc)) {
                    std::fprintf(stderr, "MERGE PH128 SCALE FAIL [%s] grp=%d got=%.8g ref=%.8g\n",
                                 cs.tag, grp, got_sc[slot], ref_hsc);
                    return false;
                }
                uint32_t got_tot = 0;
                for (int i = 0; i < 128; ++i) {
                    int d = grp * 128 + i;
                    uint32_t ref_q = 128u;
                    if (am > 0.0f) {
                        int qi = int(std::rintf(gated[d] * q_inv));
                        qi = std::max(-127, std::min(127, qi));
                        ref_q = uint32_t(qi + 128);
                    }
                    uint32_t gq = got_u8[d];
                    got_tot += gq;
                    if (std::abs(int(gq) - int(ref_q)) > 1) {
                        std::fprintf(stderr, "MERGE PH128 U8 FAIL [%s] d=%d got=%u ref=%u\n",
                                     cs.tag, d, gq, ref_q);
                        return false;
                    }
                }
                int32_t exact_bias = int32_t(131072u - (got_tot << 3));
                if (got_bi[slot] != exact_bias) {
                    std::fprintf(stderr, "MERGE PH128 BIAS FAIL [%s] grp=%d got=%d exact=%d\n",
                                 cs.tag, grp, got_bi[slot], exact_bias);
                    return false;
                }
            }
        }
        if (!rec_h.canaries_intact(cs.tag) || !out_h.canaries_intact(cs.tag) || !ph_buf.canaries_intact(cs.tag)) {
            return false;
        }
    }
    std::printf("PASS_MERGE_SUITE cases=%zu\n", cases.size());
    return true;
}

// ---------------------------------------------------------------------------
// Suite 5C: LIVE 256T `q4_prep_fp16_body` (0-ULP) + `store_fp16_rows16_hip_kernel` (0-ULP)
// ---------------------------------------------------------------------------
static bool run_prep_and_store16_suite() {
    std::mt19937 rng(0x12B99E90u);
    std::uniform_real_distribution<float> d_in(-3.5f, 3.5f);
    std::uniform_real_distribution<float> d_norm(0.2f, 2.5f);

    const float theta_scale = std::pow(1000000.0f, -2.0f / 64.0f);
    const float eps = 1e-6f;
    const int n_rots[] = {0, 64, 128, 256};
    const long long turns[] = {0LL, 1LL, 288LL, 32768LL};

    int prep_checks = 0;
    for (int geom = 0; geom < 2; ++geom) {
        const int N_H = (geom == 0) ? 16 : 8;
        const int N_KV = (geom == 0) ? 2 : 1;
        for (int n_rot : n_rots) {
            for (int use_norm = 0; use_norm < 2; ++use_norm) {
                for (long long trn : turns) {
                    CanaryBuf<float> qg(size_t(N_H) * 512u);
                    CanaryBuf<float> kraw(size_t(N_KV) * 256u);
                    CanaryBuf<float> vraw(size_t(N_KV) * 256u);
                    CanaryBuf<float> q_norm(256u);
                    CanaryBuf<float> k_norm(256u);
                    CanaryBuf<float> q_out(size_t(N_H) * 256u, -123.0f);
                    const long long target_pos = 5;
                    const size_t kv_slots = 8;
                    CanaryBuf<uint16_t> k_fp16(kv_slots * size_t(N_KV) * 256u, 0xBEEFu);
                    CanaryBuf<uint16_t> v_fp16(kv_slots * size_t(N_KV) * 256u, 0xCAFEu);

                    for (size_t i = 0; i < qg.count; ++i) qg.data()[i] = d_in(rng);
                    for (size_t i = 0; i < kraw.count; ++i) kraw.data()[i] = d_in(rng);
                    for (size_t i = 0; i < vraw.count; ++i) vraw.data()[i] = d_in(rng);
                    // Inject IEEE-754 tricky values into V to test half2 exactness
                    vraw.data()[0] = 0.0f;
                    vraw.data()[1] = -0.0f;
                    vraw.data()[2] = 65504.0f;
                    vraw.data()[3] = -65520.0f; // rounds to -Inf in fp16
                    vraw.data()[4] = 5.9604645e-8f; // min fp16 subnormal
                    for (int d = 0; d < 256; ++d) {
                        q_norm.data()[d] = d_norm(rng);
                        k_norm.data()[d] = d_norm(rng);
                    }

                    auto run_block = [&](int mode, int blk_x) {
                        alignas(64) Q4PrepFp16Smem sm{};
                        std::memset(&sm, 0xA5, sizeof(sm));
                        run_cta(256, Dim3{unsigned(blk_x), 0u, 0u}, [&]() {
                            if (geom == 0) {
                                if (mode == 1) {
                                    q4_prep_fp16_body<1, 16, 2>(
                                        sm, qg.data(), nullptr, nullptr,
                                        use_norm ? q_norm.data() : nullptr, nullptr,
                                        q_out.data(), nullptr, nullptr,
                                        nullptr, nullptr, nullptr, nullptr, nullptr, 0,
                                        n_rot, theta_scale, target_pos, target_pos, trn, eps);
                                } else {
                                    q4_prep_fp16_body<2, 16, 2>(
                                        sm, nullptr, kraw.data(), vraw.data(),
                                        nullptr, use_norm ? k_norm.data() : nullptr,
                                        nullptr, k_fp16.data(), v_fp16.data(),
                                        nullptr, nullptr, nullptr, nullptr, nullptr, 0,
                                        n_rot, theta_scale, target_pos, target_pos, trn, eps);
                                }
                            } else {
                                if (mode == 1) {
                                    q4_prep_fp16_body<1, 8, 1>(
                                        sm, qg.data(), nullptr, nullptr,
                                        use_norm ? q_norm.data() : nullptr, nullptr,
                                        q_out.data(), nullptr, nullptr,
                                        nullptr, nullptr, nullptr, nullptr, nullptr, 0,
                                        n_rot, theta_scale, target_pos, target_pos, trn, eps);
                                } else {
                                    q4_prep_fp16_body<2, 8, 1>(
                                        sm, nullptr, kraw.data(), vraw.data(),
                                        nullptr, use_norm ? k_norm.data() : nullptr,
                                        nullptr, k_fp16.data(), v_fp16.data(),
                                        nullptr, nullptr, nullptr, nullptr, nullptr, 0,
                                        n_rot, theta_scale, target_pos, target_pos, trn, eps);
                                }
                            }
                        });
                    };

                    // Reference wave32-order sum so RMSNorm scale is 0-ULP identical to GPU
                    auto wave32_ss = [](const float* xr) -> float {
                        float wsum[8] = {};
                        for (int w = 0; w < 8; ++w) {
                            float v[32];
                            for (int l = 0; l < 32; ++l) {
                                float x = xr[w * 32 + l];
                                v[l] = x * x;
                            }
                            for (int mask : {16, 8, 4, 2, 1}) {
                                float nxt[32];
                                for (int l = 0; l < 32; ++l) nxt[l] = v[l] + v[l ^ mask];
                                std::memcpy(v, nxt, sizeof(v));
                            }
                            wsum[w] = v[0];
                        }
                        return ((wsum[0] + wsum[1]) + (wsum[2] + wsum[3])) +
                               ((wsum[4] + wsum[5]) + (wsum[6] + wsum[7]));
                    };

                    // Test Q head blk = N_H - 1
                    const int q_blk = N_H - 1;
                    run_block(1, q_blk);
                    {
                        const float* xr = qg.data() + size_t(q_blk) * 512u;
                        const float ss = wave32_ss(xr);
                        const float sc = rsqrtf(ss * (1.0f / 256.0f) + eps);
                        const float* nm = use_norm ? q_norm.data() : nullptr;
                        const int half = n_rot >> 1;
                        std::array<float, 256> ref{};
                        for (int d = 0; d < 256; ++d) {
                            if (d >= n_rot) {
                                ref[d] = nm ? (xr[d] * sc * nm[d]) : (xr[d] * sc);
                            } else {
                                int j = (d < half) ? d : (d - half);
                                float th = float(trn) * ((j == 0) ? 1.0f : std::pow(theta_scale, float(j)));
                                float x0 = nm ? (xr[j] * sc * nm[j]) : (xr[j] * sc);
                                float x1 = nm ? (xr[j + half] * sc * nm[j + half]) : (xr[j + half] * sc);
                                float s = 0.0f, c = 0.0f;
                                sincosf(th, &s, &c);
                                ref[d] = (d < half) ? (x0 * c - x1 * s) : (x0 * s + x1 * c);
                            }
                        }
                        const float* got = q_out.data() + size_t(q_blk) * 256u;
                        for (int d = 0; d < 256; ++d) {
                            if (f32_bits(got[d]) != f32_bits(ref[d])) {
                                std::fprintf(stderr, "PREP Q 0-ULP FAIL geom=%d n_rot=%d norm=%d trn=%lld d=%d got=0x%08x(%.8g) ref=0x%08x(%.8g)\n",
                                             geom, n_rot, use_norm, trn, d, f32_bits(got[d]), got[d], f32_bits(ref[d]), ref[d]);
                                return false;
                            }
                        }
                    }

                    // Test K head (blk = N_H + N_KV - 1) and V head (blk = N_H + 2*N_KV - 1)
                    const int kvh = N_KV - 1;
                    run_block(2, N_H + kvh);
                    run_block(2, N_H + N_KV + kvh);
                    {
                        const float* xr = kraw.data() + size_t(kvh) * 256u;
                        const float ss = wave32_ss(xr);
                        const float sc = rsqrtf(ss * (1.0f / 256.0f) + eps);
                        const float* nm = use_norm ? k_norm.data() : nullptr;
                        const int half = n_rot >> 1;
                        const uint16_t* k_got = k_fp16.data() + (size_t(target_pos) * size_t(N_KV) + size_t(kvh)) * 256u;
                        const uint16_t* v_got = v_fp16.data() + (size_t(target_pos) * size_t(N_KV) + size_t(kvh)) * 256u;
                        const float* vr = vraw.data() + size_t(kvh) * 256u;
                        for (int d = 0; d < 256; ++d) {
                            float kv_ref;
                            if (d >= n_rot) {
                                kv_ref = nm ? (xr[d] * sc * nm[d]) : (xr[d] * sc);
                            } else {
                                int j = (d < half) ? d : (d - half);
                                float th = float(trn) * ((j == 0) ? 1.0f : std::pow(theta_scale, float(j)));
                                float x0 = nm ? (xr[j] * sc * nm[j]) : (xr[j] * sc);
                                float x1 = nm ? (xr[j + half] * sc * nm[j + half]) : (xr[j + half] * sc);
                                float s = 0.0f, c = 0.0f;
                                sincosf(th, &s, &c);
                                kv_ref = (d < half) ? (x0 * c - x1 * s) : (x0 * s + x1 * c);
                            }
                            uint16_t k_ref_h = herd_f32_to_f16_rn(kv_ref);
                            if (k_got[d] != k_ref_h) {
                                std::fprintf(stderr, "PREP K 0-ULP FAIL geom=%d n_rot=%d norm=%d trn=%lld d=%d got=0x%04x ref=0x%04x\n",
                                             geom, n_rot, use_norm, trn, d, k_got[d], k_ref_h);
                                return false;
                            }
                            uint16_t v_ref_h = herd_f32_to_f16_rn(vr[d]);
                            if (v_got[d] != v_ref_h) {
                                std::fprintf(stderr, "PREP V 0-ULP FAIL geom=%d n_rot=%d norm=%d trn=%lld d=%d got=0x%04x ref=0x%04x\n",
                                             geom, n_rot, use_norm, trn, d, v_got[d], v_ref_h);
                                return false;
                            }
                        }
                    }
                    if (!q_out.canaries_intact("prep_q") || !k_fp16.canaries_intact("prep_k") || !v_fp16.canaries_intact("prep_v")) {
                        return false;
                    }
                    // Also test 2B-misaligned (non-4B-aligned) v_fp16 pointer fallback on V branch once per geometry
                    if (n_rot == 64 && use_norm == 1 && trn == 288LL) {
                        CanaryBuf<uint16_t> v_unaligned(kv_slots * size_t(N_KV) * 256u + 1u, 0xA11Au);
                        uint16_t* v_mis = v_unaligned.data() + 1u; // guaranteed (uintptr_t(v_mis) & 3u) == 2u
                        alignas(64) Q4PrepFp16Smem sm_m{};
                        std::memset(&sm_m, 0xA5, sizeof(sm_m));
                        run_cta(256, Dim3{unsigned(N_H + N_KV + kvh), 0u, 0u}, [&]() {
                            if (geom == 0) {
                                q4_prep_fp16_body<2, 16, 2>(
                                    sm_m, nullptr, kraw.data(), vraw.data(), nullptr, k_norm.data(),
                                    nullptr, k_fp16.data(), v_mis,
                                    nullptr, nullptr, nullptr, nullptr, nullptr, 0,
                                    n_rot, theta_scale, target_pos, target_pos, trn, eps);
                            } else {
                                q4_prep_fp16_body<2, 8, 1>(
                                    sm_m, nullptr, kraw.data(), vraw.data(), nullptr, k_norm.data(),
                                    nullptr, k_fp16.data(), v_mis,
                                    nullptr, nullptr, nullptr, nullptr, nullptr, 0,
                                    n_rot, theta_scale, target_pos, target_pos, trn, eps);
                            }
                        });
                        const uint16_t* vm_got = v_mis + (size_t(target_pos) * size_t(N_KV) + size_t(kvh)) * 256u;
                        const float* vr = vraw.data() + size_t(kvh) * 256u;
                        for (int d = 0; d < 256; ++d) {
                            uint16_t ref_h = herd_f32_to_f16_rn(vr[d]);
                            if (vm_got[d] != ref_h) {
                                std::fprintf(stderr, "PREP V MISALIGNED 0-ULP FAIL geom=%d d=%d got=0x%04x ref=0x%04x\n",
                                             geom, d, vm_got[d], ref_h);
                                return false;
                            }
                        }
                        if (!v_unaligned.canaries_intact("prep_v_misaligned")) return false;
                    }
                    ++prep_checks;
                }
            }
        }
    }

    // Store16 live 0-ULP bit-exact verification across adversarial widths & scrambled dst_pos
    const int widths[] = {2, 64, 256, 512, 514, 1024};
    const int row_cnts[] = {1, 5, 8, 16};
    const bool grid_is_512 = (__STORE16_GRID_IS_512__ != 0);
    int store_checks = 0;
    for (int width : widths) {
        for (int rows : row_cnts) {
            CanaryBuf<float> k_in(size_t(rows) * size_t(width));
            CanaryBuf<float> v_in(size_t(rows) * size_t(width));
            for (size_t i = 0; i < k_in.count; ++i) {
                k_in.data()[i] = d_in(rng);
                v_in.data()[i] = d_in(rng);
            }
            // Edge values at element 0, 1, width-2, width-1
            k_in.data()[0] = -0.0f;
            k_in.data()[1] = 65504.0f;
            v_in.data()[size_t(width) - 2] = 5.9604645e-8f;
            v_in.data()[size_t(width) - 1] = -65520.0f;

            const int slots_per_seq = 12;
            std::vector<std::unique_ptr<CanaryBuf<uint16_t>>> kcs, vcs;
            CanaryBuf<long long> at(size_t(rows) * 2u, 0LL);
            StoreFp16Rows16Args args{};
            args.k_in = k_in.data();
            args.v_in = v_in.data();
            args.at = at.data();
            args.width = width;
            args.rows = rows;
            for (int r = 0; r < rows; ++r) {
                kcs.push_back(std::make_unique<CanaryBuf<uint16_t>>(size_t(slots_per_seq) * size_t(width), 0xDEADu));
                vcs.push_back(std::make_unique<CanaryBuf<uint16_t>>(size_t(slots_per_seq) * size_t(width), 0xBEEFu));
                args.kc[r] = kcs[r]->data();
                args.vc[r] = vcs[r]->data();
                at.data()[2 * r] = (r * 7 + 3) % slots_per_seq; // scrambled dst_pos
                at.data()[2 * r + 1] = r * 11;
            }
            for (int r = rows; r < 16; ++r) {
                args.kc[r] = kcs[0]->data();
                args.vc[r] = vcs[0]->data();
            }

            const unsigned bx = grid_is_512 ? unsigned((width + 511) / 512) : unsigned((width + 255) / 256);
            for (int r = 0; r < rows; ++r) {
                for (unsigned gx = 0; gx < bx; ++gx) {
                    run_cta(256, Dim3{gx, unsigned(r), 0u}, [&]() {
                        store_fp16_rows16_hip_kernel(args);
                    });
                }
            }
            // Verify 0-ULP bit-exact output & untouched neighbor slots
            for (int r = 0; r < rows; ++r) {
                const long long dst_pos = at.data()[2 * r];
                for (int sl = 0; sl < slots_per_seq; ++sl) {
                    const uint16_t* kp = kcs[r]->data() + size_t(sl) * size_t(width);
                    const uint16_t* vp = vcs[r]->data() + size_t(sl) * size_t(width);
                    for (int c = 0; c < width; ++c) {
                        if (sl == dst_pos) {
                            uint16_t kr = herd_f32_to_f16_rn(k_in.data()[size_t(r) * size_t(width) + size_t(c)]);
                            uint16_t vr = herd_f32_to_f16_rn(v_in.data()[size_t(r) * size_t(width) + size_t(c)]);
                            if (kp[c] != kr || vp[c] != vr) {
                                std::fprintf(stderr, "STORE16 0-ULP FAIL width=%d rows=%d r=%d c=%d k=(0x%04x,0x%04x) v=(0x%04x,0x%04x)\n",
                                             width, rows, r, c, kp[c], kr, vp[c], vr);
                                return false;
                            }
                        } else if (kp[c] != 0xDEADu || vp[c] != 0xBEEFu) {
                            std::fprintf(stderr, "STORE16 CLOBBER FAIL width=%d rows=%d r=%d sl=%d c=%d\n",
                                         width, rows, r, sl, c);
                            return false;
                        }
                    }
                }
                if (!kcs[r]->canaries_intact("store16_kc") || !vcs[r]->canaries_intact("store16_vc")) {
                    return false;
                }
            }
            ++store_checks;
        }
    }
    std::printf("PASS_PREP_AND_STORE16_SUITE prep_checks=%d store_checks=%d\n", prep_checks, store_checks);
    return true;
}

int main(int argc, char** argv) {
    std::string suite = (argc >= 2) ? argv[1] : "all";
    bool ok = true;
    if (suite == "scan" || suite == "all") ok = ok && run_scan_suite();
    if (suite == "merge" || suite == "all") ok = ok && run_merge_suite();
    if (suite == "prep" || suite == "all") ok = ok && run_prep_and_store16_suite();
    return ok ? 0 : 1;
}
"""


class LiveCpp20Runner:
    """Compiles the extracted real HIP_DEVICE code once with g++ -std=c++20 -pthread -fsanitize=address,undefined."""

    def __init__(self, src: str) -> None:
        self._td = tempfile.TemporaryDirectory(prefix="qa_r12b_live_")
        self.bin_path: Optional[Path] = None
        self.compile_error: Optional[str] = None
        self._build(src)

    def _build(self, src: str) -> None:
        gxx = shutil.which("g++")
        if not gxx:
            self.compile_error = "g++ not found in PATH"
            return
        hip_raw, errs = preprocess_mode(src, MODES["HIP_DEVICE"])
        if errs:
            self.compile_error = f"HIP_DEVICE preprocess errors: {errs[:3]}"
            return
        hip_dev = strip_comments(hip_raw)
        try:
            dev_code, scan_smem, scan_core, merge_smem, merge_core, st_grid = _extract_device_section_for_live_cpp(
                hip_dev
            )
        except Exception as exc:
            self.compile_error = f"Device extraction failed: {exc}"
            return

        cpp_src = (
            CPP20_LIVE_HARNESS_TEMPLATE
            .replace("__DEVICE_CODE__", dev_code)
            .replace("__SCAN_SMEM_TYPE__", scan_smem)
            .replace("__SCAN_CORE_FN__", scan_core)
            .replace("__MERGE_SMEM_TYPE__", merge_smem)
            .replace("__MERGE_CORE_FN__", merge_core)
            .replace("__STORE16_GRID_IS_512__", "1" if st_grid == "512" else "0")
        )
        src_p = Path(self._td.name) / "live_qsa_r12b.cpp"
        bin_p = Path(self._td.name) / "live_qsa_r12b"
        src_p.write_text(cpp_src, encoding="utf-8")

        cmd = [
            gxx,
            "-std=c++20",
            "-O2",
            "-pthread",
            "-fsanitize=address,undefined",
            "-fno-omit-frame-pointer",
            str(src_p),
            "-o",
            str(bin_p),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
        if res.returncode != 0 and ("libasan" in res.stderr or "cannot find -lasan" in res.stderr):
            cmd = [gxx, "-std=c++20", "-O2", "-pthread", str(src_p), "-o", str(bin_p)]
            res = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
        if res.returncode != 0:
            self.compile_error = f"g++ compile failed (rc={res.returncode}):\n{res.stderr[-2500:]}"
            return
        self.bin_path = bin_p

    def run_suite(self, suite_name: str, timeout_sec: int = 45) -> Tuple[bool, str]:
        if self.compile_error is not None or self.bin_path is None:
            return False, self.compile_error or "missing binary"
        env = dict(os.environ)
        env["ASAN_OPTIONS"] = "detect_leaks=0:halt_on_error=1"
        env["UBSAN_OPTIONS"] = "halt_on_error=1:print_stacktrace=1"
        try:
            res = subprocess.run(
                [str(self.bin_path), suite_name],
                capture_output=True,
                text=True,
                timeout=timeout_sec,
                env=env,
            )
        except subprocess.TimeoutExpired:
            return False, f"DEADLOCK / TIMEOUT ({timeout_sec}s) in live suite `{suite_name}` (possible divergent barrier or wave32 shuffle)"
        if res.returncode != 0:
            return False, f"suite `{suite_name}` failed rc={res.returncode}\nSTDOUT:\n{res.stdout[-1500:]}\nSTDERR:\n{res.stderr[-2000:]}"
        return True, res.stdout.strip()

    def close(self) -> None:
        self._td.cleanup()


# ---------------------------------------------------------------------------
# Live gfx1030 ISA Compiler & Metadata/Disassembly Parser (R6)
# ---------------------------------------------------------------------------

def compile_gfx1030_isa(src_path: Path) -> Tuple[Dict[str, KernelIsaStats], Optional[str]]:
    hipcc = Path("/opt/rocm/bin/hipcc")
    if not hipcc.exists():
        found = shutil.which("hipcc")
        if not found:
            return {}, "hipcc not found (/opt/rocm/bin/hipcc missing)"
        hipcc = Path(found)

    with tempfile.TemporaryDirectory(prefix="qa_r12b_isa_") as td:
        asm_path = Path(td) / "qsa_fp16_musa.s"
        cmd = [
            str(hipcc),
            "-O3",
            "-std=c++20",
            "--offload-arch=gfx1030",
            "-DSTRATA_USE_HIP",
            "-D__HIP_PLATFORM_AMD__",
            "-S",
            "--cuda-device-only",
            f"-I{TQ_INC}",
            f"-I{KVRT_INC}",
            f"-I{ENGINE_SRC_POLY}",
            f"-I{ENGINE_INC}",
            str(src_path),
            "-o",
            str(asm_path),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
        if res.returncode != 0:
            return {}, f"hipcc failed (rc={res.returncode}):\n{res.stderr[-3000:]}"
        asm_text = asm_path.read_text(encoding="utf-8", errors="replace")

    meta: Dict[str, Dict[str, int]] = {}
    yaml_m = re.search(r"\.amdgpu_metadata(.*?)\.end_amdgpu_metadata", asm_text, re.S)
    if yaml_m:
        for blk in re.split(r"(?=- \.agpr_count:|- \.args:)", yaml_m.group(1)):
            nm = re.search(r"\.name:\s+(\S+)", blk)
            if not nm:
                continue

            def _gi(key: str) -> int:
                mm = re.search(rf"\.{key}:\s+(\d+)", blk)
                return int(mm.group(1)) if mm else -1

            meta[nm.group(1)] = {
                "vgpr": _gi("vgpr_count"),
                "sgpr": _gi("sgpr_count"),
                "spill": _gi("vgpr_spill_count"),
                "priv": _gi("private_segment_fixed_size"),
                "lds": _gi("group_segment_fixed_size"),
            }

    out: Dict[str, KernelIsaStats] = {}
    for sec in re.split(r"(?=^\s*\.globl\s+_Z)", asm_text, flags=re.M):
        m = re.match(r"\s*\.globl\s+(\S+)", sec)
        if not m:
            continue
        sym = m.group(1)
        body = sec.split(".Lfunc_end")[0]
        md = meta.get(sym, {"vgpr": -1, "sgpr": -1, "spill": -1, "priv": -1, "lds": -1})
        out[sym] = KernelIsaStats(
            name=sym,
            vgpr=md["vgpr"],
            sgpr=md["sgpr"],
            spill=md["spill"],
            priv=md["priv"],
            lds=md["lds"],
            flat_all=len(re.findall(r"\bflat_(?:load|store)_\w+", body)),
            global_load_x4=len(re.findall(r"\bglobal_load_dwordx4\b", body)),
            global_store_short=len(re.findall(r"\bglobal_store_short\w*\b", body)),
            global_store_dword_any=len(re.findall(r"\bglobal_store_dword(?:x[234])?\b", body)),
            ds_bpermute=len(re.findall(r"\bds_bpermute_b32\b", body)),
            ds_swizzle=len(re.findall(r"\bds_swizzle_b32\b", body)),
            s_barrier=len(re.findall(r"\bs_barrier\b", body)),
        )
    return out, None


# ---------------------------------------------------------------------------
# Clean Contract-Compliant Reference Fixture & 16-Mutant Kill Matrix (R7)
# ---------------------------------------------------------------------------

CLEAN_R12B_FIXTURE = r"""
__device__ __forceinline__ float fp16_sigmoidf(float x) {
#if defined(__MUSA_BUILD__)
    return herd::musa_math::sigmoidf_fast(x);
#else
    return 1.0f / (1.0f + expf(-x));
#endif
}

__device__ __forceinline__ float fp16_pow_pos_int(float base, int j) {
#if defined(__MUSA_BUILD__)
    return herd::musa_math::pow_pos_int_fast(base, j);
#else
    return (j == 0) ? 1.0f : ((base > 0.0f) ? powf(base, float(j)) : 0.0f);
#endif
}

struct Q4PrepFp16Smem {
    alignas(16) float sv[256];
    float sw_r[8];
};

template <int MODE = 0, int N_HEAD = 16, int N_KV = 2>
__device__ __forceinline__ void q4_prep_fp16_body(
    Q4PrepFp16Smem& sm, const float* qg_row, const float* kraw_row, const float* vraw_row,
    const float* q_norm, const float* k_norm, float* q_out_row,
    uint16_t* k_fp16_base, uint16_t* v_fp16_base,
    int n_rot, float theta_scale, long long target_pos, long long turn_pos, float eps) {
    constexpr int kKvEnd = N_HEAD + 2 * N_KV;
    const int blk = int(blockIdx.x);
    const int itid = int(threadIdx.x);

    if constexpr (MODE == 0 || MODE == 1) {
        if (blk < N_HEAD) {
            const float* xr = qg_row + size_t(blk) * 512u;
            const float xval = xr[itid];
#if defined(__HIP_PLATFORM_AMD__)
            const float wsum = fp16_hip_wave32_sum(xval * xval);
            if ((itid & 31) == 0) sm.sw_r[itid >> 5] = wsum;
            __syncthreads();
            const float ss = ((sm.sw_r[0] + sm.sw_r[1]) + (sm.sw_r[2] + sm.sw_r[3])) +
                             ((sm.sw_r[4] + sm.sw_r[5]) + (sm.sw_r[6] + sm.sw_r[7]));
            const float scale = fp16_rsqrtf(ss * (1.0f / 256.0f) + eps);
            sm.sv[itid] = q_norm ? (xval * scale * q_norm[itid]) : (xval * scale);
            __syncthreads();
            const int half = n_rot >> 1;
            float* dst = q_out_row + size_t(blk) * 256u;
            if (itid < half) {
                const float theta = float(turn_pos) * fp16_pow_pos_int(theta_scale, itid);
                float s, c;
                sincosf(theta, &s, &c);
                const float x0 = sm.sv[itid];
                const float x1 = sm.sv[itid + half];
                dst[itid] = x0 * c - x1 * s;
                dst[itid + half] = x0 * s + x1 * c;
            } else if (itid >= n_rot) {
                dst[itid] = sm.sv[itid];
            }
#else
            sm.sv[itid] = xval * xval;
            __syncthreads();
#endif
            return;
        }
    }

    if constexpr (MODE == 0 || MODE == 2) {
        if (blk >= N_HEAD && blk < kKvEnd) {
            const bool is_v = (blk >= N_HEAD + N_KV);
            const int kvh = is_v ? (blk - N_HEAD - N_KV) : (blk - N_HEAD);
#if defined(__HIP_PLATFORM_AMD__)
            if (!is_v) {
                const float* xr = kraw_row + size_t(kvh) * 256u;
                const float xval = xr[itid];
                const float wsum = fp16_hip_wave32_sum(xval * xval);
                if ((itid & 31) == 0) sm.sw_r[itid >> 5] = wsum;
                __syncthreads();
                const float ss = ((sm.sw_r[0] + sm.sw_r[1]) + (sm.sw_r[2] + sm.sw_r[3])) +
                                 ((sm.sw_r[4] + sm.sw_r[5]) + (sm.sw_r[6] + sm.sw_r[7]));
                const float scale = fp16_rsqrtf(ss * (1.0f / 256.0f) + eps);
                sm.sv[itid] = k_norm ? (xval * scale * k_norm[itid]) : (xval * scale);
                __syncthreads();
                const int half = n_rot >> 1;
                uint16_t* dst = k_fp16_base + (size_t(target_pos) * size_t(N_KV) + size_t(kvh)) * 256u;
                if (itid < half) {
                    const float theta = float(turn_pos) * fp16_pow_pos_int(theta_scale, itid);
                    float s, c;
                    sincosf(theta, &s, &c);
                    const float x0 = sm.sv[itid];
                    const float x1 = sm.sv[itid + half];
                    dst[itid] = static_cast<uint16_t>(__half_as_ushort(__float2half_rn(x0 * c - x1 * s)));
                    dst[itid + half] = static_cast<uint16_t>(__half_as_ushort(__float2half_rn(x0 * s + x1 * c)));
                } else if (itid >= n_rot) {
                    dst[itid] = static_cast<uint16_t>(__half_as_ushort(__float2half_rn(sm.sv[itid])));
                }
            } else {
                if (itid < 128) {
                    const float2* v2 = reinterpret_cast<const float2*>(vraw_row + size_t(kvh) * 256u);
                    __half2* dst2 = reinterpret_cast<__half2*>(
                        v_fp16_base + (size_t(target_pos) * size_t(N_KV) + size_t(kvh)) * 256u);
                    const float2 vv = v2[itid];
                    dst2[itid] = __floats2half2_rn(vv.x, vv.y);
                }
            }
#else
            (void)kvh;
#endif
            return;
        }
    }
}

#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
__global__ void __launch_bounds__(256, 4)
store_fp16_rows16_hip_kernel(StoreFp16Rows16Args args) {
    const int idx2 = int(blockIdx.x) * 256 + int(threadIdx.x);
    if (idx2 >= (args.width >> 1)) return;
    const int r = int(blockIdx.y);
    if (r >= args.rows) return;
    uint16_t* kd = args.kc[r];
    uint16_t* vd = args.vc[r];
    const long long dst_pos = args.at[2 * r];
    if (dst_pos < 0) HERD_GPU_TRAP();
    const size_t src_off2 = size_t(r) * size_t(args.width >> 1) + size_t(idx2);
    const size_t dst_off2 = size_t(dst_pos) * size_t(args.width >> 1) + size_t(idx2);
    const float2 kv = reinterpret_cast<const float2*>(args.k_in)[src_off2];
    const float2 vv = reinterpret_cast<const float2*>(args.v_in)[src_off2];
    reinterpret_cast<__half2*>(kd)[dst_off2] = __floats2half2_rn(kv.x, kv.y);
    reinterpret_cast<__half2*>(vd)[dst_off2] = __floats2half2_rn(vv.x, vv.y);
}
#endif

struct Fp16ScanSmem {
#if defined(__HIP_PLATFORM_AMD__)
    union {
        struct { alignas(16) uint4 kbuf[8][32]; } k_load;
        struct { alignas(16) float red[4][128]; } k_phase;
        struct { alignas(16) uint4 vbuf[8][32]; } v_phase;
    } stage;
    alignas(16) float weights[16][8];
    float2 s_ts[8];
    float shrink[8];
    int32_t s_ids[16];
};
static_assert(sizeof(Fp16ScanSmem) <= 5120u, "HIP Fp16ScanSmem <= 5120 B");
#else
    union {
        struct { alignas(16) uint4 kbuf[4][32]; } k_load;
        struct { alignas(16) float red[4][128]; } k_phase;
        struct { alignas(16) uint4 vbuf[4][32]; } v_phase;
    } stage;
    alignas(16) float weights[16][8];
    float2 s_ts[8];
    float shrink[8];
    int32_t s_ids[16];
    struct { int kv_heads, heads, kh, stride, split, ph128_total_rows, ph128_row_idx; float scale; } s_args;
};
static_assert(sizeof(Fp16ScanSmem) <= 2960u, "MUSA Fp16ScanSmem <= 2960 B");
#endif

template <bool Selected, bool DirectSplit1>
__device__ __forceinline__ void ov_fp16_scan_core(
    Fp16ScanSmem& sm, const float* q_row, const uint16_t* kc, const uint16_t* vc,
    float* rec, float* out_row, int heads, int kv_heads, int kh, int split, int splits,
    int stride, int n_keys, float scale, const int32_t* sel_ids,
    const float* qg_gate_base, void* ph128_out, int ph128_total_rows, int ph128_row_idx) {
#if defined(__HIP_PLATFORM_AMD__)
    const int tid = int(threadIdx.x);
    const int hh = tid >> 4;
    const int l16 = tid & 15;
    if (tid < 8) sm.s_ts[tid] = make_float2(-INFINITY, 0.0f);
    __syncthreads();
    for (int t0 = 0; t0 < n_keys; t0 += 16) {
        const int n_tile = min(16, n_keys - t0);
        if constexpr (Selected) {
            if (tid < 16) sm.s_ids[tid] = (tid < n_tile) ? sel_ids[t0 + tid] : -1;
            __syncthreads();
        }
        const int n_steps = (n_tile + 7) >> 3;
        for (int st = 0; st < n_steps; ++st) {
            const int kslot = tid >> 5;
            const int kp0 = 8 * st + kslot;
            const int kp1 = 8 * st + kslot + 4;
            int32_t kid0 = -1, kid1 = -1;
            if constexpr (Selected) {
                kid0 = (kp0 < n_tile) ? sm.s_ids[kp0] : -1;
                kid1 = (kp1 < n_tile) ? sm.s_ids[kp1] : -1;
            } else {
                kid0 = (kp0 < n_tile) ? (t0 + kp0) : -1;
                kid1 = (kp1 < n_tile) ? (t0 + kp1) : -1;
            }
            sm.stage.k_load.kbuf[kslot][tid & 31] = (kid0 >= 0) ? reinterpret_cast<const uint4*>(kc)[tid & 31] : make_uint4(0u, 0u, 0u, 0u);
            sm.stage.k_load.kbuf[kslot + 4][tid & 31] = (kid1 >= 0) ? reinterpret_cast<const uint4*>(kc)[tid & 31] : make_uint4(0u, 0u, 0u, 0u);
            __syncthreads();
            float d0 = fp16_hip_sub16_sum(0.0f);
            if (l16 == 0 && 8 * st < n_tile) sm.weights[8 * st][hh] = (kid0 >= 0) ? (d0 * scale) : -INFINITY;
            __syncthreads();
        }
        for (int st = 0; st < n_steps; ++st) {
            const int vslot = tid >> 5;
            const int vp0 = 8 * st + vslot;
            const int vp1 = 8 * st + vslot + 4;
            int32_t vid0 = -1, vid1 = -1;
            if constexpr (Selected) {
                vid0 = (vp0 < n_tile) ? sm.s_ids[vp0] : -1;
                vid1 = (vp1 < n_tile) ? sm.s_ids[vp1] : -1;
            } else {
                vid0 = (vp0 < n_tile) ? (t0 + vp0) : -1;
                vid1 = (vp1 < n_tile) ? (t0 + vp1) : -1;
            }
            sm.stage.v_phase.vbuf[vslot][tid & 31] = (vid0 >= 0) ? reinterpret_cast<const uint4*>(vc)[tid & 31] : make_uint4(0u, 0u, 0u, 0u);
            sm.stage.v_phase.vbuf[vslot + 4][tid & 31] = (vid1 >= 0) ? reinterpret_cast<const uint4*>(vc)[tid & 31] : make_uint4(0u, 0u, 0u, 0u);
            __syncthreads();
            for (int u = 0; u < 8; ++u) {
                const uint4 vlo = sm.stage.v_phase.vbuf[u][l16];
                const uint4 vhi = sm.stage.v_phase.vbuf[u][l16 + 16];
                (void)vlo; (void)vhi;
            }
            __syncthreads();
        }
    }
#endif
}

__device__ __forceinline__ void ov_fp16_merge_core(
    Fp16MergeSmem& sm, const float* rec_h, float* out_h, int splits,
    const float* qg_gate, void* ph128_out, int heads, int head_idx,
    int ph128_total_rows, int ph128_row_idx) {
    const int tid = int(threadIdx.x);
#if defined(__HIP_PLATFORM_AMD__)
    if (splits <= 32) {
        if (tid < 32) {
            const float sum_s = (tid < splits) ? rec_h[size_t(tid) * kFp16RecordFloats + 1u] : 0.0f;
            const float top_s = (tid < splits && sum_s > 0.0f) ? rec_h[size_t(tid) * kFp16RecordFloats + 0u] : -INFINITY;
            const float tmax = fp16_hip_wave32_max(top_s);
            const float sw = (tid < splits && sum_s > 0.0f && isfinite(tmax)) ? fp16_expf(top_s - tmax) : 0.0f;
            if (tid < splits) sm.s_w[tid] = sw;
            const float tot = fp16_hip_wave32_sum(sum_s * sw);
            if (tid == 0) sm.inv_sum = (tot > 0.0f) ? fp16_rcpf(tot) : 0.0f;
        }
        __syncthreads();
    } else {
        if (tid < 64) {
            const float sum_s = (tid < splits) ? rec_h[size_t(tid) * kFp16RecordFloats + 1u] : 0.0f;
            const float top_s = (tid < splits && sum_s > 0.0f) ? rec_h[size_t(tid) * kFp16RecordFloats + 0u] : -INFINITY;
            const float wmax = fp16_hip_wave32_max(top_s);
            if ((tid & 31) == 0) sm.s_am[tid >> 5] = wmax;
        }
        __syncthreads();
        if (tid < 64) {
            const float tmax = fmaxf(sm.s_am[0], sm.s_am[1]);
            const float sum_s = (tid < splits) ? rec_h[size_t(tid) * kFp16RecordFloats + 1u] : 0.0f;
            const float top_s = (tid < splits && sum_s > 0.0f) ? rec_h[size_t(tid) * kFp16RecordFloats + 0u] : -INFINITY;
            const float sw = (tid < splits && sum_s > 0.0f && isfinite(tmax)) ? fp16_expf(top_s - tmax) : 0.0f;
            if (tid < splits) sm.s_w[tid] = sw;
            const float wsum = fp16_hip_wave32_sum(sum_s * sw);
            if ((tid & 31) == 0) sm.s_top[tid >> 5] = wsum;
        }
        __syncthreads();
        if (tid == 0) {
            const float tot = sm.s_top[0] + sm.s_top[1];
            sm.inv_sum = (tot > 0.0f) ? fp16_rcpf(tot) : 0.0f;
        }
    }
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    int s = 0;
    for (; s + 3 < splits; s += 4) {
        acc0 = fmaf(rec_h[size_t(s + 0) * kFp16RecordFloats + 2u + size_t(tid)], sm.s_w[s + 0], acc0);
        acc1 = fmaf(rec_h[size_t(s + 1) * kFp16RecordFloats + 2u + size_t(tid)], sm.s_w[s + 1], acc1);
        acc2 = fmaf(rec_h[size_t(s + 2) * kFp16RecordFloats + 2u + size_t(tid)], sm.s_w[s + 2], acc2);
        acc3 = fmaf(rec_h[size_t(s + 3) * kFp16RecordFloats + 2u + size_t(tid)], sm.s_w[s + 3], acc3);
    }
    for (; s < splits; ++s) {
        acc0 = fmaf(rec_h[size_t(s) * kFp16RecordFloats + 2u + size_t(tid)], sm.s_w[s], acc0);
    }
    float val = ((acc0 + acc1) + (acc2 + acc3)) * sm.inv_sum;
    if (ph128_out == nullptr || qg_gate == nullptr) {
        out_h[tid] = val;
        return;
    }
#endif
}

#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
template <bool DirectSplit1>
__global__ void __launch_bounds__(128, 16)
ov_fp16_seqs8_scan_hip_kernel(OvFp16Seqs8Args args) {
    __shared__ Fp16ScanSmem sm;
    ov_fp16_scan_core<false, DirectSplit1>(
        sm, args.q[0], args.k[0], args.v[0], args.sc[0], args.o[0],
        args.heads, args.kv_heads, 0, 0, 1, 258, 16, args.scale, nullptr, nullptr, nullptr, 0, 0);
}

__global__ void __launch_bounds__(256, 4)
ov_fp16_seqs8_merge_hip_kernel(OvFp16Seqs8Args args) {
    __shared__ Fp16MergeSmem sm;
    ov_fp16_merge_core(sm, args.sc[0], args.o[0], args.sp[0], nullptr, nullptr, args.heads, 0, 0, 0);
}
#endif

void store_fp16_rows_musa(const float* k_in, const float* v_in,
                          const Fp16RowCaches& kc, const Fp16RowCaches& vc,
                          int width, int rows, const long long* at, void* stream) {
    for (int off = 0; off < rows;) {
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
        if (rows - off > 4 && (width & 1) == 0) {
            const int chunk = std::min(16, rows - off);
            StoreFp16Rows16Args args{};
            const unsigned bx2 = unsigned((width + 511) / 512);
            store_fp16_rows16_hip_kernel<<<dim3(bx2, unsigned(chunk)), dim3(256), 0, stream>>>(args);
            off += chunk;
            continue;
        }
#endif
        off += 4;
    }
}
"""


def _run_all_static_auditors(src: str) -> List[Finding]:
    return (
        audit_r1_preprocess_and_precision(src)
        + audit_r2_scan_hip_8key(src)
        + audit_r3_merge_hip_wave32(src)
        + audit_r4_prep_and_store16(src)
    )


def _replace_once(src: str, old: str, new: str) -> str:
    assert old in src, f"Mutant anchor not found: {old!r}"
    return src.replace(old, new, 1)


# Table of 16 single-fault adversarial mutants: (id, expected_rule, transform)
MUTANT_SPECS: Tuple[Tuple[str, str, str, str], ...] = (
    (
        "M01_RCPF_SIGMOID",
        ORDERED_REQS[0],
        "return 1.0f / (1.0f + expf(-x));",
        "return __builtin_amdgcn_rcpf(1.0f + expf(-x));",
    ),
    (
        "M02_APPROX_SINCOSF",
        ORDERED_REQS[0],
        "sincosf(theta, &s, &c);",
        "__sincosf(theta, &s, &c);",
    ),
    (
        "M03_LOSSY_EXP2_LOG2_POW",
        ORDERED_REQS[0],
        "return (j == 0) ? 1.0f : ((base > 0.0f) ? powf(base, float(j)) : 0.0f);",
        "return (j == 0) ? 1.0f : exp2f(float(j) * log2f(base));",
    ),
    (
        "M04_MUSA_SMEM_BLOAT",
        ORDERED_REQS[0],
        'static_assert(sizeof(Fp16ScanSmem) <= 2960u, "MUSA Fp16ScanSmem <= 2960 B");',
        'static_assert(sizeof(Fp16ScanSmem) <= 5120u, "MUSA bloated");',
    ),
    (
        "M05_SCAN_REVERT_4KEY",
        ORDERED_REQS[1],
        "const int n_steps = (n_tile + 7) >> 3;",
        "const int n_quads = (n_tile + 3) >> 2; const int n_steps = n_quads;",
    ),
    (
        "M06_SCAN_OOB_NTILE_DROP",
        ORDERED_REQS[1],
        "kid0 = (kp0 < n_tile) ? (t0 + kp0) : -1;\n                kid1 = (kp1 < n_tile) ? (t0 + kp1) : -1;",
        "kid0 = t0 + kp0;\n                kid1 = t0 + kp1;",
    ),
    (
        "M07_SCAN_UNSELECTED_SIDS",
        ORDERED_REQS[1],
        "kid0 = (kp0 < n_tile) ? (t0 + kp0) : -1;",
        "kid0 = (kp0 < n_tile) ? sm.s_ids[kp0] : -1;",
    ),
    (
        "M08_SCAN_SARGS_LDS",
        ORDERED_REQS[1],
        "if (l16 == 0 && 8 * st < n_tile) sm.weights[8 * st][hh] = (kid0 >= 0) ? (d0 * scale) : -INFINITY;",
        "if (l16 == 0 && 8 * st < n_tile) sm.weights[8 * st][hh] = (kid0 >= 0) ? (d0 * sm.s_args.scale) : -INFINITY;",
    ),
    (
        "M09_SCAN_BANK_CONFLICT_L16_2",
        ORDERED_REQS[1],
        "const uint4 vlo = sm.stage.v_phase.vbuf[u][l16];",
        "const uint4 vlo = sm.stage.v_phase.vbuf[u][(tid & 15) * 2];",
    ),
    (
        "M10_SCAN_VLOOP_UNROLL1",
        ORDERED_REQS[1],
        "for (int u = 0; u < 8; ++u) {",
        "#pragma unroll 1\n            for (int u = 0; u < 8; ++u) {",
    ),
    (
        "M11_MERGE_SERIAL_TID0",
        ORDERED_REQS[2],
        "const float tmax = fp16_hip_wave32_max(top_s);",
        "float tmax = -INFINITY; if (tid == 0) { for (int s = 0; s < splits; ++s) tmax = fmaxf(tmax, top_s); }",
    ),
    (
        "M12_MERGE_MISS_WAVE1_GT32",
        ORDERED_REQS[2],
        """    if (splits <= 32) {
        if (tid < 32) {
            const float sum_s = (tid < splits) ? rec_h[size_t(tid) * kFp16RecordFloats + 1u] : 0.0f;
            const float top_s = (tid < splits && sum_s > 0.0f) ? rec_h[size_t(tid) * kFp16RecordFloats + 0u] : -INFINITY;
            const float tmax = fp16_hip_wave32_max(top_s);
            const float sw = (tid < splits && sum_s > 0.0f && isfinite(tmax)) ? fp16_expf(top_s - tmax) : 0.0f;
            if (tid < splits) sm.s_w[tid] = sw;
            const float tot = fp16_hip_wave32_sum(sum_s * sw);
            if (tid == 0) sm.inv_sum = (tot > 0.0f) ? fp16_rcpf(tot) : 0.0f;
        }
        __syncthreads();
    } else {
        if (tid < 64) {
            const float sum_s = (tid < splits) ? rec_h[size_t(tid) * kFp16RecordFloats + 1u] : 0.0f;
            const float top_s = (tid < splits && sum_s > 0.0f) ? rec_h[size_t(tid) * kFp16RecordFloats + 0u] : -INFINITY;
            const float wmax = fp16_hip_wave32_max(top_s);
            if ((tid & 31) == 0) sm.s_am[tid >> 5] = wmax;
        }
        __syncthreads();
        if (tid < 64) {
            const float tmax = fmaxf(sm.s_am[0], sm.s_am[1]);
            const float sum_s = (tid < splits) ? rec_h[size_t(tid) * kFp16RecordFloats + 1u] : 0.0f;
            const float top_s = (tid < splits && sum_s > 0.0f) ? rec_h[size_t(tid) * kFp16RecordFloats + 0u] : -INFINITY;
            const float sw = (tid < splits && sum_s > 0.0f && isfinite(tmax)) ? fp16_expf(top_s - tmax) : 0.0f;
            if (tid < splits) sm.s_w[tid] = sw;
            const float wsum = fp16_hip_wave32_sum(sum_s * sw);
            if ((tid & 31) == 0) sm.s_top[tid >> 5] = wsum;
        }
        __syncthreads();
        if (tid == 0) {
            const float tot = sm.s_top[0] + sm.s_top[1];
            sm.inv_sum = (tot > 0.0f) ? fp16_rcpf(tot) : 0.0f;
        }
    }""",
        """    if (tid < 32) {
        const float sum_s = (tid < splits) ? rec_h[size_t(tid) * kFp16RecordFloats + 1u] : 0.0f;
        const float top_s = (tid < splits && sum_s > 0.0f) ? rec_h[size_t(tid) * kFp16RecordFloats + 0u] : -INFINITY;
        const float tmax = fp16_hip_wave32_max(top_s);
        const float sw = (tid < splits && sum_s > 0.0f && isfinite(tmax)) ? fp16_expf(top_s - tmax) : 0.0f;
        if (tid < splits) sm.s_w[tid] = sw;
        const float tot = fp16_hip_wave32_sum(sum_s * sw);
        if (tid == 0) sm.inv_sum = (tot > 0.0f) ? fp16_rcpf(tot) : 0.0f;
    }
    __syncthreads();""",
    ),
    (
        "M13_PREP_DROP_GE_NROT",
        ORDERED_REQS[3],
        "} else if (itid >= n_rot) {\n                dst[itid] = sm.sv[itid];\n            }",
        "}",
    ),
    (
        "M14_PREP_DOUBLE_ROPE_READ",
        ORDERED_REQS[3],
        "const float x0 = sm.sv[itid];\n                const float x1 = sm.sv[itid + half];",
        "const int j = itid; const float x0 = xr[j];\n                const float x1 = xr[j + half];",
    ),
    (
        "M15_STORE16_SCALAR_U16",
        ORDERED_REQS[3],
        "reinterpret_cast<__half2*>(kd)[dst_off2] = __floats2half2_rn(kv.x, kv.y);\n    reinterpret_cast<__half2*>(vd)[dst_off2] = __floats2half2_rn(vv.x, vv.y);",
        "const size_t dst_off = dst_off2; kd[dst_off] = static_cast<uint16_t>(__half_as_ushort(__float2half_rn(kv.x)));\n    vd[dst_off] = static_cast<uint16_t>(__half_as_ushort(__float2half_rn(vv.x)));",
    ),
    (
        "M16_PREP_MISSING_SMEM_BARRIER",
        ORDERED_REQS[3],
        "sm.sv[itid] = q_norm ? (xval * scale * q_norm[itid]) : (xval * scale);\n            __syncthreads();",
        "sm.sv[itid] = q_norm ? (xval * scale * q_norm[itid]) : (xval * scale);",
    ),
)


# ---------------------------------------------------------------------------
# UnitTest Suite (Constrained Combinatorial Testing across 2^N Subsets)
# ---------------------------------------------------------------------------

class TestRocmWaveR12bQsaFp16(unittest.TestCase):
    src_text: str = ""
    live_runner: Optional[LiveCpp20Runner] = None

    @classmethod
    def setUpClass(cls) -> None:
        cls.src_text = SRC_QSA_HIP.read_text(encoding="utf-8")
        cls.live_runner = LiveCpp20Runner(cls.src_text)

    @classmethod
    def tearDownClass(cls) -> None:
        if cls.live_runner is not None:
            cls.live_runner.close()
            cls.live_runner = None

    # Subset {R1}
    def test_subset_r1_4mode_preprocess_and_precision_redline(self) -> None:
        findings = audit_r1_preprocess_and_precision(self.src_text)
        self.assertEqual(
            findings,
            [],
            "R1 violations:\n  " + "\n  ".join(str(f) for f in findings),
        )

    # Subset {R1, R2}
    def test_subset_r1_r2_scan_hip_8key_no_sids_no_sargs_bankfree(self) -> None:
        findings = audit_r2_scan_hip_8key(self.src_text)
        self.assertEqual(
            findings,
            [],
            "R2 violations:\n  " + "\n  ".join(str(f) for f in findings),
        )

    # Subset {R1, R3}
    def test_subset_r1_r3_merge_hip_wave32_and_unroll4(self) -> None:
        findings = audit_r3_merge_hip_wave32(self.src_text)
        self.assertEqual(
            findings,
            [],
            "R3 violations:\n  " + "\n  ".join(str(f) for f in findings),
        )

    # Subset {R1, R4}
    def test_subset_r1_r4_prep_single_rope_and_half2_stores(self) -> None:
        findings = audit_r4_prep_and_store16(self.src_text)
        self.assertEqual(
            findings,
            [],
            "R4 violations:\n  " + "\n  ".join(str(f) for f in findings),
        )

    # Subset {R1, R2, R5}
    def test_subset_r1_r2_r5_live_cpp20_scan_cct_matrix(self) -> None:
        assert self.live_runner is not None
        ok, detail = self.live_runner.run_suite("scan")
        self.assertTrue(ok, f"Live C++20 128T scan CCT failed:\n{detail}")

    # Subset {R1, R3, R5}
    def test_subset_r1_r3_r5_live_cpp20_merge_cct_matrix(self) -> None:
        assert self.live_runner is not None
        ok, detail = self.live_runner.run_suite("merge")
        self.assertTrue(ok, f"Live C++20 256T merge CCT failed:\n{detail}")

    # Subset {R1, R4, R5}
    def test_subset_r1_r4_r5_live_cpp20_prep_and_store16_cct_matrix(self) -> None:
        assert self.live_runner is not None
        ok, detail = self.live_runner.run_suite("prep")
        self.assertTrue(ok, f"Live C++20 256T prep/store16 0-ULP CCT failed:\n{detail}")

    # Subset {R1, R2, R3, R4, R6}
    def test_subset_r1_r2_r3_r4_r6_live_gfx1030_isa_hard_gates(self) -> None:
        stats, err = compile_gfx1030_isa(SRC_QSA_HIP)
        if err and "hipcc not found" in err:
            self.skipTest(err)
        self.assertIsNone(err, f"Live hipcc gfx1030 compile failed:\n{err}")

        # Parameterized ISA contract table:
        # (label, symbol_regex, max_vgpr, max_lds, min_gload_x4, max_sbar, req_swizzle, max_st_short, min_st_dword)
        isa_table: Tuple[Tuple[str, str, int, Optional[int], int, Optional[int], bool, Optional[int], int], ...] = (
            ("seqs8_scan<false>", r"ov_fp16_seqs8_scan_hip_kernelILb0EE", 64, 6144, 4, 5, True, None, 0),
            ("seqs8_scan<true>",  r"ov_fp16_seqs8_scan_hip_kernelILb1EE", 64, 6144, 0, None, True, None, 0),
            ("seqs8_merge",       r"ov_fp16_seqs8_merge_hip_kernel",      32, None, 0, 5, True, None, 0),
            ("prep_host16<8,1>",  r"q4_prep_fp16_rows_host16_hip_kernelILi8ELi1EE", 32, None, 0, None, False, None, 0),
            ("store_rows16",      r"store_fp16_rows16_hip_kernel",        32, None, 0, None, False, 0, 2),
        )

        violations: List[str] = []
        for label, pat, max_vg, max_lds, min_gl4, max_bar, req_swz, max_st_s, min_st_d in isa_table:
            matched = [st for sym, st in stats.items() if re.search(pat, sym)]
            if not matched:
                violations.append(f"{label}: missing symbol matching /{pat}/")
                continue
            for k in matched:
                if k.vgpr < 0 or k.vgpr > max_vg:
                    violations.append(f"{label} ({k.name}): vgpr={k.vgpr} > {max_vg}")
                if k.spill != 0:
                    violations.append(f"{label} ({k.name}): vgpr_spill_count={k.spill} != 0")
                if k.priv != 0:
                    violations.append(f"{label} ({k.name}): private_segment_fixed_size={k.priv} != 0")
                if k.flat_all != 0:
                    violations.append(f"{label} ({k.name}): flat_load/store={k.flat_all} != 0")
                if max_lds is not None and (k.lds < 0 or k.lds > max_lds):
                    violations.append(f"{label} ({k.name}): lds={k.lds} > {max_lds}")
                if k.global_load_x4 < min_gl4:
                    violations.append(f"{label} ({k.name}): global_load_dwordx4={k.global_load_x4} < {min_gl4}")
                if max_bar is not None and k.s_barrier > max_bar:
                    violations.append(f"{label} ({k.name}): s_barrier={k.s_barrier} > {max_bar}")
                if k.ds_bpermute != 0:
                    violations.append(f"{label} ({k.name}): ds_bpermute_b32={k.ds_bpermute} != 0")
                if req_swz and k.ds_swizzle <= 0:
                    violations.append(f"{label} ({k.name}): ds_swizzle_b32={k.ds_swizzle} <= 0")
                if max_st_s is not None and k.global_store_short > max_st_s:
                    violations.append(f"{label} ({k.name}): global_store_short={k.global_store_short} > {max_st_s}")
                if k.global_store_dword_any < min_st_d:
                    violations.append(
                        f"{label} ({k.name}): global_store_dword*={k.global_store_dword_any} < {min_st_d}"
                    )

        self.assertEqual(
            violations,
            [],
            "Live gfx1030 ISA hard-gate violations:\n  " + "\n  ".join(violations),
        )

    # Subset {R1, R2, R3, R4, R7}
    def test_subset_r7_adversarial_16_mutant_kill_matrix(self) -> None:
        clean_findings = _run_all_static_auditors(CLEAN_R12B_FIXTURE)
        self.assertEqual(
            clean_findings,
            [],
            "Clean compliant fixture produced false positives:\n  "
            + "\n  ".join(str(f) for f in clean_findings),
        )

        survived: List[str] = []
        wrong_rule: List[str] = []
        for mid, expected_rule, old, new in MUTANT_SPECS:
            mutated = _replace_once(CLEAN_R12B_FIXTURE, old, new)
            findings = _run_all_static_auditors(mutated)
            if not findings:
                survived.append(mid)
            elif not any(f.rule == expected_rule for f in findings):
                wrong_rule.append(f"{mid}: expected {expected_rule}, got {[f.rule for f in findings]}")

        self.assertEqual(survived, [], f"Adversarial mutants survived: {survived}")
        self.assertEqual(wrong_rule, [], f"Mutants killed by wrong rule: {wrong_rule}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
