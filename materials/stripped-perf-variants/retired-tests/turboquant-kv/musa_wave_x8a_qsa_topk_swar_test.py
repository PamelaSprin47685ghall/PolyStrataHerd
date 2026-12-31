#!/usr/bin/env python3
"""Wave X8-A Independent Adversarial QA Suite:
SWAR 7-Element Chunk Radix Top-K (`q4_qsa_topk_musa_kernel`) +
4-Head Preload Dual-Lane Score (`q4_qsa_score_r2_musa_kernel`).

Ordered Requirements (N = 4, preserving dependency & precedence):
  R1_TOPK_SWAR_STATIC_AND_SMEM_BUDGET :
      - `__MUSA_ARCH__=210` view audits `q4_qsa_topk_musa_kernel` &
        `q4_qsa_score_r2_musa_kernel`: `__launch_bounds__(256, 4)`, 0 `__shfl*`,
        0 `__ballot/__all/__any_sync`, 0 `atomic*`, 0 `__threadfence*`, 0 local
        stack arrays (0 B LMEM), 0 host-view raw `__musa_*` leaks.
      - Exact `g++ sizeof` static SMEM measurement over extracted `__shared__`
        declarations: `q4_qsa_topk_musa_kernel <= 2,500 B`,
        `q4_qsa_score_r2_musa_kernel <= 2,112 B`.
      - Structural invariants: 4-bit SWAR 7-element chunk (`j0 += 7`), exact
        early exit (`s_done` + `next_prefix > 0u` underflow guard), `top_blocks <= 512`
        coalesced SMEM writeback with WAR `__syncthreads()` between `sm.scan` and
        `sm.sel_b`; `q4_qsa_score_r2` preloads 4 heads before reduction loop and
        parallelizes `lane == 0` / `lane == 1` with `has_t1` store guard.
  R2_TOPK_256T_0ULP_EXACT_MATCH_AND_BARRIER_BUDGET :
      - Live extraction & C++20 256-fiber cooperative CTA simulation (reverse-warp
        interleaving + Epoch-Tracked Guarded SMEM + `mprotect(PROT_NONE)` input page
        guard + output canary) of REAL `q4_qsa_order_key_musa` &
        `q4_qsa_topk_musa_kernel` across 22 Algorithm-G witnesses covering:
        `nv in {1, 16, 17, 64, 128, 256, 257, 512, 550, 1024, 1025, 2048, 4096}`,
        `top_blocks in {0, 1, 16, 64, 512, 513}`, `idx_block in {1, 4, 7}`,
        `n_tail`, `at != nullptr / nullptr`, multi-`qi`, dynamic barrier budget
        (`<= 24` on `nv=550, top_blocks=16` vs legacy 83), all-equal poison
        (`+0.0`, `-0.0`, `-INF`, `+INF`, `NaN`), exact `cum + s_hist[d] == top_blocks`
        early-exit boundary, 1-ULP subnormals/negatives, single-hot + all-NaN,
        and `per=16` single-bin nibble-overflow stress.
  R3_SCORE_R2_256T_0ULP_EXACT_MATCH :
      - Live extraction & C++20 256-fiber reverse-warp + Epoch Guarded SMEM +
        output canary simulation of REAL `q4_qsa_score_r2_musa_kernel` across
        10 Algorithm-G witnesses covering `rows in {1, 2, 3, 4}`,
        `max_blocks in {1, 7, 8, 9, 17, 64}`, `nv0 < nv1` cross-`idx_block`
        boundaries, `score_stride > max_blocks`, `at != nullptr / nullptr`,
        all-negative ReLU clamp, mixed signs, and `NaN` (100% 0-ULP bit-exact).
  R4_ADVERSARIAL_SINGLE_FAULT_MUTANTS :
      - 12 surgical single-fault mutants injected directly into live `saw4.hip`
        (M01..M12), each verified killed by its exact expected static rule,
        Guarded SMEM race, canary, barrier budget, or 0-ULP mismatch.
"""

from __future__ import annotations

import hashlib
import os
import pathlib
import re
import subprocess
import tempfile
import unittest
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
SRC_SAW4 = REPO_ROOT / "features" / "turboquant-kv" / "src" / "saw4.hip"
HDR_NO_SHFL = REPO_ROOT / "features" / "musa-compat" / "include" / "herd_musa_no_shfl.cuh"

TOPK_KERNEL = "q4_qsa_topk_musa_kernel"
SCORE_R2_KERNEL = "q4_qsa_score_r2_musa_kernel"
ORDER_KEY_FN = "q4_qsa_order_key_musa"

TOPK_SMEM_MAX_B = 2500
SCORE_R2_SMEM_MAX_B = 2112
TOPK_BARRIER_MAX_550 = 24

ORDERED_REQS = (
    "R1_TOPK_SWAR_STATIC_AND_SMEM_BUDGET",
    "R2_TOPK_256T_0ULP_EXACT_MATCH_AND_BARRIER_BUDGET",
    "R3_SCORE_R2_256T_0ULP_EXACT_MATCH",
    "R4_ADVERSARIAL_SINGLE_FAULT_MUTANTS",
)

BUILD_CACHE = pathlib.Path(tempfile.gettempdir()) / "herd_qa_wave_x8a_qsa_topk_swar_cache"
BUILD_CACHE.mkdir(parents=True, exist_ok=True)


# =============================================================================
# 1. Comment-Safe C++ Lexer, Preprocessor Slicer, Extractors & Exact SMEM Probe
# =============================================================================


def strip_cpp_comments(src: str) -> str:
    """Strip // and /* */ comments while preserving string literals and newlines."""
    out: List[str] = []
    i = 0
    n = len(src)
    while i < n:
        c = src[i]
        nxt = src[i + 1] if i + 1 < n else ""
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
        if c in ('"', "'"):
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
            continue
        out.append(c)
        i += 1
    return "".join(out)


def _eval_pp_expr(expr: str, defs: Dict[str, int]) -> Optional[int]:
    """Evaluate simple #if / #elif expressions for __MUSA_BUILD__ / __MUSA_ARCH__."""
    s = strip_cpp_comments(expr).strip()

    def repl_defined(m: re.Match) -> str:
        sym = m.group(1) or m.group(2)
        return "1" if defs.get(sym, 0) != 0 else "0"

    s = re.sub(r"\bdefined\s*\(\s*(\w+)\s*\)|\bdefined\s+(\w+)", repl_defined, s)
    s = re.sub(r"\b([A-Za-z_]\w*)\b", lambda m: str(defs.get(m.group(1), 0)), s)
    s = s.replace("&&", " and ").replace("||", " or ")
    s = re.sub(r"!(?!=)", " not ", s)
    if re.search(r"[^0-9A-Za-z_ ()+\-*/%<>=!&|^]", s):
        return None
    try:
        return int(bool(eval(s, {"__builtins__": {}}, {})))
    except Exception:
        return None


def preprocess_view(src: str, defs: Dict[str, int]) -> str:
    """Slice #if/#ifdef/#ifndef/#elif/#else/#endif blocks for the requested macro view."""
    out: List[str] = []
    # Stack frames: [parent_active, branch_taken, current_active, unknown_branch]
    stack: List[List[bool]] = []
    for line in src.splitlines(keepends=True):
        st = line.lstrip()
        if st.startswith("#"):
            m = re.match(r"#\s*(ifdef|ifndef|if|elif|else|endif)\b(.*)", st)
            if m:
                kw, rest = m.group(1), m.group(2).strip()
                parent_act = all(f[2] for f in stack) if stack else True
                if kw == "ifdef":
                    sym = rest.split()[0] if rest.split() else ""
                    cond = defs.get(sym, 0) != 0
                    stack.append([parent_act, cond, parent_act and cond, False])
                    out.append("\n")
                    continue
                if kw == "ifndef":
                    sym = rest.split()[0] if rest.split() else ""
                    cond = defs.get(sym, 0) == 0
                    stack.append([parent_act, cond, parent_act and cond, False])
                    out.append("\n")
                    continue
                if kw == "if":
                    val = _eval_pp_expr(rest, defs)
                    if val is None:
                        stack.append([parent_act, True, parent_act, True])
                    else:
                        cond = bool(val)
                        stack.append([parent_act, cond, parent_act and cond, False])
                    out.append("\n")
                    continue
                if kw == "elif" and stack:
                    f = stack[-1]
                    if f[3]:
                        f[2] = f[0]
                    elif f[1]:
                        f[2] = False
                    else:
                        val = _eval_pp_expr(rest, defs)
                        cond = True if val is None else bool(val)
                        f[1] = cond
                        f[2] = f[0] and cond
                    out.append("\n")
                    continue
                if kw == "else" and stack:
                    f = stack[-1]
                    f[2] = f[0] if f[3] else (f[0] and not f[1])
                    f[1] = True
                    out.append("\n")
                    continue
                if kw == "endif" and stack:
                    stack.pop()
                    out.append("\n")
                    continue
        if not stack or all(f[2] for f in stack):
            out.append(line)
        else:
            out.append("\n")
    return "".join(out)


def find_matching_brace(src: str, open_pos: int) -> int:
    depth = 0
    i = open_pos
    n = len(src)
    while i < n:
        c = src[i]
        if c in ('"', "'"):
            q = c
            i += 1
            while i < n:
                ch = src[i]
                i += 1
                if ch == "\\" and i < n:
                    i += 1
                elif ch == q:
                    break
            continue
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                return i
        i += 1
    raise ValueError(f"Unmatched '{{' at offset {open_pos}")


def extract_function_def(src: str, name: str, require_global: bool = False) -> Optional[Tuple[str, str, str]]:
    """Return (header, body_with_braces, full_def) for function `name`, or None."""
    clean = strip_cpp_comments(src)
    pat = re.compile(rf"\b{re.escape(name)}\s*\(")
    for m in pat.finditer(clean):
        # Walk back to start of declaration (previous ; or } or file start)
        start = max(clean.rfind(";", 0, m.start()), clean.rfind("}", 0, m.start()))
        start = 0 if start < 0 else start + 1
        # Include preceding template/qualifier lines but skip #directives
        prefix = clean[start : m.start()]
        if require_global and "__global__" not in prefix:
            continue
        # Match argument list ')'
        depth = 0
        j = m.end() - 1
        n = len(clean)
        while j < n:
            if clean[j] == "(":
                depth += 1
            elif clean[j] == ")":
                depth -= 1
                if depth == 0:
                    break
            j += 1
        if j >= n:
            continue
        k = j + 1
        while k < n and clean[k] in " \t\r\n":
            k += 1
        # Skip trailing qualifiers like noexcept / const
        while True:
            qm = re.match(r"(?:noexcept|const)\b", clean[k:])
            if not qm:
                break
            k += qm.end()
            while k < n and clean[k] in " \t\r\n":
                k += 1
        if k < n and clean[k] == "{":
            end = find_matching_brace(clean, k)
            header = clean[start:k].strip()
            body = clean[k : end + 1]
            return header, body, clean[start : end + 1].strip()
    return None


def extract_shared_decls(body: str) -> List[str]:
    """Extract all top-level or nested `__shared__` variable declarations from a kernel body."""
    decls: List[str] = []
    i = 0
    n = len(body)
    while i < n:
        m = re.search(r"(?:alignas\s*\([^)]*\)\s*)?__shared__\b", body[i:])
        if not m:
            break
        start = i + m.start()
        j = start
        depth = 0
        while j < n:
            ch = body[j]
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
            elif ch == ";" and depth == 0:
                decls.append(body[start : j + 1])
                i = j + 1
                break
            j += 1
        else:
            break
    return decls


def measure_kernel_smem_bytes_gpp(body: str, tag: str) -> int:
    """Measure exact static SMEM bytes by compiling extracted `__shared__` declarations with g++."""
    decls = extract_shared_decls(body)
    if not decls:
        return 0
    lines = [
        "#include <cstdint>",
        "#include <cstdio>",
        "#include <cstddef>",
        "#define __shared__",
        "int main() {",
        "  size_t total = 0;",
    ]
    for idx, d in enumerate(decls):
        # Extract variable identifier right before final ';' (possibly with array dims)
        d_clean = d.rstrip(";").strip()
        # Wrap inside a scoped block so each decl can be queried via sizeof(var)
        # Find the declared variable name after last '}' or whitespace
        tail_start = d_clean.rfind("}") + 1
        tail = d_clean[tail_start:].strip()
        vm = re.search(r"([A-Za-z_]\w*)\s*(?:\[[^\]]*\])*\s*$", tail)
        if not vm:
            raise AssertionError(f"Cannot parse __shared__ variable name in: {d!r}")
        vname = vm.group(1)
        lines.append(f"  {{ {d} total += sizeof({vname}); }}")
    lines.append('  std::printf("%zu\\n", total);')
    lines.append("  return 0;")
    lines.append("}")
    code = "\n".join(lines) + "\n"
    h = hashlib.sha256(code.encode("utf-8")).hexdigest()[:16]
    src_p = BUILD_CACHE / f"smem_{tag}_{h}.cpp"
    bin_p = BUILD_CACHE / f"smem_{tag}_{h}.bin"
    if not bin_p.exists():
        src_p.write_text(code, encoding="utf-8")
        res = subprocess.run(
            ["g++", "-std=c++20", "-O2", str(src_p), "-o", str(bin_p)],
            capture_output=True,
            text=True,
        )
        if res.returncode != 0:
            raise AssertionError(f"g++ SMEM probe failed for {tag}:\n{res.stderr}\nCode:\n{code}")
    run = subprocess.run([str(bin_p)], capture_output=True, text=True, check=True)
    return int(run.stdout.strip())


def find_local_stack_arrays(body: str) -> List[str]:
    """Find non-__shared__ local array declarations (excluding __shared__ struct/union bodies)."""
    # Strip __shared__ declarations cleanly first
    stripped = body
    for d in extract_shared_decls(body):
        stripped = stripped.replace(d, " ")
    # Match local stack arrays: `type name[N];` (ignoring pointer types and template args)
    pat = re.compile(
        r"(?:^|[;{}])\s*(?:const\s+)?(?:float|double|int|int32_t|uint32_t|uint16_t|uint8_t|int8_t|size_t|long\s+long|unsigned(?:\s+int)?)\s+"
        r"([A-Za-z_]\w*)\s*\[[^\]]+\]\s*(?:=|;)"
    )
    return [m.group(1) for m in pat.finditer(stripped)]


# =============================================================================
# 2. R1 Static Auditor (MUSA=210 & Host Fallback Views)
# =============================================================================

MUSA_DEV_DEFS = {"__MUSA_BUILD__": 1, "__MUSA_ARCH__": 210, "__MUSACC__": 1}
HOST_FALLBACK_DEFS = {"__MUSA_BUILD__": 0, "__MUSA_ARCH__": 0, "__MUSACC__": 0}

SHFL_RE = re.compile(r"\b__shfl(?:_sync|_up_sync|_down_sync|_xor_sync|_up|_down|_xor)?\s*\(")
BALLOT_RE = re.compile(r"\b__(?:ballot|all|any)(?:_sync)?\s*\(")
ATOMIC_RE = re.compile(r"\batomic(?:Add|Sub|Exch|Min|Max|Inc|Dec|CAS|And|Or|Xor)\s*\(")
FENCE_RE = re.compile(r"\b__(?:threadfence(?:_block|_system)?|musa_barrier_slc)\s*\(")
MUSA_INTRINSIC_RE = re.compile(r"\b__musa_\w+\s*\(")


def audit_r1_static(saw4_src: str, tag: str = "live") -> List[Tuple[str, str]]:
    """Run full R1 static & SMEM audit on `saw4.hip`."""
    errs: List[Tuple[str, str]] = []
    musa_src = preprocess_view(saw4_src, MUSA_DEV_DEFS)
    host_src = preprocess_view(saw4_src, HOST_FALLBACK_DEFS)

    # --- 1. Audit q4_qsa_topk_musa_kernel ---
    topk = extract_function_def(musa_src, TOPK_KERNEL, require_global=True)
    if topk is None:
        errs.append(("R1_TOPK_MISSING", f"{TOPK_KERNEL} missing in MUSA view"))
    else:
        hdr, body, full = topk
        if not re.search(r"__launch_bounds__\s*\(\s*256\s*,\s*4\s*\)", hdr):
            errs.append(("R1_TOPK_LAUNCH_BOUNDS", f"{TOPK_KERNEL} must declare __launch_bounds__(256, 4)"))
        if SHFL_RE.search(body):
            errs.append(("R1_TOPK_SHFL_FORBIDDEN", f"{TOPK_KERNEL} uses forbidden __shfl*"))
        if BALLOT_RE.search(body):
            errs.append(("R1_TOPK_BALLOT_FORBIDDEN", f"{TOPK_KERNEL} uses forbidden __ballot/__all/__any"))
        if ATOMIC_RE.search(body):
            errs.append(("R1_TOPK_ATOMIC_FORBIDDEN", f"{TOPK_KERNEL} uses forbidden atomic*()"))
        if FENCE_RE.search(body):
            errs.append(("R1_TOPK_FENCE_FORBIDDEN", f"{TOPK_KERNEL} uses forbidden fence"))
        larr = find_local_stack_arrays(body)
        if larr:
            errs.append(("R1_TOPK_LOCAL_ARRAY_LMEM", f"{TOPK_KERNEL} declares local stack arrays: {larr}"))

        # Exact SMEM measurement
        try:
            smem_b = measure_kernel_smem_bytes_gpp(body, tag=f"{tag}_topk")
            if smem_b > TOPK_SMEM_MAX_B:
                errs.append((
                    "R1_TOPK_SMEM_EXCEEDED",
                    f"{TOPK_KERNEL} static SMEM {smem_b} B > {TOPK_SMEM_MAX_B} B limit",
                ))
        except AssertionError as exc:
            errs.append(("R1_TOPK_SMEM_PROBE_FAIL", str(exc)))

        # 4-bit SWAR 7-element chunk check (prevents nibble overflow: 7 <= 15, 16 overflows 4-bit!)
        if not re.search(r"for\s*\(\s*int\s+j0\s*=\s*0\s*;\s*j0\s*<\s*per\s*;\s*j0\s*\+=\s*7\s*\)", body):
            errs.append((
                "R1_TOPK_SWAR_CHUNK7_MISSING",
                f"{TOPK_KERNEL} must use 4-bit SWAR 7-element chunking (`for (int j0 = 0; j0 < per; j0 += 7)`)",
            ))

        # Exact early exit + next_prefix > 0u unsigned underflow guard
        if "s_done" not in body:
            errs.append(("R1_TOPK_EARLY_EXIT_MISSING", f"{TOPK_KERNEL} missing exact early-exit flag `s_done`"))
        if not re.search(r"next_prefix\s*>\s*0u?", body):
            errs.append((
                "R1_TOPK_UNDERFLOW_GUARD_MISSING",
                f"{TOPK_KERNEL} early exit missing `next_prefix > 0u` unsigned underflow guard",
            ))

        # top_blocks <= 512 SMEM coalesced writeback + WAR __syncthreads() before sm.sel_b
        m_sel = re.search(r"if\s*\(\s*top_blocks\s*<=\s*512\s*\)\s*\{", body)
        if not m_sel:
            errs.append((
                "R1_TOPK_SMEM_COALESCED_WB_MISSING",
                f"{TOPK_KERNEL} missing `if (top_blocks <= 512)` coalesced SMEM writeback path",
            ))
        else:
            sel_end = find_matching_brace(body, m_sel.end() - 1)
            sel_blk = body[m_sel.end() : sel_end]
            first_write = sel_blk.find("sm.sel_b[")
            first_sync = sel_blk.find("__syncthreads()")
            if first_write < 0 or first_sync < 0 or first_sync > first_write:
                errs.append((
                    "R1_TOPK_SELB_WAR_SYNC_MISSING",
                    f"{TOPK_KERNEL} missing WAR __syncthreads() before writing union-aliased sm.sel_b",
                ))

        # Host fallback leak check
        topk_h = extract_function_def(host_src, TOPK_KERNEL, require_global=True)
        if topk_h is not None and MUSA_INTRINSIC_RE.search(topk_h[1]):
            errs.append(("R1_TOPK_HOST_MUSA_LEAK", f"{TOPK_KERNEL} leaks __musa_* in host fallback view"))

    # --- 2. Audit q4_qsa_score_r2_musa_kernel ---
    sc_r2 = extract_function_def(musa_src, SCORE_R2_KERNEL, require_global=True)
    if sc_r2 is None:
        errs.append(("R1_SCORE_R2_MISSING", f"{SCORE_R2_KERNEL} missing in MUSA view"))
    else:
        hdr, body, full = sc_r2
        if not re.search(r"__launch_bounds__\s*\(\s*256\s*,\s*4\s*\)", hdr):
            errs.append(("R1_SCORE_R2_LAUNCH_BOUNDS", f"{SCORE_R2_KERNEL} must declare __launch_bounds__(256, 4)"))
        if SHFL_RE.search(body):
            errs.append(("R1_SCORE_R2_SHFL_FORBIDDEN", f"{SCORE_R2_KERNEL} uses forbidden __shfl*"))
        if BALLOT_RE.search(body):
            errs.append(("R1_SCORE_R2_BALLOT_FORBIDDEN", f"{SCORE_R2_KERNEL} uses forbidden __ballot/__all/__any"))
        if ATOMIC_RE.search(body):
            errs.append(("R1_SCORE_R2_ATOMIC_FORBIDDEN", f"{SCORE_R2_KERNEL} uses forbidden atomic*()"))
        larr = find_local_stack_arrays(body)
        if larr:
            errs.append(("R1_SCORE_R2_LOCAL_ARRAY_LMEM", f"{SCORE_R2_KERNEL} declares local stack arrays: {larr}"))

        try:
            smem_b = measure_kernel_smem_bytes_gpp(body, tag=f"{tag}_score_r2")
            if smem_b > SCORE_R2_SMEM_MAX_B:
                errs.append((
                    "R1_SCORE_R2_SMEM_EXCEEDED",
                    f"{SCORE_R2_KERNEL} static SMEM {smem_b} B > {SCORE_R2_SMEM_MAX_B} B limit",
                ))
        except AssertionError as exc:
            errs.append(("R1_SCORE_R2_SMEM_PROBE_FAIL", str(exc)))

        # Verify 4-head preload before reduction loop + dual-lane (lane==0 / lane==1) parallel reduction & writeback
        m_hloop = re.search(r"for\s*\(\s*int\s+h\s*=\s*0\s*;\s*h\s*<\s*4\s*;\s*\+\+h\s*\)", body)
        if not m_hloop:
            errs.append(("R1_SCORE_R2_HLOOP_MISSING", f"{SCORE_R2_KERNEL} missing 4-head reduction loop"))
        else:
            pre_loop = body[: m_hloop.start()]
            post_loop = body[m_hloop.start() :]
            # Must preload all 4 heads (0u, 128u, 256u, 384u) before the reduction loop
            for off_tok in ("128u", "256u", "384u"):
                if off_tok not in pre_loop:
                    errs.append((
                        "R1_SCORE_R2_PRELOAD_MISSING",
                        f"{SCORE_R2_KERNEL} must preload 4 heads before reduction loop (missing {off_tok})",
                    ))
                    break
            if not re.search(r"lane\s*==\s*0\s*&&\s*v0", post_loop) or not re.search(
                r"lane\s*==\s*1\s*&&\s*v1", post_loop
            ):
                errs.append((
                    "R1_SCORE_R2_DUAL_LANE_RED_MISSING",
                    f"{SCORE_R2_KERNEL} must parallelize row0 (lane==0 && v0) and row1 (lane==1 && v1) reductions",
                ))
            if not re.search(r"if\s*\(\s*lane\s*==\s*1\s*&&\s*has_t1\s*\)", post_loop):
                errs.append((
                    "R1_SCORE_R2_HAS_T1_GUARD_MISSING",
                    f"{SCORE_R2_KERNEL} lane==1 writeback must be guarded by `has_t1`",
                ))

        sc_h = extract_function_def(host_src, SCORE_R2_KERNEL, require_global=True)
        if sc_h is not None and MUSA_INTRINSIC_RE.search(sc_h[1]):
            errs.append(("R1_SCORE_R2_HOST_MUSA_LEAK", f"{SCORE_R2_KERNEL} leaks __musa_* in host fallback view"))

    return errs


# =============================================================================
# 3. 256-Fiber Cooperative CTA + Epoch-Tracked Guarded SMEM C++20 Harness Builder
# =============================================================================

CPP_HARNESS_PRELUDE = r'''
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <sstream>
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
#define __restrict__ __restrict

struct dim3 {
    unsigned x, y, z;
    dim3(unsigned x_ = 1, unsigned y_ = 1, unsigned z_ = 1) : x(x_), y(y_), z(z_) {}
};

struct alignas(16) float4 { float x, y, z, w; };
static inline float4 make_float4(float x, float y, float z, float w) { return float4{x, y, z, w}; }

static inline uint32_t __float_as_uint(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    return u;
}

static inline float __uint_as_float(uint32_t u) {
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

// ---------------------------------------------------------------------------
// 256-Fiber Cooperative CTA Scheduler + Epoch-Tracked Guarded SMEM
// ---------------------------------------------------------------------------
static constexpr int kSimThreads = 256;
static constexpr size_t kFiberStackSize = 64 * 1024;

struct CtaRuntime {
    dim3 blockIdx{0, 0, 0};
    dim3 blockDim{kSimThreads, 1, 1};
    int cur_tid = 0;
    int cur_epoch = 1;
    int barrier_count = 0;
    int arrived = 0;
    int done_count = 0;
    bool reverse_warps = true;
    ucontext_t sched_ctx{};
    ucontext_t fiber_ctx[kSimThreads]{};
    std::vector<uint8_t> stacks;
    std::function<void()> body;
    std::string fault_msg;
    bool has_fault = false;

    CtaRuntime() : stacks(size_t(kSimThreads) * kFiberStackSize, 0) {}

    void raise_fault(const std::string& msg) {
        if (!has_fault) {
            has_fault = true;
            fault_msg = msg;
        }
        swapcontext(&fiber_ctx[cur_tid], &sched_ctx);
    }
};

static CtaRuntime* g_rt = nullptr;

struct ThreadIdxProxy {
    int x = 0, y = 0, z = 0;
};
static ThreadIdxProxy threadIdx{0, 0, 0};
static dim3 blockIdx{0, 0, 0};
static dim3 blockDim{kSimThreads, 1, 1};

static void __syncthreads() {
    CtaRuntime* rt = g_rt;
    rt->arrived++;
    swapcontext(&rt->fiber_ctx[rt->cur_tid], &rt->sched_ctx);
}

static void fiber_entry() {
    CtaRuntime* rt = g_rt;
    try {
        rt->body();
    } catch (const std::exception& e) {
        if (!rt->has_fault) {
            rt->has_fault = true;
            rt->fault_msg = e.what();
        }
    }
    rt->done_count++;
    swapcontext(&rt->fiber_ctx[rt->cur_tid], &rt->sched_ctx);
}

static int run_cta_256(dim3 bidx, bool reverse_warps, std::function<void()> fn, std::string& err_out) {
    static CtaRuntime rt;
    g_rt = &rt;
    rt.blockIdx = bidx;
    rt.blockDim = dim3(kSimThreads, 1, 1);
    rt.cur_epoch = 1;
    rt.barrier_count = 0;
    rt.arrived = 0;
    rt.done_count = 0;
    rt.reverse_warps = reverse_warps;
    rt.body = std::move(fn);
    rt.has_fault = false;
    rt.fault_msg.clear();

    blockIdx = bidx;
    blockDim = dim3(kSimThreads, 1, 1);

    // Deterministic adversarial warp scheduling: reverse warp order (7..0) + odd-first lanes
    std::array<int, kSimThreads> order{};
    if (reverse_warps) {
        int pos = 0;
        for (int w = 7; w >= 0; --w) {
            for (int l = 31; l >= 0; --l) order[pos++] = w * 32 + l;
        }
    } else {
        for (int i = 0; i < kSimThreads; ++i) order[i] = i;
    }

    for (int t = 0; t < kSimThreads; ++t) {
        getcontext(&rt.fiber_ctx[t]);
        rt.fiber_ctx[t].uc_stack.ss_sp = rt.stacks.data() + size_t(t) * kFiberStackSize;
        rt.fiber_ctx[t].uc_stack.ss_size = kFiberStackSize;
        rt.fiber_ctx[t].uc_link = nullptr;
        makecontext(&rt.fiber_ctx[t], fiber_entry, 0);
    }

    while (true) {
        rt.arrived = 0;
        // Alternate direction on every epoch to expose both forward & reverse WAR races!
        const bool rev_now = reverse_warps && ((rt.cur_epoch & 1) == 1);
        for (int idx = 0; idx < kSimThreads; ++idx) {
            int t = rev_now ? order[idx] : (kSimThreads - 1 - order[idx]);
            rt.cur_tid = t;
            threadIdx.x = t;
            swapcontext(&rt.sched_ctx, &rt.fiber_ctx[t]);
            if (rt.has_fault) {
                err_out = rt.fault_msg;
                return -1;
            }
        }
        if (rt.done_count == kSimThreads) {
            return rt.barrier_count;
        }
        if (rt.arrived == kSimThreads) {
            rt.barrier_count++;
            rt.cur_epoch++;
            continue;
        }
        std::ostringstream os;
        os << "DIVERGENT_SYNCTHREADS(arrived=" << rt.arrived << ", done=" << rt.done_count
           << ", epoch=" << rt.cur_epoch << ")";
        err_out = os.str();
        return -1;
    }
}

// ---------------------------------------------------------------------------
// Epoch-Tracked Guarded SMEM Arena (4-byte slots, detects RAW/WAR/WAW/UNINIT/OOB)
// ---------------------------------------------------------------------------
template <int Slots>
struct GuardedArena {
    const char* name = "smem";
    uint32_t data[Slots]{};
    uint8_t inited[Slots]{};
    int w_epoch[Slots]{};
    int w_tid[Slots]{};
    int r_epoch[Slots]{};
    int r_tid[Slots]{};
    int r_multi[Slots]{};

    void reset(const char* nm) {
        name = nm;
        std::memset(data, 0xA5, sizeof(data));
        std::memset(inited, 0, sizeof(inited));
        std::memset(w_epoch, 0, sizeof(w_epoch));
        std::memset(w_tid, 0, sizeof(w_tid));
        std::memset(r_epoch, 0, sizeof(r_epoch));
        std::memset(r_tid, 0, sizeof(r_tid));
        std::memset(r_multi, 0, sizeof(r_multi));
    }

    uint32_t load_u32(int idx) {
        if (idx < 0 || idx >= Slots) {
            std::ostringstream os;
            os << "SMEM_OOB_READ(" << name << "[" << idx << "], cap=" << Slots << ")";
            g_rt->raise_fault(os.str());
            return 0u;
        }
        const int ep = g_rt->cur_epoch;
        const int tid = g_rt->cur_tid;
        if (!inited[idx]) {
            std::ostringstream os;
            os << "SMEM_UNINIT_READ(" << name << "[" << idx << "], tid=" << tid << ", epoch=" << ep << ")";
            g_rt->raise_fault(os.str());
            return 0u;
        }
        if (w_epoch[idx] == ep && w_tid[idx] != tid) {
            std::ostringstream os;
            os << "SMEM_RAW_RACE(" << name << "[" << idx << "], reader=" << tid
               << ", writer=" << w_tid[idx] << ", epoch=" << ep << ")";
            g_rt->raise_fault(os.str());
            return 0u;
        }
        if (r_epoch[idx] != ep) {
            r_epoch[idx] = ep;
            r_tid[idx] = tid;
            r_multi[idx] = 0;
        } else if (r_tid[idx] != tid) {
            r_multi[idx] = 1;
        }
        return data[idx];
    }

    void store_u32(int idx, uint32_t v) {
        if (idx < 0 || idx >= Slots) {
            std::ostringstream os;
            os << "SMEM_OOB_WRITE(" << name << "[" << idx << "], cap=" << Slots << ")";
            g_rt->raise_fault(os.str());
            return;
        }
        const int ep = g_rt->cur_epoch;
        const int tid = g_rt->cur_tid;
        if (r_epoch[idx] == ep && (r_multi[idx] != 0 || r_tid[idx] != tid)) {
            std::ostringstream os;
            os << "SMEM_WAR_RACE(" << name << "[" << idx << "], writer=" << tid
               << ", reader=" << r_tid[idx] << ", multi=" << r_multi[idx] << ", epoch=" << ep << ")";
            g_rt->raise_fault(os.str());
            return;
        }
        if (w_epoch[idx] == ep && w_tid[idx] != tid) {
            std::ostringstream os;
            os << "SMEM_WAW_RACE(" << name << "[" << idx << "], writer=" << tid
               << ", prev_writer=" << w_tid[idx] << ", epoch=" << ep << ")";
            g_rt->raise_fault(os.str());
            return;
        }
        data[idx] = v;
        inited[idx] = 1;
        w_epoch[idx] = ep;
        w_tid[idx] = tid;
    }
};

template <typename T, int Slots>
struct GuardedRef {
    GuardedArena<Slots>* arena;
    int slot;

    static T from_u32(uint32_t u) {
        T v{};
        std::memcpy(&v, &u, sizeof(T));
        return v;
    }
    static uint32_t to_u32(T v) {
        uint32_t u = 0;
        std::memcpy(&u, &v, sizeof(T));
        return u;
    }

    operator T() const { return from_u32(arena->load_u32(slot)); }
    GuardedRef& operator=(T v) {
        arena->store_u32(slot, to_u32(v));
        return *this;
    }
    GuardedRef& operator=(const GuardedRef& other) {
        T v = static_cast<T>(other);
        arena->store_u32(slot, to_u32(v));
        return *this;
    }
    GuardedRef& operator+=(T v) {
        T cur = from_u32(arena->load_u32(slot));
        arena->store_u32(slot, to_u32(cur + v));
        return *this;
    }
};

template <typename T, int Slots>
struct GuardedPtr {
    GuardedArena<Slots>* arena;
    int base;
    int cap;

    GuardedRef<T, Slots> operator[](int i) const {
        if (i < 0 || i >= cap) {
            std::ostringstream os;
            os << "SMEM_OOB_WRITE(" << arena->name << "[sub+" << i << "], sub_cap=" << cap << ")";
            g_rt->raise_fault(os.str());
        }
        return GuardedRef<T, Slots>{arena, base + i};
    }

    GuardedPtr<T, Slots> operator+(int off) const {
        return GuardedPtr<T, Slots>{arena, base + off, cap - off};
    }
};

template <typename T, int Slots, int Base, int Cap>
struct GuardedView {
    GuardedArena<Slots>* arena;

    GuardedRef<T, Slots> operator[](int i) const {
        if (i < 0 || i >= Cap) {
            std::ostringstream os;
            os << "SMEM_OOB_WRITE(" << arena->name << "[" << i << "], view_cap=" << Cap << ")";
            g_rt->raise_fault(os.str());
        }
        return GuardedRef<T, Slots>{arena, Base + i};
    }
    GuardedPtr<T, Slots> operator+(int off) const {
        return GuardedPtr<T, Slots>{arena, Base + off, Cap - off};
    }
};

template <typename T>
struct GuardedScalar {
    GuardedArena<1> arena;
    void reset(const char* nm) { arena.reset(nm); }
    operator T() { return GuardedRef<T, 1>::from_u32(arena.load_u32(0)); }
    GuardedScalar& operator=(T v) {
        arena.store_u32(0, GuardedRef<T, 1>::to_u32(v));
        return *this;
    }
};

// Concrete SMEM layouts matching saw4.hip kernels
struct GuardedTopkSm {
    GuardedArena<512> arena;
    struct {
        GuardedView<uint32_t, 512, 0, 256> lo;
        GuardedView<uint32_t, 512, 256, 256> hi;
    } h;
    struct {
        GuardedView<int, 512, 0, 256> a;
        GuardedView<int, 512, 256, 256> b;
    } scan;
    GuardedView<int32_t, 512, 0, 512> sel_b;

    void reset() {
        arena.reset("sm");
        h.lo.arena = &arena;
        h.hi.arena = &arena;
        scan.a.arena = &arena;
        scan.b.arena = &arena;
        sel_b.arena = &arena;
    }
};

struct GuardedTopkAux {
    GuardedArena<32> arena;
    GuardedView<uint32_t, 32, 0, 32> blk;
    struct {
        GuardedView<int, 32, 0, 8> wsum_a;
        GuardedView<int, 32, 8, 8> wsum_b;
    } ps;

    void reset() {
        arena.reset("aux");
        blk.arena = &arena;
        ps.wsum_a.arena = &arena;
        ps.wsum_b.arena = &arena;
    }
};

struct GuardedHist16 {
    GuardedArena<16> arena;
    void reset() { arena.reset("s_hist"); }
    GuardedRef<int, 16> operator[](int i) {
        if (i < 0 || i >= 16) {
            std::ostringstream os;
            os << "SMEM_OOB_WRITE(s_hist[" << i << "], cap=16)";
            g_rt->raise_fault(os.str());
        }
        return GuardedRef<int, 16>{&arena, i};
    }
};

struct GuardedScoreSredRow {
    GuardedArena<512>* arena;
    int base;
    GuardedRef<float, 512> operator[](int lane) const {
        if (lane < 0 || lane >= 32) {
            std::ostringstream os;
            os << "SMEM_OOB_WRITE(s_red_lane[" << lane << "], cap=32)";
            g_rt->raise_fault(os.str());
        }
        return GuardedRef<float, 512>{arena, base + lane};
    }
};

struct GuardedScoreSredPlane {
    GuardedArena<512>* arena;
    int plane_base;
    GuardedScoreSredRow operator[](int warp) const {
        if (warp < 0 || warp >= 8) {
            std::ostringstream os;
            os << "SMEM_OOB_WRITE(s_red_warp[" << warp << "], cap=8)";
            g_rt->raise_fault(os.str());
        }
        return GuardedScoreSredRow{arena, plane_base + warp * 32};
    }
};

struct GuardedScoreSred {
    GuardedArena<512> arena;
    void reset() { arena.reset("s_red"); }
    GuardedScoreSredPlane operator[](int r) {
        if (r < 0 || r >= 2) {
            std::ostringstream os;
            os << "SMEM_OOB_WRITE(s_red_plane[" << r << "], cap=2)";
            g_rt->raise_fault(os.str());
        }
        return GuardedScoreSredPlane{&arena, r * 256};
    }
};

// Exact mirror of herd::musa_reduce::reduce32_sum_aligned_f4 with Guarded SMEM tracking
namespace herd { namespace musa_reduce {
static inline float reduce32_sum_aligned_f4_raw(const float* p32) {
    const float4* vp = reinterpret_cast<const float4*>(p32);
    const float4 a0 = vp[0], a1 = vp[1], a2 = vp[2], a3 = vp[3];
    const float4 b0 = vp[4], b1 = vp[5], b2 = vp[6], b3 = vp[7];
    const float u0 = (a0.x + b0.x) + (a2.x + b2.x);
    const float u1 = (a0.y + b0.y) + (a2.y + b2.y);
    const float u2 = (a0.z + b0.z) + (a2.z + b2.z);
    const float u3 = (a0.w + b0.w) + (a2.w + b2.w);
    const float u4 = (a1.x + b1.x) + (a3.x + b3.x);
    const float u5 = (a1.y + b1.y) + (a3.y + b3.y);
    const float u6 = (a1.z + b1.z) + (a3.z + b3.z);
    const float u7 = (a1.w + b1.w) + (a3.w + b3.w);
    return ((u0 + u4) + (u2 + u6)) + ((u1 + u5) + (u3 + u7));
}
static inline float reduce32_sum_aligned_f4(GuardedScoreSredRow row) {
    alignas(16) float tmp[32];
    for (int i = 0; i < 32; ++i) tmp[i] = static_cast<float>(row[i]);
    return reduce32_sum_aligned_f4_raw(tmp);
}
}} // namespace herd::musa_reduce

// Guarded SMEM singleton instances per CTA launch
static GuardedTopkSm g_topk_sm;
static GuardedTopkAux g_topk_aux;
static GuardedHist16 g_topk_hist;
static GuardedScalar<int> g_topk_digit;
static GuardedScalar<int> g_topk_above;
static GuardedScalar<int> g_topk_done;
static GuardedScoreSred g_score_sred;

// Page-guarded buffer (mprotect PROT_NONE right after N elements to catch OOB reads)
struct MmuGuardedFloatBuf {
    void* base = nullptr;
    size_t total_bytes = 0;
    float* ptr = nullptr;

    explicit MmuGuardedFloatBuf(size_t n_elems) {
        size_t pg = size_t(sysconf(_SC_PAGESIZE));
        size_t data_b = std::max<size_t>(1, n_elems) * sizeof(float);
        size_t data_pages = (data_b + pg - 1) / pg;
        total_bytes = (data_pages + 1) * pg;
        base = mmap(nullptr, total_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (base == MAP_FAILED) throw std::runtime_error("mmap failed");
        void* guard = static_cast<uint8_t*>(base) + data_pages * pg;
        if (mprotect(guard, pg, PROT_NONE) != 0) throw std::runtime_error("mprotect failed");
        // Align payload so payload end touches the exact start of PROT_NONE guard page!
        size_t aligned_off = (data_pages * pg - data_b) & ~size_t(15);
        ptr = reinterpret_cast<float*>(static_cast<uint8_t*>(base) + aligned_off);
    }
    ~MmuGuardedFloatBuf() {
        if (base && base != MAP_FAILED) munmap(base, total_bytes);
    }
    MmuGuardedFloatBuf(const MmuGuardedFloatBuf&) = delete;
    MmuGuardedFloatBuf& operator=(const MmuGuardedFloatBuf&) = delete;
};
'''


def instrument_topk_kernel(saw4_src: str) -> Tuple[str, str]:
    """Extract & instrument REAL `q4_qsa_order_key_musa` + `q4_qsa_topk_musa_kernel`."""
    musa_src = preprocess_view(saw4_src, MUSA_DEV_DEFS)
    ok_fn = extract_function_def(musa_src, ORDER_KEY_FN, require_global=False)
    tk_fn = extract_function_def(musa_src, TOPK_KERNEL, require_global=True)
    if ok_fn is None or tk_fn is None:
        raise AssertionError("Missing q4_qsa_order_key_musa or q4_qsa_topk_musa_kernel in saw4.hip")
    tk_code = tk_fn[2]
    # Replace __shared__ declarations with references to CTA-reset Guarded SMEM
    tk_code = re.sub(
        r"__shared__\s+union\s*\{.*?\}\s*sm\s*;",
        "auto& sm = g_topk_sm;",
        tk_code,
        count=1,
        flags=re.DOTALL,
    )
    tk_code = re.sub(
        r"__shared__\s+union\s*\{.*?\}\s*aux\s*;",
        "auto& aux = g_topk_aux;",
        tk_code,
        count=1,
        flags=re.DOTALL,
    )
    tk_code = re.sub(r"__shared__\s+int\s+s_hist\s*\[\s*16\s*\]\s*;", "auto& s_hist = g_topk_hist;", tk_code, count=1)
    tk_code = re.sub(r"__shared__\s+int\s+s_digit\s*;", "auto& s_digit = g_topk_digit;", tk_code, count=1)
    tk_code = re.sub(r"__shared__\s+int\s+s_above\s*;", "auto& s_above = g_topk_above;", tk_code, count=1)
    tk_code = re.sub(r"__shared__\s+int\s+s_done\s*;", "auto& s_done = g_topk_done;", tk_code, count=1)
    # Allow GuardedPtr arithmetic on `const uint32_t* src = (grp < 2) ? (sm.h.lo + ...) : (sm.h.hi + ...);`
    tk_code = re.sub(r"\bconst\s+uint32_t\s*\*\s*src\s*=", "auto src =", tk_code)
    # Cast `uint32_t(s_digit)` / `int(s_above)` cleanly through GuardedScalar conversion
    tk_code = tk_code.replace("uint32_t(s_digit)", "uint32_t(int(s_digit))")
    tk_code = tk_code.replace("s_done != 0", "int(s_done) != 0")
    tk_code = tk_code.replace("above = s_above;", "above = int(s_above);")
    return ok_fn[2], tk_code


def instrument_score_r2_kernel(saw4_src: str) -> str:
    """Extract & instrument REAL `q4_qsa_score_r2_musa_kernel`."""
    musa_src = preprocess_view(saw4_src, MUSA_DEV_DEFS)
    sc_fn = extract_function_def(musa_src, SCORE_R2_KERNEL, require_global=True)
    if sc_fn is None:
        raise AssertionError("Missing q4_qsa_score_r2_musa_kernel in saw4.hip")
    code = sc_fn[2]
    code = re.sub(
        r"(?:alignas\s*\(\s*16\s*\)\s*)?__shared__\s+float\s+s_red\s*\[\s*2\s*\]\s*\[\s*8\s*\]\s*\[\s*32\s*\]\s*;",
        "auto& s_red = g_score_sred;",
        code,
        count=1,
    )
    return code


TOPK_DRIVER_CPP = r'''
// Independent Reference Oracle strictly matching upstream q4_qsa_topk_kernel
static uint32_t ref_order_key(float s) {
    float v = s + 0.0f;
    if (!(v == v)) return 0u;
    uint32_t b = __float_as_uint(v);
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

static void ref_topk(const float* sc, int nv, int n_tail, int top_blocks, int idx_block,
                     std::vector<int32_t>& out_ids, int32_t& out_cnt) {
    const int n_kv = nv * idx_block + n_tail;
    if (top_blocks <= 0) {
        out_cnt = n_tail;
        out_ids.resize(size_t(n_tail));
        for (int j = 0; j < n_tail; ++j) out_ids[size_t(j)] = nv * idx_block + j;
        return;
    }
    if (nv <= top_blocks) {
        out_cnt = n_kv;
        out_ids.resize(size_t(n_kv));
        for (int j = 0; j < n_kv; ++j) out_ids[size_t(j)] = j;
        return;
    }
    std::vector<int> idx(static_cast<size_t>(nv));
    for (int i = 0; i < nv; ++i) idx[size_t(i)] = i;
    std::sort(idx.begin(), idx.end(), [&](int a, int b) {
        uint32_t ka = ref_order_key(sc[a]);
        uint32_t kb = ref_order_key(sc[b]);
        if (ka != kb) return ka > kb;
        return a < b; // deterministic tie-break: lower block index wins
    });
    idx.resize(size_t(top_blocks));
    std::sort(idx.begin(), idx.end()); // output ascending block order
    out_cnt = top_blocks * idx_block + n_tail;
    out_ids.resize(size_t(out_cnt));
    int w = 0;
    for (int b : idx) {
        for (int c = 0; c < idx_block; ++c) out_ids[size_t(w++)] = b * idx_block + c;
    }
    for (int j = 0; j < n_tail; ++j) out_ids[size_t(w++)] = nv * idx_block + j;
}

enum DistKind {
    DIST_RAND = 0,
    DIST_MONOTONIC_INC = 1,
    DIST_MONOTONIC_DEC = 2,
    DIST_ALL_POS_ZERO = 3,
    DIST_ALL_NEG_ZERO = 4,
    DIST_ALL_NEG_INF = 5,
    DIST_ALL_POS_INF = 6,
    DIST_ALL_NAN = 7,
    DIST_EXACT_EARLY_EXIT_BOUNDARY = 8,
    DIST_SINGLE_HOT_REST_NAN = 9,
    DIST_1ULP_SUBNORMAL_NEG_MIX = 10,
    DIST_ALL_EQUAL_POSITIVE = 11,
    DIST_NIBBLE16_SINGLE_BIN = 12,
    DIST_PER8_MULTI_CHUNK_TIE = 13,
};

struct TopkCase {
    const char* name;
    int nv;
    int n_tail;
    int top_blocks;
    int idx_block;
    int n_qi;
    bool use_at;
    DistKind dist;
    int max_barriers; // <= 0 means no barrier cap check
};

static uint32_t xorshift32(uint32_t& st) {
    st ^= st << 13;
    st ^= st >> 17;
    st ^= st << 5;
    return st;
}

static void fill_scores(float* dst, int nv, int top_blocks, DistKind dist, uint32_t seed) {
    uint32_t st = seed ^ 0x9E3779B9u;
    auto rand_f = [&]() -> float {
        int32_t r = int32_t(xorshift32(st) & 0xFFFFu) - 32768;
        return float(r) * 0.003125f;
    };
    switch (dist) {
        case DIST_RAND:
            for (int i = 0; i < nv; ++i) dst[i] = rand_f();
            break;
        case DIST_MONOTONIC_INC:
            for (int i = 0; i < nv; ++i) dst[i] = -10.0f + float(i) * 0.05f;
            break;
        case DIST_MONOTONIC_DEC:
            for (int i = 0; i < nv; ++i) dst[i] = 50.0f - float(i) * 0.05f;
            break;
        case DIST_ALL_POS_ZERO:
            for (int i = 0; i < nv; ++i) dst[i] = +0.0f;
            break;
        case DIST_ALL_NEG_ZERO:
            for (int i = 0; i < nv; ++i) dst[i] = -0.0f;
            break;
        case DIST_ALL_NEG_INF:
            for (int i = 0; i < nv; ++i) dst[i] = -INFINITY;
            break;
        case DIST_ALL_POS_INF:
            for (int i = 0; i < nv; ++i) dst[i] = +INFINITY;
            break;
        case DIST_ALL_NAN:
            for (int i = 0; i < nv; ++i) dst[i] = std::numeric_limits<float>::quiet_NaN();
            break;
        case DIST_EXACT_EARLY_EXIT_BOUNDARY: {
            // Craft exact cum + s_hist[d] == top_blocks at shift=24 with a value whose
            // order_key == next_prefix EXACTLY (low 24 bits == 0) AND values == next_prefix - 1u!
            // If early exit forgets `- 1u`, the element with order_key == next_prefix gets DROPPED!
            // Positive float with bits 0x42000000 (32.0f) -> order_key = 0xC2000000 (shift=24 digit=2).
            // 0xC2000000 - 1 = 0xC1FFFFFF -> float bits 0x41FFFFFF (just below 32.0f).
            for (int i = 0; i < nv; ++i) {
                dst[i] = __uint_as_float(0x41FFFFFFu - uint32_t(i & 7));
            }
            int placed = 0;
            for (int i = nv - 1; i >= 0 && placed < top_blocks; i -= std::max(1, nv / std::max(1, top_blocks))) {
                if (placed == 0) {
                    // Exact next_prefix boundary: order_key == 0xC2000000u!
                    dst[i] = __uint_as_float(0x42000000u);
                } else if (placed == 1) {
                    dst[i] = __uint_as_float(0x42000001u);
                } else {
                    dst[i] = __uint_as_float(0x42000000u + uint32_t(placed) * 0x100u);
                }
                ++placed;
            }
            // Guarantee exact count == top_blocks in bucket >= 0xC2000000u
            for (int i = 0; i < nv && placed < top_blocks; ++i) {
                if (ref_order_key(dst[i]) < 0xC2000000u) {
                    dst[i] = __uint_as_float(0x42000000u);
                    ++placed;
                }
            }
            break;
        }
        case DIST_SINGLE_HOT_REST_NAN:
            for (int i = 0; i < nv; ++i) dst[i] = std::numeric_limits<float>::quiet_NaN();
            if (nv > 0) dst[nv / 2] = 12.5f;
            break;
        case DIST_1ULP_SUBNORMAL_NEG_MIX: {
            // Adjacent 1-ULP subnormals, -0.0f / +0.0f mix, tiny negative subnormals, and tight ties
            const uint32_t pool[] = {
                0x80000002u, 0x80000001u, 0x80000000u, 0x00000000u,
                0x00000001u, 0x00000002u, 0x00000003u, 0xBF800001u,
                0xBF800000u, 0x3F800000u, 0x3F800001u, 0x7FC00000u,
            };
            for (int i = 0; i < nv; ++i) {
                dst[i] = __uint_as_float(pool[(size_t(i) * 7u + size_t(seed)) % (sizeof(pool) / sizeof(pool[0]))]);
            }
            break;
        }
        case DIST_ALL_EQUAL_POSITIVE:
            for (int i = 0; i < nv; ++i) dst[i] = 3.1415926f;
            break;
        case DIST_NIBBLE16_SINGLE_BIN: {
            // For nv=4096 (per=16), every thread has 16 elements ALL landing in the SAME top nibble
            // (0xC0xxxxxx), except 16 distinct high elements in 0xC1xxxxxx on thread 0 (all 16 in same bin)!
            // If chunk size is mutated from 7 to 16, thread 0's 16 hits in nibble 1 overflow 4-bit counter (16 -> 0)!
            for (int i = 0; i < nv; ++i) {
                dst[i] = __uint_as_float(0x40000000u + uint32_t(i & 0xFF));
            }
            for (int i = 0; i < std::min(nv, 16); ++i) {
                dst[i] = __uint_as_float(0x41000000u + uint32_t(i) * 17u);
            }
            break;
        }
        case DIST_PER8_MULTI_CHUNK_TIE: {
            // For nv=2048 (per=8 > 7), put the top_blocks winners exclusively at local j=0 (chunk 0)
            // while j=7 (chunk 1) has lower values! If chunk 1 overwrites s_hist instead of +=,
            // chunk 0's top bin counts are wiped out!
            for (int i = 0; i < nv; ++i) dst[i] = -5.0f;
            const int per = (nv + 255) / 256;
            for (int t = 0; t < std::min(top_blocks, 256); ++t) {
                int idx0 = t * per;
                if (idx0 < nv) dst[idx0] = 100.0f + float(t & 3);
            }
            break;
        }
    }
}

static int run_topk_suite() {
    const TopkCase cases[] = {
        {"c01_nv1_top16_fastpass",     1,    3, 16, 4, 1, false, DIST_RAND, 0},
        {"c02_nv16_top16_eq_fast",     16,   0, 16, 4, 1, true,  DIST_RAND, 0},
        {"c03_nv17_top0_tail_only",    17,   3, 0,  4, 1, false, DIST_RAND, 0},
        {"c04_nv17_top1_idx1",         17,   0, 1,  1, 1, false, DIST_MONOTONIC_INC, 0},
        {"c05_nv64_top16_idx7_tail6",  64,   6, 16, 7, 2, true,  DIST_RAND, 0},
        {"c06_nv128_top64_dec",        128,  2, 64, 4, 1, false, DIST_MONOTONIC_DEC, 0},
        {"c07_nv256_top16_exact_ee",   256,  1, 16, 4, 1, false, DIST_EXACT_EARLY_EXIT_BOUNDARY, 24},
        {"c08_nv257_top16_per2",       257,  3, 16, 4, 2, false, DIST_RAND, 24},
        {"c09_nv512_top16_1ulp_mix",   512,  2, 16, 4, 1, true,  DIST_1ULP_SUBNORMAL_NEG_MIX, 0},
        {"c10_nv550_top16_b2200_bar",  550,  3, 16, 4, 2, false, DIST_RAND, 24},
        {"c11_nv550_top16_all_p0",     550,  1, 16, 4, 1, false, DIST_ALL_POS_ZERO, 0},
        {"c12_nv550_top16_all_n0",     550,  2, 16, 4, 1, false, DIST_ALL_NEG_ZERO, 0},
        {"c13_nv550_top16_all_ninf",   550,  3, 16, 4, 1, false, DIST_ALL_NEG_INF, 0},
        {"c14_nv550_top16_all_pinf",   550,  0, 16, 4, 1, false, DIST_ALL_POS_INF, 0},
        {"c15_nv550_top16_all_nan",    550,  2, 16, 4, 1, false, DIST_ALL_NAN, 0},
        {"c16_nv550_top16_1hot_nan",   550,  1, 16, 4, 1, false, DIST_SINGLE_HOT_REST_NAN, 0},
        {"c17_nv1024_top512_smem_max", 1024, 3, 512, 4, 1, false, DIST_RAND, 0},
        {"c18_nv1024_top16_exact_ee",  1024, 0, 16, 4, 1, true,  DIST_EXACT_EARLY_EXIT_BOUNDARY, 24},
        {"c19_nv1025_top513_direct",   1025, 2, 513, 4, 1, false, DIST_RAND, 0},
        {"c20_nv2048_top64_per8_chk",  2048, 3, 64, 4, 1, false, DIST_PER8_MULTI_CHUNK_TIE, 0},
        {"c21_nv2048_top16_eq_pos",    2048, 1, 16, 7, 1, false, DIST_ALL_EQUAL_POSITIVE, 0},
        {"c22_nv4096_top16_nib16",     4096, 2, 16, 4, 1, false, DIST_NIBBLE16_SINGLE_BIN, 0},
    };

    int max_b550 = 0;
    const int n_cases = int(sizeof(cases) / sizeof(cases[0]));
    for (int ci = 0; ci < n_cases; ++ci) {
        const TopkCase& tc = cases[ci];
        // Note: kernel computes p = (at ? at[0] : pos) + qi; n_kv = p + 1.
        // So qi = 0 has n_kv0 = tc.nv * tc.idx_block + tc.n_tail; qi > 0 has n_kv = n_kv0 + qi.
        const int n_kv0 = tc.nv * tc.idx_block + tc.n_tail;
        const int max_n_kv = n_kv0 + (tc.n_qi - 1);
        const int max_nv = max_n_kv / tc.idx_block;
        const int score_stride = max_nv + 7; // non-zero padding stride
        const int sel_cap = std::max(max_n_kv, tc.top_blocks * tc.idx_block + tc.idx_block) + 16;

        // Place each qi's score vector inside its own MMU-guarded buffer when n_qi == 1,
        // or tightly against guard page at end of multi-qi array.
        const size_t sc_elems = size_t(tc.n_qi - 1) * size_t(score_stride) + size_t(max_nv);
        MmuGuardedFloatBuf sc_buf(sc_elems);
        for (int q = 0; q < tc.n_qi; ++q) {
            const int nv_q = (n_kv0 + q) / tc.idx_block;
            fill_scores(sc_buf.ptr + size_t(q) * size_t(score_stride), nv_q, tc.top_blocks, tc.dist,
                        uint32_t(ci * 131 + q * 17 + 1));
        }

        constexpr int32_t kCanary = int32_t(0x5A3C1E7Fu);
        const int pad = 16;
        std::vector<int32_t> sel_ids(size_t(pad) + size_t(tc.n_qi) * size_t(sel_cap) + size_t(pad), kCanary);
        std::vector<int32_t> sel_cnt(size_t(tc.n_qi) + 2u, kCanary);
        long long at_arr[4] = {static_cast<long long>(n_kv0 - 1), 0, static_cast<long long>(n_kv0), 0};

        for (int q = 0; q < tc.n_qi; ++q) {
            g_topk_sm.reset();
            g_topk_aux.reset();
            g_topk_hist.reset();
            g_topk_digit.reset("s_digit");
            g_topk_above.reset("s_above");
            g_topk_done.reset("s_done");
            std::string err;
            int bars = run_cta_256(dim3(unsigned(q), 0, 0), true, [&]() {
                q4_qsa_topk_musa_kernel(
                    sc_buf.ptr, score_stride,
                    sel_ids.data() + pad, sel_cap, sel_cnt.data() + 1,
                    tc.top_blocks, tc.idx_block, static_cast<long long>(n_kv0 - 1),
                    tc.use_at ? at_arr : nullptr);
            }, err);
            if (bars < 0) {
                std::fprintf(stderr, "TOPK_FAIL [%s qi=%d]: %s\n", tc.name, q, err.c_str());
                return 2;
            }
            if (tc.max_barriers > 0 && bars > tc.max_barriers) {
                std::fprintf(stderr, "TOPK_BARRIER_EXCEEDED [%s qi=%d]: got=%d > max=%d\n",
                             tc.name, q, bars, tc.max_barriers);
                return 3;
            }
            if (tc.nv == 550 && tc.dist == DIST_RAND && q == 0) max_b550 = bars;

            const int n_kv_q = n_kv0 + q;
            const int nv_q = n_kv_q / tc.idx_block;
            const int tail_q = n_kv_q - nv_q * tc.idx_block;
            std::vector<int32_t> ref_ids;
            int32_t ref_cnt = 0;
            ref_topk(sc_buf.ptr + size_t(q) * size_t(score_stride), nv_q, tail_q,
                     tc.top_blocks, tc.idx_block, ref_ids, ref_cnt);

            if (sel_cnt[size_t(1 + q)] != ref_cnt) {
                std::fprintf(stderr, "TOPK_COUNT_MISMATCH [%s qi=%d]: got=%d ref=%d\n",
                             tc.name, q, sel_cnt[size_t(1 + q)], ref_cnt);
                return 4;
            }
            const int32_t* got_row = sel_ids.data() + pad + size_t(q) * size_t(sel_cap);
            for (int i = 0; i < ref_cnt; ++i) {
                if (got_row[i] != ref_ids[size_t(i)]) {
                    std::fprintf(stderr, "TOPK_ID_MISMATCH [%s qi=%d i=%d]: got=%d ref=%d\n",
                                 tc.name, q, i, got_row[i], ref_ids[size_t(i)]);
                    return 5;
                }
            }
            // Check intra-row tail canary untouched
            for (int i = ref_cnt; i < sel_cap; ++i) {
                if (got_row[i] != kCanary) {
                    std::fprintf(stderr, "CANARY_CORRUPTED [%s qi=%d tail=%d]: got=0x%08x\n",
                                 tc.name, q, i, uint32_t(got_row[i]));
                    return 6;
                }
            }
        }
        // Check front/back outer canaries
        for (int i = 0; i < pad; ++i) {
            if (sel_ids[size_t(i)] != kCanary ||
                sel_ids[size_t(pad) + size_t(tc.n_qi) * size_t(sel_cap) + size_t(i)] != kCanary) {
                std::fprintf(stderr, "CANARY_CORRUPTED [%s outer=%d]\n", tc.name, i);
                return 6;
            }
        }
        if (sel_cnt[0] != kCanary || sel_cnt[size_t(tc.n_qi + 1)] != kCanary) {
            std::fprintf(stderr, "CANARY_CORRUPTED [%s sel_cnt_edge]\n", tc.name);
            return 6;
        }
    }
    std::printf("R2_TOPK_OK cases=%d b550_barriers=%d\n", n_cases, max_b550);
    return 0;
}

struct ScoreR2Case {
    const char* name;
    int rows;
    int max_blocks;
    int score_stride;
    int idx_block;
    long long pos;
    bool use_at;
    int mode; // 0=mixed, 1=all_neg, 2=nan_inject, 3=large_scale
};

static int run_score_r2_suite() {
    const ScoreR2Case cases[] = {
        {"s01_rows1_odd_b1_canary",    1,  1,  5, 4,  7, false, 0},
        {"s02_rows1_odd_b9_canary",    1,  9, 13, 4, 35, true,  0},
        {"s03_rows2_b7_nv0_lt_nv1",    2,  7, 11, 4, 14, false, 0}, // p0=14->nv0=3, p1=15->nv1=4!
        {"s04_rows2_b8_all_neg_relu",  2,  8,  8, 4, 31, false, 1},
        {"s05_rows3_odd_b9_cross4",    3,  9, 12, 4, 26, true,  0}, // p0=26->nv0=6, p1=27->nv1=7, p2=28->nv2=7
        {"s06_rows4_b17_mixed",        4, 17, 24, 4, 62, false, 0}, // p0=62->nv0=15, p1=63->nv1=16
        {"s07_rows4_b64_nan_inject",   4, 64, 70, 4, 255, true, 2},
        {"s08_rows2_b16_idx1_scale",   2, 16, 16, 1, 14, false, 3},
        {"s09_rows3_b17_idx7_cross",   3, 17, 20, 7, 103, false, 0},
        {"s10_rows2_b8_zero_valid",    2,  8, 10, 4,  1, false, 0}, // nv0=0, nv1=0 -> all -INF
    };

    const int n_cases = int(sizeof(cases) / sizeof(cases[0]));
    for (int ci = 0; ci < n_cases; ++ci) {
        const ScoreR2Case& sc = cases[ci];
        uint32_t st = uint32_t(0x13579BDFu + ci * 997);
        auto rand_f = [&]() -> float {
            int32_t r = int32_t(xorshift32(st) & 0xFFFFu) - 32768;
            return float(r) * 0.0005f;
        };
        std::vector<float> idx_q(size_t(sc.rows) * 512u);
        std::vector<float> idx_pool(size_t(sc.max_blocks) * 128u);
        for (size_t i = 0; i < idx_q.size(); ++i) {
            if (sc.mode == 1) idx_q[i] = -std::fabs(rand_f()) - 0.1f;
            else if (sc.mode == 3) idx_q[i] = rand_f() * 128.0f;
            else idx_q[i] = rand_f();
        }
        for (size_t i = 0; i < idx_pool.size(); ++i) {
            if (sc.mode == 1) idx_pool[i] = std::fabs(rand_f()) + 0.1f;
            else if (sc.mode == 3) idx_pool[i] = rand_f() * 128.0f;
            else idx_pool[i] = rand_f();
        }
        if (sc.mode == 2 && !idx_pool.empty()) {
            idx_pool[13] = std::numeric_limits<float>::quiet_NaN();
            if (idx_q.size() > 600) idx_q[515] = std::numeric_limits<float>::quiet_NaN();
        }

        const float kFCanary = __uint_as_float(0x7FA1B2C3u);
        const int extra_rows = 2; // catch lane==1 OOB write when rows is odd!
        std::vector<float> got_score(size_t(sc.rows + extra_rows) * size_t(sc.score_stride), kFCanary);
        long long at_arr[2] = {sc.pos, 0};

        const int gx = (sc.max_blocks + 7) / 8;
        const int gy = (sc.rows + 1) / 2;
        for (int by = 0; by < gy; ++by) {
            for (int bx = 0; bx < gx; ++bx) {
                g_score_sred.reset();
                std::string err;
                int bars = run_cta_256(dim3(unsigned(bx), unsigned(by), 0), true, [&]() {
                    q4_qsa_score_r2_musa_kernel(
                        idx_q.data(), idx_pool.data(),
                        got_score.data(), sc.score_stride, sc.max_blocks,
                        sc.idx_block, sc.pos, sc.rows, sc.use_at ? at_arr : nullptr);
                }, err);
                if (bars < 0) {
                    std::fprintf(stderr, "SCORE_R2_FAIL [%s bx=%d by=%d]: %s\n", sc.name, bx, by, err.c_str());
                    return 12;
                }
            }
        }

        // Exact 0-ULP reference comparison
        constexpr float inv_sqrt_d = 0.08838834764831845f;
        for (int r = 0; r < sc.rows; ++r) {
            const long long nv = (sc.pos + r + 1) / sc.idx_block;
            for (int b = 0; b < sc.score_stride; ++b) {
                const float g = got_score[size_t(r) * size_t(sc.score_stride) + size_t(b)];
                if (b >= sc.max_blocks) {
                    if (__float_as_uint(g) != __float_as_uint(kFCanary)) {
                        std::fprintf(stderr, "CANARY_CORRUPTED [%s r=%d pad_b=%d]\n", sc.name, r, b);
                        return 14;
                    }
                    continue;
                }
                float ref = -INFINITY;
                if (b < nv) {
                    float tot = 0.0f;
                    const float* kb = idx_pool.data() + size_t(b) * 128u;
                    const float* qt = idx_q.data() + size_t(r) * 512u;
                    for (int h = 0; h < 4; ++h) {
                        alignas(16) float lanes[32];
                        for (int l = 0; l < 32; ++l) {
                            const float* k4 = kb + l * 4;
                            const float* q4 = qt + h * 128 + l * 4;
                            lanes[l] = k4[0] * q4[0] + k4[1] * q4[1] + k4[2] * q4[2] + k4[3] * q4[3];
                        }
                        float rv = herd::musa_reduce::reduce32_sum_aligned_f4_raw(lanes);
                        tot += (rv > 0.0f ? rv : 0.0f);
                    }
                    ref = tot * inv_sqrt_d;
                }
                if (__float_as_uint(g) != __float_as_uint(ref)) {
                    std::fprintf(stderr, "SCORE_R2_MISMATCH [%s r=%d b=%d]: got=%g (0x%08x) ref=%g (0x%08x)\n",
                                 sc.name, r, b, g, __float_as_uint(g), ref, __float_as_uint(ref));
                    return 15;
                }
            }
        }
        // Check extra_rows canaries (kills M10_SCORE_R2_DROP_HAS_T1_GUARD!)
        for (int r = sc.rows; r < sc.rows + extra_rows; ++r) {
            for (int b = 0; b < sc.score_stride; ++b) {
                const float g = got_score[size_t(r) * size_t(sc.score_stride) + size_t(b)];
                if (__float_as_uint(g) != __float_as_uint(kFCanary)) {
                    std::fprintf(stderr, "CANARY_CORRUPTED [%s oob_row=%d b=%d]: got=0x%08x\n",
                                 sc.name, r, b, __float_as_uint(g));
                    return 14;
                }
            }
        }
    }
    std::printf("R3_SCORE_R2_OK cases=%d\n", n_cases);
    return 0;
}

int main(int argc, char** argv) {
    const std::string mode = (argc > 1) ? argv[1] : "all";
    if (mode == "topk") return run_topk_suite();
    if (mode == "score") return run_score_r2_suite();
    int rc = run_topk_suite();
    if (rc != 0) return rc;
    return run_score_r2_suite();
}
'''


def build_and_run_sim(saw4_src: str, tag: str, mode: str = "all") -> subprocess.CompletedProcess:
    """Extract REAL kernels from `saw4_src`, compile C++20 256-fiber simulator, and execute."""
    ok_code, tk_code = instrument_topk_kernel(saw4_src)
    sc_code = instrument_score_r2_kernel(saw4_src)
    full_cpp = "\n".join([CPP_HARNESS_PRELUDE, ok_code, tk_code, sc_code, TOPK_DRIVER_CPP])
    h = hashlib.sha256(full_cpp.encode("utf-8")).hexdigest()[:16]
    src_p = BUILD_CACHE / f"sim_{tag}_{h}.cpp"
    bin_p = BUILD_CACHE / f"sim_{tag}_{h}.bin"
    if not bin_p.exists():
        src_p.write_text(full_cpp, encoding="utf-8")
        comp = subprocess.run(
            ["g++", "-std=c++20", "-O2", "-Wno-deprecated-declarations", str(src_p), "-o", str(bin_p)],
            capture_output=True,
            text=True,
        )
        if comp.returncode != 0:
            raise AssertionError(f"g++ compile failed for {tag}:\n{comp.stderr}")
    return subprocess.run([str(bin_p), mode], capture_output=True, text=True, timeout=60)


# =============================================================================
# 4. R4 Surgical Single-Fault Mutants (12 Mutants Targeting Every Blind Spot)
# =============================================================================


@dataclass(frozen=True)
class MutantSpec:
    name: str
    mode: str  # "static" | "topk" | "score"
    old: str
    new: str
    expected_marker: str  # substring expected in static rule ID or runtime stderr


def build_mutant_specs() -> Tuple[MutantSpec, ...]:
    return (
        MutantSpec(
            name="M01_DROP_NEXT_PREFIX_GT0_GUARD",
            mode="static",
            old="if (shift > 0 && (cum + s_hist[d] == top_blocks) && next_prefix > 0u)",
            new="if (shift > 0 && (cum + s_hist[d] == top_blocks))",
            expected_marker="R1_TOPK_UNDERFLOW_GUARD_MISSING",
        ),
        MutantSpec(
            name="M02_EARLY_EXIT_DROP_MINUS_1",
            mode="topk",
            old="prefix = (prefix | (uint32_t(s_digit) << shift)) - 1u;",
            new="prefix = (prefix | (uint32_t(s_digit) << shift));",
            expected_marker="TOPK_ID_MISMATCH",
        ),
        MutantSpec(
            name="M03_DROP_SCAN_TO_SELB_WAR_SYNC",
            mode="topk",
            old="    if (top_blocks <= 512) {\n        // Convergent WAR guard: all warps finish reading sm.scan before reusing union-aliased sm.sel_b!\n        __syncthreads();",
            new="    if (top_blocks <= 512) {\n        // MUTANT: dropped WAR __syncthreads()!",
            expected_marker="SMEM_WAR_RACE",
        ),
        MutantSpec(
            name="M04_SWAR_CHUNK_16_NIBBLE_OVERFLOW",
            mode="topk",
            old="        for (int j0 = 0; j0 < per; j0 += 7) {\n            uint32_t h_lo = 0u;\n            uint32_t h_hi = 0u;\n            const int j_end = (j0 + 7 < per) ? (j0 + 7) : per;",
            new="        for (int j0 = 0; j0 < per; j0 += 16) {\n            uint32_t h_lo = 0u;\n            uint32_t h_hi = 0u;\n            const int j_end = (j0 + 16 < per) ? (j0 + 16) : per;",
            expected_marker="SMEM_OOB_WRITE",
        ),
        MutantSpec(
            name="M04b_SWAR_CHUNK_8_BYTE_OVERFLOW",
            mode="topk",
            old="        for (int j0 = 0; j0 < per; j0 += 7) {\n            uint32_t h_lo = 0u;\n            uint32_t h_hi = 0u;\n            const int j_end = (j0 + 7 < per) ? (j0 + 7) : per;",
            new="        for (int j0 = 0; j0 < per; j0 += 8) {\n            uint32_t h_lo = 0u;\n            uint32_t h_hi = 0u;\n            const int j_end = (j0 + 8 < per) ? (j0 + 8) : per;",
            expected_marker="SMEM_OOB_WRITE",
        ),
        MutantSpec(
            name="M05_DROP_FIRST_CHUNK_ACCUM",
            mode="topk",
            old="                    if (first_chunk) {\n                        s_hist[base_bin + 0] = c0;\n                        s_hist[base_bin + 2] = c2;\n                        s_hist[base_bin + 4] = c4;\n                        s_hist[base_bin + 6] = c6;\n                    } else {\n                        s_hist[base_bin + 0] += c0;\n                        s_hist[base_bin + 2] += c2;\n                        s_hist[base_bin + 4] += c4;\n                        s_hist[base_bin + 6] += c6;\n                    }",
            new="                    if (first_chunk || true) {\n                        s_hist[base_bin + 0] = c0;\n                        s_hist[base_bin + 2] = c2;\n                        s_hist[base_bin + 4] = c4;\n                        s_hist[base_bin + 6] = c6;\n                    }",
            expected_marker="TOPK_ID_MISMATCH",
        ),
        MutantSpec(
            name="M06_LEGACY_HIGH_BARRIER_PER_ELEM",
            mode="topk",
            old="        for (int j0 = 0; j0 < per; j0 += 7) {\n            uint32_t h_lo = 0u;\n            uint32_t h_hi = 0u;\n            const int j_end = (j0 + 7 < per) ? (j0 + 7) : per;",
            new="        for (int j0 = 0; j0 < per; j0 += 1) {\n            uint32_t h_lo = 0u;\n            uint32_t h_hi = 0u;\n            const int j_end = (j0 + 1 < per) ? (j0 + 1) : per;",
            expected_marker="TOPK_BARRIER_EXCEEDED",
        ),
        MutantSpec(
            name="M07_INJECT_BALLOT_SYNC",
            mode="static",
            old="    const uint32_t thr = prefix;",
            new="    const uint32_t thr = prefix ^ (__ballot_sync(0xffffffffu, tid == 0) & 0u);",
            expected_marker="R1_TOPK_BALLOT_FORBIDDEN",
        ),
        MutantSpec(
            name="M08_INJECT_ATOMIC_ADD",
            mode="static",
            old="    if (tid == 0) sel_count[qi] = top_blocks * idx_block + n_tail;",
            new="    if (tid == 0) atomicAdd(&sel_count[qi], top_blocks * idx_block + n_tail);",
            expected_marker="R1_TOPK_ATOMIC_FORBIDDEN",
        ),
        MutantSpec(
            name="M09_SELB_OOB_OVER_512",
            mode="topk",
            old="    if (top_blocks <= 512) {",
            new="    if (top_blocks <= 1024) {",
            expected_marker="SMEM_OOB_WRITE",
        ),
        MutantSpec(
            name="M10_SCORE_R2_DROP_HAS_T1_GUARD",
            mode="score",
            old="        if (lane == 1 && has_t1) {",
            new="        if (lane == 1) {",
            expected_marker="CANARY_CORRUPTED",
        ),
        MutantSpec(
            name="M11_SCORE_R2_DROP_H_WAR_SYNC",
            mode="score",
            old="        if (h + 1 < 4) __syncthreads();\n    }\n\n    if (in_bounds) {",
            new="        // MUTANT: dropped inter-head WAR __syncthreads()!\n    }\n\n    if (in_bounds) {",
            expected_marker="SMEM_WAR_RACE",
        ),
        MutantSpec(
            name="M12_TOPK_SMEM_BLOAT_OVER_2500",
            mode="static",
            old="    __shared__ int s_done;",
            new="    __shared__ int s_done;\n    __shared__ uint32_t s_bloat[128];",
            expected_marker="R1_TOPK_SMEM_EXCEEDED",
        ),
    )


# =============================================================================
# 5. unittest Suite
# =============================================================================


class TestWaveX8aQsaTopkSwar(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.saw4_src = SRC_SAW4.read_text(encoding="utf-8")

    def test_r1_topk_swar_static_and_smem_budget(self) -> None:
        errs = audit_r1_static(self.saw4_src, tag="live")
        self.assertEqual(
            errs,
            [],
            "R1 static/SMEM audit failed:\n" + "\n".join(f"  - [{c}] {m}" for c, m in errs),
        )

    def test_r2_topk_256t_0ulp_exact_match_and_barrier_budget(self) -> None:
        proc = build_and_run_sim(self.saw4_src, tag="live_r2", mode="topk")
        self.assertEqual(
            proc.returncode,
            0,
            f"R2 256-fiber live topk failed (rc={proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}",
        )
        self.assertIn("R2_TOPK_OK cases=22", proc.stdout)
        m = re.search(r"b550_barriers=(\d+)", proc.stdout)
        self.assertIsNotNone(m, f"Missing b550_barriers telemetry in: {proc.stdout!r}")
        self.assertLessEqual(int(m.group(1)), TOPK_BARRIER_MAX_550)

    def test_r3_score_r2_256t_0ulp_exact_match(self) -> None:
        proc = build_and_run_sim(self.saw4_src, tag="live_r3", mode="score")
        self.assertEqual(
            proc.returncode,
            0,
            f"R3 256-fiber live score_r2 failed (rc={proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}",
        )
        self.assertIn("R3_SCORE_R2_OK cases=10", proc.stdout)

    def test_r4_adversarial_single_fault_mutants(self) -> None:
        specs = build_mutant_specs()
        self.assertGreaterEqual(len(specs), 10)
        for ms in specs:
            with self.subTest(mutant=ms.name):
                self.assertIn(
                    ms.old,
                    self.saw4_src,
                    f"Mutant {ms.name} anchor not found in live saw4.hip",
                )
                mutated = self.saw4_src.replace(ms.old, ms.new, 1)
                self.assertNotEqual(mutated, self.saw4_src)
                if ms.mode == "static":
                    errs = audit_r1_static(mutated, tag=ms.name)
                    codes = [c for c, _ in errs]
                    self.assertTrue(
                        any(ms.expected_marker in c for c in codes),
                        f"Static mutant {ms.name} SURVIVED! expected={ms.expected_marker}, got={errs}",
                    )
                else:
                    proc = build_and_run_sim(mutated, tag=ms.name, mode=ms.mode)
                    self.assertNotEqual(
                        proc.returncode,
                        0,
                        f"Runtime mutant {ms.name} SURVIVED (rc=0)! stdout={proc.stdout!r}",
                    )
                    self.assertIn(
                        ms.expected_marker,
                        proc.stderr,
                        f"Mutant {ms.name} failed with unexpected diagnostic:\n"
                        f"expected={ms.expected_marker!r}\nstderr={proc.stderr!r}",
                    )


if __name__ == "__main__":
    unittest.main()
