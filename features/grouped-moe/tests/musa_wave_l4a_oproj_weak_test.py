#!/usr/bin/env python3
"""Wave L4A + W1 48-Reg Guard + Nuke #4 Weak-Link Adversarial TDD & CCT Test Suite.

Ordered requirement set (N = 10, ordered by failure severity & execution lifecycle):
  R1: [Wave L4A O-proj Kernel Contract] Both `rows == 1` K=4096 inline decode kernels
      (`f32` GDN `ssm_out` & `mulsig` QSA `attn_output`) in `imma_u4_experts.hip` live inside
      `#if defined(__MUSA_BUILD__)`, declare `__launch_bounds__(512, 2)`, implement bijective
      64-CTA Contig64 SK4 (`b32 = blockIdx.x`, `b64 = b32 >> 1`, `sub = b32 & 1`,
      `k_sub = tid >> 7`, `l128 = tid & 127`, `lane256 = sub * 128 + l128`), index weights via
      `b64 * 32 * 256` (NEVER `b32 * 32 * 256`), execute 8-tile 2-deep register prefetch with
      strict tail guard `kt + 1 < 8`, reduce all 4 SK4 partials via SMEM `sp` with ZERO
      `atomicAdd`, guard tail outputs with `row < logical_n_out`, and declare ZERO local stack
      arrays (`mp_21` 0 B/thread LMEM law).
  R2: [Wave L4A O-proj Dispatch Grid Bijection] `imma_u4_dense_decode` and
      `imma_u4_dense_decode_mulsig` launch their `rows == 1` K=4096 inline kernels with grid
      `n_pad / 32` (or `n_pad >> 5`) x 512T (FORBIDDING `n_pad / 64` which silently drops the
      upper half of outputs!), while keeping `rows == 2` and `rows >= 3` (`r2`/`r4` 64-row/CTA)
      on `n_pad / 64` (catching blind search-and-replace OOB corruption!).
  R3: [Wave L4A 32-Case CCT Bit-Exact Simulation + 5 Counterexamples] IEEE-754 float32
      Contig64 reference (32-CTA SK2) vs 64-CTA SK4 (with `GuardedArray` OOB traps) across
      32 constrained combinatorial cases (16 `f32` + 16 `mulsig`: random, all-zero `row_amax==0`,
      extreme saturation, single-channel spikes hitting every `(k_sub, k4, sub)`, non-64-multiple
      `logical_n_out` tail truncation `{33, 65, 97, 1025, 2030}` with sentinel/NaN tail poisoning,
      `out_scale != 1`, and extreme `±80` mulsig gates) + 5 explicit falsifying counterexamples.
  R4: [W1 48-Reg Guard #1 — `imma_repack.hip`] `imma_gr_fused_moe_combine_norm_down_10x4x512_kernel`
      in the `do_moe` path MUST launch with `n_pad / 32` (or `n_pad >> 5`, 40 CTAs), FORBIDDING
      `n_pad / 16` / `n_pad >> 4` (80 CTAs regressed 43->51 regs & +133 MB/tok redundant combine
      reads), AND its kernel body MUST match 32 rows/CTA (no half-patched 16-row mismatch) with
      0 local stack arrays inside `#if defined(__MUSA_BUILD__)`.
  R5: [W1 48-Reg Guard #2 — `imma_u4_experts.hip`] `imma_u4_moe_decode_gu_sk2_256_kernel` MUST NOT
      declare 8x 64-bit `uint64_t k0..k7` (forbidding `uint64_t k7` / >2 `uint64_t k[0-7]`) and
      MUST NOT simultaneously pin 8x `x0..x7` AND `g_nxt` in its Gate/Up K-loop (which blew past
      the `mp_21` 48-VGPR bucket 47->55 regs and regressed +450 us/tok), while keeping 0 local
      stack arrays inside `#if defined(__MUSA_BUILD__)`.
  R6: [Nuke #4 Weak-Link Static Contract] `features/leapquant-v3/src/seams_qwen4.cpp` declares
      `extern "C" bool herd_imma_has_u4_dense(const void*) ... __attribute__((weak))` inside
      `#if defined(__MUSA_BUILD__)`, preserves zero module coupling (zero `#include` of any
      `grouped-moe` / `imma_` header), and keeps all 5 hardware preconditions intact.
  R7: [Nuke #4 Direct-Weak-Before-dlsym Precedence] `musa_gdn_skip_wo_q8` checks
      `&herd_imma_has_u4_dense != nullptr` (direct weak call) STRICTLY BEFORE falling back to
      `dlsym(RTLD_DEFAULT, "herd_imma_has_u4_dense")`, failing closed when neither resolves.
  R8: [Nuke #4 Real `g++` Triple-Probe ELF Behavioral Proof] Compiles & executes 3 real C++
      binaries in `tempfile.TemporaryDirectory()` (auto-cleaned):
        (A) Standalone consumer (no provider) -> weak == null, dlsym == null -> fail-closed false;
        (B) Consumer + provider `.o` statically linked WITHOUT `-rdynamic` -> proves
            `dlsym(RTLD_DEFAULT, ...)` FAILS (`nullptr`) while weak direct linkage SUCCEEDS 100%
            with exact true/false pointer discrimination;
        (C) Consumer without static provider + `dlopen(provider.so, RTLD_NOW | RTLD_GLOBAL)` ->
            proves `dlsym` fallback still works dynamically when weak is null.
  R9: [Meta-QA Golden + 18 Adversarial Negative Mutations] Verifies 0 false positives on a
      self-contained realistic Golden snapshot and 18/18 caught (0 false negatives) on targeted
      single-fault mutations covering every contract clause.
  R10: [Live-Repo Contract Audit] Runs the full static contract audit directly on the live
       repository sources, emitting exact per-requirement RED diagnostics or clean GREEN pass.
"""

from __future__ import annotations

import math
import pathlib
import random
import re
import shutil
import struct
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from typing import Callable, Sequence

ROOT = pathlib.Path(__file__).resolve().parents[3]
IMMA_U4_HIP = ROOT / "features" / "grouped-moe" / "src" / "imma_u4_experts.hip"
IMMA_REPACK_HIP = ROOT / "features" / "grouped-moe" / "src" / "imma_repack.hip"
LQ_SEAMS_CPP = ROOT / "features" / "leapquant-v3" / "src" / "seams_qwen4.cpp"


# ---------------------------------------------------------------------------
# Generic C++/HIP parsing, preprocessor-guard & zero-LMEM audit utilities
# ---------------------------------------------------------------------------

def strip_comments(src: str) -> str:
    out: list[str] = []
    i, n = 0, len(src)
    in_str = in_chr = False
    while i < n:
        c = src[i]
        nxt = src[i + 1] if i + 1 < n else ""
        if in_str:
            out.append(c)
            if c == "\\" and i + 1 < n:
                out.append(nxt)
                i += 2
                continue
            if c == '"':
                in_str = False
            i += 1
        elif in_chr:
            out.append(c)
            if c == "\\" and i + 1 < n:
                out.append(nxt)
                i += 2
                continue
            if c == "'":
                in_chr = False
            i += 1
        elif c == "/" and nxt == "/":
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
        else:
            if c == '"':
                in_str = True
            elif c == "'":
                in_chr = True
            out.append(c)
            i += 1
    return "".join(out)


def extract_brace_block(src: str, anchor: str, start_from: int = 0) -> str:
    idx = src.find(anchor, start_from)
    assert idx != -1, f"Missing anchor: {anchor!r}"
    open_idx = src.find("{", idx)
    assert open_idx != -1, f"Missing '{{' after anchor: {anchor!r}"
    depth = 0
    in_line = in_block = in_str = in_chr = False
    i, n = open_idx, len(src)
    while i < n:
        c = src[i]
        nxt = src[i + 1] if i + 1 < n else ""
        if in_line:
            if c == "\n":
                in_line = False
        elif in_block:
            if c == "*" and nxt == "/":
                in_block = False
                i += 1
        elif in_str:
            if c == "\\":
                i += 1
            elif c == '"':
                in_str = False
        elif in_chr:
            if c == "\\":
                i += 1
            elif c == "'":
                in_chr = False
        else:
            if c == "/" and nxt == "/":
                in_line = True
                i += 1
            elif c == "/" and nxt == "*":
                in_block = True
                i += 1
            elif c == '"':
                in_str = True
            elif c == "'":
                in_chr = True
            elif c == "{":
                depth += 1
            elif c == "}":
                depth -= 1
                if depth == 0:
                    return src[idx : i + 1]
        i += 1
    raise AssertionError(f"Unbalanced braces for anchor: {anchor!r}")


def extract_function_def(src: str, func_name: str) -> tuple[str, int]:
    """Extract a C++/HIP function/kernel definition (including attributes/launch_bounds line)."""
    pattern = re.compile(rf"\b{re.escape(func_name)}\s*\(")
    for m in pattern.finditer(src):
        pos = m.start()
        # Locate matching ')' of parameter list.
        i = m.end() - 1
        depth = 0
        while i < len(src):
            if src[i] == "(":
                depth += 1
            elif src[i] == ")":
                depth -= 1
                if depth == 0:
                    break
            i += 1
        assert i < len(src), f"Unbalanced parameter list for {func_name}"
        j = i + 1
        while j < len(src) and src[j] in " \t\r\n":
            j += 1
        # Allow trailing qualifiers like noexcept / const
        tail_m = re.match(r"(?:(?:noexcept|const)\s*)*\{", src[j:])
        if not tail_m:
            continue
        # Walk back up to 3 preceding lines to capture __global__/__launch_bounds__/template.
        line_start = src.rfind("\n", 0, pos) + 1
        header_start = line_start
        for _ in range(3):
            prev_end = header_start - 1
            if prev_end <= 0:
                break
            prev_start = src.rfind("\n", 0, prev_end) + 1
            prev_line = src[prev_start:prev_end].strip()
            if (
                prev_line.startswith("__global__")
                or prev_line.startswith("template")
                or "__launch_bounds__" in prev_line
                or prev_line.startswith("bool ")
                or prev_line.startswith("void ")
            ):
                header_start = prev_start
            else:
                break
        body = extract_brace_block(src, src[pos : j + tail_m.end()], pos)
        return src[header_start:pos] + body, pos
    raise AssertionError(f"Missing function/kernel definition for {func_name!r}")


def is_inside_musa_guard(src: str, char_offset: int) -> bool:
    """Track #if/#ifdef/#ifndef/#elif/#else/#endif stack to verify __MUSA_BUILD__ guard."""
    clean = strip_comments(src[:char_offset])
    stack: list[bool] = []
    for raw_line in clean.splitlines():
        line = raw_line.strip()
        if not line.startswith("#"):
            continue
        m_if = re.match(r"#\s*(if|ifdef|ifndef)\b(.*)", line)
        if m_if:
            kind, expr = m_if.group(1), m_if.group(2)
            is_musa = (
                (kind == "ifdef" and re.search(r"\b__MUSA_BUILD__\b", expr) is not None)
                or (
                    kind == "if"
                    and re.search(r"defined\s*\(\s*__MUSA_BUILD__\s*\)", expr) is not None
                    and not re.search(r"!\s*defined\s*\(\s*__MUSA_BUILD__\s*\)", expr)
                )
            )
            stack.append(is_musa)
        elif re.match(r"#\s*elif\b", line):
            if stack:
                expr = line.split("elif", 1)[1]
                stack[-1] = (
                    re.search(r"defined\s*\(\s*__MUSA_BUILD__\s*\)", expr) is not None
                    and not re.search(r"!\s*defined\s*\(\s*__MUSA_BUILD__\s*\)", expr)
                )
        elif re.match(r"#\s*else\b", line):
            if stack:
                stack[-1] = False
        elif re.match(r"#\s*endif\b", line):
            if stack:
                stack.pop()
    return any(stack)


_LOCAL_ARRAY_DECL_RE = re.compile(
    r"(?<!__shared__\s)(?<!__constant__\s)\b"
    r"(?:const\s+)?(?:float|double|half|__half|int|unsigned|unsigned\s+int|"
    r"int32_t|uint32_t|int64_t|uint64_t|int16_t|uint16_t|"
    r"int8_t|uint8_t|size_t|uint2|uint4|float2|float4|int4)\s+"
    r"[A-Za-z_][A-Za-z0-9_]*\s*\[[^\]]+\]\s*[;=]"
)


def _strip_shared_aggregates(code: str) -> str:
    out, i, n = [], 0, len(code)
    pat = re.compile(r"(?:alignas\s*\([^)]*\)\s*)?__shared__\s+(?:alignas\s*\([^)]*\)\s*)?(?:union|struct)\b[^{;]*\{")
    while i < n:
        m = pat.search(code, i)
        if not m:
            out.append(code[i:])
            break
        out.append(code[i:m.start()])
        j, d = m.end() - 1, 0
        while j < n:
            if code[j] == "{":
                d += 1
            elif code[j] == "}":
                d -= 1
                if d == 0:
                    j += 1
                    break
            j += 1
        while j < n and code[j] != ";":
            j += 1
        i = min(n, j + 1)
    return "".join(out)


def assert_zero_local_arrays(kernel_code: str, kernel_name: str) -> None:
    clean = _strip_shared_aggregates(strip_comments(kernel_code))
    for line in clean.splitlines():
        for raw_stmt in line.split(";"):
            stmt = raw_stmt.strip()
            if not stmt:
                continue
            if "__shared__" in stmt or "__constant__" in stmt or re.search(r"\bstatic\b", stmt):
                continue
            m = _LOCAL_ARRAY_DECL_RE.search(stmt + ";")
            assert m is None, (
                f"[0-LMEM] {kernel_name} declares a local stack array ({m.group(0).strip()!r}); "
                "mp_21 forbids local arrays (0 B/thread LMEM law)"
            )


def parse_launch_grid_block(code_snippet: str, kernel_name: str) -> tuple[str, str]:
    m = re.search(
        rf"\b{re.escape(kernel_name)}(?:<[^>]+>)?\s*<<<\s*([^,>]+?)\s*,\s*([^,>]+?)(?:\s*,[^>]*)?>>>",
        code_snippet,
        re.DOTALL,
    )
    assert m is not None, f"Missing kernel launch `{kernel_name}<<<...>>>`"
    return re.sub(r"\s+", " ", m.group(1).strip()), re.sub(r"\s+", " ", m.group(2).strip())


def is_div32_expr(expr: str) -> bool:
    c = expr.replace(" ", "")
    return bool(
        re.search(r"\bn_pad/32\b", c)
        or re.search(r"\bn_pad>>5\b", c)
        or re.search(r"\(n_pad>>5\)", c)
        or re.search(r"unsigned\(n_pad/32\)", c)
        or re.search(r"unsigned\(n_pad>>5\)", c)
        or re.search(r"\(n_act\+31\)/32", c)
        or re.search(r"\(n_act\+31\)>>5", c)
    )


def is_div64_expr(expr: str) -> bool:
    c = expr.replace(" ", "")
    return bool(
        re.search(r"\bn_pad/64\b", c)
        or re.search(r"\bn_pad>>6\b", c)
        or re.search(r"\(n_pad>>6\)", c)
    )


def is_div16_expr(expr: str) -> bool:
    c = expr.replace(" ", "")
    return bool(
        re.search(r"\bn_pad/16\b", c)
        or re.search(r"\bn_pad>>4\b", c)
        or re.search(r"\(n_pad>>4\)", c)
        or re.search(r"unsigned\(n_pad/16\)", c)
        or re.search(r"unsigned\(n_pad>>4\)", c)
    )


# ---------------------------------------------------------------------------
# R1 & R2: Wave L4A 40-Layer O-proj 64-CTA SK4 Static Contract Auditors
# ---------------------------------------------------------------------------

def _extract_rows1_kernel_in_dispatch(dispatch_fn_clean: str, fn_label: str) -> tuple[str, str, str]:
    """Locate the `rows == 1` launch inside the K=4096 inline decode branch."""
    m = re.search(
        r"if\s*\(\s*rows\s*==\s*1\s*\)\s*\{([^{}]*)\}",
        dispatch_fn_clean,
        re.DOTALL,
    )
    assert m is not None, f"[{fn_label}] Missing `if (rows == 1)` dispatch branch"
    branch = m.group(1)
    km = re.search(
        r"\b([A-Za-z_][A-Za-z0-9_]*)\s*<<<\s*([^,>]+?)\s*,\s*([^,>]+?)(?:\s*,[^>]*)?>>>",
        branch,
        re.DOTALL,
    )
    assert km is not None, f"[{fn_label}] Missing kernel launch inside `if (rows == 1)` branch"
    return (
        km.group(1),
        re.sub(r"\s+", " ", km.group(2).strip()),
        re.sub(r"\s+", " ", km.group(3).strip()),
    )


def _audit_oproj_sk4_kernel_body(
    src_raw: str, kernel_name: str, is_mulsig: bool
) -> None:
    kcode, kpos = extract_function_def(src_raw, kernel_name)
    assert is_inside_musa_guard(src_raw, kpos), (
        f"[R1:{kernel_name}] Kernel MUST be guarded inside `#if defined(__MUSA_BUILD__)`"
    )
    assert_zero_local_arrays(kcode, kernel_name)
    clean = strip_comments(kcode)

    assert re.search(r"__launch_bounds__\s*\(\s*512\s*,\s*2\s*\)", clean), (
        f"[R1:{kernel_name}] Must declare `__launch_bounds__(512, 2)` for 2 CTAs/MP occupancy"
    )
    assert "atomicAdd" not in clean, (
        f"[R1:{kernel_name}] FORBIDDEN `atomicAdd` in O-proj SK4 kernel"
    )

    # Bijective Contig64 SK4 coordinate decomposition: 64 CTAs (32 rows/CTA) x 4-way Split-K
    assert re.search(r"\bblockIdx\.x\b", clean), f"[R1:{kernel_name}] Missing `blockIdx.x`"
    assert re.search(r"\bb64\s*=\s*(?:b32\s*>>\s*1|b32\s*/\s*2)\b", clean), (
        f"[R1:{kernel_name}] Must derive `b64 = b32 >> 1` (Contig64 64-row super-tile index)"
    )
    assert re.search(r"\bsub\s*=\s*(?:b32\s*&\s*1|b32\s*%\s*2)\b", clean), (
        f"[R1:{kernel_name}] Must derive `sub = b32 & 1` (upper/lower 32-row half)"
    )
    assert re.search(r"\bk_sub\s*=\s*(?:tid\s*>>\s*7|tid\s*/\s*128)\b", clean), (
        f"[R1:{kernel_name}] Must derive 4-way Split-K `k_sub = tid >> 7`"
    )
    assert re.search(r"\bl128\s*=\s*(?:tid\s*&\s*127|tid\s*%\s*128)\b", clean), (
        f"[R1:{kernel_name}] Must derive `l128 = tid & 127`"
    )
    assert re.search(r"\bk4\s*=\s*(?:l128|tid)\s*&\s*3\b", clean), (
        f"[R1:{kernel_name}] Must derive `k4 = l128 & 3`"
    )
    assert re.search(
        r"\blane256\s*=\s*(?:sub\s*\*\s*128\s*\+\s*l128|\(\s*sub\s*<<\s*7\s*\)\s*[|+]\s*l128)\b",
        clean,
    ), f"[R1:{kernel_name}] Must derive `lane256 = sub * 128 + l128`"

    # Weight base pointer MUST index via b64 (NEVER b32 * 32 * 256!)
    assert not re.search(r"size_t\s*\(\s*b32\s*\)\s*\*\s*32u?\s*\*\s*256u?", clean), (
        f"[R1:{kernel_name}] FATAL Contig64 bug: weight stride uses `b32 * 32 * 256` instead of `b64 * 32 * 256`"
    )
    assert not re.search(r"\bb32\s*\*\s*(?:32u?\s*\*\s*256u?|8192u?)", clean), (
        f"[R1:{kernel_name}] FATAL Contig64 bug: weight stride multiplies `b32` by 64-row tile stride"
    )
    is_two_pass = bool(re.search(
        r"w_u4\s*\+\s*(?:size_t\s*\(\s*b64\s*\)|b64)\s*\*\s*(?:32u?\s*\*\s*256u?|8192u?)"
        r"\s*\+\s*(?:size_t\s*\(\s*k_sub\s*\*\s*4\s*\)|k_sub\s*\*\s*4u?)\s*\*\s*256u?"
        r"\s*\+\s*(?:size_t\s*\(\s*lane256\s*\)|lane256)",
        clean,
    )) and bool(re.search(r"wp1\s*=\s*wp0\s*\+\s*16u?\s*\*\s*256u?\s*;", clean))

    if is_two_pass:
        # Wave M3 (O-09e): 2-pass x 4-tile streaming sx[512] (2,048 B <= 3 KiB S80 cliff)
        assert re.search(r"\buint4\s+w_cur\s*=\s*wp0\s*\[\s*0\s*\]\s*;", clean), (
            f"[R1:{kernel_name}] Missing 2-deep prologue prefetch `uint4 w_cur = wp0[0];`"
        )
        kt4_loops = list(re.finditer(r"for\s*\(\s*int\s+kt\s*=\s*0\s*;\s*kt\s*<\s*4\s*;\s*\+\+kt\s*\)", clean))
        assert len(kt4_loops) == 2, f"[R1:{kernel_name}] Expected 2x 4-tile passes for K=4096 2-pass SK4"
        for lp in kt4_loops:
            lb = extract_brace_block(clean, lp.group(0), lp.start())
            assert re.search(r"\bw_cur\s*=\s*w_nxt\s*;", lb), f"[R1:{kernel_name}] Missing `w_cur = w_nxt;` in 2-pass loop"
            assert len(re.findall(r"__dp4a\s*\(", lb)) == 8, f"[R1:{kernel_name}] Expected 8 `__dp4a` ops per tile"
        assert re.search(r"\bunsigned\s+int\s+sp\s*\[\s*(?:96|3\s*\*\s*32)\s*\]\s*;", clean), (
            f"[R1:{kernel_name}] Must declare `unsigned int sp[96];` in shared union for 3-partial SK4 reduction"
        )
        assert re.search(
            r"if\s*\(\s*k_sub\s*>\s*0\s*&&\s*k4\s*==\s*0\s*\)\s*(?:sm\.)?sp\s*\[\s*\(\s*k_sub\s*-\s*1\s*\)\s*\*\s*32\s*\+\s*\(\s*l128\s*>>\s*2\s*\)\s*\]\s*=\s*acc\s*;",
            clean,
        ), f"[R1:{kernel_name}] Missing `k_sub > 0 && k4 == 0` SMEM partial write to `sm.sp[...]`"
        assert "__syncthreads();" in clean, f"[R1:{kernel_name}] Missing `__syncthreads()` before SK4 partial sum"
        assert re.search(
            r"acc\s*\+\s*(?:sm\.)?sp\s*\[\s*col\s*\]\s*\+\s*(?:sm\.)?sp\s*\[\s*32\s*\+\s*col\s*\]\s*\+\s*(?:sm\.)?sp\s*\[\s*64\s*\+\s*col\s*\]",
            clean,
        ), f"[R1:{kernel_name}] Must reduce all 4 SK4 partials: `acc + sm.sp[col] + sm.sp[32 + col] + sm.sp[64 + col]`"
    else:
        assert re.search(
            r"w_u4\s*\+\s*(?:size_t\s*\(\s*b64\s*\)|b64)\s*\*\s*(?:32u?\s*\*\s*256u?|8192u?)"
            r"\s*\+\s*(?:size_t\s*\(\s*k_sub\s*\*\s*8\s*\)|k_sub\s*\*\s*8u?)\s*\*\s*256u?"
            r"\s*\+\s*(?:size_t\s*\(\s*lane256\s*\)|lane256)",
            clean,
        ), f"[R1:{kernel_name}] Missing exact Contig64 SK4 weight base `w_u4 + b64*32*256 + (k_sub*8)*256 + lane256`"

        # 8-tile K-loop with 2-deep register prefetch & strict tail guard (kt + 1 < 8)
        assert re.search(r"\buint4\s+w_cur\s*=\s*wp\s*\[\s*0\s*\]\s*;", clean), (
            f"[R1:{kernel_name}] Missing 2-deep prologue prefetch `uint4 w_cur = wp[0];`"
        )
        loop_m = re.search(r"for\s*\(\s*int\s+kt\s*=\s*0\s*;\s*kt\s*<\s*8\s*;\s*\+\+kt\s*\)", clean)
        assert loop_m is not None, f"[R1:{kernel_name}] Missing 8-tile SK4 loop `for (int kt = 0; kt < 8; ++kt)`"
        loop_body = extract_brace_block(clean, loop_m.group(0), loop_m.start())
        assert re.search(
            r"if\s*\(\s*kt\s*\+\s*1\s*<\s*8\s*\)\s*(?:\{\s*)?w_nxt\s*=\s*wp\s*\[\s*(?:size_t\s*\(\s*kt\s*\+\s*1\s*\)|kt\s*\+\s*1)\s*\*\s*256u?\s*\]",
            loop_body,
            re.DOTALL,
        ), f"[R1:{kernel_name}] Missing tail-guarded 2-deep prefetch `if (kt + 1 < 8) w_nxt = wp[(kt + 1) * 256u]`"
        assert re.search(r"\bw_cur\s*=\s*w_nxt\s*;", loop_body), (
            f"[R1:{kernel_name}] Missing 2-deep register rotation `w_cur = w_nxt;`"
        )
        assert len(re.findall(r"__dp4a\s*\(", loop_body)) == 8, (
            f"[R1:{kernel_name}] Inner K-loop must issue exactly 8 `__dp4a` ops per uint4 tile"
        )

        # 4-way Split-K SMEM reduction: sp[96], k_sub > 0 store, __syncthreads(), sum of all 4 partials
        assert re.search(r"__shared__\s+unsigned\s+int\s+sp\s*\[\s*(?:96|3\s*\*\s*32)\s*\]\s*;", clean), (
            f"[R1:{kernel_name}] Must declare `__shared__ unsigned int sp[96];` for 3-partial SK4 reduction"
        )
        assert re.search(
            r"if\s*\(\s*k_sub\s*>\s*0\s*&&\s*k4\s*==\s*0\s*\)\s*sp\s*\[\s*\(\s*k_sub\s*-\s*1\s*\)\s*\*\s*32\s*\+\s*\(\s*l128\s*>>\s*2\s*\)\s*\]\s*=\s*acc\s*;",
            clean,
        ), f"[R1:{kernel_name}] Missing `k_sub > 0 && k4 == 0` SMEM partial write to `sp[(k_sub - 1) * 32 + (l128 >> 2)]`"
        assert "__syncthreads();" in clean, f"[R1:{kernel_name}] Missing `__syncthreads()` before SK4 partial sum"
        assert re.search(
            r"acc\s*\+\s*sp\s*\[\s*col\s*\]\s*\+\s*sp\s*\[\s*32\s*\+\s*col\s*\]\s*\+\s*sp\s*\[\s*64\s*\+\s*col\s*\]",
            clean,
        ), f"[R1:{kernel_name}] Must reduce all 4 SK4 partials: `acc + sp[col] + sp[32 + col] + sp[64 + col]`"

    # Output row index, logical_n_out OOB guard, and unsigned->signed bias cancellation
    assert re.search(
        r"\brow\s*=\s*(?:b32\s*\*\s*32\s*\+\s*col|\(\s*b32\s*<<\s*5\s*\)\s*\+\s*col)\b",
        clean,
    ), f"[R1:{kernel_name}] Output row must be `b32 * 32 + col`"
    assert re.search(r"if\s*\(\s*row\s*<\s*logical_n_out\s*\)", clean), (
        f"[R1:{kernel_name}] Missing strict tail-truncation guard `if (row < logical_n_out)`"
    )
    assert re.search(r"w_sums\s*\[\s*row\s*\]\s*<<\s*7", clean) and re.search(r"xsu\s*<<\s*3", clean), (
        f"[R1:{kernel_name}] Missing signed-offset cancellation `(w_sums[row] << 7)` / `(xsu << 3)`"
    )
    assert re.search(r"(?:4096u?\s*<<\s*10|4194304u?)", clean), (
        f"[R1:{kernel_name}] Missing `4096u << 10` constant bias cancellation"
    )

    if is_mulsig:
        assert re.search(r"\bhead\s*=\s*tid\s*>>\s*5\b", clean), (
            f"[R1:{kernel_name}] mulsig kernel must map 16 warps to 16 heads (`head = tid >> 5`)"
        )
        assert re.search(r"att\s*\+\s*size_t\s*\(\s*head\s*\)\s*\*\s*256u?", clean), (
            f"[R1:{kernel_name}] mulsig kernel must index `att + size_t(head) * 256u`"
        )
        assert re.search(r"qg\s*\+\s*size_t\s*\(\s*head\s*\)\s*\*\s*512u?\s*\+\s*256u?", clean), (
            f"[R1:{kernel_name}] mulsig kernel must index gate at `qg + size_t(head) * 512u + 256u`"
        )


def audit_r1_r2_oproj_sk4(imma_u4_src: str) -> None:
    # R2: Audit dispatch sites first to dynamically discover the exact `rows == 1` kernel names.
    dense_fn, dense_pos = extract_function_def(imma_u4_src, "imma_u4_dense_decode")
    assert is_inside_musa_guard(imma_u4_src, dense_pos), (
        "[R2:imma_u4_dense_decode] Must be guarded inside `#if defined(__MUSA_BUILD__)`"
    )
    dense_clean = strip_comments(dense_fn)
    f32_anchor = (
        "if (rows >= 1 && rows < wo_preq_min_rows && !xq && x && w.smooth_off == 0u && w.n_in == 4096"
        if "rows < wo_preq_min_rows" in dense_clean
        else "if (rows >= 1 && rows <= 4 && !xq && x && w.smooth_off == 0u && w.n_in == 4096"
    )
    f32_branch = extract_brace_block(dense_clean, f32_anchor)
    f32_k1, f32_g1, f32_b1 = _extract_rows1_kernel_in_dispatch(f32_branch, "R2:f32_4096")
    assert is_div32_expr(f32_g1) and not is_div64_expr(f32_g1), (
        f"[R2:f32_4096] `rows == 1` MUST launch `n_pad / 32` (64 CTAs), got grid={f32_g1!r}"
    )
    assert f32_b1 == "512", f"[R2:f32_4096] `rows == 1` MUST launch 512 threads/CTA, got {f32_b1!r}"

    # Wave M10-P1: r2 upgraded to 32-row/CTA Split-K=4 (`n_pad / 32`); r4 remains 64-row/CTA (`n_pad / 64`)!
    g_r2, b_r2 = parse_launch_grid_block(f32_branch, "imma_u4_c64_fw512_sk2_inline_f32_4096_r2_kernel")
    assert is_div32_expr(g_r2) and not is_div64_expr(g_r2), (
        f"[R2:imma_u4_c64_fw512_sk2_inline_f32_4096_r2_kernel] Wave M10-P1 32-row/CTA SK4 kernel MUST launch `n_pad / 32`, got {g_r2!r}"
    )
    assert b_r2 == "512", f"[R2:f32_4096_r2] Expected 512T, got {b_r2!r}"
    g_r4, b_r4 = parse_launch_grid_block(f32_branch, "imma_u4_c64_fw512_sk2_inline_f32_4096_r4_kernel")
    assert is_div64_expr(g_r4), (
        f"[R2:imma_u4_c64_fw512_sk2_inline_f32_4096_r4_kernel] 64-row/CTA kernel MUST stay on `n_pad / 64` (got {g_r4!r}); "
        "changing r4 to n_pad/32 causes 2x OOB writes!"
    )
    assert b_r4 == "512", f"[R2:f32_4096_r4] Expected 512T, got {b_r4!r}"

    mulsig_fn, mulsig_pos = extract_function_def(imma_u4_src, "imma_u4_dense_decode_mulsig")
    assert is_inside_musa_guard(imma_u4_src, mulsig_pos), (
        "[R2:imma_u4_dense_decode_mulsig] Must be guarded inside `#if defined(__MUSA_BUILD__)`"
    )
    mulsig_clean = strip_comments(mulsig_fn)
    m_ms_r4 = re.search(r"if\s*\(\s*rows\s*<=\s*4(?:\s*&&\s*!\s*\([^)]*\))?\s*\)", mulsig_clean)
    assert m_ms_r4 is not None, "[R2:imma_u4_dense_decode_mulsig] Missing `if (rows <= 4 ...)` branch"
    mulsig_branch = extract_brace_block(mulsig_clean[m_ms_r4.start():], m_ms_r4.group(0))
    ms_k1, ms_g1, ms_b1 = _extract_rows1_kernel_in_dispatch(mulsig_branch, "R2:mulsig_4096")
    assert is_div32_expr(ms_g1) and not is_div64_expr(ms_g1), (
        f"[R2:mulsig_4096] `rows == 1` MUST launch `n_pad / 32` (64 CTAs), got grid={ms_g1!r}"
    )
    assert ms_b1 == "512", f"[R2:mulsig_4096] `rows == 1` MUST launch 512 threads/CTA, got {ms_b1!r}"

    g_mr2, b_mr2 = parse_launch_grid_block(mulsig_branch, "imma_u4_c64_fw512_sk2_inline_mulsig_4096_r2_kernel")
    assert is_div32_expr(g_mr2) and not is_div64_expr(g_mr2), (
        f"[R2:imma_u4_c64_fw512_sk2_inline_mulsig_4096_r2_kernel] Wave M10-P1 32-row/CTA SK4 kernel MUST launch `n_pad / 32`, got {g_mr2!r}"
    )
    assert b_mr2 == "512", f"[R2:mulsig_4096_r2] Expected 512T, got {b_mr2!r}"
    g_mr4, b_mr4 = parse_launch_grid_block(mulsig_branch, "imma_u4_c64_fw512_sk2_inline_mulsig_4096_r4_kernel")
    assert is_div64_expr(g_mr4), (
        f"[R2:imma_u4_c64_fw512_sk2_inline_mulsig_4096_r4_kernel] 64-row/CTA kernel MUST stay on `n_pad / 64` (got {g_mr4!r}); "
        "changing r4 to n_pad/32 causes 2x OOB writes!"
    )
    assert b_mr4 == "512", f"[R2:mulsig_4096_r4] Expected 512T, got {b_mr4!r}"

    # R1: Audit the exact kernels dispatched for `rows == 1`.
    _audit_oproj_sk4_kernel_body(imma_u4_src, f32_k1, is_mulsig=False)
    _audit_oproj_sk4_kernel_body(imma_u4_src, ms_k1, is_mulsig=True)


# ---------------------------------------------------------------------------
# R4: W1 48-Reg Guard #1 (`imma_repack.hip` moe_combine_norm_down)
# ---------------------------------------------------------------------------

def audit_r4_repack_48reg_guard(repack_src: str) -> None:
    kname = "imma_gr_fused_moe_combine_norm_down_10x4x512_kernel"
    kcode, kpos = extract_function_def(repack_src, kname)
    assert is_inside_musa_guard(repack_src, kpos), (
        f"[R4:{kname}] Kernel MUST be guarded inside `#if defined(__MUSA_BUILD__)`"
    )
    assert_zero_local_arrays(kcode, kname)
    kclean = strip_comments(kcode)

    # Kernel body MUST be 32 rows/CTA (NOT 16 rows/CTA SK8 which doubled combine reads & hit 51 regs!)
    assert not re.search(r"if\s*\(\s*tid\s*<\s*16\s*\)", kclean), (
        f"[R4:{kname}] Kernel body still writes 16 rows/CTA (`if (tid < 16)`); "
        "must restore 32 rows/CTA to match `n_pad / 32` grid and keep regs <= 48"
    )
    assert not re.search(r"\*\s*16\s*\+\s*tid\b", kclean), (
        f"[R4:{kname}] Kernel body still indexes `sub_g * 16 + tid`; must restore 32 rows/CTA"
    )
    assert not re.search(r"\bb64\s*=\s*[A-Za-z_][A-Za-z0-9_]*\s*(?:>>\s*2|/\s*4)\b", kclean), (
        f"[R4:{kname}] Kernel body still splits 64-row super-tile by 4 (16 rows/CTA); must split by 2 (`>> 1`)"
    )
    assert re.search(r"\bb64\s*=\s*[A-Za-z_][A-Za-z0-9_]*\s*(?:>>\s*1|/\s*2)\b", kclean), (
        f"[R4:{kname}] Kernel body must split 64-row super-tile by 2 (`b64 = ... >> 1`, 32 rows/CTA)"
    )
    assert re.search(r"(?:if\s*\(\s*tid\s*<\s*32\s*\)|k_sub\s*==\s*0\s*&&\s*k4\s*==\s*0)", kclean), (
        f"[R4:{kname}] Kernel body must emit 32 output rows per CTA (`if (tid < 32)` or 32-col SK4 writeback)"
    )
    assert re.search(r"(?:\*\s*32\s*\+|\b<<\s*5\s*\+)", kclean), (
        f"[R4:{kname}] Kernel body must write partials at 32-row stride (`... * 32 + ...`)"
    )

    # Dispatch site (`if (do_moe)`) MUST launch `n_pad / 32` (40 CTAs), NEVER `n_pad / 16` (80 CTAs)!
    # Scan ALL `if (do_moe)` blocks so an earlier validation `if (do_moe)` block cannot shadow the launch block.
    clean_all = strip_comments(repack_src)
    do_moe_block: str | None = None
    search_pos = 0
    while True:
        idx = clean_all.find("if (do_moe)", search_pos)
        if idx == -1:
            break
        blk = extract_brace_block(clean_all, "if (do_moe)", idx)
        if kname in blk:
            do_moe_block = blk
            break
        search_pos = idx + len("if (do_moe)")
    assert do_moe_block is not None, f"[R4:do_moe] Missing `{kname}` launch inside any `if (do_moe)` block"
    pgrid_m = re.search(
        r"dim3\s+pgrid\s*\(\s*([^,]+?)\s*,\s*4u?\s*,\s*unsigned\s*\(\s*rows\s*\)\s*\)",
        do_moe_block,
    )
    assert pgrid_m is not None, "[R4:do_moe] Missing `dim3 pgrid(..., 4u, unsigned(rows))` declaration"
    gx = pgrid_m.group(1).strip()
    assert not is_div16_expr(gx), (
        f"[R4:do_moe] REGRESSION: `pgrid.x = {gx!r}` uses `n_pad / 16` (80 CTAs, 2x combine reads, 51 regs > 48!)"
    )
    assert is_div32_expr(gx), (
        f"[R4:do_moe] `pgrid.x` MUST be `n_pad / 32` (40 CTAs, <=48 regs), got {gx!r}"
    )


# ---------------------------------------------------------------------------
# R5: W1 48-Reg Guard #2 (`imma_u4_experts.hip` gu_sk2_256_kernel)
# ---------------------------------------------------------------------------

def audit_r5_gu_sk2_48reg_guard(imma_u4_src: str) -> None:
    kname = "imma_u4_moe_decode_gu_sk2_256_kernel"
    kcode, kpos = extract_function_def(imma_u4_src, kname)
    assert is_inside_musa_guard(imma_u4_src, kpos), (
        f"[R5:{kname}] Kernel MUST be guarded inside `#if defined(__MUSA_BUILD__)`"
    )
    assert_zero_local_arrays(kcode, kname)
    clean = strip_comments(kcode)

    # Anti-regression 1: Forbid 8x 64-bit `uint64_t k0..k7` register pressure blowup (16 VGPRs live!),
    # catching both separate (`uint64_t k7 = ...;`) and comma-chained (`uint64_t k0 = ..., k7 = ...;`) decls.
    u64_decl_stmts = re.findall(r"\b(?:uint64_t|unsigned\s+long\s+long)\b[^;{}]*;", clean)
    u64_k_vars: list[str] = []
    for stmt in u64_decl_stmts:
        # Match declarator names k0..k7 either right after type or after a comma.
        u64_k_vars.extend(re.findall(r"(?:\buint64_t|\bunsigned\s+long\s+long|,)\s*(k[0-7])\b", stmt))
    assert "k7" not in u64_k_vars, (
        f"[R5:{kname}] REGRESSION: declares `uint64_t k7` ({u64_k_vars}; 8x64-bit k0..k7 blows past mp_21 48-reg bucket 47->55!)"
    )
    assert len(u64_k_vars) <= 2, (
        f"[R5:{kname}] REGRESSION: declares {len(u64_k_vars)}x `uint64_t k[0-7]` ({u64_k_vars}); "
        "must keep <= 2 to stay within mp_21 48-VGPR occupancy bucket"
    )

    # Anti-regression 2: Forbid simultaneous 8x pinned `x0..x7` + `g_nxt` in inner Gate/Up K-loop
    kloop_m = re.search(
        r"for\s*\(\s*int\s+kt\s*=\s*kt_beg\s*;\s*kt\s*<\s*kt_end\s*;\s*\+\+kt\s*\)",
        clean,
    )
    assert kloop_m is not None, f"[R5:{kname}] Missing Gate/Up K-loop `for (int kt = kt_beg; kt < kt_end; ++kt)`"
    kloop = extract_brace_block(clean, kloop_m.group(0), kloop_m.start())
    has_x7 = re.search(r"\bx7\b", kloop) is not None
    has_g_nxt = re.search(r"\bg_nxt\b", kloop) is not None
    assert not (has_x7 and has_g_nxt), (
        f"[R5:{kname}] REGRESSION: K-loop simultaneously pins 8x `x0..x7` AND `g_nxt` "
        "(pushes VGPRs past 48-reg boundary -> 47->55 regs, +450 us/tok regression!)"
    )


# ---------------------------------------------------------------------------
# R6 & R7: Nuke #4 Weak Symbol Static Contract (`seams_qwen4.cpp`)
# ---------------------------------------------------------------------------

def audit_r6_r7_nuke4_weak_link(lq_seams_src: str) -> None:
    clean = strip_comments(lq_seams_src)

    # R6a: Strict zero module coupling (no grouped-moe / imma_ includes)
    bad_inc = re.findall(
        r'^\s*#\s*include\s*[<"][^>"]*(?:grouped[-_]?moe|imma_)[^>"]*[>"]',
        clean,
        re.MULTILINE,
    )
    assert not bad_inc, (
        f"[R6:zero-coupling] leapquant-v3 MUST NOT `#include` grouped-moe headers; found {bad_inc}"
    )

    # R6b: `extern "C"` weak declaration of `herd_imma_has_u4_dense(const void*)` inside __MUSA_BUILD__
    weak_decl_re = re.compile(
        r'extern\s+"C"\s+'
        r'(?:__attribute__\s*\(\s*\(\s*(?:__)?weak(?:__)?\s*\)\s*\)\s*)?'
        r'bool\s+herd_imma_has_u4_dense\s*\(\s*const\s+void\s*\*(?:\s*[A-Za-z_][A-Za-z0-9_]*)?\s*\)'
        r'(?:\s*noexcept)?'
        r'(?:\s*__attribute__\s*\(\s*\(\s*(?:__)?weak(?:__)?\s*\)\s*\))?'
        r'\s*;'
    )
    wm_clean = weak_decl_re.search(clean)
    assert wm_clean is not None, (
        "[R6:weak-decl] Missing `extern \"C\" bool herd_imma_has_u4_dense(const void*) ... __attribute__((weak));`"
    )
    assert "__attribute__" in wm_clean.group(0) and "weak" in wm_clean.group(0), (
        f"[R6:weak-decl] Declaration lacks `__attribute__((weak))`: {wm_clean.group(0)!r}"
    )
    wm_raw = weak_decl_re.search(lq_seams_src)
    assert wm_raw is not None and is_inside_musa_guard(lq_seams_src, wm_raw.start()), (
        "[R6:weak-decl] Weak declaration MUST be inside `#if defined(__MUSA_BUILD__)`"
    )

    # R7: `musa_gdn_skip_wo_q8` checks direct weak symbol STRICTLY BEFORE `dlsym` fallback
    fn_code, fn_pos = extract_function_def(lq_seams_src, "musa_gdn_skip_wo_q8")
    assert is_inside_musa_guard(lq_seams_src, fn_pos), (
        "[R7:musa_gdn_skip_wo_q8] Function MUST be guarded inside `#if defined(__MUSA_BUILD__)`"
    )
    fn_clean = strip_comments(fn_code)

    # Hardware preconditions preserved
    assert "HERD_MUSA_GDN_SKIP_WO_Q8" in fn_clean, "[R7] Missing env kill-switch `HERD_MUSA_GDN_SKIP_WO_Q8`"
    assert re.search(
        r"n\s*<\s*1\s*\|\|\s*n\s*>\s*(?:4|31)|n\s*>=\s*1\s*&&\s*n\s*<=\s*(?:4|31)",
        fn_clean,
    ), "[R7] Missing `1 <= n <= 4` (or `1 <= n <= 31`) row-count precondition"
    assert re.search(r"b\.wo\.n_in\s*!=\s*4096|b\.wo\.n_in\s*==\s*4096", fn_clean), (
        "[R7] Missing `b.wo.n_in == 4096` precondition"
    )
    assert re.search(r"b\.wo\.n_out\s*<\s*1024|b\.wo\.n_out\s*>=\s*1024", fn_clean), (
        "[R7] Missing `b.wo.n_out >= 1024` precondition"
    )
    assert re.search(r"e->gated_", fn_clean) and re.search(r"&\s*15u?", fn_clean), (
        "[R7] Missing 16B alignment check on `e->gated_`"
    )

    weak_check_m = re.search(
        r"(?:&\s*herd_imma_has_u4_dense\s*!=\s*nullptr"
        r"|nullptr\s*!=\s*&\s*herd_imma_has_u4_dense"
        r"|if\s*\(\s*&?\s*herd_imma_has_u4_dense\s*\))",
        fn_clean,
    )
    assert weak_check_m is not None, (
        "[R7:weak-precedence] `musa_gdn_skip_wo_q8` must check `&herd_imma_has_u4_dense != nullptr`"
    )
    dlsym_m = re.search(r'dlsym\s*\(\s*RTLD_DEFAULT\s*,\s*"herd_imma_has_u4_dense"\s*\)', fn_clean)
    assert dlsym_m is not None, (
        "[R7:dlsym-fallback] `musa_gdn_skip_wo_q8` must keep `dlsym(RTLD_DEFAULT, \"herd_imma_has_u4_dense\")` fallback"
    )
    assert weak_check_m.start() < dlsym_m.start(), (
        "[R7:weak-precedence] Weak direct-link check MUST execute strictly BEFORE `dlsym` fallback!"
    )
    assert re.search(r"has_u4_dense\s*!=\s*nullptr\s*&&\s*has_u4_dense\s*\(\s*b\.wo\.p\s*\)", fn_clean) or re.search(
        r"has_u4_dense\s*&&\s*has_u4_dense\s*\(\s*b\.wo\.p\s*\)", fn_clean
    ), "[R7:fail-closed] Must null-guard `has_u4_dense` before calling `has_u4_dense(b.wo.p)`"


def audit_all_contracts(sources: dict[str, str]) -> list[str]:
    """Run R1, R2, R4, R5, R6, R7 and collect all failures without short-circuiting."""
    failures: list[str] = []
    checks: list[tuple[str, Callable[[], None]]] = [
        ("R1+R2 (O-proj 64-CTA SK4)", lambda: audit_r1_r2_oproj_sk4(sources["imma_u4_experts.hip"])),
        ("R4 (W1 48-reg repack)", lambda: audit_r4_repack_48reg_guard(sources["imma_repack.hip"])),
        ("R5 (W1 48-reg gu_sk2)", lambda: audit_r5_gu_sk2_48reg_guard(sources["imma_u4_experts.hip"])),
        ("R6+R7 (Nuke #4 weak link)", lambda: audit_r6_r7_nuke4_weak_link(sources["seams_qwen4.cpp"])),
    ]
    for label, fn in checks:
        try:
            fn()
        except AssertionError as exc:
            failures.append(f"{label}: {exc}")
    return failures


# ---------------------------------------------------------------------------
# R3: Python Bit-Exact Contig64 SK4 vs SK2 Simulation (32 CCT Cases + 5 Counterexamples)
# ---------------------------------------------------------------------------

def f32(v: float) -> float:
    return struct.unpack("<f", struct.pack("<f", v))[0]


def f32_bits(v: float) -> int:
    return struct.unpack("<I", struct.pack("<f", v))[0]


def rintf_f32(v: float) -> int:
    """IEEE-754 round-to-nearest-even matching CUDA/HIP/MUSA rintf()."""
    return int(round(f32(v)))


def sig_f32(x: float) -> float:
    xf = f32(x)
    if xf < -88.0:
        return 0.0
    if xf > 88.0:
        return 1.0
    return f32(1.0 / f32(1.0 + f32(math.exp(f32(-xf)))))


def dp4a_u8(a: int, b: int, acc: int) -> int:
    s = acc
    s += (a & 0xFF) * (b & 0xFF)
    s += ((a >> 8) & 0xFF) * ((b >> 8) & 0xFF)
    s += ((a >> 16) & 0xFF) * ((b >> 16) & 0xFF)
    s += ((a >> 24) & 0xFF) * ((b >> 24) & 0xFF)
    return s & 0xFFFFFFFF


class GuardedArray:
    """Bounds-trapping array that raises IndexError on any negative or out-of-range access."""

    __slots__ = ("_data", "name")

    def __init__(self, data: list, name: str) -> None:
        self._data = data
        self.name = name

    def __len__(self) -> int:
        return len(self._data)

    def __getitem__(self, idx: int):
        if idx < 0 or idx >= len(self._data):
            raise IndexError(f"OOB READ on {self.name}[{idx}] (len={len(self._data)})")
        return self._data[idx]

    def __setitem__(self, idx: int, val) -> None:
        if idx < 0 or idx >= len(self._data):
            raise IndexError(f"OOB WRITE on {self.name}[{idx}] (len={len(self._data)})")
        self._data[idx] = val

    def raw(self) -> list:
        return self._data


def pack_contig64_u4_k4096(
    n_pad: int, logical_n_out: int, rng: random.Random, *, poison_tail_nan: bool = False
) -> tuple[GuardedArray, GuardedArray, GuardedArray]:
    """Generate Contig64 U4 packed weights (w_u4, w_scales, w_sums) for K=4096.

    Layout matches `imma_u4_experts.hip`:
      - n_blocks64 = n_pad // 64
      - k128 = 32 (4096 // 128)
      - w_u4 length = n_blocks64 * 32 * 256 tuples of (x, y, z, w) uint32
      - Each uint4 holds 32 nibbles for 1 row and 1 k4 lane:
        low/high nibbles of (x, y, z, w) correspond to xp[0, 4, 8, 12, 16, 20, 24, 28].
    """
    assert n_pad % 64 == 0 and logical_n_out <= n_pad
    n_b64 = n_pad // 64
    total_u4 = n_b64 * 32 * 256
    w_u4: list[tuple[int, int, int, int]] = [(0, 0, 0, 0)] * total_u4
    w_sums = [0] * n_pad
    w_scales = [f32(rng.uniform(-0.15, 0.15) or 0.05) for _ in range(n_pad)]
    if poison_tail_nan:
        for r in range(logical_n_out, n_pad):
            w_scales[r] = float("nan")

    # Fast deterministic fill: 4 words of random 32-bit nibbles per uint4, tracking exact row sums.
    # Use small byte-popcount table for nibbles (lo + hi).
    byte_nib_sum = [(b & 0xF) + ((b >> 4) & 0xF) for b in range(256)]
    getrandbits = rng.getrandbits
    for b64 in range(n_b64):
        row_base = b64 * 64
        b_off = b64 * 32 * 256
        for kt in range(32):
            t_off = b_off + kt * 256
            for l256 in range(256):
                row = row_base + (l256 >> 2)
                wx = getrandbits(32)
                wy = getrandbits(32)
                wz = getrandbits(32)
                ww = getrandbits(32)
                w_u4[t_off + l256] = (wx, wy, wz, ww)
                s = (
                    byte_nib_sum[wx & 0xFF]
                    + byte_nib_sum[(wx >> 8) & 0xFF]
                    + byte_nib_sum[(wx >> 16) & 0xFF]
                    + byte_nib_sum[(wx >> 24) & 0xFF]
                    + byte_nib_sum[wy & 0xFF]
                    + byte_nib_sum[(wy >> 8) & 0xFF]
                    + byte_nib_sum[(wy >> 16) & 0xFF]
                    + byte_nib_sum[(wy >> 24) & 0xFF]
                    + byte_nib_sum[wz & 0xFF]
                    + byte_nib_sum[(wz >> 8) & 0xFF]
                    + byte_nib_sum[(wz >> 16) & 0xFF]
                    + byte_nib_sum[(wz >> 24) & 0xFF]
                    + byte_nib_sum[ww & 0xFF]
                    + byte_nib_sum[(ww >> 8) & 0xFF]
                    + byte_nib_sum[(ww >> 16) & 0xFF]
                    + byte_nib_sum[(ww >> 24) & 0xFF]
                )
                w_sums[row] += s

    return (
        GuardedArray(w_u4, "w_u4"),
        GuardedArray(w_scales, "w_scales"),
        GuardedArray(w_sums, "w_sums"),
    )


def quantize_inline_f32_4096(x: Sequence[float]) -> tuple[list[int], float, int]:
    assert len(x) == 4096
    row_amax = 0.0
    for v in x:
        av = abs(f32(v))
        if av > row_amax:
            row_amax = av
    row_amax = f32(row_amax)
    xsc = f32(row_amax * f32(1.0 / 127.0)) if row_amax > 0.0 else 0.0
    inv = f32(127.0 / row_amax) if row_amax > 0.0 else 0.0
    sx = [0] * 1024
    xsu = 0
    if row_amax > 0.0:
        for i in range(1024):
            base = i * 4
            word = 0
            for lane in range(4):
                q = rintf_f32(f32(f32(x[base + lane]) * inv))
                if q < -127:
                    q = -127
                elif q > 127:
                    q = 127
                u = q + 128
                xsu += u
                word |= (u & 0xFF) << (lane * 8)
            sx[i] = word
    else:
        for i in range(1024):
            sx[i] = 0x80808080
        xsu = 4096 * 128
    return sx, xsc, xsu


def quantize_inline_mulsig_4096(
    att: Sequence[float], qg: Sequence[float]
) -> tuple[list[int], float, int]:
    assert len(att) == 4096 and len(qg) == 8192
    y = [0.0] * 4096
    for head in range(16):
        a_off = head * 256
        g_off = head * 512 + 256
        for d in range(256):
            y[a_off + d] = f32(f32(att[a_off + d]) * sig_f32(qg[g_off + d]))
    return quantize_inline_f32_4096(y)


def sim_contig64_sk2_reference(
    w_u4: GuardedArray,
    w_scales: GuardedArray,
    w_sums: GuardedArray,
    sx: Sequence[int],
    xsc: float,
    xsu: int,
    n_pad: int,
    logical_n_out: int,
    out_scale: float,
) -> list[float]:
    """Reference 32-CTA SK2 model (64 rows/CTA, 2-way Split-K x 16 tiles)."""
    sentinel = f32(-9999.25)
    y = GuardedArray([sentinel] * n_pad, "y_sk2")
    os_f = f32(out_scale)
    for b64 in range(n_pad // 64):
        for col in range(64):
            partials = [0, 0]
            for half in range(2):
                acc_4 = 0
                for k4 in range(4):
                    l256 = (col << 2) | k4
                    acc = 0
                    for kt in range(half * 16, half * 16 + 16):
                        wx, wy, wz, ww = w_u4[b64 * 32 * 256 + kt * 256 + l256]
                        xp_base = kt * 32 + k4
                        acc = dp4a_u8(wx & 0x0F0F0F0F, sx[xp_base + 0], acc)
                        acc = dp4a_u8((wx >> 4) & 0x0F0F0F0F, sx[xp_base + 4], acc)
                        acc = dp4a_u8(wy & 0x0F0F0F0F, sx[xp_base + 8], acc)
                        acc = dp4a_u8((wy >> 4) & 0x0F0F0F0F, sx[xp_base + 12], acc)
                        acc = dp4a_u8(wz & 0x0F0F0F0F, sx[xp_base + 16], acc)
                        acc = dp4a_u8((wz >> 4) & 0x0F0F0F0F, sx[xp_base + 20], acc)
                        acc = dp4a_u8(ww & 0x0F0F0F0F, sx[xp_base + 24], acc)
                        acc = dp4a_u8((ww >> 4) & 0x0F0F0F0F, sx[xp_base + 28], acc)
                    acc_4 = (acc_4 + acc) & 0xFFFFFFFF
                partials[half] = acc_4
            row = b64 * 64 + col
            if row < logical_n_out:
                tot = (partials[0] + partials[1]) & 0xFFFFFFFF
                sdot_u = (tot - (w_sums[row] << 7) - (xsu << 3) + (4096 << 10)) & 0xFFFFFFFF
                sdot = sdot_u - 0x100000000 if (sdot_u & 0x80000000) else sdot_u
                scale_prod = f32(f32(f32(w_scales[row]) * os_f) * xsc)
                y[row] = f32(f32(float(sdot)) * scale_prod)
    return y.raw()


def sim_contig64_sk4_candidate(
    w_u4: GuardedArray,
    w_scales: GuardedArray,
    w_sums: GuardedArray,
    sx: Sequence[int],
    xsc: float,
    xsu: int,
    n_pad: int,
    logical_n_out: int,
    out_scale: float,
    *,
    bug_wrong_b32_stride: bool = False,
    bug_drop_sp64: bool = False,
    bug_unguarded_prefetch: bool = False,
    bug_grid_div64: bool = False,
    bug_drop_logical_guard: bool = False,
) -> list[float]:
    """Exact 64-CTA SK4 model (32 rows/CTA, 4-way Split-K x 8 tiles, 2-deep prefetch)."""
    sentinel = f32(-9999.25)
    y_alloc = logical_n_out if bug_drop_logical_guard else n_pad
    y = GuardedArray([sentinel] * y_alloc, "y_sk4")
    os_f = f32(out_scale)
    grid_x = (n_pad // 64) if bug_grid_div64 else (n_pad // 32)

    for b32 in range(grid_x):
        b64 = b32 >> 1
        sub = b32 & 1
        sp = [0] * 96
        acc_ksub0 = [0] * 32

        for k_sub in range(4):
            for col in range(32):
                acc_4 = 0
                for k4 in range(4):
                    l128 = (col << 2) | k4
                    lane256 = sub * 128 + l128
                    base_b = b32 if bug_wrong_b32_stride else b64
                    wp_base = base_b * 32 * 256 + (k_sub * 8) * 256 + lane256

                    acc = 0
                    w_cur = w_u4[wp_base]
                    for kt in range(8):
                        if bug_unguarded_prefetch:
                            w_nxt = w_u4[wp_base + (kt + 1) * 256]
                        elif kt + 1 < 8:
                            w_nxt = w_u4[wp_base + (kt + 1) * 256]
                        else:
                            w_nxt = (0, 0, 0, 0)
                        wx, wy, wz, ww = w_cur
                        xp_base = (k_sub * 8 + kt) * 32 + k4
                        acc = dp4a_u8(wx & 0x0F0F0F0F, sx[xp_base + 0], acc)
                        acc = dp4a_u8((wx >> 4) & 0x0F0F0F0F, sx[xp_base + 4], acc)
                        acc = dp4a_u8(wy & 0x0F0F0F0F, sx[xp_base + 8], acc)
                        acc = dp4a_u8((wy >> 4) & 0x0F0F0F0F, sx[xp_base + 12], acc)
                        acc = dp4a_u8(wz & 0x0F0F0F0F, sx[xp_base + 16], acc)
                        acc = dp4a_u8((wz >> 4) & 0x0F0F0F0F, sx[xp_base + 20], acc)
                        acc = dp4a_u8(ww & 0x0F0F0F0F, sx[xp_base + 24], acc)
                        acc = dp4a_u8((ww >> 4) & 0x0F0F0F0F, sx[xp_base + 28], acc)
                        w_cur = w_nxt
                    acc_4 = (acc_4 + acc) & 0xFFFFFFFF
                if k_sub > 0:
                    sp[(k_sub - 1) * 32 + col] = acc_4
                else:
                    acc_ksub0[col] = acc_4

        for col in range(32):
            row = b32 * 32 + col
            if bug_drop_logical_guard or row < logical_n_out:
                if bug_drop_sp64:
                    tot = (acc_ksub0[col] + sp[col] + sp[32 + col]) & 0xFFFFFFFF
                else:
                    tot = (acc_ksub0[col] + sp[col] + sp[32 + col] + sp[64 + col]) & 0xFFFFFFFF
                sdot_u = (tot - (w_sums[row] << 7) - (xsu << 3) + (4096 << 10)) & 0xFFFFFFFF
                sdot = sdot_u - 0x100000000 if (sdot_u & 0x80000000) else sdot_u
                scale_prod = f32(f32(f32(w_scales[row]) * os_f) * xsc)
                y[row] = f32(f32(float(sdot)) * scale_prod)
    return y.raw()


@dataclass(frozen=True)
class SimCase:
    name: str
    mode: str  # "f32" or "mulsig"
    n_pad: int
    logical_n_out: int
    out_scale: float
    pattern: str
    seed: int
    poison_tail_nan: bool = False


def _make_sim_inputs(case: SimCase) -> tuple[list[int], float, int]:
    rng = random.Random(case.seed)
    if case.mode == "f32":
        if case.pattern == "zero":
            x = [0.0] * 4096
        elif case.pattern == "extreme_sat":
            x = [f32(1e6 if (i % 3 == 0) else (-1e6 if i % 3 == 1 else 1e-6)) for i in range(4096)]
        elif case.pattern.startswith("spike_"):
            idx = int(case.pattern.split("_")[1])
            x = [0.0] * 4096
            x[idx] = f32(7.25)
        elif case.pattern == "neg_zero_mix":
            x = [-0.0 if (i & 1) else f32(rng.uniform(-0.01, 0.01)) for i in range(4096)]
        else:
            x = [f32(rng.gauss(0.0, 2.5)) for _ in range(4096)]
        return quantize_inline_f32_4096(x)

    # mulsig mode: att[4096], qg[8192]
    if case.pattern == "zero":
        att = [0.0] * 4096
        qg = [f32(rng.uniform(-5.0, 5.0)) for _ in range(8192)]
    elif case.pattern == "extreme_gates":
        att = [f32(rng.uniform(-4.0, 4.0)) for _ in range(4096)]
        qg = [f32(80.0 if (i % 2 == 0) else -80.0) for i in range(8192)]
    elif case.pattern == "extreme_sat":
        att = [f32(5e5 if (i & 1) else -5e5) for i in range(4096)]
        qg = [f32(rng.uniform(-2.0, 2.0)) for _ in range(8192)]
    elif case.pattern.startswith("spike_"):
        idx = int(case.pattern.split("_")[1])
        att = [0.0] * 4096
        qg = [0.0] * 8192
        att[idx] = f32(-13.5)
        head, d = divmod(idx, 256)
        qg[head * 512 + 256 + d] = f32(2.25)
    else:
        att = [f32(rng.gauss(0.0, 1.8)) for _ in range(4096)]
        qg = [f32(rng.gauss(0.0, 3.0)) for _ in range(8192)]
    return quantize_inline_mulsig_4096(att, qg)


def run_r3_simulation_and_counterexamples() -> None:
    # 32 CCT cases: 16 f32 + 16 mulsig covering every (k_sub, k4, sub), tail truncation,
    # real 2048/2030 & 1088/1025 geometry, NaN tail poisoning, all-zero, saturation, out_scale != 1.
    cases: list[SimCase] = [
        # --- 16 f32 cases ---
        SimCase("f32_rand_128", "f32", 128, 128, 1.0, "rand", 101),
        SimCase("f32_rand_256_scale", "f32", 256, 256, 0.125, "rand", 102),
        SimCase("f32_zero_input", "f32", 128, 128, 1.0, "zero", 103),
        SimCase("f32_extreme_sat", "f32", 128, 128, -2.5, "extreme_sat", 104),
        SimCase("f32_neg_zero_mix", "f32", 128, 128, 3.75, "neg_zero_mix", 105),
        SimCase("f32_spike_ksub0_k4_0", "f32", 128, 128, 1.0, "spike_0", 106),
        SimCase("f32_spike_ksub1_k4_1", "f32", 128, 128, 1.0, "spike_1029", 107),
        SimCase("f32_spike_ksub2_k4_2", "f32", 128, 128, 1.0, "spike_2058", 108),
        SimCase("f32_spike_ksub3_k4_3", "f32", 128, 128, 1.0, "spike_4095", 109),
        SimCase("f32_trunc_33_nan_tail", "f32", 64, 33, 1.0, "rand", 110, poison_tail_nan=True),
        SimCase("f32_trunc_65_nan_tail", "f32", 128, 65, 0.5, "rand", 111, poison_tail_nan=True),
        SimCase("f32_trunc_97_nan_tail", "f32", 128, 97, -0.75, "rand", 112, poison_tail_nan=True),
        SimCase("f32_trunc_127_nan_tail", "f32", 128, 127, 1.25, "rand", 113, poison_tail_nan=True),
        SimCase("f32_real_1025_nan_tail", "f32", 1088, 1025, 0.875, "rand", 114, poison_tail_nan=True),
        SimCase("f32_real_2030_nan_tail", "f32", 2048, 2030, 1.0, "rand", 115, poison_tail_nan=True),
        SimCase("f32_real_2048_full", "f32", 2048, 2048, 0.25, "rand", 116),
        # --- 16 mulsig cases ---
        SimCase("ms_rand_128", "mulsig", 128, 128, 1.0, "rand", 201),
        SimCase("ms_rand_256_scale", "mulsig", 256, 256, 0.375, "rand", 202),
        SimCase("ms_zero_att", "mulsig", 128, 128, 1.0, "zero", 203),
        SimCase("ms_extreme_gates", "mulsig", 128, 128, 1.5, "extreme_gates", 204),
        SimCase("ms_extreme_sat", "mulsig", 128, 128, -1.25, "extreme_sat", 205),
        SimCase("ms_spike_ksub0_h0", "mulsig", 128, 128, 1.0, "spike_3", 206),
        SimCase("ms_spike_ksub1_h4", "mulsig", 128, 128, 1.0, "spike_1031", 207),
        SimCase("ms_spike_ksub2_h8", "mulsig", 128, 128, 1.0, "spike_2062", 208),
        SimCase("ms_spike_ksub3_h15", "mulsig", 128, 128, 1.0, "spike_4094", 209),
        SimCase("ms_trunc_33_nan_tail", "mulsig", 64, 33, 1.0, "rand", 210, poison_tail_nan=True),
        SimCase("ms_trunc_65_nan_tail", "mulsig", 128, 65, 2.0, "rand", 211, poison_tail_nan=True),
        SimCase("ms_trunc_97_nan_tail", "mulsig", 128, 97, -0.5, "rand", 212, poison_tail_nan=True),
        SimCase("ms_trunc_127_nan_tail", "mulsig", 128, 127, 0.625, "rand", 213, poison_tail_nan=True),
        SimCase("ms_real_1025_nan_tail", "mulsig", 1088, 1025, 1.125, "rand", 214, poison_tail_nan=True),
        SimCase("ms_real_2030_nan_tail", "mulsig", 2048, 2030, 1.0, "rand", 215, poison_tail_nan=True),
        SimCase("ms_real_2048_full", "mulsig", 2048, 2048, -0.25, "rand", 216),
    ]
    assert len(cases) == 32

    # Cache packed weights per (n_pad, logical_n_out, poison_tail_nan) to keep 32-case suite fast.
    w_cache: dict[tuple[int, int, bool], tuple[GuardedArray, GuardedArray, GuardedArray]] = {}
    sentinel_bits = f32_bits(-9999.25)

    for c in cases:
        key = (c.n_pad, c.logical_n_out, c.poison_tail_nan)
        if key not in w_cache:
            w_cache[key] = pack_contig64_u4_k4096(
                c.n_pad, c.logical_n_out, random.Random(c.seed * 31 + 7), poison_tail_nan=c.poison_tail_nan
            )
        w_u4, w_scales, w_sums = w_cache[key]
        sx, xsc, xsu = _make_sim_inputs(c)

        ref = sim_contig64_sk2_reference(
            w_u4, w_scales, w_sums, sx, xsc, xsu, c.n_pad, c.logical_n_out, c.out_scale
        )
        got = sim_contig64_sk4_candidate(
            w_u4, w_scales, w_sums, sx, xsc, xsu, c.n_pad, c.logical_n_out, c.out_scale
        )

        # Bit-identical across every logical output row AND untouched sentinel in tail rows.
        for r in range(c.logical_n_out):
            assert not math.isnan(got[r]), f"[R3:{c.name}] NaN leaked into logical row {r}"
            assert f32_bits(got[r]) == f32_bits(ref[r]), (
                f"[R3:{c.name}] Bit mismatch at row={r}: sk4={got[r]} vs sk2={ref[r]}"
            )
        for r in range(c.logical_n_out, c.n_pad):
            assert f32_bits(got[r]) == sentinel_bits, (
                f"[R3:{c.name}] Tail row {r} >= logical_n_out={c.logical_n_out} was clobbered!"
            )

    # 5 explicit falsifying counterexamples proving every bug mode fails loudly.
    w_u4, w_scales, w_sums = w_cache[(128, 97, True)]
    sx, xsc, xsu = _make_sim_inputs(SimCase("ce", "f32", 128, 97, 1.0, "rand", 999))
    ref_ce = sim_contig64_sk2_reference(w_u4, w_scales, w_sums, sx, xsc, xsu, 128, 97, 1.0)

    # Counterexample 1: Wrong b32 * 32 * 256 stride -> immediate OOB IndexError
    try:
        sim_contig64_sk4_candidate(
            w_u4, w_scales, w_sums, sx, xsc, xsu, 128, 97, 1.0, bug_wrong_b32_stride=True
        )
    except IndexError:
        pass
    else:
        raise AssertionError("[R3:CE1] Broken `b32 * 32 * 256` indexing failed to trap!")

    # Counterexample 2: Dropped sp[64 + col] (k_sub == 3) -> numerical mismatch on k_sub==3 spike
    sx_k3, xsc_k3, xsu_k3 = _make_sim_inputs(SimCase("ce_k3", "f32", 128, 97, 1.0, "spike_4095", 998))
    ref_k3 = sim_contig64_sk2_reference(w_u4, w_scales, w_sums, sx_k3, xsc_k3, xsu_k3, 128, 97, 1.0)
    bad_k3 = sim_contig64_sk4_candidate(
        w_u4, w_scales, w_sums, sx_k3, xsc_k3, xsu_k3, 128, 97, 1.0, bug_drop_sp64=True
    )
    assert any(f32_bits(bad_k3[r]) != f32_bits(ref_k3[r]) for r in range(97)), (
        "[R3:CE2] Dropping `sp[64 + col]` was not caught by k_sub==3 spike!"
    )

    # Counterexample 3: Unguarded `kt + 1` prefetch -> immediate OOB IndexError on last tile
    try:
        sim_contig64_sk4_candidate(
            w_u4, w_scales, w_sums, sx, xsc, xsu, 128, 97, 1.0, bug_unguarded_prefetch=True
        )
    except IndexError:
        pass
    else:
        raise AssertionError("[R3:CE3] Unguarded `kt + 1` prefetch failed to trigger OOB trap!")

    # Counterexample 4: Launching 32-row SK4 kernel with stale `n_pad / 64` grid -> upper rows dropped
    bad_grid = sim_contig64_sk4_candidate(
        w_u4, w_scales, w_sums, sx, xsc, xsu, 128, 97, 1.0, bug_grid_div64=True
    )
    assert all(f32_bits(bad_grid[r]) == sentinel_bits for r in range(64, 97)) and any(
        f32_bits(bad_grid[r]) != f32_bits(ref_ce[r]) for r in range(64, 97)
    ), "[R3:CE4] Stale `n_pad / 64` launch grid must leave rows [64..96] uncomputed!"

    # Counterexample 5: Dropped `row < logical_n_out` guard -> immediate OOB write on GuardedArray
    try:
        sim_contig64_sk4_candidate(
            w_u4, w_scales, w_sums, sx, xsc, xsu, 128, 97, 1.0, bug_drop_logical_guard=True
        )
    except IndexError:
        pass
    else:
        raise AssertionError("[R3:CE5] Missing `row < logical_n_out` guard failed to trap OOB write!")


# ---------------------------------------------------------------------------
# R8: Real `g++` Triple-Probe ELF Weak-Symbol Behavioral Proof
# ---------------------------------------------------------------------------

_CONSUMER_CPP = r"""
#include <cstdint>
#include <cstdio>
#include <dlfcn.h>

extern "C" bool herd_imma_has_u4_dense(const void* ptr) noexcept __attribute__((weak));

static const int kHitAnchor = 42;
static const int kMissAnchor = 99;

extern "C" const void* probe_hit_ptr() noexcept { return &kHitAnchor; }

int main(int argc, char** argv) {
    if (argc > 1 && argv[1][0] != '\0') {
        void* h = dlopen(argv[1], RTLD_NOW | RTLD_GLOBAL);
        if (!h) {
            std::fprintf(stderr, "dlopen failed: %s\n", dlerror());
            return 2;
        }
    }
    using Fn = bool (*)(const void*) noexcept;
    Fn weak_fn = (&herd_imma_has_u4_dense != nullptr) ? &herd_imma_has_u4_dense : nullptr;
    Fn dlsym_fn = reinterpret_cast<Fn>(dlsym(RTLD_DEFAULT, "herd_imma_has_u4_dense"));
    Fn eff_fn = (weak_fn != nullptr) ? weak_fn : dlsym_fn;

    const int eff_hit = (eff_fn != nullptr && eff_fn(&kHitAnchor)) ? 1 : 0;
    const int eff_miss = (eff_fn != nullptr && eff_fn(&kMissAnchor)) ? 1 : 0;
    const int eff_null = (eff_fn != nullptr && eff_fn(nullptr)) ? 1 : 0;
    std::printf("weak=%d dlsym=%d eff=%d hit=%d miss=%d null=%d\n",
                weak_fn != nullptr ? 1 : 0,
                dlsym_fn != nullptr ? 1 : 0,
                eff_fn != nullptr ? 1 : 0,
                eff_hit, eff_miss, eff_null);
    return 0;
}
"""

_PROVIDER_CPP = r"""
extern "C" const void* probe_hit_ptr() noexcept __attribute__((weak));

extern "C" __attribute__((visibility("default")))
bool herd_imma_has_u4_dense(const void* ptr) noexcept {
    if (!ptr || &probe_hit_ptr == nullptr) return false;
    return ptr == probe_hit_ptr();
}
"""


def _parse_kv_line(text: str) -> dict[str, int]:
    out: dict[str, int] = {}
    for tok in text.strip().split():
        k, v = tok.split("=", 1)
        out[k] = int(v)
    return out


def run_r8_real_gxx_weak_probes() -> None:
    gxx = shutil.which("g++")
    assert gxx is not None, "[R8] `g++` is required to verify ELF weak-symbol linkage behavior"

    with tempfile.TemporaryDirectory(prefix="wave_l4a_weak_probe_") as tmpdir:
        td = pathlib.Path(tmpdir)
        c_src = td / "consumer.cpp"
        p_src = td / "provider.cpp"
        c_src.write_text(_CONSUMER_CPP, encoding="utf-8")
        p_src.write_text(_PROVIDER_CPP, encoding="utf-8")

        c_obj = td / "consumer.o"
        p_obj = td / "provider.o"
        p_so = td / "libprovider.so"
        bin_standalone = td / "probe_standalone"
        bin_static = td / "probe_static_no_rdynamic"
        bin_dlopen = td / "probe_dlopen_fallback"

        def run_cmd(cmd: list[str]) -> str:
            res = subprocess.run(cmd, capture_output=True, text=True, check=False)
            assert res.returncode == 0, (
                f"[R8] Command failed ({res.returncode}): {' '.join(cmd)}\n"
                f"stdout={res.stdout}\nstderr={res.stderr}"
            )
            return res.stdout

        run_cmd([gxx, "-std=c++17", "-O2", "-c", str(c_src), "-o", str(c_obj)])
        run_cmd([gxx, "-std=c++17", "-O2", "-c", str(p_src), "-o", str(p_obj)])

        # Probe A: Consumer alone (no provider linked) -> weak null, dlsym null, fail-closed false
        run_cmd([gxx, "-std=c++17", "-O2", str(c_obj), "-ldl", "-o", str(bin_standalone)])
        kv_a = _parse_kv_line(run_cmd([str(bin_standalone)]))
        assert kv_a == {"weak": 0, "dlsym": 0, "eff": 0, "hit": 0, "miss": 0, "null": 0}, (
            f"[R8:ProbeA-standalone] Expected fail-closed all-zero, got {kv_a}"
        )

        # Probe B: Consumer + Provider `.o` statically linked WITHOUT `-rdynamic`!
        # Proves why `dlsym(RTLD_DEFAULT, ...)` silently broke on static `strata-poly`
        # AND proves ELF weak direct linkage resolves 100% cleanly!
        run_cmd([gxx, "-std=c++17", "-O2", str(c_obj), str(p_obj), "-ldl", "-o", str(bin_static)])
        kv_b = _parse_kv_line(run_cmd([str(bin_static)]))
        assert kv_b == {"weak": 1, "dlsym": 0, "eff": 1, "hit": 1, "miss": 0, "null": 0}, (
            f"[R8:ProbeB-static-no-rdynamic] Expected weak=1,dlsym=0,hit=1,miss=0,null=0, got {kv_b}"
        )

        # Probe C: Dynamic-plugin fallback (`dlopen(RTLD_GLOBAL)`) when provider is not statically linked
        run_cmd([gxx, "-std=c++17", "-O2", "-shared", "-fPIC", str(p_src), "-o", str(p_so)])
        run_cmd([gxx, "-std=c++17", "-O2", "-rdynamic", str(c_obj), "-ldl", "-o", str(bin_dlopen)])
        kv_c = _parse_kv_line(run_cmd([str(bin_dlopen), str(p_so)]))
        assert kv_c == {"weak": 0, "dlsym": 1, "eff": 1, "hit": 1, "miss": 0, "null": 0}, (
            f"[R8:ProbeC-dlopen-fallback] Expected weak=0,dlsym=1,hit=1,miss=0,null=0, got {kv_c}"
        )


# ---------------------------------------------------------------------------
# R9: Self-Contained Realistic Golden Snapshot + 17 Adversarial Negative Mutations
# ---------------------------------------------------------------------------

def _build_golden_sources() -> dict[str, str]:
    imma_u4_golden = r"""
#if defined(__MUSA_BUILD__)
__global__ void __launch_bounds__(512, 2)
imma_u4_c64_fw512_sk2_inline_f32_4096_r1_kernel(const uint4* __restrict__ w_u4,
                                                const float* __restrict__ w_scales,
                                                const uint32_t* __restrict__ w_sums,
                                                const float* __restrict__ x,
                                                float* __restrict__ y,
                                                int logical_n_out, float out_scale) {
    const int tid = int(threadIdx.x);
    const int b32 = int(blockIdx.x);
    const int b64 = b32 >> 1;
    const int sub = b32 & 1;
    const int k_sub = tid >> 7;
    const int l128 = tid & 127;
    const int k4 = l128 & 3;
    const int lane256 = sub * 128 + l128;
    __shared__ uint32_t sx[1024];
    const uint4* wp = w_u4 + size_t(b64) * 32u * 256u + size_t(k_sub * 8) * 256u + size_t(lane256);
    unsigned int acc = 0u;
    uint4 w_cur = wp[0];
    for (int kt = 0; kt < 8; ++kt) {
        uint4 w_nxt{};
        if (kt + 1 < 8) w_nxt = wp[size_t(kt + 1) * 256u];
        const uint32_t* xp = sx + (k_sub * 8 + kt) * 32 + k4;
        acc = __dp4a(w_cur.x & 0x0F0F0F0Fu, xp[0],  acc); acc = __dp4a((w_cur.x >> 4) & 0x0F0F0F0Fu, xp[4],  acc);
        acc = __dp4a(w_cur.y & 0x0F0F0F0Fu, xp[8],  acc); acc = __dp4a((w_cur.y >> 4) & 0x0F0F0F0Fu, xp[12], acc);
        acc = __dp4a(w_cur.z & 0x0F0F0F0Fu, xp[16], acc); acc = __dp4a((w_cur.z >> 4) & 0x0F0F0F0Fu, xp[20], acc);
        acc = __dp4a(w_cur.w & 0x0F0F0F0Fu, xp[24], acc); acc = __dp4a((w_cur.w >> 4) & 0x0F0F0F0Fu, xp[28], acc);
        w_cur = w_nxt;
    }
    __shared__ unsigned int sp[96];
    if (k_sub > 0 && k4 == 0) sp[(k_sub - 1) * 32 + (l128 >> 2)] = acc;
    __syncthreads();
    if (k_sub == 0 && k4 == 0) {
        const int col = l128 >> 2;
        const int row = b32 * 32 + col;
        if (row < logical_n_out) {
            const uint32_t tot = acc + sp[col] + sp[32 + col] + sp[64 + col];
            const int32_t sdot = int32_t(tot - (w_sums[row] << 7) - (xsu << 3) + (4096u << 10));
            y[row] = float(sdot) * (w_scales[row] * out_scale * xsc);
        }
    }
}

__global__ void __launch_bounds__(512, 2)
imma_u4_c64_fw512_sk2_inline_mulsig_4096_r1_kernel(const uint4* __restrict__ w_u4,
                                                   const float* __restrict__ w_scales,
                                                   const uint32_t* __restrict__ w_sums,
                                                   const float* __restrict__ att,
                                                   const float* __restrict__ qg,
                                                   float* __restrict__ y,
                                                   int logical_n_out, float out_scale) {
    const int tid = int(threadIdx.x);
    const int b32 = int(blockIdx.x);
    const int b64 = b32 >> 1;
    const int sub = b32 & 1;
    const int head = tid >> 5;
    const int lane = tid & 31;
    const int k_sub = tid >> 7;
    const int l128 = tid & 127;
    const int k4 = l128 & 3;
    const int lane256 = sub * 128 + l128;
    __shared__ uint32_t sx[1024];
    const float4* a4 = reinterpret_cast<const float4*>(att + size_t(head) * 256u);
    const float4* g4 = reinterpret_cast<const float4*>(qg + size_t(head) * 512u + 256u);
    const uint4* wp = w_u4 + size_t(b64) * 32u * 256u + size_t(k_sub * 8) * 256u + size_t(lane256);
    unsigned int acc = 0u;
    uint4 w_cur = wp[0];
    for (int kt = 0; kt < 8; ++kt) {
        uint4 w_nxt{};
        if (kt + 1 < 8) w_nxt = wp[size_t(kt + 1) * 256u];
        const uint32_t* xp = sx + (k_sub * 8 + kt) * 32 + k4;
        acc = __dp4a(w_cur.x & 0x0F0F0F0Fu, xp[0],  acc); acc = __dp4a((w_cur.x >> 4) & 0x0F0F0F0Fu, xp[4],  acc);
        acc = __dp4a(w_cur.y & 0x0F0F0F0Fu, xp[8],  acc); acc = __dp4a((w_cur.y >> 4) & 0x0F0F0F0Fu, xp[12], acc);
        acc = __dp4a(w_cur.z & 0x0F0F0F0Fu, xp[16], acc); acc = __dp4a((w_cur.z >> 4) & 0x0F0F0F0Fu, xp[20], acc);
        acc = __dp4a(w_cur.w & 0x0F0F0F0Fu, xp[24], acc); acc = __dp4a((w_cur.w >> 4) & 0x0F0F0F0Fu, xp[28], acc);
        w_cur = w_nxt;
    }
    __shared__ unsigned int sp[96];
    if (k_sub > 0 && k4 == 0) sp[(k_sub - 1) * 32 + (l128 >> 2)] = acc;
    __syncthreads();
    if (k_sub == 0 && k4 == 0) {
        const int col = l128 >> 2;
        const int row = b32 * 32 + col;
        if (row < logical_n_out) {
            const uint32_t tot = acc + sp[col] + sp[32 + col] + sp[64 + col];
            const int32_t sdot = int32_t(tot - (w_sums[row] << 7) - (xsu << 3) + (4096u << 10));
            y[row] = float(sdot) * (w_scales[row] * out_scale * xsc);
        }
    }
}

template <bool HAS_SHARED, bool INLINE_TOP8>
__global__ void __launch_bounds__(256, 4)
imma_u4_moe_decode_gu_sk2_256_kernel(const void* const* __restrict__ d_slots_layer) {
    __shared__ uint32_t sx[512];
    __shared__ uint32_t s_key[256];
    for (int kt = kt_beg; kt < kt_end; ++kt) {
        const uint4 g_cur = wg_u4[w_base + size_t(kt) * 256u];
        const uint4 u_cur = wu_u4[w_base + size_t(kt) * 256u];
        const uint32_t* xp = sx + kt * 32 + k4;
        ag = __dp4a(g_cur.x & 0x0F0F0F0Fu, xp[0], ag);
        au = __dp4a(u_cur.x & 0x0F0F0F0Fu, xp[0], au);
    }
}

bool imma_u4_dense_decode(const ImmaU4DenseMeta& w, const float* x, const void* xq,
                          float* y, int rows, void* stream, float out_scale) {
    if (rows >= 1 && rows <= 4 && !xq && x && w.smooth_off == 0u && w.n_in == 4096 && n_pad >= 1024 &&
        ((reinterpret_cast<uintptr_t>(x) & 15u) == 0u)) {
        if (rows == 1) {
            imma_u4_c64_fw512_sk2_inline_f32_4096_r1_kernel<<<n_pad / 32, 512, 0, st>>>(
                w_u4, w_sc, w_su, x, y, w.n_out, out_scale);
        } else if (rows == 2) {
            imma_u4_c64_fw512_sk2_inline_f32_4096_r2_kernel<<<n_pad / 32, 512, 0, st>>>(
                w_u4, w_sc, w_su, x, y, w.n_out, rows, out_scale);
        } else {
            imma_u4_c64_fw512_sk2_inline_f32_4096_r4_kernel<<<n_pad / 64, 512, 0, st>>>(
                w_u4, w_sc, w_su, x, y, w.n_out, rows, out_scale);
        }
        return true;
    }
    return false;
}

bool imma_u4_dense_decode_mulsig(const ImmaU4DenseMeta& w, const float* att, const float* qg,
                                 float* y, int rows, void* stream, float out_scale) {
    if (rows <= 4) {
        if (rows == 1) {
            imma_u4_c64_fw512_sk2_inline_mulsig_4096_r1_kernel<<<n_pad / 32, 512, 0, st>>>(
                w_u4, w_sc, w_su, att, qg, y, w.n_out, out_scale);
        } else if (rows == 2) {
            imma_u4_c64_fw512_sk2_inline_mulsig_4096_r2_kernel<<<n_pad / 32, 512, 0, st>>>(
                w_u4, w_sc, w_su, att, qg, y, w.n_out, rows, out_scale);
        } else {
            imma_u4_c64_fw512_sk2_inline_mulsig_4096_r4_kernel<<<n_pad / 64, 512, 0, st>>>(
                w_u4, w_sc, w_su, att, qg, y, w.n_out, rows, out_scale);
        }
        return true;
    }
    return false;
}
#endif
"""

    imma_repack_golden = r"""
#if defined(__MUSA_BUILD__)
template <bool IS_U4>
__global__ void __launch_bounds__(512, 2)
imma_gr_fused_moe_combine_norm_down_10x4x512_kernel(const uint4* __restrict__ w,
                                                    float* __restrict__ partials,
                                                    int n_in, int n_out_padded, int n_used, float eps) {
    const int b32 = int(blockIdx.x);
    const int ks = int(blockIdx.y);
    const int row = int(blockIdx.z);
    const int b64 = b32 >> 1;
    const int sub = b32 & 1;
    const int tid = int(threadIdx.x);
    __shared__ unsigned int sr_a[128];
    if (tid < 32) {
        partials[(size_t(row) * 4u + size_t(ks)) * size_t(n_out_padded) + size_t(b32 * 32 + tid)] = 0.0f;
    }
}

bool launch_gr_fused(bool do_moe, int n_pad, int rows) {
    if (do_moe) {
        if (rows < 1) return false;
    }
    if (do_moe) {
        const dim3 pgrid(unsigned(n_pad / 32), 4u, unsigned(rows));
        imma_gr_fused_moe_combine_norm_down_10x4x512_kernel<true><<<pgrid, 512, 0, s>>>(
            wd_u4, partials, w_down.n_in, n_pad, n_used, eps);
    }
    return true;
}
#endif
"""

    lq_seams_golden = r"""
#include "qwen4.hpp"
#include <cstdint>
#include <cstdlib>
#if defined(__MUSA_BUILD__)
#include <dlfcn.h>
extern "C" bool herd_imma_has_u4_dense(const void* ptr) noexcept __attribute__((weak));
#endif

#if defined(__MUSA_BUILD__)
bool musa_gdn_skip_wo_q8(const Qwen4* e, const Qwen4::Block& b, int n) noexcept {
    static const bool env_on = [] {
        const char* v = std::getenv("HERD_MUSA_GDN_SKIP_WO_Q8");
        return !(v && v[0] == '0');
    }();
    if (!env_on || !e || n < 1 || n > 4) return false;
    if (!b.wo.p || b.wo.n_in != 4096 || b.wo.n_out < 1024) return false;
    if (!e->gated_ || (reinterpret_cast<std::uintptr_t>(e->gated_) & 15u) != 0u) return false;
    using HasU4DenseFn = bool (*)(const void*) noexcept;
    static const HasU4DenseFn has_u4_dense = []() noexcept -> HasU4DenseFn {
        if (&herd_imma_has_u4_dense != nullptr) return &herd_imma_has_u4_dense;
        return reinterpret_cast<HasU4DenseFn>(dlsym(RTLD_DEFAULT, "herd_imma_has_u4_dense"));
    }();
    return has_u4_dense != nullptr && has_u4_dense(b.wo.p);
}
#endif
"""
    return {
        "imma_u4_experts.hip": imma_u4_golden,
        "imma_repack.hip": imma_repack_golden,
        "seams_qwen4.cpp": lq_seams_golden,
    }


def _mutate_once(text: str, old: str, new: str) -> str:
    assert old in text, f"Mutation anchor not found: {old!r}"
    return text.replace(old, new, 1)


def run_r9_golden_and_mutations() -> None:
    golden = _build_golden_sources()
    golden_failures = audit_all_contracts(golden)
    assert not golden_failures, f"[R9:Golden] False positive on valid Golden snapshot: {golden_failures}"

    # 17 single-fault adversarial mutations (table-driven: name, file, old, new, expected_tag)
    mutations: list[tuple[str, str, str, str, str]] = [
        (
            "M01_oproj_f32_grid_div64",
            "imma_u4_experts.hip",
            "imma_u4_c64_fw512_sk2_inline_f32_4096_r1_kernel<<<n_pad / 32, 512, 0, st>>>",
            "imma_u4_c64_fw512_sk2_inline_f32_4096_r1_kernel<<<n_pad / 64, 512, 0, st>>>",
            "R2:f32_4096",
        ),
        (
            "M02_oproj_mulsig_grid_div64",
            "imma_u4_experts.hip",
            "imma_u4_c64_fw512_sk2_inline_mulsig_4096_r1_kernel<<<n_pad / 32, 512, 0, st>>>",
            "imma_u4_c64_fw512_sk2_inline_mulsig_4096_r1_kernel<<<n_pad / 64, 512, 0, st>>>",
            "R2:mulsig_4096",
        ),
        (
            "M03_oproj_blind_sed_r4_div32",
            "imma_u4_experts.hip",
            "imma_u4_c64_fw512_sk2_inline_f32_4096_r4_kernel<<<n_pad / 64, 512, 0, st>>>",
            "imma_u4_c64_fw512_sk2_inline_f32_4096_r4_kernel<<<n_pad / 32, 512, 0, st>>>",
            "r4_kernel",
        ),
        (
            "M04_oproj_f32_wrong_b32_stride",
            "imma_u4_experts.hip",
            "const uint4* wp = w_u4 + size_t(b64) * 32u * 256u + size_t(k_sub * 8) * 256u + size_t(lane256);",
            "const uint4* wp = w_u4 + size_t(b32) * 32u * 256u + size_t(k_sub * 8) * 256u + size_t(lane256);",
            "b32 * 32 * 256",
        ),
        (
            "M05_oproj_mulsig_unguarded_prefetch",
            "imma_u4_experts.hip",
            "if (kt + 1 < 8) w_nxt = wp[size_t(kt + 1) * 256u];",
            "w_nxt = wp[size_t(kt + 1) * 256u];",
            "tail-guarded 2-deep prefetch",
        ),
        (
            "M06_oproj_f32_drop_sp64",
            "imma_u4_experts.hip",
            "const uint32_t tot = acc + sp[col] + sp[32 + col] + sp[64 + col];",
            "const uint32_t tot = acc + sp[col] + sp[32 + col];",
            "all 4 SK4 partials",
        ),
        (
            "M07_oproj_f32_atomicAdd",
            "imma_u4_experts.hip",
            "sp[(k_sub - 1) * 32 + (l128 >> 2)] = acc;",
            "atomicAdd(&sp[(k_sub - 1) * 32 + (l128 >> 2)], acc);",
            "atomicAdd",
        ),
        (
            "M08_oproj_f32_local_array_lmem",
            "imma_u4_experts.hip",
            "unsigned int acc = 0u;",
            "unsigned int acc = 0u; float spill_tmp[8];",
            "0-LMEM",
        ),
        (
            "M09_oproj_f32_drop_logical_guard",
            "imma_u4_experts.hip",
            "if (row < logical_n_out) {",
            "if (true) {",
            "logical_n_out",
        ),
        (
            "M10_w1_repack_grid_div16",
            "imma_repack.hip",
            "const dim3 pgrid(unsigned(n_pad / 32), 4u, unsigned(rows));",
            "const dim3 pgrid(unsigned(n_pad / 16), 4u, unsigned(rows));",
            "n_pad / 16",
        ),
        (
            "M11_w1_repack_16row_kernel_mismatch",
            "imma_repack.hip",
            "if (tid < 32) {",
            "if (tid < 16) {",
            "16 rows/CTA",
        ),
        (
            "M12_w1_repack_local_array_lmem",
            "imma_repack.hip",
            "__shared__ unsigned int sr_a[128];",
            "__shared__ unsigned int sr_a[128]; float lmem_arr[4];",
            "0-LMEM",
        ),
        (
            "M13_w1_gu_sk2_u64_k7_regression",
            "imma_u4_experts.hip",
            "__shared__ uint32_t s_key[256];",
            "uint64_t k0 = 0, k1 = 0, k2 = 0, k3 = 0, k4 = 0, k5 = 0, k6 = 0, k7 = 0;",
            "uint64_t k7",
        ),
        (
            "M14_w1_gu_sk2_x7_plus_gnxt_regression",
            "imma_u4_experts.hip",
            "ag = __dp4a(g_cur.x & 0x0F0F0F0Fu, xp[0], ag);",
            "const uint32_t x7 = xp[28]; uint4 g_nxt{}; ag = __dp4a(g_cur.x & 0x0F0F0F0Fu, x7, ag);",
            "simultaneously pins 8x",
        ),
        (
            "M15_nuke4_missing_weak_attr",
            "seams_qwen4.cpp",
            'extern "C" bool herd_imma_has_u4_dense(const void* ptr) noexcept __attribute__((weak));',
            'extern "C" bool herd_imma_has_u4_dense(const void* ptr) noexcept;',
            "R6:weak-decl",
        ),
        (
            "M16_nuke4_dlsym_before_weak",
            "seams_qwen4.cpp",
            '        if (&herd_imma_has_u4_dense != nullptr) return &herd_imma_has_u4_dense;\n'
            '        return reinterpret_cast<HasU4DenseFn>(dlsym(RTLD_DEFAULT, "herd_imma_has_u4_dense"));',
            '        if (auto* p = reinterpret_cast<HasU4DenseFn>(dlsym(RTLD_DEFAULT, "herd_imma_has_u4_dense"))) return p;\n'
            '        return (&herd_imma_has_u4_dense != nullptr) ? &herd_imma_has_u4_dense : nullptr;',
            "R7:weak-precedence",
        ),
        (
            "M17_nuke4_grouped_moe_include_leak",
            "seams_qwen4.cpp",
            '#include "qwen4.hpp"',
            '#include "qwen4.hpp"\n#include "../../grouped-moe/src/imma_u4_experts.hpp"',
            "R6:zero-coupling",
        ),
        (
            "M18_nuke4_weak_outside_musa_guard",
            "seams_qwen4.cpp",
            '#if defined(__MUSA_BUILD__)\n#include <dlfcn.h>\n'
            'extern "C" bool herd_imma_has_u4_dense(const void* ptr) noexcept __attribute__((weak));\n#endif',
            'extern "C" bool herd_imma_has_u4_dense(const void* ptr) noexcept __attribute__((weak));\n'
            '#if defined(__MUSA_BUILD__)\n#include <dlfcn.h>\n#endif',
            "R6:weak-decl",
        ),
    ]

    for mname, fname, old, new, expected_tag in mutations:
        mutated = dict(golden)
        mutated[fname] = _mutate_once(mutated[fname], old, new)
        errs = audit_all_contracts(mutated)
        assert errs, f"[R9:{mname}] ESCAPED MUTATION! Expected failure matching {expected_tag!r}"
        joined = " | ".join(errs)
        assert expected_tag in joined, (
            f"[R9:{mname}] Caught by unexpected check: expected {expected_tag!r}, got {joined!r}"
        )


# ---------------------------------------------------------------------------
# R10: Live-Repo Audit Entrypoint
# ---------------------------------------------------------------------------

def main() -> int:
    print("[R3] Running 32-case CCT IEEE-754 Contig64 SK4 vs SK2 bit-exact simulation + 5 counterexamples...")
    run_r3_simulation_and_counterexamples()
    print("  PASS: R3 (32/32 bit-exact cases + 5/5 counterexamples trapped)")

    print("[R8] Running real g++ triple-probe ELF weak-symbol linkage tests...")
    run_r8_real_gxx_weak_probes()
    print("  PASS: R8 (3/3 real g++ ELF probes: standalone fail-closed, static no-rdynamic weak=1/dlsym=0, dlopen fallback)")

    print("[R9] Running Golden snapshot (0 FP) + 18 adversarial negative mutations (0 FN)...")
    run_r9_golden_and_mutations()
    print("  PASS: R9 (Golden 0 FP + 18/18 negative mutations caught)")

    print("[R10] Auditing live repository sources (R1, R2, R4, R5, R6, R7)...")
    live_sources = {
        "imma_u4_experts.hip": IMMA_U4_HIP.read_text(encoding="utf-8"),
        "imma_repack.hip": IMMA_REPACK_HIP.read_text(encoding="utf-8"),
        "seams_qwen4.cpp": LQ_SEAMS_CPP.read_text(encoding="utf-8"),
    }
    failures = audit_all_contracts(live_sources)
    if failures:
        print(f"  RED: {len(failures)} live-repo contract failure(s):")
        for f in failures:
            print(f"    - {f}")
        return 1

    print("  PASS: R10 (ALL live-repo contracts GREEN: R1, R2, R4, R5, R6, R7)")
    print("ALL WAVE L4A + W1 48-REG + NUKE #4 WEAK-LINK TESTS PASSED!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
