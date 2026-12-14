#!/usr/bin/env python3
"""Wave M2 (O-20a + O-20b + O-10b) Adversarial TDD RED & CCT Test Suite.

Ordered requirement contract (N = 4 primary groups):
  R1 [O-20a: 64-CTA Balanced Router(32 SK8) + Shared_GU(32 U4 SK4) in imma_repack.hip & seams.cpp]:
     - `imma_u8_router_shgate_shgu_r1` MUST launch `((w_router.n_out + 7) >> 3) + 32u` (or
       `(w_router.n_out >> 3) + 32u`) CTAs = exact 64 CTAs (2.0 full waves on 32-MP S80 for
       `n_expert == 256, sh_n_ff == 512`), NOT 32 (`n_b16 + 16`) or 48 CTAs.
     - `imma_u8_router_shgate_shgu_inline_r1_kernel` MUST retain `__launch_bounds__(256, 4)`,
       live inside `#if defined(__MUSA_BUILD__)`, and contain ZERO non-`__shared__` local arrays.
     - Router half (`blk < n_b8`, `n_b8 = (n_expert + 7) >> 3` or `n_expert >> 3`):
         * Piggybacks `sh_gate` on `blk == 0` with `__syncthreads()` before inline quant.
         * Writes `xn_u32_out` / `xn_sc_out` / `xn_su_out` on `blk == 0`.
         * Runs SK8 (`8` rows/CTA, `k_sub = tid >> 5`, `lane32 = tid & 31`, `kt += 8`) with
           2-deep prefetch guarded by `kt + 8 < 32` (forbids 1-deep & OOB reads) and 8-way
           `sr[64]` reduction (`tid < 8`, `mr = blk * 8 + tid`).
     - Shared_GU half (`blk >= n_b8`):
         * `b16 = blk - n_b8` guarded by `if (b16 >= 32) return;` (`32` CTAs x `16` rows = `512`).
         * Uses SK4 (`k_sub = tid >> 6`, `lane64 = tid & 63`, 4 tiles/thread out of 16) with
           Contig64 16-row sub-tile addressing (`b64 = b16 >> 2`, `sub16 = b16 & 3`,
           `lane_off = sub16 * 64 + lane64`), NOT legacy SK2 (`b32 >> 1`, `* 128`).
         * 0-VGPR Gate/Up ping-pong 2-deep prefetch: `#pragma unroll 1`, pre-loop `g` load,
           in-loop `u` load, 8 `ag` `__dp4a` -> tail-guarded in-place `g` reload -> 8 `au` `__dp4a`,
           <= 2 `uint4` weight vars, NO 8x pinned `x0..x7` VGPRs (`x7` forbidden).
         * 4-way `k_sub` reduction + exact U4 bias cancellation + clamp + SwiGLU to `sh_h_out[b16*16+col]`.
     - Barrier & scratch hygiene: `kMoeSlotBarBytes` in `seams.cpp` MUST be >= `1024u` (O-05 16-slot
       cache-line barrier), `imma_u8_router_shgate_shgu_r1` call MUST pass `kMoeXnCacheBytes - kMoeSlotBarBytes`,
       and any touch of `moe_slot_bar` inside the kernel may ONLY write `0u` within 16 slots.

  R2 [O-20b: 32-CTA Full-Wave `imma_u8_router_shgate_inline_rN_kernel` (R in {2, 4})]:
     - `imma_u8_router_and_shgate` MUST launch `grid_x = (w_router.n_out + 7) >> 3` (or `>> 3`)
       for `rows in {2..8}` (32 CTAs = 1.0 full wave for `n_expert == 256`), NOT `(n_out >> 4) + 1` (17).
     - `imma_u8_router_shgate_inline_rN_kernel` MUST piggyback `sh_gate` on `blk == 0` WITHOUT an
       early `return;` (so `blk == 0` still quantizes `sx`, writes `xn_*_out`, and computes experts `0..7`),
       followed by `__syncthreads()` before `inline_quant_fp32_2048_rN_to_sx<R>`, with strict
       `ri < rows` bounds on every `sg_out[ri]` store and safe row clamping on `xn_f32` reads,
       and MUST NOT gate `blk == 0` on `blockIdx.y == 0` (so `rows in 5..8` populate `sg_out[4..]` & `xn_*[4..]`).
     - Router loop MUST run SK8 (`8` rows/CTA, `k_sub = tid >> 5`, `lane32 = tid & 31`, `kt += 8`)
       with 2-deep prefetch guarded by `kt + 8 < 32` (`#pragma unroll 1`), 8-way `sr[R * 64]`
       reduction (`tid < 8`, `mr = blk * 8 + tid`), strict `ri < rows` guards, and ZERO local arrays.

  R3 [O-10b: Cross-`c/g` 0-VGPR Weight Prefetch Across ALL THREE `u3_g256` `rN` Kernels]:
     - Applies to ALL THREE kernels in `features/grouped-moe/src/imma_u4_experts.hip`:
         1. `imma_u3_g256_dense_rN_prequant_kernel`
         2. `imma_u3_g256_dense_rN_argmax_kernel`
         3. `imma_u3_g256_dense_rN_argmax_range_kernel`
     - Streamed argmax variants load three uint4 per step and consume four packed triples.
     - The unrolled schedule must preload initial chunk (`step == 0`) weight `wa` from `wp[0]` BEFORE the
       weight compute loop, keep `#pragma unroll 1`, declare <= 3 `uint4` weight variables
       (strictly 0-extra-VGPR in-place reuse of `wa`/`wbv`/`wcv`, no `wa_nxt`/`wbv_nxt`), and
       have ZERO non-`__shared__` local arrays.
     - Inside the loop: MUST prefetch the next chunk across BOTH `c` AND `g` boundaries with a
       strict 4-chunk upper-bound guard (`step + 1 < 4` / `step < 3` / `nxt < 4` / `g * 2 + c + 1 < 4`,
       NEVER reading past `wp + 12 * 256`!), MUST extract `wa.w` BEFORE reloading `wa`, MUST finish
       consuming `wbv.z`/`wbv.w` BEFORE any in-place `wbv` reload, and MUST preserve exact `g=0`/`g=1`
       group bias/scale `fmaf` accumulation (including zeroing `a0..a3` between `g=0` and `g=1` if flattened).

  R4 [Table-Driven CCT Bit-Exact Simulation + Counterexamples + Meta-QA Self-Verification]:
     - Parameterized CCT tables over `GuardedBuffer` OOB-trapping memory models verifying 0-ULP
       bit-exactness for O-20a (16 cases), O-20b (18 cases incl. `rows in {2,3,4,5,7,8}`), and
       O-10b (16 cases incl. `R in {2,4}`, `rem in {1..R}`, `block_start`, truncated vocab tails),
       plus 8 behavioral counterexamples and 18 single-fault static mutations against Golden snapshots.

Usage:
  PYTHONDONTWRITEBYTECODE=1 python3 features/grouped-moe/tests/musa_wave_m2_o20_router64_and_o10b_test.py
"""

from __future__ import annotations

import functools
import math
import pathlib
import random
import re
import struct
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from typing import Callable, Sequence

ROOT = pathlib.Path(__file__).resolve().parents[3]
IMMA_REPACK_HIP = ROOT / "features" / "grouped-moe" / "src" / "imma_repack.hip"
IMMA_U4_HIP = ROOT / "features" / "grouped-moe" / "src" / "imma_u4_experts.hip"
SEAMS_CPP = ROOT / "features" / "grouped-moe" / "src" / "seams.cpp"

U3_RN_KERNELS = (
    "imma_u3_g256_dense_rN_prequant_kernel",
    "imma_u3_g256_dense_rN_argmax_kernel",
    "imma_u3_g256_dense_rN_argmax_range_kernel",
)


# ---------------------------------------------------------------------------
# 1. Generic C++/HIP lexical, preprocessor-guard & zero-LMEM utilities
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


def is_inside_musa_guard(src: str, pos: int) -> bool:
    clean = strip_comments(src[:pos])
    stack: list[tuple[bool, bool]] = []
    for line in clean.splitlines():
        s = line.strip()
        if not s.startswith("#"):
            continue
        if re.match(r"#\s*if(?:def|ndef)?\b", s):
            if re.match(r"#\s*ifdef\s+__MUSA_BUILD__\b", s):
                stack.append((True, True))
            elif re.match(r"#\s*ifndef\s+__MUSA_BUILD__\b", s):
                stack.append((True, False))
            elif re.search(r"defined\s*\(\s*__MUSA_BUILD__\s*\)", s) and not re.search(
                r"!\s*defined\s*\(\s*__MUSA_BUILD__\s*\)", s
            ):
                stack.append((True, True))
            else:
                stack.append((False, True))
        elif re.match(r"#\s*elif\b", s) and stack:
            is_pos = bool(
                re.search(r"defined\s*\(\s*__MUSA_BUILD__\s*\)", s)
                and not re.search(r"!\s*defined\s*\(\s*__MUSA_BUILD__\s*\)", s)
            )
            stack[-1] = (is_pos, is_pos)
        elif re.match(r"#\s*else\b", s) and stack:
            is_m, in_pos = stack[-1]
            stack[-1] = (is_m, not in_pos)
        elif re.match(r"#\s*endif\b", s) and stack:
            stack.pop()
    return any(is_m and in_pos for is_m, in_pos in stack)


def extract_brace_block(src: str, start_idx: int) -> tuple[str, int]:
    """Return `(block_text, end_idx_exclusive)` for the first balanced `{ ... }` at/after `start_idx`."""
    open_idx = src.find("{", start_idx)
    if open_idx < 0:
        raise ValueError(f"missing opening brace after offset {start_idx}")
    depth = 0
    i = open_idx
    n = len(src)
    in_str = in_chr = False
    while i < n:
        c = src[i]
        nxt = src[i + 1] if i + 1 < n else ""
        if in_str:
            if c == "\\" and i + 1 < n:
                i += 2
                continue
            if c == '"':
                in_str = False
        elif in_chr:
            if c == "\\" and i + 1 < n:
                i += 2
                continue
            if c == "'":
                in_chr = False
        elif c == "/" and nxt == "/":
            while i < n and src[i] != "\n":
                i += 1
            continue
        elif c == "/" and nxt == "*":
            i += 2
            while i + 1 < n and not (src[i] == "*" and src[i + 1] == "/"):
                i += 1
            i += 2
            continue
        else:
            if c == '"':
                in_str = True
            elif c == "'":
                in_chr = True
            elif c == "{":
                depth += 1
            elif c == "}":
                depth -= 1
                if depth == 0:
                    return src[open_idx : i + 1], i + 1
        i += 1
    raise ValueError(f"unbalanced brace starting at offset {open_idx}")


def extract_function(src: str, name: str, *, require_global: bool = False) -> tuple[str, str, int]:
    """Return `(header_before_brace, body_braces, def_pos)` for function `name`."""
    clean = strip_comments(src)
    pat = re.compile(rf"\b{re.escape(name)}\s*\(")
    for m in pat.finditer(clean):
        # Skip call sites; locate matching ')' followed by optional qualifiers and '{'
        pos = m.end() - 1
        depth = 0
        i = pos
        n = len(clean)
        while i < n:
            ch = clean[i]
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth == 0:
                    break
            i += 1
        if depth != 0:
            continue
        tail = clean[i + 1 : i + 64]
        if not re.match(r"\s*(?:noexcept\s*)?(?:const\s*)?\{", tail):
            continue
        hdr_start = max(0, m.start() - 260)
        header = clean[hdr_start : i + 1]
        if require_global and "__global__" not in header:
            continue
        body, _ = extract_brace_block(clean, i + 1)
        return header, body, m.start()
    raise ValueError(f"function definition '{name}' not found")


def _strip_shared_aggregate_blocks(code: str) -> str:
    """Replace `__shared__ [const|volatile]* (union|struct) [Name] { ... } [var];` with `;`."""
    out: list[str] = []
    pos = 0
    pat = re.compile(r"\b__shared__\s+(?:(?:const|volatile)\s+)*(?:union|struct)\b[^{;]*\{")
    while True:
        m = pat.search(code, pos)
        if not m:
            out.append(code[pos:])
            break
        out.append(code[pos : m.start()])
        depth = 0
        i = m.end() - 1
        while i < len(code):
            if code[i] == "{":
                depth += 1
            elif code[i] == "}":
                depth -= 1
                if depth == 0:
                    i += 1
                    break
            i += 1
        semi = code.find(";", i)
        pos = (semi + 1) if semi >= 0 else i
        out.append(";")
    return "".join(out)


def find_non_shared_local_arrays(body: str) -> list[str]:
    """Detect local stack array declarations (potential LMEM spill) excluding `__shared__`."""
    clean = _strip_shared_aggregate_blocks(strip_comments(body))
    found: list[str] = []
    decl_re = re.compile(
        r"(?:^|[;{}])\s*(?!return\b)"
        r"((?:const\s+|volatile\s+|static\s+|__shared__\s+)*"
        r"(?:unsigned\s+int|unsigned\s+short|unsigned\s+char|unsigned\s+long\s+long|"
        r"uint8_t|uint16_t|uint32_t|uint64_t|int8_t|int16_t|int32_t|int64_t|"
        r"float|double|__half|half|int|unsigned|uint2|uint4|float2|float4|char|bool)\s+"
        r"[A-Za-z_]\w*\s*\[[^\]]+\])",
        re.MULTILINE,
    )
    for m in decl_re.finditer(clean):
        decl = " ".join(m.group(1).split())
        if "__shared__" in decl or "static " in decl:
            continue
        found.append(decl)
    return found


def extract_if_block(text: str, cond_regex: str) -> tuple[str, int, int] | None:
    m = re.search(cond_regex, text)
    if not m:
        return None
    brace_pos = text.find("{", m.end())
    if brace_pos < 0:
        return None
    blk, end_pos = extract_brace_block(text, brace_pos)
    return blk, m.start(), end_pos


# ---------------------------------------------------------------------------
# 2. Static Contract Auditors (return list of failure diagnostic tags)
# ---------------------------------------------------------------------------

def audit_o20a_router64(repack_src: str, seams_src: str) -> list[str]:
    errs: list[str] = []

    # 2.1 Host launcher `imma_u8_router_shgate_shgu_r1`
    try:
        _, host_body, host_pos = extract_function(repack_src, "imma_u8_router_shgate_shgu_r1")
    except ValueError as e:
        return [f"O20A_HOST_MISSING: {e}"]

    if not is_inside_musa_guard(repack_src, host_pos):
        errs.append("O20A_HOST_MUSA_GUARD: imma_u8_router_shgate_shgu_r1 outside #if defined(__MUSA_BUILD__)")

    # Must NOT use legacy 32-CTA grid (`>> 4` + 16u) or unbalanced 48-CTA grid
    if re.search(r"n_out\s*>>\s*4", host_body):
        errs.append("O20A_HOST_LEGACY_NB16: host launcher still shifts n_out >> 4 (16 Router CTAs)")
    if re.search(r"\+\s*16u?\b", host_body) and not re.search(r"\+\s*32u?\b", host_body):
        errs.append("O20A_HOST_LEGACY_SHGU16: host launcher still adds 16 Shared_GU CTAs instead of 32")

    has_nb8_host = bool(
        re.search(r"\(\s*w_router\.n_out\s*\+\s*7\s*\)\s*>>\s*3|w_router\.n_out\s*>>\s*3|w_router\.n_out\s*/\s*8", host_body)
    )
    has_add32_host = bool(re.search(r"\+\s*32u?\b", host_body))
    if not (has_nb8_host and has_add32_host):
        errs.append(
            "O20A_HOST_GRID64: host launcher must compute n_b8=(n_out+7)>>3 (or >>3) + 32u = 64 CTAs"
        )

    # 2.2 Device kernel `imma_u8_router_shgate_shgu_inline_r1_kernel`
    try:
        khdr, kbody, kpos = extract_function(
            repack_src, "imma_u8_router_shgate_shgu_inline_r1_kernel", require_global=True
        )
    except ValueError as e:
        return errs + [f"O20A_KERNEL_MISSING: {e}"]

    if not is_inside_musa_guard(repack_src, kpos):
        errs.append("O20A_KERNEL_MUSA_GUARD: kernel outside #if defined(__MUSA_BUILD__)")
    if not re.search(r"__launch_bounds__\s*\(\s*256\s*,\s*4\s*\)", khdr):
        errs.append("O20A_LAUNCH_BOUNDS: kernel must keep __launch_bounds__(256, 4)")

    lmem = find_non_shared_local_arrays(kbody)
    if lmem:
        errs.append(f"O20A_ZERO_LMEM: non-shared local arrays found: {lmem}")

    # n_b8 partitioning (NOT n_b16)
    if re.search(r"\bn_b16\b|n_expert\s*>>\s*4", kbody):
        errs.append("O20A_KERNEL_LEGACY_NB16: kernel still uses n_b16 / (n_expert >> 4)")
    has_nb8_kern = bool(
        re.search(r"\(\s*n_expert\s*\+\s*7\s*\)\s*>>\s*3|n_expert\s*>>\s*3|n_expert\s*/\s*8", kbody)
    )
    if not has_nb8_kern:
        errs.append("O20A_KERNEL_NB8: kernel must partition Router vs Shared_GU at n_b8 = (n_expert + 7) >> 3")

    # sh_gate piggybacked on blk == 0 with __syncthreads() before inline quant
    shgate_blk = extract_if_block(kbody, r"if\s*\(\s*blk\s*==\s*0\s*\)")
    if not shgate_blk:
        errs.append("O20A_SHGATE_CTA0: sh_gate must piggyback on if (blk == 0)")
    else:
        sg_txt, _, sg_end = shgate_blk
        if "sg_out[0]" not in sg_txt:
            errs.append("O20A_SHGATE_WRITE: blk == 0 block must write sg_out[0]")
        if "__syncthreads()" not in sg_txt:
            errs.append("O20A_SHGATE_SYNC: blk == 0 sh_gate block must call __syncthreads() before quant")
        if re.search(r"\breturn\s*;", sg_txt):
            errs.append("O20A_SHGATE_EARLY_RETURN: blk == 0 sh_gate must NOT return early")
        q_pos = kbody.find("inline_quant_fp32_2048_to_sx")
        if q_pos < 0 or q_pos < sg_end:
            errs.append("O20A_QUANT_ORDER: inline_quant_fp32_2048_to_sx must run after blk==0 sh_gate")

    # Split kernel body into Router half and Shared_GU half
    router_blk = extract_if_block(kbody, r"if\s*\(\s*blk\s*<\s*\w+\s*\)")
    if not router_blk:
        errs.append("O20A_ROUTER_BRANCH: missing `if (blk < n_b8)` Router branch")
    else:
        r_txt, _, r_end = router_blk
        # Must write xn_u32_out/xn_sc_out/xn_su_out on blk == 0
        if not ("xn_u32_out" in r_txt and "xn_sc_out" in r_txt and "xn_su_out" in r_txt):
            errs.append("O20A_ROUTER_XN_OUT: Router blk==0 must populate xn_u32_out/xn_sc_out/xn_su_out")
        # SK8 geometry: k_sub = tid >> 5, lane32 = tid & 31, step 8, 2-deep prefetch with kt + 8 < 32
        if not re.search(r"tid\s*>>\s*5", r_txt) or not re.search(r"tid\s*&\s*31\b", r_txt):
            errs.append("O20A_ROUTER_SK8_GEOM: Router half must use SK8 (tid >> 5, tid & 31)")
        if not re.search(r"blk\s*>>\s*3", r_txt):
            errs.append("O20A_ROUTER_SK8_B64: Router half must map b64 = blk >> 3 for 8 rows/CTA")
        if not re.search(r"kt\s*\+=\s*8\b", r_txt):
            errs.append("O20A_ROUTER_SK8_LOOP: Router loop must stride kt += 8 (4 steps/thread)")
        if not re.search(r"kt\s*\+\s*8\s*<\s*32|kt\s*<\s*24\b", r_txt):
            errs.append("O20A_ROUTER_2DEEP_GUARD: Router 2-deep prefetch must guard (kt + 8 < 32)")
        # Verify 2-deep preload before Router loop
        r_loop_m = re.search(r"for\s*\(\s*int\s+kt\s*=", r_txt)
        if not r_loop_m or "wp[" not in r_txt[: r_loop_m.start()]:
            errs.append("O20A_ROUTER_2DEEP_PRELOAD: Router must preload initial uint4 from wp[...] before K-loop")
        if not re.search(r"#\s*pragma\s+unroll\s+1", r_txt[: r_loop_m.start() if r_loop_m else len(r_txt)]):
            errs.append("O20A_ROUTER_UNROLL1: Router K-loop must have #pragma unroll 1")
        # 8-way sr[64] reduction for 8 rows (tid < 8, mr = blk * 8 + tid, 8 summands)
        if not re.search(r"tid\s*<\s*8\b", r_txt) or not re.search(r"blk\s*\*\s*8\s*\+\s*tid", r_txt):
            errs.append("O20A_ROUTER_SK8_REDUCE: Router epilogue must reduce tid < 8 into mr = blk * 8 + tid")
        if not re.search(r"sr\s*\[\s*56\s*\+\s*tid\s*\]|sr\s*\[\s*tid\s*\+\s*56\s*\]", r_txt):
            errs.append("O20A_ROUTER_SK8_8WAY: Router reduction must sum all 8 k_sub partials (0..56 step 8)")
        # Must not corrupt moe_slot_bar (if written at all, only 0u and bounded to <=16 slots)
        for m_bar in re.finditer(r"moe_slot_bar\s*\[([^\]]+)\]\s*=\s*([^;]+);", kbody):
            rhs = m_bar.group(2).strip()
            if rhs not in ("0", "0u", "0U"):
                errs.append(f"O20A_BARRIER_NONZERO: moe_slot_bar written with non-zero '{rhs}'")
        # Check Shared_GU section (after Router branch)
        sh_txt = kbody[r_end:]
        # Must guard 32 CTAs (b16 >= 32), NOT 16 CTAs
        if re.search(r"\bb32\b.*>=\s*16|b32\s*\*\s*32", sh_txt):
            errs.append("O20A_SHGU_LEGACY_16CTA: Shared_GU still uses legacy 16-CTA (b32 * 32) geometry")
        if not re.search(r">=\s*32\b", sh_txt):
            errs.append("O20A_SHGU_32CTA_GUARD: Shared_GU must guard CTA index >= 32 (32 CTAs x 16 rows = 512)")
        # SK4 geometry: tid >> 6, tid & 63, b64 = b16 >> 2, sub16 = b16 & 3, * 64
        if not (re.search(r"tid\s*>>\s*6u?\b", sh_txt) and re.search(r"tid\s*&\s*63u?\b", sh_txt)):
            errs.append("O20A_SHGU_SK4_GEOM: Shared_GU must use SK4 (k_sub = tid >> 6, lane64 = tid & 63)")
        if not re.search(r">>\s*2u?\b", sh_txt) or not re.search(r"\*\s*64u?\b", sh_txt):
            errs.append("O20A_SHGU_CONTIG64_SUB16: Shared_GU must address 16-row sub-tile (b16>>2, (b16&3)*64 + lane64)")
        if re.search(r"\(\s*\w+\s*&\s*1\s*\)\s*\*\s*128\b", sh_txt):
            errs.append("O20A_SHGU_WRONG_SUBTILE: Shared_GU still uses 32-row SK2 offset ((b32 & 1) * 128)")
        # Ping-pong 2-deep K-loop in Shared_GU (supports both kt-indexed wg_u4/wu_u4 and Wave M4-F2 pre-offset wgp/wup)
        sh_loop_m = re.search(r"for\s*\(\s*int\s+(?:kt|k)\s*=", sh_txt)
        if not sh_loop_m:
            errs.append("O20A_SHGU_NO_KLOOP: Shared_GU missing K-loop `for (int kt|k = ...)`")
        else:
            pre_sh = sh_txt[: sh_loop_m.start()]
            sh_loop_blk, sh_loop_end = extract_brace_block(sh_txt, sh_loop_m.end())
            epi_sh = sh_txt[sh_loop_end:]
            if not re.search(r"#\s*pragma\s+unroll\s+1", pre_sh[-160:]):
                errs.append("O20A_SHGU_UNROLL1: Shared_GU K-loop must keep #pragma unroll 1")
            # Pre-loop Gate preload, NOT Up preload
            if not re.search(r"\buint4\s+(\w+)\s*=\s*(?:wg_u4|wgp)\s*\[", pre_sh):
                errs.append("O20A_SHGU_PINGPONG_PRELOAD: Shared_GU must preload initial `uint4 g = wg_u4|wgp[...]` before K-loop")
            if re.search(r"\buint4\s+\w+\s*=\s*(?:wu_u4|wup)\s*\[", pre_sh):
                errs.append("O20A_SHGU_OVER_PRELOAD: Shared_GU must NOT preload both wg and wu before K-loop")
            # Zero 8x pinned x0..x7 VGPRs!
            if re.search(r"\bx7\b", sh_loop_blk) or len(re.findall(r"\b(?:const\s+)?uint32_t\s+x[0-7]\b", sh_loop_blk)) > 4:
                errs.append("O20A_SHGU_PINNED_X8: Shared_GU K-loop must NOT pin 8x x0..x7 VGPRs (use direct xp[0..28])")
            # <= 2 uint4 weight vars across pre-loop + K-loop
            u4_decls = re.findall(r"\b(?:const\s+)?uint4\s+([A-Za-z_]\w*)\s*=", pre_sh + "\n" + sh_loop_blk)
            if len(set(u4_decls)) > 2:
                errs.append(f"O20A_SHGU_TOO_MANY_UINT4: peak uint4 weight vars > 2: {u4_decls}")
            # Ordering inside K-loop: u = wu_u4|wup[...] -> 8 ag dp4a -> guarded g = wg_u4|wgp[...] -> 8 au dp4a
            m_u_ld = re.search(r"(?:wu_u4|wup)\s*\[", sh_loop_blk)
            m_g_rld = re.search(
                r"if\s*\([^)]*(?:(?:kt|k)\s*\+\s*1\s*<\s*\w+|(?:kt|k)\s*<\s*(?:\w+\s*-\s*1|3)|kt\s*\+\s*4\s*<\s*16|kt\s*<\s*12)[^)]*\)\s*"
                r"(?:\{[^}]*[A-Za-z_]\w*\s*=\s*(?:wg_u4|wgp)\s*\[[^}]*\}|[A-Za-z_]\w*\s*=\s*(?:wg_u4|wgp)\s*\[)",
                sh_loop_blk,
            )
            ag_hits = [m.start() for m in re.finditer(r"\bag\s*=\s*__dp4a\s*\(", sh_loop_blk)]
            au_hits = [m.start() for m in re.finditer(r"\bau\s*=\s*__dp4a\s*\(", sh_loop_blk)]
            if not m_u_ld:
                errs.append("O20A_SHGU_MISSING_U_LOAD: Shared_GU K-loop missing current wu_u4|wup[...] load")
            if len(ag_hits) != 8 or len(au_hits) != 8:
                errs.append(f"O20A_SHGU_DP4A_COUNT: expected 8 ag + 8 au __dp4a, got {len(ag_hits)} + {len(au_hits)}")
            if not m_g_rld:
                errs.append("O20A_SHGU_MISSING_GUARDED_G_RELOAD: Shared_GU K-loop missing tail-guarded in-place `g = wg_u4|wgp[...]` reload")
            elif ag_hits and au_hits:
                if not (m_g_rld.start() > max(ag_hits) and m_g_rld.start() < min(au_hits)):
                    errs.append("O20A_SHGU_PINGPONG_ORDER: guarded `g = wg_u4|wgp[...]` reload must sit strictly after all 8 ag and before all 8 au __dp4a")
            # Forbid unguarded current-step wg load inside K-loop
            all_wg_loads = list(re.finditer(r"(?:wg_u4|wgp)\s*\[", sh_loop_blk))
            if len(all_wg_loads) != 1:
                errs.append(f"O20A_SHGU_WG_LOAD_COUNT: expected exactly 1 (guarded next-iter) wg_u4|wgp load inside K-loop, got {len(all_wg_loads)}")
            # 4-way SK4 reduction into 16 rows (`b16 * 16 + ...`, NOT `* 32`)
            if re.search(r"\*\s*32\s*\+", epi_sh):
                errs.append("O20A_SHGU_ROW_STRIDE32: Shared_GU epilogue still computes row with `* 32 +` instead of `* 16 +`")
            if not re.search(r"\*\s*16\s*\+", epi_sh):
                errs.append("O20A_SHGU_ROW_STRIDE16: Shared_GU epilogue must compute row = b16 * 16 + col")
            # Verify 4-way partial sum (must touch 4 k_sub slices, e.g. +16, +32, +48)
            has_4way_g = bool(
                re.search(r"sp_g\s*\[[^\]]*16[^\]]*\]", epi_sh)
                and re.search(r"sp_g\s*\[[^\]]*32[^\]]*\]", epi_sh)
                and re.search(r"sp_g\s*\[[^\]]*48[^\]]*\]", epi_sh)
            ) or bool(
                re.search(r"sp_g\s*\[[^\]]*\+\s*16[^\]]*\]", epi_sh)
                and re.search(r"sp_g\s*\[[^\]]*\+\s*32[^\]]*\]", epi_sh)
            )
            if not has_4way_g:
                errs.append("O20A_SHGU_SK4_REDUCE: Shared_GU epilogue must combine all 4 k_sub partials (0/16/32/48)")
            if "sh_h_out[" not in epi_sh or "sh_clamp" not in epi_sh:
                errs.append("O20A_SHGU_EPILOGUE: Shared_GU epilogue missing sh_clamp or sh_h_out store")

    # 2.3 seams.cpp barrier reservation consistency
    clean_seams = strip_comments(seams_src)
    m_bar_sz = re.search(r"kMoeSlotBarBytes\s*=\s*(\d+)u?\b", clean_seams)
    if not m_bar_sz or int(m_bar_sz.group(1)) < 1024:
        got = m_bar_sz.group(1) if m_bar_sz else "missing"
        errs.append(f"O20A_SEAMS_SLOT_BAR_BYTES: kMoeSlotBarBytes must be >= 1024 (16 cache-line slots for O-05), got {got}")
    m_call = re.search(r"imma_u8_router_shgate_shgu_r1\s*\(([^;]+)\)", clean_seams)
    if not m_call:
        errs.append("O20A_SEAMS_CALL_MISSING: seams.cpp missing call to imma_u8_router_shgate_shgu_r1")
    elif "kMoeXnCacheBytes - kMoeSlotBarBytes" not in re.sub(r"\s+", " ", m_call.group(1)):
        errs.append("O20A_SEAMS_SCRATCH_SUB: seams.cpp call must pass `kMoeXnCacheBytes - kMoeSlotBarBytes` so xn_slot never aliases moe_slot_bar")

    return errs


def audit_o20b_router32_rN(repack_src: str) -> list[str]:
    errs: list[str] = []

    # 2.1 Host launcher `imma_u8_router_and_shgate`
    try:
        _, host_body, host_pos = extract_function(repack_src, "imma_u8_router_and_shgate")
    except ValueError as e:
        return [f"O20B_HOST_MISSING: {e}"]

    if not is_inside_musa_guard(repack_src, host_pos):
        errs.append("O20B_HOST_MUSA_GUARD: imma_u8_router_and_shgate outside #if defined(__MUSA_BUILD__)")

    # Must NOT launch 17 CTAs `(n_out >> 4) + 1` for rN
    if re.search(r"\(\s*w_router\.n_out\s*>>\s*4\s*\)\s*\+\s*1", host_body):
        errs.append("O20B_HOST_LEGACY_GRID17: imma_u8_router_and_shgate still computes legacy 17-CTA `(n_out >> 4) + 1`")

    # Verify rN launch sites (`imma_u8_router_shgate_inline_rN_kernel`) use 32-CTA `(n_out + 7) >> 3`
    has_grid32 = bool(
        re.search(r"\(\s*w_router\.n_out\s*\+\s*7\s*\)\s*>>\s*3|w_router\.n_out\s*>>\s*3", host_body)
    )
    if not has_grid32:
        errs.append("O20B_HOST_GRID32: imma_u8_router_and_shgate must use `(w_router.n_out + 7) >> 3` (32 CTAs)")
    if not re.search(r"imma_u8_router_shgate_inline_rN_kernel<true,\s*2>", host_body) or not re.search(
        r"imma_u8_router_shgate_inline_rN_kernel<true,\s*4>", host_body
    ):
        errs.append("O20B_HOST_RN_LAUNCHES: imma_u8_router_and_shgate must launch R=2 and R=4 rN kernels")

    # 2.2 Device kernel `imma_u8_router_shgate_inline_rN_kernel`
    try:
        khdr, kbody, kpos = extract_function(
            repack_src, "imma_u8_router_shgate_inline_rN_kernel", require_global=True
        )
    except ValueError as e:
        return errs + [f"O20B_KERNEL_MISSING: {e}"]

    if not is_inside_musa_guard(repack_src, kpos):
        errs.append("O20B_KERNEL_MUSA_GUARD: rN kernel outside #if defined(__MUSA_BUILD__)")
    if not re.search(r"__launch_bounds__\s*\(\s*256\s*,\s*4\s*\)", khdr):
        errs.append("O20B_LAUNCH_BOUNDS: rN kernel must keep __launch_bounds__(256, 4)")

    lmem = find_non_shared_local_arrays(kbody)
    if lmem:
        errs.append(f"O20B_ZERO_LMEM: non-shared local arrays found in rN kernel: {lmem}")

    # Must NOT have legacy `blk == n_b16` branch
    if re.search(r"\bn_b16\b|n_expert\s*>>\s*4", kbody):
        errs.append("O20B_KERNEL_LEGACY_NB16: rN kernel still contains legacy n_b16 / (n_expert >> 4)")

    # Piggyback sh_gate on blk == 0 (NEVER gated by blockIdx.y == 0, NEVER returning early!)
    shgate_blk = extract_if_block(kbody, r"if\s*\(\s*blk\s*==\s*0\s*\)")
    if not shgate_blk:
        errs.append("O20B_SHGATE_CTA0: rN kernel must piggyback sh_gate on `if (blk == 0)`")
    else:
        sg_txt, sg_start, sg_end = shgate_blk
        # Ensure `blk == 0` is not accidentally gated by `blockIdx.y == 0`
        if "blockIdx.y" in kbody[max(0, sg_start - 40) : sg_start + 30]:
            errs.append("O20B_SHGATE_BLKY_BUG: sh_gate on blk==0 must NOT be gated by blockIdx.y==0 (breaks rows 5..8)")
        if re.search(r"\breturn\s*;", sg_txt):
            errs.append("O20B_SHGATE_EARLY_RETURN: blk==0 sh_gate MUST NOT return early (would drop experts 0..7 & xn_out!)")
        if "sg_out[" not in sg_txt:
            errs.append("O20B_SHGATE_NO_STORE: blk==0 sh_gate block must write sg_out[0..rem-1]")
        # Must guard sg_out[1], sg_out[2], sg_out[3] against `rows` (`rem`)
        for ri in (1, 2, 3):
            if not re.search(rf"{ri}\s*<\s*rows.*sg_out\s*\[\s*{ri}\s*\]", sg_txt, re.DOTALL):
                errs.append(f"O20B_SHGATE_OOB_GUARD_R{ri}: sg_out[{ri}] write must be guarded by `{ri} < rows`")
        # Must call __syncthreads() at end of blk==0 sh_gate before inline quant
        last_sg_store = max(m.end() for m in re.finditer(r"sg_out\s*\[", sg_txt)) if "sg_out[" in sg_txt else 0
        if "__syncthreads()" not in sg_txt[last_sg_store:]:
            errs.append("O20B_SHGATE_TRAILING_SYNC: blk==0 sh_gate must end with __syncthreads() after sg_out writes")
        q_pos = max(
            kbody.find("inline_quant_fp32_2048_rN_to_sx"),
            kbody.find("inline_quant_fp32_2048_r4_qtr0"),
        )
        if q_pos < 0 or q_pos < sg_end:
            errs.append("O20B_QUANT_ORDER: inline_quant_fp32_2048_rN_to_sx/r4_qtr0 must run after blk==0 sh_gate")

        # Router compute section after inline quant
        post_q = kbody[q_pos:]
        if not (re.search(r"tid\s*>>\s*5", post_q) and re.search(r"tid\s*&\s*31\b", post_q)):
            errs.append("O20B_ROUTER_SK8_GEOM: rN router must use SK8 (k_sub = tid >> 5, lane32 = tid & 31)")
        if not re.search(r"blk\s*>>\s*3", post_q):
            errs.append("O20B_ROUTER_SK8_B64: rN router must map b64 = blk >> 3 for 8 rows/CTA")
        if re.search(r"blk\s*>>\s*2", post_q) or re.search(r"blk\s*\*\s*16\s*\+\s*tid", post_q):
            errs.append("O20B_ROUTER_LEGACY_SK4: rN router still contains legacy SK4 (blk >> 2 or blk * 16 + tid)")
        r_loop_m = re.search(r"for\s*\(\s*int\s+kt\s*=", post_q)
        if not r_loop_m:
            errs.append("O20B_ROUTER_NO_KLOOP: rN router missing K-loop")
        else:
            pre_loop = post_q[: r_loop_m.start()]
            loop_blk, loop_end = extract_brace_block(post_q, r_loop_m.end())
            epi = post_q[loop_end:]
            if not re.search(r"kt\s*\+=\s*8\b", post_q[r_loop_m.start() : r_loop_m.start() + 64]):
                errs.append("O20B_ROUTER_STEP8: rN router K-loop must stride `kt += 8`")
            if not re.search(r"#\s*pragma\s+unroll\s+1", pre_loop[-120:]):
                errs.append("O20B_ROUTER_UNROLL1: rN router K-loop must keep #pragma unroll 1")
            if "wp[" not in pre_loop:
                errs.append("O20B_ROUTER_2DEEP_PRELOAD: rN router must preload `uint4 wv = wp[...]` before K-loop")
            if not re.search(r"kt\s*\+\s*8\s*<\s*32|kt\s*<\s*24\b", loop_blk):
                errs.append("O20B_ROUTER_2DEEP_GUARD: rN router 2-deep prefetch must guard `(kt + 8 < 32)`")
            if not re.search(r"tid\s*<\s*8\b", epi) or not re.search(r"blk\s*\*\s*8\s*\+\s*tid", epi):
                errs.append("O20B_ROUTER_EPI_8ROW: rN router epilogue must reduce `tid < 8` into `mr = blk * 8 + tid`")
            # Must sum all 8 k_sub entries per row (indices up to +56, +120, +184, +248)
            for off_hi, label in ((56, "row0"), (120, "row1"), (184, "row2"), (248, "row3")):
                if not re.search(rf"\b{off_hi}\s*\+\s*tid\b|\btid\s*\+\s*{off_hi}\b", epi):
                    errs.append(f"O20B_ROUTER_8WAY_{label.upper()}: rN epilogue missing 8-way sr[{off_hi} + tid] sum")

    return errs


# Record actual weight reads and the (packed triple, activation offset) handed to
# the dot. N3 checks the full CTA, including metadata, swaps and the epilogue.
_STREAM_TRACE = r'''
#include <cstddef>
#include <cstdint>
#include <cstdio>
struct uint4 { uint32_t x, y, z, w; };
static uint4 weights[12 * 256];
static int lane, reads, dots, active_rows;
static uint4 load(const uint4* p, size_t index) {
    const auto at = p - weights + index;
    if (reads >= 12 || at != size_t(lane + 256 * reads)) throw "weight address or count";
    ++reads;
    return weights[at];
}
template<int Rows, int Stride>
static void u3_dp12_u4_rN(uint32_t a, uint32_t b, uint32_t c, const uint32_t* sx,
                          int offset, int rem, uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3) {
    static_assert(Stride == (Rows == 2 ? 260 : 132));
    const int step = dots / 4;
    const int in_step = dots % 4;
    const int first = dots * 3;
    if (a != first || b != first + 1 || c != first + 2) throw "packed words";
    if (reads != 3 * step + (in_step == 0 ? 2 : 3)) throw "prefetch distance";
    int want = (lane % 4) * (Stride / 4) + (Rows == 2 ? (step % 2) * 32 : 0) + in_step * 8;
    if (rem != active_rows || offset != want) throw "activation address or tail";
    ++dots;
}
@HELPER@
template<int R> static void trace(int tid, int rem) {
    const int k4 = tid & 3;
    constexpr int kRowStride = R == 2 ? 260 : 132;
    struct { uint32_t sx[R * kRowStride]; } u{};
    uint32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0;
    const uint4* wp = weights + tid;
    for (int step = 0; step < 4; ++step) {
        @ISSUE@
    }
}
int main() {
    for (lane = 0; lane < 256; ++lane) {
        for (uint32_t i = 0; i < 12; ++i)
            weights[lane + i * 256] = {4*i, 4*i+1, 4*i+2, 4*i+3};
        for (active_rows = 1; active_rows <= 4; ++active_rows) {
            for (int rows = 2; rows <= 4; rows += 2) {
                if (active_rows > rows) continue;
                reads = dots = 0;
                try {
                    if (rows == 2) trace<2>(lane, active_rows);
                    else trace<4>(lane, active_rows);
                    if (reads != 12 || dots != 16) throw "short read or missing dot";
                } catch (const char* reason) {
                    std::fprintf(stderr, "%s lane=%d rows=%d rem=%d", reason, lane, rows, active_rows);
                    return 1;
                }
            }
        }
    }
}
'''


@functools.lru_cache(maxsize=4)
def _trace_stream_step(issue: str, helper: str) -> str:
    # The host compiler does not implement mp_21 empty register constraints.
    helper = re.sub(r'asm\s+volatile\(\s*""[^;]*;', '', helper)
    helper = re.sub(r'\bwp\s*\[([^]]+)\]', r'load(wp, \1)', helper)
    source = _STREAM_TRACE.replace('@HELPER@', helper).replace('@ISSUE@', issue)
    with tempfile.TemporaryDirectory() as work:
        exe = pathlib.Path(work) / 'trace'
        build = subprocess.run(['c++', '-std=c++17', '-x', 'c++', '-', '-o', str(exe)],
                               input=source, capture_output=True, text=True, timeout=20)
        if build.returncode:
            return build.stderr
        test = subprocess.run([exe], capture_output=True, text=True, timeout=5)
        return '' if not test.returncode else test.stderr or f'trace exited {test.returncode}'


def audit_stream_step(src: str, kname: str) -> list[str]:
    """Check the four-step argmax path without inferring work from call-site count."""
    tag = f'O10B_{kname}_STREAM'
    if kname not in U3_RN_KERNELS[1:]:
        return [f'{tag}: prequant must retain cross-step prefetch']
    try:
        _, body, _ = extract_function(src, kname, require_global=True)
        header, helper, _ = extract_function(src, 'u3_stream128_u4_rN')
    except ValueError as exc:
        return [f'{tag}: {exc}']
    loop = re.search(r'for\s*\(\s*int\s+step\s*=\s*0\s*;\s*step\s*<\s*4\s*;\s*\+\+step\s*\)', body)
    if not loop:
        return [f'{tag}: expected four steps']
    block, _ = extract_brace_block(body, loop.end())
    issue, sep, _ = block[1:].partition('if (c == 1)')
    if not sep or re.search(r'\b(return|continue|break)\b', block + helper):
        return [f'{tag}: missing group boundary or early exit']
    if re.search(r'\bwp\s*\[|\bu3_dp12_u4_rN\s*<', body):
        return [f'{tag}: direct reads in addition to the streamed projection']
    if find_non_shared_local_arrays(helper) or re.search(r'\batomic\w+\s*\(', helper):
        return [f'{tag}: local array or atomic operation in stream']
    decl = header[header.rfind('template'):].replace('__device__', '').replace('__forceinline__', '')
    result = _trace_stream_step(issue, decl + helper)
    return [f'{tag}: {result}'] if result else []


def _audit_single_u3_rN_kernel(u4_src: str, kname: str) -> list[str]:
    errs: list[str] = []
    try:
        khdr, kbody, kpos = extract_function(u4_src, kname, require_global=True)
    except ValueError as e:
        return [f"O10B_{kname}_MISSING: {e}"]

    if not is_inside_musa_guard(u4_src, kpos):
        errs.append(f"O10B_{kname}_MUSA_GUARD: kernel outside #if defined(__MUSA_BUILD__)")

    lmem = find_non_shared_local_arrays(kbody)
    if lmem:
        errs.append(f"O10B_{kname}_ZERO_LMEM: non-shared local arrays found: {lmem}")

    # Locate the weight-dot section starting from `const uint4* wp =` down to the first `__shfl_xor_sync` on `acc0`
    m_wp = re.search(r"const\s+uint4\s*\*\s*wp\s*=", kbody)
    m_shfl = re.search(r"acc0\s*\+=\s*__shfl_xor_sync", kbody)
    if not m_wp or not m_shfl or m_shfl.start() <= m_wp.start():
        return errs + [f"O10B_{kname}_ANCHOR: cannot locate wp..shfl section"]

    sec = kbody[m_wp.start() : m_shfl.start()]

    # Find the main weight compute loop (`for (int step` or `for (int g`)
    m_loop = re.search(r"for\s*\(\s*int\s+(step|g|s|chunk)\s*=", sec)
    if not m_loop:
        return errs + [f"O10B_{kname}_NO_LOOP: missing main weight loop"]

    pre_sec = sec[: m_loop.start()]
    loop_var = m_loop.group(1)
    loop_hdr = sec[m_loop.start() : sec.find("{", m_loop.end())]
    loop_blk, _ = extract_brace_block(sec, m_loop.end())

    # 1. Must keep `#pragma unroll 1` directly above the loop
    if not re.search(r"#\s*pragma\s+unroll\s+1", pre_sec[-160:]):
        errs.append(f"O10B_{kname}_UNROLL1: missing `#pragma unroll 1` above weight loop")

    if 'u3_stream128_u4_rN' in loop_blk:
        errs.extend(audit_stream_step(u4_src, kname))
    else:
        errs.extend(_audit_unrolled_prefetch(kname, pre_sec, loop_blk))

    return errs + _audit_group_accumulation(kname, loop_hdr, loop_blk)


def _audit_unrolled_prefetch(kname: str, pre_sec: str, loop_blk: str) -> list[str]:
    errs: list[str] = []
    # 2. Must preload initial chunk weight `wa` from `wp[0]` BEFORE the loop (forbids legacy 1-deep!)
    m_pre_wa = re.search(r"\buint4\s+(\w+)\s*=\s*wp\s*\[\s*0u?\s*\]", pre_sec)
    if not m_pre_wa:
        errs.append(f"O10B_{kname}_PRELOAD_WA: must preload initial `uint4 wa = wp[0]` before weight loop")
        wa_name = "wa"
    else:
        wa_name = m_pre_wa.group(1)

    # 3. 0-extra-VGPR cap: total distinct uint4 weight variables across pre_sec + loop_blk <= 3 (wa, wbv, wcv)
    u4_vars = set(re.findall(r"\b(?:const\s+)?uint4\s+([A-Za-z_]\w*)\b", pre_sec + "\n" + loop_blk))
    if len(u4_vars) > 3:
        errs.append(f"O10B_{kname}_VGPR_CAP: >3 uint4 weight vars ({sorted(u4_vars)}); must reuse wa/wbv/wcv in place")

    # 4. All 4 u3_dp12_u4_rN calls must exist with exact xoff+{0,8,16,24}
    dp_calls = list(re.finditer(r"u3_dp12_u4_rN\s*<[^>]+>\s*\(([^;]+)\)\s*;", loop_blk))
    if len(dp_calls) != 4:
        errs.append(f"O10B_{kname}_DP12_COUNT: expected 4 u3_dp12_u4_rN calls, got {len(dp_calls)}")
    else:
        for idx, expected_off in enumerate((0, 8, 16, 24)):
            if not re.search(rf"xoff\s*\+\s*{expected_off}\b", dp_calls[idx].group(1)):
                errs.append(f"O10B_{kname}_DP12_OFF_{idx}: call #{idx} missing xoff + {expected_off}")

        # 5. Cross-c/g prefetch with strict 4-chunk upper-bound guard (< 4 or < 3, NEVER < 2 / c == 0 only!)
        guard_pat = re.compile(
            r"if\s*\(\s*([^)]+)\)\s*(?:\{([^}]*)\}|([^;]+;))",
            re.DOTALL,
        )
        valid_cross_prefetch = False
        wa_reload_pos = -1
        wbv_reload_pos = -1
        wbv_decl_m = re.search(r"\buint4\s+(\w+)\s*=\s*(?:wp|wc)\s*\[\s*256u?\s*\]", pre_sec + "\n" + loop_blk)
        wbv_name = wbv_decl_m.group(1) if wbv_decl_m else "wbv"

        for gm in guard_pat.finditer(loop_blk):
            cond = re.sub(r"\s+", " ", gm.group(1)).strip()
            body = gm.group(2) if gm.group(2) is not None else gm.group(3)
            # Check whether this guarded block reloads `wa_name` or `wbv_name` from wp/wc
            reloads_wa = bool(re.search(rf"\b{re.escape(wa_name)}\s*=\s*(?:wp|wc|wn)\s*\[", body))
            reloads_wbv = bool(re.search(rf"\b{re.escape(wbv_name)}\s*=\s*(?:wp|wc|wn)\s*\[", body))
            if not (reloads_wa or reloads_wbv):
                continue
            # Guard condition MUST bound all 4 chunks (cross BOTH c and g): e.g. `step + 1 < 4`, `step < 3`, `nxt < 4`, `g * 2 + c + 1 < 4`
            cross_4_guard = bool(
                re.search(r"\+\s*1\s*<\s*4\b|<\s*3\b|\bnxt\w*\s*<\s*4\b|\bnext\w*\s*<\s*4\b", cond)
            )
            if not cross_4_guard:
                errs.append(
                    f"O10B_{kname}_GUARD_NOT_CROSS_CG: prefetch guard `if ({cond})` does not cover full 4-chunk cross-c/g boundary (<4 / <3)"
                )
            else:
                valid_cross_prefetch = True
                if reloads_wa:
                    wa_reload_pos = gm.start()
                if reloads_wbv:
                    wbv_reload_pos = gm.start()

        if not valid_cross_prefetch or wa_reload_pos < 0:
            errs.append(
                f"O10B_{kname}_MISSING_PREFETCH: missing tail-guarded cross-c/g in-place `{wa_name}` prefetch (`step + 1 < 4` / `step < 3`)"
            )
        else:
            # Must NOT clobber `wa` before reading `wa.w` (saved to c0 or passed to dp_calls[1])!
            wa_w_uses = [m.start() for m in re.finditer(rf"\b{re.escape(wa_name)}\.w\b", loop_blk)]
            if not wa_w_uses:
                errs.append(f"O10B_{kname}_WA_W_MISSING: cannot find `{wa_name}.w` consumption before reload")
            elif wa_reload_pos < max(wa_w_uses):
                errs.append(f"O10B_{kname}_WA_CLOBBER: `{wa_name}` reloaded BEFORE `{wa_name}.w` was consumed!")
            # Must NOT clobber `wa` before dp_calls[0] consumes wa.x/y/z
            if wa_reload_pos < dp_calls[0].end():
                errs.append(f"O10B_{kname}_WA_EARLY_CLOBBER: `{wa_name}` reloaded before dp_calls[0] finished!")
            # If `wbv` is reloaded in-place, ALL reads of `wbv.{x,y,z,w}` (direct or copied to b2/b3) MUST occur BEFORE reload!
            if wbv_reload_pos >= 0:
                wbv_uses = [m.start() for m in re.finditer(rf"\b{re.escape(wbv_name)}\.[xyzw]\b", loop_blk)]
                has_zw = bool(re.search(rf"\b{re.escape(wbv_name)}\.z\b", loop_blk)) and bool(
                    re.search(rf"\b{re.escape(wbv_name)}\.w\b", loop_blk)
                )
                if not has_zw:
                    errs.append(f"O10B_{kname}_WBV_ZW_MISSING: cannot find `{wbv_name}.z/.w` consumption before reload")
                elif wbv_reload_pos < max(wbv_uses):
                    errs.append(f"O10B_{kname}_WBV_CLOBBER: `{wbv_name}` reloaded BEFORE `{wbv_name}.z/.w` was consumed!")
                if wbv_reload_pos < dp_calls[1].end():
                    errs.append(f"O10B_{kname}_WBV_EARLY_CLOBBER: `{wbv_name}` reloaded before dp_calls[1] finished!")

        # Forbid unguarded next-chunk read (`(step + 1) * 3` or `+ 3) * 256` outside an `if` guard)
        for m_next_rd in re.finditer(r"(?:wp|wc)\s*\[\s*[^\]]*(?:\+\s*1\s*\)\s*\*\s*3|\+\s*3\s*\)\s*\*\s*256|768u?)", loop_blk):
            # Confirm it sits inside a guarded `if (...)`
            inside_guard = False
            for gm in guard_pat.finditer(loop_blk):
                if gm.start() <= m_next_rd.start() <= gm.end():
                    inside_guard = True
                    break
            if not inside_guard:
                errs.append(f"O10B_{kname}_UNGUARDED_OOB: unguarded next-chunk read risks reading wp + 12*256 OOB!")

    return errs


def _audit_group_accumulation(kname: str, loop_hdr: str, loop_blk: str) -> list[str]:
    errs: list[str] = []
    # 6. If flattened 4-step single loop, MUST reset `a0..a3 = 0u` after `g=0` group accumulation!
    is_flat_4 = bool(re.search(r"<\s*4\b", loop_hdr))
    if is_flat_4:
        if not re.search(r"a0\s*=\s*0u?", loop_blk):
            errs.append(f"O10B_{kname}_FLAT_RESET_ACC: flattened 4-step loop must reset a0..a3 = 0u between g=0 and g=1!")
        if not re.search(r"&\s*1|==\s*1\b", loop_blk):
            errs.append(f"O10B_{kname}_FLAT_GROUP_GATE: flattened 4-step loop must gate group fmaf on c==1 / (step & 1)")
        if "wm.x" not in loop_blk or "wm.y" not in loop_blk:
            errs.append(f"O10B_{kname}_GROUP_META: flattened 4-step loop must select wm.x (g=0) and wm.y (g=1)")
    else:
        if "wm.x" not in loop_blk or "wm.y" not in loop_blk:
            errs.append(f"O10B_{kname}_GROUP_META: loop must select wm.x (g=0) and wm.y (g=1)")

    return errs


def _check_stream_faults(src: str) -> list[str]:
    errors = []
    _, helper, _ = extract_function(src, 'u3_stream128_u4_rN')
    faults = (
        ('tail', 'wp[stride * 2u]', 'wp[stride * 3u]', 'weight address'),
        ('carry', 'w0 = a.w;', 'w0 = b.w;', 'packed words'),
        ('activation', 'c * 8;', 'c * 7;', 'activation address'),
        ('early-exit', 'if (c == 0)', 'if (c == 3) return; if (c == 0)', 'early exit'),
    )
    # Mutate only this helper. Other U3 paths use the same local names.
    clean = strip_comments(src)
    for tag, old, new, diagnostic in faults:
        changed = helper.replace(old, new, 1)
        findings = audit_stream_step(clean.replace(helper, changed, 1), U3_RN_KERNELS[1])
        if changed == helper or not any(diagnostic in e for e in findings):
            errors.append(f'{tag}: expected {diagnostic}, got {findings}')
    return errors


def audit_o10b_u3_rN(u4_src: str) -> list[str]:
    errs: list[str] = []
    for kname in U3_RN_KERNELS:
        errs.extend(_audit_single_u3_rN_kernel(u4_src, kname))
    return errs


# ---------------------------------------------------------------------------
# 3. IEEE-754 FP32 / BF16 / FP16 & GuardedBuffer OOB-Trapping Math Primitives
# ---------------------------------------------------------------------------

def f32(x: float) -> float:
    return struct.unpack("<f", struct.pack("<f", float(x)))[0]


def f32_bits(x: float) -> int:
    return struct.unpack("<I", struct.pack("<f", float(x)))[0]


def bits_to_f32(b: int) -> float:
    return struct.unpack("<f", struct.pack("<I", b & 0xFFFFFFFF))[0]


def f32_to_bf16_bits(x: float) -> int:
    # Truncation/RNE to BF16 high 16 bits
    u = f32_bits(x)
    return (u >> 16) & 0xFFFF


def bf16_bits_to_f32(b16: int) -> float:
    return bits_to_f32((b16 & 0xFFFF) << 16)


def f32_to_fp16_bits(x: float) -> int:
    return struct.unpack("<H", struct.pack("<e", float(x)))[0]


def fp16_bits_to_f32(b16: int) -> float:
    return f32(struct.unpack("<e", struct.pack("<H", b16 & 0xFFFF))[0])


def fmaf32(a: float, b: float, c: float) -> float:
    # Exact fused multiply-add rounded once to IEEE-754 FP32
    return f32(math.fma(f32(a), f32(b), f32(c)))


def dp4a_u8(a: int, b: int, acc: int) -> int:
    s = acc & 0xFFFFFFFF
    for sh in (0, 8, 16, 24):
        s = (s + (((a >> sh) & 0xFF) * ((b >> sh) & 0xFF))) & 0xFFFFFFFF
    return s


def to_i32(u: int) -> int:
    u &= 0xFFFFFFFF
    return u - 0x100000000 if (u & 0x80000000) else u


def rne_int(x: float) -> int:
    # IEEE-754 round-to-nearest-even matching CUDA __float2int_rn
    return int(round(f32(x)))


def pack4_u8(vals: Sequence[int]) -> int:
    return (
        (vals[0] & 0xFF)
        | ((vals[1] & 0xFF) << 8)
        | ((vals[2] & 0xFF) << 16)
        | ((vals[3] & 0xFF) << 24)
    )


class GuardedBuffer:
    """Memory array that traps ANY out-of-bounds read/write and records read counts."""

    def __init__(self, data: list, name: str):
        self._data = list(data)
        self.name = name
        self.reads = [0] * len(self._data)
        self.writes = [0] * len(self._data)

    def __len__(self) -> int:
        return len(self._data)

    def read(self, idx: int):
        if idx < 0 or idx >= len(self._data):
            raise IndexError(f"OOB READ on {self.name}[{idx}] (len={len(self._data)})")
        self.reads[idx] += 1
        return self._data[idx]

    def write(self, idx: int, val) -> None:
        if idx < 0 or idx >= len(self._data):
            raise IndexError(f"OOB WRITE on {self.name}[{idx}] (len={len(self._data)})")
        self.writes[idx] += 1
        self._data[idx] = val

    def snapshot(self) -> list:
        return list(self._data)


# ---------------------------------------------------------------------------
# 4. Bit-Exact GPU Kernel Simulators (O-20a, O-20b, O-10b) + Counterexamples
# ---------------------------------------------------------------------------

def inline_quant_2048(x_f32: Sequence[float]) -> tuple[list[int], float, int]:
    """Exact model of `inline_quant_fp32_2048_to_sx`."""
    amax = 0.0
    for v in x_f32:
        av = abs(f32(v))
        if av > amax:
            amax = av
    x_scale = f32(amax * f32(1.0 / 127.0)) if amax > 0.0 else 0.0
    qinv = f32(127.0 / amax) if amax > 0.0 else 0.0
    sx = [0] * 512
    x_sum = 0
    for w in range(512):
        bs = []
        for k in range(4):
            if amax > 0.0:
                q = max(-127, min(127, rne_int(f32(x_f32[w * 4 + k]) * qinv))) + 128
            else:
                q = 128
            bs.append(q)
            x_sum += q
        sx[w] = pack4_u8(bs)
    return sx, x_scale, x_sum & 0xFFFFFFFF


def pack_u8_contig64(w_u8: list[list[int]]) -> tuple[list[tuple[int, int, int, int]], list[int]]:
    """Pack [n_out][2048] uint8 weights (midpoint 128) into Contig64 U8 uint4 layout."""
    n_out = len(w_u8)
    assert n_out % 64 == 0
    n_b64 = n_out // 64
    w64 = [(0, 0, 0, 0)] * (n_b64 * 32 * 256)
    wsums = [0] * n_out
    for mr in range(n_out):
        wsums[mr] = sum(w_u8[mr]) & 0xFFFFFFFF
        b64 = mr >> 6
        sub16 = (mr >> 4) & 3
        row16 = mr & 15
        for kt in range(32):
            for k4 in range(4):
                lane64 = row16 * 4 + k4
                idx = b64 * 32 * 256 + kt * 256 + sub16 * 64 + lane64
                words = []
                for step in range(4):
                    base_k = kt * 64 + step * 16 + k4 * 4
                    words.append(pack4_u8(w_u8[mr][base_k : base_k + 4]))
                w64[idx] = (words[0], words[1], words[2], words[3])
    return w64, wsums


def pack_u4_contig64(w_u4: list[list[int]]) -> tuple[list[tuple[int, int, int, int]], list[int]]:
    """Pack [n_out][2048] uint4 weights (0..15, midpoint 8) into Contig64 U4 uint4 layout."""
    n_out = len(w_u4)
    assert n_out % 64 == 0
    n_b64 = n_out // 64
    w_arr = [(0, 0, 0, 0)] * (n_b64 * 16 * 256)
    wsums = [0] * n_out
    for mr in range(n_out):
        wsums[mr] = sum(w_u4[mr]) & 0xFFFFFFFF
        b64 = mr >> 6
        sub16 = (mr >> 4) & 3
        row16 = mr & 15
        for kt in range(16):
            for k4 in range(4):
                lane64 = row16 * 4 + k4
                idx = b64 * 16 * 256 + kt * 256 + sub16 * 64 + lane64
                words = []
                for p in range(4):
                    even_k = kt * 128 + (2 * p) * 16 + k4 * 4
                    odd_k = kt * 128 + (2 * p + 1) * 16 + k4 * 4
                    lo = pack4_u8(w_u4[mr][even_k : even_k + 4])
                    hi = pack4_u8(w_u4[mr][odd_k : odd_k + 4])
                    words.append((lo & 0x0F0F0F0F) | ((hi & 0x0F0F0F0F) << 4))
                w_arr[idx] = (words[0], words[1], words[2], words[3])
    return w_arr, wsums


def sim_sh_gate_dot_r1(xn_f32: Sequence[float], w_shgate_raw: Sequence[int | float], bf16: bool) -> float:
    """Exact thread-by-thread reduction matching `imma_u8_router_shgate_shgu_inline_r1_kernel`."""
    per_tid = [0.0] * 256
    for tid in range(256):
        acc = 0.0
        if bf16:
            base = tid * 8
            for k in range(8):
                w = bf16_bits_to_f32(int(w_shgate_raw[base + k]))
                acc = fmaf32(w, xn_f32[base + k], acc)
        else:
            for k in range(4):
                acc = fmaf32(float(w_shgate_raw[tid * 4 + k]), xn_f32[tid * 4 + k], acc)
            for k in range(4):
                acc = fmaf32(float(w_shgate_raw[(256 + tid) * 4 + k]), xn_f32[(256 + tid) * 4 + k], acc)
        per_tid[tid] = acc
    # Warp butterfly xor (16,8,4,2,1) + 8-warp sum
    warps = []
    for w in range(8):
        lane = per_tid[w * 32 : (w + 1) * 32]
        for off in (16, 8, 4, 2, 1):
            lane = [f32(lane[i] + lane[i ^ off]) for i in range(32)]
        warps.append(lane[0])
    tot = warps[0]
    for i in range(1, 8):
        tot = f32(tot + warps[i])
    return tot


def sim_o20a_router64(
    w_router_u8: list[list[int]],
    w_router_scales: list[float],
    w_shgate_raw: Sequence[int | float],
    shgate_bf16: bool,
    sh_gate_u4: list[list[int]],
    sh_gate_scales: list[float],
    sh_up_u4: list[list[int]],
    sh_up_scales: list[float],
    xn_f32: list[float],
    router_scale: float,
    sh_g_scale: float,
    sh_u_scale: float,
    sh_clamp: float,
    *,
    sk4_strided: bool = False,
    inject_bug: str | None = None,
) -> dict:
    n_expert = len(w_router_u8)
    n_b8 = (n_expert + 7) >> 3
    grid_x = n_b8 + 32

    w64_raw, w_sums = pack_u8_contig64(w_router_u8)
    wg_raw, wg_sums = pack_u4_contig64(sh_gate_u4)
    wu_raw, wu_sums = pack_u4_contig64(sh_up_u4)

    w64 = GuardedBuffer(w64_raw, "w64")
    wg = GuardedBuffer(wg_raw, "wg_u4")
    wu = GuardedBuffer(wu_raw, "wu_u4")
    rl_out = GuardedBuffer([float("nan")] * n_expert, "rl_out")
    sg_out = GuardedBuffer([float("nan")], "sg_out")
    sh_h_out = GuardedBuffer([float("nan")] * 512, "sh_h_out")
    xn_u32_out = GuardedBuffer([0] * 512, "xn_u32_out")
    xn_sc_out = GuardedBuffer([0.0], "xn_sc_out")
    xn_su_out = GuardedBuffer([0], "xn_su_out")
    moe_slot_bar = GuardedBuffer([0] * 256, "moe_slot_bar")  # 1024 bytes = 256 uint32

    sx, x_scale, x_sum = inline_quant_2048(xn_f32)

    for blk in range(grid_x):
        if blk == 0:
            sg_out.write(0, sim_sh_gate_dot_r1(xn_f32, w_shgate_raw, shgate_bf16))
            for i in range(512):
                xn_u32_out.write(i, sx[i])
            xn_sc_out.write(0, x_scale)
            xn_su_out.write(0, x_sum)

        if blk < n_b8:
            b64 = blk >> 3
            sub16 = (blk >> 1) & 3
            sub8 = blk & 1
            sr = [0] * 64
            for k_sub in range(8):
                for row8 in range(8):
                    k4_accs = [0, 0, 0, 0]
                    for k4 in range(4):
                        lane32 = row8 * 4 + k4
                        wp_base = (b64 * 32 * 4 + sub16) * 64 + sub8 * 32 + lane32
                        acc = 0
                        wv = w64.read(wp_base + k_sub * 256)
                        for kt in range(k_sub, 32, 8):
                            if inject_bug == "router_oob":
                                wv_nxt = w64.read(wp_base + (kt + 8) * 256)
                            else:
                                wv_nxt = w64.read(wp_base + (kt + 8) * 256) if (kt + 8 < 32) else (0, 0, 0, 0)
                            xp = kt * 16 + k4
                            acc = dp4a_u8(wv[0], sx[xp + 0], acc)
                            acc = dp4a_u8(wv[1], sx[xp + 4], acc)
                            acc = dp4a_u8(wv[2], sx[xp + 8], acc)
                            acc = dp4a_u8(wv[3], sx[xp + 12], acc)
                            wv = wv_nxt
                        k4_accs[k4] = acc
                    sr[k_sub * 8 + row8] = sum(k4_accs) & 0xFFFFFFFF
            for t in range(8):
                mr = blk * 8 + t
                if mr < n_expert:
                    dot_u = sum(sr[k * 8 + t] for k in range(8)) & 0xFFFFFFFF
                    d = to_i32((dot_u - ((w_sums[mr] + x_sum) << 7) + 2048 * 16384) & 0xFFFFFFFF)
                    sc = f32(f32(w_router_scales[mr]) * f32(router_scale) * x_scale)
                    rl_out.write(mr, f32(f32(d) * sc))
        else:
            b16 = blk - n_b8
            if b16 >= 32:
                continue
            b64 = b16 >> 2
            sub16 = b16 & 3
            if inject_bug == "shgu_wrong_subtile":
                b64 = b16 >> 1
                sub16 = (b16 & 1) * 2
            sp_g = [0] * 64
            sp_u = [0] * 64
            for k_sub in range(4):
                kts = list(range(k_sub, 16, 4)) if sk4_strided else list(range(k_sub * 4, k_sub * 4 + 4))
                for col in range(16):
                    ag_k4 = [0, 0, 0, 0]
                    au_k4 = [0, 0, 0, 0]
                    for k4 in range(4):
                        lane64 = col * 4 + k4
                        lane_off = sub16 * 64 + lane64
                        w_base = b64 * 16 * 256 + lane_off
                        ag = 0
                        au = 0
                        g = wg.read(w_base + kts[0] * 256)
                        for idx_k, kt in enumerate(kts):
                            o = w_base + kt * 256
                            u = wu.read(o)
                            xp = kt * 32 + k4
                            for p in range(4):
                                gw = g[p]
                                ag = dp4a_u8(gw & 0x0F0F0F0F, sx[xp + (2 * p) * 4], ag)
                                ag = dp4a_u8((gw >> 4) & 0x0F0F0F0F, sx[xp + (2 * p + 1) * 4], ag)
                            if inject_bug == "shgu_oob":
                                nxt_kt = kt + (4 if sk4_strided else 1)
                                g = wg.read(w_base + nxt_kt * 256)
                            elif idx_k + 1 < len(kts):
                                g = wg.read(w_base + kts[idx_k + 1] * 256)
                            for p in range(4):
                                uw = u[p]
                                au = dp4a_u8(uw & 0x0F0F0F0F, sx[xp + (2 * p) * 4], au)
                                au = dp4a_u8((uw >> 4) & 0x0F0F0F0F, sx[xp + (2 * p + 1) * 4], au)
                        ag_k4[k4] = ag
                        au_k4[k4] = au
                    sp_g[k_sub * 16 + col] = sum(ag_k4) & 0xFFFFFFFF
                    sp_u[k_sub * 16 + col] = sum(au_k4) & 0xFFFFFFFF
            for col in range(16):
                row = b16 * 16 + col
                k_lim = 2 if inject_bug == "shgu_drop_ksub23" else 4
                dg = sum(sp_g[k * 16 + col] for k in range(k_lim)) & 0xFFFFFFFF
                du = sum(sp_u[k * 16 + col] for k in range(k_lim)) & 0xFFFFFFFF
                sg_i = to_i32((dg - (wg_sums[row] << 7) - (x_sum << 3) + (2048 << 10)) & 0xFFFFFFFF)
                su_i = to_i32((du - (wu_sums[row] << 7) - (x_sum << 3) + (2048 << 10)) & 0xFFFFFFFF)
                gv = f32(f32(sg_i) * f32(f32(sh_gate_scales[row]) * f32(sh_g_scale) * x_scale))
                uv = f32(f32(su_i) * f32(f32(sh_up_scales[row]) * f32(sh_u_scale) * x_scale))
                if sh_clamp > 0.0:
                    gv = min(gv, f32(sh_clamp))
                    uv = min(max(uv, f32(-sh_clamp)), f32(sh_clamp))
                sig = f32(1.0 / f32(1.0 + f32(math.exp(f32(-gv))))) if gv > -80.0 else 0.0
                sh_h_out.write(row, f32(f32(gv * sig) * uv))

    return {
        "grid_x": grid_x,
        "rl_out": rl_out,
        "sg_out": sg_out,
        "sh_h_out": sh_h_out,
        "xn_u32_out": xn_u32_out,
        "xn_sc_out": xn_sc_out,
        "xn_su_out": xn_su_out,
        "w64": w64,
        "wg": wg,
        "wu": wu,
        "moe_slot_bar": moe_slot_bar,
    }


def sim_o20b_router32_rN(
    w_router_u8: list[list[int]],
    w_router_scales: list[float],
    w_shgate_raw: Sequence[int | float],
    shgate_bf16: bool,
    xn_rows_f32: list[list[float]],
    router_scale: float,
    *,
    inject_bug: str | None = None,
) -> dict:
    total_rows = len(xn_rows_f32)
    R = 2 if total_rows == 2 else 4
    n_expert = len(w_router_u8)
    grid_x = (n_expert + 7) >> 3
    grid_y = 1 if R == 2 else (total_rows + 3) // 4

    w64_raw, w_sums = pack_u8_contig64(w_router_u8)
    w64 = GuardedBuffer(w64_raw, "w64")
    flat_xn = [v for row in xn_rows_f32 for v in row]
    xn_buf = GuardedBuffer(flat_xn, "xn_f32")
    rl_out = GuardedBuffer([float("nan")] * (total_rows * n_expert), "rl_out")
    sg_out = GuardedBuffer([float("nan")] * total_rows, "sg_out")
    xn_u32_out = GuardedBuffer([0] * (total_rows * 512), "xn_u32_out")
    xn_sc_out = GuardedBuffer([float("nan")] * total_rows, "xn_sc_out")
    xn_su_out = GuardedBuffer([0] * total_rows, "xn_su_out")

    for by in range(grid_y):
        row_base = by * R
        rem = min(R, total_rows - row_base)
        if rem <= 0:
            continue
        sx_rows: list[list[int]] = []
        xsc_rows: list[float] = []
        xsu_rows: list[int] = []
        for ri in range(R):
            src_ri = ri if ri < rem else 0
            row_vals = [xn_buf.read((row_base + src_ri) * 2048 + k) for k in range(2048)]
            sx_r, sc_r, su_r = inline_quant_2048(row_vals)
            sx_rows.append(sx_r)
            xsc_rows.append(sc_r)
            xsu_rows.append(su_r)

        for blk in range(grid_x):
            if blk == 0 and not (inject_bug == "gate_blky0" and by != 0):
                for ri in range(R):
                    src_ri = ri if ri < rem else 0
                    row_vals = [xn_buf.read((row_base + src_ri) * 2048 + k) for k in range(2048)]
                    t = sim_sh_gate_dot_r1(row_vals, w_shgate_raw, shgate_bf16)
                    if inject_bug == "sg_oob" or ri < rem:
                        sg_out.write(row_base + ri, t)
                if inject_bug == "early_return":
                    continue
                for ri in range(rem):
                    for w in range(512):
                        xn_u32_out.write((row_base + ri) * 512 + w, sx_rows[ri][w])
                    xn_sc_out.write(row_base + ri, xsc_rows[ri])
                    xn_su_out.write(row_base + ri, xsu_rows[ri])

            b64 = blk >> 3
            sub16 = (blk >> 1) & 3
            sub8 = blk & 1
            sr = [[0] * 64 for _ in range(R)]
            for k_sub in range(8):
                for row8 in range(8):
                    accs = [[0] * 4 for _ in range(R)]
                    for k4 in range(4):
                        lane32 = row8 * 4 + k4
                        wp_base = (b64 * 32 * 4 + sub16) * 64 + sub8 * 32 + lane32
                        wv = w64.read(wp_base + k_sub * 256)
                        a = [0] * R
                        for kt in range(k_sub, 32, 8):
                            wv_nxt = w64.read(wp_base + (kt + 8) * 256) if (kt + 8 < 32) else (0, 0, 0, 0)
                            ko = kt * 16 + k4
                            for ri in range(R):
                                sx_r = sx_rows[ri]
                                a[ri] = dp4a_u8(wv[0], sx_r[ko + 0], a[ri])
                                a[ri] = dp4a_u8(wv[1], sx_r[ko + 4], a[ri])
                                a[ri] = dp4a_u8(wv[2], sx_r[ko + 8], a[ri])
                                a[ri] = dp4a_u8(wv[3], sx_r[ko + 12], a[ri])
                            wv = wv_nxt
                        for ri in range(R):
                            accs[ri][k4] = a[ri]
                    for ri in range(R):
                        sr[ri][k_sub * 8 + row8] = sum(accs[ri]) & 0xFFFFFFFF
            for t in range(8):
                mr = blk * 8 + t
                if mr < n_expert:
                    ws = f32(f32(w_router_scales[mr]) * f32(router_scale))
                    wsu = w_sums[mr]
                    for ri in range(rem):
                        d_u = sum(sr[ri][k * 8 + t] for k in range(8)) & 0xFFFFFFFF
                        d_i = to_i32((d_u - ((wsu + xsu_rows[ri]) << 7) + 2048 * 16384) & 0xFFFFFFFF)
                        rl_out.write((row_base + ri) * n_expert + mr, f32(f32(d_i) * f32(ws * xsc_rows[ri])))

    return {
        "grid_x": grid_x,
        "grid_y": grid_y,
        "rl_out": rl_out,
        "sg_out": sg_out,
        "xn_u32_out": xn_u32_out,
        "xn_sc_out": xn_sc_out,
        "xn_su_out": xn_su_out,
        "w64": w64,
    }


def u3_dp12_py(w0: int, w1: int, w2: int, sx: list[int], xoff: int, rem: int, accs: list[int], R: int) -> None:
    k0 = w0 & 0x07070707
    k1 = (w0 >> 3) & 0x07070707
    k2 = ((w0 >> 6) & 0x03030303) | ((w1 << 2) & 0x04040404)
    k3 = (w1 >> 1) & 0x07070707
    k4 = (w1 >> 4) & 0x07070707
    k5 = ((w1 >> 7) & 0x01010101) | ((w2 << 1) & 0x06060606)
    k6 = (w2 >> 2) & 0x07070707
    k7 = (w2 >> 5) & 0x07070707
    ks = (k0, k1, k2, k3, k4, k5, k6, k7)
    for ri in range(R):
        if ri < rem:
            a = accs[ri]
            base = ri * 520 + xoff
            for j, kv in enumerate(ks):
                a = dp4a_u8(kv, sx[base + j], a)
            accs[ri] = a


def pack_u3_12words_from_u3_32(u3_vals: Sequence[int]) -> tuple[int, int, int]:
    """Pack 32 3-bit values (0..7) interleaved in 4-byte lanes into (w0, w1, w2) matching u3_dp12_u4_rN."""
    assert len(u3_vals) == 32
    # 8 groups of 4 bytes: k0..k7, each lane b in 0..3 has 8 3-bit values (24 bits) packed into byte b of w0,w1,w2
    w0 = w1 = w2 = 0
    for lane in range(4):
        bits24 = 0
        for j in range(8):
            bits24 |= (u3_vals[j * 4 + lane] & 7) << (3 * j)
        w0 |= ((bits24 >> 0) & 0xFF) << (8 * lane)
        w1 |= ((bits24 >> 8) & 0xFF) << (8 * lane)
        w2 |= ((bits24 >> 16) & 0xFF) << (8 * lane)
    return w0, w1, w2


def sim_u3_rN_block(
    chunks12: list[tuple[int, int, int, int]],  # 12 uint4s for 1 thread (g in 0..1, c in 0..1, 3 uint4s each)
    wm: tuple[int, int],
    sx: list[int],
    sxs: list[int],
    k4: int,
    R: int,
    rem: int,
    *,
    mode: str = "o10b_flat",
) -> tuple[list[float], GuardedBuffer]:
    """Compare baseline nested 1-deep vs O-10b cross-c/g 0-VGPR prefetch (plus adversarial bugs)."""
    wp = GuardedBuffer(chunks12, "wp_u3")  # length == 12; index >= 12 traps OOB!
    acc = [0.0] * R

    def finish_group(g: int, a: list[int]) -> None:
        gidx = g * 4 + k4
        m = wm[0] if g == 0 else wm[1]
        sc = fp16_bits_to_f32(m & 0xFFFF)
        wsu8 = ((m >> 16) & 0xFFFF) << 8
        for ri in range(R):
            if ri < rem:
                d = to_i32(((a[ri] << 1) - wsu8 - sxs[ri * 8 + gidx] * 7 + 256 * 896) & 0xFFFFFFFF)
                acc[ri] = fmaf32(f32(d), sc, acc[ri])

    if mode == "baseline":
        for g in range(2):
            gidx = g * 4 + k4
            a = [0] * R
            for c in range(2):
                base = (g * 2 + c) * 3
                xoff = gidx * 65 + c * 32
                wa = wp.read(base + 0)
                wbv = wp.read(base + 1)
                u3_dp12_py(wa[0], wa[1], wa[2], sx, xoff + 0, rem, a, R)
                c0 = wa[3]
                wcv = wp.read(base + 2)
                u3_dp12_py(c0, wbv[0], wbv[1], sx, xoff + 8, rem, a, R)
                u3_dp12_py(wbv[2], wbv[3], wcv[0], sx, xoff + 16, rem, a, R)
                u3_dp12_py(wcv[1], wcv[2], wcv[3], sx, xoff + 24, rem, a, R)
            finish_group(g, a)
    else:
        # O-10b flattened 4-step cross-c/g 0-VGPR prefetch (only wa, wbv, wcv!)
        wa = wp.read(0)
        wbv = wp.read(1)
        a = [0] * R
        for step in range(4):
            g = step >> 1
            c = step & 1
            gidx = g * 4 + k4
            xoff = gidx * 65 + c * 32
            u3_dp12_py(wa[0], wa[1], wa[2], sx, xoff + 0, rem, a, R)
            if mode == "bug_clobber_wa":
                if step + 1 < 4:
                    wa = wp.read((step + 1) * 3 + 0)
                c0 = wa[3]
            else:
                c0 = wa[3]
                if mode == "bug_oob_prefetch":
                    wa = wp.read((step + 1) * 3 + 0)  # traps IndexError on step==3!
                elif step + 1 < 4:
                    wa = wp.read((step + 1) * 3 + 0)
            wcv = wp.read(step * 3 + 2)
            u3_dp12_py(c0, wbv[0], wbv[1], sx, xoff + 8, rem, a, R)
            if mode == "bug_clobber_wbv":
                if step + 1 < 4:
                    wbv = wp.read((step + 1) * 3 + 1)
                u3_dp12_py(wbv[2], wbv[3], wcv[0], sx, xoff + 16, rem, a, R)
            else:
                u3_dp12_py(wbv[2], wbv[3], wcv[0], sx, xoff + 16, rem, a, R)
                if step + 1 < 4:
                    wbv = wp.read((step + 1) * 3 + 1)
            u3_dp12_py(wcv[1], wcv[2], wcv[3], sx, xoff + 24, rem, a, R)
            if c == 1:
                finish_group(g, a)
                if mode != "bug_no_reset_acc":
                    a = [0] * R

    return acc, wp


# ---------------------------------------------------------------------------
# 5. Table-Driven CCT Behavioral Suites & Counterexamples
# ---------------------------------------------------------------------------

def make_adversarial_vec(rng: random.Random, regime: str, n: int = 2048) -> list[float]:
    if regime == "zeros":
        return [0.0] * n
    if regime == "all_neg":
        return [f32(-rng.uniform(0.1, 9.0)) for _ in range(n)]
    if regime == "extreme_clamp":
        return [f32(rng.choice([-45.0, 45.0, -0.001, 0.001])) for _ in range(n)]
    if regime == "cancelling":
        return [f32(12.5 if (i & 1) == 0 else -12.5) for i in range(n)]
    return [f32(rng.gauss(0.0, 2.5)) for _ in range(n)]


def run_cct_o20a() -> list[str]:
    """16-case CCT matrix for O-20a 64-CTA Router+Shared_GU + 3 behavioral counterexamples."""
    errs: list[str] = []
    # (n_expert, shgate_bf16, sh_clamp, router_scale, g_scale, u_scale, regime, sk4_strided)
    cases = [
        (256, True,  0.0,  1.0,   1.0,   1.0,  "gauss",         False),
        (256, False, 0.0,  1.0,   1.0,   1.0,  "gauss",         True),
        (256, True,  7.0,  0.75,  1.25,  0.5,  "extreme_clamp", False),
        (256, False, 7.0,  1.5,   0.25,  1.75, "extreme_clamp", True),
        (256, True,  20.0, 1.0,   1.0,   1.0,  "all_neg",       False),
        (256, False, 20.0, 1.0,   1.0,   1.0,  "all_neg",       True),
        (256, True,  0.0,  1.0,   1.0,   1.0,  "zeros",         False),
        (256, False, 7.0,  1.0,   1.0,   1.0,  "zeros",         True),
        (256, True,  7.0,  0.5,   2.0,   0.5,  "cancelling",    False),
        (256, False, 0.0,  2.0,   0.5,   2.0,  "cancelling",    True),
        (128, True,  0.0,  1.0,   1.0,   1.0,  "gauss",         False),
        (128, False, 7.0,  0.8,   1.2,   0.9,  "extreme_clamp", True),
        (64,  True,  0.0,  1.0,   1.0,   1.0,  "gauss",         False),
        (64,  False, 7.0,  1.1,   0.9,   1.3,  "all_neg",       True),
        (64,  True,  0.0,  1.0,   1.0,   1.0,  "zeros",         False),
        (64,  False, 12.0, 0.6,   1.4,   0.7,  "cancelling",    True),
    ]
    for ci, (n_exp, bf16, clamp, rsc, gsc, usc, regime, strided) in enumerate(cases):
        rng = random.Random(202600 + ci)
        xn = make_adversarial_vec(rng, regime, 2048)
        w_r = [[rng.randint(0, 255) for _ in range(2048)] for _ in range(n_exp)]
        w_r_sc = [f32(rng.uniform(1e-3, 0.05)) for _ in range(n_exp)]
        w_sg = (
            [f32_to_bf16_bits(rng.gauss(0.0, 0.5)) for _ in range(2048)]
            if bf16
            else [f32(rng.gauss(0.0, 0.5)) for _ in range(2048)]
        )
        sh_g = [[rng.randint(0, 15) for _ in range(2048)] for _ in range(512)]
        sh_g_sc = [f32(rng.uniform(1e-3, 0.05)) for _ in range(512)]
        sh_u = [[rng.randint(0, 15) for _ in range(2048)] for _ in range(512)]
        sh_u_sc = [f32(rng.uniform(1e-3, 0.05)) for _ in range(512)]

        res = sim_o20a_router64(
            w_r, w_r_sc, w_sg, bf16, sh_g, sh_g_sc, sh_u, sh_u_sc, xn, rsc, gsc, usc, clamp, sk4_strided=strided
        )
        exp_grid = (n_exp >> 3) + 32
        if res["grid_x"] != exp_grid:
            errs.append(f"CCT_O20A[{ci}]: grid_x={res['grid_x']} != {exp_grid}")
            continue
        if any(r != 1 for r in res["w64"].reads):
            errs.append(f"CCT_O20A[{ci}]: w64 tile read bijection violated")
        if any(r != 1 for r in res["wg"].reads) or any(r != 1 for r in res["wu"].reads):
            errs.append(f"CCT_O20A[{ci}]: Shared_GU wg/wu tile read bijection violated")
        if any(v != 0 for v in res["moe_slot_bar"].snapshot()):
            errs.append(f"CCT_O20A[{ci}]: moe_slot_bar corrupted")

        # Direct signed mathematical oracle on quantized x
        sx, x_scale, _ = inline_quant_2048(xn)
        x_q = [((sx[k >> 2] >> ((k & 3) * 8)) & 0xFF) - 128 for k in range(2048)]
        for mr in range(n_exp):
            exact_dot = sum((w_r[mr][k] - 128) * x_q[k] for k in range(2048))
            ref = f32(f32(exact_dot) * f32(f32(w_r_sc[mr]) * f32(rsc) * x_scale))
            if f32_bits(res["rl_out"].read(mr)) != f32_bits(ref):
                errs.append(f"CCT_O20A[{ci}]: rl_out[{mr}] bit mismatch")
                break
        for row in range(512):
            dg = sum((sh_g[row][k] - 8) * x_q[k] for k in range(2048))
            du = sum((sh_u[row][k] - 8) * x_q[k] for k in range(2048))
            gv = f32(f32(dg) * f32(f32(sh_g_sc[row]) * f32(gsc) * x_scale))
            uv = f32(f32(du) * f32(f32(sh_u_sc[row]) * f32(usc) * x_scale))
            if clamp > 0.0:
                gv = min(gv, f32(clamp))
                uv = min(max(uv, f32(-clamp)), f32(clamp))
            sig = f32(1.0 / f32(1.0 + f32(math.exp(f32(-gv))))) if gv > -80.0 else 0.0
            ref = f32(f32(gv * sig) * uv)
            if f32_bits(res["sh_h_out"].read(row)) != f32_bits(ref):
                errs.append(f"CCT_O20A[{ci}]: sh_h_out[{row}] bit mismatch")
                break

    # 3 behavioral counterexamples
    rng = random.Random(99001)
    xn = make_adversarial_vec(rng, "gauss", 2048)
    w_r = [[rng.randint(0, 255) for _ in range(2048)] for _ in range(64)]
    w_r_sc = [f32(0.02)] * 64
    w_sg = [f32(0.1)] * 2048
    sh_g = [[rng.randint(0, 15) for _ in range(2048)] for _ in range(512)]
    sh_u = [[rng.randint(0, 15) for _ in range(2048)] for _ in range(512)]
    sh_sc = [f32(0.02)] * 512
    clean_ref = sim_o20a_router64(w_r, w_r_sc, w_sg, False, sh_g, sh_sc, sh_u, sh_sc, xn, 1.0, 1.0, 1.0, 7.0)
    for bug_name, expect_exc in (("router_oob", True), ("shgu_oob", True), ("shgu_drop_ksub23", False)):
        caught = False
        try:
            bad = sim_o20a_router64(
                w_r, w_r_sc, w_sg, False, sh_g, sh_sc, sh_u, sh_sc, xn, 1.0, 1.0, 1.0, 7.0, inject_bug=bug_name
            )
            if not expect_exc:
                caught = bad["sh_h_out"].snapshot() != clean_ref["sh_h_out"].snapshot()
        except IndexError:
            caught = expect_exc
        if not caught:
            errs.append(f"CCT_O20A_CE_{bug_name}: counterexample was NOT caught!")
    return errs


def run_cct_o20b() -> list[str]:
    """18-case CCT matrix for O-20b 32-CTA rN Router + 3 behavioral counterexamples."""
    errs: list[str] = []
    # (rows, n_expert, shgate_bf16, router_scale, regime)
    cases = [
        (2, 256, True,  1.0,  "gauss"),
        (2, 256, False, 0.75, "extreme_clamp"),
        (2, 64,  True,  1.0,  "zeros"),
        (3, 256, True,  1.0,  "gauss"),
        (3, 256, False, 1.25, "all_neg"),
        (3, 64,  True,  0.5,  "cancelling"),
        (4, 256, True,  1.0,  "gauss"),
        (4, 256, False, 1.0,  "zeros"),
        (4, 64,  False, 1.5,  "extreme_clamp"),
        (5, 256, True,  1.0,  "gauss"),
        (5, 256, False, 0.8,  "all_neg"),
        (5, 64,  True,  1.2,  "cancelling"),
        (6, 256, True,  1.0,  "gauss"),
        (7, 256, True,  1.0,  "gauss"),
        (7, 256, False, 1.1,  "extreme_clamp"),
        (7, 64,  True,  0.9,  "zeros"),
        (8, 256, True,  1.0,  "gauss"),
        (8, 256, False, 0.6,  "cancelling"),
    ]
    for ci, (rows, n_exp, bf16, rsc, regime) in enumerate(cases):
        rng = random.Random(303700 + ci)
        xn_rows = [make_adversarial_vec(rng, "zeros" if (ri == rows - 1 and regime == "zeros") else regime, 2048) for ri in range(rows)]
        w_r = [[rng.randint(0, 255) for _ in range(2048)] for _ in range(n_exp)]
        w_r_sc = [f32(rng.uniform(1e-3, 0.04)) for _ in range(n_exp)]
        w_sg = (
            [f32_to_bf16_bits(rng.gauss(0.0, 0.4)) for _ in range(2048)]
            if bf16
            else [f32(rng.gauss(0.0, 0.4)) for _ in range(2048)]
        )
        res = sim_o20b_router32_rN(w_r, w_r_sc, w_sg, bf16, xn_rows, rsc)
        if res["grid_x"] != (n_exp >> 3):
            errs.append(f"CCT_O20B[{ci}]: grid_x={res['grid_x']} != {n_exp >> 3}")
            continue
        # Verify exact single write per valid sg_out[0..rows-1] and rl_out[0..rows*n_exp-1]
        if any(w != 1 for w in res["sg_out"].writes):
            errs.append(f"CCT_O20B[{ci}]: sg_out write count mismatch for rows={rows}: {res['sg_out'].writes}")
        if any(w != 1 for w in res["rl_out"].writes):
            errs.append(f"CCT_O20B[{ci}]: rl_out write count mismatch for rows={rows}")
        if any(w != 1 for w in res["xn_sc_out"].writes):
            errs.append(f"CCT_O20B[{ci}]: xn_sc_out write count mismatch for rows={rows}")
        for ri in range(rows):
            ref_sg = sim_sh_gate_dot_r1(xn_rows[ri], w_sg, bf16)
            if f32_bits(res["sg_out"].read(ri)) != f32_bits(ref_sg):
                errs.append(f"CCT_O20B[{ci}]: sg_out[{ri}] bit mismatch")
                break
            sx, x_scale, _ = inline_quant_2048(xn_rows[ri])
            x_q = [((sx[k >> 2] >> ((k & 3) * 8)) & 0xFF) - 128 for k in range(2048)]
            for mr in range(n_exp):
                exact_dot = sum((w_r[mr][k] - 128) * x_q[k] for k in range(2048))
                ref_rl = f32(f32(exact_dot) * f32(f32(f32(w_r_sc[mr]) * f32(rsc)) * x_scale))
                if f32_bits(res["rl_out"].read(ri * n_expert_val(n_exp) + mr)) != f32_bits(ref_rl):
                    errs.append(f"CCT_O20B[{ci}]: rl_out[{ri},{mr}] bit mismatch")
                    break

    # 3 behavioral counterexamples on rows=5 (triggers both blockIdx.y==1 and rem==1<R==4!)
    rng = random.Random(99002)
    xn_rows = [make_adversarial_vec(rng, "gauss", 2048) for _ in range(5)]
    w_r = [[rng.randint(0, 255) for _ in range(2048)] for _ in range(64)]
    w_r_sc = [f32(0.02)] * 64
    w_sg = [f32(0.1)] * 2048
    for bug_name, expect_exc in (("sg_oob", True), ("early_return", False), ("gate_blky0", False)):
        caught = False
        try:
            bad = sim_o20b_router32_rN(w_r, w_r_sc, w_sg, False, xn_rows, 1.0, inject_bug=bug_name)
            if bug_name == "early_return":
                caught = any(w == 0 for w in bad["rl_out"].writes[:8])
            elif bug_name == "gate_blky0":
                caught = bad["sg_out"].writes[4] == 0
        except IndexError:
            caught = expect_exc
        if not caught:
            errs.append(f"CCT_O20B_CE_{bug_name}: counterexample was NOT caught!")
    return errs


def n_expert_val(n: int) -> int:
    return n


def run_cct_o10b() -> list[str]:
    """16-case CCT matrix for O-10b cross-c/g 0-VGPR prefetch + 4 behavioral counterexamples."""
    errs: list[str] = []
    # (R, rem, k4, w_regime)
    cases = [
        (2, 1, 0, "random"),
        (2, 1, 3, "all_7"),
        (2, 2, 1, "random"),
        (2, 2, 2, "all_0"),
        (2, 2, 0, "alt_07"),
        (4, 1, 0, "random"),
        (4, 1, 2, "alt_07"),
        (4, 2, 1, "random"),
        (4, 2, 3, "all_7"),
        (4, 3, 0, "random"),
        (4, 3, 2, "all_0"),
        (4, 3, 3, "alt_07"),
        (4, 4, 0, "random"),
        (4, 4, 1, "all_7"),
        (4, 4, 2, "all_0"),
        (4, 4, 3, "alt_07"),
    ]
    for ci, (R, rem, k4, w_reg) in enumerate(cases):
        rng = random.Random(404800 + ci)
        # Build 2 x 256 = 512 3-bit weights across g=0,1 (each g has 2 c chunks x 4 subchunks x 32 weights = 256)
        u3_by_g = []
        chunks12: list[tuple[int, int, int, int]] = []
        wm_pair = []
        for g in range(2):
            vals256 = []
            for c in range(2):
                words12 = []
                for sub in range(4):
                    if w_reg == "all_0":
                        v32 = [0] * 32
                    elif w_reg == "all_7":
                        v32 = [7] * 32
                    elif w_reg == "alt_07":
                        v32 = [7 if ((g + c + sub + j) & 1) else 0 for j in range(32)]
                    else:
                        v32 = [rng.randint(0, 7) for _ in range(32)]
                    vals256.extend(v32)
                    w0, w1, w2 = pack_u3_12words_from_u3_32(v32)
                    words12.extend([w0, w1, w2])
                chunks12.append((words12[0], words12[1], words12[2], words12[3]))
                chunks12.append((words12[4], words12[5], words12[6], words12[7]))
                chunks12.append((words12[8], words12[9], words12[10], words12[11]))
            u3_by_g.append(vals256)
            wsum_u3 = sum(vals256)
            sc_h = f32_to_fp16_bits(rng.uniform(1e-3, 0.08))
            wm_pair.append(sc_h | (wsum_u3 << 16))
        wm = (wm_pair[0], wm_pair[1])

        sx = [0] * (R * 520)
        sxs = [0] * (R * 8)
        x_bytes = [[rng.randint(1, 255) for _ in range(2048)] for _ in range(R)]
        for ri in range(R):
            for gidx in range(8):
                gs = 0
                for j in range(64):
                    b4 = x_bytes[ri][gidx * 256 + j * 4 : gidx * 256 + j * 4 + 4]
                    sx[ri * 520 + gidx * 65 + j] = pack4_u8(b4)
                    gs += sum(b4)
                sxs[ri * 8 + gidx] = gs

        acc_base, wp_base = sim_u3_rN_block(chunks12, wm, sx, sxs, k4, R, rem, mode="baseline")
        acc_opt, wp_opt = sim_u3_rN_block(chunks12, wm, sx, sxs, k4, R, rem, mode="o10b_flat")
        if any(r != 1 for r in wp_opt.reads):
            errs.append(f"CCT_O10B[{ci}]: wp read bijection violated: {wp_opt.reads}")
        for ri in range(R):
            if f32_bits(acc_base[ri]) != f32_bits(acc_opt[ri]):
                errs.append(f"CCT_O10B[{ci}]: acc[{ri}] bit mismatch baseline vs o10b_flat")
            if ri >= rem and f32_bits(acc_opt[ri]) != 0:
                errs.append(f"CCT_O10B[{ci}]: inactive row {ri} >= rem={rem} was mutated")
            if ri < rem:
                # Independent signed algebraic oracle: sum_{g=0..1} sc_g * sum_{k=0..255} (2*u - 7)*(x - 128)
                ref = 0.0
                for g in range(2):
                    gidx = g * 4 + k4
                    sc_g = fp16_bits_to_f32(wm[g] & 0xFFFF)
                    dot_i = 0
                    for k in range(256):
                        dot_i += (2 * u3_by_g[g][k] - 7) * (x_bytes[ri][gidx * 256 + k] - 128)
                    ref = fmaf32(f32(dot_i), sc_g, ref)
                if f32_bits(acc_opt[ri]) != f32_bits(ref):
                    errs.append(f"CCT_O10B[{ci}]: acc[{ri}] algebraic oracle mismatch")

    # 4 behavioral counterexamples
    rng = random.Random(99003)
    chunks12 = [tuple(rng.getrandbits(32) for _ in range(4)) for _ in range(12)]
    wm = (f32_to_fp16_bits(0.03) | (900 << 16), f32_to_fp16_bits(0.04) | (850 << 16))
    sx = [rng.getrandbits(32) for _ in range(4 * 520)]
    sxs = [32000] * (4 * 8)
    ref_acc, _ = sim_u3_rN_block(chunks12, wm, sx, sxs, 1, 4, 4, mode="baseline")
    for bug_mode, expect_exc in (
        ("bug_oob_prefetch", True),
        ("bug_clobber_wa", False),
        ("bug_clobber_wbv", False),
        ("bug_no_reset_acc", False),
    ):
        caught = False
        try:
            bad_acc, _ = sim_u3_rN_block(chunks12, wm, sx, sxs, 1, 4, 4, mode=bug_mode)
            if not expect_exc:
                caught = [f32_bits(x) for x in bad_acc] != [f32_bits(x) for x in ref_acc]
        except IndexError:
            caught = expect_exc
        if not caught:
            errs.append(f"CCT_O10B_CE_{bug_mode}: counterexample was NOT caught!")
    return errs


# ---------------------------------------------------------------------------
# 6. Meta-QA Self-Verification (Golden Snapshots + 18 Single-Fault Mutations)
# ---------------------------------------------------------------------------

GOLDEN_SEAMS = """
constexpr size_t kMoeXnCacheBytes = size_t(128) << 10;
constexpr size_t kMoeSlotBarBytes = 1024u;
void test_call() {
    imma_u8_router_shgate_shgu_r1(
        *imma, shg.p, true, sh_desc, x, y, q4->sg_, xn_slot,
        kMoeXnCacheBytes - kMoeSlotBarBytes, e->st_, w.scale, &cx);
}
"""

GOLDEN_O20A_REPACK = """
#if defined(__MUSA_BUILD__)
template <bool SHGATE_BF16>
__global__ void __launch_bounds__(256, 4)
imma_u8_router_shgate_shgu_inline_r1_kernel(const uint4* __restrict__ w64,
                                            const float* __restrict__ w_scales,
                                            const uint32_t* __restrict__ w_sums,
                                            const void* __restrict__ w_shgate,
                                            const uint8_t* __restrict__ sh_gate_base,
                                            size_t sh_g_sc_off, size_t sh_g_su_off,
                                            const uint8_t* __restrict__ sh_up_base,
                                            size_t sh_u_sc_off, size_t sh_u_su_off,
                                            const float* __restrict__ xn_f32,
                                            uint32_t* __restrict__ xn_u32_out,
                                            float* __restrict__ xn_sc_out,
                                            uint32_t* __restrict__ xn_su_out,
                                            float* __restrict__ rl_out,
                                            float* __restrict__ sg_out,
                                            float* __restrict__ sh_h_out,
                                            uint32_t* __restrict__ moe_slot_bar,
                                            float router_scale, float sh_g_scale, float sh_u_scale,
                                            float sh_clamp, int n_expert) {
    const int blk = int(blockIdx.x);
    const int n_b8 = (n_expert + 7) >> 3;
    const int tid = int(threadIdx.x);
    if (blk == 0) {
        float acc = 0.0f;
        __shared__ float sf[8];
        const float tot = imma_block_sum_f_256_shfl(acc, sf);
        if (tid == 0) sg_out[0] = tot;
        __syncthreads();
    }
    __shared__ uint32_t sx[512];
    float x_scale; uint32_t x_sum;
    inline_quant_fp32_2048_to_sx(xn_f32, sx, x_scale, x_sum);
    if (blk < n_b8) {
        if (blk == 0 && xn_u32_out) {
            xn_u32_out[tid] = sx[tid];
            if (tid == 0) { xn_sc_out[0] = x_scale; xn_su_out[0] = x_sum; }
        }
        const int b64 = blk >> 3;
        const int sub16 = (blk >> 1) & 3;
        const int sub8 = blk & 1;
        const int lane32 = tid & 31;
        const int k_sub = tid >> 5;
        const int k4 = tid & 3;
        const uint4* wp = w64 + ((size_t(b64) * 32u * 4u + size_t(sub16)) * 64u + size_t(sub8) * 32u + size_t(lane32));
        unsigned int acc = 0u;
        uint4 wv = wp[size_t(k_sub) * 256u];
#pragma unroll 1
        for (int kt = k_sub; kt < 32; kt += 8) {
            const uint4 wv_nxt = (kt + 8 < 32) ? wp[size_t(kt + 8) * 256u] : make_uint4(0u, 0u, 0u, 0u);
            const uint32_t* xp = sx + kt * 16 + k4;
            acc = __dp4a(wv.x, xp[0], acc); acc = __dp4a(wv.y, xp[4], acc);
            acc = __dp4a(wv.z, xp[8], acc); acc = __dp4a(wv.w, xp[12], acc);
            wv = wv_nxt;
        }
        __shared__ unsigned int sr[64];
        if (k4 == 0) sr[k_sub * 8 + (lane32 >> 2)] = acc;
        __syncthreads();
        if (tid < 8) {
            const int mr = blk * 8 + tid;
            if (mr < n_expert) {
                const uint32_t dot_u = sr[tid] + sr[8 + tid] + sr[16 + tid] + sr[24 + tid]
                                     + sr[32 + tid] + sr[40 + tid] + sr[48 + tid] + sr[56 + tid];
                rl_out[mr] = float(int32_t(dot_u - ((w_sums[mr] + x_sum) << 7) + 2048u * 16384u)) * w_scales[mr];
            }
        }
        return;
    }
    const int b16 = blk - n_b8;
    if (b16 >= 32) return;
    const int k_sub = tid >> 6;
    const int lane64 = tid & 63;
    const int k4 = lane64 & 3;
    const int b64 = b16 >> 2;
    const int sub16 = b16 & 3;
    const int lane_off = sub16 * 64 + lane64;
    const uint4* wg_u4 = reinterpret_cast<const uint4*>(sh_gate_base);
    const uint4* wu_u4 = reinterpret_cast<const uint4*>(sh_up_base);
    const int kt_beg = k_sub * 4;
    const int kt_end = kt_beg + 4;
    const size_t w_base = size_t(b64) * 16u * 256u + size_t(lane_off);
    unsigned int ag = 0u, au = 0u;
    uint4 g = wg_u4[w_base + size_t(kt_beg) * 256u];
#pragma unroll 1
    for (int kt = kt_beg; kt < kt_end; ++kt) {
        const size_t o = w_base + size_t(kt) * 256u;
        const uint4 u = wu_u4[o];
        const uint32_t* xp = sx + kt * 32 + k4;
        ag = __dp4a(g.x & 0x0F0F0F0Fu, xp[0],  ag); ag = __dp4a((g.x >> 4) & 0x0F0F0F0Fu, xp[4],  ag);
        ag = __dp4a(g.y & 0x0F0F0F0Fu, xp[8],  ag); ag = __dp4a((g.y >> 4) & 0x0F0F0F0Fu, xp[12], ag);
        ag = __dp4a(g.z & 0x0F0F0F0Fu, xp[16], ag); ag = __dp4a((g.z >> 4) & 0x0F0F0F0Fu, xp[20], ag);
        ag = __dp4a(g.w & 0x0F0F0F0Fu, xp[24], ag); ag = __dp4a((g.w >> 4) & 0x0F0F0F0Fu, xp[28], ag);
        if (kt + 1 < kt_end) g = wg_u4[o + 256u];
        au = __dp4a(u.x & 0x0F0F0F0Fu, xp[0],  au); au = __dp4a((u.x >> 4) & 0x0F0F0F0Fu, xp[4],  au);
        au = __dp4a(u.y & 0x0F0F0F0Fu, xp[8],  au); au = __dp4a((u.y >> 4) & 0x0F0F0F0Fu, xp[12], au);
        au = __dp4a(u.z & 0x0F0F0F0Fu, xp[16], au); au = __dp4a((u.z >> 4) & 0x0F0F0F0Fu, xp[20], au);
        au = __dp4a(u.w & 0x0F0F0F0Fu, xp[24], au); au = __dp4a((u.w >> 4) & 0x0F0F0F0Fu, xp[28], au);
    }
    __shared__ unsigned int sp_g[64];
    __shared__ unsigned int sp_u[64];
    if (k4 == 0) { sp_g[k_sub * 16 + (lane64 >> 2)] = ag; sp_u[k_sub * 16 + (lane64 >> 2)] = au; }
    __syncthreads();
    if (tid < 16) {
        const int row = b16 * 16 + tid;
        const uint32_t dg = sp_g[tid] + sp_g[16 + tid] + sp_g[32 + tid] + sp_g[48 + tid];
        const uint32_t du = sp_u[tid] + sp_u[16 + tid] + sp_u[32 + tid] + sp_u[48 + tid];
        float gv = float(int32_t(dg)); float uv = float(int32_t(du));
        if (sh_clamp > 0.0f) { gv = fminf(gv, sh_clamp); uv = fminf(fmaxf(uv, -sh_clamp), sh_clamp); }
        sh_h_out[row] = (gv / (1.0f + __expf(-gv))) * uv;
    }
}
bool imma_u8_router_shgate_shgu_r1(const ImmaU8Meta& w_router, const void* w_shgate, bool shgate_bf16) {
    const unsigned n_b8 = unsigned((w_router.n_out + 7) >> 3);
    const unsigned grid_x = n_b8 + 32u;
    return grid_x > 0;
}
#endif
"""

GOLDEN_O20B_REPACK = """
#if defined(__MUSA_BUILD__)
template <bool SHGATE_BF16, int R>
__global__ void __launch_bounds__(256, 4)
imma_u8_router_shgate_inline_rN_kernel(const uint4* __restrict__ w64, const float* __restrict__ w_scales,
                                       const uint32_t* __restrict__ w_sums, const void* __restrict__ w_shgate,
                                       const float* __restrict__ xn_f32, uint32_t* __restrict__ xn_u32_out,
                                       float* __restrict__ xn_sc_out, uint32_t* __restrict__ xn_su_out,
                                       float* __restrict__ rl_out, float* __restrict__ sg_out,
                                       float router_scale, int n_expert, int rows) {
    const int blk = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    if (blk == 0) {
        __shared__ float sf[8];
        if (tid == 0 && 0 < rows) sg_out[0] = 0.0f;
        if (tid == 0 && 1 < rows) sg_out[1] = 0.0f;
        if constexpr (R == 4) {
            if (tid == 0 && 2 < rows) sg_out[2] = 0.0f;
            if (tid == 0 && 3 < rows) sg_out[3] = 0.0f;
        }
        __syncthreads();
    }
    __shared__ uint32_t sx[R * 512];
    float xsc0 = 0.0f, xsc1 = 0.0f, xsc2 = 0.0f, xsc3 = 0.0f;
    uint32_t xsu0 = 0u, xsu1 = 0u, xsu2 = 0u, xsu3 = 0u;
    inline_quant_fp32_2048_rN_to_sx<R>(xn_f32, rows, sx, xsc0, xsu0, xsc1, xsu1, xsc2, xsu2, xsc3, xsu3);
    const int b64 = blk >> 3;
    const int sub16 = (blk >> 1) & 3;
    const int sub8 = blk & 1;
    const int lane32 = tid & 31;
    const int k_sub = tid >> 5;
    const int k4 = tid & 3;
    const uint4* wp = w64 + ((size_t(b64) * 32u * 4u + size_t(sub16)) * 64u + size_t(sub8) * 32u + size_t(lane32));
    unsigned int acc0 = 0u, acc1 = 0u, acc2 = 0u, acc3 = 0u;
    uint4 wv = wp[size_t(k_sub) * 256u];
#pragma unroll 1
    for (int kt = k_sub; kt < 32; kt += 8) {
        const uint4 wv_nxt = (kt + 8 < 32) ? wp[size_t(kt + 8) * 256u] : make_uint4(0u, 0u, 0u, 0u);
        wv = wv_nxt;
    }
    __shared__ unsigned int sr[R * 64];
    if (k4 == 0) sr[k_sub * 8 + (lane32 >> 2)] = acc0;
    __syncthreads();
    if (tid < 8) {
        const int mr = blk * 8 + tid;
        if (mr < n_expert) {
            const uint32_t d0 = sr[tid] + sr[8 + tid] + sr[16 + tid] + sr[24 + tid] + sr[32 + tid] + sr[40 + tid] + sr[48 + tid] + sr[56 + tid];
            const uint32_t d1 = sr[64 + tid] + sr[72 + tid] + sr[80 + tid] + sr[88 + tid] + sr[96 + tid] + sr[104 + tid] + sr[112 + tid] + sr[120 + tid];
            const uint32_t d2 = sr[128 + tid] + sr[136 + tid] + sr[144 + tid] + sr[152 + tid] + sr[160 + tid] + sr[168 + tid] + sr[176 + tid] + sr[184 + tid];
            const uint32_t d3 = sr[192 + tid] + sr[200 + tid] + sr[208 + tid] + sr[216 + tid] + sr[224 + tid] + sr[232 + tid] + sr[240 + tid] + sr[248 + tid];
            rl_out[mr] = float(d0 + d1 + d2 + d3);
        }
    }
}
bool imma_u8_router_and_shgate(const ImmaU8Meta& w_router, int rows) {
    const unsigned grid_x = unsigned((w_router.n_out + 7) >> 3);
    if (rows == 2) imma_u8_router_shgate_inline_rN_kernel<true, 2><<<grid_x, 256, 0, s>>>();
    else imma_u8_router_shgate_inline_rN_kernel<true, 4><<<dim3(grid_x, 1), 256, 0, s>>>();
    return true;
}
#endif
"""


def _make_golden_u3_kernel(kname: str) -> str:
    return f"""
template <int R>
__global__ void __launch_bounds__(256, 4)
{kname}(const uint4* __restrict__ w_u4, const uint2* __restrict__ w_meta, int rem) {{
    const int tid = int(threadIdx.x);
    const int k4 = tid & 3;
    __shared__ uint32_t sx[R * 520];
    __shared__ uint32_t sxs[R * 8];
    const uint4* wp = w_u4 + size_t(tid);
    const uint2 wm = w_meta[size_t(tid)];
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    uint32_t a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
    uint4 wa = wp[0];
    uint4 wbv = wp[256u];
#pragma unroll 1
    for (int step = 0; step < 4; ++step) {{
        const int g = step >> 1;
        const int c = step & 1;
        const int gidx = g * 4 + k4;
        const int xoff = gidx * 65 + c * 32;
        u3_dp12_u4_rN<R, 520>(wa.x, wa.y, wa.z, sx, xoff + 0, rem, a0, a1, a2, a3);
        const uint32_t c0 = wa.w;
        if (step + 1 < 4) wa = wp[size_t((step + 1) * 3) * 256u];
        const uint4 wcv = wp[size_t(step * 3 + 2) * 256u];
        u3_dp12_u4_rN<R, 520>(c0, wbv.x, wbv.y, sx, xoff + 8, rem, a0, a1, a2, a3);
        u3_dp12_u4_rN<R, 520>(wbv.z, wbv.w, wcv.x, sx, xoff + 16, rem, a0, a1, a2, a3);
        if (step + 1 < 4) wbv = wp[size_t((step + 1) * 3 + 1) * 256u];
        u3_dp12_u4_rN<R, 520>(wcv.y, wcv.z, wcv.w, sx, xoff + 24, rem, a0, a1, a2, a3);
        if (c == 1) {{
            const uint32_t m = (g == 0) ? wm.x : wm.y;
            const float sc = float(m & 0xffffu);
            acc0 = fmaf(float(a0), sc, acc0);
            a0 = 0u; a1 = 0u; a2 = 0u; a3 = 0u;
        }}
    }}
    acc0 += __shfl_xor_sync(0xffffffffu, acc0, 1);
}}
"""


GOLDEN_O10B_U4 = "#if defined(__MUSA_BUILD__)\n" + "\n".join(
    _make_golden_u3_kernel(k) for k in U3_RN_KERNELS
) + "\n#endif\n"


def run_meta_qa_mutations() -> list[str]:
    """Prove 0 false positives on Golden snapshots and 18/18 single-fault mutations caught."""
    errs: list[str] = []

    g_a = audit_o20a_router64(GOLDEN_O20A_REPACK, GOLDEN_SEAMS)
    g_b = audit_o20b_router32_rN(GOLDEN_O20B_REPACK)
    g_c = audit_o10b_u3_rN(GOLDEN_O10B_U4)
    # Also verify early-b2/b3 staging golden variant passes with 0 false positives
    golden_o10b_early = GOLDEN_O10B_U4.replace(
        "u3_dp12_u4_rN<R, 520>(wbv.z, wbv.w, wcv.x, sx, xoff + 16, rem, a0, a1, a2, a3);\n"
        "        if (step + 1 < 4) wbv = wp[size_t((step + 1) * 3 + 1) * 256u];",
        "const uint32_t b2 = wbv.z; const uint32_t b3 = wbv.w;\n"
        "        if (step + 1 < 4) wbv = wp[size_t((step + 1) * 3 + 1) * 256u];\n"
        "        u3_dp12_u4_rN<R, 520>(b2, b3, wcv.x, sx, xoff + 16, rem, a0, a1, a2, a3);",
    )
    g_c2 = audit_o10b_u3_rN(golden_o10b_early)
    if g_a:
        errs.append(f"META_GOLDEN_O20A_FP: {g_a}")
    if g_b:
        errs.append(f"META_GOLDEN_O20B_FP: {g_b}")
    if g_c:
        errs.append(f"META_GOLDEN_O10B_FP: {g_c}")
    if g_c2:
        errs.append(f"META_GOLDEN_O10B_EARLY_FP: {g_c2}")

    # 18 targeted single-fault mutations: (tag, target, mutator, expected_tag_substr)
    mutations: list[tuple[str, str, Callable[[str, str], tuple[str, str]], str]] = [
        ("M01_O20A_HOST_32CTA", "o20a", lambda r, s: (r.replace("n_b8 + 32u", "n_b8 + 16u"), s), "O20A_HOST_LEGACY_SHGU16"),
        ("M02_O20A_LEGACY_NB16", "o20a", lambda r, s: (r.replace("(n_expert + 7) >> 3", "n_expert >> 4"), s), "O20A_KERNEL_LEGACY_NB16"),
        ("M03_O20A_ROUTER_NO_GUARD", "o20a", lambda r, s: (r.replace("(kt + 8 < 32)", "(true)"), s), "O20A_ROUTER_2DEEP_GUARD"),
        ("M04_O20A_SHGU_SUBTILE_SK2", "o20a", lambda r, s: (r.replace("sub16 * 64 + lane64", "(b16 & 1) * 128 + lane64"), s), "O20A_SHGU_WRONG_SUBTILE"),
        ("M05_O20A_SHGU_PINNED_X7", "o20a", lambda r, s: (r.replace("xp[28]", "x7"), s), "O20A_SHGU_PINNED_X8"),
        ("M06_O20A_SHGU_G_BEFORE_AG", "o20a", lambda r, s: (
            r.replace("if (kt + 1 < kt_end) g = wg_u4[o + 256u];", "")
             .replace("const uint32_t* xp = sx + kt * 32 + k4;", "const uint32_t* xp = sx + kt * 32 + k4; if (kt + 1 < kt_end) g = wg_u4[o + 256u];"),
            s,
        ), "O20A_SHGU_PINGPONG_ORDER"),
        ("M07_O20A_SEAMS_BAR512", "o20a", lambda r, s: (r, s.replace("1024u", "512u")), "O20A_SEAMS_SLOT_BAR_BYTES"),
        ("M08_O20A_SEAMS_NO_SUB", "o20a", lambda r, s: (r, s.replace("kMoeXnCacheBytes - kMoeSlotBarBytes", "kMoeXnCacheBytes")), "O20A_SEAMS_SCRATCH_SUB"),
        ("M09_O20B_HOST_GRID17", "o20b", lambda r, s: (r.replace("(w_router.n_out + 7) >> 3", "(w_router.n_out >> 4) + 1"), s), "O20B_HOST_LEGACY_GRID17"),
        ("M10_O20B_EARLY_RETURN", "o20b", lambda r, s: (r.replace("sg_out[3] = 0.0f;\n        }\n        __syncthreads();", "sg_out[3] = 0.0f;\n        }\n        __syncthreads(); return;"), s), "O20B_SHGATE_EARLY_RETURN"),
        ("M11_O20B_SG_OOB_R3", "o20b", lambda r, s: (r.replace("if (tid == 0 && 3 < rows) sg_out[3]", "if (tid == 0) sg_out[3]"), s), "O20B_SHGATE_OOB_GUARD_R3"),
        ("M12_O20B_NO_2DEEP_GUARD", "o20b", lambda r, s: (r.replace("(kt + 8 < 32)", "(true)"), s), "O20B_ROUTER_2DEEP_GUARD"),
        ("M13_O20B_DROP_ROW3_SUM", "o20b", lambda r, s: (r.replace("+ sr[248 + tid]", ""), s), "O20B_ROUTER_8WAY_ROW3"),
        ("M14_O10B_MISS_RANGE_KERN", "o10b", lambda r, s: (r.replace("uint4 wa = wp[0];", "// no preload", 1), s), "PRELOAD_WA"),
        ("M15_O10B_WA_CLOBBER", "o10b", lambda r, s: (
            r.replace(
                "const uint32_t c0 = wa.w;\n        if (step + 1 < 4) wa = wp[size_t((step + 1) * 3) * 256u];",
                "if (step + 1 < 4) wa = wp[size_t((step + 1) * 3) * 256u];\n        const uint32_t c0 = wa.w;",
                1,
            ),
            s,
        ), "WA_CLOBBER"),
        ("M16_O10B_WBV_CLOBBER", "o10b", lambda r, s: (
            r.replace(
                "u3_dp12_u4_rN<R, 520>(wbv.z, wbv.w, wcv.x, sx, xoff + 16, rem, a0, a1, a2, a3);\n        if (step + 1 < 4) wbv = wp[size_t((step + 1) * 3 + 1) * 256u];",
                "if (step + 1 < 4) wbv = wp[size_t((step + 1) * 3 + 1) * 256u];\n        u3_dp12_u4_rN<R, 520>(wbv.z, wbv.w, wcv.x, sx, xoff + 16, rem, a0, a1, a2, a3);",
                1,
            ),
            s,
        ), "WBV_CLOBBER"),
        ("M17_O10B_GUARD_ONLY_C", "o10b", lambda r, s: (r.replace("if (step + 1 < 4) wa =", "if (c == 0) wa =", 1), s), "GUARD_NOT_CROSS_CG"),
        ("M18_O10B_FORGET_RESET_A", "o10b", lambda r, s: (r.replace("a0 = 0u; a1 = 0u; a2 = 0u; a3 = 0u;", "// forgot reset", 1), s), "FLAT_RESET_ACC"),
    ]

    for mtag, target, mut, expected in mutations:
        if target == "o20a":
            mr, ms = mut(GOLDEN_O20A_REPACK, GOLDEN_SEAMS)
            got = audit_o20a_router64(mr, ms)
        elif target == "o20b":
            mr, _ = mut(GOLDEN_O20B_REPACK, "")
            got = audit_o20b_router32_rN(mr)
        else:
            mu, _ = mut(GOLDEN_O10B_U4, "")
            got = audit_o10b_u3_rN(mu)
        if not any(expected in e for e in got):
            errs.append(f"META_MUTATION_MISSED[{mtag}]: expected '{expected}', got {got}")

    return errs


# ---------------------------------------------------------------------------
# 7. Main Runner & Compact Table Summary
# ---------------------------------------------------------------------------

def main() -> int:
    repack_src = IMMA_REPACK_HIP.read_text(encoding="utf-8")
    u4_src = IMMA_U4_HIP.read_text(encoding="utf-8")
    seams_src = SEAMS_CPP.read_text(encoding="utf-8")

    sections: list[tuple[str, list[str]]] = [
        ("R4.CCT_O20A (16 cases + 3 CE)", run_cct_o20a()),
        ("R4.CCT_O20B (18 cases + 3 CE)", run_cct_o20b()),
        ("R4.CCT_O10B (16 cases + 4 CE)", run_cct_o10b()),
        ("R4.META_QA  (Golden + 18 Mut)", run_meta_qa_mutations()),
        ("R1.LIVE_O20A (Router64+ShGU)",  audit_o20a_router64(repack_src, seams_src)),
        ("R2.LIVE_O20B (Router32 rN)",    audit_o20b_router32_rN(repack_src)),
        ("R3.LIVE_O10B (3x u3_rN)",       audit_o10b_u3_rN(u4_src)),
        ("R3.STREAM (4 faults)",           _check_stream_faults(u4_src)),
    ]

    total_errs = 0
    print("=== Wave M2 (O-20a / O-20b / O-10b) Adversarial Verification Summary ===")
    print(f"{'Section':<34} | {'Status':<6} | {'Errors'}")
    print("-" * 64)
    for name, errs in sections:
        st = "PASS" if not errs else "RED"
        print(f"{name:<34} | {st:<6} | {len(errs)}")
        total_errs += len(errs)

    if total_errs > 0:
        print("\n--- Observed Failures ---")
        for name, errs in sections:
            for e in errs:
                print(f"[{name}] {e}")
        return 1

    print("\nALL PASS (0 failures across 50 CCT cases, 10 counterexamples, 18 mutations, and live repo contracts).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
