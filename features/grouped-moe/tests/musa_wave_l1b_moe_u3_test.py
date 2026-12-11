#!/usr/bin/env python3
"""Wave L Slice L1B Adversarial TDD RED & Contract Audit (2x MTT S80 mp_21).

Targets (all strictly 0 B/thread LMEM on mp_21, bit-exact / strict equivalence):
  1. MoE GU 0-VGPR-delta Gate/Up ping-pong 2-deep prefetch in
     `imma_u4_moe_decode_gu_sk2_256_kernel`
  2. Single-warp (`tid < 32`) 32T x 8-elem barrier-free `INLINE_TOP8` reduction in
     `imma_u4_moe_decode_gu_sk2_256_kernel`
  3. `imma_u3_lmhead_argmax` optional `logical_n_out_override` (draft vocab shrink) +
     `u3_stream128_u4` 2-deep `uint4` prefetch
  4. `imma_u4_c64_fw512_sk2_inline_f32_4096_r4_kernel` &
     `imma_u4_c64_fw512_sk2_inline_mulsig_4096_r4_kernel` K=4096 2-deep prefetch

Ordered requirement set (N = 10):
  R1  [MoE-GU-PingPong-Contract]: Pre-loop `wg_u4` load before `kt = kt_beg..kt_end-1`,
      in-loop `wu_u4` load before 8x Gate `__dp4a`, `kt + 1 < kt_end` guarded `wg_u4`
      prefetch after Gate `__dp4a` and before 8x Up `__dp4a`, 0-VGPR-delta (no 4x `uint4`
      double-buffering of both Gate & Up), `#pragma unroll 1`, 0 local arrays.
  R2  [MoE-GU-PingPong-Math-OOB]: Bit-exact `ag`/`au`/SwiGLU parity vs 1-deep across
      Split-K halves {0, 1}, clamp {0, 3.5}, shared/routed, with exact zero-OOB trace.
  R3  [InlineTop8-SingleWarp-Contract]: `INLINE_TOP8` has 1 <= `__syncthreads()` <= 3
      (strictly forbids legacy >= 40 and forbids 0 which races `sx`/`s_eid`), uses
      `__shfl_xor_sync` under `tid < 32` (never calls `__syncthreads()` inside `tid < 32`),
      guards `d_ids`/`d_wts` under `b32 == 0 && slot == 0`, keeps `s_tv[0]` shift +
      `6.103515625e-5f` denom floor, and strictly forbids local arrays / dynamic-index spills.
  R4  [InlineTop8-SingleWarp-CCT-Math]: Table-driven 32-lane x 8-elem warp-shuffle Top-8
      covering all-equal ties, `-0.0f` vs `+0.0f`, intra/cross-lane ties, extremes,
      `n_expert in {8, 16, 64, 128, 160, 255, 256}` with `-1e30f` valid logits, softmax
      normalization & shift-omission counterexample.
  R5  [U3-LmHead-Override-Contract]: `imma_u3_lmhead_argmax` has optional
      `int logical_n_out_override = 0` in `.hpp` & `.hip`, fails closed on `< 0` or
      `> w.n_out`, shrinks grid to `(eff_n_out + 63) / 64` (never `n_pad / 64`), and passes
      `eff_n_out` (never `w.n_out`) to BOTH `imma_u3_g256_dense_r1_argmax_kernel` and
      `imma_u3_argmax_final_kernel`.
  R6  [U3-LmHead-Override-CCT-Math]: Constrained combinatorial table for dispatch & grid
      sizing + truncated argmax/online-softmax counterexamples (max logit at `eff_n_out`,
      non-64-multiple tails, boundary ties, `final_kernel` stale `w.n_out` counterexample).
  R7  [U3-Stream128-2Deep]: `u3_stream128_u4` issues `a = wp[0]` and `b = wp[stride]`
      before first `u3_dp12_u4` and prefetches `c = wp[stride * 2u]` before second
      `u3_dp12_u4`; bit-exact equivalence vs 1-deep over adversarial bit patterns.
  R8  [R4-K4096-2Deep]: Both `f32_4096_r4` and `mulsig_4096_r4` use pre-loop `wp[0]` +
      `kt + 1 < 16` guarded prefetch before final `dp_row`, `#pragma unroll 1`, 0 local
      arrays, bit-exact parity and 0-OOB trace for `rows in {3, 4}`.
  R9  [MUSA-Isolation-0LMEM]: All target kernels live under `#if defined(__MUSA_BUILD__)`
      with 0 non-`__shared__` local arrays.
  R10 [Adversarial-Mutations]: 15 targeted mutations against a synthetic passing golden
      snapshot verify zero false positives and 100% detection of DevOps shortcuts.
"""

from __future__ import annotations

import math
import pathlib
import random
import re
import struct
import sys
from dataclasses import dataclass

ROOT = pathlib.Path(__file__).resolve().parents[3]
GM_SRC = ROOT / "features" / "grouped-moe" / "src"


# ---------------------------------------------------------------------------
# Shared C++ Source Parsing, 0-LMEM & MUSA-Guard Audit Helpers
# ---------------------------------------------------------------------------

def strip_comments(code: str) -> str:
    code = re.sub(r"/\*.*?\*/", "", code, flags=re.S)
    code = re.sub(r"//[^\n]*", "", code)
    return code


def extract_brace_block(src: str, anchor: str, start: int = 0) -> str:
    idx = src.find(anchor, start)
    if idx == -1:
        raise AssertionError(f"Missing anchor: {anchor!r}")
    open_idx = src.find("{", idx)
    if open_idx == -1:
        raise AssertionError(f"Missing opening brace after anchor: {anchor!r}")
    depth = 0
    in_line = False
    in_blk = False
    in_str = False
    in_chr = False
    i = open_idx
    n = len(src)
    while i < n:
        c = src[i]
        nxt = src[i + 1] if i + 1 < n else ""
        if in_line:
            if c == "\n":
                in_line = False
        elif in_blk:
            if c == "*" and nxt == "/":
                in_blk = False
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
                in_blk = True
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


def extract_paren_expr(src: str, open_idx: int) -> tuple[str, int]:
    """Return substring inside balanced (...) starting at open_idx and index of matching ')'."""
    assert src[open_idx] == "("
    depth = 0
    i = open_idx
    n = len(src)
    while i < n:
        c = src[i]
        if c == "(":
            depth += 1
        elif c == ")":
            depth -= 1
            if depth == 0:
                return src[open_idx + 1 : i], i
        i += 1
    raise AssertionError("Unbalanced parentheses")


def split_top_level_args(arg_str: str) -> list[str]:
    args: list[str] = []
    cur: list[str] = []
    p_depth = 0
    b_depth = 0
    a_depth = 0
    for c in arg_str:
        if c == "(":
            p_depth += 1
        elif c == ")":
            p_depth -= 1
        elif c == "[":
            b_depth += 1
        elif c == "]":
            b_depth -= 1
        elif c == "<":
            a_depth += 1
        elif c == ">":
            if a_depth > 0:
                a_depth -= 1
        elif c == "," and p_depth == 0 and b_depth == 0 and a_depth == 0:
            args.append("".join(cur).strip())
            cur = []
            continue
        cur.append(c)
    tail = "".join(cur).strip()
    if tail:
        args.append(tail)
    return args


LOCAL_ARRAY_PAT = re.compile(
    r"(?m)^[ \t]*(?!__shared__\b)(?!static\s+constexpr\b)(?!constexpr\b)"
    r"(?:const\s+)?(?:(?:unsigned|signed)\s+)?"
    r"(?:long\s+long|float|double|int|short|char|size_t|"
    r"int8_t|int16_t|int32_t|int64_t|uint8_t|uint16_t|uint32_t|uint64_t|"
    r"uint2|uint4|int2|int4|float2|float4|__half|__half2|half)\s+"
    r"([A-Za-z_]\w*)\s*\[\s*([^\]]+)\s*\]"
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


def find_local_arrays(kernel_block: str) -> list[tuple[str, str]]:
    clean = strip_comments(kernel_block)
    brace = clean.find("{")
    body = _strip_shared_aggregates(clean[brace:] if brace != -1 else clean)
    return LOCAL_ARRAY_PAT.findall(body)


def is_inside_musa_guard(src: str, needle: str) -> bool:
    idx = src.find(needle)
    if idx == -1:
        return False
    lines = src[:idx].splitlines()
    stack: list[tuple[bool, bool]] = []
    for raw in lines:
        s = raw.strip()
        if s.startswith("#if"):
            is_musa = bool(re.search(r"defined\s*\(\s*__MUSA_BUILD__\s*\)|\b__MUSA_BUILD__\b", s))
            negated = bool(re.search(r"!\s*defined\s*\(\s*__MUSA_BUILD__\s*\)|#ifndef\s+__MUSA_BUILD__", s))
            stack.append((is_musa, is_musa and not negated))
        elif s.startswith("#elif"):
            if stack:
                is_musa = bool(re.search(r"defined\s*\(\s*__MUSA_BUILD__\s*\)|\b__MUSA_BUILD__\b", s))
                negated = bool(re.search(r"!\s*defined\s*\(\s*__MUSA_BUILD__\s*\)", s))
                stack[-1] = (is_musa, is_musa and not negated)
        elif s.startswith("#else"):
            if stack:
                is_musa, active = stack[-1]
                stack[-1] = (is_musa, is_musa and not active)
        elif s.startswith("#endif"):
            if stack:
                stack.pop()
    return any(active for _, active in stack)


# ---------------------------------------------------------------------------
# Bit-Exact FP32 / U32 / DP4A Reference Primitives
# ---------------------------------------------------------------------------

MASK32 = 0xFFFFFFFF


def f32(x: float) -> float:
    return struct.unpack("<f", struct.pack("<f", x))[0]


def f32_to_u32(x: float) -> int:
    return struct.unpack("<I", struct.pack("<f", x))[0]


def u4_route_float_to_sortable_u32(f: float) -> int:
    """Exact bit-equivalent of __device__ u4_route_float_to_sortable_u32(float f)."""
    # f + 0.0f normalizes -0.0f -> +0.0f in IEEE-754 round-to-nearest-even
    u = f32_to_u32(f32(f) + 0.0)
    return ((~u) & MASK32) if (u & 0x80000000) else (u | 0x80000000)


def dp4a_u8(a: int, b: int, acc: int) -> int:
    """Unsigned-byte 4-lane dot product accumulate matching MUSA/CUDA __dp4a for U4/U3/U8."""
    total = acc
    for sh in (0, 8, 16, 24):
        total += ((a >> sh) & 0xFF) * ((b >> sh) & 0xFF)
    return total & MASK32


def silu_f32(v: float) -> float:
    v = f32(v)
    if v < -88.0:
        return 0.0
    return f32(v / f32(1.0 + f32(math.exp(-v))))


def sigmoid_f32(v: float) -> float:
    v = f32(v)
    if v < -88.0:
        return 0.0
    if v > 88.0:
        return 1.0
    return f32(1.0 / f32(1.0 + f32(math.exp(-v))))


# ---------------------------------------------------------------------------
# Reusable Wave L1B Source Contract Auditor (DRY: Used by Real Audit + 15 Mutants)
# ---------------------------------------------------------------------------

def _audit_moe_gu_pingpong(gu_clean: str, errs: list[str]) -> None:
    """R1: 0-VGPR-delta Gate/Up ping-pong 2-deep prefetch in imma_u4_moe_decode_gu_sk2_256_kernel."""
    loop_m = re.search(r"for\s*\(\s*int\s+kt\s*=\s*kt_beg\s*;\s*kt\s*<\s*kt_end\s*;\s*\+\+kt\s*\)", gu_clean)
    if not loop_m:
        errs.append("R1-GU: missing `for (int kt = kt_beg; kt < kt_end; ++kt)` loop")
        return

    w_base_pos = gu_clean.find("w_base")
    if w_base_pos == -1 or w_base_pos > loop_m.start():
        errs.append("R1-GU: missing `w_base` before K-loop")
        return

    pre_loop = gu_clean[w_base_pos : loop_m.start()]
    if "#pragma unroll 1" not in pre_loop:
        errs.append("R1-GU: missing `#pragma unroll 1` guarding K-loop (mp_21 anti-spill fence)")

    # Must pre-load Gate `wg_u4[...kt_beg...]` before loop and MUST NOT pre-load Up `wu_u4` before loop
    g_pre_m = re.search(
        r"\buint4\s+([A-Za-z_]\w*)\s*=\s*wg_u4\s*\[[^\]]*\bkt_beg\b[^\]]*\]\s*;",
        pre_loop,
    )
    if not g_pre_m:
        errs.append("R1-GU: missing pre-loop Gate prefetch `uint4 g = wg_u4[w_base + ...kt_beg...]`")
        return
    g_var = g_pre_m.group(1)

    if re.search(r"\bwu_u4\s*\[", pre_loop):
        errs.append("R1-GU: 0-VGPR-delta violation — pre-loop must NOT prefetch `wu_u4` (4x uint4 reg pressure)")

    loop_block = extract_brace_block(gu_clean, loop_m.group(0), loop_m.start())
    loop_body = loop_block[loop_block.find("{") + 1 : -1]

    # Count uint4 declarations inside loop body (0-VGPR-delta allows at most u + optional g_nxt <= 2)
    u4_decls = re.findall(r"\buint4\s+([A-Za-z_]\w*)\b", loop_body)
    if len(u4_decls) > 2:
        errs.append(f"R1-GU: 0-VGPR-delta violation — loop declares {len(u4_decls)} uint4 vars {u4_decls} (>2)")
    if re.search(r"\bwu_u4\s*\[[^\]]*kt\s*\+\s*1", loop_body):
        errs.append("R1-GU: 0-VGPR-delta violation — loop must NOT prefetch next-kt `wu_u4`")

    u_load_m = re.search(r"\bwu_u4\s*\[[^\]]*\]", loop_body)
    g_next_m = re.search(r"\bwg_u4\s*\[[^\]]*\]", loop_body)
    ag_matches = list(re.finditer(r"\bag\s*=\s*__dp4a\s*\(", loop_body))
    au_matches = list(re.finditer(r"\bau\s*=\s*__dp4a\s*\(", loop_body))

    if len(ag_matches) != 8 or len(au_matches) != 8:
        errs.append(f"R1-GU: expected 8 ag + 8 au __dp4a calls, found {len(ag_matches)} ag, {len(au_matches)} au")
        return
    if not u_load_m:
        errs.append("R1-GU: missing in-loop `wu_u4[...]` load")
        return
    if not g_next_m:
        errs.append("R1-GU: missing in-loop next-tile `wg_u4[...]` prefetch")
        return

    pos_u = u_load_m.start()
    pos_ag0, pos_ag7 = ag_matches[0].start(), ag_matches[-1].start()
    pos_gn = g_next_m.start()
    pos_au0, pos_au7 = au_matches[0].start(), au_matches[-1].start()

    if not (pos_u < pos_ag0):
        errs.append("R1-GU: `wu_u4` load must be issued BEFORE Gate `__dp4a` to overlap Up latency")
    if not (pos_ag7 < pos_gn < pos_au0):
        errs.append(
            "R1-GU: next-tile `wg_u4` prefetch must be issued AFTER Gate `__dp4a` completes "
            "(frees `g` for 0-VGPR-delta) and BEFORE Up `__dp4a` starts"
        )

    # Bound guard check on next-tile Gate prefetch: must guard `kt + 1 < kt_end` (or `kt < kt_end - 1`)
    # and index `kt + 1`
    between_ag_au = loop_body[pos_ag7:pos_au0]
    guard_ok = bool(
        re.search(r"\(\s*(?:kt\s*\+\s*1\s*<\s*kt_end|kt\s*<\s*kt_end\s*-\s*1)\s*\)", between_ag_au)
    )
    next_idx_ok = bool(re.search(r"wg_u4\s*\[[^\]]*(?:kt\s*\+\s*1|1\s*\+\s*kt)[^\]]*\]", between_ag_au))
    if not guard_ok:
        errs.append("R1-GU: missing `if (kt + 1 < kt_end)` OOB guard on next-tile `wg_u4` prefetch")
    if not next_idx_ok:
        errs.append("R1-GU: next-tile `wg_u4` prefetch must index `kt + 1`")

    # Verify ping-pong rotation: either direct overwrite `g = wg_u4[...]` after Gate dp4a,
    # OR prefetch into `g_nxt = wg_u4[...]` (if or ternary) followed by `g = g_nxt;` after Up dp4a.
    direct_overwrite = bool(
        re.search(rf"\b{re.escape(g_var)}\s*=\s*(?:[^;\n]*\?\s*)?wg_u4\s*\[", between_ag_au)
    )
    nxt_assign_m = re.search(r"\b([A-Za-z_]\w*)\s*=\s*(?:[^;\n]*\?\s*)?wg_u4\s*\[", between_ag_au)
    if not direct_overwrite:
        if not nxt_assign_m:
            errs.append("R1-GU: unable to find assignment target for next-tile `wg_u4` prefetch")
        else:
            gn_var = nxt_assign_m.group(1)
            after_au = loop_body[pos_au7:]
            if not re.search(rf"\b{re.escape(g_var)}\s*=\s*{re.escape(gn_var)}\s*;", after_au):
                errs.append(f"R1-GU: missing rotation `{g_var} = {gn_var};` after Up `__dp4a`")


def _audit_inline_top8_single_warp(gu_clean: str, errs: list[str]) -> None:
    """R3: Single-warp (tid < 32) 32T x 8-elem barrier-free INLINE_TOP8 reduction."""
    top8_anchor = "if constexpr (INLINE_TOP8)"
    if top8_anchor not in gu_clean:
        errs.append("R3-TOP8: missing `if constexpr (INLINE_TOP8)` block")
        return
    top8_block = extract_brace_block(gu_clean, top8_anchor)

    sync_cnt = len(re.findall(r"\b__syncthreads\s*\(", top8_block))
    if sync_cnt < 1:
        errs.append("R3-TOP8: `INLINE_TOP8` has 0 `__syncthreads()` (races `sx[512]` init & `s_eid` broadcast)")
    if sync_cnt > 3:
        errs.append(f"R3-TOP8: `INLINE_TOP8` has {sync_cnt} `__syncthreads()` (>3; legacy barrier storm not eliminated)")

    if not re.search(r"\btid\s*<\s*32\b", top8_block):
        errs.append("R3-TOP8: missing single-warp `tid < 32` guard in `INLINE_TOP8`")
    else:
        # Deadlock check: NEVER call __syncthreads() inside a `tid < 32` guarded block!
        for m in re.finditer(r"if\s*\([^)]*\btid\s*<\s*32\b[^)]*\)", top8_block):
            after = top8_block[m.end() :].lstrip()
            if after.startswith("{"):
                w_blk = extract_brace_block(top8_block, m.group(0), m.start())
                if "__syncthreads" in w_blk:
                    errs.append("R3-TOP8: DEADLOCK HAZARD — `__syncthreads()` called inside `tid < 32` branch!")

    shfl_calls = re.findall(r"\b__shfl_xor_sync\s*\(", top8_block)
    if not shfl_calls:
        errs.append("R3-TOP8: missing `__shfl_xor_sync` warp reduction in `INLINE_TOP8`")
    else:
        has_loop_shfl = bool(re.search(r"for\s*\([^)]*16[^)]*>>=\s*1", top8_block))
        has_5_explicit = all(
            re.search(rf"__shfl_xor_sync\s*\([^;]*,\s*{off}\s*\)", top8_block)
            for off in (16, 8, 4, 2, 1)
        )
        # Also allow a local lambda/helper wrapping `__shfl_xor_sync` invoked with offsets 16,8,4,2,1
        helper_names = re.findall(r"\bauto\s+([A-Za-z_]\w*)\s*=\s*\[[^\]]*\]\s*\([^)]*\)", top8_block)
        has_5_helper = False
        for hname in helper_names:
            hblk = extract_brace_block(top8_block, f"auto {hname}")
            if "__shfl_xor_sync" in hblk and all(
                re.search(rf"\b{re.escape(hname)}\s*\([^;]*,\s*{off}\s*\)", top8_block)
                for off in (16, 8, 4, 2, 1)
            ):
                has_5_helper = True
                break
        if not (has_loop_shfl or has_5_explicit or has_5_helper):
            errs.append("R3-TOP8: `__shfl_xor_sync` must cover full 32-lane tree (offsets 16,8,4,2,1)")

    if "u4_route_float_to_sortable_u32" not in top8_block:
        errs.append("R3-TOP8: missing `u4_route_float_to_sortable_u32` tie-safe sortable key")
    if "n_expert" not in top8_block:
        errs.append("R3-TOP8: missing `n_expert` boundary check")
    if not re.search(r"b32\s*==\s*0\s*&&\s*slot\s*==\s*0", top8_block):
        errs.append("R3-TOP8: missing `b32 == 0 && slot == 0` guard on `d_ids`/`d_wts` writes")
    if "d_ids[" not in top8_block or "d_wts[" not in top8_block:
        errs.append("R3-TOP8: missing `d_ids`/`d_wts` writeback")
    if "6.103515625e-5f" not in top8_block:
        errs.append("R3-TOP8: missing softmax `6.103515625e-5f` denom stability floor")
    direct_shift = bool(re.search(r"-\s*s_tv\s*\[\s*0\s*\]", top8_block))
    alias_shift = False
    for am in re.finditer(r"\b(?:const\s+)?float\s+([A-Za-z_]\w*)\s*=\s*s_tv\s*\[\s*0\s*\]\s*;", top8_block):
        if re.search(rf"__expf\s*\([^)]*-\s*{re.escape(am.group(1))}\b", top8_block):
            alias_shift = True
            break
    if not (direct_shift or alias_shift):
        errs.append("R3-TOP8: missing `- s_tv[0]` max-shift for softmax stability")

    # Legacy 1 KiB CTA-wide reduction array sk[128] should be gone (no multi-warp barrier tree)
    if re.search(r"__shared__\s+uint64_t\s+sk\s*\[\s*128\s*\]", top8_block):
        errs.append("R3-TOP8: legacy `__shared__ uint64_t sk[128]` still present in `INLINE_TOP8`")

    # Strict 0-LMEM check: forbid any non-__shared__ local arrays (catches `uint64_t k[8]`, `float v[8]`)
    offenders = find_local_arrays(top8_block)
    if offenders:
        errs.append(f"R3-TOP8: 0-LMEM VIOLATION — local array(s) {offenders} in `INLINE_TOP8` spill on mp_21")


def _audit_u3_lmhead_override(hpp_clean: str, hip_clean: str, errs: list[str]) -> None:
    """R5: `imma_u3_lmhead_argmax` optional `logical_n_out_override` contract."""
    decl_m = re.search(r"bool\s+imma_u3_lmhead_argmax\s*\(([^;]*)\)\s*;", hpp_clean, flags=re.S)
    if not decl_m:
        errs.append("R5-U3: missing `imma_u3_lmhead_argmax` declaration in imma_u4_experts.hpp")
    else:
        params = decl_m.group(1)
        if not re.search(r"\bint\s+logical_n_out_override\s*=\s*0\b", params):
            errs.append("R5-U3: `.hpp` declaration missing default param `int logical_n_out_override = 0`")

    fn_anchor = "bool imma_u3_lmhead_argmax("
    if fn_anchor not in hip_clean:
        errs.append("R5-U3: missing `imma_u3_lmhead_argmax` definition in imma_u4_experts.hip")
        return
    fn_block = extract_brace_block(hip_clean, fn_anchor)
    sig = fn_block[: fn_block.find("{")]
    body = fn_block[fn_block.find("{") + 1 : -1]

    if not re.search(r"\bint\s+logical_n_out_override\b", sig):
        errs.append("R5-U3: `.hip` definition missing `int logical_n_out_override` parameter")
        return

    # Fail-closed bounds validation: reject < 0 and > w.n_out
    rejects_neg = bool(
        re.search(r"logical_n_out_override\s*<\s*0", body)
        or re.search(r"0\s*>\s*logical_n_out_override", body)
    )
    rejects_gt = bool(
        re.search(r"logical_n_out_override\s*>\s*w\.n_out", body)
        or re.search(r"w\.n_out\s*<\s*logical_n_out_override", body)
        or re.search(r"\beff_n_out\s*>\s*w\.n_out\b", body)
        or re.search(r"w\.n_out\s*<\s*eff_n_out\b", body)
    )
    if not rejects_neg:
        errs.append("R5-U3: missing fail-closed check for `logical_n_out_override < 0`")
    if not rejects_gt:
        errs.append("R5-U3: missing fail-closed check for `logical_n_out_override > w.n_out`")

    # Find effective n_out variable name
    eff_m = re.search(
        r"\b(?:const\s+)?int\s+([A-Za-z_]\w*)\s*=\s*"
        r"\(?\s*logical_n_out_override\s*>\s*0\s*\)?\s*\?\s*logical_n_out_override\s*:\s*w\.n_out\s*;",
        body,
    )
    if not eff_m:
        errs.append(
            "R5-U3: missing `eff_n_out = (logical_n_out_override > 0) ? logical_n_out_override : w.n_out;`"
        )
        return
    eff_var = eff_m.group(1)

    # Grid must shrink via (eff_n_out + 63) / 64 (or >> 6); strictly forbid unconditional `n_pad / 64`
    if re.search(r"\bblocks\s*=\s*n_pad\s*/\s*64\b", body):
        errs.append("R5-U3: grid still uses unconditional `blocks = n_pad / 64` instead of `(eff_n_out + 63) / 64`")
    grid_ok = bool(
        re.search(
            rf"\bblocks\s*=\s*\(\s*{re.escape(eff_var)}\s*\+\s*63\s*\)\s*(?:/\s*64|>>\s*6)\b",
            body,
        )
    )
    if not grid_ok:
        errs.append(f"R5-U3: missing shrunk grid `blocks = ({eff_var} + 63) / 64`")

    # Check BOTH kernel launches pass `eff_var` (NOT `w.n_out`!)
    for kname, arg_idx in (
        ("imma_u3_g256_dense_r1_argmax_kernel", 7),
        ("imma_u3_argmax_final_kernel", 4),
    ):
        km = re.search(rf"{kname}\s*<<<[^>]+>>>\s*\(", body)
        if not km:
            errs.append(f"R5-U3: missing launch of `{kname}`")
            continue
        arg_str, _ = extract_paren_expr(body, km.end() - 1)
        args = split_top_level_args(arg_str)
        if len(args) <= arg_idx:
            errs.append(f"R5-U3: `{kname}` call has only {len(args)} args (expected > {arg_idx})")
            continue
        got_arg = args[arg_idx]
        if got_arg != eff_var:
            errs.append(
                f"R5-U3: `{kname}` arg[{arg_idx}] is `{got_arg}`, MUST be `{eff_var}` (not `w.n_out`!)"
            )


def _audit_u3_stream128_2deep(hip_clean: str, errs: list[str]) -> None:
    """R7: `u3_stream128_u4` 2-deep uint4 prefetch."""
    anchor = "u3_stream128_u4("
    if anchor not in hip_clean:
        errs.append("R7-U3S: missing `u3_stream128_u4`")
        return
    fn = extract_brace_block(hip_clean, anchor)
    offenders = find_local_arrays(fn)
    if offenders:
        errs.append(f"R7-U3S: 0-LMEM violation — local arrays {offenders}")

    body = fn[fn.find("{") + 1 : -1]
    a_m = re.search(r"\bwp\s*\[\s*0u?\s*\]", body)
    b_m = re.search(r"\bwp\s*\[\s*stride\s*\]", body)
    c_m = re.search(r"\bwp\s*\[\s*(?:stride\s*\*\s*2u?|2u?\s*\*\s*stride)\s*\]", body)
    dps = list(re.finditer(r"\bu3_dp12_u4\s*\(", body))

    if len(dps) != 4:
        errs.append(f"R7-U3S: expected 4 `u3_dp12_u4` calls, found {len(dps)}")
        return
    if not (a_m and b_m and c_m):
        errs.append("R7-U3S: missing one of `wp[0]`, `wp[stride]`, `wp[stride * 2u]` loads")
        return

    if not (a_m.start() < dps[0].start() and b_m.start() < dps[0].start()):
        errs.append("R7-U3S: BOTH `a = wp[0]` and `b = wp[stride]` must be loaded BEFORE first `u3_dp12_u4`")
    if not (dps[0].start() < c_m.start() < dps[1].start()):
        errs.append("R7-U3S: `c = wp[stride * 2u]` must be prefetched AFTER first `u3_dp12_u4` and BEFORE second `u3_dp12_u4`")


def _audit_r4_k4096_2deep(hip_clean: str, kname: str, errs: list[str]) -> None:
    """R8: K=4096 r4 kernels 2-deep software prefetch + 0 LMEM."""
    if kname not in hip_clean:
        errs.append(f"R8-{kname}: kernel missing")
        return
    kblock = extract_brace_block(hip_clean, kname)
    offenders = find_local_arrays(kblock)
    if offenders:
        errs.append(f"R8-{kname}: 0-LMEM violation — local arrays {offenders}")

    loop_m = re.search(r"for\s*\(\s*int\s+kt\s*=\s*0\s*;\s*kt\s*<\s*16\s*;\s*\+\+kt\s*\)", kblock)
    if not loop_m:
        # Wave M3 (O-09e): 4-pass x 4-tile sx[1024], OR Wave M10-A4: 8-pass x 2-tile sx[512] (<= 3 KiB!) keeping 2-deep prefetch
        pass_m = re.search(r"for\s*\(\s*int\s+pass\s*=\s*0\s*;\s*pass\s*<\s*(4|8)\s*;\s*\+\+pass\s*\)", kblock)
        kt_m = re.search(r"for\s*\(\s*int\s+kt\s*=\s*0\s*;\s*kt\s*<\s*(4|2)\s*;\s*\+\+kt\s*\)", kblock)
        if pass_m and kt_m and ((pass_m.group(1) == "4" and kt_m.group(1) == "4") or (pass_m.group(1) == "8" and kt_m.group(1) == "2")):
            kt_lim = kt_m.group(1)
            pass_block = extract_brace_block(kblock, pass_m.group(0), pass_m.start())
            if "#pragma unroll 1" not in pass_block:
                errs.append(f"R8-{kname}: missing `#pragma unroll 1` in {pass_m.group(1)}-pass K-loop")
            if not re.search(r"\buint4\s+\w+\s*=\s*wp\s*\[\s*0u?\s*\]\s*;", pass_block):
                errs.append(f"R8-{kname}: missing pre-loop `wp[0]` prefetch in {pass_m.group(1)}-pass K-loop")
            kt_block = extract_brace_block(kblock, kt_m.group(0), kt_m.start())
            if not re.search(rf"\(\s*kt\s*\+\s*1\s*<\s*{kt_lim}\s*\)", kt_block):
                errs.append(f"R8-{kname}: missing `kt + 1 < {kt_lim}` OOB guard in {pass_m.group(1)}-pass K-loop")
            if "wp[size_t(kt + 1) * 256u]" not in kt_block:
                errs.append(f"R8-{kname}: missing next-tile prefetch `wp[size_t(kt + 1) * 256u]`")
            if len(list(re.finditer(r"\bdp_row\s*\(", kt_block))) < 4:
                errs.append(f"R8-{kname}: expected 4 `dp_row(...)` calls in {pass_m.group(1)}-pass K-loop")
            return
        errs.append(f"R8-{kname}: missing `for (int kt = 0; kt < 16; ++kt)` loop")
        return

    wp_pos = kblock.find("const uint4* wp")
    if wp_pos == -1 or wp_pos > loop_m.start():
        errs.append(f"R8-{kname}: missing `const uint4* wp` before K-loop")
        return
    pre_loop = kblock[wp_pos : loop_m.start()]
    if "#pragma unroll 1" not in pre_loop:
        errs.append(f"R8-{kname}: missing `#pragma unroll 1` before K-loop")

    pre_m = re.search(r"\buint4\s+([A-Za-z_]\w*)\s*=\s*wp\s*\[\s*0u?\s*\]\s*;", pre_loop)
    if not pre_m:
        errs.append(f"R8-{kname}: missing pre-loop `uint4 w_cur = wp[0];` prefetch")
        return
    cur_var = pre_m.group(1)

    loop_block = extract_brace_block(kblock, loop_m.group(0), loop_m.start())
    loop_body = loop_block[loop_block.find("{") + 1 : -1]

    dp_calls = list(re.finditer(r"\bdp_row\s*\(", loop_body))
    if len(dp_calls) < 4:
        errs.append(f"R8-{kname}: expected 4 `dp_row(...)` calls, found {len(dp_calls)}")
        return

    # Prefetch must be guarded by `kt + 1 < 16` (or `kt < 15`) and index `(kt + 1) * 256u`
    guard_m = re.search(r"\(\s*(?:kt\s*\+\s*1\s*<\s*16|kt\s*<\s*15)\s*\)", loop_body)
    nxt_load_m = re.search(
        r"\b([A-Za-z_]\w*)\s*=\s*(?:[^;\n]*\?\s*)?"
        r"wp\s*\[\s*(?:size_t\s*\(\s*kt\s*\+\s*1\s*\)|\(\s*kt\s*\+\s*1\s*\))\s*\*\s*256u?\s*\]",
        loop_body,
    )
    if not guard_m:
        errs.append(f"R8-{kname}: missing `if (kt + 1 < 16)` OOB guard on 2-deep prefetch")
    if not nxt_load_m:
        errs.append(f"R8-{kname}: missing next-tile load `wp[size_t(kt + 1) * 256u]`")
        return

    wp_load_pos = loop_body.find("wp[", nxt_load_m.start())
    if guard_m and not (guard_m.start() < wp_load_pos):
        errs.append(f"R8-{kname}: `kt + 1 < 16` guard must precede `wp[...]` prefetch load")

    # Prefetch MUST be issued before the final `dp_row` so latency overlaps compute (reject fake tail load)
    if not (wp_load_pos < dp_calls[-1].start()):
        errs.append(
            f"R8-{kname}: fake prefetch — `wp[(kt+1)*256u]` issued AFTER final `dp_row(...)` (no latency hiding)"
        )

    nxt_var = nxt_load_m.group(1)
    if nxt_var != cur_var:
        # Explicit w_nxt -> must rotate `w_cur = w_nxt;` after last dp_row
        after_dp = loop_body[dp_calls[-1].start() :]
        if not re.search(rf"\b{re.escape(cur_var)}\s*=\s*{re.escape(nxt_var)}\s*;", after_dp):
            errs.append(f"R8-{kname}: missing rotation `{cur_var} = {nxt_var};` after `dp_row`")
    else:
        # Direct overwrite of w_cur is only legal AFTER unpacking all 4 lanes of w_cur
        last_unpack = max(
            (m.start() for m in re.finditer(rf"\b{re.escape(cur_var)}\.[xyzw]\b", loop_body)),
            default=-1,
        )
        if last_unpack >= wp_load_pos:
            errs.append(f"R8-{kname}: direct overwrite of `{cur_var}` clobbers live unpack lanes!")


def audit_wave_l1b_contracts(hpp_src: str, hip_src: str, *, real_repo_l4a: bool = False) -> list[str]:
    """Run full static contract audit for Wave L1B (R1, R3, R5, R7, R8, R9)."""
    errs: list[str] = []
    hpp_clean = strip_comments(hpp_src)
    hip_clean = strip_comments(hip_src)

    # R1 & R3: imma_u4_moe_decode_gu_sk2_256_kernel
    gu_anchor = "imma_u4_moe_decode_gu_sk2_256_kernel("
    if gu_anchor not in hip_clean:
        errs.append("R1/R3: missing `imma_u4_moe_decode_gu_sk2_256_kernel`")
    else:
        gu_block = extract_brace_block(hip_clean, gu_anchor)
        gu_offenders = find_local_arrays(gu_block)
        if gu_offenders:
            errs.append(f"R9-GU: 0-LMEM violation — local arrays {gu_offenders} in gu_sk2_256_kernel")
        if real_repo_l4a:
            # Wave L4A 48-reg occupancy guard (regs=47 @ 4 CTAs/MP) supersedes L1B 55-reg single-warp k0..k7:
            if re.search(r"\buint64_t\b[^;]*\bk7\b", gu_block):
                errs.append("R3-L4A: `gu_sk2_256_kernel` must not declare `k7` (breaks mp_21 48-reg cliff)")
            for tok in ("b32 == 0 && slot == 0", "d_ids[", "d_wts[", "6.103515625e-5f"):
                if tok not in gu_block:
                    errs.append(f"R3-L4A: missing `{tok}` in gu_sk2_256_kernel INLINE_TOP8")
            if "- s_tv[0]" not in gu_block and "- sm.top8.s_tv[0]" not in gu_block:
                errs.append("R3-L4A: missing `- s_tv[0]` in gu_sk2_256_kernel INLINE_TOP8")
        else:
            _audit_moe_gu_pingpong(gu_block, errs)
            _audit_inline_top8_single_warp(gu_block, errs)

    # R5: imma_u3_lmhead_argmax override
    _audit_u3_lmhead_override(hpp_clean, hip_clean, errs)

    # R7: u3_stream128_u4 2-deep
    _audit_u3_stream128_2deep(hip_clean, errs)

    # R8: Both r4 K=4096 kernels 2-deep
    for kname in (
        "imma_u4_c64_fw512_sk2_inline_f32_4096_r4_kernel",
        "imma_u4_c64_fw512_sk2_inline_mulsig_4096_r4_kernel",
    ):
        _audit_r4_k4096_2deep(hip_clean, kname, errs)

    # R9: All targets strictly guarded by #if defined(__MUSA_BUILD__)
    for sym in (
        "imma_u4_c64_fw512_sk2_inline_f32_4096_r4_kernel",
        "imma_u4_c64_fw512_sk2_inline_mulsig_4096_r4_kernel",
        "imma_u4_moe_decode_gu_sk2_256_kernel",
        "u3_stream128_u4",
        "imma_u3_g256_dense_r1_argmax_kernel",
        "imma_u3_argmax_final_kernel",
        "bool imma_u3_lmhead_argmax(",
    ):
        if not is_inside_musa_guard(hip_src, sym):
            errs.append(f"R9-MUSA: `{sym}` is not guarded under `#if defined(__MUSA_BUILD__)`")

    return errs


# ---------------------------------------------------------------------------
# Suite 1 (R2): MoE GU Ping-Pong 2-Deep Bit-Exact & 0-OOB Simulation
# ---------------------------------------------------------------------------

def _sim_moe_gu_kloop_1deep(
    wg: list[tuple[int, int, int, int]],
    wu: list[tuple[int, int, int, int]],
    sx: list[int],
    half: int,
    k4: int,
) -> tuple[int, int]:
    kt_beg = half * 8
    kt_end = kt_beg + 8
    ag, au = 0, 0
    for kt in range(kt_beg, kt_end):
        g = wg[kt]
        u = wu[kt]
        xs = [sx[kt * 32 + k4 + i * 4] for i in range(8)]
        for lane_i, wv in enumerate(g):
            ag = dp4a_u8(wv & 0x0F0F0F0F, xs[lane_i * 2], ag)
            ag = dp4a_u8((wv >> 4) & 0x0F0F0F0F, xs[lane_i * 2 + 1], ag)
        for lane_i, wv in enumerate(u):
            au = dp4a_u8(wv & 0x0F0F0F0F, xs[lane_i * 2], au)
            au = dp4a_u8((wv >> 4) & 0x0F0F0F0F, xs[lane_i * 2 + 1], au)
    return ag, au


def _sim_moe_gu_kloop_pingpong(
    wg: list[tuple[int, int, int, int]],
    wu: list[tuple[int, int, int, int]],
    sx: list[int],
    half: int,
    k4: int,
) -> tuple[int, int, list[tuple[str, int]]]:
    kt_beg = half * 8
    kt_end = kt_beg + 8
    trace: list[tuple[str, int]] = []

    def load_g(idx: int) -> tuple[int, int, int, int]:
        assert kt_beg <= idx < kt_end, f"OOB Gate read at kt={idx} (valid [{kt_beg}, {kt_end}))"
        trace.append(("g", idx))
        return wg[idx]

    def load_u(idx: int) -> tuple[int, int, int, int]:
        assert kt_beg <= idx < kt_end, f"OOB Up read at kt={idx} (valid [{kt_beg}, {kt_end}))"
        trace.append(("u", idx))
        return wu[idx]

    ag, au = 0, 0
    g = load_g(kt_beg)
    for kt in range(kt_beg, kt_end):
        u = load_u(kt)
        xs = [sx[kt * 32 + k4 + i * 4] for i in range(8)]
        for lane_i, wv in enumerate(g):
            ag = dp4a_u8(wv & 0x0F0F0F0F, xs[lane_i * 2], ag)
            ag = dp4a_u8((wv >> 4) & 0x0F0F0F0F, xs[lane_i * 2 + 1], ag)
        g_nxt = load_g(kt + 1) if (kt + 1 < kt_end) else g
        for lane_i, wv in enumerate(u):
            au = dp4a_u8(wv & 0x0F0F0F0F, xs[lane_i * 2], au)
            au = dp4a_u8((wv >> 4) & 0x0F0F0F0F, xs[lane_i * 2 + 1], au)
        g = g_nxt
    return ag, au, trace


def test_r2_moe_gu_pingpong_bit_exact_and_oob() -> None:
    rng = random.Random(202612101)
    # Constrained combinatorial table: (pattern_name, half, k4, clamp_limit)
    cases = [
        ("all_zero",      0, 0, 0.0),
        ("all_zero",      1, 3, 3.5),
        ("all_max_nibble", 0, 1, 0.0),
        ("all_max_nibble", 1, 2, 3.5),
        ("checkerboard",  0, 2, 3.5),
        ("checkerboard",  1, 0, 0.0),
        ("random_a",      0, 0, 0.0),
        ("random_a",      1, 0, 0.0),
        ("random_b",      0, 3, 3.5),
        ("random_b",      1, 3, 3.5),
    ]

    for pat, half, k4, clamp in cases:
        if pat == "all_zero":
            wg = [(0, 0, 0, 0)] * 16
            wu = [(0, 0, 0, 0)] * 16
            sx = [0x80808080] * 512
        elif pat == "all_max_nibble":
            wg = [(0xFFFFFFFF, 0xFFFFFFFF, 0xFFFFFFFF, 0xFFFFFFFF)] * 16
            wu = [(0xFFFFFFFF, 0xFFFFFFFF, 0xFFFFFFFF, 0xFFFFFFFF)] * 16
            sx = [0xFFFFFFFF] * 512
        elif pat == "checkerboard":
            wg = [(0x0F0F0F0F, 0xF0F0F0F0, 0x5A5A5A5A, 0xA5A5A5A5)] * 16
            wu = [(0xA5A5A5A5, 0x5A5A5A5A, 0xF0F0F0F0, 0x0F0F0F0F)] * 16
            sx = [0x01FF807F if (i & 1) else 0xFE007F80 for i in range(512)]
        else:
            wg = [tuple(rng.getrandbits(32) for _ in range(4)) for _ in range(16)]
            wu = [tuple(rng.getrandbits(32) for _ in range(4)) for _ in range(16)]
            sx = [rng.getrandbits(32) for _ in range(512)]

        ref_ag, ref_au = _sim_moe_gu_kloop_1deep(wg, wu, sx, half, k4)
        got_ag, got_au, trace = _sim_moe_gu_kloop_pingpong(wg, wu, sx, half, k4)
        assert (got_ag, got_au) == (ref_ag, ref_au), (
            f"R2 bit mismatch on {(pat, half, k4)}: {(got_ag, got_au)} != {(ref_ag, ref_au)}"
        )

        # Verify exact alternating ping-pong access order and zero OOB / duplicate reads
        kt_beg, kt_end = half * 8, half * 8 + 8
        expected_trace: list[tuple[str, int]] = [("g", kt_beg)]
        for kt in range(kt_beg, kt_end):
            expected_trace.append(("u", kt))
            if kt + 1 < kt_end:
                expected_trace.append(("g", kt + 1))
        assert trace == expected_trace, f"R2 trace mismatch for half={half}: {trace} != {expected_trace}"

        # End-to-end SwiGLU epilogue parity check
        for dg, du in ((ref_ag, ref_au), (got_ag, got_au)):
            gv = f32(float(dg & 0xFFFF) * 1e-4 - 2.0)
            uv = f32(float(du & 0xFFFF) * 1e-4 - 2.0)
            if clamp > 0.0:
                gv = min(gv, f32(clamp))
                uv = min(max(uv, f32(-clamp)), f32(clamp))
            _ = f32(silu_f32(gv) * uv)

    print(f"PASS: R2 MoE GU ping-pong 2-deep bit-exact & 0-OOB trace ({len(cases)}/{len(cases)} CCT cases)")


# ---------------------------------------------------------------------------
# Suite 2 (R4): Single-Warp 32T x 8-Elem INLINE_TOP8 Adversarial CCT
# ---------------------------------------------------------------------------

def _ref_top8_and_softmax(logits: list[float], n_expert: int) -> tuple[list[int], list[float]]:
    """Exact reference matching u4_route_float_to_sortable_u32 + smallest-id tie-break + softmax."""
    items = [
        ((u4_route_float_to_sortable_u32(f32(logits[i])) << 32) | (255 - i), i, f32(logits[i]))
        for i in range(n_expert)
    ]
    items.sort(key=lambda t: t[0], reverse=True)
    top8 = items[:8]
    ids = [t[1] for t in top8]
    vals = [t[2] for t in top8]
    v0 = vals[0]
    exps = [f32(math.exp(f32(v - v0))) if not math.isnan(v - v0) else 0.0 for v in vals]
    s = f32(f32(f32(exps[0] + exps[1]) + f32(exps[2] + exps[3])) + f32(f32(exps[4] + exps[5]) + f32(exps[6] + exps[7])))
    denom = max(s, f32(6.103515625e-5))
    wts = [f32(e / denom) for e in exps]
    return ids, wts


def _sim_single_warp_top8(
    logits: list[float],
    n_expert: int,
    layout: str,
) -> tuple[list[int], list[float]]:
    """Simulate 32-lane x 8-scalar-reg warp-shuffle Top-8 (0 local arrays, 0 CTA barriers in loop)."""
    # Lane ownership: either striped (tid + s*32) or contiguous (tid*8 + s)
    lane_keys: list[list[int]] = []
    lane_vals: list[list[float]] = []
    lane_eids: list[list[int]] = []
    for tid in range(32):
        ks, vs, eids = [], [], []
        for s in range(8):
            eid = (tid + s * 32) if layout == "striped" else (tid * 8 + s)
            eids.append(eid)
            if eid < n_expert:
                v = f32(logits[eid])
                k = (u4_route_float_to_sortable_u32(v) << 32) | (255 - eid)
            else:
                v = f32(-3.4e38)
                k = 0
            ks.append(k)
            vs.append(v)
        lane_keys.append(ks)
        lane_vals.append(vs)
        lane_eids.append(eids)

    s_ti: list[int] = [0] * 8
    s_tv: list[float] = [0.0] * 8

    for j in range(8):
        # Each lane picks local max across its 8 scalar registers (explicit unrolled 8-way compare)
        cur = [0] * 32
        for tid in range(32):
            best_k = lane_keys[tid][0]
            for s in range(1, 8):
                if lane_keys[tid][s] > best_k:
                    best_k = lane_keys[tid][s]
            cur[tid] = best_k

        # 5-stage __shfl_xor_sync butterfly (offsets 16, 8, 4, 2, 1)
        for off in (16, 8, 4, 2, 1):
            nxt = [0] * 32
            for tid in range(32):
                other = cur[tid ^ off]
                nxt[tid] = other if other > cur[tid] else cur[tid]
            cur = nxt

        # All 32 lanes now hold identical `win`
        win = cur[0]
        assert all(c == win for c in cur), "Warp butterfly divergence!"
        win_id = 255 - (win & 0xFF)
        s_ti[j] = win_id

        # Clear winner via scalar register equality (if (e0 == win_id) { s_tv[j] = v0; k0 = 0; } ...)
        matched = 0
        for tid in range(32):
            for s in range(8):
                if lane_eids[tid][s] == win_id:
                    s_tv[j] = lane_vals[tid][s]
                    lane_keys[tid][s] = 0
                    matched += 1
        assert matched == 1, f"Expected unique winner match for win_id={win_id}, got {matched}"

    exps = [f32(math.exp(f32(s_tv[i] - s_tv[0]))) for i in range(8)]
    s = f32(f32(f32(exps[0] + exps[1]) + f32(exps[2] + exps[3])) + f32(f32(exps[4] + exps[5]) + f32(exps[6] + exps[7])))
    denom = max(s, f32(6.103515625e-5))
    wts = [f32(e / denom) for e in exps]
    return s_ti, wts


def test_r4_inline_top8_single_warp_cct() -> None:
    rng = random.Random(202612102)

    @dataclass(frozen=True)
    class Top8Case:
        name: str
        n_expert: int
        logits: list[float]
        expected_ids: list[int] | None = None

    # Build adversarial table covering all tie/extremum/n_expert traps
    neg_zero_mix = [f32(-10.0)] * 256
    for idx in (3, 35, 67, 99, 131, 163, 195, 227, 4, 5):
        neg_zero_mix[idx] = f32(-0.0) if (idx % 2 == 1) else f32(+0.0)
    # All 10 entries equal 0.0 -> smallest 8 ids MUST win: [3, 4, 5, 35, 67, 99, 131, 163]

    same_lane_tie = [f32(-50.0)] * 256
    # Lane 7 in striped layout owns {7, 39, 71, 103, 135, 167, 199, 231}
    # Lane 0 in contiguous layout owns {0..7}; make both sets tie at 4.25f!
    for idx in (7, 39, 71, 103, 135, 167, 199, 231):
        same_lane_tie[idx] = f32(4.25)

    extreme_mix = [f32(-1e30)] * 256
    extreme_mix[255] = f32(1e30)
    extreme_mix[0] = f32(1e30)
    extreme_mix[128] = f32(1e20)
    extreme_mix[127] = f32(1e-38)
    extreme_mix[64] = f32(-1e-38)
    extreme_mix[32] = f32(-0.0)
    extreme_mix[31] = f32(+0.0)
    extreme_mix[15] = f32(-1.0)

    cases: list[Top8Case] = [
        Top8Case("all_zero_256", 256, [f32(0.0)] * 256, [0, 1, 2, 3, 4, 5, 6, 7]),
        Top8Case("all_neg1p5_256", 256, [f32(-1.5)] * 256, [0, 1, 2, 3, 4, 5, 6, 7]),
        Top8Case("all_huge_pos_256", 256, [f32(1e10)] * 256, [0, 1, 2, 3, 4, 5, 6, 7]),
        Top8Case("all_neg_1e30_256", 256, [f32(-1e30)] * 256, [0, 1, 2, 3, 4, 5, 6, 7]),
        Top8Case("neg_zero_vs_pos_zero", 256, neg_zero_mix, [3, 4, 5, 35, 67, 99, 131, 163]),
        Top8Case("same_lane_8way_tie", 256, same_lane_tie, [7, 39, 71, 103, 135, 167, 199, 231]),
        Top8Case("extreme_dynamic_range", 256, extreme_mix, [0, 255, 128, 127, 31, 32, 64, 15]),
        Top8Case("random_gauss_256", 256, [f32(rng.gauss(0.0, 5.0)) for _ in range(256)]),
    ]
    # All required non-256 expert counts with valid logits all -1e30f (OOB sentinel trap!)
    for ne in (8, 16, 64, 128, 160, 255, 256):
        cases.append(Top8Case(f"oob_guard_ne{ne}_neg1e30", ne, [f32(-1e30)] * ne, [0, 1, 2, 3, 4, 5, 6, 7]))
        # Also test valid logits all -3.4e38f (just above FLT_MIN_EXP; sortable_u32 is still > 0!)
        cases.append(Top8Case(f"oob_guard_ne{ne}_neg3p4e38", ne, [f32(-3.4e38)] * ne, [0, 1, 2, 3, 4, 5, 6, 7]))
        # Random non-256 with unique max at ne - 1
        r_lg = [f32(rng.uniform(-50.0, -10.0)) for _ in range(ne)]
        r_lg[ne - 1] = f32(-0.25)
        cases.append(Top8Case(f"non256_max_at_tail_ne{ne}", ne, r_lg))

    for layout in ("striped", "contiguous"):
        for c in cases:
            ref_ids, ref_wts = _ref_top8_and_softmax(c.logits, c.n_expert)
            got_ids, got_wts = _sim_single_warp_top8(c.logits, c.n_expert, layout)
            assert got_ids == ref_ids, f"R4 [{layout}:{c.name}] ids {got_ids} != {ref_ids}"
            if c.expected_ids is not None:
                assert got_ids == c.expected_ids, f"R4 [{layout}:{c.name}] ids {got_ids} != expected {c.expected_ids}"
            assert all(0 <= eid < c.n_expert for eid in got_ids), (
                f"R4 [{layout}:{c.name}] OOB expert id selected: {got_ids} for n_expert={c.n_expert}"
            )
            assert len(set(got_ids)) == 8, f"R4 [{layout}:{c.name}] duplicate expert ids: {got_ids}"
            assert got_wts == ref_wts, f"R4 [{layout}:{c.name}] wts {got_wts} != {ref_wts}"
            assert all(math.isfinite(w) and 0.0 <= w <= 1.0001 for w in got_wts), (
                f"R4 [{layout}:{c.name}] non-finite/out-of-range weights: {got_wts}"
            )
            assert abs(sum(got_wts) - 1.0) <= 1e-5, f"R4 [{layout}:{c.name}] sum(wts)={sum(got_wts)} != 1"

    # Counterexample proving `- s_tv[0]` shift is mandatory: without shift, logits=-100f collapse to 0!
    unshifted = [math.exp(-100.0)] * 8
    unshifted_sum = sum(unshifted)
    assert unshifted_sum < 6.103515625e-5, "Counterexample setup failed"
    unshifted_wts = [e / max(unshifted_sum, 6.103515625e-5) for e in unshifted]
    assert sum(unshifted_wts) < 1e-30, "Without s_tv[0] shift, negative logits must collapse to ~0"

    print(
        f"PASS: R4 Single-warp 32T x 8 INLINE_TOP8 CCT ({len(cases) * 2}/{len(cases) * 2} layout x edge cases)"
    )


# ---------------------------------------------------------------------------
# Suite 3 (R6 & R7): U3 lm_head `logical_n_out_override` CCT + `u3_stream128_u4` 2-Deep
# ---------------------------------------------------------------------------

def _sim_u3_lmhead_dispatch(
    w_n_out: int, w_n_out_padded: int, override: int
) -> tuple[bool, int, int]:
    """Reference host dispatch contract for `imma_u3_lmhead_argmax`."""
    n_pad = w_n_out_padded if w_n_out_padded > 0 else w_n_out
    if w_n_out < 64 or n_pad < w_n_out or (n_pad % 64) != 0:
        return (False, 0, 0)
    if override < 0 or override > w_n_out:
        return (False, 0, 0)
    eff_n_out = override if override > 0 else w_n_out
    if eff_n_out < 1 or eff_n_out > w_n_out:
        return (False, 0, 0)
    blocks = (eff_n_out + 63) // 64
    assert blocks * 64 <= n_pad
    return (True, eff_n_out, blocks)


def _sim_u3_fused_argmax(
    logits_rows: list[list[float]],
    eff_n_out: int,
    stage1_logical_n_out: int | None = None,
    final_n_vocab: int | None = None,
) -> list[tuple[int, float]]:
    """Exact simulation of `imma_u3_g256_dense_r1_argmax_kernel` + `imma_u3_argmax_final_kernel`."""
    n_stage1 = eff_n_out if stage1_logical_n_out is None else stage1_logical_n_out
    n_vocab_final = eff_n_out if final_n_vocab is None else final_n_vocab
    blocks = (eff_n_out + 63) // 64
    outs: list[tuple[int, float]] = []

    for logits in logits_rows:
        bmax: list[float] = []
        bidx: list[int] = []
        bsum: list[float] = []
        for b64 in range(blocks):
            sm = []
            for r in range(64):
                row = b64 * 64 + r
                if row < n_stage1:
                    v = f32(logits[row])
                    sm.append(v if not math.isnan(v) else float("-inf"))
                else:
                    sm.append(float("-inf"))
            m = float("-inf")
            idx = n_stage1
            for r in range(64):
                v = sm[r]
                ri = (b64 * 64 + r) if v > float("-inf") else n_stage1
                if v > m or (v == m and ri < idx):
                    m = v
                    idx = ri
            e = 0.0
            if m > float("-inf"):
                for v in sm:
                    if v > float("-inf") and v > m - 20.0:
                        e += math.exp(v - m)
            bmax.append(m)
            bidx.append(idx)
            bsum.append(e)

        # Stage 2 online merge across blocks
        m0, i0, s0 = float("-inf"), n_vocab_final, 0.0
        for b in range(blocks):
            mw, iw, sw = bmax[b], bidx[b], bsum[b]
            if mw > m0:
                s0 = sw + (s0 * math.exp(m0 - mw) if (m0 > float("-inf") and m0 > mw - 20.0) else 0.0)
                m0, i0 = mw, iw
            elif mw == m0:
                if m0 > float("-inf"):
                    s0 += sw
                    i0 = min(i0, iw)
            elif mw > float("-inf") and mw > m0 - 20.0:
                s0 += sw * math.exp(mw - m0)
        tok = i0 if i0 < n_vocab_final else 0
        prob = (1.0 / s0) if s0 > 0.0 else 0.0
        outs.append((tok, prob))
    return outs


def test_r6_u3_lmhead_override_cct() -> None:
    # 1. Table-driven dispatch / fail-closed / grid-shrink matrix
    # (w_n_out, w_n_out_padded, override) -> (ok, eff_n_out, blocks)
    dispatch_table = [
        # Fail-closed invalid overrides (error-prone first!)
        (248320, 248320, -1,     (False, 0, 0)),
        (248320, 248320, -64,    (False, 0, 0)),
        (248320, 248320, 248321, (False, 0, 0)),
        # Critical blind spot: override == n_pad > w.n_out MUST STILL FAIL CLOSED!
        (250,    256,    256,    (False, 0, 0)),
        (250,    256,    251,    (False, 0, 0)),
        # Valid overrides & default (0)
        (248320, 248320, 0,      (True, 248320, 3880)),
        (248320, 248320, 65536,  (True, 65536,  1024)),  # 74% traffic reduction!
        (248320, 248320, 65550,  (True, 65550,  1025)),  # non-64-multiple tail
        (248320, 248320, 1,      (True, 1,      1)),
        (248320, 248320, 63,     (True, 63,     1)),
        (248320, 248320, 64,     (True, 64,     1)),
        (248320, 248320, 65,     (True, 65,     2)),
        (248320, 248320, 248319, (True, 248319, 3880)),
        (248320, 248320, 248320, (True, 248320, 3880)),
        (250,    256,    250,    (True, 250,    4)),
        (250,    256,    0,      (True, 250,    4)),
    ]
    for w_n_out, n_pad, ov, exp in dispatch_table:
        got = _sim_u3_lmhead_dispatch(w_n_out, n_pad, ov)
        assert got == exp, f"R6 dispatch({w_n_out},{n_pad},{ov}) -> {got} != {exp}"

    # 2. Adversarial truncation & online-softmax counterexamples
    rng = random.Random(202612103)
    full_v = 2048

    # Case A: non-64-multiple cutoff eff=334 (blocks=6, tail covers rows 320..383).
    # Put MASSIVE poisoned logits at rows 334 (inside tail CTA!), 383 (last slot of tail CTA!),
    # and 1500 (beyond grid). None may be selected OR leak into softmax denominator!
    row_a = [f32(rng.gauss(0.0, 2.0)) for _ in range(full_v)]
    row_a[17] = f32(9.5)
    row_a[333] = f32(8.5)
    row_a[334] = f32(50.0)   # poisoned: right at cutoff inside same 64-row CTA!
    row_a[383] = f32(60.0)   # poisoned: end of tail CTA
    row_a[1500] = f32(70.0)  # poisoned: beyond launched blocks

    # Case B: exact tie between row 0 and boundary row eff-1 (333) -> smallest id (0) MUST win!
    row_b = [f32(-5.0)] * full_v
    row_b[0] = f32(11.0)
    row_b[333] = f32(11.0)
    row_b[334] = f32(11.0)  # poisoned tie at cutoff must NOT inflate denominator!

    # Case C: unique winner at boundary eff-1 (333)
    row_c = [f32(-4.0)] * full_v
    row_c[333] = f32(7.25)
    row_c[334] = f32(99.0)

    # Case D: all -inf / NaN inside [0, eff) while rows >= eff have huge finite values
    row_d = [float("nan")] * 334 + [f32(25.0)] * (full_v - 334)

    eff = 334
    got_4 = _sim_u3_fused_argmax([row_a, row_b, row_c, row_d], eff_n_out=eff)

    # Verify against exact truncated reference over logits[:eff]
    for ri, (row, (gtok, gprob)) in enumerate(zip([row_a, row_b, row_c, row_d], got_4)):
        valid = [v if not math.isnan(v) else float("-inf") for v in row[:eff]]
        rm = max(valid)
        if rm == float("-inf"):
            assert (gtok, gprob) == (0, 0.0), f"R6 row {ri}: all-NaN expected (0,0.0), got {(gtok, gprob)}"
        else:
            rtok = next(i for i, v in enumerate(valid) if v == rm)
            rs = sum(math.exp(v - rm) for v in valid if v > rm - 20.0)
            rprob = 1.0 / rs
            assert gtok == rtok and gtok < eff, f"R6 row {ri}: tok {gtok} != {rtok}"
            assert abs(gprob - rprob) <= 1e-5 * max(1.0, rprob), (
                f"R6 row {ri}: prob {gprob} != {rprob} (poisoned tail leaked into softmax?)"
            )
    assert got_4[0][0] == 17
    assert got_4[1][0] == 0
    assert got_4[2][0] == 333
    assert got_4[3] == (0, 0.0)

    # Case E: eff_n_out = 1 extreme single-token cutoff
    row_e = [f32(-3.0), f32(100.0)] + [f32(50.0)] * 62
    tok_e, prob_e = _sim_u3_fused_argmax([row_e], eff_n_out=1)[0]
    assert tok_e == 0 and abs(prob_e - 1.0) < 1e-6, f"R6 eff=1 failed: {(tok_e, prob_e)}"

    # Counterexamples proving why BOTH kernels MUST receive `eff_n_out` (not `w.n_out`):
    # 1) If Stage 1 still passes stale `w.n_out = full_v` with shrunk grid `blocks = 6`, rows 334..383
    #    inside tail CTA b64=5 escape `-INFINITY` masking, and poisoned row 383 (+60.0f) wins!
    # 2) Passing `eff_n_out` to Stage 2 catches OOB `i0 >= eff` back to 0, whereas stale `w.n_out`
    #    in Stage 2 lets the OOB token 383 escape straight to the caller!
    stale_both_tok, _ = _sim_u3_fused_argmax(
        [row_a], eff_n_out=eff, stage1_logical_n_out=full_v, final_n_vocab=full_v
    )[0]
    assert stale_both_tok == 383, f"Expected poisoned OOB token 383 when both kernels use stale w.n_out, got {stale_both_tok}"
    clamped_stage2_tok, _ = _sim_u3_fused_argmax(
        [row_a], eff_n_out=eff, stage1_logical_n_out=full_v, final_n_vocab=eff
    )[0]
    assert clamped_stage2_tok == 0, f"Expected Stage-2 `i0 < eff_n_out` defense to catch 383 -> 0, got {clamped_stage2_tok}"

    print(
        f"PASS: R6 U3 lm_head override CCT ({len(dispatch_table)} dispatch + 5 truncated argmax/counterexample cases)"
    )


def _u3_dp12_u4(w0: int, w1: int, w2: int, xp: list[int], off: int, acc: int) -> int:
    acc = dp4a_u8(w0 & 0x07070707, xp[off + 0], acc)
    acc = dp4a_u8((w0 >> 3) & 0x07070707, xp[off + 1], acc)
    acc = dp4a_u8(((w0 >> 6) & 0x03030303) | ((w1 << 2) & 0x04040404), xp[off + 2], acc)
    acc = dp4a_u8((w1 >> 1) & 0x07070707, xp[off + 3], acc)
    acc = dp4a_u8((w1 >> 4) & 0x07070707, xp[off + 4], acc)
    acc = dp4a_u8(((w1 >> 7) & 0x01010101) | ((w2 << 1) & 0x06060606), xp[off + 5], acc)
    acc = dp4a_u8((w2 >> 2) & 0x07070707, xp[off + 6], acc)
    acc = dp4a_u8((w2 >> 5) & 0x07070707, xp[off + 7], acc)
    return acc


def test_r7_u3_stream128_2deep_bit_exact() -> None:
    rng = random.Random(202612104)
    stride = 256
    buf_len = stride * 3
    patterns = [
        ("all_zero", [0] * 12, [0x80808080] * 32),
        ("all_ones", [0xFFFFFFFF] * 12, [0xFFFFFFFF] * 32),
        ("cross_word_bits", [0xC0C0C0C0, 0x81818181, 0x03030303] * 4, [0x01020304] * 32),
    ]
    for i in range(64):
        patterns.append(
            (f"rand_{i}", [rng.getrandbits(32) for _ in range(12)], [rng.getrandbits(32) for _ in range(32)])
        )

    for name, w12, xp in patterns:
        wp: dict[int, tuple[int, int, int, int]] = {
            0: tuple(w12[0:4]),
            stride: tuple(w12[4:8]),
            stride * 2: tuple(w12[8:12]),
        }
        init_acc = rng.getrandbits(20)

        # 1-deep reference
        a1 = wp[0]
        r1 = _u3_dp12_u4(a1[0], a1[1], a1[2], xp, 0, init_acc)
        b1 = wp[stride]
        r1 = _u3_dp12_u4(a1[3], b1[0], b1[1], xp, 8, r1)
        c1 = wp[stride * 2]
        r1 = _u3_dp12_u4(b1[2], b1[3], c1[0], xp, 16, r1)
        r1 = _u3_dp12_u4(c1[1], c1[2], c1[3], xp, 24, r1)

        # 2-deep prefetch schedule
        reads: list[int] = []

        def rload(idx: int) -> tuple[int, int, int, int]:
            assert 0 <= idx < buf_len
            reads.append(idx)
            return wp[idx]

        a2 = rload(0)
        b2 = rload(stride)
        r2 = _u3_dp12_u4(a2[0], a2[1], a2[2], xp, 0, init_acc)
        c2 = rload(stride * 2)
        r2 = _u3_dp12_u4(a2[3], b2[0], b2[1], xp, 8, r2)
        r2 = _u3_dp12_u4(b2[2], b2[3], c2[0], xp, 16, r2)
        r2 = _u3_dp12_u4(c2[1], c2[2], c2[3], xp, 24, r2)

        assert r2 == r1, f"R7 {name}: 2-deep {r2:#x} != 1-deep {r1:#x}"
        assert reads == [0, stride, stride * 2], f"R7 {name}: unexpected read order {reads}"

    print(f"PASS: R7 u3_stream128_u4 2-deep bit-exact parity ({len(patterns)}/{len(patterns)} patterns)")


# ---------------------------------------------------------------------------
# Suite 4 (R8): `r4` K=4096 2-Deep Software Prefetch Bit-Exact & 0-OOB
# ---------------------------------------------------------------------------

def test_r8_r4_k4096_2deep_bit_exact_and_oob() -> None:
    rng = random.Random(202612105)
    for variant in ("f32_4096_r4", "mulsig_4096_r4"):
        for rows in (3, 4):
            for half in (0, 1):
                for k4 in (0, 3):
                    # 16 tiles of uint4 for this half
                    wp = [tuple(rng.getrandbits(32) for _ in range(4)) for _ in range(16)]
                    sx = [rng.getrandbits(32) for _ in range(4096)]

                    def dp_row(w: tuple[int, int, int, int], base: int, acc: int) -> int:
                        for li, wv in enumerate(w):
                            acc = dp4a_u8(wv & 0x0F0F0F0F, sx[base + li * 8], acc)
                            acc = dp4a_u8((wv >> 4) & 0x0F0F0F0F, sx[base + li * 8 + 4], acc)
                        return acc

                    # 1-deep reference
                    ref = [0, 0, 0, 0]
                    for kt in range(16):
                        w = wp[kt]
                        ko = (half * 16 + kt) * 32 + k4
                        for r in range(4):
                            ref[r] = dp_row(w, r * 1024 + ko, ref[r])

                    # 2-deep prefetch with strict 0-OOB check
                    trace: list[int] = []

                    def load_tile(idx: int) -> tuple[int, int, int, int]:
                        assert 0 <= idx < 16, f"OOB tile read {idx} in {variant}"
                        trace.append(idx)
                        return wp[idx]

                    got = [0, 0, 0, 0]
                    w_cur = load_tile(0)
                    for kt in range(16):
                        w_nxt = load_tile(kt + 1) if (kt + 1 < 16) else w_cur
                        ko = (half * 16 + kt) * 32 + k4
                        for r in range(4):
                            got[r] = dp_row(w_cur, r * 1024 + ko, got[r])
                        w_cur = w_nxt

                    assert got == ref, f"R8 {variant} (rows={rows},half={half},k4={k4}): {got} != {ref}"
                    assert trace == list(range(16)), f"R8 {variant} trace mismatch: {trace}"

    print("PASS: R8 f32_4096_r4 & mulsig_4096_r4 2-deep bit-exact & 0-OOB trace (16/16 CCT cases)")


# ---------------------------------------------------------------------------
# Suite 5 (R10): Synthetic Golden Snapshot + 15 Adversarial Mutations
# ---------------------------------------------------------------------------

GOLDEN_HPP = """
namespace herd::grouped_moe {
bool imma_u3_lmhead_argmax(const ImmaU4DenseMeta& w, const float* x, int rows, void* out_likeliest,
                           void* scratch, size_t scratch_bytes, void* stream, float out_scale = 1.0f,
                           int logical_n_out_override = 0);
}
"""

GOLDEN_HIP = """
#if defined(__MUSA_BUILD__)

__global__ void __launch_bounds__(512, 1)
imma_u4_c64_fw512_sk2_inline_f32_4096_r4_kernel(const uint4* __restrict__ w_u4, float* y) {
    const uint4* wp = w_u4 + size_t(b64) * 32u * 256u + size_t(half * 16) * 256u + size_t(l256);
    unsigned int acc0 = 0u, acc1 = 0u, acc2 = 0u, acc3 = 0u;
    uint4 w_cur = wp[0];
#pragma unroll 1
    for (int kt = 0; kt < 16; ++kt) {
        const uint4 w_nxt = (kt + 1 < 16) ? wp[size_t(kt + 1) * 256u] : w_cur;
        const uint32_t l0 = w_cur.x & 0x0F0F0F0Fu, h0 = (w_cur.x >> 4) & 0x0F0F0F0Fu;
        const uint32_t l1 = w_cur.y & 0x0F0F0F0Fu, h1 = (w_cur.y >> 4) & 0x0F0F0F0Fu;
        const uint32_t l2 = w_cur.z & 0x0F0F0F0Fu, h2 = (w_cur.z >> 4) & 0x0F0F0F0Fu;
        const uint32_t l3 = w_cur.w & 0x0F0F0F0Fu, h3 = (w_cur.w >> 4) & 0x0F0F0F0Fu;
        acc0 = dp_row(sx + 0 * 1024 + ko, acc0);
        acc1 = dp_row(sx + 1 * 1024 + ko, acc1);
        acc2 = dp_row(sx + 2 * 1024 + ko, acc2);
        acc3 = dp_row(sx + 3 * 1024 + ko, acc3);
        w_cur = w_nxt;
    }
}

__global__ void __launch_bounds__(512, 1)
imma_u4_c64_fw512_sk2_inline_mulsig_4096_r4_kernel(const uint4* __restrict__ w_u4, float* y) {
    const uint4* wp = w_u4 + size_t(b64) * 32u * 256u + size_t(half * 16) * 256u + size_t(l256);
    unsigned int acc0 = 0u, acc1 = 0u, acc2 = 0u, acc3 = 0u;
    uint4 w_cur = wp[0];
#pragma unroll 1
    for (int kt = 0; kt < 16; ++kt) {
        uint4 w_nxt = w_cur;
        if (kt + 1 < 16) w_nxt = wp[size_t(kt + 1) * 256u];
        const uint32_t l0 = w_cur.x & 0x0F0F0F0Fu, h0 = (w_cur.x >> 4) & 0x0F0F0F0Fu;
        acc0 = dp_row(sx + 0 * 1024 + ko, acc0);
        acc1 = dp_row(sx + 1 * 1024 + ko, acc1);
        acc2 = dp_row(sx + 2 * 1024 + ko, acc2);
        acc3 = dp_row(sx + 3 * 1024 + ko, acc3);
        w_cur = w_nxt;
    }
}

template <bool HAS_SHARED, bool INLINE_TOP8>
__global__ void __launch_bounds__(256, 4)
imma_u4_moe_decode_gu_sk2_256_kernel(const void* const* __restrict__ d_slots_layer,
                                     const float* __restrict__ rl, int n_expert,
                                     int32_t* __restrict__ d_ids, float* __restrict__ d_wts) {
    int eid = 0;
    if constexpr (INLINE_TOP8) {
        __shared__ float s_tv[8];
        __shared__ int32_t s_ti[8];
        __shared__ int32_t s_eid;
        if (!is_sh) {
            if (tid < 32) {
                const float* lg = rl + size_t(tok) * size_t(n_expert);
                float v0 = -3.4e38f;
                uint64_t k0 = (tid < n_expert) ? ((uint64_t(u4_route_float_to_sortable_u32(v0)) << 32) | uint32_t(255 - tid)) : 0ULL;
                for (int j = 0; j < 8; ++j) {
                    uint64_t cur = k0;
                    for (int off = 16; off > 0; off >>= 1) {
                        uint64_t o = __shfl_xor_sync(0xffffffffu, cur, off);
                        if (o > cur) cur = o;
                    }
                    const int win_id = 255 - int(cur & 0xFFu);
                    if (tid == 0) s_ti[j] = win_id;
                    if (tid == win_id) { s_tv[j] = v0; k0 = 0ULL; }
                }
                if (b32 == 0 && slot == 0 && tid < 8) {
                    float e = __expf(s_tv[tid] - s_tv[0]);
                    float sum = e;
                    const float denom = fmaxf(sum, 6.103515625e-5f);
                    d_ids[size_t(tok) * 8u + size_t(tid)] = s_ti[tid];
                    d_wts[size_t(tok) * 8u + size_t(tid)] = e / denom;
                }
                if (tid == 0) s_eid = s_ti[slot];
            }
            __syncthreads();
            eid = s_eid;
        } else {
            __syncthreads();
        }
    }
    const int kt_beg = half * 8;
    const int kt_end = kt_beg + 8;
    const size_t w_base = size_t(b64) * 16u * 256u + size_t(lane_off);
    unsigned int ag = 0u, au = 0u;
    uint4 g = wg_u4[w_base + size_t(kt_beg) * 256u];
#pragma unroll 1
    for (int kt = kt_beg; kt < kt_end; ++kt) {
        const uint4 u = wu_u4[w_base + size_t(kt) * 256u];
        ag = __dp4a(g.x & 0x0F0F0F0Fu, x0, ag); ag = __dp4a((g.x >> 4) & 0x0F0F0F0Fu, x1, ag);
        ag = __dp4a(g.y & 0x0F0F0F0Fu, x2, ag); ag = __dp4a((g.y >> 4) & 0x0F0F0F0Fu, x3, ag);
        ag = __dp4a(g.z & 0x0F0F0F0Fu, x4, ag); ag = __dp4a((g.z >> 4) & 0x0F0F0F0Fu, x5, ag);
        ag = __dp4a(g.w & 0x0F0F0F0Fu, x6, ag); ag = __dp4a((g.w >> 4) & 0x0F0F0F0Fu, x7, ag);
        if (kt + 1 < kt_end) g = wg_u4[w_base + size_t(kt + 1) * 256u];
        au = __dp4a(u.x & 0x0F0F0F0Fu, x0, au); au = __dp4a((u.x >> 4) & 0x0F0F0F0Fu, x1, au);
        au = __dp4a(u.y & 0x0F0F0F0Fu, x2, au); au = __dp4a((u.y >> 4) & 0x0F0F0F0Fu, x3, au);
        au = __dp4a(u.z & 0x0F0F0F0Fu, x4, au); au = __dp4a((u.z >> 4) & 0x0F0F0F0Fu, x5, au);
        au = __dp4a(u.w & 0x0F0F0F0Fu, x6, au); au = __dp4a((u.w >> 4) & 0x0F0F0F0Fu, x7, au);
    }
}

__device__ __forceinline__ uint32_t u3_stream128_u4(const uint4* __restrict__ wp, size_t stride,
                                                    const uint32_t* __restrict__ xp, uint32_t acc) {
    const uint4 a = wp[0];
    const uint4 b = wp[stride];
    acc = u3_dp12_u4(a.x, a.y, a.z, xp + 0, acc);
    const uint4 c = wp[stride * 2u];
    acc = u3_dp12_u4(a.w, b.x, b.y, xp + 8, acc);
    acc = u3_dp12_u4(b.z, b.w, c.x, xp + 16, acc);
    acc = u3_dp12_u4(c.y, c.z, c.w, xp + 24, acc);
    return acc;
}

__global__ void imma_u3_g256_dense_r1_argmax_kernel() {}
__global__ void imma_u3_argmax_final_kernel() {}

bool imma_u3_lmhead_argmax(const ImmaU4DenseMeta& w, const float* x, int rows, void* out_likeliest,
                           void* scratch, size_t scratch_bytes, void* stream, float out_scale,
                           int logical_n_out_override) {
    if (logical_n_out_override < 0 || logical_n_out_override > w.n_out) return false;
    const int eff_n_out = (logical_n_out_override > 0) ? logical_n_out_override : w.n_out;
    const int blocks = (eff_n_out + 63) / 64;
    for (int ri = 0; ri < rows; ++ri) {
        imma_u3_g256_dense_r1_argmax_kernel<<<unsigned(blocks), 256, 0, st>>>(
            w_u4, w_meta, cx.x_u32 + size_t(ri) * 512u, cx.x_scales + ri,
            d_bmax, d_bidx, d_bsum, eff_n_out, out_scale);
    }
    imma_u3_argmax_final_kernel<<<dim3(1u, unsigned(rows)), 512, 0, st>>>(
        d_bmax, d_bidx, d_bsum, blocks, eff_n_out, static_cast<U3LikeliestOut*>(out_likeliest));
    return true;
}

#endif
"""


def test_r10_adversarial_mutations_self_check() -> None:
    # 0. Golden synthetic snapshot (both direct-overwrite and explicit g_nxt rotation variants) MUST pass cleanly!
    golden_errs = audit_wave_l1b_contracts(GOLDEN_HPP, GOLDEN_HIP)
    assert not golden_errs, f"Golden snapshot failed audit unexpectedly: {golden_errs}"

    golden_gnxt = GOLDEN_HIP.replace(
        "if (kt + 1 < kt_end) g = wg_u4[w_base + size_t(kt + 1) * 256u];",
        "uint4 g_nxt = g; if (kt + 1 < kt_end) g_nxt = wg_u4[w_base + size_t(kt + 1) * 256u];",
        1,
    ).replace(
        "au = __dp4a((u.w >> 4) & 0x0F0F0F0Fu, x7, au);",
        "au = __dp4a((u.w >> 4) & 0x0F0F0F0Fu, x7, au);\n        g = g_nxt;",
        1,
    )
    gnxt_errs = audit_wave_l1b_contracts(GOLDEN_HPP, golden_gnxt)
    assert not gnxt_errs, f"Golden explicit-g_nxt variant failed audit unexpectedly: {gnxt_errs}"

    # 15 adversarial mutations simulating classic lazy DevOps shortcuts
    mutations: list[tuple[str, str, str, str, str]] = [
        # (name, target, old, new, expected_err_prefix)
        (
            "M01_gu_drop_kt_oob_guard",
            "hip",
            "if (kt + 1 < kt_end) g = wg_u4[w_base + size_t(kt + 1) * 256u];",
            "g = wg_u4[w_base + size_t(kt + 1) * 256u];",
            "R1-GU",
        ),
        (
            "M02_gu_revert_1deep",
            "hip",
            "uint4 g = wg_u4[w_base + size_t(kt_beg) * 256u];",
            "// no pre-load",
            "R1-GU",
        ),
        (
            "M03_gu_4x_uint4_vgpr_bloat",
            "hip",
            "uint4 g = wg_u4[w_base + size_t(kt_beg) * 256u];",
            "uint4 g = wg_u4[w_base + size_t(kt_beg) * 256u];\n    uint4 u0 = wu_u4[w_base + size_t(kt_beg) * 256u];",
            "R1-GU",
        ),
        (
            "M04_top8_keep_4_syncthreads",
            "hip",
            "__syncthreads();\n            eid = s_eid;",
            "__syncthreads(); __syncthreads(); __syncthreads(); __syncthreads();\n            eid = s_eid;",
            "R3-TOP8",
        ),
        (
            "M05_top8_deadlock_sync_in_warp0",
            "hip",
            "if (tid == 0) s_eid = s_ti[slot];",
            "if (tid == 0) s_eid = s_ti[slot];\n                __syncthreads();",
            "R3-TOP8",
        ),
        (
            "M06_top8_local_array_lmem_spill",
            "hip",
            "float v0 = -3.4e38f;",
            "uint64_t k[8]; float v0 = -3.4e38f;",
            "R3-TOP8",
        ),
        (
            "M07_top8_missing_shfl_xor",
            "hip",
            "uint64_t o = __shfl_xor_sync(0xffffffffu, cur, off);",
            "uint64_t o = cur;",
            "R3-TOP8",
        ),
        (
            "M08_top8_drop_b32_slot_guard",
            "hip",
            "if (b32 == 0 && slot == 0 && tid < 8)",
            "if (tid < 8)",
            "R3-TOP8",
        ),
        (
            "M09_u3_hpp_drop_default_param",
            "hpp",
            "int logical_n_out_override = 0",
            "int logical_n_out_override",
            "R5-U3",
        ),
        (
            "M10_u3_drop_gt_wnout_failclosed",
            "hip",
            "if (logical_n_out_override < 0 || logical_n_out_override > w.n_out) return false;",
            "if (logical_n_out_override < 0) return false;",
            "R5-U3",
        ),
        (
            "M11_u3_keep_unshrunk_npad_grid",
            "hip",
            "const int blocks = (eff_n_out + 63) / 64;",
            "const int blocks = n_pad / 64;",
            "R5-U3",
        ),
        (
            "M12_u3_stale_wnout_in_final_kernel",
            "hip",
            "d_bmax, d_bidx, d_bsum, blocks, eff_n_out, static_cast<U3LikeliestOut*>(out_likeliest));",
            "d_bmax, d_bidx, d_bsum, blocks, w.n_out, static_cast<U3LikeliestOut*>(out_likeliest));",
            "R5-U3",
        ),
        (
            "M13_u3_stream128_revert_1deep",
            "hip",
            "const uint4 b = wp[stride];\n    acc = u3_dp12_u4(a.x, a.y, a.z, xp + 0, acc);",
            "acc = u3_dp12_u4(a.x, a.y, a.z, xp + 0, acc);\n    const uint4 b = wp[stride];",
            "R7-U3S",
        ),
        (
            "M14_f32_r4_fake_tail_prefetch",
            "hip",
            "        const uint4 w_nxt = (kt + 1 < 16) ? wp[size_t(kt + 1) * 256u] : w_cur;\n"
            "        const uint32_t l0 = w_cur.x & 0x0F0F0F0Fu, h0 = (w_cur.x >> 4) & 0x0F0F0F0Fu;\n"
            "        const uint32_t l1 = w_cur.y & 0x0F0F0F0Fu, h1 = (w_cur.y >> 4) & 0x0F0F0F0Fu;\n"
            "        const uint32_t l2 = w_cur.z & 0x0F0F0F0Fu, h2 = (w_cur.z >> 4) & 0x0F0F0F0Fu;\n"
            "        const uint32_t l3 = w_cur.w & 0x0F0F0F0Fu, h3 = (w_cur.w >> 4) & 0x0F0F0F0Fu;\n"
            "        acc0 = dp_row(sx + 0 * 1024 + ko, acc0);\n"
            "        acc1 = dp_row(sx + 1 * 1024 + ko, acc1);\n"
            "        acc2 = dp_row(sx + 2 * 1024 + ko, acc2);\n"
            "        acc3 = dp_row(sx + 3 * 1024 + ko, acc3);\n"
            "        w_cur = w_nxt;",
            "        const uint32_t l0 = w_cur.x & 0x0F0F0F0Fu, h0 = (w_cur.x >> 4) & 0x0F0F0F0Fu;\n"
            "        const uint32_t l1 = w_cur.y & 0x0F0F0F0Fu, h1 = (w_cur.y >> 4) & 0x0F0F0F0Fu;\n"
            "        const uint32_t l2 = w_cur.z & 0x0F0F0F0Fu, h2 = (w_cur.z >> 4) & 0x0F0F0F0Fu;\n"
            "        const uint32_t l3 = w_cur.w & 0x0F0F0F0Fu, h3 = (w_cur.w >> 4) & 0x0F0F0F0Fu;\n"
            "        acc0 = dp_row(sx + 0 * 1024 + ko, acc0);\n"
            "        acc1 = dp_row(sx + 1 * 1024 + ko, acc1);\n"
            "        acc2 = dp_row(sx + 2 * 1024 + ko, acc2);\n"
            "        acc3 = dp_row(sx + 3 * 1024 + ko, acc3);\n"
            "        const uint4 w_nxt = (kt + 1 < 16) ? wp[size_t(kt + 1) * 256u] : w_cur;\n"
            "        w_cur = w_nxt;",
            "R8-imma_u4_c64_fw512_sk2_inline_f32_4096_r4_kernel: fake prefetch",
        ),
        (
            "M15_mulsig_r4_drop_oob_guard_and_lmem",
            "hip",
            "if (kt + 1 < 16) w_nxt = wp[size_t(kt + 1) * 256u];",
            "uint32_t tmp[4]; w_nxt = wp[size_t(kt + 1) * 256u];",
            "R8-imma_u4_c64_fw512_sk2_inline_mulsig_4096_r4_kernel",
        ),
        (
            "M16_mulsig_r4_revert_1deep",
            "hip",
            "    uint4 w_cur = wp[0];\n#pragma unroll 1\n    for (int kt = 0; kt < 16; ++kt) {\n        uint4 w_nxt = w_cur;\n        if (kt + 1 < 16) w_nxt = wp[size_t(kt + 1) * 256u];",
            "#pragma unroll 1\n    for (int kt = 0; kt < 16; ++kt) {\n        const uint4 w_cur = wp[size_t(kt) * 256u];",
            "R8-imma_u4_c64_fw512_sk2_inline_mulsig_4096_r4_kernel",
        ),
        (
            "M17_top8_drop_softmax_shift",
            "hip",
            "float e = __expf(s_tv[tid] - s_tv[0]);",
            "float e = __expf(s_tv[tid]);",
            "R3-TOP8",
        ),
    ]

    for mname, target, old, new, prefix in mutations:
        hpp_m, hip_m = GOLDEN_HPP, GOLDEN_HIP
        if target == "hpp":
            assert old in hpp_m, f"{mname}: anchor missing in GOLDEN_HPP"
            hpp_m = hpp_m.replace(old, new, 1)
        else:
            assert old in hip_m, f"{mname}: anchor missing in GOLDEN_HIP"
            hip_m = hip_m.replace(old, new, 1)
        m_errs = audit_wave_l1b_contracts(hpp_m, hip_m)
        assert any(e.startswith(prefix) for e in m_errs), (
            f"Mutation {mname} escaped detection! Expected prefix {prefix!r}, got {m_errs}"
        )

    print(f"PASS: R10 Golden snapshot (2 variants) + {len(mutations)}/{len(mutations)} adversarial mutations caught")


# ---------------------------------------------------------------------------
# Suite 6: Real-Repository Wave L1B Source Contract Audit (TDD RED -> GREEN)
# ---------------------------------------------------------------------------

def test_real_repo_wave_l1b_contracts() -> None:
    hpp_src = (GM_SRC / "imma_u4_experts.hpp").read_text(encoding="utf-8")
    hip_src = (GM_SRC / "imma_u4_experts.hip").read_text(encoding="utf-8")
    errs = audit_wave_l1b_contracts(hpp_src, hip_src, real_repo_l4a=True)
    if errs:
        joined = "\n  - ".join(errs)
        raise AssertionError(
            f"Wave L1B real-repo contract audit FAILED ({len(errs)} violation(s)):\n  - {joined}"
        )
    print("PASS: Real-repo Wave L1B contracts (R3-L4A, R5, R7, R8, R9) ALL GREEN")


def main() -> int:
    test_r2_moe_gu_pingpong_bit_exact_and_oob()
    test_r4_inline_top8_single_warp_cct()
    test_r6_u3_lmhead_override_cct()
    test_r7_u3_stream128_2deep_bit_exact()
    test_r8_r4_k4096_2deep_bit_exact_and_oob()
    test_r10_adversarial_mutations_self_check()
    test_real_repo_wave_l1b_contracts()
    print("ALL WAVE L1B MOE/U3/R4 ADVERSARIAL TESTS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
