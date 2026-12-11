#!/usr/bin/env python3
"""Wave M1 (O-09) Adversarial TDD RED & CCT Test Suite:
`imma_u4_moe_decode_gu_sk2_256_kernel` 0-Extra-VGPR Gate/Up Ping-Pong 2-Deep Prefetch.

Ordered requirement contract (N = 4 primary groups, 12 fine-grained clauses):
  R1 [True Ping-Pong 2-Deep Structure & Strict Ordering]:
     - `imma_u4_moe_decode_gu_sk2_256_kernel` in `features/grouped-moe/src/imma_u4_experts.hip`
       MUST live inside `#if defined(__MUSA_BUILD__)` and retain `__launch_bounds__(256, 4)`.
     - Pre-loop: BEFORE `for (int kt = kt_beg; kt < kt_end; ++kt)`, MUST preload initial Gate
       weight into a mutable `uint4` register (`g`) from `wg_u4[w_base + size_t(kt_beg) * 256u]`
       (or exact equivalent pointer offset at `kt_beg`), and MUST NOT also preload `wu_u4`
       pre-loop.
     - In-loop strict 4-stage lexical order:
         Stage A: Load current Up weight `u` from `wu_u4[o]` (at current `kt`, NEVER `kt+1`);
                  NO current-step `wg_u4[o]` load allowed inside the K-loop (forbids 1-deep).
         Stage B: Compute ALL 8 `ag = __dp4a(...)` instructions consuming `g.{x,y,z,w}` lo/hi
                  nibbles paired bijectively with `xp[0, 4, 8, 12, 16, 20, 24, 28]`
                  (with `xp = sx + kt * 32 + k4`) STRICTLY BEFORE reloading `g`!
         Stage C: In-place next-iteration reload of the SAME `g` variable (NO shadow `uint4`
                  declaration!) strictly inside a tail guard `if (kt + 1 < kt_end)` (or
                  `if (kt < kt_end - 1)`) reading `wg_u4[o + 256u]` (or `kt + 1` equivalent),
                  STRICTLY BEFORE Stage D (`au` compute) so next-`g` GDDR6 load overlaps `au`!
         Stage D: Compute ALL 8 `au = __dp4a(...)` instructions consuming `u.{x,y,z,w}` lo/hi
                  nibbles paired bijectively with `xp[0, 4, 8, 12, 16, 20, 24, 28]`
                  (NEVER reading `g`).

  R2 [Strict `mp_21` 48-VGPR Occupancy Cliff & 0 B/thread LMEM Guard]:
     - Zero non-`__shared__` local stack arrays anywhere in `imma_u4_moe_decode_gu_sk2_256_kernel`.
     - Must keep `#pragma unroll 1` immediately above the K-loop (forbids unrolling).
     - Must NOT declare `k7` or >2 `uint64_t`/`unsigned long long` `k[0-7]` variables in
       `INLINE_TOP8`, and must keep CTA `__syncthreads()` after `INLINE_TOP8` reduction.
     - Peak live `uint4` weight registers across pre-loop + K-loop MUST be <= 2 (strictly
       forbids any 3rd `uint4` such as `g_nxt` / `u_nxt`).
     - K-loop MUST NOT pin 8x `x0..x7` simultaneously (forbids `x7` and >4 pinned `x[0-7]`
       scalars in K-loop; direct `xp[0..28]` indexing frees VGPRs below the 48-reg cliff).

  R3 [Bit-Exact IEEE-754 + Unsigned `__dp4a` + Guarded-OOB 24-Case CCT Simulation]:
     - Parameterized 2^N constrained combinatorial matrix over
       `HAS_SHARED x INLINE_TOP8 x clamp_limit x b32 x slot x 8 adversarial numeric regimes`
       (24 cases total), using a `GuardedWeightBuffer` that traps any OOB read at `kt==7`
       (`half==0`) or `kt==15` (`half==1`), asserting:
       (a) exact integer identity with direct signed dot sum((w-8)*(x-128));
       (b) 0-ULP bit-for-bit equality between baseline 1-deep and ping-pong 2-deep on
           `ag`, `au`, `dg`, `du`, `sg_i`, `su_i`, and final FP32 `out_row_ptr[row]`;
       (c) exact tile-read bijection (every `kt` in `[kt_beg, kt_end)` read exactly once);
       (d) 3 explicit behavioral counterexamples (unguarded tail read -> OOB trap; clobber
           reload before `ag` -> mismatch; swapped nibble / wrong `u` source -> mismatch).

  R4 [Adversarial Meta-QA: Golden Pass + 12 Single-Fault Negative Mutations]:
     - Verifies 0 false positives on a faithful self-contained Golden kernel snapshot and
       12/12 targeted single-fault mutations caught with exact diagnostic tags.

Usage:
  PYTHONDONTWRITEBYTECODE=1 python3 features/grouped-moe/tests/musa_wave_m1_o09_gu_pingpong_test.py
"""

from __future__ import annotations

import math
import pathlib
import random
import re
import struct
import sys
from dataclasses import dataclass
from typing import Callable, Sequence

ROOT = pathlib.Path(__file__).resolve().parents[3]
IMMA_U4_HIP = ROOT / "features" / "grouped-moe" / "src" / "imma_u4_experts.hip"
KERNEL_NAME = "imma_u4_moe_decode_gu_sk2_256_kernel"


# ---------------------------------------------------------------------------
# Generic C++/HIP lexical, preprocessor-guard & zero-LMEM audit utilities
# ---------------------------------------------------------------------------

def strip_comments(src: str) -> str:
    """Strip C/C++ comments while preserving newlines and string literals."""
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
    """Track preprocessor `#if/#ifdef/#elif/#else/#endif` stack up to `pos`."""
    clean = strip_comments(src[:pos])
    stack: list[tuple[bool, bool]] = []  # (is_musa_guard, in_positive_branch)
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


def extract_brace_block(src: str, start_idx: int) -> str:
    """Extract balanced `{ ... }` starting from the first `{` at or after `start_idx`."""
    open_idx = src.find("{", start_idx)
    if open_idx < 0:
        raise ValueError(f"missing opening brace after offset {start_idx}")
    depth = 0
    i = open_idx
    n = len(src)
    while i < n:
        ch = src[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return src[open_idx : i + 1]
        i += 1
    raise ValueError(f"unbalanced braces starting at offset {open_idx}")


def extract_kernel_with_header(src: str, kname: str) -> tuple[str, str, int]:
    """Return `(header_slice, full_func_text, raw_pos_in_src)` for kernel `kname`."""
    clean = strip_comments(src)
    # Match definition (followed by `(` ... `)` ... `{`), skipping calls/forward decls.
    pat = re.compile(
        r"(__global__\s+void\b[\s\S]{0,200}?\b" + re.escape(kname) + r"\s*\()"
    )
    for m in pat.finditer(clean):
        # Find matching `)` of parameter list
        p = m.end() - 1
        depth = 0
        n = len(clean)
        while p < n:
            if clean[p] == "(":
                depth += 1
            elif clean[p] == ")":
                depth -= 1
                if depth == 0:
                    break
            p += 1
        if p >= n:
            continue
        after = clean[p + 1 :].lstrip()
        if not after.startswith("{"):
            continue
        body = extract_brace_block(clean, p + 1)
        body_end = clean.find(body, p + 1) + len(body)
        # Include preceding template<...> line if within 160 chars
        hdr_start = max(0, m.start() - 160)
        tpl_m = None
        for tm in re.finditer(r"template\s*<[^>]+>", clean[hdr_start : m.start()]):
            tpl_m = tm
        real_start = (hdr_start + tpl_m.start()) if tpl_m else m.start()
        header = clean[real_start : p + 1]
        full = clean[real_start:body_end]
        # Locate raw offset in original src for preprocessor guard tracking
        raw_pos = src.find(kname)
        for rm in re.finditer(r"__global__\s+void\b[\s\S]{0,200}?\b" + re.escape(kname) + r"\s*\(", src):
            raw_pos = rm.start()
            break
        return header, full, raw_pos
    raise AssertionError(f"[PARSE] Could not locate `__global__ void {kname}(...) {{...}}` definition")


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


def find_local_arrays(func_body: str) -> list[str]:
    """Detect any non-`__shared__` local stack array declarations (mp_21 0-LMEM law)."""
    clean = strip_comments(func_body)
    # Strip function parameter list so pointer/array params are not scanned
    brace = clean.find("{")
    body = _strip_shared_aggregates(clean[brace + 1 : -1] if brace >= 0 else clean)
    type_kw = (
        r"(?:(?:const|volatile|unsigned|signed|long|short|struct|static)\s+)*"
        r"(?:float|double|int|char|bool|size_t|uint8_t|uint16_t|uint32_t|uint64_t|"
        r"int8_t|int16_t|int32_t|int64_t|__half|__half2|float2|float4|uint2|uint4|int2|int4)"
    )
    decl_pat = re.compile(
        r"(?:^|[;{}])\s*(?!__shared__\b)(?!extern\b)(" + type_kw + r"\s+[^;{}()]*?\[[^;{}]+\][^;{}]*;)",
        re.MULTILINE,
    )
    offenders: list[str] = []
    for m in decl_pat.finditer(body):
        stmt = m.group(1).strip()
        # Exclude pointer-to-element or subscript RHS where `[` is after `=`
        lhs = stmt.split("=", 1)[0]
        if "[" in lhs:
            offenders.append(stmt)
    return offenders


# ---------------------------------------------------------------------------
# R1 & R2 Static Contract Auditors (returns list of failure strings)
# ---------------------------------------------------------------------------

EXPECTED_LANES = [
    ("x", "lo", 0),
    ("x", "hi", 4),
    ("y", "lo", 8),
    ("y", "hi", 12),
    ("z", "lo", 16),
    ("z", "hi", 20),
    ("w", "lo", 24),
    ("w", "hi", 28),
]


def _extract_dp4a_calls(
    kloop_body: str, acc_name: str, weight_var: str
) -> tuple[list[tuple[str, str, int, int]], list[str]]:
    """Parse all `<acc_name> = __dp4a(<expr>, <xexpr>, <acc_name>);` calls.

    Returns `(parsed_lanes, errors)` where each entry in `parsed_lanes` is
    `(comp, half_kind, xp_offset, char_pos)`.
    """
    errs: list[str] = []
    pat = re.compile(
        r"\b" + re.escape(acc_name) + r"\s*=\s*__dp4a\s*\(\s*([^,;]+?)\s*,\s*([^,;]+?)\s*,\s*"
        + re.escape(acc_name)
        + r"\s*\)\s*;"
    )
    calls = list(pat.finditer(kloop_body))
    if len(calls) != 8:
        errs.append(
            f"[R1:{acc_name}] Expected exactly 8 `{acc_name} = __dp4a(..., ..., {acc_name});` calls "
            f"in K-loop, found {len(calls)}"
        )
        return [], errs

    # Resolve optional short-lived `xN = xp[off]` aliases if present (though R2 separately bounds them)
    x_alias: dict[str, int] = {}
    for am in re.finditer(r"\b([A-Za-z_]\w*)\s*=\s*xp\s*\[\s*(\d+)\s*\]", kloop_body):
        x_alias[am.group(1)] = int(am.group(2))

    parsed: list[tuple[str, str, int, int]] = []
    w_re_lo = re.compile(
        r"^\(?\s*" + re.escape(weight_var) + r"\.([xyzw])\s*&\s*0x0[fF]0[fF]0[fF]0[fF][uU]?\s*\)?$"
    )
    w_re_hi = re.compile(
        r"^\(\s*" + re.escape(weight_var) + r"\.([xyzw])\s*>>\s*4\s*\)\s*&\s*0x0[fF]0[fF]0[fF]0[fF][uU]?$"
    )
    for m in calls:
        w_arg = re.sub(r"\s+", " ", m.group(1).strip())
        x_arg = m.group(2).strip()
        mlo = w_re_lo.match(w_arg)
        mhi = w_re_hi.match(w_arg)
        if mlo:
            comp, kind = mlo.group(1), "lo"
        elif mhi:
            comp, kind = mhi.group(1), "hi"
        else:
            errs.append(
                f"[R1:{acc_name}] Unexpected weight operand `{w_arg}` (expected `{weight_var}.{{x,y,z,w}}` "
                f"lo/hi 4-bit nibble mask)"
            )
            continue

        mxp = re.match(r"^xp\s*\[\s*(\d+)\s*\]$", x_arg)
        if mxp:
            xoff = int(mxp.group(1))
        elif x_arg in x_alias:
            xoff = x_alias[x_arg]
        else:
            errs.append(f"[R1:{acc_name}] Unexpected x operand `{x_arg}` (expected `xp[off]`)")
            continue
        parsed.append((comp, kind, xoff, m.start()))

    if not errs:
        got_set = {(c, k, off) for c, k, off, _ in parsed}
        exp_set = set(EXPECTED_LANES)
        if got_set != exp_set:
            errs.append(
                f"[R1:{acc_name}] Bijection mismatch between `{weight_var}` nibbles and `xp` offsets: "
                f"missing={sorted(exp_set - got_set)}, extra={sorted(got_set - exp_set)}"
            )
    return parsed, errs


def audit_o09_gu_pingpong(imma_u4_src: str) -> list[str]:
    """Run complete R1 + R2 static contract audit on `imma_u4_src`.

    Returns an empty list on full compliance, or descriptive `[R1:...]` / `[R2:...]` failures.
    """
    errs: list[str] = []
    try:
        header, full, raw_pos = extract_kernel_with_header(imma_u4_src, KERNEL_NAME)
    except AssertionError as exc:
        return [str(exc)]

    # --- Guard & launch bounds ---
    if not is_inside_musa_guard(imma_u4_src, raw_pos):
        errs.append(f"[R1:MUSA_GUARD] `{KERNEL_NAME}` MUST live inside `#if defined(__MUSA_BUILD__)`")
    if not re.search(r"__launch_bounds__\s*\(\s*256\s*,\s*4\s*\)", header):
        errs.append(f"[R2:LAUNCH_BOUNDS] `{KERNEL_NAME}` MUST preserve `__launch_bounds__(256, 4)`")

    # --- R2: Zero local stack arrays (0 B/thread LMEM) ---
    local_arrs = find_local_arrays(full)
    if local_arrs:
        errs.append(f"[R2:ZERO_LMEM] Forbidden local stack arrays in `{KERNEL_NAME}`: {local_arrs}")

    # --- R2: INLINE_TOP8 <=2 uint64_t k[0-7] & trailing __syncthreads() ---
    u64_stmts = re.findall(r"\b(?:uint64_t|unsigned\s+long\s+long)\b[^;{}]*;", full)
    u64_k_vars: list[str] = []
    for stmt in u64_stmts:
        u64_k_vars.extend(re.findall(r"(?:\buint64_t|\bunsigned\s+long\s+long|,)\s*(k[0-7])\b", stmt))
    if "k7" in u64_k_vars:
        errs.append(f"[R2:TOP8_48REG] Forbidden `uint64_t k7` in `{KERNEL_NAME}` ({u64_k_vars})")
    if len(u64_k_vars) > 2:
        errs.append(
            f"[R2:TOP8_48REG] Too many `uint64_t k[0-7]` variables ({u64_k_vars}; must keep <= 2)"
        )
    if "INLINE_TOP8" in full:
        top8_m = re.search(r"if\s+constexpr\s*\(\s*INLINE_TOP8\s*\)", full)
        if top8_m:
            top8_blk = extract_brace_block(full, top8_m.end())
            if "__syncthreads()" not in top8_blk:
                errs.append(f"[R2:TOP8_SYNC] Missing CTA `__syncthreads()` inside `INLINE_TOP8` block")

    # --- Locate K-loop ---
    kloop_pat = re.compile(
        r"for\s*\(\s*int\s+kt\s*=\s*kt_beg\s*;\s*kt\s*<\s*kt_end\s*;\s*(?:\+\+kt|kt\+\+)\s*\)"
    )
    kloop_m = kloop_pat.search(full)
    if not kloop_m:
        errs.append(f"[R1:KLOOP] Missing `for (int kt = kt_beg; kt < kt_end; ++kt)` K-loop")
        return errs

    # --- R2: `#pragma unroll 1` immediately above K-loop ---
    pre_200 = full[max(0, kloop_m.start() - 200) : kloop_m.start()]
    unroll_lines = [ln.strip() for ln in pre_200.splitlines() if ln.strip().startswith("#pragma")]
    if not unroll_lines or not re.fullmatch(r"#pragma\s+unroll\s+1", unroll_lines[-1]):
        errs.append(
            f"[R2:UNROLL_1] Missing `#pragma unroll 1` immediately before K-loop "
            f"(found pragmas: {unroll_lines})"
        )

    # Extract pre-loop window (from `w_base` decl to K-loop `for`) and K-loop body
    wbase_m = re.search(r"\bw_base\s*=", full[: kloop_m.start()])
    pre_start = wbase_m.start() if wbase_m else max(0, kloop_m.start() - 400)
    pre_loop = full[pre_start : kloop_m.start()]
    kloop_body = extract_brace_block(full, kloop_m.end())

    # --- R1: Pre-loop initial `wg_u4` preload into mutable `uint4 <gvar>` ---
    # Accept direct `uint4 g = wg_u4[w_base + size_t(kt_beg) * 256u];` OR pointer-offset equivalent.
    pre_uint4_decls = list(
        re.finditer(r"\b(const\s+)?uint4\s+([A-Za-z_]\w*)\s*=\s*([^;]+);", pre_loop)
    )
    g_var: str | None = None
    for m in pre_uint4_decls:
        is_const = bool(m.group(1))
        vname = m.group(2)
        rhs = re.sub(r"\s+", " ", m.group(3).strip())
        if "wu_u4" in rhs:
            errs.append(
                f"[R1:PRELOOP_NO_U] Pre-loop must NOT also preload `wu_u4` (`{m.group(0).strip()}`); "
                "only Gate `g` is preloaded before the K-loop"
            )
            continue
        if "wg_u4" in rhs or re.search(r"\bwg_k\b", rhs):
            if is_const:
                errs.append(
                    f"[R1:PRELOOP_MUTABLE_G] Pre-loop Gate reg `{vname}` must be mutable `uint4` "
                    f"(not `const uint4`) for in-place ping-pong reload"
                )
            # Check index references both `w_base` and `kt_beg` * 256 (either inline or via `wg_k` base)
            combined_addr = pre_loop if re.search(r"\bwg_k\b", rhs) else rhs
            has_wbase = bool(re.search(r"\bw_base\b", combined_addr))
            has_ktbeg_256 = bool(
                re.search(
                    r"(?:size_t\s*\(\s*kt_beg\s*\)|\(\s*size_t\s*\)\s*kt_beg|kt_beg)\s*\*\s*256[uU]?",
                    combined_addr,
                )
                or re.search(r"kt_beg\s*<<\s*8", combined_addr)
            )
            if not (has_wbase and has_ktbeg_256):
                errs.append(
                    f"[R1:PRELOOP_ADDR] Pre-loop Gate preload `{rhs}` must index `wg_u4` at "
                    "`w_base + size_t(kt_beg) * 256u`"
                )
            g_var = vname

    if g_var is None:
        errs.append(
            "[R1:PRELOOP_G] Missing pre-loop `uint4 g = wg_u4[w_base + size_t(kt_beg) * 256u];` "
            "initial Gate preload BEFORE K-loop (currently 1-deep!)"
        )

    # --- R2: Peak live `uint4` register count <= 2 across pre-loop + K-loop ---
    # Count every non-pointer `uint4` variable declared in pre_loop and kloop_body.
    u4_decls_all: list[str] = []
    for region in (pre_loop, kloop_body):
        for stmt in re.findall(r"\b(?:const\s+)?uint4(?!\s*\*)[^;{}]*;", region):
            # Remove type prefix then split comma declarators (strip initializers first)
            rest = re.sub(r"^\s*(?:const\s+)?uint4\b", "", stmt).rstrip(";")
            for part in rest.split(","):
                nm = re.match(r"\s*([A-Za-z_]\w*)", part)
                if nm:
                    u4_decls_all.append(nm.group(1))
    if len(u4_decls_all) > 2:
        errs.append(
            f"[R2:MAX_2_UINT4] Peak live `uint4` weight regs exceeds 2: declared {u4_decls_all} "
            "(forbids 3rd `uint4` such as `g_nxt`/`u_nxt`)"
        )
    for bad_nxt in ("g_nxt", "u_nxt", "wg_nxt", "wu_nxt"):
        if re.search(r"\b" + bad_nxt + r"\b", kloop_body):
            errs.append(f"[R2:NO_NXT_UINT4] Forbidden third-buffer symbol `{bad_nxt}` in K-loop")

    # --- R2: Forbid pinning 8x `x0..x7` in K-loop ---
    x_decls = re.findall(r"\b(?:const\s+)?uint32_t\b[^;{}]*;", kloop_body)
    pinned_x: list[str] = []
    for stmt in x_decls:
        if "*" in stmt.split("=")[0]:
            continue  # `const uint32_t* xp = ...` is a pointer, not pinned x scalar
        pinned_x.extend(re.findall(r"(?:\buint32_t|,)\s*(x[0-7])\b", stmt))
    if "x7" in pinned_x or len(pinned_x) > 4:
        errs.append(
            f"[R2:NO_PIN_X0_X7] K-loop must NOT pin 8x `x0..x7` live registers "
            f"(found {pinned_x}; consume `xp[0..28]` directly to stay <=48 VGPR)"
        )

    # --- R1: Check `kt_beg`, `kt_end`, `w_base` & `xp` / `o` stride invariants ---
    if not re.search(r"\bkt_beg\s*=\s*half\s*\*\s*8\s*;", full):
        errs.append("[R1:KT_BOUNDS] Missing `kt_beg = half * 8;` invariant")
    if not re.search(r"\bkt_end\s*=\s*kt_beg\s*\+\s*8\s*;", full):
        errs.append("[R1:KT_BOUNDS] Missing `kt_end = kt_beg + 8;` invariant")
    if not re.search(r"\bw_base\s*=\s*size_t\s*\(\s*b64\s*\)\s*\*\s*16[uU]?\s*\*\s*256[uU]?\s*\+\s*size_t\s*\(\s*lane_off\s*\)\s*;", full):
        errs.append("[R1:W_BASE] Missing exact Contig64 `w_base = size_t(b64) * 16u * 256u + size_t(lane_off);`")
    if not re.search(
        r"\bxp\s*=\s*sx\s*\+\s*(?:kt\s*\*\s*32|\(\s*kt\s*<<\s*5\s*\))\s*\+\s*k4\s*;", kloop_body
    ):
        errs.append("[R1:XP_PTR] K-loop must compute `xp = sx + kt * 32 + k4;`")
    if re.search(r"\bo\b", kloop_body):
        if not re.search(r"\bo\s*=\s*w_base\s*\+\s*(?:size_t\s*\(\s*kt\s*\)|\(\s*size_t\s*\)\s*kt)\s*\*\s*256[uU]?\s*;", kloop_body):
            errs.append("[R1:O_STRIDE] K-loop tile offset `o` must equal `w_base + size_t(kt) * 256u;`")

    # --- R1 Stage A: Load current `u` from `wu_u4[o]` ---
    u_load_m = re.search(
        r"\b(?:const\s+)?uint4\s+([A-Za-z_]\w*)\s*=\s*(wu_u4\s*\[[^\]]+\]|wu_k\s*\[[^\]]+\])\s*;",
        kloop_body,
    )
    if not u_load_m:
        errs.append("[R1:U_LOAD] Missing in-loop `uint4 u = wu_u4[o];` load")
        return errs
    u_var = u_load_m.group(1)
    u_rhs = re.sub(r"\s+", " ", u_load_m.group(2).strip())
    u_load_pos = u_load_m.start()
    if re.search(r"\+\s*256|\+\s*1\b", u_rhs):
        errs.append(f"[R1:U_LOAD_ADDR] Up weight load `{u_rhs}` must read current `kt` (not `kt+1`)")

    # --- R1 Stage B & D: 8x `__dp4a` for `ag` (using `g_var`) and `au` (using `u_var`) ---
    if g_var is None:
        return errs
    ag_lanes, ag_errs = _extract_dp4a_calls(kloop_body, "ag", g_var)
    au_lanes, au_errs = _extract_dp4a_calls(kloop_body, "au", u_var)
    errs.extend(ag_errs)
    errs.extend(au_errs)

    # --- R1 Stage C: Guarded in-place next-iter `g` reload ---
    # Find ALL occurrences of `wg_u4[...]` (or `wg_k[...]`) inside kloop_body.
    wg_reads = list(re.finditer(r"\b(?:wg_u4|wg_k)\s*\[([^\]]+)\]", kloop_body))
    if len(wg_reads) != 1:
        errs.append(
            f"[R1:INLOOP_WG_COUNT] Expected exactly 1 guarded next-iter `wg_u4` reload in K-loop, "
            f"found {len(wg_reads)} (`{[m.group(0) for m in wg_reads]}`)"
        )
        return errs

    # Must match guarded `if (kt + 1 < kt_end) {? <g_var> = wg_u4[...]; }?`
    # Guard expression: `kt + 1 < kt_end` or `kt < kt_end - 1`
    guard_pat = re.compile(
        r"\bif\s*\(\s*(?:kt\s*\+\s*1\s*<\s*kt_end|kt\s*<\s*kt_end\s*-\s*1)\s*\)\s*"
        r"(?:\{\s*)?"
        + re.escape(g_var)
        + r"\s*=\s*(?:wg_u4|wg_k)\s*\[([^\]]+)\]\s*;\s*(?:\})?"
    )
    reload_m = guard_pat.search(kloop_body)
    if not reload_m:
        errs.append(
            f"[R1:GUARDED_RELOAD] Missing tail-guarded in-place reload "
            f"`if (kt + 1 < kt_end) {g_var} = wg_u4[o + 256u];` in K-loop "
            "(forbids unguarded OOB reads and shadowed `uint4` declarations!)"
        )
        return errs

    reload_idx = re.sub(r"\s+", " ", reload_m.group(1).strip())
    reload_pos = reload_m.start()
    valid_next_idx = bool(
        re.search(r"\bo\s*\+\s*256[uU]?\b", reload_idx)
        or re.search(
            r"\bw_base\s*\+\s*(?:size_t\s*\(\s*kt\s*\+\s*1\s*\)|\(\s*size_t\s*\)\s*\(\s*kt\s*\+\s*1\s*\))\s*\*\s*256[uU]?",
            reload_idx,
        )
        or re.search(r"\bkt\s*\+\s*1\s*-\s*kt_beg\b", reload_idx)
    )
    if not valid_next_idx:
        errs.append(
            f"[R1:RELOAD_ADDR] Guarded reload index `{reload_idx}` must target next tile "
            "`o + 256u` or `w_base + size_t(kt + 1) * 256u`"
        )

    # Confirm the single `wg_reads[0]` is strictly inside `reload_m` (no rogue current-kt read!)
    if not (reload_m.start() <= wg_reads[0].start() and wg_reads[0].end() <= reload_m.end()):
        errs.append(
            f"[R1:ROGUE_WG_READ] Found unguarded/non-reload `wg_u4` access `{wg_reads[0].group(0)}` in K-loop"
        )

    # --- Strict 4-stage ordering check: u_load < ag_first <= ag_last < reload < au_first ---
    if ag_lanes and au_lanes:
        ag_first = min(p for _, _, _, p in ag_lanes)
        ag_last = max(p for _, _, _, p in ag_lanes)
        au_first = min(p for _, _, _, p in au_lanes)
        if not (u_load_pos < ag_first):
            errs.append(
                f"[R1:ORDER_U_BEFORE_AG] Up load `{u_var} = wu_u4[o]` must issue BEFORE `ag` dp4a "
                "loop so Up GDDR6 latency hides behind `ag` ALU"
            )
        if not (ag_last < reload_pos):
            errs.append(
                f"[R1:ORDER_CLOBBER] Next-iter `{g_var}` reload happens BEFORE `ag` finishes "
                "consuming current `g` (DATA CLOBBER BUG!)"
            )
        if not (reload_pos < au_first):
            errs.append(
                f"[R1:ORDER_OVERLAP] Next-iter `{g_var}` reload happens AFTER `au` compute "
                "(NO latency overlap — fake ping-pong!)"
            )

    return errs


# ---------------------------------------------------------------------------
# R3: Exact IEEE-754 + Unsigned `__dp4a` + Guarded-OOB CCT Simulation
# ---------------------------------------------------------------------------

def f32(x: float) -> float:
    return struct.unpack("<f", struct.pack("<f", float(x)))[0]


def f32_bits(x: float) -> int:
    return struct.unpack("<I", struct.pack("<f", float(x)))[0]


def dp4a_u32(a: int, b: int, acc: int) -> int:
    """Exact unsigned 4x uint8 dot-product accumulate (`__dp4a(uint32_t, uint32_t, uint32_t)`)."""
    s = acc
    for shift in (0, 8, 16, 24):
        s += ((a >> shift) & 0xFF) * ((b >> shift) & 0xFF)
    return s & 0xFFFFFFFF


def u4_route_float_to_sortable_u32(val: float) -> int:
    u = f32_bits(f32(val + 0.0))
    return ((~u) & 0xFFFFFFFF) if (u & 0x80000000) else (u | 0x80000000)


def sim_inline_top8(logits: Sequence[float]) -> tuple[list[int], list[float]]:
    """Exact tie-breaking Top-8 (`255 - tid`, smallest expert id wins ties)."""
    n_exp = len(logits)
    keys = [
        (u4_route_float_to_sortable_u32(logits[i]) << 32) | (255 - i)
        for i in range(n_exp)
    ]
    used = [False] * n_exp
    top_ids: list[int] = []
    top_vals: list[float] = []
    for _ in range(8):
        best_k = -1
        best_i = -1
        for i in range(n_exp):
            if not used[i] and keys[i] > best_k:
                best_k = keys[i]
                best_i = i
        used[best_i] = True
        top_ids.append(best_i)
        top_vals.append(f32(logits[best_i]))
    exps = [f32(math.exp(f32(v - top_vals[0]))) for v in top_vals]
    s = f32(f32(f32(exps[0] + exps[1]) + f32(exps[2] + exps[3])) + f32(f32(exps[4] + exps[5]) + f32(exps[6] + exps[7])))
    denom = f32(max(s, f32(6.103515625e-5)))
    wts = [f32(e / denom) for e in exps]
    return top_ids, wts


class OutOfBoundsWeightRead(RuntimeError):
    """Raised by `GuardedWeightBuffer` when any thread reads outside `[kt_beg, kt_end)`."""


class GuardedWeightBuffer:
    """Contig64 U4 weight array with strict per-half `[kt_beg, kt_end)` bounds traps."""

    def __init__(self, tiles_u4: list[tuple[int, int, int, int]], kt_beg: int, kt_end: int, tag: str):
        self._tiles = tiles_u4  # length 16 (kt = 0..15) for a fixed (b64, lane_off)
        self.kt_beg = kt_beg
        self.kt_end = kt_end
        self.tag = tag
        self.read_log: list[int] = []

    def read_tile(self, kt: int) -> tuple[int, int, int, int]:
        if kt < self.kt_beg or kt >= self.kt_end or kt < 0 or kt >= len(self._tiles):
            raise OutOfBoundsWeightRead(
                f"{self.tag}: OOB tile read kt={kt} outside allowed [{self.kt_beg}, {self.kt_end})"
            )
        self.read_log.append(kt)
        return self._tiles[kt]


def _dp8_from_uint4(w: tuple[int, int, int, int], sx: Sequence[int], kt: int, k4: int, acc: int) -> int:
    base = kt * 32 + k4
    for idx, word in enumerate(w):
        lo = word & 0x0F0F0F0F
        hi = (word >> 4) & 0x0F0F0F0F
        acc = dp4a_u32(lo, sx[base + idx * 8 + 0], acc)
        acc = dp4a_u32(hi, sx[base + idx * 8 + 4], acc)
    return acc


def _pack_u4_row_and_sum(signed_w2048: Sequence[int]) -> tuple[list[list[tuple[int, int, int, int]]], int]:
    """Pack 2048 signed U4 weights `w in [-8, 7]` into Contig64 layout for 4 k4 lanes x 16 kt tiles.

    Returns `(lanes[k4][kt] -> uint4(x,y,z,w), w_sum_u32)`.
    Matches kernel indexing:
      For tile `kt in 0..15`, lane `k4 in 0..3`:
        `xp = sx + kt * 32 + k4`
        `word j in 0..3` lo nibble pairs with `sx[kt*32 + k4 + j*8]` (4 bytes),
        `word j in 0..3` hi nibble pairs with `sx[kt*32 + k4 + j*8 + 4]` (4 bytes).
    """
    assert len(signed_w2048) == 2048
    u4_vals = [w + 8 for w in signed_w2048]
    assert all(0 <= u <= 15 for u in u4_vals)
    w_sum = sum(u4_vals)
    lanes: list[list[tuple[int, int, int, int]]] = [[(0, 0, 0, 0)] * 16 for _ in range(4)]
    for kt in range(16):
        for k4 in range(4):
            words: list[int] = []
            for j in range(4):
                lo_word_idx = kt * 32 + k4 + j * 8
                hi_word_idx = lo_word_idx + 4
                w32 = 0
                for b in range(4):
                    lo_nib = u4_vals[lo_word_idx * 4 + b]
                    hi_nib = u4_vals[hi_word_idx * 4 + b]
                    w32 |= ((lo_nib | (hi_nib << 4)) << (b * 8))
                words.append(w32)
            lanes[k4][kt] = (words[0], words[1], words[2], words[3])
    return lanes, w_sum


def _pack_x_row_and_sum(signed_x2048: Sequence[int]) -> tuple[list[int], int]:
    assert len(signed_x2048) == 2048
    u8_vals = [x + 128 for x in signed_x2048]
    assert all(0 <= u <= 255 for u in u8_vals)
    x_sum = sum(u8_vals)
    sx = [
        u8_vals[w * 4]
        | (u8_vals[w * 4 + 1] << 8)
        | (u8_vals[w * 4 + 2] << 16)
        | (u8_vals[w * 4 + 3] << 24)
        for w in range(512)
    ]
    return sx, x_sum


def _sim_single_output_row(
    g_lanes: list[list[tuple[int, int, int, int]]],
    u_lanes: list[list[tuple[int, int, int, int]]],
    wg_sum: int,
    wu_sum: int,
    wg_sc: float,
    wu_sc: float,
    g_oscale: float,
    u_oscale: float,
    sx: Sequence[int],
    x_scale: float,
    x_sum: int,
    clamp_limit: float,
    mode: str,
) -> tuple[int, int, int, int, float]:
    """Simulate full Split-K=2 (2 halves x 4 k4 lanes) + epilogue for one output row.

    Modes:
      - `baseline_1deep`: original 1-deep loop
      - `pingpong_2deep`: O-09 guarded 0-VGPR ping-pong loop
      - `bug_unguarded_tail`: missing `if (kt + 1 < kt_end)` guard (must trigger OOB!)
      - `bug_clobber_g`: reloads `g` BEFORE computing `ag` (data corruption!)
      - `bug_swapped_nibble`: swaps lo/hi nibbles in `au`
    """
    half_ag = [0, 0]
    half_au = [0, 0]

    for half in (0, 1):
        kt_beg = half * 8
        kt_end = kt_beg + 8
        lane_ag = [0, 0, 0, 0]
        lane_au = [0, 0, 0, 0]
        for k4 in range(4):
            gb = GuardedWeightBuffer(g_lanes[k4], kt_beg, kt_end, f"wg[h={half},k4={k4}]")
            ub = GuardedWeightBuffer(u_lanes[k4], kt_beg, kt_end, f"wu[h={half},k4={k4}]")
            ag = 0
            au = 0
            if mode == "baseline_1deep":
                for kt in range(kt_beg, kt_end):
                    g = gb.read_tile(kt)
                    u = ub.read_tile(kt)
                    ag = _dp8_from_uint4(g, sx, kt, k4, ag)
                    au = _dp8_from_uint4(u, sx, kt, k4, au)
            elif mode == "pingpong_2deep":
                g = gb.read_tile(kt_beg)
                for kt in range(kt_beg, kt_end):
                    u = ub.read_tile(kt)
                    ag = _dp8_from_uint4(g, sx, kt, k4, ag)
                    if kt + 1 < kt_end:
                        g = gb.read_tile(kt + 1)
                    au = _dp8_from_uint4(u, sx, kt, k4, au)
            elif mode == "bug_unguarded_tail":
                g = gb.read_tile(kt_beg)
                for kt in range(kt_beg, kt_end):
                    u = ub.read_tile(kt)
                    ag = _dp8_from_uint4(g, sx, kt, k4, ag)
                    g = gb.read_tile(kt + 1)  # intentionally unguarded!
                    au = _dp8_from_uint4(u, sx, kt, k4, au)
            elif mode == "bug_clobber_g":
                g = gb.read_tile(kt_beg)
                for kt in range(kt_beg, kt_end):
                    u = ub.read_tile(kt)
                    if kt + 1 < kt_end:
                        g = gb.read_tile(kt + 1)  # clobbers current g!
                    ag = _dp8_from_uint4(g, sx, kt, k4, ag)
                    au = _dp8_from_uint4(u, sx, kt, k4, au)
            elif mode == "bug_swapped_nibble":
                g = gb.read_tile(kt_beg)
                for kt in range(kt_beg, kt_end):
                    u = ub.read_tile(kt)
                    ag = _dp8_from_uint4(g, sx, kt, k4, ag)
                    if kt + 1 < kt_end:
                        g = gb.read_tile(kt + 1)
                    # Swap lo/hi nibble on au
                    base = kt * 32 + k4
                    for idx, word in enumerate(u):
                        lo = word & 0x0F0F0F0F
                        hi = (word >> 4) & 0x0F0F0F0F
                        au = dp4a_u32(hi, sx[base + idx * 8 + 0], au)
                        au = dp4a_u32(lo, sx[base + idx * 8 + 4], au)
            else:
                raise ValueError(f"unknown mode {mode}")

            # Verify bijective single-read coverage on legal modes
            if mode in ("baseline_1deep", "pingpong_2deep"):
                exp_seq = list(range(kt_beg, kt_end))
                assert gb.read_log == exp_seq, f"{mode}: wg read_log {gb.read_log} != {exp_seq}"
                assert ub.read_log == exp_seq, f"{mode}: wu read_log {ub.read_log} != {exp_seq}"

            lane_ag[k4] = ag
            lane_au[k4] = au

        # 4-lane warp shuffle xor(1) then xor(2): exact addition tree (0+1) + (2+3)
        half_ag[half] = (((lane_ag[0] + lane_ag[1]) & 0xFFFFFFFF) + ((lane_ag[2] + lane_ag[3]) & 0xFFFFFFFF)) & 0xFFFFFFFF
        half_au[half] = (((lane_au[0] + lane_au[1]) & 0xFFFFFFFF) + ((lane_au[2] + lane_au[3]) & 0xFFFFFFFF)) & 0xFFFFFFFF

    dg = (half_ag[0] + half_ag[1]) & 0xFFFFFFFF
    du = (half_au[0] + half_au[1]) & 0xFFFFFFFF

    def to_i32(v: int) -> int:
        v &= 0xFFFFFFFF
        return v - 0x100000000 if v >= 0x80000000 else v

    sg_i = to_i32(dg - (wg_sum << 7) - (x_sum << 3) + (2048 << 10))
    su_i = to_i32(du - (wu_sum << 7) - (x_sum << 3) + (2048 << 10))

    gv = f32(f32(sg_i) * f32(f32(wg_sc * g_oscale) * x_scale))
    uv = f32(f32(su_i) * f32(f32(wu_sc * u_oscale) * x_scale))
    cl = f32(clamp_limit)
    if cl > 0.0:
        gv = f32(min(gv, cl))
        uv = f32(min(max(uv, f32(-cl)), cl))
    # Guard expf overflow for large negative gv (exact IEEE-754 float32 behavior)
    neg_gv = f32(-gv)
    exp_val = float("inf") if neg_gv > 88.722839 else f32(math.exp(neg_gv))
    denom = f32(1.0 + exp_val)
    silu = f32(gv / denom) if math.isfinite(denom) else f32(0.0)
    out_val = f32(silu * uv)
    return dg, du, sg_i, su_i, out_val


@dataclass(frozen=True)
class CctCase:
    name: str
    has_shared: bool
    inline_top8: bool
    clamp_limit: float
    b32: int
    slot: int
    regime: str
    seed: int


# 24-row constrained combinatorial matrix covering all physically meaningful subsets of
# HAS_SHARED x INLINE_TOP8 x clamp x b32 x slot x 8 adversarial numeric regimes.
CCT_TABLE: tuple[CctCase, ...] = (
    CctCase("C01_routed_top8_cl7_rand",       False, True,  7.0,  0, 0, "random_full",           101),
    CctCase("C02_routed_top8_cl0_rand",       False, True,  0.0, 15, 7, "random_full",           102),
    CctCase("C03_routed_notop8_cl7_rand",     False, False, 7.0,  1, 3, "random_full",           103),
    CctCase("C04_shared_top8_cl7_rand",       True,  True,  7.0,  0, 0, "random_full",           104),
    CctCase("C05_shared_notop8_cl0_rand",     True,  False, 0.0, 15, 0, "random_full",           105),
    CctCase("C06_all_zero_u4_routed",         False, True,  7.0,  0, 0, "all_zero_u4",           106),
    CctCase("C07_all_zero_u4_shared",         True,  False, 0.0,  7, 0, "all_zero_u4",           107),
    CctCase("C08_all_max15_u4_routed",        False, True,  7.0, 15, 7, "all_max15_u4",          108),
    CctCase("C09_all_max15_u4_shared",        True,  True,  0.0,  1, 0, "all_max15_u4",          109),
    CctCase("C10_nibble_0x0F_0xF0_routed",    False, True,  7.0,  0, 2, "nibble_lo_0x0F_hi_0xF0", 110),
    CctCase("C11_nibble_0x0F_0xF0_shared",    True,  False, 7.0, 15, 0, "nibble_lo_0x0F_hi_0xF0", 111),
    CctCase("C12_zero_x_scale_routed",        False, True,  7.0,  0, 5, "zero_x_scale",          112),
    CctCase("C13_zero_x_scale_shared",        True,  True,  0.0,  8, 0, "zero_x_scale",          113),
    CctCase("C14_extreme_clamp_neg_pos",      False, True,  7.0,  1, 7, "extreme_clamp_neg_pos", 114),
    CctCase("C15_extreme_noclamp_neg_pos",    True,  False, 0.0, 14, 0, "extreme_clamp_neg_pos", 115),
    CctCase("C16_half0_zero_half1_active",    False, True,  7.0,  0, 4, "half0_zero_half1_active", 116),
    CctCase("C17_half1_zero_half0_active",    True,  True,  7.0, 15, 0, "half1_zero_half0_active", 117),
    CctCase("C18_boundary_kt7_only_spike",    False, False, 7.0,  2, 6, "boundary_kt7_only",     118),
    CctCase("C19_boundary_kt15_only_spike",   False, True,  0.0, 15, 7, "boundary_kt15_only",    119),
    CctCase("C20_boundary_kt0_kt8_first",     True,  False, 7.0,  1, 0, "boundary_kt0_kt8",      120),
    CctCase("C21_top8_tiebreak_all_equal",    False, True,  7.0,  0, 0, "top8_equal_tiebreak",   121),
    CctCase("C22_top8_tiebreak_slot7",        False, True,  7.0,  3, 7, "top8_equal_tiebreak",   122),
    CctCase("C23_shared_oscale_nonunit",      True,  True,  7.0,  5, 0, "shared_nonunit_oscale", 123),
    CctCase("C24_min_neg_x_max_pos_w",        False, False, 7.0, 15, 1, "min_neg_x_max_pos_w",   124),
)


def _gen_regime_vectors(case: CctCase) -> tuple[list[int], list[int], list[int], float, float, float, float, float]:
    rng = random.Random(case.seed)
    r = case.regime
    wg_sc = f32(rng.uniform(0.005, 0.08))
    wu_sc = f32(rng.uniform(0.005, 0.08))
    x_sc = f32(rng.uniform(0.01, 0.15))
    g_os = f32(1.37) if (case.has_shared and r == "shared_nonunit_oscale") else f32(1.0)
    u_os = f32(0.73) if (case.has_shared and r == "shared_nonunit_oscale") else f32(1.0)

    if r == "all_zero_u4":
        wg = [-8] * 2048
        wu = [-8] * 2048
        xv = [rng.randint(-127, 127) for _ in range(2048)]
    elif r == "all_max15_u4":
        wg = [7] * 2048
        wu = [7] * 2048
        xv = [rng.randint(-127, 127) for _ in range(2048)]
    elif r == "nibble_lo_0x0F_hi_0xF0":
        # Lo-nibble channels carry +7 (u=15), hi-nibble channels carry -8 (u=0) -> catches swap immediately
        wg = [7 if ((k // 16) % 2 == 0) else -8 for k in range(2048)]
        wu = [-8 if ((k // 16) % 2 == 0) else 7 for k in range(2048)]
        xv = [100 if ((k // 16) % 2 == 0) else -90 for k in range(2048)]
    elif r == "zero_x_scale":
        wg = [rng.randint(-8, 7) for _ in range(2048)]
        wu = [rng.randint(-8, 7) for _ in range(2048)]
        xv = [0] * 2048
        x_sc = f32(0.0)
    elif r == "extreme_clamp_neg_pos":
        wg = [7] * 2048
        wu = [-8] * 2048
        xv = [127] * 2048
        wg_sc = f32(0.5)
        wu_sc = f32(0.5)
        x_sc = f32(0.5)
    elif r == "half0_zero_half1_active":
        wg = [0] * 1024 + [rng.randint(-8, 7) for _ in range(1024)]
        wu = [0] * 1024 + [rng.randint(-8, 7) for _ in range(1024)]
        xv = [rng.randint(-127, 127) for _ in range(2048)]
    elif r == "half1_zero_half0_active":
        wg = [rng.randint(-8, 7) for _ in range(1024)] + [0] * 1024
        wu = [rng.randint(-8, 7) for _ in range(1024)] + [0] * 1024
        xv = [rng.randint(-127, 127) for _ in range(2048)]
    elif r == "boundary_kt7_only":
        # Non-zero ONLY at tile kt=7 (last tile of half=0, channels 7*128 .. 8*128-1)
        wg = [rng.randint(-8, 7) if (896 <= k < 1024) else 0 for k in range(2048)]
        wu = [rng.randint(-8, 7) if (896 <= k < 1024) else 0 for k in range(2048)]
        xv = [rng.randint(-127, 127) for _ in range(2048)]
    elif r == "boundary_kt15_only":
        # Non-zero ONLY at tile kt=15 (last tile of half=1, channels 1920..2047)
        wg = [rng.randint(-8, 7) if (1920 <= k < 2048) else 0 for k in range(2048)]
        wu = [rng.randint(-8, 7) if (1920 <= k < 2048) else 0 for k in range(2048)]
        xv = [rng.randint(-127, 127) for _ in range(2048)]
    elif r == "boundary_kt0_kt8":
        # Non-zero ONLY at first tiles of both halves (kt=0 and kt=8) -> catches missing pre-loop load
        wg = [rng.randint(-8, 7) if (k < 128 or (1024 <= k < 1152)) else 0 for k in range(2048)]
        wu = [rng.randint(-8, 7) if (k < 128 or (1024 <= k < 1152)) else 0 for k in range(2048)]
        xv = [rng.randint(-127, 127) for _ in range(2048)]
    elif r == "min_neg_x_max_pos_w":
        wg = [7] * 2048
        wu = [-8] * 2048
        xv = [-127] * 2048
    else:
        wg = [rng.randint(-8, 7) for _ in range(2048)]
        wu = [rng.randint(-8, 7) for _ in range(2048)]
        xv = [rng.randint(-127, 127) for _ in range(2048)]
    return wg, wu, xv, wg_sc, wu_sc, x_sc, g_os, u_os


def run_r3_cct_simulation() -> tuple[int, int]:
    """Run 24-case CCT bit-exact equivalence + 3 behavioral counterexample checks."""
    passed = 0
    for case in CCT_TABLE:
        # Validate INLINE_TOP8 tie-breaking when active
        if case.inline_top8 and not case.has_shared:
            if case.regime == "top8_equal_tiebreak":
                logits = [f32(1.25)] * 256
                ids, wts = sim_inline_top8(logits)
                assert ids == list(range(8)), f"{case.name}: tie-break failed {ids}"
                assert abs(sum(wts) - 1.0) < 1e-6
            else:
                rng = random.Random(case.seed + 777)
                logits = [f32(rng.uniform(-4.0, 4.0)) for _ in range(256)]
                ids, wts = sim_inline_top8(logits)
                assert len(set(ids)) == 8 and 0 <= ids[case.slot] < 256
                assert abs(sum(wts) - 1.0) < 1e-5

        wg, wu, xv, wg_sc, wu_sc, x_sc, g_os, u_os = _gen_regime_vectors(case)
        exact_g_dot = sum(w * x for w, x in zip(wg, xv))
        exact_u_dot = sum(w * x for w, x in zip(wu, xv))

        g_lanes, wg_sum = _pack_u4_row_and_sum(wg)
        u_lanes, wu_sum = _pack_u4_row_and_sum(wu)
        sx, x_sum = _pack_x_row_and_sum(xv)

        base = _sim_single_output_row(
            g_lanes, u_lanes, wg_sum, wu_sum, wg_sc, wu_sc, g_os, u_os, sx, x_sc, x_sum,
            case.clamp_limit, "baseline_1deep",
        )
        pp = _sim_single_output_row(
            g_lanes, u_lanes, wg_sum, wu_sum, wg_sc, wu_sc, g_os, u_os, sx, x_sc, x_sum,
            case.clamp_limit, "pingpong_2deep",
        )

        # (a) Exact signed dot-product identity
        assert pp[2] == exact_g_dot, f"{case.name}: sg_i={pp[2]} != exact={exact_g_dot}"
        assert pp[3] == exact_u_dot, f"{case.name}: su_i={pp[3]} != exact={exact_u_dot}"
        # (b) 0-ULP bit-exact equality vs 1-deep baseline
        assert base[:4] == pp[:4], f"{case.name}: int accum mismatch base={base[:4]} pp={pp[:4]}"
        assert f32_bits(base[4]) == f32_bits(pp[4]), (
            f"{case.name}: FP32 mismatch base={base[4]} (0x{f32_bits(base[4]):08x}) "
            f"!= pp={pp[4]} (0x{f32_bits(pp[4]):08x})"
        )
        passed += 1

    # --- 3 Behavioral Counterexamples (proving the simulator itself falsifies bugs) ---
    ce_passed = 0
    ce_case = CCT_TABLE[9]  # nibble_lo_0x0F_hi_0xF0 + distinct tiles
    wg, wu, xv, wg_sc, wu_sc, x_sc, g_os, u_os = _gen_regime_vectors(CCT_TABLE[0])
    g_lanes, wg_sum = _pack_u4_row_and_sum(wg)
    u_lanes, wu_sum = _pack_u4_row_and_sum(wu)
    sx, x_sum = _pack_x_row_and_sum(xv)

    # CE1: Unguarded tail reload MUST trap OOB at kt==7 / kt==15
    try:
        _sim_single_output_row(
            g_lanes, u_lanes, wg_sum, wu_sum, wg_sc, wu_sc, g_os, u_os, sx, x_sc, x_sum,
            7.0, "bug_unguarded_tail",
        )
        raise AssertionError("CE1 FAILED: unguarded tail reload did not raise OutOfBoundsWeightRead!")
    except OutOfBoundsWeightRead:
        ce_passed += 1

    # CE2: Reloading `g` before `ag` MUST corrupt `sg_i`
    base_res = _sim_single_output_row(
        g_lanes, u_lanes, wg_sum, wu_sum, wg_sc, wu_sc, g_os, u_os, sx, x_sc, x_sum, 7.0, "baseline_1deep"
    )
    clob_res = _sim_single_output_row(
        g_lanes, u_lanes, wg_sum, wu_sum, wg_sc, wu_sc, g_os, u_os, sx, x_sc, x_sum, 7.0, "bug_clobber_g"
    )
    assert clob_res[2] != base_res[2], "CE2 FAILED: clobber bug went undetected!"
    ce_passed += 1

    # CE3: Swapped lo/hi nibbles MUST corrupt `su_i` on alternating-nibble regime
    wg2, wu2, xv2, wg_sc2, wu_sc2, x_sc2, g_os2, u_os2 = _gen_regime_vectors(ce_case)
    g_l2, wg_s2 = _pack_u4_row_and_sum(wg2)
    u_l2, wu_s2 = _pack_u4_row_and_sum(wu2)
    sx2, x_s2 = _pack_x_row_and_sum(xv2)
    b2 = _sim_single_output_row(
        g_l2, u_l2, wg_s2, wu_s2, wg_sc2, wu_sc2, g_os2, u_os2, sx2, x_sc2, x_s2, 7.0, "baseline_1deep"
    )
    sw2 = _sim_single_output_row(
        g_l2, u_l2, wg_s2, wu_s2, wg_sc2, wu_sc2, g_os2, u_os2, sx2, x_sc2, x_s2, 7.0, "bug_swapped_nibble"
    )
    assert sw2[3] != b2[3], "CE3 FAILED: swapped nibble bug went undetected!"
    ce_passed += 1

    return passed, ce_passed


# ---------------------------------------------------------------------------
# R4: Adversarial Meta-QA (Golden Snapshot + 12 Targeted Negative Mutations)
# ---------------------------------------------------------------------------

GOLDEN_GU_SNIPPET = r"""
#if defined(__MUSA_BUILD__)
template <bool HAS_SHARED, bool INLINE_TOP8>
__global__ void __launch_bounds__(256, 4)
imma_u4_moe_decode_gu_sk2_256_kernel(const void* const* __restrict__ d_slots_layer,
                                     const float* __restrict__ rl, int n_expert,
                                     int32_t* __restrict__ d_ids, float* __restrict__ d_wts,
                                     const uint32_t* __restrict__ x_u32,
                                     const float* __restrict__ x_scales,
                                     const uint32_t* __restrict__ x_sums,
                                     float* __restrict__ h_buf,
                                     size_t gate_off, size_t up_off,
                                     size_t gu_scales_off, size_t gu_wsums_off,
                                     int rr, float clamp_limit,
                                     const uint8_t* __restrict__ sh_gate_base, size_t sh_g_sc_off, size_t sh_g_su_off,
                                     const uint8_t* __restrict__ sh_up_base, size_t sh_u_sc_off, size_t sh_u_su_off,
                                     float* __restrict__ sh_h_buf, float sh_clamp, float sh_g_scale, float sh_u_scale) {
    const int b32 = int(blockIdx.x);
    const int a = int(blockIdx.y);
    const int tid = int(threadIdx.x);
    const bool is_sh = HAS_SHARED && (a >= rr);
    const int tok = is_sh ? (a - rr) : (a >> 3);
    const int slot = a & 7;

    __shared__ uint32_t sx[512];
    int eid = 0;
    if constexpr (INLINE_TOP8) {
        __shared__ uint64_t sk[128];
        __shared__ int32_t s_eid;
        if (!is_sh) {
            uint64_t k0 = 0ULL, k1 = 0ULL;
            if (tid < 128) sk[tid] = (k0 > k1) ? k0 : k1;
            __syncthreads();
            eid = s_eid;
        } else {
            __syncthreads();
        }
    } else {
        __syncthreads();
        if (!is_sh) eid = d_ids[a];
    }

    const int half = tid >> 7;
    const int lt = tid & 127;
    const int k4 = lt & 3;
    const int b64 = b32 >> 1;
    const int lane_off = (b32 & 1) * 128 + lt;
    const uint4* wg_u4 = reinterpret_cast<const uint4*>(sh_gate_base);
    const uint4* wu_u4 = reinterpret_cast<const uint4*>(sh_up_base);

    const int kt_beg = half * 8;
    const int kt_end = kt_beg + 8;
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
}
#endif
"""


@dataclass(frozen=True)
class MutationCase:
    name: str
    transform: Callable[[str], str]
    expected_tag: str


MUTATIONS: tuple[MutationCase, ...] = (
    MutationCase(
        "M01_revert_to_1deep",
        lambda s: s.replace(
            "    uint4 g = wg_u4[w_base + size_t(kt_beg) * 256u];\n", ""
        ).replace(
            "        const uint4 u = wu_u4[o];\n",
            "        const uint4 g = wg_u4[o];\n        const uint4 u = wu_u4[o];\n",
        ).replace(
            "        if (kt + 1 < kt_end) g = wg_u4[o + 256u];\n", ""
        ),
        "[R1:PRELOOP_G]",
    ),
    MutationCase(
        "M02_missing_tail_guard",
        lambda s: s.replace(
            "if (kt + 1 < kt_end) g = wg_u4[o + 256u];",
            "g = wg_u4[o + 256u];",
        ),
        "[R1:GUARDED_RELOAD]",
    ),
    MutationCase(
        "M03_clobber_g_before_ag",
        lambda s: s.replace(
            "        const uint32_t* xp = sx + kt * 32 + k4;\n",
            "        const uint32_t* xp = sx + kt * 32 + k4;\n        if (kt + 1 < kt_end) g = wg_u4[o + 256u];\n",
        ).replace(
            "        if (kt + 1 < kt_end) g = wg_u4[o + 256u];\n        au = __dp4a(u.x",
            "        au = __dp4a(u.x",
        ),
        "[R1:ORDER_CLOBBER]",
    ),
    MutationCase(
        "M04_reload_after_au_no_overlap",
        lambda s: s.replace(
            "        if (kt + 1 < kt_end) g = wg_u4[o + 256u];\n", ""
        ).replace(
            "au = __dp4a((u.w >> 4) & 0x0F0F0F0Fu, xp[28], au);\n",
            "au = __dp4a((u.w >> 4) & 0x0F0F0F0Fu, xp[28], au);\n        if (kt + 1 < kt_end) g = wg_u4[o + 256u];\n",
        ),
        "[R1:ORDER_OVERLAP]",
    ),
    MutationCase(
        "M05_third_uint4_g_nxt",
        lambda s: s.replace(
            "if (kt + 1 < kt_end) g = wg_u4[o + 256u];",
            "uint4 g_nxt = g; if (kt + 1 < kt_end) g_nxt = wg_u4[o + 256u]; g = g_nxt;",
        ),
        "[R2:MAX_2_UINT4]",
    ),
    MutationCase(
        "M06_pin_x0_to_x7",
        lambda s: s.replace(
            "const uint32_t* xp = sx + kt * 32 + k4;\n",
            "const uint32_t* xp = sx + kt * 32 + k4;\n"
            "        const uint32_t x0 = xp[0], x1 = xp[4], x2 = xp[8], x3 = xp[12];\n"
            "        const uint32_t x4 = xp[16], x5 = xp[20], x6 = xp[24], x7 = xp[28];\n",
        ),
        "[R2:NO_PIN_X0_X7]",
    ),
    MutationCase(
        "M07_remove_pragma_unroll_1",
        lambda s: s.replace("#pragma unroll 1\n", ""),
        "[R2:UNROLL_1]",
    ),
    MutationCase(
        "M08_local_array_lmem_spill",
        lambda s: s.replace(
            "    unsigned int ag = 0u, au = 0u;\n",
            "    unsigned int ag = 0u, au = 0u;\n    uint32_t x_buf[8];\n",
        ),
        "[R2:ZERO_LMEM]",
    ),
    MutationCase(
        "M09_reintroduce_uint64_k7",
        lambda s: s.replace(
            "uint64_t k0 = 0ULL, k1 = 0ULL;",
            "uint64_t k0 = 0ULL, k1 = 0ULL, k2 = 0ULL, k7 = 0ULL;",
        ),
        "[R2:TOP8_48REG]",
    ),
    MutationCase(
        "M10_au_accidentally_uses_g",
        lambda s: s.replace(
            "au = __dp4a(u.x & 0x0F0F0F0Fu, xp[0],  au);",
            "au = __dp4a(g.x & 0x0F0F0F0Fu, xp[0],  au);",
        ),
        "[R1:au]",
    ),
    MutationCase(
        "M11_degraded_launch_bounds",
        lambda s: s.replace("__launch_bounds__(256, 4)", "__launch_bounds__(256, 2)"),
        "[R2:LAUNCH_BOUNDS]",
    ),
    MutationCase(
        "M12_comment_spoof_pingpong",
        lambda s: s.replace(
            "    uint4 g = wg_u4[w_base + size_t(kt_beg) * 256u];\n",
            "    // uint4 g = wg_u4[w_base + size_t(kt_beg) * 256u];\n",
        ).replace(
            "        if (kt + 1 < kt_end) g = wg_u4[o + 256u];\n",
            "        const uint4 g = wg_u4[o]; // if (kt + 1 < kt_end) g = wg_u4[o + 256u];\n",
        ),
        "[R1:PRELOOP_G]",
    ),
    MutationCase(
        "M13_wrong_o_stride_128",
        lambda s: s.replace(
            "const size_t o = w_base + size_t(kt) * 256u;",
            "const size_t o = w_base + size_t(kt) * 128u;",
        ),
        "[R1:O_STRIDE]",
    ),
    MutationCase(
        "M14_u_load_after_ag_breaks_overlap",
        lambda s: s.replace(
            "        const uint4 u = wu_u4[o];\n", ""
        ).replace(
            "        if (kt + 1 < kt_end) g = wg_u4[o + 256u];\n",
            "        if (kt + 1 < kt_end) g = wg_u4[o + 256u];\n        const uint4 u = wu_u4[o];\n",
        ),
        "[R1:ORDER_U_BEFORE_AG]",
    ),
)


def run_r4_meta_qa() -> tuple[int, int]:
    """Verify Golden snapshot passes 0 errors and all 12 adversarial mutations fail with exact tag."""
    golden_errs = audit_o09_gu_pingpong(GOLDEN_GU_SNIPPET)
    assert not golden_errs, f"Meta-QA FALSE POSITIVE on GOLDEN snapshot: {golden_errs}"

    # Also verify alternate valid pointer/index syntax passes (no brittle false positive)
    alt_golden = GOLDEN_GU_SNIPPET.replace(
        "if (kt + 1 < kt_end) g = wg_u4[o + 256u];",
        "if (kt + 1 < kt_end) { g = wg_u4[w_base + size_t(kt + 1) * 256u]; }",
    )
    alt_errs = audit_o09_gu_pingpong(alt_golden)
    assert not alt_errs, f"Meta-QA FALSE POSITIVE on alternate valid index form: {alt_errs}"

    caught = 0
    for mut in MUTATIONS:
        mutated = mut.transform(GOLDEN_GU_SNIPPET)
        assert mutated != GOLDEN_GU_SNIPPET, f"Meta-QA broken mutation `{mut.name}` (no-op transform)"
        m_errs = audit_o09_gu_pingpong(mutated)
        assert m_errs, f"Meta-QA FALSE NEGATIVE: mutation `{mut.name}` escaped audit!"
        assert any(mut.expected_tag in e for e in m_errs), (
            f"Meta-QA wrong diagnostic for `{mut.name}`: expected `{mut.expected_tag}`, got {m_errs}"
        )
        caught += 1
    return 2, caught


def main() -> int:
    print("=== Wave M1 (O-09) `gu_sk2_256` 0-VGPR Ping-Pong 2-Deep Adversarial TDD Suite ===")

    # 1. R3: Exact 24-case CCT simulation + 3 behavioral counterexamples
    cct_ok, ce_ok = run_r3_cct_simulation()
    print(f"[PASS] R3 CCT bit-exact simulation: {cct_ok}/{len(CCT_TABLE)} cases + {ce_ok}/3 counterexamples")

    # 2. R4: Meta-QA Golden + 12 adversarial negative mutations
    gold_ok, mut_ok = run_r4_meta_qa()
    print(f"[PASS] R4 Meta-QA self-audit: {gold_ok}/2 golden forms + {mut_ok}/{len(MUTATIONS)} mutations caught")

    # 3. Live repo static contract audit (R1 + R2)
    if not IMMA_U4_HIP.is_file():
        print(f"[FAIL] Missing source file: {IMMA_U4_HIP}", file=sys.stderr)
        return 2
    live_src = IMMA_U4_HIP.read_text(encoding="utf-8")
    live_errs = audit_o09_gu_pingpong(live_src)
    if live_errs:
        print(f"[RED] Live repo `{IMMA_U4_HIP.relative_to(ROOT)}` failed {len(live_errs)} O-09 contract check(s):")
        for err in live_errs:
            print(f"  - {err}")
        return 1

    print(f"[PASS] R1 + R2 Live repo `{IMMA_U4_HIP.relative_to(ROOT)}` satisfies full O-09 ping-pong contract!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
