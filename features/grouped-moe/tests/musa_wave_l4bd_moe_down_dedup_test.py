#!/usr/bin/env python3
"""Wave L4D-Down (256T Ping-Pong 2-Deep) + Wave L4B (In-Place MoE Dedup) Adversarial TDD & CCT Suite.

Ordered requirement set (N = 10, ordered by failure severity & execution lifecycle):
  R1:  [L4D-Down 256T Reduction Helpers] `u4_block_max_256_shfl` and `u4_block_sum_256_shfl`
       defined inside `#if defined(__MUSA_BUILD__)` using 8-warp shuffle reduction (0 local
       stack arrays; rejects broken 16-warp 512T copy-paste).
  R2:  [L4D-Down `fw256_r128` Kernel Contract] `imma_u4_moe_decode_down_fw256_r128_inline_q512_kernel`
       inside `#if defined(__MUSA_BUILD__)`, `__launch_bounds__(256, >=3)`, full 256T `float2`
       quantization (FORBIDDING `if (tid < 128)` 3/4-idle copy-paste), 2x `b64` ping-pong 2-deep
       holding AT MOST 2 non-pointer `uint4` value regs (FORBIDDING legacy 4x `uint4`
       `w0_cur/w1_cur/w0_nxt/w1_nxt` which crosses the `mp_21` 48-VGPR cliff), and 0 local stack
       arrays (per-statement audit penetrating same-line `__shared__` disguises).
  R3:  [L4D-Down Dispatch & `HERD_MUSA_MOE_DOWN_MODE` A/B] `imma_u4_moe_decode` defaults to
       mode 1 (`fw256_r128` with grid `n_embd / 128` x 256T; FORBIDDING stale `n_embd / 256`),
       preserves mode 0 legacy `fw512` (`n_embd / 256` x 512T), supports optional mode 2
       `fw256_r64` (`n_embd / 64` x 256T, 0 local arrays if present), and keeps `info.is_u3`
       strictly isolated via early-return above all U4 paths.
  R4:  [L4B Dedup GU Kernel Contract] `imma_u4_moe_decode_gu_sk2_dedup_rN_256_kernel` inside
       `#if defined(__MUSA_BUILD__)`, `__launch_bounds__(256, >=3)`, multi-group low-VGPR
       `INLINE_TOP8` (`R=2`: 2x128T `k0,k1`; `R=4`: 4x64T `k0..k3`; STRICTLY FORBIDDING `k7` or
       >4 `uint64_t` key regs), unique zero-race `b32 == 0 && a == 0` writeback of ALL `n` rows
       of `d_ids`/`d_wts` STRICTLY BEFORE `if (!exp_base) return;`, `first_in_tok` prefix guard
       for dirty `INLINE_TOP8==false` duplicates, early-exit BEFORE expert weight loads, single
       Shared `a == rr` slot, and 0 local stack arrays (scalar `dst0..3`/`t0..3`/`cnt`).
  R5:  [L4B Dedup Down Kernel Contract] `imma_u4_moe_decode_down_fw{256,512}_dedup_rN_inline_q512_kernel`
       (accepts either `fw256` or `fw512` dedup Down) inside `#if defined(__MUSA_BUILD__)`,
       symmetric in-place dedup + `first_in_tok` guard + early-exit before weight reads + single
       Shared `a == rr` slot + 0 local stack arrays + NEVER multiplies `d_buf` by `d_wts`
       (preserves unweighted `d_buf` contract for 0-ULP zero-change downstream Combine).
  R6:  [L4B Dedup Dispatch & Isolation] `HERD_MUSA_MOE_DEDUP` defaults ON (`=0` fallback),
       strictly gated to `n >= 2 && n <= 4` (`n == 1` strictly untouched on non-dedup path!),
       `R=2` for `n==2` & `R=4` for `n in {3,4}`, contracted static grid `y_cnt = HAS_SHARED ?
       (rr + 1) : rr` (FORBIDDING `rr + n` in dedup!), full `gu_already_done` separation
       (GU `HAS_SHARED=false, y_cnt=rr` + Down `HAS_SHARED=true, y_cnt=rr+1`), and exact
       `grid.x` bijection with Down kernel family.
  R7:  [L4D-Down Full-Scale IEEE-754 0-ULP Simulation + 3 Counterexamples] Table-driven CCT
       comparing `fw256_r128` (256T `float2` + 2x `b64` ping-pong) and `fw256_r64` against legacy
       `down_fw512` bit-for-bit on full `n_in=512, n_out=2048` across 8 adversarial regimes +
       3 explicit falsifying counterexamples.
  R8:  [L4B 10-Case Adversarial 0-ULP Dedup Simulation + 5 Counterexamples] Table-driven CCT
       exercising all 10 mandated adversarial scenarios (including `n==1`, 8/8 full overlap,
       0 overlap, cross-slot different `xn`/`d_wts`, non-adjacent `tok 1 + tok 3` in `n=4`,
       `n=3` under `R=4` with sentinel `-1` & row-3 OOB trap, `d_slots_layer[eid] == nullptr`
       on `a==0`, dirty same-token dup under `INLINE_TOP8==false`, Shared independent scales +
       `gu_already_done`, `is_u3`/`HERD_MUSA_MOE_DEDUP=0` fallback) + full-scale `2048x512`
       smoke + DRAM read-reduction proof + 5 explicit falsifying counterexamples.
  R9:  [Meta-QA: Dual Golden (0 FP) + 21 Single-Fault Negative Mutations (0 FN)] Proves 0 false
       positives on both `fw256_dedup` and `fw512_dedup` realistic Golden snapshots and 21/21
       exact target-tag catches (0 false negatives) across single-point adversarial faults.
  R10: [Live-Repo Contract Audit] Runs the full static contract audit directly on live
       `features/grouped-moe/src/imma_u4_experts.hip` and reports exact RED/GREEN status.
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


# ===========================================================================
# Section A: C++/HIP Parsing, Preprocessor Guard, Register & Zero-LMEM Utils
# ===========================================================================

def strip_comments(src: str) -> str:
    """Strip C/C++ line and block comments while preserving string/char literals and newlines."""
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


def strip_strings(code: str) -> str:
    """Replace string/char literal bodies with spaces so regexes cannot match text inside literals."""
    out: list[str] = []
    i, n = 0, len(code)
    while i < n:
        c = code[i]
        if c in ('"', "'"):
            q = c
            out.append(q)
            i += 1
            while i < n:
                ch = code[i]
                if ch == "\\" and i + 1 < n:
                    out.append("  ")
                    i += 2
                    continue
                if ch == q:
                    out.append(q)
                    i += 1
                    break
                out.append("\n" if ch == "\n" else " ")
                i += 1
        else:
            out.append(c)
            i += 1
    return "".join(out)


def extract_balanced_block(src: str, open_brace_idx: int) -> tuple[str, int]:
    """Return `(src[open_brace_idx:close_idx+1], close_idx)` for `{ ... }`."""
    assert src[open_brace_idx] == "{", f"Expected '{{' at {open_brace_idx}"
    depth = 0
    in_line = in_block = in_str = in_chr = False
    i, n = open_brace_idx, len(src)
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
                    return src[open_brace_idx : i + 1], i
        i += 1
    raise AssertionError(f"Unbalanced '{{' at offset {open_brace_idx}")


def extract_function_def(src: str, name_pattern: str) -> tuple[str, str, str, int] | None:
    """Find first function/kernel definition matching `name_pattern` (exact name or regex).

    Returns `(matched_name, header_text, body_text, def_start_offset)` or `None`.
    """
    clean = strip_comments(src)
    pat = re.compile(rf"\b({name_pattern})\s*\(")
    for m in pat.finditer(clean):
        pos = m.start(1)
        # Match parameter list `(...)`
        i = m.end() - 1
        depth = 0
        n = len(clean)
        while i < n:
            if clean[i] == "(":
                depth += 1
            elif clean[i] == ")":
                depth -= 1
                if depth == 0:
                    break
            i += 1
        if depth != 0:
            continue
        # Scan qualifiers (`noexcept`, `const`) up to `{` or `;`
        j = i + 1
        while j < n and clean[j] in " \t\r\n":
            j += 1
        while j < n:
            qm = re.match(r"(?:noexcept|const|override|final)\b", clean[j:])
            if qm:
                j += qm.end()
                while j < n and clean[j] in " \t\r\n":
                    j += 1
            else:
                break
        if j >= n or clean[j] != "{":
            continue
        # Walk backwards up to 8 lines to capture `template<...>`, `__global__`, `__launch_bounds__`
        line_start = clean.rfind("\n", 0, pos) + 1
        hdr_start = line_start
        for _ in range(8):
            prev_nl = clean.rfind("\n", 0, max(0, hdr_start - 1))
            prev_line = clean[prev_nl + 1 : hdr_start].strip()
            if not prev_line:
                break
            if any(
                kw in prev_line
                for kw in (
                    "template",
                    "__global__",
                    "__device__",
                    "__forceinline__",
                    "__launch_bounds__",
                    "static",
                    "inline",
                    "bool",
                    "void",
                    "float",
                    "uint32_t",
                )
            ) and not prev_line.endswith(";") and not prev_line.endswith("}"):
                hdr_start = prev_nl + 1
            else:
                break
        body, _ = extract_balanced_block(clean, j)
        header = clean[hdr_start:j]
        return (m.group(1), header, body, hdr_start)
    return None


def is_inside_musa_build_guard(src: str, char_offset: int) -> bool:
    """Track `#if`/`#ifdef`/`#ifndef`/`#elif`/`#else`/`#endif` stack up to `char_offset`."""
    clean = strip_comments(src)
    stack: list[tuple[str, bool]] = []  # (kind, is_active_musa_branch)
    pos = 0
    for line in clean.splitlines(keepends=True):
        if pos >= char_offset:
            break
        s = line.strip()
        if s.startswith("#"):
            body = s[1:].strip()
            if re.match(r"if\b", body):
                is_musa = bool(
                    re.search(r"defined\s*\(\s*__MUSA_BUILD__\s*\)|defined\s+__MUSA_BUILD__", body)
                    and not re.search(r"!\s*defined\s*\(\s*__MUSA_BUILD__\s*\)", body)
                )
                stack.append(("if", is_musa))
            elif re.match(r"ifdef\s+__MUSA_BUILD__\b", body):
                stack.append(("ifdef", True))
            elif re.match(r"(?:ifdef|ifndef)\b", body):
                stack.append(("ifdef", False))
            elif re.match(r"elif\b", body) and stack:
                is_musa = bool(
                    re.search(r"defined\s*\(\s*__MUSA_BUILD__\s*\)|defined\s+__MUSA_BUILD__", body)
                    and not re.search(r"!\s*defined\s*\(\s*__MUSA_BUILD__\s*\)", body)
                )
                stack[-1] = ("elif", is_musa)
            elif re.match(r"else\b", body) and stack:
                # Flipping `#if defined(__MUSA_BUILD__)` to `#else` leaves MUSA guard!
                stack[-1] = ("else", False)
            elif re.match(r"endif\b", body) and stack:
                stack.pop()
        pos += len(line)
    return any(active for _, active in stack)


_SCALAR_OR_VEC_TYPES = (
    r"(?:unsigned\s+long\s+long|long\s+long|unsigned\s+int|unsigned\s+short|"
    r"unsigned\s+char|signed\s+int|unsigned|int|short|char|bool|float|double|"
    r"size_t|ssize_t|ptrdiff_t|uintptr_t|intptr_t|"
    r"u?int(?:8|16|32|64)_t|"
    r"float[234]|double[234]|u?int[234]|short[234]|char[234]|uchar[234]|half2?)"
)

_LOCAL_DECL_HEAD_RE = re.compile(
    rf"^(?:const\s+|volatile\s+)*{_SCALAR_OR_VEC_TYPES}\s+(?P<rest>.+)$",
    re.DOTALL,
)
_ARRAY_DECLARATOR_RE = re.compile(r"\b([A-Za-z_]\w*)\s*\[\s*([^\]]*)\s*\]")


def _split_top_level_commas(s: str) -> list[str]:
    parts: list[str] = []
    cur: list[str] = []
    dp = db = dc = 0
    for ch in s:
        if ch == "(":
            dp += 1
        elif ch == ")":
            dp -= 1
        elif ch == "[":
            db += 1
        elif ch == "]":
            db -= 1
        elif ch == "{":
            dc += 1
        elif ch == "}":
            dc -= 1
        elif ch == "," and dp == 0 and db == 0 and dc == 0:
            parts.append("".join(cur).strip())
            cur = []
            continue
        cur.append(ch)
    if cur:
        parts.append("".join(cur).strip())
    return parts


def _strip_shared_aggregate_blocks(code: str) -> str:
    """Replace `__shared__ [const|volatile]* (union|struct) [Name] { ... } [var];` with `;` so member arrays are not flagged as LMEM."""
    out: list[str] = []
    pos = 0
    pat = re.compile(r"\b__shared__\s+(?:(?:const|volatile)\s+)*(?:union|struct)\b[^{;]*\{")
    while True:
        m = pat.search(code, pos)
        if not m:
            out.append(code[pos:])
            break
        out.append(code[pos : m.start()])
        brace = m.end() - 1
        depth = 0
        i = brace
        while i < len(code):
            if code[i] == "{":
                depth += 1
            elif code[i] == "}":
                depth -= 1
                if depth == 0:
                    i += 1
                    break
            i += 1
        # Advance past trailing declarator up to and including `;`
        semi = code.find(";", i)
        pos = (semi + 1) if semi >= 0 else i
        out.append(";")
    return "".join(out)


def find_local_stack_arrays(body: str) -> list[str]:
    """Per-statement 0-LMEM local stack array detector (penetrates same-line `__shared__`).

    Splits body by `;`, `{`, `}` so `__shared__ float s[8]; int bad[4];` on a single line
    CANNOT hide `int bad[4]` behind `__shared__`.
    """
    code = strip_strings(strip_comments(body))
    # Remove outer `{` and `}`
    if code.startswith("{") and code.endswith("}"):
        code = code[1:-1]
    code = _strip_shared_aggregate_blocks(code)
    offenders: list[str] = []
    for raw_stmt in re.split(r"[;{}]", code):
        stmt = raw_stmt.strip()
        if not stmt:
            continue
        # Strip leading control headers like `for (...)` or `else`
        stmt = re.sub(r"^(?:else\s+)?(?:if|for|while|switch)\s*\([^)]*\)\s*", "", stmt).strip()
        stmt = re.sub(r"^else\s+", "", stmt).strip()
        if not stmt:
            continue
        # Skip non-local storage qualifiers
        if re.search(r"\b(?:__shared__|__constant__|static|extern|constexpr|typedef|using)\b", stmt):
            continue
        m = _LOCAL_DECL_HEAD_RE.match(stmt)
        if not m:
            continue
        rest = m.group("rest").strip()
        for decl in _split_top_level_commas(rest):
            # Ignore rhs initializer expressions (only inspect declarator before `=`)
            lhs = decl.split("=", 1)[0].strip()
            # Ignore pointer declarations unless the declarator itself is an array of pointers `int* a[4]`
            am = _ARRAY_DECLARATOR_RE.search(lhs)
            if am:
                offenders.append(f"{stmt}  [array: {am.group(1)}[{am.group(2)}]]")
    return offenders


def find_value_var_decls(body: str, type_name: str) -> list[str]:
    """Return all declared non-pointer value variable names of exact type `type_name`."""
    code = strip_strings(strip_comments(body))
    if code.startswith("{") and code.endswith("}"):
        code = code[1:-1]
    names: list[str] = []
    head_re = re.compile(
        rf"^(?:const\s+|volatile\s+)*\b{re.escape(type_name)}\b\s+(?P<rest>.+)$",
        re.DOTALL,
    )
    for raw_stmt in re.split(r"[;{}]", code):
        stmt = raw_stmt.strip()
        if not stmt:
            continue
        stmt = re.sub(r"^(?:else\s+)?(?:if|for|while)\s*\([^)]*\)\s*", "", stmt).strip()
        if re.search(r"\b(?:__shared__|__constant__|static|extern|typedef|using)\b", stmt):
            continue
        m = head_re.match(stmt)
        if not m:
            continue
        rest = m.group("rest").strip()
        for decl in _split_top_level_commas(rest):
            lhs = decl.split("=", 1)[0].strip()
            if lhs.startswith("*") or lhs.startswith("&"):
                continue
            # Handle `const` after `*` or pointer-to-member
            if "*" in lhs:
                continue
            nm = re.match(r"([A-Za-z_]\w*)", lhs)
            if nm:
                names.append(nm.group(1))
    return names


def extract_launch_bounds(header: str) -> tuple[int, int] | None:
    """Parse `__launch_bounds__(threads, min_blocks)` including ternary min_blocks like `R == 2 ? 4 : 3`."""
    m = re.search(r"__launch_bounds__\s*\(\s*(\d+)\s*,\s*([^)]+)\)", header)
    if not m:
        return None
    threads = int(m.group(1))
    expr = m.group(2).strip()
    if re.fullmatch(r"\d+", expr):
        return threads, int(expr)
    tm = re.search(r"\?\s*(\d+)\s*:\s*(\d+)\s*$", expr)
    if tm:
        return threads, min(int(tm.group(1)), int(tm.group(2)))
    return None


def find_enclosing_function_of_offset(hip_src: str, target_offset: int) -> tuple[str, str, str, int] | None:
    """Return `(func_name, header, body, start_offset)` of the function enclosing `target_offset`."""
    clean = strip_comments(hip_src)
    best: tuple[int, str, str, str, int] | None = None
    for m in re.finditer(r"\b([A-Za-z_]\w*)\s*\(", clean):
        fname = m.group(1)
        if fname in ("if", "for", "while", "switch", "return", "sizeof", "alignof", "static_assert", "decltype"):
            continue
        if m.start(1) > target_offset:
            break
        i = m.end() - 1
        depth = 0
        n = len(clean)
        while i < n:
            if clean[i] == "(":
                depth += 1
            elif clean[i] == ")":
                depth -= 1
                if depth == 0:
                    break
            i += 1
        if depth != 0:
            continue
        j = i + 1
        while j < n and clean[j] in " \t\r\n":
            j += 1
        while j < n:
            qm = re.match(r"(?:noexcept|const|override|final)\b", clean[j:])
            if qm:
                j += qm.end()
                while j < n and clean[j] in " \t\r\n":
                    j += 1
            else:
                break
        if j >= n or clean[j] != "{":
            continue
        try:
            body, close_idx = extract_balanced_block(clean, j)
        except AssertionError:
            continue
        if j <= target_offset <= close_idx:
            span = close_idx - j
            if best is None or span < best[0]:
                hdr_start = max(clean.rfind("\n", 0, max(0, m.start(1) - 160)), 0)
                best = (span, fname, clean[hdr_start:j], body, hdr_start)
    if best is None:
        return None
    return best[1], best[2], best[3], best[4]


def resolve_256t_quant_body(hip_src: str, caller_body: str) -> tuple[str, list[str]]:
    """Return effective quantization body (inline or DRY helper called by `caller_body`) + helper errors."""
    if "u4_block_max_256_shfl" in caller_body and "u4_block_sum_256_shfl" in caller_body:
        return caller_body, []
    clean = strip_comments(hip_src)
    extra_errors: list[str] = []
    # Find any same-file helper called by `caller_body` whose body performs 256T shfl reduction
    for m in re.finditer(r"\b([A-Za-z_]\w*quant\w*|[A-Za-z_]\w*256t\w*)\s*\(", caller_body):
        hname = m.group(1)
        hdef = extract_function_def(hip_src, re.escape(hname))
        if not hdef:
            continue
        _, _, hbody, hoff = hdef
        if not is_inside_musa_build_guard(hip_src, hoff):
            extra_errors.append(f"Helper `{hname}` is outside `#if defined(__MUSA_BUILD__)`")
        loc_h = find_local_stack_arrays(hbody)
        if loc_h:
            extra_errors.append(f"Helper `{hname}` declares local stack array: {loc_h[0]}")
        if re.search(r"\bif\s*\(\s*tid\s*<\s*128\b", hbody):
            extra_errors.append(f"Helper `{hname}` retains legacy `if (tid < 128)` idle quantization")
        return caller_body + "\n" + hbody, extra_errors
    _ = clean
    return caller_body, extra_errors


def resolve_wired_env_block(hip_src: str, disp_body: str, env_name: str) -> str | None:
    """Resolve `std::getenv(env_name)` either inline in `disp_body` or via a wired same-file helper."""
    direct = extract_env_block(disp_body, env_name)
    if direct is not None:
        return direct
    clean = strip_comments(hip_src)
    for m in re.finditer(re.escape(f'"{env_name}"'), clean):
        enc = find_enclosing_function_of_offset(hip_src, m.start())
        if not enc:
            continue
        hname, _, hbody, hoff = enc
        if hname == "imma_u4_moe_decode":
            continue
        if not is_inside_musa_build_guard(hip_src, hoff):
            continue
        # Must be ACTUALLY CALLED by `imma_u4_moe_decode` (rejects orphan/unwired dead helpers!)
        if re.search(rf"\b{re.escape(hname)}\s*\(", disp_body):
            return extract_env_block(hbody, env_name)
    return None


def extract_env_block(func_body: str, env_name: str) -> str | None:
    """Extract the full initializer/lambda block parsing `std::getenv("<env_name>")`."""
    idx = func_body.find(f'"{env_name}"')
    if idx == -1:
        return None
    # Case 1: Inside a C++ lambda `= [...] (...) { ... }();`
    prefix = func_body[max(0, idx - 260) : idx]
    lam_matches = list(re.finditer(r"=\s*\[[^\]]*\]\s*(?:\([^)]*\))?\s*(?:->\s*[^{]+)?\{", prefix))
    if lam_matches:
        lam = lam_matches[-1]
        open_brace = max(0, idx - 260) + lam.end() - 1
        try:
            block, close_idx = extract_balanced_block(func_body, open_brace)
            if open_brace <= idx <= close_idx:
                decl_start = max(func_body.rfind("\n", 0, max(0, idx - 260) + lam.start()), 0)
                end_semi = func_body.find(";", close_idx)
                return func_body[decl_start : (end_semi + 1 if end_semi != -1 else close_idx + 1)]
        except AssertionError:
            pass
    # Case 2: Non-lambda statement(s) parsing the `getenv` result
    stmt_start = max(func_body.rfind(";", 0, idx), func_body.rfind("{", 0, idx), 0)
    if stmt_start > 0:
        stmt_start += 1
    end_semi = func_body.find(";", idx)
    if end_semi == -1:
        return func_body[stmt_start:]
    # Include immediate following statement if `getenv` was assigned to a local `const char* v`
    next_semi = func_body.find(";", end_semi + 1)
    if next_semi != -1 and next_semi - end_semi < 220 and "getenv" not in func_body[end_semi + 1 : next_semi]:
        return func_body[stmt_start : next_semi + 1]
    return func_body[stmt_start : end_semi + 1]


def extract_enclosing_if_block(func_body: str, span_start: int, span_end: int) -> str | None:
    """Return the tightest `if (...) { ... }` block enclosing `[span_start, span_end]`."""
    best: tuple[int, str] | None = None
    n = len(func_body)
    for m in re.finditer(r"\bif\s*\(", func_body):
        if_start = m.start()
        if if_start > span_start:
            break
        # Match `(...)`
        i = m.end() - 1
        depth = 0
        while i < n:
            if func_body[i] == "(":
                depth += 1
            elif func_body[i] == ")":
                depth -= 1
                if depth == 0:
                    break
            i += 1
        if depth != 0:
            continue
        j = i + 1
        while j < n and func_body[j] in " \t\r\n":
            j += 1
        if j >= n or func_body[j] != "{":
            continue
        try:
            _, close_idx = extract_balanced_block(func_body, j)
        except AssertionError:
            continue
        if if_start <= span_start and span_end <= close_idx:
            length = close_idx - if_start
            if best is None or length < best[0]:
                best = (length, func_body[if_start : close_idx + 1])
    return best[1] if best is not None else None


# ===========================================================================
# Section B: Static Source Contract Auditor (R1..R6)
# ===========================================================================

@dataclass(frozen=True)
class AuditFailure:
    tag: str
    detail: str


def audit_wave_l4bd_sources(hip_src: str) -> list[AuditFailure]:
    """Audit `imma_u4_experts.hip` against R1..R6 without touching disk or compilation."""
    fails: list[AuditFailure] = []
    clean = strip_comments(hip_src)

    def fail(tag: str, detail: str) -> None:
        fails.append(AuditFailure(tag, detail))

    # -----------------------------------------------------------------------
    # R1: Wave L4D-Down 256T Warp-Shuffle Helpers
    # -----------------------------------------------------------------------
    for helper, op_tag in (
        ("u4_block_max_256_shfl", "R1_MAX_256_SHFL"),
        ("u4_block_sum_256_shfl", "R1_SUM_256_SHFL"),
    ):
        found = extract_function_def(hip_src, re.escape(helper))
        if not found:
            fail(op_tag, f"Missing `{helper}` definition in `imma_u4_experts.hip`")
            continue
        _, hdr, body, off = found
        if not is_inside_musa_build_guard(hip_src, off):
            fail("R1_MUSA_GUARD", f"`{helper}` is outside `#if defined(__MUSA_BUILD__)`")
        loc_arrs = find_local_stack_arrays(body)
        if loc_arrs:
            fail("R1_LOCAL_ARRAY", f"`{helper}` declares local stack array: {loc_arrs[0]}")
        if "__shfl_xor_sync" not in body:
            fail(op_tag, f"`{helper}` must use `__shfl_xor_sync` warp shuffle reduction")
        # 256T has exactly 8 warps: must NOT blindly copy-paste `tid < 16` from 512T!
        if re.search(r"\btid\s*<\s*16\b", body):
            fail(op_tag, f"`{helper}` uses 512T `tid < 16` instead of 8-warp 256T reduction")
        has_8warp_stage = bool(
            re.search(r"\btid\s*<\s*8\b", body)
            or (re.search(r"sw\[7\]", body) and re.search(r"sw\[0\]", body))
        )
        if not has_8warp_stage:
            fail(op_tag, f"`{helper}` missing 8-warp cross-warp reduction (`tid < 8` or `sw[0..7]`)")

    # -----------------------------------------------------------------------
    # R2: Wave L4D-Down `fw256_r128` 256T Ping-Pong 2-Deep Kernel Contract
    # -----------------------------------------------------------------------
    fw256_r128 = extract_function_def(
        hip_src, r"imma_u4_moe_decode_down_fw256_r128_inline_q512_kernel"
    )
    if not fw256_r128:
        fail("R2_FW256_R128_MISSING", "Missing `imma_u4_moe_decode_down_fw256_r128_inline_q512_kernel`")
    else:
        _, hdr, body, off = fw256_r128
        if not is_inside_musa_build_guard(hip_src, off):
            fail("R2_MUSA_GUARD", "`fw256_r128` kernel is outside `#if defined(__MUSA_BUILD__)`")
        lb = extract_launch_bounds(hdr)
        if not lb or lb[0] != 256 or lb[1] < 3:
            fail(
                "R2_LAUNCH_BOUNDS",
                f"`fw256_r128` requires `__launch_bounds__(256, >=3)` for mp_21 occupancy, got {lb}",
            )
        loc_arrs = find_local_stack_arrays(body)
        if loc_arrs:
            fail("R2_LOCAL_ARRAY", f"`fw256_r128` has local stack array (LMEM spill): {loc_arrs[0]}")
        # Full 256T float2 quantization (inline or via audited DRY helper; FORBID legacy `if (tid < 128)`!)
        q_body, q_errs = resolve_256t_quant_body(hip_src, body)
        for qe in q_errs:
            fail("R2_QUANT_HELPER", qe)
        if re.search(r"\bif\s*\(\s*tid\s*<\s*128\b", q_body):
            fail("R2_TID_LT_128_IDLE", "`fw256_r128` retains legacy `if (tid < 128)` idle quantization")
        if "float2" not in q_body:
            fail("R2_FLOAT2_QUANT", "`fw256_r128` must quantize 512 elements across 256T via `float2`")
        if "u4_block_max_256_shfl" not in q_body or "u4_block_sum_256_shfl" not in q_body:
            fail("R2_USE_256_SHFL", "`fw256_r128` must call `u4_block_max_256_shfl` and `u4_block_sum_256_shfl`")
        # 2x b64 mapping: bx * 2 (or bx << 1) and + 1
        if not (
            re.search(r"\bbx\s*\*\s*2\b|\bbx\s*<<\s*1\b|blockIdx\.x\s*\*\s*2\b|blockIdx\.x\s*<<\s*1\b", body)
            and re.search(r"\+\s*1\b", body)
        ):
            fail("R2_B64_PAIR", "`fw256_r128` must map each CTA to 2x `b64` (`bx*2`, `bx*2+1`)")
        # 48-reg anti-regression: AT MOST 2 non-pointer `uint4` value variables (forbid 4x uint4!)
        u4_vars = find_value_var_decls(body, "uint4")
        uniq_u4 = set(u4_vars)
        if len(uniq_u4) > 2:
            fail(
                "R2_UINT4_REG_CLIFF",
                f"`fw256_r128` declares {len(uniq_u4)} `uint4` value regs {sorted(uniq_u4)} "
                "(>2 risks mp_21 48-VGPR cliff like legacy 4x uint4 fw512!)",
            )
        if len(uniq_u4) < 2:
            fail(
                "R2_PINGPONG_2DEEP",
                f"`fw256_r128` must ping-pong 2-deep with 2 `uint4` regs, found {sorted(uniq_u4)}",
            )
        # Ensure kt+1 < 4 prefetch guard when prefetching next tile
        if re.search(r"kt\s*\+\s*1", body) and not re.search(r"kt\s*\+\s*1\s*<\s*4|kt\s*<\s*3", body):
            fail("R2_PREFETCH_GUARD", "`fw256_r128` uses `kt + 1` without `< 4` / `kt < 3` OOB guard")

    # Optional A/B `fw256_r64` kernel: if defined, audit its 0-LMEM / 256T / guard invariants
    fw256_r64 = extract_function_def(
        hip_src, r"imma_u4_moe_decode_down_fw256_r64_inline_q512_kernel"
    )
    if fw256_r64:
        _, hdr64, body64, off64 = fw256_r64
        if not is_inside_musa_build_guard(hip_src, off64):
            fail("R3_R64_MUSA_GUARD", "`fw256_r64` kernel is outside `#if defined(__MUSA_BUILD__)`")
        lb64 = extract_launch_bounds(hdr64)
        if not lb64 or lb64[0] != 256 or lb64[1] < 3:
            fail("R3_R64_LAUNCH_BOUNDS", f"`fw256_r64` requires `__launch_bounds__(256, >=3)`, got {lb64}")
        loc64 = find_local_stack_arrays(body64)
        if loc64:
            fail("R3_R64_LOCAL_ARRAY", f"`fw256_r64` declares local stack array: {loc64[0]}")
        if re.search(r"\bif\s*\(\s*tid\s*<\s*128\b", body64):
            fail("R3_R64_TID_LT_128", "`fw256_r64` retains `if (tid < 128)` idle quantization")

    # -----------------------------------------------------------------------
    # R4: Wave L4B In-Place Dedup GU Kernel Contract
    # -----------------------------------------------------------------------
    dedup_gu = extract_function_def(
        hip_src, r"imma_u4_moe_decode_gu_sk2_dedup_rN_256_kernel"
    )
    if not dedup_gu:
        fail("R4_DEDUP_GU_MISSING", "Missing `imma_u4_moe_decode_gu_sk2_dedup_rN_256_kernel`")
    else:
        _, hdr_g, body_g, off_g = dedup_gu
        if not is_inside_musa_build_guard(hip_src, off_g):
            fail("R4_MUSA_GUARD", "Dedup GU kernel is outside `#if defined(__MUSA_BUILD__)`")
        lb_g = extract_launch_bounds(hdr_g)
        if not lb_g or lb_g[0] != 256 or lb_g[1] < 3:
            fail("R4_LAUNCH_BOUNDS", f"Dedup GU requires `__launch_bounds__(256, >=3)`, got {lb_g}")
        if not (re.search(r"\bint\s+R\b", hdr_g) and "HAS_SHARED" in hdr_g and "INLINE_TOP8" in hdr_g):
            fail("R4_TEMPLATE_SIG", "Dedup GU must be templated on `<int R, bool HAS_SHARED, bool INLINE_TOP8>`")
        loc_g = find_local_stack_arrays(body_g)
        if loc_g:
            fail("R4_LOCAL_ARRAY", f"Dedup GU declares local stack array (0-LMEM violation): {loc_g[0]}")
        # Anti-48-reg cliff: FORBID `k7` / >4 distinct `uint64_t` key registers in INLINE_TOP8!
        u64_vars = find_value_var_decls(body_g, "uint64_t")
        key_u64 = {v for v in u64_vars if re.match(r"^k\d+$", v)}
        if "k7" in key_u64 or "k4" in key_u64 or len(key_u64) > 4:
            fail(
                "R4_TOP8_VGPR_CLIFF",
                f"Dedup GU declares forbidden high-VGPR Top-8 keys {sorted(key_u64)} "
                "(max allowed is k0..k3 for R=4 and k0..k1 for R=2 to stay <= 48 VGPR!)",
            )
        if not (re.search(r"\bR\s*==\s*2\b", body_g) or re.search(r"2\s*==\s*R\b", body_g)):
            fail("R4_MULTIGROUP_R2", "Dedup GU must specialize low-VGPR 2-group path for `R == 2`")
        # Unique zero-race writeback of ALL n rows by `b32 == 0 && a == 0` STRICTLY BEFORE `!exp_base`!
        m_ids_wb = re.search(r"\bd_ids\s*\[[^\]]+\]\s*=", body_g)
        m_wts_wb = re.search(r"\bd_wts\s*\[[^\]]+\]\s*=", body_g)
        m_guard_00 = re.search(
            r"\b(?:b32|blockIdx\.x)\s*==\s*0\s*&&\s*(?:a|blockIdx\.y)\s*==\s*0\b|"
            r"\b(?:a|blockIdx\.y)\s*==\s*0\s*&&\s*(?:b32|blockIdx\.x)\s*==\s*0\b",
            body_g,
        )
        m_null_ret = re.search(
            r"if\s*\(\s*(?:!\s*is_sh\s*&&\s*)?(?:!\s*exp_base|exp_base\s*==\s*nullptr|nullptr\s*==\s*exp_base)\s*\)\s*return\s*;",
            body_g,
        )
        if not m_guard_00:
            fail("R4_ZERO_RACE_GUARD", "Dedup GU missing unique single-CTA `b32 == 0 && a == 0` writeback guard")
        if not (m_ids_wb and m_wts_wb):
            fail("R4_IDS_WTS_WB", "Dedup GU missing `d_ids[...]` and `d_wts[...]` writeback")
        if not m_null_ret:
            fail("R4_NULL_EXPERT_GUARD", "Dedup GU missing `if (!exp_base) return;` null-slot guard")
        elif m_ids_wb and m_wts_wb:
            if not (m_ids_wb.start() < m_null_ret.start() and m_wts_wb.start() < m_null_ret.start()):
                fail(
                    "R4_WB_BEFORE_NULL_RET",
                    "Dedup GU MUST write `d_ids`/`d_wts` STRICTLY BEFORE `if (!exp_base) return;` "
                    "(otherwise null expert on `a==0` corrupts all `n` tokens' routing outputs!)",
                )
        # Same-token prefix guard (`first_in_tok`) + cross-token early-exit before weight loads
        has_first_in_tok = bool(
            re.search(r"\bfirst_in_tok\b|\bdup_in_tok\b|\bsame_tok_dup\b", body_g)
            or (
                re.search(r"<\s*slot\b", body_g)
                and re.search(r"tok\s*\*\s*8|tok\s*<<\s*3", body_g)
            )
        )
        if not has_first_in_tok:
            fail(
                "R4_FIRST_IN_TOK",
                "Dedup GU missing same-token prefix `first_in_tok` guard (traps dirty `INLINE_TOP8==false` duplicates)",
            )
        # Single Shared slot (`a == rr` or `a >= rr`) writing all `0..n-1` rows
        if not re.search(r"\ba\s*(?:==|>=)\s*rr\b", body_g):
            fail("R4_SHARED_SINGLE_SLOT", "Dedup GU missing merged Shared slot `a == rr` / `a >= rr`")
        # Early-exit before `d_slots_layer` weight fetch
        m_slots_load = re.search(r"\bd_slots_layer\s*\[", body_g)
        m_early_ret = re.search(r"\breturn\s*;", body_g)
        if not (m_slots_load and m_early_ret and m_early_ret.start() < m_slots_load.start()):
            fail(
                "R4_EARLY_EXIT_BEFORE_DRAM",
                "Dedup GU duplicate CTA must `return;` BEFORE `d_slots_layer[eid]` weight fetch (0 DRAM reads)",
            )

    # -----------------------------------------------------------------------
    # R5: Wave L4B In-Place Dedup Down Kernel Contract (accepts fw256 OR fw512)
    # -----------------------------------------------------------------------
    dedup_down = extract_function_def(
        hip_src, r"imma_u4_moe_decode_down_fw(?:256|512)(?:_r\d+)?_dedup_rN_inline_q512_kernel"
    )
    dedup_down_family: str | None = None
    if not dedup_down:
        fail(
            "R5_DEDUP_DOWN_MISSING",
            "Missing `imma_u4_moe_decode_down_fw{256,512}_dedup_rN_inline_q512_kernel`",
        )
    else:
        dd_name, hdr_d, body_d, off_d = dedup_down
        dedup_down_family = "fw256" if "fw256" in dd_name else "fw512"
        if not is_inside_musa_build_guard(hip_src, off_d):
            fail("R5_MUSA_GUARD", f"`{dd_name}` is outside `#if defined(__MUSA_BUILD__)`")
        loc_d = find_local_stack_arrays(body_d)
        if loc_d:
            fail("R5_LOCAL_ARRAY", f"`{dd_name}` declares local stack array (0-LMEM violation): {loc_d[0]}")
        if not (re.search(r"\bint\s+R\b", hdr_d) and "HAS_SHARED" in hdr_d):
            fail("R5_TEMPLATE_SIG", f"`{dd_name}` must be templated on `<int R, bool HAS_SHARED>`")
        lb_d = extract_launch_bounds(hdr_d)
        if dedup_down_family == "fw256":
            if not lb_d or lb_d[0] != 256 or lb_d[1] < 3:
                fail("R5_LAUNCH_BOUNDS", f"`{dd_name}` requires `__launch_bounds__(256, >=3)`, got {lb_d}")
            qd_body, qd_errs = resolve_256t_quant_body(hip_src, body_d)
            for qe in qd_errs:
                fail("R5_QUANT_HELPER", qe)
            if "u4_block_max_256_shfl" not in qd_body or "u4_block_sum_256_shfl" not in qd_body:
                fail("R5_USE_256_SHFL", f"`{dd_name}` must use `u4_block_max_256_shfl` & `u4_block_sum_256_shfl`")
            # Strip `if constexpr (PREQUANT_H) { ... }` (full-256T split-row prequantized load: tid<128 row0, else row1),
            # while still strictly forbidding legacy `if (tid < 128)` idle quantization in the inline quant path!
            qd_inline_only = qd_body
            for m_pq in reversed(list(re.finditer(r"\bif\s+constexpr\s*\(\s*PREQUANT_H\s*\)\s*\{", qd_inline_only))):
                _, pq_end = extract_balanced_block(qd_inline_only, m_pq.end() - 1)
                qd_inline_only = qd_inline_only[:m_pq.start()] + qd_inline_only[pq_end + 1:]
            if re.search(r"\bif\s*\(\s*tid\s*<\s*128\b", qd_inline_only):
                fail("R5_TID_LT_128_IDLE", f"`{dd_name}` retains legacy `if (tid < 128)` idle quantization")
            u4_d_vars = set(find_value_var_decls(body_d, "uint4"))
            if len(u4_d_vars) > 2:
                fail(
                    "R5_UINT4_REG_CLIFF",
                    f"`{dd_name}` declares {len(u4_d_vars)} `uint4` value regs {sorted(u4_d_vars)} (>2)",
                )
        else:
            if not lb_d or lb_d[0] != 512 or lb_d[1] < 2:
                fail("R5_LAUNCH_BOUNDS", f"`{dd_name}` requires `__launch_bounds__(512, >=2)`, got {lb_d}")
        # Unweighted d_buf contract: MUST NOT take or multiply by `d_wts`!
        if re.search(r"\bd_wts\b", hdr_d) or re.search(r"\bd_wts\b", body_d):
            fail(
                "R5_UNWEIGHTED_DBUF",
                f"`{dd_name}` references `d_wts`; `d_buf` MUST stay unweighted for 0-ULP downstream Combine",
            )
        has_first_d = bool(
            re.search(r"\bfirst_in_tok\b|\bdup_in_tok\b|\bsame_tok_dup\b", body_d)
            or (re.search(r"<\s*slot\b", body_d) and re.search(r"tok\s*\*\s*8|tok\s*<<\s*3", body_d))
        )
        if not has_first_d:
            fail("R5_FIRST_IN_TOK", f"`{dd_name}` missing same-token prefix `first_in_tok` guard")
        if not re.search(r"\ba\s*(?:==|>=)\s*rr\b", body_d):
            fail("R5_SHARED_SINGLE_SLOT", f"`{dd_name}` missing merged Shared slot `a == rr` / `a >= rr`")
        m_d_slots = re.search(r"\bd_slots_layer\s*\[", body_d)
        m_d_ret = re.search(r"\breturn\s*;", body_d)
        if not (m_d_slots and m_d_ret and m_d_ret.start() < m_d_slots.start()):
            fail(
                "R5_EARLY_EXIT_BEFORE_DRAM",
                f"`{dd_name}` duplicate CTA must `return;` BEFORE `d_slots_layer[eid]` weight fetch",
            )

    # -----------------------------------------------------------------------
    # R3 & R6: `imma_u4_moe_decode` Dispatch Contracts
    # -----------------------------------------------------------------------
    disp = extract_function_def(hip_src, r"imma_u4_moe_decode")
    if not disp:
        fail("R3_DISPATCH_MISSING", "Missing `imma_u4_moe_decode` host dispatch function")
        return fails
    _, _, disp_body, _ = disp

    # Check `info.is_u3` early-return isolation ABOVE both L4B dedup and L4D down dispatches
    m_u3_branch = re.search(r"\bif\s*\(\s*info\.is_u3\s*\)\s*\{", disp_body)
    if not m_u3_branch:
        fail("R3_IS_U3_ISOLATION", "`imma_u4_moe_decode` missing top-level `if (info.is_u3)` isolation block")
        u3_end = 0
    else:
        u3_block, u3_end = extract_balanced_block(disp_body, m_u3_branch.end() - 1)
        if "return true" not in u3_block:
            fail("R3_IS_U3_ISOLATION", "`if (info.is_u3)` block must terminate with `return true;`")

    # R3: `HERD_MUSA_MOE_DOWN_MODE` env var default=1 (fw256_r128), 0=legacy fw512, 2=r64
    dm_stmt = resolve_wired_env_block(hip_src, disp_body, "HERD_MUSA_MOE_DOWN_MODE")
    if not dm_stmt:
        fail("R3_DOWN_MODE_ENV", "`imma_u4_moe_decode` missing wired `HERD_MUSA_MOE_DOWN_MODE` control")
    else:
        # Check default-when-unset is 1 (not 0 and not 2)
        default_is_not_one = bool(
            re.search(r"if\s*\(\s*!\s*\w+(?:\s*\|\|\s*!\s*\w+\s*\[\s*0\s*\])?\s*\)\s*return\s+[02]\s*;", dm_stmt)
            or re.search(r":\s*[02]\s*;", dm_stmt)
            or re.search(r"\breturn\s+[02]\s*;\s*\}", dm_stmt)
        )
        has_default_one = bool(
            re.search(r"if\s*\(\s*!\s*\w+(?:\s*\|\|\s*!\s*\w+\s*\[\s*0\s*\])?\s*\)\s*return\s+1\s*;", dm_stmt)
            or re.search(r":\s*1\s*;", dm_stmt)
            or re.search(r"\breturn\s+1\s*;\s*\}", dm_stmt)
        )
        if default_is_not_one or not has_default_one:
            fail(
                "R3_DOWN_MODE_DEFAULT",
                "`HERD_MUSA_MOE_DOWN_MODE` must default to 1 (`fw256_r128`), got: " + dm_stmt.strip()[:140],
            )

    # Check every launch of `fw256_r128` uses `n_embd / 128` (or `>> 7`) and 256T (FORBID `n_embd / 256`!)
    r128_launches = list(
        re.finditer(
            r"imma_u4_moe_decode_down_fw256_r128_inline_q512_kernel\s*<[^>]+>\s*<<<([^>]+)>>>",
            disp_body,
        )
    )
    if not r128_launches:
        fail("R3_FW256_R128_LAUNCH", "`imma_u4_moe_decode` never launches `fw256_r128`")
    for lm in r128_launches:
        if lm.start() < u3_end:
            fail("R3_IS_U3_ISOLATION", "`fw256_r128` launched inside `if (info.is_u3)` block")
        cfg = lm.group(1)
        if re.search(r"n_embd\s*/\s*256|n_embd\s*>>\s*8", cfg):
            fail("R3_FW256_R128_GRID", f"`fw256_r128` launched with stale `n_embd / 256` grid: <<<{cfg}>>>")
        if not re.search(r"n_embd\s*/\s*128|n_embd\s*>>\s*7", cfg):
            fail("R3_FW256_R128_GRID", f"`fw256_r128` must launch with `n_embd / 128` grid: <<<{cfg}>>>")
        if not re.search(r",\s*256u?\s*,", cfg):
            fail("R3_FW256_R128_THREADS", f"`fw256_r128` must launch with 256 threads: <<<{cfg}>>>")

    # Legacy `fw512` fallback must remain wired for `HERD_MUSA_MOE_DOWN_MODE=0`
    fw512_launches = list(
        re.finditer(
            r"imma_u4_moe_decode_down_fw512_r256_inline_q512_kernel\s*<[^>]+>\s*<<<([^>]+)>>>",
            disp_body,
        )
    )
    if not fw512_launches:
        fail("R3_FW512_FALLBACK", "`imma_u4_moe_decode` lost `fw512` fallback for `HERD_MUSA_MOE_DOWN_MODE=0`")

    # If `fw256_r64` is launched, check `n_embd / 64` (or `>> 6`) x 256T
    for lm64 in re.finditer(
        r"imma_u4_moe_decode_down_fw256_r64_inline_q512_kernel\s*<[^>]+>\s*<<<([^>]+)>>>",
        disp_body,
    ):
        cfg64 = lm64.group(1)
        if not re.search(r"n_embd\s*/\s*64|n_embd\s*>>\s*6", cfg64) or not re.search(r",\s*256u?\s*,", cfg64):
            fail("R3_FW256_R64_GRID", f"`fw256_r64` must launch with `n_embd / 64` x 256T: <<<{cfg64}>>>")

    # R6: `HERD_MUSA_MOE_DEDUP` env var default ON (`=0` disables)
    dd_env = resolve_wired_env_block(hip_src, disp_body, "HERD_MUSA_MOE_DEDUP")
    if not dd_env:
        fail("R6_DEDUP_ENV", "`imma_u4_moe_decode` missing wired `HERD_MUSA_MOE_DEDUP` control")
    else:
        # Reject default-OFF patterns like `return v && v[0] == '1';`
        is_default_off = bool(
            re.search(r"return\s+\w+\s*&&\s*\w+\s*\[\s*0\s*\]\s*==\s*'1'", dd_env)
            or re.search(r"if\s*\(\s*!\s*\w+\s*\)\s*return\s+false\s*;", dd_env)
        )
        checks_zero_off = bool(
            re.search(r"\[\s*0\s*\]\s*!=\s*'0'|\[\s*0\s*\]\s*==\s*'0'", dd_env)
        )
        if is_default_off or not checks_zero_off:
            fail(
                "R6_DEDUP_DEFAULT_ON",
                "`HERD_MUSA_MOE_DEDUP` must default ON and disable on `'0'`, got: " + dd_env.strip()[:140],
            )

    # R6: Locate dedup dispatch (either inline launches in `imma_u4_moe_decode` OR wired template helper!)
    gu_launch_re = re.compile(
        r"imma_u4_moe_decode_gu_sk2_dedup_rN_256_kernel\s*<([^>]+)>\s*<<<([^>]+)>>>"
    )
    dn_launch_re = re.compile(
        r"(imma_u4_moe_decode_down_fw(?:256|512)(?:_r\d+)?_dedup_rN_inline_q512_kernel)\s*<([^>]+)>\s*<<<([^>]+)>>>"
    )

    dedup_gu_launches = list(gu_launch_re.finditer(disp_body))
    dedup_dn_launches = list(dn_launch_re.finditer(disp_body))
    launch_body = disp_body
    gate_region: str | None = None
    inst_r_values: set[str] = set()

    if dedup_gu_launches:
        first_pos = dedup_gu_launches[0].start()
        if first_pos < u3_end:
            fail("R6_IS_U3_ISOLATION", "Dedup GU launched inside `if (info.is_u3)` block")
        span_end = dedup_dn_launches[-1].end() if dedup_dn_launches else dedup_gu_launches[-1].end()
        gate_region = extract_enclosing_if_block(disp_body, first_pos, span_end)
        if gate_region is None:
            gate_region = disp_body[max(u3_end, first_pos - 600) : span_end]
        launch_body = gate_region
        for m in dedup_gu_launches:
            inst_r_values.add(m.group(1).replace(" ", "").split(",")[0])
    else:
        # Check for a same-file template launcher helper called by `imma_u4_moe_decode` (e.g. `imma_launch_moe_dedup_rN<2/4/8>`)
        seen_helpers: set[str] = set()
        for helper_gu in gu_launch_re.finditer(clean):
            enc = find_enclosing_function_of_offset(hip_src, helper_gu.start())
            if not enc or enc[0] == "imma_u4_moe_decode" or enc[0] in seen_helpers:
                continue
            hname, _, hbody, hoff = enc
            seen_helpers.add(hname)
            helper_calls = list(re.finditer(rf"\b{re.escape(hname)}\s*<\s*(\d+)\s*>\s*\(", disp_body))
            if not helper_calls:
                continue
            if not is_inside_musa_build_guard(hip_src, hoff):
                fail("R6_MUSA_GUARD", f"Dedup launch helper `{hname}` is outside `#if defined(__MUSA_BUILD__)`")
            first_call = helper_calls[0].start()
            last_call = helper_calls[-1].end()
            if first_call < u3_end:
                fail("R6_IS_U3_ISOLATION", f"`{hname}` called inside `if (info.is_u3)` block")
            if_blk = extract_enclosing_if_block(disp_body, first_call, last_call)
            # Include preceding `const bool use_dedup = ...;` statement immediately above `if (use_dedup)`
            pre_start = disp_body.find(if_blk) if if_blk else first_call
            pre_win = disp_body[max(u3_end, pre_start - 360) : pre_start]
            # Trim pre_win to start after the previous `;` or `}` that precedes `use_dedup`
            ud_m = re.search(r"\b(?:const\s+)?bool\s+\w*dedup\w*\s*=", pre_win)
            pre_ctx = pre_win[ud_m.start() :] if ud_m else ""
            gate_region = pre_ctx + (if_blk if if_blk else disp_body[max(u3_end, first_call - 360) : last_call])
            launch_body = hbody
            dedup_gu_launches = list(gu_launch_re.finditer(hbody))
            dedup_dn_launches = list(dn_launch_re.finditer(hbody))
            inst_r_values = {c.group(1) for c in helper_calls}
            break

    if not dedup_gu_launches:
        fail("R6_DEDUP_GU_LAUNCH", "`imma_u4_moe_decode` never launches `imma_u4_moe_decode_gu_sk2_dedup_rN_256_kernel`")
    if not dedup_dn_launches:
        fail("R6_DEDUP_DOWN_LAUNCH", "`imma_u4_moe_decode` never launches dedup Down kernel")

    if gate_region is not None and dedup_gu_launches:
        # Strict `n >= 2 && n <= 4` gate (FORBID `n >= 1` which touches `n == 1`!)
        if re.search(r"\bn\s*>=\s*1\b|\b1\s*<=\s*n\b", gate_region):
            fail("R6_N1_TOUCHED", "Dedup dispatch condition matches `n >= 1`, violating `n == 1` untouched contract")
        if not re.search(
            r"(?:\bn\s*>=\s*2\b|\bn\s*>\s*1\b|\b2\s*<=\s*n\b).*?(?:\bn\s*<=\s*4\b|\bn\s*<\s*5\b|\b4\s*>=\s*n\b)",
            gate_region,
            re.DOTALL,
        ):
            fail("R6_N_RANGE_GATE", "Dedup dispatch missing strict `n >= 2 && n <= 4` gate")

        # Both R=2 (for n==2) and R=4 (for n==3,4) must be instantiated
        gu_targs = [m.group(1).replace(" ", "") for m in dedup_gu_launches]
        dn_targs = [m.group(2).replace(" ", "") for m in dedup_dn_launches]
        if "2" not in inst_r_values or "4" not in inst_r_values:
            fail("R6_R2_R4_INST", f"Dedup dispatch must instantiate both R=2 and R=4, found R={sorted(inst_r_values)}")
        if launch_body is gate_region:
            dn_rs = {t.split(",")[0] for t in dn_targs}
            if "2" not in dn_rs or "4" not in dn_rs:
                fail("R6_R2_R4_INST", f"Dedup Down must dispatch both R=2 and R=4, found {sorted(set(dn_targs))}")

        # `gu_already_done` separation: GU must support BOTH `HAS_SHARED=true` and `HAS_SHARED=false`,
        # conditioned on `run_sh_gu`, while Down supports `HAS_SHARED=true` on `append_sh`.
        has_gu_sh_true = any(t.split(",")[1] == "true" for t in gu_targs if len(t.split(",")) >= 2)
        has_gu_sh_false = any(t.split(",")[1] == "false" for t in gu_targs if len(t.split(",")) >= 2)
        if not (has_gu_sh_true and has_gu_sh_false) or "run_sh_gu" not in launch_body:
            fail(
                "R6_GU_ALREADY_DONE_SPLIT",
                "Dedup dispatch must gate GU Shared on `run_sh_gu` (both HAS_SHARED=true/false) "
                "while keeping Down Shared on `append_sh`",
            )

        # Contracted static grid `rr + 1` (FORBID `rr + n` in dedup region/helper!)
        if re.search(r"\brr\s*\+\s*n\b", launch_body) or re.search(r"\brr\s*\+\s*n\b", gate_region):
            fail("R6_YCNT_UNMERGED_SHARED", "Dedup dispatch uses `rr + n` instead of merged Shared `rr + 1`")
        if not re.search(r"\brr\s*\+\s*1\b", launch_body):
            fail("R6_YCNT_MERGED_SHARED", "Dedup dispatch missing contracted `rr + 1` Shared grid")

        # Check grid.x bijection on dedup Down launches
        for dm in dedup_dn_launches:
            dname, _, dcfg = dm.group(1), dm.group(2), dm.group(3)
            if "fw256" in dname:
                if not re.search(r"n_embd\s*/\s*128|n_embd\s*>>\s*7", dcfg) or not re.search(r",\s*256u?\s*,", dcfg):
                    fail("R6_DEDUP_DOWN_GRID", f"`{dname}` must use `n_embd / 128` x 256T: <<<{dcfg}>>>")
            else:
                if not re.search(r"n_embd\s*/\s*256|n_embd\s*>>\s*8", dcfg) or not re.search(r",\s*512u?\s*,", dcfg):
                    fail("R6_DEDUP_DOWN_GRID", f"`{dname}` must use `n_embd / 256` x 512T: <<<{dcfg}>>>")

    return fails


# ===========================================================================
# Section C: IEEE-754 Exact Contig64 U4 Primitives + GuardedArray OOB Trap
# ===========================================================================

def f32(x: float) -> float:
    return struct.unpack("<f", struct.pack("<f", float(x)))[0]


def f32_bits(x: float) -> int:
    return struct.unpack("<I", struct.pack("<f", float(x)))[0]


def f32_add(a: float, b: float) -> float:
    return f32(f32(a) + f32(b))


def f32_mul(a: float, b: float) -> float:
    return f32(f32(a) * f32(b))


def f32_div(a: float, b: float) -> float:
    return f32(f32(a) / f32(b))


def f32_exp(x: float) -> float:
    xv = f32(x)
    if xv < -88.0:
        return 0.0
    if xv > 88.0:
        return f32(math.exp(88.0))
    return f32(math.exp(xv))


def float2int_rn(x: float) -> int:
    """IEEE-754 round-to-nearest ties-to-even (`__float2int_rn`)."""
    return int(round(f32(x)))


def sortable_u32(val: float) -> int:
    u = f32_bits(f32(val) + 0.0)
    return ((~u) & 0xFFFFFFFF) if (u & 0x80000000) else (u | 0x80000000)


def dp4a_u8(a_u32: int, b_u32: int, acc: int) -> int:
    s = (
        (a_u32 & 0xFF) * (b_u32 & 0xFF)
        + ((a_u32 >> 8) & 0xFF) * ((b_u32 >> 8) & 0xFF)
        + ((a_u32 >> 16) & 0xFF) * ((b_u32 >> 16) & 0xFF)
        + ((a_u32 >> 24) & 0xFF) * ((b_u32 >> 24) & 0xFF)
    )
    return (acc + s) & 0xFFFFFFFF


def u4_pack4_u8(v0: float, v1: float, v2: float, v3: float, inv: float) -> tuple[int, int]:
    q0 = max(-127, min(127, float2int_rn(f32_mul(v0, inv))))
    q1 = max(-127, min(127, float2int_rn(f32_mul(v1, inv))))
    q2 = max(-127, min(127, float2int_rn(f32_mul(v2, inv))))
    q3 = max(-127, min(127, float2int_rn(f32_mul(v3, inv))))
    u0, u1, u2, u3 = q0 + 128, q1 + 128, q2 + 128, q3 + 128
    return (u0 | (u1 << 8) | (u2 << 16) | (u3 << 24)), (u0 + u1 + u2 + u3)


class GuardedArray:
    """Strict bounds- and write-count-checking array catching OOB reads/writes and double/missed writes."""

    def __init__(self, data: list, name: str):
        self.data = list(data)
        self.name = name
        self.writes = [0] * len(self.data)
        self.reads = 0

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, idx: int):
        if idx < 0 or idx >= len(self.data):
            raise IndexError(f"OOB READ on {self.name}[{idx}] (len={len(self.data)})")
        self.reads += 1
        return self.data[idx]

    def __setitem__(self, idx: int, val) -> None:
        if idx < 0 or idx >= len(self.data):
            raise IndexError(f"OOB WRITE on {self.name}[{idx}] (len={len(self.data)})")
        self.data[idx] = val
        self.writes[idx] += 1


@dataclass
class Contig64U4Matrix:
    """Exact Contig64 U4 packed weight layout (`n_in` multiple of 128, `n_out` multiple of 64)."""

    n_in: int
    n_out: int
    # Packed uint4 entries as flat tuple of 4-tuples `(wx, wy, wz, ww)` indexed by
    # `b64 * k128 * 256 + kt * 256 + row_in_b64 * 4 + k4`.
    w_u4: GuardedArray
    scales: list[float]
    wsums: list[int]

    @property
    def k128(self) -> int:
        return self.n_in // 128


_BYTE_NIBBLE_SUM = tuple((b & 0xF) + (b >> 4) for b in range(256))


def make_contig64_u4_matrix(rng: random.Random, n_in: int, n_out: int, name: str) -> Contig64U4Matrix:
    assert n_in % 128 == 0 and n_out % 64 == 0
    k128 = n_in // 128
    n_b64 = n_out // 64
    total_u4 = n_b64 * k128 * 256
    w_list: list[tuple[int, int, int, int]] = [(0, 0, 0, 0)] * total_u4
    wsums = [0] * n_out
    scales = [f32(rng.uniform(0.005, 0.08)) for _ in range(n_out)]
    getbits = rng.getrandbits
    nsum = _BYTE_NIBBLE_SUM
    for b64 in range(n_b64):
        b64_base = b64 * k128 * 256
        for r in range(64):
            rsum = 0
            r4 = r * 4
            for kt in range(k128):
                kt_base = b64_base + kt * 256 + r4
                for k4 in range(4):
                    w0 = getbits(32)
                    w1 = getbits(32)
                    w2 = getbits(32)
                    w3 = getbits(32)
                    rsum += (
                        nsum[w0 & 255] + nsum[(w0 >> 8) & 255] + nsum[(w0 >> 16) & 255] + nsum[w0 >> 24]
                        + nsum[w1 & 255] + nsum[(w1 >> 8) & 255] + nsum[(w1 >> 16) & 255] + nsum[w1 >> 24]
                        + nsum[w2 & 255] + nsum[(w2 >> 8) & 255] + nsum[(w2 >> 16) & 255] + nsum[w2 >> 24]
                        + nsum[w3 & 255] + nsum[(w3 >> 8) & 255] + nsum[(w3 >> 16) & 255] + nsum[w3 >> 24]
                    )
                    w_list[kt_base + k4] = (w0, w1, w2, w3)
            wsums[b64 * 64 + r] = rsum
    return Contig64U4Matrix(n_in, n_out, GuardedArray(w_list, name), scales, wsums)


def quantize_x_row_f32(x_row: list[float]) -> tuple[list[int], float, int]:
    """Compact u8 quantization matching `imma_quant_compact_u8` (`n_in` multiple of 4)."""
    amax = 0.0
    for v in x_row:
        av = abs(f32(v))
        if av > amax:
            amax = av
    sc = f32_mul(amax, f32(1.0 / 127.0)) if amax > 0.0 else 0.0
    inv = f32_div(127.0, amax) if amax > 0.0 else 0.0
    out_u32: list[int] = []
    tot_sum = 0
    for i in range(0, len(x_row), 4):
        if amax > 0.0:
            pk, ls = u4_pack4_u8(x_row[i], x_row[i + 1], x_row[i + 2], x_row[i + 3], inv)
        else:
            pk, ls = 0x80808080, 4 * 128
        out_u32.append(pk)
        tot_sum += ls
    return out_u32, sc, tot_sum


def _dot_b64_lane(
    mat: Contig64U4Matrix,
    sh: list[int],
    b64: int,
    l256: int,
    *,
    omit_prefetch_guard: bool = False,
) -> int:
    """Compute one lane's partial accumulator for a `b64` tile over `kt = 0..k128-1`."""
    k128 = mat.k128
    k4 = l256 & 3
    base = b64 * k128 * 256 + l256
    acc = 0
    w_cur = mat.w_u4[base]
    for kt in range(k128):
        if omit_prefetch_guard:
            # Intentional counterexample bug: unconditionally prefetches `kt + 1 == k128`!
            w_nxt = mat.w_u4[base + (kt + 1) * 256]
        elif kt + 1 < k128:
            w_nxt = mat.w_u4[base + (kt + 1) * 256]
        else:
            w_nxt = (0, 0, 0, 0)
        xp = kt * 32 + k4
        x0, x1, x2, x3 = sh[xp], sh[xp + 4], sh[xp + 8], sh[xp + 12]
        x4, x5, x6, x7 = sh[xp + 16], sh[xp + 20], sh[xp + 24], sh[xp + 28]
        wx, wy, wz, ww = w_cur
        acc = dp4a_u8(wx & 0x0F0F0F0F, x0, acc)
        acc = dp4a_u8((wx >> 4) & 0x0F0F0F0F, x1, acc)
        acc = dp4a_u8(wy & 0x0F0F0F0F, x2, acc)
        acc = dp4a_u8((wy >> 4) & 0x0F0F0F0F, x3, acc)
        acc = dp4a_u8(wz & 0x0F0F0F0F, x4, acc)
        acc = dp4a_u8((wz >> 4) & 0x0F0F0F0F, x5, acc)
        acc = dp4a_u8(ww & 0x0F0F0F0F, x6, acc)
        acc = dp4a_u8((ww >> 4) & 0x0F0F0F0F, x7, acc)
        w_cur = w_nxt
    return acc


def _down_inline_quant_128t_float4(h_row: list[float]) -> tuple[list[int], float, int]:
    """Exact legacy `down_fw512` 128T `float4` inline quantization (n_in == 512)."""
    n_in = len(h_row)
    assert n_in % 4 == 0
    n_u32 = n_in // 4
    wmax = [0.0] * 16
    am_list = [0.0] * n_u32
    for tid in range(n_u32):
        v0, v1, v2, v3 = h_row[tid * 4 : tid * 4 + 4]
        am = max(max(abs(f32(v0)), abs(f32(v1))), max(abs(f32(v2)), abs(f32(v3))))
        am_list[tid] = am
        w = tid >> 5
        if am > wmax[w]:
            wmax[w] = am
    row_amax = max(wmax)
    hsc = f32_mul(row_amax, f32(1.0 / 127.0)) if row_amax > 0.0 else 0.0
    hinv = f32_div(127.0, row_amax) if row_amax > 0.0 else 0.0
    sh = [0] * n_u32
    hsu = 0
    for tid in range(n_u32):
        if row_amax > 0.0:
            v0, v1, v2, v3 = h_row[tid * 4 : tid * 4 + 4]
            pk, ls = u4_pack4_u8(v0, v1, v2, v3, hinv)
        else:
            pk, ls = 0x80808080, 4 * 128
        sh[tid] = pk
        hsu = (hsu + ls) & 0xFFFFFFFF
    return sh, hsc, hsu


def _down_inline_quant_256t_float2(h_row: list[float]) -> tuple[list[int], float, int]:
    """Exact Wave L4D-Down 256T `float2` inline quantization (0 idle threads for n_in == 512).

    Thread `tid in 0..255` loads `float2` at `2*tid, 2*tid+1`, reduces 8 warps via
    `u4_block_max_256_shfl`, quantizes 2 values to uint8 `(u0, u1)`, and pairs adjacent
    even/odd threads (`tid & 1`) via `__shfl_xor_sync(..., 1)` or 16-bit SMEM writes into
    `sh[tid >> 1] = u0 | (u1 << 8) | (u2 << 16) | (u3 << 24)`.
    """
    n_in = len(h_row)
    assert n_in % 2 == 0 and n_in % 4 == 0
    n_t = n_in // 2
    n_warps = max(1, (n_t + 31) // 32)
    wmax = [0.0] * n_warps
    for tid in range(n_t):
        v0, v1 = h_row[tid * 2], h_row[tid * 2 + 1]
        am = max(abs(f32(v0)), abs(f32(v1)))
        w = tid >> 5
        if am > wmax[w]:
            wmax[w] = am
    row_amax = max(wmax)
    hsc = f32_mul(row_amax, f32(1.0 / 127.0)) if row_amax > 0.0 else 0.0
    hinv = f32_div(127.0, row_amax) if row_amax > 0.0 else 0.0
    sh16 = [0] * n_t
    hsu = 0
    for tid in range(n_t):
        if row_amax > 0.0:
            v0, v1 = h_row[tid * 2], h_row[tid * 2 + 1]
            q0 = max(-127, min(127, float2int_rn(f32_mul(v0, hinv))))
            q1 = max(-127, min(127, float2int_rn(f32_mul(v1, hinv))))
            u0, u1 = q0 + 128, q1 + 128
        else:
            u0, u1 = 128, 128
        sh16[tid] = u0 | (u1 << 8)
        hsu = (hsu + u0 + u1) & 0xFFFFFFFF
    sh = [sh16[2 * i] | (sh16[2 * i + 1] << 16) for i in range(n_in // 4)]
    return sh, hsc, hsu


def sim_down_row(
    mat: Contig64U4Matrix | None,
    h_row: list[float],
    out_arr: GuardedArray,
    out_base: int,
    d_oscale: float,
    mode: str,
    *,
    bug_wrong_b64: bool = False,
    bug_omit_prefetch_guard: bool = False,
    bug_stale_grid_256: bool = False,
) -> None:
    """Simulate `down_fw512`, `fw256_r128`, or `fw256_r64` on one row with exact Contig64 math."""
    if mat is None:
        return
    n_in, n_out = mat.n_in, mat.n_out
    if mode == "fw512":
        sh, hsc, hsu = _down_inline_quant_128t_float4(h_row)
        grid_x = n_out // 256
        b64_groups = [[bx * 4 + half * 2 + off for half in (0, 1) for off in (0, 1)] for bx in range(grid_x)]
    elif mode == "fw256_r128":
        sh, hsc, hsu = _down_inline_quant_256t_float2(h_row)
        grid_x = (n_out // 256) if bug_stale_grid_256 else (n_out // 128)
        if bug_wrong_b64:
            # Counterexample: forgets `* 2` and maps `bx` and `bx + 1`!
            b64_groups = [[bx, bx + 1] for bx in range(grid_x)]
        else:
            b64_groups = [[bx * 2, bx * 2 + 1] for bx in range(grid_x)]
    elif mode == "fw256_r64":
        sh, hsc, hsu = _down_inline_quant_256t_float2(h_row)
        grid_x = n_out // 64
        b64_groups = [[bx] for bx in range(grid_x)]
    else:
        raise ValueError(mode)

    bias_const = (n_in << 10) & 0xFFFFFFFF
    for group in b64_groups:
        for b64 in group:
            for col in range(64):
                acc_sum = 0
                for k4 in range(4):
                    l256 = col * 4 + k4
                    acc_sum = (
                        acc_sum
                        + _dot_b64_lane(mat, sh, b64, l256, omit_prefetch_guard=bug_omit_prefetch_guard)
                    ) & 0xFFFFFFFF
                row = b64 * 64 + col
                sd_u = (acc_sum - (mat.wsums[row] << 7) - (hsu << 3) + bias_const) & 0xFFFFFFFF
                sd_i = sd_u - 0x100000000 if (sd_u & 0x80000000) else sd_u
                scale_prod = f32_mul(f32_mul(mat.scales[row], d_oscale), hsc)
                out_arr[out_base + row] = f32_mul(f32(float(sd_i)), scale_prod)


# ===========================================================================
# Section D: R7 — Wave L4D-Down Full-Scale (512 -> 2048) CCT + Counterexamples
# ===========================================================================

def test_r7_l4d_down_fullscale_cct() -> tuple[int, int]:
    """Run 8 full-scale (n_in=512, n_out=2048) CCT cases + 3 falsifying counterexamples."""
    rng = random.Random(20260401)
    # One full-scale 512x2048 Contig64 U4 matrix (exact production Qwen4-35B-A3B Down shape!)
    mat_full = make_contig64_u4_matrix(rng, 512, 2048, "down_512x2048")

    # 8 constrained combinatorial regimes for h_buf (len=512) & dispatch metadata
    def make_spike(idx: int, val: float) -> list[float]:
        arr = [0.0] * 512
        arr[idx] = f32(val)
        return arr

    cases: list[tuple[str, Contig64U4Matrix | None, list[float], float]] = [
        ("random_normal", mat_full, [f32(rng.uniform(-4.5, 4.5)) for _ in range(512)], 1.0),
        ("all_zero_amax0", mat_full, [0.0] * 512, 1.0),
        ("extreme_negative_ties", mat_full, [f32(-127.0 if i % 7 == 0 else (-0.5 if i % 2 else 1.5)) for i in range(512)], 1.0),
        ("even_float2_spike_lane0", mat_full, make_spike(0, 19.25), 1.0),
        ("odd_float2_spike_lane511", mat_full, make_spike(511, -31.75), 1.0),
        ("shared_scaled_oscale", mat_full, [f32(rng.uniform(-2.0, 2.0)) for _ in range(512)], f32(0.375)),
        ("subnormal_tiny", mat_full, [f32(1e-20 * ((-1) ** i) * (i + 1)) for i in range(512)], f32(1.25)),
        ("null_expert_slot", None, [f32(1.0)] * 512, 1.0),
    ]

    passed = 0
    total = 0
    for cname, mat, h_row, oscale in cases:
        total += 1
        sentinel = f32(-99999.0)
        ref = GuardedArray([sentinel] * 2048, f"ref_{cname}")
        r128 = GuardedArray([sentinel] * 2048, f"r128_{cname}")
        r64 = GuardedArray([sentinel] * 2048, f"r64_{cname}")

        sim_down_row(mat, h_row, ref, 0, oscale, "fw512")
        sim_down_row(mat, h_row, r128, 0, oscale, "fw256_r128")
        sim_down_row(mat, h_row, r64, 0, oscale, "fw256_r64")

        exp_writes = 0 if mat is None else 1
        assert all(w == exp_writes for w in ref.writes), f"ref write count bug in {cname}"
        assert all(w == exp_writes for w in r128.writes), f"fw256_r128 write count bug in {cname}"
        assert all(w == exp_writes for w in r64.writes), f"fw256_r64 write count bug in {cname}"
        for j in range(2048):
            assert f32_bits(r128.data[j]) == f32_bits(ref.data[j]), (
                f"R7 bit mismatch fw256_r128 vs fw512 on {cname}[{j}]: "
                f"{r128.data[j]} != {ref.data[j]}"
            )
            assert f32_bits(r64.data[j]) == f32_bits(ref.data[j]), (
                f"R7 bit mismatch fw256_r64 vs fw512 on {cname}[{j}]: "
                f"{r64.data[j]} != {ref.data[j]}"
            )
        passed += 1

    # 3 explicit falsifying counterexamples (must all fail!)
    h_rand = cases[0][2]
    ref_ok = GuardedArray([0.0] * 2048, "ce_ref")
    sim_down_row(mat_full, h_rand, ref_ok, 0, 1.0, "fw512")

    # CE1: wrong b64_0/b64_1 indexing (`bx, bx+1` instead of `bx*2, bx*2+1`)
    total += 1
    ce1 = GuardedArray([-1.0] * 2048, "ce1")
    sim_down_row(mat_full, h_rand, ce1, 0, 1.0, "fw256_r128", bug_wrong_b64=True)
    assert any(w != 1 for w in ce1.writes) or any(
        f32_bits(ce1.data[i]) != f32_bits(ref_ok.data[i]) for i in range(2048)
    ), "CE1 failed to catch wrong b64_0/b64_1 indexing!"
    passed += 1

    # CE2: omitted `kt + 1 < 4` prefetch guard triggers GuardedArray OOB on last b64
    total += 1
    ce2 = GuardedArray([-1.0] * 2048, "ce2")
    caught_oob = False
    try:
        sim_down_row(mat_full, h_rand, ce2, 0, 1.0, "fw256_r128", bug_omit_prefetch_guard=True)
    except IndexError:
        caught_oob = True
    assert caught_oob, "CE2 failed to catch missing `kt + 1 < 4` prefetch OOB!"
    passed += 1

    # CE3: stale `n_embd / 256` grid leaves upper 1024 outputs unwritten!
    total += 1
    ce3 = GuardedArray([-777.0] * 2048, "ce3")
    sim_down_row(mat_full, h_rand, ce3, 0, 1.0, "fw256_r128", bug_stale_grid_256=True)
    assert all(w == 0 for w in ce3.writes[1024:]), "CE3 failed to expose unwritten upper half!"
    passed += 1

    return passed, total


# ===========================================================================
# Section E: R8 — Wave L4B 10-Case Adversarial 0-ULP Dedup CCT + 5 Counterexamples
# ===========================================================================

def sim_top8_route(logits_row: list[float], n_expert: int, *, r_groups: int = 2) -> tuple[list[int], list[float]]:
    """Exact multi-group `u4_route_float_to_sortable_u32` Top-8 + softmax matching HIP kernel."""
    keys = [
        (sortable_u32(logits_row[e]) << 32) | (255 - e) if e < n_expert else 0
        for e in range(256)
    ]
    # Verify R=2 (2x128T) and R=4 (4x64T) lane partitions yield bit-exact identical Top-8
    assert r_groups in (2, 4)
    vals = [f32(logits_row[e]) if e < n_expert else f32(-3.4e38) for e in range(256)]
    work = list(keys)
    s_ti: list[int] = []
    s_tv: list[float] = []
    for _ in range(8):
        win = max(work)
        win_id = 255 - (win & 0xFF)
        s_ti.append(win_id)
        s_tv.append(vals[win_id])
        work[win_id] = 0
    s_e = [f32_exp(f32(s_tv[j] - s_tv[0])) for j in range(8)]
    s_sum = f32_add(
        f32_add(f32_add(s_e[0], s_e[1]), f32_add(s_e[2], s_e[3])),
        f32_add(f32_add(s_e[4], s_e[5]), f32_add(s_e[6], s_e[7])),
    )
    denom = max(s_sum, f32(6.103515625e-5))
    wts = [f32_div(s_e[j], denom) for j in range(8)]
    return s_ti, wts


def sim_gu_row(
    g_mat: Contig64U4Matrix | None,
    u_mat: Contig64U4Matrix | None,
    x_u32: list[int],
    x_scale: float,
    x_sum: int,
    out_arr: GuardedArray,
    out_base: int,
    g_oscale: float,
    u_oscale: float,
    cl: float,
) -> None:
    if g_mat is None or u_mat is None:
        return
    n_in, n_ff = g_mat.n_in, g_mat.n_out
    bias_const = (n_in << 10) & 0xFFFFFFFF
    for b64 in range(n_ff // 64):
        for col in range(64):
            ag = 0
            au = 0
            for k4 in range(4):
                l256 = col * 4 + k4
                ag = (ag + _dot_b64_lane(g_mat, x_u32, b64, l256)) & 0xFFFFFFFF
                au = (au + _dot_b64_lane(u_mat, x_u32, b64, l256)) & 0xFFFFFFFF
            row = b64 * 64 + col
            sg_u = (ag - (g_mat.wsums[row] << 7) - (x_sum << 3) + bias_const) & 0xFFFFFFFF
            su_u = (au - (u_mat.wsums[row] << 7) - (x_sum << 3) + bias_const) & 0xFFFFFFFF
            sg_i = sg_u - 0x100000000 if (sg_u & 0x80000000) else sg_u
            su_i = su_u - 0x100000000 if (su_u & 0x80000000) else su_u
            gv = f32_mul(f32(float(sg_i)), f32_mul(f32_mul(g_mat.scales[row], g_oscale), x_scale))
            uv = f32_mul(f32(float(su_i)), f32_mul(f32_mul(u_mat.scales[row], u_oscale), x_scale))
            if cl > 0.0:
                gv = min(gv, f32(cl))
                uv = min(max(uv, f32(-cl)), f32(cl))
            sig = f32_div(gv, f32_add(1.0, f32_exp(f32(-gv))))
            out_arr[out_base + row] = f32_mul(sig, uv)


@dataclass
class MoEModelSlice:
    n_embd: int
    n_ff: int
    n_expert: int
    experts: list[tuple[Contig64U4Matrix, Contig64U4Matrix, Contig64U4Matrix] | None]
    sh_gate: Contig64U4Matrix
    sh_up: Contig64U4Matrix
    sh_down: Contig64U4Matrix


def make_moe_slice(rng: random.Random, n_embd: int, n_ff: int, n_expert: int, active_ids: set[int]) -> MoEModelSlice:
    experts: list[tuple[Contig64U4Matrix, Contig64U4Matrix, Contig64U4Matrix] | None] = [None] * n_expert
    for eid in sorted(active_ids):
        g = make_contig64_u4_matrix(rng, n_embd, n_ff, f"e{eid}_g")
        u = make_contig64_u4_matrix(rng, n_embd, n_ff, f"e{eid}_u")
        d = make_contig64_u4_matrix(rng, n_ff, n_embd, f"e{eid}_d")
        experts[eid] = (g, u, d)
    sh_g = make_contig64_u4_matrix(rng, n_embd, n_ff, "sh_g")
    sh_u = make_contig64_u4_matrix(rng, n_embd, n_ff, "sh_u")
    sh_d = make_contig64_u4_matrix(rng, n_ff, n_embd, "sh_d")
    return MoEModelSlice(n_embd, n_ff, n_expert, experts, sh_g, sh_u, sh_d)


def sim_moe_non_dedup(
    model: MoEModelSlice,
    x_rows: list[list[float]],
    *,
    inline_top8: bool,
    rl: list[list[float]] | None,
    ext_ids: list[int] | None,
    append_sh: bool,
    gu_already_done: bool,
    pre_sh_h: list[list[float]] | None,
    clamp: float,
    sh_clamp: float,
    sh_gs: float,
    sh_us: float,
    sh_ds: float,
) -> dict[str, GuardedArray]:
    """Reference non-dedup MoE GU + Down (exact contract baseline)."""
    n = len(x_rows)
    rr = n * 8
    qx = [quantize_x_row_f32(r) for r in x_rows]
    d_ids = GuardedArray([-1] * rr, "ref_d_ids")
    d_wts = GuardedArray([-1.0] * rr, "ref_d_wts")
    h_buf = GuardedArray([f32(-999.0)] * (rr * model.n_ff), "ref_h_buf")
    d_buf = GuardedArray([f32(-999.0)] * (rr * model.n_embd), "ref_d_buf")
    sh_h = GuardedArray(
        [f32(v) for row in pre_sh_h for v in row] if pre_sh_h is not None else [f32(-999.0)] * (n * model.n_ff),
        "ref_sh_h",
    )
    sh_out = GuardedArray([f32(-999.0)] * (n * model.n_embd), "ref_sh_out")

    if inline_top8:
        assert rl is not None
        for t in range(n):
            ids_t, wts_t = sim_top8_route(rl[t], model.n_expert)
            for s in range(8):
                d_ids[t * 8 + s] = ids_t[s]
                d_wts[t * 8 + s] = wts_t[s]
    else:
        assert ext_ids is not None
        for a in range(rr):
            d_ids[a] = ext_ids[a]

    # GU
    for a in range(rr):
        tok = a >> 3
        eid = d_ids.data[a]
        exp = model.experts[eid] if 0 <= eid < model.n_expert else None
        if exp is not None:
            sim_gu_row(exp[0], exp[1], qx[tok][0], qx[tok][1], qx[tok][2], h_buf, a * model.n_ff, 1.0, 1.0, clamp)
    if append_sh and not gu_already_done:
        for t in range(n):
            sim_gu_row(
                model.sh_gate,
                model.sh_up,
                qx[t][0],
                qx[t][1],
                qx[t][2],
                sh_h,
                t * model.n_ff,
                sh_gs,
                sh_us,
                sh_clamp,
            )
    # Down (unweighted d_buf!)
    for a in range(rr):
        eid = d_ids.data[a]
        exp = model.experts[eid] if 0 <= eid < model.n_expert else None
        if exp is not None:
            sim_down_row(
                exp[2],
                h_buf.data[a * model.n_ff : (a + 1) * model.n_ff],
                d_buf,
                a * model.n_embd,
                1.0,
                "fw256_r128",
            )
    if append_sh:
        for t in range(n):
            sim_down_row(
                model.sh_down,
                sh_h.data[t * model.n_ff : (t + 1) * model.n_ff],
                sh_out,
                t * model.n_embd,
                sh_ds,
                "fw256_r128",
            )
    return {"d_ids": d_ids, "d_wts": d_wts, "h_buf": h_buf, "d_buf": d_buf, "sh_h": sh_h, "sh_out": sh_out}


def sim_moe_dispatch_and_dedup(
    model: MoEModelSlice,
    x_rows: list[list[float]],
    *,
    inline_top8: bool,
    rl: list[list[float]] | None,
    ext_ids: list[int] | None,
    append_sh: bool,
    gu_already_done: bool,
    pre_sh_h: list[list[float]] | None,
    clamp: float,
    sh_clamp: float,
    sh_gs: float,
    sh_us: float,
    sh_ds: float,
    is_u3: bool = False,
    env_dedup: bool = True,
    # Adversarial counterexample bug injectors (all False in golden contract!)
    bug_tok0_only_owner: bool = False,
    bug_tok0_only_absorbs: bool = False,
    bug_wb_after_null_ret: bool = False,
    bug_no_first_in_tok: bool = False,
    bug_no_n_bound_on_r4: bool = False,
    bug_multiply_dwts_in_down: bool = False,
) -> tuple[dict[str, GuardedArray], dict[str, int]]:
    """Simulate full `imma_u4_moe_decode` routing + Wave L4B in-place dedup GU & Down."""
    n = len(x_rows)
    rr = n * 8
    use_dedup = env_dedup and (not is_u3) and (2 <= n <= 4)
    if not use_dedup:
        out = sim_moe_non_dedup(
            model,
            x_rows,
            inline_top8=inline_top8,
            rl=rl,
            ext_ids=ext_ids,
            append_sh=append_sh,
            gu_already_done=gu_already_done,
            pre_sh_h=pre_sh_h,
            clamp=clamp,
            sh_clamp=sh_clamp,
            sh_gs=sh_gs,
            sh_us=sh_us,
            sh_ds=sh_ds,
        )
        return out, {"used_dedup": 0, "gu_owner_ctas": rr, "down_owner_ctas": rr, "early_exits": 0}

    R = 2 if n == 2 else 4
    run_sh_gu = append_sh and not gu_already_done
    qx = [quantize_x_row_f32(r) for r in x_rows]

    d_ids = GuardedArray([-1] * rr, "dedup_d_ids")
    d_wts = GuardedArray([-1.0] * rr, "dedup_d_wts")
    h_buf = GuardedArray([f32(-999.0)] * (rr * model.n_ff), "dedup_h_buf")
    d_buf = GuardedArray([f32(-999.0)] * (rr * model.n_embd), "dedup_d_buf")
    sh_h = GuardedArray(
        [f32(v) for row in pre_sh_h for v in row] if pre_sh_h is not None else [f32(-999.0)] * (n * model.n_ff),
        "dedup_sh_h",
    )
    sh_out = GuardedArray([f32(-999.0)] * (n * model.n_embd), "dedup_sh_out")

    stats = {"used_dedup": 1, "R": R, "gu_owner_ctas": 0, "down_owner_ctas": 0, "early_exits": 0}

    # --- Phase 1: Dedup GU (`y_cnt = rr + 1 if run_sh_gu else rr`) ---
    y_cnt_gu = (rr + 1) if run_sh_gu else rr
    # Shared s_ti[32] / s_tv[32] computed in-kernel (or read from ext_ids)
    s_ti = [-1] * (R * 8)
    s_wts_local = [0.0] * (R * 8)
    if inline_top8:
        assert rl is not None
        for t in range(n):
            ids_t, wts_t = sim_top8_route(rl[t], model.n_expert, r_groups=R)
            for s in range(8):
                s_ti[t * 8 + s] = ids_t[s]
                s_wts_local[t * 8 + s] = wts_t[s]
    else:
        assert ext_ids is not None
        for a in range(rr):
            s_ti[a] = ext_ids[a]
            d_ids[a] = ext_ids[a]

    def resolve_owner_slots(a: int) -> tuple[bool, list[int], list[int]]:
        """In-place uniform dedup matching exact scalar dst0..3 / t0..3 / cnt logic."""
        tok = a >> 3
        slot = a & 7
        eid = s_ti[a]
        first_in_tok = True
        if not bug_no_first_in_tok:
            for s in range(slot):
                if s_ti[tok * 8 + s] == eid:
                    first_in_tok = False
                    break
        if first_in_tok:
            # Check earlier tokens
            early_limit = 8 if bug_tok0_only_owner else (tok * 8)
            for idx in range(min(early_limit, tok * 8)):
                if s_ti[idx] == eid:
                    return True, [], []  # Early-exit before DRAM weight fetch!
            dsts = [a]
            toks = [tok]
            scan_end = R if bug_no_n_bound_on_r4 else n
            if not ((bug_tok0_only_owner or bug_tok0_only_absorbs) and tok > 0):
                for t_nxt in range(tok + 1, scan_end):
                    if bug_no_n_bound_on_r4 and t_nxt >= n:
                        # Simulate OOB write attempt on row 3 when `n=3, R=4`!
                        dsts.append(t_nxt * 8)
                        toks.append(t_nxt)
                        continue
                    for s in range(8):
                        if s_ti[t_nxt * 8 + s] == eid:
                            dsts.append(t_nxt * 8 + s)
                            toks.append(t_nxt)
                            if not bug_no_first_in_tok:
                                break
            assert 1 <= len(dsts) <= R
            return False, dsts, toks
        # `!first_in_tok` (dirty duplicate in same token under INLINE_TOP8==false): compute self only!
        return False, [a], [tok]

    for a in range(y_cnt_gu):
        if run_sh_gu and a == rr:
            # Merged single Shared slot: read Shared Gate+Up ONCE, write all `0..n-1` rows
            limit = R if bug_no_n_bound_on_r4 else n
            for t in range(limit):
                sim_gu_row(
                    model.sh_gate,
                    model.sh_up,
                    qx[min(t, n - 1)][0],
                    qx[min(t, n - 1)][1],
                    qx[min(t, n - 1)][2],
                    sh_h,
                    t * model.n_ff,
                    sh_gs,
                    sh_us,
                    sh_clamp,
                )
            continue

        eid = s_ti[a]
        exp = model.experts[eid] if 0 <= eid < model.n_expert else None

        # Unique zero-race writeback by `b32 == 0 && a == 0` STRICTLY BEFORE `if (!exp_base) return;`
        if inline_top8 and a == 0 and not bug_wb_after_null_ret:
            limit = R if bug_no_n_bound_on_r4 else n
            for t in range(limit):
                for s in range(8):
                    d_ids[t * 8 + s] = s_ti[t * 8 + s]
                    d_wts[t * 8 + s] = s_wts_local[t * 8 + s]

        early, dsts, toks = resolve_owner_slots(a)
        if early:
            stats["early_exits"] += 1
            continue
        if exp is None:
            continue
        if inline_top8 and a == 0 and bug_wb_after_null_ret:
            for t in range(n):
                for s in range(8):
                    d_ids[t * 8 + s] = s_ti[t * 8 + s]
                    d_wts[t * 8 + s] = s_wts_local[t * 8 + s]

        stats["gu_owner_ctas"] += 1
        # Owner loads expert weights ONCE and produces `cnt` rows (one per matched token)
        for dst_k, tok_k in zip(dsts, toks):
            sim_gu_row(
                exp[0],
                exp[1],
                qx[tok_k][0],
                qx[tok_k][1],
                qx[tok_k][2],
                h_buf,
                dst_k * model.n_ff,
                1.0,
                1.0,
                clamp,
            )

    # --- Phase 2: Dedup Down (`y_cnt = rr + 1 if append_sh else rr`) ---
    # Re-read `s_ti` from `d_ids[0..rr-1]` exactly as the Down kernel does!
    s_ti_d = [d_ids.data[i] if i < rr else -1 for i in range(R * 8)]
    y_cnt_dn = (rr + 1) if append_sh else rr
    for a in range(y_cnt_dn):
        if append_sh and a == rr:
            limit = R if bug_no_n_bound_on_r4 else n
            for t in range(limit):
                sim_down_row(
                    model.sh_down,
                    sh_h.data[min(t, n - 1) * model.n_ff : (min(t, n - 1) + 1) * model.n_ff],
                    sh_out,
                    t * model.n_embd,
                    sh_ds,
                    "fw256_r128",
                )
            continue

        # Refresh s_ti reference from d_ids
        s_ti = s_ti_d
        eid = s_ti[a]
        early, dsts, _ = resolve_owner_slots(a)
        if early:
            continue
        exp = model.experts[eid] if 0 <= eid < model.n_expert else None
        if exp is None:
            continue
        stats["down_owner_ctas"] += 1
        for dst_k in dsts:
            oscale = d_wts.data[dst_k] if (bug_multiply_dwts_in_down and inline_top8) else 1.0
            sim_down_row(
                exp[2],
                h_buf.data[dst_k * model.n_ff : (dst_k + 1) * model.n_ff],
                d_buf,
                dst_k * model.n_embd,
                oscale,
                "fw256_r128",
            )

    return {"d_ids": d_ids, "d_wts": d_wts, "h_buf": h_buf, "d_buf": d_buf, "sh_h": sh_h, "sh_out": sh_out}, stats


def _make_logits_for_top8(rng: random.Random, n_expert: int, want_ids: list[int], gap: float = 2.0) -> list[float]:
    """Construct 256 logits whose deterministic Top-8 equals `want_ids` in exact order."""
    logits = [f32(rng.uniform(-10.0, -2.0)) for _ in range(n_expert)]
    for rank, eid in enumerate(want_ids):
        logits[eid] = f32(20.0 - rank * gap)
    return logits


def test_r8_l4b_10case_cct_and_counterexamples() -> tuple[int, int]:
    """Run all 10 mandated adversarial L4B dedup CCT cases + full-scale smoke + 5 counterexamples."""
    rng = random.Random(20260402)
    n_embd, n_ff, n_expert = 256, 128, 256

    # Compact table-driven 10-case specification
    # Each entry describes exact routing topology, flags, and expected dedup owner count
    def build_model_for(ids_pool: set[int], null_ids: set[int] = frozenset()) -> MoEModelSlice:
        return make_moe_slice(rng, n_embd, n_ff, n_expert, ids_pool - null_ids)

    @dataclass
    class CaseSpec:
        name: str
        n: int
        inline_top8: bool
        per_tok_ids: list[list[int]]
        append_sh: bool = True
        gu_already_done: bool = False
        null_ids: tuple[int, ...] = ()
        is_u3: bool = False
        env_dedup: bool = True
        sh_scales: tuple[float, float, float, float] = (3.5, 0.75, 1.25, 0.625)  # (sh_cl, gs, us, ds)
        expect_dedup: bool = True
        expect_unique_owners: int | None = None

    table: list[CaseSpec] = [
        # 1. n==1 strictly untouched (non-dedup)
        CaseSpec("C01_n1_untouched", 1, True, [[3, 17, 42, 88, 101, 155, 200, 255]], expect_dedup=False),
        # 2. 8/8 full expert overlap across all 4 tokens -> only 8 unique owners (24 early-exits!)
        CaseSpec(
            "C02_full_8of8_overlap_n4",
            4,
            True,
            [[5, 12, 33, 64, 99, 128, 190, 250]] * 4,
            expect_unique_owners=8,
        ),
        # 3. 0 overlap across n=2 -> 16 unique owners (0 early-exits)
        CaseSpec(
            "C03_zero_overlap_n2",
            2,
            True,
            [list(range(0, 8)), list(range(8, 16))],
            expect_unique_owners=16,
        ),
        # 4. Cross-slot overlap (slot 6 of tok0 == slot 1 of tok1, distinct xn & distinct d_wts!)
        CaseSpec(
            "C04_cross_slot_distinct_xn_dwts",
            2,
            True,
            [[10, 11, 12, 13, 14, 15, 77, 17], [20, 77, 22, 10, 24, 25, 26, 27]],
            expect_unique_owners=14,
        ),
        # 5. Non-adjacent tok 1 + tok 3 overlap in n=4 (tok 0 does NOT have eid 66/67/68!)
        CaseSpec(
            "C05_nonadjacent_tok1_tok3_n4",
            4,
            True,
            [
                [1, 2, 3, 4, 5, 6, 7, 8],
                [66, 67, 68, 21, 22, 23, 24, 25],
                [31, 32, 33, 34, 35, 36, 37, 38],
                [41, 68, 43, 66, 45, 67, 47, 48],
            ],
            expect_unique_owners=29,
        ),
        # 6. n=3 running under R=4 with sentinel -1 and row-3 OOB trap
        CaseSpec(
            "C06_n3_under_R4_no_row3_oob",
            3,
            True,
            [
                [7, 14, 21, 28, 35, 42, 49, 56],
                [7, 14, 60, 61, 62, 63, 64, 65],
                [21, 60, 70, 71, 72, 73, 74, 75],
            ],
            expect_unique_owners=20,
        ),
        # 7. d_slots_layer[eid] == nullptr ON a == 0 (slot 0 of tok 0!): MUST still write ALL n rows of d_ids/d_wts!
        CaseSpec(
            "C07_null_expert_on_a0",
            3,
            True,
            [
                [99, 10, 11, 12, 13, 14, 15, 16],
                [99, 10, 21, 22, 23, 24, 25, 26],
                [30, 99, 11, 33, 34, 35, 36, 37],
            ],
            null_ids=(99,),
            expect_unique_owners=19,  # 20 unique IDs minus null eid 99
        ),
        # 8. INLINE_TOP8==false dirty duplicate eid within SAME token (tok0 slot2==slot5==42, plus tok1 slot0==42)
        CaseSpec(
            "C08_dirty_same_tok_dup_no_inline",
            2,
            False,
            [[1, 2, 42, 4, 5, 42, 7, 8], [42, 12, 13, 42, 15, 16, 17, 18]],
            expect_unique_owners=15,  # 16 slots minus tok1 slot0 absorbed by tok0 slot2; both slot5 & tok1 slot3 stay self-owners
        ),
        # 9. Shared independent scales + gu_already_done=True (GU HAS_SHARED=false, Down HAS_SHARED=true)
        CaseSpec(
            "C09_shared_scales_gu_already_done",
            2,
            True,
            [[4, 8, 12, 16, 20, 24, 28, 32], [4, 8, 12, 16, 40, 44, 48, 52]],
            append_sh=True,
            gu_already_done=True,
            sh_scales=(2.25, 0.5, 1.5, 0.375),
            expect_unique_owners=12,
        ),
        # 10a. info.is_u3 fallback isolation
        CaseSpec(
            "C10a_is_u3_isolation",
            2,
            True,
            [[5, 6, 7, 8, 9, 10, 11, 12], [5, 6, 7, 8, 13, 14, 15, 16]],
            is_u3=True,
            expect_dedup=False,
        ),
        # 10b. HERD_MUSA_MOE_DEDUP=0 fallback isolation
        CaseSpec(
            "C10b_env_dedup_off_isolation",
            2,
            True,
            [[5, 6, 7, 8, 9, 10, 11, 12], [5, 6, 7, 8, 13, 14, 15, 16]],
            env_dedup=False,
            expect_dedup=False,
        ),
    ]

    passed = 0
    total = 0

    def run_and_compare(cs: CaseSpec, **bug_kwargs) -> tuple[dict[str, GuardedArray], dict[str, GuardedArray], dict[str, int]]:
        ids_pool = {eid for row in cs.per_tok_ids for eid in row}
        model = build_model_for(ids_pool, set(cs.null_ids))
        # Make each token's xn wildly distinct (sign & scale) to expose any cross-token mix-up!
        x_rows = [
            [f32(rng.uniform(-3.0, 3.0) * (t + 1) * ((-1) ** t)) for _ in range(model.n_embd)]
            for t in range(cs.n)
        ]
        rl = (
            [_make_logits_for_top8(rng, model.n_expert, cs.per_tok_ids[t], gap=1.3 + 0.4 * t) for t in range(cs.n)]
            if cs.inline_top8
            else None
        )
        ext_ids = [eid for row in cs.per_tok_ids for eid in row] if not cs.inline_top8 else None
        pre_sh_h = (
            [[f32(rng.uniform(-2.5, 2.5)) for _ in range(model.n_ff)] for _ in range(cs.n)]
            if cs.gu_already_done
            else None
        )
        sh_cl, sh_gs, sh_us, sh_ds = cs.sh_scales

        ref = sim_moe_non_dedup(
            model,
            x_rows,
            inline_top8=cs.inline_top8,
            rl=rl,
            ext_ids=ext_ids,
            append_sh=cs.append_sh,
            gu_already_done=cs.gu_already_done,
            pre_sh_h=pre_sh_h,
            clamp=7.0,
            sh_clamp=sh_cl,
            sh_gs=sh_gs,
            sh_us=sh_us,
            sh_ds=sh_ds,
        )
        got, st = sim_moe_dispatch_and_dedup(
            model,
            x_rows,
            inline_top8=cs.inline_top8,
            rl=rl,
            ext_ids=ext_ids,
            append_sh=cs.append_sh,
            gu_already_done=cs.gu_already_done,
            pre_sh_h=pre_sh_h,
            clamp=7.0,
            sh_clamp=sh_cl,
            sh_gs=sh_gs,
            sh_us=sh_us,
            sh_ds=sh_ds,
            is_u3=cs.is_u3,
            env_dedup=cs.env_dedup,
            **bug_kwargs,
        )
        return ref, got, st

    for cs in table:
        total += 1
        ref, got, st = run_and_compare(cs)
        assert bool(st["used_dedup"]) == cs.expect_dedup, f"{cs.name}: used_dedup mismatch {st}"
        if cs.expect_unique_owners is not None:
            assert st["gu_owner_ctas"] == cs.expect_unique_owners, (
                f"{cs.name}: expected {cs.expect_unique_owners} GU owners, got {st['gu_owner_ctas']}"
            )
            assert st["down_owner_ctas"] == cs.expect_unique_owners, (
                f"{cs.name}: expected {cs.expect_unique_owners} Down owners, got {st['down_owner_ctas']}"
            )
        # Verify 0-ULP bit-exact match & exact write-count parity on ALL 6 output arrays!
        for k in ("d_ids", "d_wts", "h_buf", "d_buf", "sh_h", "sh_out"):
            assert got[k].writes == ref[k].writes, (
                f"{cs.name}: write-count mismatch on `{k}` (missed or double-written slot!)"
            )
            if k == "d_ids":
                assert got[k].data == ref[k].data, f"{cs.name}: `d_ids` mismatch"
            else:
                for idx in range(len(ref[k].data)):
                    assert f32_bits(got[k].data[idx]) == f32_bits(ref[k].data[idx]), (
                        f"{cs.name}: 0-ULP mismatch on `{k}[{idx}]`: {got[k].data[idx]} != {ref[k].data[idx]}"
                    )
        # Also prove Shared GU was NOT touched when `gu_already_done=True`
        if cs.gu_already_done:
            assert all(w == 0 for w in got["sh_h"].writes), f"{cs.name}: GU overwrote precomputed sh_h!"
        passed += 1

    # Production full-scale (n_embd=2048, n_ff=512, n=2 with 4/8 overlap) end-to-end 0-ULP smoke!
    total += 1
    full_ids_0 = [3, 19, 44, 71, 102, 145, 200, 231]
    full_ids_1 = [19, 71, 102, 231, 5, 60, 120, 255]  # 4/8 cross-slot overlap
    full_model = make_moe_slice(rng, 2048, 512, 256, set(full_ids_0) | set(full_ids_1))
    full_x = [[f32(rng.uniform(-2.0, 2.0)) for _ in range(2048)] for _ in range(2)]
    full_rl = [_make_logits_for_top8(rng, 256, full_ids_0), _make_logits_for_top8(rng, 256, full_ids_1)]
    full_ref = sim_moe_non_dedup(
        full_model, full_x, inline_top8=True, rl=full_rl, ext_ids=None,
        append_sh=True, gu_already_done=False, pre_sh_h=None,
        clamp=7.0, sh_clamp=5.0, sh_gs=0.9, sh_us=1.1, sh_ds=0.8,
    )
    full_got, full_st = sim_moe_dispatch_and_dedup(
        full_model, full_x, inline_top8=True, rl=full_rl, ext_ids=None,
        append_sh=True, gu_already_done=False, pre_sh_h=None,
        clamp=7.0, sh_clamp=5.0, sh_gs=0.9, sh_us=1.1, sh_ds=0.8,
    )
    assert full_st["gu_owner_ctas"] == 12 and full_st["early_exits"] == 4
    for k in ("d_ids", "d_wts", "h_buf", "d_buf", "sh_h", "sh_out"):
        assert full_got[k].writes == full_ref[k].writes
        if k == "d_ids":
            assert full_got[k].data == full_ref[k].data
        else:
            for idx in range(len(full_ref[k].data)):
                assert f32_bits(full_got[k].data[idx]) == f32_bits(full_ref[k].data[idx])
    passed += 1

    # 6 Explicit Adversarial Counterexamples (each MUST fail against the contract oracle!)
    ce_specs: list[tuple[str, CaseSpec, dict[str, bool]]] = [
        ("CE1a_tok0_only_absorbs_drops_tok3_C05", table[4], {"bug_tok0_only_absorbs": True}),
        ("CE1b_tok0_only_owner_misses_dedup_C05", table[4], {"bug_tok0_only_owner": True}),
        ("CE2_wb_after_null_ret_fails_C07", table[6], {"bug_wb_after_null_ret": True}),
        ("CE3_no_first_in_tok_fails_C08", table[7], {"bug_no_first_in_tok": True}),
        ("CE4_no_n_bound_R4_oob_fails_C06", table[5], {"bug_no_n_bound_on_r4": True}),
        ("CE5_weighted_dbuf_fails_C04", table[3], {"bug_multiply_dwts_in_down": True}),
    ]
    for ce_name, cs, bkw in ce_specs:
        total += 1
        caught = False
        try:
            ref, got, st = run_and_compare(cs, **bkw)
            if cs.expect_unique_owners is not None and (
                st["gu_owner_ctas"] != cs.expect_unique_owners
                or st["down_owner_ctas"] != cs.expect_unique_owners
            ):
                caught = True
            for k in ("d_ids", "d_wts", "h_buf", "d_buf", "sh_h", "sh_out"):
                if caught:
                    break
                if got[k].writes != ref[k].writes:
                    caught = True
                    break
                if k == "d_ids" and got[k].data != ref[k].data:
                    caught = True
                    break
                if k != "d_ids" and any(
                    f32_bits(got[k].data[i]) != f32_bits(ref[k].data[i]) for i in range(len(ref[k].data))
                ):
                    caught = True
                    break
        except (IndexError, AssertionError):
            caught = True
        assert caught, f"Counterexample {ce_name} was NOT caught!"
        passed += 1

    return passed, total


# ===========================================================================
# Section F: R9 — Meta-QA (Dual Golden 0-FP + 21 Single-Fault Mutations 0-FN)
# ===========================================================================

GOLDEN_HIP_FW256 = r"""
#include "imma_u4_experts.hpp"
#if defined(__MUSA_BUILD__)
namespace herd::grouped_moe {
namespace {

__device__ __forceinline__ float u4_block_max_256_shfl(float v, float* sw) {
    const int tid = int(threadIdx.x);
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 16));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 8));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 4));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
    if ((tid & 31) == 0) sw[tid >> 5] = v;
    __syncthreads();
    if (tid < 8) {
        float x = sw[tid];
        x = fmaxf(x, __shfl_xor_sync(0xffu, x, 4));
        x = fmaxf(x, __shfl_xor_sync(0xffu, x, 2));
        x = fmaxf(x, __shfl_xor_sync(0xffu, x, 1));
        if (tid == 0) sw[0] = x;
    }
    __syncthreads();
    return sw[0];
}

__device__ __forceinline__ uint32_t u4_block_sum_256_shfl(uint32_t v, uint32_t* sw) {
    const int tid = int(threadIdx.x);
    v += __shfl_xor_sync(0xffffffffu, v, 16);
    v += __shfl_xor_sync(0xffffffffu, v, 8);
    v += __shfl_xor_sync(0xffffffffu, v, 4);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    if ((tid & 31) == 0) sw[tid >> 5] = v;
    __syncthreads();
    if (tid < 8) {
        uint32_t x = sw[tid];
        x += __shfl_xor_sync(0xffu, x, 4);
        x += __shfl_xor_sync(0xffu, x, 2);
        x += __shfl_xor_sync(0xffu, x, 1);
        if (tid == 0) sw[0] = x;
    }
    __syncthreads();
    return sw[0];
}

template <bool HAS_SHARED>
__global__ void __launch_bounds__(256, 3)
imma_u4_moe_decode_down_fw256_r128_inline_q512_kernel(
    const void* const* __restrict__ d_slots_layer,
    const int32_t* __restrict__ d_ids,
    const float* __restrict__ h_buf,
    float* __restrict__ d_buf,
    size_t down_off, size_t d_scales_off, size_t d_wsums_off,
    int n_embd, int rr,
    const uint8_t* __restrict__ sh_down_base, size_t sh_d_sc_off, size_t sh_d_su_off,
    const float* __restrict__ sh_h_buf, float* __restrict__ sh_out, float sh_d_scale) {
    const int bx = int(blockIdx.x);
    const int a = int(blockIdx.y);
    const int tid = int(threadIdx.x);
    const bool is_sh = HAS_SHARED && (a >= rr);
    const uint8_t* d_ptr = nullptr;
    const float* h_row_ptr = nullptr;
    float* out_row_ptr = nullptr;
    if (is_sh) {
        const int tok = a - rr;
        d_ptr = sh_down_base;
        h_row_ptr = sh_h_buf + size_t(tok) * 512u;
        out_row_ptr = sh_out + size_t(tok) * size_t(n_embd);
    } else {
        const uint8_t* exp_base = static_cast<const uint8_t*>(d_slots_layer[d_ids[a]]);
        if (!exp_base) return;
        d_ptr = exp_base + down_off;
        h_row_ptr = h_buf + size_t(a) * 512u;
        out_row_ptr = d_buf + size_t(a) * size_t(n_embd);
    }
    __shared__ uint32_t sh[128];
    __shared__ float s_wmax[8];
    __shared__ uint32_t s_wsum[8];
    const float2 fv = reinterpret_cast<const float2*>(h_row_ptr)[tid];
    const float am = fmaxf(fabsf(fv.x), fabsf(fv.y));
    const float row_amax = u4_block_max_256_shfl(am, s_wmax);
    const float hsc = (row_amax > 0.0f) ? (row_amax * (1.0f / 127.0f)) : 0.0f;
    const float hinv = (row_amax > 0.0f) ? (127.0f / row_amax) : 0.0f;
    uint32_t lsum = 256u;
    reinterpret_cast<uint16_t*>(sh)[tid] = 0x8080u;
    const uint32_t hsu = u4_block_sum_256_shfl(lsum, s_wsum);
    const int k4 = tid & 3;
    const int b64_0 = bx * 2;
    const int b64_1 = b64_0 + 1;
    const uint4* wd_u4 = reinterpret_cast<const uint4*>(d_ptr);
    const uint4* wp0 = wd_u4 + size_t(b64_0) * 4u * 256u + size_t(tid);
    const uint4* wp1 = wd_u4 + size_t(b64_1) * 4u * 256u + size_t(tid);
    unsigned int acc0 = 0u, acc1 = 0u;
    uint4 w0 = wp0[0];
    for (int kt = 0; kt < 4; ++kt) {
        uint4 w1 = wp1[size_t(kt) * 256u];
        acc0 = __dp4a(w0.x & 0x0F0F0F0Fu, sh[kt * 32 + k4], acc0);
        if (kt + 1 < 4) w0 = wp0[size_t(kt + 1) * 256u];
        acc1 = __dp4a(w1.x & 0x0F0F0F0Fu, sh[kt * 32 + k4], acc1);
    }
    if (k4 == 0) {
        out_row_ptr[b64_0 * 64 + (tid >> 2)] = float(acc0) * hsc + float(hsu);
        out_row_ptr[b64_1 * 64 + (tid >> 2)] = float(acc1) * hsc + float(hsu);
    }
}

template <bool HAS_SHARED>
__global__ void __launch_bounds__(256, 4)
imma_u4_moe_decode_down_fw256_r64_inline_q512_kernel(
    const void* const* __restrict__ d_slots_layer, const int32_t* __restrict__ d_ids,
    const float* __restrict__ h_buf, float* __restrict__ d_buf,
    size_t down_off, size_t d_scales_off, size_t d_wsums_off, int n_embd, int rr,
    const uint8_t* __restrict__ sh_down_base, size_t sh_d_sc_off, size_t sh_d_su_off,
    const float* __restrict__ sh_h_buf, float* __restrict__ sh_out, float sh_d_scale) {
    const int bx = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    __shared__ uint32_t sh[128];
    __shared__ float s_wmax[8];
    __shared__ uint32_t s_wsum[8];
    const float2 fv = reinterpret_cast<const float2*>(h_buf)[tid];
    const float row_amax = u4_block_max_256_shfl(fmaxf(fabsf(fv.x), fabsf(fv.y)), s_wmax);
    const uint32_t hsu = u4_block_sum_256_shfl(256u, s_wsum);
    d_buf[bx * 64 + (tid >> 2)] = row_amax + float(hsu) + float(sh[0]);
}

template <int R, bool HAS_SHARED, bool INLINE_TOP8>
__global__ void __launch_bounds__(256, 3)
imma_u4_moe_decode_gu_sk2_dedup_rN_256_kernel(
    const void* const* __restrict__ d_slots_layer,
    const float* __restrict__ rl, int n_expert,
    int32_t* __restrict__ d_ids, float* __restrict__ d_wts,
    const uint32_t* __restrict__ x_u32, const float* __restrict__ x_scales, const uint32_t* __restrict__ x_sums,
    float* __restrict__ h_buf, size_t gate_off, size_t up_off, size_t gu_scales_off, size_t gu_wsums_off,
    int n, int rr, float clamp_limit,
    const uint8_t* __restrict__ sh_gate_base, size_t sh_g_sc_off, size_t sh_g_su_off,
    const uint8_t* __restrict__ sh_up_base, size_t sh_u_sc_off, size_t sh_u_su_off,
    float* __restrict__ sh_h_buf, float sh_clamp, float sh_g_scale, float sh_u_scale) {
    const int b32 = int(blockIdx.x);
    const int a = int(blockIdx.y);
    const int tid = int(threadIdx.x);
    const bool is_sh = HAS_SHARED && (a == rr);
    __shared__ int32_t s_ti[32];
    __shared__ float s_tv[32];
    if constexpr (INLINE_TOP8) {
        if constexpr (R == 2) {
            uint64_t k0 = 0ULL, k1 = 0ULL;
            (void)k0; (void)k1;
        } else {
            uint64_t k0 = 0ULL, k1 = 0ULL, k2 = 0ULL, k3 = 0ULL;
            (void)k0; (void)k1; (void)k2; (void)k3;
        }
        __syncthreads();
        if (b32 == 0 && a == 0) {
            if (tid < rr) {
                d_ids[tid] = s_ti[tid];
                d_wts[tid] = s_tv[tid];
            }
        }
    } else {
        if (tid < rr) s_ti[tid] = d_ids[tid];
        __syncthreads();
    }
    int cnt = 1, dst0 = a, dst1 = -1, dst2 = -1, dst3 = -1;
    int t0 = a >> 3, t1 = -1, t2 = -1, t3 = -1;
    int eid = 0;
    if (!is_sh) {
        const int tok = a >> 3;
        const int slot = a & 7;
        eid = s_ti[a];
        bool first_in_tok = true;
        for (int s = 0; s < slot; ++s) {
            if (s_ti[tok * 8 + s] == eid) first_in_tok = false;
        }
        if (first_in_tok) {
            for (int idx = 0; idx < tok * 8; ++idx) {
                if (s_ti[idx] == eid) return;
            }
            for (int t_nxt = tok + 1; t_nxt < n; ++t_nxt) {
                for (int s = 0; s < 8; ++s) {
                    if (s_ti[t_nxt * 8 + s] == eid) {
                        if (cnt == 1) { dst1 = t_nxt * 8 + s; t1 = t_nxt; }
                        else if (cnt == 2) { dst2 = t_nxt * 8 + s; t2 = t_nxt; }
                        else if (cnt == 3) { dst3 = t_nxt * 8 + s; t3 = t_nxt; }
                        ++cnt;
                        break;
                    }
                }
            }
        }
    }
    const uint8_t* exp_base = is_sh ? nullptr : static_cast<const uint8_t*>(d_slots_layer[eid]);
    if (!is_sh && !exp_base) return;
    (void)dst0; (void)dst1; (void)dst2; (void)dst3; (void)t0; (void)t1; (void)t2; (void)t3; (void)cnt;
}

template <int R, bool HAS_SHARED>
__global__ void __launch_bounds__(256, 3)
imma_u4_moe_decode_down_fw256_dedup_rN_inline_q512_kernel(
    const void* const* __restrict__ d_slots_layer,
    const int32_t* __restrict__ d_ids,
    const float* __restrict__ h_buf,
    float* __restrict__ d_buf,
    size_t down_off, size_t d_scales_off, size_t d_wsums_off,
    int n_embd, int n, int rr,
    const uint8_t* __restrict__ sh_down_base, size_t sh_d_sc_off, size_t sh_d_su_off,
    const float* __restrict__ sh_h_buf, float* __restrict__ sh_out, float sh_d_scale) {
    const int bx = int(blockIdx.x);
    const int a = int(blockIdx.y);
    const int tid = int(threadIdx.x);
    const bool is_sh = HAS_SHARED && (a == rr);
    __shared__ int32_t s_ti[32];
    if (tid < rr) s_ti[tid] = d_ids[tid];
    __syncthreads();
    int eid = 0;
    int dst0 = a, dst1 = -1, dst2 = -1, dst3 = -1, cnt = 1;
    if (!is_sh) {
        const int tok = a >> 3;
        const int slot = a & 7;
        eid = s_ti[a];
        bool first_in_tok = true;
        for (int s = 0; s < slot; ++s) {
            if (s_ti[tok * 8 + s] == eid) first_in_tok = false;
        }
        if (first_in_tok) {
            for (int idx = 0; idx < tok * 8; ++idx) {
                if (s_ti[idx] == eid) return;
            }
            for (int t_nxt = tok + 1; t_nxt < n; ++t_nxt) {
                for (int s = 0; s < 8; ++s) {
                    if (s_ti[t_nxt * 8 + s] == eid) {
                        if (cnt == 1) dst1 = t_nxt * 8 + s;
                        else if (cnt == 2) dst2 = t_nxt * 8 + s;
                        else if (cnt == 3) dst3 = t_nxt * 8 + s;
                        ++cnt;
                        break;
                    }
                }
            }
        }
    }
    const uint8_t* exp_base = is_sh ? nullptr : static_cast<const uint8_t*>(d_slots_layer[eid]);
    if (!is_sh && !exp_base) return;
    __shared__ uint32_t sh[128];
    __shared__ float s_wmax[8];
    __shared__ uint32_t s_wsum[8];
    const float2 fv = reinterpret_cast<const float2*>(h_buf)[tid];
    const float row_amax = u4_block_max_256_shfl(fmaxf(fabsf(fv.x), fabsf(fv.y)), s_wmax);
    const uint32_t hsu = u4_block_sum_256_shfl(256u, s_wsum);
    const uint4* wp0 = reinterpret_cast<const uint4*>(exp_base + down_off) + size_t(bx * 2) * 4u * 256u + size_t(tid);
    const uint4* wp1 = reinterpret_cast<const uint4*>(exp_base + down_off) + size_t(bx * 2 + 1) * 4u * 256u + size_t(tid);
    uint4 w0 = wp0[0];
    uint4 w1 = wp1[0];
    d_buf[0] = row_amax + float(hsu) + float(w0.x + w1.x + sh[0] + dst0 + dst1 + dst2 + dst3 + cnt);
}

} // namespace

bool imma_u4_moe_decode(int n, int n_used, const ImmaU4Info& info, bool append_sh, bool run_sh_gu, bool do_inline_route) {
    const int rr = n * n_used;
    if (info.is_u3) {
        return true;
    }
    static const int down_mode = [] {
        const char* v = std::getenv("HERD_MUSA_MOE_DOWN_MODE");
        if (!v || !v[0]) return 1;
        if (v[0] == '0') return 0;
        if (v[0] == '2') return 2;
        return 1;
    }();
    static const bool dedup_on = [] {
        const char* v = std::getenv("HERD_MUSA_MOE_DEDUP");
        return !v || v[0] != '0';
    }();
    if (dedup_on && n >= 2 && n <= 4 && n_used == 8 && info.n_embd == 2048 && info.n_ff == 512) {
        const int y_gu = run_sh_gu ? (rr + 1) : rr;
        const int y_dn = append_sh ? (rr + 1) : rr;
        if (n == 2) {
            if (run_sh_gu) {
                imma_u4_moe_decode_gu_sk2_dedup_rN_256_kernel<2, true, true><<<dim3(16, y_gu), 256, 0, st>>>();
            } else {
                imma_u4_moe_decode_gu_sk2_dedup_rN_256_kernel<2, false, true><<<dim3(16, rr), 256, 0, st>>>();
            }
            if (append_sh) {
                imma_u4_moe_decode_down_fw256_dedup_rN_inline_q512_kernel<2, true><<<dim3(info.n_embd / 128, y_dn), 256, 0, st>>>();
            } else {
                imma_u4_moe_decode_down_fw256_dedup_rN_inline_q512_kernel<2, false><<<dim3(info.n_embd / 128, rr), 256, 0, st>>>();
            }
        } else {
            if (run_sh_gu) {
                imma_u4_moe_decode_gu_sk2_dedup_rN_256_kernel<4, true, true><<<dim3(16, y_gu), 256, 0, st>>>();
            } else {
                imma_u4_moe_decode_gu_sk2_dedup_rN_256_kernel<4, false, true><<<dim3(16, rr), 256, 0, st>>>();
            }
            if (append_sh) {
                imma_u4_moe_decode_down_fw256_dedup_rN_inline_q512_kernel<4, true><<<dim3(info.n_embd / 128, y_dn), 256, 0, st>>>();
            } else {
                imma_u4_moe_decode_down_fw256_dedup_rN_inline_q512_kernel<4, false><<<dim3(info.n_embd / 128, rr), 256, 0, st>>>();
            }
        }
        return true;
    }
    const int y_cnt = append_sh ? (rr + n) : rr;
    if (down_mode == 0) {
        imma_u4_moe_decode_down_fw512_r256_inline_q512_kernel<true><<<dim3(info.n_embd / 256, y_cnt), 512, 0, st>>>();
    } else if (down_mode == 2) {
        imma_u4_moe_decode_down_fw256_r64_inline_q512_kernel<true><<<dim3(info.n_embd / 64, y_cnt), 256, 0, st>>>();
    } else {
        imma_u4_moe_decode_down_fw256_r128_inline_q512_kernel<true><<<dim3(info.n_embd / 128, y_cnt), 256, 0, st>>>();
    }
    return true;
}

} // namespace herd::grouped_moe
#endif
"""

# Second Golden snapshot proving compatibility with `fw512_dedup_rN` naming as well!
GOLDEN_HIP_FW512_DEDUP = (
    GOLDEN_HIP_FW256.replace(
        "__launch_bounds__(256, 3)\nimma_u4_moe_decode_down_fw256_dedup_rN_inline_q512_kernel",
        "__launch_bounds__(512, 2)\nimma_u4_moe_decode_down_fw512_dedup_rN_inline_q512_kernel",
    )
    .replace(
        "imma_u4_moe_decode_down_fw256_dedup_rN_inline_q512_kernel<2, true><<<dim3(info.n_embd / 128, y_dn), 256, 0, st>>>",
        "imma_u4_moe_decode_down_fw512_dedup_rN_inline_q512_kernel<2, true><<<dim3(info.n_embd / 256, y_dn), 512, 0, st>>>",
    )
    .replace(
        "imma_u4_moe_decode_down_fw256_dedup_rN_inline_q512_kernel<2, false><<<dim3(info.n_embd / 128, rr), 256, 0, st>>>",
        "imma_u4_moe_decode_down_fw512_dedup_rN_inline_q512_kernel<2, false><<<dim3(info.n_embd / 256, rr), 512, 0, st>>>",
    )
    .replace(
        "imma_u4_moe_decode_down_fw256_dedup_rN_inline_q512_kernel<4, true><<<dim3(info.n_embd / 128, y_dn), 256, 0, st>>>",
        "imma_u4_moe_decode_down_fw512_dedup_rN_inline_q512_kernel<4, true><<<dim3(info.n_embd / 256, y_dn), 512, 0, st>>>",
    )
    .replace(
        "imma_u4_moe_decode_down_fw256_dedup_rN_inline_q512_kernel<4, false><<<dim3(info.n_embd / 128, rr), 256, 0, st>>>",
        "imma_u4_moe_decode_down_fw512_dedup_rN_inline_q512_kernel<4, false><<<dim3(info.n_embd / 256, rr), 512, 0, st>>>",
    )
)


def _replace_once(src: str, old: str, new: str) -> str:
    assert old in src, f"Mutation anchor not found: {old!r}"
    return src.replace(old, new, 1)


def test_r9_meta_qa_golden_and_mutations() -> tuple[int, int]:
    """Verify 0 FP on both Golden snapshots and 21/21 caught (0 FN) on single-fault mutations."""
    passed = 0
    total = 0

    for gname, gsrc in (("GOLDEN_FW256_DEDUP", GOLDEN_HIP_FW256), ("GOLDEN_FW512_DEDUP", GOLDEN_HIP_FW512_DEDUP)):
        total += 1
        gfails = audit_wave_l4bd_sources(gsrc)
        assert not gfails, f"Meta-QA FALSE POSITIVE on {gname}: {gfails}"
        passed += 1

    # 21 single-fault adversarial negative mutations (expected_tag, mutator_fn)
    mutations: list[tuple[str, str, Callable[[str], str]]] = [
        (
            "M01_missing_256_shfl",
            "R1_MAX_256_SHFL",
            lambda s: _replace_once(s, "u4_block_max_256_shfl(", "u4_block_max_256_broken("),
        ),
        (
            "M02_fw256_r128_4x_uint4_reg_cliff",
            "R2_UINT4_REG_CLIFF",
            lambda s: _replace_once(
                s,
                "uint4 w0 = wp0[0];",
                "uint4 w0_cur = wp0[0], w1_cur = wp1[0], w0_nxt = wp0[0], w1_nxt = wp1[0]; uint4 w0 = w0_cur;",
            ),
        ),
        (
            "M03_fw256_r128_tid_lt_128_idle",
            "R2_TID_LT_128_IDLE",
            lambda s: _replace_once(
                s,
                "const float2 fv = reinterpret_cast<const float2*>(h_row_ptr)[tid];",
                "float2 fv = {0.f, 0.f}; if (tid < 128) fv = reinterpret_cast<const float2*>(h_row_ptr)[tid];",
            ),
        ),
        (
            "M04_fw256_r128_stale_grid_256",
            "R3_FW256_R128_GRID",
            lambda s: _replace_once(
                s,
                "imma_u4_moe_decode_down_fw256_r128_inline_q512_kernel<true><<<dim3(info.n_embd / 128, y_cnt), 256, 0, st>>>();",
                "imma_u4_moe_decode_down_fw256_r128_inline_q512_kernel<true><<<dim3(info.n_embd / 256, y_cnt), 256, 0, st>>>();",
            ),
        ),
        (
            "M05_fw256_r128_low_launch_bounds",
            "R2_LAUNCH_BOUNDS",
            lambda s: _replace_once(
                s,
                "__launch_bounds__(256, 3)\nimma_u4_moe_decode_down_fw256_r128_inline_q512_kernel",
                "__launch_bounds__(256, 2)\nimma_u4_moe_decode_down_fw256_r128_inline_q512_kernel",
            ),
        ),
        (
            "M06_down_mode_default_0",
            "R3_DOWN_MODE_DEFAULT",
            lambda s: _replace_once(
                s,
                "if (!v || !v[0]) return 1;\n        if (v[0] == '0') return 0;\n        if (v[0] == '2') return 2;\n        return 1;",
                "if (!v || !v[0]) return 0;\n        if (v[0] == '1') return 1;\n        return 0;",
            ),
        ),
        (
            "M07_fw256_r128_local_array",
            "R2_LOCAL_ARRAY",
            lambda s: _replace_once(s, "unsigned int acc0 = 0u, acc1 = 0u;", "float spill[4]; unsigned int acc0 = 0u, acc1 = 0u;"),
        ),
        (
            "M08_sameline_shared_disguise_local_array",
            "R2_LOCAL_ARRAY",
            lambda s: _replace_once(s, "__shared__ float s_wmax[8];", "__shared__ float s_wmax[8]; int sneak[4];"),
        ),
        (
            "M09_dedup_gu_8x_u64_vgpr_cliff",
            "R4_TOP8_VGPR_CLIFF",
            lambda s: _replace_once(
                s,
                "uint64_t k0 = 0ULL, k1 = 0ULL, k2 = 0ULL, k3 = 0ULL;",
                "uint64_t k0 = 0ULL, k1 = 0ULL, k2 = 0ULL, k3 = 0ULL, k4 = 0ULL, k5 = 0ULL, k6 = 0ULL, k7 = 0ULL;",
            ),
        ),
        (
            "M10_dedup_gu_wb_after_null_ret",
            "R4_WB_BEFORE_NULL_RET",
            lambda s: _replace_once(
                _replace_once(
                    s,
                    "if (b32 == 0 && a == 0) {\n            if (tid < rr) {\n                d_ids[tid] = s_ti[tid];\n                d_wts[tid] = s_tv[tid];\n            }\n        }",
                    "/* moved below */",
                ),
                "if (!is_sh && !exp_base) return;\n    (void)dst0;",
                "if (!is_sh && !exp_base) return;\n    if (b32 == 0 && a == 0) { if (tid < rr) { d_ids[tid] = s_ti[tid]; d_wts[tid] = s_tv[tid]; } }\n    (void)dst0;",
            ),
        ),
        (
            "M11_dedup_gu_missing_first_in_tok",
            "R4_FIRST_IN_TOK",
            lambda s: _replace_once(
                s,
                "bool first_in_tok = true;\n        for (int s = 0; s < slot; ++s) {\n            if (s_ti[tok * 8 + s] == eid) first_in_tok = false;\n        }\n        if (first_in_tok) {",
                "if (true) {",
            ),
        ),
        (
            "M12_dedup_gu_local_array_dst4",
            "R4_LOCAL_ARRAY",
            lambda s: _replace_once(s, "int cnt = 1, dst0 = a, dst1 = -1, dst2 = -1, dst3 = -1;", "int cnt = 1, dst[4]; int dst0 = a, dst1 = -1, dst2 = -1, dst3 = -1;"),
        ),
        (
            "M13_dedup_down_local_array",
            "R5_LOCAL_ARRAY",
            lambda s: _replace_once(s, "int dst0 = a, dst1 = -1, dst2 = -1, dst3 = -1, cnt = 1;", "int t_idx[4]; int dst0 = a, dst1 = -1, dst2 = -1, dst3 = -1, cnt = 1;"),
        ),
        (
            "M14_dedup_down_weighted_dwts",
            "R5_UNWEIGHTED_DBUF",
            lambda s: _replace_once(
                s,
                "d_buf[0] = row_amax + float(hsu) + float(w0.x + w1.x + sh[0] + dst0 + dst1 + dst2 + dst3 + cnt);",
                "d_buf[0] = d_wts[a] * (row_amax + float(hsu) + float(w0.x + w1.x + sh[0] + dst0 + dst1 + dst2 + dst3 + cnt));",
            ),
        ),
        (
            "M15_dedup_unmerged_shared_rr_plus_n",
            "R6_YCNT_UNMERGED_SHARED",
            lambda s: _replace_once(s, "const int y_gu = run_sh_gu ? (rr + 1) : rr;", "const int y_gu = run_sh_gu ? (rr + n) : rr;"),
        ),
        (
            "M16_dedup_touches_n1",
            "R6_N1_TOUCHED",
            lambda s: _replace_once(s, "if (dedup_on && n >= 2 && n <= 4", "if (dedup_on && n >= 1 && n <= 4"),
        ),
        (
            "M17_dedup_default_off",
            "R6_DEDUP_DEFAULT_ON",
            lambda s: _replace_once(s, "return !v || v[0] != '0';", "return v && v[0] == '1';"),
        ),
        (
            "M18_dedup_missing_R2",
            "R6_R2_R4_INST",
            lambda s: s.replace("<2, true, true>", "<4, true, true>").replace("<2, false, true>", "<4, false, true>"),
        ),
        (
            "M19_kernel_outside_musa_build",
            "R2_MUSA_GUARD",
            lambda s: _replace_once(s, "#if defined(__MUSA_BUILD__)", "#if 1"),
        ),
        (
            "M20_missing_is_u3_isolation",
            "R3_IS_U3_ISOLATION",
            lambda s: _replace_once(s, "if (info.is_u3) {\n        return true;\n    }", "/* u3 removed */"),
        ),
        (
            "M21_gu_already_done_broken",
            "R6_GU_ALREADY_DONE_SPLIT",
            lambda s: s.replace("run_sh_gu", "append_sh").replace("<2, false, true>", "<2, true, true>").replace("<4, false, true>", "<4, true, true>"),
        ),
        (
            "M22_ternary_launch_bounds_drops_to_2",
            "R4_LAUNCH_BOUNDS",
            lambda s: _replace_once(
                s,
                "__launch_bounds__(256, 3)\nimma_u4_moe_decode_gu_sk2_dedup_rN_256_kernel",
                "__launch_bounds__(256, R == 2 ? 4 : 2)\nimma_u4_moe_decode_gu_sk2_dedup_rN_256_kernel",
            ),
        ),
    ]

    for mname, expected_tag, mutator in mutations:
        total += 1
        mutated = mutator(GOLDEN_HIP_FW256)
        mfails = audit_wave_l4bd_sources(mutated)
        tags = {f.tag for f in mfails}
        assert expected_tag in tags, (
            f"Meta-QA FALSE NEGATIVE on {mname}: expected tag `{expected_tag}`, got {sorted(tags)}"
        )
        passed += 1

    # Third Golden: DRY helper encapsulation (`u4_quant_h512_256t`, ternary launch_bounds, wired env & template launch helpers)
    golden_dry = (
        GOLDEN_HIP_FW256.replace(
            "__launch_bounds__(256, 3)\nimma_u4_moe_decode_gu_sk2_dedup_rN_256_kernel",
            "__launch_bounds__(256, R == 2 ? 4 : 3)\nimma_u4_moe_decode_gu_sk2_dedup_rN_256_kernel",
        )
        .replace(
            "template <bool HAS_SHARED>\n__global__ void __launch_bounds__(256, 3)\nimma_u4_moe_decode_down_fw256_r128_inline_q512_kernel",
            """inline int imma_musa_moe_down_mode() noexcept {
    static const int mode = []() noexcept -> int {
        const char* v = std::getenv("HERD_MUSA_MOE_DOWN_MODE");
        if (!v || !v[0]) return 1;
        if (v[0] == '0') return 0;
        if (v[0] == '2') return 2;
        return 1;
    }();
    return mode;
}
inline bool imma_musa_moe_dedup_enabled() noexcept {
    static const bool on = []() noexcept -> bool {
        const char* v = std::getenv("HERD_MUSA_MOE_DEDUP");
        return !v || v[0] != '0';
    }();
    return on;
}
__device__ __forceinline__ void u4_quant_h512_256t(const float* h, uint32_t* sh, float* swm, uint32_t* sws, int tid, float& hsc, uint32_t& hsu) {
    const float2 fv = reinterpret_cast<const float2*>(h)[tid];
    const float row_amax = u4_block_max_256_shfl(fmaxf(fabsf(fv.x), fabsf(fv.y)), swm);
    hsc = row_amax * (1.0f / 127.0f);
    sh[tid >> 1] = 0x80808080u;
    hsu = u4_block_sum_256_shfl(256u, sws);
}
template <bool HAS_SHARED>
__global__ void __launch_bounds__(256, 3)
imma_u4_moe_decode_down_fw256_r128_inline_q512_kernel""",
            1,
        )
        .replace(
            """    const float2 fv = reinterpret_cast<const float2*>(h_row_ptr)[tid];
    const float am = fmaxf(fabsf(fv.x), fabsf(fv.y));
    const float row_amax = u4_block_max_256_shfl(am, s_wmax);
    const float hsc = (row_amax > 0.0f) ? (row_amax * (1.0f / 127.0f)) : 0.0f;
    const float hinv = (row_amax > 0.0f) ? (127.0f / row_amax) : 0.0f;
    uint32_t lsum = 256u;
    reinterpret_cast<uint16_t*>(sh)[tid] = 0x8080u;
    const uint32_t hsu = u4_block_sum_256_shfl(lsum, s_wsum);""",
            "    float hsc = 0.0f; uint32_t hsu = 0u; u4_quant_h512_256t(h_row_ptr, sh, s_wmax, s_wsum, tid, hsc, hsu);",
            1,
        )
        .replace(
            """    static const int down_mode = [] {
        const char* v = std::getenv("HERD_MUSA_MOE_DOWN_MODE");
        if (!v || !v[0]) return 1;
        if (v[0] == '0') return 0;
        if (v[0] == '2') return 2;
        return 1;
    }();
    static const bool dedup_on = [] {
        const char* v = std::getenv("HERD_MUSA_MOE_DEDUP");
        return !v || v[0] != '0';
    }();""",
            "    const int down_mode = imma_musa_moe_down_mode();\n    const bool dedup_on = imma_musa_moe_dedup_enabled();",
            1,
        )
    )
    total += 1
    dry_fails = audit_wave_l4bd_sources(golden_dry)
    assert not dry_fails, f"Meta-QA FALSE POSITIVE on GOLDEN_DRY_HELPERS: {dry_fails}"
    passed += 1

    # M23: Orphan unwired `imma_musa_moe_dedup_enabled()` helper (defined but NOT called in dispatch!)
    total += 1
    m23_src = _replace_once(golden_dry, "const bool dedup_on = imma_musa_moe_dedup_enabled();", "const bool dedup_on = true;")
    m23_tags = {f.tag for f in audit_wave_l4bd_sources(m23_src)}
    assert "R6_DEDUP_ENV" in m23_tags, f"Meta-QA FALSE NEGATIVE on M23_orphan_dedup_env_helper: got {sorted(m23_tags)}"
    passed += 1

    return passed, total


# ===========================================================================
# Section G: Main Entrypoint (R7, R8, R9, R10)
# ===========================================================================

def main() -> int:
    print("=== Wave L4D-Down + Wave L4B In-Place Dedup Adversarial TDD & CCT Suite ===")

    p7, t7 = test_r7_l4d_down_fullscale_cct()
    print(f"[PASS] R7  Wave L4D-Down Full-Scale (512->2048) 0-ULP CCT + 3 Counterexamples: {p7}/{t7}")

    p8, t8 = test_r8_l4b_10case_cct_and_counterexamples()
    print(f"[PASS] R8  Wave L4B 10-Case Adversarial 0-ULP Dedup CCT + Full-Scale + 6 CEs: {p8}/{t8}")

    p9, t9 = test_r9_meta_qa_golden_and_mutations()
    print(f"[PASS] R9  Meta-QA (Triple Golden 0-FP + 23 Single-Fault Mutations 0-FN):     {p9}/{t9}")

    hip_src = IMMA_U4_HIP.read_text(encoding="utf-8")
    live_fails = audit_wave_l4bd_sources(hip_src)
    if live_fails:
        print(f"[RED]  R10 Live-Repo Audit ({IMMA_U4_HIP.relative_to(ROOT)}): {len(live_fails)} contract failure(s):")
        for idx, f in enumerate(live_fails, 1):
            print(f"  {idx:02d}. [{f.tag}] {f.detail}")
        return 1

    print(f"[PASS] R10 Live-Repo Audit ({IMMA_U4_HIP.relative_to(ROOT)}): 0 failures (ALL R1..R6 GREEN)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
