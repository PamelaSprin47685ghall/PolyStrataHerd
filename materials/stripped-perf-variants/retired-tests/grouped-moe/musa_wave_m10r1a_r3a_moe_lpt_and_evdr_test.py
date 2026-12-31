#!/usr/bin/env python3
"""Wave M10-R1a + Wave M10-R3a + Wave M10-Q1-Revert Adversarial QA Suite.

Audited repository targets:
  - features/grouped-moe/src/imma_u4_experts.hip
  - features/grouped-moe/src/seams.cpp
  - features/grouped-moe/src/imma_repack.hip

Ordered Requirements (N = 5):
  R1 (Wave M10-R1a Part A — R=2 `dedup_gu_rN` & `dedup_down_rN` Shared-First LPT):
     - R1.1_GU_LPT_ENTRY: Under `#if defined(__MUSA_BUILD__)`,
       `imma_u4_moe_decode_gu_sk2_dedup_rN_256_kernel` maps `by = int(blockIdx.y)` so
       `HAS_SHARED=true` places the heavy Shared slot (`cnt=2`) at `by == 0` (`a = rr`,
       `is_sh = true`) and shifts routed slots `0..rr-1` to `by == 1..rr` (`a = by - 1`,
       `is_sh = false`), while `HAS_SHARED=false` keeps `a = by`, `is_sh = false`.
     - R1.2_GU_R2_EPILOGUE_IS_SH: `dedup_gu_rN` R==2 epilogue (`if (half == 0 && k4 == 0)`)
       locally recomputes `ep_is_sh = HAS_SHARED && (int(blockIdx.y) == 0)` (FORBIDS stale
       `== rr`!), preserves `asm volatile` LICM barrier with uppercase `"+R"` (FORBIDS `"+r"`).
     - R1.3_DOWN_LPT_ENTRY: `imma_u4_moe_decode_down_fw256_dedup_rN_inline_q512_kernel`
       applies the identical Shared-First LPT bijection (`by == 0 -> is_sh`, `by >= 1 -> by - 1`)
       with zero stale `blockIdx.y == rr`.
     - R1.4_DEDUP_LAUNCH_GRID: `imma_launch_moe_dedup_rN` keeps `y_gu = run_sh_gu ? (rr + 1) : rr`
       and `y_dn = append_sh ? (rr + 1) : rr` (forbidding unmerged `rr + n`).

  R2 (Wave M10-R1a Part B — R=4/8 `subr2` Shared-First 2-Row Split + 32-MP Full Waves):
     - R2.1_SUBR2_LAUNCH_SH_SLOTS: `imma_launch_moe_dedup_subr2_compute` computes
       `sh_slots = (n + 1) >> 1` (or `(n + 1) / 2`) and launches `subr2` GU/Down with
       `y_gu = run_sh_gu ? (rr + sh_slots) : rr` and `y_dn = append_sh ? (rr + sh_slots) : rr`
       (B=4: `34*16 = 544 CTAs = 17.00 waves`; B=8: `68*16 = 1,088 CTAs = 34.00 waves`;
       odd `n in {1,3,5,7}` -> `sh_slots in {1,2,3,4}`).
     - R2.2_SUBR2_GU_ENTRY_AND_PACK: `imma_u4_moe_decode_gu_sk2_dedup_subr2_rN_256_kernel`
       sets `sh_slots = HAS_SHARED ? ((n + 1) >> 1) : 0`, `is_sh = HAS_SHARED && (by < sh_slots)`,
       `a = is_sh ? rr : (by - sh_slots)`, and for Shared computes `r0 = by * 2`,
       `cnt = min(2, n - r0)` (critical odd-`n` OOB guard!), `dst_pack`/`tok_pack` covering
       `{r0}` (if `cnt == 1`) or `{r0, r0+1}` (if `cnt == 2`) — strictly `<= 1` K-loop chunk!
     - R2.3_SUBR2_GU_EPILOGUE_AND_ASM: `subr2` GU epilogue keeps
       `asm volatile("" : "+R"(ep_eid), "+R"(ep_a) :: "memory")` (forbids lowercase `"+r"`)
       BEFORE `d_slots_layer[ep_eid]` and recomputes `ep_is_sh = HAS_SHARED && (ep_a < sh_slots)`
       (forbids stale `ep_a == rr`).
     - R2.4_SUBR2_DOWN_ENTRY_AND_PACK: `imma_u4_moe_decode_down_fw256_dedup_subr2_rN_inline_q512_kernel`
       matches R2.2 entry/packing (`sh_slots`, `is_sh`, `a`, `r0 = by * 2`, `cnt = min(2, n - r0)`,
       `dst_pack`).
     - R2.5_SUBR2_DOWN_QUANT_AND_EPILOGUE: `subr2` Down `off`-loop recomputes
       `q_is_sh = HAS_SHARED && (int(blockIdx.y) < ((n + 1) >> 1))` (forbids `== rr`), and
       epilogue keeps `"+R"` `asm volatile` LICM barrier + `ep_is_sh = HAS_SHARED && (ep_a < ...)`.
     - R2.6_SUBR2_HW_SAFETY: All 4 dedup kernels maintain 0 `__shfl_down_sync`, 0 `atomicAdd`,
       0 lowercase `"+r"` asm constraints.

  R3 (Wave M10-R3a — B=2 Miss-Beat `ev_dr` Post-Draft Deferred 13-Layer GDN `state_` D2D Restore):
     - R3.1_KEEP_GPU1_DEFER_STRUCT_AND_SCOPE: Inside `musa_sym_pp_bgen_mtp_tiktok`, `keep_gpu1`
       accepts an optional deferred-restore pointer defaulting to `nullptr`; when non-null and
       `kept < wlen && rec_n_ > 0 && snap1`, ONLY the `cudaMemcpyAsync(e1->state_, snap_src, ...)`
       is deferred, while `on_keep_truncate`, `draft_rows`, `on_keep`, `on_after_keep`, `pos_ += kept`,
       `ahead_pos_ = -1`, `win_ = 0` MUST stay immediate in `keep_gpu1`; when null, `cudaMemcpyAsync`
       still executes immediately on `st1`.
     - R3.2_EVDR_STRICT_ORDERING: In `if (N == 2)` -> `if (!want_wlen3_cur)` -> `if (!drw2_ok)`:
       `keep_gpu1(cur, kept_cur, &defer)` -> `launch_draft_slot(..., ev_dr, ...)` ->
       deferred `cudaMemcpyAsync(..., cudaMemcpyDeviceToDevice, st1)` -> `sym_pp_window_stage1(nxt)`.
       Strictly uses `st1` (FORBIDS `st0`!) and `cudaMemcpyDeviceToDevice`.
     - R3.3_UNCONDITIONAL_RESTORE_ON_EARLY_EXIT: The deferred `cudaMemcpyAsync` MUST NOT be gated
       by `want_next_cur` or `has_dr` so EOS / `max_new` / final-beat early exits still restore
       `e1->state_` cleanly before exit or next use.
     - R3.4_WLEN3_AND_OTHER_CALLERS_SAFE: `want_wlen3_cur` branch and initial `keep_gpu1(0, k0)`
       keep immediate (2-arg) `keep_gpu1` calls with no unconsumed deferred state.

  R4 (Wave M10-Q1 Clean Revert Guard — `imma_repack.hip`):
     - R4.1_NO_PACK_INJ_ENV: Zero `HERD_MUSA_GR_PACK_INJ`, `pack_inj_on`, `pack_tail_inj` remnants.
     - R4.2_NO_TAIL_INJ_HELPERS_OR_PARAM: Zero `imma_gr_tail_inj_accum_r1`,
       `imma_gr_tail_inj_accum_r2`, or `tail_inj` parameters/identifiers.
     - R4.3_GR_DISPATCH_RESTORED: `imma_gr_fused_norm_down_and_up_gate_mean` uses
       `(n_act + 15) / 16` without `gx_256` contraction (restoring `gr_norm_down_r2 <= 64 VGPR`).

  R5 (Algorithm G Constrained Combinatorial Testing + Quantitative Witnesses + Meta-QA 0% FP / 0% FN):
     - Table-driven 0-ULP behavioral oracles for R1 (R=2 LPT), R2 (R=4/8 subr2 2-row Shared split
       across all `n in 1..8`, including odd `n`), and R3 (dual-GPU concurrent stream/event timeline);
     - 9 quantitative adversarial counterexample witnesses (`W1..W9`);
     - 2 heterogeneous legal C++ Goldens (0% FP) + 28 targeted single-point mutants (28/28 exact
       Rule-ID kill rate, 0% FN) + Live Repo contract audit.
"""

from __future__ import annotations

import ast
import math
import pathlib
import random
import re
import struct
import unittest
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, NamedTuple, Optional, Sequence, Set, Tuple

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
U4_HIP_PATH = REPO_ROOT / "features" / "grouped-moe" / "src" / "imma_u4_experts.hip"
SEAMS_CPP_PATH = REPO_ROOT / "features" / "grouped-moe" / "src" / "seams.cpp"
REPACK_HIP_PATH = REPO_ROOT / "features" / "grouped-moe" / "src" / "imma_repack.hip"

GU_DEDUP_KERN = "imma_u4_moe_decode_gu_sk2_dedup_rN_256_kernel"
DOWN_DEDUP_KERN = "imma_u4_moe_decode_down_fw256_dedup_rN_inline_q512_kernel"
GU_SUBR2_KERN = "imma_u4_moe_decode_gu_sk2_dedup_subr2_rN_256_kernel"
DOWN_SUBR2_KERN = "imma_u4_moe_decode_down_fw256_dedup_subr2_rN_inline_q512_kernel"
SUBR2_DISPATCH_FN = "imma_launch_moe_dedup_subr2_compute"
DEDUP_DISPATCH_FN = "imma_launch_moe_dedup_rN"
TIKTOK_FN = "musa_sym_pp_bgen_mtp_tiktok"
GR_DISPATCH_FN = "imma_gr_fused_norm_down_and_up_gate_mean"

U32_MASK = 0xFFFFFFFF
U64_MASK = 0xFFFFFFFFFFFFFFFF


# =============================================================================
# Part 1: C++/HIP Structural Lexer, Preprocessor Filter & Scalar Evaluator
# =============================================================================


class Violation(NamedTuple):
    rule_id: str
    detail: str


class ExtractedFunc(NamedTuple):
    name: str
    params: str
    body: str
    full_text: str
    start: int
    end: int


def strip_comments_preserve_strings(src: str) -> str:
    """Strip // and /* */ comments while preserving string/char literals and newlines."""
    out: List[str] = []
    i = 0
    n = len(src)
    while i < n:
        c = src[i]
        if c == '"' or c == "'":
            quote = c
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
                if ch == quote:
                    break
            continue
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
        out.append(c)
        i += 1
    return "".join(out)


def find_matching(text: str, pos: int, open_ch: str, close_ch: str) -> int:
    """Find matching delimiter starting at `pos`, skipping string/char literals."""
    assert text[pos] == open_ch
    depth = 0
    i = pos
    n = len(text)
    while i < n:
        c = text[i]
        if c == '"' or c == "'":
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


def eval_musa_preprocessor(src: str, musa_build: int = 1) -> str:
    """Evaluate `#if defined(__MUSA_BUILD__)` / `#ifdef __MUSA_BUILD__` / `#ifndef` blocks."""
    out_lines: List[str] = []
    # Stack entries: (active_now, branch_taken_any, parent_active)
    stack: List[Tuple[bool, bool, bool]] = []

    def is_active() -> bool:
        return all(item[0] for item in stack)

    def eval_cond(expr: str) -> Optional[bool]:
        s = expr.strip()
        if re.fullmatch(r"defined\s*\(\s*__MUSA_BUILD__\s*\)|defined\s+__MUSA_BUILD__|__MUSA_BUILD__", s):
            return bool(musa_build)
        if re.fullmatch(r"!\s*defined\s*\(\s*__MUSA_BUILD__\s*\)|!\s*defined\s+__MUSA_BUILD__", s):
            return not bool(musa_build)
        return None

    for line in src.splitlines(keepends=True):
        stripped = line.lstrip()
        if stripped.startswith("#"):
            m_ifdef = re.match(r"#\s*ifdef\s+([A-Za-z_]\w*)", stripped)
            m_ifndef = re.match(r"#\s*ifndef\s+([A-Za-z_]\w*)", stripped)
            m_if = re.match(r"#\s*if\s+(.+)", stripped)
            m_elif = re.match(r"#\s*elif\s+(.+)", stripped)
            m_else = re.match(r"#\s*else\b", stripped)
            m_endif = re.match(r"#\s*endif\b", stripped)

            parent = is_active()
            if m_ifdef:
                sym = m_ifdef.group(1)
                if sym == "__MUSA_BUILD__":
                    cond = bool(musa_build)
                    stack.append((parent and cond, cond, parent))
                else:
                    stack.append((parent, True, parent))
                out_lines.append("\n")
                continue
            if m_ifndef:
                sym = m_ifndef.group(1)
                if sym == "__MUSA_BUILD__":
                    cond = not bool(musa_build)
                    stack.append((parent and cond, cond, parent))
                else:
                    stack.append((parent, True, parent))
                out_lines.append("\n")
                continue
            if m_if:
                ev = eval_cond(m_if.group(1))
                if ev is not None:
                    stack.append((parent and ev, ev, parent))
                else:
                    stack.append((parent, True, parent))
                out_lines.append("\n")
                continue
            if m_elif and stack:
                _, taken, p_act = stack.pop()
                ev = eval_cond(m_elif.group(1))
                if ev is None:
                    now = p_act and not taken
                    stack.append((now, True, p_act))
                else:
                    now = p_act and (not taken) and ev
                    stack.append((now, taken or ev, p_act))
                out_lines.append("\n")
                continue
            if m_else and stack:
                _, taken, p_act = stack.pop()
                stack.append((p_act and not taken, True, p_act))
                out_lines.append("\n")
                continue
            if m_endif and stack:
                stack.pop()
                out_lines.append("\n")
                continue
        out_lines.append(line if is_active() else "\n")
    return "".join(out_lines)


def extract_function(clean: str, fn_name: str) -> Optional[ExtractedFunc]:
    """Extract a C++/HIP function definition body by name."""
    pat = re.compile(rf"\b{re.escape(fn_name)}\s*\(")
    for m in pat.finditer(clean):
        lp = m.end() - 1
        rp = find_matching(clean, lp, "(", ")")
        if rp < 0:
            continue
        # Ensure this is a definition (followed by optional qualifiers then `{`)
        j = rp + 1
        n = len(clean)
        while j < n:
            while j < n and clean[j].isspace():
                j += 1
            if clean.startswith("noexcept", j):
                j += 8
                continue
            if clean.startswith("const", j) and (j + 5 == n or not clean[j + 5].isalnum()):
                j += 5
                continue
            break
        if j < n and clean[j] == "{":
            # Guard against function calls followed by `{` or macro artifacts: look back for return type
            prefix = clean[max(0, m.start() - 120) : m.start()]
            if re.search(r"(?:->|\.)\s*$", prefix):
                continue
            if re.search(r"\b(?:if|while|for|switch|return|else)\s*$", prefix):
                continue
            rb = find_matching(clean, j, "{", "}")
            if rb > j:
                return ExtractedFunc(
                    name=fn_name,
                    params=clean[lp + 1 : rp],
                    body=clean[j + 1 : rb],
                    full_text=clean[m.start() : rb + 1],
                    start=m.start(),
                    end=rb + 1,
                )
    return None


def split_top_level(text: str, sep: str = ",") -> List[str]:
    """Split text by `sep` at nesting depth 0 (parens, brackets, braces, angles ignored safely)."""
    parts: List[str] = []
    buf: List[str] = []
    dp = db = dc = 0
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if ch == '"' or ch == "'":
            q = ch
            buf.append(ch)
            i += 1
            while i < n:
                buf.append(text[i])
                if text[i] == "\\" and i + 1 < n:
                    buf.append(text[i + 1])
                    i += 2
                    continue
                if text[i] == q:
                    i += 1
                    break
                i += 1
            continue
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
        elif ch == sep and dp == 0 and db == 0 and dc == 0:
            parts.append("".join(buf).strip())
            buf = []
            i += 1
            continue
        buf.append(ch)
        i += 1
    tail = "".join(buf).strip()
    if tail:
        parts.append(tail)
    return parts


def _replace_ternary_cpp(expr: str) -> str:
    """Recursively rewrite top-level C++ `cond ? a : b` into Python `(a) if (cond) else (b)`."""
    s = expr.strip()
    # Strip enclosing redundant parens only if they wrap the entire expression
    while s.startswith("(") and s.endswith(")") and find_matching(s, 0, "(", ")") == len(s) - 1:
        s = s[1:-1].strip()

    # Find top-level `?`
    depth = 0
    q_idx = -1
    for i, ch in enumerate(s):
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth -= 1
        elif ch == "?" and depth == 0:
            q_idx = i
            break
    if q_idx < 0:
        # Recursively process parenthesized sub-expressions
        out: List[str] = []
        i = 0
        n = len(s)
        while i < n:
            if s[i] == "(":
                rp = find_matching(s, i, "(", ")")
                if rp > i:
                    inner = _replace_ternary_cpp(s[i + 1 : rp])
                    out.append("(" + inner + ")")
                    i = rp + 1
                    continue
            out.append(s[i])
            i += 1
        return "".join(out)

    # Find matching `:` for `q_idx` at depth 0, respecting nested `?:`
    depth = 0
    ternary_nest = 0
    c_idx = -1
    for i in range(q_idx + 1, len(s)):
        ch = s[i]
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth -= 1
        elif depth == 0:
            if ch == "?":
                ternary_nest += 1
            elif ch == ":":
                if ternary_nest == 0:
                    c_idx = i
                    break
                ternary_nest -= 1
    if c_idx < 0:
        raise ValueError(f"Unmatched `?` in C++ ternary: {expr!r}")

    cond = _replace_ternary_cpp(s[:q_idx])
    then_e = _replace_ternary_cpp(s[q_idx + 1 : c_idx])
    else_e = _replace_ternary_cpp(s[c_idx + 1 :])
    return f"(({then_e}) if ({cond}) else ({else_e}))"


def cpp_expr_to_py(expr: str) -> str:
    """Translate a restricted integer/boolean C++ expression into deterministic Python."""
    s = expr.strip()
    # Replace blockIdx.y with `blockIdx_y`
    s = re.sub(r"\bblockIdx\s*\.\s*y\b", "blockIdx_y", s)
    # Strip std:: prefix
    s = re.sub(r"\bstd\s*::\s*", "", s)
    # Strip integer literal suffixes (ULL, UL, LL, U, L)
    s = re.sub(r"\b(0[xX][0-9a-fA-F]+|\d+)[uUlL]+\b", r"\1", s)
    # Replace static_cast<T>(x) -> T_cast(x)
    s = re.sub(r"\bstatic_cast\s*<\s*([A-Za-z_]\w*)\s*>\s*\(", r"__cast_\1(", s)
    # Replace C-style function-like scalar casts: int(x), uint64_t(x), uint32_t(x), int32_t(x), size_t(x), bool(x)
    for ty in ("int", "int32_t", "uint32_t", "uint64_t", "int64_t", "size_t", "unsigned", "bool"):
        s = re.sub(rf"\b{ty}\s*\(", f"__cast_{ty}(", s)
    # Replace C++ boolean literals
    s = re.sub(r"\btrue\b", "True", s)
    s = re.sub(r"\bfalse\b", "False", s)
    # Translate ternary before logical ops so precedence stays intact
    s = _replace_ternary_cpp(s)
    # Replace C++ integer division `/` with `__cpp_div` via AST or safe operator (positive integers: `//`)
    s = s.replace("&&", " and ").replace("||", " or ")
    # Logical NOT `!x` (avoiding `!=`)
    s = re.sub(r"!(?!=)", " not ", s)
    # Replace `/` with `//` (integer division in C++ index math; our evaluator handles signed via helper if needed)
    s = re.sub(r"(?<!/)/(?!/)", "//", s)
    return s


def _safe_eval_cpp_expr(expr: str, env: Dict[str, Any]) -> Any:
    py_src = cpp_expr_to_py(expr)
    ns: Dict[str, Any] = {
        "__builtins__": {},
        "min": min,
        "max": max,
        "__cast_int": lambda x: int(x),
        "__cast_int32_t": lambda x: int(x),
        "__cast_uint32_t": lambda x: int(x) & U32_MASK,
        "__cast_uint64_t": lambda x: int(x) & U64_MASK,
        "__cast_int64_t": lambda x: int(x),
        "__cast_size_t": lambda x: int(x) & U64_MASK,
        "__cast_unsigned": lambda x: int(x) & U32_MASK,
        "__cast_bool": lambda x: bool(x),
    }
    ns.update(env)
    return eval(compile(py_src, "<cpp_expr>", "eval"), ns, ns)


def _consume_if_stmt(block: str, start: int) -> int:
    lp = block.find("(", start)
    rp = find_matching(block, lp, "(", ")")
    i = rp + 1
    n = len(block)
    while i < n and block[i].isspace():
        i += 1
    if i < n and block[i] == "{":
        end = find_matching(block, i, "{", "}") + 1
    else:
        semi = block.find(";", i)
        end = semi + 1 if semi >= 0 else n
    k = end
    while k < n and block[k].isspace():
        k += 1
    if block.startswith("else", k) and (k + 4 == n or not (block[k + 4].isalnum() or block[k + 4] == "_")):
        k += 4
        while k < n and block[k].isspace():
            k += 1
        if k < n and block[k] == "{":
            end = find_matching(block, k, "{", "}") + 1
        elif block.startswith("if", k) and (k + 2 == n or not (block[k + 2].isalnum() or block[k + 2] == "_")):
            end = _consume_if_stmt(block, k)
        else:
            semi = block.find(";", k)
            end = semi + 1 if semi >= 0 else n
    return end


def split_cpp_stmts(block: str) -> List[str]:
    """Split a small C++ block into top-level statements (preserving if/else blocks)."""
    stmts: List[str] = []
    i = 0
    n = len(block)
    while i < n:
        while i < n and block[i].isspace():
            i += 1
        if i >= n:
            break
        if block.startswith("if", i) and (i + 2 == n or not (block[i + 2].isalnum() or block[i + 2] == "_")):
            end = _consume_if_stmt(block, i)
            if end <= i:
                raise ValueError(f"Incomplete statement: {block[i:i + 80]!r}")
            stmts.append(block[i:end].strip())
            i = end
            continue
        if block.startswith("static_assert", i):
            semi = block.find(";", i)
            i = semi + 1 if semi >= 0 else n
            continue
        if block.startswith("__shared__", i):
            semi = block.find(";", i)
            # handle union/struct braces inside __shared__
            brace = block.find("{", i)
            if 0 <= brace < (semi if semi >= 0 else n):
                rb = find_matching(block, brace, "{", "}")
                semi = block.find(";", rb)
            i = semi + 1 if semi >= 0 else n
            continue
        semi = block.find(";", i)
        if semi < 0:
            break
        stmts.append(block[i : semi + 1].strip())
        i = semi + 1
    return stmts


def eval_cpp_scalar_stmts(block: str, init_env: Dict[str, Any]) -> Dict[str, Any]:
    """Execute simple scalar declarations, assignments, and if/else statements deterministically."""
    env = dict(init_env)

    def run(src_blk: str) -> None:
        for st in split_cpp_stmts(src_blk):
            s = st.strip()
            if not s or s == ";":
                continue
            if re.match(r"^if\s*(?:constexpr\s*)?\(", s):
                lp = s.find("(")
                rp = find_matching(s, lp, "(", ")")
                cond_expr = s[lp + 1 : rp]
                rest = s[rp + 1 :].strip()
                if rest.startswith("{"):
                    rb = find_matching(rest, 0, "{", "}")
                    then_b = rest[1:rb]
                    after = rest[rb + 1 :].strip()
                else:
                    semi = rest.find(";")
                    then_b = rest[: semi + 1]
                    after = rest[semi + 1 :].strip()
                else_b = ""
                if after.startswith("else"):
                    rem = after[4:].strip()
                    if rem.startswith("{"):
                        rb = find_matching(rem, 0, "{", "}")
                        else_b = rem[1:rb]
                    else:
                        else_b = rem
                try:
                    cond_val = bool(_safe_eval_cpp_expr(cond_expr, env))
                except Exception:
                    continue
                if cond_val:
                    run(then_b)
                elif else_b:
                    run(else_b)
                continue

            if s.endswith(";"):
                s = s[:-1].strip()
            if s.startswith("return") or s.startswith("(") or "<<" in s and "<<<" in s:
                continue
            # Typed declaration: `[const|constexpr] <type> <var> = <expr>`
            m_decl = re.match(
                r"^(?:(?:const|constexpr)\s+)*(?:unsigned\s+int|unsigned|int32_t|uint32_t|uint64_t|int64_t|size_t|int|bool)\s+([A-Za-z_]\w*)\s*=\s*(.+)$",
                s,
                flags=re.S,
            )
            if m_decl:
                vname, vexpr = m_decl.group(1), m_decl.group(2)
                try:
                    env[vname] = _safe_eval_cpp_expr(vexpr, env)
                except Exception:
                    pass
                continue
            # Untyped declaration with default: `<type> <var>`
            m_uninit = re.match(
                r"^(?:(?:const|constexpr)\s+)*(?:unsigned\s+int|unsigned|int32_t|uint32_t|uint64_t|int64_t|size_t|int|bool)\s+([A-Za-z_]\w*)$",
                s,
            )
            if m_uninit:
                env[m_uninit.group(1)] = 0
                continue
            # Compound assignment `var |= expr`
            m_or = re.match(r"^([A-Za-z_]\w*)\s*\|=\s*(.+)$", s, flags=re.S)
            if m_or:
                vname, vexpr = m_or.group(1), m_or.group(2)
                try:
                    env[vname] = int(env.get(vname, 0)) | int(_safe_eval_cpp_expr(vexpr, env))
                except Exception:
                    pass
                continue
            # Plain assignment `var = expr`
            m_asgn = re.match(r"^([A-Za-z_]\w*)\s*=\s*(.+)$", s, flags=re.S)
            if m_asgn:
                vname, vexpr = m_asgn.group(1), m_asgn.group(2)
                try:
                    env[vname] = _safe_eval_cpp_expr(vexpr, env)
                except Exception:
                    pass
                continue

    run(block)
    return env


# =============================================================================
# Part 2: Static Contract Auditors (R1..R4)
# =============================================================================


def _extract_shared_branch(body: str, is_sh_var: str = "is_sh") -> Optional[str]:
    """Extract `if (is_sh) { ... }` block body inside a dedup kernel."""
    m = re.search(rf"\bif\s*\(\s*{re.escape(is_sh_var)}\s*\)\s*\{{", body)
    if not m:
        return None
    lb = m.end() - 1
    rb = find_matching(body, lb, "{", "}")
    return body[lb + 1 : rb] if rb > lb else None


def _extract_entry_prologue(body: str) -> str:
    """Return kernel body prefix before the first `__shared__` declaration."""
    idx = body.find("__shared__")
    return body[:idx] if idx >= 0 else body[:600]


def _find_is_sh_var_name(prologue: str) -> str:
    m = re.search(r"\bbool\s+([A-Za-z_]\w*)\s*=\s*[^;]*HAS_SHARED", prologue)
    return m.group(1) if m else "is_sh"


def _find_routed_a_var_name(prologue: str) -> str:
    # Prefer `a` if declared; else any int derived from blockIdx.y/by besides `by`/`sh_slots`
    if re.search(r"\bint\s+a\s*=", prologue):
        return "a"
    for m in re.finditer(r"\bint\s+([A-Za-z_]\w*)\s*=", prologue):
        vn = m.group(1)
        if vn not in ("b32", "bx", "tid", "by", "blk_y", "sh_slots", "n_sh", "kSubR", "kSxWords", "kMaxSlots"):
            return vn
    return "a"


def audit_r1_r2_dedup_lpt(u4_src: str) -> List[Violation]:
    """Audit R1 (R=2 Shared-First LPT) & R2 (R=4/8 subr2 Shared-First 2-row split)."""
    viols: List[Violation] = []
    clean = strip_comments_preserve_strings(u4_src)
    musa = eval_musa_preprocessor(clean, musa_build=1)

    fn_gu = extract_function(musa, GU_DEDUP_KERN)
    fn_dn = extract_function(musa, DOWN_DEDUP_KERN)
    fn_s2_gu = extract_function(musa, GU_SUBR2_KERN)
    fn_s2_dn = extract_function(musa, DOWN_SUBR2_KERN)
    fn_s2_disp = extract_function(musa, SUBR2_DISPATCH_FN)
    fn_dedup_disp = extract_function(musa, DEDUP_DISPATCH_FN)

    # --- R1.1: dedup_gu_rN Shared-First LPT entry ---
    if fn_gu is None:
        viols.append(Violation("R1.1_GU_LPT_ENTRY", f"{GU_DEDUP_KERN} not found under __MUSA_BUILD__"))
    else:
        pro = _extract_entry_prologue(fn_gu.body)
        is_sh_v = _find_is_sh_var_name(pro)
        a_v = _find_routed_a_var_name(pro)
        bad_case: Optional[str] = None
        for has_sh in (0, 1):
            for rr in (8, 16, 32):
                y_max = (rr + 1) if has_sh else rr
                for by in (0, 1, rr - 1, rr):
                    if by >= y_max:
                        continue
                    env = eval_cpp_scalar_stmts(
                        pro,
                        {"R": 2, "HAS_SHARED": bool(has_sh), "rr": rr, "n": rr // 8, "blockIdx_y": by},
                    )
                    exp_sh = bool(has_sh and by == 0)
                    exp_a = rr if exp_sh else (by - 1 if has_sh else by)
                    got_sh = env.get(is_sh_v)
                    got_a = env.get(a_v)
                    if bool(got_sh) != exp_sh or got_a != exp_a:
                        bad_case = (
                            f"HAS_SHARED={has_sh},rr={rr},by={by}: got ({is_sh_v}={got_sh}, {a_v}={got_a}) "
                            f"!= expected ({exp_sh}, {exp_a})"
                        )
                        break
                if bad_case:
                    break
            if bad_case:
                break
        if bad_case:
            viols.append(Violation("R1.1_GU_LPT_ENTRY", f"{GU_DEDUP_KERN} LPT mapping failed: {bad_case}"))

        # --- R1.2: dedup_gu_rN R==2 epilogue local `ep_is_sh` == 0 & uppercase `+R` ---
        r2_matches = list(re.finditer(r"\bif\s+constexpr\s*\(\s*R\s*==\s*2\s*\)\s*\{", fn_gu.body))
        if not r2_matches:
            viols.append(Violation("R1.2_GU_R2_EPILOGUE_IS_SH", f"{GU_DEDUP_KERN} missing `if constexpr (R == 2)`"))
        else:
            # Note: `dedup_gu_rN` has an earlier `if constexpr (R == 2)` inside INLINE_TOP8;
            # locate the R==2 main/epilogue block containing `if (half == 0 && k4 == 0)`.
            r2_blk = ""
            m_ep = None
            for m_cand in r2_matches:
                c_lb = m_cand.end() - 1
                c_rb = find_matching(fn_gu.body, c_lb, "{", "}")
                cand_blk = fn_gu.body[c_lb + 1 : c_rb]
                cand_ep = re.search(r"\bif\s*\(\s*half\s*==\s*0\s*&&\s*k4\s*==\s*0\s*\)\s*\{", cand_blk)
                if cand_ep is not None:
                    r2_blk = cand_blk
                    m_ep = cand_ep
                    break
            if not m_ep:
                viols.append(Violation("R1.2_GU_R2_EPILOGUE_IS_SH", f"{GU_DEDUP_KERN} missing R==2 epilogue block"))
            else:
                ep_lb = m_ep.end() - 1
                ep_rb = find_matching(r2_blk, ep_lb, "{", "}")
                ep_blk = r2_blk[ep_lb + 1 : ep_rb]
                # Must not use stale `== rr` in epilogue
                if re.search(r"blockIdx\s*\.\s*y\s*\)?\s*==\s*rr\b|\bep_a\s*==\s*rr\b", ep_blk):
                    viols.append(
                        Violation(
                            "R1.2_GU_R2_EPILOGUE_IS_SH",
                            f"{GU_DEDUP_KERN} R==2 epilogue still compares blockIdx.y == rr (stale pre-LPT!)",
                        )
                    )
                # Semantically evaluate epilogue `ep_is_sh` (or local `is_sh`)
                m_ep_sh = re.search(r"\bbool\s+([A-Za-z_]\w*)\s*=\s*[^;]*HAS_SHARED[^;]*;", ep_blk)
                if not m_ep_sh:
                    viols.append(
                        Violation(
                            "R1.2_GU_R2_EPILOGUE_IS_SH",
                            f"{GU_DEDUP_KERN} R==2 epilogue missing local `ep_is_sh` recomputation",
                        )
                    )
                else:
                    ep_sh_var = m_ep_sh.group(1)
                    # Evaluate declarations up through `ep_is_sh`
                    prefix_ep = ep_blk[: m_ep_sh.end()]
                    ep_err = None
                    for has_sh in (0, 1):
                        for rr in (8, 16):
                            for by in (0, 1, rr):
                                env = eval_cpp_scalar_stmts(
                                    prefix_ep,
                                    {"HAS_SHARED": bool(has_sh), "rr": rr, "blockIdx_y": by},
                                )
                                exp_sh = bool(has_sh and by == 0)
                                if bool(env.get(ep_sh_var)) != exp_sh:
                                    ep_err = (
                                        f"HAS_SHARED={has_sh},rr={rr},by={by}: {ep_sh_var}={env.get(ep_sh_var)} != {exp_sh}"
                                    )
                                    break
                            if ep_err:
                                break
                        if ep_err:
                            break
                    if ep_err:
                        viols.append(
                            Violation("R1.2_GU_R2_EPILOGUE_IS_SH", f"{GU_DEDUP_KERN} R==2 epilogue {ep_err}")
                        )
                # Check uppercase `+R` (forbid `+r`)
                if re.search(r'asm\s+volatile\s*\([^;]*["\']\+r["\']', ep_blk):
                    viols.append(
                        Violation(
                            "R1.2_GU_R2_EPILOGUE_IS_SH",
                            f'{GU_DEDUP_KERN} R==2 epilogue uses lowercase "+r" (breaks mcc mp_21!)',
                        )
                    )
                if not re.search(r'asm\s+volatile\s*\([^;]*"\+R"', ep_blk):
                    viols.append(
                        Violation(
                            "R1.2_GU_R2_EPILOGUE_IS_SH",
                            f'{GU_DEDUP_KERN} R==2 epilogue missing mtgpu "+R" asm LICM barrier',
                        )
                    )

    # --- R1.3: dedup_down_rN Shared-First LPT entry ---
    if fn_dn is None:
        viols.append(Violation("R1.3_DOWN_LPT_ENTRY", f"{DOWN_DEDUP_KERN} not found under __MUSA_BUILD__"))
    else:
        pro = _extract_entry_prologue(fn_dn.body)
        is_sh_v = _find_is_sh_var_name(pro)
        a_v = _find_routed_a_var_name(pro)
        bad_case = None
        for has_sh in (0, 1):
            for rr in (8, 16, 32):
                y_max = (rr + 1) if has_sh else rr
                for by in (0, 1, rr - 1, rr):
                    if by >= y_max:
                        continue
                    env = eval_cpp_scalar_stmts(
                        pro,
                        {"R": 2, "HAS_SHARED": bool(has_sh), "rr": rr, "n": rr // 8, "blockIdx_y": by},
                    )
                    exp_sh = bool(has_sh and by == 0)
                    exp_a = rr if exp_sh else (by - 1 if has_sh else by)
                    if bool(env.get(is_sh_v)) != exp_sh or env.get(a_v) != exp_a:
                        bad_case = (
                            f"HAS_SHARED={has_sh},rr={rr},by={by}: got ({is_sh_v}={env.get(is_sh_v)}, "
                            f"{a_v}={env.get(a_v)}) != ({exp_sh}, {exp_a})"
                        )
                        break
                if bad_case:
                    break
            if bad_case:
                break
        if bad_case:
            viols.append(Violation("R1.3_DOWN_LPT_ENTRY", f"{DOWN_DEDUP_KERN} LPT mapping failed: {bad_case}"))
        if re.search(r"blockIdx\s*\.\s*y\s*\)?\s*==\s*rr\b", fn_dn.body):
            viols.append(
                Violation("R1.3_DOWN_LPT_ENTRY", f"{DOWN_DEDUP_KERN} contains stale `blockIdx.y == rr`")
            )

    # --- R1.4: imma_launch_moe_dedup_rN keeps contracted rr + 1 grid ---
    if fn_dedup_disp is None:
        viols.append(Violation("R1.4_DEDUP_LAUNCH_GRID", f"{DEDUP_DISPATCH_FN} not found"))
    else:
        if re.search(r"\brr\s*\+\s*n\b", fn_dedup_disp.body):
            viols.append(Violation("R1.4_DEDUP_LAUNCH_GRID", f"{DEDUP_DISPATCH_FN} uses unmerged `rr + n`"))
        if not (
            re.search(r"\by_gu\s*=\s*run_sh_gu\s*\?\s*\(?\s*rr\s*\+\s*1\s*\)?\s*:\s*rr\b", fn_dedup_disp.body)
            and re.search(r"\by_dn\s*=\s*append_sh\s*\?\s*\(?\s*rr\s*\+\s*1\s*\)?\s*:\s*rr\b", fn_dedup_disp.body)
        ):
            viols.append(
                Violation("R1.4_DEDUP_LAUNCH_GRID", f"{DEDUP_DISPATCH_FN} missing contracted `rr + 1` y_gu/y_dn")
            )

    # --- R2.1: imma_launch_moe_dedup_subr2_compute sh_slots = (n + 1) >> 1 grid ---
    if fn_s2_disp is None:
        viols.append(Violation("R2.1_SUBR2_LAUNCH_SH_SLOTS", f"{SUBR2_DISPATCH_FN} not found"))
    else:
        # Locate launch dim3 y-expressions for GU<R, true>, GU<R, false>, Down<R, true>, Down<R, false>
        launch_specs = [
            ("GU_SH_TRUE", GU_SUBR2_KERN, "true", True),
            ("GU_SH_FALSE", GU_SUBR2_KERN, "false", False),
            ("DN_SH_TRUE", DOWN_SUBR2_KERN, "true", True),
            ("DN_SH_FALSE", DOWN_SUBR2_KERN, "false", False),
        ]
        # Extract scalar variable prologue before first `if (run_sh_gu)` / kernel launch
        first_launch = fn_s2_disp.body.find("<<<")
        pre_launch = fn_s2_disp.body[:first_launch] if first_launch >= 0 else fn_s2_disp.body
        # Strip `if (run_sh_gu) {` wrapper lines so only declarations remain
        decl_lines = "\n".join(
            ln for ln in pre_launch.splitlines() if not re.match(r"^\s*if\s*\(", ln)
        )
        for tag, kname, sh_lit, sh_flag in launch_specs:
            layout_flag = "split_proj" if kname == GU_SUBR2_KERN else "serial_tile"
            m_k = re.search(
                rf"\b{re.escape(kname)}\s*<\s*R\s*,\s*{sh_lit}(?:\s*,\s*{layout_flag})?(?:\s*,\s*(?:true|false))?\s*>\s*<<<\s*dim3\s*\(([^)]+)\)",
                fn_s2_disp.body,
            )
            if not m_k:
                viols.append(
                    Violation("R2.1_SUBR2_LAUNCH_SH_SLOTS", f"{SUBR2_DISPATCH_FN} missing launch for {tag}")
                )
                continue
            dim_args = split_top_level(m_k.group(1), ",")
            if len(dim_args) < 2:
                viols.append(
                    Violation("R2.1_SUBR2_LAUNCH_SH_SLOTS", f"{SUBR2_DISPATCH_FN} {tag} dim3 missing y arg")
                )
                continue
            y_expr = dim_args[1]
            for n_val in (1, 2, 3, 4, 5, 6, 7, 8):
                rr_val = n_val * 8
                # Caller passes legacy y_gu = rr + 1 when run_sh_gu else rr
                env = eval_cpp_scalar_stmts(
                    decl_lines,
                    {
                        "n": n_val,
                        "rr": rr_val,
                        "run_sh_gu": sh_flag,
                        "append_sh": sh_flag,
                        "y_gu": (rr_val + 1) if sh_flag else rr_val,
                        "y_dn": (rr_val + 1) if sh_flag else rr_val,
                    },
                )
                try:
                    got_y = int(_safe_eval_cpp_expr(y_expr, env))
                except Exception as exc:
                    viols.append(
                        Violation(
                            "R2.1_SUBR2_LAUNCH_SH_SLOTS",
                            f"{SUBR2_DISPATCH_FN} {tag} failed to eval y_expr `{y_expr}`: {exc}",
                        )
                    )
                    break
                exp_y = rr_val + ((n_val + 1) >> 1) if sh_flag else rr_val
                if got_y != exp_y:
                    viols.append(
                        Violation(
                            "R2.1_SUBR2_LAUNCH_SH_SLOTS",
                            f"{SUBR2_DISPATCH_FN} {tag} at n={n_val},rr={rr_val}: got y={got_y} != expected {exp_y} "
                            f"(y_expr=`{y_expr}`)",
                        )
                    )
                    break

    # --- Helper to verify subr2 kernel entry + if(is_sh) packing ---
    def _audit_subr2_entry_and_pack(
        fn: Optional[ExtractedFunc],
        rule_id: str,
        check_tok_pack: bool,
    ) -> None:
        if fn is None:
            viols.append(Violation(rule_id, f"kernel missing under __MUSA_BUILD__"))
            return
        pro = _extract_entry_prologue(fn.body)
        is_sh_v = _find_is_sh_var_name(pro)
        a_v = _find_routed_a_var_name(pro)
        sh_blk = _extract_shared_branch(fn.body, is_sh_v)
        if sh_blk is None:
            viols.append(Violation(rule_id, f"{fn.name} missing `if ({is_sh_v})` block"))
            return
        # Explicitly reject unsplit `0x0706050403020100` constant in shared block
        if re.search(r"0x0706050403020100", sh_blk, flags=re.I):
            viols.append(
                Violation(rule_id, f"{fn.name} `if ({is_sh_v})` still packs full 8-row constant 0x0706050403020100!")
            )

        err_msg: Optional[str] = None
        for has_sh in (0, 1):
            for n_val in (1, 2, 3, 4, 5, 6, 7, 8):
                rr_val = n_val * 8
                exp_slots = ((n_val + 1) >> 1) if has_sh else 0
                y_total = rr_val + exp_slots
                probe_bys = sorted({0, max(0, exp_slots - 1), exp_slots, min(y_total - 1, exp_slots + 1), y_total - 1})
                for by in probe_bys:
                    if by < 0 or by >= y_total:
                        continue
                    env = eval_cpp_scalar_stmts(
                        pro,
                        {"R": 8 if n_val > 4 else 4, "HAS_SHARED": bool(has_sh), "n": n_val, "rr": rr_val, "blockIdx_y": by},
                    )
                    exp_sh = bool(has_sh and by < exp_slots)
                    exp_a = rr_val if exp_sh else (by - exp_slots)
                    if bool(env.get(is_sh_v)) != exp_sh or env.get(a_v) != exp_a:
                        err_msg = (
                            f"entry HAS_SHARED={has_sh},n={n_val},by={by}: got ({is_sh_v}={env.get(is_sh_v)}, "
                            f"{a_v}={env.get(a_v)}) != ({exp_sh}, {exp_a})"
                        )
                        break
                    if exp_sh:
                        env_sh = eval_cpp_scalar_stmts(
                            sh_blk,
                            {**env, "cnt": 0, "dst_pack": 0, "tok_pack": 0},
                        )
                        r0 = by * 2
                        exp_cnt = min(2, n_val - r0)
                        got_cnt = env_sh.get("cnt")
                        got_dp = int(env_sh.get("dst_pack", -1))
                        if got_cnt != exp_cnt:
                            err_msg = f"shared n={n_val},by={by}: cnt={got_cnt} != {exp_cnt} (odd-n OOB risk!)"
                            break
                        if (got_dp & 0xFF) != r0:
                            err_msg = f"shared n={n_val},by={by}: dst_pack byte0={got_dp & 0xFF} != {r0}"
                            break
                        if exp_cnt >= 2 and ((got_dp >> 8) & 0xFF) != (r0 + 1):
                            err_msg = f"shared n={n_val},by={by}: dst_pack byte1={(got_dp >> 8) & 0xFF} != {r0 + 1}"
                            break
                        if check_tok_pack:
                            got_tp = int(env_sh.get("tok_pack", -1))
                            if (got_tp & 0xFF) != r0 or (exp_cnt >= 2 and ((got_tp >> 8) & 0xFF) != (r0 + 1)):
                                err_msg = f"shared n={n_val},by={by}: tok_pack={hex(got_tp)} mismatch for r0={r0},cnt={exp_cnt}"
                                break
                if err_msg:
                    break
            if err_msg:
                break
        if err_msg:
            viols.append(Violation(rule_id, f"{fn.name}: {err_msg}"))

    # --- R2.2 & R2.4: subr2 GU & Down entry + 2-row Shared pack ---
    _audit_subr2_entry_and_pack(fn_s2_gu, "R2.2_SUBR2_GU_ENTRY_AND_PACK", check_tok_pack=True)
    _audit_subr2_entry_and_pack(fn_s2_dn, "R2.4_SUBR2_DOWN_ENTRY_AND_PACK", check_tok_pack=False)

    # --- Helper to verify subr2 epilogue `ep_is_sh < ((n+1)>>1)` + uppercase `+R` LICM asm ---
    def _audit_subr2_epilogue(fn: Optional[ExtractedFunc], rule_id: str, ep_cond_pat: str) -> None:
        if fn is None:
            viols.append(Violation(rule_id, "subr2 kernel missing"))
            return
        m_ep = re.search(ep_cond_pat, fn.body)
        if not m_ep:
            viols.append(Violation(rule_id, f"{fn.name} missing epilogue block"))
            return
        ep_lb = m_ep.end() - 1
        ep_rb = find_matching(fn.body, ep_lb, "{", "}")
        ep_blk = fn.body[ep_lb + 1 : ep_rb]

        # Must have uppercase `+R` asm volatile BEFORE `d_slots_layer[...]` and NO lowercase `+r`
        if re.search(r'asm\s+volatile\s*\([^;]*["\']\+r["\']', ep_blk):
            viols.append(
                Violation(rule_id, f'{fn.name} epilogue uses lowercase "+r" (breaks mcc mp_21!)')
            )
        m_asm = re.search(r'asm\s+volatile\s*\([^;]*"\+R"[^;]*\);', ep_blk)
        m_slots = re.search(r"\bd_slots_layer\s*\[", ep_blk)
        if not m_asm:
            viols.append(Violation(rule_id, f'{fn.name} epilogue missing mtgpu "+R" asm LICM barrier'))
        elif m_slots and m_asm.start() > m_slots.start():
            viols.append(Violation(rule_id, f"{fn.name} epilogue asm barrier appears AFTER d_slots_layer[...]"))

        # Must NOT compare `ep_a == rr` or `blockIdx.y == rr`
        if re.search(r"\bep_a\s*==\s*rr\b|blockIdx\s*\.\s*y\s*\)?\s*==\s*rr\b", ep_blk):
            viols.append(Violation(rule_id, f"{fn.name} epilogue still uses stale `== rr` instead of `< ((n+1)>>1)`"))

        m_ep_sh = re.search(r"\bbool\s+([A-Za-z_]\w*)\s*=\s*[^;]*HAS_SHARED[^;]*;", ep_blk)
        if not m_ep_sh:
            viols.append(Violation(rule_id, f"{fn.name} epilogue missing `ep_is_sh` recomputation"))
            return
        ep_sh_v = m_ep_sh.group(1)
        # Evaluate the recomputation in its own scope, including the legacy branch of a split layout.
        scope_start = ep_blk.rfind("{", 0, m_ep_sh.start()) + 1
        prefix_ep = ep_blk[scope_start : m_ep_sh.end()]
        # Strip asm volatile line before scalar evaluation
        prefix_no_asm = re.sub(r"asm\s+volatile\s*\([^;]*\)\s*;", "", prefix_ep)
        for has_sh in (0, 1):
            for n_val in (1, 3, 4, 5, 7, 8):
                rr_val = n_val * 8
                exp_slots = ((n_val + 1) >> 1) if has_sh else 0
                for by in sorted({0, max(0, exp_slots - 1), exp_slots, rr_val}):
                    env = eval_cpp_scalar_stmts(
                        prefix_no_asm,
                        {"HAS_SHARED": bool(has_sh), "n": n_val, "rr": rr_val, "blockIdx_y": by},
                    )
                    exp_sh = bool(has_sh and by < exp_slots)
                    if bool(env.get(ep_sh_v)) != exp_sh:
                        viols.append(
                            Violation(
                                rule_id,
                                f"{fn.name} epilogue {ep_sh_v} mismatch at HAS_SHARED={has_sh},n={n_val},by={by}: "
                                f"got {env.get(ep_sh_v)} != {exp_sh}",
                            )
                        )
                        return

    # --- R2.3: subr2 GU epilogue ---
    _audit_subr2_epilogue(fn_s2_gu, "R2.3_SUBR2_GU_EPILOGUE_AND_ASM", r"\bif\s*\(\s*half\s*==\s*0\s*&&\s*k4\s*==\s*0\s*\)\s*\{")

    # --- R2.5: subr2 Down quant `q_is_sh` + epilogue ---
    if fn_s2_dn is not None:
        m_off = re.search(r"\bfor\s*\(\s*int\s+off\s*=\s*0\b[^)]*\)\s*\{", fn_s2_dn.body)
        if not m_off:
            viols.append(Violation("R2.5_SUBR2_DOWN_QUANT_AND_EPILOGUE", f"{DOWN_SUBR2_KERN} missing `for (int off)` loop"))
        else:
            off_lb = m_off.end() - 1
            off_rb = find_matching(fn_s2_dn.body, off_lb, "{", "}")
            off_blk = fn_s2_dn.body[off_lb + 1 : off_rb]
            # Find quant section before K-loop `for (int kt`
            kt_idx = off_blk.find("for (int kt")
            q_sec = off_blk[:kt_idx] if kt_idx >= 0 else off_blk[:800]
            if re.search(r"blockIdx\s*\.\s*y\s*\)?\s*==\s*rr\b", q_sec):
                viols.append(
                    Violation(
                        "R2.5_SUBR2_DOWN_QUANT_AND_EPILOGUE",
                        f"{DOWN_SUBR2_KERN} quant block still uses stale `blockIdx.y == rr`!",
                    )
                )
            m_qsh = re.search(r"\bbool\s+([A-Za-z_]\w*)\s*=\s*[^;]*HAS_SHARED[^;]*;", q_sec)
            if not m_qsh:
                viols.append(
                    Violation(
                        "R2.5_SUBR2_DOWN_QUANT_AND_EPILOGUE",
                        f"{DOWN_SUBR2_KERN} quant block missing `q_is_sh` recomputation",
                    )
                )
            else:
                qsh_v = m_qsh.group(1)
                q_pre = q_sec[: m_qsh.end()]
                # Extract only statements from innermost `{` containing `m_qsh`
                inner_lb = q_pre.rfind("{")
                q_stmts = q_pre[inner_lb + 1 :] if inner_lb >= 0 else q_pre
                q_err = None
                for has_sh in (0, 1):
                    for n_val in (1, 3, 4, 7, 8):
                        rr_val = n_val * 8
                        exp_slots = ((n_val + 1) >> 1) if has_sh else 0
                        for by in sorted({0, max(0, exp_slots - 1), exp_slots, rr_val}):
                            env = eval_cpp_scalar_stmts(
                                q_stmts,
                                {"HAS_SHARED": bool(has_sh), "n": n_val, "rr": rr_val, "blockIdx_y": by},
                            )
                            exp_sh = bool(has_sh and by < exp_slots)
                            if bool(env.get(qsh_v)) != exp_sh:
                                q_err = f"HAS_SHARED={has_sh},n={n_val},by={by}: {qsh_v}={env.get(qsh_v)} != {exp_sh}"
                                break
                        if q_err:
                            break
                    if q_err:
                        break
                if q_err:
                    viols.append(
                        Violation("R2.5_SUBR2_DOWN_QUANT_AND_EPILOGUE", f"{DOWN_SUBR2_KERN} quant {q_err}")
                    )
    _audit_subr2_epilogue(fn_s2_dn, "R2.5_SUBR2_DOWN_QUANT_AND_EPILOGUE", r"\bif\s*\(\s*k4\s*==\s*0\s*\)\s*\{")

    # --- R2.6: Hardware safety invariants across all 4 dedup kernels ---
    for fn in (fn_gu, fn_dn, fn_s2_gu, fn_s2_dn):
        if fn is None:
            continue
        if re.search(r"\b__shfl_down_sync\b", fn.body):
            viols.append(Violation("R2.6_SUBR2_HW_SAFETY", f"{fn.name} uses forbidden `__shfl_down_sync`"))
        if re.search(r"\batomicAdd\b", fn.body):
            viols.append(Violation("R2.6_SUBR2_HW_SAFETY", f"{fn.name} uses forbidden `atomicAdd`"))
        if re.search(r'asm\s+volatile\s*\([^;]*["\']\+r["\']', fn.body):
            viols.append(Violation("R2.6_SUBR2_HW_SAFETY", f'{fn.name} uses lowercase "+r" asm constraint'))

    return viols


def _enclosing_if_conditions(block: str, target_pos: int) -> List[str]:
    """Return list of `if (...)` condition expressions whose `{ ... }` encloses `target_pos`."""
    conds: List[str] = []
    for m in re.finditer(r"\bif\s*\(", block):
        if m.start() >= target_pos:
            break
        lp = m.end() - 1
        rp = find_matching(block, lp, "(", ")")
        if rp < 0 or rp >= target_pos:
            continue
        j = rp + 1
        while j < len(block) and block[j].isspace():
            j += 1
        if j < len(block) and block[j] == "{":
            rb = find_matching(block, j, "{", "}")
            if j < target_pos < rb:
                conds.append(block[lp + 1 : rp].strip())
        else:
            semi = block.find(";", j)
            if j <= target_pos <= semi:
                conds.append(block[lp + 1 : rp].strip())
    return conds


def audit_r3_evdr_deferred_state_restore(seams_src: str) -> List[Violation]:
    """Audit R3 (Wave M10-R3a B=2 miss-beat deferred 13-layer GDN state_ D2D restore)."""
    viols: List[Violation] = []
    clean = strip_comments_preserve_strings(seams_src)
    musa = eval_musa_preprocessor(clean, musa_build=1)

    fn_tt = extract_function(musa, TIKTOK_FN)
    if fn_tt is None:
        return [Violation("R3.1_KEEP_GPU1_DEFER_STRUCT_AND_SCOPE", f"{TIKTOK_FN} not found under __MUSA_BUILD__")]
    body = fn_tt.body

    # --- R3.1: `keep_gpu1` deferred parameter + scope (ONLY state_ D2D deferred) ---
    m_kg1 = re.search(r"\bauto\s+keep_gpu1\s*=\s*\[\s*&\s*\]\s*\(([^)]*)\)\s*\{", body)
    if not m_kg1:
        viols.append(Violation("R3.1_KEEP_GPU1_DEFER_STRUCT_AND_SCOPE", "Missing `keep_gpu1` lambda in tiktok"))
    else:
        kg1_params = split_top_level(m_kg1.group(1), ",")
        kg1_lb = m_kg1.end() - 1
        kg1_rb = find_matching(body, kg1_lb, "{", "}")
        kg1_body = body[kg1_lb + 1 : kg1_rb]

        if len(kg1_params) < 3 or "=" not in kg1_params[2] or "nullptr" not in kg1_params[2]:
            viols.append(
                Violation(
                    "R3.1_KEEP_GPU1_DEFER_STRUCT_AND_SCOPE",
                    f"`keep_gpu1` must take 3rd optional deferred-restore pointer defaulting to nullptr, got ({m_kg1.group(1)})",
                )
            )
        else:
            # Extract 3rd param variable name
            p3_lhs = kg1_params[2].split("=")[0].strip()
            m_p3 = re.search(r"([A-Za-z_]\w*)\s*$", p3_lhs)
            defer_param = m_p3.group(1) if m_p3 else "deferred"

            # Verify `cudaMemcpyAsync(e1->state_, ...)` still runs immediately when defer_param is null
            m_cpy = re.search(
                r"cudaMemcpyAsync\s*\(\s*e1\s*->\s*state_\s*,[^;]+cudaMemcpyDeviceToDevice\s*,\s*st1\s*\)",
                kg1_body,
            )
            if not m_cpy:
                viols.append(
                    Violation(
                        "R3.1_KEEP_GPU1_DEFER_STRUCT_AND_SCOPE",
                        "`keep_gpu1` missing immediate `cudaMemcpyAsync(e1->state_, ..., cudaMemcpyDeviceToDevice, st1)` fallback when deferred == nullptr",
                    )
                )

            # Verify defer_param stores dst/src/bytes (pointing to e1->state_, snap_src, rec_n_)
            if not re.search(rf"\b{re.escape(defer_param)}\s*->", kg1_body) and not re.search(
                rf"\*\s*{re.escape(defer_param)}\s*=", kg1_body
            ):
                viols.append(
                    Violation(
                        "R3.1_KEEP_GPU1_DEFER_STRUCT_AND_SCOPE",
                        f"`keep_gpu1` never writes deferred state restore fields through `{defer_param}`",
                    )
                )

            # Critical safety invariant: NONE of on_keep_truncate / draft_rows / on_keep / on_after_keep / pos_ += kept
            # may be guarded by `if (!deferred)` or skipped when `deferred != nullptr`!
            must_stay_immediate = [
                ("on_keep_truncate", r"e1\s*->\s*on_keep_truncate\s*\("),
                ("draft_rows", r"e1\s*->\s*draft_rows\s*\("),
                ("on_keep", r"e1\s*->\s*on_keep\s*\("),
                ("on_after_keep", r"e1\s*->\s*on_after_keep\s*\("),
                ("pos_update", r"e1\s*->\s*pos_\s*\+="),
            ]
            for label, pat in must_stay_immediate:
                mm = re.search(pat, kg1_body)
                if not mm:
                    viols.append(
                        Violation(
                            "R3.1_KEEP_GPU1_DEFER_STRUCT_AND_SCOPE",
                            f"`keep_gpu1` missing required immediate `{label}`",
                        )
                    )
                    continue
                ancestors = _enclosing_if_conditions(kg1_body, mm.start())
                for cond in ancestors:
                    if re.search(rf"\b{re.escape(defer_param)}\b", cond):
                        viols.append(
                            Violation(
                                "R3.1_KEEP_GPU1_DEFER_STRUCT_AND_SCOPE",
                                f"`keep_gpu1` erroneously gates `{label}` behind `{cond}` (MUST stay immediate!)",
                            )
                        )

    # --- Locate main-loop `if (N == 2)` -> `if (!want_wlen3_cur)` -> `else` (`want_wlen3_cur`) ---
    # Note: `tiktok` may have earlier setup `if (N == 2)` blocks (e.g., split-draft config);
    # pick the beat-loop `if (N == 2)` containing `want_wlen3_cur` (fallback to the last `if (N == 2)`).
    n2_matches = list(re.finditer(r"\bif\s*\(\s*N\s*==\s*2\s*\)\s*\{", body))
    if not n2_matches:
        viols.append(Violation("R3.2_EVDR_STRICT_ORDERING", "Missing `if (N == 2)` block in tiktok"))
        return viols
    m_n2 = n2_matches[-1]
    n2_lb = m_n2.end() - 1
    n2_rb = find_matching(body, n2_lb, "{", "}")
    n2_blk = body[n2_lb + 1 : n2_rb]
    for m_cand in n2_matches:
        c_lb = m_cand.end() - 1
        c_rb = find_matching(body, c_lb, "{", "}")
        cand_blk = body[c_lb + 1 : c_rb]
        if re.search(r"\bwant_wlen3_cur\b", cand_blk):
            m_n2 = m_cand
            n2_lb, n2_rb, n2_blk = c_lb, c_rb, cand_blk
            break

    m_nw3 = re.search(r"\bif\s*\(\s*!\s*want_wlen3_cur\s*\)\s*\{", n2_blk)
    if not m_nw3:
        viols.append(Violation("R3.2_EVDR_STRICT_ORDERING", "Missing `if (!want_wlen3_cur)` block in N==2"))
        return viols
    nw3_lb = m_nw3.end() - 1
    nw3_rb = find_matching(n2_blk, nw3_lb, "{", "}")
    nw3_blk = n2_blk[nw3_lb + 1 : nw3_rb]

    # --- R3.2 & R3.3: strict ordering inside `!want_wlen3_cur` + unconditional restore on early exit ---
    m_kg1_call = re.search(r"\bkeep_gpu1\s*\(\s*cur\s*,\s*kept_cur\s*,\s*&\s*([A-Za-z_]\w*)\s*\)", nw3_blk)
    if not m_kg1_call:
        viols.append(
            Violation(
                "R3.2_EVDR_STRICT_ORDERING",
                "`!want_wlen3_cur` miss branch does not call `keep_gpu1(cur, kept_cur, &defer_var)`",
            )
        )
    else:
        defer_var = m_kg1_call.group(1)
        m_draft = re.search(r"\blaunch_draft_slot\s*\(", nw3_blk)
        m_stage1 = re.search(r"\bsym_pp_window_stage1\s*\(", nw3_blk)
        # Find all deferred `cudaMemcpyAsync` calls using `defer_var` (distinguish opt-in `overlap_st1` on `st1_copy` from default `st1`)
        all_cpys = list(re.finditer(
            rf"cudaMemcpyAsync\s*\([^;]*\b{re.escape(defer_var)}\b[^;]*\)",
            nw3_blk,
            flags=re.S,
        ))
        if not m_draft:
            viols.append(Violation("R3.2_EVDR_STRICT_ORDERING", "Missing `launch_draft_slot` in `!want_wlen3_cur`"))
        if not m_stage1:
            viols.append(Violation("R3.2_EVDR_STRICT_ORDERING", "Missing `sym_pp_window_stage1` in `!want_wlen3_cur`"))
        overlap_cpys = []
        default_cpys = []
        for mc in all_cpys:
            cpy_txt = mc.group(0)
            cpy_lp = cpy_txt.find("(")
            cpy_rp = find_matching(cpy_txt, cpy_lp, "(", ")")
            cpy_args = split_top_level(cpy_txt[cpy_lp + 1 : cpy_rp], ",")
            anc = _enclosing_if_conditions(nw3_blk, mc.start())
            if len(cpy_args) == 5 and cpy_args[4].strip() == "st1_copy" and any("overlap_st1" in c for c in anc):
                overlap_cpys.append((mc, cpy_args, anc))
            else:
                default_cpys.append((mc, cpy_args, anc))

        # Verify opt-in overlap_st1 path joins onto st1 strictly after launch_draft_slot and before sym_pp_window_stage1
        for mc, cpy_args, _ in overlap_cpys:
            if cpy_args[3].strip() != "cudaMemcpyDeviceToDevice":
                viols.append(
                    Violation(
                        "R3.2_EVDR_STRICT_ORDERING",
                        f"Overlap cudaMemcpyAsync direction must be cudaMemcpyDeviceToDevice, got `{cpy_args[3]}`",
                    )
                )
            m_join = re.search(r"\bcudaStreamWaitEvent\s*\(\s*st1\s*,", nw3_blk)
            if not m_join or (m_draft and m_join.start() <= m_draft.start()) or (m_stage1 and m_join.start() >= m_stage1.start()):
                viols.append(
                    Violation(
                        "R3.2_EVDR_STRICT_ORDERING",
                        "Opt-in `st1_copy` restore must join onto `st1` via `cudaStreamWaitEvent` strictly between `launch_draft_slot` and `sym_pp_window_stage1`",
                    )
                )

        if not default_cpys:
            viols.append(
                Violation(
                    "R3.2_EVDR_STRICT_ORDERING",
                    f"Missing deferred `cudaMemcpyAsync` consuming `{defer_var}` in `!want_wlen3_cur`",
                )
            )
        else:
            m_def_cpy, cpy_args, ancestors = default_cpys[0]
            if len(cpy_args) != 5:
                viols.append(
                    Violation("R3.2_EVDR_STRICT_ORDERING", f"Deferred cudaMemcpyAsync expected 5 args, got {len(cpy_args)}")
                )
            else:
                if cpy_args[3].strip() != "cudaMemcpyDeviceToDevice":
                    viols.append(
                        Violation(
                            "R3.2_EVDR_STRICT_ORDERING",
                            f"Deferred cudaMemcpyAsync direction must be cudaMemcpyDeviceToDevice, got `{cpy_args[3]}`",
                        )
                    )
                if cpy_args[4].strip() != "st1":
                    viols.append(
                        Violation(
                            "R3.2_EVDR_STRICT_ORDERING",
                            f"Deferred cudaMemcpyAsync MUST run on `st1` (not `{cpy_args[4]}`!)",
                        )
                    )

            # Strict linear ordering: keep_gpu1 < launch_draft_slot < deferred cudaMemcpyAsync < sym_pp_window_stage1
            pos_kg1 = m_kg1_call.start()
            pos_cpy = m_def_cpy.start()
            if m_draft and not (pos_kg1 < m_draft.start() < pos_cpy):
                viols.append(
                    Violation(
                        "R3.2_EVDR_STRICT_ORDERING",
                        "Ordering violation: deferred cudaMemcpyAsync MUST execute STRICTLY AFTER `launch_draft_slot(..., ev_dr)`!",
                    )
                )
            if m_stage1 and not (pos_cpy < m_stage1.start()):
                viols.append(
                    Violation(
                        "R3.2_EVDR_STRICT_ORDERING",
                        "Ordering violation: deferred cudaMemcpyAsync MUST execute STRICTLY BEFORE `sym_pp_window_stage1(nxt)`!",
                    )
                )

            # R3.3: Unconditional restore on early exit — FORBID enclosing `want_next_cur` or `has_dr` guards!
            for cond in ancestors:
                if re.search(r"\bwant_next_cur\b|\bhas_dr\b", cond):
                    viols.append(
                        Violation(
                            "R3.3_UNCONDITIONAL_RESTORE_ON_EARLY_EXIT",
                            f"Deferred state_ restore is gated by `{cond}` — early exit (`want_next_cur==false`) will leak corrupt GDN state_!",
                        )
                    )
            # Also require a validity guard checking `defer_var` so hit beats (kept == wlen) don't launch 0-byte/null memcpy
            has_self_guard = any(re.search(rf"\b{re.escape(defer_var)}\b", c) for c in ancestors)
            if not has_self_guard:
                viols.append(
                    Violation(
                        "R3.3_UNCONDITIONAL_RESTORE_ON_EARLY_EXIT",
                        f"Deferred cudaMemcpyAsync lacks guard checking `{defer_var}` validity (hit beats have null dst/src!)",
                    )
                )

    # --- R3.4: `want_wlen3_cur` else branch and other callers must not leave unconsumed deferred restores ---
    after_nw3 = n2_blk[nw3_rb + 1 :].lstrip()
    if after_nw3.startswith("else"):
        el_lb = after_nw3.find("{")
        if el_lb >= 0:
            el_rb = find_matching(after_nw3, el_lb, "{", "}")
            w3_blk = after_nw3[el_lb + 1 : el_rb]
            for m_c in re.finditer(r"\bkeep_gpu1\s*\(([^)]*)\)", w3_blk):
                args = split_top_level(m_c.group(1), ",")
                if len(args) >= 3 and "nullptr" not in args[2]:
                    viols.append(
                        Violation(
                            "R3.4_WLEN3_AND_OTHER_CALLERS_SAFE",
                            f"`want_wlen3_cur` branch passes deferred arg `{args[2]}` to keep_gpu1",
                        )
                    )
    # Non-N==2 callers (initial keep_gpu1(0, k0) AND post-N==2 `N >= 3` ring branch) must not pass deferred arg
    outside_n2 = body[: m_n2.start()] + "\n" + body[n2_rb + 1 :]
    for m_c in re.finditer(r"\bkeep_gpu1\s*\(([^)]*)\)", outside_n2):
        args = split_top_level(m_c.group(1), ",")
        if len(args) >= 3 and "nullptr" not in args[2]:
            viols.append(
                Violation(
                    "R3.4_WLEN3_AND_OTHER_CALLERS_SAFE",
                    f"Non-N==2 caller passes deferred arg `{args[2]}` to keep_gpu1",
                )
            )

    return viols


def audit_r4_q1_clean_revert(repack_src: str) -> List[Violation]:
    """Audit R4 (Wave M10-Q1 completely reverted from `imma_repack.hip`)."""
    viols: List[Violation] = []
    clean = strip_comments_preserve_strings(repack_src)

    # R4.1: No HERD_MUSA_GR_PACK_INJ env var or pack_*_inj flags
    for tok in ("HERD_MUSA_GR_PACK_INJ", "pack_inj_on", "pack_tail_inj"):
        if re.search(rf"\b{re.escape(tok)}\b", clean):
            viols.append(Violation("R4.1_NO_PACK_INJ_ENV", f"imma_repack.hip still contains Q1 token `{tok}`"))

    # R4.2: No tail_inj helper functions or tail_inj parameters/variables
    for tok in ("imma_gr_tail_inj_accum_r1", "imma_gr_tail_inj_accum_r2", "tail_inj"):
        if re.search(rf"\b{re.escape(tok)}\b", clean):
            viols.append(
                Violation(
                    "R4.2_NO_TAIL_INJ_HELPERS_OR_PARAM",
                    f"imma_repack.hip still contains Q1 helper/param `{tok}` (bloats gr_norm_down_r2 > 64 VGPR!)",
                )
            )

    # R4.3: Host dispatcher restored to `(n_act + 15) / 16` without `gx_256` contraction
    fn_gr = extract_function(clean, GR_DISPATCH_FN)
    if fn_gr is None:
        viols.append(Violation("R4.3_GR_DISPATCH_RESTORED", f"{GR_DISPATCH_FN} not found in imma_repack.hip"))
    else:
        if re.search(r"\bgx_256\b", fn_gr.body):
            viols.append(
                Violation("R4.3_GR_DISPATCH_RESTORED", f"{GR_DISPATCH_FN} still contains Q1 `gx_256` contraction")
            )
        if not re.search(r"\(\s*n_act\s*\+\s*15\s*\)\s*/\s*16", fn_gr.body):
            viols.append(
                Violation("R4.3_GR_DISPATCH_RESTORED", f"{GR_DISPATCH_FN} missing restored `(n_act + 15) / 16` grid")
            )

    return viols


def audit_all_waves(u4_src: str, seams_src: str, repack_src: str) -> List[Violation]:
    return (
        audit_r1_r2_dedup_lpt(u4_src)
        + audit_r3_evdr_deferred_state_restore(seams_src)
        + audit_r4_q1_clean_revert(repack_src)
    )


# =============================================================================
# Part 3: IEEE-754 0-ULP Behavioral Oracles & Concurrent Timeline Simulator
# =============================================================================


def f32(x: float) -> float:
    return struct.unpack("<f", struct.pack("<f", float(x)))[0]


def f32_bits(x: float) -> int:
    return struct.unpack("<I", struct.pack("<f", float(x)))[0]


def _sim_dedup_lists(a: int, d_ids: Sequence[int], n: int) -> Tuple[int, int, List[int], List[int]]:
    """Exact dedup list builder shared by legacy, LPT, and subr2 routed slots."""
    tok = a >> 3
    slot = a & 7
    eid = d_ids[a]
    if eid < 0:
        return -1, 0, [], []
    first_in_tok = True
    for s in range(slot):
        if d_ids[tok * 8 + s] == eid:
            first_in_tok = False
    if first_in_tok:
        for idx in range(tok * 8):
            if d_ids[idx] == eid:
                return -1, 0, [], []
        dsts = [a]
        toks = [tok]
        for tn in range(tok + 1, n):
            for s in range(8):
                if d_ids[tn * 8 + s] == eid:
                    dsts.append(tn * 8 + s)
                    toks.append(tn)
                    break
        return eid, len(dsts), dsts, toks
    return eid, 1, [a], [tok]


def sim_moe_gu_down_oracle(
    *,
    R: int,
    n: int,
    has_shared: bool,
    d_ids: Sequence[int],
    mode: str,  # "legacy" | "lpt_r2" | "lpt_subr2" | bug modes
    seed: int = 1337,
) -> Dict[str, Any]:
    """0-ULP bit-exact simulator for MoE GU + Down across legacy, R1 LPT, and R2 subr2 2-row Shared split."""
    rng = random.Random(seed)
    rr = n * 8
    assert len(d_ids) == rr
    n_experts = 16
    # Deterministic per-(expert, tok) synthetic float32 payloads
    routed_gu_val = {(e, t): f32(rng.uniform(-2.0, 2.0)) for e in range(n_experts) for t in range(n)}
    shared_gu_val = [f32(rng.uniform(-3.0, 3.0)) for _ in range(n)]
    routed_dn_mul = [f32(rng.uniform(0.5, 1.5)) for _ in range(n_experts)]
    shared_dn_mul = f32(1.375)

    h_buf: List[Optional[float]] = [None] * rr
    sh_h_buf: List[Optional[float]] = [None] * n
    d_buf: List[Optional[float]] = [None] * rr
    sh_out: List[Optional[float]] = [None] * n

    h_writes = [0] * rr
    sh_h_writes = [0] * n
    d_writes = [0] * rr
    sh_d_writes = [0] * n
    oob_events: List[str] = []
    max_shared_cnt = 0

    def _grid_y() -> Tuple[int, int]:
        if mode in ("legacy", "lpt_r2", "bug_r2_epilogue_stale_rr", "bug_r2_no_by_minus_1"):
            return (rr + 1 if has_shared else rr), (1 if has_shared else 0)
        if mode == "bug_subr2_grid_rr_plus_1":
            return (rr + 1 if has_shared else rr), (((n + 1) >> 1) if has_shared else 0)
        sh_slots = ((n + 1) >> 1) if has_shared else 0
        return rr + sh_slots, sh_slots

    y_cnt, sh_slots = _grid_y()

    # ---- Phase 1: GU ----
    for by in range(y_cnt):
        if mode == "legacy":
            is_sh = has_shared and (by == rr)
            a = by
        elif mode in ("lpt_r2", "bug_r2_epilogue_stale_rr"):
            a = (rr if by == 0 else by - 1) if has_shared else by
            is_sh = has_shared and (a == rr)
        elif mode == "bug_r2_no_by_minus_1":
            is_sh = has_shared and (by == 0)
            a = rr if is_sh else by
        else:  # lpt_subr2 & subr2 bug modes
            is_sh = has_shared and (by < sh_slots)
            a = rr if is_sh else (by - sh_slots)

        if is_sh:
            if mode in ("legacy", "lpt_r2", "bug_r2_epilogue_stale_rr", "bug_r2_no_by_minus_1"):
                cnt = n
                dsts = list(range(n))
                toks = list(range(n))
            else:
                r0 = by * 2
                cnt = 2 if mode == "bug_subr2_odd_n_no_min2" else min(2, n - r0)
                dsts = [r0 + k for k in range(cnt)]
                toks = [r0 + k for k in range(cnt)]
            eid = 0
            max_shared_cnt = max(max_shared_cnt, cnt)
        else:
            if a < 0 or a >= rr:
                oob_events.append(f"GU_RO_OOB_A(by={by},a={a})")
                continue
            eid, cnt, dsts, toks = _sim_dedup_lists(a, d_ids, n)
            if eid < 0:
                continue

        # Epilogue `ep_is_sh` evaluation
        if mode == "bug_r2_epilogue_stale_rr":
            ep_is_sh = has_shared and (by == rr)
        else:
            ep_is_sh = is_sh

        for dst_idx, tk in zip(dsts, toks):
            val = shared_gu_val[tk] if (ep_is_sh and 0 <= tk < n) else (
                routed_gu_val[(eid, tk)] if (0 <= eid < n_experts and 0 <= tk < n) else f32(-999.0)
            )
            if ep_is_sh:
                if dst_idx < 0 or dst_idx >= n:
                    oob_events.append(f"GU_SH_OOB_WRITE(by={by},dst={dst_idx},n={n})")
                else:
                    sh_h_buf[dst_idx] = val
                    sh_h_writes[dst_idx] += 1
            else:
                if dst_idx < 0 or dst_idx >= rr:
                    oob_events.append(f"GU_RO_OOB_WRITE(by={by},dst={dst_idx},rr={rr})")
                else:
                    h_buf[dst_idx] = val
                    h_writes[dst_idx] += 1

    # ---- Phase 2: Down ----
    for by in range(y_cnt):
        if mode == "legacy":
            is_sh = has_shared and (by == rr)
            a = by
        elif mode in ("lpt_r2", "bug_r2_epilogue_stale_rr"):
            a = (rr if by == 0 else by - 1) if has_shared else by
            is_sh = has_shared and (a == rr)
        elif mode == "bug_r2_no_by_minus_1":
            is_sh = has_shared and (by == 0)
            a = rr if is_sh else by
        else:
            is_sh = has_shared and (by < sh_slots)
            a = rr if is_sh else (by - sh_slots)

        if is_sh:
            if mode in ("legacy", "lpt_r2", "bug_r2_epilogue_stale_rr", "bug_r2_no_by_minus_1"):
                cnt = n
                dsts = list(range(n))
            else:
                r0 = by * 2
                cnt = 2 if mode == "bug_subr2_odd_n_no_min2" else min(2, n - r0)
                dsts = [r0 + k for k in range(cnt)]
            eid = 0
        else:
            if a < 0 or a >= rr:
                oob_events.append(f"DN_RO_OOB_A(by={by},a={a})")
                continue
            eid, cnt, dsts, _ = _sim_dedup_lists(a, d_ids, n)
            if eid < 0:
                continue

        q_is_sh = (has_shared and by == rr) if mode == "bug_subr2_down_quant_stale_rr" else is_sh
        ep_is_sh = is_sh

        for dst_idx in dsts:
            if q_is_sh:
                h_in = sh_h_buf[dst_idx] if (0 <= dst_idx < n and sh_h_buf[dst_idx] is not None) else f32(0.0)
            else:
                h_in = h_buf[dst_idx] if (0 <= dst_idx < rr and h_buf[dst_idx] is not None) else f32(0.0)
            out_v = f32(h_in * (shared_dn_mul if ep_is_sh else routed_dn_mul[eid]))
            if ep_is_sh:
                if dst_idx < 0 or dst_idx >= n:
                    oob_events.append(f"DN_SH_OOB_WRITE(by={by},dst={dst_idx},n={n})")
                else:
                    sh_out[dst_idx] = out_v
                    sh_d_writes[dst_idx] += 1
            else:
                if dst_idx < 0 or dst_idx >= rr:
                    oob_events.append(f"DN_RO_OOB_WRITE(by={by},dst={dst_idx},rr={rr})")
                else:
                    d_buf[dst_idx] = out_v
                    d_writes[dst_idx] += 1

    return {
        "y_cnt": y_cnt,
        "sh_slots": sh_slots,
        "max_shared_cnt": max_shared_cnt,
        "h_buf": h_buf,
        "sh_h_buf": sh_h_buf,
        "d_buf": d_buf,
        "sh_out": sh_out,
        "h_writes": h_writes,
        "sh_h_writes": sh_h_writes,
        "d_writes": d_writes,
        "sh_d_writes": sh_d_writes,
        "oob_events": oob_events,
    }


@dataclass(frozen=True)
class EvDrSimResult:
    t_ev_dr_us: float
    t_gpu0_stage0_start_us: float
    state_corrupt_after_beat: bool
    draft_saw_truncated_kv: bool
    stream_race_on_state: bool
    d2d_launched: bool


def sim_b2_evdr_timeline(
    *,
    kept_cur: int,
    wlen: int,
    want_next_cur: bool,
    drw2_ok: bool,
    mode: str = "r3a_good",
    # "baseline" | "r3a_good" | "bug_gate_want_next" | "bug_defer_truncate" | "bug_before_evdr" | "bug_wrong_st0"
) -> EvDrSimResult:
    """Discrete-event timeline simulator for B=2 Tik-Tok GPU1/GPU0 miss-beat state_ restore."""
    t_d2d = 100.0   # 30 MB 13-layer GDN state_ D2D restore on MTT S80 (~100 us)
    t_meta = 15.0   # on_keep_truncate + draft_rows + bookkeeping
    t_draft = 580.0 # blk.40 single-step draft + 8B H2D/D2H pick

    st1_t = 0.0
    st0_t = 0.0
    t_ev_dr = 0.0
    state_dirty = kept_cur < wlen  # miss beat leaves speculative step-2 state in e1->state_
    kv_truncated = not (kept_cur < wlen)
    draft_saw_truncated_kv = True
    stream_race = False
    d2d_launched = False

    if drw2_ok:
        st1_t += t_draft
        t_ev_dr = st1_t
        return EvDrSimResult(
            t_ev_dr_us=t_ev_dr,
            t_gpu0_stage0_start_us=t_ev_dr,
            state_corrupt_after_beat=False,
            draft_saw_truncated_kv=True,
            stream_race_on_state=False,
            d2d_launched=False,
        )

    need_d2d = kept_cur < wlen
    defer_pending = False

    # Step 1: keep_gpu1
    if mode == "baseline":
        if need_d2d:
            st1_t += t_d2d
            state_dirty = False
            d2d_launched = True
            kv_truncated = True
        st1_t += t_meta
    elif mode == "bug_defer_truncate":
        if need_d2d:
            defer_pending = True
        st1_t += t_meta
    else:
        if need_d2d:
            defer_pending = True
            kv_truncated = True
        st1_t += t_meta

    # Optional buggy placement: D2D BEFORE ev_dr
    if mode == "bug_before_evdr" and defer_pending:
        st1_t += t_d2d
        state_dirty = False
        d2d_launched = True
        defer_pending = False

    # Step 2: launch_draft_slot (records ev_dr on st1)
    if want_next_cur:
        draft_saw_truncated_kv = kv_truncated
        st1_t += t_draft
        t_ev_dr = st1_t

    # Step 3: Deferred D2D restore
    if defer_pending:
        if mode == "bug_gate_want_next":
            if want_next_cur:
                st1_t += t_d2d
                state_dirty = False
                d2d_launched = True
        elif mode == "bug_wrong_st0":
            # Launched on st0 concurrently with st1 -> cross-stream race!
            st0_t += t_d2d
            stream_race = True
            state_dirty = False
            d2d_launched = True
        else:
            # Unconditional on st1 right after ev_dr and strictly before stage1(nxt)
            st1_t += t_d2d
            state_dirty = False
            d2d_launched = True
            if mode == "bug_defer_truncate":
                kv_truncated = True

    return EvDrSimResult(
        t_ev_dr_us=t_ev_dr,
        t_gpu0_stage0_start_us=t_ev_dr if want_next_cur else 0.0,
        state_corrupt_after_beat=state_dirty,
        draft_saw_truncated_kv=draft_saw_truncated_kv,
        stream_race_on_state=stream_race,
        d2d_launched=d2d_launched,
    )


# =============================================================================
# Part 4: Heterogeneous Golden C++ Fixtures (Style A & Style B) + 28 Mutants
# =============================================================================


GOLDEN_U4_STYLE_A = r"""
#if defined(__MUSA_BUILD__)
template <int R, bool HAS_SHARED, bool INLINE_TOP8>
__global__ void __launch_bounds__(256, R == 2 ? 4 : 3)
imma_u4_moe_decode_gu_sk2_dedup_rN_256_kernel(const void* const* __restrict__ d_slots_layer, int n, int rr) {
    static_assert(R == 2 || R == 4 || R == 8);
    constexpr int kSubR = (R == 2) ? 2 : 4;
    constexpr int kSxWords = 512;
    constexpr int kMaxSlots = R * 8;
    const int b32 = int(blockIdx.x);
    const int by = int(blockIdx.y);
    const int a = HAS_SHARED ? ((by == 0) ? rr : (by - 1)) : by;
    const int tid = int(threadIdx.x);
    const bool is_sh = HAS_SHARED && (a == rr);

    __shared__ int32_t s_ti[kMaxSlots];
    if constexpr (R == 2) {
        if (half == 0 && k4 == 0) {
            const int col = lt >> 2;
            const int row = b32 * 32 + col;
            const bool ep_is_sh = HAS_SHARED && (int(blockIdx.y) == 0);
            const bool ep_has1 = (s_ti[2] >= 2);
            int ep_eid = s_ti[0];
            asm volatile("" : "+R"(ep_eid) :: "memory");
            const uint8_t* ep_base = ep_is_sh ? nullptr : static_cast<const uint8_t*>(d_slots_layer[ep_eid]);
            (void)ep_base; (void)ep_has1; (void)row;
        }
    }
}

template <int R, bool HAS_SHARED>
__global__ void __launch_bounds__(256, R == 2 ? 4 : 3)
imma_u4_moe_decode_down_fw256_dedup_rN_inline_q512_kernel(const void* const* __restrict__ d_slots_layer, int n, int rr) {
    static_assert(R == 2 || R == 4 || R == 8);
    constexpr int kSubR = (R == 2) ? 2 : 4;
    constexpr int kMaxSlots = R * 8;
    const int bx = int(blockIdx.x);
    const int by = int(blockIdx.y);
    const int a = HAS_SHARED ? ((by == 0) ? rr : (by - 1)) : by;
    const int tid = int(threadIdx.x);
    const bool is_sh = HAS_SHARED && (a == rr);
    __shared__ int32_t s_ti[kMaxSlots];
    (void)bx; (void)tid; (void)is_sh; (void)s_ti; (void)d_slots_layer; (void)n;
}

template <int R, bool HAS_SHARED>
__global__ void __launch_bounds__(256, 4)
imma_u4_moe_decode_gu_sk2_dedup_subr2_rN_256_kernel(const void* const* __restrict__ d_slots_layer, int n, int rr) {
    static_assert(R == 4 || R == 8);
    constexpr int kSubR = 2;
    constexpr int kMaxSlots = R * 8;
    const int b32 = int(blockIdx.x);
    const int by = int(blockIdx.y);
    const int sh_slots = HAS_SHARED ? ((n + 1) >> 1) : 0;
    const bool is_sh = HAS_SHARED && (by < sh_slots);
    const int a = is_sh ? rr : (by - sh_slots);
    const int tid = int(threadIdx.x);

    __shared__ int32_t s_ti[kMaxSlots];
    int cnt = 0;
    uint64_t dst_pack = 0ULL;
    uint64_t tok_pack = 0ULL;
    int eid = 0;
    if (is_sh) {
        const int r0 = by * 2;
        cnt = min(2, n - r0);
        dst_pack = uint64_t(r0) | (uint64_t(r0 + 1) << 8);
        tok_pack = dst_pack;
    } else {
        eid = s_ti[a];
    }
    if (half == 0 && k4 == 0) {
        int ep_eid = s_ti[0];
        int ep_a = int(blockIdx.y);
        asm volatile("" : "+R"(ep_eid), "+R"(ep_a) :: "memory");
        const bool ep_is_sh = HAS_SHARED && (ep_a < ((n + 1) >> 1));
        const uint8_t* ep_base = ep_is_sh ? nullptr : static_cast<const uint8_t*>(d_slots_layer[ep_eid]);
        (void)ep_base; (void)b32; (void)tid;
    }
}

template <int R, bool HAS_SHARED>
__global__ void __launch_bounds__(256, 4)
imma_u4_moe_decode_down_fw256_dedup_subr2_rN_inline_q512_kernel(const void* const* __restrict__ d_slots_layer, int n, int rr) {
    static_assert(R == 4 || R == 8);
    constexpr int kSubR = 2;
    constexpr int kMaxSlots = R * 8;
    const int bx = int(blockIdx.x);
    const int by = int(blockIdx.y);
    const int sh_slots = HAS_SHARED ? ((n + 1) >> 1) : 0;
    const bool is_sh = HAS_SHARED && (by < sh_slots);
    const int a = is_sh ? rr : (by - sh_slots);
    const int tid = int(threadIdx.x);

    __shared__ int32_t s_ti[kMaxSlots];
    int cnt = 0;
    uint64_t dst_pack = 0ULL;
    int eid = 0;
    if (is_sh) {
        const int r0 = by * 2;
        cnt = min(2, n - r0);
        dst_pack = uint64_t(r0) | (uint64_t(r0 + 1) << 8);
    } else {
        eid = s_ti[a];
    }
    for (int off = 0; off < cnt; off += kSubR) {
        {
            const bool q_is_sh = HAS_SHARED && (int(blockIdx.y) < ((n + 1) >> 1));
            const float* h_base = q_is_sh ? sh_h_buf : h_buf;
            (void)h_base;
        }
        for (int kt = 0; kt < 4; ++kt) {}
        if (k4 == 0) {
            int ep_eid = s_ti[0];
            int ep_a = int(blockIdx.y);
            asm volatile("" : "+R"(ep_eid), "+R"(ep_a) :: "memory");
            const bool ep_is_sh = HAS_SHARED && (ep_a < ((n + 1) >> 1));
            const uint8_t* d_ptr = ep_is_sh ? sh_down_base : (static_cast<const uint8_t*>(d_slots_layer[ep_eid]) + down_off);
            (void)d_ptr; (void)bx; (void)tid;
        }
    }
}

template <int R>
static inline void imma_launch_moe_dedup_subr2_compute(
    const void* const* d_slots_layer, int n, int rr, int y_gu, int y_dn, bool run_sh_gu, bool append_sh, cudaStream_t st) {
    static_assert(R == 4 || R == 8);
    const int sh_slots = (n + 1) >> 1;
    const int y_gu_lpt = run_sh_gu ? (rr + sh_slots) : rr;
    const int y_dn_lpt = append_sh ? (rr + sh_slots) : rr;
    (void)y_gu; (void)y_dn;
    if (run_sh_gu) {
        imma_u4_moe_decode_gu_sk2_dedup_subr2_rN_256_kernel<R, true><<<dim3(16, y_gu_lpt), 256, 0, st>>>(d_slots_layer, n, rr);
    } else {
        imma_u4_moe_decode_gu_sk2_dedup_subr2_rN_256_kernel<R, false><<<dim3(16, y_gu_lpt), 256, 0, st>>>(d_slots_layer, n, rr);
    }
    if (append_sh) {
        imma_u4_moe_decode_down_fw256_dedup_subr2_rN_inline_q512_kernel<R, true><<<dim3(info.n_embd / 128, y_dn_lpt), 256, 0, st>>>(d_slots_layer, n, rr);
    } else {
        imma_u4_moe_decode_down_fw256_dedup_subr2_rN_inline_q512_kernel<R, false><<<dim3(info.n_embd / 128, y_dn_lpt), 256, 0, st>>>(d_slots_layer, n, rr);
    }
}

template <int R>
static inline void imma_launch_moe_dedup_rN(int n, int rr, bool run_sh_gu, bool append_sh, cudaStream_t st) {
    const int y_gu = run_sh_gu ? (rr + 1) : rr;
    const int y_dn = append_sh ? (rr + 1) : rr;
    if constexpr (R >= 4) {
        imma_launch_moe_dedup_subr2_compute<R>(nullptr, n, rr, y_gu, y_dn, run_sh_gu, append_sh, st);
        return;
    }
    (void)st;
}
#endif
"""

GOLDEN_SEAMS_STYLE_A = r"""
#if defined(__MUSA_BUILD__)
bool musa_sym_pp_bgen_mtp_tiktok(strata::poly::Engine& e0, void* session) {
    struct DeferredStateRestore {
        void* dst = nullptr;
        const void* src = nullptr;
        size_t bytes = 0;
    };
    auto keep_gpu1 = [&](int idx, int kept, DeferredStateRestore* deferred = nullptr) {
        cudaSetDevice(1);
        e1->hold(S[size_t(idx)].seq);
        if (kept < S[size_t(idx)].wlen) {
            if (e1->rec_n_ > 0 && S[size_t(idx)].snap1) {
                const float* snap_src = S[size_t(idx)].snap1 + size_t(kept - 1) * size_t(e1->rec_n_);
                if (deferred) {
                    deferred->dst = e1->state_;
                    deferred->src = snap_src;
                    deferred->bytes = size_t(e1->rec_n_) * sizeof(float);
                } else {
                    (void)cudaMemcpyAsync(e1->state_, snap_src, size_t(e1->rec_n_) * sizeof(float),
                                          cudaMemcpyDeviceToDevice, st1);
                }
            }
            e1->on_keep_truncate(e1->pos_ + kept, kept, S[size_t(idx)].wlen);
        }
        if (e1->draft_) {
            const int first = (e1->ahead_pos_ == e1->pos_ && S[size_t(idx)].toks[0] == e1->ahead_tok_) ? 1 : 0;
            e1->draft_rows(S[size_t(idx)].toks, first, kept);
        }
        e1->on_keep(e1->pos_, kept);
        e1->on_after_keep(e1->pos_ + kept);
        e1->pos_ += kept;
        e1->ahead_pos_ = -1;
        e1->stats_.tokens += kept;
        e1->win_ = 0;
    };

    keep_gpu1(0, k0);
    if (N == 2) {
        if (!want_wlen3_cur) {
            bool has_dr = false;
            DeferredStateRestore defer_st1{};
            if (!drw2_ok) {
                keep_gpu1(cur, kept_cur, &defer_st1);
                has_dr = want_next_cur
                             ? launch_draft_slot(cur, dr0_dst, mb_cur, ev_dr, 0, nullptr)
                             : false;
                if (defer_st1.bytes > 0) {
                    (void)cudaMemcpyAsync(defer_st1.dst, defer_st1.src, defer_st1.bytes,
                                          cudaMemcpyDeviceToDevice, st1);
                }
            }
            cudaSetDevice(1);
            e1->hold(S[size_t(nxt)].seq);
            st1_nxt_ok = sym_pp_window_stage1(e1, S[size_t(nxt)].toks, S[size_t(nxt)].wlen, true, mb_nxt, 0,
                                              S[size_t(nxt)].snap1, S[size_t(nxt)].snap_key);
        } else {
            keep_gpu1(cur, kept_cur);
        }
    }
    return true;
}
#endif
"""

GOLDEN_REPACK_STYLE_A = r"""
#if defined(__MUSA_BUILD__)
bool imma_gr_fused_norm_down_and_up_gate_mean(int hc_lr, bool fused_inj, int rows, cudaStream_t s) {
    const int n_act = fused_inj ? (hc_lr + 4) : hc_lr;
    if (rows == 2) {
        const dim3 pgrid(unsigned((n_act + 15) / 16), 4u, 1u);
        imma_gr_fused_norm_down_20x4x256_r2_kernel<false, true><<<pgrid, 256, 0, s>>>();
    } else {
        const dim3 pgrid(unsigned((n_act + 15) / 16), 4u, unsigned(rows));
        imma_gr_fused_norm_down_20x4x256_kernel<false, true><<<pgrid, 256, 0, s>>>();
    }
    return true;
}
#endif
"""

# Heterogeneous Style B: different identifier names (`blk_y`, `n_sh`, `row0`, `pending_restore`),
# explicit `if/else`, `(n + 1) / 2`, conditional high-byte packing, deferred memcpy placed outside
# `if (!drw2_ok)` right before `sym_pp_window_stage1`.
GOLDEN_U4_STYLE_B = r"""
#if defined(__MUSA_BUILD__)
template <int R, bool HAS_SHARED, bool INLINE_TOP8>
__global__ void __launch_bounds__(256, R == 2 ? 4 : 3)
imma_u4_moe_decode_gu_sk2_dedup_rN_256_kernel(const void* const* __restrict__ d_slots_layer, int n, int rr) {
    const int b32 = int(blockIdx.x);
    const int blk_y = int(blockIdx.y);
    int a = blk_y;
    if (HAS_SHARED) {
        if (blk_y == 0) a = rr;
        else a = blk_y - 1;
    }
    const bool is_sh = HAS_SHARED && (blk_y == 0);
    __shared__ int32_t s_ti[R * 8];
    if constexpr (R == 2) {
        if (half == 0 && k4 == 0) {
            const int ep_y = int(blockIdx.y);
            const bool ep_shared = HAS_SHARED && (ep_y == 0);
            int ep_eid = s_ti[0];
            asm volatile("" : "+R"(ep_eid) :: "memory");
            const uint8_t* ep_base = ep_shared ? nullptr : static_cast<const uint8_t*>(d_slots_layer[ep_eid]);
            (void)ep_base; (void)b32; (void)n;
        }
    }
}

template <int R, bool HAS_SHARED>
__global__ void __launch_bounds__(256, R == 2 ? 4 : 3)
imma_u4_moe_decode_down_fw256_dedup_rN_inline_q512_kernel(const void* const* __restrict__ d_slots_layer, int n, int rr) {
    const int blk_y = int(blockIdx.y);
    const bool is_sh = HAS_SHARED && (blk_y == 0);
    const int a = is_sh ? rr : (HAS_SHARED ? (blk_y - 1) : blk_y);
    __shared__ int32_t s_ti[R * 8];
    (void)a; (void)s_ti; (void)d_slots_layer; (void)n;
}

template <int R, bool HAS_SHARED>
__global__ void __launch_bounds__(256, 4)
imma_u4_moe_decode_gu_sk2_dedup_subr2_rN_256_kernel(const void* const* __restrict__ d_slots_layer, int n, int rr) {
    const int blk_y = int(blockIdx.y);
    const int n_sh = HAS_SHARED ? ((n + 1) / 2) : 0;
    const bool is_sh = HAS_SHARED && (blk_y < n_sh);
    const int a = is_sh ? rr : (blk_y - n_sh);
    __shared__ int32_t s_ti[R * 8];
    int cnt = 0;
    uint64_t dst_pack = 0ULL;
    uint64_t tok_pack = 0ULL;
    int eid = 0;
    if (is_sh) {
        const int row0 = blk_y << 1;
        cnt = (n - row0 >= 2) ? 2 : 1;
        dst_pack = uint64_t(row0);
        if (cnt >= 2) dst_pack |= uint64_t(row0 + 1) << 8;
        tok_pack = dst_pack;
    } else {
        eid = s_ti[a];
    }
    if (half == 0 && k4 == 0) {
        int ep_eid = s_ti[0];
        int ep_a = int(blockIdx.y);
        asm volatile("" : "+R"(ep_eid), "+R"(ep_a) :: "memory");
        const int ep_sh_slots = (n + 1) / 2;
        const bool ep_is_sh = HAS_SHARED && (ep_a < ep_sh_slots);
        const uint8_t* ep_base = ep_is_sh ? nullptr : static_cast<const uint8_t*>(d_slots_layer[ep_eid]);
        (void)ep_base;
    }
}

template <int R, bool HAS_SHARED>
__global__ void __launch_bounds__(256, 4)
imma_u4_moe_decode_down_fw256_dedup_subr2_rN_inline_q512_kernel(const void* const* __restrict__ d_slots_layer, int n, int rr) {
    const int blk_y = int(blockIdx.y);
    const int n_sh = HAS_SHARED ? ((n + 1) / 2) : 0;
    const bool is_sh = HAS_SHARED && (blk_y < n_sh);
    const int a = is_sh ? rr : (blk_y - n_sh);
    __shared__ int32_t s_ti[R * 8];
    int cnt = 0;
    uint64_t dst_pack = 0ULL;
    int eid = 0;
    if (is_sh) {
        const int row0 = blk_y << 1;
        cnt = min(2, n - row0);
        dst_pack = uint64_t(row0);
        if (cnt >= 2) dst_pack |= uint64_t(row0 + 1) << 8;
    } else {
        eid = s_ti[a];
    }
    for (int off = 0; off < cnt; off += 2) {
        {
            const int q_sh_slots = (n + 1) / 2;
            const bool q_is_sh = HAS_SHARED && (int(blockIdx.y) < q_sh_slots);
            (void)q_is_sh;
        }
        for (int kt = 0; kt < 4; ++kt) {}
        if (k4 == 0) {
            int ep_eid = s_ti[0];
            int ep_a = int(blockIdx.y);
            asm volatile("" : "+R"(ep_eid), "+R"(ep_a) :: "memory");
            const int ep_sh_slots = (n + 1) / 2;
            const bool ep_is_sh = HAS_SHARED && (ep_a < ep_sh_slots);
            const uint8_t* d_ptr = ep_is_sh ? sh_down_base : (static_cast<const uint8_t*>(d_slots_layer[ep_eid]) + down_off);
            (void)d_ptr;
        }
    }
}

template <int R>
static inline void imma_launch_moe_dedup_subr2_compute(
    const void* const* d_slots_layer, int n, int rr, int y_gu, int y_dn, bool run_sh_gu, bool append_sh, cudaStream_t st) {
    (void)y_gu; (void)y_dn;
    const int n_sh = (n + 1) / 2;
    if (run_sh_gu) {
        imma_u4_moe_decode_gu_sk2_dedup_subr2_rN_256_kernel<R, true><<<dim3(16, rr + n_sh), 256, 0, st>>>(d_slots_layer, n, rr);
    } else {
        imma_u4_moe_decode_gu_sk2_dedup_subr2_rN_256_kernel<R, false><<<dim3(16, rr), 256, 0, st>>>(d_slots_layer, n, rr);
    }
    if (append_sh) {
        imma_u4_moe_decode_down_fw256_dedup_subr2_rN_inline_q512_kernel<R, true><<<dim3(info.n_embd / 128, rr + n_sh), 256, 0, st>>>(d_slots_layer, n, rr);
    } else {
        imma_u4_moe_decode_down_fw256_dedup_subr2_rN_inline_q512_kernel<R, false><<<dim3(info.n_embd / 128, rr), 256, 0, st>>>(d_slots_layer, n, rr);
    }
}

template <int R>
static inline void imma_launch_moe_dedup_rN(int n, int rr, bool run_sh_gu, bool append_sh, cudaStream_t st) {
    const int y_gu = run_sh_gu ? (rr + 1) : rr;
    const int y_dn = append_sh ? (rr + 1) : rr;
    if constexpr (R >= 4) {
        imma_launch_moe_dedup_subr2_compute<R>(nullptr, n, rr, y_gu, y_dn, run_sh_gu, append_sh, st);
        return;
    }
    (void)st;
}
#endif
"""

GOLDEN_SEAMS_STYLE_B = r"""
#if defined(__MUSA_BUILD__)
bool musa_sym_pp_bgen_mtp_tiktok(strata::poly::Engine& e0, void* session) {
    struct PendingGdnRestore {
        void* dst = nullptr;
        const void* src = nullptr;
        size_t bytes = 0;
    };
    auto keep_gpu1 = [&](int idx, int kept, PendingGdnRestore* pending = nullptr) {
        cudaSetDevice(1);
        e1->hold(S[size_t(idx)].seq);
        if (kept < S[size_t(idx)].wlen) {
            if (e1->rec_n_ > 0 && S[size_t(idx)].snap1) {
                const float* snap_src = S[size_t(idx)].snap1 + size_t(kept - 1) * size_t(e1->rec_n_);
                if (pending != nullptr) {
                    *pending = PendingGdnRestore{e1->state_, snap_src, size_t(e1->rec_n_) * sizeof(float)};
                } else {
                    (void)cudaMemcpyAsync(e1->state_, snap_src, size_t(e1->rec_n_) * sizeof(float),
                                          cudaMemcpyDeviceToDevice, st1);
                }
            }
            e1->on_keep_truncate(e1->pos_ + kept, kept, S[size_t(idx)].wlen);
        }
        if (e1->draft_) {
            e1->draft_rows(S[size_t(idx)].toks, 0, kept);
        }
        e1->on_keep(e1->pos_, kept);
        e1->on_after_keep(e1->pos_ + kept);
        e1->pos_ += kept;
        e1->ahead_pos_ = -1;
        e1->win_ = 0;
    };

    keep_gpu1(0, k0);
    if (N == 2) {
        if (!want_wlen3_cur) {
            bool has_dr = false;
            PendingGdnRestore pending_restore{};
            if (!drw2_ok) {
                keep_gpu1(cur, kept_cur, &pending_restore);
                has_dr = want_next_cur ? launch_draft_slot(cur, dr0_dst, mb_cur, ev_dr, 0, nullptr) : false;
            }
            if (pending_restore.dst && pending_restore.src && pending_restore.bytes > 0) {
                (void)cudaMemcpyAsync(pending_restore.dst, pending_restore.src, pending_restore.bytes,
                                      cudaMemcpyDeviceToDevice, st1);
            }
            cudaSetDevice(1);
            e1->hold(S[size_t(nxt)].seq);
            st1_nxt_ok = sym_pp_window_stage1(e1, S[size_t(nxt)].toks, S[size_t(nxt)].wlen, true, mb_nxt, 0,
                                              S[size_t(nxt)].snap1, S[size_t(nxt)].snap_key);
        } else {
            keep_gpu1(cur, kept_cur);
        }
    }
    return true;
}
#endif
"""


def _replace_once(src: str, old: str, new: str) -> str:
    assert old in src, f"Mutant anchor not found: {old!r}"
    assert src.count(old) == 1, f"Mutant anchor not unique (count={src.count(old)}): {old!r}"
    return src.replace(old, new, 1)


def _replace_in_fn(src: str, fn_name: str, old: str, new: str) -> str:
    fn = extract_function(src, fn_name)
    assert fn is not None, f"Function {fn_name} not found for mutation"
    assert old in fn.full_text, f"Anchor {old!r} not found in {fn_name}"
    mutated_fn = fn.full_text.replace(old, new, 1)
    return src[: fn.start] + mutated_fn + src[fn.end :]


class MutantSpec(NamedTuple):
    mid: str
    target_file: str  # "u4" | "seams" | "repack"
    expected_rule: str
    desc: str
    transform: Callable[[str], str]


MUTANTS: Tuple[MutantSpec, ...] = (
    # --- R1 Mutants (M01..M06) ---
    MutantSpec(
        "M01_r1_gu_still_a_eq_by",
        "u4",
        "R1.1_GU_LPT_ENTRY",
        "dedup_gu_rN keeps legacy `a = by` (Shared stuck at tail y==rr)",
        lambda s: _replace_in_fn(
            s, GU_DEDUP_KERN, "const int a = HAS_SHARED ? ((by == 0) ? rr : (by - 1)) : by;", "const int a = by;"
        ),
    ),
    MutantSpec(
        "M02_r1_gu_missing_by_minus_1",
        "u4",
        "R1.1_GU_LPT_ENTRY",
        "dedup_gu_rN forgets `by - 1` shift for routed slots (drops slot 0, OOB rr)",
        lambda s: _replace_in_fn(
            s,
            GU_DEDUP_KERN,
            "const int a = HAS_SHARED ? ((by == 0) ? rr : (by - 1)) : by;",
            "const int a = HAS_SHARED ? ((by == 0) ? rr : by) : by;",
        ),
    ),
    MutantSpec(
        "M03_r1_gu_epilogue_stale_rr",
        "u4",
        "R1.2_GU_R2_EPILOGUE_IS_SH",
        "dedup_gu_rN R==2 epilogue forgets to update `== rr` -> `== 0` (catastrophic silent corruption!)",
        lambda s: _replace_in_fn(
            s,
            GU_DEDUP_KERN,
            "const bool ep_is_sh = HAS_SHARED && (int(blockIdx.y) == 0);",
            "const bool ep_is_sh = HAS_SHARED && (int(blockIdx.y) == rr);",
        ),
    ),
    MutantSpec(
        "M04_r1_gu_epilogue_lowercase_r",
        "u4",
        "R1.2_GU_R2_EPILOGUE_IS_SH",
        'dedup_gu_rN R==2 epilogue reverts "+R" back to "+r" (breaks mcc mp_21!)',
        lambda s: _replace_in_fn(
            s,
            GU_DEDUP_KERN,
            'asm volatile("" : "+R"(ep_eid) :: "memory");',
            'asm volatile("" : "+r"(ep_eid) :: "memory");',
        ),
    ),
    MutantSpec(
        "M05_r1_down_still_a_eq_by",
        "u4",
        "R1.3_DOWN_LPT_ENTRY",
        "dedup_down_rN keeps legacy `a = by` (Shared stuck at tail)",
        lambda s: _replace_in_fn(
            s, DOWN_DEDUP_KERN, "const int a = HAS_SHARED ? ((by == 0) ? rr : (by - 1)) : by;", "const int a = by;"
        ),
    ),
    MutantSpec(
        "M06_r1_dedup_grid_rr_plus_n",
        "u4",
        "R1.4_DEDUP_LAUNCH_GRID",
        "imma_launch_moe_dedup_rN regresses to unmerged `rr + n`",
        lambda s: _replace_in_fn(
            s, DEDUP_DISPATCH_FN, "const int y_gu = run_sh_gu ? (rr + 1) : rr;", "const int y_gu = run_sh_gu ? (rr + n) : rr;"
        ),
    ),
    # --- R2 Mutants (M07..M18) ---
    MutantSpec(
        "M07_r2_subr2_launch_legacy_y_gu",
        "u4",
        "R2.1_SUBR2_LAUNCH_SH_SLOTS",
        "subr2_compute passes legacy `y_gu` (rr+1) instead of `rr + sh_slots` (drops routed slots!)",
        lambda s: _replace_in_fn(
            s, SUBR2_DISPATCH_FN, "<<<dim3(16, y_gu_lpt), 256", "<<<dim3(16, y_gu), 256"
        ),
    ),
    MutantSpec(
        "M08_r2_subr2_launch_floor_div2",
        "u4",
        "R2.1_SUBR2_LAUNCH_SH_SLOTS",
        "subr2_compute uses `n >> 1` instead of `(n + 1) >> 1` (drops last Shared row on odd n!)",
        lambda s: _replace_in_fn(
            s, SUBR2_DISPATCH_FN, "const int sh_slots = (n + 1) >> 1;", "const int sh_slots = n >> 1;"
        ),
    ),
    MutantSpec(
        "M09_r2_subr2_launch_down_legacy_y_dn",
        "u4",
        "R2.1_SUBR2_LAUNCH_SH_SLOTS",
        "subr2_compute passes legacy `y_dn` (rr+1) to Down kernel",
        lambda s: _replace_in_fn(
            s, SUBR2_DISPATCH_FN, "<<<dim3(info.n_embd / 128, y_dn_lpt), 256", "<<<dim3(info.n_embd / 128, y_dn), 256"
        ),
    ),
    MutantSpec(
        "M10_r2_subr2_gu_no_min2_odd_n_oob",
        "u4",
        "R2.2_SUBR2_GU_ENTRY_AND_PACK",
        "subr2 GU omits `min(2, n - r0)` -> OOB write on odd `n in {1,3,5,7}`!",
        lambda s: _replace_in_fn(s, GU_SUBR2_KERN, "cnt = min(2, n - r0);", "cnt = 2;"),
    ),
    MutantSpec(
        "M11_r2_subr2_gu_unsplit_cnt_n",
        "u4",
        "R2.2_SUBR2_GU_ENTRY_AND_PACK",
        "subr2 GU leaves `cnt = n` + `0x0706050403020100ULL` (duplicate writes + 4x tail!)",
        lambda s: _replace_in_fn(
            s,
            GU_SUBR2_KERN,
            "        const int r0 = by * 2;\n        cnt = min(2, n - r0);\n        dst_pack = uint64_t(r0) | (uint64_t(r0 + 1) << 8);\n        tok_pack = dst_pack;",
            "        cnt = n;\n        dst_pack = 0x0706050403020100ULL;\n        tok_pack = 0x0706050403020100ULL;",
        ),
    ),
    MutantSpec(
        "M12_r2_subr2_gu_wrong_routed_a",
        "u4",
        "R2.2_SUBR2_GU_ENTRY_AND_PACK",
        "subr2 GU subtracts 1 instead of `sh_slots` for routed `a`",
        lambda s: _replace_in_fn(
            s, GU_SUBR2_KERN, "const int a = is_sh ? rr : (by - sh_slots);", "const int a = is_sh ? rr : (by - 1);"
        ),
    ),
    MutantSpec(
        "M13_r2_subr2_gu_epilogue_stale_rr",
        "u4",
        "R2.3_SUBR2_GU_EPILOGUE_AND_ASM",
        "subr2 GU epilogue still checks `ep_a == rr`",
        lambda s: _replace_in_fn(
            s,
            GU_SUBR2_KERN,
            "const bool ep_is_sh = HAS_SHARED && (ep_a < ((n + 1) >> 1));",
            "const bool ep_is_sh = HAS_SHARED && (ep_a == rr);",
        ),
    ),
    MutantSpec(
        "M14_r2_subr2_gu_epilogue_lowercase_r",
        "u4",
        "R2.3_SUBR2_GU_EPILOGUE_AND_ASM",
        'subr2 GU epilogue uses lowercase "+r" instead of "+R"',
        lambda s: _replace_in_fn(
            s,
            GU_SUBR2_KERN,
            'asm volatile("" : "+R"(ep_eid), "+R"(ep_a) :: "memory");',
            'asm volatile("" : "+r"(ep_eid), "+r"(ep_a) :: "memory");',
        ),
    ),
    MutantSpec(
        "M15_r2_subr2_down_no_min2_odd_n_oob",
        "u4",
        "R2.4_SUBR2_DOWN_ENTRY_AND_PACK",
        "subr2 Down omits `min(2, n - r0)` -> OOB write on odd `n`",
        lambda s: _replace_in_fn(s, DOWN_SUBR2_KERN, "cnt = min(2, n - r0);", "cnt = 2;"),
    ),
    MutantSpec(
        "M16_r2_subr2_down_quant_stale_rr",
        "u4",
        "R2.5_SUBR2_DOWN_QUANT_AND_EPILOGUE",
        "subr2 Down quant loop still checks `int(blockIdx.y) == rr`",
        lambda s: _replace_in_fn(
            s,
            DOWN_SUBR2_KERN,
            "const bool q_is_sh = HAS_SHARED && (int(blockIdx.y) < ((n + 1) >> 1));",
            "const bool q_is_sh = HAS_SHARED && (int(blockIdx.y) == rr);",
        ),
    ),
    MutantSpec(
        "M17_r2_subr2_down_epilogue_stale_rr",
        "u4",
        "R2.5_SUBR2_DOWN_QUANT_AND_EPILOGUE",
        "subr2 Down epilogue still checks `ep_a == rr`",
        lambda s: _replace_in_fn(
            s,
            DOWN_SUBR2_KERN,
            "const bool ep_is_sh = HAS_SHARED && (ep_a < ((n + 1) >> 1));",
            "const bool ep_is_sh = HAS_SHARED && (ep_a == rr);",
        ),
    ),
    MutantSpec(
        "M18_r2_subr2_down_epilogue_lowercase_r",
        "u4",
        "R2.5_SUBR2_DOWN_QUANT_AND_EPILOGUE",
        'subr2 Down epilogue uses lowercase "+r"',
        lambda s: _replace_in_fn(
            s,
            DOWN_SUBR2_KERN,
            'asm volatile("" : "+R"(ep_eid), "+R"(ep_a) :: "memory");',
            'asm volatile("" : "+r"(ep_eid), "+r"(ep_a) :: "memory");',
        ),
    ),
    MutantSpec(
        "M19_r2_hw_shfl_down_sync",
        "u4",
        "R2.6_SUBR2_HW_SAFETY",
        "subr2 Down introduces forbidden `__shfl_down_sync` (512B hidden SMEM cliff)",
        lambda s: _replace_in_fn(s, DOWN_SUBR2_KERN, "(void)bx;", "(void)__shfl_down_sync(0xffffffffu, bx, 1);"),
    ),
    # --- R3 Mutants (M20..M25) ---
    MutantSpec(
        "M20_r3_defer_on_keep_truncate",
        "seams",
        "R3.1_KEEP_GPU1_DEFER_STRUCT_AND_SCOPE",
        "keep_gpu1 wrongly defers `on_keep_truncate` behind `if (!deferred)` (corrupts draft KV!)",
        lambda s: _replace_once(
            s,
            "e1->on_keep_truncate(e1->pos_ + kept, kept, S[size_t(idx)].wlen);",
            "if (!deferred) { e1->on_keep_truncate(e1->pos_ + kept, kept, S[size_t(idx)].wlen); }",
        ),
    ),
    MutantSpec(
        "M21_r3_missing_immediate_fallback",
        "seams",
        "R3.1_KEEP_GPU1_DEFER_STRUCT_AND_SCOPE",
        "keep_gpu1 drops `else` immediate cudaMemcpyAsync when deferred == nullptr",
        lambda s: _replace_once(
            s,
            "                } else {\n"
            "                    (void)cudaMemcpyAsync(e1->state_, snap_src, size_t(e1->rec_n_) * sizeof(float),\n"
            "                                          cudaMemcpyDeviceToDevice, st1);\n"
            "                }",
            "                }",
        ),
    ),
    MutantSpec(
        "M22_r3_deferred_cpy_before_evdr",
        "seams",
        "R3.2_EVDR_STRICT_ORDERING",
        "Deferred cudaMemcpyAsync placed BEFORE `launch_draft_slot` (loses entire ev_dr savings!)",
        lambda s: _replace_once(
            s,
            "                keep_gpu1(cur, kept_cur, &defer_st1);\n"
            "                has_dr = want_next_cur\n"
            "                             ? launch_draft_slot(cur, dr0_dst, mb_cur, ev_dr, 0, nullptr)\n"
            "                             : false;\n"
            "                if (defer_st1.bytes > 0) {\n"
            "                    (void)cudaMemcpyAsync(defer_st1.dst, defer_st1.src, defer_st1.bytes,\n"
            "                                          cudaMemcpyDeviceToDevice, st1);\n"
            "                }",
            "                keep_gpu1(cur, kept_cur, &defer_st1);\n"
            "                if (defer_st1.bytes > 0) {\n"
            "                    (void)cudaMemcpyAsync(defer_st1.dst, defer_st1.src, defer_st1.bytes,\n"
            "                                          cudaMemcpyDeviceToDevice, st1);\n"
            "                }\n"
            "                has_dr = want_next_cur\n"
            "                             ? launch_draft_slot(cur, dr0_dst, mb_cur, ev_dr, 0, nullptr)\n"
            "                             : false;",
        ),
    ),
    MutantSpec(
        "M23_r3_deferred_cpy_wrong_stream_st0",
        "seams",
        "R3.2_EVDR_STRICT_ORDERING",
        "Deferred cudaMemcpyAsync mistakenly uses `st0` instead of `st1` (cross-stream race!)",
        lambda s: _replace_once(
            s,
            "                    (void)cudaMemcpyAsync(defer_st1.dst, defer_st1.src, defer_st1.bytes,\n"
            "                                          cudaMemcpyDeviceToDevice, st1);",
            "                    (void)cudaMemcpyAsync(defer_st1.dst, defer_st1.src, defer_st1.bytes,\n"
            "                                          cudaMemcpyDeviceToDevice, st0);",
        ),
    ),
    MutantSpec(
        "M24_r3_deferred_cpy_gated_by_want_next_cur",
        "seams",
        "R3.3_UNCONDITIONAL_RESTORE_ON_EARLY_EXIT",
        "Deferred cudaMemcpyAsync wrongly gated by `want_next_cur` (leaks dirty state_ on EOS exit!)",
        lambda s: _replace_once(
            s,
            "                if (defer_st1.bytes > 0) {",
            "                if (want_next_cur && defer_st1.bytes > 0) {",
        ),
    ),
    MutantSpec(
        "M25_r3_wlen3_passes_unconsumed_defer",
        "seams",
        "R3.4_WLEN3_AND_OTHER_CALLERS_SAFE",
        "want_wlen3_cur branch passes deferred ptr to keep_gpu1 without consuming it",
        lambda s: _replace_once(
            s,
            "        } else {\n            keep_gpu1(cur, kept_cur);\n        }",
            "        } else {\n            DeferredStateRestore stray{};\n            keep_gpu1(cur, kept_cur, &stray);\n        }",
        ),
    ),
    # --- R4 Mutants (M26..M28) ---
    MutantSpec(
        "M26_r4_pack_inj_env_remnant",
        "repack",
        "R4.1_NO_PACK_INJ_ENV",
        "imma_repack.hip leaves `HERD_MUSA_GR_PACK_INJ` env toggle",
        lambda s: _replace_once(
            s,
            "    const int n_act = fused_inj ? (hc_lr + 4) : hc_lr;",
            '    const int n_act = fused_inj ? (hc_lr + 4) : hc_lr;\n    const char* p = std::getenv("HERD_MUSA_GR_PACK_INJ"); (void)p;',
        ),
    ),
    MutantSpec(
        "M27_r4_tail_inj_helper_remnant",
        "repack",
        "R4.2_NO_TAIL_INJ_HELPERS_OR_PARAM",
        "imma_repack.hip leaves `imma_gr_tail_inj_accum_r2` helper",
        lambda s: _replace_once(
            s,
            "#if defined(__MUSA_BUILD__)",
            "#if defined(__MUSA_BUILD__)\n__device__ void imma_gr_tail_inj_accum_r2() {}",
        ),
    ),
    MutantSpec(
        "M28_r4_gx_256_contraction_remnant",
        "repack",
        "R4.3_GR_DISPATCH_RESTORED",
        "imma_repack.hip keeps Q1 `gx_256` contraction",
        lambda s: _replace_once(
            s,
            "        const dim3 pgrid(unsigned((n_act + 15) / 16), 4u, 1u);",
            "        const unsigned gx_256 = 16u;\n        const dim3 pgrid(gx_256, 4u, 1u);",
        ),
    ),
)


# =============================================================================
# Part 5: Unit Tests (CCT Behavioral Oracles, Witnesses, Meta-QA, Live Repo)
# =============================================================================


class TestWaveM10R1aR3aBehavioralOracles(unittest.TestCase):
    """R1, R2, R3 Algorithm G CCT 0-ULP Oracles + 9 Quantitative Adversarial Witnesses."""

    def test_01_r1_cct_r2_shared_first_lpt_0ulp_bijection(self) -> None:
        """CCT table: HAS_SHARED x n in {1,2} x d_ids patterns -> 0-ULP exact vs legacy y==rr."""
        cct_cases: List[Tuple[str, int, bool, List[int]]] = [
            ("n1_sh_unique", 1, True, [0, 1, 2, 3, 4, 5, 6, 7]),
            ("n1_nosh_unique", 1, False, [0, 1, 2, 3, 4, 5, 6, 7]),
            ("n1_sh_same_tok_dup", 1, True, [2, 2, 5, 5, 5, 7, 8, -1]),
            ("n2_sh_all_unique", 2, True, list(range(16))),
            ("n2_nosh_all_unique", 2, False, list(range(16))),
            ("n2_sh_full_cross_dup", 2, True, [0, 1, 2, 3, 4, 5, 6, 7, 7, 6, 5, 4, 3, 2, 1, 0]),
            ("n2_sh_half_dup_and_neg", 2, True, [1, 1, 3, 4, -1, 6, 7, 8, 1, 9, 3, 10, 11, -1, 7, 12]),
            ("n2_nosh_full_cross_dup", 2, False, [3, 3, 4, 5, 6, 7, 8, 9, 3, 4, 5, 6, 7, 8, 9, 10]),
        ]
        for label, n_val, has_sh, d_ids in cct_cases:
            with self.subTest(case=label):
                ref = sim_moe_gu_down_oracle(R=2, n=n_val, has_shared=has_sh, d_ids=d_ids, mode="legacy")
                lpt = sim_moe_gu_down_oracle(R=2, n=n_val, has_shared=has_sh, d_ids=d_ids, mode="lpt_r2")
                self.assertEqual(lpt["oob_events"], [])
                self.assertEqual(lpt["y_cnt"], ref["y_cnt"])
                for idx in range(len(d_ids)):
                    if d_ids[idx] >= 0:
                        self.assertEqual(lpt["h_writes"][idx], 1)
                        self.assertEqual(lpt["d_writes"][idx], 1)
                        self.assertEqual(f32_bits(lpt["h_buf"][idx]), f32_bits(ref["h_buf"][idx]))
                        self.assertEqual(f32_bits(lpt["d_buf"][idx]), f32_bits(ref["d_buf"][idx]))
                    else:
                        self.assertEqual(lpt["h_writes"][idx], 0)
                        self.assertEqual(lpt["d_writes"][idx], 0)
                if has_sh:
                    self.assertEqual(lpt["sh_h_writes"], [1] * n_val)
                    self.assertEqual(lpt["sh_d_writes"], [1] * n_val)
                    for r in range(n_val):
                        self.assertEqual(f32_bits(lpt["sh_h_buf"][r]), f32_bits(ref["sh_h_buf"][r]))
                        self.assertEqual(f32_bits(lpt["sh_out"][r]), f32_bits(ref["sh_out"][r]))

    def test_02_r2_cct_subr2_shared_2row_split_all_n1_to_8_and_32mp_waves(self) -> None:
        """CCT table: R in {4,8} x n in 1..8 (all odd & even!) x HAS_SHARED -> 0-ULP, cnt<=2, full waves."""
        rng = random.Random(2026)
        for n_val in range(1, 9):
            R_val = 4 if n_val <= 4 else 8
            rr = n_val * 8
            # Stress duplicate + negative slots across all n in 1..8
            d_ids = [rng.randint(0, 11) for _ in range(rr)]
            d_ids[-1] = -1
            for has_sh in (False, True):
                with self.subTest(R=R_val, n=n_val, has_shared=has_sh):
                    ref = sim_moe_gu_down_oracle(R=R_val, n=n_val, has_shared=has_sh, d_ids=d_ids, mode="legacy")
                    s2 = sim_moe_gu_down_oracle(R=R_val, n=n_val, has_shared=has_sh, d_ids=d_ids, mode="lpt_subr2")
                    self.assertEqual(s2["oob_events"], [])
                    exp_sh_slots = ((n_val + 1) >> 1) if has_sh else 0
                    self.assertEqual(s2["sh_slots"], exp_sh_slots)
                    self.assertEqual(s2["y_cnt"], rr + exp_sh_slots)
                    # Key LPT invariant: every Shared CTA processes <= 2 rows (1 K-loop chunk, 0 4x tail!)
                    self.assertLessEqual(s2["max_shared_cnt"], 2)
                    # Key 32-MP exact wave alignment for B=4 (n=4) and B=8 (n=8)
                    if has_sh and n_val == 4:
                        self.assertEqual(s2["y_cnt"] * 16, 544)
                        self.assertEqual(544 % 32, 0)  # Exact 17.00 full waves on 32-MP S80!
                    if has_sh and n_val == 8:
                        self.assertEqual(s2["y_cnt"] * 16, 1088)
                        self.assertEqual(1088 % 32, 0)  # Exact 34.00 full waves on 32-MP S80!
                    # Bit-exact 0-ULP parity on every routed slot & every shared row
                    for idx in range(rr):
                        if d_ids[idx] >= 0:
                            self.assertEqual(s2["h_writes"][idx], 1)
                            self.assertEqual(s2["d_writes"][idx], 1)
                            self.assertEqual(f32_bits(s2["h_buf"][idx]), f32_bits(ref["h_buf"][idx]))
                            self.assertEqual(f32_bits(s2["d_buf"][idx]), f32_bits(ref["d_buf"][idx]))
                    if has_sh:
                        self.assertEqual(s2["sh_h_writes"], [1] * n_val)
                        self.assertEqual(s2["sh_d_writes"], [1] * n_val)
                        for r in range(n_val):
                            self.assertEqual(f32_bits(s2["sh_h_buf"][r]), f32_bits(ref["sh_h_buf"][r]))
                            self.assertEqual(f32_bits(s2["sh_out"][r]), f32_bits(ref["sh_out"][r]))

    def test_03_r3_cct_b2_evdr_concurrent_timeline(self) -> None:
        """CCT table: kept x want_next_cur x drw2_ok verifying ev_dr speedup & 0 state corruption."""
        rows = [
            # (label, kept, wlen, want_next, drw2_ok, exp_ev_delta, exp_d2d)
            ("miss_alive", 1, 2, True, False, -100.0, True),
            ("miss_early_exit_eos", 1, 2, False, False, 0.0, True),
            ("hit_no_drw2_alive", 2, 2, True, False, 0.0, False),
            ("hit_drw2_alive", 2, 2, True, True, 0.0, False),
            ("wlen1_alive", 1, 1, True, False, 0.0, False),
            ("miss_early_exit_wlen3", 1, 3, False, False, 0.0, True),
        ]
        for label, kept, wlen, want_next, drw2_ok, exp_delta, exp_d2d in rows:
            with self.subTest(case=label):
                base = sim_b2_evdr_timeline(
                    kept_cur=kept, wlen=wlen, want_next_cur=want_next, drw2_ok=drw2_ok, mode="baseline"
                )
                r3a = sim_b2_evdr_timeline(
                    kept_cur=kept, wlen=wlen, want_next_cur=want_next, drw2_ok=drw2_ok, mode="r3a_good"
                )
                self.assertFalse(r3a.state_corrupt_after_beat)
                self.assertTrue(r3a.draft_saw_truncated_kv)
                self.assertFalse(r3a.stream_race_on_state)
                self.assertEqual(r3a.d2d_launched, exp_d2d)
                self.assertAlmostEqual(r3a.t_ev_dr_us - base.t_ev_dr_us, exp_delta, places=3)

    def test_04_nine_quantitative_adversarial_witnesses_w1_to_w9(self) -> None:
        """9 explicit quantitative failure witnesses proving each bug fails loudly."""
        d_ids_r2 = list(range(16))
        ref_r2 = sim_moe_gu_down_oracle(R=2, n=2, has_shared=True, d_ids=d_ids_r2, mode="legacy")

        # W1: Updating R=2 entry without updating epilogue `== 0` corrupts BOTH routed h_buf[0..1] AND drops sh_h_buf!
        w1 = sim_moe_gu_down_oracle(R=2, n=2, has_shared=True, d_ids=d_ids_r2, mode="bug_r2_epilogue_stale_rr")
        self.assertGreater(w1["h_writes"][0], 1)  # Shared overwrote routed slot 0!
        self.assertIsNotNone(ref_r2["sh_h_buf"][0])
        self.assertIsNone(w1["sh_h_buf"][0])  # Shared output buffer completely dropped (never written)!

        # W2: Forgetting `by - 1` drops routed slot 0 and goes OOB on `a == rr`
        w2 = sim_moe_gu_down_oracle(R=2, n=2, has_shared=True, d_ids=d_ids_r2, mode="bug_r2_no_by_minus_1")
        self.assertEqual(w2["h_writes"][0], 0)
        self.assertTrue(any("OOB" in e for e in w2["oob_events"]))

        # W3: Odd `n=7` in subr2 without `min(2, n - r0)` causes OOB write at `sh_h_buf[7]` & `sh_out[7]`!
        d_ids_n7 = [i % 12 for i in range(56)]
        w3 = sim_moe_gu_down_oracle(R=8, n=7, has_shared=True, d_ids=d_ids_n7, mode="bug_subr2_odd_n_no_min2")
        self.assertTrue(any("GU_SH_OOB_WRITE" in e and "dst=7" in e for e in w3["oob_events"]))
        self.assertTrue(any("DN_SH_OOB_WRITE" in e and "dst=7" in e for e in w3["oob_events"]))

        # W4: subr2 launcher keeping legacy `rr + 1` silently drops the last `sh_slots - 1` routed slots
        # whenever those tail slots hold unique experts not deduplicated by earlier tokens!
        d_ids_n8 = [i % 13 for i in range(61)] + [13, 14, 15]
        w4 = sim_moe_gu_down_oracle(R=8, n=8, has_shared=True, d_ids=d_ids_n8, mode="bug_subr2_grid_rr_plus_1")
        self.assertEqual(w4["h_writes"][61:], [0, 0, 0])  # 3 unique tail routed slots silently uncomputed!
        self.assertEqual(w4["h_buf"][61:], [None, None, None])

        # W5: subr2 Down quant keeping `by == rr` reads wrong buffer for Shared rows -> numeric corruption!
        d_ids_n4 = list(range(16)) + list(range(16))
        ref_n4 = sim_moe_gu_down_oracle(R=4, n=4, has_shared=True, d_ids=d_ids_n4, mode="legacy")
        w5 = sim_moe_gu_down_oracle(R=4, n=4, has_shared=True, d_ids=d_ids_n4, mode="bug_subr2_down_quant_stale_rr")
        self.assertNotEqual(f32_bits(w5["sh_out"][0]), f32_bits(ref_n4["sh_out"][0]))

        # W6: Gating deferred D2D behind `want_next_cur` leaks dirty GDN `state_` on EOS/max_new early exit!
        w6 = sim_b2_evdr_timeline(kept_cur=1, wlen=2, want_next_cur=False, drw2_ok=False, mode="bug_gate_want_next")
        self.assertTrue(w6.state_corrupt_after_beat)
        self.assertFalse(w6.d2d_launched)

        # W7: Deferring `on_keep_truncate` lets draft execute against un-truncated KV!
        w7 = sim_b2_evdr_timeline(kept_cur=1, wlen=2, want_next_cur=True, drw2_ok=False, mode="bug_defer_truncate")
        self.assertFalse(w7.draft_saw_truncated_kv)

        # W8: Launching deferred D2D BEFORE `ev_dr` forfeits the entire 100 us GPU0 wakeup win!
        base = sim_b2_evdr_timeline(kept_cur=1, wlen=2, want_next_cur=True, drw2_ok=False, mode="baseline")
        w8 = sim_b2_evdr_timeline(kept_cur=1, wlen=2, want_next_cur=True, drw2_ok=False, mode="bug_before_evdr")
        self.assertEqual(w8.t_ev_dr_us, base.t_ev_dr_us)

        # W9: Launching deferred D2D on `st0` causes cross-stream race with `st1`!
        w9 = sim_b2_evdr_timeline(kept_cur=1, wlen=2, want_next_cur=True, drw2_ok=False, mode="bug_wrong_st0")
        self.assertTrue(w9.stream_race_on_state)


class TestWaveM10R1aR3aMetaQA(unittest.TestCase):
    """R5 Closed-Loop Meta-QA: 2 heterogeneous Goldens (0% FP) + 28 Mutants (100% exact Rule-ID kill)."""

    def test_01_golden_style_a_zero_false_positives(self) -> None:
        viols = audit_all_waves(GOLDEN_U4_STYLE_A, GOLDEN_SEAMS_STYLE_A, GOLDEN_REPACK_STYLE_A)
        self.assertEqual(viols, [], f"Golden Style A false positive(s): {viols}")

    def test_02_golden_style_b_zero_false_positives(self) -> None:
        viols = audit_all_waves(GOLDEN_U4_STYLE_B, GOLDEN_SEAMS_STYLE_B, GOLDEN_REPACK_STYLE_A)
        self.assertEqual(viols, [], f"Golden Style B false positive(s): {viols}")

    def test_03_all_28_adversarial_mutants_killed_by_exact_rule(self) -> None:
        self.assertGreaterEqual(len(MUTANTS), 24)
        for m in MUTANTS:
            with self.subTest(mutant=m.mid, expected=m.expected_rule):
                u4 = GOLDEN_U4_STYLE_A
                seams = GOLDEN_SEAMS_STYLE_A
                repack = GOLDEN_REPACK_STYLE_A
                if m.target_file == "u4":
                    u4 = m.transform(u4)
                elif m.target_file == "seams":
                    seams = m.transform(seams)
                elif m.target_file == "repack":
                    repack = m.transform(repack)
                else:
                    self.fail(f"Unknown target_file: {m.target_file}")
                viols = audit_all_waves(u4, seams, repack)
                hit_rules = {v.rule_id for v in viols}
                self.assertIn(
                    m.expected_rule,
                    hit_rules,
                    f"Mutant {m.mid} ({m.desc}) escaped rule {m.expected_rule}! Got: {viols}",
                )


class TestWaveM10R1aR3aLiveRepoAudit(unittest.TestCase):
    """Live repository contract audit across imma_u4_experts.hip, seams.cpp, and imma_repack.hip."""

    def test_01_live_r1_r2_imma_u4_experts_lpt_and_subr2_split(self) -> None:
        u4_src = U4_HIP_PATH.read_text(encoding="utf-8")
        viols = audit_r1_r2_dedup_lpt(u4_src)
        self.assertEqual(
            viols,
            [],
            "Live imma_u4_experts.hip Wave M10-R1a violation(s):\n"
            + "\n".join(f"  [{v.rule_id}] {v.detail}" for v in viols),
        )

    def test_02_live_r3_seams_cpp_evdr_deferred_state_restore(self) -> None:
        seams_src = SEAMS_CPP_PATH.read_text(encoding="utf-8")
        viols = audit_r3_evdr_deferred_state_restore(seams_src)
        self.assertEqual(
            viols,
            [],
            "Live seams.cpp Wave M10-R3a violation(s):\n"
            + "\n".join(f"  [{v.rule_id}] {v.detail}" for v in viols),
        )

    def test_03_live_r4_imma_repack_q1_clean_revert(self) -> None:
        repack_src = REPACK_HIP_PATH.read_text(encoding="utf-8")
        viols = audit_r4_q1_clean_revert(repack_src)
        self.assertEqual(
            viols,
            [],
            "Live imma_repack.hip Wave M10-Q1 revert violation(s):\n"
            + "\n".join(f"  [{v.rule_id}] {v.detail}" for v in viols),
        )


if __name__ == "__main__":
    unittest.main()
