#!/usr/bin/env python3
"""Wave M6-D Adversarial TDD RED & Algorithm-G Constrained Combinatorial Test Suite.

Independent adversarial contract verification for three 2x MTT S80 11-arm empirical fixes:
  R1 (P0 Bug Fix — `features/grouped-moe/src/seams.cpp` `sym_pp_packed_mtp_stage0`):
     - R1.1 `embed_scale()` conditional scaling (`!e0->input(..., dst) && scale != 1.f`)
            strictly BEFORE replicating stream 0 across streams `1..e0->streams()-1`.
     - R1.2 HC=4 residual stream replication:
            `for (int h = 1; h < e0->streams(); ++h) std::memcpy(dst + size_t(h) * e_row, dst, e_row * sizeof(float));`
            before H2D `cudaMemcpyAsync(e0->r_, h_r, ...)` (forbids missing memcpy, wrong stride `r_row`,
            missing `* sizeof(float)`, unconditional double-scaling, or scaling after memcpy).
     - R1.3 0-ULP IEEE-754 bit-exact dirty-memory (`0x7FC01234` qNaN sentinel + tail canary) CCT oracle
            comparing packed stage0 against reference `sym_pp_window_stage0` across
            `tot_rows x streams x embed_scale x input_scaled x value_regime`, plus 5 counterexamples
            proving why missing memcpy caused `first_diff = 1` garbage repetition on S80 `B=4/8`.
  R2 (Empirical Default Toggle — `features/grouped-moe/src/seams.cpp` `musa_sym_pp_bgen_mtp_tiktok`):
     - R2.1 `HERD_MUSA_B2_SPLIT_DRAFT` MUST default OFF (`None`, `""`, `"0"`, `"false"`, `"off"`, `"2"`, `" 1"`
            all evaluate to False; `"1"` evaluates to True).
     - R2.2 Opt-in `=1` path MUST preserve the complete acyclic DAG (`keep_gpu0` strictly before
            `sym_lmhead_launch_gpu0`, RAII `B2LmHeadWaitGuard`, `sym_lmhead_abort_gpu0_wait` on fallback/abort,
            `N >= 3` strictly forbids `sym_lmhead_launch_gpu0`).
  R3 (48-VGPR Cliff Fix — `features/grouped-moe/src/imma_repack.hip` `imma_mixed{3,4,5}_u4u8_rN_kernel`):
     - R3.1 Inside `#if defined(__MUSA_BUILD__)`, keep `__launch_bounds__(256, 4)`, 0-LMEM (no non-shared local
            stack arrays), 0-atomic, and eliminate 3x/4x/5x duplicated inlining:
            * `R == 2` branch has STRICTLY 1 call to `exec_c64_fw256_tile_2048_r2_2pass(...)`
            * `else` (`R == 4`) branch has STRICTLY 1 call to `exec_c64_fw256_tile_2048_rN<R>(...)`
            preceded by CTA-uniform matrix selection + OOB `return` guard.
     - R3.2 Symbolic/numerical execution of the parsed C++ selection chain across Algorithm-G CCT
            `(count in {3,4,5}) x (mixed u4/u8 layouts including Qwen4 QSA 146-blk) x (boundary/OOB blks)`
            verifying 100% parameter & `local_blk` parity vs legacy multi-branch oracle.
  R4 (Closed-Loop Meta-QA):
     - Two distinct legitimate Golden implementation styles -> 0 False Positives (0 FP).
     - 18 single-point source mutants -> 18/18 (100%) killed with expected rule prefixes (0 FN).

Pure Python stdlib; compatible with `python3 <file>` and `pytest`.
"""

from __future__ import annotations

import math
import os
import re
import struct
import sys
import unittest
from dataclasses import dataclass
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[3]
SEAMS_CPP = REPO_ROOT / "features" / "grouped-moe" / "src" / "seams.cpp"
REPACK_HIP = REPO_ROOT / "features" / "grouped-moe" / "src" / "imma_repack.hip"

DIRTY_NAN_BITS = 0x7FC01234
CANARY_BITS = 0xDEADBEEF


# =============================================================================
# 1. IEEE-754 Float32 Bit-Exact Helpers & C/C++ Source Parsers
# =============================================================================

def f32(x: float) -> float:
    return struct.unpack("<f", struct.pack("<f", x))[0]


def f32_bits(x: float) -> int:
    return struct.unpack("<I", struct.pack("<f", x))[0]


def bits_to_f32(u: int) -> float:
    return struct.unpack("<f", struct.pack("<I", u & 0xFFFFFFFF))[0]


def strip_comments(src: str) -> str:
    """Remove C/C++ line and block comments while preserving string literals and newlines."""
    out: list[str] = []
    i = 0
    n = len(src)
    while i < n:
        ch = src[i]
        nxt = src[i + 1] if i + 1 < n else ""
        if ch == '"':
            j = i + 1
            while j < n:
                if src[j] == "\\" and j + 1 < n:
                    j += 2
                    continue
                if src[j] == '"':
                    j += 1
                    break
                j += 1
            out.append(src[i:j])
            i = j
        elif ch == "'":
            j = i + 1
            while j < n:
                if src[j] == "\\" and j + 1 < n:
                    j += 2
                    continue
                if src[j] == "'":
                    j += 1
                    break
                j += 1
            out.append(src[i:j])
            i = j
        elif ch == "/" and nxt == "/":
            j = src.find("\n", i)
            if j < 0:
                break
            out.append("\n")
            i = j + 1
        elif ch == "/" and nxt == "*":
            j = src.find("*/", i + 2)
            if j < 0:
                break
            out.append("\n" * src[i : j + 2].count("\n"))
            i = j + 2
        else:
            out.append(ch)
            i += 1
    return "".join(out)


def find_matching_delim(src: str, open_idx: int, open_ch: str = "{", close_ch: str = "}") -> int:
    """Return index of matching closing delimiter (string-literal aware), or -1."""
    if open_idx < 0 or open_idx >= len(src) or src[open_idx] != open_ch:
        return -1
    depth = 0
    i = open_idx
    n = len(src)
    while i < n:
        ch = src[i]
        if ch in ('"', "'"):
            q = ch
            i += 1
            while i < n:
                if src[i] == "\\" and i + 1 < n:
                    i += 2
                    continue
                if src[i] == q:
                    i += 1
                    break
                i += 1
            continue
        if ch == open_ch:
            depth += 1
        elif ch == close_ch:
            depth -= 1
            if depth == 0:
                return i
        i += 1
    return -1


def extract_function_def(clean_src: str, fn_name: str, require_global: bool = False) -> tuple[str, str, int] | None:
    """Return (header, body_without_outer_braces, start_offset) for a C++ function definition."""
    pat = re.compile(rf"\b{re.escape(fn_name)}\s*\(")
    for m in pat.finditer(clean_src):
        # Skip calls preceded by `.` / `->` / `return` / `=` / `,` / `(`
        prefix = clean_src[max(0, m.start() - 60) : m.start()]
        if re.search(r"(?:\.|->|\breturn\s*|[=,(!&|?:]\s*)$", prefix):
            continue
        lp = m.end() - 1
        rp = find_matching_delim(clean_src, lp, "(", ")")
        if rp < 0:
            continue
        # Skip optional qualifiers (noexcept, const, -> ret, etc.) up to `{` or `;`
        tail_m = re.match(r"[\s\w:&*<>,()\[\]=+-]*?([\{;])", clean_src[rp + 1 : rp + 260])
        if not tail_m or tail_m.group(1) != "{":
            continue
        brace_open = rp + 1 + tail_m.start(1)
        brace_close = find_matching_delim(clean_src, brace_open, "{", "}")
        if brace_close < 0:
            continue
        hdr_start = max(
            clean_src.rfind("\n\n", 0, m.start()),
            clean_src.rfind("}", 0, m.start()),
            clean_src.rfind(";", 0, m.start()),
            0,
        )
        header = clean_src[hdr_start : brace_open].strip()
        if require_global and "__global__" not in header:
            continue
        body = clean_src[brace_open + 1 : brace_close]
        return header, body, m.start()
    return None


def is_inside_musa_guard(clean_src: str, pos: int) -> bool:
    """Track nested #if/#ifdef/#ifndef/#elif/#else/#endif stack to verify pos is under __MUSA_BUILD__."""
    stack: list[bool] = []
    for m in re.finditer(r"^\s*#\s*(if|ifdef|ifndef|elif|else|endif)\b(.*)$", clean_src[:pos], re.MULTILINE):
        kw = m.group(1)
        expr = m.group(2)
        if kw == "if":
            is_musa = bool(re.search(r"defined\s*\(\s*__MUSA_BUILD__\s*\)|\b__MUSA_BUILD__\b", expr)) and not bool(
                re.search(r"!\s*defined\s*\(\s*__MUSA_BUILD__\s*\)", expr)
            )
            stack.append(is_musa)
        elif kw == "ifdef":
            stack.append("__MUSA_BUILD__" in expr)
        elif kw == "ifndef":
            stack.append(False)
        elif kw == "elif":
            if stack:
                stack[-1] = bool(re.search(r"defined\s*\(\s*__MUSA_BUILD__\s*\)", expr)) and not bool(
                    re.search(r"!\s*defined\s*\(\s*__MUSA_BUILD__\s*\)", expr)
                )
        elif kw == "else":
            if stack:
                stack[-1] = False
        elif kw == "endif":
            if stack:
                stack.pop()
    return any(stack)


def find_local_stack_arrays(body: str) -> list[str]:
    """Detect non-__shared__, non-static, non-constexpr local stack arrays (mp_21 LMEM risk)."""
    hits: list[str] = []
    # Match declarations like `const void* bs[4]`, `float tmp[8]`, `uint32_t arr[16]`, etc.
    decl_pat = re.compile(
        r"(?:^|[;{}])\s*([^;{}]*?\b(?:const\s+)?(?:void|bool|char|short|int|long|float|double|"
        r"size_t|uint\d+_t|int\d+_t|uint[24]|int[24]|float[24]|__half2?)\s*\*?\s*([A-Za-z_]\w*)\s*\[[^\]]+\])",
        re.MULTILINE,
    )
    for m in decl_pat.finditer(body):
        stmt = m.group(1)
        name = m.group(2)
        if "__shared__" in stmt or "static " in stmt or "constexpr " in stmt:
            continue
        if re.search(r"\b(?:return|if|else|for|while|switch)\b", stmt):
            continue
        hits.append(name)
    return hits


def split_top_level_args(arg_str: str) -> list[str]:
    args: list[str] = []
    cur: list[str] = []
    depth_p = depth_b = depth_a = 0
    i = 0
    n = len(arg_str)
    while i < n:
        ch = arg_str[i]
        if ch == "," and depth_p == 0 and depth_b == 0 and depth_a == 0:
            args.append("".join(cur).strip())
            cur = []
            i += 1
            continue
        if ch == "(":
            depth_p += 1
        elif ch == ")":
            depth_p = max(0, depth_p - 1)
        elif ch == "[":
            depth_b += 1
        elif ch == "]":
            depth_b = max(0, depth_b - 1)
        elif ch == "<":
            depth_a += 1
        elif ch == ">":
            depth_a = max(0, depth_a - 1)
        cur.append(ch)
        i += 1
    if "".join(cur).strip():
        args.append("".join(cur).strip())
    return args


def extract_if_else_branches(body: str, cond_regex: str) -> tuple[str, str | None, int, int] | None:
    """Find `if [constexpr] (<cond_regex>) { then_blk } [else { else_blk }]`."""
    for m in re.finditer(r"\bif(?:\s+constexpr)?\s*\(", body):
        lp = m.end() - 1
        rp = find_matching_delim(body, lp, "(", ")")
        if rp < 0:
            continue
        cond = body[lp + 1 : rp]
        if not re.search(cond_regex, cond):
            continue
        ws = re.match(r"\s*\{", body[rp + 1 :])
        if not ws:
            continue
        t_open = rp + 1 + ws.end() - 1
        t_close = find_matching_delim(body, t_open, "{", "}")
        if t_close < 0:
            continue
        then_blk = body[t_open + 1 : t_close]
        else_blk: str | None = None
        end_pos = t_close + 1
        em = re.match(r"\s*else\s*\{", body[t_close + 1 :])
        if em:
            e_open = t_close + 1 + em.end() - 1
            e_close = find_matching_delim(body, e_open, "{", "}")
            if e_close >= 0:
                else_blk = body[e_open + 1 : e_close]
                end_pos = e_close + 1
        return then_blk, else_blk, m.start(), end_pos
    return None


# =============================================================================
# 2. R1 Static Auditor + 0-ULP Dirty-Memory Simulation Oracle
# =============================================================================

def _replace_balanced_call(text: str, callee_regex: str, placeholder: str) -> str:
    """Replace balanced `<callee_regex>( ... )` calls with `placeholder` (handles nested parens like `size_t(r)`)."""
    out: list[str] = []
    pos = 0
    while True:
        m = re.search(callee_regex + r"\s*\(", text[pos:])
        if m is None:
            out.append(text[pos:])
            break
        start = pos + m.start()
        lp = pos + m.end() - 1
        rp = find_matching_delim(text, lp, "(", ")")
        if rp < 0:
            out.append(text[pos:])
            break
        out.append(text[pos:start])
        out.append(placeholder)
        pos = rp + 1
    return "".join(out)


def _strip_outer_parens(s: str) -> str:
    s = s.strip()
    while s.startswith("(") and s.endswith(")") and find_matching_delim(s, 0, "(", ")") == len(s) - 1:
        s = s[1:-1].strip()
    return s


def audit_r1_packed_stage0(seams_src: str) -> list[str]:
    """Audit R1.1 & R1.2 on `sym_pp_packed_mtp_stage0` in `seams.cpp`."""
    errs: list[str] = []
    clean = strip_comments(seams_src)
    fn = extract_function_def(clean, "sym_pp_packed_mtp_stage0")
    if fn is None:
        return ["R1_MISSING_FN: `sym_pp_packed_mtp_stage0` not found in seams.cpp"]
    _, body, _ = fn

    # Locate the H2D copy of e0->r_ so all staging/scaling/memcpy MUST happen strictly BEFORE it.
    h2d_m = re.search(r"cudaMemcpyAsync\s*\(\s*e0\s*->\s*r_\s*,\s*h_r\b", body)
    if h2d_m is None:
        errs.append("R1_MISSING_H2D: missing `cudaMemcpyAsync(e0->r_, h_r, ...)` in `sym_pp_packed_mtp_stage0`")
        pre_h2d = body
    else:
        pre_h2d = body[: h2d_m.start()]

    # Locate the per-row staging loop `for (int r = 0; r < tot_rows; ++r)`
    row_loop_m = re.search(r"\bfor\s*\(\s*(?:int|size_t)\s+(\w+)\s*=\s*0\s*;\s*\1\s*<\s*tot_rows\b", pre_h2d)
    if row_loop_m is None:
        errs.append("R1_MISSING_ROW_LOOP: missing `for (int r = 0; r < tot_rows; ++r)` before H2D")
        return errs
    lp = row_loop_m.start() + pre_h2d[row_loop_m.start() :].find("(")
    rp = find_matching_delim(pre_h2d, lp, "(", ")")
    ws = re.match(r"\s*\{", pre_h2d[rp + 1 :])
    if not ws:
        errs.append("R1_ROW_LOOP_NO_BLOCK: row loop lacks braced body")
        return errs
    lb_open = rp + 1 + ws.end() - 1
    lb_close = find_matching_delim(pre_h2d, lb_open, "{", "}")
    row_body = pre_h2d[lb_open + 1 : lb_close]
    before_and_in_loop = pre_h2d[: lb_close + 1]

    # R1.1: Must read `e0->embed_scale()` and conditionally scale ONLY when `!e0->input(...) && scale != 1.f`.
    sc_decl = re.search(
        r"\b(?:const\s+)?float\s+(\w+)\s*=\s*e0\s*->\s*embed_scale\s*\(\s*\)\s*;",
        before_and_in_loop,
    )
    if sc_decl is None:
        errs.append("R1_1_MISSING_EMBED_SCALE: `sym_pp_packed_mtp_stage0` must read `e0->embed_scale()`")
        sc_var = "scale"
    else:
        sc_var = sc_decl.group(1)

    # Detect optional bool var capturing `e0->input(...)` (balanced parens to handle `size_t(r)`!).
    inp_ret_vars: set[str] = set()
    for vm in re.finditer(r"\b(?:const\s+)?bool\s+(\w+)\s*=\s*e0\s*->\s*input\s*\(", row_body):
        vlp = vm.end() - 1
        vrp = find_matching_delim(row_body, vlp, "(", ")")
        if vrp > vlp and re.match(r"\s*;", row_body[vrp + 1 :]):
            inp_ret_vars.add(vm.group(1))

    # Scan every `if (...)` in row_body using balanced parenthesis matching.
    scale_if_end = -1
    for im in re.finditer(r"\bif\s*\(", row_body):
        ilp = im.end() - 1
        irp = find_matching_delim(row_body, ilp, "(", ")")
        if irp < 0:
            continue
        raw_cond = row_body[ilp + 1 : irp]
        norm_cond = _replace_balanced_call(raw_cond, r"e0\s*->\s*input", "__E0_INPUT__")
        conjuncts = [_strip_outer_parens(c) for c in _split_top_op(norm_cond, "&&")]
        has_not_input = any(
            re.fullmatch(r"!\s*__E0_INPUT__|__E0_INPUT__\s*==\s*false|false\s*==\s*__E0_INPUT__", c)
            or any(
                re.fullmatch(
                    rf"!\s*{re.escape(rv)}|{re.escape(rv)}\s*==\s*false|false\s*==\s*{re.escape(rv)}",
                    c,
                )
                for rv in inp_ret_vars
            )
            for c in conjuncts
        )
        has_scale_ne_1 = any(
            re.fullmatch(
                rf"{re.escape(sc_var)}\s*!=\s*1(?:\.0?f?)?|1(?:\.0?f?)?\s*!=\s*{re.escape(sc_var)}",
                c,
            )
            for c in conjuncts
        )
        if has_not_input and has_scale_ne_1:
            scale_if_end = irp + 1
            break

    pos_scale_mul = -1
    if scale_if_end < 0:
        errs.append(
            "R1_1_UNCONDITIONAL_OR_MISSING_SCALE_GUARD: must guard scaling with "
            "`!e0->input(...) && scale != 1.f` (forbids omitting scale or unconditional double-scaling)"
        )
    else:
        # Extract the scaling if-block body and confirm it loops over e_row multiplying by sc_var.
        after_if = row_body[scale_if_end:]
        blk_m = re.match(r"\s*\{", after_if)
        if blk_m:
            s_open = scale_if_end + blk_m.end() - 1
            s_close = find_matching_delim(row_body, s_open, "{", "}")
            scale_blk = row_body[s_open + 1 : s_close]
            scale_base = s_open + 1
        else:
            semi = after_if.find(";")
            scale_blk = after_if[: semi + 1] if semi >= 0 else after_if
            scale_base = scale_if_end
        mul_m = re.search(rf"\*\=\s*{re.escape(sc_var)}\b|=\s*[^;]*\*\s*{re.escape(sc_var)}\b", scale_blk)
        erow_loop = re.search(r"<\s*e_row\b", scale_blk)
        if not mul_m or not erow_loop:
            errs.append(
                "R1_1_BAD_SCALE_LOOP: scaling guard body must loop `k < e_row` and multiply elements by `scale`"
            )
        else:
            pos_scale_mul = scale_base + mul_m.start()

    # R1.2: Must replicate stream 0 to streams `1 .. e0->streams() - 1` using stride `e_row` and size `e_row * sizeof(float)`.
    hc_loop_m = re.search(
        r"\bfor\s*\(\s*(?:int|size_t)\s+(\w+)\s*=\s*1\s*;\s*\1\s*<\s*e0\s*->\s*streams\s*\(\s*\)\s*;\s*(?:\+\+\1|\1\+\+)\s*\)",
        row_body,
    )
    if hc_loop_m is None:
        errs.append(
            "R1_2_MISSING_HC_STREAM_LOOP: `sym_pp_packed_mtp_stage0` missing "
            "`for (int h = 1; h < e0->streams(); ++h)` residual stream replication loop"
        )
    else:
        hvar = hc_loop_m.group(1)
        after_hc = row_body[hc_loop_m.end() :]
        bm = re.match(r"\s*\{", after_hc)
        if bm:
            hc_open = hc_loop_m.end() + bm.end() - 1
            hc_close = find_matching_delim(row_body, hc_open, "{", "}")
            hc_body = row_body[hc_open + 1 : hc_close]
            hc_base = hc_open + 1
        else:
            semi = after_hc.find(";")
            hc_body = after_hc[: semi + 1] if semi >= 0 else after_hc
            hc_base = hc_loop_m.end()

        mc_m = re.search(r"\b(?:std::)?memcpy\s*\(", hc_body)
        if mc_m is None:
            errs.append("R1_2_MISSING_MEMCPY: HC stream replication loop must call `std::memcpy(...)`")
        else:
            mc_lp = mc_m.end() - 1
            mc_rp = find_matching_delim(hc_body, mc_lp, "(", ")")
            mc_args = split_top_level_args(hc_body[mc_lp + 1 : mc_rp]) if mc_rp > mc_lp else []
            if len(mc_args) != 3:
                errs.append(f"R1_2_BAD_MEMCPY_ARITY: expected 3 memcpy args, got {len(mc_args)}")
            else:
                dst_arg, src_arg, sz_arg = mc_args
                # Forbid wrong stride `r_row` in destination offset!
                if re.search(rf"\b{re.escape(hvar)}\b\s*\)\s*\*\s*r_row\b|\b{re.escape(hvar)}\s*\*\s*r_row\b", dst_arg):
                    errs.append(
                        f"R1_2_WRONG_STRIDE_RROW: memcpy destination `{dst_arg}` uses `r_row` instead of `e_row` "
                        "(clobbers adjacent rows & overflows h_r!)"
                    )
                if not re.search(
                    rf"(?:size_t\s*\(\s*{re.escape(hvar)}\s*\)|\b{re.escape(hvar)}\b)\s*\*\s*e_row\b|"
                    rf"\be_row\s*\*\s*(?:size_t\s*\(\s*{re.escape(hvar)}\s*\)|\b{re.escape(hvar)}\b)",
                    dst_arg,
                ):
                    errs.append(
                        f"R1_2_BAD_DST_OFFSET: memcpy destination `{dst_arg}` must offset by `size_t({hvar}) * e_row`"
                    )
                # Source must NOT offset by hvar (must copy from stream 0 base!)
                if re.search(rf"\b{re.escape(hvar)}\b", src_arg):
                    errs.append(f"R1_2_BAD_SRC_PTR: memcpy source `{src_arg}` must be stream 0 base (no `{hvar}`)")
                # Byte count MUST be `e_row * sizeof(float)` (forbid bare `e_row` or `r_row * sizeof(float)`)
                if re.search(r"\br_row\b", sz_arg):
                    errs.append(f"R1_2_WRONG_SIZE_RROW: memcpy byte count `{sz_arg}` uses `r_row` instead of `e_row`")
                if not (
                    re.search(r"\be_row\b", sz_arg)
                    and re.search(r"sizeof\s*\(\s*(?:float|\*\s*\w+)\s*\)", sz_arg)
                ):
                    errs.append(
                        f"R1_2_BAD_MEMCPY_SIZE: memcpy byte count `{sz_arg}` must be `e_row * sizeof(float)`"
                    )

            pos_memcpy = hc_base + mc_m.start()
            if pos_scale_mul >= 0 and pos_scale_mul > pos_memcpy:
                errs.append(
                    "R1_1_SCALE_AFTER_MEMCPY: `embed_scale` scaling occurs AFTER `memcpy`, "
                    "leaving streams 1..3 unscaled!"
                )

    return errs


def _make_embed_row(token_idx: int, e_row: int, regime: str) -> list[float]:
    """Deterministic adversarial float32 embedding row."""
    vals: list[float] = []
    for k in range(e_row):
        if regime == "normal":
            x = ((token_idx * 37 + k * 13) % 251 - 125) * 0.03125
            vals.append(f32(x))
        elif regime == "neg_zero_subnormal":
            mod = (token_idx + k) % 4
            if mod == 0:
                vals.append(bits_to_f32(0x80000000))  # -0.0f
            elif mod == 1:
                vals.append(bits_to_f32(0x00000003 + (k & 7)))  # positive subnormal
            elif mod == 2:
                vals.append(bits_to_f32(0x80000005 + (k & 7)))  # negative subnormal
            else:
                vals.append(f32(-0.125 * ((k % 9) + 1)))
        else:  # extreme_fp32
            vals.append(f32(((-1.0) ** (token_idx + k)) * (1e-20 if (k & 1) else 1e10)))
    return vals


def simulate_stage0_staging(
    tot_rows: int,
    streams: int,
    e_row: int,
    embed_scale: float,
    input_scaled: bool,
    regime: str,
    fault: str = "none",
) -> tuple[list[int], list[int]]:
    """Simulate pinned host `h_r` staging with 0x7FC01234 dirty memory + tail canary guard.

    Returns (payload_u32_bits, tail_canary_u32_bits).
    """
    r_row = streams * e_row
    canary_len = 2 * r_row
    buf = [DIRTY_NAN_BITS] * (tot_rows * r_row) + [CANARY_BITS] * canary_len
    scale = f32(embed_scale)

    for r in range(tot_rows):
        base = r * r_row
        raw = _make_embed_row(r, e_row, regime)
        if input_scaled:
            # Simulates e0->input returning true (already multiplied by embed_scale internally).
            in_vals = [f32(v * scale) for v in raw]
            ret_scaled = True
        else:
            in_vals = list(raw)
            ret_scaled = False

        # Write stream 0 into h_r + r * r_row
        for k in range(e_row):
            buf[base + k] = f32_bits(in_vals[k])

        if fault == "omit_memcpy":
            # Legacy Bug: forgets both embed_scale and HC stream memcpy!
            continue

        if fault == "scale_after_memcpy":
            for h in range(1, streams):
                for k in range(e_row):
                    buf[base + h * e_row + k] = buf[base + k]
            if (not ret_scaled) and (scale != 1.0):
                for k in range(e_row):
                    buf[base + k] = f32_bits(f32(bits_to_f32(buf[base + k]) * scale))
            continue

        # Conditional embed_scale on stream 0
        do_scale = (scale != 1.0) if fault == "double_scale" else ((not ret_scaled) and (scale != 1.0))
        if do_scale:
            for k in range(e_row):
                buf[base + k] = f32_bits(f32(bits_to_f32(buf[base + k]) * scale))

        # Replicate stream 0 to streams 1..streams-1
        if fault == "wrong_stride_rrow":
            for h in range(1, streams):
                dst_off = base + h * r_row
                for k in range(e_row):
                    if dst_off + k < len(buf):
                        buf[dst_off + k] = buf[base + k]
        elif fault == "truncated_bytes":
            # Missing `* sizeof(float)` -> copies only e_row // 4 floats!
            copied = max(1, e_row // 4)
            for h in range(1, streams):
                for k in range(copied):
                    buf[base + h * e_row + k] = buf[base + k]
        else:
            for h in range(1, streams):
                for k in range(e_row):
                    buf[base + h * e_row + k] = buf[base + k]

    return buf[: tot_rows * r_row], buf[tot_rows * r_row :]


# =============================================================================
# 3. R2 Static + Semantic Evaluator for `HERD_MUSA_B2_SPLIT_DRAFT` & Acyclic DAG
# =============================================================================

def _eval_cpp_env_bool(expr: str, env_val: str | None) -> bool:
    """Safely evaluate common C++ boolean env-parsing expressions on `v`."""
    e = expr.strip()

    def tok_eval(s: str) -> bool:
        s = s.strip()
        # Strip redundant outer parens
        while s.startswith("(") and s.endswith(")") and find_matching_delim(s, 0, "(", ")") == len(s) - 1:
            s = s[1:-1].strip()
        if s == "true":
            return True
        if s == "false":
            return False
        # Split top-level `||`
        parts = _split_top_op(s, "||")
        if len(parts) > 1:
            return any(tok_eval(p) for p in parts)
        # Split top-level `&&`
        parts = _split_top_op(s, "&&")
        if len(parts) > 1:
            return all(tok_eval(p) for p in parts)
        # Unary `!`
        if s.startswith("!"):
            return not tok_eval(s[1:])
        # Bare pointer truthiness `v` / `v != nullptr` / `v == nullptr`
        if re.fullmatch(r"v", s):
            return env_val is not None
        if re.fullmatch(r"v\s*!=\s*(?:nullptr|NULL|0)", s) or re.fullmatch(r"(?:nullptr|NULL|0)\s*!=\s*v", s):
            return env_val is not None
        if re.fullmatch(r"v\s*==\s*(?:nullptr|NULL|0)", s) or re.fullmatch(r"(?:nullptr|NULL|0)\s*==\s*v", s):
            return env_val is None
        # `v[0] == 'c'` / `v[0] != 'c'`
        m_ch = re.fullmatch(r"(?:v\[0\]|\*v)\s*(==|!=)\s*'(.)'", s)
        if m_ch:
            if env_val is None:
                raise ValueError("null dereference on v[0] without null guard")
            c0 = env_val[0] if len(env_val) > 0 else "\0"
            return (c0 == m_ch.group(2)) if m_ch.group(1) == "==" else (c0 != m_ch.group(2))
        m_ch2 = re.fullmatch(r"'(.)'\s*(==|!=)\s*(?:v\[0\]|\*v)", s)
        if m_ch2:
            if env_val is None:
                raise ValueError("null dereference on v[0] without null guard")
            c0 = env_val[0] if len(env_val) > 0 else "\0"
            return (c0 == m_ch2.group(1)) if m_ch2.group(2) == "==" else (c0 != m_ch2.group(1))
        # `std::strcmp(v, "...") == 0` / `!= 0`
        m_cmp = re.fullmatch(r'(?:std::)?strcmp\s*\(\s*v\s*,\s*"([^"]*)"\s*\)\s*(==|!=)\s*0', s)
        if m_cmp:
            if env_val is None:
                raise ValueError("null dereference in strcmp without null guard")
            eq = env_val == m_cmp.group(1)
            return eq if m_cmp.group(2) == "==" else (not eq)
        raise ValueError(f"Unsupported env predicate expression: {s!r}")

    return tok_eval(e)


def _split_top_op(s: str, op: str) -> list[str]:
    out: list[str] = []
    cur: list[str] = []
    depth = 0
    i = 0
    n = len(s)
    olen = len(op)
    while i < n:
        ch = s[i]
        if ch in ('"', "'"):
            q = ch
            cur.append(ch)
            i += 1
            while i < n:
                cur.append(s[i])
                if s[i] == "\\" and i + 1 < n:
                    cur.append(s[i + 1])
                    i += 2
                    continue
                if s[i] == q:
                    i += 1
                    break
                i += 1
            continue
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth = max(0, depth - 1)
        elif depth == 0 and s[i : i + olen] == op:
            out.append("".join(cur).strip())
            cur = []
            i += olen
            continue
        cur.append(ch)
        i += 1
    out.append("".join(cur).strip())
    return out


def eval_b2_split_lambda(lambda_body: str, env_val: str | None) -> bool:
    """Execute the `HERD_MUSA_B2_SPLIT_DRAFT` initializer lambda body on `env_val`."""
    # Find getenv variable name (normalize to `v`)
    gm = re.search(r'(?:const\s+)?char\s*\*\s*(\w+)\s*=\s*(?:std::)?getenv\s*\(\s*"HERD_MUSA_B2_SPLIT_DRAFT"\s*\)\s*;', lambda_body)
    if gm is None:
        # Handle inline `if (const char* v = std::getenv(...))`
        gm = re.search(r'if\s*\(\s*(?:const\s+)?char\s*\*\s*(\w+)\s*=\s*(?:std::)?getenv\s*\(\s*"HERD_MUSA_B2_SPLIT_DRAFT"\s*\)\s*\)', lambda_body)
        if gm is None:
            raise ValueError("No std::getenv(\"HERD_MUSA_B2_SPLIT_DRAFT\") in initializer")
        vname = gm.group(1)
        after = lambda_body[gm.end() :].strip()
        if env_val is None:
            # Find fallback return after the if-branch
            if after.startswith("{"):
                c = find_matching_delim(after, 0, "{", "}")
                rem = after[c + 1 :]
            else:
                semi = after.find(";")
                rem = after[semi + 1 :] if semi >= 0 else ""
            rm = re.search(r"\breturn\s+([^;]+);", rem)
            if not rm:
                raise ValueError("Missing fallback return after `if (const char* v = getenv(...))`")
            return _eval_cpp_env_bool(re.sub(rf"\b{re.escape(vname)}\b", "v", rm.group(1)), env_val)
        else:
            if after.startswith("{"):
                c = find_matching_delim(after, 0, "{", "}")
                in_blk = after[1:c]
            else:
                semi = after.find(";")
                in_blk = after[: semi + 1]
            rm = re.search(r"\breturn\s+([^;]+);", in_blk)
            if not rm:
                raise ValueError("Missing return inside `if (const char* v = getenv(...))`")
            return _eval_cpp_env_bool(re.sub(rf"\b{re.escape(vname)}\b", "v", rm.group(1)), env_val)

    vname = gm.group(1)
    rest = lambda_body[gm.end() :].strip()
    rest_norm = re.sub(rf"\b{re.escape(vname)}\b", "v", rest)

    # Support optional leading early-return guard `if (!v) return false;` / `if (v == nullptr) return false;`
    early_m = re.match(r"if\s*\(\s*([^)]+)\s*\)\s*(?:\{\s*)?return\s+([^;]+);\s*(?:\})?", rest_norm)
    if early_m:
        if _eval_cpp_env_bool(early_m.group(1), env_val):
            return _eval_cpp_env_bool(early_m.group(2), env_val)
        rest_norm = rest_norm[early_m.end() :].strip()

    ret_m = re.search(r"\breturn\s+([^;]+);", rest_norm)
    if ret_m is None:
        raise ValueError(f"Missing return statement in env lambda: {rest_norm!r}")
    return _eval_cpp_env_bool(ret_m.group(1), env_val)


def _find_steady_n2_block(fn_body: str) -> tuple[str | None, str | None]:
    """Locate the steady-loop `if (N == 2) { ... } else { ... }` block (immune to early ev_dr init `if (N == 2)`)."""
    for m in re.finditer(r"\bif\s*\(\s*N\s*==\s*2\s*\)\s*\{", fn_body):
        b_open = m.end() - 1
        b_close = find_matching_delim(fn_body, b_open, "{", "}")
        if b_close < 0:
            continue
        then_blk = fn_body[b_open + 1 : b_close]
        if "keep_gpu0" not in then_blk and "sym_pp_window_stage1" not in then_blk:
            continue
        else_blk = None
        em = re.match(r"\s*else\s*\{", fn_body[b_close + 1 :])
        if em:
            e_open = b_close + 1 + em.end() - 1
            e_close = find_matching_delim(fn_body, e_open, "{", "}")
            if e_close >= 0:
                else_blk = fn_body[e_open + 1 : e_close]
        return then_blk, else_blk
    return None, None


def audit_r2_b2_split_draft(seams_src: str) -> list[str]:
    """Audit R2.1 (default OFF, opt-in =1) and R2.2 (acyclic DAG + abort guard preserved)."""
    errs: list[str] = []
    clean = strip_comments(seams_src)
    fn = extract_function_def(clean, "musa_sym_pp_bgen_mtp_tiktok")
    if fn is None:
        return ["R2_MISSING_FN: `musa_sym_pp_bgen_mtp_tiktok` not found in seams.cpp"]
    _, body, _ = fn

    # R2.1: Extract `b2_split_draft_env` initializer and semantically evaluate full truth table.
    env_init_m = re.search(
        r"\b(?:static\s+)?const\s+bool\s+(\w*b2_split\w*)\s*=\s*\[\s*\]\s*(?:\(\s*\)\s*)?(?:noexcept\s*)?(?:->\s*bool\s*)?\{",
        body,
    )
    if env_init_m is None:
        errs.append("R2_1_MISSING_ENV_TOGGLE: missing `b2_split_draft_env` lambda reading `HERD_MUSA_B2_SPLIT_DRAFT`")
        env_var = "b2_split_draft_env"
    else:
        env_var = env_init_m.group(1)
        l_open = env_init_m.end() - 1
        l_close = find_matching_delim(body, l_open, "{", "}")
        l_body = body[l_open + 1 : l_close]
        if '"HERD_MUSA_B2_SPLIT_DRAFT"' not in l_body:
            errs.append("R2_1_MISSING_ENV_NAME: toggle lambda does not query `HERD_MUSA_B2_SPLIT_DRAFT`")
        else:
            truth_table: list[tuple[str | None, bool]] = [
                (None, False),
                ("", False),
                ("0", False),
                ("false", False),
                ("off", False),
                ("2", False),
                (" 1", False),
                ("1", True),
            ]
            for raw_val, expected in truth_table:
                try:
                    got = eval_b2_split_lambda(l_body, raw_val)
                except Exception as exc:
                    errs.append(f"R2_1_ENV_PARSE_ERR({raw_val!r}): {exc}")
                    break
                if got != expected:
                    errs.append(
                        f"R2_1_ENV_DEFAULT_MISMATCH: HERD_MUSA_B2_SPLIT_DRAFT={raw_val!r} evaluated to {got}, "
                        f"expected {expected} (must default OFF and enable ONLY on '1'!)"
                    )

    # Confirm `b2_split_b` still gates on `env_var`, `sym_split_lmhead_enabled_by_env()`, `!sym_ep2_is_ready()`
    if not re.search(rf"\bN\s*==\s*2\b[^;{{}}]*\b{re.escape(env_var)}\b", body):
        errs.append(f"R2_2_ENV_NOT_WIRED: `{env_var}` is not wired into `N == 2` `b2_split_b` setup")
    if "sym_split_lmhead_enabled_by_env" not in body or "sym_ep2_is_ready" not in body:
        errs.append("R2_2_MISSING_SPLIT_PRECONDITIONS: missing `sym_split_lmhead_enabled_by_env` or `sym_ep2_is_ready` guard")

    # R2.2: Verify steady-loop `if (N == 2)` preserves complete acyclic DAG + RAII abort guard.
    n2_blk, n3_blk = _find_steady_n2_block(body)
    if n2_blk is None:
        errs.append("R2_2_MISSING_N2_STEADY_LOOP: could not locate steady-loop `if (N == 2)` block")
        return errs

    p_keep0 = n2_blk.find("keep_gpu0(")
    p_launch0 = n2_blk.find("sym_lmhead_launch_gpu0(")
    p_guard = n2_blk.find("B2LmHeadWaitGuard")
    p_abort = n2_blk.find("sym_lmhead_abort_gpu0_wait(")
    p_ev_sync = n2_blk.find("cudaEventSynchronize(ev_dr)")

    if p_keep0 < 0:
        errs.append("R2_2_MISSING_KEEP0: steady `N == 2` block missing `keep_gpu0(...)`")
    if p_launch0 < 0:
        errs.append("R2_2_MISSING_LMHEAD_LAUNCH0: opt-in `=1` path deleted `sym_lmhead_launch_gpu0(...)`")
    if p_keep0 >= 0 and p_launch0 >= 0 and p_keep0 > p_launch0:
        errs.append(
            "R2_2_DAG_ORDER_VIOLATION: `keep_gpu0` MUST execute strictly BEFORE `sym_lmhead_launch_gpu0` "
            "(acyclic DAG invariant)"
        )
    if p_launch0 >= 0 and p_ev_sync >= 0 and p_launch0 > p_ev_sync:
        errs.append("R2_2_DAG_LAUNCH_AFTER_SYNC: `sym_lmhead_launch_gpu0` must occur before `cudaEventSynchronize(ev_dr)`")
    if p_guard < 0:
        errs.append("R2_2_MISSING_RAII_WAIT_GUARD: missing `B2LmHeadWaitGuard` RAII abort guard")
    if p_abort < 0:
        errs.append("R2_2_MISSING_ABORT_CALL: missing `sym_lmhead_abort_gpu0_wait` (risks permanent GPU0 deadlock)")
    else:
        # Must appear BOTH inside the RAII destructor and as post-draft armed cleanup (count >= 2).
        abort_cnt = len(re.findall(r"\bsym_lmhead_abort_gpu0_wait\s*\(", n2_blk))
        if abort_cnt < 2:
            errs.append(
                f"R2_2_INCOMPLETE_ABORT_COVERAGE: expected >= 2 `sym_lmhead_abort_gpu0_wait` sites "
                f"(RAII destructor + post-draft armed cleanup), found {abort_cnt}"
            )
    if n3_blk is not None and "sym_lmhead_launch_gpu0" in n3_blk:
        errs.append("R2_2_N3_FORBIDS_SPLIT_LMHEAD: `N >= 3` branch MUST NOT call `sym_lmhead_launch_gpu0`")

    return errs


# =============================================================================
# 4. R3 Static Auditor + C++ Selection-Chain Symbolic Executor (`imma_mixed{3,4,5}`)
# =============================================================================

@dataclass(frozen=True)
class SelectionBranch:
    kind: str  # "if", "elif", "else"
    cond: str | None
    body: str


def _parse_if_chain(code: str, start_idx: int) -> tuple[list[SelectionBranch], int] | None:
    """Parse a full `if (...) { ... } else if (...) { ... } ... [else { ... }]` chain starting at start_idx."""
    branches: list[SelectionBranch] = []
    pos = start_idx
    first = True
    while pos < len(code):
        if first:
            m = re.match(r"\s*if\s*\(", code[pos:])
            if not m:
                return None
            lp = pos + m.end() - 1
            rp = find_matching_delim(code, lp, "(", ")")
            if rp < 0:
                return None
            cond = code[lp + 1 : rp].strip()
            body_str, next_pos = _consume_stmt_or_block(code, rp + 1)
            if body_str is None:
                return None
            branches.append(SelectionBranch("if", cond, body_str))
            pos = next_pos
            first = False
            continue

        m_elif = re.match(r"\s*else\s+if\s*\(", code[pos:])
        if m_elif:
            lp = pos + m_elif.end() - 1
            rp = find_matching_delim(code, lp, "(", ")")
            if rp < 0:
                return None
            cond = code[lp + 1 : rp].strip()
            body_str, next_pos = _consume_stmt_or_block(code, rp + 1)
            if body_str is None:
                return None
            branches.append(SelectionBranch("elif", cond, body_str))
            pos = next_pos
            continue

        m_else = re.match(r"\s*else\b(?!\s*if\b)", code[pos:])
        if m_else:
            body_str, next_pos = _consume_stmt_or_block(code, pos + m_else.end())
            if body_str is None:
                return None
            branches.append(SelectionBranch("else", None, body_str))
            pos = next_pos
            break
        break
    return branches, pos


def _consume_stmt_or_block(code: str, pos: int) -> tuple[str | None, int]:
    ws = re.match(r"\s*", code[pos:])
    p = pos + (ws.end() if ws else 0)
    if p >= len(code):
        return None, pos
    if code[p] == "{":
        c = find_matching_delim(code, p, "{", "}")
        if c < 0:
            return None, pos
        return code[p + 1 : c], c + 1
    semi = code.find(";", p)
    if semi < 0:
        return None, pos
    return code[p : semi + 1], semi + 1


def _find_matrix_selection_chain(scope_code: str, count: int) -> tuple[list[SelectionBranch], int, int] | None:
    """Find the if/else-if chain selecting among matrices `nb0..nb{count-1}`."""
    for m in re.finditer(r"\bif\s*\(", scope_code):
        # Ignore `if constexpr`
        if re.search(r"\bconstexpr\s*$", scope_code[max(0, m.start() - 16) : m.start()]):
            continue
        parsed = _parse_if_chain(scope_code, m.start())
        if not parsed:
            continue
        branches, end_pos = parsed
        cond_text = " ".join(b.cond or "" for b in branches)
        if "nb0" in cond_text and f"nb{count - 1}" in cond_text:
            return branches, m.start(), end_pos
    return None


def _eval_int_expr(expr: str, env: dict[str, Any]) -> int:
    """Evaluate simple integer arithmetic (`blk`, `nb0`, `nb0 + nb1`, `(blk -= nb0)`, etc.) mutating `env` on `-=`."""
    e = expr.strip()
    while e.startswith("(") and e.endswith(")") and find_matching_delim(e, 0, "(", ")") == len(e) - 1:
        e = e[1:-1].strip()
    m_sub = re.fullmatch(r"([A-Za-z_]\w*)\s*-=\s*(.+)", e)
    if m_sub:
        var = m_sub.group(1)
        rhs = _eval_int_expr(m_sub.group(2), env)
        env[var] = int(env[var]) - rhs
        return int(env[var])
    # Evaluate `+` / `-` chains left-to-right safely
    tokens = re.findall(r"[A-Za-z_]\w*|\d+|[+\-()]", e)
    # Build safe python arithmetic using only integer env bindings
    safe_ns = {k: v for k, v in env.items() if isinstance(v, int)}
    if "".join(tokens) != re.sub(r"\s+", "", e):
        raise ValueError(f"Unsupported int expression: {expr!r}")
    return int(eval(e, {"__builtins__": {}}, safe_ns))


def _eval_cond_expr(cond: str, env: dict[str, Any]) -> bool:
    """Evaluate a C++ selection condition such as `(blk -= nb0) < nb1` or `lb < nb0 + nb1`."""
    m = re.match(r"^(.*?)(<=|>=|<|>|==|!=)(.*)$", cond.strip())
    if not m:
        raise ValueError(f"Unsupported condition: {cond!r}")
    lhs = _eval_int_expr(m.group(1), env)
    op = m.group(2)
    rhs = _eval_int_expr(m.group(3), env)
    if op == "<":
        return lhs < rhs
    if op == "<=":
        return lhs <= rhs
    if op == ">":
        return lhs > rhs
    if op == ">=":
        return lhs >= rhs
    if op == "==":
        return lhs == rhs
    return lhs != rhs


def _exec_assign_stmts(stmts_code: str, env: dict[str, Any]) -> bool:
    """Execute simple scalar assignments / `-=` / `return;` inside a branch. Returns True if `return;` hit."""
    for raw in stmts_code.split(";"):
        s = raw.strip()
        if not s:
            continue
        if s == "return":
            return True
        m_sub = re.fullmatch(r"([A-Za-z_]\w*)\s*-=\s*(.+)", s)
        if m_sub:
            var = m_sub.group(1)
            env[var] = int(env[var]) - _eval_int_expr(m_sub.group(2), env)
            continue
        m_asg = re.fullmatch(r"([A-Za-z_]\w*)\s*=\s*(.+)", s)
        if m_asg:
            lhs = m_asg.group(1)
            rhs = m_asg.group(2).strip()
            if rhs in env:
                env[lhs] = env[rhs]
            elif rhs == "nullptr":
                env[lhs] = None
            elif rhs == "true":
                env[lhs] = True
            elif rhs == "false":
                env[lhs] = False
            elif re.fullmatch(r"\d+(?:\.\d+)?f?", rhs):
                env[lhs] = float(rhs.rstrip("f")) if ("." in rhs or rhs.endswith("f")) else int(rhs)
            else:
                env[lhs] = _eval_int_expr(rhs, env)
            continue
        raise ValueError(f"Unsupported statement inside selection branch: {s!r}")
    return False


def simulate_parsed_mixed_kernel_selection(
    pre_chain_code: str,
    branches: list[SelectionBranch],
    exec_call_args: list[str],
    count: int,
    nbs: list[int],
    blk_val: int,
) -> tuple[str, tuple[Any, ...] | None]:
    """Symbolically execute parsed C++ selection chain + exec_* call binding for a concrete (nbs, blk_val)."""
    env: dict[str, Any] = {"blk": blk_val}
    for i in range(count):
        env[f"nb{i}"] = nbs[i]
        env[f"b{i}"] = ("b", i)
        env[f"sc{i}"] = ("sc", i)
        env[f"ws{i}"] = ("ws", i)
        env[f"y{i}"] = ("y", i)
        env[f"no{i}"] = ("no", i)
        env[f"os{i}"] = ("os", i)
        env[f"u4_{i}"] = ("u4", i)

    # Parse local scalar initializers in pre_chain_code (e.g. `int lb = blk;`, `const void* bm = nullptr;`)
    for decl_m in re.finditer(
        r"\b(?:const\s+)?(?:void\s*\*|float\s*\*|size_t|int|float|bool)\s+([A-Za-z_]\w*)\s*=\s*([^;,]+)",
        pre_chain_code,
    ):
        v = decl_m.group(1)
        val = decl_m.group(2).strip()
        if v == "blk":
            continue
        if val == "nullptr":
            env[v] = None
        elif val == "false":
            env[v] = False
        elif val == "true":
            env[v] = True
        elif val in env:
            env[v] = env[val]
        elif re.fullmatch(r"\d+(?:\.\d+)?[uf]?", val):
            env[v] = 0
        else:
            env[v] = ("INIT", val)

    # Also handle multi-declarator lines like `size_t scm = 0, wsm = 0;`
    for decl_m in re.finditer(r",\s*([A-Za-z_]\w*)\s*=\s*(nullptr|0u?|0\.0f|false|true)", pre_chain_code):
        v = decl_m.group(1)
        raw = decl_m.group(2)
        env[v] = None if raw == "nullptr" else (False if raw == "false" else (True if raw == "true" else 0))

    for br in branches:
        if br.kind == "else":
            returned = _exec_assign_stmts(br.body, env)
            if returned:
                return ("RETURN_OOB", None)
            break
        assert br.cond is not None
        if _eval_cond_expr(br.cond, env):
            returned = _exec_assign_stmts(br.body, env)
            if returned:
                return ("RETURN_OOB", None)
            break

    # Resolve the first 8 arguments passed to `exec_c64_fw256_tile_2048_*`
    resolved: list[Any] = []
    for a in exec_call_args[:8]:
        a_s = a.strip()
        if a_s in env:
            resolved.append(env[a_s])
        else:
            m_ptr_off = re.fullmatch(
                r"([A-Za-z_]\w*)\s*\+\s*size_t\s*\(\s*row_base\s*\)\s*\*\s*size_t\s*\(\s*([A-Za-z_]\w*)\s*\)",
                a_s,
            )
            if m_ptr_off and m_ptr_off.group(1) in env and m_ptr_off.group(2) in env:
                resolved.append(env[m_ptr_off.group(1)])
            else:
                resolved.append(_eval_int_expr(a_s, env))
    return ("CALL", tuple(resolved))


def reference_mixed_selection_oracle(count: int, nbs: list[int], blk_val: int) -> tuple[str, tuple[Any, ...] | None]:
    """Reference multi-branch oracle (mathematically identical to legacy `if/else if` branches)."""
    rem = blk_val
    for i in range(count):
        if rem < nbs[i]:
            return (
                "CALL",
                (("u4", i), ("b", i), ("sc", i), ("ws", i), ("y", i), ("no", i), ("os", i), rem),
            )
        rem -= nbs[i]
    return ("RETURN_OOB", None)


def _extract_exec_calls(scope_code: str, fn_prefix: str) -> list[list[str]]:
    pat = re.compile(rf"\b{re.escape(fn_prefix)}(?:\s*<[^>]+>)?\s*\(")
    calls: list[list[str]] = []
    for m in pat.finditer(scope_code):
        lp = m.end() - 1
        rp = find_matching_delim(scope_code, lp, "(", ")")
        if rp > lp:
            calls.append(split_top_level_args(scope_code[lp + 1 : rp]))
    return calls


# Compact Algorithm-G CCT coordinates for mixed{3,4,5} block selection verification
MIXED_CCT_LAYOUTS: dict[int, list[tuple[str, list[int]]]] = {
    3: [
        ("K3_qwen4_ple_mixed", [8, 8, 64]),
        ("K3_unit_blocks", [1, 1, 1]),
        ("K3_skewed", [2, 128, 4]),
    ],
    4: [
        ("K4_qwen4_qsa_146", [8, 8, 2, 128]),
        ("K4_unit_blocks", [1, 1, 1, 1]),
        ("K4_heavy_mid", [4, 64, 16, 2]),
    ],
    5: [
        ("K5_qwen4_5mat", [8, 8, 2, 64, 64]),
        ("K5_unit_blocks", [1, 1, 1, 1, 1]),
        ("K5_asymmetric", [1, 32, 3, 16, 2]),
    ],
}


def _witness_blks_for_layout(nbs: list[int]) -> list[int]:
    """Build boundary-dense witness block IDs (first, last-before-switch, switch-first, last, OOB)."""
    total = sum(nbs)
    pts: set[int] = {0, total - 1, total, total + 1, total + 7}
    acc = 0
    for nb in nbs:
        pts.add(acc)
        if nb > 1:
            pts.add(acc + nb - 1)
            pts.add(acc + nb // 2)
        acc += nb
    return sorted(pts)


def audit_r3_mixed_single_exec(repack_src: str) -> list[str]:
    """Audit R3.1 & R3.2 on `imma_mixed{3,4,5}_u4u8_rN_kernel` in `imma_repack.hip`."""
    errs: list[str] = []
    clean = strip_comments(repack_src)

    for count in (3, 4, 5):
        kname = f"imma_mixed{count}_u4u8_rN_kernel"
        fn = extract_function_def(clean, kname, require_global=True)
        if fn is None:
            errs.append(f"R3_MISSING_KERNEL({kname}): not found in imma_repack.hip")
            continue
        hdr, body, pos = fn

        if not is_inside_musa_guard(clean, pos):
            errs.append(f"R3_MUSA_GUARD({kname}): kernel outside `#if defined(__MUSA_BUILD__)`")
        if not re.search(r"__launch_bounds__\s*\(\s*256\s*,\s*4\s*\)", hdr):
            errs.append(f"R3_LAUNCH_BOUNDS({kname}): must preserve `__launch_bounds__(256, 4)`")
        if re.search(r"\batomic\w+\s*\(", body):
            errs.append(f"R3_ATOMIC_FORBIDDEN({kname}): forbids any atomic operation")
        bad_arr = find_local_stack_arrays(body)
        if bad_arr:
            errs.append(
                f"R3_LMEM_STACK_ARRAY({kname}): non-__shared__ local array(s) {bad_arr} risk mp_21 LMEM spill"
            )
        if not re.search(
            r"__shared__\s+uint32_t\s+sx\s*\[\s*(?:512|\(\s*R\s*==\s*2\s*\)\s*\?\s*512\s*:\s*\(\s*R\s*\*\s*512\s*\))\s*\]",
            body,
        ):
            errs.append(f"R3_SMEM_SX({kname}): must preserve `__shared__ uint32_t sx[512]` (or R==2 ? 512 : R*512)")

        # Locate `if constexpr (R == 2) { ... } else { ... }`
        r2_split = extract_if_else_branches(body, r"\bR\s*==\s*2\b")
        if r2_split is None:
            errs.append(f"R3_MISSING_R2_BRANCH({kname}): missing `if constexpr (R == 2) {{ ... }} else {{ ... }}`")
            continue
        r2_blk, r4_blk, r2_start, _ = r2_split
        if r4_blk is None:
            errs.append(f"R3_MISSING_R4_ELSE({kname}): missing `else` branch for `R == 4`")
            continue

        # Core single-call anti-bloat invariant: strictly 1 call per branch!
        r2_calls = _extract_exec_calls(r2_blk, "exec_c64_fw256_tile_2048_r2_2pass")
        r4_calls = (
            _extract_exec_calls(r4_blk, "exec_c64_fw256_tile_2048_rN")
            + _extract_exec_calls(r4_blk, "exec_c64_fw256_tile_2048_r4_4pass")
        )
        total_r2_calls = _extract_exec_calls(body, "exec_c64_fw256_tile_2048_r2_2pass")
        total_r4_calls = (
            _extract_exec_calls(body, "exec_c64_fw256_tile_2048_rN")
            + _extract_exec_calls(body, "exec_c64_fw256_tile_2048_r4_4pass")
        )

        if len(r2_calls) != 1 or len(total_r2_calls) != 1:
            errs.append(
                f"R3_1_R2_MULTI_INLINE({kname}): expected STRICTLY 1 call to `exec_c64_fw256_tile_2048_r2_2pass` "
                f"in R==2 branch (total), found branch={len(r2_calls)}, total={len(total_r2_calls)} "
                "(multi-inline inflates VGPR > 48 cliff!)"
            )
            continue
        if len(r4_calls) != 1 or len(total_r4_calls) != 1:
            errs.append(
                f"R3_1_R4_MULTI_INLINE({kname}): expected STRICTLY 1 call to `exec_c64_fw256_tile_2048_rN` "
                f"in else (R==4) branch (total), found branch={len(r4_calls)}, total={len(total_r4_calls)}"
            )
            continue

        # Locate selection chain: either top-level before `if constexpr (R == 2)` OR per-branch.
        top_prefix = body[:r2_start]
        top_sel = _find_matrix_selection_chain(top_prefix, count)

        branch_specs: list[tuple[str, str, list[SelectionBranch], list[str]]] = []
        if top_sel is not None:
            t_branches, t_s, _ = top_sel
            branch_specs.append(("R2", top_prefix[:t_s], t_branches, r2_calls[0]))
            branch_specs.append(("R4", top_prefix[:t_s], t_branches, r4_calls[0]))
        else:
            r2_sel = _find_matrix_selection_chain(r2_blk, count)
            r4_sel = _find_matrix_selection_chain(r4_blk, count)
            if r2_sel is None:
                errs.append(f"R3_1_MISSING_R2_SELECT({kname}): missing matrix selection chain for R==2")
                continue
            if r4_sel is None:
                errs.append(f"R3_1_MISSING_R4_SELECT({kname}): missing matrix selection chain for R==4")
                continue
            branch_specs.append(("R2", top_prefix + "\n" + r2_blk[: r2_sel[1]], r2_sel[0], r2_calls[0]))
            branch_specs.append(("R4", top_prefix + "\n" + r4_blk[: r4_sel[1]], r4_sel[0], r4_calls[0]))

        # Symbolically execute every CCT layout & boundary/OOB block coordinate!
        for btag, pre_code, sel_branches, call_args in branch_specs:
            # Verify explicit OOB guard (`else { return; }` or fallback return)
            has_else_ret = any(br.kind == "else" and re.search(r"\breturn\s*;", br.body) for br in sel_branches)
            if not has_else_ret:
                errs.append(
                    f"R3_1_MISSING_OOB_RETURN({kname}:{btag}): selection chain missing `else {{ return; }}` "
                    "OOB guard (out-of-range blk would dereference nullptr!)"
                )
                continue

            for layout_name, nbs in MIXED_CCT_LAYOUTS[count]:
                for blk_val in _witness_blks_for_layout(nbs):
                    try:
                        got = simulate_parsed_mixed_kernel_selection(
                            pre_code, sel_branches, call_args, count, nbs, blk_val
                        )
                    except Exception as exc:
                        errs.append(f"R3_2_SYMEXEC_ERR({kname}:{btag}:{layout_name}:blk={blk_val}): {exc}")
                        break
                    expected = reference_mixed_selection_oracle(count, nbs, blk_val)
                    if got != expected:
                        errs.append(
                            f"R3_2_SELECTION_MISMATCH({kname}:{btag}:{layout_name}:blk={blk_val}): "
                            f"got={got}, expected={expected}"
                        )
                        break

    return errs


# =============================================================================
# 5. Closed-Loop Meta-QA Fixtures (2 Golden Styles + 18 Single-Point Mutants)
# =============================================================================

GOLDEN_SEAMS_STYLE_A = r"""
bool sym_pp_packed_mtp_stage0(Engine* e0, const int* seqs, const int32_t* const* slot_toks,
                              const int* wlens, float* const* snaps0, int m,
                              int mb_slot, int prev_mb_slot) {
    const size_t e_row = size_t(e0->n_embd_);
    const size_t r_row = size_t(e0->streams()) * e_row;
    float* h_r = gm::sym_pp_host_r(mb_slot, size_t(tot_rows) * r_row);
    long long* h_at = gm::sym_pp_host_at(0, mb_slot, size_t(tot_rows) * 2u);
    gm::sym_pp_wait_h2d_done(0, mb_slot);
    const float scale = e0->embed_scale();
    for (int r = 0; r < tot_rows; ++r) {
        float* dst = h_r + size_t(r) * r_row;
        if (!e0->input(flat_toks[size_t(r)], rows[size_t(r)].pos, dst) && scale != 1.f) {
            for (size_t k = 0; k < e_row; ++k) dst[k] *= scale;
        }
        for (int h = 1; h < e0->streams(); ++h) {
            std::memcpy(dst + size_t(h) * e_row, dst, e_row * sizeof(float));
        }
        h_at[2 * r] = rows[size_t(r)].pos;
        h_at[2 * r + 1] = e0->turn(rows[size_t(r)].pos);
    }
    cudaMemcpyAsync(e0->r_, h_r, r_bytes, cudaMemcpyHostToDevice, st0);
    return true;
}

bool musa_sym_pp_bgen_mtp_tiktok(Engine& e0, void* session, SymSlotLayout* slots,
                                 const std::vector<int>& active_b, IsEosFn is_eos_fn) {
    static const bool b2_split_draft_env = [] {
        const char* v = std::getenv("HERD_MUSA_B2_SPLIT_DRAFT");
        return v && v[0] == '1';
    }();
    int b2_split_b = 0;
    if (N == 2 && b2_split_draft_env && q4_1 &&
        gm::sym_split_lmhead_enabled_by_env() && !gm::sym_ep2_is_ready()) {
        b2_split_b = 968;
    }
    if (N == 2) {
        cudaEventCreateWithFlags(&ev_dr, cudaEventDisableTiming);
    }
    for (int beat = 0; beat < max_beats; ++beat) {
        if (N == 2) {
            keep_gpu0(cur, kept_cur);
            struct B2LmHeadWaitGuard {
                bool armed = false;
                void* st1 = nullptr;
                ~B2LmHeadWaitGuard() {
                    if (armed) gm::sym_lmhead_abort_gpu0_wait(st1);
                }
            } wait_guard{false, st1};
            if (want_next_cur && b2_split_b > 0 && can_guess_next(sl_cur, pos_after)) {
                wait_guard.armed = gm::sym_lmhead_launch_gpu0(1, dr, e1->output_.scale, st0, b2_split_b);
            }
            bool has_dr = launch_draft_slot(cur, 2, mb_cur, ev_dr, wait_guard.armed ? b2_split_b : 0, &wait_guard.armed);
            if (wait_guard.armed) {
                gm::sym_lmhead_abort_gpu0_wait(st1);
                wait_guard.armed = false;
            }
            sym_pp_window_stage1(e1, toks, wlen, true, mb_nxt, 0, snap1, snap_key);
            if (has_dr) {
                cudaEventSynchronize(ev_dr);
            }
        } else {
            keep_gpu1(cur, kept_cur);
            sym_pp_window_stage1(e1, toks, wlen, true, mb_nxt, 0, snap1, snap_key);
            keep_gpu0(cur, kept_cur);
        }
    }
    return true;
}
"""

GOLDEN_SEAMS_STYLE_B = r"""
bool sym_pp_packed_mtp_stage0(Engine* e0, const int* seqs, const int32_t* const* slot_toks,
                              const int* wlens, float* const* snaps0, int m,
                              int mb_slot, int prev_mb_slot) {
    const size_t e_row = size_t(e0->n_embd_);
    const size_t r_row = size_t(e0->streams()) * e_row;
    float* h_r = gm::sym_pp_host_r(mb_slot, size_t(tot_rows) * r_row);
    gm::sym_pp_wait_h2d_done(0, mb_slot);
    const float esc = e0->embed_scale();
    for (int r = 0; r < tot_rows; ++r) {
        float* row_p = h_r + size_t(r) * r_row;
        const bool already_scaled = e0->input(flat_toks[size_t(r)], rows[size_t(r)].pos, row_p);
        if (!already_scaled && esc != 1.0f) {
            for (size_t k = 0; k < e_row; ++k) {
                row_p[k] = row_p[k] * esc;
            }
        }
        for (int s = 1; s < e0->streams(); s++)
            memcpy(row_p + e_row * size_t(s), row_p, sizeof(float) * e_row);
        h_at[2 * r] = rows[size_t(r)].pos;
        h_at[2 * r + 1] = e0->turn(rows[size_t(r)].pos);
    }
    cudaMemcpyAsync(e0->r_, h_r, r_bytes, cudaMemcpyHostToDevice, st0);
    return true;
}

bool musa_sym_pp_bgen_mtp_tiktok(Engine& e0, void* session, SymSlotLayout* slots,
                                 const std::vector<int>& active_b, IsEosFn is_eos_fn) {
    static const bool b2_split_draft_env = []() noexcept -> bool {
        const char* v = std::getenv("HERD_MUSA_B2_SPLIT_DRAFT");
        if (!v) return false;
        return std::strcmp(v, "1") == 0;
    }();
    int b2_split_b = 0;
    if (N == 2 && b2_split_draft_env && q4_1 &&
        gm::sym_split_lmhead_enabled_by_env() && !gm::sym_ep2_is_ready()) {
        b2_split_b = 968;
    }
    for (int beat = 0; beat < max_beats; ++beat) {
        if (N == 2) {
            keep_gpu0(cur, kept_cur);
            struct B2LmHeadWaitGuard {
                bool armed = false;
                void* st1 = nullptr;
                ~B2LmHeadWaitGuard() { if (armed) gm::sym_lmhead_abort_gpu0_wait(st1); }
            } wait_guard{false, st1};
            if (want_next_cur && b2_split_b > 0) {
                wait_guard.armed = gm::sym_lmhead_launch_gpu0(1, dr, e1->output_.scale, st0, b2_split_b);
            }
            if (wait_guard.armed) {
                gm::sym_lmhead_abort_gpu0_wait(st1);
                wait_guard.armed = false;
            }
            sym_pp_window_stage1(e1, toks, wlen, true, mb_nxt, 0, snap1, snap_key);
            cudaEventSynchronize(ev_dr);
        } else {
            keep_gpu1(cur, kept_cur);
            keep_gpu0(cur, kept_cur);
        }
    }
    return true;
}
"""

GOLDEN_REPACK_STYLE_A = r"""
#if defined(__MUSA_BUILD__)
template <int R>
__global__ void __launch_bounds__(256, 4)
imma_mixed3_u4u8_rN_kernel(const float* __restrict__ x, int rows,
                           const void* b0, size_t sc0, size_t ws0, float* y0, int no0, int nb0, float os0, bool u4_0,
                           const void* b1, size_t sc1, size_t ws1, float* y1, int no1, int nb1, float os1, bool u4_1,
                           const void* b2, size_t sc2, size_t ws2, float* y2, int no2, int nb2, float os2, bool u4_2) {
    __shared__ uint32_t sx[(R == 2) ? 512 : (R * 512)];
    int blk = int(blockIdx.x);
    const void* bm = nullptr; size_t scm = 0, wsm = 0; float* ym = nullptr;
    int nom = 0; float osm = 0.0f; bool u4m = false;
    if (blk < nb0) {
        bm = b0; scm = sc0; wsm = ws0; ym = y0; nom = no0; osm = os0; u4m = u4_0;
    } else if ((blk -= nb0) < nb1) {
        bm = b1; scm = sc1; wsm = ws1; ym = y1; nom = no1; osm = os1; u4m = u4_1;
    } else if ((blk -= nb1) < nb2) {
        bm = b2; scm = sc2; wsm = ws2; ym = y2; nom = no2; osm = os2; u4m = u4_2;
    } else {
        return;
    }
    if constexpr (R == 2) {
        float xsc0 = 0.0f, xsc1 = 0.0f;
        uint32_t xsu0 = 0u, xsu1 = 0u, q0_hi = 0u, q1_hi = 0u;
        inline_quant_fp32_2048_r2_half0(x, rows, sx, xsc0, xsu0, q0_hi, xsc1, xsu1, q1_hi);
        exec_c64_fw256_tile_2048_r2_2pass(u4m, bm, scm, wsm, ym, nom, osm, blk, rows, sx, xsc0, xsu0, q0_hi, xsc1, xsu1, q1_hi);
    } else {
        float xsc0 = 0.0f, xsc1 = 0.0f, xsc2 = 0.0f, xsc3 = 0.0f;
        uint32_t xsu0 = 0u, xsu1 = 0u, xsu2 = 0u, xsu3 = 0u;
        inline_quant_fp32_2048_rN_to_sx<R>(x, rows, sx, xsc0, xsu0, xsc1, xsu1, xsc2, xsu2, xsc3, xsu3);
        exec_c64_fw256_tile_2048_rN<R>(u4m, bm, scm, wsm, ym, nom, osm, blk, rows, sx, xsc0, xsu0, xsc1, xsu1, xsc2, xsu2, xsc3, xsu3);
    }
}

template <int R>
__global__ void __launch_bounds__(256, 4)
imma_mixed4_u4u8_rN_kernel(const float* __restrict__ x, int rows,
                           const void* b0, size_t sc0, size_t ws0, float* y0, int no0, int nb0, float os0, bool u4_0,
                           const void* b1, size_t sc1, size_t ws1, float* y1, int no1, int nb1, float os1, bool u4_1,
                           const void* b2, size_t sc2, size_t ws2, float* y2, int no2, int nb2, float os2, bool u4_2,
                           const void* b3, size_t sc3, size_t ws3, float* y3, int no3, int nb3, float os3, bool u4_3) {
    __shared__ uint32_t sx[(R == 2) ? 512 : (R * 512)];
    int blk = int(blockIdx.x);
    const void* bm = nullptr; size_t scm = 0, wsm = 0; float* ym = nullptr;
    int nom = 0; float osm = 0.0f; bool u4m = false;
    if (blk < nb0) {
        bm = b0; scm = sc0; wsm = ws0; ym = y0; nom = no0; osm = os0; u4m = u4_0;
    } else if ((blk -= nb0) < nb1) {
        bm = b1; scm = sc1; wsm = ws1; ym = y1; nom = no1; osm = os1; u4m = u4_1;
    } else if ((blk -= nb1) < nb2) {
        bm = b2; scm = sc2; wsm = ws2; ym = y2; nom = no2; osm = os2; u4m = u4_2;
    } else if ((blk -= nb2) < nb3) {
        bm = b3; scm = sc3; wsm = ws3; ym = y3; nom = no3; osm = os3; u4m = u4_3;
    } else {
        return;
    }
    if constexpr (R == 2) {
        float xsc0 = 0.0f, xsc1 = 0.0f;
        uint32_t xsu0 = 0u, xsu1 = 0u, q0_hi = 0u, q1_hi = 0u;
        inline_quant_fp32_2048_r2_half0(x, rows, sx, xsc0, xsu0, q0_hi, xsc1, xsu1, q1_hi);
        exec_c64_fw256_tile_2048_r2_2pass(u4m, bm, scm, wsm, ym, nom, osm, blk, rows, sx, xsc0, xsu0, q0_hi, xsc1, xsu1, q1_hi);
    } else {
        float xsc0 = 0.0f, xsc1 = 0.0f, xsc2 = 0.0f, xsc3 = 0.0f;
        uint32_t xsu0 = 0u, xsu1 = 0u, xsu2 = 0u, xsu3 = 0u;
        inline_quant_fp32_2048_rN_to_sx<R>(x, rows, sx, xsc0, xsu0, xsc1, xsu1, xsc2, xsu2, xsc3, xsu3);
        exec_c64_fw256_tile_2048_rN<R>(u4m, bm, scm, wsm, ym, nom, osm, blk, rows, sx, xsc0, xsu0, xsc1, xsu1, xsc2, xsu2, xsc3, xsu3);
    }
}

template <int R>
__global__ void __launch_bounds__(256, 4)
imma_mixed5_u4u8_rN_kernel(const float* __restrict__ x, int rows,
                           const void* b0, size_t sc0, size_t ws0, float* y0, int no0, int nb0, float os0, bool u4_0,
                           const void* b1, size_t sc1, size_t ws1, float* y1, int no1, int nb1, float os1, bool u4_1,
                           const void* b2, size_t sc2, size_t ws2, float* y2, int no2, int nb2, float os2, bool u4_2,
                           const void* b3, size_t sc3, size_t ws3, float* y3, int no3, int nb3, float os3, bool u4_3,
                           const void* b4, size_t sc4, size_t ws4, float* y4, int no4, int nb4, float os4, bool u4_4) {
    __shared__ uint32_t sx[(R == 2) ? 512 : (R * 512)];
    int blk = int(blockIdx.x);
    const void* bm = nullptr; size_t scm = 0, wsm = 0; float* ym = nullptr;
    int nom = 0; float osm = 0.0f; bool u4m = false;
    if (blk < nb0) {
        bm = b0; scm = sc0; wsm = ws0; ym = y0; nom = no0; osm = os0; u4m = u4_0;
    } else if ((blk -= nb0) < nb1) {
        bm = b1; scm = sc1; wsm = ws1; ym = y1; nom = no1; osm = os1; u4m = u4_1;
    } else if ((blk -= nb1) < nb2) {
        bm = b2; scm = sc2; wsm = ws2; ym = y2; nom = no2; osm = os2; u4m = u4_2;
    } else if ((blk -= nb2) < nb3) {
        bm = b3; scm = sc3; wsm = ws3; ym = y3; nom = no3; osm = os3; u4m = u4_3;
    } else if ((blk -= nb3) < nb4) {
        bm = b4; scm = sc4; wsm = ws4; ym = y4; nom = no4; osm = os4; u4m = u4_4;
    } else {
        return;
    }
    if constexpr (R == 2) {
        float xsc0 = 0.0f, xsc1 = 0.0f;
        uint32_t xsu0 = 0u, xsu1 = 0u, q0_hi = 0u, q1_hi = 0u;
        inline_quant_fp32_2048_r2_half0(x, rows, sx, xsc0, xsu0, q0_hi, xsc1, xsu1, q1_hi);
        exec_c64_fw256_tile_2048_r2_2pass(u4m, bm, scm, wsm, ym, nom, osm, blk, rows, sx, xsc0, xsu0, q0_hi, xsc1, xsu1, q1_hi);
    } else {
        float xsc0 = 0.0f, xsc1 = 0.0f, xsc2 = 0.0f, xsc3 = 0.0f;
        uint32_t xsu0 = 0u, xsu1 = 0u, xsu2 = 0u, xsu3 = 0u;
        inline_quant_fp32_2048_rN_to_sx<R>(x, rows, sx, xsc0, xsu0, xsc1, xsu1, xsc2, xsu2, xsc3, xsu3);
        exec_c64_fw256_tile_2048_rN<R>(u4m, bm, scm, wsm, ym, nom, osm, blk, rows, sx, xsc0, xsu0, xsc1, xsu1, xsc2, xsu2, xsc3, xsu3);
    }
}
#endif
"""

GOLDEN_REPACK_STYLE_B = r"""
#if defined(__MUSA_BUILD__)
template <int R>
__global__ void __launch_bounds__(256, 4)
imma_mixed3_u4u8_rN_kernel(const float* __restrict__ x, int rows,
                           const void* b0, size_t sc0, size_t ws0, float* y0, int no0, int nb0, float os0, bool u4_0,
                           const void* b1, size_t sc1, size_t ws1, float* y1, int no1, int nb1, float os1, bool u4_1,
                           const void* b2, size_t sc2, size_t ws2, float* y2, int no2, int nb2, float os2, bool u4_2) {
    __shared__ uint32_t sx[(R == 2) ? 512 : (R * 512)];
    int blk = int(blockIdx.x);
    if constexpr (R == 2) {
        float xsc0 = 0.0f, xsc1 = 0.0f;
        uint32_t xsu0 = 0u, xsu1 = 0u, q0_hi = 0u, q1_hi = 0u;
        inline_quant_fp32_2048_r2_half0(x, rows, sx, xsc0, xsu0, q0_hi, xsc1, xsu1, q1_hi);
        int lb = blk;
        const void* base = nullptr; size_t sc = 0; size_t ws = 0; float* y = nullptr;
        int no = 0; float os = 0.0f; bool is_u4 = false;
        if (lb < nb0) {
            base = b0; sc = sc0; ws = ws0; y = y0; no = no0; os = os0; is_u4 = u4_0;
        } else if (lb < nb0 + nb1) {
            lb -= nb0; base = b1; sc = sc1; ws = ws1; y = y1; no = no1; os = os1; is_u4 = u4_1;
        } else if (lb < nb0 + nb1 + nb2) {
            lb -= nb0 + nb1; base = b2; sc = sc2; ws = ws2; y = y2; no = no2; os = os2; is_u4 = u4_2;
        } else {
            return;
        }
        exec_c64_fw256_tile_2048_r2_2pass(is_u4, base, sc, ws, y, no, os, lb, rows, sx, xsc0, xsu0, q0_hi, xsc1, xsu1, q1_hi);
    } else {
        float xsc0 = 0.0f, xsc1 = 0.0f, xsc2 = 0.0f, xsc3 = 0.0f;
        uint32_t xsu0 = 0u, xsu1 = 0u, xsu2 = 0u, xsu3 = 0u;
        inline_quant_fp32_2048_rN_to_sx<R>(x, rows, sx, xsc0, xsu0, xsc1, xsu1, xsc2, xsu2, xsc3, xsu3);
        int lb = blk;
        const void* base = nullptr; size_t sc = 0; size_t ws = 0; float* y = nullptr;
        int no = 0; float os = 0.0f; bool is_u4 = false;
        if (lb < nb0) {
            base = b0; sc = sc0; ws = ws0; y = y0; no = no0; os = os0; is_u4 = u4_0;
        } else if (lb < nb0 + nb1) {
            lb -= nb0; base = b1; sc = sc1; ws = ws1; y = y1; no = no1; os = os1; is_u4 = u4_1;
        } else if (lb < nb0 + nb1 + nb2) {
            lb -= nb0 + nb1; base = b2; sc = sc2; ws = ws2; y = y2; no = no2; os = os2; is_u4 = u4_2;
        } else {
            return;
        }
        exec_c64_fw256_tile_2048_rN<R>(is_u4, base, sc, ws, y, no, os, lb, rows, sx, xsc0, xsu0, xsc1, xsu1, xsc2, xsu2, xsc3, xsu3);
    }
}

template <int R>
__global__ void __launch_bounds__(256, 4)
imma_mixed4_u4u8_rN_kernel(const float* __restrict__ x, int rows,
                           const void* b0, size_t sc0, size_t ws0, float* y0, int no0, int nb0, float os0, bool u4_0,
                           const void* b1, size_t sc1, size_t ws1, float* y1, int no1, int nb1, float os1, bool u4_1,
                           const void* b2, size_t sc2, size_t ws2, float* y2, int no2, int nb2, float os2, bool u4_2,
                           const void* b3, size_t sc3, size_t ws3, float* y3, int no3, int nb3, float os3, bool u4_3) {
    __shared__ uint32_t sx[(R == 2) ? 512 : (R * 512)];
    int blk = int(blockIdx.x);
    if constexpr (R == 2) {
        float xsc0 = 0.0f, xsc1 = 0.0f;
        uint32_t xsu0 = 0u, xsu1 = 0u, q0_hi = 0u, q1_hi = 0u;
        inline_quant_fp32_2048_r2_half0(x, rows, sx, xsc0, xsu0, q0_hi, xsc1, xsu1, q1_hi);
        const void* bm = nullptr; size_t scm = 0, wsm = 0; float* ym = nullptr;
        int nom = 0; float osm = 0.0f; bool u4m = false;
        if (blk < nb0) {
            bm = b0; scm = sc0; wsm = ws0; ym = y0; nom = no0; osm = os0; u4m = u4_0;
        } else if ((blk -= nb0) < nb1) {
            bm = b1; scm = sc1; wsm = ws1; ym = y1; nom = no1; osm = os1; u4m = u4_1;
        } else if ((blk -= nb1) < nb2) {
            bm = b2; scm = sc2; wsm = ws2; ym = y2; nom = no2; osm = os2; u4m = u4_2;
        } else if ((blk -= nb2) < nb3) {
            bm = b3; scm = sc3; wsm = ws3; ym = y3; nom = no3; osm = os3; u4m = u4_3;
        } else {
            return;
        }
        exec_c64_fw256_tile_2048_r2_2pass(u4m, bm, scm, wsm, ym, nom, osm, blk, rows, sx, xsc0, xsu0, q0_hi, xsc1, xsu1, q1_hi);
    } else {
        float xsc0 = 0.0f, xsc1 = 0.0f, xsc2 = 0.0f, xsc3 = 0.0f;
        uint32_t xsu0 = 0u, xsu1 = 0u, xsu2 = 0u, xsu3 = 0u;
        inline_quant_fp32_2048_rN_to_sx<R>(x, rows, sx, xsc0, xsu0, xsc1, xsu1, xsc2, xsu2, xsc3, xsu3);
        const void* bm = nullptr; size_t scm = 0, wsm = 0; float* ym = nullptr;
        int nom = 0; float osm = 0.0f; bool u4m = false;
        if (blk < nb0) {
            bm = b0; scm = sc0; wsm = ws0; ym = y0; nom = no0; osm = os0; u4m = u4_0;
        } else if ((blk -= nb0) < nb1) {
            bm = b1; scm = sc1; wsm = ws1; ym = y1; nom = no1; osm = os1; u4m = u4_1;
        } else if ((blk -= nb1) < nb2) {
            bm = b2; scm = sc2; wsm = ws2; ym = y2; nom = no2; osm = os2; u4m = u4_2;
        } else if ((blk -= nb2) < nb3) {
            bm = b3; scm = sc3; wsm = ws3; ym = y3; nom = no3; osm = os3; u4m = u4_3;
        } else {
            return;
        }
        exec_c64_fw256_tile_2048_rN<R>(u4m, bm, scm, wsm, ym, nom, osm, blk, rows, sx, xsc0, xsu0, xsc1, xsu1, xsc2, xsu2, xsc3, xsu3);
    }
}

template <int R>
__global__ void __launch_bounds__(256, 4)
imma_mixed5_u4u8_rN_kernel(const float* __restrict__ x, int rows,
                           const void* b0, size_t sc0, size_t ws0, float* y0, int no0, int nb0, float os0, bool u4_0,
                           const void* b1, size_t sc1, size_t ws1, float* y1, int no1, int nb1, float os1, bool u4_1,
                           const void* b2, size_t sc2, size_t ws2, float* y2, int no2, int nb2, float os2, bool u4_2,
                           const void* b3, size_t sc3, size_t ws3, float* y3, int no3, int nb3, float os3, bool u4_3,
                           const void* b4, size_t sc4, size_t ws4, float* y4, int no4, int nb4, float os4, bool u4_4) {
    __shared__ uint32_t sx[(R == 2) ? 512 : (R * 512)];
    int blk = int(blockIdx.x);
    if constexpr (R == 2) {
        float xsc0 = 0.0f, xsc1 = 0.0f;
        uint32_t xsu0 = 0u, xsu1 = 0u, q0_hi = 0u, q1_hi = 0u;
        inline_quant_fp32_2048_r2_half0(x, rows, sx, xsc0, xsu0, q0_hi, xsc1, xsu1, q1_hi);
        const void* bm = nullptr; size_t scm = 0, wsm = 0; float* ym = nullptr;
        int nom = 0; float osm = 0.0f; bool u4m = false;
        if (blk < nb0) {
            bm = b0; scm = sc0; wsm = ws0; ym = y0; nom = no0; osm = os0; u4m = u4_0;
        } else if ((blk -= nb0) < nb1) {
            bm = b1; scm = sc1; wsm = ws1; ym = y1; nom = no1; osm = os1; u4m = u4_1;
        } else if ((blk -= nb1) < nb2) {
            bm = b2; scm = sc2; wsm = ws2; ym = y2; nom = no2; osm = os2; u4m = u4_2;
        } else if ((blk -= nb2) < nb3) {
            bm = b3; scm = sc3; wsm = ws3; ym = y3; nom = no3; osm = os3; u4m = u4_3;
        } else if ((blk -= nb3) < nb4) {
            bm = b4; scm = sc4; wsm = ws4; ym = y4; nom = no4; osm = os4; u4m = u4_4;
        } else {
            return;
        }
        exec_c64_fw256_tile_2048_r2_2pass(u4m, bm, scm, wsm, ym, nom, osm, blk, rows, sx, xsc0, xsu0, q0_hi, xsc1, xsu1, q1_hi);
    } else {
        float xsc0 = 0.0f, xsc1 = 0.0f, xsc2 = 0.0f, xsc3 = 0.0f;
        uint32_t xsu0 = 0u, xsu1 = 0u, xsu2 = 0u, xsu3 = 0u;
        inline_quant_fp32_2048_rN_to_sx<R>(x, rows, sx, xsc0, xsu0, xsc1, xsu1, xsc2, xsu2, xsc3, xsu3);
        const void* bm = nullptr; size_t scm = 0, wsm = 0; float* ym = nullptr;
        int nom = 0; float osm = 0.0f; bool u4m = false;
        if (blk < nb0) {
            bm = b0; scm = sc0; wsm = ws0; ym = y0; nom = no0; osm = os0; u4m = u4_0;
        } else if ((blk -= nb0) < nb1) {
            bm = b1; scm = sc1; wsm = ws1; ym = y1; nom = no1; osm = os1; u4m = u4_1;
        } else if ((blk -= nb1) < nb2) {
            bm = b2; scm = sc2; wsm = ws2; ym = y2; nom = no2; osm = os2; u4m = u4_2;
        } else if ((blk -= nb2) < nb3) {
            bm = b3; scm = sc3; wsm = ws3; ym = y3; nom = no3; osm = os3; u4m = u4_3;
        } else if ((blk -= nb3) < nb4) {
            bm = b4; scm = sc4; wsm = ws4; ym = y4; nom = no4; osm = os4; u4m = u4_4;
        } else {
            return;
        }
        exec_c64_fw256_tile_2048_rN<R>(u4m, bm, scm, wsm, ym, nom, osm, blk, rows, sx, xsc0, xsu0, xsc1, xsu1, xsc2, xsu2, xsc3, xsu3);
    }
}
#endif
"""


def audit_all_m6d(seams_src: str, repack_src: str) -> list[str]:
    return (
        audit_r1_packed_stage0(seams_src)
        + audit_r2_b2_split_draft(seams_src)
        + audit_r3_mixed_single_exec(repack_src)
    )


# =============================================================================
# 6. UnitTest Suite (Table-Driven CCT + Counterexamples + Meta-QA + Live Repo)
# =============================================================================

class TestWaveM6DPackedHCAndMixed4VGPR(unittest.TestCase):

    def test_01_r1_packed_stage0_0ulp_dirty_memory_cct_and_counterexamples(self) -> None:
        """Algorithm-G CCT: (tot_rows x streams x embed_scale x input_scaled x regime) 0-ULP + 5 CEs."""
        e_row = 32  # Representative width (multiple of 8/16, exact bit parity invariant to e_row)
        # Compact high-risk CCT table covering full combinations of error-prone interactions
        cct_rows: list[tuple[str, int, int, float, bool, str]] = [
            # id, tot_rows, streams, embed_scale, input_scaled, regime
            ("P01_b2_hc4_s1_raw",         2, 4, 1.0,     False, "normal"),
            ("P02_b4_hc4_s45_raw",        4, 4, 45.2548, False, "normal"),
            ("P03_b4_hc4_s45_prescaled",  4, 4, 45.2548, True,  "normal"),
            ("P04_b8_hc4_s45_subnorm",    8, 4, 45.2548, False, "neg_zero_subnormal"),
            ("P05_b8_hc4_s1_extreme",     8, 4, 1.0,     True,  "extreme_fp32"),
            ("P06_b6_hc4_s45_mixed",      6, 4, 45.2548, False, "neg_zero_subnormal"),
            ("P07_b1_hc4_s45_edge",       1, 4, 45.2548, False, "normal"),
            ("P08_b1_hc1_s1_degenerate",  1, 1, 1.0,     False, "normal"),
            ("P09_b2_hc1_s45_raw",        2, 1, 45.2548, False, "normal"),
            ("P10_b6_hc1_s45_prescaled",  6, 1, 45.2548, True,  "extreme_fp32"),
            ("P11_b8_hc4_s45_prescaled",  8, 4, 45.2548, True,  "neg_zero_subnormal"),
            ("P12_b4_hc4_s1_subnorm",     4, 4, 1.0,     False, "neg_zero_subnormal"),
        ]
        for cid, tot_rows, streams, esc, in_scaled, regime in cct_rows:
            with self.subTest(case=cid):
                # Reference = window_stage0 (exact same bit semantics)
                ref_bits, ref_can = simulate_stage0_staging(
                    tot_rows, streams, e_row, esc, in_scaled, regime, fault="none"
                )
                self.assertNotIn(DIRTY_NAN_BITS, ref_bits, f"{cid}: dirty qNaN leaked into payload")
                self.assertTrue(all(c == CANARY_BITS for c in ref_can), f"{cid}: tail canary smashed")
                # Check all streams within each row are bit-identical to stream 0
                r_row = streams * e_row
                for r in range(tot_rows):
                    s0 = ref_bits[r * r_row : r * r_row + e_row]
                    for h in range(1, streams):
                        sh = ref_bits[r * r_row + h * e_row : r * r_row + (h + 1) * e_row]
                        self.assertEqual(sh, s0, f"{cid}: row={r} stream={h} != stream 0")

        # 5 Constructive Adversarial Counterexamples proving every bug mode is caught loudly!
        # CE1: Legacy bug (omit memcpy) -> streams 1..3 remain 0x7FC01234 dirty memory (first_diff=1!)
        ce1_bits, ce1_can = simulate_stage0_staging(4, 4, e_row, 45.2548, False, "normal", fault="omit_memcpy")
        self.assertTrue(all(c == CANARY_BITS for c in ce1_can))
        dirty_s0 = sum(1 for r in range(4) for k in range(e_row) if ce1_bits[r * 4 * e_row + k] == DIRTY_NAN_BITS)
        dirty_s13 = sum(
            1
            for r in range(4)
            for h in range(1, 4)
            for k in range(e_row)
            if ce1_bits[r * 4 * e_row + h * e_row + k] == DIRTY_NAN_BITS
        )
        self.assertEqual(dirty_s0, 0)
        self.assertEqual(dirty_s13, 4 * 3 * e_row, "CE1: legacy bug leaves 100% of streams 1..3 dirty!")

        # CE2: Wrong stride `r_row` instead of `e_row` -> leaves stream 1..3 dirty AND smashes tail canary!
        ce2_bits, ce2_can = simulate_stage0_staging(4, 4, e_row, 1.0, False, "normal", fault="wrong_stride_rrow")
        self.assertIn(DIRTY_NAN_BITS, ce2_bits, "CE2: wrong stride r_row fails to populate stream 1..3")
        self.assertFalse(all(c == CANARY_BITS for c in ce2_can), "CE2: wrong stride r_row must smash tail canary")

        # CE3: Scaling after memcpy -> stream 0 scaled, streams 1..3 left unscaled!
        ce3_ref, _ = simulate_stage0_staging(2, 4, e_row, 45.2548, False, "normal", fault="none")
        ce3_bug, _ = simulate_stage0_staging(2, 4, e_row, 45.2548, False, "normal", fault="scale_after_memcpy")
        self.assertEqual(ce3_bug[:e_row], ce3_ref[:e_row])
        self.assertNotEqual(ce3_bug[e_row : 2 * e_row], ce3_ref[e_row : 2 * e_row], "CE3: stream 1 missed scale!")

        # CE4: Unconditional double-scaling when e0->input already scaled!
        ce4_ref, _ = simulate_stage0_staging(2, 4, e_row, 45.2548, True, "normal", fault="none")
        ce4_bug, _ = simulate_stage0_staging(2, 4, e_row, 45.2548, True, "normal", fault="double_scale")
        self.assertNotEqual(ce4_bug, ce4_ref, "CE4: unconditional scaling corrupts prescaled embeddings!")

        # CE5: Missing `* sizeof(float)` -> 75% of streams 1..3 stay dirty!
        ce5_bits, _ = simulate_stage0_staging(2, 4, e_row, 1.0, False, "normal", fault="truncated_bytes")
        self.assertIn(DIRTY_NAN_BITS, ce5_bits[e_row : 4 * e_row], "CE5: missing sizeof(float) leaves dirty tail!")

    def test_02_r3_mixed_blk_mapping_cct_equivalence(self) -> None:
        """Algorithm-G CCT: Single-call selection parity across count in {3,4,5} x layouts x boundary/OOB blks."""
        total_witnesses = 0
        for style_name, src in (("StyleA_TopSelect", GOLDEN_REPACK_STYLE_A), ("StyleB_PerBranchSelect", GOLDEN_REPACK_STYLE_B)):
            errs = audit_r3_mixed_single_exec(src)
            self.assertEqual(errs, [], f"{style_name} failed R3 audit: {errs}")
            for count, layouts in MIXED_CCT_LAYOUTS.items():
                for _, nbs in layouts:
                    total_witnesses += len(_witness_blks_for_layout(nbs))
        self.assertGreaterEqual(total_witnesses, 120)

    def test_03_meta_qa_two_golden_styles_zero_false_positives(self) -> None:
        """Closed-loop Meta-QA: 2 distinct Golden styles MUST yield 0 False Positives."""
        for label, s_src, r_src in (
            ("GoldenStyleA", GOLDEN_SEAMS_STYLE_A, GOLDEN_REPACK_STYLE_A),
            ("GoldenStyleB", GOLDEN_SEAMS_STYLE_B, GOLDEN_REPACK_STYLE_B),
        ):
            with self.subTest(golden=label):
                errs = audit_all_m6d(s_src, r_src)
                self.assertEqual(errs, [], f"{label} produced false positive(s): {errs}")

    def test_04_meta_qa_18_single_point_mutants_100pct_killed(self) -> None:
        """Closed-loop Meta-QA: 18 single-point source mutants MUST be 100% killed with expected rule IDs."""
        mutants: list[tuple[str, str, str, str, str]] = [
            # (id, target_file, old_snip, new_snip, expected_rule_prefix)
            # --- R1 Mutants (7) ---
            (
                "M01_R1_OMIT_HC_MEMCPY",
                "seams",
                "for (int h = 1; h < e0->streams(); ++h) {\n            std::memcpy(dst + size_t(h) * e_row, dst, e_row * sizeof(float));\n        }",
                "",
                "R1_2_MISSING_HC_STREAM_LOOP",
            ),
            (
                "M02_R1_OMIT_EMBED_SCALE",
                "seams",
                "const float scale = e0->embed_scale();",
                "const float scale = 1.0f;",
                "R1_1_MISSING_EMBED_SCALE",
            ),
            (
                "M03_R1_UNCONDITIONAL_SCALE",
                "seams",
                "if (!e0->input(flat_toks[size_t(r)], rows[size_t(r)].pos, dst) && scale != 1.f) {",
                "e0->input(flat_toks[size_t(r)], rows[size_t(r)].pos, dst);\n        if (scale != 1.f) {",
                "R1_1_UNCONDITIONAL_OR_MISSING_SCALE_GUARD",
            ),
            (
                "M04_R1_WRONG_STRIDE_RROW",
                "seams",
                "std::memcpy(dst + size_t(h) * e_row, dst, e_row * sizeof(float));",
                "std::memcpy(dst + size_t(h) * r_row, dst, e_row * sizeof(float));",
                "R1_2_WRONG_STRIDE_RROW",
            ),
            (
                "M05_R1_TRUNCATED_BYTES",
                "seams",
                "std::memcpy(dst + size_t(h) * e_row, dst, e_row * sizeof(float));",
                "std::memcpy(dst + size_t(h) * e_row, dst, e_row);",
                "R1_2_BAD_MEMCPY_SIZE",
            ),
            (
                "M06_R1_SCALE_AFTER_MEMCPY",
                "seams",
                "if (!e0->input(flat_toks[size_t(r)], rows[size_t(r)].pos, dst) && scale != 1.f) {\n"
                "            for (size_t k = 0; k < e_row; ++k) dst[k] *= scale;\n"
                "        }\n"
                "        for (int h = 1; h < e0->streams(); ++h) {\n"
                "            std::memcpy(dst + size_t(h) * e_row, dst, e_row * sizeof(float));\n"
                "        }",
                "const bool _in = e0->input(flat_toks[size_t(r)], rows[size_t(r)].pos, dst);\n"
                "        for (int h = 1; h < e0->streams(); ++h) {\n"
                "            std::memcpy(dst + size_t(h) * e_row, dst, e_row * sizeof(float));\n"
                "        }\n"
                "        if (!_in && scale != 1.f) {\n"
                "            for (size_t k = 0; k < e_row; ++k) dst[k] *= scale;\n"
                "        }",
                "R1_1_SCALE_AFTER_MEMCPY",
            ),
            (
                "M07_R1_BAD_STREAM_LOOP_START2",
                "seams",
                "for (int h = 1; h < e0->streams(); ++h)",
                "for (int h = 2; h < e0->streams(); ++h)",
                "R1_2_MISSING_HC_STREAM_LOOP",
            ),
            # --- R2 Mutants (5) ---
            (
                "M08_R2_STILL_DEFAULT_ON",
                "seams",
                "return v && v[0] == '1';",
                "return !(v && v[0] == '0');",
                "R2_1_ENV_DEFAULT_MISMATCH",
            ),
            (
                "M09_R2_NONZERO_TRUTHY",
                "seams",
                "return v && v[0] == '1';",
                "return v && v[0] != '0';",
                "R2_1_ENV_DEFAULT_MISMATCH",
            ),
            (
                "M10_R2_HARDCODED_FALSE_DEAD_OPTIN",
                "seams",
                "return v && v[0] == '1';",
                "return false;",
                "R2_1_ENV_DEFAULT_MISMATCH",
            ),
            (
                "M11_R2_DAG_KEEP0_AFTER_LAUNCH",
                "seams",
                "keep_gpu0(cur, kept_cur);\n"
                "            struct B2LmHeadWaitGuard {\n"
                "                bool armed = false;\n"
                "                void* st1 = nullptr;\n"
                "                ~B2LmHeadWaitGuard() {\n"
                "                    if (armed) gm::sym_lmhead_abort_gpu0_wait(st1);\n"
                "                }\n"
                "            } wait_guard{false, st1};\n"
                "            if (want_next_cur && b2_split_b > 0 && can_guess_next(sl_cur, pos_after)) {\n"
                "                wait_guard.armed = gm::sym_lmhead_launch_gpu0(1, dr, e1->output_.scale, st0, b2_split_b);\n"
                "            }",
                "struct B2LmHeadWaitGuard {\n"
                "                bool armed = false;\n"
                "                void* st1 = nullptr;\n"
                "                ~B2LmHeadWaitGuard() {\n"
                "                    if (armed) gm::sym_lmhead_abort_gpu0_wait(st1);\n"
                "                }\n"
                "            } wait_guard{false, st1};\n"
                "            if (want_next_cur && b2_split_b > 0 && can_guess_next(sl_cur, pos_after)) {\n"
                "                wait_guard.armed = gm::sym_lmhead_launch_gpu0(1, dr, e1->output_.scale, st0, b2_split_b);\n"
                "            }\n"
                "            keep_gpu0(cur, kept_cur);",
                "R2_2_DAG_ORDER_VIOLATION",
            ),
            (
                "M12_R2_DROP_POST_DRAFT_ABORT",
                "seams",
                "if (wait_guard.armed) {\n                gm::sym_lmhead_abort_gpu0_wait(st1);\n                wait_guard.armed = false;\n            }",
                "",
                "R2_2_INCOMPLETE_ABORT_COVERAGE",
            ),
            # --- R3 Mutants (6) ---
            (
                "M13_R3_MIXED4_KEEP_MULTI_R2_CALLS",
                "repack",
                "exec_c64_fw256_tile_2048_r2_2pass(u4m, bm, scm, wsm, ym, nom, osm, blk, rows, sx, xsc0, xsu0, q0_hi, xsc1, xsu1, q1_hi);",
                "if (u4m) exec_c64_fw256_tile_2048_r2_2pass(true, bm, scm, wsm, ym, nom, osm, blk, rows, sx, xsc0, xsu0, q0_hi, xsc1, xsu1, q1_hi);\n"
                "        else exec_c64_fw256_tile_2048_r2_2pass(false, bm, scm, wsm, ym, nom, osm, blk, rows, sx, xsc0, xsu0, q0_hi, xsc1, xsu1, q1_hi);",
                "R3_1_R2_MULTI_INLINE",
            ),
            (
                "M14_R3_MIXED5_KEEP_MULTI_R4_CALLS",
                "repack",
                "exec_c64_fw256_tile_2048_rN<R>(u4m, bm, scm, wsm, ym, nom, osm, blk, rows, sx, xsc0, xsu0, xsc1, xsu1, xsc2, xsu2, xsc3, xsu3);",
                "if (u4m) exec_c64_fw256_tile_2048_rN<R>(true, bm, scm, wsm, ym, nom, osm, blk, rows, sx, xsc0, xsu0, xsc1, xsu1, xsc2, xsu2, xsc3, xsu3);\n"
                "        else exec_c64_fw256_tile_2048_rN<R>(false, bm, scm, wsm, ym, nom, osm, blk, rows, sx, xsc0, xsu0, xsc1, xsu1, xsc2, xsu2, xsc3, xsu3);",
                "R3_1_R4_MULTI_INLINE",
            ),
            (
                "M15_R3_MIXED3_MISSING_OOB_RETURN",
                "repack",
                "} else if ((blk -= nb1) < nb2) {\n        bm = b2; scm = sc2; wsm = ws2; ym = y2; nom = no2; osm = os2; u4m = u4_2;\n    } else {\n        return;\n    }",
                "} else if ((blk -= nb1) < nb2) {\n        bm = b2; scm = sc2; wsm = ws2; ym = y2; nom = no2; osm = os2; u4m = u4_2;\n    }",
                "R3_1_MISSING_OOB_RETURN",
            ),
            (
                "M16_R3_MIXED4_COPY_PASTE_WRONG_PARAM",
                "repack",
                "bm = b3; scm = sc3; wsm = ws3; ym = y3; nom = no3; osm = os3; u4m = u4_3;",
                "bm = b3; scm = sc3; wsm = ws3; ym = y2; nom = no3; osm = os3; u4m = u4_3;",
                "R3_2_SELECTION_MISMATCH",
            ),
            (
                "M17_R3_MIXED5_MISSING_BLK_SUB",
                "repack",
                "} else if ((blk -= nb3) < nb4) {",
                "} else if (blk < nb4) {",
                "R3_2_SELECTION_MISMATCH",
            ),
            (
                "M18_R3_MIXED4_STACK_ARRAY_LMEM",
                "repack",
                "const void* bm = nullptr; size_t scm = 0, wsm = 0; float* ym = nullptr;",
                "const void* bs_arr[4] = {b0, b1, b2, b3}; const void* bm = bs_arr[0]; size_t scm = 0, wsm = 0; float* ym = nullptr;",
                "R3_LMEM_STACK_ARRAY",
            ),
        ]
        self.assertGreaterEqual(len(mutants), 18)

        for mid, target, old_s, new_s, expected_prefix in mutants:
            with self.subTest(mutant=mid):
                if target == "seams":
                    self.assertIn(old_s, GOLDEN_SEAMS_STYLE_A, f"{mid}: anchor missing in Golden seams")
                    mut_s = GOLDEN_SEAMS_STYLE_A.replace(old_s, new_s, 1)
                    errs = audit_all_m6d(mut_s, GOLDEN_REPACK_STYLE_A)
                else:
                    self.assertIn(old_s, GOLDEN_REPACK_STYLE_A, f"{mid}: anchor missing in Golden repack")
                    mut_r = GOLDEN_REPACK_STYLE_A.replace(old_s, new_s, 1)
                    errs = audit_all_m6d(GOLDEN_SEAMS_STYLE_A, mut_r)
                self.assertTrue(
                    any(e.startswith(expected_prefix) for e in errs),
                    f"{mid} NOT killed with expected prefix `{expected_prefix}`; got errs={errs}",
                )

    def test_05_live_repo_wave_m6d_contract_audit(self) -> None:
        """Audit LIVE repository `seams.cpp` and `imma_repack.hip` against all Wave M6-D contracts."""
        seams_src = SEAMS_CPP.read_text(encoding="utf-8")
        repack_src = REPACK_HIP.read_text(encoding="utf-8")
        errs = audit_all_m6d(seams_src, repack_src)
        if errs:
            self.fail(
                f"Wave M6-D Live Repo Contract Audit FAILED ({len(errs)} defect(s)):\n  - "
                + "\n  - ".join(errs)
            )


if __name__ == "__main__":
    unittest.main(verbosity=2)
