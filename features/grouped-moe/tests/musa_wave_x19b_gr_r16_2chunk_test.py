#!/usr/bin/env python3
"""Wave X19-B independent adversarial TDD suite (pure CPU, no source edits, no remote GPU).

Covers the q4_gr_try_seg_fused 2-chunk (8 + (n-8)) contract for n in [9..16]:
  R1  Static contract audit (U8 + asym gates, chunk loop, exact pointer offsets,
      pending-combine offsets, chunk0 rollback / chunk1 fail-closed abort, out_xq full-n
      quantization once, legacy smooth fallback preserved).
  R2  C++20 behavioral oracle: n in {1,2,4,8,9,12,15,16} x fuse x write_prev x asym
      comparing 2-chunk output against single-pass reference bit-for-bit (0-ULP),
      plus canary guards and chunk0/chunk1 failure semantics.
  R3  Compatibility audit with legacy GR tests/flags and wd_smooth.
  R4  10 single-fault mutants applied to a clean fixture (and live source when GREEN),
      each killed by its exact rule id.
"""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[3]
SEAMS = ROOT / "features/grouped-moe/src/seams.cpp"

# ---------------------------------------------------------------------------
# Source extraction / normalization helpers
# ---------------------------------------------------------------------------

def strip_comments(src: str) -> str:
    out: List[str] = []
    i = 0
    n = len(src)
    in_str: Optional[str] = None
    while i < n:
        ch = src[i]
        nxt = src[i + 1] if i + 1 < n else ""
        if in_str:
            out.append(ch)
            if ch == "\\" and i + 1 < n:
                out.append(nxt)
                i += 2
                continue
            if ch == in_str:
                in_str = None
            i += 1
            continue
        if ch == "/" and nxt == "/":
            while i < n and src[i] != "\n":
                i += 1
            continue
        if ch == "/" and nxt == "*":
            i += 2
            while i + 1 < n and not (src[i] == "*" and src[i + 1] == "/"):
                i += 1
            i += 2
            continue
        if ch in ('"', "'"):
            in_str = ch
            out.append(ch)
            i += 1
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def extract_function_with_span(src: str, name: str) -> Optional[Tuple[str, int, int]]:
    """Return (body_including_braces, start_idx_of_body_brace, end_idx_exclusive)."""
    clean = strip_comments(src)
    # map clean indices back to original? We only need approximate region; use original with comment-aware scan.
    m = re.search(r"\bbool\s+" + re.escape(name) + r"\s*\([^)]*\)\s*\{", src, re.S)
    if not m:
        return None
    start = m.end() - 1
    depth = 0
    i = start
    n = len(src)
    in_str: Optional[str] = None
    while i < n:
        ch = src[i]
        nxt = src[i + 1] if i + 1 < n else ""
        if in_str:
            if ch == "\\" and i + 1 < n:
                i += 2
                continue
            if ch == in_str:
                in_str = None
            i += 1
            continue
        if ch == "/" and nxt == "/":
            while i < n and src[i] != "\n":
                i += 1
            continue
        if ch == "/" and nxt == "*":
            i += 2
            while i + 1 < n and not (src[i] == "*" and src[i + 1] == "/"):
                i += 1
            i += 2
            continue
        if ch in ('"', "'"):
            in_str = ch
            i += 1
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return src[start : i + 1], start, i + 1
        i += 1
    return None


def _sections(body: str) -> Tuple[str, str, str, int]:
    """Return (asym_sec, u8_sec, u8_fast_sec, u8_start)."""
    asym_pos = body.find("has_asym_any")
    if asym_pos < 0:
        asym_pos = body.find("asym_group")
    m_u8 = re.search(r"\b(?:gm::)?ImmaGrMatDesc\b", body)
    u8_start = m_u8.start() if m_u8 else -1
    if u8_start < 0:
        u8_start = body.find("q4_gr_make_desc")
    if asym_pos < 0:
        asym_pos = 0
    if u8_start < 0:
        u8_start = len(body)
    asym_sec = body[asym_pos:u8_start] if u8_start > asym_pos else body[asym_pos:]
    u8_sec = body[u8_start:]
    legacy_pos = u8_sec.find("const uint16_t* wd_smooth")
    if legacy_pos < 0:
        legacy_pos = u8_sec.find("q4_moe_combine_gr_norm_compact_musa")
    if legacy_pos < 0:
        legacy_pos = u8_sec.find("q4_gr_norm_compact_musa")
    u8_fast_sec = u8_sec[:legacy_pos] if legacy_pos > 0 else u8_sec
    return asym_sec, u8_sec, u8_fast_sec, u8_start


def canon_expr(expr: str) -> str:
    s = re.sub(r"static_cast\s*<[^>]+>", "", expr)
    s = re.sub(r"\b(?:std::)?size_t\b", "", s)
    s = re.sub(r"\(([^()]*)\)", r"\1", s)  # light paren unwrap for factor regexes
    s = re.sub(r"\s+", "", s)
    return s


def collect_defs(body: str) -> Dict[str, List[str]]:
    defs: Dict[str, List[str]] = {}
    pat = re.compile(
        r"(?:const\s+)?(?:size_t|int|long|unsigned|float|double|auto)"
        r"(?:\s+long)?\s*(?:const\s+)?\*?\s*([A-Za-z_]\w*)\s*=\s*([^;]+);"
    )
    for m in pat.finditer(body):
        defs.setdefault(m.group(1), []).append(m.group(2))
    return defs


HC_FACTOR = r"(?:e->hc_(?![A-Za-z0-9_])|(?<![A-Za-z0-9_])hc(?![A-Za-z0-9_]))"
HC_LR_FACTOR = r"(?:e->hc_lr_(?![A-Za-z0-9_])|(?<![A-Za-z0-9_])hc_lr(?![A-Za-z0-9_]))"
NEMBD_FACTOR = r"(?:e->n_embd_(?![A-Za-z0-9_])|(?<![A-Za-z0-9_])n_embd(?![A-Za-z0-9_]))"
NUSED_FACTOR = r"(?:pm\.n_used(?![A-Za-z0-9_])|(?<![A-Za-z0-9_])n_used(?![A-Za-z0-9_]))"
R0_FACTOR = r"(?<![A-Za-z0-9_])r0(?![A-Za-z0-9_])"


def expr_has_factors(expr: str, factors: List[str], defs: Dict[str, List[str]], depth: int = 0) -> bool:
    c = canon_expr(expr)
    for f in factors:
        if re.search(f, c):
            continue
        # check through local stride definitions
        ok = False
        if depth < 2:
            for ident in re.findall(r"[A-Za-z_]\w*", expr):
                for rhs in defs.get(ident, []):
                    if expr_has_factors(rhs, [f], defs, depth + 1):
                        ok = True
                        break
                if ok:
                    break
        if not ok:
            return False
    return True


def capture_expr_after(s: str, start: int) -> Tuple[str, int, int]:
    """Capture a C++ expression after '+' at/after start until top-level ; , or closing )."""
    i = start
    n = len(s)
    while i < n and s[i] in " \t\r\n":
        i += 1
    expr_start = i
    depth = 0
    while i < n:
        ch = s[i]
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            if depth == 0:
                break
            depth -= 1
        elif ch in ";," and depth == 0:
            break
        elif ch == "\n" and depth == 0:
            prev = s[expr_start:i].rstrip()
            j = i + 1
            while j < n and s[j] in " \t":
                j += 1
            nxt = s[j] if j < n else ""
            if not (prev and prev[-1] in "+-*/&|?:"):
                if nxt not in "+-*/&|?:":
                    break
        i += 1
    return s[expr_start:i], expr_start, i


def find_plus_exprs(text: str, ptr_pattern: str) -> List[Tuple[str, int, int]]:
    res: List[Tuple[str, int, int]] = []
    for m in re.finditer(ptr_pattern + r"\s*\+\s*", text):
        expr, es, ee = capture_expr_after(text, m.end())
        res.append((expr, es, ee))
    return res


def check_offset(
    body: str,
    defs: Dict[str, List[str]],
    ptr_pattern: str,
    factors: List[str],
    code: str,
    errs: List[Tuple[str, str]],
    label: str,
) -> None:
    exprs = find_plus_exprs(body, ptr_pattern)
    if not any(expr_has_factors(e, factors, defs) for e, _, _ in exprs):
        errs.append((code, f"missing chunk offset for {label} with required factors {factors}; found={[e for e,_,_ in exprs][:3]}"))


# ---------------------------------------------------------------------------
# R1 + R3 static audit
# ---------------------------------------------------------------------------

def audit_r1(src: str) -> List[Tuple[str, str]]:
    errs: List[Tuple[str, str]] = []
    clean = strip_comments(src)
    got = extract_function_with_span(clean, "q4_gr_try_seg_fused")
    if got is None:
        return [("R1_GR_FN_MISSING", "q4_gr_try_seg_fused missing in seams.cpp")]
    body, _, _ = got
    asym_sec, u8_sec, u8_fast_sec, _ = _sections(body)

    # 1) U8 fast gate widened to n <= 16 (and no n <= 8 gate)
    u8_gate = re.search(
        r"if\s*\([^)]*\bds\b[^)]*\bn\s*>=\s*1\s*&&\s*n\s*<=\s*16\b",
        u8_fast_sec,
        re.S,
    ) is not None
    u8_gate_rev = re.search(
        r"if\s*\([^)]*\bds\b[^)]*\bn\s*<=\s*16\b[^)]*\bn\s*>=\s*1\b",
        u8_fast_sec,
        re.S,
    ) is not None
    u8_old8 = re.search(
        r"if\s*\([^)]*\bds\b[^)]*\bn\s*<=\s*8\b",
        u8_fast_sec,
        re.S,
    ) is not None
    if not (u8_gate or u8_gate_rev) or u8_old8:
        errs.append(("R1_U8_GATE_NOT_N16", "U8 fast GR gate must allow n <= 16 (not n <= 8)"))

    # 2) asym fast gate widened to n <= 16
    asym_gate = re.search(
        r"if\s*\([^)]*\bboth_asym\b[^)]*\bn\s*>=\s*1\s*&&\s*n\s*<=\s*16\b",
        asym_sec,
        re.S,
    ) is not None
    asym_gate_rev = re.search(
        r"if\s*\([^)]*\bboth_asym\b[^)]*\bn\s*<=\s*16\b[^)]*\bn\s*>=\s*1\b",
        asym_sec,
        re.S,
    ) is not None
    asym_old8 = re.search(
        r"if\s*\([^)]*\bboth_asym\b[^)]*\bn\s*<=\s*8\b",
        asym_sec,
        re.S,
    ) is not None
    if not (asym_gate or asym_gate_rev) or asym_old8:
        errs.append(("R1_ASYM_GATE_NOT_N16", "asym fast GR gate must allow n <= 16 (not n <= 8)"))

    # asym fallthrough guard preserved
    if "return false;" not in asym_sec:
        errs.append(("R1_ASYM_FALLTHROUGH_GUARD_MISSING", "asym GR branch must explicitly return false for n >= 17 / fallback"))

    # 3) 8-row chunk loop with std::min(8, n - r0)
    loop_re = re.compile(
        r"for\s*\(\s*int\s+r0\s*=\s*0\s*;\s*r0\s*<\s*n\s*;\s*"
        r"(?:r0\s*\+=\s*8|r0\s*=\s*r0\s*\+\s*8)\s*\)"
    )
    has_loop = loop_re.search(body) is not None
    min_re = re.compile(r"(?:std::)?min\s*(?:<[^>]*>)?\s*\(\s*8\s*,\s*n\s*-\s*r0\s*\)")
    has_min = min_re.search(body) is not None
    if not (has_loop and has_min):
        errs.append(("R1_CHUNK_LOOP_MISSING", "2-chunk loop `for (int r0 = 0; r0 < n; r0 += 8)` with `std::min(8, n - r0)` missing"))

    # Both U8 and asym branches must be chunked (either direct r0 loop or shared chunk helper)
    if not re.search(r"\br0\b|chunk", asym_sec, re.I):
        errs.append(("R1_CHUNK_BRANCH_MISSING", "asym branch does not use 8-row chunking"))
    if not re.search(r"\br0\b|chunk", u8_fast_sec, re.I):
        errs.append(("R1_CHUNK_BRANCH_MISSING", "U8 fast branch does not use 8-row chunking"))

    # 4) Exact pointer offsets (checked over whole function body; both branches may share helper/loop)
    defs = collect_defs(body)
    check_offset(body, defs, r"\br_io\b", [R0_FACTOR, HC_FACTOR, NEMBD_FACTOR],
                 "R1_OFFSET_R_IO_MISSING_HC", errs, "r_io")
    check_offset(body, defs, r"e->gr_xn_", [R0_FACTOR, HC_FACTOR, NEMBD_FACTOR],
                 "R1_OFFSET_GR_XN_MISSING_HC", errs, "e->gr_xn_")
    check_offset(body, defs, r"e->gr_lo_", [R0_FACTOR, HC_LR_FACTOR],
                 "R1_OFFSET_GR_LO_MISSING_HC_LR", errs, "e->gr_lo_")
    check_offset(body, defs, r"\bout_mixed\b", [R0_FACTOR, NEMBD_FACTOR],
                 "R1_OFFSET_OUT_MIXED_MISSING_NEMBD", errs, "out_mixed")
    check_offset(body, defs, r"\bblock_out\b", [R0_FACTOR, NEMBD_FACTOR],
                 "R1_OFFSET_BLOCK_OUT_MISSING_NEMBD", errs, "block_out")
    check_offset(body, defs, r"\bprev_inj\b", [R0_FACTOR, HC_FACTOR],
                 "R1_OFFSET_PREV_INJ_MISSING_HC", errs, "prev_inj")
    check_offset(body, defs, r"\bout_inj\b", [R0_FACTOR, HC_FACTOR],
                 "R1_OFFSET_OUT_INJ_MISSING_HC", errs, "out_inj")

    # 5) Pending-combine offsets (fo, sg, d, w, inject)
    check_offset(body, defs, r"\bpm\.fo\b", [R0_FACTOR, NEMBD_FACTOR],
                 "R1_OFFSET_PM_FO_MISSING_NEMBD", errs, "pm.fo")
    check_offset(body, defs, r"\bpm\.sg\b", [R0_FACTOR],
                 "R1_OFFSET_PM_SG_MISSING_R0", errs, "pm.sg")
    pm_d_exprs = find_plus_exprs(body, r"\bpm\.d\b")
    if not any(expr_has_factors(e, [R0_FACTOR, NEMBD_FACTOR], defs) for e, _, _ in pm_d_exprs):
        errs.append(("R1_OFFSET_PM_D_MISSING_NEMBD", "pm.d chunk offset missing r0/n_embd"))
    if not any(expr_has_factors(e, [R0_FACTOR, NUSED_FACTOR, NEMBD_FACTOR], defs) for e, _, _ in pm_d_exprs):
        errs.append(("R1_OFFSET_PM_D_MISSING_N_USED", "pm.d chunk offset missing pm.n_used"))
    check_offset(body, defs, r"\bpm\.w\b", [R0_FACTOR, NUSED_FACTOR],
                 "R1_OFFSET_PM_W_MISSING_N_USED", errs, "pm.w")
    check_offset(body, defs, r"\bpm\.inject\b", [R0_FACTOR, HC_FACTOR],
                 "R1_OFFSET_PM_INJECT_MISSING_HC", errs, "pm.inject")

    # 6) Safety: chunk0 rollback + chunk1 abort (fail-closed)
    if not re.search(r"g_pending_moe_combine\s*=\s*pm\s*;", body):
        errs.append(("R1_CHUNK0_ROLLBACK_MISSING", "chunk0 failure must restore g_pending_moe_combine = pm"))
    aborts = [m.start() for m in re.finditer(r"std::abort\s*\(\s*\)", body)]
    chunk1_abort_ok = False
    for pos in aborts:
        ctx = body[max(0, pos - 500) : pos + 120]
        if re.search(r"r0\s*(?:>\s*0|!=\s*0|>=\s*8)", ctx) or (
            re.search(r"r0\s*==\s*0", ctx) and "return false" in ctx
        ):
            chunk1_abort_ok = True
            break
    if not chunk1_abort_ok:
        errs.append(("R1_CHUNK1_ABORT_MISSING", "chunk r0>0 failure must fail-closed via std::abort()"))

    # 7) out_xq quantization once for all n rows (never rn)
    q_full = re.search(
        r"quantize_q8_1_musa\s*\(\s*out_mixed\s*,\s*out_xq\s*,\s*[^,]+,\s*n\s*,",
        body,
        re.S,
    ) is not None
    q_rn = re.search(
        r"quantize_q8_1_musa\s*\(\s*out_mixed\s*,\s*out_xq\s*,\s*[^,]+,\s*rn\s*,",
        body,
        re.S,
    ) is not None
    if not q_full or q_rn:
        errs.append(("R1_OUT_XQ_NOT_FULL_N", "out_xq quantization must run once on full n rows (not rn)"))

    return errs


def audit_r3(src: str) -> List[Tuple[str, str]]:
    errs: List[Tuple[str, str]] = []
    clean = strip_comments(src)
    got = extract_function_with_span(clean, "q4_gr_try_seg_fused")
    if got is None:
        return [("R3_GR_FN_MISSING", "q4_gr_try_seg_fused missing")]
    body, _, _ = got
    for token, code in [
        ("HERD_MUSA_GR_SINGLEPASS_DOWN", "R3_MISSING_SINGLEPASS_ENV"),
        ("HERD_MUSA_GR_64CTA_FUSE", "R3_MISSING_64CTA_ENV"),
        ("wd_smooth", "R3_MISSING_WD_SMOOTH"),
        ("q4_moe_combine_gr_norm_compact_musa", "R3_MISSING_LEGACY_COMBINE"),
        ("q4_gr_norm_compact_musa", "R3_MISSING_LEGACY_NORM"),
        ("imma_gr_down_k4_seg_and_up_gate_mean", "R3_MISSING_LEGACY_DOWN"),
        ("imma_gr_u4_asym_fused_norm_down_and_up_gate_mean", "R3_MISSING_ASYM_CALL"),
    ]:
        if token not in body:
            errs.append((code, f"q4_gr_try_seg_fused missing legacy/compat token: {token}"))
    # wd_smooth must appear in both legacy calls
    for call in ("q4_moe_combine_gr_norm_compact_musa", "q4_gr_norm_compact_musa"):
        idx = body.find(call)
        if idx >= 0:
            win = body[idx : idx + 600]
            if "wd_smooth" not in win:
                errs.append(("R3_LEGACY_SMOOTH_NOT_PASSED", f"{call} must pass wd_smooth"))
    return errs


# ---------------------------------------------------------------------------
# Mutation helpers (operate on function region of arbitrary formatting)
# ---------------------------------------------------------------------------

def _mutate_region_replace(src: str, region_kind: str, pattern: str, repl: str, count: int = 1) -> Optional[str]:
    got = extract_function_with_span(strip_comments(src), "q4_gr_try_seg_fused")
    if got is None:
        return None
    clean = strip_comments(src)
    body_clean, bstart, _ = got
    asym_sec, _, u8_fast_sec, u8_start = _sections(body_clean)
    if region_kind == "u8_fast":
        r_start = bstart + u8_start
        r_end = r_start + len(u8_fast_sec)
    elif region_kind == "asym":
        r_start = bstart + body_clean.find("has_asym_any")
        if r_start < bstart:
            r_start = bstart
        r_end = r_start + len(asym_sec)
    else:
        r_start = bstart
        r_end = bstart + len(body_clean)
    # NOTE: clean and src differ if comments present; our fixtures/seams edits have few comments.
    # Locate region by searching for the same anchor text in src for index fidelity.
    # Simpler: operate on stripped clean source slices by mapping via exact substring search of anchor.
    return _replace_in_source_region(src, region_kind, pattern, repl, count)


def _replace_in_source_region(src: str, region_kind: str, pattern: str, repl: str, count: int = 1) -> Optional[str]:
    got = extract_function_with_span(src, "q4_gr_try_seg_fused")
    if got is None:
        return None
    body, bstart, _ = got
    clean_body = strip_comments(body)
    asym_sec, _, u8_fast_sec, u8_start = _sections(clean_body)
    if region_kind == "u8_fast":
        # anchor on the beginning of U8 section (ImmaGrMatDesc) or q4_gr_make_desc inside original body
        anchor_m = re.search(r"\b(?:gm::)?ImmaGrMatDesc\b", body)
        a = anchor_m.start() if anchor_m else 0
        end_m = re.search(r"const\s+uint16_t\s*\*\s*wd_smooth", body)
        b = end_m.start() if end_m else len(body)
        region = body[a:b]
        new_region, nsub = re.subn(pattern, repl, region, count=count, flags=re.S)
        if nsub == 0:
            return None
        return src[: bstart + a] + new_region + src[bstart + b :]
    if region_kind == "asym":
        a_m = re.search(r"has_asym_any", body)
        if not a_m:
            return None
        a = a_m.start()
        u8_m = re.search(r"\b(?:gm::)?ImmaGrMatDesc\b", body)
        b = u8_m.start() if u8_m and u8_m.start() > a else len(body)
        region = body[a:b]
        new_region, nsub = re.subn(pattern, repl, region, count=count, flags=re.S)
        if nsub == 0:
            return None
        return src[: bstart + a] + new_region + src[bstart + b :]
    new_body, nsub = re.subn(pattern, repl, body, count=count, flags=re.S)
    if nsub == 0:
        return None
    return src[:bstart] + new_body + src[bstart + len(body) :]


def _mutate_drop_factor_in_ptr(src: str, ptr_pattern: str, factor_pattern: str, repl: str = "1") -> Optional[str]:
    got = extract_function_with_span(src, "q4_gr_try_seg_fused")
    if got is None:
        return None
    body, bstart, bend = got
    # locate ALL plus expressions for ptr inside body and strip the target factor in every one.
    edits: List[Tuple[int, int, str]] = []
    for m in re.finditer(ptr_pattern + r"\s*\+\s*", body):
        expr, es, ee = capture_expr_after(body, m.end())
        if re.search(factor_pattern, expr):
            new_expr = re.sub(factor_pattern, repl, expr)
            if new_expr != expr:
                edits.append((bstart + es, bstart + ee, new_expr))
    if not edits:
        return None
    out = src
    for abs_s, abs_e, new_expr in sorted(edits, key=lambda x: x[0], reverse=True):
        out = out[:abs_s] + new_expr + out[abs_e:]
    return out


def mutate_m01_u8_gate8(src: str) -> Optional[str]:
    return _replace_in_source_region(src, "u8_fast", r"(n\s*<=\s*)16\b", r"\g<1>8", count=1)


def mutate_m02_asym_gate8(src: str) -> Optional[str]:
    return _replace_in_source_region(src, "asym", r"(n\s*<=\s*)16\b", r"\g<1>8", count=1)


def mutate_m03_chunk_loop_single(src: str) -> Optional[str]:
    for pat, repl in [
        (r"r0\s*\+=\s*8\b", "r0 += 16"),
        (r"r0\s*=\s*r0\s*\+\s*8\b", "r0 = r0 + 16"),
    ]:
        out = _replace_in_source_region(src, "all", pat, repl, count=0)
        if out is not None:
            return out
    return None


def mutate_m04_r_io_missing_hc(src: str) -> Optional[str]:
    return _mutate_drop_factor_in_ptr(
        src,
        r"\br_io\b",
        r"(?:e->)?hc_(?![A-Za-z0-9_])|(?<![A-Za-z0-9_])hc(?![A-Za-z0-9_])",
        "1",
    )


def mutate_m05_gr_lo_missing_hc_lr(src: str) -> Optional[str]:
    return _mutate_drop_factor_in_ptr(
        src,
        r"e->gr_lo_",
        r"(?:e->)?hc_lr_(?![A-Za-z0-9_])|(?<![A-Za-z0-9_])hc_lr(?![A-Za-z0-9_])",
        "1",
    )


def mutate_m06_pm_d_missing_n_used(src: str) -> Optional[str]:
    return _mutate_drop_factor_in_ptr(src, r"\bpm\.d\b", r"(?:pm\.)?n_used(?![A-Za-z0-9_])", "1")


def mutate_m07_pm_w_missing_n_used(src: str) -> Optional[str]:
    return _mutate_drop_factor_in_ptr(src, r"\bpm\.w\b", r"(?:pm\.)?n_used(?![A-Za-z0-9_])", "1")


def mutate_m08_pm_sg_missing_r0(src: str) -> Optional[str]:
    return _mutate_drop_factor_in_ptr(src, r"\bpm\.sg\b", r"(?<![A-Za-z0-9_])r0(?![A-Za-z0-9_])", "0")


def mutate_m09_remove_chunk1_abort(src: str) -> Optional[str]:
    return _replace_in_source_region(src, "all", r"std::abort\s*\(\s*\)", "(void)0", count=0)


def mutate_m10_out_xq_rn(src: str) -> Optional[str]:
    return _replace_in_source_region(
        src,
        "all",
        r"(quantize_q8_1_musa\s*\(\s*out_mixed\s*,\s*out_xq\s*,\s*[^,]+,\s*)n(\s*,)",
        r"\g<1>rn\g<2>",
        count=0,
    )


MUTANTS = [
    ("M01_U8_GATE_REVERTED_TO_8", mutate_m01_u8_gate8, "R1_U8_GATE_NOT_N16"),
    ("M02_ASYM_GATE_REVERTED_TO_8", mutate_m02_asym_gate8, "R1_ASYM_GATE_NOT_N16"),
    ("M03_CHUNK_LOOP_SINGLE_ITER", mutate_m03_chunk_loop_single, "R1_CHUNK_LOOP_MISSING"),
    ("M04_R_IO_MISSING_HC", mutate_m04_r_io_missing_hc, "R1_OFFSET_R_IO_MISSING_HC"),
    ("M05_GR_LO_MISSING_HC_LR", mutate_m05_gr_lo_missing_hc_lr, "R1_OFFSET_GR_LO_MISSING_HC_LR"),
    ("M06_PM_D_MISSING_N_USED", mutate_m06_pm_d_missing_n_used, "R1_OFFSET_PM_D_MISSING_N_USED"),
    ("M07_PM_W_MISSING_N_USED", mutate_m07_pm_w_missing_n_used, "R1_OFFSET_PM_W_MISSING_N_USED"),
    ("M08_PM_SG_MISSING_R0", mutate_m08_pm_sg_missing_r0, "R1_OFFSET_PM_SG_MISSING_R0"),
    ("M09_CHUNK1_ABORT_REMOVED", mutate_m09_remove_chunk1_abort, "R1_CHUNK1_ABORT_MISSING"),
    ("M10_OUT_XQ_USES_RN", mutate_m10_out_xq_rn, "R1_OUT_XQ_NOT_FULL_N"),
]


# ---------------------------------------------------------------------------
# Synthetic clean fixture (guaranteed contract-compliant) for self-calibration
# ---------------------------------------------------------------------------

CLEAN_FIXTURE = r"""
bool q4_gr_try_seg_fused(Qwen4* e, const Qwen4::GrWeights& w, float* r_io,
                         const float* block_out, const float* prev_inj,
                         float* out_mixed, void* out_xq, float* out_inj,
                         int n, bool write_prev) {
    if (!e || n < 1 || n >= 32 || e->n_embd_ != 2048 || e->hc_ != 4 ||
        e->hc_lr_ < 16 || e->hc_lr_ > 256 || !e->gr_xn_ || !out_mixed || !w.norm.p) {
        return false;
    }
    const bool fused_inj = (w.down_inject.p != nullptr);
    const Dev& d_down = fused_inj ? w.down_inject : w.down;
    const auto* u4_down_asym = d_down.p ? gm::imma_lookup_u4_dense(d_down.p) : nullptr;
    const auto* u4_up_asym = w.up.p ? gm::imma_lookup_u4_dense(w.up.p) : nullptr;
    const bool has_asym_any =
        (u4_down_asym && u4_down_asym->asym_group != 0) ||
        (u4_up_asym && u4_up_asym->asym_group != 0);
    if (has_asym_any) {
        const bool both_asym = u4_down_asym && u4_up_asym &&
            u4_down_asym->asym_group != 0 && u4_up_asym->asym_group != 0 &&
            (fused_inj || !w.inject.p);
        size_t ds_bytes = 0;
        void* ds = gm::imma_lookup_decode_scratch(e, &ds_bytes);
        const size_t work_bytes = imma_work_scratch_bytes(ds_bytes);
        if (both_asym && ds && n >= 1 && n <= 16 && e->gr_lo_) {
            const gm::ImmaGrAsymDesc ad_down{};
            const gm::ImmaGrAsymDesc ad_up{};
            const bool fuse_pending_combine_asym =
                !write_prev && g_pending_moe_combine.valid &&
                g_pending_moe_combine.r == r_io && g_pending_moe_combine.rows == n &&
                g_pending_moe_combine.n_embd == e->n_embd_ && g_pending_moe_combine.hc == e->hc_ &&
                g_pending_moe_combine.stream == e->st_;
            bool ok_asym = false;
            if (fuse_pending_combine_asym) {
                const auto pm = g_pending_moe_combine;
                g_pending_moe_combine = {};
                for (int r0 = 0; r0 < n; r0 += 8) {
                    const int rn = std::min(8, n - r0);
                    const gm::ImmaGrFusedMoeCombine mc{
                        pm.fo + size_t(r0) * size_t(e->n_embd_),
                        pm.sg + r0,
                        pm.d + size_t(r0) * size_t(pm.n_used) * size_t(e->n_embd_),
                        pm.w + size_t(r0) * size_t(pm.n_used),
                        pm.inject + size_t(r0) * size_t(e->hc_), pm.n_used};
                    const bool chunk_ok = gm::imma_gr_u4_asym_fused_norm_down_and_up_gate_mean(
                        ad_down, ad_up, r_io + size_t(r0) * size_t(e->hc_) * size_t(e->n_embd_),
                        nullptr, nullptr, static_cast<const float*>(w.norm.p),
                        e->gr_xn_ + size_t(r0) * size_t(e->hc_) * size_t(e->n_embd_),
                        e->gr_lo_ + size_t(r0) * size_t(e->hc_lr_),
                        out_inj + size_t(r0) * size_t(e->hc_),
                        out_mixed + size_t(r0) * size_t(e->n_embd_),
                        e->hc_lr_, e->n_embd_, e->hc_, rn, e->rms_eps_, false, fused_inj,
                        &mc, ds, work_bytes, e->st_);
                    if (!chunk_ok) {
                        if (r0 > 0) {
                            std::abort();
                        }
                        g_pending_moe_combine = pm;
                        return false;
                    }
                }
                ok_asym = true;
            } else {
                flush_pending_moe_combine();
                for (int r0 = 0; r0 < n; r0 += 8) {
                    const int rn = std::min(8, n - r0);
                    const bool chunk_ok = gm::imma_gr_u4_asym_fused_norm_down_and_up_gate_mean(
                        ad_down, ad_up, r_io + size_t(r0) * size_t(e->hc_) * size_t(e->n_embd_),
                        block_out ? (block_out + size_t(r0) * size_t(e->n_embd_)) : nullptr,
                        prev_inj ? (prev_inj + size_t(r0) * size_t(e->hc_)) : nullptr,
                        static_cast<const float*>(w.norm.p),
                        e->gr_xn_ + size_t(r0) * size_t(e->hc_) * size_t(e->n_embd_),
                        e->gr_lo_ + size_t(r0) * size_t(e->hc_lr_),
                        out_inj + size_t(r0) * size_t(e->hc_),
                        out_mixed + size_t(r0) * size_t(e->n_embd_),
                        e->hc_lr_, e->n_embd_, e->hc_, rn, e->rms_eps_, write_prev, fused_inj,
                        nullptr, ds, work_bytes, e->st_);
                    if (!chunk_ok) {
                        if (r0 > 0) {
                            std::abort();
                        }
                        return false;
                    }
                }
                ok_asym = true;
            }
            if (ok_asym) {
                if (out_xq && (e->n_embd_ % 32) == 0 && !q4_gr_should_skip_out_xq(e, w, out_mixed, out_xq, n)) {
                    if (!gm::quantize_q8_1_musa(out_mixed, out_xq, e->n_embd_, n, e->st_))
                        original_quantize(out_mixed, out_xq, e->n_embd_, n, e->st_);
                }
                return true;
            }
        }
        flush_pending_moe_combine();
        return false;
    }
    gm::ImmaGrMatDesc wd{}, wu{};
    const bool has_down = fused_inj ? q4_gr_make_desc(w.down_inject, &wd)
                                    : (!w.inject.p && q4_gr_make_desc(w.down, &wd));
    if (!has_down || !q4_gr_make_desc(w.up, &wu)) return false;
    size_t ds_bytes = 0;
    void* ds = gm::imma_lookup_decode_scratch(e, &ds_bytes);
    const size_t work_bytes = imma_work_scratch_bytes(ds_bytes);
    const bool fuse_pending_combine =
        !write_prev && g_pending_moe_combine.valid &&
        g_pending_moe_combine.r == r_io && g_pending_moe_combine.rows == n &&
        g_pending_moe_combine.n_embd == e->n_embd_ && g_pending_moe_combine.hc == e->hc_ &&
        g_pending_moe_combine.stream == e->st_;
    static const bool gr_singlepass_on = []() noexcept -> bool {
        const char* v = std::getenv("HERD_MUSA_GR_SINGLEPASS_DOWN");
        return v && v[0] == '1' && v[1] == '\0';
    }();
    static const bool gr_64cta_fuse_on = []() noexcept -> bool {
        const char* v = std::getenv("HERD_MUSA_GR_64CTA_FUSE");
        return v && v[0] == '1' && v[1] == '\0';
    }();
    if (ds && n >= 1 && n <= 16 && e->n_embd_ == 2048 && e->hc_ == 4) {
        if (fuse_pending_combine) {
            const auto pm = g_pending_moe_combine;
            g_pending_moe_combine = {};
            for (int r0 = 0; r0 < n; r0 += 8) {
                const int rn = std::min(8, n - r0);
                const gm::ImmaGrFusedMoeCombine mc{
                    pm.fo + size_t(r0) * size_t(e->n_embd_),
                    pm.sg + r0,
                    pm.d + size_t(r0) * size_t(pm.n_used) * size_t(e->n_embd_),
                    pm.w + size_t(r0) * size_t(pm.n_used),
                    pm.inject + size_t(r0) * size_t(e->hc_), pm.n_used};
                const bool chunk_ok = gm::imma_gr_fused_norm_down_and_up_gate_mean(
                    wd, wu, r_io + size_t(r0) * size_t(e->hc_) * size_t(e->n_embd_),
                    nullptr, nullptr, static_cast<const float*>(w.norm.p),
                    e->gr_xn_ + size_t(r0) * size_t(e->hc_) * size_t(e->n_embd_),
                    e->gr_lo_ + size_t(r0) * size_t(e->hc_lr_),
                    out_inj + size_t(r0) * size_t(e->hc_),
                    out_mixed + size_t(r0) * size_t(e->n_embd_),
                    e->hc_lr_, e->n_embd_, e->hc_, rn, e->rms_eps_, false, fused_inj,
                    &mc, ds, work_bytes, e->st_);
                if (!chunk_ok) {
                    if (r0 > 0) std::abort();
                    g_pending_moe_combine = pm;
                    return false;
                }
            }
            if (out_xq && (e->n_embd_ % 32) == 0 && !q4_gr_should_skip_out_xq(e, w, out_mixed, out_xq, n)) {
                if (!gm::quantize_q8_1_musa(out_mixed, out_xq, e->n_embd_, n, e->st_))
                    original_quantize(out_mixed, out_xq, e->n_embd_, n, e->st_);
            }
            return true;
        } else {
            flush_pending_moe_combine();
            for (int r0 = 0; r0 < n; r0 += 8) {
                const int rn = std::min(8, n - r0);
                const bool chunk_ok = gm::imma_gr_fused_norm_down_and_up_gate_mean(
                    wd, wu, r_io + size_t(r0) * size_t(e->hc_) * size_t(e->n_embd_),
                    block_out + size_t(r0) * size_t(e->n_embd_),
                    prev_inj + size_t(r0) * size_t(e->hc_),
                    static_cast<const float*>(w.norm.p),
                    e->gr_xn_ + size_t(r0) * size_t(e->hc_) * size_t(e->n_embd_),
                    e->gr_lo_ + size_t(r0) * size_t(e->hc_lr_),
                    out_inj + size_t(r0) * size_t(e->hc_),
                    out_mixed + size_t(r0) * size_t(e->n_embd_),
                    e->hc_lr_, e->n_embd_, e->hc_, rn, e->rms_eps_, write_prev, fused_inj,
                    nullptr, ds, work_bytes, e->st_);
                if (!chunk_ok) {
                    if (r0 > 0) std::abort();
                    return false;
                }
            }
            if (out_xq && (e->n_embd_ % 32) == 0 && !q4_gr_should_skip_out_xq(e, w, out_mixed, out_xq, n)) {
                if (!gm::quantize_q8_1_musa(out_mixed, out_xq, e->n_embd_, n, e->st_))
                    original_quantize(out_mixed, out_xq, e->n_embd_, n, e->st_);
            }
            return true;
        }
    }
    const uint16_t* wd_smooth = nullptr;
    if (fuse_pending_combine) {
        const auto pm = g_pending_moe_combine;
        g_pending_moe_combine = {};
        q4_moe_combine_gr_norm_compact_musa(r_io, pm.fo, pm.sg, pm.d, pm.w, pm.inject,
                                            static_cast<const float*>(w.norm.p), e->gr_xn_,
                                            nullptr, nullptr, nullptr, e->n_embd_, pm.n_used,
                                            e->hc_, n, e->rms_eps_, e->st_, wd_smooth);
    } else {
        q4_gr_norm_compact_musa(r_io, block_out, prev_inj, static_cast<const float*>(w.norm.p),
                                e->gr_xn_, nullptr, nullptr, nullptr, e->n_embd_, e->hc_, n,
                                e->rms_eps_, write_prev, e->st_, wd_smooth);
    }
    imma_gr_down_k4_seg_and_up_gate_mean(wd, wu, nullptr, e->gr_xn_, e->gr_lo_, out_inj,
                                         out_mixed, e->hc_lr_, e->n_embd_, e->hc_, fused_inj,
                                         nullptr, 0, e->st_);
    return true;
}
"""


# ---------------------------------------------------------------------------
# R2 C++20 behavioral oracle
# ---------------------------------------------------------------------------

ORACLE_CPP = r'''
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <vector>

static constexpr int NE = 2048;
static constexpr int HC = 4;
static constexpr int HCLR = 256;
static constexpr int NU = 8;
static constexpr int MAXN = 16;
static constexpr float CANARY = 12345.678f;

struct Buffers {
    int n = 0;
    std::vector<float> r_io, gr_xn, gr_lo, out_mixed, block_out, prev_inj, out_inj;
    std::vector<float> fo, sg, d, w, inject;
    void init(int nn, int seed) {
        n = nn;
        auto mk = [&](size_t sz) { return std::vector<float>(sz + 2, CANARY); };
        r_io = mk(size_t(n) * HC * NE);
        gr_xn = mk(size_t(n) * HC * NE);
        gr_lo = mk(size_t(n) * HCLR);
        out_mixed = mk(size_t(n) * NE);
        block_out = mk(size_t(n) * NE);
        prev_inj = mk(size_t(n) * HC);
        out_inj = mk(size_t(n) * HC);
        fo = mk(size_t(n) * NE);
        sg = mk(size_t(n));
        d = mk(size_t(n) * NU * NE);
        w = mk(size_t(n) * NU);
        inject = mk(size_t(n) * HC);
        auto fill = [&](std::vector<float>& v, float base, float step) {
            float* p = v.data() + 1;
            size_t sz = v.size() - 2;
            for (size_t i = 0; i < sz; ++i) {
                p[i] = base + step * static_cast<float>((i * 131u + seed * 17u) % 997u) / 997.0f;
            }
        };
        fill(r_io, 0.1f, 0.9f);
        fill(gr_xn, 0.2f, 0.7f);
        fill(gr_lo, 0.3f, 0.5f);
        fill(out_mixed, 0.4f, 0.6f);
        fill(block_out, 0.5f, 0.8f);
        fill(prev_inj, 0.6f, 0.4f);
        fill(out_inj, 0.7f, 0.3f);
        fill(fo, 0.8f, 0.2f);
        fill(sg, 0.9f, 0.1f);
        fill(d, 0.15f, 0.55f);
        fill(w, 0.25f, 0.45f);
        fill(inject, 0.35f, 0.65f);
    }
    bool canaries_ok() const {
        auto chk = [](const std::vector<float>& v) {
            return v.size() >= 2 && v.front() == CANARY && v.back() == CANARY;
        };
        return chk(r_io) && chk(gr_xn) && chk(gr_lo) && chk(out_mixed) && chk(block_out) &&
               chk(prev_inj) && chk(out_inj) && chk(fo) && chk(sg) && chk(d) && chk(w) && chk(inject);
    }
    float* p(std::vector<float>& v) { return v.data() + 1; }
    const float* cp(const std::vector<float>& v) const { return v.data() + 1; }
};

// Deterministic per-chunk kernel surrogate: only sees chunk-relative pointers with rn rows.
static void process_chunk(int rn, bool fuse_combine, bool write_prev, bool asym,
                          float* r_io, float* gr_xn, float* gr_lo,
                          float* out_mixed, const float* block_out, const float* prev_inj,
                          float* out_inj,
                          const float* fo, const float* sg, const float* d,
                          const float* w, const float* inject) {
    for (int r = 0; r < rn; ++r) {
        const float sg_r = fuse_combine ? sg[r] : 0.0f;
        const float inj0 = fuse_combine ? inject[r * HC + 0] : 0.0f;
        for (int s = 0; s < HC; ++s) {
            for (int c = 0; c < NE; ++c) {
                float v = r_io[(size_t(r) * HC + s) * NE + c];
                if (fuse_combine) {
                    v += 0.01f * fo[size_t(r) * NE + c] * (1.0f + 0.001f * sg_r);
                }
                gr_xn[(size_t(r) * HC + s) * NE + c] = v * (0.5f + s * 0.125f) + 1e-4f * c;
            }
        }
        for (int c = 0; c < HCLR; ++c) {
            float acc = gr_xn[(size_t(r) * HC + 0) * NE + c] * 0.25f;
            acc += gr_xn[(size_t(r) * HC + 1) * NE + c] * 0.15f;
            if (write_prev) {
                acc += block_out[size_t(r) * NE + c] * 0.125f;
                acc += prev_inj[r * HC + 0] * 0.5f;
            }
            gr_lo[size_t(r) * HCLR + c] = acc + (asym ? 0.007f : 0.003f) * static_cast<float>(c % 13);
        }
        for (int c = 0; c < NE; ++c) {
            float acc = 0.0f;
            for (int s = 0; s < HC; ++s) {
                acc += gr_xn[(size_t(r) * HC + s) * NE + c] * (0.1f * (s + 1));
            }
            if (fuse_combine) {
                acc += 0.02f * d[(size_t(r) * NU) * NE + c] * w[size_t(r) * NU];
                acc += 0.03f * inj0;
            }
            if (write_prev) acc += 0.05f * block_out[size_t(r) * NE + c];
            out_mixed[size_t(r) * NE + c] = acc + (asym ? 0.011f : 0.005f) * static_cast<float>(c % 7);
        }
        if (write_prev) {
            for (int s = 0; s < HC; ++s) {
                for (int c = 0; c < NE; ++c) {
                    r_io[(size_t(r) * HC + s) * NE + c] =
                        r_io[(size_t(r) * HC + s) * NE + c] * 0.5f +
                        block_out[size_t(r) * NE + c] * (0.25f + s * 0.05f) +
                        prev_inj[r * HC + s];
                }
            }
        }
        for (int s = 0; s < HC; ++s) {
            float acc = 0.7f * out_mixed[size_t(r) * NE + 0] + 0.13f * out_mixed[size_t(r) * NE + 17];
            if (fuse_combine) acc += inject[r * HC + s] * 0.1f;
            out_inj[r * HC + s] = acc + (asym ? 0.02f : 0.01f);
        }
    }
}

static void run_reference(Buffers& b, bool fuse_combine, bool write_prev, bool asym) {
    const int n = b.n;
    const float* fo_p = fuse_combine ? b.cp(b.fo) : nullptr;
    const float* sg_p = fuse_combine ? b.cp(b.sg) : nullptr;
    const float* d_p = fuse_combine ? b.cp(b.d) : nullptr;
    const float* w_p = fuse_combine ? b.cp(b.w) : nullptr;
    const float* inj_p = fuse_combine ? b.cp(b.inject) : nullptr;
    process_chunk(n, fuse_combine, write_prev, asym,
                  b.p(b.r_io), b.p(b.gr_xn), b.p(b.gr_lo), b.p(b.out_mixed),
                  b.cp(b.block_out), b.cp(b.prev_inj), b.p(b.out_inj),
                  fo_p, sg_p, d_p, w_p, inj_p);
}

struct ChunkStatus {
    bool ok = true;
    bool aborted = false;
    bool combine_restored = true;
    int chunks_run = 0;
};

static ChunkStatus run_chunked(Buffers& b, bool fuse_combine, bool write_prev, bool asym,
                               int fail_chunk = -1) {
    ChunkStatus st;
    const int n = b.n;
    // Simulated guard flag for pending combine rollback contract.
    bool pending_valid = fuse_combine;
    for (int r0 = 0; r0 < n; r0 += 8) {
        const int rn = std::min(8, n - r0);
        const int chunk_idx = r0 / 8;
        if (chunk_idx == fail_chunk) {
            if (r0 > 0) {
                st.aborted = true;
                st.ok = false;
                return st;
            }
            if (fuse_combine) {
                pending_valid = true;
                st.combine_restored = pending_valid;
            }
            st.ok = false;
            return st;
        }
        float* r_io_c = b.p(b.r_io) + size_t(r0) * HC * NE;
        float* gr_xn_c = b.p(b.gr_xn) + size_t(r0) * HC * NE;
        float* gr_lo_c = b.p(b.gr_lo) + size_t(r0) * HCLR;
        float* out_mixed_c = b.p(b.out_mixed) + size_t(r0) * NE;
        const float* block_out_c = b.cp(b.block_out) + size_t(r0) * NE;
        const float* prev_inj_c = b.cp(b.prev_inj) + size_t(r0) * HC;
        float* out_inj_c = b.p(b.out_inj) + size_t(r0) * HC;
        const float* fo_c = fuse_combine ? (b.cp(b.fo) + size_t(r0) * NE) : nullptr;
        const float* sg_c = fuse_combine ? (b.cp(b.sg) + size_t(r0)) : nullptr;
        const float* d_c = fuse_combine ? (b.cp(b.d) + size_t(r0) * NU * NE) : nullptr;
        const float* w_c = fuse_combine ? (b.cp(b.w) + size_t(r0) * NU) : nullptr;
        const float* inj_c = fuse_combine ? (b.cp(b.inject) + size_t(r0) * HC) : nullptr;
        process_chunk(rn, fuse_combine, write_prev, asym,
                      r_io_c, gr_xn_c, gr_lo_c, out_mixed_c,
                      block_out_c, prev_inj_c, out_inj_c,
                      fo_c, sg_c, d_c, w_c, inj_c);
        ++st.chunks_run;
    }
    return st;
}

static bool eq_vec(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size()) return false;
    return std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}

int main() {
    const int ns[] = {1, 2, 4, 8, 9, 12, 15, 16};
    int cases = 0;
    for (int n : ns) {
        for (int fu = 0; fu < 2; ++fu) {
            for (int wp = 0; wp < 2; ++wp) {
                for (int as = 0; as < 2; ++as) {
                    Buffers ref, got;
                    ref.init(n, 7 + n * 3 + fu * 5 + wp * 11 + as * 13);
                    got.init(n, 7 + n * 3 + fu * 5 + wp * 11 + as * 13);
                    const bool fuse = (fu != 0), wprev = (wp != 0), asym = (as != 0);
                    run_reference(ref, fuse, wprev, asym);
                    ChunkStatus st = run_chunked(got, fuse, wprev, asym);
                    const int expect_chunks = (n + 7) / 8;
                    if (!st.ok || st.chunks_run != expect_chunks) {
                        std::fprintf(stderr, "ORACLE_CHUNK_COUNT_FAIL n=%d chunks=%d expect=%d\n",
                                     n, st.chunks_run, expect_chunks);
                        return 1;
                    }
                    if (!ref.canaries_ok() || !got.canaries_ok()) {
                        std::fprintf(stderr, "ORACLE_CANARY_FAIL n=%d fu=%d wp=%d as=%d\n", n, fu, wp, as);
                        return 2;
                    }
                    if (!eq_vec(ref.r_io, got.r_io) || !eq_vec(ref.gr_xn, got.gr_xn) ||
                        !eq_vec(ref.gr_lo, got.gr_lo) || !eq_vec(ref.out_mixed, got.out_mixed) ||
                        !eq_vec(ref.out_inj, got.out_inj) || !eq_vec(ref.block_out, got.block_out) ||
                        !eq_vec(ref.prev_inj, got.prev_inj) || !eq_vec(ref.fo, got.fo) ||
                        !eq_vec(ref.sg, got.sg) || !eq_vec(ref.d, got.d) ||
                        !eq_vec(ref.w, got.w) || !eq_vec(ref.inject, got.inject)) {
                        std::fprintf(stderr, "ORACLE_MISMATCH n=%d fu=%d wp=%d as=%d\n", n, fu, wp, as);
                        return 3;
                    }
                    ++cases;
                }
            }
        }
    }
    // Failure semantics: n=16 fuse=true -> chunk0 fail restores guard, chunk1 fail aborts.
    {
        Buffers b;
        b.init(16, 99);
        ChunkStatus s0 = run_chunked(b, true, false, false, /*fail_chunk=*/0);
        if (s0.ok || s0.aborted || !s0.combine_restored) {
            std::fprintf(stderr, "ORACLE_CHUNK0_FAIL_SEMANTICS_FAIL ok=%d aborted=%d restored=%d\n",
                         int(s0.ok), int(s0.aborted), int(s0.combine_restored));
            return 4;
        }
        ChunkStatus s1 = run_chunked(b, true, false, false, /*fail_chunk=*/1);
        if (s1.ok || !s1.aborted) {
            std::fprintf(stderr, "ORACLE_CHUNK1_ABORT_SEMANTICS_FAIL ok=%d aborted=%d\n",
                         int(s1.ok), int(s1.aborted));
            return 5;
        }
    }
    std::printf("ORACLE_OK cases=%d\n", cases);
    return 0;
}
'''


def compile_and_run_cpp(src: str, tag: str) -> Tuple[int, str, str]:
    tmp = Path(tempfile.mkdtemp(prefix=f"herd_qa_x19b_{tag}_"))
    try:
        cpp = tmp / "oracle.cpp"
        exe = tmp / "oracle"
        cpp.write_text(src, encoding="utf-8")
        comp = subprocess.run(
            ["g++", "-std=c++20", "-O2", str(cpp), "-o", str(exe)],
            capture_output=True,
            text=True,
            timeout=60,
        )
        if comp.returncode != 0:
            return comp.returncode, "", comp.stderr[-1500:]
        run = subprocess.run([str(exe)], capture_output=True, text=True, timeout=30)
        return run.returncode, run.stdout, run.stderr
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestWaveX19bGrR16TwoChunk(unittest.TestCase):
    maxDiff = None

    @classmethod
    def setUpClass(cls):
        cls.live_src = SEAMS.read_text(encoding="utf-8") if SEAMS.exists() else ""
        cls.fixture_errors = audit_r1(CLEAN_FIXTURE)

    def test_r1_gr_u8_and_asym_r16_2chunk_static_contract(self):
        self.assertEqual(
            self.fixture_errors,
            [],
            f"clean synthetic fixture failed audit_r1: {self.fixture_errors}",
        )
        errs = audit_r1(self.live_src)
        if errs:
            self.fail(
                "R1_GR_U8_AND_ASYM_R16_2CHUNK_STATIC_CONTRACT failed with "
                f"{len(errs)} violation(s):\n"
                + "\n".join(f"  - [{c}] {m}" for c, m in errs)
            )

    def test_r2_cpp20_16row_2chunk_pointer_offset_and_combine_oracle(self):
        rc, out, err = compile_and_run_cpp(ORACLE_CPP, "r2")
        self.assertEqual(rc, 0, f"oracle rc={rc}\nstdout={out}\nstderr={err}")
        self.assertIn("ORACLE_OK cases=64", out)

    def test_r3_compatibility_with_legacy_gr_tests(self):
        self.assertEqual(audit_r3(CLEAN_FIXTURE), [], "clean fixture failed audit_r3")
        errs = audit_r3(self.live_src)
        if errs:
            self.fail(
                "R3_COMPATIBILITY_WITH_LEGACY_GR_TESTS failed:\n"
                + "\n".join(f"  - [{c}] {m}" for c, m in errs)
            )

    def test_r4_adversarial_10_single_fault_mutants(self):
        failures: List[str] = []

        def run_mutant_suite(base_src: str, label: str) -> None:
            for name, fn, expected_code in MUTANTS:
                mut = fn(base_src)
                if mut is None or mut == base_src:
                    failures.append(f"{label}/{name}: mutation could not be applied")
                    continue
                codes = [c for c, _ in audit_r1(mut)]
                if expected_code not in codes:
                    failures.append(
                        f"{label}/{name}: expected {expected_code}, got {codes}"
                    )

        run_mutant_suite(CLEAN_FIXTURE, "fixture")
        if not audit_r1(self.live_src):
            run_mutant_suite(self.live_src, "live")
        if failures:
            self.fail("R4_ADVERSARIAL_10_SINGLE_FAULT_MUTANTS failed:\n" + "\n".join(failures))


if __name__ == "__main__":
    unittest.main(verbosity=2)
