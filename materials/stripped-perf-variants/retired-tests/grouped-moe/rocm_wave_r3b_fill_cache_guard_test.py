#!/usr/bin/env python3
"""Adversarial TDD contract test suite for Wave R3-B (Poka-Yoke fill-cache & Sym-TP2 open guards).

Falsifies silent weight-format corruption and orphaned-GPU AllReduce hangs caused by
`musa_fill_expert_cache` / `rocm_sym_tp2_engine_open` bypassing upstream `kStageRows = 32`
(`d_slots_`/`d_ids_`/`d_wts_` allocation) and `--dump-layers` preconditions.

Ordered requirements (preserving precedence):
  R0: Upstream single source of truth (`runtime.hpp` `kStageRows == 32` and `engine.cpp`
      `rows_ = opt_.dump ? 1 : min(prompt_batch, max_context)` -> `mmq_` iff `rows_ >= kStageRows`
      -> `d_ids_`/`d_wts_`/`d_slots_` allocated iff `mmq_`).
  R1: `musa_fill_expert_cache` (both `HIP_CXX_HOST` and `MUSA_HOST` preprocessed branches)
      MUST guard on `e->opt_.dump`, `!e->d_slots_`, `!e->d_ids_`, `!e->d_wts_` BEFORE any
      in-place `e->exp_` allocation/repack, in 1:1 parity with runtime consumers
      (`moe_card`, `musa_moe_host`, `moe_rows`), delegating via `original_fill_expert_cache(e); return;`.
  R2: `rocm_sym_tp2_engine_open` (HIP active branch) MUST execute default-OFF pass-through
      (`if (!gm::sym_tp2_enabled_by_env()) return original_engine_open(o);`) as its FIRST statement
      with zero side effects, and when enabled MUST fail-closed BEFORE calling `original_engine_open(o)`
      (`fprintf(stderr, "...HERD_ROCM_SYM_TP2...")` + `std::abort()`) whenever
      `o.dump || std::min(o.prompt_batch, o.max_context) < kStageRows` (strict `<`, NOT `<=`).
  R3: Live extracted C++ entry statements compiled with `g++ -std=c++20` MUST satisfy the
      Algorithm G combinatorial truth tables (exact observable outcome signatures across
      HIP/MUSA fill-cache entry and full 2x2x3x2 + degenerate Sym-TP2 open subprocesses,
      plus `DraftReqGuard` normal/exception restoration).
  R4: Zero false positives on canonical golden fixtures + 14/14 single-fault adversarial mutants
      killed by BOTH exact static rule ID and live `g++ -std=c++20` execution.
"""

from __future__ import annotations

import itertools
import os
import re
import signal
import subprocess
import tempfile
import unittest
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[3]
SEAMS_CPP = ROOT / "features" / "grouped-moe" / "src" / "seams.cpp"
RUNTIME_HPP = ROOT / "third_party" / "upstream" / "engine" / "src" / "poly" / "runtime.hpp"
ENGINE_CPP = ROOT / "third_party" / "upstream" / "engine" / "src" / "poly" / "engine.cpp"

MODE_MACROS: Dict[str, Dict[str, int]] = {
    "HIP_CXX_HOST": {
        "STRATA_USE_HIP": 1,
        "__HIP_PLATFORM_AMD__": 1,
        "HERD_IMMA_REPACK_ENGINE": 1,
    },
    "MUSA_HOST": {
        "__MUSA_BUILD__": 1,
        "HERD_IMMA_REPACK_ENGINE": 1,
    },
}


# ---------------------------------------------------------------------------
# Comment/string stripper & conditional preprocessor evaluator
# ---------------------------------------------------------------------------

def strip_comments_preserve_len(src: str) -> str:
    """Replace // and /* */ comments with spaces/newlines while preserving 1:1 indices."""
    out: List[str] = []
    i = 0
    n = len(src)
    while i < n:
        c = src[i]
        nxt = src[i + 1] if i + 1 < n else ""
        if c == "/" and nxt == "/":
            out.append("  ")
            i += 2
            while i < n and src[i] != "\n":
                out.append(" ")
                i += 1
        elif c == "/" and nxt == "*":
            out.append("  ")
            i += 2
            while i < n:
                if src[i] == "*" and i + 1 < n and src[i + 1] == "/":
                    out.append("  ")
                    i += 2
                    break
                out.append("\n" if src[i] == "\n" else " ")
                i += 1
        elif c in ('"', "'"):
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
        else:
            out.append(c)
            i += 1
    return "".join(out)


def _eval_pp_expr(expr: str, defs: Dict[str, int]) -> bool:
    s = strip_comments_preserve_len(expr).strip()
    s = re.sub(
        r"defined\s*\(\s*([A-Za-z_][A-Za-z0-9_]*)\s*\)",
        lambda m: "1" if m.group(1) in defs else "0",
        s,
    )
    s = re.sub(
        r"defined\s+([A-Za-z_][A-Za-z0-9_]*)",
        lambda m: "1" if m.group(1) in defs else "0",
        s,
    )
    s = re.sub(
        r"\b([A-Za-z_][A-Za-z0-9_]*)\b",
        lambda m: str(defs.get(m.group(1), 0)),
        s,
    )
    s = s.replace("&&", " and ").replace("||", " or ")
    s = re.sub(r"!(?!=)", " not ", s)
    try:
        return bool(eval(s, {"__builtins__": {}}, {}))
    except Exception:
        return False


def preprocess_for_mode(src: str, mode: str) -> str:
    """Evaluate #if/#ifdef/#ifndef/#elif/#else/#endif and track #define/#undef for mode."""
    defs = dict(MODE_MACROS[mode])
    lines = src.splitlines(keepends=True)
    out: List[str] = []
    # Stack entries: [parent_active, branch_taken, current_active]
    stack: List[List[bool]] = []

    def is_active() -> bool:
        return all(frame[2] for frame in stack)

    i = 0
    while i < len(lines):
        raw = lines[i]
        if raw.lstrip().startswith("#"):
            joined = raw
            consumed = 1
            while joined.rstrip("\r\n").endswith("\\") and i + consumed < len(lines):
                joined = joined.rstrip("\r\n")[:-1] + " " + lines[i + consumed]
                consumed += 1
            m = re.match(r"^\s*#\s*([a-zA-Z_]+)(.*)$", joined.strip())
            directive = m.group(1) if m else ""
            rest = m.group(2).strip() if m else ""

            if directive == "if":
                parent = is_active()
                cond = _eval_pp_expr(rest, defs) if parent else False
                stack.append([parent, cond, parent and cond])
            elif directive == "ifdef":
                parent = is_active()
                sym = rest.split()[0] if rest.split() else ""
                cond = (sym in defs) if parent else False
                stack.append([parent, cond, parent and cond])
            elif directive == "ifndef":
                parent = is_active()
                sym = rest.split()[0] if rest.split() else ""
                cond = (sym not in defs) if parent else False
                stack.append([parent, cond, parent and cond])
            elif directive == "elif":
                if not stack:
                    raise AssertionError(f"Unbalanced #elif at line {i + 1}")
                parent, taken, _ = stack[-1]
                cond = (not taken) and parent and _eval_pp_expr(rest, defs)
                stack[-1] = [parent, taken or cond, cond]
            elif directive == "else":
                if not stack:
                    raise AssertionError(f"Unbalanced #else at line {i + 1}")
                parent, taken, _ = stack[-1]
                cur = parent and (not taken)
                stack[-1] = [parent, True, cur]
            elif directive == "endif":
                if not stack:
                    raise AssertionError(f"Unbalanced #endif at line {i + 1}")
                stack.pop()
            elif directive == "define" and is_active():
                dm = re.match(r"^([A-Za-z_][A-Za-z0-9_]*)(?:\s+(.*))?$", rest)
                if dm and "(" not in rest.split()[0]:
                    val_s = (dm.group(2) or "1").strip()
                    try:
                        val_i = int(val_s, 0)
                    except ValueError:
                        val_i = 1
                    defs[dm.group(1)] = val_i
            elif directive == "undef" and is_active():
                sym = rest.split()[0] if rest.split() else ""
                defs.pop(sym, None)

            for _ in range(consumed):
                out.append("\n")
            i += consumed
            continue

        out.append(raw if is_active() else "\n")
        i += 1

    if stack:
        raise AssertionError(f"Unclosed #if block(s): depth={len(stack)}")
    return "".join(out)


def extract_function_def(code: str, func_name: str) -> Optional[str]:
    """Extract a full top-level/namespace C++ function definition (signature + brace body)."""
    clean = strip_comments_preserve_len(code)
    pat = re.compile(rf"\b{re.escape(func_name)}\s*\(")
    for m in pat.finditer(clean):
        line_start = clean.rfind("\n", 0, m.start()) + 1
        prefix = clean[line_start : m.start()].strip()
        if not prefix:
            continue
        prefix_no_scope = prefix.replace("::", "")
        if any(tok in prefix_no_scope for tok in ("return ", "=", "(", "->", ".", "?", ":", ",")):
            continue
        p_idx = m.end() - 1
        depth = 0
        j = p_idx
        while j < len(clean):
            ch = clean[j]
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth == 0:
                    break
            j += 1
        if depth != 0:
            continue
        k = j + 1
        while k < len(clean) and clean[k] not in "{;":
            k += 1
        if k >= len(clean) or clean[k] != "{":
            continue
        bdepth = 0
        end = k
        while end < len(clean):
            ch = clean[end]
            if ch == "{":
                bdepth += 1
            elif ch == "}":
                bdepth -= 1
                if bdepth == 0:
                    return code[line_start : end + 1]
            end += 1
    return None


def extract_if_blocks(body: str) -> List[Tuple[str, str, int]]:
    """Return list of (condition_expr, then_block_text, start_offset) for `if (...)` statements."""
    clean = strip_comments_preserve_len(body)
    out: List[Tuple[str, str, int]] = []
    pat = re.compile(r"\bif\s*\(")
    for m in pat.finditer(clean):
        p0 = m.end() - 1
        depth = 0
        j = p0
        while j < len(clean):
            if clean[j] == "(":
                depth += 1
            elif clean[j] == ")":
                depth -= 1
                if depth == 0:
                    break
            j += 1
        if depth != 0:
            continue
        cond = clean[p0 + 1 : j]
        k = j + 1
        while k < len(clean) and clean[k].isspace():
            k += 1
        if k >= len(clean):
            continue
        if clean[k] == "{":
            bd = 0
            e = k
            while e < len(clean):
                if clean[e] == "{":
                    bd += 1
                elif clean[e] == "}":
                    bd -= 1
                    if bd == 0:
                        out.append((cond, clean[k : e + 1], m.start()))
                        break
                e += 1
        else:
            semi = clean.find(";", k)
            if semi != -1:
                out.append((cond, clean[k : semi + 1], m.start()))
    return out


# ---------------------------------------------------------------------------
# Pure static auditors (reused directly against live source & mutant matrix)
# ---------------------------------------------------------------------------

_FILL_ALLOC_CUTOFF_RE = re.compile(
    r"\b(?:int\s+moe_layers|const\s+int\s+n_embd|imma_u4_bytes|e->exp_\s*=)\b"
)


def extract_fill_entry_body(fn_src: str) -> str:
    """Slice `musa_fill_expert_cache` body strictly BEFORE any U4 repack/allocation logic."""
    clean = strip_comments_preserve_len(fn_src)
    brace = clean.find("{")
    body = clean[brace + 1 : -1]
    cutoff_m = _FILL_ALLOC_CUTOFF_RE.search(body)
    return body[: cutoff_m.start()] if cutoff_m else body


def audit_fill_expert_cache(fn_src: Optional[str], mode_tag: str) -> List[str]:
    errs: List[str] = []
    if not fn_src:
        return [f"R1_FILL_FN_MISSING[{mode_tag}]: musa_fill_expert_cache not found"]
    entry = extract_fill_entry_body(fn_src)
    blocks = extract_if_blocks(entry)
    target_blocks = [
        (cond, then_txt)
        for (cond, then_txt, _pos) in blocks
        if "gpu_experts" in cond or "experts_u4_on" in cond or "d_slots_" in cond or "opt_.dump" in cond
    ]
    if not target_blocks:
        errs.append(f"R1_FILL_ENTRY_GUARD_MISSING[{mode_tag}]: no entry eligibility guard before repack")
        return errs

    valid_fallback_conds: List[str] = []
    bad_return_without_orig = False
    bad_orig_without_return = False
    for cond, then_txt in target_blocks:
        has_orig = bool(re.search(r"\boriginal_fill_expert_cache\s*\(\s*e\s*\)", then_txt))
        has_ret = bool(re.search(r"\breturn\s*;", then_txt))
        if has_orig and has_ret:
            valid_fallback_conds.append(cond)
        elif has_ret and not has_orig:
            bad_return_without_orig = True
        elif has_orig and not has_ret:
            bad_orig_without_return = True

    if bad_return_without_orig:
        errs.append(
            f"R1_FILL_GUARD_NO_ORIGINAL_CALL[{mode_tag}]: entry guard returns without calling original_fill_expert_cache(e)"
        )
    if bad_orig_without_return:
        errs.append(
            f"R1_FILL_GUARD_FALLTHROUGH_NO_RETURN[{mode_tag}]: entry guard calls original_fill_expert_cache(e) without returning"
        )
    if not valid_fallback_conds:
        if not errs:
            errs.append(
                f"R1_FILL_GUARD_NO_ORIGINAL_CALL[{mode_tag}]: no entry guard delegates to original_fill_expert_cache(e); return;"
            )
        return errs

    combined = " || ".join(valid_fallback_conds)
    checks = [
        ("R1_FILL_MISSING_DUMP_GUARD", r"(?:\be->opt_\.dump\b|\bdump_blocks_imma\s*\(\s*e\s*\))"),
        ("R1_FILL_MISSING_D_SLOTS_GUARD", r"!\s*e->d_slots_\b|\be->d_slots_\s*==\s*nullptr\b"),
        ("R1_FILL_MISSING_D_IDS_GUARD", r"!\s*e->d_ids_\b|\be->d_ids_\s*==\s*nullptr\b"),
        ("R1_FILL_MISSING_D_WTS_GUARD", r"!\s*e->d_wts_\b|\be->d_wts_\s*==\s*nullptr\b"),
    ]
    for rule_id, pat in checks:
        if not re.search(pat, combined):
            errs.append(f"{rule_id}[{mode_tag}]: entry fallback guard missing required runtime precondition ({pat})")

    return errs


def audit_runtime_consumer_parity(preprocessed_src: str, mode_tag: str) -> List[str]:
    """Verify runtime U4 consumers (moe_card, musa_moe_host, moe_rows) actually require dump/d_slots/d_ids/d_wts."""
    errs: List[str] = []
    # 1. moe_card & musa_moe_host must gate U4 lookup on !e->opt_.dump && e->d_slots_ && e->d_ids_ && e->d_wts_
    for fn_name in ("moe_card", "musa_moe_host"):
        fn_src = extract_function_def(preprocessed_src, fn_name)
        if not fn_src:
            errs.append(f"R1_CONSUMER_MISSING[{mode_tag}]: {fn_name} not found")
            continue
        blocks = extract_if_blocks(fn_src)
        u4_blocks = [
            (cond, then_txt)
            for (cond, then_txt, _pos) in blocks
            if "imma_lookup_u4_experts" in then_txt
        ]
        if not u4_blocks:
            errs.append(f"R1_CONSUMER_U4_BLOCK_MISSING[{mode_tag}]: {fn_name} missing imma_lookup_u4_experts guard")
            continue
        cond = u4_blocks[0][0]
        for tok_name, pat in (
            ("!e->opt_.dump", r"(?:!\s*e->opt_\.dump\b|!\s*dump_blocks_imma\s*\(\s*e\s*\))"),
            ("e->d_slots_", r"\be->d_slots_\b"),
            ("e->d_ids_", r"\be->d_ids_\b"),
            ("e->d_wts_", r"\be->d_wts_\b"),
        ):
            if not re.search(pat, cond):
                errs.append(
                    f"R1_CONSUMER_PARITY_DRIFT[{mode_tag}]: {fn_name} U4 guard missing {tok_name}"
                )

    # 2. moe_rows must gate U4 lookup on !e->opt_.dump && e->d_slots_ and route via e->d_ids_, e->d_wts_
    mr_src = extract_function_def(preprocessed_src, "moe_rows")
    if not mr_src:
        errs.append(f"R1_CONSUMER_MISSING[{mode_tag}]: moe_rows not found")
    else:
        u4_blocks = [
            (cond, then_txt)
            for (cond, then_txt, _pos) in extract_if_blocks(mr_src)
            if "imma_lookup_u4_experts" in then_txt
        ]
        if not u4_blocks:
            errs.append(f"R1_CONSUMER_U4_BLOCK_MISSING[{mode_tag}]: moe_rows missing imma_lookup_u4_experts guard")
        else:
            cond, then_txt = u4_blocks[0]
            if not re.search(r"(?:!\s*e->opt_\.dump\b|!\s*dump_blocks_imma\s*\(\s*e\s*\))", cond):
                errs.append(f"R1_CONSUMER_PARITY_DRIFT[{mode_tag}]: moe_rows U4 guard missing !e->opt_.dump")
            if not re.search(r"\be->d_slots_\b", cond):
                errs.append(f"R1_CONSUMER_PARITY_DRIFT[{mode_tag}]: moe_rows U4 guard missing e->d_slots_")
            if not ("e->d_ids_" in then_txt and "e->d_wts_" in then_txt):
                errs.append(f"R1_CONSUMER_PARITY_DRIFT[{mode_tag}]: moe_rows U4 path missing e->d_ids_/e->d_wts_ usage")

    return errs


def audit_rocm_sym_tp2_engine_open(fn_src: Optional[str]) -> List[str]:
    errs: List[str] = []
    if not fn_src:
        return ["R2_OPEN_FN_MISSING: rocm_sym_tp2_engine_open not found in HIP_CXX_HOST"]
    clean = strip_comments_preserve_len(fn_src)
    brace = clean.find("{")
    body = clean[brace + 1 : -1]

    blocks = extract_if_blocks(body)

    # 1. Default-OFF pass-through gate MUST be the very first statement (zero side effects when OFF)
    env_gate_pos: Optional[int] = None
    for cond, then_txt, pos in blocks:
        if re.search(r"!\s*(?:gm::)?sym_tp2_enabled_by_env\s*\(\s*\)", cond) and re.search(
            r"\breturn\s+original_engine_open\s*\(\s*o\s*\)", then_txt
        ):
            env_gate_pos = pos
            break
    if env_gate_pos is None:
        errs.append(
            "R2_OPEN_MISSING_ENV_PASSTHROUGH: rocm_sym_tp2_engine_open must pass through original_engine_open(o) when !sym_tp2_enabled_by_env()"
        )
    elif body[:env_gate_pos].strip():
        # Allow a leading fail-closed TP3 branch (`if (gm::sym_tp3_enabled_by_env()) { ... return original_engine_open(o); }`).
        prefix_stripped = body[:env_gate_pos].strip()
        tp3_ok = False
        if blocks and not body[:blocks[0][2]].strip() and re.search(r"^(?:gm::)?sym_tp3_enabled_by_env\s*\(\s*\)$", blocks[0][0].strip()):
            if "original_engine_open" in blocks[0][1] and "o.dump" in blocks[0][1]:
                tp3_end = body.find(blocks[0][1], blocks[0][2]) + len(blocks[0][1])
                tail_after_tp3 = body[tp3_end:env_gate_pos].lstrip("} \t\r\n")
                tp3_ok = not tail_after_tp3
        if not tp3_ok:
            errs.append(
                "R2_OPEN_GUARD_PRECEDES_ENV_GATE: executable statements appear BEFORE !sym_tp2_enabled_by_env() pass-through"
            )

    # 2. Fail-closed guard checking dump and/or min(prompt_batch, max_context) < kStageRows
    fc_blocks = [
        (cond, then_txt, pos)
        for (cond, then_txt, pos) in blocks
        if ("dump" in cond or "prompt_batch" in cond or "kStageRows" in cond or "max_context" in cond)
    ]
    if not fc_blocks:
        errs.append(
            "R2_OPEN_MISSING_FAILCLOSED_GUARD: rocm_sym_tp2_engine_open missing dump / prompt_batch < kStageRows fail-closed guard"
        )
        return errs

    if env_gate_pos is not None:
        for _cond, _then_txt, pos in fc_blocks:
            if pos < env_gate_pos:
                if blocks and pos != blocks[0][2] and re.search(r"^(?:gm::)?sym_tp3_enabled_by_env\s*\(\s*\)$", blocks[0][0].strip()):
                    continue
                if not any("R2_OPEN_GUARD_PRECEDES_ENV_GATE" in e for e in errs):
                    errs.append(
                        "R2_OPEN_GUARD_PRECEDES_ENV_GATE: fail-closed check placed BEFORE !sym_tp2_enabled_by_env() breaks default-OFF zero-regression"
                    )
                break

    # Must strictly precede the enabled-path `return original_engine_open(o);`
    enabled_ret_pos = body.rfind("original_engine_open")
    if enabled_ret_pos != -1 and all(pos > enabled_ret_pos for (_c, _t, pos) in fc_blocks):
        errs.append("R2_OPEN_GUARD_AFTER_OPEN_CALL: fail-closed check appears after original_engine_open(o)")

    combined_cond = " || ".join(c for (c, _t, _p) in fc_blocks)
    combined_then = "\n".join(t for (_c, t, _p) in fc_blocks)

    if not re.search(r"\bo\.dump\b", combined_cond):
        errs.append("R2_OPEN_MISSING_DUMP_GUARD: fail-closed guard missing `o.dump`")

    has_min_expr = bool(
        re.search(
            r"std::min\s*(?:<\s*[^>]+>)?\s*\(\s*o\.prompt_batch\s*,\s*o\.max_context\s*\)|"
            r"std::min\s*(?:<\s*[^>]+>)?\s*\(\s*o\.max_context\s*,\s*o\.prompt_batch\s*\)",
            combined_cond,
        )
    )
    has_split_expr = bool(
        re.search(r"\bo\.prompt_batch\s*<\s*(?:kStageRows|32)\b", combined_cond)
        and re.search(r"\bo\.max_context\s*<\s*(?:kStageRows|32)\b", combined_cond)
    )
    has_only_pb = bool(
        re.search(r"\bo\.prompt_batch\s*(?:<|<=)\s*(?:kStageRows|32)\b", combined_cond)
        and "o.max_context" not in combined_cond
    )
    has_off_by_one_leq = bool(re.search(r"<=\s*(?:kStageRows|32)\b", combined_cond))

    if has_off_by_one_leq:
        errs.append(
            "R2_OPEN_OFF_BY_ONE_STAGE_ROWS: guard uses `<= kStageRows` (or `<= 32`), falsely rejecting legal boundary 32"
        )
    elif has_only_pb:
        errs.append(
            "R2_OPEN_MISSING_MIN_MAX_CONTEXT: guard checks o.prompt_batch without min(..., o.max_context)"
        )
    elif not (
        (has_min_expr and re.search(r"<\s*(?:kStageRows|32)\b", combined_cond))
        or has_split_expr
    ):
        errs.append(
            "R2_OPEN_MISSING_STAGE_ROWS_GUARD: fail-closed guard missing `std::min(o.prompt_batch, o.max_context) < kStageRows`"
        )

    has_abort = bool(re.search(r"\b(?:std::)?abort\s*\(\s*\)", combined_then))
    has_stderr_diag = bool(
        re.search(r"\b(?:std::)?fprintf\s*\(\s*stderr\b", combined_then)
        and "HERD_ROCM_SYM_TP2" in combined_then
    )
    if not has_abort:
        errs.append("R2_OPEN_MISSING_ABORT: fail-closed branch must call std::abort()")
    if not has_stderr_diag:
        errs.append("R2_OPEN_MISSING_STDERR_DIAG: fail-closed branch must fprintf(stderr, ...HERD_ROCM_SYM_TP2...)")

    return errs


# ---------------------------------------------------------------------------
# Live g++ -std=c++20 compilation & subprocess CCT behavioral harnesses
# ---------------------------------------------------------------------------

def compile_and_run_live_fill_cct(fn_src: str, mode_tag: str) -> List[str]:
    """Compile the REAL extracted `musa_fill_expert_cache` entry statements with g++ -std=c++20.

    Observes exact outcome tuple `(orig_calls, entered_u4)` across Algorithm G coordinates:
      (dump in {0, 1}) x (min(prompt_batch, max_context) in {1, 8, 16, 31, 32, 1024})
      + decoupled pointer-null witnesses + null-engine / gpu_experts=0 / imma_repack_active=0
      + env HERD_MUSA_IMMA_EXPERTS=0 subprocess witness.
    """
    entry_stmts = extract_fill_entry_body(fn_src)
    has_imma_gate = "imma_repack_active" in entry_stmts
    harness = f"""
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace gm {{
inline bool imma_u4_eligible_shape(int, int) noexcept {{ return true; }}
inline bool sym_tp3_lookup_engine(const void*) noexcept {{ return false; }}
inline bool sym_tp2_lookup_engine(const void*) noexcept {{ return false; }}
}}

static inline bool musa_gguf_type_bpw_le_3p5(int) noexcept {{ return false; }}
static inline int cudaMemset(void*, int, size_t) noexcept {{ return 0; }}
struct Layer {{ bool moe = false; int gu_type = 0, u_type = 0, d_type = 0; }};

static bool g_imma_active = true;
static int g_orig_calls = 0;
static int g_entered_u4 = 0;

static bool imma_repack_active() noexcept {{ return g_imma_active; }}

struct Options {{
    bool gpu_experts = true;
    bool dump = false;
    int prompt_batch = 1024;
    int max_context = 2048;
}};

struct Engine {{
    virtual ~Engine() = default;
    Options opt_{{}};
    int n_moe_ = 40;
    bool draft_ = false;
    int lo_ = 0;
    int n_layer_ = 40;
    int expert_cap_ = -1;
    bool pool_on_ = false;
    void* exp_ = nullptr;
    bool gelu_ = false;
    float situ_beta_ = 0.0f;
    int n_expert_ = 256;
    std::vector<Layer> layers_ = std::vector<Layer>(40);
    int n_embd_ = 2048;
    int n_ff_exp_ = 512;
    void* d_slots_ = nullptr;
    void* d_ids_ = nullptr;
    void* d_wts_ = nullptr;
    int card_rows() const noexcept {{ return 1; }}
    void* dmalloc(size_t, const char*) noexcept {{ return nullptr; }}
}};
struct Inkling2 : Engine {{}};
static inline bool allow_imma_with_dump() noexcept {{ return false; }}
static inline bool dump_blocks_imma(const Engine* e) noexcept {{ return e && e->opt_.dump && !allow_imma_with_dump(); }}

static void original_fill_expert_cache(Engine*) {{
    ++g_orig_calls;
}}

static constexpr int kStageRows = 32;

static void live_musa_fill_entry(Engine* e) {{
    (void)imma_repack_active;
{entry_stmts}
    ++g_entered_u4;
}}

struct Case {{
    const char* name;
    bool null_eng;
    bool imma_active;
    bool gpu_experts;
    bool dump;
    int prompt_batch;
    int max_context;
    int force_ptr_mask; // bit0=null d_slots, bit1=null d_ids, bit2=null d_wts, bit3=force all non-null
    int expect_orig;
    int expect_u4;
}};

int main(int argc, char** argv) {{
    static int dummy_slots = 1, dummy_ids = 2, dummy_wts = 3;
    const bool env_disabled = (argc > 1 && std::atoi(argv[1]) == 1);

    // Algorithm G combinatorial matrix mirroring upstream engine.cpp:4658,4723,4782,4874:
    //   rows_ = opt_.dump ? 1 : std::min(opt_.prompt_batch, opt_.max_context);
    //   mmq_ allocated iff opt_.gpu_experts && rows_ >= kStageRows (32) -> d_slots_/d_ids_/d_wts_ iff mmq_.
    const Case cases[] = {{
        // Normal / exact-boundary U4-eligible cells
        {{"normal_pb1024_ctx2048",   false, true,  true,  false, 1024, 2048, 0, 0, 1}},
        {{"boundary_pb32_ctx32",     false, true,  true,  false,   32,   32, 0, 0, 1}},
        {{"boundary_pb32_ctx2048",   false, true,  true,  false,   32, 2048, 0, 0, 1}},
        {{"boundary_pb1024_ctx32",   false, true,  true,  false, 1024,   32, 0, 0, 1}},
        // Sub-kStageRows cells across min(pb, ctx) in {{1, 8, 16, 31}} (both axes)
        {{"below_pb31_ctx2048",      false, true,  true,  false,   31, 2048, 0, 1, 0}},
        {{"below_pb16_ctx2048",      false, true,  true,  false,   16, 2048, 0, 1, 0}},
        {{"below_pb8_ctx2048",       false, true,  true,  false,    8, 2048, 0, 1, 0}},
        {{"below_pb1_ctx2048",       false, true,  true,  false,    1, 2048, 0, 1, 0}},
        {{"below_pb1024_ctx31",      false, true,  true,  false, 1024,   31, 0, 1, 0}},
        {{"below_pb1024_ctx16",      false, true,  true,  false, 1024,   16, 0, 1, 0}},
        {{"below_pb1024_ctx8",       false, true,  true,  false, 1024,    8, 0, 1, 0}},
        {{"below_pb1024_ctx1",       false, true,  true,  false, 1024,    1, 0, 1, 0}},
        // Dump cells across min(pb, ctx) in {{1, 8, 16, 31, 32, 1024}}
        {{"dump_pb1024_ctx2048",     false, true,  true,  true,  1024, 2048, 0, 1, 0}},
        {{"dump_pb32_ctx2048",       false, true,  true,  true,    32, 2048, 0, 1, 0}},
        {{"dump_pb31_ctx2048",       false, true,  true,  true,    31, 2048, 0, 1, 0}},
        {{"dump_pb16_ctx2048",       false, true,  true,  true,    16, 2048, 0, 1, 0}},
        {{"dump_pb8_ctx2048",        false, true,  true,  true,     8, 2048, 0, 1, 0}},
        {{"dump_pb1_ctx2048",        false, true,  true,  true,     1, 2048, 0, 1, 0}},
        // Adversarial decoupled-state witnesses (isolating each individual guard term!)
        {{"dump_with_nonnull_ptrs",  false, true,  true,  true,  1024, 2048, 8, 1, 0}},
        {{"null_d_slots_only",       false, true,  true,  false, 1024, 2048, 1, 1, 0}},
        {{"null_d_ids_only",         false, true,  true,  false, 1024, 2048, 2, 1, 0}},
        {{"null_d_wts_only",         false, true,  true,  false, 1024, 2048, 4, 1, 0}},
        {{"gpu_experts_false",       false, true,  false, false, 1024, 2048, 8, 1, 0}},
        {{"null_engine_ptr",         true,  true,  true,  false, 1024, 2048, 0, 1, 0}},
        {{"imma_repack_off",         false, false, true,  false, 1024, 2048, 0, {1 if has_imma_gate else 0}, {0 if has_imma_gate else 1}}},
    }};

    int fails = 0;
    for (const auto& c : cases) {{
        g_imma_active = c.imma_active;
        g_orig_calls = 0;
        g_entered_u4 = 0;
        Engine eng{{}};
        eng.opt_.gpu_experts = c.gpu_experts;
        eng.opt_.dump = c.dump;
        eng.opt_.prompt_batch = c.prompt_batch;
        eng.opt_.max_context = c.max_context;
        const int rows = c.dump ? 1 : std::min(c.prompt_batch, c.max_context);
        const bool alloc = (c.gpu_experts && rows >= kStageRows) || ((c.force_ptr_mask & 8) != 0);
        eng.d_slots_ = (alloc && !(c.force_ptr_mask & 1)) ? &dummy_slots : nullptr;
        eng.d_ids_   = (alloc && !(c.force_ptr_mask & 2)) ? &dummy_ids   : nullptr;
        eng.d_wts_   = (alloc && !(c.force_ptr_mask & 4)) ? &dummy_wts   : nullptr;
        live_musa_fill_entry(c.null_eng ? nullptr : &eng);
        const int exp_orig = env_disabled ? 1 : c.expect_orig;
        const int exp_u4   = env_disabled ? 0 : c.expect_u4;
        if (g_orig_calls != exp_orig || g_entered_u4 != exp_u4) {{
            std::fprintf(stderr, "MISMATCH[%s] %s: got=(orig=%d,u4=%d) expected=(orig=%d,u4=%d)\\n",
                         env_disabled ? "ENV0" : "ENV1", c.name,
                         g_orig_calls, g_entered_u4, exp_orig, exp_u4);
            ++fails;
        }}
    }}
    return fails == 0 ? 0 : 1;
}}
"""
    errs: List[str] = []
    with tempfile.TemporaryDirectory(prefix="r3b_fill_cct_") as td:
        cpp = Path(td) / "fill_cct.cpp"
        exe = Path(td) / "fill_cct"
        cpp.write_text(harness, encoding="utf-8")
        comp = subprocess.run(
            ["g++", "-std=c++20", "-O0", "-Wall", "-Wextra", str(cpp), "-o", str(exe)],
            capture_output=True,
            text=True,
            check=False,
        )
        if comp.returncode != 0:
            return [f"R3_FILL_CCT_COMPILE_FAIL[{mode_tag}]: {comp.stderr.strip()}"]

        env_on = dict(os.environ)
        env_on.pop("HERD_MUSA_IMMA_EXPERTS", None)
        run = subprocess.run([str(exe), "0"], env=env_on, capture_output=True, text=True, check=False)
        if run.returncode != 0:
            for ln in run.stderr.strip().splitlines():
                errs.append(f"R3_FILL_CCT_BEHAVIOR_FAIL[{mode_tag}]: {ln}")
            if not errs:
                errs.append(f"R3_FILL_CCT_BEHAVIOR_FAIL[{mode_tag}]: rc={run.returncode}")

        # If source honors HERD_MUSA_IMMA_EXPERTS=0, also verify full fallback in a fresh subprocess.
        if "HERD_MUSA_IMMA_EXPERTS" in entry_stmts:
            env_off = dict(os.environ)
            env_off["HERD_MUSA_IMMA_EXPERTS"] = "0"
            run_off = subprocess.run([str(exe), "1"], env=env_off, capture_output=True, text=True, check=False)
            if run_off.returncode != 0:
                for ln in run_off.stderr.strip().splitlines():
                    errs.append(f"R3_FILL_CCT_ENV_OFF_FAIL[{mode_tag}]: {ln}")
                if not errs:
                    errs.append(f"R3_FILL_CCT_ENV_OFF_FAIL[{mode_tag}]: rc={run_off.returncode}")
    return errs


def build_sym_tp2_open_cct_rows() -> List[Tuple[str, int, int, int, int, int, int, bool]]:
    """Build full 2x2x3x2 product + adversarial degenerate/rollback rows.

    Columns: (name, sym_tp2, dump, prompt_batch, max_context, draft, throw_in_open, expect_abort)
    """
    rows: List[Tuple[str, int, int, int, int, int, int, bool]] = []
    # Full product: (sym_tp2=0|1) x (dump=0|1) x (prompt_batch=8|31|32) x (max_context=16|2048) = 24 rows
    for tp2, dump, pb, ctx in itertools.product((0, 1), (0, 1), (8, 31, 32), (16, 2048)):
        expect_abort = bool(tp2 == 1 and (dump == 1 or min(pb, ctx) < 32))
        rows.append((f"prod_tp{tp2}_d{dump}_pb{pb}_ctx{ctx}", tp2, dump, pb, ctx, 1, 0, expect_abort))

    # Extra symmetric boundary, degenerate & RAII exception-rollback witnesses
    rows.extend([
        ("on_normal_draft1",        1, 0, 1024, 2048, 1, 0, False),
        ("on_normal_draft0",        1, 0, 1024, 2048, 0, 0, False),
        ("on_exact_pb32_ctx32",     1, 0,   32,   32, 1, 0, False),
        ("on_pb1024_ctx32",         1, 0, 1024,   32, 1, 0, False),
        ("on_pb1024_ctx31",         1, 0, 1024,   31, 1, 0, True),
        ("on_degenerate_pb0",       1, 0,    0, 2048, 1, 0, True),
        ("on_degenerate_pb_neg1",   1, 0,   -1, 2048, 1, 0, True),
        ("on_degenerate_ctx0",      1, 0, 1024,    0, 1, 0, True),
        ("on_degenerate_pb1_ctx1",  1, 0,    1,    1, 1, 0, True),
        ("off_degenerate_pb0_d1",   0, 1,    0,    0, 1, 0, False),
        ("off_degenerate_pb_neg1",  0, 0,   -1,   -1, 1, 0, False),
        ("on_throw_restores_draft", 1, 0,   32, 2048, 1, 1, False),
    ])
    return rows


def compile_and_run_live_open_cct(fn_src: str, full_matrix: bool = True) -> List[str]:
    """Compile live extracted `rocm_sym_tp2_engine_open` with g++ -std=c++20 and run subprocess CCT."""
    harness = f"""
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <stdexcept>

static constexpr int kStageRows = 32;
static bool g_tp2_on = false;
static int g_sym_tp2_open_draft_req = -1;
static int g_sym_tp3_open_draft_req = -1;
static int g_orig_calls = 0;
static int g_draft_seen_in_open = -99;
static bool g_throw_in_open = false;

namespace gm {{
inline bool sym_tp2_enabled_by_env() noexcept {{ return g_tp2_on; }}
inline bool sym_tp3_enabled_by_env() noexcept {{ return false; }}
}}

struct Options {{
    bool draft = true;
    bool dump = false;
    int prompt_batch = 1024;
    int max_context = 2048;
}};

struct Engine {{
    int tag = 42;
}};

static std::unique_ptr<Engine> original_engine_open(const Options&) {{
    ++g_orig_calls;
    g_draft_seen_in_open = g_sym_tp2_open_draft_req;
    std::fprintf(stderr, "ORIGINAL_OPEN_CALLED\\n");
    std::fflush(stderr);
    if (g_throw_in_open) throw std::runtime_error("injected open failure");
    return std::make_unique<Engine>();
}}

{fn_src}

int main(int argc, char** argv) {{
    if (argc != 7) return 2;
    g_tp2_on = (std::atoi(argv[1]) != 0);
    Options o{{}};
    o.dump = (std::atoi(argv[2]) != 0);
    o.prompt_batch = std::atoi(argv[3]);
    o.max_context = std::atoi(argv[4]);
    o.draft = (std::atoi(argv[5]) != 0);
    g_throw_in_open = (std::atoi(argv[6]) != 0);

    if (g_throw_in_open) {{
        bool caught = false;
        try {{
            (void)rocm_sym_tp2_engine_open(o);
        }} catch (const std::runtime_error&) {{
            caught = true;
        }}
        if (!caught) return 4;
        if (g_orig_calls != 1) return 5;
        if (g_sym_tp2_open_draft_req != -1) return 6; // RAII DraftReqGuard leak!
        return 0;
    }}

    auto eng = rocm_sym_tp2_engine_open(o);
    if (!eng || g_orig_calls != 1) return 3;
    const int expected_seen = g_tp2_on ? (o.draft ? 1 : 0) : -1;
    if (g_draft_seen_in_open != expected_seen) return 7;
    if (g_sym_tp2_open_draft_req != -1) return 8;
    return 0;
}}
"""
    if full_matrix:
        cct_rows = build_sym_tp2_open_cct_rows()
    else:
        # Minimal discriminating subset covering every single-fault mutant quickly
        cct_rows = [
            ("off_dump_pb8_ctx16", 0, 1,    8,   16, 1, 0, False),
            ("on_pb32_ctx2048",    1, 0,   32, 2048, 1, 0, False),
            ("on_dump_pb1024",     1, 1, 1024, 2048, 1, 0, True),
            ("on_pb31_ctx2048",    1, 0,   31, 2048, 1, 0, True),
            ("on_pb32_ctx16",      1, 0,   32,   16, 1, 0, True),
        ]

    errs: List[str] = []
    with tempfile.TemporaryDirectory(prefix="r3b_open_cct_") as td:
        cpp = Path(td) / "open_cct.cpp"
        exe = Path(td) / "open_cct"
        cpp.write_text(harness, encoding="utf-8")
        comp = subprocess.run(
            ["g++", "-std=c++20", "-O0", "-Wall", "-Wextra", str(cpp), "-o", str(exe)],
            capture_output=True,
            text=True,
            check=False,
        )
        if comp.returncode != 0:
            return [f"R3_OPEN_CCT_COMPILE_FAIL: {comp.stderr.strip()}"]
        for name, tp2, dump, pb, ctx, draft, throw_in_open, expect_abort in cct_rows:
            p = subprocess.run(
                [str(exe), str(tp2), str(dump), str(pb), str(ctx), str(draft), str(throw_in_open)],
                capture_output=True,
                text=True,
                check=False,
            )
            if expect_abort:
                if p.returncode != -signal.SIGABRT:
                    errs.append(
                        f"R3_OPEN_CCT_EXPECTED_ABORT[{name}]: expected SIGABRT (-6), got rc={p.returncode}, stderr={p.stderr.strip()!r}"
                    )
                elif "ORIGINAL_OPEN_CALLED" in p.stderr:
                    errs.append(
                        f"R3_OPEN_CCT_CALLED_BEFORE_ABORT[{name}]: original_engine_open(o) was invoked before std::abort()!"
                    )
                elif "HERD_ROCM_SYM_TP2" not in p.stderr:
                    errs.append(
                        f"R3_OPEN_CCT_MISSING_DIAG[{name}]: aborted without naming HERD_ROCM_SYM_TP2 in stderr={p.stderr.strip()!r}"
                    )
            else:
                if p.returncode != 0:
                    errs.append(
                        f"R3_OPEN_CCT_UNEXPECTED_FAIL[{name}]: expected rc=0, got rc={p.returncode}, stderr={p.stderr.strip()!r}"
                    )
    return errs


# ---------------------------------------------------------------------------
# Golden fixtures & 14-mutant kill matrix
# ---------------------------------------------------------------------------

GOLDEN_FILL_FN = """
void musa_fill_expert_cache(Engine* e) {
    if (!imma_repack_active()) {
        original_fill_expert_cache(e);
        return;
    }
    static const bool experts_u4_on = [] {
        const char* v = std::getenv("HERD_MUSA_IMMA_EXPERTS");
        return !(v && v[0] == '0');
    }();
    if (!experts_u4_on || !e || !e->opt_.gpu_experts || e->opt_.dump ||
        !e->d_slots_ || !e->d_ids_ || !e->d_wts_ || e->n_moe_ <= 0 || e->expert_cap_ >= 0 ||
        e->pool_on_ || e->exp_ || e->gelu_ || (e->situ_beta_ > 0.0f) ||
        e->n_expert_ < 1 || e->n_expert_ > 256 || int(e->layers_.size()) > 64 ||
        !gm::imma_u4_eligible_shape(e->n_embd_, e->n_ff_exp_) ||
        !gm::imma_u4_eligible_shape(e->n_ff_exp_, e->n_embd_)) {
        original_fill_expert_cache(e);
        return;
    }
    const int n_embd = e->n_embd_;
    (void)n_embd;
}
"""

GOLDEN_OPEN_FN = """
std::unique_ptr<Engine> rocm_sym_tp2_engine_open(const Options& o) {
    if (!gm::sym_tp2_enabled_by_env()) return original_engine_open(o);
    if (o.dump || std::min<int64_t>(o.prompt_batch, o.max_context) < kStageRows) {
        std::fprintf(stderr,
                     "[herd-sym-tp2] FATAL: HERD_ROCM_SYM_TP2=1 requires !--dump-layers and "
                     "min(--prompt-batch, --max-context) >= %d\\n",
                     kStageRows);
        std::abort();
    }
    struct DraftReqGuard {
        int prev;
        ~DraftReqGuard() { g_sym_tp2_open_draft_req = prev; }
    } drg{g_sym_tp2_open_draft_req};
    g_sym_tp2_open_draft_req = o.draft ? 1 : 0;
    return original_engine_open(o);
}
"""


class WaveR3BFillCacheGuardTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.seams_src = SEAMS_CPP.read_text(encoding="utf-8")
        cls.runtime_src = RUNTIME_HPP.read_text(encoding="utf-8")
        cls.engine_src = ENGINE_CPP.read_text(encoding="utf-8")
        cls.hip_src = preprocess_for_mode(cls.seams_src, "HIP_CXX_HOST")
        cls.musa_src = preprocess_for_mode(cls.seams_src, "MUSA_HOST")

    def test_r0_upstream_alloc_invariants_single_source_of_truth(self) -> None:
        """Subset {R0}: Pin upstream kStageRows==32 and Engine::alloc() rows_/mmq_/d_slots_ chain."""
        m = re.search(r"constexpr\s+int\s+kStageRows\s*=\s*(\d+)\s*;", self.runtime_src)
        self.assertIsNotNone(m, "Upstream runtime.hpp missing `constexpr int kStageRows = ...;`")
        self.assertEqual(int(m.group(1)), 32, f"Expected kStageRows == 32, got {m.group(1)}")

        alloc_fn = extract_function_def(self.engine_src, "Engine::alloc")
        self.assertIsNotNone(alloc_fn, "Upstream engine.cpp missing Engine::alloc()")
        clean_alloc = strip_comments_preserve_len(alloc_fn)
        self.assertRegex(
            clean_alloc,
            r"rows_\s*=\s*opt_\.dump\s*\?\s*1\s*:\s*std::min\s*\(\s*opt_\.prompt_batch\s*,\s*opt_\.max_context\s*\)\s*;",
            "Upstream Engine::alloc() rows_ formula drifted from Algorithm G model",
        )
        self.assertRegex(
            clean_alloc,
            r"L\.mmq\s*=\s*opt_\.gpu_experts\s*&&\s*rows_\s*>=\s*kStageRows\b",
            "Upstream Engine::alloc() L.mmq >= kStageRows predicate drifted",
        )
        mmq_blocks = [
            then_txt
            for (cond, then_txt, _pos) in extract_if_blocks(clean_alloc)
            if cond.strip() == "mmq_"
        ]
        self.assertTrue(mmq_blocks, "Upstream Engine::alloc() missing `if (mmq_)` allocation block")
        mmq_body = "\n".join(mmq_blocks)
        for field in ("d_ids_", "d_wts_", "d_slots_"):
            self.assertRegex(
                mmq_body,
                rf"\b{field}\s*=",
                f"Upstream Engine::alloc() `if (mmq_)` block missing `{field} = ...`",
            )

    def test_r1_fill_cache_and_runtime_consumer_parity_hip_and_musa(self) -> None:
        """Subset {R1, R3}: HIP & MUSA entry guard + consumer parity + live g++ CCT on BOTH modes."""
        errs: List[str] = []
        for mode_tag, src in (("HIP_CXX_HOST", self.hip_src), ("MUSA_HOST", self.musa_src)):
            fn = extract_function_def(src, "musa_fill_expert_cache")
            errs.extend(audit_fill_expert_cache(fn, mode_tag))
            errs.extend(audit_runtime_consumer_parity(src, mode_tag))
            if fn:
                errs.extend(compile_and_run_live_fill_cct(fn, mode_tag))
        self.assertEqual(errs, [], "R1 musa_fill_expert_cache / consumer parity failed:\n  - " + "\n  - ".join(errs))

    def test_r2_rocm_sym_tp2_engine_open_failclosed_and_full_product_cct(self) -> None:
        """Subset {R2, R3}: HIP hook registration, default-OFF first, ON fail-closed, 36-row live subprocess CCT."""
        errs: List[str] = []
        open_fn = extract_function_def(self.hip_src, "rocm_sym_tp2_engine_open")
        errs.extend(audit_rocm_sym_tp2_engine_open(open_fn))
        if not re.search(
            r'Engine4openERKNS0_7OptionsE.*rocm_sym_tp2_engine_open',
            strip_comments_preserve_len(self.hip_src),
        ):
            errs.append("R2_OPEN_HOOK_UNREGISTERED: Engine::open seam registration missing in HIP_CXX_HOST")
        if open_fn:
            errs.extend(compile_and_run_live_open_cct(open_fn, full_matrix=True))
        self.assertEqual(errs, [], "R2 rocm_sym_tp2_engine_open guard failed:\n  - " + "\n  - ".join(errs))

    def test_r4_adversarial_14_mutant_kill_matrix(self) -> None:
        """Subset {R4}: 0 FP on golden fixtures + 14/14 single-fault mutants killed statically & live."""
        # 1. Golden fixture zero-false-positive check (static + full live g++ CCT!)
        self.assertEqual(audit_fill_expert_cache(GOLDEN_FILL_FN, "GOLDEN"), [])
        self.assertEqual(compile_and_run_live_fill_cct(GOLDEN_FILL_FN, "GOLDEN"), [])
        self.assertEqual(audit_rocm_sym_tp2_engine_open(GOLDEN_OPEN_FN), [])
        self.assertEqual(compile_and_run_live_open_cct(GOLDEN_OPEN_FN, full_matrix=False), [])

        # 2. Fill-cache mutants (7 single-fault mutations; ALL killed statically AND by live g++ CCT)
        fill_mutants: List[Tuple[str, str, str]] = [
            (
                "M01_DROP_OPT_DUMP",
                GOLDEN_FILL_FN.replace("e->opt_.dump ||", ""),
                "R1_FILL_MISSING_DUMP_GUARD",
            ),
            (
                "M02_DROP_D_SLOTS",
                GOLDEN_FILL_FN.replace("!e->d_slots_ ||", ""),
                "R1_FILL_MISSING_D_SLOTS_GUARD",
            ),
            (
                "M03_DROP_D_IDS",
                GOLDEN_FILL_FN.replace("!e->d_ids_ ||", ""),
                "R1_FILL_MISSING_D_IDS_GUARD",
            ),
            (
                "M04_DROP_D_WTS",
                GOLDEN_FILL_FN.replace("!e->d_wts_ ||", ""),
                "R1_FILL_MISSING_D_WTS_GUARD",
            ),
            (
                "M05_BARE_RETURN_NO_ORIGINAL",
                GOLDEN_FILL_FN.replace(
                    "!gm::imma_u4_eligible_shape(e->n_ff_exp_, e->n_embd_)) {\n"
                    "        original_fill_expert_cache(e);\n"
                    "        return;\n"
                    "    }",
                    "!gm::imma_u4_eligible_shape(e->n_ff_exp_, e->n_embd_)) {\n"
                    "        return;\n"
                    "    }",
                ),
                "R1_FILL_GUARD_NO_ORIGINAL_CALL",
            ),
            (
                "M06_MISSING_RETURN_FALLTHROUGH",
                GOLDEN_FILL_FN.replace(
                    "!gm::imma_u4_eligible_shape(e->n_ff_exp_, e->n_embd_)) {\n"
                    "        original_fill_expert_cache(e);\n"
                    "        return;\n"
                    "    }",
                    "!gm::imma_u4_eligible_shape(e->n_ff_exp_, e->n_embd_)) {\n"
                    "        original_fill_expert_cache(e);\n"
                    "    }",
                ),
                "R1_FILL_GUARD_FALLTHROUGH_NO_RETURN",
            ),
            (
                "M07_GUARD_AFTER_ALLOC",
                GOLDEN_FILL_FN.replace(
                    "e->opt_.dump ||\n        !e->d_slots_ || !e->d_ids_ || !e->d_wts_ || ",
                    "",
                ).replace(
                    "(void)n_embd;",
                    "if (e->opt_.dump || !e->d_slots_ || !e->d_ids_ || !e->d_wts_) { original_fill_expert_cache(e); return; }\n    (void)n_embd;",
                ),
                "R1_FILL_MISSING_DUMP_GUARD",
            ),
        ]
        for mname, msrc, expected_rule in fill_mutants:
            errs = audit_fill_expert_cache(msrc, mname)
            self.assertTrue(
                any(expected_rule in e for e in errs),
                f"Mutant {mname} escaped static rule {expected_rule}; got errs={errs}",
            )
            cpp_errs = compile_and_run_live_fill_cct(msrc, mname)
            self.assertTrue(
                len(cpp_errs) > 0,
                f"Mutant {mname} escaped live g++ CCT behavioral check!",
            )

        # 3. Sym-TP2 engine_open mutants (7 single-fault mutations; ALL killed statically AND by live g++ CCT)
        open_mutants: List[Tuple[str, str, str]] = [
            (
                "M08_OPEN_GUARD_BEFORE_ENV",
                GOLDEN_OPEN_FN.replace(
                    "if (!gm::sym_tp2_enabled_by_env()) return original_engine_open(o);\n"
                    "    if (o.dump || std::min<int64_t>(o.prompt_batch, o.max_context) < kStageRows) {",
                    "if (o.dump || std::min<int64_t>(o.prompt_batch, o.max_context) < kStageRows) {",
                ).replace(
                    "        std::abort();\n    }",
                    "        std::abort();\n    }\n    if (!gm::sym_tp2_enabled_by_env()) return original_engine_open(o);",
                ),
                "R2_OPEN_GUARD_PRECEDES_ENV_GATE",
            ),
            (
                "M09_OPEN_DROP_DUMP",
                GOLDEN_OPEN_FN.replace("o.dump || ", ""),
                "R2_OPEN_MISSING_DUMP_GUARD",
            ),
            (
                "M10_OPEN_DROP_STAGE_ROWS",
                GOLDEN_OPEN_FN.replace(" || std::min<int64_t>(o.prompt_batch, o.max_context) < kStageRows", ""),
                "R2_OPEN_MISSING_STAGE_ROWS_GUARD",
            ),
            (
                "M11_OPEN_ONLY_PROMPT_BATCH_NO_MAX_CTX",
                GOLDEN_OPEN_FN.replace("std::min<int64_t>(o.prompt_batch, o.max_context)", "o.prompt_batch"),
                "R2_OPEN_MISSING_MIN_MAX_CONTEXT",
            ),
            (
                "M12_OPEN_OFF_BY_ONE_LEQ",
                GOLDEN_OPEN_FN.replace("< kStageRows", "<= kStageRows"),
                "R2_OPEN_OFF_BY_ONE_STAGE_ROWS",
            ),
            (
                "M13_OPEN_SILENT_RETURN_NO_ABORT",
                GOLDEN_OPEN_FN.replace("std::abort();", "return original_engine_open(o);"),
                "R2_OPEN_MISSING_ABORT",
            ),
            (
                "M14_OPEN_ABORT_WITHOUT_DIAG_TOKEN",
                GOLDEN_OPEN_FN.replace("HERD_ROCM_SYM_TP2=1", "sym-tp2"),
                "R2_OPEN_MISSING_STDERR_DIAG",
            ),
        ]
        for mname, msrc, expected_rule in open_mutants:
            errs = audit_rocm_sym_tp2_engine_open(msrc)
            self.assertTrue(
                any(expected_rule in e for e in errs),
                f"Mutant {mname} escaped static rule {expected_rule}; got errs={errs}",
            )
            cpp_errs = compile_and_run_live_open_cct(msrc, full_matrix=False)
            self.assertTrue(
                len(cpp_errs) > 0,
                f"Mutant {mname} escaped live g++ subprocess CCT check!",
            )


if __name__ == "__main__":
    unittest.main()
