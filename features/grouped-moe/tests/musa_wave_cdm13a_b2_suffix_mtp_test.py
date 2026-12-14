#!/usr/bin/env python3
"""Adversarial CCT + live C++17 History/SuffixDrafter oracle + B=2 state-machine
simulator + Meta-QA suite for Wave CDM-13A (`B=2` 0-VRAM `MTP 1-step + CPU
SuffixDrafter` hybrid multi-step speculation, `wlen=2..4`).

Ordered Requirements (Algorithm G axes, error-prone subsets prioritized):
  R1_BUILD_AND_HEADER :
      - `features/grouped-moe/CMakeLists.txt` adds header-only
        `features/batch-copy-draft/src` to `PRIVATE_INCLUDE_DIRS` and NEVER
        links `batch-copy-draft` / `herd_feature_batch-copy-draft` (zero library
        coupling, preserves `verify_modules.py`).
      - `features/grouped-moe/src/seams.cpp` includes `"history.hpp"` and
        instantiates `herd::batch_copy::History` (which wraps
        `strata::spec::SuffixDrafter`).
  R2_GATING_AND_CAPACITY_CLAMP :
      - `HERD_MUSA_B2_SUFFIX_MTP` env gate (default enabled `"1"`, `"0"` disables).
      - `HERD_MUSA_B2_SUFFIX_MAX` env override clamped to `[0, 2]` and bounded by
        `max_wlen - 2`.
      - Runtime `--lookup` gate (`lookup > 0`): when `--lookup 0`, zero suffix
        queries, `wlen <= 2`, 100% original `DRW2` path (NEVER hardcoded enabled).
        NOTE: Upstream `Engine::Options` has no `opt_.lookup` field; `--lookup`
        is captured from `Session::Session(..., int lookup)` and must reach
        `musa_sym_pp_bgen_mtp_tiktok` cleanly (e.g. parameter or weak symbol).
      - Restricted to `N == 2 && !b2_wlen3_ready` and safely isolated from
        `use_gpu0_draft` (which only supports `wlen <= 2`).
      - Dynamic capacity validation & clamping to `max_wlen <= 4`: verifies
        `opt_.window`, `rows_` / `sym_pp_can_take_pair`, `wlogits_rows_`,
        `card_rows()`, multi-slot snapshot capacity (`snap_`/`snap_places_` and
        `step_snap_`/`opt_.batch`), assigns multi-slot snapshots to `S[0]`/`S[1]`,
        and ensures `dr0_dst >= max_wlen` (zero `h_picks_` race with `stage1(nxt)`).
  R3_WINDOW4_BOOKKEEPING_DRW2_ISOLATION :
      - `TikMtpSlot::toks` width >= 4; `PendingEmit::toks` width >= 4 and
        `record_one` does NOT truncate at `< 3`.
      - `emit_mtp_slot` verifies & accepts 1..4 tokens cleanly, updates `sl.held`,
        `sl.next`, and `append`s the newly accepted `kept` tokens into the slot's
        `History`; initial slot `sl.held` seeds `History` at burst entry.
      - Suffix lookup calls `propose_after` with the 2-token uncommitted tail
        `{sl_cur.next, g_next}` (count=2), NOT missing `sl_cur.next`.
      - `DRW2` fast path strictly guarded by `wlen == 2`; any `wlen > 2` (3 or 4)
        MUST take general `keep_gpu1` + `launch_draft_slot` so `blk.40` KV and
        `hn_[0]` remain 100% exact across `kept in {1, 2, 3, 4}`.
      - Per-candidate boundary guard (`can_guess_k` for `k=2,3`): enforces
        `sl.produced + k < sl.max_new`, `sl.held.size() + k + 2 <= max_context()`,
        `pos + k + 1 <= opt_.max_context`, and `!image_at(pos + k)`.
      - `sym_pp_window_stage0` keeps `row0_preloaded` safe for `t == 4`
        (`if (row0_preloaded && t > 3) row0_preloaded = false;` or >=4-row preload).
  R4_LIVE_CPP_ORACLE_AND_CCT_SIM :
      - Compiles real `features/batch-copy-draft/src/history.hpp` + upstream
        `suffix_drafter.cpp` via `g++ -std=c++20` and cross-checks `propose_after`
        output token-for-token against our Python model.
      - Table-driven Constrained Combinatorial Testing (14 feasible rows across
        6 Algorithm-G axes) of the full B=2 Tik-Tok `MTP 1-step + SuffixDrafter`
        state machine: asserts 0-token divergence vs greedy oracle, zero OOB/race
        violations, >= 3.0 tok/beat on repetitive workloads, zero degradation and
        DRW2 preservation on non-repetitive & `--lookup 0` workloads.
  R5_META_QA_GOLDENS_AND_MUTANTS :
      - 2 stylistically distinct compliant Goldens (0% false positive rate).
      - 12 targeted single-fault adversarial mutants (100% deterministic kill rate).
"""

from __future__ import annotations

import os
import pathlib
import re
import subprocess
import tempfile
import unittest
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
GROUPED_MOE_DIR = REPO_ROOT / "features" / "grouped-moe"
CMAKE_GROUPED_MOE = GROUPED_MOE_DIR / "CMakeLists.txt"
SRC_SEAMS = GROUPED_MOE_DIR / "src" / "seams.cpp"
HDR_HISTORY = REPO_ROOT / "features" / "batch-copy-draft" / "src" / "history.hpp"
UPSTREAM_INC = REPO_ROOT / "third_party" / "upstream" / "engine" / "include"
UPSTREAM_SUFFIX_CPP = (
    REPO_ROOT / "third_party" / "upstream" / "engine" / "src" / "spec" / "suffix_drafter.cpp"
)

ENV_SUFFIX_MTP = "HERD_MUSA_B2_SUFFIX_MTP"
ENV_SUFFIX_MAX = "HERD_MUSA_B2_SUFFIX_MAX"

ORDERED_REQS = (
    "R1_BUILD_AND_HEADER",
    "R2_GATING_AND_CAPACITY_CLAMP",
    "R3_WINDOW4_BOOKKEEPING_DRW2_ISOLATION",
    "R4_LIVE_CPP_ORACLE_AND_CCT_SIM",
    "R5_META_QA_GOLDENS_AND_MUTANTS",
)


# =============================================================================
# C/C++ & CMake lexical / brace-balanced parsing utilities
# =============================================================================


def strip_cpp_comments(src: str) -> str:
    """Strip // and /* */ comments while preserving string/char literals and newlines."""
    out: List[str] = []
    i = 0
    n = len(src)
    while i < n:
        ch = src[i]
        if ch in ('"', "'"):
            q = ch
            out.append(ch)
            i += 1
            while i < n:
                c = src[i]
                out.append(c)
                i += 1
                if c == "\\" and i < n:
                    out.append(src[i])
                    i += 1
                elif c == q:
                    break
            continue
        if ch == "/" and i + 1 < n and src[i + 1] == "/":
            i += 2
            while i < n and src[i] != "\n":
                i += 1
            continue
        if ch == "/" and i + 1 < n and src[i + 1] == "*":
            i += 2
            while i + 1 < n and not (src[i] == "*" and src[i + 1] == "/"):
                if src[i] == "\n":
                    out.append("\n")
                i += 1
            i += 2
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def strip_cmake_comments(src: str) -> str:
    return "\n".join(re.sub(r"#.*$", "", ln) for ln in src.splitlines())


def extract_function_body(clean: str, fn_name: str) -> Optional[str]:
    """Return balanced `{ ... }` body for C++ function `fn_name(...) { ... }` handling nested parens."""
    for m in re.finditer(rf"\b{re.escape(fn_name)}\s*\(", clean):
        i = m.end() - 1
        n = len(clean)
        pdepth = 0
        while i < n:
            ch = clean[i]
            if ch in ('"', "'"):
                q = ch
                i += 1
                while i < n:
                    c = clean[i]
                    i += 1
                    if c == "\\" and i < n:
                        i += 1
                    elif c == q:
                        break
                continue
            if ch == "(":
                pdepth += 1
            elif ch == ")":
                pdepth -= 1
                if pdepth == 0:
                    i += 1
                    break
            i += 1
        if pdepth != 0:
            continue
        # Skip whitespace / qualifiers / trailing return / noexcept up to '{' or ';'
        while i < n and clean[i] not in "{;":
            i += 1
        if i >= n or clean[i] != "{":
            continue
        depth = 0
        start = i
        while i < n:
            ch = clean[i]
            if ch in ('"', "'"):
                q = ch
                i += 1
                while i < n:
                    c = clean[i]
                    i += 1
                    if c == "\\" and i < n:
                        i += 1
                    elif c == q:
                        break
                continue
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    return clean[start : i + 1]
            i += 1
    return None


def extract_call_args_span(clean: str, anchor_pattern: str) -> Optional[Tuple[int, int, str]]:
    """Return `(match_start, close_paren_end, inner_args)` for a call matching `anchor_pattern` ending with `(`."""
    m = re.search(anchor_pattern, clean, re.S)
    if not m:
        return None
    i = m.end() - 1
    n = len(clean)
    if i >= n or clean[i] != "(":
        return None
    start_inner = i + 1
    pdepth = 0
    while i < n:
        ch = clean[i]
        if ch in ('"', "'"):
            q = ch
            i += 1
            while i < n:
                c = clean[i]
                i += 1
                if c == "\\" and i < n:
                    i += 1
                elif c == q:
                    break
            continue
        if ch == "(":
            pdepth += 1
        elif ch == ")":
            pdepth -= 1
            if pdepth == 0:
                return (m.start(), i + 1, clean[start_inner:i])
        i += 1
    return None


def split_top_level_args(args_str: str) -> List[str]:
    """Split comma-separated C++ call arguments respecting nested `()`, `[]`, `{}`."""
    out: List[str] = []
    buf: List[str] = []
    depth = 0
    for ch in args_str:
        if ch in "([{":
            depth += 1
            buf.append(ch)
        elif ch in ")]}":
            depth = max(0, depth - 1)
            buf.append(ch)
        elif ch == "," and depth == 0:
            out.append("".join(buf).strip())
            buf = []
        else:
            buf.append(ch)
    tail = "".join(buf).strip()
    if tail:
        out.append(tail)
    return out


def extract_brace_body(clean: str, anchor_pattern: str) -> Optional[str]:
    """Return balanced `{ ... }` body (inclusive) for the first match of `anchor_pattern`."""
    m = re.search(anchor_pattern, clean, re.S)
    if not m:
        return None
    i = clean.find("{", m.end() - 1)
    if i < 0:
        return None
    depth = 0
    n = len(clean)
    start = i
    while i < n:
        ch = clean[i]
        if ch in ('"', "'"):
            q = ch
            i += 1
            while i < n:
                c = clean[i]
                i += 1
                if c == "\\" and i < n:
                    i += 1
                elif c == q:
                    break
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return clean[start : i + 1]
        i += 1
    return None


def extract_cmake_clause(clean_cmake: str, keyword: str) -> str:
    """Extract tokens belonging to a CMake keyword inside `herd_declare_feature(...)`."""
    m = re.search(r"\bherd_declare_feature\s*\((.*?)\)", clean_cmake, re.S)
    if not m:
        return ""
    body = m.group(1)
    kw_pat = (
        r"\b(?:OPTION|DEFAULT|SUMMARY|DEPENDS|OBJECTS|API_SOURCES|HIP_SOURCES|CUDA_SOURCES|"
        r"PUBLIC_INCLUDE_DIRS|PRIVATE_INCLUDE_DIRS|LINK_PUBLIC|LINK_PRIVATE|"
        r"API_LINK_PUBLIC|API_LINK_PRIVATE|COMPILE_DEFINITIONS|HOOK_UPSTREAM_TUS)\b"
    )
    km = re.search(rf"\b{re.escape(keyword)}\b(.*?)(?={kw_pat}|\Z)", body, re.S)
    return km.group(1) if km else ""


# =============================================================================
# R1 / R2 / R3 Contract Auditors (semantic, zero-spaghetti, mutant-killing)
# =============================================================================


def audit_r1_build_and_header(cmake_src: str, seams_src: str) -> List[str]:
    errs: List[str] = []
    cm = strip_cmake_comments(cmake_src)
    seams = strip_cpp_comments(seams_src)

    # 1) PRIVATE_INCLUDE_DIRS must expose batch-copy-draft/src (header-only history.hpp)
    priv_inc = extract_cmake_clause(cm, "PRIVATE_INCLUDE_DIRS")
    if not re.search(
        r"(?:\$\{(?:CMAKE_SOURCE_DIR|PROJECT_SOURCE_DIR)\}/features|\.\.)/batch-copy-draft/src\b",
        priv_inc,
    ):
        errs.append(
            "R1_CMAKE_MISSING_HISTORY_INCLUDE: grouped-moe CMakeLists.txt PRIVATE_INCLUDE_DIRS "
            "must include `${CMAKE_SOURCE_DIR}/features/batch-copy-draft/src` for header-only history.hpp"
        )

    # 2) NEVER link or depend on batch-copy-draft library (preserve feature decoupling!)
    for kw in ("DEPENDS", "LINK_PRIVATE", "LINK_PUBLIC", "API_LINK_PRIVATE", "API_LINK_PUBLIC"):
        clause = extract_cmake_clause(cm, kw)
        if re.search(r"batch-copy-draft", clause):
            errs.append(
                f"R1_CMAKE_FORBIDDEN_LINK: grouped-moe {kw} must NOT link/depend on batch-copy-draft"
            )
    if re.search(r"target_link_libraries\s*\([^)]*batch-copy-draft", cm, re.S):
        errs.append(
            "R1_CMAKE_FORBIDDEN_TARGET_LINK: target_link_libraries must NOT link batch-copy-draft"
        )

    # 3) seams.cpp includes history.hpp and uses History or SuffixDrafter
    if not re.search(r'#\s*include\s*"(?:[^"]*/)?history\.hpp"', seams):
        errs.append(
            'R1_SEAMS_MISSING_HISTORY_INCLUDE: features/grouped-moe/src/seams.cpp must `#include "history.hpp"`'
        )
    if not re.search(
        r"\b(?:herd::batch_copy::History|batch_copy::History|strata::spec::SuffixDrafter|SuffixDrafter)\b",
        seams,
    ):
        errs.append(
            "R1_SEAMS_MISSING_HISTORY_TYPE: seams.cpp must instantiate `herd::batch_copy::History` "
            "(or `strata::spec::SuffixDrafter`)"
        )
    return errs


def audit_r2_gating_and_capacity(seams_src: str) -> List[str]:
    errs: List[str] = []
    clean = strip_cpp_comments(seams_src)
    fn_body = extract_function_body(clean, "musa_sym_pp_bgen_mtp_tiktok")
    if fn_body is None:
        return ["R2_TIKTOK_FN_MISSING: musa_sym_pp_bgen_mtp_tiktok definition not found"]

    # 1) HERD_MUSA_B2_SUFFIX_MTP env gate (default ON unless "0")
    if f'"{ENV_SUFFIX_MTP}"' not in fn_body and f'"{ENV_SUFFIX_MTP}"' not in clean:
        errs.append(f"R2_ENV_MTP_MISSING: missing `{ENV_SUFFIX_MTP}` env gate (default 1, '0' disables)")
    else:
        m_env = re.search(
            rf'getenv\s*\(\s*"{ENV_SUFFIX_MTP}"\s*\).*?;(?:\s*return[^;]*;|\s*if[^}}]*}})?',
            clean,
            re.S,
        )
        # Ensure `"0"` actually disables rather than always returning true
        env_window = clean[m_env.start() : m_env.start() + 260] if m_env else ""
        if not re.search(r"['\"]0['\"]", env_window):
            errs.append(
                f"R2_ENV_MTP_NO_ZERO_DISABLE: `{ENV_SUFFIX_MTP}` parser must disable when set to '0'"
            )

    # 2) HERD_MUSA_B2_SUFFIX_MAX env override clamped to [0, 2]
    if f'"{ENV_SUFFIX_MAX}"' not in clean:
        errs.append(f"R2_ENV_MAX_MISSING: missing `{ENV_SUFFIX_MAX}` env override")
    else:
        m_max = re.search(rf'getenv\s*\(\s*"{ENV_SUFFIX_MAX}"\s*\)', clean)
        max_win = clean[m_max.start() : m_max.start() + 360] if m_max else ""
        has_clamp_0_2 = bool(
            re.search(r"std::clamp\s*(?:<[^>]+>)?\s*\([^,]+,\s*0\s*,\s*2\s*\)", max_win)
            or (
                re.search(r"std::min\s*(?:<[^>]+>)?\s*\([^)]*,\s*2\s*\)|>\s*2\b", max_win)
                and re.search(r"std::max\s*(?:<[^>]+>)?\s*\(\s*0\s*,|<\s*0\b", max_win)
            )
        )
        if not has_clamp_0_2:
            errs.append(
                f"R2_ENV_MAX_UNCLAMPED: `{ENV_SUFFIX_MAX}` must be strictly clamped to [0, 2]"
            )

    # 3) Runtime `--lookup` gate (`lookup > 0`) — NEVER hardcoded always-on!
    # Accept clean lookup acquisition via: parameter/member/weak symbol/opt_.lookup,
    # and require a real runtime positive check inside musa_sym_pp_bgen_mtp_tiktok.
    has_lookup_var = bool(
        re.search(
            r"\b(?:[a-zA-Z0-9_]*lookup[a-zA-Z0-9_]*)\s*>\s*0\b|"
            r"\b(?:[a-zA-Z0-9_]*lookup[a-zA-Z0-9_]*)\s*<=\s*0\b|"
            r"\b(?:[a-zA-Z0-9_]*lookup[a-zA-Z0-9_]*)\s*>=\s*1\b",
            fn_body,
        )
    )
    # Anti-cheat: reject hardcoded `const int lookup = 3;` without reading runtime source
    hardcoded_only = bool(
        re.search(r"\bconst(?:expr)?\s+int\s+[a-zA-Z0-9_]*lookup[a-zA-Z0-9_]*\s*=\s*[1-9]\d*\s*;", fn_body)
        and not re.search(
            r"opt_\.lookup|configured_lookup|session_lookup|bgen_lookup|musa_.*lookup\s*\(|"
            r"int\s+[a-zA-Z0-9_]*lookup\s*[,)]",
            clean,
        )
    )
    if not has_lookup_var or hardcoded_only:
        errs.append(
            "R2_LOOKUP_GATE_MISSING: musa_sym_pp_bgen_mtp_tiktok must gate suffix speculation on "
            "runtime `lookup > 0` (zero queries and wlen<=2 when `--lookup 0`)"
        )

    # 4) Gated to N == 2, !b2_wlen3_ready, and isolated from use_gpu0_draft
    has_n2_not_wlen3 = bool(
        re.search(r"\bN\s*==\s*2\b", fn_body)
        and re.search(r"!\s*b2_wlen3_ready\b", fn_body)
    )
    if not has_n2_not_wlen3:
        errs.append(
            "R2_N2_WLEN3_GATE_MISSING: suffix MTP must be gated by `N == 2` and `!b2_wlen3_ready`"
        )
    has_gpu0_isolation = bool(
        re.search(r"!\s*use_gpu0_draft\b", fn_body)
        or re.search(r"!\s*b2_suffix\w*\b[^;]*musa_gpu0_draft_lookup", fn_body, re.S)
        or re.search(r"!\s*sym_pp_gpu0_draft\w*\b", fn_body)
    )
    if not has_gpu0_isolation:
        errs.append(
            "R2_GPU0_DRAFT_ISOLATION_MISSING: suffix MTP (wlen>2) must be mutually exclusive "
            "with `use_gpu0_draft` (which only supports wlen<=2)"
        )

    # 5) Capacity validation & clamping to max_wlen <= 4 (window, rows, wlogits_rows, card_rows, snap)
    # Require explicit checks supporting wlen up to 4 (or dynamic max_wlen clamped <= 4)
    has_max_wlen_clamp4 = bool(
        re.search(
            r"(?:std::min\s*(?:<[^>]+>)?\s*\([^;]*,\s*4\s*\)|"
            r"std::clamp\s*(?:<[^>]+>)?\s*\([^;]*,\s*[12]\s*,\s*4\s*\)|"
            r"\bmax_wlen\b[^;]*<=\s*4|"
            r"for\s*\(\s*int\s+\w+\s*=\s*4\s*;\s*\w+\s*>=\s*3)",
            fn_body,
        )
    )
    if not has_max_wlen_clamp4:
        errs.append(
            "R2_MAX_WLEN_CLAMP4_MISSING: must compute and clamp `max_wlen <= 4` from engine capacities"
        )

    # Multi-slot snapshot check & assignment when suffix MTP is enabled
    has_snap_check = bool(
        re.search(r"e0\.snap_places_\s*>=", fn_body)
        and re.search(r"e1->snap_places_\s*>=", fn_body)
        and re.search(r"e0\.opt_\.batch\b", fn_body)
        and re.search(r"e1->opt_\.batch\b", fn_body)
    )
    # Check that S[idx].snap0/snap1 uses multi-slot arena (e0.snap_ / e0.step_snap_) not only when b2_wlen3_ready
    m_snap_assign = re.search(r"if\s*\(([^)]*b2_wlen3_ready[^)]*)\)\s*\{[^}]*S\[size_t\(idx\)\]\.snap0", fn_body, re.S)
    uses_multislot_snap = bool(
        m_snap_assign
        and re.search(r"\|\|", m_snap_assign.group(1))
    ) or bool(
        re.search(r"(?:use_multislot_snap|multi_snap|need_multi_snap|max_wlen\s*>\s*2)\b[^;]*\?[^;]*e0\.snap_", fn_body, re.S)
    )
    if not (has_snap_check and uses_multislot_snap):
        errs.append(
            "R2_MULTISLOT_SNAP_MISSING: wlen>2 requires verifying snap_places_ & step_snap_ "
            "capacity and assigning multi-slot arenas (`e.snap_` / `e.step_snap_`) to S[0]/S[1]"
        )

    # Check engine row/wlogits/card capacities for suffix max_wlen (not just hardcoded 3)
    has_cap_fields = all(
        re.search(pat, fn_body)
        for pat in (
            r"e0\.opt_\.window\b",
            r"e1->opt_\.window\b",
            r"e0\.wlogits_rows_\b",
            r"e1->wlogits_rows_\b",
            r"e0\.card_rows\(\)",
            r"e1->card_rows\(\)",
            r"sym_pp_can_take_pair\s*\(\s*&e0\s*,",
        )
    )
    if not has_cap_fields:
        errs.append(
            "R2_CAPACITY_CHECKS_INCOMPLETE: must check opt_.window, wlogits_rows_, card_rows(), "
            "and sym_pp_can_take_pair(&e0, k) (rows_) before enabling wlen>2"
        )

    # 6) dr0_dst MUST NOT collide with stage1(nxt) picks [0 .. max_wlen - 1]!
    m_dr0 = re.search(r"\bconst\s+int\s+dr0_dst\s*=\s*([^;]+);", fn_body)
    if not m_dr0:
        errs.append("R2_DR0_DST_MISSING: `const int dr0_dst = ...;` not found")
    else:
        dr0_expr = m_dr0.group(1)
        # Old code was `b2_wlen3_ready ? 3 : 2;` which collides when wlen == 3 or 4!
        if re.fullmatch(r"\s*b2_wlen3_ready\s*\?\s*3\s*:\s*2\s*", dr0_expr) or re.fullmatch(
            r"\s*[23]\s*", dr0_expr
        ):
            errs.append(
                f"R2_DR0_DST_COLLISION: `dr0_dst = {dr0_expr.strip()}` collides with "
                "stage1(nxt) writing h_picks_[0..wlen-1] when wlen is 3 or 4; must be >= max_wlen"
            )
        # Also verify e1->wlogits_rows_ > dr0_dst (i.e. >= max_wlen + 1)
        if not re.search(
            r"e1->wlogits_rows_\s*(?:>=\s*(?:[a-zA-Z_]\w*\s*\+\s*1|5)|>\s*dr0_dst)",
            fn_body,
        ):
            errs.append(
                "R2_WLOGITS_DR0_GUARD_MISSING: must require `e1->wlogits_rows_ >= max_wlen + 1` (or `> dr0_dst`)"
            )

    return errs


def audit_r3_window4_bookkeeping_and_drw2(seams_src: str) -> List[str]:
    errs: List[str] = []
    clean = strip_cpp_comments(seams_src)
    fn_body = extract_function_body(clean, "musa_sym_pp_bgen_mtp_tiktok")
    if fn_body is None:
        return ["R3_TIKTOK_FN_MISSING: musa_sym_pp_bgen_mtp_tiktok definition not found"]

    # 1) TikMtpSlot::toks width >= 4
    slot_body = extract_brace_body(fn_body, r"\bstruct\s+TikMtpSlot\s*\{")
    if not slot_body:
        errs.append("R3_TIKSLOT_MISSING: struct TikMtpSlot not found")
    else:
        m_t = re.search(r"\bint32_t\s+toks\s*\[\s*(\d+)\s*\]", slot_body)
        m_arr = re.search(r"std::array\s*<\s*int32_t\s*,\s*(\d+)\s*>\s+toks\b", slot_body)
        width = int(m_t.group(1)) if m_t else (int(m_arr.group(1)) if m_arr else 0)
        if width < 4:
            errs.append(f"R3_TIKSLOT_TOKS_TOO_NARROW: TikMtpSlot::toks width={width}, must be >= 4")

    # 2) PendingEmit::toks width >= 4 AND record_one does not truncate at < 3
    pe_body = extract_brace_body(fn_body, r"\bstruct\s+PendingEmit\s*\{")
    if not pe_body:
        errs.append("R3_PENDING_EMIT_MISSING: struct PendingEmit not found")
    else:
        m_p = re.search(r"\bint32_t\s+toks\s*\[\s*(\d+)\s*\]", pe_body)
        m_pa = re.search(r"std::array\s*<\s*int32_t\s*,\s*(\d+)\s*>\s+toks\b", pe_body)
        pwidth = int(m_p.group(1)) if m_p else (int(m_pa.group(1)) if m_pa else 0)
        if pwidth < 4:
            errs.append(f"R3_PENDING_EMIT_TOO_NARROW: PendingEmit::toks width={pwidth}, must be >= 4")

    emit_body = extract_brace_body(fn_body, r"\bauto\s+emit_mtp_slot\s*=\s*\[&\]\s*\([^)]*\)\s*\{")
    if not emit_body:
        errs.append("R3_EMIT_SLOT_MISSING: emit_mtp_slot lambda not found")
    else:
        if re.search(r"pe\.n_toks\s*<\s*3\b", emit_body):
            errs.append(
                "R3_PENDING_EMIT_TRUNC3: emit_mtp_slot still guards `pe.n_toks < 3`, silently "
                "dropping the 4th accepted token on wlen==4!"
            )
        # Must handle wlen up to 4 (loop over wlen OR explicit wlen >= 4)
        handles_wlen4 = bool(
            re.search(r"for\s*\([^;]*;\s*\w+\s*<\s*slot_st\.wlen\b", emit_body)
            or re.search(r"slot_st\.wlen\s*>=\s*4\b", emit_body)
        )
        if not handles_wlen4:
            errs.append(
                "R3_EMIT_NO_WLEN4: emit_mtp_slot must verify/accept up to wlen==4 tokens "
                "(loop `< slot_st.wlen` or explicit `wlen >= 4`)"
            )
        # Must append accepted tokens into History/SuffixDrafter (either inside emit_mtp_slot or right after)
        has_append_in_emit = bool(re.search(r"\.append\s*\(|->append\s*\(", emit_body))
        has_append_in_fn = bool(re.search(r"\.append\s*\(|->append\s*\(", fn_body))
        if not has_append_in_emit:
            # Allow append immediately after emit_mtp_slot if there are >=2 append sites (seed + update)
            appends = re.findall(r"(?:\.|->)append\s*\(", fn_body)
            if len(appends) < 2:
                errs.append(
                    "R3_HISTORY_APPEND_MISSING: accepted tokens must be appended to History/SuffixDrafter "
                    "on every beat (and seeded from initial sl.held)"
                )
        elif not has_append_in_fn:
            errs.append("R3_HISTORY_APPEND_MISSING: no `.append(...)` call found")

    # 3) History seeding from initial `sl.held`
    has_seed = bool(
        re.search(r"held\.data\(\)\s*,\s*[^;]*held\.size\(\)", fn_body)
        or re.search(r"\.append\s*\([^;]*held\b", fn_body)
    )
    if not has_seed:
        errs.append(
            "R3_HISTORY_SEED_MISSING: slot History/SuffixDrafter must be seeded from initial `sl.held`"
        )

    # 4) propose_after MUST pass 2-token uncommitted tail `{sl_cur.next, g_next}` (count == 2)
    prop_span = extract_call_args_span(fn_body, r"(?:\.|->)propose_after\s*\(")
    if not prop_span:
        errs.append("R3_PROPOSE_AFTER_MISSING: missing `propose_after(...)` call for suffix continuation")
    else:
        p_start, p_end, p_inner = prop_span
        args = split_top_level_args(p_inner)
        if len(args) < 4:
            errs.append(f"R3_PROPOSE_AFTER_ARITY: expected 4 args to propose_after, got {len(args)}")
        else:
            extra_arg, count_arg = args[0], args[1]
            ctx_start = max(0, p_start - 400)
            ctx = fn_body[ctx_start:p_end]
            has_both_tail_toks = bool(
                re.search(r"sl_cur\.next|slots\[[^\]]+\]\.next", ctx)
                and re.search(r"\bg_next\b|\bg\b", ctx)
            )
            bad_single_extra = bool(re.fullmatch(r"1", count_arg))
            if bad_single_extra or not has_both_tail_toks:
                errs.append(
                    f"R3_PROPOSE_AFTER_BAD_TAIL: propose_after({p_inner}) must pass "
                    "the 2-token uncommitted tail `{sl_cur.next, g_next}` (count=2), not a 1-token tail!"
                )

    # 5) DRW2 strict isolation: NEVER enter DRW2 when wlen > 2!
    m_drw2 = re.search(r"\bconst\s+bool\s+try_drw2\s*=\s*([^;]+);", fn_body, re.S)
    # Note: there are two `try_drw2` sites (gpu0_draft branch + native N==2 branch). Audit ALL!
    drw2_sites = list(re.finditer(r"\bconst\s+bool\s+try_drw2\s*=\s*([^;]+);", fn_body, re.S))
    if not drw2_sites:
        errs.append("R3_DRW2_SITE_MISSING: `try_drw2` check not found")
    else:
        for idx, dm in enumerate(drw2_sites):
            expr = dm.group(1)
            if not re.search(r"wlen\s*==\s*2\b", expr):
                errs.append(
                    f"R3_DRW2_WLEN_GUARD_MISSING: try_drw2 site #{idx} missing `wlen == 2` guard "
                    "(wlen>2 MUST take general keep_gpu1 + launch_draft_slot!)"
                )
            if not re.search(r"kept_cur\s*==\s*2\b", expr):
                errs.append(
                    f"R3_DRW2_KEPT_GUARD_MISSING: try_drw2 site #{idx} missing `kept_cur == 2` guard"
                )

    # 6) Per-candidate boundary guard (`can_guess_k` or explicit k=2,3 checks for all 4 bounds)
    # Check inside `musa_sym_pp_bgen_mtp_tiktok` for a generalized `can_guess_k` (or `can_guess_step3` /
    # loop checking produced + k < max_new, held.size() + k + 2 <= max_context(), pos + k + 1 <= max_context, image_at(pos + k)).
    has_k_prod = bool(
        re.search(r"\.produced\s*\+\s*(?:[a-zA-Z_]\w*|3)\s*(?:<|>=)\s*[a-zA-Z_]\w*\.max_new", fn_body)
    )
    has_k_held = bool(
        re.search(
            r"held\.size\(\)\s*\)?\s*\+\s*(?:(?:size_t|int64_t|long\s+long)?\s*\(?\s*[a-zA-Z_]\w*\s*\)?\s*\+\s*2|2\s*\+\s*(?:size_t|int64_t|long\s+long)?\s*\(?\s*[a-zA-Z_]\w*\s*\)?|5)\s*(?:<=|>)\s*e0\.max_context\(\)",
            fn_body,
        )
    )
    has_k_pos = bool(
        re.search(
            r"[a-zA-Z0-9_]*pos[a-zA-Z0-9_]*\s*\+\s*(?:[a-zA-Z_]\w*\s*\+\s*1|1\s*\+\s*[a-zA-Z_]\w*|4)\s*(?:<=|>)\s*e0\.opt_\.max_context",
            fn_body,
        )
    )
    has_k_img = bool(
        re.search(
            r"(?:image_at|seq_has_image)\s*\([^)]*[a-zA-Z0-9_]*pos[a-zA-Z0-9_]*\s*\+\s*(?:[a-zA-Z_]\w*|3)\s*\)",
            fn_body,
        )
    )
    if not (has_k_prod and has_k_held and has_k_pos and has_k_img):
        missing = [
            name
            for name, ok in (
                ("produced+k<max_new", has_k_prod),
                ("held.size()+k+2<=max_context()", has_k_held),
                ("pos+k+1<=opt_.max_context", has_k_pos),
                ("!image_at(pos+k)", has_k_img),
            )
            if not ok
        ]
        errs.append(
            "R3_CANDIDATE_BOUNDS_INCOMPLETE: missing per-candidate boundary guard(s) for k>=2: "
            + ", ".join(missing)
        )

    # 7) sym_pp_window_stage0 row0_preloaded safety for t == 4
    win0_body = extract_function_body(clean, "sym_pp_window_stage0")
    if win0_body is None:
        errs.append("R3_WIN0_MISSING: sym_pp_window_stage0 not found")
    else:
        has_t3_fallback = bool(
            re.search(r"if\s*\(\s*row0_preloaded\s*&&\s*t\s*>\s*3\s*\)\s*row0_preloaded\s*=\s*false\s*;", win0_body)
        )
        preload_body = extract_function_body(clean, "sym_pp_preload_stage0_row0") or ""
        preload_cap_ge4 = bool(
            re.search(r"sym_pp_host_r\s*\(\s*slot\s*,\s*(?:[4-9]\d*|size_t\([4-9]\d*\))u?\s*\*\s*r_row", preload_body)
            and re.search(r"sym_pp_host_at\s*\(\s*0\s*,\s*slot\s*,\s*(?:[89]|1\d)u?\s*\)", preload_body)
        )
        if not (has_t3_fallback or preload_cap_ge4):
            errs.append(
                "R3_ROW0_PRELOAD_UNSAFE_T4: sym_pp_window_stage0 must guard `if (row0_preloaded && t > 3) "
                "row0_preloaded = false;` (or preload >=4 rows) so t==4 never skips row0 H2D or corrupts h_r!"
            )

    return errs


# =============================================================================
# R4: Exact Python Reference Model of upstream `strata::spec::SuffixDrafter`
#     + `herd::batch_copy::History` + B=2 Tik-Tok Hybrid State Machine Simulator
# =============================================================================


def _mix64(x: int) -> int:
    m = (1 << 64) - 1
    x &= m
    x ^= x >> 33
    x = (x * 0xFF51AFD7ED558CCD) & m
    x ^= x >> 33
    x = (x * 0xC4CEB9FE1A85EC53) & m
    return (x ^ (x >> 33)) & m


class PySuffixDrafter:
    """Bit-exact Python mirror of `third_party/upstream/engine/src/spec/suffix_drafter.cpp`."""

    WAYS = 4

    def __init__(self, min_match: int = 3, max_match: int = 64, capacity_tokens: int = 1 << 16):
        self.min_match = max(3, min_match)
        self.max_match = max(min_match, max_match)
        cap = 1
        while cap < capacity_tokens * 2:
            cap <<= 1
        self.mask = cap - 1
        self.table_key: List[int] = [0] * cap
        self.table_pos: List[List[int]] = [[0, 0, 0, 0] for _ in range(cap)]
        self.table_n: List[int] = [0] * cap
        self.hist: List[int] = []
        self.last_match: int = 0

    def _key_at(self, end: int) -> int:
        m = (1 << 64) - 1
        a = self.hist[end - 2] & 0xFFFFFFFF
        b = self.hist[end - 1] & 0xFFFFFFFF
        c = self.hist[end] & 0xFFFFFFFF
        v = ((a * 0x9E3779B97F4A7C15) & m) ^ _mix64((b + 0x632BE59BD9B4E019) & m) ^ ((c << 1) & m)
        return _mix64(v) | 1

    def _find_slot(self, key: int, insert: bool) -> int:
        idx = key & self.mask
        for _ in range(self.mask + 1):
            k = self.table_key[idx]
            if k == key:
                return idx
            if k == 0:
                if not insert:
                    return -1
                self.table_key[idx] = key
                return idx
            idx = (idx + 1) & self.mask
        return -1

    def append(self, tokens: Sequence[int]) -> None:
        for tok in tokens:
            self.hist.append(int(tok))
            end = len(self.hist) - 1
            if end < 2:
                continue
            si = self._find_slot(self._key_at(end), True)
            if si < 0:
                continue
            pos = self.table_pos[si]
            for w in range(self.WAYS - 1, 0, -1):
                pos[w] = pos[w - 1]
            pos[0] = end
            if self.table_n[si] < self.WAYS:
                self.table_n[si] += 1

    def propose(self, max_k: int) -> List[int]:
        self.last_match = 0
        n = len(self.hist)
        if n < 4 or max_k <= 0:
            return []
        cur = n - 1
        si = self._find_slot(self._key_at(cur), False)
        if si < 0:
            return []
        best_end = 0
        best_len = 0
        for w in range(self.table_n[si]):
            p = self.table_pos[si][w]
            if p >= cur:
                continue
            ln = 0
            while ln < self.max_match and ln <= p and self.hist[p - ln] == self.hist[cur - ln]:
                ln += 1
            if ln > best_len:
                best_len = ln
                best_end = p
        if best_len < self.min_match:
            return []
        self.last_match = best_len
        out: List[int] = []
        q = best_end + 1
        while q <= cur and len(out) < max_k:
            out.append(self.hist[q])
            q += 1
        return out

    def propose_after(self, extra: Sequence[int], max_k: int) -> List[int]:
        if not extra:
            return self.propose(max_k)
        n0 = len(self.hist)
        self.hist.extend(int(t) for t in extra)
        out = self.propose(max_k)
        del self.hist[n0:]
        return out


class PyHistory:
    """Mirror of `herd::batch_copy::History` (dynamic power-of-two growth)."""

    def __init__(self, lookup: int, max_match: int, limit: int):
        self.lookup = lookup
        self.max_match = max_match
        self.limit = limit
        self.capacity = 0
        self.index: Optional[PySuffixDrafter] = None

    def size(self) -> int:
        return len(self.index.hist) if self.index is not None else 0

    def append(self, tokens: Sequence[int]) -> None:
        needed = self.size() + len(tokens)
        if self.index is None or needed > self.capacity:
            nxt = self.capacity if self.capacity else min(64, self.limit)
            target = min(self.limit, needed + 64)
            while nxt < target or nxt < needed:
                nxt *= 2
            grown = PySuffixDrafter(self.lookup, self.max_match, nxt)
            if self.index is not None:
                grown.append(self.index.hist)
            self.index = grown
            self.capacity = nxt
        self.index.append(tokens)

    def propose_after(self, extra: Sequence[int], max_k: int) -> List[int]:
        if self.index is None:
            return []
        return self.index.propose_after(extra, max_k)


@dataclass
class SimSlotConfig:
    prompt: List[int]
    oracle_gen: List[int]          # exact greedy continuation tokens (including optional EOS)
    mtp_acc_mask: List[bool]       # whether blk.40 1-step MTP guesses oracle_gen[i+1] correctly
    max_new: int
    eos_token: int = 999999
    image_positions: Tuple[int, ...] = ()


@dataclass
class SimEngineConfig:
    lookup: int
    env_enable: bool = True
    env_suffix_max: int = 2
    opt_window: int = 4
    rows: int = 4
    e0_wlogits_rows: int = 4
    e1_wlogits_rows: int = 5
    snap_places: int = 3
    opt_batch: int = 2
    max_context: int = 512
    b2_wlen3_ready: bool = False
    use_gpu0_draft: bool = False
    # Adversarial fault injection switches for counterexample verification
    inject_bug_allow_drw2_gt2: bool = False
    inject_bug_pending_trunc3: bool = False
    inject_bug_missing_sl_next: bool = False
    inject_bug_ignore_lookup0: bool = False


@dataclass
class SimResult:
    emitted: List[List[int]]
    fin_reason: List[Optional[str]]
    beats: int
    total_tokens: int
    wlen_hist: Dict[int, int]
    kept_hist: Dict[int, int]
    drw2_calls: int
    suffix_queries: int
    suffix_proposed: int
    invariant_errors: List[str]


def compute_safe_max_wlen(cfg: SimEngineConfig) -> Tuple[int, int, int]:
    """Derive `(max_wlen, suffix_cap, dr0_dst)` purely from contract capacity rules."""
    active = (
        cfg.env_enable
        and (cfg.lookup > 0 or cfg.inject_bug_ignore_lookup0)
        and (not cfg.b2_wlen3_ready)
        and (not cfg.use_gpu0_draft)
    )
    clamped_env_max = max(0, min(2, cfg.env_suffix_max))
    if not active or clamped_env_max == 0:
        return (2, 0, 3 if cfg.b2_wlen3_ready else 2)

    cap = 2
    for k in (4, 3):
        snap_ok = (cfg.snap_places >= k - 1) and (cfg.opt_batch + 1 >= k - 1)
        if (
            cfg.opt_window >= k
            and cfg.rows >= k
            and cfg.e0_wlogits_rows >= k
            and cfg.e1_wlogits_rows >= k + 1
            and snap_ok
        ):
            cap = k
            break
    suffix_cap = min(clamped_env_max, max(0, cap - 2))
    max_wlen = 2 + suffix_cap
    dr0_dst = max_wlen  # Strictly disjoint from stage1(nxt) picks [0 .. max_wlen - 1]
    return (max_wlen, suffix_cap, dr0_dst)


def run_b2_tiktok_simulator(
    slot_cfgs: Tuple[SimSlotConfig, SimSlotConfig],
    cfg: SimEngineConfig,
    max_beats: int = 200,
) -> SimResult:
    """Faithful B=2 Tik-Tok state-machine oracle tracking main KV, blk.40 KV,
    GDN snapshots, hn_[0] invariant, DRW2 legality, h_picks_ disjointness, and
    token-exactness vs single-token greedy oracle."""
    max_wlen, suffix_cap, dr0_dst = compute_safe_max_wlen(cfg)
    invariant_errors: List[str] = []

    # Per-slot runtime state
    held: List[List[int]] = [list(sc.prompt) for sc in slot_cfgs]
    pos: List[int] = [len(sc.prompt) for sc in slot_cfgs]
    # First generated token is already produced before entering BGEN steady loop (`sl.next`)
    next_tok: List[int] = [sc.oracle_gen[0] for sc in slot_cfgs]
    produced: List[int] = [1, 1]
    active: List[bool] = [True, True]
    fin_reason: List[Optional[str]] = [None, None]
    emitted: List[List[int]] = [[sc.oracle_gen[0]] for sc in slot_cfgs]
    # blk.40 state tracker: ahead_pos, ahead_tok, kv_len, hn0_valid
    blk40_pos: List[int] = [len(sc.prompt) for sc in slot_cfgs]
    blk40_ahead_pos: List[int] = [-1, -1]
    blk40_ahead_tok: List[int] = [-1, -1]
    blk40_kv_exact: List[bool] = [True, True]
    histories: List[Optional[PyHistory]] = [None, None]
    if suffix_cap > 0:
        for i in range(2):
            h = PyHistory(max(cfg.lookup, 3), 64, cfg.max_context)
            h.append(held[i])
            histories[i] = h

    for i in range(2):
        sc = slot_cfgs[i]
        if next_tok[i] == sc.eos_token:
            fin_reason[i] = "stop"
            active[i] = False
        elif produced[i] >= sc.max_new:
            fin_reason[i] = "length"
            active[i] = False
        elif len(held[i]) + 2 > cfg.max_context:
            fin_reason[i] = "length"
            active[i] = False

    def oracle_next_after(slot_i: int, cur_held_len: int) -> int:
        sc = slot_cfgs[slot_i]
        idx = cur_held_len - len(sc.prompt)
        if 0 <= idx < len(sc.oracle_gen):
            return sc.oracle_gen[idx]
        return sc.eos_token

    def mtp_guess(slot_i: int, cur_pos: int, tok_in: int) -> int:
        sc = slot_cfgs[slot_i]
        gen_idx = cur_pos - len(sc.prompt)  # index of `tok_in` in oracle_gen
        target_idx = gen_idx + 1
        if target_idx >= len(sc.oracle_gen):
            return sc.eos_token
        accurate = sc.mtp_acc_mask[gen_idx % len(sc.mtp_acc_mask)] if sc.mtp_acc_mask else False
        if accurate and blk40_kv_exact[slot_i]:
            return sc.oracle_gen[target_idx]
        return (sc.oracle_gen[target_idx] + 77777) % 100000

    def can_guess_k(slot_i: int, p: int, k: int) -> bool:
        sc = slot_cfgs[slot_i]
        if not active[slot_i]:
            return False
        if produced[slot_i] + k >= sc.max_new:
            return False
        if len(held[slot_i]) + k + 2 > cfg.max_context:
            return False
        if p + k + 1 > cfg.max_context:
            return False
        for j in range(k + 1):
            if (p + j) in sc.image_positions:
                return False
        return True

    wlen_hist: Dict[int, int] = {1: 0, 2: 0, 3: 0, 4: 0}
    kept_hist: Dict[int, int] = {1: 0, 2: 0, 3: 0, 4: 0}
    drw2_calls = 0
    suffix_queries = 0
    suffix_proposed = 0

    def build_window(slot_i: int, g_next: int) -> List[int]:
        nonlocal suffix_queries, suffix_proposed
        toks = [next_tok[slot_i]]
        if g_next >= 0:
            toks.append(g_next)
            if suffix_cap > 0 and histories[slot_i] is not None:
                # Query suffix continuations ONLY when at least k=2 is legal
                if can_guess_k(slot_i, pos[slot_i], 2):
                    suffix_queries += 1
                    extra = [g_next] if cfg.inject_bug_missing_sl_next else [next_tok[slot_i], g_next]
                    cand = histories[slot_i].propose_after(extra, suffix_cap)
                    for idx_c, ct in enumerate(cand):
                        k = 2 + idx_c
                        if k >= max_wlen:
                            break
                        if not can_guess_k(slot_i, pos[slot_i], k):
                            break
                        toks.append(ct)
                        suffix_proposed += 1
        if len(toks) > max_wlen:
            invariant_errors.append(f"OOB_WLEN: slot={slot_i} len={len(toks)} > max_wlen={max_wlen}")
        return toks

    # Prime initial windows for both slots
    windows: List[List[int]] = [[], []]
    for i in range(2):
        if active[i] and can_guess_k(i, pos[i], 1):
            blk40_ahead_pos[i] = pos[i]
            blk40_ahead_tok[i] = next_tok[i]
            g0 = mtp_guess(i, pos[i], next_tok[i])
        else:
            g0 = -1
        windows[i] = build_window(i, g0)

    def verify_window(slot_i: int, win: List[int]) -> List[int]:
        """Exact main-model greedy verification returning picks[0..len(win)-1]."""
        if len(win) > cfg.opt_window or len(win) > cfg.rows:
            invariant_errors.append(f"ENGINE_CAP_OOB: win={len(win)} opt_window={cfg.opt_window}")
        if dr0_dst < len(win) or cfg.e1_wlogits_rows <= dr0_dst:
            invariant_errors.append(
                f"HPICKS_RACE: win={len(win)} dr0_dst={dr0_dst} wlogits={cfg.e1_wlogits_rows}"
            )
        if len(win) > 1:
            sc_chk = slot_cfgs[slot_i]
            for j in range(len(win)):
                if (pos[slot_i] + j) in sc_chk.image_positions:
                    invariant_errors.append(
                        f"IMAGE_BARRIER_SPEC_OOB: slot={slot_i} pos={pos[slot_i]} j={j} wlen={len(win)}"
                    )
        picks: List[int] = []
        sim_held = list(held[slot_i])
        for tok in win:
            sim_held.append(tok)
            picks.append(oracle_next_after(slot_i, len(sim_held)))
        return picks

    def emit_and_commit(slot_i: int, win: List[int], picks: List[int]) -> int:
        sc = slot_cfgs[slot_i]
        wlen = len(win)
        wlen_hist[wlen] = wlen_hist.get(wlen, 0) + 1
        pe_cap = 3 if cfg.inject_bug_pending_trunc3 else 4
        pe_toks: List[int] = []

        def record_one(tok: int) -> bool:
            produced[slot_i] += 1
            if len(pe_toks) < pe_cap:
                pe_toks.append(tok)
            if tok == sc.eos_token:
                fin_reason[slot_i] = "stop"
                active[slot_i] = False
                return False
            if produced[slot_i] >= sc.max_new:
                fin_reason[slot_i] = "length"
                active[slot_i] = False
                return False
            if len(held[slot_i]) + 2 > cfg.max_context:
                fin_reason[slot_i] = "length"
                active[slot_i] = False
                return False
            return True

        held_before = len(held[slot_i])
        held[slot_i].append(win[0])
        kept = 1
        t = picks[0]
        alive = record_one(t)
        for k in range(1, wlen):
            if not (alive and t == win[k]):
                break
            held[slot_i].append(t)
            kept = k + 1
            t = picks[k]
            alive = record_one(t)
        next_tok[slot_i] = t
        emitted[slot_i].extend(pe_toks)
        kept_hist[kept] = kept_hist.get(kept, 0) + 1

        # Verify snapshot slot legality when rollback needed (kept < wlen)
        if kept < wlen:
            snap_idx = kept - 1
            avail_snaps = cfg.snap_places if slot_i == 0 else (cfg.opt_batch + 1)
            if wlen > 2 and snap_idx >= avail_snaps:
                invariant_errors.append(
                    f"SNAP_OOB: slot={slot_i} wlen={wlen} kept={kept} snap_idx={snap_idx} avail={avail_snaps}"
                )

        # Sync newly accepted `kept` tokens into History
        if histories[slot_i] is not None:
            histories[slot_i].append(held[slot_i][held_before : held_before + kept])
            if histories[slot_i].size() != len(held[slot_i]):
                invariant_errors.append(
                    f"HIST_DESYNC: slot={slot_i} hist={histories[slot_i].size()} held={len(held[slot_i])}"
                )
        return kept

    cur, nxt = 0, 1
    beats = 0
    in_flight = [True, True]

    while beats < max_beats and (in_flight[cur] or in_flight[nxt]):
        if not in_flight[cur]:
            cur, nxt = nxt, cur
            continue

        win_cur = windows[cur]
        picks_cur = verify_window(cur, win_cur)
        pos_old = pos[cur]
        kept_cur = emit_and_commit(cur, win_cur, picks_cur)
        beats += 1

        pos_after = pos_old + kept_cur
        cur_alive = active[cur] and (pos_after + 1 <= cfg.max_context) and (pos_after not in slot_cfgs[cur].image_positions)
        want_next_cur = (beats < max_beats) and cur_alive

        # DRW2 vs general keep_gpu1 + draft(cur)
        wlen_cur = len(win_cur)
        if cfg.inject_bug_allow_drw2_gt2:
            try_drw2 = (
                want_next_cur
                and kept_cur == 2
                and blk40_ahead_pos[cur] == pos_old
                and win_cur[0] == blk40_ahead_tok[cur]
                and can_guess_k(cur, pos_old + 2, 1)
            )
        else:
            try_drw2 = (
                want_next_cur
                and kept_cur == 2
                and wlen_cur == 2
                and blk40_ahead_pos[cur] == pos_old
                and win_cur[0] == blk40_ahead_tok[cur]
                and can_guess_k(cur, pos_old + 2, 1)
            )

        g_next = -1
        if try_drw2:
            drw2_calls += 1
            if wlen_cur != 2:
                # DRW2 hardcodes hn_[2 * dh] and assumes wlen==2; entering with wlen>2 corrupts blk.40!
                invariant_errors.append(f"DRW2_CORRUPT_WLEN: entered DRW2 with wlen={wlen_cur}")
                blk40_kv_exact[cur] = False
            pos[cur] = pos_old + 2
            blk40_pos[cur] = pos_old + 2
            blk40_ahead_pos[cur] = pos_old + 2
            blk40_ahead_tok[cur] = next_tok[cur]
            g_next = mtp_guess(cur, pos[cur], next_tok[cur])
        else:
            # General keep_gpu1(cur, kept_cur)
            pos[cur] = pos_after
            blk40_pos[cur] = pos_after
            blk40_ahead_pos[cur] = -1
            if want_next_cur and can_guess_k(cur, pos[cur], 1):
                blk40_ahead_pos[cur] = pos[cur]
                blk40_ahead_tok[cur] = next_tok[cur]
                g_next = mtp_guess(cur, pos[cur], next_tok[cur])

        if want_next_cur:
            windows[cur] = build_window(cur, g_next)
            in_flight[cur] = True
        else:
            in_flight[cur] = False

        cur, nxt = nxt, cur

    # Outer slow-path fallback for any slot that gracefully exited the Tik-Tok fast path
    # at an image barrier (matches real musa_sym_pp_bgen_mtp_tiktok returning control to caller).
    for i in range(2):
        sc = slot_cfgs[i]
        while active[i]:
            held[i].append(next_tok[i])
            pos[i] += 1
            t = oracle_next_after(i, len(held[i]))
            produced[i] += 1
            emitted[i].append(t)
            next_tok[i] = t
            if t == sc.eos_token:
                fin_reason[i] = "stop"
                active[i] = False
            elif produced[i] >= sc.max_new or len(held[i]) + 2 > cfg.max_context:
                fin_reason[i] = "length"
                active[i] = False

    total_tokens = sum(len(e) - 1 for e in emitted)  # newly emitted tokens during beats
    return SimResult(
        emitted=emitted,
        fin_reason=fin_reason,
        beats=beats,
        total_tokens=total_tokens,
        wlen_hist=wlen_hist,
        kept_hist=kept_hist,
        drw2_calls=drw2_calls,
        suffix_queries=suffix_queries,
        suffix_proposed=suffix_proposed,
        invariant_errors=invariant_errors,
    )


def greedy_oracle_reference(sc: SimSlotConfig, max_context: int) -> Tuple[List[int], Optional[str]]:
    """Ground-truth single-token greedy reference."""
    out: List[int] = []
    held_len = len(sc.prompt)
    produced = 0
    for tok in sc.oracle_gen:
        out.append(tok)
        produced += 1
        if tok == sc.eos_token:
            return out, "stop"
        if produced >= sc.max_new:
            return out, "length"
        if held_len + 2 > max_context:
            return out, "length"
        held_len += 1
    return out, None


# =============================================================================
# R5: Compliant Goldens (2 distinct styles) & Adversarial Mutants (12)
# =============================================================================

GOLDEN_CMAKE_A = """
herd_declare_feature(grouped-moe
    OPTION HERD_FEATURE_GROUPED_MOE
    DEFAULT OFF
    SUMMARY "Grouped experts"
    OBJECTS src/seams.cpp
    PRIVATE_INCLUDE_DIRS ${HERD_UPSTREAM_ENGINE_DIR}/include ${HERD_UPSTREAM_ENGINE_DIR}/src/poly
        ${CMAKE_SOURCE_DIR}/features/batch-copy-draft/src
    LINK_PRIVATE strata_kernels)
"""

GOLDEN_CMAKE_B = """
herd_declare_feature(grouped-moe
    OPTION HERD_FEATURE_GROUPED_MOE
    DEFAULT OFF
    SUMMARY "Grouped experts"
    OBJECTS src/seams.cpp
    PRIVATE_INCLUDE_DIRS ${HERD_UPSTREAM_ENGINE_DIR}/include ../batch-copy-draft/src
    LINK_PRIVATE strata_kernels)
"""

GOLDEN_SEAMS_A = r"""
#include "history.hpp"
namespace herd::batch_copy {
int musa_configured_lookup(const void* session) noexcept __attribute__((weak));
}
namespace {
bool sym_pp_preload_stage0_row0(Engine* e0, int32_t tok0, int slot) {
    float* h_r = gm::sym_pp_host_r(slot, 3u * r_row);
    long long* h_at = gm::sym_pp_host_at(0, slot, 6u);
    return h_r && h_at;
}
bool sym_pp_window_stage0(Engine* e0, const int32_t* tokens, int t, float* host_pass_dst,
                          int slot = 0, int prev_slot = -1, float* snap_dst = nullptr, int snap_key = 0,
                          bool row0_preloaded = false) {
    if (row0_preloaded && t > 3) row0_preloaded = false;
    return true;
}
bool musa_sym_pp_bgen_mtp_tiktok(strata::poly::Engine& e0, void* session,
                                 SymSlotLayout* slots, const std::vector<int>& active_b,
                                 bool (*is_eos_fn)(const void*, int32_t)) {
    struct TikMtpSlot {
        int b = 0;
        int seq = 0;
        int32_t toks[4] = {0, 0, 0, 0};
        int wlen = 1;
        float* snap0 = nullptr;
        float* snap1 = nullptr;
        int snap_key = 0;
        std::optional<herd::batch_copy::History> hist;
    };
    static const bool b2_suffix_mtp_env = [] {
        const char* v = std::getenv("HERD_MUSA_B2_SUFFIX_MTP");
        return !(v && v[0] == '0');
    }();
    static const int b2_suffix_max_env = [] {
        const char* v = std::getenv("HERD_MUSA_B2_SUFFIX_MAX");
        if (!v || !v[0]) return 2;
        return std::clamp(std::atoi(v), 0, 2);
    }();
    const int session_lookup = herd::batch_copy::musa_configured_lookup
                                   ? herd::batch_copy::musa_configured_lookup(session)
                                   : 0;
    const bool b2_wlen3_ready = false;
    const bool use_gpu0_draft = false;
    int max_wlen = 2;
    if (b2_suffix_mtp_env && session_lookup > 0 && b2_suffix_max_env > 0 &&
        N == 2 && !b2_wlen3_ready && !use_gpu0_draft) {
        for (int k = 4; k >= 3; --k) {
            const bool snap_ok0 = (e0.rec_n_ == 0 || (e0.snap_ && e0.snap_places_ >= k - 1 &&
                                                      e0.step_snap_ && e0.opt_.batch + 1 >= k - 1));
            const bool snap_ok1 = (e1->rec_n_ == 0 || (e1->snap_ && e1->snap_places_ >= k - 1 &&
                                                       e1->step_snap_ && e1->opt_.batch + 1 >= k - 1));
            if (e0.opt_.window >= k && e1->opt_.window >= k &&
                e0.wlogits_rows_ >= k && e1->wlogits_rows_ >= k + 1 &&
                e0.card_rows() >= k * e0.n_used_ && e1->card_rows() >= k * e1->n_used_ &&
                snap_ok0 && snap_ok1 && sym_pp_can_take_pair(&e0, k)) {
                max_wlen = std::min(k, 2 + b2_suffix_max_env);
                break;
            }
        }
    }
    const bool b2_suffix_ready = (max_wlen > 2);
    const int suffix_cap = std::min(b2_suffix_max_env, max_wlen - 2);
    const int dr0_dst = b2_wlen3_ready ? 3 : (b2_suffix_ready ? max_wlen : 2);
    for (int idx = 0; idx < N; ++idx) {
        if (b2_wlen3_ready || b2_suffix_ready) {
            S[size_t(idx)].snap0 = (e0.rec_n_ > 0) ? ((idx == 0) ? e0.snap_ : e0.step_snap_) : nullptr;
            S[size_t(idx)].snap1 = (e1->rec_n_ > 0) ? ((idx == 0) ? e1->snap_ : e1->step_snap_) : nullptr;
        }
        if (b2_suffix_ready) {
            S[size_t(idx)].hist.emplace(std::max(session_lookup, 3), 64, size_t(e0.max_context()));
            const auto& held = slots[S[size_t(idx)].b].held;
            if (!held.empty()) S[size_t(idx)].hist->append(held.data(), held.size());
        }
    }
    auto can_guess_k = [&](const SymSlotLayout& sl, int64_t pos, int k) noexcept -> bool {
        if (!sl.active || sl.stop) return false;
        if (sl.produced + k >= sl.max_new) return false;
        if (static_cast<long long>(sl.held.size()) + k + 2 > e0.max_context()) return false;
        if (pos + k + 1 > e0.opt_.max_context) return false;
        for (int j = 0; j <= k; ++j) {
            if (e1->image_at(pos + j)) return false;
        }
        return true;
    };
    struct PendingEmit {
        int b = 0;
        int n_toks = 0;
        int32_t toks[4] = {0, 0, 0, 0};
    };
    auto emit_mtp_slot = [&](int idx, int& out_kept, PendingEmit* deferred = nullptr) {
        auto& slot_st = S[size_t(idx)];
        SymSlotLayout& sl = slots[slot_st.b];
        PendingEmit pe{};
        auto record_one = [&](int32_t tok) -> bool {
            ++sl.produced;
            if (pe.n_toks < 4) pe.toks[pe.n_toks++] = tok;
            return true;
        };
        const size_t held_before = sl.held.size();
        sl.held.push_back(slot_st.toks[0]);
        out_kept = 1;
        int32_t t = e1->h_picks_[0].token;
        bool alive = record_one(t);
        for (int k = 1; k < slot_st.wlen; ++k) {
            if (!alive || t != slot_st.toks[k]) break;
            sl.held.push_back(t);
            out_kept = k + 1;
            t = e1->h_picks_[k].token;
            alive = record_one(t);
        }
        sl.next = t;
        if (slot_st.hist) {
            slot_st.hist->append(sl.held.data() + held_before, size_t(out_kept));
        }
    };
    const bool try_drw2 = want_next_cur && kept_cur == 2 && S[size_t(cur)].wlen == 2 &&
                          can_guess_k(sl_cur, pos_old + 2, 1);
    int wlen_next = (g_next >= 0) ? 2 : 1;
    if (b2_suffix_ready && g_next >= 0 && S[size_t(cur)].hist && can_guess_k(sl_cur, pos_after, 2)) {
        const int32_t tail[2] = {sl_cur.next, g_next};
        int32_t cand[2] = {0, 0};
        const int n_cand = S[size_t(cur)].hist->propose_after(tail, 2, suffix_cap, cand);
        for (int c = 0; c < n_cand && wlen_next < max_wlen; ++c) {
            if (!can_guess_k(sl_cur, pos_after, wlen_next)) break;
            S[size_t(cur)].toks[wlen_next++] = cand[c];
        }
    }
    return true;
}
}
"""

GOLDEN_SEAMS_B = r"""
#include "history.hpp"
namespace {
bool sym_pp_preload_stage0_row0(Engine* e0, int32_t tok0, int slot) {
    float* h_r = gm::sym_pp_host_r(slot, 4u * r_row);
    long long* h_at = gm::sym_pp_host_at(0, slot, 8u);
    return h_r && h_at;
}
bool sym_pp_window_stage0(Engine* e0, const int32_t* tokens, int t, float* host_pass_dst,
                          int slot = 0, int prev_slot = -1, float* snap_dst = nullptr, int snap_key = 0,
                          bool row0_preloaded = false) {
    return true;
}
bool musa_sym_pp_bgen_mtp_tiktok(strata::poly::Engine& e0, void* session,
                                 SymSlotLayout* slots, const std::vector<int>& active_b,
                                 bool (*is_eos_fn)(const void*, int32_t), int b2_lookup = 0) {
    struct TikMtpSlot {
        int b = 0;
        int seq = 0;
        std::array<int32_t, 4> toks = {0, 0, 0, 0};
        int wlen = 1;
        float* snap0 = nullptr;
        float* snap1 = nullptr;
        std::unique_ptr<herd::batch_copy::History> history;
    };
    const char* env_en = std::getenv("HERD_MUSA_B2_SUFFIX_MTP");
    const bool suffix_en = !(env_en && env_en[0] == '0');
    const char* env_mx = std::getenv("HERD_MUSA_B2_SUFFIX_MAX");
    int suffix_max = env_mx && env_mx[0] ? std::atoi(env_mx) : 2;
    suffix_max = std::max(0, std::min(suffix_max, 2));
    const bool b2_wlen3_ready = false;
    const bool use_gpu0_draft = false;
    int max_wlen = 2;
    if (suffix_en && b2_lookup > 0 && suffix_max > 0 && N == 2 && !b2_wlen3_ready && !use_gpu0_draft) {
        const int want = std::min(2 + suffix_max, 4);
        int cap = 2;
        for (int w = want; w >= 3; --w) {
            const bool ok_snap =
                (e0.rec_n_ == 0 || (e0.snap_ && e0.snap_places_ >= w - 1 && e0.step_snap_ && e0.opt_.batch >= w - 2)) &&
                (e1->rec_n_ == 0 || (e1->snap_ && e1->snap_places_ >= w - 1 && e1->step_snap_ && e1->opt_.batch >= w - 2));
            if (ok_snap && e0.opt_.window >= w && e1->opt_.window >= w &&
                e0.wlogits_rows_ >= w && e1->wlogits_rows_ >= w + 1 &&
                e0.card_rows() >= w * e0.n_used_ && e1->card_rows() >= w * e1->n_used_ &&
                sym_pp_can_take_pair(&e0, w)) {
                cap = w;
                break;
            }
        }
        max_wlen = std::clamp(cap, 2, 4);
    }
    const bool use_multislot_snap = b2_wlen3_ready || (max_wlen > 2);
    const int dr0_dst = b2_wlen3_ready ? 3 : max_wlen;
    for (int idx = 0; idx < N; ++idx) {
        if (b2_wlen3_ready || use_multislot_snap) {
            S[size_t(idx)].snap0 = (e0.rec_n_ > 0) ? ((idx == 0) ? e0.snap_ : e0.step_snap_) : nullptr;
            S[size_t(idx)].snap1 = (e1->rec_n_ > 0) ? ((idx == 0) ? e1->snap_ : e1->step_snap_) : nullptr;
        }
        if (max_wlen > 2) {
            S[size_t(idx)].history = std::make_unique<herd::batch_copy::History>(
                std::max(b2_lookup, 3), 64, size_t(e0.max_context()));
            S[size_t(idx)].history->append(slots[S[size_t(idx)].b].held.data(),
                                           slots[S[size_t(idx)].b].held.size());
        }
    }
    struct PendingEmit {
        int b = 0;
        int n_toks = 0;
        std::array<int32_t, 4> toks = {0, 0, 0, 0};
    };
    auto emit_mtp_slot = [&](int idx, int& out_kept, PendingEmit* deferred = nullptr) {
        auto& slot_st = S[size_t(idx)];
        SymSlotLayout& sl = slots[slot_st.b];
        PendingEmit pe{};
        auto record_one = [&](int32_t tok) -> bool {
            ++sl.produced;
            if (pe.n_toks < int(pe.toks.size())) pe.toks[pe.n_toks++] = tok;
            return true;
        };
        const size_t h0 = sl.held.size();
        sl.held.push_back(slot_st.toks[0]);
        out_kept = 1;
        int32_t t = e1->h_picks_[0].token;
        bool alive = record_one(t);
        if (alive && slot_st.wlen >= 2 && t == slot_st.toks[1]) {
            sl.held.push_back(t); out_kept = 2; t = e1->h_picks_[1].token; alive = record_one(t);
            if (alive && slot_st.wlen >= 3 && t == slot_st.toks[2]) {
                sl.held.push_back(t); out_kept = 3; t = e1->h_picks_[2].token; alive = record_one(t);
                if (alive && slot_st.wlen >= 4 && t == slot_st.toks[3]) {
                    sl.held.push_back(t); out_kept = 4; t = e1->h_picks_[3].token; (void)record_one(t);
                }
            }
        }
        sl.next = t;
        if (slot_st.history) slot_st.history->append(sl.held.data() + h0, size_t(out_kept));
    };
    const bool try_drw2 = want_next_cur && kept_cur == 2 && S[size_t(cur)].wlen == 2;
    if (max_wlen > 2 && g_next >= 0 && S[size_t(cur)].history) {
        const int32_t extra[2] = {sl_cur.next, g_next};
        int32_t out[2] = {0, 0};
        const int n_prop = S[size_t(cur)].history->propose_after(extra, 2, max_wlen - 2, out);
        for (int i = 0; i < n_prop; ++i) {
            const int k = 2 + i;
            if (sl_cur.produced + k < sl_cur.max_new &&
                static_cast<long long>(sl_cur.held.size()) + k + 2 <= e0.max_context() &&
                pos_after + k + 1 <= e0.opt_.max_context &&
                !e1->image_at(pos_after + k)) {
                S[size_t(cur)].toks[k] = out[i];
            }
        }
    }
    return true;
}
}
"""


def _audit_all(cmake_src: str, seams_src: str) -> List[str]:
    return (
        audit_r1_build_and_header(cmake_src, seams_src)
        + audit_r2_gating_and_capacity(seams_src)
        + audit_r3_window4_bookkeeping_and_drw2(seams_src)
    )


# =============================================================================
# Unit Tests
# =============================================================================


class TestWaveCdm13aB2SuffixMtp(unittest.TestCase):
    # -------------------------------------------------------------------------
    # Live Repository Audits (TDD RED before CDM-13A DevOps implementation)
    # -------------------------------------------------------------------------

    def test_r1_live_build_and_header_decoupling(self) -> None:
        cmake_src = CMAKE_GROUPED_MOE.read_text(encoding="utf-8")
        seams_src = SRC_SEAMS.read_text(encoding="utf-8")
        errs = audit_r1_build_and_header(cmake_src, seams_src)
        self.assertEqual(errs, [], "R1_BUILD_AND_HEADER failures:\n" + "\n".join(errs))

    def test_r2_live_gating_and_capacity_clamp(self) -> None:
        seams_src = SRC_SEAMS.read_text(encoding="utf-8")
        errs = audit_r2_gating_and_capacity(seams_src)
        self.assertEqual(errs, [], "R2_GATING_AND_CAPACITY_CLAMP failures:\n" + "\n".join(errs))

    def test_r3_live_window4_bookkeeping_and_drw2_isolation(self) -> None:
        seams_src = SRC_SEAMS.read_text(encoding="utf-8")
        errs = audit_r3_window4_bookkeeping_and_drw2(seams_src)
        self.assertEqual(errs, [], "R3_WINDOW4_BOOKKEEPING_DRW2_ISOLATION failures:\n" + "\n".join(errs))

    # -------------------------------------------------------------------------
    # R4a: Live C++17/20 Subprocess Oracle against real `history.hpp` +
    #      upstream `suffix_drafter.cpp` (bit-exact parity with PyHistory)
    # -------------------------------------------------------------------------

    def test_r4_live_cpp_history_propose_after_oracle(self) -> None:
        self.assertTrue(HDR_HISTORY.is_file(), f"Missing {HDR_HISTORY}")
        self.assertTrue(UPSTREAM_SUFFIX_CPP.is_file(), f"Missing {UPSTREAM_SUFFIX_CPP}")

        probe_cpp = r"""
#include "history.hpp"
#include <cstdio>
#include <cstdint>
#include <vector>

static void emit(const char* tag, const std::vector<int32_t>& hist,
                 const std::vector<int32_t>& extra, int max_k, int lookup) {
    herd::batch_copy::History h(lookup, 64, 4096);
    if (!hist.empty()) h.append(hist.data(), hist.size());
    int32_t out[4] = {-1, -1, -1, -1};
    int k = h.propose_after(extra.data(), static_cast<int>(extra.size()), max_k, out);
    std::printf("%s|%d", tag, k);
    for (int i = 0; i < k; ++i) std::printf(",%d", out[i]);
    std::printf("\n");
}

int main() {
    // 1. Repetitive code pattern with 2-token tail {sl.next, g_next}
    std::vector<int32_t> code = {10, 20, 30, 40, 50, 60, 70, 80, 10, 20, 30};
    emit("repeat_code_2", code, {40, 50}, 2, 3);
    // 2. Same history but buggy 1-token extra {g_next} only -> MUST NOT match (proof of bug)
    emit("repeat_code_1_bug", code, {50}, 2, 3);
    // 3. Periodic self-overlapping continuation (propose_after reads into extra)
    std::vector<int32_t> per = {7, 8, 9, 7, 8, 9, 7, 8};
    emit("periodic_2", per, {9, 7}, 2, 3);
    // 4. Growth past initial 64-token capacity (reindexing preserves recency tie-break)
    std::vector<int32_t> big;
    for (int i = 0; i < 80; ++i) big.push_back(1000 + i);
    // Insert older occurrence at [5..11] -> followed by 501, 502
    big[5] = 1; big[6] = 2; big[7] = 3; big[8] = 4; big[9] = 501; big[10] = 502;
    // Insert newer occurrence at [60..66] -> followed by 601, 602
    big[60] = 1; big[61] = 2; big[62] = 3; big[63] = 4; big[64] = 601; big[65] = 602;
    big.push_back(1); big.push_back(2);
    emit("growth_recency", big, {3, 4}, 2, 3);
    // 5. Random non-repeating -> 0 proposals
    std::vector<int32_t> uniq;
    for (int i = 1; i <= 50; ++i) uniq.push_back(i * 13);
    emit("no_repeat", uniq, {999, 1001}, 2, 3);
    return 0;
}
"""
        with tempfile.TemporaryDirectory() as td:
            src_path = pathlib.Path(td) / "probe.cpp"
            bin_path = pathlib.Path(td) / "probe"
            src_path.write_text(probe_cpp, encoding="utf-8")
            cmd = [
                "g++",
                "-std=c++20",
                "-O2",
                f"-I{HDR_HISTORY.parent}",
                f"-I{UPSTREAM_INC}",
                str(src_path),
                str(UPSTREAM_SUFFIX_CPP),
                "-o",
                str(bin_path),
            ]
            comp = subprocess.run(cmd, capture_output=True, text=True, check=False)
            self.assertEqual(
                comp.returncode,
                0,
                f"Failed to compile real history.hpp + suffix_drafter.cpp:\n{comp.stderr}",
            )
            run = subprocess.run([str(bin_path)], capture_output=True, text=True, check=True)

        parsed: Dict[str, List[int]] = {}
        for ln in run.stdout.strip().splitlines():
            tag, rest = ln.split("|", 1)
            parts = rest.split(",")
            k = int(parts[0])
            parsed[tag] = [int(x) for x in parts[1 : 1 + k]]

        # Cross-verify C++ output against Python mirror + exact mathematical expectations
        cases = [
            ("repeat_code_2", [10, 20, 30, 40, 50, 60, 70, 80, 10, 20, 30], [40, 50], [60, 70]),
            ("repeat_code_1_bug", [10, 20, 30, 40, 50, 60, 70, 80, 10, 20, 30], [50], []),
            ("periodic_2", [7, 8, 9, 7, 8, 9, 7, 8], [9, 7], [8, 9]),
            (
                "growth_recency",
                [
                    1000 + i if i not in {5, 6, 7, 8, 9, 10, 60, 61, 62, 63, 64, 65}
                    else {5: 1, 6: 2, 7: 3, 8: 4, 9: 501, 10: 502, 60: 1, 61: 2, 62: 3, 63: 4, 64: 601, 65: 602}[i]
                    for i in range(80)
                ]
                + [1, 2],
                [3, 4],
                [601, 602],
            ),
            ("no_repeat", [i * 13 for i in range(1, 51)], [999, 1001], []),
        ]
        for tag, hist, extra, expected in cases:
            with self.subTest(case=tag):
                self.assertEqual(parsed[tag], expected, f"C++ oracle mismatch for {tag}")
                py_h = PyHistory(3, 64, 4096)
                py_h.append(hist)
                self.assertEqual(py_h.propose_after(extra, 2), expected, f"PyHistory mismatch for {tag}")

    # -------------------------------------------------------------------------
    # R4b: Algorithm G Table-Driven Constrained Combinatorial B=2 Simulator
    #      (14 feasible rows covering 2^N critical interactions + 4 fault proves)
    # -------------------------------------------------------------------------

    def test_r4_cct_b2_hybrid_state_machine_table(self) -> None:
        # Reusable deterministic workload builders
        def make_repeat_code(seed_off: int, repeats: int = 8) -> SimSlotConfig:
            block = [seed_off + i for i in range(1, 17)]
            prompt = block * 2 + block[:4]
            oracle = (block[4:] + block * repeats)[:96]
            return SimSlotConfig(prompt=prompt, oracle_gen=oracle, mtp_acc_mask=[True], max_new=96)

        def make_json_template(seed_off: int) -> SimSlotConfig:
            rec = [seed_off + 1, seed_off + 2, seed_off + 3, seed_off + 4, seed_off + 5, seed_off + 6]
            prompt = rec * 3 + rec[:2]
            oracle = (rec[2:] + rec * 14)[:80]
            # MTP misses every 5th step to exercise kept=1,2,3,4 transitions!
            return SimSlotConfig(
                prompt=prompt,
                oracle_gen=oracle,
                mtp_acc_mask=[True, True, True, True, False],
                max_new=80,
            )

        def make_partial_suffix_accept(seed_off: int) -> SimSlotConfig:
            # History has pattern A B C D E F; generation produces A B C D E X (kept==3!)
            # and A B C D Y (kept==2!) and A B C D E F (kept==4!) and miss (kept==1!)
            base = [seed_off + 1, seed_off + 2, seed_off + 3, seed_off + 4, seed_off + 5, seed_off + 6]
            prompt = base + [seed_off + 99] + base + base[:2]
            oracle = (
                [seed_off + 3, seed_off + 4, seed_off + 5, seed_off + 6]  # full wlen=4 -> kept=4
                + base[:2]
                + [seed_off + 3, seed_off + 4, seed_off + 5, seed_off + 77]  # suffix[1] mismatch -> kept=3
                + base[:2]
                + [seed_off + 3, seed_off + 4, seed_off + 88, seed_off + 6]  # suffix[0] mismatch -> kept=2
                + base[:4]
                + [seed_off + 5, seed_off + 6]
            ) * 4
            return SimSlotConfig(
                prompt=prompt,
                oracle_gen=oracle[:72],
                mtp_acc_mask=[True, True, True, False, True],
                max_new=72,
            )

        def make_random_no_repeat(seed_off: int) -> SimSlotConfig:
            prompt = [seed_off + i * 3 + 1 for i in range(40)]
            oracle = [seed_off + 5000 + i * 7 for i in range(64)]
            return SimSlotConfig(
                prompt=prompt,
                oracle_gen=oracle,
                mtp_acc_mask=[True, True, False, True],
                max_new=64,
            )

        def make_near_max_new(seed_off: int, max_new: int) -> SimSlotConfig:
            sc = make_repeat_code(seed_off)
            sc.max_new = max_new
            return sc

        def make_near_max_ctx(seed_off: int) -> SimSlotConfig:
            block = [seed_off + i for i in range(1, 9)]
            prompt = block * 6  # 48 tokens
            oracle = (block * 8)[:40]
            return SimSlotConfig(prompt=prompt, oracle_gen=oracle, mtp_acc_mask=[True], max_new=40)

        def make_image_barrier(seed_off: int) -> SimSlotConfig:
            sc = make_repeat_code(seed_off)
            # Place image token barriers right inside the generation window!
            p0 = len(sc.prompt)
            sc.image_positions = (p0 + 5, p0 + 14)
            sc.max_new = 40
            return sc

        def make_eos_mid_window(seed_off: int) -> SimSlotConfig:
            sc = make_repeat_code(seed_off)
            sc.oracle_gen = list(sc.oracle_gen[:11]) + [999999] + list(sc.oracle_gen[12:])
            sc.max_new = 40
            return sc

        # Table columns:
        # (case_id, slot_pair, engine_cfg, min_tok_per_beat, expect_wlen4, expect_zero_suffix, expect_drw2_gt0)
        cct_table: List[
            Tuple[str, Tuple[SimSlotConfig, SimSlotConfig], SimEngineConfig, float, bool, bool, bool]
        ] = [
            # C01: Repeat code + full wlen=4 capacity -> >=3.5 tok/beat, wlen=4 hit, 0 DRW2 corruption
            (
                "C01_repeat_code_wlen4_full",
                (make_repeat_code(100), make_repeat_code(200)),
                SimEngineConfig(lookup=3, env_enable=True, env_suffix_max=2, opt_window=4, e1_wlogits_rows=5),
                3.2,
                True,
                False,
                False,
            ),
            # C02: JSON template with periodic MTP misses -> exercises kept in {1,2,3,4}
            (
                "C02_json_mixed_mtp_misses",
                (make_json_template(300), make_json_template(400)),
                SimEngineConfig(lookup=3, env_enable=True, env_suffix_max=2),
                2.2,
                True,
                False,
                False,
            ),
            # C03: Partial suffix acceptance witness (forces kept=1,2,3,4 in one run!)
            (
                "C03_partial_suffix_kept_1234",
                (make_partial_suffix_accept(500), make_partial_suffix_accept(600)),
                SimEngineConfig(lookup=3, env_enable=True, env_suffix_max=2),
                1.5,
                True,
                False,
                False,
            ),
            # C04: Random non-repeating text with lookup=3 -> 0 suffix proposed, stays wlen=2 & hits DRW2!
            (
                "C04_random_no_repeat_drw2_preserved",
                (make_random_no_repeat(700), make_random_no_repeat(800)),
                SimEngineConfig(lookup=3, env_enable=True, env_suffix_max=2),
                1.5,
                False,
                False,
                True,
            ),
            # C05: `--lookup 0` baseline -> ZERO suffix queries, wlen<=2, DRW2 intact
            (
                "C05_lookup0_zero_overhead",
                (make_repeat_code(100), make_repeat_code(200)),
                SimEngineConfig(lookup=0, env_enable=True, env_suffix_max=2),
                1.9,
                False,
                True,
                True,
            ),
            # C06: `HERD_MUSA_B2_SUFFIX_MTP=0` disables even when lookup=3
            (
                "C06_env_disabled_zero_suffix",
                (make_repeat_code(100), make_repeat_code(200)),
                SimEngineConfig(lookup=3, env_enable=False, env_suffix_max=2),
                1.9,
                False,
                True,
                True,
            ),
            # C07: `HERD_MUSA_B2_SUFFIX_MAX=1` clamps to wlen<=3
            (
                "C07_suffix_max_1_clamps_wlen3",
                (make_repeat_code(100), make_repeat_code(200)),
                SimEngineConfig(lookup=3, env_enable=True, env_suffix_max=1),
                2.6,
                False,
                False,
                False,
            ),
            # C08: `HERD_MUSA_B2_SUFFIX_MAX=99` safely clamped to 2 (wlen<=4, never 101!)
            (
                "C08_suffix_max_overflow_clamped_to_2",
                (make_repeat_code(100), make_repeat_code(200)),
                SimEngineConfig(lookup=3, env_enable=True, env_suffix_max=99),
                3.2,
                True,
                False,
                False,
            ),
            # C09: Engine capacity limited (`e1_wlogits_rows=4`, `snap_places=2`, `opt_batch=1`) -> clamps wlen<=3
            (
                "C09_engine_cap_clamps_wlen3",
                (make_repeat_code(100), make_repeat_code(200)),
                SimEngineConfig(
                    lookup=3, env_enable=True, env_suffix_max=2,
                    opt_window=4, rows=4, e0_wlogits_rows=4, e1_wlogits_rows=4,
                    snap_places=2, opt_batch=1,
                ),
                2.6,
                False,
                False,
                False,
            ),
            # C10: Engine capacity limited to wlen=2 (`opt_window=2`) -> degrades to 0 suffix, DRW2 intact
            (
                "C10_engine_cap_wlen2_degrades_cleanly",
                (make_repeat_code(100), make_repeat_code(200)),
                SimEngineConfig(lookup=3, env_enable=True, env_suffix_max=2, opt_window=2),
                1.9,
                False,
                True,
                True,
            ),
            # C11: Tight `max_new` edge (`max_new=3` clamps <=2, `max_new=4` clamps <=3) -> exact stop, zero wlen==4
            (
                "C11_near_max_new_boundary",
                (make_near_max_new(100, max_new=3), make_near_max_new(200, max_new=4)),
                SimEngineConfig(lookup=3, env_enable=True, env_suffix_max=2),
                1.0,
                False,
                False,
                False,
            ),
            # C12: Tight `max_context` boundary (`prompt=48, max_context=52`: k=2 fits 52, k=3 needs 53 -> clamps <=3)
            (
                "C12_near_max_context_boundary",
                (make_near_max_ctx(100), make_near_max_ctx(200)),
                SimEngineConfig(lookup=3, env_enable=True, env_suffix_max=2, max_context=52),
                1.0,
                False,
                False,
                False,
            ),
            # C13: Image token barrier + EOS mid-window -> exact tokens & stop reason
            (
                "C13_image_barrier_and_eos_mid_window",
                (make_image_barrier(100), make_eos_mid_window(200)),
                SimEngineConfig(lookup=3, env_enable=True, env_suffix_max=2),
                1.5,
                True,
                False,
                False,
            ),
            # C14: Asymmetric slot pair (Slot 0 repetitive code + Slot 1 non-repeating random) + mutual exclusion check
            (
                "C14_asymmetric_repeat_vs_random",
                (make_repeat_code(100), make_random_no_repeat(800)),
                SimEngineConfig(lookup=3, env_enable=True, env_suffix_max=2),
                2.2,
                True,
                False,
                True,
            ),
        ]

        seen_kept_levels = set()
        for case_id, pair, ecfg, min_tpb, expect_w4, expect_zero_suf, expect_drw2 in cct_table:
            with self.subTest(case=case_id):
                res = run_b2_tiktok_simulator(pair, ecfg)
                self.assertEqual(res.invariant_errors, [], f"{case_id} invariant violations: {res.invariant_errors}")
                for idx in range(2):
                    ref_toks, ref_fin = greedy_oracle_reference(pair[idx], ecfg.max_context)
                    self.assertEqual(
                        res.emitted[idx],
                        ref_toks,
                        f"{case_id} slot {idx} token divergence vs greedy oracle!",
                    )
                    self.assertEqual(
                        res.fin_reason[idx],
                        ref_fin,
                        f"{case_id} slot {idx} finish reason mismatch!",
                    )
                tpb = res.total_tokens / max(1, res.beats)
                self.assertGreaterEqual(tpb, min_tpb, f"{case_id} tok/beat={tpb:.2f} < {min_tpb}")
                if expect_w4:
                    self.assertGreater(res.wlen_hist.get(4, 0), 0, f"{case_id} never reached wlen==4")
                else:
                    self.assertEqual(res.wlen_hist.get(4, 0), 0, f"{case_id} unexpectedly emitted wlen==4")
                if expect_zero_suf:
                    self.assertEqual(res.suffix_queries, 0, f"{case_id} must perform 0 suffix queries")
                    self.assertEqual(res.wlen_hist.get(3, 0) + res.wlen_hist.get(4, 0), 0)
                if expect_drw2:
                    self.assertGreater(res.drw2_calls, 0, f"{case_id} lost DRW2 fast path")
                for k, cnt in res.kept_hist.items():
                    if cnt > 0:
                        seen_kept_levels.add(k)

        self.assertEqual(
            seen_kept_levels,
            {1, 2, 3, 4},
            f"CCT suite must cover all kept depths {{1,2,3,4}}, observed {seen_kept_levels}",
        )

        # Mutual exclusion witness: b2_wlen3_ready=True or use_gpu0_draft=True MUST suppress suffix queries
        for excl_name, ecfg in (
            ("excl_wlen3", SimEngineConfig(lookup=3, b2_wlen3_ready=True)),
            ("excl_gpu0_draft", SimEngineConfig(lookup=3, use_gpu0_draft=True)),
        ):
            with self.subTest(case=excl_name):
                res = run_b2_tiktok_simulator((make_repeat_code(100), make_repeat_code(200)), ecfg)
                self.assertEqual(res.suffix_queries, 0, f"{excl_name} failed to suppress suffix MTP")
                self.assertEqual(res.invariant_errors, [])

        # Adversarial fault counterexamples proving the simulator detects real bugs!
        with self.subTest(counterexample="drw2_on_wlen4_corrupts_blk40"):
            pair = (make_partial_suffix_accept(500), make_partial_suffix_accept(600))
            bad = run_b2_tiktok_simulator(
                pair, SimEngineConfig(lookup=3, inject_bug_allow_drw2_gt2=True)
            )
            self.assertTrue(
                any("DRW2_CORRUPT_WLEN" in e for e in bad.invariant_errors),
                "Simulator failed to flag DRW2 entry with wlen>2!",
            )
        with self.subTest(counterexample="pending_emit_trunc3_drops_4th_token"):
            pair = (make_repeat_code(100), make_repeat_code(200))
            bad = run_b2_tiktok_simulator(
                pair, SimEngineConfig(lookup=3, inject_bug_pending_trunc3=True)
            )
            ref0, _ = greedy_oracle_reference(pair[0], 512)
            self.assertNotEqual(bad.emitted[0], ref0, "Truncated PendingEmit must diverge from oracle!")
        with self.subTest(counterexample="missing_sl_next_loses_suffix_hits"):
            pair = (make_repeat_code(100), make_repeat_code(200))
            good = run_b2_tiktok_simulator(pair, SimEngineConfig(lookup=3))
            bad = run_b2_tiktok_simulator(
                pair, SimEngineConfig(lookup=3, inject_bug_missing_sl_next=True)
            )
            self.assertLess(
                bad.suffix_proposed,
                good.suffix_proposed,
                "Omitting sl_cur.next from propose_after tail must degrade suffix hits!",
            )

    # -------------------------------------------------------------------------
    # R5: Meta-QA — 2 Compliant Goldens (0% FP) + 12 Single-Fault Mutants (100% Kill)
    # -------------------------------------------------------------------------

    def test_r5_meta_qa_goldens_zero_false_positives(self) -> None:
        for name, cm, sm in (
            ("GoldenA_weak_lookup_loop_emit", GOLDEN_CMAKE_A, GOLDEN_SEAMS_A),
            ("GoldenB_param_lookup_array_emit", GOLDEN_CMAKE_B, GOLDEN_SEAMS_B),
        ):
            with self.subTest(golden=name):
                errs = _audit_all(cm, sm)
                self.assertEqual(errs, [], f"{name} falsely failed audit:\n" + "\n".join(errs))

    def test_r5_meta_qa_12_mutants_100_percent_killed(self) -> None:
        # Table of (mutant_id, target_file, old_snippet, new_snippet, expected_err_prefix)
        mutants: List[Tuple[str, str, str, str, str]] = [
            (
                "M01_MISSING_LOOKUP_GATE",
                "seams",
                "b2_suffix_mtp_env && session_lookup > 0 && b2_suffix_max_env > 0",
                "b2_suffix_mtp_env && b2_suffix_max_env > 0",
                "R2_LOOKUP_GATE_MISSING",
            ),
            (
                "M02_TOKS_STILL_3",
                "seams",
                "int32_t toks[4] = {0, 0, 0, 0};",
                "int32_t toks[3] = {0, 0, 0};",
                "R3_TIKSLOT_TOKS_TOO_NARROW",
            ),
            (
                "M03_PENDING_EMIT_TRUNC3",
                "seams",
                "if (pe.n_toks < 4) pe.toks[pe.n_toks++] = tok;",
                "if (pe.n_toks < 3) pe.toks[pe.n_toks++] = tok;",
                "R3_PENDING_EMIT_TRUNC3",
            ),
            (
                "M04_DRW2_ALLOWS_WLEN_GT2",
                "seams",
                "const bool try_drw2 = want_next_cur && kept_cur == 2 && S[size_t(cur)].wlen == 2 &&",
                "const bool try_drw2 = want_next_cur && kept_cur == 2 &&",
                "R3_DRW2_WLEN_GUARD_MISSING",
            ),
            (
                "M05_MISSING_MAX_NEW_GUARD",
                "seams",
                "if (sl.produced + k >= sl.max_new) return false;",
                "// dropped max_new check",
                "R3_CANDIDATE_BOUNDS_INCOMPLETE",
            ),
            (
                "M06_MISSING_HISTORY_APPEND",
                "seams",
                "slot_st.hist->append(sl.held.data() + held_before, size_t(out_kept));",
                "// forgot to sync accepted tokens",
                "R3_HISTORY_APPEND_MISSING",
            ),
            (
                "M07_MISSING_ENV_SWITCH",
                "seams",
                'const char* v = std::getenv("HERD_MUSA_B2_SUFFIX_MTP");\n        return !(v && v[0] == \'0\');',
                "return true;",
                "R2_ENV_MTP_MISSING",
            ),
            (
                "M08_UNCLAMPED_SUFFIX_MAX",
                "seams",
                "return std::clamp(std::atoi(v), 0, 2);",
                "return std::atoi(v);",
                "R2_ENV_MAX_UNCLAMPED",
            ),
            (
                "M09_EXTRA_MISSING_SL_NEXT",
                "seams",
                "const int32_t tail[2] = {sl_cur.next, g_next};\n        int32_t cand[2] = {0, 0};\n        const int n_cand = S[size_t(cur)].hist->propose_after(tail, 2, suffix_cap, cand);",
                "int32_t cand[2] = {0, 0};\n        const int n_cand = S[size_t(cur)].hist->propose_after(&g_next, 1, suffix_cap, cand);",
                "R3_PROPOSE_AFTER_BAD_TAIL",
            ),
            (
                "M10_DR0_DST_COLLISION_WLEN4",
                "seams",
                "const int dr0_dst = b2_wlen3_ready ? 3 : (b2_suffix_ready ? max_wlen : 2);",
                "const int dr0_dst = b2_wlen3_ready ? 3 : 2;",
                "R2_DR0_DST_COLLISION",
            ),
            (
                "M11_LINK_BATCH_COPY_DRAFT",
                "cmake",
                "LINK_PRIVATE strata_kernels)",
                "LINK_PRIVATE strata_kernels herd_feature_batch-copy-draft)",
                "R1_CMAKE_FORBIDDEN_LINK",
            ),
            (
                "M12_ROW0_PRELOAD_UNSAFE_T4",
                "seams",
                "if (row0_preloaded && t > 3) row0_preloaded = false;",
                "// dropped t > 3 guard",
                "R3_ROW0_PRELOAD_UNSAFE_T4",
            ),
        ]

        for mid, target, old, new, expected_code in mutants:
            with self.subTest(mutant=mid):
                if target == "seams":
                    self.assertIn(old, GOLDEN_SEAMS_A, f"{mid}: anchor missing in GOLDEN_SEAMS_A")
                    cm, sm = GOLDEN_CMAKE_A, GOLDEN_SEAMS_A.replace(old, new, 1)
                else:
                    self.assertIn(old, GOLDEN_CMAKE_A, f"{mid}: anchor missing in GOLDEN_CMAKE_A")
                    cm, sm = GOLDEN_CMAKE_A.replace(old, new, 1), GOLDEN_SEAMS_A
                errs = _audit_all(cm, sm)
                self.assertTrue(
                    any(e.startswith(expected_code) for e in errs),
                    f"{mid} survived! Expected {expected_code}, got: {errs}",
                )


if __name__ == "__main__":
    unittest.main()
