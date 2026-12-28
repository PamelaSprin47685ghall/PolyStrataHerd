#!/usr/bin/env python3
"""Wave X49 DFlash-2 attn_mix tap capture contract (Bug #1 adversarial QA).

Verifies `features/grouped-moe/src/seams.cpp` against the RadixArk/Qwen4-35B-A3B-Dflash2
tap contract (SGLang PR #55681, llama.cpp PR #33695):
  - RadixArk/Qwen4-35B-A3B-Dflash2 was trained on the mixed attention input (`attn_mix`,
    i.e. FP32 `xn_` output of `hc_attn` at `tap_il = target_layer_ids[s] + 1` = `[20, 24, 28, 32, 36]`),
    NOT the un-normalized 4-stream HC mean `tap_hc_mean(r_)` at `layer_tail(target_layer_ids[s])`.
  - Controlled via `HERD_MUSA_DF2_TAP_MODE`:
      unset / empty / "attn_mix" / "1" -> attn_mix (default ON)
      "hc_mean" / "0"                  -> hc_mean (legacy A/B fallback)
      any other value                  -> fail-closed (`stderr` + `std::abort()`)

Constrained Combinatorial Testing (CCT) + >=10 adversarial mutants + C++20 host oracle
simulation covering:
  R1: Fail-closed `HERD_MUSA_DF2_TAP_MODE` parser (unset/empty/"attn_mix"/"1"/"hc_mean"/"0"/invalid).
  R2: Layer index shift (`tap_il = taps[s] + 1` in attn_mix, `taps[s]` in hc_mean) + bounds
      validation (`tap_il < n_layer_`, GPU0 `[lo_, hi_)` / GPU1 `[lo_, hi_)`), including
      split=22 (`20` on GPU0 -> g0_n_taps=1) and split=20 (all 5 on GPU1 -> g0_n_taps=0).
  R3: No double-write / stale `hc_mean` overwrite:
      - `q4_1->df2_tap_slot_` stays all `-1` when `tap_attn_mix == true` (both dual-GPU and
        single-GPU `!eng->next_`).
      - `musa_q4_layer_tail` skips `tap_hc_mean` when `st->tap_attn_mix == true`, while
        preserving legacy `tap_hc_mean` intact when `false`.
  R4: ALL exit paths of BOTH `q4_gr_read_musa` AND `q4_gr_read_after_write_musa` (including
      `!imma_repack_active()`, `q4_gr_try_seg_fused`, `original_q4_gr_read*`, and `q4_gr_finish`)
      invoke the `attn_mix` capture helper (enforced by RAII scope guard or exhaustive exit hooks).
  R5: Capture helper invariants:
      - Fast zero-overhead early exit on `g_df2_attn_tap_count == 0`.
      - Guards `!e || !out_mixed || n <= 0 || e->rows_of_ || e->in_step_ || out_mixed != e->xn_`.
      - Matches `&w == entry.hc_attn` (never fires on `hc_ffn`, `out_hc_`, `d_hc_head_`).
      - Decode/window path (`!e->in_read_ && e->df2_row_off_ + n <= DFlash2Drafter::kMaxRows`):
        `DFlash2Drafter::tap_copy_rows(out_mixed, N, dst, dst_stride, N, n, e->st_)`.
      - Prefill/read path (`!e->recording_ && ring != nullptr`): 2D D2H `cudaMemcpy2DAsync`
        with `spitch = N * sizeof(float)` and `dpitch = nt * N * sizeof(float)`, ring wrap
        `(pos_ + off) % Qwen4::kDf2Ring`, setting `df2_ring_dirty_` / `g0_ring_dirty`.
  R6: Single-GPU (`!eng->next_` with `q4->df2_ != nullptr`) registration in `musa_engine_open`
      and symmetric teardown/counter decrement in `musa_dflash2_split_destroy` / `herd_musa_pre_engine_destroy`
      (no `g_df2_attn_tap_count` leak or dangling entry).
"""

from __future__ import annotations

import os
import re
import subprocess
import tempfile
import unittest
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[3]
SEAMS_CPP = REPO_ROOT / "features/grouped-moe/src/seams.cpp"


# =============================================================================
# C++ source helpers
# =============================================================================


def strip_cpp_comments(src: str) -> str:
    out: List[str] = []
    i, n = 0, len(src)
    while i < n:
        c = src[i]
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
        if c in ('"', "'"):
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
            continue
        out.append(c)
        i += 1
    return "".join(out)


def find_matching(src: str, open_pos: int, open_ch: str = "{", close_ch: str = "}") -> int:
    depth = 0
    i, n = open_pos, len(src)
    while i < n:
        c = src[i]
        if c in ('"', "'"):
            q = c
            i += 1
            while i < n:
                ch = src[i]
                i += 1
                if ch == "\\" and i < n:
                    i += 1
                elif ch == q:
                    break
            continue
        if c == open_ch:
            depth += 1
        elif c == close_ch:
            depth -= 1
            if depth == 0:
                return i
        i += 1
    return -1


def extract_function(src: str, name: str) -> Optional[str]:
    pat = re.compile(
        rf"(?:^|\n)[ \t]*(?:[A-Za-z_][\w:<>,\"() \t*&]*?\s+)?"
        rf"(?:[A-Za-z_]\w*::)*\b{re.escape(name)}\s*\("
    )
    for m in pat.finditer(src):
        ls = src.rfind("\n", 0, m.start() + 1) + 1
        prefix = src[ls : m.end() - 1].strip()
        if re.match(r"^(?:return|if|else|while|for|switch)\b", prefix):
            continue
        lp = m.end() - 1
        rp = find_matching(src, lp, "(", ")")
        if rp < 0:
            continue
        tail = src[rp + 1 :]
        mb = re.match(r"\s*(?:noexcept(?:\s*\([^)]*\))?\s*)?(?:const\s*)?\{", tail)
        if not mb:
            continue
        lb = rp + 1 + mb.end() - 1
        rb = find_matching(src, lb, "{", "}")
        if rb < 0:
            continue
        fn_text = src[ls : rb + 1]
        # Skip empty inline no-op stubs (`inline void foo(...) noexcept {}`) so real definitions win
        if src[lb + 1 : rb].strip() == "":
            continue
        return fn_text
    return None


def find_enclosing_function_for_token(src: str, token: str) -> Optional[Tuple[str, str]]:
    """Find the top-level C++ function definition whose body contains `token`."""
    idx = src.find(token)
    if idx < 0:
        return None
    # Walk backwards to locate candidate function headers
    pat = re.compile(
        r"(?:^|\n)[ \t]*(?:(?:static|inline|extern|const|constexpr|virtual)\s+)*"
        r"[A-Za-z_][\w:<>, \t*&]*?\s+([A-Za-z_]\w*)\s*\("
    )
    best: Optional[Tuple[str, str]] = None
    for m in pat.finditer(src, 0, idx):
        name = m.group(1)
        if name in ("if", "for", "while", "switch", "return", "catch"):
            continue
        lp = m.end() - 1
        rp = find_matching(src, lp, "(", ")")
        if rp < 0 or rp > idx:
            continue
        tail = src[rp + 1 :]
        mb = re.match(r"\s*(?:noexcept(?:\s*\([^)]*\))?\s*)?(?:const\s*)?\{", tail)
        if not mb:
            continue
        lb = rp + 1 + mb.end() - 1
        rb = find_matching(src, lb, "{", "}")
        if lb < idx < rb:
            best = (name, src[m.start() : rb + 1])
    return best


def strip_nested_blocks_for_returns(fn_body: str) -> List[Tuple[int, str]]:
    """Return all top-level/control-flow `return` statements (skipping nested lambdas/structs)."""
    lb = fn_body.find("{")
    if lb < 0:
        return []
    rb = find_matching(fn_body, lb, "{", "}")
    if rb < 0:
        return []
    inner = fn_body[lb + 1 : rb]
    # Blank out nested lambda bodies `[...](...){...}` and local `struct ... { ... };`
    chars = list(inner)
    for m in re.finditer(r"\b(?:struct|class)\s+[A-Za-z_]\w*\s*\{", inner):
        ob = m.end() - 1
        cb = find_matching(inner, ob, "{", "}")
        if cb > ob:
            for k in range(ob, cb + 1):
                if chars[k] != "\n":
                    chars[k] = " "
    for m in re.finditer(r"\[[^\]]*\]\s*(?:\([^)]*\))?\s*(?:noexcept\s*)?(?:->\s*[^\{;]+)?\{", inner):
        ob = m.end() - 1
        cb = find_matching(inner, ob, "{", "}")
        if cb > ob:
            for k in range(ob, cb + 1):
                if chars[k] != "\n":
                    chars[k] = " "
    masked = "".join(chars)
    rets: List[Tuple[int, str]] = []
    for m in re.finditer(r"\breturn\b[^;]*;", masked):
        rets.append((m.start(), m.group(0)))
    return rets


# =============================================================================
# Core static contract evaluator (rule IDs are stable for mutant killing)
# =============================================================================


@dataclass(frozen=True)
class AuditRule:
    rule_id: str
    detail: str


def audit_seams_df2_attn_mix(raw_src: str) -> List[AuditRule]:
    src = strip_cpp_comments(raw_src)
    errs: List[AuditRule] = []

    def fail(rid: str, msg: str) -> None:
        errs.append(AuditRule(rid, msg))

    # -------------------------------------------------------------------------
    # R1: Fail-closed HERD_MUSA_DF2_TAP_MODE parser
    # -------------------------------------------------------------------------
    env_tok = '"HERD_MUSA_DF2_TAP_MODE"'
    env_found = find_enclosing_function_for_token(src, env_tok)
    if env_found is None:
        fail("R1_TAP_MODE_PARSER_MISSING", "Missing HERD_MUSA_DF2_TAP_MODE parser function")
        parser_fn = ""
    else:
        _, parser_fn = env_found
        # Must accept unset/empty -> true (default attn_mix)
        has_default_true = (
            re.search(r"(!\s*\w+|\w+\s*==\s*nullptr|\*\w+\s*==\s*'\\0'|\w+\[0\]\s*==\s*'\\0')[^;]*return\s+true", parser_fn)
            is not None
        )
        if not has_default_true:
            fail("R1_DEFAULT_NOT_ATTN_MIX", "HERD_MUSA_DF2_TAP_MODE must default to attn_mix (true) when unset/empty")
        for literal in ('"attn_mix"', '"hc_mean"'):
            if literal not in parser_fn:
                fail("R1_MISSING_MODE_LITERAL", f"HERD_MUSA_DF2_TAP_MODE parser missing {literal}")
        # Check "1" -> true and "0" -> false handling
        has_one_zero = (
            ('"1"' in parser_fn or "'1'" in parser_fn)
            and ('"0"' in parser_fn or "'0'" in parser_fn)
        )
        if not has_one_zero:
            fail("R1_MISSING_01_ALIASES", "HERD_MUSA_DF2_TAP_MODE parser must handle '1' and '0' aliases")
        # Must fail-closed on invalid values: stderr diagnostic + abort()
        if "stderr" not in parser_fn or not re.search(r"\b(?:std::)?abort\s*\(", parser_fn):
            fail("R1_INVALID_NOT_FAIL_CLOSED", "HERD_MUSA_DF2_TAP_MODE must print to stderr and std::abort() on unknown values")

    # -------------------------------------------------------------------------
    # R2: Layer index shift (+1 for attn_mix, +0 for hc_mean) + bounds checks
    # -------------------------------------------------------------------------
    init_fn = extract_function(src, "musa_dflash2_split_init")
    if not init_fn:
        fail("R2_SPLIT_INIT_MISSING", "musa_dflash2_split_init missing")
        init_fn = ""
    else:
        # Must compute shifted tap_il = tap_attn_mix ? (il + 1) : il (or equivalent)
        has_shift = (
            re.search(r"(?:tap_attn_mix|attn_mix)[^;\n]*\+\s*1", init_fn) is not None
            or re.search(r"\+\s*\(\s*(?:tap_attn_mix|attn_mix)\s*\?\s*1\s*:\s*0\s*\)", init_fn) is not None
            or re.search(r"const\s+int\s+\w+\s*=\s*(?:tap_attn_mix|attn_mix)\s*\?\s*1\s*:\s*0", init_fn) is not None
        )
        if not has_shift:
            fail("R2_MISSING_PLUS1_SHIFT", "musa_dflash2_split_init missing +1 layer shift for attn_mix mode")

        # Must validate shifted tap_il against n_layer_ AND card bounds [lo_, hi_)
        has_nlayer_bound = (
            re.search(r"tap_il\s*>=\s*q4_[01]->n_layer_|tap_il\s*<\s*0\s*\|\|\s*tap_il\s*>=\s*", init_fn) is not None
            or re.search(r"\btap_il\s*<\s*q4_[01]->n_layer_\b", init_fn) is not None
        )
        has_card_bounds = (
            re.search(r"on_g0\s*=\s*(?:in_model\s*&&\s*)?\(\s*\w+\s*>=\s*q4_0->lo_\s*&&\s*\w+\s*<\s*q4_0->hi_", init_fn) is not None
            and re.search(r"on_g1\s*=\s*(?:in_model\s*&&\s*)?\(\s*\w+\s*>=\s*q4_1->lo_\s*&&\s*\w+\s*<\s*q4_1->hi_", init_fn) is not None
        )
        if not (has_nlayer_bound and has_card_bounds):
            fail("R2_BOUNDS_CHECK_INCOMPLETE", "musa_dflash2_split_init must validate shifted tap_il against [0, n_layer_) and GPU0/GPU1 [lo_, hi_)")

        # Must log tap_mode in [herd-df2] loaded diagnostic
        if "tap_mode=" not in init_fn:
            fail("R2_LOG_MISSING_TAP_MODE", "[herd-df2] loaded log must print tap_mode=")

        # R3a: When tap_attn_mix is true, q4_1->df2_tap_slot_ MUST NOT be populated (stays all -1)
        # Check that assignment `q4_1->df2_tap_slot_[...] = s;` is guarded by `!tap_attn_mix` / `!st->tap_attn_mix`
        m_assign = re.search(r"q4_1->df2_tap_slot_\s*\[[^\]]+\]\s*=\s*\w+\s*;", init_fn)
        if m_assign is None:
            fail("R3_LEGACY_DF2_TAP_SLOT_MISSING", "Legacy hc_mean path must still populate q4_1->df2_tap_slot_")
        else:
            # Inspect ~260 chars before the assignment for a guard disabling it in attn_mix mode
            ctx_before = init_fn[max(0, m_assign.start() - 320) : m_assign.start()]
            has_guard = (
                re.search(r"if\s*\([^)]*!\s*(?:st->)?tap_attn_mix", ctx_before) is not None
                or re.search(r"if\s*\([^)]*(?:st->)?tap_attn_mix\s*==\s*false", ctx_before) is not None
                or re.search(r"if\s*\([^)]*(?:st->)?tap_attn_mix[^)]*\)\s*\{[^{}]*\}\s*else", ctx_before, re.S) is not None
                or re.search(r"if\s*\(\s*(?:st->)?tap_attn_mix\s*\)\s*\{.*?else\s*\{", ctx_before, re.S) is not None
            )
            if not has_guard:
                fail("R3_DF2_TAP_SLOT_NOT_GUARDED", "q4_1->df2_tap_slot_[...] assignment must be skipped when tap_attn_mix is true to prevent upstream layer_tail hc_mean overwrite")

    # -------------------------------------------------------------------------
    # R3b: musa_q4_layer_tail skips tap_hc_mean when st->tap_attn_mix == true
    # -------------------------------------------------------------------------
    tail_fn = extract_function(src, "musa_q4_layer_tail")
    if not tail_fn:
        fail("R3_LAYER_TAIL_MISSING", "musa_q4_layer_tail missing")
    else:
        if "original_q4_layer_tail" not in tail_fn:
            fail("R3_LAYER_TAIL_NO_ORIG", "musa_q4_layer_tail must call original_q4_layer_tail")
        if "tap_hc_mean" not in tail_fn:
            fail("R3_LAYER_TAIL_NO_LEGACY_HC_MEAN", "musa_q4_layer_tail must preserve legacy tap_hc_mean for hc_mean mode")
        idx_hc = tail_fn.find("tap_hc_mean")
        pre_tail = tail_fn[:idx_hc]
        has_skip = (
            re.search(r"if\s*\([^)]*st->tap_attn_mix[^)]*\)\s*return\s*;", pre_tail) is not None
            or re.search(r"if\s*\([^)]*!\s*st\b[^)]*\|\|\s*st->tap_attn_mix", pre_tail) is not None
        )
        if not has_skip:
            fail("R3_LAYER_TAIL_NO_ATTN_MIX_SKIP", "musa_q4_layer_tail must return early before tap_hc_mean when st->tap_attn_mix is true")

    # -------------------------------------------------------------------------
    # R4: Both q4_gr_read_musa and q4_gr_read_after_write_musa invoke capture on EVERY exit path
    # -------------------------------------------------------------------------
    capture_call_pat = re.compile(r"\bmusa_df2_maybe_capture_attn_tap\s*\(")
    # Also accept a clearly named RAII guard calling the capture helper in its destructor
    for gr_name in ("q4_gr_read_musa", "q4_gr_read_after_write_musa"):
        fn = extract_function(src, gr_name)
        if not fn:
            fail("R4_GR_HOOK_MISSING", f"{gr_name} missing")
            continue
        has_raii_guard = (
            re.search(
                r"struct\s+\w+\s*\{[^}]*~\w+\s*\(\s*\)[^{]*\{[^}]*musa_df2_maybe_capture_attn_tap\s*\(",
                fn,
                re.S,
            )
            is not None
        )
        # Check if RAII guard is constructed BEFORE the very first return (including !imma_repack_active())
        if has_raii_guard:
            # Find position of guard instantiation (closing `}` of struct followed by identifier/init)
            m_struct = re.search(
                r"struct\s+(\w+)\s*\{[^}]*~\1\s*\(\s*\)[^{]*\{[^}]*musa_df2_maybe_capture_attn_tap\s*\([^}]*\}\s*;\s*\1\s+\w+|"
                r"struct\s+(\w+)\s*\{[^}]*~\2\s*\(\s*\)[^{]*\{[^}]*musa_df2_maybe_capture_attn_tap\s*\([^}]*\}\s+\w+\s*\{",
                fn,
                re.S,
            )
            # Also allow top-level/helper RAII struct declared outside `gr_name`
            if m_struct is not None:
                guard_pos = m_struct.end()
            else:
                guard_pos = fn.find("musa_df2_maybe_capture_attn_tap")
            # Ensure guard is active before `!imma_repack_active()` early return
            m_imma = re.search(r"if\s*\(\s*!\s*imma_repack_active\s*\(\s*\)\s*\)", fn)
            if m_imma is not None and guard_pos > m_imma.start():
                fail("R4_IMMA_INACTIVE_BYPASSES_CAPTURE", f"{gr_name}: !imma_repack_active() return happens before attn_mix capture guard")
        else:
            # Check for external RAII guard object (e.g. `Df2AttnTapCaptureGuard ...`)
            m_ext_guard = re.search(r"\b\w*AttnTap\w*Guard\b\s+\w+\s*[\(\{]", fn)
            if m_ext_guard is not None:
                guard_type = re.search(r"\b(\w*AttnTap\w*Guard)\b", m_ext_guard.group(0)).group(1)
                m_def = re.search(
                    rf"struct\s+{re.escape(guard_type)}\s*\{{[^}}]*~{re.escape(guard_type)}\s*\([^)]*\)[^{{]*\{{[^}}]*musa_df2_maybe_capture_attn_tap\s*\(",
                    src,
                    re.S,
                )
                if m_def is None:
                    fail("R4_GUARD_DEF_MISSING", f"{gr_name}: RAII guard {guard_type} does not call musa_df2_maybe_capture_attn_tap")
                m_imma = re.search(r"if\s*\(\s*!\s*imma_repack_active\s*\(\s*\)\s*\)", fn)
                if m_imma is not None and m_ext_guard.start() > m_imma.start():
                    fail("R4_IMMA_INACTIVE_BYPASSES_CAPTURE", f"{gr_name}: !imma_repack_active() precedes {guard_type}")
            else:
                # Exhaustive explicit call check: EVERY return path AND function end must call capture helper!
                lb = fn.find("{")
                rb = find_matching(fn, lb, "{", "}")
                body = fn[lb + 1 : rb]
                rets = strip_nested_blocks_for_returns(fn)
                # Check !imma_repack_active() block explicitly
                m_imma = re.search(r"if\s*\(\s*!\s*imma_repack_active\s*\(\s*\)\s*\)\s*\{", body)
                if m_imma is not None:
                    cb = find_matching(body, m_imma.end() - 1, "{", "}")
                    if not capture_call_pat.search(body[m_imma.start() : cb + 1]):
                        fail("R4_IMMA_INACTIVE_BYPASSES_CAPTURE", f"{gr_name}: !imma_repack_active() path skips musa_df2_maybe_capture_attn_tap")
                # Check every return has a capture call closely preceding it (within the same branch)
                if not capture_call_pat.search(body):
                    fail("R4_GR_HOOK_MISSING_CAPTURE", f"{gr_name} does not call musa_df2_maybe_capture_attn_tap")
                else:
                    # Check final fallthrough end of function
                    last_ret_end = rets[-1][0] + len(rets[-1][1]) if rets else 0
                    tail_region = body[last_ret_end:]
                    if not capture_call_pat.search(tail_region):
                        fail("R4_GR_FALLTHROUGH_MISSING_CAPTURE", f"{gr_name} fallthrough exit missing musa_df2_maybe_capture_attn_tap")
                    for rpos, _ in rets:
                        window = body[max(0, rpos - 220) : rpos]
                        if not capture_call_pat.search(window):
                            fail("R4_GR_RETURN_MISSING_CAPTURE", f"{gr_name} has a return path bypassing musa_df2_maybe_capture_attn_tap")
                            break

    # -------------------------------------------------------------------------
    # R5: musa_df2_maybe_capture_attn_tap invariants
    # -------------------------------------------------------------------------
    cap_fn = extract_function(src, "musa_df2_maybe_capture_attn_tap")
    if not cap_fn:
        fail("R5_CAPTURE_HELPER_MISSING", "musa_df2_maybe_capture_attn_tap missing")
    else:
        if "g_df2_attn_tap_count" not in cap_fn:
            fail("R5_MISSING_FAST_ATOMIC_GATE", "musa_df2_maybe_capture_attn_tap must fast-exit on g_df2_attn_tap_count == 0")
        for guard_tok, rid in (
            ("rows_of_", "R5_MISSING_ROWS_OF_GUARD"),
            ("in_step_", "R5_MISSING_IN_STEP_GUARD"),
            ("out_mixed != e->xn_", "R5_MISSING_OUT_MIXED_EQ_XN_GUARD"),
        ):
            if rid == "R5_MISSING_OUT_MIXED_EQ_XN_GUARD":
                if not (
                    re.search(r"out_mixed\s*!=\s*e->xn_|e->xn_\s*!=\s*out_mixed", cap_fn)
                    or re.search(r"out_mixed\s*==\s*e->xn_", cap_fn)
                ):
                    fail(rid, "musa_df2_maybe_capture_attn_tap must guard out_mixed == e->xn_")
            elif guard_tok not in cap_fn:
                fail(rid, f"musa_df2_maybe_capture_attn_tap missing {guard_tok} guard")
        # Must match &w against registered hc_attn pointer
        if not re.search(r"&\s*w\b", cap_fn):
            fail("R5_MISSING_HC_ATTN_PTR_MATCH", "musa_df2_maybe_capture_attn_tap must match &w against registered hc_attn pointers")
        # Must copy decode/window taps via tap_copy_rows (NOT tap_hc_mean!)
        if "tap_copy_rows" not in cap_fn:
            fail("R5_MISSING_TAP_COPY_ROWS", "musa_df2_maybe_capture_attn_tap must use DFlash2Drafter::tap_copy_rows for decode/window path")
        if "tap_hc_mean" in cap_fn:
            fail("R5_MUST_NOT_CALL_TAP_HC_MEAN", "musa_df2_maybe_capture_attn_tap must NOT call tap_hc_mean")
        # Must handle prefill/read path via cudaMemcpy2DAsync with exact spitch/dpitch & ring wraparound
        if "in_read_" not in cap_fn or "cudaMemcpy2DAsync" not in cap_fn:
            fail("R5_MISSING_PREFILL_RING_D2H", "musa_df2_maybe_capture_attn_tap missing in_read_ / cudaMemcpy2DAsync prefill ring path")
        if "kDf2Ring" not in cap_fn:
            fail("R5_MISSING_RING_WRAP", "musa_df2_maybe_capture_attn_tap missing kDf2Ring wraparound")
        has_spitch = re.search(r"spitch\s*=\s*size_t\s*\(\s*N\s*\)\s*\*\s*sizeof\s*\(\s*float\s*\)", cap_fn) is not None
        has_dpitch = (
            re.search(r"dpitch\s*=\s*size_t\s*\(\s*nt\s*\)\s*\*\s*size_t\s*\(\s*N\s*\)\s*\*\s*sizeof\s*\(\s*float\s*\)", cap_fn) is not None
            or re.search(r"dpitch\s*=\s*size_t\s*\(\s*nt\s*\)\s*\*\s*spitch", cap_fn) is not None
        )
        if not (has_spitch and has_dpitch):
            fail("R5_WRONG_RING_PITCH", "musa_df2_maybe_capture_attn_tap must set spitch = N*sizeof(float) and dpitch = nt*N*sizeof(float)")
        if "df2_ring_dirty_" not in cap_fn or "g0_ring_dirty" not in cap_fn:
            fail("R5_MISSING_RING_DIRTY_FLAGS", "musa_df2_maybe_capture_attn_tap must set df2_ring_dirty_ (GPU1/single-GPU) and g0_ring_dirty (GPU0)")

    # -------------------------------------------------------------------------
    # R6: Single-GPU registration + symmetric cleanup / g_df2_attn_tap_count decrement
    # -------------------------------------------------------------------------
    open_fn = extract_function(src, "musa_engine_open")
    if not open_fn:
        fail("R6_ENGINE_OPEN_MISSING", "musa_engine_open missing")
    else:
        # Must register single-GPU attn_mix taps when !eng->next_ (or inside a single-GPU helper called by musa_engine_open)
        has_single_call = (
            re.search(r"musa_dflash2_single_\w+\s*\(", open_fn) is not None
            or re.search(r"musa_df2_attn_tap_register\s*\(", open_fn) is not None
            or ("!eng->next_" in open_fn and "df2_" in open_fn)
        )
        if not has_single_call:
            fail("R6_MISSING_SINGLE_GPU_INIT", "musa_engine_open must also wire attn_mix tap registration for single-GPU (!eng->next_)")

    # Verify g_df2_attn_tap_count increments AND decrements symmetrically
    n_inc = len(re.findall(r"g_df2_attn_tap_count\s*\.\s*fetch_add\s*\(", src))
    n_dec = len(re.findall(r"g_df2_attn_tap_count\s*\.\s*fetch_sub\s*\(", src))
    if n_inc == 0:
        fail("R6_MISSING_ATTN_TAP_COUNT_INC", "g_df2_attn_tap_count.fetch_add missing")
    if n_dec == 0:
        fail("R6_MISSING_ATTN_TAP_COUNT_DEC", "g_df2_attn_tap_count.fetch_sub missing on teardown/cleanup")

    destroy_fn = extract_function(src, "musa_dflash2_split_destroy")
    pre_destroy_fn = extract_function(src, "herd_musa_pre_engine_destroy")
    cleanup_text = (destroy_fn or "") + "\n" + (pre_destroy_fn or "")
    if "g_df2_attn_tap_count" not in cleanup_text and not re.search(r"musa_df2_.*(?:unregister|destroy|cleanup)\s*\(", cleanup_text):
        fail("R6_CLEANUP_NOT_WIRED", "Teardown path must unregister attn_mix tap entries and decrement g_df2_attn_tap_count")
    # Single-GPU engines are not in musa_dflash2_split_map(); teardown MUST unregister e0/e BEFORE early return on split-map miss!
    if destroy_fn:
        idx_find = destroy_fn.find("musa_dflash2_split_map")
        idx_unreg_e0 = destroy_fn.find("musa_df2_attn_tap_unregister")
        if idx_find >= 0 and (idx_unreg_e0 < 0 or idx_unreg_e0 > idx_find):
            if "musa_df2_attn_tap_unregister" not in (pre_destroy_fn or ""):
                fail("R6_SINGLE_GPU_TEARDOWN_LEAK", "Single-GPU attn_mix entry must be unregistered before musa_dflash2_split_map lookup early-return")

    # Verify single-GPU registration clears q4->df2_tap_slot_ to -1 when attn_mix is active
    single_fn_m = re.search(r"(musa_dflash2_single_\w*|musa_df2_single_\w*)\s*\(", open_fn or "")
    if single_fn_m:
        sfn = extract_function(src, single_fn_m.group(1))
        if not sfn:
            fail("R6_SINGLE_HELPER_BODY_MISSING", f"Helper {single_fn_m.group(1)} body not found")
        else:
            if "df2_tap_slot_" not in sfn or "-1" not in sfn:
                fail("R6_SINGLE_NO_CLEAR_TAP_SLOT", "Single-GPU attn_mix init must clear q4->df2_tap_slot_ to -1 to suppress upstream layer_tail hc_mean")
            if "+ 1" not in sfn and "+1" not in sfn:
                fail("R6_SINGLE_NO_PLUS1_SHIFT", "Single-GPU attn_mix init must shift tap_il = taps[s] + 1")

    return errs


# =============================================================================
# Constrained Combinatorial Testing (CCT) + C++20 host behavioral oracle
# =============================================================================

HOST_ORACLE_CPP = r"""
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

struct GrWeights { int id; };

enum class TapMode { kAttnMix, kHcMean, kInvalid };

static TapMode parse_tap_mode(const char* v) {
    if (!v || v[0] == '\0') return TapMode::kAttnMix;
    if (std::strcmp(v, "attn_mix") == 0 || std::strcmp(v, "1") == 0) return TapMode::kAttnMix;
    if (std::strcmp(v, "hc_mean") == 0 || std::strcmp(v, "0") == 0) return TapMode::kHcMean;
    return TapMode::kInvalid;
}

struct TapPlan {
    bool ok = false;
    bool tap_attn_mix = true;
    int g0_n_taps = 0;
    int g1_n_taps = 0;
    std::vector<int> g0_tap_slot;
    std::vector<int> g0_tap_local;
    std::vector<int> g0_slot_ids;
    std::vector<int> g1_df2_tap_slot;   // upstream layer_tail slot table
    std::vector<int> g1_attn_tap_slot;  // attn_mix layer_head slot table
};

static TapPlan plan_dual_taps(const std::vector<int>& raw_taps, int n_layer, int split, TapMode mode) {
    TapPlan p;
    if (mode == TapMode::kInvalid || raw_taps.empty()) return p;
    p.tap_attn_mix = (mode == TapMode::kAttnMix);
    const int shift = p.tap_attn_mix ? 1 : 0;
    p.g0_tap_slot.assign(size_t(n_layer), -1);
    p.g0_tap_local.assign(size_t(n_layer), -1);
    p.g1_df2_tap_slot.assign(size_t(n_layer), -1);
    p.g1_attn_tap_slot.assign(size_t(n_layer), -1);
    for (int s = 0; s < int(raw_taps.size()); ++s) {
        const int tap_il = raw_taps[size_t(s)] + shift;
        if (tap_il < 0 || tap_il >= n_layer) return p;
        if (tap_il < split) {
            const int lk = int(p.g0_slot_ids.size());
            p.g0_tap_slot[size_t(tap_il)] = s;
            p.g0_tap_local[size_t(tap_il)] = lk;
            p.g0_slot_ids.push_back(s);
        } else {
            if (p.tap_attn_mix) {
                p.g1_attn_tap_slot[size_t(tap_il)] = s;
            } else {
                p.g1_df2_tap_slot[size_t(tap_il)] = s;
            }
            ++p.g1_n_taps;
        }
    }
    p.g0_n_taps = int(p.g0_slot_ids.size());
    p.ok = true;
    return p;
}

// Simulate 2D ring D2H with wraparound (spitch = N, dpitch = nt * N) and decode landing scatter
static void sim_capture_decode(const float* src, int N, float* dst_base, int dst_slots,
                               int row_off, int slot_idx, int n) {
    for (int r = 0; r < n; ++r) {
        float* d = dst_base + (size_t(row_off + r) * size_t(dst_slots) + size_t(slot_idx)) * size_t(N);
        std::memcpy(d, src + size_t(r) * size_t(N), size_t(N) * sizeof(float));
    }
}

static void sim_capture_ring(const float* src, int N, float* ring, int kRing, int nt,
                             int64_t pos0, int global_slot, int n) {
    int off = 0;
    while (off < n) {
        const int rslot = int((pos0 + off) % kRing);
        const int m = std::min(n - off, kRing - rslot);
        for (int r = 0; r < m; ++r) {
            float* d = ring + (size_t(rslot + r) * size_t(nt) + size_t(global_slot)) * size_t(N);
            const float* s = src + size_t(off + r) * size_t(N);
            std::memcpy(d, s, size_t(N) * sizeof(float));
        }
        off += m;
    }
}

int main() {
    // 1. Env parser CCT table
    assert(parse_tap_mode(nullptr) == TapMode::kAttnMix);
    assert(parse_tap_mode("") == TapMode::kAttnMix);
    assert(parse_tap_mode("attn_mix") == TapMode::kAttnMix);
    assert(parse_tap_mode("1") == TapMode::kAttnMix);
    assert(parse_tap_mode("hc_mean") == TapMode::kHcMean);
    assert(parse_tap_mode("0") == TapMode::kHcMean);
    assert(parse_tap_mode("foo") == TapMode::kInvalid);
    assert(parse_tap_mode("2") == TapMode::kInvalid);
    assert(parse_tap_mode("attn") == TapMode::kInvalid);
    assert(parse_tap_mode("ATTN_MIX") == TapMode::kInvalid);

    // 2. RadixArk Qwen4-35B-A3B [19,23,27,31,35] x split={22, 20, 19} x mode={attn_mix, hc_mean}
    const std::vector<int> radix_taps = {19, 23, 27, 31, 35};
    {
        // split=22, attn_mix -> shifted [20,24,28,32,36]: 20 on GPU0 (g0=1), [24,28,32,36] on GPU1
        auto p = plan_dual_taps(radix_taps, 40, 22, TapMode::kAttnMix);
        assert(p.ok && p.g0_n_taps == 1 && p.g1_n_taps == 4);
        assert(p.g0_tap_slot[20] == 0 && p.g0_tap_local[20] == 0 && p.g0_tap_slot[19] == -1);
        assert(p.g1_attn_tap_slot[24] == 1 && p.g1_attn_tap_slot[28] == 2 &&
               p.g1_attn_tap_slot[32] == 3 && p.g1_attn_tap_slot[36] == 4);
        for (int il = 0; il < 40; ++il) assert(p.g1_df2_tap_slot[size_t(il)] == -1);
    }
    {
        // split=20, attn_mix -> shifted [20,24,28,32,36]: ALL 5 on GPU1 (g0=0)!
        auto p = plan_dual_taps(radix_taps, 40, 20, TapMode::kAttnMix);
        assert(p.ok && p.g0_n_taps == 0 && p.g1_n_taps == 5);
        assert(p.g1_attn_tap_slot[20] == 0);
        for (int il = 0; il < 40; ++il) assert(p.g1_df2_tap_slot[size_t(il)] == -1);
    }
    {
        // split=20, hc_mean -> unshifted [19,23,27,31,35]: 19 on GPU0 (g0=1), [23,27,31,35] in legacy df2_tap_slot_
        auto p = plan_dual_taps(radix_taps, 40, 20, TapMode::kHcMean);
        assert(p.ok && p.g0_n_taps == 1 && p.g1_n_taps == 4);
        assert(p.g0_tap_slot[19] == 0 && p.g1_df2_tap_slot[23] == 1 && p.g1_df2_tap_slot[35] == 4);
        for (int il = 0; il < 40; ++il) assert(p.g1_attn_tap_slot[size_t(il)] == -1);
    }
    {
        // Boundary: last layer tap 39 with attn_mix -> tap_il=40 == n_layer -> MUST fail-closed!
        auto p = plan_dual_taps({19, 39}, 40, 22, TapMode::kAttnMix);
        assert(!p.ok);
        // Same tap 39 with hc_mean -> tap_il=39 < 40 -> valid!
        auto p2 = plan_dual_taps({19, 39}, 40, 22, TapMode::kHcMean);
        assert(p2.ok);
    }

    // 3. Ring wraparound + decode landing exact layout equivalence (no cross-slot corruption)
    const int kRing = 16, nt = 5, N = 8;
    std::vector<float> ring(size_t(kRing) * nt * N, -999.0f);
    // Write 6 rows starting at pos0 = 13 -> wraps 13,14,15,0,1,2 across all 5 slots (slot 0 from GPU0, slots 1..4 from GPU1)
    for (int s = 0; s < nt; ++s) {
        std::vector<float> xn(size_t(6) * N);
        for (int r = 0; r < 6; ++r)
            for (int c = 0; c < N; ++c)
                xn[size_t(r) * N + c] = float((13 + r) * 1000 + s * 100 + c);
        sim_capture_ring(xn.data(), N, ring.data(), kRing, nt, 13, s, 6);
    }
    for (int r = 0; r < 6; ++r) {
        const int rslot = (13 + r) % kRing;
        for (int s = 0; s < nt; ++s)
            for (int c = 0; c < N; ++c) {
                const float got = ring[(size_t(rslot) * nt + s) * N + c];
                const float want = float((13 + r) * 1000 + s * 100 + c);
                assert(got == want);
            }
    }

    // Decode landing: row_off=2, n=3, g0_n_taps=1 scattered to slot 0, GPU1 slots 1..4 written directly
    std::vector<float> landing(size_t(8) * nt * N, -1.0f);
    std::vector<float> g0_cur(size_t(8) * 1 * N, -1.0f);
    for (int s = 0; s < nt; ++s) {
        std::vector<float> xn(size_t(3) * N);
        for (int r = 0; r < 3; ++r)
            for (int c = 0; c < N; ++c)
                xn[size_t(r) * N + c] = float((r + 2) * 1000 + s * 100 + c);
        if (s == 0) sim_capture_decode(xn.data(), N, g0_cur.data(), 1, 2, 0, 3);
        else sim_capture_decode(xn.data(), N, landing.data(), nt, 2, s, 3);
    }
    // Scatter g0_cur -> landing slot 0
    for (int r = 0; r < 3; ++r)
        std::memcpy(&landing[(size_t(2 + r) * nt + 0) * N], &g0_cur[size_t(2 + r) * N], size_t(N) * sizeof(float));
    for (int r = 2; r < 5; ++r)
        for (int s = 0; s < nt; ++s)
            for (int c = 0; c < N; ++c)
                assert(landing[(size_t(r) * nt + s) * N + c] == float(r * 1000 + s * 100 + c));

    std::puts("X49_ATTN_MIX_ORACLE_PASS");
    return 0;
}
"""


# =============================================================================
# Synthetic GOOD fixture + 12 adversarial mutants (proves rules kill real bugs)
# =============================================================================

GOOD_FIXTURE = r"""
std::atomic<int> g_df2_attn_tap_count{0};

static bool musa_df2_tap_mode_attn_mix() noexcept {
    const char* v = std::getenv("HERD_MUSA_DF2_TAP_MODE");
    if (!v || v[0] == '\0') return true;
    if (std::strcmp(v, "attn_mix") == 0 || std::strcmp(v, "1") == 0) return true;
    if (std::strcmp(v, "hc_mean") == 0 || std::strcmp(v, "0") == 0) return false;
    std::fprintf(stderr, "[herd-df2] FATAL: invalid HERD_MUSA_DF2_TAP_MODE='%s'\n", v);
    std::abort();
}

static void musa_df2_maybe_capture_attn_tap(Qwen4* e, const Qwen4::GrWeights& w,
                                            const float* out_mixed, int n) {
    if (g_df2_attn_tap_count.load(std::memory_order_relaxed) == 0) return;
    if (!e || !out_mixed || n <= 0 || e->rows_of_ || e->in_step_ || out_mixed != e->xn_) return;
    const auto* entry = lookup_attn_tap(e, &w);
    if (!entry) return;
    const int N = e->n_embd_;
    const int nt = entry->nt;
    if (!e->in_read_ && e->df2_row_off_ + n <= DFlash2Drafter::kMaxRows) {
        DFlash2Drafter::tap_copy_rows(out_mixed, int64_t(N), entry->dst, int64_t(entry->dst_slots) * N, N, n, e->st_);
    } else if (!e->recording_ && entry->ring) {
        const size_t spitch = size_t(N) * sizeof(float);
        const size_t dpitch = size_t(nt) * size_t(N) * sizeof(float);
        int off = 0;
        while (off < n) {
            const int rslot = int((e->pos_ + off) % Qwen4::kDf2Ring);
            const int m = std::min(n - off, Qwen4::kDf2Ring - rslot);
            cudaMemcpy2DAsync(entry->ring + rslot, dpitch, out_mixed + off * N, spitch, spitch, size_t(m), cudaMemcpyDeviceToHost, e->st_);
            off += m;
        }
        if (entry->is_g0) entry->st->g0_ring_dirty = true;
        else e->df2_ring_dirty_ = true;
    }
}

struct Df2AttnTapCaptureGuard {
    Qwen4* e;
    const Qwen4::GrWeights& w;
    const float* out_mixed;
    int n;
    ~Df2AttnTapCaptureGuard() { musa_df2_maybe_capture_attn_tap(e, w, out_mixed, n); }
};

void q4_gr_read_musa(Qwen4* e, const Qwen4::GrWeights& w, const float* r_in,
                     float* out_mixed, void* out_xq, float* out_inj, int n) {
    Df2AttnTapCaptureGuard df2_tap_guard{e, w, out_mixed, n};
    if (!imma_repack_active()) {
        original_q4_gr_read(e, w, r_in, out_mixed, out_xq, out_inj, n);
        return;
    }
    if (q4_gr_try_seg_fused(e, w, const_cast<float*>(r_in), nullptr, nullptr, out_mixed, out_xq, out_inj, n, false)) {
        return;
    }
    q4_gr_finish(e, w, false, out_mixed, out_xq, out_inj, n);
}

void q4_gr_read_after_write_musa(Qwen4* e, const Qwen4::GrWeights& w, float* r_io,
                                 const float* block_out, const float* prev_inj,
                                 float* out_mixed, void* out_xq, float* out_inj, int n) {
    Df2AttnTapCaptureGuard df2_tap_guard{e, w, out_mixed, n};
    if (!imma_repack_active()) {
        original_q4_gr_read_after_write(e, w, r_io, block_out, prev_inj, out_mixed, out_xq, out_inj, n);
        return;
    }
    q4_gr_finish(e, w, false, out_mixed, out_xq, out_inj, n);
}

bool musa_dflash2_split_init(Engine* eng, const Options& o) noexcept {
    const bool tap_attn_mix = musa_df2_tap_mode_attn_mix();
    st->tap_attn_mix = tap_attn_mix;
    for (int il : taps) {
        const int tap_il = tap_attn_mix ? (il + 1) : il;
        if (tap_il < 0 || tap_il >= q4_1->n_layer_) return false;
        const bool on_g0 = (tap_il >= q4_0->lo_ && tap_il < q4_0->hi_);
        const bool on_g1 = (tap_il >= q4_1->lo_ && tap_il < q4_1->hi_);
        if (!on_g0 && !on_g1) return false;
    }
    q4_1->df2_tap_slot_.assign(size_t(q4_1->n_layer_), -1);
    for (int s = 0; s < int(taps.size()); ++s) {
        const int tap_il = tap_attn_mix ? (taps[s] + 1) : taps[s];
        if (tap_il >= q4_1->lo_ && tap_il < q4_1->hi_ && tap_il < q4_1->n_layer_) {
            if (!tap_attn_mix) q4_1->df2_tap_slot_[size_t(tap_il)] = s;
        }
    }
    if (tap_attn_mix) g_df2_attn_tap_count.fetch_add(1, std::memory_order_release);
    std::fprintf(stderr, "[herd-df2] loaded tap_mode=%s\n", tap_attn_mix ? "attn_mix" : "hc_mean");
    return true;
}

void musa_dflash2_single_attn_tap_init(Engine* eng) noexcept {
    if (!eng || eng->next_) return;
    auto* q4 = dynamic_cast<Qwen4*>(eng);
    if (!q4 || !q4->df2_) return;
    const bool tap_attn_mix = musa_df2_tap_mode_attn_mix();
    if (!tap_attn_mix) return;
    q4->df2_tap_slot_.assign(size_t(q4->n_layer_), -1);
    for (int s = 0; s < int(taps.size()); ++s) {
        const int tap_il = taps[s] + 1;
        register_entry(q4, tap_il, s);
    }
    g_df2_attn_tap_count.fetch_add(1, std::memory_order_release);
}

void musa_q4_layer_tail(Qwen4* self, Layer& L, int il, int n) {
    original_q4_layer_tail(self, L, il, n);
    if (!st || st->tap_attn_mix) return;
    DFlash2Drafter::tap_hc_mean(self->r_, dst, int64_t(N), N, self->hc_, n, self->st_);
}

void musa_dflash2_split_destroy(const Engine* e0) noexcept {
    musa_df2_attn_tap_unregister(e0);
    auto it = musa_dflash2_split_map().find(e0);
    if (it == musa_dflash2_split_map().end()) return;
    if (st->tap_attn_mix) g_df2_attn_tap_count.fetch_sub(1, std::memory_order_acq_rel);
}

void herd_musa_pre_engine_destroy(void* engine_ptr) noexcept {
    musa_dflash2_split_destroy(e);
    musa_df2_single_unregister(e);
}

std::unique_ptr<Engine> musa_engine_open(const Options& o) {
    auto eng = original_engine_open(o);
    if (eng) {
        if (!musa_dflash2_split_init(eng.get(), o)) {
            musa_dflash2_single_attn_tap_init(eng.get());
        }
    }
    return eng;
}
"""


def build_mutants() -> List[Tuple[str, Callable[[str], str], str]]:
    return [
        (
            "M01_R1_UNKNOWN_NO_ABORT",
            lambda s: s.replace("std::abort();", "return false;"),
            "R1_INVALID_NOT_FAIL_CLOSED",
        ),
        (
            "M02_R1_DEFAULT_HC_MEAN",
            lambda s: s.replace("if (!v || v[0] == '\\0') return true;", "if (!v || v[0] == '\\0') return false;"),
            "R1_DEFAULT_NOT_ATTN_MIX",
        ),
        (
            "M03_R2_DROP_PLUS1_SHIFT",
            lambda s: s.replace("tap_attn_mix ? (il + 1) : il", "il").replace("tap_attn_mix ? (taps[s] + 1) : taps[s]", "taps[s]"),
            "R2_MISSING_PLUS1_SHIFT",
        ),
        (
            "M04_R3_FORGET_CLEAR_DF2_TAP_SLOT",
            lambda s: s.replace("if (!tap_attn_mix) q4_1->df2_tap_slot_[size_t(tap_il)] = s;", "q4_1->df2_tap_slot_[size_t(tap_il)] = s;"),
            "R3_DF2_TAP_SLOT_NOT_GUARDED",
        ),
        (
            "M05_R3_LAYER_TAIL_FORGET_SKIP",
            lambda s: s.replace("if (!st || st->tap_attn_mix) return;", "if (!st) return;"),
            "R3_LAYER_TAIL_NO_ATTN_MIX_SKIP",
        ),
        (
            "M06_R4_RAW_GR_MISSING_HOOK",
            lambda s: s.replace(
                "void q4_gr_read_after_write_musa(Qwen4* e, const Qwen4::GrWeights& w, float* r_io,\n"
                "                                 const float* block_out, const float* prev_inj,\n"
                "                                 float* out_mixed, void* out_xq, float* out_inj, int n) {\n"
                "    Df2AttnTapCaptureGuard df2_tap_guard{e, w, out_mixed, n};",
                "void q4_gr_read_after_write_musa(Qwen4* e, const Qwen4::GrWeights& w, float* r_io,\n"
                "                                 const float* block_out, const float* prev_inj,\n"
                "                                 float* out_mixed, void* out_xq, float* out_inj, int n) {",
            ),
            "R4_GR_HOOK_MISSING_CAPTURE",
        ),
        (
            "M07_R4_IMMA_INACTIVE_BYPASS",
            lambda s: s.replace(
                "void q4_gr_read_musa(Qwen4* e, const Qwen4::GrWeights& w, const float* r_in,\n"
                "                     float* out_mixed, void* out_xq, float* out_inj, int n) {\n"
                "    Df2AttnTapCaptureGuard df2_tap_guard{e, w, out_mixed, n};\n"
                "    if (!imma_repack_active()) {\n"
                "        original_q4_gr_read(e, w, r_in, out_mixed, out_xq, out_inj, n);\n"
                "        return;\n"
                "    }",
                "void q4_gr_read_musa(Qwen4* e, const Qwen4::GrWeights& w, const float* r_in,\n"
                "                     float* out_mixed, void* out_xq, float* out_inj, int n) {\n"
                "    if (!imma_repack_active()) {\n"
                "        original_q4_gr_read(e, w, r_in, out_mixed, out_xq, out_inj, n);\n"
                "        return;\n"
                "    }\n"
                "    Df2AttnTapCaptureGuard df2_tap_guard{e, w, out_mixed, n};",
            ),
            "R4_IMMA_INACTIVE_BYPASSES_CAPTURE",
        ),
        (
            "M08_R5_DROP_IN_READ_RING",
            lambda s: s.replace("cudaMemcpy2DAsync", "noop_copy"),
            "R5_MISSING_PREFILL_RING_D2H",
        ),
        (
            "M09_R5_DROP_OUT_MIXED_EQ_XN",
            lambda s: s.replace(" || out_mixed != e->xn_", ""),
            "R5_MISSING_OUT_MIXED_EQ_XN_GUARD",
        ),
        (
            "M10_R5_WRONG_DPITCH",
            lambda s: s.replace("const size_t dpitch = size_t(nt) * size_t(N) * sizeof(float);", "const size_t dpitch = size_t(N) * sizeof(float);"),
            "R5_WRONG_RING_PITCH",
        ),
        (
            "M11_R6_FORGET_COUNT_DEC",
            lambda s: s.replace("g_df2_attn_tap_count.fetch_sub(1, std::memory_order_acq_rel);", ""),
            "R6_MISSING_ATTN_TAP_COUNT_DEC",
        ),
        (
            "M12_R6_MISSING_SINGLE_GPU",
            lambda s: s.replace("musa_dflash2_single_attn_tap_init(eng.get());", ""),
            "R6_MISSING_SINGLE_GPU_INIT",
        ),
        (
            "M13_R6_SINGLE_GPU_TEARDOWN_LEAK",
            lambda s: s.replace(
                "    musa_df2_attn_tap_unregister(e0);\n"
                "    auto it = musa_dflash2_split_map().find(e0);\n"
                "    if (it == musa_dflash2_split_map().end()) return;",
                "    auto it = musa_dflash2_split_map().find(e0);\n"
                "    if (it == musa_dflash2_split_map().end()) return;\n"
                "    musa_df2_attn_tap_unregister(e0);",
            ),
            "R6_SINGLE_GPU_TEARDOWN_LEAK",
        ),
    ]


class WaveX49Df2AttnMixTapTest(unittest.TestCase):
    def test_r0_good_fixture_passes_and_all_13_mutants_killed(self) -> None:
        good_errs = audit_seams_df2_attn_mix(GOOD_FIXTURE)
        self.assertEqual(good_errs, [], f"GOOD_FIXTURE failed: {good_errs}")

        for name, mutate, expected_rule in build_mutants():
            mutated = mutate(GOOD_FIXTURE)
            self.assertNotEqual(mutated, GOOD_FIXTURE, f"Mutant {name} was a no-op")
            m_errs = audit_seams_df2_attn_mix(mutated)
            rule_ids = [e.rule_id for e in m_errs]
            self.assertIn(
                expected_rule,
                rule_ids,
                f"Mutant {name} escaped! expected {expected_rule}, got {m_errs}",
            )

    def test_r1_host_cpp20_cct_oracle(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            src_p = Path(td) / "x49_oracle.cpp"
            bin_p = Path(td) / "x49_oracle"
            src_p.write_text(HOST_ORACLE_CPP, encoding="utf-8")
            cp = subprocess.run(
                ["g++", "-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror", str(src_p), "-o", str(bin_p)],
                capture_output=True,
                text=True,
            )
            self.assertEqual(cp.returncode, 0, f"Oracle compile failed:\n{cp.stderr}")
            rp = subprocess.run([str(bin_p)], capture_output=True, text=True)
            self.assertEqual(rp.returncode, 0, f"Oracle run failed:\n{rp.stdout}\n{rp.stderr}")
            self.assertIn("X49_ATTN_MIX_ORACLE_PASS", rp.stdout)

    def test_r2_live_seams_cpp_satisfies_attn_mix_contract(self) -> None:
        raw = SEAMS_CPP.read_text(encoding="utf-8")
        errs = audit_seams_df2_attn_mix(raw)
        self.assertEqual(
            errs,
            [],
            "Live seams.cpp violates Wave X49 DFlash-2 attn_mix tap contract:\n"
            + "\n".join(f"  - {e.rule_id}: {e.detail}" for e in errs),
        )


if __name__ == "__main__":
    unittest.main()
