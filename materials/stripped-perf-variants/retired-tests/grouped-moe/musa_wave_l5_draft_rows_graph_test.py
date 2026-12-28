#!/usr/bin/env python3
"""Wave L5 Slice 3B Adversarial TDD Contract & CCT Suite:
  A) Qwen4::draft_rows MUSA Graph Capture + 2-Slot h_r_ Ring Buffer
  B) musa_sym_pp_eval Trailing Redundant e0->st_ Sync Removal
  C) g_attn_xn_cache Cross-Projection Quant Cache & Anti-Stale Invalidation

Ordered requirement set (N = 10, hazard & lifecycle precedence):
  R1: Seam registration & env switch:
      - `_ZN6strata4poly5Qwen410draft_rowsEPKiii` registered with Pad::compiler inside
        `#if defined(__MUSA_BUILD__)`.
      - `HERD_MUSA_DRAFT_ROWS_GRAPH` defaults ON (`=0` cleanly falls back to original).
  R2: Fail-closed guards & exact `first`/`n` slice semantics in `draft_rows`:
      - Fall back safely on `!opt_.graphs`, `recording_`, `prompt_scratch_`, `basinkv_on()`,
        `kv_ring() > 0`, `opt_.dump`, `!block_layer_`, `first < 0`, `n < 0`, `n - first > cap`,
        `pos + n > room(m)` / `max_context`, any `image_at(...)`, missing buffers, or capture fail.
      - When `first >= n` (m == 0, e.g. `keep(1)` ahead hit): skip token/KV encode (0 OOB token reads)
        yet MUST still copy `hn_[n] -> hn_[0]` & reset `ahead_pos_ = -1`.
      - When `0 < first < n` (e.g. `keep(2)` hit: `first=1, n=2`): encode `m = n - first` rows from
        `tokens + first` & `hn_ + first * dh`, then copy `hn_ + n * dh -> hn_[0]` (NOT `hn_ + m * dh`!).
  R3: `draft_rows` Graph wkey completeness, namespace isolation & safe teardown:
      - Exclusive magic != {0x53594D00, 0x53594D10..17, 0x53594D20, 0x53594D30..37, 0x44524654}.
      - wkey encodes `(magic, bound_, first, n, head_key/room_bucket, lent_mode)` so neither
        cross-seq, `(first=0,n=1)` vs `(first=1,n=2)`, room growth, nor `prompt_lent_` can alias.
      - Reclaimed via `sym_pp_exec_graph` (Engine-owned LRU + `cudaStreamSynchronize` before
        `cudaGraphExecDestroy` / `drop_recordings`) with zero GraphExec leaks.
  R4: Race-free 2-slot `h_r_` & `at_` ping-pong staging + strict Graph boundary:
      - Fixed per-slot row stride (NEVER `hr_slot * m`, which stomps `h_r_[1]` on `m=2 -> m=1`!).
      - Both `h_r_` AND `at_` (`sym_pp_host_at` / `wait_h2d_done` / `mark_h2d_done`) use `hr_slot`
        (hardcoding `slot=0` for `at_` re-serializes the 2-slot ping-pong!).
      - Disjoint from (or synchronized with `e->ev_hr_` for ALL overlapping slots of) `draft_step`
        in 2-stream `--batch-mtp` (where `draft_step(host_slot=1)` writes `e->h_r_[1]` + records `ev_hr_`).
      - `input()`, `h_r_` H2D, and `at_` H2D stay strictly OUTSIDE Graph; Graph body MUST NOT call
        `draft_input_q4()`, `cudaEventSynchronize`, or `cudaStreamSynchronize`.
      - `ahead_pos_ = -1` updated unconditionally on every exit path.
  R5: `musa_sym_pp_eval` trailing redundant `e0->st_` sync removal:
      - Direct-DMA (non-EP2) tail after `e1->on_eval_done(...)` has NO unconditional
        `cudaStreamSynchronize(e0->st_)` (guarded `if (ep2_on)` sync is permitted).
      - Preserves `cudaStreamSynchronize(e1->st_)`, `ep2` branch sync (`e0->st_` + `sym_ep2_sync_peer(1/0)`),
        and `cudaSetDevice(prev_dev)` restoration on every exit path.
  R6: `g_attn_xn_cache` env switch, full key & scratch/smooth/imma_xq isolation:
      - `HERD_MUSA_ATTN_XN_CACHE` defaults ON (`=0` disables all cache reads & writes).
      - Cache key includes `(eng/device, stream, x_ptr, n_in, rows, valid/armed/epoch)` — NEVER just
        `(x_ptr, rows)`.
      - Rejects `imma_xq != nullptr` (never mixes external Q8_1 with FP32 `e->xn_`) and `smooth_off != 0`.
      - Stored outside regular `work_bytes` (isolated top scratch slot with capacity check).
  R7: `g_attn_xn_cache` anti-stale invalidation across same-pointer 40-layer reuse:
      - `e->xn_` keeps the EXACT SAME device address across all 40 layers (and between Attn & MoE).
      - MUST invalidate on: `q4_gr_read_musa`, `q4_gr_read_after_write_musa`, `moe_card`,
        Router writing top scratch slot, `sym_pp_exec_graph` capture enter/exit, prefill (`rows >= 32`),
        and any `lin_raw`/`lin_pair` output overlapping `e->xn_` (`y == e->xn_`, `ya/yb == e->xn_`).
  R8: BGEN cross-projection reuse & exact parity:
      - Across 30 GDN (`wqkv_gate -> beta_alpha`) + 10 QSA `attn_rows` (`idx_q/k -> wq -> wk/wv`),
        reduces `xn_` quantizations by exactly 50/step with bit-exact output vs uncached baseline.
  R9: Strict `#if defined(__MUSA_BUILD__)` compilation guard isolation (CUDA/HIP/Metal safe).
  R10: Meta-QA adversarial negative mutation self-checks (22 targeted DevOps shortcuts verified caught).
"""

from __future__ import annotations

import pathlib
import re
import sys
from dataclasses import dataclass

ROOT = pathlib.Path(__file__).resolve().parents[3]
SEAMS_CPP = ROOT / "features" / "grouped-moe" / "src" / "seams.cpp"

DRAFT_ROWS_SYMBOL = "_ZN6strata4poly5Qwen410draft_rowsEPKiii"
RESERVED_GRAPH_MAGICS = {
    0x53594D00,
    *range(0x53594D10, 0x53594D18),
    0x53594D20,
    *range(0x53594D30, 0x53594D38),
    0x44524654,
}


# ---------------------------------------------------------------------------
# Lexical & structural helpers (comment-aware, brace-balanced, non-fragile)
# ---------------------------------------------------------------------------

def strip_comments(code: str) -> str:
    code = re.sub(r"/\*.*?\*/", "", code, flags=re.S)
    code = re.sub(r"//[^\n]*", "", code)
    return code


def _find_matching_brace_pp_aware(src: str, open_idx: int) -> int:
    """Preprocessor-aware brace matching, ported from the m10s2 extractor.

    Real seams code contains bodies whose braces are opened/closed across
    `#if`/`#else` arms sharing one closing `}` after `#endif`, e.g.::

        #if defined(__MUSA_BUILD__)
            if (!kquant && !q8_fast) {
        #else
            if (!kquant && (...)) {
        #endif
                original_lin(...);
                return;
            }

    Each arm textually opens one `{` while both arms share the single `}`
    after `#endif`, so naive depth counting ends one brace short. Model: a
    stack of `[entry_depth, max_arm_depth]` frames; `#elif`/`#else` folds the
    finished arm's max depth and resets to entry depth (only one arm compiles),
    `#endif` takes the max over all arms. Returns the index of the `}` that
    zeroes the depth, or -1 if never balanced. Comment/string/char aware,
    mirroring the naive scanner below.
    """
    depth = 0
    stack: list[list[int]] = []
    in_line = in_block = in_str = in_chr = False
    i, n = open_idx, len(src)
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
            elif c == "\n":
                j = i + 1
                while j < n and src[j] in " \t":
                    j += 1
                if j < n and src[j] == "#":
                    eol = src.find("\n", j)
                    eol = n if eol < 0 else eol
                    toks = src[j + 1 : eol].strip().split()
                    kw = toks[0] if toks else ""
                    if kw in ("if", "ifdef", "ifndef"):
                        stack.append([depth, depth])
                    elif kw in ("elif", "else"):
                        if stack:
                            frame = stack[-1]
                            frame[1] = max(frame[1], depth)
                            depth = frame[0]
                    elif kw == "endif":
                        if stack:
                            frame = stack.pop()
                            depth = max(frame[1], depth)
                    i = j
                    continue
            elif c == "{":
                depth += 1
            elif c == "}":
                depth -= 1
                if depth == 0:
                    return i
        i += 1
    return -1


def extract_brace_block(src: str, anchor: str, start_from: int = 0) -> str:
    idx = src.find(anchor, start_from)
    assert idx != -1, f"Missing anchor: {anchor!r}"
    open_idx = src.find("{", idx)
    assert open_idx != -1, f"Missing opening brace after anchor: {anchor!r}"
    depth = 0
    in_line = in_block = in_str = in_chr = False
    i, n = open_idx, len(src)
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
                    return src[idx : i + 1]
        i += 1
    # Naive depth counting cannot close bodies whose braces are split across
    # `#if`/`#else` arms sharing one `}` after `#endif` (live seams.cpp
    # `lin_raw` kquant guard); replay with the PP-aware depth model above.
    close_idx = _find_matching_brace_pp_aware(src, open_idx)
    if close_idx >= 0:
        return src[idx : close_idx + 1]
    raise AssertionError(f"Unbalanced braces for anchor: {anchor!r}")


def extract_function_by_name(src: str, fn_name: str) -> str:
    m = re.search(
        rf"(?:^|\n)[ \t]*(?:template[ \t]*<[^>\n]*>[ \t]*\n)?[ \t]*"
        rf"(?:static[ \t]+)?(?:inline[ \t]+)?[A-Za-z_][\w:*&<>, \t]*?\b{re.escape(fn_name)}\s*\([^;{{}}]*\)\s*(?:noexcept\s*)?\{{",
        src,
        flags=re.S,
    )
    assert m is not None, f"Function definition not found: {fn_name}"
    return extract_brace_block(src, m.group(0).lstrip("\n"), max(0, m.start() - 1))


def strip_guarded_ep2_blocks(code: str, ep2_var: str | None) -> str:
    """Remove `if (ep2_on) { ... }` / `if (sym_ep2_is_ready()) { ... }` conditional blocks from tail."""
    pats = [r"if\s*\(\s*(?:gm::)?sym_ep2_is_ready\s*\(\s*\)\s*\)\s*\{"]
    if ep2_var:
        pats.append(rf"if\s*\(\s*{re.escape(ep2_var)}\s*\)\s*\{{")
    out = code
    for pat in pats:
        while True:
            m = re.search(pat, out)
            if not m:
                break
            blk = extract_brace_block(out, m.group(0), m.start())
            out = out[: m.start()] + "/* ep2_guarded */" + out[m.start() + len(blk) :]
    # Also remove single-statement `if (ep2_on) ...;`
    if ep2_var:
        out = re.sub(rf"if\s*\(\s*{re.escape(ep2_var)}\s*\)\s*[^;{{}}]+;", "/* ep2_guarded */", out)
    out = re.sub(r"if\s*\(\s*(?:gm::)?sym_ep2_is_ready\s*\(\s*\)\s*\)\s*[^;{}]+;", "/* ep2_guarded */", out)
    return out


# ---------------------------------------------------------------------------
# MUSA-model preprocessor evaluator (R9 guard predicate)
# ---------------------------------------------------------------------------
# Model: __MUSA_BUILD__ is defined (value 1); STRATA_USE_HIP is undefined.
# Every other identifier is undefined (0) unless an active-line object-like
# #define in the file binds it (e.g. line 6 of seams.cpp:
# `#define HERD_IMMA_REPACK_ENGINE 1` under the dual-platform guard
# `#if defined(__MUSA_BUILD__) || defined(STRATA_USE_HIP)`, which is true in
# this model). Conditions are evaluated with this model along the whole
# preprocessor stack, so `#else` arms flip correctly under nesting and a
# HIP-only guard (`defined(STRATA_USE_HIP)` alone) stays inactive.

_MUSA_MODEL_DEFINED = {"__MUSA_BUILD__"}
_NOMUSA_MODEL_DEFINED: set = set()  # __MUSA_BUILD__ and STRATA_USE_HIP both undefined


def _pp_tokens(expr: str) -> list:
    toks: list = []
    i = 0
    while i < len(expr):
        c = expr[i]
        if c.isspace():
            i += 1
        elif expr.startswith(("&&", "||", "==", "!=", ">=", "<="), i):
            toks.append(expr[i : i + 2])
            i += 2
        elif c in "!()<>":
            toks.append(c)
            i += 1
        elif c.isdigit():
            j = i
            while j < len(expr) and (expr[j].isalnum() or expr[j] == "_"):
                j += 1
            raw = expr[i:j].rstrip("lLuU")
            try:
                toks.append(int(raw, 0))
            except ValueError:
                toks.append(0)
            i = j
        elif c.isalpha() or c == "_":
            j = i
            while j < len(expr) and (expr[j].isalnum() or expr[j] == "_"):
                j += 1
            toks.append(expr[i:j])
            i = j
        else:  # unsupported character: degrade to 0, never crash the audit
            i += 1
    return toks


def _pp_value(name: str, defines: dict) -> int:
    """Object-macro value under the MUSA model; unknown identifiers are 0."""
    if name in defines:
        toks = _pp_tokens(defines[name])
        if len(toks) == 1 and isinstance(toks[0], int):
            return toks[0]
        return 1  # defined with a non-literal body still counts as defined
    return 0


def _pp_eval(expr: str, defines: dict, model_defined: set) -> int:
    """Evaluate a #if/#elif expression under the MUSA model (recursive descent)."""
    toks = _pp_tokens(expr)
    pos = [0]

    def peek():
        return toks[pos[0]] if pos[0] < len(toks) else None

    def take(tok=None):
        if tok is None or peek() == tok:
            pos[0] += 1
            return True
        return False

    def parse_or() -> int:
        v = parse_and()
        while peek() == "||":
            pos[0] += 1
            v = 1 if (v or parse_and()) else 0
        return v

    def parse_and() -> int:
        v = parse_eq()
        while peek() == "&&":
            pos[0] += 1
            v = 1 if (v and parse_eq()) else 0
        return v

    def parse_eq() -> int:
        v = parse_rel()
        while peek() in ("==", "!="):
            op = toks[pos[0]]
            pos[0] += 1
            r = parse_rel()
            v = 1 if ((v == r) if op == "==" else (v != r)) else 0
        return v

    def parse_rel() -> int:
        v = parse_unary()
        while peek() in (">=", "<=", ">", "<"):
            op = toks[pos[0]]
            pos[0] += 1
            r = parse_unary()
            v = 1 if {">=": v >= r, "<=": v <= r, ">": v > r, "<": v < r}[op] else 0
        return v

    def parse_unary() -> int:
        if peek() == "!":
            pos[0] += 1
            return 0 if parse_unary() else 1
        return parse_primary()

    def parse_primary() -> int:
        t = peek()
        if t == "(":
            pos[0] += 1
            v = parse_or()
            take(")")
            return v
        if isinstance(t, int):
            pos[0] += 1
            return t
        if isinstance(t, str):
            pos[0] += 1
            if t == "defined":
                name = ""
                if peek() == "(":
                    pos[0] += 1
                    name = peek() or ""
                    pos[0] += 1
                    take(")")
                else:
                    name = peek() or ""
                    pos[0] += 1
                return 1 if (name in model_defined or name in defines) else 0
            return _pp_value(t, defines)
        return 0

    return parse_or()


def _pp_cond_value(kind: str, arg: str, defines: dict, model_defined: set) -> int:
    if kind == "ifdef":
        return 1 if (arg in model_defined or arg in defines) else 0
    if kind == "ifndef":
        return 0 if (arg in model_defined or arg in defines) else 1
    return _pp_eval(arg, defines, model_defined)


def _pp_active_at(src: str, target_offset: int, model_defined: set) -> bool:
    """Active-code status of target_offset under one macro model."""
    # stack frames: [parent_active, any_arm_taken, current_arm_active]
    stack: list[list[bool]] = []
    defines: dict[str, str] = {}
    pos = 0

    def active_now() -> bool:
        return all(f[2] for f in stack)

    for line in src.splitlines(keepends=True):
        if pos <= target_offset < pos + len(line):
            return active_now()
        s = line.strip()
        if s.startswith("#"):
            m_if = re.match(r"#\s*(if|ifdef|ifndef)\b\s*(.*)$", s)
            m_elif = re.match(r"#\s*elif\b\s*(.*)$", s)
            m_else = re.match(r"#\s*else\b", s)
            m_endif = re.match(r"#\s*endif\b", s)
            m_define = re.match(r"#\s*define\s+([A-Za-z_]\w*)(?:\s+(.*?))?\s*(?://.*)?$", s)
            if m_if:
                parent = active_now()
                taken = bool(parent and _pp_cond_value(m_if.group(1), m_if.group(2), defines, model_defined))
                stack.append([parent, taken, taken])
            elif m_elif:
                if stack:
                    fr = stack[-1]
                    if fr[1] or not fr[0]:
                        fr[2] = False
                    else:
                        taken = bool(_pp_eval(m_elif.group(1), defines, model_defined))
                        fr[1] = taken
                        fr[2] = taken
            elif m_else:
                if stack:
                    fr = stack[-1]
                    fr[2] = bool(fr[0] and not fr[1])
                    fr[1] = True
            elif m_endif:
                if stack:
                    stack.pop()
            elif m_define and active_now():
                body = (m_define.group(2) or "1").strip()
                if not body.startswith("("):  # object-like macro only
                    defines[m_define.group(1)] = body
        pos += len(line)
    return False


def is_offset_under_musa_guard(src: str, target_offset: int) -> bool:
    """True iff target_offset is compiled by the MUSA build and only by it.

    Two-model check: the offset must be active code in the MUSA model
    (`__MUSA_BUILD__` defined, `STRATA_USE_HIP` undefined) and inactive in
    the no-platform model (both undefined). This accepts strict
    `#if defined(__MUSA_BUILD__)` guards, dual-platform
    `#if defined(__MUSA_BUILD__) || defined(STRATA_USE_HIP)` guards, and
    macro-defined guards (`HERD_IMMA_REPACK_ENGINE`), while rejecting
    unguarded (`#if 1`) code, `#else` arms, and HIP-only guards.
    """
    return _pp_active_at(src, target_offset, _MUSA_MODEL_DEFINED) and not _pp_active_at(
        src, target_offset, _NOMUSA_MODEL_DEFINED
    )


def extract_graph_lambda_body(fn_body: str) -> str:
    idx = fn_body.find("sym_pp_exec_graph")
    assert idx != -1, "Expected sym_pp_exec_graph(...) call inside draft_rows graph path"
    lam = fn_body.find("[&]", idx)
    if lam == -1:
        lam = fn_body.find("[", idx)
    assert lam != -1, "Expected lambda passed to sym_pp_exec_graph(...)"
    return extract_brace_block(fn_body, fn_body[lam : lam + 3], lam)


def extract_env_helper_or_inline_default(src: str, env_name: str) -> str:
    idx = src.find(env_name)
    assert idx != -1, f"Missing environment variable switch {env_name!r}"
    brace_depth = 0
    i = idx
    while i >= 0:
        if src[i] == "}":
            brace_depth += 1
        elif src[i] == "{":
            if brace_depth == 0:
                ls = src.rfind("\n", 0, i)
                return extract_brace_block(src, src[ls + 1 : i + 1], max(0, ls + 1))
            brace_depth -= 1
        i -= 1
    raise AssertionError(f"Could not extract enclosing block for {env_name!r}")


# ===========================================================================
# SUITE 1 (CCT-A): Qwen4::draft_rows Admission, Slice Semantics & wkey Oracle
# ===========================================================================

@dataclass
class DraftRowsCase:
    name: str
    env_on: bool = True
    opt_graphs: bool = True
    recording: bool = False
    prompt_scratch: bool = False
    block_layer: bool = True
    basinkv: bool = False
    kv_ring: int = 0
    dump: bool = False
    can_record: bool = True
    capture_ok: bool = True
    first: int = 1
    n: int = 2
    pos: int = 100
    room_m: int = 256
    max_context: int = 4096
    image_positions: tuple[int, ...] = ()
    max_graph_m: int = 4
    want_path: str = "graph"
    want_encode_m: int = 1
    want_hn_read: int | None = 1
    want_hn_copy: int = 2
    want_ahead_after: int = -1


def run_draft_rows_oracle(c: DraftRowsCase, *, buggy_copy_uses_m: bool = False, buggy_skip_zero_m: bool = False):
    m = c.n - c.first
    out_of_range = (c.first < 0 or c.n < 0 or c.first > c.n)
    has_image = any((c.pos + t) in c.image_positions for t in range(max(0, c.first), max(0, c.n)))
    kv_oob = (m > 0) and (c.pos + c.n > c.room_m or c.pos + c.n > c.max_context)

    can_graph = (
        c.env_on
        and c.opt_graphs
        and not c.recording
        and not c.prompt_scratch
        and not c.basinkv
        and c.kv_ring == 0
        and not c.dump
        and c.can_record
        and not out_of_range
        and m <= c.max_graph_m
        and not has_image
        and not kv_oob
        and (c.block_layer or m == 0)
    )
    path = "graph" if (can_graph and c.capture_ok) else "fallback"

    if out_of_range:
        return (path, 0, None, c.n, -1)
    if m == 0 and buggy_skip_zero_m:
        return (path, 0, None, -999, 100)

    encode_m = m if (c.block_layer and m > 0) else 0
    hn_read = c.first if encode_m > 0 else None
    hn_copy = encode_m if buggy_copy_uses_m else c.n
    return (path, encode_m, hn_read, hn_copy, -1)


def test_cct_r1_r2_r3_draft_rows_matrix_and_wkey_ablation() -> None:
    cases = [
        DraftRowsCase("keep2_hit_first1_n2", first=1, n=2, want_path="graph", want_encode_m=1, want_hn_read=1, want_hn_copy=2),
        DraftRowsCase("keep1_hit_first1_n1_m0", first=1, n=1, want_path="graph", want_encode_m=0, want_hn_read=None, want_hn_copy=1),
        DraftRowsCase("keep2_miss_first0_n2", first=0, n=2, want_path="graph", want_encode_m=2, want_hn_read=0, want_hn_copy=2),
        DraftRowsCase("eval_miss_first0_n1", first=0, n=1, want_path="graph", want_encode_m=1, want_hn_read=0, want_hn_copy=1),
        DraftRowsCase("reentrant_recording_forbidden", recording=True, want_path="fallback", want_encode_m=1, want_hn_read=1, want_hn_copy=2),
        DraftRowsCase("cross_room_oob_pos255_n2", first=1, n=2, pos=255, room_m=256, want_path="fallback", want_encode_m=1, want_hn_read=1, want_hn_copy=2),
        DraftRowsCase("exact_room_edge_pos254_n2", first=1, n=2, pos=254, room_m=256, want_path="graph", want_encode_m=1, want_hn_read=1, want_hn_copy=2),
        DraftRowsCase("image_at_second_token", first=0, n=2, pos=50, image_positions=(51,), want_path="fallback", want_encode_m=2, want_hn_read=0, want_hn_copy=2),
        DraftRowsCase("image_only_at_skipped_first0_safe", first=1, n=2, pos=50, image_positions=(50,), want_path="graph", want_encode_m=1, want_hn_read=1, want_hn_copy=2),
        DraftRowsCase("env_disabled_0", env_on=False, want_path="fallback", want_encode_m=1, want_hn_read=1, want_hn_copy=2),
        DraftRowsCase("opt_graphs_false", opt_graphs=False, want_path="fallback", want_encode_m=1, want_hn_read=1, want_hn_copy=2),
        DraftRowsCase("basinkv_on_fallback", basinkv=True, want_path="fallback", want_encode_m=1, want_hn_read=1, want_hn_copy=2),
        DraftRowsCase("kv_ring_on_fallback", kv_ring=1024, want_path="fallback", want_encode_m=1, want_hn_read=1, want_hn_copy=2),
        DraftRowsCase("dump_mode_fallback", dump=True, want_path="fallback", want_encode_m=1, want_hn_read=1, want_hn_copy=2),
        DraftRowsCase("prompt_scratch_fallback", prompt_scratch=True, want_path="fallback", want_encode_m=1, want_hn_read=1, want_hn_copy=2),
        DraftRowsCase("capture_failure_fallback", capture_ok=False, want_path="fallback", want_encode_m=1, want_hn_read=1, want_hn_copy=2),
        DraftRowsCase("m_exceeds_graph_cap", first=0, n=6, max_graph_m=4, want_path="fallback", want_encode_m=6, want_hn_read=0, want_hn_copy=6),
        DraftRowsCase("negative_first_guard", first=-1, n=1, want_path="fallback", want_encode_m=0, want_hn_read=None, want_hn_copy=1),
        DraftRowsCase("no_block_layer_m0_copy_only", block_layer=False, first=1, n=1, want_path="graph", want_encode_m=0, want_hn_read=None, want_hn_copy=1),
        DraftRowsCase("no_block_layer_m1_fallback", block_layer=False, first=0, n=1, want_path="fallback", want_encode_m=0, want_hn_read=None, want_hn_copy=1),
    ]
    for c in cases:
        got = run_draft_rows_oracle(c)
        want = (c.want_path, c.want_encode_m, c.want_hn_read, c.want_hn_copy, c.want_ahead_after)
        assert got == want, f"CCT-A mismatch on {c.name}: got={got}, want={want}"

    # Counterexamples A1/A2/A3
    assert run_draft_rows_oracle(cases[0], buggy_copy_uses_m=True)[3] != cases[0].want_hn_copy
    bad_m0 = run_draft_rows_oracle(cases[1], buggy_skip_zero_m=True)
    assert bad_m0[3] != cases[1].want_hn_copy and bad_m0[4] != -1

    base_state = (0x44525752, 1, 1, 2, 1024, 0)
    distinct_pairs = [
        ("magic",     (0x44524654, 1, 1, 2, 1024, 0)),
        ("bound",     (0x44525752, 2, 1, 2, 1024, 0)),
        ("first",     (0x44525752, 1, 0, 2, 1024, 0)),
        ("n",         (0x44525752, 1, 1, 1, 1024, 0)),
        ("head_key",  (0x44525752, 1, 1, 2, 2048, 0)),
        ("lent_mode", (0x44525752, 1, 1, 2, 1024, 1)),
    ]
    same_m_a = (0x44525752, 1, 0, 1, 1024, 0)
    same_m_b = (0x44525752, 1, 1, 2, 1024, 0)
    assert same_m_a != same_m_b
    lazy_m_key = lambda k: (k[0], k[1], k[3] - k[2], k[4], k[5])
    assert lazy_m_key(same_m_a) == lazy_m_key(same_m_b)

    for dim_idx, (dim_name, alt_state) in enumerate(distinct_pairs):
        assert base_state != alt_state
        assert (base_state[:dim_idx] + base_state[dim_idx + 1 :]) == (alt_state[:dim_idx] + alt_state[dim_idx + 1 :]), dim_name


# ===========================================================================
# SUITE 2 (CCT-B): Physical Row-Level 2-Slot h_r_ & at_ Ring Timeline Oracle
# ===========================================================================

def simulate_hr_at_ring_timeline(
    ops: list[tuple[str, int, int]],  # (caller: 'draft_rows'|'draft_step_s1', m_rows, dma_ticks)
    *,
    n_slots: int = 2,
    sync_mode: str = "per_slot_ev",   # "none" | "global_ev" | "per_slot_ev"
    dynamic_m_stride: bool = False,   # BUG #2: hr_slot * m instead of fixed hr_slot * kMaxM!
    hardcoded_at_slot0: bool = False, # BUG #3: sym_pp_host_at hardcoded slot=0!
    ev_hr_only_slot0: bool = False,   # BUG #4: sync e->ev_hr_ ONLY when hr_slot == 0 while sharing h_r_[1]!
    fixed_stride: int = 4,
    draft_rows_base_row: int = 0,     # non-zero (e.g. >= 2) or independent buffer isolates from draft_step h_r_[0..1]
) -> dict[str, int]:
    """Physical per-row Host/GPU async DMA timeline simulator exposing subtle multi-slot stomps & stalls."""
    gpu_time = 0
    host_time = 0
    row_busy_until: dict[int, int] = {}
    slot_ev_until = [0] * n_slots
    at_slot_until = [0] * max(2, n_slots)
    ev_hr_until = 0
    global_busy_until = 0
    cursor = 0

    stomp_hazards = 0
    cross_slot_stalls = 0
    at_slot0_stalls = 0

    for caller, m, dma_ticks in ops:
        if m <= 0:
            continue
        if caller == "draft_step_s1":
            # Models sym_pp_draft_step_fused_argmax(host_slot=1) in 2-stream --batch-mtp:
            # writes physical h_r_[1] and records e->ev_hr_!
            phys_rows = [1]
            for r in phys_rows:
                if host_time < row_busy_until.get(r, 0):
                    stomp_hazards += 1
            host_time += 1
            dma_end = max(gpu_time, host_time) + dma_ticks
            gpu_time = dma_end
            for r in phys_rows:
                row_busy_until[r] = dma_end
            ev_hr_until = dma_end
            global_busy_until = dma_end
            continue

        slot = cursor % n_slots
        cursor += 1
        prev_slot = (slot - 1) % n_slots

        # 1) h_r_ synchronization
        if sync_mode == "global_ev":
            if host_time < global_busy_until:
                if n_slots >= 2 and host_time >= slot_ev_until[slot] and host_time < slot_ev_until[prev_slot]:
                    cross_slot_stalls += 1
                host_time = global_busy_until
        elif sync_mode == "per_slot_ev":
            if host_time < slot_ev_until[slot]:
                host_time = slot_ev_until[slot]
            # Shared h_r_ coordination with e->ev_hr_
            if draft_rows_base_row == 0:
                if (not ev_hr_only_slot0) or (slot == 0):
                    if host_time < ev_hr_until:
                        host_time = ev_hr_until

        # 2) Compute physical h_r_ rows written by Host
        stride = m if dynamic_m_stride else fixed_stride
        row0 = draft_rows_base_row + slot * stride
        phys_rows = list(range(row0, row0 + m))
        for r in phys_rows:
            if host_time < row_busy_until.get(r, 0):
                stomp_hazards += 1

        # 3) at_ synchronization (BUG #3 check)
        at_slot = 0 if hardcoded_at_slot0 else slot
        if host_time < at_slot_until[at_slot]:
            if hardcoded_at_slot0 and n_slots >= 2 and host_time >= at_slot_until[slot]:
                at_slot0_stalls += 1
            host_time = at_slot_until[at_slot]

        host_time += 1
        dma_end = max(gpu_time, host_time) + dma_ticks
        gpu_time = dma_end
        for r in phys_rows:
            row_busy_until[r] = dma_end
        slot_ev_until[slot] = dma_end
        at_slot_until[at_slot] = dma_end
        global_busy_until = dma_end

    return {
        "stomp_hazards": stomp_hazards,
        "cross_slot_stalls": cross_slot_stalls,
        "at_slot0_stalls": at_slot0_stalls,
    }


def test_cct_r4_2slot_hr_ring_and_teardown() -> None:
    # A) Classic back-to-back m=1 sequence: 2-slot isolated ping-pong -> 0 stomps, 0 stalls!
    pair_m1 = [("draft_rows", 1, 10), ("draft_rows", 1, 10)]
    assert simulate_hr_at_ring_timeline(pair_m1, draft_rows_base_row=4) == {
        "stomp_hazards": 0, "cross_slot_stalls": 0, "at_slot0_stalls": 0,
    }

    # B) Lazy 1-slot + deleted sync -> stomp!
    assert simulate_hr_at_ring_timeline(pair_m1, n_slots=1, sync_mode="none")["stomp_hazards"] >= 1

    # C) Half-baked 2-slot + global ev -> cross-slot stall!
    assert simulate_hr_at_ring_timeline(pair_m1, n_slots=2, sync_mode="global_ev")["cross_slot_stalls"] >= 1

    # D) REAL BUG #2 Counterexample: m=2 (slot 0 -> rows 0..1) then m=1 (slot 1 -> row 1*1=1) STOMPS row 1!
    var_m_seq = [("draft_rows", 2, 10), ("draft_rows", 1, 10)]
    r_bug2 = simulate_hr_at_ring_timeline(var_m_seq, dynamic_m_stride=True, draft_rows_base_row=4)
    assert r_bug2["stomp_hazards"] == 1, f"Bug #2 counterexample MUST catch dynamic m stride stomp: {r_bug2}"
    r_fix2 = simulate_hr_at_ring_timeline(var_m_seq, dynamic_m_stride=False, fixed_stride=4, draft_rows_base_row=4)
    assert r_fix2["stomp_hazards"] == 0, f"Fixed stride MUST have 0 stomps on m=2 -> m=1: {r_fix2}"

    # E) REAL BUG #3 Counterexample: hardcoded sym_pp_host_at(..., slot=0) re-serializes 2-slot ping-pong!
    r_bug3 = simulate_hr_at_ring_timeline(pair_m1, hardcoded_at_slot0=True, draft_rows_base_row=4)
    assert r_bug3["at_slot0_stalls"] == 1, f"Bug #3 counterexample MUST catch hardcoded at slot=0 stall: {r_bug3}"

    # F) REAL BUG #4 Counterexample: 2-stream --batch-mtp draft_step(host_slot=1) writes h_r_[1] + ev_hr_,
    #    followed by draft_rows(hr_slot=1, m=1) skipping ev_hr_ sync when sharing base_row=0 -> STOMP!
    mtp2_seq = [
        ("draft_rows", 1, 1),       # advances cursor: slot 0 -> next is slot 1
        ("draft_step_s1", 1, 20),   # writes h_r_[1], records e->ev_hr_
        ("draft_rows", 1, 10),      # uses hr_slot=1!
    ]
    r_bug4 = simulate_hr_at_ring_timeline(mtp2_seq, dynamic_m_stride=True, ev_hr_only_slot0=True, draft_rows_base_row=0)
    assert r_bug4["stomp_hazards"] >= 1, f"Bug #4 counterexample MUST catch h_r_[1] cross-op stomp: {r_bug4}"
    r_fix4_iso = simulate_hr_at_ring_timeline(mtp2_seq, dynamic_m_stride=False, fixed_stride=4, draft_rows_base_row=4)
    assert r_fix4_iso["stomp_hazards"] == 0, f"Isolated base_row >= 2 (or dedicated staging) MUST have 0 stomps: {r_fix4_iso}"

    # G) Teardown race oracle
    def check_teardown(inflight: bool, synced_before_destroy: bool) -> str:
        return "INFLIGHT_GRAPH_DESTROY_HAZARD" if (inflight and not synced_before_destroy) else "OK"

    assert check_teardown(True, False) == "INFLIGHT_GRAPH_DESTROY_HAZARD"
    assert check_teardown(True, True) == "OK"


# ===========================================================================
# SUITE 3 (CCT-C): musa_sym_pp_eval Cross-GPU Happens-Before Dependency Oracle
# ===========================================================================

@dataclass(frozen=True)
class EvalSyncCase:
    name: str
    ep2_ready: bool
    stage0_ok: bool
    stage1_ok: bool
    has_draft: bool
    had_ahead: bool
    keep_uncond_trailing_e0_sync: bool = False
    drop_e1_sync: bool = False
    drop_ep2_e0_sync: bool = False
    drop_prev_dev_restore: bool = False
    want_status: str = "OK"
    want_e0_syncs: int = 0


def eval_happens_before_oracle(c: EvalSyncCase) -> tuple[str, int]:
    edges: set[tuple[str, str]] = set()
    e0_syncs = 0
    cur_dev = 0

    if not c.stage0_ok:
        return ("OK_FALLBACK_S0", 0)

    edges |= {("e0_h2d", "e0_compute"), ("e0_compute", "dma_read_r0"), ("dma_read_r0", "d2d_flag_write")}

    if c.ep2_ready:
        if c.drop_ep2_e0_sync:
            return ("EP2_PEER1_DEADLOCK_HAZARD", e0_syncs)
        e0_syncs += 1

    if not c.stage1_ok:
        cur_dev = 0 if not c.drop_prev_dev_restore else 1
        return ("OK_FALLBACK_S1" if cur_dev == 0 else "DEV_CTX_LEAK", e0_syncs)

    cur_dev = 1
    edges |= {("d2d_flag_write", "e1_wait_flag"), ("e1_wait_flag", "e1_compute")}

    if c.drop_e1_sync:
        return ("E1_AND_E0_RACE_HAZARD", e0_syncs)
    edges |= {("e1_compute", "host_sync_e1"), ("host_sync_e1", "next_e0_write")}

    if c.keep_uncond_trailing_e0_sync and not c.ep2_ready:
        e0_syncs += 1
        return ("REDUNDANT_TRAILING_E0_SYNC", e0_syncs)

    if not c.drop_prev_dev_restore:
        cur_dev = 0
    if cur_dev != 0:
        return ("DEV_CTX_LEAK", e0_syncs)

    adj: dict[str, set[str]] = {}
    for u, v in edges:
        adj.setdefault(u, set()).add(v)
    seen, stack = set(), ["dma_read_r0"]
    while stack:
        u = stack.pop()
        if u not in seen:
            seen.add(u)
            stack.extend(adj.get(u, ()))
    assert "next_e0_write" in seen
    return ("OK", e0_syncs)


def test_cct_r5_eval_trailing_e0_sync_removal() -> None:
    table = [
        EvalSyncCase("direct_dma_no_draft", False, True, True, False, False, want_status="OK", want_e0_syncs=0),
        EvalSyncCase("direct_dma_draft_hit", False, True, True, True, True, want_status="OK", want_e0_syncs=0),
        EvalSyncCase("direct_dma_draft_miss", False, True, True, True, False, want_status="OK", want_e0_syncs=0),
        EvalSyncCase("ep2_keeps_mid_e0_sync", True, True, True, False, False, want_status="OK", want_e0_syncs=1),
        EvalSyncCase("stage0_fail_fallback", False, False, True, False, False, want_status="OK_FALLBACK_S0", want_e0_syncs=0),
        EvalSyncCase("stage1_fail_fallback", False, True, False, False, False, want_status="OK_FALLBACK_S1", want_e0_syncs=0),
        EvalSyncCase("neg_redundant_trailing_sync", False, True, True, False, False, keep_uncond_trailing_e0_sync=True, want_status="REDUNDANT_TRAILING_E0_SYNC", want_e0_syncs=1),
        EvalSyncCase("neg_drop_e1_sync", False, True, True, False, False, drop_e1_sync=True, want_status="E1_AND_E0_RACE_HAZARD", want_e0_syncs=0),
        EvalSyncCase("neg_drop_ep2_e0_sync", True, True, True, False, False, drop_ep2_e0_sync=True, want_status="EP2_PEER1_DEADLOCK_HAZARD", want_e0_syncs=0),
        EvalSyncCase("neg_drop_prev_dev_restore", False, True, True, False, False, drop_prev_dev_restore=True, want_status="DEV_CTX_LEAK", want_e0_syncs=0),
    ]
    for c in table:
        assert eval_happens_before_oracle(c) == (c.want_status, c.want_e0_syncs), c.name


# ===========================================================================
# SUITE 4 (CCT-D): g_attn_xn_cache 40-Layer Same-Pointer Anti-Stale Oracle
# ===========================================================================

@dataclass
class AttnXnCacheEntry:
    armed: bool = False
    valid: bool = False
    eng: int = 0
    stream: int = 0
    xn: int = 0
    n_in: int = 0
    rows: int = 0
    quant_token: int = -1


class AttnXnCacheSim:
    """Reference + fault-injectable simulator for g_attn_xn_cache across 40 Qwen4 layers."""

    def __init__(
        self,
        *,
        env_on: bool = True,
        slot_bytes: int = 128 * 1024,
        bug_key_only_x_rows: bool = False,
        bug_skip_gr_read_inval: bool = False,
        bug_skip_moe_inval: bool = False,
        bug_skip_graph_inval: bool = False,
        bug_ignore_smooth: bool = False,
        bug_allow_ext_imma_xq: bool = False,
    ):
        self.env_on = env_on
        self.slot_bytes = slot_bytes
        self.bug_key_only_x_rows = bug_key_only_x_rows
        self.bug_skip_gr_read_inval = bug_skip_gr_read_inval
        self.bug_skip_moe_inval = bug_skip_moe_inval
        self.bug_skip_graph_inval = bug_skip_graph_inval
        self.bug_ignore_smooth = bug_ignore_smooth
        self.bug_allow_ext_imma_xq = bug_allow_ext_imma_xq

        self.cache = AttnXnCacheEntry()
        self.mem: dict[int, int] = {}
        self.quant_calls = 0
        self.cache_hits = 0
        self.stale_errors = 0

    def invalidate(self) -> None:
        self.cache = AttnXnCacheEntry()

    def write_xn_via_gr_read(self, eng: int, stream: int, xn_ptr: int, n_in: int, rows: int, content_token: int) -> None:
        self.mem[xn_ptr] = content_token
        if not self.bug_skip_gr_read_inval:
            self.cache = AttnXnCacheEntry(armed=True, valid=False, eng=eng, stream=stream, xn=xn_ptr, n_in=n_in, rows=rows)

    def run_moe_router_writes_top_slot(self) -> None:
        if not self.bug_skip_moe_inval:
            self.invalidate()
        else:
            self.cache.quant_token = -777777

    def graph_boundary(self) -> None:
        if not self.bug_skip_graph_inval:
            self.invalidate()

    def project(
        self,
        *,
        eng: int,
        stream: int,
        x_ptr: int,
        y_ptr: int,
        xn_ptr_of_eng: int,
        n_in: int,
        rows: int,
        imma_xq: bool = False,
        smooth_off: int = 0,
    ) -> str:
        expected_token = (-999000 + self.mem.get(x_ptr, -1)) if imma_xq else self.mem.get(x_ptr, -1)

        def finish(tag: str, used_token: int) -> str:
            if used_token != expected_token:
                self.stale_errors += 1
            if y_ptr == xn_ptr_of_eng:
                self.invalidate()
            if y_ptr in self.mem:
                self.mem[y_ptr] = self.mem[y_ptr] + 100000
            return tag

        if rows >= 32:
            self.invalidate()
            self.quant_calls += 1
            return finish("BYPASS", expected_token)

        if not self.env_on or x_ptr != xn_ptr_of_eng:
            self.quant_calls += 1
            return finish("BYPASS", expected_token)
        if imma_xq and not self.bug_allow_ext_imma_xq:
            self.quant_calls += 1
            return finish("BYPASS", expected_token)
        if smooth_off != 0 and not self.bug_ignore_smooth:
            self.quant_calls += 1
            return finish("BYPASS", expected_token)

        need_bytes = rows * n_in + rows * 16
        if need_bytes > self.slot_bytes:
            self.quant_calls += 1
            return finish("BYPASS", expected_token)

        c = self.cache
        if self.bug_key_only_x_rows:
            armed_match = c.armed and c.xn == x_ptr and c.rows == rows
        else:
            armed_match = (
                c.armed and c.eng == eng and c.stream == stream
                and c.xn == x_ptr and c.n_in == n_in and c.rows == rows
            )
        if not armed_match:
            self.quant_calls += 1
            return finish("BYPASS", expected_token)

        if c.valid:
            self.cache_hits += 1
            used = -555555 if (smooth_off != 0 and self.bug_ignore_smooth) else c.quant_token
            return finish("HIT", used)

        self.quant_calls += 1
        c.valid = True
        c.quant_token = expected_token
        return finish("POP", expected_token)


def test_cct_r6_r7_r8_attn_xn_cache_40layer_and_antistale() -> None:
    XN_ADDR = 0x7F001000
    ENG0, ST0 = 100, 1
    ENG1, ST1 = 200, 2

    # 1) Full 40-layer Qwen4 BGEN (n=4): 30 GDN + 10 QSA attn_rows
    sim = AttnXnCacheSim(env_on=True)
    sim_off = AttnXnCacheSim(env_on=False)
    for il in range(40):
        is_qsa = (il % 4 == 3)
        tok_attn = 1000 + il * 2
        for s in (sim, sim_off):
            s.write_xn_via_gr_read(ENG0, ST0, XN_ADDR, 2048, 4, tok_attn)
            if is_qsa:
                r1 = s.project(eng=ENG0, stream=ST0, x_ptr=XN_ADDR, y_ptr=0x8001, xn_ptr_of_eng=XN_ADDR, n_in=2048, rows=4)
                r2 = s.project(eng=ENG0, stream=ST0, x_ptr=XN_ADDR, y_ptr=0x8002, xn_ptr_of_eng=XN_ADDR, n_in=2048, rows=4)
                r3 = s.project(eng=ENG0, stream=ST0, x_ptr=XN_ADDR, y_ptr=0x8003, xn_ptr_of_eng=XN_ADDR, n_in=2048, rows=4)
                if s is sim:
                    assert (r1, r2, r3) == ("POP", "HIT", "HIT")
            else:
                r1 = s.project(eng=ENG0, stream=ST0, x_ptr=XN_ADDR, y_ptr=0x8011, xn_ptr_of_eng=XN_ADDR, n_in=2048, rows=4)
                r2 = s.project(eng=ENG0, stream=ST0, x_ptr=XN_ADDR, y_ptr=0x8012, xn_ptr_of_eng=XN_ADDR, n_in=2048, rows=4)
                if s is sim:
                    assert (r1, r2) == ("POP", "HIT")
            s.mem[0x9000] = 9000 + il
            assert s.project(eng=ENG0, stream=ST0, x_ptr=0x9000, y_ptr=0x9004, xn_ptr_of_eng=XN_ADDR, n_in=4096, rows=4) == "BYPASS"
            s.write_xn_via_gr_read(ENG0, ST0, XN_ADDR, 2048, 4, tok_attn + 1)
            s.run_moe_router_writes_top_slot()

    assert (sim_off.quant_calls - sim.quant_calls) == 50
    assert sim.cache_hits == 50 and sim.stale_errors == 0 and sim_off.cache_hits == 0

    # 2) Compact table-driven 13-case anti-stale & edge-case matrix
    edge_cases = [
        ("same_layer_second_proj_hits",     lambda s: None,
         dict(eng=ENG0, stream=ST0, x_ptr=XN_ADDR, y_ptr=0x8101, xn_ptr_of_eng=XN_ADDR, n_in=2048, rows=4), "HIT"),
        ("gr_read_same_ptr_rearms",         lambda s: s.write_xn_via_gr_read(ENG0, ST0, XN_ADDR, 2048, 4, 43),
         dict(eng=ENG0, stream=ST0, x_ptr=XN_ADDR, y_ptr=0x8101, xn_ptr_of_eng=XN_ADDR, n_in=2048, rows=4), "POP"),
        ("moe_top_slot_invalidates",        lambda s: s.run_moe_router_writes_top_slot(),
         dict(eng=ENG0, stream=ST0, x_ptr=XN_ADDR, y_ptr=0x8101, xn_ptr_of_eng=XN_ADDR, n_in=2048, rows=4), "BYPASS"),
        ("graph_boundary_invalidates",      lambda s: s.graph_boundary(),
         dict(eng=ENG0, stream=ST0, x_ptr=XN_ADDR, y_ptr=0x8101, xn_ptr_of_eng=XN_ADDR, n_in=2048, rows=4), "BYPASS"),
        ("n_in_change_2048_to_4096_misses", lambda s: None,
         dict(eng=ENG0, stream=ST0, x_ptr=XN_ADDR, y_ptr=0x8101, xn_ptr_of_eng=XN_ADDR, n_in=4096, rows=4), "BYPASS"),
        ("rows_change_4_to_2_misses",       lambda s: None,
         dict(eng=ENG0, stream=ST0, x_ptr=XN_ADDR, y_ptr=0x8101, xn_ptr_of_eng=XN_ADDR, n_in=2048, rows=2), "BYPASS"),
        ("eng_change_gpu0_to_gpu1_misses",  lambda s: None,
         dict(eng=ENG1, stream=ST0, x_ptr=XN_ADDR, y_ptr=0x8101, xn_ptr_of_eng=XN_ADDR, n_in=2048, rows=4), "BYPASS"),
        ("stream_change_misses",            lambda s: None,
         dict(eng=ENG0, stream=ST1, x_ptr=XN_ADDR, y_ptr=0x8101, xn_ptr_of_eng=XN_ADDR, n_in=2048, rows=4), "BYPASS"),
        ("smooth_off_nonzero_bypasses",     lambda s: None,
         dict(eng=ENG0, stream=ST0, x_ptr=XN_ADDR, y_ptr=0x8101, xn_ptr_of_eng=XN_ADDR, n_in=2048, rows=4, smooth_off=64), "BYPASS"),
        ("external_imma_xq_bypasses",       lambda s: None,
         dict(eng=ENG0, stream=ST0, x_ptr=XN_ADDR, y_ptr=0x8101, xn_ptr_of_eng=XN_ADDR, n_in=2048, rows=4, imma_xq=True), "BYPASS"),
        ("non_xn_ptr_bypasses",             lambda s: s.mem.__setitem__(0x7F009999, 99),
         dict(eng=ENG0, stream=ST0, x_ptr=0x7F009999, y_ptr=0x8101, xn_ptr_of_eng=XN_ADDR, n_in=2048, rows=4), "BYPASS"),
        ("prefill_rows32_bypasses_and_inval", lambda s: None,
         dict(eng=ENG0, stream=ST0, x_ptr=XN_ADDR, y_ptr=0x8101, xn_ptr_of_eng=XN_ADDR, n_in=2048, rows=32), "BYPASS"),
        ("oversize_exceeds_slot_bypasses",  lambda s: None,
         dict(eng=ENG0, stream=ST0, x_ptr=XN_ADDR, y_ptr=0x8101, xn_ptr_of_eng=XN_ADDR, n_in=8192, rows=20), "BYPASS"),
    ]
    for name, setup_fn, kwargs, want_tag in edge_cases:
        s = AttnXnCacheSim(env_on=True)
        s.write_xn_via_gr_read(ENG0, ST0, XN_ADDR, 2048, 4, 42)
        assert s.project(eng=ENG0, stream=ST0, x_ptr=XN_ADDR, y_ptr=0x8100, xn_ptr_of_eng=XN_ADDR, n_in=2048, rows=4) == "POP"
        setup_fn(s)
        got = s.project(**kwargs)
        assert got == want_tag and s.stale_errors == 0, f"Edge {name}: got={got}, stale={s.stale_errors}, want={want_tag}"

    # In-place y == XN_ADDR overwrite MUST invalidate cache!
    s_ip = AttnXnCacheSim(env_on=True)
    s_ip.write_xn_via_gr_read(ENG0, ST0, XN_ADDR, 2048, 4, 77)
    assert s_ip.project(eng=ENG0, stream=ST0, x_ptr=XN_ADDR, y_ptr=XN_ADDR, xn_ptr_of_eng=XN_ADDR, n_in=2048, rows=4) == "POP"
    assert s_ip.project(eng=ENG0, stream=ST0, x_ptr=XN_ADDR, y_ptr=0x8101, xn_ptr_of_eng=XN_ADDR, n_in=2048, rows=4) == "BYPASS"
    assert s_ip.stale_errors == 0

    # Adversarial counterexamples D1..D5
    s_d1 = AttnXnCacheSim(bug_skip_gr_read_inval=True)
    s_d1.cache = AttnXnCacheEntry(armed=True, valid=False, eng=ENG0, stream=ST0, xn=XN_ADDR, n_in=2048, rows=4)
    s_d1.mem[XN_ADDR] = 100
    s_d1.project(eng=ENG0, stream=ST0, x_ptr=XN_ADDR, y_ptr=0x8100, xn_ptr_of_eng=XN_ADDR, n_in=2048, rows=4)
    s_d1.write_xn_via_gr_read(ENG0, ST0, XN_ADDR, 2048, 4, 200)
    s_d1.project(eng=ENG0, stream=ST0, x_ptr=XN_ADDR, y_ptr=0x8101, xn_ptr_of_eng=XN_ADDR, n_in=2048, rows=4)
    assert s_d1.stale_errors >= 1

    s_d2 = AttnXnCacheSim(bug_key_only_x_rows=True)
    s_d2.write_xn_via_gr_read(ENG0, ST0, XN_ADDR, 2048, 4, 100)
    s_d2.project(eng=ENG0, stream=ST0, x_ptr=XN_ADDR, y_ptr=0x8100, xn_ptr_of_eng=XN_ADDR, n_in=2048, rows=4)
    assert s_d2.project(eng=ENG1, stream=ST1, x_ptr=XN_ADDR, y_ptr=0x8101, xn_ptr_of_eng=XN_ADDR, n_in=4096, rows=4) == "HIT"

    s_d3 = AttnXnCacheSim(bug_skip_moe_inval=True)
    s_d3.write_xn_via_gr_read(ENG0, ST0, XN_ADDR, 2048, 4, 100)
    s_d3.project(eng=ENG0, stream=ST0, x_ptr=XN_ADDR, y_ptr=0x8100, xn_ptr_of_eng=XN_ADDR, n_in=2048, rows=4)
    s_d3.run_moe_router_writes_top_slot()
    s_d3.project(eng=ENG0, stream=ST0, x_ptr=XN_ADDR, y_ptr=0x8101, xn_ptr_of_eng=XN_ADDR, n_in=2048, rows=4)
    assert s_d3.stale_errors >= 1

    s_d4 = AttnXnCacheSim(bug_ignore_smooth=True)
    s_d4.write_xn_via_gr_read(ENG0, ST0, XN_ADDR, 2048, 4, 100)
    s_d4.project(eng=ENG0, stream=ST0, x_ptr=XN_ADDR, y_ptr=0x8100, xn_ptr_of_eng=XN_ADDR, n_in=2048, rows=4)
    s_d4.project(eng=ENG0, stream=ST0, x_ptr=XN_ADDR, y_ptr=0x8101, xn_ptr_of_eng=XN_ADDR, n_in=2048, rows=4, smooth_off=64)
    assert s_d4.stale_errors >= 1

    # Counterexample D5 (REAL BUG #5): external imma_xq != nullptr pollutes FP32 cache or hits stale FP32!
    s_d5 = AttnXnCacheSim(bug_allow_ext_imma_xq=True)
    s_d5.write_xn_via_gr_read(ENG0, ST0, XN_ADDR, 2048, 4, 100)
    s_d5.project(eng=ENG0, stream=ST0, x_ptr=XN_ADDR, y_ptr=0x8100, xn_ptr_of_eng=XN_ADDR, n_in=2048, rows=4, imma_xq=True)
    s_d5.project(eng=ENG0, stream=ST0, x_ptr=XN_ADDR, y_ptr=0x8101, xn_ptr_of_eng=XN_ADDR, n_in=2048, rows=4, imma_xq=False)
    assert s_d5.stale_errors >= 1, "Bug #5 counterexample MUST expose external imma_xq cache pollution!"


# ===========================================================================
# SOURCE-CONTRACT AUDITOR (R1..R9) — Semantic, Non-Fragile, Aggregated Errors
# ===========================================================================

def _check_env_opt_in(src: str, env_name: str, label: str, errs: list[str]) -> None:
    try:
        block = strip_comments(extract_env_helper_or_inline_default(src, env_name))
    except AssertionError as e:
        errs.append(f"{label}: {e}")
        return
    opt_in_only = (
        re.search(r"""\[\s*0\s*\]\s*==\s*'1'""", block)
        or re.search(r"""strcmp\s*\([^,]+,\s*"1"\s*\)\s*==\s*0""", block)
    )
    if not opt_in_only:
        errs.append(f"{label}: {env_name} MUST be opt-in ('1') per S80 hardware A/B!")


def _find_draft_rows_seam_info(src: str) -> tuple[str, str, int]:
    reg_block = extract_function_by_name(src, "register_seams")
    reg_off = src.find(reg_block)
    m = re.search(
        rf'\{{\s*"{re.escape(DRAFT_ROWS_SYMBOL)}"\s*,\s*"[^"]+"\s*,\s*herd::raw\s*\(\s*&\s*(\w+)\s*\)\s*,'
        rf'\s*reinterpret_cast<void\*\*>\s*\(\s*&\s*(\w+)\s*\)\s*,\s*Pad::compiler\s*\}}',
        reg_block,
    )
    assert m is not None, f"R1 FAIL: register_seams MUST register `{DRAFT_ROWS_SYMBOL}` with Pad::compiler!"
    return m.group(1), m.group(2), reg_off + m.start()


def _collect_draft_rows_scope(src: str, fn_name: str) -> str:
    fn_txt = extract_function_by_name(src, fn_name)
    combined = fn_txt
    for helper in set(re.findall(r"\b(\w*draft_rows\w*)\s*\(", strip_comments(fn_txt))):
        if helper != fn_name and not helper.startswith("original_"):
            try:
                combined += "\n" + extract_function_by_name(src, helper)
            except AssertionError:
                pass
    return combined


def check_source_contracts(src: str) -> None:
    errs: list[str] = []

    # -----------------------------------------------------------------------
    # R1..R4 + R9: draft_rows seam, guards, wkey, race-free 2-slot ring, Graph boundary
    # -----------------------------------------------------------------------
    try:
        dr_fn, dr_orig, dr_reg_off = _find_draft_rows_seam_info(src)
    except AssertionError as e:
        errs.append(str(e))
        dr_fn = dr_orig = None
        dr_reg_off = -1

    _check_env_opt_in(src, "HERD_MUSA_DRAFT_ROWS_GRAPH", "R1 FAIL", errs)

    if dr_fn is not None:
        if not is_offset_under_musa_guard(src, dr_reg_off):
            errs.append(f"R9 FAIL: `{DRAFT_ROWS_SYMBOL}` registration MUST be inside `#if defined(__MUSA_BUILD__)`!")
        dr_fn_txt = extract_function_by_name(src, dr_fn)
        if not is_offset_under_musa_guard(src, src.find(dr_fn_txt)):
            errs.append(f"R9 FAIL: `{dr_fn}` definition MUST be inside `#if defined(__MUSA_BUILD__)`!")

        dr_scope_raw = _collect_draft_rows_scope(src, dr_fn)
        dr_scope = strip_comments(dr_scope_raw)

        if not re.search(rf"\b{re.escape(dr_orig)}\s*\(\s*e\s*,\s*tokens\s*,\s*first\s*,\s*n\s*\)", dr_scope):
            errs.append(f"R1 FAIL: `{dr_fn}` must cleanly fall back to `{dr_orig}(e, tokens, first, n)`!")

        for label, pat in [
            ("opt_.graphs", r"\bopt_\.graphs\b"),
            ("recording_ reentrancy guard", r"\brecording_\b"),
            ("basinkv_on()", r"\bbasinkv_on\s*\(\s*\)"),
            ("kv_ring()", r"\bkv_ring\s*\(\s*\)"),
            ("opt_.dump", r"\bopt_\.dump\b"),
            ("image_at(...) guard", r"\bimage_at\s*\("),
            ("room(...) / can_record(...) KV capacity guard", r"\b(?:room|can_record)\s*\("),
            ("first < 0 bounds check", r"\bfirst\s*<\s*0\b"),
            ("block_layer_ check", r"\bblock_layer_\b"),
        ]:
            if not re.search(pat, dr_scope):
                errs.append(f"R2 FAIL: `{dr_fn}` missing required fail-closed guard: {label}")

        if not re.search(r"ahead_pos_\s*=\s*-1\b", dr_scope):
            errs.append(f"R2/R4 FAIL: `{dr_fn}` must unconditionally reset `e->ahead_pos_ = -1`!")
        if not re.search(r"\bhn_\s*\+\s*(?:size_t\s*\(\s*n\s*\)|\(size_t\)\s*n|\bn\b)\s*\*", dr_scope):
            errs.append(f"R2 FAIL: `{dr_fn}` must copy final residual from `hn_ + n * dh` (NOT `hn_ + m * dh`)!")

        if "sym_pp_exec_graph" not in dr_scope:
            errs.append(f"R3 FAIL: `{dr_fn}` must execute via `sym_pp_exec_graph` for Engine-owned LRU & safe teardown!")
        else:
            exec_pos = dr_scope.find("sym_pp_exec_graph")
            pre_graph = dr_scope[:exec_pos]

            hex_lits = [int(h, 16) for h in re.findall(r"\b0x[0-9a-fA-F]{6,8}\b", pre_graph)]
            if not hex_lits:
                errs.append(f"R3 FAIL: `{dr_fn}` wkey must include an exclusive hex namespace magic!")
            else:
                colliding = [hex(h) for h in hex_lits if h in RESERVED_GRAPH_MAGICS]
                if colliding:
                    errs.append(f"R3 FAIL: `{dr_fn}` wkey magic collides with existing namespace(s): {colliding}!")

            wkey_region = "\n".join(re.findall(r"wkey[^;\n]*;", pre_graph))
            for dim_label, pat in [
                ("bound_ (seq id)", r"\bbound_\b"),
                ("first (hn_ read offset)", r"\bfirst\b"),
                ("n (hn_ copy offset)", r"\bn\b"),
                ("head_key(...) or room(...) bucket", r"\b(?:head_key|room)\s*\("),
            ]:
                if not re.search(pat, wkey_region):
                    errs.append(f"R3 FAIL: `{dr_fn}` wkey MUST include {dim_label}!")

            # R4: 2-slot h_r_ & at_ ping-pong + anti-stomp invariants (REAL BUGS #2, #3, #4!)
            has_multi_slot_hr = bool(
                re.search(r"(?:hr_slot|h_r_slot|ring_slot|slot)\b", pre_graph)
                and (
                    re.search(r"(?:&\s*1\b|%\s*2\b|%\s*\w*slot)", pre_graph)
                    or re.search(r"sym_pp_host_r\s*\(", pre_graph)
                    or re.search(r"ev\w*\s*\[\s*\w+\s*\]", pre_graph)
                )
            )
            has_per_slot_sync = bool(
                re.search(r"cudaEventSynchronize\s*\([^)]*\[", pre_graph)
                or re.search(r"sym_pp_wait_h2d_done\s*\(", pre_graph)
            )
            has_per_slot_record = bool(
                re.search(r"cudaEventRecord\s*\([^)]*\[", pre_graph)
                or re.search(r"sym_pp_mark_h2d_done\s*\(", pre_graph)
            )
            if not (has_multi_slot_hr and has_per_slot_sync and has_per_slot_record):
                errs.append(f"R4 FAIL: `{dr_fn}` MUST implement a >=2-slot h_r_ ring with per-slot H2D event wait & record!")

            # BUG #2 guard: NEVER multiply hr_slot by variable `m` (m=2 slot0 followed by m=1 slot1 stomps h_r_[1]!)
            if re.search(
                r"\b(?:hr_slot|h_r_slot|ring_slot)\s*\)\s*\*\s*(?:size_t\s*\(\s*m\s*\)|\(size_t\)\s*m|\bm\b)"
                r"|\b(?:hr_slot|h_r_slot|ring_slot)\s*\*\s*(?:size_t\s*\(\s*m\s*\)|\(size_t\)\s*m|\bm\b)",
                pre_graph,
            ):
                errs.append(
                    f"R4 FAIL (BUG #2 — variable-m slot stomp): `{dr_fn}` computes h_r_ slot offset using dynamic `m` "
                    "(`hr_slot * m`). A call with m=2 (slot 0 -> rows 0..1) followed by m=1 (slot 1 -> row 1) STOMPS "
                    "in-flight DMA at h_r_[1]! Use a FIXED per-slot row stride (e.g. kMaxM = 4)."
                )

            # BUG #3 guard: sym_pp_host_at / wait_h2d_done / mark_h2d_done MUST NOT hardcode slot 0!
            for api_name in ("sym_pp_host_at", "sym_pp_wait_h2d_done", "sym_pp_mark_h2d_done"):
                if re.search(rf"\b{api_name}\s*\([^,]+,\s*0\s*[,)]", pre_graph):
                    errs.append(
                        f"R4 FAIL (BUG #3 — hardcoded at_ slot 0): `{dr_fn}` hardcodes slot=0 in `{api_name}(..., 0)`, "
                        "which forces cross-call H2D serialization and defeats 2-slot ping-pong! Pass `hr_slot`."
                    )

            # BUG #4 guard: if reusing e->h_r_ starting at row 0 (overlapping draft_step host_slot=1 at h_r_[1]),
            # MUST NOT skip e->ev_hr_ sync via `if (hr_slot == 0 && e->ev_hr_)`!
            reuses_hr_from_zero = bool(re.search(r"e->h_r_\s*\+\s*(?:size_t\s*\(\s*)?(?:hr_slot|h_r_slot)", pre_graph))
            only_syncs_ev_hr_on_slot0 = bool(
                re.search(r"if\s*\(\s*(?:hr_slot|h_r_slot)\s*==\s*0\s*&&\s*e->ev_hr_\s*\)", pre_graph)
                or re.search(r"if\s*\(\s*e->ev_hr_\s*&&\s*(?:hr_slot|h_r_slot)\s*==\s*0\s*\)", pre_graph)
            )
            if reuses_hr_from_zero and only_syncs_ev_hr_on_slot0:
                errs.append(
                    f"R4 FAIL (BUG #4 — 2-stream --batch-mtp h_r_[1] stomp): `{dr_fn}` shares e->h_r_ from row 0 "
                    "yet only waits on `e->ev_hr_` when `hr_slot == 0`! In 2-stream --batch-mtp, "
                    "`sym_pp_draft_step_fused_argmax(host_slot=1)` writes `e->h_r_[1]` and records `e->ev_hr_`. "
                    "Either use a dedicated/disjoint staging region (e.g. dedicated pinned buffer or offset >= 2) "
                    "or synchronize `e->ev_hr_` for all overlapping slots!"
                )

            if not re.search(r"\binput\s*\(", pre_graph):
                errs.append(f"R4 FAIL: `{dr_fn}` must run `e->input(...)` OUTSIDE the Graph!")
            if not (re.search(r"\bat_\b", pre_graph) and "cudaMemcpyAsync" in pre_graph):
                errs.append(f"R4 FAIL: `{dr_fn}` must stage device `e->at_` H2D OUTSIDE the Graph!")

            graph_body = strip_comments(extract_graph_lambda_body(dr_scope_raw))
            if "draft_input_q4" in graph_body:
                errs.append(f"R4 FAIL: Graph body of `{dr_fn}` MUST NOT call `draft_input_q4()`!")
            if "cudaEventSynchronize" in graph_body or "cudaStreamSynchronize" in graph_body:
                errs.append(f"R4 FAIL: Graph body of `{dr_fn}` MUST NOT invoke cudaEventSynchronize / cudaStreamSynchronize!")
            for step_label, pat in [
                ("q4_mtp_eh_concat", r"\bq4_mtp_eh_concat\s*\("),
                ("d_proj_ lin", r"\bd_proj_\b"),
                ("gr_read(hc_attn)", r"\bgr_read\s*\("),
                ("block_rows or attn_store", r"\b(?:block_rows|attn_store)\s*\("),
            ]:
                if not re.search(pat, graph_body):
                    errs.append(f"R4 FAIL: Graph body of `{dr_fn}` missing required stage: {step_label}")

    # Teardown sync-before-destroy invariants
    exec_fn = strip_comments(extract_function_by_name(src, "sym_pp_exec_graph"))
    if "drop_recordings" in exec_fn:
        sp, dp = exec_fn.find("cudaStreamSynchronize"), exec_fn.find("drop_recordings")
        if sp == -1 or sp >= dp:
            errs.append("R3 FAIL: `sym_pp_exec_graph` MUST call cudaStreamSynchronize before drop_recordings()!")
    if "sym_graph_evict_one" in src:
        evict_fn = strip_comments(extract_function_by_name(src, "sym_graph_evict_one"))
        sp, dp = evict_fn.find("cudaStreamSynchronize"), evict_fn.find("cudaGraphExecDestroy")
        if sp == -1 or sp >= dp:
            errs.append("R3 FAIL: `sym_graph_evict_one` MUST call cudaStreamSynchronize before cudaGraphExecDestroy!")

    # -----------------------------------------------------------------------
    # R5: musa_sym_pp_eval removes unconditional trailing cudaStreamSynchronize(e0->st_)
    # -----------------------------------------------------------------------
    eval_fn = strip_comments(extract_function_by_name(src, "musa_sym_pp_eval"))
    if not re.search(r"cudaStreamSynchronize\s*\([^;]*\be1->st_\b", eval_fn):
        errs.append("R5 FAIL: `musa_sym_pp_eval` MUST retain `cudaStreamSynchronize(e1->st_)`!")
    ep2_var_m = re.search(r"\bconst\s+bool\s+(\w+)\s*=\s*(?:gm::)?sym_ep2_is_ready\s*\(\s*\)", eval_fn)
    ep2_var = ep2_var_m.group(1) if ep2_var_m else None
    ep2_cond = rf"(?:(?:gm::)?sym_ep2_is_ready\s*\(\s*\)|{re.escape(ep2_var)})" if ep2_var else r"(?:gm::)?sym_ep2_is_ready\s*\(\s*\)"
    ep2_blk_m = re.search(rf"if\s*\(\s*{ep2_cond}\s*\)\s*\{{([^}}]*)\}}", eval_fn, flags=re.S)
    if ep2_blk_m is None or not (
        re.search(r"cudaStreamSynchronize\s*\([^;]*\be0->st_\b", ep2_blk_m.group(1))
        and "sym_ep2_sync_peer(1)" in ep2_blk_m.group(1)
    ):
        errs.append("R5 FAIL: `musa_sym_pp_eval` MUST preserve e0->st_ sync + sym_ep2_sync_peer(1) inside ep2 branch!")
    if "sym_ep2_sync_peer(0)" not in eval_fn:
        errs.append("R5 FAIL: `musa_sym_pp_eval` MUST preserve sym_ep2_sync_peer(0) after e1->st_ sync!")

    done_idx = eval_fn.find("on_eval_done")
    if done_idx == -1:
        errs.append("R5 FAIL: `musa_sym_pp_eval` missing `e1->on_eval_done(...)`!")
    else:
        eval_tail = eval_fn[done_idx:]
        uncond_tail = strip_guarded_ep2_blocks(eval_tail, ep2_var)
        if re.search(r"cudaStreamSynchronize\s*\([^;]*\be0->st_\b", uncond_tail):
            errs.append(
                "R5 FAIL: `musa_sym_pp_eval` STILL has unconditional trailing `cudaStreamSynchronize(e0->st_)` "
                "on the direct-DMA path!"
            )
        if not re.search(r"cudaSetDevice\s*\(\s*prev_dev\s*\)", eval_tail):
            errs.append("R5 FAIL: `musa_sym_pp_eval` tail MUST still restore `cudaSetDevice(prev_dev)`!")

    # -----------------------------------------------------------------------
    # R6 + R7 + R8 + R9: g_attn_xn_cache env, key, isolation, imma_xq guard & anti-stale invalidation
    # -----------------------------------------------------------------------
    _check_env_opt_in(src, "HERD_MUSA_ATTN_XN_CACHE", "R6 FAIL", errs)

    cache_decl = re.search(r"\bthread_local\s+(\w+)\s+g_attn_xn_cache\b", strip_comments(src))
    if cache_decl is None:
        errs.append("R6 FAIL: missing `thread_local <Type> g_attn_xn_cache` declaration!")
    else:
        raw_cache_off = src.find("g_attn_xn_cache")
        if not is_offset_under_musa_guard(src, raw_cache_off):
            errs.append("R9 FAIL: `g_attn_xn_cache` MUST be strictly inside `#if defined(__MUSA_BUILD__)`!")

        cache_type = cache_decl.group(1)
        struct_txt = strip_comments(extract_brace_block(src, f"struct {cache_type}"))
        lin_raw_txt = strip_comments(extract_function_by_name(src, "lin_raw"))
        lin_pair_txt = strip_comments(extract_function_by_name(src, "lin_pair"))
        cache_helpers = ""
        for m_fn in re.finditer(
            r"(?:^|\n)[ \t]*(?:static[ \t]+)?(?:inline[ \t]+)?[\w:*&<>, \t]*?\b(\w*attn_xn\w*)\s*\([^;{}]*\)\s*(?:noexcept\s*)?\{",
            src,
        ):
            cache_helpers += "\n" + strip_comments(extract_function_by_name(src, m_fn.group(1)))

        lookup_zone = cache_helpers + "\n" + lin_raw_txt + "\n" + lin_pair_txt
        if not (
            ("g_attn_xn_cache" in lin_raw_txt or re.search(r"\b\w*attn_xn\w*\s*\(", lin_raw_txt))
            and ("g_attn_xn_cache" in lin_pair_txt or re.search(r"\b\w*attn_xn\w*\s*\(", lin_pair_txt))
        ):
            errs.append("R8 FAIL: BOTH `lin_raw` and `lin_pair` must participate in `g_attn_xn_cache` (GDN + QSA attn_rows)!")

        for label, pat in [
            ("engine/device", r"\b(?:eng|engine|dev|device)\b"),
            ("stream", r"\b(?:stream|st)\b"),
            ("x_ptr", r"\b(?:xn|x_ptr|x)\b"),
            ("n_in", r"\bn_in\b"),
            ("rows", r"\brows\b"),
        ]:
            if not re.search(pat, struct_txt):
                errs.append(f"R6 FAIL: `struct {cache_type}` missing key field: {label}")
            if not re.search(rf"g_attn_xn_cache\.{pat}\s*[!=]=|[!=]=\s*g_attn_xn_cache\.{pat}", lookup_zone):
                errs.append(f"R6 FAIL: `g_attn_xn_cache` lookup MUST compare `{label}` (never key only on x_ptr & rows)!")

        if not re.search(r"ds_bytes\s*-\s*k\w*XnCacheBytes|imma_work_scratch_bytes|kAttnXnCacheBytes|kMoeXnCacheBytes", lookup_zone):
            errs.append("R6 FAIL: `g_attn_xn_cache` MUST store CompactX in an isolated scratch slot outside work_bytes!")
        if not re.search(r"\bsmooth_off\b", lookup_zone):
            errs.append("R6 FAIL: `g_attn_xn_cache` MUST guard against `smooth_off != 0`!")

        # BUG #5A guard: lookup/populate helper MUST reject non-null external `imma_xq`!
        if re.search(r"\bimma_xq\b", cache_helpers):
            has_imma_xq_null_guard = bool(
                re.search(r"\bimma_xq\s*!=\s*nullptr\b|\bimma_xq\s*==\s*nullptr\b|!\s*imma_xq\b|\|\|\s*imma_xq\b", cache_helpers)
                or re.search(r"g_attn_xn_cache\.\w*xq\w*\s*[!=]=", cache_helpers)
            )
            if not has_imma_xq_null_guard:
                errs.append(
                    "R6 FAIL (BUG #5A — external imma_xq pollution): `g_attn_xn_cache` helper accepts `imma_xq` "
                    "without rejecting `imma_xq != nullptr` (nor keying on it)! External Q8_1 inputs can pollute or "
                    "falsely hit FP32 `e->xn_` cache entries."
                )

        # R7: Anti-stale invalidation across ALL producers/boundaries
        def _has_attn_invalidation(fn_txt: str) -> bool:
            return bool(
                re.search(r"\bg_attn_xn_cache\s*=\s*\{\s*\}", fn_txt)
                or re.search(r"\bg_attn_xn_cache\.valid\s*=\s*false\b", fn_txt)
                or re.search(r"\b\w*inval\w*attn_xn\w*\s*\(", fn_txt)
                or re.search(r"\battn_xn_cache_reset\s*\(", fn_txt)
                or re.search(r"\+\+\s*g_attn_xn_\w*epoch\b|g_attn_xn_\w*epoch\s*\+\+", fn_txt)
            )

        for fn_name, reason in [
            ("q4_gr_read_musa", "Attention RMSNorm overwrites the SAME e->xn_ address across all 40 layers!"),
            ("q4_gr_read_after_write_musa", "FFN/MoE RMSNorm overwrites the SAME e->xn_ address within every layer!"),
            ("moe_card", "MoE stage consumes/clobbers top scratch & marks end of Attention stage!"),
            ("sym_pp_exec_graph", "MUSA Graph capture boundary MUST NOT inherit stale host cache across captures!"),
        ]:
            if not _has_attn_invalidation(strip_comments(extract_function_by_name(src, fn_name))):
                errs.append(f"R7 FAIL: `{fn_name}` MUST invalidate `g_attn_xn_cache`! Reason: {reason}")

        if not _has_attn_invalidation(lin_raw_txt):
            errs.append("R7 FAIL: `lin_raw` MUST invalidate `g_attn_xn_cache` on Router top-slot write or `y == xn_`!")

        # BUG #5B guard: prefill (rows >= 32) in lin_raw AND output-alias `ya/yb == e->xn_` in lin_pair!
        prefill_branch_m = re.search(r"if\s*\(\s*rows\s*>=\s*32\s*\)", lin_raw_txt)
        prefill_inval_at_top = bool(
            re.search(r"if\s*\([^)]*rows\s*>=\s*32[^)]*\)\s*(?:\{[^}]*)?(?:invalidate_attn_xn_cache|g_attn_xn_cache\s*=\s*\{\s*\})", lin_raw_txt)
        )
        prefill_inval_inside = bool(
            prefill_branch_m and _has_attn_invalidation(lin_raw_txt[prefill_branch_m.start() : prefill_branch_m.start() + 350])
        )
        if not (prefill_inval_at_top or prefill_inval_inside):
            errs.append(
                "R7 FAIL (BUG #5B — prefill rows>=32 leak): `lin_raw` MUST invalidate `g_attn_xn_cache` on `rows >= 32`!"
            )

        pair_out_alias_inval = bool(
            re.search(r"(?:ya\s*==\s*e->xn_|yb\s*==\s*e->xn_|ya\s*==\s*g_attn_xn_cache\.xn|yb\s*==\s*g_attn_xn_cache\.xn)", lin_pair_txt)
            and _has_attn_invalidation(lin_pair_txt)
        )
        if not pair_out_alias_inval:
            errs.append(
                "R7 FAIL (BUG #5C — lin_pair output alias leak): `lin_pair` MUST invalidate `g_attn_xn_cache` if `ya == e->xn_ || yb == e->xn_`!"
            )

    if errs:
        raise AssertionError(
            f"Wave L5 Slice 3B contract audit failed with {len(errs)} violation(s):\n  - "
            + "\n  - ".join(errs)
        )


# ===========================================================================
# SUITE 5 (R10): Meta-QA Negative Mutation Self-Checks (22 Fault Injections)
# ===========================================================================

MINIMAL_COMPLIANT_SYNTHETIC = r"""
#if defined(__MUSA_BUILD__)
namespace {
constexpr size_t kMoeXnCacheBytes = size_t(128) << 10;

bool musa_draft_rows_graph_enabled() noexcept {
    static const bool on = [] {
        const char* v = std::getenv("HERD_MUSA_DRAFT_ROWS_GRAPH");
        return v && v[0] == '1';
    }();
    return on;
}

bool musa_attn_xn_cache_enabled() noexcept {
    static const bool on = [] {
        const char* v = std::getenv("HERD_MUSA_ATTN_XN_CACHE");
        return v && v[0] == '1';
    }();
    return on;
}

struct AttnPreQuantXn {
    const Engine* eng = nullptr;
    void* stream = nullptr;
    const float* xn = nullptr;
    int n_in = 0;
    int rows = 0;
    gm::ImmaCompactX cx{};
    bool armed = false;
    bool valid = false;
};

thread_local AttnPreQuantXn g_attn_xn_cache{};

inline void invalidate_attn_xn_cache() noexcept {
    g_attn_xn_cache = {};
}

inline bool lookup_or_populate_attn_xn_cache(const Engine* e, const float* x, const void* imma_xq,
                                             int n_in, int rows, void* ds, size_t ds_bytes,
                                             bool allow_populate, gm::ImmaCompactX* out_cx) {
    if (!musa_attn_xn_cache_enabled() || !g_attn_xn_cache.armed || !e || !x || imma_xq != nullptr || !ds || !out_cx ||
        g_attn_xn_cache.eng != e || g_attn_xn_cache.stream != e->st_ ||
        g_attn_xn_cache.xn != x || g_attn_xn_cache.n_in != n_in || g_attn_xn_cache.rows != rows ||
        ds_bytes < kMoeXnCacheBytes + (size_t(128) << 10)) {
        return false;
    }
    if (g_attn_xn_cache.valid) {
        *out_cx = g_attn_xn_cache.cx;
        return true;
    }
    if (!allow_populate) return false;
    void* xn_slot = static_cast<uint8_t*>(ds) + (ds_bytes - kMoeXnCacheBytes);
    gm::ImmaCompactX cx{};
    if (!gm::imma_quant_compact_u8(x, nullptr, n_in, rows, xn_slot, kMoeXnCacheBytes, e->st_, &cx)) {
        return false;
    }
    g_attn_xn_cache.cx = cx;
    g_attn_xn_cache.valid = true;
    *out_cx = cx;
    return true;
}

void (*original_q4_draft_rows)(Qwen4*, const int32_t*, int, int);

void sym_graph_evict_one(Engine* e, int dev) noexcept {
    (void)cudaStreamSynchronize(static_cast<cudaStream_t>(e->st_));
    (void)cudaGraphExecDestroy(nullptr);
}

template <class Fn>
void sym_pp_exec_graph(Engine* e, const std::vector<int>& wkey, bool allow_graph, Fn&& work) {
    invalidate_attn_xn_cache();
    if (e->graphs_.size() > 0) {
        (void)cudaStreamSynchronize(static_cast<cudaStream_t>(e->st_));
        e->drop_recordings();
    }
    work();
    invalidate_attn_xn_cache();
}

void q4_gr_read_musa(Qwen4* e, const Qwen4::GrWeights& w, const float* r_in,
                     float* out_mixed, void* out_xq, float* out_inj, int n) {
    g_moe_xn_cache = {};
    invalidate_attn_xn_cache();
}

void q4_gr_read_after_write_musa(Qwen4* e, const Qwen4::GrWeights& w, float* r_io,
                                 const float* block_out, const float* prev_inj,
                                 float* out_mixed, void* out_xq, float* out_inj, int n) {
    g_moe_xn_cache = {};
    invalidate_attn_xn_cache();
}

bool moe_card(Engine* e, Layer& layer, int index, int rows,
              bool defer_active, int prev_il, int prev_pass, bool defer_cur) {
    invalidate_attn_xn_cache();
    return true;
}

void lin_raw(Engine* e, const Dev& w, const float* x, float* y, int rows, const void* xq,
             int rows_per_x, bool xq_is_half) {
    if (rows >= 32) invalidate_attn_xn_cache();
    gm::ImmaCompactX acx{};
    if (const auto* u4 = gm::imma_lookup_u4_dense(w.p)) {
        if (u4->smooth_off == 0u && lookup_or_populate_attn_xn_cache(e, x, xq, w.n_in, rows, nullptr, 0, true, &acx)) {
            if (y == e->xn_) invalidate_attn_xn_cache();
            return;
        }
    }
    if (x == e->xn_ && y == e->rl_) {
        invalidate_attn_xn_cache();
    }
}

void lin_pair(Engine* e, const Dev& a, const Dev& b, const float* x, float* ya, float* yb, int rows, const void* xq) {
    if (rows >= 32) invalidate_attn_xn_cache();
    gm::ImmaCompactX acx{};
    if (lookup_or_populate_attn_xn_cache(e, x, xq, a.n_in, rows, nullptr, 0, true, &acx)) {
        if (ya == e->xn_ || yb == e->xn_) invalidate_attn_xn_cache();
        return;
    }
    if (ya == e->xn_ || yb == e->xn_) invalidate_attn_xn_cache();
}

void musa_q4_draft_rows(Qwen4* e, const int32_t* tokens, int first, int n) {
    if (!musa_draft_rows_graph_enabled() || !e || !tokens || first < 0 || n < 0 ||
        !e->opt_.graphs || e->recording_ || e->prompt_scratch_ ||
        e->basinkv_on() || e->kv_ring() > 0 || e->opt_.dump || !e->block_layer_) {
        original_q4_draft_rows(e, tokens, first, n);
        return;
    }
    const size_t dh = size_t(e->hc_dim_);
    if (first >= n) {
        copy2(e->hn_ + size_t(n) * dh, e->hn_, e->hc_dim_, nullptr, nullptr, 0, e->st_);
        e->ahead_pos_ = -1;
        return;
    }
    const int m = n - first;
    if (m < 1 || m > 4 || !e->can_record(m) || (e->pos_ + first + m - 1 >= e->room(m))) {
        original_q4_draft_rows(e, tokens, first, n);
        return;
    }
    for (int t = first; t < n; ++t) {
        if (e->image_at(e->pos_ + t)) {
            original_q4_draft_rows(e, tokens, first, n);
            return;
        }
    }
    constexpr int kDraftRowsMaxM = 4;
    static thread_local int hr_cursor = 0;
    static cudaEvent_t ev_hr_ring[2] = {nullptr, nullptr};
    const int hr_slot = (hr_cursor++) & 1;
    cudaStream_t st = static_cast<cudaStream_t>(e->st_);
    if (ev_hr_ring[hr_slot]) (void)cudaEventSynchronize(ev_hr_ring[hr_slot]);
    if (e->ev_hr_) (void)cudaEventSynchronize(static_cast<cudaEvent_t>(e->ev_hr_));
    float* h_r_ptr = e->h_r_ + size_t(hr_slot) * size_t(kDraftRowsMaxM) * e->n_embd_;
    for (int t = 0; t < m; ++t) e->input(tokens[first + t], e->pos_ + first + t, h_r_ptr + size_t(t) * e->n_embd_);
    (void)cudaMemcpyAsync(e->cur_, h_r_ptr, size_t(m * e->n_embd_) * sizeof(float), cudaMemcpyHostToDevice, st);
    if (ev_hr_ring[hr_slot]) (void)cudaEventRecord(ev_hr_ring[hr_slot], st);
    long long* h_at = gm::sym_pp_host_at(1, hr_slot, size_t(m) * 2u);
    gm::sym_pp_wait_h2d_done(1, hr_slot);
    (void)cudaMemcpyAsync(e->at_, h_at, size_t(m) * 2u * sizeof(long long), cudaMemcpyHostToDevice, st);
    gm::sym_pp_mark_h2d_done(1, hr_slot, e->st_);

    std::vector<int> wkey;
    wkey.push_back(0x44525752);
    wkey.push_back(e->bound_);
    wkey.push_back(first);
    wkey.push_back(n);
    wkey.push_back(e->head_key(e->n_layer_, m));
    wkey.push_back((e->prompt_lent_ || e->work_lent_) ? 1 : 0);

    sym_pp_exec_graph(e, wkey, true, [&] {
        q4_mtp_eh_concat(e->cur_, e->hn_ + size_t(first) * dh, nullptr, nullptr, e->gr_xn_, e->n_embd_, e->hc_, m, e->rms_eps_, e->st_);
        e->lin(e->d_proj_, e->gr_xn_, e->r_, m * e->hc_);
        e->gr_read(e->blocks_[size_t(e->n_layer_)].hc_attn, e->r_, e->xn_, e->xq_, e->gr_inj_attn_, m);
        e->block_rows(e->pos_ + first, m);
        copy2(e->hn_ + size_t(n) * dh, e->hn_, e->hc_dim_, nullptr, nullptr, 0, e->st_);
    });
    e->ahead_pos_ = -1;
}

void musa_sym_pp_eval(Engine* e0, const int32_t* tokens, int n, bool want_logits) {
    Engine* e1 = e0->next_.get();
    int prev_dev = 0;
    cudaGetDevice(&prev_dev);
    const bool ep2_on = gm::sym_ep2_is_ready();
    if (ep2_on) {
        cudaSetDevice(0);
        (void)cudaStreamSynchronize(static_cast<cudaStream_t>(e0->st_));
        gm::sym_ep2_sync_peer(1);
    }
    cudaSetDevice(1);
    (void)cudaStreamSynchronize(static_cast<cudaStream_t>(e1->st_));
    if (ep2_on) gm::sym_ep2_sync_peer(0);
    if (e1->draft_) {
        e1->draft_rows(tokens, 0, 1);
    }
    e1->on_eval_done(0, 1);
    if (ep2_on) {
        cudaSetDevice(0);
        (void)cudaStreamSynchronize(static_cast<cudaStream_t>(e0->st_));
    }
    cudaSetDevice(prev_dev);
}
} // namespace
#endif

int register_seams() {
    const struct { const char* s; const char* n; void* r; void** o; Pad p; } seams[] = {
#if defined(__MUSA_BUILD__)
        {"_ZN6strata4poly5Qwen410draft_rowsEPKiii", "grouped-moe.qwen4-draft-rows", herd::raw(&musa_q4_draft_rows), reinterpret_cast<void**>(&original_q4_draft_rows), Pad::compiler},
#endif
    };
    return 0;
}
"""


def test_r10_adversarial_mutation_self_checks() -> None:
    check_source_contracts(MINIMAL_COMPLIANT_SYNTHETIC)

    mutations: list[tuple[str, str, str]] = [
        ("01_missing_draft_rows_seam_registration",
         '{"_ZN6strata4poly5Qwen410draft_rowsEPKiii", "grouped-moe.qwen4-draft-rows", herd::raw(&musa_q4_draft_rows), reinterpret_cast<void**>(&original_q4_draft_rows), Pad::compiler},',
         "/* omitted */"),
        ("02_draft_rows_env_default_on_unsafe",
         'const char* v = std::getenv("HERD_MUSA_DRAFT_ROWS_GRAPH");\n        return v && v[0] == \'1\';',
         'const char* v = std::getenv("HERD_MUSA_DRAFT_ROWS_GRAPH");\n        return !(v && v[0] == \'0\');'),
        ("03_draft_rows_drop_recording_guard",
         "!e->opt_.graphs || e->recording_ ||",
         "!e->opt_.graphs ||"),
        ("04_draft_rows_drop_opt_dump_guard",
         "e->kv_ring() > 0 || e->opt_.dump ||",
         "e->kv_ring() > 0 ||"),
        ("05_draft_rows_drop_image_guard",
         "if (e->image_at(e->pos_ + t)) {",
         "if (false) {"),
        ("06_draft_rows_wkey_magic_collision",
         "wkey.push_back(0x44525752);",
         "wkey.push_back(0x44524654);"),
        ("07_draft_rows_wkey_drop_first",
         "wkey.push_back(first);",
         "/* omitted */"),
        ("08_draft_rows_wkey_drop_bound",
         "wkey.push_back(e->bound_);",
         "/* omitted */"),
        ("09_draft_rows_copy_hn_uses_m_not_n",
         "copy2(e->hn_ + size_t(n) * dh, e->hn_, e->hc_dim_, nullptr, nullptr, 0, e->st_);\n        e->ahead_pos_ = -1;\n        return;\n    }\n    const int m = n - first;\n    if (m < 1 || m > 4 || !e->can_record(m) || (e->pos_ + first + m - 1 >= e->room(m))) {\n        original_q4_draft_rows(e, tokens, first, n);\n        return;\n    }\n    for (int t = first; t < n; ++t) {\n        if (e->image_at(e->pos_ + t)) {\n            original_q4_draft_rows(e, tokens, first, n);\n            return;\n        }\n    }\n    constexpr int kDraftRowsMaxM = 4;\n    static thread_local int hr_cursor = 0;\n    static cudaEvent_t ev_hr_ring[2] = {nullptr, nullptr};\n    const int hr_slot = (hr_cursor++) & 1;\n    cudaStream_t st = static_cast<cudaStream_t>(e->st_);\n    if (ev_hr_ring[hr_slot]) (void)cudaEventSynchronize(ev_hr_ring[hr_slot]);\n    if (e->ev_hr_) (void)cudaEventSynchronize(static_cast<cudaEvent_t>(e->ev_hr_));\n    float* h_r_ptr = e->h_r_ + size_t(hr_slot) * size_t(kDraftRowsMaxM) * e->n_embd_;\n    for (int t = 0; t < m; ++t) e->input(tokens[first + t], e->pos_ + first + t, h_r_ptr + size_t(t) * e->n_embd_);\n    (void)cudaMemcpyAsync(e->cur_, h_r_ptr, size_t(m * e->n_embd_) * sizeof(float), cudaMemcpyHostToDevice, st);\n    if (ev_hr_ring[hr_slot]) (void)cudaEventRecord(ev_hr_ring[hr_slot], st);\n    long long* h_at = gm::sym_pp_host_at(1, hr_slot, size_t(m) * 2u);\n    gm::sym_pp_wait_h2d_done(1, hr_slot);\n    (void)cudaMemcpyAsync(e->at_, h_at, size_t(m) * 2u * sizeof(long long), cudaMemcpyHostToDevice, st);\n    gm::sym_pp_mark_h2d_done(1, hr_slot, e->st_);\n\n    std::vector<int> wkey;\n    wkey.push_back(0x44525752);\n    wkey.push_back(e->bound_);\n    wkey.push_back(first);\n    wkey.push_back(n);\n    wkey.push_back(e->head_key(e->n_layer_, m));\n    wkey.push_back((e->prompt_lent_ || e->work_lent_) ? 1 : 0);\n\n    sym_pp_exec_graph(e, wkey, true, [&] {\n        q4_mtp_eh_concat(e->cur_, e->hn_ + size_t(first) * dh, nullptr, nullptr, e->gr_xn_, e->n_embd_, e->hc_, m, e->rms_eps_, e->st_);\n        e->lin(e->d_proj_, e->gr_xn_, e->r_, m * e->hc_);\n        e->gr_read(e->blocks_[size_t(e->n_layer_)].hc_attn, e->r_, e->xn_, e->xq_, e->gr_inj_attn_, m);\n        e->block_rows(e->pos_ + first, m);\n        copy2(e->hn_ + size_t(n) * dh, e->hn_, e->hc_dim_, nullptr, nullptr, 0, e->st_);",
         "copy2(e->hn_ + size_t(0) * dh, e->hn_, e->hc_dim_, nullptr, nullptr, 0, e->st_);\n        e->ahead_pos_ = -1;\n        return;\n    }\n    const int m = n - first;\n    if (m < 1 || m > 4 || !e->can_record(m) || (e->pos_ + first + m - 1 >= e->room(m))) {\n        original_q4_draft_rows(e, tokens, first, n);\n        return;\n    }\n    for (int t = first; t < n; ++t) {\n        if (e->image_at(e->pos_ + t)) {\n            original_q4_draft_rows(e, tokens, first, n);\n            return;\n        }\n    }\n    constexpr int kDraftRowsMaxM = 4;\n    static thread_local int hr_cursor = 0;\n    static cudaEvent_t ev_hr_ring[2] = {nullptr, nullptr};\n    const int hr_slot = (hr_cursor++) & 1;\n    cudaStream_t st = static_cast<cudaStream_t>(e->st_);\n    if (ev_hr_ring[hr_slot]) (void)cudaEventSynchronize(ev_hr_ring[hr_slot]);\n    if (e->ev_hr_) (void)cudaEventSynchronize(static_cast<cudaEvent_t>(e->ev_hr_));\n    float* h_r_ptr = e->h_r_ + size_t(hr_slot) * size_t(kDraftRowsMaxM) * e->n_embd_;\n    for (int t = 0; t < m; ++t) e->input(tokens[first + t], e->pos_ + first + t, h_r_ptr + size_t(t) * e->n_embd_);\n    (void)cudaMemcpyAsync(e->cur_, h_r_ptr, size_t(m * e->n_embd_) * sizeof(float), cudaMemcpyHostToDevice, st);\n    if (ev_hr_ring[hr_slot]) (void)cudaEventRecord(ev_hr_ring[hr_slot], st);\n    long long* h_at = gm::sym_pp_host_at(1, hr_slot, size_t(m) * 2u);\n    gm::sym_pp_wait_h2d_done(1, hr_slot);\n    (void)cudaMemcpyAsync(e->at_, h_at, size_t(m) * 2u * sizeof(long long), cudaMemcpyHostToDevice, st);\n    gm::sym_pp_mark_h2d_done(1, hr_slot, e->st_);\n\n    std::vector<int> wkey;\n    wkey.push_back(0x44525752);\n    wkey.push_back(e->bound_);\n    wkey.push_back(first);\n    wkey.push_back(n);\n    wkey.push_back(e->head_key(e->n_layer_, m));\n    wkey.push_back((e->prompt_lent_ || e->work_lent_) ? 1 : 0);\n\n    sym_pp_exec_graph(e, wkey, true, [&] {\n        q4_mtp_eh_concat(e->cur_, e->hn_ + size_t(first) * dh, nullptr, nullptr, e->gr_xn_, e->n_embd_, e->hc_, m, e->rms_eps_, e->st_);\n        e->lin(e->d_proj_, e->gr_xn_, e->r_, m * e->hc_);\n        e->gr_read(e->blocks_[size_t(e->n_layer_)].hc_attn, e->r_, e->xn_, e->xq_, e->gr_inj_attn_, m);\n        e->block_rows(e->pos_ + first, m);\n        copy2(e->hn_ + size_t(m) * dh, e->hn_, e->hc_dim_, nullptr, nullptr, 0, e->st_);"),
        ("10_draft_rows_bug2_dynamic_m_slot_stride",
         "size_t(hr_slot) * size_t(kDraftRowsMaxM)",
         "size_t(hr_slot) * size_t(m)"),
        ("11_draft_rows_bug3_hardcoded_at_slot0",
         "gm::sym_pp_wait_h2d_done(1, hr_slot);",
         "gm::sym_pp_wait_h2d_done(1, 0);"),
        ("12_draft_rows_bug4_ev_hr_only_slot0",
         "if (e->ev_hr_) (void)cudaEventSynchronize(static_cast<cudaEvent_t>(e->ev_hr_));",
         "if (hr_slot == 0 && e->ev_hr_) (void)cudaEventSynchronize(static_cast<cudaEvent_t>(e->ev_hr_));"),
        ("13_draft_rows_sync_inside_graph",
         "e->block_rows(e->pos_ + first, m);",
         "cudaEventSynchronize(ev_hr_ring[0]);\n        e->block_rows(e->pos_ + first, m);"),
        ("14_eval_unconditional_trailing_e0_sync",
         "if (ep2_on) {\n        cudaSetDevice(0);\n        (void)cudaStreamSynchronize(static_cast<cudaStream_t>(e0->st_));\n    }\n    cudaSetDevice(prev_dev);",
         "cudaSetDevice(0);\n    (void)cudaStreamSynchronize(static_cast<cudaStream_t>(e0->st_));\n    cudaSetDevice(prev_dev);"),
        ("15_eval_drop_prev_dev_restore",
         "cudaSetDevice(prev_dev);",
         "/* leaked device ctx */"),
        ("12_xn_cache_env_default_on_unsafe",
         'const char* v = std::getenv("HERD_MUSA_ATTN_XN_CACHE");\n        return v && v[0] == \'1\';',
         'const char* v = std::getenv("HERD_MUSA_ATTN_XN_CACHE");\n        return !(v && v[0] == \'0\');'),
        ("17_attn_cache_key_drop_n_in_and_stream",
         "g_attn_xn_cache.stream != e->st_ ||\n        g_attn_xn_cache.xn != x || g_attn_xn_cache.n_in != n_in ||",
         "g_attn_xn_cache.xn != x ||"),
        ("18_attn_cache_bug5a_ignore_imma_xq",
         "!e || !x || imma_xq != nullptr || !ds",
         "!e || !x || !ds"),
        ("19_attn_cache_missing_gr_read_invalidation",
         "void q4_gr_read_musa(Qwen4* e, const Qwen4::GrWeights& w, const float* r_in,\n                     float* out_mixed, void* out_xq, float* out_inj, int n) {\n    g_moe_xn_cache = {};\n    invalidate_attn_xn_cache();\n}",
         "void q4_gr_read_musa(Qwen4* e, const Qwen4::GrWeights& w, const float* r_in,\n                     float* out_mixed, void* out_xq, float* out_inj, int n) {\n    g_moe_xn_cache = {};\n}"),
        ("20_attn_cache_missing_graph_boundary_invalidation",
         "template <class Fn>\nvoid sym_pp_exec_graph(Engine* e, const std::vector<int>& wkey, bool allow_graph, Fn&& work) {\n    invalidate_attn_xn_cache();\n    if (e->graphs_.size() > 0) {\n        (void)cudaStreamSynchronize(static_cast<cudaStream_t>(e->st_));\n        e->drop_recordings();\n    }\n    work();\n    invalidate_attn_xn_cache();\n}",
         "template <class Fn>\nvoid sym_pp_exec_graph(Engine* e, const std::vector<int>& wkey, bool allow_graph, Fn&& work) {\n    if (e->graphs_.size() > 0) {\n        (void)cudaStreamSynchronize(static_cast<cudaStream_t>(e->st_));\n        e->drop_recordings();\n    }\n    work();\n}"),
        ("21_attn_cache_bug5b_drop_prefill_and_pair_alias",
         "if (rows >= 32) invalidate_attn_xn_cache();",
         "/* omitted prefill invalidation */"),
        ("22_break_musa_build_guard",
         "#if defined(__MUSA_BUILD__)",
         "#if 1"),
        ("23_dual_platform_guard_is_active_in_musa_model",
         "#if defined(__MUSA_BUILD__)\nnamespace {",
         "#if defined(__MUSA_BUILD__) || defined(STRATA_USE_HIP)\nnamespace {"),
        ("24_else_arm_registration_is_inactive_in_musa_model",
         "#endif\n\nint register_seams() {",
         "#else\n\nint register_seams() {"),
        ("25_hip_only_registration_is_inactive_in_musa_model",
         "#if defined(__MUSA_BUILD__)\n",
         "#if defined(STRATA_USE_HIP)\n"),
        ("26_else_arm_definitions_are_inactive_in_musa_model",
         "#if defined(__MUSA_BUILD__)\nnamespace {",
         "#else\nnamespace {"),
    ]

    for mut_name, old, new in mutations:
        assert old in MINIMAL_COMPLIANT_SYNTHETIC, f"Broken mutation spec {mut_name!r}"
        mutated = MINIMAL_COMPLIANT_SYNTHETIC.replace(old, new, 1)
        if mut_name == "23_dual_platform_guard_is_active_in_musa_model":
            # The dual-platform guard is active in the MUSA model and
            # inactive without a platform macro, so R9 must accept it.
            check_source_contracts(mutated)
            continue
        caught = False
        try:
            check_source_contracts(mutated)
        except AssertionError:
            caught = True
        assert caught, f"R10 SELF-CHECK FAIL: mutation {mut_name!r} escaped check_source_contracts!"


def main() -> int:
    test_cct_r1_r2_r3_draft_rows_matrix_and_wkey_ablation()
    test_cct_r4_2slot_hr_ring_and_teardown()
    test_cct_r5_eval_trailing_e0_sync_removal()
    test_cct_r6_r7_r8_attn_xn_cache_40layer_and_antistale()
    test_r10_adversarial_mutation_self_checks()

    raw_src = SEAMS_CPP.read_text(encoding="utf-8")
    check_source_contracts(raw_src)
    print(
        "PASS: Wave L5 Slice 3B (draft_rows Graph + 2-slot h_r_ + eval trailing e0 sync removal "
        "+ g_attn_xn_cache anti-stale) ALL CHECKS GREEN!"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
