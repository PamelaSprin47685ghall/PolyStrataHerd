#!/usr/bin/env python3
"""Wave M4 Slice A (M4-A): QSA `splits == 1` 3-State Enum Zero-Atomic Adversarial TDD & CCT Suite.

Target under test:
  features/turboquant-kv/src/attention_overhaul.hip
    - 3-state compile-time mode enum (e.g. `enum class QsaFuseMode : int { kSplit, kDirectSplit1, kFusedMulti }`)
    - `ov_saw_regq_hottail_scan<Selected, Mode, QrSmem>`
    - `ov_saw_skinny_hot<Mode, QrSmem>`
    - `ov_saw_skinny_window_hot<Mode, QrSmem>`
    - `ov_saw_selected_hot` (must stay on `kSplit`, 0 atomics)
    - `ov_musa_qsa_fuse_merge_enabled()` (explicit `=1` opt-in, default OFF)
    - `ov_launch_saw4_hot_tail_musa(...)` (BOTH window `tokens in 2..8` AND single `for t` branches)

Hardware First-Principles Laws (MTT S80 mp_21, MUSA 4.3.0):
  1. Static Global-Atomic Degrade Law:
       ANY kernel whose compiled mtgpu ELF has `.global_atomic_count > 0` suffers ~3.65x static
       degradation even if `atomicAdd` sits in a never-executed runtime branch (`if (splits == 1) return;`).
       Previously `splits == 1` shared `Fused = true` with `splits >= 2`, silently poisoning every
       short-context QSA call (default ON!) with `.global_atomic_count == 1`.
  2. 4-Cluster 3 KiB SMEM Occupancy Cliff:
       `<= 3,072 B` -> 32/32 CTAs; `4 KiB` -> 20-24 CTAs. Target QrSmem=false SMEM `<= 2,848 B`
       with `Tile = 16`, `HotTile = 4`, `alignas(16)` `smem_u` union reuse, 0 B LMEM.
  3. SLC Coherence & Non-Volatile Merge Law:
       In `kFusedMulti`, all-128T release/acquire `__musa_barrier_slc()` OUTSIDE `if (tid == 0)`,
       `done_cnt` self-reset after last-arriver gate before acquire fence, and ZERO `volatile` loads.

Ordered Requirement Vector (N = 6, precedence & sequence preserved):
  R1  THREE_STATE_ENUM_AND_SIGNATURES:
        3-state enum replaces `bool Fused` across `ov_saw_regq_hottail_scan`, `ov_saw_skinny_hot`,
        and `ov_saw_skinny_window_hot`; wrappers forward `Mode` and `QrSmem` verbatim;
        `ov_saw_selected_hot` instantiates `kSplit` (default or explicit).
  R2  COMPILE_TIME_ZERO_ATOMIC_ISOLATION:
        Compile-time `if constexpr` pruning of `ov_saw_regq_hottail_scan` produces:
          - `kSplit`:        0 `atomicAdd`, 0 `__musa_barrier_slc`/`__threadfence`, 0 `done_cnt` access,
                             0 `ov_saw_wht128_store`, `ov_saw_record` writes present.
          - `kDirectSplit1`: 0 `atomicAdd`, 0 `__musa_barrier_slc`/`__threadfence`, 0 `done_cnt` access,
                             0 `smem_u.fuse`, direct WHT128 epilogue via `smem_u.sk` -> `out` with
                             unconditional `return;` (no runtime `if (splits == 1)` gating or fall-through),
                             and `begin >= end` zeros `out` directly without touching `rec`.
          - `kFusedMulti`:   0 runtime `if (splits == 1)` (fully split out to `kDirectSplit1`),
                             >=1 `atomicAdd`, all-128T release/acquire `__musa_barrier_slc()` outside
                             `if (tid == 0)`, `done_cnt` self-reset after last-arriver gate, 0 `volatile`,
                             and empty splits still write header + arrive on `done_cnt`.
          - `Selected=true`: 0 `atomicAdd`, 0 `__musa_barrier_slc`.
  R3  DUAL_PATH_LAUNCHER_ROUTING_AND_OPTIN:
        In `ov_launch_saw4_hot_tail_musa`, BOTH Window (`tokens in 2..8`) and Single (`for t`) paths:
          - Route `skinny_splits == 1` to `kDirectSplit1` with `output`, WITHOUT calling
            `ov_musa_qsa_done_cnt`, WITHOUT non-null `done_cnt`, and WITHOUT launching merge kernel.
          - Route `skinny_splits >= 2 && fuse_on && skinny_splits <= kMusaQsaFuseMaxSplits && done_cnt != nullptr`
            to `kFusedMulti` with `output` + `done_cnt` and WITHOUT merge kernel.
          - Route all other `skinny_splits >= 2` cases (incl. default OFF, `>16`, `done_cnt == nullptr`)
            to `kSplit` + `ov_saw_skinny_merge[_window]` (`<4,2>` for `>=8`, `<1>` for `<8`).
          - `HERD_MUSA_QSA_FUSE_MERGE` stays explicit `=1` opt-in (default OFF).
  R4  SMEM_UNDER_3KB_0LMEM_AND_COHERENCE:
        Preserve Wave M3 MUSA `Tile == 16`, `HotTile == 4`, `alignas(16)` `smem_u` union (no standalone
        `s_fac`/`s_denom`), `QrSmem=false` static SMEM `<= 2,848 B` (`< 3,072 B`), 0-LMEM (no large
        non-`__shared__` local arrays), and all-128T SLC + zero-volatile `kFusedMulti` merge.
  R5  CCT_3MODE_STATE_MACHINE_AND_NUMERICAL_PARITY:
        Algorithm-G coordinate matrix covering feasible subsets of 2^6 across
        `(path x splits x fuse_env x qr_smem x done_cnt_avail x visible_n)` plus multi-replay
        numerical parity (including empty-split last-arriver adversarial ordering) between
        `kDirectSplit1`, `kSplit + merge`, and `kFusedMulti`.
  R6  META_QA_MUTATION_KILLS:
        >= 12 single-point adversarial source mutations + 2 distinct faithful golden styles
        (proving 0 false positives on naming variants and 100% kill rate on DevOps shortcuts).

Zero external dependencies (Python stdlib only). Run directly or via pytest:
    PYTHONDONTWRITEBYTECODE=1 python3 features/turboquant-kv/tests/musa_wave_m4a_qsa_split1_zero_atomic_test.py
"""
from __future__ import annotations

import dataclasses
import math
import pathlib
import random
import re
import sys
from typing import Callable

ROOT = pathlib.Path(__file__).resolve().parents[3]
ATTN_HIP = ROOT / "features/turboquant-kv/src/attention_overhaul.hip"

K_RECORD = 258
K_HEAD_DIM = 256
K_HEADS_PER_KV = 8
K_SKINNY_SPLITS = 256
K_FUSE_MAX_SPLITS = 16
K_DONE_MAX_SLOTS = 64
K_DONE_STRIDE = 16
K_UNIT = 1.0 / math.sqrt(128.0)
SMEM_HARD_CLIFF = 3072
SMEM_TARGET_MAX = 2848


# ============================================================================
# Part 1: Comment Stripper, MUSA Preprocessor, Brace & `if constexpr` Pruner
# ============================================================================

def strip_comments(code: str) -> str:
    """Remove // and /* */ comments while preserving string/char literals and line count."""
    out: list[str] = []
    i = 0
    n = len(code)
    while i < n:
        c = code[i]
        nxt = code[i + 1] if i + 1 < n else ""
        if c == "/" and nxt == "/":
            i += 2
            while i < n and code[i] != "\n":
                i += 1
        elif c == "/" and nxt == "*":
            i += 2
            while i + 1 < n and not (code[i] == "*" and code[i + 1] == "/"):
                if code[i] == "\n":
                    out.append("\n")
                i += 1
            i += 2
        elif c in ('"', "'"):
            q = c
            out.append(q)
            i += 1
            while i < n and code[i] != q:
                if code[i] == "\\" and i + 1 < n:
                    out.append(code[i : i + 2])
                    i += 2
                else:
                    out.append(code[i])
                    i += 1
            if i < n:
                out.append(q)
                i += 1
        else:
            out.append(c)
            i += 1
    return "".join(out)


def preprocess_musa(code: str, musa_build: bool = True, musacc: bool = True) -> str:
    """Resolve #if/#ifdef/#elif/#else/#endif for MUSA macros; keep unknown guards conservatively active."""
    macros = {
        "__MUSA_BUILD__": 1 if musa_build else 0,
        "__MUSACC__": 1 if musacc else 0,
        "__HIPCC__": 1 if musacc else 0,
        "__CUDACC__": 0 if musacc else 1,
    }

    def eval_cond(expr: str) -> bool | None:
        toks = set(re.findall(r"\b[A-Za-z_][A-Za-z0-9_]*\b", expr))
        if not toks.issubset(set(macros) | {"defined"}):
            return None
        e = re.sub(
            r"defined\s*\(\s*([A-Za-z_][A-Za-z0-9_]*)\s*\)",
            lambda m: str(macros.get(m.group(1), 0)),
            expr,
        )
        e = re.sub(
            r"defined\s+([A-Za-z_][A-Za-z0-9_]*)",
            lambda m: str(macros.get(m.group(1), 0)),
            e,
        )
        for k, v in macros.items():
            e = re.sub(rf"\b{k}\b", str(v), e)
        e = e.replace("&&", " and ").replace("||", " or ")
        e = re.sub(r"!(?!=)", " not ", e)
        try:
            return bool(eval(e, {"__builtins__": {}}, {}))
        except Exception:
            return None

    # Stack frames: (parent_active, branch_active, any_taken, known_cond)
    stack: list[list[bool]] = []
    out_lines: list[str] = []
    for line in code.splitlines(keepends=True):
        s = line.lstrip()
        if not s.startswith("#"):
            active = all(f[1] for f in stack)
            out_lines.append(line if active else "\n")
            continue
        m_if = re.match(r"#\s*(ifdef|ifndef|if)\s+(.*)", s)
        m_elif = re.match(r"#\s*elif\s+(.*)", s)
        m_else = re.match(r"#\s*else\b", s)
        m_end = re.match(r"#\s*endif\b", s)
        if m_if:
            parent_active = all(f[1] for f in stack)
            kind, arg = m_if.group(1), m_if.group(2).strip()
            if kind == "ifdef":
                cond = bool(macros[arg]) if arg in macros else None
            elif kind == "ifndef":
                cond = (not bool(macros[arg])) if arg in macros else None
            else:
                cond = eval_cond(arg)
            if cond is None:
                stack.append([parent_active, parent_active, False, False])
            else:
                stack.append([parent_active, parent_active and cond, cond, True])
            out_lines.append("\n")
        elif m_elif and stack:
            parent_active, _, any_taken, known = stack[-1]
            cond = eval_cond(m_elif.group(1).strip())
            if not known or cond is None:
                stack[-1] = [parent_active, parent_active, False, False]
            else:
                take = (not any_taken) and cond
                stack[-1] = [parent_active, parent_active and take, any_taken or cond, True]
            out_lines.append("\n")
        elif m_else and stack:
            parent_active, _, any_taken, known = stack[-1]
            if not known:
                stack[-1] = [parent_active, parent_active, True, False]
            else:
                stack[-1] = [parent_active, parent_active and (not any_taken), True, True]
            out_lines.append("\n")
        elif m_end and stack:
            stack.pop()
            out_lines.append("\n")
        else:
            out_lines.append("\n")
    return "".join(out_lines)


def match_balanced(code: str, open_idx: int, open_ch: str = "{", close_ch: str = "}") -> int:
    """Return index of matching close_ch for code[open_idx] == open_ch, or -1."""
    if open_idx < 0 or open_idx >= len(code) or code[open_idx] != open_ch:
        return -1
    depth = 0
    for i in range(open_idx, len(code)):
        ch = code[i]
        if ch == open_ch:
            depth += 1
        elif ch == close_ch:
            depth -= 1
            if depth == 0:
                return i
    return -1


@dataclasses.dataclass(frozen=True)
class FuncDef:
    name: str
    template_params: str  # raw inside `template<...>` or ""
    params: str           # raw inside `(...)`
    body: str             # raw inside `{...}` (exclusive of outer braces)
    full_text: str


def extract_function(code: str, name: str) -> FuncDef | None:
    """Locate function definition (with optional template<...>) and extract template/params/body."""
    # Match definition header ending with `{` (not a forward declaration `;`)
    pat = re.compile(rf"\b{re.escape(name)}\s*\(")
    for m in pat.finditer(code):
        # Verify this is a definition (look backward for return type / qualifiers, not a call/assignment)
        pre_start = max(0, m.start() - 320)
        prefix = code[pre_start : m.start()]
        # Skip calls preceded by `.`, `->`, `::`, `=`, `,`, `(`, `return`
        tail_prefix = prefix.rstrip()
        if not tail_prefix:
            continue
        if tail_prefix[-1] in (".", ">", "=", ",", "(", "+", "-", "*", "/", "!", "?", ":"):
            continue
        if re.search(r"\b(?:return|if|while|for|else)\s*$", tail_prefix):
            continue
        paren_open = m.end() - 1
        paren_close = match_balanced(code, paren_open, "(", ")")
        if paren_close < 0:
            continue
        after = code[paren_close + 1 :]
        m_brace = re.match(r"\s*(?:noexcept\s*)?(?:const\s*)?\{", after)
        if not m_brace:
            continue
        brace_open = paren_close + 1 + m_brace.end() - 1
        brace_close = match_balanced(code, brace_open, "{", "}")
        if brace_close < 0:
            continue

        # Look backward for preceding `template<...>` attached to this declaration
        # Walk back to the previous `;` or `}` at top level
        stmt_start = max(prefix.rfind(";"), prefix.rfind("}"))
        decl_head = prefix[stmt_start + 1 :] if stmt_start >= 0 else prefix
        tpl_params = ""
        m_tpl = re.search(r"\btemplate\s*<", decl_head)
        if m_tpl:
            abs_lt = pre_start + (stmt_start + 1 if stmt_start >= 0 else 0) + m_tpl.end() - 1
            abs_gt = match_balanced(code, abs_lt, "<", ">")
            if abs_gt > abs_lt and abs_gt < m.start():
                tpl_params = code[abs_lt + 1 : abs_gt].strip()

        return FuncDef(
            name=name,
            template_params=tpl_params,
            params=code[paren_open + 1 : paren_close].strip(),
            body=code[brace_open + 1 : brace_close],
            full_text=code[pre_start + (stmt_start + 1 if stmt_start >= 0 else 0) : brace_close + 1],
        )
    return None


@dataclasses.dataclass(frozen=True)
class FuseEnumInfo:
    enum_type: str
    is_scoped: bool
    members: tuple[str, str, str]  # raw enumerator names in declaration order
    k_split: str                   # qualified or unqualified enumerator name for Split
    k_direct1: str                 # enumerator name for DirectSplit1
    k_fused: str                   # enumerator name for FusedMulti
    mode_param_scan: str
    selected_param_scan: str
    qr_param_scan: str
    mode_default_scan: str
    mode_param_skinny: str
    qr_param_skinny: str
    mode_param_window: str
    qr_param_window: str


def split_top_level_commas(s: str) -> list[str]:
    parts: list[str] = []
    cur: list[str] = []
    d_ang = d_par = d_brk = 0
    for ch in s:
        if ch == "<":
            d_ang += 1
        elif ch == ">":
            d_ang = max(0, d_ang - 1)
        elif ch == "(":
            d_par += 1
        elif ch == ")":
            d_par = max(0, d_par - 1)
        elif ch == "[":
            d_brk += 1
        elif ch == "]":
            d_brk = max(0, d_brk - 1)
        elif ch == "," and d_ang == 0 and d_par == 0 and d_brk == 0:
            parts.append("".join(cur).strip())
            cur = []
            continue
        cur.append(ch)
    if cur:
        parts.append("".join(cur).strip())
    return [p for p in parts if p]


def parse_tpl_param(param_decl: str) -> tuple[str, str, str]:
    """Parse `Type Name = Default` -> (type_str, name_str, default_str)."""
    default_str = ""
    lhs = param_decl
    if "=" in param_decl:
        lhs, default_str = param_decl.split("=", 1)
        lhs = lhs.strip()
        default_str = default_str.strip()
    m = re.match(r"^(.*?)\s+([A-Za-z_][A-Za-z0-9_]*)$", lhs)
    if not m:
        return lhs.strip(), "", default_str
    return m.group(1).strip(), m.group(2).strip(), default_str


def classify_enum_members(enum_type: str, is_scoped: bool, members: list[str]) -> tuple[str, str, str]:
    """Map 3 enumerator names to (kSplit, kDirectSplit1, kFusedMulti) semantically."""
    if len(members) != 3:
        raise ValueError(f"Expected exactly 3 enumerators in {enum_type}, got {len(members)}: {members}")
    direct = [m for m in members if re.search(r"direct|split1|single|s1", m, re.I)]
    fused = [m for m in members if re.search(r"fused|multi|arrive|merge", m, re.I) and m not in direct]
    split = [m for m in members if m not in direct and m not in fused]
    if len(direct) != 1 or len(fused) != 1 or len(split) != 1:
        raise ValueError(
            f"Cannot unambiguously map 3-state enum {enum_type} members {members} to "
            f"(Split, DirectSplit1, FusedMulti): split={split}, direct={direct}, fused={fused}"
        )
    prefix = f"{enum_type}::" if is_scoped else ""
    return prefix + split[0], prefix + direct[0], prefix + fused[0]


def parse_fuse_enum_and_signatures(code: str) -> tuple[FuseEnumInfo | None, list[str]]:
    """Audit R1: 3-state enum replaces `bool Fused` across scan + skinny + window + selected."""
    errs: list[str] = []
    fn_scan = extract_function(code, "ov_saw_regq_hottail_scan")
    fn_skinny = extract_function(code, "ov_saw_skinny_hot")
    fn_window = extract_function(code, "ov_saw_skinny_window_hot")
    fn_selected = extract_function(code, "ov_saw_selected_hot")
    for label, fn in [
        ("ov_saw_regq_hottail_scan", fn_scan),
        ("ov_saw_skinny_hot", fn_skinny),
        ("ov_saw_skinny_window_hot", fn_window),
        ("ov_saw_selected_hot", fn_selected),
    ]:
        if fn is None:
            errs.append(f"R1: missing function definition `{label}` in MUSA build")
    if errs:
        return None, errs
    assert fn_scan and fn_skinny and fn_window and fn_selected

    scan_tpl = split_top_level_commas(fn_scan.template_params)
    # Wave CDM-13D added a 6th trailing `bool Cold16Fast = false` param.
    if len(scan_tpl) not in (3, 4, 5, 6):
        errs.append(f"R1: ov_saw_regq_hottail_scan must have 3..6 template params, got {scan_tpl}")
        return None, errs
    for extra_p in scan_tpl[3:]:
        _, _, extra_def = parse_tpl_param(extra_p)
        if not extra_def:
            errs.append(f"R1: ov_saw_regq_hottail_scan trailing template param `{extra_p}` must have a default value")

    sel_ty, sel_nm, _ = parse_tpl_param(scan_tpl[0])
    mode_ty, mode_nm, mode_def = parse_tpl_param(scan_tpl[1])
    qr_ty, qr_nm, _ = parse_tpl_param(scan_tpl[2])

    if sel_ty != "bool":
        errs.append(f"R1: ov_saw_regq_hottail_scan 1st template param must be bool, got `{sel_ty}`")
    if qr_ty != "bool":
        errs.append(f"R1: ov_saw_regq_hottail_scan 3rd template param must be bool, got `{qr_ty}`")
    if mode_ty == "bool" or mode_ty in ("int", "unsigned", "uint8_t", "uint32_t"):
        errs.append(
            f"R1: ov_saw_regq_hottail_scan 2nd template param MUST be a 3-state enum (not `{mode_ty}`)"
        )
        return None, errs

    # Locate enum definition for `mode_ty`
    enum_pat = re.compile(
        rf"\benum\s+(class\s+|struct\s+)?{re.escape(mode_ty)}\s*(?::\s*[A-Za-z0-9_:\s]+)?\{{"
    )
    m_enum = enum_pat.search(code)
    if not m_enum:
        errs.append(f"R1: missing 3-state enum definition for `{mode_ty}`")
        return None, errs
    is_scoped = bool(m_enum.group(1))
    enum_open = m_enum.end() - 1
    enum_close = match_balanced(code, enum_open, "{", "}")
    if enum_close < 0:
        errs.append(f"R1: malformed enum `{mode_ty}` braces")
        return None, errs
    enum_body = code[enum_open + 1 : enum_close]
    raw_items = [x.strip() for x in enum_body.split(",") if x.strip()]
    members: list[str] = []
    values: list[int] = []
    next_val = 0
    for item in raw_items:
        if "=" in item:
            k, v_str = item.split("=", 1)
            k = k.strip()
            v_str = v_str.strip()
            try:
                v = int(v_str, 0)
            except ValueError:
                v = next_val
        else:
            k = item.strip()
            v = next_val
        members.append(k)
        values.append(v)
        next_val = v + 1

    if len(members) != 3 or len(set(values)) != 3:
        errs.append(
            f"R1: enum `{mode_ty}` must define exactly 3 distinct enumerators, got {list(zip(members, values))}"
        )
        return None, errs

    try:
        k_split, k_direct1, k_fused = classify_enum_members(mode_ty, is_scoped, members)
    except ValueError as e:
        errs.append(f"R1: {e}")
        return None, errs

    if mode_def and mode_def != k_split and (is_scoped or f"{mode_ty}::{mode_def}" != f"{mode_ty}::{k_split}"):
        errs.append(f"R1: ov_saw_regq_hottail_scan Mode default must be `{k_split}`, got `{mode_def}`")

    # Verify wrappers ov_saw_skinny_hot & ov_saw_skinny_window_hot
    wrapper_params: dict[str, tuple[str, str]] = {}
    for wname, wfn in [("ov_saw_skinny_hot", fn_skinny), ("ov_saw_skinny_window_hot", fn_window)]:
        wtpl = split_top_level_commas(wfn.template_params)
        if len(wtpl) not in (2, 3):
            errs.append(f"R1: {wname} must have 2..3 template params `<{mode_ty}, bool[, bool]>`, got {wtpl}")
            continue
        w_mty, w_mnm, w_mdef = parse_tpl_param(wtpl[0])
        w_qty, w_qnm, _ = parse_tpl_param(wtpl[1])
        if w_mty != mode_ty:
            errs.append(f"R1: {wname} 1st template param must be `{mode_ty}`, got `{w_mty}`")
        if w_qty != "bool":
            errs.append(f"R1: {wname} 2nd template param must be `bool`, got `{w_qty}`")
        if w_mdef and w_mdef != k_split:
            errs.append(f"R1: {wname} default Mode must be `{k_split}`, got `{w_mdef}`")
        if len(wtpl) == 3:
            w_cty, _, w_cdef = parse_tpl_param(wtpl[2])
            if w_cty != "bool" or not w_cdef:
                errs.append(f"R1: {wname} optional 3rd template param must be `bool` with default, got `{wtpl[2]}`")
        # Check exact forwarding to ov_saw_regq_hottail_scan<false, w_mnm, w_qnm[, ...]>
        fwd_pat = re.compile(
            rf"ov_saw_regq_hottail_scan\s*<\s*false\s*,\s*{re.escape(w_mnm)}\s*,\s*{re.escape(w_qnm)}(?:\s*,\s*[^<>]+)?\s*>\s*\("
        )
        if not fwd_pat.search(wfn.body):
            errs.append(
                f"R1: {wname} must forward `<false, {w_mnm}, {w_qnm}>` verbatim to ov_saw_regq_hottail_scan"
            )
        wrapper_params[wname] = (w_mnm, w_qnm)

    # Verify ov_saw_selected_hot calls ov_saw_regq_hottail_scan<true> or <true, k_split, ...>
    sel_call = re.search(r"ov_saw_regq_hottail_scan\s*<([^>]+)>\s*\(", fn_selected.body)
    if not sel_call:
        errs.append("R1: ov_saw_selected_hot must call ov_saw_regq_hottail_scan<true...>")
    else:
        sargs = split_top_level_commas(sel_call.group(1))
        if not sargs or sargs[0] != "true":
            errs.append(f"R1: ov_saw_selected_hot must pass Selected=true, got <{sel_call.group(1)}>")
        if len(sargs) >= 2 and sargs[1] != k_split:
            errs.append(
                f"R1: ov_saw_selected_hot must stay on `{k_split}` (0 atomics), got `{sargs[1]}`"
            )

    if errs:
        return None, errs

    info = FuseEnumInfo(
        enum_type=mode_ty,
        is_scoped=is_scoped,
        members=(members[0], members[1], members[2]),
        k_split=k_split,
        k_direct1=k_direct1,
        k_fused=k_fused,
        mode_param_scan=mode_nm,
        selected_param_scan=sel_nm,
        qr_param_scan=qr_nm,
        mode_default_scan=mode_def,
        mode_param_skinny=wrapper_params["ov_saw_skinny_hot"][0],
        qr_param_skinny=wrapper_params["ov_saw_skinny_hot"][1],
        mode_param_window=wrapper_params["ov_saw_skinny_window_hot"][0],
        qr_param_window=wrapper_params["ov_saw_skinny_window_hot"][1],
    )
    return info, errs


def eval_constexpr_cond(
    cond: str,
    info: FuseEnumInfo,
    selected_val: bool,
    mode_val: str,
) -> bool | None:
    """Evaluate a C++ `if constexpr` condition over Selected and Mode.

    Returns True/False if decidable purely from Selected/Mode (including short-circuit `&&`/`||`),
    or None if the condition depends on another template/constexpr variable (e.g. QrSmem, Tile).
    """
    enum_ids = {
        info.k_split: 0,
        info.k_direct1: 1,
        info.k_fused: 2,
    }
    # Also accept short unqualified names if unscoped
    for qname, val in list(enum_ids.items()):
        short = qname.split("::")[-1]
        if not info.is_scoped:
            enum_ids[short] = val

    mode_num = enum_ids[mode_val]

    # Normalize tokens carefully
    expr = cond.strip()

    # Check if expression mentions Mode, Selected, or Phase (default Phase = 0) at all; if not, keep conservative None
    if not re.search(rf"\b(?:{re.escape(info.mode_param_scan)}|{re.escape(info.selected_param_scan)}|Phase)\b", expr):
        return None

    # Replace qualified enum constants FIRST
    sub = expr
    for qname, val in sorted(enum_ids.items(), key=lambda kv: -len(kv[0])):
        sub = re.sub(rf"(?<![A-Za-z0-9_:]){re.escape(qname)}(?![A-Za-z0-9_:])", str(val), sub)

    sub = re.sub(rf"\b{re.escape(info.mode_param_scan)}\b", str(mode_num), sub)
    sub = re.sub(rf"\b{re.escape(info.selected_param_scan)}\b", "True" if selected_val else "False", sub)
    sub = re.sub(r"\bPhase\b", "0", sub)

    # Check if any unknown identifiers remain
    rem = set(re.findall(r"\b[A-Za-z_][A-Za-z0-9_]*\b", sub)) - {"True", "False"}
    if not rem:
        py_expr = sub.replace("&&", " and ").replace("||", " or ")
        py_expr = re.sub(r"!(?!=)", " not ", py_expr)
        try:
            return bool(eval(py_expr, {"__builtins__": {}}, {}))
        except Exception:
            return None

    # Handle top-level short-circuit `A && B` or `A || B` when one side is decidable
    # Split on top-level `&&`
    def split_top_op(s: str, op: str) -> list[str]:
        parts: list[str] = []
        cur: list[str] = []
        depth = 0
        i = 0
        while i < len(s):
            if s[i] == "(":
                depth += 1
            elif s[i] == ")":
                depth -= 1
            if depth == 0 and s[i : i + len(op)] == op:
                parts.append("".join(cur).strip())
                cur = []
                i += len(op)
                continue
            cur.append(s[i])
            i += 1
        parts.append("".join(cur).strip())
        return parts

    # Strip outer redundant parens
    while expr.startswith("(") and match_balanced(expr, 0, "(", ")") == len(expr) - 1:
        expr = expr[1:-1].strip()
    or_parts = split_top_op(expr, "||")
    if len(or_parts) > 1:
        vals = [eval_constexpr_cond(p, info, selected_val, mode_val) for p in or_parts]
        if any(v is True for v in vals):
            return True
        if all(v is False for v in vals):
            return False
        return None
    and_parts = split_top_op(expr, "&&")
    if len(and_parts) > 1:
        vals = [eval_constexpr_cond(p, info, selected_val, mode_val) for p in and_parts]
        if any(v is False for v in vals):
            return False
        if all(v is True for v in vals):
            return True
        return None
    return None


def _parse_stmt_or_block(code: str, idx: int) -> tuple[str, int]:
    """Parse either `{ ... }` or a single statement ending with `;` starting at code[idx:]."""
    n = len(code)
    while idx < n and code[idx].isspace():
        idx += 1
    if idx >= n:
        return "", n
    if code[idx] == "{":
        end = match_balanced(code, idx, "{", "}")
        if end < 0:
            return code[idx:], n
        return code[idx + 1 : end], end + 1
    # Single statement (may contain nested parens/for/if)
    depth = 0
    for j in range(idx, n):
        ch = code[j]
        if ch in "({":
            depth += 1
        elif ch in ")}":
            depth = max(0, depth - 1)
        elif ch == ";" and depth == 0:
            return code[idx : j + 1], j + 1
    return code[idx:], n


def prune_if_constexpr(code: str, info: FuseEnumInfo, selected_val: bool, mode_val: str) -> str:
    """Recursively evaluate and prune `if constexpr (...)` chains for a concrete (Selected, Mode)."""
    out: list[str] = []
    i = 0
    n = len(code)
    pat = re.compile(r"\bif\s+constexpr\s*\(")
    while i < n:
        m = pat.search(code, i)
        if not m:
            out.append(code[i:])
            break
        out.append(code[i : m.start()])

        # Parse entire `if constexpr (...) B0 [else if constexpr (...) B1]* [else Be]` chain
        branches: list[tuple[bool | None, str]] = []
        pos = m.start()
        has_else = False
        while True:
            m_ic = re.match(r"\s*if\s+constexpr\s*\(", code[pos:])
            if not m_ic:
                break
            lp = pos + m_ic.end() - 1
            rp = match_balanced(code, lp, "(", ")")
            if rp < 0:
                out.append(code[pos:])
                return "".join(out)
            cond_str = code[lp + 1 : rp]
            cond_val = eval_constexpr_cond(cond_str, info, selected_val, mode_val)
            b_body, after_b = _parse_stmt_or_block(code, rp + 1)
            branches.append((cond_val, b_body))
            pos = after_b

            # Check for `else`
            m_el = re.match(r"\s*else\b", code[pos:])
            if not m_el:
                break
            after_el = pos + m_el.end()
            if re.match(r"\s*if\s+constexpr\s*\(", code[after_el:]):
                pos = after_el
                continue
            # Terminal `else` (could be `else if (...)` or `else { ... }`)
            e_body, after_e = _parse_stmt_or_block(code, after_el)
            branches.append((True, e_body))
            pos = after_e
            has_else = True
            break

        # Emit surviving branches
        decided = False
        for cval, bbody in branches:
            if decided:
                break
            if cval is True:
                out.append("{\n" + prune_if_constexpr(bbody, info, selected_val, mode_val) + "\n}")
                decided = True
            elif cval is False:
                continue
            else:
                # Unknown compile-time condition (e.g. QrSmem/Tile): keep conservatively
                out.append("{\n" + prune_if_constexpr(bbody, info, selected_val, mode_val) + "\n}")
        i = pos
    return "".join(out)


def find_enclosing_if_blocks(code: str, cond_regex: str) -> list[tuple[int, int, str]]:
    """Return list of (start, end, body) for `if (<cond_regex>) { ... }` blocks."""
    blocks: list[tuple[int, int, str]] = []
    pat = re.compile(r"\bif\s*\(")
    for m in pat.finditer(code):
        lp = m.end() - 1
        rp = match_balanced(code, lp, "(", ")")
        if rp < 0:
            continue
        cond = code[lp + 1 : rp].strip()
        if not re.search(cond_regex, cond):
            continue
        body, end = _parse_stmt_or_block(code, rp + 1)
        blocks.append((m.start(), end, body))
    return blocks


def positions_outside_blocks(code: str, pattern: str, excluded: list[tuple[int, int, str]]) -> list[int]:
    hits: list[int] = []
    for m in re.finditer(pattern, code):
        p = m.start()
        if not any(s <= p < e for s, e, _ in excluded):
            hits.append(p)
    return hits


def compute_musa_static_smem_bytes(scan_body_musa: str) -> tuple[int, list[str]]:
    """Compute exact QrSmem=false static __shared__ bytes inside MUSA ov_saw_regq_hottail_scan."""
    errs: list[str] = []
    m_tile = re.search(r"\bconstexpr\s+int\s+Tile\s*=\s*(\d+)\s*;", scan_body_musa)
    m_hot = re.search(r"\bconstexpr\s+int\s+HotTile\s*=\s*(\d+)\s*;", scan_body_musa)
    if not m_tile or int(m_tile.group(1)) != 16:
        errs.append(f"R4: MUSA Tile must be 16, got {m_tile.group(1) if m_tile else 'missing'}")
    if not m_hot or int(m_hot.group(1)) != 4:
        errs.append(f"R4: MUSA HotTile must be 4, got {m_hot.group(1) if m_hot else 'missing'}")
    tile = int(m_tile.group(1)) if m_tile else 32
    hot_tile = int(m_hot.group(1)) if m_hot else 8

    if re.search(r"__shared__[^;]*\bs_(?:fac|denom)\b", scan_body_musa):
        errs.append("R4: forbidden standalone __shared__ s_fac/s_denom (must share smem_u union)")
    if not re.search(r"alignas\s*\(\s*16\s*\)\s*__shared__\s+union\b", scan_body_musa):
        errs.append("R4: missing `alignas(16) __shared__ union` for smem_u")

    sym_vals = {
        "Tile": tile,
        "HotTile": hot_tile,
        "kMusaQsaFuseMaxSplits": K_FUSE_MAX_SPLITS,
        "kHeadDim": K_HEAD_DIM,
    }
    type_sizes = {
        "uint4": 16,
        "float4": 16,
        "float2": 8,
        "float": 4,
        "int": 4,
        "uint32_t": 4,
        "int32_t": 4,
        "uint16_t": 2,
        "uint8_t": 1,
        "bool": 1,
    }

    def eval_dim(expr: str) -> int:
        e = expr.strip()
        # Handle `QrSmem ? A : B` for QrSmem=false
        m_t = re.match(r"^[A-Za-z_][A-Za-z0-9_]*\s*\?\s*(.+?)\s*:\s*(.+)$", e)
        if m_t:
            e = m_t.group(2).strip()
        for k, v in sym_vals.items():
            e = re.sub(rf"\b{k}\b", str(v), e)
        return int(eval(e, {"__builtins__": {}}, {}))

    def field_bytes(ty: str, dims: str) -> int:
        sz = type_sizes.get(ty.strip(), 4)
        for dm in re.finditer(r"\[([^\]]+)\]", dims):
            sz *= eval_dim(dm.group(1))
        return sz

    total = 0
    # 1. Union declarations: `__shared__ union { ... } name;`
    u_pat = re.compile(r"__shared__\s+union\s*\{")
    u_spans: list[tuple[int, int]] = []
    for m in u_pat.finditer(scan_body_musa):
        op = m.end() - 1
        cl = match_balanced(scan_body_musa, op, "{", "}")
        if cl < 0:
            continue
        u_spans.append((m.start(), cl + 1))
        ubody = scan_body_musa[op + 1 : cl]
        member_sizes: list[int] = []
        # Struct inside union
        s_spans: list[tuple[int, int]] = []
        for sm in re.finditer(r"\bstruct\s*\{", ubody):
            sop = sm.end() - 1
            scl = match_balanced(ubody, sop, "{", "}")
            if scl < 0:
                continue
            s_spans.append((sm.start(), scl + 1))
            sbody = ubody[sop + 1 : scl]
            ssz = 0
            for fm in re.finditer(r"\b(uint4|float4|float2|float|int|uint32_t|uint16_t|uint8_t|bool)\s+[A-Za-z_][A-Za-z0-9_]*((?:\s*\[[^\]]+\])*)\s*;", sbody):
                ssz += field_bytes(fm.group(1), fm.group(2))
            member_sizes.append(ssz)
        # Direct fields in union outside structs
        for fm in re.finditer(r"\b(uint4|float4|float2|float|int|uint32_t|uint16_t|uint8_t|bool)\s+[A-Za-z_][A-Za-z0-9_]*((?:\s*\[[^\]]+\])*)\s*;", ubody):
            if any(a <= fm.start() < b for a, b in s_spans):
                continue
            member_sizes.append(field_bytes(fm.group(1), fm.group(2)))
        if member_sizes:
            total += max(member_sizes)

    # 2. Standalone `__shared__ <type> <name>[...];` outside unions
    for m in re.finditer(
        r"__shared__\s+(?:const\s+)?(uint4|float4|float2|float|int|uint32_t|int32_t|uint16_t|uint8_t|bool)\s+[A-Za-z_][A-Za-z0-9_]*((?:\s*\[[^\]]+\])*)\s*;",
        scan_body_musa,
    ):
        if any(a <= m.start() < b for a, b in u_spans):
            continue
        total += field_bytes(m.group(1), m.group(2))

    return total, errs


# ============================================================================
# Part 2: Full Source Contract Auditor (R1..R4)
# ============================================================================

def audit_source(raw_source: str) -> dict[str, list[str]]:
    """Run adversarial static contract audit on `attention_overhaul.hip` text.

    Returns dict mapping each rule ID (R1..R4) to its list of failure messages (empty == PASS).
    """
    results: dict[str, list[str]] = {"R1": [], "R2": [], "R3": [], "R4": []}
    stripped = strip_comments(raw_source)
    musa_code = preprocess_musa(stripped, musa_build=True, musacc=True)

    # ---- R1: 3-state enum & signatures ----
    info, r1_errs = parse_fuse_enum_and_signatures(musa_code)
    results["R1"].extend(r1_errs)
    if info is None:
        results["R2"].append("R2: blocked by R1 (3-state enum missing)")
        results["R3"].append("R3: blocked by R1 (3-state enum missing)")
        return results

    fn_scan = extract_function(musa_code, "ov_saw_regq_hottail_scan")
    assert fn_scan is not None

    # ---- R2: Compile-time `if constexpr` pruning across all 4 instantiations ----
    inst_split = prune_if_constexpr(fn_scan.body, info, False, info.k_split)
    inst_direct1 = prune_if_constexpr(fn_scan.body, info, False, info.k_direct1)
    inst_fused = prune_if_constexpr(fn_scan.body, info, False, info.k_fused)
    inst_selected = prune_if_constexpr(fn_scan.body, info, True, info.k_split)

    # R2.a: kSplit must have 0 atomics, 0 SLC barriers, 0 done_cnt deref, 0 WHT128, >=2 ov_saw_record
    if re.search(r"\batomic(?:Add|CAS|Exch|Max|Min|Or|And|Sub)\b", inst_split):
        results["R2"].append("R2.a: kSplit instantiation contains forbidden global atomic!")
    if re.search(r"\b(?:__musa_barrier_slc|__threadfence(?:_block|_system)?)\s*\(", inst_split):
        results["R2"].append("R2.a: kSplit instantiation contains forbidden SLC/global barrier!")
    if re.search(r"\bdone_cnt\s*\[|&\s*done_cnt\b", inst_split):
        results["R2"].append("R2.a: kSplit instantiation touches done_cnt memory!")
    if re.search(r"\bov_saw_wht128_store\s*\(", inst_split):
        results["R2"].append("R2.a: kSplit instantiation must NOT emit ov_saw_wht128_store")
    if len(re.findall(r"\bov_saw_record\s*\(", inst_split)) < 2:
        results["R2"].append("R2.a: kSplit instantiation missing ov_saw_record writes")

    # R2.b: kDirectSplit1 (THE CORE M4-A INVARIANT) — strictly 0 atomic, 0 SLC barrier, 0 done_cnt!
    inst_direct1_exec = re.sub(r"\bstatic_assert\s*\([^;]*\)\s*;", "", inst_direct1)
    if re.search(r"\batomic(?:Add|CAS|Exch|Max|Min|Or|And|Sub)\b", inst_direct1_exec):
        results["R2"].append(
            "R2.b: FATAL — kDirectSplit1 instantiation still contains atomicAdd (triggers mp_21 3.65x Static Global-Atomic Degrade Law!)"
        )
    if re.search(r"\b(?:__musa_barrier_slc|__threadfence(?:_block|_system)?)\s*\(", inst_direct1_exec):
        results["R2"].append("R2.b: kDirectSplit1 instantiation contains forbidden __musa_barrier_slc/__threadfence!")
    if re.search(r"\bdone_cnt\s*\[|&\s*done_cnt\b|!\s*done_cnt\b", inst_direct1_exec):
        results["R2"].append("R2.b: kDirectSplit1 instantiation must NOT reference/dereference done_cnt!")
    if re.search(r"\bsmem_u\.fuse\b", inst_direct1_exec):
        results["R2"].append("R2.b: kDirectSplit1 must NOT use smem_u.fuse (multi-split merge scratch)")
    if not re.search(r"\bov_saw_wht128_store\s*\(", inst_direct1_exec):
        results["R2"].append("R2.b: kDirectSplit1 missing direct ov_saw_wht128_store epilogue")
    if not re.search(r"reinterpret_cast\s*<\s*float\s*\(\s*\*\s*\)\s*\[\s*256\s*\]\s*>\s*\(\s*smem_u\.sk\s*\)", inst_direct1_exec):
        results["R2"].append("R2.b: kDirectSplit1 must reuse smem_u.sk as smem_v[2][256] (0 extra SMEM)")
    # Must NOT rely on runtime `if (splits == 1)` inside kDirectSplit1 (compile-time specialization!)
    if re.search(r"\bif\s*\(\s*(?:splits\s*==\s*1|1\s*==\s*splits)\s*\)", inst_direct1_exec):
        results["R2"].append(
            "R2.b: kDirectSplit1 must not gate direct WHT128 / empty-zeroing behind runtime `if (splits == 1)`"
        )
    # Empty-split (`begin >= end`) in kDirectSplit1 must zero `out` and return strictly before any `ov_saw_record`
    empty_d1 = find_enclosing_if_blocks(inst_direct1_exec, r"begin\s*>=\s*end")
    if not empty_d1:
        results["R2"].append("R2.b: kDirectSplit1 missing `begin >= end` empty-output zeroing guard")
    else:
        ebody = empty_d1[0][2]
        m_eret = re.search(r"\breturn\s*;", ebody)
        m_erec = re.search(r"\bov_saw_record\s*\(", ebody)
        if "out" not in ebody or not m_eret:
            results["R2"].append("R2.b: kDirectSplit1 `begin >= end` must zero `out` and return immediately")
        elif m_erec and m_erec.start() < m_eret.start():
            results["R2"].append("R2.b: kDirectSplit1 `begin >= end` reaches ov_saw_record before returning!")
    # Ensure kDirectSplit1 main epilogue returns immediately after WHT128 (never falls through to ov_saw_record)
    m_wht = re.search(r"\bov_saw_wht128_store\s*\(", inst_direct1_exec)
    if m_wht:
        after_wht = inst_direct1_exec[m_wht.end() :]
        m_ret = re.search(r"\breturn\s*;", after_wht)
        m_rec = re.search(r"\bov_saw_record\s*\(", after_wht)
        if m_rec and (not m_ret or m_rec.start() < m_ret.start()):
            results["R2"].append("R2.b: kDirectSplit1 falls through into ov_saw_record before returning")

    # R2.c: kFusedMulti — strictly multi-split only (0 `if (splits == 1)`), all-128T SLC, 0 volatile, self-reset
    if re.search(r"\bif\s*\(\s*(?:splits\s*==\s*1|1\s*==\s*splits)\s*\)", inst_fused):
        results["R2"].append("R2.c: kFusedMulti must NOT retain `if (splits == 1)` branch (belongs exclusively to kDirectSplit1)")
    m_atom = re.search(r"\batomicAdd\s*\(\s*&\s*done_cnt\s*\[\s*slot\s*\*\s*kMusaQsaDoneStride\s*\]\s*,\s*1u?\s*\)", inst_fused)
    if not m_atom:
        results["R2"].append("R2.c: kFusedMulti missing `atomicAdd(&done_cnt[slot * kMusaQsaDoneStride], 1u)`")
    tid0_blocks = find_enclosing_if_blocks(inst_fused, r"^\s*(?:tid\s*==\s*0|0\s*==\s*tid)\s*$")
    slc_outside = positions_outside_blocks(inst_fused, r"\b__musa_barrier_slc\s*\(\s*\)", tid0_blocks)
    m_gate = re.search(r"\bif\s*\(\s*!\s*s_is_last\s*\)\s*return\s*;", inst_fused)
    m_reset = re.search(r"\bdone_cnt\s*\[\s*slot\s*\*\s*kMusaQsaDoneStride\s*\]\s*=\s*0u?\s*;", inst_fused)
    m_vrec = re.search(r"\bconst\s+float\s*\*\s*vrec\s*=", inst_fused)

    if len(slc_outside) < 2:
        results["R2"].append(
            f"R2.c: kFusedMulti needs >=2 all-128T `__musa_barrier_slc()` OUTSIDE `if (tid == 0)`, found {len(slc_outside)}"
        )
    elif m_atom and m_gate and m_reset and m_vrec:
        rel_bar = slc_outside[0]
        acq_bar = slc_outside[-1]
        if not (rel_bar < m_atom.start()):
            results["R2"].append("R2.c: kFusedMulti release `__musa_barrier_slc()` must precede `atomicAdd`")
        if not (m_atom.end() < m_gate.start()):
            results["R2"].append("R2.c: kFusedMulti `if (!s_is_last) return;` must follow `atomicAdd`")
        if not (m_gate.end() < m_reset.start() < acq_bar < m_vrec.start()):
            results["R2"].append(
                "R2.c: kFusedMulti ordering violated: require last_gate < done_cnt=0 < all-128T acquire_slc < first rec read"
            )
    else:
        if not m_gate:
            results["R2"].append("R2.c: kFusedMulti missing `if (!s_is_last) return;`")
        if not m_reset:
            results["R2"].append("R2.c: kFusedMulti missing `done_cnt[slot * kMusaQsaDoneStride] = 0u;` self-reset")
        if not m_vrec:
            results["R2"].append("R2.c: kFusedMulti missing plain `const float* vrec = ...` read")

    if re.search(r"\bvolatile\b", inst_fused):
        results["R2"].append("R2.c: kFusedMulti contains forbidden `volatile` qualifier (+8.3 us/layer SLC flushinv storm)")
    if not re.search(r"\bsmem_u\.fuse\b", inst_fused) or not re.search(r"\bov_saw_wht128_store\s*\(", inst_fused):
        results["R2"].append("R2.c: kFusedMulti missing smem_u.fuse merge + ov_saw_wht128_store")
    # Empty split in kFusedMulti must write hdr and NOT unconditionally return before atomicAdd
    empty_fm = find_enclosing_if_blocks(inst_fused, r"begin\s*>=\s*end")
    if empty_fm:
        eb = empty_fm[0][2]
        if "ov_saw_record" not in eb:
            results["R2"].append("R2.c: kFusedMulti empty split must write sentinel header via ov_saw_record")
        if re.search(r"(?<![A-Za-z0-9_)])\breturn\s*;", re.sub(r"if\s*\(\s*!\s*done_cnt\s*\)\s*return\s*;", "", eb)):
            results["R2"].append("R2.c: kFusedMulti empty split must NOT return before reaching atomicAdd arrival!")

    # R2.d: Selected=true (`ov_saw_selected_hot`) must stay strictly 0-atomic
    if re.search(r"\batomic(?:Add|CAS|Exch|Max|Min|Or|And|Sub)\b", inst_selected):
        results["R2"].append("R2.d: Selected=true instantiation contains forbidden atomic!")
    if re.search(r"\b__musa_barrier_slc\s*\(", inst_selected):
        results["R2"].append("R2.d: Selected=true instantiation contains forbidden __musa_barrier_slc!")

    # ---- R3: `ov_musa_qsa_fuse_merge_enabled` & `ov_launch_saw4_hot_tail_musa` dual-path routing ----
    fn_en = extract_function(musa_code, "ov_musa_qsa_fuse_merge_enabled")
    if fn_en is None:
        results["R3"].append("R3: missing `ov_musa_qsa_fuse_merge_enabled()`")
    else:
        if "HERD_MUSA_QSA_FUSE_MERGE" not in fn_en.body:
            results["R3"].append("R3: ov_musa_qsa_fuse_merge_enabled must read HERD_MUSA_QSA_FUSE_MERGE")
        if not re.search(r"return\s+v\s*&&\s*v\s*\[\s*0\s*\]\s*==\s*'1'\s*;", fn_en.body):
            results["R3"].append(
                "R3: HERD_MUSA_QSA_FUSE_MERGE MUST remain explicit `=1` opt-in (`return v && v[0] == '1';`), default OFF"
            )

    fn_launch = extract_function(musa_code, "ov_launch_saw4_hot_tail_musa")
    if fn_launch is None:
        results["R3"].append("R3: missing `ov_launch_saw4_hot_tail_musa`")
    else:
        lbody = fn_launch.body
        # Extract Window branch: `if (tokens >= 2 && tokens <= 8) { ... }`
        m_win = re.search(r"\bif\s*\(\s*tokens\s*>=\s*2\s*&&\s*tokens\s*<=\s*8\s*\)\s*\{", lbody)
        # Extract Single branch: `for (int t = 0; t < tokens; ++t) { ... }`
        m_sgl = re.search(r"\bfor\s*\(\s*int\s+t\s*=\s*0\s*;\s*t\s*<\s*tokens\s*;\s*\+\+t\s*\)\s*\{", lbody)
        if not m_win:
            results["R3"].append("R3: missing Window branch `if (tokens >= 2 && tokens <= 8)` in ov_launch_saw4_hot_tail_musa")
        if not m_sgl:
            results["R3"].append("R3: missing Single loop `for (int t = 0; t < tokens; ++t)` in ov_launch_saw4_hot_tail_musa")

        def audit_launch_branch(branch_name: str, bcode: str, kernel_name: str, merge_name: str, need_offset: bool) -> None:
            # 1. done_cnt allocation MUST NEVER be reachable when skinny_splits == 1!
            #    Either (a) inside the matching `else { ... }` of `if (skinny_splits == 1)`, OR
            #    (b) hoisted before `if (skinny_splits == 1)` WITH an explicit `skinny_splits >= 2` / `> 1` guard.
            d1_blocks = find_enclosing_if_blocks(bcode, r"^\s*(?:skinny_splits\s*==\s*1|1\s*==\s*skinny_splits)\s*$")
            d1_else_span: tuple[int, int] | None = None
            if d1_blocks:
                d1_s, d1_e, d1_body = d1_blocks[0]
                if "ov_musa_qsa_done_cnt" in d1_body:
                    results["R3"].append(
                        f"R3[{branch_name}]: ov_musa_qsa_done_cnt called INSIDE `if (skinny_splits == 1)` branch!"
                    )
                m_else_after_d1 = re.match(r"\s*else\s*\{", bcode[d1_e:])
                if m_else_after_d1:
                    el_open = d1_e + m_else_after_d1.end() - 1
                    el_close = match_balanced(bcode, el_open, "{", "}")
                    if el_close > el_open:
                        d1_else_span = (el_open, el_close)

            m_dc = re.search(r"done_cnt\s*=\s*([^;]+);", bcode)
            if not m_dc:
                results["R3"].append(f"R3[{branch_name}]: missing `done_cnt` assignment")
            else:
                dc_expr = m_dc.group(1)
                dc_pos = m_dc.start()
                in_d1_else = d1_else_span is not None and (d1_else_span[0] <= dc_pos < d1_else_span[1])
                if "ov_musa_qsa_done_cnt" not in dc_expr:
                    results["R3"].append(f"R3[{branch_name}]: done_cnt must use ov_musa_qsa_done_cnt")
                if not in_d1_else and not re.search(r"\bskinny_splits\s*(?:>=\s*2|>\s*1)\b", dc_expr):
                    results["R3"].append(
                        f"R3[{branch_name}]: ov_musa_qsa_done_cnt reachable on splits==1 (must live inside `else` of `if (skinny_splits == 1)` or guard `skinny_splits >= 2`!)"
                    )
                if not re.search(r"\bfuse_on\b", dc_expr) or not re.search(r"\bskinny_splits\s*<=\s*kMusaQsaFuseMaxSplits\b", dc_expr):
                    results["R3"].append(
                        f"R3[{branch_name}]: ov_musa_qsa_done_cnt must guard `fuse_on && skinny_splits <= kMusaQsaFuseMaxSplits`"
                    )

            # 2. Must NOT retain legacy boolean `const bool fused = (skinny_splits == 1) || ...`
            if re.search(r"\bconst\s+bool\s+fused\s*=\s*\(\s*skinny_splits\s*==\s*1\s*\)\s*\|\|", bcode):
                results["R3"].append(
                    f"R3[{branch_name}]: legacy `const bool fused = (skinny_splits == 1) || ...` collapses split1 and fusedMulti!"
                )

            # 3. Inspect all kernel launch sites `<Mode, QrSmem><<<...>>>(...)`
            launch_pat = re.compile(
                rf"\b{re.escape(kernel_name)}\s*<([^>]+)>\s*<<<([^>]+)>>>\s*\("
            )
            found_modes: dict[str, list[tuple[bool, str, int]]] = {
                info.k_split: [],
                info.k_direct1: [],
                info.k_fused: [],
            }
            for lm in launch_pat.finditer(bcode):
                targs = split_top_level_commas(lm.group(1))
                if len(targs) not in (2, 3):
                    results["R3"].append(f"R3[{branch_name}]: {kernel_name}<{lm.group(1)}> must have 2..3 template args")
                    continue
                if len(targs) == 3 and targs[2] not in ("true", "false"):
                    results["R3"].append(f"R3[{branch_name}]: {kernel_name} 3rd template arg must be bool, got `{targs[2]}`")
                    continue
                m_arg, q_arg = targs[0], targs[1]
                if m_arg not in found_modes:
                    results["R3"].append(
                        f"R3[{branch_name}]: {kernel_name} template arg `{m_arg}` is not a valid 3-state enum constant"
                    )
                    continue
                if q_arg not in ("true", "false"):
                    results["R3"].append(f"R3[{branch_name}]: {kernel_name} 2nd template arg must be bool, got `{q_arg}`")
                    continue
                lp = lm.end() - 1
                rp = match_balanced(bcode, lp, "(", ")")
                call_args = bcode[lp + 1 : rp] if rp > lp else ""
                found_modes[m_arg].append((q_arg == "true", call_args, lm.start()))

            # Require ALL 3 modes x {false, true} = 6 instantiations
            for m_const, m_label in [
                (info.k_direct1, "kDirectSplit1"),
                (info.k_fused, "kFusedMulti"),
                (info.k_split, "kSplit"),
            ]:
                q_set = {q for q, _, _ in found_modes[m_const]}
                if q_set != {False, True}:
                    results["R3"].append(
                        f"R3[{branch_name}]: {kernel_name} missing `{m_label}` x {{false,true}} launches (got qr={sorted(q_set)})"
                    )

            # 4. Validate argument contracts for each of the 3 modes
            out_pat = r"\boutput\s*\+\s*offset\b" if need_offset else r"\boutput\b"
            for _, args_s, _ in found_modes[info.k_direct1]:
                if not re.search(out_pat, args_s):
                    results["R3"].append(f"R3[{branch_name}]: kDirectSplit1 launch must pass `{out_pat}`")
                if re.search(r"\bdone_cnt\b", args_s):
                    results["R3"].append(f"R3[{branch_name}]: kDirectSplit1 launch must NOT pass `done_cnt`")
            for _, args_s, _ in found_modes[info.k_fused]:
                if not re.search(out_pat, args_s) or not re.search(r"\bdone_cnt\b", args_s):
                    results["R3"].append(f"R3[{branch_name}]: kFusedMulti launch must pass `output` and `done_cnt`")
            for _, args_s, _ in found_modes[info.k_split]:
                if re.search(r"\boutput\b|\bdone_cnt\b", args_s):
                    results["R3"].append(f"R3[{branch_name}]: kSplit launch must NOT pass `output` or `done_cnt`")

            # 5. Structural branch routing checks:
            # Reuse `d1_blocks` found in step 1 -> must launch kDirectSplit1 ONLY, NO merge, NO kFusedMulti, NO kSplit
            if not d1_blocks:
                results["R3"].append(
                    f"R3[{branch_name}]: missing dedicated `if (skinny_splits == 1)` routing branch for kDirectSplit1"
                )
            else:
                d1_body = d1_blocks[0][2]
                if info.k_direct1 not in d1_body:
                    results["R3"].append(f"R3[{branch_name}]: `if (skinny_splits == 1)` branch does not launch {info.k_direct1}")
                if info.k_fused in d1_body or info.k_split in d1_body:
                    results["R3"].append(f"R3[{branch_name}]: `if (skinny_splits == 1)` must ONLY launch {info.k_direct1}")
                if merge_name in d1_body:
                    results["R3"].append(f"R3[{branch_name}]: `if (skinny_splits == 1)` must NOT launch `{merge_name}`!")

            # Find `kFusedMulti` enclosing branch -> must NOT launch merge kernel
            fm_blocks = find_enclosing_if_blocks(bcode, r"fuse_on.*done_cnt|done_cnt.*fuse_on")
            if not fm_blocks:
                results["R3"].append(
                    f"R3[{branch_name}]: missing `fuse_on && ... && done_cnt != nullptr` routing guard for kFusedMulti"
                )
            else:
                fm_body = fm_blocks[0][2]
                if info.k_fused not in fm_body:
                    results["R3"].append(f"R3[{branch_name}]: fused guard branch does not launch {info.k_fused}")
                if merge_name in fm_body:
                    results["R3"].append(f"R3[{branch_name}]: kFusedMulti branch must NOT launch `{merge_name}`!")

            # kSplit fallback must launch merge_name (<4, 2> for >=8 and <1> for <8)
            if not re.search(rf"\b{re.escape(merge_name)}\s*<\s*4\s*,\s*2\s*>", bcode) or not re.search(
                rf"\b{re.escape(merge_name)}\s*<\s*1\s*>", bcode
            ):
                results["R3"].append(
                    f"R3[{branch_name}]: kSplit fallback missing `{merge_name}<4, 2>` (>=8) and `{merge_name}<1>` (<8)"
                )
            # Ensure merge_name ONLY appears in the kSplit (else) region, after kSplit launches
            if found_modes[info.k_split]:
                first_ksplit = min(pos for _, _, pos in found_modes[info.k_split])
                for mm in re.finditer(rf"\b{re.escape(merge_name)}\s*<", bcode):
                    if mm.start() < first_ksplit:
                        results["R3"].append(
                            f"R3[{branch_name}]: `{merge_name}` appears before kSplit launch (risk of double-write on direct1/fused)"
                        )

        if m_win:
            w_end = match_balanced(lbody, m_win.end() - 1, "{", "}")
            audit_launch_branch("window", lbody[m_win.end() : w_end], "ov_saw_skinny_window_hot", "ov_saw_skinny_merge_window", False)
        if m_sgl:
            s_end = match_balanced(lbody, m_sgl.end() - 1, "{", "}")
            audit_launch_branch("single", lbody[m_sgl.end() : s_end], "ov_saw_skinny_hot", "ov_saw_skinny_merge", True)

    # ---- R4: 3 KiB SMEM cliff & 0-LMEM invariants ----
    smem_bytes, smem_errs = compute_musa_static_smem_bytes(fn_scan.body)
    results["R4"].extend(smem_errs)
    if smem_bytes > SMEM_TARGET_MAX or smem_bytes >= SMEM_HARD_CLIFF:
        results["R4"].append(
            f"R4: MUSA QrSmem=false static SMEM = {smem_bytes} B exceeds target {SMEM_TARGET_MAX} B (cliff {SMEM_HARD_CLIFF} B)"
        )
    # Verify no large stack-local arrays (0-LMEM guard; allow small reg arrays <= 16 floats)
    for lm in re.finditer(
        r"(?<!__shared__\s)\b(?:float|int|uint32_t|uint16_t|uint8_t|float4|uint4)\s+([A-Za-z_][A-Za-z0-9_]*)\s*\[\s*(\d+)\s*\](?:\s*\[\s*(\d+)\s*\])?\s*(?:;|=|\{)",
        fn_scan.body,
    ):
        # Skip matches that are inside `__shared__` lines
        line_start = fn_scan.body.rfind("\n", 0, lm.start()) + 1
        line_prefix = fn_scan.body[line_start : lm.start()]
        if "__shared__" in line_prefix or "union" in line_prefix or "struct" in line_prefix:
            continue
        d1 = int(lm.group(2))
        d2 = int(lm.group(3)) if lm.group(3) else 1
        if d1 * d2 > 16:
            results["R4"].append(
                f"R4: potential LMEM spill array `{lm.group(1)}[{d1}]{f'[{d2}]' if lm.group(3) else ''}` (>16 elems)"
            )

    return results


# ============================================================================
# Part 3: Executable 3-Mode State Machine & Algorithm-G CCT Matrix (R5)
# ============================================================================

@dataclasses.dataclass(frozen=True)
class LaunchOutcome:
    path: str                  # "window" | "single" | "window_fallback_single"
    splits: int
    mode: str                  # "kSplit" | "kDirectSplit1" | "kFusedMulti"
    qr_smem: bool
    static_atomic_count: int   # 0 for kSplit / kDirectSplit1; 1 for kFusedMulti
    done_cnt_called: bool
    done_cnt_passed: bool
    output_passed: bool
    merge_kernel: str          # "none" | "merge_1" | "merge_4_2"
    slc_barriers: int          # 0 for kSplit / kDirectSplit1; 2 for kFusedMulti


def simulate_musa_qsa_dispatch(
    *,
    tokens: int,
    bound: int,
    kv_heads: int,
    score_stride: int,
    fuse_env: str | None,
    qr_env: str | None,
    graph_capturing_unwarmed: bool = False,
) -> LaunchOutcome:
    """Reference executable contract model of `ov_launch_saw4_hot_tail_musa` under M4-A."""
    fuse_on = bool(fuse_env is not None and len(fuse_env) > 0 and fuse_env[0] == "1")
    qr_smem = bool(qr_env is not None and len(qr_env) > 0 and qr_env[0] == "1")
    eff_bound = max(1, bound)

    def try_alloc_done_cnt(slots: int) -> bool:
        if slots <= 0 or slots > K_DONE_MAX_SLOTS:
            return False
        if graph_capturing_unwarmed:
            return False
        return True

    def resolve_mode(path: str, splits: int, slots: int) -> LaunchOutcome:
        if splits == 1:
            return LaunchOutcome(
                path=path,
                splits=1,
                mode="kDirectSplit1",
                qr_smem=qr_smem,
                static_atomic_count=0,
                done_cnt_called=False,
                done_cnt_passed=False,
                output_passed=True,
                merge_kernel="none",
                slc_barriers=0,
            )
        dc_called = fuse_on and (2 <= splits <= K_FUSE_MAX_SPLITS)
        dc_ok = try_alloc_done_cnt(slots) if dc_called else False
        if fuse_on and (splits <= K_FUSE_MAX_SPLITS) and dc_ok:
            return LaunchOutcome(
                path=path,
                splits=splits,
                mode="kFusedMulti",
                qr_smem=qr_smem,
                static_atomic_count=1,
                done_cnt_called=True,
                done_cnt_passed=True,
                output_passed=True,
                merge_kernel="none",
                slc_barriers=2,
            )
        return LaunchOutcome(
            path=path,
            splits=splits,
            mode="kSplit",
            qr_smem=qr_smem,
            static_atomic_count=0,
            done_cnt_called=dc_called,
            done_cnt_passed=False,
            output_passed=False,
            merge_kernel="merge_4_2" if splits >= 8 else "merge_1",
            slc_barriers=0,
        )

    if 2 <= tokens <= 8:
        win_splits = min(K_SKINNY_SPLITS, (eff_bound - 1) // 64 + 1, score_stride // (tokens * K_RECORD))
        if win_splits >= 1:
            return resolve_mode("window", win_splits, kv_heads * tokens)
        # Fallback to single loop when score_stride cannot hold `tokens * K_RECORD`
        sgl_splits = max(1, min(K_SKINNY_SPLITS, (eff_bound - 1) // 64 + 1, score_stride // K_RECORD))
        return resolve_mode("window_fallback_single", sgl_splits, kv_heads)

    sgl_splits = max(1, min(K_SKINNY_SPLITS, (eff_bound - 1) // 64 + 1, score_stride // K_RECORD))
    return resolve_mode("single", sgl_splits, kv_heads)


def wht128(vec: list[float]) -> list[float]:
    """Exact 128-point unnormalized Walsh-Hadamard transform matching `ov_saw_wht128_store`."""
    a = list(vec)
    step = 1
    while step < 128:
        for base in range(0, 128, step * 2):
            for i in range(step):
                u = a[base + i]
                v = a[base + i + step]
                a[base + i] = u + v
                a[base + i + step] = u - v
        step *= 2
    return a


def simulate_3mode_numerical_attention(
    q: list[list[float]],         # [8][D=256]
    k_rows: list[list[float]],    # [n][D=256]
    v_rows: list[list[float]],    # [n][D=256]
    mode: str,
    splits: int,
    arrival_order: list[int] | None = None,
    done_cnt_box: list[int] | None = None,
) -> list[list[float]]:
    """Simulate exact 3-mode attention + WHT128 output and done_cnt lifecycle."""
    n = len(k_rows)
    tile = 16
    tiles = (n - 1) // tile + 1 if n > 0 else 0

    def split_range(sp: int) -> tuple[int, int]:
        first = (tiles * sp) // splits
        last = (tiles * (sp + 1)) // splits
        return first * tile, min(n, last * tile)

    def run_partial(sp: int) -> tuple[list[float], list[float], list[list[float]], bool]:
        beg, end = split_range(sp)
        if beg >= end:
            return [-math.inf] * 8, [0.0] * 8, [[0.0] * 256 for _ in range(8)], True
        tops = [-math.inf] * 8
        sums = [0.0] * 8
        accs = [[0.0] * 256 for _ in range(8)]
        for r in range(beg, end):
            kv_k = k_rows[r]
            kv_v = v_rows[r]
            for hh in range(8):
                dot = sum(q[hh][d] * kv_k[d] for d in range(256))
                peak = max(tops[hh], dot)
                fac = 1.0 if peak == -math.inf else math.exp(tops[hh] - peak)
                w = 0.0 if peak == -math.inf else math.exp(dot - peak)
                sums[hh] = sums[hh] * fac + w
                tops[hh] = peak
                row_acc = accs[hh]
                for d in range(256):
                    row_acc[d] = row_acc[d] * fac + w * kv_v[d]
        return tops, sums, accs, False

    def finalize_head(acc_vec: list[float], denom: float) -> list[float]:
        g0 = [v * denom for v in wht128(acc_vec[:128])]
        g1 = [v * denom for v in wht128(acc_vec[128:])]
        return g0 + g1

    if mode == "kDirectSplit1":
        assert splits == 1
        tops, sums, accs, empty = run_partial(0)
        if empty:
            return [[0.0] * 256 for _ in range(8)]
        return [finalize_head(accs[hh], K_UNIT / sums[hh] if sums[hh] > 0.0 else 0.0) for hh in range(8)]

    recs: list[tuple[list[float], list[float], list[list[float]]]] = [([], [], []) for _ in range(splits)]
    order = arrival_order if arrival_order is not None else list(range(splits))
    assert sorted(order) == list(range(splits))

    out_buf: list[list[float]] | None = None
    for sp in order:
        tops, sums, accs, _ = run_partial(sp)
        recs[sp] = (tops, sums, accs)
        if mode == "kFusedMulti":
            assert done_cnt_box is not None
            done_cnt_box[0] += 1
            if done_cnt_box[0] == splits:
                # Self-reset strictly before reading merged records
                done_cnt_box[0] = 0
                out_buf = []
                for hh in range(8):
                    m = max((recs[s][0][hh] for s in range(splits) if recs[s][1][hh] > 0.0), default=-math.inf)
                    facs = [math.exp(recs[s][0][hh] - m) if recs[s][1][hh] > 0.0 else 0.0 for s in range(splits)]
                    tot = sum(facs[s] * recs[s][1][hh] for s in range(splits))
                    denom = K_UNIT / tot if tot > 0.0 else 0.0
                    merged = [0.0] * 256
                    for s in range(splits):
                        if facs[s] == 0.0:
                            continue
                        for d in range(256):
                            merged[d] += facs[s] * recs[s][2][hh][d]
                    out_buf.append(finalize_head(merged, denom))
    if mode == "kFusedMulti":
        assert out_buf is not None, "Last-arriver never fired (empty-split arrival bug!)"
        assert done_cnt_box is not None and done_cnt_box[0] == 0, "done_cnt failed to self-reset!"
        return out_buf

    # kSplit + separate merge kernel
    out_split: list[list[float]] = []
    for hh in range(8):
        m = max((recs[s][0][hh] for s in range(splits) if recs[s][1][hh] > 0.0), default=-math.inf)
        facs = [math.exp(recs[s][0][hh] - m) if recs[s][1][hh] > 0.0 else 0.0 for s in range(splits)]
        tot = sum(facs[s] * recs[s][1][hh] for s in range(splits))
        denom = K_UNIT / tot if tot > 0.0 else 0.0
        merged = [0.0] * 256
        for s in range(splits):
            if facs[s] == 0.0:
                continue
            for d in range(256):
                merged[d] += facs[s] * recs[s][2][hh][d]
        out_split.append(finalize_head(merged, denom))
    return out_split


# Compact table-driven Algorithm-G / 2^N CCT matrix (error-prone interactions FIRST!)
# Columns: (case_id, req_subset, inputs_dict, expected_LaunchOutcome)
CCT_DISPATCH_TABLE: list[tuple[str, tuple[str, ...], dict, LaunchOutcome]] = [
    # 1. Core M4-A bug witnesses: default OFF, splits==1 MUST route to 0-atomic kDirectSplit1!
    (
        "C01_single_short_default_split1",
        ("R1", "R2", "R3", "R4", "R5"),
        dict(tokens=1, bound=32, kv_heads=2, score_stride=4096, fuse_env=None, qr_env=None),
        LaunchOutcome("single", 1, "kDirectSplit1", False, 0, False, False, True, "none", 0),
    ),
    (
        "C02_window_b2_exact64_default_split1",
        ("R1", "R2", "R3", "R4", "R5"),
        dict(tokens=2, bound=64, kv_heads=2, score_stride=4096, fuse_env=None, qr_env=None),
        LaunchOutcome("window", 1, "kDirectSplit1", False, 0, False, False, True, "none", 0),
    ),
    # 2. Competing rules: fuse_env="1" WITH splits==1 MUST STILL pick 0-atomic kDirectSplit1, NOT kFusedMulti!
    (
        "C03_window_fuse1_competes_with_split1",
        ("R1", "R2", "R3", "R5"),
        dict(tokens=4, bound=16, kv_heads=2, score_stride=4096, fuse_env="1", qr_env="1"),
        LaunchOutcome("window", 1, "kDirectSplit1", True, 0, False, False, True, "none", 0),
    ),
    (
        "C04_single_fuse1_competes_with_split1",
        ("R1", "R2", "R3", "R5"),
        dict(tokens=1, bound=1, kv_heads=2, score_stride=4096, fuse_env="1", qr_env="0"),
        LaunchOutcome("single", 1, "kDirectSplit1", False, 0, False, False, True, "none", 0),
    ),
    # 3. Degenerate n=0 (bound=0 -> eff_bound=1 -> splits=1)
    (
        "C05_degenerate_bound0_split1",
        ("R2", "R3", "R5"),
        dict(tokens=1, bound=0, kv_heads=2, score_stride=258, fuse_env="1", qr_env=None),
        LaunchOutcome("single", 1, "kDirectSplit1", False, 0, False, False, True, "none", 0),
    ),
    # 4. Stride-clamped splits==1 when bound > 64 (distinct witness exercising same {R2,R3}!)
    (
        "C06_single_stride_clamped_to_split1",
        ("R2", "R3", "R5"),
        dict(tokens=1, bound=256, kv_heads=2, score_stride=258, fuse_env="1", qr_env=None),
        LaunchOutcome("single", 1, "kDirectSplit1", False, 0, False, False, True, "none", 0),
    ),
    (
        "C07_window_stride_clamped_to_split1",
        ("R2", "R3", "R5"),
        dict(tokens=4, bound=256, kv_heads=2, score_stride=1032, fuse_env="1", qr_env=None),
        LaunchOutcome("window", 1, "kDirectSplit1", False, 0, False, False, True, "none", 0),
    ),
    # 5. Window fallback to single loop when score_stride < tokens * kRecord
    (
        "C08_window_fallback_to_single_split2",
        ("R3", "R5"),
        dict(tokens=4, bound=128, kv_heads=2, score_stride=516, fuse_env=None, qr_env=None),
        LaunchOutcome("window_fallback_single", 2, "kSplit", False, 0, False, False, False, "merge_1", 0),
    ),
    (
        "C09_window_fallback_to_single_split1",
        ("R2", "R3", "R5"),
        dict(tokens=4, bound=128, kv_heads=2, score_stride=258, fuse_env="1", qr_env="1"),
        LaunchOutcome("window_fallback_single", 1, "kDirectSplit1", True, 0, False, False, True, "none", 0),
    ),
    # 6. Exact split boundary 64 -> 65 (splits 1 -> 2) under default OFF & adversarial non-'1' env values
    (
        "C10_single_bound65_default_off_split2",
        ("R2", "R3", "R4", "R5"),
        dict(tokens=1, bound=65, kv_heads=2, score_stride=4096, fuse_env=None, qr_env=None),
        LaunchOutcome("single", 2, "kSplit", False, 0, False, False, False, "merge_1", 0),
    ),
    (
        "C11_window_bound65_env_zero_split2",
        ("R2", "R3", "R5"),
        dict(tokens=2, bound=65, kv_heads=2, score_stride=4096, fuse_env="0", qr_env=None),
        LaunchOutcome("window", 2, "kSplit", False, 0, False, False, False, "merge_1", 0),
    ),
    (
        "C12_window_bound65_env_true_stays_off",
        ("R3", "R5"),
        dict(tokens=2, bound=65, kv_heads=2, score_stride=4096, fuse_env="true", qr_env=None),
        LaunchOutcome("window", 2, "kSplit", False, 0, False, False, False, "merge_1", 0),
    ),
    # 7. Opt-in kFusedMulti happy + boundary (splits=2, splits=16) on BOTH single and window
    (
        "C13_single_fuse1_split2_fused_multi",
        ("R1", "R2", "R3", "R4", "R5"),
        dict(tokens=1, bound=65, kv_heads=2, score_stride=4096, fuse_env="1", qr_env=None),
        LaunchOutcome("single", 2, "kFusedMulti", False, 1, True, True, True, "none", 2),
    ),
    (
        "C14_window_fuse1_split16_max_boundary",
        ("R1", "R2", "R3", "R4", "R5"),
        dict(tokens=2, bound=1024, kv_heads=2, score_stride=16384, fuse_env="1", qr_env="1"),
        LaunchOutcome("window", 16, "kFusedMulti", True, 1, True, True, True, "none", 2),
    ),
    # 8. Off-by-one overflow > kMusaQsaFuseMaxSplits (splits=17) MUST fail-closed to kSplit + merge<4,2>
    (
        "C15_window_fuse1_split17_overflow_fail_closed",
        ("R2", "R3", "R5"),
        dict(tokens=2, bound=1088, kv_heads=2, score_stride=16384, fuse_env="1", qr_env=None),
        LaunchOutcome("window", 17, "kSplit", False, 0, False, False, False, "merge_4_2", 0),
    ),
    # 9. Graph-capture unwarmed done_cnt == nullptr MUST fail-closed to kSplit + merge
    (
        "C16_window_fuse1_graph_capture_null_done_cnt",
        ("R2", "R3", "R5"),
        dict(tokens=2, bound=128, kv_heads=2, score_stride=4096, fuse_env="1", qr_env=None, graph_capturing_unwarmed=True),
        LaunchOutcome("window", 2, "kSplit", False, 0, True, False, False, "merge_1", 0),
    ),
    (
        "C17_single_fuse1_graph_capture_null_done_cnt_ge8",
        ("R2", "R3", "R5"),
        dict(tokens=1, bound=512, kv_heads=2, score_stride=4096, fuse_env="1", qr_env=None, graph_capturing_unwarmed=True),
        LaunchOutcome("single", 8, "kSplit", False, 0, True, False, False, "merge_4_2", 0),
    ),
    # 10. Slot overflow: kv_heads * tokens > kMusaQsaDoneMaxSlots (64) -> done_cnt nullptr -> fail-closed kSplit
    (
        "C18_window_fuse1_slots_gt64_fail_closed",
        ("R3", "R5"),
        dict(tokens=8, bound=256, kv_heads=16, score_stride=16384, fuse_env="1", qr_env=None),
        LaunchOutcome("window", 4, "kSplit", False, 0, True, False, False, "merge_1", 0),
    ),
    # 11. Merge-kernel threshold 7 (<8 -> merge_1) vs 8 (>=8 -> merge_4_2)
    (
        "C19_single_split7_merge1",
        ("R3", "R5"),
        dict(tokens=1, bound=448, kv_heads=2, score_stride=4096, fuse_env=None, qr_env=None),
        LaunchOutcome("single", 7, "kSplit", False, 0, False, False, False, "merge_1", 0),
    ),
    (
        "C20_single_split8_merge42",
        ("R3", "R5"),
        dict(tokens=1, bound=512, kv_heads=2, score_stride=4096, fuse_env=None, qr_env=None),
        LaunchOutcome("single", 8, "kSplit", False, 0, False, False, False, "merge_4_2", 0),
    ),
    # 12. tokens == 8 (upper window boundary) vs tokens == 9 (exceeds window -> single loop)
    (
        "C21_window_tokens8_split1",
        ("R2", "R3", "R5"),
        dict(tokens=8, bound=64, kv_heads=2, score_stride=4096, fuse_env=None, qr_env=None),
        LaunchOutcome("window", 1, "kDirectSplit1", False, 0, False, False, True, "none", 0),
    ),
    (
        "C22_tokens9_exceeds_window_single_split1",
        ("R2", "R3", "R5"),
        dict(tokens=9, bound=64, kv_heads=2, score_stride=4096, fuse_env=None, qr_env="1"),
        LaunchOutcome("single", 1, "kDirectSplit1", True, 0, False, False, True, "none", 0),
    ),
]


def run_cct_and_numerical_parity() -> None:
    # 1. Dispatch matrix
    for cid, _reqs, kw, expected in CCT_DISPATCH_TABLE:
        got = simulate_musa_qsa_dispatch(**kw)
        assert got == expected, f"CCT {cid} mismatch:\n  got:      {got}\n  expected: {expected}"
        # Cross-invariant: kDirectSplit1 & kSplit MUST have 0 static atomics; splits==1 NEVER allocates done_cnt
        if got.mode in ("kSplit", "kDirectSplit1"):
            assert got.static_atomic_count == 0, f"CCT {cid}: non-zero atomic in {got.mode}"
        if got.splits == 1:
            assert got.mode == "kDirectSplit1" and not got.done_cnt_called and got.merge_kernel == "none"

    # 2. Numerical parity across kDirectSplit1, kSplit+merge, kFusedMulti (including empty-split last-arriver & 3x replay)
    rng = random.Random(20261210)
    q = [[rng.uniform(-0.25, 0.25) for _ in range(256)] for _ in range(8)]

    # Test cases: n=0 (degenerate empty), n=1 (1 hot row), n=17 (2 tiles; splits=4 yields 2 empty splits!),
    # n=64 (exact cold boundary), n=65 (mixed cold+hot).
    for n, multi_splits, order in [
        (0, 2, [1, 0]),
        (1, 4, [2, 0, 3, 1]),       # split 1/2/3 are EMPTY; split 1 (empty!) is the LAST-ARRIVER!
        (17, 4, [0, 3, 1, 2]),      # split 2/3 are EMPTY; split 2 (empty!) is the LAST-ARRIVER!
        (64, 4, [3, 1, 2, 0]),      # reverse/shuffled non-empty splits
        (65, 8, [7, 5, 3, 1, 0, 2, 4, 6]),  # mixed non-empty + empty splits
    ]:
        k_rows = [[rng.uniform(-0.5, 0.5) for _ in range(256)] for _ in range(n)]
        v_rows = [[rng.uniform(-0.5, 0.5) for _ in range(256)] for _ in range(n)]

        ref_d1 = simulate_3mode_numerical_attention(q, k_rows, v_rows, "kDirectSplit1", 1)
        out_sp = simulate_3mode_numerical_attention(q, k_rows, v_rows, "kSplit", multi_splits)
        done_box = [0]
        # 3 consecutive graph replays must stay bit-identical and leave done_cnt == 0 after every replay
        for replay in range(3):
            out_fm = simulate_3mode_numerical_attention(
                q, k_rows, v_rows, "kFusedMulti", multi_splits, arrival_order=order, done_cnt_box=done_box
            )
            assert done_box[0] == 0, f"n={n} replay={replay}: done_cnt leaked ({done_box[0]})"
            for hh in range(8):
                for d in range(256):
                    assert abs(ref_d1[hh][d] - out_sp[hh][d]) <= 1e-5, (
                        f"n={n} hh={hh} d={d}: kDirectSplit1 vs kSplit diff "
                        f"{ref_d1[hh][d]} vs {out_sp[hh][d]}"
                    )
                    assert abs(out_sp[hh][d] - out_fm[hh][d]) <= 1e-5, (
                        f"n={n} hh={hh} d={d}: kSplit vs kFusedMulti diff "
                        f"{out_sp[hh][d]} vs {out_fm[hh][d]}"
                    )
        if n == 0:
            assert all(x == 0.0 for row in ref_d1 for x in row), "n=0 must produce exact zeros"


# ============================================================================
# Part 4: Meta-QA Self-Check (2 Golden Styles + 13 Single-Point Mutations, R6)
# ============================================================================

GOLDEN_STYLE_A = r"""
#if defined(__MUSA_BUILD__)
static constexpr int kMusaQsaFuseMaxSplits = 16;
static constexpr int kMusaQsaDoneMaxSlots = 64;
static constexpr int kMusaQsaDoneStride = 16;

enum class QsaFuseMode : int {
    kSplit = 0,
    kDirectSplit1 = 1,
    kFusedMulti = 2,
};

template<bool Selected = false, QsaFuseMode Mode = QsaFuseMode::kSplit, bool QrSmem = false>
__device__ __forceinline__ void ov_saw_regq_hottail_scan(
    const float* __restrict__ query, const uint8_t* __restrict__ kc,
    const uint16_t* __restrict__ ks, const uint8_t* __restrict__ vc,
    const uint16_t* __restrict__ vs,
    const uint16_t* __restrict__ hot_k, const uint16_t* __restrict__ hot_v,
    float* __restrict__ rec, int kv_heads,
    int64_t pos, int room, int delta, float scale, int splits, int stride, int kh, int split,
    int64_t sel_cold_end = 0, const int32_t* __restrict__ sel_ids = nullptr,
    float* __restrict__ out = nullptr, uint32_t* __restrict__ done_cnt = nullptr,
    int slot = 0) {
#if defined(__MUSA_BUILD__)
    constexpr int Tile = 16;
    constexpr int HotTile = 4;
#else
    constexpr int Tile = 32;
    constexpr int HotTile = 8;
#endif
    alignas(16) __shared__ union {
        uint4 sk[Tile][8];
        struct {
            float fac[2][kMusaQsaFuseMaxSplits];
            float denom[2];
        } fuse;
    } smem_u;
    static_assert(sizeof(smem_u.sk) >= sizeof(smem_u.fuse),
                  "smem_u.sk must cover fused merge scratch without growing SMEM");
    __shared__ float sks[Tile][2];
    __shared__ float weights[Tile][9];
    __shared__ float shrink[8];
    __shared__ uint8_t valid[HotTile];
    alignas(16) __shared__ float sq[QrSmem ? 8 : 1][QrSmem ? 256 : 1];
    __shared__ int s_is_last;

    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
    int begin = 0, end = 0;

    if constexpr (!Selected) {
        if (begin >= end) {
            if constexpr (Mode == QsaFuseMode::kDirectSplit1) {
                const float2 z2 = make_float2(0.0f, 0.0f);
                for (int hh = 0; hh < 8; ++hh) {
                    reinterpret_cast<float2*>(out + size_t(kh * 8 + hh) * 256u)[tid] = z2;
                }
                return;
            } else {
                if (tid < 8) {
                    float* hdr = ov_saw_record(rec, kh, tid, stride, split);
                    hdr[0] = -INFINITY;
                    hdr[1] = 0.0f;
                }
                if constexpr (Mode == QsaFuseMode::kSplit) return;
                if (!done_cnt) return;
            }
        }
    }

    if (Selected || begin < end) {
        float acc[8][2]{};
        float top[2]{-INFINITY, -INFINITY}, sum[2]{};
        if constexpr (Mode == QsaFuseMode::kDirectSplit1) {
            if (lane == 0) {
                for (int j = 0; j < 2; ++j) shrink[wave * 2 + j] = sum[j];
            }
            __syncthreads();
            float (*smem_v)[256] = reinterpret_cast<float (*)[256]>(smem_u.sk);
            const int hid = tid >> 6;
            const int group = (tid >> 5) & 1;
            for (int hb = 0; hb < 8; hb += 2) {
                float x[4]{};
                ov_saw_wht128_store(x, 1.0f, out, kh * 8 + hb + hid, group, lane);
            }
            return;
        }
        if (lane == 0) {
            for (int j = 0; j < 2; ++j) {
                float* hdr = ov_saw_record(rec, kh, wave * 2 + j, stride, split);
                hdr[0] = top[j];
                hdr[1] = sum[j];
            }
        }
        for (int hh = 0; hh < 8; ++hh) {
            reinterpret_cast<float2*>(ov_saw_record(rec, kh, hh, stride, split) + 2)[tid] =
                make_float2(acc[hh][0], acc[hh][1]);
        }
    }

    if constexpr (Mode == QsaFuseMode::kFusedMulti) {
#if defined(__MUSACC__)
        __musa_barrier_slc();
#else
        __threadfence();
#endif
        __syncthreads();
        if (tid == 0) {
            const uint32_t prev = atomicAdd(&done_cnt[slot * kMusaQsaDoneStride], 1u);
            s_is_last = (prev + 1u == static_cast<uint32_t>(splits)) ? 1 : 0;
        }
        __syncthreads();
        if (!s_is_last) return;
        if (tid == 0) {
            done_cnt[slot * kMusaQsaDoneStride] = 0u;
        }
#if defined(__MUSACC__)
        __musa_barrier_slc();
#else
        __threadfence();
#endif
        __syncthreads();
        const int hid = tid >> 6, group = (tid >> 5) & 1;
        for (int hb = 0; hb < 8; hb += 2) {
            const int head = kh * 8 + hb + hid;
            const float* vrec = rec + size_t(head) * size_t(stride);
            smem_u.fuse.denom[hid] = 1.0f;
            float x[4]{};
            ov_saw_wht128_store(x, smem_u.fuse.denom[hid], out, head, group, lane);
        }
    }
}

template<QsaFuseMode Mode = QsaFuseMode::kSplit, bool QrSmem = false>
__global__ void __launch_bounds__(128, 5) ov_saw_skinny_hot(
    const float* query, const uint8_t* kc, const uint16_t* ks, const uint8_t* vc,
    const uint16_t* vs, const uint16_t* hot_k, const uint16_t* hot_v,
    float* rec, int kv_heads, int64_t pos, const long long* at,
    int room, int delta, float scale, int splits, int stride,
    float* out = nullptr, uint32_t* done_cnt = nullptr) {
    const int kh = int(blockIdx.x);
    ov_saw_regq_hottail_scan<false, Mode, QrSmem>(
        query, kc, ks, vc, vs, hot_k, hot_v, rec, kv_heads,
        at ? *at : pos, room, delta, scale, splits, stride, kh, int(blockIdx.y),
        0, nullptr, out, done_cnt, kh);
}

template<QsaFuseMode Mode = QsaFuseMode::kSplit, bool QrSmem = false>
__global__ void __launch_bounds__(128, 5) ov_saw_skinny_window_hot(
    const float* query, const uint8_t* kc, const uint16_t* ks, const uint8_t* vc,
    const uint16_t* vs, const uint16_t* hot_k, const uint16_t* hot_v,
    float* rec, int heads, int kv_heads, int64_t pos, const long long* at,
    int room, int first, int tokens, bool whole, float scale, int splits, int stride,
    float* out = nullptr, uint32_t* done_cnt = nullptr) {
    const int t = int(blockIdx.z);
    if (t >= tokens) return;
    const int kh = int(blockIdx.x);
    ov_saw_regq_hottail_scan<false, Mode, QrSmem>(
        query, kc, ks, vc, vs, hot_k, hot_v, rec, kv_heads,
        at ? *at : pos, room, 1, scale, splits, stride, kh, int(blockIdx.y),
        0, nullptr, out, done_cnt, t * kv_heads + kh);
}

__global__ void __launch_bounds__(128, 5) ov_saw_selected_hot(
    const float* query, const uint8_t* kc, const uint16_t* ks, const uint8_t* vc,
    const uint16_t* vs, const uint16_t* hot_k, const uint16_t* hot_v,
    const int32_t* ids, const int32_t* counts, int capacity,
    int64_t total_pos, int total_rows, const long long* at,
    float* rec, int heads, int kv_heads, int first_tok,
    int splits, int stride, float scale) {
    ov_saw_regq_hottail_scan<true>(
        query, kc, ks, vc, vs, hot_k, hot_v, rec, kv_heads,
        0, 1, 1, scale, splits, stride, blockIdx.x, blockIdx.y, 0, ids);
}

static inline bool ov_musa_qsa_fuse_merge_enabled() {
    static const bool enabled = []() noexcept -> bool {
        const char* v = std::getenv("HERD_MUSA_QSA_FUSE_MERGE");
        return v && v[0] == '1';
    }();
    return enabled;
}

static void ov_launch_saw4_hot_tail_musa(
    const float* query, const int8_t* k_codes, const uint16_t* k_scales,
    const uint8_t* v_blocks, const uint16_t* v_scales,
    const uint16_t* hot_k, const uint16_t* hot_v,
    float* output, int heads, int kv_heads,
    int64_t pos, int tokens, bool whole, float scale, void* stream,
    float* score, int score_stride,
    const long long* at, int max_keys, bool exact_saw) {
    const hipStream_t s = reinterpret_cast<hipStream_t>(stream);
    const auto* kc_u8 = reinterpret_cast<const uint8_t*>(k_codes);
    const int room = at ? max_keys : int(pos + tokens);
    const int bound = room;
    const bool fuse_on = ov_musa_qsa_fuse_merge_enabled();
    const bool qr_smem = ov_musa_qsa_qr_smem_enabled();
    if (tokens >= 2 && tokens <= 8) {
        const int skinny_splits = std::min({kSkinnySplits, (bound - 1) / 64 + 1,
                                            score_stride / (tokens * kRecord)});
        if (skinny_splits >= 1) {
            const int rec_stride = skinny_splits * kRecord;
            uint32_t* done_cnt = (fuse_on && skinny_splits >= 2 && skinny_splits <= kMusaQsaFuseMaxSplits)
                                     ? ov_musa_qsa_done_cnt(kv_heads * tokens, s)
                                     : nullptr;
            if (skinny_splits == 1) {
                if (qr_smem)
                    ov_saw_skinny_window_hot<QsaFuseMode::kDirectSplit1, true><<<dim3(kv_heads, 1, tokens), 128, 0, s>>>(
                        query, kc_u8, k_scales, v_blocks, v_scales, hot_k, hot_v, score,
                        heads, kv_heads, pos, at, room, 0, tokens, whole, scale, 1, rec_stride,
                        output, nullptr);
                else
                    ov_saw_skinny_window_hot<QsaFuseMode::kDirectSplit1, false><<<dim3(kv_heads, 1, tokens), 128, 0, s>>>(
                        query, kc_u8, k_scales, v_blocks, v_scales, hot_k, hot_v, score,
                        heads, kv_heads, pos, at, room, 0, tokens, whole, scale, 1, rec_stride,
                        output, nullptr);
            } else if (fuse_on && skinny_splits <= kMusaQsaFuseMaxSplits && done_cnt != nullptr) {
                if (qr_smem)
                    ov_saw_skinny_window_hot<QsaFuseMode::kFusedMulti, true><<<dim3(kv_heads, skinny_splits, tokens), 128, 0, s>>>(
                        query, kc_u8, k_scales, v_blocks, v_scales, hot_k, hot_v, score,
                        heads, kv_heads, pos, at, room, 0, tokens, whole, scale, skinny_splits, rec_stride,
                        output, done_cnt);
                else
                    ov_saw_skinny_window_hot<QsaFuseMode::kFusedMulti, false><<<dim3(kv_heads, skinny_splits, tokens), 128, 0, s>>>(
                        query, kc_u8, k_scales, v_blocks, v_scales, hot_k, hot_v, score,
                        heads, kv_heads, pos, at, room, 0, tokens, whole, scale, skinny_splits, rec_stride,
                        output, done_cnt);
            } else {
                if (qr_smem)
                    ov_saw_skinny_window_hot<QsaFuseMode::kSplit, true><<<dim3(kv_heads, skinny_splits, tokens), 128, 0, s>>>(
                        query, kc_u8, k_scales, v_blocks, v_scales, hot_k, hot_v, score,
                        heads, kv_heads, pos, at, room, 0, tokens, whole, scale, skinny_splits, rec_stride);
                else
                    ov_saw_skinny_window_hot<QsaFuseMode::kSplit, false><<<dim3(kv_heads, skinny_splits, tokens), 128, 0, s>>>(
                        query, kc_u8, k_scales, v_blocks, v_scales, hot_k, hot_v, score,
                        heads, kv_heads, pos, at, room, 0, tokens, whole, scale, skinny_splits, rec_stride);
                if (skinny_splits >= 8)
                    ov_saw_skinny_merge_window<4, 2><<<dim3(heads, tokens), 128, 0, s>>>(
                        score, output, heads, 0, rec_stride, skinny_splits);
                else
                    ov_saw_skinny_merge_window<1><<<dim3(heads, tokens), 64, 0, s>>>(
                        score, output, heads, 0, rec_stride, skinny_splits);
            }
            return;
        }
    }
    for (int t = 0; t < tokens; ++t) {
        const int skinny_splits = std::max(1, std::min({kSkinnySplits, (bound - 1) / 64 + 1,
                                                        score_stride / kRecord}));
        const int rec_stride = skinny_splits * kRecord;
        const size_t offset = size_t(t) * size_t(heads) * 256u;
        const int delta = whole ? tokens : (t + 1);
        uint32_t* done_cnt = (fuse_on && skinny_splits >= 2 && skinny_splits <= kMusaQsaFuseMaxSplits)
                                 ? ov_musa_qsa_done_cnt(kv_heads, s)
                                 : nullptr;
        if (skinny_splits == 1) {
            if (qr_smem)
                ov_saw_skinny_hot<QsaFuseMode::kDirectSplit1, true><<<dim3(kv_heads, 1), 128, 0, s>>>(
                    query + offset, kc_u8, k_scales, v_blocks, v_scales, hot_k, hot_v, score,
                    kv_heads, pos, at, room, delta, scale, 1, rec_stride,
                    output + offset, nullptr);
            else
                ov_saw_skinny_hot<QsaFuseMode::kDirectSplit1, false><<<dim3(kv_heads, 1), 128, 0, s>>>(
                    query + offset, kc_u8, k_scales, v_blocks, v_scales, hot_k, hot_v, score,
                    kv_heads, pos, at, room, delta, scale, 1, rec_stride,
                    output + offset, nullptr);
        } else if (fuse_on && skinny_splits <= kMusaQsaFuseMaxSplits && done_cnt != nullptr) {
            if (qr_smem)
                ov_saw_skinny_hot<QsaFuseMode::kFusedMulti, true><<<dim3(kv_heads, skinny_splits), 128, 0, s>>>(
                    query + offset, kc_u8, k_scales, v_blocks, v_scales, hot_k, hot_v, score,
                    kv_heads, pos, at, room, delta, scale, skinny_splits, rec_stride,
                    output + offset, done_cnt);
            else
                ov_saw_skinny_hot<QsaFuseMode::kFusedMulti, false><<<dim3(kv_heads, skinny_splits), 128, 0, s>>>(
                    query + offset, kc_u8, k_scales, v_blocks, v_scales, hot_k, hot_v, score,
                    kv_heads, pos, at, room, delta, scale, skinny_splits, rec_stride,
                    output + offset, done_cnt);
        } else {
            if (qr_smem)
                ov_saw_skinny_hot<QsaFuseMode::kSplit, true><<<dim3(kv_heads, skinny_splits), 128, 0, s>>>(
                    query + offset, kc_u8, k_scales, v_blocks, v_scales, hot_k, hot_v, score,
                    kv_heads, pos, at, room, delta, scale, skinny_splits, rec_stride);
            else
                ov_saw_skinny_hot<QsaFuseMode::kSplit, false><<<dim3(kv_heads, skinny_splits), 128, 0, s>>>(
                    query + offset, kc_u8, k_scales, v_blocks, v_scales, hot_k, hot_v, score,
                    kv_heads, pos, at, room, delta, scale, skinny_splits, rec_stride);
            if (skinny_splits >= 8)
                ov_saw_skinny_merge<4, 2><<<heads, 128, 0, s>>>(score, output + offset, rec_stride, skinny_splits);
            else
                ov_saw_skinny_merge<1><<<heads, 64, 0, s>>>(score, output + offset, rec_stride, skinny_splits);
        }
    }
}
#endif
"""

# Alternate naming style + early-return (non-else) empty-split style proving 0 FP
GOLDEN_STYLE_B = (
    GOLDEN_STYLE_A.replace("QsaFuseMode", "SawHotMode")
    .replace("kSplit", "SplitOnly")
    .replace("kDirectSplit1", "DirectSingle")
    .replace("kFusedMulti", "FusedArrive")
    .replace(
        "                return;\n            } else {\n",
        "                return;\n            }\n",
    )
    .replace(
        "                if constexpr (Mode == SawHotMode::SplitOnly) return;\n                if (!done_cnt) return;\n            }\n        }",
        "                if constexpr (Mode != SawHotMode::FusedArrive) return;\n                else { if (!done_cnt) return; }\n        }",
    )
)


def _flatten_errs(res: dict[str, list[str]]) -> list[str]:
    return [e for k in ("R1", "R2", "R3", "R4") for e in res[k]]


def run_meta_qa_mutations() -> int:
    # 0-FP check on two distinct faithful golden implementations
    for gname, gsrc in [("GOLDEN_STYLE_A", GOLDEN_STYLE_A), ("GOLDEN_STYLE_B", GOLDEN_STYLE_B)]:
        errs = _flatten_errs(audit_source(gsrc))
        assert not errs, f"Meta-QA FALSE POSITIVE on {gname}: {errs}"

    # 13 single-point adversarial mutations (every one MUST be killed by the expected rule!)
    mutations: list[tuple[str, str, Callable[[str], str]]] = [
        (
            "M01_bool_fused_legacy",
            "R1",
            lambda s: s.replace("QsaFuseMode Mode = QsaFuseMode::kSplit", "bool Fused = false"),
        ),
        (
            "M02_direct1_shares_fused_atomic_branch",
            "R2",
            lambda s: s.replace(
                "if constexpr (Mode == QsaFuseMode::kFusedMulti)",
                "if constexpr (Mode != QsaFuseMode::kSplit)",
            ),
        ),
        (
            "M03_dead_branch_atomic_inside_direct1",
            "R2",
            lambda s: s.replace(
                "ov_saw_wht128_store(x, 1.0f, out, kh * 8 + hb + hid, group, lane);",
                "if (splits > 999) atomicAdd(&done_cnt[0], 1u);\n"
                "ov_saw_wht128_store(x, 1.0f, out, kh * 8 + hb + hid, group, lane);",
            ),
        ),
        (
            "M04_slc_barrier_inside_direct1",
            "R2",
            lambda s: s.replace(
                "ov_saw_wht128_store(x, 1.0f, out, kh * 8 + hb + hid, group, lane);",
                "__musa_barrier_slc();\n"
                "ov_saw_wht128_store(x, 1.0f, out, kh * 8 + hb + hid, group, lane);",
            ),
        ),
        (
            "M05_runtime_splits1_left_in_fused_multi",
            "R2",
            lambda s: s.replace(
                "const int hid = tid >> 6, group = (tid >> 5) & 1;",
                "if (splits == 1) return;\nconst int hid = tid >> 6, group = (tid >> 5) & 1;",
            ),
        ),
        (
            "M06_forgot_window_branch_split1",
            "R3",
            lambda s: s.replace(
                "ov_saw_skinny_window_hot<QsaFuseMode::kDirectSplit1, false>",
                "ov_saw_skinny_window_hot<QsaFuseMode::kFusedMulti, false>",
            ),
        ),
        (
            "M07_forgot_single_branch_split1",
            "R3",
            lambda s: s.replace(
                "ov_saw_skinny_hot<QsaFuseMode::kDirectSplit1, false>",
                "ov_saw_skinny_hot<QsaFuseMode::kFusedMulti, false>",
            ),
        ),
        (
            "M08_done_cnt_alloc_on_split1",
            "R3",
            lambda s: s.replace(
                "(fuse_on && skinny_splits >= 2 && skinny_splits <= kMusaQsaFuseMaxSplits)",
                "(fuse_on && skinny_splits <= kMusaQsaFuseMaxSplits)",
                1,
            ),
        ),
        (
            "M09_fuse_merge_default_on",
            "R3",
            lambda s: s.replace("return v && v[0] == '1';", "return !(v && v[0] == '0');"),
        ),
        (
            "M10_direct1_launches_merge_kernel",
            "R3",
            lambda s: s.replace(
                "output + offset, nullptr);\n        } else if",
                "output + offset, nullptr);\n"
                "            ov_saw_skinny_merge<1><<<heads, 64, 0, s>>>(score, output + offset, rec_stride, 1);\n"
                "        } else if",
            ),
        ),
        (
            "M11_smem_exceeds_3kb_cliff",
            "R4",
            lambda s: s.replace("constexpr int Tile = 16;", "constexpr int Tile = 32;"),
        ),
        (
            "M12_tid0_only_slc_barrier",
            "R2",
            lambda s: s.replace(
                "__musa_barrier_slc();\n#else\n        __threadfence();\n#endif\n        __syncthreads();\n        if (tid == 0) {\n            const uint32_t prev",
                "__syncthreads();\n        if (tid == 0) {\n            __musa_barrier_slc();\n            const uint32_t prev",
            ),
        ),
        (
            "M13_wrapper_drops_mode_forward",
            "R1",
            lambda s: s.replace(
                "ov_saw_regq_hottail_scan<false, Mode, QrSmem>(\n        query, kc, ks, vc, vs, hot_k, hot_v, rec, kv_heads,\n        at ? *at : pos, room, 1,",
                "ov_saw_regq_hottail_scan<false, QsaFuseMode::kSplit, QrSmem>(\n        query, kc, ks, vc, vs, hot_k, hot_v, rec, kv_heads,\n        at ? *at : pos, room, 1,",
            ),
        ),
        (
            "M14_direct1_empty_falls_through_to_record",
            "R2",
            lambda s: s.replace(
                "                    reinterpret_cast<float2*>(out + size_t(kh * 8 + hh) * 256u)[tid] = z2;\n                }\n                return;\n            } else {",
                "                    reinterpret_cast<float2*>(out + size_t(kh * 8 + hh) * 256u)[tid] = z2;\n                }\n            }\n            {",
            ),
        ),
        (
            "M15_done_cnt_called_inside_split1_branch",
            "R3",
            lambda s: s.replace(
                "            if (skinny_splits == 1) {\n",
                "            if (skinny_splits == 1) {\n                (void)ov_musa_qsa_done_cnt(kv_heads * tokens, s);\n",
                1,
            ),
        ),
    ]

    for mname, expected_rule, mutator in mutations:
        mutated = mutator(GOLDEN_STYLE_A)
        assert mutated != GOLDEN_STYLE_A, f"Meta-QA mutation `{mname}` was a no-op!"
        res = audit_source(mutated)
        assert res[expected_rule], (
            f"Meta-QA ESCAPED mutation `{mname}`: expected failure in {expected_rule}, got {res}"
        )
    return len(mutations)


# ============================================================================
# Pytest Entry Points & Standalone Runner
# ============================================================================

def test_cct_3mode_state_machine_and_parity() -> None:
    run_cct_and_numerical_parity()


def test_meta_qa_mutations() -> None:
    run_meta_qa_mutations()


def test_live_repo_attention_overhaul_m4a_contract() -> None:
    src = ATTN_HIP.read_text(encoding="utf-8")
    res = audit_source(src)
    errs = _flatten_errs(res)
    assert not errs, "Live attention_overhaul.hip failed M4-A contract:\n  - " + "\n  - ".join(errs)


def main() -> int:
    run_cct_and_numerical_parity()
    print(f"PASS: R5 {len(CCT_DISPATCH_TABLE)}/{len(CCT_DISPATCH_TABLE)} Algorithm-G CCT rows + 3-mode numerical & multi-replay parity")

    n_mut = run_meta_qa_mutations()
    print(f"PASS: R6 Meta-QA self-check (2 golden styles 0 FP, {n_mut}/{n_mut} adversarial mutations killed)")

    src = ATTN_HIP.read_text(encoding="utf-8")
    res = audit_source(src)
    print("\n=== Wave M4 Slice A (QSA splits==1 3-State Zero-Atomic) Live Repo Audit ===")
    failed = 0
    for rule in ("R1", "R2", "R3", "R4"):
        if res[rule]:
            failed += 1
            print(f"[FAIL] {rule}")
            for msg in res[rule]:
                print(f"       - {msg}")
        else:
            print(f"[PASS] {rule}")
    if failed:
        print(f"\nSUMMARY: RED ({4 - failed}/4 live rules passing, {failed} failing)")
        return 1
    print("\nSUMMARY: GREEN (6/6 rules R1..R6 passing)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
