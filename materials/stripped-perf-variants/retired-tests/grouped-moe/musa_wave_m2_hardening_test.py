#!/usr/bin/env python3
"""
Wave M2 Adversarial TDD RED & Constrained Combinatorial Test (CCT) Suite:
  Hardening #1: Unconditional `~Engine()` (`_ZN6strata4poly6EngineD2Ev`) teardown seam
                in `features/grouped-moe/src/seams.cpp` + full idempotency & chain-order safety
                when paired with `turboquant-kv` (or standalone native Q8_0 with HERD_TQ_KV unset).
  Hardening #2: O-13 `prime_chunk <= 2` cap in `musa_sym_pp_bgen_mtp_tiktok()` eliminating
                2-slot `off & 1` host-staging parity collisions when `wlogits_rows_ >= 3` and `N >= 3`.

Zero-dependency standalone runner (compatible with pytest and direct python3 execution):
    PYTHONDONTWRITEBYTECODE=1 python3 features/grouped-moe/tests/musa_wave_m2_hardening_test.py

Ordered Requirement Vector (N=12 -> physically meaningful subsets of 2^N, error-prone first):
  R1  `_ZN6strata4poly6EngineD2Ev` seam, wrapper, and original pointer live inside
      `#if defined(__MUSA_BUILD__)` in `features/grouped-moe/src/seams.cpp`.
  R2  `register_seams()` registers `_ZN6strata4poly6EngineD2Ev` under a unique `"grouped-moe.*"`
      name (NOT `D1Ev`), independent of `HERD_TQ_KV` or `turboquant-kv` selection.
  R3  The destroy wrapper calls `herd_musa_pre_engine_destroy(e)` strictly BEFORE forwarding to
      `original_*(e)` (never skipped, never inverted, null-safe).
  R4  `herd_musa_pre_engine_destroy(e)` is 100% idempotent under repeated calls on the same
      `Engine*`: `if (!e) return`, persistent `s_sym_pp_ever_active`, null-guarded stream syncs,
      `e->graphs_.clear()` after destroy, `g_draft_slots` nulling (`dev_slots=nullptr`,
      `eng=nullptr`), `prev_dev` restoration, and idempotent `sym_cleanup_all` /
      `herd_musa_free_prefill_scratches`.
  R5  Hook-chain order safety across ALL combinations (`grouped-moe` alone with `HERD_TQ_KV` unset,
      `grouped-moe -> turboquant-kv -> ~Engine()`, `turboquant-kv -> grouped-moe -> ~Engine()`),
      including recursive `e0 -> e1` dual-GPU teardown (`e1->st_` MUST still be nulled after
      `e0` tears down `sym_rt.ready`!).
  R6  `turboquant-kv` absence (`HERD_TQ_KV` unset / `none`, 0 seams mounted) still triggers
      `herd_musa_pre_engine_destroy` on both `e0` and `e1` without `rc=-6` or GPU1 VRAM leak.
  R7  In `musa_sym_pp_bgen_mtp_tiktok()`, `prime_chunk` semantically evaluates to:
      `1` for `wlogits_rows_ <= 1`, and `2` for all `wlogits_rows_ >= 2` (catches unpatched
      `max(1, wlogits_rows_)`, typo `max(2, ...)`, missing lower bound `min(2, ...)`, hardcoded
      `2`, and `min(3, ...)`).
  R8  Prime loop advances by `base += prime_chunk`, clamps `end = std::min(N, base + prime_chunk)`,
      syncs `st1` once per non-empty chunk before harvesting `h_picks_[off]`, and ensures every
      in-flight `(dst_off, host_slot, at_slot)` within an unsynchronized chunk is collision-free.
  R9  Partial-skip (`dr_ok[idx] == 0`) & all-skip chunks never read stale `h_picks_[off]` and
      never skip `cudaStreamSynchronize(st1)` when any slot in the chunk launched.
  R10 `sym_pp_draft_step_fused_argmax` uses 2-slot `at_slot = host_slot & 1` staging, matching
      the `prime_chunk <= 2` invariant.
  R11 Preserved `musa_sym_pp_bgen_mtp_tiktok` entry guards (`N < 2`, `e1->wlogits_rows_ < 3`,
      dynamic `std::vector<TikMtpSlot>`).
  R12 Table-driven CCT matrices (Teardown 12-row + Prime 14-row + exhaustive 240-pair sweep
      `N in 2..16 x wlogits_rows in 1..16` + explicit pre-fix `N=4, wlogits_rows=3` collision
      counterexample + 14-case Meta-QA mutation self-audit).
"""

from __future__ import annotations

import dataclasses
import pathlib
import re
import sys
import unittest
from typing import Callable, Dict, List, Optional, Sequence, Set, Tuple

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
SEAMS_CPP = REPO_ROOT / "features" / "grouped-moe" / "src" / "seams.cpp"
TQ_SEAMS_CUDA_CPP = REPO_ROOT / "features" / "turboquant-kv" / "src" / "seams_cuda.cpp"
SYM_PP_HIP = REPO_ROOT / "features" / "grouped-moe" / "src" / "musa_sym_pp.hip"
PREFILL_HIP = REPO_ROOT / "features" / "grouped-moe" / "src" / "prefill.hip"

ENGINE_DTOR_SYMBOL = "_ZN6strata4poly6EngineD2Ev"


# =============================================================================
# 1. Comment-Safe C++ Parsing, Preprocessor Guard Tracking & Expression Eval
# =============================================================================

def strip_comments(src: str) -> str:
    """Strip C/C++ line and block comments while preserving string literals and newlines."""
    out: List[str] = []
    i, n = 0, len(src)
    while i < n:
        c = src[i]
        if c in ('"', "'"):
            q = c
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
                if ch == q:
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
            i = min(n, i + 2)
            continue
        out.append(c)
        i += 1
    return "".join(out)


def extract_brace_block(src: str, open_pos: int) -> str:
    """Return balanced `{ ... }` block starting at open_pos, ignoring strings/chars."""
    if open_pos < 0 or open_pos >= len(src) or src[open_pos] != "{":
        raise ValueError(f"Expected '{{' at offset {open_pos}")
    depth = 0
    i, n = open_pos, len(src)
    while i < n:
        c = src[i]
        if c in ('"', "'"):
            q = c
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
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                return src[open_pos : i + 1]
        i += 1
    raise ValueError(f"Unbalanced braces starting at offset {open_pos}")


def extract_paren_end(src: str, open_pos: int) -> int:
    """Return index of matching `)` for `(` at open_pos, respecting nested parens and strings."""
    if open_pos < 0 or open_pos >= len(src) or src[open_pos] != "(":
        raise ValueError(f"Expected '(' at offset {open_pos}")
    depth = 0
    i, n = open_pos, len(src)
    while i < n:
        c = src[i]
        if c in ('"', "'"):
            q = c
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
        if c == "(":
            depth += 1
        elif c == ")":
            depth -= 1
            if depth == 0:
                return i
        i += 1
    raise ValueError(f"Unbalanced parentheses starting at offset {open_pos}")


def extract_function_body(code: str, signature_regex: str) -> Tuple[str, int]:
    """Locate a C++ function definition by signature prefix regex (handles nested parens like fn-ptrs)."""
    for m in re.finditer(signature_regex, code, re.MULTILINE | re.DOTALL):
        paren_pos = code.find("(", m.start())
        if paren_pos < 0 or paren_pos > m.end() + 4:
            continue
        close_pos = extract_paren_end(code, paren_pos)
        # Skip optional qualifiers (`const`, `noexcept`, `override`, attributes) up to `{` or `;`
        j = close_pos + 1
        n = len(code)
        while j < n and code[j] not in "{;":
            j += 1
        if j < n and code[j] == "{":
            return extract_brace_block(code, j), m.start()
    raise AssertionError(f"Function definition not found: {signature_regex}")


def active_pp_stack_at(code: str, offset: int) -> List[str]:
    """Track `#if/#ifdef/#ifndef/#elif/#else/#endif` directive stack active at `offset`."""
    stack: List[str] = []
    pos = 0
    for line in code[:offset].splitlines(keepends=True):
        s = line.strip()
        if s.startswith("#"):
            if re.match(r"#\s*if\b", s) or re.match(r"#\s*ifdef\b", s) or re.match(r"#\s*ifndef\b", s):
                stack.append(s)
            elif re.match(r"#\s*elif\b", s):
                if stack:
                    stack[-1] = s
            elif re.match(r"#\s*else\b", s):
                if stack:
                    stack[-1] = f"ELSE({stack[-1]})"
            elif re.match(r"#\s*endif\b", s):
                if stack:
                    stack.pop()
        pos += len(line)
    return stack


def is_under_musa_guard(stack: Sequence[str]) -> bool:
    """Return True iff the active preprocessor stack requires `__MUSA_BUILD__`."""
    for item in stack:
        if item.startswith("ELSE("):
            continue
        if "__MUSA_BUILD__" in item and not re.search(r"!\s*defined\s*\(\s*__MUSA_BUILD__\s*\)", item) and not re.match(r"#\s*ifndef\s+__MUSA_BUILD__\b", item):
            return True
    return False


def eval_cpp_int_expr(expr: str, env_vars: Dict[str, int]) -> int:
    """Safely evaluate a restricted C++ integer expression (`std::min/max/clamp`, ternary, arithmetic)."""
    s = expr.strip()
    # Normalize `std::min<int>`, `std::max<int>`, `std::clamp<int>`, `static_cast<int>(...)`
    s = re.sub(r"\bstatic_cast\s*<[^>]+>\s*\(", "int(", s)
    s = re.sub(r"\bstd::min\s*(?:<[^>]+>)?\s*\(", "_cmin(", s)
    s = re.sub(r"\bstd::max\s*(?:<[^>]+>)?\s*\(", "_cmax(", s)
    s = re.sub(r"\bstd::clamp\s*(?:<[^>]+>)?\s*\(", "_cclamp(", s)
    # Replace member arrows / identifiers
    for cpp_name, py_name in [
        ("e1->wlogits_rows_", "wlogits_rows"),
        ("e1.wlogits_rows_", "wlogits_rows"),
        ("wlogits_rows_", "wlogits_rows"),
        ("e1->rows_", "e1_rows"),
    ]:
        s = s.replace(cpp_name, py_name)
    # Support simple C++ ternary `cond ? a : b` (single-level or nested via right-associative transform)
    while "?" in s and ":" in s:
        m = re.search(r"([^?:()]+)\?\s*([^?:()]+):\s*([^?:()]+)", s)
        if not m:
            break
        s = s[: m.start()] + f"({m.group(2).strip()} if ({m.group(1).strip()}) else {m.group(3).strip()})" + s[m.end() :]
    # Disallow any unexpected tokens / dunders
    if "__" in s or ";" in s or "import" in s:
        raise ValueError(f"Unsupported C++ expression for safe eval: {expr!r}")

    def _cmin(*args: int) -> int:
        return min(args)

    def _cmax(*args: int) -> int:
        return max(args)

    def _cclamp(v: int, lo: int, hi: int) -> int:
        return max(lo, min(hi, v))

    ns: Dict[str, object] = {
        "__builtins__": {},
        "int": int,
        "_cmin": _cmin,
        "_cmax": _cmax,
        "_cclamp": _cclamp,
    }
    ns.update(env_vars)
    val = eval(s, ns, {})  # noqa: S307 (restricted namespace, no builtins)
    if not isinstance(val, int):
        raise TypeError(f"Expression {expr!r} evaluated to non-int {val!r}")
    return val


# =============================================================================
# 2. Structural Auditors (reused by both real source tests and Meta-QA mutants)
# =============================================================================

@dataclasses.dataclass(frozen=True)
class DestroySeamAuditResult:
    seam_name: str
    wrapper_name: str
    original_var: str
    under_musa_guard: bool
    wrapper_under_musa_guard: bool
    pre_before_orig: bool
    forwards_to_orig: bool
    has_null_guard: bool
    idempotent_pre_destroy: bool
    errors: Tuple[str, ...]


def audit_grouped_moe_engine_destroy_source(raw_seams_cpp: str) -> DestroySeamAuditResult:
    """Audit `features/grouped-moe/src/seams.cpp` for unconditional MUSA `~Engine()` seam + idempotency."""
    code = strip_comments(raw_seams_cpp)
    errors: List[str] = []

    reg_body, reg_start = extract_function_body(code, r"\bint\s+register_seams\s*\(\s*\)")

    # Reject wrong destructor mangling (D1Ev complete-object vs D2Ev base-object used by turboquant-kv/upstream)
    if "_ZN6strata4poly6EngineD1Ev" in reg_body and ENGINE_DTOR_SYMBOL not in reg_body:
        errors.append("Registered EngineD1Ev instead of EngineD2Ev (_ZN6strata4poly6EngineD2Ev)")

    # Parse seam table entry matching ENGINE_DTOR_SYMBOL
    entry_re = re.compile(
        r'\{\s*"' + re.escape(ENGINE_DTOR_SYMBOL) + r'"\s*,\s*"([^"]+)"\s*,\s*'
        r'(?:herd::raw\s*\(\s*&?([A-Za-z_][A-Za-z0-9_]*)\s*\)|reinterpret_cast<void\*>\s*\(\s*&?([A-Za-z_][A-Za-z0-9_]*)\s*\))\s*,\s*'
        r'reinterpret_cast<void\*\*>\s*\(\s*&([A-Za-z_][A-Za-z0-9_]*)\s*\)'
        r'([^}]*)\}',
        re.DOTALL,
    )
    m = entry_re.search(reg_body)
    if not m:
        errors.append(f"register_seams() missing {ENGINE_DTOR_SYMBOL} seam entry")
        return DestroySeamAuditResult(
            seam_name="",
            wrapper_name="",
            original_var="",
            under_musa_guard=False,
            wrapper_under_musa_guard=False,
            pre_before_orig=False,
            forwards_to_orig=False,
            has_null_guard=False,
            idempotent_pre_destroy=False,
            errors=tuple(errors),
        )

    seam_name = m.group(1)
    wrapper_name = m.group(2) or m.group(3) or ""
    original_var = m.group(4)

    if not seam_name.startswith("grouped-moe."):
        errors.append(f"Seam name {seam_name!r} must be owned by 'grouped-moe.*'")

    # Check duplicate seam names in register_seams()
    all_names = re.findall(r'\{\s*"_Z[^"]+"\s*,\s*"([^"]+)"', reg_body)
    if all_names.count(seam_name) != 1:
        errors.append(f"Duplicate seam name {seam_name!r} in register_seams()")

    # Check `#if defined(__MUSA_BUILD__)` guard at seam entry inside seams.cpp
    reg_brace = code.find("{", reg_start)
    entry_abs_pos = reg_brace + m.start()
    pp_stack = active_pp_stack_at(code, entry_abs_pos)
    under_musa_guard = is_under_musa_guard(pp_stack)
    if not under_musa_guard:
        errors.append(f"{ENGINE_DTOR_SYMBOL} seam entry is NOT inside #if defined(__MUSA_BUILD__)")

    # Verify seam entry does NOT depend on HERD_TQ_KV or turboquant-kv
    surrounding_reg = reg_body[max(0, m.start() - 200) : min(len(reg_body), m.end() + 120)]
    if "HERD_TQ_KV" in surrounding_reg or "turboquant" in surrounding_reg.lower():
        errors.append("EngineD2Ev registration must be unconditional (must not gate on HERD_TQ_KV/turboquant)")

    # Locate wrapper function body
    wrap_re = rf"\bvoid\s+{re.escape(wrapper_name)}\s*\(\s*(?:strata::poly::)?Engine\s*\*\s*([A-Za-z_][A-Za-z0-9_]*)\s*\)"
    try:
        wrap_body, wrap_pos = extract_function_body(code, wrap_re)
    except AssertionError:
        errors.append(f"Destroy wrapper function `void {wrapper_name}(Engine* ...)` not found")
        return DestroySeamAuditResult(
            seam_name=seam_name,
            wrapper_name=wrapper_name,
            original_var=original_var,
            under_musa_guard=under_musa_guard,
            wrapper_under_musa_guard=False,
            pre_before_orig=False,
            forwards_to_orig=False,
            has_null_guard=False,
            idempotent_pre_destroy=False,
            errors=tuple(errors),
        )

    wrap_param = re.search(wrap_re, code[wrap_pos : wrap_pos + 200]).group(1)
    wrap_pp = active_pp_stack_at(code, wrap_pos)
    wrapper_under_musa_guard = is_under_musa_guard(wrap_pp)
    if not wrapper_under_musa_guard:
        errors.append(f"Wrapper `{wrapper_name}` is NOT inside #if defined(__MUSA_BUILD__)")

    # Verify original_var is declared as a function pointer accepting Engine*
    orig_decl_re = rf"\b(?:void\s*\(\s*\*\s*{re.escape(original_var)}\s*\)\s*\(\s*(?:strata::poly::)?Engine\s*\*\s*\)|[A-Za-z_][A-Za-z0-9_]*\s+{re.escape(original_var)}\s*=)"
    if not re.search(orig_decl_re, code):
        errors.append(f"Original pointer `{original_var}` declaration not found")

    # Check call ordering inside wrapper: herd_musa_pre_engine_destroy(e) MUST precede original_var(e)
    pre_m = re.search(rf"\bherd_musa_pre_engine_destroy\s*\(\s*{re.escape(wrap_param)}\s*\)", wrap_body)
    orig_m = re.search(rf"\b{re.escape(original_var)}\s*\(\s*{re.escape(wrap_param)}\s*\)", wrap_body)
    forwards_to_orig = orig_m is not None
    pre_before_orig = (pre_m is not None and orig_m is not None and pre_m.start() < orig_m.start())
    if not pre_m:
        errors.append(f"Wrapper `{wrapper_name}` does not call herd_musa_pre_engine_destroy({wrap_param})")
    if not orig_m:
        errors.append(f"Wrapper `{wrapper_name}` does not forward to {original_var}({wrap_param})")
    elif pre_m and pre_m.start() >= orig_m.start():
        errors.append(
            f"Wrapper `{wrapper_name}` calls {original_var} BEFORE herd_musa_pre_engine_destroy "
            "(will trigger GPU1 720 MiB BO leak and cudaStreamDestroy SIGABRT)"
        )

    # Check wrapper doesn't dereference e before pre_destroy's null check, or guards e explicitly
    # (Calling herd_musa_pre_engine_destroy(e) directly is null-safe iff pre_destroy checks `if (!e) return;`)
    deref_before_pre = (
        re.search(rf"\b{re.escape(wrap_param)}\s*->", wrap_body[: pre_m.start()]) is not None
        if pre_m
        else False
    )
    has_wrap_null_check = bool(
        re.search(rf"\bif\s*\(\s*!{re.escape(wrap_param)}\s*\)", wrap_body)
        or re.search(rf"\bif\s*\(\s*{re.escape(wrap_param)}\s*\)", wrap_body)
    )

    # Audit herd_musa_pre_engine_destroy() itself for full double-call idempotency & e0->e1 safety
    pre_body, _ = extract_function_body(
        code,
        r"\bvoid\s+herd_musa_pre_engine_destroy\s*\(",
    )
    pre_errors: List[str] = []
    has_pre_null_guard = bool(re.search(r"\bif\s*\(\s*!e\s*\)\s*return\s*;", pre_body))
    if not has_pre_null_guard:
        pre_errors.append("herd_musa_pre_engine_destroy missing `if (!e) return;` null guard")
    if deref_before_pre and not has_wrap_null_check:
        errors.append(f"Wrapper `{wrapper_name}` dereferences `{wrap_param}->` without null guard")

    # Persistent s_sym_pp_ever_active must survive across e0 -> e1 teardown (after sym_cleanup_all resets ready=false!)
    if "s_sym_pp_ever_active" not in pre_body:
        pre_errors.append("herd_musa_pre_engine_destroy missing persistent `s_sym_pp_ever_active` flag")
    if not re.search(r"if\s*\([^)]*s_sym_pp_ever_active\.load\([^)]*\)[^)]*\)\s*\{\s*e->st_\s*=\s*nullptr\s*;", pre_body, re.DOTALL):
        pre_errors.append("herd_musa_pre_engine_destroy must null `e->st_` gated on persistent `s_sym_pp_ever_active`")

    # Stream syncs must all be null-guarded so second call (after e->st_ = nullptr) never syncs invalid/null unexpectedly
    for st_field in ("swap_st_", "up_", "rs_", "st_"):
        if not re.search(rf"if\s*\(\s*e->{st_field}\s*\)\s*\(void\)cudaStreamSynchronize", pre_body):
            pre_errors.append(f"herd_musa_pre_engine_destroy missing null-guarded sync on e->{st_field}")

    # Graphs must be cleared after cudaGraphExecDestroy to prevent double-destroy on second call
    if "cudaGraphExecDestroy" not in pre_body or "e->graphs_.clear()" not in pre_body:
        pre_errors.append("herd_musa_pre_engine_destroy must destroy and clear e->graphs_ (prevent double-destroy)")
    else:
        if pre_body.find("cudaGraphExecDestroy") > pre_body.find("e->graphs_.clear()"):
            pre_errors.append("e->graphs_.clear() occurs before cudaGraphExecDestroy")

    # g_draft_slots must null dev_slots AND eng under lock to prevent double cudaFree on second call
    if not re.search(r"cudaFree\s*\(\s*g_draft_slots\[i\]\.dev_slots\s*\)", pre_body):
        pre_errors.append("herd_musa_pre_engine_destroy missing cudaFree(g_draft_slots[i].dev_slots)")
    if not re.search(r"g_draft_slots\[i\]\.dev_slots\s*=\s*nullptr\s*;", pre_body):
        pre_errors.append("herd_musa_pre_engine_destroy must null g_draft_slots[i].dev_slots (prevent double-free)")
    if not re.search(r"g_draft_slots\[i\]\.eng\s*=\s*nullptr\s*;", pre_body):
        pre_errors.append("herd_musa_pre_engine_destroy must null g_draft_slots[i].eng (prevent double-free)")

    # Must restore previous CUDA device
    if not re.search(r"cudaSetDevice\s*\(\s*prev_dev\s*\)", pre_body):
        pre_errors.append("herd_musa_pre_engine_destroy must restore prev_dev via cudaSetDevice(prev_dev)")

    errors.extend(pre_errors)
    return DestroySeamAuditResult(
        seam_name=seam_name,
        wrapper_name=wrapper_name,
        original_var=original_var,
        under_musa_guard=under_musa_guard,
        wrapper_under_musa_guard=wrapper_under_musa_guard,
        pre_before_orig=pre_before_orig,
        forwards_to_orig=forwards_to_orig,
        has_null_guard=has_pre_null_guard and (not deref_before_pre or has_wrap_null_check),
        idempotent_pre_destroy=(len(pre_errors) == 0),
        errors=tuple(errors),
    )


@dataclasses.dataclass(frozen=True)
class PrimeChunkAuditResult:
    prime_chunk_expr: str
    eval_table: Tuple[Tuple[int, int], ...]
    loop_step_ok: bool
    end_clamp_ok: bool
    sync_before_harvest_ok: bool
    entry_guards_ok: bool
    errors: Tuple[str, ...]


def audit_prime_chunk_source(raw_seams_cpp: str) -> PrimeChunkAuditResult:
    """Audit `musa_sym_pp_bgen_mtp_tiktok()` for `prime_chunk <= 2` cap & safe loop structure."""
    code = strip_comments(raw_seams_cpp)
    errors: List[str] = []

    fn_body, _ = extract_function_body(
        code,
        r"\bbool\s+musa_sym_pp_bgen_mtp_tiktok\s*\(",
    )

    # Check preserved entry guards (R11)
    entry_guards_ok = (
        re.search(r"\bN\s*<\s*2\b", fn_body) is not None
        and re.search(r"e1->wlogits_rows_\s*<\s*3\b", fn_body) is not None
        and re.search(r"e0\.wlogits_rows_\s*<\s*2\b", fn_body) is not None
        and re.search(r"std::vector\s*<\s*TikMtpSlot\s*>\s*S\s*\(", fn_body) is not None
    )
    if not entry_guards_ok:
        errors.append("musa_sym_pp_bgen_mtp_tiktok entry guards (N<2 / wlogits_rows_ / vector<TikMtpSlot>) broken")

    # Locate `const int prime_chunk = ...;`
    m_pc = re.search(r"\b(?:const\s+)?int\s+prime_chunk\s*=\s*([^;]+);", fn_body)
    if not m_pc:
        errors.append("prime_chunk declaration not found in musa_sym_pp_bgen_mtp_tiktok()")
        return PrimeChunkAuditResult(
            prime_chunk_expr="",
            eval_table=(),
            loop_step_ok=False,
            end_clamp_ok=False,
            sync_before_harvest_ok=False,
            entry_guards_ok=entry_guards_ok,
            errors=tuple(errors),
        )

    expr = m_pc.group(1).strip()
    probe_wlogits = (-1, 0, 1, 2, 3, 4, 8, 16, 64)
    eval_pairs: List[Tuple[int, int]] = []
    try:
        for wlr in probe_wlogits:
            val = eval_cpp_int_expr(expr, {"wlogits_rows": wlr})
            eval_pairs.append((wlr, val))
    except Exception as exc:
        errors.append(f"Failed to semantically evaluate prime_chunk expression {expr!r}: {exc}")
        return PrimeChunkAuditResult(
            prime_chunk_expr=expr,
            eval_table=(),
            loop_step_ok=False,
            end_clamp_ok=False,
            sync_before_harvest_ok=False,
            entry_guards_ok=entry_guards_ok,
            errors=tuple(errors),
        )

    # Verify exact mathematical specification for every wlogits_rows_ value:
    #   expected(wlr) = max(1, min(2, wlr))
    for wlr, val in eval_pairs:
        expected = max(1, min(2, wlr))
        if val <= 0:
            errors.append(f"prime_chunk={val} <= 0 for wlogits_rows_={wlr} (INFINITE LOOP in prime loop!)")
        elif val > 2:
            errors.append(
                f"prime_chunk={val} > 2 for wlogits_rows_={wlr} "
                "(COLLISION: off=0 and off=2 both map to host_slot `off & 1 == 0` in one unsynced batch!)"
            )
        elif wlr >= 1 and val > wlr:
            errors.append(
                f"prime_chunk={val} > wlogits_rows_={wlr} "
                "(OOB: hardcoded cap exceeds e1->h_picks_[wlogits_rows_] capacity!)"
            )
        elif val != expected:
            errors.append(f"prime_chunk={val} != expected {expected} for wlogits_rows_={wlr}")

    # Verify Prime loop structure after prime_chunk declaration
    tail = fn_body[m_pc.end() :]
    m_loop = re.search(
        r"for\s*\(\s*int\s+base\s*=\s*0\s*;\s*base\s*<\s*N\s*;\s*base\s*\+=\s*prime_chunk\s*\)\s*\{",
        tail,
    )
    loop_step_ok = m_loop is not None
    if not loop_step_ok:
        errors.append("Prime outer loop must iterate `for (int base = 0; base < N; base += prime_chunk)`")
        return PrimeChunkAuditResult(
            prime_chunk_expr=expr,
            eval_table=tuple(eval_pairs),
            loop_step_ok=False,
            end_clamp_ok=False,
            sync_before_harvest_ok=False,
            entry_guards_ok=entry_guards_ok,
            errors=tuple(errors),
        )

    loop_body = extract_brace_block(tail, m_loop.end() - 1)
    end_clamp_ok = bool(re.search(r"const\s+int\s+end\s*=\s*std::min\s*(?:<int>)?\s*\(\s*N\s*,\s*base\s*\+\s*prime_chunk\s*\)", loop_body))
    if not end_clamp_ok:
        errors.append("Prime loop missing `const int end = std::min(N, base + prime_chunk);` tail clamp")

    # Verify launch -> sync(if any_dr) -> harvest ordering inside each prime chunk
    pos_launch = loop_body.find("launch_draft_slot")
    pos_sync = loop_body.find("cudaStreamSynchronize(st1)")
    pos_harvest = loop_body.find("e1->h_picks_[off].token")
    sync_before_harvest_ok = (
        pos_launch >= 0
        and pos_sync > pos_launch
        and pos_harvest > pos_sync
        and "if (any_dr)" in loop_body
        and "dr_ok[size_t(idx)] ?" in loop_body
    )
    if not sync_before_harvest_ok:
        errors.append("Prime chunk must enforce launch_draft_slot -> if (any_dr) cudaStreamSynchronize(st1) -> dr_ok-gated harvest")

    # Check host_slot expression uses `off & 1` or `off` (both safe when prime_chunk <= 2, reject out-of-range)
    if not re.search(r"launch_draft_slot\s*\(\s*idx\s*,\s*off\s*,\s*(?:off\s*&\s*1|off)\s*,\s*nullptr\s*\)", loop_body):
        errors.append("Unexpected launch_draft_slot host_slot argument in prime loop")

    return PrimeChunkAuditResult(
        prime_chunk_expr=expr,
        eval_table=tuple(eval_pairs),
        loop_step_ok=loop_step_ok,
        end_clamp_ok=end_clamp_ok,
        sync_before_harvest_ok=sync_before_harvest_ok,
        entry_guards_ok=entry_guards_ok,
        errors=tuple(errors),
    )


# =============================================================================
# 3. Hardware/Runtime State-Machine Simulator #1: Dual-GPU ~Engine() Hook Chain
# =============================================================================

@dataclasses.dataclass
class SimEngine:
    name: str
    device: int
    st: Optional[int]
    swap_st: Optional[int]
    up_st: Optional[int]
    rs_st: Optional[int]
    graphs: List[int]
    dev_allocs: List[int]
    next_engine: Optional["SimEngine"] = None
    has_bh_state: bool = False
    has_hot_tail: bool = False
    hot_tail_freed: bool = False
    has_draft_slot: bool = True
    draft_slot_ptr: Optional[int] = 0xD000
    orig_dtor_calls: int = 0


@dataclasses.dataclass
class SimRuntimeState:
    cur_dev: int = 0
    sym_pp_ready: bool = False
    s_sym_pp_ever_active: bool = False
    sym_p2p_allocs_freed: int = 0
    prefill_scratches: Dict[int, Optional[int]] = dataclasses.field(default_factory=lambda: {0: 0xA000, 1: 0xA100})
    destroyed_graphs: Set[int] = dataclasses.field(default_factory=set)
    freed_ptrs: Set[int] = dataclasses.field(default_factory=set)
    violations: List[str] = dataclasses.field(default_factory=list)
    skip_p2p_st_destroy: bool = True
    # Optional fault-injection knobs (for mutation verification)
    bug_forget_ever_active: bool = False
    bug_forget_graphs_clear: bool = False
    bug_forget_draft_null: bool = False
    bug_pre_after_orig: bool = False
    bug_omit_gm_hook: bool = False


def sim_run_teardown(
    *,
    tq_active: bool,
    chain_order: str,  # "gm_only" | "gm_then_tq" | "tq_then_gm"
    sym_pp_active: bool,
    dual_gpu: bool,
    skip_p2p_st_destroy: bool,
    has_bh_state: bool,
    null_engine: bool,
    reentrant_pre_call: bool,
    initial_dev: int = 0,
    fault: Optional[str] = None,
) -> Tuple[Tuple[bool, bool, bool, bool, int, bool, bool, bool], List[str]]:
    """
    Simulate exact herd_patch.cpp hook chaining and MUSA 4.3 / mtgpu 5.2.0 teardown invariants.
    Returns compact observable signature:
      (sigabrt, vram_leak, double_free, double_graph_destroy, orig_dtor_total,
       dev_restored, e0_st_nulled, e1_st_nulled)
    plus list of exact violation tags.
    """
    rt = SimRuntimeState(
        cur_dev=initial_dev,
        sym_pp_ready=sym_pp_active,
        s_sym_pp_ever_active=False,
        skip_p2p_st_destroy=skip_p2p_st_destroy,
        bug_forget_ever_active=(fault == "forget_ever_active"),
        bug_forget_graphs_clear=(fault == "forget_graphs_clear"),
        bug_forget_draft_null=(fault == "forget_draft_null"),
        bug_pre_after_orig=(fault == "pre_after_orig"),
        bug_omit_gm_hook=(fault == "omit_gm_hook"),
    )

    e1 = (
        SimEngine(
            name="e1",
            device=1,
            st=0x5100,
            swap_st=0x5101,
            up_st=0x5102,
            rs_st=0x5103,
            graphs=[101, 102, 103],
            dev_allocs=[0xE100, 0xE101],
            next_engine=None,
            has_bh_state=has_bh_state and tq_active,
            has_hot_tail=tq_active,
            draft_slot_ptr=0xD100,
        )
        if dual_gpu
        else None
    )
    e0 = (
        None
        if null_engine
        else SimEngine(
            name="e0",
            device=0,
            st=0x5000,
            swap_st=0x5001,
            up_st=0x5002,
            rs_st=0x5003,
            graphs=[1, 2],
            dev_allocs=[0xE000, 0xE001],
            next_engine=e1,
            has_bh_state=has_bh_state and tq_active,
            has_hot_tail=tq_active,
            draft_slot_ptr=0xD000,
        )
    )

    def cuda_free(ptr: int, label: str) -> None:
        if ptr in rt.freed_ptrs:
            rt.violations.append(f"DoubleFreeDeviceMemory:{label}:{hex(ptr)}")
        rt.freed_ptrs.add(ptr)

    def sym_cleanup_all() -> None:
        if not rt.sym_pp_ready:
            return
        rt.sym_pp_ready = False
        rt.sym_p2p_allocs_freed += 1
        cuda_free(0xF000, "sym_pp_inbox")

    def free_prefill_scratches(dev: int) -> None:
        ptr = rt.prefill_scratches.get(dev)
        if ptr is not None:
            cuda_free(ptr, f"prefill_scratch_dev{dev}")
            rt.prefill_scratches[dev] = None

    def pre_engine_destroy(e: Optional[SimEngine]) -> None:
        if e is None:
            return
        prev_dev = rt.cur_dev
        # Step 1: P2P teardown while both engines live
        if e.next_engine is not None and rt.sym_pp_ready:
            if not rt.bug_forget_ever_active:
                rt.s_sym_pp_ever_active = True
            rt.cur_dev = e.device
            rt.cur_dev = e.next_engine.device
            sym_cleanup_all()
        elif rt.sym_pp_ready:
            if not rt.bug_forget_ever_active:
                rt.s_sym_pp_ever_active = True

        # Step 2: Sync streams and destroy all GraphExecs BEFORE ~Engine() frees dev_allocs_
        rt.cur_dev = e.device
        for g in list(e.graphs):
            if g in rt.destroyed_graphs:
                rt.violations.append(f"DoubleDestroyGraphExec:{e.name}:{g}")
            rt.destroyed_graphs.add(g)
        if not rt.bug_forget_graphs_clear:
            e.graphs.clear()

        # Step 3: Free per-engine g_draft_slots and prefill scratches
        if e.has_draft_slot and e.draft_slot_ptr is not None:
            cuda_free(e.draft_slot_ptr, f"g_draft_slots:{e.name}")
            if not rt.bug_forget_draft_null:
                e.draft_slot_ptr = None
                e.has_draft_slot = False
        free_prefill_scratches(e.device)

        # Step 4: Suppress cudaStreamDestroy on P2P-touched streams
        p2p_flag = rt.sym_pp_ready if rt.bug_forget_ever_active else rt.s_sym_pp_ever_active
        if rt.skip_p2p_st_destroy and p2p_flag:
            e.st = None

        rt.cur_dev = prev_dev

    def upstream_engine_dtor(e: Optional[SimEngine]) -> None:
        if e is None:
            return
        e.orig_dtor_calls += 1
        # Real ~Engine() recursively destroys next_ first!
        if e.next_engine is not None:
            child = e.next_engine
            e.next_engine = None
            dispatch_dtor_chain(child)
        # Real ~Engine() frees dev_allocs_ BEFORE destroying graphs_ if not pre-cleaned -> mtgpu BO leak!
        if e.graphs:
            rt.violations.append(f"GraphExecLeakBeforeDevFree:{e.name}:live_graphs={len(e.graphs)}")
        for ptr in e.dev_allocs:
            cuda_free(ptr, f"dev_alloc:{e.name}")
        # Real ~Engine() calls cudaStreamDestroy(st_) if st_ != nullptr -> SIGABRT if P2P touched!
        if e.st is not None and sym_pp_active:
            rt.violations.append(f"P2pStreamDestroySigabrt:{e.name}:rc=-6")

    def gm_destroy(e: Optional[SimEngine], nxt: Callable[[Optional[SimEngine]], None]) -> None:
        if rt.bug_pre_after_orig:
            nxt(e)
            pre_engine_destroy(e)
        else:
            pre_engine_destroy(e)
            nxt(e)

    def tq_destroy(e: Optional[SimEngine], nxt: Callable[[Optional[SimEngine]], None]) -> None:
        if e is not None and e.has_bh_state:
            prev = rt.cur_dev
            rt.cur_dev = e.device
            # mirrors seams_cuda.cpp:2740 `cudaStreamSynchronize(cs(e->st_))` (valid for nullptr=default stream)
            e.has_bh_state = False
            rt.cur_dev = prev
        pre_engine_destroy(e)
        if e is not None and e.has_hot_tail and not e.hot_tail_freed:
            cuda_free(0xC000 + e.device, f"q4_hot_tail:{e.name}")
            e.hot_tail_freed = True
        nxt(e)

    # Build herd_patch.cpp chain in exact registration order
    def dispatch_dtor_chain(e: Optional[SimEngine]) -> None:
        hooks: List[str] = []
        if chain_order == "gm_only":
            if not rt.bug_omit_gm_hook:
                hooks = ["gm"]
        elif chain_order == "gm_then_tq":
            if not rt.bug_omit_gm_hook:
                hooks.append("gm")
            if tq_active:
                hooks.append("tq")
        elif chain_order == "tq_then_gm":
            if tq_active:
                hooks.append("tq")
            if not rt.bug_omit_gm_hook:
                hooks.append("gm")
        else:
            raise ValueError(chain_order)

        fn: Callable[[Optional[SimEngine]], None] = upstream_engine_dtor
        for h in reversed(hooks):
            nxt_fn = fn
            if h == "gm":
                fn = lambda eng, _n=nxt_fn: gm_destroy(eng, _n)
            else:
                fn = lambda eng, _n=nxt_fn: tq_destroy(eng, _n)
        fn(e)

    if reentrant_pre_call and e0 is not None:
        pre_engine_destroy(e0)
    dispatch_dtor_chain(e0)

    sigabrt = any(v.startswith("P2pStreamDestroySigabrt") for v in rt.violations)
    vram_leak = any(v.startswith("GraphExecLeakBeforeDevFree") for v in rt.violations)
    double_free = any(v.startswith("DoubleFreeDeviceMemory") for v in rt.violations)
    double_graph = any(v.startswith("DoubleDestroyGraphExec") for v in rt.violations)
    orig_total = (e0.orig_dtor_calls if e0 else 0) + (e1.orig_dtor_calls if e1 else 0)
    dev_restored = (rt.cur_dev == initial_dev)
    e0_st_nulled = (e0.st is None) if e0 else True
    e1_st_nulled = (e1.st is None) if e1 else True
    return (
        (sigabrt, vram_leak, double_free, double_graph, orig_total, dev_restored, e0_st_nulled, e1_st_nulled),
        rt.violations,
    )


# =============================================================================
# 4. Hardware/Runtime State-Machine Simulator #2: O-13 Prime-Batch Parity Model
# =============================================================================

@dataclasses.dataclass
class PrimeSimOutcome:
    collisions: int
    oob_errors: int
    unsynced_reads: int
    stale_reads: int
    num_chunks: int
    exact_match_oracle: bool
    violations: Tuple[str, ...]
    results: Tuple[Tuple[int, int, int], ...]  # (tok0, tok1, wlen) per slot idx


def sim_prime_batch(
    *,
    n_slots: int,
    wlogits_rows: int,
    prime_chunk_fn: Callable[[int], int],
    skip_indices: Sequence[int] = (),
    fallback_indices: Sequence[int] = (),
    ev_hr_available: bool = True,
    omit_sync: bool = False,
) -> PrimeSimOutcome:
    """
    Simulate GPU1 asynchronous Prime staging for `N` slots in `musa_sym_pp_bgen_mtp_tiktok()`.
    Models:
      - 2-slot pinned `h_at[0..1]` staging (`at_slot = host_slot & 1`)
      - `h_r_[0..hr_cap-1]` staging (with `hr_cap = max(1, 2)`)
      - `d_picks_[0..wlogits_rows-1]` and `h_picks_[0..wlogits_rows-1]` (initialized to poisoned sentinel -9999)
      - Unsynchronized GPU1 stream `st1` queue that only commits on `cudaStreamSynchronize(st1)`!
    """
    skip_set = set(skip_indices)
    fb_set = set(fallback_indices)

    # Deterministic per-slot oracle: slot idx has current token `1000 + idx`,
    # draft model predicts `2000 + idx * 7` if not skipped else cannot guess (-1).
    oracle_next = [1000 + i for i in range(n_slots)]
    oracle_guess = [-1 if i in skip_set else (2000 + i * 7) for i in range(n_slots)]
    oracle_out = tuple(
        (oracle_next[i], oracle_guess[i] if oracle_guess[i] >= 0 else 0, 2 if oracle_guess[i] >= 0 else 1)
        for i in range(n_slots)
    )

    prime_chunk = prime_chunk_fn(wlogits_rows)
    violations: List[str] = []
    if prime_chunk <= 0:
        violations.append(f"InfinitePrimeLoop:prime_chunk={prime_chunk}")
        return PrimeSimOutcome(0, 1, 0, 0, 0, False, tuple(violations), ())

    # Pinned host picks buffer starts poisoned with stale sentinel values from previous batch
    h_picks: List[int] = [-7777 - j for j in range(max(1, wlogits_rows))]
    actual_out: List[Tuple[int, int, int]] = [(0, 0, 0)] * n_slots
    collisions = 0
    oob_errors = 0
    unsynced_reads = 0
    stale_reads = 0
    num_chunks = 0

    for base in range(0, n_slots, prime_chunk):
        num_chunks += 1
        end = min(n_slots, base + prime_chunk)
        # Per-unsynced-chunk hardware state on GPU1 st1
        inflight_host_slots: Dict[int, int] = {}  # host_slot -> first idx using it in this unsynced chunk
        inflight_dst_offs: Dict[int, int] = {}
        # Queue of deferred GPU1 writes: (dst_off, host_slot_ref, expected_val, uses_fused)
        pending_gpu_writes: List[Tuple[int, int, int, bool]] = []
        # Host-side 2-slot `h_at[0..1]` staging buffer
        h_at_live: Dict[int, int] = {}
        dr_ok = [False] * n_slots
        any_dr = False

        for idx in range(base, end):
            off = idx - base
            host_slot = off & 1
            if idx >= n_slots:
                oob_errors += 1
                violations.append(f"SlotIndexOOB:idx={idx}>=N={n_slots}")
                continue
            if off >= wlogits_rows:
                oob_errors += 1
                violations.append(f"PicksBufferOOB:off={off}>=wlogits_rows={wlogits_rows}")
                continue
            if idx in skip_set:
                dr_ok[idx] = False
                continue

            dr_ok[idx] = True
            any_dr = True
            uses_fused = idx not in fb_set

            # Check parity collision in the SAME unsynchronized prime chunk!
            if host_slot in inflight_host_slots:
                collisions += 1
                prev_idx = inflight_host_slots[host_slot]
                violations.append(
                    f"HostSlotParityCollision:chunk_base={base}:idx={idx}(off={off}) "
                    f"collides with idx={prev_idx}(off={prev_idx - base}) on parity={host_slot}"
                )
            else:
                inflight_host_slots[host_slot] = idx

            if off in inflight_dst_offs:
                collisions += 1
                violations.append(f"DstOffCollision:off={off}")
            inflight_dst_offs[off] = idx

            # Host overwrites `h_at[host_slot]` before GPU1 executes queued H2D for earlier owner!
            h_at_live[host_slot] = oracle_guess[idx]
            pending_gpu_writes.append((off, host_slot, oracle_guess[idx], uses_fused))

        # Stream sync commits all queued GPU1 H2D + draft kernels + D2H into h_picks
        synced = False
        if any_dr and not omit_sync:
            synced = True
            for off, host_slot, orig_val, uses_fused in pending_gpu_writes:
                # If a later slot in the same unsynced batch overwrote `h_at[host_slot]`,
                # an unguarded async DMA (or missing ev_hr_) observes the clobbered slot!
                observed_val = orig_val
                if uses_fused and (not ev_hr_available) and h_at_live[host_slot] != orig_val:
                    observed_val = h_at_live[host_slot]
                    violations.append(f"AtSlotStagingRace:off={off}:expected={orig_val}:got={observed_val}")
                h_picks[off] = observed_val
        elif any_dr and omit_sync:
            unsynced_reads += len(pending_gpu_writes)
            violations.append(f"UnsyncedPickRead:chunk_base={base}:missing_stream_sync")

        # Harvest phase
        for idx in range(base, end):
            off = idx - base
            if off >= wlogits_rows:
                continue
            if dr_ok[idx]:
                if not synced:
                    stale_reads += 1
                g = h_picks[off]
            else:
                g = -1
            actual_out[idx] = (oracle_next[idx], g if g >= 0 else 0, 2 if g >= 0 else 1)

    exact_match = (tuple(actual_out) == oracle_out) and (collisions == 0) and (oob_errors == 0) and (unsynced_reads == 0)
    return PrimeSimOutcome(
        collisions=collisions,
        oob_errors=oob_errors,
        unsynced_reads=unsynced_reads,
        stale_reads=stale_reads,
        num_chunks=num_chunks,
        exact_match_oracle=exact_match,
        violations=tuple(violations),
        results=tuple(actual_out),
    )


# =============================================================================
# 5. Adversarial Unit & Constrained Combinatorial Test Suite
# =============================================================================

class TestWaveM2HardeningSourceContracts(unittest.TestCase):
    """Direct source-contract verification against real repository files (RED before DevOps GREEN)."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.seams_src = SEAMS_CPP.read_text(encoding="utf-8")
        cls.tq_seams_src = TQ_SEAMS_CUDA_CPP.read_text(encoding="utf-8")
        cls.sym_pp_src = SYM_PP_HIP.read_text(encoding="utf-8")
        cls.prefill_src = PREFILL_HIP.read_text(encoding="utf-8")

    def test_r1_r2_r3_r4_r6_unconditional_engine_destroy_seam(self) -> None:
        res = audit_grouped_moe_engine_destroy_source(self.seams_src)
        self.assertEqual(
            res.errors,
            (),
            "Hardening #1 RED: grouped-moe unconditional MUSA ~Engine() seam failed contract:\n  - "
            + "\n  - ".join(res.errors),
        )
        self.assertTrue(res.under_musa_guard)
        self.assertTrue(res.wrapper_under_musa_guard)
        self.assertTrue(res.pre_before_orig)
        self.assertTrue(res.forwards_to_orig)
        self.assertTrue(res.has_null_guard)
        self.assertTrue(res.idempotent_pre_destroy)

    def test_r4_r5_cross_module_teardown_dependencies_are_idempotent(self) -> None:
        """Verify companion modules (`sym_cleanup_all`, `prefill_scratches`, `turboquant-kv::destroy`) stay chain-safe."""
        sym_code = strip_comments(self.sym_pp_src)
        sym_body, _ = extract_function_body(sym_code, r"\bvoid\s+sym_cleanup_all\s*\(\s*\)\s*noexcept")
        self.assertRegex(
            sym_body,
            r"if\s*\(\s*!rt\.ready\.exchange\s*\(\s*false",
            "sym_cleanup_all must atomically exchange rt.ready=false on first entry for strict idempotency",
        )

        pf_code = strip_comments(self.prefill_src)
        pf_body, _ = extract_function_body(
            pf_code, r"\bvoid\s+herd_musa_free_prefill_scratches\s*\(\s*int\s+dev\s*\)\s*noexcept"
        )
        self.assertIn("ctx.scratch = nullptr;", pf_body)
        self.assertIn("ctx.buf = nullptr;", pf_body)

        tq_code = strip_comments(self.tq_seams_src)
        tq_body, _ = extract_function_body(tq_code, r"\bvoid\s+destroy\s*\(\s*Engine\s*\*\s*e\s*\)")
        self.assertIn("herd_musa_pre_engine_destroy", tq_body)
        self.assertIn(ENGINE_DTOR_SYMBOL, tq_code)

    def test_r7_r8_r9_r11_prime_chunk_capped_le_2(self) -> None:
        res = audit_prime_chunk_source(self.seams_src)
        self.assertEqual(
            res.errors,
            (),
            f"Hardening #2 RED: O-13 prime_chunk ({res.prime_chunk_expr!r}) failed contract:\n  - "
            + "\n  - ".join(res.errors),
        )
        self.assertTrue(res.loop_step_ok)
        self.assertTrue(res.end_clamp_ok)
        self.assertTrue(res.sync_before_harvest_ok)
        self.assertTrue(res.entry_guards_ok)

    def test_r10_draft_step_uses_two_slot_at_staging(self) -> None:
        """Confirm hardware root cause: `sym_pp_draft_step_fused_argmax` owns strictly 2-slot `at_slot = host_slot & 1`."""
        code = strip_comments(self.seams_src)
        body, _ = extract_function_body(code, r"\bbool\s+sym_pp_draft_step_fused_argmax\s*\(")
        self.assertRegex(
            body,
            r"const\s+int\s+at_slot\s*=\s*\(\s*host_slot\s*>=\s*0\s*\)\s*\?\s*\(\s*host_slot\s*&\s*1\s*\)\s*:\s*0\s*;",
            "sym_pp_draft_step_fused_argmax 2-slot at_slot parity assumption changed; re-audit prime_chunk bound!",
        )


class TestWaveM2HardeningCCTAndCounterexamples(unittest.TestCase):
    """Table-driven Constrained Combinatorial Testing (CCT) + adversarial counterexamples."""

    def test_cct_table_1_teardown_chain_and_idempotency_matrix(self) -> None:
        """
        12-row CCT matrix covering physically meaningful subsets of {R1..R6}:
        (tq_active, chain_order, sym_pp_active, dual_gpu, skip_env, bh_state, null_eng, reentrant)
        -> exact compact observable outcome signature:
        (sigabrt, vram_leak, double_free, double_graph_destroy, orig_dtor_total, dev_restored, e0_st_nulled, e1_st_nulled)
        """
        cases = [
            # (label, kwargs, expected_signature)
            # 1. Degenerate null Engine*
            (
                "T01_null_engine_gm_only",
                dict(tq_active=False, chain_order="gm_only", sym_pp_active=True, dual_gpu=False,
                     skip_p2p_st_destroy=True, has_bh_state=False, null_engine=True, reentrant_pre_call=False),
                (False, False, False, False, 0, True, True, True),
            ),
            # 2. THE EXACT BUG SCENARIO: HERD_TQ_KV unset (Q8_0, tq_active=False), dual-GPU B=8 --batch-mtp!
            (
                "T02_q8_native_no_tq_dual_gpu_sym_pp",
                dict(tq_active=False, chain_order="gm_only", sym_pp_active=True, dual_gpu=True,
                     skip_p2p_st_destroy=True, has_bh_state=False, null_engine=False, reentrant_pre_call=False),
                (False, False, False, False, 2, True, True, True),
            ),
            # 3. Production order: HERD_MODULES=grouped-moe,...,turboquant-kv (gm_then_tq), dual-GPU + Hachi/SAW4
            (
                "T03_prod_order_gm_then_tq_dual_gpu_bh",
                dict(tq_active=True, chain_order="gm_then_tq", sym_pp_active=True, dual_gpu=True,
                     skip_p2p_st_destroy=True, has_bh_state=True, null_engine=False, reentrant_pre_call=False),
                (False, False, False, False, 2, True, True, True),
            ),
            # 4. Reversed module order: HERD_MODULES=turboquant-kv,grouped-moe (tq_then_gm), dual-GPU + Hachi/SAW4
            (
                "T04_reversed_order_tq_then_gm_dual_gpu_bh",
                dict(tq_active=True, chain_order="tq_then_gm", sym_pp_active=True, dual_gpu=True,
                     skip_p2p_st_destroy=True, has_bh_state=True, null_engine=False, reentrant_pre_call=False),
                (False, False, False, False, 2, True, True, True),
            ),
            # 5. Triple re-entrancy (manual pre_destroy + gm_then_tq chained calls)
            (
                "T05_triple_reentrant_gm_then_tq",
                dict(tq_active=True, chain_order="gm_then_tq", sym_pp_active=True, dual_gpu=True,
                     skip_p2p_st_destroy=True, has_bh_state=True, null_engine=False, reentrant_pre_call=True),
                (False, False, False, False, 2, True, True, True),
            ),
            # 6. Triple re-entrancy reversed order
            (
                "T06_triple_reentrant_tq_then_gm",
                dict(tq_active=True, chain_order="tq_then_gm", sym_pp_active=True, dual_gpu=True,
                     skip_p2p_st_destroy=True, has_bh_state=True, null_engine=False, reentrant_pre_call=True),
                (False, False, False, False, 2, True, True, True),
            ),
            # 7. Single-GPU (no P2P) + gm_only -> st_ stays non-null, 0 SIGABRT, 0 leak
            (
                "T07_single_gpu_no_p2p_gm_only",
                dict(tq_active=False, chain_order="gm_only", sym_pp_active=False, dual_gpu=False,
                     skip_p2p_st_destroy=True, has_bh_state=False, null_engine=False, reentrant_pre_call=False),
                (False, False, False, False, 1, True, False, True),
            ),
            # 8. Single-GPU + gm_then_tq + non-zero initial device (verify prev_dev restored to 1!)
            (
                "T08_single_gpu_gm_then_tq_dev1_restore",
                dict(tq_active=True, chain_order="gm_then_tq", sym_pp_active=False, dual_gpu=False,
                     skip_p2p_st_destroy=True, has_bh_state=True, null_engine=False, reentrant_pre_call=False,
                     initial_dev=1),
                (False, False, False, False, 1, True, False, True),
            ),
            # 9. Dual-GPU non-P2P + tq_then_gm
            (
                "T09_dual_gpu_no_p2p_tq_then_gm",
                dict(tq_active=True, chain_order="tq_then_gm", sym_pp_active=False, dual_gpu=True,
                     skip_p2p_st_destroy=True, has_bh_state=False, null_engine=False, reentrant_pre_call=False),
                (False, False, False, False, 2, True, False, False),
            ),
            # 10. Opt-out HERD_MUSA_SKIP_P2P_STREAM_DESTROY=0 explicitly keeps st_ non-null (triggers SIGABRT on P2P)
            (
                "T10_skip_env_zero_keeps_stream_opt_out",
                dict(tq_active=False, chain_order="gm_only", sym_pp_active=True, dual_gpu=True,
                     skip_p2p_st_destroy=False, has_bh_state=False, null_engine=False, reentrant_pre_call=False),
                (True, False, False, False, 2, True, False, False),
            ),
            # 11. Adversarial counterexample: pre-fix state (no grouped-moe ~Engine hook + HERD_TQ_KV unset)
            #     -> BOTH SIGABRT (rc=-6) AND GPU1 VRAM leak!
            (
                "T11_counterexample_prefix_no_gm_hook_q8_native",
                dict(tq_active=False, chain_order="gm_only", sym_pp_active=True, dual_gpu=True,
                     skip_p2p_st_destroy=True, has_bh_state=False, null_engine=False, reentrant_pre_call=False,
                     fault="omit_gm_hook"),
                (True, True, False, False, 2, True, False, False),
            ),
            # 12. Adversarial counterexample: losing `s_sym_pp_ever_active` (checking `sym_pp_ready` directly)
            #     leaves e1->st_ non-null -> SIGABRT on GPU1!
            (
                "T12_counterexample_forget_ever_active_e1_sigabrt",
                dict(tq_active=False, chain_order="gm_only", sym_pp_active=True, dual_gpu=True,
                     skip_p2p_st_destroy=True, has_bh_state=False, null_engine=False, reentrant_pre_call=False,
                     fault="forget_ever_active"),
                (True, False, False, False, 2, True, False, False),
            ),
        ]
        for label, kwargs, expected in cases:
            with self.subTest(case=label):
                sig, violations = sim_run_teardown(**kwargs)
                self.assertEqual(sig, expected, f"{label}: sig={sig} != {expected}; violations={violations}")

    def test_counterexample_prefix_n4_wlogits3_collision(self) -> None:
        """
        Explicit counterexample mandated by contract:
        With N=4 and wlogits_rows_=3:
          - Pre-fix `prime_chunk = max(1, wlogits_rows_) = 3` packs off=0,1,2 in chunk 0,
            causing off=0 and off=2 to COLLIDE on `host_slot = off & 1 == 0` in the same
            unsynchronized batch (plus `AtSlotStagingRace` when `ev_hr_` is absent)!
          - Fixed `prime_chunk = max(1, min(2, wlogits_rows_)) = 2` yields 0 collisions,
            2 clean chunks ([0,1], [2,3]), and 100% Oracle-exact guesses!
        """
        unpatched = sim_prime_batch(
            n_slots=4,
            wlogits_rows=3,
            prime_chunk_fn=lambda wlr: max(1, wlr),
            ev_hr_available=False,
        )
        self.assertGreaterEqual(unpatched.collisions, 1)
        self.assertFalse(unpatched.exact_match_oracle)
        self.assertTrue(
            any("HostSlotParityCollision" in v and "off=2" in v and "parity=0" in v for v in unpatched.violations),
            f"Expected off=0/off=2 parity=0 collision, got {unpatched.violations}",
        )
        self.assertTrue(
            any("AtSlotStagingRace" in v for v in unpatched.violations),
            f"Expected AtSlotStagingRace on unpatched prime_chunk=3, got {unpatched.violations}",
        )

        fixed = sim_prime_batch(
            n_slots=4,
            wlogits_rows=3,
            prime_chunk_fn=lambda wlr: max(1, min(2, wlr)),
            ev_hr_available=False,
        )
        self.assertEqual(fixed.collisions, 0)
        self.assertEqual(fixed.oob_errors, 0)
        self.assertEqual(fixed.num_chunks, 2)
        self.assertTrue(fixed.exact_match_oracle, f"Fixed run failed: {fixed.violations}")

    def test_cct_table_2_prime_batch_matrix(self) -> None:
        """
        14-row CCT matrix covering {R7..R10}:
        (N, wlogits_rows, skip_indices, fallback_indices, ev_hr_available, prime_chunk_fn, omit_sync)
        -> (collisions, oob, unsynced, stale, exact_match, num_chunks).
        """
        fixed_fn = lambda wlr: max(1, min(2, wlr))
        cases = [
            ("P01_N2_wlr3_basic",         2,  3, (),          (),     True,  fixed_fn, False, (0, 0, 0, 0, True,  1)),
            ("P02_N3_wlr3_odd_tail",      3,  3, (),          (),     False, fixed_fn, False, (0, 0, 0, 0, True,  2)),
            ("P03_N4_wlr3_b4_clean",      4,  3, (),          (),     False, fixed_fn, False, (0, 0, 0, 0, True,  2)),
            ("P04_N4_wlr8_large_wlr",     4,  8, (),          (),     False, fixed_fn, False, (0, 0, 0, 0, True,  2)),
            ("P05_N5_wlr4_skip_first",    5,  4, (0, 2),      (),     False, fixed_fn, False, (0, 0, 0, 0, True,  3)),
            ("P06_N7_wlr3_skip_odd",      7,  3, (1, 3, 5),   (0, 6), False, fixed_fn, False, (0, 0, 0, 0, True,  4)),
            ("P07_N8_wlr3_b8_all_live",   8,  3, (),          (),     False, fixed_fn, False, (0, 0, 0, 0, True,  4)),
            ("P08_N8_wlr16_b8_all_skip",  8, 16, tuple(range(8)), (), False, fixed_fn, False, (0, 0, 0, 0, True,  4)),
            ("P09_N8_wlr1_narrow_wlr",    8,  1, (3,),        (),     False, fixed_fn, False, (0, 0, 0, 0, True,  8)),
            ("P10_N16_wlr16_max_sweep",  16, 16, (0, 7, 15),  (1, 8), False, fixed_fn, False, (0, 0, 0, 0, True,  8)),
            # Negative counterexamples proving simulator catches every defect class:
            ("P11_bad_hardcoded2_wlr1",   4,  1, (),          (),     True,  lambda _: 2,       False, (0, 2, 0, 0, False, 2)),
            ("P12_bad_zero_chunk",        4,  0, (),          (),     True,  lambda w: min(2, w), False, (0, 1, 0, 0, False, 0)),
            ("P13_bad_chunk3_N8_wlr8",    8,  8, (),          (),     False, lambda w: min(3, w), False, (2, 0, 0, 0, False, 3)),
            ("P14_bad_omit_sync",         4,  3, (),          (),     True,  fixed_fn,          True,  (0, 0, 4, 4, False, 2)),
        ]
        for label, n, wlr, skips, fbs, ev_ok, fn, omit_sync, expected in cases:
            with self.subTest(case=label):
                out = sim_prime_batch(
                    n_slots=n,
                    wlogits_rows=wlr,
                    prime_chunk_fn=fn,
                    skip_indices=skips,
                    fallback_indices=fbs,
                    ev_hr_available=ev_ok,
                    omit_sync=omit_sync,
                )
                sig = (
                    out.collisions,
                    out.oob_errors,
                    out.unsynced_reads,
                    out.stale_reads,
                    out.exact_match_oracle,
                    out.num_chunks,
                )
                self.assertEqual(sig, expected, f"{label}: sig={sig} != {expected}; violations={out.violations}")

    def test_exhaustive_prime_sweep_n2_to_16_wlr1_to_16(self) -> None:
        """Exhaustive 240-pair sweep: `N in 2..16` x `wlogits_rows in 1..16` with `prime_chunk <= 2`."""
        fixed_fn = lambda wlr: max(1, min(2, wlr))
        checked = 0
        for n in range(2, 17):
            for wlr in range(1, 17):
                # Also stress alternating skip patterns on odd/even sizes
                skips = (0,) if (n % 3 == 0) else ((n - 1,) if (wlr % 4 == 0) else ())
                out = sim_prime_batch(
                    n_slots=n,
                    wlogits_rows=wlr,
                    prime_chunk_fn=fixed_fn,
                    skip_indices=skips,
                    ev_hr_available=False,
                )
                self.assertEqual(out.collisions, 0, f"N={n}, wlr={wlr}: {out.violations}")
                self.assertEqual(out.oob_errors, 0, f"N={n}, wlr={wlr}: {out.violations}")
                self.assertTrue(out.exact_match_oracle, f"N={n}, wlr={wlr}: {out.violations}")
                checked += 1
        self.assertEqual(checked, 15 * 16)


class TestWaveM2HardeningMetaQAMutations(unittest.TestCase):
    """
    14-case Meta-QA mutation self-audit: construct a clean reference `seams.cpp` fixture
    satisfying the full contract, verify it passes cleanly, then inject 14 realistic lazy-DevOps
    shortcuts and assert EVERY SINGLE ONE is caught!
    """

    @classmethod
    def _build_green_fixture(cls) -> str:
        """Synthesize a minimal green fixture derived from real `seams.cpp` with both fixes applied."""
        src = SEAMS_CPP.read_text(encoding="utf-8")
        # Apply minimal reference Hardening #1 into fixture copy (in-memory only!)
        hook_anchor = '{"_ZN6strata4poly11most_likelyEPKfi", "grouped-moe.musa-most-likely", herd::raw(&musa_most_likely), reinterpret_cast<void**>(&original_most_likely), Pad::compiler},'
        if ENGINE_DTOR_SYMBOL not in src:
            assert hook_anchor in src
            helper = (
                "\n#if defined(__MUSA_BUILD__)\n"
                "void (*original_musa_engine_destroy)(Engine*) = nullptr;\n"
                "void musa_engine_destroy(Engine* e) {\n"
                "    herd_musa_pre_engine_destroy(e);\n"
                "    if (original_musa_engine_destroy) original_musa_engine_destroy(e);\n"
                "}\n"
                "#endif\n"
            )
            src = src.replace("int register_seams() {", helper + "\nint register_seams() {", 1)
            src = src.replace(
                hook_anchor,
                hook_anchor
                + '\n        {"_ZN6strata4poly6EngineD2Ev", "grouped-moe.musa-engine-destroy", herd::raw(&musa_engine_destroy), reinterpret_cast<void**>(&original_musa_engine_destroy)},',
                1,
            )
        # Apply minimal reference Hardening #2 into fixture copy (in-memory only!)
        src = re.sub(
            r"const\s+int\s+prime_chunk\s*=\s*std::max\s*\(\s*1\s*,\s*e1->wlogits_rows_\s*\)\s*;",
            "const int prime_chunk = std::max(1, std::min(2, e1->wlogits_rows_));",
            src,
            count=1,
        )
        return src

    def test_fixture_baseline_passes_both_auditors(self) -> None:
        fx = self._build_green_fixture()
        self.assertEqual(audit_grouped_moe_engine_destroy_source(fx).errors, ())
        self.assertEqual(audit_prime_chunk_source(fx).errors, ())

    def test_14_adversarial_mutants_all_killed(self) -> None:
        fx = self._build_green_fixture()

        def sub_once(s: str, old: str, new: str) -> str:
            self.assertIn(old, s, f"Fixture missing mutation anchor: {old!r}")
            return s.replace(old, new, 1)

        destroy_mutants: List[Tuple[str, Callable[[str], str]]] = [
            (
                "M01_missing_engine_dtor_seam",
                lambda s: re.sub(
                    r'\{"_ZN6strata4poly6EngineD2Ev"[^}]*\},?',
                    "",
                    s,
                    count=1,
                ),
            ),
            (
                "M02_wrong_mangling_D1Ev",
                lambda s: sub_once(s, ENGINE_DTOR_SYMBOL, "_ZN6strata4poly6EngineD1Ev"),
            ),
            (
                "M03_inverted_orig_before_pre_destroy",
                lambda s: re.sub(
                    r"(herd_musa_pre_engine_destroy\s*\(\s*e\s*\)\s*;)\s*((?:if\s*\([^)]*\)\s*)?original_musa_engine_destroy\s*\(\s*e\s*\)\s*;)",
                    r"\2\n    \1",
                    s,
                    count=1,
                ),
            ),
            (
                "M04_missing_forward_to_original",
                lambda s: re.sub(
                    r"(?:if\s*\([^)]*\)\s*)?original_musa_engine_destroy\s*\(\s*e\s*\)\s*;",
                    "(void)original_musa_engine_destroy;",
                    s,
                    count=1,
                ),
            ),
            (
                "M05_missing_musa_build_guard_on_wrapper",
                lambda s: re.sub(
                    r"#if\s+defined\s*\(\s*__MUSA_BUILD__\s*\)(?=[\s\S]{0,600}void\s+musa_engine_destroy\s*\()",
                    "#if 1",
                    s,
                    count=1,
                ),
            ),
            (
                "M06_pre_destroy_missing_graphs_clear",
                lambda s: sub_once(s, "e->graphs_.clear();", "/* leaked graphs_ */"),
            ),
            (
                "M07_pre_destroy_missing_draft_slots_null",
                lambda s: sub_once(s, "g_draft_slots[i].dev_slots = nullptr;", "/* double-free trap */"),
            ),
            (
                "M08_pre_destroy_breaks_ever_active_e1_bug",
                lambda s: sub_once(
                    s,
                    "if (skip_p2p_st_destroy && s_sym_pp_ever_active.load(std::memory_order_relaxed)) {",
                    "if (skip_p2p_st_destroy && herd::grouped_moe::sym_pp_is_ready()) {",
                ),
            ),
        ]

        prime_mutants: List[Tuple[str, Callable[[str], str]]] = [
            (
                "M09_unpatched_max_1_wlogits_rows",
                lambda s: sub_once(
                    s,
                    "const int prime_chunk = std::max(1, std::min(2, e1->wlogits_rows_));",
                    "const int prime_chunk = std::max(1, e1->wlogits_rows_);",
                ),
            ),
            (
                "M10_typo_max_2_instead_of_min_2",
                lambda s: sub_once(
                    s,
                    "const int prime_chunk = std::max(1, std::min(2, e1->wlogits_rows_));",
                    "const int prime_chunk = std::max(2, e1->wlogits_rows_);",
                ),
            ),
            (
                "M11_missing_lower_bound_min_2_only",
                lambda s: sub_once(
                    s,
                    "const int prime_chunk = std::max(1, std::min(2, e1->wlogits_rows_));",
                    "const int prime_chunk = std::min(2, e1->wlogits_rows_);",
                ),
            ),
            (
                "M12_hardcoded_2_ignores_wlogits_rows_1",
                lambda s: sub_once(
                    s,
                    "const int prime_chunk = std::max(1, std::min(2, e1->wlogits_rows_));",
                    "const int prime_chunk = 2;",
                ),
            ),
            (
                "M13_wrong_cap_3_still_collides_off0_off2",
                lambda s: sub_once(
                    s,
                    "const int prime_chunk = std::max(1, std::min(2, e1->wlogits_rows_));",
                    "const int prime_chunk = std::max(1, std::min(3, e1->wlogits_rows_));",
                ),
            ),
            (
                "M14_missing_prime_stream_sync",
                lambda s: sub_once(
                    s,
                    'if (any_dr) bgen_check_cuda(cudaStreamSynchronize(st1), "finish native draft prime");',
                    "/* missing sync! */",
                ),
            ),
        ]

        for name, mutate in destroy_mutants:
            with self.subTest(mutant=name):
                res = audit_grouped_moe_engine_destroy_source(mutate(fx))
                self.assertNotEqual(res.errors, (), f"Destroy mutant {name} SURVIVED audit!")

        for name, mutate in prime_mutants:
            with self.subTest(mutant=name):
                res = audit_prime_chunk_source(mutate(fx))
                self.assertNotEqual(res.errors, (), f"Prime mutant {name} SURVIVED audit!")


if __name__ == "__main__":
    unittest.main(verbosity=2)
