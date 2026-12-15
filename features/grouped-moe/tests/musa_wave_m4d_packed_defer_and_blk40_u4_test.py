#!/usr/bin/env python3
"""Wave M4-D + M4-F1 Adversarial TDD RED & Constrained Combinatorial Testing (CCT) Suite.

Targets (read-only audit against `features/grouped-moe/src/seams.cpp`):
  - Wave M4-D: `sym_pp_packed_mtp_stage0` & `sym_pp_packed_mtp_stage1`
      Rescue ~280 wasted MUSA Graph nodes (470/434 -> <=270/255, fixing driver pool
      `InstantiateWithFlags err=1` OOM in B=4/8 Packed Batch-MTP Tik-Tok) by:
      1) Declaring `DeferMoeCombineGuard` + RAII `rows_of_` reset guard in graph lambda;
      2) Clearing `rows_of_ = nullptr; n_rows_of_ = 0;` immediately after `layer_head()`
         so `Qwen4::moe_sum_later(tot_rows)` stays TRUE (unlocking `SharedAppend`);
      3) Guarding `g_allow_defer_moe_combine` across layer/PLE/df2/dump boundaries
         (GPU0 forbids last-layer & pre-PLE defer; GPU1 allows last-layer defer into
          `output_rows`, then flushes STRICTLY BEFORE `hn_` D2D copy!).
  - Wave M4-F1: `musa_upload_as` & `sym_pp_draft_step_fused_argmax`
      1) Selective `blk.40` U4 slimming (`HERD_MUSA_DRAFT_BLK40_U4=1` or
         `HERD_MUSA_DRAFT_DENSE_U8=eh`) that keeps `nextn.eh_proj` (`is_nextn`) STRICTLY
         lossless U8 (preventing the 87-97% -> 0-20% MTP acceptance collapse!) while
         allowing `blk.40` `attn_q / attn_output / *_shexp` to take U4 (and keeping
         `blk.40.hc_*` governed by `hc_mode` and `blk.40.ffn_gate_inp` U8);
      2) Instantiating `DeferMoeCombineGuard` inside `sym_pp_draft_step_fused_argmax`'s
         graph lambda (unlocking `blk.40` `PendingMulSigmoid` without leaking defer state
         or corrupting the `own` residual copy).

Ordered Requirement Vector (N = 12, precedence & error-prone interactions first):
  R1.1  S0_GUARDS                 stage0 lambda has DeferMoeCombineGuard + RAII rows_of_ guard
  R1.2  S0_CLEAR_ROWS_OF_EARLY    stage0 clears rows_of_/n_rows_of_ right after layer_head()
  R1.3  S0_DEFER_BOUNDARY_GUARD   stage0 g_allow_defer_moe_combine truth-table (forbids last & pre-PLE & df2/dump) + reset false
  R1.4  S0_FINAL_FLUSH            stage0 explicit flush_pending_moe_combine() after loop before DMA send
  R2.1  S1_GUARDS                 stage1 lambda has DeferMoeCombineGuard + RAII rows_of_ guard
  R2.2  S1_CLEAR_ROWS_OF_EARLY    stage1 clears rows_of_/n_rows_of_ right after layer_head()
  R2.3  S1_DEFER_ALLOWS_LAST      stage1 g_allow_defer_moe_combine allows last-layer into output_rows, forbids pre-PLE/df2/dump, resets false
  R2.4  S1_OUT_FLUSH_HN_ORDER     stage1 strict order: loop_end < output_rows < flush_pending_moe_combine < hn_ D2D copy < tail_logits
  R3.1  UPLOAD_SELECTIVE_TOGGLE   musa_upload_as splits is_nextn vs blk.40 via HERD_MUSA_DRAFT_BLK40_U4 or HERD_MUSA_DRAFT_DENSE_U8=eh
  R3.2  UPLOAD_NEXTN_U8_CONTRACT  35-point (7 tensors x 5 env configs) truth-table: nextn.eh_proj stays U8; blk.40 large -> U4; hc/router respected
  R3.3  DRAFT_STEP_DEFER_GUARD    sym_pp_draft_step_fused_argmax lambda has DeferMoeCombineGuard & never enables g_allow_defer_moe_combine=true
  R4    CCT_SIM_AND_META_QA       Algorithm-G CCT simulator (18 rows), 8 counterexamples, 2 Golden styles (0 FP), 16 single-fault mutant kills

Zero-dependency standalone runner (works directly via python3 or pytest):
    PYTHONDONTWRITEBYTECODE=1 python3 features/grouped-moe/tests/musa_wave_m4d_packed_defer_and_blk40_u4_test.py
"""
from __future__ import annotations

import dataclasses
import pathlib
import re
import sys
import unittest
from typing import Any, Dict, List, Optional, Sequence, Tuple

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
SEAMS_CPP = REPO_ROOT / "features" / "grouped-moe" / "src" / "seams.cpp"


# ============================================================================
# 1. Comment-Stripping & Brace-Balanced C++ Extraction Helpers
# ============================================================================

def strip_cpp_comments(src: str) -> str:
    """Remove // and /* */ comments while preserving string/char literals and newlines."""
    out: List[str] = []
    i = 0
    n = len(src)
    while i < n:
        c = src[i]
        nxt = src[i + 1] if i + 1 < n else ""
        if c == "/" and nxt == "/":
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


def find_matching_brace(src: str, open_idx: int) -> int:
    """Return index of '}' matching '{' at open_idx, ignoring string literals."""
    assert src[open_idx] == "{", f"Expected '{{' at {open_idx}"
    depth = 0
    i = open_idx
    n = len(src)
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
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                return i
        i += 1
    raise ValueError(f"Unmatched '{{' at {open_idx}")


def extract_function_body(clean_src: str, func_name: str) -> Optional[str]:
    """Extract brace-balanced body of top-level function definition `func_name(...)`."""
    pat = re.compile(rf"\b{re.escape(func_name)}\s*\(")
    for m in pat.finditer(clean_src):
        # Skip calls preceded by '.', '->', '::', 'return', etc.
        prefix = clean_src[max(0, m.start() - 40):m.start()]
        if re.search(r"(?:->|\.|::|\breturn\b|\bif\b|\bwhile\b|\bfor\b|\belse\b|[,(=!&|?:])\s*$", prefix):
            continue
        # Match balanced parens
        i = m.end() - 1
        depth = 0
        while i < len(clean_src):
            if clean_src[i] == "(":
                depth += 1
            elif clean_src[i] == ")":
                depth -= 1
                if depth == 0:
                    break
            i += 1
        if depth != 0:
            continue
        j = i + 1
        # Allow const/noexcept/attributes between ')' and '{'
        m_brace = re.match(r"\s*(?:const\b|noexcept\b|\s)*\{", clean_src[j:])
        if not m_brace:
            continue
        open_idx = j + m_brace.end() - 1
        close_idx = find_matching_brace(clean_src, open_idx)
        return clean_src[open_idx + 1:close_idx]
    return None


def extract_exec_graph_lambda(func_body: str) -> Optional[str]:
    """Extract the `[&] { ... }` body passed to `sym_pp_exec_graph(...)`."""
    m = re.search(r"\bsym_pp_exec_graph\s*\(", func_body)
    if not m:
        return None
    m_lam = re.search(r"\[[^\]]*\]\s*\{", func_body[m.end():])
    if not m_lam:
        return None
    open_idx = m.end() + m_lam.end() - 1
    close_idx = find_matching_brace(func_body, open_idx)
    return func_body[open_idx + 1:close_idx]


def extract_layer_for_loop(lam_body: str) -> Optional[Tuple[str, int, int]]:
    """Extract `(loop_body, loop_start, loop_end)` for `for (int il = ...; ...; ...)` using balanced parens."""
    m = re.search(r"\bfor\s*\(\s*int\s+il\s*=", lam_body)
    if not m:
        return None
    paren_open = lam_body.find("(", m.start())
    depth = 0
    i = paren_open
    while i < len(lam_body):
        if lam_body[i] == "(":
            depth += 1
        elif lam_body[i] == ")":
            depth -= 1
            if depth == 0:
                break
        i += 1
    if depth != 0:
        return None
    m_brace = re.match(r"\s*\{", lam_body[i + 1:])
    if not m_brace:
        return None
    open_idx = i + 1 + m_brace.end() - 1
    close_idx = find_matching_brace(lam_body, open_idx)
    return lam_body[open_idx + 1:close_idx], m.start(), close_idx + 1


# ============================================================================
# 2. C++ Boolean Expression Evaluators (Anti-False-Positive & Anti-Shortcut)
# ============================================================================

def _cpp_bool_to_py(expr: str) -> str:
    """Translate a C++ boolean expression (&&, ||, !, ? :, nullptr) to Python syntax."""
    s = re.sub(r"\s+", " ", expr.strip())

    def convert_ternary(txt: str) -> str:
        # Recursively replace ternary `cond ? t : f` at any nesting depth
        def find_top_ternary(sub: str) -> Optional[Tuple[int, int]]:
            depth = 0
            q_idx = -1
            q_nest = 0
            for idx, ch in enumerate(sub):
                if ch == "(":
                    depth += 1
                elif ch == ")":
                    depth -= 1
                elif depth == 0:
                    if ch == "?":
                        if q_idx == -1:
                            q_idx = idx
                        else:
                            q_nest += 1
                    elif ch == ":" and q_idx != -1:
                        if q_nest == 0:
                            return q_idx, idx
                        q_nest -= 1
            return None

        def transform(sub: str) -> str:
            sub = sub.strip()
            # First transform any parenthesized sub-expressions
            out: List[str] = []
            i = 0
            while i < len(sub):
                if sub[i] == "(":
                    depth = 0
                    j = i
                    while j < len(sub):
                        if sub[j] == "(":
                            depth += 1
                        elif sub[j] == ")":
                            depth -= 1
                            if depth == 0:
                                break
                        j += 1
                    inner = transform(sub[i + 1:j])
                    out.append("(" + inner + ")")
                    i = j + 1
                else:
                    out.append(sub[i])
                    i += 1
            rebuilt = "".join(out)
            tc = find_top_ternary(rebuilt)
            if tc is None:
                return rebuilt
            q_idx, c_idx = tc
            cond_p = transform(rebuilt[:q_idx])
            t_p = transform(rebuilt[q_idx + 1:c_idx])
            f_p = transform(rebuilt[c_idx + 1:])
            return f"(({t_p}) if ({cond_p}) else ({f_p}))"

        return transform(txt)

    s = convert_ternary(s)
    s = s.replace("&&", " and ").replace("||", " or ")
    s = re.sub(r"!(?!=)", " not ", s)
    s = re.sub(r"\btrue\b", "True", s)
    s = re.sub(r"\bfalse\b", "False", s)
    s = re.sub(r"\bnullptr\b", "None", s)
    return s


def eval_defer_expr(expr: str, eng_var: str, q4_var: Optional[str],
                    q4_nonnull: bool, nxt_lt_hi: bool, nxt_lt_blocks: bool,
                    has_ple: bool, df2: bool, opt_dump: bool,
                    local_bools: Optional[Dict[str, str]] = None) -> bool:
    """Symbolically evaluate a C++ `g_allow_defer_moe_combine = <expr>` assignment."""
    s = expr.strip()
    # Inline any local `const bool <var> = <rhs>;` aliases declared earlier in the lambda
    if local_bools:
        for _ in range(4):
            changed = False
            for lname, lrhs in local_bools.items():
                new_s = re.sub(rf"\b{re.escape(lname)}\b", f"({lrhs})", s)
                if new_s != s:
                    s = new_s
                    changed = True
            if not changed:
                break

    # Normalize common C++ member expressions to canonical Python tokens (NEVER eat outer ')')
    s = re.sub(r"\b\w+->blocks_\[[^\]]+\]\.has_ple\b", "__HAS_PLE__", s)
    s = re.sub(rf"\b{re.escape(eng_var)}->opt_\.dump\b", "__DUMP__", s)
    if q4_var:
        s = re.sub(rf"\b{re.escape(q4_var)}->opt_\.dump\b", "__DUMP__", s)
        s = re.sub(rf"\b{re.escape(q4_var)}->df2_\b", "__DF2__", s)
    s = re.sub(r"\b\w+->df2_\b", "__DF2__", s)
    s = re.sub(r"\b\w+->opt_\.dump\b", "__DUMP__", s)
    hi_pat = rf"(?:(?:int|size_t|std::size_t)\s*\(\s*{re.escape(eng_var)}->hi_\s*\)|{re.escape(eng_var)}->hi_)"
    s = re.sub(rf"\bnxt\s*<\s*{hi_pat}", "__NXT_LT_HI__", s)
    s = re.sub(rf"\bnxt\s*>=\s*{hi_pat}", "(not __NXT_LT_HI__)", s)
    s = re.sub(rf"\b{re.escape(eng_var)}->next_layer\s*\(\s*il\s*\)\s*<\s*{hi_pat}", "__NXT_LT_HI__", s)
    s = re.sub(rf"\b{re.escape(eng_var)}->next_layer\s*\(\s*il\s*\)\s*>=\s*{hi_pat}", "(not __NXT_LT_HI__)", s)
    blk_sz_pat = r"(?:(?:int|size_t|std::size_t)\s*\(\s*\w+->blocks_\.size\s*\(\s*\)\s*\)|\w+->blocks_\.size\s*\(\s*\))"
    s = re.sub(rf"\b(?:size_t\s*\(\s*nxt\s*\)|nxt)\s*<\s*{blk_sz_pat}", "__NXT_LT_BLOCKS__", s)
    if q4_var:
        s = re.sub(rf"\b{re.escape(q4_var)}\s*!=\s*nullptr\b", "__Q4__", s)
        s = re.sub(rf"\b{re.escape(q4_var)}\s*==\s*nullptr\b", "(not __Q4__)", s)
        s = re.sub(rf"\b{re.escape(q4_var)}\b", "__Q4__", s)

    py_expr = _cpp_bool_to_py(s)
    env = {
        "__Q4__": q4_nonnull,
        "__NXT_LT_HI__": nxt_lt_hi,
        "__NXT_LT_BLOCKS__": nxt_lt_blocks,
        "__HAS_PLE__": has_ple,
        "__DF2__": df2,
        "__DUMP__": opt_dump,
    }
    return bool(eval(py_expr, {"__builtins__": {}}, env))


def _split_top_level_stmts(body: str) -> List[str]:
    """Split C++ statements on top-level ';' (preserving C++17 `if (init; cond)`)."""
    stmts: List[str] = []
    buf: List[str] = []
    depth = 0
    i = 0
    n = len(body)
    while i < n:
        c = body[i]
        if c in ('"', "'"):
            q = c
            buf.append(c)
            i += 1
            while i < n:
                ch = body[i]
                buf.append(ch)
                i += 1
                if ch == "\\" and i < n:
                    buf.append(body[i])
                    i += 1
                elif ch == q:
                    break
            continue
        if c == "(":
            depth += 1
            buf.append(c)
        elif c == ")":
            depth -= 1
            buf.append(c)
        elif c == ";" and depth == 0:
            s = "".join(buf).strip()
            if s:
                stmts.append(s)
            buf = []
        else:
            buf.append(c)
        i += 1
    tail = "".join(buf).strip()
    if tail:
        stmts.append(tail)
    return stmts


def _eval_env_lambda(lambda_body: str, env_map: Dict[str, Optional[str]]) -> Any:
    """Evaluate a small C++ `static const ... = [] { ... }();` including C++17 `if (init; cond)`."""
    lines = _split_top_level_stmts(lambda_body)
    local_vars: Dict[str, Any] = {}

    def eval_val(expr: str, scope: Dict[str, Any]) -> Any:
        e = expr.strip()
        m_ge = re.fullmatch(r'(?:std::)?getenv\s*\(\s*"([^"]+)"\s*\)', e)
        if m_ge:
            return env_map.get(m_ge.group(1))
        e_sub = e
        def repl_strcmp(m: re.Match[str]) -> str:
            var, lit = m.group(1), m.group(2)
            val = scope.get(var)
            if val is None:
                return "1"
            return "0" if val == lit else ("-1" if val < lit else "1")
        e_sub = re.sub(r'(?:std::)?strcmp\s*\(\s*(\w+)\s*,\s*"([^"]*)"\s*\)', repl_strcmp, e_sub)
        def repl_str_eq(m: re.Match[str]) -> str:
            var, lit = m.group(1), m.group(2)
            return "True" if scope.get(var) == lit else "False"
        e_sub = re.sub(r'(?:std::)?string\s*\(\s*(\w+)\s*\)\s*==\s*"([^"]*)"', repl_str_eq, e_sub)
        def repl_idx(m: re.Match[str]) -> str:
            var, idx_s = m.group(1), m.group(2)
            val = scope.get(var)
            idx = int(idx_s)
            if val is None:
                return "None"
            ch = "\0" if idx == len(val) else (val[idx] if idx < len(val) else "\0")
            return repr(ch)
        e_sub = re.sub(r"\b(\w+)\s*\[\s*(\d+)\s*\]", repl_idx, e_sub)
        e_sub = e_sub.replace(r"'\0'", repr("\0"))
        py_e = _cpp_bool_to_py(e_sub)
        return eval(py_e, {"__builtins__": {}}, dict(scope))

    for stmt in lines:
        m_if_ret = re.match(r"^if\s*\((.+)\)\s*return\s+(.+)$", stmt)
        if m_if_ret:
            cond_all = m_if_ret.group(1).strip()
            ret_expr = m_if_ret.group(2).strip()
            if_scope = dict(local_vars)
            # Support C++17 `if (const char* v = std::getenv(...); cond)`
            if ";" in cond_all:
                init_part, cond_part = cond_all.split(";", 1)
                m_init = re.match(r"^(?:const\s+)?(?:char\s*\*|bool|int|auto)\s+(\w+)\s*=\s*(.+)$", init_part.strip())
                if m_init:
                    if_scope[m_init.group(1)] = eval_val(m_init.group(2), if_scope)
                cond_all = cond_part.strip()
            if bool(eval_val(cond_all, if_scope)):
                return eval_val(ret_expr, if_scope)
            continue
        m_decl = re.match(r"^(?:const\s+)?(?:char\s*\*|bool|int|auto)\s+(\w+)\s*=\s*(.+)$", stmt)
        if m_decl:
            local_vars[m_decl.group(1)] = eval_val(m_decl.group(2), local_vars)
            continue
        m_ret = re.match(r"^return\s+(.+)$", stmt)
        if m_ret:
            return eval_val(m_ret.group(1), local_vars)
    raise ValueError(f"Could not evaluate env lambda: {lambda_body}")


def simulate_upload_as_decision(upload_body: str, tensor_name: str, ggml_type: str,
                                env_map: Dict[str, Optional[str]],
                                hc_mode: int = 8, output_mode: int = 4,
                                all_u4_on: bool = True, u4_dense_on: bool = True,
                                n_layer: int = 40) -> Tuple[bool, Dict[str, Any]]:
    """Symbolically execute `musa_upload_as`'s U4/U8 selection chain on a concrete tensor & env."""
    # 1. Extract and evaluate draft-related static const env lambdas
    env_vars: Dict[str, Any] = {
        "u4_dense_on": u4_dense_on,
        "all_u4_on": all_u4_on,
        "hc_mode": hc_mode,
        "output_mode": output_mode,
        "is_output": tensor_name == "output.weight",
        "is_hc": "hc_" in tensor_name,
        "is_shexp": "_shexp" in tensor_name,
        "is_beta_alpha": "ssm_beta_alpha" in tensor_name,
        "is_router": ("ffn_gate_inp" in tensor_name) and ("_shexp" not in tensor_name),
        "is_nextn": "nextn." in tensor_name,
        "is_large_u4_candidate": (
            ggml_type == "q4_K"
            or (
                all_u4_on
                and (
                    "_shexp" in tensor_name
                    or "ssm_out" in tensor_name
                    or "attn_output" in tensor_name
                    or "attn_q.weight" in tensor_name
                    or "attn_qkv_gate" in tensor_name
                )
            )
        ),
    }
    draft_blk_prefix = f"blk.{n_layer}."
    env_vars["is_draft_blk_prefix_match"] = tensor_name.startswith(draft_blk_prefix)

    # Parse static const <type> <var> = [] { ... }(); in upload_body for draft envs
    for m in re.finditer(r"static\s+const\s+(?:bool|int|auto)\s+(\w+)\s*=\s*\[\s*\]\s*\{", upload_body):
        vname = m.group(1)
        open_idx = m.end() - 1
        close_idx = find_matching_brace(upload_body, open_idx)
        body = upload_body[open_idx + 1:close_idx]
        if "HERD_MUSA_DRAFT_" in body:
            env_vars[vname] = _eval_env_lambda(body, env_map)

    # Parse non-static draft bools between `is_nextn` and `if (u4_dense_on`
    u4_block_m = re.search(r"\bif\s*\(\s*u4_dense_on\b[^{]*\{", upload_body)
    if not u4_block_m:
        raise ValueError("Missing `if (u4_dense_on ...)` block in musa_upload_as")
    pre_u4 = upload_body[:u4_block_m.start()]
    for m in re.finditer(r"\bconst\s+bool\s+(\w+)\s*=\s*([^;]+);", pre_u4):
        vname, rhs = m.group(1), m.group(2).strip()
        if vname in env_vars:
            continue
        if any(k in rhs for k in ("is_nextn", "draft_blk_prefix", "draft_", "blk40", "is_draft")):
            rhs_sub = re.sub(
                r"!draft_blk_prefix\.empty\(\)\s*&&\s*name\.rfind\(\s*draft_blk_prefix\s*,\s*0\s*\)\s*==\s*0",
                "is_draft_blk_prefix_match",
                rhs,
            )
            rhs_sub = re.sub(
                r"name\.rfind\(\s*draft_blk_prefix\s*,\s*0\s*\)\s*==\s*0",
                "is_draft_blk_prefix_match",
                rhs_sub,
            )
            rhs_sub = re.sub(
                r'name\.find\(\s*"([^"]+)"\s*\)\s*!=\s*std::string::npos',
                lambda mm: "True" if mm.group(1) in tensor_name else "False",
                rhs_sub,
            )
            env_vars[vname] = bool(eval(_cpp_bool_to_py(rhs_sub), {"__builtins__": {}}, env_vars))

    # Extract `if (u4_dense_on ...) { ... }` chain and execute sequentially
    open_idx = u4_block_m.end() - 1
    close_idx = find_matching_brace(upload_body, open_idx)
    chain_body = upload_body[open_idx + 1:close_idx].strip()

    use_u4 = False
    if u4_dense_on:
        # Also handle any local `const bool ... = ...;` declared inside the u4_dense_on block
        pos = 0
        taken = False
        while pos < len(chain_body):
            # Skip whitespace
            while pos < len(chain_body) and chain_body[pos].isspace():
                pos += 1
            if pos >= len(chain_body):
                break
            m_loc = re.match(r"const\s+bool\s+(\w+)\s*=\s*([^;]+);", chain_body[pos:])
            if m_loc:
                env_vars[m_loc.group(1)] = bool(
                    eval(_cpp_bool_to_py(m_loc.group(2)), {"__builtins__": {}}, env_vars)
                )
                pos += m_loc.end()
                continue
            m_branch = re.match(r"(else\s+if|if|else)\b", chain_body[pos:])
            if not m_branch:
                break
            kind = re.sub(r"\s+", " ", m_branch.group(1))
            pos += m_branch.end()
            if kind == "if":
                taken = False
            cond_ok = True
            if kind in ("if", "else if"):
                while pos < len(chain_body) and chain_body[pos].isspace():
                    pos += 1
                assert chain_body[pos] == "(", f"Expected '(' after {kind}"
                depth = 0
                st = pos
                while pos < len(chain_body):
                    if chain_body[pos] == "(":
                        depth += 1
                    elif chain_body[pos] == ")":
                        depth -= 1
                        if depth == 0:
                            pos += 1
                            break
                    pos += 1
                cond_expr = chain_body[st + 1:pos - 1]
                cond_ok = (not taken) and bool(
                    eval(_cpp_bool_to_py(cond_expr), {"__builtins__": {}}, env_vars)
                )
            else:
                cond_ok = not taken

            while pos < len(chain_body) and chain_body[pos].isspace():
                pos += 1
            if pos < len(chain_body) and chain_body[pos] == "{":
                b_end = find_matching_brace(chain_body, pos)
                stmt_txt = chain_body[pos + 1:b_end].strip()
                pos = b_end + 1
            else:
                semi = chain_body.find(";", pos)
                stmt_txt = chain_body[pos:semi].strip()
                pos = semi + 1

            if cond_ok:
                taken = True
                m_assign = re.search(r"\buse_u4\s*=\s*([^;]+)", stmt_txt)
                if m_assign:
                    use_u4 = bool(eval(_cpp_bool_to_py(m_assign.group(1)), {"__builtins__": {}}, env_vars))

    return use_u4, env_vars


# ============================================================================
# 3. Live Source Contract Auditor (R1.1..R3.3)
# ============================================================================

def _has_raii_rows_of_guard(lam_body: str, eng_var: str, before_pos: int) -> bool:
    """Verify a RAII struct instantiated before `before_pos` clears rows_of_ & n_rows_of_ in destructor."""
    prefix = lam_body[:before_pos]
    for m in re.finditer(r"\bstruct\s+(\w+)\s*\{", prefix):
        name = m.group(1)
        open_idx = m.end() - 1
        close_idx = find_matching_brace(prefix, open_idx)
        struct_body = prefix[open_idx + 1:close_idx]
        m_dtor = re.search(rf"~\s*{re.escape(name)}\s*\(\s*\)[^{{]*\{{", struct_body)
        if not m_dtor:
            continue
        dtor_open = m_dtor.end() - 1
        dtor_close = find_matching_brace(struct_body, dtor_open)
        dtor_body = struct_body[dtor_open + 1:dtor_close]
        if (
            re.search(r"->\s*rows_of_\s*=\s*nullptr\s*;", dtor_body)
            and re.search(r"->\s*n_rows_of_\s*=\s*0\s*;", dtor_body)
        ):
            # Must actually instantiate the guard (either inline `} guard{e};` or `Name guard{e};`)
            tail = prefix[close_idx + 1:]
            if (
                re.match(rf"\s*\w+\s*\{{\s*{re.escape(eng_var)}\s*\}}\s*;", tail)
                or re.search(rf"\b{re.escape(name)}\s+\w+\s*[\{{\(]\s*{re.escape(eng_var)}\s*[\}}\)]\s*;", tail)
            ):
                return True
    return False


def _audit_packed_stage(clean_src: str, func_name: str, eng_var: str, is_stage1: bool) -> List[str]:
    """Audit R1 (stage0) or R2 (stage1) on a cleaned C++ source string."""
    tag = "R2" if is_stage1 else "R1"
    errs: List[str] = []
    fbody = extract_function_body(clean_src, func_name)
    if fbody is None:
        return [f"{tag}.0_MISSING_FUNC: {func_name} not found"]

    lam = extract_exec_graph_lambda(fbody)
    if lam is None:
        return [f"{tag}.0_MISSING_LAMBDA: sym_pp_exec_graph lambda missing in {func_name}"]

    loop_info = extract_layer_for_loop(lam)
    if loop_info is None:
        return [f"{tag}.0_MISSING_LOOP: layer for-loop missing in {func_name}"]
    loop_body, loop_start, loop_end = loop_info

    # --- R1.1 / R2.1: DeferMoeCombineGuard + RAII RowsOfResetGuard before loop ---
    pre_loop = lam[:loop_start]
    if not re.search(r"\bDeferMoeCombineGuard\s+\w+\s*(?:\{\s*\}|\(\s*\))?\s*;", pre_loop):
        errs.append(
            f"{tag}.1_NO_DEFER_GUARD: {func_name} graph lambda MUST declare DeferMoeCombineGuard before layer loop"
        )
    if not _has_raii_rows_of_guard(lam, eng_var, loop_start):
        errs.append(
            f"{tag}.1_NO_ROWS_OF_RAII_GUARD: {func_name} graph lambda MUST instantiate a RAII guard "
            f"clearing {eng_var}->rows_of_=nullptr & n_rows_of_=0 on unwind"
        )

    # --- R1.2 / R2.2: Clear rows_of_ IMMEDIATELY after layer_head(), BEFORE if (!L.moe) / moe_shared / moe_card ---
    m_head = re.search(rf"\b{re.escape(eng_var)}->layer_head\s*\([^;]*\)\s*;", loop_body)
    m_moe = re.search(rf"\b{re.escape(eng_var)}->moe_(?:shared|card)\s*\(", loop_body)
    m_nomoe = re.search(r"\bif\s*\(\s*!\s*L\.moe\s*\)", loop_body)
    if not m_head or not m_moe:
        errs.append(f"{tag}.2_MISSING_HEAD_OR_MOE: layer_head or moe_shared/moe_card missing in {func_name}")
    else:
        # Check region between layer_head() and moe_shared/moe_card, EXCLUDING inside `if (!L.moe) { ... }`
        between = loop_body[m_head.end():m_moe.start()]
        # Strip any `if (!L.moe) { ... }` block so clearing ONLY inside `if (!L.moe)` cannot fool the audit!
        if m_nomoe and m_nomoe.start() < m_moe.start():
            rel_if = m_nomoe.start() - m_head.end()
            after_cond = between[rel_if:]
            m_if_brace = re.match(r"if\s*\(\s*!\s*L\.moe\s*\)\s*\{", after_cond)
            if m_if_brace:
                b_open = rel_if + m_if_brace.end() - 1
                b_close = find_matching_brace(between, b_open)
                between_uncond = between[:rel_if] + between[b_close + 1:]
            else:
                # Single-statement `if (!L.moe) continue;`
                semi = between.find(";", rel_if)
                between_uncond = between[:rel_if] + (between[semi + 1:] if semi != -1 else "")
        else:
            between_uncond = between

        has_clear_ptr = bool(re.search(rf"\b{re.escape(eng_var)}->rows_of_\s*=\s*nullptr\s*;", between_uncond))
        has_clear_cnt = bool(re.search(rf"\b{re.escape(eng_var)}->n_rows_of_\s*=\s*0\s*;", between_uncond))
        if not (has_clear_ptr and has_clear_cnt):
            errs.append(
                f"{tag}.2_LATE_OR_CONDITIONAL_ROWS_OF_CLEAR: {func_name} MUST unconditionally clear "
                f"{eng_var}->rows_of_=nullptr and n_rows_of_=0 right after layer_head() before moe_shared/moe_card "
                f"(otherwise Qwen4::moe_sum_later() returns false -> 470-node OOM!)"
            )

    # --- R1.3 / R2.3: g_allow_defer_moe_combine boundary truth-table + reset to false ---
    m_tail = re.search(rf"\b{re.escape(eng_var)}->layer_tail\s*\([^;]*\)\s*;", loop_body)
    m_q4 = re.search(rf"(?:auto|const\s+auto|Qwen4)\s*\*\s*(\w+)\s*=\s*dynamic_cast\s*<\s*Qwen4\s*\*\s*>\s*\(\s*{re.escape(eng_var)}\s*\)", lam)
    if not m_q4:
        # Check outer function body too (e.g. stage1 already has `auto* q4_1 = dynamic_cast<Qwen4*>(e1);` above lambda)
        m_q4 = re.search(rf"(?:auto|const\s+auto|Qwen4)\s*\*\s*(\w+)\s*=\s*dynamic_cast\s*<\s*Qwen4\s*\*\s*>\s*\(\s*{re.escape(eng_var)}\s*\)", fbody)
    q4_var = m_q4.group(1) if m_q4 else None

    if not m_tail:
        errs.append(f"{tag}.3_MISSING_LAYER_TAIL: {eng_var}->layer_tail missing in {func_name}")
    else:
        before_tail = loop_body[:m_tail.start()]
        after_tail = loop_body[m_tail.end():]
        assigns = list(re.finditer(r"\bg_allow_defer_moe_combine\s*=\s*([^;]+);", before_tail))
        if not assigns:
            errs.append(
                f"{tag}.3_MISSING_DEFER_ENABLE: {func_name} never sets g_allow_defer_moe_combine before layer_tail()"
            )
        else:
            rhs = assigns[-1].group(1).strip()
            # Collect any local `const bool <var> = <expr>;` declared in lambda or loop before assignment
            local_bools: Dict[str, str] = {}
            scope_before = pre_loop + "\n" + before_tail[:assigns[-1].start()]
            for m_lb in re.finditer(r"\bconst\s+bool\s+(\w+)\s*=\s*([^;]+);", scope_before):
                local_bools[m_lb.group(1)] = m_lb.group(2).strip()
            # Evaluate truth table across all critical boundary coordinates
            cases = [
                # (label, q4_nonnull, nxt_lt_hi, nxt_lt_blocks, has_ple, df2, opt_dump, expected_s0, expected_s1)
                ("normal_mid",   True,  True,  True,  False, False, False, True,  True),
                ("last_layer",   True,  False, True,  False, False, False, False, True),
                ("pre_ple",      True,  True,  True,  True,  False, False, False, False),
                ("df2_mid",      True,  True,  True,  False, True,  False, False, False),
                ("dump_mid",     True,  True,  True,  False, False, True,  False, False),
                ("df2_last",     True,  False, True,  False, True,  False, False, False),
                ("dump_last",    True,  False, True,  False, False, True,  False, False),
                ("non_q4_mid",   False, True,  True,  False, False, False, False, False),
                ("non_q4_last",  False, False, True,  False, False, False, False, False),
            ]
            for label, q4_nn, lt_hi, lt_blk, ple, df2, dump, exp_s0, exp_s1 in cases[:7]:
                exp = exp_s1 if is_stage1 else exp_s0
                try:
                    got = eval_defer_expr(rhs, eng_var, q4_var, q4_nn, lt_hi, lt_blk, ple, df2, dump, local_bools)
                except Exception as exc:
                    errs.append(f"{tag}.3_UNPARSEABLE_DEFER_EXPR ({label}): {rhs!r} -> {exc}")
                    break
                if got != exp:
                    errs.append(
                        f"{tag}.3_DEFER_TRUTH_MISMATCH [{label}]: expected {exp}, got {got} for expr `{rhs}`"
                    )
        if not re.search(r"\bg_allow_defer_moe_combine\s*=\s*false\s*;", after_tail):
            errs.append(
                f"{tag}.3_NO_DEFER_RESET_FALSE: {func_name} MUST reset g_allow_defer_moe_combine = false after layer_tail()"
            )

    # --- R1.4 (stage0) vs R2.4 (stage1) Post-Loop Ordering ---
    post_loop = lam[loop_end:]
    if not is_stage1:
        if not re.search(r"\bflush_pending_moe_combine\s*\(\s*\)\s*;", post_loop):
            errs.append(f"R1.4_MISSING_STAGE0_FINAL_FLUSH: {func_name} must call flush_pending_moe_combine() after loop")
    else:
        m_out = re.search(rf"\b{re.escape(eng_var)}->output_rows\s*\(", post_loop)
        m_flush_all = list(re.finditer(r"\bflush_pending_moe_combine\s*\(\s*\)\s*;", post_loop))
        m_hn = re.search(rf"\b{re.escape(eng_var)}->seq_state\s*\([^)]*{re.escape(eng_var)}->hn_", post_loop)
        m_logits = re.search(r"\bsym_pp_gpu1_tail_logits\s*\(", post_loop)
        if not m_out:
            errs.append("R2.4_MISSING_OUTPUT_ROWS: stage1 missing output_rows()")
        if not m_hn:
            errs.append("R2.4_MISSING_HN_COPY: stage1 missing sequence-local hn_ D2D copy")
        if not m_logits:
            errs.append("R2.4_MISSING_TAIL_LOGITS: stage1 missing sym_pp_gpu1_tail_logits()")
        if m_out and m_hn and m_logits:
            # Must NOT flush before output_rows (that defeats last-layer defer into output_rows!)
            early_flushes = [m for m in m_flush_all if m.start() < m_out.start()]
            if early_flushes:
                errs.append(
                    "R2.4_EARLY_FLUSH_BEFORE_OUTPUT_ROWS: flush_pending_moe_combine() before output_rows() "
                    "kills last-layer deferred combine fusion!"
                )
            # Must flush STRICTLY BETWEEN output_rows() and hn_ D2D copy!
            mid_flushes = [m for m in m_flush_all if m_out.end() <= m.start() and m.end() <= m_hn.start()]
            if not mid_flushes:
                errs.append(
                    "R2.4_FLUSH_NOT_BETWEEN_OUTPUT_AND_HN: stage1 MUST call flush_pending_moe_combine() "
                    "strictly AFTER output_rows() and strictly BEFORE hn_ D2D copy (else stale e1->r_ poisons draft hn_!)"
                )
            if not (m_out.start() < m_hn.start() < m_logits.start()):
                errs.append("R2.4_BROKEN_TAIL_ORDER: expected output_rows < hn_ copy < sym_pp_gpu1_tail_logits")

    return errs


def _audit_upload_as_and_draft_step(clean_src: str) -> List[str]:
    """Audit R3.1, R3.2 (`musa_upload_as`) and R3.3 (`sym_pp_draft_step_fused_argmax`)."""
    errs: List[str] = []

    # --- R3.1 & R3.2: musa_upload_as selective blk.40 U4 ---
    up_body = extract_function_body(clean_src, "musa_upload_as")
    if up_body is None:
        errs.append("R3.1_MISSING_UPLOAD_AS: musa_upload_as not found")
    else:
        has_blk40_env = "HERD_MUSA_DRAFT_BLK40_U4" in up_body
        has_eh_mode = bool(
            re.search(r'HERD_MUSA_DRAFT_DENSE_U8', up_body)
            and re.search(r'(?:"eh"|\'e\')', up_body)
        )
        if not (has_blk40_env or has_eh_mode):
            errs.append(
                "R3.1_NO_SELECTIVE_BLK40_TOGGLE: musa_upload_as must support HERD_MUSA_DRAFT_BLK40_U4 "
                "or HERD_MUSA_DRAFT_DENSE_U8=eh selective mode"
            )
        else:
            # Build active selective env config depending on which toggle API the implementation supports
            selective_envs: List[Tuple[str, Dict[str, Optional[str]], int]] = []
            if has_blk40_env:
                selective_envs.append(("blk40_u4=1_hc8", {"HERD_MUSA_DRAFT_BLK40_U4": "1"}, 8))
                selective_envs.append(("blk40_u4=1_hc4", {"HERD_MUSA_DRAFT_BLK40_U4": "1"}, 4))
            if has_eh_mode:
                selective_envs.append(("dense_u8=eh_hc8", {"HERD_MUSA_DRAFT_DENSE_U8": "eh"}, 8))
                selective_envs.append(("dense_u8=eh_hc4", {"HERD_MUSA_DRAFT_DENSE_U8": "eh"}, 4))

            # Concrete Qwen4 blk.40 + nextn tensor suite
            tensors = [
                # (name, ggml_type, exp_default_hc8, exp_sel_hc8, exp_sel_hc4, exp_u8_off)
                ("nextn.eh_proj.weight",          "q4_K", False, False, False, True),
                ("blk.40.attn_q.weight",          "q4_K", False, True,  True,  True),
                ("blk.40.attn_output.weight",     "q4_K", False, True,  True,  True),
                ("blk.40.ffn_gate_shexp.weight",  "bf16", False, True,  True,  True),
                ("blk.40.ffn_up_shexp.weight",    "bf16", False, True,  True,  True),
                ("blk.40.ffn_down_shexp.weight",  "bf16", False, True,  True,  True),
                ("blk.40.hc_attn_down.weight",    "bf16", False, False, True,  False),
                ("blk.40.ffn_gate_inp.weight",    "f32",  False, False, False, False),
                ("blk.40.attn_k.weight",          "bf16", False, False, False, False),
            ]
            # Detect Wave X9-B default-ON selective blk.40 U4 (when HERD_MUSA_DRAFT_BLK40_U4="0" explicitly falls back to U8).
            default_selective_u4 = False
            try:
                got_def_q, _ = simulate_upload_as_decision(up_body, "blk.40.attn_q.weight", "q4_K", {}, hc_mode=8)
                got_off_q, _ = simulate_upload_as_decision(
                    up_body, "blk.40.attn_q.weight", "q4_K", {"HERD_MUSA_DRAFT_BLK40_U4": "0"}, hc_mode=8
                )
                default_selective_u4 = (got_def_q is True and got_off_q is False)
            except Exception:
                default_selective_u4 = False

            # Check default + degenerate/malformed envs (hc_mode=8): nextn.eh_proj MUST ALWAYS stay U8!
            for deg_name, deg_env in [
                ("default", {}),
                ("blk40_u4=0", {"HERD_MUSA_DRAFT_BLK40_U4": "0"}),
                ("dense_u8=empty", {"HERD_MUSA_DRAFT_DENSE_U8": ""}),
                ("dense_u8=e_trunc", {"HERD_MUSA_DRAFT_DENSE_U8": "e"}),
                ("dense_u8=invalid", {"HERD_MUSA_DRAFT_DENSE_U8": "bogus"}),
            ]:
                use_sel_exp = default_selective_u4 and deg_name != "blk40_u4=0"
                for tname, gtype, exp_def, exp_sel_hc8, _, _ in tensors:
                    try:
                        got_def, _ = simulate_upload_as_decision(up_body, tname, gtype, deg_env, hc_mode=8)
                    except Exception as exc:
                        errs.append(f"R3.2_UPLOAD_EVAL_ERROR [{deg_name}/{tname}]: {exc}")
                        break
                    if tname == "nextn.eh_proj.weight" and got_def is not False:
                        errs.append(
                            f"R3.2_DEFAULT_CRUSHES_NEXTN_EH [{deg_name}]: compressed {tname} to U4 (MTP collapse!)"
                        )
                    elif tname in (
                        "blk.40.attn_q.weight",
                        "blk.40.hc_attn_down.weight",
                        "blk.40.ffn_gate_inp.weight",
                        "blk.40.attn_k.weight",
                    ):
                        want_def = exp_sel_hc8 if use_sel_exp else exp_def
                        if got_def != want_def:
                            errs.append(f"R3.2_DEFAULT_WRONG_U4 [{deg_name}/{tname}]: expected {want_def}, got {got_def}")

            # Check selective env(s)
            for cfg_name, emap, hcm in selective_envs:
                for tname, gtype, _, exp_hc8, exp_hc4, _ in tensors:
                    exp = exp_hc4 if hcm == 4 else exp_hc8
                    try:
                        got, _ = simulate_upload_as_decision(up_body, tname, gtype, emap, hc_mode=hcm)
                    except Exception as exc:
                        errs.append(f"R3.2_UPLOAD_EVAL_ERROR [{cfg_name}/{tname}]: {exc}")
                        break
                    if got != exp:
                        errs.append(
                            f"R3.2_SELECTIVE_MISMATCH [{cfg_name}/{tname}]: expected use_u4={exp}, got {got}"
                        )

            # Check legacy HERD_MUSA_DRAFT_DENSE_U8=0 still disables draft U8 lock cleanly
            for tname, gtype, _, _, _, exp_off in tensors:
                try:
                    got_off, _ = simulate_upload_as_decision(
                        up_body, tname, gtype, {"HERD_MUSA_DRAFT_DENSE_U8": "0"}, hc_mode=8
                    )
                except Exception as exc:
                    errs.append(f"R3.2_UPLOAD_EVAL_ERROR [u8_off/{tname}]: {exc}")
                    break
                if got_off != exp_off:
                    errs.append(
                        f"R3.2_LEGACY_U8_OFF_REGRESSION [{tname}]: expected use_u4={exp_off}, got {got_off}"
                    )

    # --- R3.3: sym_pp_draft_step_fused_argmax DeferMoeCombineGuard ---
    dr_body = extract_function_body(clean_src, "sym_pp_draft_step_fused_argmax")
    if dr_body is None:
        errs.append("R3.3_MISSING_DRAFT_STEP: sym_pp_draft_step_fused_argmax not found")
    else:
        dr_lam = extract_exec_graph_lambda(dr_body)
        if dr_lam is None:
            errs.append("R3.3_MISSING_DRAFT_LAMBDA: sym_pp_exec_graph lambda missing in sym_pp_draft_step_fused_argmax")
        else:
            m_blk_att = re.search(r"\be->block_attend\s*\(", dr_lam)
            m_guard = re.search(r"\bDeferMoeCombineGuard\s+\w+\s*(?:\{\s*\}|\(\s*\))?\s*;", dr_lam)
            if not m_guard or (m_blk_att and m_guard.start() > m_blk_att.start()):
                errs.append(
                    "R3.3_DRAFT_STEP_NO_DEFER_GUARD: sym_pp_draft_step_fused_argmax graph lambda MUST declare "
                    "DeferMoeCombineGuard before block_attend() to unlock blk.40 PendingMulSigmoid"
                )
            # Must NEVER unconditionally set g_allow_defer_moe_combine = true inside draft_step.
            # Wave M10-A5 / M10-I safely allows `defer_head` ONLY when explicitly bounded to
            # `!df2_ && !dump && (window <= 2 || !save_own)` (where `save_own = need_own && window > 2`,
            # so `own` copy is skipped whenever deferred and `d_hc_head_` consumes pending combine directly).
            has_safe_save_own = bool(
                re.search(
                    r"\bbool\s+save_own\s*=\s*[^;]*\bneed_own\b[^;]*e->opt_\.window\s*(?:>\s*2|>=\s*3)",
                    dr_body,
                )
            )
            has_safe_defer_head = bool(
                re.search(
                    r"\bbool\s+defer_head\s*=\s*[^;]*!e->df2_[^;]*!e->opt_\.dump[^;]*e->opt_\.window\s*<=\s*2",
                    dr_body,
                )
                or (
                    has_safe_save_own
                    and re.search(
                        r"\bbool\s+defer_head\s*=\s*[^;]*!e->df2_[^;]*!e->opt_\.dump[^;]*!\s*save_own\b",
                        dr_body,
                    )
                )
            )
            for m_asg in re.finditer(r"\bg_allow_defer_moe_combine\s*=\s*([^;]+);", dr_lam):
                rhs = m_asg.group(1).strip()
                if rhs != "false" and not (rhs == "defer_head" and has_safe_defer_head):
                    errs.append(
                        f"R3.3_DRAFT_STEP_ILLEGAL_DEFER_COMBINE: draft_step sets g_allow_defer_moe_combine="
                        f"{rhs} (risks corrupting `own` / `d_hc_head_`!)"
                    )
            # Flush before `own` copy / `d_hc_head_`
            m_tail = re.search(r"\be->layer_tail\s*\(", dr_lam)
            m_own = re.search(r"\bcudaMemcpyAsync\s*\(\s*own\b", dr_lam)
            m_head = re.search(r"\be->gr_read\s*\(\s*e->d_hc_head_", dr_lam)
            anchor = m_own.start() if m_own else (m_head.start() if m_head else -1)
            if m_tail and anchor > 0:
                mid = dr_lam[m_tail.end():anchor]
                if not re.search(r"\bflush_pending_moe_combine\s*\(\s*\)\s*;", mid):
                    errs.append("R3.3_DRAFT_STEP_MISSING_FLUSH_BEFORE_OWN: missing flush between layer_tail and own/d_hc_head_")

    return errs


def audit_repo_source(raw_src: str) -> List[str]:
    """Run full R1..R3 static contract audit on `seams.cpp` text."""
    clean = strip_cpp_comments(raw_src)
    errs: List[str] = []
    errs.extend(_audit_packed_stage(clean, "sym_pp_packed_mtp_stage0", "e0", is_stage1=False))
    errs.extend(_audit_packed_stage(clean, "sym_pp_packed_mtp_stage1", "e1", is_stage1=True))
    errs.extend(_audit_upload_as_and_draft_step(clean))
    return errs


# ============================================================================
# 4. Multi-Stage Discrete-Event Simulator (Algorithm G Coordinates & CCT)
# ============================================================================

@dataclasses.dataclass(frozen=True)
class SimConfig:
    """Algorithm G orthogonal axes for Packed Batch-MTP + blk.40 simulation."""
    stage: str               # "GPU0", "GPU1", "DRAFT"
    tot_rows: int            # 2, 4, 8
    df2: bool = False
    opt_dump: bool = False
    out_fused: bool = True   # Whether output_rows() consumes g_pending_moe_combine
    fault_at: str = "none"   # "none", "layer_head", "moe_card"
    # Bug injection knobs (all False for compliant contract):
    bug_no_defer_guard: bool = False
    bug_no_rows_guard: bool = False
    bug_late_clear_rows_of: bool = False
    bug_s0_defer_last: bool = False
    bug_s0_defer_pre_ple: bool = False
    bug_s1_flush_after_hn: bool = False
    bug_s1_flush_before_out: bool = False
    bug_draft_defer_combine: bool = False
    bug_nextn_u4: bool = False
    selective_blk40_u4: bool = True


@dataclasses.dataclass(frozen=True)
class SimOutcome:
    """Compact observable outcome signature for table-driven CCT verification."""
    status: str              # "OK", "UNWOUND", "GRAPH_OOM", "STALE_RESIDUAL", "STALE_HN", "DANGLING_ROWS_OF", "LEAKED_MULSIG", "MTP_COLLAPSE"
    graph_nodes: int
    residual_exact: bool
    hn_exact: bool
    rows_of_clean: bool
    mulsig_restored: bool
    pending_clean: bool
    deferred_last_into_out: bool
    blk40_saved_mb: float
    mtp_acc_ok: bool


def simulate_packed_pipeline(cfg: SimConfig) -> SimOutcome:
    """Deterministic multi-stage simulator modeling Qwen4-35B-A3B (split=21, PLE@L1, L0..39 + blk.40)."""
    # Constants grounded in real S80 X-Ray & GGUF ledger:
    NODE_POOL_LIMIT = 350
    # Per-layer graph node counts:
    # - With SharedAppend + DeferMoeCombine + PendingMulSigmoid: ~11.5 nodes/layer -> 21L=242, 19L+tail=235
    # - Without clear rows_of_ (moe_sum_later=false -> loses SharedAppend) + no DeferMoeCombine + no mulsig:
    #   +11 nodes/layer -> 21L=470, 19L+tail=434 (exact S80 `InstantiateWithFlags err=1` observations!)
    g_allow_defer_moe_combine = False
    g_allow_defer_mulsig = False
    prev_mulsig = False
    pending_moe_combine: Optional[Tuple[int, float]] = None  # (layer_id, delta)
    pending_mulsig = False

    rows_of_ptr: Optional[str] = None
    n_rows_of = 0

    # Residual scalar tracker per logical state (represents exact sum of layer contributions)
    r_val = 100.0
    ref_r = 100.0
    hn_val: Optional[float] = None
    ref_hn: Optional[float] = None
    own_val: Optional[float] = None
    ref_own: Optional[float] = None
    stale_residual_seen = False
    deferred_last_into_out = False
    nodes = 0

    def flush_moe():
        nonlocal pending_moe_combine, r_val, nodes
        if pending_moe_combine is not None:
            _, delta = pending_moe_combine
            r_val += delta
            pending_moe_combine = None
            nodes += 1  # standalone moe_combine kernel

    def flush_mulsig():
        nonlocal pending_mulsig, nodes
        if pending_mulsig:
            pending_mulsig = False
            nodes += 1

    # Enter graph lambda
    if not cfg.bug_no_defer_guard:
        prev_mulsig = g_allow_defer_mulsig
        g_allow_defer_moe_combine = False
        g_allow_defer_mulsig = True

    unwound = False
    try:
        if cfg.stage in ("GPU0", "GPU1"):
            lo, hi = (0, 21) if cfg.stage == "GPU0" else (21, 40)
            ple_layers = {1}
            qsa_layers = {3, 7, 11, 15, 19, 23, 27, 31, 35, 39}

            for il in range(lo, hi):
                # Set rows_of_ before layer_head
                rows_of_ptr = f"stack_rows_{cfg.tot_rows}"
                n_rows_of = cfg.tot_rows

                if cfg.fault_at == "layer_head" and il == lo + 1:
                    raise RuntimeError("injected_layer_head_fault")

                # PLE layer reads e->r_ BEFORE hc_attn fused combine!
                if il in ple_layers:
                    if pending_moe_combine is not None:
                        # PLE key/value sees r_ WITHOUT previous layer's MoE residual!
                        stale_residual_seen = True
                    nodes += 2

                # hc_attn consumes pending_moe_combine if any
                if pending_moe_combine is not None:
                    _, delta = pending_moe_combine
                    r_val += delta
                    pending_moe_combine = None
                    nodes += 2  # fused moe_combine_norm_down + finish_up
                else:
                    nodes += 2  # norm_down + finish_up

                # GDN / QSA mixer
                if il in qsa_layers:
                    if g_allow_defer_mulsig:
                        pending_mulsig = True  # absorbed into wo!
                        nodes += 3
                        pending_mulsig = False
                    else:
                        nodes += 5  # extra mul_sigmoid + q8_1
                else:
                    nodes += 4

                # Reference residual adds attention residual
                attn_delta = 1.0 + 0.01 * il
                r_val += attn_delta
                ref_r += attn_delta

                # Clear rows_of_ right after layer_head unless bugged!
                if not cfg.bug_late_clear_rows_of:
                    rows_of_ptr = None
                    n_rows_of = 0

                # Qwen4::moe_sum_later(n) requires rows_of_ == nullptr && !opt_dump
                moe_sum_later = (rows_of_ptr is None) and (not cfg.opt_dump) and (1 <= cfg.tot_rows <= 8)
                shared_append = moe_sum_later

                if cfg.fault_at == "moe_card" and il == lo + 1:
                    raise RuntimeError("injected_moe_card_fault")

                if shared_append:
                    nodes += 4  # hc_ffn(2) + router(1) + gu_dedup(1) + down_dedup(1) - fused
                else:
                    # Without SharedAppend: sh_gu + sh_down + mul_sigmoid + moe_sum + q4_gr_write + extra route
                    nodes += 14

                moe_delta = 2.0 + 0.02 * il
                ref_r += moe_delta

                nxt = il + 1
                if cfg.stage == "GPU0":
                    allow_defer = (not cfg.df2) and (not cfg.opt_dump)
                    if not cfg.bug_s0_defer_last:
                        allow_defer = allow_defer and (nxt < hi)
                    if not cfg.bug_s0_defer_pre_ple:
                        allow_defer = allow_defer and (nxt not in ple_layers)
                else:
                    allow_defer = (not cfg.df2) and (not cfg.opt_dump) and (
                        (nxt not in ple_layers) if (nxt < hi) else True
                    )
                g_allow_defer_moe_combine = allow_defer

                # layer_tail -> q4_moe_combine_gr_write
                if g_allow_defer_moe_combine:
                    flush_moe()
                    pending_moe_combine = (il, moe_delta)
                else:
                    flush_moe()
                    r_val += moe_delta
                    nodes += 1
                g_allow_defer_moe_combine = False

                if cfg.bug_late_clear_rows_of:
                    rows_of_ptr = None
                    n_rows_of = 0

            if cfg.stage == "GPU0":
                # GPU0 sends e0->r_ to GPU1: if last layer was illegally deferred and NOT flushed, stale!
                # Even if flushed after loop, GPU0 must not defer last layer in the first place.
                if pending_moe_combine is not None:
                    # Contract violation: last layer was deferred on GPU0 before DMA!
                    stale_residual_seen = True
                flush_moe()
            else:
                # GPU1 tail: output_rows -> flush -> hn_ copy -> tail_logits
                if cfg.bug_s1_flush_before_out:
                    flush_moe()

                # output_rows
                if pending_moe_combine is not None and cfg.out_fused:
                    _, delta = pending_moe_combine
                    r_val += delta
                    pending_moe_combine = None
                    deferred_last_into_out = True
                nodes += 2

                if not cfg.bug_s1_flush_after_hn and not cfg.bug_s1_flush_before_out:
                    flush_moe()

                # hn_ D2D copy reads e1->r_
                hn_val = r_val
                ref_hn = ref_r
                nodes += 2  # hn_ copy + lm_head

                if cfg.bug_s1_flush_after_hn:
                    flush_moe()

        else:
            # DRAFT (blk.40) stage
            if g_allow_defer_mulsig:
                nodes += 24  # PendingMulSigmoid active + blk.40 U4 SharedAppend
            else:
                nodes += 29
            moe_delta = 3.5
            ref_r += moe_delta
            if cfg.bug_draft_defer_combine:
                pending_moe_combine = (40, moe_delta)
            else:
                r_val += moe_delta
            # own copy reads e->r_
            own_val = r_val
            ref_own = ref_r
            if pending_moe_combine is not None:
                stale_residual_seen = True
                flush_moe()
    except RuntimeError:
        unwound = True
    finally:
        # RAII guards unwind
        if not cfg.bug_no_rows_guard:
            rows_of_ptr = None
            n_rows_of = 0
        if not cfg.bug_no_defer_guard:
            flush_mulsig()
            flush_moe()
            g_allow_defer_moe_combine = False
            g_allow_defer_mulsig = prev_mulsig

    # Upload / acceptance model for blk.40
    blk40_saved_mb = 0.0
    mtp_acc_ok = True
    if cfg.bug_nextn_u4:
        blk40_saved_mb = 18.4
        mtp_acc_ok = False  # Real S80 observation: 87-97% -> 0-20%!
    elif cfg.selective_blk40_u4:
        blk40_saved_mb = 14.2  # attn_q(8.4) + attn_output(4.2) + shexp(1.6)
        mtp_acc_ok = True

    residual_exact = (not stale_residual_seen) and (abs(r_val - ref_r) < 1e-6)
    hn_exact = True if ref_hn is None else (abs((hn_val or 0.0) - ref_hn) < 1e-6)
    own_exact = True if ref_own is None else (abs((own_val or 0.0) - ref_own) < 1e-6)
    rows_clean = (rows_of_ptr is None) and (n_rows_of == 0)
    mulsig_restored = (g_allow_defer_mulsig == prev_mulsig)
    pending_clean = (pending_moe_combine is None) and (not pending_mulsig)

    if not mtp_acc_ok:
        status = "MTP_COLLAPSE"
    elif unwound:
        if not rows_clean:
            status = "DANGLING_ROWS_OF"
        elif not mulsig_restored:
            status = "LEAKED_MULSIG"
        else:
            status = "UNWOUND"
    elif not hn_exact:
        status = "STALE_HN"
    elif not residual_exact or not own_exact:
        status = "STALE_RESIDUAL"
    elif not mulsig_restored:
        status = "LEAKED_MULSIG"
    elif nodes > NODE_POOL_LIMIT:
        status = "GRAPH_OOM"
    else:
        status = "OK"

    return SimOutcome(
        status=status,
        graph_nodes=nodes,
        residual_exact=residual_exact and own_exact,
        hn_exact=hn_exact,
        rows_of_clean=rows_clean,
        mulsig_restored=mulsig_restored,
        pending_clean=pending_clean,
        deferred_last_into_out=deferred_last_into_out,
        blk40_saved_mb=blk40_saved_mb,
        mtp_acc_ok=mtp_acc_ok,
    )


# ============================================================================
# 5. Meta-QA Synthetic Fixtures (2 Golden Styles + 16 Single-Fault Mutants)
# ============================================================================

GOLDEN_STYLE_A = r"""
Dev musa_upload_as(Engine* e, const strata::TensorInfo* t, const std::string& name, int64_t n_in, int64_t n_out,
                   Engine::Want want, float (*fix)(float)) {
    const bool is_output = (name == "output.weight");
    const bool is_hc = (name.find("hc_") != std::string::npos);
    const bool is_shexp = (name.find("_shexp") != std::string::npos);
    const bool is_beta_alpha = (name.find("ssm_beta_alpha") != std::string::npos);
    const bool is_router = (name.find("ffn_gate_inp") != std::string::npos) && !is_shexp;
    const bool is_nextn = (name.find("nextn.") != std::string::npos);
    const std::string draft_blk_prefix = (e && e->n_layer_ > 0) ? ("blk." + std::to_string(e->n_layer_) + ".") : std::string();
    const bool is_draft_blk40 = (!draft_blk_prefix.empty() && name.rfind(draft_blk_prefix, 0) == 0);
    const bool is_draft_block = is_nextn || is_draft_blk40;
    static const bool draft_dense_u8_on = [] {
        const char* v = std::getenv("HERD_MUSA_DRAFT_DENSE_U8");
        return !(v && v[0] == '0');
    }();
    static const bool draft_blk40_u4_on = [] {
        const char* v = std::getenv("HERD_MUSA_DRAFT_BLK40_U4");
        return v && v[0] == '1';
    }();
    bool use_u4 = false;
    if (u4_dense_on && gm::imma_u4_eligible_shape(int(n_in), n_out_pad)) {
        if (is_output) use_u4 = (output_mode == 4);
        else if (is_nextn && draft_dense_u8_on) use_u4 = false;
        else if (is_draft_blk40 && draft_dense_u8_on && !draft_blk40_u4_on) use_u4 = false;
        else if (is_hc) use_u4 = (hc_mode == 4);
        else if (is_beta_alpha || is_router) use_u4 = false;
        else use_u4 = is_large_u4_candidate;
    }
    return Dev{};
}

bool sym_pp_draft_step_fused_argmax(Qwen4* e, int32_t token, int i,
                                    Likeliest* d_dst, Likeliest* h_dst,
                                    int dst_slot, int host_slot,
                                    int split_blocks = 0) {
    sym_pp_exec_graph(e, wkey, allow_graph, [&] {
        struct WholeRecGuard {
            bool& on;
            bool prev;
            ~WholeRecGuard() { on = prev; }
        } wrg{e->whole_rec_, e->whole_rec_};
        DeferMoeCombineGuard dmcg{};
        e->whole_rec_ = e->recording_;
        flush_pending_moe_combine();
        g_allow_defer_moe_combine = false;
        e->gr_read(B.hc_attn, e->r_, e->xn_, e->xq_, e->gr_inj_attn_, 1);
        e->block_attend(pos, 1);
        e->moe_shared(L, il, 1);
        e->moe_card(L, il, 1, false, -1, 0, false);
        e->layer_tail(L, il, 1);
        flush_pending_moe_combine();
        if (e->opt_.window > 2) {
            (void)cudaMemcpyAsync(own, e->r_, size_t(e->hc_dim_) * sizeof(float), cudaMemcpyDeviceToDevice, st);
        }
        e->gr_read(e->d_hc_head_, e->r_, e->xn_, e->xq_, nullptr, 1);
    });
    return true;
}

bool sym_pp_packed_mtp_stage0(Engine* e0, const int* seqs, const int32_t* const* slot_toks,
                              const int* wlens, float* const* snaps0, int m, int mb_slot, int prev_mb_slot) {
    sym_pp_exec_graph(e0, wkey, whole_ok, [&] {
        struct WholeRecGuard {
            bool& on;
            bool prev;
            ~WholeRecGuard() { on = prev; }
        } wrg{e0->whole_rec_, e0->whole_rec_};
        struct RowsOfResetGuard {
            Engine* eng;
            ~RowsOfResetGuard() {
                eng->rows_of_ = nullptr;
                eng->n_rows_of_ = 0;
            }
        } rrg{e0};
        DeferMoeCombineGuard dmcg{};
        auto* q4_0 = dynamic_cast<Qwen4*>(e0);
        e0->whole_rec_ = true;
        for (int il = e0->lo_; il < e0->hi_; il = e0->next_layer(il)) {
            Layer& L = e0->layers_[size_t(il)];
            e0->rows_of_ = rows.data();
            e0->n_rows_of_ = tot_rows;
            e0->layer_head(L, il, tot_rows);
            e0->rows_of_ = nullptr;
            e0->n_rows_of_ = 0;
            if (!L.moe) continue;
            e0->moe_shared(L, il, tot_rows);
            e0->moe_card(L, il, tot_rows, false, -1, 0, false);
            const int nxt = e0->next_layer(il);
            g_allow_defer_moe_combine =
                (q4_0 != nullptr && nxt < e0->hi_ && nxt < int(q4_0->blocks_.size()) &&
                 !q4_0->blocks_[size_t(nxt)].has_ple && !q4_0->df2_ && !e0->opt_.dump);
            e0->layer_tail(L, il, tot_rows);
            g_allow_defer_moe_combine = false;
        }
        flush_pending_moe_combine();
    });
    if (!gm::sym_pp_send_r_async(mb_slot, e0->r_, r_bytes, e0->st_, nullptr)) return false;
    return true;
}

bool sym_pp_packed_mtp_stage1(Engine* e1, const int* seqs, const int32_t* const* slot_toks,
                              const int* wlens, float* const* snaps1, int m, int mb_slot) {
    auto* q4_1 = dynamic_cast<Qwen4*>(e1);
    sym_pp_exec_graph(e1, wkey, whole_ok, [&] {
        struct WholeRecGuard {
            bool& on;
            bool prev;
            ~WholeRecGuard() { on = prev; }
        } wrg{e1->whole_rec_, e1->whole_rec_};
        struct RowsOfResetGuard {
            Engine* eng;
            ~RowsOfResetGuard() {
                eng->rows_of_ = nullptr;
                eng->n_rows_of_ = 0;
            }
        } rrg{e1};
        DeferMoeCombineGuard dmcg{};
        e1->whole_rec_ = true;
        for (int il = e1->lo_; il < e1->hi_; il = e1->next_layer(il)) {
            Layer& L = e1->layers_[size_t(il)];
            e1->rows_of_ = rows.data();
            e1->n_rows_of_ = tot_rows;
            e1->layer_head(L, il, tot_rows);
            e1->rows_of_ = nullptr;
            e1->n_rows_of_ = 0;
            if (!L.moe) continue;
            e1->moe_shared(L, il, tot_rows);
            e1->moe_card(L, il, tot_rows, false, -1, 0, false);
            const int nxt = e1->next_layer(il);
            g_allow_defer_moe_combine =
                (q4_1 != nullptr && !q4_1->df2_ && !e1->opt_.dump &&
                 (nxt < e1->hi_ ? (nxt < int(q4_1->blocks_.size()) && !q4_1->blocks_[size_t(nxt)].has_ple) : true));
            e1->layer_tail(L, il, tot_rows);
            g_allow_defer_moe_combine = false;
        }
        e1->output_rows(0, tot_rows, e1->xn_);
        flush_pending_moe_combine();
        if (e1->draft_ && e1->hn_) {
            (void)cudaMemcpyAsync(e1->seq_state(seqs[0], e1->hn_) + dh, e1->r_, dh * sizeof(float), cudaMemcpyDeviceToDevice, st1);
        }
        sym_pp_gpu1_tail_logits(e1, tot_rows, true, false, st1, 0, false);
    });
    return true;
}
"""

# Style B: equivalent alternative implementation (HERD_MUSA_DRAFT_DENSE_U8=eh mode,
# custom RAII guard name, g_allow_defer_moe_combine set before moe_card, q4->opt_.dump).
GOLDEN_STYLE_B = r"""
Dev musa_upload_as(Engine* e, const strata::TensorInfo* t, const std::string& name, int64_t n_in, int64_t n_out,
                   Engine::Want want, float (*fix)(float)) {
    const bool is_output = (name == "output.weight");
    const bool is_hc = (name.find("hc_") != std::string::npos);
    const bool is_shexp = (name.find("_shexp") != std::string::npos);
    const bool is_beta_alpha = (name.find("ssm_beta_alpha") != std::string::npos);
    const bool is_router = (name.find("ffn_gate_inp") != std::string::npos) && !is_shexp;
    const bool is_nextn = (name.find("nextn.") != std::string::npos);
    const std::string draft_blk_prefix = (e && e->n_layer_ > 0) ? ("blk." + std::to_string(e->n_layer_) + ".") : std::string();
    const bool is_blk40 = (!draft_blk_prefix.empty() && name.rfind(draft_blk_prefix, 0) == 0);
    static const int draft_u8_mode = [] {
        if (const char* v = std::getenv("HERD_MUSA_DRAFT_BLK40_U4"); v && v[0] == '1') return 2;
        const char* v = std::getenv("HERD_MUSA_DRAFT_DENSE_U8");
        if (v && v[0] == '0') return 0;
        if (v && std::strcmp(v, "eh") == 0) return 2;
        return 1;
    }();
    bool use_u4 = false;
    if (u4_dense_on && gm::imma_u4_eligible_shape(int(n_in), n_out_pad)) {
        const bool lock_u8 = (draft_u8_mode == 1 && (is_nextn || is_blk40)) ||
                             (draft_u8_mode == 2 && is_nextn);
        if (is_output) use_u4 = (output_mode == 4);
        else if (lock_u8) use_u4 = false;
        else if (is_hc) use_u4 = (hc_mode == 4);
        else if (is_beta_alpha || is_router) use_u4 = false;
        else use_u4 = is_large_u4_candidate;
    }
    return Dev{};
}

bool sym_pp_draft_step_fused_argmax(Qwen4* e, int32_t token, int i,
                                    Likeliest* d_dst, Likeliest* h_dst,
                                    int dst_slot, int host_slot,
                                    int split_blocks = 0) {
    sym_pp_exec_graph(e, wkey, allow_graph, [&] {
        DeferMoeCombineGuard defer_guard;
        e->block_attend(pos, 1);
        e->layer_tail(L, il, 1);
        flush_pending_moe_combine();
        if (e->opt_.window > 2) {
            (void)cudaMemcpyAsync(own, e->r_, size_t(e->hc_dim_) * sizeof(float), cudaMemcpyDeviceToDevice, st);
        }
        e->gr_read(e->d_hc_head_, e->r_, e->xn_, e->xq_, nullptr, 1);
    });
    return true;
}

bool sym_pp_packed_mtp_stage0(Engine* e0, const int* seqs, const int32_t* const* slot_toks,
                              const int* wlens, float* const* snaps0, int m, int mb_slot, int prev_mb_slot) {
    sym_pp_exec_graph(e0, wkey, whole_ok, [&] {
        DeferMoeCombineGuard guard0{};
        struct PackedRowsGuard {
            Engine* ptr;
            ~PackedRowsGuard() {
                ptr->rows_of_ = nullptr;
                ptr->n_rows_of_ = 0;
            }
        };
        PackedRowsGuard prg(e0);
        auto* q4_0 = dynamic_cast<Qwen4*>(e0);
        for (int il = e0->lo_; il < e0->hi_; il = e0->next_layer(il)) {
            Layer& L = e0->layers_[size_t(il)];
            e0->rows_of_ = rows.data();
            e0->n_rows_of_ = tot_rows;
            e0->layer_head(L, il, tot_rows);
            e0->rows_of_ = nullptr;
            e0->n_rows_of_ = 0;
            if (!L.moe) continue;
            const int nxt = e0->next_layer(il);
            g_allow_defer_moe_combine =
                (q4_0 && !q4_0->df2_ && !q4_0->opt_.dump &&
                 nxt < e0->hi_ && size_t(nxt) < q4_0->blocks_.size() &&
                 !q4_0->blocks_[size_t(nxt)].has_ple);
            e0->moe_shared(L, il, tot_rows);
            e0->moe_card(L, il, tot_rows, false, -1, 0, false);
            e0->layer_tail(L, il, tot_rows);
            g_allow_defer_moe_combine = false;
        }
        flush_pending_moe_combine();
    });
    if (!gm::sym_pp_send_r_async(mb_slot, e0->r_, r_bytes, e0->st_, nullptr)) return false;
    return true;
}

bool sym_pp_packed_mtp_stage1(Engine* e1, const int* seqs, const int32_t* const* slot_toks,
                              const int* wlens, float* const* snaps1, int m, int mb_slot) {
    sym_pp_exec_graph(e1, wkey, whole_ok, [&] {
        DeferMoeCombineGuard guard1{};
        struct PackedRowsGuard {
            Engine* ptr;
            ~PackedRowsGuard() {
                ptr->rows_of_ = nullptr;
                ptr->n_rows_of_ = 0;
            }
        } prg{e1};
        auto* q4_1 = dynamic_cast<Qwen4*>(e1);
        for (int il = e1->lo_; il < e1->hi_; il = e1->next_layer(il)) {
            Layer& L = e1->layers_[size_t(il)];
            e1->rows_of_ = rows.data();
            e1->n_rows_of_ = tot_rows;
            e1->layer_head(L, il, tot_rows);
            e1->rows_of_ = nullptr;
            e1->n_rows_of_ = 0;
            if (!L.moe) continue;
            const int nxt = e1->next_layer(il);
            g_allow_defer_moe_combine =
                (q4_1 && !q4_1->df2_ && !q4_1->opt_.dump &&
                 (nxt >= e1->hi_ || (size_t(nxt) < q4_1->blocks_.size() && !q4_1->blocks_[size_t(nxt)].has_ple)));
            e1->moe_shared(L, il, tot_rows);
            e1->moe_card(L, il, tot_rows, false, -1, 0, false);
            e1->layer_tail(L, il, tot_rows);
            g_allow_defer_moe_combine = false;
        }
        e1->output_rows(0, tot_rows, e1->xn_);
        flush_pending_moe_combine();
        if (e1->draft_ && e1->hn_) {
            (void)cudaMemcpyAsync(e1->seq_state(seqs[0], e1->hn_) + dh, e1->r_, dh * sizeof(float), cudaMemcpyDeviceToDevice, st1);
        }
        sym_pp_gpu1_tail_logits(e1, tot_rows, true, false, st1, 0, false);
    });
    return true;
}
"""


def _build_mutants(base: str) -> List[Tuple[str, str, str]]:
    """Return 16 single-fault mutants `(name, expected_error_prefix, mutated_src)`."""
    def replace_in_func(src: str, func: str, old: str, new: str) -> str:
        idx = src.index(func)
        sub_idx = src.index(old, idx)
        return src[:sub_idx] + new + src[sub_idx + len(old):]

    return [
        (
            "M01_S0_NO_DEFER_GUARD",
            "R1.1_NO_DEFER_GUARD",
            replace_in_func(base, "sym_pp_packed_mtp_stage0", "DeferMoeCombineGuard dmcg{};", ""),
        ),
        (
            "M02_S0_NO_ROWS_GUARD",
            "R1.1_NO_ROWS_OF_RAII_GUARD",
            replace_in_func(base, "sym_pp_packed_mtp_stage0", "eng->rows_of_ = nullptr;", "// leak"),
        ),
        (
            "M03_S0_LATE_CLEAR_ROWS_OF",
            "R1.2_LATE_OR_CONDITIONAL_ROWS_OF_CLEAR",
            replace_in_func(
                base,
                "sym_pp_packed_mtp_stage0",
                "e0->rows_of_ = nullptr;\n            e0->n_rows_of_ = 0;\n            if (!L.moe) continue;",
                "if (!L.moe) { e0->rows_of_ = nullptr; e0->n_rows_of_ = 0; continue; }",
            ),
        ),
        (
            "M04_S0_ALLOW_LAST_LAYER_DEFER",
            "R1.3_DEFER_TRUTH_MISMATCH [last_layer]",
            replace_in_func(
                base,
                "sym_pp_packed_mtp_stage0",
                "nxt < e0->hi_ && nxt < int(q4_0->blocks_.size()) &&\n                 !q4_0->blocks_[size_t(nxt)].has_ple",
                "(nxt < e0->hi_ ? (nxt < int(q4_0->blocks_.size()) && !q4_0->blocks_[size_t(nxt)].has_ple) : true)",
            ),
        ),
        (
            "M05_S0_MISSING_PLE_GUARD",
            "R1.3_DEFER_TRUTH_MISMATCH [pre_ple]",
            replace_in_func(base, "sym_pp_packed_mtp_stage0", "!q4_0->blocks_[size_t(nxt)].has_ple && ", ""),
        ),
        (
            "M06_S0_MISSING_DF2_GUARD",
            "R1.3_DEFER_TRUTH_MISMATCH [df2_mid]",
            replace_in_func(base, "sym_pp_packed_mtp_stage0", "!q4_0->df2_ && ", ""),
        ),
        (
            "M07_S0_NO_RESET_ALLOW_FALSE",
            "R1.3_NO_DEFER_RESET_FALSE",
            replace_in_func(base, "sym_pp_packed_mtp_stage0", "g_allow_defer_moe_combine = false;", ""),
        ),
        (
            "M08_S1_NO_DEFER_GUARD",
            "R2.1_NO_DEFER_GUARD",
            replace_in_func(base, "sym_pp_packed_mtp_stage1", "DeferMoeCombineGuard dmcg{};", ""),
        ),
        (
            "M09_S1_LATE_CLEAR_ROWS_OF",
            "R2.2_LATE_OR_CONDITIONAL_ROWS_OF_CLEAR",
            replace_in_func(
                base,
                "sym_pp_packed_mtp_stage1",
                "e1->rows_of_ = nullptr;\n            e1->n_rows_of_ = 0;\n            if (!L.moe) continue;",
                "if (!L.moe) continue;",
            ),
        ),
        (
            "M10_S1_FORBID_LAST_LAYER_DEFER",
            "R2.3_DEFER_TRUTH_MISMATCH [last_layer]",
            replace_in_func(
                base,
                "sym_pp_packed_mtp_stage1",
                "(nxt < e1->hi_ ? (nxt < int(q4_1->blocks_.size()) && !q4_1->blocks_[size_t(nxt)].has_ple) : true)",
                "(nxt < e1->hi_ && nxt < int(q4_1->blocks_.size()) && !q4_1->blocks_[size_t(nxt)].has_ple)",
            ),
        ),
        (
            "M11_S1_FLUSH_AFTER_HN_COPY",
            "R2.4_FLUSH_NOT_BETWEEN_OUTPUT_AND_HN",
            replace_in_func(
                base,
                "sym_pp_packed_mtp_stage1",
                "e1->output_rows(0, tot_rows, e1->xn_);\n        flush_pending_moe_combine();\n        if (e1->draft_ && e1->hn_) {\n            (void)cudaMemcpyAsync(e1->seq_state(seqs[0], e1->hn_) + dh, e1->r_, dh * sizeof(float), cudaMemcpyDeviceToDevice, st1);\n        }",
                "e1->output_rows(0, tot_rows, e1->xn_);\n        if (e1->draft_ && e1->hn_) {\n            (void)cudaMemcpyAsync(e1->seq_state(seqs[0], e1->hn_) + dh, e1->r_, dh * sizeof(float), cudaMemcpyDeviceToDevice, st1);\n        }\n        flush_pending_moe_combine();",
            ),
        ),
        (
            "M12_S1_FLUSH_BEFORE_OUTPUT_ROWS",
            "R2.4_EARLY_FLUSH_BEFORE_OUTPUT_ROWS",
            replace_in_func(
                base,
                "sym_pp_packed_mtp_stage1",
                "e1->output_rows(0, tot_rows, e1->xn_);\n        flush_pending_moe_combine();",
                "flush_pending_moe_combine();\n        e1->output_rows(0, tot_rows, e1->xn_);\n        flush_pending_moe_combine();",
            ),
        ),
        (
            "M13_UPLOAD_NO_SELECTIVE_TOGGLE",
            "R3.1_NO_SELECTIVE_BLK40_TOGGLE",
            replace_in_func(
                base,
                "musa_upload_as",
                '    static const bool draft_blk40_u4_on = [] {\n        const char* v = std::getenv("HERD_MUSA_DRAFT_BLK40_U4");\n        return v && v[0] == \'1\';\n    }();\n',
                "",
            ).replace("&& !draft_blk40_u4_on", ""),
        ),
        (
            "M14_UPLOAD_CRUSHES_NEXTN_EH",
            "R3.2_SELECTIVE_MISMATCH [blk40_u4=1_hc8/nextn.eh_proj.weight]",
            replace_in_func(
                base,
                "musa_upload_as",
                "else if (is_nextn && draft_dense_u8_on) use_u4 = false;",
                "else if (is_nextn && draft_dense_u8_on && !draft_blk40_u4_on) use_u4 = false;",
            ),
        ),
        (
            "M15_UPLOAD_FORCES_ROUTER_HC_U4",
            "R3.2_SELECTIVE_MISMATCH [blk40_u4=1_hc8/blk.40.hc_attn_down.weight]",
            replace_in_func(
                base,
                "musa_upload_as",
                "else if (is_draft_blk40 && draft_dense_u8_on && !draft_blk40_u4_on) use_u4 = false;",
                "else if (is_draft_blk40 && draft_blk40_u4_on) use_u4 = true;\n        else if (is_draft_blk40 && draft_dense_u8_on) use_u4 = false;",
            ),
        ),
        (
            "M16_DRAFT_STEP_NO_DEFER_GUARD",
            "R3.3_DRAFT_STEP_NO_DEFER_GUARD",
            replace_in_func(base, "sym_pp_draft_step_fused_argmax", "DeferMoeCombineGuard dmcg{};", ""),
        ),
        (
            "M17_DRAFT_STEP_ILLEGAL_DEFER_COMBINE",
            "R3.3_DRAFT_STEP_ILLEGAL_DEFER_COMBINE",
            replace_in_func(base, "sym_pp_draft_step_fused_argmax", "g_allow_defer_moe_combine = false;", "g_allow_defer_moe_combine = true;"),
        ),
        (
            "M18_UPLOAD_TRUNC_E_WRONG_U4",
            "R3.2_DEFAULT_WRONG_U4 [dense_u8=e_trunc/blk.40.attn_q.weight]",
            replace_in_func(
                base,
                "musa_upload_as",
                'return v && v[0] == \'1\';',
                'const char* u = std::getenv("HERD_MUSA_DRAFT_DENSE_U8"); return (v && v[0] == \'1\') || (u && u[0] == \'e\');',
            ),
        ),
    ]


# ============================================================================
# 6. UnitTest Suite (CCT Matrix, Adversarial Counterexamples, Meta-QA, Live Repo)
# ============================================================================

class TestWaveM4DAndBlk40U4(unittest.TestCase):

    def test_cct_algorithm_g_matrix(self) -> None:
        """Compact table-driven 18-row CCT matrix covering 2^12 interactions & Algorithm G collisions."""
        # Each row: (name, req_subset, SimConfig, expected_status, expect_deferred_last, max_nodes)
        cct_table: Sequence[Tuple[str, str, SimConfig, str, bool, int]] = [
            # Compliant B=2/4/8 GPU0 & GPU1 & DRAFT core slices
            ("C01_G0_B4_NOMINAL",       "R1.1,R1.2,R1.3,R1.4", SimConfig("GPU0", 4),                             "OK",             False, 260),
            ("C02_G0_B8_NOMINAL",       "R1.1,R1.2,R1.3,R1.4", SimConfig("GPU0", 8),                             "OK",             False, 260),
            ("C03_G0_B2_DEGENERATE",    "R1.1,R1.2,R1.3,R1.4", SimConfig("GPU0", 2),                             "OK",             False, 260),
            ("C04_G1_B4_FUSED_OUT",     "R2.1,R2.2,R2.3,R2.4", SimConfig("GPU1", 4, out_fused=True),             "OK",             True,  250),
            # Algorithm G collision witness: same subset, out_fused=False proves flush MUST happen before hn_ copy!
            ("C05_G1_B4_FALLBACK_OUT",  "R2.1,R2.2,R2.3,R2.4", SimConfig("GPU1", 4, out_fused=False),            "OK",             False, 250),
            ("C06_G1_B8_FUSED_OUT",     "R2.1,R2.2,R2.3,R2.4", SimConfig("GPU1", 8, out_fused=True),             "OK",             True,  250),
            ("C07_G0_DF2_DISABLES",     "R1.3",                SimConfig("GPU0", 4, df2=True),                   "OK",             False, 275),
            ("C08_G1_DF2_DISABLES",     "R2.3",                SimConfig("GPU1", 4, df2=True, out_fused=True),   "OK",             False, 270),
            ("C09_G0_DUMP_DISABLES",    "R1.2,R1.3",           SimConfig("GPU0", 4, opt_dump=True),              "GRAPH_OOM",      False, 500),
            ("C10_G1_DUMP_DISABLES",    "R2.2,R2.3",           SimConfig("GPU1", 4, opt_dump=True),              "GRAPH_OOM",      False, 500),
            ("C11_DRAFT_BLK40_U4_OK",   "R3.1,R3.2,R3.3",      SimConfig("DRAFT", 1, selective_blk40_u4=True),   "OK",             False, 30),
            ("C12_DRAFT_LEGACY_U8_OK",  "R3.2,R3.3",           SimConfig("DRAFT", 1, selective_blk40_u4=False),  "OK",             False, 30),
            # Exception-unwind cleanup interactions (fault + cleanup pairs)
            ("C13_G0_THROW_HEAD_CLEAN", "R1.1",                SimConfig("GPU0", 4, fault_at="layer_head"),      "UNWOUND",        False, 350),
            ("C14_G0_THROW_MOE_CLEAN",  "R1.1",                SimConfig("GPU0", 4, fault_at="moe_card"),        "UNWOUND",        False, 350),
            ("C15_G1_THROW_HEAD_CLEAN", "R2.1",                SimConfig("GPU1", 4, fault_at="layer_head"),      "UNWOUND",        False, 350),
            ("C16_G1_THROW_MOE_CLEAN",  "R2.1",                SimConfig("GPU1", 4, fault_at="moe_card"),        "UNWOUND",        False, 350),
            # Multi-requirement negative interactions (proving distinct failure modes)
            ("C17_G1_FLUSH_AFTER_HN_FUSED_HIDES_BUG",
             "R2.4(collision-A)", SimConfig("GPU1", 4, out_fused=True,  bug_s1_flush_after_hn=True),             "OK",             True,  250),
            ("C18_G1_FLUSH_AFTER_HN_FALLBACK_CAUGHT",
             "R2.4(collision-B)", SimConfig("GPU1", 4, out_fused=False, bug_s1_flush_after_hn=True),             "STALE_HN",       False, 250),
        ]

        for name, subset, cfg, exp_status, exp_def_last, max_nodes in cct_table:
            with self.subTest(case=name, subset=subset):
                res = simulate_packed_pipeline(cfg)
                self.assertEqual(res.status, exp_status, f"{name}: got {res}")
                self.assertEqual(res.deferred_last_into_out, exp_def_last, f"{name}: deferred_last mismatch")
                self.assertLessEqual(res.graph_nodes, max_nodes, f"{name}: nodes {res.graph_nodes} > {max_nodes}")
                if exp_status == "OK":
                    self.assertTrue(res.residual_exact and res.hn_exact and res.rows_of_clean and res.mulsig_restored and res.pending_clean)
                if exp_status == "UNWOUND":
                    self.assertTrue(res.rows_of_clean and res.mulsig_restored and res.pending_clean)

    def test_adversarial_counterexamples(self) -> None:
        """8 constructive counterexamples proving every classic DevOps shortcut fails loudly."""
        counterexamples = [
            # CE1: Missing early rows_of_ clear -> 470-node MUSA Graph pool OOM (exact real S80 failure!)
            ("CE1_470_NODE_OOM",        SimConfig("GPU0", 4, bug_late_clear_rows_of=True, bug_no_defer_guard=True), "GRAPH_OOM"),
            # CE2: GPU0 defers last layer L20 -> DMA sends e0->r_ missing L20 MoE residual
            ("CE2_S0_DEFER_LAST",       SimConfig("GPU0", 4, bug_s0_defer_last=True),                               "STALE_RESIDUAL"),
            # CE3: GPU0 defers L0 before PLE@L1 -> PLE key/val reads stale e0->r_ missing L0 MoE residual
            ("CE3_S0_DEFER_PRE_PLE",    SimConfig("GPU0", 4, bug_s0_defer_pre_ple=True),                            "STALE_RESIDUAL"),
            # CE4: GPU1 flushes AFTER hn_ copy under fallback output_rows -> draft hn_ permanently corrupted
            ("CE4_S1_STALE_HN",         SimConfig("GPU1", 4, out_fused=False, bug_s1_flush_after_hn=True),          "STALE_HN"),
            # CE5: Missing RowsOfResetGuard + exception in layer_head -> dangling pointer to destroyed stack vector!
            ("CE5_DANGLING_ROWS_OF",    SimConfig("GPU0", 4, fault_at="layer_head", bug_no_rows_guard=True),        "DANGLING_ROWS_OF"),
            # CE6: GPU1 flushes BEFORE output_rows -> silently defeats last-layer fusion
            ("CE6_S1_KILLED_LAST_FUSE", SimConfig("GPU1", 4, out_fused=True, bug_s1_flush_before_out=True),         "OK"),
            # CE7: Draft step illegally sets g_allow_defer_moe_combine=true -> own copy reads stale residual
            ("CE7_DRAFT_STALE_OWN",     SimConfig("DRAFT", 1, bug_draft_defer_combine=True),                        "STALE_RESIDUAL"),
            # CE8: Crushing nextn.eh_proj to U4 -> MTP acceptance collapses 87-97% -> 0-20%
            ("CE8_NEXTN_MTP_COLLAPSE",  SimConfig("DRAFT", 1, bug_nextn_u4=True),                                   "MTP_COLLAPSE"),
        ]
        for label, cfg, exp_status in counterexamples:
            with self.subTest(counterexample=label):
                res = simulate_packed_pipeline(cfg)
                self.assertEqual(res.status, exp_status, f"{label}: got {res}")
                if label == "CE6_S1_KILLED_LAST_FUSE":
                    self.assertFalse(res.deferred_last_into_out, "CE6 must prove last-layer fusion was defeated")
                if label == "CE1_470_NODE_OOM":
                    self.assertGreater(res.graph_nodes, 400, f"CE1 should reproduce ~470-node blowup, got {res.graph_nodes}")

    def test_meta_qa_golden_styles_and_16_mutations(self) -> None:
        """Meta-QA self-check: 2 distinct Golden styles 0 FP, and 16/16 single-fault mutants killed."""
        errs_a = audit_repo_source(GOLDEN_STYLE_A)
        self.assertEqual(errs_a, [], f"Golden Style A false positives: {errs_a}")

        errs_b = audit_repo_source(GOLDEN_STYLE_B)
        self.assertEqual(errs_b, [], f"Golden Style B false positives: {errs_b}")

        mutants = _build_mutants(GOLDEN_STYLE_A)
        self.assertGreaterEqual(len(mutants), 16)
        for m_name, exp_tag, m_src in mutants:
            with self.subTest(mutant=m_name):
                errs = audit_repo_source(m_src)
                self.assertTrue(
                    any(e.startswith(exp_tag) for e in errs),
                    f"Mutant {m_name} escaped! Expected prefix {exp_tag!r}, got {errs}",
                )

    def test_live_repo_contract_audit(self) -> None:
        """Live audit of `features/grouped-moe/src/seams.cpp` against R1.1..R3.3."""
        raw = SEAMS_CPP.read_text(encoding="utf-8")
        errs = audit_repo_source(raw)
        self.assertEqual(
            errs,
            [],
            f"Live repo `features/grouped-moe/src/seams.cpp` failed {len(errs)} Wave M4-D/F1 rule(s):\n  - "
            + "\n  - ".join(errs),
        )


def main() -> int:
    loader = unittest.TestLoader()
    suite = loader.loadTestsFromTestCase(TestWaveM4DAndBlk40U4)
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    return 0 if result.wasSuccessful() else 1


if __name__ == "__main__":
    sys.exit(main())
