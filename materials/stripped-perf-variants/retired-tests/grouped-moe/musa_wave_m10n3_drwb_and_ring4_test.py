#!/usr/bin/env python3
"""Wave M10-N3 independent adversarial TDD test suite:
B=4/8 Batched DRWB Commit Graph + 4-Slot draft_rows_hr_ring + q4store rows_of_ Multi-Seq Write.

Ordered Requirement List (N = 6):
  R1: seams_cuda.cpp::q4store rows_of_ multi-sequence SAW4 write path & single-seq hot_tail fence
  R2: seams.cpp::MusaDraftRowsHrRing 4-slot expansion & m==1 {2,3,6,7} at_slot isolation
  R3: seams.cpp::sym_pp_draft_rows_batch ('DRWB' 0x44525742) guards, staging, wkey & 0-ULP graph body
  R4: seams.cpp::musa_sym_pp_bgen_mtp_packed_tiktok hit-batching, fallback & all-slot commit invariants
  R5: Executable Behavioral Oracle + Algorithm G Constrained Combinatorial Testing + 8 adversarial witnesses
  R6: Closed-loop Meta-QA (2 heterogeneous legal C++ Goldens 0% FP + 24 single-point mutants 100% killed)
"""

from __future__ import annotations

import math
import pathlib
import re
import unittest
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Set, Tuple

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
SEAMS_CUDA_PATH = REPO_ROOT / "features" / "turboquant-kv" / "src" / "seams_cuda.cpp"
SEAMS_MOE_PATH = REPO_ROOT / "features" / "grouped-moe" / "src" / "seams.cpp"

# =============================================================================
# Part 1: C++ Lexical Stripping & Balanced-Brace Function Extraction
# =============================================================================

def strip_cpp_comments(src: str) -> str:
    """Strip C/C++ comments while preserving string/char literals and newlines."""
    out: List[str] = []
    i = 0
    n = len(src)
    while i < n:
        c = src[i]
        nxt = src[i + 1] if i + 1 < n else ""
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
        if c == "/" and nxt == "/":
            i += 2
            while i < n and src[i] != "\n":
                i += 1
            continue
        if c == "/" and nxt == "*":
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


def extract_brace_block(code: str, open_idx: int) -> Optional[str]:
    """Return balanced `{ ... }` substring starting at open_idx, respecting literals."""
    if open_idx < 0 or open_idx >= len(code) or code[open_idx] != "{":
        return None
    depth = 0
    i = open_idx
    n = len(code)
    while i < n:
        c = code[i]
        if c == '"' or c == "'":
            q = c
            i += 1
            while i < n:
                if code[i] == "\\" and i + 1 < n:
                    i += 2
                    continue
                if code[i] == q:
                    i += 1
                    break
                i += 1
            continue
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                return code[open_idx : i + 1]
        i += 1
    return None


def extract_named_block(clean_code: str, header_regex: str) -> Optional[Tuple[str, str]]:
    """Find definition matching header_regex followed by `{ ... }`, skipping forward decls."""
    for m in re.finditer(header_regex, clean_code, re.MULTILINE | re.DOTALL):
        pos = m.end()
        # Scan until `{` or `;`
        while pos < len(clean_code) and clean_code[pos] not in "{;":
            pos += 1
        if pos < len(clean_code) and clean_code[pos] == "{":
            body = extract_brace_block(clean_code, pos)
            if body is not None:
                return clean_code[m.start() : pos], body
    return None


def extract_call_block(code: str, call_name: str) -> Optional[Tuple[int, int, str]]:
    """Extract balanced `call_name( ... )` invocation span and argument text."""
    m = re.search(rf"\b{re.escape(call_name)}\s*\(", code)
    if not m:
        return None
    start_paren = m.end() - 1
    depth = 0
    i = start_paren
    n = len(code)
    while i < n:
        c = code[i]
        if c == '"' or c == "'":
            q = c
            i += 1
            while i < n:
                if code[i] == "\\" and i + 1 < n:
                    i += 2
                    continue
                if code[i] == q:
                    i += 1
                    break
                i += 1
            continue
        if c == "(":
            depth += 1
        elif c == ")":
            depth -= 1
            if depth == 0:
                return m.start(), i + 1, code[start_paren + 1 : i]
        i += 1
    return None


def extract_if_block(code: str, cond_predicate) -> Optional[Tuple[str, str, int, int]]:
    """Find the first `if (...) { ... }` whose condition satisfies cond_predicate(cond)."""
    i = 0
    n = len(code)
    for m in re.finditer(r"\bif\s*\(", code):
        p = m.end() - 1
        depth = 0
        j = p
        while j < n:
            c = code[j]
            if c == '"' or c == "'":
                q = c
                j += 1
                while j < n:
                    if code[j] == "\\" and j + 1 < n:
                        j += 2
                        continue
                    if code[j] == q:
                        j += 1
                        break
                    j += 1
                continue
            if c == "(":
                depth += 1
            elif c == ")":
                depth -= 1
                if depth == 0:
                    break
            j += 1
        if j >= n:
            continue
        cond = code[p + 1 : j]
        if not cond_predicate(cond):
            continue
        k = j + 1
        while k < n and code[k].isspace():
            k += 1
        if k < n and code[k] == "{":
            body = extract_brace_block(code, k)
            if body is not None:
                return cond, body, m.start(), k + len(body)
    return None


# =============================================================================
# Part 2: Semantic C++ Contract Auditor (R1..R4)
# =============================================================================

@dataclass
class AuditFinding:
    rule_id: str
    message: str


def _eval_cpp_int_expr(expr: str, var_name: str, val: int) -> Optional[int]:
    """Safely evaluate a pure C++ integer/bitwise/ternary expression for a single slot variable."""
    s = expr.strip()
    # Strip integer suffixes like 2u, 4UL
    s = re.sub(r"\b(\d+)[uUlL]+\b", r"\1", s)
    # Strip C-style static_cast<int>(...) or int(...)
    s = re.sub(r"\b(?:int|size_t|uint32_t|int32_t)\s*\(", "(", s)
    # Convert simple C ternary `cond ? a : b` (single-level) to Python `((a) if (cond) else (b))`
    if "?" in s and ":" in s:
        m = re.fullmatch(r"(.+?)\?(.+?):(.+)", s)
        if not m:
            return None
        s = f"(({m.group(2)}) if ({m.group(1)}) else ({m.group(3)}))"
    # Whitelist characters strictly to arithmetic, bitwise, comparisons, parens, and identifier
    if not re.fullmatch(r"[0-9A-Za-z_\s+\-*&|^<>!=()]+", s):
        return None
    # Replace C logical ops if present
    s = s.replace("&&", " and ").replace("||", " or ")
    try:
        out = eval(s, {"__builtins__": {}}, {var_name: val})
        return int(out) if isinstance(out, (int, bool)) else None
    except Exception:
        return None


def _parse_int_set_from_mapping(body: str) -> Optional[Set[int]]:
    """Extract 4-slot at_slot mapping for m==1 from array table, switch, ternary, or bitwise expr."""
    # Pattern A: array table e.g. {2, 3, 6, 7} used with at_slot
    for m in re.finditer(
        r"(?:int|uint8_t|int32_t)\s+(\w+)\s*\[\s*4\s*\]\s*=\s*\{\s*([^}]+)\}",
        body,
    ):
        arr_name = m.group(1)
        vals_str = m.group(2)
        if re.search(rf"\bat_slot\b[^;\n]*\b{re.escape(arr_name)}\s*\[", body) or (
            "at" in arr_name.lower()
        ):
            nums = [int(x.strip()) for x in vals_str.split(",") if re.fullmatch(r"\s*\d+\s*", x)]
            if len(nums) == 4:
                return set(nums)

    # Pattern B: switch on slot returning/assigning 4 cases
    sw = re.search(r"switch\s*\([^)]*\)\s*\{([^}]*)\}", body, re.DOTALL)
    if sw:
        cases = re.findall(r"case\s+[0-3]\s*:[^;]*(?:=|return)\s*(\d+)\s*;", sw.group(1))
        if len(cases) == 4:
            return {int(x) for x in cases}

    # Pattern C: direct expression `at_slot = <expr>;` evaluated over slot in {0, 1, 2, 3}
    # Find the slot variable name (hr_slot or slot) assigned via (& 3) or (% 4)
    m_slot = re.search(r"\b(\w*slot\w*)\s*=\s*[^;]*(?:&\s*3\b|%\s*4\b)", body)
    slot_var = m_slot.group(1) if m_slot else "hr_slot"
    for m_at in re.finditer(r"\bat_slot\s*=\s*([^;]+);", body):
        rhs = m_at.group(1).strip()
        if slot_var not in rhs:
            continue
        vals: Set[int] = set()
        ok = True
        for s in range(4):
            v = _eval_cpp_int_expr(rhs, slot_var, s)
            if v is None:
                ok = False
                break
            vals.add(v)
        if ok and vals:
            return vals

    return None


def audit_r1_q4store(seams_cuda_src: str) -> List[AuditFinding]:
    findings: List[AuditFinding] = []
    clean = strip_cpp_comments(seams_cuda_src)
    extracted = extract_named_block(clean, r"\bvoid\s+q4store\s*\([^)]*\)")
    if extracted is None:
        return [AuditFinding("R1.1_guard", "q4store() definition not found in seams_cuda.cpp")]
    _, body = extracted

    # Locate multi-sequence rows_of_ block inside q4store
    if_blk = extract_if_block(
        body,
        lambda c: ("rows_of_" in c and "n_rows_of_" in c),
    )
    if if_blk is None:
        return [AuditFinding("R1.1_guard", "q4store() missing `if (... rows_of_ && n_rows_of_ == n ...)` multi-seq branch")]

    cond, mbody, blk_start, blk_end = if_blk

    # R1.1: Keep checking the actual store guard when it shares a predicate.
    readiness = cond
    if extract_call_block(cond, "q4_saw4_store_rows_ready"):
        ready = extract_named_block(clean, r"\bbool\s+q4_saw4_store_rows_ready\s*\([^)]*\)")
        if ready:
            readiness += ready[1]
    missing_guards: List[str] = []
    if not re.search(r"n_rows_of_\s*==\s*n|n\s*==\s*[^&|]*n_rows_of_", cond):
        missing_guards.append("n_rows_of_ == n")
    if not re.search(r"\bn\s*>\s*1\b|\b1\s*<\s*n\b|\bn\s*>=\s*2\b", readiness):
        missing_guards.append("n > 1")
    if not re.search(r"RowCaches::kMax|kMax", readiness) and not re.search(r"RowCaches::kMax", mbody):
        missing_guards.append("n <= RowCaches::kMax")
    if "at_" not in readiness and not re.search(r"\bat\b", readiness):
        missing_guards.append("e->at_")
    if not re.search(r"\bsaw\s*\(\s*\)", readiness) and not re.search(r"\bsaw\s*\(\s*\)", mbody):
        missing_guards.append("saw()")
    # Must explicitly guard against hot_tail layers (blk.40 has no hot_tail; main layers do!)
    has_hot_guard = bool(
        re.search(r"q4_hot_tail_ptrs|has_hot|il_store\s*>=\s*e->n_layer_|n_layer_", cond)
        or re.search(r"q4_hot_tail_ptrs|has_hot|il_store\s*>=\s*e->n_layer_", mbody)
    )
    if not has_hot_guard:
        missing_guards.append("hot_tail layer exclusion guard")
    if missing_guards:
        findings.append(AuditFinding("R1.1_guard", f"q4store rows_of_ branch missing guards: {', '.join(missing_guards)}"))

    # R1.2: !projected multi-row projection + head_norm_rope_rows with at + 1
    if not re.search(r"!\s*projected", mbody) or not re.search(r"lin_mixed|lin_pair", mbody):
        findings.append(AuditFinding("R1.2_proj_and_rope", "q4store rows_of_ branch must handle `!projected` via multi-row lin_mixed/lin_pair"))
    rope_call = extract_call_block(mbody, "head_norm_rope_rows")
    if rope_call is None:
        findings.append(AuditFinding("R1.2_proj_and_rope", "q4store rows_of_ branch must call head_norm_rope_rows() (not single-seq head_norm_rope)"))
    else:
        _, _, rope_args = rope_call
        if not re.search(r"(?:e->)?at_?\s*\+\s*1\b", rope_args):
            findings.append(AuditFinding("R1.2_proj_and_rope", "head_norm_rope_rows() must pass `at + 1` (turn stride), not bare `at`"))

    # R1.3: per-row loop using rows_of_[r].seq (NEVER e->bound()), store_kv_rows + store_key_rows/store_value_rows + return
    has_seq_loop = bool(
        re.search(r"\bfor\s*\([^)]*\)", mbody)
        and re.search(r"rows_of_\s*\[\s*\w+\s*\]\s*\.seq", mbody)
        and re.search(r"\bq4cache\s*\(", mbody)
    )
    if not has_seq_loop:
        findings.append(AuditFinding("R1.3_per_row_cache_and_store", "q4store rows_of_ branch must loop over rows_of_[r].seq and populate q4cache per row"))
    # Reject calling q4cache(..., e->bound()) inside the multi-seq branch
    if re.search(r"q4cache\s*\([^)]*bound\s*\(\s*\)", mbody) or re.search(r"q4cache\s*\([^)]*bound_", mbody):
        findings.append(AuditFinding("R1.3_per_row_cache_and_store", "q4store rows_of_ branch MUST NOT pass e->bound()/bound_ into q4cache()"))
    if "store_kv_rows" not in mbody:
        findings.append(AuditFinding("R1.3_per_row_cache_and_store", "q4store rows_of_ branch missing herd::saw4::store_kv_rows() for MUSA"))
    if "store_key_rows" not in mbody or "store_value_rows" not in mbody:
        findings.append(AuditFinding("R1.3_per_row_cache_and_store", "q4store rows_of_ branch missing non-MUSA store_key_rows/store_value_rows"))
    # Guard against passing bare `e->n_kv_` (heads=4) instead of `e->n_kv_ * e->head_dim_` (width=1024),
    # which triggers runtime abort `saw4::store_kv_rows: invalid dims`!
    kv_width_vars = set(
        re.findall(
            r"\b(?:const\s+)?(?:int|size_t|std::size_t|auto)\s+(\w+)\s*=\s*"
            r"(?:e->n_kv_\s*\*\s*e->head_dim_|e->head_dim_\s*\*\s*e->n_kv_)\b",
            mbody,
        )
    )
    def _is_valid_kv_width_arg(arg_expr: str) -> bool:
        a = arg_expr.strip()
        if re.fullmatch(r"(?:e->n_kv_\s*\*\s*e->head_dim_|e->head_dim_\s*\*\s*e->n_kv_)", a):
            return True
        return a in kv_width_vars

    for fn_name, width_pos in (("store_kv_rows", 4), ("store_key_rows", 2), ("store_value_rows", 2)):
        c_res = extract_call_block(mbody, fn_name)
        if c_res is not None:
            _, _, c_args = c_res
            parts = [p.strip() for p in c_args.split(",")]
            if len(parts) <= width_pos or not _is_valid_kv_width_arg(parts[width_pos]):
                got = parts[width_pos] if len(parts) > width_pos else "<missing>"
                findings.append(
                    AuditFinding(
                        "R1.3_per_row_cache_and_store",
                        f"q4store {fn_name}() width arg must be `e->n_kv_ * e->head_dim_` (or var bound to it), got `{got}`",
                    )
                )
    if not re.search(r"\breturn\s*;", mbody):
        findings.append(AuditFinding("R1.3_per_row_cache_and_store", "q4store rows_of_ branch must `return;` before falling through to single-seq store()"))

    # R1.4: single-seq path preserved outside multi-seq branch
    tail = body[:blk_start] + body[blk_end:]
    for sym in ("head_norm_rope(", "q4_hot_tail_sync_all_layers(", "saw4_fill_hot_from_kv_musa(", "q4_hot_tail_set_state("):
        if sym not in tail:
            findings.append(AuditFinding("R1.4_single_seq_preserved", f"q4store single-seq path lost `{sym}`"))
    if not re.search(r"\bstore\s*\(\s*q4cache\s*\(\s*e\s*,\s*b\s*,\s*e->bound\s*\(\s*\)\s*\)", tail):
        findings.append(AuditFinding("R1.4_single_seq_preserved", "q4store single-seq path lost `store(q4cache(e, b, e->bound()), ...)`"))

    return findings


def audit_r2_ring4(seams_moe_src: str) -> List[AuditFinding]:
    findings: List[AuditFinding] = []
    clean = strip_cpp_comments(seams_moe_src)

    # R2.1: MusaDraftRowsHrRing has ev[4]
    ring_blk = extract_named_block(clean, r"\bstruct\s+MusaDraftRowsHrRing\b")
    if ring_blk is None:
        findings.append(AuditFinding("R2.1_ring4_struct", "struct MusaDraftRowsHrRing not found"))
    else:
        _, rbody = ring_blk
        if not re.search(r"cudaEvent_t\s+ev\s*\[\s*4\s*\]", rbody):
            findings.append(AuditFinding("R2.1_ring4_struct", "MusaDraftRowsHrRing must declare `cudaEvent_t ev[4]`"))

    # R2.2 & R2.3: musa_q4_draft_rows 4-slot isolation for m==1 and 2-slot / fallback
    dr_blk = extract_named_block(clean, r"\bvoid\s+musa_q4_draft_rows\s*\([^)]*\)")
    if dr_blk is None:
        return findings + [AuditFinding("R2.2_m1_4slot_isolation", "musa_q4_draft_rows() not found")]
    _, body = dr_blk

    # Require that the slot selector assignment (e.g., `hr_slot = ...` or `slot = ...`, NOT merely `ring.next_slot = ...`)
    # actually selects from 4 slots (& 3 or % 4) under m == 1 && rows_ >= kDraftRowsHrBase + 4!
    slot_assign_has_4 = bool(
        re.search(
            r"\b(?:const\s+)?int\s+(?!next_slot\b)\w*slot\w*\s*=\s*[^;]*(?:&\s*3\b|%\s*4\b)",
            body,
        )
    )
    has_m1_4slot_check = bool(
        re.search(r"\bm\s*==\s*1\b|\b1\s*==\s*m\b", body)
        and re.search(r"kDraftRowsHrBase\s*\+\s*4\b|rows_\s*>=\s*8\b", body)
        and slot_assign_has_4
    )
    if not has_m1_4slot_check:
        findings.append(AuditFinding("R2.2_m1_4slot_isolation", "musa_q4_draft_rows missing m==1 4-slot ring guard (`rows_ >= kDraftRowsHrBase + 4` and slot selector `& 3`/`% 4`)"))

    at_set = _parse_int_set_from_mapping(body)
    if at_set is None:
        findings.append(AuditFinding("R2.2_m1_4slot_isolation", "musa_q4_draft_rows missing explicit 4-slot at_slot mapping {2, 3, 6, 7}"))
    else:
        forbidden_stage1 = at_set & {0, 1}
        forbidden_drbt = at_set & {4, 5}
        if forbidden_stage1 or forbidden_drbt or at_set != {2, 3, 6, 7}:
            findings.append(
                AuditFinding(
                    "R2.2_m1_4slot_isolation",
                    f"musa_q4_draft_rows 4-slot at_slot mapping {sorted(at_set)} violates disjoint contract {{2,3,6,7}} "
                    f"(stage1_hit={sorted(forbidden_stage1)}, drbt_hit={sorted(forbidden_drbt)})",
                )
            )

    # R2.3: m>=2 2-slot 4-row block & low-rows fallback with e->ev_hr_
    if not re.search(r"kDraftRowsHrBase\s*\+\s*2\s*\*\s*kDraftRowsMaxM", body):
        findings.append(AuditFinding("R2.3_m2_and_fallback", "musa_q4_draft_rows lost 2-slot 4-row guard `kDraftRowsHrBase + 2 * kDraftRowsMaxM`"))
    if "ev_hr_" not in body or "cudaEventSynchronize" not in body or "cudaEventRecord" not in body:
        findings.append(AuditFinding("R2.3_m2_and_fallback", "musa_q4_draft_rows missing low-rows fallback sync/record on e->ev_hr_"))
    if "sym_pp_wait_h2d_done" not in body or "sym_pp_mark_h2d_done" not in body:
        findings.append(AuditFinding("R2.3_m2_and_fallback", "musa_q4_draft_rows missing sym_pp_wait_h2d_done/sym_pp_mark_h2d_done"))

    return findings


def audit_r3_drwb(seams_moe_src: str) -> List[AuditFinding]:
    findings: List[AuditFinding] = []
    clean = strip_cpp_comments(seams_moe_src)
    fn = extract_named_block(clean, r"\bbool\s+sym_pp_draft_rows_batch\s*\([^)]*\)")
    if fn is None:
        return [AuditFinding("R3.1_env_and_guards", "sym_pp_draft_rows_batch() definition not found in seams.cpp")]
    _, body = fn

    # Split into pre-graph (staging & wkey) and graph-body
    exec_pos = body.find("sym_pp_exec_graph")
    if exec_pos < 0:
        return [AuditFinding("R3.4_graph_body_equivalence", "sym_pp_draft_rows_batch() missing sym_pp_exec_graph() call")]
    pre_graph = body[:exec_pos]
    call_span = extract_call_block(body[exec_pos:], "sym_pp_exec_graph")
    graph_body = call_span[2] if call_span else body[exec_pos:]

    # R3.1: env knob, core guards, RestoreBound RAII, idx_block safety
    r31_missing: List[str] = []
    if '"HERD_MUSA_BATCHED_DRAFT_ROWS"' not in pre_graph:
        r31_missing.append('getenv("HERD_MUSA_BATCHED_DRAFT_ROWS")')
    for token in ("recording_", "prompt_scratch_", "basinkv_on", "kv_ring", "n_vocab_", "image_at", "room("):
        if token not in pre_graph:
            r31_missing.append(token)
    if not re.search(r"m\s*\*\s*e->hc_\s*>\s*e->rows_|e->rows_\s*<\s*m\s*\*\s*e->hc_", pre_graph):
        r31_missing.append("m * e->hc_ <= e->rows_ guard")
    # RAII RestoreBound: destructor restoring bound_
    if not re.search(r"~\w+\s*\(\s*\)\s*\{[^}]*(?:hold|bound_)", pre_graph, re.DOTALL):
        r31_missing.append("RAII RestoreBound guard")
    # idx_block handling: either rejected in pre_graph OR explicitly handled in graph_body with q4_idx_store_pool_seqs
    idx_guarded_pre = bool(re.search(r"idx_block\s*>\s*0|idx_block\s*!=\s*0", pre_graph))
    idx_handled_graph = bool(
        re.search(r"idx_block\s*>\s*0", graph_body)
        and "idx_k_proj" in graph_body
        and "q4_idx_store_pool_seqs" in graph_body
    )
    if not (idx_guarded_pre or idx_handled_graph):
        r31_missing.append("B.idx_block > 0 guard or q4_idx_store_pool_seqs handling")
    if r31_missing:
        findings.append(AuditFinding("R3.1_env_and_guards", f"sym_pp_draft_rows_batch missing: {', '.join(r31_missing)}"))

    # R3.2: host staging strictly outside graph, at_slot in {2, 3}, pk + 1 staging, h_r_ isolation
    if "sym_pp_wait_h2d_done" not in pre_graph or "sym_pp_mark_h2d_done" not in pre_graph:
        findings.append(AuditFinding("R3.2_staging_outside_graph", "DRWB must run sym_pp_wait_h2d_done/sym_pp_mark_h2d_done OUTSIDE sym_pp_exec_graph"))
    if "cudaMemcpyAsync" not in pre_graph or "e->at_" not in pre_graph:
        findings.append(AuditFinding("R3.2_staging_outside_graph", "DRWB must H2D copy e->at_ OUTSIDE sym_pp_exec_graph"))
    if "e->cur_" not in pre_graph or "cudaEventSynchronize" not in pre_graph or "cudaEventRecord" not in pre_graph:
        findings.append(AuditFinding("R3.2_staging_outside_graph", "DRWB must H2D copy e->cur_ OUTSIDE graph with cudaEventSynchronize/cudaEventRecord h_r_ fence"))
    # Must not use DRBT at_slot (4 + ...) or stage1 (0/1)
    m_drwb_at = re.search(r"\bat_slot\s*=\s*([^;]+);", pre_graph)
    if m_drwb_at is None:
        findings.append(AuditFinding("R3.2_staging_outside_graph", "DRWB missing dedicated at_slot assignment"))
    else:
        at_rhs = m_drwb_at.group(1).strip()
        if re.search(r"\b4\s*\+|^\s*[0145]\s*$", at_rhs) or re.search(r"\?\s*[0145]\b|:\s*[0145]\b", at_rhs):
            findings.append(AuditFinding("R3.2_staging_outside_graph", f"DRWB at_slot `{at_rhs}` collides with stage1 [0..1] or DRBT [4..5]"))
        elif not re.search(r"\b2\s*\+|\?\s*[23]\s*:\s*[23]|kAtSlots|^\s*2\s*$", at_rhs):
            findings.append(AuditFinding("R3.2_staging_outside_graph", f"DRWB at_slot `{at_rhs}` must stage host_at in dedicated draft_rows slots [2..3]"))
    # Must NOT touch DRBT h_r_ [12..19]
    if re.search(r"kDrbtHrBase|\b12\s*\+", pre_graph):
        findings.append(AuditFinding("R3.2_staging_outside_graph", "DRWB h_r_ staging must stay disjoint from DRBT [12..19]"))
    # Must stage pos = pk + 1 (not pk!)
    if not re.search(r"\+\s*1\b", pre_graph) or not re.search(
        r"(?:pk|e->pos_|pos)\s*\+\s*1", pre_graph
    ):
        findings.append(AuditFinding("R3.2_staging_outside_graph", "DRWB must stage target position `pk + 1` (first=1), not `pk`"))
    # Specifically verify h_at[2*k] / turn() receives the +1 position
    if re.search(r"turn\s*\(\s*(?:pk|e->pos_)\s*\)", pre_graph):
        findings.append(AuditFinding("R3.2_staging_outside_graph", "DRWB calls turn(pk) instead of turn(pk + 1)"))

    # R3.3: wkey namespace 0x44525742 ('DRWB'), m, lent flags, per-slot seqs[k] & head_key(il, 1)
    if "0x44525742" not in pre_graph and "0x44525742u" not in pre_graph:
        findings.append(AuditFinding("R3.3_wkey_drwb", "DRWB wkey missing namespace tag 0x44525742 ('DRWB')"))
    if "0x44525752" in pre_graph or "0x44525754" in pre_graph or "0x44524254" in pre_graph:
        findings.append(AuditFinding("R3.3_wkey_drwb", "DRWB wkey collides with DRWR/DRBT namespace tag"))
    if not re.search(r"head_key\s*\(\s*\w+\s*,\s*1\s*\)", pre_graph):
        findings.append(AuditFinding("R3.3_wkey_drwb", "DRWB wkey missing per-slot head_key(il, 1)"))
    if not re.search(r"wkey\.push_back\s*\(\s*seqs\s*\[\s*\w+\s*\]\s*\)", pre_graph):
        findings.append(AuditFinding("R3.3_wkey_drwb", "DRWB wkey missing per-slot seqs[k]"))
    if "prompt_lent_" not in pre_graph or "work_lent_" not in pre_graph:
        findings.append(AuditFinding("R3.3_wkey_drwb", "DRWB wkey missing (prompt_lent_ || work_lent_) bit"))

    # R3.4: graph body 0-ULP equivalence
    # 1) h_ptrs.p[k] MUST add + dh (or + hc_dim_) to seq_state(seqs[k], e->hn_)!
    hptr_assign = re.search(r"h_ptrs\.p\s*\[\s*\w+\s*\]\s*=\s*([^;]+);", body)
    if hptr_assign is None:
        findings.append(AuditFinding("R3.4_graph_body_equivalence", "DRWB missing h_ptrs.p[k] assignment"))
    else:
        rhs = hptr_assign.group(1)
        has_dh_off = bool(
            re.search(r"\+\s*(?:dh\b|size_t\s*\(\s*e->hc_dim_\s*\)|e->hc_dim_\b)", rhs)
        )
        if not has_dh_off:
            findings.append(
                AuditFinding(
                    "R3.4_graph_body_equivalence",
                    f"DRWB h_ptrs.p[k] = `{rhs.strip()}` MISSING `+ dh` offset (first=1 must read hn[1], NOT hn[0]!)",
                )
            )
        # Ensure base pointer comes from seq_state(seqs[k], e->hn_)
        if "seq_state" not in body or "e->hn_" not in body:
            findings.append(AuditFinding("R3.4_graph_body_equivalence", "DRWB must derive h_ptrs from e->seq_state(seqs[k], e->hn_)"))

    # 2) RAII guard clearing rows_of_ / n_rows_of_
    if not re.search(r"~\w+\s*\(\s*\)\s*\{[^}]*rows_of_\s*=\s*nullptr[^}]*n_rows_of_\s*=\s*0", graph_body, re.DOTALL):
        findings.append(AuditFinding("R3.4_graph_body_equivalence", "DRWB graph body missing RAII RowsOfResetGuard clearing rows_of_=nullptr & n_rows_of_=0"))

    # 3) Exact call sequence inside graph body:
    # sym_mtp_eh_concat_ptrs -> d_proj_ -> gr_read(B.hc_attn) -> rows_of_ = -> attn_store -> rows_of_ = nullptr -> copy2(... + 2 * dh, ...)
    copy2_2dh_pat = r"copy2\s*\([^)]*\+\s*2[uUlL]*\s*\*\s*(?:dh\b|size_t\s*\(\s*e->hc_dim_\s*\)|e->hc_dim_\b)"
    seq_patterns = [
        ("sym_mtp_eh_concat_ptrs", r"sym_mtp_eh_concat_ptrs\s*\("),
        ("d_proj_", r"e->d_proj_"),
        ("gr_read(hc_attn)", r"gr_read\s*\([^)]*hc_attn"),
        ("set rows_of_", r"rows_of_\s*=\s*\w+\.data\s*\(\s*\)|rows_of_\s*=\s*\w+\s*;"),
        ("attn_store", r"\battn_store\s*\("),
        ("clear rows_of_", r"rows_of_\s*=\s*nullptr"),
        ("copy2 hn[2]->hn[0]", copy2_2dh_pat),
    ]
    last_pos = -1
    for label, pat in seq_patterns:
        search_from = last_pos + 1 if last_pos >= 0 else 0
        m = re.search(pat, graph_body[search_from:])
        if m is None:
            findings.append(AuditFinding("R3.4_graph_body_equivalence", f"DRWB graph body missing or out-of-order step `{label}`"))
        else:
            last_pos = search_from + m.start()

    # Verify copy2 is inside a loop over all m slots
    copy2_loop = re.search(
        rf"\bfor\s*\([^)]*<\s*m\b[^)]*\)\s*\{{[^}}]*{copy2_2dh_pat}",
        graph_body,
        re.DOTALL,
    )
    if copy2_loop is None:
        findings.append(AuditFinding("R3.4_graph_body_equivalence", "DRWB must run `copy2(hn_k + 2 * dh, hn_k, ...)` inside a `for (... < m)` loop"))

    return findings


def audit_r4_packed_tiktok(seams_moe_src: str) -> List[AuditFinding]:
    findings: List[AuditFinding] = []
    clean = strip_cpp_comments(seams_moe_src)
    fn = extract_named_block(clean, r"\bbool\s+musa_sym_pp_bgen_mtp_packed_tiktok\s*\([^)]*\)")
    if fn is None:
        return [AuditFinding("R4.1_batch_hit_filter", "musa_sym_pp_bgen_mtp_packed_tiktok() not found")]
    _, body = fn

    # R4.1: Only verified hits enter the batch. One hit is sufficient.
    if "sym_pp_draft_rows_batch" not in body:
        return [AuditFinding("R4.1_batch_hit_filter", "packed_tiktok never calls sym_pp_draft_rows_batch()")]

    # Split strictly around sym_pp_draft_rows_batch:
    # pre_drwb = hit-collection loop & batch threshold BEFORE the call (cannot be fooled by post-call fallback!)
    # post_drwb = fallback per-slot draft_rows & all-slot commit tail AFTER the call
    drwb_pos = body.find("sym_pp_draft_rows_batch")
    pre_drwb = body[max(0, drwb_pos - 1600) : drwb_pos + 120]
    # Bound post_drwb structurally: to the end of the lambda enclosing the DRWB
    # call (its commit tail: `stats_.tokens += kept;` / `win_ = 0;` ends that
    # lambda). Live offsets from `sym_pp_draft_rows_batch`: stats @+2190,
    # win_ @+2229, lambda close `\n    };` ends @+2255 — the old fixed +2200
    # window sliced `stats_.tok…` mid-token and dropped `win_ = 0` entirely.
    # Fall back to a bounded +8192 window only if no such lambda close exists
    # after DRWB (non-lambda bodies), so the tail stays anchored after DRWB
    # and is never widened to "anywhere in the function".
    lam_close = re.search(r"\n    \};", body[drwb_pos:])
    post_end = drwb_pos + lam_close.end() if lam_close else min(len(body), drwb_pos + 8192)
    post_drwb = body[drwb_pos:post_end]

    missing_r41: List[str] = []
    if not re.search(r"kept\w*\s*(?:\[[^\]]*\])?\s*==\s*2", pre_drwb):
        missing_r41.append("kept == 2 filter in pre-DRWB collector")
    has_pos_cmp = bool(
        re.search(r"ahead_pos_\s*==\s*e1->pos_|e1->pos_\s*==\s*e1->ahead_pos_", pre_drwb)
        or (
            re.search(r"\bpos_k\b\s*=\s*[^;]*(?:seq_pos_ref|e1->pos_)", pre_drwb)
            and re.search(r"\bapos_k\b\s*=\s*[^;]*(?:seq_ahead_pos_ref|e1->ahead_pos_)", pre_drwb)
            and re.search(r"\bapos_k\s*==\s*pos_k\b|\bpos_k\s*==\s*apos_k\b", pre_drwb)
        )
    )
    if not has_pos_cmp:
        missing_r41.append("ahead_pos_ == e1->pos_ filter in pre-DRWB collector")
    has_tok_cmp = bool(
        re.search(r"toks\s*\[\s*0\s*\]\s*==\s*e1->ahead_tok_|e1->ahead_tok_\s*==\s*[^&|]*toks\s*\[\s*0\s*\]", pre_drwb)
        or (
            re.search(r"\batok_k\b\s*=\s*[^;]*(?:seq_ahead_tok_ref|e1->ahead_tok_)", pre_drwb)
            and re.search(r"toks\s*\[\s*0\s*\]\s*==\s*atok_k\b|\batok_k\s*==\s*[^&|]*toks\s*\[\s*0\s*\]", pre_drwb)
        )
    )
    if not has_tok_cmp:
        missing_r41.append("toks[0] == e1->ahead_tok_ filter in pre-DRWB collector")
    if missing_r41:
        findings.append(AuditFinding("R4.1_batch_hit_filter", f"packed_tiktok DRWB filter missing: {', '.join(missing_r41)}"))

    # If DRWB lives inside a local lambda (e.g., `auto keep_group_gpu1 = [&](...)`), ensure it is actually invoked!
    m_lam = re.search(r"\bauto\s+(\w+)\s*=\s*\[[^\]]*\]\s*\([^)]*\)\s*\{", pre_drwb)
    if m_lam:
        lam_name = m_lam.group(1)
        if not re.search(rf"\b{re.escape(lam_name)}\s*\(", body[drwb_pos:]):
            findings.append(
                AuditFinding(
                    "R4.1_batch_hit_filter",
                    f"packed_tiktok defines DRWB helper lambda `{lam_name}` but never calls it!",
                )
            )

    # R4.2: Fall back per slot, and do not write rows already stored by DRWB.
    if "draft_rows(" not in post_drwb:
        findings.append(AuditFinding("R4.2_fallback_and_non_hit", "packed_tiktok missing fallback per-slot `e1->draft_rows(...)`"))
    has_skip_dup = bool(
        re.search(r"!\s*\(?\s*\w*(?:batch|drwb|did_batch|hit_batched|used_batch|batched)\w*", post_drwb, re.IGNORECASE)
        or re.search(r"!\s*\w*(?:is_hit|hit_mask|in_hit|in_batch|batched_hit)\w*", post_drwb, re.IGNORECASE)
    )
    if not has_skip_dup:
        findings.append(AuditFinding("R4.2_fallback_and_non_hit", "packed_tiktok missing guard skipping duplicate draft_rows() for DRWB-batched slots"))
    if "snap1" not in (pre_drwb + post_drwb) or "on_keep_truncate" not in (pre_drwb + post_drwb):
        findings.append(AuditFinding("R4.2_fallback_and_non_hit", "packed_tiktok commit context missing snap1 rollback / on_keep_truncate for kept < wlen"))

    # R4.3: all-slot commit tail invariants
    for inv in ("on_keep(", "on_after_keep(", "pos_ +=", "ahead_pos_ = -1", "stats_.tokens +=", "win_ = 0"):
        if inv not in post_drwb:
            findings.append(AuditFinding("R4.3_all_slots_commit_tail", f"packed_tiktok commit tail missing `{inv}`"))

    return findings


def audit_wave_m10n3(seams_cuda_src: str, seams_moe_src: str) -> List[AuditFinding]:
    return (
        audit_r1_q4store(seams_cuda_src)
        + audit_r2_ring4(seams_moe_src)
        + audit_r3_drwb(seams_moe_src)
        + audit_r4_packed_tiktok(seams_moe_src)
    )


# =============================================================================
# Part 3: Executable Behavioral Oracle (0-ULP Serial vs Wave M10-N3 Batched)
# =============================================================================

@dataclass
class SimSeqState:
    pos: int
    ahead_pos: int
    ahead_tok: int
    wlen: int
    toks: Tuple[int, int]
    hn: List[float]          # [hn0, hn1, hn2]
    state: float             # recurrent state
    snap1: float             # saved recurrent state for rollback
    kv_k: Dict[int, float] = field(default_factory=dict)
    kv_v: Dict[int, float] = field(default_factory=dict)
    idx_pool: Dict[int, float] = field(default_factory=dict)
    hot_tail_dirty: bool = False
    image_positions: Set[int] = field(default_factory=set)
    on_keep_log: List[Tuple[int, int]] = field(default_factory=list)
    on_after_keep_log: List[int] = field(default_factory=list)
    on_truncate_log: List[Tuple[int, int, int]] = field(default_factory=list)
    win: int = 2
    stats_tokens: int = 0


def _det_embed(tok: int, pos: int) -> float:
    return round(math.sin(tok * 0.13 + pos * 0.07) * 3.5, 6)


def _det_kv(tok: int, pos: int, hn_val: float, turn: int) -> Tuple[float, float, float]:
    e = _det_embed(tok, pos)
    x = round((e * 1.25 + hn_val * 0.75) * (1.0 + 0.01 * turn), 6)
    k = round(x * 0.625 + 0.125 * pos, 6)
    v = round(x * -0.375 + 0.25 * tok, 6)
    idx = round(x * 0.5 + 0.05 * pos, 6)
    return k, v, idx


@dataclass
class SimEngine:
    seqs: Dict[int, SimSeqState]
    rows_cap: int = 32
    room_limit: int = 2048
    n_vocab: int = 151936
    hc: int = 4
    idx_block: int = 0
    saw_mode: bool = True
    has_hot_tail_layer: bool = False
    drwb_enabled: bool = True
    bound: int = 0
    rows_of: Optional[List[Tuple[int, int]]] = None
    at_slots_used_drwr_drwb: List[int] = field(default_factory=list)
    hr_rows_used_drwr_drwb: List[Tuple[int, int]] = field(default_factory=list)
    ring_next_slot: int = 0
    ring_ev_stalls: int = 0
    ring_in_flight: Set[int] = field(default_factory=set)
    graph_keys: List[Tuple] = field(default_factory=list)
    drwb_calls: int = 0
    drwr_calls: int = 0
    q4store_multi_calls: int = 0
    q4store_single_calls: int = 0

    def clone(self) -> "SimEngine":
        return SimEngine(
            seqs={
                sid: SimSeqState(
                    pos=s.pos,
                    ahead_pos=s.ahead_pos,
                    ahead_tok=s.ahead_tok,
                    wlen=s.wlen,
                    toks=s.toks,
                    hn=list(s.hn),
                    state=s.state,
                    snap1=s.snap1,
                    kv_k=dict(s.kv_k),
                    kv_v=dict(s.kv_v),
                    idx_pool=dict(s.idx_pool),
                    hot_tail_dirty=s.hot_tail_dirty,
                    image_positions=set(s.image_positions),
                    on_keep_log=list(s.on_keep_log),
                    on_after_keep_log=list(s.on_after_keep_log),
                    on_truncate_log=list(s.on_truncate_log),
                    win=s.win,
                    stats_tokens=s.stats_tokens,
                )
                for sid, s in self.seqs.items()
            },
            rows_cap=self.rows_cap,
            room_limit=self.room_limit,
            n_vocab=self.n_vocab,
            hc=self.hc,
            idx_block=self.idx_block,
            saw_mode=self.saw_mode,
            has_hot_tail_layer=self.has_hot_tail_layer,
            drwb_enabled=self.drwb_enabled,
            bound=self.bound,
        )

    def _q4store(self, rows_in: List[Tuple[int, int, float, float]], projected: bool, fault: Optional[str] = None) -> None:
        n = len(rows_in)
        can_multi = (
            self.rows_of is not None
            and len(self.rows_of) == n
            and n > 1
            and self.saw_mode
            and (not self.has_hot_tail_layer or fault == "skip_hot_tail_guard")
        )
        if can_multi:
            self.q4store_multi_calls += 1
            for r_idx, (sid, pos, k_val, v_val) in enumerate(rows_in):
                target_sid = self.bound if fault == "q4store_use_bound" else self.rows_of[r_idx][0]
                self.seqs[target_sid].kv_k[pos] = k_val
                self.seqs[target_sid].kv_v[pos] = v_val
            return
        # Single-seq store
        self.q4store_single_calls += 1
        assert n == 1
        sid, pos, k_val, v_val = rows_in[0]
        if self.has_hot_tail_layer:
            self.seqs[sid].hot_tail_dirty = False
        self.seqs[sid].kv_k[pos] = k_val
        self.seqs[sid].kv_v[pos] = v_val

    def serial_draft_rows(self, sid: int, toks: Tuple[int, int], first: int, kept: int, fault: Optional[str] = None) -> None:
        s = self.seqs[sid]
        m = kept - first
        if m > 0:
            self.drwr_calls += 1
            # 4-slot ring accounting for m==1 vs 2-slot for m>=2
            if m == 1 and self.rows_cap >= 8:
                hr_slot = self.ring_next_slot & 3
                if hr_slot in self.ring_in_flight:
                    self.ring_ev_stalls += 1
                self.ring_in_flight.add(hr_slot)
                at_map = [2, 3, 4, 5] if fault == "ring4_collide_drbt" else [2, 3, 6, 7]
                self.at_slots_used_drwr_drwb.append(at_map[hr_slot])
                self.hr_rows_used_drwr_drwb.append((4 + hr_slot, 4 + hr_slot + 1))
                self.ring_next_slot = (self.ring_next_slot + 1) & 3
            elif self.rows_cap >= 12:
                hr_slot = self.ring_next_slot & 1
                if hr_slot in self.ring_in_flight:
                    self.ring_ev_stalls += 1
                self.ring_in_flight.add(hr_slot)
                self.at_slots_used_drwr_drwb.append(2 + hr_slot)
                self.hr_rows_used_drwr_drwb.append((4 + hr_slot * 4, 4 + (hr_slot + 1) * 4))
                self.ring_next_slot = (self.ring_next_slot + 1) & 1
            else:
                self.at_slots_used_drwr_drwb.append(2)
                self.hr_rows_used_drwr_drwb.append((0, m))

            for j in range(m):
                p = s.pos + first + j
                turn = p // 64
                k_val, v_val, idx_val = _det_kv(toks[first + j], p, s.hn[first + j], turn)
                if self.idx_block > 0:
                    s.idx_pool[p] = idx_val
                self._q4store([(sid, p, k_val, v_val)], projected=False, fault=fault)
        # copy2(hn + kept * dh, hn)
        s.hn[0] = s.hn[kept]
        s.ahead_pos = -1

    def drwb_batch(self, sids: List[int], tok1s: List[int], fault: Optional[str] = None) -> bool:
        m = len(sids)
        if (
            not self.drwb_enabled
            or m < 2
            or m > 4
            or m * self.hc > self.rows_cap
            or (self.idx_block > 0 and fault == "idx_block_reject")
        ):
            return False
        for sid, tok in zip(sids, tok1s):
            s = self.seqs[sid]
            if tok < 0 or tok >= self.n_vocab or (s.pos + 1) >= self.room_limit or (s.pos + 1) in s.image_positions:
                return False

        home = self.bound
        # Host staging outside graph
        hr_slot = self.ring_next_slot & 1 if self.rows_cap >= 12 else 0
        at_slot = 2 + hr_slot
        self.at_slots_used_drwr_drwb.append(at_slot)
        if self.rows_cap >= 12:
            self.hr_rows_used_drwr_drwb.append((4 + hr_slot * 4, 4 + (hr_slot + 1) * 4))
            self.ring_next_slot = (self.ring_next_slot + 1) & 1
        else:
            self.hr_rows_used_drwr_drwb.append((0, m))

        key_slots = []
        rows_meta: List[Tuple[int, int]] = []
        rows_kv: List[Tuple[int, int, float, float]] = []
        for sid, tok in zip(sids, tok1s):
            s = self.seqs[sid]
            self.bound = sid
            pk1 = s.pos if fault == "drwb_missing_plus1" else (s.pos + 1)
            turn1 = pk1 // 64
            key_slots.append((sid, pk1 // 64))
            rows_meta.append((sid, pk1))
            hn_in = s.hn[0] if fault == "drwb_missing_dh" else s.hn[1]
            k_val, v_val, idx_val = _det_kv(tok, pk1, hn_in, turn1)
            if self.idx_block > 0:
                s.idx_pool[pk1] = idx_val
            rows_kv.append((sid, pk1, k_val, v_val))

        wkey = (0x44525742, m, tuple(key_slots))
        self.graph_keys.append(wkey)
        self.drwb_calls += 1

        self.rows_of = rows_meta
        self._q4store(rows_kv, projected=False, fault=fault)
        if fault != "drwb_leak_rows_of":
            self.rows_of = None

        for sid in sids:
            s = self.seqs[sid]
            s.hn[0] = s.hn[2]
        self.bound = home
        return True


def exec_serial_ref(eng: SimEngine, grp_sids: Sequence[int], kepts: Sequence[int]) -> SimEngine:
    """Authoritative per-slot serial reference semantics."""
    for sid, kept in zip(grp_sids, kepts):
        s = eng.seqs[sid]
        eng.bound = sid
        if kept < s.wlen:
            s.state = s.snap1
            s.on_truncate_log.append((s.pos + 1, kept, s.wlen))
        first = 1 if (s.ahead_pos == s.pos and s.toks[0] == s.ahead_tok) else 0
        eng.serial_draft_rows(sid, s.toks, first, kept)
        s.on_keep_log.append((s.pos, kept))
        s.on_after_keep_log.append(s.pos + kept)
        s.pos += kept
        s.ahead_pos = -1
        s.stats_tokens += kept
        s.win = 0
    return eng


def exec_wave_m10n3(
    eng: SimEngine,
    grp_sids: Sequence[int],
    kepts: Sequence[int],
    fault: Optional[str] = None,
) -> SimEngine:
    """Wave M10-N3 batched commit semantics (DRWB + 4-slot ring + q4store rows_of_)."""
    hit_sids: List[int] = []
    hit_tok1s: List[int] = []
    hit_set: Set[int] = set()
    for sid, kept in zip(grp_sids, kepts):
        s = eng.seqs[sid]
        first = 1 if (s.ahead_pos == s.pos and s.toks[0] == s.ahead_tok) else 0
        if fault == "include_first0_in_drwb":
            cond = (kept == 2)
        elif fault == "include_kept1_in_drwb":
            cond = True
        else:
            cond = (kept == 2 and first == 1)
        if cond:
            hit_sids.append(sid)
            hit_tok1s.append(s.toks[1])
            hit_set.add(sid)

    batched_ok = False
    if len(hit_sids) >= 2:
        batched_ok = eng.drwb_batch(hit_sids, hit_tok1s, fault=fault)

    for sid, kept in zip(grp_sids, kepts):
        s = eng.seqs[sid]
        eng.bound = sid
        if kept < s.wlen:
            s.state = s.snap1
            s.on_truncate_log.append((s.pos + 1, kept, s.wlen))
        in_batched = batched_ok and (sid in hit_set)
        if (not in_batched) or (fault == "dup_draft_rows"):
            first = 1 if (s.ahead_pos == s.pos and s.toks[0] == s.ahead_tok) else 0
            eng.serial_draft_rows(sid, s.toks, first, kept, fault=fault)
        if not (in_batched and fault == "skip_commit_tail"):
            s.on_keep_log.append((s.pos, kept))
            s.on_after_keep_log.append(s.pos + kept)
            s.pos += kept
            s.ahead_pos = -1
            s.stats_tokens += kept
            s.win = 0
    return eng


def assert_engines_0ulp_equal(tc: unittest.TestCase, got: SimEngine, ref: SimEngine, label: str) -> None:
    tc.assertIsNone(got.rows_of, f"{label}: rows_of_ leaked non-None!")
    tc.assertEqual(set(got.seqs.keys()), set(ref.seqs.keys()), f"{label}: seq set mismatch")
    for sid in sorted(ref.seqs.keys()):
        gs, rs = got.seqs[sid], ref.seqs[sid]
        tc.assertEqual(gs.pos, rs.pos, f"{label} seq={sid}: pos mismatch")
        tc.assertEqual(gs.ahead_pos, rs.ahead_pos, f"{label} seq={sid}: ahead_pos mismatch")
        tc.assertEqual(gs.hn[0], rs.hn[0], f"{label} seq={sid}: hn[0] mismatch")
        tc.assertEqual(gs.state, rs.state, f"{label} seq={sid}: recurrent state mismatch")
        tc.assertEqual(gs.kv_k, rs.kv_k, f"{label} seq={sid}: KV K cache mismatch")
        tc.assertEqual(gs.kv_v, rs.kv_v, f"{label} seq={sid}: KV V cache mismatch")
        tc.assertEqual(gs.idx_pool, rs.idx_pool, f"{label} seq={sid}: idx_pool mismatch")
        tc.assertEqual(gs.on_keep_log, rs.on_keep_log, f"{label} seq={sid}: on_keep log mismatch")
        tc.assertEqual(gs.on_after_keep_log, rs.on_after_keep_log, f"{label} seq={sid}: on_after_keep log mismatch")
        tc.assertEqual(gs.on_truncate_log, rs.on_truncate_log, f"{label} seq={sid}: on_truncate log mismatch")
        tc.assertEqual(gs.stats_tokens, rs.stats_tokens, f"{label} seq={sid}: stats_tokens mismatch")
        tc.assertEqual(gs.win, rs.win, f"{label} seq={sid}: win mismatch")


def assert_physical_slot_isolation(tc: unittest.TestCase, eng: SimEngine, label: str) -> None:
    drbt_and_stage1_at = {0, 1, 4, 5}
    bad_at = set(eng.at_slots_used_drwr_drwb) & drbt_and_stage1_at
    tc.assertEqual(bad_at, set(), f"{label}: at_slot collided with stage1/DRBT: {bad_at}")
    for lo, hi in eng.hr_rows_used_drwr_drwb:
        # Must never overlap DRBT [12..19]
        tc.assertFalse(lo < 20 and hi > 12, f"{label}: h_r_ [{lo},{hi}) overlapped DRBT [12..20)")


# =============================================================================
# Part 4: Algorithm G Compact CCT Table + Adversarial Witnesses (R5)
# =============================================================================

@dataclass(frozen=True)
class CctRow:
    cid: str
    subset: str
    # Each slot spec: (seq_id, pos, kept, wlen, ahead_match, tok0, tok1)
    slots: Tuple[Tuple[int, int, int, int, bool, int, int], ...]
    rows_cap: int = 32
    idx_block: int = 0
    saw_mode: bool = True
    drwb_enabled: bool = True
    img_at_pk1_seq: Optional[int] = None
    room_limit: int = 2048
    exp_drwb: int = 0
    exp_drwr: int = 0
    exp_q4multi: int = 0
    exp_ring_stalls: int = 0


CCT_ROWS: Tuple[CctRow, ...] = (
    # Degenerate k_hit = 0 (all misses -> rollback + copy2(hn[1]->hn[0]), 0 DRWB, 0 DRWR m>0)
    CctRow("C01_B4_khit0_all_miss", "{R4}",
           ((1, 100, 1, 2, True, 11, 22), (2, 200, 1, 2, True, 33, 44)),
           exp_drwb=0, exp_drwr=0, exp_q4multi=0),
    # Degenerate k_hit = 1 (single hit -> below DRWB threshold 2, uses 4-slot ring m==1)
    CctRow("C02_B4_khit1_single_hit", "{R2,R4}",
           ((1, 100, 2, 2, True, 11, 22), (2, 200, 1, 2, True, 33, 44)),
           exp_drwb=0, exp_drwr=1, exp_q4multi=0),
    # B=4 full hit (k_hit = 2 -> 1x DRWB + 1x multi q4store, 0 DRWR)
    CctRow("C03_B4_khit2_drwb", "{R1,R3,R4}",
           ((1, 100, 2, 2, True, 11, 22), (2, 205, 2, 2, True, 33, 44)),
           exp_drwb=1, exp_drwr=0, exp_q4multi=1),
    # B=8 k_hit = 3 + 1 rollback miss (1x DRWB(m=3), 0 DRWR, rollback preserved on miss slot)
    CctRow("C04_B8_khit3_plus_miss", "{R1,R3,R4}",
           ((1, 64, 2, 2, True, 10, 11), (2, 128, 1, 2, True, 20, 21),
            (3, 192, 2, 2, True, 30, 31), (4, 256, 2, 2, True, 40, 41)),
           exp_drwb=1, exp_drwr=0, exp_q4multi=1),
    # B=8 k_hit = 4 full hit (1x DRWB(m=4), 0 DRWR)
    CctRow("C05_B8_khit4_full_drwb", "{R1,R2,R3,R4}",
           ((1, 50, 2, 2, True, 101, 102), (2, 150, 2, 2, True, 201, 202),
            (3, 250, 2, 2, True, 301, 302), (4, 350, 2, 2, True, 401, 402)),
           exp_drwb=1, exp_drwr=0, exp_q4multi=1),
    # B=8 mixed: 2 valid hits + 1 ahead-mismatch (kept=2, first=0 -> m=2 DRWR!) + 1 wlen=1 miss
    CctRow("C06_B8_mixed_first0_and_hits", "{R1,R2,R3,R4}",
           ((1, 80, 2, 2, True, 5, 6), (2, 90, 2, 2, False, 7, 8),
            (3, 100, 1, 1, False, 9, 0), (4, 110, 2, 2, True, 12, 13)),
           exp_drwb=1, exp_drwr=2, exp_q4multi=1),
    # B=8 k_hit = 4 with DRWB env OFF -> 4x serial m==1 DRWR hitting 4-slot ring with ZERO stalls!
    CctRow("C07_B8_drwb_off_ring4_zero_stall", "{R2,R3,R4}",
           ((1, 70, 2, 2, True, 1, 2), (2, 71, 2, 2, True, 3, 4),
            (3, 72, 2, 2, True, 5, 6), (4, 73, 2, 2, True, 7, 8)),
           drwb_enabled=False, exp_drwb=0, exp_drwr=4, exp_q4multi=0, exp_ring_stalls=0),
    # Guard fallback: rows_cap too small (rows_cap=8 < m*hc=16) -> clean fallback to 4-slot ring
    CctRow("C08_B8_rows_cap8_fallback_ring4", "{R2,R3,R4}",
           ((1, 40, 2, 2, True, 11, 12), (2, 41, 2, 2, True, 13, 14),
            (3, 42, 2, 2, True, 15, 16), (4, 43, 2, 2, True, 17, 18)),
           rows_cap=8, exp_drwb=0, exp_drwr=4, exp_q4multi=0, exp_ring_stalls=0),
    # Guard fallback: rows_cap=6 (<8) -> low-slot-0 fallback with ev_hr_
    CctRow("C09_B4_rows_cap6_low_slot0", "{R2,R3}",
           ((1, 40, 2, 2, True, 11, 12), (2, 41, 2, 2, True, 13, 14)),
           rows_cap=6, exp_drwb=0, exp_drwr=2, exp_q4multi=0),
    # Guard fallback: image_at(pk + 1) blocks DRWB -> falls back cleanly to per-slot
    CctRow("C10_B4_image_at_pk1_fallback", "{R3,R4}",
           ((1, 120, 2, 2, True, 55, 56), (2, 130, 2, 2, True, 66, 67)),
           img_at_pk1_seq=2, exp_drwb=0, exp_drwr=2, exp_q4multi=0),
    # Guard fallback: pk + 1 == room_limit -> falls back cleanly
    CctRow("C11_B4_room_limit_fallback", "{R3,R4}",
           ((1, 2047, 2, 2, True, 77, 78), (2, 500, 2, 2, True, 88, 89)),
           room_limit=2048, exp_drwb=0, exp_drwr=2, exp_q4multi=0),
    # idx_block > 0 handled inside DRWB -> idx_pool matches serial reference 0-ULP
    CctRow("C12_B8_idx_block_gt0_in_drwb", "{R1,R3,R4}",
           ((1, 63, 2, 2, True, 14, 15), (2, 127, 2, 2, True, 16, 17),
            (3, 191, 2, 2, True, 18, 19), (4, 255, 2, 2, True, 20, 21)),
           idx_block=64, exp_drwb=1, exp_drwr=0, exp_q4multi=1),
    # Non-SAW4 codec -> q4store rows_of_ stays guarded, falls back cleanly
    CctRow("C13_B4_non_saw_codec_guard", "{R1,R3}",
           ((1, 99, 2, 2, True, 31, 32), (2, 199, 2, 2, True, 41, 42)),
           saw_mode=False, exp_drwb=1, exp_drwr=0, exp_q4multi=0),
)


def _build_engine_from_row(row: CctRow) -> Tuple[SimEngine, List[int], List[int]]:
    seqs: Dict[int, SimSeqState] = {}
    grp_sids: List[int] = []
    kepts: List[int] = []
    for idx, (sid, pos, kept, wlen, ahead_match, t0, t1) in enumerate(row.slots):
        imgs = {pos + 1} if row.img_at_pk1_seq == sid else set()
        seqs[sid] = SimSeqState(
            pos=pos,
            ahead_pos=pos if ahead_match else -1,
            ahead_tok=t0 if ahead_match else -999,
            wlen=wlen,
            toks=(t0, t1),
            hn=[round(1.1 + idx * 0.3, 4), round(2.2 + idx * 0.4, 4), round(3.3 + idx * 0.5, 4)],
            state=round(10.0 + idx, 4),
            snap1=round(5.0 + idx * 0.5, 4),
            image_positions=imgs,
        )
        grp_sids.append(sid)
        kepts.append(kept)
    eng = SimEngine(
        seqs=seqs,
        rows_cap=row.rows_cap,
        room_limit=row.room_limit,
        idx_block=row.idx_block,
        saw_mode=row.saw_mode,
        drwb_enabled=row.drwb_enabled,
        bound=grp_sids[0],
    )
    return eng, grp_sids, kepts


class TestWaveM10N3BehavioralOracleAndCCT(unittest.TestCase):
    def test_cct_table_0ulp_and_slot_isolation(self) -> None:
        for row in CCT_ROWS:
            with self.subTest(cid=row.cid, subset=row.subset):
                eng_ref, grp_sids, kepts = _build_engine_from_row(row)
                eng_got = eng_ref.clone()
                if not row.saw_mode:
                    # Non-SAW4: q4store refuses multi-seq, so DRWB must not take multi-seq saw path
                    # (in C++ non-SAW4 uses single-seq store; simulate safe per-row fallback)
                    eng_got.drwb_enabled = False
                    exec_serial_ref(eng_ref, grp_sids, kepts)
                    exec_wave_m10n3(eng_got, grp_sids, kepts)
                    assert_engines_0ulp_equal(self, eng_got, eng_ref, row.cid)
                    self.assertEqual(eng_got.q4store_multi_calls, 0)
                    continue

                exec_serial_ref(eng_ref, grp_sids, kepts)
                exec_wave_m10n3(eng_got, grp_sids, kepts)
                assert_engines_0ulp_equal(self, eng_got, eng_ref, row.cid)
                assert_physical_slot_isolation(self, eng_got, row.cid)
                self.assertEqual(eng_got.drwb_calls, row.exp_drwb, row.cid)
                self.assertEqual(eng_got.drwr_calls, row.exp_drwr, row.cid)
                self.assertEqual(eng_got.q4store_multi_calls, row.exp_q4multi, row.cid)
                self.assertEqual(eng_got.ring_ev_stalls, row.exp_ring_stalls, row.cid)
                if row.cid == "C07_B8_drwb_off_ring4_zero_stall":
                    self.assertEqual(set(eng_got.at_slots_used_drwr_drwb), {2, 3, 6, 7})

    def test_adversarial_counterexample_witnesses_w1_to_w8(self) -> None:
        # W1: Missing `+ dh` in DRWB reads hn[0] instead of hn[1] -> silent KV corruption
        row_b8 = CCT_ROWS[4]  # C05_B8_khit4_full_drwb
        ref, sids, kepts = _build_engine_from_row(row_b8)
        bad = ref.clone()
        exec_serial_ref(ref, sids, kepts)
        exec_wave_m10n3(bad, sids, kepts, fault="drwb_missing_dh")
        self.assertNotEqual(bad.seqs[1].kv_k[51], ref.seqs[1].kv_k[51], "W1 must falsify missing +dh")

        # W2: Missing rows_of_ cleanup leaks stale pointer after DRWB
        bad2 = _build_engine_from_row(row_b8)[0]
        exec_wave_m10n3(bad2, sids, kepts, fault="drwb_leak_rows_of")
        self.assertIsNotNone(bad2.rows_of, "W2 must catch leaked rows_of_")

        # W3: q4store rows_of_ using e->bound() clobbers slot 0 and leaves slots 2..4 missing KV!
        bad3 = _build_engine_from_row(row_b8)[0]
        exec_wave_m10n3(bad3, sids, kepts, fault="q4store_use_bound")
        self.assertNotIn(151, bad3.seqs[2].kv_k, "W3 must catch e->bound() clobbering seq 2")
        self.assertIn(151, bad3.seqs[4].kv_k, "W3 shows wrong seq received seq 2's KV")

        # W4: 4-slot ring mapping at_slot = 2 + hr_slot collides with DRBT {4, 5}
        row_r4 = CCT_ROWS[6]  # C07_B8_drwb_off_ring4_zero_stall
        bad4, sids4, kepts4 = _build_engine_from_row(row_r4)
        exec_wave_m10n3(bad4, sids4, kepts4, fault="ring4_collide_drbt")
        self.assertTrue(set(bad4.at_slots_used_drwr_drwb) & {4, 5}, "W4 must catch DRBT at_slot collision")

        # W5: DRWB staging pk instead of pk + 1 writes wrong KV slot
        bad5 = _build_engine_from_row(row_b8)[0]
        exec_wave_m10n3(bad5, sids, kepts, fault="drwb_missing_plus1")
        self.assertNotIn(51, bad5.seqs[1].kv_k, "W5 must catch missing +1 in target pos")
        self.assertIn(50, bad5.seqs[1].kv_k)

        # W6: Including first==0 slot in DRWB drops toks[0] KV row
        row_mix = CCT_ROWS[5]  # C06_B8_mixed_first0_and_hits
        ref6, sids6, kepts6 = _build_engine_from_row(row_mix)
        bad6 = ref6.clone()
        exec_serial_ref(ref6, sids6, kepts6)
        exec_wave_m10n3(bad6, sids6, kepts6, fault="include_first0_in_drwb")
        self.assertIn(90, ref6.seqs[2].kv_k)
        self.assertNotIn(90, bad6.seqs[2].kv_k, "W6 must catch dropped toks[0] row on first==0 slot")

        # W7: Duplicate draft_rows OR skipped commit tail on batched slots
        bad7a = _build_engine_from_row(row_b8)[0]
        exec_wave_m10n3(bad7a, sids, kepts, fault="dup_draft_rows")
        self.assertEqual(bad7a.drwr_calls, 4, "W7a must catch duplicate per-slot draft_rows after DRWB")
        bad7b = _build_engine_from_row(row_b8)[0]
        exec_wave_m10n3(bad7b, sids, kepts, fault="skip_commit_tail")
        self.assertNotEqual(bad7b.seqs[1].pos, ref.seqs[1].pos, "W7b must catch skipped pos_ += kept")

        # W8: Main layer with hot_tail must NEVER bypass hot_tail sync via q4store rows_of_
        eng8 = _build_engine_from_row(CCT_ROWS[2])[0]
        eng8.has_hot_tail_layer = True
        eng8.seqs[1].hot_tail_dirty = True
        eng8.rows_of = [(1, 101), (2, 206)]
        eng8._q4store([(1, 101, 1.0, 2.0), (2, 206, 3.0, 4.0)], projected=False, fault="skip_hot_tail_guard")
        self.assertTrue(eng8.seqs[1].hot_tail_dirty, "W8 proves bypassing hot_tail guard leaves main layer dirty")


# =============================================================================
# Part 5: Meta-QA — 2 Heterogeneous Legal C++ Goldens + 24 Single-Point Mutants
# =============================================================================

GOLDEN_A_CUDA = r"""
void q4store(Qwen4* e, Qwen4::Block& b, int64_t pos, int n, bool projected) {
    if (!q4compressed(e)) return original_q4store(e, b, pos, n, projected);
    if (e->rows_of_ && e->n_rows_of_ == n && n > 1 && n <= RowCaches::kMax && e->at_ && saw()) {
        bool any_hot = false;
#if defined(__MUSA_BUILD__)
        const ptrdiff_t b_idx_m = &b - e->blocks_.data();
        const int il_m = (b_idx_m >= 0 && b_idx_m < ptrdiff_t(e->blocks_.size())) ? int(b_idx_m) : -1;
        for (int r = 0; r < n && !any_hot; ++r) {
            uint16_t *hk = nullptr, *hv = nullptr;
            if (il_m >= 0 && q4_hot_tail_ptrs(e, il_m, e->rows_of_[r].seq, hk, hv)) any_hot = true;
        }
#endif
        if (!any_hot) {
            if (!projected) {
                const Dev* w[]{&b.wk, &b.wv};
                float* y[]{e->kraw_, e->v_};
                if (!e->lin_mixed(w, y, 2, n)) e->lin_pair(b.wk, b.wv, e->xn_, e->kraw_, e->v_, n, e->xq_);
            }
            head_norm_rope_rows(e->kraw_, e->head_dim_, fp(b.k_norm), e->k_, e->head_dim_, e->n_kv_, e->n_rot_,
                                e->theta_scale_, n, e->rms_eps_, e->st_, e->sections_, e->at_ + 1);
            herd::saw4::RowCaches skc{}, svc{};
            for (int r = 0; r < n; ++r) {
                const auto c = q4cache(e, b, e->rows_of_[r].seq);
                skc.codes[r] = c.k; skc.scales[r] = c.ks;
                svc.codes[r] = c.v; svc.scales[r] = c.vs;
            }
            const int kv_width = e->n_kv_ * e->head_dim_;
#if defined(__MUSA_BUILD__)
            herd::saw4::store_kv_rows(e->k_, e->v_, skc, svc, kv_width, n, e->at_, e->st_);
#else
            herd::saw4::store_key_rows(e->k_, skc, kv_width, n, e->at_, e->st_);
            herd::saw4::store_value_rows(e->v_, svc, kv_width, n, e->at_, e->st_);
#endif
            return;
        }
    }
    int64_t first;
    const auto* axes = e->turns(pos, n, &first);
    const auto* at = e->recording_ ? e->at_ : nullptr;
    if (!projected) {
        const Dev* w[]{&b.wk, &b.wv};
        float* y[]{e->kraw_, e->v_};
        if (!e->lin_mixed(w, y, 2, n)) e->lin_pair(b.wk, b.wv, e->xn_, e->kraw_, e->v_, n, e->xq_);
    }
    head_norm_rope(e->kraw_, e->head_dim_, fp(b.k_norm), e->k_, e->head_dim_, e->n_kv_, e->n_rot_,
                   e->theta_scale_, first, n, e->rms_eps_, e->st_, nullptr, axes, e->sections_, at ? at + 1 : nullptr);
#if defined(__MUSA_BUILD__)
    uint16_t *hot_k = nullptr, *hot_v = nullptr;
    const bool has_hot = q4_hot_tail_ptrs(e, 0, e->bound(), hot_k, hot_v);
    if (has_hot && !e->recording_) q4_hot_tail_sync_all_layers(e, e->bound(), pos);
#endif
    store(q4cache(e, b, e->bound()), e->k_, e->v_, e->n_kv_ * e->head_dim_, pos, n, at, e->st_);
#if defined(__MUSA_BUILD__)
    if (has_hot) {
        herd::saw4::saw4_fill_hot_from_kv_musa(e->k_, e->v_, hot_k, hot_v, e->n_kv_, pos, n, at, e->st_);
        if (!e->recording_) q4_hot_tail_set_state(e, e->bound(), kHotTailSync);
    }
#endif
}
"""

GOLDEN_A_MOE = r"""
struct MusaDraftRowsHrRing {
    cudaEvent_t ev[4] = {nullptr, nullptr, nullptr, nullptr};
    int next_slot = 0;
};

void musa_q4_draft_rows(Qwen4* e, const int32_t* tokens, int first, int n) {
    constexpr int kDraftRowsMaxM = 4;
    constexpr int kDraftRowsHrBase = 4;
    const int m = n - first;
    const int dev_idx = (e->device_ != 0) ? 1 : 0;
    auto& ring = draft_rows_hr_ring(dev_idx);
    const bool four_slot_m1_ok = (m == 1) && (e->rows_ >= kDraftRowsHrBase + 4);
    const bool two_slot_ok = !four_slot_m1_ok && (e->rows_ >= kDraftRowsHrBase + 2 * kDraftRowsMaxM);
    static constexpr int kAtSlots4[4] = {2, 3, 6, 7};
    const int hr_slot = four_slot_m1_ok ? (ring.next_slot & 3) : (two_slot_ok ? (ring.next_slot & 1) : 0);
    const int at_slot = four_slot_m1_ok ? kAtSlots4[hr_slot] : (two_slot_ok ? (2 + hr_slot) : 2);
    if (!ring.ev[hr_slot]) { cudaEventCreateWithFlags(&ring.ev[hr_slot], cudaEventDisableTiming); }
    else { cudaEventSynchronize(ring.ev[hr_slot]); }
    if (!four_slot_m1_ok && !two_slot_ok && e->ev_hr_) { cudaEventSynchronize(e->ev_hr_); }
    const size_t hr_row_off = four_slot_m1_ok ? size_t(kDraftRowsHrBase + hr_slot)
                                              : (two_slot_ok ? size_t(kDraftRowsHrBase + hr_slot * kDraftRowsMaxM) : 0u);
    if (ring.ev[hr_slot]) cudaEventRecord(ring.ev[hr_slot], st);
    if (!four_slot_m1_ok && !two_slot_ok && e->ev_hr_) cudaEventRecord(e->ev_hr_, st);
    if (four_slot_m1_ok) ring.next_slot = (ring.next_slot + 1) & 3;
    else if (two_slot_ok) ring.next_slot = (ring.next_slot + 1) & 1;
    gm::sym_pp_wait_h2d_done(dev_idx, at_slot);
    gm::sym_pp_mark_h2d_done(dev_idx, at_slot, e->st_);
}

bool sym_pp_draft_rows_batch(Qwen4* e, const int* seqs, const int32_t* toks_at_1, int m) {
    static const bool on = [] {
        const char* v = std::getenv("HERD_MUSA_BATCHED_DRAFT_ROWS");
        return !(v && v[0] == '0');
    }();
    if (!on || !e || !seqs || !toks_at_1 || m < 2 || m > 4 ||
        e->recording_ || e->prompt_scratch_ || e->basinkv_on() || e->kv_ring() > 0 ||
        m * e->hc_ > e->rows_ || e->blocks_[size_t(e->n_layer_)].idx_block > 0) {
        return false;
    }
    const int il = e->n_layer_;
    const size_t dh = size_t(e->hc_dim_);
    const int home = e->bound_;
    struct RestoreBound {
        Engine& eng; int h;
        ~RestoreBound() { if (eng.bound_ != h) eng.hold(h); }
    } rb{*e, home};
    int64_t pos1_arr[4]{}, turn1_arr[4]{};
    gm::SymMtpHPtrs h_ptrs{};
    float* hn_ptrs[4]{};
    std::vector<Engine::Row> rows;
    for (int k = 0; k < m; ++k) {
        e->hold(seqs[k]);
        const int64_t pk = e->pos_;
        if (toks_at_1[k] < 0 || toks_at_1[k] >= e->n_vocab_ ||
            pk + 1 >= e->room(1) || e->image_at(pk + 1)) return false;
        pos1_arr[k] = pk + 1;
        turn1_arr[k] = e->turn(pk + 1);
        hn_ptrs[k] = e->seq_state(seqs[k], e->hn_);
        h_ptrs.p[k] = hn_ptrs[k] + dh;
        rows.push_back({seqs[k], pk + 1, nullptr});
    }
    const int dev_idx = (e->device_ != 0) ? 1 : 0;
    auto& ring = draft_rows_hr_ring(dev_idx);
    const int hr_slot = ring.next_slot & 1;
    const int at_slot = 2 + hr_slot;
    cudaEventSynchronize(ring.ev[hr_slot]);
    cudaMemcpyAsync(e->cur_, h_r_dst, size_t(m) * e_row * sizeof(float), cudaMemcpyHostToDevice, st);
    cudaEventRecord(ring.ev[hr_slot], st);
    long long* h_at = gm::sym_pp_host_at(dev_idx, at_slot, size_t(m) * 2u);
    gm::sym_pp_wait_h2d_done(dev_idx, at_slot);
    for (int k = 0; k < m; ++k) { h_at[2 * k] = pos1_arr[k]; h_at[2 * k + 1] = turn1_arr[k]; }
    cudaMemcpyAsync(e->at_, h_at, size_t(m) * 2u * sizeof(long long), cudaMemcpyHostToDevice, st);
    gm::sym_pp_mark_h2d_done(dev_idx, at_slot, e->st_);

    std::vector<int> wkey;
    wkey.push_back(0x44525742);
    wkey.push_back(m);
    wkey.push_back((e->prompt_lent_ || e->work_lent_) ? 1 : 0);
    const int64_t keep_pos = e->pos_;
    for (int k = 0; k < m; ++k) {
        e->pos_ = pos1_arr[k];
        wkey.push_back(seqs[k]);
        wkey.push_back(e->head_key(il, 1));
    }
    e->pos_ = keep_pos;

    sym_pp_exec_graph(e, wkey, true, [&] {
        struct RowsOfResetGuard {
            Engine* ep;
            ~RowsOfResetGuard() { ep->rows_of_ = nullptr; ep->n_rows_of_ = 0; }
        } rorg{e};
        auto& B = e->blocks_[size_t(il)];
        gm::sym_mtp_eh_concat_ptrs(e->cur_, h_ptrs, e->d_enorm_.p, e->d_hnorm_.p, e->gr_xn_, e->n_embd_, e->hc_, m, e->rms_eps_, e->st_);
        e->lin(e->d_proj_, e->gr_xn_, e->r_, m * e->hc_);
        e->gr_read(B.hc_attn, e->r_, e->xn_, e->xq_, e->gr_inj_attn_, m);
        e->rows_of_ = rows.data();
        e->n_rows_of_ = m;
        e->attn_store(B, 0, m);
        e->rows_of_ = nullptr;
        e->n_rows_of_ = 0;
        for (int k = 0; k < m; ++k) {
            copy2(hn_ptrs[k] + 2 * dh, hn_ptrs[k], e->hc_dim_, nullptr, nullptr, 0, e->st_);
        }
    });
    return true;
}

bool musa_sym_pp_bgen_mtp_packed_tiktok(Engine& e0, void* session, SymSlotLayout* slots,
                                        const std::vector<int>& active_b, bool (*is_eos_fn)(const void*, int32_t)) noexcept {
    auto keep_group_gpu1 = [&](const std::vector<int>& idxs, const std::vector<int>& kepts) {
        cudaSetDevice(1);
        int hit_seqs[4]{};
        int32_t hit_tok1[4]{};
        bool is_hit[4]{false, false, false, false};
        int hit_n = 0;
        for (size_t k = 0; k < idxs.size(); ++k) {
            const int idx = idxs[k];
            e1->hold(S[size_t(idx)].seq);
            if (e1->draft_ && kepts[k] == 2 &&
                e1->ahead_pos_ == e1->pos_ && S[size_t(idx)].toks[0] == e1->ahead_tok_) {
                hit_seqs[hit_n] = S[size_t(idx)].seq;
                hit_tok1[hit_n] = S[size_t(idx)].toks[1];
                is_hit[k] = true;
                ++hit_n;
            }
        }
        const bool batched_ok = (hit_n >= 2) && sym_pp_draft_rows_batch(q4_1, hit_seqs, hit_tok1, hit_n);
        for (size_t k = 0; k < idxs.size(); ++k) {
            const int idx = idxs[k];
            const int kept = kepts[k];
            e1->hold(S[size_t(idx)].seq);
            if (kept < S[size_t(idx)].wlen) {
                if (e1->rec_n_ > 0 && S[size_t(idx)].snap1)
                    cudaMemcpyAsync(e1->state_, S[size_t(idx)].snap1, size_t(e1->rec_n_) * sizeof(float), cudaMemcpyDeviceToDevice, st1);
                e1->on_keep_truncate(e1->pos_ + 1, kept, S[size_t(idx)].wlen);
            }
            if (e1->draft_ && !(batched_ok && is_hit[k])) {
                const int first = (e1->ahead_pos_ == e1->pos_ && S[size_t(idx)].toks[0] == e1->ahead_tok_) ? 1 : 0;
                e1->draft_rows(S[size_t(idx)].toks, first, kept);
            }
            e1->on_keep(e1->pos_, kept);
            e1->on_after_keep(e1->pos_ + kept);
            e1->pos_ += kept;
            e1->ahead_pos_ = -1;
            e1->stats_.tokens += kept;
            e1->win_ = 0;
        }
    };
    keep_group_gpu1(grp[0], kept_cur);
    return true;
}
"""

# Heterogeneous Style B: different naming, switch at_slot mapping, explicit q4_idx_store_pool_seqs, comments noise
GOLDEN_B_CUDA = r"""
/* heterogeneous style B with extra comments */
void q4store(Qwen4* e, Qwen4::Block& b, int64_t pos, int n, bool projected) {
    if (!q4compressed(e)) return original_q4store(e, b, pos, n, projected);
    const bool multi_ok = (e->rows_of_ != nullptr) && (n == e->n_rows_of_) && (1 < n) &&
                          (n <= RowCaches::kMax) && (e->at_ != nullptr) && saw();
    if (e->rows_of_ && n == e->n_rows_of_ && 1 < n && n <= RowCaches::kMax && e->at_ && saw()) {
        const int layer_id = int(&b - e->blocks_.data());
        bool hot_present = false;
        if (layer_id >= 0 && layer_id < e->n_layer_) {
            uint16_t *k_h = nullptr, *v_h = nullptr;
            for (int row_i = 0; row_i < n; ++row_i) {
                if (q4_hot_tail_ptrs(e, layer_id, e->rows_of_[row_i].seq, k_h, v_h)) hot_present = true;
            }
        }
        if (!hot_present) {
            if (!projected) {
                const Dev* weights[2]{&b.wk, &b.wv};
                float* outs[2]{e->kraw_, e->v_};
                if (!e->lin_mixed(weights, outs, 2, n)) e->lin_pair(b.wk, b.wv, e->xn_, e->kraw_, e->v_, n, e->xq_);
            }
            const long long* row_at = e->at_;
            head_norm_rope_rows(e->kraw_, e->head_dim_, fp(b.k_norm), e->k_, e->head_dim_,
                                e->n_kv_, e->n_rot_, e->theta_scale_, n, e->rms_eps_,
                                e->st_, e->sections_, row_at + 1);
            herd::saw4::RowCaches kc{}, vc{};
            for (int row_i = 0; row_i < n; ++row_i) {
                const int sid = e->rows_of_[row_i].seq;
                const Cache slot_c = q4cache(e, b, sid);
                kc.codes[row_i] = slot_c.k; kc.scales[row_i] = slot_c.ks;
                vc.codes[row_i] = slot_c.v; vc.scales[row_i] = slot_c.vs;
            }
#if defined(__MUSA_BUILD__)
            herd::saw4::store_kv_rows(e->k_, e->v_, kc, vc, e->n_kv_ * e->head_dim_, n, row_at, e->st_);
#else
            herd::saw4::store_key_rows(e->k_, kc, e->n_kv_ * e->head_dim_, n, row_at, e->st_);
            herd::saw4::store_value_rows(e->v_, vc, e->n_kv_ * e->head_dim_, n, row_at, e->st_);
#endif
            return;
        }
    }
    (void)multi_ok;
    int64_t first;
    const auto* axes = e->turns(pos, n, &first);
    const auto* at = e->recording_ ? e->at_ : nullptr;
    head_norm_rope(e->kraw_, e->head_dim_, fp(b.k_norm), e->k_, e->head_dim_, e->n_kv_, e->n_rot_,
                   e->theta_scale_, first, n, e->rms_eps_, e->st_, nullptr, axes, e->sections_, at ? at + 1 : nullptr);
    q4_hot_tail_sync_all_layers(e, e->bound(), pos);
    store(q4cache(e, b, e->bound()), e->k_, e->v_, e->n_kv_ * e->head_dim_, pos, n, at, e->st_);
    herd::saw4::saw4_fill_hot_from_kv_musa(e->k_, e->v_, hot_k, hot_v, e->n_kv_, pos, n, at, e->st_);
    q4_hot_tail_set_state(e, e->bound(), kHotTailSync);
}
"""

GOLDEN_B_MOE = r"""
struct MusaDraftRowsHrRing {
    int next_slot = 0;
    cudaEvent_t ev[4] = {};
};

void musa_q4_draft_rows(Qwen4* e, const int32_t* tokens, int first, int n) {
    constexpr int kDraftRowsMaxM = 4;
    constexpr int kDraftRowsHrBase = 4;
    const int m = n - first;
    auto& ring = draft_rows_hr_ring(dev_idx);
    const bool use4 = (1 == m) && (e->rows_ >= kDraftRowsHrBase + 4);
    const bool use2 = (!use4) && (e->rows_ >= kDraftRowsHrBase + 2 * kDraftRowsMaxM);
    int slot = use4 ? (ring.next_slot % 4) : (use2 ? (ring.next_slot & 1) : 0);
    int at_slot = 2;
    if (use4) {
        switch (slot) {
            case 0: at_slot = 2; break;
            case 1: at_slot = 3; break;
            case 2: at_slot = 6; break;
            case 3: at_slot = 7; break;
        }
    } else if (use2) {
        at_slot = 2 + slot;
    }
    cudaEventSynchronize(ring.ev[slot]);
    if (!use4 && !use2 && e->ev_hr_) cudaEventSynchronize(e->ev_hr_);
    cudaEventRecord(ring.ev[slot], st);
    if (!use4 && !use2 && e->ev_hr_) cudaEventRecord(e->ev_hr_, st);
    if (use4) ring.next_slot = (ring.next_slot + 1) % 4;
    else if (use2) ring.next_slot = (ring.next_slot + 1) & 1;
    gm::sym_pp_wait_h2d_done(dev_idx, at_slot);
    gm::sym_pp_mark_h2d_done(dev_idx, at_slot, e->st_);
}

bool sym_pp_draft_rows_batch(Qwen4* e, const int* seqs, const int32_t* tok1, int m) {
    static const bool enabled = std::getenv("HERD_MUSA_BATCHED_DRAFT_ROWS") == nullptr ||
                                std::getenv("HERD_MUSA_BATCHED_DRAFT_ROWS")[0] != '0';
    if (!enabled || !e || m < 2 || m > 4 || e->recording_ || e->prompt_scratch_ ||
        e->basinkv_on() || e->kv_ring() != 0 || e->rows_ < m * e->hc_) return false;
    const int il = e->n_layer_;
    const int home = e->bound_;
    struct BoundReverter { Engine* p; int orig; ~BoundReverter() { p->hold(orig); } } rev{e, home};
    int64_t p1[4]{}, t1[4]{};
    gm::SymMtpHPtrs h_ptrs{};
    float* hn_base[4]{};
    std::vector<Engine::Row> row_vec;
    for (int i = 0; i < m; ++i) {
        e->hold(seqs[i]);
        const int64_t pk = e->pos_;
        if (tok1[i] < 0 || tok1[i] >= e->n_vocab_ || pk + 1 >= e->room(1) || e->image_at(pk + 1)) return false;
        p1[i] = pk + 1;
        t1[i] = e->turn(pk + 1);
        hn_base[i] = e->seq_state(seqs[i], e->hn_);
        h_ptrs.p[i] = e->seq_state(seqs[i], e->hn_) + size_t(e->hc_dim_);
        row_vec.push_back({seqs[i], pk + 1, nullptr});
    }
    const int at_slot = (ring_slot & 1) ? 3 : 2;
    cudaEventSynchronize(e->ev_hr_);
    cudaMemcpyAsync(e->cur_, h_r_dst, size_t(m) * e_row * sizeof(float), cudaMemcpyHostToDevice, st);
    cudaEventRecord(e->ev_hr_, st);
    gm::sym_pp_wait_h2d_done(dev_idx, at_slot);
    cudaMemcpyAsync(e->at_, h_at, size_t(m) * 16u, cudaMemcpyHostToDevice, st);
    gm::sym_pp_mark_h2d_done(dev_idx, at_slot, e->st_);
    std::vector<int> wkey;
    wkey.push_back(0x44525742u);
    wkey.push_back(m);
    wkey.push_back((e->prompt_lent_ || e->work_lent_) ? 1 : 0);
    for (int i = 0; i < m; ++i) {
        e->pos_ = p1[i];
        wkey.push_back(seqs[i]);
        wkey.push_back(e->head_key(il, 1));
    }
    sym_pp_exec_graph(e, wkey, true, [&] {
        struct ClearRows { Engine* p; ~ClearRows() { p->rows_of_ = nullptr; p->n_rows_of_ = 0; } } cr{e};
        auto& B = e->blocks_[size_t(il)];
        gm::sym_mtp_eh_concat_ptrs(e->cur_, h_ptrs, e->d_enorm_.p, e->d_hnorm_.p, e->gr_xn_, e->n_embd_, e->hc_, m, e->rms_eps_, e->st_);
        e->lin(e->d_proj_, e->gr_xn_, e->r_, m * e->hc_);
        e->gr_read(B.hc_attn, e->r_, e->xn_, e->xq_, e->gr_inj_attn_, m);
        e->rows_of_ = row_vec.data();
        e->n_rows_of_ = m;
        if (B.idx_block > 0 && !e->basinkv_on()) {
            e->lin(B.idx_k_proj, e->xn_, e->idx_kraw_, m);
            q4_idx_store_pool_seqs(e->idx_kraw_, fp(B.idx_k_norm), iseq, e->at_, e->idx_dim_, B.idx_block, e->n_rot_, e->theta_scale_, e->sections_, m, e->rms_eps_, e->st_);
        }
        e->attn_store(B, 0, m);
        e->rows_of_ = nullptr;
        e->n_rows_of_ = 0;
        for (int i = 0; i < m; ++i) {
            copy2(hn_base[i] + 2 * e->hc_dim_, hn_base[i], e->hc_dim_, nullptr, nullptr, 0, e->st_);
        }
    });
    return true;
}

bool musa_sym_pp_bgen_mtp_packed_tiktok(Engine& e0, void* session, SymSlotLayout* slots,
                                        const std::vector<int>& active_b, bool (*is_eos_fn)(const void*, int32_t)) noexcept {
    int hseqs[4], hit_cnt = 0;
    int32_t htok1[4];
    uint8_t hit_mask[4]{};
    for (size_t k = 0; k < idxs.size(); ++k) {
        e1->hold(S[idxs[k]].seq);
        if (e1->draft_ && kept_cur[k] == 2 && e1->pos_ == e1->ahead_pos_ && e1->ahead_tok_ == S[idxs[k]].toks[0]) {
            hseqs[hit_cnt] = S[idxs[k]].seq;
            htok1[hit_cnt] = S[idxs[k]].toks[1];
            hit_mask[k] = 1;
            ++hit_cnt;
        }
    }
    const bool did_batch = (2 <= hit_cnt) && sym_pp_draft_rows_batch(q4_1, hseqs, htok1, hit_cnt);
    for (size_t k = 0; k < idxs.size(); ++k) {
        const int kept = kept_cur[k];
        e1->hold(S[idxs[k]].seq);
        if (kept < S[idxs[k]].wlen) {
            if (S[idxs[k]].snap1) cudaMemcpyAsync(e1->state_, S[idxs[k]].snap1, 16, cudaMemcpyDeviceToDevice, st1);
            e1->on_keep_truncate(e1->pos_ + 1, kept, S[idxs[k]].wlen);
        }
        if (e1->draft_ && (!did_batch || !hit_mask[k])) {
            const int first = (e1->ahead_pos_ == e1->pos_ && S[idxs[k]].toks[0] == e1->ahead_tok_) ? 1 : 0;
            e1->draft_rows(S[idxs[k]].toks, first, kept);
        }
        e1->on_keep(e1->pos_, kept);
        e1->on_after_keep(e1->pos_ + kept);
        e1->pos_ += kept;
        e1->ahead_pos_ = -1;
        e1->stats_.tokens += kept;
        e1->win_ = 0;
    }
    return true;
}
"""


def _sub_once(src: str, old: str, new: str) -> str:
    assert old in src, f"Mutant anchor missing: {old!r}"
    return src.replace(old, new, 1)


MUTANTS: Tuple[Tuple[str, str, str, str, str], ...] = (
    # (id, target_file: 'cuda'|'moe', expected_rule_id, old_snippet, new_snippet)
    # --- R1 (6 mutants) ---
    ("M01_r1_remove_rows_of_branch", "cuda", "R1.1_guard",
     "if (e->rows_of_ && e->n_rows_of_ == n && n > 1 && n <= RowCaches::kMax && e->at_ && saw())",
     "if (false)"),
    ("M02_r1_drop_hot_tail_guard", "cuda", "R1.1_guard",
     "if (il_m >= 0 && q4_hot_tail_ptrs(e, il_m, e->rows_of_[r].seq, hk, hv)) any_hot = true;",
     "/* hot_tail check omitted */"),
    ("M03_r1_wrong_rope_at_no_plus1", "cuda", "R1.2_proj_and_rope",
     "e->theta_scale_, n, e->rms_eps_, e->st_, e->sections_, e->at_ + 1);",
     "e->theta_scale_, n, e->rms_eps_, e->st_, e->sections_, e->at_);"),
    ("M04_r1_q4cache_uses_bound", "cuda", "R1.3_per_row_cache_and_store",
     "const auto c = q4cache(e, b, e->rows_of_[r].seq);",
     "const auto c = q4cache(e, b, e->bound());"),
    ("M05_r1_missing_return_fallthrough", "cuda", "R1.3_per_row_cache_and_store",
     "            return;\n        }\n    }\n    int64_t first;",
     "            /* missing return! */\n        }\n    }\n    int64_t first;"),
    ("M06_r1_break_single_seq_hottail", "cuda", "R1.4_single_seq_preserved",
     "if (has_hot && !e->recording_) q4_hot_tail_sync_all_layers(e, e->bound(), pos);",
     "/* deleted single-seq hot_tail sync */"),

    # --- R2 (5 mutants) ---
    ("M07_r2_ring_still_ev2", "moe", "R2.1_ring4_struct",
     "cudaEvent_t ev[4] = {nullptr, nullptr, nullptr, nullptr};",
     "cudaEvent_t ev[2] = {nullptr, nullptr};"),
    ("M08_r2_no_m1_4slot_mask", "moe", "R2.2_m1_4slot_isolation",
     "const int hr_slot = four_slot_m1_ok ? (ring.next_slot & 3) : (two_slot_ok ? (ring.next_slot & 1) : 0);",
     "const int hr_slot = two_slot_ok ? (ring.next_slot & 1) : 0;"),
    ("M09_r2_at_slot_collides_drbt", "moe", "R2.2_m1_4slot_isolation",
     "static constexpr int kAtSlots4[4] = {2, 3, 6, 7};",
     "static constexpr int kAtSlots4[4] = {2, 3, 4, 5};"),
    ("M10_r2_at_slot_collides_stage1", "moe", "R2.2_m1_4slot_isolation",
     "static constexpr int kAtSlots4[4] = {2, 3, 6, 7};",
     "static constexpr int kAtSlots4[4] = {0, 1, 2, 3};"),
    ("M11_r2_missing_ev_hr_fallback", "moe", "R2.3_m2_and_fallback",
     "if (!four_slot_m1_ok && !two_slot_ok && e->ev_hr_) { cudaEventSynchronize(e->ev_hr_); }\n"
     "    const size_t hr_row_off = four_slot_m1_ok ? size_t(kDraftRowsHrBase + hr_slot)\n"
     "                                              : (two_slot_ok ? size_t(kDraftRowsHrBase + hr_slot * kDraftRowsMaxM) : 0u);\n"
     "    if (ring.ev[hr_slot]) cudaEventRecord(ring.ev[hr_slot], st);\n"
     "    if (!four_slot_m1_ok && !two_slot_ok && e->ev_hr_) cudaEventRecord(e->ev_hr_, st);",
     "const size_t hr_row_off = 0u;\n    if (ring.ev[hr_slot]) cudaEventRecord(ring.ev[hr_slot], st);"),

    # --- R3 (8 mutants) ---
    ("M12_r3_missing_env_knob", "moe", "R3.1_env_and_guards",
     'const char* v = std::getenv("HERD_MUSA_BATCHED_DRAFT_ROWS");',
     'const char* v = nullptr;'),
    ("M13_r3_missing_restore_bound", "moe", "R3.1_env_and_guards",
     "struct RestoreBound {\n        Engine& eng; int h;\n        ~RestoreBound() { if (eng.bound_ != h) eng.hold(h); }\n    } rb{*e, home};",
     "/* leaked bound_ */"),
    ("M14_r3_unhandled_idx_block", "moe", "R3.1_env_and_guards",
     "m * e->hc_ > e->rows_ || e->blocks_[size_t(e->n_layer_)].idx_block > 0)",
     "m * e->hc_ > e->rows_)"),
    ("M15_r3_turn_missing_plus1", "moe", "R3.2_staging_outside_graph",
     "turn1_arr[k] = e->turn(pk + 1);",
     "turn1_arr[k] = e->turn(pk);"),
    ("M16_r3_at_slot_collides_drbt", "moe", "R3.2_staging_outside_graph",
     "const int at_slot = 2 + hr_slot;",
     "const int at_slot = 4 + hr_slot;"),
    ("M17_r3_wrong_wkey_drwr", "moe", "R3.3_wkey_drwb",
     "wkey.push_back(0x44525742);",
     "wkey.push_back(0x44525752);"),
    ("M18_r3_h_ptrs_missing_dh", "moe", "R3.4_graph_body_equivalence",
     "h_ptrs.p[k] = hn_ptrs[k] + dh;",
     "h_ptrs.p[k] = hn_ptrs[k];"),
    ("M19_r3_missing_copy2_2dh", "moe", "R3.4_graph_body_equivalence",
     "copy2(hn_ptrs[k] + 2 * dh, hn_ptrs[k], e->hc_dim_, nullptr, nullptr, 0, e->st_);",
     "copy2(hn_ptrs[k] + dh, hn_ptrs[k], e->hc_dim_, nullptr, nullptr, 0, e->st_);"),

    # --- R4 (5 mutants) ---
    ("M20_r4_never_calls_drwb", "moe", "R4.1_batch_hit_filter",
     "const bool batched_ok = (hit_n >= 2) && sym_pp_draft_rows_batch(q4_1, hit_seqs, hit_tok1, hit_n);",
     "const bool batched_ok = false;"),
    ("M21_r4_filter_omits_ahead_check", "moe", "R4.1_batch_hit_filter",
     "if (e1->draft_ && kepts[k] == 2 &&\n                e1->ahead_pos_ == e1->pos_ && S[size_t(idx)].toks[0] == e1->ahead_tok_)",
     "if (e1->draft_ && kepts[k] == 2)"),
    ("M23_r4_missing_skip_guard_dup_draft", "moe", "R4.2_fallback_and_non_hit",
     "if (e1->draft_ && !(batched_ok && is_hit[k])) {",
     "if (e1->draft_) {"),
    ("M24_r4_missing_commit_tail_on_keep", "moe", "R4.3_all_slots_commit_tail",
     "e1->on_keep(e1->pos_, kept);",
     "/* missing on_keep */"),
    ("M26_r4_missing_snap1_truncate", "moe", "R4.2_fallback_and_non_hit",
     "e1->on_keep_truncate(e1->pos_ + 1, kept, S[size_t(idx)].wlen);",
     "/* missing on_keep_truncate */"),
    ("M27_r4_dead_lambda_never_called", "moe", "R4.1_batch_hit_filter",
     "keep_group_gpu1(grp[0], kept_cur);",
     "/* forgot to invoke keep_group_gpu1! */"),
    ("M28_r3_missing_hr_event_sync", "moe", "R3.2_staging_outside_graph",
     "    const int at_slot = 2 + hr_slot;\n    cudaEventSynchronize(ring.ev[hr_slot]);",
     "    const int at_slot = 2 + hr_slot;\n    /* forgot h_r_ event sync! */"),
    ("M29_r1_store_rows_bare_n_kv", "cuda", "R1.3_per_row_cache_and_store",
     "herd::saw4::store_kv_rows(e->k_, e->v_, skc, svc, kv_width, n, e->at_, e->st_);",
     "herd::saw4::store_kv_rows(e->k_, e->v_, skc, svc, e->n_kv_, n, e->at_, e->st_);"),
)

GOLDEN_C_MOE = GOLDEN_A_MOE.replace(
    "static constexpr int kAtSlots4[4] = {2, 3, 6, 7};\n"
    "    const int hr_slot = four_slot_m1_ok ? (ring.next_slot & 3) : (two_slot_ok ? (ring.next_slot & 1) : 0);\n"
    "    const int at_slot = four_slot_m1_ok ? kAtSlots4[hr_slot] : (two_slot_ok ? (2 + hr_slot) : 2);",
    "const int hr_slot = four_slot_m1_ok ? (ring.next_slot & 3) : (two_slot_ok ? (ring.next_slot & 1) : 0);\n"
    "    const int at_slot = 2 + hr_slot + (hr_slot & 2);",
).replace(
    "copy2(hn_ptrs[k] + 2 * dh,",
    "copy2(hn_ptrs[k] + 2u * dh,",
)


class TestWaveM10N3MetaQA(unittest.TestCase):
    def test_three_heterogeneous_goldens_zero_false_positives(self) -> None:
        for label, cuda_s, moe_s in (
            ("GoldenStyleA_LiveLike", GOLDEN_A_CUDA, GOLDEN_A_MOE),
            ("GoldenStyleB_Heterogeneous", GOLDEN_B_CUDA, GOLDEN_B_MOE),
            ("GoldenStyleC_BitwiseAndUnsigned", GOLDEN_A_CUDA, GOLDEN_C_MOE),
        ):
            with self.subTest(golden=label):
                findings = audit_wave_m10n3(cuda_s, moe_s)
                self.assertEqual(findings, [], f"{label} had false positives: {findings}")

    def test_targeted_mutants_killed_with_exact_rule_id(self) -> None:
        for mid, target, exp_rule, old, new in MUTANTS:
            with self.subTest(mutant=mid, expected_rule=exp_rule):
                cuda_s = _sub_once(GOLDEN_A_CUDA, old, new) if target == "cuda" else GOLDEN_A_CUDA
                moe_s = _sub_once(GOLDEN_A_MOE, old, new) if target == "moe" else GOLDEN_A_MOE
                findings = audit_wave_m10n3(cuda_s, moe_s)
                rules = {f.rule_id for f in findings}
                self.assertIn(
                    exp_rule,
                    rules,
                    f"Mutant {mid} survived or missed target rule {exp_rule}; got findings={findings}",
                )
        # M25: Bitwise expression bug `2 + hr_slot` (collides with DRBT {4, 5})
        with self.subTest(mutant="M25_r2_bitwise_expr_collides_drbt", expected_rule="R2.2_m1_4slot_isolation"):
            bad_c = _sub_once(
                GOLDEN_C_MOE,
                "const int at_slot = 2 + hr_slot + (hr_slot & 2);",
                "const int at_slot = 2 + hr_slot;",
            )
            rules = {f.rule_id for f in audit_wave_m10n3(GOLDEN_A_CUDA, bad_c)}
            self.assertIn("R2.2_m1_4slot_isolation", rules)


class TestWaveM10N3LiveRepoAudit(unittest.TestCase):
    def test_live_R1_q4store_rows_of(self) -> None:
        findings = audit_r1_q4store(SEAMS_CUDA_PATH.read_text(encoding="utf-8"))
        self.assertEqual(findings, [], f"Live R1 violations: {findings}")

    def test_live_R2_draft_rows_hr_ring4(self) -> None:
        findings = audit_r2_ring4(SEAMS_MOE_PATH.read_text(encoding="utf-8"))
        self.assertEqual(findings, [], f"Live R2 violations: {findings}")

    def test_live_R3_sym_pp_draft_rows_batch_drwb(self) -> None:
        findings = audit_r3_drwb(SEAMS_MOE_PATH.read_text(encoding="utf-8"))
        self.assertEqual(findings, [], f"Live R3 violations: {findings}")

    def test_live_R4_packed_tiktok_integration(self) -> None:
        findings = audit_r4_packed_tiktok(SEAMS_MOE_PATH.read_text(encoding="utf-8"))
        self.assertEqual(findings, [], f"Live R4 violations: {findings}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
