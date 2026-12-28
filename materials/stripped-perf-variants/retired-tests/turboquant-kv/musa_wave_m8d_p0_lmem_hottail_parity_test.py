#!/usr/bin/env python3
"""Wave M8-D P0 Adversarial QA Suite: 0-LMEM store_kv_rows, Hot-Tail Graph Replay,
__expf Parity, Packed MTP wkey, and M6-C Default-OFF Governance.

Ordered requirement list (N = 7, error-prone & highest blast-radius first):
  R1 (Bug A1): saw4.hip::store_kv_rows MUSA 0-LMEM 4-row chunk loop + pointer
               advancement (k/v += base*width, at += 2*base) + tail clamping +
               unconditional return (never falls through to encode_kv_rows_host).
  R2 (Bug A2a): seams_cuda.cpp::q4_hot_tail_prepare_batch_seq_one relaxes flush
                predicate to `cur_st != kHotTailColdAhead` (catches Graph Replay
                stuck in kHotTailSync) while keeping 64-slot block check, non-GDN
                layer loop, and trailing kHotTailColdAhead transition.
  R3 (Bug A2b): seams_cuda.cpp exports MUSA `herd_q4_hot_tail_mark_hot_ahead`
                (walks Engine::next_ chain, sets kHotTailHotAhead, noexcept) AND
                grouped-moe/src/seams.cpp declares its weak extern "C" symbol.
  R4 (Bug A2c): grouped-moe/src/seams.cpp synchronizes hot-tail before BOTH
                musa_sym_pp_bgen_step paths (single/EP2/burst<=0 AND Plan A
                Tik-Tok: prepare_batch for >=2-row groups, dual-card
                prepare_single for 1-row groups) AND marks HotAhead on
                sym_pp_launch_stage{0,1} (ONLY when n == 1) and
                sym_pp_window_stage{0,1}.
  R5 (Bug A3a): imma_u4_experts.hip::imma_quant_compact_mulsig_4096_kernel uses
                `__expf(-v)` (1-ULP parity with inline_mulsig_4096_r{1,2,4}),
                zero bare `expf(...)` calls.
  R6 (Bug A3b): seams.cpp::sym_pp_packed_mtp_stage{0,1} builds `wkey` per slot k
                using `head_key(il, wlens[k])` with slot start `pos_`, preserves
                per-row `seq`/`snap` discriminators, and restores `pos_ = keep_pos`.
  R7 (Wave M8): seams.cpp::herd_imma_qsa_mixed_prep_rN gates
                `HERD_MUSA_QSA_FUSE_MIXED4_PREP` opt-in (default OFF; only `=1`
                enables it, protecting against -6.3..-9.3 tok/s S80 regression).

Run standalone or with unittest/pytest:
  PYTHONDONTWRITEBYTECODE=1 python3 \
    features/turboquant-kv/tests/musa_wave_m8d_p0_lmem_hottail_parity_test.py
"""

from __future__ import annotations

import functools
import pathlib
import re
import subprocess
import sys
import tempfile
import unittest
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
SAW4_HIP = REPO_ROOT / "features" / "turboquant-kv" / "src" / "saw4.hip"
SEAMS_CUDA_CPP = REPO_ROOT / "features" / "turboquant-kv" / "src" / "seams_cuda.cpp"
GM_SEAMS_CPP = REPO_ROOT / "features" / "grouped-moe" / "src" / "seams.cpp"
IMMA_U4_HIP = REPO_ROOT / "features" / "grouped-moe" / "src" / "imma_u4_experts.hip"

K_HOT_TAIL_BLOCK = 64
K_SAW_GROUP_DIM = 128
K_ROW_CACHES_MAX = 32


# =============================================================================
# 1. Comment-Safe C++ Parsing & Structural Extraction Utilities
# =============================================================================


def strip_cpp_comments(src: str) -> str:
    """Strip // and /* ... */ comments while preserving string literals & newlines."""
    out: List[str] = []
    i, n = 0, len(src)
    while i < n:
        ch = src[i]
        if ch in ('"', "'"):
            quote = ch
            out.append(ch)
            i += 1
            while i < n:
                c = src[i]
                out.append(c)
                if c == "\\" and i + 1 < n:
                    out.append(src[i + 1])
                    i += 2
                    continue
                i += 1
                if c == quote:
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


def find_balanced_block(src: str, open_idx: int) -> Tuple[int, int]:
    """Return (open_idx, close_idx_exclusive) for balanced `{ ... }` starting at open_idx."""
    assert src[open_idx] == "{"
    depth = 0
    i, n = open_idx, len(src)
    while i < n:
        ch = src[i]
        if ch in ('"', "'"):
            quote = ch
            i += 1
            while i < n:
                if src[i] == "\\" and i + 1 < n:
                    i += 2
                    continue
                if src[i] == quote:
                    i += 1
                    break
                i += 1
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return open_idx, i + 1
        i += 1
    raise ValueError(f"Unbalanced '{{' starting at offset {open_idx}")


def extract_function_body(clean_src: str, fn_name: str) -> Optional[str]:
    """Extract the full `{ ... }` body of a C++/HIP function definition named `fn_name`."""
    pat = re.compile(rf"\b{re.escape(fn_name)}\s*\(")
    for m in pat.finditer(clean_src):
        # Skip member calls like `obj.fn_name(` or `ptr->fn_name(`
        pre = clean_src[max(0, m.start() - 3) : m.start()]
        if pre.endswith(".") or pre.endswith("->"):
            continue
        # Match balanced parameter list `(...)`
        i = m.end() - 1
        depth = 0
        n = len(clean_src)
        while i < n:
            ch = clean_src[i]
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth == 0:
                    i += 1
                    break
            i += 1
        if depth != 0:
            continue
        # Scan optional qualifiers (noexcept, const, __attribute__, etc.) until `{` or `;`
        tail = clean_src[i : min(n, i + 160)]
        qm = re.match(r"^[\s\w:()*,&<>\[\]\"=]*?([\{;])", tail)
        if not qm or qm.group(1) != "{":
            continue
        brace_idx = i + qm.start(1)
        _, end_idx = find_balanced_block(clean_src, brace_idx)
        return clean_src[brace_idx:end_idx]
    return None


def extract_musa_guard_blocks(clean_src: str) -> List[str]:
    """Extract all `#if defined(__MUSA_BUILD__)` / `#ifdef __MUSA_BUILD__` regions."""
    lines = clean_src.splitlines()
    blocks: List[str] = []
    i, n = 0, len(lines)
    while i < n:
        stripped = lines[i].strip()
        if re.match(r"^#\s*(?:if\s+defined\s*\(\s*__MUSA_BUILD__\s*\)(?:\s|$)|ifdef\s+__MUSA_BUILD__\b)", stripped):
            depth = 1
            buf: List[str] = []
            i += 1
            while i < n and depth > 0:
                s = lines[i].strip()
                if re.match(r"^#\s*if\b|^#\s*ifdef\b|^#\s*ifndef\b", s):
                    depth += 1
                    buf.append(lines[i])
                elif re.match(r"^#\s*endif\b", s):
                    depth -= 1
                    if depth > 0:
                        buf.append(lines[i])
                elif depth == 1 and re.match(r"^#\s*(?:else|elif)\b", s):
                    # Stop capturing the MUSA true-branch on `#else` / `#elif`
                    blocks.append("\n".join(buf))
                    buf = []
                    # Advance to matching `#endif`
                    while i + 1 < n and depth > 0:
                        i += 1
                        s2 = lines[i].strip()
                        if re.match(r"^#\s*if\b|^#\s*ifdef\b|^#\s*ifndef\b", s2):
                            depth += 1
                        elif re.match(r"^#\s*endif\b", s2):
                            depth -= 1
                    break
                else:
                    buf.append(lines[i])
                i += 1
            if buf:
                blocks.append("\n".join(buf))
        else:
            i += 1
    return blocks


def extract_balanced_call_args(text: str, call_name: str) -> List[List[str]]:
    """Return top-level comma-separated argument lists for every call `call_name(...)`."""
    results: List[List[str]] = []
    pat = re.compile(rf"\b{re.escape(call_name)}\s*\(")
    for m in pat.finditer(text):
        i = m.end()
        n = len(text)
        depth = 1
        cur: List[str] = []
        args: List[str] = []
        while i < n and depth > 0:
            ch = text[i]
            if ch in ('"', "'"):
                q = ch
                cur.append(ch)
                i += 1
                while i < n:
                    cur.append(text[i])
                    if text[i] == "\\" and i + 1 < n:
                        cur.append(text[i + 1])
                        i += 2
                        continue
                    if text[i] == q:
                        i += 1
                        break
                    i += 1
                continue
            if ch in "([{":
                depth += 1
                cur.append(ch)
            elif ch in ")]}":
                depth -= 1
                if depth == 0:
                    args.append("".join(cur).strip())
                    break
                cur.append(ch)
            elif ch == "," and depth == 1:
                args.append("".join(cur).strip())
                cur = []
            else:
                cur.append(ch)
            i += 1
        results.append(args)
    return results


# =============================================================================
# 2. Source Contract Auditor (R1 .. R7)
# =============================================================================


@dataclass(frozen=True)
class Violation:
    rule: str
    file: str
    detail: str


def _resolve_local_init(body: str, expr: str) -> str:
    """Resolve one level of local C++ pointer/index variable initializer inside `body`."""
    ident = expr.strip()
    if not re.match(r"^[A-Za-z_]\w*$", ident):
        return ident
    m = re.search(rf"\b{re.escape(ident)}\s*=\s*([^;]+);", body)
    return m.group(1).strip() if m else ident


def _audit_r1_store_kv_rows(saw4_clean: str) -> List[Violation]:
    v: List[Violation] = []
    fn = extract_function_body(saw4_clean, "store_kv_rows")
    if not fn:
        return [Violation("R1", "saw4.hip", "store_kv_rows definition not found")]

    musa_blocks = extract_musa_guard_blocks(fn)
    if not musa_blocks:
        return [Violation("R1", "saw4.hip", "store_kv_rows missing #if defined(__MUSA_BUILD__) block")]
    mb = "\n".join(musa_blocks)

    # 1. Must iterate rows in <=4-row chunks: supports `for (... base = 0; base < rows; base += 4|chunk| )` or `while (base < rows)`
    loop_m = re.search(
        r"for\s*\(\s*(?:int|int32_t|size_t)\s+(\w+)\s*=\s*0\s*;\s*\1\s*<\s*rows\s*;([^)]*)\)",
        mb,
    )
    if not loop_m:
        loop_m = re.search(r"while\s*\(\s*(\w+)\s*<\s*rows\s*\)", mb)
    if not loop_m:
        v.append(
            Violation(
                "R1",
                "saw4.hip",
                "MUSA store_kv_rows lacks `for/while (... base < rows ...)` 0-LMEM <=4-row chunk loop",
            )
        )
        return v
    iv = loop_m.group(1)
    for_step = loop_m.group(2).strip() if loop_m.lastindex and loop_m.lastindex >= 2 else ""

    # Extract loop body
    after_for = mb[loop_m.end() :]
    brace_rel = after_for.find("{")
    if brace_rel < 0:
        v.append(Violation("R1", "saw4.hip", "Chunk loop missing `{ ... }` body"))
        return v
    lo, hi = find_balanced_block(after_for, brace_rel)
    loop_body = after_for[lo:hi]

    # Verify loop variable actually advances in either header or body
    step_text = for_step + "\n" + loop_body
    if not re.search(rf"\b{re.escape(iv)}\s*\+=\s*(?:4|\w+)", step_text):
        v.append(Violation("R1", "saw4.hip", f"Chunk loop induction variable `{iv}` never advances"))

    # 2. Must NEVER fall through to encode_kv_rows_host on MUSA:
    #    either unconditional `return;` after loop OR `encode_kv_rows_host` is isolated behind `#else`.
    post_loop = after_for[hi:]
    has_return_after = bool(re.search(r"\breturn\s*;", post_loop))
    # Check if encode_kv_rows_host appears outside `#else` (i.e., after `#endif`)
    host_after_endif = bool(
        re.search(r"#\s*endif\b[\s\S]*\bencode_kv_rows_host\b", fn)
    )
    if host_after_endif and not has_return_after:
        v.append(
            Violation(
                "R1",
                "saw4.hip",
                "MUSA store_kv_rows missing unconditional `return;` after chunk loop -> falls through to encode_kv_rows_host (1024B LMEM!)",
            )
        )

    # 3. Must dispatch encode_kv_rows_musa1 (1-row tail/single) and encode_kv_rows_musa4 (2..4 rows)
    if "encode_kv_rows_musa1" not in mb:
        v.append(Violation("R1", "saw4.hip", "MUSA store_kv_rows missing encode_kv_rows_musa1 dispatch"))
    if "encode_kv_rows_musa4" not in loop_body:
        v.append(Violation("R1", "saw4.hip", "MUSA store_kv_rows chunk loop missing encode_kv_rows_musa4 dispatch"))

    # 4. Inspect every hipLaunchKernelGGL inside loop_body for pointer offsets, grid.y, and clamped slots
    launches = extract_balanced_call_args(loop_body, "hipLaunchKernelGGL")
    if not launches:
        v.append(Violation("R1", "saw4.hip", "Chunk loop has no hipLaunchKernelGGL launches"))
    else:
        checked_musa4 = False
        for args in launches:
            if len(args) < 7:
                continue
            kname = args[0]
            grid_arg = args[1]
            if kname not in ("encode_kv_rows_musa1", "encode_kv_rows_musa4"):
                continue
            k_arg = _resolve_local_init(loop_body, args[5])
            v_arg = _resolve_local_init(loop_body, args[6])
            at_arg = _resolve_local_init(loop_body, args[-1])

            # k & v must advance by iv * width
            kv_ok = bool(
                re.search(rf"\b{re.escape(iv)}\b", k_arg)
                and re.search(r"\bwidth\b", k_arg)
                and "*" in k_arg
                and re.search(rf"\b{re.escape(iv)}\b", v_arg)
                and re.search(r"\bwidth\b", v_arg)
                and "*" in v_arg
            )
            if not kv_ok:
                v.append(
                    Violation(
                        "R1",
                        "saw4.hip",
                        f"{kname} in chunk loop must advance k/v by `{iv} * width` (got k={k_arg!r}, v={v_arg!r})",
                    )
                )

            # at must advance by 2 * iv (each row has 2 int64 slots: pos, turn)
            at_ok = bool(
                re.search(
                    rf"\bat\b\s*\+\s*(?:(?:static_cast<[^>]+>\s*\(|size_t\s*\(|int64_t\s*\(|ptrdiff_t\s*\()?\s*)?"
                    rf"(?:2[uUlL]*\s*\*\s*(?:(?:static_cast<[^>]+>\s*\(|size_t\s*\(|int64_t\s*\()?\s*)?{re.escape(iv)}\b"
                    rf"|\b{re.escape(iv)}\b(?:\s*\))?\s*\*\s*2[uUlL]*"
                    rf"|\(?\s*\b{re.escape(iv)}\b\s*<<\s*1\s*\)?)",
                    at_arg,
                )
            )
            if not at_ok:
                v.append(
                    Violation(
                        "R1",
                        "saw4.hip",
                        f"{kname} in chunk loop must advance `at` by `2 * {iv}` (got {at_arg!r})",
                    )
                )

            if kname == "encode_kv_rows_musa4":
                checked_musa4 = True
                # grid.y MUST NOT be total `rows`; it must be the chunk row count
                dim_args = extract_balanced_call_args(grid_arg, "dim3")
                if not dim_args or len(dim_args[0]) < 2:
                    v.append(Violation("R1", "saw4.hip", f"encode_kv_rows_musa4 grid malformed: {grid_arg!r}"))
                else:
                    gy = dim_args[0][1].strip()
                    if gy == "rows" or re.match(r"^(?:static_cast<[^>]+>\s*\(\s*rows\s*\)|unsigned\s*\(\s*rows\s*\))$", gy):
                        v.append(
                            Violation(
                                "R1",
                                "saw4.hip",
                                "encode_kv_rows_musa4 grid.y uses total `rows` instead of chunk row count!",
                            )
                        )

                # Slot indices for rows 2..3 in musa4 MUST be clamped (chunk==2 has no base+2/base+3!)
                slot_args = " ".join(args[7:-2])
                if re.search(rf"\[\s*{re.escape(iv)}\s*\+\s*[23]\s*\]", slot_args):
                    v.append(
                        Violation(
                            "R1",
                            "saw4.hip",
                            f"encode_kv_rows_musa4 uses unclamped `[{iv} + 2..3]` -> OOB on 2- or 3-row tail chunks!",
                        )
                    )
                has_clamp = bool(
                    re.search(r">\s*[23]\s*\?", loop_body)
                    or re.search(r"std::min\s*\(", loop_body)
                    or re.search(rf"{re.escape(iv)}\s*\+\s*[23]\s*<\s*rows", loop_body)
                )
                if not has_clamp:
                    v.append(
                        Violation(
                            "R1",
                            "saw4.hip",
                            "encode_kv_rows_musa4 chunk loop missing tail slot index clamping for slots 2..3",
                        )
                    )
        if not checked_musa4:
            v.append(Violation("R1", "saw4.hip", "No encode_kv_rows_musa4 launch verified in chunk loop"))

    if "check_launch()" not in loop_body:
        v.append(Violation("R1", "saw4.hip", "Chunk loop missing check_launch()"))
    return v


def _audit_r2_prepare_batch_seq_one(seams_cuda_clean: str) -> List[Violation]:
    v: List[Violation] = []
    fn = extract_function_body(seams_cuda_clean, "q4_hot_tail_prepare_batch_seq_one")
    if not fn:
        return [Violation("R2", "seams_cuda.cpp", "q4_hot_tail_prepare_batch_seq_one not found")]

    # Extract all `if (...)` condition headers inside q4_hot_tail_prepare_batch_seq_one
    if_conds: List[str] = []
    for m in re.finditer(r"\bif\s*\(", fn):
        i = m.end() - 1
        depth = 0
        start = i + 1
        while i < len(fn):
            if fn[i] == "(":
                depth += 1
            elif fn[i] == ")":
                depth -= 1
                if depth == 0:
                    if_conds.append(fn[start:i])
                    break
            i += 1

    # Valid flush predicates accept BOTH HotAhead and Sync while rejecting ColdAhead:
    #   (a) `cur_st != kHotTailColdAhead` (optionally conjoined with `(cur_st == kHotTailHotAhead || cur_st == kHotTailSync)`)
    #   (b) `cur_st == kHotTailHotAhead || cur_st == kHotTailSync` (either order)
    predicate_ok = False
    for cond in if_conds:
        c = re.sub(r"\s+", " ", cond).strip()
        has_ne_cold = bool(re.search(r"\b(?:cur_st\s*!=\s*kHotTailColdAhead|kHotTailColdAhead\s*!=\s*cur_st)\b", c))
        has_or_both = bool(
            re.search(
                r"\bcur_st\s*==\s*kHotTailHotAhead\s*\|\|\s*cur_st\s*==\s*kHotTailSync\b"
                r"|\bcur_st\s*==\s*kHotTailSync\s*\|\|\s*cur_st\s*==\s*kHotTailHotAhead\b",
                c,
            )
        )
        # Reject bogus conjunction that still blocks Sync, e.g. `cur_st != Cold && cur_st == Hot`
        blocks_sync = bool(re.search(r"&&\s*cur_st\s*==\s*kHotTailHotAhead\b", c)) and not has_or_both
        if (has_ne_cold and not blocks_sync) or has_or_both:
            predicate_ok = True
            break
    if not predicate_ok:
        v.append(
            Violation(
                "R2",
                "seams_cuda.cpp",
                "q4_hot_tail_prepare_batch_seq_one still misses kHotTailSync (must check `cur_st != kHotTailColdAhead` or `HotAhead || Sync`)",
            )
        )
    # Must preserve 64-slot block check, non-GDN flush loop, and kHotTailColdAhead transition
    if not re.search(r"kHotTailBlock\s*-\s*1|%\s*64", fn):
        v.append(Violation("R2", "seams_cuda.cpp", "q4_hot_tail_prepare_batch_seq_one lost 64-slot boundary guard"))
    if "q4_flush_hot_tail_layer" not in fn:
        v.append(Violation("R2", "seams_cuda.cpp", "q4_hot_tail_prepare_batch_seq_one missing q4_flush_hot_tail_layer"))
    if not re.search(r"q4_hot_tail_set_state\s*\(\s*q4\s*,\s*seq\s*,\s*kHotTailColdAhead\s*\)", fn):
        v.append(
            Violation(
                "R2",
                "seams_cuda.cpp",
                "q4_hot_tail_prepare_batch_seq_one must transition state to kHotTailColdAhead",
            )
        )
    return v


def _audit_r3_mark_hot_ahead_export_and_weak(
    seams_cuda_clean: str, gm_seams_clean: str
) -> List[Violation]:
    v: List[Violation] = []
    cuda_musa = "\n".join(extract_musa_guard_blocks(seams_cuda_clean))
    export_sig = re.search(
        r'extern\s+"C"\s+__attribute__\s*\(\s*\(\s*visibility\s*\(\s*"default"\s*\)\s*\)\s*\)\s*'
        r"void\s+herd_q4_hot_tail_mark_hot_ahead\s*\(\s*void\s*\*\s*\w+\s*,\s*int\s+\w+\s*\)\s*noexcept",
        cuda_musa,
    )
    if not export_sig:
        v.append(
            Violation(
                "R3",
                "seams_cuda.cpp",
                'Missing MUSA-guarded extern "C" visibility("default") void herd_q4_hot_tail_mark_hot_ahead(void*, int) noexcept',
            )
        )
    else:
        body = extract_function_body(cuda_musa, "herd_q4_hot_tail_mark_hot_ahead") or ""
        # Check either direct body or helper called by it walks `next_.get()` and sets kHotTailHotAhead
        combined = body
        helper_m = re.search(r"\b(q4_hot_tail_mark_hot_ahead\w*)\s*\(", body)
        if helper_m:
            hb = extract_function_body(seams_cuda_clean, helper_m.group(1))
            if hb:
                combined += "\n" + hb
        if "next_.get()" not in combined and "->next_" not in combined:
            v.append(
                Violation(
                    "R3",
                    "seams_cuda.cpp",
                    "herd_q4_hot_tail_mark_hot_ahead must walk Engine::next_ chain to cover dual-GPU engines",
                )
            )
        if "q4_hot_tail_has" not in combined:
            v.append(
                Violation(
                    "R3",
                    "seams_cuda.cpp",
                    "herd_q4_hot_tail_mark_hot_ahead must guard with q4_hot_tail_has(...)",
                )
            )
        if not re.search(r"q4_hot_tail_set_state\s*\([^,]+,\s*[^,]+,\s*kHotTailHotAhead\s*\)", combined):
            v.append(
                Violation(
                    "R3",
                    "seams_cuda.cpp",
                    "herd_q4_hot_tail_mark_hot_ahead must set state to kHotTailHotAhead",
                )
            )
        if re.search(
            r"q4_hot_tail_set_state\s*\([^,]+,\s*[^,]+,\s*(?:kHotTailColdAhead|kHotTailSync)\s*\)",
            combined,
        ):
            v.append(
                Violation(
                    "R3",
                    "seams_cuda.cpp",
                    "herd_q4_hot_tail_mark_hot_ahead must NOT set ColdAhead/Sync",
                )
            )

    gm_musa = "\n".join(extract_musa_guard_blocks(gm_seams_clean))
    weak_decl = re.search(
        r'extern\s+"C"\s+void\s+herd_q4_hot_tail_mark_hot_ahead\s*'
        r"\(\s*void\s*\*\s*\w*\s*,\s*int\s+\w*\s*\)\s*noexcept\s+__attribute__\s*\(\s*\(\s*weak\s*\)\s*\)\s*;",
        gm_musa,
    )
    if not weak_decl:
        v.append(
            Violation(
                "R3",
                "grouped-moe/src/seams.cpp",
                'Missing MUSA-guarded weak extern "C" declaration of herd_q4_hot_tail_mark_hot_ahead',
            )
        )
    return v


def _check_single_vs_batch_sync_in_region(
    region: str, label: str, prepare_single_walks_next: bool
) -> List[Violation]:
    """Verify a bgen execution path before its first stage0 launch syncs hot-tail properly."""
    v: List[Violation] = []
    has_batch = "herd_q4_hot_tail_prepare_batch" in region
    has_single = "herd_q4_hot_tail_prepare_single" in region
    if not has_batch:
        v.append(
            Violation(
                "R4",
                "grouped-moe/src/seams.cpp",
                f"musa_sym_pp_bgen_step ({label}) missing herd_q4_hot_tail_prepare_batch before stage0 launch",
            )
        )
    if has_single and not prepare_single_walks_next:
        # Since q4_hot_tail_prepare_single_seq operates on a single card only, BOTH &e0 and e1 must be prepared!
        calls = extract_balanced_call_args(region, "herd_q4_hot_tail_prepare_single")
        e0_hit = any(a and re.search(r"\be0\b", a[0]) for a in calls)
        e1_hit = any(a and re.search(r"\be1\b", a[0]) for a in calls)
        if not (e0_hit and e1_hit):
            v.append(
                Violation(
                    "R4",
                    "grouped-moe/src/seams.cpp",
                    f"musa_sym_pp_bgen_step ({label}) calls prepare_single without covering BOTH e0 and e1 "
                    "(q4_hot_tail_prepare_single_seq does not walk next_!)",
                )
            )
    return v


def _audit_r4_bgen_and_mark_hot_ahead(
    seams_cuda_clean: str, gm_seams_clean: str
) -> List[Violation]:
    v: List[Violation] = []

    # Detect whether prepare_single_seq itself walks Engine::next_ (avoids false positives if upgraded)
    ps_body = extract_function_body(seams_cuda_clean, "q4_hot_tail_prepare_single_seq") or ""
    ps_walks_next = ("next_.get()" in ps_body) or ("->next_" in ps_body)

    # 1. musa_sym_pp_bgen_step: must cover BOTH single/EP2/burst<=0 path AND Plan A Tik-Tok path
    bgen = extract_function_body(gm_seams_clean, "musa_sym_pp_bgen_step")
    if not bgen:
        v.append(Violation("R4", "grouped-moe/src/seams.cpp", "musa_sym_pp_bgen_step not found"))
    else:
        # Locate the `if (active_b.size() < 2 || ...)` branch separating path 1 (single/EP2/burst<=0) from path 2 (Plan A Tik-Tok)
        split_m = re.search(r"if\s*\(\s*active_b\.size\s*\(\s*\)\s*<\s*2\b", bgen)
        if not split_m:
            v.append(Violation("R4", "grouped-moe/src/seams.cpp", "musa_sym_pp_bgen_step split branch not found"))
        else:
            pre_split = bgen[: split_m.start()]
            brace_idx = bgen.find("{", split_m.end())
            p1_lo, p1_hi = find_balanced_block(bgen, brace_idx)
            path1 = bgen[p1_lo:p1_hi]
            path2 = bgen[p1_hi:]

            # Cut each path right before its first `sym_pp_launch_stage0`
            p1_cut = path1.find("sym_pp_launch_stage0")
            p2_cut = path2.find("sym_pp_launch_stage0")
            p1_before = pre_split + "\n" + (path1[:p1_cut] if p1_cut >= 0 else path1)
            p2_before = pre_split + "\n" + (path2[:p2_cut] if p2_cut >= 0 else path2)

            v.extend(_check_single_vs_batch_sync_in_region(p1_before, "single/EP2/burst<=0", ps_walks_next))
            v.extend(_check_single_vs_batch_sync_in_region(p2_before, "Plan A Tik-Tok", ps_walks_next))

    # 2. sym_pp_launch_stage0 & stage1: MUST call mark_hot_ahead STRICTLY guarded by `n == 1`
    for fn_name, eng_var in (("sym_pp_launch_stage0", "e0"), ("sym_pp_launch_stage1", "e1")):
        body = extract_function_body(gm_seams_clean, fn_name)
        if not body:
            v.append(Violation("R4", "grouped-moe/src/seams.cpp", f"{fn_name} not found"))
            continue
        if "herd_q4_hot_tail_mark_hot_ahead" not in body:
            v.append(Violation("R4", "grouped-moe/src/seams.cpp", f"{fn_name} missing herd_q4_hot_tail_mark_hot_ahead"))
            continue
        # Must guard with `n == 1` (or `single_row`) AND check weak symbol non-null
        guarded = re.search(
            r"if\s*\(\s*(?:(?:n\s*==\s*1|1\s*==\s*n|single_row)\s*&&\s*herd_q4_hot_tail_mark_hot_ahead"
            r"|herd_q4_hot_tail_mark_hot_ahead\s*&&\s*(?:n\s*==\s*1|1\s*==\s*n|single_row))\s*\)\s*\{[^}]*"
            rf"herd_q4_hot_tail_mark_hot_ahead\s*\(\s*{eng_var}\s*,\s*seqs\s*\[\s*0\s*\]\s*\)",
            body,
            re.DOTALL,
        )
        # Also allow nested `if (n == 1) { if (herd_q4_hot_tail_mark_hot_ahead) ... }`
        nested_guarded = re.search(
            r"if\s*\(\s*(?:n\s*==\s*1|1\s*==\s*n|single_row)\s*\)\s*\{[^}]*"
            r"if\s*\(\s*herd_q4_hot_tail_mark_hot_ahead\s*\)[^{;]*\{?[^}]*"
            rf"herd_q4_hot_tail_mark_hot_ahead\s*\(\s*{eng_var}\s*,\s*seqs\s*\[\s*0\s*\]\s*\)",
            body,
            re.DOTALL,
        )
        if not (guarded or nested_guarded):
            v.append(
                Violation(
                    "R4",
                    "grouped-moe/src/seams.cpp",
                    f"{fn_name} must guard herd_q4_hot_tail_mark_hot_ahead({eng_var}, seqs[0]) strictly under `n == 1` (never mark n > 1 HotAhead!)",
                )
            )

    # 3. sym_pp_window_stage0 & stage1: MUST call mark_hot_ahead on bound seq before returning true
    for fn_name, eng_var in (("sym_pp_window_stage0", "e0"), ("sym_pp_window_stage1", "e1")):
        body = extract_function_body(gm_seams_clean, fn_name)
        if not body:
            v.append(Violation("R4", "grouped-moe/src/seams.cpp", f"{fn_name} not found"))
            continue
        ok = re.search(
            r"if\s*\(\s*herd_q4_hot_tail_mark_hot_ahead\s*\)\s*(?:\{[^}]*)?"
            rf"herd_q4_hot_tail_mark_hot_ahead\s*\(\s*{eng_var}\s*,\s*{eng_var}\s*->\s*(?:bound\s*\(\s*\)|bound_)\s*\)",
            body,
            re.DOTALL,
        )
        if not ok:
            v.append(
                Violation(
                    "R4",
                    "grouped-moe/src/seams.cpp",
                    f"{fn_name} missing weak-checked herd_q4_hot_tail_mark_hot_ahead({eng_var}, {eng_var}->bound())",
                )
            )
    return v


def _audit_r5_mulsig_expf_parity(imma_u4_clean: str) -> List[Violation]:
    v: List[Violation] = []
    fn = extract_function_body(imma_u4_clean, "imma_quant_compact_mulsig_4096_kernel")
    if not fn:
        return [Violation("R5", "imma_u4_experts.hip", "imma_quant_compact_mulsig_4096_kernel not found")]
    if re.search(r"(?<![A-Za-z0-9_])expf\s*\(", fn):
        v.append(
            Violation(
                "R5",
                "imma_u4_experts.hip",
                "imma_quant_compact_mulsig_4096_kernel still uses bare `expf(...)` (1-ULP drift vs inline_mulsig __expf!)",
            )
        )
    if not re.search(r"\b__expf\s*\(\s*-", fn):
        v.append(
            Violation(
                "R5",
                "imma_u4_experts.hip",
                "imma_quant_compact_mulsig_4096_kernel missing `__expf(-v)` fast sigmoid",
            )
        )
    return v


# Replay the real key builder, whether shared or inline. The two rows of
# a slot have the same sequence, and only the first can carry a snapshot.
@functools.lru_cache(maxsize=12)
def _replay_keys(helper: str, plan0: str, plan1: str) -> str:
    cpp = r'''
#include <array>
#include <cstdint>
#include <cstdio>
#include <vector>
using Key = std::vector<int>;
struct Engine {
    struct Row { int seq; int64_t pos; bool snap; };
    int lo_ = 3, hi_ = 6;
    int64_t pos_ = 99;
    int room(int n) const { return (int(pos_) + n + 63) / 64; }
    std::vector<std::array<int, 3>> calls;
    int head_key(int layer, int n) {
        calls.push_back({layer, int(pos_), n});
        return room(n);
    }
};
@HELPER@
int main() {
    for (int gpu : {0, 1}) {
        Key first;
        for (int change = 0; change < 5; ++change) {
            Engine engine;
            const bool whole_ok = true;
            const int m = 4, tot_rows = 6;
            const int wlens[] = {1, 2, 1, 2};
            // Width two starting at 62 ends in room 1, at 63 in room 2.
            const int pos = 62 + (change == 1);
            const int seq = 8 + (change == 2);
            std::array<Engine::Row, 6> rows{{{1, 7, false}, {2, 55, true},
                {2, 56, false}, {5, 23, false}, {seq, pos, change != 3}, {seq, pos + 1, false}}};
            auto compute = [&]() -> Key {
                Key wkey;
                if (gpu == 0) { auto* e0 = &engine; @PLAN0@ }
                else { auto* e1 = &engine; @PLAN1@ }
                return wkey;
            };
            Key key = compute();
            decltype(engine.calls) expected;
            int row = 0;
            for (int n : wlens) {
                for (int layer = engine.lo_; layer < engine.hi_; ++layer)
                    expected.push_back({layer, int(rows[row].pos), n});
                row += n;
            }
            if (change == 0) first = key;
            if (engine.pos_ != 99 || engine.calls != expected || (key == first) != (change == 0 || change == 4)) {
                std::fprintf(stderr, "stage%d case%d: wrong per-slot head, position or cache identity", gpu, change);
                return 1;
            }
        }
    }
}
'''.replace('@HELPER@', helper).replace('@PLAN0@', plan0).replace('@PLAN1@', plan1)
    with tempfile.TemporaryDirectory() as work:
        exe = pathlib.Path(work) / "packed-key"
        subprocess.run(["c++", "-std=c++17", "-x", "c++", "-", "-o", exe],
                       input=cpp, text=True, check=True, timeout=20)
        result = subprocess.run([exe], capture_output=True, text=True, timeout=5)
        return (result.stderr or f"key replay failed: {result.returncode}") if result.returncode else ""


def _audit_r6_packed_mtp_wkey(gm_seams_clean: str) -> List[Violation]:
    helper = ""
    decl = re.search(r"\bvoid\s+packed_graph_key\s*\([^;{}]*\)\s*\{", gm_seams_clean)
    if decl:
        _, end = find_balanced_block(gm_seams_clean, decl.end() - 1)
        helper = gm_seams_clean[decl.start():end]
    plans = []
    for gpu in (0, 1):
        name = f"sym_pp_packed_mtp_stage{gpu}"
        body = extract_function_body(gm_seams_clean, name) or ""
        guard = re.search(r"\bif\s*\(\s*whole_ok\s*\)\s*", body)
        if not guard:
            return [Violation("R6", "grouped-moe/src/seams.cpp", f"{name} missing graph plan")]
        if body[guard.end()] == "{":
            _, end = find_balanced_block(body, guard.end())
        else:
            end = body.index(";", guard.end()) + 1
        plans.append(body[guard.start():end])
    error = _replay_keys(helper, *plans)
    return [Violation("R6", "grouped-moe/src/seams.cpp", error)] if error else []


def _audit_r7_qsa_mixed4_default_off(gm_seams_clean: str) -> List[Violation]:
    v: List[Violation] = []
    fn = extract_function_body(gm_seams_clean, "herd_imma_qsa_mixed_prep_rN")
    if not fn:
        return [Violation("R7", "grouped-moe/src/seams.cpp", "herd_imma_qsa_mixed_prep_rN not found")]
    em = re.search(
        r'std::getenv\s*\(\s*"HERD_MUSA_QSA_FUSE_MIXED4_PREP"\s*\)\s*;([^}]*)',
        fn,
        re.DOTALL,
    )
    if not em:
        return [
            Violation(
                "R7",
                "grouped-moe/src/seams.cpp",
                'herd_imma_qsa_mixed_prep_rN missing std::getenv("HERD_MUSA_QSA_FUSE_MIXED4_PREP") gate',
            )
        ]
    gate = em.group(1)
    # Explicitly reject default-ON `!v || v[0] != '0'` or lazy `v != nullptr`
    if re.search(r"!\s*\w+\s*\|\|", gate):
        v.append(
            Violation(
                "R7",
                "grouped-moe/src/seams.cpp",
                "HERD_MUSA_QSA_FUSE_MIXED4_PREP is still default-ON (`!v || ...`) -> S80 -6.3..-9.3 tok/s regression!",
            )
        )
        return v
    opt_in = re.search(
        r"return\s+\w+(?:\s*!=\s*nullptr)?\s*&&\s*(?:\w+\s*\[\s*0\s*\]\s*==\s*'1'|std::strcmp\s*\(\s*\w+\s*,\s*\"1\"\s*\)\s*==\s*0)",
        gate,
    )
    if not opt_in:
        v.append(
            Violation(
                "R7",
                "grouped-moe/src/seams.cpp",
                f"HERD_MUSA_QSA_FUSE_MIXED4_PREP must be strict opt-in (`v && v[0] == '1'` or strcmp==\"1\"), got: {gate.strip()!r}",
            )
        )
    return v


def audit_repo_sources(sources: Dict[str, str]) -> List[Violation]:
    """Audit all 4 source files across R1..R7 and return structured violations."""
    saw4 = strip_cpp_comments(sources["saw4.hip"])
    seams_cuda = strip_cpp_comments(sources["seams_cuda.cpp"])
    gm_seams = strip_cpp_comments(sources["gm_seams.cpp"])
    imma_u4 = strip_cpp_comments(sources["imma_u4_experts.hip"])

    violations: List[Violation] = []
    violations.extend(_audit_r1_store_kv_rows(saw4))
    violations.extend(_audit_r2_prepare_batch_seq_one(seams_cuda))
    violations.extend(_audit_r3_mark_hot_ahead_export_and_weak(seams_cuda, gm_seams))
    violations.extend(_audit_r4_bgen_and_mark_hot_ahead(seams_cuda, gm_seams))
    violations.extend(_audit_r5_mulsig_expf_parity(imma_u4))
    violations.extend(_audit_r6_packed_mtp_wkey(gm_seams))
    violations.extend(_audit_r7_qsa_mixed4_default_off(gm_seams))
    return violations


# =============================================================================
# 3. Mathematical Oracles & Constrained Combinatorial Testing (Algorithm G)
# =============================================================================


def sim_store_kv_rows_musa(
    rows: int, width: int, variant: str = "chunk4_fast1"
) -> Tuple[bool, int, int, bool, int, int, bool, bool]:
    """Simulate MUSA store_kv_rows memory & kernel dispatch contract.

    Returns compact outcome signature:
      (used_host, n_musa1, n_musa4, written_rows_exact, oob_count, dup_count, kv_addr_ok, at_addr_ok)
    """
    if rows == 0:
        return (False, 0, 0, True, 0, 0, True, True)

    at = []
    for r in range(rows):
        at.extend([1000 + r * 7, 500 + r])  # (pos, turn) per row
    written: Dict[int, int] = {}
    used_host = False
    n_musa1 = 0
    n_musa4 = 0
    oob_count = 0
    dup_count = 0
    kv_addr_ok = True
    at_addr_ok = True

    def record_write(r_global: int, k_off: int, at_off: int, slot_idx: int) -> None:
        nonlocal oob_count, dup_count, kv_addr_ok, at_addr_ok
        if slot_idx < 0 or slot_idx >= rows or r_global >= rows:
            oob_count += 1
            return
        if k_off != r_global * width:
            kv_addr_ok = False
        if at_off >= len(at) or at[at_off] != at[2 * r_global]:
            at_addr_ok = False
        written[slot_idx] = written.get(slot_idx, 0) + 1
        if written[slot_idx] > 1:
            dup_count += 1

    if variant == "old_le4_fallthrough":
        if rows == 1:
            n_musa1 += 1
            record_write(0, 0, 0, 0)
            return (False, n_musa1, 0, True, oob_count, dup_count, kv_addr_ok, at_addr_ok)
        if rows <= 4:
            n_musa4 += 1
            for j in range(rows):
                record_write(j, j * width, 2 * j, j)
            return (False, 0, n_musa4, True, oob_count, dup_count, kv_addr_ok, at_addr_ok)
        used_host = True
        for j in range(rows):
            record_write(j, j * width, 2 * j, j)
        return (used_host, 0, 0, True, oob_count, dup_count, kv_addr_ok, at_addr_ok)

    # Chunk-4 loop variants (including adversarial broken variants)
    if variant == "chunk4_fast1" and rows == 1:
        n_musa1 += 1
        record_write(0, 0, 0, 0)
        return (False, n_musa1, 0, True, oob_count, dup_count, kv_addr_ok, at_addr_ok)

    for base in range(0, rows, 4):
        rem = min(4, rows - base)
        at_base = base if variant == "bug_at_missing_x2" else 2 * base
        if rem == 1:
            n_musa1 += 1
            record_write(base, base * width, at_base, base)
        else:
            n_musa4 += 1
            grid_y = rows if variant == "bug_grid_y_rows" else rem
            slots = [
                base,
                (base + 1) if variant == "bug_unclamped_slots" else base + (1 if rem > 1 else 0),
                (base + 2) if variant == "bug_unclamped_slots" else base + (2 if rem > 2 else 0),
                (base + 3) if variant == "bug_unclamped_slots" else base + (3 if rem > 3 else 0),
            ]
            # Validate all 4 slot pointers passed to musa4 are valid in-bounds (prevent null/OOB deref)
            for s in slots:
                if s >= rows:
                    oob_count += 1
            for j in range(grid_y):
                s = slots[j] if j < 4 else base + j
                record_write(base + j, (base + j) * width, at_base + 2 * j, s)

    if variant == "bug_missing_return":
        used_host = True
        for j in range(rows):
            record_write(j, j * width, 2 * j, j)

    exact = set(written.keys()) == set(range(rows)) and all(c == 1 for c in written.values())
    return (used_host, n_musa1, n_musa4, exact, oob_count, dup_count, kv_addr_ok, at_addr_ok)


class DualGpuHotTailModel:
    """Executable dual-S80 QSA hot-tail / cold-cache coherence state machine (R2 x R3 x R4)."""

    SYNC = "Sync"
    HOT = "HotAhead"
    COLD = "ColdAhead"

    def __init__(
        self,
        *,
        r2_relaxed_flush: bool = True,
        r3_mark_walks_next: bool = True,
        r4_mark_on_single_replay: bool = True,
        r4_bug_mark_on_multi: bool = False,
        r4_bug_single_misses_e1: bool = False,
        r4_bug_tiktok_uses_batch_for_1row: bool = False,
    ) -> None:
        self.r2_relaxed_flush = r2_relaxed_flush
        self.r3_mark_walks_next = r3_mark_walks_next
        self.r4_mark_on_single_replay = r4_mark_on_single_replay
        self.r4_bug_mark_on_multi = r4_bug_mark_on_multi
        self.r4_bug_single_misses_e1 = r4_bug_single_misses_e1
        self.r4_bug_tiktok_uses_batch_for_1row = r4_bug_tiktok_uses_batch_for_1row

        # Per GPU (0, 1) -> seq -> {hot: dict[pos->val], cold: dict[pos->val], state, pos}
        self.gpu: List[Dict[int, Dict[str, object]]] = [{}, {}]
        self.truth: Dict[int, Dict[int, int]] = {}  # seq -> pos -> ground-truth KV value
        self.flushes = 0
        self.restores = 0

    def init_seq(self, seq: int, start_pos: int) -> None:
        self.truth[seq] = {p: (seq * 10000 + p) for p in range(start_pos)}
        for dev in (0, 1):
            cold = dict(self.truth[seq])
            block_start = start_pos & ~(K_HOT_TAIL_BLOCK - 1)
            hot = {p: self.truth[seq][p] for p in range(block_start, start_pos)}
            self.gpu[dev][seq] = {"hot": hot, "cold": cold, "state": self.SYNC, "pos": start_pos}

    def _flush_one(self, dev: int, seq: int) -> None:
        st = self.gpu[dev][seq]
        pos = int(st["pos"])
        cond = (st["state"] != self.COLD) if self.r2_relaxed_flush else (st["state"] == self.HOT)
        if cond and pos > 0 and (pos & (K_HOT_TAIL_BLOCK - 1)) != 0:
            block_start = pos & ~(K_HOT_TAIL_BLOCK - 1)
            hot: Dict[int, int] = st["hot"]  # type: ignore[assignment]
            cold: Dict[int, int] = st["cold"]  # type: ignore[assignment]
            for p in range(block_start, pos):
                if p in hot:
                    cold[p] = hot[p]
            self.flushes += 1
        st["state"] = self.COLD

    def prepare_batch(self, seqs: Sequence[int]) -> None:
        # Walks e0 -> e1 chain
        for dev in (0, 1):
            for s in seqs:
                self._flush_one(dev, s)

    def prepare_single(self, dev: int, seq: int) -> None:
        st = self.gpu[dev][seq]
        pos = int(st["pos"])
        if st["state"] == self.COLD and pos > 0 and (pos & (K_HOT_TAIL_BLOCK - 1)) != 0:
            block_start = pos & ~(K_HOT_TAIL_BLOCK - 1)
            hot: Dict[int, int] = st["hot"]  # type: ignore[assignment]
            cold: Dict[int, int] = st["cold"]  # type: ignore[assignment]
            for p in range(block_start, pos):
                if p in cold:
                    hot[p] = cold[p]
            self.restores += 1
        st["state"] = self.HOT

    def mark_hot_ahead(self, dev: int, seq: int) -> None:
        devs = (0, 1) if (dev == 0 and self.r3_mark_walks_next) else (dev,)
        for d in devs:
            self.gpu[d][seq]["state"] = self.HOT

    def _exec_q4attn_step(self, dev: int, seq: int, n_tokens: int, graph_replay: bool) -> bool:
        """Single/window hot-tail execution on GPU `dev`. Reads hot tail + writes new hot tail."""
        st = self.gpu[dev][seq]
        pos = int(st["pos"])
        hot: Dict[int, int] = st["hot"]  # type: ignore[assignment]
        cold: Dict[int, int] = st["cold"]  # type: ignore[assignment]
        # Verify existing tail positions in hot buffer match ground truth before reading attention
        block_start = pos & ~(K_HOT_TAIL_BLOCK - 1)
        coherent = all(hot.get(p) == self.truth[seq][p] for p in range(block_start, pos))
        for j in range(n_tokens):
            p = pos + j
            val = seq * 10000 + p + 777
            self.truth[seq][p] = val
            if (p + 1) % K_HOT_TAIL_BLOCK == 0:
                # 64-slot boundary flushes completed block to cold inside kernel
                hot[p] = val
                b0 = p & ~(K_HOT_TAIL_BLOCK - 1)
                for q in range(b0, p + 1):
                    cold[q] = hot[q]
            else:
                hot[p] = val
        st["pos"] = pos + n_tokens
        if not graph_replay:
            # Cold capture runs host q4attn which marks HotAhead (if not at block boundary)
            if (pos + n_tokens) % K_HOT_TAIL_BLOCK != 0:
                st["state"] = self.HOT
        return coherent

    def _exec_q4rows_step(self, dev: int, seq: int, n_tokens: int) -> bool:
        """Multi-row cold-cache execution on GPU `dev`. Reads cold cache + writes cold cache."""
        st = self.gpu[dev][seq]
        pos = int(st["pos"])
        cold: Dict[int, int] = st["cold"]  # type: ignore[assignment]
        coherent = all(cold.get(p) == self.truth[seq][p] for p in range(pos))
        for j in range(n_tokens):
            p = pos + j
            val = seq * 10000 + p + 999
            self.truth[seq][p] = val
            cold[p] = val
        st["pos"] = pos + n_tokens
        return coherent

    def run_single_or_window(self, seq: int, n_tokens: int, graph_replay: bool) -> Tuple[bool, bool]:
        """Simulates sym_pp_launch_stage{0,1}(n=1) or sym_pp_window_stage{0,1}(t)."""
        self.prepare_single(0, seq)
        if not self.r4_bug_single_misses_e1:
            self.prepare_single(1, seq)
        # If graph_replay was captured while state was Sync, simulate state staying Sync on replay when mark_hot_ahead disabled
        if graph_replay and not self.r4_mark_on_single_replay:
            self.gpu[0][seq]["state"] = self.SYNC
            self.gpu[1][seq]["state"] = self.SYNC
        c0 = self._exec_q4attn_step(0, seq, n_tokens, graph_replay)
        c1 = self._exec_q4attn_step(1, seq, n_tokens, graph_replay)
        if self.r4_mark_on_single_replay:
            self.mark_hot_ahead(0, seq)
            if not self.r3_mark_walks_next:
                # Simulate caller only calling mark_hot_ahead(e0, seq) if relying on next_ chain
                pass
            else:
                self.mark_hot_ahead(1, seq)
        return (c0, c1)

    def run_bgen_step(self, seqs: Sequence[int], ep2: bool = False, burst: int = 4) -> Tuple[bool, bool]:
        """Simulates musa_sym_pp_bgen_step (single/EP2/burst<=0 AND Plan A Tik-Tok)."""
        c0_all, c1_all = True, True
        if len(seqs) < 2 or ep2 or burst <= 0:
            groups = [list(seqs)]
        else:
            mid = len(seqs) // 2
            groups = [list(seqs[:mid]), list(seqs[mid:])]

        # Pre-sync all groups before launching beats
        for grp in groups:
            if len(grp) == 1:
                if self.r4_bug_tiktok_uses_batch_for_1row:
                    self.prepare_batch(grp)
                else:
                    self.prepare_single(0, grp[0])
                    if not self.r4_bug_single_misses_e1:
                        self.prepare_single(1, grp[0])
            else:
                self.prepare_batch(grp)

        # Execute each group via sym_pp_launch_stage0 + stage1
        for grp in groups:
            if len(grp) == 1:
                s = grp[0]
                c0_all &= self._exec_q4attn_step(0, s, 1, graph_replay=True)
                c1_all &= self._exec_q4attn_step(1, s, 1, graph_replay=True)
                if self.r4_mark_on_single_replay:
                    self.mark_hot_ahead(0, s)
                    self.mark_hot_ahead(1, s)
            else:
                for s in grp:
                    c0_all &= self._exec_q4rows_step(0, s, 1)
                    c1_all &= self._exec_q4rows_step(1, s, 1)
                if self.r4_bug_mark_on_multi:
                    self.mark_hot_ahead(0, grp[0])
                    self.mark_hot_ahead(1, grp[0])
        return (c0_all, c1_all)

    def run_packed_mtp(self, seqs: Sequence[int], wlens: Sequence[int]) -> Tuple[bool, bool]:
        """Simulates Packed Batch-MTP (always q4rows cold path after prepare_batch)."""
        self.prepare_batch(seqs)
        c0_all, c1_all = True, True
        for s, wl in zip(seqs, wlens):
            c0_all &= self._exec_q4rows_step(0, s, wl)
            c1_all &= self._exec_q4rows_step(1, s, wl)
        return (c0_all, c1_all)


def sim_packed_mtp_wkey(
    seqs: Sequence[int],
    wlens: Sequence[int],
    row_positions: Sequence[int],
    row_snaps: Sequence[int],
    dense_limit: int = 64,
    *,
    use_slot_wlen: bool = True,
    restore_pos: bool = True,
    initial_engine_pos: int = 999,
) -> Tuple[Tuple[int, ...], int]:
    """Oracle for sym_pp_packed_mtp_stage{0,1} wkey construction (R6)."""

    def head_key(pos: int, n_rows: int) -> int:
        # QSA dense vs sparse boundary depends on (pos + n_rows) > dense_limit
        return 2 if (pos + n_rows) > dense_limit else 1

    engine_pos = initial_engine_pos
    keep_pos = engine_pos
    tot_rows = sum(wlens)
    wkey: List[int] = [0x53594D60, tot_rows, len(seqs)]
    for s, wl in zip(seqs, wlens):
        wkey.extend([s, wl])

    if use_slot_wlen:
        row_off = 0
        for k, wl in enumerate(wlens):
            for j in range(wl):
                wkey.append(seqs[k])
                wkey.append(1 if row_snaps[row_off + j] else 0)
            engine_pos = row_positions[row_off]
            wkey.append(head_key(engine_pos, wl))
            row_off += wl
    else:
        row_off = 0
        for k, wl in enumerate(wlens):
            for j in range(wl):
                wkey.append(seqs[k])
                wkey.append(1 if row_snaps[row_off + j] else 0)
                engine_pos = row_positions[row_off + j]
                wkey.append(head_key(engine_pos, 1))
            row_off += wl

    if restore_pos:
        engine_pos = keep_pos
    return (tuple(wkey), engine_pos)


def sim_qsa_env_gate(val: Optional[str], mode: str = "opt_in") -> bool:
    """Oracle for HERD_MUSA_QSA_FUSE_MIXED4_PREP truth table (R7)."""
    if mode == "opt_in":
        return bool(val) and val[0] == "1"
    if mode == "old_default_on":
        return (val is None) or (val == "") or (val[0] != "0")
    if mode == "bug_nonnull":
        return val is not None
    raise ValueError(mode)


# =============================================================================
# 4. Closed-Loop Meta-QA: Two Distinct Valid Goldens + 22 Adversarial Mutants
# =============================================================================


GOLDEN_STYLE_A: Dict[str, str] = {
    "saw4.hip": r"""
void store_kv_rows(const float* k, const float* v, const RowCaches& kc, const RowCaches& vc,
                   int width, int rows, const long long* at, void* stream) {
    if (!rows) return;
#if defined(__MUSA_BUILD__)
    if (rows == 1) {
        hipLaunchKernelGGL(encode_kv_rows_musa1, dim3(width / kSawGroupDim, 1, 2), dim3(kSawGroupDim),
                           0, reinterpret_cast<hipStream_t>(stream), k, v,
                           static_cast<uint8_t*>(kc.codes[0]), kc.scales[0],
                           static_cast<uint8_t*>(vc.codes[0]), vc.scales[0],
                           width, at);
        check_launch();
        return;
    }
    for (int base = 0; base < rows; base += 4) {
        const int rem = rows - base;
        const int chunk = rem > 4 ? 4 : rem;
        const float* k_ptr = k + static_cast<size_t>(base) * static_cast<size_t>(width);
        const float* v_ptr = v + static_cast<size_t>(base) * static_cast<size_t>(width);
        const long long* at_ptr = at + 2 * base;
        if (chunk == 1) {
            hipLaunchKernelGGL(encode_kv_rows_musa1, dim3(width / kSawGroupDim, 1, 2), dim3(kSawGroupDim),
                               0, reinterpret_cast<hipStream_t>(stream),
                               k + static_cast<size_t>(base) * width,
                               v + static_cast<size_t>(base) * width,
                               static_cast<uint8_t*>(kc.codes[base]), kc.scales[base],
                               static_cast<uint8_t*>(vc.codes[base]), vc.scales[base],
                               width, at + 2 * base);
            check_launch();
        } else {
            const int r1 = base + (chunk > 1 ? 1 : 0);
            const int r2 = base + (chunk > 2 ? 2 : 0);
            const int r3 = base + (chunk > 3 ? 3 : 0);
            hipLaunchKernelGGL(encode_kv_rows_musa4, dim3(width / kSawGroupDim, chunk, 2), dim3(kSawGroupDim),
                               0, reinterpret_cast<hipStream_t>(stream),
                               k + static_cast<size_t>(base) * width,
                               v + static_cast<size_t>(base) * width,
                               static_cast<uint8_t*>(kc.codes[base]), kc.scales[base],
                               static_cast<uint8_t*>(vc.codes[base]), vc.scales[base],
                               static_cast<uint8_t*>(kc.codes[r1]), kc.scales[r1],
                               static_cast<uint8_t*>(vc.codes[r1]), vc.scales[r1],
                               static_cast<uint8_t*>(kc.codes[r2]), kc.scales[r2],
                               static_cast<uint8_t*>(vc.codes[r2]), vc.scales[r2],
                               static_cast<uint8_t*>(kc.codes[r3]), kc.scales[r3],
                               static_cast<uint8_t*>(vc.codes[r3]), vc.scales[r3],
                               width, at + 2 * base);
            check_launch();
        }
    }
    return;
#endif
    hipLaunchKernelGGL(encode_kv_rows_host, dim3(width / kSawGroupDim, rows, 2), dim3(kSawGroupDim),
                       0, reinterpret_cast<hipStream_t>(stream), k, v, kc, vc, width, at);
    check_launch();
}
""",
    "seams_cuda.cpp": r"""
void q4_hot_tail_prepare_batch_seq_one(Qwen4* q4, int seq, int64_t pos) {
    if (!q4 || !q4_hot_tail_has(q4)) return;
    const uint8_t cur_st = q4_hot_tail_get_state(q4, seq);
    if (cur_st != kHotTailColdAhead) {
        const int64_t cur_pos = q4_hot_tail_resolve_pos(q4, seq, pos);
        if (cur_pos > 0 && (cur_pos & (herd::saw4::kHotTailBlock - 1)) != 0) {
            for (int il = 0; il < int(q4->blocks_.size()); ++il) {
                const auto& b = q4->blocks_[size_t(il)];
                if (!q4->runs(il) || b.gdn) continue;
                q4_flush_hot_tail_layer(q4, b, il, seq, cur_pos);
            }
        }
    }
    q4_hot_tail_set_state(q4, seq, kHotTailColdAhead);
}
void q4_hot_tail_prepare_single_seq(Engine* e, int seq, int64_t pos) {
    auto* q4 = dynamic_cast<Qwen4*>(e);
    if (!q4 || !q4_hot_tail_has(q4)) return;
    q4_hot_tail_set_state(q4, seq, kHotTailHotAhead);
}
#if defined(__MUSA_BUILD__)
extern "C" __attribute__((visibility("default"))) void herd_q4_hot_tail_mark_hot_ahead(
    void* engine_ptr, int seq) noexcept {
    if (!engine_ptr) return;
    try {
        for (Engine* cur = static_cast<strata::poly::Engine*>(engine_ptr); cur != nullptr; cur = cur->next_.get()) {
            if (auto* q4 = dynamic_cast<Qwen4*>(cur); q4 && q4_hot_tail_has(q4)) {
                q4_hot_tail_set_state(q4, seq, kHotTailHotAhead);
            }
        }
    } catch (...) {}
}
#endif
""",
    "gm_seams.cpp": r"""
#if defined(__MUSA_BUILD__)
extern "C" void herd_q4_hot_tail_prepare_single(void* engine_ptr, int seq, int64_t pos) noexcept __attribute__((weak));
extern "C" void herd_q4_hot_tail_prepare_batch(void* engine_ptr, const int* seqs, int n) noexcept __attribute__((weak));
extern "C" void herd_q4_hot_tail_mark_hot_ahead(void* engine_ptr, int seq) noexcept __attribute__((weak));
#endif
bool sym_pp_launch_stage0(Engine* e0, const int* seqs, const int32_t* tokens, int n) {
    if (n == 1 && herd_q4_hot_tail_mark_hot_ahead) {
        herd_q4_hot_tail_mark_hot_ahead(e0, seqs[0]);
    }
    return true;
}
bool sym_pp_launch_stage1(Engine* e1, const int* seqs, const int32_t* tokens, int n) {
    if (n == 1 && herd_q4_hot_tail_mark_hot_ahead) {
        herd_q4_hot_tail_mark_hot_ahead(e1, seqs[0]);
    }
    return true;
}
bool sym_pp_window_stage0(Engine* e0, const int32_t* tokens, int t) {
    if (herd_q4_hot_tail_mark_hot_ahead) {
        herd_q4_hot_tail_mark_hot_ahead(e0, e0->bound());
    }
    return true;
}
bool sym_pp_window_stage1(Engine* e1, const int32_t* tokens, int t) {
    if (herd_q4_hot_tail_mark_hot_ahead) {
        herd_q4_hot_tail_mark_hot_ahead(e1, e1->bound());
    }
    return true;
}
bool sym_pp_packed_mtp_stage0(Engine* e0, const int* seqs, const int* wlens, int m) {
    std::vector<int> wkey;
    if (whole_ok) {
        const int64_t keep_pos = e0->pos_;
        int row_off = 0;
        for (int k = 0; k < m; ++k) {
            const int wl = wlens[k];
            for (int j = 0; j < wl; ++j) {
                wkey.push_back(rows[size_t(row_off + j)].seq);
                wkey.push_back(rows[size_t(row_off + j)].snap ? 1 : 0);
            }
            e0->pos_ = rows[size_t(row_off)].pos;
            for (int il = e0->lo_; il < e0->hi_; ++il) wkey.push_back(e0->head_key(il, wl));
            row_off += wl;
        }
        e0->pos_ = keep_pos;
    }
    return true;
}
bool sym_pp_packed_mtp_stage1(Engine* e1, const int* seqs, const int* wlens, int m) {
    std::vector<int> wkey;
    if (whole_ok) {
        const int64_t keep_pos = e1->pos_;
        int row_off = 0;
        for (int k = 0; k < m; ++k) {
            const int wl = wlens[k];
            for (int j = 0; j < wl; ++j) {
                wkey.push_back(rows[size_t(row_off + j)].seq);
                wkey.push_back(rows[size_t(row_off + j)].snap ? 1 : 0);
            }
            e1->pos_ = rows[size_t(row_off)].pos;
            for (int il = e1->lo_; il < e1->hi_; ++il) wkey.push_back(e1->head_key(il, wl));
            row_off += wl;
        }
        e1->pos_ = keep_pos;
    }
    return true;
}
bool musa_sym_pp_bgen_step(Engine& e0, void* session, const void* slots_vec, int slot_count) noexcept {
    Engine* e1 = e0.next_.get();
    if (active_b.size() < 2 || sym_ep2_is_ready() || burst <= 0) {
        if (n == 1) {
            if (herd_q4_hot_tail_prepare_single) {
                herd_q4_hot_tail_prepare_single(&e0, seqs[0], -1);
                herd_q4_hot_tail_prepare_single(e1, seqs[0], -1);
            }
        } else if (herd_q4_hot_tail_prepare_batch) {
            herd_q4_hot_tail_prepare_batch(&e0, seqs.data(), n);
        }
        sym_pp_launch_stage0(&e0, seqs.data(), feed.data(), n);
        return true;
    }
    for (int g = 0; g < 2; ++g) {
        if (seqs0.size() == 1) {
            if (herd_q4_hot_tail_prepare_single) {
                herd_q4_hot_tail_prepare_single(&e0, seqs0[0], -1);
                herd_q4_hot_tail_prepare_single(e1, seqs0[0], -1);
            }
        } else if (!seqs0.empty() && herd_q4_hot_tail_prepare_batch) {
            herd_q4_hot_tail_prepare_batch(&e0, seqs0.data(), int(seqs0.size()));
        }
    }
    sym_pp_launch_stage0(&e0, seqs0.data(), feed0.data(), int(seqs0.size()));
    return true;
}
extern "C" bool herd_imma_qsa_mixed_prep_rN(void* stream) noexcept {
    static const bool enabled = [] {
        const char* v = std::getenv("HERD_MUSA_QSA_FUSE_MIXED4_PREP");
        return v && v[0] == '1';
    }();
    return enabled;
}
""",
    "imma_u4_experts.hip": r"""
__global__ void imma_quant_compact_mulsig_4096_kernel(const float* att, const float* qg) {
    // Parity comment mentioning expf(-v) must be stripped and NEVER false-positive!
    auto sig = [](float v) -> float { return 1.0f / (1.0f + __expf(-v)); };
    (void)sig(att[0]);
}
""",
}


GOLDEN_STYLE_B: Dict[str, str] = {
    "saw4.hip": r"""
void store_kv_rows(const float* k, const float* v, const RowCaches& kc, const RowCaches& vc,
                   int width, int rows, const long long* at, void* stream) {
    if (!rows) return;
#if defined(__MUSA_BUILD__)
    for (int off = 0; off < rows; ) {
        const int n_chunk = std::min(4, rows - off);
        const float* k_ptr = k + size_t(off) * size_t(width);
        const float* v_ptr = v + size_t(off) * size_t(width);
        const long long* at_ptr = at + size_t(off) * 2u;
        if (n_chunk == 1) {
            hipLaunchKernelGGL(encode_kv_rows_musa1, dim3(width / kSawGroupDim, 1, 2), dim3(kSawGroupDim),
                               0, reinterpret_cast<hipStream_t>(stream), k_ptr, v_ptr,
                               static_cast<uint8_t*>(kc.codes[off]), kc.scales[off],
                               static_cast<uint8_t*>(vc.codes[off]), vc.scales[off],
                               width, at_ptr);
        } else {
            const int i1 = off + 1;
            const int i2 = std::min(off + 2, rows - 1);
            const int i3 = std::min(off + 3, rows - 1);
            hipLaunchKernelGGL(encode_kv_rows_musa4, dim3(width / kSawGroupDim, n_chunk, 2), dim3(kSawGroupDim),
                               0, reinterpret_cast<hipStream_t>(stream), k_ptr, v_ptr,
                               static_cast<uint8_t*>(kc.codes[off]), kc.scales[off],
                               static_cast<uint8_t*>(vc.codes[off]), vc.scales[off],
                               static_cast<uint8_t*>(kc.codes[i1]), kc.scales[i1],
                               static_cast<uint8_t*>(vc.codes[i1]), vc.scales[i1],
                               static_cast<uint8_t*>(kc.codes[i2]), kc.scales[i2],
                               static_cast<uint8_t*>(vc.codes[i2]), vc.scales[i2],
                               static_cast<uint8_t*>(kc.codes[i3]), kc.scales[i3],
                               static_cast<uint8_t*>(vc.codes[i3]), vc.scales[i3],
                               width, at_ptr);
        }
        check_launch();
        off += n_chunk;
    }
    return;
#else
    hipLaunchKernelGGL(encode_kv_rows_host, dim3(width / kSawGroupDim, rows, 2), dim3(kSawGroupDim),
                       0, reinterpret_cast<hipStream_t>(stream), k, v, kc, vc, width, at);
    check_launch();
#endif
}
""",
    "seams_cuda.cpp": r"""
void q4_hot_tail_prepare_batch_seq_one(Qwen4* q4, int seq, int64_t pos) {
    if (!q4 || !q4_hot_tail_has(q4)) return;
    const uint8_t cur_st = q4_hot_tail_get_state(q4, seq);
    if (cur_st != kHotTailColdAhead &&
        (cur_st == kHotTailHotAhead || cur_st == kHotTailSync)) {
        const int64_t cur_pos = q4_hot_tail_resolve_pos(q4, seq, pos);
        if (cur_pos > 0 && (cur_pos % 64) != 0) {
            for (int il = 0; il < int(q4->blocks_.size()); ++il) {
                const auto& b = q4->blocks_[size_t(il)];
                if (!q4->runs(il) || b.gdn) continue;
                q4_flush_hot_tail_layer(q4, b, il, seq, cur_pos);
            }
        }
    }
    q4_hot_tail_set_state(q4, seq, kHotTailColdAhead);
}
void q4_hot_tail_prepare_single_seq(Engine* e, int seq, int64_t pos) {
    for (Engine* cur = e; cur != nullptr; cur = cur->next_.get()) {
        if (auto* q4 = dynamic_cast<Qwen4*>(cur); q4 && q4_hot_tail_has(q4)) {
            q4_hot_tail_set_state(q4, seq, kHotTailHotAhead);
        }
    }
}
void q4_hot_tail_mark_hot_ahead_chain(Engine* e, int seq) {
    for (Engine* cur = e; cur != nullptr; cur = cur->next_.get()) {
        if (auto* q4 = dynamic_cast<Qwen4*>(cur); q4 && q4_hot_tail_has(q4)) {
            if (cur != e && q4_hot_tail_get_state(q4, seq) == kHotTailColdAhead) continue;
            q4_hot_tail_set_state(q4, seq, kHotTailHotAhead);
        }
    }
}
#ifdef __MUSA_BUILD__
extern "C" __attribute__((visibility("default"))) void herd_q4_hot_tail_mark_hot_ahead(
    void* ep, int seq) noexcept {
    if (!ep) return;
    try {
        q4_hot_tail_mark_hot_ahead_chain(static_cast<strata::poly::Engine*>(ep), seq);
    } catch (...) {}
}
#endif
""",
    "gm_seams.cpp": r"""
#ifdef __MUSA_BUILD__
extern "C" void herd_q4_hot_tail_mark_hot_ahead(void* ep, int seq) noexcept __attribute__((weak));
#endif
bool sym_pp_launch_stage0(Engine* e0, const int* seqs, const int32_t* tokens, int n) {
    const bool single_row = (n == 1);
    if (single_row) {
        if (herd_q4_hot_tail_mark_hot_ahead) herd_q4_hot_tail_mark_hot_ahead(e0, seqs[0]);
    }
    return true;
}
bool sym_pp_launch_stage1(Engine* e1, const int* seqs, const int32_t* tokens, int n) {
    if (herd_q4_hot_tail_mark_hot_ahead && 1 == n) {
        herd_q4_hot_tail_mark_hot_ahead(e1, seqs[0]);
    }
    return true;
}
bool sym_pp_window_stage0(Engine* e0, const int32_t* tokens, int t) {
    if (herd_q4_hot_tail_mark_hot_ahead) herd_q4_hot_tail_mark_hot_ahead(e0, e0->bound_);
    return true;
}
bool sym_pp_window_stage1(Engine* e1, const int32_t* tokens, int t) {
    if (herd_q4_hot_tail_mark_hot_ahead) herd_q4_hot_tail_mark_hot_ahead(e1, e1->bound_);
    return true;
}
bool sym_pp_packed_mtp_stage0(Engine* e0, const int* seqs, const int* wlens, int m) {
    std::vector<int> wkey;
    if (whole_ok) {
        const auto saved_pos = e0->pos_;
        int idx = 0;
        for (int k = 0; k < m; ++k) {
            e0->pos_ = rows[idx].pos;
            for (int il = e0->lo_; il < e0->hi_; ++il) wkey.push_back(e0->head_key(il, wlens[k]));
            for (int j = 0; j < wlens[k]; ++j, ++idx) {
                wkey.push_back(rows[idx].seq);
                wkey.push_back(rows[idx].snap ? 1 : 0);
            }
        }
        e0->pos_ = saved_pos;
    }
    return true;
}
bool sym_pp_packed_mtp_stage1(Engine* e1, const int* seqs, const int* wlens, int m) {
    std::vector<int> wkey;
    if (whole_ok) {
        const long long saved_pos = e1->pos_;
        int idx = 0;
        for (int k = 0; k < m; ++k) {
            e1->pos_ = rows[idx].pos;
            for (int il = e1->lo_; il < e1->hi_; ++il) wkey.push_back(e1->head_key(il, wlens[k]));
            for (int j = 0; j < wlens[k]; ++j, ++idx) {
                wkey.push_back(rows[idx].seq);
                wkey.push_back(rows[idx].snap ? 1 : 0);
            }
        }
        e1->pos_ = saved_pos;
    }
    return true;
}
bool musa_sym_pp_bgen_step(Engine& e0, void* session, const void* slots_vec, int slot_count) noexcept {
    if (herd_q4_hot_tail_prepare_batch) {
        herd_q4_hot_tail_prepare_batch(&e0, all_seqs.data(), int(all_seqs.size()));
    }
    if (active_b.size() < 2 || sym_ep2_is_ready() || burst <= 0) {
        if (n == 1 && herd_q4_hot_tail_prepare_single) {
            herd_q4_hot_tail_prepare_single(&e0, seqs[0], -1);
        }
        sym_pp_launch_stage0(&e0, seqs.data(), feed.data(), n);
        return true;
    }
    if (seqs0.size() == 1 && herd_q4_hot_tail_prepare_single) {
        herd_q4_hot_tail_prepare_single(&e0, seqs0[0], -1);
    }
    sym_pp_launch_stage0(&e0, seqs0.data(), feed0.data(), int(seqs0.size()));
    return true;
}
extern "C" bool herd_imma_qsa_mixed_prep_rN(void* stream) noexcept {
    static const bool enabled = [] {
        const char* env = std::getenv("HERD_MUSA_QSA_FUSE_MIXED4_PREP");
        return env != nullptr && std::strcmp(env, "1") == 0;
    }();
    return enabled;
}
""",
    "imma_u4_experts.hip": r"""
__global__ void imma_quant_compact_mulsig_4096_kernel(const float* att, const float* qg) {
    /* Legacy expf(-v) replaced with __expf(-v) */
    const float s = 1.0f / (1.0f + __expf(-qg[0]));
    (void)s;
}
""",
}


def _mutate(base: Dict[str, str], key: str, old: str, new: str) -> Dict[str, str]:
    assert old in base[key], f"Mutation anchor not found in {key}: {old!r}"
    copy = dict(base)
    copy[key] = copy[key].replace(old, new, 1)
    return copy


# =============================================================================
# 5. Test Suite (unittest + direct python3 execution)
# =============================================================================


class WaveM8dP0AdversarialTests(unittest.TestCase):
    # --- Part A: CCT Oracles & Distinct Adversarial Witnesses ---

    def test_cct_r1_store_kv_rows_chunk4_oracle_and_witnesses(self) -> None:
        """Algorithm G table: rows x width x variant -> exact 0-LMEM & address parity."""
        valid_rows = (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 13, 16, 31, 32)
        for variant in ("chunk4_fast1", "chunk4_unified"):
            for width in (256, 512):
                for rows in valid_rows:
                    sig = sim_store_kv_rows_musa(rows, width, variant=variant)
                    used_host, n1, n4, exact, oob, dup, kv_ok, at_ok = sig
                    expected_n1 = 1 if (rows > 0 and rows % 4 == 1) else 0
                    expected_n4 = (rows // 4) + (1 if rows % 4 in (2, 3) else 0)
                    self.assertEqual(
                        sig,
                        (False, expected_n1, expected_n4, True, 0, 0, True, True),
                        f"variant={variant} rows={rows} width={width} failed signature: {sig}",
                    )

        # Distinct adversarial witnesses for lazy DevOps bugs under R1:
        # (case_id, rows, variant, expected_failure_pred)
        witnesses = [
            ("W1a_old_rows5_host_lmem", 5, "old_le4_fallthrough", lambda s: s[0] is True),
            ("W1a_old_rows8_b8_lmem", 8, "old_le4_fallthrough", lambda s: s[0] is True),
            ("W1b_at_missing_x2", 5, "bug_at_missing_x2", lambda s: s[7] is False),
            ("W1c_unclamped_tail_rows6", 6, "bug_unclamped_slots", lambda s: s[4] > 0),
            ("W1d_grid_y_total_rows", 6, "bug_grid_y_rows", lambda s: s[4] > 0 and s[3] is False),
            ("W1e_missing_return_dup", 8, "bug_missing_return", lambda s: s[0] is True and s[5] > 0),
        ]
        for wid, rows, variant, pred in witnesses:
            sig = sim_store_kv_rows_musa(rows, 512, variant=variant)
            self.assertTrue(pred(sig), f"Witness {wid} failed to manifest expected defect: {sig}")

    def test_cct_r2_r3_r4_hottail_graph_replay_state_machine(self) -> None:
        """CCT table over (prior_path, replay, pos_mod64, next_path, ep2, burst) + 5 witnesses."""
        # Compact feasible CCT rows covering pairwise + high-risk interactions across R2 x R3 x R4
        # (case_id, start_pos, seqs, prior_op, next_op, next_seqs, ep2, burst, expect_flush_delta, expect_restore_delta)
        cct_rows = [
            ("C1_single_replay_pos65_to_b4", 65, (1, 2, 3, 4), ("single", 1, 1, True), ("bgen", (1, 2, 3, 4), False, 4), True, False),
            ("C2_single_replay_pos127_to_b8", 127, tuple(range(1, 9)), ("single", 1, 1, True), ("bgen", tuple(range(1, 9)), False, 4), True, False),
            ("C3_single_replay_boundary64_to_b4", 64, (1, 2, 3, 4), ("single", 1, 1, True), ("bgen", (1, 2, 3, 4), False, 4), True, False),
            ("C4_window_replay_pos70_to_packed_mtp", 70, (1, 2), ("window", 1, 2, True), ("packed_mtp", (1, 2), (2, 2)), True, False),
            ("C5_b2_tiktok_1row_to_b4_2row", 67, (1, 2, 3, 4), ("bgen", (1, 2), False, 4), ("bgen", (1, 2, 3, 4), False, 4), True, False),
            ("C6_b4_cold_to_b1_single", 71, (1, 2, 3, 4), ("bgen", (1, 2, 3, 4), False, 4), ("bgen", (1,), False, 4), True, True),
            ("C7_b3_mixed_to_b2_shrink", 75, (1, 2, 3), ("bgen", (1, 2, 3), False, 4), ("bgen", (1, 2), False, 4), True, True),
            ("C8_single_replay_to_b2_ep2", 69, (1, 2), ("single", 1, 1, True), ("bgen", (1, 2), True, 4), True, False),
            ("C9_b4_cold_to_single_replay", 73, (1, 2, 3, 4), ("bgen", (1, 2, 3, 4), False, 4), ("single", 1, 1, True), True, True),
        ]

        def run_scenario(model: DualGpuHotTailModel, start_pos: int, init_seqs: Sequence[int], prior_op: tuple, next_op: tuple) -> Tuple[bool, bool, bool, bool]:
            for s in init_seqs:
                model.init_seq(s, start_pos)
            if prior_op[0] in ("single", "window"):
                p0, p1 = model.run_single_or_window(prior_op[1], prior_op[2], prior_op[3])
            else:
                p0, p1 = model.run_bgen_step(prior_op[1], ep2=prior_op[2], burst=prior_op[3])
            if next_op[0] in ("single", "window"):
                n0, n1 = model.run_single_or_window(next_op[1], next_op[2], next_op[3])
            elif next_op[0] == "bgen":
                n0, n1 = model.run_bgen_step(next_op[1], ep2=next_op[2], burst=next_op[3])
            else:
                n0, n1 = model.run_packed_mtp(next_op[1], next_op[2])
            return (p0 and n0, p1 and n1, model.flushes > 0, model.restores > 0)

        for cid, start_pos, init_seqs, prior_op, next_op, exp_flush, exp_restore in cct_rows:
            m = DualGpuHotTailModel()
            g0_ok, g1_ok, flushed, restored = run_scenario(m, start_pos, init_seqs, prior_op, next_op)
            self.assertTrue(g0_ok and g1_ok, f"{cid}: dual-GPU coherence broken (g0={g0_ok}, g1={g1_ok})")
            if exp_flush:
                self.assertTrue(flushed, f"{cid}: expected hot-tail flush did not occur")
            if exp_restore:
                self.assertTrue(restored, f"{cid}: expected hot-tail restore did not occur")

        # Distinct adversarial witnesses proving EACH bug breaks dual-GPU coherence:
        # W2a: Old R2 (`cur_st == HotAhead`) + Graph Replay stuck in Sync -> silent cold-cache corruption!
        m_w2a = DualGpuHotTailModel(r2_relaxed_flush=False, r4_mark_on_single_replay=False)
        g0, g1, _, _ = run_scenario(m_w2a, 65, (1, 2, 3, 4), ("single", 1, 1, True), ("bgen", (1, 2, 3, 4), False, 4))
        self.assertFalse(g0 or g1, "W2a: old `== HotAhead` under Graph Replay must corrupt cold cache")

        # W2b: R4 bug — marking n > 1 as HotAhead causes subsequent single decode to read stale hot tail!
        m_w2b = DualGpuHotTailModel(r4_bug_mark_on_multi=True)
        g0, g1, _, _ = run_scenario(m_w2b, 73, (1, 2, 3, 4), ("bgen", (1, 2, 3, 4), False, 4), ("single", 1, 1, True))
        self.assertFalse(g0 or g1, "W2b: marking n>1 HotAhead must corrupt next single-row attention")

        # W2c: R4 bug — prepare_single only called on e0, omitting e1 -> GPU1 reads stale hot tail!
        m_w2c = DualGpuHotTailModel(r4_bug_single_misses_e1=True)
        g0, g1, _, _ = run_scenario(m_w2c, 71, (1, 2, 3, 4), ("bgen", (1, 2, 3, 4), False, 4), ("bgen", (1,), False, 4))
        self.assertTrue(g0 and not g1, "W2c: omitting prepare_single(e1) must corrupt GPU1 while GPU0 passes")

        # W2d: R4 bug — Plan A Tik-Tok B=2 (1-row groups) calling prepare_batch instead of prepare_single
        m_w2d = DualGpuHotTailModel(r4_bug_tiktok_uses_batch_for_1row=True)
        g0, g1, _, _ = run_scenario(m_w2d, 75, (1, 2, 3), ("bgen", (1, 2, 3), False, 4), ("bgen", (1, 2), False, 4))
        self.assertFalse(g0 or g1, "W2d: 1-row Tik-Tok group without prepare_single must corrupt slot 2 hot tail")

        # W2e: R2 alone catches Sync even if mark_hot_ahead was skipped on replay (defense-in-depth proof!)
        m_w2e = DualGpuHotTailModel(r2_relaxed_flush=True, r4_mark_on_single_replay=False)
        g0, g1, flushed, _ = run_scenario(m_w2e, 65, (1, 2, 3, 4), ("single", 1, 1, True), ("bgen", (1, 2, 3, 4), False, 4))
        self.assertTrue(g0 and g1 and flushed, "W2e: R2 `!= ColdAhead` must salvage Graph Replay stuck in Sync")

    def test_cct_r6_packed_mtp_wkey_collision_and_pos_restore(self) -> None:
        """Oracle proving `head_key(il, 1)` collides across dense/sparse boundary whereas `wlens[k]` separates."""
        # Slot 0 has wlen=2 starting at pos=63 -> end=65 > 64 (SPARSE!), while pos=62 + 2 = 64 (DENSE!)
        k_old_62, _ = sim_packed_mtp_wkey((1, 2), (2, 1), (62, 63, 10), (0, 1, 0), dense_limit=64, use_slot_wlen=False)
        k_old_63, _ = sim_packed_mtp_wkey((1, 2), (2, 1), (63, 64, 10), (0, 1, 0), dense_limit=64, use_slot_wlen=False)
        # Note: even at pos=63 row0 (`63+1=64 <= 64` -> dense!) old code thinks row0 is dense;
        # specifically for slot0 wlen=2 at pos=63 vs pos=61, head_key(63, 1)==1 == head_key(61, 1) while true head_key(63, 2)==2!
        k_old_a, _ = sim_packed_mtp_wkey((1,), (2,), (61, 62), (0, 0), dense_limit=64, use_slot_wlen=False)
        k_old_b, _ = sim_packed_mtp_wkey((1,), (2,), (63, 63), (0, 0), dense_limit=64, use_slot_wlen=False)
        self.assertEqual(k_old_a, k_old_b, "Witness W6a: old head_key(il, 1) collides dense vs sparse boundary!")

        k_new_a, pos_a = sim_packed_mtp_wkey((1,), (2,), (61, 62), (0, 0), dense_limit=64, use_slot_wlen=True)
        k_new_b, pos_b = sim_packed_mtp_wkey((1,), (2,), (63, 64), (0, 0), dense_limit=64, use_slot_wlen=True)
        self.assertNotEqual(k_new_a, k_new_b, "New head_key(il, wlens[k]) must distinguish dense vs sparse slots")
        self.assertEqual((pos_a, pos_b), (999, 999), "Engine::pos_ must be restored to keep_pos")

        # Per-row snap bit discriminator witness
        k_snap0, _ = sim_packed_mtp_wkey((1, 2), (2, 2), (10, 11, 20, 21), (0, 1, 0, 0), use_slot_wlen=True)
        k_snap1, _ = sim_packed_mtp_wkey((1, 2), (2, 2), (10, 11, 20, 21), (1, 0, 0, 0), use_slot_wlen=True)
        self.assertNotEqual(k_snap0, k_snap1, "Per-row snap bits must remain distinct in wkey")

        # Missing pos restore witness
        _, leaked_pos = sim_packed_mtp_wkey((1,), (2,), (63, 64), (0, 0), use_slot_wlen=True, restore_pos=False)
        self.assertNotEqual(leaked_pos, 999, "Witness W6b: forgetting restore leaks slot pos into Engine::pos_")

    def test_cct_r7_qsa_mixed4_env_truth_table(self) -> None:
        """Truth table for HERD_MUSA_QSA_FUSE_MIXED4_PREP opt-in gating."""
        table = [
            (None, False),
            ("", False),
            ("0", False),
            ("false", False),
            ("yes", False),
            ("2", False),
            ("01", False),
            ("1", True),
        ]
        for raw, expected in table:
            self.assertEqual(sim_qsa_env_gate(raw, "opt_in"), expected, f"opt_in mismatch for {raw!r}")
        # Witnesses: old default-ON fails None/""/"yes"; lazy nonnull fails "0"/""
        self.assertTrue(sim_qsa_env_gate(None, "old_default_on"))
        self.assertTrue(sim_qsa_env_gate("0", "bug_nonnull"))

    # --- Part B: Closed-Loop Meta-QA (2 Distinct Valid Goldens = 0 FP, 22 Mutants = 100% Kill) ---

    def test_meta_qa_goldens_zero_false_positives(self) -> None:
        for name, golden in (("GOLDEN_STYLE_A", GOLDEN_STYLE_A), ("GOLDEN_STYLE_B", GOLDEN_STYLE_B)):
            viols = audit_repo_sources(golden)
            self.assertEqual(viols, [], f"{name} triggered false-positive violations: {viols}")

    def test_meta_qa_24_adversarial_mutants_100pct_kill(self) -> None:
        mutants: List[Tuple[str, str, Dict[str, str]]] = [
            # R1 mutants (6)
            (
                "M01_R1_old_le4_fallthrough",
                "R1",
                _mutate(
                    GOLDEN_STYLE_A,
                    "saw4.hip",
                    "for (int base = 0; base < rows; base += 4) {",
                    "if (rows <= 4) { int base = 0;",
                ),
            ),
            (
                "M02_R1_missing_return",
                "R1",
                _mutate(GOLDEN_STYLE_A, "saw4.hip", "    }\n    return;\n#endif", "    }\n#endif"),
            ),
            (
                "M03_R1_at_missing_x2",
                "R1",
                _mutate(GOLDEN_STYLE_A, "saw4.hip", "width, at + 2 * base);\n            check_launch();\n        } else {",
                        "width, at + base);\n            check_launch();\n        } else {"),
            ),
            (
                "M04_R1_kv_missing_width",
                "R1",
                _mutate(GOLDEN_STYLE_A, "saw4.hip", "k + static_cast<size_t>(base) * width,", "k + base,"),
            ),
            (
                "M05_R1_grid_y_total_rows",
                "R1",
                _mutate(
                    GOLDEN_STYLE_A,
                    "saw4.hip",
                    "dim3(width / kSawGroupDim, chunk, 2)",
                    "dim3(width / kSawGroupDim, rows, 2)",
                ),
            ),
            (
                "M06_R1_unclamped_tail_slots",
                "R1",
                _mutate(
                    GOLDEN_STYLE_A,
                    "saw4.hip",
                    "static_cast<uint8_t*>(kc.codes[r2])",
                    "static_cast<uint8_t*>(kc.codes[base + 2])",
                ),
            ),
            # R2 mutants (2)
            (
                "M07_R2_old_eq_hot_ahead_only",
                "R2",
                _mutate(
                    GOLDEN_STYLE_A,
                    "seams_cuda.cpp",
                    "if (cur_st != kHotTailColdAhead)",
                    "if (cur_st == kHotTailHotAhead)",
                ),
            ),
            (
                "M08_R2_missing_cold_ahead_set",
                "R2",
                _mutate(
                    GOLDEN_STYLE_A,
                    "seams_cuda.cpp",
                    "q4_hot_tail_set_state(q4, seq, kHotTailColdAhead);",
                    "q4_hot_tail_set_state(q4, seq, kHotTailSync);",
                ),
            ),
            # R3 mutants (4)
            (
                "M09_R3_missing_export",
                "R3",
                _mutate(
                    GOLDEN_STYLE_A,
                    "seams_cuda.cpp",
                    "void herd_q4_hot_tail_mark_hot_ahead(",
                    "void herd_q4_hot_tail_mark_other(",
                ),
            ),
            (
                "M10_R3_no_next_chain_walk",
                "R3",
                _mutate(
                    GOLDEN_STYLE_A,
                    "seams_cuda.cpp",
                    "for (Engine* cur = static_cast<strata::poly::Engine*>(engine_ptr); cur != nullptr; cur = cur->next_.get()) {",
                    "{ Engine* cur = static_cast<strata::poly::Engine*>(engine_ptr);",
                ),
            ),
            (
                "M11_R3_wrong_state_cold",
                "R3",
                _mutate(
                    GOLDEN_STYLE_A,
                    "seams_cuda.cpp",
                    "                q4_hot_tail_set_state(q4, seq, kHotTailHotAhead);",
                    "                q4_hot_tail_set_state(q4, seq, kHotTailColdAhead);",
                ),
            ),
            (
                "M12_R3_missing_weak_decl",
                "R3",
                _mutate(
                    GOLDEN_STYLE_A,
                    "gm_seams.cpp",
                    'extern "C" void herd_q4_hot_tail_mark_hot_ahead(void* engine_ptr, int seq) noexcept __attribute__((weak));',
                    "",
                ),
            ),
            # R4 mutants (5)
            (
                "M13_R4_bgen_missing_tiktok_batch",
                "R4",
                _mutate(
                    GOLDEN_STYLE_A,
                    "gm_seams.cpp",
                    "        } else if (!seqs0.empty() && herd_q4_hot_tail_prepare_batch) {\n"
                    "            herd_q4_hot_tail_prepare_batch(&e0, seqs0.data(), int(seqs0.size()));\n        }",
                    "        }",
                ),
            ),
            (
                "M14_R4_bgen_missing_single_ep2_batch",
                "R4",
                _mutate(
                    GOLDEN_STYLE_A,
                    "gm_seams.cpp",
                    "        } else if (herd_q4_hot_tail_prepare_batch) {\n"
                    "            herd_q4_hot_tail_prepare_batch(&e0, seqs.data(), n);\n        }",
                    "        }",
                ),
            ),
            (
                "M15_R4_bgen_prepare_single_omits_e1",
                "R4",
                _mutate(
                    GOLDEN_STYLE_A,
                    "gm_seams.cpp",
                    "                herd_q4_hot_tail_prepare_single(e1, seqs[0], -1);",
                    "",
                ),
            ),
            (
                "M16_R4_launch_stage0_marks_multi_row",
                "R4",
                _mutate(
                    GOLDEN_STYLE_A,
                    "gm_seams.cpp",
                    "if (n == 1 && herd_q4_hot_tail_mark_hot_ahead) {\n        herd_q4_hot_tail_mark_hot_ahead(e0, seqs[0]);",
                    "if (herd_q4_hot_tail_mark_hot_ahead) {\n        herd_q4_hot_tail_mark_hot_ahead(e0, seqs[0]);",
                ),
            ),
            (
                "M17_R4_window_stage1_missing_mark",
                "R4",
                _mutate(
                    GOLDEN_STYLE_A,
                    "gm_seams.cpp",
                    "    if (herd_q4_hot_tail_mark_hot_ahead) {\n        herd_q4_hot_tail_mark_hot_ahead(e1, e1->bound());\n    }",
                    "",
                ),
            ),
            # R5 mutant (1)
            (
                "M18_R5_mulsig_keeps_expf",
                "R5",
                _mutate(GOLDEN_STYLE_A, "imma_u4_experts.hip", "__expf(-v)", "expf(-v)"),
            ),
            # R6 mutants (2)
            (
                "M19_R6_packed_mtp_stage1_head_key_1",
                "R6",
                _mutate(GOLDEN_STYLE_A, "gm_seams.cpp", "e1->head_key(il, wl)", "e1->head_key(il, 1)"),
            ),
            (
                "M20_R6_packed_mtp_missing_restore_pos",
                "R6",
                _mutate(GOLDEN_STYLE_A, "gm_seams.cpp", "e0->pos_ = keep_pos;", ""),
            ),
            # R7 mutants (2)
            (
                "M21_R7_qsa_env_default_on",
                "R7",
                _mutate(GOLDEN_STYLE_A, "gm_seams.cpp", "return v && v[0] == '1';", "return !v || v[0] != '0';"),
            ),
            (
                "M22_R7_qsa_env_nonnull_only",
                "R7",
                _mutate(GOLDEN_STYLE_A, "gm_seams.cpp", "return v && v[0] == '1';", "return v != nullptr;"),
            ),
            (
                "M23_R1_local_at_ptr_missing_x2",
                "R1",
                _mutate(
                    GOLDEN_STYLE_B,
                    "saw4.hip",
                    "const long long* at_ptr = at + size_t(off) * 2u;",
                    "const long long* at_ptr = at + size_t(off);",
                ),
            ),
            (
                "M24_R2_bogus_conjunction_blocks_sync",
                "R2",
                _mutate(
                    GOLDEN_STYLE_A,
                    "seams_cuda.cpp",
                    "if (cur_st != kHotTailColdAhead)",
                    "if (cur_st != kHotTailColdAhead && cur_st == kHotTailHotAhead)",
                ),
            ),
        ]
        self.assertEqual(len(mutants), 24)
        for mid, expected_rule, mutated in mutants:
            viols = audit_repo_sources(mutated)
            hit_rules = {x.rule for x in viols}
            self.assertIn(
                expected_rule,
                hit_rules,
                f"Mutant {mid} SURVIVED (expected rule {expected_rule}, got {viols})",
            )

    # --- Part C: Live Repository Audit ---

    def test_live_repo_contracts(self) -> None:
        sources = {
            "saw4.hip": SAW4_HIP.read_text(encoding="utf-8"),
            "seams_cuda.cpp": SEAMS_CUDA_CPP.read_text(encoding="utf-8"),
            "gm_seams.cpp": GM_SEAMS_CPP.read_text(encoding="utf-8"),
            "imma_u4_experts.hip": IMMA_U4_HIP.read_text(encoding="utf-8"),
        }
        viols = audit_repo_sources(sources)
        if viols:
            formatted = "\n".join(f"  [{x.rule}] {x.file}: {x.detail}" for x in viols)
            self.fail(f"Live repo Wave M8-D P0 contract violations ({len(viols)}):\n{formatted}")


if __name__ == "__main__":
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(WaveM8dP0AdversarialTests)
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    sys.exit(0 if result.wasSuccessful() else 1)
